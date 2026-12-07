"""
RF -- Rise/Fall council bot. Production entrypoint: `python run.py`

Built on QE's infrastructure (Deriv client, journal, staking ladder, session
limits, settlement watchdog, restart safety, shadow mode, health endpoint).
What decides the trades:

  every 1-minute close, per symbol, while no contract is open:
    council of 12 models + a no-edge baseline -> RISE, FALL or wait
    advanced Monte Carlo                     -> how long (1..10 minutes)
    reward agent (reinforcement learning)    -> take, switch length, or skip
    Deriv quote + staking ladder             -> buy (or log, in shadow mode)

Two learning loops run all the time:
  * every minute each model's forecast for every length is settled against
    the market, and its weight rises or falls with how it scored;
  * every settled trade rewards (profit) or punishes (lost stake) the agent's
    choice for that situation and length.

Startup: connect DB -> connect Deriv -> replay ~3.5 days of 1-minute candles
through each council (it arrives trained) -> rebuild the agent from the trade
journal -> measure tick spacing -> subscribe ticks -> reattach open contracts.
"""
from __future__ import annotations

import asyncio
import json
import signal
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

from app.config import load_config
from app.council.agent import RewardAgent
from app.council.council import Council
from app.data.storage import Storage
from app.deriv.client import BuyAmbiguousError, DerivClient
from app.monitoring.logging_utils import setup_logging
from app.state_machine import State, StateMachine
from app.strategy.rf_engine import MODEL_VERSION, decide
from app.strategy.risk import exposure_allows, session_status, utc_day_start
from app.strategy.staking import build_staking_engine

SESSION_CACHE_SECONDS = 3.0
SHADOW_RESOLVE_INTERVAL_SECONDS = 10
SHADOW_RESOLVE_GRACE_SECONDS = 3      # let the expiry tick land before asking for it
STATS_LOG_INTERVAL_SECONDS = 15 * 60
LIVE_WATCHDOG_INTERVAL_SECONDS = 20
LIVE_WATCHDOG_GRACE_SECONDS = 20
HEALTH_STALE_AFTER_SECONDS = 120
WAITING_LOG_INTERVAL_SECONDS = 300    # how often an unchanged "why we're waiting" is repeated
MINUTE = 60


class Bot:
    def __init__(self):
        self.cfg = load_config()
        self.logger = setup_logging(self.cfg.log_level)
        self.sm = StateMachine(self.logger)
        self.storage = Storage(self.cfg.database_url, self.cfg.sqlite_path, self.logger, schema=self.cfg.db_schema)
        self.staking = build_staking_engine(self.cfg.staking)
        self.D = max(self.cfg.durations)
        self.councils: dict[str, Council] = {s: Council(D=self.D) for s in self.cfg.symbols}
        self.agent = RewardAgent(self.D)
        self.client: DerivClient | None = None
        self.tick_spacing: dict[str, float] = {}
        self.last_price: dict[str, float] = {}
        self._minute: dict[str, int] = {}            # minute (epoch // 60) of the latest tick
        self._last_fed: dict[str, int] = {}          # start epoch of the newest minute fed to the council
        self._locks: dict[str, asyncio.Lock] = {}
        self._next_allowed: dict[str, float] = {}
        self._cooldown_until = 0.0
        self._waiting_logged: dict[str, tuple] = {}
        self._session_cache: tuple | None = None
        self._session_state_logged = "OK"
        self.last_decision: dict[str, dict] = {}
        # trade_id -> symbol for every position occupying a slot (shadow too)
        self.open_positions: dict[str, str] = {}
        # trade_id -> (rl_context, duration, stake) so settlement can teach the agent
        self._open_meta: dict[str, tuple] = {}
        self._background: set[asyncio.Task] = set()
        self._stop = asyncio.Event()
        self.started_at = time.time()

    # ------------------------------------------------------------- helpers
    def _spawn(self, coro, name: str) -> asyncio.Task:
        task = asyncio.create_task(coro, name=name)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    def _open_count(self, symbol: str | None = None) -> int:
        if symbol is None:
            return len(self.open_positions)
        return sum(1 for s in self.open_positions.values() if s == symbol)

    def _lock(self, symbol: str) -> asyncio.Lock:
        if symbol not in self._locks:
            self._locks[symbol] = asyncio.Lock()
        return self._locks[symbol]

    # ------------------------------------------------------------- startup
    async def start(self):
        self.sm.transition(State.INITIALIZING)
        problems = self.cfg.validate()
        for p in problems:
            self.logger.error(f"CONFIG PROBLEM: {p}")
        if self.cfg.is_live() and problems:
            self.logger.error("Refusing to start in LIVE mode with unresolved config problems. Shadow-only.")
            self.cfg.shadow_mode = True

        c = self.cfg
        self.logger.info(f"ACCOUNT MODE: {c.account_mode}  |  SHADOW MODE: {c.shadow_mode}")
        self.logger.info(f"STRATEGY: Rise/Fall on {c.symbols} | lengths {c.durations[0]}-{c.durations[-1]} min "
                         f"| council of {len(next(iter(self.councils.values())).names)} voters, decides each minute close")
        self.logger.info(f"RULE: trade when more than {c.council_min_agreement:.0%} of the council's model weight agrees "
                         f"on a side | MONTE CARLO ({c.mc_paths} paths) picks the length among the agreed ones "
                         f"| agent vetoes only on its own losing record | payout floor {c.min_payout_multiplier}x")
        if hasattr(self.staking, "ladder"):
            self.logger.info(f"STAKE LADDER (after 0,1,2.. losses): {self.staking.ladder()} "
                             f"| target={c.target_profit} stop_loss={c.stop_loss} halt={c.session_halt}")

        self.storage.init_schema()
        retired = self.storage.retire_legacy_shadow_rows()
        if retired:
            self.logger.info(f"Marked {retired} shadow rows without an expiry as UNRESOLVED")
        self.sm.transition(State.SYNCING_DATA)

        self.sm.transition(State.CONNECTING)
        self.client = DerivClient(endpoint=c.deriv_endpoint, app_id=c.deriv_app_id, api_token=c.deriv_api_token,
                                  logger=self.logger, on_reconnect=self._on_reconnect)
        await self.client.connect()

        self.sm.transition(State.WARMING_UP)
        for symbol in c.symbols:
            await self._warm_council(symbol)
        self._rebuild_agent()
        await self._subscribe_ticks()
        await self._restore_open_positions()

        self._spawn(self._shadow_resolver_loop(), "shadow-resolver")
        self._spawn(self._live_settlement_watchdog(), "live-settlement-watchdog")
        self._spawn(self._stats_loop(), "stats-logger")
        self.sm.transition(State.READY)
        self.logger.info("BOT READY -- the council decides at every 1-minute close")

    async def _history(self, symbol: str, minutes: int) -> list[dict]:
        """The last `minutes` 1-minute candles, fetched backwards page by page
        (Deriv returns about 2000 per request). Stops early if Deriv has no
        older data."""
        by_epoch: dict[int, dict] = {}
        end: int | str = "latest"
        pages = 0
        while len(by_epoch) < minutes and pages < 60:
            pages += 1
            page = await self.client.get_candle_history(symbol, MINUTE, min(5000, minutes - len(by_epoch) + 1), end)
            new = [cd for cd in page if cd["epoch"] not in by_epoch]
            if not new:
                break
            for cd in new:
                by_epoch[cd["epoch"]] = cd
            oldest = min(cd["epoch"] for cd in page)
            if end != "latest" and oldest >= int(end):
                break
            end = oldest - 1
            await asyncio.sleep(0.2)                     # gentle on Deriv's rate limits
        candles = sorted(by_epoch.values(), key=lambda cd: cd["epoch"])
        return candles[-minutes:]

    async def _warm_council(self, symbol: str) -> None:
        """Replay recent 1-minute candles so the council starts trained."""
        candles = await self._history(symbol, self.cfg.council_history_minutes + 1)
        now_minute = int(time.time()) // MINUTE * MINUTE
        closed = [c for c in candles if c["epoch"] < now_minute]       # drop the still-forming candle
        closed = closed[-self.cfg.council_history_minutes:]
        council = self.councils[symbol]
        t0 = time.time()

        def replay():
            for cd in closed:
                council.update(cd["close"])
        await asyncio.to_thread(replay)
        if closed:
            self._last_fed[symbol] = closed[-1]["epoch"]
            self.last_price[symbol] = closed[-1]["close"]
        top = ", ".join(f"{r['model']} {r['weight']:.2f}" for r in council.leaderboard(min(5, self.D), 4))
        days = len(closed) / 1440
        self.logger.info(f"{symbol}: council trained on {len(closed)} minutes ({days:.1f} days) in {time.time() - t0:.0f}s "
                         f"| settled predictions per length: {int(council.scored.min())} "
                         f"| regime now: {council.hmm().regime_summary()} | loudest at 5m: {top}")
        v = council.view
        if v is not None:
            self.logger.info(f"{symbol}: agreement now by length: "
                             + " ".join(f"{d}m:{'R' if v.raw_pooled[d - 1] > 0.5 else 'F'}{v.agreement[d - 1]:.0%}"
                                        for d in self.cfg.durations))

    def _rebuild_agent(self) -> None:
        rows = self.storage.settled_for_agent()
        for r in rows:
            self.agent.learn(r["rl_context"], int(r["duration_minutes"] or 0), r["result"] == "WIN",
                             float(r["profit_loss"] or 0), float(r["stake"] or 0))
            if r.get("payout_multiplier"):
                self.agent.observe_quote(r["symbol"], int(r["duration_minutes"] or 0), float(r["payout_multiplier"]))
        self.logger.info(f"REWARD AGENT: rebuilt from {len(rows)} settled trades "
                         f"(total reward {self.agent.rewards:+.2f} stakes)")

    async def _subscribe_ticks(self) -> None:
        for symbol in self.cfg.symbols:
            spacing = None
            try:
                spacing = await self.client.get_tick_spacing(symbol)
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(f"{symbol}: could not measure tick spacing ({exc!r})")
            self.tick_spacing[symbol] = self.cfg.tick_seconds or spacing or 2.0
            await self.client.subscribe_ticks(symbol, lambda msg, s=symbol: self._on_tick(s, msg))
            self.logger.info(f"{symbol}: tick stream subscribed (one tick every {self.tick_spacing[symbol]:g}s, "
                             f"Monte Carlo steps {max(1, round(60 / self.tick_spacing[symbol]))}/min)")

    async def _restore_open_positions(self):
        for shadow in (True, False):
            for t in self.storage.open_trades(shadow=shadow):
                if shadow and not t.get("expires_at"):
                    continue
                if not shadow and not t.get("contract_id"):
                    continue
                self.open_positions[t["trade_id"]] = t["symbol"]
                self._open_meta[t["trade_id"]] = (t.get("rl_context"), int(t.get("duration_minutes") or 0),
                                                  float(t.get("stake") or 0))
                if not shadow:
                    await self._track_contract(t["trade_id"], t["symbol"], t["contract_id"])
        if self.open_positions:
            self.logger.info(f"Restored {len(self.open_positions)} open position(s) from the journal")

    async def _on_reconnect(self):
        self.logger.info("Reconnect handler: subscriptions re-established; any missed minutes are back-filled")

    # ------------------------------------------------------------ the loop
    async def run_forever(self):
        """Housekeeping only: decisions are driven by minute closes (_on_tick)."""
        while not self._stop.is_set():
            self.sm.reassess_cautions()
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.cfg.scan_interval_seconds)
            except asyncio.TimeoutError:
                pass

    def _on_tick(self, symbol: str, msg: dict) -> None:
        """Every tick: remember the price; when a new minute starts, the last
        price of the previous minute is that minute's close -> council."""
        tick = msg.get("tick") or {}
        try:
            price, epoch = float(tick["quote"]), int(tick["epoch"])
        except (KeyError, TypeError, ValueError):
            return
        if self._stop.is_set():
            return
        minute = epoch // MINUTE
        prev_minute = self._minute.get(symbol)
        prev_price = self.last_price.get(symbol)
        self._minute[symbol] = max(minute, prev_minute or minute)
        self.last_price[symbol] = price
        if prev_minute is not None and minute > prev_minute and prev_price is not None:
            self._spawn(self._on_minute_close(symbol, prev_minute * MINUTE, prev_price), f"minute-{symbol}")

    async def _on_minute_close(self, symbol: str, minute_start: int, close: float) -> None:
        async with self._lock(symbol):
            try:
                await self._feed_minutes(symbol, minute_start, close)
            except Exception as exc:  # noqa: BLE001
                self.logger.error(f"{symbol}: council update failed (non-fatal): {exc!r}")
                return
            try:
                await self._process_entry(symbol)
            except Exception as exc:  # noqa: BLE001
                self.logger.error(f"{symbol}: decision failed (non-fatal): {exc!r}")
                self.sm.enter_caution(symbol, f"decision error: {exc!r}", self.cfg.caution_cooldown_seconds)
            finally:
                if self._open_count() == 0 and self.sm.state not in (State.READY, State.CAUTION):
                    self.sm.transition(State.READY)

    async def _feed_minutes(self, symbol: str, minute_start: int, close: float) -> None:
        """Feed the closed minute; if minutes were missed (disconnect), fetch
        their real closes from candle history first so the models never see
        a fake flat gap."""
        council = self.councils[symbol]
        last = self._last_fed.get(symbol)
        if last is not None and minute_start <= last:
            return
        if last is not None and minute_start - last > MINUTE:
            missing = (minute_start - last) // MINUTE
            candles = await self.client.get_candle_history(symbol, MINUTE, min(missing + 3, 5000))
            fill = [cd for cd in candles if last < cd["epoch"] < minute_start]
            for cd in fill:
                await asyncio.to_thread(council.update, cd["close"])
            if fill:
                self.logger.info(f"{symbol}: back-filled {len(fill)} missed minute(s) from candle history")
        await asyncio.to_thread(council.update, close)
        self._last_fed[symbol] = minute_start

    def _session(self) -> tuple[str, float]:
        now = time.time()
        if self._session_cache is None or now - self._session_cache[0] > SESSION_CACHE_SECONDS:
            pnl = self.storage.pnl_since(utc_day_start(), shadow=self.cfg.shadow_mode)
            self._session_cache = (now, pnl)
        pnl = self._session_cache[1]
        status = session_status(pnl, self.cfg.target_profit, self.cfg.stop_loss) if self.cfg.session_halt else "OK"
        if status != self._session_state_logged:
            if status == "TARGET":
                self.logger.warning(f"SESSION TARGET REACHED: day P&L {pnl:+.2f} -- paused until 00:00 UTC")
            elif status == "STOP":
                self.logger.warning(f"SESSION STOP-LOSS HIT: day P&L {pnl:+.2f} -- paused until 00:00 UTC")
            else:
                self.logger.info(f"Session limits clear (day P&L {pnl:+.2f}) -- trading resumed")
            self._session_state_logged = status
        return status, pnl

    def _log_waiting(self, symbol: str, reason: str) -> None:
        """One line when the reason changes, otherwise at most every 5 minutes."""
        now = time.time()
        key = reason.split("(")[0].split(":")[0]
        last = self._waiting_logged.get(symbol)
        if last is None or last[0] != key or now - last[1] >= WAITING_LOG_INTERVAL_SECONDS:
            self._waiting_logged[symbol] = (key, now)
            self.logger.info(f"{symbol} WAITING: {reason}")

    async def _process_entry(self, symbol: str) -> None:
        now = time.time()
        if self.sm.is_symbol_cautioned(symbol):
            return
        if self._open_count(symbol) >= self.cfg.max_concurrent_per_symbol:
            return
        if self._open_count() >= self.cfg.max_concurrent_contracts:
            return
        if now < self._cooldown_until or now < self._next_allowed.get(symbol, 0.0):
            return
        status, _ = self._session()
        if status != "OK":
            return
        price = self.last_price.get(symbol)
        if price is None:
            return

        shadow = self.cfg.shadow_mode
        losses = self.storage.consecutive_losses(None, shadow=shadow)
        self.sm.transition(State.SIMULATING, symbol)
        outcome = await decide(symbol, self.councils[symbol], self.agent, self.client, self.staking, self.cfg,
                               self.logger, losses, price, self.tick_spacing.get(symbol, 2.0),
                               self.sm.stake_multiplier())
        self.last_decision[symbol] = {"at": int(now), "traded": outcome.traded, "reason": outcome.reason,
                                      **outcome.detail}
        if not outcome.traded:
            if outcome.quoted:
                self._next_allowed[symbol] = time.time() + self.cfg.quote_cooldown_seconds
                self.storage.record_rejection({"symbol": symbol, "rejection_reason": outcome.reason[:200]})
            self._log_waiting(symbol, outcome.reason)
            self.sm.transition(State.READY)
            return

        row = outcome.row
        staked_today = self.storage.stake_since(utc_day_start(), shadow=shadow)
        if not exposure_allows(staked_today, row["stake"], self.cfg.max_daily_exposure):
            self.logger.warning(f"{symbol}: DAILY EXPOSURE CAP -- {staked_today:.2f} staked today; "
                                f"skipping until 00:00 UTC")
            self.sm.transition(State.READY)
            return

        now = time.time()
        row = {**row, "opened_at": now, "expires_at": now + row["duration_minutes"] * MINUTE}
        meta = (row["rl_context"], row["duration_minutes"], row["stake"])
        if shadow:
            self.storage.record_trade({**row, "shadow": 1, "contract_id": None, "balance_before": None})
            self.open_positions[row["trade_id"]] = symbol
            self._open_meta[row["trade_id"]] = meta
            self.logger.info(f"{symbol} SHADOW TRADE {row['direction']} {row['duration_minutes']}m "
                             f"stake={row['stake']} p_win={row['mc_p_win']:.3f} (not executed)")
            return

        self.sm.transition(State.EXECUTING, symbol)
        buy_started = time.time()
        try:
            buy_resp = await self.client.buy_contract(row["proposal_id"], row["stake"])
        except BuyAmbiguousError as exc:
            self.logger.error(f"{symbol}: {exc} -- reconciling against portfolio")
            buy_resp = await self._reconcile_ambiguous_buy(symbol, since=buy_started - 5,
                                                         stake=row["stake"], payout=row["payout"])
            if buy_resp is None:
                self.sm.enter_caution(symbol, "ambiguous buy, no contract found", self.cfg.caution_cooldown_seconds)
                return
        except Exception as exc:  # noqa: BLE001
            self.logger.error(f"{symbol}: buy failed (non-fatal): {exc!r}")
            self.sm.enter_caution(symbol, f"buy error: {exc!r}", self.cfg.caution_cooldown_seconds)
            return

        contract_id = str(buy_resp.get("contract_id"))
        buy_price = _float_or_none(buy_resp.get("buy_price"))
        balance_after = _float_or_none(buy_resp.get("balance_after"))
        balance_before = balance_after + buy_price if (balance_after is not None and buy_price is not None) else None
        if buy_price is not None:
            row["stake"] = buy_price
            meta = (meta[0], meta[1], buy_price)
        self.storage.record_trade({**row, "shadow": 0, "contract_id": contract_id, "balance_before": balance_before})
        self.open_positions[row["trade_id"]] = symbol
        self._open_meta[row["trade_id"]] = meta
        self.sm.transition(State.POSITION_OPEN, symbol)
        self.logger.info(f"{symbol} TRADE EXECUTED {row['direction']} {row['duration_minutes']}m: "
                         f"contract_id={contract_id} stake={row['stake']} p_win={row['mc_p_win']:.3f}")
        await self._track_contract(row["trade_id"], symbol, contract_id)

    # --------------------------------------------------------- settlement
    def _apply_contract_update(self, trade_id, symbol, poc, key=None) -> bool:
        if not poc or not poc.get("is_sold"):
            return False
        profit = float(poc.get("profit", 0.0) or 0.0)
        status = str(poc.get("status") or "").lower()
        won = status == "won" if status in ("won", "lost") else profit > 0
        self._settle(trade_id, symbol, won, profit,
                     exit_spot=_float_or_none(poc.get("exit_tick") or poc.get("exit_spot")), source="live")
        if key:
            self._spawn(self.client.forget_subscription(key), f"forget-{key}")
        return True

    async def _track_contract(self, trade_id: str, symbol: str, contract_id: str):
        key = f"contract:{contract_id}"

        def _on_update(msg):
            self._apply_contract_update(trade_id, symbol, msg.get("proposal_open_contract") or {}, key)

        try:
            await self.client.subscribe_contract(contract_id, _on_update)
        except Exception as exc:  # noqa: BLE001
            self.logger.error(f"{symbol}: contract subscription failed for {contract_id} "
                              f"(the watchdog will settle it): {exc!r}")

    async def _live_settlement_watchdog(self):
        """Settles any live trade past expiry whose result never arrived on the stream."""
        warned: dict[str, float] = {}
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=LIVE_WATCHDOG_INTERVAL_SECONDS)
                return
            except asyncio.TimeoutError:
                pass
            try:
                now = time.time()
                for t in self.storage.open_trades(shadow=False):
                    cid, exp = t.get("contract_id"), t.get("expires_at")
                    if not cid or not exp or now < float(exp) + LIVE_WATCHDOG_GRACE_SECONDS:
                        continue
                    try:
                        poc = await self.client.get_contract(cid)
                    except Exception as exc:  # noqa: BLE001
                        if now - warned.get(cid, 0) > 300:
                            warned[cid] = now
                            self.logger.warning(f"watchdog: could not query contract {cid}: {exc!r}")
                        continue
                    if self._apply_contract_update(t["trade_id"], t["symbol"], poc, f"contract:{cid}"):
                        self.logger.warning(f"{t['symbol']} watchdog settled contract {cid} that the stream missed")
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(f"settlement watchdog pass failed (non-fatal): {exc!r}")

    def _settle(self, trade_id, symbol, won: bool, profit: float, *, exit_spot=None, source=""):
        """Single settlement path for live and shadow; idempotent. The first
        settlement of a trade rewards or punishes the agent."""
        result = "WIN" if won else "LOSS"
        first_time = self.storage.settle_trade(trade_id, result, profit, exit_spot=exit_spot)
        self.open_positions.pop(trade_id, None)
        meta = self._open_meta.pop(trade_id, None)
        self._session_cache = None
        if not self.open_positions and self.sm.state != State.READY:
            self.sm.transition(State.READY)
        if not first_time:
            return
        if meta and meta[0]:
            self.agent.learn(meta[0], meta[1], won, profit, meta[2])
        if self.cfg.trade_cooldown_seconds > 0:
            self._cooldown_until = time.time() + self.cfg.trade_cooldown_seconds
            self.logger.info(f"Resting {self.cfg.trade_cooldown_seconds:g}s before the next entry")
        self.logger.info(f"{symbol} SETTLED ({source}): {result} pnl={profit:+.4f}"
                         + (f" exit={exit_spot}" if exit_spot is not None else "")
                         + (f" | agent {'rewarded' if won else 'punished'} for {meta[1]}m in '{meta[0]}'" if meta and meta[0] else ""))

    async def _reconcile_ambiguous_buy(self, symbol: str, since: float,
                                       stake: float | None = None, payout: float | None = None) -> dict | None:
        """A timed-out buy may still have gone through. Never retry (that can
        open a second contract); look for it in the portfolio instead."""
        known = {t.get("contract_id") for t in self.storage.open_trades(shadow=False)}
        for attempt in range(3):
            try:
                contracts = await self.client.portfolio()
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(f"{symbol}: portfolio check failed ({exc!r}), attempt {attempt + 1}/3")
                await asyncio.sleep(2)
                continue
            for c in contracts:
                cid = str(c.get("contract_id"))
                sym = c.get("symbol") or c.get("underlying_symbol")
                if (cid not in known and sym == symbol
                        and str(c.get("contract_type", "")).upper() in ("CALL", "PUT")
                        and float(c.get("purchase_time") or 0) >= since
                        and _matches_order(c, stake, payout)):
                    self.logger.warning(f"{symbol}: ambiguous buy DID go through -> contract {cid}")
                    return {"contract_id": cid, "buy_price": c.get("buy_price")}
            return None
        return None

    async def _shadow_resolver_loop(self):
        """Settles shadow trades against the real tick at expiry, the way
        Deriv settles Rise/Fall: RISE wins if exit > entry, FALL if exit < entry."""
        while not self._stop.is_set():
            try:
                now = time.time()
                for t in self.storage.open_trades(shadow=True):
                    expires_at = t.get("expires_at")
                    if not expires_at or now < expires_at + SHADOW_RESOLVE_GRACE_SECONDS:
                        continue
                    spot = await self.client.get_spot_at(t["symbol"], int(expires_at))
                    if spot is None:
                        continue
                    exit_price, _ = spot
                    entry = float(t["entry_price"])
                    won = exit_price > entry if t.get("direction") == "RISE" else exit_price < entry
                    stake = float(t["stake"] or 0)
                    profit = (float(t["payout"] or 0) - stake) if won else -stake
                    self._settle(t["trade_id"], t["symbol"], won, profit, exit_spot=exit_price, source="shadow")
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(f"shadow resolver pass failed (non-fatal): {exc!r}")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=SHADOW_RESOLVE_INTERVAL_SECONDS)
            except asyncio.TimeoutError:
                pass

    # -------------------------------------------------------------- stats
    def council_report(self) -> dict:
        out = {}
        mid = self.cfg.durations[len(self.cfg.durations) // 2]
        for symbol, council in self.councils.items():
            v = council.view
            out[symbol] = {
                "minutes_seen": council.t,
                "settled_predictions_min": int(council.scored.min()),
                "regime": council.hmm().regime_summary(),
                "lean_by_length": None if v is None else {
                    d: ("RISE" if v.raw_pooled[d - 1] > 0.5 else "FALL") for d in self.cfg.durations},
                "agreement_by_length": None if v is None else {d: round(float(v.agreement[d - 1]), 2) for d in self.cfg.durations},
                "info_only_p_rise_by_length": None if v is None else {
                    d: round(float(v.raw_pooled[d - 1]), 3) for d in self.cfg.durations},
                f"models_at_{mid}m": council.leaderboard(mid),
                "last_decision": self.last_decision.get(symbol),
            }
        return out

    def stats(self) -> dict:
        shadow = self.cfg.shadow_mode
        streak = self.storage.consecutive_losses(None, shadow=shadow)
        status, pnl = self._session()
        return {
            "bot": "RF Rise/Fall council", "model_version": MODEL_VERSION,
            "account_mode": self.cfg.account_mode, "shadow_mode": shadow,
            "state": self.sm.state.value, "uptime_seconds": int(time.time() - self.started_at),
            "open_positions": self._open_count(),
            "deriv": {"reconnects": getattr(self.client, "reconnect_count", None)},
            "active_cautions": {k: c.reason for k, c in self.sm.active_cautions().items()},
            "session": {"status": status, "day_pnl": round(pnl, 2),
                        "target_profit": self.cfg.target_profit, "stop_loss": self.cfg.stop_loss},
            "loss_streak": streak, "next_stake": self.staking.stake_for(consecutive_losses=streak),
            "staked_today": round(self.storage.stake_since(utc_day_start(), shadow=shadow), 2),
            "shadow": self.storage.performance_summary(shadow=True),
            "executed": self.storage.performance_summary(shadow=False),
            "reward_agent": self.agent.summary(),
            "council": self.council_report(),
        }

    async def _stats_loop(self):
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=STATS_LOG_INTERVAL_SECONDS)
                return
            except asyncio.TimeoutError:
                pass
            try:
                s = self.stats()
                for mode in ("shadow", "executed"):
                    p = s[mode]
                    if p["settled"]:
                        self.logger.info(f"PERFORMANCE[{mode}] settled={p['settled']} win_rate={p['win_rate']} "
                                         f"avg_predicted={p['avg_predicted']} avg_implied={p['avg_implied']} "
                                         f"pnl={p['pnl']:+.2f} roi={p['roi']}")
                for symbol, c in s["council"].items():
                    top = ", ".join(f"{m['model']} {m['weight']:.2f}" for m in next(
                        v for k, v in c.items() if k.startswith("models_at_"))[:3])
                    self.logger.info(f"COUNCIL[{symbol}] regime {c['regime']} | loudest: {top}")
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(f"stats logging failed (non-fatal): {exc!r}")

    def is_healthy(self) -> tuple[bool, str]:
        if self.sm.state in (State.INITIALIZING, State.SYNCING_DATA, State.CONNECTING, State.WARMING_UP):
            return True, f"starting: {self.sm.state.value}"     # councils train for ~1 minute at startup
        if self.client is None:
            return False, "not connected"
        age = time.time() - (self.client.last_message_at or 0)
        if age > HEALTH_STALE_AFTER_SECONDS:
            return False, f"no Deriv traffic for {int(age)}s"
        return True, "ok"

    async def shutdown(self):
        self.logger.info("Shutdown requested -- closing cleanly")
        self._stop.set()
        for task in list(self._background):
            task.cancel()
        if self.client:
            await self.client.close()


def _matches_order(contract: dict, stake, payout) -> bool:
    bp, po = _float_or_none(contract.get("buy_price")), _float_or_none(contract.get("payout"))
    if stake is not None and bp is not None and abs(bp - float(stake)) > 0.005:
        return False
    if payout is not None and po is not None and po > 0 and abs(po - float(payout)) / po > 0.01:
        return False
    return True


def _float_or_none(v):
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _start_health_server(port: int, bot: Bot):
    """`/` -> 200 while Deriv traffic flows, 503 when stale. `/stats` -> JSON:
    results, the council (every model's weight and view), the reward agent."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path.rstrip("/") == "/stats" and bot.sm.state.value not in ("INITIALIZING", "WARMING_UP"):
                try:
                    body = json.dumps(bot.stats(), indent=2, default=str).encode()
                    code = 200
                except Exception as exc:  # noqa: BLE001
                    body, code = json.dumps({"error": repr(exc)}).encode(), 500
                self._reply(code, "application/json", body)
                return
            ok, reason = bot.is_healthy()
            self._reply(200 if ok else 503, "text/plain", reason.encode())

        def _reply(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("0.0.0.0", port), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    bot.logger.info(f"Health endpoint listening on :{port} (/ and /stats)")
    return server


async def main():
    bot = Bot()
    _start_health_server(bot.cfg.health_port, bot)     # up before the ~1 minute council training
    await bot.start()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, lambda: asyncio.create_task(bot.shutdown()))
        except NotImplementedError:
            pass
    await bot.run_forever()


if __name__ == "__main__":
    asyncio.run(main())

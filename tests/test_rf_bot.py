"""End-to-end RF bot flow against a fake Deriv client -- no network."""
import asyncio
import copy
import os
import tempfile
import time

import numpy as np
import pytest

from tests.test_council import trend_market

NOW = int(time.time()) // 60 * 60


class FakeClient:
    def __init__(self, closes, payout_x=1.9):
        self.closes = closes
        self.payout_x = payout_x
        self.last_message_at = time.time()
        self.proposals, self.bought, self.subscribed_ticks = [], [], []
        self.subscribed, self.forgotten = {}, []
        self.spots, self.portfolio_contracts, self.contracts = {}, [], {}

    async def get_candle_history(self, symbol, granularity, count, end="latest"):
        """Like Deriv: at most 2000 candles per request, ending at `end`."""
        self.candle_requests = getattr(self, "candle_requests", 0) + 1
        n = len(self.closes)
        start = NOW - n * 60
        out = [{"epoch": start + i * 60, "open": c, "high": c, "low": c, "close": c} for i, c in enumerate(self.closes)]
        if end != "latest":
            out = [cd for cd in out if cd["epoch"] <= int(end)]
        return out[-min(count, 2000):]

    async def get_tick_spacing(self, symbol):
        return 2.0

    async def subscribe_ticks(self, symbol, cb):
        self.subscribed_ticks.append(symbol)

    async def request_rise_fall_proposal(self, symbol, direction, d, stake):
        self.proposals.append((symbol, direction, d, stake))
        return {"id": f"P{len(self.proposals)}", "ask_price": stake, "payout": round(stake * self.payout_x, 2)}

    async def buy_contract(self, pid, price):
        self.bought.append(pid)
        return {"contract_id": f"C{len(self.bought)}", "buy_price": price, "balance_after": 100.0}

    async def subscribe_contract(self, cid, cb):
        self.subscribed[cid] = cb

    async def forget_subscription(self, key):
        self.forgotten.append(key)

    async def get_spot_at(self, symbol, epoch):
        return self.spots.get(symbol)

    async def portfolio(self):
        return self.portfolio_contracts

    async def get_contract(self, cid):
        return self.contracts.get(cid, {})


@pytest.fixture(scope="module")
def market():
    return trend_market(3200, seed=5, drift=0.6)


@pytest.fixture(scope="module")
def trained(market):
    """One council warmed on history, copied into each test (warming is slow)."""
    os.environ.setdefault("SQLITE_PATH", tempfile.mkstemp(suffix=".db")[1])
    from app.council.council import Council
    c = Council(D=10)
    for px in market[:3000]:
        c.update(px)
    return c


@pytest.fixture
def bot(monkeypatch, market, trained):
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    monkeypatch.setenv("SQLITE_PATH", path)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("SYMBOLS", "RDBEAR")
    monkeypatch.setenv("SHADOW_MODE", "true")
    import run
    b = run.Bot()
    b.cfg.symbols = ["RDBEAR"]
    b.cfg.shadow_mode = True
    b.cfg.mc_paths = 3000
    b.storage.init_schema()
    b.client = FakeClient(list(market[:3000]))
    b.councils = {"RDBEAR": copy.deepcopy(trained)}
    b._last_fed["RDBEAR"] = NOW - 60
    b.last_price["RDBEAR"] = float(market[2999])
    b.tick_spacing["RDBEAR"] = 2.0
    return b


def _feed_until_trade(bot, market, start=3000, limit=120):
    async def go():
        for i in range(start, start + limit):
            t = NOW + (i - start) * 60
            bot.last_price["RDBEAR"] = float(market[i % len(market)])
            await bot._on_minute_close("RDBEAR", t, float(market[i % len(market)]))
            if bot.open_positions:
                return i
        return None
    return asyncio.run(go())


def test_council_decides_and_records_a_shadow_rise_fall_trade(bot, market):
    i = _feed_until_trade(bot, market)
    assert i is not None, bot.last_decision
    (t,) = bot.storage.recent_trades()
    assert t["direction"] in ("RISE", "FALL") and t["contract_type"] == ("CALL" if t["direction"] == "RISE" else "PUT")
    assert 1 <= t["duration_minutes"] <= 10 and t["agreement"] > 0.65
    assert t["rl_context"].startswith("RDBEAR|") and t["shadow"] == 1
    assert t["model_version"] == "rf-council-v2-agreement" and "Hidden Markov" in t["council_json"]
    assert bot.client.bought == []                         # shadow never buys
    assert bot.client.proposals[-1][1] == t["direction"]


def test_shadow_trade_settles_rise_fall_correctly_and_teaches_the_agent(bot, market):
    _feed_until_trade(bot, market)
    (t,) = bot.storage.recent_trades()
    entry = t["entry_price"]
    winning_exit = entry * (1.001 if t["direction"] == "RISE" else 0.999)
    bot.client.spots["RDBEAR"] = (winning_exit, int(time.time()))
    bot.storage.engine.dispose()
    with bot.storage.engine.begin() as c:
        from sqlalchemy import text
        c.execute(text("update trades set expires_at = :e"), {"e": time.time() - 30})

    async def resolve():
        task = asyncio.create_task(bot._shadow_resolver_loop())
        await asyncio.sleep(0.3)
        bot._stop.set()
        await task
    asyncio.run(resolve())
    (t2,) = bot.storage.recent_trades()
    assert t2["result"] == "WIN" and t2["profit_loss"] > 0
    assert bot.agent.trades == 1 and not bot.open_positions
    won = bot.agent.won[t["rl_context"]][t["duration_minutes"] - 1]
    assert won == pytest.approx(1.0)


def test_live_buy_settles_once_and_rewards_the_agent_once(bot, market):
    bot.cfg.shadow_mode = False
    _feed_until_trade(bot, market)
    (t,) = bot.storage.recent_trades()
    assert t["shadow"] == 0 and bot.client.bought and t["contract_id"] == "C1"
    cb = bot.client.subscribed["C1"]
    sold = {"proposal_open_contract": {"is_sold": 1, "status": "lost", "profit": -t["stake"], "exit_tick": 1.0}}

    async def deliver():
        cb(sold)
        cb(sold)                                           # duplicate delivery
        await asyncio.sleep(0)
    asyncio.run(deliver())
    (t2,) = bot.storage.recent_trades()
    assert t2["result"] == "LOSS" and bot.agent.trades == 1
    assert bot.agent.lost[t["rl_context"]][t["duration_minutes"] - 1] == pytest.approx(1.0)


def test_refused_quote_is_journaled_and_backs_off(bot, market):
    bot.client.payout_x = 1.2                              # below the 1.5x floor
    _feed_until_trade(bot, market, limit=60)
    assert not bot.storage.recent_trades()
    with bot.storage.engine.begin() as c:
        from sqlalchemy import text
        reasons = [r[0] for r in c.execute(text("select rejection_reason from rejected_signals"))]
    assert reasons and reasons[0].startswith("QUOTE REFUSED")
    assert bot._next_allowed["RDBEAR"] > time.time()


def test_ticks_close_minutes_and_gaps_are_backfilled(bot, market):
    calls = []

    async def fake_close(symbol, minute_start, close):
        calls.append((minute_start, close))
    bot._on_minute_close = fake_close
    spawned = []
    bot._spawn = lambda coro, name: (spawned.append(name), asyncio.run(coro))
    bot._on_tick("RDBEAR", {"tick": {"quote": 100.0, "epoch": NOW + 5}})
    bot._on_tick("RDBEAR", {"tick": {"quote": 101.0, "epoch": NOW + 58}})
    bot._on_tick("RDBEAR", {"tick": {"quote": 102.0, "epoch": NOW + 61}})   # new minute
    assert calls == [(NOW, 101.0)]                         # close = last price of the finished minute

    async def gap():
        before = bot.councils["RDBEAR"].t
        bot._last_fed["RDBEAR"] = NOW - 10 * 60
        bot.client.closes = list(market[:3000])
        await bot._feed_minutes("RDBEAR", NOW + 60 * 2, 1000.0)
        return bot.councils["RDBEAR"].t - before
    fed = asyncio.run(gap())
    assert fed >= 2                                        # missed minutes + the new close


def test_ambiguous_buy_matches_only_our_call_or_put(bot):
    since = time.time() - 5
    bot.client.portfolio_contracts = [
        {"contract_id": "X1", "symbol": "RDBEAR", "contract_type": "EXPIRYRANGE", "purchase_time": time.time(),
         "buy_price": 0.35, "payout": 0.66},
        {"contract_id": "X2", "symbol": "RDBEAR", "contract_type": "PUT", "purchase_time": time.time(),
         "buy_price": 1.00, "payout": 1.9},
        {"contract_id": "X3", "symbol": "RDBEAR", "contract_type": "CALL", "purchase_time": time.time(),
         "buy_price": 0.35, "payout": 0.66},
    ]
    found = asyncio.run(bot._reconcile_ambiguous_buy("RDBEAR", since, stake=0.35, payout=0.66))
    assert found["contract_id"] == "X3"


def test_restart_restores_positions_and_rebuilds_the_agent(bot):
    now = time.time()
    base = {"symbol": "RDBEAR", "stake": 0.35, "payout": 0.66, "duration_minutes": 3, "direction": "RISE",
            "rl_context": "RDBEAR|firm|agree", "opened_at": now - 100, "shadow": 1, "entry_price": 1000.0}
    bot.storage.record_trade({**base, "trade_id": "a", "expires_at": now - 50})
    bot.storage.settle_trade("a", "WIN", 0.31)
    bot.storage.record_trade({**base, "trade_id": "b", "expires_at": now + 100})
    asyncio.run(bot._restore_open_positions())
    bot._rebuild_agent()
    assert bot.open_positions == {"b": "RDBEAR"} and bot._open_meta["b"][0] == "RDBEAR|firm|agree"
    assert bot.agent.trades == 1 and bot.agent.won["RDBEAR|firm|agree"][2] == pytest.approx(1.0)


def test_stats_show_the_council_and_the_agent(bot, market):
    _feed_until_trade(bot, market, limit=5)
    s = bot.stats()
    c = s["council"]["RDBEAR"]
    assert len(c["models_at_6m"]) == 13 and c["regime"]
    assert set(c["agreement_by_length"]) == set(range(1, 11))
    assert "trades_learned" in s["reward_agent"] and s["bot"] == "RF Rise/Fall council"


def test_history_is_fetched_backwards_in_pages_until_full(bot, market):
    bot.client.closes = list(market[:3200])
    got = asyncio.run(bot._history("RDBEAR", 3000))
    assert len(got) == 3000 and bot.client.candle_requests == 2       # 2000 + 1000
    epochs = [c["epoch"] for c in got]
    assert epochs == sorted(epochs) and len(set(epochs)) == 3000
    assert np.diff(epochs).max() == 60                                # no holes between pages


def test_history_stops_when_deriv_has_no_older_data(bot, market):
    bot.client.closes = list(market[:2500])
    bot.client.candle_requests = 0
    got = asyncio.run(bot._history("RDBEAR", 10080))
    assert len(got) == 2500 and bot.client.candle_requests <= 3


def test_warm_up_trains_on_the_full_history(bot, market):
    from app.council.council import Council
    bot.councils["RDBEAR"] = Council(D=10)
    bot.client.closes = list(market[:3200])
    bot.cfg.council_history_minutes = 3100
    asyncio.run(bot._warm_council("RDBEAR"))
    assert bot.councils["RDBEAR"].t == 3100                         # forming candle excluded


def test_health_is_ok_while_warming_and_goes_stale_after(bot):
    from app.state_machine import State
    assert bot.is_healthy() == (True, "starting: INITIALIZING")   # councils still training
    bot.sm.transition(State.READY)
    bot.client.last_message_at = time.time() - 1000
    assert bot.is_healthy()[0] is False

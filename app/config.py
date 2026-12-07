"""
Central configuration for RF (Rise/Fall council bot). Everything secret or
environment-specific comes from env vars so the same image runs unmodified
on Railway. Connection, database, staking and safety settings use the same
variable names as QE, so an existing QE setup carries over.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import List


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _env_list(name: str, default: List[str]) -> List[str]:
    val = os.getenv(name)
    if not val:
        return default
    return [s.strip() for s in val.split(",") if s.strip()]


def parse_durations(raw: str) -> List[int]:
    """'1-10' or '1,2,5' or '3-7,10' -> sorted minutes."""
    out = set()
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = (int(x) for x in part.split("-", 1))
            out.update(range(min(a, b), max(a, b) + 1))
        else:
            out.add(int(part))
    return sorted(d for d in out if d >= 1)


@dataclass
class StakingConfig:
    # "xml_martingale" (the XML's ladder) or "fixed"
    mode: str = field(default_factory=lambda: os.getenv("STAKING_MODE", "xml_martingale"))
    # [XML] First Stake = 1
    first_stake: float = float(os.getenv("FIRST_STAKE", "1.0"))
    minimum_stake: float = float(os.getenv("STAKING_MINIMUM_STAKE", "0.35"))
    # [ADDED] hard ceiling applied AFTER the ladder. The XML had none: with
    # first stake 1 / factor 1.5 / level 5 its top rung is 97.66. Set this to
    # 100 to reproduce the XML exactly.
    maximum_stake: float = float(os.getenv("STAKING_MAXIMUM_STAKE", "25.0"))
    # [XML] Martingale Factor = 1.5: each loss does Stake += Stake * factor,
    # i.e. the stake is multiplied by (1 + factor) = 2.5.
    martingale_factor: float = float(os.getenv("MARTINGALE_FACTOR", "1.5"))
    # [XML] Martingale Level = 5: escalate through the first 5 losses, then
    # drop back to the first stake until a win resets the streak.
    martingale_level: int = int(os.getenv("MARTINGALE_LEVEL", "5"))
    # [XML] Do Martingale After = 1: start escalating from the 1st loss.
    martingale_start: int = int(os.getenv("MARTINGALE_START", "1"))


@dataclass
class Config:
    # --- Deriv connection ---
    deriv_api_token: str = field(default_factory=lambda: os.getenv("DERIV_API_TOKEN", ""))
    deriv_app_id: str = field(default_factory=lambda: os.getenv("DERIV_APP_ID", "1089"))
    deriv_endpoint: str = field(
        default_factory=lambda: os.getenv("DERIV_WS_URL", "wss://ws.derivws.com/websockets/v3")
    )
    # DEMO is the only default that is safe; LIVE must be requested explicitly.
    account_mode: str = field(default_factory=lambda: os.getenv("DERIV_ACCOUNT_MODE", "DEMO").upper())

    # --- persistence ---
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", ""))
    sqlite_path: str = field(default_factory=lambda: os.getenv("SQLITE_PATH", "data/rf.db"))
    # own Postgres schema so RF never collides with QE/ER tables in one database
    db_schema: str = field(default_factory=lambda: os.getenv("DB_SCHEMA", "rf").strip())
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # --- market and contract ---
    symbols: List[str] = field(default_factory=lambda: _env_list("SYMBOLS", ["RDBULL", "RDBEAR"]))
    # contract lengths the council may choose from, in minutes
    durations: List[int] = field(default_factory=lambda: parse_durations(os.getenv("DURATIONS", "1-10")))
    # seconds between ticks for the Monte Carlo; 0 = measured from Deriv at startup
    tick_seconds: float = float(os.getenv("TICK_SECONDS", "0"))

    # --- council ---
    # 1-minute candles replayed at startup so the council arrives already
    # trained (5000 = about 3.5 days, Deriv's maximum per request)
    council_history_minutes: int = int(os.getenv("COUNCIL_HISTORY_MINUTES", "5000"))
    # pooled probability the chosen side must reach at a length for it to count
    council_min_prob: float = float(os.getenv("COUNCIL_MIN_PROB", "0.55"))
    # weight share of models that must be on that side
    council_min_agreement: float = float(os.getenv("COUNCIL_MIN_AGREEMENT", "0.60"))
    # settled predictions a length needs before the council trusts itself there
    council_min_scored: int = int(os.getenv("COUNCIL_MIN_SCORED", "300"))

    # --- Monte Carlo duration choice ---
    mc_paths: int = int(os.getenv("MC_PATHS", "20000"))
    # spread of the per-path drift factor ~ N(1, x^2): how much the council's
    # own drift estimate is doubted inside the simulation
    mc_drift_uncertainty: float = float(os.getenv("MC_DRIFT_UNCERTAINTY", "0.5"))
    # the Monte Carlo win probability at the chosen length must reach this
    mc_min_win_prob: float = float(os.getenv("MC_MIN_WIN_PROB", "0.55"))

    # --- quote sanity ---
    # never buy a quote paying less than this multiple of the stake
    min_payout_multiplier: float = float(os.getenv("MIN_PAYOUT_MULTIPLIER", "1.5"))
    # after a decision whose quote was refused, wait this long before the next
    quote_cooldown_seconds: float = float(os.getenv("QUOTE_COOLDOWN_SECONDS", "60"))
    # rest after every settled trade (0 = next minute close may trade again)
    trade_cooldown_seconds: float = float(os.getenv("TRADE_COOLDOWN_SECONDS", "0"))

    # --- session limits (UTC day, restart-safe, from the journal) ---
    target_profit: float = float(os.getenv("TARGET_PROFIT", "62"))
    stop_loss: float = float(os.getenv("STOP_LOSS", "200"))
    session_halt: bool = field(default_factory=lambda: _env_bool("SESSION_HALT", True))

    # --- risk rails ---
    max_concurrent_contracts: int = int(os.getenv("MAX_CONCURRENT_CONTRACTS", "1"))
    max_concurrent_per_symbol: int = 1
    max_daily_exposure: float = float(os.getenv("MAX_DAILY_EXPOSURE", "0"))   # 0 = no cap
    caution_cooldown_seconds: int = int(os.getenv("CAUTION_COOLDOWN_SECONDS", "120"))

    # --- execution ---
    # true = decide, log and settle against the real market, but never buy
    shadow_mode: bool = field(default_factory=lambda: _env_bool("SHADOW_MODE", True))
    scan_interval_seconds: float = float(os.getenv("SCAN_INTERVAL_SECONDS", "10"))
    health_port: int = int(os.getenv("PORT", "8080"))

    staking: StakingConfig = field(default_factory=StakingConfig)

    def is_live(self) -> bool:
        return self.account_mode == "LIVE"

    def validate(self) -> List[str]:
        problems = []
        if self.is_live() and not self.deriv_api_token:
            problems.append("LIVE mode requested but DERIV_API_TOKEN is not set.")
        if self.staking.mode not in ("xml_martingale", "fixed"):
            problems.append("STAKING_MODE must be 'xml_martingale' or 'fixed'.")
        if self.staking.first_stake < self.staking.minimum_stake:
            problems.append("FIRST_STAKE below STAKING_MINIMUM_STAKE.")
        if self.staking.maximum_stake < self.staking.first_stake:
            problems.append("STAKING_MAXIMUM_STAKE below FIRST_STAKE.")
        if self.staking.martingale_factor < 0:
            problems.append("MARTINGALE_FACTOR must be >= 0.")
        if not self.symbols:
            problems.append("SYMBOLS is empty.")
        if not self.durations or max(self.durations) > 60:
            problems.append("DURATIONS must list minutes between 1 and 60 (e.g. 1-10).")
        for name, v in (("COUNCIL_MIN_PROB", self.council_min_prob), ("MC_MIN_WIN_PROB", self.mc_min_win_prob)):
            if not 0.5 <= v < 1.0:
                problems.append(f"{name} must be between 0.50 and 1.")
        if not 0.0 <= self.council_min_agreement <= 1.0:
            problems.append("COUNCIL_MIN_AGREEMENT must be between 0 and 1.")
        if self.council_history_minutes < 600:
            problems.append("COUNCIL_HISTORY_MINUTES below 600: the regime model needs 10 hours to fit.")
        if self.mc_paths < 2000:
            problems.append("MC_PATHS must be at least 2000.")
        if self.min_payout_multiplier < 1.0:
            problems.append("MIN_PAYOUT_MULTIPLIER must be >= 1.0.")
        if self.db_schema and not re.fullmatch(r"[a-z_][a-z0-9_]*", self.db_schema):
            problems.append("DB_SCHEMA must be lowercase letters, digits and _ (e.g. rf).")
        return problems


def load_config() -> Config:
    return Config()

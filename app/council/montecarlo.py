"""
Duration selector: an advanced Monte Carlo of the next D minutes.

Once the council has chosen RISE or FALL, this simulates N price paths at
tick resolution and counts, for every contract length d = 1..D, how often the
chosen side would win (exit strictly above / below entry). Among the lengths
the council agreed on, the one with the highest simulated win rate is chosen;
a shorter length wins any near-tie (within one Monte Carlo standard error).
There is no minimum win rate: the Monte Carlo only ranks lengths.

What each path contains:
  * Drift  -- the models' weighted forecast, converted to an expected move
              per minute: E(d) = z(d) * sigma(d), spread across that minute's ticks.
  * Drift uncertainty -- every path scales that drift by its own random factor
              ~ N(1, DRIFT_UNCERTAINTY^2): the council's estimate is itself
              uncertain, and paths where the edge is weaker or absent are included.
  * GARCH volatility -- variance evolves minute by minute along each path
              (h' = w + a r^2 + b h), so a quiet market can wake up mid-contract.
  * Fat tails -- shocks are Student-t, with degrees of freedom fitted from the
              kurtosis of the last day of 1-minute returns.
  * Regime switching -- when the hidden Markov model is fitted, each path
              starts in a regime drawn from its current probabilities and
              switches regimes by its transition matrix, scaling volatility
              by that regime's volatility.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class DurationChoice:
    duration: int
    p_win: float
    se: float
    p_by_duration: list      # P(win) for d = 1..D
    paths: int
    steps_per_minute: int
    df: float


def student_df(r: np.ndarray) -> float:
    r = np.asarray(r, dtype=float)
    if len(r) < 60 or r.std() <= 0:
        return 30.0
    k = float(np.mean(((r - r.mean()) / r.std()) ** 4) - 3.0)
    return 30.0 if k <= 0.05 else float(np.clip(4.0 + 6.0 / k, 4.5, 30.0))


def choose_duration(council, direction: str, allowed: list[int], paths: int = 20000,
                    tick_seconds: float = 2.0, drift_uncertainty: float = 0.5,
                    seed: int | None = None) -> DurationChoice:
    v = council.view
    D = council.D
    rng = np.random.default_rng(seed)
    spm = max(1, min(60, int(round(60 / max(tick_seconds, 0.5)))))
    n = max(2000, int(paths))

    # the models' weighted forecast (not scaled by self-trust) -> expected
    # log move added during each minute
    expected = v.raw_z * v.sig                                     # E[move by d]
    per_minute = np.diff(np.concatenate([[0.0], expected]))

    vol = council.vol
    a, b = vol.a, vol.b
    vl = vol.v_long or vol.h or 1e-12
    w = (1 - a - b) * vl
    lp = np.fromiter(council.lp, dtype=float)
    df = student_df(np.diff(lp[-1441:]))
    tscale = math.sqrt((df - 2) / df) if df < 30 else 1.0

    hmm_model = council.hmm()
    hmm = hmm_model.hmm
    if hmm is not None and hmm_model.alpha is not None:
        avg_sd = float(hmm_model.alpha @ hmm.sd)
        vol_mult_by_state = hmm.sd / max(avg_sd, 1e-12)
        state = rng.choice(hmm.k, size=n, p=hmm_model.alpha / hmm_model.alpha.sum())
        cumA = np.cumsum(hmm.A, axis=1)
    else:
        vol_mult_by_state, state, cumA = None, None, None

    kappa = rng.normal(1.0, drift_uncertainty, size=n)
    h = np.full(n, vol.h or vl)
    x = np.zeros(n)
    wins = np.zeros(D)
    sign = 1.0 if direction == "RISE" else -1.0
    for d in range(D):
        mult = vol_mult_by_state[state] if state is not None else 1.0
        shocks = rng.standard_t(df, size=(n, spm)) * tscale if df < 30 else rng.standard_normal((n, spm))
        step_sd = (np.sqrt(h / spm) * mult)[:, None]
        r_min = (shocks * step_sd).sum(axis=1) + kappa * per_minute[d]
        x += r_min
        wins[d] = np.mean(sign * x > 0)
        h = w + a * r_min ** 2 + b * h
        if state is not None:
            u = rng.random(n)
            state = (u[:, None] > cumA[state]).sum(axis=1).clip(0, hmm.k - 1)

    se = np.sqrt(wins * (1 - wins) / n)
    cands = [d for d in allowed if 1 <= d <= D]
    best = max(cands, key=lambda d: wins[d - 1])
    chosen = min(d for d in cands if wins[d - 1] >= wins[best - 1] - se[best - 1])
    return DurationChoice(duration=chosen, p_win=float(wins[chosen - 1]), se=float(se[chosen - 1]),
                          p_by_duration=[round(float(p), 4) for p in wins], paths=n,
                          steps_per_minute=spm, df=df)

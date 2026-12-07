"""
The council: 12 models + a "no edge" baseline vote on every minute close.

Per model and per contract length d (1..D minutes), every minute:
  1. the model scores the next d minutes (see models.py);
  2. a CALIBRATOR turns the score into a probability of a rise. It is an
     online least-squares fit of the realised move (in sigma(d) units) on the
     score, with forgetting, so it learns how much each signal is worth and
     in which direction. Structural models start trusted (slope 1), indicator
     models start at zero trust (slope 0) and must earn it;
  3. when that prediction's d minutes have passed it is SETTLED: the
     calibrator learns from it and the model's running log-loss is updated.

Weighting (Hedge / multiplicative weights): w = exp(-eta * recent log-loss),
per model and per length, so models whose probabilities have been sharper
and right get louder; ones that have been wrong fade. The baseline always
says 50%; if every model is doing worse than "no idea", the baseline takes
the weight and the council stays out.

Pooling: logarithmic opinion pool, logit(P) = sum w * logit(p_model).
Agreement: the weight share of models (baseline excluded) on the same side.

Final calibration: the pooled probability is itself overconfident, because
the bot acts exactly when noise in the estimates looks strongest. So the
council keeps score of its OWN pooled calls too: realised move (in sigma
units) regressed on the pooled forecast, per length, with forgetting. The
slope (0..1.5) scales the pooled forecast before anything acts on it. If the
council's calls have been no better than chance, the slope goes to ~0 and
its probabilities collapse toward 50%.

DECISIONS USE AGREEMENT ONLY: a side is taken when more than COUNCIL_MIN_AGREEMENT
(65%) of the model weight agrees on it. Pooled probabilities and self-trust
are still computed and shown in /stats, but never gate a trade.

The council decides DIRECTION; montecarlo.py decides the DURATION.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from app.council.models import Ctx, HiddenMarkovRegimes, build_models
from app.council.volatility import GarchVol

BASELINE = "No-edge baseline (50%)"


def _norm_cdf(z):
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(z) / math.sqrt(2)))


@dataclass
class CouncilView:
    """Latest council output, one entry per contract length d = 1..D."""
    pooled: np.ndarray            # P(rise) for each d
    agreement: np.ndarray         # weight share agreeing with the pooled side
    probs: np.ndarray             # (models+1, D) each model's P(rise)
    weights: np.ndarray           # (models+1, D)
    drift_z: np.ndarray           # pooled expected move in sigma(d) units
    raw_pooled: np.ndarray        # P(rise) from the weighted models (what decisions use)
    raw_z: np.ndarray             # the same, as an expected move in sigma(d) units
    trust: np.ndarray             # self-trust per length -- reported in /stats only, never used to decide
    sig: np.ndarray               # sigma(d) forecast, log-return units
    price: float
    t: int


@dataclass
class Verdict:
    direction: str | None         # "RISE" | "FALL" | None
    reason: str
    strength: float = 0.0         # weighted mean P(chosen side) over trusted lengths
    agreement: float = 0.0
    eligible: list = field(default_factory=list)


class Council:
    def __init__(self, D: int = 10, history: int = 6000, eta: float = 1.0,
                 loss_halflife: float = 240.0, cal_halflife: float = 720.0,
                 prior_strength: float = 30.0, warmup: int = 120, trust_halflife: float = 2880.0):
        self.D = D
        self.models = build_models(D)
        self.names = [m.name for m in self.models] + [BASELINE]
        self.M = len(self.models)
        self.vol = GarchVol()
        self.lp: deque = deque(maxlen=history)
        self.t = 0
        self.eta = eta
        self.lam_loss = 0.5 ** (1 / loss_halflife)
        self.lam_cal = 0.5 ** (1 / cal_halflife)
        # self-trust remembers longer than the per-model calibrators (2 days vs
        # 12 hours) so one bad half-day can't switch the council off on its own
        self.lam_trust = 0.5 ** (1 / trust_halflife)
        self.k = prior_strength
        self.b0 = np.array([1.0 if m.structural else 0.0 for m in self.models])[:, None] * np.ones((1, D))
        self.sxy = np.zeros((self.M, D))
        self.sxx = np.zeros((self.M, D))
        self.loss = np.zeros((self.M + 1, D))
        self.hits = np.zeros((self.M + 1, D))       # recency-weighted hit counts
        self.seen = np.zeros((self.M + 1, D))
        self.scored = np.zeros(D, dtype=int)
        # prior: "half the pooled forecast is real", worth ~50 settled calls
        self.pool_prior_slope, self.pool_prior_n = 0.5, 50.0
        self.pxy = np.zeros(D)
        self.pxx = np.zeros(D)
        self.pzz = np.full(D, 0.01)          # running mean of raw_z^2, sets the prior's scale
        self.pending: deque = deque(maxlen=D + 1)
        self.warmup = warmup
        self.view: CouncilView | None = None

    # ---------------------------------------------------------------- core
    def hmm(self) -> HiddenMarkovRegimes:
        return next(m for m in self.models if isinstance(m, HiddenMarkovRegimes))

    def _ctx(self) -> Ctx:
        lp = np.fromiter(self.lp, dtype=float)
        return Ctx(lp=lp, r=np.diff(lp), sig=self.vol.horizon_sigmas(self.D),
                   sigma1=self.vol.sigma1, D=self.D, t=self.t)

    def update(self, close: float) -> CouncilView | None:
        """Feed one 1-minute close. Settles matured predictions, updates every
        model, and (after warm-up) publishes a new view."""
        if not close or close <= 0 or not math.isfinite(close):
            return self.view
        x = math.log(close)
        if self.lp:
            self.vol.update(x - self.lp[-1])
        self.lp.append(x)
        self.t += 1
        self._settle(x)
        if len(self.lp) < 61:
            return None
        ctx = self._ctx()
        for m in self.models:
            m.step(ctx)
        if self.t < self.warmup:
            return None
        scores = np.vstack([np.nan_to_num(m.score(ctx), nan=0.0, posinf=0.0, neginf=0.0) for m in self.models])
        slope = np.clip((self.sxy + self.k * self.b0) / (self.sxx + self.k), -3, 3)
        zcal = np.clip(slope * scores, -3, 3)
        probs = np.clip(_norm_cdf(zcal), 0.02, 0.98)
        probs = np.vstack([probs, np.full((1, self.D), 0.5)])
        rel = self.loss - self.loss.min(axis=0, keepdims=True)
        w = np.exp(-self.eta * rel)
        w /= w.sum(axis=0, keepdims=True)
        logit = np.log(probs / (1 - probs))
        raw = 1 / (1 + np.exp(-(w * logit).sum(axis=0)))
        raw_z = np.array([_ppf_scalar(p) for p in raw])
        trust = self.pool_slope()
        drift_z = trust * raw_z
        pooled = np.clip(_norm_cdf(drift_z), 0.02, 0.98)
        # agreement is measured against the council's raw lean, so it stays
        # meaningful even when self-trust has pulled the probability to 50%
        side = np.sign(raw - 0.5)
        agree_mask = np.sign(probs[:-1] - 0.5) == side[None, :]
        wm = w[:-1]
        agreement = (wm * agree_mask).sum(axis=0) / np.maximum(wm.sum(axis=0), 1e-12)
        self.pending.append({"t": self.t, "lp": x, "sig": ctx.sig.copy(), "scores": scores,
                             "probs": probs, "aux": [m.aux() for m in self.models], "raw_z": raw_z})
        self.view = CouncilView(pooled=pooled, agreement=agreement, probs=probs, weights=w,
                                drift_z=drift_z, sig=ctx.sig, price=close, t=self.t,
                                raw_pooled=raw, raw_z=raw_z, trust=trust)
        return self.view

    def _settle(self, x_now: float) -> None:
        for e in self.pending:
            d = self.t - e["t"]
            if not 1 <= d <= self.D:
                continue
            move = x_now - e["lp"]
            if move == 0:
                continue                      # Deriv counts a tie as a loss for both sides; skip it
            up = move > 0
            j = d - 1
            zr = move / e["sig"][j]
            s = e["scores"][:, j]
            self.sxy[:, j] = self.lam_cal * self.sxy[:, j] + s * zr
            self.sxx[:, j] = self.lam_cal * self.sxx[:, j] + s * s
            p = e["probs"][:, j]
            ll = -np.log(p if up else 1 - p)
            self.loss[:, j] = self.lam_loss * self.loss[:, j] + ll
            hit = (p > 0.5) == up
            self.hits[:, j] = self.lam_loss * self.hits[:, j] + hit
            self.seen[:, j] = self.lam_loss * self.seen[:, j] + (p != 0.5)
            for m, a in zip(self.models, e["aux"]):
                if a is not None:
                    m.learn(d, a, up)
            self.pxy[j] = self.lam_trust * self.pxy[j] + e["raw_z"][j] * zr
            self.pxx[j] = self.lam_trust * self.pxx[j] + e["raw_z"][j] ** 2
            self.pzz[j] = 0.99 * self.pzz[j] + 0.01 * e["raw_z"][j] ** 2
            self.scored[j] += 1

    def pool_slope(self) -> np.ndarray:
        """How much of the pooled forecast has held up, per length (1 = all)."""
        k = self.pool_prior_n * self.pzz
        return np.clip((self.pxy + k * self.pool_prior_slope) / (self.pxx + k), 0.0, 1.5)

    # ------------------------------------------------------------ decision
    def verdict(self, min_agreement: float, min_scored: int, durations: list[int]) -> Verdict:
        """Rise, fall or wait, decided by AGREEMENT alone: a length qualifies
        when more than `min_agreement` of the model weight (baseline excluded)
        sits on the same side. The side with the most qualifying agreement
        wins; its qualifying lengths go to the Monte Carlo."""
        v = self.view
        if v is None:
            return Verdict(None, "COUNCIL WARMING UP")
        ready = [d for d in durations if self.scored[d - 1] >= min_scored]
        if not ready:
            need = max(0, min_scored - int(max(self.scored[d - 1] for d in durations)))
            return Verdict(None, f"COUNCIL LEARNING ({need} more settled predictions needed)")
        votes = {"RISE": [], "FALL": []}
        best = None
        for d in ready:
            raw, agree = float(v.raw_pooled[d - 1]), float(v.agreement[d - 1])
            if raw == 0.5:
                continue
            side = "RISE" if raw > 0.5 else "FALL"
            if best is None or agree > best[2]:
                best = (side, d, agree)
            if agree > min_agreement:
                votes[side].append((d, agree, max(raw, 1 - raw)))
        if not votes["RISE"] and not votes["FALL"]:
            if best is None:
                return Verdict(None, "NO LEAN: the models are split evenly")
            return Verdict(None, f"AGREEMENT {best[2]:.0%} (needs more than {min_agreement:.0%}; "
                                 f"best {best[0]} {best[1]}m)")
        score = {side: sum(a for _, a, _ in vs) for side, vs in votes.items()}
        direction = "RISE" if score["RISE"] >= score["FALL"] else "FALL"
        chosen = votes[direction]
        return Verdict(direction, "COUNCIL AGREES",
                       strength=float(np.mean([p for _, _, p in chosen])),
                       agreement=float(np.mean([a for _, a, _ in chosen])),
                       eligible=[d for d, _, _ in chosen])

    # ------------------------------------------------------------- reports
    def leaderboard(self, d: int, top: int = 13) -> list[dict]:
        if self.view is None:
            return []
        j = d - 1
        acc = np.where(self.seen[:, j] > 0, self.hits[:, j] / np.maximum(self.seen[:, j], 1e-9), np.nan)
        rows = [{"model": n, "weight": round(float(self.view.weights[i, j]), 3),
                 "p_rise": round(float(self.view.probs[i, j]), 3),
                 "recent_hit_rate": None if np.isnan(acc[i]) else round(float(acc[i]), 3)}
                for i, n in enumerate(self.names)]
        return sorted(rows, key=lambda r: -r["weight"])[:top]


def _ppf_scalar(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    from app.council.models import _norm_ppf
    return float(_norm_ppf(np.array([p]))[0])

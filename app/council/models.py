"""
The council's models. Every model sees the same market state each minute and
returns, for every contract length d = 1..D minutes, a SCORE: its forecast of
the move over d minutes, in units of the forecast volatility sigma(d).

  score > 0  -> expects a rise,  score < 0 -> expects a fall.

"Structural" models (drift, OU, HMM, changepoint, Kalman, AR, learner) produce
a real expected move, so their score starts trusted as-is. "Indicator" models
(momentum, RSI, Bollinger, MACD, Hurst switch) produce a signal on an
arbitrary scale with no known sign, so the council starts them at zero trust
and LEARNS from outcomes how much (and in which direction) each one is worth
(see council.Calibrator). Either way, the council then weights every model by
how well its probabilities have scored on settled outcomes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Ctx:
    """Market state at the close of the current minute."""
    lp: np.ndarray        # log closes, oldest first, current minute last
    r: np.ndarray         # 1-minute log returns (len(lp) - 1)
    sig: np.ndarray       # forecast sigma(d) for d = 1..D
    sigma1: float         # forecast 1-minute sigma
    D: int
    t: int                # minutes seen so far


def _ema_alpha(halflife: float) -> float:
    return 1 - 0.5 ** (1 / halflife)


class Model:
    name = "model"
    structural = True

    def step(self, ctx: Ctx) -> None:
        """Absorb the newest minute."""

    def score(self, ctx: Ctx) -> np.ndarray:
        raise NotImplementedError

    def aux(self):
        """Anything the model needs back when its prediction settles."""
        return None

    def learn(self, d: int, aux, up: bool) -> None:
        """Called when a d-minute prediction it made settles."""


# 1 ------------------------------------------------------------------------
class GBMDrift(Model):
    """Geometric Brownian motion with a Bayesian drift: an exponentially
    weighted mean return, shrunk toward zero by how little data backs it.
    P(rise over d) = N(mu * d / sigma(d))."""
    name = "GBM drift (Bayesian)"

    def __init__(self, halflife: float = 60.0, prior_strength: float = 400.0):
        self.a = _ema_alpha(halflife)
        self.n_eff = 2 / self.a - 1
        self.k = prior_strength
        self.mu = 0.0

    def step(self, ctx):
        if len(ctx.r):
            self.mu += self.a * (ctx.r[-1] - self.mu)

    def score(self, ctx):
        mu_post = self.mu * self.n_eff / (self.n_eff + self.k)
        d = np.arange(1, ctx.D + 1)
        return mu_post * d / ctx.sig


# 2 ------------------------------------------------------------------------
class TimeSeriesMomentum(Model):
    """Average of past moves over 5, 15, 30 and 60 minutes, each in its own
    standard deviations. Whether it means 'continue' or 'reverse' is learned."""
    name = "Time-series momentum"
    structural = False
    LOOKBACKS = (5, 15, 30, 60)

    def score(self, ctx):
        zs = [(ctx.lp[-1] - ctx.lp[-1 - L]) / (ctx.sigma1 * math.sqrt(L))
              for L in self.LOOKBACKS if len(ctx.lp) > L]
        return np.full(ctx.D, float(np.mean(zs)) if zs else 0.0)


# 3 ------------------------------------------------------------------------
class OrnsteinUhlenbeck(Model):
    """Mean reversion: the gap x between price and its 30-minute average decays
    as x * phi^d, so the expected move over d minutes is (phi^d - 1) * x.
    phi is re-estimated every 15 minutes by AR(1) least squares."""
    name = "Ornstein-Uhlenbeck reversion"

    def __init__(self, halflife: float = 30.0, window: int = 360, refit_every: int = 15):
        self.a = _ema_alpha(halflife)
        self.ema = None
        self.xs: list[float] = []
        self.phi = 0.99
        self.window, self.refit_every = window, refit_every

    def step(self, ctx):
        p = ctx.lp[-1]
        self.ema = p if self.ema is None else self.ema + self.a * (p - self.ema)
        self.xs.append(p - self.ema)
        if len(self.xs) > self.window + 1:
            self.xs = self.xs[-(self.window + 1):]
        if ctx.t % self.refit_every == 0 and len(self.xs) > 60:
            x = np.array(self.xs)
            den = float(np.dot(x[:-1], x[:-1]))
            if den > 0:
                self.phi = float(np.clip(np.dot(x[:-1], x[1:]) / den, 0.0, 0.9999))

    @property
    def gap(self) -> float:
        return self.xs[-1] if self.xs else 0.0

    def score(self, ctx):
        d = np.arange(1, ctx.D + 1)
        return (self.phi ** d - 1) * self.gap / ctx.sig


# 4 ------------------------------------------------------------------------
class GaussianHMM:
    """K hidden regimes, each with its own drift and volatility, switching by
    a Markov chain. Baum-Welch (EM) with scaled forward-backward."""

    def __init__(self, k: int):
        self.k = k

    def _emis(self, x):
        z = (x[:, None] - self.mu[None, :]) / self.sd[None, :]
        return np.exp(-0.5 * z * z) / (self.sd[None, :] * math.sqrt(2 * math.pi)) + 1e-300

    def emis1(self, x: float) -> np.ndarray:
        z = (x - self.mu) / self.sd
        return np.exp(-0.5 * z * z) / (self.sd * math.sqrt(2 * math.pi)) + 1e-300

    def fit(self, x: np.ndarray, iters: int = 30):
        k, n = self.k, len(x)
        self.mu = np.quantile(x, np.linspace(0.15, 0.85, k)).astype(float)
        self.sd = np.full(k, x.std() + 1e-12)
        off = 0.03 / (k - 1)
        self.A = np.full((k, k), off) + np.eye(k) * (0.97 - off)
        self.pi = np.full(k, 1 / k)
        for _ in range(iters):
            B = self._emis(x)
            alpha, c = np.zeros((n, k)), np.zeros(n)
            alpha[0] = self.pi * B[0]
            c[0] = alpha[0].sum(); alpha[0] /= c[0]
            for t in range(1, n):
                alpha[t] = (alpha[t - 1] @ self.A) * B[t]
                c[t] = alpha[t].sum(); alpha[t] /= c[t]
            beta = np.ones((n, k))
            for t in range(n - 2, -1, -1):
                beta[t] = (self.A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
            gamma = alpha * beta
            gamma /= gamma.sum(1, keepdims=True)
            xi = (alpha[:-1, :, None] * self.A[None] * (B[1:] * beta[1:])[:, None, :]) / c[1:, None, None]
            self.pi = gamma[0]
            self.A = xi.sum(0) / xi.sum(0).sum(1, keepdims=True)
            w = gamma.sum(0) + 1e-12
            self.mu = (gamma * x[:, None]).sum(0) / w
            self.sd = np.sqrt((gamma * (x[:, None] - self.mu) ** 2).sum(0) / w) + 1e-12
        return self


class HiddenMarkovRegimes(Model):
    """3-regime hidden Markov model (bull / bear / flat, each with its own
    drift and volatility). Refitted every 6 hours on the last 2 days; between
    refits the current regime is filtered forward minute by minute. Expected
    move over d = sum over k=1..d of P(regime in k minutes) . regime drifts."""
    name = "Hidden Markov regimes"

    def __init__(self, k: int = 3, window: int = 2880, refit_every: int = 360, min_fit: int = 600):
        self.k, self.window, self.refit_every, self.min_fit = k, window, refit_every, min_fit
        self.hmm: GaussianHMM | None = None
        self.alpha = None
        self.since_fit = 0

    def step(self, ctx):
        self.since_fit += 1
        if (self.hmm is None and len(ctx.r) >= self.min_fit) or \
           (self.hmm is not None and self.since_fit >= self.refit_every):
            x = ctx.r[-self.window:]
            try:
                self.hmm = GaussianHMM(self.k).fit(x)
                a = self.hmm.pi.copy()
                for v in x[-240:]:                       # re-filter the recent past
                    a = (a @ self.hmm.A) * self.hmm.emis1(v)
                    a /= a.sum()
                self.alpha = a
            except Exception:  # noqa: BLE001 -- a failed refit keeps the old model
                pass
            self.since_fit = 0
            return
        if self.hmm is not None and len(ctx.r):
            a = (self.alpha @ self.hmm.A) * self.hmm.emis1(ctx.r[-1])
            s = a.sum()
            self.alpha = a / s if s > 0 and np.isfinite(s) else self.hmm.pi.copy()

    def regime_summary(self) -> str:
        if self.hmm is None:
            return "not fitted yet"
        i = int(np.argmax(self.alpha))
        return f"drift {self.hmm.mu[i] * 1e4:+.2f}bp/min p={self.alpha[i]:.2f}"

    def score(self, ctx):
        if self.hmm is None:
            return np.zeros(ctx.D)
        p, total, out = self.alpha, 0.0, np.zeros(ctx.D)
        for k in range(ctx.D):
            p = p @ self.hmm.A
            total += float(p @ self.hmm.mu)
            out[k] = total
        return out / ctx.sig


# 5 ------------------------------------------------------------------------
class BayesianChangepoint(Model):
    """Adams-MacKay Bayesian online changepoint detection. Tracks a probability
    for every possible 'minutes since the last regime change' and the drift
    estimated within each; the forecast drift is their probability-weighted
    average, so it re-learns quickly right after a change."""
    name = "Bayesian changepoint"

    def __init__(self, hazard_minutes: float = 60.0, max_run: int = 360, prior_sd_mult: float = 0.3):
        self.H = 1 / hazard_minutes
        self.R = max_run
        self.prior_mult = prior_sd_mult
        self.P = np.array([1.0])
        self.m = np.array([0.0])
        self.v = None

    def step(self, ctx):
        if not len(ctx.r):
            return
        x, s2 = ctx.r[-1], ctx.sigma1 ** 2
        v0 = (self.prior_mult * ctx.sigma1) ** 2
        if self.v is None:
            self.v = np.array([v0])
        pred_var = self.v + s2
        pred = np.exp(-0.5 * (x - self.m) ** 2 / pred_var) / np.sqrt(2 * math.pi * pred_var)
        growth = self.P * pred * (1 - self.H)
        cp = float(np.sum(self.P * pred * self.H))
        v_new = 1 / (1 / self.v + 1 / s2)
        m_new = v_new * (self.m / self.v + x / s2)
        P = np.concatenate([[cp], growth])[: self.R]
        tot = P.sum()
        self.P = P / tot if tot > 0 and np.isfinite(tot) else np.array([1.0])
        self.m = np.concatenate([[0.0], m_new])[: len(self.P)]
        self.v = np.concatenate([[v0], v_new])[: len(self.P)]

    def score(self, ctx):
        drift = float(np.dot(self.P, self.m))
        return drift * np.arange(1, ctx.D + 1) / ctx.sig


# 6 ------------------------------------------------------------------------
class KalmanTrend(Model):
    """Kalman filter on a local linear trend (hidden level + hidden slope).
    Forecast move = slope * d, with the slope's own uncertainty added."""
    name = "Kalman trend"

    def __init__(self):
        self.x = None
        self.P = None

    def step(self, ctx):
        y, s1 = ctx.lp[-1], ctx.sigma1
        if self.x is None:
            self.x = np.array([y, 0.0])
            self.P = np.diag([s1 ** 2, (0.1 * s1) ** 2])
            return
        F = np.array([[1.0, 1.0], [0.0, 1.0]])
        Q = np.diag([s1 ** 2 * 0.8, (0.02 * s1) ** 2])
        R = (0.3 * s1) ** 2
        x = F @ self.x
        P = F @ self.P @ F.T + Q
        S = P[0, 0] + R
        K = P[:, 0] / S
        self.x = x + K * (y - x[0])
        self.P = P - np.outer(K, P[0, :])

    def score(self, ctx):
        if self.x is None:
            return np.zeros(ctx.D)
        d = np.arange(1, ctx.D + 1)
        var = ctx.sig ** 2 + self.P[1, 1] * d ** 2
        return self.x[1] * d / np.sqrt(var)


# 7 ------------------------------------------------------------------------
class AutoRegressive(Model):
    """AR(5) on 1-minute returns (Yule-Walker, refitted every 15 minutes on
    the last 12 hours); the d-minute forecast iterates the recursion forward."""
    name = "AR(5) autoregression"

    def __init__(self, order: int = 5, window: int = 720, refit_every: int = 15):
        self.p, self.window, self.refit_every = order, window, refit_every
        self.phi = np.zeros(order)
        self.mean = 0.0

    def step(self, ctx):
        if ctx.t % self.refit_every or len(ctx.r) < 120:
            return
        x = ctx.r[-self.window:]
        self.mean = float(x.mean())
        x = x - self.mean
        n = len(x)
        acov = np.array([np.dot(x[: n - k], x[k:]) / n for k in range(self.p + 1)])
        if acov[0] <= 0:
            return
        T = np.array([[acov[abs(i - j)] for j in range(self.p)] for i in range(self.p)])
        try:
            self.phi = np.linalg.solve(T, acov[1:])
        except np.linalg.LinAlgError:
            pass

    def score(self, ctx):
        hist = list(ctx.r[-self.p:] - self.mean)[::-1]       # newest first
        if len(hist) < self.p:
            return np.zeros(ctx.D)
        out, total = np.zeros(ctx.D), 0.0
        for k in range(ctx.D):
            nxt = float(np.dot(self.phi, hist[: self.p]))
            total += nxt + self.mean
            out[k] = total
            hist.insert(0, nxt)
        return out / ctx.sig


# 8 ------------------------------------------------------------------------
class RSIModel(Model):
    """Wilder RSI(14) on 1-minute closes. Signal = (50 - RSI) / 25: positive
    when oversold. Classic use is 'oversold -> rise'; the sign is learned."""
    name = "RSI(14)"
    structural = False

    def __init__(self, period: int = 14):
        self.n = period
        self.up = self.dn = None

    def step(self, ctx):
        if not len(ctx.r):
            return
        g, l = max(ctx.r[-1], 0.0), max(-ctx.r[-1], 0.0)
        if self.up is None:
            self.up, self.dn = g, l
        else:
            self.up = (self.up * (self.n - 1) + g) / self.n
            self.dn = (self.dn * (self.n - 1) + l) / self.n

    @property
    def rsi(self) -> float:
        if not self.up and not self.dn:
            return 50.0
        return 100.0 - 100.0 / (1.0 + (self.up / self.dn if self.dn else 1e9))

    def score(self, ctx):
        return np.full(ctx.D, (50.0 - self.rsi) / 25.0)


# 9 ------------------------------------------------------------------------
class BollingerModel(Model):
    """Bollinger(20, 2): how many band-widths price sits from its 20-minute
    average. Signal = -z (classic reading: stretched up -> come back down)."""
    name = "Bollinger bands"
    structural = False

    def zscore(self, ctx) -> float:
        w = ctx.lp[-20:]
        sd = w.std()
        return float((ctx.lp[-1] - w.mean()) / sd) if len(w) >= 20 and sd > 0 else 0.0

    def score(self, ctx):
        return np.full(ctx.D, -self.zscore(ctx))


# 10 -----------------------------------------------------------------------
class MACDModel(Model):
    """MACD(12, 26, 9) histogram on log price, scaled by 1-minute volatility."""
    name = "MACD"
    structural = False

    def __init__(self):
        self.e12 = self.e26 = self.sig9 = None

    def step(self, ctx):
        p = ctx.lp[-1]
        if self.e12 is None:
            self.e12 = self.e26 = p
            self.sig9 = 0.0
            return
        self.e12 += (2 / 13) * (p - self.e12)
        self.e26 += (2 / 27) * (p - self.e26)
        self.sig9 += (2 / 10) * ((self.e12 - self.e26) - self.sig9)

    def hist(self, ctx) -> float:
        if self.e12 is None:
            return 0.0
        return ((self.e12 - self.e26) - self.sig9) / max(ctx.sigma1, 1e-12)

    def score(self, ctx):
        return np.full(ctx.D, self.hist(ctx))


# 11 -----------------------------------------------------------------------
class HurstSwitch(Model):
    """Variance ratio VR(5) over the last 4 hours gives a Hurst exponent
    H = 0.5 + ln(VR) / (2 ln 5). H > 0.5 means moves have been persisting, so
    follow the last 5 minutes; H < 0.5 means they've been reversing, so fade
    them. Signal = 2(H - 0.5) x (5-minute move in sigmas)."""
    name = "Hurst / variance-ratio switch"
    structural = False

    def __init__(self, q: int = 5, window: int = 240, refit_every: int = 5):
        self.q, self.window, self.refit_every = q, window, refit_every
        self.H = 0.5

    def step(self, ctx):
        if ctx.t % self.refit_every or len(ctx.r) < self.window:
            return
        r = ctx.r[-self.window:]
        v1 = r.var()
        c = np.concatenate([[0.0], np.cumsum(r)])
        rq = c[self.q:] - c[:-self.q]
        if v1 > 0:
            vr = max(rq.var() / (self.q * v1), 1e-6)
            self.H = float(np.clip(0.5 + math.log(vr) / (2 * math.log(self.q)), 0.0, 1.0))

    def mom(self, ctx) -> float:
        if len(ctx.lp) <= self.q:
            return 0.0
        return (ctx.lp[-1] - ctx.lp[-1 - self.q]) / (ctx.sigma1 * math.sqrt(self.q))

    def score(self, ctx):
        return np.full(ctx.D, 2 * (self.H - 0.5) * self.mom(ctx))


# 12 -----------------------------------------------------------------------
class LogisticLearner(Model):
    """Machine learning: online logistic regression, one per contract length,
    on a feature vector built from the other models' readings (momentum at 3
    horizons, Bollinger z, RSI, MACD, OU gap, Hurst). Trained by stochastic
    gradient descent every time one of its predictions settles."""
    name = "Logistic learner (ML)"

    def __init__(self, D: int, peers: dict, lr: float = 0.02, l2: float = 1e-4):
        self.peers = peers
        self.lr, self.l2 = lr, l2
        self.W = np.zeros((D, 9))
        self._f = np.zeros(9)

    def features(self, ctx) -> np.ndarray:
        def mom(L):
            return (ctx.lp[-1] - ctx.lp[-1 - L]) / (ctx.sigma1 * math.sqrt(L)) if len(ctx.lp) > L else 0.0
        f = np.array([
            1.0, mom(5), mom(15), mom(60),
            self.peers["boll"].zscore(ctx),
            (50.0 - self.peers["rsi"].rsi) / 25.0,
            self.peers["macd"].hist(ctx),
            self.peers["ou"].gap / max(ctx.sigma1, 1e-12) / 10.0,
            2 * (self.peers["hurst"].H - 0.5),
        ])
        return np.clip(f, -5, 5)

    def score(self, ctx):
        self._f = self.features(ctx)
        p = 1 / (1 + np.exp(-(self.W @ self._f)))
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return _norm_ppf(p)

    def aux(self):
        return self._f

    def learn(self, d, aux, up):
        w = self.W[d - 1]
        p = 1 / (1 + math.exp(-float(w @ aux)))
        self.W[d - 1] = w - self.lr * ((p - (1.0 if up else 0.0)) * aux + self.l2 * w)


def _norm_ppf(p: np.ndarray) -> np.ndarray:
    """Inverse standard normal CDF (Acklam's rational approximation)."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    dd = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    p = np.asarray(p, dtype=float)
    out = np.empty_like(p)
    lo, hi = p < 0.02425, p > 1 - 0.02425
    mid = ~(lo | hi)
    q = np.sqrt(-2 * np.log(p[lo]))
    out[lo] = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((dd[0]*q+dd[1])*q+dd[2])*q+dd[3])*q+1)
    q = p[mid] - 0.5
    r = q * q
    out[mid] = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    q = np.sqrt(-2 * np.log(1 - p[hi]))
    out[hi] = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((dd[0]*q+dd[1])*q+dd[2])*q+dd[3])*q+1)
    return out


def build_models(D: int) -> list[Model]:
    ou, rsi, boll, macd, hurst = OrnsteinUhlenbeck(), RSIModel(), BollingerModel(), MACDModel(), HurstSwitch()
    peers = {"ou": ou, "rsi": rsi, "boll": boll, "macd": macd, "hurst": hurst}
    return [GBMDrift(), TimeSeriesMomentum(), ou, HiddenMarkovRegimes(), BayesianChangepoint(),
            KalmanTrend(), AutoRegressive(), rsi, boll, macd, hurst, LogisticLearner(D, peers)]

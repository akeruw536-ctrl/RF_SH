"""
Shared volatility forecast: GARCH(1,1) with variance targeting.

    h(t+1) = w + a * r(t)^2 + b * h(t),   w = (1 - a - b) * V_long

V_long is a slow average of squared 1-minute returns, so the long-run level
tracks the market while a/b control how fast a volatility shock fades. Every
model in the council expresses its forecast in units of the forecast
volatility over the contract, sigma(d) = sqrt(h1 + h2 + ... + hd), which puts
a 1-minute and a 10-minute forecast on the same scale.
"""
from __future__ import annotations

import math

import numpy as np


class GarchVol:
    def __init__(self, alpha: float = 0.06, beta: float = 0.92, long_halflife: float = 1440.0):
        self.a, self.b = alpha, beta
        self.lam = 0.5 ** (1.0 / long_halflife)
        self.v_long: float | None = None
        self.h: float | None = None
        self.n = 0

    def update(self, r: float) -> None:
        r2 = r * r
        if self.v_long is None:
            self.v_long = self.h = max(r2, 1e-12)
        self.v_long = self.lam * self.v_long + (1 - self.lam) * r2
        w = (1 - self.a - self.b) * self.v_long
        self.h = w + self.a * r2 + self.b * self.h
        self.n += 1

    @property
    def sigma1(self) -> float:
        """Forecast std of the next 1-minute log return."""
        return math.sqrt(self.h) if self.h else 1e-6

    def horizon_sigmas(self, max_d: int) -> np.ndarray:
        """sigma(d) for d = 1..max_d, from the mean-reverting variance path."""
        p = self.a + self.b
        vl = self.v_long or self.h or 1e-12
        h1 = self.h or vl
        k = np.arange(max_d)
        path = vl + (p ** k) * (h1 - vl)
        return np.sqrt(np.cumsum(np.maximum(path, 1e-18)))

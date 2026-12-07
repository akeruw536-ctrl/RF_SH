"""
Reinforcement-learning agent: the council's second learning loop.

Loop 1 (council.py) learns from the MARKET every minute. This loop learns
from the bot's OWN TRADES: every settled trade is a reward (the profit,
e.g. +0.95 of the stake) or a punishment (the stake lost, -1).

Type: contextual multi-armed bandit.
  * Context  = symbol x how strongly the models agree
               (e.g. "RDBEAR|agree 75-85%"). Situations differ, so each keeps
               its own record.
  * Arms     = contract lengths (1..10 minutes).
  * Memory   = wins and losses per (context, length), recency-weighted
               (DECAY per settlement in that context) so it adapts.

Innocent until proven guilty. The agent's opinion comes ONLY from its own
trade results -- no model probability feeds it. So:
  * Take/skip = with fewer than MIN_EVIDENCE settled trades for this
               (context, length), it always takes the trade. Once it has the
               evidence, it skips only if that record loses money at the real
               payout (win rate x payout - 1 <= 0).
  * Exploration = a skipped (punished) situation is still retried now and
               then: a plausible win rate is drawn from its record (Thompson
               sampling) and the trade is taken if the draw is profitable, so
               a punished situation can recover when the market changes.
  * Length   = the Monte Carlo's choice, unless another length the council
               agreed on has a proven better record in this context.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_EVIDENCE = 10.0
DECAY = 0.995
DEFAULT_PAYOUT = 1.9


def agreement_band(a: float) -> str:
    if a >= 0.85:
        return "agree 85%+"
    if a >= 0.75:
        return "agree 75-85%"
    return "agree 65-75%"


def context_key(symbol: str, agreement: float) -> str:
    return f"{symbol}|{agreement_band(agreement)}"


@dataclass
class AgentChoice:
    duration: int | None
    context: str
    reason: str
    table: dict                     # length -> (trades seen, win rate seen or None)


@dataclass
class AgentVerdict:
    take: bool
    reason: str
    win_rate: float | None          # the record it judged by (None = not enough evidence yet)


class RewardAgent:
    def __init__(self, D: int, seed: int | None = None):
        self.D = D
        self.won: dict[str, np.ndarray] = {}
        self.lost: dict[str, np.ndarray] = {}
        self.payout: dict[tuple, float] = {}      # (symbol, d) -> typical payout multiplier
        self.rewards = 0.0
        self.trades = 0
        self.rng = np.random.default_rng(seed)

    def _arms(self, ctx: str):
        if ctx not in self.won:
            self.won[ctx] = np.zeros(self.D)
            self.lost[ctx] = np.zeros(self.D)
        return self.won[ctx], self.lost[ctx]

    def typical_payout(self, symbol: str, d: int) -> float:
        return self.payout.get((symbol, d), DEFAULT_PAYOUT)

    def observe_quote(self, symbol: str, d: int, multiplier: float) -> None:
        if multiplier and multiplier > 1:
            old = self.payout.get((symbol, d))
            self.payout[(symbol, d)] = multiplier if old is None else 0.8 * old + 0.2 * multiplier

    def record(self, ctx: str, d: int) -> tuple[float, float]:
        won, lost = self._arms(ctx)
        return float(won[d - 1]), float(lost[d - 1])

    def choose(self, symbol: str, agreement: float, candidates: list[int], mc_choice: int) -> AgentChoice:
        """Pick the length: the Monte Carlo's, unless another candidate has a
        proven better record here."""
        ctx = context_key(symbol, agreement)
        if not candidates:
            return AgentChoice(None, ctx, "AGENT: no agreed length", {})
        table = {}
        for d in candidates:
            w, l = self.record(ctx, d)
            table[d] = (round(w + l, 1), round(w / (w + l), 3) if w + l > 0 else None)

        def proven_reward(d):
            w, l = self.record(ctx, d)
            if w + l < MIN_EVIDENCE:
                return None
            return (w + 1) / (w + l + 2) * self.typical_payout(symbol, d) - 1.0

        chosen = mc_choice if mc_choice in candidates else candidates[0]
        reason = "AGENT TAKES THE MONTE CARLO LENGTH"
        base = proven_reward(chosen)
        for d in candidates:
            r = proven_reward(d)
            if d != chosen and r is not None and r > (base if base is not None else 0.0) + 0.02:
                chosen, base, reason = d, r, f"AGENT SWITCHED TO {d}m (its record here pays better)"
        return AgentChoice(chosen, ctx, reason, table)

    def confirm(self, ctx: str, d: int, multiplier: float) -> AgentVerdict:
        """Take or skip at the real payout, judged only by the agent's own record."""
        w, l = self.record(ctx, d)
        if w + l < MIN_EVIDENCE:
            return AgentVerdict(True, f"AGENT TAKES IT (learning: {w + l:.0f}/{MIN_EVIDENCE:.0f} trades of "
                                      f"evidence for {d}m here)", None)
        rate = (w + 1) / (w + l + 2)
        if rate * multiplier - 1 > 0:
            return AgentVerdict(True, f"AGENT TAKES IT (record {rate:.0%} at {multiplier:.2f}x pays)", rate)
        draw = float(self.rng.beta(w + 1, l + 1))
        if draw * multiplier - 1 > 0:
            return AgentVerdict(True, f"AGENT RETRIES {d}m (record {rate:.0%} loses; exploring)", rate)
        return AgentVerdict(False, f"AGENT SKIPS: its record for {d}m in '{ctx}' is {rate:.0%}, "
                                   f"which loses at {multiplier:.2f}x", rate)

    def learn(self, ctx: str, d: int, won_trade: bool, profit: float = 0.0, stake: float = 0.0) -> None:
        """Reward or punish arm (ctx, d) with a settled trade."""
        if not ctx or not 1 <= d <= self.D:
            return
        won, lost = self._arms(ctx)
        won *= DECAY
        lost *= DECAY
        if won_trade:
            won[d - 1] += 1.0
        else:
            lost[d - 1] += 1.0
        self.trades += 1
        if stake:
            self.rewards += profit / stake

    def summary(self) -> dict:
        out = {}
        for ctx in sorted(self.won):
            w, l = self.won[ctx], self.lost[ctx]
            arms = {d + 1: f"{w[d]:.1f}W/{l[d]:.1f}L" for d in range(self.D) if w[d] + l[d] >= 0.5}
            if arms:
                out[ctx] = arms
        return {"trades_learned": self.trades, "total_reward_per_stake": round(self.rewards, 3), "contexts": out}

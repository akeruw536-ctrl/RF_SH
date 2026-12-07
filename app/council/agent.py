"""
Reinforcement-learning agent: the council's second learning loop.

Loop 1 (council.py) learns from the MARKET every minute. This loop learns
from the bot's OWN TRADES: every settled trade is a reward (the profit,
e.g. +0.95 of the stake) or a punishment (the stake lost, -1).

Type: contextual multi-armed bandit with Thompson sampling.
  * Context  = symbol x how strong the council's call is x how much the
               models agree (e.g. "RDBEAR|strong|agree"). Situations differ,
               so each context keeps its own record.
  * Arms     = contract lengths (1..10 minutes), plus "skip".
  * Belief   = for each (context, length): a Beta distribution over the true
               win rate. It starts from the Monte Carlo's estimate, worth
               PRIOR_TRADES trades, and then moves with every real outcome:
               a win adds to the "won" count (reward), a loss to the "lost"
               count (punishment). Old results fade (DECAY per settlement in
               that context), so the agent adapts when the market changes.
  * Length   = the Monte Carlo's choice, unless the agent has real evidence
               (MIN_EVIDENCE settled trades in this context) that another
               approved length has paid better here; then it switches.
  * Take/skip = by the belief's AVERAGE expected reward
               (win_rate x typical payout - 1). With no trades yet the average
               is the Monte Carlo's own estimate, so the agent never blocks a
               trade the council and Monte Carlo approved; it skips only once
               real losses in that situation have pulled the average below
               break-even.
  * Exploration = for a situation it has learned to skip, it draws a
               plausible win rate (Thompson sampling) and still takes the
               trade when the draw is profitable. A punished situation gets an
               occasional retry, so it can recover if the market changes.

The agent never invents trades: it only acts on lengths the council and the
Monte Carlo already approved, or vetoes them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PRIOR_TRADES = 10.0
MIN_EVIDENCE = 10.0
DECAY = 0.995
DEFAULT_PAYOUT = 1.9


def strength_band(p: float) -> str:
    return "strong" if p >= 0.62 else "firm" if p >= 0.58 else "mild"


def agreement_band(a: float) -> str:
    return "agree" if a >= 0.75 else "split"


def context_key(symbol: str, strength: float, agreement: float) -> str:
    return f"{symbol}|{strength_band(strength)}|{agreement_band(agreement)}"


@dataclass
class AgentChoice:
    duration: int | None
    expected_reward: float          # sampled reward of the chosen arm (per unit staked)
    win_rate: float                 # posterior mean win rate of the chosen arm
    context: str
    reason: str
    table: dict                     # length -> (posterior mean win rate, mean reward)
    theta: float = 0.0              # win rate the decision used (the average, or a draw when exploring)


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

    def choose(self, symbol: str, strength: float, agreement: float,
               mc_p: list[float], candidates: list[int], mc_choice: int) -> AgentChoice:
        ctx = context_key(symbol, strength, agreement)
        won, lost = self._arms(ctx)
        if not candidates:
            return AgentChoice(None, 0.0, 0.0, ctx, "AGENT: no approved length", {})

        def posterior(d):
            j = d - 1
            p0 = float(np.clip(mc_p[j], 0.01, 0.99))
            return PRIOR_TRADES * p0 + won[j], PRIOR_TRADES * (1 - p0) + lost[j]

        def mean_reward(d):
            a, b = posterior(d)
            return a / (a + b) * self.typical_payout(symbol, d) - 1.0

        table = {d: (round(float(posterior(d)[0] / sum(posterior(d))), 4), round(float(mean_reward(d)), 4)) for d in candidates}
        chosen = mc_choice if mc_choice in candidates else candidates[0]
        reason = "AGENT TAKES IT"
        for d in candidates:
            evidence = won[d - 1] + lost[d - 1]
            if d != chosen and evidence >= MIN_EVIDENCE and mean_reward(d) > mean_reward(chosen) + 0.02:
                chosen, reason = d, f"AGENT SWITCHED TO {d}m (learned it pays better here)"
        a, b = posterior(chosen)
        mean = a / (a + b)
        if mean_reward(chosen) > 0:
            return AgentChoice(chosen, mean_reward(chosen), mean, ctx, reason, table, mean)
        theta = float(self.rng.beta(a, b))                   # punished situation: occasional retry
        reward = theta * self.typical_payout(symbol, chosen) - 1.0
        if reward <= 0:
            return AgentChoice(None, mean_reward(chosen), mean, ctx,
                               f"AGENT SKIPS: {chosen}m in '{ctx}' has averaged {mean_reward(chosen):+.3f} per stake", table)
        return AgentChoice(chosen, reward, mean, ctx, f"AGENT RETRIES {chosen}m (exploring a punished situation)",
                           table, theta)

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

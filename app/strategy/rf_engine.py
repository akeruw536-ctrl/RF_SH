"""
One decision, run at every 1-minute close while no contract is open:

    council (12 models + baseline)  -> RISE, FALL or wait
    Monte Carlo (20k paths)         -> win probability for every length 1..10;
                                       picks the length that wins most often
    reward agent (RL)               -> take it, switch length, or skip, from
                                       its record of rewards and punishments
    Deriv quote                     -> real payout; sanity floor; final check
                                       that the agent still expects a reward
    staking ladder                  -> stake

Returns an Outcome with the trade row to execute, or the reason it waited.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass, field

from app.council.agent import RewardAgent
from app.council.council import Council
from app.council.montecarlo import choose_duration
from app.strategy.staking import to_cents

MODEL_VERSION = "rf-council-v1"


@dataclass
class Outcome:
    traded: bool
    reason: str
    row: dict | None = None
    quoted: bool = False
    detail: dict = field(default_factory=dict)


async def decide(symbol: str, council: Council, agent: RewardAgent, client, staking, cfg, logger,
                 consecutive_losses: int, last_price: float, tick_seconds: float,
                 stake_multiplier: float = 1.0) -> Outcome:
    verdict = council.verdict(cfg.council_min_prob, cfg.council_min_agreement,
                              cfg.council_min_scored, cfg.durations)
    if verdict.direction is None:
        return Outcome(False, verdict.reason)

    mc = await asyncio.to_thread(choose_duration, council, verdict.direction, cfg.durations,
                                 cfg.mc_paths, tick_seconds, cfg.mc_drift_uncertainty)
    candidates = [d for d in cfg.durations if mc.p_by_duration[d - 1] >= cfg.mc_min_win_prob]
    mc_line = " ".join(f"{d}m:{mc.p_by_duration[d - 1]:.3f}" for d in cfg.durations)
    if not candidates:
        return Outcome(False, f"MONTE CARLO: no length reaches {cfg.mc_min_win_prob:.2f} for "
                              f"{verdict.direction} (best {mc.duration}m {mc.p_win:.3f})",
                       detail={"mc": mc_line})
    mc_choice = mc.duration if mc.duration in candidates else max(candidates, key=lambda d: mc.p_by_duration[d - 1])

    choice = agent.choose(symbol, verdict.strength, verdict.agreement, mc.p_by_duration, candidates, mc_choice)
    if choice.duration is None:
        return Outcome(False, choice.reason, detail={"mc": mc_line, "context": choice.context})
    d = choice.duration
    p_win = mc.p_by_duration[d - 1]

    base = staking.stake_for(consecutive_losses=consecutive_losses)
    stake = to_cents(base * stake_multiplier, cfg.staking.minimum_stake)

    proposal = await client.request_rise_fall_proposal(symbol, verdict.direction, d, stake)
    payout = float(proposal.get("payout") or 0.0)
    ask = float(proposal.get("ask_price") or stake)
    multiplier = payout / ask if ask > 0 else 0.0
    agent.observe_quote(symbol, d, multiplier)
    implied = 1 / multiplier if multiplier > 0 else 1.0
    view = council.view
    j = d - 1
    side_up = verdict.direction == "RISE"
    pooled_side = float(view.pooled[j] if side_up else 1 - view.pooled[j])
    council_snapshot = [
        {"model": r["model"], "weight": r["weight"],
         "p_side": round(r["p_rise"] if side_up else 1 - r["p_rise"], 3), "hit_rate": r["recent_hit_rate"]}
        for r in council.leaderboard(d)
    ]
    row = {
        "trade_id": str(uuid.uuid4()), "symbol": symbol, "entry_price": float(last_price),
        "duration_minutes": d, "stake": stake, "proposal_id": proposal.get("id"),
        "payout": payout, "payout_multiplier": multiplier,
        "raw_probability": pooled_side, "calibrated_probability": float(p_win),
        "implied_probability": implied, "edge": float(p_win - implied),
        "expected_value": float(p_win * multiplier - 1), "regime": council.hmm().regime_summary(),
        "regime_confidence": verdict.strength, "volatility": float(council.vol.sigma1),
        "model_disagreement": float(1 - verdict.agreement), "mc_path_count": mc.paths,
        "decision_score": float(choice.theta * multiplier - 1), "model_version": MODEL_VERSION,
        "direction": verdict.direction, "contract_type": "CALL" if side_up else "PUT",
        "agreement": verdict.agreement, "mc_p_win": p_win, "rl_context": choice.context,
        "council_json": json.dumps(council_snapshot),
    }
    detail = {"mc": mc_line, "context": choice.context, "agent": choice.reason}
    if not proposal.get("id") or multiplier < cfg.min_payout_multiplier:
        return Outcome(False, f"QUOTE REFUSED: {d}m {verdict.direction} pays {multiplier:.3f}x "
                              f"(< {cfg.min_payout_multiplier:.2f}x floor)", None, True, detail)
    if choice.theta * multiplier - 1 <= 0:
        return Outcome(False, f"AGENT SKIPS AT REAL PAYOUT: {multiplier:.3f}x x {choice.theta:.3f} - 1 <= 0",
                       None, True, detail)
    logger.info(
        f"{symbol} COUNCIL {verdict.direction}: strength={verdict.strength:.3f} agreement={verdict.agreement:.2f} "
        f"| MONTE CARLO {mc.paths} paths x {mc.steps_per_minute}/min, t-df {mc.df:.1f}: {mc_line} -> {mc_choice}m "
        f"| {choice.reason} ({choice.context}) -> {d}m | payout {multiplier:.3f}x stake {stake}"
    )
    return Outcome(True, "TRADE", row, True, detail)

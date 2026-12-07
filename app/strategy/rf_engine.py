"""
One decision, run at every 1-minute close while no contract is open:

    council (12 models + baseline) -> RISE or FALL when more than
                                      COUNCIL_MIN_AGREEMENT (65%) of the model
                                      weight agrees; otherwise wait
    Monte Carlo (20k paths)        -> ranks the agreed lengths by simulated
                                      win rate and picks the best
    reward agent (RL)              -> keeps that length, or switches to one
                                      with a proven better record here
    Deriv quote                    -> real payout; sanity floor
    reward agent                   -> takes it, unless its OWN trade record in
                                      this situation loses money at that payout
    staking ladder                 -> stake

Probabilities never gate a trade: agreement decides, the agent's real
results are the only veto.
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

MODEL_VERSION = "rf-council-v2-agreement"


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
    verdict = council.verdict(cfg.council_min_agreement, cfg.council_min_scored, cfg.durations)
    if verdict.direction is None:
        return Outcome(False, verdict.reason)

    mc = await asyncio.to_thread(choose_duration, council, verdict.direction, verdict.eligible,
                                 cfg.mc_paths, tick_seconds, cfg.mc_drift_uncertainty)
    mc_line = " ".join(f"{d}m:{mc.p_by_duration[d - 1]:.3f}" for d in verdict.eligible)

    choice = agent.choose(symbol, verdict.agreement, verdict.eligible, mc.duration)
    d = choice.duration
    if d is None:
        return Outcome(False, choice.reason)

    base = staking.stake_for(consecutive_losses=consecutive_losses)
    stake = to_cents(base * stake_multiplier, cfg.staking.minimum_stake)
    proposal = await client.request_rise_fall_proposal(symbol, verdict.direction, d, stake)
    payout = float(proposal.get("payout") or 0.0)
    ask = float(proposal.get("ask_price") or stake)
    multiplier = payout / ask if ask > 0 else 0.0
    agent.observe_quote(symbol, d, multiplier)
    detail = {"mc": mc_line, "context": choice.context, "agreement": round(verdict.agreement, 3)}
    if not proposal.get("id") or multiplier < cfg.min_payout_multiplier:
        return Outcome(False, f"QUOTE REFUSED: {d}m {verdict.direction} pays {multiplier:.3f}x "
                              f"(< {cfg.min_payout_multiplier:.2f}x floor)", None, True, detail)
    agent_verdict = agent.confirm(choice.context, d, multiplier)
    if not agent_verdict.take:
        return Outcome(False, agent_verdict.reason, None, True, detail)

    view = council.view
    j = d - 1
    side_up = verdict.direction == "RISE"
    lean = float(view.raw_pooled[j] if side_up else 1 - view.raw_pooled[j])
    p_win = mc.p_by_duration[j]
    council_snapshot = [
        {"model": r["model"], "weight": r["weight"],
         "p_side": round(r["p_rise"] if side_up else 1 - r["p_rise"], 3), "hit_rate": r["recent_hit_rate"]}
        for r in council.leaderboard(d)
    ]
    row = {
        "trade_id": str(uuid.uuid4()), "symbol": symbol, "entry_price": float(last_price),
        "duration_minutes": d, "stake": stake, "proposal_id": proposal.get("id"),
        "payout": payout, "payout_multiplier": multiplier,
        "raw_probability": lean, "calibrated_probability": float(p_win),
        "implied_probability": 1 / multiplier, "edge": float(p_win - 1 / multiplier),
        "expected_value": float(p_win * multiplier - 1), "regime": council.hmm().regime_summary(),
        "regime_confidence": float(view.agreement[j]), "volatility": float(council.vol.sigma1),
        "model_disagreement": float(1 - view.agreement[j]), "mc_path_count": mc.paths,
        "decision_score": float(verdict.agreement), "model_version": MODEL_VERSION,
        "direction": verdict.direction, "contract_type": "CALL" if side_up else "PUT",
        "agreement": float(view.agreement[j]), "mc_p_win": float(p_win), "rl_context": choice.context,
        "council_json": json.dumps(council_snapshot),
    }
    logger.info(
        f"{symbol} COUNCIL {verdict.direction}: {view.agreement[j]:.0%} of model weight agrees "
        f"(lengths agreed: {','.join(str(x) for x in verdict.eligible)}) | MONTE CARLO {mc.paths} paths: {mc_line} "
        f"-> {mc.duration}m | {choice.reason} -> {d}m | {agent_verdict.reason} | payout {multiplier:.3f}x stake {stake}"
    )
    return Outcome(True, "TRADE", row, True, detail)

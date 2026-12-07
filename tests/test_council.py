"""Council (models, learning, pooling), Monte Carlo duration choice, reward agent."""
import math

import numpy as np
import pytest

from app.config import parse_durations
from app.council.agent import RewardAgent, context_key
from app.council.council import BASELINE, Council
from app.council.models import _norm_ppf, build_models
from app.council.montecarlo import choose_duration, student_df

SIG = 0.0012


def trend_market(n, seed=1, drift=0.35):
    """Hidden bull/bear/flat regimes lasting ~25 minutes."""
    rng = np.random.default_rng(seed)
    st, dr = 0, np.zeros(n)
    for i in range(n):
        if rng.random() < 1 / 25:
            st = rng.integers(0, 3)
        dr[i] = [drift, -drift, 0.0][st] * SIG
    return 1000 * np.exp(np.cumsum(rng.normal(dr, SIG)))


def coin_market(n, seed=2):
    return 1000 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, SIG, n)))


def run_council(closes, start, every=5):
    c, trades = Council(D=10), []
    for i, px in enumerate(closes):
        c.update(px)
        if i < start or i % every or i + 10 >= len(closes):
            continue
        v = c.verdict(0.65, 300, list(range(1, 11)))
        if v.direction:
            mc = choose_duration(c, v.direction, v.eligible, paths=3000, tick_seconds=2, seed=i)
            won = closes[i + mc.duration] > px if v.direction == "RISE" else closes[i + mc.duration] < px
            trades.append((mc.duration, v.agreement, won))
    return c, trades


@pytest.fixture(scope="module")
def trend_run():
    return run_council(trend_market(5000), start=2500)


@pytest.fixture(scope="module")
def coin_run():
    return run_council(coin_market(5000), start=2500)


def test_durations_parse():
    assert parse_durations("1-10") == list(range(1, 11))
    assert parse_durations("3-5,10") == [3, 4, 5, 10]


def test_there_are_twelve_models_plus_a_baseline():
    c = Council(D=10)
    assert len(build_models(10)) == 12 and c.names[-1] == BASELINE and len(c.names) == 13


def test_every_model_scores_every_length_with_finite_values(trend_run):
    c, _ = trend_run
    v = c.view
    assert v.probs.shape == (13, 10) and np.all(np.isfinite(v.probs))
    assert np.allclose(v.weights.sum(axis=0), 1.0)
    assert np.all((v.pooled > 0) & (v.pooled < 1))
    assert c.scored.min() > 2000


def test_agreement_rule_trades_and_wins_where_trends_exist(trend_run):
    _, trades = trend_run
    assert len(trades) > 200
    assert np.mean([t[2] for t in trades]) > 0.51          # real regimes -> better than a coin
    assert min(t[1] for t in trades) > 0.65                # every trade had more than 65% agreement


def test_agreement_rule_on_a_coin_flip_wins_about_half(coin_run):
    """Documents the agreement-only rule: on pure noise the models still agree
    often, so it trades, and the trades are coin flips."""
    _, trades = coin_run
    assert len(trades) > 50
    assert abs(np.mean([t[2] for t in trades]) - 0.5) < 0.08


def test_verdict_reports_warming_learning_and_low_agreement(coin_run):
    c = Council(D=10)
    assert c.verdict(0.65, 300, [1, 2]).reason == "COUNCIL WARMING UP"
    for px in coin_market(200):
        c.update(px)
    assert c.verdict(0.65, 300, [1, 2]).reason.startswith("COUNCIL LEARNING")
    trained, _ = coin_run
    assert trained.verdict(0.9999, 300, list(range(1, 11))).reason.startswith("AGREEMENT")


def test_probability_and_self_trust_never_gate_a_trade(coin_run):
    c, _ = coin_run
    c.view.trust[:] = 0.0                                  # no self-trust at all
    c.view.pooled[:] = 0.5                                 # and a 50% pooled probability
    c.view.agreement[:] = 0.80
    c.view.raw_pooled[:] = 0.51                            # models lean RISE, barely
    v = c.verdict(0.65, 300, list(range(1, 11)))
    assert v.direction == "RISE" and v.eligible == list(range(1, 11))
    c.view.agreement[:] = 0.65                             # "more than 65%" is strict
    assert c.verdict(0.65, 300, list(range(1, 11))).direction is None


def test_direction_goes_to_the_side_with_more_agreement(coin_run):
    c, _ = coin_run
    c.view.raw_pooled[:] = [0.6] * 3 + [0.4] * 7          # 1-3m lean RISE, 4-10m lean FALL
    c.view.agreement[:] = [0.9] * 3 + [0.7] * 7
    v = c.verdict(0.65, 300, list(range(1, 11)))
    assert v.direction == "FALL" and v.eligible == list(range(4, 11))   # 7 x 0.7 > 3 x 0.9


def test_monte_carlo_follows_the_models_and_ranks_only_agreed_lengths(trend_run):
    c, _ = trend_run
    c.view.raw_z[:] = 0.4                                  # models forecast a strong rise
    up = choose_duration(c, "RISE", list(range(1, 11)), paths=8000, seed=1)
    down = choose_duration(c, "FALL", list(range(1, 11)), paths=8000, seed=1)
    assert min(up.p_by_duration) > 0.55 and max(down.p_by_duration) < 0.45
    only = choose_duration(c, "RISE", [2, 3], paths=4000, seed=1)
    assert only.duration in (2, 3)
    c.view.raw_z[:] = 0.0
    flat = choose_duration(c, "RISE", list(range(1, 11)), paths=8000, seed=2)
    assert all(abs(p - 0.5) < 0.03 for p in flat.p_by_duration)


def test_student_df_detects_fat_tails():
    rng = np.random.default_rng(0)
    assert student_df(rng.normal(size=5000)) == 30.0
    assert student_df(rng.standard_t(5, size=5000)) < 12


def test_norm_ppf_matches_known_values():
    assert np.allclose(_norm_ppf(np.array([0.5, 0.8413447, 0.0227501])), [0, 1, -2], atol=1e-4)


# ------------------------------------------------------------------ agent
def test_agent_takes_every_trade_until_it_has_evidence():
    a = RewardAgent(10, seed=1)
    c = a.choose("RDBEAR", 0.80, [3, 4, 5], mc_choice=4)
    assert c.duration == 4 and c.context == context_key("RDBEAR", 0.80) == "RDBEAR|agree 75-85%"
    for _ in range(9):
        a.learn(c.context, 4, False, -1.0, 1.0)            # 9 losses: still below the evidence bar
    v = a.confirm(c.context, 4, 1.95)
    assert v.take and "learning" in v.reason and v.win_rate is None


def test_agent_is_punished_into_skipping_and_rewarded_into_switching():
    a = RewardAgent(10, seed=3)
    ctx = context_key("RDBEAR", 0.80)
    for _ in range(30):
        a.learn(ctx, 4, False, -1.0, 1.0)                  # punishment
    for _ in range(15):
        a.learn(ctx, 5, True, 0.9, 1.0)                    # reward
    c = a.choose("RDBEAR", 0.80, [3, 4, 5], mc_choice=4)
    assert c.duration == 5 and "SWITCHED" in c.reason
    v = a.confirm(ctx, 4, 1.95)
    assert not v.take and v.reason.startswith("AGENT SKIPS")
    assert a.confirm(ctx, 5, 1.95).take                    # the rewarded length is taken
    other = a.confirm(context_key("RDBULL", 0.80), 4, 1.95)
    assert other.take                                      # contexts learn separately


def test_a_punished_situation_is_still_retried_sometimes():
    taken = 0
    for seed in range(300):
        a = RewardAgent(10, seed=seed)
        ctx = context_key("RDBEAR", 0.80)
        for i in range(15):
            a.learn(ctx, 4, i < 6, 0.9 if i < 6 else -1.0, 1.0)     # 6 wins, 9 losses: loses at 1.95x
        taken += a.confirm(ctx, 4, 1.95).take
    assert 0 < taken < 300                                 # mostly skipped, occasionally explored


def test_agent_judges_its_record_at_the_real_payout():
    a = RewardAgent(10, seed=0)
    ctx = context_key("RDBEAR", 0.90)
    for i in range(20):
        a.learn(ctx, 2, i < 11, 0.9 if i < 11 else -1.0, 1.0)     # ~55% wins
    assert a.confirm(ctx, 2, 1.95).take                    # 0.55 x 1.95 > 1
    b = RewardAgent(10, seed=0)
    for i in range(20):
        b.learn(ctx, 2, i < 11, 0.9 if i < 11 else -1.0, 1.0)
    assert b.confirm(ctx, 2, 1.95).take

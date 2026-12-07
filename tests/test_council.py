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
        v = c.verdict(0.55, 0.60, 300, list(range(1, 11)))
        if v.direction:
            mc = choose_duration(c, v.direction, list(range(1, 11)), paths=3000, tick_seconds=2, seed=i)
            if mc.p_win >= 0.55:
                won = closes[i + mc.duration] > px if v.direction == "RISE" else closes[i + mc.duration] < px
                trades.append((mc.duration, mc.p_win, won))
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


def test_council_trades_and_wins_where_trends_exist(trend_run):
    _, trades = trend_run
    wins = np.mean([t[2] for t in trades])
    assert len(trades) > 200
    assert wins > 0.55                                    # real regimes -> real accuracy
    assert abs(wins - np.mean([t[1] for t in trades])) < 0.06   # and honest about it


def test_council_mostly_stands_aside_on_a_coin_flip(coin_run, trend_run):
    _, coin = coin_run
    _, trend = trend_run
    assert len(coin) < len(trend) / 4
    c, _ = coin_run
    assert c.pool_slope().mean() < 0.6                    # it learned not to trust its own pooled calls


def test_verdict_reports_warming_and_learning():
    c = Council(D=10)
    assert c.verdict(0.55, 0.6, 300, [1, 2]).reason == "COUNCIL WARMING UP"
    for px in coin_market(200):
        c.update(px)
    assert c.verdict(0.55, 0.6, 300, [1, 2]).reason.startswith("COUNCIL LEARNING")


def test_monte_carlo_follows_the_council_drift_and_prefers_shorter_on_ties(trend_run):
    c, _ = trend_run
    c.view.drift_z[:] = 0.4                                # strong rise forecast at every length
    up = choose_duration(c, "RISE", list(range(1, 11)), paths=8000, seed=1)
    down = choose_duration(c, "FALL", list(range(1, 11)), paths=8000, seed=1)
    assert min(up.p_by_duration) > 0.55 and max(down.p_by_duration) < 0.45
    c.view.drift_z[:] = 0.0
    flat = choose_duration(c, "RISE", list(range(1, 11)), paths=8000, seed=2)
    assert all(abs(p - 0.5) < 0.03 for p in flat.p_by_duration)
    assert 1 <= up.duration <= 10 and up.paths == 8000


def test_student_df_detects_fat_tails():
    rng = np.random.default_rng(0)
    assert student_df(rng.normal(size=5000)) == 30.0
    assert student_df(rng.standard_t(5, size=5000)) < 12


def test_norm_ppf_matches_known_values():
    assert np.allclose(_norm_ppf(np.array([0.5, 0.8413447, 0.0227501])), [0, 1, -2], atol=1e-4)


# ------------------------------------------------------------------ agent
def test_agent_follows_monte_carlo_until_it_has_evidence():
    a = RewardAgent(10, seed=1)
    c = a.choose("RDBEAR", 0.60, 0.80, [0.62] * 10, [3, 4, 5], mc_choice=4)
    assert c.duration == 4 and c.reason == "AGENT TAKES IT"


def test_agent_is_punished_into_skipping_and_rewarded_into_switching():
    a = RewardAgent(10, seed=3)
    ctx = context_key("RDBEAR", 0.60, 0.80)
    for _ in range(30):
        a.learn(ctx, 4, False, -1.0, 1.0)                  # punishment
    for _ in range(15):
        a.learn(ctx, 5, True, 0.9, 1.0)                    # reward
    c = a.choose("RDBEAR", 0.60, 0.80, [0.62] * 10, [3, 4, 5], mc_choice=4)
    assert c.duration == 5 and "SWITCHED" in c.reason
    only4 = a.choose("RDBEAR", 0.60, 0.80, [0.62] * 10, [4], mc_choice=4)
    assert only4.duration is None and only4.reason.startswith("AGENT SKIPS")
    other = a.choose("RDBULL", 0.60, 0.80, [0.62] * 10, [4], mc_choice=4)
    assert other.table[4][0] == pytest.approx(0.62)        # contexts learn separately: no punishment here
    assert c.table[4][0] < 0.3


def test_agent_never_blocks_an_approved_trade_before_it_has_evidence():
    for seed in range(200):
        a = RewardAgent(10, seed=seed)
        c = a.choose("RDBEAR", 0.56, 0.62, [0.56] * 10, [2], mc_choice=2)
        assert c.duration == 2, c.reason          # 0.56 x 1.9 - 1 > 0 -> always taken


def test_a_punished_situation_is_still_retried_sometimes():
    taken = 0
    for seed in range(300):
        a = RewardAgent(10, seed=seed)
        ctx = context_key("RDBEAR", 0.60, 0.80)
        for _ in range(4):
            a.learn(ctx, 4, False, -1.0, 1.0)
        c = a.choose("RDBEAR", 0.60, 0.80, [0.6] * 10, [4], mc_choice=4)
        taken += c.duration == 4
    assert 0 < taken < 300                        # mostly skipped, occasionally explored


def test_agent_uses_real_payouts_it_has_seen():
    a = RewardAgent(10, seed=0)
    for _ in range(20):
        a.observe_quote("RDBEAR", 2, 1.2)
    c = a.choose("RDBEAR", 0.6, 0.8, [0.6] * 10, [2], mc_choice=2)
    assert c.duration is None                              # 0.6 x 1.2 - 1 < 0

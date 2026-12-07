"""Integration tests for strategy/bot.py (strategy TDD §17: integration, clock, regression)."""

import json
from pathlib import Path

import numpy as np
import pytest

from apbot.core.config import GameConfig
from apbot.core.types import MatchInfo
from apbot.engine.match import play_match
from apbot.registry import LADDER, make
from apbot.strategy.clock import Clock
from apbot.strategy.params import StrategyParams
from apbot.tournament import run_duplicate, summarize_matches

CFG = GameConfig()
REGRESSION = Path(__file__).parent / "data" / "regression.json"


@pytest.mark.parametrize("bot", LADDER)
@pytest.mark.parametrize("opp", ["random", "maniac", "preflop_all_in", "bid_everything"])
def test_every_ladder_row_is_always_legal(bot, opp):
    a = make(bot)
    df = play_match(a, make(opp), CFG, 150, root_seed=3)
    assert df.attrs["a_violations"] == 0 and a.repairs == 0


def test_clock_budget_scales_and_floors():
    p = StrategyParams()
    clock = Clock(p, CFG, adaptive=True, rate=4e6)
    plenty = clock.budget(MatchInfo(1, 0, 30.0), "auction", 10)
    tight = clock.budget(MatchInfo(900, 0, 0.5), "auction", 10)
    assert plenty == p.n_max and p.n_min <= tight < plenty
    assert clock.fallback(MatchInfo(990, 0, 0.01)) and not clock.fallback(MatchInfo(1, 0, 30.0))
    fixed = Clock(p, CFG, adaptive=False, rate=0)
    assert fixed.budget(MatchInfo(1, 0, 0.0), "auction", 10) == p.n_auction


def test_full_match_uses_under_80_percent_of_the_time_bank():
    """TDD §7: a 1000-hand match with the clock enforced never goes over 80% of the 30 s bank."""
    cfg = GameConfig(enforce_clock=True)
    for opp in ("random", "maniac"):
        df = play_match(make("A8-nolock"), make(opp), cfg, 1000, root_seed=7)
        assert df.attrs["a_time_used"] < 0.8 * cfg.game_clock_s
        assert df.attrs["a_violations"] == 0


@pytest.mark.slow
def test_100k_hands_vs_random_no_crash_no_illegal_no_timeout():
    """TDD §17 integration: 100 matches x 1000 hands with the clock enforced."""
    cfg = GameConfig(enforce_clock=True)
    for seed in range(100):
        a = make("A8-nolock")
        df = play_match(a, make("random"), cfg, 1000, root_seed=seed)
        assert df.attrs["a_violations"] == 0 and a.repairs == 0
        assert df.attrs["a_time_used"] < cfg.game_clock_s


@pytest.mark.slow
def test_regression_vs_a0_stays_in_its_ci():
    """TDD §17 regression: a fixed-seed duplicate match must reproduce the recorded result within its
    95% CI. Re-record with experiments/record_regression.py after an intended strategy change."""
    if not REGRESSION.exists():
        pytest.skip("no recorded regression result: run experiments/record_regression.py")
    ref = json.loads(REGRESSION.read_text())
    s = summarize_matches(run_duplicate((ref["bot"], ref["opp"], ref["seed"], ref["hands"]))).iloc[0]
    assert ref["lo"] <= s.bb100 <= ref["hi"]
    assert np.isfinite(s.bb100)

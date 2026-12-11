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


# ---------------------------------------------------------------------- adjustments (doc §5)

ADJUSTED = dict(anti_push_mode="calibrated", raise_by_card_state=True, raise_contamination=True)


@pytest.mark.parametrize("opp", ["counter_cbet", "switch_bid", "pusher", "random"])
def test_adjusted_final_is_legal_and_every_new_mechanism_is_wired(opp):
    """All three adjustments on (A7, so the match is deterministic): no illegal action, the
    calibrated anti-push test receives a forecast for auctions where F exists, the opponent model
    learns raise rates per auction outcome, and showdowns of the opponent's postflop aggression
    feed the contamination estimate."""
    from apbot.strategy.bot import AuctionBot
    from apbot.strategy.params import ladder

    bot = AuctionBot(ladder(7), StrategyParams(mu=4.2, **ADJUSTED), name="adjusted")
    df = play_match(bot, make(opp), CFG, 400, root_seed=11)
    assert df.attrs["a_violations"] == 0 and bot.repairs == 0
    with_f = [a for a in bot.auction_log if a.get("push_pi") is not None]
    assert with_f and all(0.0 <= a["push_pi"] <= 1.0 for a in with_f)
    assert len(bot.anti_push.forecasts) == min(len(with_f), bot.p.anti_push_window)
    assert sum(s.n_eff for s in bot.model.raise_by_state.values()) > 0
    if opp != "random":  # random rarely reaches a showdown after its own postflop raise
        assert bot.model.eps_exposure > 0
    assert 0.0 <= bot.model.contamination <= bot.p.contamination_max


def test_default_params_leave_the_new_mechanisms_inert():
    """With default params (the frozen final) the new state is computed but never used: rho-mode
    anti-push, pooled raise rate, eps = 0 in the likelihood (no showdowns are scored)."""
    from apbot.strategy.bot import AuctionBot
    from apbot.strategy.params import ladder

    bot = AuctionBot(ladder(7), StrategyParams(mu=4.2), name="default")
    play_match(bot, make("counter_cbet"), CFG, 200, root_seed=11)
    assert bot.anti_push.mode == "rho" and bot.model.eps_exposure == 0.0


def test_final_carries_the_adopted_design():
    """final (and the final-mu<x> variants used for official tuning) = tuned params + FINAL_DESIGN,
    the options adopted from the adversarial evaluation (doc §6); v1 is the same with them off."""
    from apbot.registry import FINAL_DESIGN, final_params

    for bot in (make("final"), make("final-mu1.8")):
        for k, v in FINAL_DESIGN.items():
            assert getattr(bot.p, k) == v
    assert make("final-mu1.8").p.mu == 1.8
    assert final_params(anti_push_mode="rho").anti_push_mode == "rho"  # overrides win


def test_final_v1_is_the_frozen_v1_parameters():
    """final-v1 (registry) must equal the v1 record: tuned values with every FINAL_DESIGN option at
    its default, so the official comparison plays the bot that was frozen as v1."""
    from dataclasses import fields

    from apbot.registry import FINAL_DESIGN, final_params

    v1, v2 = make("final-v1").p, make("final").p
    defaults = StrategyParams()
    for k in FINAL_DESIGN:
        assert getattr(v1, k) == getattr(defaults, k)
    for f in fields(StrategyParams):
        if f.name not in FINAL_DESIGN:
            assert getattr(v1, f.name) == getattr(v2, f.name) == getattr(final_params(), f.name)

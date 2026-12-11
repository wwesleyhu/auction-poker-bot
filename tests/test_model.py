"""Spec for opponents/model.py (strategy TDD §13, test plan §17)."""

import numpy as np
import pytest

from apbot.opponents.model import (
    BetaStat,
    OpponentModel,
    action_likelihood,
    below_threshold,
    kaplan_meier,
)
from apbot.opponents.tracker import ActionEvent
from apbot.strategy.params import StrategyParams


def test_beta_updates_and_half_life():
    s = BetaStat(halflife=150)
    assert s.mean == 0.5 and s.n_eff == 0  # Beta(1, 1) prior
    s.observe(True)
    s.observe(True)
    s.observe(False)
    assert s.mean == pytest.approx(3 / 5)  # (1 + 2) / (2 + 3)
    for _ in range(150):
        s.decay()
    assert s.n_eff == pytest.approx(1.5)  # half the weight after one half-life


def test_kaplan_meier_uncensored_is_the_empirical_cdf():
    x = np.array([1.0, 2.0, 2.0, 3.0])
    t, mass, tail = kaplan_meier(x, np.ones(4, bool))
    assert t.tolist() == [1, 2, 3] and np.allclose(mass, [0.25, 0.5, 0.25]) and tail == pytest.approx(0)
    t, mass, _ = kaplan_meier(x, np.ones(4, bool), weights=np.array([1, 1, 1, 5.0]))
    assert np.allclose(mass, [1 / 8, 2 / 8, 5 / 8])


def test_kaplan_meier_recovers_f_under_censoring():
    """X ~ Exp(1), independent right-censoring C ~ Exp(0.7): ~41% of observations censored."""
    rng = np.random.default_rng(0)
    n = 20_000
    x, c = rng.exponential(1.0, n), rng.exponential(1 / 0.7, n)
    t_obs, observed = np.minimum(x, c), x <= c
    assert 0.35 < 1 - observed.mean() < 0.47
    t, mass, _ = kaplan_meier(t_obs, observed)
    km_cdf = np.cumsum(mass)
    grid = np.linspace(0.05, 2.0, 40)
    est = np.array([km_cdf[np.searchsorted(t, g, side="right") - 1] for g in grid])
    assert np.max(np.abs(est - (1 - np.exp(-grid)))) < 0.02
    naive = np.array([np.mean(t_obs[observed] <= g) for g in grid])  # ignoring censoring is biased
    assert np.max(np.abs(naive - (1 - np.exp(-grid)))) > 0.1


def _fold_event():  # facing a 10-chip bet into 15 (pot_before includes the bet): 0.67P, "medium"
    return ActionEvent(street=3, kind="fold", facing=10, pot_before=25)


def _call_event():
    return ActionEvent(street=3, kind="call", facing=10, pot_before=25)


def test_z_test_fires_on_strategy_switch_and_not_when_stationary():
    rng = np.random.default_rng(1)
    m = OpponentModel(StrategyParams(), change_detection=True)
    penalty_after_trigger = None
    for hand in range(600):
        p_fold = 0.2 if hand < 300 else 0.8
        m.observe_action(_fold_event() if rng.random() < p_fold else _call_event(), False)
        m.end_hand()
        if m.triggers and penalty_after_trigger is None:
            penalty_after_trigger = m.penalty
    fired = [h for h, name, _ in m.triggers if name == "fold_medium"]
    assert fired and 300 < fired[0] < 360  # detected within 60 hands of the switch
    assert penalty_after_trigger is not None and penalty_after_trigger < 0.55  # lambda halved

    quiet = OpponentModel(StrategyParams(), change_detection=True)
    for _ in range(3000):
        quiet.observe_action(_fold_event() if rng.random() < 0.5 else _call_event(), False)
        quiet.end_hand()
    assert not [t for t in quiet.triggers if t[1] == "fold_medium"]


def test_bid_calibration_recovers_beta():
    rng = np.random.default_rng(2)
    m = OpponentModel(StrategyParams())
    b_star = rng.uniform(1, 60, 400)
    bids = np.exp(np.log(1.8 * b_star + 1) + rng.normal(0, 0.4, 400)) - 1
    for bs, x in zip(b_star, bids, strict=True):
        m.add_calibration(bs, max(x, 0.0))
    assert m.beta == pytest.approx(1.8, rel=0.15) and m.s_bid == pytest.approx(0.4, rel=0.2)


def test_lambda_formula():
    m = OpponentModel(StrategyParams())
    assert m.exploit_lambda(n_eff=50, bankroll=100) == pytest.approx(0.8 * 0.5 * 0.5)
    assert m.exploit_lambda(n_eff=500, bankroll=-50) == 0.0
    assert m.exploit_lambda(n_eff=500, bankroll=1000) == pytest.approx(0.8)


def test_action_likelihood_is_a_top_q_model():
    pct = np.linspace(0.005, 0.995, 100)
    aggr = action_likelihood(pct, True, q_aggr=0.3, tau=0.02)
    assert aggr[-1] > 0.99 and aggr[0] < 1e-3 and abs(np.interp(0.7, pct, aggr) - 0.5) < 0.05
    passive = action_likelihood(pct, False, q_aggr=0.3, tau=0.02, q_fold=0.2)
    assert passive[50] > 0.99 and passive[0] < 1e-3 and passive[-1] < 1e-3


def test_bid_distribution_needs_30_observations_and_scales_with_pot():
    m = OpponentModel(StrategyParams())
    for _ in range(29):
        m.observe_bid(10, pot=20)
    assert m.bid_distribution(pot=40, max_value=398) is None
    m.observe_bid(10, pot=20)
    values, probs = m.bid_distribution(pot=40, max_value=398)
    assert values.tolist() == [20.0] and probs.tolist() == [1.0]


def test_bid_calibration_flags_uninformative_bidders():
    """A fixed bidder's bid carries no hand information: R^2 = 0, so the bid update switches off.
    A bidder following the §9.7 model stays informative."""
    rng = np.random.default_rng(5)
    fixed, follows = OpponentModel(StrategyParams()), OpponentModel(StrategyParams())
    assert fixed.bid_informative  # default before calibration
    b_star = rng.uniform(1, 60, 100)
    for bs in b_star:
        fixed.add_calibration(bs, 100.0)
        follows.add_calibration(bs, np.exp(np.log(1.8 * bs + 1) + rng.normal(0, 0.4)) - 1)
    assert not fixed.bid_informative and fixed.bid_r2 == 0.0
    assert follows.bid_informative and follows.bid_r2 > 0.5


def test_bid_space_follows_the_bidder():
    """A fixed-chip bidder is modeled in chips (F at any pot is the point mass at its bid); a
    pot-proportional bidder in bid / pot."""
    fixed, prop = OpponentModel(StrategyParams()), OpponentModel(StrategyParams())
    for i in range(40):
        pot = (4, 12, 16)[i % 3]
        fixed.observe_bid(100, pot)
        prop.observe_bid(pot // 2, pot)
    values, probs = fixed.bid_distribution(pot=12, max_value=398)
    assert fixed.bid_space == "chips" and values.tolist() == [100.0] and probs.tolist() == [1.0]
    values, probs = prop.bid_distribution(pot=30, max_value=398)
    assert prop.bid_space == "pot" and values.tolist() == [15.0]


def test_size_buckets_separate_overbets_from_pot_bets():
    from apbot.opponents.model import size_bucket

    assert size_bucket(4, 10) == "fold_small"
    assert size_bucket(8, 10) == "fold_medium"
    assert size_bucket(10, 10) == "fold_large"
    assert size_bucket(20, 10) == "fold_large"
    assert size_bucket(21, 10) == "fold_overbet"
    assert size_bucket(375, 25) == "fold_overbet"


def test_observed_folds_land_in_the_bucket_the_sizing_query_uses():
    from apbot.opponents.model import facing_bucket, size_bucket

    # a 375-chip shove into 25: the opponent faces 375 with 400 committed before its action
    assert facing_bucket(375, 400) == size_bucket(375, 25) == "fold_overbet"
    assert facing_bucket(25, 50) == size_bucket(25, 25) == "fold_large"
    assert facing_bucket(8, 20) == size_bucket(8, 12) == "fold_medium"


def _bid_conditioned_model(informative: bool = True) -> OpponentModel:
    """40 earlier bids spread over 0.5..1.5 x pot, then 200 hands. Informative: the top tercile always
    folds and the rest always call. Uninformative: folds alternate regardless of the bid."""
    m = OpponentModel(StrategyParams(), bid_conditioned_folds=True)
    for i in range(40):
        m.observe_bid(int(10 * (0.5 + i / 40)), 10)
        m.end_hand()
    rng = np.random.default_rng(0)
    for _ in range(200):
        x = int(rng.integers(5, 15))
        m.observe_bid(x, 10)
        fold = (m.bid_bin == 2) if informative else bool(m.hand % 2)
        m.observe_action(_fold_event() if fold else _call_event(), first_preflop_sb=False)
        m.end_hand()
    return m


def test_fold_rate_is_conditioned_on_the_revealed_bid():
    m = _bid_conditioned_model()
    pooled = m.stats["fold_medium"].main.mean
    m.bid_bin = 2
    high = m.fold_to_bet(10, 15)
    m.bid_bin = 0
    low = m.fold_to_bet(10, 15)
    assert high > 0.8 and low < 0.2
    assert low < pooled < high


def test_bid_conditioning_switches_off_when_folds_do_not_depend_on_the_bid():
    m = _bid_conditioned_model(informative=False)
    assert not m.bid_folds_differ("fold_medium")
    m.bid_bin = 2
    assert m.fold_to_bet(10, 15) == m.stats["fold_medium"].main.mean
    assert _bid_conditioned_model().bid_folds_differ("fold_medium")


def test_constant_bidder_lands_in_the_middle_tercile():
    m = OpponentModel(StrategyParams(), bid_conditioned_folds=True)
    for _ in range(40):
        m.observe_bid(20, 10)
        assert m.bid_bin in (None, 1)
        m.end_hand()
    m.observe_bid(20, 10)
    assert m.bid_bin == 1


# ---------------------------------------------------------------------- raise-range model (doc §4.4 / §5)


def test_contamination_zero_is_the_original_likelihood():
    pct = np.linspace(0.005, 0.995, 100)
    for aggressive in (True, False):
        a = action_likelihood(pct, aggressive, q_aggr=0.3, tau=0.02, q_fold=0.2)
        b = action_likelihood(pct, aggressive, q_aggr=0.3, tau=0.02, q_fold=0.2, eps=0.0)
        np.testing.assert_array_equal(a, b)


def test_contamination_keeps_the_marginal_rate_and_lifts_the_floor():
    """Both mixture components have aggression rate q, so the mixture's marginal is still q; a hand
    far below the threshold gets eps * q instead of the 1e-4 clip."""
    pct = (np.arange(100000) + 0.5) / 100000  # uniform over the range
    q, eps = 0.2, 0.3
    aggr = action_likelihood(pct, True, q_aggr=q, tau=0.02, eps=eps)
    assert aggr.mean() == pytest.approx(q, abs=2e-3)
    assert aggr[0] == pytest.approx(eps * q, rel=1e-3)
    passive = action_likelihood(pct, False, q_aggr=q, tau=0.02, eps=eps)
    assert (aggr + passive).max() == pytest.approx(1.0, abs=1e-3)  # no fold component: they sum to 1


def test_below_threshold_estimator_recovers_eps_by_simulation():
    """Method of moments: sum 1{pct < t} / sum t estimates eps under the mixture (docstring)."""
    rng = np.random.default_rng(7)
    q, tau = 0.25, 0.05
    for eps in (0.0, 0.2, 0.5):
        pct = rng.random(400000)
        p_aggr = action_likelihood(pct, True, q_aggr=q, tau=tau, eps=eps)
        shown = pct[rng.random(len(pct)) < p_aggr]  # the hands that raised
        hits = exposure = 0.0
        for x in shown[:20000]:
            below, t = below_threshold(float(x), q, tau)
            hits += below
            exposure += t
        assert hits / exposure == pytest.approx(eps, abs=0.02)


def test_contamination_estimate_starts_at_the_prior_and_learns():
    p = StrategyParams(contamination_eps0=0.05, contamination_prior_n=10)
    m = OpponentModel(p)
    assert m.contamination == pytest.approx(0.05)
    for _ in range(200):  # every shown raise far below the threshold
        m.observe_contamination(True, 0.6)
    assert m.contamination > 0.8
    m2 = OpponentModel(p)
    for _ in range(200):  # value raises only
        m2.observe_contamination(False, 0.6)
    assert m2.contamination < 0.01


def _raise_event(aggressive: bool) -> ActionEvent:
    return ActionEvent(street=3, kind="raise" if aggressive else "call", facing=10, pot_before=30,
                       to=30 if aggressive else 0)


def test_raise_rate_by_card_state_is_shrunk_to_the_pooled_rate():
    off = OpponentModel(StrategyParams())
    on = OpponentModel(StrategyParams(raise_by_card_state=True, raise_state_prior=10))
    for m in (off, on):
        for i in range(100):
            m.card_state = "lost" if i % 2 else "won"
            # raises every bet after losing the card, never after winning it
            m.observe_action(_raise_event(m.card_state == "lost"), first_preflop_sb=False)
    pooled = off.rate("raise_vs_bet")
    on.card_state, off.card_state = "lost", "lost"
    assert off.raise_rate() == pooled  # flag off: pooled, whatever the state
    assert on.raise_rate() == pytest.approx((10 * pooled + 50) / (10 + 50))
    on.card_state = None  # preflop / no auction yet
    assert on.raise_rate() == pooled
    on.end_hand()
    assert on.card_state is None

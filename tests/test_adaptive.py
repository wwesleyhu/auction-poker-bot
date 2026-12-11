"""Adaptive opponents (docs/adaptive-opponents-tdd.md §10).

Fast tests check the learners against known answers (synthetic data, closed forms vs. Monte Carlo,
canonical constants) and the bots' mechanics in short matches. The §10 sanity tests that compare
bots over many full matches are marked ``slow`` (``uv run pytest -m slow``): each adversary must beat
a simpler target before its result against ``final`` means anything.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as sps

from apbot.core.cards import parse_cards
from apbot.core.config import GameConfig
from apbot.core.types import Bid, Call, Fold, Raise, RoundView
from apbot.engine.match import play_match
from apbot.opponents.adaptive.counter_cbet import (
    CounterCbet,
    break_even_fold_rate,
    raise_ev,
    situation,
    size_bucket,
)
from apbot.opponents.adaptive.exp3_meta import Exp3Meta
from apbot.opponents.adaptive.features import board_texture, straight_possible
from apbot.opponents.adaptive.learners import (
    RLS,
    BetaCounter,
    Exp3,
    RLSBidModel,
    lognormal_cdf,
    lognormal_partial_mean,
    lognormal_quantile,
)
from apbot.opponents.adaptive.mirror import category_distribution, share_percentile
from apbot.opponents.adaptive.pusher import Pusher
from apbot.opponents.adaptive.sniper import (
    Sniper,
    bid_grid,
    break_even_bid,
    expected_value,
    final_style_win_equity,
    implied_odds_bonus,
)
from apbot.opponents.adaptive.switcher import POOLS, draw_schedule
from apbot.registry import ADVERSARIAL, make

CFG = GameConfig()


# ---------------------------------------------------------------------- RLS (TDD §10 row 1)


def _linear_stream(rng, theta_before, theta_after, n=1000, shift_at=500, noise=0.1):
    d = len(theta_before)
    for t in range(n):
        phi = np.r_[1.0, rng.normal(size=d - 1)]
        theta = theta_before if t < shift_at else theta_after
        yield t, phi, float(theta @ phi + noise * rng.normal())


def test_rls_converges_then_recovers_from_a_shift():
    """||theta_hat - theta|| < 0.1 by t = 400, and again within 150 hands of a shift at t = 500.
    With forgetting 0.99 the old regime still holds 0.99^150 = 22% of the weight 150 hands later, so
    the error then is about 0.22 x the shift plus an estimation-noise floor of about 0.02-0.03 (noise
    0.1, 8 parameters): "< 0.1 within 150 hands" holds only for shifts up to about 0.3. This one is
    0.3; test_rls_forgets_at_the_derived_rate checks the decay itself for a large shift."""
    rng = np.random.default_rng(0)
    theta0 = rng.normal(size=8)
    shift = rng.normal(size=8)
    theta1 = theta0 + 0.3 * shift / np.linalg.norm(shift)
    rls = RLS(8, forget=0.99)
    for t, phi, y in _linear_stream(rng, theta0, theta1):
        rls.update(phi, y)
        if t == 399:
            assert np.linalg.norm(rls.theta - theta0) < 0.1
        if t == 649:
            assert np.linalg.norm(rls.theta - theta1) < 0.1


def test_rls_forgets_at_the_derived_rate():
    """[Derived] After a shift, the old regime's weight n hands later is lambda^n, so the error
    decays like lambda^n * ||shift|| (here for a shift of norm 3, far too big to meet 0.1 in 150 hands)."""
    lam = 0.99
    ratios = {50: [], 150: [], 300: []}
    for seed in range(20):
        rng = np.random.default_rng(seed)
        theta0 = rng.normal(size=4)
        theta1 = theta0 + 3.0 * np.eye(4)[1]
        rls = RLS(4, forget=lam)
        for t, phi, y in _linear_stream(rng, theta0, theta1, n=801):
            rls.update(phi, y)
            if t - 499 in ratios:
                ratios[t - 499].append(np.linalg.norm(rls.theta - theta1) / (3.0 * lam ** (t - 499)))
    for n, r in ratios.items():
        assert 0.75 < np.mean(r) < 1.25, (n, np.mean(r))


def test_rls_windup_guard_bounds_unexcited_directions():
    rng = np.random.default_rng(1)
    rls = RLS(3, forget=0.99, s0=1e3)
    for _ in range(2000):  # the last feature is never excited
        rls.update(np.array([1.0, rng.normal(), 0.0]), 1.0)
    assert np.linalg.eigvalsh(rls.S).max() <= 1e3 * (1 + 1e-9)


def test_bid_model_r2_is_high_for_a_predictable_bidder_and_near_zero_for_noise():
    rng = np.random.default_rng(2)
    good, noise = RLSBidModel(2), RLSBidModel(2)
    for _ in range(400):
        pot = int(rng.choice([4, 6, 12, 24, 60]))
        phi = np.array([1.0, math.log1p(pot)])
        good.update(phi, 0.5 * pot)
        noise.update(phi, float(rng.integers(0, 50)))
    assert good.r2 > 0.95 and good.r2_vs_marginal > 0.95
    assert noise.r2 < 0.05


# ---------------------------------------------------------------------- log-normal bid model


@pytest.mark.parametrize("m, s", [(2.0, 0.5), (0.3, 1.2), (-0.5, 1.0)])
def test_lognormal_closed_forms_match_monte_carlo(m, s):
    rng = np.random.default_rng(3)
    x = np.maximum(np.expm1(rng.normal(m, s, 2_000_000)), 0.0)  # bids, with the atom at 0
    for b in (0.0, 1.0, 5.0, 30.0):
        assert lognormal_cdf(b, m, s) == pytest.approx(np.mean(x <= b), abs=2e-3)
        pm = x * (x <= b)
        assert lognormal_partial_mean(b, m, s) == pytest.approx(
            pm.mean(), abs=4 * pm.std() / math.sqrt(len(x)) + 1e-9
        )
    for q in (0.1, 0.25, 0.5, 0.9):
        b = lognormal_quantile(q, m, s)
        assert b == 0.0 or lognormal_cdf(b, m, s) == pytest.approx(q, abs=1e-9)


def test_sniper_ev_matches_monte_carlo_payoffs():
    """The closed-form EV equals the mean payoff over sampled opponent bids (ties have prob. 0)."""
    rng = np.random.default_rng(4)
    m, s, pot, e_w, e_l, e_t, bonus = 2.5, 0.8, 12.0, 0.62, 0.35, 0.5, 3.0
    x = np.maximum(np.expm1(rng.normal(m, s, 1_000_000)), 0.0)
    for b in (3.0, 11.0, 40.0):
        pay = np.where(b > x, e_w * (pot + x) - x + bonus, e_l * (pot + b))
        ev = float(expected_value(np.array([b]), pot, e_w, e_l, e_t, m, s, bonus)[0])
        assert ev == pytest.approx(pay.mean(), abs=4 * pay.std() / 1000)


def test_implied_odds_bonus_gives_mu_times_b_star():
    """Both ways of applying mu (final's equity transform, the sniper's chip bonus) put the
    break-even bid at mu * b*."""
    pot, e_w, e_l, mu = 10.0, 0.6, 0.35, 1.8
    d = e_w - e_l
    target = break_even_bid(d, pot, mu)
    assert target == pytest.approx(mu * pot * d / (1 - d))
    bonus = implied_odds_bonus(d, pot, mu)
    assert e_w * (pot + target) - target + bonus == pytest.approx(e_l * (pot + target))
    ew2 = final_style_win_equity(e_w, e_l, mu)
    assert ew2 * (pot + target) - target == pytest.approx(e_l * (pot + target))


def test_best_response_snipes_or_pushes_a_predictable_bidder():
    """Against a bidder known to bid ~20: bid over it when the card is worth more than 20, just
    under it (to make it pay) when the card is worth less."""
    m, s, pot = math.log1p(20), 0.02, 10.0
    grid = np.arange(0, 391)
    high = grid[np.argmax(expected_value(grid, pot, 0.85, 0.15, 0.5, m, s))]  # b* = 10 * .7/.3 = 23
    low = grid[np.argmax(expected_value(grid, pot, 0.55, 0.45, 0.5, m, s))]  # b* = 1.1
    assert high > 20
    assert 16 <= low < 20


def test_bid_grid_is_log_spaced_and_covers_small_bids():
    g = bid_grid(390, 64)
    assert g[0] == 0 and g[-1] == 390 and len(g) <= 64
    assert set(range(10)) <= set(g.tolist())


# ---------------------------------------------------------------------- Beta counts, EXP3 (§10 row 2)


def test_beta_counter_mean_quantile_and_decay():
    c = BetaCounter(halflife=150)
    for k in range(10):
        c.observe(k < 7)
    assert c.mean == pytest.approx(8 / 12)
    assert c.quantile(0.2) == pytest.approx(sps.beta.ppf(0.2, 8, 4))
    for _ in range(150):
        c.decay()
    assert c.n == pytest.approx(5.0) and c.events == pytest.approx(3.5)


def test_exp3_constants_match_corollary_3_2():
    """TDD §9: K = 5, g = 40 blocks -> gamma = 0.342 and a bound of ~47 > 40 (vacuous in one match)."""
    assert Exp3.default_gamma(5, 40) == pytest.approx(math.sqrt(5 * math.log(5) / ((math.e - 1) * 40)))
    assert Exp3.default_gamma(5, 40) == pytest.approx(0.342, abs=1e-3)
    assert Exp3.regret_bound(5, 40) == pytest.approx(47.0, abs=0.5)
    assert Exp3.default_gamma(5, 1) == 1.0


def test_exp3_finds_the_best_bernoulli_arm():
    """3 arms with means (0.4, 0.5, 0.7), 2000 rounds, gamma from Cor. 3.2 with g = 2000: the best
    arm's probability at the end, averaged over 50 seeds, exceeds 0.6."""
    means = np.array([0.4, 0.5, 0.7])
    final_p = []
    for seed in range(50):
        rng = np.random.default_rng(seed)
        bandit = Exp3(3, Exp3.default_gamma(3, 2000))
        for _ in range(2000):
            k = bandit.draw(rng)
            bandit.update(k, float(rng.random() < means[k]))
        final_p.append(bandit.probs()[2])
    assert np.mean(final_p) > 0.6


def test_exp3_rejects_unbounded_rewards():
    with pytest.raises(ValueError):
        Exp3(3, 0.1).update(0, 1.5)


# ---------------------------------------------------------------------- features


def test_board_texture():
    assert board_texture(parse_cards("As Ks 2s")) == (0.0, 1.0, 0.0, 0.0, 1.0)
    paired, mono, two, conn, high = board_texture(parse_cards("7h 7d 9h"))
    assert (paired, mono, two, conn) == (1.0, 0.0, 1.0, 1.0) and high == pytest.approx(7 / 12)
    assert straight_possible([12, 0, 3])  # A-2-5: wheel draw
    assert straight_possible([12, 11, 8])  # A-K-T
    assert not straight_possible([11, 6, 0])  # K-8-2


# ---------------------------------------------------------------------- counter-c-bet


def _facing(bet: int, pot_before: int, me_pip: int = 0, board="7s 8h 2c", bids=(10, 20)):
    stacks = (400 - pot_before // 2 - me_pip, 400 - pot_before // 2 - bet)
    return RoundView(
        seat=0,
        street=3,
        auction=False,
        hole=parse_cards("Ac Kd"),
        board=parse_cards(board),
        pips=(me_pip, bet),
        stacks=stacks,
        bids=bids,
        opp_n_hole=3,
        legal=frozenset({Fold, Call, Raise}),
        raise_bounds=(2 * bet, stacks[0] + me_pip),
        bid_bounds=None,
    )


def test_fold_equity_threshold_and_ev():
    """They bet B = 10 into P = 10. Raising to R = 25 risks 25 to win 20: break-even fold rate
    R / (P + B + R) = 25 / 45 (TDD §6)."""
    v = _facing(bet=10, pot_before=10)
    assert break_even_fold_rate(v, 25) == pytest.approx(25 / 45)
    assert raise_ev(25 / 45, 0.0, v, 25) == pytest.approx(0.0, abs=1e-12)
    assert raise_ev(0.5, 0.5, v, 25) == pytest.approx(0.5 * 20 + 0.5 * (0.5 * 60 - 25))  # final pot 10+2*25
    assert situation(v) == ("opp", 3, "pot")
    assert size_bucket(5, 10) == "small" and size_bucket(30, 10) == "over"


def test_counter_cbet_bluff_raises_only_when_the_lower_bound_clears():
    bot = CounterCbet(explore=0.0)
    bot.new_match(CFG, np.random.default_rng(0))
    v = _facing(bet=10, pot_before=10)
    bot.new_hand(None, v)
    assert not isinstance(bot.decide(None, v), Raise)  # no data: lower bound ~0.2 < 0.56
    cell = bot.cells[situation(v)]
    for _ in range(60):
        cell.observe(True)
    assert isinstance(bot.decide(None, v), Raise)  # always folds: raise with a junk hand


def test_counter_cbet_learns_from_the_response_to_our_raise():
    """Against cbet_fold (folds to any raise without two pair+), recorded responses are mostly folds."""
    bot = make("counter_cbet")
    play_match(make("cbet_fold"), bot, CFG, 300, root_seed=5)
    n = sum(c.n for c in bot.cells.values())
    f = sum(c.events for c in bot.cells.values())
    assert n > 5 and f / n > 0.5


# ---------------------------------------------------------------------- switcher (§10 row 6)


@pytest.mark.parametrize("variant", sorted(POOLS))
def test_switch_schedule_is_geometric_and_uniform_over_styles(variant):
    """Switch rate per hand boundary = h (so E[regime length] = 1/h), and every style starts a regime
    equally often (chi-square). The mean length of the regimes that fit inside a 1000-hand window is
    NOT 1/h: long regimes are more often cut off at the window's edges (length bias), so the rate is
    the unbiased check."""
    k, h = len(POOLS[variant]), 1 / 100
    starts, switches = [], 0
    for seed in range(400):
        sched = draw_schedule(np.random.default_rng(seed), 1000, k, h)
        cuts = np.flatnonzero(np.diff(sched)) + 1
        switches += len(cuts)
        starts += [int(sched[i]) for i in np.r_[0, cuts]]
    assert sps.chisquare(np.bincount(starts, minlength=k)).pvalue > 0.001
    assert switches / (400 * 999) == pytest.approx(h, rel=0.05)  # SE ~ 1.6% of h


def test_switch_times_are_identical_in_both_seats_of_a_duplicate_match():
    runs = []
    for a_first_sb in (True, False):
        bot = make("switch_all")
        play_match(make("check_call"), bot, CFG, 300, root_seed=42, a_first_sb=a_first_sb)
        runs.append((bot.switch_hands, [t["style"] for t in bot.trace]))
    assert runs[0] == runs[1]
    assert len(runs[0][0]) > 0
    other = make("switch_all")
    play_match(make("check_call"), other, CFG, 300, root_seed=43)
    assert other.switch_hands != runs[0][0]  # different matches get different schedules


# ---------------------------------------------------------------------- mirror (§10 row 7)


def test_share_percentile_bets_exactly_the_top_share():
    dist = category_distribution(3, 2)
    assert dist.sum() == pytest.approx(1.0) and dist[0] > 0.4  # high card is the most common flop hand
    rng = np.random.default_rng(6)
    cats = rng.choice(len(dist), 200_000, p=dist)
    pct = np.array(
        [share_percentile(int(c), dist, u) for c, u in zip(cats[:20_000], rng.random(20_000), strict=True)]
    )
    for r in (0.1, 0.3, 0.6):
        assert np.mean(pct >= 1 - r) == pytest.approx(r, abs=0.015)


def test_mirror_copies_a_maniac_within_100_hands():
    bot = make("mirror")
    play_match(make("maniac"), bot, CFG, 100, root_seed=7)
    assert bot.trace[-1]["r_pf"] > 0.8 and bot.trace[-1]["open_frac"] > 0.8


# ---------------------------------------------------------------------- integration


@pytest.mark.parametrize("name", ADVERSARIAL)
@pytest.mark.parametrize("opp", ["random", "final"])
def test_adversaries_play_legally(name, opp):
    bot = make(name)
    df = play_match(make(opp), bot, CFG, 100, root_seed=8)
    assert df.attrs["b_violations"] == 0 and bot.repairs == 0
    assert len(bot.trace) == 100


def test_exp3_meta_records_block_probabilities():
    bot = make("exp3_meta")
    play_match(make("check_call"), bot, CFG, 100, root_seed=9)
    ends = [t for t in bot.trace if t["block_end"]]
    assert len(ends) == 4 and all(sum(t["probs"]) == pytest.approx(1.0) for t in ends)


def test_exp3_meta_persists_weights_across_a_series():
    bot = make("exp3_meta")
    bot.persist = True
    play_match(make("check_call"), bot, CFG, 50, root_seed=10)
    w = bot.bandit.log_w.copy()
    play_match(make("check_call"), bot, CFG, 50, root_seed=11)
    assert bot.matches_played == 2 and not np.allclose(bot.bandit.log_w, 0) and bot.bandit.t == 4
    assert np.all(bot.bandit.log_w >= w - 1e-12)  # weights only grow with rewards >= 0


def test_bid_paths_return_legal_bids_when_all_in():
    v = RoundView(
        seat=1,
        street=3,
        auction=True,
        hole=parse_cards("Ac Kd"),
        board=parse_cards("7s 8h 2c"),
        pips=(0, 0),
        stacks=(0, 0),
        bids=(None, None),
        opp_n_hole=2,
        legal=frozenset({Bid}),
        raise_bounds=None,
        bid_bounds=(0, 0),
    )
    for name in ("sniper", "pusher", "counter_cbet", "mirror"):
        bot = make(name)
        bot.new_match(CFG, np.random.default_rng(0))
        bot.new_hand(None, v)
        assert bot.act(None, v) == Bid(0)


# ---------------------------------------------------------------------- §10 sanity tests (slow)


# Controls. TDD §10 compares three adversaries with bots that differ from them in more than the feature
# under test (made_hand also bids differently; nit never folds once it has bet), so those comparisons
# measure something else (TDD Appendix A, "§10 controls"; docs/adversarial-evaluation.md §8.2). Each
# control below is the adversary itself with only that feature switched off.


def _sniper_without_model() -> Sniper:
    """The sniper's cold-start rule (mu b*) for the whole match: same betting and card valuation, no
    bid prediction."""
    return Sniper(warmup=10**9, name="sniper-nomodel")


class _PusherPushOff(Pusher):
    """The pusher with pushing switched off: where it would push, it bids 0."""

    def choose_bid(self, view: RoundView) -> int:
        b = super().choose_bid(view)
        if self.auction is not None and self.auction.get("mode") == "push":
            self.auction["bid"] = 0
            return 0
        return b


class _CounterCbetNoRaise(CounterCbet):
    """counter_cbet's bids and made_hand's betting, never raising over a bet."""

    def _raise(self, view: RoundView):
        return None


def _make(bot):
    return make(bot) if isinstance(bot, str) else bot()


def _paired_bb100(bot_a, bot_b, opp: str, seeds) -> tuple[np.ndarray, list, list]:
    """Per seed, duplicate bb/100 of bot_a and of bot_b (registry names or constructors) against ``opp``
    (same decks for both), plus the bots of every half (to read their traces)."""
    out, bots_a, bots_b = [], [], []
    for seed in seeds:
        row = []
        for b, keep in ((bot_a, bots_a), (bot_b, bots_b)):
            total = 0.0
            for a_first_sb in (True, False):
                bot = _make(b)
                df = play_match(bot, make(opp), CFG, 1000, root_seed=seed, a_first_sb=a_first_sb)
                total += df.a_delta.mean() / 2
                keep.append(bot)
            row.append(total * 100 / 2)
        out.append(row)
    return np.array(out), bots_a, bots_b


def _lower_95(d: np.ndarray) -> float:
    return float(d.mean() - sps.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)))


@pytest.mark.slow
def test_sniper_learns_a_pot_proportional_bidder_and_its_prediction_pays():
    """§10: vs bid0.5pot (bid fully predictable from the pot) R^2 > 0.95, and the bid model earns chips:
    the sniper beats its own no-prediction version (paired over seeds; measured +129 +- 36 bb/100).

    TDD §10 names made_hand as the control. The auction is second-price (RULES.md), and made_hand bids
    at least 0.7 pot, so against a 0.5-pot bidder it already buys every card at the lowest price
    possible; a sniper can only gain by declining cards, and at mu 4.2-7.5 it measured +10 to +16 over
    made_hand. That comparison tests the card valuation, not the prediction."""
    scores, snipers, _ = _paired_bb100("sniper", _sniper_without_model, "bid0.5pot", range(8))
    assert np.median([s.trace[-1]["r2"] for s in snipers]) > 0.95
    lo = _lower_95(scores[:, 0] - scores[:, 1])
    assert lo > 0, ((scores[:, 0] - scores[:, 1]).mean(), lo)


def _price_over_b_star(a0) -> float:
    won = [a for a in a0.auction_log if a["bid"] > a["opp_bid"] and a["b_star"] > 0]
    return float(np.mean([a["opp_bid"] / a["b_star"] for a in won])) if won else float("nan")


@pytest.mark.slow
def test_pusher_raises_the_price_a0_pays():
    """§10: A0 (no cap)'s mean price / b* over its won auctions is higher against the pusher than
    against the same pusher with pushing off, paired by seed (measured 0.36 vs 0.005).

    TDD §10 names made_hand as the control: A0 then wins about 7 of 628 auctions (made_hand bids
    0.7-1.3 pot), only where the opponent bid just under A0, so the ratio says nothing about pushing."""
    ratios = []
    for seed in range(8):
        row = []
        for opp in (Pusher, _PusherPushOff):
            a0 = make("A0")
            play_match(a0, opp(), CFG, 1000, root_seed=seed)
            row.append(_price_over_b_star(a0))
        ratios.append(row)
    r = np.array(ratios)
    r = r[~np.isnan(r).any(axis=1)]
    assert len(r) >= 5
    assert sps.ttest_rel(r[:, 0], r[:, 1], alternative="greater").pvalue < 0.05, r


@pytest.mark.slow
def test_counter_cbet_profits_from_raising_a_cbet_folder_and_raises_more_over_time():
    """§10, with cbet_fold in place of nit for both halves (TDD Appendix A): raising earns chips against
    a bettor that folds to raises (counter_cbet beats its no-raise version, paired; measured +259 +- 64
    bb/100), and its raise frequency rises over the match.

    Against nit raising costs 71 +- 16 bb/100 (16 seeds): nit bets only two pair or better and re-raises
    them, so there is no fold equity to find; counter_cbet correctly never bluffs it, and the cost is
    its value raises into nit's value bets plus exploration."""
    scores, _, _ = _paired_bb100("counter_cbet", _CounterCbetNoRaise, "cbet_fold", range(8))
    lo = _lower_95(scores[:, 0] - scores[:, 1])
    assert lo > 0, ((scores[:, 0] - scores[:, 1]).mean(), lo)
    first, second = [], []
    for seed in range(8):
        bot = make("counter_cbet")
        play_match(bot, make("cbet_fold"), CFG, 1000, root_seed=seed)
        rate = lambda tr: sum(t["raises"] for t in tr) / max(sum(t["spots"] for t in tr), 1)  # noqa: E731
        first.append(rate(bot.trace[:500]))
        second.append(rate(bot.trace[500:]))
    assert sps.ttest_rel(second, first, alternative="greater").pvalue < 0.05, (first, second)


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason="deployed exp3_meta (M = 20, one match) can't concentrate: docs/adversarial-evaluation.md §8.2",
)
def test_exp3_meta_concentrates_on_a_value_betting_expert_vs_check_call():
    """§10 as written: vs check_call, the weight moves to made_hand or maniac (2 of 5 experts: 0.4 by
    chance) within one match. Expected to fail with the deployed settings: against check_call 48-81%
    of blocks clip at reward 1 (M = 20 chips per hand), so made_hand-style experts and maniac score
    0.92-0.94 alike; unclipped (M = 400) they differ by 0.03 per block, too little for 40 blocks.
    strict: if exp3_meta changes so this passes, the test fails and the doc must be updated."""
    shares = []
    for seed in range(8):
        bot = make("exp3_meta")
        play_match(bot, make("check_call"), CFG, 1000, root_seed=seed)
        p = bot.trace[-1]["probs"]
        names = bot.expert_names
        shares.append(p[names.index("made_hand")] + p[names.index("maniac")])
    assert np.mean(shares) > 0.6, shares


@pytest.mark.slow
def test_exp3_meta_concentrates_when_rewards_discriminate():
    """The meta-bot's learning loop works when block rewards separate the experts: with M = 60 (few
    clipped blocks) and weights kept over a 20-match series vs check_call, made_hand + maniac end
    above 0.6 (measured 0.686; maniac alone 0.555, vs 0.2 uniform)."""
    shares = []
    for seed in range(8):
        bot = Exp3Meta(M=60.0, persist=True, n_matches=20)
        for m in range(20):
            play_match(bot, make("check_call"), CFG, 1000, root_seed=seed * 100 + m)
        p = bot.trace[-1]["probs"]
        names = bot.expert_names
        shares.append(p[names.index("made_hand")] + p[names.index("maniac")])
    assert np.mean(shares) > 0.6, shares


@pytest.mark.slow
@pytest.mark.parametrize("name", ADVERSARIAL)
def test_20_clocked_matches_vs_random(name):
    """§10: 20 matches vs random with the clock on: no illegal actions, no timeouts, < 15 s each."""
    cfg = GameConfig(enforce_clock=True)
    for seed in range(20):
        bot = make(name)
        df = play_match(make("random"), bot, cfg, 1000, root_seed=seed)
        assert df.attrs["b_violations"] == 0 and bot.repairs == 0
        assert df.attrs["b_time_used"] < 15.0

"""Spec for strategy/value_of_info.py and strategy/bidding.py (strategy TDD §9, test plan §17)."""

import numpy as np
import pytest

from apbot.eval.equity import AuctionEquities
from apbot.opponents.model import AntiPush
from apbot.strategy.bidding import add_noise, bid_opt, bin_bid, clip_legal, ev_aware_noise, expected_value
from apbot.strategy.value_of_info import b_star, with_implied_odds

EQ = AuctionEquities(eq_win=0.8, eq_lose=0.4, eq_tie=0.5, n=0)
POT = 20


def test_b_star_closed_form():
    # b* = P Delta / (1 - Delta) = 20 * 0.4 / 0.6
    assert b_star(EQ, POT) == pytest.approx(40 / 3)
    assert b_star(EQ, POT, mu=1.8) == pytest.approx(1.8 * 40 / 3)


def test_b_star_is_the_indifference_point():
    q = b_star(EQ, POT)
    assert EQ.eq_win * (POT + q) - q == pytest.approx(EQ.eq_lose * (POT + q))


def test_expected_value_three_cases():
    q = np.array([10.0])
    assert expected_value(11, q, EQ, POT) == pytest.approx(0.8 * 30 - 10)  # win, pay their bid
    assert expected_value(9, q, EQ, POT) == pytest.approx(0.4 * 29)  # lose, they pay mine
    assert expected_value(10, q, EQ, POT) == pytest.approx(0.5 * 40 - 10)  # tie, both pay


def test_price_pushing_against_overbidder():
    """Opponent always bids 20 > b* (13.3): the best response loses the card at the highest price, 19."""
    assert bid_opt(EQ, POT, np.full(50, 20.0), max_bid=398) == 19


def test_win_cheaply_against_underbidder():
    assert bid_opt(EQ, POT, np.full(50, 5.0), max_bid=398) > 5


def _random_spot(rng):
    el = rng.uniform(0.05, 0.6)
    ew = min(0.99, el + rng.uniform(0, 0.4))
    return AuctionEquities(ew, el, rng.uniform(el, ew), 0), int(rng.integers(4, 200))


def test_b_opt_at_least_b_star_without_ties():
    """§9.3: b_opt >= b* whenever 1 - F(b*) > 0. Atoms at non-integer values rule out ties."""
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(3000):
        eq, pot = _random_spot(rng)
        bs = b_star(eq, pot)
        x = rng.exponential(bs + 1, size=20) + 0.5 * rng.random(20) + 1e-3
        x = x[np.abs(x - np.round(x)) > 1e-6]
        if not (x > bs).any():
            continue
        checked += 1
        assert bid_opt(eq, pot, x, 398) >= np.floor(bs)
    assert checked > 2000


def test_anti_push_cap_triggers_on_overpriced_wins():
    ap = AntiPush(window=50, min_obs=10, rho0=0.3)
    for _ in range(9):
        ap.record_win(price=30, b_star=10)
    assert not ap.triggered  # too few observations
    ap.record_win(price=30, b_star=10)
    assert ap.triggered and ap.rho == 1.0
    for _ in range(50):
        ap.record_win(price=5, b_star=10)
    assert not ap.triggered and len(ap.history) == 50


def test_noise_binning_and_legality():
    rng = np.random.default_rng(1)
    noisy = [add_noise(100, 0.2, rng) for _ in range(2000)]
    assert 80 <= min(noisy) and max(noisy) <= 120
    assert bin_bid(13, 100) == 10 and bin_bid(70, 100) == 80
    for b in (-5, 0, 3.4, 1e9):
        out = clip_legal(b, (0, 37))
        assert isinstance(out, int) and 0 <= out <= 37


def test_implied_odds_equities_scale_b_star_by_mu():
    """with_implied_odds: b* of the adjusted equities equals mu * b* of the raw ones."""
    rng = np.random.default_rng(2)
    for _ in range(500):
        eq, pot = _random_spot(rng)
        mu = rng.uniform(1, 5)
        adj = with_implied_odds(eq, mu)
        assert b_star(adj, pot) == pytest.approx(b_star(eq, pot, mu), rel=1e-9, abs=1e-9)
        assert adj.eq_lose == eq.eq_lose and adj.eq_tie == eq.eq_tie


def test_b_opt_with_implied_odds_respects_mu_b_star():
    """Against an underbidder at 30 with mu * b* = 40 > 30, the mu-consistent best response wins
    the card; the raw (mu = 1) one, with b* = 13.3 < 30, would let them have it."""
    x = np.full(50, 30.0)
    assert bid_opt(EQ, POT, x, 398) < 30
    assert bid_opt(with_implied_odds(EQ, 3.0), POT, x, 398) > 30


def test_ev_aware_noise_never_crosses_a_fixed_bid():
    """Fixed bidder at 100, b* = 13.3: the best response is 99 (lose, they pay 99). Plain +-20% noise
    would often bid > 100 and buy the card at 100; EV-aware noise stays at or below 99."""
    rng = np.random.default_rng(3)
    x = np.full(50, 100.0)
    b = bid_opt(EQ, POT, x, 398)
    assert b == 99
    draws = [ev_aware_noise(b, 0.2, rng, EQ, POT, x, 398) for _ in range(500)]
    assert max(draws) <= 99 and len(set(draws)) > 1  # still randomized


def test_ev_aware_noise_cost_is_bounded():
    """No opponent bid near b: EV rises e_L = 0.4 per chip (losing, they pay our bid), so the draw
    keeps only bids within tol * P = 2 chips of EV of the best one: 55..60, never below."""
    rng = np.random.default_rng(4)
    x = np.full(50, 300.0)
    draws = [ev_aware_noise(50, 0.2, rng, EQ, POT, x, 398) for _ in range(2000)]
    assert set(range(56, 61)) <= set(draws) <= set(range(55, 61))  # 55 sits exactly on the boundary

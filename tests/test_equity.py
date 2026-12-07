"""Spec for eval/equity.py (strategy TDD §6). Exact references: experiments/equity_reference.py."""

import itertools

import numpy as np
import pytest

from apbot.core.cards import card_str, make_deck, parse_cards
from apbot.core.combos import COMBOS
from apbot.eval.equity import (
    delta_vs_random,
    equity,
    equity_pair_crn,
    equity_samples,
    holdem_equity,
    sample_without_replacement,
)


def test_sampler_rows_are_distinct_and_from_pool():
    pool = make_deck("TJQKA")
    s = sample_without_replacement(pool, 5, 1000, np.random.default_rng(0))
    assert s.shape == (1000, 5)
    assert all(len(set(r)) == 5 for r in s.tolist())
    assert set(s.ravel().tolist()) <= set(pool.tolist())


@pytest.mark.parametrize("hero, villain, exact", [("AsAh", "KdKc", 0.81255), ("AsKd", "2c2h", 0.46960)])
def test_known_preflop_matchups(hero, villain, exact):
    r = holdem_equity(parse_cards(hero), (), [parse_cards(villain)], 200_000, np.random.default_rng(0))
    assert abs(r.equity - exact) < 3 * r.stderr


def test_dominated_on_river_is_exact():
    board = parse_cards("2c7d9hJs3c")
    r = holdem_equity(parse_cards("AsAd"), board, [parse_cards("KsKd")], 1_000, np.random.default_rng(0))
    assert r.equity == 1.0


def test_three_hole_cards_help():
    rng = np.random.default_rng(0)
    two = holdem_equity(parse_cards("8s9s"), parse_cards("2c7dTh"), None, 50_000, rng)
    three = holdem_equity(parse_cards("8s9sJd"), parse_cards("2c7dTh"), None, 50_000, rng)
    assert three.equity > two.equity


def test_weighted_range_is_respected():
    """A range with all weight on one combo equals equity vs. that combo."""
    class One:
        combos = COMBOS
        w = np.zeros(len(COMBOS))
    kc, kd = parse_cards("KcKd")
    k = int(np.flatnonzero((COMBOS[:, 0] == kc) & (COMBOS[:, 1] == kd))[0])
    One.w[k] = 1.0
    s = equity_samples(parse_cards("AsAh"), (), One, 5_000, np.random.default_rng(1))
    assert set(s.idx.tolist()) == {k}


def test_blocked_combos_are_never_sampled():
    hero, board = parse_cards("AsAh"), parse_cards("Ks9s2d")
    s = equity_samples(hero, board, None, 20_000, np.random.default_rng(2))
    used = set(s.idx.tolist())
    known = set(hero + board)
    assert all(not (set(COMBOS[k].tolist()) & known) for k in used)


def _exact(hero, board, villain, villain_extra):
    """Exact equity by enumeration with eval7 (the official engine's evaluator)."""
    eval7 = pytest.importorskip("eval7")
    ev = {c: eval7.Card(card_str(c)) for c in range(52)}
    rest = [c for c in range(52) if c not in (*hero, *board, *villain)]
    total = n = 0.0
    for extra in itertools.combinations(rest, villain_extra):
        pool = [c for c in rest if c not in extra]
        for run in itertools.combinations(pool, 5 - len(board)):
            full = [*board, *run]
            a = eval7.evaluate([ev[c] for c in (*hero, *full)])
            b = eval7.evaluate([ev[c] for c in (*villain, *extra, *full)])
            total += 1.0 if a > b else 0.5 if a == b else 0.0
            n += 1
    return total / n


@pytest.mark.reference
def test_agrees_with_exact_enumeration_on_50_random_spots():
    """TDD §6: agreement with an exact reference on 50 random spots, mixing 2/3 hole cards per side.
    With 50 spots a 3-SE bound fails somewhere ~13% of the time by chance alone, so the per-spot bound
    is Bonferroni-corrected: |z| < 3.5 (two-sided p = 4.7e-4 per spot, ~2% family-wise)."""
    rng = np.random.default_rng(42)
    for spot in range(50):
        hero_n, opp_extra = [(2, 0), (3, 0), (2, 1)][spot % 3]
        board_n = 4 if opp_extra else 3
        deck = rng.permutation(52).tolist()
        hero, villain = deck[:hero_n], deck[hero_n : hero_n + 2]
        board = deck[hero_n + 2 : hero_n + 2 + board_n]
        exact = _exact(hero, board, villain, opp_extra)

        class R:
            combos = np.array([sorted(villain)], np.int8)
            w = np.ones(1)
        e, se = equity(hero, board, R, 20_000, rng, opp_n_hole=2 + opp_extra)
        assert abs(e - exact) < 3.5 * max(se, 1e-3), (spot, e, exact, se)


def test_crn_reduces_the_standard_error_of_delta():
    """CRN vs. independent rollouts on 20 random flops.

    Pointwise X_W >= X_L, so D = X_W - X_L lies in [0, 1] with mean Delta, and by the Bhatia-Davis
    inequality Var(D) <= Delta (1 - Delta). The CRN standard error is therefore bounded by
    sqrt(Delta (1 - Delta) / n), and its advantage over independent runs depends on Delta. Against
    a random hand on random flops Delta is 0.24-0.42 and the measured SE ratio is 0.67-0.82, so the
    TDD's original "< 0.5x" target is not attainable here (see the TDD's implementation notes).
    """
    rng = np.random.default_rng(7)
    n = 4_000
    for _ in range(20):
        deck = rng.permutation(52).tolist()
        hero, board = deck[:2], deck[2:5]
        crn = equity_pair_crn(hero, board, None, n, rng)
        x_w = equity_samples(hero, board, None, n, rng, hero_extra=1).x
        x_l = equity_samples(hero, board, None, n, rng, opp_n_hole=3).x
        se_indep = np.sqrt(x_w.var(ddof=1) / n + x_l.var(ddof=1) / n)
        assert crn.se_delta <= 1.02 * np.sqrt(crn.delta * (1 - crn.delta) / n)  # Bhatia-Davis
        assert crn.se_delta < 0.9 * se_indep


def test_crn_ordering_and_delta_nonnegative():
    a = equity_pair_crn(parse_cards("8s9s"), parse_cards("2c7dTh"), None, 20_000, np.random.default_rng(3))
    assert a.eq_win > a.eq_tie > a.eq_lose and a.delta > 0
    d = delta_vs_random(COMBOS[:200], parse_cards("2c7dTh"), 16, np.random.default_rng(4))
    assert d.min() >= 0.0  # an extra card can never hurt you, pointwise

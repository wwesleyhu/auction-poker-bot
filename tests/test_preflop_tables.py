"""Sanity checks on the shipped preflop tables (eval/preflop_tables.py, TDD §8)."""

import numpy as np
import pytest

from apbot.core.cards import parse_cards
from apbot.core.combos import COMBOS_PER_CLASS, hand_class
from apbot.eval.preflop_tables import load


def cls(text):
    return hand_class(*parse_cards(text))


def test_equity_vs_random_matches_published_values():
    """Published heads-up equity vs. a random hand (DeucesCracked enumeration table):
    AA 85.2%, 72o 34.5%, 32o 32.2%. Tolerance covers rounding plus 3 Monte Carlo SEs."""
    t = load()
    assert t.eq_pf[cls("AsAh")] == pytest.approx(0.852, abs=0.003)
    assert t.eq_pf[cls("7s2d")] == pytest.approx(0.345, abs=0.003)
    assert t.eq_pf[cls("3s2d")] == pytest.approx(0.322, abs=0.003)


def test_class_matrix_is_consistent():
    t = load()
    assert np.allclose(t.eq_vs + t.eq_vs.T, 1.0)
    assert COMBOS_PER_CLASS.sum() == 1326
    pairs = [t.eq_pf[13 * r + r] for r in range(13)]
    assert np.all(np.diff(pairs) > 0)  # bigger pairs have more equity
    assert 0.80 < t.eq_vs[cls("AsAh"), cls("KsKh")] < 0.84  # AA vs KK: 81-83% depending on suits


def test_auction_bonus_is_largest_for_weak_hands():
    """Finding, not a design input: weak hands gain the most from a third card (Delta vs. random)."""
    t = load()
    assert t.aux_bonus[cls("7s2d")] > t.aux_bonus[cls("AsAh")]
    assert np.all((t.aux_bonus > 0.1) & (t.aux_bonus < 0.45))

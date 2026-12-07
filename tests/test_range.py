"""Spec for opponents/range.py (strategy TDD §10)."""

import numpy as np
import pytest

from apbot.core.cards import parse_cards
from apbot.core.combos import COMBOS, N_COMBOS, combo_index
from apbot.opponents.range import Range


def test_uniform_is_normalized_and_blocks_known_cards():
    known = parse_cards("AsKd2c7dTh")
    r = Range.uniform(known)
    assert r.w.sum() == pytest.approx(1.0)
    has_known = np.isin(COMBOS, known).any(axis=1)
    assert np.all(r.w[has_known] == 0) and np.count_nonzero(r.w) == 1081  # C(47, 2)


def test_bayes_update_toy_example():
    """Two live hypotheses with prior 1:1 and likelihood 3:1 -> posterior 3:1 (before the floor)."""
    r = Range(floor=0.0)
    w = np.zeros(N_COMBOS)
    a, b = combo_index(*parse_cards("AsAh")), combo_index(*parse_cards("2c3d"))
    w[[a, b]] = 0.5
    r.w = w
    lik = np.zeros(N_COMBOS)
    lik[a], lik[b] = 0.3, 0.1
    r.update(lik)
    assert r.w[a] == pytest.approx(0.75) and r.w[b] == pytest.approx(0.25)


def test_floor_keeps_every_live_combo_alive():
    r = Range.uniform(parse_cards("AsKd"))
    lik = np.zeros(N_COMBOS)
    lik[combo_index(*parse_cards("QcQd"))] = 1.0
    r.update(lik)
    live = ~r.blocked
    assert np.all(r.w[live] > 0) and np.all(r.w[r.blocked] == 0)
    assert r.w.sum() == pytest.approx(1.0)
    assert r.w[live].min() == pytest.approx(0.02 / live.sum())


def test_expand_to_3_count_and_mass():
    known = parse_cards("AsKd2c7dTh")
    combos3, w3 = Range.uniform(known).expand_to_3(dead=known)
    assert len(combos3) == 16_215  # C(47, 3)
    assert w3.sum() == pytest.approx(1.0)
    assert np.allclose(w3, 1 / 16_215)  # uniform 2-card range -> uniform 3-card range


def test_percentile_orders_and_ties():
    r = Range(floor=0.0)
    strength = np.arange(N_COMBOS) // 2  # pairs of tied combos
    p = r.percentile(strength.astype(float))
    assert np.all(np.diff(p[::2]) > 0) and np.allclose(p[::2], p[1::2])
    assert p.min() > 0 and p.max() < 1

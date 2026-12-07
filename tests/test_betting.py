"""Postflop sizing helpers (strategy/betting.py)."""

from __future__ import annotations

from apbot.strategy.betting import bump_one_size


def test_won_card_bump_stays_inside_the_pot_fraction_menu():
    # menu (0.33, 0.66, 1.0) x pot + all-in: indices 0, 1, 2 and 3 = all-in
    assert bump_one_size(0, 3) == 1
    assert bump_one_size(1, 3) == 2
    assert bump_one_size(2, 3) == 2  # 1x pot is never turned into a shove
    assert bump_one_size(3, 3) == 3  # all-in stays all-in when it is already EV-best

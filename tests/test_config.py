import pytest

from apbot.core.config import GameConfig


def test_defaults_match_rules_md():
    c = GameConfig()
    assert (c.starting_stack, c.small_blind, c.big_blind) == (400, 1, 2)
    assert (c.n_rounds, c.game_clock_s) == (1000, 30.0)


def test_rejects_bad_blinds():
    with pytest.raises(ValueError):
        GameConfig(small_blind=3, big_blind=2)

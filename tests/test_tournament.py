"""Harness checks with the implemented baseline bots. Skips (TODO) until the engine rules are written."""

import numpy as np

from apbot.core.config import GameConfig
from apbot.engine.match import play_match
from apbot.registry import make
from apbot.tournament import duplicate_match, summarize, win_matrix

CFG = GameConfig()


def test_fold_bot_loses_small_blind_as_sb():
    df = play_match(make("fold"), make("check_call"), CFG, n_hands=50)
    assert (df[df.a_seat == 0].a_delta == -1).all()
    assert df.attrs["a_violations"] == 0 and df.attrs["b_violations"] == 0


def test_duplicate_match_is_balanced():
    games = duplicate_match("random", "check_call", CFG, n_hands=40)
    assert len(games) == 80
    s = summarize(games)
    assert s.loc[0, "a_violations"] == 0
    assert np.isfinite(s.loc[0, "bb100"])
    m = win_matrix(s)
    assert m.loc["random", "check_call"] != "-"


def test_bid_everything_always_wins_card():
    df = play_match(make("bid_everything"), make("check_call"), CFG, n_hands=60)
    auc = df[df.a_bid.notna()]
    assert len(auc) and (auc.a_n_hole == 3).all()

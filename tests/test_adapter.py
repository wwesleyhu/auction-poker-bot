"""engine/mit_adapter.py against the real skeleton classes (skips if external/ is missing)."""

from _official import load_skeleton

from apbot.core.cards import parse_cards
from apbot.core.config import GameConfig
from apbot.core.types import Bid, Call, Check, Fold, Raise
from apbot.engine.mit_adapter import opp_hole_count, to_skeleton_action, to_view


def test_preflop_view():
    actions, states = load_skeleton()
    rs = states.RoundState(0, 0, False, [None, None], [1, 2], [399, 398], [["As", "Kd"], []], [], None)
    v = to_view(rs, 0, GameConfig())
    assert v.hole == parse_cards("AsKd") and v.board == () and v.pot == 3
    assert v.legal == {Fold, Call, Raise} and v.raise_bounds == (4, 400)


def test_hidden_opponent_bid_during_auction():
    actions, states = load_skeleton()
    rs = states.RoundState(2, 3, True, [-1, None], [0, 0], [398, 398], [["As", "Kd"], []],
                           ["2c", "7d", "9h"], None)
    v = to_view(rs, 0, GameConfig())
    assert v.auction and v.bids == (None, None) and v.bid_bounds == (0, 398) and len(v.board) == 3


def test_opp_hole_count():
    assert opp_hole_count((5, 9), 0) == 3 and opp_hole_count((5, 9), 1) == 2
    assert opp_hole_count((4, 4), 0) == 3 and opp_hole_count((None, None), 0) == 2


def test_actions_roundtrip():
    actions, _ = load_skeleton()
    assert to_skeleton_action(Raise(10), actions) == actions.RaiseAction(10)
    assert to_skeleton_action(Bid(3), actions) == actions.BidAction(3)
    assert type(to_skeleton_action(Check(), actions)).__name__ == "CheckAction"

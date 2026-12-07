"""The made_hand baseline (opponents/baselines.py)."""

from __future__ import annotations

from apbot.core.cards import parse_cards
from apbot.core.types import Bid, Call, Check, Fold, Raise
from apbot.opponents.baselines import MadeHandBot, _board_category


def _view(hole, board, cost=0, auction=False, pot=20):
    from apbot.core.types import RoundView

    legal = frozenset({Bid}) if auction else frozenset({Fold, Call, Raise} if cost else {Check, Raise})
    stacks = (400 - pot // 2 - cost, 400 - pot // 2)
    return RoundView(
        seat=0,
        street=len(board),
        auction=auction,
        hole=parse_cards(hole),
        board=parse_cards(board),
        pips=(0, cost),
        stacks=stacks,
        bids=(None, None),
        opp_n_hole=2,
        legal=legal,
        raise_bounds=None if auction else (cost * 2 or 2, stacks[0]),
        bid_bounds=(0, stacks[0]) if auction else None,
    )


def test_board_category_counts_ranks_only():
    assert _board_category(parse_cards("2c 2d 9h")) == 1
    assert _board_category(parse_cards("2c 2d 2h")) == 3
    assert _board_category(parse_cards("2c 7d 9h")) == 0


def test_board_pair_alone_is_nothing_and_folds():
    bot = MadeHandBot()
    assert bot._strength(_view("Ac Kd", "7s 7h 2c")) == (0, False)
    assert bot.act(None, _view("Ac Kd", "7s 7h 2c", cost=20)) == Fold()


def test_calls_a_pot_bet_with_any_pair_but_an_overbet_only_with_top_pair():
    bot = MadeHandBot()
    assert bot.act(None, _view("2c Kd", "2s 9h Jc", cost=20)) == Call()  # bottom pair vs pot bet
    assert bot.act(None, _view("2c Kd", "2s 9h Jc", cost=300)) == Fold()  # ... vs 15x pot
    assert bot.act(None, _view("Jd 3d", "2s 9h Jc", cost=300)) == Call()  # top pair vs 15x pot


def test_bid_falls_as_the_hand_gets_stronger():
    bot = MadeHandBot()
    nothing = bot.act(None, _view("Ac Kd", "7s 8h 2c", auction=True)).amount
    pair = bot.act(None, _view("7c Kd", "7s 8h 2c", auction=True)).amount
    two_pair = bot.act(None, _view("7c 8d", "7s 8h 2c", auction=True)).amount
    assert nothing > pair > two_pair

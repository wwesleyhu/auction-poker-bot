"""Spec for engine/holdem_auction.py (implemented; showdown cases wait on your evaluator).
Hand-built decks; every number traced to RULES.md."""

from apbot.core.cards import parse_cards
from apbot.core.config import GameConfig
from apbot.engine.holdem_auction import (
    Bid,
    Call,
    Check,
    Fold,
    Raise,
    State,
    Terminal,
    apply,
    initial_state,
    legal_actions,
    legalize,
    raise_bounds,
    view,
)

CFG = GameConfig()


def make_deck(text: str) -> tuple[int, ...]:
    """Given cards first (in deck order), then every other card in a fixed order."""
    head = parse_cards(text)
    rest = [c for c in range(52) if c not in head]
    return tuple(head) + tuple(rest)


# seat0 AsAh, seat1 KsKh, board 2c 7d 9h Js 3c; deck[50], deck[51] are the last two of `rest`
DECK = make_deck("AsAh KsKh 2c7d9hJs3c")


def run(state, *actions):
    for a in actions:
        assert isinstance(state, State), f"hand ended before {a}"
        state = apply(state, a, CFG)
    return state


def test_blinds_and_first_to_act():
    s = initial_state(DECK, CFG)
    assert s.pips == (1, 2) and s.stacks == (399, 398) and s.active == 0
    assert legal_actions(s, CFG) == {Fold, Call, Raise}
    # continue_cost 1; min contribution 1 + max(1, BB=2) = 3 -> raise to 1 + 3 = 4; max = 1 + 399
    assert raise_bounds(s, CFG) == (4, 400)


def test_sb_fold_loses_small_blind():
    t = run(initial_state(DECK, CFG), Fold())
    assert isinstance(t, Terminal) and t.deltas == (-1, 1) and not t.showdown


def test_limp_then_check_goes_to_auction():
    s = run(initial_state(DECK, CFG), Call(), Check())
    assert s.street == 3 and s.auction and s.active == 1  # big blind bids first
    assert s.pips == (0, 0) and s.stacks == (398, 398)
    assert legal_actions(s, CFG) == {Bid}


def test_auction_second_price_into_pot():
    s = run(initial_state(DECK, CFG), Call(), Check(), Bid(30), Bid(12))  # seat1 bids 30, seat0 bids 12
    assert not s.auction and s.street == 3
    assert s.bids == (12, 30)
    assert s.stacks == (398, 398 - 12)  # winner (seat 1) pays the LOSER's bid
    assert len(s.hands[1]) == 3 and s.hands[1][2] == DECK[51] and len(s.hands[0]) == 2
    assert s.active == 1  # big blind acts first postflop


def test_auction_tie_both_pay_both_get_cards():
    s = run(initial_state(DECK, CFG), Call(), Check(), Bid(7), Bid(7))
    assert s.stacks == (391, 391)
    assert s.hands[0][2] == DECK[51] and s.hands[1][2] == DECK[50]


def test_showdown_aces_win_whole_pot():
    s = run(initial_state(DECK, CFG), Call(), Check(), Bid(0), Bid(0))
    t = run(s, Check(), Check(), Check(), Check(), Check(), Check())  # flop, turn, river checked down
    assert isinstance(t, Terminal) and t.showdown
    # AA vs KK on 2c7d9hJs3c (+ 3rd cards from the deck bottom, which must not beat AA here)
    assert t.deltas[0] > 0 and sum(t.deltas) == 0


def test_view_hides_opponent_hole_cards():
    s = initial_state(DECK, CFG)
    v = view(s, 1, CFG)
    assert v.hole == parse_cards("KsKh")
    assert not set(parse_cards("AsAh")) & (set(v.hole) | set(v.board))
    assert v.pot == 3 and v.continue_cost == -1


def test_legalize_fallbacks():
    s = initial_state(DECK, CFG)
    assert legalize(s, Raise(10**6), CFG) == (Fold(), True)  # no Check preflop facing the blind
    a = run(s, Call(), Check())
    assert legalize(a, Check(), CFG) == (Bid(0), True)
    assert legalize(a, Bid(500), CFG) == (Bid(0), True)  # bid > stack
    assert legalize(a, Bid(5), CFG) == (Bid(5), False)


def test_all_in_tie_leaves_no_betting():
    s = run(initial_state(DECK, CFG), Call(), Check(), Bid(398), Bid(398))
    assert s.stacks == (0, 0) and legal_actions(s, CFG) == {Check}

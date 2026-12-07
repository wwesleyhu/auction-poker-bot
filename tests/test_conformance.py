"""The port must match the official 2024 engine exactly. Random legal action sequences are applied
to both; every intermediate state and the final payoff must agree. Needs eval7 + external/."""

import numpy as np
from _official import load_engine

from apbot.core.cards import card_str
from apbot.core.config import GameConfig
from apbot.engine import holdem_auction as R

CFG = GameConfig()


class FakeDeck:
    """Stands in for eval7.Deck after the 4 hole cards are dealt: peek(n) = next n cards."""

    def __init__(self, cards):
        self.cards = cards

    def peek(self, n):
        return self.cards[:n]


def official_initial(E, deck):
    import eval7

    cards = [eval7.Card(card_str(c)) for c in deck]
    hands = [cards[0:2], cards[2:4]]
    return E.RoundState(0, 0, False, [None, None], [1, 2], [399, 398], hands, FakeDeck(cards[4:]), None)


def same(ours, theirs, deck):
    idx = {card_str(c): c for c in deck}
    assert ours.street == theirs.street and ours.auction == theirs.auction and ours.button == theirs.button
    assert list(ours.pips) == list(theirs.pips) and list(ours.stacks) == list(theirs.stacks)
    assert [list(h) for h in ours.hands] == [[idx[str(c)] for c in h] for h in theirs.hands]


def random_action(E, rng, theirs):
    legal = sorted(t.__name__ for t in theirs.legal_actions())
    name = legal[int(rng.integers(len(legal)))]
    if name == "RaiseAction":
        lo, hi = theirs.raise_bounds()
        amt = int(rng.choice([lo, hi, int(rng.integers(lo, hi + 1))]))
        return R.Raise(amt), E.RaiseAction(amt)
    if name == "BidAction":
        lo, hi = theirs.bid_bounds()
        amt = int(rng.choice([lo, hi, int(rng.integers(lo, hi + 1)), 5]))
        amt = min(amt, hi)
        return R.Bid(amt), E.BidAction(amt)
    ours = {"FoldAction": R.Fold, "CallAction": R.Call, "CheckAction": R.Check}[name]()
    return ours, getattr(E, name)()


N_HANDS = 300


def test_random_hands_match_official():
    E = load_engine()
    for seed in range(N_HANDS):
        try:
            play_both(E, seed)
        except AssertionError as e:
            raise AssertionError(f"hand seed {seed}: {e}") from e


def play_both(E, seed):
    rng = np.random.default_rng(seed)
    deck = tuple(int(c) for c in rng.permutation(52))
    ours, theirs = R.initial_state(deck, CFG), official_initial(E, deck)
    while isinstance(theirs, E.RoundState):
        assert isinstance(ours, R.State)
        same(ours, theirs, deck)
        assert {t.__name__ for t in R.legal_actions(ours, CFG)} == \
            {t.__name__.removesuffix("Action") for t in theirs.legal_actions()}
        a_ours, a_theirs = random_action(E, rng, theirs)
        ours, theirs = R.apply(ours, a_ours, CFG), theirs.proceed(a_theirs)
    assert isinstance(ours, R.Terminal)
    assert list(ours.deltas) == list(theirs.deltas)

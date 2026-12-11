"""Public-information features for the adaptive opponents (docs/adaptive-opponents-tdd.md §3, §4).

Only what both players can see goes in: the pot, the board, stacks, revealed bids and past actions.
No hole cards (the bot's own cards are used only for its own hand strength, elsewhere). This module
must not import ``apbot.strategy`` (tests/test_architecture.py): the adversaries are built
independently of the bot they test, so they don't share its blind spots.

Bid features (TDD §4) [the board-texture choices are Heuristic]
    phi = (1, log(1 + P), paired, monotone, two-tone, connected, high card, auction-won share)

* ``paired``: two flop cards share a rank.
* ``monotone`` / ``two_tone``: the flop has 1 / 2 distinct suits.
* ``connected``: the flop's distinct ranks fit in five consecutive ranks (ace high or low), so a
  straight is possible with the right hole cards. A binary definition: it is exact and checkable,
  where "connectivity scores" are not.
* ``high_card``: the flop's top rank / 12 (deuce 0 .. ace 1).
* ``won_share``: the share of the opponent's last 50 auctions that it won (ties count 1/2, since
  both players get a card); 1/2 before any auction.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import numpy as np

from apbot.core.cards import rank_of, suit_of

BID_FEATURES = ("const", "log1p_pot", "paired", "monotone", "two_tone", "connected", "high_card", "won_share")
N_BID_FEATURES = len(BID_FEATURES)


def straight_possible(ranks: Sequence[int]) -> bool:
    """True if the distinct ranks fit in a window of five consecutive ranks; the ace (12) also
    plays low (as -1), as in a wheel A-2-3-4-5."""
    distinct = set(ranks)
    variants = [distinct]
    if 12 in distinct:
        variants.append((distinct - {12}) | {-1})
    return any(max(v) - min(v) <= 4 for v in variants)


def board_texture(flop: Sequence[int]) -> tuple[float, float, float, float, float]:
    """(paired, monotone, two_tone, connected, high_card) of a flop (any board works the same way)."""
    ranks = [rank_of(int(c)) for c in flop]
    n_suits = len({suit_of(int(c)) for c in flop})
    return (
        float(len(set(ranks)) < len(ranks)),
        float(n_suits == 1),
        float(n_suits == 2),
        float(straight_possible(ranks)),
        max(ranks) / 12.0,
    )


def bid_features(pot: int, flop: Sequence[int], won_share: float) -> np.ndarray:
    """phi for the auction of one hand: the pot entering the auction and the flop are public."""
    return np.array([1.0, np.log1p(pot), *board_texture(flop), won_share], float)


class AuctionHistory:
    """Who won the opponent's recent auctions (both bids are public after every auction)."""

    def __init__(self, window: int = 50) -> None:
        self.outcomes: deque[float] = deque(maxlen=window)

    def record(self, opp_bid: int, my_bid: int) -> None:
        self.outcomes.append(1.0 if opp_bid > my_bid else 0.5 if opp_bid == my_bid else 0.0)

    @property
    def opp_won_share(self) -> float:
        return float(np.mean(self.outcomes)) if self.outcomes else 0.5

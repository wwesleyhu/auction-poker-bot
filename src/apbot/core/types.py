"""Actions and the information a bot receives.

Information rule: a bot gets a ``RoundView`` built from public info plus its own hole cards. The
opponent's hole cards appear only in ``HandResult.opp_hole``, and only if the hand reached showdown
(the official engine reveals them only then). tests/test_architecture.py keeps strategy code from
importing the engine, so it cannot reach the full state by accident.

Seat convention (same as the official engine): within a hand, index 0 is the small blind/button and
acts first preflop; index 1 is the big blind and acts first after the flop, including the auction.
The two bots swap indices every hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Street(IntEnum):
    PREFLOP = 0
    FLOP = 3  # the auction happens here, before flop betting
    TURN = 4
    RIVER = 5


@dataclass(frozen=True)
class Fold:
    pass


@dataclass(frozen=True)
class Call:
    pass


@dataclass(frozen=True)
class Check:
    pass


@dataclass(frozen=True)
class Raise:
    amount: int  # raise *to* this many chips in pips this street (official convention)


@dataclass(frozen=True)
class Bid:
    amount: int  # sealed bid for the 3rd hole card, 0 <= amount <= own stack


Action = Fold | Call | Check | Raise | Bid
ActionType = type[Fold] | type[Call] | type[Check] | type[Raise] | type[Bid]


@dataclass(frozen=True)
class RoundView:
    """Everything seat ``seat`` knows when asked to act."""

    seat: int  # 0 = small blind this hand, 1 = big blind
    street: int  # Street value
    auction: bool  # True -> the only legal action is Bid
    hole: tuple[int, ...]  # 2 cards, or 3 after winning / tying the auction
    board: tuple[int, ...]  # len == street
    pips: tuple[int, int]  # chips each seat has put in on this street
    stacks: tuple[int, int]  # chips each seat has behind
    bids: tuple[int | None, int | None]  # both None until the auction resolves, then both public
    opp_n_hole: int  # 2 or 3: who got the extra card is public after the auction
    legal: frozenset[ActionType]
    raise_bounds: tuple[int, int] | None  # (min, max) raise-to, if Raise is legal
    bid_bounds: tuple[int, int] | None  # (0, stack) during the auction
    starting_stack: int = 400

    @property
    def opp(self) -> int:
        return 1 - self.seat

    @property
    def pot(self) -> int:
        """All chips committed by both players, including this street's pips and auction payments."""
        return 2 * self.starting_stack - self.stacks[0] - self.stacks[1]

    @property
    def continue_cost(self) -> int:
        return self.pips[self.opp] - self.pips[self.seat]


@dataclass(frozen=True)
class MatchInfo:
    """Skeleton ``GameState``: match-level info."""

    round_num: int  # 1-based
    bankroll: int  # my cumulative chips won this match before this hand
    time_left: float  # seconds on my game clock


@dataclass(frozen=True)
class HandResult:
    """Skeleton ``TerminalState`` from one seat's point of view."""

    seat: int
    deltas: tuple[int, int]  # chip change per seat; zero-sum
    bids: tuple[int | None, int | None]
    street: int  # street the hand ended on
    my_hole: tuple[int, ...]
    opp_hole: tuple[int, ...]  # () unless the hand went to showdown
    board: tuple[int, ...]  # cards dealt by the end of the hand

    @property
    def my_delta(self) -> int:
        return self.deltas[self.seat]

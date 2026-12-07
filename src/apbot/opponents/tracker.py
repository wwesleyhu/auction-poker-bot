"""Reconstruct the opponent's actions from successive ``RoundView`` snapshots.

Neither engine hands the bot an action list (the official skeleton passes states), so opponent
actions are inferred from what changed between our decisions, using the engine's turn order
(RULES.md; engine.py ``RoundState.proceed``):

* Preflop the small blind (seat 0) acts first; afterwards the big blind (seat 1) acts first,
  including the auction. A street closes on a call, or on a check by the second player to act
  (preflop: the big blind's check after a limp). The small blind's preflop limp does NOT close it.
* Between two of our decisions on the same street the opponent acted exactly once, and it must have
  been a bet/raise (anything else would have closed the street).
* If the street advanced, our last action either closed it, or the opponent closed it with a call
  (after our bet) or a check (after our non-closing check). Then, if the opponent acts first on the
  new street, a positive cost to call means they bet; zero means they checked.
* At the end of the hand, no showdown and we didn't fold means they folded to our last bet.

The engine asks a player to act even when Check is the only legal action, so at most one betting
street passes between two of our decisions. tests/test_tracker.py replays matches and checks the
reconstruction against the true action log.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from apbot.core.types import Action, Bid, Call, Check, Fold, HandResult, Raise, RoundView

Kind = Literal["check", "bet", "call", "raise", "fold"]


@dataclass(frozen=True)
class ActionEvent:
    street: int
    kind: Kind
    facing: int  # chips the actor had to call when acting (0 = not facing a bet)
    pot_before: int  # chips committed by both players before this action
    to: int = 0  # actor's pip after a bet/raise
    all_in: bool = False

    @property
    def aggressive(self) -> bool:
        return self.kind in ("bet", "raise")


def event_for(view: RoundView, action: Action) -> ActionEvent | None:
    """Our own action as an event (None for bids)."""
    cost = view.continue_cost
    me = view.seat
    if isinstance(action, Fold):
        return ActionEvent(view.street, "fold", cost, view.pot)
    if isinstance(action, Call):
        return ActionEvent(view.street, "call", cost, view.pot, all_in=cost >= view.stacks[me])
    if isinstance(action, Check):
        return ActionEvent(view.street, "check", 0, view.pot)
    if isinstance(action, Raise):
        added = action.amount - view.pips[me]
        return ActionEvent(view.street, "bet" if cost == 0 else "raise", cost, view.pot, action.amount,
                           all_in=added >= view.stacks[me])
    return None


@dataclass
class _Mine:
    street: int
    auction: bool
    action: Action
    pips_after: tuple[int, int]
    stacks_after: tuple[int, int]
    closes_street: bool


class HandTracker:
    def __init__(self) -> None:
        self.seat = 0
        self._chips = 800  # both starting stacks
        self._mine: _Mine | None = None

    def new_hand(self, view: RoundView) -> None:
        self.seat = view.seat
        self._chips = 2 * view.starting_stack
        self._mine = None

    # ------------------------------------------------------------------ inference
    def observe(self, view: RoundView) -> list[ActionEvent]:
        """Opponent actions since our last decision (call before deciding)."""
        me, opp = self.seat, 1 - self.seat
        m = self._mine
        if m is None:  # first decision of the hand: always preflop
            if me == 1:  # the small blind acted (it didn't fold, or the hand would be over)
                pot_before = view.pot - (view.pips[opp] - 1)
                kind: Kind = "call" if view.pips[opp] == view.pips[me] else "raise"
                return [ActionEvent(0, kind, 1, pot_before, view.pips[opp], view.stacks[opp] == 0)]
            return []
        if m.auction:  # our last action was a bid: the auction just resolved
            return self._opening_action(view) if view.street == m.street and not view.auction else []
        same_street = view.street == m.street and not view.auction
        if same_street:  # opponent bet/raised over our last action
            facing = m.pips_after[me] - m.pips_after[opp]
            pot_before = self._chips - m.stacks_after[0] - m.stacks_after[1]
            kind = "bet" if facing == 0 else "raise"
            return [ActionEvent(view.street, kind, facing, pot_before, view.pips[opp], view.stacks[opp] == 0)]
        events = self._closing(m)
        if not view.auction:
            events += self._opening_action(view)
        return events

    def finish(self, result: HandResult, starting_stack: int) -> list[ActionEvent]:
        """Opponent actions after our last decision, from the hand result."""
        me, opp = self.seat, 1 - self.seat
        m = self._mine
        folded_by_us = m is not None and isinstance(m.action, Fold)
        if m is None:  # we never acted: we are the big blind and the small blind folded
            return [ActionEvent(0, "fold", 1, 3)]
        if m.auction or folded_by_us:
            return []
        showdown = bool(result.opp_hole)
        if not showdown:  # they folded to our bet/raise
            facing = m.pips_after[me] - m.pips_after[opp]
            pot = 2 * starting_stack - m.stacks_after[0] - m.stacks_after[1]
            return [ActionEvent(m.street, "fold", facing, pot)]
        return self._closing(m)

    def _closing(self, m: _Mine) -> list[ActionEvent]:
        """How the street of our last action closed, if not by us."""
        if m.closes_street:
            return []
        me, opp = self.seat, 1 - self.seat
        pot = self._chips - m.stacks_after[0] - m.stacks_after[1]
        if isinstance(m.action, Raise):
            return [ActionEvent(m.street, "call", m.pips_after[me] - m.pips_after[opp], pot,
                                all_in=m.stacks_after[opp] <= m.pips_after[me] - m.pips_after[opp])]
        if 0 in m.stacks_after:  # someone is all in: the check was forced, not a choice
            return []
        return [ActionEvent(m.street, "check", 0, pot)]  # our non-closing check / SB limp

    def _opening_action(self, view: RoundView) -> list[ActionEvent]:
        """Postflop the big blind acts first: if that is the opponent, report its first action."""
        if view.street == 0 or self.seat == 1:
            return []
        opp = 1 - self.seat
        if view.continue_cost > 0:
            return [ActionEvent(view.street, "bet", 0, view.pot - view.pips[opp], view.pips[opp],
                                view.stacks[opp] == 0)]
        if 0 in view.stacks:
            return []
        return [ActionEvent(view.street, "check", 0, view.pot)]

    # ------------------------------------------------------------------ our own actions
    def record(self, view: RoundView, action: Action) -> None:
        """Call with the action actually sent (after legality checks)."""
        me = view.seat
        pips, stacks = list(view.pips), list(view.stacks)
        closes = False
        if isinstance(action, Call):
            add = view.continue_cost
            pips[me] += add
            stacks[me] -= add
            limp = view.street == 0 and me == 0 and view.pips == (1, 2)
            closes = not limp
        elif isinstance(action, Raise):
            stacks[me] -= action.amount - pips[me]
            pips[me] = action.amount
        elif isinstance(action, Check):
            closes = view.street == 0 or me == 0
        elif isinstance(action, Bid):
            pass
        self._mine = _Mine(view.street, view.auction, action, (pips[0], pips[1]), (stacks[0], stacks[1]),
                           closes)

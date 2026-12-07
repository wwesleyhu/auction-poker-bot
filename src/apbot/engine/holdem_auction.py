"""In-process port of the MIT Pokerbots 2024 Auction Hold'em rules (engine-2024 ``RoundState``).

Why port instead of importing the official engine: the official engine talks to bots over sockets
(slow for 100k-hand experiments), needs eval7, and has no license file, so it can't be copied into
this repo. The port has to match it exactly. tests/test_conformance.py replays random legal action
sequences through both and compares every state (it runs once eval7 and external/engine-2024 exist).

Each function names the official method it ports; RULES.md has the line references.
Showdown scores hands with your ``eval.hand_eval.evaluate``.

Deck convention (matches the official engine, so the conformance test can share decks):
    deck = 52 shuffled ints
    hands  = deck[0:2] for seat 0 (small blind), deck[2:4] for seat 1 (big blind)
    board  = deck[4:9]  (street s shows deck[4:4+s])
    auction: the single winner gets deck[51]; on a tie seat 0 gets deck[51] and seat 1 gets deck[50]
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from apbot.core.config import GameConfig
from apbot.core.types import Action, ActionType, Bid, Call, Check, Fold, Raise, RoundView
from apbot.eval.hand_eval import evaluate


@dataclass(frozen=True)
class State:
    """Mirror of the official ``RoundState`` (minus ``previous_state``). Immutable: ``apply`` returns new."""

    button: int  # counts actions on this street; active seat = button % 2
    street: int  # 0, 3, 4, 5
    auction: bool
    bids: tuple[int | None, int | None]
    pips: tuple[int, int]
    stacks: tuple[int, int]
    hands: tuple[tuple[int, ...], tuple[int, ...]]
    deck: tuple[int, ...]

    @property
    def active(self) -> int:
        return self.button % 2

    @property
    def board(self) -> tuple[int, ...]:
        return self.deck[4 : 4 + self.street]


@dataclass(frozen=True)
class Terminal:
    deltas: tuple[int, int]  # zero-sum chip result per seat
    bids: tuple[int | None, int | None]
    state: State  # the last non-terminal state (holds both hands for logging)
    showdown: bool  # False if someone folded: then hole cards stay private


# ---------------------------------------------------------------------- plumbing (implemented)


def initial_state(deck: tuple[int, ...], cfg: GameConfig) -> State:
    """Blinds posted, small blind (seat 0) to act. Same as the official ``run_round`` setup."""
    if len(deck) != 52 or len(set(deck)) != 52:
        raise ValueError("deck must be a permutation of 0..51")
    sb, bb = cfg.small_blind, cfg.big_blind
    return State(
        button=0,
        street=0,
        auction=False,
        bids=(None, None),
        pips=(sb, bb),
        stacks=(cfg.starting_stack - sb, cfg.starting_stack - bb),
        hands=(deck[0:2], deck[2:4]),
        deck=deck,
    )


def view(state: State, seat: int, cfg: GameConfig) -> RoundView:
    """``seat``'s information set. Never includes the opponent's hole cards."""
    legal = legal_actions(state, cfg)
    resolved = not state.auction and None not in state.bids
    return RoundView(
        seat=seat,
        street=state.street,
        auction=state.auction,
        hole=state.hands[seat],
        board=state.board,
        pips=state.pips,
        stacks=state.stacks,
        bids=state.bids if resolved else (None, None),
        opp_n_hole=len(state.hands[1 - seat]),
        legal=legal,
        raise_bounds=raise_bounds(state, cfg) if Raise in legal else None,
        bid_bounds=bid_bounds(state) if Bid in legal else None,
        starting_stack=cfg.starting_stack,
    )


def legalize(state: State, action: object, cfg: GameConfig) -> tuple[Action, bool]:
    """Official fallback for an illegal or malformed action: Bid(0) in the auction, else Check if
    legal, else Fold. Returns (action actually applied, was_illegal)."""
    legal = legal_actions(state, cfg)
    if type(action) in legal:
        if isinstance(action, Raise):
            lo, hi = raise_bounds(state, cfg)
            if isinstance(action.amount, int) and lo <= action.amount <= hi:
                return action, False
        elif isinstance(action, Bid):
            lo, hi = bid_bounds(state)
            if isinstance(action.amount, int) and lo <= action.amount <= hi:
                return action, False
        else:
            return action, False  # type: ignore[return-value]
    if Bid in legal:
        return Bid(0), True
    return (Check() if Check in legal else Fold()), True


# ---------------------------------------------------------------------- rules (port of engine.py RoundState)


def _continue_cost(state: State) -> int:
    a = state.active
    return state.pips[1 - a] - state.pips[a]


def legal_actions(state: State, cfg: GameConfig) -> frozenset[ActionType]:
    """{Bid} in the auction; otherwise Check/Raise when there's nothing to call (Raise only if both
    players have chips), else Fold/Call (+Raise unless calling puts us all in or the opponent is all in).
    Official ``RoundState.legal_actions``."""
    if state.auction:
        return frozenset({Bid})
    a = state.active
    cost = _continue_cost(state)
    if cost == 0:
        bets_forbidden = state.stacks[0] == 0 or state.stacks[1] == 0
        return frozenset({Check}) if bets_forbidden else frozenset({Check, Raise})
    raises_forbidden = cost >= state.stacks[a] or state.stacks[1 - a] == 0
    return frozenset({Fold, Call}) if raises_forbidden else frozenset({Fold, Call, Raise})


def raise_bounds(state: State, cfg: GameConfig) -> tuple[int, int]:
    """(min, max) raise-to amount. Official ``RoundState.raise_bounds``."""
    a = state.active
    cost = _continue_cost(state)
    max_contribution = min(state.stacks[a], state.stacks[1 - a] + cost)
    min_contribution = min(max_contribution, cost + max(cost, cfg.big_blind))
    return state.pips[a] + min_contribution, state.pips[a] + max_contribution


def bid_bounds(state: State) -> tuple[int, int]:
    """(0, active player's stack). Official ``RoundState.bid_bounds``."""
    return 0, state.stacks[state.active]


def _proceed_street(state: State, cfg: GameConfig) -> State | Terminal:
    """Reset pips; preflop -> flop with the auction first; river -> showdown. The big blind (seat 1)
    acts first after preflop, hence button=1."""
    if state.street == 5:
        return showdown(state, cfg)
    if state.street == 0:
        return replace(state, button=1, street=3, auction=True, pips=(0, 0))
    return replace(state, button=1, street=state.street + 1, auction=False, pips=(0, 0))


def apply(state: State, action: Action, cfg: GameConfig) -> State | Terminal:
    """One (already legal) action by ``state.active``. Official ``RoundState.proceed``."""
    a = state.active
    start = cfg.starting_stack

    if isinstance(action, Fold):
        delta = state.stacks[0] - start if a == 0 else start - state.stacks[1]
        return Terminal((delta, -delta), state.bids, state, showdown=False)

    if isinstance(action, Call):
        if state.button == 0:  # small blind limps; big blind gets the option
            bb = cfg.big_blind
            return replace(state, button=1, pips=(bb, bb), stacks=(start - bb, start - bb))
        pips, stacks = list(state.pips), list(state.stacks)
        contribution = pips[1 - a] - pips[a]
        stacks[a] -= contribution
        pips[a] += contribution
        called = replace(state, button=state.button + 1, pips=tuple(pips), stacks=tuple(stacks))
        return _proceed_street(called, cfg)

    if isinstance(action, Check):
        if (state.street == 0 and state.button > 0) or state.button > 1:  # both players acted
            return _proceed_street(state, cfg)
        return replace(state, button=state.button + 1)

    if isinstance(action, Bid):
        bids = list(state.bids)
        bids[a] = action.amount
        if None in bids:
            return replace(state, button=state.button + 1, bids=tuple(bids))
        hands = [list(state.hands[0]), list(state.hands[1])]
        stacks = list(state.stacks)
        if bids[0] == bids[1]:  # tie: both get a card, both pay their own bid
            hands[0].append(state.deck[51])
            hands[1].append(state.deck[50])
            stacks[0] -= bids[0]
            stacks[1] -= bids[1]
        else:  # higher bid wins the card and pays the loser's bid
            winner = 0 if bids[0] > bids[1] else 1
            hands[winner].append(state.deck[51])
            stacks[winner] -= bids[1 - winner]
        return replace(
            state, button=1, auction=False, bids=tuple(bids), stacks=tuple(stacks),
            hands=(tuple(hands[0]), tuple(hands[1])),
        )

    if isinstance(action, Raise):
        pips, stacks = list(state.pips), list(state.stacks)
        contribution = action.amount - pips[a]
        stacks[a] -= contribution
        pips[a] += contribution
        return replace(state, button=state.button + 1, pips=tuple(pips), stacks=tuple(stacks))

    raise TypeError(f"not an action: {action!r}")


def showdown(state: State, cfg: GameConfig) -> Terminal:
    """Best 5 of (hole + 5 board) with ``eval.hand_eval.evaluate``; split pots use the official
    integer formula (stacks[0] - stacks[1]) // 2. Official ``RoundState.showdown``."""
    board = list(state.deck[4:9])
    score0 = evaluate(list(state.hands[0]) + board)
    score1 = evaluate(list(state.hands[1]) + board)
    start = cfg.starting_stack
    if score0 > score1:
        delta = start - state.stacks[1]
    elif score0 < score1:
        delta = state.stacks[0] - start
    else:
        delta = (state.stacks[0] - state.stacks[1]) // 2
    return Terminal((delta, -delta), state.bids, state, showdown=True)


__all__ = [
    "Action", "Bid", "Call", "Check", "Fold", "Raise", "State", "Terminal",
    "apply", "bid_bounds", "initial_state", "legal_actions", "legalize", "raise_bounds", "showdown", "view",
]

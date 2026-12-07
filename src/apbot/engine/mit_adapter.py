"""Adapter: official MIT 2024 skeleton  <->  ``apbot.core.interfaces.Bot``. Implemented (plumbing).

The skeleton gives namedtuples with string cards ("As"); a ``Bot`` takes ``RoundView`` with int cards.
``SkeletonPlayer`` wraps any ``Bot`` and exposes the three skeleton callbacks. bots/mit_player.py
is the entry point the official engine runs, and scripts/build_mit_bot.sh assembles it.

Skeleton details this relies on (external/engine-2024/python_skeleton/skeleton/runner.py):
* the skeleton sets the opponent's bid to -1 until the engine's 'N' clause reveals the real bids;
* the opponent's hand is [] unless the engine sends an 'O' clause (showdown);
* ``round_state.deck`` holds the board as strings, ``deck[:street]``.
"""

from __future__ import annotations

from typing import Any

from apbot.core.cards import parse_card
from apbot.core.config import GameConfig
from apbot.core.interfaces import Bot
from apbot.core.types import Action, Bid, Call, Check, Fold, HandResult, MatchInfo, Raise, RoundView

_BY_NAME = {
    "FoldAction": Fold, "CallAction": Call, "CheckAction": Check, "RaiseAction": Raise, "BidAction": Bid,
}


def _cards(xs: Any) -> tuple[int, ...]:
    return tuple(parse_card(str(c)) for c in xs or ())


def _bids(bids: Any) -> tuple[int | None, int | None]:
    if bids is None or len(bids) != 2 or any(b is None or int(b) < 0 for b in bids):
        return (None, None)
    return (int(bids[0]), int(bids[1]))


def opp_hole_count(bids: tuple[int | None, int | None], seat: int) -> int:
    """After the auction: tie -> both have 3; otherwise the higher bidder has 3."""
    if None in bids:
        return 2
    if bids[0] == bids[1]:
        return 3
    return 3 if bids[1 - seat] > bids[seat] else 2  # type: ignore[operator]


def to_info(game_state: Any) -> MatchInfo:
    return MatchInfo(int(game_state.round_num), int(game_state.bankroll), float(game_state.game_clock))


def to_view(round_state: Any, active: int, cfg: GameConfig) -> RoundView:
    legal = frozenset(_BY_NAME[t.__name__] for t in round_state.legal_actions())
    bids = _bids(round_state.bids) if not round_state.auction else (None, None)
    street = int(round_state.street)
    return RoundView(
        seat=active,
        street=street,
        auction=bool(round_state.auction),
        hole=_cards(round_state.hands[active]),
        board=_cards(list(round_state.deck)[:street]),
        pips=(int(round_state.pips[0]), int(round_state.pips[1])),
        stacks=(int(round_state.stacks[0]), int(round_state.stacks[1])),
        bids=bids,
        opp_n_hole=opp_hole_count(bids, active),
        legal=legal,
        raise_bounds=tuple(round_state.raise_bounds()) if Raise in legal else None,  # type: ignore[arg-type]
        bid_bounds=(0, int(round_state.stacks[active])) if Bid in legal else None,
        starting_stack=cfg.starting_stack,
    )


def to_result(terminal_state: Any, active: int) -> HandResult:
    prev = terminal_state.previous_state
    street = int(prev.street)
    return HandResult(
        seat=active,
        deltas=(int(terminal_state.deltas[0]), int(terminal_state.deltas[1])),
        bids=_bids(terminal_state.bids),
        street=street,
        my_hole=_cards(prev.hands[active]),
        opp_hole=_cards(prev.hands[1 - active]),
        board=_cards(list(prev.deck)),
    )


def to_skeleton_action(action: Action, actions_module: Any) -> Any:
    if isinstance(action, Raise):
        return actions_module.RaiseAction(int(action.amount))
    if isinstance(action, Bid):
        return actions_module.BidAction(int(action.amount))
    return {Fold: actions_module.FoldAction, Call: actions_module.CallAction,
            Check: actions_module.CheckAction}[type(action)]()


class SkeletonPlayer:
    """Drop-in for the skeleton's ``Player``: ``run_bot(SkeletonPlayer(bot, actions), parse_args())``."""

    def __init__(self, bot: Bot, actions_module: Any, cfg: GameConfig | None = None, seed: int = 0) -> None:
        import numpy as np

        self.bot, self.actions, self.cfg = bot, actions_module, cfg or GameConfig()
        self.bot.new_match(self.cfg, np.random.default_rng(seed))

    def handle_new_round(self, game_state: Any, round_state: Any, active: int) -> None:
        self.bot.new_hand(to_info(game_state), to_view(round_state, active, self.cfg))

    def handle_round_over(self, game_state: Any, terminal_state: Any, active: int) -> None:
        self.bot.hand_over(to_info(game_state), to_result(terminal_state, active))

    def get_action(self, game_state: Any, round_state: Any, active: int) -> Any:
        view = to_view(round_state, active, self.cfg)
        return to_skeleton_action(self.bot.act(to_info(game_state), view), self.actions)

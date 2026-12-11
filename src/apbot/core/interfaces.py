"""The bot contract. It mirrors the MIT skeleton's ``Player`` callbacks one to one, so the same bot
object runs in the local engine (engine/match.py) and in the official engine (engine/mit_adapter.py).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from apbot.core.config import GameConfig
from apbot.core.types import Action, HandResult, MatchInfo, RoundView


@runtime_checkable
class Bot(Protocol):
    """Call order per match: ``new_match`` once, then per hand
    ``new_hand -> act ... act -> hand_over``.

    ``act`` must return a legal action (see ``RoundView.legal`` and the bounds). Anything else is
    replaced like the official engine does: Bid(0) in the auction, else Check if legal, else Fold.
    That substitution is counted as a violation, and a correct bot has zero.
    """

    name: str

    def new_match(self, cfg: GameConfig, rng: np.random.Generator) -> None: ...
    def new_hand(self, info: MatchInfo, view: RoundView) -> None: ...
    def act(self, info: MatchInfo, view: RoundView) -> Action: ...
    def hand_over(self, info: MatchInfo, result: HandResult) -> None: ...


class BaseBot:
    """No-op defaults. State that should persist across hands (opponent models) lives on the
    instance; reset per-hand state in ``new_hand``."""

    name = "base"

    def new_match(self, cfg: GameConfig, rng: np.random.Generator) -> None:
        self.cfg, self.rng = cfg, rng

    def new_hand(self, info: MatchInfo, view: RoundView) -> None:
        pass

    def act(self, info: MatchInfo, view: RoundView) -> Action:
        raise NotImplementedError

    def hand_over(self, info: MatchInfo, result: HandResult) -> None:
        pass

    def set_match_stream(self, rng: np.random.Generator) -> None:
        """Optional hook, local runner only: called right after ``new_match`` with a stream that is
        identical in both halves of a duplicate match (seeded by the match seed and the bot's A/B
        role, not by its seat). Experiment opponents whose behavior must not depend on which half
        they play in (adaptive.switcher's switch schedule) draw from it. The official engine never
        calls it, and a bot must work without it. Default: ignore."""

"""Match-level lead lock (strategy TDD §11) [Derived; only meaningful if matches are won/lost].

With lead L and r hands left, folding every remaining hand costs at most the blinds: 2 chips per
big-blind hand and 1 per small-blind hand (the small blind folds preflop; the big blind checks or
folds). The worst case is ceil(r/2) big blinds, so lock (check/fold everything) when
    L > 2 * ceil(r / 2) + floor(r / 2) + m,   m = safety margin.
The public engine only reports each match's bankroll and the 2024 tournament ranking rule is not
published (RULES.md §7), so the lock is a switch (ablation A8), not a default.
"""

from __future__ import annotations

from apbot.core.types import Action, Bid, Check, Fold, RoundView


def worst_case_blinds(hands_left: int, big_blind: int = 2, small_blind: int = 1) -> int:
    return big_blind * ((hands_left + 1) // 2) + small_blind * (hands_left // 2)


def is_locked(lead: int, hands_left: int, margin: int, big_blind: int = 2, small_blind: int = 1) -> bool:
    return lead > worst_case_blinds(hands_left, big_blind, small_blind) + margin


def locked_action(view: RoundView) -> Action:
    if view.auction:
        return Bid(0)
    return Check() if Check in view.legal else Fold()

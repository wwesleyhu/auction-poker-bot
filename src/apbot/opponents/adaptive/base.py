"""``AdaptiveBot``: the plumbing every adaptive opponent shares (docs/adaptive-opponents-tdd.md §3).

One decision is split into three steps, so that a meta-bot (exp3_meta, switcher) can run several
experts on the same hand and let only one of them act:

    see(info, view)        reconstruct the opponent's actions since our last decision
                           (``HandTracker.observe``) and record public features; every expert
    decide(info, view)     choose an action; only the expert that is playing
    commit(view, action)   record the action actually sent (the tracker needs it to read the next
                           view); every expert, with the same action

``act`` = see -> decide -> legality repair -> commit. ``hand_over`` reads the opponent's last
actions from the result (``HandTracker.finish``), lets the subclass learn, and appends one
``snapshot`` to ``trace``, the per-hand record of internal state the experiments use as ground
truth (TDD §13). Every expert learns from the public information of every hand, including hands
another expert played (TDD §9: "the learners see all public information").

Independence (TDD §3): nothing here may import ``apbot.strategy``, ``apbot.opponents.model`` or the
engine (tests/test_architecture.py). Reusing ``HandTracker`` is allowed: it is verified against the
true action log (tests/test_tracker.py).
"""

from __future__ import annotations

import numpy as np

from apbot.core.config import GameConfig
from apbot.core.interfaces import BaseBot
from apbot.core.types import Action, Bid, Call, Check, Fold, HandResult, MatchInfo, Raise, RoundView
from apbot.opponents.tracker import ActionEvent, HandTracker


def child_rng(rng: np.random.Generator) -> np.random.Generator:
    """An independent stream for a sub-bot, drawn from the parent's (reproducible given the parent)."""
    return np.random.default_rng(int(rng.integers(0, 2**63 - 1)))


def legal(view: RoundView, action: Action) -> tuple[Action, bool]:
    """Clip amounts into bounds; replace an action of an illegal type the way the engine would.
    Returns (action, was_repaired). Clipping an amount is not counted as a repair."""
    if isinstance(action, Bid) and Bid in view.legal:
        lo, hi = view.bid_bounds or (0, 0)
        return Bid(int(min(max(int(action.amount), lo), hi))), False
    if isinstance(action, Raise) and Raise in view.legal:
        lo, hi = view.raise_bounds  # type: ignore[misc]
        return Raise(int(min(max(int(action.amount), lo), hi))), False
    if type(action) in view.legal and not isinstance(action, (Bid, Raise)):
        return action, False
    if Bid in view.legal:
        return Bid(0), True
    if isinstance(action, Raise):
        return (Call() if Call in view.legal else Check()), True
    return (Check() if Check in view.legal else Fold()), True


class AdaptiveBot(BaseBot):
    name = "adaptive"

    # ------------------------------------------------------------------ lifecycle (not overridden)
    def new_match(self, cfg: GameConfig, rng: np.random.Generator) -> None:
        super().new_match(cfg, rng)
        self.trace: list[dict] = []
        self.repairs = 0
        self.tracker = HandTracker()
        self.seat = 0
        self.on_new_match()

    def new_hand(self, info: MatchInfo, view: RoundView) -> None:
        self.tracker = HandTracker()
        self.tracker.new_hand(view)
        self.seat = view.seat
        self.on_new_hand(info, view)

    def act(self, info: MatchInfo, view: RoundView) -> Action:
        self.see(info, view)
        action, repaired = legal(view, self.decide(info, view))
        self.repairs += repaired
        self.commit(view, action)
        return action

    def see(self, info: MatchInfo, view: RoundView) -> None:
        self.observe(info, view, self.tracker.observe(view))

    def commit(self, view: RoundView, action: Action) -> None:
        self.tracker.record(view, action)
        self.on_own_action(view, action)

    def hand_over(self, info: MatchInfo, result: HandResult) -> None:
        events = self.tracker.finish(result, self.cfg.starting_stack)
        self.learn(info, result, events)
        self.trace.append({"hand": info.round_num, **self.snapshot(info)})

    # ------------------------------------------------------------------ hooks for subclasses
    def on_new_match(self) -> None:
        pass

    def on_new_hand(self, info: MatchInfo, view: RoundView) -> None:
        pass

    def observe(self, info: MatchInfo, view: RoundView, events: list[ActionEvent]) -> None:
        """Opponent actions since our last decision, and the current view (public info + own cards)."""

    def decide(self, info: MatchInfo, view: RoundView) -> Action:
        raise NotImplementedError

    def on_own_action(self, view: RoundView, action: Action) -> None:
        """The action actually sent for ``view`` (possibly chosen by another expert)."""

    def learn(self, info: MatchInfo, result: HandResult, events: list[ActionEvent]) -> None:
        """End of hand: ``events`` are the opponent's actions after our last decision."""

    def snapshot(self, info: MatchInfo) -> dict:
        return {}


class RuleExpert(AdaptiveBot):
    """A rule-based bot (opponents/baselines.py) behind the AdaptiveBot interface, so meta-bots can
    treat every style alike. It learns nothing."""

    def __init__(self, inner: BaseBot) -> None:
        self.inner = inner
        self.name = inner.name

    def on_new_match(self) -> None:
        self.inner.new_match(self.cfg, self.rng)

    def on_new_hand(self, info: MatchInfo, view: RoundView) -> None:
        self.inner.new_hand(info, view)

    def decide(self, info: MatchInfo, view: RoundView) -> Action:
        return self.inner.act(info, view)

    def learn(self, info: MatchInfo, result: HandResult, events: list[ActionEvent]) -> None:
        self.inner.hand_over(info, result)


class Composite(BaseBot):
    """Betting from one rule bot, bids from another (switcher's switch_bet / switch_bid variants)."""

    def __init__(self, bet: BaseBot, bid: BaseBot, name: str | None = None) -> None:
        self.bet, self.bid = bet, bid
        self.name = name or f"{bet.name}+bid:{bid.name}"

    def new_match(self, cfg: GameConfig, rng: np.random.Generator) -> None:
        super().new_match(cfg, rng)
        self.bet.new_match(cfg, rng)
        self.bid.new_match(cfg, rng)

    def new_hand(self, info: MatchInfo, view: RoundView) -> None:
        self.bet.new_hand(info, view)
        self.bid.new_hand(info, view)

    def act(self, info: MatchInfo, view: RoundView) -> Action:
        return (self.bid if view.auction else self.bet).act(info, view)

    def hand_over(self, info: MatchInfo, result: HandResult) -> None:
        self.bet.hand_over(info, result)
        self.bid.hand_over(info, result)

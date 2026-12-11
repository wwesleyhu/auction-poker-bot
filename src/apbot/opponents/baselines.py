"""Baseline opponents (strategy TDD §16). The first four mirror GTO Wizard's simple_bots
(external/mitpoker-2024/simple_bots), so local results can be compared with theirs."""

from __future__ import annotations

import numpy as np

from apbot.core.interfaces import BaseBot
from apbot.core.types import Action, Bid, Call, Check, Fold, MatchInfo, Raise, RoundView


def _check_or_call(view: RoundView) -> Action:
    return Check() if Check in view.legal else Call()


class CheckCallBot(BaseBot):
    """Calling station: never folds, never raises, bids 0."""

    name = "check_call"

    def act(self, info: MatchInfo, view: RoundView) -> Action:
        return Bid(0) if view.auction else _check_or_call(view)


class UniformRandomBot(BaseBot):
    """Uniform over legal action types; uniform amount within bounds."""

    name = "random"

    def act(self, info: MatchInfo, view: RoundView) -> Action:
        if view.auction:
            lo, hi = view.bid_bounds or (0, 0)
            return Bid(int(self.rng.integers(lo, hi + 1)))
        kinds = sorted(view.legal, key=lambda t: t.__name__)
        kind = kinds[int(self.rng.integers(len(kinds)))]
        if kind is Raise:
            lo, hi = view.raise_bounds  # type: ignore[misc]
            return Raise(int(self.rng.integers(lo, hi + 1)))
        return kind()


class PreflopAllInBot(BaseBot):
    """Shoves every hand preflop; calls otherwise."""

    name = "preflop_all_in"

    def act(self, info: MatchInfo, view: RoundView) -> Action:
        if view.auction:
            return Bid(0)
        if Raise in view.legal:
            return Raise(view.raise_bounds[1])  # type: ignore[index]
        return _check_or_call(view)


class BidEverythingBot(BaseBot):
    """Bids its whole stack for the card, then check/calls. The extreme overbidder."""

    name = "bid_everything"

    def act(self, info: MatchInfo, view: RoundView) -> Action:
        if view.auction:
            return Bid(view.bid_bounds[1] if view.bid_bounds else 0)
        return _check_or_call(view)


class ConstantBidBot(BaseBot):
    """Bids a fixed fraction of the pot, then check/calls. A predictable target for the opponent model."""

    def __init__(self, pot_fraction: float = 0.5) -> None:
        self.pot_fraction = pot_fraction
        self.name = f"bid{pot_fraction:g}pot"

    def act(self, info: MatchInfo, view: RoundView) -> Action:
        if view.auction:
            hi = view.bid_bounds[1] if view.bid_bounds else 0
            return Bid(min(int(self.pot_fraction * view.pot), hi))
        return _check_or_call(view)


class FoldBot(BaseBot):
    """Folds whenever it can. Sanity check: should lose exactly the blinds."""

    name = "fold"

    def act(self, info: MatchInfo, view: RoundView) -> Action:
        if view.auction:
            return Bid(0)
        return Fold() if Fold in view.legal else Check()


class FixedBidBot(BaseBot):
    """Bids a fixed number of chips (capped by its stack), then check/calls (TDD §16: 5 / 20 / 100)."""

    def __init__(self, chips: int) -> None:
        self.chips = chips
        self.name = f"fixed{chips}"

    def act(self, info: MatchInfo, view: RoundView) -> Action:
        if view.auction:
            hi = view.bid_bounds[1] if view.bid_bounds else 0
            return Bid(min(self.chips, hi))
        return _check_or_call(view)


class RuleBot(BaseBot):
    """Simple rule-based player: preflop by equity-vs-random percentile, postflop by made-hand category.

    Preflop: raise to 3 BB with the top ``open_frac`` of hands, continue (call) with the top
    ``call_frac``, fold the rest. Postflop: bet 0.5 pot / raise with category >= ``value_cat``, call with
    >= ``call_cat``, otherwise check/fold. ``bid_frac`` of the pot in the auction.
    """

    def __init__(self, name: str, open_frac: float, call_frac: float, value_cat: int, call_cat: int,
                 bid_frac: float = 0.0) -> None:
        self.name, self.open_frac, self.call_frac = name, open_frac, call_frac
        self.value_cat, self.call_cat, self.bid_frac = value_cat, call_cat, bid_frac

    def new_match(self, cfg, rng) -> None:
        super().new_match(cfg, rng)
        from apbot.core.combos import CLASS_OF_COMBO
        from apbot.eval.preflop_tables import load

        v = load().eq_pf[CLASS_OF_COMBO]
        self._cut_open = float(np.quantile(v, 1 - self.open_frac))
        self._cut_call = float(np.quantile(v, 1 - self.call_frac))
        self._eq = load().eq_pf

    def act(self, info: MatchInfo, view: RoundView) -> Action:
        from apbot.core.combos import hand_class
        from apbot.eval.hand_eval import category_of, evaluate

        if view.auction:
            hi = view.bid_bounds[1] if view.bid_bounds else 0
            return Bid(min(int(self.bid_frac * view.pot), hi))
        if view.street == 0:
            v = float(self._eq[hand_class(*view.hole[:2])])
            strength = 2 if v >= self._cut_open else 1 if v >= self._cut_call else 0
        else:
            cat = category_of(evaluate(list(view.hole) + list(view.board)))
            strength = 2 if cat >= self.value_cat else 1 if cat >= self.call_cat else 0
        if strength == 2 and Raise in view.legal:
            lo, hi = view.raise_bounds  # type: ignore[misc]
            target = view.pips[view.opp] + (3 * self.cfg.big_blind if view.street == 0 else view.pot // 2)
            return Raise(int(min(max(target, lo), hi)))
        if view.continue_cost == 0:
            return Check()
        return Call() if strength >= 1 else Fold()


def nit() -> RuleBot:
    """Tight: raises the top 10% preflop, continues with the top 15%; postflop bets two pair or better."""
    return RuleBot("nit", open_frac=0.10, call_frac=0.15, value_cat=2, call_cat=1)


def zero_bid() -> RuleBot:
    """Loose-passive bettor that never bids for the card."""
    return RuleBot("zero_bid", open_frac=0.35, call_frac=0.70, value_cat=2, call_cat=1, bid_frac=0.0)


class ManiacBot(BaseBot):
    """Raises pot-size at every opportunity, calls otherwise, bids half the pot."""

    name = "maniac"

    def act(self, info: MatchInfo, view: RoundView) -> Action:
        if view.auction:
            hi = view.bid_bounds[1] if view.bid_bounds else 0
            return Bid(min(view.pot // 2, hi))
        if Raise in view.legal:
            lo, hi = view.raise_bounds  # type: ignore[misc]
            return Raise(int(min(max(view.pips[view.opp] + view.pot + view.continue_cost, lo), hi)))
        return _check_or_call(view)


def _board_category(board) -> int:
    """Made-hand category of the board alone (hand_eval categories). With fewer than five cards
    only rank multiplicities can make a hand."""
    from apbot.eval.hand_eval import category_of, evaluate

    if len(board) >= 5:
        return category_of(evaluate(list(board)))
    counts = sorted(np.bincount([c >> 2 for c in board], minlength=13), reverse=True)
    if counts[0] == 4:
        return 7
    if counts[0] == 3:
        return 3
    return 2 if counts[1] == 2 else 1 if counts[0] == 2 else 0


class MadeHandBot(RuleBot):
    """Calls by made-hand strength the way GTO Wizard's 2024 bot was measured to
    (docs/gtowizard-diagnostics.md §2, §4), so local tests can punish what it punished.

    Postflop a hand counts only if the hole cards improve on the board (a board pair alone is high
    card). Bet or raise pot-size with two pair or better; call with a pair; facing an overbet
    (> 2x pot) call only with top pair or better; otherwise check/fold. The bid is
    informative, lower with a stronger hand: 1.3x pot with nothing, 1.1x with a pair, 0.7x with two
    pair or better (GTO Wizard's bid quartiles were about 1.06 / 1.17 / 1.25x pot). Preflop is
    RuleBot's (raise top 50%, call top 80%).
    """

    def __init__(self) -> None:
        super().__init__("made_hand", open_frac=0.50, call_frac=0.80, value_cat=2, call_cat=1)

    def _strength(self, view: RoundView) -> tuple[int, bool]:
        """(0 nothing / 1 pair / 2 two pair or better, top pair or better)."""
        from apbot.eval.hand_eval import category_of, evaluate

        cat = category_of(evaluate(list(view.hole) + list(view.board)))
        if cat <= _board_category(view.board):
            return 0, False
        ranks = [c >> 2 for c in view.hole]
        top = max(c >> 2 for c in view.board)
        paired_top = any(r == top for r in ranks) or any(ranks.count(r) >= 2 and r > top for r in ranks)
        return (2 if cat >= 2 else 1), cat >= 2 or paired_top

    def act(self, info: MatchInfo, view: RoundView) -> Action:
        if view.street == 0:
            return super().act(info, view)
        if view.auction:
            s, _ = self._strength(view)
            hi = view.bid_bounds[1] if view.bid_bounds else 0
            return Bid(int(min((1.3, 1.1, 0.7)[s] * view.pot, hi)))
        s, top_or_better = self._strength(view)
        if s == 2 and Raise in view.legal:
            lo, hi = view.raise_bounds  # type: ignore[misc]
            target = view.pips[view.opp] + view.pot + view.continue_cost  # pot-size
            return Raise(int(min(max(target, lo), hi)))
        if view.continue_cost == 0:
            return Check()
        overbet = view.continue_cost > 2 * (view.pot - view.continue_cost)
        if s >= 1 and (top_or_better or not overbet):
            return Call()
        return Fold()


class CbetFoldBot(MadeHandBot):
    """Predictable c-bettor: bets 1x pot whenever it is checked to (or acts first) after the flop,
    and folds to a raise over its bet unless it has two pair or better (``MadeHandBot`` strength 2).
    Preflop, bids and calls of an unraised bet are ``MadeHandBot``'s.

    It is the sanity target for the counter-c-bet adversary (docs/adaptive-opponents-tdd.md §10,
    Appendix A): ``nit`` never folds once it has bet, because it bets only "strength 2" hands and
    RuleBot re-raises those, so a bot that learns fold-to-raise rates has nothing to learn there.
    """

    def __init__(self) -> None:
        super().__init__()
        self.name = "cbet_fold"

    def act(self, info: MatchInfo, view: RoundView) -> Action:
        if view.street == 0 or view.auction:
            return super().act(info, view)
        s, _ = self._strength(view)
        if view.continue_cost == 0:
            if Raise in view.legal:
                lo, hi = view.raise_bounds  # type: ignore[misc]
                return Raise(int(min(max(view.pot, lo), hi)))  # 1x pot (pips are 0 when checked to)
            return Check()
        if view.pips[view.seat] > 0 and s < 2:  # our bet was raised
            return Fold()
        return super().act(info, view)


class SwitchingBot(BaseBot):
    """Plays ``first`` until hand ``switch_at``, then ``second``: tests change detection (TDD §16 chart)."""

    def __init__(self, first: BaseBot, second: BaseBot, switch_at: int = 500) -> None:
        self.first, self.second, self.switch_at = first, second, switch_at
        self.name = f"{first.name}->{second.name}@{switch_at}"

    def new_match(self, cfg, rng) -> None:
        super().new_match(cfg, rng)
        self.first.new_match(cfg, rng)
        self.second.new_match(cfg, rng)

    def _cur(self, info: MatchInfo) -> BaseBot:
        return self.first if info.round_num <= self.switch_at else self.second

    def new_hand(self, info, view) -> None:
        self._cur(info).new_hand(info, view)

    def act(self, info: MatchInfo, view: RoundView) -> Action:
        return self._cur(info).act(info, view)

    def hand_over(self, info, result) -> None:
        self._cur(info).hand_over(info, result)

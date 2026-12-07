"""Preflop policy (strategy TDD §8). All thresholds are [Heuristic] fractions of the 1326 combos
ranked by hand value v(c) = eq_pf(c) + kappa_a * aux_bonus(c) (kappa_a = 0 unless ablation A1).

* Small blind, first action: open-raise the top ``open_frac`` (widened when the opponent folds to
  raises often); otherwise limp if equity vs. the big blind's range beats pot odds C/(P+C)
  [Derived: pot odds], else fold.
* Big blind vs. a limp: raise the top ``iso_frac``, else check.
* Facing a raise: re-raise the top ``threebet_frac`` (scaled with how wide the opponent raises);
  facing a re-raise, shove the top ``fourbet_frac``; otherwise call iff equity vs. the opponent's
  conditioned range > C/(P+C), else fold. Facing an all-in the same rule applies, with the range
  conditioned on the shove (top q, q = observed shove rate).

Equity vs. a range is a lookup in the 169x169 class matrix (eval/preflop_tables.py).
"""

from __future__ import annotations

import numpy as np

from apbot.core.combos import CLASS_OF_COMBO, combo_index
from apbot.core.types import Action, Call, Check, Fold, Raise, RoundView
from apbot.eval.preflop_tables import PreflopTables
from apbot.opponents.model import OpponentModel
from apbot.opponents.range import Range
from apbot.strategy.params import StrategyParams


class PreflopPolicy:
    def __init__(self, tables: PreflopTables, params: StrategyParams, kappa_a: float, big_blind: int) -> None:
        self.tables, self.p, self.bb = tables, params, big_blind
        self.values = tables.combo_values(kappa_a)
        order = np.argsort(self.values, kind="stable")
        self.pct = np.empty(len(self.values))
        self.pct[order] = (np.arange(len(self.values)) + 0.5) / len(self.values)

    def hand_pct(self, hole: tuple[int, ...]) -> float:
        return float(self.pct[combo_index(hole[0], hole[1])])

    def decide(self, view: RoundView, opp_range: Range, model: OpponentModel,
               raised_this_hand: int) -> Action:
        p, me, opp = self.p, view.seat, view.opp
        pct = self.hand_pct(view.hole)
        cost = view.continue_cost
        can_raise = Raise in view.legal
        lo, hi = view.raise_bounds or (0, 0)
        bb = self.bb

        def raise_to(amount: float) -> Action:
            to = int(min(max(round(amount), lo), hi))
            if (to - view.pips[me]) > 0.4 * view.stacks[me]:  # committing: just shove
                to = hi
            return Raise(to)

        if me == 0 and view.pips == (bb // 2, bb) and raised_this_hand == 0:
            fold_vs_raise = model.rate_with_prior("pf_fold_vs_raise", 0.2)
            open_frac = float(np.clip(p.open_frac + 0.5 * (fold_vs_raise - 0.3), 0.4, 1.0))
            if can_raise and pct >= 1 - open_frac:
                return raise_to(p.open_size_bb * bb)
            return Call() if self._eq(view, opp_range) > cost / (view.pot + cost) else Fold()

        if cost == 0:  # big blind after a limp
            if can_raise and pct >= 1 - p.iso_frac:
                return raise_to(p.iso_size_mult * bb)
            return Check()

        opp_all_in = view.stacks[opp] == 0
        if can_raise and not opp_all_in:
            if raised_this_hand == 0:
                q_open = model.rate_with_prior("pf_open" if opp == 0 else "pf_iso", p.prior_raise_frac)
                frac = float(np.clip(p.threebet_frac * q_open / p.prior_raise_frac, 0.04, 0.30))
                if pct >= 1 - frac:
                    return raise_to(p.threebet_mult * view.pips[opp])
            elif pct >= 1 - p.fourbet_frac:
                return Raise(hi)
        if self._eq(view, opp_range) > cost / (view.pot + cost):
            return Call()
        return Fold()

    def _eq(self, view: RoundView, opp_range: Range) -> float:
        return self.tables.eq_vs_range(view.hole, opp_range.w)

    def opponent_strength(self) -> np.ndarray:
        """Per-combo preflop strength used for opponent range likelihoods: opponents are modeled as
        ranking hands by eq_pf (they don't share our kappa_a)."""
        return self.tables.eq_pf[CLASS_OF_COMBO]

"""Postflop betting (strategy TDD §12).

Inputs: equity e vs. the opponent's conditioned range from rollouts that also record which combo was
sampled, so equity against any sub-range (e.g. the hands that continue vs. a bet) comes from the
same samples.

Facing a bet B into pot P0 (cost C, pot after their bet P = P0 + B):
* Call iff e > C / (P + C) [Derived: pot odds].
* MDF = P0 / (P0 + B) [Canonical: Chen & Ankenman]: also continue when our hand is in the top MDF
  share of OUR OWN range (as the opponent can model it) and e is within ``mdf_slack`` of pot odds.
* Raise (pot-size) when e > ``raise_eq`` vs. their betting range [Heuristic].

Not facing a bet, choose B from {0.33P, 0.66P, P, all-in} or check by [Derived]
    EV(B) = f(B) P + (1 - f(B)) [e_c(B) (P + 2B) - B],   EV(check) = e P (showdown approximation),
f(B) = the opponent's fold-to-bet rate for that size bucket, e_c(B) = our equity vs. the top
1 - f(B) of their range by made-hand strength.
On the river, bluff with the weakest hands of our range so that bluffs / (value + bluffs) =
alpha = B / (P + 2B) [Canonical: the bluff-to-value ratio that makes the caller indifferent].

Range advantage (A3, §12.3), exploits blended with weight lambda (A6, §12.4): see ``decide``.

"Move up one size" after winning the card [deviation from TDD §12.3, see the TDD's Appendix A]. The
step is taken within the pot-fraction menu only: 1x pot stays 1x pot, and all-in is chosen only when
it is already the EV-best size. Read literally on the menu (0.33, 0.66, 1) x pot + all-in, the step
from 1x pot is a jump to the whole stack (median 14x pot on the flop). Against GTO Wizard that jump
turned the bot's EV-best pot bets with high card and weak pairs into shoves its own model scored at
-15 chips, on 28% of all hands, for -698 bb/100 (docs/gtowizard-diagnostics.md §3).

Fold rates by bid [extension; TDD Appendix A]: f(B) comes from ``OpponentModel.fold_to_bet``, which
splits the size buckets by the opponent's revealed bid in this hand when its bid has proved
informative (see that module).

Exploits as modifications of the base [deviation from TDD §12.4, see the TDD's Appendix A]. The
TDD's base policy is meant as an unexploitable floor, but the EV sizing above already exploits the
opponent through its measured fold rates f(B). Read literally, the §12.4 table REPLACES that with a
cruder policy (station: "bet pot when e > 0.55"), and in the as-specified ablation that cost
~3000 bb/100 against check_call, whose best response is the all-in the EV sizing already found. So,
with probability lambda, each exploit changes only the part of the base decision it is about:
  * station: drop bluffs (river bluff, low-equity won-card c-bet); value sizing stays EV-optimal.
  * folds_too_much: where the base would check, bluff 0.33P.
  * passive: where the base would check and e > 0.5, bet 0.66P thin; fold to their rare raise
    over our bet unless e > 0.75.
  * shover: call when equity vs. the wide (street-start) range beats pot odds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from apbot.core.combos import COMBOS
from apbot.core.types import Action, Call, Check, Fold, Raise, RoundView
from apbot.eval.equity import board_ranks, equity_samples
from apbot.eval.hand_eval import evaluate
from apbot.opponents.model import OpponentModel
from apbot.opponents.range import Range
from apbot.strategy.params import StrategyParams


@dataclass
class PostflopContext:
    params: StrategyParams
    opp_range: Range
    opp_range_street_start: Range  # before this street's opponent actions (for "wide shove range")
    self_range: Range
    model: OpponentModel
    self_model: OpponentModel
    rng: np.random.Generator
    n_rollouts: int
    lam: float  # exploit weight
    range_advantage: bool
    exploits: bool


@dataclass(frozen=True)
class Decision:
    action: Action
    equity: float
    reason: str
    detail: dict | None = None  # sizing trace when not facing a bet (bot.py keeps the last one)


def bump_one_size(best_i: int, n_fractional: int) -> int:
    """A3 "won the card: move up one size", within the pot-fraction menu only (module docstring).
    Indices 0..n_fractional-1 are pot fractions, n_fractional is all-in."""
    return min(best_i + 1, n_fractional - 1) if best_i < n_fractional else best_i


def _value_pct(value: float, strengths: np.ndarray, w: np.ndarray) -> float:
    return float(w[strengths < value].sum() + 0.5 * w[strengths == value].sum())


def opponent_types(model: OpponentModel, p: StrategyParams) -> list[str]:
    """§12.4 detection on posterior means with at least n0 effective observations, priority order."""
    out = []
    if model.n_eff("shove") >= p.n0 and model.rate("shove") > p.shover_rate:
        out.append("shover")
    if model.n_eff("fold_medium") >= p.n0:
        f = model.rate("fold_medium")
        if f < p.station_fold:
            out.append("station")
        elif f > 0.66 / 1.66 + p.exploit_fold_margin:  # B/(P+B) at the 0.66P size
            out.append("folds_too_much")
    if model.n_eff("raise_vs_bet") >= p.n0 and model.rate("raise_vs_bet") < p.passive_raise_rate:
        out.append("passive")
    return out


def decide(view: RoundView, ctx: PostflopContext) -> Decision:
    p = ctx.params
    me, opp = view.seat, view.opp
    board = view.board
    cost = view.continue_cost
    pot = view.pot

    samples = equity_samples(view.hole, board, ctx.opp_range, ctx.n_rollouts, ctx.rng,
                             opp_n_hole=view.opp_n_hole)
    x, idx = samples.x, samples.idx
    e = float(x.mean())

    strength = board_ranks(COMBOS, board)  # made-hand value of every 2-card combo on this board
    opp_pct = ctx.opp_range.percentile(strength)

    def e_vs_top(share: float) -> float:
        """Equity vs. the strongest ``share`` of their range (their continuing range)."""
        keep = opp_pct[idx] >= 1.0 - share
        return float(x[keep].mean()) if keep.sum() >= p.min_samples_continuing else e

    won = len(view.hole) == 3 and view.opp_n_hole == 2
    lost = len(view.hole) == 2 and view.opp_n_hole == 3
    types = opponent_types(ctx.model, p) if ctx.exploits else []
    exploit = bool(types) and ctx.rng.random() < ctx.lam
    kind = types[0] if exploit else None

    can_raise = Raise in view.legal
    lo, hi = view.raise_bounds or (0, 0)

    def bet(amount: float) -> Action:
        to = int(min(max(round(view.pips[me] + amount), lo), hi))
        if hi - to < 0.3 * (pot + 2 * (to - view.pips[me])):  # leftover stack too small to matter
            to = hi
        return Raise(to)

    # ------------------------------------------------------------------ facing a bet
    if cost > 0:
        pot_odds = cost / (pot + cost)
        if kind == "shover" and view.stacks[opp] == 0:
            e_wide = _equity(view, ctx.opp_range_street_start, ctx)
            return Decision(Call() if e_wide > pot_odds else Fold(), e_wide, "exploit:shover")
        if kind == "passive" and view.pips[me] > 0:  # their rare raise over our bet
            return Decision(Call() if e > p.passive_fold_eq else Fold(), e, "exploit:passive")

        raise_thr = max(p.raise_eq, p.lost_card_raise_eq) if (ctx.range_advantage and lost) else p.raise_eq
        if can_raise and view.stacks[opp] > 0 and e > raise_thr:
            return Decision(bet(2 * cost + pot), e, "value-raise")  # pot-size: to = their pip + (P + C)
        if e > pot_odds:
            return Decision(Call(), e, "pot-odds")
        bet_size = cost
        pot_before = pot - bet_size
        mdf = pot_before / (pot_before + bet_size)
        self_pct = _self_percentile(view, ctx, strength)
        if self_pct >= 1.0 - mdf and e >= pot_odds - p.mdf_slack:
            return Decision(Call(), e, "mdf")
        return Decision(Fold(), e, "fold")

    # ------------------------------------------------------------------ not facing a bet
    if not can_raise:
        return Decision(Check(), e, "check-forced")
    base = _base_unopened(view, ctx, e, e_vs_top, won, lost, kind, strength, bet)
    if base.reason == "check":
        if kind == "folds_too_much":
            return Decision(bet(0.33 * pot), e, "exploit:folds_too_much", base.detail)
        if kind == "passive" and e > p.passive_value_eq:
            return Decision(bet(0.66 * pot), e, "exploit:passive-thin", base.detail)
    return base


def _base_unopened(view: RoundView, ctx: PostflopContext, e: float, e_vs_top, won: bool, lost: bool,
                   kind: str | None, strength: np.ndarray, bet) -> Decision:
    """Not facing a bet: EV-max sizing, range-advantage adjustments, river bluff. A station
    exploit only removes the bluffs."""
    p = ctx.params
    me, pot = view.seat, view.pot
    _, hi = view.raise_bounds or (0, 0)
    sizes = [f * pot for f in p.bet_menu] + [float(hi - view.pips[me])]
    best_ev, best_i = e * pot, -1
    fs, ecs, evs = [], [], []
    for i, b in enumerate(sizes):
        f = ctx.model.fold_to_bet(b, pot)
        ec = e_vs_top(1 - f)
        ev = f * pot + (1 - f) * (ec * (pot + 2 * b) - b)
        fs.append(f)
        ecs.append(ec)
        evs.append(ev)
        if ev > best_ev:
            best_ev, best_i = ev, i
    detail = dict(sizes=sizes, f=fs, e_c=ecs, ev=evs, ev_check=e * pot, best=best_i)

    if ctx.range_advantage and won and best_i >= 0:
        best_i = bump_one_size(best_i, len(p.bet_menu))  # §12.3, within the fractional menu
    detail["chosen"] = best_i
    if best_i >= 0:
        if ctx.range_advantage and lost and e <= p.lost_card_raise_eq and ctx.rng.random() < p.delta_ra:
            return Decision(Check(), e, "lost-card-check", detail)
        return Decision(bet(sizes[best_i]), e, "ev-bet", detail)

    if ctx.range_advantage and won and view.street < 5 and not (kind == "station" and e < 0.5):
        f_hat = ctx.self_model.rate("bet_when_checked")
        if ctx.rng.random() < min(1.0, p.delta_ra * f_hat / max(1e-6, 1 - f_hat)):
            return Decision(bet(sizes[0]), e, "won-card-cbet", detail)

    if view.street == 5 and kind != "station":
        bluff = _river_bluff(view, ctx, strength, e)
        if bluff is not None:
            return Decision(bet(bluff), e, "bluff", detail)
    return Decision(Check(), e, "check", detail)


def _equity(view: RoundView, rng_range: Range, ctx: PostflopContext) -> float:
    s = equity_samples(view.hole, view.board, rng_range, ctx.n_rollouts, ctx.rng, opp_n_hole=view.opp_n_hole)
    return float(s.x.mean())


def _self_percentile(view: RoundView, ctx: PostflopContext, strength: np.ndarray) -> float:
    """Where our actual hand sits in our own range (as the opponent sees it), by made-hand value."""
    mine = evaluate(list(view.hole) + list(view.board))
    return _value_pct(mine, strength, ctx.self_range.w)


def _river_bluff(view: RoundView, ctx: PostflopContext, strength: np.ndarray, e: float) -> float | None:
    """Bet 0.66P as a bluff if our hand is among the weakest of our range, in the share that makes
    bluffs / (value + bluffs) = B / (P + 2B). On the river, equity vs. a range is exact from ranks."""
    pot = view.pot
    b = 0.66 * pot
    alpha = b / (pot + 2 * b)
    w_self, w_opp = ctx.self_range.w, ctx.opp_range.w
    s_self = strength
    order = np.argsort(strength)
    cdf = np.cumsum(w_opp[order])
    sorted_s = strength[order]
    below = np.searchsorted(sorted_s, s_self, side="left")
    upto = np.searchsorted(sorted_s, s_self, side="right")
    lower = np.where(below > 0, cdf[np.maximum(below - 1, 0)], 0.0)
    tied = np.where(upto > 0, cdf[np.maximum(upto - 1, 0)], 0.0) - lower
    eq_self = lower + 0.5 * tied  # each of our combos' river equity vs. their range
    value_share = float(w_self[eq_self > 0.5].sum())
    bluff_share = value_share * alpha / (1 - alpha)
    mine = evaluate(list(view.hole) + list(view.board))
    if e < 0.3 and _value_pct(mine, s_self, w_self) < bluff_share:
        return b
    return None

"""Mirror: plays back the opponent's own recent tendencies (docs/adaptive-opponents-tdd.md §8).

Tests for feedback loops: if ``final`` adapts to a bot that copies ``final``, does play settle or cycle?

Measured over the opponent's last W = 50 hands [Heuristic], from ``HandTracker`` events and the
revealed bids, each rate a Beta(1, 1)-smoothed share so it is defined from the first hand:
* r_pf: share of hands in which it made a preflop decision where it raised at least once;
* r_b:  share of its postflop decisions not facing a bet in which it bet;
* beta: median of its bid / pot (the pot entering the auction); 0.5 before any auction;
* f:    share of its postflop decisions facing a bet in which it folded.

Policy: a ``RuleBot`` with those numbers [Heuristic, TDD §8]
* preflop: raise (to 3 BB over the last bet) with the top ``open_frac`` = clip(r_pf, 0.05, 0.9) of
  hands by equity vs. a random hand (``preflop_tables.eq_pf``, RuleBot's ranking); continue with the
  top ``call_frac`` = max(open_frac, 1 - f). TDD §8 gives no preflop calling rule; reusing the
  postflop fold rate is the minimal choice that keeps "calls with the top 1 - f";
* postflop: bet (0.5 pot, RuleBot's size) or raise with the top r_b share of its made-hand
  categories; call with the top 1 - f share; otherwise check/fold;
* bid beta * pot.

"Top share of made-hand categories". Categories (high card .. straight flush) are discrete, so a
share can't be hit by a category cutoff alone. A hand of category c is placed at percentile
    pct = P(cat < c) + U P(cat = c),  U ~ Uniform(0, 1),
which is exactly uniform on [0, 1] over random hands [Canonical: randomized probability integral
transform], so "pct >= 1 - r_b" bets exactly the top r_b share. P(cat) is the distribution of a
random hand's category on a random board for that street and number of hole cards, estimated
once by Monte Carlo (20,000 deals per cell, fixed seed; standard error <= 0.0036 per probability).
"""

from __future__ import annotations

from collections import deque
from functools import cache

import numpy as np

from apbot.core.combos import CLASS_OF_COMBO, hand_class
from apbot.core.types import Action, Bid, Call, Check, Fold, HandResult, MatchInfo, Raise, RoundView
from apbot.eval.hand_eval import category_of, evaluate, evaluate_batch
from apbot.eval.preflop_tables import load as load_tables
from apbot.opponents.adaptive.base import AdaptiveBot
from apbot.opponents.tracker import ActionEvent

N_CATEGORIES = 9


@cache
def category_distribution(street: int, n_hole: int, n: int = 20_000, seed: int = 20261210) -> np.ndarray:
    """P(made-hand category = c) for a random ``n_hole``-card hand on a random ``street``-card board."""
    rng = np.random.default_rng([seed, street, n_hole])
    k = n_hole + street
    deals = np.argsort(rng.random((n, 52)), axis=1)[:, :k].astype(np.int8)
    cats = evaluate_batch(deals) >> 20
    return np.bincount(cats, minlength=N_CATEGORIES) / n


def share_percentile(cat: int, dist: np.ndarray, u: float) -> float:
    """Randomized percentile of category ``cat`` under ``dist`` (module docstring)."""
    return float(dist[:cat].sum() + u * dist[cat])


def _smoothed(k: float, n: float) -> float:
    return (1.0 + k) / (2.0 + n)


class Mirror(AdaptiveBot):
    def __init__(self, window: int = 50, name: str = "mirror") -> None:
        self.window, self.name = window, name

    def on_new_match(self) -> None:
        self.hist: deque[dict] = deque(maxlen=self.window)
        tables = load_tables()
        self.eq_pf = tables.eq_pf
        self.combo_values = np.sort(tables.eq_pf[CLASS_OF_COMBO])
        self.rates = self._rates()

    def on_new_hand(self, info: MatchInfo, view: RoundView) -> None:
        self.rec = dict(pf_dec=0, pf_raise=0, open_dec=0, bets=0, face_dec=0, folds=0, bid_ratio=None)
        self.pot_at_auction: int | None = None
        self.my_bid_ratio: float | None = None

    # ---- measuring the opponent
    def _count(self, events: list[ActionEvent]) -> None:
        r = self.rec
        for e in events:
            if e.street == 0:
                r["pf_dec"] = 1
                r["pf_raise"] |= int(e.aggressive)
            elif e.facing == 0:
                r["open_dec"] += 1
                r["bets"] += int(e.aggressive)
            else:
                r["face_dec"] += 1
                r["folds"] += int(e.kind == "fold")

    def observe(self, info: MatchInfo, view: RoundView, events: list[ActionEvent]) -> None:
        self._count(events)
        if view.auction and self.pot_at_auction is None:
            self.pot_at_auction = view.pot

    def learn(self, info: MatchInfo, result: HandResult, events: list[ActionEvent]) -> None:
        self._count(events)
        if self.pot_at_auction and None not in result.bids:
            self.rec["bid_ratio"] = result.bids[1 - result.seat] / self.pot_at_auction  # type: ignore[operator]
        self.hist.append(self.rec)
        self.rates = self._rates()

    def _rates(self) -> dict:
        h = self.hist
        tot = {
            k: sum(r[k] for r in h) for k in ("pf_dec", "pf_raise", "open_dec", "bets", "face_dec", "folds")
        }
        ratios = [r["bid_ratio"] for r in h if r["bid_ratio"] is not None]
        r_pf = _smoothed(tot["pf_raise"], tot["pf_dec"])
        f = _smoothed(tot["folds"], tot["face_dec"])
        open_frac = float(np.clip(r_pf, 0.05, 0.9))
        return dict(
            r_pf=r_pf,
            r_b=_smoothed(tot["bets"], tot["open_dec"]),
            f=f,
            beta=float(np.median(ratios)) if ratios else 0.5,
            open_frac=open_frac,
            call_frac=max(open_frac, 1.0 - f),
        )

    # ---- playing them back
    def _cut(self, frac: float) -> float:
        return float(np.quantile(self.combo_values, 1.0 - frac))

    def decide(self, info: MatchInfo, view: RoundView) -> Action:
        rt = self.rates
        if view.auction:
            hi = view.bid_bounds[1] if view.bid_bounds else 0
            b = int(min(rt["beta"] * view.pot, hi))
            self.my_bid_ratio = b / max(view.pot, 1)
            return Bid(b)
        if view.street == 0:
            v = float(self.eq_pf[hand_class(*view.hole[:2])])
            strength = 2 if v >= self._cut(rt["open_frac"]) else 1 if v >= self._cut(rt["call_frac"]) else 0
            step = 3 * self.cfg.big_blind
        else:
            cat = category_of(evaluate(list(view.hole) + list(view.board)))
            pct = share_percentile(cat, category_distribution(view.street, len(view.hole)), self.rng.random())
            strength = 2 if pct >= 1.0 - rt["r_b"] else 1 if pct >= rt["f"] else 0
            step = view.pot // 2
        if strength == 2 and Raise in view.legal:
            lo, hi = view.raise_bounds  # type: ignore[misc]
            return Raise(int(min(max(view.pips[view.opp] + step, lo), hi)))
        if view.continue_cost == 0:
            return Check()
        return Call() if strength >= 1 else Fold()

    def snapshot(self, info: MatchInfo) -> dict:
        return dict(**self.rates, opp_bid_ratio=self.rec["bid_ratio"], my_bid_ratio=self.my_bid_ratio)

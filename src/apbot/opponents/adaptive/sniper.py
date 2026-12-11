"""Sniper: best response to the opponent's bid, predicted from this hand's public features
(docs/adaptive-opponents-tdd.md §4).

``final`` learns its opponent's bids as one marginal distribution. The sniper predicts ``final``'s bid
from public features of this hand (pot, flop texture, recent auction results) with an RLS regression
on log(1 + bid) (learners.RLSBidModel), and best-responds to that conditional distribution.

Payoffs [Derived; the same as strategy TDD §9.1, from the sniper's side], pot P entering the
auction, own bid b, opponent bid x, showdown-only simplification:
    win (b > x): e_W (P + x) - x     lose (b < x): e_L (P + b)     tie: e_T (P + 2b) - b
so, with F_phi the predicted distribution of x,
    EV(b) = int_0^b [e_W (P + x) - x + B] dF_phi(x) + (1 - F_phi(b)) e_L (P + b)
          = (e_W P + B) F(b) + (e_W - 1) E[x 1{x <= b}] + (1 - F(b)) e_L (P + b)        (b > 0),
(B = the implied-odds bonus below; B = 0 is TDD §4's formula),
in closed form through the log-normal CDF and partial expectation (learners.py), vectorized over the
grid: no Monte Carlo inside the auction (TDD §15 budget, < 2 ms). At b = 0 the only way to get the
card is a tie with a 0 bid: EV(0) = F(0) e_T P + (1 - F(0)) e_L P.

Own value of the card. e_W, e_L, e_T against a uniformly random hand (``eval.equity.equity_pair_crn``,
common random numbers), so Delta_s = e_W - e_L is the same quantity ``delta_vs_random`` estimates.

Implied odds [Derived; deviation from TDD §4, see its Appendix A]. TDD §4 asks for the multiplier
"the same way final does", i.e. a break-even bid of mu b*. ``final`` gets there by replacing the
equities (strategy/value_of_info.py: Delta' = mu Delta / (1 - Delta + mu Delta), e_W' = e_L + Delta'),
which makes the winner's payoff e_W' (P + x) - x rise with the price x whenever e_W' > 1: on 5% of
random (hand, flop) spots at mu = 1.8 and 47% at mu = 4.2 (measured, Appendix A). Against ``final``'s
empirical F that is capped at one chip over the largest bid seen; against a continuous F it sends
the best response to the whole stack. Here the extra value is a chip bonus for winning instead:
    win at price x: e_W (P + x) - x + B,   B = (mu - 1) Delta P.
Break-even: e_W (P + b) - b + B = e_L (P + b)  =>  b = mu P Delta / (1 - Delta) = mu b*, the same
break-even bid as ``final``'s, while each extra chip of price still costs 1 - e_W > 0.
mu_s = 1.8 (GTO Wizard's value), so the sniper's only edge over ``final``'s auction logic is the
sharper bid prediction. Formulas are re-derived here, not imported: adversaries don't share code
with ``final`` (TDD §3).

Grid [deviation from TDD §4, see its Appendix A]: 64 points spaced evenly in log(1 + b) on
[0, stack], rounded to integers (duplicates dropped). An evenly spaced 64-point grid on [0, 400] has
6-chip steps, coarser than most bids in limped pots (b* is a few chips at P = 4); in log space every
integer up to about 9 chips is on the grid and the relative step is about 10% above that, which is
the resolution of the bid model itself (sigma is in log units).

Betting is ``MadeHandBot``'s, unchanged (preflop included), so only the auction differs from
``made_hand`` and the auction's effect can be isolated. Cold start: mu_s * b* for the first
``warmup`` auctions.
"""

from __future__ import annotations

import math

import numpy as np

from apbot.core.types import Action, Bid, HandResult, MatchInfo, RoundView
from apbot.eval.equity import equity_pair_crn
from apbot.opponents.adaptive.base import AdaptiveBot
from apbot.opponents.adaptive.features import N_BID_FEATURES, AuctionHistory, bid_features
from apbot.opponents.adaptive.learners import RLSBidModel, lognormal_cdf, lognormal_partial_mean
from apbot.opponents.baselines import MadeHandBot
from apbot.opponents.tracker import ActionEvent

# ---------------------------------------------------------------------- auction math (pure)


def final_style_win_equity(e_w: float, e_l: float, mu: float) -> float:
    """``final``'s transform (strategy/value_of_info.py), re-derived for the tests and the Appendix A
    measurement only: e_W' = e_L + Delta', Delta' / (1 - Delta') = mu Delta / (1 - Delta)."""
    d = min(max(e_w - e_l, 0.0), 0.99)
    return e_l + mu * d / (1.0 - d + mu * d)


def implied_odds_bonus(delta: float, pot: float, mu: float) -> float:
    """B = (mu - 1) Delta P: the chip bonus for winning that makes the break-even bid mu b*."""
    return (mu - 1.0) * min(max(delta, 0.0), 0.99) * pot


def break_even_bid(delta: float, pot: float, mu: float = 1.0) -> float:
    """mu * b*, b* = P Delta / (1 - Delta) (strategy TDD §9.2)."""
    d = min(max(delta, 0.0), 0.99)
    return mu * pot * d / (1.0 - d)


def bid_grid(max_bid: int, n: int) -> np.ndarray:
    """Integers on [0, max_bid], evenly spaced in log(1 + b) (module docstring)."""
    if max_bid <= 0:
        return np.zeros(1, int)
    return np.unique(np.round(np.expm1(np.linspace(0.0, math.log1p(max_bid), n))).astype(int))


def expected_value(
    grid: np.ndarray, pot: float, e_w: float, e_l: float, e_t: float, m: float, s: float, bonus: float = 0.0
) -> np.ndarray:
    """EV of each bid in ``grid`` against log(1 + x) ~ N(m, s^2) (module docstring)."""
    b = np.asarray(grid, float)
    F = lognormal_cdf(b, m, s)
    ev = (e_w * pot + bonus) * F + (e_w - 1.0) * lognormal_partial_mean(b, m, s) + (1.0 - F) * e_l * (pot + b)
    zero = b <= 0
    if zero.any():
        F0 = float(lognormal_cdf(0.0, m, s))
        ev[zero] = F0 * e_t * pot + (1.0 - F0) * e_l * pot
    return ev


# ---------------------------------------------------------------------- the bot


class Sniper(AdaptiveBot):
    def __init__(
        self,
        mu: float = 1.8,
        forget: float = 0.99,
        warmup: int = 30,
        grid: int = 64,
        n_equity: int = 300,
        name: str = "sniper",
    ) -> None:
        self.mu, self.forget, self.warmup, self.grid_n = mu, forget, warmup, grid
        self.n_equity, self.name = n_equity, name

    def on_new_match(self) -> None:
        self.policy = MadeHandBot()
        self.policy.new_match(self.cfg, self.rng)
        self.model = RLSBidModel(N_BID_FEATURES, forget=self.forget, r2_burn_in=self.warmup)
        self.history = AuctionHistory(50)
        self.auction: dict | None = None

    def on_new_hand(self, info: MatchInfo, view: RoundView) -> None:
        self.auction = None

    def observe(self, info: MatchInfo, view: RoundView, events: list[ActionEvent]) -> None:
        if view.auction and self.auction is None:
            self.auction = dict(
                pot=view.pot, phi=bid_features(view.pot, view.board, self.history.opp_won_share)
            )

    # ---- decisions
    def decide(self, info: MatchInfo, view: RoundView) -> Action:
        if view.auction:
            return Bid(self.choose_bid(view))
        return self.policy.act(info, view)

    def card_value(self, view: RoundView) -> tuple[float, float, float, float]:
        """(e_W, e_L, e_T, Delta) against a random hand."""
        eq = equity_pair_crn(view.hole, view.board, None, self.n_equity, self.rng)
        return eq.eq_win, eq.eq_lose, eq.eq_tie, eq.delta

    def best_response(self, view: RoundView, e_w: float, e_l: float, e_t: float) -> tuple[int, float, float]:
        """(argmax bid, predicted mean, sd) under the current bid model, implied odds included."""
        m, s = self.model.predict(self.auction["phi"])  # type: ignore[index]
        grid = bid_grid(view.bid_bounds[1], self.grid_n)  # type: ignore[index]
        bonus = implied_odds_bonus(e_w - e_l, view.pot, self.mu)
        ev = expected_value(grid, view.pot, e_w, e_l, e_t, m, s, bonus)
        return int(grid[int(np.argmax(ev))]), m, s

    def choose_bid(self, view: RoundView) -> int:
        a = self.auction
        assert a is not None
        max_bid = view.bid_bounds[1] if view.bid_bounds else 0
        if max_bid <= 0:
            a.update(bid=0, mode="all_in")
            return 0
        e_w, e_l, e_t, delta = self.card_value(view)
        a["delta"] = delta
        if self.model.n < self.warmup:
            b = int(round(break_even_bid(delta, view.pot, self.mu)))
            a.update(bid=b, mode="cold")
            return b
        b, m, s = self.best_response(view, e_w, e_l, e_t)
        a.update(bid=b, mode="best_response", pred_m=m, pred_s=s)
        return b

    # ---- learning
    def learn(self, info: MatchInfo, result: HandResult, events: list[ActionEvent]) -> None:
        a = self.auction
        if a is None or None in result.bids:
            return
        x, mine = int(result.bids[1 - result.seat]), int(result.bids[result.seat])  # type: ignore[arg-type]
        a["pred_err"] = self.model.update(a["phi"], x)
        a["opp_bid"] = x
        self.history.record(x, mine)

    def snapshot(self, info: MatchInfo) -> dict:
        a = self.auction or {}
        return dict(
            opp_bid=a.get("opp_bid"),
            pot=a.get("pot"),
            bid=a.get("bid"),
            mode=a.get("mode"),
            delta=a.get("delta"),
            pred_m=a.get("pred_m"),
            pred_s=a.get("pred_s"),
            r2=self.model.r2,
            r2_vs_marginal=self.model.r2_vs_marginal,
            sigma=self.model.sigma,
            n_bids=self.model.n,
        )

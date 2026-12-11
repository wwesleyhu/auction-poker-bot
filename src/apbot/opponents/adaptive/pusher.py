"""Price pusher: makes the opponent pay more for the card (docs/adaptive-opponents-tdd.md §5).

Tests ``final``'s A5 anti-push cap (bid <= b* once the share rho of won auctions priced above b*
exceeds rho_0).

Same bid model as the sniper (learners.RLSBidModel, shared through subclassing; each instance learns
its own). With its own value Delta_s = e_W - e_L against a random hand:
* Delta_s >= tau: it wants the card and bids like the sniper (best response to F_phi).
* otherwise it pushes: it bids the q-quantile of the predicted bid [Derived from the log-normal model]
      b_push = F_phi^-1(q) = exp(theta' phi + sigma Phi^-1(q)) - 1,   q = 0.25,
  rounded down to whole chips. ``final`` then wins the card about 1 - q of the time and pays close to
  its own bid, into a pot where the pusher keeps equity e_L; about q of the time the pusher wins a
  card it didn't want (the price of pushing, TDD §5's second term).

Cold start (fewer than ``warmup`` observed bids): mu * b*, as the sniper.

tau [deviation from TDD §5's 0.08, see its Appendix A]. Delta against a random hand on a random flop
has median 0.353 and 5th percentile 0.183; only 0.7% of spots have Delta < 0.08 (3,000 random hands
and flops, 2,000 CRN rollouts each). With tau = 0.08 the pusher would push on fewer than 1% of
auctions. tau = 0.35, about the median, makes it push on about half of them and want the card on the
other half [Heuristic]. Delta counts both sides of the auction (we gain a card AND they don't), so it
is much larger than the one-sided gain of an extra card.
"""

from __future__ import annotations

import math

from apbot.core.types import RoundView
from apbot.opponents.adaptive.learners import lognormal_quantile
from apbot.opponents.adaptive.sniper import Sniper, break_even_bid


class Pusher(Sniper):
    def __init__(
        self,
        tau: float = 0.35,
        q: float = 0.25,
        mu: float = 1.8,
        forget: float = 0.99,
        warmup: int = 30,
        grid: int = 64,
        n_equity: int = 300,
        name: str = "pusher",
    ) -> None:
        super().__init__(mu=mu, forget=forget, warmup=warmup, grid=grid, n_equity=n_equity, name=name)
        self.tau, self.q = tau, q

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
        if delta >= self.tau:
            b, m, s = self.best_response(view, e_w, e_l, e_t)
            a.update(bid=b, mode="best_response", pred_m=m, pred_s=s)
            return b
        m, s = self.model.predict(a["phi"])
        b = min(int(math.floor(lognormal_quantile(self.q, m, s))), max_bid)
        a.update(bid=b, mode="push", pred_m=m, pred_s=s)
        return b

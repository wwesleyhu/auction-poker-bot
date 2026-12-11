"""Counter-c-bet bot: raises over the opponent's postflop bets when they fold to raises often enough
(docs/adaptive-opponents-tdd.md §6).

Tests the README's "we won the card, we folded" leak, A3's c-bet rule and the fold-to-raise part of
``final``'s defense.

Fold estimate [Canonical: Beta-Binomial], one decayed counter (half-life 150 hands, as ``final``'s)
per situation c = (who won the auction, street, size bucket of the opponent's bet):
    phi_c ~ Beta(1 + F_c, 1 + N_c - F_c),
F_c = the opponent's folds to our raises in c, N_c = its decisions facing them. A decision is the
opponent's first action after our raise on that street (fold, call or re-raise), read from
``HandTracker``. Learning uses the action actually sent, so this bot keeps learning inside a
meta-bot when another expert made the raise. Size buckets [Heuristic]: bet / pot before the bet
<= 0.5 "small", <= 1.1 "pot", above that "over".

When a bluff-raise pays [Derived: fold equity]. Facing a bet, with pot ``P_now`` (all chips in, the
bet included) and our street contribution ``p_me``, raising to a total of R risks r = R - p_me. With
zero equity when called (a conservative lower bound):
    EV(raise) - EV(fold) >= phi P_now - (1 - phi) r  > 0   iff   phi > r / (P_now + r).
For the doc's case (we had nothing in, they bet B into P): P_now = P + B, r = R, threshold R / (P + B + R).

Rule. Raise when the 20th percentile of the posterior clears that threshold (a lower-confidence-bound
rule, so a few lucky folds don't trigger it) [Heuristic]. Among the sizes {2.5 B, 3.5 B, all-in}
(B = the opponent's raise-to total this street, clipped into the legal range) that clear it, take
the one maximizing
    phi_hat P_now + (1 - phi_hat) [e_hat P_final - r],   P_final = P_now + r + (R - p_opp),
e_hat = own equity against a random hand from 200 rollouts (``eval.equity.equity``).
Exploration [Heuristic: epsilon-exploration]: while N_c < 10, raise with probability 0.3 in c.
Value-raises: with two pair or better (``MadeHandBot`` strength 2) always raise, at the EV-best size,
so the raising range isn't pure bluffs.

Everything else is ``MadeHandBot`` (preflop, betting, calling); the bid is mu b* with mu = 1.8.
"""

from __future__ import annotations

from collections import defaultdict

from apbot.core.types import Action, Bid, HandResult, MatchInfo, Raise, RoundView
from apbot.eval.equity import equity, equity_pair_crn
from apbot.opponents.adaptive.base import AdaptiveBot
from apbot.opponents.adaptive.learners import BetaCounter
from apbot.opponents.adaptive.sniper import break_even_bid
from apbot.opponents.baselines import MadeHandBot
from apbot.opponents.tracker import ActionEvent

SIZE_EDGES = ((0.5, "small"), (1.1, "pot"))


def size_bucket(bet: int, pot_before_bet: int) -> str:
    f = bet / max(pot_before_bet, 1)
    for edge, label in SIZE_EDGES:
        if f <= edge:
            return label
    return "over"


def auction_winner(view: RoundView) -> str:
    """Who got the card, from the revealed bids: "opp", "me", "tie" (or "none" preflop)."""
    if None in view.bids:
        return "none"
    mine, theirs = view.bids[view.seat], view.bids[view.opp]
    return "opp" if theirs > mine else "me" if mine > theirs else "tie"  # type: ignore[operator]


def situation(view: RoundView) -> tuple[str, int, str]:
    cost = view.continue_cost
    return auction_winner(view), view.street, size_bucket(cost, view.pot - cost)


def raise_ev(phi: float, e: float, view: RoundView, to: int) -> float:
    """phi P_now + (1 - phi)(e P_final - r) relative to folding (module docstring)."""
    me, opp = view.seat, view.opp
    risk = to - view.pips[me]
    final_pot = view.pot + risk + (to - view.pips[opp])
    return phi * view.pot + (1.0 - phi) * (e * final_pot - risk)


def break_even_fold_rate(view: RoundView, to: int) -> float:
    risk = to - view.pips[view.seat]
    return risk / (view.pot + risk)


class CounterCbet(AdaptiveBot):
    def __init__(
        self,
        sizes=(2.5, 3.5, None),
        lcb_q: float = 0.2,
        explore: float = 0.3,
        n_explore: int = 10,
        halflife: float = 150.0,
        mu: float = 1.8,
        n_equity: int = 200,
        name: str = "counter_cbet",
    ) -> None:
        self.sizes, self.lcb_q, self.explore, self.n_explore = tuple(sizes), lcb_q, explore, n_explore
        self.halflife, self.mu, self.n_equity, self.name = halflife, mu, n_equity, name

    def on_new_match(self) -> None:
        self.policy = MadeHandBot()
        self.policy.new_match(self.cfg, self.rng)
        self.cells: dict[tuple, BetaCounter] = defaultdict(lambda: BetaCounter(self.halflife))
        self.pending: tuple | None = None  # (situation, street) of our raise awaiting a response

    def on_new_hand(self, info: MatchInfo, view: RoundView) -> None:
        self.pending = None
        self.h = dict(
            spots=0, raises=0, reason=None, raised_over_bet=False, cell=None, response=None, opp_won_card=None
        )

    # ---- observation and learning
    def _responses(self, events: list[ActionEvent]) -> None:
        for e in events:
            if self.pending is not None and e.street == self.pending[1]:
                cell = self.pending[0]
                self.cells[cell].observe(e.kind == "fold")
                self.h["response"] = e.kind
                self.pending = None

    def observe(self, info: MatchInfo, view: RoundView, events: list[ActionEvent]) -> None:
        self._responses(events)
        if view.street > 0 and not view.auction and self.h["opp_won_card"] is None:
            self.h["opp_won_card"] = auction_winner(view) == "opp"

    def on_own_action(self, view: RoundView, action: Action) -> None:
        if view.street > 0 and not view.auction and isinstance(action, Raise) and view.continue_cost > 0:
            cell = situation(view)
            self.pending = (cell, view.street)
            self.h.update(raised_over_bet=True, cell="/".join(map(str, cell)))

    def learn(self, info: MatchInfo, result: HandResult, events: list[ActionEvent]) -> None:
        self._responses(events)
        if self.h["opp_won_card"] is None and None not in result.bids:
            self.h["opp_won_card"] = result.bids[1 - result.seat] > result.bids[result.seat]  # type: ignore[operator]
        for c in self.cells.values():
            c.decay()

    # ---- decisions
    def decide(self, info: MatchInfo, view: RoundView) -> Action:
        if view.auction:
            hi = view.bid_bounds[1] if view.bid_bounds else 0
            if hi <= 0:
                return Bid(0)
            eq = equity_pair_crn(view.hole, view.board, None, 300, self.rng)
            return Bid(int(round(break_even_bid(eq.delta, view.pot, self.mu))))
        if view.street == 0 or view.continue_cost == 0 or Raise not in view.legal:
            return self.policy.act(info, view)
        self.h["spots"] += 1
        raised = self._raise(view)
        if raised is None:
            return self.policy.act(info, view)
        self.h["raises"] += 1
        return raised

    def candidate_sizes(self, view: RoundView) -> list[int]:
        lo, hi = view.raise_bounds  # type: ignore[misc]
        b = view.pips[view.opp]
        out = {hi if m is None else int(min(max(round(m * b), lo), hi)) for m in self.sizes}
        return sorted(out)

    def _raise(self, view: RoundView) -> Raise | None:
        cell = self.cells[situation(view)]
        phi_hat, lcb = cell.mean, cell.quantile(self.lcb_q)
        sizes = self.candidate_sizes(view)
        strength, _ = self.policy._strength(view)
        if strength >= 2:
            reason, pool = "value", sizes
        elif cell.n < self.n_explore and self.rng.random() < self.explore:
            reason, pool = "explore", sizes
        else:
            pool = [r for r in sizes if lcb > break_even_fold_rate(view, r)]
            reason = "bluff"
            if not pool:
                return None
        e_hat = equity(view.hole, view.board, None, self.n_equity, self.rng, opp_n_hole=view.opp_n_hole)[0]
        best = max(pool, key=lambda r: raise_ev(phi_hat, e_hat, view, r))
        self.h["reason"] = reason
        return Raise(best)

    def snapshot(self, info: MatchInfo) -> dict:
        n = sum(c.n for c in self.cells.values())
        f = sum(c.events for c in self.cells.values())
        return dict(**self.h, fold_rate_pooled=(1 + f) / (2 + n), n_responses=n)

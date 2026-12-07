"""Value of the auction card (strategy TDD §9.1-9.2, §9.7).

Payoffs [Derived from the rules] with P the pot entering the auction (earlier contributions sunk),
b my bid, x the opponent's, and the showdown-only simplification (no betting after the auction):

    EV(b, x) = e_W (P + x) - x        if b > x   (I pay their bid into the pot)
             = e_L (P + b)            if b < x   (they pay MY bid into the pot)
             = e_T (P + 2b) - b       if b = x   (both pay)

Break-even bid [Derived]: e_W (P + b*) - b* = e_L (P + b*)  =>  b* = P Delta / (1 - Delta), Delta = e_W - e_L.
Truthful bidding is not dominant here (unlike Vickrey 1961): the losing payoff e_L (P + b) depends
on my own bid, because my bid is the winner's price and that price goes into a pot I still own e_L
of. ``mu`` (>= 1) stands in for implied odds after the auction [Heuristic]; GTO Wizard's 2024 bot
found a 1.8x multiplier on its equity-based bid best among 0.5-2.5 (mitpoker-2024 README).

mu-consistent card value [Derived; fixes an inconsistency in TDD §9.2-9.6]: the TDD multiplies b* by
mu but maximizes the §9.3 EV with the raw e_W, so the best response values the card at mu = 1 while
the anti-push cap compares against mu * b*. ``with_implied_odds`` replaces Delta by
    Delta' = mu Delta / (1 - Delta + mu Delta),   e_W' = e_L + Delta',
the unique Delta' with Delta' / (1 - Delta') = mu Delta / (1 - Delta), so that b*(Delta') = mu b*(Delta)
and every auction rule (b*, b_opt, the cap) uses one valuation. e_W' is a value per pot chip, not a
probability, and can exceed 1; the EV formula is linear in it, so nothing else changes.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from apbot.eval.equity import AuctionEquities, RangeLike, delta_vs_random, equity_pair_crn


def auction_equities(hole, board, opp: RangeLike | None, n: int, rng: np.random.Generator) -> AuctionEquities:
    """e_W, e_L, e_T vs. the (conditioned) opponent range, on common random numbers (§6)."""
    return equity_pair_crn(hole, board, opp, n, rng)


def with_implied_odds(eq: AuctionEquities, mu: float) -> AuctionEquities:
    """Equities whose break-even bid is mu times the raw one (see module docstring)."""
    d = min(max(eq.delta, 0.0), 0.99)
    d_adj = mu * d / (1.0 - d + mu * d)
    return replace(eq, eq_win=eq.eq_lose + d_adj)


def b_star(eq: AuctionEquities, pot: float, mu: float = 1.0) -> float:
    d = min(max(eq.delta, 0.0), 0.99)
    return mu * pot * d / (1.0 - d)


def opp_b_star(combos: np.ndarray, board, pot: float, m: int, rng: np.random.Generator) -> np.ndarray:
    """b*_o(h): the break-even bid the opponent would have with each combo, valuing its hand against
    a random hand (it can't see ours), m CRN rollouts per combo (§9.7 cost-saving approximation)."""
    d = np.clip(delta_vs_random(combos, board, m, rng), 0.0, 0.99)
    return pot * d / (1.0 - d)

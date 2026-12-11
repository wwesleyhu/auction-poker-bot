"""Choosing the bid (strategy TDD §9.3-9.6).

Best response [Derived]: with the opponent's bid X ~ F (density f), ignoring ties,
    EV(b) = int_0^b [e_W (P + x) - x] dF(x) + (1 - F(b)) e_L (P + b)
    dEV/db = f(b) [Delta (P + b) - b] + (1 - F(b)) e_L.
At b = b* the first term is 0 and the second positive, so b_opt > b* whenever 1 - F(b*) > 0: raise
the price an overbidder pays. The argmax is taken by grid search over every integer bid 0..stack
with the empirical F (ties included exactly), not from the first-order condition. The b_opt > b*
result assumes no ties; with integer bids, landing exactly on an opponent's bid ties, and the tie
payoff e_T (P + 2b) - b can be worse than losing, so the argmax can sit a chip or two below b* just
under a cluster of opponent bids (tests/test_bidding.py checks both regimes).

Anti-push [Derived from §9.3]: winning at any price x in (b*, b] is worse than losing (e_W (P + x) - x
< e_L (P + x) iff x > b*). If recent won auctions were mostly priced above b*, cap the bid at b*.

Noise [Heuristic, signaling]: b <- round(b (1 + eps)), eps ~ U[-eta, eta], so the bid leaks less
about the hand; optional binning to {0, .05, .1, .2, .4, .8} x P first.

EV-aware noise [Heuristic; deviation from TDD §9.5, see Appendix A]: when F is confident the noise
is drawn only among the bids in [b (1 - eta), b (1 + eta)] whose EV under F is within
``tol`` x P of the best bid's EV. Plain noise after a best response is costly exactly when F has
atoms: against a fixed bidder the best response sits one chip under their bid, and +eta pushes it
over, winning the card at a price above its value. Restricting the draw to near-optimal bids keeps
the randomization (the leak test measures whether it still hides the hand) without that cost.
tol = 0.1 P: EV is never flat in b (when we lose, EV = e_L (P + b) rises e_L per chip), so a tiny
tolerance removes all noise; 0.1 P allows a few chips of slope cost but excludes crossing a heavy
atom, which costs tens of chips.
"""

from __future__ import annotations

import numpy as np

from apbot.eval.equity import AuctionEquities

BIN_FRACTIONS = np.array([0.0, 0.05, 0.1, 0.2, 0.4, 0.8])


def expected_value(b: float | np.ndarray, x: np.ndarray, eq: AuctionEquities, pot: float,
                   probs: np.ndarray | None = None) -> np.ndarray | float:
    """EV of bid(s) ``b`` against opponent bid atoms ``x`` (weights ``probs``, default uniform)."""
    b_arr = np.atleast_1d(np.asarray(b, float))[:, None]
    x = np.asarray(x, float)[None, :]
    win = eq.eq_win * (pot + x) - x
    lose = eq.eq_lose * (pot + b_arr)
    tie = eq.eq_tie * (pot + 2 * b_arr) - b_arr
    ev = np.where(b_arr > x, win, np.where(b_arr < x, lose, tie))
    p = np.full(x.shape[1], 1.0 / x.shape[1]) if probs is None else np.asarray(probs, float) / np.sum(probs)
    out = ev @ p
    return float(out[0]) if np.ndim(b) == 0 else out


def bid_opt(eq: AuctionEquities, pot: float, opp_bids: np.ndarray, max_bid: int,
            probs: np.ndarray | None = None) -> int:
    """argmax over integer bids 0..max_bid of the expected value vs. the bid distribution."""
    grid = np.arange(max_bid + 1)
    ev = expected_value(grid, opp_bids, eq, pot, probs)
    return int(grid[int(np.argmax(ev))])


def add_noise(b: float, eta: float, rng: np.random.Generator) -> float:
    return b * (1.0 + rng.uniform(-eta, eta))


def ev_aware_noise(b: float, eta: float, rng: np.random.Generator, eq: AuctionEquities, pot: float,
                   opp_bids: np.ndarray, max_bid: int, probs: np.ndarray | None = None,
                   tol: float = 0.10) -> int:
    """A uniform draw from the integer bids within +-eta of b whose EV is within tol*pot of the best.

    Guard: ``bin_bid`` rounds a bid in (0.6 P, 0.64 P] up to the 0.8 P level; when max_bid < 0.64 P
    the whole +-eta window lies above the legal ceiling (lo = floor(0.64 P) > hi = max_bid; e.g. pot
    100, max_bid 62, bid 61 -> 80 -> [64, 62]) and the grid is empty. Return max_bid, as clip_legal
    would. Without binning b <= max_bid here (bid_opt searches 0..max_bid), so this never fires.
    """
    lo, hi = max(0, int(np.floor(b * (1 - eta)))), min(max_bid, int(np.ceil(b * (1 + eta))))
    if lo > hi:  # bid_binning pushed b above max_bid; clip_legal will enforce it anyway
        return max_bid
    grid = np.arange(lo, hi + 1)
    ev = np.atleast_1d(expected_value(grid, opp_bids, eq, pot, probs))
    ok = grid[ev >= ev.max() - tol * pot]
    return int(rng.choice(ok))


def bin_bid(b: float, pot: float) -> float:
    levels = BIN_FRACTIONS * pot
    return float(levels[int(np.argmin(np.abs(levels - b)))])


def clip_legal(b: float, bounds: tuple[int, int] | None) -> int:
    lo, hi = bounds if bounds is not None else (0, 0)
    return int(min(max(round(b), lo), hi))

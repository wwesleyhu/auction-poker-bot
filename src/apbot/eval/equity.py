"""Monte Carlo equity (strategy TDD §6).

Definitions [Canonical]
-----------------------
Equity e = E[1{win} + 1/2 * 1{tie}] over the opponent's hand (drawn from a weighted range) and the
unseen board cards. The estimator is the sample mean of n i.i.d. rollouts with standard error
sqrt(e(1-e)/n) <= 1/(2 sqrt(n)).

Auction equities with common random numbers (CRN)
-------------------------------------------------
For the auction we need e_W (I win the extra card), e_L (the opponent wins it) and e_T (both get one).
Each rollout samples ONE (opponent hand, turn, river, my candidate card c_h, their candidate card c_o)
and scores all three scenarios on it. Var(e_W - e_L) = Var(e_W) + Var(e_L) - 2 Cov(e_W, e_L), and the
shared sample makes the covariance large, so Delta = e_W - e_L is estimated far more precisely than
with independent runs (tests/test_equity.py measures the ratio). SE(Delta) comes from the sample
variance of the per-rollout differences.

Pointwise, getting an extra card can only help you and the opponent's extra card can only hurt you
(best 5 of a superset), so X_W >= X_L on every rollout: Delta >= 0 always.

The 3rd hole card in the real game is ``deck[51]`` (RULES.md §5), which is uniformly random among
the cards a player can't see, so sampling it uniformly from unseen cards is exact.

Implementation: all sampling and scoring run inside one numba kernel per call. Unseen cards are drawn
by rejection from 0..51 against a ``used`` mask (cheap: at most 9 of 52 cards are ever used).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numba import njit

from apbot.core.combos import COMBOS
from apbot.eval.hand_eval import eval_cards


class RangeLike(Protocol):
    """A weighted set of opponent hole-card combos (opponents/range.py implements it)."""

    combos: np.ndarray  # (K, 2) int8
    w: np.ndarray  # (K,) nonnegative


@dataclass(frozen=True)
class EquityResult:
    win: float
    tie: float
    n: int

    @property
    def equity(self) -> float:
        """Win + half of ties (heads-up pot share)."""
        return self.win + 0.5 * self.tie

    @property
    def stderr(self) -> float:
        p = self.equity
        return float(np.sqrt(max(p * (1 - p), 1e-12) / max(self.n, 1)))


@dataclass(frozen=True)
class EquitySamples:
    """Per-rollout outcomes (1 / 0.5 / 0) and the index of the opponent combo used in each."""

    x: np.ndarray
    idx: np.ndarray

    @property
    def result(self) -> EquityResult:
        return EquityResult(float(np.mean(self.x == 1.0)), float(np.mean(self.x == 0.5)), len(self.x))


@dataclass(frozen=True)
class AuctionEquities:
    eq_win: float  # me 3 cards vs. opponent 2
    eq_lose: float  # me 2 vs. opponent 3
    eq_tie: float  # 3 vs. 3
    n: int
    se_delta: float = float("nan")

    @property
    def delta(self) -> float:
        return self.eq_win - self.eq_lose


# ---------------------------------------------------------------------- kernels


@njit(cache=True, inline="always")
def _draw(used: np.ndarray) -> int:
    while True:
        c = np.random.randint(0, 52)
        if not used[c]:
            used[c] = True
            return c


@njit(cache=True, inline="always")
def _pick(cdf: np.ndarray) -> int:
    k = np.searchsorted(cdf, np.random.random() * cdf[-1], side="right")
    return min(k, len(cdf) - 1)


@njit(cache=True, inline="always")
def _score(a: int, b: int) -> float:
    if a > b:
        return 1.0
    if a == b:
        return 0.5
    return 0.0


@njit(cache=True)
def _rollouts(hero, board, combos, cdf, base_used, n, hero_extra, opp_extra, crn, seed):
    """crn=0: one outcome per rollout in ``xw`` (hero +hero_extra random cards vs. opponent
    +opp_extra). crn=1: hero has 2 cards; fills xw/xl/xt for win/lose/tie of the auction card."""
    np.random.seed(seed)
    nh, nb = len(hero), len(board)
    xw = np.empty(n)
    xl = np.zeros(n)
    xt = np.zeros(n)
    idx = np.empty(n, np.int32)
    h = np.empty(8, np.int8)
    o = np.empty(8, np.int8)
    full = np.empty(5, np.int8)
    for i in range(n):
        used = base_used.copy()
        k = _pick(cdf)
        idx[i] = k
        a, b = combos[k, 0], combos[k, 1]
        used[a] = True
        used[b] = True
        for j in range(nb):
            full[j] = board[j]
        for j in range(nb, 5):
            full[j] = _draw(used)
        for j in range(nh):
            h[j] = hero[j]
        o[0] = a
        o[1] = b
        if crn:
            # The extra card goes LAST, so the 2-card hand is a prefix of the 3-card buffer.
            for j in range(5):
                h[nh + j] = full[j]
                o[2 + j] = full[j]
            h[nh + 5] = _draw(used)
            o[7] = _draw(used)
            hero2 = eval_cards(h, nh + 5)
            hero3 = eval_cards(h, nh + 6)
            opp2 = eval_cards(o, 7)
            opp3 = eval_cards(o, 8)
            xw[i] = _score(hero3, opp2)
            xl[i] = _score(hero2, opp3)
            xt[i] = _score(hero3, opp3)
        else:
            m = nh
            for _ in range(hero_extra):
                h[m] = _draw(used)
                m += 1
            q = 2
            for _ in range(opp_extra):
                o[q] = _draw(used)
                q += 1
            for j in range(5):
                h[m + j] = full[j]
                o[q + j] = full[j]
            xw[i] = _score(eval_cards(h, m + 5), eval_cards(o, q + 5))
    return xw, xl, xt, idx


@njit(cache=True)
def _delta_vs_random(combos, board, m, seed):
    """For each 2-card combo: mean over m CRN rollouts of X_W - X_L against a uniformly random
    2-card opponent (the opponent's view: our cards are unknown to them)."""
    np.random.seed(seed)
    nb = len(board)
    out = np.empty(len(combos))
    base = np.zeros(52, np.bool_)
    for j in range(nb):
        base[board[j]] = True
    h = np.empty(8, np.int8)
    v = np.empty(8, np.int8)
    full = np.empty(5, np.int8)
    for k in range(len(combos)):
        a, b = combos[k, 0], combos[k, 1]
        acc = 0.0
        for _ in range(m):
            used = base.copy()
            used[a] = True
            used[b] = True
            v[0] = _draw(used)
            v[1] = _draw(used)
            for j in range(nb):
                full[j] = board[j]
            for j in range(nb, 5):
                full[j] = _draw(used)
            h[0] = a
            h[1] = b
            for j in range(5):  # extra card last: the 2-card hand is the 7-card prefix
                h[2 + j] = full[j]
                v[2 + j] = full[j]
            h[7] = _draw(used)
            v[7] = _draw(used)
            win = _score(eval_cards(h, 8), eval_cards(v, 7))
            lose = _score(eval_cards(h, 7), eval_cards(v, 8))
            acc += win - lose
        out[k] = acc / m
    return out


# ---------------------------------------------------------------------- Python API


def _as_cards(cards: Sequence[int] | np.ndarray) -> np.ndarray:
    return np.asarray([int(c) for c in cards], dtype=np.int8)


def _seed(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 2**31 - 1))


def _prepare(hero, board, opp: RangeLike | None, dead):
    hero_a, board_a = _as_cards(hero), _as_cards(board)
    known = [*hero_a.tolist(), *board_a.tolist(), *(int(c) for c in dead)]
    if len(set(known)) != len(known):
        raise ValueError(f"duplicate known cards: {known}")
    used = np.zeros(52, np.bool_)
    used[known] = True
    if opp is None:
        combos, w = COMBOS, np.ones(len(COMBOS))
    else:
        combos, w = np.asarray(opp.combos, np.int8), np.asarray(opp.w, float)
    w = np.where(used[combos[:, 0]] | used[combos[:, 1]], 0.0, w)
    total = w.sum()
    if not total > 0:
        raise ValueError("opponent range has no weight on combos consistent with the known cards")
    return hero_a, board_a, combos, np.cumsum(w), used


def equity_samples(hero, board, opp: RangeLike | None, n: int, rng: np.random.Generator, *,
                   opp_n_hole: int = 2, hero_extra: int = 0, dead: Sequence[int] = ()) -> EquitySamples:
    """Per-rollout outcomes. ``opp_n_hole=3`` gives the opponent a random unseen third card (they won
    or tied the auction); ``hero_extra=1`` gives the hero a random extra card (used only to build
    the independent-rollout comparison for the CRN test)."""
    hero_a, board_a, combos, cdf, used = _prepare(hero, board, opp, dead)
    if len(hero_a) + hero_extra > 3 or opp_n_hole not in (2, 3):
        raise ValueError("at most 3 hole cards per player")
    xw, _, _, idx = _rollouts(hero_a, board_a, combos, cdf, used, int(n), hero_extra, opp_n_hole - 2, 0,
                              _seed(rng))
    return EquitySamples(xw, idx)


def equity(hero, board, opp: RangeLike | None, n: int, rng: np.random.Generator, *,
           opp_n_hole: int = 2, dead: Sequence[int] = ()) -> tuple[float, float]:
    """(equity estimate, standard error). Hero may hold 2 or 3 cards (TDD §6 interface)."""
    x = equity_samples(hero, board, opp, n, rng, opp_n_hole=opp_n_hole, dead=dead).x
    e = float(x.mean())
    return e, float(np.sqrt(max(e * (1 - e), 1e-12) / len(x)))


def equity_pair_crn(hero, board, opp: RangeLike | None, n: int, rng: np.random.Generator, *,
                    dead: Sequence[int] = ()) -> AuctionEquities:
    """e_W, e_L, e_T and SE(e_W - e_L) from shared rollouts (TDD §6). Hero holds 2 cards."""
    hero_a, board_a, combos, cdf, used = _prepare(hero, board, opp, dead)
    if len(hero_a) != 2:
        raise ValueError("auction equities are computed before the auction: hero must hold 2 cards")
    xw, xl, xt, _ = _rollouts(hero_a, board_a, combos, cdf, used, int(n), 0, 0, 1, _seed(rng))
    d = xw - xl
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    return AuctionEquities(float(xw.mean()), float(xl.mean()), float(xt.mean()), int(n), se)


def delta_vs_random(combos: np.ndarray, board: Sequence[int], m: int, rng: np.random.Generator) -> np.ndarray:
    """Delta = e_W - e_L for each 2-card combo against a random hand, m CRN rollouts each (TDD §9.7)."""
    return _delta_vs_random(np.asarray(combos, np.int8), _as_cards(board), int(m), _seed(rng))


def holdem_equity(hero: Sequence[int], board: Sequence[int], villain_range: Sequence[tuple[int, ...]] | None,
                  n_rollouts: int, rng: np.random.Generator, dead: Sequence[int] = (),
                  villain_n_hole: int = 2) -> EquityResult:
    """Equity vs. a list of explicit 2-card villain hands (uniform), or any hand if None."""
    opp = None
    if villain_range is not None:
        combos = np.array([sorted(int(c) for c in v) for v in villain_range], np.int8)
        opp = _ExplicitRange(combos, np.ones(len(combos)))
    return equity_samples(hero, board, opp, n_rollouts, rng, opp_n_hole=villain_n_hole, dead=dead).result


@dataclass(frozen=True)
class _ExplicitRange:
    combos: np.ndarray
    w: np.ndarray


def sample_without_replacement(pool: np.ndarray, k: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, k) int8 array; each row is k distinct cards from ``pool`` (argpartition on random keys)."""
    if k > len(pool):
        raise ValueError(f"cannot draw {k} from {len(pool)} cards")
    if k == 0:
        return np.empty((n, 0), np.int8)
    keys = rng.random((n, len(pool)))
    idx = np.argpartition(keys, k - 1, axis=1)[:, :k]
    return np.asarray(pool, np.int8)[idx]


def board_ranks(combos: np.ndarray, board: Sequence[int]) -> np.ndarray:
    """Made-hand value of each combo on a 3..5 card board (higher is better)."""
    return _board_ranks(np.asarray(combos, np.int8), _as_cards(board))


@njit(cache=True)
def _board_ranks(combos, board):
    nb = len(board)
    out = np.empty(len(combos), np.int64)
    h = np.empty(8, np.int8)
    for j in range(nb):
        h[combos.shape[1] + j] = board[j]
    for k in range(len(combos)):
        for j in range(combos.shape[1]):
            h[j] = combos[k, j]
        out[k] = eval_cards(h, combos.shape[1] + nb)
    return out

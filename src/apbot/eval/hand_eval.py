"""Hand evaluation for 5..8 cards (2 or 3 hole cards + up to 5 board cards).

Encoding
--------
``evaluate(cards)`` returns ``category << 20 | n1 << 16 | n2 << 12 | n3 << 8 | n4 << 4 | n5`` where
``n1..n5`` are the tie-break ranks (0 = deuce .. 12 = ace), most significant first, and unused
nibbles are 0. Higher is better; equal means a split. The tie-break nibbles per category:

==============  =====================================================
category        nibbles
==============  =====================================================
straight flush  top card of the straight (wheel A-5 = 3, i.e. the five)
quads           quad rank, kicker
full house      trips rank, pair rank
flush           five flush ranks, descending
straight        top card (wheel = 3)
trips           trips rank, two kickers
two pair        high pair, low pair, kicker
pair            pair rank, three kickers
high card       five ranks, descending
==============  =====================================================

The value depends only on the best five-card hand, so ``evaluate(7 cards)`` equals the max of
``evaluate5`` over the 21 five-card subsets (tests/test_hand_eval.py checks this on 10^5 random
7- and 8-card hands, and against eval7, the official engine's evaluator).

Algorithm: one pass builds a 13-entry rank histogram and four 13-bit suit masks; categories are then
read off the histogram and masks, best first. There is no subset enumeration, so 8-card hands cost
about the same as 5-card hands. With 8 cards at most one suit can hold 5+ cards (two would need 10).

``rank5`` / ``best_rank`` give the same ordering compressed to 1..7462 (the number of distinct
five-card hand values, verified by enumeration in the tests), as the strategy TDD §5 specifies.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum
from functools import cache
from itertools import combinations

import numpy as np
from numba import njit, prange


class Category(IntEnum):
    HIGH_CARD = 0
    PAIR = 1
    TWO_PAIR = 2
    TRIPS = 3
    STRAIGHT = 4
    FLUSH = 5
    FULL_HOUSE = 6
    QUADS = 7
    STRAIGHT_FLUSH = 8


def category_of(rank: int) -> int:
    """Category stored in the top bits of a rank (see module docstring)."""
    return rank >> 20


# ---------------------------------------------------------------------- numba kernels


@njit(cache=True, inline="always")
def _popcount13(m: int) -> int:
    c = 0
    while m:
        m &= m - 1
        c += 1
    return c


@njit(cache=True, inline="always")
def _straight_top(mask: int) -> int:
    """Rank of the top card of the best straight in a 13-bit rank mask, or -1. Wheel -> 3."""
    for top in range(12, 3, -1):
        if (mask >> (top - 4)) & 0x1F == 0x1F:
            return top
    if mask & 0x100F == 0x100F:  # A, 5, 4, 3, 2
        return 3
    return -1


@njit(cache=True)
def eval_cards(cards: np.ndarray, n: int) -> int:
    """Rank of the best five-card hand among ``cards[:n]`` (5 <= n <= 8). Core kernel."""
    counts = np.zeros(13, np.int64)
    suit_masks = np.zeros(4, np.int64)
    rank_mask = 0
    for i in range(n):
        c = cards[i]
        r = c >> 2
        counts[r] += 1
        suit_masks[c & 3] |= 1 << r
        rank_mask |= 1 << r

    flush_mask = 0
    for s in range(4):
        if _popcount13(suit_masks[s]) >= 5:
            flush_mask = suit_masks[s]
    if flush_mask:
        top = _straight_top(flush_mask)
        if top >= 0:
            return (8 << 20) | (top << 16)

    quad = -1
    trips0 = -1
    trips1 = -1
    pair0 = -1
    pair1 = -1
    pair2 = -1
    for r in range(12, -1, -1):
        k = counts[r]
        if k == 4:
            if quad < 0:
                quad = r
        elif k == 3:
            if trips0 < 0:
                trips0 = r
            elif trips1 < 0:
                trips1 = r
        elif k == 2:
            if pair0 < 0:
                pair0 = r
            elif pair1 < 0:
                pair1 = r
            elif pair2 < 0:
                pair2 = r

    if quad >= 0:
        for r in range(12, -1, -1):
            if r != quad and counts[r] > 0:
                return (7 << 20) | (quad << 16) | (r << 12)
        return (7 << 20) | (quad << 16)  # unreachable for n >= 5

    if trips0 >= 0 and (trips1 >= 0 or pair0 >= 0):
        p = trips1 if trips1 > pair0 else pair0
        return (6 << 20) | (trips0 << 16) | (p << 12)

    if flush_mask:
        v = 5 << 20
        shift = 16
        for r in range(12, -1, -1):
            if (flush_mask >> r) & 1:
                v |= r << shift
                shift -= 4
                if shift < 0:
                    break
        return v

    top = _straight_top(rank_mask)
    if top >= 0:
        return (4 << 20) | (top << 16)

    if trips0 >= 0:
        v = (3 << 20) | (trips0 << 16)
        shift = 12
        for r in range(12, -1, -1):
            if r != trips0 and counts[r] > 0:
                v |= r << shift
                shift -= 4
                if shift < 8:
                    break
        return v

    if pair1 >= 0:
        v = (2 << 20) | (pair0 << 16) | (pair1 << 12)
        for r in range(12, -1, -1):
            if r != pair0 and r != pair1 and counts[r] > 0:  # a third pair can be the kicker
                return v | (r << 8)
        return v

    if pair0 >= 0:
        v = (1 << 20) | (pair0 << 16)
        shift = 12
        for r in range(12, -1, -1):
            if r != pair0 and counts[r] > 0:
                v |= r << shift
                shift -= 4
                if shift < 4:
                    break
        return v

    v = 0
    shift = 16
    for r in range(12, -1, -1):
        if counts[r] > 0:
            v |= r << shift
            shift -= 4
            if shift < 0:
                break
    return v


@njit(cache=True, parallel=True)
def _eval_rows(hands: np.ndarray) -> np.ndarray:
    n_rows, n_cards = hands.shape
    out = np.empty(n_rows, np.int64)
    for i in prange(n_rows):
        out[i] = eval_cards(hands[i], n_cards)
    return out


@njit(cache=True)
def _all_five_card_values() -> np.ndarray:
    """Values of all C(52,5) = 2,598,960 five-card hands, in lexicographic combination order."""
    out = np.empty(2598960, np.int64)
    cards = np.empty(5, np.int8)
    k = 0
    for a in range(48):
        for b in range(a + 1, 49):
            for c in range(b + 1, 50):
                for d in range(c + 1, 51):
                    for e in range(d + 1, 52):
                        cards[0] = a
                        cards[1] = b
                        cards[2] = c
                        cards[3] = d
                        cards[4] = e
                        out[k] = eval_cards(cards, 5)
                        k += 1
    return out


# ---------------------------------------------------------------------- Python API


def _as_array(cards: Sequence[int] | np.ndarray) -> np.ndarray:
    return np.asarray(cards, dtype=np.int8)


def evaluate5(cards: Sequence[int] | np.ndarray) -> int:
    """Rank of exactly 5 cards. Higher is better."""
    a = _as_array(cards)
    if a.shape != (5,):
        raise ValueError(f"evaluate5 needs exactly 5 cards, got {a.shape}")
    return int(eval_cards(a, 5))


def evaluate(cards: Sequence[int] | np.ndarray) -> int:
    """Rank of the best 5-card hand out of 5..8 distinct cards."""
    a = _as_array(cards)
    if not 5 <= len(a) <= 8:
        raise ValueError(f"evaluate needs 5..8 cards, got {len(a)}")
    return int(eval_cards(a, len(a)))


def evaluate_batch(hands: np.ndarray) -> np.ndarray:
    """``evaluate`` over an (n_hands, n_cards) array, 5 <= n_cards <= 8 -> int64 ranks."""
    a = np.ascontiguousarray(hands, dtype=np.int8)
    if a.ndim != 2 or not 5 <= a.shape[1] <= 8:
        raise ValueError(f"evaluate_batch needs shape (n, 5..8), got {a.shape}")
    return _eval_rows(a)


def evaluate_brute_force(cards: Sequence[int] | np.ndarray) -> int:
    """Reference implementation: max of ``evaluate5`` over all five-card subsets. Tests only."""
    return max(evaluate5(c) for c in combinations([int(x) for x in cards], 5))


@cache
def distinct_values() -> np.ndarray:
    """Sorted distinct five-card hand values (7462 of them)."""
    return np.unique(_all_five_card_values())


def rank5(cards: Sequence[int] | np.ndarray) -> int:
    """Strength of exactly 5 cards on the 1..7462 scale (TDD §5)."""
    return int(np.searchsorted(distinct_values(), evaluate5(cards))) + 1


def best_rank(cards: Sequence[int] | np.ndarray) -> int:
    """Strength of the best five of 5..8 cards on the 1..7462 scale (TDD §5)."""
    return int(np.searchsorted(distinct_values(), evaluate(cards))) + 1


def warm_up() -> None:
    """Compile (or load from the on-disk numba cache) before the first timed decision."""
    evaluate(np.arange(7))
    evaluate_batch(np.arange(16, dtype=np.int8).reshape(2, 8))

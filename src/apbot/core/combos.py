"""Two-card combinations and the 169 preflop hand classes.

* ``COMBOS``: all C(52,2) = 1326 hole-card pairs as a (1326, 2) int8 array, low card first.
  Ranges (opponents/range.py) are weight vectors over this index.
* Hand classes: the 169 strategically distinct preflop hands (13 pairs, 78 suited, 78 offsuit).
  Class ids are cells of the usual 13x13 grid: ``13 * a + b`` where, with ``hi >= lo`` the two
  ranks, a pair is ``(r, r)``, a suited hand is ``(hi, lo)`` (below the diagonal) and an offsuit
  hand is ``(lo, hi)`` (above it). The combo counts are 6 / 4 / 12 per pair / suited / offsuit class.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from apbot.core.cards import RANKS

COMBOS: np.ndarray = np.array([(a, b) for a in range(52) for b in range(a + 1, 52)], dtype=np.int8)
N_COMBOS = len(COMBOS)  # 1326

COMBO_INDEX: np.ndarray = np.full((52, 52), -1, dtype=np.int32)
COMBO_INDEX[COMBOS[:, 0], COMBOS[:, 1]] = np.arange(N_COMBOS)
COMBO_INDEX[COMBOS[:, 1], COMBOS[:, 0]] = np.arange(N_COMBOS)

N_CLASSES = 169


def hand_class(c1: int, c2: int) -> int:
    r1, r2 = c1 >> 2, c2 >> 2
    hi, lo = max(r1, r2), min(r1, r2)
    if r1 == r2:
        return 13 * hi + hi
    if (c1 & 3) == (c2 & 3):
        return 13 * hi + lo
    return 13 * lo + hi


CLASS_OF_COMBO: np.ndarray = np.array([hand_class(int(a), int(b)) for a, b in COMBOS], dtype=np.int16)
COMBOS_PER_CLASS: np.ndarray = np.bincount(CLASS_OF_COMBO, minlength=N_CLASSES)


def class_name(cls: int) -> str:
    a, b = divmod(cls, 13)
    if a == b:
        return RANKS[a] * 2
    if a > b:
        return RANKS[a] + RANKS[b] + "s"
    return RANKS[b] + RANKS[a] + "o"


def combo_index(c1: int, c2: int) -> int:
    return int(COMBO_INDEX[c1, c2])


def blocked_mask(known: Iterable[int]) -> np.ndarray:
    """Boolean (1326,) mask of combos that contain any of the ``known`` cards."""
    dead = np.zeros(52, dtype=bool)
    dead[[int(c) for c in known]] = True
    return dead[COMBOS[:, 0]] | dead[COMBOS[:, 1]]

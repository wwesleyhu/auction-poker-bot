"""Statistics for match results. Implemented: these are the harness, not the strategy."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import stats as sps


def mean_ci(x: Sequence[float] | np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """(mean, lo, hi), Student-t interval. For n < 2 the interval is (nan, nan)."""
    a = np.asarray(x, float)
    m = float(a.mean()) if a.size else float("nan")
    if a.size < 2:
        return m, float("nan"), float("nan")
    half = float(sps.t.ppf(0.5 + level / 2, a.size - 1) * a.std(ddof=1) / np.sqrt(a.size))
    return m, m - half, m + half


def duplicate_scores(a_deltas_run1: np.ndarray, a_deltas_run2: np.ndarray) -> np.ndarray:
    """Per-deck score of A under duplicate play: the mean of A's chip delta on the same deck in both
    seat orders. The cards' luck is common to both halves, so most of its variance cancels (§9)."""
    return 0.5 * (np.asarray(a_deltas_run1, float) + np.asarray(a_deltas_run2, float))


def bb_per_100(chips_per_hand: Sequence[float] | np.ndarray, big_blind: int = 2,
               level: float = 0.95) -> tuple[float, float, float]:
    """(mean, lo, hi) in big blinds per 100 hands, the usual poker win-rate unit."""
    m, lo, hi = mean_ci(np.asarray(chips_per_hand, float) * 100.0 / big_blind, level)
    return m, lo, hi

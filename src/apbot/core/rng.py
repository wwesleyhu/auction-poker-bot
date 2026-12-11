"""Seeding. One root seed -> independent, reproducible streams for each deck and each bot.

Duplicate deals: hand ``h`` of a match uses ``deck_rng(root_seed, h)`` in both seat orders, so the
luck of the cards cancels in the A-vs-B score (tournament.py, docs/system-design.md §9).
"""

from __future__ import annotations

import numpy as np


def deck_rng(root_seed: int, hand: int) -> np.random.Generator:
    return np.random.default_rng([root_seed, hand, 0])


def shuffled_deck(root_seed: int, hand: int) -> tuple[int, ...]:
    return tuple(int(c) for c in deck_rng(root_seed, hand).permutation(52))


def bot_rng(root_seed: int, match_side: int) -> np.random.Generator:
    return np.random.default_rng([root_seed, 1, match_side])


def match_stream(root_seed: int, role: int) -> np.random.Generator:
    """Stream for bot role A (0) or B (1), the same in both seat orders of a duplicate match
    (``Bot.set_match_stream``). Independent of the deck and bot streams (different spawn key)."""
    return np.random.default_rng([root_seed, 2, role])

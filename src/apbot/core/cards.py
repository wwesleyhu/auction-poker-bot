"""Card encoding shared by every layer.

A card is a plain ``int`` in ``0..51``: ``card = rank * 4 + suit``, with rank 0 = deuce .. 12 = ace
and suit 0..3 = c, d, h, s. Ints (not objects) so that hands are numpy ``int8`` arrays that numba
kernels in ``apbot.eval`` can take directly. The MIT engine sends cards as strings like "As" and
"Td"; ``parse_card`` / ``card_str`` convert at the adapter boundary.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

RANKS = "23456789TJQKA"
SUITS = "cdhs"
N_CARDS = 52


def make_card(rank: int, suit: int) -> int:
    return rank * 4 + suit


def rank_of(card: int) -> int:
    return card >> 2


def suit_of(card: int) -> int:
    return card & 3


def parse_card(text: str) -> int:
    """'As' -> 51, 'Tc' -> 32. Case-insensitive on the suit, rank must be one of RANKS."""
    if len(text) != 2 or text[0].upper() not in RANKS or text[1].lower() not in SUITS:
        raise ValueError(f"bad card {text!r}")
    return make_card(RANKS.index(text[0].upper()), SUITS.index(text[1].lower()))


def parse_cards(text: str) -> tuple[int, ...]:
    """'AsKd Qh' or 'AsKdQh' -> (51, 45, 42)."""
    s = text.replace(" ", "").replace(",", "")
    if len(s) % 2:
        raise ValueError(f"odd-length card string {text!r}")
    return tuple(parse_card(s[i : i + 2]) for i in range(0, len(s), 2))


def card_str(card: int) -> str:
    return RANKS[rank_of(card)] + SUITS[suit_of(card)]


def cards_str(cards: Iterable[int]) -> str:
    return " ".join(card_str(c) for c in cards)


def make_deck(ranks: str = RANKS, suits: str = SUITS) -> np.ndarray:
    """Deck as a sorted int8 array (the full 52 by default)."""
    bad = set(ranks) - set(RANKS) or set(suits) - set(SUITS)
    if bad:
        raise ValueError(f"unknown ranks/suits {bad}")
    return np.array(sorted(make_card(RANKS.index(r), SUITS.index(s)) for r in ranks for s in suits), np.int8)


def remaining(deck: Sequence[int] | np.ndarray, *seen: Iterable[int]) -> np.ndarray:
    """Cards of ``deck`` not in any of the ``seen`` collections (the sampling pool for Monte Carlo)."""
    gone = set()
    for group in seen:
        gone.update(int(c) for c in group)
    return np.array([c for c in deck if int(c) not in gone], np.int8)

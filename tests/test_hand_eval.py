"""Spec for eval/hand_eval.py (strategy TDD §5)."""

import itertools

import numpy as np
import pytest

from apbot.core.cards import card_str, parse_cards
from apbot.eval.hand_eval import (
    Category,
    _all_five_card_values,
    best_rank,
    category_of,
    distinct_values,
    evaluate,
    evaluate5,
    evaluate_batch,
    rank5,
)

# Suit-inclusive frequencies of each category over all C(52,5) five-card hands
# (Wikipedia, "Poker probability"; they sum to C(52,5) = 2,598,960).
CANONICAL_COUNTS = {
    Category.STRAIGHT_FLUSH: 40, Category.QUADS: 624, Category.FULL_HOUSE: 3744, Category.FLUSH: 5108,
    Category.STRAIGHT: 10200, Category.TRIPS: 54912, Category.TWO_PAIR: 123552, Category.PAIR: 1098240,
    Category.HIGH_CARD: 1302540,
}


def ev(text):
    return evaluate(parse_cards(text))


# Strictly increasing strength, one hand per category.
LADDER = [
    ("2c3d5h7s9c", Category.HIGH_CARD),
    ("2c2d5h7s9c", Category.PAIR),
    ("2c2d5h5s9c", Category.TWO_PAIR),
    ("2c2d2h7s9c", Category.TRIPS),
    ("Ac2d3h4s5c", Category.STRAIGHT),  # wheel: the lowest straight
    ("2c3d4h5s6c", Category.STRAIGHT),
    ("2c4c6c8cTc", Category.FLUSH),
    ("2c2d2h5s5c", Category.FULL_HOUSE),
    ("2c2d2h2s5c", Category.QUADS),
    ("As2s3s4s5s", Category.STRAIGHT_FLUSH),  # steel wheel
    ("TsJsQsKsAs", Category.STRAIGHT_FLUSH),
]


def test_categories():
    for text, cat in LADDER:
        assert category_of(evaluate5(parse_cards(text))) == cat, text


def test_ladder_is_increasing():
    ranks = [evaluate5(parse_cards(t)) for t, _ in LADDER]
    assert ranks == sorted(ranks) and len(set(ranks)) == len(ranks)


@pytest.mark.parametrize(
    "better, worse",
    [
        ("AcAd5h7s9c", "KcKdQhJs9c"),  # higher pair
        ("AcAd5h7sTc", "AhAs5d7c9d"),  # kicker
        ("KcKd5h5s2c", "QcQdJhJsAc"),  # two pair: top pair first
        ("KcKd5h5s3c", "KhKs5d5c2d"),  # two pair: then the kicker
        ("3c3d3h2s2c", "2h2d2sAsAc"),  # full house: trips first
        ("6c7d8h9sTc", "Ac2d3h4s5c"),  # 6-high straight beats the wheel
    ],
)
def test_kickers(better, worse):
    assert evaluate5(parse_cards(better)) > evaluate5(parse_cards(worse))


def test_suits_dont_matter_for_ties():
    assert ev("AcKd5h7s9c") == ev("AhKs5d7c9h")


@pytest.mark.parametrize("text", ["AsKsQs2d2h7c9s", "AsAdAhKsKd2c3c4c", "9c8d7h6s5c4dAs", "2c2d3c3d4c4dAs5h"])
def test_best_of_n_matches_brute_force(text):
    """7 cards (2 hole + 5 board) and 8 cards (3 hole after the auction + 5 board)."""
    cards = parse_cards(text)
    assert evaluate(cards) == max(evaluate5(c) for c in itertools.combinations(cards, 5))


def test_third_hole_card_categories():
    assert category_of(ev("AsAdAhKsKd2c3c4c")) == Category.FULL_HOUSE
    assert category_of(ev("2c2d3c3d4c4dAs5h")) == Category.STRAIGHT  # A-5 wheel beats three pairs


def test_board_plays_split():
    board = "TsJsQsKsAs"
    assert ev("2c3d" + board) == ev("4h5h" + board)


def test_canonical_category_counts_and_7462_distinct_values():
    values = _all_five_card_values()
    assert len(values) == 2_598_960 == sum(CANONICAL_COUNTS.values())
    counts = np.bincount(values >> 20, minlength=9)
    assert {Category(c): int(counts[c]) for c in range(9)} == CANONICAL_COUNTS
    assert len(distinct_values()) == 7462


def test_rank5_scale():
    assert rank5(parse_cards("2c3d4h5s7c")) == 1  # the worst hand: 7-high
    assert rank5(parse_cards("TsJsQsKsAs")) == 7462
    assert best_rank(parse_cards("AsKsQsJsTs2c3d4h")) == 7462


def _brute_force_batch(hands: np.ndarray) -> np.ndarray:
    """Max over all five-card subsets, vectorized: (n, k) -> (n,)."""
    subsets = np.array(list(itertools.combinations(range(hands.shape[1]), 5)))
    five = hands[:, subsets].reshape(-1, 5)
    return evaluate_batch(five).reshape(len(hands), len(subsets)).max(axis=1)


@pytest.mark.parametrize("n_cards", [6, 7, 8])
def test_best_of_n_matches_brute_force_on_random_hands(n_cards):
    rng = np.random.default_rng(n_cards)
    hands = np.argsort(rng.random((100_000, 52)), axis=1)[:, :n_cards].astype(np.int8)
    assert np.array_equal(evaluate_batch(hands), _brute_force_batch(hands))


def test_batch_matches_scalar():
    rng = np.random.default_rng(0)
    hands = np.argsort(rng.random((500, 52)), axis=1)[:, :7].astype(np.int8)
    assert evaluate_batch(hands).tolist() == [evaluate(h) for h in hands]


@pytest.mark.reference
@pytest.mark.parametrize("n_cards", [7, 8])
def test_ordering_matches_eval7(n_cards):
    """Same win/lose/split outcome as eval7, the evaluator the official engine scores showdowns with."""
    eval7 = pytest.importorskip("eval7")
    rng = np.random.default_rng(10 + n_cards)
    for _ in range(20_000):
        deck = rng.permutation(52)
        board, a, b = deck[:5], deck[5 : 5 + n_cards - 5], deck[10 : 10 + n_cards - 5]
        ours = np.sign(evaluate(np.r_[a, board]) - evaluate(np.r_[b, board]))
        e = [eval7.evaluate([eval7.Card(card_str(int(c))) for c in np.r_[h, board]]) for h in (a, b)]
        assert ours == np.sign(e[0] - e[1])

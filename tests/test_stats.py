import numpy as np

from apbot.stats import bb_per_100, duplicate_scores, mean_ci


def test_mean_ci_covers_truth():
    rng = np.random.default_rng(0)
    hits = sum(lo <= 1.0 <= hi for _, lo, hi in (mean_ci(rng.normal(1.0, 2.0, 200)) for _ in range(400)))
    assert 0.92 <= hits / 400 <= 0.98


def test_duplicate_cancels_card_luck():
    rng = np.random.default_rng(1)
    luck = rng.normal(0, 50, 1000)  # the deck favours whoever holds seat-0 cards
    skill = 0.2
    d = duplicate_scores(skill + luck, skill - luck)
    assert np.allclose(d, skill)


def test_bb_per_100_units():
    m, lo, hi = bb_per_100(np.full(100, 2.0), big_blind=2)  # +1 bb every hand
    assert m == 100.0

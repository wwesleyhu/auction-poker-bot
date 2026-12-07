"""Spec for strategy/match.py (strategy TDD §11)."""

import numpy as np

from apbot.core.config import GameConfig
from apbot.engine.match import play_match
from apbot.opponents.baselines import CheckCallBot
from apbot.strategy.bot import AuctionBot
from apbot.strategy.match import is_locked, worst_case_blinds
from apbot.strategy.params import ladder


def test_worst_case_blinds():
    assert worst_case_blinds(1) == 2 and worst_case_blinds(2) == 3 and worst_case_blinds(3) == 5
    assert worst_case_blinds(100) == 150


def test_lock_threshold():
    assert is_locked(161, 100, margin=10) and not is_locked(160, 100, margin=10)


def test_locked_bot_folds_out_and_keeps_the_lead():
    """Once locked, no hand loses more than the big blind (checking down can still win a limped
    pot) and the lead stays positive through the last hand."""
    cfg = GameConfig()
    bot = AuctionBot(ladder(0, lead_lock=True))
    df = play_match(bot, CheckCallBot(), cfg, 1000, root_seed=5)
    bankroll = np.cumsum(df.a_delta.to_numpy())
    before = np.r_[0, bankroll[:-1]]
    hands_left = 1000 - df.hand.to_numpy()
    locked = np.array([is_locked(int(b), int(r), 10) for b, r in zip(before, hands_left, strict=True)])
    assert locked.any(), "the bot should get far enough ahead of a calling station to lock"
    first = int(np.argmax(locked))
    after = df.a_delta.to_numpy()[first:]
    assert np.all(after >= -2)
    assert np.all(bankroll[first:] > 0)

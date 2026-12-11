"""Adaptive opponents: bots that learn about ``final`` during a match (docs/adaptive-opponents-tdd.md).

Classical online learning only (RLS, Beta posteriors, EXP3). Built independently of the strategy
code on purpose: nothing here imports ``apbot.strategy``, ``apbot.opponents.model`` or the engine
(tests/test_architecture.py), so the adversaries don't share ``final``'s blind spots.
"""

from apbot.opponents.adaptive.base import AdaptiveBot, RuleExpert
from apbot.opponents.adaptive.counter_cbet import CounterCbet
from apbot.opponents.adaptive.exp3_meta import Exp3Meta
from apbot.opponents.adaptive.mirror import Mirror
from apbot.opponents.adaptive.pusher import Pusher
from apbot.opponents.adaptive.sniper import Sniper
from apbot.opponents.adaptive.switcher import Switcher

__all__ = ["AdaptiveBot", "CounterCbet", "Exp3Meta", "Mirror", "Pusher", "RuleExpert", "Sniper", "Switcher"]

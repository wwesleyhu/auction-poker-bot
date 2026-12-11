"""Name -> playing style, for the meta-bots (switcher, exp3_meta).

``apbot.registry`` can't be used here: it imports ``apbot.strategy``, which the adversaries must not
(docs/adaptive-opponents-tdd.md §3). Rule-based styles are the baselines of opponents/baselines.py,
wrapped as ``RuleExpert``; adaptive styles are the bots of this package.
"""

from __future__ import annotations

from collections.abc import Callable

from apbot.core.interfaces import BaseBot
from apbot.opponents.adaptive.base import AdaptiveBot, RuleExpert
from apbot.opponents.adaptive.counter_cbet import CounterCbet
from apbot.opponents.adaptive.pusher import Pusher
from apbot.opponents.adaptive.sniper import Sniper
from apbot.opponents.baselines import (
    BidEverythingBot,
    CbetFoldBot,
    CheckCallBot,
    FixedBidBot,
    MadeHandBot,
    ManiacBot,
    UniformRandomBot,
    nit,
)

RULE_STYLES: dict[str, Callable[[], BaseBot]] = {
    "check_call": CheckCallBot,
    "nit": nit,
    "maniac": ManiacBot,
    "made_hand": MadeHandBot,
    "fixed5": lambda: FixedBidBot(5),
    "fixed20": lambda: FixedBidBot(20),
    "fixed100": lambda: FixedBidBot(100),
    "bid_everything": BidEverythingBot,
    "random": UniformRandomBot,
    "cbet_fold": CbetFoldBot,
}

ADAPTIVE_STYLES: dict[str, Callable[[], AdaptiveBot]] = {
    "sniper": Sniper,
    "pusher": Pusher,
    "counter_cbet": CounterCbet,
}


def make_rule(name: str) -> BaseBot:
    return RULE_STYLES[name]()


def make_style(name: str) -> AdaptiveBot:
    if name in ADAPTIVE_STYLES:
        return ADAPTIVE_STYLES[name]()
    if name in RULE_STYLES:
        return RuleExpert(make_rule(name))
    raise KeyError(f"unknown style {name!r}; known: {sorted({*RULE_STYLES, *ADAPTIVE_STYLES})}")

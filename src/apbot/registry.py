"""Name -> bot factory. Tournaments and experiments refer to bots by these names only.

Opponent sets (TDD §15): parameters are tuned against TRAIN only and reported on HELDOUT, so the
headline numbers are not fit to the opponents they're measured on.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from apbot.core.interfaces import Bot
from apbot.opponents.baselines import (
    BidEverythingBot,
    CheckCallBot,
    ConstantBidBot,
    FixedBidBot,
    FoldBot,
    MadeHandBot,
    ManiacBot,
    PreflopAllInBot,
    RuleBot,
    SwitchingBot,
    UniformRandomBot,
)
from apbot.strategy.bot import AuctionBot
from apbot.strategy.params import StrategyParams, ladder


def nit() -> RuleBot:
    return RuleBot("nit", open_frac=0.10, call_frac=0.15, value_cat=2, call_cat=1)


def zero_bid() -> RuleBot:
    return RuleBot("zero_bid", open_frac=0.35, call_frac=0.70, value_cat=2, call_cat=1, bid_frac=0.0)


BOTS: dict[str, Callable[[], Bot]] = {
    "check_call": CheckCallBot,
    "random": UniformRandomBot,
    "preflop_all_in": PreflopAllInBot,
    "bid_everything": BidEverythingBot,
    "bid0.5pot": lambda: ConstantBidBot(0.5),
    "fold": FoldBot,
    "fixed5": lambda: FixedBidBot(5),
    "fixed20": lambda: FixedBidBot(20),
    "fixed100": lambda: FixedBidBot(100),
    "nit": nit,
    "zero_bid": zero_bid,
    "maniac": ManiacBot,
    "made_hand": MadeHandBot,
    "station->nit": lambda: SwitchingBot(CheckCallBot(), nit(), 500),
}
for _k in range(9):
    BOTS[f"A{_k}"] = (lambda k: lambda: AuctionBot(ladder(k), name=f"A{k}"))(_k)
BOTS["A8-nolock"] = lambda: AuctionBot(ladder(8, lead_lock=False), name="A8-nolock")

# The submitted bot: every component, tuned parameters, lead lock off (the 2024 scoring rule isn't
# published; see RULES.md). experiments/tune.py writes kappa_a (and a TRAIN mu), then
# experiments/official_benchmark.py tune overwrites mu with the value chosen against GTO Wizard; the
# file lives in the package so the official-engine bot directory doesn't depend on results/.
TUNED_PATH = Path(__file__).resolve().parent / "data" / "tuned_params.json"


def tuned_params() -> StrategyParams:
    if not TUNED_PATH.exists():
        return StrategyParams()
    return replace(StrategyParams(), **json.loads(TUNED_PATH.read_text())["params"])


BOTS["final"] = lambda: AuctionBot(ladder(8, lead_lock=False), tuned_params(), name="final")

# fixed100 moved from HELDOUT to TRAIN (2026-12-07): with no high bidder in TRAIN, nothing in the
# tuning set punishes overbidding, and the tuning objective rose without bound in mu (driven by
# fixed20 alone). bid_everything stays held out, so overbidding is still tested out of sample.
# made_hand added to HELDOUT (2026-12-08): the only baseline that calls by relative made-hand strength
# and bids informatively, as GTO Wizard does (docs/gtowizard-diagnostics.md). Held out, not TRAIN,
# so the tuning protocol is unchanged and the bot designed from the official logs only validates.
TRAIN = ("random", "check_call", "nit", "fixed20", "bid0.5pot", "fixed100")
HELDOUT = ("maniac", "fixed5", "zero_bid", "preflop_all_in", "bid_everything", "made_hand")
BASELINES = (*TRAIN, *HELDOUT)
LADDER = tuple(f"A{k}" for k in range(9))


def make(name: str) -> Bot:
    """A registered bot, or ``final-mu<x>``: the final bot with mu = x (official-engine tuning)."""
    if name.startswith("final-mu") and name not in BOTS:
        mu = float(name.removeprefix("final-mu"))
        return AuctionBot(ladder(8, lead_lock=False), replace(tuned_params(), mu=mu), name=name)
    return BOTS[name]()


def register_tuned(name: str, step: int, params: StrategyParams, lead_lock: bool | None = None) -> None:
    """Add a bot with tuned parameters (experiments/tune.py writes them; run_all registers them)."""
    BOTS[name] = lambda: AuctionBot(ladder(step, lead_lock), params, name=name)


__all__ = ["BASELINES", "BOTS", "HELDOUT", "LADDER", "TRAIN", "make", "register_tuned", "tuned_params"]

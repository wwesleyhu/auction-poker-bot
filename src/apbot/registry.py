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
from apbot.opponents.adaptive import CounterCbet, Exp3Meta, Mirror, Pusher, Sniper, Switcher
from apbot.opponents.baselines import (
    BidEverythingBot,
    CbetFoldBot,
    CheckCallBot,
    ConstantBidBot,
    FixedBidBot,
    FoldBot,
    MadeHandBot,
    ManiacBot,
    PreflopAllInBot,
    SwitchingBot,
    UniformRandomBot,
    nit,
    zero_bid,
)
from apbot.strategy.bot import AuctionBot
from apbot.strategy.params import StrategyParams, ladder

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
    "cbet_fold": CbetFoldBot,  # sanity target for counter_cbet (docs/adaptive-opponents-tdd.md §10)
    # Adaptive opponents (docs/adaptive-opponents-tdd.md). Never used for tuning (§11).
    "sniper": Sniper,
    "pusher": Pusher,
    "counter_cbet": CounterCbet,
    "switch_bet": lambda: Switcher("bet", 1 / 100, name="switch_bet"),
    "switch_bid": lambda: Switcher("bid", 1 / 100, name="switch_bid"),
    "switch_all": lambda: Switcher("all", 1 / 100, name="switch_all"),
    "switch_bet_h250": lambda: Switcher("bet", 1 / 250, name="switch_bet_h250"),
    "switch_bid_h250": lambda: Switcher("bid", 1 / 250, name="switch_bid_h250"),
    "switch_all_h250": lambda: Switcher("all", 1 / 250, name="switch_all_h250"),
    "mirror": Mirror,
    "exp3_meta": Exp3Meta,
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


# Design choices adopted into final from the adversarial evaluation (docs/adversarial-evaluation.md
# §5-§6), kept apart from tuned_params.json because tune.py and official_benchmark.py rewrite that file
# whole. Each is an option whose default is the earlier final (v1); results/frozen/final_v1.json is
# the baseline they are measured against, and experiments/candidates.py applies the rollback rule.
#   anti_push_mode="calibrated": cap the bid at b* only on a significant excess of prices in (b*, bid)
#       over the bid model's forecast (v1's rho trigger froze in regimes we never win; doc §5.1)
#   raise_contamination: epsilon-contaminated postflop range likelihood, eps learned from showdowns
# v2 also set raise_by_card_state=True (the raiser's aggression rate per auction outcome); v3 drops it
# under the rollback rule: alone it moved neither set (baselines -1 [-10, +8], adversarial +3 [-38, +44]
# bb/100 vs v1, results/candidates.md), so it is complexity with no measured benefit.
FINAL_DESIGN: dict = dict(anti_push_mode="calibrated", raise_contamination=True)


def final_params(**overrides) -> StrategyParams:
    """final's parameters: tuned values + FINAL_DESIGN (+ overrides, e.g. mu for official tuning)."""
    return replace(tuned_params(), **{**FINAL_DESIGN, **overrides})


BOTS["final"] = lambda: AuctionBot(ladder(8, lead_lock=False), final_params(), name="final")
# The previous final (v1, results/frozen/final_v1.json): tuned values without FINAL_DESIGN. Kept so
# it can play GTO Wizard in the same official run as final (those matches are not duplicate, so a
# comparison with archived matches would be unpaired in time as well as in deals).
BOTS["final-v1"] = lambda: AuctionBot(ladder(8, lead_lock=False), tuned_params(), name="final-v1")

# fixed100 moved from HELDOUT to TRAIN (2026-12-07): with no high bidder in TRAIN, nothing in the
# tuning set punishes overbidding, and the tuning objective rose without bound in mu (driven by
# fixed20 alone). bid_everything stays held out, so overbidding is still tested out of sample.
# made_hand added to HELDOUT (2026-12-08): the only baseline that calls by relative made-hand strength
# and bids informatively, as GTO Wizard does (docs/gtowizard-diagnostics.md). Held out, not TRAIN,
# so the tuning protocol is unchanged and the bot designed from the official logs only validates.
TRAIN = ("random", "check_call", "nit", "fixed20", "bid0.5pot", "fixed100")
HELDOUT = ("maniac", "fixed5", "zero_bid", "preflop_all_in", "bid_everything", "made_hand")
BASELINES = (*TRAIN, *HELDOUT)
# Adaptive opponents (docs/adaptive-opponents-tdd.md §11): reported separately, NEVER used for tuning.
# If a weakness found here leads to a fix in final, add a fresh variant (new seed / parameters) of the
# adversary that found it and report on that too (§11 step 4).
ADVERSARIAL = ("sniper", "pusher", "counter_cbet", "switch_bet", "switch_bid", "switch_all",
               "mirror", "exp3_meta")
LADDER = tuple(f"A{k}" for k in range(9))


def make(name: str) -> Bot:
    """A registered bot, or ``final-mu<x>``: the final bot with mu = x (official-engine tuning)."""
    if name.startswith("final-mu") and name not in BOTS:
        mu = float(name.removeprefix("final-mu"))
        return AuctionBot(ladder(8, lead_lock=False), final_params(mu=mu), name=name)
    return BOTS[name]()


def register_tuned(name: str, step: int, params: StrategyParams, lead_lock: bool | None = None) -> None:
    """Add a bot with tuned parameters (experiments/tune.py writes them; run_all registers them)."""
    BOTS[name] = lambda: AuctionBot(ladder(step, lead_lock), params, name=name)


__all__ = ["ADVERSARIAL", "BASELINES", "BOTS", "FINAL_DESIGN", "HELDOUT", "LADDER", "TRAIN", "final_params",
           "make", "register_tuned", "tuned_params"]

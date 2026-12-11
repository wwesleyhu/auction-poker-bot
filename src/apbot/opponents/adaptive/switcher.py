"""Switcher: changes style at random times (docs/adaptive-opponents-tdd.md §7). Generalizes
``baselines.SwitchingBot`` (one scripted switch) to many switches at random hands.

When [Canonical: a memoryless (Bernoulli) change process]: after each hand the style changes with
probability h (the hazard), so regime lengths are geometric with mean 1/h. The next style is uniform
over the pool minus the current one; the first style is uniform over the pool. By symmetry the
long-run share of every style is 1/K, which the tests check with a chi-square test.

Variants (separate registry entries), to separate the two halves of ``final``'s opponent model:
* ``bet``: the betting style changes (check_call, nit, maniac, made_hand) and the bid stays at 20.
  The pool is the styles whose *betting* differs: fixed5 / fixed100 / bid_everything bet like
  check_call, so with the bid pinned they would be switches to an identical bot.
* ``bid``: the bid policy changes (fixed5, fixed100, bid_everything) and betting stays made_hand.
* ``all``: whole styles change: check_call, nit, maniac, made_hand, fixed5, fixed100,
  bid_everything, sniper.

Ground truth. The whole schedule (style of every hand) is drawn up front, so it doesn't depend on
how the hands are played. It is drawn from ``set_match_stream`` when the runner provides it: that
stream is the same in both halves of a duplicate match, so both seat orders face identical switch
times (the local runner calls it; the official engine doesn't, and the schedule then comes from the
bot's own rng). ``switch_hands`` lists the first hand (1-based) of every new regime; ``trace`` has the
style of every hand. Every expert sees every hand, so the sniper keeps learning while inactive.
"""

from __future__ import annotations

import numpy as np

from apbot.core.types import Action, HandResult, MatchInfo, RoundView
from apbot.opponents.adaptive.base import AdaptiveBot, Composite, RuleExpert, child_rng
from apbot.opponents.adaptive.styles import make_rule, make_style
from apbot.opponents.baselines import FixedBidBot, MadeHandBot
from apbot.opponents.tracker import ActionEvent

POOLS = {
    "bet": ("check_call", "nit", "maniac", "made_hand"),
    "bid": ("fixed5", "fixed100", "bid_everything"),
    "all": ("check_call", "nit", "maniac", "made_hand", "fixed5", "fixed100", "bid_everything", "sniper"),
}


def draw_schedule(rng: np.random.Generator, n_hands: int, k: int, hazard: float) -> np.ndarray:
    """Style index of each hand: start uniform, then after each hand switch w.p. ``hazard`` to a
    style drawn uniformly from the other k - 1."""
    out = np.empty(n_hands, int)
    cur = int(rng.integers(k))
    switch = rng.random(n_hands) < hazard
    step = rng.integers(1, k, n_hands)  # uniform over the other styles
    for t in range(n_hands):
        if t > 0 and switch[t]:
            cur = (cur + int(step[t])) % k
        out[t] = cur
    return out


def make_expert(variant: str, style: str) -> AdaptiveBot:
    if variant == "bet":
        return RuleExpert(Composite(make_rule(style), FixedBidBot(20), name=f"{style}+bid20"))
    if variant == "bid":
        return RuleExpert(Composite(MadeHandBot(), make_rule(style), name=f"made_hand+bid:{style}"))
    return make_style(style)


class Switcher(AdaptiveBot):
    def __init__(self, variant: str = "all", hazard: float = 1 / 100, name: str | None = None) -> None:
        if variant not in POOLS:
            raise ValueError(f"variant must be one of {sorted(POOLS)}")
        if not 0 <= hazard <= 1:
            raise ValueError("hazard must be a probability")
        self.variant, self.hazard = variant, hazard
        self.pool = POOLS[variant]
        self.name = name or f"switch_{variant}"

    def on_new_match(self) -> None:
        self.experts = [make_expert(self.variant, s) for s in self.pool]
        for e in self.experts:
            e.new_match(self.cfg, child_rng(self.rng))
        self._set_schedule(child_rng(self.rng))
        self.cur = int(self.schedule[0])

    def set_match_stream(self, rng: np.random.Generator) -> None:
        self._set_schedule(rng)

    def _set_schedule(self, rng: np.random.Generator) -> None:
        self.schedule = draw_schedule(rng, self.cfg.n_rounds, len(self.pool), self.hazard)
        self.switch_hands = [
            t + 1 for t in range(1, len(self.schedule)) if self.schedule[t] != self.schedule[t - 1]
        ]

    def style_at(self, round_num: int) -> int:
        return int(self.schedule[min(round_num, len(self.schedule)) - 1])

    # ---- forward the public information to every expert; only the scheduled one acts
    def on_new_hand(self, info: MatchInfo, view: RoundView) -> None:
        self.cur = self.style_at(info.round_num)
        for e in self.experts:
            e.new_hand(info, view)

    def observe(self, info: MatchInfo, view: RoundView, events: list[ActionEvent]) -> None:
        for e in self.experts:
            e.see(info, view)

    def decide(self, info: MatchInfo, view: RoundView) -> Action:
        return self.experts[self.cur].decide(info, view)

    def on_own_action(self, view: RoundView, action: Action) -> None:
        for e in self.experts:
            e.commit(view, action)

    def learn(self, info: MatchInfo, result: HandResult, events: list[ActionEvent]) -> None:
        for e in self.experts:
            e.hand_over(info, result)

    def snapshot(self, info: MatchInfo) -> dict:
        r = info.round_num
        return dict(style=self.pool[self.cur], switched=r > 1 and self.style_at(r) != self.style_at(r - 1))

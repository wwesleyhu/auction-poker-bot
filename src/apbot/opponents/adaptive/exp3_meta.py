"""EXP3 meta-bot: learns which of K styles beats the opponent (docs/adaptive-opponents-tdd.md §9).

[Canonical: EXP3, Auer, Cesa-Bianchi, Freund & Schapire 2002; learners.Exp3]

* Experts (default K = 5): made_hand, maniac, sniper, pusher, counter_cbet. Every expert sees every
  hand's public information and the actions actually played (base.AdaptiveBot's see/commit), so
  their learners keep getting data; only the chosen expert's actions are played.
* Blocks: one expert per block of L hands, T = n_rounds / L choices per match.
* Reward of a block [Heuristic: the clipping biases it, but EXP3 needs bounded rewards]:
      r = clip((C / L + M) / (2M), 0, 1),   C = chips won in the block, M = 20 chips per hand.
  A short last block (n_rounds not a multiple of L) uses its own length in place of L.
* gamma defaults to Cor. 3.2's choice with g = T * n_matches (rewards are at most 1 per block, so
  g = number of blocks bounds G_max). With L = 25 and K = 5: T = 40, gamma = 0.342, and the regret
  bound 2 sqrt(e - 1) sqrt(40 * 5 ln 5) = 47 exceeds the 40 reward units a match can hold: within
  one match the guarantee is vacuous (TDD §9), so EXP3 is a randomized, mildly adaptive mixture.
* ``persist=True`` keeps the weights across matches when the same instance plays a series (the
  experts' own learners restart every match, as ``final``'s do); pass ``n_matches`` = the planned
  series length so the default gamma uses g = 40 n.

``trace`` records the expert played each hand and, at each block end, the probabilities after the
update (``probs``), which is what the weight-trajectory figure plots.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from apbot.core.types import Action, HandResult, MatchInfo, RoundView
from apbot.opponents.adaptive.base import AdaptiveBot, child_rng
from apbot.opponents.adaptive.learners import Exp3
from apbot.opponents.adaptive.styles import make_style
from apbot.opponents.tracker import ActionEvent

DEFAULT_EXPERTS = ("made_hand", "maniac", "sniper", "pusher", "counter_cbet")


class Exp3Meta(AdaptiveBot):
    def __init__(
        self,
        experts: Sequence[str] = DEFAULT_EXPERTS,
        block: int = 25,
        M: float = 20.0,  # noqa: N803
        gamma: float | None = None,
        persist: bool = False,
        n_matches: int = 1,
        name: str = "exp3_meta",
    ) -> None:
        if len(experts) < 2 or block < 1 or M <= 0:
            raise ValueError("need >= 2 experts, block >= 1, M > 0")
        self.expert_names, self.block, self.M = tuple(experts), block, M
        self.gamma, self.persist, self.n_matches, self.name = gamma, persist, n_matches, name
        self.bandit: Exp3 | None = None
        self.matches_played = 0

    def on_new_match(self) -> None:
        self.experts = [make_style(n) for n in self.expert_names]
        for e in self.experts:
            e.new_match(self.cfg, child_rng(self.rng))
        if self.bandit is None or not self.persist:
            k = len(self.experts)
            g = -(-self.cfg.n_rounds // self.block) * max(self.n_matches, 1)
            self.bandit = Exp3(k, self.gamma if self.gamma is not None else Exp3.default_gamma(k, g))
        self.matches_played += 1
        self.arm = self.bandit.draw(self.rng)
        self.block_chips, self.block_hands = 0, 0

    # ---- forward public information to every expert; the chosen one acts
    def on_new_hand(self, info: MatchInfo, view: RoundView) -> None:
        for e in self.experts:
            e.new_hand(info, view)

    def observe(self, info: MatchInfo, view: RoundView, events: list[ActionEvent]) -> None:
        for e in self.experts:
            e.see(info, view)

    def decide(self, info: MatchInfo, view: RoundView) -> Action:
        return self.experts[self.arm].decide(info, view)

    def on_own_action(self, view: RoundView, action: Action) -> None:
        for e in self.experts:
            e.commit(view, action)

    def learn(self, info: MatchInfo, result: HandResult, events: list[ActionEvent]) -> None:
        for e in self.experts:
            e.hand_over(info, result)
        self.played = self.arm
        self.block_chips += result.my_delta
        self.block_hands += 1
        self.block_end = self.block_hands == self.block or info.round_num == self.cfg.n_rounds
        if self.block_end:
            assert self.bandit is not None
            per_hand = self.block_chips / self.block_hands
            self.reward = float(np.clip((per_hand + self.M) / (2 * self.M), 0.0, 1.0))
            self.bandit.update(self.arm, self.reward)
            self.arm = self.bandit.draw(self.rng)
            self.block_chips, self.block_hands = 0, 0

    def snapshot(self, info: MatchInfo) -> dict:
        out = dict(expert=self.expert_names[self.played], block_end=self.block_end)
        if self.block_end:
            assert self.bandit is not None
            out.update(reward=self.reward, probs=self.bandit.probs().tolist())
        return out

"""Weighted opponent ranges over the 1326 two-card combos (strategy TDD §10).

Math
----
* Card removal [Canonical]: a combo containing a card we know is impossible: weight 0, renormalize.
* Bayes [Canonical]: P(h | a) is proportional to P(a | h) P(h); ``update(L)`` does w <- w*L / sum(w*L).
* Floor [Heuristic, TDD §10]: after each update, w <- (1 - eps) w + eps * uniform (over unblocked
  combos), eps = 0.02, so a wrong likelihood model can never drive a hand to zero permanently.

Three-card ranges
-----------------
After the opponent wins the auction their hand is (2-card combo + uniformly random unseen card): the
card is ``deck[51]``, independent of their hole cards. Equity code samples that third card on the
fly, which is the same distribution as ``expand_to_3`` without materializing 16,215 combos (TDD §19:
"sample from the range rather than enumerating it"). ``expand_to_3`` exists for diagnostics and
tests: a 3-card set {a, b, c} collects w(ab)/n_ab + w(ac)/n_ac + w(bc)/n_bc, where n_xy is the number
of third cards available to combo xy.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from apbot.core.combos import COMBOS, N_COMBOS, blocked_mask


@dataclass
class Range:
    w: np.ndarray = field(default_factory=lambda: np.full(N_COMBOS, 1.0 / N_COMBOS))
    floor: float = 0.02
    blocked: np.ndarray = field(default_factory=lambda: np.zeros(N_COMBOS, dtype=bool))

    combos = COMBOS  # (1326, 2), shared and read-only

    @classmethod
    def uniform(cls, known: Iterable[int] = (), floor: float = 0.02) -> Range:
        r = cls(floor=floor)
        r.remove_blocked(known)
        return r

    def copy(self) -> Range:
        return Range(self.w.copy(), self.floor, self.blocked.copy())

    def remove_blocked(self, known_cards: Iterable[int]) -> None:
        self.blocked |= blocked_mask(known_cards)
        self.w = np.where(self.blocked, 0.0, self.w)
        self._normalize()

    def update(self, likelihood: np.ndarray) -> None:
        """Bayes update with a (1326,) likelihood vector, then the uniform floor."""
        lik = np.asarray(likelihood, float)
        if lik.shape != (N_COMBOS,) or np.any(lik < 0):
            raise ValueError("likelihood must be a nonnegative (1326,) vector")
        post = self.w * lik
        if post.sum() <= 0:  # the observation is impossible under the model: keep the prior
            post = self.w
        self.w = post / post.sum()
        if self.floor > 0:
            uniform = np.where(self.blocked, 0.0, 1.0)
            self.w = (1 - self.floor) * self.w + self.floor * uniform / uniform.sum()
        self._normalize()

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """(n, 2) combos drawn from the weights."""
        return COMBOS[rng.choice(N_COMBOS, size=n, p=self.w)]

    def entropy(self) -> float:
        p = self.w[self.w > 0]
        return float(-(p * np.log(p)).sum())

    def expand_to_3(self, dead: Iterable[int] = ()) -> tuple[np.ndarray, np.ndarray]:
        """(combos3 (K, 3) sorted int8, weights (K,)): the 3-card range implied by a random third card."""
        dead_mask = np.zeros(52, dtype=bool)
        dead_mask[[int(c) for c in dead]] = True
        weights: dict[tuple[int, int, int], float] = {}
        for k in np.flatnonzero(self.w > 0):
            a, b = (int(x) for x in COMBOS[k])
            if dead_mask[a] or dead_mask[b]:
                continue
            thirds = [c for c in range(52) if c != a and c != b and not dead_mask[c]]
            share = self.w[k] / len(thirds)
            for c in thirds:
                key = tuple(sorted((a, b, c)))
                weights[key] = weights.get(key, 0.0) + share
        combos3 = np.array(list(weights), dtype=np.int8).reshape(-1, 3)
        w3 = np.array(list(weights.values()))
        return combos3, w3 / w3.sum()

    def percentile(self, strength: np.ndarray) -> np.ndarray:
        """Weighted percentile (0..1) of each combo within this range by ``strength`` (higher =
        stronger). Ties share the midpoint of their mass. Used to build "top q of the range"
        likelihoods and continuing ranges."""
        order = np.argsort(strength, kind="stable")
        s, w = strength[order], self.w[order]
        cum = np.cumsum(w)
        _, start, group = np.unique(s, return_index=True, return_inverse=True)
        end = np.r_[start[1:], len(s)] - 1
        mid = (cum[start] - w[start] + cum[end]) / 2  # midpoint of each tie group's mass
        out = np.empty(len(s))
        out[order] = mid[group]
        return out

    def _normalize(self) -> None:
        total = self.w.sum()
        if total <= 0:
            raise ValueError("range has no weight left")
        self.w = self.w / total

"""Rollout budgets (strategy TDD §7) [Heuristic].

    n = clip(kappa * (T_rem / H_rem) * r_eval * w_d, n_min, n_max)

T_rem / H_rem is the clock left per remaining hand, r_eval the measured rollouts per second, and
w_d the decision weight: auction 3, postflop with pot > 50 chips 2, otherwise 1 (preflop is a table
lookup). Below ``fallback_s_per_hand`` of clock per hand the bot plays table-only: preflop tables
for equity and the class-average Delta (aux_bonus) for the bid.

Feedback [Heuristic, an addition to the TDD's open-loop formula]: r_eval measured once at the start
goes stale when the machine is busier or slower than at calibration time, and the formula ignores
fixed per-hand overhead. So the clock keeps an exponential moving average of the time actually spent
per hand and multiplies the budget by ``scale``, nudged each hand toward spending ``target_share``
(60%) of the per-hand allowance: scale <- clip(scale * (target / ema)^0.25, 0.05, 4).

Without the time manager (ablation rows A0-A7) budgets are fixed (params.n_auction / n_postflop).
"""

from __future__ import annotations

import time

import numpy as np

from apbot.core.config import GameConfig
from apbot.core.types import MatchInfo
from apbot.eval.equity import equity_pair_crn, equity_samples
from apbot.strategy.params import StrategyParams


def measure_rollout_rate(rng: np.random.Generator, n: int = 20_000) -> float:
    """Rollouts per second of the plain equity kernel (after JIT warm-up)."""
    hero, board = (48, 44), (0, 9, 30)
    equity_samples(hero, board, None, 100, rng)
    equity_pair_crn(hero, board, None, 100, rng)
    t = time.perf_counter()
    equity_samples(hero, board, None, n, rng)
    return n / max(time.perf_counter() - t, 1e-6)


class Clock:
    target_share = 0.6

    def __init__(self, params: StrategyParams, cfg: GameConfig, adaptive: bool, rate: float) -> None:
        self.p, self.cfg, self.adaptive, self.rate = params, cfg, adaptive, rate
        self.scale = 1.0
        self.ema: float | None = None

    def observe_hand(self, seconds: float, info: MatchInfo) -> None:
        """Feed back the time this hand actually took (call at hand end)."""
        if not self.adaptive:
            return
        self.ema = seconds if self.ema is None else 0.9 * self.ema + 0.1 * seconds
        target = self.target_share * self.per_hand(info)
        ratio = target / max(self.ema, 1e-6)
        self.scale = float(np.clip(self.scale * ratio**0.25, 0.05, 4.0))

    def per_hand(self, info: MatchInfo) -> float:
        hands_left = max(self.cfg.n_rounds - info.round_num + 1, 1)
        return max(info.time_left, 0.0) / hands_left

    def fallback(self, info: MatchInfo) -> bool:
        return self.adaptive and self.per_hand(info) < self.p.fallback_s_per_hand

    def budget(self, info: MatchInfo, kind: str, pot: int) -> int:
        p = self.p
        if not self.adaptive:
            return p.n_auction if kind == "auction" else p.n_postflop
        w = p.w_auction if kind == "auction" else (p.w_big_pot if pot > p.big_pot else p.w_small_pot)
        n = p.kappa_clock * self.per_hand(info) * self.rate * w * self.scale
        return int(np.clip(n, p.n_min, p.n_max))

    def opp_delta_rollouts(self, info: MatchInfo) -> int:
        """Per-combo rollouts for the opponent's b*_o(h) (§9.7); shrinks with the clock."""
        if not self.adaptive:
            return self.p.m_opp_delta
        scale = min(1.0, self.per_hand(info) / 0.02) * min(1.0, self.scale)
        return max(4, int(self.p.m_opp_delta * scale))

"""Round robin with duplicate deals. Implemented (plumbing); runs as soon as the engine rules do.

For each pair (A, B): play an n-hand match, then replay the same decks with the seats swapped
(fresh bot instances, so neither side remembers the first half). A's per-deck score is the mean of
its two deltas on that deck. Results: bb/100 with 95% CIs, plus raw variance for comparison.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np
import pandas as pd

from apbot import registry
from apbot.core.config import GameConfig
from apbot.engine.match import play_match
from apbot.stats import bb_per_100, duplicate_scores


def duplicate_match(a: str, b: str, cfg: GameConfig, n_hands: int, root_seed: int = 0) -> pd.DataFrame:
    """Both halves of a duplicate match, one row per (half, hand)."""
    halves = []
    for half, a_first_sb in ((0, True), (1, False)):
        df = play_match(registry.make(a), registry.make(b), cfg, n_hands, root_seed, a_first_sb)
        df = df.assign(a=a, b=b, half=half,
                       a_violations=df.attrs["a_violations"], b_violations=df.attrs["b_violations"],
                       a_time_used=df.attrs["a_time_used"], b_time_used=df.attrs["b_time_used"])
        halves.append(df)
    return pd.concat(halves, ignore_index=True)


def summarize(games: pd.DataFrame, big_blind: int = 2) -> pd.DataFrame:
    """One row per (A, B): duplicate bb/100 with CI, and the naive (non-duplicate) CI for comparison."""
    rows = []
    for (a, b), m in games.groupby(["a", "b"], sort=False):
        h0 = m[m.half == 0].sort_values("hand").a_delta.to_numpy()
        h1 = m[m.half == 1].sort_values("hand").a_delta.to_numpy()
        mu, lo, hi = bb_per_100(duplicate_scores(h0, h1), big_blind)
        _, nlo, nhi = bb_per_100(np.concatenate([h0, h1]), big_blind)
        rows.append(dict(a=a, b=b, bb100=mu, lo=lo, hi=hi, naive_halfwidth=(nhi - nlo) / 2,
                         dup_halfwidth=(hi - lo) / 2, hands=2 * len(h0),
                         a_violations=int(m.a_violations.max()), b_violations=int(m.b_violations.max()),
                         a_max_time_s=float(m.a_time_used.max()), b_max_time_s=float(m.b_time_used.max())))
    return pd.DataFrame(rows)


def round_robin(names: Sequence[str], cfg: GameConfig, n_hands: int, root_seed: int = 0) -> pd.DataFrame:
    return pd.concat(
        [duplicate_match(a, b, cfg, n_hands, root_seed) for a, b in itertools.combinations(names, 2)],
        ignore_index=True,
    )


def win_matrix(summary: pd.DataFrame) -> pd.DataFrame:
    """Rows A, columns B, cells 'bb/100 [lo, hi]' from A's side (antisymmetric: zero-sum game)."""
    names = list(dict.fromkeys([*summary.a, *summary.b]))
    cells: dict[tuple[str, str], str] = {}
    for r in summary.itertuples():
        cells[(r.a, r.b)] = f"{r.bb100:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]"
        cells[(r.b, r.a)] = f"{-r.bb100:+.1f} [{-r.hi:+.1f}, {-r.lo:+.1f}]"
    return pd.DataFrame([[cells.get((r, c), "-") for c in names] for r in names], index=names, columns=names)


# ---------------------------------------------------------------------- parallel, match-clustered runs

BotSpec = str | dict  # registry name, or dict(name=, step=, lead_lock=, params={field: value})


def build_bot(spec: BotSpec):
    if isinstance(spec, str):
        return registry.make(spec)
    from dataclasses import replace

    from apbot.strategy.bot import AuctionBot
    from apbot.strategy.params import StrategyParams, ladder

    params = replace(StrategyParams(), **spec.get("params", {}))
    return AuctionBot(ladder(spec["step"], spec.get("lead_lock")), params, name=spec["name"])


def spec_name(spec: BotSpec) -> str:
    return spec if isinstance(spec, str) else spec["name"]


def run_duplicate(job: tuple[BotSpec, BotSpec, int, int]) -> pd.DataFrame:
    """One duplicate match (both seat orders, fresh bots each half). Picklable worker entry point."""
    a, b, seed, n_hands = job
    cfg = GameConfig()
    halves = []
    for half, a_first_sb in ((0, True), (1, False)):
        bot_a = build_bot(a)
        df = play_match(bot_a, build_bot(b), cfg, n_hands, seed, a_first_sb)
        halves.append(df.assign(
            a=spec_name(a), b=spec_name(b), seed=seed, half=half,
            a_violations=df.attrs["a_violations"], b_violations=df.attrs["b_violations"],
            a_time_used=df.attrs["a_time_used"], a_repairs=getattr(bot_a, "repairs", 0),
        ))
    return pd.concat(halves, ignore_index=True)


def run_many(jobs: Sequence[tuple[BotSpec, BotSpec, int, int]], workers: int | None = None) -> pd.DataFrame:
    import os
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(workers or os.cpu_count()) as pool:
        return pd.concat(list(pool.map(run_duplicate, jobs, chunksize=1)), ignore_index=True)


def summarize_matches(games: pd.DataFrame, big_blind: int = 2) -> pd.DataFrame:
    """Per (A, B): bb/100 with a 95% CI computed over MATCHES (each duplicate match is one
    observation), because the bots adapt within a match and so hands inside one match are not
    independent. The per-deck CI (TDD §16's formula, which assumes independent deck pairs) and the
    naive non-duplicate CI are reported alongside for comparison."""
    rows = []
    for (a, b), m in games.groupby(["a", "b"], sort=False):
        per_match, per_deck = [], []
        for _, g in m.groupby("seed"):
            h0 = g[g.half == 0].sort_values("hand").a_delta.to_numpy()
            h1 = g[g.half == 1].sort_values("hand").a_delta.to_numpy()
            d = duplicate_scores(h0, h1)
            per_deck.append(d)
            per_match.append(d.mean())
        mu, lo, hi = bb_per_100(np.array(per_match), big_blind)
        _, dlo, dhi = bb_per_100(np.concatenate(per_deck), big_blind)
        _, nlo, nhi = bb_per_100(m.a_delta.to_numpy(), big_blind)
        hands = len(m)
        rows.append(dict(
            a=a, b=b, bb100=mu, lo=lo, hi=hi, matches=len(per_match), hands=hands,
            match_halfwidth=(hi - lo) / 2, deck_halfwidth=(dhi - dlo) / 2, naive_halfwidth=(nhi - nlo) / 2,
            sd_chips_per_hand=float(m.a_delta.std()),
            a_violations=int(m.a_violations.max()), b_violations=int(m.b_violations.max()),
            a_repairs=int(m.a_repairs.max()), a_max_time_s=float(m.a_time_used.max()),
        ))
    return pd.DataFrame(rows)


def main() -> None:  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("bots", nargs="+", choices=sorted(registry.BOTS))
    ap.add_argument("--hands", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    s = summarize(round_robin(args.bots, GameConfig(), args.hands, args.seed))
    print(win_matrix(s).to_string())
    print(s.to_string(index=False))


if __name__ == "__main__":  # pragma: no cover
    main()

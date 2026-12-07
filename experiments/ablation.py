"""Ablation ladder (strategy TDD §16): A0 -> A8, one component added per row, every row with the
same tuned parameters, the same seeds and the same opponents. Reports TRAIN and HELDOUT separately
(parameters were tuned on TRAIN only).

Writes results/ablation.csv (per row x opponent), results/ablation.md and results/ablation.png.
A8 includes the lead lock (§11), which trades chips for match wins; ``A8-nolock`` is the same bot
without it, for the bb/100 comparison.

Statistics. Every row plays the same decks (seeds 2000..), so for each row and seed the score is the
mean over a set's opponents of that duplicate match's bb/100, and the set average's CI is a Student-t
interval across seeds. The step gain A_k - A_(k-1) is computed per seed the same way and is PAIRED:
both rows saw identical cards against identical opponents, so the card luck cancels in the difference
(common random numbers) and the interval is far tighter than comparing two independent CIs. The
paired deltas are the ablation's actual test; the set averages show the level.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from _common import RESULTS, ladder_spec, tuned_params
from _plot import SERIES, TEXT2, plt, style

from apbot.registry import HELDOUT, TRAIN
from apbot.stats import mean_ci
from apbot.tournament import run_many, summarize_matches

ROWS = [f"A{k}" for k in range(9)] + ["A8-nolock"]
LABELS = {
    "A0": "A0 equity + pot odds + b*", "A1": "A1 + auction bonus (preflop)", "A2": "A2 + range update on bid",
    "A3": "A3 + who-won-the-card betting", "A4": "A4 + best-response bid", "A5": "A5 + anti-push + noise",
    "A6": "A6 + safe exploits", "A7": "A7 + change detection", "A8": "A8 + time manager + lead lock",
    "A8-nolock": "A8 without lead lock",
}


def specs() -> list[dict]:
    out = [ladder_spec(k) for k in range(9)]
    out.append(ladder_spec(8, lead_lock=False, name="A8-nolock"))
    return out


def per_seed(games: pd.DataFrame) -> pd.DataFrame:
    """Duplicate bb/100 of every (row, opponent, seed) match: rows x (opponent, seed)."""
    g = games.groupby(["a", "b", "seed", "hand"]).a_delta.mean()  # duplicate score per deck
    return (g.groupby(["a", "b", "seed"]).mean() * 100 / 2).unstack(["b", "seed"])


def set_mean(m: pd.DataFrame, opps) -> pd.DataFrame:
    """Per row: mean over ``opps`` per seed, then a t-interval across seeds."""
    by_seed = m[list(opps)].T.groupby(level="seed").mean().T  # rows x seeds
    out = [dict(a=a, **dict(zip(("bb100", "lo", "hi"), mean_ci(by_seed.loc[a]), strict=True))) for a in ROWS]
    return pd.DataFrame(out).set_index("a"), by_seed


def step_deltas(by_seed: pd.DataFrame) -> pd.DataFrame:
    """Paired gain of each row over the previous one (A8-nolock vs. A7)."""
    prev = {r: ROWS[i - 1] for i, r in enumerate(ROWS) if i}
    prev["A8-nolock"] = "A7"
    out = [dict(a=r, **dict(zip(("d", "dlo", "dhi"), mean_ci(by_seed.loc[r] - by_seed.loc[p]), strict=True)))
           for r, p in prev.items()]
    return pd.DataFrame(out).set_index("a")


def plot(train: pd.DataFrame, held: pd.DataFrame) -> None:
    style()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(ROWS))
    series = (("train opponents", train, -0.15), ("held-out opponents", held, 0.15))
    for k, (name, df, off) in enumerate(series):
        ax.errorbar(df.bb100, y + off, xerr=[df.bb100 - df.lo, df.hi - df.bb100], fmt="o", ms=8,
                    color=SERIES[k], ecolor=SERIES[k], elinewidth=2, capsize=0, label=name)
    ax.set_yticks(y, [LABELS[r] for r in ROWS])
    ax.invert_yaxis()
    ax.set_xlabel("duplicate bb/100, mean over opponents (95% CI)")
    ax.set_title("Ablation ladder: each row adds one component")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="center")  # the middle of the axis is empty: A8 (lead lock) sits near 0
    ax.tick_params(axis="y", colors=TEXT2)
    fig.savefig(RESULTS / "ablation.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=8)
    ap.add_argument("--hands", type=int, default=1000)
    args = ap.parse_args()
    t0 = time.time()
    opps = [*TRAIN, *HELDOUT]
    jobs = [(spec, opp, 2000 + m, args.hands)
            for spec in specs() for opp in opps for m in range(args.matches)]
    games = run_many(jobs)
    (RESULTS / "raw").mkdir(exist_ok=True)
    games.to_csv(RESULTS / "raw" / "ablation_hands.csv.gz", index=False)
    s = summarize_matches(games)
    s.to_csv(RESULTS / "ablation.csv", index=False)
    m = per_seed(games)
    (train, train_seed), (held, held_seed) = set_mean(m, TRAIN), set_mean(m, HELDOUT)
    dt, dh = step_deltas(train_seed), step_deltas(held_seed)
    piv = s.pivot(index="a", columns="b", values="bb100").loc[ROWS, opps].round(0).astype(int)
    fmt = lambda d: d.apply(lambda r: f"{r.bb100:+.0f} [{r.lo:+.0f}, {r.hi:+.0f}]", axis=1)  # noqa: E731
    dfmt = lambda d: d.apply(lambda r: f"{r.d:+.0f} [{r.dlo:+.0f}, {r.dhi:+.0f}]", axis=1)  # noqa: E731
    table = pd.DataFrame({"component": [LABELS[r] for r in ROWS], "train": fmt(train).values,
                          "held-out": fmt(held).values}, index=ROWS)
    table["step gain, train"] = dfmt(dt).reindex(ROWS).fillna("")
    table["step gain, held-out"] = dfmt(dh).reindex(ROWS).fillna("")
    pd.concat([train.add_prefix("train_"), held.add_prefix("held_"), dt.add_prefix("train_"),
               dh.add_prefix("held_")], axis=1).to_csv(RESULTS / "ablation_summary.csv")
    md = [f"# Ablation ({args.matches} duplicate {args.hands}-hand matches per row x opponent; "
          f"tuned params {tuned_params() or 'defaults'})", "",
          "Mean duplicate bb/100 over each opponent set, with a 95% Student-t CI across seeds. "
          "Step gain = this row minus the previous row (A8-nolock: minus A7), paired by seed.", "",
          table.to_markdown(), "",
          "Per opponent (bb/100):", "", piv.to_markdown(), "",
          f"Illegal actions (max over matches): {int(s.a_violations.max())}; "
          f"repairs: {int(s.a_repairs.max())}; "
          f"max clock used per 1000-hand match: {s.a_max_time_s.max():.1f} s", ""]
    (RESULTS / "ablation.md").write_text("\n".join(md))
    plot(train, held)
    print("\n".join(md))
    print(f"{len(jobs)} matches in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

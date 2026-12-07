"""Round robin with duplicate deals (strategy TDD §16 chart: win-rate matrix with CIs).

Bots: A0 (baseline strategy), the tuned final bot (A8 without the lead lock) and a set of baselines.
Writes results/tournament_summary.csv, results/win_matrix.md and results/win_matrix.png.
"""

from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
from _common import RESULTS, ladder_spec
from _plot import DIVERGING, TEXT, plt, style

from apbot.tournament import run_many, spec_name, summarize_matches

BASE = ["nit", "zero_bid", "maniac", "fixed20", "random", "check_call"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=6)
    ap.add_argument("--hands", type=int, default=1000)
    args = ap.parse_args()
    t0 = time.time()
    bots = [ladder_spec(8, lead_lock=False, name="final"), ladder_spec(0, params={}, name="A0"), *BASE]
    names = [spec_name(b) for b in bots]
    jobs = [(a, b, 3000 + m, args.hands)
            for a, b in itertools.combinations(bots, 2) for m in range(args.matches)]
    s = summarize_matches(run_many(jobs))
    s.to_csv(RESULTS / "tournament_summary.csv", index=False)
    val = np.full((len(names), len(names)), np.nan)
    cell = [["-"] * len(names) for _ in names]
    for r in s.itertuples():
        i, j = names.index(r.a), names.index(r.b)
        val[i, j], val[j, i] = r.bb100, -r.bb100
        cell[i][j] = f"{r.bb100:+.0f} [{r.lo:+.0f}, {r.hi:+.0f}]"
        cell[j][i] = f"{-r.bb100:+.0f} [{-r.hi:+.0f}, {-r.lo:+.0f}]"
    header = "| row vs col | " + " | ".join(names) + " |\n|---|" + "---|" * len(names) + "\n"
    body = "".join(f"| {n} | " + " | ".join(cell[i]) + " |\n" for i, n in enumerate(names))
    (RESULTS / "win_matrix.md").write_text(
        f"Duplicate bb/100 from the row bot's side, 95% CI over {args.matches} matches of {args.hands} hands "
        "(each played in both seat orders).\n\n" + header + body)

    style()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    lim = np.nanpercentile(np.abs(val), 90)
    im = ax.imshow(np.clip(val, -lim, lim), cmap=DIVERGING, vmin=-lim, vmax=lim)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                ax.text(j, i, f"{val[i, j]:+.0f}", ha="center", va="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    ax.set_title("Win-rate matrix: row bot's duplicate bb/100 vs. column bot")
    fig.colorbar(im, ax=ax, shrink=0.8, label=f"bb/100 (color clipped at ±{lim:.0f})")
    fig.savefig(RESULTS / "win_matrix.png")
    print((RESULTS / "win_matrix.md").read_text())
    print(f"{len(jobs)} matches in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

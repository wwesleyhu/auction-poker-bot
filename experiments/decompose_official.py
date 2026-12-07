"""Where do the chips go against GTO Wizard? Parses official-engine game logs and splits our result
by auction outcome (we won the card / they won / tie / no flop) and by how the hand ended
(showdown / we folded / they folded), plus our all-in bets.

    uv run python experiments/decompose_official.py report    # the fresh report matches
    uv run python experiments/decompose_official.py tune      # the mu-tuning matches

Writes results/official_<phase>_decomposition.md. bb/100 contribution = chips in that cell / all
hands / big blind * 100, so the cells sum to the overall win rate.
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd
from _common import RESULTS, ROOT

ALL_IN = 350  # a bet or raise-to of at least this many chips counts as (near) all-in (stacks are 400)


def parse(path) -> pd.DataFrame:
    text = path.read_text()
    me = re.search(r"A_\S+", text.splitlines()[0]).group(0)
    rows = []
    for block in text.split("\nRound #")[1:]:
        lines = block.splitlines()
        aw = [int(ln.split()[-1]) for ln in lines if ln.startswith(me + " awarded")]
        bets = [int(ln.split()[-1]) for ln in lines
                if ln.startswith((me + " bets", me + " raises to"))]
        rows.append(dict(
            bot=me[2:], delta=aw[0] if aw else 0,
            flop=any(ln.startswith("Flop") for ln in lines),
            we_won=any(ln.startswith(me + " won the auction") for ln in lines),
            they_won=any(ln.startswith("B_") and "won the auction" in ln for ln in lines),
            showdown=any(" shows " in ln for ln in lines),
            we_folded=any(ln == me + " folds" for ln in lines),
            all_in=any(b >= ALL_IN for b in bets)))
    return pd.DataFrame(rows)


def decompose(d: pd.DataFrame) -> pd.DataFrame:
    auction = np_select([d.we_won & d.they_won, d.we_won, d.they_won], ["tie", "we won", "they won"],
                        "no flop")
    end = np_select([d.showdown, d.we_folded], ["showdown", "we folded"], "they folded")
    g = d.assign(auction=auction, end=end).groupby(["auction", "end"]).delta.agg(["count", "mean", "sum"])
    g["bb100"] = g["sum"] / len(d) / 2 * 100
    return g.rename(columns={"count": "hands", "mean": "chips/hand"}).drop(columns="sum")


def np_select(conds, choices, default):
    return np.select([c.to_numpy() for c in conds], choices, default)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("tune", "report"))
    args = ap.parse_args()
    logs = sorted((ROOT / "results" / "raw" / "official").glob(f"{args.phase}*_vs_B_gtowizard/gamelog.txt"))
    d = pd.concat([parse(p) for p in logs], ignore_index=True)
    out = [f"# Chip decomposition vs GTO Wizard ({args.phase} matches)", ""]
    for bot, g in d.groupby("bot"):
        shoves = g[g.all_in]
        out += [f"## {bot}: {len(g)} hands, {g.delta.mean() / 2 * 100:+.1f} bb/100", "",
                decompose(g).round(2).to_markdown(), "",
                f"All-in bets: {len(shoves)} hands ({len(shoves) / len(g):.0%}); opponent folded on "
                f"{int((~shoves.showdown & ~shoves.we_folded).sum())}; net {shoves.delta.sum():+d} chips "
                f"({shoves.delta.sum() / len(g) / 2 * 100:+.1f} bb/100). "
                f"Auction share won on flops: {g[g.flop].we_won.mean():.0%}.", ""]
    (RESULTS / f"official_{args.phase}_decomposition.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()

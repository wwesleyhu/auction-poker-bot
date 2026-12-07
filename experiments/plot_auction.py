"""Bid vs. Delta scatter (strategy TDD §16 chart): our bids, and each opponent's bids from showdown data.

Our Delta is e_W - e_L vs. our conditioned range at bid time (from the bot's auction log). An
opponent's Delta is computed after the fact from its revealed pre-auction cards (showdown hands only,
a biased sample: TDD §13.3) against a random hand, 400 CRN rollouts each. Both bids as a fraction
of the pot entering the auction. Writes results/auction_bids.png and results/auction_bids.csv.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from _common import RESULTS, ladder_spec, tuned_params
from _plot import SERIES, plt, style

from apbot.core.config import GameConfig
from apbot.engine.match import play_match
from apbot.eval.equity import delta_vs_random
from apbot.tournament import build_bot

OPPS = ["fixed20", "bid0.5pot", "maniac", "zero_bid", "random", "nit"]


def collect(job) -> pd.DataFrame:
    opp, seed, hands = job
    bot = build_bot(ladder_spec(8, lead_lock=False, name="final"))
    play_match(bot, build_bot(opp), GameConfig(), hands, root_seed=seed)
    rng = np.random.default_rng(seed)
    rows = []
    for a in bot.auction_log:
        opp_delta = np.nan
        if a.get("opp_hole2"):
            opp_delta = float(delta_vs_random(np.array([a["opp_hole2"]], np.int8), a["flop"], 400, rng)[0])
        rows.append(dict(opponent=opp, pot=a["pot"], delta=a["delta"], bid=a["bid"], b_star=a["b_star"],
                         b_opt=a["b_opt"], opp_bid=a["opp_bid"], opp_delta=opp_delta))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=2)
    ap.add_argument("--hands", type=int, default=1000)
    ap.add_argument("--replot", action="store_true", help="redraw from results/auction_bids.csv")
    args = ap.parse_args()
    if args.replot:
        df = pd.read_csv(RESULTS / "auction_bids.csv")
    else:
        with ProcessPoolExecutor() as pool:
            jobs = [(o, 4000 + m, args.hands) for o in OPPS for m in range(args.matches)]
            df = pd.concat(pool.map(collect, jobs))
        df.to_csv(RESULTS / "auction_bids.csv", index=False)
    mu = tuned_params().get("mu", 1.0)
    style()
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    for ax, opp in zip(axes.ravel(), OPPS, strict=True):
        d = df[df.opponent == opp]
        sd = d.dropna(subset=["opp_delta"])
        ax.scatter(d.delta, d.bid / d.pot, s=9, alpha=0.35, color=SERIES[0], label="our bid", linewidths=0)
        ax.scatter(sd.opp_delta, sd.opp_bid / sd.pot, s=9, alpha=0.5, color=SERIES[1],
                   label="their bid (showdowns)", linewidths=0)
        grid = np.linspace(0, 0.6, 50)
        ax.plot(grid, grid / (1 - grid), color="#666666", lw=1, ls="--", label="b*/P = Δ/(1−Δ)  (μ = 1)")
        ax.plot(grid, mu * grid / (1 - grid), color="#666666", lw=1, ls=":",
                label=f"μ·b*/P  (tuned μ = {mu:g})")
        ax.set_title(f"vs. {opp}")
        ax.set_yscale("symlog", linthresh=1.0)
    for ax in axes[1]:
        ax.set_xlabel("Δ = e_W − e_L")
    for ax in axes[:, 0]:
        ax.set_ylabel("bid / pot (symlog)")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Auction bids against the value of the card")
    fig.savefig(RESULTS / "auction_bids.png")
    print(df.groupby("opponent")[["delta", "bid", "b_star", "opp_bid"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()

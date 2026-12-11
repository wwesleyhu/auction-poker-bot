"""Iterated best response in parameter space (docs/adaptive-opponents-tdd.md §12, optional).

[Canonical idea: iterated best response; fictitious play (Brown 1951) is its averaged version.]

    challenger_0 = final
    for k = 1..K:
        challenger_k = argmax over the grid of bb/100 vs. final_(k-1)
        final_k      = argmax over the grid of the tune.py objective vs. TRAIN + challenger_1..k

Both bots are strategy bots (``AuctionBot``); only their parameters move. The grid is mu (implied-odds
multiplier) x lambda_max (exploit weight cap), the two parameters the TDD §13 figure tracks; every
other parameter stays at final's tuned values. Rows use ladder step A7 (everything but the time
manager), as experiments/tune.py does: rollout counts are fixed, so a configuration's result
doesn't depend on how loaded the machine is, and every configuration plays the same decks (common
random numbers). final_0 is A7 with final's tuned parameters and design options (registry.FINAL_DESIGN).

Outputs: results/ibr.csv (every configuration's score per iteration), results/ibr.md (the chosen
parameters and challenger_k's edge over final_(k-1), a rough lower bound on final's exploitability
within this parameter space) and results/ibr.png (mu and lambda_max over iterations). A cycle in mu
(challengers alternating high/low) is the rock-paper-scissors outcome; convergence suggests an
equilibrium of the parameterized game.

    uv run python experiments/ibr.py --iterations 5 --matches 4
"""

from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import pandas as pd
from _common import RESULTS, ladder_spec, tuned_params
from _plot import SERIES, plt, style

from apbot.registry import FINAL_DESIGN, TRAIN
from apbot.strategy.params import StrategyParams
from apbot.tournament import run_many, summarize_matches

MU = (1.8, 4.2, 7.5, 14.0)
LAMBDA_MAX = (0.4, 0.8)


def spec(name: str, params: dict) -> dict:
    # FINAL_DESIGN (final v3's adopted options) so final_0 is the current final, minus the time manager.
    return ladder_spec(7, params={**tuned_params(), **FINAL_DESIGN, **params}, name=name)


def tune(tag: str, opponents: list, matches: int, hands: int, seed0: int, workers: int | None):
    """Best (mu, lambda_max) against ``opponents``: plain mean bb/100 for one opponent, otherwise
    tune.py's objective (mean over opponents of (bb/100 - mean over configs) / median match SE)."""
    configs = {
        f"{tag}:mu{mu}-lm{lm}": dict(mu=mu, lambda_max=lm) for mu, lm in itertools.product(MU, LAMBDA_MAX)
    }
    jobs = [
        (spec(n, p), opp, seed0 + s, hands)
        for n, p in configs.items()
        for opp in opponents
        for s in range(matches)
    ]
    s = summarize_matches(run_many(jobs, workers))
    piv = s.pivot(index="a", columns="b", values="bb100")
    if piv.shape[1] == 1:
        piv["score"] = piv.iloc[:, 0]
    else:
        se = s.groupby("b").match_halfwidth.median() / 1.96
        piv["score"] = ((piv - piv.mean()) / se).mean(axis=1)
    piv = piv.sort_values("score", ascending=False)
    best = piv.index[0]
    return configs[best], piv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=5, help="K <= 5 (TDD §12): each step is a grid search")
    ap.add_argument("--matches", type=int, default=4)
    ap.add_argument("--hands", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="smoke run into results/raw/ (nothing reportable)")
    args = ap.parse_args()
    out_dir = RESULTS
    if args.quick:
        args.iterations, args.matches, args.hands = 1, 1, 80
        out_dir = RESULTS / "raw"
        out_dir.mkdir(exist_ok=True)
    t0 = time.time()
    final_params = dict(
        mu=tuned_params().get("mu", StrategyParams().mu), lambda_max=StrategyParams().lambda_max
    )
    finals = [spec("final_0", final_params)]
    challengers: list[dict] = []
    log, scores = [dict(k=0, bot="final", **final_params, edge=np.nan)], []
    for k in range(1, args.iterations + 1):
        c_params, c_piv = tune(
            f"challenger_{k}", [finals[-1]], args.matches, args.hands, 9000 + 100 * k, args.workers
        )
        challengers.append(spec(f"challenger_{k}", c_params))
        edge = float(c_piv.score.iloc[0])  # challenger_k's bb/100 vs final_(k-1)
        f_params, f_piv = tune(
            f"final_{k}", [*TRAIN, *challengers], args.matches, args.hands, 9050 + 100 * k, args.workers
        )
        finals.append(spec(f"final_{k}", f_params))
        log += [
            dict(k=k, bot="challenger", **c_params, edge=edge),
            dict(k=k, bot="final", **f_params, edge=np.nan),
        ]
        scores += [c_piv.assign(k=k, role="challenger"), f_piv.assign(k=k, role="final")]
        print(
            f"k={k}: challenger {c_params} (+{edge:.0f} bb/100 vs final_{k - 1}); final {f_params}",
            flush=True,
        )
    out = pd.DataFrame(log)
    pd.concat(scores).to_csv(out_dir / "ibr.csv")
    (out_dir / "ibr.md").write_text(
        f"# Iterated best response ({args.iterations} iterations, grid mu {MU} x lambda_max {LAMBDA_MAX}, "
        f"{args.matches} duplicate {args.hands}-hand matches per cell, rows at ladder step A7)\n\n"
        "`edge` = challenger_k's duplicate bb/100 against final_(k-1): a rough lower bound on final's "
        "exploitability within this parameter space.\n\n" + out.to_markdown(index=False) + "\n"
    )
    style()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, par in zip(axes, ("mu", "lambda_max"), strict=True):
        for i, bot in enumerate(("final", "challenger")):
            d = out[out.bot == bot]
            ax.plot(d.k, d[par], "o-", color=SERIES[i], label=bot)
        ax.set(xlabel="iteration k", ylabel=par, title=f"{par} over iterations")
    axes[0].legend()
    fig.savefig(out_dir / "ibr.png")
    print(out.to_string(index=False))
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

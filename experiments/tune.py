"""Tune mu (implied-odds multiplier on b*) and kappa_a (auction bonus in preflop values) on the TRAIN
opponents only (strategy TDD §15). Writes results/tuning.csv and results/tuned_params.json.

The bot row used is A7 (everything except the time manager): its rollout counts are fixed, so the
runs are deterministic given the seeds, and every config plays the same decks (common random numbers).

Objective: the mean over opponents of (bb/100 - mean over configs) / SE, where SE is that opponent's
median match-clustered standard error. Dividing by the SD across configs instead (a plain z-score)
was tried first and is wrong: against opponents where the configs barely differ (check_call, nit)
it inflates a 2-chip difference to +-1 SD and lets noise pick the winner. Dividing by the SE scores
each difference by how distinguishable it is from noise.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time

from _common import RESULTS, TUNED, ladder_spec

from apbot.registry import TRAIN, TUNED_PATH
from apbot.tournament import run_many, summarize_matches

# The grid was extended from (1.0 .. 2.4) because the best value kept landing on its edge. With the
# original TRAIN set the objective rose without bound in mu, entirely because of fixed20 (a higher mu
# outbids its constant 20 more often); fixed100 was then moved into TRAIN (see registry.py).
MU = (1.0, 1.4, 1.8, 2.4, 3.2, 4.2, 5.6, 7.5, 10.0, 14.0)
KAPPA = (0.0, 0.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=4)
    ap.add_argument("--hands", type=int, default=1000)
    args = ap.parse_args()
    t0 = time.time()
    configs = {f"mu{mu}_k{k}": dict(mu=mu, kappa_a=k) for mu, k in itertools.product(MU, KAPPA)}
    jobs = [(ladder_spec(7, params, name=name), opp, 1000 + s, args.hands)
            for name, params in configs.items() for opp in TRAIN for s in range(args.matches)]
    s = summarize_matches(run_many(jobs))
    piv = s.pivot(index="a", columns="b", values="bb100")
    se = s.groupby("b").match_halfwidth.median() / 1.96
    z = (piv - piv.mean()) / se
    piv["score"] = z.mean(axis=1)
    piv = piv.sort_values("score", ascending=False)
    s.to_csv(RESULTS / "tuning.csv", index=False)
    best = piv.index[0]
    record = dict(params=configs[best], config=best, score=float(piv.score.iloc[0]),
                  opponents=list(TRAIN), matches=args.matches, hands=args.hands)
    TUNED.write_text(json.dumps(record, indent=2))
    TUNED_PATH.write_text(json.dumps(record, indent=2))  # shipped with the package for the "final" bot
    print(piv.round(1).to_string())
    print(f"best: {best} -> {configs[best]}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

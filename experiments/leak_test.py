"""Does our bid leak our hand? (strategy TDD §9.5 leak test)

For each auction, the label is our made-hand category on the flop (high card / one pair / two pair
or better, from our 2 hole cards + the flop); the features are the bid as a fraction of the pot and
log(1 + bid). A multinomial logistic regression is scored by 5-fold cross-validated accuracy and
compared with the majority-class base rate. Accuracy above base rate + 10 points counts as a leak.
Compared for A4 (no noise) and A5 (anti-push cap + bid noise). Writes results/leak_test.csv/.md.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from _common import RESULTS, ladder_spec
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from apbot.core.config import GameConfig
from apbot.engine.match import play_match
from apbot.eval.hand_eval import category_of, evaluate
from apbot.tournament import build_bot

OPPS = ["fixed20", "zero_bid", "random", "maniac"]


def collect(job) -> pd.DataFrame:
    step, opp, seed, hands = job
    bot = build_bot(ladder_spec(step))
    play_match(bot, build_bot(opp), GameConfig(), hands, root_seed=seed)
    rows = []
    for a in bot.auction_log:
        cat = category_of(evaluate(a["hole"] + a["flop"]))
        rows.append(dict(row=f"A{step}", opponent=opp, pot=a["pot"], bid=a["bid"], label=min(cat, 2)))
    return pd.DataFrame(rows)


def score(d: pd.DataFrame) -> dict:
    x = np.c_[d.bid / d.pot, np.log1p(d.bid)]
    y = d.label.to_numpy()
    base = np.bincount(y).max() / len(y)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    acc = cross_val_score(LogisticRegression(max_iter=1000), x, y, cv=cv).mean()
    return dict(n=len(y), base_rate=base, cv_accuracy=acc, lift=acc - base, leak=acc > base + 0.10)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=3)
    ap.add_argument("--hands", type=int, default=1000)
    args = ap.parse_args()
    jobs = [(k, o, 5000 + m, args.hands) for k in (4, 5) for o in OPPS for m in range(args.matches)]
    with ProcessPoolExecutor() as pool:
        df = pd.concat(pool.map(collect, jobs))
    rows = [dict(row=r, opponent="all", **score(g)) for r, g in df.groupby("row")]
    rows += [dict(row=r, opponent=o, **score(g)) for (r, o), g in df.groupby(["row", "opponent"])]
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "leak_test.csv", index=False)
    (RESULTS / "leak_test.md").write_text(
        "Predicting our flop hand category (high card / pair / two pair+) from our bid: 5-fold CV accuracy "
        "of a logistic regression vs. the majority-class base rate. Leak = accuracy > base + 10 points.\n\n"
        + out.round(3).to_markdown(index=False) + "\n")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

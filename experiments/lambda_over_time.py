"""Lambda over time against an opponent that switches strategy (strategy TDD §16 chart).

The opponent plays a calling station for 500 hands, then a nit. A6 (exploits, no change detection)
vs. A7 (+ two-window z-test). Mean lambda per hand over matches, plus where change triggers fired.
Writes results/lambda.png and results/lambda.csv.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from _common import RESULTS, ladder_spec
from _plot import SERIES, TEXT2, plt, style

from apbot.core.config import GameConfig
from apbot.engine.match import play_match
from apbot.stats import mean_ci
from apbot.tournament import build_bot


def collect(job):
    step, seed, hands = job
    bot = build_bot(ladder_spec(step))
    df = play_match(bot, build_bot("station->nit"), GameConfig(), hands, root_seed=seed)
    trig = [h for h, _, _ in bot.model.triggers]
    return step, np.array(bot.lambda_history), trig, df.a_delta.to_numpy(), seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=10)
    args = ap.parse_args()
    with ProcessPoolExecutor() as pool:
        res = list(pool.map(collect, [(k, 6000 + m, 1000) for k in (6, 7) for m in range(args.matches)]))
    style()
    fig, ax = plt.subplots(figsize=(8, 4))
    rows = []
    for i, step in enumerate((6, 7)):
        lam = np.mean([r[1] for r in res if r[0] == step], axis=0)
        chips_after = np.mean([r[3][500:].sum() for r in res if r[0] == step])
        trig = [t for r in res if r[0] == step for t in r[2]]
        rows.append(dict(row=f"A{step}", chips_after_switch=chips_after, triggers=len(trig),
                         median_trigger_hand=float(np.median(trig)) if trig else np.nan))
        ax.plot(np.arange(1, len(lam) + 1), lam, color=SERIES[i],
                label=f"A{step}" + (" (+ change detection)" if step == 7 else " (exploits only)"))
    ax.axvline(500, color=TEXT2, lw=1, ls="--")
    ax.text(510, 0.55, "opponent switches:\nstation → nit", color=TEXT2, va="top",
            fontsize=9)
    ax.set_xlabel("hand")
    ax.set_ylabel("λ (exploit weight), mean over matches")
    ax.set_title("Exploit weight against a strategy switch")
    ax.legend(loc="lower left")
    fig.savefig(RESULTS / "lambda.png")
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "lambda.csv", index=False)
    print(out.to_string(index=False))
    # Paired by seed (both rows play the same decks): chips after the switch, A7 minus A6
    after = {k: {r[4]: r[3][500:].sum() for r in res if r[0] == k} for k in (6, 7)}
    d = np.array([after[7][s] - after[6][s] for s in sorted(after[6])])
    m, lo, hi = mean_ci(d / 500 * 100 / 2)
    print(f"A7 - A6 after the switch: {m:+.1f} bb/100 [{lo:+.1f}, {hi:+.1f}] (paired over {len(d)} seeds)")


if __name__ == "__main__":
    main()

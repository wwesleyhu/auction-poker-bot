"""Matches against GTO Wizard's 2024 bot through the OFFICIAL engine (sockets, 30 s clock enforced,
eval7 showdowns), in two disjoint phases:

    uv run python experiments/official_benchmark.py tune     # choose mu on tuning matches
    uv run python experiments/official_benchmark.py report   # fresh matches for the headline

Why mu is chosen here: on the local TRAIN baselines the tuning objective rises with mu up to the
edge of every grid tried (1.0 .. 14, results/tuning.csv). Every baseline is passive after the flop,
so against them the third card is worth almost any price, and TRAIN can't identify mu. GTO Wizard's
bot is the only strong, non-passive opponent available, so mu is selected on its own set of matches
against it (``tune``) and the result is reported on separate, fresh matches (``report``). The engine
doesn't seed its deck, so every match is an independent sample: no deal is shared between phases.

Each match runs the unmodified engine in its own directory (results/raw/official/<phase><i>_...).
Matches are independent, not duplicate, so the CI is a Student-t interval over match results. A few
matches run at a time (each is two bot processes plus the engine) so clock use isn't distorted.

Every match is also scored all-in adjusted (official_logs.py): a called flop/turn all-in counts its
exact expectation instead of the realized +/-400. Same expectation, about half the CI width
(docs/gtowizard-diagnostics.md §1), so mu is selected on the adjusted mean; both are reported.

Writes results/official_<phase>.csv (one row per match) and results/official_<phase>.md.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from _common import RESULTS, ROOT
from official_logs import match_chips
from run_official_match import run

from apbot.registry import TUNED_PATH
from apbot.stats import mean_ci

GTOW_SRC = ROOT / "external" / "mitpoker-2024" / "csrc"
GTOW = ROOT / "build" / "mit_bots" / "gtowizard"
TUNE_MU = (1.8, 4.2, 7.5, 14.0)


def gtowizard_dir():
    """A bot directory that runs GTO Wizard's prebuilt binary with an empty build step. Their own
    commands.json re-runs cmake in their single build folder, which races when matches run in
    parallel. The binary finds data/ relative to its working directory, so cd into csrc first; the
    engine appends the port as the last argument, which bash -c receives as $0."""
    GTOW.mkdir(parents=True, exist_ok=True)
    run_cmd = f'cd "{GTOW_SRC}" && exec ./build/pokerbot "$0"'
    (GTOW / "commands.json").write_text(json.dumps({"build": [], "run": ["bash", "-c", run_cmd]}))
    return GTOW


def bot_dir(name: str):
    subprocess.run([str(ROOT / "scripts" / "build_mit_bot.sh"), name], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL)
    return ROOT / "build" / "mit_bots" / name


def play(phase: str, bots: list[str], matches: int, parallel: int, rounds: int) -> pd.DataFrame:
    jobs = [(name, bot_dir(name), i) for name in bots for i in range(matches)]

    def one(job):
        name, a, i = job
        r = run(a, GTOW, rounds, tag=f"{phase}{i:02d}_")
        return dict(phase=phase, bot=name, match=i, **r)

    with ThreadPoolExecutor(parallel) as pool:
        df = pd.DataFrame(list(pool.map(one, jobs)))
    # After the pool, one match at a time: the exact-equity evaluator is a numba parallel kernel and
    # numba's default threading layer aborts when it is entered from several Python threads at once.
    adj = [match_chips(ROOT / d / "gamelog.txt")[1] for d in df["dir"]]
    return df.assign(a_bb100_adj=[x / 2 / rounds * 100 for x in adj])


def summary(df: pd.DataFrame, title: str) -> list[str]:
    lines = [title, "", "| our bot | matches | bb/100 vs GTO Wizard | 95% CI (t, over matches) | "
             "all-in adjusted bb/100 | 95% CI | matches won | timeouts |",
             "|---|---|---|---|---|---|---|---|"]
    for name, g in df.groupby("bot", sort=False):
        m, lo, hi = mean_ci(g.a_bb100)
        ma, loa, hia = mean_ci(g.a_bb100_adj)
        lines.append(f"| {name} | {len(g)} | {m:+.1f} | [{lo:+.1f}, {hi:+.1f}] | {ma:+.1f} | "
                     f"[{loa:+.1f}, {hia:+.1f}] | {int((g.a_chips > 0).sum())}/{len(g)} | "
                     f"{int(g.timeout.sum())} |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("tune", "report"))
    ap.add_argument("--matches", type=int, default=None, help="per bot (default: tune 10, report 20)")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--bots", nargs="+", default=["final", "A0"], help="report phase: our bots to play")
    args = ap.parse_args()
    if not (GTOW_SRC / "build" / "pokerbot").exists():
        raise SystemExit("GTO Wizard bot not built: run scripts/build_gtowizard.sh")
    gtowizard_dir()
    t0 = time.time()
    head = f"engine-2024 @ 3473fac, {args.rounds}-hand matches, clock enforced"
    if args.phase == "tune":
        n = args.matches or 10
        df = play("tune", [f"final-mu{mu}" for mu in TUNE_MU], n, args.parallel, args.rounds)
        means = df.groupby("bot").a_bb100_adj.mean()
        best = str(means.idxmax())
        rec = json.loads(TUNED_PATH.read_text())
        rec["mu_selection"] = dict(method="highest all-in-adjusted mean bb/100 vs GTO Wizard, tuning matches",
                                   matches_per_value=n, train_best_mu=rec["params"]["mu"],
                                   means_adjusted={k: round(float(v), 1) for k, v in means.items()},
                                   means_actual={k: round(float(v), 1)
                                                 for k, v in df.groupby("bot").a_bb100.mean().items()})
        rec["params"]["mu"] = float(best.removeprefix("final-mu"))
        for path in (TUNED_PATH, RESULTS / "tuned_params.json"):
            path.write_text(json.dumps(rec, indent=2))
        lines = summary(df, f"# mu selection vs GTO Wizard 2024 (tuning matches; {head})")
        lines += ["", f"Selected: {best}. Written to src/apbot/data/tuned_params.json."]
    else:
        df = play("report", args.bots, args.matches or 20, args.parallel, args.rounds)
        lines = summary(df, f"# Official engine vs GTO Wizard 2024 (fresh matches; {head})")
    df.to_csv(RESULTS / f"official_{args.phase}.csv", index=False)
    lines += ["", f"({time.time() - t0:.0f} s)"]
    (RESULTS / f"official_{args.phase}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

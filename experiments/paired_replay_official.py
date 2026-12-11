"""Two bots' decisions on identical spots of the same official matches (a paired comparison).

Official-engine matches against GTO Wizard are not duplicate: each bot gets its own deals, so a
difference between two bots' 20-match means mixes decision differences with card luck (the CI on a
difference is about +-140 bb/100). This script removes the luck from the decision side. Every
report-phase log of either bot is replayed through BOTH bots with replay_official.replay_match,
which applies the LOGGED actions, so both bots face exactly the same spots, and records each bot's
own choice at each of them:

    unopened   postflop decisions with nothing to call (replay_match's rows): the chosen size and
               the equity estimate
    facing     postflop decisions facing a bet or raise (AuctionBot._postflop wrapped in the worker
               process): fold vs. continue and the equity estimate
    bids       auction bids (AuctionBot._bid wrapped): the amount and whether the anti-push cap bound

Spots are scored on true equity: our exact equity against GTO Wizard's actual hole cards on that
board (official_logs.exact_equity). For facing decisions, the value of continuing rather than folding
is e_true * (pot + cost) - cost (pot includes the bet; later betting ignored), and the paired
difference of the two bots' choices is summed per match and scaled to bb/100 over all hands.

Limits: a different choice changes what would have happened later in the hand, which the replay
cannot show (it continues with the logged action); the scoring is the immediate check-down value.
Bids and Monte Carlo rollouts are stochastic, so a bot replayed on its own logs does not reproduce
every logged bid; compare distributions of bids, not single bids.

    uv run python experiments/paired_replay_official.py [--bots final final-v1]

Writes results/official_report_paired_replay.md and results/official_report_paired_replay/*.csv.
Both bots must be the code that is current (replay_official's caveat); the logs may be from either.
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from _common import RESULTS, ROOT

from apbot.stats import mean_ci

OUT = RESULTS / "official_report_paired_replay"
LOGS = ROOT / "results" / "raw" / "official"
SIZES = {-1: "check", 0: "1/3 pot", 1: "2/3 pot", 2: "pot", 3: "all-in"}
BB = 2


def replay(job: tuple[str, str]) -> dict:
    """Replay one log through one bot; return its unopened, facing and bid records."""
    path, bot_name = job
    from official_logs import exact_equity, parse_log
    from replay_official import replay_match

    from apbot.strategy.bot import AuctionBot

    facing, bids, seq = [], [], defaultdict(int)
    post, bid = AuctionBot._postflop, AuctionBot._bid

    def post_w(self, info, view):
        act = post(self, info, view)
        if view.continue_cost > 0:
            k = (info.round_num, view.street)
            d = self.h.last_decision
            facing.append(
                dict(
                    hand=info.round_num,
                    street=view.street,
                    seq=seq[k],
                    cost=view.continue_cost,
                    pot=view.pot,
                    won=len(view.hole) == 3 and view.opp_n_hole == 2,
                    action=type(act).__name__,
                    e=d.equity if d else np.nan,
                )
            )
            seq[k] += 1
        return act

    def bid_w(self, info, view):
        act = bid(self, info, view)
        a = self.h.auction or {}
        bids.append(
            dict(hand=info.round_num, bid=act.amount, capped=bool(a.get("capped")), b_star=a.get("b_star"))
        )
        return act

    AuctionBot._postflop, AuctionBot._bid = post_w, bid_w
    try:
        unopened, ok, bad = replay_match(path, bot_name)
    finally:
        AuctionBot._postflop, AuctionBot._bid = post, bid
    match = Path(path).parent.name
    hands = {h["hand"]: h for h in parse_log(Path(path))}

    def e_true(hand: int, street: int) -> float:
        h = hands[hand]
        us = tuple(h["us"]) + ((h["us3"],) if h["us3"] is not None else ())
        them = tuple(h["them"]) + ((h["them3"],) if h["them3"] is not None else ())
        w, t, _ = exact_equity(us, them, tuple(h["board"][:street]))  # street = cards on the board
        return w + t / 2

    for r in unopened + facing:
        r.update(match=match, e_true=e_true(r["hand"], r["street"]))
    for r in bids:
        r.update(match=match, opp_bid=hands[r["hand"]]["bid_them"], logged_bid=hands[r["hand"]]["bid_us"])
    tag = dict(bot=bot_name, log_of=match.split("_A_")[1].split("_vs_")[0])
    return dict(
        unopened=[{**r, **tag} for r in unopened],
        facing=[{**r, **tag} for r in facing],
        bids=[{**r, **tag} for r in bids],
        ok=ok,
        bad=bad,
        hands=len(hands),
        match=match,
    )


def paired(df: pd.DataFrame, a: str, b: str, key: list[str]) -> pd.DataFrame:
    x = df[df.bot == a].set_index(key)
    y = df[df.bot == b].set_index(key)
    return x.join(y, how="inner", suffixes=(f"_{a}", f"_{b}"))


def ci(x) -> str:
    m, lo, hi = mean_ci(np.asarray(x, float))
    return f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bots", nargs=2, default=["final", "final-v1"], metavar=("A", "B"))
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    a, b = args.bots
    logs = sorted(p for n in (a, b) for p in LOGS.glob(f"report*_A_{n}_vs_B_gtowizard/gamelog.txt"))
    if not logs:
        raise SystemExit(f"no report logs for {a} or {b} under {LOGS}")
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        out = list(pool.map(replay, [(str(p), n) for p in logs for n in (a, b)]))
    ok, bad = sum(o["ok"] for o in out), sum(o["bad"] for o in out)
    n_hands = sum(o["hands"] for o in out) // 2  # each log replayed by both bots
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {k: pd.DataFrame([r for o in out for r in o[k]]) for k in ("unopened", "facing", "bids")}
    for k, f in frames.items():
        f.to_csv(OUT / f"{k}.csv", index=False)

    # unopened: chosen size and equity estimate on the same spots
    u = paired(frames["unopened"], a, b, ["match", "hand", "street"])
    uw = u[u[f"won_{a}"]]
    same = (uw[f"chosen_{a}"] == uw[f"chosen_{b}"]).mean()
    diff = uw[uw[f"chosen_{a}"] != uw[f"chosen_{b}"]]
    moves = (
        diff.groupby([f"chosen_{b}", f"chosen_{a}"])
        .agg(spots=(f"e_true_{a}", "size"), e_true=(f"e_true_{a}", "mean"))
        .sort_values("spots", ascending=False)
        .head(8)
        .round(3)
    )
    moves.index = [f"{b} {SIZES[i]} -> {a} {SIZES[j]}" for i, j in moves.index]

    # facing: fold vs continue, valued on true equity, paired per match
    f = paired(frames["facing"], a, b, ["match", "hand", "street", "seq"])
    cont_a, cont_b = f[f"action_{a}"] != "Fold", f[f"action_{b}"] != "Fold"
    value = f[f"e_true_{a}"] * (f[f"pot_{a}"] + f[f"cost_{a}"]) - f[f"cost_{a}"]
    f["delta"] = np.where(cont_a & ~cont_b, value, 0.0) - np.where(~cont_a & cont_b, value, 0.0)
    per_match = f.groupby(level="match").delta.sum() / (1000 * BB) * 100
    per_match = per_match.reindex([o["match"] for o in out]).drop_duplicates().fillna(0.0)
    fw = f[f[f"won_{a}"]]

    # bids
    bd = paired(frames["bids"], a, b, ["match", "hand"])
    own = bd[bd[f"log_of_{a}"] == b]

    def both(fmt: str, fn) -> str:
        """``fn(bot)`` for each bot, as "a / b"."""
        return f"{fn(a):{fmt}} / {fn(b):{fmt}}"

    def bias(fr: pd.DataFrame):
        return lambda n: (fr[f"e_{n}"] - fr[f"e_true_{n}"]).mean()

    same_cont = ((fw[f"action_{a}"] != "Fold") == (fw[f"action_{b}"] != "Fold")).mean()
    only_a = int((cont_a & ~cont_b & f[f"won_{a}"]).sum())
    only_b = int((~cont_a & cont_b & f[f"won_{a}"]).sum())
    rows = [
        ("hands replayed per bot (logs of both bots)", f"{n_hands}"),
        ("hands whose replayed chip result matches the log", f"{ok} of {ok + bad}"),
        ("unopened spots after winning the card", f"{len(uw)}"),
        ("  same choice", f"{same:.3f}"),
        (f"  bet rate, {a} / {b}", both(".3f", lambda n: (uw[f"chosen_{n}"] >= 0).mean())),
        (f"  equity estimate - true equity, {a} / {b}", both("+.3f", bias(uw))),
        ("facing-bet spots after winning the card", f"{len(fw)}"),
        ("  same fold/continue choice", f"{same_cont:.3f}"),
        (f"  continue rate, {a} / {b}", both(".3f", lambda n: (fw[f"action_{n}"] != "Fold").mean())),
        (f"  {a} continues where {b} folds; the reverse", f"{only_a}; {only_b}"),
        (f"  equity estimate - true equity, {a} / {b}", both("+.3f", bias(fw))),
        (
            f"value of {a}'s facing-bet choices minus {b}'s, bb/100 (all spots; 95% CI over matches)",
            ci(per_match),
        ),
        ("auctions", f"{len(bd)}"),
        (f"  anti-push cap bound, {a} / {b}", both(".3f", lambda n: bd[f"capped_{n}"].mean())),
        (f"  mean bid, {a} / {b}", both(".1f", lambda n: bd[f"bid_{n}"].mean())),
        (
            f"  would win the card vs. the logged opponent bid, {a} / {b}",
            both(".3f", lambda n: (bd[f"bid_{n}"] > bd[f"opp_bid_{n}"]).mean()),
        ),
        (
            f"  {b} replayed on its own logs reproduces its logged bid",
            f"{(own[f'bid_{b}'] == own[f'logged_bid_{b}']).mean():.3f}",
        ),
    ]
    lines = [
        f"# {a} vs. {b} on identical spots of the official report matches",
        "",
        "experiments/paired_replay_official.py. Every report log of either bot replayed through both bots; "
        "logged actions applied, so both face the same spots. True equity = exact equity against "
        "GTO Wizard's actual cards. Method and limits: the script's docstring.",
        "",
        pd.DataFrame(rows, columns=["quantity", "value"]).to_markdown(index=False),
        "",
        f"Unopened spots where the choice differs, after winning the card ({len(diff)} spots), "
        "most frequent first:",
        "",
        moves.to_markdown(),
        "",
        f"({time.time() - t0:.0f} s)",
    ]
    (RESULTS / "official_report_paired_replay.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Replay official-engine matches through our bot to read what it believed at each decision.

    uv run python experiments/replay_official.py report            # final's report matches
    uv run python experiments/replay_official.py tune --bot final-mu14.0

Each logged deal is rebuilt in the local rules port (same deck layout as the official engine; see
engine/holdem_auction.py). Both players' logged actions are fed in order. At each of OUR decisions
the bot is asked first (its betting.Decision, including the sizing trace, is recorded), then the
LOGGED action is applied, so its opponent model follows the real match. Fidelity check: every
rebuilt hand must end with the logged chip result.

Only meaningful when the bot code is the code that played the logs. Writes
results/official_<phase>_replay.csv: one row per postflop decision when not facing a bet.
"""

from __future__ import annotations

import argparse
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from _common import RESULTS, ROOT

SIZES = ("0.33", "0.66", "1.0", "allin")


def replay_match(path: str, bot_name: str) -> tuple[list[dict], int, int]:
    from official_logs import parse_log

    from apbot.core.config import GameConfig
    from apbot.core.rng import bot_rng
    from apbot.core.types import Bid, Call, Check, Fold, HandResult, MatchInfo, Raise
    from apbot.engine import holdem_auction as R
    from apbot.opponents.tracker import event_for
    from apbot.registry import make

    hands = parse_log(Path(path))
    match = Path(path).parent.name
    cfg = GameConfig()
    bot = make(bot_name)
    bot.new_match(cfg, bot_rng(zlib.crc32(match.encode()), 0))
    rows, ok, bad, bankroll, clock = [], 0, 0, 0, cfg.game_clock_s
    for h in hands:
        us = 0 if h["us_sb"] else 1
        deck: list[int | None] = [None] * 52
        hole = {us: tuple(h["us"]), 1 - us: tuple(h["them"])}
        deck[0:2], deck[2:4] = hole[0], hole[1]
        for i, c in enumerate(h["board"]):
            deck[4 + i] = c
        third = {us: h["us3"], 1 - us: h["them3"]}
        if third[0] is not None and third[1] is not None:  # tie: seat 0 gets deck[51], seat 1 deck[50]
            deck[51], deck[50] = third[0], third[1]
        elif third[us] is not None or third[1 - us] is not None:
            deck[51] = third[us] if third[us] is not None else third[1 - us]
        known = {c for c in deck if c is not None}
        rest = iter(c for c in range(52) if c not in known)
        deck_t = tuple(c if c is not None else next(rest) for c in deck)

        queue = {
            us: [e for e in h["events"] if e["who"] == "us"],
            1 - us: [e for e in h["events"] if e["who"] == "them"],
        }
        bids = {us: h["bid_us"], 1 - us: h["bid_them"]}
        state = R.initial_state(deck_t, cfg)
        bot.new_hand(MatchInfo(h["hand"], bankroll, clock), R.view(state, us, cfg))
        while isinstance(state, R.State):
            seat = state.active
            v = R.view(state, seat, cfg)
            if v.auction:
                logged = Bid(bids[seat])
            else:
                e = queue[seat].pop(0)
                kind = {"call": Call, "check": Check, "fold": Fold}.get(e["act"])
                logged = kind() if kind else Raise(e["to"])
            if seat == us:
                t0 = time.perf_counter()
                info = MatchInfo(h["hand"], bankroll, clock)
                bot.info = info
                bot._sync(v)
                if v.auction:
                    bot._bid(info, v)
                elif v.street == 0:
                    bot.preflop.decide(v, bot.h.opp_range, bot.model, bot.h.raised)
                else:
                    bot._postflop(info, v)
                    d = bot.h.last_decision
                    if v.continue_cost == 0 and d.detail is not None:
                        t = d.detail
                        rows.append(
                            dict(
                                match=match,
                                hand=h["hand"],
                                street=v.street,
                                pot=v.pot,
                                won=len(v.hole) == 3 and v.opp_n_hole == 2,
                                reason=d.reason,
                                e=d.equity,
                                best=t["best"],
                                chosen=t["chosen"],
                                ev_check=t["ev_check"],
                                bid_bin=bot.model.bid_bin,
                                bid_informative=bot.model.bid_informative,
                                bid_r2=bot.model.bid_r2,
                                bid_space=bot.model.bid_space,
                                folds_differ=bot.model.bid_folds_differ("fold_overbet"),
                                logged=type(logged).__name__,
                                logged_to=getattr(logged, "amount", None),
                                **{f"f_{s}": t["f"][i] for i, s in enumerate(SIZES)},
                                **{f"ec_{s}": t["e_c"][i] for i, s in enumerate(SIZES)},
                                **{f"ev_{s}": t["ev"][i] for i, s in enumerate(SIZES)},
                            )
                        )
                mine = event_for(v, logged)
                if mine is not None:
                    bot._on_event(mine, v.board, is_opp=False)
                if isinstance(logged, Raise):
                    bot.h.raised += 1
                bot.tracker.record(v, logged)
                clock -= time.perf_counter() - t0
            state = R.apply(state, logged, cfg)
        st = state.state
        n_board = 5 if state.showdown else st.street
        bot.hand_over(
            MatchInfo(h["hand"], bankroll, clock),
            HandResult(
                seat=us,
                deltas=state.deltas,
                bids=state.bids,
                street=st.street,
                my_hole=st.hands[us],
                opp_hole=st.hands[1 - us] if state.showdown else (),
                board=st.deck[4 : 4 + n_board],
            ),
        )
        same = state.deltas[us] == h["delta"]
        ok, bad = ok + same, bad + (not same)
        bankroll += h["delta"]
    return rows, ok, bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("tune", "report"))
    ap.add_argument("--bot", default="final")
    ap.add_argument("--logs", type=Path, default=ROOT / "results" / "raw" / "official")
    args = ap.parse_args()
    paths = [str(p) for p in sorted(args.logs.glob(f"{args.phase}*_A_{args.bot}_vs_B_gtowizard/gamelog.txt"))]
    if not paths:
        raise SystemExit(f"no {args.phase} logs for {args.bot} under {args.logs}")
    with ProcessPoolExecutor(min(10, len(paths))) as pool:
        out = list(pool.map(replay_match, paths, [args.bot] * len(paths)))
    ok, bad = sum(o[1] for o in out), sum(o[2] for o in out)
    print(f"hands reproduced exactly: {ok}; mismatched: {bad}")
    df = pd.DataFrame([r for o in out for r in o[0]])
    df.to_csv(RESULTS / f"official_{args.phase}_replay.csv", index=False)
    print(f"{len(df)} unopened postflop decisions -> results/official_{args.phase}_replay.csv")


if __name__ == "__main__":
    main()

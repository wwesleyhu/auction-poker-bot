"""Full-information diagnostics of official-engine matches vs GTO Wizard
(the tables of docs/gtowizard-diagnostics.md).

    uv run python experiments/diagnose_official.py report
    uv run python experiments/diagnose_official.py report \
        --logs results/v4_before_gtowizard_fixes/raw_official

For each of our bots: actual vs all-in-adjusted win rate (t-CI over matches); our flop bets after
winning the card by our made hand (fold rate, equity when called, result vs. a check-down
counterfactual); GTO Wizard's response by its own made hand; and everything by GTO Wizard's revealed
bid quartile. Check-down = we win their contribution with P(win) and lose ours with P(lose), with no
further betting. Writes results/official_<phase>_diagnostics.md.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from _common import RESULTS, ROOT

from apbot.stats import mean_ci

CAT = {0: "high card", 1: "pair", 2: "two pair", 3: "trips"}


def hand_rows(path: str) -> list[dict]:
    from official_logs import allin_adjusted, exact_equity, holes, made_category, parse_log

    match = Path(path).parent.name
    rows = []
    for h in parse_log(Path(path)):
        adj, ai = allin_adjusted(h)
        r = dict(
            match=match,
            bot=h["bot"],
            hand=h["hand"],
            delta=h["delta"],
            adj=adj,
            allin_street=ai,
            won=h["us3"] is not None and h["them3"] is None,
            flop="flop" in h["hdrs"],
        )
        if r["won"]:
            us, them = holes(h)
            fb, hd = tuple(h["board"][:3]), h["hdrs"]["flop"]
            pw, pt, pl = exact_equity(us, them, fb)
            fe = [e for e in h["events"] if e["street"] == "flop"]
            i = next((k for k, e in enumerate(fe) if e["who"] == "us" and e["act"] in ("bet", "raise")), None)
            reply = (
                next((x["act"] for x in fe[i + 1 :] if x["who"] == "them"), None) if i is not None else None
            )
            pre_pot = hd["us"] + hd["them"] - h["bid_them"]
            r.update(
                eq_flop=pw + pt / 2,
                checkdown=pw * hd["them"] - pl * hd["us"],
                cat_us=made_category(us, fb),
                cat_them=made_category(tuple(h["them"]), fb),
                bet=i is not None,
                bet_to=fe[i]["to"] if i is not None else np.nan,
                bet_allin=bool(fe[i]["all_in"]) if i is not None else False,
                pot=hd["us"] + hd["them"],
                reply=reply,
                bid_pot=h["bid_them"] / max(pre_pot, 1),
            )
        rows.append(r)
    return rows


def bb(x: float, n: int) -> float:
    return x / n / 2 * 100


def ci(d: pd.DataFrame, col: str) -> str:
    per = d.groupby("match")[col].sum() / d.groupby("match").size() / 2 * 100
    m, lo, hi = mean_ci(per.to_numpy())
    return f"{m:+.0f} [{lo:+.0f}, {hi:+.0f}]"


def section(name: str, d: pd.DataFrame) -> list[str]:
    n = len(d)
    w = d[d.won.astype(bool)]
    b = w[w.bet.astype(bool)]
    called = b.reply == "call"
    out = [
        f"## {name}: {d.match.nunique()} matches, {n} hands",
        "",
        f"Actual {ci(d, 'delta')} bb/100; all-in adjusted {ci(d, 'adj')}. "
        f"Won the card on {w.shape[0] / max(d.flop.sum(), 1):.0%} of flops; "
        f"bet {len(b) / max(len(w), 1):.0%} of those, "
        f"all-in {b.bet_allin.mean():.0%}, median bet {np.nanmedian(b.bet_to / b.pot):.1f}x pot. "
        f"GTO Wizard folded {(b.reply == 'fold').mean():.0%}; "
        f"our equity when called {b.eq_flop[called].mean():.3f}.",
        "",
    ]
    if len(b) == 0:
        return out
    g = b.assign(hand=b.cat_us.astype(int).map(lambda c: CAT.get(c, "straight+"))).groupby("hand")
    t = pd.DataFrame(
        dict(
            share=g.size() / len(b),
            all_in=g.bet_allin.mean(),
            fold=g.reply.apply(lambda s: (s == "fold").mean()),
            eq_called=g.apply(lambda x: x.eq_flop[x.reply == "call"].mean()),
            bet_bb100=g.adj.sum().map(lambda v: bb(v, n)),
            checkdown_bb100=g.checkdown.sum().map(lambda v: bb(v, n)),
        )
    )
    out += [
        "Our flop bets after winning the card, by our made hand (3 hole cards):",
        "",
        t.round(3).to_markdown(),
        "",
    ]
    g = b.assign(hand=b.cat_them.astype(int).map(lambda c: CAT.get(c, "straight+"))).groupby("hand")
    t = pd.DataFrame(dict(n=g.size(), call=g.reply.apply(lambda s: (s == "call").mean())))
    out += ["GTO Wizard's response by its made hand (2 hole cards):", "", t.round(3).to_markdown(), ""]
    q = pd.qcut(b.bid_pot, 4, duplicates="drop")
    g = b.groupby(q, observed=True)
    t = pd.DataFrame(
        dict(
            n=g.size(),
            pair_plus=g.cat_them.apply(lambda s: (s >= 1).mean()),
            call=g.reply.apply(lambda s: (s == "call").mean()),
            eq_called=g.apply(lambda x: x.eq_flop[x.reply == "call"].mean()),
            bet_bb100=g.adj.sum().map(lambda v: bb(v, n)),
        )
    )
    out += ["By GTO Wizard's bid / pot quartile:", "", t.round(3).to_markdown(), ""]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("tune", "report"))
    ap.add_argument("--logs", type=Path, default=ROOT / "results" / "raw" / "official")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    paths = [str(p) for p in sorted(args.logs.glob(f"{args.phase}*_vs_B_gtowizard/gamelog.txt"))]
    with ProcessPoolExecutor(min(10, len(paths))) as pool:
        d = pd.DataFrame([r for rows in pool.map(hand_rows, paths) for r in rows])
    out = [f"# Diagnostics vs GTO Wizard ({args.phase} matches, {args.logs.resolve().relative_to(ROOT)})", ""]
    for bot, g in d.groupby("bot", sort=False):
        out += section(bot, g)
    path = args.out or RESULTS / f"official_{args.phase}_diagnostics.md"
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

"""Deeper diagnostics behind docs/adversarial-evaluation.md §3.3: mechanisms, not just outcomes.

No bot code is changed. Bots are built from the frozen record exactly as in adversarial.py; this
script only *observes* them, by wrapping methods on the instances (and ``betting.decide``) inside its
own worker processes. Variants are parameter overrides of the frozen ``final``, never code edits.

  auction   §3.3.1  Why final breaks even against the sniper. Variants final / final-binned /
            final-mu1.8 / final-mu1 vs. sniper and made_hand. Records, per auction, final's own
            estimate of the card's value (e_W, e_L against its range) and the *true* value against the
            opponent's actual hole cards (recorded from the opponent's new_hand), so the gap between
            what final thinks the card is worth and what it is worth can be measured, split by who won
            the card and by how high the opponent bid (adverse selection).
  antipush  §3.3.2  Which half of A5 costs chips against overbidders: the cap (rho_0) or the bid noise
            (eta). 2 x 2 factorial vs. switch_bid, fixed100, bid_everything, pusher, sniper, made_hand.
  raises    §3.3.3  Why final's fold rate to raises after winning the card climbs. Every decision in
            the spot is recorded with final's equity estimate, the pot odds, the raise-rate statistic
            that sets the width of the raiser's range, and the range's effective size; plus final's
            true equity against counter_cbet's actual cards.
  field     §3.4   Side effects of the two candidate auction levers (bid binning, mu = 1.8) against the
            local baselines and the ADVERSARIAL set. The local field cannot tune mu (README): this
            only shows what each lever costs where it can be measured.

    uv run python experiments/adversarial_deep.py [--only auction raises ...] [--matches N]

Writes results/adversarial/deep.md and deep_*.csv. Seeds 9300+ (auction), 9400+ (antipush),
7400+ (raises: the raises section's seeds), 9500+ (field).
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from adversarial import OUT, ci_str, final_spec, freeze, match_scores
from freeze_final import check

from apbot.core.config import GameConfig
from apbot.core.types import Fold
from apbot.engine.match import play_match
from apbot.eval.equity import AuctionEquities, _ExplicitRange, equity_pair_crn, equity_samples
from apbot.registry import ADVERSARIAL, BASELINES
from apbot.strategy import betting
from apbot.strategy.value_of_info import with_implied_odds
from apbot.tournament import build_bot, spec_name

CHECKS = ("auction", "antipush", "raises", "field")
HANDS = 1000
N_TRUE = 600  # rollouts for each true-equity evaluation (one opponent combo: SE <= 0.02)


# ---------------------------------------------------------------------- instrumented worker


def _explicit(hole2) -> _ExplicitRange:
    return _ExplicitRange(np.array([sorted(int(c) for c in hole2)], np.int8), np.ones(1))


def rec_match(job) -> tuple[pd.DataFrame, list[dict]]:
    """One duplicate match with final's auction log, the opponent's hole cards and (optionally) every
    decision final takes after winning the card, betting and being raised. Picklable worker."""
    a_spec, b_spec, seed, hands, spots = job
    games, out = [], []
    for half, a_first_sb in ((0, True), (1, False)):
        a, b = build_bot(a_spec), build_bot(b_spec)
        opp_hole: dict[int, tuple[int, int]] = {}
        cur = {"hand": 0}
        spot_rows: list[dict] = []

        b_new_hand = b.new_hand

        def b_hook(info, view, _orig=b_new_hand, _store=opp_hole):
            _store[info.round_num] = tuple(view.hole[:2])
            return _orig(info, view)

        b.new_hand = b_hook
        a_new_hand = a.new_hand

        def a_hook(info, view, _orig=a_new_hand, _cur=cur):
            _cur["hand"] = info.round_num
            return _orig(info, view)

        a.new_hand = a_hook
        orig_decide = betting.decide

        def decide(view, ctx, _orig=orig_decide, _rows=spot_rows, _cur=cur):
            d = _orig(view, ctx)
            if (
                spots
                and view.continue_cost > 0
                and len(view.hole) == 3
                and view.opp_n_hole == 2
                and view.pips[view.seat] > 0
            ):
                w = ctx.opp_range.w / ctx.opp_range.w.sum()
                cost = view.continue_cost
                _rows.append(
                    dict(
                        hand=_cur["hand"],
                        street=view.street,
                        hole=list(view.hole),
                        board=list(view.board),
                        e=d.equity,
                        pot_odds=cost / (view.pot + cost),
                        raise_over_pot=cost / max(view.pot - cost, 1),
                        reason=d.reason,
                        fold=isinstance(d.action, Fold),
                        q_raise=ctx.model.raise_rate(),  # the q the range update used (pooled by default)
                        eps=ctx.model.contamination if ctx.params.raise_contamination else 0.0,
                        n_raise=ctx.model.n_eff("raise_vs_bet"),
                        range_size=float(1.0 / np.sum(w * w)),  # effective number of combos
                    )
                )
            return d

        betting.decide = decide
        try:
            df = play_match(a, b, GameConfig(), hands, seed, a_first_sb)
        finally:
            betting.decide = orig_decide
        games.append(df.assign(a=spec_name(a_spec), b=spec_name(b_spec), seed=seed, half=half))
        keys = (
            "hand",
            "pot",
            "b_star",
            "delta",
            "eq_win",
            "eq_lose",
            "b_opt",
            "bid",
            "opp_bid",
            "capped",
            "hole",
            "flop",
            "push_pi",
            "push_rho",
            "push_z",
        )
        out.append(
            dict(
                a=spec_name(a_spec),
                b=spec_name(b_spec),
                seed=seed,
                half=half,
                auctions=[{k: x.get(k) for k in keys} for x in getattr(a, "auction_log", [])],
                opp_hole=opp_hole,
                spots=spot_rows,
                trace=getattr(b, "trace", None),
            )
        )
    return pd.concat(games, ignore_index=True), out


def run(jobs, workers=None):
    with ProcessPoolExecutor(workers) as pool:
        res = list(pool.map(rec_match, jobs, chunksize=1))
    return pd.concat([g for g, _ in res], ignore_index=True), [d for _, ds in res for d in ds]


def paired(score: pd.Series, a: str, base: str, opp: str) -> str:
    x = score.xs((a, opp), level=("a", "b"))
    y = score.xs((base, opp), level=("a", "b")).reindex(x.index)
    return ci_str((x - y).to_numpy())


# ---------------------------------------------------------------------- auction (§3.3.1)


def _true_auction_values(task) -> list[tuple[float, float]]:
    rng = np.random.default_rng(task[0])
    out = []
    for hole, flop, opp in task[1]:
        eq = equity_pair_crn(hole, flop, _explicit(opp), N_TRUE, rng)
        out.append((eq.eq_win, eq.eq_lose))
    return out


def _auction_frame(diags, games, mu_of: dict[str, float]) -> pd.DataFrame:
    chips = games.set_index(["a", "b", "seed", "half", "hand"]).a_delta
    rows = []
    for d in diags:
        for x in d["auctions"]:
            if x.get("eq_win") is None or x.get("opp_bid") is None:
                continue  # fallback (table) bids carry no equities
            opp = d["opp_hole"].get(x["hand"])
            v = with_implied_odds(AuctionEquities(x["eq_win"], x["eq_lose"], 0.0, 0, 0.0), mu_of[d["a"]])
            rows.append(
                dict(
                    a=d["a"],
                    b=d["b"],
                    seed=d["seed"],
                    half=d["half"],
                    hand=x["hand"],
                    pot=x["pot"],
                    bid=x["bid"],
                    opp_bid=x["opp_bid"],
                    b_star=x["b_star"],
                    delta_est=x["eq_win"] - x["eq_lose"],
                    e_w_valued=v.eq_win,  # the e_W the bid optimizer uses (after the mu transform)
                    hole=x["hole"],
                    flop=x["flop"],
                    opp=opp,
                    chips=chips.loc[(d["a"], d["b"], d["seed"], d["half"], x["hand"] - 1)],
                )
            )
    df = pd.DataFrame(rows)
    # Both all-in preflop (pot = both stacks): bids are forced to 0-0, both get a card. That is a
    # preflop all-in, not an auction outcome; it was mislabeled "tie" in the first run (doc §5).
    allin = df.pot >= 2 * GameConfig().starting_stack
    df["outcome"] = np.select(
        [allin, df.bid > df.opp_bid, df.bid < df.opp_bid], ["all-in preflop", "won", "lost"], "tie"
    )
    return df


def _with_true(au: pd.DataFrame) -> pd.DataFrame:
    items = list(zip(au.hole, au.flop, au.opp, strict=True))
    chunks = [(20261211 + i, items[i : i + 400]) for i in range(0, len(items), 400)]
    with ProcessPoolExecutor() as pool:
        vals = [v for part in pool.map(_true_auction_values, chunks) for v in part]
    au = au.copy()
    au["e_w_true"], au["e_l_true"] = zip(*vals, strict=True)
    au["delta_true"] = au.e_w_true - au.e_l_true
    d = au.delta_true.clip(0, 0.99)
    au["b_star_true"] = au.pot * d / (1 - d)
    return au


def chk_auction(matches: int) -> list[str]:
    mu0 = freeze()["params"]["mu"]
    variants = [
        (final_spec("final"), mu0),
        (final_spec("final-binned", bid_binning=True), mu0),
        (final_spec("final-mu1.8", mu=1.8), 1.8),
        (final_spec("final-mu1", mu=1.0), 1.0),
    ]
    mu_of = {spec_name(v): m for v, m in variants}
    opps = ("sniper", "made_hand")
    jobs = [(v, o, 9300 + m, HANDS, False) for v, _ in variants for o in opps for m in range(matches)]
    games, diags = run(jobs)
    score = match_scores(games)
    au = _with_true(_auction_frame(diags, games, mu_of))
    au.drop(columns=["hole", "flop", "opp"]).to_csv(OUT / "deep_auctions.csv.gz", index=False)
    n_hands = games.groupby(["a", "b"]).size()

    rows = []
    for v, _ in variants:
        name = spec_name(v)
        for o in opps:
            a = au[(au.a == name) & (au.b == o)]
            nh = n_hands[(name, o)]
            won = a[a.outcome == "won"]
            rows.append(
                dict(
                    final=name,
                    opp=o,
                    bb100=ci_str(score.xs((name, o), level=("a", "b")).to_numpy()),
                    vs_final="" if name == "final" else paired(score, name, "final", o),
                    won_card=round((a.outcome == "won").mean(), 3),
                    tie=round((a.outcome == "tie").mean(), 3),
                    bid_over_pot=round((a.bid / a.pot).median(), 2),
                    share_valued_above_1=round((a.e_w_valued > 1).mean(), 3),
                    price_paid_over_pot=round((won.opp_bid / won.pot).mean(), 2),
                    won_bb100=round(won.chips.sum() / nh * 50),
                    lost_bb100=round(a[a.outcome == "lost"].chips.sum() / nh * 50),
                    tie_bb100=round(a[a.outcome == "tie"].chips.sum() / nh * 50),
                    allin_preflop_bb100=round(a[a.outcome == "all-in preflop"].chips.sum() / nh * 50),
                )
            )
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / "deep_auction_summary.csv", index=False)

    # value estimate vs. truth, final at its frozen mu, by outcome and by the opponent's bid
    f = au[au.a == "final"].copy()
    rows = []
    for o in opps:
        g = f[f.b == o]
        for oc in ("won", "lost", "tie"):
            h = g[g.outcome == oc]
            if len(h) < 20:
                continue
            rows.append(
                dict(
                    opp=o,
                    outcome=oc,
                    n=len(h),
                    delta_est=round(h.delta_est.mean(), 3),
                    delta_true=round(h.delta_true.mean(), 3),
                    est_minus_true=ci_str((h.delta_est - h.delta_true).to_numpy(), 3),
                    e_w_true=round(h.e_w_true.mean(), 3),
                    overpaid_vs_true_bstar=round((h.opp_bid > h.b_star_true).mean(), 3)
                    if oc == "won"
                    else np.nan,
                )
            )
    t2 = pd.DataFrame(rows)
    # adverse selection: true value of the card to final, by the opponent's bid / pot quintile
    s = f[f.b == "sniper"].copy()
    s["opp_bid_q"] = pd.qcut(
        (s.opp_bid / s.pot).rank(method="first"), 5, labels=[f"Q{i}" for i in range(1, 6)]
    )
    t3 = (
        s.groupby("opp_bid_q", observed=True)
        .apply(
            lambda h: pd.Series(
                dict(
                    opp_bid_over_pot=round((h.opp_bid / h.pot).median(), 2),
                    final_bid_over_pot=round((h.bid / h.pot).median(), 2),
                    final_won=round((h.outcome == "won").mean(), 3),
                    delta_est=round(h.delta_est.mean(), 3),
                    delta_true=round(h.delta_true.mean(), 3),
                    chips_per_auction=round(h.chips.mean(), 1),
                )
            ),
            include_groups=False,
        )
        .reset_index()
    )
    # where final loses when it wins the card: split by whether its valuation said "any price is fine"
    w = f[(f.b == "sniper") & (f.outcome == "won")]
    t4 = pd.DataFrame(
        [
            dict(
                valuation=lab,
                share_of_won=round(len(h) / len(w), 3),
                price_over_pot=round((h.opp_bid / h.pot).mean(), 2),
                price_over_true_bstar=round((h.opp_bid / h.b_star_true.clip(lower=1)).median(), 2),
                chips_per_auction=round(h.chips.mean(), 1),
                delta_true=round(h.delta_true.mean(), 3),
            )
            for lab, h in (
                ("e_W' > 1 (any price looks profitable)", w[w.e_w_valued > 1]),
                ("e_W' <= 1", w[w.e_w_valued <= 1]),
            )
        ]
    )
    return [
        "## 1. The auction against a sound bidder (§3.3.1)",
        "",
        f"{matches} duplicate matches per cell, seeds 9300+. bb/100 is duplicate; "
        "`vs_final` is paired by seed. "
        "The *_bb100 columns are non-duplicate chips in auctions by outcome, per 100 hands of the whole "
        "match. `share_valued_above_1` = auctions where the e_W the bid optimizer uses (after the mu "
        "transform) exceeds 1, i.e. it scores winning at any price as profitable.",
        "",
        t1.to_markdown(index=False),
        "",
        "final (frozen mu) only: its estimate of the card's value, Delta = e_W - e_L against its range, "
        "versus "
        f"the true Delta against the opponent's actual hole cards ({N_TRUE} rollouts each). "
        "`overpaid_vs_true_bstar` = share of won cards whose price exceeded the true break-even bid (no "
        "implied odds).",
        "",
        t2.to_markdown(index=False),
        "",
        "Against the sniper, by the sniper's bid / pot quintile (adverse selection: does a high opposing bid "
        "mean the card is worth less to final than final thinks?):",
        "",
        t3.to_markdown(index=False),
        "",
        "Cards final won from the sniper, split by its valuation:",
        "",
        t4.to_markdown(index=False),
        "",
    ]


# ---------------------------------------------------------------------- anti-push (§3.3.2)


def chk_antipush(matches: int) -> list[str]:
    variants = [
        final_spec("final"),
        final_spec("final-nocap", rho0=1.0),
        final_spec("final-eta0", eta=0.0),
        final_spec("final-nocap-eta0", rho0=1.0, eta=0.0),
    ]
    opps = ("switch_bid", "fixed100", "bid_everything", "pusher", "sniper", "made_hand")
    jobs = [(v, o, 9400 + m, HANDS, False) for v in variants for o in opps for m in range(matches)]
    games, diags = run(jobs)
    score = match_scores(games)
    capped = (
        pd.DataFrame(
            [
                dict(a=d["a"], b=d["b"], capped=np.mean([bool(x["capped"]) for x in d["auctions"]] or [0]))
                for d in diags
            ]
        )
        .groupby(["a", "b"])
        .capped.mean()
    )
    rows = []
    for o in opps:
        r = dict(
            opponent=o,
            final=ci_str(score.xs(("final", o), level=("a", "b")).to_numpy()),
            final_capped=round(capped[("final", o)], 3),
        )
        for v in variants[1:]:
            n = spec_name(v)
            r[f"{n} - final"] = paired(score, n, "final", o)
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "deep_antipush.csv", index=False)
    return [
        "## 2. Anti-push cap vs. bid noise (§3.3.2)",
        "",
        f"2 x 2 factorial on the frozen final: cap off = rho_0 = 1 (never triggers), noise off = eta = 0. "
        f"{matches} duplicate matches per cell, seeds 9400+, differences paired by seed. "
        "`final_capped` = share "
        "of final's auctions where the cap bound.",
        "",
        t.to_markdown(index=False),
        "",
    ]


# ---------------------------------------------------------------------- raises (§3.3.3)


def _true_spot_equity(task) -> list[float]:
    rng = np.random.default_rng(task[0])
    return [
        float(equity_samples(hole, board, _explicit(opp), N_TRUE, rng, opp_n_hole=2).x.mean())
        for hole, board, opp in task[1]
    ]


def chk_raises(matches: int, spec: dict | None = None) -> list[str]:
    """The raise-spot diagnostic for ``spec`` (default: the frozen final), so a variant can be
    measured against the same yardstick (estimate vs. true equity, wrong folds)."""
    spec = spec if spec is not None else final_spec()
    label = spec_name(spec)
    jobs = [(spec, "counter_cbet", 7400 + m, HANDS, True) for m in range(matches)]
    _, diags = run(jobs)
    rows = []
    for d in diags:
        for s in d["spots"]:
            rows.append(dict(seed=d["seed"], half=d["half"], opp=d["opp_hole"].get(s["hand"]), **s))
    sp = pd.DataFrame(rows)
    items = list(zip(sp.hole, sp.board, sp.opp, strict=True))
    chunks = [(20261212 + i, items[i : i + 300]) for i in range(0, len(items), 300)]
    with ProcessPoolExecutor() as pool:
        sp["e_true"] = [v for part in pool.map(_true_spot_equity, chunks) for v in part]
    sp["block"] = pd.cut(
        sp.hand, [0, 250, 500, 750, 1000], labels=["1-250", "251-500", "501-750", "751-1000"]
    )
    sp["correct_fold"] = sp.e_true < sp.pot_odds  # a fold is right iff true equity is below pot odds
    sp.drop(columns=["hole", "board", "opp"]).to_csv(OUT / "deep_raise_spots.csv.gz", index=False)

    # counter_cbet's actual raise frequency over bets when final won the card (its own trace)
    tr = []
    for d in diags:
        for t in d["trace"] or []:
            if t["opp_won_card"] and t["spots"]:
                tr.append(dict(hand=t["hand"], spots=t["spots"], raises=t["raises"]))
    tr = pd.DataFrame(tr)
    tr["block"] = pd.cut(
        tr.hand, [0, 250, 500, 750, 1000], labels=["1-250", "251-500", "501-750", "751-1000"]
    )
    freq = tr.groupby("block", observed=True).apply(
        lambda h: h.raises.sum() / h.spots.sum(), include_groups=False
    )

    g = sp.groupby("block", observed=True)
    t = pd.DataFrame(
        dict(
            decisions=g.size(),
            fold_rate=g.fold.mean().round(3),
            e_est=g.e.mean().round(3),
            e_true=g.e_true.mean().round(3),
            est_minus_true=(g.e.mean() - g.e_true.mean()).round(3),
            wrong_folds_per_decision=g.apply(
                lambda h: (h.fold & ~h.correct_fold).mean(), include_groups=False
            ).round(3),
            pot_odds=g.pot_odds.mean().round(3),
            q_raise_vs_bet=g.q_raise.mean().round(3),
            eps=g.eps.mean().round(3),
            counter_cbet_raise_freq_in_spot=freq.round(3),
            range_size_combos=g.range_size.median().round(0),
            raise_over_pot=g.raise_over_pot.median().round(2),
            folds_that_were_right=g.apply(
                lambda h: h[h.fold].correct_fold.mean(), include_groups=False
            ).round(3),
            calls_that_were_right=g.apply(
                lambda h: (~h[~h.fold].correct_fold).mean(), include_groups=False
            ).round(3),
        )
    ).reset_index()
    # what a fold costs: chips given up by folding with e_true > pot odds, per decision
    sp["fold_regret"] = np.where(
        sp.fold & ~sp.correct_fold, sp.e_true - sp.pot_odds, 0.0
    )  # in units of (pot + cost)
    by_street = (
        sp.groupby("street")
        .agg(
            decisions=("fold", "size"),
            fold_rate=("fold", "mean"),
            e_est=("e", "mean"),
            e_true=("e_true", "mean"),
        )
        .round(3)
    )
    corr = np.corrcoef(sp.hand, sp.q_raise)[0, 1]
    return [
        f"## 3. Why {label} folds more to raises over the match (§3.3.3)",
        "",
        f"Every decision {label} made after winning the card, betting and being raised; {matches} duplicate "
        "matches, seeds 7400+ (the raises section's). `e_est` = final's equity estimate against its range "
        "(the number its call/fold rule uses), `e_true` = equity against counter_cbet's actual hole cards. "
        "`q_raise_vs_bet` = final's estimate of the opponent's raise-over-bet rate, which sets how narrow "
        "the raiser's range is taken to be (action_likelihood: a raise puts the raiser in the top q of its "
        "range). `counter_cbet_raise_freq_in_spot` = its actual raises per bet faced after final won the "
        "card. `folds_that_were_right` = share of folds with e_true below pot odds.",
        "",
        t.to_markdown(index=False),
        "",
        f"Correlation between hand number and q_raise_vs_bet: {corr:+.2f}.",
        "",
        "By street:",
        "",
        by_street.to_markdown(),
        "",
    ]


# ---------------------------------------------------------------------- field (§3.4)


def chk_field(matches: int) -> list[str]:
    variants = [
        final_spec("final"),
        final_spec("final-binned", bid_binning=True),
        final_spec("final-mu1.8", mu=1.8),
    ]
    opps = (*BASELINES, *ADVERSARIAL)
    jobs = [(v, o, 9500 + m, HANDS, False) for v in variants for o in opps for m in range(matches)]
    games, _ = run(jobs)
    score = match_scores(games)
    rows = []
    for o in opps:
        r = dict(
            opponent=o,
            set="adversarial" if o in ADVERSARIAL else "baseline",
            final=round(score.xs(("final", o), level=("a", "b")).mean()),
        )
        for v in variants[1:]:
            r[f"{spec_name(v)} - final"] = paired(score, spec_name(v), "final", o)
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "deep_field.csv", index=False)

    def pooled(names, v):
        per = []
        for m in range(matches):
            x = [score.loc[(spec_name(v), o, 9500 + m)] - score.loc[("final", o, 9500 + m)] for o in names]
            per.append(np.mean(x))
        return ci_str(per)

    summary = [
        f"- {spec_name(v)} - final, mean over {lab}: {pooled(names, v)}"
        for v in variants[1:]
        for lab, names in (("baselines", BASELINES), ("ADVERSARIAL", ADVERSARIAL))
    ]
    return [
        "## 4. Side effects of the two auction levers (§3.4)",
        "",
        f"The frozen final against every local baseline and every adaptive bot, {matches} duplicate matches "
        "each, seeds 9500+, differences paired by seed. The pooled rows average a seed's "
        "differences over the "
        "set first, then take the CI across seeds. Caveat: mu = 4.2 was chosen on official matches against "
        "GTO Wizard, which this field does not contain, so a lower mu looking fine here does not show it is "
        "fine there.",
        "",
        t.to_markdown(index=False),
        "",
        *summary,
        "",
    ]


# ---------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=list(CHECKS))
    ap.add_argument("--matches", type=int, default=None, help="override every check's match count")
    ap.add_argument("--allow-unfrozen", action="store_true", help="run even if final differs from the freeze")
    args = ap.parse_args()
    bad = set(args.only) - set(CHECKS)
    if bad:
        ap.error(f"unknown checks {sorted(bad)}; choose from {CHECKS}")
    problems = check(freeze())
    if problems and not args.allow_unfrozen:
        raise SystemExit("frozen final changed: " + "; ".join(problems))
    if problems:
        print(f"WARNING: frozen final differs ({'; '.join(problems)}); running with --allow-unfrozen")
    plan = dict(
        auction=(chk_auction, 20), antipush=(chk_antipush, 10), raises=(chk_raises, 10), field=(chk_field, 10)
    )
    lines = ["# Deeper diagnostics (experiments/adversarial_deep.py)", ""]
    for c in CHECKS:
        if c in args.only:
            fn, m = plan[c]
            t0 = time.time()
            part = fn(args.matches or m)
            print("\n".join(part), f"({c}: {time.time() - t0:.0f}s)", sep="\n", flush=True)
            lines += part
            (OUT / "deep.md").write_text(
                "\n".join(lines) + "\n"
            )  # keep partial results if a later check fails


if __name__ == "__main__":
    main()

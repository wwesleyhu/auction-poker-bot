"""Stress test against adaptive opponents (docs/adaptive-opponents-tdd.md §11, §13).

    uv run python experiments/adversarial.py                  # every section
    uv run python experiments/adversarial.py win push         # some sections
    uv run python experiments/adversarial.py --quick          # smoke run: tiny matches, nothing reportable

Sections (each writes results/adversarial/<section>.md + CSVs, figures as results/adversarial_*.png;
results/adversarial.md is then reassembled from every fragment present):

    win       final vs. each ADVERSARIAL bot: bb/100 [CI] over hands 1-1000 and 501-1000, matches won
    ablation  the A0-A8 ladder vs. ADVERSARIAL, step gains paired by seed
    bids      sniper's out-of-sample R^2 on final's bid, for final with / without bid noise and binning
    push      final's price / b* and anti-push share rho over hands vs. pusher, cap on and off
    raises    final's fold-to-raise after winning the card vs. counter_cbet; bb/100 in that spot
    switch    change detection vs. the switchers: delay, false alarms, misses; A7 - A6 cost after switches
    mirror    autocorrelation and periodogram of both bots' bid / pot ratios vs. mirror
    exp3      EXP3 weight trajectories; final's bb/100 per match over a 25-match persist=True series

Statistics (TDD §11) [Canonical: CLT over independent matches]: duplicate deals (both seat orders,
fresh bots each half); one duplicate match is one observation, because both bots adapt within a
match; 95% Student-t CIs across matches. ADVERSARIAL is never used for tuning.

Ground truth comes from the bots themselves: the adversaries' ``trace`` (switch times, EXP3 weights,
responses to raises) and final's ``auction_log``, ``model.triggers`` and ``lambda_history``.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from _common import RESULTS, ladder_spec
from _plot import SERIES, TEXT2, plt, style
from freeze_final import FROZEN, check, spec_from_freeze

from apbot.core.config import GameConfig
from apbot.engine.match import play_match
from apbot.opponents.adaptive import Exp3Meta
from apbot.registry import ADVERSARIAL
from apbot.stats import mean_ci
from apbot.tournament import build_bot, spec_name

OUT = RESULTS / "adversarial"
FIGS = RESULTS  # --quick sends figures to its own folder so it never overwrites real ones
SECTIONS = ("win", "ablation", "bids", "push", "raises", "switch", "mirror", "exp3")
SWITCHERS = (
    "switch_bet",
    "switch_bid",
    "switch_all",
    "switch_bet_h250",
    "switch_bid_h250",
    "switch_all_h250",
)
DETECT_WINDOW = 150  # TDD §7: a trigger within 150 hands after a switch counts as a detection
COST_WINDOW = 100  # TDD §7: chips in the 100 hands after each switch


_FREEZE: dict | None = None


def freeze() -> dict:
    """The frozen final (experiments/freeze_final.py). Every bot built from final's parameters in this
    experiment (final, its variants, the ablation rows) uses these values, never the tuning files."""
    global _FREEZE
    if _FREEZE is None:
        if not FROZEN.exists():
            raise SystemExit("no frozen final: run `uv run python experiments/freeze_final.py` first")
        _FREEZE = json.loads(FROZEN.read_text())
    return _FREEZE


def frozen_params(**overrides) -> dict:
    return {**spec_from_freeze(freeze())["params"], **overrides}


def final_spec(name: str = "final", **overrides) -> dict:
    """The frozen final (A8, lead lock off, frozen parameters), plus overrides for variants."""
    return {**spec_from_freeze(freeze(), name), "params": frozen_params(**overrides)}


def row_spec(step: int, name: str | None = None, lead_lock: bool | None = None, **overrides) -> dict:
    """Ladder row A<step> with the frozen parameters (ablation and change-detection rows)."""
    return ladder_spec(step, params=frozen_params(**overrides), lead_lock=lead_lock, name=name)


# ---------------------------------------------------------------------- running matches with diagnostics


def _final_diag(bot) -> dict | None:
    if not hasattr(bot, "auction_log"):
        return None
    keys = ("hand", "pot", "b_star", "bid", "opp_bid", "capped")
    return dict(
        auctions=[{k: a.get(k) for k in keys} for a in bot.auction_log],
        triggers=[(int(h), str(n), float(z)) for h, n, z in bot.model.triggers],
        lam=[float(x) for x in bot.lambda_history],
    )


def _adv_diag(bot) -> dict:
    return dict(
        trace=getattr(bot, "trace", None),
        switch_hands=getattr(bot, "switch_hands", None),
        repairs=int(getattr(bot, "repairs", 0)),
    )


def play_diag(job) -> tuple[pd.DataFrame, list[dict]]:
    """One duplicate match (fresh bots each half) with both bots' diagnostics. Picklable worker."""
    a_spec, b_spec, seed, hands = job
    games, diags = [], []
    for half, a_first_sb in ((0, True), (1, False)):
        a, b = build_bot(a_spec), build_bot(b_spec)
        df = play_match(a, b, GameConfig(), hands, seed, a_first_sb)
        games.append(
            df.assign(
                a=spec_name(a_spec),
                b=spec_name(b_spec),
                seed=seed,
                half=half,
                a_violations=df.attrs["a_violations"],
                b_violations=df.attrs["b_violations"],
                a_time_used=df.attrs["a_time_used"],
                b_time_used=df.attrs["b_time_used"],
            )
        )
        diags.append(
            dict(
                a=spec_name(a_spec),
                b=spec_name(b_spec),
                seed=seed,
                half=half,
                final=_final_diag(a),
                adv=_adv_diag(b),
            )
        )
    return pd.concat(games, ignore_index=True), diags


def run(jobs, workers: int | None) -> tuple[pd.DataFrame, list[dict]]:
    with ProcessPoolExecutor(workers) as pool:
        out = list(pool.map(play_diag, jobs, chunksize=1))
    return pd.concat([g for g, _ in out], ignore_index=True), [d for _, ds in out for d in ds]


def match_scores(games: pd.DataFrame, first: int = 0, last: int | None = None) -> pd.Series:
    """Duplicate bb/100 of A per (a, b, seed) over 0-based hands [first, last)."""
    g = games[(games.hand >= first) & (games.hand < (last if last is not None else 10**9))]
    deck = g.groupby(["a", "b", "seed", "hand"]).a_delta.mean()  # duplicate score per deck
    return deck.groupby(["a", "b", "seed"]).mean() * 100 / 2


def ci_str(x, digits: int = 0, signed: bool = True) -> str:
    """'mean [lo, hi]' with a 95% Student-t CI; signed for gains (bb/100, R^2), unsigned for rates."""
    m, lo, hi = mean_ci(np.asarray(x, float))
    f = f"{'+' if signed else ''}.{digits}f"
    if np.isnan(lo):
        return format(m, f)
    return f"{format(m, f)} [{format(lo, f)}, {format(hi, f)}]"


def write(section: str, lines: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{section}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def assemble() -> None:
    parts = [(OUT / f"{s}.md") for s in SECTIONS]
    body = [p.read_text() for p in parts if p.exists()]
    head = [
        "# Against opponents that adapt (docs/adaptive-opponents-tdd.md)",
        "",
        f"`final` {freeze().get('version', '(unversioned)')} frozen {freeze()['frozen_at']} "
        f"(code digest `{freeze()['code_digest']}`, git "
        f"{freeze()['git_commit']}{' + uncommitted changes' if freeze()['git_dirty'] else ''}; A8, lead lock "
        f"off, mu = {freeze()['params']['mu']}, kappa_a = {freeze()['params']['kappa_a']}; "
        "results/frozen_final.json) against opponents that learn during the match. Duplicate deals; one "
        "duplicate match = one observation; 95% Student-t CIs across matches. The ADVERSARIAL set is never "
        "used for tuning. Predictions made before this run: docs/adversarial-evaluation.md.",
        "",
    ]
    (RESULTS / "adversarial.md").write_text("\n".join(head) + "\n" + "\n".join(body))


# ---------------------------------------------------------------------- sections


def sec_win(args) -> None:
    jobs = [(final_spec(), opp, 7000 + m, args.hands) for opp in ADVERSARIAL for m in range(args.matches)]
    games, _ = run(jobs, args.workers)
    full, late = match_scores(games), match_scores(games, args.hands // 2)
    rows = []
    for opp in ADVERSARIAL:
        f, l2 = full.xs(opp, level="b").to_numpy(), late.xs(opp, level="b").to_numpy()
        m = games[games.b == opp]
        rows.append(
            dict(
                opponent=opp,
                full=f.mean(),
                full_ci=ci_str(f),
                late=l2.mean(),
                late_ci=ci_str(l2),
                won=f"{int((f > 0).sum())}/{len(f)}",
                final_illegal=int(m.a_violations.max()),
                adv_illegal=int(m.b_violations.max()),
                adv_max_clock_s=round(float(m.b_time_used.max()), 2),
            )
        )
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "win.csv", index=False)
    md = [
        "## Win table",
        "",
        f"final's duplicate bb/100 against each adaptive bot ({args.matches} duplicate {args.hands}-hand "
        "matches "
        f"each, seeds 7000+). The second column uses hands {args.hands // 2 + 1}-{args.hands} only, where "
        "adaptation should show.",
        "",
        t.rename(
            columns={
                "full_ci": f"bb/100, hands 1-{args.hands}",
                "late_ci": f"bb/100, hands {args.hands // 2 + 1}-{args.hands}",
                "won": "matches won by final",
            }
        )
        .drop(columns=["full", "late"])
        .to_markdown(index=False),
        "",
    ]
    write("win", md)
    style()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    y = np.arange(len(ADVERSARIAL))
    for k, (col, lab) in enumerate(
        ((full, f"hands 1-{args.hands}"), (late, f"hands {args.hands // 2 + 1}-{args.hands}"))
    ):
        stats = [mean_ci(col.xs(o, level="b").to_numpy()) for o in ADVERSARIAL]
        mu = np.array([s[0] for s in stats])
        err = np.array([[s[0] - s[1], s[2] - s[0]] for s in stats]).T
        ax.errorbar(
            mu,
            y + (k - 0.5) * 0.3,
            xerr=np.nan_to_num(err),
            fmt="o",
            ms=7,
            color=SERIES[k],
            ecolor=SERIES[k],
            elinewidth=2,
            capsize=0,
            label=lab,
        )
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_yticks(y, ADVERSARIAL)
    ax.invert_yaxis()
    ax.set_xlabel("final's duplicate bb/100 (95% CI over matches)")
    ax.set_title("final against opponents that adapt")
    ax.legend(loc="lower right")
    fig.savefig(FIGS / "adversarial_win.png")


def sec_ablation(args) -> None:
    import ablation as abl  # experiments/ablation.py: the same rows, labels and paired statistics

    from apbot.tournament import run_many, summarize_matches

    jobs = [
        (spec, opp, 7100 + m, args.hands)
        for spec in [*(row_spec(k) for k in range(9)), row_spec(8, name="A8-nolock", lead_lock=False)]
        for opp in ADVERSARIAL
        for m in range(args.matches)
    ]
    games = run_many(jobs, args.workers)
    s = summarize_matches(games)
    s.to_csv(OUT / "ablation.csv", index=False)
    m = abl.per_seed(games)
    level, by_seed = abl.set_mean(m, ADVERSARIAL)
    steps = abl.step_deltas(by_seed)
    table = pd.DataFrame(
        {
            "component": [abl.LABELS[r] for r in abl.ROWS],
            "vs ADVERSARIAL": level.apply(
                lambda r: f"{r.bb100:+.0f} [{r.lo:+.0f}, {r.hi:+.0f}]", axis=1
            ).values,
        },
        index=abl.ROWS,
    )
    table["step gain (paired)"] = (
        steps.apply(lambda r: f"{r.d:+.0f} [{r.dlo:+.0f}, {r.dhi:+.0f}]", axis=1).reindex(abl.ROWS).fillna("")
    )
    piv = (
        s.pivot(index="a", columns="b", values="bb100").loc[abl.ROWS, list(ADVERSARIAL)].round(0).astype(int)
    )
    write(
        "ablation",
        [
            "## Ablation against adaptive bots",
            "",
            f"The A0-A8 ladder (the frozen final's parameters, design options included) against the "
            f"ADVERSARIAL set, {args.matches} duplicate "
            "matches per "
            "row x opponent (seeds 7100+). Step gain = this row minus the previous one (A8-nolock: minus "
            "A7), "
            "paired by seed: which components hold up when the opponent adapts.",
            "",
            table.to_markdown(),
            "",
            "Per opponent (bb/100):",
            "",
            piv.to_markdown(),
            "",
        ],
    )


def sec_bids(args) -> None:
    variants = [
        final_spec("final"),
        final_spec("final-eta0", eta=0.0),
        final_spec("final-binned", bid_binning=True),
        final_spec("final-binned-eta0", bid_binning=True, eta=0.0),
    ]
    jobs = [(v, "sniper", 7200 + m, args.hands) for v in variants for m in range(args.matches)]
    games, diags = run(jobs, args.workers)
    score = match_scores(games)
    rows = []
    for v in variants:
        name = spec_name(v)
        last = [d["adv"]["trace"][-1] for d in diags if d["a"] == name]
        r2 = [t["r2"] for t in last if np.isfinite(t["r2"])]
        r2m = [t["r2_vs_marginal"] for t in last if np.isfinite(t["r2_vs_marginal"])]
        rows.append(
            dict(
                final_variant=name,
                sniper_r2=ci_str(r2, 3),
                sniper_r2_vs_marginal=ci_str(r2m, 3),
                final_bb100=ci_str(score.xs((name, "sniper"), level=("a", "b")).to_numpy()),
                r2_mean=np.mean(r2) if r2 else np.nan,
                bb100_mean=score.xs((name, "sniper"), level=("a", "b")).mean(),
            )
        )
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "bids.csv", index=False)
    write(
        "bids",
        [
            "## Bid predictability",
            "",
            "The sniper's out-of-sample R^2 of log(1 + final's bid) from public features (prequential: each "
            "prediction is made before the bid is seen; scored after its 30-hand warm-up). `R^2` is "
            "against the "
            "variance of the scored bids; `vs marginal` is against an exponentially weighted running mean, "
            "i.e. "
            "a model that ignores the features. R^2 near 0 means the sniper can't beat a marginal model "
            "(TDD §4).",
            "",
            t.drop(columns=["r2_mean", "bb100_mean"]).to_markdown(index=False),
            "",
        ],
    )


def _push_series(auctions: list[dict], hands: int, window: int = 50, min_obs: int = 10):
    """Per hand: price / b* of a won auction (nan otherwise), and rho over the last ``window`` won
    auctions (strategy/AntiPush's statistic, recomputed from the log)."""
    ratio, rho = np.full(hands, np.nan), np.full(hands, np.nan)
    hist: list[bool] = []
    for a in auctions:
        if a["hand"] is None:  # clock-fallback auctions don't record the hand number
            continue
        h = int(a["hand"]) - 1
        if a["bid"] > a["opp_bid"]:
            if a["b_star"] > 0:
                ratio[h] = a["opp_bid"] / a["b_star"]
            hist.append(a["opp_bid"] > a["b_star"])
            hist = hist[-window:]
        if len(hist) >= min_obs:
            rho[h] = float(np.mean(hist))
    return ratio, pd.Series(rho).ffill().to_numpy()


def sec_push(args) -> None:
    # anti_push_mode="off" disables the cap in every mode. (rho0 = 1 only did so in v1's "rho" mode; under
    # "calibrated" it changed nothing, so v3's first full run compared final with itself here.)
    variants = [final_spec("final"), final_spec("final-nocap", anti_push_mode="off")]
    jobs = [
        (v, opp, 7300 + m, args.hands)
        for v in variants
        for opp in ("pusher", "made_hand")
        for m in range(args.matches)
    ]
    games, diags = run(jobs, args.workers)
    score = match_scores(games)
    rows, curves = [], {}
    bins = np.arange(0, args.hands + 1, 50)
    for v in variants:
        name = spec_name(v)
        for opp in ("pusher", "made_hand"):
            ds = [d for d in diags if d["a"] == name and d["b"] == opp]
            ratios, rhos, capped, won, over = [], [], [], [], []
            for d in ds:
                au = d["final"]["auctions"]
                r, rho = _push_series(au, args.hands)
                ratios.append(r)
                rhos.append(rho)
                capped += [bool(a["capped"]) for a in au]
                w = [a for a in au if a["bid"] > a["opp_bid"]]
                won.append(len(w) / max(len(au), 1))
                over += [a["opp_bid"] > a["b_star"] for a in w]
            R, P = np.vstack(ratios), np.vstack(rhos)
            curves[(name, opp)] = (
                [np.nanmean(R[:, a:b]) for a, b in zip(bins[:-1], bins[1:], strict=True)],
                [np.nanmean(P[:, a:b]) for a, b in zip(bins[:-1], bins[1:], strict=True)],
            )
            per_match = [np.nanmean(x) for x in R if np.isfinite(x).any()]
            push_share = np.nan
            if opp == "pusher":
                modes = [t["mode"] for d in ds for t in d["adv"]["trace"] if t.get("mode")]
                push_share = np.mean([m == "push" for m in modes]) if modes else np.nan
            rows.append(
                dict(
                    final=name,
                    opponent=opp,
                    price_over_bstar=ci_str(per_match, 2, signed=False),
                    share_priced_above_bstar=round(float(np.mean(over)), 3) if over else np.nan,
                    share_capped=round(float(np.mean(capped)), 3) if capped else np.nan,
                    final_won_card=round(float(np.mean(won)), 3),
                    pusher_push_share=round(float(push_share), 3) if np.isfinite(push_share) else "",
                    final_bb100=ci_str(score.xs((name, opp), level=("a", "b")).to_numpy()),
                )
            )
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "push.csv", index=False)
    write(
        "push",
        [
            "## Push dynamics",
            "",
            "b* here is final's own break-even bid including its implied-odds multiplier (mu b*, the "
            "quantity "
            "its anti-push cap compares with). Price = the opponent's bid when final wins the card. rho = "
            "share "
            "of final's last 50 won auctions priced above b* (descriptive). The cap (bid <= b*) binds "
            + (
                "when rho > 0.3."
                if freeze()["params"].get("anti_push_mode", "rho") == "rho"
                else "on a significant calibration excess (anti_push_mode = "
                f'"{freeze()["params"]["anti_push_mode"]}"; docs/adversarial-evaluation.md §5.2).'
            )
            + ' `final-nocap` sets anti_push_mode = "off", so the cap never binds. made_hand is the '
            "non-adaptive reference.",
            "",
            t.to_markdown(index=False),
            "",
        ],
    )
    style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    mid = (bins[:-1] + bins[1:]) / 2
    for k, ((name, opp), (r, rho)) in enumerate(curves.items()):
        ls = "-" if opp == "pusher" else "--"
        axes[0].plot(mid, r, ls, color=SERIES[k // 2], label=f"{name} vs {opp}")
        axes[1].plot(mid, rho, ls, color=SERIES[k // 2], label=f"{name} vs {opp}")
    axes[0].set(xlabel="hand", ylabel="price / b* (won auctions)", title="Price final pays for the card")
    axes[1].axhline(0.3, color=TEXT2, lw=1, ls=":")
    axes[1].set(xlabel="hand", ylabel="rho", title="Anti-push statistic (cap at 0.3)")
    axes[0].legend(fontsize=8)
    fig.savefig(FIGS / "adversarial_push.png")


def sec_raises(args) -> None:
    jobs = [(final_spec(), "counter_cbet", 7400 + m, args.hands) for m in range(args.matches)]
    games, diags = run(jobs, args.workers)
    games = games.set_index(["seed", "half", "hand"])
    bins = np.arange(0, args.hands + 1, 100)
    folds_by_bin = np.zeros(len(bins) - 1)
    n_by_bin = np.zeros(len(bins) - 1)
    spot_bb100, spot_share, fold_rate, reasons = [], [], [], {}
    for d in diags:
        tr = d["adv"]["trace"]
        spot = [t for t in tr if t["raised_over_bet"] and t["opp_won_card"]]
        for t in tr:
            if t["reason"]:
                reasons[t["reason"]] = reasons.get(t["reason"], 0) + 1
        for t in spot:
            if t["response"] is not None:
                i = min((t["hand"] - 1) // 100, len(n_by_bin) - 1)
                n_by_bin[i] += 1
                folds_by_bin[i] += t["response"] == "fold"
        deltas = games.loc[(d["seed"], d["half"])].a_delta
        idx = [t["hand"] - 1 for t in spot]
        spot_bb100.append(deltas.loc[idx].sum() / len(deltas) * 50 if idx else 0.0)  # contribution to bb/100
        spot_share.append(len(idx) / len(deltas))
        resp = [t["response"] for t in spot if t["response"] is not None]
        if resp:
            fold_rate.append(np.mean([r == "fold" for r in resp]))
    total = match_scores(games.reset_index())
    rate = folds_by_bin / np.maximum(n_by_bin, 1)
    pd.DataFrame(
        dict(hand_from=bins[:-1] + 1, hand_to=bins[1:], raises=n_by_bin, final_fold_rate=rate)
    ).to_csv(OUT / "raises.csv", index=False)
    write(
        "raises",
        [
            "## Defense against raises",
            "",
            f"final vs. counter_cbet ({args.matches} duplicate matches). Spot = final won the card, bet, and "
            "counter_cbet raised over the bet (its own trace: the raise actually sent and final's next "
            "action).",
            "",
            f"- final's bb/100 overall: {ci_str(total.to_numpy())}",
            f"- share of hands in the spot: {np.mean(spot_share):.3f}",
            f"- final's fold rate in the spot, per half-match: {ci_str(fold_rate, 3, signed=False)}",
            "- the spot's contribution to final's bb/100 (chips in spot hands / all hands): "
            f"{ci_str(spot_bb100)}",
            f"- counter_cbet's raises by reason: {reasons}",
            "",
            "final's fold rate in the spot by hand:",
            "",
            pd.DataFrame(
                dict(
                    hands=[f"{a + 1}-{b}" for a, b in zip(bins[:-1], bins[1:], strict=True)],
                    raises=n_by_bin.astype(int),
                    fold_rate=np.round(rate, 3),
                )
            ).to_markdown(index=False),
            "",
        ],
    )
    style()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot((bins[:-1] + bins[1:]) / 2, rate, "o-", color=SERIES[0])
    ax.set(
        xlabel="hand",
        ylabel="final folds to the raise",
        ylim=(0, 1),
        title="final's fold-to-raise after winning the card, vs counter_cbet",
    )
    fig.savefig(FIGS / "adversarial_raises.png")


def _detection(switches: list[int], triggers: list[int], hands: int):
    trig = sorted(set(triggers))
    delays, missed = [], 0
    for s in switches:
        hit = [t for t in trig if s <= t < s + DETECT_WINDOW]
        if hit:
            delays.append(hit[0] - s + 1)
        else:
            missed += 1
    false = [t for t in trig if not any(s <= t < s + DETECT_WINDOW for s in switches)]
    return delays, missed, len(false) * 1000 / hands


def sec_switch(args) -> None:
    rows_spec = [
        row_spec(6),
        row_spec(7),
        row_spec(7, name="A7-soft", change_penalty=0.75),
    ]
    jobs = [
        (sp, opp, 7500 + m, args.hands) for sp in rows_spec for opp in SWITCHERS for m in range(args.matches)
    ]
    games, diags = run(jobs, args.workers)
    deck = games.groupby(["a", "b", "seed", "hand"]).a_delta.mean()  # duplicate per-deck score
    det_rows, cost_rows = [], []
    for opp in SWITCHERS:
        for row in ("A7", "A7-soft"):
            ds = [d for d in diags if d["a"] == row and d["b"] == opp]  # one entry per half-match
            delays, missed, false, n_sw = [], 0, [], 0
            for d in ds:
                sw = [s for s in d["adv"]["switch_hands"] if s <= args.hands]
                dl, ms, fa = _detection(sw, [t[0] for t in d["final"]["triggers"]], args.hands)
                delays += dl
                missed += ms
                false.append(fa)
                n_sw += len(sw)
            q = np.percentile(delays, [25, 50, 75]) if delays else [np.nan] * 3
            det_rows.append(
                dict(
                    opponent=opp,
                    row=row,
                    switches_per_match=round(n_sw / max(len(ds), 1), 1),
                    detected_share=round(len(delays) / max(n_sw, 1), 3),
                    missed_share=round(missed / max(n_sw, 1), 3),
                    median_delay=q[1],
                    iqr=f"{q[0]:.0f}-{q[2]:.0f}",
                    false_alarms_per_1000=round(float(np.mean(false)), 2),
                )
            )
        sw_by_seed = {
            d["seed"]: [s for s in d["adv"]["switch_hands"] if s <= args.hands]
            for d in diags
            if d["b"] == opp and d["half"] == 0
        }
        for row in ("A7", "A7-soft"):
            per_seed = []
            for seed, sw in sw_by_seed.items():
                if not sw:
                    continue
                diffs = []
                for s in sw:
                    hands = list(range(s - 1, min(s - 1 + COST_WINDOW, args.hands)))
                    a = deck.loc[(row, opp, seed)].reindex(hands).mean()
                    b = deck.loc[("A6", opp, seed)].reindex(hands).mean()
                    diffs.append((a - b) * 50)
                per_seed.append(np.mean(diffs))
            cost_rows.append(
                dict(
                    opponent=opp,
                    comparison=f"{row} - A6",
                    bb100_after_switch=ci_str(per_seed),
                    matches=len(per_seed),
                )
            )
    det, cost = pd.DataFrame(det_rows), pd.DataFrame(cost_rows)
    det.to_csv(OUT / "switch_detection.csv", index=False)
    cost.to_csv(OUT / "switch_cost.csv", index=False)
    write(
        "switch",
        [
            "## Change detection",
            "",
            f"Switch times are the switcher's ground truth (identical in both seats and for every row: the "
            "schedule is drawn from the match stream). Detection = the first trigger within "
            f"{DETECT_WINDOW} hands "
            "after a switch; delay = trigger hand - switch hand + 1; a false alarm is a trigger not within "
            f"{DETECT_WINDOW} hands after any switch. A7-soft multiplies lambda by 0.75 on a trigger "
            "instead of 0.5. "
            "Each half of a duplicate match is a separate A7 instance facing the same switches; shares and "
            "delays "
            "pool both halves of every match.",
            "",
            det.to_markdown(index=False),
            "",
            f"Cost: duplicate bb/100 in the {COST_WINDOW} hands after each switch, row minus A6, paired by "
            "seed "
            "(same decks, same switch times), averaged over a match's switches; CI across matches.",
            "",
            cost.to_markdown(index=False),
            "",
        ],
    )


def _acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = np.asarray(x, float) - np.mean(x)
    den = float(x @ x)
    return np.array([float(x[:-k] @ x[k:]) / den if den > 0 else np.nan for k in range(1, max_lag + 1)])


def sec_mirror(args) -> None:
    from scipy.signal import periodogram

    jobs = [(final_spec(), "mirror", 7600 + m, args.hands) for m in range(args.matches)]
    games, diags = run(jobs, args.workers)
    max_lag = min(50, args.hands // 10)
    acfs, peaks, lam_sd, lam_acf, n_obs = {"final": [], "mirror": []}, {"final": [], "mirror": []}, [], [], []
    for d in diags:
        au = [a for a in d["final"]["auctions"] if a["pot"]]
        if len(au) < 3 * max_lag:
            continue
        series = {
            "final": np.array([a["bid"] / a["pot"] for a in au]),
            "mirror": np.array([a["opp_bid"] / a["pot"] for a in au]),
        }
        n_obs.append(len(au))
        for k, x in series.items():
            acfs[k].append(_acf(x, max_lag))
            f, pw = periodogram(x - x.mean())
            j = 1 + int(np.argmax(pw[1:]))
            peaks[k].append((f[j], pw[j] / np.median(pw[1:])))
        lam = np.array(d["final"]["lam"])
        lam_sd.append(lam[100:].std())
        lam_acf.append(_acf(lam[100:], max_lag))
    if not n_obs:
        write(
            "mirror", ["## Feedback (mirror)", "", "Too few auctions for the autocorrelation analysis.", ""]
        )
        return
    band = 1.96 / np.sqrt(np.mean(n_obs) * len(n_obs))  # Bartlett band for the mean of independent ACFs
    lines = [
        "## Feedback (mirror)",
        "",
        f"Autocorrelation of each bot's bid / pot over the auctions of a match (mean over {len(n_obs)} "
        f"half-matches, about {np.mean(n_obs):.0f} auctions each). White-noise band for the mean ACF: "
        f"+-{band:.3f} [Canonical: Bartlett, 1.96 / sqrt(n)]. A significantly negative lag-k value, or a "
        "periodogram peak far above the median, would mean the two models chase each other in a cycle.",
        "",
    ]
    rows = []
    for k in ("final", "mirror"):
        m = np.nanmean(np.vstack(acfs[k]), axis=0)
        sig_neg = [i + 1 for i, v in enumerate(m) if v < -band]
        pk = np.array(peaks[k])
        rows.append(
            dict(
                bot=k,
                acf_lag1=round(m[0], 3),
                acf_lag5=round(m[min(4, len(m) - 1)], 3),
                significantly_negative_lags=sig_neg[:10],
                median_peak_period_auctions=round(float(np.median(1 / pk[:, 0])), 1),
                median_peak_over_median_power=round(float(np.median(pk[:, 1])), 1),
            )
        )
    lines += [
        pd.DataFrame(rows).to_markdown(index=False),
        "",
        f"final's lambda after hand 100: mean within-match SD {np.mean(lam_sd):.3f}; "
        f"lag-1 ACF {np.nanmean([a[0] for a in lam_acf]):.3f}.",
        "",
    ]
    write("mirror", lines)
    style()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    lags = np.arange(1, max_lag + 1)
    for i, k in enumerate(("final", "mirror")):
        ax.plot(
            lags, np.nanmean(np.vstack(acfs[k]), axis=0), "o-", ms=3, color=SERIES[i], label=f"{k} bid / pot"
        )
    ax.axhspan(-band, band, color="#e6e6e6", zorder=0)
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set(xlabel="lag (auctions)", ylabel="autocorrelation", title="Bid feedback: final vs mirror")
    ax.legend()
    fig.savefig(FIGS / "adversarial_mirror_acf.png")


def play_series(job) -> list[dict]:
    """One persist=True EXP3 series against a fresh final each match (single, alternating seats)."""
    sid, n_matches, hands = job
    exp3 = Exp3Meta(persist=True, n_matches=n_matches, name="exp3_meta-persist")
    out = []
    for i in range(n_matches):
        seed = 8000 + 100 * sid + i
        df = play_match(build_bot(final_spec()), exp3, GameConfig(), hands, seed, a_first_sb=i % 2 == 0)
        ends = [t for t in exp3.trace if t["block_end"]]
        out.append(
            dict(
                series=sid,
                match=i + 1,
                final_bb100=df.a_delta.mean() * 50,
                probs=ends[-1]["probs"] if ends else None,
            )
        )
    return out


def sec_exp3(args) -> None:
    jobs = [(final_spec(), "exp3_meta", 7700 + m, args.hands) for m in range(args.matches)]
    games, diags = run(jobs, args.workers)
    names = Exp3Meta().expert_names
    traj = [np.array([t["probs"] for t in d["adv"]["trace"] if t["block_end"]]) for d in diags]
    n_blocks = min(len(t) for t in traj)
    P = np.mean([t[:n_blocks] for t in traj], axis=0)
    with ProcessPoolExecutor(args.workers) as pool:
        series = [
            r
            for s in pool.map(play_series, [(s, args.series_len, args.hands) for s in range(args.series)])
            for r in s
        ]
    ser = pd.DataFrame(series)
    ser.drop(columns="probs").to_csv(OUT / "exp3_series.csv", index=False)
    slopes = (
        [np.polyfit(g.match, g.final_bb100, 1)[0] for _, g in ser.groupby("series")]
        if args.series_len > 1
        else []
    )
    by_match = ser.groupby("match").final_bb100
    last_p = np.mean([p for p in ser[ser.match == ser.match.max()].probs if p is not None], axis=0)
    write(
        "exp3",
        [
            "## EXP3 meta-bot",
            "",
            f"Single matches ({args.matches} duplicate): final's bb/100 "
            f"{ci_str(match_scores(games).to_numpy())}. "
            f"Mean expert probabilities at the last block: "
            + ", ".join(f"{n} {p:.2f}" for n, p in zip(names, P[-1], strict=True))
            + ".",
            "",
            f"Series: {args.series} independent series of {args.series_len} matches each with persist=True "
            f"(weights carried over, gamma from Cor. 3.2 with g = 40 x {args.series_len}). If EXP3 learns "
            "across "
            "matches, final's bb/100 trends down over the series.",
            "",
            f"- final's bb/100 in match 1: {ci_str(by_match.get_group(1).to_numpy())}; in match "
            f"{args.series_len}: {ci_str(by_match.get_group(args.series_len).to_numpy())}",
            f"- slope of final's bb/100 per match (OLS per series, CI across series): {ci_str(slopes, 1)}",
            "- mean expert probabilities after the last match: "
            + ", ".join(f"{n} {p:.2f}" for n, p in zip(names, last_p, strict=True)),
            "",
        ],
    )
    style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, n in enumerate(names):
        axes[0].plot(np.arange(1, n_blocks + 1), P[:, i], color=SERIES[i], label=n)
    axes[0].set(xlabel="block (25 hands)", ylabel="probability", title="EXP3 weights within a match (mean)")
    axes[0].legend(fontsize=8)
    m = by_match.mean()
    ci = [mean_ci(g.to_numpy()) for _, g in by_match]
    axes[1].errorbar(
        m.index,
        m.values,
        yerr=np.nan_to_num(np.array([[c[0] - c[1], c[2] - c[0]] for c in ci]).T),
        fmt="o",
        color=SERIES[0],
        ecolor=SERIES[0],
        capsize=0,
    )
    axes[1].axhline(0, color=TEXT2, lw=1)
    axes[1].set(xlabel="match in series", ylabel="final's bb/100", title="persist=True series")
    fig.savefig(FIGS / "adversarial_exp3.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sections", nargs="*", help=f"any of {', '.join(SECTIONS)} (default: all)")
    ap.add_argument("--matches", type=int, default=10, help="duplicate matches per cell")
    ap.add_argument("--hands", type=int, default=1000)
    ap.add_argument("--series", type=int, default=8, help="independent EXP3 persist series")
    ap.add_argument("--series-len", type=int, default=25)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="smoke run: 2 matches of 120 hands, short series")
    ap.add_argument("--allow-unfrozen", action="store_true", help="run even if final differs from the freeze")
    args = ap.parse_args()
    unknown = set(args.sections) - set(SECTIONS)
    if unknown:
        ap.error(f"unknown sections {sorted(unknown)}; choose from {SECTIONS}")
    global OUT, FIGS
    problems = check(freeze())
    if problems and not args.allow_unfrozen:
        raise SystemExit("final differs from the frozen version:\n" + "\n".join(problems))
    if args.quick:
        args.matches, args.hands, args.series, args.series_len = 2, 120, 2, 3
        OUT = FIGS = Path(RESULTS / "raw" / "adversarial_quick")
    for s in args.sections or SECTIONS:
        t0 = time.time()
        print(f"\n=== {s} ===", flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        globals()[f"sec_{s}"](args)
        print(f"({s}: {time.time() - t0:.0f}s)", flush=True)
    if not args.quick:
        assemble()


if __name__ == "__main__":
    main()

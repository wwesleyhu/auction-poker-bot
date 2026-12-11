"""Follow-up diagnostics for the surprises in results/adversarial.md.

Each check reuses the frozen final, the seeds of the section it explains, and adversarial.py's worker,
so its numbers line up with the main run. Written after the main run; see
docs/adversarial-evaluation.md §3 for how each check is used.

  sniper   why final only breaks even against the sniper, though the sniper bets exactly like
           made_hand (final +313): auction outcomes and chips per auction outcome, sniper vs. made_hand
           on the win-table seeds
  binning  paired difference final-binned minus final against the sniper (bid-section seeds)
  mirror   null for the feedback test: final's bid / pot autocorrelation against made_hand (it cannot
           feed back), the mirror's 50-hand median applied to that null series, and AR(1) surrogates
           with the same lag-1 autocorrelation and length; a cycle shows only as a difference from these
  soft     whether A7-soft differs from A7 at all against switch_bet: lambda paths and chips
  raises   counter_cbet's raises by reason over the match and final's fold rate by reason

    uv run python experiments/adversarial_diagnostics.py [--only sniper mirror ...]

Writes results/adversarial/diagnostics.md.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from adversarial import OUT, _acf, ci_str, final_spec, match_scores, row_spec, run

from apbot.core.config import GameConfig
from apbot.engine.match import play_match  # noqa: F401  (imported for the worker's module state)

CHECKS = ("sniper", "binning", "mirror", "soft", "raises")
HANDS, MATCHES = 1000, 10
MAX_LAG = 50


def _auction_frame(diags, games) -> pd.DataFrame:
    """One row per auction from final's log, joined to final's chips in that hand."""
    g = games.set_index(["b", "seed", "half", "hand"]).a_delta
    street = games.set_index(["b", "seed", "half", "hand"]).street
    rows = []
    for d in diags:
        for a in d["final"]["auctions"]:
            key = (d["b"], d["seed"], d["half"], a["hand"] - 1)  # auction_log is 1-based, games 0-based
            rows.append(
                dict(
                    opp=d["b"],
                    seed=d["seed"],
                    half=d["half"],
                    hand=a["hand"],
                    pot=a["pot"],
                    bid=a["bid"],
                    opp_bid=a["opp_bid"],
                    b_star=a["b_star"],
                    chips=g.loc[key],
                    street=street.loc[key],
                )
            )
    df = pd.DataFrame(rows)
    assert (df.street != df.street.min()).all() or df.street.nunique() > 1, "hand index misaligned"
    # both all-in preflop: forced 0-0 bids, not an auction outcome (doc §5; was counted as "tie")
    allin = df.pot >= 2 * GameConfig().starting_stack
    df["outcome"] = np.select(
        [allin, df.bid > df.opp_bid, df.bid < df.opp_bid],
        ["all-in preflop", "final won card", "opp won card"],
        "tie",
    )
    return df


def chk_sniper() -> list[str]:
    jobs = [(final_spec(), opp, 7000 + m, HANDS) for opp in ("sniper", "made_hand") for m in range(MATCHES)]
    games, diags = run(jobs, None)
    score = match_scores(games)
    au = _auction_frame(diags, games)
    n_hands = games.groupby("b").size()
    rows = []
    for opp in ("made_hand", "sniper"):
        a = au[au.opp == opp]
        won = a[a.outcome == "final won card"]
        lost = a[a.outcome == "opp won card"]
        row = dict(
            opponent=opp,
            final_bb100=ci_str(score.xs(opp, level="b").to_numpy()),
            auctions_per_hand=round(len(a) / n_hands[opp], 3),
            final_won_card=round((a.outcome == "final won card").mean(), 3),
            opp_won_card=round((a.outcome == "opp won card").mean(), 3),
            tie=round((a.outcome == "tie").mean(), 3),
            final_bid_over_pot=round((a.bid / a.pot).median(), 2),
            opp_bid_over_pot=round((a.opp_bid / a.pot).median(), 2),
            price_paid_by_final_over_pot=round((won.opp_bid / won.pot).mean(), 3),
            price_paid_by_opp_over_pot=round((lost.bid / lost.pot).mean(), 3),
        )
        rows.append(row)
    t = pd.DataFrame(rows)
    # chips by auction outcome, per 100 hands of the whole match (so the rows add up to the auction part)
    dec = []
    for opp in ("made_hand", "sniper"):
        a = au[au.opp == opp]
        nh = n_hands[opp]
        rec = {"opponent": opp}
        for o in ("final won card", "opp won card", "tie", "all-in preflop"):
            rec[o] = round(a[a.outcome == o].chips.sum() / nh * 50, 0)  # bb/100 (big blind = 2 chips)
        rec["no auction"] = round((games[games.b == opp].a_delta.sum() - a.chips.sum()) / nh * 50, 0)
        dec.append(rec)
    d = pd.DataFrame(dec)
    # the sniper's bid when final won the card, relative to final's break-even bid
    s = au[(au.opp == "sniper") & (au.outcome == "final won card")]
    m = au[(au.opp == "made_hand") & (au.outcome == "final won card")]
    pb = pd.DataFrame(
        dict(
            opponent=["made_hand", "sniper"],
            price_over_bstar_when_final_wins=[
                round((m.opp_bid / m.b_star.clip(lower=1)).median(), 2),
                round((s.opp_bid / s.b_star.clip(lower=1)).median(), 2),
            ],
        )
    )
    return [
        "## Why the sniper neutralizes final",
        "",
        f"final vs. sniper and vs. made_hand on the win-table seeds (7000+, {MATCHES} duplicate matches). "
        "The two opponents bet identically; only the auction differs. Bids are in chips; pot = pot entering "
        "the auction.",
        "",
        t.to_markdown(index=False),
        "",
        "final's chips by auction outcome, in bb/100 of the whole match (non-duplicate sums over both "
        "halves; the four columns add up to final's raw bb/100):",
        "",
        d.to_markdown(index=False),
        "",
        "Median price final pays when it wins the card, over b_star (final's own break-even bid, before mu):",
        "",
        pb.to_markdown(index=False),
        "",
    ]


def _binning(seed0: int, matches: int) -> list[str]:
    variants = [final_spec("final"), final_spec("final-binned", bid_binning=True)]
    jobs = [(v, "sniper", seed0 + m, HANDS) for v in variants for m in range(matches)]
    games, _ = run(jobs, None)
    s = match_scores(games)
    a = s.xs(("final", "sniper"), level=("a", "b"))
    b = s.xs(("final-binned", "sniper"), level=("a", "b"))
    diff = (b - a.reindex(b.index)).to_numpy()
    return [
        f"Seeds {seed0}+, {matches} duplicate matches, paired by seed:",
        "",
        f"- final: {ci_str(a.to_numpy())}",
        f"- final-binned: {ci_str(b.to_numpy())}",
        f"- final-binned minus final: {ci_str(diff)}",
        "",
    ]


def chk_binning() -> list[str]:
    """The bid section's seeds (a rerun, not independent: A8's time manager reads the clock, so reruns
    differ slightly), then fresh seeds as the confirmation."""
    return [
        "## Bid binning against the sniper (paired)",
        "",
        *_binning(7200, MATCHES),
        *_binning(9200, 2 * MATCHES),
    ]


def _series(diags, who: str) -> list[np.ndarray]:
    out = []
    for d in diags:
        au = [a for a in d["final"]["auctions"] if a["pot"]]
        key = "bid" if who == "final" else "opp_bid"
        out.append((np.array([a["hand"] for a in au]), np.array([a[key] / a["pot"] for a in au])))
    return out


def _stats(xs: list[np.ndarray]) -> dict:
    from scipy.signal import periodogram

    acf = np.nanmean(np.vstack([_acf(x, MAX_LAG) for x in xs]), axis=0)
    band = 1.96 / np.sqrt(np.mean([len(x) for x in xs]) * len(xs))
    neg = [i + 1 for i, v in enumerate(acf) if v < -band]
    pk = []
    for x in xs:
        f, pw = periodogram(x - x.mean())
        j = 1 + int(np.argmax(pw[1:]))
        pk.append((1 / f[j], pw[j] / np.median(pw[1:])))
    pk = np.array(pk)
    return dict(
        acf_lag1=round(acf[0], 3),
        acf_lag5=round(acf[4], 3),
        acf_lag20=round(acf[19], 3),
        min_acf=round(acf.min(), 3),
        significantly_negative_lags=f"{neg[0]}-{neg[-1]} ({len(neg)})" if neg else "none",
        median_peak_period=round(float(np.median(pk[:, 0])), 1),
        median_peak_over_median_power=round(float(np.median(pk[:, 1])), 1),
    )


def _window_median(hands: np.ndarray, x: np.ndarray, window: int = 50) -> np.ndarray:
    """What the mirror would bid (as a share of the pot) from this series: the median of the ratios in
    the previous ``window`` hands, 0.5 before any."""
    out = np.empty_like(x)
    for i, h in enumerate(hands):
        past = x[:i][hands[:i] > h - window - 1]
        out[i] = np.median(past) if len(past) else 0.5
    return out


def _ar1(n: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    e = rng.standard_normal(n + 200)
    x = np.zeros_like(e)
    for t in range(1, len(e)):
        x[t] = phi * x[t - 1] + e[t]
    return x[200:]


def chk_mirror() -> list[str]:
    jobs = [(final_spec(), opp, 7600 + m, HANDS) for opp in ("mirror", "made_hand") for m in range(MATCHES)]
    _, diags = run(jobs, None)
    vs_m = [d for d in diags if d["b"] == "mirror"]
    vs_n = [d for d in diags if d["b"] == "made_hand"]
    fin_m = [x for _, x in _series(vs_m, "final")]
    mir = [x for _, x in _series(vs_m, "opp")]
    fin_n = _series(vs_n, "final")
    filt = [_window_median(h, x) for h, x in fin_n]
    rng = np.random.default_rng(20261211)
    phi_f = float(np.mean([_acf(x, 1)[0] for x in fin_m]))
    phi_m = float(np.mean([_acf(x, 1)[0] for x in mir]))
    ar_f = [_ar1(len(x), phi_f, rng) for x in fin_m for _ in range(5)]
    ar_m = [_ar1(len(x), phi_m, rng) for x in mir for _ in range(5)]
    rows = [
        dict(series="final vs mirror", **_stats(fin_m)),
        dict(series="final vs made_hand (no feedback possible)", **_stats([x for _, x in fin_n])),
        dict(series="AR(1) surrogate, phi = final's lag-1", **_stats(ar_f)),
        dict(series="mirror's bid vs final", **_stats(mir)),
        dict(series="mirror's 50-hand median of final-vs-made_hand bids", **_stats(filt)),
        dict(series="AR(1) surrogate, phi = mirror's lag-1", **_stats(ar_m)),
    ]
    return [
        "## Null for the feedback test",
        "",
        "Same statistics as the mirror section, for series that cannot cycle. final vs. made_hand: made_hand "
        "never reacts to final's bids, so any structure there is final's own persistence. The 50-hand median "
        "of that series is what the mirror would bid from it, i.e. the smoothing alone. AR(1) surrogates "
        "(5 per real series, same length, phi = the real mean lag-1 ACF) show what demeaning a persistent "
        "series does to the sample ACF and the periodogram without any cycle. Seeds 7600+.",
        "",
        pd.DataFrame(rows).to_markdown(index=False),
        "",
    ]


def chk_soft() -> list[str]:
    from adversarial import play_diag

    out = []
    for seed in (7500, 7501, 7502):
        r = {}
        for name, spec in (
            ("A7", row_spec(7)),
            ("A7-soft", row_spec(7, name="A7-soft", change_penalty=0.75)),
        ):
            g, ds = play_diag((spec, "switch_bet", seed, HANDS))
            r[name] = (g, ds)
        lam_a = np.array(r["A7"][1][0]["final"]["lam"])
        lam_s = np.array(r["A7-soft"][1][0]["final"]["lam"])
        ga, gs = r["A7"][0], r["A7-soft"][0]
        out.append(
            dict(
                seed=seed,
                triggers_A7=len(r["A7"][1][0]["final"]["triggers"]),
                triggers_soft=len(r["A7-soft"][1][0]["final"]["triggers"]),
                lambda_mean_A7=round(lam_a.mean(), 3),
                lambda_mean_soft=round(lam_s.mean(), 3),
                hands_lambda_differs=int((np.abs(lam_a - lam_s) > 1e-9).sum()),
                hands_chips_differ=int((ga.a_delta.to_numpy() != gs.a_delta.to_numpy()).sum()),
            )
        )
    return [
        "## Does A7-soft differ from A7?",
        "",
        "First half of three switch_bet matches (change-detection seeds). If lambda differs on many hands "
        "but chips on none, lambda does not change any decision against this opponent.",
        "",
        pd.DataFrame(out).to_markdown(index=False),
        "",
    ]


def chk_raises() -> list[str]:
    jobs = [(final_spec(), "counter_cbet", 7400 + m, HANDS) for m in range(MATCHES)]
    _, diags = run(jobs, None)
    rows = []
    for d in diags:
        for t in d["adv"]["trace"]:
            if t["raised_over_bet"] and t["opp_won_card"] and t["response"] is not None:
                rows.append(dict(hand=t["hand"], reason=t["reason"], fold=t["response"] == "fold"))
    df = pd.DataFrame(rows)
    df["block"] = pd.cut(
        df.hand, [0, 250, 500, 750, 1000], labels=["1-250", "251-500", "501-750", "751-1000"]
    )
    mix = pd.crosstab(df.block, df.reason, normalize="index").round(3)
    fold = df.pivot_table(
        index="block", columns="reason", values="fold", aggfunc="mean", observed=False
    ).round(3)
    n = df.pivot_table(index="block", columns="reason", values="fold", aggfunc="size", observed=False)
    return [
        "## counter_cbet's raises over the match",
        "",
        "Spot as in the raises section (final won the card, bet, was raised), seeds 7400+. Share of each "
        "reason among the raises, and final's fold rate against each reason (final cannot see the reason).",
        "",
        "Share of raises by reason:",
        "",
        mix.to_markdown(),
        "",
        "final's fold rate by reason:",
        "",
        fold.to_markdown(),
        "",
        "Raises by reason:",
        "",
        n.to_markdown(),
        "",
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=list(CHECKS))
    args = ap.parse_args()
    bad = set(args.only) - set(CHECKS)
    if bad:
        ap.error(f"unknown checks {sorted(bad)}; choose from {CHECKS}")
    fns = dict(sniper=chk_sniper, binning=chk_binning, mirror=chk_mirror, soft=chk_soft, raises=chk_raises)
    lines = ["# Follow-up diagnostics (experiments/adversarial_diagnostics.py)", ""]
    for c in CHECKS:
        if c in args.only:
            t0 = time.time()
            part = fns[c]()
            print("\n".join(part), f"({c}: {time.time() - t0:.0f}s)", sep="\n", flush=True)
            lines += part
    (OUT / "diagnostics.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

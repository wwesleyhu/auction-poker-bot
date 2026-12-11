"""Adjustments adopted into final v2 (docs/adversarial-evaluation.md §5-§6), each measured against v1.

The baseline is final v1 (results/frozen/final_v1.json: the bot evaluated in §3-§4, re-recorded
under the current code with an identical behavior fingerprint). Every variant is a parameter override
of v1; "v2" is all three, and the script checks it equals the frozen v2 record
(results/frozen/final_v2.json). The rollback rule below removed raise-state, giving v3 (doc §7).

    v1              the baseline record
    cap-off         anti_push_mode = "off": never cap the bid at b*
    cap-calibrated  anti_push_mode = "calibrated": cap only on a significant calibration excess
    raise-state     raise_by_card_state: the raiser's aggression rate per auction outcome
    raise-eps       raise_contamination: epsilon-contaminated postflop likelihood, eps from showdowns
    v2              cap-calibrated + raise-state + raise-eps (= frozen final v2)

Sections
    field    each variant vs. every local baseline and every adaptive bot (BASELINES + ADVERSARIAL),
             duplicate matches, seeds 9600+ (fresh: no earlier experiment used them), paired by seed
             against v1. Also the share of auctions where the anti-push cap bound.
    raises   the raise-spot diagnostic of experiments/adversarial_deep.py (final's equity estimate vs.
             the true equity against counter_cbet's cards, wrong folds) for v1 and each raise
             variant, on its seeds (7400+), so before and after use the same yardstick.
    confirm  the composite the rule kept (v3 = cap-calibrated + raise-eps, checked equal to
             results/frozen/final_v3.json) vs. v1 on fresh seeds 9700+. The components were selected
             on 9600+, so an estimate on those seeds is biased up (selection, a.k.a. winner's curse);
             this one is not. Writes its own report, results/candidates_confirm.md, and the per-seed
             scores, so later versions can be paired against them.

Rollback rule, fixed before the run (a component stays in final only if all hold):
    1. its pooled paired difference vs. v1 has a 95% CI lower bound > 0 on at least one set
       (BASELINES or ADVERSARIAL);
    2. neither set's pooled difference has a 95% CI upper bound < 0 (no significant loss on a set);
    3. no single opponent shows a significant loss (CI upper bound < 0) larger than 100 bb/100.
A component that fails is removed from apbot.registry.FINAL_DESIGN and final is re-frozen as v3. The
resulting final is then checked against GTO Wizard with experiments/official_benchmark.py (the local
field does not contain it, and mu = 4.2 was chosen there).

Confirmation rule for v3, fixed before the confirm run: the same three conditions, applied to v3 vs. v1
on seeds 9700+. If condition 2 or 3 fails (a significant loss on a set or on one opponent), final
reverts to v1. If only condition 1 fails (no significant gain on either set, no significant loss), v3
stays: its mechanisms are measured (doc §4-§5) and the rule has no evidence against them; the report
says the gain did not replicate.

    uv run python experiments/candidates.py [field] [raises] [confirm] [--matches N] [--hands N]

Writes results/candidates.md (field, raises), results/candidates_confirm.md (confirm) and
results/candidates/*.csv. Refuses to run if a frozen record it uses differs from the code.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from _common import RESULTS
from adversarial import ci_str, match_scores
from adversarial_deep import chk_raises, run
from freeze_final import check, load, spec_from_freeze

from apbot.registry import ADVERSARIAL, BASELINES

VARIANTS: dict[str, dict] = {
    "v1": {},
    "cap-off": dict(anti_push_mode="off"),
    "cap-calibrated": dict(anti_push_mode="calibrated"),
    "raise-state": dict(raise_by_card_state=True),
    "raise-eps": dict(raise_contamination=True),
    "v2": dict(anti_push_mode="calibrated", raise_by_card_state=True, raise_contamination=True),
    "v3": dict(anti_push_mode="calibrated", raise_contamination=True),
}
FIELD_VARIANTS = ("v1", "cap-off", "cap-calibrated", "raise-state", "raise-eps", "v2")
CONFIRM_VARIANTS = ("v1", "v3")
RAISE_VARIANTS = ("v1", "raise-state", "raise-eps", "v2")
SECTIONS = ("field", "raises", "confirm")
REPORTS = {"field": "candidates.md", "raises": "candidates.md", "confirm": "candidates_confirm.md"}
SEED_FIELD = 9600
SEED_CONFIRM = 9700
OUT = RESULTS / "candidates"


def spec(name: str) -> dict:
    """Variant ``name``: v1's frozen parameters plus its overrides."""
    base = spec_from_freeze(load("v1"), name)
    return {**base, "params": {**base["params"], **VARIANTS[name]}}


def check_variant_is_frozen(version: str) -> list[str]:
    """Variant ``version`` must be exactly that frozen record, or the comparison is not of it."""
    rec, var = spec_from_freeze(load(version))["params"], spec(version)["params"]
    diff = sorted(k for k in set(rec) | set(var) if rec.get(k) != var.get(k))
    return [f"variant {version} differs from the frozen {version} record in {diff}"] if diff else []


def _pooled(score: pd.Series, variant: str, opps, seeds) -> np.ndarray:
    """Per seed: the variant's paired difference vs. v1, averaged over ``opps``."""
    out = []
    for s in seeds:
        d = [score.loc[(variant, o, s)] - score.loc[("v1", o, s)] for o in opps]
        out.append(np.mean(d))
    return np.array(out)


def _ci(x: np.ndarray) -> tuple[float, float, float]:
    from apbot.stats import mean_ci

    return mean_ci(np.asarray(x, float))


def field(
    matches: int,
    hands: int,
    out: Path,
    workers: int | None = None,
    variants: tuple[str, ...] = FIELD_VARIANTS,
    seed0: int = SEED_FIELD,
    tag: str = "field",
    title: str = "Field: every variant vs. final v1",
) -> list[str]:
    opps = (*BASELINES, *ADVERSARIAL)
    seeds = [seed0 + m for m in range(matches)]
    jobs = [(spec(v), o, s, hands, False) for v in variants for o in opps for s in seeds]
    games, diags = run(jobs, workers)
    score = match_scores(games)
    score.rename("bb100").reset_index().to_csv(out / f"{tag}_scores.csv", index=False)
    capped = (
        pd.DataFrame(
            [
                dict(a=d["a"], b=d["b"], capped=np.mean([bool(x["capped"]) for x in d["auctions"]] or [0.0]))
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
            set="adversarial" if o in ADVERSARIAL else "baseline",
            v1=round(score.xs(("v1", o), level=("a", "b")).mean()),
            v1_capped=round(capped.get(("v1", o), np.nan), 3),
        )
        for v in variants[1:]:
            d = (score.xs((v, o), level=("a", "b")) - score.xs(("v1", o), level=("a", "b"))).to_numpy()
            r[v] = ci_str(d)
            r[f"{v}_capped"] = round(capped.get((v, o), np.nan), 3)
        rows.append(r)
    per_opp = pd.DataFrame(rows)
    per_opp.to_csv(out / f"{tag}_per_opponent.csv", index=False)

    summary = []
    for v in variants[1:]:
        rec = dict(variant=v)
        ok1, ok2 = False, True
        for lab, names in (("baselines", BASELINES), ("adversarial", ADVERSARIAL)):
            m, lo, hi = _ci(_pooled(score, v, names, seeds))
            rec[lab] = ci_str(_pooled(score, v, names, seeds))
            ok1 |= lo > 0
            ok2 &= not hi < 0
        worst = []
        for o in opps:
            d = (score.xs((v, o), level=("a", "b")) - score.xs(("v1", o), level=("a", "b"))).to_numpy()
            m, lo, hi = _ci(d)
            if hi < 0 and m < -100:
                worst.append(f"{o} {m:+.0f}")
        rec["significant_losses_over_100"] = ", ".join(worst) or "none"
        rec["keep (rule 1-3)"] = "yes" if ok1 and ok2 and not worst else "no"
        summary.append(rec)
    summ = pd.DataFrame(summary)
    summ.to_csv(out / f"{tag}_summary.csv", index=False)
    show = per_opp[["opponent", "set", "v1", *variants[1:]]]
    caps = per_opp[["opponent", "v1_capped", *[f"{v}_capped" for v in variants[1:4]]]]
    return [
        f"## {title}",
        "",
        f"{matches} duplicate {hands}-hand matches per variant x opponent, seeds {seed0}+, "
        "paired by seed. "
        "Pooled = per seed, the mean difference over the set, then a 95% CI across seeds. The decision rule "
        "is in the script's docstring, fixed before the run.",
        "",
        summ.to_markdown(index=False),
        "",
        "Per opponent (variant minus v1, bb/100):",
        "",
        show.to_markdown(index=False),
        "",
        "Share of auctions where the anti-push cap bound:",
        "",
        caps.to_markdown(index=False),
        "",
    ]


def raises(matches: int) -> list[str]:
    out = []
    for v in RAISE_VARIANTS:
        out += chk_raises(matches, spec(v))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sections", nargs="*", help=f"any of {', '.join(SECTIONS)} (default: all)")
    ap.add_argument("--matches", type=int, default=10)
    ap.add_argument("--hands", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    unknown = set(args.sections) - set(SECTIONS)
    if unknown:
        ap.error(f"unknown sections {sorted(unknown)}; choose from {SECTIONS}")
    sections = args.sections or SECTIONS
    versions = ["v1", "v2"] + (["v3"] if "confirm" in sections else [])
    problems = [x for v in versions for x in check(load(v))]
    problems += [x for v in versions[1:] for x in check_variant_is_frozen(v)]
    if problems:
        raise SystemExit("frozen records don't match the code:\n" + "\n".join(problems))
    OUT.mkdir(parents=True, exist_ok=True)
    headers = {
        "candidates.md": [
            "# final v2's adjustments, each against v1 (experiments/candidates.py)",
            "",
            f"Baseline v1 vs. frozen v2 (code digest `{load('v2')['code_digest']}`). "
            "Variants and the rollback rule: the script's docstring and docs/adversarial-evaluation.md §6.",
            "",
        ],
        "candidates_confirm.md": [
            "# final v3 vs. v1 on fresh seeds (experiments/candidates.py confirm)",
            "",
            f"v3 = v1 + the components the rollback rule kept (frozen v3, code digest "
            f"`{load('v3')['code_digest']}`). Predictions written before this run: "
            "docs/adversarial-evaluation.md §7.",
            "",
        ],
    }
    lines = {REPORTS[s]: list(headers[REPORTS[s]]) for s in sections}
    for s in sections:
        t0 = time.time()
        if s == "field":
            part = field(args.matches, args.hands, OUT, args.workers)
        elif s == "confirm":
            part = field(
                args.matches,
                args.hands,
                OUT,
                args.workers,
                variants=CONFIRM_VARIANTS,
                seed0=SEED_CONFIRM,
                tag="confirm",
                title="Confirmation: final v3 vs. final v1, fresh seeds",
            )
        else:
            part = raises(args.matches)
        print("\n".join(part), f"({s}: {time.time() - t0:.0f}s)", sep="\n", flush=True)
        lines[REPORTS[s]] += part
        (RESULTS / REPORTS[s]).write_text("\n".join(lines[REPORTS[s]]) + "\n")


if __name__ == "__main__":
    main()

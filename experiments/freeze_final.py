"""Freeze the submitted bot ``final`` so later experiments compare against exactly this version.

    uv run python experiments/freeze_final.py --version v2       # freeze final as v2 (and make it current)
    uv run python experiments/freeze_final.py --check            # exit 1 if the current final differs
    uv run python experiments/freeze_final.py --check --version v1
    uv run python experiments/freeze_final.py --version v1 --params-from results/raw/old.json --no-current

Versions: every freeze is kept as ``results/frozen/final_<version>.json``; ``results/frozen_final.json``
is the current final, the one experiments compare against. ``--params-from`` re-records an earlier
version's parameters under the current code (its code digest changes; its behavior fingerprint must
not), so a baseline survives code changes that leave its play alone. ``final``'s parameters come from
``apbot.registry.final_params()``: the tuned values plus ``FINAL_DESIGN``, the design choices adopted
from the adversarial evaluation (recorded in the record as ``design``).

The record holds three things:
* **Parameters.** The full ``StrategyParams`` and the ablation row (A8, lead lock off), written out
  explicitly. Experiments that read the freeze (adversarial.py) build ``final`` from these values, not
  from the tuned-parameter files, so retuning can't silently change the frozen baseline.
* **Code fingerprint.** SHA-256 of every source file ``final``'s decisions depend on (core, eval,
  strategy, logs, the opponent model, range and tracker, the preflop table), plus the git commit and
  whether the working tree had uncommitted changes.
* **Behavior fingerprint.** The chip result of a fixed 300-hand match against ``made_hand``, played by
  the same parameters at ladder step A7. That step has fixed rollout counts, so the match is
  deterministic given the seed. ``final`` itself (A8) sizes its rollouts from the clock, so its exact
  play depends on machine load and can't be fingerprinted. The time manager's code is covered by
  the source hashes.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime

from _common import RESULTS, ROOT

from apbot.core.config import GameConfig
from apbot.engine.match import play_match
from apbot.registry import FINAL_DESIGN, final_params
from apbot.strategy.params import StrategyParams
from apbot.tournament import build_bot

FROZEN = RESULTS / "frozen_final.json"  # the current final
FROZEN_DIR = RESULTS / "frozen"  # every version
PKG = ROOT / "src" / "apbot"
SOURCES = sorted(
    [
        *(PKG / "core").glob("*.py"),
        *(PKG / "eval").glob("*.py"),
        *(PKG / "strategy").glob("*.py"),
        *(PKG / "logs").glob("*.py"),
        PKG / "opponents" / "model.py",
        PKG / "opponents" / "range.py",
        PKG / "opponents" / "tracker.py",
        PKG / "data" / "preflop.npz",
    ]
)
FINGERPRINT_JOB = dict(opponent="made_hand", seed=20261210, hands=300)


def source_hashes() -> dict[str, str]:
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES}


def digest(hashes: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]


def behavior(params: dict) -> dict:
    params = {k: tuple(v) if isinstance(v, list) else v for k, v in params.items()}
    spec = dict(name="final@A7", step=7, lead_lock=False, params=params)
    df = play_match(
        build_bot(spec),
        build_bot(FINGERPRINT_JOB["opponent"]),
        GameConfig(),
        FINGERPRINT_JOB["hands"],
        FINGERPRINT_JOB["seed"],
    )
    deltas = df.a_delta.to_numpy()
    return dict(
        **FINGERPRINT_JOB,
        chips=int(deltas.sum()),
        sha256=hashlib.sha256(deltas.astype("int64").tobytes()).hexdigest()[:16],
    )


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def spec_from_freeze(record: dict, name: str = "final") -> dict:
    """The frozen final as a tournament BotSpec (ladder row and parameters from the record)."""
    params = {k: tuple(v) if isinstance(v, list) else v for k, v in record["params"].items()}  # JSON lists
    return dict(name=name, step=record["ladder_step"], lead_lock=record["lead_lock"], params=params)


def check(record: dict) -> list[str]:
    """Differences between the frozen record and the current code (empty list = frozen bot intact)."""
    problems = []
    now = source_hashes()
    changed = sorted(k for k in set(now) | set(record["sources"]) if now.get(k) != record["sources"].get(k))
    if changed:
        problems.append(f"source files changed since the freeze: {changed}")
    b = behavior(record["params"])
    if b["sha256"] != record["behavior"]["sha256"]:
        problems.append(f"behavior fingerprint differs: {b} vs frozen {record['behavior']}")
    return problems


def load(version: str | None = None) -> dict:
    """The current frozen final, or a given version's record."""
    path = FROZEN if version is None else FROZEN_DIR / f"final_{version}.json"
    return json.loads(path.read_text())


def make_record(params: dict, version: str, design: dict, parent: str | None) -> dict:
    params = {k: list(v) if isinstance(v, tuple) else v for k, v in params.items()}  # JSON
    hashes = source_hashes()
    return dict(
        name="final",
        version=version,
        parent=parent,
        design=design,
        frozen_at=datetime.now(UTC).isoformat(timespec="seconds"),
        ladder_step=8,
        lead_lock=False,
        params=params,
        git_commit=git("rev-parse", "--short", "HEAD"),
        git_dirty=bool(git("status", "--porcelain")),
        code_digest=digest(hashes),
        sources=hashes,
        behavior=behavior(params),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare a record with the current code")
    ap.add_argument("--version", help="version label (required when freezing)")
    ap.add_argument("--params-from", help="re-record this record's parameters (a past version)")
    ap.add_argument("--no-current", action="store_true", help="don't make this version the current final")
    args = ap.parse_args()
    if args.check:
        problems = check(load(args.version))
        print("\n".join(problems) or f"frozen final {args.version or '(current)'} intact")
        sys.exit(1 if problems else 0)
    if not args.version:
        ap.error("--version is required when freezing")
    previous = load() if FROZEN.exists() else None
    if args.params_from:
        src = json.loads(open(args.params_from).read())
        old = {k: tuple(v) if isinstance(v, list) else v for k, v in src["params"].items()}
        # every field explicit: options added after that record take their defaults (= its behavior)
        params, design = (
            dataclasses.asdict(dataclasses.replace(StrategyParams(), **old)),
            src.get("design", {}),
        )
        parent = src.get("version", "unversioned")
    else:
        params, design = dataclasses.asdict(final_params()), dict(FINAL_DESIGN)
        parent = previous.get("version", "unversioned") if previous else None
    record = make_record(params, args.version, design, parent)
    FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    out = FROZEN_DIR / f"final_{args.version}.json"
    if out.exists():
        raise SystemExit(f"{out.relative_to(ROOT)} exists: versions are never overwritten; pick a new label")
    out.write_text(json.dumps(record, indent=2))
    if not args.no_current:
        FROZEN.write_text(json.dumps(record, indent=2))
    print(json.dumps({k: v for k, v in record.items() if k not in ("sources", "params")}, indent=2))
    print(
        f"-> {out.relative_to(ROOT)}" + ("" if args.no_current else f" (current: {FROZEN.relative_to(ROOT)})")
    )


if __name__ == "__main__":
    main()

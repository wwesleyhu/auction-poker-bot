"""Milestone 5: play a match through the OFFICIAL 2024 engine (sockets, game clock, eval7 showdowns).

    uv run python experiments/run_official_match.py \
        build/mit_bots/eq+threshold+opp external/mitpoker-2024/csrc

Copies external/engine-2024/engine.py into a run directory with a generated config.py (the engine
imports config from its own folder), runs it, and parses the final bankrolls from gamelog.txt.
Needs eval7 (``uv sync --extra reference``). Repeat with different seeds/runs and aggregate: one
1000-hand match is far too noisy on its own (see docs/system-design.md §9).
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "external" / "engine-2024" / "engine.py"

CONFIG = """PLAYER_1_NAME = {a_name!r}
PLAYER_1_PATH = {a_path!r}
PLAYER_2_NAME = {b_name!r}
PLAYER_2_PATH = {b_path!r}
GAME_LOG_FILENAME = 'gamelog'
PLAYER_LOG_SIZE_LIMIT = 524288
ENFORCE_GAME_CLOCK = True
STARTING_GAME_CLOCK = 30.
BUILD_TIMEOUT = 10.
CONNECT_TIMEOUT = 10.
NUM_ROUNDS = {rounds}
STARTING_STACK = 400
BIG_BLIND = 2
SMALL_BLIND = 1
"""


def run(a: Path, b: Path, rounds: int, tag: str) -> dict:
    if not ENGINE.exists():
        sys.exit("missing external/engine-2024: run scripts/fetch_references.sh")
    a_name, b_name = "A_" + a.name.replace("+", "_"), "B_" + b.name.replace("+", "_")
    run_dir = ROOT / "results" / "raw" / "official" / f"{tag}{a_name}_vs_{b_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(ENGINE, run_dir / "engine.py")
    (run_dir / "config.py").write_text(CONFIG.format(a_name=a_name, a_path=str(a.resolve()), b_name=b_name,
                                                     b_path=str(b.resolve()), rounds=rounds))
    subprocess.run([sys.executable, "engine.py"], cwd=run_dir, check=True)
    final = [ln for ln in (run_dir / "gamelog.txt").read_text().splitlines() if ln.startswith("Final")][-1]
    bank = dict(re.findall(r"(\S+) \((-?\d+)\)", final))
    out = {"a": a.name, "b": b.name, "rounds": rounds, "dir": str(run_dir.relative_to(ROOT)),
           "a_chips": int(bank[a_name]), "b_chips": int(bank[b_name])}
    out["a_bb100"] = out["a_chips"] / 2 / rounds * 100
    out["timeout"] = "ran out of time" in (run_dir / "gamelog.txt").read_text()
    print(out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bot_a", type=Path)
    ap.add_argument("bot_b", type=Path)
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    run(args.bot_a, args.bot_b, args.rounds, args.tag)

"""Shared experiment helpers."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Python 3.13 skips .pth files that carry the macOS "hidden" flag, which silently disables the
# editable install when the project lives in a synced folder. Don't depend on it.
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

import json  # noqa: E402
import os  # noqa: E402

os.environ.setdefault("NUMBA_NUM_THREADS", "1")  # one process per core; no nested threading
TUNED = RESULTS / "tuned_params.json"


def tuned_params() -> dict:
    """Parameters chosen by experiments/tune.py on the TRAIN opponents ({} = defaults)."""
    return json.loads(TUNED.read_text())["params"] if TUNED.exists() else {}


def ladder_spec(step: int, params: dict | None = None, lead_lock: bool | None = None,
                name: str | None = None) -> dict:
    return dict(name=name or f"A{step}", step=step, lead_lock=lead_lock,
                params=tuned_params() if params is None else params)

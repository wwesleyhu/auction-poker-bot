"""One JSON line per hand (strategy TDD §14): every hand, not only showdowns.

Records feed offline analysis: the leak test (experiments/leak_test.py), PnL breakdowns and the
auction scatter plots. Named ``apbot.logs`` (not the TDD's ``logging``) so it can't be confused with
the standard-library module.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")


class HandLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w")

    def write(self, record: dict) -> None:
        self._f.write(json.dumps(record, default=_default) + "\n")

    def close(self) -> None:
        self._f.close()

    def __del__(self) -> None:
        if not self._f.closed:
            self._f.close()


def read(path: str | Path) -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]

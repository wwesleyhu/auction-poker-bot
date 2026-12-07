"""Milestone 2: equity speed + accuracy. Writes results/bench_equity.csv.

Target: >= 100k rollouts/s (numba). Accuracy: |ours - reference| within 3 standard errors on the
spot set below. References are exact (full enumeration with eval7): experiments/equity_reference.py.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from _common import RESULTS

from apbot.core.cards import parse_cards
from apbot.eval.equity import holdem_equity

SPOTS = [  # (name, hero, board, villain or None = random hand, exact equity)
    ("AA vs KK pre", "AsAh", "", "KdKc", 0.81255),
    ("flush draw vs TP", "As5s", "Ks9s2d", "KhQd", 0.45859),
    ("3 hole vs random", "8s9sJd", "2c7dTh", None, 0.96827),
]


def main(n: int = 200_000) -> None:
    rows = []
    rng = np.random.default_rng(0)
    holdem_equity(parse_cards("AsAh"), (), None, 1_000, rng)  # numba warm-up / JIT compile
    for name, hero, board, vil, ref in SPOTS:
        t0 = time.perf_counter()
        villain = None if vil is None else [parse_cards(vil)]
        r = holdem_equity(parse_cards(hero), parse_cards(board), villain, n, rng)
        dt = time.perf_counter() - t0
        rows.append(dict(spot=name, equity=r.equity, stderr=r.stderr, reference=ref,
                         z=(r.equity - ref) / r.stderr, rollouts_per_s=n / dt))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "bench_equity.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

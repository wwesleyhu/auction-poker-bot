"""Build src/apbot/data/preflop.npz (strategy TDD §8) and results/preflop.csv.

Per class: equity vs. a random hand (n_eq rollouts), the auction bonus E_flop[Delta] (n_aux CRN
rollouts) and a row of the class-vs-class equity matrix (n_pair rollouts per cell). One process per
class; deterministic given --seed. ~1 minute on 10 cores.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from _common import RESULTS

from apbot.core.combos import COMBOS_PER_CLASS, N_CLASSES, class_name
from apbot.eval import preflop_tables as T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-eq", type=int, default=400_000)
    ap.add_argument("--n-aux", type=int, default=400_000)
    ap.add_argument("--n-pair", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    job = partial(T.build_row, n_eq=args.n_eq, n_aux=args.n_aux, n_pair=args.n_pair, seed=args.seed)
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        rows = list(pool.map(job, range(N_CLASSES)))
    eq, eq_se, aux, aux_se = (np.array([r[i] for r in rows]) for i in range(4))
    eq_vs = np.stack([r[4] for r in rows])
    meta = dict(n_eq=args.n_eq, n_aux=args.n_aux, n_pair=args.n_pair, seed=args.seed)
    T.save(eq, eq_se, aux, aux_se, eq_vs, meta)
    df = pd.DataFrame(dict(hand=[class_name(c) for c in range(N_CLASSES)], combos=COMBOS_PER_CLASS,
                           equity=eq, equity_se=eq_se, aux_bonus=aux, aux_bonus_se=aux_se))
    df.sort_values("equity", ascending=False).to_csv(RESULTS / "preflop.csv", index=False)
    print(df.sort_values("equity", ascending=False).head(8).to_string(index=False))
    print(df.sort_values("aux_bonus", ascending=False).head(5).to_string(index=False))
    print(f"wrote {T.TABLE_PATH}")


if __name__ == "__main__":
    main()

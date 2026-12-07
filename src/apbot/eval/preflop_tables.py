"""Precomputed preflop tables over the 169 hand classes (strategy TDD §8).

* ``eq_pf[c]``: equity of class c vs. a uniformly random hand, 2 vs. 2 cards to the river
  [Canonical definition]. All combos of a class have the same value by suit symmetry.
* ``aux_bonus[c]`` = E_flop[Delta | c]: the average value of winning the auction card, Delta =
  e_W - e_L vs. a random hand, over random flops [Heuristic feature, TDD §8]. Also serves as the
  cached Delta for the clock fallback (TDD §7).
* ``eq_vs[c1, c2]``: equity of class c1 vs. class c2, averaged over the non-conflicting combos of both
  classes, symmetrized so eq_vs[a, b] + eq_vs[b, a] = 1. Equity vs. a range is then the class-weight
  average of a row, which ignores card removal between our specific combo and the range beyond what
  the class averages already contain [Heuristic approximation].

Built by experiments/build_preflop_table.py (Monte Carlo; SEs are stored alongside) and shipped as
``apbot/data/preflop.npz`` so the bot never computes preflop equity at decision time.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from apbot.core.combos import CLASS_OF_COMBO, COMBOS, N_CLASSES, hand_class
from apbot.eval.equity import equity_pair_crn, equity_samples

TABLE_PATH = Path(__file__).resolve().parents[1] / "data" / "preflop.npz"


@dataclass(frozen=True)
class PreflopTables:
    eq_pf: np.ndarray  # (169,)
    aux_bonus: np.ndarray  # (169,)
    eq_vs: np.ndarray  # (169, 169)
    meta: dict

    def eq_vs_range(self, hole: tuple[int, ...], combo_weights: np.ndarray) -> float:
        """Equity of our 2-card hand vs. a range given as weights over the 1326 combos."""
        w = np.bincount(CLASS_OF_COMBO, weights=combo_weights, minlength=N_CLASSES)
        return float(self.eq_vs[hand_class(*hole)] @ (w / w.sum()))

    def value(self, hole: tuple[int, ...], kappa_a: float) -> float:
        """v(c) = eq_pf(c) + kappa_a * aux_bonus(c) (TDD §8)."""
        c = hand_class(*hole)
        return float(self.eq_pf[c] + kappa_a * self.aux_bonus[c])

    def combo_values(self, kappa_a: float) -> np.ndarray:
        """v for each of the 1326 combos, for strength percentiles of preflop ranges."""
        return (self.eq_pf + kappa_a * self.aux_bonus)[CLASS_OF_COMBO]


@cache
def load(path: Path = TABLE_PATH) -> PreflopTables:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `uv run python experiments/build_preflop_table.py`")
    z = np.load(path, allow_pickle=False)
    meta = {k[5:]: z[k].item() for k in z.files if k.startswith("meta_")}
    return PreflopTables(z["eq_pf"], z["aux_bonus"], z["eq_vs"], meta)


# ---------------------------------------------------------------------- building (offline)


def _class_combos(cls: int) -> np.ndarray:
    return COMBOS[CLASS_OF_COMBO == cls]


@dataclass(frozen=True)
class _ClassRange:
    combos: np.ndarray
    w: np.ndarray


def build_row(c1: int, n_eq: int, n_aux: int, n_pair: int, seed: int
              ) -> tuple[float, float, float, float, np.ndarray]:
    """(eq_pf, se, aux_bonus, se, eq_vs row) for one class; one process per class in the builder."""
    rng = np.random.default_rng([seed, c1])
    hero_combos = _class_combos(c1)
    rep = tuple(int(x) for x in hero_combos[0])
    eq = equity_samples(rep, (), None, n_eq, rng).x
    aux = equity_pair_crn(rep, (), None, n_aux, rng)
    row = np.empty(N_CLASSES)
    for c2 in range(N_CLASSES):
        opp = _class_combos(c2)
        total, count = 0.0, 0
        per = max(1, n_pair // len(hero_combos))
        for h in hero_combos:
            ok = ~np.isin(opp, h).any(axis=1)
            if not ok.any():
                continue
            villain = _ClassRange(opp[ok], np.ones(ok.sum()))
            x = equity_samples(tuple(int(v) for v in h), (), villain, per, rng).x
            total += x.sum()
            count += len(x)
        row[c2] = total / count
    return (float(eq.mean()), float(eq.std(ddof=1) / np.sqrt(n_eq)), aux.delta, aux.se_delta, row)


def save(eq_pf, eq_se, aux, aux_se, eq_vs, meta: dict, path: Path = TABLE_PATH) -> None:
    sym = (eq_vs + (1.0 - eq_vs.T)) / 2.0
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, eq_pf=eq_pf, eq_pf_se=eq_se, aux_bonus=aux, aux_bonus_se=aux_se, eq_vs=sym,
                        **{f"meta_{k}": np.asarray(v) for k, v in meta.items()})
    load.cache_clear()

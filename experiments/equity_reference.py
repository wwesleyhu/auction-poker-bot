"""Exact reference equities for bench_equity.py, by full enumeration with eval7 (the official
engine's evaluator). Needs the reference extra: uv sync --extra reference. Takes ~2 s."""

from __future__ import annotations

import itertools

import eval7

SPOTS = [("AsAh", "", "KdKc"), ("AsKd", "", "2c2h"), ("As5s", "Ks9s2d", "KhQd"), ("8s9sJd", "2c7dTh", None)]
DECK = [r + s for r in "23456789TJQKA" for s in "cdhs"]


def _cards(s: str) -> list[str]:
    return [s[i : i + 2] for i in range(0, len(s), 2)]


def exact_equity(hero: str, board: str, villain: str | None) -> float:
    """Win + half ties, enumerating every villain hand (if None) and every runout."""
    h, b = _cards(hero), _cards(board)
    rest = [c for c in DECK if c not in h + b + (_cards(villain) if villain else [])]
    villains = [_cards(villain)] if villain else [list(v) for v in itertools.combinations(rest, 2)]
    ev = {c: eval7.Card(c) for c in DECK}
    score = n = 0.0
    for v in villains:
        pool = [c for c in rest if c not in v]
        for run in itertools.combinations(pool, 5 - len(b)):
            full = b + list(run)
            a = eval7.evaluate([ev[c] for c in h + full])
            o = eval7.evaluate([ev[c] for c in v + full])
            score += 1.0 if a > o else 0.5 if a == o else 0.0
            n += 1
    return score / n


if __name__ == "__main__":
    for spot in SPOTS:
        print(spot, round(exact_equity(*spot), 5))

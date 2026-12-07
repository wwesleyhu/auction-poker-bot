"""Layering rules from docs/system-design.md §3, checked on the import graph (static, via ast).

The big one: strategy/opponents/eval must never import the engine, so a bot can only know what its
RoundView tells it. Same spirit as Project 1's "the bot never sees a counterparty's type" test.
"""

import ast
import dataclasses
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1] / "src" / "apbot"

FORBIDDEN = {
    "core": ("apbot.eval", "apbot.strategy", "apbot.opponents", "apbot.engine", "apbot.tournament"),
    "eval": ("apbot.strategy", "apbot.opponents", "apbot.engine", "apbot.tournament"),
    "strategy": ("apbot.engine", "apbot.tournament"),
    "opponents": ("apbot.engine", "apbot.tournament"),
    "logs": ("apbot.eval", "apbot.strategy", "apbot.opponents", "apbot.engine", "apbot.tournament"),
}


def imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
    return out


@pytest.mark.parametrize("layer", sorted(FORBIDDEN))
def test_layering(layer):
    bad = []
    for f in (PKG / layer).rglob("*.py"):
        for mod in imports(f):
            if mod.startswith(FORBIDDEN[layer]):
                bad.append(f"{f.relative_to(PKG)} imports {mod}")
    assert not bad, "\n".join(bad)


def test_round_view_has_no_opponent_cards():
    from apbot.core.types import RoundView

    names = {f.name for f in dataclasses.fields(RoundView)}
    assert not {n for n in names if "opp" in n and ("hole" in n or "hand" in n) and n != "opp_n_hole"}

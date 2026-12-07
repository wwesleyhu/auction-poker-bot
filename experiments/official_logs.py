"""Parse official-engine game logs (engine-2024 @ 3473fac) into one record per hand, with full
information: the engine logs both players' hole cards, including the auction card.

Engine facts relied on (engine.py): "bets N" / "raises to N" give the actor's street total (pip);
street headers give each player's total contribution so far, and the flop header is printed again
after the auction with the payments included; stacks reset to 400 every hand; the auction card is
``deck.peek(48)[-1]`` whoever wins (engine.py:171-180), the board ``deck.peek(5)``.

All-in adjustment: a flop or turn all-in that is called has a fixed expected value given both hands
and the board, (P(win) - P(lose)) x 400, computed exactly by enumerating every runout. Replacing the
realized +/-400 by it removes the card luck of those hands and roughly halves the CI of a match set
(docs/gtowizard-diagnostics.md §1). Preflop all-ins are left as realized (the auction cards are luck).
"""

from __future__ import annotations

import re
from itertools import combinations
from pathlib import Path

import numpy as np
from _common import ROOT  # noqa: F401  (puts src/ on sys.path)

from apbot.core.cards import parse_cards
from apbot.eval.hand_eval import category_of, evaluate, evaluate_batch

STACK = 400
OPP = "B_gtowizard"
HDR = re.compile(r"^(Flop|Turn|River) \[([^\]]*)\], (\S+) \((-?\d+)\), (\S+) \((-?\d+)\)$")


def parse_log(path: Path) -> list[dict]:
    """One dict per hand, from player A's point of view ("us")."""
    text = path.read_text()
    me = re.search(r"A_\S+", text.splitlines()[0]).group(0)
    op = re.search(r"B_\S+", text.splitlines()[0]).group(0)
    out = []
    for hand_no, block in enumerate(text.split("\nRound #")[1:], 1):
        h = dict(
            bot=me[2:],
            hand=hand_no,
            us_sb=None,
            us=(),
            them=(),
            us3=None,
            them3=None,
            bid_us=None,
            bid_them=None,
            board=(),
            events=[],
            hdrs={},
            delta=0,
            showdown=False,
        )
        street = "preflop"
        contrib = {me: 0, op: 0}  # total contribution at the start of the current street
        for ln in block.splitlines()[1:]:
            if ln.endswith("posts the blind of 1"):
                h["us_sb"] = ln.startswith(me)
            elif " dealt [" in ln and "auction" not in ln:
                who, cards = ln.split(" dealt ")
                h["us" if who == me else "them"] = parse_cards(cards.strip("[]"))
            elif "won the auction and was dealt" in ln:
                c = parse_cards(ln.split("[")[1].rstrip("]"))[0]
                h["us3" if ln.split()[0] == me else "them3"] = c
            elif m := HDR.match(ln):
                street = m.group(1).lower()
                h["board"] = parse_cards(m.group(2))
                contrib = {m.group(3): int(m.group(4)), m.group(5): int(m.group(6))}
                h["hdrs"][street] = dict(us=contrib[me], them=contrib[op])
            elif " bids " in ln and not ln.startswith("Players"):
                who, amt = ln.split(" bids ")
                h["bid_us" if who == me else "bid_them"] = int(amt)
            elif " awarded " in ln:
                if ln.startswith(me):
                    h["delta"] = int(ln.split()[-1])
            elif " shows " in ln:
                h["showdown"] = True
            else:
                parts = ln.split()
                if len(parts) < 2 or parts[0] not in (me, op):
                    continue
                who, verb = ("us" if parts[0] == me else "them"), parts[1]
                if verb in ("bets", "raises"):
                    amt = int(parts[-1])
                    h["events"].append(
                        dict(
                            street=street,
                            who=who,
                            act="bet" if verb == "bets" else "raise",
                            to=amt,
                            all_in=contrib[parts[0]] + amt >= STACK,
                        )
                    )
                elif verb in ("calls", "checks", "folds"):
                    h["events"].append(dict(street=street, who=who, act=verb[:-1]))
        out.append(h)
    return out


def holes(h: dict) -> tuple[tuple, tuple]:
    us = tuple(h["us"]) + ((h["us3"],) if h["us3"] is not None else ())
    them = tuple(h["them"]) + ((h["them3"],) if h["them3"] is not None else ())
    return us, them


def exact_equity(us: tuple, them: tuple, board: tuple) -> tuple[float, float, float]:
    """P(we win), P(tie), P(they win), enumerating every runout. Hole cards may be 2 or 3."""
    dead = set(us) | set(them) | set(board)
    rest = [c for c in range(52) if c not in dead]
    k = 5 - len(board)
    if k == 0:
        a, b = evaluate(list(us) + list(board)), evaluate(list(them) + list(board))
        return float(a > b), float(a == b), float(a < b)
    runs = np.array(list(combinations(rest, k)), dtype=np.int8)
    n = len(runs)
    ru = evaluate_batch(np.hstack([np.tile(np.array(us + board, np.int8), (n, 1)), runs]))
    rt = evaluate_batch(np.hstack([np.tile(np.array(them + board, np.int8), (n, 1)), runs]))
    return float((ru > rt).mean()), float((ru == rt).mean()), float((ru < rt).mean())


def made_category(hole: tuple, board: tuple) -> int:
    return category_of(evaluate(list(hole) + list(board)))


def allin_adjusted(h: dict) -> tuple[float, str | None]:
    """(chips with a called flop/turn all-in replaced by its expectation, street of that all-in)."""
    ev = h["events"]
    for i, e in enumerate(ev):
        if e["act"] in ("bet", "raise") and e["all_in"]:
            nxt = next((x for x in ev[i + 1 :] if x["who"] != e["who"]), None)
            if nxt is None or nxt["act"] != "call":
                return float(h["delta"]), None
            if e["street"] in ("flop", "turn"):
                us, them = holes(h)
                pw, _, pl = exact_equity(us, them, tuple(h["board"][: 3 if e["street"] == "flop" else 4]))
                return (pw - pl) * STACK, e["street"]
            return float(h["delta"]), e["street"]
    return float(h["delta"]), None


def match_chips(path: Path) -> tuple[int, float]:
    """(actual chips, all-in-adjusted chips) for player A over one match log."""
    hands = parse_log(path)
    return sum(h["delta"] for h in hands), sum(allin_adjusted(h)[0] for h in hands)

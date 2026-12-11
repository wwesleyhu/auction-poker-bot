"""Local match runner: two ``Bot`` objects, the in-process rules, no sockets. Implemented (plumbing).

Matches the official engine's procedure: the bots swap seats every hand, a bot that is out of
clock gets the fallback action without being asked, and illegal actions are replaced and counted.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from apbot.core.config import GameConfig
from apbot.core.interfaces import Bot
from apbot.core.rng import bot_rng, match_stream, shuffled_deck
from apbot.core.types import HandResult, MatchInfo
from apbot.engine import holdem_auction as R


@dataclass
class _Side:
    bot: Bot
    bankroll: int = 0
    clock: float = 0.0
    violations: int = 0


def play_hand(sides: Sequence[_Side], seat_of: Sequence[int], deck: tuple[int, ...], cfg: GameConfig,
              round_num: int) -> R.Terminal:
    """Play one hand. ``seat_of[i]`` is the seat (0 = SB) that match side i occupies this hand."""
    side_at = {seat_of[i]: i for i in range(2)}
    state: R.State | R.Terminal = R.initial_state(deck, cfg)

    def info(i: int) -> MatchInfo:
        return MatchInfo(round_num, sides[i].bankroll, sides[i].clock)

    for i in range(2):
        sides[i].bot.new_hand(info(i), R.view(state, seat_of[i], cfg))  # type: ignore[arg-type]

    while isinstance(state, R.State):
        seat = state.active
        side = sides[side_at[seat]]
        if cfg.enforce_clock and side.clock <= 0:
            raw: object = None
        else:
            t0 = time.perf_counter()
            raw = side.bot.act(info(side_at[seat]), R.view(state, seat, cfg))
            side.clock -= time.perf_counter() - t0
        action, bad = R.legalize(state, raw, cfg)
        side.violations += bad
        state = R.apply(state, action, cfg)

    term = state
    for i in range(2):
        sides[i].bankroll += term.deltas[seat_of[i]]
    for i in range(2):
        s = seat_of[i]
        st = term.state
        n_board = 5 if term.showdown else st.street
        result = HandResult(
            seat=s,
            deltas=term.deltas,
            bids=term.bids,
            street=st.street,
            my_hole=st.hands[s],
            opp_hole=st.hands[1 - s] if term.showdown else (),
            board=st.deck[4 : 4 + n_board],
        )
        sides[i].bot.hand_over(info(i), result)
    return term


def play_match(bot_a: Bot, bot_b: Bot, cfg: GameConfig, n_hands: int, root_seed: int = 0,
               a_first_sb: bool = True) -> pd.DataFrame:
    """One match, one row per hand, from A's point of view. Hand h uses deck ``shuffled_deck(root_seed, h)``.

    A is the small blind on even hands when ``a_first_sb`` (the official engine alternates every hand).
    For duplicate play, call again with ``a_first_sb=False`` and the same seed (tournament.py does).
    """
    sides = [_Side(bot_a, clock=cfg.game_clock_s), _Side(bot_b, clock=cfg.game_clock_s)]
    bot_a.new_match(cfg, bot_rng(root_seed, 0 if a_first_sb else 2))
    bot_b.new_match(cfg, bot_rng(root_seed, 1 if a_first_sb else 3))
    for role, bot in enumerate((bot_a, bot_b)):  # optional hook (core/interfaces.py BaseBot)
        hook = getattr(bot, "set_match_stream", None)
        if hook is not None:
            hook(match_stream(root_seed, role))
    rows = []
    for h in range(n_hands):
        a_seat = (h % 2) if a_first_sb else 1 - (h % 2)
        term = play_hand(sides, (a_seat, 1 - a_seat), shuffled_deck(root_seed, h), cfg, h + 1)
        rows.append(dict(
            hand=h, a_seat=a_seat, a_delta=term.deltas[a_seat], street=term.state.street,
            showdown=term.showdown, a_bid=term.bids[a_seat], b_bid=term.bids[1 - a_seat],
            a_n_hole=len(term.state.hands[a_seat]), b_n_hole=len(term.state.hands[1 - a_seat]),
        ))
    df = pd.DataFrame(rows)
    df.attrs.update(
        a=bot_a.name, b=bot_b.name,
        a_violations=sides[0].violations, b_violations=sides[1].violations,
        a_time_used=cfg.game_clock_s - sides[0].clock, b_time_used=cfg.game_clock_s - sides[1].clock,
    )
    return df

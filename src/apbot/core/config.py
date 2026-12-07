"""Game constants for MIT Pokerbots 2024 Auction Hold'em. Source and line references: RULES.md."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GameConfig:
    starting_stack: int = 400  # chips per player, reset every hand
    small_blind: int = 1
    big_blind: int = 2
    n_rounds: int = 1000  # hands per match
    game_clock_s: float = 30.0  # total thinking time per bot per match (~30 ms/hand)
    enforce_clock: bool = False  # local runner: out of time -> check/fold and bid 0, like the official engine

    def __post_init__(self) -> None:
        if not 0 < self.small_blind <= self.big_blind < self.starting_stack:
            raise ValueError("need 0 < small_blind <= big_blind < starting_stack")


DEFAULT = GameConfig()

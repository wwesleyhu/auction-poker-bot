"""Entry point run by the official MIT 2024 engine. scripts/build_mit_bot.sh copies this file to
build/mit_bots/<name>/player.py next to the official ``skeleton`` package.

The bot to run is read from ``bot_name.txt`` beside this file (written by the build script), so two
apbot variants can play each other through the official engine.
"""

from pathlib import Path

import skeleton.actions as actions
from skeleton.bot import Bot as SkeletonBot
from skeleton.runner import parse_args, run_bot

from apbot.engine.mit_adapter import SkeletonPlayer
from apbot.registry import make


class Player(SkeletonPlayer, SkeletonBot):
    """``run_bot`` asserts isinstance(player, skeleton.bot.Bot); SkeletonPlayer's methods take precedence."""


if __name__ == "__main__":
    name = (Path(__file__).parent / "bot_name.txt").read_text().strip()
    run_bot(Player(make(name), actions), parse_args())

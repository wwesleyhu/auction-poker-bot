"""The action tracker must reconstruct the opponent's actions exactly (opponents/tracker.py)."""

import pytest

from apbot.core.config import GameConfig
from apbot.core.interfaces import BaseBot
from apbot.engine.match import play_match
from apbot.opponents.baselines import CheckCallBot, PreflopAllInBot, UniformRandomBot
from apbot.opponents.tracker import HandTracker, event_for

CFG = GameConfig()


def _key(e):
    aggr = e.aggressive
    return (e.street, e.kind, e.facing, e.pot_before, e.to if aggr else 0, e.all_in if aggr else False)


class Truth(BaseBot):
    """Wraps a bot and logs its own actions (the ground truth for the other side's tracker)."""

    def __init__(self, inner):
        self.inner, self.name, self.hands = inner, inner.name, []

    def new_match(self, cfg, rng):
        super().new_match(cfg, rng)
        self.inner.new_match(cfg, rng)

    def new_hand(self, info, view):
        self.hands.append([])
        self.inner.new_hand(info, view)

    def act(self, info, view):
        a = self.inner.act(info, view)
        e = event_for(view, a)
        if e is not None and not (e.kind == "check" and 0 in view.stacks):  # forced checks aren't choices
            self.hands[-1].append(_key(e))
        return a

    def hand_over(self, info, result):
        self.inner.hand_over(info, result)


class Tracked(Truth):
    """Wraps a bot and reconstructs the OPPONENT's actions with HandTracker."""

    def new_hand(self, info, view):
        self.tracker = HandTracker()
        self.tracker.new_hand(view)
        super().new_hand(info, view)
        self.hands[-1] = []

    def act(self, info, view):
        self.hands[-1] += [_key(e) for e in self.tracker.observe(view)]
        a = self.inner.act(info, view)
        self.tracker.record(view, a)
        return a

    def hand_over(self, info, result):
        self.hands[-1] += [_key(e) for e in self.tracker.finish(result, CFG.starting_stack)]
        self.inner.hand_over(info, result)


@pytest.mark.parametrize("mine, theirs", [
    (UniformRandomBot, UniformRandomBot), (CheckCallBot, UniformRandomBot),
    (UniformRandomBot, CheckCallBot), (UniformRandomBot, PreflopAllInBot),
])
def test_reconstruction_matches_truth(mine, theirs):
    a, b = Tracked(mine()), Truth(theirs())
    df = play_match(a, b, CFG, 3000, root_seed=11)
    assert df.attrs["a_violations"] == df.attrs["b_violations"] == 0
    for h, (got, want) in enumerate(zip(a.hands, b.hands, strict=True)):
        assert got == want, f"hand {h}: inferred {got} vs truth {want}"

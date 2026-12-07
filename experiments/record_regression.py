"""Record the regression reference (strategy TDD §17): a fixed-seed duplicate match of the tuned A7
bot (deterministic: fixed rollout counts) against A0, with its 95% CI, in tests/data/regression.json."""

from __future__ import annotations

import json

from _common import ROOT, ladder_spec

from apbot.tournament import run_duplicate, summarize_matches

if __name__ == "__main__":
    bot, opp, seed, hands = ladder_spec(7, name="A7-tuned"), ladder_spec(0, params={}, name="A0"), 99, 2000
    s = summarize_matches(run_duplicate((bot, opp, seed, hands))).iloc[0]
    # one match -> use the per-deck CI (TDD §16 formula) as the tolerance band
    half = s.deck_halfwidth
    ref = dict(bot=bot, opp=opp, seed=seed, hands=hands, bb100=s.bb100, lo=s.bb100 - half, hi=s.bb100 + half)
    (ROOT / "tests" / "data" / "regression.json").write_text(json.dumps(ref, indent=2))
    print(ref)

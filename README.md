# apbot: an Auction Hold'em pokerbot

[![ci](https://github.com/wwesleyhu/auction-poker-bot/actions/workflows/ci.yml/badge.svg)](https://github.com/wwesleyhu/auction-poker-bot/actions/workflows/ci.yml)

A bot for **MIT Pokerbots 2024 Auction Hold'em**, heads-up no-limit hold'em in which both players
submit sealed bids for a third hole card right after the flop. The rules are fully public (the
[official engine](https://github.com/mitpokerbots/engine-2024)), so every result here can be
reproduced and checked.

**In short.** The bot uses simulation to estimate what the extra card is worth. During each match it
learns how its opponent bids, bets and folds, and it picks the bids and bet sizes with the highest
expected chips against that opponent. On the official engine it beats GTO Wizard AI's open-source
entry to the 2024 event by **577 big blinds per 100 hands**, winning all 20 fresh matches.
That rate, bb/100, is chips won per hand in units of the 2-chip big blind, times 100. Each match is
1000 hands. The win comes from exploiting that opponent, not from playing near-optimally; see
[Limitations](#limitations).

**Results**

| Opponent | Our bot | Result |
|---|---|---|
| [GTO Wizard AI's open-source 2024 bot](https://github.com/gtowizard-ai/mitpoker-2024) (the event sponsor's entry, a depth-limited subgame solver), official engine | **+577 bb/100** | 95% CI [+468, +686]; all-in adjusted +597 [+532, +662]; 20 fresh 1000-hand matches, **20 of 20 won**; 0 timeouts. The previous version (v1) scored +669 [+597, +741] in the same run; replayed on the same spots, the two make the same choices 95–96% of the time and the difference in their decisions is worth −0.1 [−2.0, +1.7] bb/100, so the gap is deal luck ([details](docs/adversarial-evaluation.md#76-results-of-the-v3-runs-2026-12-11)) |
| 6 held-out rule-based bots (not used for tuning) | +3823 bb/100 | 95% CI [+3748, +3897]; 8 duplicate 1000-hand matches per bot; 0 illegal actions. Measured on v1; on fresh seeds v3 scores +62 [+44, +80] above v1 over all 12 local bots |
| 8 adaptive test bots that learn during the match (never used for tuning) | 7 of 8 beaten | Break-even against the sniper (−2 [−82, +78]); +223 to +3368 against the rest; [details below](#against-opponents-that-adapt) |

The first full version lost to GTO Wizard (−250 bb/100 [−396, −103]). A full-information diagnosis
of those games ([docs/gtowizard-diagnostics.md](docs/gtowizard-diagnostics.md)) traced the loss to one
sizing rule and two defects in the fold model. Fixing them is what the [section below](#what-didnt-work)
is about.

![Ablation ladder](results/ablation.png)

## The game

Each hand is heads-up no-limit hold'em with 400-chip stacks and 1/2 blinds. A match is 1000 hands,
and each bot gets 30 seconds of thinking time for the whole match. After the flop, both players bid
for a third hole card. The higher bid wins the card and pays the *loser's* bid into the pot. On a
tie, both players get a card and both pay. Full rules, with line references to the official engine,
are in [RULES.md](RULES.md).

## The approach

The strategy is specified in [docs/auction-pokerbot-strategy-tdd.md](docs/auction-pokerbot-strategy-tdd.md).
Appendix A of that document lists every place the code departs from it, with the reason.

- **Value of the card.** Monte Carlo equity gives three numbers: our equity if we win the card
  ($e_W$), if we lose it ($e_L$), and if we tie ($e_T$). All three are scored on the same samples
  (common random numbers). Setting "win at price $b$" equal to "lose, and the opponent pays $b$"
  gives the break-even bid
  $b^\* = P\,\Delta/(1-\Delta)$, where $\Delta = e_W - e_L$ and $P$ is the pot.
- **Bidding your value is not optimal here, unlike in a textbook second-price auction.** A losing bid
  sets the winner's price, and that payment goes into a pot we still have equity in. So against a
  learned distribution of the opponent's bids, the best response bids *just under* an overbidder
  to raise the price it pays. This was the largest single gain in the ablation (below).
- **Bet sizing.** Each candidate size (0.33, 0.66, 1× pot, all-in) is scored as
  $f P + (1-f)\,[e_c (P + 2B) - B]$. $f$ is the opponent's learned fold rate for that size, and
  $e_c$ is our equity against the hands that continue.
- **Opponent model.**
  - Ranges over all 1326 starting hands are updated by Bayes' rule from the opponent's actions and bids.
  - Action frequencies use Beta–Binomial estimates that decay over time.
  - Fold rates are learned per size bucket and per tercile of the opponent's revealed bid. The tercile split is used only when a G-test says the bid actually predicts folds.
  - The opponent's bid distribution uses a Kaplan–Meier estimator.
- **Exploits** are blended in with a weight λ that grows with evidence and with chips already won
  (after Ganzfried & Sandholm's safe exploitation). A two-window z-test detects strategy changes.
- **Clock.** Rollout budgets scale with the time left per hand, with a feedback controller on
  measured time. Preflop decisions are table lookups.
- **Adjustments from testing against adaptive opponents (final v3).** A calibrated anti-push trigger
  (cap the bid only when prices above break-even exceed the bid model's forecast by a significant
  margin), and a raise model that allows raises unrelated to hand strength (Huber's ε-contamination,
  ε learned from showdowns). Measured against the previous version on fresh seeds: +62 [+44, +80]
  bb/100 over the 12 local bots and +162 [+106, +218] over 8 adaptive ones, with no significant loss
  to any single opponent. A third change (raise rates by auction outcome) measured as no gain and was
  removed. See [docs/adversarial-evaluation.md](docs/adversarial-evaluation.md) §5–§7.

## Results

### Ablation: what each component adds (local engine)

Each row adds one component. Parameters were tuned on 6 TRAIN opponents and are reported separately
on 6 HELDOUT opponents. "Step gain" is a row minus the row above it, paired by seed: both rows play
identical decks, so card luck cancels in the difference. Full table: [results/ablation.md](results/ablation.md).

| Row | Component | Step gain, train (bb/100) | Step gain, held-out (bb/100) |
|---|---|---|---|
| A1 | Auction bonus in preflop hand values | +19 [−3, +40] | +2 [−15, +19] |
| A2 | Bayesian range update and fold rates conditioned on the opponent's bid | −34 [−69, +1] | −12 [−34, +10] |
| A3 | Betting adjusted for who won the card | −36 [−69, −3] | −26 [−39, −13] |
| **A4** | **Best-response bid against the learned bid distribution** | **+130 [+78, +181]** | **+627 [+599, +655]** |
| A5 | Anti-push cap + bid noise | −24 [−73, +26] | −43 [−61, −24] |
| A6 | Opponent-type exploits, blended by λ | +2 [−16, +21] | −8 [−16, 0] |
| A7 | Change detection | 0 (never fires vs. stationary bots) | 0 |
| A8 | Time manager (lead lock off) | +3 [−20, +26] | +5 [−16, +27] |

Against these local bots only the best-response bid (A4) clearly pays. A2, A3 and A5 cost a little.
The local bots call down or bid badly, so they don't exercise the components aimed at a strong
opponent. The ablation was run on v1, before the v3 changes (they are options of the same pipeline,
measured separately [below](#against-opponents-that-adapt)). Against GTO Wizard, v1 won +658 bb/100.

The lead lock (A8 with lock on) stops playing once the lead can't be lost to the blinds. It turns
+3823 bb/100 into +27 but wins every duplicate match (96 of 96). The 2024 scoring rule isn't
published, so the submitted bot has it off.

### Other measurements

| Question | Answer | Source |
|---|---|---|
| Does our bid leak our hand? | No. A logistic regression predicts our flop hand category from our bid at 49.7% accuracy vs. a 49.3% base rate (no noise); with noise, 49.6% vs. 49.1% | [leak_test.md](results/leak_test.md) |
| Does change detection help vs. a bot that switches from calling station to nit at hand 500? | It fires on time (median trigger at hand 532) but **costs** 106 bb/100 [−170, −42] after the switch (paired over 10 seeds). Halving λ also stops us exploiting the new nit, and the decayed statistics were already adapting | [lambda.png](results/lambda.png) |
| Win rates between all bots | final vs. A0 head-to-head: +215 [+122, +307]. final beats bots that bid badly far harder than A0 does (maniac +6007 vs. +2664; fixed20 +6638 vs. +1999) | [win_matrix.md](results/win_matrix.md) |
| How much do duplicate deals help? | The per-deck CI is a median 1.32× narrower than a naive CI. The bots adapt within a match, so hands aren't independent: CIs are computed over matches, which are a median 1.12× wider than per-deck | [ablation.csv](results/ablation.csv) |
| Does luck dominate an official 20-match result? | Partly. Scoring each called flop/turn all-in at its exact expectation halves the CI. Before the fixes it moved the result from −250 to −106 | [gtowizard-diagnostics.md](docs/gtowizard-diagnostics.md) §1 |
| Clock | Uses 4.5–16.5 s of the 30 s bank per 1000-hand match on an idle machine; no timeouts in any official match (300 across four runs) | `tests/test_bot.py`, `results/official_*.md` |
| Equity speed and accuracy | 6.0–7.4 million rollouts/s on one core (numba); estimates within 0.7 SE of exact enumeration on three reference spots (e.g. AA vs. KK 0.8127 vs. exact 0.81255) | [bench_equity.csv](results/bench_equity.csv) |

![Bids vs. the value of the card](results/auction_bids.png)

### Against opponents that adapt

Every opponent above plays a fixed strategy. Eight test bots were written to learn *during* the match
and attack specific parts of the bot ([design](docs/adaptive-opponents-tdd.md), [full
evaluation](docs/adversarial-evaluation.md)). They were never used for tuning:
- the **sniper** tries to predict our bid from public features of the hand, and bids a sensible price
  for the card (μ = 1.8 times its break-even bid, GTO Wizard's multiplier);
- the **pusher** bids just under our predicted bid, so we pay more for the card;
- **counter_cbet** learns how often we fold to raises after we bet, and bluff-raises when that pays;
- the **switchers** change style at random times;
- the **mirror** copies our betting frequencies;
- **exp3_meta** is a bandit that picks among five of these styles.

Before trusting a result against one of them, each bot had to show its attack works against a simple
target. For example, against a bot that always bids half the pot, the sniper's bid prediction earns
+129 ± 36 bb/100 over the same bot without it.

| Opponent | final v3, bb/100 (10 duplicate matches, 95% CI) |
|---|---|
| sniper | −2 [−82, +78] |
| pusher | +223 [+123, +323] |
| counter_cbet | +419 [+335, +502] |
| mirror | +1916 [+1792, +2040] |
| exp3_meta | +763 [+602, +923] |
| switchers (bet / bid / all) | +2775 / +2065 / +3368 |

What this found, and what was changed:
- **Two components had to be fixed, and each was fixed under rules written down before any result
  was known.** The test predictions were hashed before each run. Each component was tested on its own
  against the previous version, then the result was confirmed on seeds it wasn't selected on.
  - **The anti-push cap.** Its trigger stopped updating in stretches where we never won the card, so
    it kept capping long after the reason was gone. It is now a calibration test (after Dawid 1982).
  - **The raise model.** It treated a random-hand raise as nearly impossible, so the more an opponent
    bluff-raised, the more we folded. It now allows a share ε of raises unrelated to hand strength
    (Huber's ε-contamination, ε learned from showdowns).
  - Together: **+162 [+106, +218] bb/100 against the adaptive set and +62 [+44, +80] against the
    fixed bots**, on fresh seeds, with no significant loss to any single opponent.
- **The sniper is the bot's weak spot.** The bot is about break-even against it (−2 here, −47
  [−127, +33] on fresh seeds). The sniper can't predict our bids (out-of-sample R² −0.09); it simply
  bids close to the card's value, which removes the edge we get from opponents who underbid: we win
  57% of the cards instead of 95%, at 2.2× the pot instead of 1.15×. It isn't a strong bot in general
  (it ties or trails `made_hand` against fixed opponents). The fixes tried each lose about as much
  elsewhere, so it is left as a known limit. The bandit drifts toward the sniper style when it keeps
  its weights over a 25-match series.
- **Iterated best response** ([results/ibr.md](results/ibr.md)): over a grid of card-valuation (μ) and
  exploit-weight settings, no challenger beats the submitted setting (μ = 4.2) by more than noise
  (+17 bb/100). Settings that overbid for the card (μ 7.5–14) are beaten by +88 to +351, so the
  chosen setting is on the safe side. The best response keeps cycling, as expected in a game like this.
- **exp3_meta is weaker than designed.** Its block reward is clipped at ±20 chips per hand, and
  against us half of its blocks hit that bound, so they tell it little about which style is working.
  +763 likely overstates how we'd do against a well-calibrated learner.

## What didn't work

**1. The first full ablation ran the design exactly as specified. Four components lost money.**
Each loss was traced to a concrete defect and fixed. The as-specified results are kept in
[results/v1_as_specified/](results/v1_as_specified/).

| Component | As specified | Cause | Fix |
|---|---|---|---|
| Best-response bid (A4) | −140 bb/100 (train) | It valued the card without the implied-odds multiplier μ that the break-even bid uses | One μ-consistent valuation for every auction rule |
| Bid noise (A5) | −563 (held-out) | ±20% noise pushed a bid one chip under a fixed bidder's bid to above it, so we bought the card at a price above its value | Draw the noise only among bids whose expected value is close to the best one's |
| Exploits (A6) | −1261 (train) | The "calling station" rule replaced EV-maximizing all-in value bets with a pot-size bet | Exploits only modify the base policy where it would act differently |
| Bid-based range update (A2) | −72 (held-out) | It read hand information into a constant bid | Switch the update off when the bid explains < 10% of the variance in showdown data |

The fifth defect surfaced afterwards. Fitting the bid distribution on bid/pot made a 100-chip fixed
bidder look like it sometimes bid 300.

**2. The first official benchmark lost to GTO Wizard (−250 bb/100), and the local opponents could not
have shown why.** In those games:
- **What we did:** the bot won 99% of auctions, then bet every flop, mostly all-in at a median 14× the pot.
- **How GTO Wizard answered:** it folds hands without a pair and calls with made hands, so every called shove with a weak hand was a large loss.

The logs contain both players' cards. I replayed all 20,000 hands through the bot and it reproduced
every hand exactly. Its equity estimates were accurate, so the decision logic had to be wrong. Three
defects, in order of cost ([docs/gtowizard-diagnostics.md](docs/gtowizard-diagnostics.md)):

| Defect | Cost before the fix | Fix |
|---|---|---|
| TDD §12.3's "won the card: move up one size" moved the bot's EV-best pot bets to the next menu entry, which is all-in (about 15× pot) | −698 bb/100 on the 28% of hands it touched, vs. −104 checked down | The step stays within the pot-fraction menu |
| Observed folds were bucketed by bet / (pot including the bet), queries by bet / pot. A 15× shove was stored as 0.94× and a pot bet as 0.5×, so pot bets were priced with shove fold rates | Wrong fold rate for every sized bet | One definition (bet / pot before the bet), plus an overbet bucket above 2× pot |
| Fold rates ignored the opponent's revealed bid. GTO Wizard bids less with made hands, so its call rate runs from 52% in its lowest-bid quartile down to 4% in its highest | −184 bb/100 in the lowest quartile | Fold rates per bid tercile, shrunk to the pooled rate, used only when a G-test says they differ |

| vs. GTO Wizard, 20 fresh report matches each (v1) | Before | After |
|---|---|---|
| final, bb/100 | −250 [−396, −103] | **+658 [+557, +759]** |
| final, all-in adjusted | −106 [−177, −35] | +675 [+605, +745] |
| Matches won | 4/20 | 20/20 |
| Median flop bet after winning the card | 14× pot | 1.0× pot |
| "We won the card, showdown" | −509 bb/100 | +208 |
| "We won the card, they folded" | +272 | +440 |
| "We won the card, we folded" | −28 | −113 |
| A0 (shares the fold-model fixes) | −132 [−222, −43] | +107 [−1, +216] |

The diagnosis predicted the bump fix alone was worth about +593 bb/100 ([CI +556, +630]) on a
check-down counterfactual, which would put the all-in-adjusted result near +487. A first run with
that fix (while the overbet bucket was still unlearned) measured +485 [+418, +553] at the same μ
([results/v5_bump_fix_overbet_unlearned/](results/v5_bump_fix_overbet_unlearned/)). Every run is
archived:
- [results/v4_before_gtowizard_fixes/](results/v4_before_gtowizard_fixes/): before the fixes, including its 80 official game logs;
- [results/v5_bump_fix_overbet_unlearned/](results/v5_bump_fix_overbet_unlearned/): the intermediate run (summaries only);
- [results/archive/final_v1/](results/archive/final_v1/): v1's adversarial results and its 40 report game logs;
- `results/`: current (v3), including its 100 official game logs.

A new held-out baseline, `made_hand`, now covers this class of opponent locally. It calls by
relative made-hand strength and bids lower with a strong hand. A8-nolock beats it by +313.

**3. The local opponents can't tune the implied-odds multiplier μ.** Every local baseline is passive
after the flop, so against them the third card is worth almost any price. The tuning objective rises
to the edge of every grid tried, up to μ = 14 ([tuning.csv](results/tuning.csv)). μ is therefore
chosen on separate tuning matches against GTO Wizard, using the all-in-adjusted mean, and the headline
comes from 20 fresh matches. After the fixes μ matters against GTO Wizard
([official_tune.md](results/official_tune.md)): 1.8 gives +222, while 4.2 to 14 give +515 to +601,
all adjusted. μ = 4.2 was selected.

## Limitations

- **One strong opponent.** GTO Wizard's bot is the only strong opponent tested. The 2024 tournament
  field isn't public, so there is no placement to report. Its authors
  built it in about five days, and they say its leaf-value heuristic "could never achieve superhuman
  performance" ([their README](https://github.com/gtowizard-ai/mitpoker-2024)).
- **The edge is exploitation.** GTO Wizard's bot resets its ranges every hand and doesn't learn
  across hands, so a bot that learns its tendencies over 1000 hands is well placed. The adaptive test
  bots show the edge shrinks against opponents that adapt: to about zero against a bidder that values
  the card soundly.
- **The adaptive opponents are our own.** They were written for this project, aimed at weaknesses we
  already suspected, and two have known flaws: exp3_meta's clipped reward, and a sniper whose bids run
  about twice what its rule implies (unexplained; [doc §8.4](docs/adversarial-evaluation.md#84-why-the-sniper-is-hard-to-beat-read-from-stored-data-no-new-runs)).
  They test robustness; they are not independent opponents.
- **Official results carry deal luck.** The official engine deals unseeded, so its matches aren't
  duplicate. v3 and v1 scored +577 and +669 in the same run while playing nearly identical decisions,
  which shows how far deals alone move a 20-match mean.
- **Reruns aren't bit-identical.** The time manager reads the clock, so rollout counts, and therefore
  results on the same seeds, vary by tens of bb/100. The confidence intervals cover this.
- **These win rates aren't comparable to human poker win rates.** These are bot-vs-bot results in a
  different game, with 200-big-blind stacks reset every hand.
- **The local opponents are rule-based and weak.** The local +3823 mainly shows the bot plays legally
  and profitably against simple strategies; those opponents can't tune μ (see above).

## Next steps

1. **"We won the card, we folded" (−110 bb/100 for v3, −117 for v1, in the same official run).** With
   smaller bets, GTO Wizard raises some of them and we fold. v3's raise model fixed a fold drift against
   an adaptive bot that raises with random hands, but GTO Wizard's raises are value-ordered, so against
   it v3 folds almost exactly as v1 did. What remains is our equity estimate running 0.06 low when
   facing a bet after winning the card.
2. **High-card bets are only break-even against GTO Wizard** (−4 bb/100, against −89 checked down).
   That is already a large gain, but checking more of the weakest hands may add a little.
3. **Read the opponent's bid as information about its hand.** Against the sniper, the cards we win
   cheaply are its weak-interest hands and lose chips. The current check for whether bids carry
   information learns only from showdowns, a biased sample, and reads nothing even against the
   sniper; it needs a different signal before a per-opponent card valuation can be built.
4. **A fresh exp3_meta with an unclipped reward** (M = 60 chips per hand), added to the adaptive set
   and reported separately, as the design doc's protocol prescribes for a found weakness.
5. **Revisit A3 and change detection.** A3 (betting by who won the card) costs chips against the local
   bots (−36/−26) and the adaptive ones (−45); change detection costs −106 after a switch. A3's c-bet
   rule needs an opponent that punishes it before it can be judged.

## Engineering

- **Two engines, one bot.** A fast in-process port of the rules for 100k-hand experiments, and the
  official socket engine for final numbers. A conformance test replays random hands through both.
- **Leak-proof by construction.** Strategy code can only see a `RoundView` (own cards only), and an
  import-graph test enforces it.
- **Duplicate deals.** Every deck is played from both seats, which cancels most of the card luck in
  comparisons.
- **Tests:** 210 fast tests, plus 15 slow ones: 100 matches × 1000 hands against a random
  bot with the clock enforced (no crashes, no illegal actions, no timeouts), a fixed-seed regression
  match against A0, and the adaptive opponents' sanity tests
  ([docs/adaptive-opponents-tdd.md](docs/adaptive-opponents-tdd.md) §10). One of those, the EXP3
  criterion as first written, is kept as a documented expected failure
  ([why](docs/adversarial-evaluation.md#82-the-four-failing-slow-tests-diagnosis-and-revised-controls)).

## Layout

```
src/apbot/
├── core/        cards, config, actions + RoundView, Bot protocol, seeding, combos (1326 hands)
├── eval/        hand_eval (numba), equity (Monte Carlo, CRN), preflop_tables (169 classes)
├── strategy/    value_of_info + bidding (auction), preflop, betting, clock, match (lead lock),
│                params (ablation flags + parameters), bot (the pipeline)
├── opponents/   range (Bayes over 1326 combos), model (Beta stats, Kaplan-Meier bids, λ),
│                tracker (opponent actions from views), baselines,
│                adaptive/ (opponents that learn during a match: sniper, pusher, counter_cbet,
│                switcher, mirror, exp3_meta; docs/adaptive-opponents-tdd.md)
├── engine/      holdem_auction (rules port), match (local runner), mit_adapter (official engine)
├── logs/        hand_log (JSONL per hand)
├── tournament.py, stats.py, registry.py
bots/            mit_player.py: entry point the official engine runs
experiments/     tune, ablation, run_tournament, plot_auction, leak_test, lambda_over_time,
                 record_regression, bench_equity, official_benchmark, decompose_official,
                 official_logs (log parser, exact equity, all-in adjustment), diagnose_official,
                 replay_official (replays logged matches through the bot), adversarial (stress
                 test vs. the adaptive opponents), adversarial_deep, candidates (each change vs.
                 the previous final, with the rollback rule), freeze_final (versioned freeze
                 records), paired_replay_official (two bots on the same official spots), ibr
                 (iterated best response), ...
scripts/         fetch_references.sh, build_mit_bot.sh, build_gtowizard.sh
docs/            system-design.md, auction-pokerbot-strategy-tdd.md, gtowizard-diagnostics.md,
                 adaptive-opponents-tdd.md, adversarial-evaluation.md
tests/           pytest suite (210 fast, 15 slow)
results/         every table and figure in this README; official_gamelogs.tar.gz holds the 100 official
                 game logs behind the GTO Wizard numbers (60 report matches: final, final-v1 and A0,
                 20 each; 40 mu-tuning matches); v1_ ... v5_ are earlier runs; frozen/ holds the
                 freeze records of final v1-v3; archive/final_v1/ holds v1's adversarial and
                 official results
```

## How to run

**Requirements:** macOS or Linux, and [uv](https://docs.astral.sh/uv/getting-started/installation/),
which installs Python 3.13 and every dependency itself. Building the GTO Wizard bot (step 4) is
scripted for macOS only and needs the Xcode Command Line Tools (`xcode-select --install`).

**1. Install and test (about 2 minutes).**

```bash
uv sync --extra reference              # eval7 is needed for the official engine and conformance tests
./scripts/fetch_references.sh          # official engine and GTO Wizard bot, pinned commits -> external/
APBOT_STRICT=1 uv run pytest -m "not slow"         # 210 tests, about 45 s
uv run pytest -m slow                  # optional: clocked matches, a regression match and the adaptive
                                       # opponents' sanity tests, about 8 min
```

**2. Watch the bot play (about 10 seconds).** One duplicate match, 1000 hands from each seat,
against any registered bot (`final`, `A0` to `A8`, `made_hand`, `nit`, `maniac`, `check_call`, ...).
It prints bb/100 with a 95% CI and writes nothing.

```bash
PYTHONPATH=src uv run python -m apbot.tournament final made_hand
```

`PYTHONPATH=src` is only needed where macOS marks the editable install's `.pth` file hidden, which
Python 3.13 then skips. The experiment scripts set the path themselves.

**3. Check the headline from the logs, without playing (about 1 minute).** The official game logs
record both players' cards, so the results can be recomputed from them:

```bash
mkdir -p results/raw/official && tar -xzf results/official_gamelogs.tar.gz -C results/raw/official
uv run python experiments/diagnose_official.py report     # actual and all-in-adjusted bb/100, per bot
uv run python experiments/replay_official.py report       # replays every hand through the bot
```

**4. Rerun everything.** Each command rewrites its files in `results/`.

```bash
uv run python experiments/run_all.py   # local tuning, ablation, tournament, figures (about 1.5 h on 10 cores)

./scripts/build_gtowizard.sh           # macOS: cmake/ninja via uv, Boost built from source (no Homebrew)
uv run python experiments/official_benchmark.py tune      # choose mu on 40 tuning matches (about 10 min)
uv run python experiments/official_benchmark.py report --bots final final-v1 A0   # 60 fresh matches (about 14 min)
uv run python experiments/decompose_official.py report
uv run python experiments/diagnose_official.py report     # full-information tables (gtowizard-diagnostics.md)
uv run python experiments/replay_official.py report       # the bot's own estimates at every decision
uv run python experiments/paired_replay_official.py       # final vs. final-v1 on the same spots (about 2 min)

uv run python experiments/adversarial.py              # final vs. the adaptive opponents (about 30 min)
uv run python experiments/candidates.py               # each design option vs. final v1 (about 70 min)
uv run python experiments/ibr.py                      # iterated best response (about 70 min)
```

The official engine deals from an unseeded shuffle, so a rerun of step 4 gives new deals and a
result within the CI, not the identical number.

## License

MIT (see [LICENSE](LICENSE)). The official engine and GTO Wizard's bot are not included; step 1
clones them into `external/`, which is gitignored.

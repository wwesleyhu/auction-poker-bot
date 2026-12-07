# Diagnostics: where the chips go against GTO Wizard

**Scope.** This report covers the 80 official-engine matches against GTO Wizard's 2024 bot (80,000 hands), played before the fixes below:
- 20 report matches for `final`;
- 20 report matches for `A0`;
- 40 μ-tuning matches for `final-mu{1.8, 4.2, 7.5, 14}`.

The final bot's code was not changed. Every number below comes from the game logs plus a replay of
those logs through the real bot.

## Summary

1. **Most of the gap to A0 is all-in luck. Both bots lose about the same once luck is removed.**
   Replacing each called all-in by its exact expected value gives:
   - final: −106 bb/100 [−177, −35] (the headline is −250);
   - A0: −129 [−221, −37].
2. **One rule causes the loss.** The bot replays faithfully and its estimates are well calibrated.
   - **What the EV rule chooses:** when we win the card on a flop where the best hand we have made is high card, the EV-optimal size is usually a pot-size bet. The bot's own estimate for it is +19.9 chips, against −15.0 for all-in.
   - **What the bump does:** the A3 rule "won the card: move up one size" (TDD §12.3) moves the bet to the next size on the menu. After 1× pot, the next size is all-in, which is about 15× pot.
   - **How often and at what cost:** this happens on 28% of all hands. It costs **−698 bb/100**, against −104 if the same hands had been checked down.
3. **Without the bump, the bot's bets work against GTO Wizard.** The bets the EV rule chose by itself earned +575 bb/100, against +4 for checking the same hands down.
4. **GTO Wizard's bid reveals the strength of its hand.**
   - **The signal:** its bid/pot falls as its made hand gets stronger (Spearman −0.64).
   - **Its effect on calls:** it calls our flop bet 52% of the time in its lowest-bid quartile and 4% in its highest.
   - **What our bot does with it:** our fold model ignores the bid and uses 0.74 everywhere.
5. **The local opponents could not have caught this.** Every local baseline calls down. Against them, showdowns after winning the card are the main source of profit (+183 to +7857 bb/100 for each opponent). Against GTO Wizard they are the main loss (−509).

The most valuable fix is to never let the bump move a bet up to all-in. On the counterfactual below,
it is worth **+593 bb/100 [+556, +630]** (paired by match). That would turn −106 into roughly +487. The
check-down valuation is an approximation, so this has to be confirmed on fresh official matches (see
[Suggestions](#suggestions)).

## Method

| Step | What | Check |
|---|---|---|
| Parse | Every log line format was listed from all 80 logs before writing the parser. The engine logs both players' hole cards and the auction card | Per-match chip totals equal `results/official_*.csv` for all 80 matches |
| Exact equity | Every remaining runout is enumerated (946 on the flop, 44 on the turn) with full information | Our evaluator agrees with eval7 on all 15,012 showdowns. The 397 apparent mismatches are split pots, where the card buyer loses half of the auction payment it put in |
| All-in adjustment | A called flop or turn all-in is scored as (P(win) − P(lose)) × 400 instead of the realized ±400 | Preflop all-ins (114 called in the final report set) are left unadjusted |
| Check-down counterfactual | We win their contribution with P(win) and lose ours with P(lose), with no further betting | Valid as a comparison because GTO Wizard's betting does not adapt across hands. Its ranges reset every hand ([main_bot.cpp](../external/mitpoker-2024/csrc/src/main_bot.cpp) `handle_new_hand`), so changing our play in some hands doesn't change its response in others |
| Auction counterfactual | The same card would have gone to GTO Wizard. The engine deals the auction card as `deck.peek(48)[-1]` whoever wins (engine.py:171–180) | — |
| Replay | Each logged deal is rebuilt in the local rules port. At each of our decisions the `final` bot is asked first, its estimates are recorded, and then the **logged** action is applied, so its opponent model follows the real match | 20,000 / 20,000 hand results reproduced exactly. The replayed decision matches the logged one on every won-card flop (bet 100% vs 100%) |

CIs are Student-t intervals over matches. "bb/100" is chips in that cell / all hands of that bot / 2 × 100,
so the cells of a table add up to the bot's win rate.

## 1. Is it luck?

| Match set | Actual | All-in adjusted | Called all-ins (flop/turn) | Luck, z |
|---|---|---|---|---|
| final (report, 20) | −250 [−396, −103] | **−106 [−177, −35]** | 17.7% of hands | −144 bb/100, z −3.0 |
| A0 (report, 20) | −132 [−222, −43] | **−129 [−221, −37]** | 0.3% | −3, z −0.7 |
| final-mu* (tune, 40) | −169 [−260, −77] | −112 [−167, −57] | 14.4% | z −1.4, −2.2, −0.5, +0.1 |

Two conclusions:
- **final vs A0 after removing luck:** about +23 bb/100 in final's favour, well inside the noise.
- **The adjusted CI is half as wide** (±71 vs ±146), so it should be reported next to the actual result.

Luck went against us in 5 of the 6 match sets (combined z ≈ −3.1). That is unusual, so I looked for a
bias in the equity code:
- the evaluator matches eval7 on every showdown;
- the enumeration excludes every known card, including the auction card;
- the engine deals the board from the top of the deck and the auction card from the bottom.

I found no bias. Every finding below holds on the actual numbers as well as the adjusted ones.

## 2. Where the chips go, from both sides

`final`, report matches. GTO Wizard's result is the negative of ours.

| Auction | How the hand ended | Hands | Actual bb/100 | Adjusted | GTO Wizard's side |
|---|---|---|---|---|---|
| We won the card | Showdown | 18% | −509 | **−367** | Calls our shoves with made hands |
| We won the card | They folded | 61% | +272 | +272 | Folds everything without a pair |
| We won the card | We folded | 1% | −28 | −28 | |
| They won the card | (all) | <1% | +2 | +2 | |
| Tie | (all) | 1% | +14 | +15 | |
| No flop | (all) | 19% | −1 | −1 | Preflop is a wash |
| **Total** | | | **−250** | **−106** | |

Where the 1-in-6 showdowns come from:
- **Our side:** we bet every flop where we won the card (16,044 of 16,044), 76% of the time all-in. The median bet is **14× the pot** (IQR 4.4–15.9×; the median pot is 25 chips).
- **The arithmetic:** a pure bluff at that size needs **93% folds**. GTO Wizard folds 69%, calls 29% and raises 2%.
- **When it calls:** our equity is 0.473. We are ahead on the flop board only 33% of the time.

**By our made hand on the flop (3 hole cards):**

| Our hand | Share of bets | GTO Wizard folds | Our equity when called | Bet result (adj. bb/100) | Check-down, same hands |
|---|---|---|---|---|---|
| High card | 33% | 68% | 0.307 | **−477** | −89 |
| Pair | 48% | 68% | 0.496 | −34 | −36 |
| Two pair | 13% | 72% | 0.668 | +169 | +9 |
| Trips | 3% | 75% | 0.873 | +99 | +7 |
| Straight or better | 4% | 75% | 0.900 | +120 | +8 |

Two patterns stand out:
- **GTO Wizard's fold rate barely depends on our hand.** It decides on its own hand:

  | GTO Wizard's made hand on the flop (2 cards) | Calls our flop bet |
  |---|---|
  | High card | 4% |
  | Pair | 49% |
  | Two pair | 78% |
  | Trips | 70% |
  | Straight or better | 73% |

- **Its source explains this calling pattern.**
  - **How it values hands:** it solves a one-street subgame in which a showdown is scored on the *current* board, so draws count for nothing ([README](../external/mitpoker-2024/README.md), "Terminal values calculator").
  - **How it models our range:** it models our range with its own CFR strategy plus a 5% uniform mix (`WEIGHT_UNIFORM_RANDOM_RANGE_OPPONENT`, main_bot.h:43).
  - **What follows:** made hands call and everything else folds.

  The same patterns appear in the 40 tuning matches (high card −393 vs −75 checked down).

## 3. Root cause: the "move up one size" rule turns pot bets into all-ins

The replay records, for every candidate size:
- the bot's fold-rate estimate $f$;
- its equity estimate against the continuing range;
- its EV for that size.

**The estimates are accurate:**

| | Bot's estimate | Actual |
|---|---|---|
| Equity vs. the whole range | 0.676 | 0.668 |
| Equity when called (all-in size) | 0.478 | 0.473 |
| same, high card | 0.305 | 0.307 |
| same, pair | 0.480 | 0.496 |
| same, two pair | 0.683 | 0.668 |
| Fold rate to all-in | 0.741 | 0.740 (to our bets above 2× pot, all streets) |

None of the estimates fell back to raw equity, and the rollout budget was 8,000 on every decision.
(An earlier version of this table compared 0.741 with 0.689, the fold rate to our flop bets of
*every* size, and called the estimate 5 points high. Against overbets alone the estimate is
accurate; see suggestion 4.)

**The decision is not.** `_base_unopened` in [betting.py](../src/apbot/strategy/betting.py) first picks
the size with the highest EV. Then, if we won the card, it moves one step up the menu
`(0.33, 0.66, 1.0) × pot + all-in`.

| Our hand | EV-best size before the bump | Bot's EV (chips): pot bet / all-in / check |
|---|---|---|
| High card | **1× pot 74%**, 0.33× 11%, all-in 9% | **+19.9 / −15.0** / +14.5 |
| Pair | all-in 44%, 1× pot 22% | +23.7 / +20.9 / +19.3 |
| Two pair | all-in 81% | +29.5 / +63.1 / +24.1 |

In 5,597 hands (28% of all hands; 3,837 high card and 1,714 pair) the EV-best size was 1× pot. The bump
turned each of them into an all-in that the bot's own model scored as a loss.

| | Hands | Adjusted bb/100 | Check-down, same hands |
|---|---|---|---|
| Bets the bump moved to all-in | 5,597 | **−698** | −104 |
| Every other bet | 10,447 | +575 | +4 |

So the policy is two policies:
- **The EV-sized bets** beat checking down by +571 bb/100.
- **The bumped bets** lose −594 bb/100 relative to checking down.

TDD §12.3 meant "move up one size" as a small step in a 0.33/0.66/1× menu. Because the next size after
1× pot is the whole stack, the step becomes a jump of about 15×.

**A second defect makes the pot-bet EV unreliable.** `size_bucket` in
[model.py](../src/apbot/opponents/model.py) puts every bet above 0.85× pot into one bucket,
`fold_large`. So the fold rate for a 1× pot bet is learned entirely from 14× shoves: 0.741 for both
sizes in the replay. GTO Wizard solves each size separately, and in these matches it folded 56.5% to
our bets of 0.85–2× pot (2,178 bets) against 74.0% to bets above 2× pot (13,202 bets). The +19.9 estimate for the pot bet is therefore optimistic. The fix still removes a
bet the bot itself scores at −15.

## 4. The auction

| | final | A0 |
|---|---|---|
| Our bid / pot (median) | 2.83 | 0.50 |
| GTO Wizard's bid / pot (median) | 1.17 | 1.17 |
| Flops on which we won the card | 99% (1% tied) | 1% |
| Price paid per flop | 14.6 chips (1.17 × pot) | 0 |
| Equity with the card / if they had it / neither | 0.668 / 0.313 / 0.475 | |

Buying the card is roughly break-even even before any edge from holding it. Under the check-down
valuation, winning at GTO Wizard's price is worth −12 bb/100 compared with letting it have the card for
free. Check-down undervalues the player holding the card, so the auction is not the leak.

GTO Wizard bids `ceil(1.8 × pot × (1/(1−Δ) − 1)) + 1`, where Δ is the larger of two numbers: the hand's
equity gain from a third card, and the board's average gain ([auction.cpp](../external/mitpoker-2024/csrc/src/auction.cpp)).
Made hands gain little from a third card, so **a low bid means a strong hand**:

| Their bid/pot quartile | Pair or better | Call our flop bet | Our equity when called | Bot's estimate | Our bets, adj. bb/100 |
|---|---|---|---|---|---|
| ≤ 1.06 | 84% | **52%** | 0.446 | 0.439 | **−184** |
| 1.06–1.17 | 55% | 34% | 0.492 | 0.470 | −14 |
| 1.17–1.25 | 43% | 22% | 0.487 | 0.505 | +35 |
| > 1.25 | 14% | **4%** | 0.584 | 0.510 | +40 |

**The bid also predicts whether GTO Wizard folds, and our bot doesn't use that.**
- **The range update gets the direction right.** The bid-conditioned range update (A2) moves our equity estimate the right way (0.44 → 0.51), so it is probably active: their bid explains R² = 0.31 of their strength, above our 0.10 gate.
- **The fold model ignores the bid.** Its fold rate is 0.74 in every quartile, while the real call rate falls from 52% to 4%.
- **What it costs.** All of our loss on bets comes from the lowest-bid quartile.

## 5. Comparison: A0

A0 bids about half the pot, so GTO Wizard wins the card on 99% of flops. A0 loses in a different place:

| Flop sequence after GTO Wizard wins the card | Hands | A0's equity | Adj. bb/100 |
|---|---|---|---|
| They check, A0 bets, they call | 4,180 | 0.305 | −56 |
| A0 bets, they call | 3,247 | 0.376 | +90 |
| A0 bets, they raise, A0 folds | 2,182 | 0.208 | −98 |
| They check, A0 bets, they fold | 1,860 | 0.584 | +60 |
| They check, A0 bets, they raise, A0 folds | 827 | 0.153 | −44 |
| A0 bets, they raise, A0 calls | 381 | 0.371 | −37 |

- **A0 bets into the player holding three cards on 86% of those flops.** GTO Wizard bets first only 5% of the time.
- **A0's folds to raises are correct.** Its equity is 0.15–0.21 when it folds. The loss is the bet that comes before the fold.
- **Neither bot leaks preflop:** "no flop" hands net about 0 for both.

## 6. Comparison: our returns against the local opponents

These are the ablation hands for A8-nolock, the `final` configuration, with 8 duplicate matches per opponent:

| Opponent | bb/100 | Won the card | Share of won-card hands that reach showdown | Won card, showdown | Won card, no showdown |
|---|---|---|---|---|---|
| check_call | +7859 | 100% | 100% | +7857 | 0 |
| fixed5 | +7669 | 100% | 100% | +7643 | 0 |
| bid0.5pot | +7605 | 100% | 100% | +7581 | 0 |
| fixed20 | +6965 | 97% | 100% | +6705 | 0 |
| maniac | +6233 | 92% | 84% | +6483 | −460 |
| zero_bid | +1523 | 98% | 39% | +1473 | −4 |
| random | +1262 | 38% | 46% | +318 | +305 |
| nit | +229 | 97% | 41% | +183 | −15 |
| **GTO Wizard (official)** | **−250** | 99% | 23% | **−509** | +244 |

- **Locally, a shove after winning the card is called by hands that are behind, and that is where almost all the profit comes from.** `nit` and `zero_bid` do call by made-hand category, but a board pair counts as their pair and they call any size with it. No local opponent folds a weak pair to an overbet the way GTO Wizard does, or bids according to its strength, so the bump to all-in was never punished. (An earlier version of this section said no local opponent calls only with made hands, which was wrong.)
- **This explains what A3 measured:** +32 [+12, +52] on train and −18 [−40, +4] on held-out.
- **Against GTO Wizard the same cell flips sign.** Local results can't predict this matchup until the pool includes an opponent that calls by made-hand strength.

## Suggestions

They are ranked by expected effect. Each one should be tested the same way the headline was produced:
- **Select** on the tuning matches.
- **Report** on 20 fresh report matches, with paired and all-in-adjusted CIs.

| # | Change | Evidence | Expected effect | Risk |
|---|---|---|---|---|
| 1 | **Never let the "won the card" bump reach all-in.** Bump only within the fractional menu (0.33 → 0.66 → 1×). Go all-in only when all-in is already the EV-best size | §3: the bumped bets cost −698 bb/100 vs −104 checked down | **+593 [+556, +630]** bb/100 on the check-down counterfactual, i.e. about −106 → +487 adjusted. With pot bets instead of checks the gain is likely larger, but that is unmeasured | Low. One line in `_base_unopened`. Re-run the local ablation to check that nothing breaks against the baselines |
| 2 | **Split `fold_large`.** Add an overbet/all-in bucket (above about 2× pot), or model fold rate as a smooth function of bet/pot | §3: the pot-bet EV is computed from shove fold rates | Makes #1's pot bets correctly priced; GTO Wizard defends a pot bet more than a shove | Low. More buckets means slower learning; keep the Beta prior |
| 3 | **Condition the fold rate on the opponent's revealed bid.** Use Beta stats by bid/pot tercile, or a logistic fold model with bid/pot as a feature, gated by the same R² test as A2 | §4: the call rate runs from 52% to 4% by bid quartile; the lowest quartile holds −184 of our bet losses | Removes most of the remaining loss on bets: no bluffs into a low bid, wider bluffs into a high bid | Medium. Against a bidder whose bid carries no information the gate must switch this off (the fixed-bidder lesson of A2) |
| 4 | ~~Find out why the fold estimate runs 5 points high~~ **Resolved: not a defect.** The 0.689 it was compared with pooled every bet size; the fold rate to overbets is 0.740, matching the estimate of 0.741 | §3 calibration table | None | — |
| 5 | **Add an opponent that calls by relative made-hand strength to the local pool.** It counts a hand only if the hole cards improve on the board, calls an overbet only with top pair or better, and bids lower with stronger hands | §6: no local baseline punishes the bump | The defect in #1 would have shown up locally, at no official-engine cost | Low |
| 6 | **Make the bot's decision trace available.** An optional log flag for reason, e, f, e_vs_top and EV for each size, plus the replay harness as an experiment | This analysis needed a replay to see these | Future leaks found in minutes | None |
| 7 | **Report all-in-adjusted results** next to the actual ones in `official_benchmark.py` | §1: the CI is half as wide | Better μ selection with the same 10 matches per value | None |

Not recommended, for now:
- **Changing the auction.** Buying the card at GTO Wizard's price is about break-even on a check-down valuation (§4). We can't see its bid before bidding, so there is nothing to condition on.
- **Treating final vs A0 as a regression.** After the luck adjustment the two are within noise (§1).

## Reproducing this

The 80 game logs analysed here are in `results/v4_before_gtowizard_fixes/official_gamelogs.tar.gz`,
next to every other result from before the fixes. The analysis was first run as scratch scripts and
then added to the repository:

```bash
mkdir -p results/v4_before_gtowizard_fixes/raw_official
tar -xzf results/v4_before_gtowizard_fixes/official_gamelogs.tar.gz -C results/v4_before_gtowizard_fixes/raw_official
uv run python experiments/diagnose_official.py report --logs results/v4_before_gtowizard_fixes/raw_official \
    --out results/v4_before_gtowizard_fixes/official_report_diagnostics.md   # §1-§4 tables
```

`experiments/official_logs.py` holds the parser, the exact equity and the all-in adjustment.
`experiments/replay_official.py` is the replay harness. It reads the bot's own sizing trace
(`betting.Decision.detail`), so it must run with the code that played the logs; this report's replay
used the pre-fix code.

## Follow-up: after the fixes (2026-12-08)

The suggestions were implemented. The local pipeline, official μ tuning and the official report were
re-run in the same protocol as before. Results are in `results/`; the run before the fixes is in
`results/v4_before_gtowizard_fixes/`.

| Suggestion | Done | Note |
|---|---|---|
| 1. Bump stays in the fractional menu | `betting.bump_one_size` | — |
| 2. Overbet bucket | `size_bucket`: large ≤ 2P, overbet > 2P | Implementing it exposed an older bug (below) |
| 3. Fold rates by revealed bid | `OpponentModel.fold_to_bet`; bid/pot terciles, shrinkage k = 10 | Gated by a G-test on the fold data, not by the range update's R² (below) |
| 4. Fold estimate "5 points high" | Not a defect | Withdrawn (§3) |
| 5. Local made-hand opponent | `made_hand` baseline, held out | — |
| 6. Decision trace + replay | `Decision.detail`, `experiments/replay_official.py` | — |
| 7. All-in-adjusted reporting | `official_benchmark.py`; μ selected on the adjusted mean | — |

Two problems turned up during implementation. Both were found by replaying the first post-fix run
(`results/v5_bump_fix_overbet_unlearned/`):

**Problem 1: the overbet bucket never learned.**
- **Cause:** observed folds were bucketed by facing / pot_before, and `pot_before` already contains the bet being faced. A 15× shove was therefore stored at 0.94× and a pot bet at 0.5×, while the sizing query uses bet / pot.
- **Effect:** with the new > 2P bucket, no observation could ever land in it, so every all-in was priced at the 0.50 prior.
- **Fix:** `model.facing_bucket` puts observations and queries on the same definition.

**Problem 2: the range update's R² gate kept the bid conditioning off.**
- **Why that gate doesn't fit:** GTO Wizard's bid fits our b*_o(h) bid model worse than a constant (R² ≈ −1.5), even though it predicts its folds well.
- **Effect:** the R² gate held the conditioning off on 76% of decisions.
- **Fix:** the gate is now a G-test on the fold counts per tercile.
- **Tercile scale:** terciles are taken on bid/pot. In the bid-distribution space ("chips" 42% of the time) they tracked pot size instead.
- **After both changes:** the gate is open on about 58% of later-match decisions, and the all-in fold estimate separates by tercile (0.66 / 0.77 / 0.83).

| vs. GTO Wizard (20 fresh report matches each) | Before | First run, problems 1–2 present | After all fixes |
|---|---|---|---|
| final, bb/100 | −250 [−396, −103] | +340 [+253, +427] | **+658 [+557, +759]** |
| final, all-in adjusted | −106 [−177, −35] | +422 [+329, +514] | **+675 [+605, +745]** |
| Matches won | 4/20 | 19/20 | 20/20 |
| Selected μ | 14 | 4.2 | 4.2 |
| A0, bb/100 | −132 | −156 | +107 [−1, +216] |

**How the prediction held up.** In the first post-fix run, μ = 14 scored +485 [+418, +553] all-in
adjusted on its tuning matches. The §3 counterfactual had estimated about +487 for the bump fix at
μ = 14.

**Where the chips come from after the fixes** ([results/official_report_diagnostics.md](../results/official_report_diagnostics.md)):
- **Bet size:** the median flop bet after winning the card is now 1× pot (it was 14×), and 39% of those bets are all-in (it was 76%).
- **High card:** about break-even (−4 bb/100, against −89 checked down).
- **Pairs:** +244 bb/100 (−34 before).
- **The cell that changed most:** "we won the card, showdown" is +208 (it was −509).
- **New cost:** "we won the card, we folded" is −113, because GTO Wizard now raises some of our smaller bets.
- **A0's improvement** comes from problem 1's fix, which A0 shares: it uses the same fold-rate buckets for sizing.

`made_hand` is the local stand-in for this kind of opponent. Every ablation row except the lead-locked A8 beats it by +282 to
+336 bb/100 locally. That is much smaller than against the passive baselines, but it is no longer a
place where the bot loses.

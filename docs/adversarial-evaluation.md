# Adversarial evaluation: predictions, then results

The frozen `final` against the adaptive opponents of [adaptive-opponents-tdd.md](adaptive-opponents-tdd.md).
Predictions were written down **before** the full run, so they can be checked honestly. The result
section was added afterwards, and the prediction section was not edited. Where a prediction misses,
the miss tells us where `final`'s model of these opponents is wrong, and which component to adjust first.

## 1. The bot under test

`final` was frozen by `experiments/freeze_final.py` into `results/frozen_final.json`:

- **Configuration:** A8 (every component, time manager on), lead lock off, μ = 4.2, κ_a = 0.5, all other parameters at their defaults.
- **Identity:** code digest `1723a1e74df8e056` (SHA-256 over the 33 files its decisions depend on), git `3b8bc4f` plus uncommitted changes.
- **Behavior fingerprint:** +2655 chips over a fixed 300-hand match against `made_hand`, played at A7 so the match is deterministic.

`experiments/adversarial.py` builds `final`, its variants and the ablation rows from that record, and it refuses to run if the code or the fingerprint has changed. When `final` is adjusted later, re-freeze it under a new record and run the same commands, so before and after are compared on the same seeds.

## 2. Predictions (written 2026-12-10, before the full run)

**Basis.** The prior for each style comes from the last local ablation, `final` (A8-nolock) per opponent: check_call +7832, fixed5 +7596, fixed20 +6784, maniac +6205, bid_everything +6162, fixed100 +3161, made_hand +313, nit +299. The only other evidence is the 2 × 120-hand smoke run, which is too small to count. Intervals are my 80% intervals: if I'm calibrated, about 4 of every 5 should contain the result.

### 2.1 Win table (`final`'s duplicate bb/100, 10 matches)

| Opponent | Point | 80% interval | Hands 501–1000 vs. 1–1000 | Matches won | Reasoning |
|---|---|---|---|---|---|
| sniper | +300 | [+100, +550] | same (±150) | 8–10 / 10 | Bets exactly like `made_hand` (+313), so only the auction differs. `final`'s bid depends on its own cards, not on public features (pilot R² ≈ −0.07), so the conditional bid model gives the sniper nothing over a marginal one |
| pusher | +250 | [0, +500] | same (±150) | 7–10 / 10 | Same betting. Pushing makes `final` pay closer to its bid, and `final`'s μ = 4.2 valuation already overvalues the card (e_W′ > 1 on 47% of flops), so pushing should cost `final` a little versus the sniper. The pusher also buys unwanted cards on about q = 25% of pushes |
| counter_cbet | +500 | [+250, +850] | same (±150) | 9–10 / 10 | `made_hand` base, plus exploration raises with junk (30% of spots until a cell has 10 responses), which cost it chips. Bluff raises need `final` to fold above ~56% (2.5× raise) at the 20th percentile; I expect it to fold 30–45%, so few bluffs |
| switch_bet | +2700 | [+1800, +3600] | same (±300) | 10 / 10 | Average of check_call/fixed20-like (~6800), maniac (~6000), nit (~400) and made_hand (~500), each with the bid pinned at 20 (~3400), minus a lag cost: 100-hand regimes against 150-hand stat half-lives leave `final`'s model always mixing two styles |
| switch_bid | +1500 | [+800, +3000] | same (±300) | 10 / 10 | `made_hand` betting (the hardest local style) with fixed5 / fixed100 / bid_everything bids. Most of the edge comes from bid_everything thirds, where `final` bids just under the stack and the opponent pays it into a pot `final` keeps e_L of. Widest interval: it depends on how well the decayed bid distribution follows the switches |
| switch_all | +3300 | [+2300, +4300] | same (±300) | 10 / 10 | Mean of the 8 styles' priors is ~3970 (sniper counted at +300), minus the lag cost |
| mirror | +2500 | [+1200, +4000] | same (±400) | 10 / 10 | A loose rule bot fed `final`'s own rates. It bids `final`'s median bid/pot, which is high at μ = 4.2, and `final`'s best response pushes it to pay that. Rule bots that overbid lose thousands |
| exp3_meta | +1400 | [+800, +2100] | **lower by 150–500** | 10 / 10 | About a uniform mixture of the experts' edges ((313 + 6205 + 300 + 250 + 500)/5 ≈ 1500). Within a match EXP3 moves weight off maniac (its clipped reward ≈ 0 against the others' ≈ 0.43), so the second half should be lower |

The switchers' slow-switching variants (`*_h250`, used in the change-detection section): 5–15% better for `final` than the h = 1/100 versions, because there's less lag.

**Overall:** `final` wins against all 8 with 95% CIs above zero. No adversary except exp3_meta lowers `final`'s second-half rate by more than 150 bb/100. Adaptation within one match is too slow to erode the edge.

### 2.2 Other sections

| Section | Prediction |
|---|---|
| **Bid predictability** | The sniper's out-of-sample R² on `final`'s bid is in [−0.2, +0.15] for every variant (final, η = 0, binned, binned η = 0), so no better than a marginal model. Noise on/off changes R² by < 0.05: the bid is already unpredictable from public information, so ±20% noise adds little. Binning raises R² slightly (+0.05) by discretizing to pot fractions. `final`'s bb/100 against the sniper doesn't differ significantly across variants |
| **Push dynamics** | Price / b* (b* = `final`'s μ-scaled break-even bid) is higher against the pusher than against `made_hand` by 0.05–0.2. ρ mostly stays under 0.3, so the cap fires on < 10% of auctions. Cap on vs. off differs by less than 100 bb/100 (not significant) |
| **Defense against raises** | `final`'s fold rate when it won the card, bet, and was raised: 0.30–0.45, roughly flat over the match. Most counter_cbet raises are value or exploration, < 20% bluffs. The spot's contribution to `final`'s bb/100 is within ±100 |
| **Change detection** (A7) | switch_bet and switch_all: 30–70% of switches detected within 150 hands, median delay 30–80 hands, 0.5–3 false alarms per 1000 hands. switch_bid: < 25% detected. The key statistics are betting rates, and a bid-only change moves them only indirectly through who holds three cards. Cost A7 − A6 after a switch: negative (−20 to −150 bb/100) for switch_bet/all, as in the README's single-switch test (−106); about 0 for switch_bid. A7-soft lies between A6 and A7 |
| **Feedback (mirror)** | No cycle. The mirror's bid/pot autocorrelation is strongly positive at short lags (its 50-hand median is a moving window, so persistence is built in). `final`'s is small and positive (lag 1 between 0 and 0.2). No significantly negative lag, no periodogram peak at a short period. λ stays near its cap, with a small within-match SD |
| **EXP3** | Single match: last-block probability of maniac ≈ 0.1, made_hand/sniper/pusher/counter_cbet ≈ 0.2 each. 25-match persist series: maniac's probability drops to ≈ γ/K ≈ 0.015. `final`'s bb/100 falls from ~1400 in match 1 to ~400 by match 25. The per-series OLS slope is about −40 bb/100 per match, with a CI below zero |
| **Ablation vs. ADVERSARIAL** | A4 (best-response bid) is again the largest step, +300 to +1000, driven by the high-bidding styles inside the switchers and by the mirror. A3 is within ±60: counter_cbet bluffs too little to punish the c-bet rule. A5 is slightly negative. A6 and A7 are within ±50. A8 with the lead lock collapses to under +100 |

## 3. Results

*(Filled in after the full run, below. Nothing above this line was edited after the run.)*

Before the run, the SHA-256 of everything above `## 3. Results` was recorded in `results/adversarial/predictions.sha256`: `0f35ebb3…4e6659`. After the run, the hash still matches.

### 3.1 How the numbers were produced

- **Main run:** `uv run python experiments/adversarial.py`, with the defaults of 10 duplicate 1000-hand matches per cell and 8 EXP3 series of 25 matches. It took 29 min on 10 cores. All tables are in `results/adversarial.md`; the raw CSVs are in `results/adversarial/`; the figures are `results/adversarial_*.png`. Neither bot made an illegal action, and the adversaries' slowest clock was 0.35 s per match, within the 180-second time limit.
- **Follow-up checks:** `uv run python experiments/adversarial_diagnostics.py` (~5 min). Each surprise below got a targeted check, written after the main run and reusing its seeds. The tables are in `results/adversarial/diagnostics.md`.
- **Reproducibility caveat:** A8's time manager reads the wall clock, so `final` is not bit-for-bit deterministic, and a rerun on the same seeds moves by tens of bb/100. Example: `final` vs. the sniper on seeds 7200+ came out at −65, −54 and −34 on three runs. This is why the freeze fingerprint is taken at A7. The duplicate CIs already include this noise.

### 3.2 Scorecard

Hit means the result fell inside the predicted interval or matched the stated qualitative claim.

| Prediction | Result | Verdict |
|---|---|---|
| sniper +300 [+100, +550], wins 8–10/10 | **+9 [−67, +85]**, wins 4/10 | **Miss** |
| pusher +250 [0, +500] | +190 [+104, +276], 10/10 | Hit |
| counter_cbet +500 [+250, +850] | +358 [+253, +464], 10/10 | Hit |
| switch_bet +2700 [+1800, +3600] | +2626 [+2143, +3108], 10/10 | Hit |
| switch_bid +1500 [+800, +3000] | +1714 [+930, +2498], 10/10 | Hit |
| switch_all +3300 [+2300, +4300] | +3203 [+2123, +4282], 10/10 | Hit |
| mirror +2500 [+1200, +4000] | +1432 [+1190, +1674], 10/10 | Hit (low end) |
| exp3_meta +1400 [+800, +2100] | **+634 [+455, +812]** | **Miss** |
| Second half within ±150–400 of the full match, except exp3 150–500 lower | switch_bet +672 higher, switch_all +340 higher; exp3 only 78 lower; the rest within ±110 | Miss for 3 of 8 |
| `final` beats all 8 with the CI above 0 | 7 of 8; the sniper CI straddles 0 | **Miss** |
| h = 1/250 switchers 5–15% better for `final` | not measured (the win table has no h250 rows) | Untested |
| Sniper R² in [−0.2, +0.15], noise on/off < 0.05 apart | −0.09 to −0.07; noise changes R² by 0.001 | Hit |
| Binning raises R² by ~0.05 | +0.016 (noise on), 0.000 (noise off) | Miss (smaller) |
| bb/100 vs. the sniper doesn't differ across bid variants | **binning +107 [+50, +165]** (fresh seeds, paired) | **Miss** |
| Price/b* vs. pusher higher than vs. made_hand by 0.05–0.2 | 0.88 vs. 0.66 (+0.22) | Miss (just above) |
| Anti-push cap fires on < 10% of auctions | **35%** | **Miss** |
| Cap on vs. off < 100 bb/100 apart | +227 vs. +215 | Hit |
| Fold rate to raises 0.30–0.45, flat | **0.485, rising from 0.40 to ~0.55** | **Miss** |
| < 20% of counter_cbet's raises are bluffs | 7% | Hit |
| The raise spot's contribution within ±100 | +25 [−16, +66] | Hit |
| A7 detects 30–70% of bet/all switches, median delay 30–80 | 67% / 56%, median delay 30.5 / 37.5 | Hit |
| 0.5–3 false alarms per 1000 hands | 0.05–0.1 | Miss (better than predicted) |
| switch_bid < 25% detected | 0% (1.5% at h250) | Hit |
| A7 − A6 after a switch: −20 to −150 | +11 [−116, +138], +64 [−5, +132]; not significant | Miss |
| A7-soft between A6 and A7 | identical to A7 (λ is inert, §3.3.4) | Degenerate |
| No feedback cycle with the mirror | **a weak cycle with a period of ~70 auctions** (vs. a null) | **Miss** |
| `final`'s bid ACF at lag 1 in 0–0.2 | 0.33 | Miss |
| EXP3 last-block probabilities: maniac ~0.1, others ~0.2 | maniac 0.12; others 0.20–0.24 | Hit |
| EXP3 series: maniac → 0.015; slope ~−40 with CI < 0 | maniac 0.02; slope −21.8 [−32.8, −10.8] | Hit (direction and sign); magnitude half |
| Ablation: A4 the largest step, +300 to +1000 | largest step, +294 [+240, +347] | Hit for largest; amount just below |
| A3 within ±60; A6 and A7 within ±50; A8 with the lock < +100 | −27; +0; +43; +18 | Hit |
| A5 slightly negative | **−103 [−160, −46]** (−720 vs. switch_bid) | **Miss (magnitude)** |

**Calibration.** 6 of the 8 win-table intervals contain the result. An 80% interval should hit about 6.4 of 8, so the intervals were about right. Both misses fall on the same side: I overrated `final` against the two opponents that end up bidding soundly (the sniper, and EXP3, which learns to play the sniper). The qualitative misses all point the same way: I expected the auction to be `final`'s safe edge and adaptation to be slow. The auction edge depends on the opponent misbidding, and two in-match learners (counter_cbet, the mirror) do move `final`.

### 3.3 What the misses say about `final`

The findings are ranked by how much they should drive the next change.

#### 3.3.1 `final`'s edge over a sound bidder is about zero

**Evidence.** The sniper bets exactly like `made_hand`; only its bid differs. Win-table seeds, from `diagnostics.md`:

| vs. | `final` bb/100 | `final` wins card | opp wins card | `final` bid / pot (median) | opp bid / pot (median) | price `final` pays / b* | chips when `final` wins the card |
|---|---|---|---|---|---|---|---|
| made_hand | +264 | 94.6% | 1.9% | 4.9 | 1.25 | 0.52 | +146 bb/100 |
| sniper | −2 | 57.1% | 37.5% | 2.5 | 2.17 | 0.84 | −26 bb/100 |

**How the sniper does it.** Not by predicting `final`: its out-of-sample R² on `final`'s bid is −0.09, so it predicts worse than a model that ignores the features. It simply bids what the card is worth (μ = 1.8 times its break-even bid). Against `made_hand`, almost all of `final`'s +264 comes from auction hands: `made_hand` underbids, `final` takes 95% of the cards at half of its own b*. Against a bidder that values the card correctly, `final` wins only 57% of the cards, pays 0.84 b*, and **loses** chips in the hands where it does win the card. The hands without an auction are worth −9 bb/100 against both opponents, so `final`'s betting gains nothing against `made_hand`-style betting.

The ablation shows the same thing. Against the sniper, every ladder row is within ±100 of zero, and the best-response bid (A4) doesn't help (A3 −30 → A4 −47).

**Levers, most promising first:**
1. **Bid binning.** `bid_binning=True` gained +107 [+50, +165] bb/100 against the sniper on 20 fresh duplicate matches (seeds 9200+, paired), and +91 [+27, +154] on the bid-section seeds. Its R² is unchanged, so the gain does not come from being harder to predict. I haven't identified the mechanism. One candidate is ties: tie hands are worth about +90 bb/100 to `final` against both opponents, and binned bids land on common pot fractions. Before adopting it, check binning against the local field and the ADVERSARIAL set; it must not lose elsewhere.
2. **The card's valuation.** `final` loses chips on the cards it wins, even though it pays less than its own b*. So its b* overstates what the card is worth against an opponent who bids on its own valuation. These runs can't separate two candidate causes: the μ = 4.2 implied-odds multiplier (which values the card at any price on 47% of flops, Appendix A of the TDD), or a range that under-uses what a high opposing bid reveals. `experiments/ibr.py` scans μ ∈ {1.8, 4.2, 7.5, 14} and is the planned test; it has not been run.

#### 3.3.2 The anti-push layer (A5) costs more than it earns

- **Evidence:**
  - The A5 step is −103 [−160, −46] bb/100 against the ADVERSARIAL set, almost all of it against switch_bid (A4 1865 → A5 1145, −720).
  - Against the pusher, which A5 was designed for, cap on and cap off are within noise (+227 vs. +215), even though the cap fires on 35% of auctions.
- **Reading:** switch_bid includes fixed100 and bid_everything regimes. Against an opponent that overbids, the right response is to bid high and let them pay. The cap (bid ≤ b* once ρ > 0.3) and the bid noise both get in the way. This run doesn't say which of the two costs more, because A5 turns them on together.
- **Next step:** measure `final-nocap` and `eta = 0` separately against switch_bid, fixed100 and bid_everything. A candidate fix is to trigger the cap only when the opponent's winning prices cluster just under `final`'s bid (the signature of pushing), not whenever prices are above b*, which an overbidder also produces.

#### 3.3.3 `final` folds more to raises as the match goes on, and counter_cbet starts bluffing into it

- **Evidence:** in the spot where `final` won the card, bet, and was raised:
  - `final`'s fold rate rises from 0.40 (hands 1–100) to 0.51–0.56 (hands 701–1000).
  - counter_cbet's bluff share of raises rises from 3.9% to 13.5%.
  - `final` folds to those bluffs 43% of the time at the start and 57% at the end. That is about the break-even fold rate for a 2.5× raise.
  - Its fold rate against value raises also rises, from 0.69 to 0.82.
- **Cost so far:** small. The spot contributes +25 [−16, +66] bb/100, and `final` still wins +358. Within one 1000-hand match, counter_cbet has only just reached the point where bluffing pays.
- **Lever:** find which of `final`'s components drives the rising fold rate. Then floor `final`'s continue rate in this spot at the minimum defense frequency, 1 − r/(P + r), once the opponent's raise rate there is high.

#### 3.3.4 λ is inert against these opponents; change detection works through the statistics reset

- **Evidence:**
  - The A6 step (safe exploits) is +0 [−7, +8].
  - In three switch_bet matches, A7 and A7-soft have λ paths that differ on 570–597 of 1000 hands, yet chips differ on 0, 0 and 7 hands.
  - A7's own gain, +43 [+28, +58], therefore comes from `reset_to_short()` on a trigger, not from cutting λ.
  - Detection itself works as designed: 67% of betting switches are caught, with a median delay of 30 hands and 0.05 false alarms per 1000 hands. Bid-only switches are invisible to it (0%), because its key statistics are action frequencies.
- **Lever:** `change_penalty` isn't worth tuning. To catch bid-regime switches, add a bid statistic (for example, the opponent's bid / pot) to KEY_STATS. Against switch_bid, `final` already wins +1714, so this is low priority.

#### 3.3.5 A weak feedback cycle with the mirror

- **Evidence:** I compared `final`'s bid / pot series against the mirror with three nulls:
  - `final` against `made_hand`, which never reacts to its bids.
  - The mirror's 50-hand median applied to that series.
  - AR(1) surrogates with the same lag-1 autocorrelation and length.

  Against the mirror, `final`'s ACF is negative at 31 consecutive lags (18–48), with a minimum of −0.063. Its periodogram peaks at a period of about 71 auctions (≈ 110 hands), 25 times the median power. None of the nulls show this: against `made_hand`, no lag is negative, and the peak is at 475 auctions (a slow drift). AR(1) surrogates give 2 scattered negative lags. So the two models do chase each other, with a period of roughly two of the mirror's 50-hand windows.
- **Amplitude and cost:** the amplitude is small, and `final` still wins +1432 [+1190, +1674]. The cycle's cost is not measured.
- **Lever:** low priority. If it matters later, slow `final`'s opponent-bid model (a longer half-life for the bid distribution) and see whether the peak goes away.

#### 3.3.6 EXP3 converges on the sniper across matches

Within one match, EXP3 barely moves: maniac's probability is 0.12 and the rest are 0.20–0.24 at the last block. Across a 25-match persistent series, it drops maniac (0.02) and puts 0.47 on the sniper. `final`'s rate falls by 21.8 [10.8, 32.8] bb/100 per match, from +938 in match 1 to +170 [−48, +389] in match 25. So this is the same weakness as §3.3.1, found by a learner. It only matters if an opponent can carry state from one match to the next.

### 3.4 Suggested order for adjusting `final`

> **Superseded by §4.6.** The deeper diagnostics refuted item 1 (bid binning) and a global cut in μ; see §4.5.

1. Bid binning (§3.3.1): already confirmed against the sniper; check it against the local field and ADVERSARIAL.
2. Separate the anti-push cap from the bid noise against overbidders, then fix the cap's trigger (§3.3.2).
3. Run `experiments/ibr.py` for μ and λ_max against the sniper and pusher (§3.3.1, lever 2).
4. Defense against raises after winning the card (§3.3.3).
5. A bid statistic for change detection; slowing the bid model against the mirror (§3.3.4–5).

After each change, re-freeze (`experiments/freeze_final.py`) and rerun `adversarial.py` and `adversarial_diagnostics.py`. Then compare with the tables above: they use the same seeds.

**Not run yet:** `experiments/ibr.py`, the slow tests (`pytest -m slow`), and the README section "Against opponents that adapt".

## 4. Deeper diagnostics

Section 3 measured *what* happens; this section measures *why*. `experiments/adversarial_deep.py` records, on every auction and every raise-over-bet decision, both `final`'s own equity estimate and the **true** equity against the opponent's actual hole cards (600 rollouts each), so the gap between the two can be measured. It reads the opponent's hole cards by wrapping the instance's `new_hand`, and `final`'s decisions by wrapping `betting.decide` inside its worker processes. No bot is otherwise modified. Variants are parameter overrides of the frozen record. Tables: `results/adversarial/deep.md`; per-auction and per-decision data: `deep_auctions.csv.gz`, `deep_raise_spots.csv.gz`; summaries: `deep_*.csv`. Runtime: about 30 min for sections 1–3 and 30 min for the field sweep, on 10 cores.

### 4.1 A latent bug, and the re-freeze

The field sweep crashed in `bidding.ev_aware_noise` with `ValueError: zero-size array`. It happens only with `bid_binning=True`. `bin_bid` rounds the bid to the nearest of {0, 0.05, 0.1, 0.2, 0.4, 0.8} × pot, so a bid in (0.6P, 0.64P] is rounded up to 0.8P. If the legal maximum is below 0.64P, the ±η window [⌊0.64P⌋, max bid] is empty. For example, pot = 100, max bid = 62, best bid = 61 → 80 → window [64, 62]. (An earlier version of this paragraph gave the example 48 → 80, which is wrong: 48 rounds to 40. The unit test caught it.)

**Fix.** A guard in `ev_aware_noise` returns `max_bid` when the window lies wholly above it, which is what `clip_legal` would have done.

**Why `final` is unchanged.** The guard is unreachable for the frozen configuration: without binning, the bid entering the noise step is at most `max_bid`, because `bid_opt` searches 0..`max_bid` and the cap only lowers it.

**Re-freeze.** `final` was re-frozen on 2026-12-11. The behavior fingerprint is identical (2655 chips, sha `efae819b21a8ece4`), and so are the parameters. Only the code digest changed: `1723a1e74df8e056` → `12a79bc03ffdd751`. The previous record is archived at `results/raw/frozen_final_2026-12-11T02-43-51.json`.

### 4.2 The auction against a sound bidder (§3.3.1)

The setup is 20 duplicate matches per cell (seeds 9300+): the frozen `final` and three variants, each against the sniper and `made_hand`.

**`final`'s estimate of the card's value is accurate.** Δ = e_W − e_L is `final`'s value of the card, computed against its range:
- Against the sniper, its estimate differs from the truth by −0.015 on cards it won and +0.020 on cards it lost.
- Against `made_hand`, the difference is within ±0.007.

So the range model does not misjudge the card. The problem is what `final` pays for it.

**Adverse selection is weak.** By the sniper's bid quintile, the true Δ rises from 0.308 (Q1) to 0.358 (Q5). `final`'s estimate overshoots only in Q5 (0.379 vs. 0.358). Chips per auction fall from +21 (Q1) through +4 and −2 to −13 (Q4) and −6 (Q5). Losses are concentrated in auctions where the sniper bids about 2.2× the pot or more.

**Price.** When `final` wins the card, it pays 2.2× the pot against the sniper versus 1.15× against `made_hand`.

The column `overpaid_vs_true_bstar` (98% vs. the sniper) is **not** evidence of overpaying. That break-even ignores implied odds, and by the same measure 94% of the cards won from `made_hand` are "overpaid", yet those make +154 bb/100. Realized chips are the only sound yardstick.

**The e_W′ > 1 cases are not where it loses.** Cards won from the sniper while the optimizer scored the card at e_W′ > 1 ("any price is fine") made +8.3 chips per auction. The cards it valued at e_W′ ≤ 1 lost −11.1 chips per auction. These runs don't say why `final` still buys the second group at about 2.2× the pot.

**Ties are worth +100 to +128 bb/100 in every variant and against both opponents**, from about 5% of auctions. That's large. These sums are not duplicate-corrected, and I have no explanation yet; it's worth a dedicated check.

**What the two levers do:**
- **Binning is a bid ceiling.** The highest bin is 0.8× the pot, so `final-binned` bids about 0.88× the pot after noise and almost never wins the card (3.9% vs. the sniper).
- **Against the sniper, ceding the card pays.** Binning gains +70 [+3, +137] bb/100, because the sniper then buys the card at `final`'s bid: chips from lost auctions are +52 bb/100, against −49 for the frozen `final`.
- **μ = 1.8** behaves the same way, more weakly (+26, not significant).
- **Against `made_hand`, both cost about 200** (−186 and −221).

### 4.3 Anti-push: cap vs. noise (§3.3.2)

2 × 2 factorial, 10 duplicate matches per cell (seeds 9400+), paired differences.

| Opponent | `final` | Cap binds | Cap off | Noise off | Both off |
|---|---|---|---|---|---|
| switch_bid | +1556 | 40% | **+823 [+169, +1476]** | +58 [+14, +102] | +860 [+195, +1524] |
| fixed100 | +2872 | 0% | −18 (n.s.) | +32 (n.s.) | −6 (n.s.) |
| bid_everything | +6232 | 0% | −10 (n.s.) | +30 [+20, +39] | +30 [+20, +39] |
| pusher | +276 | 36% | −26 (n.s.) | +18 (n.s.) | −15 (n.s.) |
| sniper | +94 | 61% | −22 (n.s.) | +7 (n.s.) | −57 (n.s.) |
| made_hand | +333 | 0% | +5 (n.s.) | +11 (n.s.) | +15 (n.s.) |

- **The cap causes A5's loss; the noise doesn't.** Noise off is small and positive wherever it is significant (+58 against switch_bid, +30 against bid_everything).
- **The cap has no measured benefit anywhere in this suite, including against the pusher it was built for** (−26, not significant).
- **The cap's cost against switch_bid is not explained by the regimes on their own.** The cap never binds against fixed100 or bid_everything played alone, yet it binds on 40% of auctions against switch_bid and costs +823 there.

  *Hypothesis, not verified:* the cap's 50-auction window carries prices from one bid regime into the next, so it fires in a regime where capping is wrong. The test is to log ρ and the cap state against the switch times.

### 4.4 Why `final` folds more to raises (§3.3.3)

Every decision `final` made after winning the card, betting and being raised: 2,008 decisions over 10 duplicate matches (seeds 7400+).

| Hands | Fold rate | `final`'s equity estimate | True equity | Estimate − true | Wrong folds / decisions | q_raise | counter_cbet's actual raise rate in the spot |
|---|---|---|---|---|---|---|---|
| 1–250 | 0.371 | 0.345 | 0.480 | −0.135 | 0.079 | 0.202 | 0.286 |
| 251–500 | 0.468 | 0.309 | 0.483 | −0.174 | 0.133 | 0.144 | 0.191 |
| 501–750 | 0.453 | 0.294 | 0.476 | −0.183 | 0.104 | 0.137 | 0.206 |
| 751–1000 | 0.506 | 0.255 | 0.453 | −0.197 | 0.137 | 0.141 | 0.223 |

A wrong fold is one where true equity exceeded the pot odds. "True equity" is showdown equity against the actual hand with random runouts, so it ignores later betting.

**What the data shows:**
- **The estimate is biased low from the first block, and the bias grows.** It's 0.135 below the truth early and 0.197 late. The rise in the fold rate is the growth; the bias itself is present from the start.
- **The growth tracks q.** q is `final`'s raise-over-bet rate, pooled over *all* bets the opponent faced. It falls from 0.20 to 0.14 (correlation with hand number −0.55). A smaller q makes the threshold model (`action_likelihood`: a raise comes from the top q of the range) put the raiser on a stronger range.
- **The bias at the start comes from the model, not from q.** 55–60% of counter_cbet's raises are exploration with random hands (§3 diagnostics). The threshold model gives those hands a likelihood floor of 10⁻⁴, so it effectively rules them out. Also, counter_cbet's actual raise rate in this spot exceeds the pooled q in every block.
- **Most folds are still right:** 72–79% of folds had true equity below the pot odds, and the folded hands' true equity averages 0.24–0.27, against pot odds of about 0.30. Wrong folds rise from 7.9% to 13.7% of decisions.
- **The cost is small for now.** The spot contributes +25 [−16, +66] bb/100 (§3.3.3).
- **MDF.** A correction to the earlier write-up: `decide()` already has an MDF continue for any bet faced, raises included. It is gated: equity within `mdf_slack` = 0.10 of the pot odds, and `final`'s hand in the top MDF share of its own range. It fired on 218 of 2,008 decisions. Only 18% of folds had their equity within the slack, so loosening the MDF gate alone would recover few of the wrong folds.

**Candidate levers:**
1. Measure the raise rate for this situation (the opponent lost the auction and faces a bet), instead of using the pooled q.
2. Replace the 10⁻⁴ floor in `action_likelihood` with an estimated share of raises that are not value-ordered, for example from showdowns of raises.

### 4.5 Side effects of the two auction levers across the field

The frozen `final` against all 12 local baselines and 8 adaptive bots, 10 duplicate matches each (seeds 9500+), paired differences. The full table is in `deep.md` §4.

| | Binning − `final` | μ = 1.8 − `final` |
|---|---|---|
| **Mean over the baselines** | **−1047 [−1102, −992]** | **−371 [−392, −350]** |
| **Mean over ADVERSARIAL** | **−493 [−654, −331]** | **−202 [−302, −102]** |
| Largest losses | bid_everything −4116, bid0.5pot −2335, fixed5 −2307, fixed20 −2156, switch_bet −1739, switch_bid −1348 | fixed20 −1996, fixed5 −1850, switch_bet −1225, bid0.5pot −364, switch_all −324 |
| Gains (95% CI above 0) | none (sniper +85, mirror +203: CIs include 0) | pusher +50 [+3, +98], mirror +202 [+38, +367] (sniper +75, CI includes 0) |

**Both levers are rejected.**
- **Binning:** its 0.8× pot ceiling stops `final` from outbidding cheap fixed bidders, and from making overbidders pay a high bid.
- **μ = 1.8:** a lower valuation cedes the card to fixed5 / fixed20 bidders that `final` currently outbids profitably.
- **Caveat:** μ = 4.2 was chosen on official matches against GTO Wizard, which this field doesn't contain, so these numbers can't show μ = 4.2 is right there either. They show a *global* cut is costly here.

What the sniper result asks for is a valuation that depends on the opponent: sell the card to an opponent whose bids track its hand strength (the opponent model's `bid_informative` already detects this), and keep buying it from fixed or overbidding opponents. This is a hypothesis to test, not a result.

### 4.6 Revised order for adjusting `final`

1. **Anti-push cap** (§4.3).
   - *Evidence:* the largest measured effect (+823 against switch_bid with the cap off), and no measured benefit anywhere.
   - *Next:* log ρ against the switch times to test the carry-over hypothesis. Then compare cap off with a narrower trigger across the full field, not just ADVERSARIAL.
2. **Raise defense after winning the card** (§4.4).
   - *Evidence:* the equity estimate is biased low by 0.14–0.20 from the start.
   - *Next:* fix the likelihood floor or use the situational raise rate, then rerun this section and check that true-equity wrong folds fall.
3. **Valuation against sound bidders** (§4.2, §4.5).
   - *Rejected:* binning and a global μ cut.
   - *Next:* test an opponent-conditional valuation (lower μ only when the opponent's bids are informative), and run `experiments/ibr.py`.
4. **Explain the tie hands' +100 to +128 bb/100** (§4.2) before relying on any auction change that moves the tie rate. *Answered in §5.1: these were preflop all-ins mislabeled as ties.*

After each change, re-freeze and rerun `adversarial.py`, `adversarial_diagnostics.py` and `adversarial_deep.py`. They use the same seeds, so before and after are directly comparable.

### 4.7 Slow acceptance tests (first run, 2026-12-11)

`uv run pytest -m slow`: 10 passed and 4 failed, in 6 min. The fast suite passes (194/194). Each failure is a TDD acceptance criterion for an *adaptive opponent*, so they are about the test bots, not `final`. None involves bid binning, so the §4.1 guard does not affect them. Investigated and resolved in §8.2.

| Test | Criterion | Observed |
|---|---|---|
| `test_sniper_learns_a_pot_proportional_bidder_and_beats_made_hand` | Against bid0.5pot, the sniper beats made_hand (paired CI > 0) | R² check passes; sniper − made_hand = −149 bb/100, lower bound −195 |
| `test_pusher_raises_the_price_a0_pays` | A0 pays more (price / b*) against the pusher than against made_hand | The opposite direction (p ≈ 1.0) |
| `test_counter_cbet_beats_nit_and_raises_more_against_a_cbet_folder` | counter_cbet beats nit on average | −131 bb/100 |
| `test_exp3_meta_concentrates_on_a_value_betting_expert_vs_check_call` | EXP3's mean share on the value expert > 0.6 | Below 0.6 (per-match shares 0.27–0.63) |

The adversarial results above stand either way: they measure `final` against these bots as built. If a fix changes a bot, rerun the affected sections, because those bots' strength sets how hard each test in §3–§4 is.

## 5. Adjustments implemented (measurement run pending)

The changes §4.6 recommended are now implemented, each as an **option of the frozen `final`, off by default**. `final` therefore plays exactly as frozen until a measured run says otherwise.

### 5.1 What the follow-up probes found

These are small probes (3 matches per opponent) used for design, not results.

- **Why the anti-push cap costs chips against switch_bid: a frozen window.**
  - ρ is the share of the last 50 *won* auctions priced above b*. Within switch_bid, `final` wins no auctions in the bid_everything regime, so ρ never updates and keeps the value the fixed100 regime left.
  - The cap bound on 20–33% of bid_everything-regime auctions throughout each regime, never decaying. In those auctions it lowered `final`'s bid, so the opponent paid less for the card.
  - Against bid_everything played alone, `final` never wins, ρ stays 0, and the cap never fires (0% in §4.3).
- **The opponent-conditional valuation can't be built on `bid_informative`.** The showdown calibration scores R² ≈ −2.7 to −2.8 against `made_hand` and the sniper alike, so `bid_informative` is off for every opponent tested, even the sniper, whose bid tracks its hand by construction. (It also means A2's bid-based range update is inactive against all three.)

  This variant was **not implemented**. The right tool for μ remains `experiments/ibr.py`, which is unchanged.
- **The "+100 to +128 bb/100 from ties" (§4.2) is a labeling error, not an auction effect.** Every 0–0 "tie" had an 800-chip pot: both players were all-in preflop, so both bids are forced to 0 and both get a card. Against the sniper and `made_hand` these are the same 795 hands, worth +117 chips each, because both share `made_hand`'s preflop play. Genuine ties (both bids > 0) are worth +20.6 ± 7.

  `adversarial_deep.py` and `adversarial_diagnostics.py` now report these hands as `all-in preflop`. The tie rows in §4.2 and in the §3 diagnostics include them.

### 5.2 The changes

| Option (`StrategyParams`) | Default | What it does | Why | Source |
|---|---|---|---|---|
| `anti_push_mode = "calibrated"` (`"rho"` = frozen, `"off"`) | `"rho"` | When bidding, F's forecast π = P_F(b* < X < bid) is logged. Once the bids are revealed, y = 1{b* < x < bid}. The cap binds only when the excess z = (Σy − Σπ)/√Σπ(1−π) over the last 50 **auctions** exceeds 2.33 (one-sided 1%) and at least 5 such prices were seen | Pushing means the opponent's bid depends on ours beyond what F captures. Against a bidder independent of us, `final`'s best response to F is already EV-optimal, so a price above b* is not evidence. The window advances on every auction, so it can't freeze | Calibration of probability forecasts: Dawid (1982), *JASA* 77(379): 605–610 |
| `raise_by_card_state` | off | The raiser's aggression rate q is kept per auction outcome (won / lost / tied the card) and shrunk to the pooled `raise_vs_bet`: q = (k·q_pooled + a)/(k + a + b), k = 10 | counter_cbet raised 19–29% of bets after losing the card; the pooled estimate was 14–20% | Empirical-Bayes shrinkage, as already used for fold rates by bid |
| `raise_contamination` | off | Postflop opponent actions use P(aggr \| h) = (1−ε)T(h) + εq instead of the threshold T(h) alone (whose floor was 10⁻⁴). ε is estimated from showdowns by method of moments, ε̂ = Σ1{pct < t}/Σt with t = 1 − q − 3τ, shrunk to ε₀ = 0.05 with 10 pseudo-units, and decayed with the 150-hand half-life | 55–60% of counter_cbet's raises are exploration with random hands; the threshold model rules those out and biased `final`'s equity 0.14–0.20 low. Both mixture components have aggression rate q, so the measured rate is preserved | ε-contamination: Huber (1964), *Ann. Math. Statist.* 35(1): 73–101 |

**Known limitations, stated in the code:**
- ε is estimated only from hands that reach showdown, and a bluff-raiser may give up before showdown. So ε is if anything underestimated (missing not at random).
- With ε → 0, the contaminated model reduces to the frozen one. Against value-only raisers (`made_hand`), ε̂ should therefore fall toward 0.

### 5.3 Verification so far (smoke level only)

- **Frozen `final` is unchanged.** Replaying the freeze's behavior fingerprint with the new code gives the same 2655 chips and hash `efae819b21a8ece4`. The new code computes π and the auction outcome, but uses no randomness, so play can't shift. The code digest has changed, so `freeze_final.py` must re-record it before any measured run.
- **14 new fast tests (208 fast tests in total, all passing):**
  - ε = 0 reproduces the old likelihood exactly.
  - The mixture keeps the marginal rate q.
  - The ε estimator recovers ε = 0, 0.2 and 0.5 by simulation (±0.02).
  - The shrinkage formula, and the pooled fallback when the flag is off or there was no auction.
  - The calibrated test fires on fewer than 2% of auctions against an independent bidder, but with z > 5 against a pusher.
  - Its window clears after a regime `final` never wins.
  - The `off` mode never caps, and an unknown mode is rejected.
  - The binning guard, with a corrected example.
  - Each new mechanism is wired in real matches against counter_cbet, switch_bid, pusher and random, with no illegal actions.
  - Default parameters leave every new mechanism inert.
- **Smoke runs of the new experiment** (`experiments/candidates.py`; 2 × 150-hand matches for the field, 1 match for the raise diagnostic): every section runs end to end and the tables render. At this size the numbers are noise and are not reported.

### 5.4 The measurement run (awaiting confirmation)

1. `uv run python experiments/freeze_final.py`: re-records the code digest. The behavior fingerprint will match.
2. `uv run python experiments/candidates.py`:
   - six variants (`final`, `cap-off`, `cap-calibrated`, `raise-state`, `raise-eps`, `candidate`) × 20 opponents × 10 duplicate matches, on fresh seeds 9600+;
   - plus the raise diagnostic for the four raise variants.
   - Estimate: about 65–70 min on 10 cores.
3. The decision rule, fixed before the run (in the script's docstring), is applied per component. Whatever is adopted is then checked against GTO Wizard with `experiments/official_benchmark.py` before it replaces `final`, and `final` is re-frozen under a new record.

## 6. final v2: the adjustments adopted, before measurement

### 6.1 What changed

At the user's request, `final` now includes the §5 adjustments. Versions are frozen separately:

| Version | Record | What it is | Behavior fingerprint (300 hands vs. `made_hand`, A7) |
|---|---|---|---|
| v1 | `results/frozen/final_v1.json` | The bot evaluated in §3–§4, re-recorded under the current code. Every new option is off | 2655 chips, `efae819b21a8ece4`: identical to the original freeze |
| v2 | `results/frozen/final_v2.json` (current until §7.4) | v1 + `anti_push_mode="calibrated"`, `raise_by_card_state`, `raise_contamination` | 1554 chips, `2828e31be45042d1` |

- **Where the options live.** The adopted options are in `apbot.registry.FINAL_DESIGN`, apart from `tuned_params.json`, which `tune.py` and `official_benchmark.py` rewrite in full. `final` and the `final-mu<x>` variants used for official tuning are built from `final_params()` = tuned values + `FINAL_DESIGN`.
- **The submitted bot.** `scripts/build_mit_bot.sh final` builds the official-engine bot with v2's options (checked).
- **Archive.** v1's adversarial results and figures are copied to `results/archive/final_v1/`, so a v2 run doesn't overwrite them. Two exceptions, to keep the repository small and free of the unlicensed engine: v1's `deep_auctions.csv.gz` is not duplicated (the copy in `results/adversarial/` is v1's, since §4 ran on v1 and was not rerun), and v1's official run is kept as its 40 report game logs only (`official/official_gamelogs.tar.gz`), without the engine copies in each match folder. The pre-versioning freeze records are in `results/raw/`, which is not in the repository.
- **How to read the fingerprint.** v2 lost 1101 more chips than v1 in its fingerprint match. That match is a single, non-duplicate 300-hand match on one seed; at this length, chance alone moves results by hundreds of bb/100. It shows that v2 plays differently, which is its purpose. It is not a measurement, and it is recorded here so the full run can confirm or refute it (§6.3).

### 6.2 Why all three, and what would undo them

All three were adopted before a measured run because the user asked for the changes in `final`. Each is supported by a measured mechanism (§4.3, §4.4, §5.1), and each falls back toward v1 when its evidence is absent:
- the calibrated cap needs a significant (1%) excess before it binds;
- ε̂ shrinks toward 0 against an opponent whose raises are value-ordered;
- the per-state raise rate is shrunk toward the pooled rate when data is thin.

None of that is a measured gain. `experiments/candidates.py` tests each component against v1 on fresh seeds with the rollback rule fixed in its docstring. A component that fails is removed from `FINAL_DESIGN`, and `final` is re-frozen as v3. The result is then checked against GTO Wizard, where v1 scored +658 bb/100.

### 6.3 Predictions for the v2 runs (written 2026-12-11, before any run)

80% intervals. Paired differences are against v1 on the same seeds.

| Run | Quantity | Prediction | Reasoning |
|---|---|---|---|
| `candidates.py` field | cap-off − v1, pooled over ADVERSARIAL / baselines | +50 to +150 / −20 to +40 | switch_bid's +823 (§4.3) spread over 8 bots; the cap binds 0% against fixed bidders |
| | cap-calibrated − v1 | +40 to +140 / −20 to +40 | Close to cap-off: the calibrated cap should bind on < 5% of auctions against every opponent |
| | raise-state − v1 | within ±30 on both sets | The pooled rate was off by 0.05–0.08 only in one spot |
| | raise-eps − v1 | 0 to +60 / −30 to +50 | counter_cbet's spot is only +25 bb/100 of its total (§3.3.3); maniac's random raises may add a little; value raisers push ε̂ toward 0 |
| | v2 − v1 | +60 to +200 / −30 to +60 | Roughly the sum of the above |
| | v2 − v1 vs. `made_hand` alone | within ±60 | Its raises are value-ordered, so ε̂ → 0 (the fingerprint's −1101 chips is one noisy match) |
| | Rollback outcome | cap-calibrated kept; raise-state removed (rule 1 fails); raise-eps a coin flip | |
| raise diagnostic (seeds 7400+) | v2's equity estimate − true equity, per 250-hand block | within −0.10 in every block (v1: −0.135 to −0.197) | Huber mixture: exploration raises no longer ruled out |
| | v2's wrong folds per decision | ≤ 0.08 in every block (v1: 0.079–0.137) | |
| | ε̂ learned against counter_cbet by hand 1000 | 0.3–0.6 | 55–60% of its raises are exploration, before showdown selection |
| `adversarial.py` (v2) | switch_bid | +2100 to +2700 (v1 +1714) | Cap no longer frozen on in bid_everything regimes |
| | counter_cbet | +350 to +550 (v1 +358) | |
| | all other adversaries | within ±150 of v1 | |
| `official_benchmark.py` | v2 vs. GTO Wizard | +500 to +900 (v1 +658) | The raise model addresses v1's largest remaining GTO Wizard leak ("we won the card, we folded", −113 bb/100; README, Next steps), but GTO Wizard's raises are mostly value, so ε̂ should stay small |

## 7. Measuring v2, the rollback, and final v3

### 7.1 `candidates.py`: each component against v1 (2026-12-11, 59 min)

10 duplicate 1000-hand matches per variant × opponent on fresh seeds (9600+), paired by seed with v1; 95% CIs across seeds. Full tables: `results/candidates.md`, `results/candidates/`.

| Variant | Baselines (12 bots), pooled | Adversarial (8 bots), pooled | Rollback rule |
|---|---|---|---|
| cap-off | +45 [+33, +57] | +92 [+38, +146] | passes |
| cap-calibrated | +46 [+25, +67] | +84 [+35, +134] | **keep** |
| raise-state | −1 [−10, +8] | +3 [−38, +44] | **remove** (no set has a CI above 0) |
| raise-eps | +34 [+14, +55] | +111 [+79, +142] | **keep** |
| v2 (all three) | +82 [+52, +111] | +194 [+118, +271] | passes |

No variant has a significant loss against any single opponent.

Where the gains come from (variant − v1, bb/100, 95% CI):

| Opponent | cap-calibrated | raise-eps | v2 | Mechanism |
|---|---|---|---|---|
| random | +569 [+419, +718] | −6 | +592 [+407, +777] | v1's ρ trigger bound on 64% of auctions against random; the calibrated cap binds on 0.4% |
| switch_bid | +521 [+165, +878] | +44 [+5, +83] | +570 [+182, +959] | the regime effect of §4.3, now removed |
| maniac | −39 | +293 [+201, +385] | +287 [+194, +379] | random-hand raises no longer treated as near-impossible |
| switch_bet | −12 | +245 [+145, +345] | +275 [+146, +404] | the same, in its aggressive regimes |
| mirror | +45 | +387 [+279, +495] | +327 [+106, +549] | the same: the mirror copies our betting distribution, including bluff-raises |
| counter_cbet | +16 | +37 [−14, +87] | +26 [−41, +93] | the bot the raise change was designed for; the gain is not significant |
| made_hand | +0 | +35 [+2, +67] | +39 [−9, +87] | its raises are value, as predicted, and v2 does not lose to it |

**What this says about the anti-push cap.** The cap has no measured benefit against any opponent: cap-off and cap-calibrated are statistically identical on both sets, and turning it off costs nothing significant against the pusher it was built for (−16 [−76, +43]). The rule evaluates each component against v1, not the two cap designs against each other, and both pass. cap-calibrated stays because it was the planned design and it still caps a genuine pusher (unit test `test_calibrated_anti_push_*`), but that protection is unmeasured insurance, not a gain. Mirror is the one hint of value (cap-off −115 [−284, +55], cap-calibrated +45), not significant.

**A prediction miss in how often the calibrated cap binds.** I predicted under 5% against every opponent. It binds on 48% of auctions against the sniper, 67% against the mirror, 24% against the pusher and 21% against switch_bid. All four adapt their bids during the match, so the bid model F, which learns from their past bids, forecasts too few prices in (b*, bid), and the calibration test correctly reports a mismatch. That is an explanation consistent with the data, not a verified one. It costs nothing measurable: none of the four shows a significant change.

### 7.2 The raise diagnostic (`candidates.py raises`, seeds 7400+)

All decisions after winning the card, betting and being raised by counter_cbet; per 250-hand block.

| | v1 | raise-state | raise-eps | v2 |
|---|---|---|---|---|
| Equity estimate − true equity | −0.153 to −0.187 | −0.137 to −0.220 | −0.115 to −0.164 | −0.124 to −0.133 |
| Wrong folds per decision | 0.082–0.145 | 0.083–0.154 | 0.057–0.121 | 0.061–0.090 |
| Fold rate, first → last block | 0.37 → 0.49 | 0.39 → 0.48 | 0.33 → 0.39 | 0.34 → 0.38 |
| ε̂, first → last block | — | — | 0.11 → 0.24 | 0.12 → 0.22 |

- **The drift is gone.** v2's fold rate no longer climbs through the match, and its wrong folds fall by about a third.
- **The bias is smaller but not removed.** The estimate is still 0.12–0.13 below true equity in every block.
- **ε̂ is lower than the truth.** I predicted 0.3–0.6. It is estimated only from showdowns, and an exploration raise with a junk hand rarely reaches showdown (we fold, or it gives up later), so showdowns under-represent exploration raises. This is the same selection problem that sank the bid-correlation signal (§5.1). The remaining bias is consistent with this, plus the model's assumption that value raises come from the top of the range; neither is verified.

### 7.3 Scoring the §6.3 predictions for `candidates.py`

| Prediction (80% interval) | Result | |
|---|---|---|
| cap-off: adversarial +50..+150 / baselines −20..+40 | +92 / +45 | hit / just above |
| cap-calibrated: +40..+140 / −20..+40 | +84 / +46 | hit / just above |
| raise-state: within ±30 on both | +3 / −1 | hit |
| raise-eps: 0..+60 / −30..+50 | +111 / +34 | above / hit |
| v2: +60..+200 / −30..+60 | +194 / +82 | hit / above |
| v2 vs made_hand: within ±60 | +39 | hit |
| Rollback: cap-calibrated kept, raise-state removed, raise-eps a coin flip | as predicted; raise-eps kept | hit |
| v2 equity gap within −0.10 in every block | −0.124 to −0.133 | miss |
| v2 wrong folds ≤ 0.08 in every block | 0.061–0.090 | miss in one block |
| ε̂ by hand 1000: 0.3–0.6 | 0.22 | miss |

Every miss on the bb/100 side is too pessimistic. The two causes are underestimating what the fixed cap cost against random (not in §4.3's set), and underestimating how many opponents raise with random hands (maniac, the mirror and switch_bet, not just counter_cbet).

### 7.4 final v3

The rollback rule removed `raise_by_card_state`. `FINAL_DESIGN` is now `anti_push_mode="calibrated"`, `raise_contamination=True`.

| Version | Record | What it is | Behavior fingerprint |
|---|---|---|---|
| v3 (current) | `results/frozen/final_v3.json` = `results/frozen_final.json`, parent v2 | v1 + calibrated anti-push + ε-contaminated raise likelihood | 1995 chips, `658ead8b704909e4` |

The option `raise_by_card_state` and its tests stay in the code, off by default, so v2 can still be rebuilt from its record. `candidates.py` now checks its "v2" variant against the frozen v2 record (not "current"), so it stays reproducible. All 210 fast tests pass, and `freeze_final.py --check` reports v1, v2 and v3 intact.

**Composite not yet measured.** v3 was never played as a whole against v1, and its components were selected on seeds 9600+, which biases any estimate on those seeds upward. `candidates.py confirm` plays v3 against v1 on fresh seeds (9700+), with a confirmation rule fixed in its docstring before the run:
- If v3 shows a significant loss on a set or on one opponent, `final` reverts to v1.
- If it shows no significant gain and no significant loss, v3 stays and the report says the gain did not replicate.

### 7.5 Predictions for the v3 runs (written 2026-12-11, before the confirm and official runs)

The full adversarial run on v3 was started before this section was written; its predictions are §6.3's (written for v2, which differs from v3 only by the component measured as null). The sharper adversarial rows below use §7.1's results. They were written before any of that run's output was opened, but after the run started.

80% intervals.

| Run | Quantity | Prediction | Reasoning |
|---|---|---|---|
| `candidates.py confirm` (seeds 9700+) | v3 − v1, baselines pooled | +40 to +100 | cap-calibrated +46 and raise-eps +34 on 9600+; small shrinkage, since both cleared the rule by a wide margin |
| | v3 − v1, adversarial pooled | +100 to +250 | v2 +194, minus raise-state's +3 |
| | vs random | +400 to +700 | the cap's 64% → 0.4% binding |
| | vs maniac / mirror | +150 to +400 / +100 to +500 | raise-eps |
| | vs made_hand | within ±60 | value raiser |
| | confirmation rule | passes all three conditions | |
| `adversarial.py` win table (v3, seeds 7000+, vs. v1's archived table) | switch_bid | +2000 to +2600 (v1 +1714) | |
| | switch_bet | +2700 to +3100 (v1 +2626) | raise-eps +245 |
| | mirror | +1600 to +1900 (v1 +1432) | raise-eps +387 |
| | switch_all | +3250 to +3650 (v1 +3203) | |
| | counter_cbet | +330 to +480 (v1 +358) | |
| | sniper / pusher / exp3_meta | within ±100 of v1 (+9 / +190 / +634) | |
| `official_benchmark.py` (20 non-duplicate matches per bot) | final (v3) vs. GTO Wizard | +550 to +850 | GTO Wizard's raises are mostly value, so ε̂ stays near its prior; the cap should rarely bind against a static bidder |
| | final-v1, same run | +550 to +770 (archived +658 [+557, +759]) | same bot, fresh deals |
| | v3 − v1 in that run | CI includes 0 | Non-duplicate matches: the CI half-width on a difference of two 20-match means is about ±140, larger than any expected effect |
| | A0 | 0 to +220 (archived +107) | |
| | timeouts | 0 for every bot | |

### 7.6 Results of the v3 runs (2026-12-11)

#### Confirmation on fresh seeds (`candidates.py confirm`, 19 min)

10 duplicate 1000-hand matches per opponent on seeds 9700+, which no earlier experiment used; v3 − v1 paired by seed. Full tables: `results/candidates_confirm.md`; per-seed scores: `results/candidates/confirm_scores.csv`.

| | v3 − v1, bb/100 | Prediction (§7.5) | |
|---|---|---|---|
| Baselines, pooled | **+62 [+44, +80]** | +40 to +100 | hit |
| Adversarial, pooled | **+162 [+106, +218]** | +100 to +250 | hit |
| vs random | +554 [+416, +691] | +400 to +700 | hit |
| vs maniac | +167 [+60, +274] | +150 to +400 | hit |
| vs mirror | +303 [+163, +443] | +100 to +500 | hit |
| vs made_hand | +23 [−25, +72] | within ±60 | hit |
| Confirmation rule | passes all three conditions | passes | hit |

- **The gain replicates.** Both pooled estimates are smaller than v2's on the selection seeds (+82 / +194), which is the direction selection bias predicts, and both CIs stay well above 0.
- **Also significant:** switch_bid +438 [+144, +732], switch_all +249 [+92, +405], switch_bet +143 [+18, +268].
- **The only adaptive opponent leaning negative is the sniper,** at −47 [−127, +33]. On the 9600+ seeds v2 was +39 [−15, +93] against it, so I read this as noise around 0, not a loss. It is the one to watch (see below).
- **No opponent shows a significant loss.** The largest negative point estimate among baselines is fixed100, at −27 [−56, +3].

#### The adversarial experiment on v3 (`adversarial.py`, 32 min, same seeds as v1's run)

Win table, `final`'s duplicate bb/100 over 10 matches (`results/adversarial.md`). v1's numbers come from its archived run on the same seeds. Neither run stored per-match scores, so these are two estimates side by side, not a paired difference. The paired v3 − v1 comparison is the confirmation above.

| Opponent | v1 | v3 | §6.3 prediction (for v2) | §7.5 prediction |
|---|---|---|---|---|
| sniper | +9 [−67, +85] | −2 [−82, +78] | within ±150: hit | within ±100: hit |
| pusher | +190 [+104, +276] | +223 [+123, +323] | within ±150: hit | within ±100: hit |
| counter_cbet | +358 [+253, +464] | +419 [+335, +502] | +350..+550: hit | +330..+480: hit |
| switch_bet | +2626 [+2143, +3108] | +2775 [+2293, +3258] | within ±150: hit (+149) | +2700..+3100: hit |
| switch_bid | +1714 [+930, +2498] | +2065 [+1395, +2735] | +2100..+2700: miss (35 below) | +2000..+2600: hit |
| switch_all | +3203 [+2123, +4282] | +3368 [+2340, +4397] | within ±150: miss (+165) | +3250..+3650: hit |
| mirror | +1432 [+1190, +1674] | +1916 [+1792, +2040] | within ±150: miss (+484) | +1600..+1900: miss (16 above) |
| exp3_meta | +634 [+455, +812] | +763 [+602, +923] | within ±150: hit | within ±100: miss (+129) |

v3 won 75 of 80 matches (v1: 74 of 80), with no illegal actions on either side. The §6.3 misses come from not anticipating raise-eps's gain against the mirror and the switchers. The §7.5 misses are small.

The other sections, compared with v1's archived run:
- **Raise defense against counter_cbet.**
  - The fold rate in the spot fell from 0.485 [0.454, 0.516] to 0.415 [0.381, 0.450], and the spot's contribution rose from +25 to +51 bb/100 (not significant).
  - The drift is smaller but not gone: 0.37 at the start, a peak of 0.48 around hands 701–900, 0.38 at the end. v1 went from 0.40 to 0.56.
- **Push dynamics.** Rerun after a fix, described below.
  - With the calibrated cap: +251 [+151, +351] against the pusher, cap bound on 28.5% of auctions.
  - With the cap off: +216 [+143, +290].
  - v1's pair was +227 / +215. The cap still has no significant value against the bot built to test it.
- **Ablation.** The step gains are paired within the run.
  - A5 (anti-push + noise) is +3 [−39, +46], where v1 had −103 [−160, −46]: the calibrated cap removed A5's cost.
  - A3 (betting by who won the card) is again negative, at −45 [−69, −20] (v1 −27).
  - A7 (change detection) fell to +12 [−10, +34] (v1 +43).
  - Under v3 the ladder rows carry the contamination option, A0 included (see the fixes below), so its absolute levels can't be compared row by row with v1's.
- **Change detection.** Detection rates and delays are within a few points of v1's. switch_bid's regimes are still never detected.
- **Mirror feedback.** Bids are more persistent: the mirror's lag-1 autocorrelation rose from 0.47 to 0.65, and the ratio of its periodogram peak to median from 71 to 164, at a similar period of about 104 auctions. `final` still wins +1916 against it.
- **EXP3.**
  - Single matches: +787 [+686, +889] (v1 +638).
  - Persistent 25-match series: `final`'s score falls by 28.7 [18.5, 38.8] bb/100 per match (v1 21.8), from +1322 to +210 (v1 +938 to +170).
  - EXP3 ends on the same mix as against v1, with sniper weight 0.46 (v1 0.47).
- **Bid predictability.** The sniper still can't predict `final`'s bids (R² −0.072). The binned variant is +71 [+17, +125] against the sniper in this section, versus −56 for `final`.

**Two reporting problems found and fixed in `experiments/adversarial.py`:**
- **The push section's cap-off row.** `final-nocap` turned the cap off by setting ρ₀ = 1, which only works in v1's ρ mode. Under v3's calibrated mode it changed nothing: both rows bound on 28% of auctions, so the first v3 run compared `final` with itself. It now sets `anti_push_mode="off"`, which disables the cap in every mode (equivalent to ρ₀ = 1 in v1's mode, so v1's archived numbers stay comparable). The push section was rerun alone; the other sections are untouched.
- **The ablation's description.** Its header said "tuned parameters", but the rows use the frozen record's parameters, design options included, as `row_spec` always did. The text now says so.

#### The official benchmark against GTO Wizard (`official_benchmark.py report --bots final final-v1 A0`, 13 min)

20 fresh 1000-hand matches per bot on the official engine with the clock enforced (`results/official_report.md`). These matches are not duplicate: each bot gets its own deals.

| Bot | bb/100 vs. GTO Wizard | All-in adjusted | Matches won | Timeouts | §7.5 prediction |
|---|---|---|---|---|---|
| final (v3) | +577 [+468, +686] | +597 [+532, +662] | 20/20 | 0 | +550 to +850: hit |
| final-v1, same run | +669 [+597, +741] | +676 [+601, +750] | 20/20 | 0 | +550 to +770: hit |
| A0 | +0 [−118, +118] | +1 [−115, +118] | 11/20 | 0 | 0 to +220: hit, at the edge |

**v3 − v1: −92 [−219, +36] bb/100** (Welch; all-in adjusted −79 [−175, +17]). The CI includes 0, as predicted. v1's archived run was +658 [+557, +759], so its result reproduced.

**Where the gap sits** (`decompose_official.py`, `results/official_report_decomposition.md`).
- In "we won the card, showdown": v3 +88 bb/100 over 2751 hands, v1 +168 over 2647. That is −80, nearly the whole gap.
- "We won the card, we folded" moved slightly in v3's favour: −110 against −117.

**Paired replay: the gap is not in v3's decisions** (`experiments/paired_replay_official.py`, new; `results/official_report_paired_replay.md`).
- **Method.** All 40 logs of both bots were replayed through both bots, with the logged actions applied, so the two face identical spots. Each spot is scored on true equity against GTO Wizard's actual cards. All 80,000 replayed hands reproduce their logged chip results.
- **Unopened spots after winning the card (43,543).** The same choice on 96.3%. The bet rate is 0.899 against 0.902, and the equity estimate's bias is +0.017 against +0.015. Where they differ, the moves cancel (pot → ⅔ pot 314 times, ⅔ pot → pot 290).
- **Spots facing a bet after winning the card (2,181).** The same fold/continue choice on 95.4%. v3 continues on 74 spots where v1 folds, and v1 on 26 where v3 folds; those spots sit at break-even (true equity 0.33 against pot odds 0.335). The net immediate value of v3's choices is **−0.1 [−2.0, +1.7] bb/100**. The equity bias in these spots improves from −0.073 to −0.060.
- **Auctions (32,734).** The calibrated cap binds on 0.2% (v1: 0%). The mean bid is 35.4 for both, and the share of auctions that would win the card is 95.3% against 95.4%.
- **The deals differed.** v3's flop hands after winning the card were weaker: 34.0% high card against 32.8%, and 2.9% straights or better against 3.4% (`results/official_report_diagnostics.md`). Its flop betting behaved the same: GTO Wizard folded 61% against both, and our equity when called was 0.478 against 0.476.
- **Limit.** The replay scores each choice by its immediate check-down value. It can't show how a different choice would have changed later streets. With 95–96% identical choices, that effect is bounded by the few spots that differ.

**Conclusion.** Against GTO Wizard, v3 plays essentially the same game as v1. GTO Wizard bids consistently, so the calibrated cap almost never binds. Its aggression is value-ordered, so ε̂ stays small and the contamination barely moves the estimate. The −92 is consistent with deal variance in non-duplicate matches: per-match SDs are 154–233 bb/100, so the SE of a difference of two 20-match means is about 62. v3 stays.

#### What remains weak in v3

1. **The sniper.** `final` is still break-even against a bidder who bids a sensible price for the card: −2 here, −47 [−127, +33] on fresh seeds. EXP3's persistent series converges on the sniper (weight 0.46), so a learning opponent finds this matchup. Bid binning helps against the sniper (+71 here; +107 in §3) but cost −186 against made_hand in §4.5. The IBR experiment (`experiments/ibr.py`, not yet run) tests the card-valuation side.
2. **The anti-push cap's value is unmeasured.** No opponent, the pusher included, shows a significant benefit from it, and it binds on 47–61% of auctions against the sniper and the mirror. Turning it off would pass the same rule (§7.1). It is kept only as insurance against a pusher stronger than ours.
3. **The equity estimate after a raise is still biased low,** by 0.12–0.13 against counter_cbet. ε̂ is learned only from showdowns, which under-sample exploration raises (§7.2).
4. **The A3 step (betting by who won the card)** is negative against adaptive opponents in both runs (−27 and −45).

### 7.7 Where `final` stands (v3, 2026-12-11)

| Benchmark | v3 | v1 | v3 − v1 |
|---|---|---|---|
| Local baselines (12 bots), fresh seeds 9700+ | | | **+62 [+44, +80]**, paired |
| Adaptive bots (8), fresh seeds 9700+ | | | **+162 [+106, +218]**, paired |
| Adaptive bots, win table (seeds 7000+) | −2 to +3368 per bot; 75/80 matches won | 74/80 | per bot in §7.6 |
| GTO Wizard, official engine | **+577 [+468, +686]**, 20/20 won | +669 [+597, +741], 20/20 | −92 [−219, +36], unpaired; decisions paired on the same spots: −0.1 [−2.0, +1.7] |

The submitted bot is v3 (`results/frozen/final_v3.json`). Prediction scoring across all v3 runs:
- confirm: 7 of 7 rows hit;
- adversarial: 6 of 8 hit (§7.5), 5 of 8 for the older §6.3 rows;
- official: 5 of 5 hit.

Not yet done:
- `experiments/ibr.py`;
- the README section "Against opponents that adapt";
- the 4 failing slow acceptance tests for the adaptive opponents (§4.7);
- the open weaknesses listed above.

## 8. Finishing the open items (2026-12-11)

### 8.1 Predictions for `experiments/ibr.py` (written before the run)

Setup: grid μ ∈ {1.8, 4.2, 7.5, 14.0} × λ_max ∈ {0.4, 0.8}, 5 iterations, 4 duplicate 1,000-hand matches per cell, rows at ladder step A7. final_0 is v3 without its time manager (μ 4.2, λ_max 0.8, v3's design options). Before this run, `ibr.py` built final_0 from the tuned values only, which is v1; it now adds `FINAL_DESIGN`.

| Quantity | Prediction | Reasoning |
|---|---|---|
| challenger_1's μ | ≤ 4.2 | §3–§4: the bot that troubles `final` is one that bids a sensible price for the card, i.e. values it less |
| challenger_1's edge over final_0 | +0 to +150 bb/100 | The edge is the best of 8 cells, one of which is final_0 itself, so it is biased upward by selection; with 4 matches per cell a cell's SE is roughly 40–60 |
| final_k's μ (k ≥ 1) | 7.5 or 14.0 every iteration | tune.py on TRAIN chose μ = 14 (tuned_params.json `train_best_mu`); TRAIN dominates the objective (6 of 7–11 opponents) |
| Shape | μ does not converge: final stays high, challengers stay at or below 4.2, and the edge stays > 0 | rock-paper-scissors between card valuations |
| λ_max | no consistent direction | §3: λ barely changes results |

What would change `final`: nothing directly. IBR picks parameters on TRAIN + challengers, while `final`'s μ = 4.2 was chosen against GTO Wizard. A challenger edge well above the selection bias would mark the exploitability that should be tested on the official engine.

### 8.2 The four failing slow tests: diagnosis and revised controls

All four failures come from the test design, not from bugs in the adversaries. In three of them, the comparison bot TDD §10 named differs from the adversary in more than the feature being tested, so the comparison measures something else. In the fourth, EXP3's reward scale hides the difference between its experts. Each fix compares the adversary with *itself, with that one feature switched off*, and is recorded in TDD Appendix A. No adversary was changed, so every result in §3–§7 still stands. Measurements are duplicate 1,000-hand matches, 8 seeds unless stated, ± a 95% t half-width.

| Test | Why the first version failed | What was measured | Revised test (passes) |
|---|---|---|---|
| Sniper vs. `bid0.5pot` | The auction is second-price (RULES.md: the winner pays the loser's bid). `made_hand` bids at least 0.7× pot, so it already buys every card at 0.5× pot, the lowest price possible. A sniper can only beat it by declining cards | sniper − `made_hand` −149 ± 47; at μ 4.2 +16 ± 13, at μ 7.5 +10 ± 8. **sniper − its no-prediction version: +129 ± 36** | Sniper beats itself without the bid model; R² > 0.95 unchanged |
| Pusher raises A0's price | Against `made_hand`, A0 wins about 7 of 628 auctions, only where the opponent bid just under A0's bid; the ratio measures that selection | A0's price / b* against the pusher 0.36; against the same pusher with pushing off 0.005 (p ≈ 10⁻⁹, all 8 seeds) | Control is the pusher with pushing off |
| Counter-c-bet vs. `nit` | `nit` bets only two pair or better and re-raises them: there is no fold equity to find | 16 seeds. Against `nit`: raising costs −71 ± 16 (74 value + 27 exploration raises per match, **0 bluffs**: the learner correctly never bluffs `nit`). Against `cbet_fold`: **raising earns +259 ± 64** over its no-raise version. (A comparison with `made_hand` showed +5 ± 96, because counter_cbet also bids differently) | bb/100 half moved to `cbet_fold`, against the no-raise version |
| EXP3 concentrates vs. `check_call` | Reward per block = clip((chips/hand + M)/2M, 0, 1), M = 20. Against `check_call` every expert wins more than 20 chips a hand | 48–81% of blocks clip at 1; the four `made_hand`-betting experts and `maniac` average 0.92–0.94, although `maniac` wins twice as much (+2680 vs. +1331 bb/100). Unclipped (M = 400) they differ by 0.03 per block, too little for 40 blocks. With M = 60 over a 20-match series that keeps its weights: share 0.686 (`maniac` 0.555) | The criterion as written is a strict expected failure. A new test checks the learning loop with M = 60 over 20 matches |

**What this changes in how to read `final`'s results:**
- **Sniper, pusher, counter_cbet:** each adversary's mechanism is now shown to work (+129, 0.005 → 0.36, +259). So `final`'s break-even against the sniper and its +419 against counter_cbet are results against working exploiters.
- **exp3_meta is weaker than designed.** Against `final`, 50% of its blocks clip (32.5% at reward 0, 17.5% at 1; 4 matches), so it learns from compressed rewards, and `final`'s +763 against it probably overstates `final`'s robustness to a learning opponent. TDD §11 step 4 is the remedy: add a fresh variant (`exp3_meta` with M = 60) to ADVERSARIAL and report on it. That isn't done here, because it would change the adversarial set the v1 → v3 comparison was made on.

The slow suite's final status is in §8.5.

### 8.3 Iterated best response (`experiments/ibr.py`, 68 min, seeds 9100+)

Grid μ ∈ {1.8, 4.2, 7.5, 14} × λ_max ∈ {0.4, 0.8}; 5 iterations; 4 duplicate 1,000-hand matches per cell; final_0 = v3's design without the time manager. `edge` is challenger_k's bb/100 against final_(k−1).

| k | challenger (μ, λ_max) | edge vs final_(k−1) | final_k (μ, λ_max) |
|---|---|---|---|
| 1 | 4.2, 0.4 | +17 | 14, 0.8 |
| 2 | 4.2, 0.4 | +307 | 14, 0.8 |
| 3 | 7.5, 0.4 | +351 | 7.5, 0.4 |
| 4 | 4.2, 0.8 | +88 | 7.5, 0.4 |
| 5 | 4.2, 0.4 | +95 | 14, 0.8 |

**Reading it.**
- **final_0 (μ 4.2, the submitted setting) is not exploitable in this grid.** The best challenger against it is μ 4.2, i.e. `final` itself with λ_max 0.4; +17 is selection noise (best of 8 cells at about ±40–60 each).
- **High μ is exploitable.** The μ = 14 and μ = 7.5 versions that IBR picks for `final` lose +88 to +351 to a μ 4.2 challenger. Overbidding for the card is the weakness, which agrees with §3: the bidders that punish `final` are the ones that bid sensibly.
- **No convergence.** `final_k` is 14, 14, 7.5, 7.5, 14: the rock-paper-scissors cycle, as predicted. μ 14 is chosen because TRAIN dominates the objective (it is where tune.py's `train_best_mu` came from); each time a μ 4.2 challenger is added to the opponents, it moves toward 7.5, and then back.
- **λ_max** shows no consistent direction (0.8, 0.8, 0.4, 0.4, 0.8), as §3 found.

**Prediction scoring (hash `results/frozen/ibr_predictions.sha256`):** challenger_1 μ ≤ 4.2 ✓ (4.2); its edge in 0 to +150 ✓ (+17); final_k μ ∈ {7.5, 14} every iteration ✓; no convergence ✓; no consistent λ ✓. 5 of 5.

**What it changes:** nothing in `final`. μ = 4.2 stays; it was chosen against GTO Wizard (+600 vs +515 at μ 14, §official tuning) and IBR independently shows higher μ is the exploitable direction. Limit: IBR searches only μ and λ_max, with 4 matches a cell, and the sniper-style challenger is not in the grid, so it cannot find an exploit beyond card valuation.

### 8.4 Why the sniper is hard to beat (read from stored data, no new runs)

From `results/adversarial/deep_auctions.csv.gz` (v1, 20 duplicate matches per cell, seeds 9300+):

- **`final`'s edge elsewhere is buying cards from underbidders.** `made_hand` bids a median 1.25× the pot (copied from GTO Wizard's bid quartiles), and `final` wins 95% of the cards at half its break-even. The sniper bids a median 2.17× the pot, so `final` wins 57% of the cards and pays 2.2× the pot.
- **Contested auctions run slightly negative.** Per auction, `final` makes −2.6 chips on cards it wins (14,620) and −4.2 on cards it loses (9,405). The "ties" (+74, 1,392) are preflop all-ins with both bids forced to 0 (§5.1), so they belong to betting, not the auction. Hands without an auction are worth −9 bb/100 against both opponents (§3.3.1), so there is no betting edge to fall back on.
- **Cheap cards are adverse selection, but rare.** Cards won with the sniper's bid ≤ 1× the pot lose −42 (n = 116) and −16 (n = 791) chips per auction, consistent with the sniper bidding low when its hand gains little from the card. That is 6% of the cards `final` wins; the bulk, at 1.5–3× the pot, run from 0 to −7.
- **The sniper is not a strong bot in general.** At μ = 1.8 it ties `made_hand` against `check_call` (+1331 each) and trails it against `bid0.5pot` (+1722 vs. +1871; §8.2 measurements). It is hard for `final` because it lacks the flaw `final` exploits, not because it is strong.
- **Unreconciled.** The sniper's median bid of 2.17× the pot is about twice what its stated rule gives: μ·b* with μ = 1.8 and the median Δ = 0.353 against a random hand (TDD Appendix A) is about 1× the pot. The stored data have `final`'s Δ, not the sniper's, so this can't be checked without a run. It doesn't change any result for `final`, which was measured against the sniper as built.
- **No external record exists.** The sniper is this project's own test opponent (TDD §4). The closest public reference, GTO Wizard's 2024 README, bids its equity-based value times a constant 1.8 "in all spots" with no opponent model; the sniper's μ = 1.8 is that multiplier.

**Decision: not pursued for now.** `final` is break-even against the sniper, not losing (−2 [−82, +78]; −47 [−127, +33] on fresh seeds). Both levers tried trade the gain away elsewhere (binning +107 against the sniper, −186 against `made_hand`). The untested lever, reading the sniper's bid as information about its hand, needs a signal other than the showdown calibration, which reads R² ≈ −2.7 even against the sniper.

### 8.5 Status

- **Tests:** 210 fast and 15 slow. The full suite gives 224 passed and 1 expected failure (the EXP3 criterion as first written, §8.2).
- **Freeze:** `final` matches `results/frozen/final_v3.json`.
- **Not done:** a fresh `exp3_meta` variant with M = 60 in ADVERSARIAL (§8.2). It would change the set v1 and v3 were compared on, so it needs its own before/after run.

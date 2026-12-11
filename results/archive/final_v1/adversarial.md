# Against opponents that adapt (docs/adaptive-opponents-tdd.md)

`final` frozen 2026-12-11T02:43:51+00:00 (code digest `1723a1e74df8e056`, git 3b8bc4f + uncommitted changes; A8, lead lock off, mu = 4.2, kappa_a = 0.5; results/frozen_final.json) against opponents that learn during the match. Duplicate deals; one duplicate match = one observation; 95% Student-t CIs across matches. The ADVERSARIAL set is never used for tuning. Predictions made before this run: docs/adversarial-evaluation.md.

## Win table

final's duplicate bb/100 against each adaptive bot (10 duplicate 1000-hand matches each, seeds 7000+). The second column uses hands 501-1000 only, where adaptation should show.

| opponent     | bb/100, hands 1-1000   | bb/100, hands 501-1000   | matches won by final   |   final_illegal |   adv_illegal |   adv_max_clock_s |
|:-------------|:-----------------------|:-------------------------|:-----------------------|----------------:|--------------:|------------------:|
| sniper       | +9 [-67, +85]          | +14 [-125, +154]         | 4/10                   |               0 |             0 |              0.25 |
| pusher       | +190 [+104, +276]      | +182 [+60, +304]         | 10/10                  |               0 |             0 |              0.24 |
| counter_cbet | +358 [+253, +464]      | +327 [+144, +510]        | 10/10                  |               0 |             0 |              0.23 |
| switch_bet   | +2626 [+2143, +3108]   | +3298 [+2896, +3699]     | 10/10                  |               0 |             0 |              0.09 |
| switch_bid   | +1714 [+930, +2498]    | +1606 [+707, +2504]      | 10/10                  |               0 |             0 |              0.09 |
| switch_all   | +3203 [+2123, +4282]   | +3543 [+2478, +4607]     | 10/10                  |               0 |             0 |              0.23 |
| mirror       | +1432 [+1190, +1674]   | +1391 [+1178, +1604]     | 10/10                  |               0 |             0 |              0.35 |
| exp3_meta    | +634 [+455, +812]      | +556 [+288, +824]        | 10/10                  |               0 |             0 |              0.29 |


## Ablation against adaptive bots

The A0-A8 ladder (tuned parameters) against the ADVERSARIAL set, 10 duplicate matches per row x opponent (seeds 7100+). Step gain = this row minus the previous one (A8-nolock: minus A7), paired by seed: which components hold up when the opponent adapts.

|           | component                     | vs ADVERSARIAL       | step gain (paired)   |
|:----------|:------------------------------|:---------------------|:---------------------|
| A0        | A0 equity + pot odds + b*     | +994 [+829, +1158]   |                      |
| A1        | A1 + auction bonus (preflop)  | +984 [+821, +1147]   | -9 [-41, +22]        |
| A2        | A2 + range update on bid      | +982 [+826, +1138]   | -2 [-21, +17]        |
| A3        | A3 + who-won-the-card betting | +956 [+796, +1115]   | -27 [-47, -6]        |
| A4        | A4 + best-response bid        | +1250 [+1080, +1420] | +294 [+240, +347]    |
| A5        | A5 + anti-push + noise        | +1147 [+994, +1299]  | -103 [-160, -46]     |
| A6        | A6 + safe exploits            | +1147 [+992, +1301]  | +0 [-7, +8]          |
| A7        | A7 + change detection         | +1190 [+1036, +1343] | +43 [+28, +58]       |
| A8        | A8 + time manager + lead lock | +18 [+8, +29]        | -1171 [-1321, -1021] |
| A8-nolock | A8 without lead lock          | +1189 [+1026, +1353] | -0 [-36, +36]        |

Per opponent (bb/100):

| a         |   sniper |   pusher |   counter_cbet |   switch_bet |   switch_bid |   switch_all |   mirror |   exp3_meta |
|:----------|---------:|---------:|---------------:|-------------:|-------------:|-------------:|---------:|------------:|
| A0        |        8 |      313 |            454 |         1583 |          134 |         3241 |     1561 |         655 |
| A1        |      -14 |      316 |            470 |         1566 |          124 |         3214 |     1564 |         634 |
| A2        |      -24 |      269 |            497 |         1572 |           98 |         3194 |     1631 |         622 |
| A3        |      -30 |      186 |            399 |         1575 |          110 |         3206 |     1578 |         622 |
| A4        |      -47 |      182 |            399 |         1696 |         1865 |         3869 |     1442 |         592 |
| A5        |      -44 |      237 |            377 |         1663 |         1145 |         3741 |     1473 |         580 |
| A6        |      -51 |      248 |            377 |         1660 |         1155 |         3732 |     1473 |         580 |
| A7        |      -51 |      248 |            376 |         1870 |         1157 |         3828 |     1492 |         597 |
| A8        |      -91 |       17 |             26 |           37 |           27 |           43 |       66 |          23 |
| A8-nolock |      -25 |      207 |            397 |         1821 |         1128 |         3821 |     1588 |         580 |


## Bid predictability

The sniper's out-of-sample R^2 of log(1 + final's bid) from public features (prequential: each prediction is made before the bid is seen; scored after its 30-hand warm-up). `R^2` is against the variance of the scored bids; `vs marginal` is against an exponentially weighted running mean, i.e. a model that ignores the features. R^2 near 0 means the sniper can't beat a marginal model (TDD §4).

| final_variant     | sniper_r2               | sniper_r2_vs_marginal   | final_bb100     |
|:------------------|:------------------------|:------------------------|:----------------|
| final             | -0.087 [-0.107, -0.067] | -0.078 [-0.097, -0.060] | -65 [-124, -6]  |
| final-eta0        | -0.088 [-0.107, -0.068] | -0.080 [-0.098, -0.062] | -33 [-110, +45] |
| final-binned      | -0.071 [-0.096, -0.046] | -0.062 [-0.087, -0.037] | +52 [-11, +115] |
| final-binned-eta0 | -0.087 [-0.111, -0.062] | -0.077 [-0.102, -0.053] | +46 [-16, +108] |


## Push dynamics

b* here is final's own break-even bid including its implied-odds multiplier (mu b*, the quantity its anti-push cap compares with). Price = the opponent's bid when final wins the card. rho = share of final's last 50 won auctions priced above b*; the cap (bid <= b*) triggers when rho > 0.3. `final-nocap` sets rho_0 = 1, so the cap never triggers. made_hand is the non-adaptive reference.

| final       | opponent   | price_over_bstar   |   share_priced_above_bstar |   share_capped |   final_won_card |   pusher_push_share | final_bb100       |
|:------------|:-----------|:-------------------|---------------------------:|---------------:|-----------------:|--------------------:|:------------------|
| final       | pusher     | 0.88 [0.85, 0.90]  |                      0.268 |          0.354 |            0.755 |               0.464 | +227 [+135, +319] |
| final       | made_hand  | 0.66 [0.52, 0.79]  |                      0.056 |          0     |            0.943 |                     | +324 [+231, +417] |
| final-nocap | pusher     | 1.15 [0.95, 1.36]  |                      0.376 |          0     |            0.805 |               0.464 | +215 [+136, +295] |
| final-nocap | made_hand  | 0.66 [0.52, 0.79]  |                      0.056 |          0     |            0.943 |                     | +314 [+231, +397] |


## Defense against raises

final vs. counter_cbet (10 duplicate matches). Spot = final won the card, bet, and counter_cbet raised over the bet (its own trace: the raise actually sent and final's next action).

- final's bb/100 overall: +372 [+269, +476]
- share of hands in the spot: 0.093
- final's fold rate in the spot, per half-match: 0.485 [0.454, 0.516]
- the spot's contribution to final's bb/100 (chips in spot hands / all hands): +25 [-16, +66]
- counter_cbet's raises by reason: {'explore': 1119, 'value': 627, 'bluff': 131}

final's fold rate in the spot by hand:

| hands    |   raises |   fold_rate |
|:---------|---------:|------------:|
| 1-100    |      244 |       0.402 |
| 101-200  |      216 |       0.435 |
| 201-300  |      162 |       0.451 |
| 301-400  |      157 |       0.49  |
| 401-500  |      174 |       0.511 |
| 501-600  |      181 |       0.519 |
| 601-700  |      178 |       0.461 |
| 701-800  |      175 |       0.549 |
| 801-900  |      194 |       0.557 |
| 901-1000 |      174 |       0.511 |


## Change detection

Switch times are the switcher's ground truth (identical in both seats and for every row: the schedule is drawn from the match stream). Detection = the first trigger within 150 hands after a switch; delay = trigger hand - switch hand + 1; a false alarm is a trigger not within 150 hands after any switch. A7-soft multiplies lambda by 0.75 on a trigger instead of 0.5. Each half of a duplicate match is a separate A7 instance facing the same switches; shares and delays pool both halves of every match.

| opponent        | row     |   switches_per_match |   detected_share |   missed_share |   median_delay | iqr     |   false_alarms_per_1000 |
|:----------------|:--------|---------------------:|-----------------:|---------------:|---------------:|:--------|------------------------:|
| switch_bet      | A7      |                  8.6 |            0.674 |          0.326 |           30.5 | 18-58   |                    0.05 |
| switch_bet      | A7-soft |                  8.6 |            0.674 |          0.326 |           30.5 | 18-58   |                    0.05 |
| switch_bid      | A7      |                  8.6 |            0     |          1     |          nan   | nan-nan |                    0    |
| switch_bid      | A7-soft |                  8.6 |            0     |          1     |          nan   | nan-nan |                    0    |
| switch_all      | A7      |                  8.6 |            0.558 |          0.442 |           37.5 | 19-74   |                    0.1  |
| switch_all      | A7-soft |                  8.6 |            0.558 |          0.442 |           37.5 | 19-78   |                    0.1  |
| switch_bet_h250 | A7      |                  3.4 |            0.662 |          0.338 |           18   | 12-27   |                    0    |
| switch_bet_h250 | A7-soft |                  3.4 |            0.662 |          0.338 |           18   | 12-27   |                    0    |
| switch_bid_h250 | A7      |                  3.4 |            0.015 |          0.985 |          133   | 133-133 |                    0    |
| switch_bid_h250 | A7-soft |                  3.4 |            0.015 |          0.985 |          133   | 133-133 |                    0    |
| switch_all_h250 | A7      |                  3.4 |            0.529 |          0.471 |           17.5 | 11-33   |                    0    |
| switch_all_h250 | A7-soft |                  3.4 |            0.529 |          0.471 |           17.5 | 11-33   |                    0    |

Cost: duplicate bb/100 in the 100 hands after each switch, row minus A6, paired by seed (same decks, same switch times), averaged over a match's switches; CI across matches.

| opponent        | comparison   | bb100_after_switch   |   matches |
|:----------------|:-------------|:---------------------|----------:|
| switch_bet      | A7 - A6      | +11 [-116, +138]     |        10 |
| switch_bet      | A7-soft - A6 | +11 [-116, +138]     |        10 |
| switch_bid      | A7 - A6      | +0 [+0, +0]          |        10 |
| switch_bid      | A7-soft - A6 | +0 [+0, +0]          |        10 |
| switch_all      | A7 - A6      | +64 [-5, +132]       |        10 |
| switch_all      | A7-soft - A6 | +61 [-20, +141]      |        10 |
| switch_bet_h250 | A7 - A6      | +49 [-323, +422]     |        10 |
| switch_bet_h250 | A7-soft - A6 | +49 [-323, +422]     |        10 |
| switch_bid_h250 | A7 - A6      | +3 [-3, +9]          |        10 |
| switch_bid_h250 | A7-soft - A6 | +3 [-3, +9]          |        10 |
| switch_all_h250 | A7 - A6      | +121 [-28, +270]     |        10 |
| switch_all_h250 | A7-soft - A6 | +122 [-27, +271]     |        10 |


## Feedback (mirror)

Autocorrelation of each bot's bid / pot over the auctions of a match (mean over 20 half-matches, about 594 auctions each). White-noise band for the mean ACF: +-0.018 [Canonical: Bartlett, 1.96 / sqrt(n)]. A significantly negative lag-k value, or a periodogram peak far above the median, would mean the two models chase each other in a cycle.

| bot    |   acf_lag1 |   acf_lag5 | significantly_negative_lags              |   median_peak_period_auctions |   median_peak_over_median_power |
|:-------|-----------:|-----------:|:-----------------------------------------|------------------------------:|--------------------------------:|
| final  |      0.333 |      0.188 | [17, 18, 19, 20, 21, 22, 23, 24, 25, 26] |                          76.4 |                            29   |
| mirror |      0.467 |      0.366 | [25, 26, 27, 28, 29, 30, 31, 32, 33, 34] |                         115.5 |                            71.1 |

final's lambda after hand 100: mean within-match SD 0.030; lag-1 ACF 0.632.


## EXP3 meta-bot

Single matches (10 duplicate): final's bb/100 +638 [+550, +726]. Mean expert probabilities at the last block: made_hand 0.20, maniac 0.12, sniper 0.23, pusher 0.20, counter_cbet 0.24.

Series: 8 independent series of 25 matches each with persist=True (weights carried over, gamma from Cor. 3.2 with g = 40 x 25). If EXP3 learns across matches, final's bb/100 trends down over the series.

- final's bb/100 in match 1: +938 [+525, +1351]; in match 25: +170 [-48, +389]
- slope of final's bb/100 per match (OLS per series, CI across series): -21.8 [-32.8, -10.8]
- mean expert probabilities after the last match: made_hand 0.19, maniac 0.02, sniper 0.47, pusher 0.20, counter_cbet 0.13


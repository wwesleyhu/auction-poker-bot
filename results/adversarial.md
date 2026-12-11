# Against opponents that adapt (docs/adaptive-opponents-tdd.md)

`final` v3 frozen 2026-12-11T08:26:09+00:00 (code digest `6618366a84ab4f03`, git 3b8bc4f + uncommitted changes; A8, lead lock off, mu = 4.2, kappa_a = 0.5; results/frozen_final.json) against opponents that learn during the match. Duplicate deals; one duplicate match = one observation; 95% Student-t CIs across matches. The ADVERSARIAL set is never used for tuning. Predictions made before this run: docs/adversarial-evaluation.md.

## Win table

final's duplicate bb/100 against each adaptive bot (10 duplicate 1000-hand matches each, seeds 7000+). The second column uses hands 501-1000 only, where adaptation should show.

| opponent     | bb/100, hands 1-1000   | bb/100, hands 501-1000   | matches won by final   |   final_illegal |   adv_illegal |   adv_max_clock_s |
|:-------------|:-----------------------|:-------------------------|:-----------------------|----------------:|--------------:|------------------:|
| sniper       | -2 [-82, +78]          | +1 [-142, +144]          | 6/10                   |               0 |             0 |              0.25 |
| pusher       | +223 [+123, +323]      | +265 [+97, +433]         | 9/10                   |               0 |             0 |              0.25 |
| counter_cbet | +419 [+335, +502]      | +412 [+268, +556]        | 10/10                  |               0 |             0 |              0.25 |
| switch_bet   | +2775 [+2293, +3258]   | +3514 [+3085, +3942]     | 10/10                  |               0 |             0 |              0.09 |
| switch_bid   | +2065 [+1395, +2735]   | +2142 [+1425, +2858]     | 10/10                  |               0 |             0 |              0.13 |
| switch_all   | +3368 [+2340, +4397]   | +3778 [+2769, +4787]     | 10/10                  |               0 |             0 |              0.25 |
| mirror       | +1916 [+1792, +2040]   | +1847 [+1688, +2007]     | 10/10                  |               0 |             0 |              0.37 |
| exp3_meta    | +763 [+602, +923]      | +611 [+301, +921]        | 10/10                  |               0 |             0 |              0.32 |


## Ablation against adaptive bots

The A0-A8 ladder (tuned parameters) against the ADVERSARIAL set, 10 duplicate matches per row x opponent (seeds 7100+). Step gain = this row minus the previous one (A8-nolock: minus A7), paired by seed: which components hold up when the opponent adapts.

|           | component                     | vs ADVERSARIAL       | step gain (paired)   |
|:----------|:------------------------------|:---------------------|:---------------------|
| A0        | A0 equity + pot odds + b*     | +1173 [+999, +1346]  |                      |
| A1        | A1 + auction bonus (preflop)  | +1157 [+976, +1338]  | -16 [-41, +9]        |
| A2        | A2 + range update on bid      | +1152 [+982, +1323]  | -5 [-26, +17]        |
| A3        | A3 + who-won-the-card betting | +1108 [+927, +1288]  | -45 [-69, -20]       |
| A4        | A4 + best-response bid        | +1369 [+1208, +1530] | +261 [+197, +326]    |
| A5        | A5 + anti-push + noise        | +1372 [+1214, +1530] | +3 [-39, +46]        |
| A6        | A6 + safe exploits            | +1365 [+1205, +1524] | -8 [-15, -0]         |
| A7        | A7 + change detection         | +1377 [+1227, +1526] | +12 [-10, +34]       |
| A8        | A8 + time manager + lead lock | +21 [+10, +32]       | -1356 [-1499, -1212] |
| A8-nolock | A8 without lead lock          | +1383 [+1235, +1530] | +6 [-18, +31]        |

Per opponent (bb/100):

| a         |   sniper |   pusher |   counter_cbet |   switch_bet |   switch_bid |   switch_all |   mirror |   exp3_meta |
|:----------|---------:|---------:|---------------:|-------------:|-------------:|-------------:|---------:|------------:|
| A0        |       36 |      327 |            550 |         1913 |          170 |         3389 |     2166 |         830 |
| A1        |        5 |      304 |            527 |         1896 |          138 |         3375 |     2148 |         864 |
| A2        |       30 |      325 |            495 |         1917 |          119 |         3346 |     2164 |         824 |
| A3        |        0 |      241 |            447 |         1869 |          144 |         3327 |     2062 |         772 |
| A4        |      -58 |      199 |            443 |         2026 |         1872 |         3992 |     1724 |         753 |
| A5        |      -30 |      220 |            421 |         2021 |         1745 |         3986 |     1893 |         723 |
| A6        |      -47 |      226 |            421 |         2016 |         1731 |         3956 |     1893 |         723 |
| A7        |      -47 |      231 |            420 |         2065 |         1731 |         3986 |     1899 |         728 |
| A8        |      -57 |        1 |             25 |           37 |           28 |           42 |       66 |          26 |
| A8-nolock |        6 |      229 |            410 |         2072 |         1740 |         3983 |     1859 |         762 |


## Bid predictability

The sniper's out-of-sample R^2 of log(1 + final's bid) from public features (prequential: each prediction is made before the bid is seen; scored after its 30-hand warm-up). `R^2` is against the variance of the scored bids; `vs marginal` is against an exponentially weighted running mean, i.e. a model that ignores the features. R^2 near 0 means the sniper can't beat a marginal model (TDD §4).

| final_variant     | sniper_r2               | sniper_r2_vs_marginal   | final_bb100     |
|:------------------|:------------------------|:------------------------|:----------------|
| final             | -0.072 [-0.099, -0.045] | -0.066 [-0.093, -0.040] | -56 [-129, +18] |
| final-eta0        | -0.087 [-0.105, -0.070] | -0.081 [-0.099, -0.063] | -71 [-155, +13] |
| final-binned      | -0.070 [-0.096, -0.044] | -0.061 [-0.087, -0.035] | +71 [+17, +125] |
| final-binned-eta0 | -0.087 [-0.111, -0.063] | -0.078 [-0.102, -0.053] | +78 [+11, +145] |


## Push dynamics

b* here is final's own break-even bid including its implied-odds multiplier (mu b*, the quantity its anti-push cap compares with). Price = the opponent's bid when final wins the card. rho = share of final's last 50 won auctions priced above b* (descriptive). The cap (bid <= b*) binds on a significant calibration excess (anti_push_mode = "calibrated"; docs/adversarial-evaluation.md §5.2). `final-nocap` sets anti_push_mode = "off", so the cap never binds. made_hand is the non-adaptive reference.

| final       | opponent   | price_over_bstar   |   share_priced_above_bstar |   share_capped |   final_won_card |   pusher_push_share | final_bb100       |
|:------------|:-----------|:-------------------|---------------------------:|---------------:|-----------------:|--------------------:|:------------------|
| final       | pusher     | 0.98 [0.82, 1.14]  |                      0.286 |          0.285 |            0.766 |               0.464 | +251 [+151, +351] |
| final       | made_hand  | 0.62 [0.57, 0.68]  |                      0.056 |          0     |            0.943 |                     | +333 [+249, +417] |
| final-nocap | pusher     | 1.13 [0.99, 1.27]  |                      0.377 |          0     |            0.806 |               0.464 | +216 [+143, +290] |
| final-nocap | made_hand  | 0.62 [0.57, 0.68]  |                      0.056 |          0     |            0.943 |                     | +333 [+249, +417] |


## Defense against raises

final vs. counter_cbet (10 duplicate matches). Spot = final won the card, bet, and counter_cbet raised over the bet (its own trace: the raise actually sent and final's next action).

- final's bb/100 overall: +408 [+306, +510]
- share of hands in the spot: 0.092
- final's fold rate in the spot, per half-match: 0.415 [0.381, 0.450]
- the spot's contribution to final's bb/100 (chips in spot hands / all hands): +51 [-18, +121]
- counter_cbet's raises by reason: {'explore': 1118, 'value': 645, 'bluff': 97}

final's fold rate in the spot by hand:

| hands    |   raises |   fold_rate |
|:---------|---------:|------------:|
| 1-100    |      246 |       0.37  |
| 101-200  |      215 |       0.372 |
| 201-300  |      163 |       0.417 |
| 301-400  |      153 |       0.438 |
| 401-500  |      175 |       0.406 |
| 501-600  |      181 |       0.448 |
| 601-700  |      171 |       0.415 |
| 701-800  |      174 |       0.471 |
| 801-900  |      172 |       0.477 |
| 901-1000 |      186 |       0.376 |


## Change detection

Switch times are the switcher's ground truth (identical in both seats and for every row: the schedule is drawn from the match stream). Detection = the first trigger within 150 hands after a switch; delay = trigger hand - switch hand + 1; a false alarm is a trigger not within 150 hands after any switch. A7-soft multiplies lambda by 0.75 on a trigger instead of 0.5. Each half of a duplicate match is a separate A7 instance facing the same switches; shares and delays pool both halves of every match.

| opponent        | row     |   switches_per_match |   detected_share |   missed_share |   median_delay | iqr     |   false_alarms_per_1000 |
|:----------------|:--------|---------------------:|-----------------:|---------------:|---------------:|:--------|------------------------:|
| switch_bet      | A7      |                  8.6 |            0.663 |          0.337 |           32.5 | 18-60   |                    0.05 |
| switch_bet      | A7-soft |                  8.6 |            0.663 |          0.337 |           32   | 18-60   |                    0.05 |
| switch_bid      | A7      |                  8.6 |            0     |          1     |          nan   | nan-nan |                    0    |
| switch_bid      | A7-soft |                  8.6 |            0     |          1     |          nan   | nan-nan |                    0    |
| switch_all      | A7      |                  8.6 |            0.581 |          0.419 |           37.5 | 19-80   |                    0.05 |
| switch_all      | A7-soft |                  8.6 |            0.581 |          0.419 |           37.5 | 20-78   |                    0.05 |
| switch_bet_h250 | A7      |                  3.4 |            0.676 |          0.324 |           21.5 | 12-30   |                    0.1  |
| switch_bet_h250 | A7-soft |                  3.4 |            0.676 |          0.324 |           21.5 | 12-30   |                    0.1  |
| switch_bid_h250 | A7      |                  3.4 |            0.059 |          0.941 |           62   | 40-90   |                    0    |
| switch_bid_h250 | A7-soft |                  3.4 |            0.059 |          0.941 |           62   | 40-90   |                    0    |
| switch_all_h250 | A7      |                  3.4 |            0.529 |          0.471 |           18.5 | 12-32   |                    0.05 |
| switch_all_h250 | A7-soft |                  3.4 |            0.529 |          0.471 |           18.5 | 12-32   |                    0.05 |

Cost: duplicate bb/100 in the 100 hands after each switch, row minus A6, paired by seed (same decks, same switch times), averaged over a match's switches; CI across matches.

| opponent        | comparison   | bb100_after_switch   |   matches |
|:----------------|:-------------|:---------------------|----------:|
| switch_bet      | A7 - A6      | +125 [+29, +221]     |        10 |
| switch_bet      | A7-soft - A6 | +131 [+30, +231]     |        10 |
| switch_bid      | A7 - A6      | +0 [+0, +0]          |        10 |
| switch_bid      | A7-soft - A6 | +0 [+0, +0]          |        10 |
| switch_all      | A7 - A6      | +78 [-4, +159]       |        10 |
| switch_all      | A7-soft - A6 | +85 [+10, +160]      |        10 |
| switch_bet_h250 | A7 - A6      | +186 [-85, +457]     |        10 |
| switch_bet_h250 | A7-soft - A6 | +186 [-85, +457]     |        10 |
| switch_bid_h250 | A7 - A6      | -1 [-3, +1]          |        10 |
| switch_bid_h250 | A7-soft - A6 | -1 [-3, +1]          |        10 |
| switch_all_h250 | A7 - A6      | +61 [-14, +136]      |        10 |
| switch_all_h250 | A7-soft - A6 | +60 [-16, +135]      |        10 |


## Feedback (mirror)

Autocorrelation of each bot's bid / pot over the auctions of a match (mean over 20 half-matches, about 631 auctions each). White-noise band for the mean ACF: +-0.017 [Canonical: Bartlett, 1.96 / sqrt(n)]. A significantly negative lag-k value, or a periodogram peak far above the median, would mean the two models chase each other in a cycle.

| bot    |   acf_lag1 |   acf_lag5 | significantly_negative_lags              |   median_peak_period_auctions |   median_peak_over_median_power |
|:-------|-----------:|-----------:|:-----------------------------------------|------------------------------:|--------------------------------:|
| final  |      0.347 |      0.234 | [26, 28, 30, 31, 32, 33, 34, 35, 36, 37] |                            73 |                            36.5 |
| mirror |      0.649 |      0.56  | [31, 32, 33, 34, 35, 36, 37, 38, 39, 40] |                           104 |                           164.3 |

final's lambda after hand 100: mean within-match SD 0.046; lag-1 ACF 0.763.


## EXP3 meta-bot

Single matches (10 duplicate): final's bb/100 +787 [+686, +889]. Mean expert probabilities at the last block: made_hand 0.20, maniac 0.11, sniper 0.23, pusher 0.22, counter_cbet 0.23.

Series: 8 independent series of 25 matches each with persist=True (weights carried over, gamma from Cor. 3.2 with g = 40 x 25). If EXP3 learns across matches, final's bb/100 trends down over the series.

- final's bb/100 in match 1: +1322 [+861, +1784]; in match 25: +210 [+30, +391]
- slope of final's bb/100 per match (OLS per series, CI across series): -28.7 [-38.8, -18.5]
- mean expert probabilities after the last match: made_hand 0.20, maniac 0.02, sniper 0.46, pusher 0.21, counter_cbet 0.11


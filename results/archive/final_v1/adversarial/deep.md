# Deeper diagnostics (experiments/adversarial_deep.py)

## 1. The auction against a sound bidder (§3.3.1)

20 duplicate matches per cell, seeds 9300+. bb/100 is duplicate; `vs_final` is paired by seed. The *_bb100 columns are non-duplicate chips in auctions by outcome, per 100 hands of the whole match. `share_valued_above_1` = auctions where the e_W the bid optimizer uses (after the mu transform) exceeds 1, i.e. it scores winning at any price as profitable.

| final        | opp       | bb100             | vs_final          |   won_card |   tie |   bid_over_pot |   share_valued_above_1 |   price_paid_over_pot |   won_bb100 |   lost_bb100 |   tie_bb100 |
|:-------------|:----------|:------------------|:------------------|-----------:|------:|---------------:|-----------------------:|----------------------:|------------:|-------------:|------------:|
| final        | sniper    | +23 [-36, +81]    |                   |      0.575 | 0.055 |           2.5  |                  0.51  |                  2.2  |         -47 |          -49 |         128 |
| final        | made_hand | +310 [+258, +361] |                   |      0.942 | 0.036 |           4.75 |                  0.509 |                  1.15 |         154 |           42 |         123 |
| final-binned | sniper    | +93 [+27, +159]   | +70 [+3, +137]    |      0.039 | 0.054 |           0.88 |                  0.509 |                  0.71 |         -59 |           52 |         110 |
| final-binned | made_hand | +124 [+68, +181]  | -186 [-268, -103] |      0.063 | 0.075 |           0.88 |                  0.509 |                  0.63 |         -46 |           61 |         117 |
| final-mu1.8  | sniper    | +49 [+2, +97]     | +26 [-37, +90]    |      0.104 | 0.078 |           1    |                  0.071 |                  1.11 |         -76 |           32 |         102 |
| final-mu1.8  | made_hand | +89 [+36, +141]   | -221 [-286, -156] |      0.327 | 0.111 |           1    |                  0.071 |                  1.08 |         -46 |           36 |         107 |
| final-mu1    | sniper    | +29 [-27, +84]    | +6 [-57, +69]     |      0.023 | 0.044 |           0.5  |                  0     |                  1.07 |         -32 |          -38 |         107 |
| final-mu1    | made_hand | +50 [-1, +102]    | -259 [-324, -195] |      0.03  | 0.064 |           0.5  |                  0     |                  0.86 |          -9 |          -43 |         111 |

final (frozen mu) only: its estimate of the card's value, Delta = e_W - e_L against its range, versus the true Delta against the opponent's actual hole cards (600 rollouts each). `overpaid_vs_true_bstar` = share of won cards whose price exceeded the true break-even bid (no implied odds).

| opp       | outcome   |     n |   delta_est |   delta_true | est_minus_true          |   e_w_true |   overpaid_vs_true_bstar |
|:----------|:----------|------:|------------:|-------------:|:------------------------|-----------:|-------------------------:|
| sniper    | won       | 14620 |       0.353 |        0.368 | -0.015 [-0.017, -0.014] |      0.689 |                    0.984 |
| sniper    | lost      |  9405 |       0.315 |        0.295 | +0.020 [+0.018, +0.022] |      0.651 |                  nan     |
| sniper    | tie       |  1392 |       0.287 |        0.294 | -0.007 [-0.011, -0.003] |      0.751 |                  nan     |
| made_hand | won       | 23946 |       0.341 |        0.343 | -0.002 [-0.003, -0.001] |      0.67  |                    0.943 |
| made_hand | lost      |   559 |       0.221 |        0.228 | -0.007 [-0.012, -0.002] |      0.863 |                  nan     |
| made_hand | tie       |   912 |       0.242 |        0.244 | -0.002 [-0.005, +0.002] |      0.794 |                  nan     |

Against the sniper, by the sniper's bid / pot quintile (adverse selection: does a high opposing bid mean the card is worth less to final than final thinks?):

| opp_bid_q   |   opp_bid_over_pot |   final_bid_over_pot |   final_won |   delta_est |   delta_true |   chips_per_auction |
|:------------|-------------------:|---------------------:|------------:|------------:|-------------:|--------------------:|
| Q1          |               1.25 |                 1.88 |       0.741 |       0.301 |        0.308 |                21.1 |
| Q2          |               1.79 |                 2.25 |       0.769 |       0.317 |        0.333 |                 3.7 |
| Q3          |               2.17 |                 2.44 |       0.65  |       0.33  |        0.338 |                -1.5 |
| Q4          |               2.92 |                 2.81 |       0.466 |       0.349 |        0.349 |               -12.5 |
| Q5          |               5.5  |                 3.75 |       0.251 |       0.379 |        0.358 |                -5.8 |

Cards final won from the sniper, split by its valuation:

| valuation                             |   share_of_won |   price_over_pot |   price_over_true_bstar |   chips_per_auction |   delta_true |
|:--------------------------------------|---------------:|-----------------:|------------------------:|--------------------:|-------------:|
| e_W' > 1 (any price looks profitable) |          0.439 |             2.25 |                    3.95 |                 8.3 |        0.33  |
| e_W' <= 1                             |          0.561 |             2.16 |                    2.8  |               -11.1 |        0.398 |

## 2. Anti-push cap vs. bid noise (§3.3.2)

2 x 2 factorial on the frozen final: cap off = rho_0 = 1 (never triggers), noise off = eta = 0. 10 duplicate matches per cell, seeds 9400+, differences paired by seed. `final_capped` = share of final's auctions where the cap bound.

| opponent       | final                |   final_capped | final-nocap - final   | final-eta0 - final   | final-nocap-eta0 - final   |
|:---------------|:---------------------|---------------:|:----------------------|:---------------------|:---------------------------|
| switch_bid     | +1556 [+699, +2414]  |          0.401 | +823 [+169, +1476]    | +58 [+14, +102]      | +860 [+195, +1524]         |
| fixed100       | +2872 [+2638, +3105] |          0     | -18 [-76, +40]        | +32 [-33, +96]       | -6 [-47, +36]              |
| bid_everything | +6232 [+6046, +6417] |          0     | -10 [-22, +2]         | +30 [+20, +39]       | +30 [+20, +39]             |
| pusher         | +276 [+194, +358]    |          0.364 | -26 [-67, +15]        | +18 [-37, +73]       | -15 [-55, +24]             |
| sniper         | +94 [-3, +192]       |          0.606 | -22 [-100, +56]       | +7 [-71, +86]        | -57 [-131, +16]            |
| made_hand      | +333 [+280, +385]    |          0     | +5 [-11, +20]         | +11 [-38, +59]       | +15 [-32, +62]             |

## 3. Why final folds more to raises over the match (§3.3.3)

Every decision final made after winning the card, betting and being raised; 10 duplicate matches, seeds 7400+ (the raises section's). `e_est` = final's equity estimate against its range (the number its call/fold rule uses), `e_true` = equity against counter_cbet's actual hole cards. `q_raise_vs_bet` = final's estimate of the opponent's raise-over-bet rate, which sets how narrow the raiser's range is taken to be (action_likelihood: a raise puts the raiser in the top q of its range). `counter_cbet_raise_freq_in_spot` = its actual raises per bet faced after final won the card. `folds_that_were_right` = share of folds with e_true below pot odds.

| block    |   decisions |   fold_rate |   e_est |   e_true |   pot_odds |   q_raise_vs_bet |   counter_cbet_raise_freq_in_spot |   range_size_combos |   raise_over_pot |   folds_that_were_right |   calls_that_were_right |
|:---------|------------:|------------:|--------:|---------:|-----------:|-----------------:|----------------------------------:|--------------------:|-----------------:|------------------------:|------------------------:|
| 1-250    |         593 |       0.371 |   0.345 |    0.48  |      0.307 |            0.202 |                             0.286 |                 119 |              0.5 |                   0.786 |                   0.863 |
| 251-500  |         427 |       0.468 |   0.309 |    0.483 |      0.311 |            0.144 |                             0.191 |                  97 |              0.5 |                   0.715 |                   0.89  |
| 501-750  |         470 |       0.453 |   0.294 |    0.476 |      0.303 |            0.137 |                             0.206 |                 102 |              0.5 |                   0.77  |                   0.879 |
| 751-1000 |         518 |       0.506 |   0.255 |    0.453 |      0.3   |            0.141 |                             0.223 |                 108 |              0.5 |                   0.729 |                   0.906 |

Correlation between hand number and q_raise_vs_bet: -0.55.

By street:

|   street |   decisions |   fold_rate |   e_est |   e_true |
|---------:|------------:|------------:|--------:|---------:|
|        3 |        1227 |       0.378 |   0.327 |    0.513 |
|        4 |         694 |       0.535 |   0.271 |    0.408 |
|        5 |          87 |       0.69  |   0.207 |    0.425 |


## 4. Side effects of the two auction levers (§3.4)

The frozen final against every local baseline and every adaptive bot, 10 duplicate matches each, seeds 9500+, differences paired by seed. The pooled rows average a seed's differences over the set first, then take the CI across seeds. Caveat: mu = 4.2 was chosen on official matches against GTO Wizard, which this field does not contain, so a lower mu looking fine here does not show it is fine there.

| opponent       | set         |   final | final-binned - final   | final-mu1.8 - final   |
|:---------------|:------------|--------:|:-----------------------|:----------------------|
| random         | baseline    |    1067 | -199 [-353, -44]       | +42 [-100, +184]      |
| check_call     | baseline    |    7655 | -1 [-25, +22]          | -9 [-34, +16]         |
| nit            | baseline    |     263 | +3 [-11, +18]          | +0 [+0, +0]           |
| fixed20        | baseline    |    4307 | -2156 [-2376, -1936]   | -1996 [-2183, -1809]  |
| bid0.5pot      | baseline    |    7349 | -2335 [-2601, -2069]   | -364 [-456, -273]     |
| fixed100       | baseline    |    2852 | -706 [-754, -658]      | -2 [-36, +32]         |
| maniac         | baseline    |    6005 | -515 [-631, -398]      | -25 [-122, +71]       |
| fixed5         | baseline    |    7313 | -2307 [-2550, -2063]   | -1850 [-2044, -1657]  |
| zero_bid       | baseline    |    1724 | -35 [-59, -12]         | -9 [-28, +9]          |
| preflop_all_in | baseline    |     794 | +0 [+0, +0]            | +0 [+0, +0]           |
| bid_everything | baseline    |    6237 | -4116 [-4209, -4022]   | +4 [-8, +16]          |
| made_hand      | baseline    |     318 | -200 [-343, -58]       | -241 [-328, -155]     |
| sniper         | adversarial |       5 | +85 [-19, +190]        | +75 [-12, +162]       |
| pusher         | adversarial |     281 | +32 [-21, +85]         | +50 [+3, +98]         |
| counter_cbet   | adversarial |     416 | -191 [-289, -94]       | -83 [-180, +15]       |
| switch_bet     | adversarial |    2247 | -1739 [-2208, -1270]   | -1225 [-1605, -844]   |
| switch_bid     | adversarial |    1489 | -1348 [-2126, -570]    | -226 [-562, +109]     |
| switch_all     | adversarial |    3864 | -892 [-1211, -572]     | -324 [-470, -178]     |
| mirror         | adversarial |    1414 | +203 [-8, +414]        | +202 [+38, +367]      |
| exp3_meta      | adversarial |     583 | -92 [-207, +24]        | -85 [-161, -9]        |

- final-binned - final, mean over baselines: -1047 [-1102, -992]
- final-binned - final, mean over ADVERSARIAL: -493 [-654, -331]
- final-mu1.8 - final, mean over baselines: -371 [-392, -350]
- final-mu1.8 - final, mean over ADVERSARIAL: -202 [-302, -102]


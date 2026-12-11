# final v2's adjustments, each against v1 (experiments/candidates.py)

Baseline v1 vs. current final v2 (code digest `6618366a84ab4f03`). Variants and the rollback rule: the script's docstring and docs/adversarial-evaluation.md §6.

## Field: every variant vs. final v1

10 duplicate 1000-hand matches per variant x opponent, seeds 9600+, paired by seed. Pooled = per seed, the mean difference over the set, then a 95% CI across seeds. The decision rule is in the script's docstring, fixed before the run.

| variant        | baselines       | adversarial       | significant_losses_over_100   | keep (rule 1-3)   |
|:---------------|:----------------|:------------------|:------------------------------|:------------------|
| cap-off        | +45 [+33, +57]  | +92 [+38, +146]   | none                          | yes               |
| cap-calibrated | +46 [+25, +67]  | +84 [+35, +134]   | none                          | yes               |
| raise-state    | -1 [-10, +8]    | +3 [-38, +44]     | none                          | no                |
| raise-eps      | +34 [+14, +55]  | +111 [+79, +142]  | none                          | yes               |
| v2             | +82 [+52, +111] | +194 [+118, +271] | none                          | yes               |

Per opponent (variant minus v1, bb/100):

| opponent       | set         |   v1 | cap-off            | cap-calibrated    | raise-state     | raise-eps         | v2                |
|:---------------|:------------|-----:|:-------------------|:------------------|:----------------|:------------------|:------------------|
| random         | baseline    | 1055 | +533 [+424, +643]  | +569 [+419, +718] | -16 [-93, +62]  | -6 [-113, +101]   | +592 [+407, +777] |
| check_call     | baseline    | 7717 | -15 [-32, +2]      | -9 [-24, +5]      | -2 [-26, +22]   | -2 [-26, +23]     | -16 [-39, +7]     |
| nit            | baseline    |  315 | +0 [+0, +0]        | +0 [+0, +0]       | +1 [-7, +10]    | +5 [-17, +26]     | +7 [-16, +30]     |
| fixed20        | baseline    | 4280 | -13 [-65, +40]     | -17 [-84, +51]    | -27 [-109, +55] | +13 [-58, +83]    | +24 [-53, +101]   |
| bid0.5pot      | baseline    | 7393 | +6 [-40, +52]      | +12 [-18, +43]    | +14 [-18, +47]  | +21 [-20, +63]    | +13 [-10, +37]    |
| fixed100       | baseline    | 2795 | +26 [-0, +53]      | +24 [-31, +79]    | +1 [-33, +35]   | +27 [-24, +78]    | +11 [-21, +42]    |
| maniac         | baseline    | 5995 | -5 [-57, +48]      | -39 [-108, +31]   | +5 [-60, +70]   | +293 [+201, +385] | +287 [+194, +379] |
| fixed5         | baseline    | 7407 | -3 [-23, +17]      | +0 [-26, +27]     | -3 [-56, +50]   | -0 [-22, +22]     | +2 [-42, +46]     |
| zero_bid       | baseline    | 1770 | +1 [-5, +8]        | +6 [-4, +17]      | +13 [-9, +35]   | +19 [-19, +56]    | +22 [-12, +57]    |
| preflop_all_in | baseline    |  815 | +0 [+0, +0]        | +0 [+0, +0]       | +0 [+0, +0]     | +0 [+0, +0]       | +0 [+0, +0]       |
| bid_everything | baseline    | 6172 | +7 [-5, +19]       | +6 [-12, +24]     | +1 [-14, +15]   | +6 [-13, +25]     | +0 [-21, +21]     |
| made_hand      | baseline    |  335 | +3 [-3, +8]        | +0 [-0, +0]       | +3 [-16, +23]   | +35 [+2, +67]     | +39 [-9, +87]     |
| sniper         | adversarial |   28 | -5 [-73, +63]      | +2 [-86, +90]     | +31 [-26, +88]  | -3 [-56, +50]     | +39 [-15, +93]    |
| pusher         | adversarial |  285 | -16 [-76, +43]     | -3 [-52, +45]     | -19 [-62, +25]  | +10 [-38, +59]    | -21 [-78, +36]    |
| counter_cbet   | adversarial |  468 | +7 [-7, +21]       | +16 [-26, +58]    | -33 [-95, +29]  | +37 [-14, +87]    | +26 [-41, +93]    |
| switch_bet     | adversarial | 2188 | +21 [-18, +60]     | -12 [-49, +26]    | +11 [-65, +88]  | +245 [+145, +345] | +275 [+146, +404] |
| switch_bid     | adversarial | 1634 | +711 [+274, +1148] | +521 [+165, +878] | +17 [-9, +42]   | +44 [+5, +83]     | +570 [+182, +959] |
| switch_all     | adversarial | 3058 | +158 [+18, +298]   | +110 [-3, +222]   | -43 [-150, +65] | +82 [-82, +247]   | +267 [+106, +427] |
| mirror         | adversarial | 1452 | -115 [-284, +55]   | +45 [-171, +262]  | +51 [-97, +199] | +387 [+279, +495] | +327 [+106, +549] |
| exp3_meta      | adversarial |  726 | -26 [-72, +21]     | -5 [-80, +70]     | +8 [-28, +43]   | +84 [-22, +189]   | +71 [-50, +192]   |

Share of auctions where the anti-push cap bound:

| opponent       |   v1_capped |   cap-off_capped |   cap-calibrated_capped |   raise-state_capped |
|:---------------|------------:|-----------------:|------------------------:|---------------------:|
| random         |       0.643 |                0 |                   0.004 |                0.639 |
| check_call     |       0     |                0 |                   0     |                0     |
| nit            |       0     |                0 |                   0     |                0     |
| fixed20        |       0     |                0 |                   0     |                0     |
| bid0.5pot      |       0     |                0 |                   0     |                0     |
| fixed100       |       0     |                0 |                   0     |                0     |
| maniac         |       0     |                0 |                   0     |                0     |
| fixed5         |       0     |                0 |                   0     |                0     |
| zero_bid       |       0     |                0 |                   0     |                0     |
| preflop_all_in |       0     |                0 |                   0     |                0     |
| bid_everything |       0     |                0 |                   0     |                0     |
| made_hand      |       0     |                0 |                   0     |                0     |
| sniper         |       0.616 |                0 |                   0.48  |                0.621 |
| pusher         |       0.336 |                0 |                   0.24  |                0.338 |
| counter_cbet   |       0     |                0 |                   0     |                0     |
| switch_bet     |       0     |                0 |                   0     |                0     |
| switch_bid     |       0.345 |                0 |                   0.211 |                0.344 |
| switch_all     |       0.299 |                0 |                   0.178 |                0.313 |
| mirror         |       0.722 |                0 |                   0.671 |                0.724 |
| exp3_meta      |       0.158 |                0 |                   0.154 |                0.148 |

## 3. Why v1 folds more to raises over the match (§3.3.3)

Every decision v1 made after winning the card, betting and being raised; 10 duplicate matches, seeds 7400+ (the raises section's). `e_est` = final's equity estimate against its range (the number its call/fold rule uses), `e_true` = equity against counter_cbet's actual hole cards. `q_raise_vs_bet` = final's estimate of the opponent's raise-over-bet rate, which sets how narrow the raiser's range is taken to be (action_likelihood: a raise puts the raiser in the top q of its range). `counter_cbet_raise_freq_in_spot` = its actual raises per bet faced after final won the card. `folds_that_were_right` = share of folds with e_true below pot odds.

| block    |   decisions |   fold_rate |   e_est |   e_true |   est_minus_true |   wrong_folds_per_decision |   pot_odds |   q_raise_vs_bet |   eps |   counter_cbet_raise_freq_in_spot |   range_size_combos |   raise_over_pot |   folds_that_were_right |   calls_that_were_right |
|:---------|------------:|------------:|--------:|---------:|-----------------:|---------------------------:|-----------:|-----------------:|------:|----------------------------------:|--------------------:|-----------------:|------------------------:|------------------------:|
| 1-250    |         574 |       0.371 |   0.34  |    0.493 |           -0.153 |                      0.082 |      0.301 |            0.198 |     0 |                             0.282 |                 115 |              0.5 |                   0.779 |                   0.884 |
| 251-500  |         434 |       0.472 |   0.292 |    0.479 |           -0.187 |                      0.145 |      0.306 |            0.144 |     0 |                             0.191 |                  96 |              0.5 |                   0.693 |                   0.886 |
| 501-750  |         473 |       0.49  |   0.288 |    0.466 |           -0.178 |                      0.121 |      0.31  |            0.139 |     0 |                             0.206 |                 103 |              0.5 |                   0.754 |                   0.867 |
| 751-1000 |         494 |       0.49  |   0.259 |    0.445 |           -0.186 |                      0.113 |      0.307 |            0.14  |     0 |                             0.216 |                 104 |              0.5 |                   0.769 |                   0.893 |

Correlation between hand number and q_raise_vs_bet: -0.52.

By street:

|   street |   decisions |   fold_rate |   e_est |   e_true |
|---------:|------------:|------------:|--------:|---------:|
|        3 |        1211 |       0.383 |   0.324 |    0.515 |
|        4 |         655 |       0.533 |   0.265 |    0.407 |
|        5 |         109 |       0.725 |   0.189 |    0.376 |

## 3. Why raise-state folds more to raises over the match (§3.3.3)

Every decision raise-state made after winning the card, betting and being raised; 10 duplicate matches, seeds 7400+ (the raises section's). `e_est` = final's equity estimate against its range (the number its call/fold rule uses), `e_true` = equity against counter_cbet's actual hole cards. `q_raise_vs_bet` = final's estimate of the opponent's raise-over-bet rate, which sets how narrow the raiser's range is taken to be (action_likelihood: a raise puts the raiser in the top q of its range). `counter_cbet_raise_freq_in_spot` = its actual raises per bet faced after final won the card. `folds_that_were_right` = share of folds with e_true below pot odds.

| block    |   decisions |   fold_rate |   e_est |   e_true |   est_minus_true |   wrong_folds_per_decision |   pot_odds |   q_raise_vs_bet |   eps |   counter_cbet_raise_freq_in_spot |   range_size_combos |   raise_over_pot |   folds_that_were_right |   calls_that_were_right |
|:---------|------------:|------------:|--------:|---------:|-----------------:|---------------------------:|-----------:|-----------------:|------:|----------------------------------:|--------------------:|-----------------:|------------------------:|------------------------:|
| 1-250    |         606 |       0.386 |   0.34  |    0.477 |           -0.137 |                      0.083 |      0.308 |            0.2   |     0 |                             0.289 |                 115 |              0.5 |                   0.786 |                   0.909 |
| 251-500  |         462 |       0.444 |   0.29  |    0.51  |           -0.22  |                      0.154 |      0.298 |            0.143 |     0 |                             0.204 |                 101 |              0.5 |                   0.654 |                   0.895 |
| 501-750  |         480 |       0.49  |   0.282 |    0.466 |           -0.184 |                      0.135 |      0.305 |            0.139 |     0 |                             0.213 |                 104 |              0.5 |                   0.723 |                   0.878 |
| 751-1000 |         506 |       0.478 |   0.268 |    0.457 |           -0.19  |                      0.134 |      0.302 |            0.139 |     0 |                             0.22  |                 105 |              0.5 |                   0.719 |                   0.902 |

Correlation between hand number and q_raise_vs_bet: -0.53.

By street:

|   street |   decisions |   fold_rate |   e_est |   e_true |
|---------:|------------:|------------:|--------:|---------:|
|        3 |        1292 |       0.387 |   0.319 |    0.502 |
|        4 |         672 |       0.525 |   0.266 |    0.428 |
|        5 |          90 |       0.7   |   0.216 |    0.472 |

## 3. Why raise-eps folds more to raises over the match (§3.3.3)

Every decision raise-eps made after winning the card, betting and being raised; 10 duplicate matches, seeds 7400+ (the raises section's). `e_est` = final's equity estimate against its range (the number its call/fold rule uses), `e_true` = equity against counter_cbet's actual hole cards. `q_raise_vs_bet` = final's estimate of the opponent's raise-over-bet rate, which sets how narrow the raiser's range is taken to be (action_likelihood: a raise puts the raiser in the top q of its range). `counter_cbet_raise_freq_in_spot` = its actual raises per bet faced after final won the card. `folds_that_were_right` = share of folds with e_true below pot odds.

| block    |   decisions |   fold_rate |   e_est |   e_true |   est_minus_true |   wrong_folds_per_decision |   pot_odds |   q_raise_vs_bet |   eps |   counter_cbet_raise_freq_in_spot |   range_size_combos |   raise_over_pot |   folds_that_were_right |   calls_that_were_right |
|:---------|------------:|------------:|--------:|---------:|-----------------:|---------------------------:|-----------:|-----------------:|------:|----------------------------------:|--------------------:|-----------------:|------------------------:|------------------------:|
| 1-250    |         601 |       0.329 |   0.373 |    0.502 |           -0.13  |                      0.057 |      0.303 |            0.202 | 0.107 |                             0.28  |                 137 |              0.5 |                   0.828 |                   0.883 |
| 251-500  |         420 |       0.412 |   0.333 |    0.497 |           -0.164 |                      0.121 |      0.308 |            0.145 | 0.157 |                             0.179 |                 124 |              0.5 |                   0.705 |                   0.858 |
| 501-750  |         494 |       0.399 |   0.338 |    0.494 |           -0.156 |                      0.087 |      0.302 |            0.136 | 0.195 |                             0.205 |                 144 |              0.5 |                   0.782 |                   0.855 |
| 751-1000 |         515 |       0.386 |   0.331 |    0.447 |           -0.115 |                      0.076 |      0.304 |            0.142 | 0.239 |                             0.211 |                 161 |              0.5 |                   0.804 |                   0.851 |

Correlation between hand number and q_raise_vs_bet: -0.56.

By street:

|   street |   decisions |   fold_rate |   e_est |   e_true |
|---------:|------------:|------------:|--------:|---------:|
|        3 |        1246 |       0.312 |   0.375 |    0.521 |
|        4 |         695 |       0.479 |   0.301 |    0.419 |
|        5 |          89 |       0.506 |   0.278 |    0.494 |

## 3. Why v2 folds more to raises over the match (§3.3.3)

Every decision v2 made after winning the card, betting and being raised; 10 duplicate matches, seeds 7400+ (the raises section's). `e_est` = final's equity estimate against its range (the number its call/fold rule uses), `e_true` = equity against counter_cbet's actual hole cards. `q_raise_vs_bet` = final's estimate of the opponent's raise-over-bet rate, which sets how narrow the raiser's range is taken to be (action_likelihood: a raise puts the raiser in the top q of its range). `counter_cbet_raise_freq_in_spot` = its actual raises per bet faced after final won the card. `folds_that_were_right` = share of folds with e_true below pot odds.

| block    |   decisions |   fold_rate |   e_est |   e_true |   est_minus_true |   wrong_folds_per_decision |   pot_odds |   q_raise_vs_bet |   eps |   counter_cbet_raise_freq_in_spot |   range_size_combos |   raise_over_pot |   folds_that_were_right |   calls_that_were_right |
|:---------|------------:|------------:|--------:|---------:|-----------------:|---------------------------:|-----------:|-----------------:|------:|----------------------------------:|--------------------:|-----------------:|------------------------:|------------------------:|
| 1-250    |         587 |       0.341 |   0.354 |    0.481 |           -0.127 |                      0.061 |      0.304 |            0.195 | 0.117 |                             0.276 |                 138 |              0.5 |                   0.82  |                   0.879 |
| 251-500  |         466 |       0.373 |   0.357 |    0.49  |           -0.133 |                      0.09  |      0.303 |            0.145 | 0.175 |                             0.198 |                 137 |              0.5 |                   0.759 |                   0.877 |
| 501-750  |         488 |       0.402 |   0.332 |    0.459 |           -0.126 |                      0.064 |      0.307 |            0.135 | 0.204 |                             0.206 |                 149 |              0.5 |                   0.842 |                   0.866 |
| 751-1000 |         511 |       0.38  |   0.321 |    0.445 |           -0.124 |                      0.067 |      0.3   |            0.139 | 0.221 |                             0.213 |                 153 |              0.5 |                   0.825 |                   0.836 |

Correlation between hand number and q_raise_vs_bet: -0.51.

By street:

|   street |   decisions |   fold_rate |   e_est |   e_true |
|---------:|------------:|------------:|--------:|---------:|
|        3 |        1265 |       0.315 |   0.372 |    0.505 |
|        4 |         682 |       0.44  |   0.301 |    0.414 |
|        5 |         105 |       0.619 |   0.244 |    0.39  |


# final v3 vs. v1 on fresh seeds (experiments/candidates.py confirm)

v3 = v1 + the components the rollback rule kept (frozen v3, code digest `6618366a84ab4f03`). Predictions written before this run: docs/adversarial-evaluation.md §7.

## Confirmation: final v3 vs. final v1, fresh seeds

10 duplicate 1000-hand matches per variant x opponent, seeds 9700+, paired by seed. Pooled = per seed, the mean difference over the set, then a 95% CI across seeds. The decision rule is in the script's docstring, fixed before the run.

| variant   | baselines      | adversarial       | significant_losses_over_100   | keep (rule 1-3)   |
|:----------|:---------------|:------------------|:------------------------------|:------------------|
| v3        | +62 [+44, +80] | +162 [+106, +218] | none                          | yes               |

Per opponent (variant minus v1, bb/100):

| opponent       | set         |   v1 | v3                |
|:---------------|:------------|-----:|:------------------|
| random         | baseline    | 1063 | +554 [+416, +691] |
| check_call     | baseline    | 7665 | +2 [-22, +26]     |
| nit            | baseline    |  330 | +1 [-15, +18]     |
| fixed20        | baseline    | 4256 | -3 [-60, +54]     |
| bid0.5pot      | baseline    | 7348 | +9 [-35, +53]     |
| fixed100       | baseline    | 2889 | -27 [-56, +3]     |
| maniac         | baseline    | 6047 | +167 [+60, +274]  |
| fixed5         | baseline    | 7365 | +35 [-27, +96]    |
| zero_bid       | baseline    | 1697 | -14 [-38, +10]    |
| preflop_all_in | baseline    |  771 | +0 [+0, +0]       |
| bid_everything | baseline    | 6220 | +1 [-7, +9]       |
| made_hand      | baseline    |  337 | +23 [-25, +72]    |
| sniper         | adversarial |   47 | -47 [-127, +33]   |
| pusher         | adversarial |  238 | +30 [-40, +100]   |
| counter_cbet   | adversarial |  434 | +29 [-27, +84]    |
| switch_bet     | adversarial | 1564 | +143 [+18, +268]  |
| switch_bid     | adversarial | 1873 | +438 [+144, +732] |
| switch_all     | adversarial | 2777 | +249 [+92, +405]  |
| mirror         | adversarial | 1385 | +303 [+163, +443] |
| exp3_meta      | adversarial |  733 | +150 [-20, +320]  |

Share of auctions where the anti-push cap bound:

| opponent       |   v1_capped |   v3_capped |
|:---------------|------------:|------------:|
| random         |       0.639 |       0.024 |
| check_call     |       0     |       0     |
| nit            |       0     |       0     |
| fixed20        |       0     |       0     |
| bid0.5pot      |       0     |       0     |
| fixed100       |       0     |       0     |
| maniac         |       0     |       0     |
| fixed5         |       0     |       0     |
| zero_bid       |       0     |       0     |
| preflop_all_in |       0     |       0     |
| bid_everything |       0     |       0     |
| made_hand      |       0     |       0     |
| sniper         |       0.604 |       0.473 |
| pusher         |       0.349 |       0.274 |
| counter_cbet   |       0     |       0     |
| switch_bet     |       0     |       0     |
| switch_bid     |       0.278 |       0.14  |
| switch_all     |       0.217 |       0.164 |
| mirror         |       0.709 |       0.613 |
| exp3_meta      |       0.138 |       0.114 |


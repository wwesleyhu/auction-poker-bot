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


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


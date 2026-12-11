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


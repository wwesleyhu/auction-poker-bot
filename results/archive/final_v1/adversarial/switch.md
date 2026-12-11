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


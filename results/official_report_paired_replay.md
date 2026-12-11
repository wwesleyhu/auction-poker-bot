# final vs. final-v1 on identical spots of the official report matches

experiments/paired_replay_official.py. Every report log of either bot replayed through both bots; logged actions applied, so both face the same spots. True equity = exact equity against GTO Wizard's actual cards. Method and limits: the script's docstring.

| quantity                                                                                      | value             |
|:----------------------------------------------------------------------------------------------|:------------------|
| hands replayed per bot (logs of both bots)                                                    | 40000             |
| hands whose replayed chip result matches the log                                              | 80000 of 80000    |
| unopened spots after winning the card                                                         | 43543             |
| same choice                                                                                   | 0.963             |
| bet rate, final / final-v1                                                                    | 0.899 / 0.902     |
| equity estimate - true equity, final / final-v1                                               | +0.017 / +0.015   |
| facing-bet spots after winning the card                                                       | 2181              |
| same fold/continue choice                                                                     | 0.954             |
| continue rate, final / final-v1                                                               | 0.223 / 0.201     |
| final continues where final-v1 folds; the reverse                                             | 74; 26            |
| equity estimate - true equity, final / final-v1                                               | -0.060 / -0.073   |
| value of final's facing-bet choices minus final-v1's, bb/100 (all spots; 95% CI over matches) | -0.1 [-2.0, +1.7] |
| auctions                                                                                      | 32734             |
| anti-push cap bound, final / final-v1                                                         | 0.002 / 0.000     |
| mean bid, final / final-v1                                                                    | 35.4 / 35.4       |
| would win the card vs. the logged opponent bid, final / final-v1                              | 0.953 / 0.954     |
| final-v1 replayed on its own logs reproduces its logged bid                                   | 0.101             |

Unopened spots where the choice differs, after winning the card (1615 spots), most frequent first:

|                                 |   spots |   e_true |
|:--------------------------------|--------:|---------:|
| final-v1 pot -> final 2/3 pot   |     314 |    0.589 |
| final-v1 2/3 pot -> final pot   |     290 |    0.584 |
| final-v1 all-in -> final pot    |     281 |    0.706 |
| final-v1 pot -> final all-in    |     196 |    0.709 |
| final-v1 pot -> final check     |     152 |    0.249 |
| final-v1 2/3 pot -> final check |     151 |    0.344 |
| final-v1 check -> final 2/3 pot |     122 |    0.485 |
| final-v1 check -> final pot     |      56 |    0.403 |

(105 s)

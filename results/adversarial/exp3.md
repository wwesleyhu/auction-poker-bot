## EXP3 meta-bot

Single matches (10 duplicate): final's bb/100 +787 [+686, +889]. Mean expert probabilities at the last block: made_hand 0.20, maniac 0.11, sniper 0.23, pusher 0.22, counter_cbet 0.23.

Series: 8 independent series of 25 matches each with persist=True (weights carried over, gamma from Cor. 3.2 with g = 40 x 25). If EXP3 learns across matches, final's bb/100 trends down over the series.

- final's bb/100 in match 1: +1322 [+861, +1784]; in match 25: +210 [+30, +391]
- slope of final's bb/100 per match (OLS per series, CI across series): -28.7 [-38.8, -18.5]
- mean expert probabilities after the last match: made_hand 0.20, maniac 0.02, sniper 0.46, pusher 0.21, counter_cbet 0.11


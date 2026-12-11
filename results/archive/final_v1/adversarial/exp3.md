## EXP3 meta-bot

Single matches (10 duplicate): final's bb/100 +638 [+550, +726]. Mean expert probabilities at the last block: made_hand 0.20, maniac 0.12, sniper 0.23, pusher 0.20, counter_cbet 0.24.

Series: 8 independent series of 25 matches each with persist=True (weights carried over, gamma from Cor. 3.2 with g = 40 x 25). If EXP3 learns across matches, final's bb/100 trends down over the series.

- final's bb/100 in match 1: +938 [+525, +1351]; in match 25: +170 [-48, +389]
- slope of final's bb/100 per match (OLS per series, CI across series): -21.8 [-32.8, -10.8]
- mean expert probabilities after the last match: made_hand 0.19, maniac 0.02, sniper 0.47, pusher 0.20, counter_cbet 0.13


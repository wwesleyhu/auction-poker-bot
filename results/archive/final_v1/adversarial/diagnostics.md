# Follow-up diagnostics (experiments/adversarial_diagnostics.py)

## Why the sniper neutralizes final

final vs. sniper and vs. made_hand on the win-table seeds (7000+, 10 duplicate matches). The two opponents bet identically; only the auction differs. Bids are in chips; pot = pot entering the auction.

| opponent   | final_bb100       |   auctions_per_hand |   final_won_card |   opp_won_card |   tie |   final_bid_over_pot |   opp_bid_over_pot |   price_paid_by_final_over_pot |   price_paid_by_opp_over_pot |
|:-----------|:------------------|--------------------:|-----------------:|---------------:|------:|---------------------:|-------------------:|-------------------------------:|-----------------------------:|
| made_hand  | +264 [+174, +354] |               0.637 |            0.946 |          0.019 | 0.034 |                 4.92 |               1.25 |                          1.151 |                        1.032 |
| sniper     | -2 [-88, +84]     |               0.637 |            0.571 |          0.375 | 0.055 |                 2.5  |               2.17 |                          2.216 |                        2.5   |

final's chips by auction outcome, in bb/100 of the whole match (non-duplicate sums over both halves; the four columns add up to final's raw bb/100):

| opponent   |   final won card |   opp won card |   tie |   no auction |
|:-----------|-----------------:|---------------:|------:|-------------:|
| made_hand  |              146 |             33 |    95 |           -9 |
| sniper     |              -26 |            -57 |    90 |           -9 |

Median price final pays when it wins the card, over b_star (final's own break-even bid, before mu):

| opponent   |   price_over_bstar_when_final_wins |
|:-----------|-----------------------------------:|
| made_hand  |                               0.52 |
| sniper     |                               0.84 |

## Bid binning against the sniper (paired)

Seeds 7200+, 10 duplicate matches, paired by seed:

- final: -34 [-79, +11]
- final-binned: +57 [-14, +127]
- final-binned minus final: +91 [+27, +154]

Seeds 9200+, 20 duplicate matches, paired by seed:

- final: -27 [-105, +51]
- final-binned: +80 [+39, +121]
- final-binned minus final: +108 [+47, +169]

## Null for the feedback test

Same statistics as the mirror section, for series that cannot cycle. final vs. made_hand: made_hand never reacts to final's bids, so any structure there is final's own persistence. The 50-hand median of that series is what the mirror would bid from it, i.e. the smoothing alone. AR(1) surrogates (5 per real series, same length, phi = the real mean lag-1 ACF) show what demeaning a persistent series does to the sample ACF and the periodogram without any cycle. Seeds 7600+.

| series                                             |   acf_lag1 |   acf_lag5 |   acf_lag20 |   min_acf | significantly_negative_lags   |   median_peak_period |   median_peak_over_median_power |
|:---------------------------------------------------|-----------:|-----------:|------------:|----------:|:------------------------------|---------------------:|--------------------------------:|
| final vs mirror                                    |      0.361 |      0.186 |      -0.032 |    -0.063 | 18-48 (31)                    |                 71.4 |                            24.9 |
| final vs made_hand (no feedback possible)          |      0.141 |      0.118 |       0.079 |     0.012 | none                          |                475.5 |                            19   |
| AR(1) surrogate, phi = final's lag-1               |      0.357 |      0.005 |       0.004 |    -0.011 | 8-12 (2)                      |                 19.5 |                            15.9 |
| mirror's bid vs final                              |      0.455 |      0.356 |       0.043 |    -0.087 | 24-50 (27)                    |                116.1 |                            63.7 |
| mirror's 50-hand median of final-vs-made_hand bids |      0.972 |      0.903 |       0.605 |     0.156 | none                          |                332.5 |                          2526.7 |
| AR(1) surrogate, phi = mirror's lag-1              |      0.453 |      0.005 |      -0.001 |    -0.011 | 8-35 (2)                      |                 24.9 |                            20.4 |

## Does A7-soft differ from A7?

First half of three switch_bet matches (change-detection seeds). If lambda differs on many hands but chips on none, lambda does not change any decision against this opponent.

|   seed |   triggers_A7 |   triggers_soft |   lambda_mean_A7 |   lambda_mean_soft |   hands_lambda_differs |   hands_chips_differ |
|-------:|--------------:|----------------:|-----------------:|-------------------:|-----------------------:|---------------------:|
|   7500 |             5 |               5 |            0.582 |              0.73  |                    576 |                    0 |
|   7501 |             5 |               5 |            0.242 |              0.472 |                    570 |                    0 |
|   7502 |             6 |               6 |            0.43  |              0.74  |                    597 |                    7 |

## counter_cbet's raises over the match

Spot as in the raises section (final won the card, bet, was raised), seeds 7400+. Share of each reason among the raises, and final's fold rate against each reason (final cannot see the reason).

Share of raises by reason:

| block    |   bluff |   explore |   value |
|:---------|--------:|----------:|--------:|
| 1-250    |   0.039 |     0.626 |   0.335 |
| 251-500  |   0.057 |     0.566 |   0.377 |
| 501-750  |   0.09  |     0.584 |   0.326 |
| 751-1000 |   0.135 |     0.535 |   0.33  |

final's fold rate by reason:

| block    |   bluff |   explore |   value |
|:---------|--------:|----------:|--------:|
| 1-250    |   0.429 |     0.301 |   0.693 |
| 251-500  |   0.522 |     0.346 |   0.724 |
| 501-750  |   0.525 |     0.388 |   0.778 |
| 751-1000 |   0.571 |     0.312 |   0.818 |

Raises by reason:

| block    |   bluff |   explore |   value |
|:---------|--------:|----------:|--------:|
| 1-250    |      21 |       335 |     179 |
| 251-500  |      23 |       228 |     152 |
| 501-750  |      40 |       258 |     144 |
| 751-1000 |      63 |       250 |     154 |


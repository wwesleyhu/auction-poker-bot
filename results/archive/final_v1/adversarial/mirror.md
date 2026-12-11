## Feedback (mirror)

Autocorrelation of each bot's bid / pot over the auctions of a match (mean over 20 half-matches, about 594 auctions each). White-noise band for the mean ACF: +-0.018 [Canonical: Bartlett, 1.96 / sqrt(n)]. A significantly negative lag-k value, or a periodogram peak far above the median, would mean the two models chase each other in a cycle.

| bot    |   acf_lag1 |   acf_lag5 | significantly_negative_lags              |   median_peak_period_auctions |   median_peak_over_median_power |
|:-------|-----------:|-----------:|:-----------------------------------------|------------------------------:|--------------------------------:|
| final  |      0.333 |      0.188 | [17, 18, 19, 20, 21, 22, 23, 24, 25, 26] |                          76.4 |                            29   |
| mirror |      0.467 |      0.366 | [25, 26, 27, 28, 29, 30, 31, 32, 33, 34] |                         115.5 |                            71.1 |

final's lambda after hand 100: mean within-match SD 0.030; lag-1 ACF 0.632.


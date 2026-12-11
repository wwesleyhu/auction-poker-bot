## Feedback (mirror)

Autocorrelation of each bot's bid / pot over the auctions of a match (mean over 20 half-matches, about 631 auctions each). White-noise band for the mean ACF: +-0.017 [Canonical: Bartlett, 1.96 / sqrt(n)]. A significantly negative lag-k value, or a periodogram peak far above the median, would mean the two models chase each other in a cycle.

| bot    |   acf_lag1 |   acf_lag5 | significantly_negative_lags              |   median_peak_period_auctions |   median_peak_over_median_power |
|:-------|-----------:|-----------:|:-----------------------------------------|------------------------------:|--------------------------------:|
| final  |      0.347 |      0.234 | [26, 28, 30, 31, 32, 33, 34, 35, 36, 37] |                            73 |                            36.5 |
| mirror |      0.649 |      0.56  | [31, 32, 33, 34, 35, 36, 37, 38, 39, 40] |                           104 |                           164.3 |

final's lambda after hand 100: mean within-match SD 0.046; lag-1 ACF 0.763.


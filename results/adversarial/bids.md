## Bid predictability

The sniper's out-of-sample R^2 of log(1 + final's bid) from public features (prequential: each prediction is made before the bid is seen; scored after its 30-hand warm-up). `R^2` is against the variance of the scored bids; `vs marginal` is against an exponentially weighted running mean, i.e. a model that ignores the features. R^2 near 0 means the sniper can't beat a marginal model (TDD §4).

| final_variant     | sniper_r2               | sniper_r2_vs_marginal   | final_bb100     |
|:------------------|:------------------------|:------------------------|:----------------|
| final             | -0.072 [-0.099, -0.045] | -0.066 [-0.093, -0.040] | -56 [-129, +18] |
| final-eta0        | -0.087 [-0.105, -0.070] | -0.081 [-0.099, -0.063] | -71 [-155, +13] |
| final-binned      | -0.070 [-0.096, -0.044] | -0.061 [-0.087, -0.035] | +71 [+17, +125] |
| final-binned-eta0 | -0.087 [-0.111, -0.063] | -0.078 [-0.102, -0.053] | +78 [+11, +145] |


## Bid predictability

The sniper's out-of-sample R^2 of log(1 + final's bid) from public features (prequential: each prediction is made before the bid is seen; scored after its 30-hand warm-up). `R^2` is against the variance of the scored bids; `vs marginal` is against an exponentially weighted running mean, i.e. a model that ignores the features. R^2 near 0 means the sniper can't beat a marginal model (TDD §4).

| final_variant     | sniper_r2               | sniper_r2_vs_marginal   | final_bb100     |
|:------------------|:------------------------|:------------------------|:----------------|
| final             | -0.087 [-0.107, -0.067] | -0.078 [-0.097, -0.060] | -65 [-124, -6]  |
| final-eta0        | -0.088 [-0.107, -0.068] | -0.080 [-0.098, -0.062] | -33 [-110, +45] |
| final-binned      | -0.071 [-0.096, -0.046] | -0.062 [-0.087, -0.037] | +52 [-11, +115] |
| final-binned-eta0 | -0.087 [-0.111, -0.062] | -0.077 [-0.102, -0.053] | +46 [-16, +108] |


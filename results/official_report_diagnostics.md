# Diagnostics vs GTO Wizard (report matches, results/raw/official)

## A0: 20 matches, 20000 hands

Actual +0 [-118, +118] bb/100; all-in adjusted +1 [-115, +118]. Won the card on 0% of flops; bet 0% of those, all-in nan%, median bet nanx pot. GTO Wizard folded nan%; our equity when called nan.

## final-v1: 20 matches, 20000 hands

Actual +669 [+597, +741] bb/100; all-in adjusted +676 [+601, +750]. Won the card on 95% of flops; bet 100% of those, all-in 39%, median bet 1.0x pot. GTO Wizard folded 61%; our equity when called 0.476.

Our flop bets after winning the card, by our made hand (3 hole cards):

| hand      |   share |    all_in |   fold |   eq_called |   bet_bb100 |   checkdown_bb100 |
|:----------|--------:|----------:|-------:|------------:|------------:|------------------:|
| high card |   0.328 | 0.0937926 |  0.545 |       0.344 |     -52.047 |           -92.485 |
| pair      |   0.49  | 0.412669  |  0.619 |       0.502 |     218.193 |           -39.005 |
| straight+ |   0.034 | 0.996234  |  0.746 |       0.869 |     104.682 |             6.642 |
| trips     |   0.028 | 0.945824  |  0.761 |       0.859 |      80.968 |             5.176 |
| two pair  |   0.119 | 0.77897   |  0.698 |       0.676 |     159.517 |             7.793 |

GTO Wizard's response by its made hand (2 hole cards):

| hand      |    n |   call |
|:----------|-----:|-------:|
| high card | 7788 |  0.075 |
| pair      | 6644 |  0.595 |
| straight+ |  138 |  0.37  |
| trips     |  359 |  0.379 |
| two pair  |  720 |  0.653 |

By GTO Wizard's bid / pot quartile:

| bid_pot        |    n |   pair_plus |   call |   eq_called |   bet_bb100 |
|:---------------|-----:|------------:|-------:|------------:|------------:|
| (0.693, 1.056] | 4014 |       0.842 |  0.57  |       0.459 |     139.843 |
| (1.056, 1.167] | 5032 |       0.54  |  0.397 |       0.493 |     211.904 |
| (1.167, 1.25]  | 3087 |       0.424 |  0.253 |       0.476 |     118.277 |
| (1.25, 1.75]   | 3516 |       0.129 |  0.037 |       0.511 |      41.29  |

## final: 20 matches, 20000 hands

Actual +577 [+468, +686] bb/100; all-in adjusted +597 [+532, +662]. Won the card on 95% of flops; bet 100% of those, all-in 38%, median bet 1.0x pot. GTO Wizard folded 61%; our equity when called 0.478.

Our flop bets after winning the card, by our made hand (3 hole cards):

| hand      |   share |    all_in |   fold |   eq_called |   bet_bb100 |   checkdown_bb100 |
|:----------|--------:|----------:|-------:|------------:|------------:|------------------:|
| high card |   0.34  | 0.0940753 |  0.536 |       0.346 |     -63.097 |           -87.649 |
| pair      |   0.486 | 0.418663  |  0.616 |       0.519 |     193.321 |           -36.989 |
| straight+ |   0.029 | 0.99117   |  0.762 |       0.882 |      87.617 |             5.975 |
| trips     |   0.025 | 0.946701  |  0.746 |       0.871 |      78.589 |             4.601 |
| two pair  |   0.12  | 0.764389  |  0.707 |       0.657 |     145.064 |             5.726 |

GTO Wizard's response by its made hand (2 hole cards):

| hand      |    n |   call |
|:----------|-----:|-------:|
| high card | 7728 |  0.082 |
| pair      | 6634 |  0.595 |
| straight+ |  115 |  0.348 |
| trips     |  328 |  0.424 |
| two pair  |  739 |  0.677 |

By GTO Wizard's bid / pot quartile:

| bid_pot        |    n |   pair_plus |   call |   eq_called |   bet_bb100 |
|:---------------|-----:|------------:|-------:|------------:|------------:|
| (0.675, 1.056] | 3934 |       0.837 |  0.577 |       0.458 |     101.191 |
| (1.056, 1.167] | 5015 |       0.545 |  0.408 |       0.5   |     189.957 |
| (1.167, 1.25]  | 3104 |       0.438 |  0.261 |       0.473 |     103.19  |
| (1.25, 1.75]   | 3491 |       0.124 |  0.039 |       0.517 |      47.157 |


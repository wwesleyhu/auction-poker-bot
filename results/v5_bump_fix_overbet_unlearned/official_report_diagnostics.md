# Diagnostics vs GTO Wizard (report matches, results/raw/official)

## A0: 20 matches, 20000 hands

Actual -156 [-238, -74] bb/100; all-in adjusted -167 [-247, -86]. Won the card on 0% of flops; bet 0% of those, all-in nan%, median bet nanx pot. GTO Wizard folded nan%; our equity when called nan.

## final: 20 matches, 20000 hands

Actual +340 [+253, +427] bb/100; all-in adjusted +422 [+329, +514]. Won the card on 96% of flops; bet 100% of those, all-in 58%, median bet 10.7x pot. GTO Wizard folded 65%; our equity when called 0.454.

Our flop bets after winning the card, by our made hand (3 hole cards):

| hand      |   share |   all_in |   fold |   eq_called |   bet_bb100 |   checkdown_bb100 |
|:----------|--------:|---------:|-------:|------------:|------------:|------------------:|
| high card |   0.334 | 0.217483 |  0.585 |       0.325 |    -115.283 |           -92.143 |
| pair      |   0.491 | 0.690482 |  0.674 |       0.472 |      67.467 |           -38.946 |
| straight+ |   0.031 | 1        |  0.716 |       0.882 |     110.319 |             6.196 |
| trips     |   0.027 | 0.954217 |  0.725 |       0.856 |      80.326 |             4.688 |
| two pair  |   0.118 | 0.935256 |  0.722 |       0.65  |     156.836 |             7.499 |

GTO Wizard's response by its made hand (2 hole cards):

| hand      |    n |   call |
|:----------|-----:|-------:|
| high card | 7811 |  0.043 |
| pair      | 6583 |  0.556 |
| straight+ |  136 |  0.618 |
| trips     |  366 |  0.508 |
| two pair  |  737 |  0.723 |

By GTO Wizard's bid / pot quartile:

| bid_pot        |    n |   pair_plus |   call |   eq_called |   bet_bb100 |
|:---------------|-----:|------------:|-------:|------------:|------------:|
| (0.675, 1.056] | 3943 |       0.838 |  0.557 |       0.436 |      48.695 |
| (1.056, 1.167] | 5007 |       0.543 |  0.355 |       0.472 |     116.147 |
| (1.167, 1.25]  | 3122 |       0.433 |  0.232 |       0.463 |      93.3   |
| (1.25, 1.75]   | 3561 |       0.125 |  0.029 |       0.471 |      41.521 |


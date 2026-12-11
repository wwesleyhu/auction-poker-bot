# Diagnostics vs GTO Wizard (report matches, results/raw/official)

## A0: 20 matches, 20000 hands

Actual +107 [-1, +216] bb/100; all-in adjusted +107 [-2, +217]. Won the card on 0% of flops; bet 0% of those, all-in nan%, median bet nanx pot. GTO Wizard folded nan%; our equity when called nan.

## final: 20 matches, 20000 hands

Actual +658 [+557, +759] bb/100; all-in adjusted +675 [+605, +745]. Won the card on 95% of flops; bet 100% of those, all-in 39%, median bet 1.0x pot. GTO Wizard folded 62%; our equity when called 0.485.

Our flop bets after winning the card, by our made hand (3 hole cards):

| hand      |   share |    all_in |   fold |   eq_called |   bet_bb100 |   checkdown_bb100 |
|:----------|--------:|----------:|-------:|------------:|------------:|------------------:|
| high card |   0.338 | 0.0994119 |  0.547 |       0.349 |      -4.093 |           -88.753 |
| pair      |   0.486 | 0.418997  |  0.628 |       0.529 |     243.688 |           -33.903 |
| straight+ |   0.03  | 0.993548  |  0.755 |       0.881 |      90.797 |             6.013 |
| trips     |   0.027 | 0.93494   |  0.718 |       0.818 |      74.798 |             4.462 |
| two pair  |   0.12  | 0.785332  |  0.717 |       0.67  |     152.29  |             6.521 |

GTO Wizard's response by its made hand (2 hole cards):

| hand      |    n |   call |
|:----------|-----:|-------:|
| high card | 7845 |  0.075 |
| pair      | 6577 |  0.591 |
| straight+ |   98 |  0.388 |
| trips     |  357 |  0.359 |
| two pair  |  722 |  0.676 |

By GTO Wizard's bid / pot quartile:

| bid_pot        |    n |   pair_plus |   call |   eq_called |   bet_bb100 |
|:---------------|-----:|------------:|-------:|------------:|------------:|
| (0.666, 1.062] | 4107 |       0.829 |  0.572 |       0.471 |     196.964 |
| (1.062, 1.167] | 4778 |       0.533 |  0.392 |       0.498 |     198.247 |
| (1.167, 1.25]  | 3133 |       0.432 |  0.249 |       0.485 |     109.159 |
| (1.25, 1.75]   | 3581 |       0.125 |  0.035 |       0.547 |      53.11  |


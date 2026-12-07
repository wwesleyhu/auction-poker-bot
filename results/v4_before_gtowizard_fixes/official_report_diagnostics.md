# Diagnostics vs GTO Wizard (report matches, results/v4_before_gtowizard_fixes/raw_official)

## A0: 20 matches, 20000 hands

Actual -132 [-222, -43] bb/100; all-in adjusted -129 [-221, -37]. Won the card on 0% of flops; bet 0% of those, all-in nan%, median bet nanx pot. GTO Wizard folded nan%; our equity when called nan.

## final: 20 matches, 20000 hands

Actual -250 [-396, -103] bb/100; all-in adjusted -106 [-177, -35]. Won the card on 99% of flops; bet 100% of those, all-in 76%, median bet 14.0x pot. GTO Wizard folded 69%; our equity when called 0.473.

Our flop bets after winning the card, by our made hand (3 hole cards):

| hand      |   share |   all_in |   fold |   eq_called |   bet_bb100 |   checkdown_bb100 |
|:----------|--------:|---------:|-------:|------------:|------------:|------------------:|
| high card |   0.325 | 0.823496 |  0.684 |       0.307 |    -477.461 |           -88.77  |
| pair      |   0.479 | 0.66788  |  0.675 |       0.496 |     -33.578 |           -35.701 |
| straight+ |   0.036 | 1        |  0.754 |       0.9   |     119.933 |             8.14  |
| trips     |   0.032 | 0.984645 |  0.754 |       0.873 |      99.157 |             6.743 |
| two pair  |   0.127 | 0.835865 |  0.722 |       0.668 |     168.971 |             9.151 |

GTO Wizard's response by its made hand (2 hole cards):

| hand      |    n |   call |
|:----------|-----:|-------:|
| high card | 7940 |  0.042 |
| pair      | 6826 |  0.492 |
| straight+ |  122 |  0.73  |
| trips     |  327 |  0.7   |
| two pair  |  829 |  0.784 |

By GTO Wizard's bid / pot quartile:

| bid_pot        |    n |   pair_plus |   call |   eq_called |   bet_bb100 |
|:---------------|-----:|------------:|-------:|------------:|------------:|
| (0.666, 1.062] | 4174 |       0.836 |  0.52  |       0.446 |    -183.905 |
| (1.062, 1.167] | 4908 |       0.548 |  0.336 |       0.492 |     -14.282 |
| (1.167, 1.25]  | 3257 |       0.434 |  0.216 |       0.487 |      34.832 |
| (1.25, 1.75]   | 3705 |       0.137 |  0.037 |       0.584 |      40.376 |


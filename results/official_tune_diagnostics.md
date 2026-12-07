# Diagnostics vs GTO Wizard (tune matches, results/raw/official)

## final-mu1.8: 10 matches, 10000 hands

Actual +205 [+20, +390] bb/100; all-in adjusted +222 [+52, +392]. Won the card on 21% of flops; bet 94% of those, all-in 58%, median bet 11.4x pot. GTO Wizard folded 59%; our equity when called 0.398.

Our flop bets after winning the card, by our made hand (3 hole cards):

| hand      |   share |   all_in |   fold |   eq_called |   bet_bb100 |   checkdown_bb100 |
|:----------|--------:|---------:|-------:|------------:|------------:|------------------:|
| high card |   0.528 | 0.400693 |  0.554 |       0.343 |     -79.412 |           -28.522 |
| pair      |   0.4   | 0.746951 |  0.62  |       0.431 |     -23.178 |           -11.04  |
| straight+ |   0.017 | 1        |  0.714 |       0.829 |      11.335 |             0.646 |
| trips     |   0.008 | 1        |  0.692 |       0.933 |       7.196 |             0.339 |
| two pair  |   0.047 | 0.87013  |  0.675 |       0.614 |       9.174 |            -0.049 |

GTO Wizard's response by its made hand (2 hole cards):

| hand      |   n |   call |
|:----------|----:|-------:|
| high card | 660 |  0.053 |
| pair      | 817 |  0.575 |
| straight+ |  13 |  0.462 |
| trips     |  37 |  0.568 |
| two pair  | 113 |  0.628 |

By GTO Wizard's bid / pot quartile:

| bid_pot        |   n |   pair_plus |   call |   eq_called |   bet_bb100 |
|:---------------|----:|------------:|-------:|------------:|------------:|
| (0.721, 1.062] | 430 |       0.872 |  0.584 |       0.405 |     -43.334 |
| (1.062, 1.167] | 428 |       0.666 |  0.421 |       0.383 |     -44.959 |
| (1.167, 1.25]  | 427 |       0.646 |  0.372 |       0.394 |       5.973 |
| (1.25, 1.75]   | 355 |       0.124 |  0.037 |       0.501 |       7.435 |

## final-mu14.0: 10 matches, 10000 hands

Actual +427 [+269, +585] bb/100; all-in adjusted +515 [+387, +643]. Won the card on 99% of flops; bet 100% of those, all-in 37%, median bet 1.0x pot. GTO Wizard folded 62%; our equity when called 0.472.

Our flop bets after winning the card, by our made hand (3 hole cards):

| hand      |   share |    all_in |   fold |   eq_called |   bet_bb100 |   checkdown_bb100 |
|:----------|--------:|----------:|-------:|------------:|------------:|------------------:|
| high card |   0.332 | 0.0939697 |  0.547 |       0.333 |     -17.759 |           -94.332 |
| pair      |   0.477 | 0.382118  |  0.626 |       0.507 |     159.868 |           -37.495 |
| straight+ |   0.038 | 0.99361   |  0.744 |       0.873 |     125.424 |             7.746 |
| trips     |   0.034 | 0.953405  |  0.785 |       0.885 |      96.474 |             6.987 |
| two pair  |   0.118 | 0.751306  |  0.702 |       0.643 |     122.468 |             5.213 |

GTO Wizard's response by its made hand (2 hole cards):

| hand      |    n |   call |
|:----------|-----:|-------:|
| high card | 4090 |  0.074 |
| pair      | 3424 |  0.588 |
| straight+ |   59 |  0.356 |
| trips     |  188 |  0.473 |
| two pair  |  372 |  0.661 |

By GTO Wizard's bid / pot quartile:

| bid_pot        |    n |   pair_plus |   call |   eq_called |   bet_bb100 |
|:---------------|-----:|------------:|-------:|------------:|------------:|
| (0.666, 1.056] | 2037 |       0.846 |  0.588 |       0.449 |      80.111 |
| (1.056, 1.167] | 2596 |       0.537 |  0.395 |       0.485 |     210.809 |
| (1.167, 1.25]  | 1649 |       0.421 |  0.235 |       0.496 |     145.104 |
| (1.25, 1.75]   | 1851 |       0.125 |  0.033 |       0.55  |      50.453 |

## final-mu4.2: 10 matches, 10000 hands

Actual +523 [+401, +644] bb/100; all-in adjusted +601 [+518, +684]. Won the card on 95% of flops; bet 100% of those, all-in 39%, median bet 1.0x pot. GTO Wizard folded 62%; our equity when called 0.483.

Our flop bets after winning the card, by our made hand (3 hole cards):

| hand      |   share |    all_in |   fold |   eq_called |   bet_bb100 |   checkdown_bb100 |
|:----------|--------:|----------:|-------:|------------:|------------:|------------------:|
| high card |   0.337 | 0.0999616 |  0.551 |       0.353 |     -45.735 |           -83.455 |
| pair      |   0.486 | 0.426972  |  0.63  |       0.508 |     163.5   |           -38.724 |
| straight+ |   0.032 | 0.996     |  0.736 |       0.881 |     106.676 |             6.694 |
| trips     |   0.027 | 0.941463  |  0.722 |       0.815 |      77.725 |             4.224 |
| two pair  |   0.119 | 0.782135  |  0.707 |       0.696 |     159.57  |             8.148 |

GTO Wizard's response by its made hand (2 hole cards):

| hand      |    n |   call |
|:----------|-----:|-------:|
| high card | 3895 |  0.072 |
| pair      | 3229 |  0.586 |
| straight+ |   81 |  0.333 |
| trips     |  168 |  0.369 |
| two pair  |  353 |  0.669 |

By GTO Wizard's bid / pot quartile:

| bid_pot        |    n |   pair_plus |   call |   eq_called |   bet_bb100 |
|:---------------|-----:|------------:|-------:|------------:|------------:|
| (0.666, 1.062] | 2015 |       0.84  |  0.566 |       0.472 |     155.587 |
| (1.062, 1.167] | 2417 |       0.537 |  0.381 |       0.493 |     158.609 |
| (1.167, 1.25]  | 1554 |       0.406 |  0.244 |       0.484 |      91.857 |
| (1.25, 1.75]   | 1740 |       0.12  |  0.032 |       0.528 |      55.683 |

## final-mu7.5: 10 matches, 10000 hands

Actual +428 [+288, +569] bb/100; all-in adjusted +570 [+403, +738]. Won the card on 98% of flops; bet 100% of those, all-in 38%, median bet 1.0x pot. GTO Wizard folded 61%; our equity when called 0.480.

Our flop bets after winning the card, by our made hand (3 hole cards):

| hand      |   share |    all_in |   fold |   eq_called |   bet_bb100 |   checkdown_bb100 |
|:----------|--------:|----------:|-------:|------------:|------------:|------------------:|
| high card |   0.33  | 0.0910108 |  0.542 |       0.351 |      -1.041 |           -91.274 |
| pair      |   0.483 | 0.402091  |  0.618 |       0.509 |     191.839 |           -39.905 |
| straight+ |   0.036 | 0.996564  |  0.773 |       0.86  |     100.77  |             7.464 |
| trips     |   0.03  | 0.959514  |  0.769 |       0.891 |      96.878 |             6.693 |
| two pair  |   0.121 | 0.726809  |  0.685 |       0.666 |     154.607 |             5.702 |

GTO Wizard's response by its made hand (2 hole cards):

| hand      |    n |   call |
|:----------|-----:|-------:|
| high card | 4065 |  0.081 |
| pair      | 3435 |  0.595 |
| straight+ |   74 |  0.324 |
| trips     |  162 |  0.469 |
| two pair  |  386 |  0.689 |

By GTO Wizard's bid / pot quartile:

| bid_pot        |    n |   pair_plus |   call |   eq_called |   bet_bb100 |
|:---------------|-----:|------------:|-------:|------------:|------------:|
| (0.693, 1.056] | 2059 |       0.839 |  0.591 |       0.462 |     162.837 |
| (1.056, 1.167] | 2581 |       0.549 |  0.406 |       0.499 |     227.638 |
| (1.167, 1.25]  | 1612 |       0.422 |  0.256 |       0.473 |     105.776 |
| (1.25, 1.75]   | 1870 |       0.125 |  0.034 |       0.557 |      46.8   |


# Iterated best response (5 iterations, grid mu (1.8, 4.2, 7.5, 14.0) x lambda_max (0.4, 0.8), 4 duplicate 1000-hand matches per cell, rows at ladder step A7)

`edge` = challenger_k's duplicate bb/100 against final_(k-1): a rough lower bound on final's exploitability within this parameter space.

|   k | bot        |   mu |   lambda_max |     edge |
|----:|:-----------|-----:|-------------:|---------:|
|   0 | final      |  4.2 |          0.8 | nan      |
|   1 | challenger |  4.2 |          0.4 |  17.1438 |
|   1 | final      | 14   |          0.8 | nan      |
|   2 | challenger |  4.2 |          0.4 | 306.613  |
|   2 | final      | 14   |          0.8 | nan      |
|   3 | challenger |  7.5 |          0.4 | 351.106  |
|   3 | final      |  7.5 |          0.4 | nan      |
|   4 | challenger |  4.2 |          0.8 |  88.2938 |
|   4 | final      |  7.5 |          0.4 | nan      |
|   5 | challenger |  4.2 |          0.4 |  95.0375 |
|   5 | final      | 14   |          0.8 | nan      |

Predicting our flop hand category (high card / pair / two pair+) from our bid: 5-fold CV accuracy of a logistic regression vs. the majority-class base rate. Leak = accuracy > base + 10 points.

| row   | opponent   |    n |   base_rate |   cv_accuracy |   lift | leak   |
|:------|:-----------|-----:|------------:|--------------:|-------:|:-------|
| A4    | all        | 8938 |       0.493 |         0.497 |  0.004 | False  |
| A5    | all        | 8928 |       0.491 |         0.496 |  0.005 | False  |
| A4    | fixed20    | 3000 |       0.497 |         0.487 | -0.01  | False  |
| A4    | maniac     | 2944 |       0.497 |         0.519 |  0.022 | False  |
| A4    | random     | 1204 |       0.496 |         0.503 |  0.007 | False  |
| A4    | zero_bid   | 1790 |       0.478 |         0.479 |  0.001 | False  |
| A5    | fixed20    | 3000 |       0.497 |         0.496 | -0.001 | False  |
| A5    | maniac     | 2944 |       0.497 |         0.519 |  0.022 | False  |
| A5    | random     | 1194 |       0.482 |         0.483 |  0.002 | False  |
| A5    | zero_bid   | 1790 |       0.478 |         0.48  |  0.002 | False  |

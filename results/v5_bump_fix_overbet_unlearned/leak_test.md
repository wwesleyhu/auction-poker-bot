Predicting our flop hand category (high card / pair / two pair+) from our bid: 5-fold CV accuracy of a logistic regression vs. the majority-class base rate. Leak = accuracy > base + 10 points.

| row   | opponent   |    n |   base_rate |   cv_accuracy |   lift | leak   |
|:------|:-----------|-----:|------------:|--------------:|-------:|:-------|
| A4    | all        | 8927 |       0.492 |         0.499 |  0.006 | False  |
| A5    | all        | 8939 |       0.491 |         0.498 |  0.007 | False  |
| A4    | fixed20    | 3000 |       0.497 |         0.487 | -0.01  | False  |
| A4    | maniac     | 2944 |       0.497 |         0.524 |  0.028 | False  |
| A4    | random     | 1195 |       0.49  |         0.506 |  0.017 | False  |
| A4    | zero_bid   | 1788 |       0.478 |         0.479 |  0.001 | False  |
| A5    | fixed20    | 3000 |       0.497 |         0.485 | -0.012 | False  |
| A5    | maniac     | 2944 |       0.497 |         0.524 |  0.028 | False  |
| A5    | random     | 1207 |       0.479 |         0.47  | -0.009 | False  |
| A5    | zero_bid   | 1788 |       0.478 |         0.483 |  0.005 | False  |

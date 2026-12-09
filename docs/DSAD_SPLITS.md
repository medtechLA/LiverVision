# DSAD patient folds

Generators train on A and select checkpoints on B. Segmentation trains on A+B.
Both are evaluated on the held-out patients in C.

| Fold | A: generator training | B: checkpoint selection | C: final test |
| --- | --- | --- | --- |
| 0 | 1, 4, 5, 11, 15, 21, 24, 25, 26, 28, 29, 31 | 30, 2, 18, 12, 23 | 3, 13, 20, 22 |
| 1 | 1, 2, 11, 12, 15, 18, 21, 23, 24, 25, 26, 28, 30 | 3, 13, 20, 22 | 31, 29, 4, 5 |
| 2 | 2, 3, 11, 12, 13, 15, 18, 20, 22, 23, 24, 28, 30 | 31, 29, 4, 5 | 1, 25, 21, 26 |
| 3 | 2, 3, 4, 5, 12, 13, 18, 20, 22, 23, 29, 30, 31 | 1, 25, 21, 26 | 28, 15, 11, 24 |
| 4 | 1, 3, 4, 5, 13, 20, 21, 22, 25, 26, 29, 31 | 28, 15, 11, 24 | 30, 2, 18, 12, 23 |

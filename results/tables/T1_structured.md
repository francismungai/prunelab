| Filters removed (%) | Condition | Epochs | Test acc. (%), mean ± half-range over 3 seeds | Δ vs. baseline | Seeds | Params (M) | MACs (M) | Scratch-B uncapped epochs / share of matched budget |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | FT-small | 40 | 91.92 ± 0.07 | -1.32 | 3 | 7.20 | 153.1 |  |
| 30 | FT-large | 40 | 93.06 ± 0.13 | -0.19 | 3 | 7.20 | 153.1 |  |
| 30 | FT-rewind-160 | 160 | 93.31 ± 0.10 | +0.07 | 3 | 7.20 | 153.1 |  |
| 30 | Scratch-E | 160 | 92.84 ± 0.16 | -0.40 | 3 | 7.20 | 153.1 |  |
| 30 | Scratch-B | 320 | 93.43 ± 0.12 | +0.19 | 3 | 7.20 | 153.1 | 328 / 98% |
| 50 | FT-small | 40 | 90.84 ± 0.09 | -2.40 | 3 | 3.68 | 79.2 |  |
| 50 | FT-large | 40 | 92.56 ± 0.04 | -0.69 | 3 | 3.68 | 79.2 |  |
| 50 | FT-rewind-160 | 160 | 93.07 ± 0.26 | -0.18 | 3 | 3.68 | 79.2 |  |
| 50 | Scratch-E | 160 | 92.35 ± 0.27 | -0.89 | 3 | 3.68 | 79.2 |  |
| 50 | Scratch-B | 320 | 92.87 ± 0.09 | -0.38 | 3 | 3.68 | 79.2 | 634 / 50% |
| 70 | FT-small | 40 | 87.69 ± 0.14 | -5.56 | 3 | 1.32 | 28.4 |  |
| 70 | FT-large | 40 | 90.98 ± 0.17 | -2.27 | 3 | 1.32 | 28.4 |  |
| 70 | FT-rewind-160 | 160 | 90.24 ± 0.20 | -3.00 | 3 | 1.32 | 28.4 |  |
| 70 | Scratch-E | 160 | 90.47 ± 0.09 | -2.77 | 3 | 1.32 | 28.4 |  |
| 70 | Scratch-B | 320 | 91.09 ± 0.20 | -2.15 | 3 | 1.32 | 28.4 | 1771 / 18% |

FT-rewind-160 (post-hoc follow-up, not pre-registered): the inherited pruned weights trained for 160 epochs with exactly the Scratch-E schedule (LR 0.1, ×0.1 at epochs 80 and 120).  

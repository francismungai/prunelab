| Condition | Seed | Global (%) † | Layer-wise (%), all-seeds row: mean ± half-range over 3 seeds | Layer-wise − global | Channels into classifier (global / layer-wise) |
| --- | --- | --- | --- | --- | --- |
| FT-small | 0 | 77.28 | 89.28 | +12.00 | 10 / 512 |
| FT-small | 1 | 20.36 | 88.74 | +68.38 | 3 / 511 |
| FT-small | 2 | 51.90 | 88.68 | +36.78 | 1 / 512 |
| FT-small | all | † per seed above | 88.90 ± 0.30 |  |  |
| FT-large | 0 | 90.95 | 91.28 | +0.33 | 10 / 512 |
| FT-large | 1 | 58.56 | 91.95 | +33.39 | 3 / 511 |
| FT-large | 2 | 76.62 | 91.32 | +14.70 | 1 / 512 |
| FT-large | all | † per seed above | 91.52 ± 0.34 |  |  |
| Scratch-E | 0 | 91.05 | 90.08 | -0.97 | 10 / 512 |
| Scratch-E | 1 | 10.00 | 89.99 | +79.99 | 3 / 511 |
| Scratch-E | 2 | 68.17 | 90.38 | +22.21 | 1 / 512 |
| Scratch-E | all | † per seed above | 90.15 ± 0.20 |  |  |
| Scratch-B | 0 | 89.55 | 90.41 | +0.86 | 10 / 512 |
| Scratch-B | 1 | 10.00 | 90.13 | +80.13 | 3 / 511 |
| Scratch-B | 2 | 84.59 | 90.81 | +6.22 | 1 / 512 |
| Scratch-B | all | † per seed above | 90.45 ± 0.34 |  |  |

† Layer collapse: global magnitude pruning at 95% leaves only 1–10 channels connected to the classifier (`raw/masks_95.csv`); seeds disagree by tens of points, so per-seed values are shown (one row per seed) instead of a mean ± half-range.  

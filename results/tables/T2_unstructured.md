| Sparsity (%) | Condition | Epochs | Test acc. (%), mean ± half-range over 3 seeds | Δ vs. baseline | Seeds | Non-zero params (M) | Eff. MACs (M) | Per seed (s0 / s1 / s2) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50 | FT-small | 40 | 93.27 ± 0.16 | +0.03 | 3 | 7.37 | 247.8 | 93.32 / 93.41 / 93.09 |
| 50 | FT-large | 40 | 93.54 ± 0.12 | +0.29 | 3 | 7.37 | 247.8 | 93.60 / 93.38 / 93.63 |
| 50 | Scratch-E | 160 | 93.27 ± 0.14 | +0.03 | 3 | 7.37 | 247.8 | 93.17 / 93.46 / 93.19 |
| 50 | Scratch-B | 203 | 93.64 ± 0.04 | +0.40 | 3 | 7.37 | 247.8 | 93.61 / 93.68 / 93.64 |
| 80 | FT-small | 40 | 93.17 ± 0.12 | -0.08 | 3 | 2.95 | 177.2 | 93.21 / 93.26 / 93.03 |
| 80 | FT-large | 40 | 93.43 ± 0.11 | +0.19 | 3 | 2.95 | 177.2 | 93.44 / 93.53 / 93.32 |
| 80 | Scratch-E | 160 | 93.47 ± 0.13 | +0.22 | 3 | 2.95 | 177.2 | 93.33 / 93.47 / 93.60 |
| 80 | Scratch-B | 283/284 | 93.81 ± 0.19 | +0.56 | 3 | 2.95 | 177.2 | 93.95 / 93.89 / 93.58 |
| 95 | FT-small | 40 | † per seed 77.28 / 20.36 / 51.90 | – | 3 | 0.74 | 82.9 | 77.28 / 20.36 / 51.90 |
| 95 | FT-large | 40 | † per seed 90.95 / 58.56 / 76.62 | – | 3 | 0.74 | 82.9 | 90.95 / 58.56 / 76.62 |
| 95 | Scratch-E | 160 | † per seed 91.05 / 10.00 / 68.17 | – | 3 | 0.74 | 82.9 | 91.05 / 10.00 / 68.17 |
| 95 | Scratch-B | 320 | † per seed 89.55 / 10.00 / 84.59 | – | 3 | 0.74 | 82.9 | 89.55 / 10.00 / 84.59 |

† Layer collapse: global magnitude pruning at 95% leaves only 1–10 channels connected to the classifier (`raw/masks_95.csv`); seeds disagree by tens of points, so per-seed values (s0 / s1 / s2) are shown instead of a mean ± half-range.  
Scratch-B epochs differ between seeds because each seed's mask gives slightly different effective MACs (e.g. 283/284 at 80%). Effective MACs = Σ layer MACs × layer density. This cost is theoretical: dense hardware runs a sparse model at full cost, so effective-MAC savings are not real training or inference savings.  

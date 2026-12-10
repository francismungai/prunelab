| Type | Ratio (%) | Condition | Acc. FP32 on CPU (%), mean ± half-range over 3 seeds | Acc. INT8 (%), mean ± half-range over 3 seeds | Size FP32 (MB) | Size INT8 (MB) | INT8 gzip (MB) | Latency FP32 (ms) | Latency INT8 (ms) | INT8 speed-up vs. baseline | Seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | – | Baseline | 93.26 ± 0.12 | 93.17 ± 0.10 | 59.0 | 14.8 | 12.33 | 19.22 | 7.02 | 1.00× | 3 |
| structured | 30 | FT-small | 91.92 ± 0.10 | 91.93 ± 0.02 | 28.8 | 7.3 | 6.15 | 11.23 | 4.35 | 1.61× | 3 |
| structured | 30 | FT-large | 93.06 ± 0.13 | 93.10 ± 0.09 | 28.8 | 7.3 | 6.15 | 11.28 | 4.29 | 1.64× | 3 |
| structured | 30 | FT-rewind-160 | 93.31 ± 0.10 | 93.28 ± 0.15 | 28.8 | 7.3 | 6.15 | 11.08 | 4.27 | 1.64× | 3 |
| structured | 30 | Scratch-E | 92.84 ± 0.16 | 92.85 ± 0.19 | 28.8 | 7.3 | 6.09 | 11.25 | 4.28 | 1.64× | 3 |
| structured | 30 | Scratch-B | 93.43 ± 0.12 | 93.41 ± 0.11 | 28.8 | 7.3 | 6.09 | 11.18 | 4.28 | 1.64× | 3 |
| structured | 50 | FT-small | 90.84 ± 0.08 | 90.83 ± 0.10 | 14.8 | 3.7 | 3.19 | 6.79 | 2.62 | 2.67× | 3 |
| structured | 50 | FT-large | 92.56 ± 0.04 | 92.58 ± 0.09 | 14.8 | 3.7 | 3.20 | 6.64 | 2.63 | 2.67× | 3 |
| structured | 50 | FT-rewind-160 | 93.05 ± 0.26 | 93.08 ± 0.23 | 14.8 | 3.7 | 3.19 | 6.63 | 2.60 | 2.70× | 3 |
| structured | 50 | Scratch-E | 92.36 ± 0.27 | 92.32 ± 0.32 | 14.8 | 3.7 | 3.16 | 6.67 | 2.65 | 2.64× | 3 |
| structured | 50 | Scratch-B | 92.87 ± 0.09 | 92.88 ± 0.09 | 14.8 | 3.7 | 3.17 | 6.86 | 2.60 | 2.70× | 3 |
| structured | 70 | FT-small | 87.68 ± 0.14 | 87.73 ± 0.17 | 5.3 | 1.4 | 1.17 | 3.37 | 1.71 | 4.09× | 3 |
| structured | 70 | FT-large | 90.97 ± 0.18 | 90.90 ± 0.15 | 5.3 | 1.4 | 1.17 | 3.45 | 1.70 | 4.12× | 3 |
| structured | 70 | FT-rewind-160 | 90.23 ± 0.19 | 90.30 ± 0.26 | 5.3 | 1.4 | 1.12 | 3.35 | 1.73 | 4.06× | 3 |
| structured | 70 | Scratch-E | 90.49 ± 0.09 | 90.49 ± 0.18 | 5.3 | 1.4 | 1.16 | 3.37 | 1.71 | 4.09× | 3 |
| structured | 70 | Scratch-B | 91.09 ± 0.21 | 91.08 ± 0.24 | 5.3 | 1.4 | 1.16 | 3.40 | 1.72 | 4.07× | 3 |
| unstructured, global | 50 | FT-small | 93.27 ± 0.16 | 93.29 ± 0.18 | 59.0 | 14.8 | 8.60 | 19.09 | 7.02 | 1.00× | 3 |
| unstructured, global | 50 | FT-large | 93.53 ± 0.13 | 93.55 ± 0.09 | 59.0 | 14.8 | 8.83 | 19.33 | 7.04 | 1.00× | 3 |
| unstructured, global | 50 | Scratch-E | 93.27 ± 0.14 | 93.30 ± 0.20 | 59.0 | 14.8 | 8.71 | 18.81 | 7.04 | 1.00× | 3 |
| unstructured, global | 50 | Scratch-B | 93.65 ± 0.03 | 93.61 ± 0.11 | 59.0 | 14.8 | 8.67 | 19.11 | 7.01 | 1.00× | 3 |
| unstructured, global | 80 | FT-small | 93.17 ± 0.12 | 93.15 ± 0.13 | 59.0 | 14.8 | 3.99 | 19.15 | 7.07 | 0.99× | 3 |
| unstructured, global | 80 | FT-large | 93.43 ± 0.11 | 93.45 ± 0.08 | 59.0 | 14.8 | 4.13 | 19.02 | 7.01 | 1.00× | 3 |
| unstructured, global | 80 | Scratch-E | 93.46 ± 0.13 | 93.41 ± 0.12 | 59.0 | 14.8 | 4.03 | 19.22 | 7.02 | 1.00× | 3 |
| unstructured, global | 80 | Scratch-B | 93.81 ± 0.19 | 93.78 ± 0.22 | 59.0 | 14.8 | 4.01 | 19.21 | 7.05 | 1.00× | 3 |
| unstructured, global † | 95 | FT-small | † 77.28 / 20.36 / 51.86 | † 76.64 / 19.17 / 42.98 | 59.0 | 14.8 | 1.18 | 19.35 | 7.04 | 1.00× | 3 |
| unstructured, global † | 95 | FT-large | † 90.97 / 58.30 / 76.58 | † 90.77 / 50.45 / 55.92 | 59.0 | 14.8 | 1.21 | 19.33 | 7.04 | 1.00× | 3 |
| unstructured, global † | 95 | Scratch-E | † 91.04 / 10.00 / 67.61 | † 90.81 / 10.00 / 40.27 | 59.0 | 14.8 | 1.18 | 19.37 | 7.00 | 1.00× | 3 |
| unstructured, global † | 95 | Scratch-B | † 89.52 / 10.00 / 84.34 | † 88.97 / 10.00 / 42.65 | 59.0 | 14.8 | 1.19 | 19.15 | 7.24 | 0.97× | 3 |
| unstructured, layer-wise (ext.) | 95 | FT-small | 88.89 ± 0.29 | 88.90 ± 0.21 | 59.0 | 14.8 | 1.78 | 19.25 | 7.04 | 1.00× | 3 |
| unstructured, layer-wise (ext.) | 95 | FT-large | 91.51 ± 0.33 | 91.51 ± 0.33 | 59.0 | 14.8 | 1.81 | 19.29 | 7.04 | 1.00× | 3 |
| unstructured, layer-wise (ext.) | 95 | FT-rewind-160 | 91.69 ± 0.11 | 91.71 ± 0.13 | 59.0 | 14.8 | 1.79 | 18.93 | 7.01 | 1.00× | 3 |
| unstructured, layer-wise (ext.) | 95 | Scratch-E | 90.15 ± 0.18 | 90.09 ± 0.12 | 59.0 | 14.8 | 1.78 | 19.47 | 7.00 | 1.00× | 3 |
| unstructured, layer-wise (ext.) | 95 | Scratch-B | 90.45 ± 0.33 | 90.43 ± 0.39 | 59.0 | 14.8 | 1.78 | 19.13 | 7.07 | 0.99× | 3 |

Accuracy sources: Tables T1, T2, T4 and T6 report FP32 test accuracy measured on the GPU at the end of training (NVIDIA L4, fp16 autocast, torch 2.14.1+cu130); this table re-evaluates every final model on the CPU in FP32 and INT8 (torch 2.11.0+cpu). The two FP32 values differ by at most 0.04 points for models without layer collapse and by up to 0.56 points for the collapsed global-95% models.  
† Layer collapse: global magnitude pruning at 95% leaves only 1–10 channels connected to the classifier (`raw/masks_95.csv`); seeds disagree by tens of points, so per-seed values (s0 / s1 / s2, FP32 and INT8) are shown instead of a mean ± half-range.  
FT-rewind-160 (post-hoc follow-up, not pre-registered): the inherited pruned weights trained for 160 epochs with exactly the Scratch-E schedule (LR 0.1, ×0.1 at epochs 80 and 120).  

# Coefficient of Variation (COV) — 73mA Stimulation, All-Trials Scarcity

COV = (sample std / mean) × 100%
Each row corresponds to a trial count stepped from 5 to 100 (step 5), for a total of 20 data points per embedding.

---

## SWEC Dataset (alltrials, 88 channels, 111 trials max)

| Embedding | Mean | Std | COV (%) |
|-----------|------|-----|---------|
| Raw       | 3.81919e+13 | 3.04944e+08 | 0.000798 |
| Hand      | 4.64815e+20 | 1.44613e+16 | 0.003111 |
| EEGNet    | 1.66972e+01 | 2.63907e-01 | 1.580545 |
| BrainBERT | 8.36002e+03 | 1.72545e+02 | 2.063932 |
| Brant     | 5.16960e+02 | 3.80381e+00 | 0.735803 |

---

## HUP Dataset (alltrials, 59 channels, 536 trials max)

| Embedding | Mean | Std | COV (%) |
|-----------|------|-----|---------|
| Raw       | 2.81326e+13 | 4.48808e+09 | 0.015953 |
| Hand      | 1.52942e+21 | 3.23053e+19 | 2.112257 |
| EEGNet    | 1.37876e+01 | 1.08774e-06 | 0.000008 |
| BrainBERT | 4.59434e+03 | 2.63265e+01 | 0.573020 |
| Brant     | 1.06621e+03 | 4.67219e-04 | 0.000044 |

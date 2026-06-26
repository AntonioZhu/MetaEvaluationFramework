# Coefficient of Variation (COV) — 73mA Stimulation

COV = (sample std / mean) × 100%  
Each embedding was sampled over 50 runs × 100 trials (HUP) or 30 trials (SWEC).

---

## HUP Dataset (100 Trials, 50 runs)

| Embedding | Mean | Std | COV (%) |
|-----------|------|-----|---------|
| Raw       | 2.813001e+13 | 3.9616e+00 | 0.000000 |
| Hand      | 8.472794e+06 | 1.994679e+06 | 23.542175 |
| EEGNet    | 3.412756e-11 | 1.794130e-11 | 52.571193 |
| BrainBERT | 2.922759e+02 | 1.633477e+01 | 5.588823 |
| Brant     | 4.308793e-02 | 3.880790e-04 | 0.900668 |

---

## SWEC Dataset (30 Trials, 50 runs)

| Embedding | Mean | Std | COV (%) |
|-----------|------|-----|---------|
| Raw       | 3.819180e+13 | 3.134431e+06 | 0.000008 |
| Hand      | 6.945052e+06 | 2.253031e+04 | 0.324407 |
| EEGNet    | 1.984008e-05 | 1.518253e-05 | 76.524195 |
| BrainBERT | 6.352248e+01 | 1.048180e-01 | 0.165010 |
| Brant     | 5.567534e-02 | 2.170430e-03 | 3.898365 |

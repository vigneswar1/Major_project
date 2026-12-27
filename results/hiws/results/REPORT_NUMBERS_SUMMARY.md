# REPORT NUMBERS SUMMARY (v2)

Project: **Hiding in Wide Spheres** (`hiws`)

Config version: **2.1**  |  config hash: `7b938244785638ae`

Seeds: [42, 7, 123]  |  alpha: 0.05  |  epsilon: 0.995

Every number below is read from a saved `results/` CSV. Sections whose input is
missing are marked **not produced in this run**.

## 1. Data and cohort

**not produced in this run** — observations summary absent.

## 2. GATE 1 — detection ROC-AUC

| variant | ROC-AUC (mean) | std | realised FPR (mean) | n_pos | n_neg |
| --- | --- | --- | --- | --- | --- |
| ball_per_identity | n/a | n/a | n/a | n/a | n/a |
| ellipsoid_mondrian | n/a | n/a | n/a | n/a | n/a |
## 3. GATE 2 — calibration (realised FPR vs nominal alpha)

**not produced in this run** — `fpr_alpha_aggregate.csv` absent.

## 4. Ablation — six defence variants

| variant | ROC-AUC | std | PR-AUC | realised FPR | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ball_global | 0.7407 | 0.0141 | 0.1366 | n/a | 0.1120 | 0.0248 | 0.0403 |
| ball_mondrian | 0.7407 | 0.0141 | 0.1366 | n/a | 0.1120 | 0.0248 | 0.0403 |
| ellipsoid_global | 0.6951 | 0.0000 | 0.0921 | n/a | 0.0000 | 0.0000 | 0.0000 |
| ellipsoid_mondrian | 0.6951 | 0.0000 | 0.0921 | n/a | 0.0000 | 0.0000 | 0.0000 |
| ellipsoid_mondrian_v2_smoothed | 0.6951 | 0.0000 | 0.0921 | n/a | 0.0000 | 0.0000 | 0.0000 |
| ellipsoid_mondrian_v2_covfloor | 0.6951 | 0.0000 | 0.0921 | n/a | 0.0000 | 0.0000 | 0.0000 |
## 5. Attack vs defence

| detector | evasion rate | n attack nodes |
| --- | --- | --- |
| baseline (ball) | n/a | 11 |
| calibrated (ellipsoid) | n/a | 6 |
## 6. Forensic diagnostics and STRICT checklist

- forensic diagnostics: **not produced in this run**

**STRICT checklist:**

| item | status |
| --- | --- |
| 1 | satisfied |
| 2 | partial |
| 3 | satisfied |
| 4 | satisfied |
| 5 | satisfied |
| 6 | satisfied |

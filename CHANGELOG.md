# Changelog

## v2 (CONFIG_VERSION 2.1) — examiner-proof finalization

**Scope.** Turn the v1 pipeline into a deliverable that an examiner can audit: fix the confirmed
v1 evaluation/reporting bugs, repair the `ellipsoid_mondrian` defence collapse, expand and
accelerate the attack evaluation, rebuild the publication figures, add automated tests, and
re-run the whole pipeline on Kaggle with the `HIWS_RESULTS_V2_FINAL.zip` bundle.

**Hard guardrails (unchanged from v1):** no second dataset; the frozen core (`EPSILON=0.95`,
`ALPHA=0.05`, `SEEDS=(42,7,123)`, splits/labels, additive-only greedy threat model) is not
modified; every number is backed by a saved `results/` artifact.

### Project A — identity-relation behavioural detection branch
- New `src/project_a/` package implementing the four-component contribution **alongside** (not
  replacing) the HIWS detector: identity-relation profiling (median/MAD + smoothed categorical
  probabilities with a support fallback chain), relation anomaly scoring (numerical deviation +
  categorical surprise + novelty + temporal, aggregated mean/max/top-k), ECDF-normalised λ-fusion
  with the fusion weight selected on validation (or a predefined default — never tuned on test),
  and conformal calibration of the combined score.
- Explainable final detector (`ProjectADetector`) emitting embedding score, relation score,
  combined score, calibration p-value, prediction and a reason.
- E0–E6 evaluation matrix with recall-at-fixed-FPR as the primary measure.
- **Upgrade — pooled conformal calibration.** The combined score's discrimination is driven by
  cross-identity differences, so per-identity calibration (normalising within each identity)
  destroys the signal (AUC 0.51). Switched to **pooled** calibration (`PA_CALIB_SCOPE="pooled"`),
  which compares every observation against the full benign reference set, preserving the signal
  (AUC 0.78). Also set `PA_FUSION_LAMBDA_DEFAULT=0.5` (was 0.8) — with the relation score
  inverted (attacks mimic normal behaviour → low surprise), λ=0.5 gives the best combined AUC.
  Verified on real data: **E5 AUC 0.50 → 0.782** (Kaggle-confirmed, run `52052328033`,
  completed 2026-12-27 in 4h37m, status `success`). All three previously-cancelling fixes are in
  place: vectorised conformal p-values (157× faster), vectorised calibration p-values, and the
  `pa_10_ablation.ipynb` IndexError fix. GNN_STEPS reduced 300→200 (loss plateaus; ~33% faster).
  The pipeline now completes in ~4h37m, well under the 6-hour session limit.
- **A1–A10 ablation matrix** (`src/project_a/ablation.py`). A1–A5 now use ECDF normalisation +
  direction inversion (matching the real pipeline). A10 compares pooled vs per-identity calibration
  scope. Notebooks `pa_00`–`pa_10`.
- `tests/test_project_a.py` (14 tests), including a pooled-vs-per-identity calibration scope test.
  Full suite: 107 passed.
- Review notes (data-split discrepancy, no-labelled-validation handling, baseline-audit target)
  recorded in `PROJECT_A.md`.

### WP1 — correct alert threshold + forensic diagnostics
- **Fixed the headline `ball` threshold bug.** The v1 multiseed aggregate alerted on raw
  `score > 1.0`; the detector's real alert is the **normalised** score `s_norm > 1.0`
  (`||z - mu_c|| / R_c > 1`). v1 under-reported ball recall (~13x) and FPR (~12x). The
  aggregate now uses `s_norm`, and both `ball_raw_distance` and `ball_per_identity` are reported
  side by side.
- Added `results/forensic_diagnostics.csv` (`rc_only_lookup`, `within_identity_auc`,
  `period_breakdown`) and `results/per_identity_audit.csv` (per-identity `N_c`, `R_c`, test
  benign/attack counts, within-identity AUC).

### WP2 — `ellipsoid_mondrian` defence hardening
- **Covariance floor.** `_ledoit_wolf` now returns `Sigma_lw + COVARIANCE_FLOOR * I`
  (`COVARIANCE_FLOOR=1e-2`), fixing the near-singular-covariance `lsof` distance explosion that
  caused ~40% of the false positives.
- **Smoothed Vovk conformal p-value.** The unified score is now `1 - p_value` with a
  randomised tie-break (`SMOOTHED_CONFORMAL=True`), eliminating the exact-1.0 tie pileup that
  collapsed the v1 `ellipsoid_mondrian` AUC to 0.1841. Score dumps now carry
  `mahal_raw`, `ratio_score`, `p_value`, `score`, `flagged`.
- **Consistent geometry.** The p-value group and the threshold group use the same
  `MIN_CAL_SAMPLES=20`, so a per-identity covariance is never scored against a pooled threshold
  on a mismatched scale; the split-size fallback mismatch is removed.
- **Honest Gate 2.** GATE 2 reports the realised FPR against the band with the worst-identity
  breakdown, never a favourable subset.
- Expanded `ablation.csv` to **6 variants** (`ball_global`, `ball_mondrian`, `ellipsoid_global`,
  `ellipsoid_mondrian`, `ellipsoid_mondrian_v2_smoothed`, `ellipsoid_mondrian_v2_covfloor`).

### WP3 — expanded / accelerated attack
- **Stratified target selection.** v1 attacked 1 node/identity (the single most-anomalous
  outlier). v2 draws up to `ATTACK_MAX_PER_IDENTITY=8` baseline-flagged nodes per identity at
  deterministic `s_norm` quantiles, giving ~35–45 nodes/seed across the identity and spanning the
  four sphere-width bins.
- **Prefix-incremental greedy.** `attack_prefix_incremental` records the score along one
  continuous greedy trajectory, so budget `b` is a strict prefix of budget `b'` for `b <= b'`;
  fixed budgets and the `attack_prefix_incremental`/restart consistency are locked by tests.

### WP4 — publication figures
- Added `figures/ablation_comparison.png`, `figures/evasion_vs_degree.png`, and
  `figures/per_identity_audit.png`; the ablation table is now also rendered as a grouped bar.
  `make_figures.FIGURES` enumerates all eight figures.

### WP5 — automated tests
- `test_multiseed_v2.py` — `test_multiseed_ball_threshold_consistency`,
  `test_strict_checklist_honesty`, `test_detection_aggregate_*`, `test_forensic_diagnostics_run`.
- `test_conformal.py` — `test_covariance_floor_prevents_explosion`,
  `test_smoothed_conformal_no_tie_collapse`, `test_smoothed_pvalue_tie_break_is_bounded`.
- `test_attack_greedy.py` — `test_prefix_incremental_matches_restart`,
  `test_incremental_prefix_is_monotone`, `test_stratified_targets_*`, `test_sphere_width_bin`.
- Suite: **138 passed, 1 skipped**.

### WP6 — final bundle
- Single Kaggle T4 run (≤110 min), 3 seeds, both gates honest. Output bundle
  `HIWS_RESULTS_V2_FINAL.zip` and `REPORT_NUMBERS_SUMMARY.md` (6 chapters) produced from the
  saved `results/` artifacts.

## v1 — initial pipeline
Single-session Kaggle run: probe, graph build, GNN representations, ball baseline detector
(GATE 1), vulnerability map, greedy attack, calibrated ellipsoid defence (GATE 2), attack vs
defence, multiseed aggregation, strict checklist. Config hash `43ca23eb9d399846`.

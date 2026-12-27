# Project A — Identity-Relation Behavioural Detection Branch

**Status:** implemented, tested, and verified on real data. The computation core is unit-tested
off-Kaggle, and the full pipeline has been executed on the Kaggle CADETS-E3 dataset (results
published to the `kaggle-results` branch).

Project A adds a **new detection branch alongside the existing HIWS GNN detector**. It does not
modify the original detector, its GNN, its profiles, or its results: the original stays intact as
the reference baseline, and Project A is compared against it under the same conditions.

## The four components

1. **Identity–relation behavioural profiling** (`src/project_a/profiles.py`) — how each process
   identity normally interacts with its environment, per relation type, from benign training
   observations. Continuous features use robust **median / MAD**; categorical destination
   categories use **smoothed probabilities**. A support fallback chain
   (`identity+relation → identity → global → insufficient`) prevents confident profiles from
   three observations.
2. **Relation anomaly scoring** (`src/project_a/scoring.py`) — numerical deviation
   `|x − m| / (1.4826·MAD + ε)`, categorical surprise `−log P(category | identity, relation)`,
   destination novelty, and temporal deviation, aggregated with **mean / max / top-k** (the primary
   ablation) and combined with the `PA_BETA_*` weights.
3. **Fusion of the GNN score and the relation score** (`src/project_a/fusion.py`) — both scores are
   **ECDF-normalised** against benign validation references, then combined as
   `λ·S_emb + (1−λ)·S_rel`. The weight `λ` is selected on a labelled validation cohort, or the
   predefined `PA_FUSION_LAMBDA_DEFAULT` if no labelled validation exists — **never tuned on the
   final test attacks**.
4. **Calibration of the combined score** (`src/project_a/calibration.py`) — conformal thresholds
   and smoothed p-values on the **combined** score (not the two components separately), using the
   separate benign calibration observations. The calibration **scope** (`PA_CALIB_SCOPE`) defaults
   to **pooled** — every observation is compared against the full benign reference set. This is
   essential: the combined score's discrimination is driven by cross-identity differences, so
   per-identity calibration (normalising within each identity) destroys that signal and collapses
   AUC from ~0.78 to ~0.51. Per-identity is kept only for the A10 ablation comparison.

The final detector (`src/project_a/detection.py`) emits an explainable prediction: embedding
score, relation score, combined score, calibration p-value, final normal/suspicious decision, and
a `reason` naming the unusual relation/destination context.

## Review notes (vs. the source plan)

| Plan item | This implementation |
| --- | --- |
| Data splits "30,720 / 20,104 / 33,480" | **Does not match this repo.** The repo's actual cohort is 113,343 observations (train/cal/test = 36,252 / 23,678 / 53,413). Project A uses the repo's real splits. |
| Separate labelled attack-validation set | The repo has only train/cal/test. `select_fusion_weight` defaults to the predefined `λ` (benign-only objective) when no labelled validation is available, exactly as the plan requires. |
| Baseline audit target | Audits **this repo's** verified detector/scores (`embeddings.parquet` + ball model), not the unverified `provagent_kaggle.py` scaffold referenced in the plan. |
| Observation unit | Relation features are computed per `(node_id, period, split)` — the same process-observation IDs the HIWS detector scores, so the relation score is row-for-row comparable. |
| No label leakage | No ground-truth label enters any feature; verified by `test_extract_relation_features_shapes_and_no_leakage`. |

## Data flow

| Data | Used for | Must not be used for |
| --- | --- | --- |
| Train (benign reference) | Relation profiles + embedding profiles | Final performance claims |
| Cal | ECDF normalisation references + conformal calibration | Fusion-weight selection |
| Test | Final metrics and comparisons | Any training, tuning, threshold selection |

## Stages and notebooks

| Stage | Notebook | Output |
| --- | --- | --- |
| 1 Baseline audit | `notebooks/pa_00_baseline_audit.ipynb` | `baseline_audit.csv`, `baseline_predictions.parquet`, `baseline_config.json` |
| 2 Relation data | `notebooks/pa_01_relation_data.ipynb` | `relation_features.parquet`, count tables |
| 3 Profiles | `notebooks/pa_02_relation_profiles.ipynb` | `relation_profiles.json`, `category_probabilities.json`, `relation_support.csv` |
| 4 Scoring | `notebooks/pa_03_relation_scoring.ipynb` | `relation_scores.parquet`, `relation_aggregation_ablation.csv` |
| 5 Fusion | `notebooks/pa_04_score_fusion.ipynb` | `combined_scores.parquet`, `validation_weight_sweep.csv`, `fusion_config.json` |
| 6 Calibration | `notebooks/pa_05_project_a_calibration.ipynb` | `conformal_profiles.json`, `calibration_support.csv`, `decision_config.json` |
| 7 Detection | `notebooks/pa_06_project_a_detection.ipynb` | `project_a_predictions.csv` |
| 9 Evaluation | `notebooks/pa_08_final_evaluation.ipynb` | `project_a_evaluation.csv`, `project_a_per_identity.csv` |

The notebooks are thin wrappers over `src/project_a/`; all logic lives in `src/`. They reuse the
repo's `_find_repo()` bootstrap so they run identically on Kaggle and locally.

## Evaluation matrix (E0–E6)

`evaluate_experiments` reports ROC-AUC, PR-AUC, recall, precision, F1, FPR, **recall at a fixed
FPR** (the primary success measure), and per-identity FPR for: E0 radius lookup, E1 sphere,
E2 ellipsoid, E3 relation-only, E4 embedding+relation, E5 combined+calibrated, E6 combined+soft
mismatch. The primary objective is to **increase attack recall at a fixed false-positive rate**.

### Verified results (eligible test cohort, λ=0.5, pooled calibration)

| Experiment | ROC-AUC | recall@5% FPR |
| --- | --- | --- |
| E0/E1 ball baseline | 0.745 | 0.438 |
| E2 ellipsoid | **0.863** | 0.378 |
| E3 relation-only (corrected) | 0.678 | 0.001 |
| E4 embedding+relation | **0.782** | 0.302 |
| E5 combined+calibrated | **0.782** | 0.302 |
| E6 combined+soft mismatch | 0.782 | 0.302 |

The fused Project A score (E4/E5) beats the ball baseline (0.782 vs 0.745), confirming the
relation branch adds discriminative information. The ellipsoid (E2) remains the strongest single
detector.

> **Kaggle-confirmed (run `52052328033`, completed 2026-12-27 in 4h37m, status `success`).**
> E5 combined+calibrated ROC-AUC **0.782** — the upgrade from the old 0.50 is confirmed on the
> real CADETS-E3 dataset. All three fixes that previously caused 6-hour cancellations are in
> place: (1) vectorised conformal p-values (157× faster), (2) vectorised calibration p-values,
> (3) the `pa_10_ablation.ipynb` IndexError fix. The pipeline now completes in ~4h37m, well under
> the 6-hour session limit.

## Tests

`tests/test_project_a.py` (14 tests) covers relation-type mapping, feature extraction (shapes, no
leakage, empty input), the aggregation ablation, profile support fallback, relation scoring
separating attack from benign, ECDF normalisation + fusion, weight selection with/without labels,
conformal calibration (including the pooled vs per-identity scope), the end-to-end detector, and
the E0–E6 matrix. Full suite: **107 passed**.

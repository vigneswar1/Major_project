# Hiding in Wide Spheres (hiws)

An audit-and-hardening study of **identity–behaviour binding** in process-intrusion detectors (PIDS).

We take a per-identity hypersphere detector — for a process with claimed identity `c` and embedding
`z`, the score is `||z − μ_c|| / R_c` and the node is flagged when it exceeds `R_c` — and ask the
question no published work has: **what happens when an attacker who knows `μ_c` and `R_c` is allowed
to add benign events typical of identity `c`?** The project audits how wide those spheres really are,
builds an identity-aware greedy evasion attack against them, then tests whether a calibrated defence
(Mahalanobis ellipsoid + per-identity split-conformal) actually holds.

Dataset: DARPA CADETs engagement 3 (Kaggle `vasavigneswar/provagent-cadets-e3`, ~18 GB of CDM18
JSON-line logs). Ground truth: the *reapr* relabelling (`cadets_labels.csv`, sha256 pinned in
`src/config.py`).

The written report / paper draft is `REPORT.md` (abstract, methods, measured results, baseline
comparison, limitations, reproducibility). `paper/outline.md` is the structural scaffold it was
built from.

## Repository layout

```
src/                    importable pipeline (the single source of truth is src/config.py)
  config.py             every constant: paths, seeds, split timestamps, EPSILON, ALPHA, budgets
  io_utils.py           artefact manifest, safe resolve_artifact(), mirror_to_repo(), logging
  data/     probe.py  build_graph.py  labels.py  splits.py  identity.py  observations.py
  repr/     tokens.py  gnn.py         embed.py
  detector/ ball.py    ellipsoid.py   conformal.py
  attack/   propagation.py  pool.py    greedy.py  evaluate_attack.py
  analysis/ vulnerability_map.py
  eval/     metrics.py  gates.py  strict.py  multiseed.py
  figures/  make_figures.py
notebooks/               thin Kaggle wrappers, one per stage
tests/                   CPU-only unit tests on synthetic fixtures (run in CI)
results/ figures/        committed outputs (small CSVs + PNGs)
paper/outline.md         section-by-section paper outline
AGENT_INSTRUCTIONS.md    the build spec
PROJECT_CONTEXT.md       durable project dossier (verified numbers, correctness audit)
```

## Local run (CPU only, no dataset)

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pytest tests/            # 60+ tests, all on synthetic fixtures, ~1 s
```

The tests encode the three correctness properties that broke in the first attempt: GATE 1 detector
orientation, GATE 2 conformal coverage, and strict attack-evasion accounting. They need no data, no
GPU, no network.

## Kaggle run order

The full pipeline needs the ~18 GB dataset and a GPU. The recommended path is the **single-session
orchestrator**, `notebooks/00_run_all.ipynb`.

**Why one orchestrator.** Every `kaggle kernels push` starts a fresh session and `/kaggle/working`
is wiped between separate kernels, and the stages hand off through files in that shared folder.
Pushing each stage as its own kernel loses the previous stage's output. `00_run_all.ipynb` runs
stages 01→09 in **one** kernel session (via papermill), preserving the shared
`/kaggle/working/hiws` folder, and stops the chain if any stage — or either gate — fails.

The full manual order, for reference, is the notebooks below **run in this order** on Kaggle (attach
the dataset `provagent-cadets-e3`; set `HIWS_KAGGLE_INPUT` if the input path differs):

Each notebook auto-discovers the repo root by searching for `src/config.py` — in the working
directory, in a parent of it, or anywhere under `/kaggle/input` / `/kaggle`. So it works whether
you extract the repo zip into the working directory **or** upload the repo as an input dataset
(e.g. `/kaggle/input/hiws_report/src`). The notebook prints the resolved `repo root:` at startup.
Every notebook also honors an explicit `HIWS_REPO_ROOT` env override (wins when `src/config.py` is
present there), which the orchestrator sets so the repo path is pinned deterministically.

For the complete, copy-pasteable agent-driven run (API token, kernel-folder assembly, GPU push,
poll/pull, Drive upload, limits, troubleshooting), see **`KAGGLE_AGENT_RUN.md`**.

| # | notebook | produces | must show |
|---|----------|----------|-----------|
| 01 | `01_probe.ipynb` | dataset/structure probe, GT audit | counts |
| 02 | `02_build_graph.ipynb` | `nodes.parquet`, `edges.parquet` | schema |
| 03 | `03_representations.ipynb` | tokens, Word2Vec, GNN, `embeddings.parquet` | loss curve |
| 04 | `04_detector_baseline.ipynb` | ball model, ROC-AUC | **`GATE 1 PASSED`** |
| 05 | `05_vulnerability_map.ipynb` | `results/target_identities.csv`, figures | ranked target list |
| 06 | `06_attack.ipynb` | `results/attack_<dataset>.csv` | evasion vs budget |
| 07 | `07_defense.ipynb` | ellipsoid + conformal, FPR | **`GATE 2 PASSED`** |
| 08 | `08_attack_vs_defense.ipynb` | re-attack evasion drop, `results/ablation.csv` | evasion drop |
| 09 | `09_multiseed_seed42_7_123.ipynb` | mean±std over seeds, `results/strict_checklist.csv` | STRICT table |
| 10 | `10_second_dataset.ipynb` | stretch: THEIA rerun | core finding |

**Do not proceed past a failed gate.** If GATE 1 fails, debug in this order: wrong centroid (node
scored against a global/other `μ`), wrong identity label (normalisation mismatch between fit and
score), inverted sign. If GATE 2 fails, the Mondrian conformal step is broken — recompute the
threshold from the *same* score it thresholds.

## The two hard gates

- **GATE 1** (end of Stage 04): on the test set, `ROC-AUC(score, attack_label) ≥ 0.70`. A value
  below 0.5 means attacks are scored as more normal than benign — a bug, not a finding.
- **GATE 2** (inside Stage 07): on held-out benign data, realised FPR within the accepted band. The
  first attempt saw 0.28–0.60 with `sleep` ≈ 1.0 — a broken conformal step (thresholds calibrated on
  a different score than they thresholded). The fix pins calibration to the statistic; the remaining
  overshoot is distribution shift, reported honestly.

**Measured on the real-data run (2026-11-27, seeds 42/7/123):** GATE 1 ROC-AUC
**0.8644 / 0.8592 / 0.8622**; GATE 2 realised FPR **0.0893 / 0.0814 / 0.0849** (accept band
0.02–0.12; worst per-identity FPR 1.000 for `find`/`pkg`/`alpine`, an honest distribution-shift
result). The earlier 0.9275-vs-0.650 AUC contradiction is resolved: 0.9275 was an artefact; the
global-density detector scores ≈0.86 and the identity-conditioned normalized score ≈0.66. Full
tables: `paper/outline.md` and `PROJECT_CONTEXT.md` §9.

## Honesty rules

- Never fabricate a metric or figure. Values that can only come from a Kaggle run are now measured
  and recorded in `paper/outline.md` and `PROJECT_CONTEXT.md` §9 (source: `HIWS_RESULTS_FINAL.zip`).
- `contaminated` nodes are excluded from both positives and negatives (Section 2.3).
- Attack evasion counts **only** nodes flagged at baseline that are inside the sphere after the
  attack, with original and injected endpoints tracked separately (Section 2.6).

## Working rules

One milestone per PR, small reviewable diffs. Prefer refactoring working code over rewriting. The
Stage 1/2 CDM18 parsing is correct — it was refactored, not rewritten. Where the spec conflicts with
existing code, the spec wins and the conflict is flagged.

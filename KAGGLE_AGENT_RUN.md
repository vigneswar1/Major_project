# Running the Hiding-in-Wide-Spheres pipeline on Kaggle via the API (agent instructions)

This document is written for an **automation agent** that uses the user's Kaggle API credentials to
run the pipeline end to end on Kaggle, then bring the results back and upload them to Google Drive.

The pipeline is a set of thin notebooks in `notebooks/` plus an importable `src/` package. All
logic lives in `src/`; the notebooks only wire stages together. The **HIWS** stages are
`01_probe` → `02_build_graph` → `03_representations` → `04_detector_baseline` → `05_vulnerability_map`
→ `06_attack` → `07_defense` → `08_attack_vs_defense` → `09_multiseed_strict`. Two notebooks print
hard gates: **04 → GATE 1** (ROC-AUC ≥ 0.70) and **07 → GATE 2** (realised FPR 0.03–0.08). A failed
gate stops the HIWS pipeline.

After the HIWS pipeline completes, the orchestrator runs the **Project A** branch
(`pa_00_baseline_audit` → `pa_08_final_evaluation`): an identity-relation behavioural detection
branch added alongside (not replacing) the HIWS detector. The Project A stages run with **tolerant
error handling** — a Project A stage failure is reported but does not abort the chain, so the
completed HIWS results are never masked. See `PROJECT_A.md` for the method.

---

## 1. Prerequisites

The agent needs, on the machine it runs from:

1. **Python 3.9+** and the **`kaggle` CLI** (`pip install kaggle`).
2. **A Kaggle API token** — the user creates one at `https://www.kaggle.com/settings/api`. It yields
   a **username** and a **key**. Configure them either:
   - as a config file at `~/.kaggle/kaggle.json`:
     ```json
     {"username": "<USERNAME>", "key": "<API_KEY>"}
     ```
     (chmod 600), or
   - as environment variables: `KAGGLE_USERNAME` and `KAGGLE_KEY`.
3. **The repo files** — either the user's working copy, or extracted from `hiws_repo.zip` on Drive.
   The agent must have the directory containing `src/`, `notebooks/`, `tests/`, `requirements.txt`.
4. **Google Drive access** for the final upload (the user's agent already has this).

Verify authentication before anything else:

```bash
kaggle --version
kaggle auth whoami        # prints the authenticated username
kaggle kernels list       # should list the user's kernels without error
```

If `kaggle auth whoami` fails, stop and tell the user the Kaggle API token needs fixing.

---

## 2. The one critical design constraint (read this first)

**Every `kaggle kernels push` starts a fresh session, and `/kaggle/working` is wiped between
separate kernels.** The stages hand off to each other through **files written to the shared folder
`/kaggle/working/hiws/`** (e.g. stage 02 writes `processed/nodes.parquet`; stage 03 reads it). If
you push each stage as its **own** kernel, each kernel gets a wiped working directory and the next
stage will not find the previous stage's output.

Therefore: **run the whole pipeline in ONE kernel session.** The repo ships
`notebooks/00_run_all.ipynb`, an orchestrator that runs stages 01→09 (HIWS) then the Project A
stages `pa_00`→`pa_08` in a single session via `papermill`, preserving the shared folder. Push that
one kernel; do **not** push the stages individually.

The orchestrator stops the chain if any stage raises — which includes a failed gate (the gate
notebooks call `raise SystemExit` on failure), so "stop on failed gate" is enforced automatically.

---

## 3. Prepare the kernel folder

`kaggle kernels push -p <FOLDER>` uploads everything in `<FOLDER>` and runs the kernel named in
`kernel-metadata.json`. The folder must contain:

- `00_run_all.ipynb` (the orchestrator) — **or** any single stage notebook if you want to run one
  stage at a time (but see §2 — one-at-a-time loses cross-stage output unless you use one session).
- the full `src/` tree (so `from src import ...` resolves inside the kernel).
- `notebooks/` (the orchestrator executes the stage notebooks from here via papermill).
- `kernel-metadata.json`.

Example — assemble the folder from the repo root:

```bash
KERNELS=/tmp/hiws_kernel
rm -rf "$KERNELS" && mkdir -p "$KERNELS"

# copy the orchestrator and the source tree the kernel needs
cp notebooks/00_run_all.ipynb "$KERNELS/"
cp -r src "$KERNELS/src"
cp -r notebooks "$KERNELS/notebooks"          # stage notebooks the orchestrator runs

cat > "$KERNELS/kernel-metadata.json" << 'EOF'
{
  "id": "<USERNAME>/hiws-pipeline",
  "title": "Hiding in Wide Spheres - full pipeline",
  "code_file": "00_run_all.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": ["vasavigneswar/provagent-cadets-e3"],
  "machine_shape": "NvidiaTeslaT4"
}
EOF
```

Field notes:

- **`id`** — `<USERNAME>/<slug>`. Use a stable slug like `hiws-pipeline`. Re-pushing the same `id`
  creates a new version of the same kernel (handy for re-runs).
- **`enable_gpu`** — `true`. Stage 03 (GNN training) needs the GPU. The whole orchestrator runs on
  the GPU machine; the CPU stages simply run there too. This consumes GPU quota (see §7).
- **`enable_internet`** — `true`. Stage 01 downloads the ground-truth label file from GitHub; the
  orchestrator may also `pip install papermill` if it is ever missing.
- **`dataset_sources`** — the CADETs dataset, in `owner/slug` form. This mounts it at
  `/kaggle/input/provagent-cadets-e3` (and `/kaggle/input/datasets/vasavigneswar/provagent-cadets-e3`),
  which `src.data.probe.discover_parts()` searches. If your dataset is mounted under a different
  path, set `HIWS_KAGGLE_INPUT` (see §8).
- **`machine_shape`** — `NvidiaTeslaT4` (T4 x2, the default GPU). Alternatives: `NvidiaL4`,
  `TpuV5E8`, `TpuV6E8`. You can also pass `--accelerator GPU_T4` on the push command.

**Do not** add the repo itself to `dataset_sources` — `src/` is bundled in the kernel folder, not
needed as a dataset.

---

## 4. Push (this uploads AND starts the run)

```bash
kaggle kernels push -p "$KERNELS" --accelerator GPU_T4 -t 43200
```

- `-t 43200` sets a 12-hour wall-clock cap (Kaggle's max session is 12 h). The full pipeline is
  roughly 1.5–2.5 h for one seed, well within this.
- The push command returns immediately with a version number; execution happens remotely.

---

## 5. Poll status and pull outputs

The kernel slug is `<USERNAME>/hiws-pipeline`. Poll until it reaches a terminal state:

```bash
SLUG="<USERNAME>/hiws-pipeline"

# status: "inProgress", "complete", "error", "canceled"
kaggle kernels status "$SLUG"

# full logs (useful when a stage fails)
kaggle kernels logs "$SLUG" -f /tmp/hiws_run.log

# download everything written to /kaggle/working (results/, figures/, parquet, etc.)
mkdir -p /tmp/hiws_outputs
kaggle kernels output "$SLUG" -p /tmp/hiws_outputs
```

`kaggle kernels output` downloads the kernel's saved output files into the given folder. The
pipeline writes its small CSVs to `results/` and figures to `figures/` (both mirrored into the
repo checkout under `/kaggle/working/hiws/`), plus the large parquet/npy artifacts. Inspect
`/tmp/hiws_outputs` to confirm the gate results and result CSVs are present.

**Success criteria** — before declaring the run good, confirm in the logs / outputs:

- `GATE 1 PASSED` appears (from stage 04), with its measured ROC-AUC.
- `GATE 2 PASSED` appears (from stage 07), with its measured realised FPR.
- `HIWS PIPELINE COMPLETE` appears after the HIWS stages.
- `PROJECT A COMPLETE` appears after the Project A stages (lists the stages that ran).
- `results/` contains at least: `target_identities.csv`, `attack_hiws.csv`,
  `attack_defended_hiws.csv`, `ablation.csv`, `strict_checklist.csv`, and the multiseed aggregate.
- `results/` also contains the Project A outputs: `baseline_audit.csv`,
  `relation_aggregation_ablation.csv`, `project_a_predictions.csv`, `project_a_evaluation.csv`,
  `project_a_per_identity.csv`; and `artifacts/` (or the artifact root) contains
  `relation_features.parquet`, `relation_scores.parquet`, `combined_scores.parquet`,
  `fusion_config.json`, `conformal_profiles.json`.

If the log shows `HIWS PIPELINE STOPPED at <stage>` or a `PapermillExecutionError` in a HIWS
stage, the run failed at that stage. Read the traceback in `kaggle kernels logs`, fix the cause
(or report it to the user), and re-push. A `PROJECT A FAILED stages: [...]` line means the HIWS
pipeline succeeded but one or more Project A stages failed — the HIWS results are still valid;
inspect the Project A traceback separately.

---

## 6. Upload results to Google Drive

After a successful run, upload the results and figures to Drive so the user can retrieve them. The
agent's Drive tool can upload files from the local machine:

- `results/*.csv` — detection metrics, vulnerability map + target list, attack results,
  ablation, multiseed aggregates, STRICT checklist, **plus the Project A outputs**
  (`baseline_audit.csv`, `relation_aggregation_ablation.csv`, `project_a_predictions.csv`,
  `project_a_evaluation.csv`, `project_a_per_identity.csv`).
- `figures/*.png` — the publication figures.
- The Project A artifacts under the artifact root (`relation_features.parquet`,
  `relation_scores.parquet`, `combined_scores.parquet`, `fusion_config.json`,
  `conformal_profiles.json`, `relation_support.csv`, `calibration_support.csv`).
- Optionally the full output folder `/tmp/hiws_outputs` as a zip for the large parquet/npy
  artifacts (notebook outputs can be large; compress before uploading).

Upload each file (or a zip of the results + figures) to the user's Drive and report the Drive
links. Do not fabricate any metric — only upload what the run actually produced.

---

## 7. Limits and pitfalls

- **GPU quota** — Kaggle gives a finite weekly GPU quota (default ~30 h/week, visible at
  `https://www.kaggle.com/me/account`). A full one-seed run uses roughly 0.5–1 h of it. If you hit
  quota, wait or split the run; do not loop retries that burn quota.
- **12-hour session cap** — set `-t` below it and have long stages save incrementally. The
  orchestrator's `-t 43200` is at the cap; lower it if you add more seeds.
- **Rate limits (HTTP 429)** — back off and retry with a delay if `kaggle kernels status` is
  throttled.
- **Idle timeout** — interactive sessions die after ~20 min idle, but an actively-running kernel is
  fine. The orchestrator runs continuously, so this does not apply mid-run.
- **`/kaggle/working` is the only persistent output folder** — all pipeline artifacts are written
  there; that is why §2 mandates a single session.
- **Fresh kernel ≠ fresh data** — the attached dataset persists across kernels, but the working
  directory does not. Do not rely on cross-kernel file handoff.

---

## 8. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'src'` | repo not bundled in the kernel folder | ensure `src/` is copied into the kernel folder (§3) |
| `missing required upstream artefact ... produced by 02_build_graph` | a stage ran before its producer, or across sessions | run the whole pipeline via `00_run_all.ipynb` in one session (§2) |
| `could not locate repo root` | `src/config.py` not found | bundle `src/` in the kernel folder; the finder also searches `/kaggle/input`, `/kaggle/working` |
| dataset not found by `probe.discover_parts()` | dataset mounted at a non-default path | set `HIWS_KAGGLE_INPUT` to the mount root, or add the correct `dataset_sources` slug |
| `GATE 1 FAILED` | detector orientation/label bug | stop; do not run later stages. Debug centroid, identity normalisation, sign (see README) |
| `GATE 2 FAILED` | conformal calibration bug | stop. Recompute the threshold from the same score it thresholds |
| `PapermillExecutionError` at stage N | stage N raised | read `kaggle kernels logs`, fix, re-push |

To set `HIWS_KAGGLE_INPUT` for a run, add it to the kernel's environment. With the CLI you can pass
it via the metadata's `env` or set it in the orchestrator; the simplest is to add a line to the
orchestrator's setup cell before `io_utils.ensure_dirs()`:

```python
os.environ.setdefault("HIWS_KAGGLE_INPUT", "/kaggle/input")
```

(`src/config.py` already reads `HIWS_KAGGLE_INPUT`, `HIWS_KAGGLE_WORKING`, `HIWS_ARTIFACT_ROOT`,
`HIWS_RESULTS_DIR`, `HIWS_FIGURES_DIR`, and `HIWS_REPO_ROOT` from the environment.)

---

## 9. One-command summary for the agent

```bash
# 0. auth (username/key already configured)
kaggle auth whoami

# 1. build the kernel folder (orchestrator + src + notebooks + metadata)  [§3]
# 2. push and run                                                           [§4]
kaggle kernels push -p /tmp/hiws_kernel --accelerator GPU_T4 -t 43200

# 3. poll until terminal, then pull outputs                                [§5]
kaggle kernels status  <USERNAME>/hiws-pipeline
kaggle kernels output <USERNAME>/hiws-pipeline -p /tmp/hiws_outputs

# 4. confirm GATE 1 PASSED, GATE 2 PASSED, PIPELINE COMPLETE in the logs
# 5. upload results/ + figures/ to Google Drive                            [§6]
```

That is the complete, correct, agent-driven run.

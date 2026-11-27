# AGENT_INSTRUCTIONS.md

End-to-end build spec for the coding agent working in this repository.
Read this whole file before writing code. Follow it exactly. Where it says
MUST, treat it as a hard requirement with an acceptance check.

---

## 0. What this project is (objective and framing)

We are building **an audit-and-hardening study of identity-behavior binding**
in provenance-based intrusion detection (PIDS), on the DARPA CADETS-E3 dataset,
extended to a second dataset.

The base system we probe (ProvAgent, an unreviewed 2026 preprint) models each
process identity `c` as a hypersphere in embedding space with centroid `mu_c`
and radius `R_c`, and flags a node when its embedding `z` lies outside the
sphere of its claimed identity, i.e. `||z - mu_c|| > R_c`.

**Our contribution is NOT a new detector.** The PIDS field in 2025-2026 no
longer rewards new architectures; it rewards rigor and robustness. Our
contribution is three things, measured honestly:

1. A **vulnerability map** of the per-identity hypersphere detector: which
   identities are easy to hide in, and why.
2. An **identity-aware adaptive attack** that exploits those identities, which
   no prior attack targets.
3. A **calibrated defense** (per-identity Mahalanobis ellipsoid + conformal
   thresholds) with a provable false-positive-rate behaviour, re-tested against
   the adaptive attack.

The whole thing is wrapped in a **strict evaluation protocol**. Every headline
number must be reproducible and must survive the two hard gates in Section 3.

Primary target: a conclusive, high-quality B.Tech major project. Secondary
target (stretch milestones, clearly marked): a workshop/poster and then a
journal submission.

---

## 1. Execution model (important — read this)

The full pipeline needs the ~18 GB dataset and a GPU/large-RAM runtime. That
runs on **Kaggle**, driven by a human, not in repo CI.

Therefore your job as the coding agent is:

- Write and refactor all code into clean, importable modules under `src/`.
- Make every notebook a **thin wrapper** that imports from `src/` and runs one
  stage. No logic lives only in a notebook.
- Write **unit tests that run in CI on tiny synthetic fixtures** (no real data,
  no GPU). These tests encode the correctness properties that broke in the
  first attempt (see Section 10).
- Keep a single source of truth for all constants in `src/config.py`.
- Keep the repository reproducible, documented, and committed in small,
  reviewable steps (one milestone per PR where possible).

You do NOT need to run the heavy pipeline yourself. The human runs the
notebooks on Kaggle and reports back whether each **gate** passed. Design the
code so the gate result is printed clearly at the end of the relevant notebook.

Never fabricate results, figures, or metric values. If a value can only come
from a Kaggle run, leave a clearly marked `TODO(run-on-kaggle)` and the code
that will produce it.

---

## 2. Non-negotiable definitions (do not drift from these)

Put these in `src/config.py` and reference them everywhere. Changing them later
invalidates results, so fix them once.

### 2.1 The detector (the spine of the whole project)

For a process observation with claimed identity `c` and embedding `z`:

- score `s(z, c) = euclidean_distance(z, mu_c)`
- normalized score `s_norm = s / R_c`
- the node is FLAGGED (predicted attack) when `s > R_c`, i.e. `s_norm > 1`.

Where:

- `mu_c` = mean embedding over **benign** observations of identity `c` drawn
  from the **train + calibration** split only.
- `R_c` = the `EPSILON`-quantile of `{ ||z_i - mu_c|| : i benign, identity c }`.
  Use `EPSILON = 0.95` (95th percentile) unless told otherwise. Fix it now.
- If identity `c` has fewer than `MIN_IDENTITY_SAMPLES` benign observations
  (default 30), fall back to a **pooled** model: global `mu_pool`, `R_pool`.

Scoring must always use the centroid of the node's OWN claimed identity (or the
pooled fallback). Never score an attack node against the global centroid when a
per-identity centroid exists. (This was the first-attempt bug.)

### 2.2 Data splits

- Strictly chronological: `train` < `calibration` < `test` in wall-clock time.
- Calibration is benign days AFTER training and BEFORE test.
- Fix the split boundary timestamps in `config.py`. Never move them to improve
  a metric.

### 2.3 Populations and labels

- Positives = ground-truth `attack` nodes.
- Negatives = nodes in the test window that are neither `attack` nor
  `contaminated`.
- `contaminated` nodes are EXCLUDED from both positives and negatives. State
  this in the paper. (They are poison-adjacent and neither clean nor labelled
  attack.)
- Record the exact label source and file hash.

### 2.4 Metrics

- Detection: ROC-AUC, PR-AUC, and precision / recall / FPR at the fixed
  threshold.
- Calibration: realised false-positive rate (pooled and per-identity).
- Attack: **evasion rate** = fraction of *baseline-detected* attack nodes
  pushed inside the ball within budget `k` (see Section 2.6).
- Report top-B precision/coverage as well (B in {10, 100, 1000}); it is what
  reviewers in this subfield now expect.

### 2.5 Threat model (for the attack)

- The attacker knows `mu_c` and `R_c`.
- The attacker may only ADD benign events typical of the claimed identity `c`
  (extra READ / WRITE / CONNECT to files and sockets that identity normally
  touches).
- The attacker may NOT delete or alter malicious events.
- Search is black-box and greedy; re-embedding uses the trained GNN at
  inference only (no gradients).
- Budgets: fixed `k in {1, 2, 5, 10, 20, 50}` and degree-scaled fractions of
  the node's own event count.

### 2.6 Attack-evaluation rule (credibility-critical — do not skip)

The PIDS literature (Bilot et al. 2025; Moon et al. 2026) warns that padding a
graph can raise alerts WITHOUT real evasion, and that an alert on a padded
labelled node does not prove the original payload was detected. Therefore:

- The evasion **denominator** is only attack nodes that were FLAGGED at baseline
  (`s > R_c` before the attack). A node already inside its sphere cannot be
  "evaded" and MUST be excluded.
- A node counts as **evaded** only if it was flagged before AND is inside the
  ball after (`s <= R_c`) within budget `k`.
- Track the original malicious endpoints separately from injected benign ones.
  Renewed coverage of a padded process is NOT evasion.

---

## 3. The two hard gates (the project lives or dies here)

These are the two failure points of the first attempt. Each notebook that
produces a gate MUST print `GATE PASSED` / `GATE FAILED` with the measured
value, and the pipeline must not proceed past a failed gate.

### GATE 1 — Detector correctness (end of Stage 04)

On the test set, `ROC-AUC(score, attack_label)` MUST be clearly above 0.5
(target: >= 0.70, and in the ballpark of the base paper). ROC-AUC below 0.5
means attacks are scored as more normal than benign — a sign/label bug, not a
finding. If GATE 1 fails, debug in this order:

1. Wrong centroid: node scored against global/other `mu` instead of its own
   `mu_c`.
2. Wrong identity label: `c` used to score differs from the `c` used to build
   `mu_c` (check identical lowercase + basename normalisation on both sides).
3. Inverted sign: score or label flipped.

A unit test (Section 9, `test_detector.py`) must assert the orientation on
synthetic data so this cannot regress.

### GATE 2 — Calibration (inside Stage 07)

On held-out benign data, the realised false-positive rate MUST be close to the
nominal `ALPHA = 0.05` (accept 0.03-0.08 pooled; no identity may sit near 1.0).
The first attempt had FPR 0.28-0.60 with `sleep` ~ 1.0 — that is a broken
conformal step. A unit test (`test_conformal.py`) must assert coverage on
synthetic exchangeable data.

---

## 4. Target repository layout (create/refactor to this)

```
Major_project/
  README.md                      # updated: what the project is, how to run
  AGENT_INSTRUCTIONS.md          # this file
  requirements.txt
  src/
    config.py                    # SINGLE source of truth: paths, seeds,
                                 #   split timestamps, EPSILON, ALPHA,
                                 #   MIN_IDENTITY_SAMPLES, budgets
    data/
      probe.py                   # dataset discovery + CDM18 structure probe
      build_graph.py             # streaming CDM18 -> nodes.parquet, edges.parquet
      labels.py                  # ground-truth load, label policy (2.3)
    repr/
      tokens.py                  # event tokens + Word2Vec
      gnn.py                     # 2-layer GNN + InfoNCE training
      embed.py                   # combine h0 + GNN -> final z, write parquet
    detector/
      ball.py                    # per-identity ball: fit mu_c/R_c, score (2.1)
      ellipsoid.py               # Mahalanobis + Ledoit-Wolf shrinkage
      conformal.py               # Mondrian per-identity split-conformal
    attack/
      pool.py                    # benign-edge pool per identity
      greedy.py                  # greedy additive attack: agnostic/aware
      evaluate_attack.py         # evasion accounting per rule 2.6
    analysis/
      vulnerability_map.py       # R_c, N_c, entropy, evasion-capacity, confusion
    eval/
      metrics.py                 # ROC-AUC, PR-AUC, FPR/recall@thr, top-B
      strict.py                  # STRICT checklist assertions (Section 7)
      multiseed.py               # aggregate mean/std/range over seeds
    figures/
      make_figures.py
  notebooks/                     # thin Kaggle wrappers, one per stage
    01_probe.ipynb
    02_build_graph.ipynb
    03_representations.ipynb
    04_detector_baseline.ipynb   # prints GATE 1
    05_vulnerability_map.ipynb
    06_attack.ipynb
    07_defense.ipynb             # prints GATE 2
    08_attack_vs_defense.ipynb
    09_multiseed_strict.ipynb
    10_second_dataset.ipynb      # stretch: THEIA
  tests/
    conftest.py                  # tiny synthetic fixtures
    test_detector.py             # GATE 1 property on synthetic data
    test_conformal.py            # GATE 2 coverage on synthetic data
    test_attack_eval.py          # evasion accounting correctness (2.6)
    test_config.py               # single-source-of-truth / split ordering
  results/                       # csv outputs (committed, small)
  figures/                       # png outputs (committed)
  paper/
    outline.md                   # section-by-section outline (Section 8)
```

Migrate the existing seven Kaggle notebooks into this structure: move their
logic into `src/` modules, keep thin notebook wrappers. Preserve the working
Stage 1/2 parsing — it is correct. Do not rewrite the graph builder from
scratch; refactor it.

---

## 5. Milestones (ordered; each is one PR with acceptance criteria)

Mark milestones M0-M6 as CORE (required for a strong B.Tech project). M7-M8 are
STRETCH (workshop/journal).

### M0 — Scaffolding (CORE)
- Create the repo layout, `config.py`, `requirements.txt`, `tests/` skeleton.
- Move existing notebook logic into `src/` modules without behaviour change.
- Acceptance: `pytest` runs; `import src...` works; notebooks import from `src`.

### M1 — Data + graph (CORE)
- `data/probe.py`, `data/build_graph.py`, `data/labels.py`.
- Acceptance: node/edge parquet schema documented; label policy from 2.3
  implemented; `test_config.py` asserts split timestamps are ordered.

### M2 — Representations (CORE)
- `repr/tokens.py`, `repr/gnn.py`, `repr/embed.py`. Final `z = normalize(h0 +
  gnn)`.
- Acceptance: embedding writer produces one row per observation with
  `node_id, uuid, identity, period, split, label, n_events, z00..z31`.

### M3 — Baseline detector + GATE 1 (CORE)
- `detector/ball.py`: fit `mu_c`, `R_c` on train+cal benign; pooled fallback;
  score test set.
- `notebooks/04_detector_baseline.ipynb` prints ROC-AUC and `GATE 1`.
- Acceptance: `test_detector.py` passes (orientation property). Human confirms
  GATE 1 on Kaggle before M5/M6 proceed.

### M4 — Vulnerability map (CORE)
- `analysis/vulnerability_map.py`: per-identity `R_c`, `N_c`, behavioural
  entropy, evasion-capacity = `R_c / dist(mu_c, nearest other centroid)`;
  identity-confusion matrix; `R_c`-vs-`N_c` scatter.
- Output: a ranked **target list** of wide-sphere / high-evasion-capacity
  identities, saved to `results/target_identities.csv`, consumed by M5.
- Acceptance: target list is produced and sorted; figure saved.

### M5 — Adaptive attack (CORE)
- `attack/pool.py`, `attack/greedy.py`, `attack/evaluate_attack.py`.
- Attack only baseline-detected nodes; prioritise the M4 target list;
  implement agnostic and aware strategies; budgets per 2.5.
- Evaluate strictly per 2.6 (detected-before AND inside-after; original vs
  injected endpoints separated).
- Output: `results/attack_<dataset>.csv` with per-node, per-budget, per-strategy
  rows; evasion-rate-vs-budget and evasion-vs-sphere-width aggregates.
- Acceptance: `test_attack_eval.py` passes. Sanity: aware >= agnostic evasion
  at equal budget on wide-sphere identities (report, don't assume).

### M6 — Calibrated defense + GATE 2, then re-attack (CORE)
- `detector/ellipsoid.py` (Mahalanobis + Ledoit-Wolf), `detector/conformal.py`
  (Mondrian per-identity split-conformal, pooled fallback, soft identity check
  via conformal p-value).
- `notebooks/07_defense.ipynb` prints realised FPR and `GATE 2`.
- `notebooks/08_attack_vs_defense.ipynb` re-runs M5's attack against the
  defended detector and reports evasion drop.
- Ablation: ball vs ellipsoid, global vs per-identity conformal.
- Acceptance: `test_conformal.py` passes; human confirms GATE 2 on Kaggle;
  ablation table saved to `results/ablation.csv`.

### M7 — Strict multi-seed evaluation (CORE-ish; do it even for B.Tech)
- `eval/multiseed.py`: aggregate mean / std / range over seeds 42, 7, 123 for
  every headline number.
- `eval/strict.py`: assert the STRICT checklist (Section 7) and emit a
  compliance table to `results/strict_checklist.csv`.
- Acceptance: all headline numbers carry mean +/- std; checklist emitted.

### M8 — Second dataset + stretch (STRETCH)
- `notebooks/10_second_dataset.ipynb`: run the identical code path on THEIA-E3
  or E5.
- Optional further stretch: lift one attack from graph edits to real system
  actions (ProvNinja-style); white-box/black-box/blind threat comparison.
- Acceptance: the single-dataset finding reproduces (direction holds) on the
  second dataset.

---

## 6. Module-level specifications (key details so you don't guess)

### detector/ball.py
- `fit_ball(embeddings_df, epsilon, min_samples) -> {identity: (mu, R), "__pool__": (mu, R)}`.
- `score(z, identity, model) -> float` using own identity, pooled fallback.
- Must be pure/deterministic given inputs. No global state.

### detector/ellipsoid.py
- Per identity: `LedoitWolf().fit(Z_c)` -> shrinkage covariance; precision via
  `pinv`. Mahalanobis `sqrt((z-mu) P (z-mu))`. Pooled fallback for small `N_c`.

### detector/conformal.py
- Split-conformal per identity on held-out benign calibration scores:
  threshold = the conformal quantile giving nominal coverage `1 - ALPHA`.
  Use the finite-sample rank formula; do NOT reuse the max-validation score
  (that gives an FPR fixed by sample size, which is the bug we are fixing).
- Pooled fallback for identities with `N_c < MIN_IDENTITY_SAMPLES`.
- Soft identity check: flag claimed != inferred identity only when the conformal
  p-value under the claimed identity is low.

### attack/greedy.py
- At each step, from the identity-`c` benign-edge pool, add the candidate edge
  that most reduces `||z - mu_c||` after re-embedding; repeat to budget `k`.
- `agnostic`: generic benign edges. `aware`: edges chosen to reduce distance to
  the claimed identity centroid. Keep both behind one interface.
- Re-embedding must call the real trained GNN at inference. Print `z` before and
  after for a sample node in debug mode (guards against "re-embedding does
  nothing", a first-attempt failure cause).

### eval/metrics.py
- `roc_auc`, `pr_auc`, `fpr_recall_at(threshold)`, `precision_coverage_at_B`.
- All take `(scores, labels)` and are deterministic.

---

## 7. STRICT evaluation checklist (emit as results/strict_checklist.csv)

Implement assertions / reporting for each; mark satisfied / partial / n.a.:

1. **Strict labels** — a node counts as TP only if that node itself is alerted
   and carries the attack label. Report neighbourhood-credit variants
   separately if used at all.
2. **Top-B budgets** — report precision and campaign coverage at B in
   {10, 100, 1000} with a declared, label-free tie-break.
3. **Replicated members** — >= 3 seeds; report mean, an interval, and min/max.
4. **Independent selection** — EPSILON, ALPHA, thresholds, checkpoints all
   fixed before test. No test-label selection, ever.
5. **Chronological splits** — train < cal < test in time; code must assert it.
6. **Transparent scores** — save per-node, per-seed scores + labels + config to
   `results/` so every number can be recomputed.

---

## 8. Paper outline (paper/outline.md)

Write the outline (not the full paper) with this structure and the honest
framing from Section 0:

1. Introduction — the gap: identity-behavior binding has only been tested
   against an identity-agnostic attack; no one has attacked the per-identity
   hypersphere with an identity-aware adversary.
2. Background & threat model — the per-identity ball detector; the additive
   benign-only attacker.
3. Vulnerability map — wide spheres exist and are rankable.
4. Adaptive attack — identity-aware evasion rises with budget and sphere width;
   beats the agnostic baseline; workload separated from evasion.
5. Calibrated defense — ellipsoid + per-identity conformal; realised FPR near
   alpha; evasion drops under re-attack.
6. Evaluation — STRICT protocol, 3 seeds, ablations, second dataset.
7. Limitations & future work — real-system actions, cross-day linking, drift.

Figures: `R_c`-vs-`N_c` scatter; identity confusion; evasion-vs-budget
(aware vs agnostic); evasion-vs-sphere-width; FPR-vs-alpha calibration curve;
ablation table.

---

## 9. Tests you MUST write (run in CI, no real data)

- `test_detector.py`: build synthetic clusters; inject outliers as "attacks";
  assert `ROC-AUC > 0.5` and that mean attack score > mean benign score of the
  same identity. (Locks GATE 1 orientation.)
- `test_conformal.py`: draw exchangeable synthetic benign scores; fit conformal
  threshold at ALPHA; assert empirical FPR on fresh draws is within tolerance of
  ALPHA. (Locks GATE 2.)
- `test_attack_eval.py`: construct a mix of already-inside and detected nodes;
  assert the evasion denominator excludes already-inside nodes and that only
  detected-before-and-inside-after nodes count as evaded.
- `test_config.py`: assert split timestamps are strictly ordered and all
  constants are read from `config.py` (grep for hardcoded 0.05 / 0.95 outside
  config and fail if found).

---

## 10. Known failure modes from the first attempt (do not repeat)

- Detector ROC-AUC ~ 0.27 (below random): caused by scoring against the wrong
  centroid or an inverted sign. Fixed by Section 2.1 + GATE 1 + test_detector.
- Attack evasion 0% at every budget: caused by scoring attack nodes against a
  global distribution (start ~57 vs threshold ~11, unreachable) and by including
  already-undetected nodes. Fixed by per-identity scoring + attacking only
  detected nodes + verifying re-embedding changes `z`.
- Realised FPR 0.28-0.60 (sleep ~ 1.0): broken conformal thresholds. Fixed by
  Section 6 conformal spec + GATE 2 + test_conformal.
- Treating `unknown` as benign without stating it: fixed by the explicit label
  policy in 2.3.

---

## 11. Definition of done

CORE (B.Tech-worthy) is done when:

- `pytest` is green (all tests in Section 9).
- The pipeline runs end to end on Kaggle from notebooks 01-09.
- GATE 1 and GATE 2 both print PASSED with their measured values.
- `results/` contains: detection metrics, vulnerability map + target list,
  attack results (evasion vs budget, aware vs agnostic), defense + re-attack,
  ablation, multi-seed aggregates, STRICT checklist.
- `figures/` contains the six figures in Section 8.
- `paper/outline.md` is complete and matches the results.
- `README.md` explains what the project is and the exact run order.

STRETCH is done when notebook 10 reproduces the core finding on a second
dataset.

---

## 12. Working rules for the agent

- One milestone per PR; keep diffs reviewable.
- Never hardcode a constant that belongs in `config.py`.
- Never select anything on test labels.
- Never fabricate a metric, figure, or result; mark `TODO(run-on-kaggle)`.
- Prefer refactoring the existing working code over rewriting it.
- If a requirement here conflicts with existing code, this file wins; flag the
  conflict in the PR description.

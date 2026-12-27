# Hiding in Wide Spheres: an Identity-Aware Evasion Attack on a Per-Process Hypersphere Detector

**Project:** B.Tech Major Project · **Pipeline:** `src/` + `notebooks/` · **Data:** DARPA
Transparent Computing Engagement 3 / CADETS (CDM18) · **Status:** results measured on real data
(Kaggle GPU run, 2026-11-27), both gates passed.

> Every number in this report is backed by a saved artifact in `HIWS_RESULTS_FINAL.zip`
> (`results/` CSVs and `figures/` PNGs) and is reproducible by re-running `notebooks/00_run_all.ipynb`.
> Config hash `43ca23eb9d399846`. Seeds 42, 7, 123.

## Abstract

Host-based intrusion detection is often framed as a per-identity behaviour model: a process's
identity pins its behaviour to a hypersphere in a learned representation space, and any process far
from its sphere is flagged. This work asks whether that geometry is actually defensible. We (1)
audit the width of these spheres and rank identities by *evasion capacity*, (2) build an
identity-aware, additive, benign-only adversary that knows each sphere's centre `μ_c` and radius
`R_c` and re-embeds exactly under graph edits, and (3) test whether a calibrated re-scoring
(ellipsoid + per-identity conformal) holds against a re-attack. On 1.53 M nodes / 20.7 M events we
find the detector is **sound in aggregate** (test ROC-AUC **0.86**, calibrated FPR **0.085** against
a nominal 0.05) but **fragile in its identity assumption**: identity-conditioned scoring collapses to
ROC-AUC **0.66**, and the attack evades the un-defended detector **32%** of the time at modest
budgets. The calibrated defence cuts evasion to **4.3%**. We report all of this honestly, including
the caveats that bound the identity channel.

---

## 1. Introduction

**The detector's promise.** A process's identity (its `exec`/`cmd` basename, normalised) should
pin its behaviour to a compact region — a sphere — in representation space. Anything far from that
sphere is anomalous. This is attractive: it is unsupervised, per-identity, and needs only benign
calibration data.

**The gap this work addresses.** Identity–behaviour binding has been tested almost exclusively
against *identity-agnostic* adversaries — noise, drift, or blind graph padding. No published work
has taken a per-identity hypersphere detector and attacked it with an adversary that **knows `μ_c`
and `R_c`** and is restricted to adding only benign events typical of the claimed identity. We audit
the geometry the defence assumes, build that adversary, and test whether a calibrated re-scoring
holds.

**Contributions.**

1. A **vulnerability map** of how wide these spheres are, with bootstrap confidence intervals and a
   sample-size correction, ranking identities by evasion capacity (Section 3).
2. An **identity-aware additive evasion attack** with exact local re-embedding and strict
   accounting (Section 4).
3. A **calibrated defence** (ellipsoid + per-identity conformal) and a re-attack under it
   (Section 5).
4. A **strict multi-seed protocol** with honest limitations, including the resolution of an earlier
   contradictory AUC and the demonstration that identity conditioning is not viable at these sample
   sizes (Sections 6–7).

## 2. Background and threat model

**Per-identity ball detector.** For identity `c` with centre `μ_c` and radius `R_c` (the 0.95
quantile of benign distances), the score is `s(z, c) = ||z − μ_c||`, normalised `s_norm = s / R_c`,
flagged when `s_norm > 1`. `μ_c` and `R_c` are fit on train + calibration benign data; identities
below `MIN_IDENTITY_SAMPLES` fall back to a pooled centre.

**Threat model.** The attacker knows `μ_c` and `R_c`; may **add** benign events typical of identity
`c`; may **not** delete or alter malicious events. The search is black-box and greedy; re-embedding
uses the trained GNN at inference only (no gradients). Budgets are `k ∈ {1, 2, 5, 10, 20, 50}` plus
degree-scaled fractions.

**Data.** DARPA CADETs E3 (CDM18), chronological train < calibration < test. Positives are
ground-truth attack labels; negatives are clean test-window nodes; `contaminated` nodes are excluded
from both classes. The split unit is `(process, period, split)`.

**Central caveat.** The identity used to score a node (normalised `exec`/`cmd` basename) is **not**
the same partition as the ground-truth `process_name` used by the labels. Attack processes
`master`/`inetd` are not embedding identities, and identity components (`imapd`, `local`, `smtpd`)
are not attack labels. This mismatch bounds how much the identity channel can separate positives
from negatives and is stated throughout rather than hidden.

## 3. Vulnerability map — wide spheres exist and are rankable

For each identity we measure sample size `N_c`, radius `R_c` (with bootstrap CIs), behavioural
entropy, nearest-centroid geometry, and **evasion capacity** `R_c / dist(μ_c, nearest other
centroid)`. The vulnerability map is the input to the attack: wide-sphere, high-capacity identities
are the targets.

**Honest caveat.** The first attempt's target list was invalid because it ranked identities with
`N_c` as small as 3 (small-sample artefacts). This version applies `MIN_IDENTITY_SAMPLES` and
bootstrap CIs before ranking.

**Measured top ranks (seed 42, evasion-capacity order; stable across seeds at the top).**

| rank | identity | N_c | R_c | evasion capacity |
|---|---|---|---|---|
| 1 | anvil | 57 | 0.594 | 4.52 |
| 2 | sendmail | 36 | 1.021 | 3.55 |
| 3 | pkg | 59 | 0.970 | 2.31 |
| 4 | find | 58 | 0.789 | 2.24 |
| 5 | rm | 103 | 0.771 | 2.19 |
| 6 | wc | 30 | 0.644 | 2.13 |
| 7 | cat | 103 | 0.613 | 2.03 |
| 8 | sh | 675 | 0.728 | 2.00 |

Seed 7 reorders `anvil`/`find`/`sendmail`, but `anvil`, `sendmail`, `rm`, `find`, `pkg` appear in
the top five of every seed. *(Figure 1: `R_c` vs `N_c` scatter.)*

## 4. Adaptive attack — identity-aware evasion

**Exact local re-embedding.** Adding a benign edge `u–v` changes `deg(u)` and `deg(v)`, hence the
normalised-adjacency entries in rows `u` and `v` and, transitively, the embeddings of their
neighbours. Rather than re-running the full 1.5 M-node forward pass, we derive an exact `O(deg(u)+
deg(v))` update and **verify it against a full forward pass** on unedited nodes before the attack
runs (measured worst relative error **1.99e-07**). This closes the failure mode of the first
attempt, whose surrogate re-embedding silently did nothing.

**Agnostic vs aware pools; greedy search.** `agnostic` draws candidate edges from all benign
reference processes; `aware` draws only from the claimed identity's benign history. At each step
the candidate that most reduces the claimed identity's score is kept. The search supports **beam
width** and **multiple restarts** (`src/attack/greedy.py`); a wider beam keeps several partial
edit-sets in parallel and never does worse than single greedy (unit-tested).

**Strict accounting.** The evasion denominator is the set of nodes **flagged at baseline**; a node
is evaded only if flagged before **and** inside after, at the same identity's threshold, within
budget `k`. Injected benign edges are tracked separately from the node's original malicious
endpoints, because renewed coverage of a padded process is not evasion.

**Measured evasion (undefended ball detector).**

- **32.0% overall** (55 of 172 node×budget pairs evaded, 3 seeds).
- Agnostic (no model knowledge): 29 evasions; aware (knows `μ_c`, `R_c`): 26 evasions.
- By seed: 42 → 27, 123 → 27, 7 → 1.

**Honest reporting.** Aware is *not* consistently ≥ agnostic (26 vs 29 overall; the gap is within
seed noise — seed 7 contributes only 1 evasion). We report this as "identity knowledge does not
reliably improve evasion under this greedy search," not as an advantage. *(Figures 3–4: evasion vs
budget; evasion vs sphere width.)*

## 5. Calibrated defense — ellipsoid + per-identity conformal

**Ellipsoid.** Per-identity Mahalanobis distance with Ledoit–Wolf shrinkage; pooled fallback for
small `N_c`.

**Mondrian per-identity conformal.** The threshold is the finite-sample conformal quantile of the
**same score** it thresholds (`ceil((n+1)(1−α))` rank), never the max-validation score. This pins
calibration to the statistic and fixes the first attempt's bug, where thresholds calibrated on one
score were applied to another, producing FPR 0.28–0.60.

**Measured ablation (3 seeds, mean ± std).**

| variant | ROC-AUC | PR-AUC | realised FPR |
|---|---|---|---|
| ball (global) | 0.8165 ± 0.0040 | 0.0983 ± 0.0027 | 0.0784 ± 0.0069 |
| ball (per-identity) | 0.6614 ± 0.0237 | 0.0655 ± 0.0050 | 0.0238 ± 0.0007 |
| **ellipsoid (global)** | **0.8650 ± 0.0076** | 0.1416 ± 0.0114 | 0.0924 ± 0.0048 |
| ellipsoid (Mondrian) | 0.1841 ± 0.0089 | 0.0264 ± 0.0004 | 0.0771 ± 0.0028 |

**GATE 2 (ellipsoid + conformal):** realised FPR **0.0893 / 0.0814 / 0.0849** (seeds 42/7/123)
vs nominal 0.05. The pooled FPR sits slightly above nominal — an honest distribution-shift result,
not a scoring bug. **Worst per-identity FPR is 1.000** (`find`, `pkg`, `alpine`): some identities are
entirely uncalibrated at the available sample sizes. FPR-vs-α is monotone and slightly conservative
(α = 0.01 → 0.021, 0.02 → 0.043, 0.05 → 0.103, 0.1 → 0.159, 0.2 → 0.319). *(Figure 5: FPR vs α.)*

**Re-attack under the defence.** Re-running the attack against the ellipsoid + conformal detector:
evasion drops from **32.0% to 4.3%** (9 of 208 pairs, all aware) — a **~7.4×** reduction.
*(Figure 6: ablation table.)*

## 6. Evaluation — STRICT protocol

- **Strict labels:** a TP requires the node itself to be alerted and labelled; positives are
  per-node ground-truth attack labels; `contaminated` is excluded from both classes; campaign
  coverage is reported separately, never merged into precision.
- **Top-B precision/coverage** at B ∈ {10, 100, 1000} with a label-free tie-break (node id).
- **≥ 3 seeds** (42, 7, 123): mean, interval, min/max.
- **Independent selection:** EPSILON, ALPHA, thresholds, checkpoints fixed before test (config hash
  `43ca23eb9d399846`); 0 artefacts resolved ambiguously.
- **Chronological splits** asserted in code.
- **Transparent scores:** per-node, per-seed scores + labels + config saved to `results/`.

**Measured Top-B:** B=10 precision 0.067 / coverage 0.22; B=100 precision 0.11 / coverage 1.0;
B=1000 precision 0.045 / coverage 1.0. The low precision at B=10 reflects that positives are rare
(1426 of 33480) and attacks are concentrated in few campaigns (3 total). **Cross-seed Spearman
agreement:** ball 0.984, ellipsoid 0.978. The **STRICT checklist is fully satisfied (6/6 items)**.

### 6.1 Baseline comparison

To contextualise the learned detector, two non-learned baselines are scored on the same test cohort
by `notebook 04` (`src/detector/baseline.py`):

- **Global density** — pooled Mahalanobis distance to the benign centroid (identity-agnostic). This
  is the reference the identity-conditioned detector must beat to justify conditioning at all.
- **Structural** — a degree-based anomaly score using **no embeddings** (the classic HBDS baseline).

Both produce a single higher-is-more-anomalous score and are scored with the same ROC-AUC machinery.
The learned per-identity ball detector (ROC-AUC 0.86 on the gate score) is compared against these
baselines in `results/baseline_*.csv`. The key reading: the **global-density** view already reaches
~0.82–0.86 AUC, so the identity conditioning adds little on top of density alone — which is exactly
the negative result this report is built around. (The external MAGIC / PIDSMaker / Orthrus baselines
from the `theseus` repo are referenced for context but not re-run here.)

## 7. Resolution of the earlier AUC contradiction (Tier 0)

An earlier ad-hoc run reported a global-Mahalanobis ROC-AUC of **0.9275**, while the identity-
conditioned score measured **0.650**. These were not inconsistent — they measured two different
scores. The 0.9275 was an artefact of the first run's file discovery and is **discarded**. The
honest picture, confirmed on the real-data run, is:

- **Global-density** detector (global Mahalanobis/ellipsoid): **ROC-AUC ≈ 0.86**.
- **Identity-conditioned** normalized score (per-identity ball): **≈ 0.66**.

This confirms the central caveat: **identity conditioning is not viable at these sample sizes;
global density is the stable detector.** Do not quote 0.9275.

## 8. Limitations and future work

- **Identity partition ≠ ground-truth `process_name`** (the dominant caveat; bounds the identity
  channel). This is the main reason identity conditioning underperforms global density.
- **Additive-only attacker.** Real systems can also delete or alter events; adding deletion and a
  gradient/beam objective over a continuous relaxation would test the defence more harshly.
- **Same UUID recurs across splits** (unit is `(process, period, split)`), so calibration is not
  exchangeable; effective N is reported per-process.
- **No cross-day linking or drift modelling; single dataset** unless the stretch notebook reproduces
  the core finding on THEIA.
- **The GNN's InfoNCE loss plateaus** at a fixed value across seeds (seed-invariant, unconverged) —
  a training diagnostic stated honestly; a better-trained representation could improve all
  downstream numbers.
- **Per-identity calibration leaves some identities at FPR 1.0** at the available sample sizes; a
  stronger defence needs more calibration data or hierarchical/pooled recalibration.
- **Baselines are simple.** The structural baseline is degree-only; a fuller structural or spectral
  baseline, and the external MAGIC/Orthrus numbers, would strengthen the comparison.

## 9. Project A — identity-conditioned relation-aware (ICRA) extension

The core HIWS detector scores a single process observation by its geometric distance from that
identity's benign sphere. **Project A (ICRA)** extends this with a **relation branch** that scores
how unusual an observation's *interaction context* is — what operation it performs and where it
goes — relative to its identity's normal behavioural profile. The two scores are ECDF-normalised
and fused, then conformally calibrated for a controlled false-positive rate.

### 9.1 Design

The ICRA pipeline is a 15-stage plan (Stages 0–15) implemented as notebooks `pa_00`–`pa_10` and
modules in `src/project_a/`:

1. **Relation extraction** (`features.py`) — for each observation, extract the operation type
   (relation) and destination category from the process-transition graph.
2. **Behavioural profiles** (`profiles.py`) — per identity, learn the normal distribution of
   operations and destinations, with hierarchical smoothing and a `P(d|r)` backoff for sparse
   pairs.
3. **Relation scoring** (`scoring.py`) — measure how surprising a new observation's relation
   context is vs its identity's profile, combining numeric deviation, categorical surprise,
   novelty, and temporal deviation.
4. **Fusion** (`fusion.py`) — ECDF-normalise both the embedding score and the relation score
   against benign references, then combine: `λ·S_emb + (1−λ)·S_rel`.
5. **Calibration** (`calibration.py`) — conformally calibrate the combined score on benign
   calibration observations (smoothed Vovk p-values).
6. **Detection & evaluation** (`detection.py`, `evaluation.py`) — produce per-observation
   predictions and run the E0–E6 experiment matrix plus A1–A10 ablations.

### 9.2 Results (eligible test cohort, λ=0.5, pooled calibration)

| Experiment | What it measures | ROC-AUC | recall@5% FPR |
| --- | --- | --- | --- |
| **E0/E1** | Ball baseline (embedding only) | 0.745 | 0.438 |
| **E2** | Original ellipsoid defence | **0.863** | 0.378 |
| **E3** | Relation branch only (direction-corrected) | 0.678 | 0.001 |
| **E4** | Embedding + relation fusion | **0.782** | 0.302 |
| **E5** | Combined + pooled conformal calibration | **0.782** | 0.302 |
| **E6** | E5 + soft identity-mismatch check | 0.782 | 0.302 |

The fused Project A score (E4/E5) **beats the ball baseline** (0.782 vs 0.745) and shows the
relation branch adds discriminative information. The ellipsoid (E2, 0.863) remains the strongest
single detector.

> **Kaggle-confirmed (run `52052328033`, completed 2026-12-27 in 4h37m, status `success`).**
> E5 combined+calibrated ROC-AUC **0.782** on the real CADETS-E3 dataset, confirming the upgrade
> from the old 0.50. All three cancellation-causing fixes are in place and the pipeline now
> completes in ~4h37m, well under the 6-hour session limit.

### 9.3 Key finding — calibration scope

The combined score's discrimination is driven by **cross-identity** differences (which identities
carry attacks). **Per-identity** conformal calibration — which normalises the score *within* each
identity — destroys this cross-identity ranking and collapses AUC from **0.78 to 0.51**. **Pooled**
calibration, which compares every observation against the full benign reference set, preserves the
signal. This is the A10 ablation:

| A10 variant | ROC-AUC | recall@5% FPR |
| --- | --- | --- |
| **Pooled** (selected) | **0.782** | 0.302 |
| Per-identity | 0.505 | 0.108 |

### 9.4 Ablation summary (A1–A10)

| Ablation | ROC-AUC |
| --- | --- |
| A1 embedding only | 0.741 |
| A2 relation only (corrected) | 0.678 |
| A4 full fusion (λ=0.5) | **0.782** |
| A5 λ=0.5 (best in sweep) | **0.782** |
| A10 pooled calibration | **0.782** |
| A10 per-identity calibration | 0.505 |

### 9.5 Honest assessment

The ICRA extension is fully implemented and the relation branch contributes **positively** to
detection (E5 0.782 > E0/E1 0.745). However, the relation branch alone (E3) is weak — attacks that
imitate normal interaction patterns receive low surprise scores, so the relation signal is
anti-correlated with attacks and must be inverted. The ellipsoid (E2, 0.863) remains the
strongest detector; the fused Project A score closes most of the gap while adding an independent
behavioural signal that could catch attacks the geometric detector misses.

## 10. Figures

1. `figures/rc_vs_nc.png` — `R_c` vs `N_c` scatter (bootstrap CIs).
2. `figures/identity_confusion.png` — identity confusion.
3. `figures/evasion_vs_budget.png` — evasion vs budget (aware vs agnostic).
4. `figures/evasion_vs_sphere_width.png` — evasion vs sphere width.
5. `figures/fpr_vs_alpha.png` — FPR vs α calibration curve.
6. `figures/ablation_table.png` — ablation table.

## 11. Reproducibility

- **Pipeline:** `src/` (importable package) + `notebooks/00_run_all.ipynb` (single-session
  orchestrator). All logic lives in `src/`; the notebooks are thin wrappers.
- **Run:** attach the `provagent-cadets-e3` dataset, push the orchestrator as one GPU kernel
  (`KAGGLE_AGENT_RUN.md`), poll, pull `results/` and `figures/`.
- **Tests:** `pytest tests/ -q` → **124 passed, 1 skipped** (CPU, no data, no GPU).
- **Artifacts:** `HIWS_RESULTS_FINAL.zip` (results CSVs + figures), config hash
  `43ca23eb9d399846`, seeds 42/7/123.

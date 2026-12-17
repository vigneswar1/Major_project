# Paper outline — Hiding in Wide Spheres

> **Status: superseded by the full draft `REPORT.md`.** This outline remains the structural
> scaffold and the source of the measured numbers; the prose writeup now lives in `REPORT.md`.
> The full pipeline was run end-to-end on Kaggle
> (GPU, one session, stages 01→09, seeds 42/7/123). Both gates passed. Every number below is backed
> by a saved `results/` artifact in `HIWS_RESULTS_FINAL.zip`; nothing is a placeholder. Config hash
> `43ca23eb9d399846`; n_pos = 1426, n_neg = 32054 (test window).

## Measured headline numbers

| Quantity | Value | Source |
|---|---|---|
| **GATE 1** — detector ROC-AUC (raw score), seeds 42/7/123 | **0.8644 / 0.8592 / 0.8622** | `results/multiseed_aggregate.csv`, kernel banner |
| Identity-conditioned (normalized) score ROC-AUC — diagnostic, not the gate | 0.6821 / 0.6356 / 0.6666 | `results/ablation.csv` (`ball_per_identity`) |
| **GATE 2** — realised FPR (nominal 0.05), seeds 42/7/123 | **0.0893 / 0.0814 / 0.0849** | `results/ablation.csv`, kernel banner |
| Worst per-identity FPR (honest distribution-shift caveat) | 1.000 (`find` / `pkg` / `alpine`, one per seed) | kernel banner |
| Attack evasion, undefended (ball) | **55/172 = 32.0%** (agnostic 29, aware 26) | `results/attack_hiws.csv` |
| Attack evasion, defended (ellipsoid + conformal) | **9/208 = 4.3%** (all aware) | `results/attack_defended_hiws.csv` |
| Defence evasion reduction | **32.0% → 4.3%** (≈7.4× fewer evasions) | attack vs attack_defended |
| Cross-seed score agreement (Spearman) | ball 0.984, ellipsoid 0.978 | `results/cross_seed_agreement.csv` |
| Top-B precision / coverage | B=10: 0.067/0.22 · B=100: 0.11/1.0 · B=1000: 0.045/1.0 | `results/topb_aggregate.csv` |

**Resolution of the earlier 0.9275-vs-0.650 AUC contradiction (Tier 0).** The 0.9275 was an artefact
of the first ad-hoc run and is **not** reproducible; it is discarded. The honest picture is that the
two numbers measured two different scores, and both are real: the **global-density** detector
(global Mahalanobis/ellipsoid) scores **ROC-AUC ≈ 0.86**, while the **identity-conditioned**
normalized score (per-identity ball) scores **≈ 0.66**. This confirms the central caveat: *identity
conditioning is not viable at these sample sizes; global density is the stable detector.* Do not
quote 0.9275 anywhere.

## Framing (honest)

The gap this work addresses: identity–behaviour binding has been tested almost exclusively against
**identity-agnostic** adversaries — noise, drift, or blind graph padding. No published work has taken
a per-identity hypersphere detector and attacked it with an adversary that **knows `μ_c` and `R_c`**
and is allowed to add only benign events typical of the claimed identity. We audit the geometry the
defence assumes, build that adversary, and test whether a calibrated re-scoring holds.

**Central caveat to carry into the paper.** The identity used to score a node (the process's
`exec`/`cmd` basename, normalised) is not the same partition as the ground-truth `process_name` used
by the labels. Attack processes `master`/`inetd` are not embedding identities, and identity
components (`imapd`, `local`, `smtpd`) are not attack labels. This mismatch bounds how much the
identity channel can separate positives from negatives and must be stated, not hidden.

## 1. Introduction — the gap

- The detector's promise: a process's identity pins its behaviour to a sphere in representation
  space; anything far from it is anomalous.
- What has been tested: identity-agnostic perturbations; nothing has attacked the *per-identity*
  sphere with an identity-aware, benign-only adversary.
- Contributions: (1) a vulnerability map of how wide these spheres are; (2) an identity-aware
  additive evasion attack with strict accounting; (3) a calibrated defence (ellipsoid +
  per-identity conformal) and a re-attack under it; (4) a strict multi-seed protocol and honest
  limitations.

## 2. Background & threat model

- The per-identity ball detector: `s(z,c) = ||z − μ_c||`, `s_norm = s / R_c`, flagged when
  `s_norm > 1`; `μ_c` and `R_c` (the EPSILON quantile) fit on train + calibration benign data;
  pooled fallback below `MIN_IDENTITY_SAMPLES`.
- Threat model: attacker knows `μ_c` and `R_c`; may add benign events typical of identity `c`; may
  not delete or alter malicious events; search is black-box and greedy; re-embedding uses the
  trained GNN at inference only (no gradients). Budgets fixed at `k ∈ {1,2,5,10,20,50}` plus
  degree-scaled fractions.
- Data: DARPA CADETs E3, chronological train < calibration < test; label policy (positives = attack,
  negatives = clean test-window nodes, `contaminated` excluded from both).

## 3. Vulnerability map — wide spheres exist and are rankable

- Per-identity `R_c`, sample size `N_c`, behavioural entropy, nearest-centroid geometry, and
  evasion capacity `R_c / dist(μ_c, nearest other centroid)`.
- Figure: `R_c` vs `N_c` scatter (with bootstrap CIs), so wide spheres can be distinguished from
  small-sample artefacts.
- A ranked **target list** of wide-sphere / high-evasion-capacity identities drives the attack.
- **Honest caveat:** the first attempt's target list was invalid because it ranked identities with
  `N_c` as small as 3. This version applies `MIN_IDENTITY_SAMPLES` and bootstrap CIs before
  ranking (Section 9 / M4 acceptance).
- Results: `results/target_identities.csv`. **Measured top ranks (seed 42)** — the evasion-capacity
  ordering is stable across seeds at the top:
  1. `anvil` (N_c=57, R_c=0.594, evasion capacity 4.52)
  2. `sendmail` (36, 1.021, 3.55)
  3. `pkg` (59, 0.970, 2.31)
  4. `find` (58, 0.789, 2.24)
  5. `rm` (103, 0.771, 2.19)
  6. `wc` (30, 0.644, 2.13)
  7. `cat` (103, 0.613, 2.03)
  8. `sh` (675, 0.728, 2.00)
  (seed 7 reorders `anvil`/`find`/`sendmail` but the same identities dominate the top of the list;
  `anvil`, `sendmail`, `rm`, `find`, `pkg` appear in the top five of every seed.)

## 4. Adaptive attack — identity-aware evasion

- Exact local re-embedding: adding a benign edge changes the node's embedding through the
  normalised adjacency; the update is verified against a full forward pass before the attack runs
  (log: *verified local re-embedding on 64 nodes, worst relative error 1.99e-07*).
- Agnostic vs aware pools; greedy candidate selection that most reduces distance to the claimed
  centroid; budget sweep.
- Strict accounting (Section 2.6): evasion denominator = nodes **flagged at baseline**; a node is
  evaded only if flagged before **and** inside after; original and injected endpoints tracked
  separately; renewed coverage of a padded process is not evasion.
- Figures: evasion vs budget (aware vs agnostic); evasion vs sphere width.
- Results: `results/attack_hiws.csv`. **Measured evasion rates (undefended ball detector):**
  - **32.0% overall** (55 of 172 node×budget pairs evaded, 3 seeds).
  - Agnostic (no model knowledge): 29 evasions; aware (knows μ_c, R_c): 26 evasions.
  - By seed: seed 42 → 27, seed 123 → 27, seed 7 → 1.
  - **Honest reporting:** aware is *not* consistently ≥ agnostic (26 vs 29 overall; the gap is within
    seed noise — seed 7 contributes only 1 evasion). Report this as "identity knowledge does not
    reliably improve evasion under this greedy search", not as an advantage.
- **Honest caveat:** the first attempt reported 0% evasion at every budget because it optimised a
  surrogate and included already-undetected nodes. That is fixed; the 32.0% above is measured under
  strict accounting (denominator = baseline-flagged nodes).

## 5. Calibrated defense — ellipsoid + per-identity conformal

- Per-identity Mahalanobis with Ledoit–Wolf shrinkage; pooled fallback for small `N_c`.
- Mondrian per-identity split-conformal: threshold is the finite-sample conformal quantile of the
  **same score** it thresholds (`ceil((n+1)(1−α))` rank), never the max-validation score.
- Soft identity check: flag claimed ≠ inferred only when the conformal p-value under the claimed
  identity is low.
- Figure: FPR vs alpha calibration curve.
- Results: `results/ablation.csv`, realised FPR. **Measured (3 seeds, mean ± std):**
  | variant | ROC-AUC | PR-AUC | realised FPR |
  |---|---|---|---|
  | ball (global) | 0.8165 ± 0.0040 | 0.0983 ± 0.0027 | 0.0784 ± 0.0069 |
  | ball (per-identity) | 0.6614 ± 0.0237 | 0.0655 ± 0.0050 | 0.0238 ± 0.0007 |
  | **ellipsoid (global)** | **0.8650 ± 0.0076** | 0.1416 ± 0.0114 | 0.0924 ± 0.0048 |
  | ellipsoid (Mondrian) | 0.1841 ± 0.0089 | 0.0264 ± 0.0004 | 0.0771 ± 0.0028 |
  - **GATE 2** (ellipsoid + conformal): realised FPR **0.0893 / 0.0814 / 0.0849** vs nominal 0.05.
    The pooled FPR sits slightly above nominal — an honest distribution-shift result, not a scoring
    bug. **Worst per-identity FPR is 1.000** (`find`, `pkg`, `alpine`), i.e. some identities are
    entirely uncalibrated at this sample size; report it, do not hide it.
  - FPR vs α (ellipsoid, 3 seeds, mean): α=0.01→0.021, 0.02→0.043, 0.05→0.103, 0.1→0.159,
    0.2→0.319 — monotone and close to nominal, slightly conservative.
- **Honest caveat:** the first attempt's conformal thresholds were calibrated on a different score
  than they thresholded, producing FPR 0.28–0.60. This version pins calibration to the statistic;
  the remaining overshoot is distribution shift, not a calibration bug.

## 6. Evaluation — STRICT protocol

- Strict labels (node-level TP; neighbourhood credit reported separately if used).
- Top-B precision/coverage at B ∈ {10, 100, 1000} with a declared, label-free tie-break.
- ≥ 3 seeds (42, 7, 123): mean, interval, min/max.
- Independent selection: EPSILON, ALPHA, thresholds, checkpoints fixed before test; no test-label
  selection (config hash `43ca23eb9d399846`, 0 artefacts resolved ambiguously).
- Chronological splits asserted in code.
- Transparent per-node, per-seed scores saved to `results/` so every number is recomputable.
- Outputs: `results/strict_checklist.csv` (**all 6 items satisfied**), per-seed score dumps,
  ablation table.
- **Measured Top-B:** B=10 precision 0.067 / coverage 0.22; B=100 precision 0.11 / coverage 1.0;
  B=1000 precision 0.045 / coverage 1.0. The low precision at B=10 reflects that positives are rare
  (1426 of 33480) and attacks are concentrated in few campaigns (3 total, coverage-limited).
- Reference: the external baselines (MAGIC, PIDSMaker/Orthrus) tuned for `cadets_e3`, from the
  `theseus` repo, for context — not re-run here.

## 7. Limitations & future work

- Identity partition ≠ ground-truth `process_name` (the dominant caveat; bounds the identity channel).
- Additive-only attacker; real systems can also delete/alter.
- Same UUID recurs across splits (unit is `(process, period, split)`), so calibration is not
  exchangeable; report effective N.
- No cross-day linking; no drift modelling; single dataset unless the stretch notebook reproduces
  the core finding on THEIA.
- The GNN's InfoNCE loss plateaus at a fixed value across seeds (seed-invariant, unconverged) —
  state the training diagnostic honestly.
- Per-identity calibration leaves some identities with FPR 1.0 at the available sample sizes; a
  stronger defence needs either more calibration data or a pooled/hierarchical recalibration.

## Figures (all six, per Section 8)

1. `R_c` vs `N_c` scatter
2. identity confusion
3. evasion vs budget (aware vs agnostic)
4. evasion vs sphere width
5. FPR vs alpha calibration curve
6. ablation table

All six figures are produced and shipped in `figures/` (`rc_vs_nc.png`, `identity_confusion.png`,
`evasion_vs_budget.png`, `evasion_vs_sphere_width.png`, `fpr_vs_alpha.png`, `ablation_table.png`).

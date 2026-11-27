# Paper outline — Hiding in Wide Spheres

> Status: outline only. **Every number below is a placeholder** and must be filled from the Kaggle
> runs of notebooks 01–09 before the paper is drafted. Values that have not been measured are marked
> `TODO(run-on-kaggle)`; nothing is stated as a result until it is backed by a saved `results/`
> artifact.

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
- Results: `results/target_identities.csv`; measured ranks `TODO(run-on-kaggle)`.

## 4. Adaptive attack — identity-aware evasion

- Exact local re-embedding: adding a benign edge changes the node's embedding through the
  normalised adjacency; the update is verified against a full forward pass before the attack runs.
- Agnostic vs aware pools; greedy candidate selection that most reduces distance to the claimed
  centroid; budget sweep.
- Strict accounting (Section 2.6): evasion denominator = nodes **flagged at baseline**; a node is
  evaded only if flagged before **and** inside after; original and injected endpoints tracked
  separately; renewed coverage of a padded process is not evasion.
- Figures: evasion vs budget (aware vs agnostic); evasion vs sphere width.
- Results: `results/attack_<dataset>.csv`; evasion rates `TODO(run-on-kaggle)`.
- **Honest caveat:** the first attempt reported 0 % evasion at every budget because it optimised a
  surrogate and included already-undetected nodes. Report whether aware ≥ agnostic on wide-sphere
  identities; if it is not, say so rather than assuming.

## 5. Calibrated defense — ellipsoid + per-identity conformal

- Per-identity Mahalanobis with Ledoit–Wolf shrinkage; pooled fallback for small `N_c`.
- Mondrian per-identity split-conformal: threshold is the finite-sample conformal quantile of the
  **same score** it thresholds (`ceil((n+1)(1−α))` rank), never the max-validation score.
- Soft identity check: flag claimed ≠ inferred only when the conformal p-value under the claimed
  identity is low.
- Figure: FPR vs alpha calibration curve.
- Results: `results/ablation.csv`, realised FPR `TODO(run-on-kaggle)`.
- **Honest caveat:** the first attempt's conformal thresholds were calibrated on a different score
  than they thresholded, producing FPR 0.28–0.60. This version pins calibration to the statistic.

## 6. Evaluation — STRICT protocol

- Strict labels (node-level TP; neighbourhood credit reported separately if used).
- Top-B precision/coverage at B ∈ {10, 100, 1000} with a declared, label-free tie-break.
- ≥ 3 seeds (42, 7, 123): mean, interval, min/max.
- Independent selection: EPSILON, ALPHA, thresholds, checkpoints fixed before test; no test-label
  selection.
- Chronological splits asserted in code.
- Transparent per-node, per-seed scores saved to `results/` so every number is recomputable.
- Outputs: `results/strict_checklist.csv`, per-seed score dumps, ablation table.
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

## Figures (all six, per Section 8)

1. `R_c` vs `N_c` scatter
2. identity confusion
3. evasion vs budget (aware vs agnostic)
4. evasion vs sphere width
5. FPR vs alpha calibration curve
6. ablation table

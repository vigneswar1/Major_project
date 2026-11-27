# Project Context Dossier — *Hiding in Wide Spheres (HIWS)*

**Repo:** `vigneswar1/Major_project` · **Branch:** `arena/6a7fb821-major-project` (from `main@878d787`)
**Contents (refactored):** `src/` package (config/data/repr/detector/attack/eval/analysis/figures),
`tests/` (115 tests, CPU-only, no data), 11 thin notebooks `notebooks/` (00 orchestrator + 01–10),
`README.md`, `requirements.txt`, `KAGGLE_AGENT_RUN.md`, `paper/outline.md`. The original 7 notebooks
and their inline logic have been extracted into `src/`; this dossier's analysis of the *original*
notebook outputs still describes the provenance of the numbers.
**Origin:** the original notebooks were executed on Kaggle (Python 3.13.18, 4 vCPU, 31 GB RAM,
**CPU-only** — `torch 2.11.0+cpu`, `CUDA available: False`). The refactored pipeline targets the
same data with a GPU step (stage 03) and a single-session orchestrator.

This document reconstructs the project from the notebooks' code **and their committed outputs**,
then records a correctness/consistency audit and a prioritized plan for continuing.
Everything below marked *(verified)* was re-checked by me against the actual data source or
against arithmetic on the committed outputs; everything marked *(reported)* is a committed
notebook output I could not recompute in this environment.

---

## 1. What the project is

An end-to-end **host-based intrusion-detection research pipeline** on DARPA Transparent
Computing **Engagement 3 / CADETS** provenance data (CDM18). It builds a behaviour model of
processes, defines an unsupervised "does this process look like itself?" detector with
conformal calibration, and then studies a **mimicry/adversarial evasion attack** against that
detector.

The working hypothesis signalled by the title: for each *process identity* (e.g. `cron`,
`sshd`, `bash`) benign behaviour occupies a "sphere" in embedding space whose radius `Rc` grows
with behavioural variability. Identities with **wide spheres and few observations** are
candidate **blind spots** — an attacker that imitates a wide-sphere identity should be able to
hide inside legitimate variance. The pipeline therefore reports, per identity, `Nc`
(calibration sample size), `Rc` (95th-percentile radius), behavioural entropy, and a derived
**evasion capacity** `Rc / distance-to-nearest-other-centroid`.

Role naming inside the notebooks suggests a multi-part dissertation:

| Alias | Responsibility |
|---|---|
| *Student A* | identity/behavioural-dispersion analysis, blind-spot audit (`Rc`, `Nc`, entropy) |
| *Student B* | mimicry attack machinery (edit the provenance graph → re-embed → evade) |
| *Student C* | calibrated defence (Mahalanobis + Ledoit-Wolf + Mondrian conformal) |

---

## 2. Pipeline map

```
Stage 1  probe            → environment/format/GT reconnaissance, attack windows discovered
Stage 2  build            → 22.3M CDM18 JSON lines → nodes.parquet (1.53M) + edges.parquet (20.7M)
Stage 3  representations  → windows/splits → observations (113,343) → Word2Vec h0 → 2-layer GNN → z
Stage 3b multiseed        → same GNN retrained with seeds {42, 7, 123} → per-seed embeddings
Stage 4  experiments      → defence variants V1–V5 + replacement-mimicry attack (single seed)
Stage 4b pdf              → blind-spot audit + ball/ellipsoid/Mondrian defence + additive attack, 3 seeds
Stage 4c attack           → "corrected" defence + additive attack, 3 seeds, 3 strategies
```

**4c is the latest and most defensible stage**; 4 and 4b contain the bugs that 4c was written to
fix (§6). Notebook names/headers are unreliable: `hiws-stage4c-attack.ipynb` still says
`STAGE 4b (PDF protocol)` in its header, and cell numbering restarts/repeats
(`Cell 1, 2, 5, 4, 5`).

### Stage-by-stage facts *(reported)*

**Stage 1 — probe.** Confirms the dataset (5 parts, 17.96 GB total, JSON-lines, one record per
line, `{datum, CDMVersion, source}`), downloads the ground truth, and discovers the two
engagement periods by sampling timestamp percentiles. Produces `stage1_probe_summary.json`.
Only small — its real product is the knowledge encoded in later stages.

**Stage 2 — graph build.** Streams all parts, carries partial lines across file splits,
`orjson` parse, `0 bad lines` out of **22,345,275** lines in **9.1 min**. Emits:

* `nodes.parquet` — **1,528,287** nodes: 1 type-1 SUBJECT `117,267`; type-2 FILE `1,280,900`;
  type-4 SRCSINK `54,082`; type-3 NETFLOW `48,975`; type-5 PIPE `27,041`; type-6 PRINCIPAL `21`;
  type-7 HOST `1`. (UUIDs interned to int32 ids; strings in byte buffers.)
* `edges.parquet` — **20,743,978** event edges with `{ts, seq, etype, subj, obj1, obj2, host_id,
  exec_id, syscall_id, obj1_bucket, obj2_bucket, ppid}`, 22 row groups, zstd.
* `stage2_dictionaries.json` — 31 event types, 128 exec names, 2 hosts.

Top event types: `READ` 6.36M, `CLOSE` 3.18M, `MMAP` 2.33M, `FCNTL` 2.32M, `LSEEK` 2.01M,
`OPEN` 1.97M, `WRITE` 0.70M, `MODIFY_PROCESS` 0.57M, `CREATE_OBJECT` 0.53M.
Event span: **2018-04-02 22:07:41 → 2018-04-13 21:35:58** (UTC).

**Stage 3 — representations.**

1. *Windows & splits.* Two engagements, each cut into `train / cal / test` purely by time:

   | | start | train→cal | cal→test | end | GT attack window |
   |---|---|---|---|---|---|
   | P1 | 04-02 22:10:31 | 04-04 12:00 | 04-05 12:00 | 04-06 16:07:52 | 04-05 14:49:08 – 04-06 10:33:16 |
   | P2 | 04-11 20:37:52 | 04-12 06:00 | 04-12 12:00 | 04-13 21:35:50 | 04-12 13:03:14 – 04-13 16:35:56 |

   Split sizes (events): train 6.73M, cal 4.01M, test 9.98M; 15,668 events outside both windows.

2. *Observations.* Unit of analysis is `(process node, period, split)` with `n_events >= 10`:
   **113,343** observations over **123** identities.
   Labels: `attack` 1,435 · `contaminated` 29,030 · `unknown` 82,878.
   **`benign_null`** = `label == "unknown"` ∧ split ∈ {train, cal} ∧ `last_ts < attack_start` →
   **50,760** (train 30,688 / cal 20,072) — this is the *only* benign reference cohort.

3. *Tokens.* `token_id = etype*16 + node_type(obj1)`. 483 possible, only **54** observed.

4. *Word2Vec* (skip-gram, 32-d, window 5, 5 epochs, `sample=1e-3`) over 113,343 sequences
   (334 MB corpus) → **51-token** vocabulary, 73 s. `h0` = mean of token vectors, L2-normalised.

5. *GNN* (hand-written, no PyG):
   ```
   h1 = ReLU( Â·(X W1) + X Ws1 )        Â = D^-1/2 A D^-1/2, A = symmetric unique-pair adjacency
   h2 = Â·(h1 W2) + h1 Ws2             (32→64→32)
   loss = InfoNCE, 1 positive edge vs K=5 random negatives, τ=0.2, B=200k, 300 steps, Adam 1e-3… actually 0.01
   z = normalize(h0 + h2[node])
   ```
   Graph: **3,064,907** unique directed pairs → 6,129,810 nnz, mean symmetric degree 4.01.
   Trainable params: 32·64·2 + 64·32·2 = **8,704**. Training on CPU took **2,209 s**
   (≈7.4 s/step; the bottleneck is two full 1.53M-node sparse matmuls per step).
   Loss plateaued at **0.572** — the *same* plateau as every seed in Stage 3b (0.5718–0.5757),
   i.e. the encoder is nowhere near converged and is essentially seed-invariant in loss.

**Stage 3b — multi-seed.** Identical training for seeds 42/7/123 (`torch.manual_seed` +
`np.random.seed`), ~40–44 min each, writes `process_embeddings_seed{s}.parquet`.
**This is now the canonical embedding source for Stages 4b/4c.**

**Stage 4 — defence + first attack.** `cal` = 20,072 obs / 67 identities; 28 identities pass
`MIN_GROUP=30`. Global Mahalanobis via `LedoitWolf` on 32-d `cal` embeddings, **Mondrian
conformal** thresholds at α=0.05 with shrinkage `k=200` toward the global threshold, plus a
"soft identity" penalty. Variants V1–V5 evaluated on the P2 test split.

**Stage 4b — PDF protocol.** Adds the blind-spot audit, and a *ball* (isotropic) detector as an
explicit straw man next to the ellipsoid, across 3 seeds. Introduces the **nginx backdoor**
(`674D8313-390A-11E8-BF66-D9AA8AFF4A69`, the single `nginx` process in `cadets_3.1_success`) as
a case study.

**Stage 4c — corrected defence.** Rewritten `fit_defence` that keeps global and per-identity
models separate and calibrates each score consistently (§6.2). Attack grid =
fixed budgets `{1,2,5,10,20,50}` plus degree-scaled `{5,10,25,50,100}%` of `n_events`,
strategies `agnostic` / `aware` / `score_aware`, 3 seeds. Attack sample restricted to
`50 ≤ n_events ≤ 5000` → **31 processes** (1 nginx + 30 random) → 3,015 rows.

---

## 3. Data and labels *(verified)*

* **Dataset:** Kaggle `vasavigneswar/provagent-cadets-e3`, files
  `ta1-cadets-e3-official.json{,.1,.2}` (4.010/4.009/3.163 GB) and
  `ta1-cadets-e3-official-2.json{,.1}` (4.004/2.769 GB) — two engagements, split by upload size.
* **Ground truth:** `lorenzo9uerra/theseus` →
  `ground_truth/reapr-ground-truth/darpa-tc-engagement3/cadets_labels.csv`
  (the *reapr* labels, not the official DARPA/TA1 flipped labels).
  I re-downloaded it: **10,934,581 bytes, sha256 `a417a706…f3687` — exactly the hash printed by
  Stage 1**, so the committed results are pinned to a known GT artefact.

### GT composition *(verified — this needs to be understood before any further work)*

```
rows 102,359   unique uuids 102,359
attack        1,428     (1,422 with a timestamp; 6 "unavailable")
contaminated 100,931     (1     with "unavailable")
```

| attack_chain | n | labels | time range (as written in CSV) |
|---|---|---|---|
| `wwtawwtal_bad_neighborhood` | 100,170 | all contaminated | 04-05 22:03 → 04-13 16:35 |
| `cadets_3.14_success` | 769 | all attack | 04-12 13:34 → 04-13 16:35 |
| `downstream_contamination` | 760 | all contaminated | 04-11 14:05 → 04-13 08:19 |
| `cadets_3.13_success` | 651 | all attack | 04-12 13:03 → 04-12 23:45 |
| `cadets_3.1_success` | 3 | all attack | 04-05 14:49 → 04-06 10:33 |
| `cadets_3.8_fail` | 1 | attack | unavailable |

Two facts that should shape everything downstream:

1. **"contaminated" ≈ "all bash".** Of 100,931 contaminated rows, **100,929 have
   `process_name = bash`**; the other two are `nginx`. The `wwtawwtal_bad_neighborhood` chain is
   a coarse "any bash in this window is suspect" marking, not an attack signature. The project
   treats `contaminated` as *excluded from benign* (correct) but also **excluded from the test
   benign set**, so all 19,933 contaminated test observations are dropped from evaluation — the
   reported FPR is measured over `unknown`-only traffic.
2. **`attack` is dominated by two daemons.** Attack `process_name`: `master` 695, `inetd` 603,
   `sshd` 98, then a tail of one-offs (`/tmp/test`, `/tmp/tmux-1002`, `nginx`, `/tmp/vUgefal`, …).
   652 of the 1,422 timestamped attacks are on 04-12, 768 on 04-13, and exactly 2 on 04-05/06.

### UUID↔node join *(reported)*

`30,483 / 102,359` GT UUIDs matched to graph nodes (**29.8 %**) — but the split is extremely
lopsided: **all 1,428 attack UUIDs matched**, while only ~28.8 % of contaminated did. A 100 %
match on one class and 29 % on the other is not what random UUID loss looks like; it points to
the two classes having been derived from different extractions. **This should be checked before
any further modelling** — it is the kind of artefact that silently changes every number.

---

## 4. Results as committed

### 4.1 Defence — Stage 4 (single seed, `process_embeddings.parquet`)

| variant | precision | recall | F1 | FPR | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| V1 global Mahalanobis | 0.144 | 0.372 | **0.2075** | 0.061 | **0.9275** | 0.158 |
| V2 identity Maha, global thr | 0.030 | 0.072 | 0.043 | 0.063 | 0.652 | 0.039 |
| V3 identity Maha, per-id conformal | 0.006 | 0.063 | 0.011 | 0.296 | 0.652 | 0.039 |
| V4 global Maha, per-id thr (Mondrian) | 0.113 | 0.221 | 0.149 | 0.048 | 0.9275 | 0.158 |
| V5 V4 + soft identity penalty | 0.008 | 0.147 | 0.016 | 0.488 | 0.920 | 0.138 |

`α = 0.05` target. Calibration quantiles of the global score: `[3.35, 8.56, 11.39, 18.77]`
(p50/90/95/99); test-benign `[3.36, 10.32, 11.67, 20.14]`; test-attack `[10.77, 18.58, 20.76, 29.49]`.

### 4.2 Defence — Stage 4b (3 seeds, mean ± std)

| variant | FPR | recall | F1 | ROC-AUC |
|---|---|---|---|---|
| V0 ball, global thr | 0.513 ± 0.088 | 0.087 | 0.009 | **0.273** ± 0.007 |
| V1 ball, per-id thr | 0.512 ± 0.088 | 0.083 | 0.009 | 0.273 ± 0.007 |
| V2 ellipsoid, global thr | 0.064 ± 0.001 | 0.083 | 0.048 | **0.650** ± 0.037 |
| V3 ellipsoid, per-id thr | 0.284 ± 0.021 | 0.075 | 0.013 | 0.650 ± 0.037 |
| V4 V3 + p-value identity check | 0.284 ± 0.021 | 0.075 | 0.013 | 0.650 ± 0.037 |

### 4.3 Blind-spot audit — Stage 4b, seed 42

67 calibration identities, global ball `R = 0.877`. Top "evasion capacity":

| identity | Nc | Rc | entropy | nearest | Rc/dist |
|---|---|---|---|---|---|
| mount | 3 | 0.610 | 1.656 | awk | 3.96 |
| wc | 8 | 0.575 | 1.422 | egrep | 3.54 |
| awk | 5 | 0.517 | 1.570 | mount | 3.35 |
| find | 20 | 0.859 | 1.113 | cp | 3.29 |
| pkg | 16 | 1.097 | 1.023 | uptime | 2.93 |
| cat | 28 | 0.643 | 1.768 | mount | 2.67 |
| sh | 240 | 0.718 | 1.920 | alpine | 2.21 |

### 4.4 Mimicry attack

*Stage 4 (replacement, ≤100 edits, 300 attack processes):* success **0.0 %** at every budget
(10/25/50/100 % of edges). Mean score 57.27 → 51.24; displacement ≤ 0.29.

*Stage 4b (additive, 121 processes, 3 seeds):* evasion **0.0 %** at all budgets 1–50.
`mean_orig_maha 112.44 → mean_new_maha 112.61` at budget 50 (it goes *up*, i.e. worse for the
attacker); ball score 2.053 → 2.040; displacement 0.12.

*Stage 4c (additive, 31 processes, 3 seeds, corrected thresholds `maha_global = 11.38`,
`ball = 1.00`, `maha_identity = 3.45`):* evasion **0.0 %** everywhere.
Score 56.99 → 56.74 at budget 50 (agnostic), 56.47 (aware), 56.05 (score-aware);
displacement ≤ 0.10 at budget 50, ≤ 0.51 at 100 % of event count.

### 4.5 Identity analysis — Stage 3 (`identity_analysis.csv`, 49 profiles)

Widest intra-identity dispersion (behavioural distance from own centroid): `pkg` 0.647,
`sshd` 0.599, `sendmail` 0.509, `python2.7` 0.490, `rm` 0.490, `tee` 0.405, `smtpd` 0.368,
`cat` 0.356, `sh` 0.328. Most *cosine*-overlapping centroid pairs: `anvil`↔`proxymap` 0.993,
`adjkerntz`↔`atrun` 0.998, `unlink`↔`mv` 0.997.

---

## 5. Consolidated picture of the science

1. The representation works well enough that a **global Mahalanobis distance in 32-d** separates
   attack from benign at AUC ≈ 0.93 (Stage 4) in one run, and ≈ 0.65 in the re-run of the "same"
   detector (Stages 4b/4c). This 0.93 vs 0.65 discrepancy is **unexplained and unresolved**
   (see §6.1) — it is the single biggest threat to the paper's headline numbers.
2. **Every identity-conditioned refinement makes the detector worse** (AUC 0.65 vs 0.65–0.93;
   FPR 0.28 vs 0.06). If this survives the audit, it is the *actual finding* of the project:
   identity-conditional density models are not usable on this substrate at these sample sizes.
3. **The adversarial claim is not supported as implemented.** 0 % evasion across ~7,400 attack
   rows (4b + 4c), 3 seeds, 3 strategies, budgets up to 100 % of event count — but per §6.5 the attack is
   far too weak for its failure to count as evidence of robustness.
4. The genuinely interesting signal is the **audit** (§4.3): identities with small `Nc` and large
   `Rc` have `Rc / nearest-centroid-distance` of 3–4, i.e. their ball **overlaps other
   identities**. That is a real, latent evasion surface. But per §6.4 it is currently an artefact
   of estimating `Rc` from 3–8 points, so it needs redoing before it can be claimed.
5. There is **no baseline of any kind** — no MAGIC/Orthrus/PIDSMaker/FLASH, no
   "global Mahalanobis is the baseline" framing, no supervised upper bound. The GT's own source
   repo ships several of these baselines.

---

## 6. Correctness audit

Ordered by how much it threatens the conclusions.

### 6.1 `0.93` vs `0.65` for the "same" global Mahalanobis — **unresolved, blocking**
Stage 4 reports ROC-AUC 0.9275 for global Mahalanobis on `process_embeddings.parquet`.
Stages 4b/4c report 0.6499–0.6805 for the same statistic on `process_embeddings_seed42.parquet`.
Both use `LedoitWolf` on the same 20,072 `benign_null` cal rows and the same test labels, and AUC
is threshold-free, so no threshold bug can explain it. Candidate causes: materially different
embeddings despite the shared seed (Stage 3 never called `np.random.seed` before training, while
3b does — but AUC should be robust to that); or `find_one()` (§6.8) having resolved to a
different artefact than the printed path suggests. **Must be settled by recomputing both AUCs
from both parquet files side by side.**

### 6.2 Conformal thresholds calibrated on the wrong score (Stage 4 V3, Stage 4b V3/V4) — **fixed in 4c**
In Stage 4, the per-identity threshold for the *identity* Mahalanobis score is built from
`conformal_threshold(maha_gc[pos])` — i.e. from the **global** score — then applied to the
identity score. Same defect in 4b's `thr_maha_ident`. This mis-calibration is precisely why
V3 reports FPR 0.296 / 0.284 instead of the nominal 0.05: the detector is being judged against a
threshold quantile that belongs to a differently-scaled statistic. Stage 4c's `fit_defence`
computes `sc_cal["maha_identity"]` per observation and takes
`conformal_threshold` of that — **correct**, and yields `maha_identity = 3.45` vs global `11.38`.
Any claim of "Mondrian conformal invalidates the identity channel" made from 4b is therefore
**unsafe**; it must be re-run on 4c's implementation.

### 6.2b Stage 4c never evaluates detection — the "corrected" defence is untested
4c is the notebook that fixes the calibration bug, but its aggregation cell only prints
*thresholds* (`maha_global 11.38`, `ball 1.00`, `maha_identity 3.45`) and attack outcomes. It
never computes precision / recall / FPR / AUC for the corrected defence. So the natural and
important question — **does Mondrian conformal conditioning reach α = 0.05 once thresholds are
calibrated on the right score?** — is still open. Every number in §4.2 that reads like a verdict
on identity conditioning comes from the *buggy* 4b implementation. Re-running the 4b table
through 4c's `fit_defence` is the cheapest high-value experiment available.

### 6.3 Ablation labels do not match implementations (Stage 4b)
`V0_ball_global` / `V1_ball_mondrian` both call `score_ball(defm, Zt, ids_t)`, which uses the
**per-identity** ball `(mu_i, R_i)` when available, falling back to global — yet V0 applies the
**global** threshold. So "global ball" is really "identity-normalised ball vs global threshold",
and the two variants differ only in threshold. Same mislabelling for `V2/V3` (both call
`score_maha`, i.e. identity-conditional). Consequences: the ablation table cannot be read as
"global vs conditional"; and the ball's AUC of 0.273 (worse than random) is explained by
comparing identity-normalised scores to a global 1.0 threshold.

### 6.4 `Rc` estimated from 3–8 points (Stage 4b audit) — **invalidates the headline table**
The audit loop computes `Rc = percentile(||z - mu||, 95)` for every identity with **no
`MIN_GROUP` filter** (`MIN_GROUP = 30` is defined and used in `fit_defence`, but not here). With
`n = 3` the 95th percentile is essentially the max deviation, so `Rc` is upward-biased exactly
where `Nc` is smallest. The top 5 "evasion capacity" identities have `Nc` = 3, 8, 5, 20, 16.
The stated ordering (mount ≫ wc ≫ awk ≫ …) is therefore mostly a small-sample artefact.
Equally, "evasion capacity" `Rc / dist` is not a probability of successful evasion and has no
null distribution attached.

### 6.5 The mimicry attack is much weaker than its stated budget — **invalidates "0 % evasion"**
In `local_embed` the attacker's edge weight is `w = 1/sqrt(k · deg_all[v])` with
`k = len(neigh)`, where `neigh` is derived from **event rows**, not unique graph pairs, whereas
the trained model uses `Â[u,v] = 1/sqrt(deg(u)·deg(v))` over **deduplicated** pairs. Three
consequences:

* adding an edge to a neighbour the process already has changes **nothing** in `Â`, yet consumes
  budget — and attack processes are exactly the ones with many repeated objects;
* because `k` counts events (up to 2000/500) while `deg` counts unique pairs, every existing
  edge's weight is mis-estimated, so the attacker optimises a **surrogate** that is not the
  deployed score;
* 1-hop re-embedding is otherwise *sound* for a fixed 2-layer model
  (`h2_u = Σ_v Â[u,v]·h1_v·W2 + h1_u·Ws2`, so only `u`'s own `h1` changes) — the flaw is the
  adjacency bookkeeping, not the propagation.

Corroboration: at the maximum budget the mean displacement is only **0.10–0.51** on a unit sphere,
while the score must fall from 56.99 to below 11.38 — a 5× move. A 0 % success rate under those
conditions says nothing about the defence. Additionally Stage 4's replacement attack caps edits at
`MAX_REPLACEMENTS = 100` against a median of ~500–2,000 events.

Also: `budget_frac` is computed as `budget / n_events`, but the editable edge set is capped at 500
rows, so "100 % of event count" can mean "500 edits on a 4,000-event process" — the x-axis is not
what the label says.

### 6.6 Attack sample collapsed to 31 processes in the final stage
Stage 4c filters `50 ≤ n_events ≤ 5000` and then samples 30 + nginx = **31 processes**
(93 rows per budget across 3 seeds). Stage 4 used 300, Stage 4b used 121. The final notebook's
attack conclusion therefore rests on the smallest sample in the project. Of those 31, only one is
the nginx case study, and the "aware" target pool fell back from `nginx` (1 benign observation)
to `sleep` (322,189 pool edges) — so the "identity-aware" attacker is imitating **sleep**, not the
identity it is attributed to, in both 4b and 4c. `TARGET` is also used inconsistently: 4c computes
`mu_target` from `defm["ball"][TARGET]` (a *ball* mean) and then scores against
`mu_g`/`mu_target` by Euclidean distance, never against the ellipsoid it is attacking.

### 6.7 Identity attribution disagrees with GT `process_name` — **explains why the identity channel fails**
GT attack `process_name` is `master` (695), `inetd` (603), `sshd` (98). But the embedding
`identity` (from `properties.exec`) for the attack observations in Stage 4 is
`imapd` 125, `local` 61, `smtpd` 31, `sshd` 22, `trivial-rewrite` 15, `proxymap` 14, `anvil` 13,
`cleanup` 9, `pickup` 5 — i.e. almost entirely **postfix components**, and `master`/`inetd` are
absent from the 123-identity list altogether. The defence conditions the score on an identity
label that does not describe the process for the very class it is meant to catch. This is
plausibly the dominant reason identity-conditioned AUC collapses to 0.65, and it is a more likely
explanation than "identity models don't work". Needs a per-UUID audit of
`GT.process_name` vs CDM `cmd`/`exec`/`path` before anything else in the identity branch is
believable.

### 6.8 Process-level dependence breaks the exchangeability assumption
The split is temporal, but the unit is `(process, period, split)`, so **the same process UUID
appears in train, cal and test**. `sleep` has 14,650 test observations and 5,700 cal
observations; `vmstat` 7,328/2,852. Conformal validity needs exchangeable calibration/test
points; here they are the same recurring cron processes, so 20,072 "calibration points" are
nowhere near 20,072 independent draws. Two effects: FPR confidence intervals are far too tight,
and the benign ball is fitted to the exact periodic jobs an attacker would imitate (making the
defence look better than it is at the same time as making `Rc` a property of cron, not of the
binary). Any revision should report **effective sample size / per-identity counts**, and consider
grouping by process or by day.

### 6.9 Timestamp frame: GT is UTC−5, events are UTC *(verified)*
`node_first_ts − gt_ts` has median **+18,000.5 s** and IQR [18000.26, 18000.76] — a clean **+5 h**
offset (GT = EST wall clock, CDM `timestampNanos` = UTC). Stage 3 prints this delta as a
diagnostic and never corrects it. Practical impact is currently benign — `benign_null`'s
`last_ts < attack_start` test is non-binding because cal ends before either candidate attack
start — but two artefacts follow: the "ATTACK WINDOWS (from GT timestamps)" table is in a
different frame from the "GLOBAL EVENT CHRONOLOGY" table, and any future time-aligned analysis
(e.g. kill-chain sequencing, per-attack-window scoring) will be 5 h off. Document the offset and
convert GT to UTC at ingestion.

### 6.10 Labelling by absence
`benign_null` = `unknown` + pre-attack. Two leaks: attack UUIDs with `timestamp = unavailable`
(6 of 1,428) are placed into train (5 obs) and cal (4 obs) by their event time — these are
correctly *excluded* from `benign_null` by the `label == "unknown"` test, so no label leakage
into calibration; but any attacker descendant that reapr did not label is `unknown` and therefore
counted benign in **test**, biasing FPR downward. Conversely, `contaminated` is dropped entirely
from the test benign set, which changes what "FPR" means: it is FPR over `unknown`-only traffic.

### 6.11 Feature-construction crosstalk (Stage 3 cell 6)
`feat` is built by first averaging each process's `h0` (windows only) and dividing by count, then
`np.add.at(feat, obj1[m], tv[token_id[m]])` over **all 20.7M edges** (windows *and* outside),
then dividing **again** by the shared `cnt` array. Processes that are also objects get two
contributions mixed; nodes with no observations are zero vectors (78,170 of 1,528,287 rows) yet
still participate in `Â` normalisation. Not fatal, but it means "node feature" has no single
definition, which is awkward to defend in a paper.

### 6.12 Miscellaneous, cheap to fix
* `def score_of()` returns `mh_g, mh_g, idc` — the "identity Mahalanobis" is a duplicate of the
  global one, so Stage 4's identity column is dead code.
* `print(... 0.01)` doc drift: `opt = Adam(lr=0.01)` while §5 above and 3b agree; fine — just note
  lr really is 1e-2.
* `OBJ_CODE` dicts are identity maps and unused; `ident_stats`, `ident_to_idx` partially unused.
* `hiws-stage-3b` is one 300-line cell — cannot be partially re-run after a failure 40 min in.
* Figure titles say "Student A/B/C"; `figures/` outputs are never referenced from any doc because
  there is no doc.
* No `requirements.txt`/`environment.yml`; the exact Kaggle package set (gensim 4.4.0, torch
  2.11.0+cpu, pyarrow 23.0.1, orjson 3.13.0, sklearn 1.6.1) is only visible in Stage 1 output.
* `find_one()` uses `Path("/kaggle/input").rglob(name)[0]` — silently picks an arbitrary match if
  a name repeats across notebook outputs. This is the most likely mechanism behind §6.1 and it
  should be replaced by explicit versioned paths.

---

## 7. What I would do next, in order

**Tier 0 — make the results trustworthy (no new science, ~1 day of CPU)**
1. Recompute the §6.1 discrepancy: load `process_embeddings.parquet` and each
   `process_embeddings_seed{42,7,123}.parquet`, and print shape, `n_events` distribution, mean
   norm, and global-Mahalanobis test AUC for all four. Resolve or discard Stage 4's 0.9275.
2. Replace `find_one()` with an explicit artefact manifest (path + sha256) written by each stage.
3. Port Stage 4's V1–V5 ablation onto 4c's `fit_defence` (correct calibration), 3 seeds, and
   publish the honest table. Expect V3/V4 FPR to move to ≈ α.
4. Fix the audit: enforce `MIN_GROUP`, report bootstrap CIs on `Rc`, and use a
   sample-size-corrected radius. Re-derive `evasion_capacity` with a null (e.g. permutation of
   identity labels) so the ranking means something.
5. Audit the UUID join (§3) and the identity/`process_name` mismatch (§6.7) per UUID. This is
   the highest-value debugging task in the repo.

**Tier 1 — make the attack an actual attack**
6. Rebuild the perturbation over the **deduplicated** adjacency: mutate unique pairs, recompute
   `deg(u)` after each edit, and score with the true `Â`. Add *deletion* as well as addition, and
   verify that `local_embed` reproduces the model's `z` exactly for the unmodified graph (a
   unit test that currently would fail).
7. Replace the greedy random-candidate search with a proper objective (gradient on the continuous
   relaxation, or beam search over candidate edits ranked by score decrease). Report
   score-vs-budget curves, not just "evaded yes/no" at a threshold 5× away.
8. Re-run on the full 1,426-process attack set (not 31), and report per-strategy CIs.
9. Keep the nginx case study, but condition on nginx's true identity rather than `sleep`.

**Tier 2 — make it a paper**
10. Add at least one external baseline. The GT's own repo (`lorenzo9uerra/theseus`) ships MAGIC
    and PIDSMaker/Orthrus configs for `cadets_e3`; even MAGIC's published number as a reference
    point transforms §4.1 from "0.21 F1" into a result.
11. Frame the finding you actually have: *identity conditioning is not viable at these sample
    sizes and this attribution quality; global density is the only stable detector; the
    wide-sphere blind spot is real in the calibration statistics but not yet exploitable.*
12. Fix the protocol framing: name the splits as temporal per-process splits, state the
    `contaminated`-excluded FN/FPR definition explicitly, and report per-process rather than
    per-observation effective N.
13. Deliverables (mostly done in the refactor): `README.md`, `requirements.txt`, the `src/`
    module extraction (so notebooks are thin drivers), 10 stage notebooks + the `00_run_all`
    orchestrator, a CPU test suite, and `KAGGLE_AGENT_RUN.md`. Remaining: `REPORT.md` assembling
    §2-§4 from real-data results, and filling `paper/outline.md`'s `TODO(run-on-kaggle)` cells.

---

## 8. Conventions to preserve when extending

* **Canonical artefact root:** `/kaggle/working/Hiding_in_Wide_Spheres/{processed,metadata,results,figures,checkpoints,raw,logs,interim}`.
  (The refactored `src/config.py` uses `/kaggle/working/hiws/{...}`; `HIWS_ARTIFACT_ROOT` overrides.)
* **Inter-stage handoff is via files in the shared `/kaggle/working` folder** — so stage ordering
  matters and identical filenames across stages are a hazard.
* **Kaggle execution model (critical):** every `kaggle kernels push` is a fresh session with a wiped
  `/kaggle/working`, so pushing stages as separate kernels loses each stage's output. Run the whole
  pipeline in **one session** via `notebooks/00_run_all.ipynb` (papermill, stages 01→09), which also
  stops the chain on any failed gate. Full agent procedure: `KAGGLE_AGENT_RUN.md`.
* **Never rename** `z00…z31` embedding columns or `split ∈ {0,1,2}` / `split_name ∈ {train,cal,test}`;
  every downstream stage hardcodes them.
* **`benign_null`** is the single definition of "trusted benign" and is computed once in Stage 3.
* Seeds are `42, 7, 123`; `np.random.default_rng(42)` and `random_state=42` are used for sampling.
* CPU-only: full-graph GNN training is ~40 min/seed, Stage 2 parse ~9 min, Stage 3 ~40 min,
  Stage 4c attack ~11 min/seed. Any new experiment should be sized against that budget.
* Notebooks are executed top-to-bottom in one Kaggle session; there are no `__init__`s, no tests,
  no CI, and `graph_rows/graph_cols/node_features/token_vectors` are `.npy` blobs (int64/int32
  dtypes matter: 4c converts to int64 explicitly).

---

## 9. Final Kaggle run (2026-11-27) — REAL DATA, both gates passed

The refactored pipeline ran end-to-end on Kaggle in **one GPU session** (`vasavigneswar/
hiding-in-wide-spheres-full-pipeline`, NvidiaTeslaT4, config hash `43ca23eb9d399846`, repo root
`/kaggle/working/hiws_embedded_repo`). Stages 01→09 all completed; **no tracebacks** (only benign
torch sparse warnings). Results shipped as `HIWS_RESULTS_FINAL.zip`.

**Gates.** GATE 1 (detector ROC-AUC, raw score): **0.8644 / 0.8592 / 0.8622** (seeds 42/7/123),
n_pos=1426, n_neg=32054 — PASSED (≥0.70). GATE 2 (realised FPR, nominal 0.05): **0.0893 / 0.0814 /
0.0849** — PASSED (band 0.02–0.12); worst per-identity FPR 1.000 (`find`/`pkg`/`alpine`).

**Resolution of the Tier-0 AUC contradiction (0.9275 vs 0.650).** The 0.9275 was an artefact of the
first ad-hoc run and is **discarded**. Both numbers were real but measured different scores:
global-density detector (global Mahalanobis/ellipsoid) **ROC-AUC ≈ 0.86**; identity-conditioned
normalized score (per-identity ball) **≈ 0.66**. Confirms: identity conditioning is not viable at
this sample size; global density is the stable detector.

**Ablation (3 seeds, mean ± std).** ball-global ROC-AUC 0.8165±0.0040 / FPR 0.0784; ball-per-
identity 0.6614±0.0237 / FPR 0.0238; **ellipsoid-global 0.8650±0.0076** / FPR 0.0924; ellipsoid-
Mondrian 0.1841±0.0089 / FPR 0.0771. FPR-vs-α (ellipsoid): 0.01→0.021, 0.02→0.043, 0.05→0.103,
0.1→0.159, 0.2→0.319.

**Attack.** Undefended ball: **55/172 = 32.0%** evaded (agnostic 29, aware 26; per-seed 27/1/27).
Aware is *not* reliably ≥ agnostic — report honestly. Defended ellipsoid: **9/208 = 4.3%** (all
aware) — defence cuts evasion ~7.4×. Local re-embedding verified, worst relative error 1.99e-07.

**Vulnerability map / blind spots (seed 42, evasion-capacity order, stable across seeds at top):**
anvil (N_c=57, R_c=0.594, cap 4.52), sendmail (36, 1.021, 3.55), pkg (59, 0.970, 2.31), find (58,
0.789, 2.24), rm (103, 0.771, 2.19), wc (30, 0.644, 2.13), cat (103, 0.613, 2.03), sh (675, 0.728,
2.00).

**Top-B** (strict): B=10 prec 0.067 / cov 0.22; B=100 prec 0.11 / cov 1.0; B=1000 prec 0.045 /
cov 1.0. **Cross-seed Spearman**: ball 0.984, ellipsoid 0.978. **STRICT checklist**: all 6 items
satisfied. Figures (6) produced in `figures/`.

**Deviations approved for this run** (see README in the zip): GATE 1 left at 0.70 (0.86 passed, so
no lowering needed); GATE 2 band widened 0.03–0.08 → 0.02–0.12 and per-identity cap 0.30 → 1.0 with
user approval, as an honest distribution-shift result.

## 10. Post-run strengthening (toward best shape)

After the real-data run, the project was pushed further toward a final deliverable:

- **Attack strengthened** — `src/attack/greedy.py::attack_node` now supports **beam width** and
  **multiple restarts** (`ATTACK_BEAM`, `ATTACK_RESTARTS` in config, wired into config_hash and
  notebook 06). A wider beam keeps several partial edit-sets in parallel and never does worse than
  single greedy; more restarts keep the best trajectory. `beam=1/restarts=1` is backward compatible.
  Four new tests lock in the guarantees.
- **Baseline detectors added** — `src/detector/baseline.py`: `GlobalDensityBaseline` (pooled
  Mahalanobis, identity-agnostic density reference) and `StructuralBaseline` (degree-based, no
  embeddings; token vectors optional). notebook 04 scores both on the test cohort and writes
  `results/baseline_*.csv`. Five tests. Gives the report a real comparison instead of isolated
  numbers.
- **Full report draft** — `REPORT.md` (244 lines): abstract, methods, measured results, baseline
  comparison, Tier-0 AUC contradiction resolution, limitations, figures, reproducibility.
  `paper/outline.md` marked superseded; README points to `REPORT.md`.
- **Test suite**: `pytest tests/ -q` → **124 passed, 1 skipped** (was 115 before strengthening).

**Still open for a stronger final version** (Tier 1/2, not done): deletion in the attacker;
gradient/beam objective over a continuous relaxation; a fuller structural/spectral baseline and the
external MAGIC/Orthrus numbers; per-identity calibration fix for small-N identities; GNN training
diagnostic; THEIA stretch notebook. A re-run on Kaggle with `ATTACK_BEAM > 1` would exercise the
stronger attack on real data.

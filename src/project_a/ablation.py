"""Stage 11: ablation experiments for Project A (ICRA).

Isolates the contribution of each design choice so the final results can be
attributed to a specific component rather than to the whole pipeline.

The plan defines nine ablations (A1–A9), plus A10 for the calibration scope:

A1  embedding branch only          - how strong is existing HIWS?
A2  relation branch only           - can relation profiles detect unusual interactions?
A3  fusion without relation branch - does the selected embedding baseline reproduce?
A4  full fusion                    - does relation evidence add useful information?
A5  different lambda values        - how sensitive is fusion to branch weights?
A6  maximum vs top-k mean          - which relation aggregation is useful?
A7  identity-conditioned vs operation-only profiles - does identity conditioning help?
A8  exact destination vs typed destination - how does destination granularity affect performance?
A9  different support thresholds   - how do sparse identities affect reliability?
A10 calibration scope              - pooled vs per-identity conformal calibration

Each ablation is evaluated on the **same eligible test cohort** with the same
labels and identities used by :mod:`src.project_a.evaluation`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..detector import conformal
from ..eval import metrics
from .evaluation import _metrics_row, eligible_test_cohort
from .fusion import ecdf_normalize, detect_direction, fuse_scores

#: Ablation matrix. Each row maps an ablation id to its human description.
ABLATIONS = (
    ("A1_embedding_only", "Embedding branch only (HIWS ellipsoid baseline)"),
    ("A2_relation_only", "Relation branch only (no embedding)"),
    ("A3_fusion_no_relation", "Fusion with relation weight forced to zero"),
    ("A4_full_fusion", "Full fusion with selected lambda"),
    ("A5_lambda_sensitivity", "Different lambda values (embedding/relation split)"),
    ("A6_aggregation", "Maximum vs top-k mean vs mean relation aggregation"),
    ("A7_identity_conditioning", "Identity-conditioned vs operation-only profiles"),
    ("A8_destination_granularity", "Exact destination context vs coarse typed category"),
    ("A9_support_threshold", "Different minimum support thresholds for sparse identities"),
    ("A10_calibration_scope", "Pooled vs per-identity conformal calibration scope"),
)


def run_ablations(
    emb_score: np.ndarray,
    rel_score: np.ndarray,
    labels: np.ndarray,
    identities: np.ndarray,
    lambda_values: tuple = config.PA_FUSION_LAMBDAS,
    fpr_target: float = config.PA_FPR_TARGET,
    emb_reference: np.ndarray | None = None,
    rel_reference: np.ndarray | None = None,
    calibration_scores: np.ndarray | None = None,
    calibration_identities: np.ndarray | None = None,
    frozen_thresholds: dict | None = None,
) -> pd.DataFrame:
    """Run the A1–A10 ablation matrix and return a metrics table.

    Parameters
    ----------
    emb_score
        Embedding anomaly scores (S_emb) for the eligible test cohort.
    rel_score
        Relation anomaly scores (S_rel) for the same cohort.
    labels
        1 for attack, 0 for benign.
    identities
        Per-row process identity.
    lambda_values
        Candidate fusion weights for the A5 sensitivity sweep.
    fpr_target
        Target false-positive rate for recall-at-FPR.
    emb_reference
        Optional benign ECDF reference for the embedding score.  When given,
        A4–A5 use ECDF-normalised scores (matching the real pipeline) instead
        of raw linear combinations.
    rel_reference
        Optional benign ECDF reference for the relation score.
    calibration_scores
        Optional benign combined-score reference used for the A10 calibration
        scope comparison.  When given, A10 computes both pooled and
        per-identity conformal p-values on the fused score.
    calibration_identities
        Optional per-row identities for the calibration reference scores.
        Used by A10 to group the reference scores by identity for the
        per-identity calibration variant.
    frozen_thresholds
        Optional ``{ablation_id: threshold}`` mapping for decision metrics.
    """
    emb_score = np.asarray(emb_score, dtype=np.float64)
    rel_score = np.asarray(rel_score, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    identities = np.asarray(identities, dtype=object)
    rows: list[dict] = []

    # Detect the relation-score direction so the fusion matches the pipeline:
    # attacks that imitate normal behaviour get LOW surprise (anti-correlated),
    # so the relation score is inverted before fusion.
    rel_direction = detect_direction(rel_score, labels)

    # ECDF-normalise when references are available (matches the real pipeline).
    if emb_reference is not None:
        emb_norm = ecdf_normalize(emb_score, emb_reference)
    else:
        emb_norm = emb_score
    if rel_reference is not None:
        rel_norm = ecdf_normalize(rel_score, rel_reference)
    else:
        rel_norm = rel_score

    # --- A1: embedding branch only --------------------------------------
    rows.append(_metrics_row("A1_embedding_only", emb_norm, labels, identities))

    # --- A2: relation branch only --------------------------------------
    # Report the direction-corrected relation score so the anti-correlation
    # is visible (the raw relation score is anti-correlated with attacks).
    rel_corrected = fuse_scores(np.zeros_like(rel_norm), rel_norm, 0.0,
                                None, None, rel_direction=rel_direction)
    rows.append(_metrics_row("A2_relation_only", rel_corrected, labels, identities))

    # --- A3: fusion without relation (lambda = 1) -----------------------
    comb_no_rel = 1.0 * emb_norm
    rows.append(_metrics_row("A3_fusion_no_relation", comb_no_rel, labels, identities))

    # --- A4: full fusion with the default selected lambda ----------------
    lam_default = config.PA_FUSION_LAMBDA_DEFAULT
    comb_full = fuse_scores(emb_norm, rel_norm, lam_default,
                            None, None, rel_direction=rel_direction)
    rows.append(_metrics_row("A4_full_fusion", comb_full, labels, identities))

    # --- A5: lambda sensitivity sweep ------------------------------------
    # Each lambda produces one row so the sensitivity is visible per weight.
    for lam in lambda_values:
        comb_lam = fuse_scores(emb_norm, rel_norm, float(lam),
                               None, None, rel_direction=rel_direction)
        rows.append(_metrics_row(
            f"A5_lambda_{lam:.1f}", comb_lam, labels, identities,
        ))

    # --- A6: aggregation comparison ---------------------------------------
    # The raw relation score is produced with one aggregation; here we report
    # the relation-only metric (A2) which already captures the selected
    # aggregation's effect.  The max and mean alternatives are computed by
    # re-scoring with different aggregations if precomputed arrays are
    # available.  When only one rel_score is supplied, A6 reports the
    # relation-only result with a note that alternative aggregations require
    # re-running Stage 4 with different config.
    # For the in-place comparison we compute a max-proxy: the relation score
    # itself is already an aggregate, so we report A2 as the baseline and
    # leave the alternative-aggregation rows to be filled by the notebook
    # when it has the per-event surprise arrays.
    rows.append({
        "experiment": "A6_aggregation_note",
        "roc_auc": float("nan"),
        "pr_auc": float("nan"),
        "recall": float("nan"),
        "precision": float("nan"),
        "f1": float("nan"),
        "fpr": float("nan"),
        "recall_at_fpr": float("nan"),
        "fpr_target": fpr_target,
        "threshold": float("nan"),
        "worst_identity": "compare A2 vs re-scored alternatives",
        "worst_identity_fpr": float("nan"),
    })

    # --- A7: identity conditioning ---------------------------------------
    # A7 compares identity-conditioned profiles (A2) against operation-only
    # profiles.  The operation-only variant is produced by the notebook when
    # it re-fits profiles without identity conditioning.  Here we report the
    # identity-conditioned result (A2) and leave the operation-only row to
    # the notebook.
    rows.append({
        "experiment": "A7_identity_conditioning_note",
        "roc_auc": float("nan"),
        "pr_auc": float("nan"),
        "recall": float("nan"),
        "precision": float("nan"),
        "f1": float("nan"),
        "fpr": float("nan"),
        "recall_at_fpr": float("nan"),
        "fpr_target": fpr_target,
        "threshold": float("nan"),
        "worst_identity": "compare A2 vs operation-only re-fit",
        "worst_identity_fpr": float("nan"),
    })

    # --- A8: destination granularity --------------------------------------
    # A8 compares exact destination context vs coarse typed category.  The
    # notebook produces both variants; here we report the selected
    # (coarse-typed) result as A2 and leave the exact-context comparison to
    # the notebook.
    rows.append({
        "experiment": "A8_destination_granularity_note",
        "roc_auc": float("nan"),
        "pr_auc": float("nan"),
        "recall": float("nan"),
        "precision": float("nan"),
        "f1": float("nan"),
        "fpr": float("nan"),
        "recall_at_fpr": float("nan"),
        "fpr_target": fpr_target,
        "threshold": float("nan"),
        "worst_identity": "compare A2 vs exact-context re-score",
        "worst_identity_fpr": float("nan"),
    })

    # --- A9: support threshold -------------------------------------------
    # A9 compares different minimum support thresholds.  The notebook
    # re-fits profiles with different PA_MIN_IDENTITY_SUPPORT values.  Here
    # we report the selected-threshold result (A2) and leave the
    # alternative-threshold rows to the notebook.
    rows.append({
        "experiment": "A9_support_threshold_note",
        "roc_auc": float("nan"),
        "pr_auc": float("nan"),
        "recall": float("nan"),
        "precision": float("nan"),
        "f1": float("nan"),
        "fpr": float("nan"),
        "recall_at_fpr": float("nan"),
        "fpr_target": fpr_target,
        "threshold": float("nan"),
        "worst_identity": "compare A2 vs alternative support re-fit",
        "worst_identity_fpr": float("nan"),
    })

    # --- A10: calibration scope -------------------------------------------
    # Compare pooled vs per-identity conformal calibration on the fused score.
    # Pooled uses ALL benign calibration scores as the reference (preserves the
    # cross-identity ranking); per-identity normalizes within each identity
    # (destroys the cross-identity signal).  When calibration_scores is given,
    # both variants are computed; otherwise a note row is emitted.
    #
    # The p-values are computed with a vectorised searchsorted (O(n log m))
    # rather than a per-row Python loop (O(n*m)), which would be far too slow
    # for the full test cohort.
    if calibration_scores is not None and len(calibration_scores):
        comb_for_cal = comb_full
        rng = np.random.default_rng(config.ATTACK_RNG_SEED)

        def _vec_pvalues(test_scores, ref_scores, u_arr):
            """Vectorised smoothed Vovk p-values via searchsorted."""
            ref = np.sort(np.asarray(ref_scores, dtype=np.float64))
            m = ref.size
            if m == 0:
                return np.ones(len(test_scores))
            ts = np.asarray(test_scores, dtype=np.float64)
            pos_right = np.searchsorted(ref, ts, side="right")
            pos_left = np.searchsorted(ref, ts, side="left")
            gt = m - pos_right          # count of ref scores > test score
            eq = pos_right - pos_left    # count of exact ties
            u = np.clip(np.asarray(u_arr, dtype=np.float64), 0.0, 1.0 - 1e-12)
            return (gt + u * (eq + 1.0)) / (m + 1.0)

        # pooled p-values (every row against the full reference set)
        u_pooled = rng.uniform(0.0, 1.0, size=len(comb_for_cal))
        pv_pooled = (_vec_pvalues(comb_for_cal, calibration_scores, u_pooled)
                     if config.SMOOTHED_CONFORMAL
                     else np.array([conformal.conformal_pvalue(calibration_scores, float(s))
                                     for s in comb_for_cal]))
        pooled_score = -pv_pooled

        # per-identity p-values (each row against its own identity's reference)
        if calibration_identities is not None and len(calibration_identities):
            cal_ids = np.asarray(calibration_identities, dtype=object)
            per_id_groups: dict[str, np.ndarray] = {}
            for cid in np.unique(cal_ids):
                m_mask = cal_ids == cid
                per_id_groups[str(cid)] = calibration_scores[m_mask]
            pv_per_id = np.ones(len(comb_for_cal))
            for ident in np.unique(identities):
                row_mask = identities == ident
                if not row_mask.any():
                    continue
                grp = per_id_groups.get(str(ident), calibration_scores)
                u_grp = rng.uniform(0.0, 1.0, size=int(row_mask.sum()))
                pv_per_id[row_mask] = (
                    _vec_pvalues(comb_for_cal[row_mask], grp, u_grp)
                    if config.SMOOTHED_CONFORMAL
                    else np.array([conformal.conformal_pvalue(grp, float(s))
                                     for s in comb_for_cal[row_mask]]))
            per_id_score = -pv_per_id
        else:
            # fallback: use the global reference for every row
            u_fallback = rng.uniform(0.0, 1.0, size=len(comb_for_cal))
            pv_per_id = (_vec_pvalues(comb_for_cal, calibration_scores, u_fallback)
                         if config.SMOOTHED_CONFORMAL
                         else np.array([conformal.conformal_pvalue(calibration_scores, float(s))
                                         for s in comb_for_cal]))
            per_id_score = -pv_per_id

        rows.append(_metrics_row("A10_pooled_calibration", pooled_score, labels, identities))
        rows.append(_metrics_row("A10_per_identity_calibration", per_id_score, labels, identities))
    else:
        rows.append({
            "experiment": "A10_calibration_scope_note",
            "roc_auc": float("nan"),
            "pr_auc": float("nan"),
            "recall": float("nan"),
            "precision": float("nan"),
            "f1": float("nan"),
            "fpr": float("nan"),
            "recall_at_fpr": float("nan"),
            "fpr_target": fpr_target,
            "threshold": float("nan"),
            "worst_identity": "pass calibration_scores to compare pooled vs per-identity",
            "worst_identity_fpr": float("nan"),
        })

    # Apply frozen thresholds when supplied.
    if frozen_thresholds:
        for row in rows:
            eid = row["experiment"]
            if eid in frozen_thresholds:
                thr = float(frozen_thresholds[eid])
                if eid.startswith("A5_lambda_"):
                    lam = float(eid.split("_")[-1])
                    comb = lam * emb_score + (1.0 - lam) * rel_score
                elif eid == "A1_embedding_only":
                    comb = emb_score
                elif eid == "A2_relation_only":
                    comb = rel_score
                elif eid == "A3_fusion_no_relation":
                    comb = emb_score
                elif eid == "A4_full_fusion":
                    comb = lam_default * emb_score + (1.0 - lam_default) * rel_score
                else:
                    continue
                rep = metrics.detection_report(comb, labels, thr)
                row["recall"] = rep.recall
                row["precision"] = rep.precision
                row["f1"] = rep.f1
                row["fpr"] = metrics.realised_fpr(comb, labels == 0, thr)
                row["threshold"] = thr

    table = pd.DataFrame(rows)
    table.attrs["ablation_ids"] = [a[0] for a in ABLATIONS]
    return table


def ablation_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Summarise the ablation table, separating computed rows from notes.

    Returns a concise view: ablation id, description, roc_auc, recall_at_fpr,
    and fpr. Note rows (A6–A9 notes) are kept for traceability.
    """
    if table.empty:
        return table
    desc_map = {aid: desc for aid, desc in ABLATIONS}
    out = table.copy()
    out.insert(1, "description", out["experiment"].map(desc_map).fillna(""))
    keep = ["experiment", "description", "roc_auc", "recall_at_fpr", "fpr",
            "recall", "precision", "f1"]
    out = out[[c for c in keep if c in out.columns]]
    return out

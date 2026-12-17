"""Stage 5: fuse the GNN embedding score and the relation score (Project A).

Both scores must be on a comparable anomaly scale before they can be combined.  We transform each
to an empirical-CDF percentile using **benign validation reference scores** (``F_val,benign(S)``),
so a higher value always means more anomalous and both live in ``[0, 1]``.  The fused score is the
weighted combination ``lambda * S_emb + (1 - lambda) * S_rel``.

The fusion weight ``lambda`` is selected on a **validation** cohort (never the final test attacks).
If no labelled validation set is available, :func:`select_fusion_weight` falls back to the
predefined :data:`config.PA_FUSION_LAMBDA_DEFAULT` so the weight is never tuned on the test set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config


def ecdf_normalize(scores, reference_scores) -> np.ndarray:
    """Map ``scores`` to empirical-CDF percentiles of ``reference_scores``.

    ``out[i] = fraction of reference scores <= scores[i]``.  Higher input -> higher percentile.
    Empty reference returns the raw scores unchanged (no information to normalise against).
    """
    scores = np.asarray(scores, dtype=np.float64)
    ref = np.asarray(reference_scores, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    if ref.size == 0:
        return scores
    order = np.argsort(ref, kind="stable")
    ref_sorted = ref[order]
    # searchsorted 'right' counts the reference scores <= score (the empirical CDF)
    return np.searchsorted(ref_sorted, scores, side="right") / float(ref.size)


def fuse_scores(emb_score, rel_score, lam: float, emb_reference=None,
                rel_reference=None) -> np.ndarray:
    """``lambda * norm(emb) + (1 - lambda) * norm(rel)``.

    If ``*_reference`` is provided the corresponding score is ECDF-normalised against it first;
    otherwise the raw score is used.  ``lam`` is the embedding share; ``1 - lam`` the relation
    share.
    """
    emb = np.asarray(emb_score, dtype=np.float64)
    rel = np.asarray(rel_score, dtype=np.float64)
    if emb_reference is not None:
        emb = ecdf_normalize(emb, emb_reference)
    if rel_reference is not None:
        rel = ecdf_normalize(rel, rel_reference)
    lam = float(np.clip(lam, 0.0, 1.0))
    return lam * emb + (1.0 - lam) * rel


def recall_at_fpr(scores, labels, fpr_target: float = config.PA_FPR_TARGET) -> float:
    """Recall achieved when the threshold is set so the benign FPR equals ``fpr_target``.

    Higher scores are more anomalous.  If no threshold reaches the target exactly, the smallest
    threshold whose FPR is <= target is used (so the reported recall is achievable).
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    benign = scores[labels == 0]
    attack = scores[labels == 1]
    if benign.size == 0 or attack.size == 0:
        return float("nan")
    threshold = float(np.quantile(benign, 1.0 - fpr_target))
    recall = float(np.mean(attack >= threshold))
    # if the quantile threshold is degenerate, step up to the next distinct benign score
    if recall == 0.0:
        distinct = np.unique(benign)
        above = distinct[distinct >= threshold]
        if above.size:
            threshold = float(above[0])
            recall = float(np.mean(attack >= threshold))
    return recall


def select_fusion_weight(emb_score, rel_score, labels, lambdas=config.PA_FUSION_LAMBDAS,
                         fpr_target: float = config.PA_FPR_TARGET,
                         fallback: float = config.PA_FUSION_LAMBDA_DEFAULT,
                         emb_reference=None, rel_reference=None) -> dict:
    """Sweep ``lambda`` on a labelled validation cohort and pick the best recall @ FPR target.

    Returns a dict with the chosen ``lambda``, the full sweep table, and a flag indicating whether
    the choice came from validation or the predefined fallback.  If ``labels`` is empty/all-benign
    (no labelled validation available) the predefined fallback is used and the sweep reports the
    fallback row only - the weight is never tuned on the final test attacks.
    """
    labels = np.asarray(labels).astype(int) if labels is not None else np.array([])
    has_labels = bool(labels.size > 0 and labels.min() == 0 and labels.max() == 1)

    rows = []
    best_lam = float(fallback)
    best_recall = -1.0
    for lam in lambdas:
        combined = fuse_scores(emb_score, rel_score, lam, emb_reference, rel_reference)
        if has_labels:
            rec = recall_at_fpr(combined, labels, fpr_target)
        else:
            rec = float("nan")
        rows.append({"lambda": float(lam), "recall_at_fpr": rec})
        if has_labels and np.isfinite(rec) and rec > best_recall:
            best_recall = rec
            best_lam = float(lam)

    if not has_labels:
        # no labelled validation: use the predefined weight, never tune on the test set
        best_lam = float(fallback)
        for row in rows:
            if abs(row["lambda"] - fallback) < 1e-9:
                row["recall_at_fpr"] = float("nan")

    return {
        "lambda": best_lam,
        "recall_at_fpr": best_recall if has_labels else float("nan"),
        "selected_from_validation": has_labels,
        "sweep": pd.DataFrame(rows),
    }

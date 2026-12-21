"""Stage 5: fuse the GNN embedding score and the relation score (Project A).

Both scores must be on a comparable anomaly scale before they can be combined.  We transform each
to an empirical-CDF percentile using **benign calibration reference scores** (``F_ref,benign(S)``),
so a higher value always means more anomalous and both live in ``[0, 1]``.  The fused score is the
weighted combination ``lambda * S_emb + (1 - lambda) * S_rel``.

**Phase 4 fixes applied:**

* **Data leakage fix.**  ``select_fusion_weight()`` no longer accepts labels from the full
  observations table.  It accepts only a **separate labelled validation cohort** (or ``None``).
  When no labelled validation is available, the predeclared :data:`config.PA_FUSION_LAMBDA_DEFAULT`
  (0.5) is used and the weight is never tuned on the final test attacks.
* **Separation of normalisation and calibration.**  ECDF reference arrays are saved explicitly so
  inference loads and uses the same frozen references.  Normalisation references (early benign
  calibration portion) and conformal calibration references (separate later benign portion) are
  disjoint.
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


def detect_direction(scores, labels) -> int:
    """Determine whether higher ``scores`` correlate with positive ``labels``.

    Returns +1 if the score is positively correlated with attacks (higher = more anomalous),
    or -1 if it is negatively correlated (inverted — higher = more benign).  Uses a simple
    point-biserial correlation so a mis-scaled component can be flipped before fusion.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    if scores.size == 0 or labels.size == 0:
        return 1
    if np.unique(labels).size < 2:
        return 1
    # Point-biserial correlation (equivalent to Pearson with binary labels).
    s_centred = scores - scores.mean()
    l_centred = labels.astype(np.float64) - labels.mean()
    denom = np.sqrt((s_centred ** 2).sum() * (l_centred ** 2).sum())
    if denom == 0:
        return 1
    corr = float((s_centred * l_centred).sum() / denom)
    return 1 if corr >= 0 else -1


def fuse_scores(emb_score, rel_score, lam: float, emb_reference=None,
                rel_reference=None, rel_direction: int = 1) -> np.ndarray:
    """``lambda * norm(emb) + (1 - lambda) * norm(rel)``.

    If ``*_reference`` is provided the corresponding score is ECDF-normalised against it first;
    otherwise the raw score is used.  ``lam`` is the embedding share; ``1 - lam`` the relation
    share.  ``rel_direction`` = +1 keeps the relation score as-is; -1 inverts it (1 - norm) when
    the score is anti-correlated with attacks.
    """
    emb = np.asarray(emb_score, dtype=np.float64)
    rel = np.asarray(rel_score, dtype=np.float64)
    if emb_reference is not None:
        emb = ecdf_normalize(emb, emb_reference)
    if rel_reference is not None:
        rel = ecdf_normalize(rel, rel_reference)
    if rel_direction == -1:
        rel = 1.0 - rel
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


def select_fusion_weight(emb_score, rel_score, labels=None,
                         lambdas=config.PA_FUSION_LAMBDAS,
                         fpr_target: float = config.PA_FPR_TARGET,
                         fallback: float = config.PA_FUSION_LAMBDA_DEFAULT,
                         emb_reference=None, rel_reference=None) -> dict:
    """Select the fusion weight ``lambda`` and detect the relation-score direction.

    **Phase 4 fix:** ``labels`` must come from a **separate labelled validation cohort**, never
    from the full observations table (which would leak test-attack labels into weight selection).
    If ``labels`` is ``None`` or empty, the predeclared :data:`config.PA_FUSION_LAMBDA_DEFAULT`
    (0.5) is used and ``selected_from_validation`` is ``False`` — the weight is never tuned on
    the final test attacks.

    **Phase 6 (direction fix):** when labels are available, the relation score's direction is
    detected via point-biserial correlation.  If it is anti-correlated with attacks
    (``rel_direction = -1``), it is inverted before weight selection and fusion so that higher
    always means more anomalous for both components.

    Returns a dict with the chosen ``lambda``, the detected ``rel_direction``, the full sweep
    table, and a flag indicating whether the choice came from validation or the predefined
    fallback.
    """
    if labels is not None:
        labels = np.asarray(labels).astype(int)
    else:
        labels = np.array([], dtype=int)

    has_labels = bool(labels.size > 0 and labels.min() == 0 and labels.max() == 1)

    # Detect the relation-score direction from validation labels.
    rel_direction = 1
    if has_labels:
        rel_direction = detect_direction(rel_score, labels)

    rows = []
    best_lam = float(fallback)
    best_recall = -1.0
    for lam in lambdas:
        combined = fuse_scores(emb_score, rel_score, lam, emb_reference, rel_reference,
                               rel_direction=rel_direction)
        if has_labels:
            rec = recall_at_fpr(combined, labels, fpr_target)
        else:
            rec = float("nan")
        rows.append({"lambda": float(lam), "recall_at_fpr": rec})
        if has_labels and np.isfinite(rec) and rec > best_recall:
            best_recall = rec
            best_lam = float(lam)

    if not has_labels:
        # No labelled validation: use the predeclared weight, never tune on the test set.
        best_lam = float(fallback)
        for row in rows:
            if abs(row["lambda"] - fallback) < 1e-9:
                row["recall_at_fpr"] = float("nan")

    return {
        "lambda": best_lam,
        "rel_direction": rel_direction,
        "recall_at_fpr": best_recall if has_labels else float("nan"),
        "selected_from_validation": has_labels,
        "sweep": pd.DataFrame(rows),
    }


def save_ecdf_references(emb_reference: np.ndarray, rel_reference: np.ndarray) -> dict:
    """Serialise ECDF reference arrays for frozen reuse at inference time.

    Returns a dict with the sorted reference arrays so they can be saved to disk and loaded
    back, guaranteeing the same normalisation transform is applied at calibration and detection.
    """
    emb_ref = np.asarray(emb_reference, dtype=np.float64)
    rel_ref = np.asarray(rel_reference, dtype=np.float64)
    emb_ref = emb_ref[np.isfinite(emb_ref)]
    rel_ref = rel_ref[np.isfinite(rel_ref)]
    return {
        "emb_reference": np.sort(emb_ref).tolist(),
        "rel_reference": np.sort(rel_ref).tolist(),
        "n_emb": int(emb_ref.size),
        "n_rel": int(rel_ref.size),
    }


def load_ecdf_references(ref_dict: dict) -> tuple[np.ndarray, np.ndarray]:
    """Load ECDF reference arrays saved by :func:`save_ecdf_references`."""
    emb_ref = np.asarray(ref_dict["emb_reference"], dtype=np.float64)
    rel_ref = np.asarray(ref_dict["rel_reference"], dtype=np.float64)
    return np.sort(emb_ref), np.sort(rel_ref)

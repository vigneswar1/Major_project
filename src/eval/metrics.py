"""Detection metrics.  Deterministic, numpy-only, no sklearn required.

Every function takes ``(scores, labels)`` where a higher score means "more likely attack", and
``labels`` is 1 for ground-truth attack nodes and 0 for the benign test cohort.  Keeping the
orientation fixed here is what GATE 1 depends on.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


def _as_arrays(scores, labels) -> tuple[np.ndarray, np.ndarray]:
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels).ravel().astype(np.int8)
    if scores.shape != labels.shape:
        raise ValueError(f"scores {scores.shape} and labels {labels.shape} differ in length")
    if labels.size == 0:
        raise ValueError("empty input")
    return scores, labels


def _check_both_classes(labels: np.ndarray) -> bool:
    return labels.min() == 0 and labels.max() == 1


def average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based ranks with ties receiving their average rank (the Mann-Whitney convention)."""
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    i = 0
    n = len(values)
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def roc_auc(scores, labels) -> float:
    """ROC-AUC = P(score_positive > score_negative) with ties counted as half.

    Equivalent to sklearn's ``roc_auc_score`` to numerical precision, but dependency-free so the
    test suite runs with numpy alone.
    """
    scores, labels = _as_arrays(scores, labels)
    if not _check_both_classes(labels):
        return float("nan")
    ranks = average_ranks(scores)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc(scores, labels) -> float:
    """Average precision (step-wise PR-AUC), as used by ``average_precision_score``."""
    scores, labels = _as_arrays(scores, labels)
    if not _check_both_classes(labels):
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    n_pos = int(y.sum())
    return float(np.sum(precision * y) / n_pos)


def confusion(scores, labels, threshold: float) -> dict:
    """Confusion counts at a fixed threshold: predicted positive when ``score >= threshold``."""
    scores, labels = _as_arrays(scores, labels)
    pred = scores >= threshold
    pos = labels == 1
    tp = int(np.sum(pred & pos))
    fp = int(np.sum(pred & ~pos))
    fn = int(np.sum(~pred & pos))
    tn = int(np.sum(~pred & ~pos))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def fpr_recall_at(scores, labels, threshold: float) -> dict:
    """Precision / recall / F1 / FPR / TPR at a fixed threshold."""
    cells = confusion(scores, labels, threshold)
    tp, fp, fn, tn = cells["tp"], cells["fp"], cells["fn"], cells["tn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "fpr": fpr, "tpr": recall, **cells}


def precision_coverage_at_b(scores, labels, b: int, tie_break=None) -> dict:
    """Top-B alert precision and campaign coverage (STRICT item 2).

    Alerts are ranked by descending score.  Ties are broken by ``tie_break`` ascending (normally a
    node id) so the ranking is label-free and deterministic - never by the label.

    ``coverage`` is the fraction of distinct attack *campaigns* that have at least one alerted
    node; pass ``tie_break`` as ids and ``campaigns`` to enable it.
    """
    scores, labels = _as_arrays(scores, labels)
    b = int(min(b, len(scores)))
    if b <= 0:
        return {"b": b, "precision": 0.0, "alerts": 0, "true_positives": 0, "coverage": 0.0}
    keys = [np.arange(len(scores))] if tie_break is None else [
        np.asarray(tie_break), np.arange(len(scores))
    ]
    order = np.lexsort(keys[::-1] + [-scores]) if tie_break is not None else np.lexsort(
        (np.arange(len(scores)), -scores)
    )
    top = order[:b]
    tp = int(labels[top].sum())
    return {"b": b, "alerts": b, "true_positives": tp, "precision": tp / b}


def precision_coverage_at_b_campaigns(scores, labels, campaigns, b: int, tie_break=None) -> dict:
    """Top-B precision plus campaign coverage.

    An attack *campaign* is a distinct ground-truth ``attack_chain``.  Coverage is the fraction of
    campaigns with at least one node inside the top-B alerts.  This is reported separately from
    per-node precision and never substituted for it (STRICT item 1).
    """
    result = precision_coverage_at_b(scores, labels, b, tie_break)
    scores, _ = _as_arrays(scores, labels)
    b = int(min(b, len(scores)))
    campaigns = np.asarray(campaigns)
    order = np.lexsort((np.arange(len(scores)), -scores)) if tie_break is None else np.lexsort(
        (np.asarray(tie_break), np.arange(len(scores)), -scores)
    )
    all_campaigns = {c for c in campaigns if c not in ("", None) and str(c) != "nan"}
    covered = {campaigns[i] for i in order[:b] if campaigns[i] in all_campaigns}
    result["coverage"] = (len(covered) / len(all_campaigns)) if all_campaigns else 0.0
    result["campaigns_total"] = len(all_campaigns)
    result["campaigns_covered"] = len(covered)
    return result


@dataclass
class DetectionReport:
    """Everything one detector produces on one test cohort."""

    roc_auc: float
    pr_auc: float
    threshold: float
    precision: float
    recall: float
    f1: float
    fpr: float
    tp: int
    fp: int
    fn: int
    tn: int
    n_pos: int
    n_neg: int

    def to_dict(self) -> dict:
        return asdict(self)


def detection_report(scores, labels, threshold: float) -> DetectionReport:
    scores, labels = _as_arrays(scores, labels)
    cells = fpr_recall_at(scores, labels, threshold)
    return DetectionReport(
        roc_auc=roc_auc(scores, labels),
        pr_auc=pr_auc(scores, labels),
        threshold=float(threshold),
        n_pos=int(labels.sum()),
        n_neg=int(len(labels) - labels.sum()),
        **{k: cells[k] for k in ("precision", "recall", "f1", "fpr", "tp", "fp", "fn", "tn")},
    )


def realised_fpr(scores, is_benign, threshold: float) -> float:
    """Fraction of benign rows whose score reaches the threshold."""
    scores = np.asarray(scores, dtype=np.float64)
    is_benign = np.asarray(is_benign).astype(bool)
    if not is_benign.any():
        return float("nan")
    return float(np.mean(scores[is_benign] >= threshold))


def per_identity_fpr(scores, is_benign, identities, threshold, min_obs: int = 1) -> dict[str, dict]:
    """Realised FPR split by claimed identity, for the GATE 2 diagnosis."""
    scores = np.asarray(scores, dtype=np.float64)
    is_benign = np.asarray(is_benign).astype(bool)
    identities = np.asarray(identities, dtype=object)
    out: dict[str, dict] = {}
    for identity in np.unique(identities[is_benign]):
        mask = is_benign & (identities == identity)
        n = int(mask.sum())
        if n < min_obs:
            continue
        out[str(identity)] = {"n": n, "fpr": float(np.mean(scores[mask] >= threshold))}
    return out


def mean_std(values) -> dict:
    """mean / std / min / max / n, tolerant of NaN and of a single value."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"),
                "max": float("nan"), "n": 0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": int(arr.size),
    }

"""Stage 9: evaluate whether Project A actually improved the results (Project A).

Runs the E0-E6 experiment matrix, each over the same test cohort, and reports the metrics that
matter: ROC-AUC, PR-AUC, recall, precision, F1, FPR, **recall at a fixed FPR** (the primary
success measure), and per-identity FPR.  The primary objective is to increase attack recall at a
fixed false-positive rate - we compare recall at the same FPR, not arbitrary thresholds.

E0  radius lookup        - how strong is the identity-only shortcut?
E1  original sphere      - the HIWS ball detector.
E2  original ellipsoid   - the HIWS calibrated defence.
E3  relation only        - does the relation branch carry useful evidence on its own?
E4  embedding + relation - does fusion improve detection?
E5  combined + calibration - does the complete Project A work better?
E6  E5 + soft mismatch   - does the old identity-mismatch check add anything further?
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..eval import metrics

EXPERIMENTS = ("E0_radius_lookup", "E1_sphere", "E2_ellipsoid", "E3_relation_only",
               "E4_embedding_relation", "E5_combined_calibrated", "E6_combined_soft_mismatch")


def _metrics_row(name: str, scores, labels, identities, threshold=None) -> dict:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    identities = np.asarray(identities, dtype=object)
    if threshold is None:
        # default threshold: the FPR-target quantile of the benign scores (recall @ target FPR)
        benign = scores[labels == 0]
        threshold = float(np.quantile(benign, 1.0 - config.PA_FPR_TARGET)) if benign.size else 0.0
    report = metrics.detection_report(scores, labels, threshold)
    fpr = metrics.realised_fpr(scores, labels == 0, threshold)
    # recall at the FPR target (achievable threshold)
    recall_at_target = _recall_at_fpr(scores, labels, config.PA_FPR_TARGET)
    per_id = metrics.per_identity_fpr(scores, labels == 0, identities, threshold)
    if per_id:
        worst_identity = max(per_id, key=lambda k: per_id[k]["fpr"])
        worst_fpr = per_id[worst_identity]["fpr"]
    else:
        worst_identity, worst_fpr = "", float("nan")
    return {
        "experiment": name,
        "roc_auc": report.roc_auc,
        "pr_auc": report.pr_auc,
        "recall": report.recall,
        "precision": report.precision,
        "f1": report.f1,
        "fpr": fpr,
        "recall_at_fpr": recall_at_target,
        "fpr_target": config.PA_FPR_TARGET,
        "threshold": float(threshold),
        "worst_identity": worst_identity,
        "worst_identity_fpr": worst_fpr,
    }


def _recall_at_fpr(scores, labels, fpr_target: float) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    benign = scores[labels == 0]
    attack = scores[labels == 1]
    if benign.size == 0 or attack.size == 0:
        return float("nan")
    threshold = float(np.quantile(benign, 1.0 - fpr_target))
    recall = float(np.mean(attack >= threshold))
    if recall == 0.0:
        distinct = np.unique(benign)
        above = distinct[distinct >= threshold]
        if above.size:
            threshold = float(above[0])
            recall = float(np.mean(attack >= threshold))
    return recall


def evaluate_experiments(score_map: dict, labels, identities,
                         fpr_target: float = config.PA_FPR_TARGET) -> pd.DataFrame:
    """Run E0-E6 over a ``{experiment_name: scores}`` mapping.

    ``score_map`` keys should match :data:`EXPERIMENTS`.  Missing experiments are reported as
    ``nan`` rows so the table is never silently truncated.  ``labels`` is 1 for attack, 0 for
    benign; ``identities`` is the per-row identity for the per-identity FPR.
    """
    labels = np.asarray(labels).astype(int)
    identities = np.asarray(identities, dtype=object)
    rows = []
    for name in EXPERIMENTS:
        if name in score_map and score_map[name] is not None and len(score_map[name]):
            rows.append(_metrics_row(name, score_map[name], labels, identities))
        else:
            rows.append({"experiment": name, "roc_auc": float("nan"), "pr_auc": float("nan"),
                         "recall": float("nan"), "precision": float("nan"), "f1": float("nan"),
                         "fpr": float("nan"), "recall_at_fpr": float("nan"),
                         "fpr_target": fpr_target, "threshold": float("nan"),
                         "worst_identity": "", "worst_identity_fpr": float("nan")})
    return pd.DataFrame(rows)


def per_identity_metrics(scores, labels, identities, threshold=None,
                         fpr_target: float = config.PA_FPR_TARGET) -> pd.DataFrame:
    """Per-identity ROC-AUC + FPR table (the forensic per-identity audit for Project A)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    identities = np.asarray(identities, dtype=object)
    if threshold is None:
        benign = scores[labels == 0]
        threshold = float(np.quantile(benign, 1.0 - fpr_target)) if benign.size else 0.0
    rows = []
    for identity in np.unique(identities):
        mask = identities == identity
        n_benign = int((labels[mask] == 0).sum())
        n_attack = int((labels[mask] == 1).sum())
        rows.append({
            "identity": str(identity),
            "n_benign": n_benign,
            "n_attack": n_attack,
            "roc_auc": metrics.roc_auc(scores[mask], labels[mask]),
            "fpr": metrics.realised_fpr(scores[mask], labels[mask] == 0, threshold),
        })
    return pd.DataFrame(rows)

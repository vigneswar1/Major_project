"""Stage 7: the final Project A detector (Project A).

Connects the frozen components into one end-to-end scorer.  For an incoming process observation it
produces the embedding score (from the unchanged HIWS ball model), the new relation score, the
fused combined score, the calibrated p-value and a final normal/suspicious decision, plus a
human-readable ``reason`` naming which relation or destination context contributed to the alert.

The original HIWS detector is not modified; Project A is a parallel branch that consumes the same
process-observation IDs and is compared against it in :mod:`.evaluation`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config
from .fusion import fuse_scores
from .scoring import score_relation


@dataclass
class ProjectADetector:
    """A frozen Project A detector: relation profile + fusion config + calibration.

    ``embedding_scorer`` is a callable ``(embeddings, identities) -> (n,)`` returning the HIWS
    embedding score (e.g. the ball ``s_norm``).  All other components are the frozen Project A
    artefacts produced by the earlier stages.
    """

    embedding_scorer: object
    relation_profile: object
    fusion_lambda: float = config.PA_FUSION_LAMBDA_DEFAULT
    emb_reference: np.ndarray | None = None
    rel_reference: np.ndarray | None = None
    calibration: dict | None = None
    aggregation: str = "top_k"

    def combined_scores(self, embeddings, identities, relation_score) -> np.ndarray:
        emb_score = np.asarray(self.embedding_scorer(embeddings, identities), dtype=np.float64)
        return fuse_scores(emb_score, relation_score, self.fusion_lambda,
                           self.emb_reference, self.rel_reference)

    def score(self, embeddings, identities, features, relation_type_counts,
              dest_category_counts, relation_score=None) -> pd.DataFrame:
        """Score a cohort end to end and return the explainable prediction frame."""
        ids = np.asarray(identities, dtype=object)
        n = len(ids)
        if relation_score is None:
            rel = score_relation(features, relation_type_counts, dest_category_counts,
                                 self.relation_profile, ids, aggregation=self.aggregation)
            relation_score = rel["relation_score"]
        else:
            relation_score = np.asarray(relation_score, dtype=np.float64)

        emb_score = np.asarray(self.embedding_scorer(embeddings, identities), dtype=np.float64)
        combined = fuse_scores(emb_score, relation_score, self.fusion_lambda,
                               self.emb_reference, self.rel_reference)

        if self.calibration is None:
            p_value = np.ones(n, dtype=np.float64)
            flagged = np.zeros(n, dtype=bool)
        else:
            cal = self.calibration
            per_identity = cal.get("per_identity_scores", {})
            global_scores = cal.get("calibration_scores", np.array([]))
            p_value = np.ones(n, dtype=np.float64)
            for row in range(n):
                identity = str(ids[row])
                scores_i = per_identity.get(identity, global_scores)
                if scores_i.size:
                    p_value[row] = (1 + int(np.sum(scores_i >= combined[row]))) / (scores_i.size + 1)
            flagged = p_value <= config.PA_CALIB_ALPHA

        reasons = []
        for i in range(n):
            parts = []
            if flagged[i]:
                rel_reason = _reason_from_rel(rel, i)
                if rel_reason:
                    parts.append(rel_reason)
                if emb_score[i] > 1.0:
                    parts.append("embedding_distance")
            reasons.append("; ".join(parts) if parts else "normal")

        return pd.DataFrame({
            "observation_id": np.arange(n),
            "identity": ids,
            "embedding_score": emb_score,
            "relation_score": relation_score,
            "combined_score": combined,
            "calibration_p_value": p_value,
            "final_prediction": np.where(flagged, "suspicious", "normal"),
            "reason": reasons,
        })


def _group_calibration(calibration: dict, ids, i):
    """Yield ``(calibration_scores_for_identity, n)`` for row ``i`` from the stored calibration.

    The calibration dict carries the per-identity calibration score arrays under
    ``calibration["per_identity_scores"]`` (set by the calibration stage).  If absent, the global
    calibration scores are used for every row.
    """
    per_identity = calibration.get("per_identity_scores", {})
    identity = str(ids[i])
    scores = per_identity.get(identity, calibration.get("calibration_scores", np.array([])))
    return scores, len(scores)


def _reason_from_rel(rel: dict, i: int) -> str:
    rel_type = rel.get("unusual_relation_type", np.array([""]))[i]
    cat = rel.get("unusual_destination_category", np.array([""]))[i]
    if rel_type and cat:
        return f"unusual {rel_type}->{cat} relation"
    if rel_type:
        return f"unusual {rel_type} relation"
    return ""

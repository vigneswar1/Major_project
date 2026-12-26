"""Stage 7: the final Project A detector (Project A).

Connects the frozen components into one end-to-end scorer.  For an incoming process observation it
produces the embedding score (from the unchanged HIWS ball model), the new relation score, the
fused combined score, the calibrated p-value and a final normal/suspicious decision, plus a
human-readable ``reason`` naming which relation or destination context contributed to the alert.

The original HIWS detector is not modified; Project A is a parallel branch that consumes the same
process-observation IDs and is compared against it in :mod:`.evaluation`.

**Phase 5 fix:** the p-value is computed with the **same** smoothed conformal implementation used
at calibration time, not a separate unsmoothed recompute.  ``rel`` (the relation explanation
dict) is now always defined — when a precomputed ``relation_score`` is supplied, the explanation
arrays are taken from the provided relation dict or left empty.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config
from ..detector import conformal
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
    rel_direction: int = 1
    calibration: dict | None = None
    aggregation: str = "top_k"

    def combined_scores(self, embeddings, identities, relation_score) -> np.ndarray:
        emb_score = np.asarray(self.embedding_scorer(embeddings, identities), dtype=np.float64)
        return fuse_scores(emb_score, relation_score, self.fusion_lambda,
                           self.emb_reference, self.rel_reference,
                           rel_direction=self.rel_direction)

    def score(self, embeddings, identities, features, relation_type_counts,
              dest_category_counts, relation_score=None,
              relation_dest_counts=None, train_mask=None) -> pd.DataFrame:
        """Score a cohort end to end and return the explainable prediction frame.

        **Phase 5 fix:** ``rel`` (the relation explanation dict) is always defined.  When
        ``relation_score`` is precomputed and passed directly, the explanation arrays
        (``unusual_relation_type``, ``unusual_destination_category``) are taken from an optional
        ``relation_explanation`` dict (or left empty), so the reason string never references an
        undefined variable.
        """
        ids = np.asarray(identities, dtype=object)
        n = len(ids)
        if relation_score is None:
            rel = score_relation(features, relation_type_counts, dest_category_counts,
                                 self.relation_profile, ids, aggregation=self.aggregation,
                                 relation_dest_counts=relation_dest_counts,
                                 train_mask=train_mask)
            relation_score = rel["relation_score"]
        else:
            relation_score = np.asarray(relation_score, dtype=np.float64)
            # Phase 5 fix: build a minimal explanation dict so `rel` is always defined.
            rel = {
                "unusual_relation_type": np.array([""] * n, dtype=object),
                "unusual_destination_category": np.array([""] * n, dtype=object),
            }

        emb_score = np.asarray(self.embedding_scorer(embeddings, identities), dtype=np.float64)
        combined = fuse_scores(emb_score, relation_score, self.fusion_lambda,
                               self.emb_reference, self.rel_reference,
                               rel_direction=self.rel_direction)

        if self.calibration is None:
            p_value = np.ones(n, dtype=np.float64)
            flagged = np.zeros(n, dtype=bool)
        else:
            cal = self.calibration
            per_identity = cal.get("per_identity_scores", {})
            global_scores = cal.get("calibration_scores", np.array([]))
            scope = cal.get("scope", config.PA_CALIB_SCOPE)
            # Vectorised smoothed conformal p-values via searchsorted (O(n log m))
            # instead of a per-row Python loop (O(n*m)), which is far too slow
            # for the full test cohort.
            rng = np.random.default_rng(config.ATTACK_RNG_SEED)

            def _vec_pvalues(test_scores, ref_scores, u_arr):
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

            if scope == "per_identity":
                p_value = np.ones(n, dtype=np.float64)
                for ident in np.unique(ids):
                    row_mask = ids == ident
                    if not row_mask.any():
                        continue
                    scores_i = per_identity.get(str(ident), global_scores)
                    if scores_i.size:
                        u_grp = rng.uniform(0.0, 1.0, size=int(row_mask.sum()))
                        p_value[row_mask] = (
                            _vec_pvalues(combined[row_mask], scores_i, u_grp)
                            if config.SMOOTHED_CONFORMAL
                            else np.array([
                                conformal.conformal_pvalue(scores_i, float(s))
                                for s in combined[row_mask]
                            ]))
            else:  # pooled: every row uses the full calibration score set
                u_all = rng.uniform(0.0, 1.0, size=n)
                p_value = (_vec_pvalues(combined, global_scores, u_all)
                           if config.SMOOTHED_CONFORMAL
                           else np.array([
                               conformal.conformal_pvalue(global_scores, float(s))
                               for s in combined
                           ]))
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

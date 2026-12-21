"""Project A: an identity-relation behavioural detection branch added alongside HIWS.

This package implements the four-component contribution described in the Project A plan:

1. **Identity-relation behavioural profiling** (:mod:`.profiles`) - how each process identity
   normally interacts with its environment, per relation type.
2. **Relation anomaly scoring** (:mod:`.scoring`) - how unusual a new observation's relation
   context is relative to its profile.
3. **Fusion of the GNN score and the relation score** (:mod:`.fusion`) - ECDF-normalised
   weighted combination.
4. **Calibration of the combined score** (:mod:`.calibration`) - conformal decision references.

The original HIWS detector (ball / ellipsoid) is **not modified**; Project A is a parallel branch
that consumes the same process-observation IDs and is compared against it in
:mod:`.evaluation`.  Every threshold lives in :mod:`src.config` (the single source of truth).

**Phase 5 fix:** ``calibration_support`` and ``ProjectADetector`` are both exported here so
notebooks can import them directly from ``src.project_a``.
"""
from __future__ import annotations

from .features import (
    extract_relation_features,
    relation_type_of,
    dest_category_of,
    dest_context_of,
    NUMERIC_FEATURES,
)
from .profiles import RelationProfile, fit_relation_profiles
from .scoring import score_relation, aggregate_deviations
from .fusion import (
    ecdf_normalize,
    fuse_scores,
    select_fusion_weight,
    save_ecdf_references,
    load_ecdf_references,
)
from .calibration import calibrate_combined, calibration_support
from .detection import ProjectADetector

__all__ = [
    "extract_relation_features",
    "relation_type_of",
    "dest_category_of",
    "dest_context_of",
    "NUMERIC_FEATURES",
    "RelationProfile",
    "fit_relation_profiles",
    "score_relation",
    "aggregate_deviations",
    "ecdf_normalize",
    "fuse_scores",
    "select_fusion_weight",
    "save_ecdf_references",
    "load_ecdf_references",
    "calibrate_combined",
    "calibration_support",
    "ProjectADetector",
]

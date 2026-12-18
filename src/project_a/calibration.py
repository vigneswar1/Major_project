"""Stage 6: conformal calibration of the frozen combined score (Project A).

The complete scoring mechanism (relation features, profiles, relation score, fusion weight) is
frozen first; only then do we build decision references from the **separate benign calibration**
observations.  For identity ``c`` the conformal p-value is

    p_c(s) = (1 + #{s_i^c >= s}) / (n_c + 1)

and an observation is flagged when ``p_c(s) <= alpha``.  Calibration is applied to the *combined*
score, not to the two component scores separately - combining two uncalibrated scores without a
defined decision rule is exactly the mistake this stage avoids.

**Phase 5 fixes applied:**

* ``calibration_support`` is exported from the package (:mod:`src.project_a`) so notebooks can
  import it directly.
* The calibration dict now stores ``per_identity_scores`` and ``calibration_scores`` so the
  detector (:mod:`.detection`) can reuse the **same** calibration score arrays and the **same**
  smoothed p-value implementation, rather than recomputing an unsmoothed p-value.
* Calibration observations must be benign; low-support identities fall back to the pooled threshold.
  The soft identity-mismatch check from the HIWS defence is an optional ablation, not a compulsory
  gate here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..detector import conformal


def calibrate_combined(combined_scores, identities,
                       alpha: float = config.PA_CALIB_ALPHA,
                       min_samples: int = config.PA_MIN_CAL_SAMPLES,
                       rng: np.random.Generator | None = None) -> dict:
    """Fit per-identity conformal thresholds + smoothed p-values on the combined score.

    Returns ``threshold`` (per-row limit), ``p_value``, ``flagged`` (``p_value <= alpha``), the
    :class:`~src.detector.conformal.ThresholdModel`, and the calibration score arrays
    (``per_identity_scores``, ``calibration_scores``) so the detector can reuse them.

    The p-value uses the smoothed Vovk form when :data:`config.SMOOTHED_CONFORMAL` is on, so tied
    combined scores do not collapse the ranking.  The **same** smoothed p-value is used at
    inference time by :meth:`ProjectADetector.score`.
    """
    scores = np.asarray(combined_scores, dtype=np.float64)
    ids = np.asarray(identities, dtype=object)
    if len(scores) != len(ids):
        raise ValueError("combined_scores and identities differ in length")

    thresholds = conformal.fit_thresholds(scores, ids, alpha=alpha, min_samples=min_samples)
    limits = thresholds.array_for(ids)

    rng = rng or np.random.default_rng(config.ATTACK_RNG_SEED)
    pvalues = np.ones(len(scores), dtype=np.float64)
    per_identity_scores: dict[str, np.ndarray] = {}
    for identity in np.unique(ids):
        mask = ids == identity
        group = scores[mask]
        if group.size < min_samples:
            group = scores  # pooled calibration scores
        per_identity_scores[str(identity)] = group
        for row_idx in np.flatnonzero(mask):
            s = float(scores[row_idx])
            if config.SMOOTHED_CONFORMAL:
                pvalues[row_idx] = conformal.smoothed_pvalue(group, s, float(rng.uniform(0.0, 1.0)))
            else:
                pvalues[row_idx] = conformal.conformal_pvalue(group, s)

    return {
        "threshold": limits,
        "p_value": pvalues,
        "flagged": pvalues <= alpha,
        "score": 1.0 - pvalues,
        "thresholds": thresholds,
        "per_identity_scores": per_identity_scores,
        "calibration_scores": scores,
    }


def calibration_support(identities, min_samples: int = config.PA_MIN_CAL_SAMPLES) -> pd.DataFrame:
    """Per-identity calibration support table (identity, n, uses_pooled)."""
    ids = np.asarray(identities, dtype=object)
    rows = []
    for identity in np.unique(ids):
        n = int((ids == identity).sum())
        rows.append({"identity": str(identity), "n": n,
                     "uses_pooled": n < min_samples})
    return pd.DataFrame(rows)

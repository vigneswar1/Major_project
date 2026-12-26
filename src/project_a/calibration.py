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
                       scope: str | None = None,
                       rng: np.random.Generator | None = None) -> dict:
    """Fit conformal thresholds + smoothed p-values on the combined score.

    Returns ``threshold`` (per-row limit), ``p_value``, ``flagged`` (``p_value <= alpha``), the
    :class:`~src.detector.conformal.ThresholdModel`, and the calibration score arrays
    (``per_identity_scores``, ``calibration_scores``) so the detector can reuse them.

    The p-value uses the smoothed Vovk form when :data:`config.SMOOTHED_CONFORMAL` is on, so tied
    combined scores do not collapse the ranking.  The **same** smoothed p-value is used at
    inference time by :meth:`ProjectADetector.score`.

    **Calibration scope.** ``scope`` selects the conformal reference:

    * ``"pooled"`` (default, :data:`config.PA_CALIB_SCOPE`) — every observation is compared
      against the **full** set of benign calibration scores.  The combined score's discrimination
      is driven by cross-identity differences, so pooling preserves that signal.
    * ``"per_identity"`` — each observation is compared only against its own identity's
      calibration scores.  This normalizes within identity and destroys the cross-identity
      ranking, so it is kept only for the ablation comparison.

    ``scope`` defaults to :data:`config.PA_CALIB_SCOPE` when not given.
    """
    scores = np.asarray(combined_scores, dtype=np.float64)
    ids = np.asarray(identities, dtype=object)
    if len(scores) != len(ids):
        raise ValueError("combined_scores and identities differ in length")
    if scope is None:
        scope = config.PA_CALIB_SCOPE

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

    # Vectorised smoothed conformal p-values via searchsorted (O(n log m))
    # instead of a per-row Python loop (O(n*m)).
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
        for identity in np.unique(ids):
            mask = ids == identity
            group = per_identity_scores[str(identity)]
            row_idxs = np.flatnonzero(mask)
            if group.size:
                u_grp = rng.uniform(0.0, 1.0, size=len(row_idxs))
                if config.SMOOTHED_CONFORMAL:
                    pvalues[row_idxs] = _vec_pvalues(scores[row_idxs], group, u_grp)
                else:
                    pvalues[row_idxs] = np.array([
                        conformal.conformal_pvalue(group, float(s)) for s in scores[row_idxs]
                    ])
    else:  # pooled: every row uses the full calibration score set
        global_scores = scores
        u_all = rng.uniform(0.0, 1.0, size=len(scores))
        if config.SMOOTHED_CONFORMAL:
            pvalues = _vec_pvalues(scores, global_scores, u_all)
        else:
            pvalues = np.array([
                conformal.conformal_pvalue(global_scores, float(s)) for s in scores
            ])

    return {
        "threshold": limits,
        "p_value": pvalues,
        "flagged": pvalues <= alpha,
        "score": 1.0 - pvalues,
        "thresholds": thresholds,
        "per_identity_scores": per_identity_scores,
        "calibration_scores": scores,
        "scope": scope,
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

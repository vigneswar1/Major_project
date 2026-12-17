"""Calibrated thresholds: split-conformal / Mondrian conformal (AGENT_INSTRUCTIONS 6, GATE 2).

The first attempt's FPR of 0.28-0.60 (with ``sleep`` at 1.0) came from taking a per-identity
threshold that had been calibrated on a *different* score than the one it was applied to, and
from re-using the max validation score (whose FPR is fixed by sample size at 1/(n+1)).

This module implements the finite-sample split-conformal quantile properly:

    q_hat = the  ceil((n + 1) * (1 - alpha))-th smallest calibration score

so that, for exchangeable calibration and test points, the realised false-positive rate on fresh
benign data is ``<= alpha`` up to the ``1/(n+1)`` resolution of the calibration sample.

Because we now have a global score *and* per-identity scores, "Mondrian" here means: group the
calibration set by claimed identity and take the conformal quantile within each group, with a
pooled fallback when a group is too small (shrinkage is optional and off by default, because
shrinkage toward the global quantile silently reintroduces the miscalibration it was meant to fix).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import config

POOL_KEY = "__pool__"


def conformal_quantile(scores, alpha: float = config.ALPHA) -> float:
    """Finite-sample split-conformal threshold for a higher-is-more-anomalous score.

    Uses the rank ``ceil((n + 1) * (1 - alpha))`` (clipped to ``[1, n]``), which is the standard
    ``Quantile`` construction.  Never returns the maximum of the calibration set unless the rank
    genuinely lands there.
    """
    arr = np.asarray(scores, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        raise ValueError("cannot calibrate on an empty score set")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), n)
    return float(np.sort(arr)[rank - 1])


def conformal_pvalue(calibration_scores, score: float) -> float:
    """Conformal p-value ``(1 + #{cal >= score}) / (n + 1)``; small means "unusual"."""
    arr = np.asarray(calibration_scores, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 1.0
    return float((1 + int(np.sum(arr >= score))) / (arr.size + 1))


def smoothed_pvalue(calibration_scores, score: float, u: float) -> float:
    """Vovk smoothed conformal p-value with a randomised tie-break ``u`` in ``[0, 1)``.

    ``p = (gt + u * (eq + 1)) / (n + 1)`` where ``gt`` counts calibration scores strictly above
    ``score`` and ``eq`` counts exact ties.  The tie-break removes the degenerate pileup of many
    rows at the same score (which collapsed the v1 ellipsoid_mondrian AUC to 0.18); ``u`` should be
    drawn deterministically per node (e.g. seeded by ``(seed, node_id)``) for reproducibility.
    """
    arr = np.asarray(calibration_scores, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return 1.0
    u = float(np.clip(u, 0.0, 1.0 - 1e-12))
    gt = int(np.sum(arr > score))
    eq = int(np.sum(arr == score))
    return float((gt + u * (eq + 1)) / (n + 1))


@dataclass
class ThresholdModel:
    """A threshold per identity plus the pooled/global fallback."""

    thresholds: dict[str, float]
    pooled_threshold: float
    alpha: float
    min_samples: int
    counts: dict[str, int] = field(default_factory=dict)

    def for_identity(self, identity: str) -> float:
        return self.thresholds.get(str(identity), self.pooled_threshold)

    def array_for(self, identities) -> np.ndarray:
        return np.array([self.for_identity(i) for i in np.asarray(identities, dtype=object)],
                        dtype=np.float64)

    def summary(self) -> dict:
        return {
            "alpha": self.alpha,
            "pooled_threshold": self.pooled_threshold,
            "n_identity_thresholds": len(self.thresholds),
            "min_samples": self.min_samples,
        }


def fit_thresholds(scores, identities, alpha: float = config.ALPHA,
                   min_samples: int = config.MIN_IDENTITY_SAMPLES,
                   shrink_k: float = 0.0) -> ThresholdModel:
    """Mondrian conformal thresholds.

    ``scores`` must be the calibration scores of the SAME statistic that will be thresholded.
    This is the invariant the first attempt violated.

    ``shrink_k > 0`` blends each identity's quantile toward the pooled quantile with
    ``(n * q_identity + k * q_pooled) / (n + k)``; it is available for ablation but defaults to 0
    (pure Mondrian) because shrinkage trades group-conditional coverage for stability.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    ids = np.asarray(identities, dtype=object).ravel()
    if s.size != ids.size:
        raise ValueError("scores and identities differ in length")
    if s.size == 0:
        raise ValueError("cannot calibrate on an empty score set")

    pooled = conformal_quantile(s, alpha)
    thresholds: dict[str, float] = {}
    counts: dict[str, int] = {}
    for identity in np.unique(ids):
        mask = ids == identity
        n = int(mask.sum())
        counts[str(identity)] = n
        if n < min_samples:
            continue
        q = conformal_quantile(s[mask], alpha)
        if shrink_k > 0:
            q = (n * q + shrink_k * pooled) / (n + shrink_k)
        thresholds[str(identity)] = float(q)
    return ThresholdModel(thresholds=thresholds, pooled_threshold=pooled, alpha=alpha,
                          min_samples=min_samples, counts=counts)


def empirical_coverage(scores, threshold: float) -> float:
    """Fraction of rows whose score is strictly below the threshold (target ``1 - alpha``)."""
    arr = np.asarray(scores, dtype=np.float64).ravel()
    if arr.size == 0:
        return float("nan")
    return float(np.mean(arr < threshold))


def soft_identity_flag(claimed, inferred, pvalues, alpha: float = config.ALPHA) -> np.ndarray:
    """Flag "identity mismatch" only when the conformal p-value under the claimed identity is low.

    ``claimed`` and ``inferred`` are identity arrays; ``pvalues`` is the per-row conformal p-value
    of the observed score under the claimed identity's calibration distribution.  A mismatch alone
    is not evidence - many benign processes are legitimately nearest to a different centroid - so
    the p-value gates it.
    """
    claimed = np.asarray(claimed, dtype=object)
    inferred = np.asarray(inferred, dtype=object)
    pvalues = np.asarray(pvalues, dtype=np.float64)
    mismatch = claimed != inferred
    return mismatch & (pvalues < alpha)

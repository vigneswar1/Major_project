"""Per-identity Mahalanobis ellipsoid with Ledoit-Wolf shrinkage (AGENT_INSTRUCTIONS 6).

Same structure as :mod:`src.detector.ball`, but the covariance of each identity is modelled instead
of assuming isotropy.  The ellipsoid is the *defended* detector: it keeps the identity-conditioned
normalisation that makes the blind spots meaningful, while fixing the ball's tendency to admit wide
directions of natural variance.

Scoring stays identity-conditioned for the same reason as the ball: an attack node is measured
against the geometry of the identity it claims.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import config
from . import conformal

POOL_KEY = "__pool__"


def _ledoit_wolf(Z: np.ndarray):
    """(mean, covariance) with Ledoit-Wolf shrinkage; falls back to a diagonal model for tiny n.

    v2: an isotropic variance floor (``config.COVARIANCE_FLOOR * I``) is added to the shrunken
    covariance before it is used.  Near-zero-variance identities (lsof, sleep, vmstat) invert a
    cosingly ill-conditioned matrix and explode Mahalanobis distances on microscopic jitter; the
    floor bounds that and is fixed in config before the test set is inspected.
    """
    from sklearn.covariance import ledoit_wolf

    mu = Z.mean(axis=0)
    dim = Z.shape[1]
    if len(Z) < 2:
        return mu, np.eye(dim) * config.RADIUS_FLOOR
    cov, _ = ledoit_wolf(Z, assume_centered=False)
    cov = cov + config.COVARIANCE_FLOOR * np.eye(dim)
    return mu, cov


def _safe_precision(cov: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.pinv(cov)
    except np.linalg.LinAlgError:                       # pragma: no cover - defensive
        return np.eye(cov.shape[0]) * (1.0 / max(float(np.trace(cov)), config.RADIUS_FLOOR))


@dataclass(frozen=True)
class Ellipsoid:
    identity: str
    mu: np.ndarray
    prec: np.ndarray
    n: int
    pooled: bool = False

    def distance(self, Z: np.ndarray) -> np.ndarray:
        """Mahalanobis distance ``sqrt((z - mu)^T P (z - mu))``."""
        Z = np.asarray(Z, dtype=np.float64)
        d = Z - self.mu
        return np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", d, self.prec, d), 0.0))


@dataclass
class EllipsoidModel:
    ellipsoids: dict[str, Ellipsoid]
    pooled: Ellipsoid
    min_samples: int
    identities_below_min: dict[str, int] = field(default_factory=dict)

    def for_identity(self, identity: str) -> Ellipsoid:
        return self.ellipsoids.get(str(identity), self.pooled)

    def uses_pooled(self, identity: str) -> bool:
        return str(identity) not in self.ellipsoids

    def summary(self) -> dict:
        return {
            "n_identities": len(self.ellipsoids),
            "min_samples": self.min_samples,
            "identities_below_min": dict(self.identities_below_min),
            "estimator": config.COVARIANCE_ESTIMATOR,
        }


def fit_ellipsoid(embeddings, identities, min_samples: int = config.MIN_IDENTITY_SAMPLES) -> EllipsoidModel:
    Z = np.asarray(embeddings, dtype=np.float64)
    ids = np.asarray(identities, dtype=object)
    if len(Z) != len(ids):
        raise ValueError("embeddings and identities differ in length")
    if len(Z) == 0:
        raise ValueError("cannot fit an ellipsoid model on zero observations")

    mu_pool, cov_pool = _ledoit_wolf(Z)
    pooled = Ellipsoid(identity=POOL_KEY, mu=mu_pool, prec=_safe_precision(cov_pool),
                       n=len(Z), pooled=True)

    ellipsoids: dict[str, Ellipsoid] = {}
    below_min: dict[str, int] = {}
    for identity in np.unique(ids):
        mask = ids == identity
        n = int(mask.sum())
        if n < min_samples:
            below_min[str(identity)] = n
            continue
        mu, cov = _ledoit_wolf(Z[mask])
        ellipsoids[str(identity)] = Ellipsoid(identity=str(identity), mu=mu,
                                              prec=_safe_precision(cov), n=n)
    return EllipsoidModel(ellipsoids=ellipsoids, pooled=pooled, min_samples=min_samples,
                          identities_below_min=below_min)


def score_ellipsoids(embeddings, identities, model: EllipsoidModel) -> dict:
    Z = np.asarray(embeddings, dtype=np.float64)
    ids = np.asarray(identities, dtype=object)
    n = len(Z)
    distance = np.empty(n, dtype=np.float64)
    used_pooled = np.zeros(n, dtype=bool)
    for identity in np.unique(ids):
        mask = ids == identity
        ell = model.for_identity(str(identity))
        distance[mask] = ell.distance(Z[mask])
        used_pooled[mask] = model.uses_pooled(str(identity))
    return {"distance": distance, "used_pooled": used_pooled}


def calibrate(model: EllipsoidModel, embeddings, identities,
              alpha: float = config.ALPHA,
              min_samples: int = config.MIN_IDENTITY_SAMPLES,
              min_cal_samples: int = config.MIN_CAL_SAMPLES,
              shrink_k: float = 0.0,
              rng: np.random.Generator | None = None) -> dict:
    """Calibrate Mondrian thresholds + smoothed conformal p-values on the SAME score they score.

    v2 changes:
      * thresholds use ``min_cal_samples`` (not the fit threshold ``min_samples``) so that
        ``1/(n+1) < ALPHA`` holds for every per-identity group that gets its own threshold;
      * the per-row p-value is the Vovk **smoothed** conformal p-value with a deterministic
        tie-break, eliminating the exact-1.0 pileup that collapsed the v1 AUC;
      * the returned dict carries every column the v2 ablation needs: ``mahal_raw`` (raw
        Mahalanobis distance), ``ratio_score`` (``d / q_c``, kept for v1 comparison), ``p_value``,
        ``score`` (``1 - p_value``, the unified cross-identity ranking), and ``flagged``.

    The p-value group and the threshold group are the same group (same ``min_cal_samples``), so a
    per-identity covariance is never scored against a pooled threshold on a mismatched scale.
    """
    scored = score_ellipsoids(embeddings, identities, model)
    distance = scored["distance"]
    ids = np.asarray(identities, dtype=object)
    thresholds = conformal.fit_thresholds(distance, ids, alpha=alpha,
                                          min_samples=min_cal_samples, shrink_k=shrink_k)
    limits = thresholds.array_for(ids)

    rng = rng or np.random.default_rng(config.ATTACK_RNG_SEED)
    smoothed = config.SMOOTHED_CONFORMAL
    pvalues = np.ones(len(distance), dtype=np.float64)
    for identity in np.unique(ids):
        mask = ids == identity
        group = distance[mask]
        if group.size < min_cal_samples:
            group = distance                                   # pooled calibration scores
        for row_idx in np.flatnonzero(mask):
            s = float(distance[row_idx])
            if smoothed:
                u = float(rng.uniform(0.0, 1.0))
                pvalues[row_idx] = conformal.smoothed_pvalue(group, s, u)
            else:
                pvalues[row_idx] = conformal.conformal_pvalue(group, s)

    ratio = distance / np.maximum(limits, config.RADIUS_FLOOR)
    return {
        "mahal_raw": distance,
        "scores": distance,
        "ratio_score": ratio,
        "p_value": pvalues,
        "score": 1.0 - pvalues,
        "threshold": limits,
        "flagged": pvalues <= alpha,
        "thresholds": thresholds,
        "used_pooled": scored["used_pooled"],
        "_identities": np.asarray(identities, dtype=object),
    }


def score_calibrated(model: EllipsoidModel, embeddings, identities, calibration: dict,
                     alpha: float = config.ALPHA) -> dict:
    """Score NEW rows with a calibrated model, computing out-of-sample conformal p-values.

    ``calibration`` is the dict returned by :func:`calibrate` on the reference cohort.  The
    test-cohort p-values are computed against the calibration scores (grouped by identity,
    pooled when a group is too small) — this is the standard split-conformal prediction
    step.  Returns the same v2 score-set keys as :func:`calibrate`, sized for the new rows.
    """
    scored = score_ellipsoids(embeddings, identities, model)
    distance = scored["distance"]
    ids = np.asarray(identities, dtype=object)
    limits = calibration["thresholds"].array_for(ids)

    cal_distance = np.asarray(calibration["scores"], dtype=np.float64)
    cal_ids = np.asarray(calibration["_identities"], dtype=object)
    cal_pooled = np.asarray(calibration.get("used_pooled", np.zeros(len(cal_ids), dtype=bool)))

    rng = np.random.default_rng(config.ATTACK_RNG_SEED)
    smoothed = config.SMOOTHED_CONFORMAL
    pvalues = np.ones(len(distance), dtype=np.float64)
    for identity in np.unique(ids):
        mask = ids == identity
        # calibration group for this identity (or pooled if the group was pooled at fit time)
        cal_mask = (cal_ids == identity) & ~cal_pooled
        cal_group = cal_distance[cal_mask]
        if cal_group.size < config.MIN_CAL_SAMPLES:
            cal_group = cal_distance  # pooled calibration scores
        for row_idx in np.flatnonzero(mask):
            s = float(distance[row_idx])
            if smoothed:
                u = float(rng.uniform(0.0, 1.0))
                pvalues[row_idx] = conformal.smoothed_pvalue(cal_group, s, u)
            else:
                pvalues[row_idx] = conformal.conformal_pvalue(cal_group, s)

    ratio = distance / np.maximum(limits, config.RADIUS_FLOOR)
    return {
        "mahal_raw": distance,
        "scores": distance,
        "ratio_score": ratio,
        "p_value": pvalues,
        "score": 1.0 - pvalues,
        "threshold": limits,
        "flagged": pvalues <= alpha,
        "thresholds": calibration["thresholds"],
        "used_pooled": scored["used_pooled"],
    }


def evaluate(model: EllipsoidModel, embeddings, identities, threshold_model) -> dict:
    """Score new rows and apply their identity's conformal threshold."""
    scored = score_ellipsoids(embeddings, identities, model)
    limits = threshold_model.array_for(identities)
    flagged = scored["distance"] > limits
    return {
        "distance": scored["distance"],
        "threshold": limits,
        "flagged": flagged,
        "s_norm": scored["distance"] / np.maximum(limits, config.RADIUS_FLOOR),
        "used_pooled": scored["used_pooled"],
    }

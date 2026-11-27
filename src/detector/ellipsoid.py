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
    """(mean, covariance) with Ledoit-Wolf shrinkage; falls back to a diagonal model for tiny n."""
    from sklearn.covariance import ledoit_wolf

    mu = Z.mean(axis=0)
    if len(Z) < 2:
        return mu, np.eye(Z.shape[1]) * config.RADIUS_FLOOR
    cov, _ = ledoit_wolf(Z, assume_centered=False)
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
              shrink_k: float = 0.0) -> dict:
    """Calibrate Mondrian thresholds on the ellipsoid score of the SAME rows it will score.

    Returns a dict with the per-row calibration scores, the threshold model, and per-row
    conformal p-values (used by the optional soft identity check).
    """
    scored = score_ellipsoids(embeddings, identities, model)
    thresholds = conformal.fit_thresholds(scored["distance"], identities, alpha=alpha,
                                         min_samples=min_samples, shrink_k=shrink_k)
    # Per-row p-value under the row's own identity group (needed for the soft identity check).
    ids = np.asarray(identities, dtype=object)
    scores = scored["distance"]
    pvalues = np.ones(len(scores), dtype=np.float64)
    for identity in np.unique(ids):
        mask = ids == identity
        group = scores[mask]
        if group.size < min_samples:
            group = scores                                  # pooled
        pvalues[mask] = [(1 + int(np.sum(group >= s))) / (group.size + 1) for s in scores[mask]]
    return {"scores": scores, "thresholds": thresholds, "pvalues": pvalues,
            "used_pooled": scored["used_pooled"]}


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

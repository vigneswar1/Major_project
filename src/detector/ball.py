"""Per-identity hypersphere detector - the object under study (AGENT_INSTRUCTIONS 2.1).

For a process observation with claimed identity ``c`` and embedding ``z``:

    score       s(z)     = || z - mu_c ||
    normalised  s_norm   = s(z) / R_c
    flagged              <=> s(z) > R_c  <=>  s_norm > 1

``mu_c`` is the mean embedding of the *benign reference* observations of identity ``c``, and
``R_c`` is their ``EPSILON`` quantile of ``||z - mu_c||``.  Identities with fewer than
``MIN_IDENTITY_SAMPLES`` benign reference observations fall back to the pooled model.

A node is ALWAYS scored against the centroid of its own claimed identity.  Scoring an attack
against the global centroid when a per-identity centroid exists was the first attempt's bug and
is what GATE 1 exists to catch.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import config
from ..data.identity import UNKNOWN_IDENTITY

POOL_KEY = "__pool__"


@dataclass(frozen=True)
class Ball:
    """One identity's sphere."""

    identity: str
    mu: np.ndarray
    R: float
    n: int
    pooled: bool = False

    def distance(self, z: np.ndarray) -> np.ndarray:
        return np.linalg.norm(np.asarray(z, dtype=np.float64) - self.mu, axis=-1)

    def limit(self) -> float:
        """``R_c`` in units where the flagging boundary is 1.0."""
        return self.R


@dataclass
class BallModel:
    """Every identity's sphere plus the pooled fallback."""

    balls: dict[str, Ball]
    epsilon: float
    min_samples: int
    pooled: Ball
    identities_below_min: dict[str, int] = field(default_factory=dict)

    def ball_for(self, identity: str) -> Ball:
        ball = self.balls.get(identity)
        return ball if ball is not None else self.pooled

    def uses_pooled(self, identity: str) -> bool:
        return identity not in self.balls

    def summary(self) -> dict:
        return {
            "n_identities": len(self.balls),
            "epsilon": self.epsilon,
            "min_samples": self.min_samples,
            "pooled_R": self.pooled.R,
            "pooled_n": self.pooled.n,
            "identities_below_min": dict(self.identities_below_min),
        }


def _quantile_radius(distances: np.ndarray, epsilon: float) -> float:
    if distances.size == 0:
        return float("inf")
    return float(max(np.quantile(distances, epsilon), config.RADIUS_FLOOR))


def fit_ball(embeddings, identities, epsilon: float = config.EPSILON,
             min_samples: int = config.MIN_IDENTITY_SAMPLES) -> BallModel:
    """Fit one sphere per identity on the benign reference cohort.

    Parameters
    ----------
    embeddings : (n, d) array
    identities : (n,) array of already-normalised identity strings
    """
    Z = np.asarray(embeddings, dtype=np.float64)
    ids = np.asarray(identities, dtype=object)
    if Z.ndim != 2:
        raise ValueError("embeddings must be 2-D")
    if len(Z) != len(ids):
        raise ValueError("embeddings and identities differ in length")
    if len(Z) == 0:
        raise ValueError("cannot fit a ball model on zero observations")

    mu_pool = Z.mean(axis=0)
    R_pool = _quantile_radius(np.linalg.norm(Z - mu_pool, axis=1), epsilon)
    pooled = Ball(identity=POOL_KEY, mu=mu_pool, R=R_pool, n=len(Z), pooled=True)

    balls: dict[str, Ball] = {}
    below_min: dict[str, int] = {}
    for identity in np.unique(ids):
        mask = ids == identity
        n = int(mask.sum())
        if n < min_samples:
            below_min[str(identity)] = n
            continue
        Zc = Z[mask]
        mu = Zc.mean(axis=0)
        radius = _quantile_radius(np.linalg.norm(Zc - mu, axis=1), epsilon)
        balls[str(identity)] = Ball(identity=str(identity), mu=mu, R=radius, n=n)

    return BallModel(balls=balls, epsilon=epsilon, min_samples=min_samples,
                     pooled=pooled, identities_below_min=below_min)


def score_balls(embeddings, identities, model: BallModel) -> dict:
    """Score every row against its own claimed identity's sphere.

    Returns a dict with

    ``distance``   raw ``||z - mu_c||``
    ``s_norm``     ``distance / R_c``  (the detector's score; flag when > 1)
    ``used_pooled`` bool per row, so the vulnerable rows are countable
    ``identity_used`` the identity whose sphere actually scored the row
    """
    Z = np.asarray(embeddings, dtype=np.float64)
    ids = np.asarray(identities, dtype=object)
    n = len(Z)
    distance = np.empty(n, dtype=np.float64)
    s_norm = np.empty(n, dtype=np.float64)
    used_pooled = np.zeros(n, dtype=bool)
    identity_used = np.empty(n, dtype=object)

    if n == 0:
        return {"distance": distance, "s_norm": s_norm, "used_pooled": used_pooled,
                "identity_used": identity_used}

    # Group by identity so the distance is computed once per group, but every row is scored
    # against ITS OWN identity's centroid - never the pooled one when a per-identity ball exists.
    for identity in np.unique(ids):
        mask = ids == identity
        ball = model.ball_for(str(identity))
        d = ball.distance(Z[mask])
        distance[mask] = d
        s_norm[mask] = d / ball.R
        used_pooled[mask] = model.uses_pooled(str(identity))
        identity_used[mask] = str(identity)

    # Rows whose identity string is missing entirely still need a score.
    missing = np.array([str(i) == UNKNOWN_IDENTITY for i in ids])
    if missing.any():
        used_pooled[missing] = True

    flagged = s_norm > 1.0
    return {
        "distance": distance,
        "s_norm": s_norm,
        "used_pooled": used_pooled,
        "identity_used": identity_used,
        "flagged": flagged,
    }


def score_with_ball(z, identity: str, model: BallModel) -> tuple[float, float]:
    """Single-observation helper used by the attack search: ``(distance, s_norm)``."""
    ball = model.ball_for(str(identity))
    d = float(ball.distance(np.asarray(z, dtype=np.float64)[None, :])[0])
    return d, d / ball.R


def flag_threshold(model: BallModel) -> float:
    """The detector flags at ``s_norm > 1``; exposed so notebooks never hardcode the 1.0."""
    return 1.0

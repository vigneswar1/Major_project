"""Non-learned baseline detectors for comparison (AGENT_INSTRUCTIONS 2.6 / paper §6).

A learned embedding detector's number is only meaningful next to something simpler.  Two
baselines are provided, both producing a single per-node anomaly score (higher = more anomalous)
so they can be scored with the same :mod:`src.eval.metrics` ROC-AUC / FPR machinery:

``GlobalDensityBaseline``
    Global Mahalanobis distance to the *pooled* benign centroid, with Ledoit–Wolf shrinkage.
    This is the "density" view: it ignores identity entirely and asks only whether a node sits in
    the dense region of the embedding space.  It is the reference point the identity-conditioned
    detector must beat to justify conditioning at all.

``StructuralBaseline``
    A graph-structural anomaly score that uses **no embeddings**: it combines a node's degree
    z-score (how unusual its number of neighbours is) with the deviation of its feature-token
    distribution from the population mean.  This is the classic host-based-IDS baseline and
    tests whether the learned representation adds anything beyond raw graph structure.

Both are deliberately simple and fast; they exist to contextualise the main detector, not to be
state-of-the-art.  They share the fit-on-benign / score-on-test split used everywhere else.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import config


def _ledoit_wolf_cov(Z: np.ndarray) -> np.ndarray:
    """Shrunken covariance; falls back to a diagonal when estimation is degenerate."""
    Z = np.asarray(Z, dtype=np.float64)
    n = Z.shape[0]
    if n < 2 or Z.shape[1] < 2:
        return np.cov(Z, rowvar=False) if n >= 2 else np.eye(Z.shape[1])
    try:
        from sklearn.covariance import LedoitWolf

        cov = LedoitWolf().fit(Z).covariance_
        if np.isfinite(cov).all():
            return cov
    except Exception:
        pass
    cov = np.cov(Z, rowvar=False)
    cov = cov + np.eye(cov.shape[0]) * config.RADIUS_FLOOR
    return cov


def _safe_precision(cov: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.pinv(cov)
    except np.linalg.LinAlgError:
        return np.eye(cov.shape[0]) / max(float(np.trace(cov)), config.RADIUS_FLOOR)


@dataclass
class GlobalDensityBaseline:
    """Pooled Mahalanobis distance to the benign centroid (identity-agnostic)."""

    name: str = "global_density"
    mu: np.ndarray | None = None
    prec: np.ndarray | None = None

    def fit(self, embeddings: np.ndarray, mask: np.ndarray | None = None) -> "GlobalDensityBaseline":
        Z = np.asarray(embeddings, dtype=np.float64)
        if mask is not None:
            Z = Z[np.asarray(mask, dtype=bool)]
        if Z.size == 0:
            raise ValueError("GlobalDensityBaseline.fit: no benign samples")
        self.mu = Z.mean(axis=0)
        self.prec = _safe_precision(_ledoit_wolf_cov(Z - self.mu))
        return self

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        if self.mu is None or self.prec is None:
            raise RuntimeError("GlobalDensityBaseline.score called before fit")
        d = np.asarray(embeddings, dtype=np.float64) - self.mu
        return np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", d, self.prec, d), 0.0))

    def summary(self) -> dict:
        return {"name": self.name, "mu_dim": int(self.mu.shape[0]) if self.mu is not None else 0}


@dataclass
class StructuralBaseline:
    """Degree + token-distribution anomaly score, using no learned embeddings."""

    name: str = "structural"
    mean_degree: float = 0.0
    std_degree: float = 1.0
    mean_tok: np.ndarray | None = None
    std_tok: np.ndarray | None = None
    w_degree: float = 0.5
    fitted: bool = False

    def fit(self, degrees: np.ndarray, token_vectors: np.ndarray | None = None,
            mask: np.ndarray | None = None) -> "StructuralBaseline":
        self.fitted = False
        deg = np.asarray(degrees, dtype=np.float64).ravel()
        tok = None if token_vectors is None else np.asarray(token_vectors, dtype=np.float64)
        if mask is not None:
            m = np.asarray(mask, dtype=bool)
            deg = deg[m]
            if tok is not None:
                tok = tok[m]
        if deg.size == 0:
            raise ValueError("StructuralBaseline.fit: no benign samples")
        self.mean_degree = float(deg.mean())
        self.std_degree = float(deg.std() or 1.0)
        if tok is not None and tok.ndim == 2 and tok.shape[0] > 0:
            self.mean_tok = tok.mean(axis=0)
            self.std_tok = tok.std(axis=0)
            self.std_tok = np.where(self.std_tok < config.RADIUS_FLOOR, config.RADIUS_FLOOR, self.std_tok)
        self.fitted = True
        return self

    def score(self, degrees: np.ndarray, token_vectors: np.ndarray | None = None) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("StructuralBaseline.score called before fit")
        deg = np.asarray(degrees, dtype=np.float64).ravel()
        if self.mean_tok is None:
            # degree-only structural score (token vectors were not supplied)
            deg_score = (deg - self.mean_degree) / max(self.std_degree, config.RADIUS_FLOOR)
            return np.abs((deg_score - deg_score.mean()) / (deg_score.std() or 1.0))
        if token_vectors is None:
            raise RuntimeError("StructuralBaseline was fit with tokens but score got none")
        tok = np.asarray(token_vectors, dtype=np.float64)
        deg_score = (deg - self.mean_degree) / max(self.std_degree, config.RADIUS_FLOOR)
        tok_score = np.abs(tok - self.mean_tok) / self.std_tok
        tok_score = np.sqrt((tok_score ** 2).sum(axis=1)) if tok.ndim == 2 else np.zeros_like(deg)
        # z-score both components to a comparable scale, then combine
        deg_z = (deg_score - deg_score.mean()) / (deg_score.std() or 1.0)
        tok_z = (tok_score - tok_score.mean()) / (tok_score.std() or 1.0)
        return self.w_degree * np.abs(deg_z) + (1.0 - self.w_degree) * tok_z

    def summary(self) -> dict:
        return {"name": self.name, "mean_degree": self.mean_degree,
                "std_degree": self.std_degree, "w_degree": self.w_degree}


def baseline_scores(embeddings: np.ndarray, degrees: np.ndarray,
                    token_vectors: np.ndarray | None = None,
                    is_train_cal: np.ndarray | None = None) -> dict:
    """Fit both baselines on the train+calibration benign mask and score all nodes.

    Returns a dict keyed by baseline name with the per-node score array, so a notebook can score
    each baseline against the same test labels and compute ROC-AUC with :func:`src.eval.metrics.roc_auc`.
    ``token_vectors`` is optional; without it the structural baseline is degree-only.
    """
    if is_train_cal is None:
        is_train_cal = np.ones(len(np.asarray(embeddings)), dtype=bool)
    is_tc = np.asarray(is_train_cal, dtype=bool)
    out = {}
    gd = GlobalDensityBaseline().fit(embeddings, is_tc)
    out[gd.name] = gd.score(embeddings)
    sb = StructuralBaseline().fit(degrees, token_vectors, is_tc)
    out[sb.name] = sb.score(degrees, token_vectors)
    return out

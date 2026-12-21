"""Baseline detectors must fit on benign, score every node, and separate anomalies from normal."""
from __future__ import annotations

import numpy as np
import pytest

from src.detector import baseline
from src.eval import metrics


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(0)
    n, dim = 200, 32
    # benign cluster near the origin; a few outliers far away
    embeddings = rng.normal(scale=0.5, size=(n, dim)).astype(np.float64)
    embeddings[-8:] += 6.0
    degrees = rng.integers(1, 40, size=n).astype(np.float64)
    degrees[-8:] *= 6
    token_vectors = rng.normal(size=(n, 16)).astype(np.float64)
    is_tc = np.ones(n, dtype=bool)
    is_tc[-8:] = False                       # outliers are held out of the fit
    labels = np.zeros(n, dtype=int)
    labels[-8:] = 1
    return embeddings, degrees, token_vectors, is_tc, labels


def test_global_density_scores_all_and_separates(synthetic):
    embeddings, _deg, _tok, is_tc, labels = synthetic
    model = baseline.GlobalDensityBaseline().fit(embeddings, is_tc)
    scores = model.score(embeddings)
    assert scores.shape == (embeddings.shape[0],)
    assert np.all(np.isfinite(scores))
    assert scores[labels == 1].mean() > scores[labels == 0].mean()


def test_structural_scores_all_and_separates(synthetic):
    _emb, degrees, token_vectors, is_tc, labels = synthetic
    model = baseline.StructuralBaseline().fit(degrees, token_vectors, is_tc)
    scores = model.score(degrees, token_vectors)
    assert scores.shape == (degrees.size,)
    assert np.all(np.isfinite(scores))
    assert scores[labels == 1].mean() > scores[labels == 0].mean()


def test_baseline_scores_helper_and_roc_auc(synthetic):
    embeddings, degrees, token_vectors, is_tc, labels = synthetic
    out = baseline.baseline_scores(embeddings, degrees, token_vectors, is_tc)
    assert set(out) == {"global_density", "structural"}
    for name, scores in out.items():
        auc = metrics.roc_auc(scores, labels)
        assert 0.5 <= auc <= 1.0, f"{name} AUC {auc} out of range"
        # on this synthetic split both baselines should beat random
        assert auc > 0.7, f"{name} AUC {auc} should beat random on synthetic data"


def test_baseline_requires_fit_before_score():
    gd = baseline.GlobalDensityBaseline()
    with pytest.raises(RuntimeError):
        gd.score(np.zeros((3, 4)))
    sb = baseline.StructuralBaseline()
    with pytest.raises(RuntimeError):
        sb.score(np.zeros(3), np.zeros((3, 4)))


def test_baseline_rejects_empty_fit():
    with pytest.raises(ValueError):
        baseline.GlobalDensityBaseline().fit(np.zeros((0, 4)))
    with pytest.raises(ValueError):
        baseline.StructuralBaseline().fit(np.zeros(0), np.zeros((0, 4)))

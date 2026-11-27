"""Synthetic fixtures.  No real data, no GPU, no network - the CI suite must run in seconds."""
from __future__ import annotations

import numpy as np
import pytest

from src import config


@pytest.fixture(scope="session")
def dim() -> int:
    return config.EMB_DIM


@pytest.fixture
def clusters(dim):
    """Four well-separated identity clusters with a known benign geometry.

    Returns ``(embeddings, identities)`` with 120 points per identity.
    """
    rng = np.random.default_rng(0)
    centres = np.eye(4, dim) * 3.0
    frames = []
    ids = []
    for i, centre in enumerate(centres):
        frames.append(centre + rng.normal(0, 0.35, size=(120, dim)))
        ids.extend([f"ident{i}"] * 120)
    return np.vstack(frames), np.array(ids, dtype=object)


@pytest.fixture
def outliers(dim):
    """Outlying points for each identity, far outside its benign sphere."""
    rng = np.random.default_rng(1)
    centres = np.eye(4, dim) * 3.0
    frames, ids = [], []
    for i, centre in enumerate(centres):
        frames.append(centre + rng.normal(0, 0.35, size=(20, dim)) + rng.normal(0, 1.0, dim) * 4)
        ids.extend([f"ident{i}"] * 20)
    return np.vstack(frames), np.array(ids, dtype=object)


@pytest.fixture
def exchangeable_scores():
    """Two independent draws from the same benign distribution (calibration + test)."""
    rng = np.random.default_rng(7)
    return rng.gamma(shape=2.0, scale=1.0, size=5000), rng.gamma(shape=2.0, scale=1.0, size=20000)

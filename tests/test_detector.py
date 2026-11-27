"""GATE 1 properties on synthetic data (AGENT_INSTRUCTIONS Section 9).

These lock the detector's orientation and the identity-conditioned scoring rule, which is what
went wrong in the first attempt (ROC-AUC ~ 0.27 and an unreachable attack threshold).
"""
from __future__ import annotations

import numpy as np
import pytest

from src import config
from src.data.identity import identity_array, normalise_identity
from src.detector import ball
from src.eval import gates, metrics


def test_normalise_identity_is_path_and_case_insensitive():
    assert normalise_identity("/usr/local/libexec/imapd") == "imapd"
    assert normalise_identity("IMAPD") == "imapd"
    assert normalise_identity("  /tmp/vUgefal/  ") == "vugefal"
    assert normalise_identity("") is None
    assert normalise_identity(None) is None
    assert normalise_identity(float("nan")) is None


def test_identity_array_marks_missing_values():
    values = identity_array(np.array(["/bin/bash", "", None], dtype=object))
    assert values[0] == "bash"
    assert values[1] in ("__unknown__", None) or values[1] == "__unknown__"


def test_ball_scores_against_own_identity_and_gate1_passes(clusters, outliers):
    Z, ids = clusters
    Zo, ido = outliers
    model = ball.fit_ball(Z, ids, epsilon=config.EPSILON, min_samples=30)

    benign = ball.score_balls(Z, ids, model)
    attack = ball.score_balls(Zo, ido, model)

    assert not benign["used_pooled"].any(), "identities with 120 samples must not use the pooled model"
    assert attack["distance"].mean() > benign["distance"].mean()

    scores = np.concatenate([benign["s_norm"], attack["s_norm"]])
    labels = np.concatenate([np.zeros(len(Z)), np.ones(len(Zo))])
    result = gates.gate1_detector(scores, labels)
    assert result.passed, result.banner()
    assert result.values["roc_auc"] > 0.9


def test_ball_radius_is_the_epsilon_quantile(clusters):
    Z, ids = clusters
    model = ball.fit_ball(Z, ids)
    for identity, sphere in model.balls.items():
        mask = ids == identity
        distances = np.linalg.norm(Z[mask] - Z[mask].mean(axis=0), axis=1)
        assert sphere.R == pytest.approx(np.quantile(distances, config.EPSILON))
        assert sphere.n == int(mask.sum())


def test_small_identities_fall_back_to_pooled(clusters):
    Z, ids = clusters
    ids = ids.copy()
    ids[:5] = "rare"                       # only 5 observations
    model = ball.fit_ball(Z, ids, min_samples=30)
    assert "rare" in model.identities_below_min
    assert "rare" not in model.balls
    scored = ball.score_balls(Z[:5], ids[:5], model)
    assert scored["used_pooled"].all()


def test_scoring_is_identity_conditioned_not_global(clusters):
    """Two different identities must get different scores for the same embedding."""
    Z, ids = clusters
    model = ball.fit_ball(Z, ids)
    probe = Z[0]
    d_a, _ = ball.score_with_ball(probe, "ident0", model)
    d_b, _ = ball.score_with_ball(probe, "ident1", model)
    assert d_a < d_b, "a node must be closest to its own identity's centroid"


def test_gate1_detects_inverted_sign(clusters, outliers):
    """The gate must FAIL when labels are flipped - that is its whole purpose."""
    Z, ids = clusters
    Zo, ido = outliers
    model = ball.fit_ball(Z, ids)
    scores = np.concatenate([-ball.score_balls(Z, ids, model)["s_norm"],
                             -ball.score_balls(Zo, ido, model)["s_norm"]])
    labels = np.concatenate([np.zeros(len(Z)), np.ones(len(Zo))])
    result = gates.gate1_detector(scores, labels)
    assert not result.passed
    assert "GATE 1 FAILED" in result.banner()


def test_gate1_rejects_degenerate_cohort(clusters):
    Z, ids = clusters
    result = gates.gate1_detector(np.zeros(50), np.zeros(50))
    assert not result.passed


def test_roc_auc_matches_known_values():
    assert metrics.roc_auc([1, 2, 3, 4], [0, 0, 1, 1]) == pytest.approx(1.0)
    assert metrics.roc_auc([4, 3, 2, 1], [0, 0, 1, 1]) == pytest.approx(0.0)
    assert metrics.roc_auc([1, 1, 1, 1], [0, 0, 1, 1]) == pytest.approx(0.5)
    # ties counted as half: one positive tied with one negative
    assert metrics.roc_auc([1, 2], [0, 1]) == pytest.approx(1.0)
    assert metrics.roc_auc([2, 2], [0, 1]) == pytest.approx(0.5)


def test_metrics_match_sklearn():
    rng = np.random.default_rng(3)
    scores = rng.normal(size=400)
    labels = (rng.random(400) < 0.3).astype(int)
    from sklearn.metrics import average_precision_score, roc_auc_score

    assert metrics.roc_auc(scores, labels) == pytest.approx(roc_auc_score(labels, scores), abs=1e-9)
    assert metrics.pr_auc(scores, labels) == pytest.approx(average_precision_score(labels, scores), abs=1e-9)


def test_top_b_precision_uses_label_free_tie_break():
    scores = np.array([1.0, 1.0, 1.0, 0.1])
    labels = np.array([0, 1, 0, 0])
    result = metrics.precision_coverage_at_b(scores, labels, 1)
    assert result["alerts"] == 1
    # tie broken by index ascending, so the label-0 row ranks first - deterministic and label-free
    assert result["true_positives"] == 0

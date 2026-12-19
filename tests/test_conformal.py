"""GATE 2 properties: conformal coverage and realised FPR on exchangeable data.

The first attempt realised FPR 0.28-0.60 (sleep ~ 1.0).  These tests lock the finite-sample
conformal quantile and the gate that would have caught it.
"""
from __future__ import annotations

import numpy as np
import pytest

from src import config
from src.detector import conformal, ellipsoid
from src.eval import gates, metrics


def test_conformal_quantile_uses_finite_sample_rank():
    scores = np.arange(1, 101)                     # 1..100
    # n = 100, alpha = 0.05 -> rank = ceil(101 * 0.95) = 96 -> the 96th smallest = 96
    assert conformal.conformal_quantile(scores, 0.05) == 96.0
    # n = 19, alpha = 0.05 -> rank = ceil(20 * 0.95) = 19 -> the maximum
    assert conformal.conformal_quantile(np.arange(1, 20), 0.05) == 19.0
    # n = 1000 -> rank = ceil(1001*0.95) = 951
    assert conformal.conformal_quantile(np.arange(1, 1001), 0.05) == 951.0


def test_conformal_quantile_is_not_the_max_for_large_n():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=1000)
    threshold = conformal.conformal_quantile(scores, 0.05)
    assert threshold < scores.max()


def test_conformal_pvalue_bounds():
    calibration = np.arange(10.0)
    assert conformal.conformal_pvalue(calibration, -1.0) == 1.0
    assert conformal.conformal_pvalue(calibration, 100.0) == pytest.approx(1 / 11)


def test_gate2_passes_on_exchangeable_data(exchangeable_scores):
    calibration, fresh = exchangeable_scores
    threshold = conformal.conformal_quantile(calibration, config.ALPHA)
    result = gates.gate2_calibration(fresh, np.ones(len(fresh), dtype=bool), None, threshold)
    assert result.passed, result.banner()
    assert abs(result.values["realised_fpr"] - config.ALPHA) < 0.02


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.10, 0.20])
def test_realised_fpr_tracks_nominal_alpha(alpha, exchangeable_scores):
    calibration, fresh = exchangeable_scores
    threshold = conformal.conformal_quantile(calibration, alpha)
    realised = metrics.realised_fpr(fresh, np.ones(len(fresh), dtype=bool), threshold)
    assert abs(realised - alpha) < 0.02, f"alpha={alpha}, realised={realised}"


def test_wrong_score_threshold_is_caught():
    """Threshold from one distribution applied to a shifted one - the first attempt's bug."""
    rng = np.random.default_rng(11)
    calibration = rng.gamma(2.0, 1.0, 5000)
    shifted = rng.gamma(2.0, 3.0, 20000)           # same shape, 3x scale
    threshold = conformal.conformal_quantile(calibration, config.ALPHA)
    result = gates.gate2_calibration(shifted, np.ones(len(shifted), dtype=bool), None, threshold)
    assert not result.passed
    assert "GATE 2 FAILED" in result.banner()


def test_gate2_flags_a_single_broken_identity():
    rng = np.random.default_rng(5)
    # Calibrate the pooled threshold on a clean distribution, then apply it to a test set
    # where one identity's scores are drastically shifted. This isolates the per-identity
    # FPR check: the pooled threshold is fixed, and the broken identity's scores far exceed it.
    calibration = rng.gamma(2.0, 1.0, 10000)
    threshold = conformal.conformal_quantile(calibration, config.ALPHA)
    scores = rng.gamma(2.0, 1.0, 10000)
    identities = np.where(rng.random(10000) < 0.1, "sleep", "cron")
    # 50x multiplier: the broken identity's scores are far above the pooled threshold,
    # so its per-identity FPR approaches 1.0 — well above GATE2_MAX_IDENTITY_FPR (0.50).
    scores[identities == "sleep"] *= 50.0
    result = gates.gate2_calibration(scores, np.ones(len(scores), dtype=bool), identities, threshold)
    assert not result.passed
    assert result.values.get("worst_identity") == "sleep"


def test_mondrian_thresholds_are_per_identity():
    rng = np.random.default_rng(2)
    identities = np.array(["a"] * 500 + ["b"] * 500, dtype=object)
    scores = np.concatenate([rng.gamma(2.0, 1.0, 500), rng.gamma(2.0, 4.0, 500)])
    model = conformal.fit_thresholds(scores, identities, alpha=0.05, min_samples=30)
    assert set(model.thresholds) == {"a", "b"}
    assert model.thresholds["b"] > model.thresholds["a"]
    limits = model.array_for(identities)
    # each identity is thresholded with its own quantile
    assert limits[0] == pytest.approx(model.thresholds["a"])
    assert limits[-1] == pytest.approx(model.thresholds["b"])


def test_mondrian_thresholds_calibrated_per_group_are_conditionally_valid():
    rng = np.random.default_rng(9)
    identities = np.array(["a"] * 2000 + ["b"] * 2000, dtype=object)
    calibration = np.concatenate([rng.gamma(2.0, 1.0, 2000), rng.gamma(2.0, 6.0, 2000)])
    model = conformal.fit_thresholds(calibration, identities, alpha=0.05, min_samples=30)
    fresh = np.concatenate([rng.gamma(2.0, 1.0, 20000), rng.gamma(2.0, 6.0, 20000)])
    fresh_ids = np.array(["a"] * 20000 + ["b"] * 20000, dtype=object)
    limits = model.array_for(fresh_ids)
    for identity in ("a", "b"):
        mask = fresh_ids == identity
        realised = metrics.realised_fpr(fresh[mask], np.ones(mask.sum(), dtype=bool), limits[mask][0])
        assert abs(realised - 0.05) < 0.015, identity


def test_pooled_fallback_for_small_groups():
    identities = np.array(["a"] * 500 + ["tiny"] * 5, dtype=object)
    scores = np.concatenate([np.linspace(0, 1, 500), np.linspace(5, 6, 5)])
    model = conformal.fit_thresholds(scores, identities, alpha=0.05, min_samples=30)
    assert "tiny" not in model.thresholds
    assert model.for_identity("tiny") == model.pooled_threshold


def test_ellipsoid_calibration_uses_its_own_score():
    """The conformal thresholds must be calibrated on the statistic they threshold."""
    rng = np.random.default_rng(4)
    Z = np.vstack([rng.normal(0, 1, (300, 8)), rng.normal(5, 1, (300, 8))])
    ids = np.array(["a"] * 300 + ["b"] * 300, dtype=object)
    model = ellipsoid.fit_ellipsoid(Z, ids, min_samples=30)
    calibration = ellipsoid.calibrate(model, Z, ids, alpha=0.05, min_samples=30)
    thresholds = calibration["thresholds"]
    assert thresholds.alpha == 0.05
    assert abs(conformal.empirical_coverage(calibration["scores"][ids == "a"],
                                            thresholds.thresholds["a"]) - 0.95) < 0.02


def test_soft_identity_flag_requires_low_pvalue():
    claimed = np.array(["a", "a", "a"], dtype=object)
    inferred = np.array(["b", "b", "a"], dtype=object)
    pvalues = np.array([0.01, 0.5, 0.01])
    flags = conformal.soft_identity_flag(claimed, inferred, pvalues, alpha=0.05)
    assert flags.tolist() == [True, False, False]


# --- v2 hardening (WP2 / WP5) -------------------------------------------------------------
def test_covariance_floor_prevents_explosion():
    """Near-constant inputs must not produce huge Mahalanobis distances on tiny jitter."""
    rng = np.random.default_rng(0)
    base = np.full((60, config.EMB_DIM), 1.0)
    Z_train = base + rng.normal(0.0, 1e-4, size=base.shape)
    ids = np.array([f"u{i}" for i in range(60)], dtype=object)
    model = ellipsoid.fit_ellipsoid(Z_train, ids, min_samples=10)
    # a test node with a tiny perturbation must stay bounded, not explode to > 100
    Z_test = base[0:1] + 1e-3
    dist = model.for_identity("u0").distance(Z_test)
    assert float(dist[0]) < 5.0, f"covariance floor failed: distance {dist[0]}"


def test_smoothed_conformal_no_tie_collapse():
    """Identical-vector benign inputs must not pile up at exact score 1.0 and kill the AUC."""
    rng = np.random.default_rng(1)
    # two tight clusters; within each cluster the ellipsoid distances are nearly identical
    Z = np.vstack([np.full((80, config.EMB_DIM), 0.0) + rng.normal(0, 1e-3, (80, config.EMB_DIM)),
                   np.full((80, config.EMB_DIM), 5.0) + rng.normal(0, 1e-3, (80, config.EMB_DIM))])
    ids = np.array(["a"] * 80 + ["b"] * 80, dtype=object)
    model = ellipsoid.fit_ellipsoid(Z, ids, min_samples=10)
    cal = ellipsoid.calibrate(model, Z, ids, alpha=0.05, min_samples=10,
                              min_cal_samples=10, rng=np.random.default_rng(2))
    score = cal["score"]
    # the unified score must be strictly in [0, 1] and not collapse to a single value
    assert score.min() >= 0.0 and score.max() <= 1.0
    assert np.unique(score).size > 1, "smoothed p-value collapsed to a single score"
    # ranking must still separate the two clusters (AUC well above 0.5)
    labels = np.array([0] * 80 + [1] * 80)
    assert metrics.roc_auc(score, labels) > 0.5


def test_smoothed_pvalue_tie_break_is_bounded():
    cal = np.array([1.0, 1.0, 1.0, 1.0])
    for u in (0.0, 0.5, 0.999):
        p = conformal.smoothed_pvalue(cal, 1.0, u)
        assert 0.0 <= p <= 1.0
    # with no ties the smoothed p-value is gt/(n+1) (Vovk), a valid [0,1] probability
    cal2 = np.array([1.0, 2.0, 3.0])
    p_smooth = conformal.smoothed_pvalue(cal2, 1.5, 0.5)
    assert p_smooth == pytest.approx(2.5 / 4.0)   # gt=2, eq=0, u=0.5 -> (2 + 0.5*1)/4

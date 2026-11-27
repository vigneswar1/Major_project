"""WP1.1 / WP1.2: correct ball alert threshold and forensic diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.eval import metrics, multiseed


def _frame(seed, scores, labels, identities, period=None):
    n = len(scores)
    cols = {
        "uuid": np.arange(n),
        "identity": np.asarray(identities, dtype=object),
        "split": "test",
        "label": np.asarray(labels).astype(int),
        "score": np.asarray(scores, dtype=np.float64),
        "seed": seed,
        "detector": "ball",
        "config_hash": config.config_hash(),
    }
    if period is not None:
        cols["period"] = np.asarray(period)
    return pd.DataFrame(cols)


def test_ball_alert_uses_snorm_not_raw_distance():
    """WP1.1: the ball alert must be s_norm > 1.0, matching the manual computation."""
    rng = np.random.default_rng(0)
    n = 400
    # s_norm values: ~5% of benign above 1.0, attacks spread above and below
    s_norm = np.concatenate([rng.uniform(0.2, 1.4, 300), rng.uniform(0.8, 1.6, 100)])
    labels = np.concatenate([np.zeros(300), np.ones(100)]).astype(int)
    identities = np.array(["a"] * 200 + ["b"] * 200, dtype=object)
    frame = _frame(42, s_norm, labels, identities)

    reports, agg = multiseed.detection_aggregate([frame], "ball", threshold=config.FLAG_THRESHOLD,
                                                 variant="ball_per_identity")
    row = agg[agg["variant"] == "ball_per_identity"].iloc[0]
    # the aggregated FPR must equal the manual s_norm > 1.0 FPR on benign rows
    manual_fpr = float(np.mean(s_norm[labels == 0] > config.FLAG_THRESHOLD))
    assert abs(row["fpr_mean"] - manual_fpr) < 1e-9
    # recall must reflect s_norm > 1.0 on the attack rows (not raw distance)
    manual_recall = float(np.mean(s_norm[labels == 1] > config.FLAG_THRESHOLD))
    assert abs(row["recall_mean"] - manual_recall) < 1e-9


def test_detection_aggregate_reports_raw_distance_variant():
    """WP1.1: when a raw-distance column is present, ball_raw_distance is reported separately."""
    rng = np.random.default_rng(1)
    s_norm = rng.uniform(0.2, 1.4, 200)
    raw = s_norm * 3.0                      # raw distance differs from s_norm by a constant
    labels = np.concatenate([np.zeros(150), np.ones(50)]).astype(int)
    frame = _frame(42, s_norm, labels, ["a"] * 200)
    frame["distance"] = raw
    reports, agg = multiseed.detection_aggregate([frame], "ball", threshold=config.FLAG_THRESHOLD,
                                                 variant="ball_per_identity",
                                                 distance_column="distance")
    variants = set(agg["variant"])
    assert "ball_per_identity" in variants
    assert "ball_per_identity_raw_distance" in variants


def test_forensic_diagnostics_run():
    """WP1.2: rc_only_lookup, within_identity_auc, per_identity_audit, period_breakdown."""
    rng = np.random.default_rng(2)
    # two identities, each with benign + attack, across two periods
    ids = np.array(["a"] * 100 + ["b"] * 100, dtype=object)
    labels = np.array([0] * 70 + [1] * 30 + [0] * 80 + [1] * 20)
    scores = rng.uniform(0.2, 1.5, 200)
    period = np.array([0] * 100 + [1] * 100)
    frame = _frame(42, scores, labels, ids, period=period)
    radius_lookup = {"a": 0.8, "b": 0.5}

    out = multiseed.forensic_diagnostics([frame], radius_lookup=radius_lookup,
                                         period_column="period")
    assert "rc_only_lookup" in out
    assert 0.0 <= out["rc_only_lookup"]["roc_auc"] <= 1.0
    assert "within_identity_auc" in out
    assert out["within_identity_auc"]["n_identities"] == 2
    assert "per_identity_audit" in out
    assert "period_breakdown" in out
    # rc_only uses R_c as the score: identity a (R_c=0.8) > identity b (R_c=0.5)
    r = np.array([0.8] * 100 + [0.5] * 100)
    assert abs(out["rc_only_lookup"]["roc_auc"] - metrics.roc_auc(r, labels)) < 1e-9


def test_detection_aggregate_empty_is_safe():
    reports, agg = multiseed.detection_aggregate([], "ball", threshold=1.0)
    assert reports == []
    assert agg.empty


def test_multiseed_ball_threshold_consistency():
    """WP1.1: the aggregate ball alert uses the same s_norm>1.0 rule as a manual computation."""
    from src.eval import gates
    rng = np.random.default_rng(3)
    n = 600
    s_norm = np.concatenate([rng.uniform(0.3, 1.2, 500), rng.uniform(0.9, 1.5, 100)])
    labels = np.concatenate([np.zeros(500), np.ones(100)]).astype(int)
    identities = np.array(["a"] * 300 + ["b"] * 300, dtype=object)
    # three seeds, identical population, to exercise aggregation across seeds
    frames = [_frame(seed, s_norm, labels, identities) for seed in config.SEEDS]
    reports, agg = multiseed.detection_aggregate(frames, "ball", threshold=config.FLAG_THRESHOLD,
                                                 variant="ball_per_identity")
    row = agg[agg["variant"] == "ball_per_identity"].iloc[0]
    # consistent with a single manual detection_report on the pooled cohort
    manual = metrics.detection_report(s_norm, labels, config.FLAG_THRESHOLD)
    assert abs(row["roc_auc_mean"] - manual.roc_auc) < 1e-9
    assert abs(row["fpr_mean"] - manual.fpr) < 1e-9
    # and the alert is exactly s_norm>1.0 (not raw distance), asserted via the metric helper
    assert metrics.realised_fpr(s_norm, labels == 0, config.FLAG_THRESHOLD) == manual.fpr


def test_strict_checklist_honesty():
    """WP5: the STRICT checklist never claims 'satisfied' for an unrun/unsaved run."""
    from src.eval import strict
    # a run with nothing saved and no top-B artefacts must NOT mark items 2 and 6 satisfied
    frame = strict.check_strict(labels_are_strict=True, top_b_reported=False, seeds_used=(),
                                scores_saved=False, split_order_checked=True)
    statuses = dict(zip(frame["item"], frame["status"]))
    assert statuses[2] == "partial"
    assert statuses[6] == "partial"
    # a genuinely complete run is honest about the satisfied items
    frame2 = strict.check_strict(labels_are_strict=True, top_b_reported=True,
                                 seeds_used=config.SEEDS, scores_saved=True,
                                 split_order_checked=True)
    assert dict(zip(frame2["item"], frame2["status"]))[2] == "satisfied"
    assert dict(zip(frame2["item"], frame2["status"]))[3] == "satisfied"


def test_summarize_reads_results_and_flags_missing():
    """WP6: the summary never fabricates and flags missing artifacts."""
    import tempfile
    from pathlib import Path
    from src.eval import summarize
    with tempfile.TemporaryDirectory() as tmp:
        results = Path(tmp)
        # a multiseed aggregate with one variant
        import pandas as pd
        pd.DataFrame([{"variant": "ball", "roc_auc_mean": 0.86, "roc_auc_std": 0.003,
                       "realised_fpr_mean": 0.09, "n_pos": 1426, "n_neg": 32054}]).to_csv(
            results / "multiseed_aggregate.csv", index=False)
        text = summarize.build_summary(results)
        assert "GATE 1" in text
        assert "0.8600" in text
        # a missing section is flagged, not fabricated
        assert "not produced in this run" in text
        assert "Ablation" in text

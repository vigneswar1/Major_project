"""Strict evasion accounting (AGENT_INSTRUCTIONS 2.6 and Section 9).

The first attempt counted every attack node in the denominator, including nodes that were never
detected.  These tests make that impossible to reintroduce.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.attack import evaluate_attack as ev
from src.attack import pool


def _frame(scores_before, scores_after, thresholds, **kwargs):
    n = len(scores_before)
    return ev.evasion_records(
        scores_before=scores_before,
        scores_after=scores_after,
        thresholds=thresholds,
        nodes=np.arange(n),
        identities=np.array(["a"] * n, dtype=object),
        strategies=np.array(["aware"] * n, dtype=object),
        budgets=np.array([10] * n),
        **kwargs,
    )


def test_denominator_excludes_already_inside_nodes():
    # two nodes already inside their sphere (score below threshold), two detected
    frame = _frame([0.2, 0.4, 5.0, 4.0], [0.1, 0.3, 0.5, 3.5], [1.0, 1.0, 1.0, 1.0])
    assert frame["eligible"].tolist() == [False, False, True, True]
    summary = ev.evasion_summary(frame)
    assert summary.loc[0, "n_eligible"] == 2
    assert summary.loc[0, "n_ineligible"] == 2


def test_only_detected_before_and_inside_after_counts_as_evaded():
    frame = _frame([5.0, 5.0, 0.5], [0.2, 3.0, 0.1], [1.0, 1.0, 1.0])
    assert frame["evaded"].tolist() == [True, False, False]


def test_evasion_summary_rate_uses_strict_denominator():
    frame = _frame([5.0, 5.0, 0.5, 0.2], [0.2, 4.0, 0.1, 0.1], [1.0] * 4)
    summary = ev.evasion_summary(frame)
    assert summary.loc[0, "n_eligible"] == 2
    assert summary.loc[0, "n_evaded"] == 1
    assert summary.loc[0, "evasion_rate"] == pytest.approx(0.5)


def test_zero_eligible_gives_nan_not_zero():
    frame = _frame([0.1, 0.2], [0.1, 0.2], [1.0, 1.0])
    summary = ev.evasion_summary(frame)
    assert np.isnan(summary.loc[0, "evasion_rate"])
    assert summary.loc[0, "n_eligible"] == 0


def test_accounting_invariants():
    good = _frame([5.0, 0.5], [0.1, 0.4], [1.0, 1.0])
    assert ev.check_accounting(good)["ok"]

    bad = good.copy()
    bad.loc[1, "evaded"] = True                 # pretend an ineligible node was evaded
    report = ev.check_accounting(bad)
    assert not report["ok"]
    assert "evaded_without_baseline_flag" in report["problems"]


def test_wilson_interval_matches_known_values():
    rate, low, high = ev.wilson_interval(0, 10)
    assert rate == 0.0
    assert low == 0.0 and 0.0 < high < 0.4
    rate, low, high = ev.wilson_interval(5, 10)
    assert rate == 0.5 and low < 0.5 < high
    assert all(np.isnan(v) for v in ev.wilson_interval(0, 0))


def test_evasion_vs_sphere_width_buckets():
    frame = _frame([5.0, 5.0, 5.0], [0.1, 0.1, 4.0], [1.0] * 3)
    frame["identity"] = ["narrow", "wide", "wide"]
    radii = {"narrow": 0.5, "wide": 2.5}
    table = ev.evasion_vs_sphere_width(frame, radii)
    assert set(table.columns) >= {"strategy", "radius_bucket", "evasion_rate"}


def test_pool_deduplicates_by_object_node():
    subjects = np.array([1, 1, 1, 2])
    objects = np.array([10, 10, 11, 12])
    tokens = np.array([3, 4, 5, 6])
    built = pool.build_pool(objects, tokens, subjects, np.array([1]))
    assert built.size == 2
    assert set(built.objects.tolist()) == {10, 11}


def test_pool_restricts_to_allowed_subjects():
    subjects = np.array([1, 2, 3])
    objects = np.array([10, 11, 12])
    tokens = np.array([1, 1, 1])
    aware = pool.build_pool(objects, tokens, subjects, np.array([2]))
    assert aware.objects.tolist() == [11]
    empty = pool.build_pool(objects, tokens, subjects, np.array([99]))
    assert empty.size == 0


def test_budgets_merge_fixed_and_scaled_without_exceeding_cap():
    budgets = pool.budgets_for(2000)
    assert set(range(1, 51)).issuperset({1, 2, 5, 10, 20, 50})
    assert budgets == sorted(set(budgets))
    assert max(budgets) <= 2000
    assert max(pool.budgets_for(1_000_000)) <= 800


def test_empty_frame_summary_is_safe():
    empty = pd.DataFrame(columns=["strategy", "budget", "eligible", "evaded", "score_before",
                                  "score_after", "threshold", "n_nodes"])
    result = ev.evasion_summary(empty)
    assert result.empty

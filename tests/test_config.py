"""Single-source-of-truth and chronology guarantees (AGENT_INSTRUCTIONS Section 9)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from src import config
from src.data import splits

SRC_ROOT = Path(config.__file__).resolve().parent
#: Modules allowed to mention numeric thresholds because they *are* the definition of them.
THRESHOLD_OWNERS = {"config.py"}


def test_split_timestamps_strictly_ordered():
    splits.validate_windows()                       # raises on any mismatch
    for period, bounds in config.split_window_ns().items():
        assert bounds["start"] < bounds["train_end"] < bounds["cal_end"] < bounds["end"], period


def test_assign_splits_respects_boundaries():
    bounds = config.split_window_ns()["P1"]
    timestamps = [
        bounds["start"] - 1,                    # outside
        bounds["start"],                        # first instant of train
        bounds["train_end"] - 1,                # last instant of train
        bounds["train_end"],                    # first instant of cal
        bounds["cal_end"] - 1,                  # last instant of cal
        bounds["cal_end"],                      # first instant of test
        bounds["end"],
        bounds["end"] + 1,                      # outside
    ]
    period, split = splits.assign_splits(timestamps)
    assert list(period) == [-1, 0, 0, 0, 0, 0, 0, -1]
    assert list(split) == [-1, 0, 0, 1, 1, 2, 2, -1]


def test_split_codes_are_the_declared_order():
    assert config.SPLIT_NAMES == ("train", "cal", "test")
    assert [config.SPLIT_CODES[n] for n in config.SPLIT_NAMES] == [0, 1, 2]


def test_detector_definition_constants():
    assert 0.0 < config.ALPHA < 1.0
    assert 0.0 < config.EPSILON < 1.0
    assert config.ALPHA == 0.05
    assert config.EPSILON == 0.995
    assert config.MIN_IDENTITY_SAMPLES >= 1
    assert config.FLAG_THRESHOLD == 1.0


def test_attack_budgets_are_fixed_and_sorted():
    assert list(config.ATTACK_FIXED_BUDGETS) == sorted(config.ATTACK_FIXED_BUDGETS)
    assert config.ATTACK_FIXED_BUDGETS[0] == 1
    assert set(config.ATTACK_STRATEGIES) == {"agnostic", "aware"}


def test_seeds_include_three_distinct_members():
    assert len(set(config.SEEDS)) >= 3
    assert config.PRIMARY_SEED in config.SEEDS


def test_config_hash_is_stable_and_changes_with_content():
    first = config.config_hash()
    assert first == config.config_hash()
    snapshot = config.config_dict()
    assert snapshot["alpha"] == config.ALPHA
    assert snapshot["split_window_ns"]["P1"]["start"] == config.utc_ns("2018-04-02 22:10:31")


def test_ground_truth_hash_is_pinned():
    assert re.fullmatch(r"[0-9a-f]{64}", config.GT_SHA256)


@pytest.mark.parametrize("pattern", [r"\b0\.05\b", r"\b0\.95\b"])
def test_no_hardcoded_thresholds_outside_config(pattern):
    """A magic 0.05 / 0.95 outside config.py means a stage silently pinned its own threshold."""
    offenders = []
    for path in SRC_ROOT.rglob("*.py"):
        if path.name in THRESHOLD_OWNERS:
            continue
        text = path.read_text(encoding="utf-8")
        # strip comments and docstrings so prose about ALPHA does not trip the check
        stripped = re.sub(r"#.*", "", text)
        stripped = re.sub(r'"""[\s\S]*?"""', "", stripped)
        stripped = re.sub(r"'''[\s\S]*?'''", "", stripped)
        if re.search(pattern, stripped):
            offenders.append(str(path.relative_to(SRC_ROOT)))
    assert not offenders, f"hardcoded threshold {pattern} found in {offenders}; use config.ALPHA/EPSILON"


def test_no_rglob_find_one_resolution():
    """The first attempt's silent artefact guessing must not come back."""
    offenders = [
        str(path.relative_to(SRC_ROOT))
        for path in SRC_ROOT.rglob("*.py")
        if "rglob" in path.read_text(encoding="utf-8") and path.name != "io_utils.py"
        and path.name != "probe.py" and path.name != "build_graph.py"
        and path.name != "manifest.py"  # manifest.py legitimately hashes artifact files via rglob
    ]
    assert not offenders, f"ad-hoc rglob artefact lookup in {offenders}; use io_utils.resolve_artifact"


def test_require_inputs_reports_missing_with_producer(tmp_path, monkeypatch):
    from src import config, io_utils

    monkeypatch.setattr(config, "ARTIFACT_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError) as exc:
        io_utils.require_inputs({"processed/nodes.parquet": "02_build_graph"}, stage="03")
    message = str(exc.value)
    assert "missing required upstream artefact" in message
    assert "02_build_graph" in message, "must name the producing notebook"
    assert "nodes.parquet" in message


def test_require_inputs_passes_when_present(tmp_path, monkeypatch):
    from src import config, io_utils

    (tmp_path / "processed").mkdir()
    (tmp_path / "processed" / "nodes.parquet").write_text("x")
    monkeypatch.setattr(config, "ARTIFACT_ROOT", tmp_path)
    io_utils.require_inputs({"processed/nodes.parquet": "02_build_graph"}, stage="03")  # no raise

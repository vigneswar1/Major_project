"""Ground-truth loading and the label policy of AGENT_INSTRUCTIONS 2.3.

Policy, stated once:

* **Positive**: ground-truth ``attack``.
* **Negative**: in the test window, no ``attack`` label and no ``contaminated`` label.
* **Excluded**: ``contaminated``.
* **Benign reference** (the cohort ``mu_c`` and ``R_c`` are fitted on): no ground-truth row, in the
  train or calibration split, and the process stops before any attack window opens.

The exact label file and its sha256 are pinned in :mod:`src.config`; loading refuses to proceed on
a different file, because silently swapping labels invalidates every number downstream.

Timestamps: the reapr CSV is EST wall clock, event timestamps are UTC.  ``GT_TZ_OFFSET_HOURS``
(5 h) is applied on load so every timestamp in the repository is UTC (PROJECT_CONTEXT.md 6.9).
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from ..io_utils import sha256_file, write_json


def download_ground_truth(path: Path | None = None, timeout: int = 180) -> Path:
    """Download the pinned label CSV unless it is already present."""
    path = Path(path or config.RAW_DIR / config.GT_FILENAME)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return path
    with urllib.request.urlopen(config.GT_URL, timeout=timeout) as response:
        path.write_bytes(response.read())
    return path


def load_ground_truth(path: Path | None = None, allow_hash_mismatch: bool = False) -> pd.DataFrame:
    """Load and normalise the label file, converting timestamps to UTC.

    Returns columns ``attack_chain, uuid, process_name, timestamp_raw, label, ts_ns`` with ``uuid``
    upper-cased and ``label`` lower-cased.
    """
    path = download_ground_truth(path)
    digest = sha256_file(path)
    if digest != config.GT_SHA256 and not allow_hash_mismatch:
        raise ValueError(
            f"ground-truth hash mismatch: got {digest}, expected {config.GT_SHA256}. "
            "Results would not be comparable to the ones already reported. Pass "
            "allow_hash_mismatch=True only for a deliberate new experiment."
        )
    gt = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column in gt.columns:
        gt[column] = gt[column].astype(str).str.strip()
    gt["uuid"] = gt["uuid"].str.upper()
    gt["label"] = gt["label"].str.lower()
    gt["timestamp_raw"] = gt["timestamp"]
    parsed = pd.to_datetime(gt["timestamp"].where(gt["timestamp"] != "unavailable"),
                            errors="coerce", utc=False)
    # reapr writes EST wall clock; shift to UTC so it matches CDM timestampNanos.
    parsed = parsed + pd.Timedelta(hours=config.GT_TZ_OFFSET_HOURS)
    gt["ts_ns"] = (parsed.astype("int64")).astype("int64")
    return gt


def label_map(gt: pd.DataFrame) -> dict[str, str]:
    return dict(zip(gt["uuid"], gt["label"]))


def chain_map(gt: pd.DataFrame) -> dict[str, str]:
    return dict(zip(gt["uuid"], gt["attack_chain"]))


def attack_windows(gt: pd.DataFrame) -> pd.DataFrame:
    """Per-campaign attack window in UTC nanoseconds, computed from the label file itself."""
    rows = []
    for chain, group in gt.groupby("attack_chain"):
        stamps = group["ts_ns"].to_numpy()
        stamps = stamps[stamps > 0]
        rows.append({
            "attack_chain": chain,
            "labels": sorted(set(group["label"])),
            "n": int(len(group)),
            "n_with_timestamp": int(len(stamps)),
            "start_ns": int(stamps.min()) if len(stamps) else None,
            "end_ns": int(stamps.max()) if len(stamps) else None,
        })
    return pd.DataFrame(rows).sort_values("start_ns", na_position="last").reset_index(drop=True)


def assign_labels(uuids, label_by_uuid: dict[str, str],
                  chain_by_uuid: dict[str, str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Map node uuids to the three-way label and to their attack chain."""
    uuids = np.asarray(uuids, dtype=object)
    labels = np.array([label_by_uuid.get(str(u).upper(), "") for u in uuids], dtype=object)
    chains = np.array(
        [(chain_by_uuid or {}).get(str(u).upper(), "") for u in uuids], dtype=object
    )
    return labels, chains


def is_positive(labels) -> np.ndarray:
    return np.asarray(labels, dtype=object) == config.LABEL_ATTACK


def is_excluded(labels) -> np.ndarray:
    return np.asarray(labels, dtype=object) == config.LABEL_CONTAMINATED


def test_cohort(labels, splits) -> np.ndarray:
    """Rows eligible for detection scoring: positives plus clean negatives in the test split."""
    labels = np.asarray(labels, dtype=object)
    splits = np.asarray(splits, dtype=object)
    in_test = splits == "test"
    attack = labels == config.LABEL_ATTACK
    clean_negative = (labels == "") | (labels == "unknown")
    return in_test & (attack | (clean_negative & ~is_excluded(labels)))


def benign_reference_mask(labels, splits, last_ts, attack_start_ns: int) -> np.ndarray:
    """The trusted-benign cohort used to fit ``mu_c``/``R_c``/covariances."""
    labels = np.asarray(labels, dtype=object)
    splits = np.asarray(splits, dtype=object)
    last_ts = np.asarray(last_ts, dtype=np.int64)
    unknown = (labels == "") | (labels == "unknown")
    return unknown & np.isin(splits, ["train", "cal"]) & (last_ts < attack_start_ns)


def label_summary(gt: pd.DataFrame) -> dict:
    """Composition report; printed by notebook 01 and recorded in metadata."""
    timestamps = gt["ts_ns"]
    with_ts = timestamps[timestamps > 0]
    return {
        "rows": int(len(gt)),
        "unique_uuids": int(gt["uuid"].nunique()),
        "labels": {str(k): int(v) for k, v in gt["label"].value_counts().items()},
        "chains": {str(k): int(v) for k, v in gt["attack_chain"].value_counts().items()},
        "n_missing_timestamp": int((gt["timestamp_raw"] == "unavailable").sum()),
        "ts_utc_min": pd.Timestamp(int(with_ts.min())).isoformat() if len(with_ts) else None,
        "ts_utc_max": pd.Timestamp(int(with_ts.max())).isoformat() if len(with_ts) else None,
        "attack_process_names": {
            str(k): int(v) for k, v in
            gt.loc[gt["label"] == config.LABEL_ATTACK, "process_name"].value_counts().head(15).items()
        },
        "contaminated_process_names": {
            str(k): int(v) for k, v in
            gt.loc[gt["label"] == config.LABEL_CONTAMINATED, "process_name"].value_counts().head(15).items()
        },
        "tz_offset_hours_applied": config.GT_TZ_OFFSET_HOURS,
        "hash": config.GT_SHA256,
    }


def save_label_summary(gt: pd.DataFrame, path: Path | None = None) -> Path:
    path = Path(path or config.METADATA_DIR / "label_summary.json")
    write_json(path, label_summary(gt))
    return path

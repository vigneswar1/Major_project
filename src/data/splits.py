"""Chronological split assignment (AGENT_INSTRUCTIONS 2.2).

Strictly ``train < calibration < test`` in wall-clock time, with the boundaries fixed in
:mod:`src.config`.  Nothing here may be tuned to improve a metric; ``tests/test_config.py`` asserts
the ordering and ``assign_splits`` refuses to run if the boundaries are not monotone.
"""
from __future__ import annotations

import numpy as np

from .. import config


def validate_windows(windows: dict[str, dict[str, int]] | None = None) -> None:
    """Raise unless every period is ordered start < train_end < cal_end < end."""
    windows = windows or config.split_window_ns()
    problems = []
    for period, bounds in windows.items():
        ordered = [bounds["start"], bounds["train_end"], bounds["cal_end"], bounds["end"]]
        if not all(a < b for a, b in zip(ordered[:-1], ordered[1:])):
            problems.append(f"{period}: {bounds}")
    if problems:
        raise ValueError("split boundaries are not strictly chronological: " + "; ".join(problems))


def assign_splits(timestamps_ns) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(period_code, split_code)`` per timestamp; ``-1`` means outside every window.

    ``period_code`` indexes :data:`config.SPLIT_WINDOWS` in insertion order (0 = P1, 1 = P2);
    ``split_code`` is 0 train, 1 cal, 2 test.
    """
    validate_windows()
    ts = np.asarray(timestamps_ns, dtype=np.int64)
    period = np.full(ts.shape, -1, dtype=np.int8)
    split = np.full(ts.shape, -1, dtype=np.int8)
    for code, bounds in enumerate(config.split_window_ns().values()):
        inside = (ts >= bounds["start"]) & (ts <= bounds["end"])
        period[inside] = code
        split[inside & (ts < bounds["train_end"])] = config.SPLIT_CODES["train"]
        split[inside & (ts >= bounds["train_end"]) & (ts < bounds["cal_end"])] = config.SPLIT_CODES["cal"]
        split[inside & (ts >= bounds["cal_end"])] = config.SPLIT_CODES["test"]
    return period, split


def split_names(codes) -> np.ndarray:
    lookup = {code: name for name, code in config.SPLIT_CODES.items()}
    return np.array([lookup.get(int(c), "") if int(c) >= 0 else "" for c in np.asarray(codes)],
                    dtype=object)


def period_names(codes) -> np.ndarray:
    names = list(config.SPLIT_WINDOWS)
    return np.array([names[int(c)] if int(c) >= 0 else "" for c in np.asarray(codes)], dtype=object)


def observation_key(split_code, period_code) -> np.ndarray:
    """Canonical composite key for a (process, period, split) observation."""
    return np.asarray(period_code, dtype=np.int64) * 10 + np.asarray(split_code, dtype=np.int64)

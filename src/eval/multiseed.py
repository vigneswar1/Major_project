"""Multi-seed aggregation and transparent score dumps (AGENT_INSTRUCTIONS M7, STRICT 3 and 6).

Every headline number is reported as mean +/- std across seeds 42, 7, 123 together with min/max,
and the per-node scores that produced it are written to ``results/`` so any number can be recomputed
without re-running the pipeline.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import config, io_utils
from . import metrics

AGGREGATE_COLUMNS = ("precision", "recall", "f1", "fpr", "roc_auc", "pr_auc")


def aggregate_reports(reports: list[dict], by: str = "variant") -> pd.DataFrame:
    """Mean / std / min / max of every metric across seeds, grouped by variant."""
    frame = pd.DataFrame(reports)
    if frame.empty:
        return frame
    rows = []
    for key, group in frame.groupby(by):
        row = {by: key, "n_seeds": int(group["seed"].nunique()) if "seed" in group else len(group)}
        for column in AGGREGATE_COLUMNS:
            if column in group:
                row.update({f"{column}_{k}": v
                            for k, v in metrics.mean_std(group[column].to_numpy()).items()})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(by).reset_index(drop=True)


def save_scores(seed: int, scores, labels, identities, uuids=None, split="test",
                detector="ball", results_dir=None) -> Path:
    """Persist one seed's per-node scores with the config hash (STRICT item 6)."""
    directory = Path(results_dir or config.RESULTS_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({
        "uuid": np.asarray(uuids if uuids is not None else np.arange(len(scores))),
        "identity": np.asarray(identities, dtype=object),
        "split": split,
        "label": np.asarray(labels).astype(int),
        "score": np.asarray(scores, dtype=np.float64),
    })
    frame["seed"] = int(seed)
    frame["detector"] = detector
    frame["config_hash"] = config.config_hash()
    path = directory / f"scores_{detector}_seed{seed}_{split}.csv"
    frame.to_csv(path, index=False)
    io_utils.mirror_to_repo(path)
    return path


def load_scores(path) -> pd.DataFrame:
    return pd.read_csv(path)


def cross_seed_agreement(score_frames: list[pd.DataFrame], key: str = "uuid") -> dict:
    """Spearman correlation of scores across seeds - how much a result depends on the seed."""
    if len(score_frames) < 2:
        return {"n_pairs": 0, "mean_spearman": float("nan"), "min_spearman": float("nan")}
    merged = score_frames[0][[key, "score"]].rename(columns={"score": "s0"})
    for i, frame in enumerate(score_frames[1:], start=1):
        merged = merged.merge(frame[[key, "score"]].rename(columns={"score": f"s{i}"}), on=key)
    columns = [c for c in merged.columns if c != key]
    values = []
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            a = merged[columns[i]].to_numpy()
            b = merged[columns[j]].to_numpy()
            if np.std(a) == 0 or np.std(b) == 0:
                continue
            ra = metrics.average_ranks(a)
            rb = metrics.average_ranks(b)
            values.append(float(np.corrcoef(ra, rb)[0, 1]))
    return {"n_pairs": len(values),
            "mean_spearman": float(np.mean(values)) if values else float("nan"),
            "min_spearman": float(np.min(values)) if values else float("nan")}


def write_aggregate(reports: list[dict], name: str = "multiseed_aggregate",
                    by: str = "variant") -> tuple[pd.DataFrame, Path]:
    frame = aggregate_reports(reports, by=by)
    path = config.RESULTS_DIR / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    io_utils.mirror_to_repo(path)
    return frame, path

"""Turn the provenance graph into the unit of analysis: a (process, period, split) observation.

This is the bridge between Stage 2 and everything downstream, and it is where the label policy,
the chronological split, the identity normalisation and the benign-reference cohort all meet.
Getting it in one place is what makes GATE 1 debuggable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..io_utils import embedding_columns
from . import labels as labels_module
from . import splits as splits_module
from .identity import identity_array

OBSERVATION_COLUMNS = (
    "uuid", "node_id", "identity", "period", "period_name", "split", "split_name",
    "label", "attack_chain", "n_events", "first_ts", "last_ts", "benign_reference",
)


def load_nodes(path) -> pd.DataFrame:
    from ..io_utils import read_parquet_pandas

    return read_parquet_pandas(path, ["node_id", "uuid", "node_type", "exec_id", "pid", "ppid",
                                      "first_ts", "last_ts", "event_count", "name"])


def build_observations(nodes: pd.DataFrame, edges_subject, edges_ts,
                       exec_names: dict[int, str], gt: pd.DataFrame) -> pd.DataFrame:
    """One row per (process, period, split) with at least ``MIN_OBSERVATION_EVENTS`` events."""
    period, split = splits_module.assign_splits(edges_ts)
    subject = np.asarray(edges_subject)
    valid = (period >= 0) & (subject >= 0)

    key = (subject[valid].astype(np.int64) * 100
           + period[valid].astype(np.int64) * 10
           + split[valid].astype(np.int64))
    uniques, counts = np.unique(key, return_counts=True)
    node_id = (uniques // 100).astype(np.int32)
    obs_period = ((uniques // 10) % 10).astype(np.int8)
    obs_split = (uniques % 10).astype(np.int8)

    meta = nodes.set_index("node_id")
    frame = pd.DataFrame({
        "node_id": node_id, "period": obs_period, "split": obs_split, "n_events": counts,
    })
    for column in ("uuid", "exec_id", "first_ts", "last_ts", "name"):
        frame[column] = frame["node_id"].map(meta[column])
    frame = frame.dropna(subset=["uuid"]).reset_index(drop=True)

    # identity: exec name where known, else the process name from the graph
    exec_lookup = frame["exec_id"].map(lambda e: exec_names.get(int(e)) if e >= 0 else None)
    frame["identity"] = identity_array(exec_lookup.fillna(frame["name"].fillna("")))

    frame["period_name"] = splits_module.period_names(frame["period"].to_numpy())
    frame["split_name"] = splits_module.split_names(frame["split"].to_numpy())

    label_by_uuid = labels_module.label_map(gt)
    chain_by_uuid = labels_module.chain_map(gt)
    frame["label"], frame["attack_chain"] = labels_module.assign_labels(
        frame["uuid"].to_numpy(), label_by_uuid, chain_by_uuid
    )

    # benign reference cohort: unlabeled observations in train/cal splits whose
    # last timestamp precedes the earliest attack start of their own period.
    starts = config.attack_start_ns_by_period()
    start_per_obs = frame["period_name"].map(starts).fillna(np.iinfo(np.int64).max).astype("int64")
    last_ts = frame["last_ts"].fillna(0).to_numpy().astype("int64")
    labels_arr = frame["label"].to_numpy()
    splits_arr = frame["split_name"].to_numpy()
    unknown = (labels_arr == "") | (labels_arr == "unknown")
    frame["benign_reference"] = (
        unknown & np.isin(splits_arr, ["train", "cal"]) & (last_ts < start_per_obs.to_numpy())
    )

    frame = frame[frame["n_events"] >= config.MIN_OBSERVATION_EVENTS].reset_index(drop=True)
    return frame[list(OBSERVATION_COLUMNS)]


def observation_cohorts(observations: pd.DataFrame) -> dict:
    """The three cohorts every figure is computed over, plus their counts."""
    reference = observations["benign_reference"].to_numpy(bool)
    test = labels_module.test_cohort(observations["label"].to_numpy(),
                                     observations["split_name"].to_numpy())
    positive = labels_module.is_positive(observations["label"].to_numpy()) & test
    negative = test & ~positive
    return {
        "reference": reference,
        "test": test,
        "positive": positive,
        "negative": negative,
        "counts": {
            "observations": int(len(observations)),
            "reference": int(reference.sum()),
            "test": int(test.sum()),
            "positive": int(positive.sum()),
            "negative": int(negative.sum()),
            "excluded_contaminated": int(
                labels_module.is_excluded(observations["label"].to_numpy()).sum()),
            "identities_total": int(observations["identity"].nunique()),
            "identities_reference": int(observations.loc[reference, "identity"].nunique()),
        },
    }


def build_embedding_table(observations: pd.DataFrame, z: np.ndarray) -> pd.DataFrame:
    """Attach ``z00..z31`` to the observation table in the canonical column order (M2)."""
    z = np.asarray(z, dtype=np.float32)
    if len(z) != len(observations):
        raise ValueError(f"embeddings {len(z)} != observations {len(observations)}")
    frame = observations.copy()
    for i, column in enumerate(embedding_columns(z.shape[1])):
        frame[column] = z[:, i]
    return frame


def embedding_matrix(frame: pd.DataFrame, dim: int = config.EMB_DIM) -> np.ndarray:
    return frame[embedding_columns(dim)].to_numpy(dtype=np.float64)

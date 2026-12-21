"""Final observation embedding ``z = normalize(h0 + h2[node])`` (first attempt's Stage 3, cell 7).

Also owns node features.  The first attempt built ``feat`` in two passes over the same count array
(process ``h0`` means, then all-edge object means divided by the shared counter), which has no
single defensible definition of "node feature".  Here the two contributions are separated
explicitly so the paper can state what a node feature is:

* process node: mean ``h0`` over its observations, L2-normalised;
* object node: mean token vector over the edges where it is the object, L2-normalised;
* a node that is both adds the two normalised parts and re-normalises;
* a node with neither is a zero vector (counted and reported).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..io_utils import embedding_columns


def node_features(n_nodes: int, h0: np.ndarray, h0_node_ids,
                  object_ids, token_id_values, token_vectors: np.ndarray) -> dict:
    """Build the process part, the object part, and their sum.

    ``h0`` is one row per sequence group (not per observation); ``h0_node_ids``
    gives the node_id for each h0 row so the process part can be scattered
    without requiring h0 to be aligned with the observations table.
    """
    dim = token_vectors.shape[1]
    h0_node_ids = np.asarray(h0_node_ids, dtype=np.int64)
    process_sum = np.zeros((n_nodes, dim), dtype=np.float64)
    process_cnt = np.zeros(n_nodes, dtype=np.int64)
    np.add.at(process_sum, h0_node_ids, h0)
    np.add.at(process_cnt, h0_node_ids, 1)

    object_sum = np.zeros((n_nodes, dim), dtype=np.float64)
    object_cnt = np.zeros(n_nodes, dtype=np.int64)
    objects = np.asarray(object_ids, dtype=np.int64)
    tokens = np.asarray(token_id_values, dtype=np.int64)
    valid = (objects >= 0) & (objects < n_nodes)
    np.add.at(object_sum, objects[valid], token_vectors[tokens[valid]].astype(np.float64))
    np.add.at(object_cnt, objects[valid], 1)

    def _mean(total, count):
        mean = np.zeros_like(total)
        has = count > 0
        mean[has] = total[has] / count[has, None]
        norm = np.linalg.norm(mean, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        return (mean / norm).astype(np.float32)

    process_part = _mean(process_sum, process_cnt)
    object_part = _mean(object_sum, object_cnt)
    combined = process_part + object_part
    norm = np.linalg.norm(combined, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    features = (combined / norm).astype(np.float32)

    return {
        "features": features,
        "process_part": process_part,
        "object_part": object_part,
        "n_with_process": int((process_cnt > 0).sum()),
        "n_with_object": int((object_cnt > 0).sum()),
        "n_zero": int(((process_cnt == 0) & (object_cnt == 0)).sum()),
    }


def finalize(h0: np.ndarray, h2: np.ndarray) -> np.ndarray:
    """The single definition of the final embedding: ``normalize(h0 + normalize(h2))``.

    The first attempt's ``forward()`` returned ``F.normalize(h2)`` and then added ``h0`` and
    re-normalised, so the GNN part enters the sum with unit length.  Keeping that exact recipe in
    one function is what lets the attack's local re-embedding be checked against the model.
    """
    h0 = np.asarray(h0, dtype=np.float64)
    h2 = np.asarray(h2, dtype=np.float64)
    h2_norm = np.linalg.norm(h2, axis=-1, keepdims=True)
    h2_norm = np.where(h2_norm == 0, 1.0, h2_norm)
    z = h0 + h2 / h2_norm
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    norm = np.where(norm == 0, 1.0, norm)
    return (z / norm)


def combine(h0: np.ndarray, h2: np.ndarray, node_ids) -> np.ndarray:
    """``z = finalize(h0, h2[node])`` for each observation."""
    h0 = np.asarray(h0, dtype=np.float64)
    return finalize(h0, np.asarray(h2, dtype=np.float64)[np.asarray(node_ids, dtype=np.int64)]
                    ).astype(np.float32)


def embedding_frame(observations: pd.DataFrame, z: np.ndarray) -> pd.DataFrame:
    """The canonical embedding table: one row per observation, ``z00..z31`` appended."""
    frame = observations.copy()
    z = np.asarray(z, dtype=np.float32)
    for i, column in enumerate(embedding_columns(z.shape[1])):
        frame[column] = z[:, i]
    return frame


def verify_embedding_frame(frame: pd.DataFrame) -> None:
    """M2 acceptance: every required column present and no NaN embeddings."""
    required = {"node_id", "uuid", "identity", "period", "split", "split_name", "label",
                "n_events", *embedding_columns()}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"embedding table missing columns: {sorted(missing)}")
    values = frame[embedding_columns()].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("embedding table contains non-finite values")

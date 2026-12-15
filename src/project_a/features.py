"""Stage 2: extract identity-relation features for every process observation (Project A).

The relation information is derived from the **same** provenance events the GNN consumes, but it
targets the *destination context* the GNN token does not see: which object categories an identity
touches, how diverse/novel they are, the operation transitions, and the inter-event timing.  All
features are computed per **process observation** - the same ``(node_id, period, split)`` unit the
existing HIWS detector scores - so the final relation score is comparable to the embedding score
row-for-row.  No ground-truth label ever enters a feature.

The output is intentionally split into:

* ``features``          - one row per observation, numeric features (median/MAD-ready);
* ``relation_type_counts``    - (obs_idx, identity, relation_type, count);
* ``dest_category_counts``    - (obs_idx, identity, dest_category, count);
* ``transition_counts``       - (obs_idx, identity, transition, count).

The categorical counts feed the smoothed-probability profiles and the categorical-surprise score;
the numeric features feed the numerical-deviation score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..data import splits as splits_module

#: Numeric feature columns produced for every observation.
NUMERIC_FEATURES = (
    "unique_destinations",
    "dest_entropy",
    "median_inter_event_gap",
    "p90_inter_event_gap",
    "n_distinct_relations",
    "n_distinct_transitions",
    "net_endpoint_count",
    "net_endpoint_entropy",
)


def relation_type_of(syscall_name: str) -> str:
    """Map a CDM18 syscall name to one of :data:`config.PA_RELATION_TYPES`.

    Matching is case-insensitive substring against :data:`config.PA_RELATION_SYSCALL_MAP`, checked
    in the declared order so the coarsest/most-specific mapping wins.  Unmatched names map to
    ``OTHER``.
    """
    if not isinstance(syscall_name, str) or not syscall_name:
        return "OTHER"
    upper = syscall_name.upper()
    for relation_type, fragments in config.PA_RELATION_SYSCALL_MAP.items():
        if any(fragment in upper for fragment in fragments):
            return relation_type
    return "OTHER"


def dest_category_of(node_type_code: int) -> str:
    """Map a node-type code to a coarse destination category."""
    return config.PA_DEST_CATEGORY_BY_NODE_TYPE.get(int(node_type_code), "other")


def _entropy(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log(p)).sum())


def _interevent_gaps(timestamps_sorted: np.ndarray) -> tuple[float, float]:
    """Median and p90 of the successive inter-event gaps, capped by the config limit."""
    if timestamps_sorted.size < 2:
        return 0.0, 0.0
    gaps = np.diff(timestamps_sorted)
    gaps = np.clip(gaps, 0, config.PA_INTEREVENT_GAP_CAP_NS)
    if gaps.size == 0:
        return 0.0, 0.0
    return float(np.median(gaps)), float(np.quantile(gaps, 0.90))


def extract_relation_features(edges: pd.DataFrame, node_types: np.ndarray,
                              event_names: dict[int, str], observations: pd.DataFrame
                              ) -> dict:
    """Build the per-observation relation feature table from the provenance edges.

    Parameters
    ----------
    edges : DataFrame with ``ts, subj, obj1, obj2, etype`` (and optional ``syscall_id``).  If
        ``syscall_id`` is present it is used to look up the syscall name; otherwise ``etype`` is
        looked up in ``event_names``.
    node_types : array of node-type codes indexed by node id.
    event_names : mapping ``etype_id -> syscall name``.
    observations : the observation table (``node_id, identity, period, split``); the returned
        tables are aligned to its row order (``obs_idx``).
    """
    if edges is None or len(edges) == 0:
        return _empty_output(observations)

    ts = edges["ts"].to_numpy(dtype=np.int64)
    subj = edges["subj"].to_numpy(dtype=np.int64)
    obj1 = edges["obj1"].to_numpy(dtype=np.int64)
    etype = edges["etype"].to_numpy(dtype=np.int64)

    # --- assign chronological splits to every edge --------------------------------------
    period, split = splits_module.assign_splits(ts)
    valid = (subj >= 0) & (period >= 0) & (split >= 0)

    # --- relation type + destination category per edge -----------------------------------
    if "syscall_id" in edges.columns:
        sys_ids = edges["syscall_id"].to_numpy()
        # syscall_id is a dictionary index into the syscall-name table, not an etype id; fall back
        # to event_names when the lookup is unavailable.
        names = np.array([event_names.get(int(e), "") for e in etype], dtype=object)
    else:
        names = np.array([event_names.get(int(e), "") for e in etype], dtype=object)
    rel_types = np.array([relation_type_of(n) for n in names], dtype=object)

    node_types = np.asarray(node_types)
    valid_obj = (obj1 >= 0) & (obj1 < len(node_types))
    obj_cat = np.array([dest_category_of(node_types[o]) if o else "other" for o in obj1],
                       dtype=object)

    # --- group edges into observations: (subj, period, split) --------------------------
    key = (subj * 1000 + period * 10 + split)
    order = np.lexsort((ts, split, period, subj))
    subj_o, per_o, split_o, ts_o = subj[order], period[order], split[order], ts[order]
    rel_o, cat_o, key_o = rel_types[order], obj_cat[order], key[order]
    valid_o = valid[order]

    obs_ids = observations["node_id"].to_numpy(dtype=np.int64)
    obs_period = observations["period"].to_numpy(dtype=np.int64)
    obs_split = observations["split"].to_numpy(dtype=np.int64)
    obs_keys = obs_ids * 1000 + obs_period * 10 + obs_split
    obs_identity = observations["identity"].to_numpy(dtype=object)

    # map each observation key to its row index
    key_to_row: dict[int, int] = {}
    for row, k in enumerate(obs_keys):
        key_to_row.setdefault(int(k), row)

    features = np.zeros((len(observations), len(NUMERIC_FEATURES)), dtype=np.float64)
    rel_rows: list[tuple[int, str, str, int]] = []
    cat_rows: list[tuple[int, str, str, int]] = []
    trans_rows: list[tuple[int, str, str, int]] = []

    # iterate over contiguous observation groups in the sorted order
    new_group = np.ones(len(subj_o), dtype=bool)
    if len(subj_o) > 1:
        new_group[1:] = (subj_o[1:] != subj_o[:-1]) | (per_o[1:] != per_o[:-1]) \
            | (split_o[1:] != split_o[:-1])
    starts = np.flatnonzero(new_group)
    ends = np.r_[starts[1:], len(subj_o)]

    for a, b in zip(starts, ends):
        row = key_to_row.get(int(key_o[a]), -1)
        if row < 0:
            continue  # an edge group with no matching observation row (e.g. < MIN_OBSERVATION_EVENTS)
        group_ts = ts_o[a:b]
        group_rel = rel_o[a:b]
        group_cat = cat_o[a:b]
        gv = valid_o[a:b]

        # sort by time for gaps + transitions (within the already-time-sorted order this is stable)
        gidx = np.flatnonzero(gv)
        if gidx.size == 0:
            continue
        g_ts = group_ts[gidx]
        g_rel = group_rel[gidx]
        g_cat = group_cat[gidx]

        identity = str(obs_identity[row])

        # --- categorical counts -------------------------------------------------------
        for rel in config.PA_RELATION_TYPES:
            cnt = int(np.sum(g_rel == rel))
            if cnt:
                rel_rows.append((row, identity, rel, cnt))
        for cat in config.PA_DEST_CATEGORIES:
            cnt = int(np.sum(g_cat == cat))
            if cnt:
                cat_rows.append((row, identity, cat, cnt))

        # --- transitions (successive operations) ---------------------------------------
        # a transition is an ordered pair of consecutive relation types
        if g_rel.size >= 2:
            for i in range(g_rel.size - 1):
                trans_rows.append((row, identity, f"{g_rel[i]}>{g_rel[i + 1]}", 1))

        # --- numeric features ---------------------------------------------------------
        unique_dest = int(np.unique(obj1[order][a:b][valid_o[a:b]]).size) if valid_o[a:b].any() else 0
        dest_cat_counts = np.array([int(np.sum(g_cat == c)) for c in config.PA_DEST_CATEGORIES],
                                   dtype=np.float64)
        median_gap, p90_gap = _interevent_gaps(g_ts)
        n_distinct_rel = int(np.unique(g_rel).size)
        # distinct transitions
        if g_rel.size >= 2:
            trans_set = {f"{g_rel[i]}>{g_rel[i + 1]}" for i in range(g_rel.size - 1)}
            n_distinct_trans = len(trans_set)
        else:
            n_distinct_trans = 0

        # network endpoint diversity: distinct netflow destination categories among CONNECT events
        connect_mask = g_rel == "CONNECT"
        if connect_mask.any():
            net_cats = np.unique(g_cat[connect_mask])
            net_endpoint_count = int(net_cats.size)
            net_endpoint_entropy = _entropy(np.array(
                [int(np.sum(g_cat[connect_mask] == c)) for c in net_cats], dtype=np.float64))
        else:
            net_endpoint_count = 0
            net_endpoint_entropy = 0.0

        values = [
            unique_dest,
            _entropy(dest_cat_counts),
            median_gap,
            p90_gap,
            n_distinct_rel,
            n_distinct_trans,
            net_endpoint_count,
            net_endpoint_entropy,
        ]
        for j, value in enumerate(values):
            features[row, j] = value

    feature_frame = pd.DataFrame(features, columns=list(NUMERIC_FEATURES), index=observations.index)
    rel_frame = pd.DataFrame(rel_rows, columns=["obs_idx", "identity", "relation_type", "count"])
    cat_frame = pd.DataFrame(cat_rows, columns=["obs_idx", "identity", "dest_category", "count"])
    trans_frame = pd.DataFrame(trans_rows, columns=["obs_idx", "identity", "transition", "count"])
    return {
        "features": feature_frame,
        "relation_type_counts": rel_frame,
        "dest_category_counts": cat_frame,
        "transition_counts": trans_frame,
    }


def _empty_output(observations: pd.DataFrame) -> dict:
    empty_features = pd.DataFrame(np.zeros((len(observations), len(NUMERIC_FEATURES))),
                                  columns=list(NUMERIC_FEATURES), index=observations.index)
    return {
        "features": empty_features,
        "relation_type_counts": pd.DataFrame(columns=["obs_idx", "identity", "relation_type", "count"]),
        "dest_category_counts": pd.DataFrame(columns=["obs_idx", "identity", "dest_category", "count"]),
        "transition_counts": pd.DataFrame(columns=["obs_idx", "identity", "transition", "count"]),
    }

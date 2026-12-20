"""Stage 2: extract identity-relation features for every process observation (Project A).

The relation information is derived from the **same** provenance events the GNN consumes, but it
targets the *destination context* the GNN token does not see: which object categories an identity
touches, how diverse/novel they are, the operation transitions, and the inter-event timing.  All
features are computed per **process observation** - the same ``(node_id, period, split)`` unit the
existing HIWS detector scores - so the final relation score is comparable to the embedding score
row-for-row.  No ground-truth label ever enters a feature.

The output is intentionally split into:

* ``features``              - one row per observation, numeric features (median/MAD-ready);
* ``relation_dest_counts``  - (obs_idx, identity, relation_type, dest_category, count).  Each
    row represents an **actual** relation–destination pair found in the provenance graph.  There
    is no Cartesian product between relation types and destination categories (Phase 1 fix).
* ``relation_type_counts``  - (obs_idx, identity, relation_type, count).  Derived from the joint
    table by summing over destination categories; kept for backward compatibility.
* ``dest_category_counts``  - (obs_idx, identity, dest_category, count).  Derived from the joint
    table by summing over relation types; kept for backward compatibility.
* ``transition_counts``     - (obs_idx, identity, transition, count).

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

#: Explicit syscall-name → relation-type mapping (Phase 1 fix).
#: Replaces the ambiguous substring-based approach where e.g. "READV" or "PREAD" could match
#: both READ and RECV depending on the fragment order.  Each known syscall name is mapped to
#: exactly one relation type.  Unmatched names fall through to the substring fallback, then OTHER.
_EXPLICIT_SYSCALL_MAP: dict[str, str] = {
    # READ
    "READ": "READ", "OPEN": "READ", "OPENAT": "READ", "LOAD": "READ", "MMAP": "READ",
    "MMAP2": "READ", "ACCESS": "READ", "FSTAT": "READ", "LSTAT": "READ", "STAT": "READ",
    "STATX": "READ", "NEWFSSTAT": "READ", "GETDENTS": "READ", "GETDENTS64": "READ",
    "PREAD": "READ", "PREAD64": "READ", "READV": "READ", "READV64": "READ",
    # WRITE
    "WRITE": "WRITE", "WRITEV": "WRITE", "WRITEV64": "WRITE", "CLOSE": "WRITE",
    "CLOSE_RANGE": "WRITE", "UNLINK": "WRITE", "UNLINKAT": "WRITE", "RENAME": "WRITE",
    "RENAMEAT": "WRITE", "RENAMEAT2": "WRITE", "TRUNCATE": "WRITE", "FTRUNCATE": "WRITE",
    "FCHMOD": "WRITE", "FCHMODAT": "WRITE", "CHMOD": "WRITE", "FCHOWNAT": "WRITE",
    "MKDIR": "WRITE", "MKDIRAT": "WRITE", "RMDIR": "WRITE", "LINK": "WRITE",
    "LINKAT": "WRITE", "SYMLINK": "WRITE", "SYMLINKAT": "WRITE", "PWRITE": "WRITE",
    # EXECUTE
    "EXECVE": "EXECUTE", "EXECVEAT": "EXECUTE", "EXEC": "EXECUTE", "EXECUTE": "EXECUTE",
    "CLONE": "EXECUTE", "CLONE2": "EXECUTE", "FORK": "FORK", "FORK1": "FORK",
    "VFORK": "FORK",
    # CONNECT
    "CONNECT": "CONNECT", "ACCEPT": "CONNECT", "ACCEPT4": "CONNECT", "BIND": "CONNECT",
    "LISTEN": "CONNECT", "GETsockname": "CONNECT", "GETPEERNAME": "CONNECT",
    "SHUTDOWN": "CONNECT", "SOCKET": "CONNECT",
    # SEND
    "SEND": "SEND", "SENDTO": "SEND", "SENDMM": "SEND", "SENDMM2": "SEND",
    "SENDFILE": "SEND", "SENDPAGE": "SEND", "SENDMSG": "SEND",
    # RECV
    "RECV": "RECV", "RECVFROM": "RECV", "RECVMM": "RECV", "RECVMM2": "RECV",
    "RECVMSG": "RECV", "RECVFROM64": "RECV",
    # EXIT
    "EXIT": "EXIT", "EXIT_GROUP": "EXIT", "KILL": "EXIT", "TERMINATE": "EXIT",
    "KILLPG": "EXIT",
}


def relation_type_of(syscall_name: str) -> str:
    """Map a CDM18 syscall name to one of :data:`config.PA_RELATION_TYPES`.

    Uses an **explicit** syscall-name → relation-type mapping first (Phase 1 fix).  This avoids
    the ambiguity of substring matching, where e.g. ``READV`` could match both READ (via the
    ``READ`` fragment) and RECV (via the ``READV`` fragment) depending on iteration order.

    If the name is not in the explicit map, falls back to case-insensitive substring matching
    against :data:`config.PA_RELATION_SYSCALL_MAP` (checked in declared order), then ``OTHER``.
    """
    if not isinstance(syscall_name, str) or not syscall_name:
        return "OTHER"
    # 1. Exact match against the explicit map (case-insensitive)
    upper = syscall_name.upper()
    if upper in _EXPLICIT_SYSCALL_MAP:
        return _EXPLICIT_SYSCALL_MAP[upper]
    # 2. Substring fallback (coarser, only for names not in the explicit map)
    for relation_type, fragments in config.PA_RELATION_SYSCALL_MAP.items():
        if any(fragment in upper for fragment in fragments):
            return relation_type
    return "OTHER"


def dest_category_of(node_type_code: int) -> str:
    """Map a node-type code to a coarse destination category."""
    return config.PA_DEST_CATEGORY_BY_NODE_TYPE.get(int(node_type_code), "other")


def dest_context_of(node_name: str, node_type_code: int) -> str | None:
    """Derive a finer destination context from the node name where the data supports it.

    For file nodes, returns a normalised path family (e.g. ``/etc``, ``/var/www``, ``/tmp``,
    ``/usr``, ``/proc``, ``/sys``, ``/dev``, ``/home``, ``/root``, ``/opt``, or ``file:other``).
    For network nodes, returns a service category derived from the node name.
    Returns ``None`` when the node name is missing or no useful context can be derived.
    """
    if not isinstance(node_name, str) or not node_name:
        return None
    cat = dest_category_of(node_type_code)
    if cat == "file":
        # normalise the path: take the first two components
        parts = node_name.strip().split("/")
        if len(parts) >= 2:
            top = parts[1]
            if len(parts) >= 3:
                return f"/{top}/{parts[2]}"
            return f"/{top}"
        return "file:other"
    if cat == "net":
        # network service category from the node name (e.g. IP:port, hostname)
        name = node_name.strip()
        if ":" in name:
            return f"net:{name.rsplit(':', 1)[-1]}"
        return f"net:{name}"
    if cat == "proc":
        return f"proc:{node_name.strip()}"
    return None


def _entropy(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log(p)).sum())


def _interevent_gaps(timestamps_sorted: np.ndarray) -> tuple[float, float]:
    """Median and p90 of the successive inter-event gaps, in **seconds** (Phase 3 fix).

    Converts nanosecond gaps to seconds and applies ``log(1 + g_seconds)`` so a single huge
    gap cannot dominate the temporal feature.  The raw values are returned separately so the
    caller can decide which representation to use.
    """
    if timestamps_sorted.size < 2:
        return 0.0, 0.0
    gaps_ns = np.diff(timestamps_sorted)
    gaps_ns = np.clip(gaps_ns, 0, config.PA_INTEREVENT_GAP_CAP_NS)
    if gaps_ns.size == 0:
        return 0.0, 0.0
    gaps_s = gaps_ns / 1e9
    # log(1 + g_seconds) compresses the heavy tail
    gaps_log = np.log1p(gaps_s)
    return float(np.median(gaps_log)), float(np.quantile(gaps_log, 0.90))


def extract_relation_features(edges: pd.DataFrame, node_types: np.ndarray,
                              event_names: dict[int, str], observations: pd.DataFrame,
                              node_names: np.ndarray | None = None) -> dict:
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
    node_names : optional array of node names indexed by node id, used for destination context.
        If ``None``, destination context is not produced.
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
        names = np.array([event_names.get(int(e), "") for e in etype], dtype=object)
    else:
        names = np.array([event_names.get(int(e), "") for e in etype], dtype=object)
    rel_types = np.array([relation_type_of(n) for n in names], dtype=object)

    node_types = np.asarray(node_types)
    valid_obj = (obj1 >= 0) & (obj1 < len(node_types))
    obj_cat = np.array([dest_category_of(node_types[o]) if o and valid_obj[i] else "other"
                        for i, o in enumerate(obj1)], dtype=object)

    # --- destination context (Phase 1): finer-grained context from node names -------------
    dest_ctx: list[str | None] = [None] * len(obj1)
    if node_names is not None:
        for i, o in enumerate(obj1):
            if valid_obj[i] and 0 <= o < len(node_names):
                dest_ctx[i] = dest_context_of(node_names[o], int(node_types[o]))
    # convert to object array so numpy fancy indexing works downstream
    dest_ctx_arr = np.array(dest_ctx, dtype=object)

    # --- group edges into observations: (subj, period, split) --------------------------
    key = (subj * 1000 + period * 10 + split)
    order = np.lexsort((ts, split, period, subj))
    subj_o, per_o, split_o, ts_o = subj[order], period[order], split[order], ts[order]
    rel_o, cat_o, key_o = rel_types[order], obj_cat[order], key[order]
    ctx_o = dest_ctx_arr[order]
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
    joint_rows: list[tuple[int, str, str, str, str, int]] = []
    trans_rows: list[tuple[int, str, str, int]] = []
    n_ctx_with_context = 0
    n_ctx_total = 0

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
        group_ctx = ctx_o[a:b]
        gv = valid_o[a:b]

        # sort by time for gaps + transitions (within the already-time-sorted order this is stable)
        gidx = np.flatnonzero(gv)
        if gidx.size == 0:
            continue
        g_ts = group_ts[gidx]
        g_rel = group_rel[gidx]
        g_cat = group_cat[gidx]
        g_ctx = group_ctx[gidx]

        identity = str(obs_identity[row])

        # --- joint relation–destination counts (Phase 1: no Cartesian product) -------------
        # Each row is an actual (relation_type, dest_category, dest_context) triple observed
        # in the graph. dest_context carries the finer-grained path family or service name
        # (e.g. /etc, /var/www, net:80) which is far more discriminative than the coarse
        # dest_category alone — attacks that mimic coarse categories cannot replicate
        # the exact path families or service names.
        pair_counts: dict[tuple[str, str, str], int] = {}
        for rel, cat, ctx in zip(g_rel, g_cat, g_ctx):
            ctx_str = ctx if ctx is not None else "unknown"
            pair_counts[(rel, cat, ctx_str)] = pair_counts.get((rel, cat, ctx_str), 0) + 1
        for (rel, cat, ctx_str), cnt in pair_counts.items():
            joint_rows.append((row, identity, rel, cat, ctx_str, cnt))
        # track destination context coverage
        for ctx in g_ctx:
            n_ctx_total += 1
            if ctx is not None:
                n_ctx_with_context += 1

        # --- transitions (successive operations) ---------------------------------------
        if g_rel.size >= 2:
            for i in range(g_rel.size - 1):
                trans_rows.append((row, identity, f"{g_rel[i]}>{g_rel[i + 1]}", 1))

        # --- numeric features ---------------------------------------------------------
        unique_dest = int(np.unique(obj1[order][a:b][valid_o[a:b]]).size) if valid_o[a:b].any() else 0
        # dest category counts for entropy
        dest_cat_counts = np.array([int(np.sum(g_cat == c)) for c in config.PA_DEST_CATEGORIES],
                                   dtype=np.float64)
        median_gap, p90_gap = _interevent_gaps(g_ts)
        n_distinct_rel = int(np.unique(g_rel).size)
        if g_rel.size >= 2:
            trans_set = {f"{g_rel[i]}>{g_rel[i + 1]}" for i in range(g_rel.size - 1)}
            n_distinct_trans = len(trans_set)
        else:
            n_distinct_trans = 0

        # network endpoint diversity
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
    joint_frame = pd.DataFrame(joint_rows, columns=["obs_idx", "identity", "relation_type",
                                                     "dest_category", "dest_context", "count"])
    # Backward-compatible derived tables (summed from the joint table)
    rel_frame = (joint_frame.groupby(["obs_idx", "identity", "relation_type"], as_index=False)["count"].sum()
                 if len(joint_frame) else pd.DataFrame(columns=["obs_idx", "identity", "relation_type", "count"]))
    cat_frame = (joint_frame.groupby(["obs_idx", "identity", "dest_category"], as_index=False)["count"].sum()
                 if len(joint_frame) else pd.DataFrame(columns=["obs_idx", "identity", "dest_category", "count"]))
    trans_frame = pd.DataFrame(trans_rows, columns=["obs_idx", "identity", "transition", "count"])
    return {
        "features": feature_frame,
        "relation_dest_counts": joint_frame,
        "relation_type_counts": rel_frame,
        "dest_category_counts": cat_frame,
        "transition_counts": trans_frame,
        "dest_context_stats": {"with_context": n_ctx_with_context, "total": n_ctx_total},
    }


def _empty_output(observations: pd.DataFrame) -> dict:
    empty_features = pd.DataFrame(np.zeros((len(observations), len(NUMERIC_FEATURES))),
                                  columns=list(NUMERIC_FEATURES), index=observations.index)
    return {
        "features": empty_features,
        "relation_dest_counts": pd.DataFrame(
            columns=["obs_idx", "identity", "relation_type", "dest_category", "dest_context", "count"]),
        "relation_type_counts": pd.DataFrame(columns=["obs_idx", "identity", "relation_type", "count"]),
        "dest_category_counts": pd.DataFrame(columns=["obs_idx", "identity", "dest_category", "count"]),
        "transition_counts": pd.DataFrame(columns=["obs_idx", "identity", "transition", "count"]),
        "dest_context_stats": {"with_context": 0, "total": 0},
    }

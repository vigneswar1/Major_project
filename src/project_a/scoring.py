"""Stage 4: relation anomaly scoring (Project A).

Given a new process observation and its frozen benign profile, score how unusual its relation
context is.  Four evidence components are combined:

* **numeric**       - robust deviation ``|x - m| / (1.4826*MAD + eps)`` over the numeric features;
* **categorical**   - surprise ``-log P(category | identity, relation)`` over the observation's
  destination categories, per relation type;
* **novelty**       - fraction of destination categories not seen in the benign training profile;
* **temporal**      - deviation of the inter-event-gap features.

Each component is aggregated with one of :data:`config.PA_AGGREGATIONS` (``mean`` / ``max`` /
``top_k``) - the primary ablation.  The aggregated components are then combined with the beta
weights (:data:`config.PA_BETA_*`) into the relation score.  A higher score means more anomalous.

The scorer never decides "malicious"; it measures deviation from benign behaviour.  The final
normal/suspicious decision is made by the calibrated combined score in :mod:`.detection`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from .features import NUMERIC_FEATURES


def aggregate_deviations(values: np.ndarray, method: str = "top_k",
                         top_k: int = config.PA_TOP_K) -> float:
    """Aggregate a vector of per-item deviations into one scalar.

    ``mean`` averages all items; ``max`` takes the strongest; ``top_k`` averages the ``k``
    strongest.  Empty input returns 0.0.
    """
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    if method == "mean":
        return float(values.mean())
    if method == "max":
        return float(values.max())
    if method == "top_k":
        k = int(min(top_k, values.size))
        return float(np.sort(values)[::-1][:k].mean())
    raise ValueError(f"unknown aggregation: {method}")


def _numeric_deviation(x: np.ndarray, median: dict, mad: dict) -> np.ndarray:
    out = np.zeros(len(NUMERIC_FEATURES), dtype=np.float64)
    for j, feature in enumerate(NUMERIC_FEATURES):
        m = float(median.get(feature, 0.0))
        mad_val = float(mad.get(feature, 0.0))
        denom = config.PA_MAD_SCALE * mad_val + config.PA_MAD_EPS
        out[j] = abs(float(x[j]) - m) / denom
    return out


def _categorical_surprise(pairs: list[tuple[str, str]], profile, identity: str
                          ) -> tuple[float, str, str]:
    """Mean surprise over (relation_type, category) pairs, plus the strongest pair."""
    if not pairs:
        return 0.0, "", ""
    surprises = []
    best = (-1.0, "", "")
    for relation_type, category in pairs:
        prob_map = profile.categorical_prob_for(identity, relation_type)
        p = float(prob_map.get(category, prob_map.get("other", 1e-9)))
        p = max(p, 1e-9)
        surprise = float(-np.log(p))
        surprises.append(surprise)
        if surprise > best[0]:
            best = (surprise, relation_type, category)
    return float(np.mean(surprises)), best[1], best[2]


def score_relation(features: pd.DataFrame, relation_type_counts: pd.DataFrame,
                   dest_category_counts: pd.DataFrame, profile, identities,
                   aggregation: str = "top_k") -> dict:
    """Score every observation's relation anomaly.

    Returns a dict aligned to ``features`` with ``relation_score``, ``relation_support``,
    ``unusual_relation_type``, ``unusual_destination_category`` and the four component scores.
    """
    ids = np.asarray(identities, dtype=object)
    n = len(features)
    out = {
        "relation_score": np.zeros(n, dtype=np.float64),
        "relation_support": np.empty(n, dtype=object),
        "unusual_relation_type": np.empty(n, dtype=object),
        "unusual_destination_category": np.empty(n, dtype=object),
        "s_numeric": np.zeros(n, dtype=np.float64),
        "s_categorical": np.zeros(n, dtype=np.float64),
        "s_novelty": np.zeros(n, dtype=np.float64),
        "s_temporal": np.zeros(n, dtype=np.float64),
    }
    if n == 0:
        return out

    X = features[list(NUMERIC_FEATURES)].to_numpy(dtype=np.float64)
    # training category vocabulary (for novelty): categories seen in the benign profile
    train_categories = set(profile.categorical_global_prob.keys())
    for identity_prob in profile.categorical_identity_prob.values():
        train_categories |= set(identity_prob.keys())

    # pre-index the categorical counts by obs_idx
    rel_by_obs: dict[int, list[tuple[str, str]]] = {}
    if len(relation_type_counts):
        # dest categories per observation
        cat_by_obs: dict[int, list[str]] = {}
        if len(dest_category_counts):
            for _, row in dest_category_counts.iterrows():
                cat_by_obs.setdefault(int(row["obs_idx"]), []).append(str(row["dest_category"]))
        rel_lookup = (relation_type_counts.groupby("obs_idx")["relation_type"]
                      .apply(list).to_dict()) if len(relation_type_counts) else {}
        for obs_idx, rel_list in rel_lookup.items():
            cats = cat_by_obs.get(int(obs_idx), [])
            pairs = [(r, c) for r in rel_list for c in cats]
            rel_by_obs[int(obs_idx)] = pairs

    temporal_features = ("median_inter_event_gap", "p90_inter_event_gap")

    for i in range(n):
        identity = str(ids[i])
        median, mad = profile.numeric_stats(identity)

        # numeric deviation over all features, temporal over the two gap features
        num_dev = _numeric_deviation(X[i], median, mad)
        temporal_dev = _numeric_deviation(X[i], median, mad)
        temporal_mask = np.array([f in temporal_features for f in NUMERIC_FEATURES])
        s_numeric = aggregate_deviations(num_dev, aggregation)
        s_temporal = aggregate_deviations(num_dev[temporal_mask], aggregation)

        # categorical surprise + novelty
        pairs = rel_by_obs.get(i, [])
        s_categorical, unusual_rel, unusual_cat = _categorical_surprise(pairs, profile, identity)

        cats = {c for _, c in pairs}
        if cats:
            novel = sum(1 for c in cats if c not in train_categories)
            s_novelty = novel / len(cats)
        else:
            s_novelty = 0.0

        relation_score = (config.PA_BETA_NUMERIC * s_numeric
                          + config.PA_BETA_CATEGORICAL * s_categorical
                          + config.PA_BETA_NOVELTY * s_novelty
                          + config.PA_BETA_TEMPORAL * s_temporal)

        out["relation_score"][i] = relation_score
        out["relation_support"][i] = profile.support_level(identity, pairs[0][0]) if pairs else "insufficient"
        out["unusual_relation_type"][i] = unusual_rel
        out["unusual_destination_category"][i] = unusual_cat
        out["s_numeric"][i] = s_numeric
        out["s_categorical"][i] = s_categorical
        out["s_novelty"][i] = s_novelty
        out["s_temporal"][i] = s_temporal

    return out

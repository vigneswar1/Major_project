"""Stage 3: build benign identity-relation behavioural profiles (Project A).

For each process identity we learn how it normally interacts with its environment, per relation
type, from the **benign reference** (training) observations only.  We do **not** touch the existing
sphere/ellipsoid profiles - these are separate relation profiles that live alongside them.

Continuous features use the **median** and **MAD** (robust to the heavy tails of provenance
counts).  Categorical destination categories use **smoothed** probabilities so a rare or previously
unseen category is represented without being treated as impossible.  A support fallback chain
(:data:`config.PA_MIN_RELATION_SUPPORT` -> identity -> global -> insufficient) prevents a
high-confidence profile from three observations.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config
from .features import NUMERIC_FEATURES

#: Semantic levels of the support fallback chain, in priority order.
SUPPORT_LEVELS = ("identity_relation", "identity", "global", "insufficient")


@dataclass
class RelationProfile:
    """Frozen benign identity-relation statistics.

    ``numeric_median`` / ``numeric_mad`` are ``{identity: {feature: value}}`` with a ``"__global__"``
    key holding the pooled statistics used as the identity fallback.  ``categorical_prob`` is
    ``{(identity, relation_type): {category: p}}``; ``categorical_identity_prob`` and
    ``categorical_global_prob`` are the two fallbacks.  ``transition_prob`` is ``{identity:
    {transition: p}}`` plus a ``"__global__"`` fallback.
    """

    numeric_median: dict = field(default_factory=dict)
    numeric_mad: dict = field(default_factory=dict)
    categorical_prob: dict = field(default_factory=dict)
    categorical_identity_prob: dict = field(default_factory=dict)
    categorical_global_prob: dict = field(default_factory=dict)
    #: prior P(category | relation_type) over the whole benign training set
    relation_prior: dict = field(default_factory=dict)
    transition_prob: dict = field(default_factory=dict)
    support: dict = field(default_factory=dict)
    n_identities: int = 0

    # -- lookups ------------------------------------------------------------------------
    def numeric_stats(self, identity: str) -> tuple[dict, dict]:
        """``(median, mad)`` for an identity, falling back to the global stats."""
        median = self.numeric_median.get(str(identity)) or self.numeric_median.get("__global__", {})
        mad = self.numeric_mad.get(str(identity)) or self.numeric_mad.get("__global__", {})
        return median, mad

    def categorical_prob_for(self, identity: str, relation_type: str) -> dict:
        """Smoothed ``P(category | identity, relation)`` with the support fallback chain applied."""
        key = (str(identity), str(relation_type))
        level = self.support.get(key, "insufficient")
        if level == "identity_relation":
            return self.categorical_prob.get(key, self.categorical_global_prob)
        if level == "identity":
            return self.categorical_identity_prob.get(str(identity), self.categorical_global_prob)
        return self.categorical_global_prob

    def support_level(self, identity: str, relation_type: str) -> str:
        return self.support.get((str(identity), str(relation_type)), "insufficient")


def _mad(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    med = float(np.median(values))
    return float(np.median(np.abs(values - med)))


def _smoothed_categorical(cell_counts: dict, prior: dict, n_cell: int,
                          alpha: float) -> dict:
    """``P(k | c, r) = (n_k + alpha * P_prior(k)) / (n + alpha)`` over the full vocabulary.

    A category absent from both the cell and the prior still receives ``alpha / (n + alpha)`` so
    its surprise ``-log P`` is finite (a previously unseen category is unusual, not impossible).
    """
    vocab = set(prior) | set(cell_counts)
    denominator = n_cell + alpha
    out = {}
    for category in vocab:
        prior_p = prior.get(category, 0.0)
        out[category] = (cell_counts.get(category, 0) + alpha * prior_p) / denominator
    # guarantee a floor so no probability is exactly zero
    floor = alpha / denominator
    return {k: max(v, floor) for k, v in out.items()}


def fit_relation_profiles(features: pd.DataFrame, relation_type_counts: pd.DataFrame,
                          dest_category_counts: pd.DataFrame, transition_counts: pd.DataFrame,
                          identities) -> RelationProfile:
    """Fit the benign relation profiles from the training (reference) observation data.

    ``features`` is the numeric feature frame (index aligned to observations); the count frames
    carry ``obs_idx, identity, ...`` columns.  ``identities`` is the per-observation identity
    array (used to group numeric statistics).
    """
    ids = np.asarray(identities, dtype=object)
    profile = RelationProfile()
    if len(features) == 0:
        profile.n_identities = 0
        return profile

    # --- numeric median / MAD per identity, plus global -----------------------------------
    X = features[list(NUMERIC_FEATURES)].to_numpy(dtype=np.float64)
    global_median = {f: float(np.median(X[:, j])) for j, f in enumerate(NUMERIC_FEATURES)}
    global_mad = {f: _mad(X[:, j]) for j, f in enumerate(NUMERIC_FEATURES)}
    profile.numeric_median["__global__"] = global_median
    profile.numeric_mad["__global__"] = global_mad

    for identity in np.unique(ids):
        mask = (ids == identity)
        sub = X[mask]
        if sub.size == 0:
            continue
        profile.numeric_median[str(identity)] = {
            f: float(np.median(sub[:, j])) for j, f in enumerate(NUMERIC_FEATURES)}
        profile.numeric_mad[str(identity)] = {
            f: _mad(sub[:, j]) for j, f in enumerate(NUMERIC_FEATURES)}

    # --- relation-marginal prior P(category | relation_type) ------------------------------
    prior: dict[str, dict[str, float]] = {}
    if len(dest_category_counts):
        dc = dest_category_counts.copy()
        # merge relation type via the relation_type_counts on the same obs_idx
        rel_lookup = (relation_type_counts.drop_duplicates("obs_idx")
                      .set_index("obs_idx")["relation_type"].to_dict()) if len(relation_type_counts) else {}
        dc["relation_type"] = dc["obs_idx"].map(rel_lookup).fillna("OTHER")
        for relation_type, group in dc.groupby("relation_type"):
            counts = group.groupby("dest_category")["count"].sum()
            total = counts.sum()
            if total > 0:
                prior[str(relation_type)] = {str(k): float(v) / float(total)
                                             for k, v in counts.items()}
    profile.relation_prior = prior

    # --- (identity, relation) categorical probabilities + support -------------------------
    alpha = config.PA_SMOOTHING_ALPHA
    # count of training observations per (identity, relation) cell
    rel_cell_n: dict[tuple, int] = {}
    if len(relation_type_counts):
        for _, row in relation_type_counts.iterrows():
            key = (str(row["identity"]), str(row["relation_type"]))
            rel_cell_n[key] = rel_cell_n.get(key, 0) + 1
    # destination category counts per (identity, relation) cell
    cell_cat_counts: dict[tuple, dict] = {}
    if len(dest_category_counts):
        rel_lookup = (relation_type_counts.drop_duplicates("obs_idx")
                      .set_index("obs_idx")["relation_type"].to_dict()) if len(relation_type_counts) else {}
        for _, row in dest_category_counts.iterrows():
            rel_type = str(rel_lookup.get(int(row["obs_idx"]), "OTHER"))
            key = (str(row["identity"]), rel_type)
            cell_cat_counts.setdefault(key, {})
            cell_cat_counts[key][str(row["dest_category"])] = \
                cell_cat_counts[key].get(str(row["dest_category"]), 0) + int(row["count"])

    identity_total_n: dict[str, int] = {}
    for (identity, _relation), n in rel_cell_n.items():
        identity_total_n[identity] = identity_total_n.get(identity, 0) + n

    for (identity, relation_type), counts in cell_cat_counts.items():
        n_cell = rel_cell_n.get((identity, relation_type), 0)
        p_prior = prior.get(relation_type, {})
        profile.categorical_prob[(identity, relation_type)] = _smoothed_categorical(
            counts, p_prior, n_cell, alpha)
        # resolve the support level
        if n_cell >= config.PA_MIN_RELATION_SUPPORT:
            level = "identity_relation"
        elif identity_total_n.get(identity, 0) >= config.PA_MIN_IDENTITY_SUPPORT:
            level = "identity"
        elif len(features) >= config.PA_MIN_GLOBAL_SUPPORT:
            level = "global"
        else:
            level = "insufficient"
        profile.support[(identity, relation_type)] = level

    # --- identity-level categorical fallback (P(category | identity)) ----------------------
    if len(dest_category_counts):
        for identity, group in dest_category_counts.groupby("identity"):
            counts = group.groupby("dest_category")["count"].sum()
            profile.categorical_identity_prob[str(identity)] = _smoothed_categorical(
                {str(k): int(v) for k, v in counts.items()}, {}, int(counts.sum()), alpha)

    # --- global categorical fallback ----------------------------------------------------
    if len(dest_category_counts):
        counts = dest_category_counts.groupby("dest_category")["count"].sum()
        profile.categorical_global_prob = _smoothed_categorical(
            {str(k): int(v) for k, v in counts.items()}, {}, int(counts.sum()), alpha)

    # --- transition probabilities -------------------------------------------------------
    if len(transition_counts):
        t_lookup = (transition_counts.drop_duplicates("obs_idx")
                    .set_index("obs_idx")["identity"].to_dict()) if len(transition_counts) else {}
        global_trans: dict[str, float] = {}
        g_total = 0
        for _, row in transition_counts.iterrows():
            global_trans[str(row["transition"])] = global_trans.get(str(row["transition"]), 0) + 1
            g_total += 1
        if g_total > 0:
            profile.transition_prob["__global__"] = {k: v / g_total for k, v in global_trans.items()}
        for identity, group in transition_counts.groupby("identity"):
            counts = group.groupby("transition")["count"].sum()
            total = counts.sum()
            if total > 0:
                profile.transition_prob[str(identity)] = {str(k): float(v) / float(total)
                                                         for k, v in counts.items()}

    profile.n_identities = int(pd.unique(ids).size)
    return profile

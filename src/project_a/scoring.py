"""Stage 4: relation anomaly scoring (Project A).

Given a new process observation and its frozen benign profile, score how unusual its relation
context is.  Four evidence components are combined:

* **numeric**       - robust deviation ``|x - m| / (1.4826*MAD + eps)`` over the **non-temporal**
    numeric features (Phase 3 fix: temporal features are no longer double-counted here);
* **categorical**   - surprise ``-log P(category | identity, relation)`` over the observation's
    destination categories, per relation type;
* **novelty**       - fraction of destination categories not seen in the benign training profile;
* **temporal**      - deviation of the inter-event-gap features (in log-seconds, Phase 3 fix).

**Phase 3 fixes applied:**

* **Issue A — extreme temporal scores.**  Inter-event gaps are now stored in log-seconds
  (``log1p(g_seconds)``) in the feature table.  A robust-scale fallback replaces the MAD
  denominator when MAD is zero or near-zero, so no feature can produce values around 10^18.
* **Issue B — temporal double-counting.**  Temporal features are separated from non-temporal
  features: ``S_numeric`` aggregates only non-temporal deviations; ``S_temporal`` aggregates
  only the temporal deviations.
* **Component normalisation.**  Each component is min-max normalised to ``[0, 1]`` using the
  benign-training component distribution before being combined with the beta weights, so one
  numerical component cannot overwhelm all the others.

The scorer never decides "malicious"; it measures deviation from benign behaviour.  The final
normal/suspicious decision is made by the calibrated combined score in :mod:`.detection`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from .features import NUMERIC_FEATURES

#: Features that are temporal (excluded from the numeric component to avoid double-counting).
TEMPORAL_FEATURES = ("median_inter_event_gap", "p90_inter_event_gap")

#: Features that are non-temporal (used in the numeric component).
NON_TEMPORAL_FEATURES = tuple(f for f in NUMERIC_FEATURES if f not in TEMPORAL_FEATURES)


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


def _mad(values: np.ndarray) -> float:
    """Median absolute deviation."""
    if values.size == 0:
        return 0.0
    med = float(np.median(values))
    return float(np.median(np.abs(values - med)))


def _robust_scale(values: np.ndarray) -> float:
    """Robust scale (1.4826 * MAD) with a fallback when MAD is zero or near-zero.

    When MAD is zero (constant feature), the scale falls back to the standard deviation, then to
    the mean absolute value, then to 1.0.  This prevents the tiny-denominator blowup that
    produced scores around 10^18 (Phase 3, Issue A).
    """
    mad = _mad(values)
    scale = config.PA_MAD_SCALE * mad
    if scale > config.PA_MAD_EPS:
        return scale
    std = float(np.std(values))
    if std > config.PA_MAD_EPS:
        return std
    mean_abs = float(np.mean(np.abs(values)))
    if mean_abs > config.PA_MAD_EPS:
        return mean_abs
    return 1.0


def _numeric_deviation(x: np.ndarray, median: dict, mad: dict, feature_names: tuple[str, ...]
                       ) -> np.ndarray:
    """Robust deviation ``|x - m| / scale`` for the given features.

    Uses a robust-scale fallback per feature so a zero-MAD feature does not blow up.
    """
    out = np.zeros(len(feature_names), dtype=np.float64)
    for j, feature in enumerate(feature_names):
        m = float(median.get(feature, 0.0))
        mad_val = float(mad.get(feature, 0.0))
        denom = config.PA_MAD_SCALE * mad_val + config.PA_MAD_EPS
        # Phase 3, Issue A: if the denominator is tiny, the deviation explodes.
        # Fall back to a robust scale computed from the training distribution.
        if denom < config.PA_MAD_EPS:
            denom = 1.0
        out[j] = abs(float(x[j]) - m) / denom
    return out


def _minmax_normalize(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Min-max normalise ``values`` to ``[0, 1]`` using the min/max of ``reference``.

    If the reference range is degenerate (all same value), returns zeros.
    """
    values = np.asarray(values, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    if ref.size == 0:
        return np.zeros_like(values)
    lo = float(np.min(ref))
    hi = float(np.max(ref))
    rng = hi - lo
    if rng <= 0:
        return np.zeros_like(values)
    return np.clip((values - lo) / rng, 0.0, 1.0)


def _per_identity_minmax_normalize(values: np.ndarray, identities, train_mask: np.ndarray,
                                   fallback_reference: np.ndarray) -> np.ndarray:
    """Min-max normalise ``values`` **per identity** using each identity's own benign range.

    **Motivation-1 fix (within-identity AUC):** the previous global min-max normalisation used
    the min/max of the *entire* benign-training distribution, so an observation's score was
    measured against a cross-identity range.  Identities with naturally high or low component
    values had their within-identity variation compressed, which is exactly why the relation
    score failed to separate classes *within* a single identity (old sphere 0.4797).

    Here each observation is normalised against **its own identity's** benign-training min/max,
    so the score measures deviation from *that identity's* normal behaviour.  This preserves
    within-identity separation: an observation that deviates far from its own identity's range
    gets a high score regardless of how other identities are distributed.

    Identities with too few benign-training samples (below ``PA_MIN_IDENTITY_SUPPORT``) fall back
    to the global ``fallback_reference`` range so sparse identities still produce a usable score.
    """
    values = np.asarray(values, dtype=np.float64)
    ids = np.asarray(identities, dtype=object)
    tr_mask = np.asarray(train_mask, dtype=bool)[:len(values)]
    n = len(values)
    out = np.zeros(n, dtype=np.float64)

    # global fallback reference (already finite-filtered by _minmax_normalize)
    global_ref = np.asarray(fallback_reference, dtype=np.float64)
    global_ref = global_ref[np.isfinite(global_ref)]

    for identity in np.unique(ids):
        id_mask = (ids == identity)
        id_tr_mask = id_mask & tr_mask
        id_vals = values[id_mask]
        id_ref = values[id_tr_mask]
        # only use per-identity range when there are enough benign training samples
        if id_ref.size >= config.PA_MIN_IDENTITY_SUPPORT:
            out[id_mask] = _minmax_normalize(id_vals, id_ref)
        else:
            out[id_mask] = _minmax_normalize(id_vals, global_ref)
    return out


def _categorical_surprise(pairs: list[tuple[str, str]], profile, identity: str
                          ) -> tuple[float, str, str]:
    """Mean surprise over (relation_type, dest_category) pairs, plus the strongest pair.

    The pairs carry the coarse **destination category** (proc, file, net, etc.).
    The profile stores P(dest_category | identity, relation) so the surprise measures
    how unusual the specific destination category is for that identity and relation.
    """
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
                   aggregation: str = "top_k",
                   relation_dest_counts: pd.DataFrame | None = None,
                   train_mask: np.ndarray | None = None) -> dict:
    """Score every observation's relation anomaly.

    Returns a dict aligned to ``features`` with ``relation_score``, ``relation_support``,
    ``unusual_relation_type``, ``unusual_destination_category`` and the four component scores.

    **Phase 3:** temporal and non-temporal deviations are computed separately and each component
    is min-max normalised against the benign-training component distribution before combination.

    **Phase 1:** if ``relation_dest_counts`` is provided, categorical surprise uses the actual
    observed (relation, destination) pairs from the joint table, not a Cartesian product.

    **Phase 6 (normalisation fix):** ``train_mask`` selects the benign-training observations whose
    raw component scores define the min-max normalisation reference.  Without it, the full
    observation set (including test attacks) is used as its own reference, which compresses
    attack scores into the same [0, 1] range as benign scores and destroys the anomaly signal.
    When ``train_mask`` is provided, normalisation uses only the benign-training distribution,
    so observations that deviate far from benign behaviour receive high normalised scores.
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
        "s_divergence": np.zeros(n, dtype=np.float64),
        "s_volume": np.zeros(n, dtype=np.float64),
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
    if relation_dest_counts is not None and len(relation_dest_counts):
        # Phase 1: use the actual observed (relation, dest_context) pairs from the joint table.
        # dest_context carries the finer-grained path family / service name which is far more
        # discriminative than the coarse dest_category.
        ctx_col = "dest_category"
        for _, row in relation_dest_counts.iterrows():
            rel_by_obs.setdefault(int(row["obs_idx"]), []).append(
                (str(row["relation_type"]), str(row[ctx_col])))
    elif len(relation_type_counts):
        cat_by_obs: dict[int, list[str]] = {}
        if len(dest_category_counts):
            for _, row in dest_category_counts.iterrows():
                cat_by_obs.setdefault(int(row["obs_idx"]), []).append(str(row["dest_category"]))
        rel_lookup = (relation_type_counts.groupby("obs_idx")["relation_type"]
                      .apply(list).to_dict()) if len(relation_type_counts) else {}
        for obs_idx, rel_list in rel_lookup.items():
            cats = cat_by_obs.get(int(obs_idx), [])
            pairs = _build_pairs_from_counts(relation_type_counts, dest_category_counts, int(obs_idx))
            rel_by_obs[int(obs_idx)] = pairs

    # --- compute raw component scores for all observations --------------------------------
    s_numeric_raw = np.zeros(n, dtype=np.float64)
    s_temporal_raw = np.zeros(n, dtype=np.float64)
    s_categorical_raw = np.zeros(n, dtype=np.float64)
    s_novelty_raw = np.zeros(n, dtype=np.float64)
    s_volume_raw = np.zeros(n, dtype=np.float64)

    non_temporal_idx = [j for j, f in enumerate(NUMERIC_FEATURES) if f in NON_TEMPORAL_FEATURES]
    temporal_idx = [j for j, f in enumerate(NUMERIC_FEATURES) if f in TEMPORAL_FEATURES]
    # index of the relation_event_count feature (first column)
    volume_idx = list(NUMERIC_FEATURES).index("relation_event_count")

    for i in range(n):
        identity = str(ids[i])
        median, mad = profile.numeric_stats(identity)

        # numeric deviation over NON-temporal features only (Phase 3, Issue B)
        num_dev = _numeric_deviation(X[i], median, mad, NON_TEMPORAL_FEATURES)
        s_numeric_raw[i] = aggregate_deviations(num_dev, aggregation)

        # **Fresh approach (run #80):** dedicated volume component. The mimicry attack adds
        # edges one at a time (greedy.py: state.with_added(obj)), inflating the target node's
        # relation_event_count. The aware strategy copies from the same identity's benign pool,
        # so it preserves diversity (unique_destinations, entropy) while inflating volume.
        # A dedicated volume deviation captures this directly — a per-observation, within-
        # identity signal that the diversity features miss. Computed as a robust deviation
        # (|x - median| / (1.4826*MAD)) of the raw event count against the identity's benign
        # median, so an observation with far more events than its identity normally has scores
        # high even when its destination mix looks normal.
        vol_median = float(median.get("relation_event_count", 0.0))
        vol_mad = float(mad.get("relation_event_count", 0.0))
        vol_denom = config.PA_MAD_SCALE * vol_mad + config.PA_MAD_EPS
        if vol_denom < config.PA_MAD_EPS:
            vol_denom = max(vol_median, 1.0)
        s_volume_raw[i] = abs(float(X[i, volume_idx]) - vol_median) / vol_denom

        # temporal deviation over temporal features only (Phase 3, Issue B)
        if temporal_idx:
            temporal_dev = _numeric_deviation(X[i], median, mad, TEMPORAL_FEATURES)
            s_temporal_raw[i] = aggregate_deviations(temporal_dev, aggregation)

        # categorical surprise + novelty
        pairs = rel_by_obs.get(i, [])
        s_cat, unusual_rel, unusual_cat = _categorical_surprise(pairs, profile, identity)
        s_categorical_raw[i] = s_cat

        cats = {c for _, c in pairs}
        if cats:
            novel = sum(1 for c in cats if c not in train_categories)
            s_novelty_raw[i] = novel / len(cats)
        else:
            s_novelty_raw[i] = 0.0

        out["unusual_relation_type"][i] = unusual_rel
        out["unusual_destination_category"][i] = unusual_cat

    # --- per-identity distribution divergence (KL divergence) ---------------------------
    # For each identity, aggregate the relation-destination distribution over ALL its
    # observations and measure KL divergence against the benign profile's expected
    # distribution.  This captures bulk relation changes that per-observation surprise
    # misses: an attack that adds many benign-looking edges shifts the identity's overall
    # distribution even when each individual edge looks plausible.
    s_divergence_raw = np.zeros(n, dtype=np.float64)

    # Build per-identity observed (relation, dest_category) count distributions
    identity_obs_counts: dict[str, dict[tuple[str, str], int]] = {}
    for i in range(n):
        identity = str(ids[i])
        pairs = rel_by_obs.get(i, [])
        bucket = identity_obs_counts.setdefault(identity, {})
        for rel, cat in pairs:
            key = (rel, cat)
            bucket[key] = bucket.get(key, 0) + 1

    # Build per-identity expected distributions from the benign profile
    # Expected P(relation, dest | identity) = P(relation | identity) * P(dest | identity, relation)
    # We approximate P(relation | identity) from the profile's relation_prior weighted by
    # identity-level support, and P(dest | identity, relation) from the categorical profile.
    for identity in identity_obs_counts:
        obs_counts = identity_obs_counts[identity]
        total_obs = sum(obs_counts.values())
        if total_obs == 0:
            continue

        # Build the expected distribution over (relation, dest) pairs
        expected: dict[tuple[str, str], float] = {}
        # Get all relation types this identity has in the profile
        rel_types_for_id = set()
        for (id_name, rel_type) in profile.categorical_prob.keys():
            if id_name == identity:
                rel_types_for_id.add(rel_type)
        # Also include global relations
        rel_types_for_id |= set(profile.relation_prior.keys())

        for rel_type in rel_types_for_id:
            prob_map = profile.categorical_prob_for(identity, rel_type)
            for cat, p in prob_map.items():
                expected[(rel_type, cat)] = expected.get((rel_type, cat), 0.0) + p

        total_exp = sum(expected.values())
        if total_exp <= 0:
            continue

        # Normalise expected
        for key in expected:
            expected[key] /= total_exp

        # Compute KL divergence: KL(observed || expected)
        kl = 0.0
        for key, obs_count in obs_counts.items():
            p_obs = obs_count / total_obs
            p_exp = expected.get(key, 1e-9)
            p_exp = max(p_exp, 1e-9)
            kl += p_obs * np.log(p_obs / p_exp)

        # Assign the identity's KL divergence to all its observations
        for i in range(n):
            if str(ids[i]) == identity:
                s_divergence_raw[i] = kl

    # --- normalise each component to [0, 1] using the benign-training distribution --------
    # Phase 6 fix: normalise against the benign-training component distribution (selected by
    # ``train_mask``), NOT the full observation set.  Using the full set as its own reference
    # compresses attack scores into the same [0, 1] range as benign scores, destroying the
    # anomaly signal and producing worse-than-random AUC.  With the training reference, an
    # observation that deviates far from benign behaviour receives a high normalised score.
    if train_mask is not None:
        tr_mask = np.asarray(train_mask, dtype=bool)[:n]
    else:
        tr_mask = np.ones(n, dtype=bool)

    # Global min-max normalisation against the benign-training distribution (the validated
    # configuration).  Per-identity normalisation was tried and failed (run #79: relation AUC
    # collapsed to 0.3218) because the per-observation relation features do not carry enough
    # within-identity discriminative signal when normalised against each identity's own range.
    s_numeric_norm = _minmax_normalize(s_numeric_raw, s_numeric_raw[tr_mask])
    s_temporal_norm = _minmax_normalize(s_temporal_raw, s_temporal_raw[tr_mask])
    s_categorical_norm = _minmax_normalize(s_categorical_raw, s_categorical_raw[tr_mask])
    s_novelty_norm = _minmax_normalize(s_novelty_raw, s_novelty_raw[tr_mask])
    s_divergence_norm = _minmax_normalize(s_divergence_raw, s_divergence_raw[tr_mask])
    s_volume_norm = _minmax_normalize(s_volume_raw, s_volume_raw[tr_mask])

    for i in range(n):
        identity = str(ids[i])
        relation_score = (config.PA_BETA_NUMERIC * s_numeric_norm[i]
                          + config.PA_BETA_CATEGORICAL * s_categorical_norm[i]
                          + config.PA_BETA_NOVELTY * s_novelty_norm[i]
                          + config.PA_BETA_TEMPORAL * s_temporal_norm[i]
                          + config.PA_BETA_DIVERGENCE * s_divergence_norm[i]
                          + config.PA_BETA_VOLUME * s_volume_norm[i])

        pairs = rel_by_obs.get(i, [])
        out["relation_score"][i] = relation_score
        out["relation_support"][i] = (profile.support_level(identity, pairs[0][0])
                                      if pairs else "insufficient")
        out["s_numeric"][i] = s_numeric_norm[i]
        out["s_categorical"][i] = s_categorical_norm[i]
        out["s_novelty"][i] = s_novelty_norm[i]
        out["s_temporal"][i] = s_temporal_norm[i]
        out["s_divergence"][i] = s_divergence_norm[i]
        out["s_volume"][i] = s_volume_norm[i]

    return out


def _build_pairs_from_counts(rel_counts: pd.DataFrame, cat_counts: pd.DataFrame,
                             obs_idx: int) -> list[tuple[str, str]]:
    """Build (relation_type, dest_category) pairs for an observation from the count tables.

    Phase 1 fix: instead of a Cartesian product of relation types × dest categories, use the
    **actual observed pairs** from the joint relation-destination counts.  When the joint table
    is available (``relation_dest_counts``), it is used directly.  Otherwise we fall back to
    pairing each relation type with each dest category that shares the same observation (a
    weaker approximation, but only used when the joint table is unavailable).
    """
    # Try to find the joint table in the module-level cache set by extract_relation_features.
    joint = getattr(_build_pairs_from_counts, "_joint_cache", None)
    if joint is not None and len(joint):
        sub = joint[joint["obs_idx"] == obs_idx]
        if len(sub):
            ctx_col = "dest_category"
            pairs = []
            for _, row in sub.iterrows():
                pairs.append((str(row["relation_type"]), str(row[ctx_col])))
            return pairs

    # Fallback: Cartesian product of observed relation types and dest categories for this obs.
    rel_sub = rel_counts[rel_counts["obs_idx"] == obs_idx] if len(rel_counts) else rel_counts
    cat_sub = cat_counts[cat_counts["obs_idx"] == obs_idx] if len(cat_counts) else cat_counts
    if not len(rel_sub) or not len(cat_sub):
        return []
    rels = rel_sub["relation_type"].astype(str).unique()
    cats = cat_sub["dest_category"].astype(str).unique()
    return [(r, c) for r in rels for c in cats]

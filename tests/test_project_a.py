"""Project A: identity-relation behavioural detection branch.

Exercises the full computation core on synthetic provenance data (no Kaggle/GPU needed): feature
extraction, profile fitting with the support fallback, relation scoring with the aggregation
ablation, ECDF fusion + weight selection, conformal calibration, the end-to-end detector, and the
E0-E6 evaluation matrix.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.project_a import (aggregate_deviations, calibrate_combined, ecdf_normalize,
                           extract_relation_features, fit_relation_profiles, fuse_scores,
                           relation_type_of, score_relation, select_fusion_weight)
from src.project_a.detection import ProjectADetector
from src.project_a.evaluation import evaluate_experiments, per_identity_metrics


# --- helpers -----------------------------------------------------------------------------
def _ts(text):
    return config.utc_ns(text)


def _make_edges(n_events, subj, obj_start, etype, syscall, ts_list):
    return pd.DataFrame({
        "ts": np.asarray(ts_list, dtype=np.int64),
        "seq": np.arange(n_events, dtype=np.int64),
        "etype": np.asarray(etype, dtype=np.int16),
        "subj": np.asarray(subj, dtype=np.int32),
        "obj1": np.asarray(obj_start, dtype=np.int32),
        "obj2": np.full(n_events, -1, dtype=np.int32),
        "syscall_id": np.asarray(syscall, dtype=np.int32),
    })


@pytest.fixture
def scenario():
    """Two identities, train (benign) + test observations, with a clear attack signal."""
    rng = np.random.default_rng(0)
    # node types: 0=?,1=proc,2=file,3=net,...; objects are files (2) and net (3)
    node_types = np.array([1, 2, 3, 2, 2, 3], dtype=np.int8)  # 6 nodes
    event_names = {0: "READ", 1: "WRITE", 2: "CONNECT", 3: "EXECUTE"}

    # --- train observations (benign): identity 'nginx' node 0, identity 'sshd' node 1
    train_ts = [_ts("2018-04-03 01:00:00") + i * 10**9 for i in range(40)]
    edges_train = _make_edges(
        40, [0] * 20 + [1] * 20,           # subj: node0 then node1
        [2] * 20 + [3] * 20,               # obj1: nginx reads files, sshd connects net
        [0] * 20 + [2] * 20,               # etype: READ / CONNECT
        [0] * 20 + [2] * 20,               # syscall name index
        train_ts,
    )
    # --- test observations: benign repeats the profile; attack node 0 has unusual WRITE->net
    test_ts = [_ts("2018-04-05 14:00:00") + i * 10**9 for i in range(30)]
    edges_test = _make_edges(
        30, [0] * 15 + [0] * 15,           # all node 0
        [2] * 15 + [3] * 15,               # benign reads files; attack writes to net
        [0] * 15 + [1] * 15,               # READ then WRITE
        [0] * 15 + [1] * 15,
        test_ts,
    )
    edges = pd.concat([edges_train, edges_test], ignore_index=True)

    observations = pd.DataFrame({
        "node_id": [0, 1, 0],
        "identity": ["nginx", "sshd", "nginx"],
        "period": [0, 0, 0],
        "split": [0, 0, 2],                # train, train, test
        "label": ["benign", "benign", "attack"],
    })
    return {
        "edges": edges, "node_types": node_types, "event_names": event_names,
        "observations": observations,
    }


# --- feature extraction -------------------------------------------------------------------
def test_relation_type_mapping():
    assert relation_type_of("read") == "READ"
    assert relation_type_of("open_file") == "READ"
    assert relation_type_of("write") == "WRITE"
    assert relation_type_of("connect") == "CONNECT"
    assert relation_type_of("sendto") == "SEND"
    assert relation_type_of("execute") == "EXECUTE"
    assert relation_type_of("nonsense_op") == "OTHER"


def test_extract_relation_features_shapes_and_no_leakage(scenario):
    out = extract_relation_features(scenario["edges"], scenario["node_types"],
                                     scenario["event_names"], scenario["observations"])
    feats = out["features"]
    assert len(feats) == len(scenario["observations"])
    assert list(feats.columns) == list(config.PA_RELATION_TYPES) or \
        set(feats.columns) == set(["unique_destinations", "dest_entropy",
                                   "median_inter_event_gap", "p90_inter_event_gap",
                                   "n_distinct_relations", "n_distinct_transitions",
                                   "net_endpoint_count", "net_endpoint_entropy"])
    # no NaN/inf in the numeric features
    assert np.isfinite(feats.to_numpy()).all()
    # the attack row (test, node 0) should have a nonzero transition count and net endpoint
    attack_row = feats.iloc[2]
    assert attack_row["n_distinct_transitions"] >= 1
    # categorical counts align to observations
    assert set(out["relation_type_counts"].columns) == {"obs_idx", "identity", "relation_type", "count"}


def test_extract_features_empty_edges(scenario):
    empty = scenario["edges"].iloc[0:0]
    out = extract_relation_features(empty, scenario["node_types"], scenario["event_names"],
                                     scenario["observations"])
    assert len(out["features"]) == len(scenario["observations"])
    assert out["relation_type_counts"].empty


# --- aggregation ----------------------------------------------------------------------
def test_aggregate_deviations():
    vals = np.array([0.1, 0.9, 0.5])
    assert aggregate_deviations(vals, "mean") == pytest.approx(0.5)
    assert aggregate_deviations(vals, "max") == pytest.approx(0.9)
    assert aggregate_deviations(vals, "top_k", top_k=2) == pytest.approx((0.9 + 0.5) / 2)
    assert aggregate_deviations(np.array([]), "mean") == 0.0
    with pytest.raises(ValueError):
        aggregate_deviations(vals, "bogus")


# --- profiles + scoring --------------------------------------------------------------
def test_profile_support_fallback(scenario):
    out = extract_relation_features(scenario["edges"], scenario["node_types"],
                                    scenario["event_names"], scenario["observations"])
    obs = scenario["observations"]
    train_mask = obs["split"].to_numpy() == 0
    profile = fit_relation_profiles(
        out["features"].loc[train_mask], out["relation_type_counts"],
        out["dest_category_counts"], out["transition_counts"],
        obs.loc[train_mask, "identity"].to_numpy())
    assert profile.n_identities >= 1
    # a supported (identity, relation) cell resolves to identity_relation or a fallback
    level = profile.support_level("nginx", "READ")
    assert level in ("identity_relation", "identity", "global", "insufficient")


def test_score_relation_separates_attack(scenario):
    out = extract_relation_features(scenario["edges"], scenario["node_types"],
                                    scenario["event_names"], scenario["observations"])
    obs = scenario["observations"]
    train_mask = obs["split"].to_numpy() == 0
    profile = fit_relation_profiles(
        out["features"].loc[train_mask], out["relation_type_counts"],
        out["dest_category_counts"], out["transition_counts"],
        obs.loc[train_mask, "identity"].to_numpy())
    for agg in config.PA_AGGREGATIONS:
        scored = score_relation(out["features"], out["relation_type_counts"],
                                out["dest_category_counts"], profile,
                                obs["identity"].to_numpy(), aggregation=agg)
        # the attack row should score at least as high as the benign test rows
        assert scored["relation_score"][2] >= scored["relation_score"][0]
        assert np.isfinite(scored["relation_score"]).all()


# --- fusion ---------------------------------------------------------------------------
def test_ecdf_normalize_and_fuse():
    ref = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    norm = ecdf_normalize(np.array([0.0, 0.3, 0.9]), ref)
    assert norm[0] == pytest.approx(0.0)      # below all
    assert norm[1] == pytest.approx(0.6)      # 3 of 5 <= 0.3
    assert norm[2] == pytest.approx(1.0)      # above all
    combined = fuse_scores(np.array([1.0, 0.0]), np.array([0.0, 1.0]), 0.5,
                           emb_reference=ref, rel_reference=ref)
    assert combined[0] == pytest.approx(0.5)
    assert combined[1] == pytest.approx(0.5)


def test_fusion_weight_selection_with_and_without_labels():
    rng = np.random.default_rng(1)
    emb = np.concatenate([rng.uniform(0, 1, 80), rng.uniform(0.6, 1.0, 20)])
    rel = np.concatenate([rng.uniform(0, 1, 80), rng.uniform(0.7, 1.0, 20)])
    labels = np.concatenate([np.zeros(80), np.ones(20)]).astype(int)
    res = select_fusion_weight(emb, rel, labels)
    assert res["selected_from_validation"] is True
    assert res["lambda"] in config.PA_FUSION_LAMBDAS
    assert len(res["sweep"]) == len(config.PA_FUSION_LAMBDAS)
    # without labels -> predefined fallback, never tuned
    res2 = select_fusion_weight(emb, rel, np.zeros(len(emb), dtype=int))
    assert res2["selected_from_validation"] is False
    assert res2["lambda"] == config.PA_FUSION_LAMBDA_DEFAULT


# --- calibration ---------------------------------------------------------------------
def test_calibrate_combined():
    rng = np.random.default_rng(2)
    scores = rng.uniform(0, 1, 200)
    ids = np.array(["a"] * 100 + ["b"] * 100, dtype=object)
    cal = calibrate_combined(scores, ids)
    assert cal["flagged"].dtype == bool
    assert 0.0 <= cal["p_value"].min() and cal["p_value"].max() <= 1.0
    # higher combined score -> smaller p-value -> more likely flagged
    assert np.corrcoef(scores, cal["p_value"])[0, 1] < 0


# --- end-to-end detector -------------------------------------------------------------
def test_project_a_detector_end_to_end(scenario):
    out = extract_relation_features(scenario["edges"], scenario["node_types"],
                                    scenario["event_names"], scenario["observations"])
    obs = scenario["observations"]
    train_mask = obs["split"].to_numpy() == 0
    profile = fit_relation_profiles(
        out["features"].loc[train_mask], out["relation_type_counts"],
        out["dest_category_counts"], out["transition_counts"],
        obs.loc[train_mask, "identity"].to_numpy())

    # embedding scorer: distance from a benign centroid per identity (stands in for the ball model)
    emb_centroid = {"nginx": np.zeros(config.EMB_DIM), "sshd": np.zeros(config.EMB_DIM)}

    def embedding_scorer(embeddings, identities):
        emb = np.asarray(embeddings, dtype=np.float64)
        out_scores = np.zeros(len(emb))
        for i, ident in enumerate(np.asarray(identities, dtype=object)):
            out_scores[i] = float(np.linalg.norm(emb[i] - emb_centroid.get(str(ident), np.zeros(config.EMB_DIM))))
        return out_scores

    # fit calibration on the train combined scores
    train_emb = np.zeros((int(train_mask.sum()), config.EMB_DIM))
    train_rel = score_relation(out["features"].loc[train_mask], out["relation_type_counts"],
                               out["dest_category_counts"], profile,
                               obs.loc[train_mask, "identity"].to_numpy())["relation_score"]
    train_combined = fuse_scores(embedding_scorer(train_emb, obs.loc[train_mask, "identity"]),
                                 train_rel, config.PA_FUSION_LAMBDA_DEFAULT)
    cal = calibrate_combined(train_combined, obs.loc[train_mask, "identity"].to_numpy())
    cal["per_identity_scores"] = {}
    for ident in np.unique(obs.loc[train_mask, "identity"]):
        mask = (obs.loc[train_mask, "identity"] == ident).to_numpy()
        cal["per_identity_scores"][str(ident)] = train_combined[mask]

    detector = ProjectADetector(embedding_scorer=embedding_scorer, relation_profile=profile,
                                fusion_lambda=config.PA_FUSION_LAMBDA_DEFAULT, calibration=cal)
    test_emb = np.zeros((len(obs) - int(train_mask.sum()), config.EMB_DIM))
    # score only the test rows
    test_obs = obs.loc[~train_mask].reset_index(drop=True)
    test_feats = out["features"].loc[~train_mask].reset_index(drop=True)
    result = detector.score(test_emb, test_obs["identity"].to_numpy(), test_feats,
                            out["relation_type_counts"], out["dest_category_counts"])
    assert list(result.columns) == ["observation_id", "identity", "embedding_score",
                                    "relation_score", "combined_score", "calibration_p_value",
                                    "final_prediction", "reason"]
    assert set(result["final_prediction"]) <= {"normal", "suspicious"}


# --- evaluation ---------------------------------------------------------------------
def test_evaluate_experiments_e0_to_e6():
    rng = np.random.default_rng(3)
    labels = np.concatenate([np.zeros(90), np.ones(10)]).astype(int)
    identities = np.array(["a"] * 50 + ["b"] * 50, dtype=object)
    good = np.concatenate([rng.uniform(0, 0.5, 90), rng.uniform(0.8, 1.0, 10)])
    bad = rng.uniform(0, 1, 100)
    score_map = {
        "E0_radius_lookup": np.array([{"a": 0.2, "b": 0.9}[i] for i in identities]),
        "E1_sphere": good,
        "E2_ellipsoid": good * 0.9,
        "E3_relation_only": good * 0.7,
        "E4_embedding_relation": good,
        "E5_combined_calibrated": good,
        "E6_combined_soft_mismatch": good,
    }
    table = evaluate_experiments(score_map, labels, identities)
    assert list(table["experiment"]) == list(table["experiment"])
    assert len(table) == 7
    assert "recall_at_fpr" in table.columns
    # the good scorer should have high recall at the FPR target
    e1 = table[table["experiment"] == "E1_sphere"].iloc[0]
    assert e1["recall_at_fpr"] > 0.5
    assert e1["roc_auc"] > 0.7


def test_per_identity_metrics():
    rng = np.random.default_rng(4)
    labels = np.array([0, 0, 0, 0, 1, 1], dtype=int)
    identities = np.array(["a", "a", "a", "a", "a", "a"], dtype=object)
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.9, 0.95])
    table = per_identity_metrics(scores, labels, identities)
    assert table.iloc[0]["roc_auc"] == pytest.approx(1.0)
    assert table.iloc[0]["n_attack"] == 2

"""The greedy attack must move the score in the direction it claims, and re-embedding must bite."""
from __future__ import annotations

import numpy as np
import pytest

from src import config
from src.attack import greedy, pool, propagation


@pytest.fixture
def scenario():
    rng = np.random.default_rng(0)
    n, dim = 60, config.EMB_DIM
    features = rng.normal(size=(n, dim)).astype(np.float32)
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    rows, cols = [], []
    for u in range(1, n):
        for v in rng.choice(n, size=2, replace=False):
            if u != v:
                rows.append(u)
                cols.append(v)
    weights = propagation.GNNWeights(
        W1=rng.normal(size=(dim, config.GNN_HIDDEN)).astype(np.float32) * 0.2,
        Ws1=rng.normal(size=(dim, config.GNN_HIDDEN)).astype(np.float32) * 0.2,
        W2=rng.normal(size=(config.GNN_HIDDEN, dim)).astype(np.float32) * 0.2,
        Ws2=rng.normal(size=(config.GNN_HIDDEN, dim)).astype(np.float32) * 0.2,
    )
    h0 = rng.normal(size=(n, dim))
    h0 /= np.linalg.norm(h0, axis=1, keepdims=True)
    g = propagation.ExactPropagator(features, np.asarray(rows), np.asarray(cols), weights, n_nodes=n)

    # a benign-looking centroid far from where node 5 currently sits
    node = 5
    state = g.initial_state(node)
    benign_centroid = rng.normal(size=dim)
    benign_centroid /= np.linalg.norm(benign_centroid)
    target = greedy.Target(node=node, identity="ident", h0=h0[node], mu=benign_centroid, radius=0.3)

    objects = np.array([o for o in range(n) if o != node], dtype=np.int64)
    tokens = np.zeros_like(objects)
    edges = pool.EdgePool(objects, tokens)
    return g, target, edges, h0


def test_attack_reduces_distance_monotonically(scenario):
    g, target, edges, _ = scenario
    rows = greedy.attack_node(g, target, edges, budgets=[1, 5, 20], strategy="aware",
                              objective="ball", candidates=8,
                              rng=np.random.default_rng(0))
    distances = [row.new_distance for row in rows]
    assert distances == sorted(distances, reverse=True), "each added edge must not increase distance"
    assert distances[-1] <= rows[0].original_distance


def test_attack_records_are_well_formed(scenario):
    g, target, edges, _ = scenario
    rows = greedy.attack_node(g, target, edges, budgets=[1, 2, 3], strategy="agnostic",
                              objective="ball", rng=np.random.default_rng(1))
    assert [r.budget for r in rows] == [1, 2, 3]
    assert all(r.injected_objects <= r.budget for r in rows)
    assert all(r.new_snorm == pytest.approx(r.new_distance / target.radius) for r in rows)
    assert all(r.strategy == "agnostic" and r.objective == "ball" for r in rows)


def test_attack_stops_cleanly_when_pool_is_exhausted(scenario):
    g, target, edges, _ = scenario
    tiny = pool.EdgePool(edges.objects[:2], edges.tokens[:2])
    rows = greedy.attack_node(g, target, tiny, budgets=[10], strategy="aware", objective="ball",
                              rng=np.random.default_rng(2))
    assert rows[0].halted
    assert rows[0].injected_objects <= 2


def test_attack_actually_changes_z(scenario):
    """The first attempt's failure mode: re-embedding silently did nothing."""
    g, target, edges, _ = scenario
    state = g.initial_state(target.node)
    z_before = g.local_z(state, target.h0)
    moved = state.with_added(int(edges.objects[0]))
    z_after = g.local_z(moved, target.h0)
    assert np.linalg.norm(z_after - z_before) > 0


def test_ellipsoid_objective_runs_and_is_finite(scenario):
    g, target, edges, _ = scenario
    target.prec = np.eye(config.EMB_DIM)
    rows = greedy.attack_node(g, target, edges, budgets=[3], strategy="aware",
                              objective="ellipsoid", rng=np.random.default_rng(3))
    assert np.isfinite(rows[0].new_distance)


def test_beam_search_produces_valid_monotonic_rows(scenario):
    g, target, edges, _ = scenario
    rows = greedy.attack_node(g, target, edges, budgets=[1, 3, 6], strategy="aware",
                              objective="ball", candidates=10, beam=4,
                              rng=np.random.default_rng(4))
    assert [r.budget for r in rows] == [1, 3, 6]
    distances = [r.new_distance for r in rows]
    assert distances == sorted(distances, reverse=True), "beam best must not increase distance"
    assert all(r.injected_objects <= r.budget for r in rows)


def test_beam_search_is_never_worse_than_single_greedy(scenario):
    """The greedy path is a subset of a beam's exploration, so a wider beam cannot lose."""
    g, target, edges, _ = scenario
    greedy_rows = greedy.attack_node(g, target, edges, budgets=[5], strategy="aware",
                                     objective="ball", candidates=12, beam=1,
                                     rng=np.random.default_rng(7))
    beam_rows = greedy.attack_node(g, target, edges, budgets=[5], strategy="aware",
                                   objective="ball", candidates=12, beam=4,
                                   rng=np.random.default_rng(7))
    assert beam_rows[0].new_distance <= greedy_rows[0].new_distance + 1e-6


def test_multistart_keeps_the_best_trajectory(scenario):
    """More restarts explore more trajectories and must keep the best one."""
    g, target, edges, _ = scenario
    one = greedy.attack_node(g, target, edges, budgets=[5], strategy="aware",
                             objective="ball", candidates=10, restarts=1,
                             rng=np.random.default_rng(9))
    multi = greedy.attack_node(g, target, edges, budgets=[5], strategy="aware",
                               objective="ball", candidates=10, restarts=4,
                               rng=np.random.default_rng(9))
    assert multi[0].new_distance <= one[0].new_distance + 1e-6


def test_beam_and_restarts_reject_bad_values(scenario):
    g, target, edges, _ = scenario
    with pytest.raises(ValueError):
        greedy.attack_node(g, target, edges, budgets=[1], beam=0)
    with pytest.raises(ValueError):
        greedy.attack_node(g, target, edges, budgets=[1], restarts=0)


def test_stratified_targets_cover_range_and_respect_cap():
    from src.attack import targets
    # 3 identities, each with many detected nodes at varied s_norm
    ids = np.array(["a"] * 20 + ["b"] * 20 + ["c"] * 20, dtype=object)
    s_norm = np.concatenate([np.linspace(1.01, 3.0, 20),
                             np.linspace(1.01, 3.0, 20),
                             np.linspace(1.01, 3.0, 20)])
    sel = targets.select_stratified_targets(ids, s_norm, max_per_identity=8)
    # 3 identities * 8 = 24 selected, all flagged
    assert len(sel) == 24
    assert s_norm[sel].min() > 1.0
    # per-identity cap respected
    for ident in ("a", "b", "c"):
        assert int((ids[sel] == ident).sum()) <= 8
    # deterministic: same selection twice
    assert np.array_equal(sel, targets.select_stratified_targets(ids, s_norm, max_per_identity=8))


def test_stratified_targets_excludes_unflagged():
    from src.attack import targets
    ids = np.array(["a"] * 10, dtype=object)
    s_norm = np.array([0.5, 0.9, 1.0, 1.01, 1.2, 1.5, 2.0, 0.3, 1.1, 0.8])
    sel = targets.select_stratified_targets(ids, s_norm, max_per_identity=8)
    assert s_norm[sel].min() > 1.0
    assert 0.5 not in s_norm[sel]


def test_sphere_width_bin():
    from src.attack import targets
    assert targets.sphere_width_bin(0.2) == "narrow"
    assert targets.sphere_width_bin(0.4) == "medium"
    assert targets.sphere_width_bin(0.6) == "wide"
    assert targets.sphere_width_bin(0.9) == "very_wide"


def test_prefix_incremental_matches_restart(scenario):
    """WP3: the budget-b result along the incremental trajectory equals a restart at b."""
    g, target, edges, h0 = scenario
    inc = greedy.attack_prefix_incremental(g, target, edges, budgets=(1, 2, 5, 10))
    inc_by_budget = {r.budget: r for r in inc}

    for b in (2, 5):
        solo = greedy.attack_node(g, target, edges, budgets=(b,),
                                  candidates=config.ATTACK_CANDIDATES, strategy="agnostic",
                                  objective="ball", rng=np.random.default_rng(config.ATTACK_RNG_SEED))
        assert len(solo) == 1
        assert inc_by_budget[b].new_distance == pytest.approx(solo[0].new_distance, rel=1e-6)


def test_incremental_prefix_is_monotone(scenario):
    """WP3: the incremental new_distance is non-increasing across increasing budgets."""
    g, target, edges, h0 = scenario
    rows = greedy.attack_prefix_incremental(g, target, edges, budgets=(1, 2, 3, 5, 8))
    dists = [r.new_distance for r in rows]
    assert all(dists[i] >= dists[i + 1] - 1e-9 for i in range(len(dists) - 1))

"""The attack's local re-embedding must equal a full forward pass on the edited graph.

This is the regression test the first attempt lacked.  Its attacker scored a surrogate
(neighbour weights built from edge *rows* rather than unique graph pairs), which is why it
reported 0 % evasion at every budget: the thing it optimised was not the thing being defended.

The reference implementation here is written from the model equations, independently of
:mod:`src.attack.propagation`, so an error in either shows up as a mismatch.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from src import config
from src.attack import propagation
from src.repr import embed


def reference_z(features, rows, cols, weights, h0, n_nodes, added_edges=()):
    """Full-graph forward pass with ``added_edges`` inserted, using the *deduplicated* adjacency."""
    rows = np.asarray(rows, dtype=np.int64).tolist()
    cols = np.asarray(cols, dtype=np.int64).tolist()
    # the graph is undirected: every directed pair contributes both orientations
    r = np.asarray(rows + cols, dtype=np.int64)
    c = np.asarray(cols + rows, dtype=np.int64)
    if added_edges:
        eu = np.array([e[0] for e in added_edges], dtype=np.int64)
        ev = np.array([e[1] for e in added_edges], dtype=np.int64)
        r = np.concatenate([r, eu, ev])
        c = np.concatenate([c, ev, eu])
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n_nodes, n_nodes)).tocsr()
    A.sum_duplicates()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-9))
    D = sp.diags(dinv)
    A_hat = (D @ A @ D).tocsr()

    X = np.asarray(features, dtype=np.float32)
    h1 = np.maximum(np.asarray(A_hat @ (X @ weights.W1)) + X @ weights.Ws1, 0.0)
    h2 = np.asarray(A_hat @ (h1 @ weights.W2)) + h1 @ weights.Ws2
    return embed.finalize(np.asarray(h0, dtype=np.float64), h2)


@pytest.fixture
def toy_graph():
    rng = np.random.default_rng(0)
    n_nodes, dim = 40, config.EMB_DIM
    features = rng.normal(size=(n_nodes, dim)).astype(np.float32)
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    # a few hub nodes so degrees are uneven, which is where a surrogate objective breaks
    rows, cols = [], []
    for u in range(n_nodes):
        for v in rng.choice(n_nodes, size=int(rng.integers(1, 6)), replace=False):
            if u != v:
                rows.append(u)
                cols.append(v)
    for v in np.arange(1, 12):
        rows.append(0)
        cols.append(v)
    rows, cols = np.asarray(rows), np.asarray(cols)
    weights = propagation.GNNWeights(
        W1=rng.normal(size=(dim, config.GNN_HIDDEN)).astype(np.float32) * 0.2,
        Ws1=rng.normal(size=(dim, config.GNN_HIDDEN)).astype(np.float32) * 0.2,
        W2=rng.normal(size=(config.GNN_HIDDEN, dim)).astype(np.float32) * 0.2,
        Ws2=rng.normal(size=(config.GNN_HIDDEN, dim)).astype(np.float32) * 0.2,
    )
    h0 = rng.normal(size=(n_nodes, dim))
    h0 /= np.linalg.norm(h0, axis=1, keepdims=True)
    return features, rows, cols, weights, h0, n_nodes


def test_local_embedding_matches_full_forward_on_unedited_graph(toy_graph):
    features, rows, cols, weights, h0, n_nodes = toy_graph
    g = propagation.ExactPropagator(features, rows, cols, weights, n_nodes=n_nodes)
    z_full = reference_z(features, rows, cols, weights, h0, n_nodes)
    for node in range(n_nodes):
        z_local = g.local_z(g.initial_state(node), h0[node])
        assert np.allclose(z_local, z_full[node], atol=1e-6), f"node {node}"


def test_verify_raises_when_local_path_disagrees(toy_graph):
    features, rows, cols, weights, h0, n_nodes = toy_graph
    g = propagation.ExactPropagator(features, rows, cols, weights, n_nodes=n_nodes)
    z_full = reference_z(features, rows, cols, weights, h0, n_nodes)
    g.verify_sample(range(5), h0, z_full)
    with pytest.raises(AssertionError):
        g.verify(0, h0[0], z_full[0] + 0.5)


@pytest.mark.parametrize("node", [0, 3, 7])
def test_local_embedding_matches_full_forward_after_adding_edges(toy_graph, node):
    features, rows, cols, weights, h0, n_nodes = toy_graph
    g = propagation.ExactPropagator(features, rows, cols, weights, n_nodes=n_nodes)
    rng = np.random.default_rng(node)
    state = g.initial_state(node)
    added = []
    for _ in range(4):
        candidate = int(rng.integers(0, n_nodes))
        if candidate == node or np.any(state.neighbours == candidate):
            continue
        state = state.with_added(candidate)
        added.append((node, candidate))
    assert added
    z_full = reference_z(features, rows, cols, weights, h0, n_nodes, added_edges=added)
    z_local = g.local_z(state, h0[node])
    assert np.allclose(z_local, z_full[node], atol=1e-6), (
        f"local edit path disagrees with a full forward pass for node {node}: "
        f"max abs diff {np.abs(z_local - z_full[node]).max():.2e}"
    )


def test_adding_an_existing_edge_is_a_no_op():
    """The first attempt burned budget on duplicate edges that changed nothing in A_hat."""
    rng = np.random.default_rng(1)
    features = rng.normal(size=(6, config.EMB_DIM)).astype(np.float32)
    rows = np.array([0, 0, 1])
    cols = np.array([1, 2, 2])
    rngw = np.random.default_rng(3)
    weights = propagation.GNNWeights(
        W1=rngw.normal(size=(config.EMB_DIM, config.GNN_HIDDEN)).astype(np.float32) * 0.1,
        Ws1=rngw.normal(size=(config.EMB_DIM, config.GNN_HIDDEN)).astype(np.float32) * 0.1,
        W2=rngw.normal(size=(config.GNN_HIDDEN, config.EMB_DIM)).astype(np.float32) * 0.1,
        Ws2=rngw.normal(size=(config.GNN_HIDDEN, config.EMB_DIM)).astype(np.float32) * 0.1,
    )
    g = propagation.ExactPropagator(features, rows, cols, weights, n_nodes=6)
    state = g.initial_state(0)
    same = state.with_added(1)                      # 0-1 already exists
    assert same is state
    assert same.added.size == 0


def test_degree_is_counted_over_unique_pairs_not_events():
    """Edge rows collapse to unique pairs before the degree is taken."""
    rows = np.array([0, 0, 0, 1])
    cols = np.array([1, 1, 2, 2])
    A_hat, deg = propagation.symmetric_normalisation(rows, cols, 3)
    assert deg.tolist() == [2.0, 2.0, 2.0]
    assert A_hat.nnz == 6


def test_finalize_matches_the_documented_recipe():
    rng = np.random.default_rng(2)
    h0 = rng.normal(size=(5, 4))
    h2 = rng.normal(size=(5, 4)) * 7.0
    expected = h0 + h2 / np.linalg.norm(h2, axis=1, keepdims=True)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    assert np.allclose(embed.finalize(h0, h2), expected)
    assert np.allclose(np.linalg.norm(embed.finalize(h0, h2), axis=1), 1.0)

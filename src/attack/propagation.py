"""Exact local re-embedding for the 2-layer GNN under graph edits.

This module exists because the first attempt's attacker optimised a *surrogate*.  Its
``local_embed`` weighted neighbours by ``1/sqrt(k * deg[v])`` where ``k`` was the number of edge
rows (events) rather than unique graph pairs, while the trained model uses

    A_hat[u, v] = 1 / sqrt(deg(u) * deg(v))       (symmetric, deduplicated)

Three consequences followed: adding an edge to an object the process already touches changes
nothing in ``A_hat`` yet consumed budget; every existing weight was mis-estimated; and the
reported 0 % evasion at every budget was therefore not evidence about the detector at all.

The model is

    P1  = A_hat @ (X @ W1) + X @ Ws1
    h1  = relu(P1)
    h2  = A_hat @ (h1 @ W2) + h1 @ Ws2
    z_u = normalize(h0_u + h2_u)

Adding the single edge ``u-v`` changes ``deg(u)`` and ``deg(v)`` by one, so exactly the ``A_hat``
entries in rows ``u`` and ``v`` change.  Consequently ``P1`` (hence ``h1``) changes for ``u``, for
``v``, and for every neighbour of ``u`` and of ``v``; and ``h2_u`` needs the *new* ``h1`` of
``u``'s neighbours.  With the pre-edit aggregates ``AXW1 = A_hat @ XW1`` and ``P1`` cached, this
costs ``O(deg(u) + deg(v))`` instead of a full 1.5 M-node forward pass:

    alpha_x      = sqrt(deg_old(x) / deg_new(x))
    h1_u_new     = relu(alpha_u * AXW1[u] + sum_{v new} A_new[u,v] * XW1[v] + X_u Ws1)
    h1_w_new     = relu(P1[w] + (A_old[w,u] * (alpha_u - 1)) * XW1[u])      w in N_old(u)
    h1_v_new     = relu(alpha_v * AXW1[v] + A_new[v,u] * XW1[u] + X_v Ws1)
    h2_u         = alpha_u * sum_{w in N_old(u)} A_old[u,w] * (h1_w_new @ W2)
                 + sum_{v new} A_new[u,v] * (h1_v_new @ W2)
                 + h1_u_new @ Ws2

:meth:`ExactPropagator.verify` routes the *unmodified* graph through this local path and asserts
it reproduces the model's own ``z``; that is the regression test the first attempt lacked.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .. import config
from ..repr.embed import finalize
from ..repr.gnn import as_numpy as gnn_as_numpy

EPS = 1e-9


def symmetric_normalisation(rows, cols, n_nodes: int) -> tuple[sp.csr_matrix, np.ndarray]:
    """``A_hat = D^-1/2 (A + A^T) D^-1/2`` over the *deduplicated* directed edge set.

    Returns ``(A_hat, deg)``.  Degree counts unique neighbours, which is the quantity the trained
    model used and the quantity the first attempt's attack got wrong.
    """
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    if rows.size:
        keep = (rows != cols) & (rows >= 0) & (cols >= 0)
        rows, cols = rows[keep], cols[keep]
        pairs = np.unique(np.stack([rows, cols], axis=1), axis=0)
        rows, cols = pairs[:, 0], pairs[:, 1]
    r = np.concatenate([rows, cols])
    c = np.concatenate([cols, rows])
    A = sp.coo_matrix((np.ones(len(r), dtype=np.float32), (r, c)),
                      shape=(n_nodes, n_nodes)).tocsr()
    A.sum_duplicates()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    dinv = 1.0 / np.sqrt(np.maximum(deg, EPS))
    D = sp.diags(dinv.astype(np.float32))
    return (D @ A @ D).tocsr(), deg


@dataclass
class GNNWeights:
    W1: np.ndarray
    Ws1: np.ndarray
    W2: np.ndarray
    Ws2: np.ndarray

    @classmethod
    def from_state(cls, state: dict) -> "GNNWeights":
        return cls(*(gnn_as_numpy(state[k]) for k in ("W1", "Ws1", "W2", "Ws2")))

    def as_state(self) -> dict:
        return {"W1": self.W1, "Ws1": self.Ws1, "W2": self.W2, "Ws2": self.Ws2}


@dataclass
class EditState:
    """A node's neighbour set, split into the graph's own edges and attacker-injected ones.

    ``added_tokens`` carries the etype/token of each injected edge (parallel to ``added``),
    so relation features can be re-extracted from the modified graph (Project A Section 6).
    """

    node: int
    original: np.ndarray
    added: np.ndarray
    added_tokens: np.ndarray | None = None

    def __post_init__(self):
        self.original = np.unique(np.asarray(self.original, dtype=np.int64))
        self.added = np.unique(np.asarray(self.added, dtype=np.int64))
        if self.added_tokens is not None:
            self.added_tokens = np.asarray(self.added_tokens, dtype=np.int64)
        if self.added.size:
            keep = ~np.isin(self.added, self.original) & (self.added != self.node)
            self.added = self.added[keep]
            if self.added_tokens is not None:
                self.added_tokens = self.added_tokens[keep]

    @property
    def neighbours(self) -> np.ndarray:
        return np.concatenate([self.original, self.added]).astype(np.int64)

    def with_added(self, new_neighbour: int, new_token: int | None = None) -> "EditState":
        if new_neighbour == self.node or np.any(self.original == new_neighbour) \
                or np.any(self.added == new_neighbour):
            return self
        new_added = np.append(self.added, new_neighbour)
        if self.added_tokens is not None or new_token is not None:
            cur_tokens = self.added_tokens if self.added_tokens is not None else np.array([], dtype=np.int64)
            new_tokens = np.append(cur_tokens, new_token if new_token is not None else 0)
            return EditState(self.node, self.original, new_added, new_tokens)
        return EditState(self.node, self.original, new_added)


class ExactPropagator:
    """Exact per-node re-embedding under additive edge edits."""

    def __init__(self, features: np.ndarray, rows, cols, weights: GNNWeights,
                 n_nodes: int | None = None):
        # weights may arrive as torch tensors straight from training; the numpy forward path
        # cannot matmul a tensor, so coerce once here
        self.weights = GNNWeights(*(gnn_as_numpy(w) for w in
                                   (weights.W1, weights.Ws1, weights.W2, weights.Ws2)))
        self.features = np.asarray(features, dtype=np.float32)
        self.n_nodes = int(n_nodes or self.features.shape[0])
        self.weights = weights
        self.A_hat, self.deg = symmetric_normalisation(rows, cols, self.n_nodes)
        self.XW1 = self.features @ weights.W1
        self.AXW1 = np.asarray(self.A_hat @ self.XW1, dtype=np.float32)
        self.P1 = self.AXW1 + self.features @ weights.Ws1
        self.h1 = np.maximum(self.P1, 0.0).astype(np.float32)
        self.h1W2 = self.h1 @ weights.W2

    # ------------------------------------------------------------------ whole graph
    def embed_all(self, h0: np.ndarray) -> np.ndarray:
        h2 = np.asarray(self.A_hat @ self.h1W2) + self.h1 @ self.weights.Ws2
        return finalize(np.asarray(h0, dtype=np.float64), h2)

    def row(self, node: int) -> tuple[np.ndarray, np.ndarray]:
        """Neighbour ids and ``A_hat`` weights of row ``node`` (the current graph)."""
        start, end = self.A_hat.indptr[node], self.A_hat.indptr[node + 1]
        return self.A_hat.indices[start:end].astype(np.int64), self.A_hat.data[start:end]

    def initial_state(self, node: int) -> EditState:
        neigh, _ = self.row(node)
        return EditState(node, neigh, np.array([], dtype=np.int64),
                         np.array([], dtype=np.int64))

    # ------------------------------------------------------------------ local update
    def local_z(self, state: EditState, h0: np.ndarray) -> np.ndarray:
        """Exact ``z_node`` after ``state.added`` edges are inserted into the graph.

        Adding ``node-v`` bumps ``deg(v)``, so *every* ``A_hat`` entry in column ``v`` changes - not
        only the row of ``node`` and of ``v``.  If ``v`` happens to be adjacent to one of ``node``'s
        own neighbours ``w``, then ``h1_w`` changes too and must feed into ``h2_node``.  Missing
        that second-order term is a silent attack failure, so the update is written generically over
        all changed rows instead of special-casing the first ring.
        """
        node = int(state.node)
        neigh, w_old = self.row(node)
        added = np.asarray(state.added, dtype=np.int64)
        XW1 = self.XW1
        W2 = self.weights.W2

        deg_node_old = float(self.deg[node])
        deg_node_new = deg_node_old + float(added.size)
        alpha_node = np.sqrt(deg_node_old / deg_node_new) if deg_node_old > 0 else 0.0

        # --- the edited node's own h1 ------------------------------------------------
        base = alpha_node * self.AXW1[node] + self.features[node] @ self.weights.Ws1
        w_to_added = np.zeros(0, dtype=np.float64)
        if added.size:
            deg_added_new = np.maximum(self.deg[added] + 1.0, EPS)
            w_to_added = 1.0 / np.sqrt(max(deg_node_new, EPS) * deg_added_new)
            base = base + (w_to_added[:, None] * XW1[added]).sum(axis=0)
        h1_node = np.maximum(base, 0.0)

        # --- deltas to ``P1`` for every other row whose A_hat entries moved -----------
        deltas: dict[int, np.ndarray] = {}

        def bump(row: int, vector: np.ndarray) -> None:
            deltas[row] = deltas.get(row, 0.0) + vector

        # column `node`: the edited node's existing neighbours each lose weight on [w, node]
        if neigh.size:
            for w, weight in zip(neigh, w_old):
                bump(int(w), (alpha_node - 1.0) * weight * XW1[node])

        for v in added:
            v = int(v)
            deg_v_old = float(self.deg[v])
            deg_v_new = deg_v_old + 1.0
            alpha_v = np.sqrt(deg_v_old / deg_v_new)
            row_v, w_v = self.row(v)
            # row v: its old entries shrink, and it gains an entry to `node`
            bump(v, ((alpha_v - 1.0) * w_v[:, None] * XW1[row_v]).sum(axis=0)
                 + (1.0 / np.sqrt(max(deg_v_new, EPS) * max(deg_node_new, EPS))) * XW1[node])
            # column v: every old neighbour u of v sees its entry [u, v] shrink
            if row_v.size:
                for u, weight in zip(row_v, w_v):
                    if int(u) == node:
                        continue
                    bump(int(u), (alpha_v - 1.0) * weight * XW1[v])

        def h1_of(row: int) -> np.ndarray:
            delta = deltas.get(int(row))
            return np.maximum(self.P1[row] + delta, 0.0) if delta is not None \
                else self.h1[row]

        # --- h2 for the edited node --------------------------------------------------
        h2_agg = np.zeros(self.h1W2.shape[1], dtype=np.float64)
        if neigh.size:
            h1_neigh = np.stack([h1_of(int(w)) for w in neigh])
            h2_agg += ((alpha_node * w_old)[:, None] * (h1_neigh @ W2)).sum(axis=0)
        if added.size:
            h1_added = np.stack([h1_of(int(v)) for v in added])
            h2_agg += (w_to_added[:, None] * (h1_added @ W2)).sum(axis=0)
        h2_node = h2_agg + h1_node @ self.weights.Ws2

        return finalize(np.asarray(h0, dtype=np.float64), h2_node)

    # ------------------------------------------------------------------ safety
    def verify(self, node: int, h0: np.ndarray, z_reference: np.ndarray,
               rtol: float = config.ATTACK_VERIFY_RTOL) -> float:
        """Assert the local path reproduces the model's ``z`` for an unedited node."""
        z_local = self.local_z(self.initial_state(node), h0)
        ref = np.asarray(z_reference, dtype=np.float64)
        denom = np.linalg.norm(ref) or 1.0
        error = float(np.linalg.norm(z_local - ref) / denom)
        if error > rtol:
            raise AssertionError(
                f"local re-embedding disagrees with the model for node {node}: relative error "
                f"{error:.2e} > rtol {rtol:.0e}. The attack would optimise the wrong objective."
            )
        return error

    def verify_sample(self, nodes, h0_all: np.ndarray, z_all: np.ndarray,
                      rtol: float = config.ATTACK_VERIFY_RTOL) -> dict:
        errors = {
            int(n): self.verify(int(n), h0_all[int(n)], z_all[int(n)], rtol=rtol)
            for n in nodes
        }
        worst = max(errors.values()) if errors else 0.0
        print(f"[attack.propagation] verified local re-embedding on {len(errors)} nodes, "
              f"worst relative error {worst:.2e}")
        return errors


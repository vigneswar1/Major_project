"""The 2-layer GNN with InfoNCE training (first attempt's Stage 3, cell 6).

Architecture (unchanged - 8 704 parameters, 32 -> 64 -> 32):

    h1 = relu(A_hat @ (X @ W1) + X @ Ws1)
    h2 =      A_hat @ (h1 @ W2) + h1 @ Ws2
    z  = normalize(h0 + h2)                      (h0 applied by :mod:`src.repr.embed`)

``A_hat`` is the symmetric normalised adjacency of the *deduplicated* directed edge set, and the
loss is InfoNCE over sampled true edges with ``GNN_NEGATIVES`` random negatives at temperature
``GNN_TAU``.

Two deliberate changes from the first attempt:

* seeding is explicit and identical across seeds *including* ``np.random.seed``, so a multi-seed
  run varies only what it is meant to vary (the previous single-seed run did not seed numpy);
* the forward pass and the training loop are importable functions, so the attack can reuse the
  exact same propagation without a second implementation to drift out of sync.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import config


@dataclass
class GNN:
    W1: np.ndarray
    Ws1: np.ndarray
    W2: np.ndarray
    Ws2: np.ndarray

    @property
    def state(self) -> dict[str, np.ndarray]:
        return {"W1": self.W1, "Ws1": self.Ws1, "W2": self.W2, "Ws2": self.Ws2}

    def n_params(self) -> int:
        # ``.size`` on a torch tensor is a method, not an attribute - use ``numel`` when present
        return int(sum(int(v.numel()) if hasattr(v, "numel") else np.asarray(v).size
                       for v in self.state.values()))


def init_gnn(seed: int = config.PRIMARY_SEED, d_in: int = config.EMB_DIM,
             d_hidden: int = config.GNN_HIDDEN, d_out: int = config.EMB_DIM,
             torch_module=None) -> GNN:
    """Initialise weights exactly as the first attempt did (scaled normal, requires_grad)."""
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    make = lambda a, b: (torch.randn(a, b) * (2.0 / np.sqrt(a))).requires_grad_()  # noqa: E731
    return GNN(W1=make(d_in, d_hidden), Ws1=make(d_in, d_hidden),
               W2=make(d_hidden, d_out), Ws2=make(d_hidden, d_out))


def forward_torch(gnn: GNN, A_t, X_t):
    """``normalize(h2)``; ``h0`` is added outside because it is per observation, not per node."""
    import torch
    import torch.nn.functional as F

    def _mm(mat, right):
        return torch.sparse.mm(mat, right)

    h1 = F.relu(_mm(A_t, X_t @ gnn.W1) + X_t @ gnn.Ws1)
    h2 = _mm(A_t, h1 @ gnn.W2) + h1 @ gnn.Ws2
    return F.normalize(h2, dim=1)


def torch_sparse_csr(A, device: str = "cpu"):
    """Convert a scipy CSR matrix to a torch sparse-CSR tensor."""
    import torch

    return torch.sparse_csr_tensor(
        torch.tensor(A.indptr.astype(np.int64), device=device),
        torch.tensor(A.indices.astype(np.int64), device=device),
        torch.tensor(A.data.astype(np.float32), device=device),
        size=A.shape,
    )


def info_nce_loss(h2, rows, cols, batch: int = config.GNN_BATCH_EDGES,
                  negatives: int = config.GNN_NEGATIVES, tau: float = config.GNN_TAU,
                  generator=None):
    """One InfoNCE batch: 1 true edge vs ``negatives`` random nodes, cross-entropy."""
    import torch
    import torch.nn.functional as F

    h2 = torch.as_tensor(h2)
    rows = torch.as_tensor(rows, dtype=torch.long)
    cols = torch.as_tensor(cols, dtype=torch.long)

    n_nodes = h2.shape[0]
    n_edges = rows.numel()
    idx = torch.randint(0, n_edges, (min(batch, n_edges),), device=h2.device, generator=generator)
    u = rows[idx]
    v = cols[idx]
    z_u, z_v = h2[u], h2[v]
    positive = (z_u * z_v).sum(1) / tau
    neg_idx = torch.randint(0, n_nodes, (z_u.shape[0], negatives), device=h2.device,
                            generator=generator)
    negative = torch.bmm(z_u.unsqueeze(1), h2[neg_idx].transpose(1, 2)).squeeze(1) / tau
    logits = torch.cat([positive.unsqueeze(1), negative], dim=1)
    labels = torch.zeros(z_u.shape[0], dtype=torch.long, device=h2.device)
    return F.cross_entropy(logits, labels)


def train_gnn(features: np.ndarray, A, rows, cols, seed: int = config.PRIMARY_SEED,
              steps: int = config.GNN_STEPS, lr: float = config.GNN_LR,
              device: str | None = None, verbose: bool = True,
              log_every: int = 50) -> tuple[GNN, list[float]]:
    """Train the GNN and return ``(gnn, loss_history)``.

    Determinism: python/numpy/torch seeds all come from ``seed``; a caller that wants bitwise
    repeatability must also pin ``torch.use_deterministic_algorithms`` (not done, because the
    first attempt's runs were not bitwise reproducible either and pretending otherwise would be
    misleading).
    """
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    X = torch.tensor(np.asarray(features, dtype=np.float32), device=device)
    A_t = torch_sparse_csr(A, device=device)
    rows_t = torch.tensor(np.asarray(rows, dtype=np.int64), device=device)
    cols_t = torch.tensor(np.asarray(cols, dtype=np.int64), device=device)

    gnn = init_gnn(seed)
    # detach() before .to(device): .to() on a tensor that already requires_grad
    # returns a non-leaf tensor, which cannot be an optimizer parameter.
    gnn = GNN(*[p.detach().to(device).requires_grad_(True) for p in gnn.state.values()])
    opt = torch.optim.Adam(list(gnn.state.values()), lr=lr)

    history: list[float] = []
    for step in range(steps):
        h2 = forward_torch(gnn, A_t, X)
        loss = info_nce_loss(h2, rows_t, cols_t)
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(float(loss.item()))
        if verbose and (step % log_every == 0 or step == steps - 1):
            print(f"  [gnn seed={seed}] step {step:3d} loss {history[-1]:.4f}", flush=True)

    gnn = GNN(*[p.detach().cpu().numpy() for p in gnn.state.values()])
    return gnn, history


def embed_all(gnn: GNN, features: np.ndarray, A) -> np.ndarray:
    """Raw node-level ``h2`` for every node, in numpy (no torch needed).

    Deliberately *unnormalised*: ``src.repr.embed.finalize`` owns the ``normalize(h0 +
    normalize(h2))`` step, so the training objective and the scoring path cannot drift apart.
    """
    W1, Ws1, W2, Ws2 = (as_numpy(v) for v in (gnn.W1, gnn.Ws1, gnn.W2, gnn.Ws2))
    X = np.asarray(features, dtype=np.float32)
    h1 = np.maximum(np.asarray(A @ (X @ W1)) + X @ Ws1, 0.0)
    return (np.asarray(A @ (h1 @ W2)) + h1 @ Ws2).astype(np.float32)


def as_numpy(weight) -> np.ndarray:
    """Tensors arrive from ``train_gnn`` before detaching; convert them for the numpy paths."""
    if hasattr(weight, "detach"):
        return weight.detach().cpu().numpy().astype(np.float32)
    return np.asarray(weight, dtype=np.float32)

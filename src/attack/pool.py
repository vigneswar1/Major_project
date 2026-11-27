"""Benign edge pools the attacker may draw from (AGENT_INSTRUCTIONS 2.5).

Threat model: the attacker may only ADD benign events typical of the claimed identity.  Two pools:

``agnostic``
    every ``(object node, token)`` pair observed on *any* benign reference process.

``aware``
    only pairs observed on benign reference processes of the *claimed identity* ``c`` - this is
    what makes the attack identity-aware and is the population no prior attack targets.

A pool is a set of *unique object nodes* with an associated token, so an injected edge is a real
graph edit (deduplicated), not another duplicate event row.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import config


@dataclass
class EdgePool:
    """Unique ``(object_node, token_id)`` candidates, plus a draw helper."""

    objects: np.ndarray
    tokens: np.ndarray
    name: str = "pool"

    @property
    def size(self) -> int:
        return int(self.objects.size)

    def __len__(self) -> int:
        return self.size

    def sample(self, rng: np.random.Generator, k: int) -> list[tuple[int, int]]:
        """``k`` distinct candidate draws (with replacement across draws, as greedy search does)."""
        if self.size == 0:
            return []
        k = min(int(k), self.size)
        idx = rng.choice(self.size, size=k, replace=False)
        return [(int(self.objects[i]), int(self.tokens[i])) for i in idx]

    def summary(self) -> dict:
        return {"name": self.name, "size": self.size}


def build_pool(object_nodes, token_ids, subject_nodes, allowed_subjects) -> EdgePool:
    """Collect the unique ``(obj1, token)`` pairs emitted by ``allowed_subjects``."""
    obj = np.asarray(object_nodes, dtype=np.int64)
    tok = np.asarray(token_ids, dtype=np.int64)
    subj = np.asarray(subject_nodes, dtype=np.int64)
    allowed = np.asarray(allowed_subjects, dtype=np.int64)
    mask = np.isin(subj, allowed) & (obj >= 0)
    obj, tok = obj[mask], tok[mask]
    if obj.size == 0:
        return EdgePool(np.array([], dtype=np.int64), np.array([], dtype=np.int64))
    # one token per object keeps the pool a set of distinct graph edits
    order = np.lexsort((tok, obj))
    obj, tok = obj[order], tok[order]
    first = np.concatenate([[True], obj[1:] != obj[:-1]])
    return EdgePool(obj[first], tok[first])


def build_pools(object_nodes, token_ids, subject_nodes, benign_nodes_by_identity: dict) -> dict:
    """Build the ``agnostic`` pool plus one ``aware`` pool per identity.

    ``benign_nodes_by_identity`` maps identity -> node ids of benign *reference* processes only,
    which keeps the attacker inside its declared capability: events drawn from benign history of
    the claimed identity, never from the attack traffic itself.
    """
    all_benign = np.array(sorted({int(n) for nodes in benign_nodes_by_identity.values() for n in nodes}),
                          dtype=np.int64)
    pools = {"agnostic": build_pool(object_nodes, token_ids, subject_nodes, all_benign)}
    aware = {}
    for identity, nodes in benign_nodes_by_identity.items():
        if len(nodes) == 0:
            continue
        pool = build_pool(object_nodes, token_ids, subject_nodes, np.asarray(nodes, dtype=np.int64))
        if pool.size:
            pool.name = f"aware:{identity}"
            aware[str(identity)] = pool
    pools["aware"] = aware
    return pools


def budgets_for(n_events: int, fixed=config.ATTACK_FIXED_BUDGETS,
                fracs=config.ATTACK_BUDGET_FRACS, cap: int = config.ATTACK_BUDGET_CAP) -> list[int]:
    """Fixed-budget grid merged with degree-scaled fractions, deduplicated and sorted."""
    scaled = [min(cap, max(1, int(round(f * n_events)))) for f in fracs]
    return sorted({int(b) for b in list(fixed) + scaled})

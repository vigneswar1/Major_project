"""Greedy additive mimicry attack (AGENT_INSTRUCTIONS 2.5, 6).

At each step, draw ``CANDIDATES`` candidate edges from the pool, re-embed the node exactly with
:class:`~src.attack.propagation.ExactPropagator`, keep the candidate that most reduces the score of
the *claimed identity's* detector, and repeat to budget ``k``.

Two objectives are supported because the first attempt conflated them:

``ball``        minimise ``||z - mu_c|| / R_c`` (the detector actually attacked)
``ellipsoid``   minimise the Mahalanobis distance ``sqrt((z-mu_c)^T P_c (z-mu_c))``

and two pool strategies (``agnostic`` / ``aware``) as specified in 2.5.  The search is black-box
and greedy: no gradients, only forward evaluations through the trained model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import config
from .pool import EdgePool
from .propagation import EditState, ExactPropagator


@dataclass
class Target:
    """One attack node and the geometry it is scored against."""

    node: int
    identity: str
    h0: np.ndarray
    mu: np.ndarray
    radius: float
    prec: np.ndarray | None = None


@dataclass
class AttackRow:
    node: int
    identity: str
    strategy: str
    objective: str
    budget: int
    n_events: int
    original_distance: float
    original_snorm: float
    new_distance: float
    new_snorm: float
    displacement: float
    injected_objects: int
    halted: bool = False

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _score(g: ExactPropagator, target: Target, state: EditState, objective: str) -> tuple[float, np.ndarray]:
    z = g.local_z(state, target.h0)
    diff = z - target.mu
    if objective == "ellipsoid" and target.prec is not None:
        value = float(np.sqrt(max(float(diff @ target.prec @ diff), 0.0)))
    else:
        value = float(np.linalg.norm(diff))
    return value, z


def attack_node(g: ExactPropagator, target: Target, pool: EdgePool, budgets,
                strategy: str = "agnostic", objective: str = "ball",
                candidates: int = config.ATTACK_CANDIDATES,
                rng: np.random.Generator | None = None) -> list[AttackRow]:
    """Run the cumulative-budget greedy attack on one node and return one row per budget."""
    rng = rng or np.random.default_rng(config.ATTACK_RNG_SEED)
    state = g.initial_state(target.node)
    orig_dist, orig_z = _score(g, target, state, objective)
    orig_snorm = orig_dist / max(target.radius, config.RADIUS_FLOOR)

    rows: list[AttackRow] = []
    done = 0
    for budget in sorted({int(b) for b in budgets if int(b) > 0}):
        halted = False
        while done < budget:
            best = None
            for obj, _token in pool.sample(rng, candidates):
                trial = state.with_added(int(obj))
                if trial is state:
                    continue                        # duplicate of an existing edge: no graph edit
                value, z = _score(g, target, trial, objective)
                if best is None or value < best[0]:
                    best = (value, trial, z)
            if best is None:
                halted = True                        # pool exhausted: every candidate already an edge
                break
            state = best[1]
            done += 1
        value, z = _score(g, target, state, objective)
        rows.append(AttackRow(
            node=target.node, identity=target.identity, strategy=strategy, objective=objective,
            budget=int(budget), n_events=0,
            original_distance=float(orig_dist), original_snorm=float(orig_snorm),
            new_distance=float(value), new_snorm=float(value / max(target.radius, config.RADIUS_FLOOR)),
            displacement=float(np.linalg.norm(z - orig_z)),
            injected_objects=int(state.added.size), halted=bool(halted),
        ))
    return rows

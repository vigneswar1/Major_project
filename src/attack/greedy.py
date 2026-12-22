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
    added_objects: tuple = ()       # object IDs injected at this budget (relation re-extraction)
    added_tokens: tuple = ()        # etype tokens of injected edges (relation re-extraction)
    new_ball_snorm: float = 0.0     # ball s_norm of the modified embedding (S_emb for Project A)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["added_objects"] = list(self.added_objects)
        d["added_tokens"] = list(self.added_tokens)
        return d


def _score(g: ExactPropagator, target: Target, state: EditState, objective: str) -> tuple[float, np.ndarray]:
    z = g.local_z(state, target.h0)
    diff = z - target.mu
    if objective == "ellipsoid" and target.prec is not None:
        value = float(np.sqrt(max(float(diff @ target.prec @ diff), 0.0)))
    else:
        value = float(np.linalg.norm(diff))
    return value, z


def _state_key(state: EditState) -> tuple:
    """Hashable identity of an edit state, used to de-duplicate beam expansions."""
    return (int(state.node), tuple(int(x) for x in state.added))


def _expand_beam(g: ExactPropagator, target: Target, beam: list[tuple[float, EditState, np.ndarray]],
                 pool: EdgePool, candidates: int, objective: str, rng: np.random.Generator,
                 ) -> list[tuple[float, EditState, np.ndarray]]:
    """One beam-search step: expand every state in the beam and keep the ``len(beam)`` best.

    Each state in the beam is expanded by sampling ``candidates`` edges; all resulting edits are
    scored through the exact propagator and the lowest-scoring states survive.  This is a strict
    generalisation of single greedy (``beam == 1``): it explores several partial edit sets in
    parallel and avoids committing to a locally-optimal first edge that a wider search would avoid.
    """
    if not beam:
        return []
    scored: dict[tuple, tuple[float, EditState, np.ndarray]] = {}
    for _value, state, _z in beam:
        for obj, token in pool.sample(rng, candidates):
            trial = state.with_added(int(obj), int(token))
            if trial is state:
                continue                          # duplicate of an existing edge: no graph edit
            value, z = _score(g, target, trial, objective)
            key = _state_key(trial)
            if key not in scored or value < scored[key][0]:
                scored[key] = (value, trial, z)
    ranked = sorted(scored.values(), key=lambda t: t[0])
    return ranked[: max(1, len(beam))]


def attack_node(g: ExactPropagator, target: Target, pool: EdgePool, budgets,
                strategy: str = "agnostic", objective: str = "ball",
                candidates: int = config.ATTACK_CANDIDATES,
                beam: int = 1,
                restarts: int = 1,
                rng: np.random.Generator | None = None) -> list[AttackRow]:
    """Run the cumulative-budget attack on one node and return one row per budget.

    ``beam`` widens the search: instead of committing to the single best edge at each step, the
    ``beam`` best partial edit-sets are kept and expanded together.  ``restarts`` runs the whole
    attack several times from fresh draws and keeps the best trajectory, escaping the random-seed
    local optima a single greedy pass can get stuck in.  ``beam == 1`` and ``restarts == 1``
    reproduce the original single-greedy behaviour exactly.
    """
    if beam < 1:
        raise ValueError("beam must be >= 1")
    if restarts < 1:
        raise ValueError("restarts must be >= 1")
    rng = rng or np.random.default_rng(config.ATTACK_RNG_SEED)
    budget_grid = sorted({int(b) for b in budgets if int(b) > 0})

    state = g.initial_state(target.node)
    orig_dist, orig_z = _score(g, target, state, objective)
    orig_snorm = orig_dist / max(target.radius, config.RADIUS_FLOOR)

    best_rows: list[AttackRow] | None = None
    for _restart in range(restarts):
        beam_states: list[tuple[float, EditState, np.ndarray]] = [(orig_dist, state, orig_z)]
        done = 0
        rows: list[AttackRow] = []
        for budget in budget_grid:
            prev_beam = beam_states
            halted = False
            while done < budget:
                if not beam_states:
                    halted = True                   # pool exhausted on every beam branch
                    break
                expanded = _expand_beam(g, target, beam_states, pool, candidates,
                                        objective, rng)
                if not expanded:
                    halted = True                   # every candidate was already an edge
                    break
                beam_states = expanded
                done += 1
            if not beam_states:                      # pool exhausted before reaching this budget
                beam_states = prev_beam
            # record the best state reached at this budget (lowest score = closest to centroid)
            value, best_state, z_state = min(beam_states, key=lambda t: t[0])
            added_objs = tuple(int(x) for x in best_state.added) if best_state.added is not None else ()
            added_toks = tuple(int(x) for x in best_state.added_tokens) if best_state.added_tokens is not None else ()
            # ball s_norm of the modified embedding (S_emb for Project A's combined score)
            ball_dist = float(np.linalg.norm(z_state - target.mu))
            new_ball_snorm = ball_dist / max(target.radius, config.RADIUS_FLOOR)
            rows.append(AttackRow(
                node=target.node, identity=target.identity, strategy=strategy, objective=objective,
                budget=int(budget), n_events=0,
                original_distance=float(orig_dist), original_snorm=float(orig_snorm),
                new_distance=float(value), new_snorm=float(value / max(target.radius, config.RADIUS_FLOOR)),
                displacement=float(np.linalg.norm(z_state - orig_z)),
                injected_objects=int(best_state.added.size),
                added_objects=added_objs,
                added_tokens=added_toks,
                new_ball_snorm=float(new_ball_snorm),
                halted=bool(halted),
            ))
        if best_rows is None or rows[-1].new_distance < best_rows[-1].new_distance:
            best_rows = rows
    assert best_rows is not None
    return best_rows


def attack_prefix_incremental(g: ExactPropagator, target: Target, pool: EdgePool,
                              budgets=config.ATTACK_FIXED_BUDGETS, candidates=config.ATTACK_CANDIDATES,
                              strategy="agnostic", objective="ball",
                              rng: np.random.Generator | None = None) -> list[AttackRow]:
    """Greedy attack evaluated at **prefix-incremental** budgets on one trajectory.

    The attack walks the budget grid in increasing order and records the score reached at each
    budget, so budget ``b`` reuses the exact edit-set built by the earlier, smaller budgets
    (``new_distance(b)`` is the score along one continuous greedy trajectory).  This is the
    deterministic prefix-incremental evaluation WP3 requires: the budget-``b`` result is a strict
    prefix of the budget-``b'`` trajectory for ``b <= b'``.
    """
    return attack_node(g, target, pool, budgets=budgets, candidates=candidates,
                       strategy=strategy, objective=objective, beam=1, restarts=1, rng=rng)

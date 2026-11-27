"""Stratified target selection for the attack evaluation (WP3).

v1 evaluated only ~3 nodes per seed (7 of the top-10 evasion-capacity identities had zero test
attacks, and a 1-node-per-identity cap picked only the single most-anomalous giant-degree outlier).
That is not a statistically meaningful sample.  This module draws a **deterministic stratified**
sample of baseline-detected attack nodes so the evasion rate is computed over a representative
subset spanning every sphere-width bin and the full range of detected anomalousness.

Policy:
  * the population is every attack node that was **flagged at baseline** (``s_norm > 1.0``);
  * per identity, take **up to ``max_per_identity``** nodes at deterministic ``s_norm`` quantiles
    (boundary-adjacent, median, extreme) rather than a single outlier;
  * the selection is deterministic (no RNG) so it is reproducible across runs.
"""
from __future__ import annotations

import numpy as np

#: Default per-identity cap; the feedback targets ~35-45 nodes/seed across 13-15 identities.
DEFAULT_MAX_PER_IDENTITY = 8


def _quantile_positions(n: int, k: int) -> list[int]:
    """``k`` deterministic index positions spanning ``[0, n)`` (boundary, median, extreme)."""
    if n <= 0:
        return []
    if n <= k:
        return list(range(n))
    # evenly spaced, rounded, deduplicated, sorted
    pos = sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)}) if k > 1 else [0]
    return [p for p in pos if 0 <= p < n]


def select_stratified_targets(identities, s_norm, n_events=None, radii=None,
                              max_per_identity: int = DEFAULT_MAX_PER_IDENTITY,
                              flagged_threshold: float = 1.0) -> np.ndarray:
    """Return the indices of a deterministic stratified sample of detected attack nodes.

    ``identities`` / ``s_norm`` / ``n_events`` / ``radii`` are per-node arrays aligned with the
    candidate population.  Only nodes with ``s_norm > flagged_threshold`` (baseline-detected) are
    eligible.  Within each identity the eligible nodes are sorted by ``s_norm`` and up to
    ``max_per_identity`` are taken at deterministic quantile positions.  The returned index array is
    sorted by identity then ``s_norm`` for stable downstream ordering.
    """
    ids = np.asarray(identities, dtype=object)
    snorm = np.asarray(s_norm, dtype=np.float64).ravel()
    if ids.shape[0] != snorm.shape[0]:
        raise ValueError("identities and s_norm differ in length")
    eligible = snorm > float(flagged_threshold)
    selected: list[int] = []
    for identity in np.unique(ids[eligible]):
        mask = eligible & (ids == identity)
        nodes = np.flatnonzero(mask)
        order = nodes[np.argsort(snorm[nodes], kind="stable")]
        positions = _quantile_positions(len(order), max_per_identity)
        selected.extend(int(order[p]) for p in positions)
    return np.array(sorted(selected), dtype=np.int64)


def sphere_width_bin(radius: float, edges=(0.30, 0.50, 0.75)) -> str:
    """Bucket a radius ``R_c`` into the four sphere-width bins used by the audit."""
    r = float(radius)
    if r <= edges[0]:
        return "narrow"
    if r <= edges[1]:
        return "medium"
    if r <= edges[2]:
        return "wide"
    return "very_wide"


def bin_coverage(identities, s_norm, radii, flagged_threshold: float = 1.0) -> dict:
    """Count selected-eligible nodes per sphere-width bin (diagnostic for the audit)."""
    ids = np.asarray(identities, dtype=object)
    snorm = np.asarray(s_norm, dtype=np.float64).ravel()
    rad = np.asarray(radii, dtype=np.float64).ravel()
    eligible = snorm > float(flagged_threshold)
    out: dict[str, int] = {"narrow": 0, "medium": 0, "wide": 0, "very_wide": 0, "unknown": 0}
    for ident in np.unique(ids[eligible]):
        m = eligible & (ids == ident)
        r = float(np.median(rad[m])) if np.isfinite(rad[m]).any() else float("nan")
        bin_name = sphere_width_bin(r) if np.isfinite(r) else "unknown"
        out[bin_name] += int(m.sum())
    return out

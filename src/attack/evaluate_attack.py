"""Strict evasion accounting (AGENT_INSTRUCTIONS 2.6) - do not simplify this.

Two rules make an evasion number credible, and the first attempt got both wrong:

1. **Denominator.**  Only attack nodes that were FLAGGED at baseline can be evaded.  A node already
   inside its sphere contributes nothing to the attack's success and must be excluded from the
   denominator (including it inflates or deflates the rate depending on the detector's recall).

2. **Definition.**  ``evaded == flagged_before and not flagged_after``, evaluated at the *same*
   identity's threshold, within budget ``k``.

Additionally the injected benign edges are tracked separately from the node's original malicious
endpoints, because renewed coverage of a padded process is not evasion.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import config


@dataclass
class EvasionRecord:
    node: int
    identity: str
    strategy: str
    budget: int
    flagged_before: bool
    flagged_after: bool
    original_flag: bool          # pre-attack flag from the model's own z (cross-check)
    injected_objects: int

    @property
    def evaded(self) -> bool:
        return bool(self.flagged_before and not self.flagged_after)


def score_to_flag(score, threshold) -> np.ndarray:
    """A row is flagged when its (normalised) score exceeds its identity's threshold."""
    return np.asarray(score, dtype=np.float64) > np.asarray(threshold, dtype=np.float64)


def evasion_records(scores_before, scores_after, thresholds, nodes, identities, strategies,
                    budgets, flagged_before=None, injected=None) -> pd.DataFrame:
    """Assemble the per-node / per-budget / per-strategy table used by every attack figure."""
    s_before = np.asarray(scores_before, dtype=np.float64).ravel()
    s_after = np.asarray(scores_after, dtype=np.float64).ravel()
    thr = np.asarray(thresholds, dtype=np.float64).ravel()
    if not (len(s_before) == len(s_after) == len(thr)):
        raise ValueError("scores_before, scores_after and thresholds must be the same length")

    flagged_after = score_to_flag(s_after, thr)
    if flagged_before is None:
        flagged_before = score_to_flag(s_before, thr)
    flagged_before = np.asarray(flagged_before, dtype=bool)

    frame = pd.DataFrame({
        "node": np.asarray(nodes),
        "identity": np.asarray(identities, dtype=object),
        "strategy": np.asarray(strategies, dtype=object),
        "budget": np.asarray(budgets, dtype=np.int64),
        "score_before": s_before,
        "score_after": s_after,
        "threshold": thr,
        "flagged_before": flagged_before,
        "flagged_after": flagged_after,
        "injected_objects": np.asarray(injected if injected is not None
                                       else np.zeros(len(s_before)), dtype=np.int64),
    })
    frame["eligible"] = frame["flagged_before"]              # rule 2.6: denominator
    frame["evaded"] = frame["eligible"] & (~frame["flagged_after"])
    return frame


def evasion_summary(frame: pd.DataFrame, group_by=("strategy", "budget")) -> pd.DataFrame:
    """Per-group evasion rate with an explicit denominator and a Wilson interval."""
    group_by = list(group_by)
    if frame.empty or not set(group_by).issubset(frame.columns):
        return pd.DataFrame(columns=[*group_by, "n_nodes", "n_eligible", "n_evaded",
                                     "evasion_rate", "ci_low", "ci_high", "n_ineligible",
                                     "mean_score_before", "mean_score_after", "mean_displacement"])
    rows = []
    for key, grp in frame.groupby(group_by, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        eligible = int(grp["eligible"].sum())
        evaded = int(grp["evaded"].sum())
        rate, low, high = wilson_interval(evaded, eligible)
        rows.append({
            **dict(zip(group_by, key)),
            "n_nodes": int(len(grp)),
            "n_eligible": eligible,
            "n_evaded": evaded,
            "evasion_rate": rate,
            "ci_low": low,
            "ci_high": high,
            "n_ineligible": int(len(grp) - eligible),
            "mean_score_before": float(grp["score_before"].mean()),
            "mean_score_after": float(grp["score_after"].mean()),
            "mean_displacement": float((grp["threshold"] * (grp["score_before"] - grp["score_after"])).abs().mean()),
        })
    return pd.DataFrame(rows).sort_values(group_by).reset_index(drop=True)


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Point estimate and Wilson score interval; ``(nan, nan, nan)`` when there is no denominator."""
    if trials <= 0:
        return float("nan"), float("nan"), float("nan")
    p = successes / trials
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return float(p), float(max(centre - half, 0.0)), float(min(centre + half, 1.0))


def evasion_vs_sphere_width(frame: pd.DataFrame, radii: dict, edges=(0.0, 1.0, 2.0, np.inf)) -> pd.DataFrame:
    """Evasion by sphere width bucket - the vulnerability-map claim, measured not assumed."""
    df = frame.copy()
    df["radius"] = df["identity"].map(lambda i: radii.get(str(i), np.nan))
    labels = []
    for low, high in zip(edges[:-1], edges[1:]):
        labels.append(f"[{low:.1f},{high:.1f})" if np.isfinite(high) else f">={low:.1f}")
    df["radius_bucket"] = pd.cut(df["radius"], bins=list(edges), labels=labels, right=False)
    return evasion_summary(df, group_by=("strategy", "radius_bucket"))


def check_accounting(frame: pd.DataFrame) -> dict:
    """Invariants that must hold for the table to be publishable (also unit-tested)."""
    problems = {}
    if (frame["evaded"] & ~frame["flagged_before"]).any():
        problems["evaded_without_baseline_flag"] = int((frame["evaded"] & ~frame["flagged_before"]).sum())
    if (frame["eligible"] != frame["flagged_before"]).any():
        problems["denominator_mismatch"] = int((frame["eligible"] != frame["flagged_before"]).sum())
    if frame["evaded"].any():
        bad = frame["evaded"] & frame["flagged_after"]
        if bad.any():
            problems["evaded_but_still_flagged"] = int(bad.sum())
    return {"ok": not problems, "problems": problems,
            "n_rows": int(len(frame)), "n_eligible": int(frame["eligible"].sum())}


# -- helper for notebooks: build the evasion frame from AttackRow dicts or EvasionRecords ----
def records_to_dataframe(records) -> pd.DataFrame:
    """Build the evasion table from ``AttackRow.to_dict()`` dicts or ``EvasionRecord`` objects.

    The notebooks pass ``r.to_dict()`` dicts (from :class:`src.attack.greedy.AttackRow`), which
    carry ``original_snorm`` / ``new_snorm`` rather than pre-computed flags.  Flags are derived
    here from ``config.FLAG_THRESHOLD`` so the accounting rules (denominator = flagged_before,
    evaded = flagged_before and not flagged_after) are applied consistently.
    """
    rows = []
    for r in records:
        if isinstance(r, dict):
            s_before = float(r["original_snorm"])
            s_after = float(r["new_snorm"])
            flagged_before = bool(s_before > config.FLAG_THRESHOLD)
            flagged_after = bool(s_after > config.FLAG_THRESHOLD)
            rows.append({
                "node": r["node"], "identity": r["identity"], "strategy": r["strategy"],
                "budget": r["budget"], "score_before": s_before, "score_after": s_after,
                "threshold": float(config.FLAG_THRESHOLD),
                "flagged_before": flagged_before, "flagged_after": flagged_after,
                "eligible": flagged_before, "evaded": flagged_before and not flagged_after,
                "injected_objects": r.get("injected_objects", 0),
            })
        else:
            rows.append({
                "node": r.node, "identity": r.identity, "strategy": r.strategy, "budget": r.budget,
                "flagged_before": r.flagged_before, "flagged_after": r.flagged_after,
                "eligible": r.flagged_before, "evaded": r.evaded,
                "injected_objects": r.injected_objects,
            })
    return pd.DataFrame(rows)


DEFAULT_BUDGETS = config.ATTACK_FIXED_BUDGETS

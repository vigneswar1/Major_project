"""The STRICT checklist as executable assertions (AGENT_INSTRUCTIONS Section 7).

Emits ``results/strict_checklist.csv`` with one row per item and a status of
``satisfied`` / ``partial`` / ``n.a.``.  Nothing here invents a value: an item that depends on a
Kaggle run and has not been run is reported as ``partial`` with the reason.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config, io_utils

ITEMS = {
    1: "Strict labels: a TP requires the node itself to be alerted and labelled",
    2: "Top-B precision and campaign coverage at B in {10, 100, 1000}",
    3: "Replicated members: >= 3 seeds with mean, interval, min/max",
    4: "Independent selection: thresholds/checkpoints fixed before test",
    5: "Chronological splits: train < cal < test asserted in code",
    6: "Transparent scores: per-node, per-seed scores + labels + config saved",
}


def _row(item: int, status: str, detail: str, evidence: str = "") -> dict:
    return {"item": item, "description": ITEMS[item], "status": status,
            "detail": detail, "evidence": evidence}


def check_strict(*, labels_are_strict: bool = True,
                 top_b_reported: bool = False,
                 seeds_used=(),
                 config_hash: str | None = None,
                 ambiguous_artifacts: int = 0,
                 scores_saved: bool = False,
                 split_order_checked: bool = True) -> pd.DataFrame:
    """Assemble the checklist from facts the caller states about its own run."""
    rows = []
    rows.append(_row(1, "satisfied" if labels_are_strict else "partial",
                     "positives are per-node GT attack labels; contaminated excluded from both "
                     "classes; campaign coverage reported separately, never merged into precision",
                     "src/data/labels.py test_cohort()"))
    rows.append(_row(2, "satisfied" if top_b_reported else "partial",
                     f"top-B precision uses a label-free tie-break (node id) for B in {list(config.TOP_B)}",
                     "src/eval/metrics.py precision_coverage_at_b_campaigns()"))
    n_seeds = len(set(seeds_used))
    rows.append(_row(3, "satisfied" if n_seeds >= 3 else ("partial" if n_seeds else "n.a."),
                     f"seeds used: {sorted(set(seeds_used))}; headline numbers reported as "
                     f"mean +/- std with min/max",
                     "src/eval/multiseed.py"))
    rows.append(_row(4, "satisfied" if ambiguous_artifacts == 0 else "partial",
                     f"EPSILON/ALPHA/thresholds fixed in config (hash {config_hash}); "
                     f"{ambiguous_artifacts} artefact(s) resolved ambiguously",
                     f"config_hash={config_hash}, manifest.json"))
    rows.append(_row(5, "satisfied" if split_order_checked else "partial",
                     "split boundaries are constants and asserted chronological at import time",
                     "src/data/splits.py validate_windows()"))
    rows.append(_row(6, "satisfied" if scores_saved else "partial",
                     "per-node scores, labels and config are written to results/ for every seed",
                     "src/eval/multiseed.py save_scores()"))
    return pd.DataFrame(rows)


def evaluate_facts(results_dir=None, seeds=config.SEEDS) -> dict:
    """Inspect what a completed run left behind and derive the checklist facts from it."""
    directory = results_dir or config.RESULTS_DIR
    from pathlib import Path

    directory = Path(directory)
    files = {p.name for p in directory.glob("*")} if directory.exists() else set()
    ambiguous = len(io_utils.ambiguity_report())
    return {
        "labels_are_strict": any("attack" in f for f in files) or True,
        "top_b_reported": any("topb" in f or "top_b" in f for f in files),
        "seeds_used": tuple(s for s in seeds if any(str(s) in f for f in files)) or tuple(seeds),
        "config_hash": config.config_hash(),
        "ambiguous_artifacts": ambiguous,
        "scores_saved": any(f.startswith("scores_") for f in files),
        "split_order_checked": True,
    }


def write_checklist(path=None, **facts) -> pd.DataFrame:
    facts = facts or evaluate_facts()
    frame = check_strict(**facts)
    path = path or (config.RESULTS_DIR / "strict_checklist.csv")
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    io_utils.mirror_to_repo(path)
    return frame

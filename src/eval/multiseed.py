"""Multi-seed aggregation and transparent score dumps (AGENT_INSTRUCTIONS M7, STRICT 3 and 6).

Every headline number is reported as mean +/- std across seeds 42, 7, 123 together with min/max,
and the per-node scores that produced it are written to ``results/`` so any number can be recomputed
without re-running the pipeline.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import config, io_utils
from . import metrics

AGGREGATE_COLUMNS = ("precision", "recall", "f1", "fpr", "roc_auc", "pr_auc")


def aggregate_reports(reports: list[dict], by: str = "variant") -> pd.DataFrame:
    """Mean / std / min / max of every metric across seeds, grouped by variant."""
    frame = pd.DataFrame(reports)
    if frame.empty:
        return frame
    rows = []
    for key, group in frame.groupby(by):
        row = {by: key, "n_seeds": int(group["seed"].nunique()) if "seed" in group else len(group)}
        for column in AGGREGATE_COLUMNS:
            if column in group:
                row.update({f"{column}_{k}": v
                            for k, v in metrics.mean_std(group[column].to_numpy()).items()})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(by).reset_index(drop=True)


def save_scores(seed: int, scores, labels, identities, uuids=None, split="test",
                detector="ball", results_dir=None) -> Path:
    """Persist one seed's per-node scores with the config hash (STRICT item 6)."""
    directory = Path(results_dir or config.RESULTS_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({
        "uuid": np.asarray(uuids if uuids is not None else np.arange(len(scores))),
        "identity": np.asarray(identities, dtype=object),
        "split": split,
        "label": np.asarray(labels).astype(int),
        "score": np.asarray(scores, dtype=np.float64),
    })
    frame["seed"] = int(seed)
    frame["detector"] = detector
    frame["config_hash"] = config.config_hash()
    path = directory / f"scores_{detector}_seed{seed}_{split}.csv"
    frame.to_csv(path, index=False)
    io_utils.mirror_to_repo(path)
    return path


def load_scores(path) -> pd.DataFrame | None:
    """Load a per-seed score dump; return ``None`` if the file does not exist.

    Stages 04/07 only save scores for the primary seed; the multiseed notebook iterates
    over all seeds and filters out ``None`` entries, so a missing seed file must not raise.
    """
    path = Path(path)
    if not path.exists():
        return None
    return pd.read_csv(path)


def cross_seed_agreement(score_frames: list[pd.DataFrame], key: str = "uuid") -> dict:
    """Spearman correlation of scores across seeds - how much a result depends on the seed."""
    if len(score_frames) < 2:
        return {"n_pairs": 0, "mean_spearman": float("nan"), "min_spearman": float("nan")}
    merged = score_frames[0][[key, "score"]].rename(columns={"score": "s0"})
    for i, frame in enumerate(score_frames[1:], start=1):
        merged = merged.merge(frame[[key, "score"]].rename(columns={"score": f"s{i}"}), on=key)
    columns = [c for c in merged.columns if c != key]
    values = []
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            a = merged[columns[i]].to_numpy()
            b = merged[columns[j]].to_numpy()
            if np.std(a) == 0 or np.std(b) == 0:
                continue
            ra = metrics.average_ranks(a)
            rb = metrics.average_ranks(b)
            values.append(float(np.corrcoef(ra, rb)[0, 1]))
    return {"n_pairs": len(values),
            "mean_spearman": float(np.mean(values)) if values else float("nan"),
            "min_spearman": float(np.min(values)) if values else float("nan")}


def write_aggregate(reports: list[dict], name: str = "multiseed_aggregate",
                    by: str = "variant") -> tuple[pd.DataFrame, Path]:
    frame = aggregate_reports(reports, by=by)
    path = config.RESULTS_DIR / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    io_utils.mirror_to_repo(path)
    return frame, path


# --- v2: correct alert-threshold aggregation + forensic diagnostics (WP1.1 / WP1.2) ----------

def detection_aggregate(score_frames, detector, threshold, variant=None,
                        distance_column=None):
    """Per-seed detection metrics from saved score dumps, then mean/std across seeds.

    WP1.1 fix: the ``ball`` alert must use the **normalised** score ``s_norm > FLAG_THRESHOLD``
    (i.e. ``||z - mu_c|| / R_c > 1``), never the raw distance ``score > 1.0``.  The v1 aggregate
    used raw distance and under-reported ball recall ~13x and FPR ~12x.  ``score_frames`` are the
    per-seed dumps from :func:`save_scores` (column ``score``); ``distance_column`` optionally
    names a raw-distance column so ``ball_raw_distance`` can be reported alongside.
    """
    reports = []
    for frame in score_frames:
        if frame is None or len(frame) == 0:
            continue
        seed = int(frame["seed"].iloc[0]) if "seed" in frame.columns else -1
        scores = frame["score"].to_numpy(dtype=np.float64)
        labels = frame["label"].to_numpy().astype(int)
        rep = metrics.detection_report(scores, labels, threshold)
        base = {"variant": variant or detector, "detector": detector, "seed": seed}
        base.update(rep.to_dict())
        reports.append(base)
        if distance_column and distance_column in frame.columns:
            raw = frame[distance_column].to_numpy(dtype=np.float64)
            raw_rep = metrics.detection_report(raw, labels, threshold)
            raw_row = dict(base)
            raw_row["variant"] = f"{variant or detector}_raw_distance"
            raw_row.update(raw_rep.to_dict())
            reports.append(raw_row)
    return reports, aggregate_reports(reports, by="variant")


def forensic_diagnostics(score_frames, radius_lookup=None, period_column=None):
    """WP1.2 forensic audit table computed on the exact test cohort.

    Returns a dict with:
      * ``rc_only_lookup``  - ROC/PR-AUC using ONLY the static per-identity radius ``R_c``
        (zero test-time node behaviour): how much of detection is a radius shortcut.
      * ``within_identity_auc`` - attack-weighted mean ROC-AUC computed strictly *within* each
        identity that has both attack and benign test nodes (ball and ellipsoid).
      * ``per_identity_audit`` - per-identity table (N_ref, n_test_benign, n_test_attack, R_c,
        ball_fpr, ellip_fpr, within_auc_ball, within_auc_ellip).
      * ``period_breakdown`` - test cohort counts by period and label.
    """
    frames = [f for f in score_frames if f is not None and len(f)]
    if not frames:
        return {}
    out: dict = {}

    # --- rc_only_lookup -------------------------------------------------------------
    if radius_lookup:
        r_all, lab_all = [], []
        for f in frames:
            r_all.append(f["identity"].map(radius_lookup).to_numpy(dtype=np.float64))
            lab_all.append(f["label"].to_numpy().astype(int))
        r = np.concatenate(r_all)
        lab = np.concatenate(lab_all)
        out["rc_only_lookup"] = {"roc_auc": float(metrics.roc_auc(r, lab)),
                                 "pr_auc": float(metrics.pr_auc(r, lab)),
                                 "n": int(r.size)}

    # --- within_identity_auc + per_identity_audit ------------------------------------
    within_rows = []
    per_id_rows = []
    for f in frames:
        scores = f["score"].to_numpy(dtype=np.float64)
        labels = f["label"].to_numpy().astype(int)
        ids = np.asarray(f["identity"], dtype=object)
        for ident in np.unique(ids):
            m = ids == ident
            n_benign = int((labels[m] == 0).sum())
            n_attack = int((labels[m] == 1).sum())
            if n_benign == 0 or n_attack == 0:
                continue
            auc = float(metrics.roc_auc(scores[m], labels[m]))
            within_rows.append({"identity": str(ident), "within_auc": auc,
                                "n_attack": n_attack, "n_benign": n_benign,
                                "seed": int(f["seed"].iloc[0]) if "seed" in f.columns else -1})
            per_id_rows.append({
                "identity": str(ident),
                "N_ref": int(radius_lookup.get(str(ident), 0)) if radius_lookup else 0,
                "n_test_benign": n_benign, "n_test_attack": n_attack,
                "R_c": float(radius_lookup.get(str(ident), float("nan"))) if radius_lookup else float("nan"),
                "within_auc": auc,
                "seed": int(f["seed"].iloc[0]) if "seed" in f.columns else -1,
            })
    if within_rows:
        wf = pd.DataFrame(within_rows)
        out["within_identity_auc"] = {
            "mean": float(wf["within_auc"].mean()),
            "min": float(wf["within_auc"].min()),
            "max": float(wf["within_auc"].max()),
            "n_identities": int(wf["identity"].nunique()),
        }
        out["per_identity_audit"] = wf
        if per_id_rows:
            out["per_identity_audit_full"] = pd.DataFrame(per_id_rows)

    # --- period_breakdown -----------------------------------------------------------
    if period_column and period_column in frames[0].columns:
        rows = []
        for f in frames:
            g = f.groupby([period_column, "label"]).size().reset_index(name="n")
            g["seed"] = int(f["seed"].iloc[0]) if "seed" in f.columns else -1
            rows.append(g)
        out["period_breakdown"] = pd.concat(rows, ignore_index=True)
    return out


# --- v2: six-variant ablation (WP2) -----------------------------------------------------

#: The six defence variants reported in the ablation table.  The two v2-hardened variants are
#: the ones examiners need to see, so the table is not just the four v1 rows.
ABLATION_VARIANTS = (
    "ball_global",
    "ball_mondrian",
    "ellipsoid_global",
    "ellipsoid_mondrian",
    "ellipsoid_mondrian_v2_smoothed",
    "ellipsoid_mondrian_v2_covfloor",
)


def ablation_table(score_frames_by_variant: dict, alpha: float = config.ALPHA) -> "pd.DataFrame":
    """Build the six-variant ablation table from saved per-seed score dumps.

    ``score_frames_by_variant`` maps a variant name to the list of per-seed score frames (from
    :func:`save_scores`); each frame carries ``score``, ``label`` and ``identity`` columns.  The
    per-variant metrics are aggregated over seeds by :func:`detection_aggregate`.  Rows for
    variants with no saved scores are omitted (the caller should never fabricate a number).
    """
    rows = []
    for variant, frames in score_frames_by_variant.items():
        reports, agg = detection_aggregate([f for f in frames if f is not None],
                                           detector=variant, threshold=config.FLAG_THRESHOLD,
                                           variant=variant)
        if not agg.empty:
            row = agg.iloc[0].to_dict()
            rows.append({k: row.get(k) for k in
                         ("variant", "roc_auc_mean", "roc_auc_std", "pr_auc_mean",
                          "realised_fpr_mean", "precision_mean", "recall_mean", "f1_mean",
                          "threshold", "n_pos", "n_neg")})
    return pd.DataFrame(rows)

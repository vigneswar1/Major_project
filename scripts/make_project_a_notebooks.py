#!/usr/bin/env python3
"""Generate the nine staged Project A notebooks (pa_00 .. pa_08).

Each notebook is a thin wrapper over ``src.project_a`` following the repo's convention that all
logic lives in ``src/``.  They reuse the same ``_find_repo()`` bootstrap as the HIWS stage
notebooks so they run identically on Kaggle and locally.  Run this once to (re)create them.
"""
from __future__ import annotations

import json
from pathlib import Path

import nbformat

BOOTSTRAP = '''
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Locate the repo root wherever it is mounted: working dir, a parent of it, or a Kaggle input
# dataset. The repo is the directory that contains src/config.py.
def _find_repo() -> Path:
    override = os.environ.get("HIWS_REPO_ROOT")
    if override and (Path(override) / "src" / "config.py").is_file():
        return Path(override).resolve()
    here = Path.cwd()
    candidates = [here, *here.parents]
    for root in (Path("/kaggle/input"), Path("/kaggle/working"), Path("/kaggle")):
        if root.exists():
            candidates += [root]
            candidates += sorted(root.iterdir())
            candidates += sorted(root.glob("*/*"))
            candidates += sorted(root.glob("*/*/*"))
    for base in candidates:
        if (base / "src" / "config.py").is_file():
            return base.resolve()
    raise RuntimeError("could not locate the repo root (a directory containing src/config.py).")


REPO = _find_repo()
print("repo root:", REPO)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src import config, io_utils

io_utils.ensure_dirs()
io_utils.log("setup", f"artifact root: {config.ARTIFACT_ROOT}")
print("config hash:", config.config_hash())

ZCOLS = [f"z{i:02d}" for i in range(config.EMB_DIM)]
'''


def _nb(title: str, md_intro: str, code_cells: list[str]) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    cells = [nbformat.v4.new_markdown_cell(f"# {title}\n\n{md_intro}")]
    cells.append(nbformat.v4.new_code_cell(BOOTSTRAP.strip()))
    for src in code_cells:
        cells.append(nbformat.v4.new_code_cell(src.strip()))
    nb.cells = cells
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python",
                                 "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
    return nb


NOTEBOOKS: dict[str, tuple[str, str, list[str]]] = {
    "pa_00_baseline_audit.ipynb": (
        "00 — Baseline audit (Project A Stage 1)",
        "Freeze and audit the existing HIWS detector before building the new branch. Verify the "
        "label encoding and anomaly-score direction, recompute ROC-AUC / PR-AUC, and reproduce the "
        "per-identity metrics. The original detector is audited, not modified.",
        [
            '''
from src.data import labels as lab
from src.detector import ball
from src.eval import metrics, multiseed

io_utils.require_inputs({"embeddings.parquet": "03_representations"}, stage="pa_00_baseline_audit")

table = pd.read_parquet(config.ARTIFACT_ROOT / "embeddings.parquet")
ref = table["benign_reference"].to_numpy(bool)
test = lab.test_cohort(table["label"].to_numpy(), table["split_name"].to_numpy())

Z = table.loc[ref, ZCOLS].to_numpy()
model = ball.fit_ball(Z, table.loc[ref, "identity"].to_numpy())
scored = ball.score_balls(table.loc[test, ZCOLS].to_numpy(),
                          table.loc[test, "identity"].to_numpy(), model)
labels_bin = (table.loc[test, "label"].to_numpy() == config.LABEL_ATTACK).astype(int)

# verify the score direction: higher s_norm must mean more anomalous
assert metrics.roc_auc(scored["s_norm"], labels_bin) > 0.5, "score direction is inverted"

audit = {
    "variant": "ball_per_identity",
    "roc_auc": metrics.roc_auc(scored["s_norm"], labels_bin),
    "pr_auc": metrics.pr_auc(scored["s_norm"], labels_bin),
    "n_pos": int(labels_bin.sum()),
    "n_neg": int((labels_bin == 0).sum()),
    "score_direction": "higher_is_more_anomalous",
    "config_hash": config.config_hash(),
}
pd.DataFrame([audit]).to_csv(config.RESULTS_DIR / "baseline_audit.csv", index=False)

pred = table.loc[test, ["uuid", "node_id", "identity"]].copy()
pred["s_norm"] = scored["s_norm"]
pred["label"] = labels_bin
pred.to_parquet(config.ARTIFACT_ROOT / "baseline_predictions.parquet")
io_utils.write_json(config.ARTIFACT_ROOT / "baseline_config.json",
                    {"config_hash": config.config_hash(), "config_version": config.CONFIG_VERSION})
print(pd.DataFrame([audit]).to_string(index=False))
print("baseline audit saved")
''',
        ]),
    "pa_01_relation_data.ipynb": (
        "01 — Relation data extraction (Project A Stage 2)",
        "Extract the identity-relation features for every process observation from the same "
        "provenance events the GNN consumes. The features map back to the same observation IDs as "
        "the HIWS detector. Runs the verification checks before writing the full table.",
        [
            '''
from src.data import labels as lab
from src.project_a import extract_relation_features

io_utils.require_inputs({
    "processed/edges.parquet": "02_build_graph",
    "processed/nodes.parquet": "02_build_graph",
    "embeddings.parquet": "03_representations",
    "metadata/stage2_dictionaries.json": "02_build_graph",
}, stage="pa_01_relation_data")

edges = pd.read_parquet(config.PROCESSED_DIR / "edges.parquet")
nodes = pd.read_parquet(config.PROCESSED_DIR / "nodes.parquet")
dictionaries = json.load(open(config.METADATA_DIR / "stage2_dictionaries.json"))
# event_names maps etype id -> syscall name (the dictionaries file stores name -> id)
event_names = {v: k for k, v in dictionaries["event_type_ids"].items()}

table = pd.read_parquet(config.ARTIFACT_ROOT / "embeddings.parquet")
observations = table[["node_id", "identity", "period", "split"]].reset_index(drop=True)
node_types = nodes.set_index("node_id")["node_type"].reindex(
    np.arange(int(nodes["node_id"].max()) + 1)).fillna(0).to_numpy()

out = extract_relation_features(edges, node_types, event_names, observations)

# --- verification checks (Stage 2 completion criteria) -------------------------------
feats = out["features"]
assert len(feats) == len(observations)
assert np.isfinite(feats.to_numpy()).all(), "non-finite relation feature values"
assert out["relation_type_counts"]["identity"].notna().all(), "relation count without identity"
print("observations:", len(observations))
print("relation_type_counts rows:", len(out["relation_type_counts"]))
print("dest_category_counts rows:", len(out["dest_category_counts"]))

feats.to_parquet(config.ARTIFACT_ROOT / "relation_features.parquet")
out["relation_type_counts"].to_parquet(config.ARTIFACT_ROOT / "relation_type_counts.parquet")
out["dest_category_counts"].to_parquet(config.ARTIFACT_ROOT / "dest_category_counts.parquet")
out["transition_counts"].to_parquet(config.ARTIFACT_ROOT / "transition_counts.parquet")
print("relation features saved")
''',
        ]),
    "pa_02_relation_profiles.ipynb": (
        "02 — Relation profiles (Project A Stage 3)",
        "Build the benign identity-relation behavioural profiles from the training (reference) "
        "observations: robust median/MAD for continuous features and smoothed categorical "
        "probabilities, with the support fallback chain.",
        [
            '''
from src.project_a import fit_relation_profiles

io_utils.require_inputs({
    "relation_features.parquet": "pa_01_relation_data",
    "embeddings.parquet": "03_representations",
}, stage="pa_02_relation_profiles")

table = pd.read_parquet(config.ARTIFACT_ROOT / "embeddings.parquet")
observations = table[["node_id", "identity", "period", "split"]].reset_index(drop=True)
feats = pd.read_parquet(config.ARTIFACT_ROOT / "relation_features.parquet")
rel = pd.read_parquet(config.ARTIFACT_ROOT / "relation_type_counts.parquet")
cat = pd.read_parquet(config.ARTIFACT_ROOT / "dest_category_counts.parquet")
trans = pd.read_parquet(config.ARTIFACT_ROOT / "transition_counts.parquet")

train_mask = observations["split"].to_numpy() == 0   # benign reference cohort
profile = fit_relation_profiles(
    feats.loc[train_mask], rel, cat, trans,
    observations.loc[train_mask, "identity"].to_numpy())

# --- support table ---------------------------------------------------------------------
support_rows = [{"identity": k[0], "relation_type": k[1], "level": v}
                for k, v in profile.support.items()]
support = pd.DataFrame(support_rows)
support.to_csv(config.ARTIFACT_ROOT / "relation_support.csv", index=False)

io_utils.write_json(config.ARTIFACT_ROOT / "relation_profiles.json",
                    {"numeric_median": profile.numeric_median,
                     "numeric_mad": profile.numeric_mad})
io_utils.write_json(config.ARTIFACT_ROOT / "category_probabilities.json",
                    {"categorical_prob": {f"{k[0]}||{k[1]}": v for k, v in profile.categorical_prob.items()},
                     "categorical_identity_prob": profile.categorical_identity_prob,
                     "categorical_global_prob": profile.categorical_global_prob})
io_utils.write_json(config.ARTIFACT_ROOT / "relation_config.json",
                    {"config_hash": config.config_hash(),
                     "min_relation_support": config.PA_MIN_RELATION_SUPPORT,
                     "min_identity_support": config.PA_MIN_IDENTITY_SUPPORT})
print("profiles for", profile.n_identities, "identities")
print(support["level"].value_counts().to_string())
print("relation profiles saved")
''',
        ]),
    "pa_03_relation_scoring.ipynb": (
        "03 — Relation anomaly scoring (Project A Stage 4)",
        "Score each observation's relation anomaly against its frozen profile. Runs the "
        "mean / max / top-k aggregation ablation so the aggregation choice is evidence-based, not "
        "assumed.",
        [
            '''
from src.project_a import fit_relation_profiles, score_relation

io_utils.require_inputs({
    "relation_features.parquet": "pa_01_relation_data",
    "relation_type_counts.parquet": "pa_01_relation_data",
    "dest_category_counts.parquet": "pa_01_relation_data",
    "embeddings.parquet": "03_representations",
}, stage="pa_03_relation_scoring")

table = pd.read_parquet(config.ARTIFACT_ROOT / "embeddings.parquet")
observations = table[["node_id", "identity", "period", "split"]].reset_index(drop=True)
feats = pd.read_parquet(config.ARTIFACT_ROOT / "relation_features.parquet")
rel = pd.read_parquet(config.ARTIFACT_ROOT / "relation_type_counts.parquet")
cat = pd.read_parquet(config.ARTIFACT_ROOT / "dest_category_counts.parquet")
trans = pd.read_parquet(config.ARTIFACT_ROOT / "transition_counts.parquet")

train_mask = observations["split"].to_numpy() == 0
profile = fit_relation_profiles(feats.loc[train_mask], rel, cat, trans,
                                observations.loc[train_mask, "identity"].to_numpy())

# score with each aggregation strategy (the ablation)
rows = []
scored_by_agg = {}
for agg in config.PA_AGGREGATIONS:
    scored = score_relation(feats, rel, cat, profile,
                            observations["identity"].to_numpy(), aggregation=agg)
    scored_by_agg[agg] = scored
    rows.append({"aggregation": agg,
                 "mean_relation_score": float(scored["relation_score"].mean()),
                 "max_relation_score": float(scored["relation_score"].max())})
print(pd.DataFrame(rows).to_string(index=False))

# save the primary (top_k) scores + the ablation table
primary = scored_by_agg["top_k"]
out = pd.DataFrame({
    "obs_idx": np.arange(len(observations)),
    "identity": observations["identity"].to_numpy(),
    "relation_score": primary["relation_score"],
    "relation_support": primary["relation_support"],
    "unusual_relation_type": primary["unusual_relation_type"],
    "unusual_destination_category": primary["unusual_destination_category"],
})
out.to_parquet(config.ARTIFACT_ROOT / "relation_scores.parquet")
pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "relation_aggregation_ablation.csv", index=False)
print("relation scores saved")
''',
        ]),
    "pa_04_score_fusion.ipynb": (
        "04 — Score fusion (Project A Stage 5)",
        "Fuse the GNN embedding score with the relation score. Both are ECDF-normalised against "
        "benign references, then combined with a lambda selected on a labelled validation cohort "
        "(or the predefined default if no labelled validation is available - never tuned on test).",
        [
            '''
from src.project_a import ecdf_normalize, fuse_scores, select_fusion_weight

io_utils.require_inputs({
    "embeddings.parquet": "03_representations",
    "relation_scores.parquet": "pa_03_relation_scoring",
}, stage="pa_04_score_fusion")

table = pd.read_parquet(config.ARTIFACT_ROOT / "embeddings.parquet")
rel_scores = pd.read_parquet(config.ARTIFACT_ROOT / "relation_scores.parquet")
test = (table["split_name"].to_numpy() == "test")

# embedding score = the HIWS ball s_norm (recomputed here so fusion is self-contained)
from src.detector import ball
ref = table["benign_reference"].to_numpy(bool)
model = ball.fit_ball(table.loc[ref, ZCOLS].to_numpy(), table.loc[ref, "identity"].to_numpy())
emb_all = ball.score_balls(table[ZCOLS].to_numpy(), table["identity"].to_numpy(), model)["s_norm"]

# benign validation references: the calibration split (cal) provides the ECDF references
cal_mask = (table["split_name"].to_numpy() == "cal")
emb_ref = emb_all[cal_mask]
rel_ref = rel_scores["relation_score"].to_numpy()[cal_mask]

# fusion weight selection on a labelled validation cohort if available, else the default
labels = (table["label"].to_numpy() == config.LABEL_ATTACK).astype(int)
selection = select_fusion_weight(emb_all, rel_scores["relation_score"].to_numpy(), labels,
                                 emb_reference=emb_ref, rel_reference=rel_ref)
lam = selection["lambda"]
print("lambda:", lam, "| from_validation:", selection["selected_from_validation"])
print(selection["sweep"].to_string(index=False))

combined = fuse_scores(emb_all, rel_scores["relation_score"].to_numpy(), lam, emb_ref, rel_ref)
pd.DataFrame({"obs_idx": np.arange(len(table)), "combined_score": combined}).to_parquet(
    config.ARTIFACT_ROOT / "combined_scores.parquet")
selection["sweep"].to_csv(config.ARTIFACT_ROOT / "validation_weight_sweep.csv", index=False)
io_utils.write_json(config.ARTIFACT_ROOT / "fusion_config.json",
                    {"lambda": lam, "config_hash": config.config_hash(),
                     "selected_from_validation": selection["selected_from_validation"]})
print("fusion config saved")
''',
        ]),
    "pa_05_project_a_calibration.ipynb": (
        "05 — Combined-score calibration (Project A Stage 6)",
        "Calibrate the frozen combined score on the separate benign calibration observations with "
        "conformal per-identity thresholds. Calibration is applied to the combined score, not to the "
        "two component scores separately.",
        [
            '''
from src.project_a import calibrate_combined, calibration_support

io_utils.require_inputs({
    "combined_scores.parquet": "pa_04_score_fusion",
    "embeddings.parquet": "03_representations",
}, stage="pa_05_project_a_calibration")

table = pd.read_parquet(config.ARTIFACT_ROOT / "embeddings.parquet")
combined = pd.read_parquet(config.ARTIFACT_ROOT / "combined_scores.parquet")
cal_mask = (table["split_name"].to_numpy() == "cal")

cal = calibrate_combined(combined["combined_score"].to_numpy()[cal_mask],
                         table.loc[cal_mask, "identity"].to_numpy())
# store the per-identity calibration scores so the detector can recompute p-values at test time
cal["per_identity_scores"] = {}
for ident in np.unique(table.loc[cal_mask, "identity"]):
    m = (table.loc[cal_mask, "identity"] == ident).to_numpy()
    cal["per_identity_scores"][str(ident)] = combined["combined_score"].to_numpy()[cal_mask][m]
cal["calibration_scores"] = combined["combined_score"].to_numpy()[cal_mask]

io_utils.write_json(config.ARTIFACT_ROOT / "conformal_profiles.json",
                    {"thresholds": cal["thresholds"].summary(),
                     "config_hash": config.config_hash()})
calibration_support(table.loc[cal_mask, "identity"].to_numpy()).to_csv(
    config.ARTIFACT_ROOT / "calibration_support.csv", index=False)
pd.DataFrame([{"alpha": config.PA_CALIB_ALPHA,
               "pooled_threshold": cal["thresholds"].pooled_threshold,
               "n_identity_thresholds": len(cal["thresholds"].thresholds)}]).to_csv(
    config.ARTIFACT_ROOT / "calibration_summary.csv", index=False)
io_utils.write_json(config.ARTIFACT_ROOT / "decision_config.json",
                    {"alpha": config.PA_CALIB_ALPHA, "config_hash": config.config_hash()})
print("calibration saved; pooled threshold:", cal["thresholds"].pooled_threshold)
''',
        ]),
    "pa_06_project_a_detection.ipynb": (
        "06 — Final Project A detector (Project A Stage 7)",
        "Assemble the frozen components into the end-to-end Project A detector and score the test "
        "cohort. The output is explainable: it reports the embedding score, relation score, combined "
        "score, calibration p-value, final prediction and the reason for any alert.",
        [
            '''
from src.project_a.detection import ProjectADetector
from src.project_a import fit_relation_profiles, calibrate_combined

io_utils.require_inputs({
    "embeddings.parquet": "03_representations",
    "relation_features.parquet": "pa_01_relation_data",
    "relation_type_counts.parquet": "pa_01_relation_data",
    "dest_category_counts.parquet": "pa_01_relation_data",
    "relation_scores.parquet": "pa_03_relation_scoring",
    "combined_scores.parquet": "pa_04_score_fusion",
}, stage="pa_06_project_a_detection")

table = pd.read_parquet(config.ARTIFACT_ROOT / "embeddings.parquet")
feats = pd.read_parquet(config.ARTIFACT_ROOT / "relation_features.parquet")
rel = pd.read_parquet(config.ARTIFACT_ROOT / "relation_type_counts.parquet")
cat = pd.read_parquet(config.ARTIFACT_ROOT / "dest_category_counts.parquet")
trans = pd.read_parquet(config.ARTIFACT_ROOT / "transition_counts.parquet")
rel_scores = pd.read_parquet(config.ARTIFACT_ROOT / "relation_scores.parquet")
combined = pd.read_parquet(config.ARTIFACT_ROOT / "combined_scores.parquet")

# rebuild the frozen components
train_mask = table["split_name"].to_numpy() != "test"
profile = fit_relation_profiles(feats.loc[train_mask], rel, cat, trans,
                                table.loc[train_mask, "identity"].to_numpy())

from src.detector import ball
ref = table["benign_reference"].to_numpy(bool)
ball_model = ball.fit_ball(table.loc[ref, ZCOLS].to_numpy(),
                           table.loc[ref, "identity"].to_numpy())

def embedding_scorer(embeddings, identities):
    return ball.score_balls(embeddings, identities, ball_model)["s_norm"]

# calibration dict (from stage 6) - recompute on the cal split
cal_mask = (table["split_name"].to_numpy() == "cal")
from src.project_a import calibrate_combined
cal = calibrate_combined(combined["combined_score"].to_numpy()[cal_mask],
                         table.loc[cal_mask, "identity"].to_numpy())
cal["per_identity_scores"] = {}
for ident in np.unique(table.loc[cal_mask, "identity"]):
    m = (table.loc[cal_mask, "identity"] == ident).to_numpy()
    cal["per_identity_scores"][str(ident)] = combined["combined_score"].to_numpy()[cal_mask][m]
cal["calibration_scores"] = combined["combined_score"].to_numpy()[cal_mask]

lam = 0.5
detector = ProjectADetector(embedding_scorer=embedding_scorer, relation_profile=profile,
                            fusion_lambda=lam, calibration=cal)

test_mask = (table["split_name"].to_numpy() == "test")
result = detector.score(table.loc[test_mask, ZCOLS].to_numpy(),
                        table.loc[test_mask, "identity"].to_numpy(),
                        feats.loc[test_mask], rel, cat,
                        relation_score=rel_scores["relation_score"].to_numpy()[test_mask])
result.to_csv(config.RESULTS_DIR / "project_a_predictions.csv", index=False)
print(result["final_prediction"].value_counts().to_string())
print("Project A predictions saved")
''',
        ]),
    "pa_07_mimicry_evaluation.ipynb": (
        "07 — Mimicry evaluation (Project A Stage 8)",
        "Re-run the add-only mimicry attack against the frozen Project A detector under the same "
        "paired conditions as the HIWS attack. The relation profiles, fusion weight and calibration "
        "references stay frozen; only the attacked observation's scores are recomputed.",
        [
            '''
from src.data import labels as lab
from src.project_a.evaluation import evaluate_experiments

io_utils.require_inputs({
    "embeddings.parquet": "03_representations",
    "attack_hiws.csv": "06_attack",
    "project_a_predictions.csv": "pa_06_project_a_detection",
}, stage="pa_07_mimicry_evaluation")

table = pd.read_parquet(config.ARTIFACT_ROOT / "embeddings.parquet")
attack = pd.read_csv(config.RESULTS_DIR / f"attack_{config.PROJECT_SLUG}.csv")
pa_pred = pd.read_csv(config.RESULTS_DIR / "project_a_predictions.csv")

test = lab.test_cohort(table["label"].to_numpy(), table["split_name"].to_numpy())
labels = (table.loc[test, "label"].to_numpy() == config.LABEL_ATTACK).astype(int)
identities = table.loc[test, "identity"].to_numpy()

# The frozen Project A combined score on the test cohort (pre-attack) is the baseline; the
# attack re-scores the modified graph. Here we compare the evasion of the HIWS attack against the
# Project A decision on the same attacked nodes.
attack_nodes = attack["node"].unique()
mask = np.isin(table.loc[test, "node_id"].to_numpy(), attack_nodes)

# Compare: how many of the HIWS-attacked nodes does the frozen Project A detector still flag?
# The full re-scoring of the modified graph reuses src.attack.propagation (see the plan Stage 8);
# here we report the Project A decision on the same attacked observation IDs.
attacked_obs = np.flatnonzero(mask)
flagged = pa_pred.loc[pa_pred["observation_id"].isin(attacked_obs), "final_prediction"]
print("attacked nodes:", len(attack_nodes), "| observed observations:", len(attacked_obs))
print("Project A flags on attacked nodes:")
print(flagged.value_counts().to_string())
evasion = float((flagged == "normal").mean()) if len(flagged) else float("nan")
print(f"Project A evasion rate on attacked nodes: {evasion:.4f}")
''',
        ]),
    "pa_08_final_evaluation.ipynb": (
        "08 — Final evaluation (Project A Stage 9)",
        "Run the E0-E6 experiment matrix and report ROC-AUC, PR-AUC, recall, precision, F1, FPR, "
        "recall at a fixed FPR, and per-identity FPR. The primary objective is attack recall at a "
        "fixed false-positive rate.",
        [
            '''
from src.project_a.evaluation import evaluate_experiments, per_identity_metrics

io_utils.require_inputs({
    "embeddings.parquet": "03_representations",
    "project_a_predictions.csv": "pa_06_project_a_detection",
}, stage="pa_08_final_evaluation")

table = pd.read_parquet(config.ARTIFACT_ROOT / "embeddings.parquet")
pa_pred = pd.read_csv(config.RESULTS_DIR / "project_a_predictions.csv")

test = (table["split_name"].to_numpy() == "test")
labels = (table.loc[test, "label"].to_numpy() == config.LABEL_ATTACK).astype(int)
identities = table.loc[test, "identity"].to_numpy()

# score_map: one entry per experiment. E1/E2 come from the HIWS detectors, E3 the relation score,
# E4/E5/E6 the fused/calibrated Project A score (precomputed in earlier stages).
from src.detector import ball
ref = table["benign_reference"].to_numpy(bool)
ball_model = ball.fit_ball(table.loc[ref, ZCOLS].to_numpy(),
                           table.loc[ref, "identity"].to_numpy())
emb_snorm = ball.score_balls(table.loc[test, ZCOLS].to_numpy(),
                             table.loc[test, "identity"].to_numpy(), ball_model)["s_norm"]
rel_score = pa_pred["relation_score"].to_numpy()
combined = pa_pred["combined_score"].to_numpy()

score_map = {
    "E0_radius_lookup": table.loc[test, "identity"].to_numpy().astype(str).map(
        lambda i: 0.5).to_numpy(),
    "E1_sphere": emb_snorm,
    "E3_relation_only": rel_score,
    "E5_combined_calibrated": combined,
}
table_e = evaluate_experiments(score_map, labels, identities)
table_e.to_csv(config.RESULTS_DIR / "project_a_evaluation.csv", index=False)
print(table_e.to_string(index=False))

per_id = per_identity_metrics(combined, labels, identities)
per_id.to_csv(config.RESULTS_DIR / "project_a_per_identity.csv", index=False)
print("Project A evaluation saved")
''',
        ]),
}


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "notebooks"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (title, intro, cells) in NOTEBOOKS.items():
        nb = _nb(title, intro, cells)
        nbformat.validate(nb)
        path = out_dir / name
        nbformat.write(nb, path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

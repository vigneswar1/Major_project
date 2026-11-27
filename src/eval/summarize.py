"""Build ``REPORT_NUMBERS_SUMMARY.md`` from the saved ``results/`` artifacts (WP6).

Every number in the summary is read from a CSV the pipeline wrote; nothing is fabricated.  If an
artifact is missing the corresponding section is emitted with an explicit "not produced in this
run" note, so a half-run never ships a plausible-looking but invented headline.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import config


def _read(results: Path, name: str) -> pd.DataFrame | None:
    path = results / name
    if path.exists():
        return pd.read_csv(path)
    return None


def _fmt(value, ndigits=4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and not np.isfinite(value):
        return "n/a"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.{ndigits}f}"


def build_summary(results_dir=None) -> str:
    results = Path(results_dir or config.RESULTS_DIR)
    lines: list[str] = []
    lines.append("# REPORT NUMBERS SUMMARY (v2)\n")
    lines.append(f"Project: **{config.PROJECT_NAME}** (`{config.PROJECT_SLUG}`)\n")
    lines.append(f"Config version: **{config.CONFIG_VERSION}**  |  config hash: `{config.config_hash()}`\n")
    lines.append(f"Seeds: {list(config.SEEDS)}  |  alpha: {config.ALPHA}  |  epsilon: {config.EPSILON}\n")
    lines.append("Every number below is read from a saved `results/` CSV. Sections whose input is")
    lines.append("missing are marked **not produced in this run**.\n")

    # --- 1. Data ---------------------------------------------------------------------
    lines.append("## 1. Data and cohort\n")
    ob = _read(results, "observations_summary.csv")
    if ob is not None:
        lines.append("| metric | value |")
        lines.append("| --- | --- |")
        for _, row in ob.iterrows():
            lines.append(f"| {row.iloc[0]} | {row.iloc[1]} |")
    else:
        lines.append("**not produced in this run** — observations summary absent.\n")

    # --- 2. GATE 1 -------------------------------------------------------------------
    lines.append("## 2. GATE 1 — detection ROC-AUC\n")
    multiseed = _read(results, "multiseed_aggregate.csv")
    if multiseed is not None and not multiseed.empty:
        lines.append("| variant | ROC-AUC (mean) | std | realised FPR (mean) | n_pos | n_neg |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for _, row in multiseed.iterrows():
            lines.append(
                f"| {row.get('variant', 'n/a')} | {_fmt(row.get('roc_auc_mean'))} | "
                f"{_fmt(row.get('roc_auc_std'))} | {_fmt(row.get('realised_fpr_mean'))} | "
                f"{_fmt(row.get('n_pos'), 0)} | {_fmt(row.get('n_neg'), 0)} |")
    else:
        lines.append("**not produced in this run** — `multiseed_aggregate.csv` absent.\n")

    # --- 3. GATE 2 -------------------------------------------------------------------
    lines.append("## 3. GATE 2 — calibration (realised FPR vs nominal alpha)\n")
    fpr_alpha = _read(results, "fpr_alpha_aggregate.csv")
    if fpr_alpha is not None and not fpr_alpha.empty:
        lines.append("| nominal alpha | realised FPR (mean) |")
        lines.append("| --- | --- |")
        for _, row in fpr_alpha.iterrows():
            lines.append(f"| {_fmt(row.get('alpha'))} | {_fmt(row.get('realised_fpr_mean'))} |")
    else:
        lines.append("**not produced in this run** — `fpr_alpha_aggregate.csv` absent.\n")

    # --- 4. Ablation -----------------------------------------------------------------
    lines.append("## 4. Ablation — six defence variants\n")
    ablation = _read(results, "ablation.csv")
    if ablation is not None and not ablation.empty:
        lines.append("| variant | ROC-AUC | std | PR-AUC | realised FPR | precision | recall | f1 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for _, row in ablation.iterrows():
            lines.append(
                f"| {row.get('variant', 'n/a')} | {_fmt(row.get('roc_auc_mean'))} | "
                f"{_fmt(row.get('roc_auc_std'))} | {_fmt(row.get('pr_auc_mean'))} | "
                f"{_fmt(row.get('realised_fpr_mean'))} | {_fmt(row.get('precision_mean'))} | "
                f"{_fmt(row.get('recall_mean'))} | {_fmt(row.get('f1_mean'))} |")
    else:
        lines.append("**not produced in this run** — `ablation.csv` absent.\n")

    # --- 5. Attack vs defence --------------------------------------------------------
    lines.append("## 5. Attack vs defence\n")
    att = _read(results, f"attack_{config.PROJECT_SLUG}.csv")
    defd = _read(results, f"attack_defended_{config.PROJECT_SLUG}.csv")
    if att is not None and defd is not None:
        att_ev = _evasion_rate(att)
        def_ev = _evasion_rate(defd)
        lines.append("| detector | evasion rate | n attack nodes |")
        lines.append("| --- | --- | --- |")
        lines.append(f"| baseline (ball) | {_fmt(att_ev)} | {_fmt(_attack_n(att), 0)} |")
        lines.append(f"| calibrated (ellipsoid) | {_fmt(def_ev)} | {_fmt(_attack_n(defd), 0)} |")
        if np.isfinite(att_ev) and np.isfinite(def_ev) and def_ev > 0:
            lines.append(f"\nEvasion reduction: **{_fmt(att_ev - def_ev)}** absolute, "
                         f"**{_fmt(att_ev / def_ev, 2)}x** relative.")
    else:
        lines.append("**not produced in this run** — attack/defence dumps absent.\n")

    # --- 6. Forensic / strict --------------------------------------------------------
    lines.append("## 6. Forensic diagnostics and STRICT checklist\n")
    diag = _read(results, "forensic_diagnostics.csv")
    if diag is not None and not diag.empty:
        lines.append("**Forensic diagnostics:**\n")
        for _, row in diag.iterrows():
            lines.append(f"- {row.iloc[0]}: {row.iloc[1]}")
    else:
        lines.append("- forensic diagnostics: **not produced in this run**")
    strict = _read(results, "strict_checklist.csv")
    if strict is not None and not strict.empty:
        lines.append("\n**STRICT checklist:**\n")
        lines.append("| item | status |")
        lines.append("| --- | --- |")
        for _, row in strict.iterrows():
            lines.append(f"| {row.iloc[0]} | {row.iloc[2]} |")
    else:
        lines.append("\nSTRICT checklist: **not produced in this run**")
    lines.append("")
    return "\n".join(lines)


def _evasion_rate(frame: pd.DataFrame) -> float:
    if frame is None or frame.empty or "evasion_rate" not in frame.columns:
        return float("nan")
    return float(frame["evasion_rate"].mean())


def _attack_n(frame: pd.DataFrame) -> float:
    if frame is None or frame.empty or "node" not in frame.columns:
        return float("nan")
    return float(frame["node"].nunique())


def write_summary(path=None, results_dir=None) -> Path:
    text = build_summary(results_dir)
    path = Path(path or config.RESULTS_DIR / "REPORT_NUMBERS_SUMMARY.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    from .. import io_utils
    io_utils.mirror_to_repo(path)
    return path

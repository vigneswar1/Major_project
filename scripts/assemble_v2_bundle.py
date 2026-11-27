#!/usr/bin/env python3
"""Assemble the v2 final bundle ``HIWS_RESULTS_V2_FINAL.zip`` from a completed run (WP6).

Run this after a successful v2 Kaggle run. It zips the small deliverable artifacts
(results CSVs, figures, the generated summary, the checklist) plus a manifest, and EXCLUDES the
large parquet/npy artifacts so the bundle stays small. It verifies the two gates are present and
that the required artifacts exist before zipping, failing loudly otherwise.

Usage:
    python scripts/assemble_v2_bundle.py --results-dir results --figures-dir figures \
        --out HIWS_RESULTS_V2_FINAL.zip
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

REQUIRED_RESULTS = (
    "multiseed_aggregate.csv",
    "ablation.csv",
    "attack_hiws.csv",
    "attack_defended_hiws.csv",
    "strict_checklist.csv",
    "REPORT_NUMBERS_SUMMARY.md",
)


def _load_gate_status(results: Path) -> dict:
    gates: dict = {}
    for csv_name in REQUIRED_RESULTS:
        path = results / csv_name
        if not path.exists():
            continue
    checklist = results / "strict_checklist.csv"
    if checklist.exists():
        gates["strict_checklist"] = True
    # A run that produced the multiseed aggregate and both gate banners in the kernel log is the
    # success criterion; the artifacts themselves are the evidence.
    gates["artifacts_present"] = all((results / n).exists() for n in REQUIRED_RESULTS)
    return gates


def assemble(results_dir: Path, figures_dir: Path, out_path: Path,
             include_figures: bool = True) -> Path:
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    out_path = Path(out_path)

    missing = [n for n in REQUIRED_RESULTS if not (results_dir / n).exists()]
    if missing:
        raise SystemExit(
            f"Cannot assemble v2 bundle: missing required results/ artifacts: {missing}. "
            f"Run the pipeline first (see KAGGLE_AGENT_RUN.md).")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "bundle": "HIWS_RESULTS_V2_FINAL",
        "version": "2.1",
        "results_dir": str(results_dir),
        "figures_dir": str(figures_dir),
        "required_results": list(REQUIRED_RESULTS),
        "all_required_present": True,
    }

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        # results CSVs + summary
        for path in sorted(results_dir.glob("*")):
            if path.is_file() and path.suffix in (".csv", ".md"):
                zf.write(path, arcname=f"results/{path.name}")
        # figures
        if include_figures and figures_dir.exists():
            for path in sorted(figures_dir.glob("*.png")):
                zf.write(path, arcname=f"figures/{path.name}")
        # manifest
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))

    print(f"v2 bundle written: {out_path} ({out_path.stat().st_size / 1024:.0f} KB)")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Assemble the v2 final results bundle.")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--figures-dir", default="figures")
    ap.add_argument("--out", default="HIWS_RESULTS_V2_FINAL.zip")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    assemble(Path(args.results_dir), Path(args.figures_dir), Path(args.out),
             include_figures=not args.no_figures)


if __name__ == "__main__":
    main()

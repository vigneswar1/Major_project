"""Generate ``manifest.json`` — the final-results provenance manifest (Phase 6).

The manifest records the dataset version, source-code commit, configuration hash, file
checksums and artifact inventory so every reported number is traceable to a specific code,
config and data version.  This is a deliverable of the final output structure described in the
Project A plan.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from .. import config


def _sha256_file(path: Path) -> str:
    """SHA-256 of a file's contents, returned as a hex string."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    """Current git commit SHA (or 'unknown' if not in a git checkout)."""
    git_dir = Path(config.REPO_ROOT) / ".git"
    head = git_dir / "HEAD"
    if not head.exists():
        return "unknown"
    try:
        ref = head.read_text().strip()
        if ref.startswith("ref:"):
            ref_path = git_dir / ref[4:].strip()
            return ref_path.read_text().strip()[:40]
        return ref[:40]
    except OSError:
        return "unknown"


def _git_branch() -> str:
    """Current git branch name (or 'unknown')."""
    git_dir = Path(config.REPO_ROOT) / ".git"
    head = git_dir / "HEAD"
    if not head.exists():
        return "unknown"
    try:
        ref = head.read_text().strip()
        if ref.startswith("ref:"):
            return ref[4:].strip().rsplit("/", 1)[-1]
        return "detached"
    except OSError:
        return "unknown"


def _file_hashes(directory: Path, patterns: tuple[str, ...] = ("*.py", "*.parquet", "*.csv",
                                                                "*.json", "*.md", "*.ipynb"),
                 max_files: int = 200) -> dict[str, str]:
    """SHA-256 of every file in *directory* matching *patterns*."""
    hashes: dict[str, str] = {}
    if not directory.exists():
        return hashes
    count = 0
    for pattern in patterns:
        for path in sorted(directory.rglob(pattern)):
            if not path.is_file():
                continue
            # skip large files that are too expensive to hash in the manifest
            if path.stat().st_size > 50 * 1024 * 1024:
                hashes[str(path.relative_to(directory))] = "too_large_to_hash"
                continue
            hashes[str(path.relative_to(directory))] = _sha256_file(path)
            count += 1
            if count >= max_files:
                return hashes
    return hashes


def build_manifest(results_dir: Path | None = None,
                   artifact_root: Path | None = None) -> dict:
    """Build the manifest dict.

    Parameters
    ----------
    results_dir : directory holding the result CSVs/figures.  Defaults to
        :data:`config.RESULTS_DIR`.
    artifact_root : directory holding the intermediate parquet/json artifacts.  Defaults to
        :data:`config.ARTIFACT_ROOT`.

    Returns a JSON-serialisable dict with sections for dataset, configuration, code and
    artifact inventory.
    """
    results_dir = results_dir or config.RESULTS_DIR
    artifact_root = artifact_root or config.ARTIFACT_ROOT

    results_files = _file_hashes(results_dir, patterns=("*.csv", "*.md", "*.json"))
    artifact_files = _file_hashes(artifact_root, patterns=("*.parquet", "*.json", "*.csv"))

    code_hashes = _file_hashes(config.REPO_ROOT / "src", patterns=("*.py",))

    # dataset version: look for a metadata file that records the dataset slug
    dataset_version = "unknown"
    ds_meta = config.METADATA_DIR / "dataset_info.json"
    if ds_meta.exists():
        try:
            dataset_version = json.loads(ds_meta.read_text()).get("dataset_slug", "unknown")
        except (OSError, json.JSONDecodeError):
            pass

    return {
        "project": config.PROJECT_NAME,
        "config_version": config.CONFIG_VERSION,
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "git": {
            "commit": _git_commit(),
            "branch": _git_branch(),
        },
        "dataset": {
            "slug": dataset_version,
            "gt_url": config.GT_URL,
            "gt_sha256": config.GT_SHA256,
        },
        "configuration": {
            "config_hash": config.config_hash(),
            "config_dict": config.config_dict(),
        },
        "artifacts": {
            "results": results_files,
            "artifacts": artifact_files,
        },
        "code": {
            "src_hashes": code_hashes,
        },
        "seeds": list(config.SEEDS),
        "epsilon": config.EPSILON,
        "alpha": config.ALPHA,
    }


def write_manifest(path: Path | None = None) -> Path:
    """Build and write the manifest to *path* (default ``results/manifest.json``)."""
    path = path or (config.RESULTS_DIR / "manifest.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str))
    return path

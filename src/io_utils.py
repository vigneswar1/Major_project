"""Artefact I/O: directories, manifest, hashing, and the artefact resolver.

The first attempt located inter-stage artefacts with
``next(Path("/kaggle/input").rglob(name))``, which silently picks an arbitrary match when a
filename appears in more than one attached notebook output.  That is the most likely explanation
for the unexplained 0.93-vs-0.65 discrepancy in PROJECT_CONTEXT.md 6.1.  This module replaces it
with an explicit, ordered search that records which file it chose and its sha256.

Every stage that writes an artefact registers it in ``ARTIFACT_ROOT/manifest.json``.  Readers call
:func:`resolve_artifact`, which returns the newest match and writes the resolution to
``MANIFEST_RESOLUTIONS`` so the provenance of a number is always traceable.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Iterable, Sequence

from . import config

MANIFEST_PATH = config.ARTIFACT_ROOT / "manifest.json"


# --------------------------------------------------------------------------------------
# Hashing / small files
# --------------------------------------------------------------------------------------
def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path | str, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")
    return path


def read_json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text())


def _json_default(value):
    if hasattr(value, "item"):          # numpy scalars
        return value.item()
    if hasattr(value, "tolist"):        # numpy arrays
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def ensure_dirs() -> None:
    """Create every output directory declared in :mod:`src.config` (idempotent, tolerant)."""
    for directory in config.ALL_OUTPUT_DIRS:
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError:
            # A read-only checkout must never fail a run; the specific write will report it.
            pass


def mirror_to_repo(path: Path | str, kind: str = "results") -> Path | None:
    """Copy a small output into the git checkout so it can be committed (M1-M7 acceptance)."""
    path = Path(path)
    if not config.MIRROR_TO_REPO or not path.exists():
        return None
    target_dir = config.REPO_RESULTS_DIR if kind == "results" else config.REPO_FIGURES_DIR
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / path.name
        if target.resolve() != path.resolve():
            shutil.copyfile(path, target)
        return target
    except OSError:
        # A read-only checkout must never fail a Kaggle run.
        return None


# --------------------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------------------
def _load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        try:
            return read_json(MANIFEST_PATH)
        except json.JSONDecodeError:
            return {"artifacts": {}, "resolutions": []}
    return {"artifacts": {}, "resolutions": []}


def _save_manifest(manifest: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, default=_json_default) + "\n")


def register_artifact(path: Path | str, stage: str, kind: str = "artifact",
                      extra: dict | None = None) -> dict:
    """Record a written artefact (name, stage, size, sha256, mtime) in the manifest."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    entry = {
        "name": path.name,
        "path": str(path),
        "stage": stage,
        "kind": kind,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path) if path.stat().st_size < (1 << 30) else None,
        "mtime": path.stat().st_mtime,
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if extra:
        entry.update(extra)
    manifest = _load_manifest()
    manifest.setdefault("artifacts", {})[path.name] = entry
    _save_manifest(manifest)
    return entry


def manifest_table() -> list[dict]:
    return list(_load_manifest().get("artifacts", {}).values())


def _search_roots() -> list[Path]:
    """Ordered search path for artefacts produced by an earlier Kaggle notebook.

    Explicit env override first, then this session's own output directory, then *all* attached
    notebook outputs (newest first), then the dataset mounts.
    """
    roots: list[Path] = []
    override = os.environ.get("HIWS_ARTIFACT_SEARCH")
    if override:
        roots.extend(Path(part) for part in override.split(os.pathsep) if part)
    roots.append(config.ARTIFACT_ROOT)
    notebook_root = config.KAGGLE_INPUT / "notebooks"
    if notebook_root.exists():
        candidates = [p for p in notebook_root.glob("*/*") if p.is_dir()]
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        roots.extend(candidates)
    roots.append(config.KAGGLE_INPUT)
    seen, ordered = set(), []
    for root in roots:
        try:
            key = root.resolve()
        except OSError:
            continue
        if key not in seen:
            seen.add(key)
            ordered.append(root)
    return ordered


def resolve_artifact(name: str, required: bool = True,
                     prefer: Sequence[str] | None = None) -> Path | None:
    """Find an artefact by filename, refusing to guess between ambiguous candidates.

    ``prefer`` is a sequence of path substrings that must appear (e.g. ``["seed42"]``); it is how a
    caller states which artefact it wants instead of accepting whatever sorts first.
    """
    matches: list[Path] = []
    for root in _search_roots():
        if not root.exists():
            continue
        try:
            for hit in root.rglob(name):
                if hit.is_file():
                    matches.append(hit)
        except (OSError, PermissionError):
            continue
    if prefer:
        filtered = [m for m in matches if all(token in str(m) for token in prefer)]
        if filtered:
            matches = filtered
    if not matches:
        if required:
            raise FileNotFoundError(
                f"artefact {name!r} not found. Searched: {[str(r) for r in _search_roots()]}. "
                "Run the producing notebook first, or set HIWS_ARTIFACT_SEARCH."
            )
        return None
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    chosen = matches[0]
    if len(matches) > 1:
        distinct = {sha256_file(m) if m.stat().st_size < (1 << 28) else str(m) for m in matches[:8]}
        if len(distinct) > 1:
            _record_resolution(name, chosen, matches)
    return chosen


def _record_resolution(name: str, chosen: Path, matches: Iterable[Path]) -> None:
    manifest = _load_manifest()
    manifest.setdefault("resolutions", []).append({
        "name": name,
        "chosen": str(chosen),
        "chosen_sha256": sha256_file(chosen) if chosen.stat().st_size < (1 << 28) else None,
        "alternatives": [str(m) for m in list(matches)[:10]],
        "ambiguous": True,
        "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    _save_manifest(manifest)
    print(f"[io_utils] WARNING ambiguous artefact {name!r}: chose {chosen} "
          f"({len(list(matches))} candidates; see manifest.json). Pin with `prefer=` or "
          f"HIWS_ARTIFACT_SEARCH.")


def ambiguity_report() -> list[dict]:
    """Every artefact that resolved with more than one distinct candidate (STRICT item 6)."""
    return [r for r in _load_manifest().get("resolutions", []) if r.get("ambiguous")]


# --------------------------------------------------------------------------------------
# Parquet helpers (pyarrow imported lazily so the test suite needs no pyarrow)
# --------------------------------------------------------------------------------------
def write_parquet(table, path: Path | str, compression: str = "zstd") -> Path:
    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression=compression)
    return path


def read_parquet_columns(path: Path | str, columns: Sequence[str] | None = None):
    import pyarrow.parquet as pq

    return pq.read_table(path, columns=list(columns) if columns else None)


def read_parquet_pandas(path: Path | str, columns: Sequence[str] | None = None):
    return read_parquet_columns(path, columns).to_pandas()


def embedding_columns(dim: int = config.EMB_DIM) -> list[str]:
    """Canonical embedding column names ``z00..z31``.  Never rename these."""
    return [f"z{i:02d}" for i in range(dim)]


def require_inputs(required: dict[str, str], stage: str) -> None:
    """Fail early with a readable message when a stage's upstream artefacts are missing.

    ``required`` maps an artefact path (relative to ``config.ARTIFACT_ROOT`` or absolute) to the
    notebook that produces it.  A raw ``FileNotFoundError`` mid-notebook gives no hint about
    ordering; this turns "file not found" into "run notebook N first".
    """
    missing = []
    for path, producer in required.items():
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = config.ARTIFACT_ROOT / path
        if not candidate.exists():
            missing.append((str(candidate), producer))
    if missing:
        lines = "\n".join(f"  - {path}\n      produced by {producer}" for path, producer in missing)
        raise FileNotFoundError(
            f"[{stage}] missing required upstream artefact(s):\n{lines}\n"
            f"Run the producing notebook(s) first, in the order listed in the README."
        )


def log(stage: str, message: str) -> None:
    print(f"[{stage}] {message}", flush=True)

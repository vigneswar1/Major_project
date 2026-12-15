"""Dataset discovery and physical-format reconnaissance (first attempt's Stage 1).

Stage 1 of the first attempt was correct and cheap; it is ported here unchanged in behaviour so
that notebook 01 can re-run it and record which physical files the run saw.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

from .. import config, io_utils


def dataset_root() -> Path:
    """Locate the dataset mount, preferring the pinned Kaggle path."""
    for candidate in config.DATASET_ROOT_CANDIDATES:
        if candidate.exists():
            return candidate
    root = config.KAGGLE_INPUT
    if root.exists():
        for path in root.rglob("ta1-cadets-e3-official*.json*"):
            if path.is_file():
                return path.parent.parent
    raise FileNotFoundError(
        f"dataset not found under {config.KAGGLE_INPUT}. Attach the Kaggle dataset "
        f"'{config.DATASET_DIR_NAME}' and re-run notebook 01."
    )


def part_key(path: Path) -> tuple[int, str]:
    """Order split parts naturally: base name before ``.1``, ``.2``."""
    suffix = str(path.name).rsplit(".", 1)[-1]
    return (int(suffix), path.name) if suffix.isdigit() else (0, path.name)


def discover_parts(root: Path | None = None,
                   min_bytes: int = config.MIN_DATASET_FILE_BYTES) -> dict[str, list[Path]]:
    """Group the large dataset parts by parent directory, in parse order."""
    root = Path(root or dataset_root())
    groups: dict[str, list[Path]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.stat().st_size >= min_bytes:
            groups.setdefault(str(path.parent), []).append(path)
    if not groups:
        raise FileNotFoundError(f"no file >= {min_bytes} bytes under {root}")
    return {parent: sorted(parts, key=part_key) for parent, parts in groups.items()}


def physical_format(path: Path) -> dict:
    """Head/tail bytes, first character, and whether the first line parses as JSON."""
    size = path.stat().st_size
    with open(path, "rb") as handle:
        head = handle.read(2048)
        handle.seek(max(size - 512, 0))
        tail = handle.read(512)
    first = next((chr(b) for b in head if b not in b" \t\r\n"), None)
    first_line = head.split(b"\n", 1)[0]
    parsed = None
    try:
        parsed = list(json.loads(first_line).keys())
    except Exception:
        parsed = None
    return {
        "path": str(path), "bytes": size, "gib": round(size / 1024 ** 3, 3),
        "first_char": first, "head": head[:160].decode("utf-8", "replace"),
        "tail": tail[-160:].decode("utf-8", "replace"),
        "ends_with_newline": tail.endswith(b"\n"),
        "first_line_keys": parsed,
    }


def record_structure(parts: list[Path], limit: int = config.PROBE_RECORD_LIMIT) -> dict:
    """Record-type / event-type / timestamp summary over the first ``limit`` records."""
    from .build_graph import unwrap_record

    types = Counter()
    events = Counter()
    ts_min = ts_max = None
    n = bad = 0
    for path in parts:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if n >= limit:
                    break
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    bad += 1
                    continue
                n += 1
                record_type, content = unwrap_record(record)
                types[record_type] += 1
                if record_type == "Event":
                    events[str(content.get("type"))] += 1
                    try:
                        ts = int(content.get("timestampNanos"))
                    except (TypeError, ValueError):
                        continue
                    ts_min = ts if ts_min is None or ts < ts_min else ts_min
                    ts_max = ts if ts_max is None or ts > ts_max else ts_max
    return {"records": n, "bad": bad, "record_types": dict(types.most_common()),
            "event_types": dict(events.most_common(20)),
            "ts_min_ns": ts_min, "ts_max_ns": ts_max}


def environment() -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cwd": str(Path.cwd()),
    }
    try:
        import numpy
        info["numpy"] = numpy.__version__
    except ImportError:
        pass
    for name in ("pandas", "pyarrow", "scipy", "sklearn", "torch", "gensim"):
        try:
            module = __import__(name)
            info[name] = getattr(module, "__version__", "?")
        except ImportError:
            info[name] = "MISSING"
    try:
        import torch
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError:
        pass
    return info


def run_probe(save: bool = True) -> dict:
    """Full probe: environment, part discovery, physical format, record structure."""
    started = time.time()
    config.ensure_dirs()
    report = {"environment": environment(), "dataset_root": str(dataset_root())}
    groups = discover_parts()
    report["groups"] = {parent: [physical_format(p) for p in parts] for parent, parts in groups.items()}
    report["total_gib"] = round(sum(f["gib"] for files in report["groups"].values() for f in files), 3)
    report["structure"] = {parent: record_structure(parts) for parent, parts in groups.items()}
    report["elapsed_s"] = round(time.time() - started, 1)
    if save:
        path = config.METADATA_DIR / "stage1_probe.json"
        io_utils.write_json(path, report)
        io_utils.register_artifact(path, stage="01_probe", kind="metadata")
        report["saved"] = str(path)
    return report

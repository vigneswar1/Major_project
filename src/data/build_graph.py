"""Streaming CDM18 -> ``nodes.parquet`` + ``edges.parquet``.

Refactored from the first attempt's Stage 2, which is correct: it streams all five parts, carries
partial JSON lines across file splits, and produced 0 bad lines out of 22,345,275 in 9.1 minutes.
Behaviour is preserved; what changed is that the logic is importable, the constants come from
:mod:`src.config`, and the run is driven by :func:`build_graph` instead of notebook globals.

Node types: 0 unknown, 1 subject/process, 2 file, 3 netflow, 4 srcsink, 5 pipe, 6 principal,
7 host, 8 memory, 9 other.
"""
from __future__ import annotations

import json
import time
import zlib
from array import array
from collections import Counter
from pathlib import Path

import numpy as np

from .. import config, io_utils

NODE_TYPES = {
    "UNKNOWN": 0, "SUBJECT": 1, "FILE": 2, "NETFLOW": 3, "SRCSINK": 4,
    "PIPE": 5, "PRINCIPAL": 6, "HOST": 7, "MEMORY": 8, "OTHER": 9,
}
ENTITY_TYPE_CODES = {
    "FileObject": 2, "MemoryObject": 8, "UnnamedPipeObject": 5, "SrcSinkObject": 4,
    "RegistryKey": 9, "Device": 9, "IpcObject": 9, "SocketObject": 9, "KernelObject": 9,
}
NETWORK_EVENTS = ("CONNECT", "ACCEPT", "SENDTO", "RECVFROM", "BIND", "LISTEN")
PROCESS_EVENTS = ("FORK", "EXECUTE", "CLONE", "EXIT", "MODIFY_PROCESS")

EDGE_SCHEMA = [
    ("ts", "int64"), ("seq", "int64"), ("etype", "int16"),
    ("subj", "int32"), ("obj1", "int32"), ("obj2", "int32"),
    ("host_id", "int16"), ("exec_id", "int32"), ("syscall_id", "int32"),
    ("obj1_bucket", "int32"), ("obj2_bucket", "int32"), ("ppid", "int32"),
]
NODE_SCHEMA = [
    ("node_id", "int32"), ("uuid", "string"), ("node_type", "int8"),
    ("host_id", "int16"), ("pid", "int32"), ("ppid", "int32"),
    ("exec_id", "int32"), ("first_ts", "int64"), ("last_ts", "int64"),
    ("event_count", "int32"), ("name", "string"),
]


# --------------------------------------------------------------------------------------
# CDM18 helpers
# --------------------------------------------------------------------------------------
def unwrap_record(record: dict) -> tuple[str, dict]:
    """Return ``(record_type, content)`` for a CDM18 union record."""
    datum = record.get("datum")
    if isinstance(datum, dict):
        for key, value in datum.items():
            if isinstance(key, str) and key.startswith(config.CDM_PREFIX):
                return key.rsplit(".", 1)[-1], (value if isinstance(value, dict) else {})
        return "RAW", datum
    return "RAW", record if isinstance(record, dict) else {}


def scalar(value):
    """Unwrap an Avro union scalar such as ``{"long": 5}``."""
    if isinstance(value, dict) and len(value) == 1:
        key = next(iter(value))
        if key in ("long", "int", "string", "float", "double", "boolean"):
            return value[key]
    return value


def uuid_of(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, dict):
        if config.CDM_UUID_KEY in value:
            value = value[config.CDM_UUID_KEY]
        elif "uuid" in value:
            value = value["uuid"]
        else:
            value = next((v for v in value.values() if isinstance(v, str) and len(v) >= 32), None)
        value = scalar(value)
    if isinstance(value, str):
        return value.strip().upper()
    return None


def props_of(content: dict) -> dict:
    props = content.get("properties")
    if isinstance(props, dict):
        if "map" in props and isinstance(props["map"], dict):
            return props["map"]
        return props
    return {}


def basename(path, limit: int = 200) -> str | None:
    if not isinstance(path, str):
        return None
    path = path.strip().rstrip("/")
    if not path:
        return None
    if "/" in path:
        path = path.rsplit("/", 1)[-1]
    return path[:limit] if path else None


def hash_path(path, limit: int = 0x7FFFFFFF) -> int:
    if not isinstance(path, str) or not path:
        return 0
    return zlib.crc32(path.encode("utf-8", "replace")) & limit


def iter_json_lines(paths) -> "list[str]":
    """Yield complete JSON lines across split parts, carrying partial lines between files.

    This is the part of the first attempt that must not be rewritten: the dataset is split at
    arbitrary byte offsets, so a line can straddle two parts.
    """
    carry = b""
    for path in paths:
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(config.PARSE_CHUNK_BYTES)
                if not chunk:
                    break
                data = carry + chunk
                lines = data.split(b"\n")
                carry = lines.pop()
                for line in lines:
                    if line.strip():
                        yield line
        stripped = carry.strip()
        if stripped.endswith(b"}"):
            yield stripped
            carry = b""
        elif stripped:
            carry = stripped
        else:
            carry = b""


# --------------------------------------------------------------------------------------
# The builder
# --------------------------------------------------------------------------------------
class GraphBuilder:
    """Accumulates nodes into compact buffers and edges into parquet row groups."""

    def __init__(self, edges_path: Path, nodes_path: Path):
        self.edges_path = Path(edges_path)
        self.nodes_path = Path(nodes_path)
        self.uuid2id: dict[str, int] = {}
        self.node_type = array("b")
        self.node_host = array("h")
        self.node_pid = array("i")
        self.node_ppid = array("i")
        self.node_exec = array("i")
        self.node_first = array("q")
        self.node_last = array("q")
        self.node_count = array("i")
        self.name_buf = bytearray()
        self.name_off = array("q")
        self.name_len = array("i")
        self.uuid_buf = bytearray()
        self.uuid_off = array("q")
        self.uuid_len = array("i")
        self.host_names: dict[str, int] = {}
        self.exec_names: dict[str, int] = {}
        self.syscall_names: dict[str, int] = {}
        self.event_type_ids: dict[str, int] = {}
        self.record_type_counts = Counter()
        self.event_type_counts = Counter()
        self.edges_written = 0
        self.bad_lines = 0
        self.total_lines = 0
        self._edge_buffers = {name: array(dtype) for name, dtype in (
            ("ts", "q"), ("seq", "q"), ("etype", "h"), ("subj", "i"), ("obj1", "i"),
            ("obj2", "i"), ("host", "h"), ("exec", "i"), ("sys", "i"), ("b1", "i"),
            ("b2", "i"), ("ppid", "i"))}
        self._writer = None

    # -- ids ---------------------------------------------------------------------------
    def host_id_of(self, host) -> int:
        if host is None:
            return -1
        if host not in self.host_names:
            self.host_names[str(host)] = len(self.host_names)
        return self.host_names[str(host)]

    def exec_id_of(self, name) -> int:
        if not name:
            return -1
        if name not in self.exec_names:
            self.exec_names[name] = len(self.exec_names)
        return self.exec_names[name]

    def syscall_id_of(self, name) -> int:
        if not name:
            return -1
        if name not in self.syscall_names:
            self.syscall_names[name] = len(self.syscall_names)
        return self.syscall_names[name]

    def get_node(self, uuid: str, default_type: int = 0) -> int:
        node_id = self.uuid2id.get(uuid)
        if node_id is not None:
            return node_id
        node_id = len(self.uuid2id)
        self.uuid2id[uuid] = node_id
        self.node_type.append(default_type)
        self.node_host.append(-1)
        self.node_pid.append(-1)
        self.node_ppid.append(-1)
        self.node_exec.append(-1)
        self.node_first.append(0)
        self.node_last.append(0)
        self.node_count.append(0)
        self.name_off.append(len(self.name_buf))
        self.name_len.append(0)
        encoded = uuid.encode("utf-8", "replace")
        self.uuid_off.append(len(self.uuid_buf))
        self.uuid_len.append(len(encoded))
        self.uuid_buf.extend(encoded)
        return node_id

    def set_name(self, node_id: int, name, limit: int = 256) -> None:
        if not name:
            return
        encoded = str(name).encode("utf-8", "replace")[:limit]
        self.name_off[node_id] = len(self.name_buf)
        self.name_len[node_id] = len(encoded)
        self.name_buf.extend(encoded)

    def _name_is_empty(self, node_id: int) -> bool:
        return self.name_len[node_id] == 0

    # -- parquet -----------------------------------------------------------------------
    def _ensure_writer(self):
        if self._writer is None:
            import pyarrow as pa

            import pyarrow.parquet as pq
            schema = pa.schema([(name, getattr(pa, typ)()) for name, typ in EDGE_SCHEMA])
            self.edges_path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = pq.ParquetWriter(self.edges_path, schema, compression="zstd")
        return self._writer

    def flush_edges(self) -> None:
        n = len(self._edge_buffers["ts"])
        if n == 0:
            return
        import pyarrow as pa

        writer = self._ensure_writer()
        dtypes = {"ts": np.int64, "seq": np.int64, "etype": np.int16, "subj": np.int32,
                  "obj1": np.int32, "obj2": np.int32, "host": np.int16, "exec": np.int32,
                  "sys": np.int32, "b1": np.int32, "b2": np.int32, "ppid": np.int32}
        columns = {
            "ts": "ts", "seq": "seq", "etype": "etype", "subj": "subj", "obj1": "obj1",
            "obj2": "obj2", "host_id": "host", "exec_id": "exec", "syscall_id": "sys",
            "obj1_bucket": "b1", "obj2_bucket": "b2", "ppid": "ppid",
        }
        table = pa.table({
            target: pa.array(np.frombuffer(self._edge_buffers[source], dtype=dtypes[source]).copy())
            for target, source in columns.items()
        })
        writer.write_table(table, row_group_size=max(1, n // 2))
        self.edges_written += n
        for buffer in self._edge_buffers.values():
            del buffer[:]

    # -- records -----------------------------------------------------------------------
    def process_record(self, record: dict) -> None:
        record_type, content = unwrap_record(record)
        self.record_type_counts[record_type] += 1

        if record_type == "Event":
            self._process_event(content)
            return

        uuid = uuid_of(content.get("uuid")) if content.get("uuid") is not None else None
        if uuid is None:
            return
        node_id = self.get_node(uuid)

        if record_type == "Subject":
            self.node_type[node_id] = NODE_TYPES["SUBJECT"]
            for key in ("cmd", "path", "exec", "name"):
                value = content.get(key)
                value = scalar(value) if isinstance(value, dict) else value
                if isinstance(value, str) and value:
                    self.set_name(node_id, basename(value))
                    break
            for key, buffer in (("pid", self.node_pid), ("ppid", self.node_ppid)):
                try:
                    buffer[node_id] = int(scalar(content.get(key)))
                except (TypeError, ValueError):
                    pass
            if self.node_host[node_id] == -1:
                self.node_host[node_id] = self.host_id_of(content.get("hostId"))
        elif record_type in ENTITY_TYPE_CODES:
            self.node_type[node_id] = ENTITY_TYPE_CODES[record_type]
            for key in ("path", "name", "baseObject", "filename"):
                value = content.get(key)
                value = scalar(value) if isinstance(value, dict) else value
                if isinstance(value, str) and value:
                    if self._name_is_empty(node_id):
                        self.set_name(node_id, value)
                    break
        elif record_type == "NetFlowObject":
            self.node_type[node_id] = NODE_TYPES["NETFLOW"]
            if self._name_is_empty(node_id):
                local = (scalar(content.get("localAddress")), scalar(content.get("localPort")))
                remote = (scalar(content.get("remoteAddress")), scalar(content.get("remotePort")))
                self.set_name(node_id, f"{local[0]}:{local[1]}->{remote[0]}:{remote[1]}")
        elif record_type == "Principal":
            self.node_type[node_id] = NODE_TYPES["PRINCIPAL"]
        elif record_type == "Host":
            self.node_type[node_id] = NODE_TYPES["HOST"]
            host_name = scalar(content.get("hostName"))
            if isinstance(host_name, str) and host_name:
                self.host_id_of(host_name)
                if self._name_is_empty(node_id):
                    self.set_name(node_id, host_name)

    def _process_event(self, content: dict) -> None:
        event_type = str(content.get("type") or "UNKNOWN")
        if event_type not in self.event_type_ids:
            self.event_type_ids[event_type] = len(self.event_type_ids)
        etype = self.event_type_ids[event_type]
        self.event_type_counts[event_type] += 1

        try:
            ts = int(content.get("timestampNanos"))
        except (TypeError, ValueError):
            ts = 0
        try:
            seq = int(scalar(content.get("sequence")))
        except (TypeError, ValueError):
            seq = -1

        subject = uuid_of(content.get("subject"))
        object1 = uuid_of(content.get("predicateObject"))
        object2 = uuid_of(content.get("predicateObject2"))

        props = props_of(content)
        exec_name = basename(props.get("exec"))
        try:
            ppid = int(props.get("ppid"))
        except (TypeError, ValueError):
            ppid = -1
        host_id = self.host_id_of(content.get("hostId"))

        subject_id = -1
        if subject:
            subject_id = self.get_node(subject, NODE_TYPES["SUBJECT"])
            self.node_count[subject_id] += 1
            if self.node_first[subject_id] == 0 or ts < self.node_first[subject_id]:
                self.node_first[subject_id] = ts
            if ts > self.node_last[subject_id]:
                self.node_last[subject_id] = ts
            if self.node_host[subject_id] == -1 and host_id >= 0:
                self.node_host[subject_id] = host_id
            if exec_name:
                self.node_exec[subject_id] = self.exec_id_of(exec_name)

        upper = event_type.upper()
        if any(token in upper for token in NETWORK_EVENTS):
            default_object_type = NODE_TYPES["NETFLOW"]
        elif any(token in upper for token in PROCESS_EVENTS):
            default_object_type = NODE_TYPES["SUBJECT"]
        else:
            default_object_type = NODE_TYPES["FILE"]

        object1_id = -1
        if object1:
            object1_id = self.get_node(object1, default_object_type)
            path = scalar(content.get("predicateObjectPath"))
            if isinstance(path, str) and self._name_is_empty(object1_id):
                self.set_name(object1_id, path)
        object2_id = -1
        if object2:
            object2_id = self.get_node(object2, default_object_type)
            path = scalar(content.get("predicateObject2Path"))
            if isinstance(path, str) and self._name_is_empty(object2_id):
                self.set_name(object2_id, path)

        buffers = self._edge_buffers
        buffers["ts"].append(ts)
        buffers["seq"].append(seq)
        buffers["etype"].append(etype)
        buffers["subj"].append(subject_id)
        buffers["obj1"].append(object1_id)
        buffers["obj2"].append(object2_id)
        buffers["host"].append(host_id)
        buffers["exec"].append(self.exec_id_of(exec_name))
        buffers["sys"].append(self.syscall_id_of(scalar(content.get("name"))))
        buffers["b1"].append(hash_path(scalar(content.get("predicateObjectPath"))))
        buffers["b2"].append(hash_path(scalar(content.get("predicateObject2Path"))))
        buffers["ppid"].append(ppid)

        if len(buffers["ts"]) >= config.EDGE_FLUSH_ROWS:
            self.flush_edges()

    # -- output ------------------------------------------------------------------------
    def write_nodes(self) -> Path:
        import pyarrow as pa

        import pyarrow.parquet as pq
        n = len(self.uuid2id)
        node_type = np.frombuffer(self.node_type, dtype=np.int8).copy()
        node_host = np.frombuffer(self.node_host, dtype=np.int16).copy()
        node_pid = np.frombuffer(self.node_pid, dtype=np.int32).copy()
        node_ppid = np.frombuffer(self.node_ppid, dtype=np.int32).copy()
        node_exec = np.frombuffer(self.node_exec, dtype=np.int32).copy()
        node_first = np.frombuffer(self.node_first, dtype=np.int64).copy()
        node_last = np.frombuffer(self.node_last, dtype=np.int64).copy()
        node_count = np.frombuffer(self.node_count, dtype=np.int32).copy()
        name_off = np.frombuffer(self.name_off, dtype=np.int64)
        name_len = np.frombuffer(self.name_len, dtype=np.int32)
        uuid_off = np.frombuffer(self.uuid_off, dtype=np.int64)
        uuid_len = np.frombuffer(self.uuid_len, dtype=np.int32)

        schema = pa.schema([(name, getattr(pa, typ)()) for name, typ in NODE_SCHEMA])
        self.nodes_path.parent.mkdir(parents=True, exist_ok=True)
        writer = pq.ParquetWriter(self.nodes_path, schema, compression="zstd")
        chunk = 2_000_000
        try:
            for start in range(0, n, chunk):
                end = min(n, start + chunk)
                names = [self.name_buf[name_off[i]:name_off[i] + name_len[i]].decode("utf-8", "replace")
                         if name_len[i] else "" for i in range(start, end)]
                uuids = [self.uuid_buf[uuid_off[i]:uuid_off[i] + uuid_len[i]].decode("utf-8", "replace")
                         for i in range(start, end)]
                writer.write_table(pa.table({
                    "node_id": pa.array(np.arange(start, end, dtype=np.int32)),
                    "uuid": pa.array(uuids, pa.string()),
                    "node_type": pa.array(node_type[start:end]),
                    "host_id": pa.array(node_host[start:end]),
                    "pid": pa.array(node_pid[start:end]),
                    "ppid": pa.array(node_ppid[start:end]),
                    "exec_id": pa.array(node_exec[start:end]),
                    "first_ts": pa.array(node_first[start:end]),
                    "last_ts": pa.array(node_last[start:end]),
                    "event_count": pa.array(node_count[start:end]),
                    "name": pa.array(names, pa.string()),
                }))
        finally:
            writer.close()
        return self.nodes_path

    def dictionaries(self) -> dict:
        return {
            "event_type_ids": self.event_type_ids,
            "syscall_names": self.syscall_names,
            "exec_names": self.exec_names,
            "host_names": self.host_names,
            "record_type_counts": dict(self.record_type_counts),
            "event_type_counts": dict(self.event_type_counts),
            "nodes": len(self.uuid2id),
            "edges": self.edges_written,
            "bad_lines": self.bad_lines,
            "total_lines": self.total_lines,
        }

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------
def build_graph(parts_by_group: dict[str, list[Path]], out_dir: Path | None = None,
                progress_every: int = 1_000_000, verbose: bool = True) -> dict:
    """Parse every group of parts into the two parquet artefacts and the dictionary JSON."""
    out_dir = Path(out_dir or config.PROCESSED_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes_path = out_dir / "nodes.parquet"
    edges_path = out_dir / "edges.parquet"

    builder = GraphBuilder(edges_path, nodes_path)
    started = time.time()
    start = time.time()
    try:
        for group, parts in parts_by_group.items():
            if verbose:
                io_utils.log("build_graph", f"group {group} ({len(parts)} parts)")
            for line in iter_json_lines(parts):
                builder.total_lines += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    builder.bad_lines += 1
                    continue
                builder.process_record(record)
                if verbose and builder.total_lines % progress_every == 0:
                    elapsed = time.time() - start
                    io_utils.log("build_graph",
                                 f"{builder.total_lines / 1e6:.1f}M lines, "
                                 f"{len(builder.uuid2id) / 1e6:.2f}M nodes, "
                                 f"{builder.edges_written / 1e6:.1f}M edges, "
                                 f"{builder.bad_lines} bad, {elapsed / 60:.1f} min")
        builder.flush_edges()
    finally:
        builder.close()

    builder.write_nodes()
    dictionaries = builder.dictionaries()
    dictionaries["elapsed_min"] = round((time.time() - started) / 60, 2)

    dict_path = out_dir.parent / "metadata" / "stage2_dictionaries.json"
    io_utils.write_json(dict_path, dictionaries)
    io_utils.register_artifact(nodes_path, stage="02_build_graph")
    io_utils.register_artifact(edges_path, stage="02_build_graph")
    io_utils.register_artifact(dict_path, stage="02_build_graph", kind="metadata")

    nodes_table_report = _node_type_counts(nodes_path)
    dictionaries["node_type_counts"] = nodes_table_report
    io_utils.write_json(dict_path, dictionaries)
    return {"nodes": str(nodes_path), "edges": str(edges_path), "dictionaries": str(dict_path),
            "stats": dictionaries}


def _node_type_counts(nodes_path: Path) -> dict[str, int]:
    try:
        table = io_utils.read_parquet_columns(nodes_path, ["node_type"])
        counts = Counter(table.column("node_type").to_pylist())
        return {str(k): int(v) for k, v in sorted(counts.items())}
    except Exception:                        # pragma: no cover - reporting only
        return {}

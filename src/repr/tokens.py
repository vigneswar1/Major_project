"""Event tokens and the Word2Vec sequence representation (first attempt's Stage 3 cells 4-5).

A token identifies "which system call, on what kind of object":

    token_id = etype * 16 + node_type(obj1)

which is exactly what the first attempt used (483 possible ids, 54 observed).  Keeping the
stride in :mod:`src.config` means the token id space is stable across stages - a notebook must
never recompute it differently.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import config


def object_types(object_ids, node_types: np.ndarray) -> np.ndarray:
    """Map object node ids to their node-type code, 0 where the id is missing."""
    objects = np.asarray(object_ids, dtype=np.int64)
    out = np.zeros(objects.shape, dtype=np.int16)
    valid = objects >= 0
    out[valid] = node_types[np.clip(objects[valid], 0, len(node_types) - 1)]
    return out


def token_ids(event_types, object_type_codes) -> np.ndarray:
    stride = config.TOKEN_OBJ_STRIDE
    return (np.asarray(event_types, dtype=np.int32) * stride
            + np.asarray(object_type_codes, dtype=np.int32))


def token_string(token_id: int, event_names: dict[int, str]) -> str:
    stride = config.TOKEN_OBJ_STRIDE
    event = event_names.get(int(token_id) // stride, f"T{int(token_id) // stride}")
    obj = config.OBJ_TYPE_NAMES.get(int(token_id) % stride, "x")
    return f"{event}|{obj}"


def token_string_table(tokens: np.ndarray, event_names: dict[int, str]) -> dict[int, str]:
    return {int(t): token_string(int(t), event_names) for t in np.unique(tokens)}


def sequence_groups(subject, period, split, timestamps, min_events: int = config.MIN_OBSERVATION_EVENTS):
    """Group edge indices into (subject, period, split) sequences sorted by time.

    Returns ``(starts, ends, order)`` so callers can slice any aligned array with ``order``.
    """
    subject = np.asarray(subject, dtype=np.int64)
    period = np.asarray(period, dtype=np.int64)
    split = np.asarray(split, dtype=np.int64)
    ts = np.asarray(timestamps, dtype=np.int64)
    order = np.lexsort((ts, split, period, subject))
    s, p, w = subject[order], period[order], split[order]
    if len(s) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64), order
    new_group = np.ones(len(s), dtype=bool)
    new_group[1:] = (s[1:] != s[:-1]) | (p[1:] != p[:-1]) | (w[1:] != w[:-1])
    starts = np.flatnonzero(new_group)
    ends = np.r_[starts[1:], len(s)]
    keep = (ends - starts) >= min_events
    return starts[keep], ends[keep], order


def write_corpus(path: Path, starts, ends, tokens_ordered, strings: dict[int, str]) -> int:
    """One observation per line, space-separated token strings (gensim ``corpus_file`` format)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as handle:
        for a, b in zip(starts, ends):
            seq = tokens_ordered[a:b]
            handle.write(" ".join(strings[int(t)] for t in seq))
            handle.write("\n")
            n += 1
    return n


def train_word2vec(corpus_path: Path, **overrides):
    """Train the skip-gram model with the pinned hyper-parameters."""
    from gensim.models import Word2Vec

    params = dict(
        corpus_file=str(corpus_path),
        vector_size=config.W2V_VECTOR_SIZE,
        window=config.W2V_WINDOW,
        min_count=config.W2V_MIN_COUNT,
        sg=config.W2V_SG,
        workers=4,
        epochs=config.W2V_EPOCHS,
        seed=config.PRIMARY_SEED,
        sample=config.W2V_SAMPLE,
        ns_exponent=0.75,
    )
    params.update(overrides)
    return Word2Vec(**params)


def token_vector_matrix(model, strings: dict[int, str],
                        n_tokens: int | None = None) -> np.ndarray:
    """Dense ``(n_tokens, dim)`` matrix; unseen tokens stay zero and are counted by the caller."""
    dim = config.W2V_VECTOR_SIZE
    size = int(n_tokens or (max(strings) + 1 if strings else 0))
    matrix = np.zeros((size, dim), dtype=np.float32)
    for token_id, string in strings.items():
        if string in model.wv:
            matrix[int(token_id)] = model.wv[string]
    return matrix


def sequence_mean(h0_matrix: np.ndarray, starts, ends, tokens_ordered,
                  token_vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean token vector per sequence, L2-normalised.  Returns ``(h0, group_keys)``.

    ``group_keys`` is the aligned ``(node_id, period, split)`` key per row so the caller can join
    the sequence representation back onto the observation table.
    """
    dim = token_vectors.shape[1] if token_vectors.ndim == 2 else config.W2V_VECTOR_SIZE
    out = np.zeros((len(starts), dim), dtype=np.float32)
    for i, (a, b) in enumerate(zip(starts, ends)):
        seq = tokens_ordered[a:b]
        if len(seq) == 0:
            continue
        mean = token_vectors[np.asarray(seq, dtype=np.int64)].mean(axis=0)
        norm = np.linalg.norm(mean)
        out[i] = mean / norm if norm > 0 else mean
    return out, starts

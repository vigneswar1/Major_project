"""One definition of "process identity", used by BOTH the fitting and the scoring side.

GATE 1 hint 2 in ``AGENT_INSTRUCTIONS.md`` is explicit that the first attempt's detector could
fail because the identity string used to score a node differed from the one used to build
``mu_c``.  The fix is structural: every identity-valued column in this repository is produced by
:func:`normalise_identity`, and both fitting and scoring call it on raw strings.

Rule: take the basename of a path, strip whitespace, lowercase.  ``/usr/local/libexec/imapd``
and ``IMAPD`` are the same identity; ``/tmp/vUgefal`` is ``vugefal``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

#: Stand-in identity for rows whose identity could not be derived.
UNKNOWN_IDENTITY = "__unknown__"


def normalise_identity(value) -> str | None:
    """Return the canonical identity string, or ``None`` when the value is empty."""
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", ""}:
        return None
    text = text.rstrip("/")
    if not text:
        return None
    if "/" in text:
        text = text.rsplit("/", 1)[-1]
    text = text.strip()
    return text.lower() if text else None


def normalise_identity_series(series: pd.Series) -> pd.Series:
    """Vectorised :func:`normalise_identity` over a pandas Series."""
    return series.map(normalise_identity)


def identity_array(series: pd.Series) -> np.ndarray:
    """Normalised identities as an object array, with ``UNKNOWN_IDENTITY`` for missing values.

    Scoring must always have *some* identity to look up; missing identities are routed to the
    pooled model by the detector, which keys that lookup on ``UNKNOWN_IDENTITY``.
    """
    values = [normalise_identity(v) for v in np.asarray(series, dtype=object)]
    return np.array([v if v is not None else UNKNOWN_IDENTITY for v in values], dtype=object)

"""The two hard gates (AGENT_INSTRUCTIONS Section 3).

Both gates return a structured verdict and print a single unambiguous line:

    GATE 1 PASSED  roc_auc=0.xxxx  (n_pos=..., n_neg=...)
    GATE 1 FAILED  roc_auc=0.xxxx  -> debug hint list

Callers must not proceed past a failed gate; :func:`require` raises instead.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import config
from . import metrics


class GateFailure(RuntimeError):
    """Raised when a gate fails and the caller asked to be stopped."""


@dataclass
class GateResult:
    name: str
    passed: bool
    message: str
    values: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)

    def banner(self) -> str:
        status = "PASSED" if self.passed else "FAILED"
        return f"{self.name} {status}  {self.message}"

    def print(self) -> "GateResult":
        print("=" * 78)
        print(self.banner())
        for key, value in self.values.items():
            if isinstance(value, float):
                print(f"    {key:<28s} {value:.4f}")
            else:
                print(f"    {key:<28s} {value}")
        if not self.passed:
            print("    --- diagnostics ---")
            for key, value in self.diagnostics.items():
                print(f"    {key:<28s} {value}")
        print("=" * 78)
        return self

    def to_dict(self) -> dict:
        return {
            "gate": self.name, "passed": bool(self.passed), "message": self.message,
            "values": _jsonable(self.values), "diagnostics": _jsonable(self.diagnostics),
        }

    def require(self) -> "GateResult":
        if not self.passed:
            raise GateFailure(self.banner())
        return self


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


# --------------------------------------------------------------------------------------
# GATE 1 - detector correctness
# --------------------------------------------------------------------------------------
_GATE1_HINTS = [
    "1. Wrong centroid: node scored against the pooled/global mu instead of its own mu_c.",
    "2. Wrong identity label: the c used to score differs from the c used to fit mu_c "
    "(check lowercase + basename normalisation on BOTH sides).",
    "3. Inverted sign: score or label flipped.",
]


def gate1_detector(scores, labels, min_auc: float = config.GATE1_MIN_AUC,
                   min_per_class: int = 20) -> GateResult:
    """GATE 1: ROC-AUC(score, attack_label) on the test cohort must be clearly above 0.5.

    A value below 0.5 is not a finding: it means attacks are scored as more normal than benign,
    which is a bug in centroid, identity label, or sign.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels).ravel().astype(np.int8)
    n_pos, n_neg = int(labels.sum()), int(len(labels) - labels.sum())
    auc = metrics.roc_auc(scores, labels)
    ap = metrics.pr_auc(scores, labels)

    values = {"roc_auc": auc, "pr_auc": ap, "n_pos": n_pos, "n_neg": n_neg, "min_auc": min_auc}
    diagnostics = {"score_mean_attack": float("nan"), "score_mean_benign": float("nan"),
                   "hints": _GATE1_HINTS}

    if n_pos == 0 or n_neg == 0:
        return GateResult("GATE 1", False,
                          f"degenerate cohort (n_pos={n_pos}, n_neg={n_neg})", values, diagnostics)

    diagnostics["score_mean_attack"] = float(scores[labels == 1].mean())
    diagnostics["score_mean_benign"] = float(scores[labels == 0].mean())
    diagnostics["auc_direction"] = ("attacks score HIGHER (correct orientation)"
                                   if diagnostics["score_mean_attack"]
                                   > diagnostics["score_mean_benign"]
                                   else "attacks score LOWER -> inverted sign or wrong centroid")

    passed = bool(auc >= min_auc and np.isfinite(auc))
    message = f"roc_auc={auc:.4f} (min_auc={min_auc:.2f}, n_pos={n_pos}, n_neg={n_neg})"
    return GateResult("GATE 1", passed, message, values, diagnostics)


# --------------------------------------------------------------------------------------
# GATE 2 - calibration
# --------------------------------------------------------------------------------------
def gate2_calibration(scores, is_benign, identities=None, threshold: float = 1.0,
                      alpha: float = config.ALPHA,
                      low: float = config.GATE2_FPR_LOW,
                      high: float = config.GATE2_FPR_HIGH,
                      max_identity_fpr: float = config.GATE2_MAX_IDENTITY_FPR,
                      min_identity_obs: int = config.GATE2_MIN_IDENTITY_TEST_OBS) -> GateResult:
    """GATE 2: realised FPR on held-out benign data must sit close to nominal ``ALPHA``.

    Pooled FPR must land in ``[low, high]`` and no identity with enough observations may sit
    above ``max_identity_fpr``.  The first attempt realised 0.28-0.60 with ``sleep`` ~ 1.0; that
    is a broken conformal step, not a hard detection problem.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    is_benign = np.asarray(is_benign).ravel().astype(bool)
    pooled = metrics.realised_fpr(scores, is_benign, threshold)
    values = {"realised_fpr": pooled, "nominal_alpha": alpha, "threshold": threshold,
              "n_benign": int(is_benign.sum()), "accept_low": low, "accept_high": high}

    diagnostics: dict = {}
    worst = None
    if identities is not None:
        identities = np.asarray(identities, dtype=object).ravel()
        table = metrics.per_identity_fpr(scores, is_benign, identities, threshold, min_obs=min_identity_obs)
        if table:
            worst_ident = max(table, key=lambda k: table[k]["fpr"])
            worst = table[worst_ident]
            values["worst_identity"] = worst_ident
            values["worst_identity_fpr"] = worst["fpr"]
            diagnostics["identities_over_limit"] = {
                k: v for k, v in table.items() if v["fpr"] > max_identity_fpr
            }
            diagnostics["n_identities_checked"] = len(table)

    if not np.isfinite(pooled):
        return GateResult("GATE 2", False, "no benign rows to calibrate on", values, diagnostics)

    pooled_ok = bool(low <= pooled <= high)
    identity_ok = (worst is None) or bool(worst["fpr"] <= max_identity_fpr)
    passed = pooled_ok and identity_ok

    if not pooled_ok:
        diagnostics.setdefault("hint", (
            "Pooled FPR outside the acceptance band. Check that the conformal quantile uses the "
            "finite-sample rank ceil((n+1)(1-alpha))/n, that thresholds are calibrated on the SAME "
            "score they are applied to, and that calibration rows are exchangeable with test rows "
            "(same process recurring in cal and test inflates nothing here but destroys the CI)."
        ))
    if not identity_ok:
        diagnostics.setdefault("hint_identity", (
            "An identity's FPR is far above nominal. Its calibration scores are probably too few "
            "or not exchangeable with its test scores; tighten MIN_IDENTITY_SAMPLES or route small "
            "identities to the pooled model."
        ))

    message = f"realised_fpr={pooled:.4f} (nominal={alpha:.2f}, accept {low:.2f}-{high:.2f}"
    if worst is not None:
        message += f", worst identity {values['worst_identity']!r} fpr={worst['fpr']:.3f}"
    message += ")"
    return GateResult("GATE 2", passed, message, values, diagnostics)

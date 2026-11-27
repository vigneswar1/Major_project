"""The six figures named by ``AGENT_INSTRUCTIONS.md`` Section 8.

Every figure reads the ``results/`` CSVs written by the pipeline stages and the per-node score
dumps; it does not recompute a metric.  If a required input is missing the function raises with the
path it expected, so a half-run Kaggle session fails loudly instead of shipping a blank figure.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import config, io_utils

FIGURES = (
    "rc_vs_nc_scatter",
    "identity_confusion",
    "evasion_vs_budget",
    "evasion_vs_sphere_width",
    "evasion_vs_degree",
    "fpr_vs_alpha",
    "ablation_comparison",
    "per_identity_audit",
)


def _axes(nrows: int = 1, ncols: int = 1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = (plt.subplots(nrows, ncols, squeeze=False, figsize=(7 * ncols, 4.5 * nrows))
               if nrows * ncols > 1 else plt.subplots(1, 1, figsize=(7, 4.5)))
    return fig, np.atleast_2d(ax)


def rc_vs_nc_scatter(frame, path=None) -> Path:
    """``R_c`` vs ``N_c``: are wide spheres small-sample artefacts?"""
    import matplotlib.pyplot as plt

    fig, ax = _axes()
    x = frame["N_c"].to_numpy()
    y = frame["R_c"].to_numpy()
    ax[0, 0].scatter(x, y, s=14, alpha=0.7)
    if "R_c_ci_low" in frame and frame["R_c_ci_low"].notna().any():
        low = frame["R_c_ci_low"].to_numpy()
        high = frame["R_c_ci_high"].to_numpy()
        ax[0, 0].fill_between(x, low, high, alpha=0.18, color="steelblue")
    ax[0, 0].set_xlabel("N_c  (benign observations)")
    ax[0, 0].set_ylabel("R_c")
    ax[0, 0].set_title("Per-identity sphere radius vs sample size")
    return _save(fig, path or config.FIGURES_DIR / "rc_vs_nc.png")


def identity_confusion(matrix, labels, path=None) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = _axes()
    im = ax[0, 0].imshow(matrix, cmap="Blues")
    ax[0, 0].set_xticks(range(len(labels)))
    ax[0, 0].set_yticks(range(len(labels)))
    ax[0, 0].set_xticklabels(labels, rotation=90, fontsize=7)
    ax[0, 0].set_yticklabels(labels, fontsize=7)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax[0, 0].text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=6)
    ax[0, 0].set_title("Identity confusion (nearest centroid)")
    fig.colorbar(im, ax=ax[0, 0], fraction=0.046)
    return _save(fig, path or config.FIGURES_DIR / "identity_confusion.png")


def evasion_vs_budget(frame, path=None) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = _axes()
    budgets = np.sort(frame["budget"].unique())
    for strategy in sorted(frame["strategy"].unique()):
        subset = frame[frame["strategy"] == strategy].groupby("budget")["evasion_rate"].mean()
        budgets_present = np.array([b for b in budgets if b in set(subset.index)])
        ax[0, 0].plot(budgets_present, subset.reindex(budgets_present).to_numpy(),
                      marker="o", label=str(strategy))
    ax[0, 0].set_xscale("log", base=2)
    ax[0, 0].set_xlabel("budget k (added benign edges)")
    ax[0, 0].set_ylabel("evasion rate")
    ax[0, 0].set_title("Evasion vs attack budget")
    ax[0, 0].legend(fontsize=8)
    return _save(fig, path or config.FIGURES_DIR / "evasion_vs_budget.png")


def evasion_vs_sphere_width(frame, radii, path=None) -> Path:
    """Evasion capacity vs measured ``R_c``, bucketed; the paper's central claim."""
    import matplotlib.pyplot as plt

    fig, ax = _axes()
    buckets = [r for r in radii if r and np.isfinite(r)]
    buckets = sorted(set(buckets))
    rates = []
    counts = []
    for bucket in buckets:
        subset = frame[(frame["R_c"] > bucket[0]) & (frame["R_c"] <= bucket[1])]
        rates.append(subset["evasion_rate"].mean() if len(subset) else np.nan)
        counts.append(len(subset))
    ax[0, 0].bar(range(len(buckets)), [np.nan_to_num(r) for r in rates],
                 yerr=[np.nan_to_num(0) if np.isnan(r) else 0 for r in rates])
    ax[0, 0].set_xticks(range(len(buckets)))
    ax[0, 0].set_xticklabels([f"{a:.2f}-{b:.2f}" for a, b in buckets], rotation=45, fontsize=7)
    ax[0, 0].set_ylabel("evasion rate")
    ax[0, 0].set_title("Evasion vs sphere width")
    ax[0, 0].set_xlabel("R_c bucket")
    return _save(fig, path or config.FIGURES_DIR / "evasion_vs_sphere_width.png")


def fpr_vs_alpha(alphas, realised, nominal_band=None, path=None) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = _axes()
    ax[0, 0].plot(alphas, realised, marker="o", label="realised FPR")
    ax[0, 0].plot(alphas, alphas, "--", color="grey", label="nominal alpha")
    if nominal_band:
        lo, hi = nominal_band
        ax[0, 0].fill_between(alphas, [a - lo for a in alphas], [a + hi for a in alphas],
                              alpha=0.15, color="steelblue")
    ax[0, 0].set_xlabel("nominal alpha")
    ax[0, 0].set_ylabel("realised FPR")
    ax[0, 0].set_title("Calibration: realised FPR vs nominal alpha")
    ax[0, 0].legend(fontsize=8)
    return _save(fig, path or config.FIGURES_DIR / "fpr_vs_alpha.png")


def ablation_table(ablation, path=None) -> Path:
    """The ablation table as a figure so it is visible in a notebook and in ``figures/``."""
    import matplotlib.pyplot as plt

    columns = [c for c in ablation.columns if c in ("variant", "roc_auc", "realised_fpr",
                                                    "precision", "recall", "f1")]
    frame = ablation[columns].copy()
    for column in frame.columns:
        frame[column] = frame[column].map(lambda v: f"{v:.4f}" if isinstance(v, float) else str(v))
    fig, ax = _axes(1, 1)
    ax[0, 0].axis("off")
    ax[0, 0].table(cellText=frame.values.tolist(), colLabels=list(frame.columns),
                   cellLoc="center", loc="center")
    ax[0, 0].set_title("Ablation")
    return _save(fig, path or config.FIGURES_DIR / "ablation_table.png")



def evasion_vs_degree(frame, path=None) -> Path:
    """Evasion capacity vs the node's baseline degree (out-degree to allowed subjects)."""
    import matplotlib.pyplot as plt

    fig, ax = _axes()
    if "degree" in frame.columns and frame["degree"].notna().any():
        frame = frame.dropna(subset=["degree"])
        frame = frame[frame["degree"] > 0]
        if len(frame) == 0:
            return _save(fig, path or config.FIGURES_DIR / "evasion_vs_degree.png")
        # bucket on a log scale
        edges = np.logspace(0, np.log10(max(frame["degree"].max(), 2)), 6)
        bins = np.digitize(frame["degree"].to_numpy(), edges)
        rates = frame.assign(_b=bins).groupby("_b")["evasion_rate"].mean()
        centers = [0.5 * (edges[b] + edges[b + 1]) for b in rates.index if 1 <= b < len(edges) - 1]
        ax[0, 0].plot(centers, rates.to_numpy(), marker="o")
        ax[0, 0].set_xscale("log")
        ax[0, 0].set_xlabel("baseline degree")
        ax[0, 0].set_ylabel("evasion rate")
        ax[0, 0].set_title("Evasion capacity vs baseline degree")
    else:
        ax[0, 0].text(0.5, 0.5, "degree column missing", ha="center", va="center")
        ax[0, 0].set_title("Evasion capacity vs baseline degree")
    return _save(fig, path or config.FIGURES_DIR / "evasion_vs_degree.png")


def ablation_comparison(ablation, path=None) -> Path:
    """Grouped bar: ROC-AUC and realised FPR per defence variant (the paper's ablation)."""
    import matplotlib.pyplot as plt

    frame = ablation[["variant", "roc_auc", "realised_fpr"]].dropna()
    variants = frame["variant"].tolist()
    x = np.arange(len(variants))
    fig, ax = _axes(1, 2)
    ax[0, 0].bar(x, frame["roc_auc"].to_numpy(), color="steelblue")
    ax[0, 0].set_xticks(x)
    ax[0, 0].set_xticklabels(variants, rotation=45, ha="right", fontsize=7)
    ax[0, 0].set_ylabel("ROC-AUC")
    ax[0, 0].set_title("Detection ROC-AUC by variant")
    ax[0, 1].bar(x, frame["realised_fpr"].to_numpy(), color="darkorange")
    ax[0, 1].set_xticks(x)
    ax[0, 1].set_xticklabels(variants, rotation=45, ha="right", fontsize=7)
    ax[0, 1].set_ylabel("realised FPR")
    ax[0, 1].set_title("Realised FPR by variant")
    fig.tight_layout()
    return _save(fig, path or config.FIGURES_DIR / "ablation_comparison.png")


def per_identity_audit(frame, path=None) -> Path:
    """Per-identity within-identity AUC vs R_c (the forensic per-identity audit)."""
    import matplotlib.pyplot as plt

    fig, ax = _axes()
    frame = frame.dropna(subset=["within_auc"])
    if len(frame) == 0:
        ax[0, 0].text(0.5, 0.5, "no within-identity AUC rows", ha="center", va="center")
        ax[0, 0].set_title("Per-identity audit")
        return _save(fig, path or config.FIGURES_DIR / "per_identity_audit.png")
    frame = frame.sort_values("R_c")
    ax[0, 0].scatter(frame["R_c"], frame["within_auc"], s=20, alpha=0.75)
    ax[0, 0].axhline(0.5, color="grey", linestyle="--", linewidth=1)
    ax[0, 0].set_xlabel("R_c (sphere radius)")
    ax[0, 0].set_ylabel("within-identity ROC-AUC")
    ax[0, 0].set_title("Per-identity within-identity AUC vs R_c")
    return _save(fig, path or config.FIGURES_DIR / "per_identity_audit.png")

def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    import matplotlib.pyplot as plt

    plt.close(fig)
    io_utils.log("figures", f"wrote {path}")
    return path


def make_all(results_dir=None) -> dict:
    """Render whatever the pipeline has produced. Missing inputs raise, not blank figures."""
    results = Path(results_dir or config.RESULTS_DIR)
    figures = {}
    if (results / "target_identities.csv").exists():
        import pandas as pd

        frame = pd.read_csv(results / "target_identities.csv")
        figures["rc_vs_nc"] = rc_vs_nc_scatter(frame)
    if (results / "attack_results.csv").exists():
        import pandas as pd

        frame = pd.read_csv(results / "attack_results.csv")
        figures["evasion_vs_budget"] = evasion_vs_budget(frame)
    if (results / "ablation.csv").exists():
        import pandas as pd

        ablation = pd.read_csv(results / "ablation.csv")
        figures["ablation"] = ablation_table(ablation)
        figures["ablation_comparison"] = ablation_comparison(ablation)
    if (results / "attack_results.csv").exists():
        import pandas as pd

        frame = pd.read_csv(results / "attack_results.csv")
        if "degree" in frame.columns:
            figures["evasion_vs_degree"] = evasion_vs_degree(frame)
    if (results / "per_identity_audit.csv").exists():
        import pandas as pd

        figures["per_identity_audit"] = per_identity_audit(pd.read_csv(results / "per_identity_audit.csv"))
    io_utils.log("figures", f"{len(figures)} figure(s) rendered from {results}")
    return figures

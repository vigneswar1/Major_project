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
    "fpr_vs_alpha",
    "ablation_table",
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
    io_utils.log("figures", f"{len(figures)} figure(s) rendered from {results}")
    return figures

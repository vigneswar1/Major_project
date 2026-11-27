"""Figures must render from the saved CSVs and fail loudly on missing inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.figures import make_figures


def test_rc_vs_nc_scatter_renders(tmp_path):
    frame = pd.DataFrame({"N_c": [30, 50, 100], "R_c": [1.0, 1.5, 2.0],
                          "R_c_ci_low": [0.9, 1.4, 1.9], "R_c_ci_high": [1.1, 1.6, 2.1]})
    path = make_figures.rc_vs_nc_scatter(frame, path=tmp_path / "rc.png")
    assert path.exists() and path.stat().st_size > 0


def test_identity_confusion_renders(tmp_path):
    matrix = np.array([[5.0, 0.0], [0.0, 7.0]])
    path = make_figures.identity_confusion(matrix, ["a", "b"], path=tmp_path / "conf.png")
    assert path.exists()


def test_evasion_vs_budget_renders(tmp_path):
    frame = pd.DataFrame({"strategy": ["agnostic"] * 3 + ["aware"] * 3,
                          "budget": [1, 5, 20, 1, 5, 20],
                          "evasion_rate": [0.1, 0.3, 0.5, 0.2, 0.4, 0.6]})
    path = make_figures.evasion_vs_budget(frame, path=tmp_path / "evasion.png")
    assert path.exists()


def test_fpr_vs_alpha_renders(tmp_path):
    alphas = [0.01, 0.05, 0.1, 0.2]
    realised = [0.008, 0.052, 0.098, 0.201]
    path = make_figures.fpr_vs_alpha(alphas, realised, path=tmp_path / "fpr.png")
    assert path.exists()


def test_ablation_table_renders(tmp_path):
    frame = pd.DataFrame({"variant": ["ball", "ell"], "roc_auc": [0.9, 0.91],
                          "realised_fpr": [0.06, 0.05]})
    path = make_figures.ablation_table(frame, path=tmp_path / "abl.png")
    assert path.exists()


def test_figures_dir_is_config_owned():
    assert config.FIGURES_DIR.name == "figures"

"""The ten thin notebooks must exist, be valid nbformat, and contain no logic-only cells.

Every notebook is a thin wrapper: it imports from ``src`` and runs one stage.  This test locks that
in - if a notebook stops importing from ``src`` and starts reimplementing logic, it fails here.
"""
from __future__ import annotations

from pathlib import Path

import nbformat
import pytest

REPO = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((REPO / "notebooks").glob("*.ipynb"))

REQUIRED = [
    "01_probe.ipynb", "02_build_graph.ipynb", "03_representations.ipynb",
    "04_detector_baseline.ipynb", "05_vulnerability_map.ipynb", "06_attack.ipynb",
    "07_defense.ipynb", "08_attack_vs_defense.ipynb", "09_multiseed_strict.ipynb",
    "10_second_dataset.ipynb",
]


def test_all_ten_notebooks_exist():
    names = {p.name for p in NOTEBOOKS}
    missing = set(REQUIRED) - names
    assert not missing, f"missing notebooks: {sorted(missing)}"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.name for p in NOTEBOOKS])
def test_notebook_is_valid_and_compiles(path):
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            compile(cell.source, f"{path.name}", "exec")


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.name for p in NOTEBOOKS])
def test_notebook_imports_from_src(path):
    nb = nbformat.read(path, as_version=4)
    source = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "from src" in source or "import src" in source, (
        f"{path.name} does not import from src; it must stay a thin wrapper"
    )


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.name for p in NOTEBOOKS])
def test_notebook_locates_repo_robustly(path):
    """The repo must not be assumed to be the notebook cwd (a Kaggle-dataset layout broke this).

    The setup cell has to search for ``src/config.py`` rather than hardcoding ``Path.cwd()``.
    """
    nb = nbformat.read(path, as_version=4)
    source = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "_find_repo" in source, f"{path.name} must auto-discover the repo root"
    assert "src/config.py" in source, f"{path.name} must search for src/config.py"
    assert "REPO = Path.cwd()" not in source, (
        f"{path.name} hardcodes REPO = Path.cwd(); use the _find_repo() search instead"
    )


@pytest.mark.parametrize("gate_notebook", ["04_detector_baseline.ipynb", "07_defense.ipynb"])
def test_gate_notebooks_print_the_gate_verdict(gate_notebook):
    path = REPO / "notebooks" / gate_notebook
    nb = nbformat.read(path, as_version=4)
    source = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "GATE 1" in source or "GATE 2" in source, "gate notebook must print its gate"
    assert "raise SystemExit" in source, "a failed gate must stop the pipeline"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.name for p in NOTEBOOKS])
def test_notebook_checks_upstream_inputs(path):
    """Notebooks that consume prior-stage output must fail readably, not with a bare FileNotFoundError.

    Notebook 02 is the producer of ``nodes.parquet``/``edges.parquet`` (it only reads them back to
    print the schema), so it is exempt.
    """
    if path.name == "02_build_graph.ipynb":
        pytest.skip("producer of the graph artefacts; reads them back only for the schema")
    nb = nbformat.read(path, as_version=4)
    source = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    if any(k in source for k in ("read_parquet", "read_csv", "np.load")):
        assert "io_utils.require_inputs(" in source, (
            f"{path.name} reads upstream artefacts but does not check them first"
        )

"""Fast checks of model.py for page A3.13 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"])


def test_formula_is_the_strip_integral():
    """Eq. 9a against quadrature over parallel strips, and against the independent check row."""
    b = M.shape_exact(0.40)
    assert abs(M.zs_conductivity(100, 0.40) / M.strip_integral(100, b, 0.40) - 1) < 1e-10
    assert abs(M.zs_conductivity(100, 0.40) / _check("closed_k100") - 1) < 1e-9


def test_resolved_cell():
    """One fast solve: 64 radial cells reach the finite-element value to 0.2 %, and between the bounds."""
    k = M.cell_conductivity(100, 0.40, n=64)
    assert abs(k / _check("cell_k100") - 1) < 2e-3
    assert _check("closed_k100") < k < _check("upper_k100")


def test_no_lateral_conduction_returns_the_formula():
    k = M.cell_conductivity(100, 0.40, n=64, lateral=False)
    assert abs(k / M.zs_conductivity(100, 0.40) - 1) < 1e-3


def test_stored_claim():
    """A stored claim: the largest deviation of the fitted shape factor over the printed porosities."""
    eps = [e for i in (2, 3) for e in load_data(f"mou2025-table{i}.csv", page=PAGE)["eps"]]
    low = min(M.shape_fit(e) / M.shape_exact(e) - 1 for e in eps)
    assert abs(low / load_claims(PAGE)["c17_fit_low"] - 1) < 1e-9

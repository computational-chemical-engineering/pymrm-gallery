"""Fast checks of model.py for page D3.13 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def test_ten_cells_are_ten_tanks():
    """One fast solve: ten upwind cells give the tank recursion under both rules."""
    for hold in M.RULES:
        cells = M.Bed(10).solve(M.TC, hold)[:2]
        assert np.allclose(cells, M.tanks(M.TC, 10, hold)[:2], rtol=1e-10, atol=0)


def test_dispersion_against_check_rows():
    """Finite volumes at Pe 25.9 lie within 1 % of the collocation rows on 200 cells."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name")["value"]
    for hold in M.RULES:
        x, X, _ = M.Bed(200).solve(M.TC, hold, 25.9)
        ref = [float(cv[k]) for k in cv.index if k.startswith(f"TC_Pe25.9_{hold}")]
        assert len(ref) == 2
        assert min(abs(x / r - 1) for r in ref) < 1e-2 and min(abs(X / r - 1) for r in ref) < 1e-2


def test_edges_raise():
    """A boiling carrier gives a clear error, not a number."""
    try:
        M.tanks(M.Group(0.6, 1.05, 0.7))
    except ValueError:
        return
    raise AssertionError("no error for a vapour pressure above the total pressure")


def test_stored_claim():
    """A stored claim: the limit of the release at 306 C and 2 bar."""
    t2 = load_data("geisselbrecht2024-table2.csv", page=PAGE)
    p5 = t2.set_index("point").loc[5]
    eps = M.eps_plug(p5["DoDH_liquid"], p5["DoDH_overall"])
    assert abs(M.released(p5["DoDH_equilibrium"], eps) / load_claims(PAGE)["c9_limit"] - 1) < 1e-8

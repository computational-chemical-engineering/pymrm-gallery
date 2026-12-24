"""Fast checks of model.py for page A3.9 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def _ring():
    rows = M.packings(load_data("billet-1999-table2-packings.csv", page=PAGE))
    return M.pick(rows, "Raschig Super-Ring", 97.6)


def test_turning_point():
    """One fast solve: 40 and 80 cells, extrapolated, return Eqs. 13 and 36."""
    H, u, _ = M.richardson(M.folds(1e-3, grids=(40, 80)))
    assert abs(H / M.eq13(1e-3) - 1) < 1e-8
    assert abs(u**2 / M.eq36(M.eq13(1e-3)) - 1) < 1e-8


def test_load_limits():
    """Eqs. 31 and 36 at the test condition against the independent check rows."""
    col, uL = M.Column(_ring(), M.C0.aw), 22.6 / 3600
    for value, name in ((col.u_S(uL), "test_u_VS"), (col.u_Fl(uL), "test_u_VFl")):
        ref, rtol = _check(name)
        assert abs(value / ref - 1) <= rtol


def test_stored_claim():
    """A stored claim: the jump of the two branches at a flow parameter of 0.4."""
    col = M.Column(_ring(), M.C0.aw)
    jump = abs(col.k_S(0.4, True) / col.k_S(0.4, False) - 1)
    assert abs(jump / load_claims(PAGE)["c7_jump"] - 1) < 1e-6


def test_worked_example():
    """The appendix example of the 1995 paper: six printed values within 0.2 % with the references at its flow ratio."""
    ex = M.worked_example(M.C0)
    assert ex["ex_dev_max"] < 2e-3
    assert abs(ex["ex_u_V_S_psi"] / M.EXAMPLE_PRINTED["u_V_S"] - 1) < 2e-4
    assert abs(ex["ex_ubar"] / 0.0458 - 1) < 4e-3                  # Eq. 16 with the holdup of Eq. 12, printed value
    assert ex["ex_ubar_printed_form"] > 1.4 * ex["ex_ubar"]

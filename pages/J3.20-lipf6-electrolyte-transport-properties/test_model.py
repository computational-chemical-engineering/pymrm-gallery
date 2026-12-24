"""Fast checks of model.py for page J3.20 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name
WINDOW = (0.076, 0.228)


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_cell_against_second_route():
    """One solve: EC:DMC, 1 M, 50 C on 100 cells."""
    p = M.Pulse(M.lg_electrolyte("DMC", 50), M.LG_CELL, 1.0, 500e-6, 900.0, WINDOW)
    b = M.PulseBatch([p], M.Grid().refine(2))
    out = b.solve()
    e = M.evaluate(b, out)
    ref, rtol = _check("U_end_of_pulse_DMC_1M_50C_mV")
    assert abs(1e3 * out["U_end"][0] / ref - 1) <= rtol
    ref, rtol = _check("b_ratio_DMC_1M_50C")
    assert abs(e["b_ratio"][0] / ref - 1) <= rtol
    assert out["salt"] < 1e-12


def test_correction_returns_a_known_input():
    """An electrolyte of our own: evaluated, then corrected back to its input."""
    el = M.Electrolyte(lambda c: 3e-10 + 0 * c, lambda c: 0.4 + 0 * c, lambda c: 1 + 0.9 * c, 298.15)
    p = M.Pulse(el, M.Cell(250e-6, 0.4, 3.0, 1.5e-4), 1.0, 150e-6, 300.0)
    b = M.PulseBatch([p])
    q = M.evaluate(b, b.solve())["b_ratio"][0]
    k = M.correct([M.Pulse(el.scaled(1 / q), p.cell, p.c0, p.current, p.T_I)])
    assert k["t"][0] == pytest.approx(0.4, abs=1e-5)


def test_wrong_units_raise():
    with pytest.raises(ValueError, match="m2/s"):
        M.pulse_bias(3e-6, 3.0, 250e-6, 300.0)
    with pytest.raises(ValueError, match="seconds"):
        M.pulse_bias(3e-10, 3.0, 250e-6, 15.0)
    with pytest.raises(ValueError):
        M.Cell(L=500.0)


def test_stored_claim():
    """A stored claim: the printed example in closed form."""
    fo = M.d_lg("DMC", 1.0, M.CELL_T[40]) / 4.8 * 900 / 500e-6**2
    q = M.rho_window(fo, (0.119, 0.262))
    assert 1.43**2 / 0.75 * q == pytest.approx(load_claims(PAGE)["c10_tdf"], rel=1e-9)

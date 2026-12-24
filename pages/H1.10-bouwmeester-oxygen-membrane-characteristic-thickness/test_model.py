"""Fast checks of model.py for page H1.10 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def _case(reading="A"):
    return M.Case(T_C=650.0, sigma_r=2.1e-3, j_r=5.2e-9, reading=reading)


def test_closed_form_against_check_table():
    """L_c, the test-point flux and the four half-flux thicknesses against the check table."""
    c = _case()
    for name, val in (("Lc_650", M.lc_case(c)), ("test_J_A", M.kirchhoff(c, 0.16)["J"]),
                      ("test_J_A_solve_bvp", M.bvp_flux(c, 0.16))):
        ref, rtol = _check(name)
        assert abs(val / ref - 1.0) <= rtol
    for r in M.READINGS:
        ref, rtol = _check(f"Lhalf_{r}_650")
        assert abs(M.l_half(_case(r)) / ref - 1.0) <= rtol


def test_pymrm_route_coarse():
    """One pymrm solve at n = 160, L = 1 cm: no restart, conservative faces, close to the closed form."""
    c = _case()
    sol = M.MembraneFV(c, 1.0, 160).solve()
    ref, _ = _check("conv_point_J_A_L1")
    assert sol["restarts"] == 0 and sol["spread"] < 1e-10
    assert abs(sol["J"] / ref - 1.0) < 1e-6


def test_stored_claim():
    """The stored reading-A ratio against the check table."""
    ref, _ = _check("Lhalf_over_Lc_A_650")
    assert abs(load_claims(PAGE)["Lhalf_over_Lc_A"] / ref - 1.0) < 1e-9


def test_reading_E_against_closed_form_and_claim():
    """Reading E: pymrm at n = 160 against its closed form, and the stored half-flux ratio."""
    c = _case("E")
    exact = M.kirchhoff(c, 0.16)["J"]
    sol = M.MembraneFV(c, 0.16, 160).solve()
    assert sol["restarts"] == 0 and abs(sol["J"] / exact - 1.0) < 1e-5
    assert abs(M.bvp_flux(c, 0.16) / exact - 1.0) < 1e-7
    assert abs(M.l_half(c) / M.lc_case(c) / load_claims(PAGE)["Lhalf_over_Lc_E"] - 1.0) < 1e-9

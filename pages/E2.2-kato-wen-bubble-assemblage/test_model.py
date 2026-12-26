"""Fast checks of model.py for page E2.2 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys

import pytest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402
import studies as S  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def _pr():
    return S.printed(load_data("kato-wen-1969-printed-tables.csv", page=PAGE, dtype=str))


def test_cascade_and_continuum_test_condition():
    """Reading A cascade and the continuum limit at the test condition against the second route."""
    p = S.state(_pr(), S.C0, *S.TEST)
    for name, x in (("tc_x_cascade", M.cascade(p)["x"]), ("tc_x_continuum", M.x_continuum(p)[0])):
        ref, rtol = _check(name)
        assert abs(x / ref - 1.0) <= rtol


def test_pymrm_loop_coarse_level():
    """One pymrm solve with the recirculation loop (u_e = -u_mf): balance and closeness to solve_bvp."""
    p = S.state(_pr(), S.C0, *S.TEST)
    sol = M.ContinuumBed(p, 400, -1.0).solve()
    ref, _ = _check("u_x_ue_minus_tc")
    assert sol.companion() < 1e-12
    assert abs(sol.x - ref) < 2e-3


def test_stored_claim():
    """The page's stored reading-A spread minimum against the check table."""
    ref, _ = _check("a_spread_min")
    assert abs(load_claims(PAGE)["a_spread_min"] - ref) < 1e-9


def test_slope_guard():
    """A bed with m = 1.4 rho_p d_p u/u_mf at or above 2 is refused before any march, naming m."""
    c = dict(_pr()["cond"][S.TEST[0]]["val"])
    with pytest.raises(ValueError, match="m = 1.4 rho_p d_p u/u_mf"):
        M.bed_state(c, 2.0 / (1.4 * c["rho"] * c["dp"]))


def test_continuum_refuses_reading_e():
    """x_continuum and ContinuumBed solve reading A only: a reading-E bed state is refused, naming the reason."""
    p = S.state(_pr(), S.C0, *S.TEST, first_only=True)
    with pytest.raises(ValueError, match="reading A only"):
        M.x_continuum(p)
    with pytest.raises(ValueError, match="reading A only"):
        M.ContinuumBed(p, 100)

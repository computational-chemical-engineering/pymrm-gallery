"""Fast checks of model.py for page E2.7 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import pytest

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


def _fig7():
    P, _ = S.fig7(load_data("pugsley-berruti-1996-printed-cases.csv", page=PAGE, dtype=str), S.C0)
    return P


def test_developed_zone_against_check_values():
    P = _fig7()
    for basis in ("literal", "consistent"):
        ref, rtol = _check(f"TC_Vpa_{basis}")
        assert abs(M.developed(**P, basis=basis)["Vpa"] / ref - 1) <= rtol


def test_quadrature_route_and_eq8_identity():
    P = _fig7()
    q = M.developed_quadrature(**P)
    assert abs(q["Gfull"] / P["Gs"] - 1) < 1e-10
    assert abs(q["epsc"] / M.developed(**P)["epsc"] - 1) < 1e-10


def test_free_length_pymrm_against_shooting():
    Z = M.AccelZone(M.developed(**_fig7()))
    r = Z.fv_solve(500, 1e-3, beta=S.BETA)
    ref, rtol = _check("A_literal_L_tol0.001")
    LA = Z.length(1e-3, guess=r["L"])
    assert abs(LA / ref - 1) <= rtol
    assert 0 < r["L"] - LA < 0.05          # first-order upwind on 500 cells lies above the exact length


def test_stored_claim():
    stored = load_claims(PAGE)["tc_Vpa_literal"]
    assert abs(stored / M.developed(**_fig7())["Vpa"] - 1) < 1e-9


def test_developed_raises_below_the_smallest_core():
    """Eq 9 has no positive a at or below r_c/R = (2/7)^(1/5)."""
    case = dict(U=3.7, Gs=30.0, rhos=2600.0, Dt=0.4, Vt=0.56, basis="consistent")
    with pytest.raises(ValueError, match="no positive a"):
        M.developed(x=0.77, **case)
    assert M.developed(x=0.956, **case)["epsa"] < M.developed(x=0.956, **case)["epsc"]

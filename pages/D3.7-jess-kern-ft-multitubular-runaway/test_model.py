"""Fast checks of model.py and closed_forms.py for page D3.7 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
from closed_forms import PAR, TK, h_wall, u_overall, xco_isothermal_ft  # noqa: E402
from model import FTTube, Kinetics, tube_hot_spot  # noqa: E402

PAGE = HERE.name
T = 224.0 + TK


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_closed_form_check_values():
    """Eq 27 and the wall in series against the second route."""
    for name, v in (("Uoverall_eq27_W_m2K", u_overall()), ("hwall_series_eq25_26_W_m2K", h_wall())):
        ref, rtol = _check(name)
        assert abs(v / ref - 1.0) <= rtol


def test_isothermal_limit():
    """V1: the pymrm tube with T frozen and only FT against the closed form E17."""
    ref, _ = _check("TISO_XCO_FTonly_closedform")
    assert abs(xco_isothermal_ft(T) / ref - 1.0) <= 1e-11
    p = dict(PAR, k0=(PAR["k0"][0], 0.0, 0.0))
    tb = FTTube(Kinetics(p, frozen_T=True), dim=1, n_z=800, U=0.0)
    tb.solve(T)
    x800 = tb.summary()["XCO"]
    assert abs(x800 - ref) < 2e-3                      # first-order upwind at 800 cells


def test_2d_operating_point_coarse():
    """The 2-D tube at 224 C on a coarse grid lies near the extrapolated check value."""
    ref, _ = _check("T2D_Tmax_ax")
    tb = FTTube(Kinetics(), dim=2, n_z=300, n_r=10)
    tb.solve(T)
    assert abs(tube_hot_spot(tb)[0] - TK - ref) < 0.5
    stored = load_claims(PAGE)
    assert abs(stored["r1_T2D_Tmax_ax_C"] - ref) < 0.05

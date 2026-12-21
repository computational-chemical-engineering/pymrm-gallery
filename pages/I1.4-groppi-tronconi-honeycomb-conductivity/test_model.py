"""Fast checks of model.py for page I1.4 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_closed_forms_and_modes():
    """Eq. 12, the lower bound and the Bessel-mode Q at the Fig. 4 point against the check table."""
    for name, val in (("f12_fig4_point", M.eq12(0.7, 5.4)), ("f_low_fig4_point", M.f_low(0.7, 1.0, 1.0 / 5.4)),
                      ("Q_fig4_point_Nu3_eq12", M.modal_q(0.7, 5.4, 3.0))):
        ref, rtol = _check(name)
        assert abs(val / ref - 1.0) <= rtol


def test_pymrm_cell_and_continuum_coarse():
    """pymrm cell at m = 4 within 1e-4 of the check value; pymrm continuum at m = 1 conserves Q and is
    within 5e-3 of the modes."""
    ref, _ = _check("fcell_eps0.7_ks5.4")
    r = M.cell_conductivity(0.7, 5.4, 4)
    assert abs(r["f"] / ref - 1.0) < 1e-4 and abs(r["f_out"] / r["f"] - 1.0) < 1e-9
    q, _ = _check("Q_fig4_point_Nu3_eq12")
    s = M.Continuum(0.7, 5.4, 3.0, 50, 40).solve()
    assert abs(s["Q"] / q - 1.0) < 5e-3 and abs(s["Q_wall"] / s["Q"] - 1.0) < 1e-10 and s["n_nonmono"] == 0


def test_stored_claim():
    """The stored bias at the Fig. 4 point against the check table."""
    ref, _ = _check("bias_f12_over_fcell_minus1_eps0.7_ks5.4")
    assert abs(load_claims(PAGE)["bias_0p7_5p4"] / ref - 1.0) < 1e-5

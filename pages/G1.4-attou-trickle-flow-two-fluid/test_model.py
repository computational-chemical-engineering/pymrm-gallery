"""Fast checks of model.py: check values at the test condition, a fold, the axial routes on a coarse grid."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import model as M  # noqa: E402
from gallery_utils import load_claims, load_data  # noqa: E402

CV = load_data("check_values.csv", page=HERE.name).set_index("name")
N2 = M.Gas("N2", 0.0280134, 0.017e-3, 0.019e-3)
WATER = M.Liquid("water", 1000.0, 1.0e-3)
BED = M.Bed(0.39, 3e-3)


def _ok(value, row):
    r = CV.loc[row]
    return abs(value / r.value - 1) <= r.rtol


def test_test_condition():
    c = M.Cond.make(0.11, 0.005, 6e6, N2, WATER, BED)
    sw = M.solve_sweep(c)
    a = sw["alpha"]
    assert sw["n_roots"][0] == 1 and sw["gap"] < 1e-12
    assert _ok(a[0], "B_T0_alpha")
    assert _ok(M.gradient_star(a, c)[0], "B_T0_dpstar_total")
    assert _ok(float(M.forces(a, c)["f_GL"][0]), "B_T0_fGL_Pa_m")


def test_fold_reading_c():
    mk = lambda Re: M.Cond.make(0.0, Re * WATER.mu / (WATER.rho * BED.d_p), 6e6, N2, WATER, BED)   # noqa: E731
    fo = M.fold(mk, M.READINGS["c"])
    assert _ok(fo["Re"], "D_fold_readingC_water_N2_6MPa_Re")
    stored = load_claims(HERE.name)["c8_Re_water_6"]          # the page's claim, registered with rtol 1e-8
    assert abs(fo["Re"] / stored - 1) <= 1e-8


def test_axial_routes():
    ax = M.AxialBed(0.11, 0.005, 6e6, N2, WATER, BED, H=2.5)
    iv = ax.ivp_solve()
    assert _ok(iv["P_out"], "G_N2_6MPa_jG0.11_jL0.005_pout_over_pin")
    fv = ax.fv_solve(100)
    assert abs(fv["P_out"] - iv["P_out"]) < 1e-5 and fv["tele"] < 1e-12

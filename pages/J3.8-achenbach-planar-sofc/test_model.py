"""Fast checks of model.py for page J3.8 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name
TH = M.Thermo(load_data("nist-webbook-shomate.csv", page="D3.8-degroote-froment-cpox-adiabatic-reformer"))


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_pointwise_laws():
    """Shift constant and cathode resistance against the independent check rows."""
    for value, name in ((float(TH.K_shift(1173.15)), "K_shift_1173"),
                        (1e4 * M.R_cathode(M.BASE, 1273.15, 0.21), "Rc_1000C_pO2_021")):
        ref, rtol = _check(name)
        assert abs(value / ref - 1) <= rtol


def test_one_dimensional_cell():
    """Co-flow without the frame: voltage from 50 and 100 cells, energy balance closed."""
    run = M.Runner(TH)
    ref, _ = _check("nofr_co_U")
    assert abs(run.limit(M.BASE, "co", 2, dims=1)["U"] / ref - 1) < 1e-4
    assert abs(run.solution(M.BASE, "co", 2, dims=1).energy_gap()) < 1e-10


def test_stored_claim():
    """A stored claim: the cross-flow voltage from the two coarse grids."""
    U = M.Runner(TH).limit(M.BASE, "cross")["U"]
    assert abs(U / load_claims(PAGE)["v_cross_U"] - 1) < 1e-3

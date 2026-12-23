"""Fast checks of model.py for page J3.8 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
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


def test_size_scaling():
    """Lengths times 2, flows and conduction number times 4: the same dimensionless cell, the same voltages."""
    b = M.BASE
    big = replace(b, side=2 * b.side, frame_width=2 * b.frame_width, n_fuel=4 * b.n_fuel, n_air=4 * b.n_air, ld=4 * b.ld)
    run = M.Runner(TH)
    for flow in M.FLOWS:
        assert abs(run.solution(big, flow).U / run.solution(b, flow).U - 1) < 1e-9
    # the fuel flow counts: with 10 % more fuel the voltage differs
    assert abs(run.solution(replace(big, n_fuel=1.1 * big.n_fuel), "co").U - run.solution(b, "co").U) > 1e-3


def test_stored_claim():
    """A stored claim: the cross-flow voltage from the two coarse grids."""
    U = M.Runner(TH).limit(M.BASE, "cross")["U"]
    assert abs(U / load_claims(PAGE)["v_cross_U"] - 1) < 1e-3

"""Fast checks of model.py for page J7.2 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_series_and_model_agree_for_constant_diffusivity():
    """One fast solve: the pymrm model with a constant diffusivity against the eigenfunction series."""
    D = M.Z_PRINTED / 0.016
    ref, rtol = _check("series_small_120s")
    assert abs(M.series_mean(M.SMALL, D, 120.0) / ref - 1) <= rtol
    t = M.time_steps(120.0, 0.1, 1.2, 4.0)
    y = M.mean_curves(M.SMALL, [M.Law(D * M.C_REF, 0.0)], 0.015, M.LaggedGas(0.015, 0.0075, 1e-9, 1e-3), t, (6, 12))
    assert abs((y[-1, 0] - 0.0075) / 0.0075 / ref - 1) < 2e-3


def test_times_of_the_strut():
    """90 % of the step in the strut: surface rate in closed form, printed law by the model."""
    ref, rtol = _check("t90_strut_srate_s")
    row = load_data("j72-joint-fit-constants.csv", page=PAGE)
    row = row[(row.law == "k_p_n") & (row.reading == "line") & (row.shift_rule == "per run")].iloc[0]
    law = M.Law(np.inf, 1.0, row["k_1p31e-3atm_cm_per_s"], row["n_pressure"])
    printed, surface = M.time_for_fraction(M.STRUT, [M.Law(), law], 0.01706, 0.01492, 1.31e-3)
    assert abs(surface / ref - 1) <= rtol
    ref, rtol = _check("t90_strut_printed_s")
    assert abs(printed / ref - 1) <= rtol


def test_gas_time():
    """A small change follows J Eq. 8; ten times the flow needs a tenth of the time; impossible inputs are refused."""
    tau = M.gas_time_constant(1.0, 100.0, 1e-3, 0.0155, 0.2168)
    small = M.gas_time(1.0, 100.0, 1e-3, 0.0155 * (1 - 1e-5), 0.0155, 0.2168)
    assert abs(small / (np.log(10) * tau) - 1) < 1e-4
    a, b = (M.gas_time(1.0, f, 1e-3, 0.010, 0.0155, 0.2168) for f in (100.0, 1000.0))
    assert abs(a / b - 10) < 1e-9
    for bad in ((0.0, 100.0, 1e-3, 0.01, 0.0155), (1.0, -5.0, 1e-3, 0.01, 0.0155), (1.0, 100.0, 0.5, 0.01, 0.0155),
                (1.0, 100.0, 1e-3, 0.0155, 0.0155)):
        with pytest.raises(ValueError):
            M.gas_time(*bad, 0.2168)


def test_time_for_change_guards():
    """Sizes in another unit are refused; a temperature outside the range warns; the surface limit is exact."""
    with pytest.raises(ValueError, match="in m"):
        M.time_for_change(5.0, 1.0, M.Z_PRINTED, 4e-4, 0.02, 0.015)
    with pytest.raises(ValueError, match="infinite"):
        M.time_for_change(0.005, 0.001, np.inf, np.inf, 0.02, 0.015)
    with pytest.warns(UserWarning, match="outside"):
        t = M.time_for_change(0.005, 0.001, np.inf, 4e-4, 0.02, 0.015, T=1200.0)
    v_over_s = 1 / (2 / 0.25 + 2 / 0.1)
    assert abs(t / (np.log(10) * v_over_s / 4e-4) - 1) < 1e-12
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M.time_for_change(0.005, 0.001, np.inf, 4e-4, 0.02, 0.015)


def test_stored_claim():
    """A stored claim: the shortest time of the gas for the pellet, small-change form."""
    a = M.eq15_constants(1683.15)[0]
    value = np.log(10) * M.gas_time_constant(0.9114, 85.0, 7e-4, 0.0128, a) / 60
    assert abs(value / load_claims(PAGE)["gas_linear_min"] - 1) < 1e-9


def test_node_scheme_of_eq8():
    """Eq. 8 on nodes with a volume mean nears the finite volumes as the nodes double; a wrong option is refused."""
    gas = M.LaggedGas(0.0134, 0.00387, 2.3e-3, 0.35)
    t = M.time_steps(300.0, 0.1, 1.15, 6.0)
    ref = M.mean_curves(M.LARGE, [M.Law()], 0.0134, gas, t)[-1, 0]
    a, b = (abs(M.PrintedScheme(M.LARGE, M.Z_PRINTED, n, "Eq. 8", "volume").curve(0.0134, gas, [300.0])[0] / ref - 1) for n in (21, 41))
    assert b < 0.5 * a and b < 0.01
    with pytest.raises(ValueError, match="Eq. 8"):
        M.PrintedScheme(M.LARGE, M.Z_PRINTED, 21, "Eq. 9")

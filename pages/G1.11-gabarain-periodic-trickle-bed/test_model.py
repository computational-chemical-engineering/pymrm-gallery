"""Fast checks of model.py for page G1.11 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pytest
from dataclasses import replace
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    table = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(table.loc[name, "value"]), float(table.loc[name, "rtol"])


def test_printed_pause():
    """Zone B as printed against the independent check rows."""
    q = M.printed_pause(M.SET1)
    for name, value in (("printed_depletion_min", q["end"]), ("printed_product_pause", q["product"])):
        ref, rtol = _check(name)
        assert abs(value / ref - 1) <= rtol


def test_balanced_bed():
    """One coarse solve along the bed closes the reactant balance and gives the product within 1 %."""
    run = M.pause_model(M.SET1, 0.3, 54.0, closure=1, n=20, m=100)
    ref, _ = _check("closure1_phi0.3_product_54min")
    assert abs(run.product[-1] / ref - 1) < 1e-2
    assert run.balance_gap() < 1e-10


def test_dry_gas_runs():
    """The lower end of the degree of saturation: the bed runs dry and the rate goes to zero."""
    run = M.pause_model(M.SET1, 0.0, 30.0, closure=2, n=10, m=100)
    assert abs(run.rate[-1]) < 1e-3


@pytest.mark.parametrize("call", [
    lambda: M.vapour_supply(-1.0, 3.65e-7, 0.3),
    lambda: M.vapour_supply(15.0, 3.65e-7, 1.01),
    lambda: M.gain_bound(1.1, 60, 0.0145, 1e-4, 2.5e-4),
    lambda: M.pause_model(M.SET1, -0.1, 10.0),
])
def test_wrong_inputs_are_refused(call):
    with pytest.raises(ValueError):
        call()


def test_stored_claim():
    """A stored claim: the dry bed with the balance, in steady rates."""
    assert abs(M.dry_rate(M.SET1, 0.3)[0] / load_claims(PAGE)["balanced_dry_rate"] - 1) < 1e-6


def test_weak_heat_bed_against_second_route():
    """A bed with a low heat capacity and heat loss gave a product of -2e5 min with the reactant balance
    closed; a stage that leaves the range of the model now halves the step. Compare with the BDF route."""
    bed = replace(M.SET1, U=0.0854, heat=2.287)
    run = M.pause_model(bed, 0.3, 54.0, closure=1, n=20, m=100)
    ref = M.pause_by_bdf(bed, 0.3, 1, 20, (54.0,), rtol=1e-8)[-1]
    assert abs(run.product[-1] / ref - 1) < 1e-2


def test_gas_temperature_in_celsius_is_refused():
    with pytest.raises(ValueError):
        M.pause_model(replace(M.SET1, TG=35.0), 0.3, 10.0)


def test_best_pause_skips_the_minimum_on_the_way_up():
    """A wet part at 1.5 steady rates and a rate in the pause that starts below the mean rate: the first
    crossing of the mean is a minimum of the mean rate; the best pause is the later crossing."""
    t = np.linspace(0, 60, 6001)
    rate = 0.5 + 3.0 * (t / 5) * np.exp(1 - t / 5)
    P = CubicSpline(t, np.concatenate([[0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t))]))
    tb, g = M.best_pause(P, 6.0, 0.5, 50.0, wet_product=9.0)
    grid = np.linspace(0.5, 50, 20000)
    assert abs(tb - grid[np.argmax((9.0 + P(grid)) / (6.0 + grid))]) < 1e-2
    assert tb > 5.0 and g == pytest.approx((9.0 + P(tb)) / (6.0 + tb))

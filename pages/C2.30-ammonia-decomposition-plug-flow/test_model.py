"""Fast checks of model.py for page C2.30 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def test_closed_form_both_ways():
    """conversion and catalyst undo each other, for pure and diluted feeds and at both ends."""
    x = np.array([1e-6, 0.3, 0.9, 0.9999])
    for y in (1.0, 0.4, 0.01):
        assert np.allclose(M.conversion(0.7, M.catalyst(0.7, x, 1.8, y), 1.8, y), x, rtol=1e-8)
    assert M.conversion(1.0, 0.0) == pytest.approx(0.0, abs=1e-14)


@pytest.mark.parametrize("call", [
    lambda: M.catalyst(1.0, 1.0), lambda: M.catalyst(1.0, -0.1), lambda: M.conversion(1.0, -1.0),
    lambda: M.catalyst(0.0, 0.5), lambda: M.conversion(1.0, 1.0, 1.0, 0.0), lambda: M.equation_factor(0.0),
    lambda: M.TemkinPyzhev().needed(0.99), lambda: M.conversion(float("nan"), 1.0)])
def test_wrong_inputs_raise(call):
    """Conversion 1, negative W/F, a conversion beyond equilibrium and the like raise."""
    with pytest.raises(ValueError):
        call()


def test_bed_against_quadrature():
    """One fast solve: 100 cells within 1 % of the independent check value."""
    ref = float(load_data("check_values.csv", page=PAGE).set_index("name").loc["TC_X", "value"])
    k = float(M.arrhenius((1.5e9, 117e3), 400.0, M.R_SI) / M.ammonia_load(2400.0))
    f = M.ruthenium_bed(M.TemkinPyzhev(), k, 100).solve()
    assert abs((1 - f[-1, 0]) / ref - 1) < 0.01


@pytest.mark.parametrize("pressure, y_feed", [(2.0, 1.0), (5.0, 1.0), (3.0, 0.3)])
def test_moving_a_constant(pressure, y_feed):
    """The Reuse recipe returns the true constant from one run at another pressure and feed."""
    k, x = 0.8, 0.75
    plain = -np.log(1 - x) / M.catalyst(k, x, pressure, y_feed)
    assert plain * M.equation_factor(x, y_feed) / (pressure * y_feed) == pytest.approx(k, rel=1e-12)


def test_stored_claim():
    """The factor between the equations at 80 % conversion."""
    assert abs(float(M.equation_factor(0.8)) / load_claims(PAGE)["mass_mixed_80"] - 1) < 1e-9

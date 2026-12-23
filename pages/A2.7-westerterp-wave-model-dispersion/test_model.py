"""Fast checks of model.py for page A2.7 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
from pymrm.checks import check_jacobian  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"])


def test_constants_of_the_tube():
    """Eqs. 23-25 give the three printed constants."""
    k, coefficient = M.closure(100)
    for a, b in ((k.De, 1 / 48), (k.tau, 1 / 15), (k.ua, 1 / 4), (coefficient, 8 / 105)):
        assert abs(a / b - 1) < 2e-4


def test_finite_volumes_second_order():
    """One coarse solve per model at K = 50, second order, against the check rows."""
    for kind, name, k in (("tube", "tube_cup", M.PRINTED), ("wave", "wave_cup", M.PRINTED),
                          ("dispersed", "disp_cup", M.TAYLOR), ("dispersed", "rateonly_cup", M.PRINTED)):
        cup = M.fv_outlets(kind, 50.0, 2, 1, k)
        for Da, c in zip(M.DAS, cup):
            assert abs(c - _check(f"{name}_o2_K50_Da{Da:g}")) < 3e-4


def test_jacobians():
    """Exact Jacobians against central differences, second-order rate."""
    rng, rate = np.random.default_rng(0), M.PowerRate(50.0, 2)
    for model in (M.ResolvedTube(0.08, 12, 5), M.WaveStreams(0.08, 20, refined=-1), M.Dispersed(0.08, 20)):
        state = 0.3 + 0.4 * rng.random(model.shape)
        assert check_jacobian(lambda c: model.residual(c, rate), state, rtol=1e-6)["ok"]


def test_saturating_rate_stays_positive():
    """A long tube with a saturating rate: the outlet of the positive root."""
    cup = M.ResolvedTube(12 / 500).solve(M.SaturatingRate(500.0, 10.0))
    assert abs(cup[-1] / 0.212 - 1) < 0.02


def test_streams_refuse_a_negative_root():
    """``newton`` on the two streams finds a root with a negative concentration here."""
    with pytest.raises(RuntimeError, match="negative concentration"):
        M.WaveStreams(12 / 500, 320).solve(M.SaturatingRate(500.0, 10.0))


def test_dispersion_takes_any_rate_without_the_rate_term():
    """Taylor-Aris dispersion needs no order of the rate."""
    assert 0 < M.Dispersed(0.08, 50, M.TAYLOR).solve(M.SaturatingRate(50.0, 1.0)) < 1


def test_rate_in_the_coefficient_needs_order_1_or_2():
    """Other rate laws are refused."""
    for rate in (M.SaturatingRate(50.0, 1.0), M.PowerRate(50.0, 3)):
        with pytest.raises(ValueError, match="order 1 or 2"):
            M.Dispersed(0.08, 50).solve(rate)


def test_stored_claim():
    """The largest error of the wave model for a fast reaction."""
    assert abs(M.max_error("wave", np.inf)[0] / load_claims(PAGE)["c7_wave"] - 1) < 1e-8

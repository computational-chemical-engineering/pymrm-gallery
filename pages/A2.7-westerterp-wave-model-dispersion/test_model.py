"""Fast checks of model.py for page A2.7 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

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


def test_stored_claim():
    """The largest error of the wave model for a fast reaction."""
    assert abs(M.max_error("wave", np.inf)[0] / load_claims(PAGE)["c7_wave"] - 1) < 1e-8

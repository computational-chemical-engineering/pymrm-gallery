"""Fast checks of model.py for page C2.31 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


@pytest.mark.filterwarnings("ignore:loading outside")
def test_loadings_against_check_values():
    """Both forms at 12 kPa and 40 C, and the way back to the pressure."""
    for name, flag in (("th11_12kPa_40C", False), ("th2_12kPa_40C", True)):
        ref, rtol = _check(name)
        theta = M.loading(12.0, 313.15, 0.30, bicarbonate=flag)
        assert abs(theta / ref - 1) <= rtol
        assert abs(M.pressure(theta, 313.15, 0.30, bicarbonate=flag) / 12.0 - 1) < 1e-9


def test_column_against_quadrature():
    """One solve on 200 cells comes within the first-order error of the quadrature."""
    s = M.Column(M.Case(313.15, 12.0, "bicarbonate"), 3.5, 200).solve()
    ref, _ = _check("capture2_3.5_40C")
    assert abs(s["capture"] - ref) < 3e-3
    assert abs(s["balance"]) < 1e-10


@pytest.mark.parametrize("args", [(12.0, 40.0, 0.30), (12.0, 313.15, 30.0), (-1.0, 313.15, 0.30),
                                  (12.0, 420.0, 0.30), (12.0, 313.15, 0.45), (np.nan, 313.15, 0.30)])
def test_wrong_inputs_stop(args):
    """Celsius for kelvin, per cent for a fraction and values outside the range raise."""
    with pytest.raises(ValueError):
        M.loading(*args)


def test_loading_limits():
    """The printed form has no pressure at 0.5; leaving the compared range warns."""
    with pytest.raises(ValueError):
        M.pressure(0.5, 333.15, 0.30, bicarbonate=False)
    with pytest.warns(UserWarning):
        M.pressure(0.49, 333.15, 0.30, bicarbonate=False)
    with pytest.warns(UserWarning):
        M.pressure(0.65, 333.15, 0.30)


def test_stored_claim():
    """A stored claim: the loading of the printed formula at 60 C and 12 kPa."""
    assert abs(M.Case(333.15, 12.0).rich() / load_claims(PAGE)["theta_printed_60"] - 1) < 1e-5

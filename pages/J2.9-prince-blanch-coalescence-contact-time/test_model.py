"""Fast checks of model.py for page J2.9 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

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


def test_kernels():
    """Break-up frequency and time ratio against the independent check rows."""
    ref, rtol = _check("b_5.2_V0.05_1_s")
    assert abs(float(M.breakup_frequency(0.05, 5.2)) / ref - 1) <= rtol
    ref, rtol = _check("ratio_01_05")
    assert abs(float(M.time_ratio(0.01, 0.05, 5.2)) / ref - 1) <= rtol
    pytest.raises(ValueError, M.coalescence_kernel, 0.05, 0.08, 7.0, 1.0, shear=True)   # shear needs phi > 0


def test_steady_balance():
    """One fast solve: 120 classes give the mean radius to 0.5 % and equal event rates."""
    s = M.ClassBalance(5.2, 2.0, True, 0.01).solve(M.holdup_akita(5.2))
    ref, _ = _check("r_c2_shear_5.2_cm")
    assert abs(s["r"] / ref - 1) < 5e-3
    assert abs(s["rate"] / s["breakup"] - 1) < 1e-12


def test_stored_claim():
    """A stored claim: the hold-up of Akita and Yoshida at 5.2 cm/s."""
    assert abs(M.holdup_akita(5.2) / load_claims(PAGE)["r3_phi_ay_5.2"] - 1) < 1e-9

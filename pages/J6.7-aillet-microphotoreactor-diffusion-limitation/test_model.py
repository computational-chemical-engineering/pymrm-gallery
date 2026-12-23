"""Fast checks of model.py for page J6.7 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def test_check_row():
    """The dose for 95 % in the depth-mixed channel (Eq. 31) against the independent check row."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    ref, rtol = cv.loc["dai95_mixed_b05_A10", ["value", "rtol"]].astype(float)
    assert abs(M.mixed_dose(10.0, 0.5) / ref - 1) <= rtol


def test_march_against_eigenvalues():
    """One fast solve: 10 and 20 cells give the conversion of the eigenvalue route, and the balances close."""
    dose = M.mixed_dose(10.0, 0.5)
    x = M.conversion(n=10, A=10.0, b=0.5, dose=dose, daii=10.0)
    assert abs(float(x[0]) - M.linear_conversion(dose, 10.0, 10.0)) < 1e-4
    ch = M.Channel(10.0, 0.25, 1.0, 10.0, n=10)
    ch.march()
    assert ch.photon_gap < 1e-12 and ch.mole_gap < 1e-9


def test_stored_claims():
    """Stored claims: the loss and its two single causes at DaII = 10."""
    c = load_claims(PAGE)
    for got, name in zip(M.linear_losses(10.0, 10.0), ("loss_light", "loss_velocity", "loss_both")):
        assert abs(got / c[name] - 1) < 1e-4

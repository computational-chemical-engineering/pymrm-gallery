"""Fast checks of model.py and characteristics.py for page D2.6 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
from pymrm.checks import observed_orders  # noqa: E402
from characteristics import T, steady_dense, y_minus, yp_eq34, yp_eq41  # noqa: E402
from model import DispersedBed, FrontFrame  # noqa: E402

PAGE = HERE.name


def check_value(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_eq34_closed_form_and_eq41():
    """Eq 34 meets its check value, and eq 41 integrated in theta equals it."""
    ref, rtol = check_value("T_yp_eq34")
    assert abs(yp_eq34(T) / ref - 1) < rtol
    assert abs(yp_eq41(T) - yp_eq34(T)) < 1e-10


def test_front_frame_peak_against_eq59():
    """On a coarse dt ladder the front-frame peak converges to eq 59 at first order."""
    st = steady_dense(1.0, T, T.z_r * (1 + 1e-9))
    x0, y0 = (lambda z: st.sol(z)[0]), (lambda z: st.sol(z)[1])

    def peak(k):
        m = FrontFrame(T, x0, y0, n_s=4)
        return m.march(T.z_r, 0.02 / k).front[-1, 2]
    o = observed_orders(peak, (1, 2, 4))
    assert 0.8 < o["orders"][-1] < 1.2
    assert abs(o["extrapolated"] - y_minus(T.z_r, T)) < 10 * o["error_estimate"]


def test_dispersed_bed_peak():
    """At Peclet 500 a coarse fixed grid is near the stored peak, far below eq 59."""
    st = steady_dense(1.0, T, T.z_r * (1 + 1e-9))
    _, ex = DispersedBed(T, 500.0, 100).march(lambda z: st.sol(z)[0], lambda z: st.sol(z)[1], T.z_r)
    assert abs(ex.max() - load_claims(PAGE)["r7_peak_500"]) < 2e-3
    assert ex.max() < y_minus(T.z_r, T) - 0.1


def test_stored_claim():
    """A stored claim of the page is reproduced: eq 59 at the exit of T."""
    stored = load_claims(PAGE)
    assert np.isclose(y_minus(T.z_r, T), stored["r3_eq59"], rtol=1e-9, atol=0)

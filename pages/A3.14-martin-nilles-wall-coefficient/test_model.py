"""Fast checks of model.py for page A3.14 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def test_march_against_series():
    """One fast solve: 80 cells give the Bessel series to 5e-5 at GZ 4.93."""
    x = np.array([0.0, 0.5, 1.0])
    assert np.abs(M.theta(x, 4.93) - M.theta_series(x, 4.93)).max() < 5e-5


def test_axial_shift():
    """Axial conduction with a lossless inlet shifts the developed mean by 2 eps."""
    mean, _ = M.AxialBed(0.258, 0.2, n_r=10, n_z=60).at_height()
    assert abs(mean - 2 / 0.258 - 0.4) < 1e-4


def test_check_value_and_stored_claim():
    """The crossing of the straight line: the check row and the stored claim."""
    points = M.panels(load_data("martin-nilles-1993-abb9-10-points.csv", page=PAGE, dtype={"panel": str}))
    star = 2 / M.rms_h(points["9b"][0])
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    assert abs(star / float(cv.loc["BID_star_9b", "value"]) - 1) < 1e-9
    assert abs(star / load_claims(PAGE)["c5_star"] - 1) < 1e-9

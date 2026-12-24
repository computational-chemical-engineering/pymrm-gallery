"""Fast checks of model.py for page J1.18 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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
C = M.Config()


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_pressure_maximum_and_loading():
    """The printed CO row at 303 K, and its reversed form at 7 bar, against the independent check rows."""
    ref, rtol = _check("pmax_CO_printed_303")
    c = M.coefficients(C.co_printed, 303, C)
    assert abs(M.pressure_maximum(*c, C.S)[0] / ref - 1) <= rtol
    ref, rtol = _check("q_pure_CO_flip_303_7bar")
    assert abs(float(M.pure_loading(7.0, *M.coefficients(C.co_reversed, 303, C), C.S)) / ref - 1) <= rtol


def test_no_loading_is_reported_with_the_last_pressure():
    """Above the maximum both solvers raise and name the last pressure, never nan."""
    with pytest.raises(M.NoLoading) as e:
        M.pure_loading(7.0, *M.coefficients(C.co_printed, 303, C), C.S)
    assert abs(e.value.last - 0.5529) < 1e-3
    with pytest.raises(M.NoLoading) as e:
        M.feed_loading(C, C.co_printed, M.FEED_PSA, 303, 10.0)
    assert 7.5 < e.value.last < 8.2


def test_screen_row_closed_form():
    """With B = 0 and A < 0 the pressure ends at S / (2 e |A| K_H); wrong units of S raise."""
    r = M.screen_row((1e-4, 2e4, -2e5, 0.0, 0.0, 0.0), 310, 5, 8e5)
    assert r["only_above_henry"] and not r["covers"]
    assert abs(r["last_pressure"] / (8e5 / 4e5 / np.e / (1e-4 * np.exp(2e4 / (M.R * 310)))) - 1) < 1e-12
    with pytest.raises(ValueError, match="m2/kg"):
        M.screen_row(C.co_printed, 303, 7, 971)


def test_short_column():
    """One fast solve: 20 cells to 80 s close the balance; the feed must hold CO."""
    r = M.Column(C, C.co_reversed, 20).run(80.0, 4.0)
    assert r["closure"] < 1e-8 and r["restarts"] == 0
    with pytest.raises(ValueError):
        M.Column(M.replace(C, feed=(0.7, 0.3, 0.0, 0.0, 0.0)), C.co_reversed)


def test_stored_claim():
    """A stored claim: CO held in run 4 with the printed row over the reversed one."""
    q = [M.held(C, 0.04, M.feed_loading(C, co, C.feed)["CO"]) for co in (C.co_printed, C.co_reversed)]
    assert abs(q[0] / q[1] / load_claims(PAGE)["held_ratio"] - 1) < 1e-9

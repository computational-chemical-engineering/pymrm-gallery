"""Fast checks of model.py for page A2.11 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_correlation_against_check_rows():
    """Eqs. 18 and 19 at Sc 700 against the independent check rows."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name").value
    for q in (1421.0, 5638.0, 68538.0):
        assert abs(M.delgado(q, 700.0) / cv[f"pe18_Sc700_Pem{q:.0f}"] - 1) < 1e-9


def test_pymrm_bed_against_transform():
    """One fast solve: 82 cells give the outlet curve of the transform to second-order accuracy."""
    theta, beta = M.closure(1421.0, *M.HAN_FIT)
    T, c = M.ExchangeBed(float(theta), float(beta), 2.0, 16.4, 82).run(49.2, 300)
    ex = M.Exchange(np.array([theta]), np.array([beta]))
    assert np.abs(c[30:] - M.step_euler(ex, 16.4, T[30:])).max() < 2e-3


def test_no_held_liquid_returns_plain_dispersion():
    """Without held liquid the fit gives back the dispersion that was put in."""
    assert np.allclose(M.fit_no_held(16.4, np.ones(3), 2.0), 2.0, rtol=1e-8)


def test_reuse_functions():
    """Ends of the data are accepted, points outside and wrong inputs raise."""
    for table, f in ((M.FIG7_RANGE, lambda k, q: M.axial_peclet(q, k)), (M.HAN_RANGE, M.fitted_axial_peclet)):
        for key, ends in table.items():
            assert all(0.3 < f(key, q) < 2.0 for q in ends)
    for bad in ((6e4, 57.0), (0.0, 700.0), (500.0, 1.0), (500.0, 3000.0), (np.nan, 700.0)):
        with pytest.raises(ValueError):
            M.axial_peclet(*bad)
    for bad in ((16.4, 1421.0), (73.4, 1e4), (-1.0, 1000.0), (450.0, 2000.0)):
        with pytest.raises(ValueError):
            M.fitted_axial_peclet(*bad)
    with pytest.raises(ValueError, match="axial_peclet"):
        M.fitted_axial_peclet(100.0, 500.0)
    with pytest.raises(ValueError):
        M.axial_peclet(-5.0, 700.0, extrapolate=True)


def test_stored_claim():
    """A stored claim: the prediction of the fitted model for the simulated bed."""
    pe = M.fitted_axial_peclet(16.4, 1421.0, extrapolate=True)
    assert abs(pe / load_claims(PAGE)["pred_1421"] - 1) < 1e-3

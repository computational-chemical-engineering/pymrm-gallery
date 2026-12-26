"""Fast checks of model.py for page J1.21 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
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


def test_front_theory_and_rules():
    """Isotherm, front theory, hand rule and slice balance against the independent check rows."""
    bed = M.Bed()
    f, h = M.fronts(bed), M.hand_rule(bed)
    for name, x in (("q_CO2_feed_298K", M.feed_loadings(bed)[1]), ("front_T2_ref", f["T2"]), ("front_tCO2_ref_s", f["tCO2"]),
                    ("hand_T2_ref", h["T2"]), ("iso_tCO2_ref_s", M.isothermal_front(bed)), ("slice_T_ref", M.slice_temperature(bed))):
        ref, rtol = _check(name)
        assert abs(x / ref - 1) <= rtol, name


def test_reference_pair():
    """One solve on 50 cells: times within the grid error, the ratio, closed balances and the stored claim."""
    col = M.Column([M.Bed(), M.without_wall(M.Bed())], 50)
    h = col.run([620.0, 420.0], 200, tol=1e-7)
    lab, heat = h.summary(0), h.summary(1)
    assert abs(lab["tCO2"] / _check("fv_tCO2_lab_s")[0] - 1) < 0.025
    assert abs(heat["tCO2"] / lab["tCO2"] - load_claims(PAGE)["ratio_limit"]) < 0.003
    assert h.closure.max() < 1e-6


def test_wrong_inputs_raise():
    """Inputs on the wrong side do not return a number."""
    bed = M.Bed()
    for bad in (dict(y=1.0), dict(y=0.0), dict(Q=-1e-5), dict(p=15.0), dict(T0=25.0)):
        with pytest.raises(ValueError):
            M.breakthrough(replace(bed, **bad))
    with pytest.raises(RuntimeError, match="no CO2 breakthrough"):
        M.breakthrough(bed, n=20, steps=60, t_end=100.0)


def test_hand_rule_warns_outside_tested_conditions():
    """Lean, rich and warm beds are outside the 24 tested conditions: the rule still returns its time and says so."""
    for other in (dict(y=0.04), dict(y=0.9), dict(warm=20.0), dict(L=0.1, Q=1e-6)):
        with pytest.warns(UserWarning, match="outside the 24 tested|shorter than"):
            M.hand_rule(replace(M.Bed(), **other), check=True)


def test_crossing_and_peak():
    """A crossing that does not occur is nan; a parabola through three samples gives its own top."""
    t = np.linspace(0.0, 1.0, 11)
    assert np.isnan(M.crossing(t, t, 2.0))
    assert abs(M.crossing(t, t, 0.55) - 0.55) < 1e-12
    assert abs(M.peak((1 - (t - 0.47) ** 2)[:, None])[0] - 1) < 1e-12

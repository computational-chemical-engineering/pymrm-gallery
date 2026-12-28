"""Fast checks of model.py for page J6.3 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_steady_state_against_time_integration():
    """The algebraic steady state agrees with the integrated one of the check table."""
    for T in (300.0, 400.0):
        ref, rtol = _check(f"steady_{T:.0f}")
        assert abs(M.steady_conversion(M.Chemistry(), T) / ref - 1) <= rtol


def test_pulse_keeps_atoms():
    """One dose and one interval keep the ratio of O to C atoms at two."""
    p = M.Pulsed(M.Chemistry(), 400.0, np.array([[0.0, 3e17, 3e17, 5e16], [5.0, 3e17, 3e17, 5e16]]))
    assert p.run(3).atom_gap < 1e-10


def test_gap_against_closed_form():
    """Steady gap on 40 cells against the closed form at 40 W."""
    case = M.GapCase()
    g = M.Gap(case, 40)
    assert np.abs(300 * g.steady()[:, 0] / M.exact_profile(case, g.r_c) - 1).max() < 1e-3


def test_stop_conversion_and_its_limits():
    """The hand rule gives the check value, and refuses or warns on wrong input."""
    c = M.Chemistry()
    k = dict(k14=c.k("k14", 400.0), k15=c.k("k15", 400.0), k16=c.k("k16", 400.0))
    ref, rtol = _check("rule_400")
    assert abs(M.stop_conversion(400.0, **k) / ref - 1) <= rtol
    for bad in (dict(k16=-1.0), dict(k16=float("nan")), dict(k14=2e-46), dict(p_atm=1.5), dict(k15=4.6e-20)):
        with pytest.raises(ValueError):
            M.stop_conversion(400.0, **{**k, **bad})
    with pytest.raises(ValueError):
        M.stop_conversion(299.0, **k)
    with pytest.warns(UserWarning):
        M.stop_conversion(400.0, **{**k, "k16": 20 * k["k16"]})


def test_gri_fall_off_with_both_limits():
    """O + CO (+M) of GRI-Mech 3.0 for CO2 at 1 atm and 400 K: the high-pressure limit lowers the constant to 1.29 times Table 1."""
    low, high = (6.02e14, 3000.0), (1.8e10, 2385.0)
    both = M.falloff_three_body(400.0, low, high, 3.5)
    assert both < M.falloff_three_body(400.0, low, None, 3.5)
    assert abs(both / M.Chemistry().k("k16", 400.0) / 1.293 - 1) < 2e-3


def test_gap_refuses_wrong_input():
    """Negative flow or power and a rod wider than the tube stop with an error."""
    with pytest.raises(ValueError):
        M.GapCase().velocity(-1.0)
    with pytest.raises(ValueError):
        M.GapCase(power=-40.0)
    with pytest.raises(ValueError):
        M.GapCase(r_in=9e-3)
    for other_unit in (dict(r_in=6.5, r_out=8.27), dict(length=90.0), dict(T_wall=25.0)):
        with pytest.raises(ValueError):
            M.GapCase(**other_unit)


def test_stored_claim():
    """A stored claim: the mean gap temperature at 40 W."""
    assert abs(M.exact_mean_max(M.GapCase())[0] / load_claims(PAGE)["c7_mean_40"] - 1) < 1e-9

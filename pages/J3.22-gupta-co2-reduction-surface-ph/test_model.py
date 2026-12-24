"""Fast checks of model.py for page J3.22 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_base_state_against_collocation():
    """The headline steady state against the independent check rows."""
    s = M.surface_state(M.Case())
    for key, name in (("pH", "pH_0.5M_50A_100um"), ("co2", "co2_0.5M_50A_100um")):
        ref, rtol = _check(name)
        assert abs(s[key] / ref - 1) <= rtol


def test_limits_and_order():
    """The closed-form limits against the check rows; the finite-rate CO2 lies between them."""
    lim = M.limits(M.Case())
    for key, name in (("equilibrium", "co2_equilibrium_0.5M_50A_100um"), ("none", "co2_no_co2_reaction_0.5M_50A_100um")):
        ref, rtol = _check(name)
        assert abs(lim[key]["co2"] / ref - 1) <= rtol
    s = M.surface_state(replace(M.Case(), n=60))
    assert lim["equilibrium"]["co2"] < s["co2"] < lim["none"]["co2"]


def test_rest_second_route():
    """The rest pH of the route with reaction (4) at equilibrium, with and without CO2 + H2O."""
    for kw, name in ((0.0, "pulse_pH_10s"), (M.KW_WENG, "pulse_water_pH_10s")):
        ref, rtol = _check(name)
        assert abs(M.rest_equilibrium_route(M.Case(khco3=0.1, kw=kw))[1] / ref - 1) <= rtol


def test_stored_claim():
    """A stored claim: the pH at which CO2 reacts equally fast with water and with hydroxide."""
    assert abs(M.crossover_ph() / load_claims(PAGE)["crossover_pH"] - 1) < 1e-9

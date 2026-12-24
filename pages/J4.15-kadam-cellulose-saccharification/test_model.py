"""Fast checks of model.py for page J4.15 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_standard_run_against_the_check_table():
    """One fast solve: S, G2 and G at 168 h of the standard run."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name")["value"]
    y = M.Extrapolated([M.run_case("standard")], 200)(lambda m: m.at(0, 168.0))
    for value, name in zip(y, ("S", "G2", "G")):
        assert abs(value / cv[f"standard_{name}_168h"] - 1) < 2e-5


def test_exchange_factor_is_exact():
    """Each cellulose rate changes by (1 + Sigma)/(1/s + Sigma)."""
    s, sigma = 0.1, np.array(M.sugar_terms()["standard"])
    r = []
    for p in (M.P0, M.scale(s)):
        q = M.Stack([M.run_case("standard", p=p)])
        r.append([v[0] for v in M.rates(q, q.S0, q.C0, q.G0, *M.free_both(q, q.S0))[:2]])
    assert np.allclose(np.divide(r[1], r[0]), (1 + sigma) / (1 / s + sigma), rtol=1e-12)


def test_own_enzyme_and_held_level():
    """A made-up enzyme with glucose held at 3 g/kg: the march against the second route."""
    p = dict(M.P0, k1=5.0, k2=2.0, K1G=1.5, K2G=0.8, K1ad=0.9, k3=120.0)
    case = M.Case(40.0, 0.5, 3.0, 5.0, p=p, E1=0.8, E2=0.1, held=True, T=60.0)
    got = M.Extrapolated([case], 200)(lambda m: m.at(0, 48.0))
    assert np.allclose(got, M.reference(case, 48.0), rtol=2e-5)


def test_time_of_stops_beyond_the_grid():
    """A conversion that the march does not reach raises instead of returning a number."""
    m = M.march([M.run_case("standard", T=20.0)], 50)
    with pytest.raises(ValueError, match="crossings"):
        m.time_of(0, 0.75)


def test_reading_beyond_the_march_stops():
    """A state asked for after the end of the march raises instead of extrapolating."""
    m = M.march([M.run_case("standard", T=20.0)], 50)
    with pytest.raises(ValueError, match="beyond the end"):
        m.at(0, 168.0)


def test_stored_claim():
    """A stored claim: hours to 75 % conversion with glucose held at 1 g/kg."""
    hours = M.Extrapolated([M.held_case(1.0)], 100)(lambda m: m.time_of(0, 0.75))
    assert abs(hours / load_claims(PAGE)["c16_held1_printed"] - 1) < 1e-3

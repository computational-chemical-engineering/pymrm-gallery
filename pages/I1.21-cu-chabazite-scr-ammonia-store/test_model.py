"""Fast checks of model.py for page I1.21 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
import warnings
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    return float(load_data("check_values.csv", page=PAGE).set_index("name").loc[name, "value"])


def test_split_of_the_store():
    """One ramp on 24 cells: within 3 % of the check value, and the balance closes."""
    r = M.ramp([M.Case(1.0)], 24, 2)[0]
    assert abs(r.used / _check("used_dose1_1Ks") - 1) < 0.03
    assert abs(r.store / _check("store_200C_dose1") - 1) < 0.01
    assert abs(r.gap) < 1e-8
    assert abs(r.store - r.used - r.slip - r.oxidised - r.left) < 0.05


def test_front_theory():
    """The formula for fast rates: stored claim, closed form for one site, and flat above the critical store."""
    assert abs(M.front_theory().used / load_claims(PAGE)["front_used"] - 1) < 1e-6
    one = M.Kinetics(alpha=0.0, psi2=1e-9, psi3=1e-9)
    assert abs(M.front_theory(rate=1e6, kin=one).used / M.langmuir_front(400.0, 673.15, one) - 1) < 1e-4
    assert abs(M.front_theory(store=90.0).used / M.front_theory(store=60.0).used - 1) < 1e-3


@pytest.mark.parametrize("kw", [dict(dose=0.0), dict(T_end=150.0), dict(T_end=700.0), dict(rate=-1.0)])
def test_refused_inputs(kw):
    """Inputs on the wrong side stop both reusable functions."""
    with pytest.raises(ValueError):
        M.split_store(**kw)
    if "dose" not in kw:
        with pytest.raises(ValueError):
            M.fast_limit(**kw)


def test_warns_outside_the_feed_of_the_paper():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        M.fast_limit(no=200.0)
    assert any("400 ppm" in str(x.message) for x in w)


def test_fast_limit_with_a_store():
    """A store below the critical one limits the used amount; the critical store does not depend on it."""
    crit = load_claims(PAGE)["front_critical"]
    assert abs(M.fast_limit(store=20.0)["critical"] / crit - 1) < 0.01
    assert abs(M.fast_limit()["critical"] / crit - 1) < 1e-6
    assert 0.95 * 20.0 < M.fast_limit(store=20.0)["used"] < 20.0             # nearly all of a small store is used
    with pytest.raises(ValueError, match="sites hold"):
        M.fast_limit(store=1000.0)
    r = M.split_store(T0=300.0, T_end=500.0)                                  # store 11, below the critical one at 300 C
    assert M.fast_limit(T0=300.0, T_end=500.0)["used"] > 1.3 * r["used"]
    assert abs(M.fast_limit(T0=300.0, T_end=500.0, store=r["store"])["used"] / r["used"] - 1) < 0.05


def test_rate_outside_the_range_run():
    """A rate at which the solver stops gives a ValueError that names the range run."""
    with pytest.raises(ValueError, match="0.02"):
        M.split_store(rate=0.005)


def test_washcoat_with_its_sites():
    """Twice the washcoat needs twice the site densities: the coating alone changes the thickness, not the store."""
    kin, bed = M.scaled_washcoat(2.0)
    assert kin.psi1 == 2 * M.Kinetics().psi1 and bed.coating == 2 * M.Monolith().coating
    both = M.split_store(washcoat=2.0)
    assert abs(both["store"] / 137.5 - 1) < 0.05 and abs(both["used"] / 50.4 - 1) < 0.05    # fine cells, independent code
    assert M.split_store(bed=M.Monolith(coating=2 * M.Monolith().coating))["store"] < 0.7 * both["store"]

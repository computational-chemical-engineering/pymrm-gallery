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

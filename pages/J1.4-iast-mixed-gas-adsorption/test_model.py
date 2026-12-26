"""Fast checks of model.py for page J1.4 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims  # noqa: E402
import model  # noqa: E402

PAGE = HERE.name


def test_iast_equal_capacity_is_extended_langmuir():
    """For equal capacities the IAST solve reproduces extended Langmuir, which it never uses."""
    P = np.array([0.01, 0.3, 2.0, 10.0])
    y = np.array([0.1, 0.4, 0.7, 0.95])
    s = model.iast(P, y, model.langmuir_pure(1.0, 10.0), model.langmuir_pure(1.0, 1.0))
    n1, n2 = model.ext_langmuir(P, y, 1.0, 10.0, 1.0, 1.0)
    assert np.max(np.abs(s["n1"] - n1) / (n1 + n2)) < 1e-12
    assert np.max(np.abs(s["n2"] - n2) / (n1 + n2)) < 1e-12


def test_dilute_limit_matches_stored_value():
    """The closed-form dilute-in-1 selectivity of pair U is 5(1 + sqrt 3) and the stored claim."""
    s1, s2 = model.dilute_selectivities(1.0, model.langmuir_pure(1.0, 10.0),
                                        model.langmuir_pure(0.5, 2.0))
    assert abs(s1 / (5 * (1 + np.sqrt(3))) - 1) < 1e-12
    assert abs(s2 / 60.0 - 1) < 1e-12
    stored = load_claims(PAGE)["selectivity_dilute1_P1"]
    assert abs(s1 - stored) <= 1e-9 * stored


def test_tabulated_pure_reproduces_a_two_site_isotherm():
    """A 60-point table, integrated and inverted by interpolation, gives IAST to 1e-4."""
    a = model.dualsite_pure(0.7, 20.0, 0.3, 0.5)
    b = model.dualsite_pure(0.7, 20.0, 0.3, 0.5, 0.25)
    Pp = np.geomspace(1e-4, 1e3, 60)
    ta = model.tabulated_pure(Pp, a["n"](Pp), a["K"])
    tb = model.tabulated_pure(Pp, b["n"](Pp), b["K"])
    y = np.array([0.1, 0.5, 0.9])
    ref, tab = model.iast(1.0, y, a, b), model.iast(1.0, y, ta, tb)
    assert np.max(np.abs(tab["n1"] / ref["n1"] - 1)) < 1e-4
    assert np.max(np.abs(tab["n2"] / ref["n2"] - 1)) < 1e-4


def test_iast_raises_when_a_table_is_too_short():
    """Component 2 of this pair needs a table up to 60 P; one that ends at P raises, one that covers it does not."""
    a, b = model.langmuir_pure(1.0, 10.0), model.langmuir_pure(0.5, 2.0)
    y = np.array([0.1, 0.9])
    for top in (1.0, 100.0):
        Pp = np.geomspace(1e-4, top, 60)
        ta, tb = (model.tabulated_pure(Pp, p["n"](Pp), p["K"]) for p in (a, b))
        if top == 1.0:
            with pytest.raises(ValueError, match="its table covers"):
                model.iast(1.0, y, ta, tb)
        else:
            assert np.max(np.abs(model.iast(1.0, y, ta, tb)["n2"] / model.iast(1.0, y, a, b)["n2"] - 1)) < 1e-3

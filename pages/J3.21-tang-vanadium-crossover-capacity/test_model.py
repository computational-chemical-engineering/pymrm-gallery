"""Fast checks of model.py for page J3.21 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name, x):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    assert abs(x / float(cv.loc[name, "value"]) - 1) <= float(cv.loc[name, "rtol"])


def test_two_routes_at_cycle_20():
    """The stepping route meets a check row; the exact route meets the same row."""
    cell = M.C0.cell("CMV", eta=0.9)
    _check("fig15_kept_pct", M.kept(M.march(cell, 20)["q"])[-1])
    _check("fig15_kept_pct", M.kept(M.exact_march(cell, 20)["q"][:, 0])[-1])


def test_level_and_its_absence():
    """One Newton solve gives the level of CMV; the closed form gives AMV none."""
    _check("CMV_x1_level_Nneg", M.level(M.C0.cell("CMV"))["n_neg"])
    assert M.closed_level(M.MEMBRANES["AMV"])["fraction"] < 0
    assert not M.closed_level(M.MEMBRANES["AMV"])["has_level"] and M.closed_level(M.MEMBRANES["CMV"])["has_level"]
    assert M.corner_gains(M.MEMBRANES["AMV"]).max() < 0


def test_stored_claim():
    """A stored claim: the level of CMV in Ah."""
    assert abs(M.level(M.C0.cell("CMV"))["q"] / load_claims(PAGE)["level_Ah_CMV"] - 1) < 1e-8


def test_positive_fraction_is_no_level():
    """Both sets give a fraction above zero (2.5 and 7), have no level, and their capacity runs down."""
    for k, fraction in zip(M.NO_LEVEL_SETS, (2.5, 7.0)):
        lev = M.closed_level(k)
        assert abs(float(lev["fraction"]) / fraction - 1) < 1e-9 and not bool(lev["has_level"])
        q = M.exact_march(replace(M.C0.base, k=k), 3000)["q"][:, 0]
        assert M.kept(q)[-1] < 1.0


def test_two_rules_for_a_level_agree():
    """The rules "numerator > 0" and "0 < fraction < 1" give the same answer on random coefficient sets."""
    import numpy as np
    k = 3e-7 * np.exp(np.random.default_rng(1).uniform(-1.7, 1.7, (4, 2000)))
    lev = M.closed_level(k)
    assert np.array_equal(lev["has_level"], (lev["fraction"] > 0) & (lev["fraction"] < 1))

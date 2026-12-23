"""Fast checks of model.py for page J4.19 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def test_newton_against_closed_form():
    """The two balances by newton, tight and weak binding, fewer and more sites than enzyme."""
    for sites, k in ((0.15, 1e-6), (0.15, 0.022), (3.0, 0.26)):
        assert np.allclose(M.solve_balance(M.DOSES, sites, k), M.bound(M.DOSES, sites, k), rtol=0, atol=1e-10)


def test_returned_constant_against_check_value():
    """The constant that Eq. 3 returns for tight binding, against the independent row."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    row = cv.loc["KH_titration_uM_TfC"]
    assert abs(M.returned_constant(15.0, 0.0) / row.value - 1) <= row.rtol


def test_dose_for_coverage():
    """The dose for 90 % coverage covers 90 % at another load."""
    n = 15.0 * 200 / 1000
    assert abs(M.bound(M.dose_for_coverage(0.9, n, 0.022), n, 0.022) / n - 0.9) < 1e-12


def test_stored_claim():
    """One fast fit gives the stored site density."""
    f = M.fit("site, K = s c", M.curves(load_data("baath2022-fig2-rates.csv", page=PAGE)))
    assert abs(100 * f.p[0] / load_claims(PAGE)["density"] - 1) < 1e-3


def test_law_with_K0_recovers_its_constants():
    """One curve without surfactant made from 150 nM of sites and K = 50 nM, fitted with ``K0_LAW``."""
    x = np.geomspace(0.05, 3.2, 7)
    f = M.fit(M.K0_LAW, [(0, x, M.bound(x, 0.15, 0.05) / 0.15)])
    assert np.allclose(f.p[:2], (0.15, 0.05), rtol=1e-6)

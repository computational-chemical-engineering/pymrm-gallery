"""Fast checks of model.py for page H1.6 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import numpy as np  # noqa: E402
from gallery_utils import load_claims, load_data  # noqa: E402
from model import MembraneModule, elasticities, local_flux, module_number  # noqa: E402

PAGE = HERE.name
THETA, PHI = 1.0 / 14.95, 0.425 / 0.575


def check_value(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_local_forms_and_check_values():
    """The three flux forms agree; flux and elasticity meet their check values."""
    pi = np.linspace(0.1, 1.0, 7)
    forms = [local_flux(pi, THETA, 0.7, f) for f in ("ratio", "membrane", "film")]
    assert np.max(np.abs(forms[1] - forms[0])) < 1e-14 and np.max(np.abs(forms[2] - forms[0])) < 1e-14
    for name, x in (("TC_j_inlet", local_flux(1.0, THETA, 1.0)),
                    ("TC_epsQ_inlet", elasticities(1.0, THETA, 1.0)[0])):
        ref, rtol = check_value(name)
        assert abs(x / ref - 1) < rtol


def test_one_module_solve():
    """A coarse module solve: H2 conserved to round-off, the area within its first-order
    grid error of the quadrature and of the stored claim."""
    m = MembraneModule(THETA, PHI, 1.0, 100).solve_area(0.8)
    assert m.balance_error() < 1e-12
    ref, _ = check_value("TC_N_R80_beta1")
    assert abs(m.N / ref - 1) < 1e-2
    assert abs(module_number(0.8, THETA, PHI, 1.0) / ref - 1) < 1e-10
    stored = load_claims(PAGE)
    assert abs(m.N / stored["r4_N80_pymrm"] - 1) < 1e-2


def test_permeate_prediction_and_linear_threshold():
    """E8 with a permeate reduces to the vacuum closed form; the linear threshold is 2 x^2 - 1."""
    from model import depletion_vacuum, depletion_with_permeate, theta_star_linear
    d1, lam = 0.08, 4.0
    assert abs(depletion_with_permeate(d1, lam, 0.0)
               - depletion_vacuum(lam * d1 / np.sqrt(1.0 - d1))) < 1e-12
    assert depletion_with_permeate(d1, lam, 0.5) < depletion_with_permeate(d1, lam, 0.0)
    assert abs(theta_star_linear(0.9) - 0.8) < 1e-15


def test_film_laws_hydrogen_rich():
    """The four film laws agree for a lean gas and match a perturbation route at 69 % H2."""
    import pytest
    from scipy.optimize import brentq
    from model import FILM_LAWS, film_law_threshold, two_curve_threshold, share_elasticities
    from model import centre_depletion
    d1, d4 = centre_depletion(1 - 0.9264, 1 / 24, 23 / 24), centre_depletion(1 - 0.7094, 1 / 24, 23 / 24)
    lean = two_curve_threshold(d1, d4)
    for law in FILM_LAWS:
        assert abs(film_law_threshold(d1, d4, 1e-6, 18.0, law) / lean - 1) < 1e-4
    # perturbation route: flux = k * driving(p_b, p_w) = Q (sqrt(p_w) - s), k changed by 0.1 %
    w1 = 2 * 0.69 / (2 * 0.69 + 18 * 0.31)
    mole = lambda w: w * 18 / (2 + w * 16)
    weight = lambda y: 2 * y / (2 * y + 18 * (1 - y))
    driving = {"pressure": lambda b, a: b - a,
               "weight": lambda b, a: weight(b) - weight(a),
               "stagnant_conc": lambda b, a: np.log((1 - a) / (1 - b)),
               "stagnant_dens": lambda b, a: np.log((1 - weight(a)) / (1 - weight(b)))}
    assert set(driving) == set(FILM_LAWS)
    for law, drive in driving.items():
        got = film_law_threshold(d1, d4, 0.69, 18.0, law)
        rw = brentq(lambda x: mole(x * w1) / mole(w1) - got, 1e-6, 1.0)
        b1, a1, b4, a4 = mole(w1), mole(w1 * (1 - d1)), mole(rw * w1), mole(rw * w1 * (1 - d4))
        c = drive(b4, a4) / drive(b1, a1)
        s = (4 * a4 ** 0.5 - c * a1 ** 0.5) / (4 - c)
        q_ = drive(b4, a4) / (a4 ** 0.5 - s)

        def flux(k):
            a = brentq(lambda p: k * drive(b4, p) - q_ * (p ** 0.5 - s), s * s, b4)
            return q_ * (a ** 0.5 - s)
        eps = (np.log(flux(1.001)) - np.log(flux(0.999))) / (np.log(1.001) - np.log(0.999))
        assert abs(eps - 0.5) < 1e-5, law
    with pytest.raises(ValueError):
        share_elasticities(0.8, 0.12, 0.01, 0.0)

"""Fast checks of model.py and closed_form.py for page I1.7 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import closed_form as cf  # noqa: E402
from gallery_utils import load_claims  # noqa: E402
from model import Relaxed, SwitchedBed, profile_max  # noqa: E402

PAGE = HERE.name
P0 = cf.params(dict(dTad="100", lam="0.166", k0="3.13e6", E="84", Em="160", k0m="9.8e10"))
PI = cf.irreversible(P0)


def test_eq22_closed_form_matches_quadrature():
    """Eq. 22 (u squared) in closed form gives the Tmax of the quadrature of the relaxed state."""
    P = cf.upper_P(PI)
    Tm, _ = cf.branch(P, PI)
    assert cf.tmax_eq22(1.0 - P, PI) == pytest.approx(Tm, rel=1e-8)


def test_relaxed_upper_state_and_switched_balance():
    """A coarse relaxed state near the closed form, and the cycle balance of one cyclic steady state to round-off."""
    n = 40
    rel = Relaxed(PI, n)
    T, Xf, Xb, xc = rel.solve(np.full(n, 760.0))
    assert profile_max(xc, T)[1] == pytest.approx(764.695, abs=0.2)
    bed = SwitchedBed(PI, n)
    c = bed.css(0.2, T, tol=1e-9)
    assert abs(c["Tout"] - PI["Tinp"] - PI["dTad"] * c["xout"]) < 1e-9
    assert abs(c["mu"]) < 1.0


def test_stored_claim_reproduced():
    stored = load_claims(PAGE)
    assert stored["r2_trapping_ratio"] == pytest.approx((cf.branch(cf.upper_P(PI), PI)[0] - PI["Tinp"]) / PI["dTad"], rel=1e-5)

"""Fast checks of model.py for page J1.11 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims  # noqa: E402
from closed_form import gcrit_vol, phi_eq, rule_R  # noqa: E402
from model import Bed, exact_drift_fn  # noqa: E402
from studies import target  # noqa: E402

PAGE = HERE.name
P = dict(eps=0.42, K=52.7, PH=4.0, PL=1.33, thetaF=10.91, pfrac=0.25, alpha=1.5, kH=0.0467, tstar=180.0, Pe=1000.0)


def test_skarstrom_rule_solved_for_R():
    """R = (R + D)/(P1/P0) with D = 0.5 and P1/P0 = 3.7 gives 0.185185 s.c.f.m."""
    assert rule_R(0.5, 3.7) == pytest.approx(0.5 / 2.7, rel=1e-14)


def test_drift_is_affine_with_slope_minus_beta_theta():
    """The exact-time drift of a patch is affine in the purge ratio with slope -beta' theta_F (G4, G11)."""
    f = exact_drift_fn(P, 100)
    d0, d1 = f(0.5)[0], f(1.5)[0]
    beta = 1.0 / (1.0 + (1.0 - P["eps"]) / P["eps"] * P["K"])
    assert (d1 - d0) == pytest.approx(-beta * P["thetaF"], rel=1e-6)


def test_cyclic_steady_state_and_trace_balance_on_a_coarse_bed():
    """A coarse equilibrium bed: phi near the closed form far from the boundary, and the balance closes."""
    bed = Bed(P, 100, 544, 0.3, equilibrium=True)
    X, phi, info = bed.css(record=True)
    assert abs(phi - phi_eq(P, 0.3)) < 2e-3
    fed = info["in_press"] + info["in_feed"]
    out = info["out_prod"] + info["out_blow"] + info["out_purge"]
    assert abs(fed - out) / fed < 1e-11


def test_stored_claim_reproduced():
    """The committed critical purge ratio, held to its own rtol."""
    stored = load_claims(PAGE)
    assert abs(gcrit_vol(P) / stored["r2_gcrit_co2"] - 1) <= 1e-6


def test_pressure_exchange_switch():
    """Without exchange the adsorbed phase does not change in a pressure step; the default is exchange in both."""
    bed = Bed(P, 40, 200, 1.5, pressure_exchange=())
    X = np.concatenate([np.full(40, 0.3), np.linspace(0.2, 0.9, 40)])
    Y = bed._adv(X, bed.lu["press"][0], bed.bvec["press"])
    assert np.allclose(Y[40:], X[40:], rtol=1e-13) and np.max(np.abs(Y[:40] - X[:40])) > 1e-3
    with pytest.raises(ValueError):
        Bed(P, 40, 200, 1.5, equilibrium=True, pressure_exchange=())


def test_target_refuses_a_bed_that_loses_the_feed_front():
    """A weakly adsorbing bed with the page's step time holds no front: no purge gives a pure product."""
    with pytest.raises(ValueError, match="feed front"):
        target({**P, "eps": 0.4, "K": 1.0, "PH": 3.7, "PL": 1.0}, 40, True)

"""Fast checks of model.py for page G1.8 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
from model import PAPER, WettedSphere, chi_collapsed, chi_table1, eta_sphere, reconstruct_L  # noqa: E402

PAGE = HERE.name


def test_fv_pellet_matches_table1_and_stored_value():
    """One Robin solve against Table 1's sphere row; the stored n_u = 800 claim to its rtol."""
    s = WettedSphere(n_u=800)
    a = float(PAPER.alpha_gLs(2.0))
    phis = np.logspace(np.log10(1.07), np.log10(45.5), 60)
    num = np.array([s.eta(s.solve(p, a)) for p in phis])
    dev = np.max(np.abs(num * (phis ** 2 / a + 1.0 / eta_sphere(phis)) - 1.0))
    x0 = load_claims(PAGE)["pymrm_vs_table1_L2"]
    assert abs(dev - x0) <= 0.05 * abs(x0)


def test_surface_flux_identity():
    """The volume-average eta equals the one from the boundary-face gradient."""
    s = WettedSphere(n_u=200)
    for alpha in (float(PAPER.alpha_gLs(0.5)), np.inf):
        y = s.solve(10.0, alpha)
        assert abs(s.eta_surface(y, 10.0, alpha) / s.eta(y) - 1.0) < 1e-10


def test_reconstruction_stored_values():
    """The reconstructed L_m of the four drawn curves, to the claims' rtol (1e-6)."""
    chi10 = load_data("herskowitz-smith-1983-fig6.csv", page=PAGE)["chi_at_phi_10"].to_numpy()
    stored = load_claims(PAGE)
    for i, c in enumerate(chi10):
        x0 = stored[f"L_rec_curve{i+1}"]
        assert abs(reconstruct_L(c) - x0) <= 1e-6 * abs(x0)


def test_collapse_identity():
    """chi_collapsed is chi_table1 at alpha_gs -> inf, C*_L = 1."""
    phi = np.logspace(0, 1.7, 9)
    assert np.max(np.abs(chi_collapsed(phi, 2.0) / chi_table1(phi, 2.0) - 1.0)) < 1e-12


def test_chi_below_saturation_is_eq19():
    """Eq. 19 written out for C*_L < 1: the reference is the wetted pellet at the same C*_L."""
    s = WettedSphere(n_u=800)
    for L, phi, c in ((2.0, 10.0, 0.5), (5.0, 10.0, 0.2)):
        f_e = 0.77 * L ** 0.1                                              # Eq. 20
        a = 1.0 / (1.0 / (1.05 * L ** 0.3) + 1.0 / (6.91 * L ** 0.6))      # Eq. 21
        inv = 3.0 * phi ** 2 / (3.0 * phi / np.tanh(3.0 * phi) - 1.0)
        wetted = c / (phi ** 2 / a + inv)                                  # Table 1, f_e = 1
        by_hand = (f_e * wetted + (1.0 - f_e) / inv - wetted) / wetted     # alpha_gs -> inf
        assert abs(chi_table1(phi, L, C_star_L=c) / by_hand - 1.0) < 1e-12
        assert abs(s.chi(phi, L, C_star_L=c) / by_hand - 1.0) < 1e-4


def test_chi_refuses_f_e_above_one():
    """Eq. 20 reaches f_e = 1 at L_m = 13.6: chi and chi_table1 raise above it."""
    import pytest
    limit = PAPER.L_full_wetting()
    for fun in (chi_table1, WettedSphere(n_u=50).chi):
        with pytest.raises(ValueError, match="Eq. 20 reaches 1"):
            fun(10.0, 1.5 * limit)
        assert 0.0 < float(fun(10.0, 0.9 * limit))
        assert abs(float(fun(10.0, limit))) < 1e-9      # f_e = 1: no gain, no error

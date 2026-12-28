"""Fast checks of model.py for page A2.5 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims  # noqa: E402
from model import (D_two_zone, TwoZoneBed, appendix_b_experiment, emg, invert_two_point,  # noqa: E402
                   simulate_experiment, simulate_two_zone)

# Figure 13 conditions, as the page computes them from the printed values
NU_AIR = 0.72 * 0.205
U13 = 24.6 * NU_AIR / (0.300 * 0.383)
D13 = 0.73 * 0.205 + 0.5 * U13 * 0.300 / (1.0 + 9.7 * 0.205 / (U13 * 0.300))
PAGE = HERE.name


def test_upwind_numerical_dispersion_is_predicted():
    """Bare upwind with implicit Euler reports D + u h/2 + u^2 dt/2 on a coarse grid."""
    bed, t, c1, c2, dx = simulate_experiment(U13, D13, n=200, theta=1.0, limiter=None)
    D_hat = invert_two_point(t, c1, c2, dx)[1]
    pred = D13 + U13 * bed.h / 2 + U13 ** 2 * (0.5 * bed.h / U13) / 2
    assert abs(D_hat / pred - 1) < 1e-2


def test_appendix_b_scheme_lowers_dispersion():
    """The paper's Eqs. (20) to (23) carry the pulse with D (1 - (u dt/dx)^2)."""
    for courant in (0.5, 0.25):
        D_hat = invert_two_point(*appendix_b_experiment(U13, D13, n=400, courant=courant))[1]
        assert abs(D_hat / D13 - (1.0 - courant ** 2)) < 1e-8


def test_exchange_block_conserves_tracer():
    """The per-cell exchange block has zero column sums: it moves tracer between zones."""
    bed = TwoZoneBed(50.0, 40, 0.15, 5.0, 2.0, 0.15, 0.4, kappa_scale=1.0)
    exch = bed.A - TwoZoneBed(50.0, 40, 0.15, 5.0, 2.0, 0.15, 0.0).A
    assert np.max(np.abs(exch.sum(axis=0))) < 1e-14
    assert exch.nnz == 4 * 40


def test_adsorbent_bed_matches_exact_moments():
    """TwoZoneBed with capacity2 and D2=0 returns the exact Laplace moments."""
    th1, cap, kappa, u, D = 0.4, 3.0, 0.5, 1.0, 0.5
    bed = TwoZoneBed(240.0, 480, th1, u, 0.0, D, kappa, capacity2=cap, D2=0.0)
    c0 = emg(bed.x_c, 30.0, 4.0, 8.0)
    c, dt = np.column_stack([c0, c0]).ravel(), bed.h / u
    i1, i2 = (int(np.argmin(np.abs(bed.x_c - x))) for x in (60.0, 160.0))
    rec = [c.reshape(-1, 2)[[i1, i2], 0]]
    for _ in range(int(2400.0 / dt)):
        c = bed.step(c, dt)
        rec.append(c.reshape(-1, 2)[[i1, i2], 0])
    rec = np.array(rec)
    u_hat, D_hat, _, _ = invert_two_point(dt * np.arange(len(rec)), rec[:, 0], rec[:, 1],
                                          bed.x_c[i2] - bed.x_c[i1])
    # th1 D l^2 - th1 u l = th1 s + cap s kappa/(cap s + kappa), expanded to s^2
    r = (th1 + cap) / th1
    u_ex = u / r
    D_ex = D / r + u ** 2 * cap ** 2 / (kappa * th1 * r ** 3)
    assert abs(u_hat / u_ex - 1) < 1e-3
    assert abs(D_hat / D_ex - 1) < 1e-2


def test_stored_claim_reproduced():
    """The committed two_zone_rel_err_n500, held to the rtol of its claim."""
    stored = load_claims(PAGE)["two_zone_rel_err_n500"]
    u = 0.0710 * NU_AIR / (0.0097 * 0.41)
    D0 = 0.73 * 0.205 + 0.5 * u * 0.0097 / (1.0 + 9.7 * 0.205 / (u * 0.0097))
    u1 = 2.0 * u
    u2 = (u - 0.15 * u1) / 0.85
    kappa = D_two_zone(0.15, u1, u2, 1.0) / (0.503 - D0)
    _, t, a, b, dx, Dg = simulate_two_zone(0.15, u1, u2, D0, kappa, n=500)
    err = abs(invert_two_point(t, a, b, dx)[1] / Dg - 1)
    assert abs(err - stored) <= 0.05 * abs(stored)

"""Fast checks of model.py for page A4.4 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_jackson_limit_and_stored_value():
    """A -> 2B under Knudsen control: the centre pressure matches the stored
    jackson_nu2_solved_increase (rtol 1e-6) on the page's 600-cell sphere."""
    p, c = model.pellet(1e6, 2.0, 30.0, n=600)              # raises if Newton fails
    inc = p.centre_total(c) - 1.0
    stored = load_claims(PAGE)["jackson_nu2_solved_increase"]
    assert abs(inc - stored) <= 1e-6 * stored
    assert abs(inc + 1.0 - np.sqrt(2.0)) < 1e-5


def test_isobaric_slab_against_closed_form():
    """H2/N2 slab at Kn = 1: the finite-volume flux matches eq. (109) integrated."""
    mr = 28.0134 / 2.01588
    s, c = model.isobaric_slab(1.0, mr, n=100)
    dam, dab = model.d_groups(1.0)
    ref = model.isobaric_flux_closed_form(dam, dab, mr ** -0.5, 0.9, 0.1)
    assert abs(s.flux(c)[50, 0] / ref - 1.0) < 1e-5
    # eq. (109) with Graham's ratio prescribed gives the same flux
    s, c = model.isobaric_slab(1.0, mr, n=100, model="eq109", rho=mr ** -0.5)
    assert abs(s.flux(c)[50, 0] / ref - 1.0) < 1e-5


def test_flux_ratio_is_never_ignored():
    """rho is refused where it has no effect and demanded where nothing fixes it."""
    for kw in (dict(rho=0.2), dict(model="bosanquet", rho=0.2), dict(model="eq109")):
        with pytest.raises(ValueError):
            model.isobaric_slab(1.0, 14.0, n=10, **kw)


def _consistent_slab(kn, mass_ratio, rho, x1, x2, local=False):
    """Dusty gas ODE (eq. 86, p fixed at z = 0) shot for N_A so that x_A reaches x2.

    ``local``: pair diffusivity inversely proportional to the pressure, ``dab`` at z = 0.

    Returns ``(N_A, c_t at z = 1)`` for the flux ratio N_B/N_A = -rho.
    """
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq
    dam, dab = model.d_groups(kn)
    dbm = dam * mass_ratio ** -0.5

    def end(na, full=False):
        def f(z, c):
            xa = c[0] / c.sum()
            xb, nb = 1.0 - xa, -rho * na
            d = dab / c.sum() if local else dab
            return [-(na / dam + (xb * na - xa * nb) / d),
                    -(nb / dbm + (xa * nb - xb * na) / d)]
        c = solve_ivp(f, (0, 1), [x1, 1 - x1], rtol=1e-10, atol=1e-12).y[:, -1]
        return c.sum() if full else c[0] / c.sum() - x2
    na = brentq(end, 1e-4, 3.0)
    return na, end(na, True)


def test_flux_ratio_other_than_graham_needs_two_pressures():
    """Two end states at different pressures: the default dgm returns the asked flux
    ratio, and the bulk-control closed form agrees with it at Kn = 0.01 within 1 %."""
    x1, x2, mr, rho = 0.7, 0.2, 5.0, 2.5
    for kn, tol in ((0.7, None), (0.01, 0.01)):
        na, p = _consistent_slab(kn, mr, rho, x1, x2)
        dam, dab = model.d_groups(kn)
        s = model.Cell(n=200, dam=dam, dbm=dam * mr ** -0.5, dab=dab,
                       bc=(model.dirichlet(x1, 1 - x1), model.dirichlet(x2 * p, (1 - x2) * p)))
        c = s.solve(np.linspace([x1, 1 - x1], [x2 * p, (1 - x2) * p], 200))
        f = s.flux(c)[100]
        assert abs(-f[1] / f[0] / rho - 1.0) < 1e-5
        assert abs(f[0] / na - 1.0) < 1e-5
        if tol:
            ref = model.isobaric_flux_closed_form(dam, dab, rho, x1, x2)
            assert abs(f[0] / ref - 1.0) < tol


def test_two_pressures_need_the_local_pair_diffusivity():
    """The Reuse recipe in SI units, with D_AB inversely proportional to the pressure: with
    dab_local the dgm closure returns the asked flux and ratio, by default it does not."""
    kn, mr, rho, x1, x2 = 0.7, 5.0, 2.5, 0.7, 0.2
    na, p = _consistent_slab(kn, mr, rho, x1, x2, local=True)
    dam, dab = model.d_groups(kn)
    ct, d0, length = 17.0, 3e-6, 2e-3          # mol/m3 and m2/s at the reference face, m
    for local, dev_flux, dev_ratio in ((True, 0.0, 0.0), (False, 0.252, -0.165)):
        s = model.Cell(n=200, dam=dam * d0, dbm=dam * d0 * mr ** -0.5, dab=dab * d0, L=length,
                       dab_local=local, bc=(model.dirichlet(x1, 1 - x1),
                                            model.dirichlet(x2 * p, (1 - x2) * p)))
        f = ct * s.flux(s.solve(np.linspace([x1, 1 - x1], [x2 * p, (1 - x2) * p], 200)))[100]
        tol = 1e-5 if local else 1e-3
        assert abs(f[0] / (na * ct * d0 / length) - 1.0 - dev_flux) < tol
        assert abs(-f[1] / f[0] / rho - 1.0 - dev_ratio) < tol


def test_second_pressure_from_the_flux_ratio():
    """N_B + rho N_A = 0 solved for the second pressure gives that of the dusty gas ODE."""
    from scipy.optimize import brentq
    kn, mr, rho, x1, x2 = 0.7, 5.0, 2.5, 0.7, 0.2
    dam, dab = model.d_groups(kn)

    def gap(p):
        end = [x2 * p, (1 - x2) * p]
        s = model.Cell(n=100, dam=dam, dbm=dam * mr ** -0.5, dab=dab, dab_local=True,
                       bc=(model.dirichlet(x1, 1 - x1), model.dirichlet(*end)))
        na, nb = s.flux(s.solve(np.linspace([x1, 1 - x1], end, 100)))[50]
        return nb + rho * na
    p = _consistent_slab(kn, mr, rho, x1, x2, local=True)[1]
    assert abs(brentq(gap, 0.3, 4.0) / p - 1.0) < 1e-4

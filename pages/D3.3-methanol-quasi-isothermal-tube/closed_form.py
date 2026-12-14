"""Closed forms and second routes for page D3.3 (numpy and scipy; no pymrm, no finite-volume tube).

The Table 1 anchor (E9) and the routes that share nothing with the page's first routes but the rate law of page
C2.4 and the equilibrium correlation: the equilibrium extents by nested one-dimensional roots on the logarithmic
form (E10 route 2, against page C2.4's ``equilibrium_composition``, a ``pymrm.newton`` in two unknowns), the
adiabatic equilibrium as one three-unknown root (E11 route 2, against a root in T), and the minimum isothermal
catalyst as the smallest ``tau`` at which an isothermal ``solve_ivp`` march (DOP853) reaches the target fraction,
minimised over T (E16 route 2, against a root in ``tau`` of the finite-volume optimum). No plotting, no data loading.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar, root

__all__ = ["table1_anchor", "y_from_extents", "extents_nested", "adiabatic_equilibrium_root", "tau_to_reach",
           "tau_min_route2", "bounded_max"]


def table1_anchor(D, L, mdot, y_mol, molar_mass, rho_b):
    """Catalyst per feed of the Table 1 vessel (E9).

    Parameters
    ----------
    D, L : float
        Vessel diameter and length, m.
    mdot : float
        Mass flow rate, kg/s.
    y_mol : dict
        Feed mole fractions by species (inert included, sum 1).
    molar_mass : dict
        Molar masses, g/mol, same keys.
    rho_b : float
        Bulk catalyst density, kg/m3 (a page choice).

    Returns
    -------
    dict
        ``V`` (m3), ``V_per_mdot`` (m3 s/kg), ``M_mix`` (g/mol), ``F0`` (mol/s), ``tau`` (kg_cat s/mol).
    """
    V = np.pi * D ** 2 * L / 4.0
    M_mix = sum(y_mol[k] * molar_mass[k] for k in y_mol)
    return {"V": V, "V_per_mdot": V / mdot, "M_mix": M_mix, "F0": mdot / (M_mix * 1e-3),
            "tau": rho_b * V / mdot * M_mix * 1e-3}


def y_from_extents(y_feed, y_inert, nu, x):
    """Mole fractions (5 reacting species, then the inert) from the extents ``x = (x_A, x_B)`` per mol of feed
    (E10): ``n = y_feed + nu[:, :2] x``, total ``1 - 2 x_A``."""
    n = np.asarray(y_feed, float) + np.asarray(nu, float)[:, :2] @ np.asarray(x, float)
    tot = 1.0 - 2.0 * x[0]
    return np.append(n / tot, y_inert / tot)


def extents_nested(y_feed, T, p, kp1, kp2, xtol=1e-15):
    """Equilibrium extents of reactions A and B by nested ``brentq`` on the logarithmic residuals (E10 route 2).

    For each ``x_A`` the shift residual ``ln(n_CO n_W/(n_CO2 n_H2)) - ln Kp2`` increases monotonically in ``x_B``
    from minus to plus infinity on the interval where every amount is positive; the outer residual
    ``ln(n_M N^2/(n_CO n_H2^2 p^2)) - ln Kp1`` increases monotonically in ``x_A``.
    """
    co, co2, h2, m, w = np.asarray(y_feed, float)
    tiny = 1e-15

    def xb_of(xa):
        lo = max(-w, xa - co) + tiny
        hi = min(co2, h2 - 2.0 * xa) - tiny
        return brentq(lambda xb: np.log((co - xa + xb) * (w + xb) / ((co2 - xb) * (h2 - 2 * xa - xb))) - np.log(kp2),
                      lo, hi, xtol=xtol, rtol=4 * np.finfo(float).eps)

    def outer(xa):
        xb = xb_of(xa)
        nt = 1.0 - 2.0 * xa
        return np.log((m + xa) * nt ** 2 / ((co - xa + xb) * (h2 - 2 * xa - xb) ** 2 * p ** 2)) - np.log(kp1)

    xa = brentq(outer, -m + 1e-12, co + co2 - 1e-12, xtol=xtol, rtol=4 * np.finfo(float).eps)
    return np.array([xa, xb_of(xa)])


def adiabatic_equilibrium_root(y_feed, T_in, p, C, dH, kp_of_T, guess):
    """Adiabatic equilibrium of a feed (E11 route 2): one root of the two equilibrium residuals and the energy
    balance ``C (T - T_in) = (-dH_A) x_A + (-dH_B) x_B`` in ``(x_A, x_B, T)`` (``scipy.optimize.root``, hybr)."""
    co, co2, h2, m, w = np.asarray(y_feed, float)

    def F(z):
        xa, xb, T = z
        kp1, kp2, _ = kp_of_T(T)
        nt = 1.0 - 2.0 * xa
        return [np.log((m + xa) * nt ** 2 / ((co - xa + xb) * (h2 - 2 * xa - xb) ** 2 * p ** 2)) - np.log(kp1),
                np.log((co - xa + xb) * (w + xb) / ((co2 - xb) * (h2 - 2 * xa - xb))) - np.log(kp2),
                (C * (T - T_in) + dH[0] * xa + dH[1] * xb) / (C * T_in)]

    sol = root(F, guess, method="hybr", tol=1e-15)
    if not sol.success:
        raise RuntimeError(f"adiabatic equilibrium root: {sol.message}")
    return sol.x


def tau_to_reach(kin, nu, y_feed, y_inert, p, T, y_t, tau_max=60.0):
    """Catalyst per feed at which an isothermal plug flow at ``T`` first reaches methanol fraction ``y_t``
    (``solve_ivp`` DOP853 with a terminal event; rtol 1e-12)."""
    nu = np.asarray(nu, float)

    def f(t, n):
        fug = p * n / (n.sum() + y_inert)
        return nu @ kin.rates(fug, T)

    def ev(t, n):
        return n[3] / (n.sum() + y_inert) - y_t
    ev.terminal, ev.direction = True, 1.0
    sol = solve_ivp(f, (0.0, tau_max), np.asarray(y_feed, float), method="DOP853", rtol=1e-12, atol=1e-15,
                    events=ev)
    if sol.status != 1:
        raise RuntimeError(f"tau_to_reach at {T} K: no event ({sol.message})")
    return float(sol.t_events[0][0])


def tau_min_route2(kin, nu, y_feed, y_inert, p, y_t, T_lo, T_hi):
    """Smallest ``tau_to_reach`` over T on ``[T_lo, T_hi]`` (bounded ``minimize_scalar``): ``(tau, T)``."""
    r = minimize_scalar(lambda T: tau_to_reach(kin, nu, y_feed, y_inert, p, T, y_t), bounds=(T_lo, T_hi),
                        method="bounded", options={"xatol": 1e-7})
    return float(r.fun), float(r.x)


def bounded_max(f, lo, hi, xatol=1e-7):
    """Bounded maximisation of ``f`` on ``[lo, hi]`` (``minimize_scalar``, bounded): ``(x, f(x))``."""
    r = minimize_scalar(lambda x: -f(x), bounds=(lo, hi), method="bounded", options={"xatol": xatol})
    return float(r.x), float(-r.fun)

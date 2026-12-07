"""Closed forms, second routes and root finders for page C2.3 (numpy, scipy; pymrm only for ``find_roots``).

Second routes for the pellet: shooting from the centre (DOP853, series start, brentq on the centre value)
and scipy ``solve_bvp``; neither shares a discretisation with the finite-volume ``Pellet``. They do share
the rate law and Eq 29 of ``model.py`` (the equations are the same; the solvers are not). Independent
routes for the rate law: Eq 19 transcribed apart from Eq 1, the equilibrium on the logarithmic form, the
complex-step derivative against a central difference, Eq 39's roots by ``numpy.roots``.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import brentq

import model as M
from pymrm.checks import find_roots

__all__ = ["parse_printed", "half_unit", "printed_equal", "v3_eq19", "eta_eq_log_form", "eta_eq_ideal_gas",
           "thiele_sphere", "xi_shooting", "xi_bvp", "xi_eq_limit", "halfunit_bound_eq39", "tstar_eq39",
           "t0_eq39", "eta_level_eq39", "second_route_roots", "check_rows"]

THOUSANDS = {"eq18_E", "eq19_E", "fig1_label_alpha05", "fig1_label_alpha075"}   # '40,765': a thousands comma


# ------------------------------------------------------------------ printed strings
def parse_printed(text, item=""):
    """Value of a printed constant string: ``'-5.519265 x 10^-5'``, ``'15,980'`` (decimal comma), ``'40,765'``
    (thousands comma, items in ``THOUSANDS``), ``'1/2'``. Returns a float."""
    s = text.strip().replace(" ", "")
    if "/" in s:
        return float(Fraction(s))
    comma = "" if item in THOUSANDS else "."
    s = s.replace(",", comma)
    if "x10^" in s:
        mant, exp = s.split("x10^")
        return float(mant) * 10.0 ** int(exp)
    return float(s)


def half_unit(text, item=""):
    """Half a unit of the last printed digit of the printed string (exact fractions are returned as 0)."""
    s = text.strip().replace(" ", "")
    if "/" in s:
        return 0.0
    s = s.replace(",", "" if item in THOUSANDS else ".")
    exp = 0
    if "x10^" in s:
        s, e = s.split("x10^")
        exp = int(e)
    elif "e" in s.lower():
        s, e = s.lower().split("e")
        exp = int(e)
    dec = len(s.split(".")[1]) if "." in s else 0
    return 0.5 * 10.0 ** (exp - dec)


def printed_equal(typed, text, item=""):
    """Does the typed float round to the printed string, i.e. lie within half a unit of its last digit?"""
    return abs(float(typed) - parse_printed(text, item)) <= half_unit(text, item) * (1.0 + 1e-9)


# ------------------------------------------------------------------ rate law, equilibrium
def v3_eq19(T_K, P_atm, x1, x2, x3, const=None):
    """Eq 19 as printed (alpha = 0.5), a second transcription of the law of Eq 1: kmol NH3/(m3 bed h)."""
    c = M.CONSTANTS if const is None else const
    g1, g2, g3 = M.fugacity_coefficients(T_K, P_atm, c)
    f1, f2, f3 = g1 * P_atm, g2 * P_atm, g3 * P_atm
    K = M.ka_gillespie_beattie(T_K, c)
    return c["eq19_prefactor"] * math.exp(-c["eq19_E"] / (c["eq18_R"] * T_K)) * (
        K**2 * x1 * f1 * (f2**1.5 * x2**1.5 / (f3 * x3)) - f3 * x3 / (f2**1.5 * x2**1.5))


def eta_eq_log_form(T_K, P_atm, feed=M.REFERENCE_FEED, x_nh3_in=0.0):
    """Equilibrium conversion from ``2 ln a3 - ln a1 - 3 ln a2 - 2 ln Ka = 0`` (brentq), not from the rate."""
    g1, g2, g3 = M.fugacity_coefficients(T_K, P_atm)
    K = float(M.ka_gillespie_beattie(T_K))

    def h(e):
        x1, x2, x3 = M.mole_fractions(e, feed, x_nh3_in)
        return (2 * math.log(x3 * g3 * P_atm) - math.log(x1 * g1 * P_atm) - 3 * math.log(x2 * g2 * P_atm)
                - 2 * math.log(K))
    return brentq(h, 1e-9, 1 - 1e-9, xtol=1e-15, rtol=1e-15)


def eta_eq_ideal_gas(T_K, P_atm, feed=M.REFERENCE_FEED):
    """Equilibrium conversion with every gamma set to 1 (the size of the fugacity correction)."""
    K = float(M.ka_gillespie_beattie(T_K))

    def h(e):
        x1, x2, x3 = M.mole_fractions(e, feed)
        return x3**2 / (x1 * x2**3 * P_atm**2) - K**2
    return brentq(h, 1e-9, 1 - 1e-9, xtol=1e-15, rtol=1e-15)


# ------------------------------------------------------------------ pellet: second routes
def thiele_sphere(phi):
    """First-order sphere ``3 (phi coth phi - 1)/phi^2``."""
    return 3.0 * (phi / math.tanh(phi) - 1.0) / phi**2


def _dF(setup, u, h=1e-30):
    return (setup.rate_u(u + 1j * h)).imag / h                          # complex step, mol/(m3 s) per unit u


def _shoot(setup, w0, rtol, rho0):
    """Integrate ``w'' + 2 w'/rho = -Lam f(u_s + w)`` from a series start at the centre value ``w0``."""
    u0 = setup.u_s + w0
    a = -setup.Lam * float(setup.rate_u(u0)) / 6.0
    b = -setup.Lam * float(_dF(setup, u0)) * a / 20.0
    y0 = [w0 + a * rho0**2 + b * rho0**4, 2 * a * rho0 + 4 * b * rho0**3]

    def rhs(rho, y):
        return [y[1], -setup.Lam * float(setup.rate_u(setup.u_s + y[0])) - 2.0 * y[1] / rho]

    def low(rho, y):                  # a centre far below the root runs into the singular X3 = 0: stop there
        return y[0] + 0.5 * setup.u_s
    low.terminal, low.direction = True, -1
    sol = solve_ivp(rhs, (rho0, 1.0), y0, method="DOP853", rtol=rtol, atol=max(abs(w0), 1e-300) * rtol * 1e-2,
                    events=low)
    if sol.status == 1:
        return -0.5 * setup.u_s * (2.0 - sol.t[-1]), float("nan")
    if sol.status != 0:
        raise RuntimeError(f"shooting integration failed: {sol.message}")
    return sol.y[0, -1], sol.y[1, -1]


def xi_shooting(setup, rtol=1e-13, rho0=1e-4, return_centre=False):
    """Effectiveness factor (E11) of ``setup`` by shooting from the centre; brentq on the centre value."""
    wmax = setup.u_eq - setup.u_s
    w0 = brentq(lambda w: _shoot(setup, w, rtol, rho0)[0], 1e-14 * wmax, wmax * (1 - 1e-14),
                xtol=1e-17 * wmax, rtol=1e-15)
    dwdrho = _shoot(setup, w0, rtol, rho0)[1]
    xi = 3.0 * (-dwdrho) / (setup.Lam * setup.f_s)
    return (xi, setup.u_s + w0) if return_centre else xi


def xi_bvp(setup, tol=1e-9):
    """Effectiveness factor by scipy ``solve_bvp`` (collocation), another independent route."""
    wmax = setup.u_eq - setup.u_s
    x = np.linspace(0, 1, 400)

    def f(rho, y):
        return np.vstack([y[1], -setup.Lam * setup.rate_u(setup.u_s + y[0])])
    S = np.array([[0, 0], [0, -2.0]])
    y0 = np.vstack([wmax * 0.5 * (1 - x**2), -wmax * x])
    sol = solve_bvp(f, lambda ya, yb: np.array([ya[1], yb[0]]), x, y0, S=S, tol=tol, max_nodes=10**6)
    if sol.status != 0:
        raise RuntimeError(f"solve_bvp failed: {sol.message}")
    return 3.0 * (-sol.sol(1.0)[1]) / (setup.Lam * setup.f_s)


def xi_eq_limit(T_K, P_atm, feed=M.REFERENCE_FEED, const=None, **kw):
    """E15: the effectiveness factor on the equilibrium line, the first-order sphere with
    ``phi^2 = Lam (-df/du)`` at ``u_s = u_eq``; derivative by complex step, checked by a central difference."""
    e = M.equilibrium_conversion(T_K, P_atm, feed, const=const)
    pp = M.pellet_problem(T_K, P_atm, e, feed, find_eq=False, const=const, **kw)
    dF = float(_dF(pp, pp.u_s))
    h = 1e-5 * pp.u_s
    dF_cd = float((pp.rate_u(pp.u_s + h) - pp.rate_u(pp.u_s - h)) / (2 * h))
    if abs(dF - dF_cd) > 1e-7 * abs(dF):
        raise RuntimeError(f"complex step {dF} and central difference {dF_cd} disagree")
    phi = math.sqrt(pp.Lam * (-dF))
    return thiele_sphere(phi), phi


# ------------------------------------------------------------------ Eq 39: printed precision and roots
def halfunit_bound_eq39(T_K, eta, P_atm, table_str):
    """Largest change of Eq 39 when each Table I entry (a string) moves by half a unit of its last digit."""
    row = table_str[table_str["pressure_atm"].astype(int) == int(P_atm)].iloc[0]
    basis = (1.0, T_K, eta, T_K**2, eta**2, T_K**3, eta**3)
    return float(sum(half_unit(row[f"b{k}"]) * basis[k] for k in range(7)))


def _eq39_one(table):
    return lambda T, eta, P: float(M.effectiveness_eq39(T, eta, P, table))


def _single(out, what):
    if len(out["roots"]) != 1:
        raise RuntimeError(f"{what}: {len(out['roots'])} roots ({out['message']})")
    return out["roots"][0]


def tstar_eq39(P_atm, table, lo=650.0, hi=800.0):
    """T* (K): Eq 39 equals 1 on the equilibrium line (``find_roots``, exactly one root)."""
    x39 = _eq39_one(table)
    f = lambda T: x39(T, M.equilibrium_conversion(T, P_atm), P_atm) - 1.0
    return _single(find_roots(f, lo, hi, n_scan=151, xtol=1e-10), "T*")


def t0_eq39(P_atm, table, lo=650.0, hi=800.0):
    """T0 (K): the eta -> 0 intercept of Eq 39 crosses zero (``find_roots``)."""
    x39 = _eq39_one(table)
    return _single(find_roots(lambda T: x39(T, 0.0, P_atm), lo, hi, n_scan=151, xtol=1e-10), "T0")


def eta_level_eq39(T_K, P_atm, level, table):
    """The conversion in (0, eta_eq) at which Eq 39 equals ``level`` at ``T_K`` (``find_roots``, one root)."""
    x39 = _eq39_one(table)
    ee = M.equilibrium_conversion(T_K, P_atm)
    return _single(find_roots(lambda e: x39(T_K, e, P_atm) - level, 1e-6, ee, n_scan=128, xtol=1e-14),
                   "eta level")


def second_route_roots(P_atm, table):
    """The same anchors by ``numpy.roots`` of the polynomial (T* by a brentq on a scan): a dict."""
    b = M.table1_as_dict(table)[int(P_atm)]

    def cubic_in(coeffs, lo, hi):
        r = [z.real for z in np.roots(coeffs) if abs(z.imag) < 1e-9 and lo < z.real < hi]
        if len(r) != 1:
            raise RuntimeError(f"numpy.roots: {r}")
        return r[0]
    g = lambda T: b[0] + b[1] * T + b[3] * T**2 + b[5] * T**3
    out = {"T0": cubic_in([b[5], b[3], b[1], b[0]], 650.0, 800.0)}
    e650 = M.equilibrium_conversion(650.0, P_atm)
    out["eta_eq1_T650"] = cubic_in([b[6], b[4], b[2], g(650.0) - 1.0], 0.0, e650)
    e800 = M.equilibrium_conversion(800.0, P_atm)
    out["eta_zero_T800"] = cubic_in([b[6], b[4], b[2], g(800.0)], 0.0, e800)
    x39 = lambda T, e: b[0] + b[1] * T + b[2] * e + b[3] * T**2 + b[4] * e**2 + b[5] * T**3 + b[6] * e**3
    Ts = np.linspace(650.0, 800.0, 151)
    vs = np.array([x39(T, eta_eq_log_form(T, P_atm)) - 1.0 for T in Ts])
    k = np.nonzero(np.sign(vs[:-1]) != np.sign(vs[1:]))[0]
    if len(k) != 1:
        raise RuntimeError(f"T* scan: {len(k)} sign changes")
    out["Tstar"] = brentq(lambda T: x39(T, eta_eq_log_form(T, P_atm)) - 1.0, Ts[k[0]], Ts[k[0] + 1],
                          xtol=1e-12, rtol=1e-15)
    return out


# ------------------------------------------------------------------ the page's functions at the check conditions
def check_rows(table, table_str):
    """Every row of ``data/check_values.csv`` computed by the page's functions (shooting for the pellet)."""
    T, P, eta = 700.0, 225.0, 0.15
    out = {}
    K = float(M.ka_gillespie_beattie(T))
    g1, g2, g3 = (float(g) for g in M.fugacity_coefficients(T, P))
    out.update(R1_Ka_T700=K, R1_gamma1_TC=g1, R1_gamma2_TC=g2, R1_gamma3_TC=g3,
               R1_Kgamma_TC=g3**2 / (g1 * g2**3), R1_k_T700_kmol_m3bed_h=float(M.k_reverse(T)),
               R1_E_over_R_K=M.CONSTANTS["eq18_E"] / M.CONSTANTS["eq18_R"],
               R1_eq19_over_eq18_prefactor=M.CONSTANTS["eq19_prefactor"] / M.CONSTANTS["eq18_H"])
    x1, x2, x3 = M.mole_fractions(eta)
    out.update(R1_x1_TC=x1, R1_x2_TC=x2, R1_x3_TC=x3)
    V = float(M.rate_nh3(T, P, x1, x2, x3))
    out["R1_V3_TC_kmol_m3bed_h"] = V
    out["R1_V3_TC_lbmol_ft3bed_h"] = V / M.KMOL_M3_PER_LBMOL_FT3
    out["R1_lbmol_ft3_per_kmol_m3"] = 1.0 / M.KMOL_M3_PER_LBMOL_FT3
    a1, a2, a3 = x1 * g1 * P, x2 * g2 * P, x3 * g3 * P
    out["R1_Q_over_Ka2_TC"] = a3**2 / (a1 * a2**3) / K**2
    for Pp in (150, 225, 300):
        out[f"R1_eta_eq_ref_T700_P{Pp}"] = M.equilibrium_conversion(T, float(Pp))
    for Pp in (150, 300):
        out[f"R1_eta_eq_stoich_T700_P{Pp}"] = M.equilibrium_conversion(T, float(Pp), M.STOICH_FEED)
    out["R1_eta_eq_ref_ideal_T700_P225"] = eta_eq_ideal_gas(T, P)
    alpha = M.CONSTANTS["alpha"]
    out["R1_V3_times_x3_limit_TC"] = float(2 * M.k_reverse(T) * K**2 * (x1 * g1 * P) * (x2 * g2 * P) ** (3 * alpha)
                                           / (g3 * P) ** (2 * alpha))
    pp = M.pellet_problem(T, P, eta)
    d_e, d0 = M.diffusivities_m2_s(pp.xg, T, P)
    out.update(R2_D1_0_TC_cm2_s=d0[0], R2_D2_0_TC_cm2_s=d0[1], R2_D3_0_TC_cm2_s=d0[2], R2_D3e_TC_m2_s=d_e[2],
               R2_C_TC_mol_m3=pp.C_mol_m3, R2_f_surface_TC_mol_m3_s=pp.f_s, R2_Lambda_TC=pp.Lam,
               R2_u_surface_TC=pp.u_s, R2_x3_local_eq_TC=math.expm1(pp.u_eq), R2_phi2_mapped_TC=pp.phi2)
    xi, u0 = xi_shooting(pp, return_centre=True)
    out["R2_xi_TC"] = xi
    out["R2_x3_centre_TC"] = math.expm1(u0)
    dlr = M.compressibility_lr(T, P, pp.xg)
    out["R2_delta_LR_TC"] = dlr
    for name, kw in (("delta_LR", dict(delta=dlr)), ("wilke_inert_consistent", dict(eq37="no_inerts")),
                     ("delta_LR_wilke_inert_consistent", dict(delta=dlr, eq37="no_inerts")),
                     ("eps0p40", dict(eps=0.40)), ("eps0p52", dict(eps=0.52)), ("no_bulk_flow", dict(bulk_flow=False))):
        out[f"R2_xi_TC_{name}"] = xi_shooting(M.pellet_problem(T, P, eta, **kw))
    for Pp in (150, 300):
        out[f"R2_xi_T700_eta0p15_P{Pp}"] = xi_shooting(M.pellet_problem(T, float(Pp), eta))
    xe, phie = xi_eq_limit(T, P)
    out["R2_phi_eq_T700_P225"], out["R2_xi_eq_limit_T700_P225"] = phie, xe
    ee = M.equilibrium_conversion(T, P)
    for k in (2, 3):
        out[f"R2_xi_T700_P225_eta_eq_1m1e-{k}"] = xi_shooting(M.pellet_problem(T, P, ee * (1 - 10.0**-k)))
    for Pp in (150, 225, 300):
        out[f"R3_xi39_T700_eta0p15_P{Pp}"] = float(M.effectiveness_eq39(T, eta, Pp, table))
    out["R3_xi39_halfunit_bound_TC"] = halfunit_bound_eq39(T, eta, 225, table_str)
    for Pp in (150, 225, 300):
        b = M.table1_as_dict(table)[Pp]
        g = lambda TT: b[0] + b[1] * TT + b[3] * TT**2 + b[5] * TT**3
        out[f"R3_Tstar_xi39_eq1_on_eq_line_P{Pp}_K"] = tstar_eq39(Pp, table)
        r1 = eta_level_eq39(650.0, Pp, 1.0, table)
        out[f"R3_eta_xi39_eq1_T650_P{Pp}"] = r1
        out[f"R3_eta_eq_over_eta_xi39_eq1_T650_P{Pp}"] = M.equilibrium_conversion(650.0, float(Pp)) / r1
        out[f"R3_T0_xi39_intercept_zero_P{Pp}_K"] = t0_eq39(Pp, table)
        out[f"R3_eta_xi39_zero_T800_P{Pp}"] = eta_level_eq39(800.0, Pp, 0.0, table)
        out[f"R3_xi39_intercept_T650_P{Pp}"], out[f"R3_xi39_intercept_T800_P{Pp}"] = g(650.0), g(800.0)
        for Tt in (650.0, 750.0):
            ee = M.equilibrium_conversion(Tt, float(Pp))
            out[f"R3_xi39_on_eq_line_T{int(Tt)}_P{Pp}"] = float(M.effectiveness_eq39(Tt, ee, Pp, table))
            out[f"R3_xi_eq_limit_T{int(Tt)}_P{Pp}"] = xi_eq_limit(Tt, float(Pp))[0]
    for (Tt, fr, Pp) in ((650.0, 0.9, 225), (800.0, 0.1, 300), (750.0, 0.5, 150)):
        ee = M.equilibrium_conversion(Tt, float(Pp)) * fr
        tag = f"T{int(Tt)}_f{str(fr).replace('.', 'p')}_P{Pp}"
        out[f"R3_xi_solve_{tag}"] = xi_shooting(M.pellet_problem(Tt, float(Pp), ee))
        out[f"R3_xi39_{tag}"] = float(M.effectiveness_eq39(Tt, ee, Pp, table))
    return out

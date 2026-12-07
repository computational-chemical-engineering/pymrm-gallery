"""Ammonia synthesis: the rate law and the pellet model of Dyson and Simon (1968).

Units (every function says them): temperature T_K in K; pressure P_atm in atm (Eqs 2 to 8, 38 and the
row label of Table I); activities are numbers (standard state 1 atm); rates in kmol NH3/(m3 bed h) as
printed in Eq 19 (``rate_nh3``) and in mol/(m3 pellet s) inside the pellet (Eq 31); diffusivities in
m2/s; the pellet radius in m. The printed constants sit in the one dictionary ``CONSTANTS`` (printed
units: R' in mm, D in cm2/s, k in kmol/(m3 bed h), E and R in cal/mol and cal/(mol K)); every function
takes ``const=`` so that a break row is one call.

``pellet_problem`` builds the dimensionless pellet of page B1.1 (``Pellet``: ``div grad y = phi^2 R(y)``,
``y(1) = 1``) from the printed model and ``effectiveness_pellet`` solves it with the instance it is given.
This module does not import page B1.1: the caller passes the ``Pellet`` instance.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from pymrm.checks import find_roots

__all__ = ["CONSTANTS", "R_SI_J_MOL_K", "ATM_PA", "KMOL_M3_PER_LBMOL_FT3", "REFERENCE_FEED", "STOICH_FEED",
           "ka_gillespie_beattie", "fugacity_coefficients", "k_reverse", "rate_nh3", "mole_fractions",
           "equilibrium_conversion", "effectiveness_eq39", "compressibility_lr", "pellet_problem",
           "effectiveness_pellet", "PelletSetup", "diffusivities_m2_s", "table1_as_dict"]

R_SI_J_MOL_K = 8.314462618                    # J/(mol K), CODATA 2018; Eq 34 prints no R (page choice)
ATM_PA = 101325.0                             # Pa per atm
KMOL_M3_PER_LBMOL_FT3 = 0.45359237 / 0.028316846592   # exact definitions of lb and ft

# Printed constants, in the printed units. Compared with the CSV strings by test_model.py and the page.
CONSTANTS = {
    "alpha": 0.5,                              # Eq 1: 0.5 preferred (p. 607)
    "eq2_c_logT": -2.691122, "eq2_c_T": -5.519265e-5, "eq2_c_T2": 1.848863e-7,
    "eq2_c_invT": 2001.6, "eq2_c_0": 2.6899,
    "eq6_a1": -3.8402, "eq6_a2": 0.125, "eq6_a3": 0.541,
    "eq6_b1": -0.1263, "eq6_b2": 0.5, "eq6_b3": 15.980,
    "eq6_c0": 300.0, "eq6_c1": -0.011901, "eq6_c2": 5.941,
    "eq7_c0": 0.93431737, "eq7_cT": 0.3101804e-3, "eq7_cP": 0.295896e-3,
    "eq7_cT2": -0.2707279e-6, "eq7_cP2": 0.4775207e-6,
    "eq8_c0": 0.1438996, "eq8_cT": 0.2028538e-2, "eq8_cP": -0.4487672e-3,
    "eq8_cT2": -0.1142945e-5, "eq8_cP2": 0.2761216e-6,
    "eq18_H": 8.849e14, "eq18_E": 40765.0, "eq18_R": 1.987,
    "eq19_prefactor": 1.7698e15, "eq19_E": 40765.0,
    "pellet_radius": 2.85, "eq36_factor": 0.5, "porosity": 0.52,
    "D13_0": 0.161, "D12_0": 0.571, "D23_0": 0.629,
    "eq38_Tref": 273.0, "eq38_exponent": 1.75, "void_fraction": 0.46, "reference_inerts": 12.7,
}

_INERT_FRAC = CONSTANTS["reference_inerts"] / 100.0
REFERENCE_FEED = ((1.0 - _INERT_FRAC) / 4.0, 3.0 * (1.0 - _INERT_FRAC) / 4.0, 0.0, _INERT_FRAC)  # N2, H2, NH3, inerts
STOICH_FEED = (0.25, 0.75, 0.0, 0.0)


def _c(const):
    return CONSTANTS if const is None else const


# Optional keys of ``const`` that no equation prints; the break table of the page sets them to inject a
# defect through an argument: ``ka_power`` (exponent of Ka in Eq 1, default 2), ``ideal_gas`` (all
# fugacity coefficients 1), ``rate_times_one_minus_eps`` (pellet rate V3 (1 - eps)/2 instead of V3/(2 (1 - eps)), the
# other reading of A1), ``eq38_P_exponent`` (exponent of P in Eq 38, default -1).


def ka_gillespie_beattie(T_K, const=None):
    """Eq 2: equilibrium constant of 1/2 N2 + 3/2 H2 = NH3 (activities, standard state 1 atm), T in K."""
    c = _c(const)
    T = np.asarray(T_K, dtype=float)
    return 10.0 ** (c["eq2_c_logT"] * np.log10(T) + c["eq2_c_T"] * T + c["eq2_c_T2"] * T**2
                    + c["eq2_c_invT"] / T + c["eq2_c_0"])


def fugacity_coefficients(T_K, P_atm, const=None):
    """Eqs 6 to 8: pure-component fugacity coefficients ``(gamma_N2, gamma_H2, gamma_NH3)``, T in K, P in atm."""
    c = _c(const)
    T, P = np.asarray(T_K, dtype=float), np.asarray(P_atm, dtype=float)
    if c.get("ideal_gas", False):
        one = np.ones(np.broadcast(T, P).shape)
        return one, one.copy(), one.copy()
    g1 = (c["eq7_c0"] + c["eq7_cT"] * T + c["eq7_cP"] * P + c["eq7_cT2"] * T**2 + c["eq7_cP2"] * P**2)
    g2 = np.exp(np.exp(c["eq6_a1"] * T**c["eq6_a2"] + c["eq6_a3"]) * P
                - np.exp(c["eq6_b1"] * T**c["eq6_b2"] - c["eq6_b3"]) * P**2
                + c["eq6_c0"] * np.exp(c["eq6_c1"] * T - c["eq6_c2"]) * (np.exp(-P / c["eq6_c0"]) - 1.0))
    g3 = (c["eq8_c0"] + c["eq8_cT"] * T + c["eq8_cP"] * P + c["eq8_cT2"] * T**2 + c["eq8_cP2"] * P**2)
    return g1, g2, g3


def k_reverse(T_K, const=None):
    """Eq 18: rate constant of the reverse (decomposition) reaction, kmol/(m3 bed h), R = 1.987 cal/(mol K)."""
    c = _c(const)
    return c["eq18_H"] * np.exp(-c["eq18_E"] / (c["eq18_R"] * np.asarray(T_K, dtype=float)))


def rate_nh3(T_K, P_atm, x_n2, x_h2, x_nh3, alpha=None, const=None):
    """Eq 1 with Eqs 4 and 5 (a_i = X_i gamma_i P): kmol NH3/(m3 bed h) on the fine catalyst.

    Factored form ``2 k (a3^2/a2^3)^(1-alpha) (Ka^2/Q - 1)``, ``Q = a3^2/(a1 a2^3)``. Arrays broadcast;
    +inf where ``x_nh3 == 0`` (the law is singular there but integrable in conversion); raises
    ``ValueError`` for a negative mole fraction. Complex ``x`` is allowed (complex-step derivatives).

    Parameters
    ----------
    T_K, P_atm : float or ndarray
        Temperature (K) and pressure (atm).
    x_n2, x_h2, x_nh3 : float or ndarray
        Mole fractions of nitrogen, hydrogen and ammonia (inerts are the remainder).
    alpha : float, optional
        Exponent of Eq 1 (default ``const["alpha"]``, 0.5).
    """
    c = _c(const)
    alpha = c["alpha"] if alpha is None else alpha
    x1, x2, x3 = (np.asarray(v) for v in (x_n2, x_h2, x_nh3))
    if np.any(np.real(x1) < 0) or np.any(np.real(x2) < 0) or np.any(np.real(x3) < 0):
        raise ValueError("negative mole fraction in rate_nh3")
    g1, g2, g3 = fugacity_coefficients(T_K, P_atm, c)
    P = np.asarray(P_atm, dtype=float)
    a1, a2, a3 = x1 * g1 * P, x2 * g2 * P, x3 * g3 * P
    ka2 = ka_gillespie_beattie(T_K, c) ** c.get("ka_power", 2)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = 2.0 * k_reverse(T_K, c) * (ka2 * a1 * (a2**3 / a3**2) ** alpha - (a3**2 / a2**3) ** (1.0 - alpha))
    return np.where(np.real(x3) == 0.0, np.inf, out) if np.ndim(out) else (np.inf if np.real(x3) == 0.0 else out)


def mole_fractions(eta, feed=REFERENCE_FEED, x_nh3_in=0.0):
    """Eqs 11 to 13: ``(X_N2, X_H2, X_NH3)`` at conversion ``eta`` of nitrogen.

    ``feed`` is ``(N2, H2, NH3, inerts)``; ``x_nh3_in`` replaces its NH3 entry and the other three are
    rescaled to sum to one. The default ``x_nh3_in = 0`` is the ammonia-free feed the paper prints.
    """
    f1, f2, _, f4 = feed
    scale = (1.0 - x_nh3_in) / (f1 + f2 + f4)
    f1, f2 = f1 * scale, f2 * scale
    d = 1.0 - 2.0 * f1 * eta
    return f1 * (1.0 - eta) / d, (f2 - 3.0 * f1 * eta) / d, (x_nh3_in + 2.0 * f1 * eta) / d


def equilibrium_conversion(T_K, P_atm, feed=REFERENCE_FEED, x_nh3_in=0.0, alpha=None, const=None):
    """Conversion of nitrogen where the rate (Eq 1) vanishes: the unique root of ``rate_nh3`` in eta.

    Raises ``RuntimeError`` unless ``pymrm.checks.find_roots`` finds exactly one root in (0, 1).
    """
    def f(eta):
        return float(rate_nh3(T_K, P_atm, *mole_fractions(eta, feed, x_nh3_in), alpha=alpha, const=const))
    out = find_roots(f, 1e-9, 1.0 - 1e-9, n_scan=64, xtol=1e-14)
    if len(out["roots"]) != 1:
        raise RuntimeError(f"equilibrium_conversion: {len(out['roots'])} roots ({out['message']})")
    return out["roots"][0]


def table1_as_dict(table):
    """Table I as ``{pressure_atm: (b0, ..., b6)}`` (floats) from the loaded DataFrame."""
    return {int(r.pressure_atm): tuple(float(getattr(r, f"b{k}")) for k in range(7)) for r in table.itertuples()}


def effectiveness_eq39(T_K, eta, P_atm, table):
    """Eq 39 with the constants of Table I (T in K, eta of the reference mixture, P in atm).

    Raises ``ValueError`` for a pressure other than the printed 150, 225 and 300 atm (no rule is printed
    for the pressures between them).
    """
    rows = table1_as_dict(table)
    P = int(round(float(P_atm)))
    if P != float(P_atm) or P not in rows:
        raise ValueError(f"Table I prints only {sorted(rows)} atm, not {P_atm}")
    b = rows[P]
    T, e = np.asarray(T_K, dtype=float), np.asarray(eta, dtype=float)
    return b[0] + b[1] * T + b[2] * e + b[3] * T**2 + b[4] * e**2 + b[5] * T**3 + b[6] * e**3


def compressibility_lr(T_K, P_atm, x, const=None):
    """Page reading A2b of delta in Eq 34 (E17): ``delta = sum x_i Z_i`` with ``Z_i = 1 + P d ln(gamma_i)/dP``.

    The exact thermodynamic identity applied to the fugacity coefficients of Eqs 6 to 8, mixed by Amagat's
    rule (the volumetric form of the Lewis-Randall rule of p. 605); inerts are taken ideal (Z = 1).

    Parameters
    ----------
    x : tuple of float
        ``(X_N2, X_H2, X_NH3)``.
    """
    c = _c(const)
    T, P = float(T_K), float(P_atm)
    g1, g2, g3 = fugacity_coefficients(T, P, c)
    e1 = np.exp(c["eq6_a1"] * T ** c["eq6_a2"] + c["eq6_a3"])
    e2 = np.exp(c["eq6_b1"] * T ** c["eq6_b2"] - c["eq6_b3"])
    e3 = c["eq6_c0"] * np.exp(c["eq6_c1"] * T - c["eq6_c2"])
    z1 = 1.0 + P * (c["eq7_cP"] + 2.0 * c["eq7_cP2"] * P) / g1
    z2 = 1.0 + P * (e1 - 2.0 * e2 * P - e3 * np.exp(-P / c["eq6_c0"]) / c["eq6_c0"])
    z3 = 1.0 + P * (c["eq8_cP"] + 2.0 * c["eq8_cP2"] * P) / g3
    x1, x2, x3 = x
    return float(x1 * z1 + x2 * z2 + x3 * z3 + (1.0 - x1 - x2 - x3))


def diffusivities_m2_s(xg, T_K, P_atm, eq37="printed", const=None):
    """Eqs 36 to 38: effective diffusivities ``(D1e, D2e, D3e)`` in m2/s of N2, H2, NH3 and the cm2/s ``D_i^0``.

    ``eq37 = "printed"`` takes the numerator ``1 - X_i`` of Eq 37 (inerts included, as printed);
    ``"no_inerts"`` takes the sum of the other two printed mole fractions (reading A3b).
    """
    c = _c(const)
    x1, x2, x3 = xg
    if eq37 == "printed":
        n1, n2, n3 = 1.0 - x1, 1.0 - x2, 1.0 - x3
    elif eq37 == "no_inerts":
        n1, n2, n3 = x2 + x3, x1 + x3, x1 + x2
    else:
        raise ValueError(f"eq37 must be 'printed' or 'no_inerts', not {eq37!r}")
    d13, d12, d23 = c["D13_0"], c["D12_0"], c["D23_0"]
    d0 = (n1 / (x2 / d12 + x3 / d13), n2 / (x1 / d12 + x3 / d23), n3 / (x1 / d13 + x2 / d23))     # Eq 37, cm2/s
    fac = (T_K / c["eq38_Tref"]) ** c["eq38_exponent"] * P_atm ** c.get("eq38_P_exponent", -1.0) * c["eq36_factor"] * c["porosity"] * 1e-4   # Eqs 36, 38
    return tuple(d * fac for d in d0), d0


@dataclass
class PelletSetup:
    """The printed pellet model (Eqs 22 to 33) in ``u = ln(1 + X3)`` and its mapping onto page B1.1.

    ``u'' + (2/rho) u' = -Lam f(u)`` on ``rho = r/R'``, ``u'(0) = 0``, ``u(1) = u_s`` with ``f`` in
    mol/(m3 pellet s) (Eq 31, A1). ``phi2``, ``R(y)`` and the ``y`` coordinate are the mapping E18:
    ``y = 1 - (u - u_s)/u_ref``, ``u_ref = u_eq - u_s`` (``u_eq`` the root of ``f`` along Eq 29).
    """
    T_K: float
    P_atm: float
    xg: tuple
    D_e_m2_s: tuple
    C_mol_m3: float
    Lam: float
    u_s: float
    bulk_flow: bool
    rate_u: Callable
    u_max: float
    u_eq: float = np.nan
    f_s: float = np.nan

    @property
    def u_ref(self):
        return self.u_eq - self.u_s

    @property
    def phi2(self):
        return self.Lam * self.f_s / self.u_ref

    def u_of_y(self, y):
        return self.u_s + self.u_ref * (1.0 - np.asarray(y, dtype=float))

    def rate_y(self, y):
        """``R(y) = f(u_s + u_ref (1 - y)) / f(u_s)``, elementwise; ``R(0) = 0`` and ``R(1) = 1``."""
        return self.rate_u(self.u_of_y(y)) / self.f_s

    def y_bounds(self):
        """``(y at X1 = 0 or X2 = 0, y at X3 = 0)``: where Eq 29 or Eq 1 stops being defined."""
        return 1.0 - (self.u_max - self.u_s) / self.u_ref, 1.0 + self.u_s / self.u_ref


def pellet_problem(T_K, P_atm, eta, feed=REFERENCE_FEED, eps=None, delta=1.0, eq37="printed",
                   bulk_flow=True, alpha=None, x_nh3_in=0.0, const=None, find_eq=True):
    """Assemble the printed pellet model at bulk conversion ``eta`` (of the feed) and its B1.1 mapping.

    Parameters
    ----------
    T_K, P_atm, eta : float
        Temperature (K), pressure (atm), conversion of nitrogen from the feed.
    feed, x_nh3_in : see :func:`mole_fractions`.
    eps : float, optional
        Void fraction of the laboratory bed (Eq 33), default the printed 0.46.
    delta : float, optional
        Compressibility factor of Eq 34, ``C = P/(delta R T)``: 1 (ideal gas) or ``compressibility_lr``.
    eq37 : {"printed", "no_inerts"}
        Treatment of the inerts in Eq 37.
    bulk_flow : bool
        ``True`` is Eq 29 (bulk flow kept); ``False`` the diffusion-only closure ``D_je dX_j/nu_j = D_3e dX_3/nu_3``.
    find_eq : bool
        Find ``u_eq`` and ``f_s`` (needs ``eta`` below the equilibrium conversion).

    Returns
    -------
    PelletSetup
    """
    c = _c(const)
    alpha = c["alpha"] if alpha is None else alpha
    eps = c["void_fraction"] if eps is None else eps
    xg = mole_fractions(eta, feed, x_nh3_in)
    (D1e, D2e, D3e), _ = diffusivities_m2_s(xg, T_K, P_atm, eq37, c)
    C = P_atm * ATM_PA / (delta * R_SI_J_MOL_K * T_K)               # mol/m3 (Eq 34)
    conv = 1000.0 / 3600.0 / (2.0 * (1.0 - eps))                    # V3 per m3 bed -> f per m3 pellet, mol/(m3 s)
    if c.get("rate_times_one_minus_eps", False):
        conv = 1000.0 / 3600.0 / 2.0 * (1.0 - eps)
    Rp = c["pellet_radius"] * 1e-3                                  # m
    Lam = 2.0 * Rp**2 / (C * D3e)                                   # m3 s/mol (E9)
    x1g, x2g, x3g = xg

    def composition(u):
        u = np.asarray(u)
        if bulk_flow:                                               # Eq 29, i = 3, nu = (-1, -3, 2)
            x3 = np.expm1(u)
            s = (1.0 + x3) / (1.0 + x3g)
            return (0.5 + 0.5 * (-1.0 + 2.0 * x1g) * s ** (D3e / D1e),
                    1.5 + 0.5 * (-3.0 + 2.0 * x2g) * s ** (D3e / D2e), x3)
        x3 = u                                                      # D_je dX_j / nu_j = D_3e dX_3 / nu_3
        return (x1g - 0.5 * (D3e / D1e) * (x3 - x3g), x2g - 1.5 * (D3e / D2e) * (x3 - x3g), x3)

    def rate_u(u):
        return rate_nh3(T_K, P_atm, *composition(u), alpha=alpha, const=c) * conv

    u_s = float(np.log1p(x3g) if bulk_flow else x3g)
    if bulk_flow:
        u_max = u_s + np.log(min((1.0 - 2.0 * x1g) ** (-D1e / D3e), (3.0 / (3.0 - 2.0 * x2g)) ** (D2e / D3e))) * (1.0 - 1e-12)
    else:
        u_max = x3g + min(x1g / (0.5 * D3e / D1e), x2g / (1.5 * D3e / D2e)) * (1.0 - 1e-12)
    setup = PelletSetup(T_K, P_atm, xg, (D1e, D2e, D3e), C, Lam, u_s, bulk_flow, rate_u, float(u_max))
    setup.composition = composition
    if find_eq:
        setup.f_s = float(rate_u(u_s))
        out = find_roots(lambda u: float(rate_u(u)), u_s, setup.u_max, n_scan=64, xtol=1e-15)
        if len(out["roots"]) != 1:
            raise RuntimeError(f"pellet_problem: {len(out['roots'])} roots of f along Eq 29 ({out['message']})")
        setup.u_eq = out["roots"][0]
    return setup


def effectiveness_pellet(T_K, P_atm, eta, feed=REFERENCE_FEED, eps=None, delta=1.0, eq37="printed",
                         bulk_flow=True, *, pellet, alpha=None, x_nh3_in=0.0, const=None, y_init=None,
                         setup=None, **newton_kwargs):
    """Effectiveness factor of the printed pellet model (E11) by the finite-volume ``Pellet`` of page B1.1.

    Parameters
    ----------
    pellet : Pellet
        An instance of B1.1's ``Pellet("sphere", n_r=...)``; the caller imports it (this module does not).
    y_init : ndarray, optional
        Initial profile of ``y`` (default the uniform surface state). A converged profile at a
        neighbouring ``eta`` is a good start; the answer does not depend on it.
    setup : PelletSetup, optional
        The mapped problem when the caller has built it already (one setup serves several grids).
    **newton_kwargs
        Options of ``pymrm.newton`` (``Pellet.solve_nonlinear`` defaults: ``maxfev=60``, ``tol=1e-11``).

    Returns
    -------
    xi : float
        ``3 y'(1)/phi^2`` of the mapped solution.
    y : ndarray
        Cell values, shape ``(n_r,)``.
    setup : PelletSetup
        The mapped problem.

    Raises
    ------
    RuntimeError
        When ``newton`` reports failure (never silently skipped); ``pymrm.NewtonBreakdown`` propagates.
    """
    if setup is None:
        setup = pellet_problem(T_K, P_atm, eta, feed, eps, delta, eq37, bulk_flow, alpha, x_nh3_in, const)
    y, xi, res = pellet.solve_nonlinear(float(np.sqrt(setup.phi2)), lambda yy: setup.rate_y(yy),
                                        y_init=y_init, **newton_kwargs)
    if not res.success:
        raise RuntimeError(f"newton did not converge: status {res.status}, {res.message}")
    return float(xi), y, setup

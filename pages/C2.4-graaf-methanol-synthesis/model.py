"""Graaf, Stamhuis and Beenackers (1988) methanol-synthesis kinetics and the paper's spinning-basket reactor.

Model code of gallery page C2.4. The kinetics (``GraafKinetics``) know nothing about a reactor; page D3.3 imports
them. The perfectly mixed spinning basket (``SpinningBasket``, eqs 39-40 of the paper) and the equilibrium of a feed
(``equilibrium_composition``) are the page's own tools; D3.3 may reuse the second.

Contents
--------
R_GAS, SPECIES, NU
    Gas constant of eqs 46-51, the species order of every fugacity array, and the stoichiometric matrix of
    reactions A, B and C (eqs 1-3).
GRAAF1988, from_table
    The six constants of eqs 46-51 as ``(A, E)`` with ``value = A exp(E/(R T))``, and the same dictionary built
    from the printed strings of the page's data file.
EQUIL_VBF, equilibrium_constants
    Kp2 and Kp3 as quoted by Vanden Bussche and Froment (1996, p. 5) from Graaf et al. (1986), and eq 26.
GraafKinetics
    The rate law of model A3B2C3 (eqs 43-45).
fugacities_ideal
    ``f = y p``, the page's fugacity reading F1.
SpinningBasket
    Steady perfectly mixed reactor, outlet = reactor composition, solved with ``pymrm.newton``.
equilibrium_composition
    Equilibrium of reactions A and B for a feed, solved with ``pymrm.newton`` in the two extents.

Units: T in K, fugacities and pressures in bar, rates in mol s^-1 kg_cat^-1, phi_v/W in m3 s^-1 kg^-1 at 25 C and
1.013 bar (the paper's Notation).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import minimize_scalar

from pymrm import NewtonBreakdown, NumJac, newton
from pymrm.checks import find_roots, residual_check

__all__ = ["R_GAS", "SPECIES", "NU", "GRAAF1988", "TABLE_ITEMS", "from_table", "EQUIL_VBF",
           "equilibrium_constants", "GraafKinetics", "fugacities_ideal", "SpinningBasket",
           "equilibrium_composition", "T0_PHI", "P0_PHI"]

R_GAS = 8.314                                    # J/(mol K), Notation p. 3194 (all of eqs 46-51)
SPECIES = ("CO", "CO2", "H2", "CH3OH", "H2O")    # last axis of every fugacity array
# columns: A = CO + 2 H2 -> CH3OH (1), B = CO2 + H2 -> CO + H2O (2), C = CO2 + 3 H2 -> CH3OH + H2O (3) = A + B
NU = np.array([[-1.0, 1.0, 0.0],     # CO
               [0.0, -1.0, -1.0],    # CO2
               [-2.0, -1.0, -3.0],   # H2
               [1.0, 0.0, 1.0],      # CH3OH
               [0.0, 1.0, 1.0]])     # H2O

# (A, printed numerator E): value = A exp(E/(R T)), eqs 46-51 (p. 3192). Units: k_A3, k_C3 mol/(s kg bar),
# k_B2 mol/(s kg bar^0.5), K_CO and K_CO2 1/bar, K_H2O_sqrtK_H2 bar^-0.5 (fixed by the dimensions of eqs 43-45).
GRAAF1988 = {"k_A3": (2.69e7, -109900.0), "k_B2": (7.31e8, -123400.0), "k_C3": (4.36e2, -65200.0),
             "K_CO": (7.99e-7, 58100.0), "K_CO2": (1.02e-7, 67400.0), "K_H2O_sqrtK_H2": (4.13e-11, 104500.0)}
# the rows of graaf-1988-printed.csv that hold each constant: (pre-exponential, exponent numerator)
TABLE_ITEMS = {"k_A3": ("A_kps_A3", "E_kps_A3"), "k_B2": ("A_kps_B2", "E_kps_B2"),
               "k_C3": ("A_kps_C3", "E_kps_C3"), "K_CO": ("A_K_CO", "dH_K_CO"),
               "K_CO2": ("A_K_CO2", "dH_K_CO2"),
               "K_H2O_sqrtK_H2": ("A_K_H2O_over_sqrtK_H2", "dH_K_H2O_over_sqrtK_H2")}
# log10 K = a/T + b (Vanden Bussche and Froment 1996, p. 5, quoting Graaf et al. 1986): Kp3 in bar^-2, Kp2 [-]
EQUIL_VBF = {"Kp3": (3066.0, -10.592), "Kp2": (-2073.0, 2.029)}
P_STD_E2 = 1.013                  # bar, the paper's standard pressure (superscript o, Notation)
T0_PHI, P0_PHI = 298.15, 1.013e5  # K, Pa: the reference state of phi_v (Notation)


def from_table(printed):
    """Build the constants dictionary from the printed strings.

    Parameters
    ----------
    printed : pandas.DataFrame
        ``graaf-1988-printed.csv`` read with ``dtype=str`` (columns ``item`` and ``printed``).

    Returns
    -------
    dict
        Same keys and form as ``GRAAF1988``.
    """
    s = dict(zip(printed["item"], printed["printed"]))
    return {k: (float(s[a]), float(s[e])) for k, (a, e) in TABLE_ITEMS.items()}


def equilibrium_constants(T, eq=EQUIL_VBF, std="bar"):
    """Kp1 (bar^-2), Kp2 (-) and Kp3 (bar^-2) at ``T`` (K); Kp1 = Kp3/Kp2 (eq 26).

    ``std="bar"`` uses the correlation's value with fugacities in bar (reading E1); ``std="atm"`` divides Kp1 and
    Kp3 by 1.013^2 (reading E2, superscript o = 1.013 bar).
    """
    kp3 = 10.0 ** (eq["Kp3"][0] / T + eq["Kp3"][1])
    kp2 = 10.0 ** (eq["Kp2"][0] / T + eq["Kp2"][1])
    if std == "atm":
        kp3 = kp3 / P_STD_E2 ** 2
    elif std != "bar":
        raise ValueError(f"std must be 'bar' or 'atm', not {std!r}")
    return kp3 / kp2, kp2, kp3


def fugacities_ideal(y, p_bar):
    """Fugacities in bar from mole fractions, ``f = y p`` (reading F1, ideal gas)."""
    return np.asarray(y) * p_bar


@dataclass
class GraafKinetics:
    """Rate law of model A3B2C3 (eqs 43-45 with eqs 46-51).

    Parameters
    ----------
    par : dict
        ``{name: (A, E)}`` as ``GRAAF1988``.
    eq : dict
        ``{"Kp3": (a, b), "Kp2": (a, b)}`` for ``log10 K = a/T + b``.
    std : str
        ``"bar"`` (E1) or ``"atm"`` (E2) for Kp1 and Kp3.
    activity : float
        Catalyst activity, one factor on all three rates.
    """

    par: dict = field(default_factory=lambda: dict(GRAAF1988))
    eq: dict = field(default_factory=lambda: dict(EQUIL_VBF))
    std: str = "bar"
    activity: float = 1.0

    def constants(self, T):
        """The six constants at ``T`` (K), keys as ``par``."""
        return {k: a * np.exp(e / (R_GAS * T)) for k, (a, e) in self.par.items()}

    def equilibrium(self, T):
        """``(Kp1, Kp2, Kp3)`` at ``T`` (K)."""
        return equilibrium_constants(T, self.eq, self.std)

    def rates(self, f, T):
        """Rates ``(..., 3)`` r_A3, r_B2, r_C3 in mol/(s kg) from fugacities ``f (..., 5)`` in bar, f_H2 > 0.

        r_B2 > 0 makes CO and H2O (reaction B as written, CO2 + H2 -> CO + H2O). Works for complex ``f``.
        """
        c = self.constants(T)
        kp1, kp2, kp3 = self.equilibrium(T)
        f_co, f_co2, f_h2, f_m, f_w = np.moveaxis(np.asarray(f), -1, 0)
        sh = np.sqrt(f_h2)
        den = (1.0 + c["K_CO"] * f_co + c["K_CO2"] * f_co2) * (sh + c["K_H2O_sqrtK_H2"] * f_w)
        r_a = c["k_A3"] * c["K_CO"] * (f_co * f_h2 * sh - f_m / (sh * kp1)) / den
        r_b = c["k_B2"] * c["K_CO2"] * (f_co2 * f_h2 - f_w * f_co / kp2) / den
        r_c = c["k_C3"] * c["K_CO2"] * (f_co2 * f_h2 * sh - f_m * f_w / (f_h2 * sh * kp3)) / den
        return self.activity * np.stack([r_a, r_b, r_c], axis=-1)

    def species_rates(self, f, T):
        """Net production rates ``(..., 5)`` in mol/(s kg), species order ``SPECIES``."""
        return self.rates(f, T) @ NU.T

    def approach(self, f, T):
        """``(..., 3)``: Q_j/Kp_j of reactions A, B, C (1 at equilibrium; Q2/Kp2 > 1 means r_B2 < 0)."""
        kp1, kp2, kp3 = self.equilibrium(T)
        f_co, f_co2, f_h2, f_m, f_w = np.moveaxis(np.asarray(f), -1, 0)
        return np.stack([f_m / (f_co * f_h2 ** 2 * kp1), f_co * f_w / (f_co2 * f_h2 * kp2),
                         f_m * f_w / (f_co2 * f_h2 ** 3 * kp3)], axis=-1)

    def edited(self, key, A=None, E=None):
        """Copy with constant ``key`` changed (``A`` and/or ``E``; ``None`` keeps the value)."""
        a0, e0 = self.par[key]
        par = dict(self.par)
        par[key] = (a0 if A is None else A, e0 if E is None else E)
        return replace(self, par=par)


def _checked_newton(fun, x0, what, tol, maxfev=60, stagnation=False, damping="auto"):
    """``pymrm.newton`` with ``success`` checked and a backward-error check; raises on failure."""
    jac = NumJac(np.shape(x0))

    def g(x):
        return jac(fun, x)

    try:
        res = newton(g, x0, tol=tol, maxfev=maxfev, stagnation=stagnation, damping=damping)
    except NewtonBreakdown as e:
        raise RuntimeError(f"{what}: NewtonBreakdown: {e}") from e
    if not res.success:
        raise RuntimeError(f"{what}: newton did not converge: {res.message}")
    chk = residual_check(g, res.x, tol=1e-10)
    if not chk["ok"]:
        raise RuntimeError(f"{what}: backward error {chk['backward_error']:.1e}")
    return res.x, chk["backward_error"]


class SpinningBasket:
    """Steady perfectly mixed reactor of eqs 39-40: outlet = reactor composition.

    Unknowns are the extents ``z_j = W r_j / F_out`` (moles per mole of outlet), scaled by ``z_scale`` to order one.
    The outlet is ``y = (1 + 2 (z_A + z_C)) y_in + NU z`` and the residual ``z - (W/F_out) r(y p)``, with
    ``F_out/W = P0 (phi_v/W)/(R T0)`` (phi_v is the total outlet flow at 25 C and 1.013 bar, reading A5).
    Solutions are continued in ``ln(phi_v/W)`` from ``phi_start`` and cached.

    Parameters
    ----------
    kin : GraafKinetics
    y_in : array (5,)
        Feed mole fractions, order ``SPECIES``.
    T, p_bar : float
        Temperature (K) and pressure (bar).
    tol : float
        ``newton`` step tolerance on the scaled extents.
    stagnation : bool
        Passed to ``newton`` (the round-off companion solves use ``tol=1e-13`` with it).
    """

    def __init__(self, kin, y_in, T, p_bar, tol=1e-12, stagnation=False, z_scale=0.1, phi_start=8e-3,
                 step=0.25):
        self.kin, self.y_in, self.T, self.p = kin, np.asarray(y_in, float), float(T), float(p_bar)
        self.tol, self.stagnation, self.z_scale = tol, stagnation, z_scale
        self.phi_start, self.step = phi_start, step
        self.cache = {}
        self.worst_backward_error = 0.0
        self.n_solves = 0

    def outlet(self, z):
        """Outlet mole fractions from the extents."""
        return (1.0 + 2.0 * (z[..., 0] + z[..., 2]))[..., None] * self.y_in + z @ NU.T

    def residual(self, u, phi_w):
        """Scaled residual of the three extent balances at ``phi_w`` (m3 s^-1 kg^-1)."""
        z = u * self.z_scale
        w_over_f = R_GAS * T0_PHI / (P0_PHI * phi_w)
        return (z - w_over_f * self.kin.rates(self.outlet(z) * self.p, self.T)) / self.z_scale

    def _newton(self, u0, phi_w):
        u, be = _checked_newton(lambda u: self.residual(u, phi_w), u0, f"CSTR at phi_v/W = {phi_w:.4g}",
                                self.tol, stagnation=self.stagnation)
        self.worst_backward_error = max(self.worst_backward_error, be)
        self.n_solves += 1
        return u

    def solve(self, phi_w):
        """Scaled extents at ``phi_w``, by continuation in ln(phi_v/W) from the nearest cached solution."""
        lx = float(np.log(phi_w))
        key = round(lx, 12)
        if key in self.cache:
            return self.cache[key]
        if self.cache:
            x0 = min(self.cache, key=lambda k: abs(k - lx))
            u = self.cache[x0]
        else:
            x0 = float(np.log(self.phi_start))
            u = self._newton(np.zeros(3), self.phi_start)
            self.cache[round(x0, 12)] = u
        n = 1 + int(abs(lx - x0) / self.step)
        for x in np.linspace(x0, lx, n + 1)[1:]:
            u = self._newton(u, float(np.exp(x)))
        self.cache[key] = u
        return u

    def state(self, phi_w):
        """``(z, y, r)``: extents, outlet mole fractions and the three rates (mol/(s kg)) at ``phi_w``."""
        z = self.solve(phi_w) * self.z_scale
        y = self.outlet(z)
        return z, y, self.kin.rates(y * self.p, self.T)

    def q2(self, phi_w):
        """Q2 = f_CO f_H2O/(f_CO2 f_H2) of the outlet."""
        y = self.state(phi_w)[1]
        return y[0] * y[4] / (y[1] * y[2])

    def ratio(self, phi_w):
        """Q2/Kp2 of the outlet (the Fig. 3 ordinate)."""
        return self.q2(phi_w) / self.kin.equilibrium(self.T)[1]

    def peak_ratio(self, lo=1e-5, hi=6e-3, n_scan=60):
        """Maximum of Q2/Kp2 over ``[lo, hi]``: a scan of ``n_scan`` points in ln(phi), refined by bounded Brent.

        Returns ``dict(phi, value, interior, bracket)``; ``interior`` is False when the scan maximum is at an end
        (then the value is "at or beyond the end").
        """
        xs = np.linspace(np.log(lo), np.log(hi), n_scan)
        vals = np.array([self.ratio(float(np.exp(x))) for x in xs])
        i = int(np.argmax(vals))   # scan node only brackets the bounded maximisation below
        a, b = xs[max(i - 1, 0)], xs[min(i + 1, n_scan - 1)]
        res = minimize_scalar(lambda x: -self.ratio(float(np.exp(x))), bounds=(a, b), method="bounded",
                              options={"xatol": 1e-10})
        if not res.success:
            raise RuntimeError(f"peak: bounded maximisation failed: {res.message}")
        return {"phi": float(np.exp(res.x)), "value": float(-res.fun), "interior": 0 < i < n_scan - 1,
                "bracket": (float(np.exp(a)), float(np.exp(b))), "scan": vals}

    def matched_point(self, q2_target, phi_peak, hi=6e-2, n_scan=24):
        """phi_v/W on the high-flow branch (phi > phi_peak) where Q2 equals ``q2_target``, or None if no match.

        A root of ``Q2 - q2_target`` in ln(phi) by ``find_roots``; raises unless there is at most one root.
        """
        out = find_roots(lambda x: self.q2(float(np.exp(x))) - q2_target, float(np.log(phi_peak)),
                         float(np.log(hi)), n_scan=n_scan, xtol=1e-14)
        if out["failed"]:
            raise RuntimeError(f"matched point: {out['message']}")
        if len(out["roots"]) > 1:
            raise RuntimeError(f"matched point: {out['message']}")
        return float(np.exp(out["roots"][0])) if out["roots"] else None

    def crossing(self, phi_peak, level=1.0, hi=6e-2, n_scan=24):
        """phi_v/W on the high-flow branch where Q2/Kp2 = ``level`` (exactly one root, else raises)."""
        out = find_roots(lambda x: self.ratio(float(np.exp(x))) - level, float(np.log(phi_peak)),
                         float(np.log(hi)), n_scan=n_scan, xtol=1e-14)
        if len(out["roots"]) != 1 or out["failed"]:
            raise RuntimeError(f"crossing: {out['message']}")
        return float(np.exp(out["roots"][0]))


def equilibrium_composition(y_in, T, p_bar, kin, guess=(0.05, 0.01), tol=1e-13):
    """Equilibrium of reactions A and B (hence C, eq 26) for a feed, ideal gas.

    ``y_in`` are mole fractions of the whole feed; what they leave to 1 is an inert. Unknowns are the extents ``x_A``
    (methanol) and ``x_B`` (shift as written) per mole of feed; the residuals
    are ``ln(Q1/Kp1)`` and ``ln(Q2/Kp2)``. Solved with ``pymrm.newton`` (NumJac on the 2 unknowns).

    Returns
    -------
    (y, x)
        Equilibrium mole fractions of the five species (order ``SPECIES``), normalised without any inert, and the two
        extents (right with an inert). When ``y_in`` sums to less than 1 the mole fractions including the inert are
        ``(y_in + NU[:, :2] @ x) / (1 - 2 x_A)``.
    """
    y_in = np.asarray(y_in, float)
    kp1, kp2, _ = kin.equilibrium(T)
    nu2 = NU[:, :2]

    def fun(x):
        n = y_in + nu2 @ x
        nt = 1.0 - 2.0 * x[0]
        return np.array([np.log(n[3] * nt ** 2 / (n[0] * n[2] ** 2 * p_bar ** 2) / kp1),
                         np.log(n[0] * n[4] / (n[1] * n[2]) / kp2)])

    x, _ = _checked_newton(fun, np.asarray(guess, float), "equilibrium", tol, maxfev=80, stagnation=True,
                           damping="monotone")
    n = y_in + nu2 @ x
    return n / n.sum(), x

"""Numaguchi and Kikuchi (1988) steam reforming: rate law, pellet and bed for page C2.2.

Conventions: pressures in bar, temperatures in K, rates in kmol/(m3 of catalyst bed h), species order
CH4, H2O, H2, CO, CO2. Every function works on batches: ``m`` beds or pellets are solved together.

- :class:`ReformingLaw`, :class:`XuFromentLaw`: rates at the local gas composition.
- :class:`FVPellet`: Eq. 6 of the paper by finite volumes with pymrm (the page's pellet).
- :class:`ChebPellet`: the same equation by Chebyshev collocation in NumPy (second route).
- :func:`march`: Eqs. 1 and 2 over the length fraction, ``scipy.integrate.solve_ivp``.
- ``study_*``: the results of the page as functions of one :class:`Config`, so that a break row is a call
  with one argument changed.
"""

import itertools
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize_scalar

from pymrm import NumJac, compute_boundary_values, construct_div, construct_grad, newton
from pymrm.checks import check_jacobian, find_roots, observed_orders

R = 8.314462618  # J/(mol K)
SPECIES = ("CH4", "H2O", "H2", "CO", "CO2")
MOLAR = np.array([16.043, 18.015, 2.016, 28.010, 44.010])  # g/mol
RF = np.array([-1.0, -1.0, 3.0, 1.0, 0.0])  # CH4 + H2O = CO + 3 H2 (Eq. 9)
SF = np.array([0.0, -1.0, 1.0, -1.0, 1.0])  # CO + H2O = CO2 + H2 (Eq. 10)
R_PELLET = 3 * (0.0079375 * 0.00635) / (2 * (0.0079375 + 0.00635))  # m, sphere with the V/S of a 5/8 x 1/4 inch cylinder
DENSITY_RATIO = 0.6  # CHOSEN: rho_p/rho_a, packed bed over pellet; used only with a conductivity or a film
VOLUMES = np.array([25.14, 13.1, 6.12, 18.0, 26.9])  # diffusion volumes of Fuller et al., cm3/mol
EQUAL = np.ones(5)
KNUDSEN = np.sqrt(MOLAR[0] / MOLAR)  # D_j/D_CH4 in the Knudsen regime
SETS = (("equal_m0.5", 0.5, EQUAL), ("knudsen_m0.5", 0.5, KNUDSEN), ("equal_m1.75", 1.75, EQUAL))

# Table 1 (p. 2296): P bar, S/C, SVo 1/h, T_in K, T_out K, CH4 wet %, CO2 wet %
RUNS = np.array([[1.2, 4.50, 5430, 674, 1118, 5.84, 1.10],
                 [5.9, 1.44, 4282, 726, 1132, 3.70, 3.21],
                 [18.2, 3.04, 5791, 714, 1098, 4.24, 6.09],
                 [25.5, 3.05, 5838, 718, 1058, 7.43, 6.20],
                 [5.9, 1.61, 3465, 746, 1160, 1.78, 2.60]])
HALF_UNITS = np.array([0.05, 0.005, 0.5, 0.005, 0.005])  # of P, S/C, T_out, CH4, CO2 as printed


@dataclass(frozen=True)
class Config:
    """Printed constants and page choices; a break row or a competing reading changes one field."""

    kR0: float = 9.286e8  # Table 2, kmol/(m3 h bar^0.404)
    ER: float = 106870.0  # Table 2, J/mol
    kS0: float = 8.688e5  # Table 2, kmol/(m3 h bar)
    ES: float = 54531.0  # Table 2, J/mol
    dR: float = 0.596  # Table 2, delta_R
    dR_NN: float = 0.596  # CHOSEN: the exponent of the apparent law
    swap_fig6: bool = False
    fig6_weight: str = "k"  # CHOSEN: "k" (equal absolute error) or "none"
    K_source: str = "nist"  # CHOSEN: "nist" or "c21" (correlations of page C2.1)
    full_eq: bool = False  # P(eq) at full equilibrium of the local gas instead of the local quotient
    VN: float = 22.414  # CHOSEN: m3(N.T.P.)/kmol at 0 C, 1 atm
    d_tube: float = 0.06  # m (p. 2299)
    q_in: float = 84000.0  # kJ/(m2 h) (p. 2299)
    q_out: float = 250000.0  # kJ/(m2 h) (p. 2299)
    eta: float = 0.054  # FITTED constant effectiveness factor
    eta_S_ratio: float = 1.0  # CHOSEN: eta_S/eta_R
    fig11_eta_one: bool = False
    design_pellet: float = 0.0  # Lam (1/h) of a pellet used for the design curves; 0: constant eta
    excess_reading: str = "fraction"  # CHOSEN: "fraction" or "held" flux beyond the outlet
    feed_H2: float = 0.0  # H2/CH4 in the feed of Table 1
    table1: str = "wet"  # "wet", "dry", or "swapped" columns
    T_shift: float = 0.0  # K, added to the outlet temperatures of Table 1
    pellet_ED: float = -1.0  # kJ/mol: Arrhenius diffusivity instead of T^m when >= 0
    nu: int = 2  # pellet geometry: 2 sphere, 0 slab
    lam_factor: float = 1.0  # factor on Lam; 9 gives a slab the volume to surface ratio of the sphere
    surface: str = "face"  # surface flux: "face" or "onesided"
    tol: float = 1e-10  # relative tolerance of a bed with constant factors; a bed with pellets uses 1e3 times it, at most 1e-5
    richardson: bool = True
    n_bed: int = 40  # radial cells of the coarser grid in a bed
    run1_kS: float = 1.0  # factor on k_S0 in run 1
    run1_SV: float = 1.0  # factor on SVo of run 1
    pellet_cond: float = 0.0  # W/(m K), conductivity of the pellet; 0: isothermal
    pellet_film: float = 0.0  # W/(m2 K), heat film around the pellet; 0: no film; needs a conductivity
    mix_D: str = ""  # "wilke": the diffusivity follows the bulk composition; "mass": the same without diffusion volumes
    var_cond: float = 0.3  # CHOSEN: W/(m K), the conductivity of study_variants
    var_film: float = 500.0  # CHOSEN: W/(m2 K), the film of study_variants
    fig3_scale: float = 1.0  # factor on the estimates read from Fig. 3
    fig7_scale: float = 1.0  # factor on the values read from Fig. 7 (approach temperature and extra volume)
    data_SV: float = 1.0  # synthetic Table 1: factor on SVo, outlets from Table 2 times eta
    radau_route: float = 1.0  # factor on the rate in the Radau route only
    xf_lams: tuple = (100.0, 25.0)
    xf_intrinsic: float = 0.0  # Lam of the "intrinsic" comparison; 0 is no pellet


C0 = Config()


# ---------------------------------------------------------------- thermochemistry
class Thermo:
    """Shomate properties (rows of page D3.8) and equilibrium constants; standard state 1 bar.

    A temperature takes the first row whose ``T_max`` is not below it.
    """

    def __init__(self, shomate):
        self.rows = []
        for s in SPECIES:
            t = shomate[shomate.species == s].sort_values("T_max_K")
            self.rows.append((t.T_max_K.to_numpy(float), t[list("ABCDEFG")].to_numpy(float)))

    def _coef(self, T):
        T = np.asarray(T, float)
        c = [ab[np.minimum(np.searchsorted(tm, T, side="left"), len(tm) - 1)] for tm, ab in self.rows]
        return np.stack(c, axis=-2), (T / 1000)[..., None]

    def h(self, T):
        """Enthalpies, J/mol, shape ``T.shape + (5,)``."""
        c, t = self._coef(T)
        a, b, d, e, f, g = (c[..., i] for i in range(6))
        return 1e3 * (a * t + b * t**2 / 2 + d * t**3 / 3 + e * t**4 / 4 - f / t + g)

    def s(self, T):
        """Entropies at 1 bar, J/(mol K)."""
        c, t = self._coef(T)
        a, b, d, e, f, g = (c[..., i] for i in (0, 1, 2, 3, 4, 6))
        return a * np.log(t) + b * t + d * t**2 / 2 + e * t**3 / 3 - f / (2 * t**2) + g

    def cp(self, T):
        """Heat capacities, J/(mol K)."""
        c, t = self._coef(T)
        a, b, d, e, f = (c[..., i] for i in range(5))
        return a + b * t + d * t**2 + e * t**3 + f / t**2

    def lnK(self, nu, T):
        """ln of the equilibrium constant of the reaction with stoichiometry ``nu``."""
        T = np.asarray(T, float)
        return -((self.h(T) - T[..., None] * self.s(T)) @ nu) / (R * T)

    def K(self, T, source="nist"):
        """K_1 (bar2) and K_2 at ``T``."""
        T = np.asarray(T, float)
        if source == "c21":  # correlations quoted by page C2.1
            return np.exp(30.114 - 26830 / T), np.exp(4400 / T - 4.036)
        u, inv = np.unique(T, return_inverse=True)  # beds with one imposed temperature share their constants
        g = -(self.h(u) - u[:, None] * self.s(u)) / (R * u[:, None])
        return np.exp(g @ RF)[inv].reshape(T.shape), np.exp(g @ SF)[inv].reshape(T.shape)

    def T_eq(self, lnQ):
        """Temperature at which K_1 equals exp(lnQ), by Newton in 1/T; raises when it does not converge."""
        lnQ = np.asarray(lnQ, float)
        T = np.full(lnQ.shape, 1000.0)
        for _ in range(60):
            step = (self.lnK(RF, T) - lnQ) * R * T**2 / (self.h(T) @ RF)
            T = np.clip(T - np.clip(step, -200, 200), 300, 4000)
            if np.nanmax(np.abs(step)) < 1e-10:
                return T
        raise RuntimeError("equilibrium temperature did not converge")


def composition(x, y, sc, P, h2=0.0):
    """Moles per mole of CH4 fed and partial pressures from the extents x (CH4 converted), y (CO2 formed)."""
    x, y, sc, P = np.broadcast_arrays(*(np.asarray(v, float) for v in (x, y, sc, P)))
    n = np.stack([1 - x, sc - x - y, h2 + 3 * x + y, x - y, y], axis=-1)
    return n, P[..., None] * n / n.sum(-1, keepdims=True)


def _col(v, extra):
    v = np.asarray(v, float)
    return v[..., None] if (extra and v.ndim) else v


class ReformingLaw:
    """Eqs. 13 and 14 with alpha = 0 and delta_S = 0. Constants may be arrays, one entry per bed.

    ``at(T)`` returns ``rate(p)``, which gives CH4 consumed and CO2 formed; ``p`` has the species on the last axis.
    """

    def __init__(self, thermo, kR0, ER, kS0, ES, dR, K_source="nist", eq=None):
        self.th, self.k, self.dR, self.K_source, self.eq = thermo, (kR0, ER, kS0, ES), dR, K_source, eq
        self.reverse = 1.0  # factor on the reverse term of reforming; 0 removes it

    def constants(self, T, extra=False):
        a, b, c, d = (_col(v, extra) for v in self.k)
        T = _col(T, extra)
        return a * np.exp(-b / (R * T)), c * np.exp(-d / (R * T))

    def at(self, T, extra=False):
        kR, kS = self.constants(T, extra)
        dR = _col(self.dR, extra)
        if self.eq is not None:  # equilibrium pressures of the fully equilibrated local gas
            pa, pb = self.eq(T)
            return lambda p: (kR * (p[..., 0] - pa) / p[..., 1]**dR, kS * (p[..., 3] - pb))
        K1, K2 = (_col(v, extra) for v in self.th.K(T, self.K_source))
        return lambda p: (kR * (p[..., 0] - self.reverse * p[..., 3] * p[..., 2]**3 / (K1 * p[..., 1])) / p[..., 1]**dR,
                          kS * (p[..., 3] - p[..., 4] * p[..., 2] / (K2 * p[..., 1])))


class XuFromentLaw:
    """Xu and Froment (1989), Eqs. 3, constants of page C2.1; ``scale`` converts kmol/(kg h) to a bed volume."""

    def __init__(self, thermo, par, scale=1.0):
        self.th, self.scale = thermo, scale
        self.A = dict(zip(par.symbol, par.A.astype(float)))
        self.E = dict(zip(par.symbol, 1e3 * par.E_or_dH_kJ_per_mol.astype(float)))

    def at(self, T, extra=False):
        k = {s: _col(self.A[s] * np.exp(-self.E[s] / (R * np.asarray(T, float))), extra) for s in self.A}
        K1, K2 = (_col(v, extra) for v in self.th.K(T))

        def rate(p):
            a, w, h, c, d = (p[..., i] for i in range(5))
            den = (1 + k["K_CO"] * c + k["K_H2"] * h + k["K_CH4"] * a + k["K_H2O"] * w / h)**2 / self.scale
            r1 = k["k1"] / h**2.5 * (a * w - h**3 * c / K1) / den
            r2 = k["k2"] / h * (c * w - h * d / K2) / den
            r3 = k["k3"] / h**3.5 * (a * w**2 - h**4 * d / (K1 * K2)) / den
            return r1 + r3, r2 + r3
        return rate


class FirstOrderLaw:
    """Irreversible first order in CH4, for the closed form of the sphere."""

    def __init__(self, k):
        self.k = k

    def at(self, T, extra=False):
        return lambda p: (self.k * p[..., 0], 0.0 * p[..., 0])


# ---------------------------------------------------------------- the pellet, Eq. 6
def _others(u, pb, g):
    """All five pressures from the fields (CH4, CO2) by the flux relations of two reactions."""
    a, v = u[..., 0] - pb[:, None, 0], g[:, None, 4] * (u[..., 1] - pb[:, None, 4])
    return np.stack([u[..., 0], pb[:, None, 1] + (a - v) / g[:, None, 1], pb[:, None, 2] + (v - 3 * a) / g[:, None, 2],
                     pb[:, None, 3] - (a + v) / g[:, None, 3], u[..., 1]], axis=-1)


class FVPellet:
    """``m`` isothermal pellets in one Newton solve; state (pellet, radial cell, field), fields P_CH4, P_CO2 (bar).

    In rho = r/R_p with one group Lam = D_CH4 (rho_p/rho_a)/R_p^2 (1/h):
    g_j (1/rho^2) d/drho(rho^2 dP_j/drho) = -(production of j)/(c Lam), c = 100/(R T) kmol/(m3 bar).
    The grid is graded to the surface, depth = expm1(6 s)/expm1(6).
    """

    def __init__(self, n, m, nu=2, surface="face"):
        self.shape, self.nu, self.surface = (m, n, 2), nu, surface
        s = np.linspace(0, 1, n + 1)
        self.r_f = 1 - (np.expm1(6 * s) / np.expm1(6))[::-1]
        self.r_f[0], self.r_f[-1] = 0.0, 1.0
        self.r_c = 0.5 * (self.r_f[1:] + self.r_f[:-1])
        # centre: outward normal is -rho, dP/drho = 0; surface: P = P_bulk (d = 1, scaled by P_bulk below)
        self.bc = ({"a": 1.0, "b": 0.0, "d": 0.0}, {"a": 0.0, "b": 1.0, "d": 1.0})
        grad, grad_b = construct_grad(self.shape, self.r_f, self.r_c, self.bc, axis=1)
        div = construct_div(self.shape, self.r_f, nu=nu, axis=1)  # nu = 2 is a sphere
        self.lap = div @ grad
        self.lap_b = np.asarray((div @ grad_b).todense()).reshape(self.shape)
        self.w = np.diff(self.r_f**(nu + 1))  # volume fraction of each shell
        self.numjac = NumJac(self.shape)  # couples the two fields of one cell
        self.U, self.nit = None, 0

    def rates(self, pb, T, c, g, law):
        """Function of the two fields that gives the two local rates; the pellet is isothermal."""
        rate = law.at(T, extra=True)
        return lambda U: rate(_others(U, pb, g))

    def system(self, pb, T, Lam, g, law):
        """The function for :func:`pymrm.newton` and the source of the two fields."""
        c = 100.0 / (R * T) * Lam
        rate = self.rates(pb, T, c, g, law)
        inv = 1 / (c[:, None] * g[:, [0, 4]])

        def source(U):
            r1, r2 = rate(U)
            return np.stack([-r1 * inv[:, None, 0], r2 * inv[:, None, 1]], axis=-1)
        b = (self.lap_b * pb[:, None, [0, 4]]).ravel()

        def fun(u):
            with np.errstate(invalid="raise", divide="raise"):  # newton shortens a step that leaves p > 0
                q, J = self.numjac(source, u.reshape(self.shape))
            return self.lap @ np.ravel(u) + b + np.ravel(q), self.lap + J
        return fun, source, c

    def solve(self, pb, T, Lam, g, law, damping="auto"):
        """CH4 consumed and CO2 formed per bed volume, one value per pellet."""
        fun, source, c = self.system(pb, T, Lam, g, law)
        U0 = np.broadcast_to(pb[:, None, [0, 4]], self.shape) if self.U is None else self.U
        res = newton(fun, U0.ravel().copy(), tol=1e-11, maxfev=80, stagnation=True, damping=damping)
        if not res.success:
            raise RuntimeError(f"pellet: {res.message}")
        self.U, self.nit = np.asarray(res.x).reshape(self.shape), res.nit
        if self.surface == "onesided":  # defect: gradient from the last cell centre to the surface
            grad = (pb[:, [0, 4]] - self.U[:, -1]) / (1 - self.r_c[-1])
            f = (self.nu + 1) * c[:, None] * g[:, [0, 4]] * grad
        else:  # volume average of the source, equal to the face flux of the scheme
            f = -np.einsum("mnf,n->mf", source(self.U), self.w) * c[:, None] * g[:, [0, 4]]
        return f[:, 0], -f[:, 1]

    def face_flux(self, pb, T, Lam, g):
        """The same two rates from the surface gradient, Eq. 8 of the paper."""
        out = []
        for k, j in enumerate((0, 4)):
            bc = (self.bc[0], {"a": 0.0, "b": 1.0, "d": pb[:, None, j]})
            dp = compute_boundary_values(self.U[..., k], self.r_f, self.r_c, bc, axis=1)[3]
            out.append((self.nu + 1) * 100 / (R * T) * Lam * g[:, j] * np.ravel(dp))
        return out[0], -out[1]


class ChebPellet:
    """The sphere by Chebyshev collocation on even functions, dense Newton (no pymrm)."""

    def __init__(self, n, m):
        q = 2 * n + 1
        x = np.cos(np.pi * np.arange(q + 1) / q)
        c = np.r_[2.0, np.ones(q - 1), 2.0] * (-1.0)**np.arange(q + 1)
        D = np.outer(c, 1 / c) / (x[:, None] - x[None, :] + np.eye(q + 1))
        D -= np.diag(D.sum(1))
        h, D2 = n + 1, D @ D
        fold = lambda A: A[:h, :h] + A[:h, ::-1][:, :h]  # noqa: E731  (even functions)
        self.d1 = fold(D)
        self.lap = fold(D2) + (2 / x[:h])[:, None] * self.d1
        self.x, self.h, self.m, self.U = x[:h], h, m, None

    def solve(self, pb, T, Lam, g, law, damping=None):
        """As :meth:`FVPellet.solve`."""
        h, c = self.h, 100.0 / (R * T) * Lam
        rate, ii = law.at(T, extra=True), np.arange(h)
        s = np.stack([-1 / (c * g[:, 0]), 1 / (c * g[:, 4])], axis=-1)[:, None, :]
        src = lambda U: np.stack(rate(_others(U, pb, g)), axis=-1) * s  # noqa: E731
        U = np.repeat(pb[:, None, [0, 4]], h, axis=1) if self.U is None else self.U.copy()
        U[:, 0] = pb[:, [0, 4]]
        for _ in range(80):
            f0 = src(U)
            F = np.einsum("ij,mjf->mif", self.lap, U) + f0
            J = np.zeros((self.m, 2 * h, 2 * h))
            J[:, :h, :h] = J[:, h:, h:] = self.lap
            for k in (0, 1):
                V = U.copy()
                V[..., k] += 1e-7
                d = (src(V) - f0) / 1e-7
                J[:, ii, k * h + ii] += d[..., 0]
                J[:, h + ii, k * h + ii] += d[..., 1]
            for i in (0, h):  # surface value imposed
                J[:, i] = 0.0
                J[:, i, i] = 1.0
            F[:, 0] = 0.0
            dU = np.linalg.solve(J, -np.concatenate([F[..., 0], F[..., 1]], axis=1)[..., None])[..., 0]
            dU = np.stack([dU[:, :h], dU[:, h:]], axis=-1)
            lam = np.ones((self.m, 1, 1))
            for _ in range(12):
                p = _others(U + lam * dU, pb, g)[..., :3]
                bad = (p < 0.05 * np.minimum(_others(U, pb, g)[..., :3], pb[:, None, :1])).any((1, 2))
                if not bad.any():
                    break
                lam[bad] /= 2
            U = U + lam * dU
            if np.abs(dU).max() < 1e-10:
                self.U = U
                f = 3 * c[:, None] * np.einsum("j,mjf->mf", self.d1[0], U) * g[:, [0, 4]]
                return f[:, 0], -f[:, 1]
        raise RuntimeError("collocation pellet did not converge")


def mixture_factor(p, volumes=True):
    """Diffusivity of CH4 in the gas ``p`` over that in steam: Wilke's rule with binary values after Fuller et al."""
    d = np.sqrt(1 / MOLAR[0] + 1 / MOLAR)
    if volumes:
        d = d / (VOLUMES[0]**(1 / 3) + VOLUMES**(1 / 3))**2
    return p[:, 1:].sum(1) / (p[:, 1:] * (d[1] / d[1:])).sum(1)


class WarmPellet(FVPellet):
    """:class:`FVPellet` with conduction, a heat film, or a diffusivity that follows the bulk composition.

    With a constant conductivity, and heats of reaction at the surface temperature, the two balances leave one relation:
    T = T_s + (c Lam/k_b) [dH_RF (P_CH4 - P_CH4,s) - dH_SF g_CO2 (P_CO2 - P_CO2,s)], k_b = conductivity (rho_p/rho_a)/R_p^2.
    The film gives T_s from the heat that the pellet takes up; it has no resistance to mass transfer, and the
    diffusivity is taken at the gas temperature.
    """

    def __init__(self, n, m, c):
        super().__init__(n, m, c.nu, c.surface)
        self.cond, self.film, self.mix, self.dT = c.pellet_cond, c.pellet_film, c.mix_D, np.zeros(m)

    def rates(self, pb, T, c, g, law):
        """As :meth:`FVPellet.rates`, at the local temperature of the pellet."""
        if not self.cond:
            return super().rates(pb, T, c, g, law)
        h = law.th.h(T)  # kJ/kmol
        beta = c / (3.6 * self.cond * DENSITY_RATIO / R_PELLET**2)  # 3.6: W to kJ/h
        b1, b2 = (beta * (h @ RF))[:, None], (beta * (h @ SF) * g[:, 4])[:, None]

        def rate(U):
            t = T[:, None] + b1 * (U[..., 0] - pb[:, None, 0]) - b2 * (U[..., 1] - pb[:, None, 4])
            return law.at(t)(_others(U, pb, g))
        return rate

    def solve(self, pb, T, Lam, g, law, damping="auto"):
        """As :meth:`FVPellet.solve`; with a film the surface temperature is iterated."""
        if self.mix:
            Lam = Lam * mixture_factor(pb, self.mix == "wilke")
        if not self.film:
            return super().solve(pb, T, Lam, g, law, damping)
        h, area = law.th.h(T), 3.6 * self.film * DENSITY_RATIO * 3 / R_PELLET  # kJ/(m3 bed h K)
        for _ in range(60):
            r = super().solve(pb, T + self.dT, Lam, g, law, damping)
            new = -(r[0] * (h @ RF) + r[1] * (h @ SF)) / area
            gap, self.dT = np.abs(new - self.dT).max(), new
            if gap < 1e-5:
                return r
        raise RuntimeError("the surface temperature of the pellet did not converge")


@lru_cache(maxsize=64)
def _fv(n, m, nu, surface):
    return FVPellet(n, m, nu, surface)


def pellet(n, m, nu=2, surface="face"):
    """An :class:`FVPellet` without a stored solution (its operators are assembled once)."""
    p = _fv(n, m, nu, surface)
    p.U = None
    return p


def bed_pellet(c, n, m):
    """The pellet that configuration ``c`` asks for."""
    return WarmPellet(n, m, c) if c.pellet_cond or c.mix_D else pellet(n, m, c.nu, c.surface)


# ---------------------------------------------------------------- the bed, Eqs. 1 and 2
class Bed:
    """Result of :func:`march`: extents and temperature of ``m`` beds over the length fraction."""

    def __init__(self, sol, m, ns, P, sc, th, Tz):
        self.sol, self.m, self.ns, self.P, self.sc, self.th, self.Tz = sol, m, ns, P, sc, th, Tz

    def at(self, z):
        """x, y and T at ``z``; each of shape (m,) or (m, len(z))."""
        u = self.sol.sol(z).reshape((self.m, self.ns) + np.shape(z))
        T = u[:, 2] if self.ns == 3 else self.Tz(z)
        return u[:, 0], u[:, 1], T

    def ch4(self, z=1.0):
        """CH4, wet mole %."""
        x = self.at(z)[0]
        sc = self.sc.reshape((-1,) + (1,) * (x.ndim - 1))
        return 100 * (1 - x) / (1 + sc + 2 * x)

    def outlet(self):
        """CH4 and CO2 at the outlet, wet mole %."""
        x, y, _ = self.at(1.0)
        n = 1 + self.sc + 2 * x
        return np.stack([100 * (1 - x) / n, 100 * y / n], axis=-1)

    def approach(self):
        """Approach temperature of the reforming reaction at the outlet, K."""
        x, y, T = self.at(1.0)
        p = composition(x, y, self.sc, self.P)[1]
        if (p[:, :4] <= 0).any():
            raise RuntimeError("no approach temperature: a pressure is not positive")
        return T - self.th.T_eq(np.log(p[:, 3] * p[:, 2]**3 / (p[:, 0] * p[:, 1])))


def march(c, th, law, P=2.0, sc=4.5, sv=5000.0, Tin=823.0, eta=1.0, eta_S=None, Lam=None, g=EQUAL, Tz=None,
          pel=None, method="LSODA", rtol=None, atol=None, span=(0.0, 1.0), start=None):
    """Integrate ``m`` beds together over the length fraction z (isobaric).

    ``eta``, ``eta_S`` are constant factors on the two rates. ``Lam(T)`` (1/h) switches to the pellet
    equation, solved by ``pel``. ``Tz(z)`` imposes the temperature; otherwise the printed heat flux drives the heat balance.
    """
    if rtol is None:
        rtol = c.tol if Lam is None else min(1e3 * c.tol, 1e-5)
    atol = 1e-2 * rtol if atol is None else atol
    arr = [np.atleast_1d(np.asarray(v, float)) for v in (P, sc, sv, Tin, eta, eta if eta_S is None else eta_S)]
    m = max([a.size for a in arr] + [np.size(k) for k in getattr(law, "k", (0,))] + [pel.shape[0] if isinstance(
        pel, FVPellet) else getattr(pel, "m", 1)] + [Tz(0.0).size if Tz else 1])
    P, sc, sv, Tin, eR, eS = (np.broadcast_to(a, (m,)).copy() for a in arr)
    g = np.broadcast_to(np.asarray(g, float), (m, 5))
    F = sv / c.VN / (1 + sc)  # kmol CH4 per m3 of bed and hour
    ns = 2 if Tz else 3

    def rhs(z, u):
        u = u.reshape(m, ns)
        n, p = composition(u[:, 0], u[:, 1], sc, P)
        T = Tz(z) if Tz else u[:, 2]
        if Lam is None:
            r1, r2 = law.at(T)(p)
            r1, r2 = r1 * eR, r2 * eS
        else:
            r1, r2 = pel.solve(p, T, Lam(T), g, law)
        dx, dy = r1 / F, r2 / F
        if Tz:
            return np.stack([dx, dy], axis=1).ravel()
        h, q = th.h(T), c.q_in + (c.q_out - c.q_in) * min(z, 1.0)
        dT = (4 / c.d_tube * q / F - dx * (h @ RF) - dy * (h @ SF)) / np.einsum("ij,ij->i", n, th.cp(T))
        return np.stack([dx, dy, dT], axis=1).ravel()
    if start is None:
        start = np.stack([np.zeros(m), np.zeros(m), Tin][:ns], axis=1).ravel()
    if method == "LSODA":  # each bed couples only its own two or three unknowns
        kw = dict(lband=ns - 1, uband=ns - 1)
    else:
        kw = dict(jac_sparsity=np.kron(np.eye(m), np.ones((ns, ns))))
    s = solve_ivp(rhs, span, start, method=method, rtol=rtol, atol=atol, dense_output=True, **kw)
    if not s.success:
        raise RuntimeError(f"bed: {s.message}")
    return Bed(s, m, ns, P, sc, th, Tz)


def diffusivity(L, m=0.5, E=0.0):
    """Lam(T) = L (T/1000)^m exp(-(E/R)(1/T - 1/1000)), 1/h, E in kJ/mol; arrays give one entry per pellet."""
    L, m, E = (np.asarray(v, float) for v in (L, m, E))
    return lambda T: L * (T / 1000)**m * np.exp(-1e3 * E / R * (1 / T - 1e-3))


# ---------------------------------------------------------------- the studies
class Case:
    """The configuration with its laws and data; the studies of the page are functions of a case."""

    def __init__(self, c, data):
        self.c, self.d, self.th = c, data, data["thermo"]
        self.yy = self._law(c.kR0, c.ER, c.kS0, c.ES, c.dR)
        a, b = ("SF", "RF") if c.swap_fig6 else ("RF", "SF")
        self.nn_k = (*self._fit(a), *self._fit(b))
        self.nn = self._law(*self.nn_k, c.dR_NN)

    def _law(self, *k):
        return ReformingLaw(self.th, *k, self.c.K_source)

    def _fit(self, s):
        """k0 and E (J/mol) of one curve of Fig. 6: least squares of ln k in 1/T (CHOSEN weights)."""
        d = self.d["fig6"][self.d["fig6"].series == s]
        w = d.k.to_numpy() if self.c.fig6_weight == "k" else None
        p = np.polyfit(1 / d.T_K.to_numpy(), np.log(d.k.to_numpy()), 1, w=w)
        return float(np.exp(p[1])), float(-p[0] * R)

    def with_eq(self, sc, P):
        """The two laws, with P(eq) at full equilibrium when that reading is asked for."""
        if not self.c.full_eq:
            return self.yy, self.nn
        eq = full_equilibrium(self.th, sc, P)
        return (ReformingLaw(self.th, *self.yy.k, self.yy.dR, eq=eq),
                ReformingLaw(self.th, *self.nn.k, self.nn.dR, eq=eq))

    def fig(self, name, s=None):
        d = self.d[name]
        return (d if s is None else d[d.series == s]).iloc[:, 1:].to_numpy(float)

    def bed(self, law, **kw):
        return march(self.c, self.th, law, **kw)

    def pellet_beds(self, L, m=0.5, E=0.0, g=EQUAL, law=None, take=lambda b: b.ch4(), n=None, rtol=None,
                    **kw):
        """Beds with the pellet equation solved at every position; ``take(bed)`` is Richardson-extrapolated from n and 2n cells."""
        c = self.c
        if c.pellet_ED >= 0:
            m, E = 0.0, c.pellet_ED
        L = np.atleast_1d(np.asarray(L, float)) * c.lam_factor
        M = np.broadcast(L, m, E, np.empty(np.shape(g)[:-1] or 1)).size
        n = n or c.n_bed
        q = [take(self.bed(law or self.yy, Lam=diffusivity(L, m, E), g=g, pel=bed_pellet(c, k, M),
                           rtol=rtol, **kw)) for k in ((n, 2 * n) if c.richardson else (n,))]
        return q[1] + (q[1] - q[0]) / 3 if c.richardson else q[0]


def full_equilibrium(th, sc, P):
    """Pressures of CH4 and CO of the fully equilibrated gas, as a function of T, one spline per bed."""
    sc, P = np.broadcast_arrays(np.atleast_1d(sc).astype(float), np.atleast_1d(P).astype(float))
    keys = sorted(set(zip(sc, P)))
    T = np.linspace(450, 2600, 431)
    tab = {}
    for s, p in keys:
        K1, K2 = th.K(T)
        lo, hi = np.full(T.shape, 1e-13), np.full(T.shape, min(1.0, s) - 1e-13)
        for _ in range(60):  # bisection in x; y from the shift equilibrium in closed form
            x = 0.5 * (lo + hi)
            a, b, e = 1 - K2, 3 * x + K2 * s, -K2 * x * (s - x)  # a y^2 + b y + e = 0
            y = -2 * e / (b + np.sqrt(b * b - 4 * a * e))
            q = composition(x, y, s, p)[1]
            low = q[:, 3] * q[:, 2]**3 < K1 * q[:, 0] * q[:, 1]
            lo, hi = np.where(low, x, lo), np.where(low, hi, x)
        tab[s, p] = CubicSpline(T, q[:, [0, 3]])
    idx = [keys.index(k) for k in zip(sc, P)]

    def eq(t):
        v = np.stack([tab[k](np.asarray(t)) for k in keys])  # (key, bed, 2)
        return v[idx, np.arange(len(idx)), 0], v[idx, np.arange(len(idx)), 1]
    return eq


def rms(a, b=0.0, axis=None):
    """Root mean square difference."""
    return np.sqrt(np.mean((np.asarray(a) - np.asarray(b))**2, axis=axis))


def one_root(f, lo, hi, what, n_scan=64):
    """The single root of ``f`` on [lo, hi]; raises unless the scan finds exactly one sign change."""
    r = find_roots(f, lo, hi, n_scan=n_scan)
    if len(r["roots"]) != 1 or r["failed"]:
        raise RuntimeError(f"{what}: {r['message']} {r['roots']}")
    return float(r["roots"][0])


def one_minimum(f, lo, hi, what, n=81):
    """Bounded minimum of ``f``, after a scan that must show one sign change of the differences."""
    x = np.linspace(lo, hi, n)
    d = np.sign(np.diff([f(v) for v in x]))
    if d[0] > 0 or d[-1] < 0 or np.count_nonzero(np.diff(d)) != 1:
        raise RuntimeError(f"{what}: no single interior minimum")
    r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-7))
    return float(r.x), float(r.fun)


# R1 ------------------------------------------------------------------------------------------------
def study_law(k):
    """Table 2 against Fig. 5, the fit of Fig. 6, equilibrium constants and the printed 13.5."""
    c, th, o = k.c, k.th, {}
    for T in (723.0, 1000.0, 1173.0):
        a, b = k.yy.constants(T)
        o[f"kR_{T:.0f}K"], o[f"kS_{T:.0f}K"] = float(a), float(b)
    o["T_cross_YY_K"] = (c.ER - c.ES) / (R * np.log(c.kR0 / c.kS0))
    o["K1_1000K_bar2"], o["K2_1000K"] = (float(v) for v in th.K(1000.0))
    o["dH_RF_1000K_kJ"], o["dH_SF_1000K_kJ"] = float(th.h(1000.0) @ RF) / 1e3, float(th.h(1000.0) @ SF) / 1e3
    o.update(zip(("kR0_NN", "ER_NN_J", "kS0_NN", "ES_NN_J"), k.nn_k))
    o["ER_NN_over_YY"], o["ES_NN_over_YY"] = k.nn_k[1] / c.ER, k.nn_k[3] / c.ES
    o["T_cross_NN_K"] = (k.nn_k[1] - k.nn_k[3]) / (R * np.log(k.nn_k[0] / k.nn_k[2]))
    for i, s in enumerate(("RF", "SF")):
        d = k.fig("fig5", s)
        d = d[d[:, 1] > 400]
        o[f"fig5_{s}_max_rel_dev"] = float(np.abs(d[:, 1] / k.yy.constants(d[:, 0])[i] - 1).max())
    p = composition(0.0, 0.0, 4.5, 2.0)[1]
    o["NN_over_YY_intrinsic_723K"] = float(k.nn.at(723.0)(p)[0] / k.yy.at(723.0)(p)[0])
    o["eta_from_13p5"] = o["NN_over_YY_intrinsic_723K"] / 13.5
    return o


# test point ----------------------------------------------------------------------------------------
POINT = dict(T=1000.0, P=2.0, sc=4.5, x=0.30, y=0.12, Lam=66.0)


def _point():
    p = composition(POINT["x"], POINT["y"], POINT["sc"], POINT["P"])[1][None]
    return p, np.array([POINT["T"]]), np.array([POINT["Lam"]])


def point_eta(k, n, g=EQUAL, law=None, route="fv"):
    """eta_RF and eta_SF of the test point with ``n`` cells (or collocation order)."""
    p, T, L = _point()
    law = law or k.yy
    pel = ChebPellet(n, 1) if route == "cheb" else FVPellet(n, 1, k.c.nu, k.c.surface)
    r = pel.solve(p, T, L, np.broadcast_to(g, (1, 5)), law)
    b = law.at(T)(p)
    return np.array([r[0][0] / b[0][0], r[1][0] / b[1][0] if b[1][0] else np.nan])


def study_point(k):
    """Rates and effectiveness factors at the test point."""
    p, T, L = _point()
    o = {f"tp_p_{s}_bar": p[0, i] for i, s in enumerate(SPECIES)}
    o["tp_R_RF"], o["tp_R_SF"] = (float(v[0]) for v in k.yy.at(T)(p))
    o["tp_NN_R_RF"], o["tp_NN_R_SF"] = (float(v[0]) for v in k.nn.at(T)(p))
    for name, g in (("equal", EQUAL), ("knudsen", KNUDSEN)):
        e = {n: point_eta(k, n, g) for n in (160, 320)}
        o[f"tp_eta_RF_{name}"], o[f"tp_eta_SF_{name}"] = e[320] + (e[320] - e[160]) / 3
    phi = np.sqrt(500.0 / (100.0 / (R * T[0]) * L[0]))
    o["tp_first_order_eta"] = 3 * (phi / np.tanh(phi) - 1) / phi**2
    return o


def study_order(k):
    """C18: orders of eta at the test point on 40 to 320 cells, and the limit against collocation."""
    ref = point_eta(Case(replace(k.c, nu=2, surface="face"), k.d), 60, route="cheb")
    val = {n: point_eta(k, n) for n in (20, 40, 80, 160, 320)}
    s = observed_orders(lambda n: val[n], (40, 80, 160, 320))
    each = [observed_orders(lambda n: val[n][i], (40, 80, 160, 320))["orders"] for i in (0, 1)]
    err = {n: np.abs(v / ref - 1) for n, v in val.items()}
    exact = np.array([np.log2(err[a] / err[2 * a]) for a in (40, 80, 160)])
    rich = val[160] + (val[160] - val[80]) / 3
    b = {n: point_eta(k, n, law=FirstOrderLaw(500.0))[0] for n in (80, 160)}
    first = study_point_first(k)
    return dict(self_orders=np.array(each), exact_orders=exact, pooled=s["orders"], values=val, err=err, reference=ref,
                c18_order_min=float(np.min(each)), c18_order_max=float(np.max(each)),
                c18_exact_min=float(exact.min()), c18_exact_max=float(exact.max()),
                c18_rich_gap=float(np.abs(rich / ref - 1).max()),
                c18_first_gap=float(abs((b[160] + (b[160] - b[80]) / 3) / first - 1)),
                c18_finest_diff=float(np.abs(val[320] - val[160]).min()))


def study_point_first(k):
    """Closed form of the first-order sphere at the test point."""
    phi = np.sqrt(500.0 / (100.0 / (R * POINT["T"]) * POINT["Lam"]))
    return 3 * (phi / np.tanh(phi) - 1) / phi**2


def study_routes(k, parts=("cells", "radau")):
    """C19: beds with pymrm pellets against collocation pellets, and LSODA against Radau."""
    L = np.array([20.0, 66.0, 500.0])
    g = np.ones((3, 5))
    o = {}
    if "cells" in parts:
        k0 = Case(replace(k.c, richardson=True, n_bed=40), k.d)
        ref = k0.bed(k0.yy, Tin=723.0, Lam=diffusivity(L), pel=ChebPellet(40, 3), rtol=1e-8).ch4()
        fv = k.pellet_beds(L, g=g, Tin=723.0)
        o.update(c19_gaps=fv - ref, c19_ref=ref, c19_gap=float(np.abs(fv - ref).max()))
    if "radau" in parts:
        a = k.bed(k.yy, Tin=723.0, Lam=diffusivity(L * k.c.radau_route), pel=pellet(40, 3), method="Radau", rtol=1e-8).ch4()
        b = k.bed(k.yy, Tin=723.0, Lam=diffusivity(L), pel=pellet(40, 3), rtol=1e-7).ch4()
        o["radau_gap"] = float(np.abs(a - b).max())
    return o


def study_radau(k, rtol=1e-10):
    """The constant-eta bed of Fig. 11 by Radau against LSODA, CH4 % at the outlet."""
    a = k.bed(k.yy, Tin=723.0, eta=k.c.eta).ch4()[0]
    b = k.bed(k.yy, Tin=723.0, eta=k.c.eta * k.c.radau_route, method="Radau", rtol=rtol, atol=1e-2 * rtol).ch4()[0]
    return dict(radau_const_gap=float(abs(a - b)))


# R2 ------------------------------------------------------------------------------------------------
def outlet_state(k, P, sc, To, a, b):
    """Extents, wet %, Q/K of both reactions and the reforming approach from S/C, CH4 % and CO2 %."""
    c = k.c
    a, b = (b, a) if c.table1 == "swapped" else (a, b)
    a, b, h2, To = a / 100, b / 100, c.feed_H2, To + c.T_shift
    if c.table1 == "dry":
        q = a / (1 - b)
        x = (1 - q * (1 + h2)) / (1 + 3 * q)
        y = b * (1 + h2 + 3 * x) / (1 - b)
    else:
        x = (1 - a * (1 + sc + h2)) / (1 + 2 * a)
        y = b * (1 + sc + h2 + 2 * x)
    p = composition(x, y, sc, P, h2)[1]
    lnQ = np.log(p[..., 3] * p[..., 2]**3 / (p[..., 0] * p[..., 1]))
    return dict(x=x, y=y, pct=100 * p / np.asarray(P)[..., None], beta_RF=np.exp(lnQ - k.th.lnK(RF, To)),
                beta_SF=p[..., 4] * p[..., 2] / (p[..., 3] * p[..., 1]) / k.th.K(To)[1], approach_K=To - k.th.T_eq(lnQ))


def study_outlets(k):
    """Table 1 completed by stoichiometry; corners are the 32 combinations of half units."""
    o, r = {}, RUNS[:, [0, 1, 4, 5, 6]]
    s = outlet_state(k, *r.T)
    corner = np.array(list(itertools.product((-1, 1), repeat=5))) * HALF_UNITS
    q = outlet_state(k, *np.moveaxis(r[:, None, :] + corner[None], -1, 0))
    for i in range(5):
        for n in ("x", "y", "beta_RF", "beta_SF", "approach_K"):
            o[f"run{i + 1}_{n}"] = float(s[n][i])
        for n, j in (("H2O", 1), ("H2", 2), ("CO", 3)):
            o[f"run{i + 1}_{n}"] = float(s["pct"][i, j])
        for n, t in (("approach_K", "approach"), ("beta_SF", "beta_SF")):
            o[f"run{i + 1}_{t}_corner_min"], o[f"run{i + 1}_{t}_corner_max"] = float(q[n][i].min()), float(q[n][i].max())
    al, f3 = s["pct"].ravel(), k.fig("fig3")[:, 0]
    o["fig3_abscissa_max_gap_pct"] = float(np.abs(al[None] - f3[:, None]).min(1).max())
    late = range(2, 6)
    o["c4_min"] = min(o[f"run{i}_approach_corner_min"] for i in late)
    o["c4_max"] = max(o[f"run{i}_approach_corner_max"] for i in late)
    o["c4_run1"] = o["run1_approach_corner_min"]
    o["c5_min"] = min(o[f"run{i}_beta_SF_corner_min"] for i in late)
    o["c5_max"] = max(o[f"run{i}_beta_SF_corner_max"] for i in late)
    o["c5_run1"] = o["run1_beta_SF_corner_max"]
    o["c5_run2_min"] = o["run2_beta_SF_corner_min"]
    return o


# R3 ------------------------------------------------------------------------------------------------
def design_points(k):
    """The drawn approach-temperature points: P, S/C, SVo, T_in, dT_ap (K), figure number."""
    q = [(2.0, 4.5, 5000.0, 823.0, v, 7) for x, v in k.fig("fig7", "dTap") if abs(x - 2) < 0.02]
    for P in (2.0, 4.0, 7.0, 11.0):
        q += [(P, 4.5, 5000.0, x, v, 8) for x, v in k.fig("fig8", f"{P:.0f} bar")]
    q += [(2.0, x, 5000.0, 723.0, v, 9) for x, v in k.fig("fig9", "2 bar")]
    return np.array(q + [(2.0, 4.5, x, 823.0, v, 10) for x, v in k.fig("fig10", "2 bar")])


def approach_difference(k, q, eta):
    """dT_ap = T_ap(NN) - T_ap(YY) for the conditions ``q`` and factors ``eta`` (n_eta, or per point)."""
    P, sc, sv, Tin = q[:, :4].T
    yy, nn = k.with_eq(sc, P)
    a = k.bed(nn, P=P, sc=sc, sv=sv, Tin=Tin).approach()
    eta = np.atleast_2d(np.asarray(eta, float))
    e = np.broadcast_to(eta, (eta.shape[0], len(q)))
    t = [np.tile(v, len(e)) for v in (P, sc, sv, Tin)]
    law = k.with_eq(t[1], t[0])[0]
    b = k.bed(law, P=t[0], sc=t[1], sv=t[2], Tin=t[3], eta=e.ravel(), eta_S=e.ravel() * k.c.eta_S_ratio)
    return a - b.approach().reshape(e.shape)


class ExcessVolume:
    """Extra catalyst volume (%) that the NN law needs to leave with a given CH4 %, T_in 823 K, S/C 4.5, pressure ``P`` (bar)."""

    def __init__(self, k, P=2.0):
        self.k = k
        if k.c.excess_reading == "held":  # the flux stays at its outlet value beyond the outlet
            b = k.bed(k.nn, P=P)
            tail = k.bed(k.nn, P=P, span=(1.0, 1.5), start=b.sol.y[:, -1])
            self.e = np.linspace(-0.3, 0.45, 151)
            self.ch4 = np.array([(b if z <= 1 else tail).ch4(z)[0] for z in 1 + self.e])
        else:  # the same flux profile over the length fraction; the NN beds of one configuration are marched once
            self.e = -0.45 + 1.05 * 0.5 * (1 - np.cos(np.pi * np.arange(33) / 32))
            memo, key = k.d.setdefault("memo", {}), ("excess", k.c, P)
            if key not in memo:
                memo[key] = k.bed(k.nn, P=P, sv=5000.0 / (1 + self.e)).ch4()
            self.ch4 = memo[key]
        self.f = CubicSpline(self.e, self.ch4)

    def __call__(self, target):
        return np.array([100 * one_root(lambda e: float(self.f(e)) - t, self.e[0], self.e[-1], "excess volume")
                         for t in np.atleast_1d(target)])


def study_fig11(k):
    """The two curves of Fig. 11 with a constant eta (YY) and with the constants of Fig. 6 (NN)."""
    o, c = {}, k.c
    yy, nn = k.fig("fig11", "YY"), k.fig("fig11", "NN")
    ly, ln = k.with_eq(4.5, 2.0)
    b = k.bed(ln, Tin=723.0)
    o["fig11_NN_rms_pct"], o["fig11_NN_CH4_out"] = float(rms(b.ch4(nn[:, 0] / 100)[0], nn[:, 1])), float(b.ch4()[0])
    grid = np.exp(np.linspace(np.log(0.03), np.log(0.1), 15))
    es = np.r_[0.05, c.eta, 0.0565, 1.0, grid]
    if c.full_eq:
        ly = k.with_eq(np.full(es.size, 4.5), 2.0)[0]
    b = k.bed(ly, Tin=723.0, eta=es, eta_S=es * c.eta_S_ratio)
    prof = b.ch4(yy[:, 0] / 100)
    r = rms(prof, yy[:, 1], axis=1)
    o["fig11_YY_rms_eta0.05"], o["fig11_YY_rms_eta0.054"], o["fig11_YY_rms_eta0.0565"], o["fig11_YY_rms_eta1"] = (
        float(v) for v in r[:4])
    o["c7_YY_rms"] = o["fig11_YY_rms_eta1"] if c.fig11_eta_one else o["fig11_YY_rms_eta0.054"]
    o["fig11_YY_CH4_out_eta0.054"], o["fig11_YY_T_out_eta0.054"] = float(b.ch4()[1]), float(b.at(1.0)[2][1])
    f = CubicSpline(np.log(grid), prof[4:])
    o["fig11_best_eta"] = float(np.exp(one_minimum(lambda q: float(rms(f(q), yy[:, 1])), np.log(0.03), np.log(0.1),
                                                   "best eta on Fig. 11")[0]))
    return o


def study_design(k, detail=True):
    """dT_ap of Figs. 7 to 10 with one eta; without ``detail`` only the 2-bar points with SVo >= 5,000."""
    c, o = k.c, {}
    q = design_points(k)
    main = (q[:, 0] == 2.0) & (q[:, 2] > 4990)
    if not detail:
        q, main = q[main], main[main]
    fig = q[:, 4]
    if c.design_pellet:
        p = q[main]
        nn = k.bed(k.nn, P=p[:, 0], sc=p[:, 1], sv=p[:, 2], Tin=p[:, 3]).approach()
        d = nn - k.pellet_beds(np.full(len(p), c.design_pellet), P=p[:, 0], sc=p[:, 1], sv=p[:, 2], Tin=p[:, 3],
                               take=lambda b: b.approach()) - fig[main]
        return dict(dTap_2bar_rms_K=float(rms(d)), dTap_2bar_max_K=float(np.abs(d).max()))
    at = approach_difference(k, q, c.eta)[0]
    d = at - fig
    o.update(design_table=np.c_[q, at], dTap_2bar_count=int(main.sum()), dTap_2bar_rms_K=float(rms(d[main])),
             dTap_2bar_max_K=float(np.abs(d[main]).max()))
    if not detail:
        return o
    for i in np.flatnonzero((q[:, 0] == 2.0) & ~main):
        o[f"dTap_SV{round(q[i, 2], -2):.0f}_minus_fig_K"] = float(d[i])
    # eta that each drawn point needs: a scan in eta, one root per point on its spline
    low = main | (q[:, 0] > 2)
    lo, hi = np.log(0.03), np.log(0.09)
    x = np.linspace(lo, hi, 11)
    f = CubicSpline(x, approach_difference(k, q[low], np.exp(x)[:, None]))
    need = np.full(len(q), np.nan)
    need[low] = [np.exp(one_root(lambda v: float(f(v)[j]) - fig[low][j], lo, hi, "eta of a drawn point"))
                 for j in range(low.sum())]
    o.update(need=need, dTap_2bar_eta_min=float(need[main].min()), dTap_2bar_eta_max=float(need[main].max()))
    j = main[low]
    o["dTap_2bar_best_eta"] = float(np.exp(one_minimum(lambda v: float(rms(f(v)[j], fig[main])), np.log(0.035),
                                                       np.log(0.08), "best eta on dT_ap")[0]))
    for P in (4.0, 7.0, 11.0):
        i = q[:, 0] == P
        o[f"dTap_{P:.0f}bar_mean_gap_K"], o[f"dTap_{P:.0f}bar_eta_mean"] = float(d[i].mean()), float(need[i].mean())
    t = np.array([(2.0, sc, 5000.0, T, 0, 0) for T, sc in ((823, 4.5), (723, 4.5), (523, 4.5), (723, 2.0))])
    for (_, sc, _, T, _, _), v in zip(t, approach_difference(k, t, c.eta)[0]):
        o[f"dTap_eta0.054_{T:.0f}K_SC{sc:g}"] = float(v)
    return o


def study_excess(k):
    """The printed 11.9 % of extra catalyst volume, with a constant eta."""
    ex, o = ExcessVolume(k), {}
    e = np.r_[0.05, k.c.eta, np.linspace(0.045, 0.065, 11)]
    v = ex(k.bed(k.yy, eta=e, eta_S=e * k.c.eta_S_ratio).ch4())
    o["excess_volume_pct_eta0.05"], o["excess_volume_pct_eta0.054"] = float(v[0]), float(v[1])
    if k.c.excess_reading == "fraction":
        f = CubicSpline(e[2:], v[2:])
        o["eta_for_11p9_pct"] = one_root(lambda q: float(f(q)) - 11.9, 0.045, 0.065, "eta for 11.9 %")
    return o


# R4 ------------------------------------------------------------------------------------------------
LAMS = np.exp(np.linspace(np.log(20.0), np.log(200.0), 9))


def eta_along(k, L, m=0.5, E=0.0, g=EQUAL, z=np.array([0.0, 0.5, 1.0]), Tin=723.0, full=False, states=None):
    """eta_RF of the pellets at positions ``z`` of beds with diffusivities L, m, E: shape (bed, z).

    ``states`` (a :class:`Bed`) puts the pellets at the bulk states of that bed instead of their own.
    """
    L, m, E = (np.asarray(v, float) for v in np.broadcast_arrays(np.atleast_1d(L) * k.c.lam_factor, m, E))
    if k.c.pellet_ED >= 0:
        m, E = np.zeros(L.shape), np.full(L.shape, k.c.pellet_ED)
    G = np.broadcast_to(g, (L.size, 5))
    c, out = k.c, []
    for n in ((c.n_bed, 2 * c.n_bed) if c.richardson else (c.n_bed,)):
        b = states or k.bed(k.yy, Tin=Tin, Lam=diffusivity(L, m, E), g=G, pel=bed_pellet(c, n, L.size))
        x, y, T = (np.broadcast_to(v, (L.size, z.size)) for v in b.at(z))
        p = composition(x, y, 4.5, 2.0)[1].reshape(-1, 5)
        t, r = T.ravel(), lambda v: np.repeat(v, z.size)
        pel = bed_pellet(c, n, t.size)  # all pellets of all beds in one Newton solve
        r1, _ = pel.solve(p, t, diffusivity(r(L), r(m), r(E))(t), np.repeat(G, z.size, axis=0), k.yy)
        out.append((r1 / k.yy.at(t)(p)[0]).reshape(L.size, z.size))
        info = dict(z=z, T=T, p=p.reshape(L.size, z.size, 5), nit=pel.nit, bed=b)
    e = out[1] + (out[1] - out[0]) / 3 if c.richardson else out[0]
    return (e, info) if full else e


def best_fit(L, prof, fig, what):
    """Lam and rms of the closest profile: spline in ln Lam through the profiles, then a bounded minimum."""
    f = CubicSpline(np.log(L), prof)
    q, v = one_minimum(lambda s: float(rms(f(s), fig)), np.log(L[0]), np.log(L[-1]), what)
    return float(np.exp(q)), v


def study_sets(k, sets=SETS):
    """C11, C12: the pellet equation against both curves of Fig. 11, three diffusivity sets."""
    o, yy, nn = {}, k.fig("fig11", "YY"), k.fig("fig11", "NN")
    z = np.r_[yy[:, 0], nn[:, 0]] / 100
    L = np.tile(LAMS, len(sets))
    m, g = np.repeat([s[1] for s in sets], 9), np.repeat([s[2] for s in sets], 9, axis=0)
    prof = k.pellet_beds(L, m, g=g, Tin=723.0, take=lambda b: b.ch4(z)).reshape(len(sets), 9, -1)
    for (name, _, _), pr in zip(sets, prof):
        for s, fig, i in (("YY", yy, slice(0, len(yy))), ("NN", nn, slice(len(yy), None))):
            l_, v = best_fit(LAMS, pr[:, i], fig[:, 1], f"best Lam, {name}, {s}")
            o[f"pellet_{name}_best_rms_{s}"], o[f"pellet_{name}_best_Lam_{s}"] = v, l_
    o["c11_min"] = min(o[f"pellet_{s[0]}_best_rms_YY"] for s in sets)
    o["c12_max"] = max(o[f"pellet_{s[0]}_best_rms_NN"] for s in sets)
    at = [o[f"pellet_{s[0]}_best_Lam_NN"] for s in sets]
    o["c12_Lam_min"], o["c12_Lam_max"] = min(at), max(at)
    # extra volume (823 K, 2 bar, S/C 4.5) at the Lam that brings each set closest to the NN curve
    ex = ExcessVolume(k)(k.pellet_beds(at, [s[1] for s in sets], g=np.array([s[2] for s in sets])))
    o["nnfit_excess_min"], o["nnfit_excess_max"] = float(ex.min()), float(ex.max())
    return o


def study_eta(k):
    """C10: eta along the bed; Lam 20 and 500 1/h with T^0.5 and T^1.75, and Lam 66 in detail."""
    L, m = np.array([20.0, 500.0, 20.0, 500.0]), np.array([0.5, 0.5, 1.75, 1.75])
    e = eta_along(k, L, m)
    q = e[:, 0] / e[:, 2]
    o = {f"pellet_L{a:g}_m{b:g}_eta_in_over_out": float(v) for a, b, v in zip(L, m, q)}
    o["c10_min"], o["c10_max"] = float(q.min()), float(q.max())
    if k.c.pellet_ED < 0:  # between the ends: nine values of Lam with each power
        e, info = eta_along(k, np.tile(OD_LAMS, 2), np.repeat([0.5, 1.75], 9), full=True)
        o["eta_scan"] = (e[:, 0] / e[:, 2]).reshape(2, 9)
        o["pellet_T_out_min"], o["pellet_T_out_max"] = float(info["T"][:, 2].min()), float(info["T"][:, 2].max())
    return o


def study_reference(k):
    """The pellets of C10 at the bulk states of the bed with the constant factor (Fig. 11)."""
    b = k.bed(k.yy, Tin=723.0, eta=k.c.eta, eta_S=k.c.eta * k.c.eta_S_ratio)
    e = eta_along(k, np.tile(OD_LAMS, 2), np.repeat([0.5, 1.75], 9), states=b)
    q = e[:, 0] / e[:, 2]
    return dict(c10_const_states_min=float(q.min()), c10_const_states_max=float(q.max()),
                pellet_eta_in_min=float(e[:, 0].min()), pellet_eta_in_max=float(e[:, 0].max()))


def study_variants(k, parts=("cond", "film", "mix", "T3")):
    """The fall of eta at Lam 20 and 500 1/h with conduction, a heat film, a composition-dependent diffusivity, T^3."""
    c, o = k.c, {}
    heat = dict(pellet_cond=c.var_cond)
    cases = dict(cond=((0.5, 1.75), heat), film=((0.5,), dict(heat, pellet_film=c.var_film)),
                 mix=((1.75,), dict(mix_D=c.mix_D or "wilke")), T3=((3.0,), {}))
    for name in parts:
        powers, change = cases[name]
        e = eta_along(Case(replace(c, **change), k.d), np.tile([20.0, 500.0], len(powers)), np.repeat(powers, 2))
        q = e[:, 0] / e[:, 2]
        o[f"fall_{name}"] = q
        o[f"fall_{name}_min"], o[f"fall_{name}_max"] = float(q.min()), float(q.max())
    return o


def study_alternative(k):
    """The headline quantities under one competing choice, T^0.5 and equal diffusivities."""
    c, o = k.c, {}
    pure = Case(replace(c, nu=2), k.d)
    a, b = study_fig11(pure), study_excess(pure)
    o.update(yy_const=a["fig11_YY_rms_eta0.054"], nn=a["fig11_NN_rms_pct"], excess=b["excess_volume_pct_eta0.054"],
             eta_best=a["fig11_best_eta"], dTap=study_design(pure, detail=False)["dTap_2bar_rms_K"])
    # the pellet beds do not depend on the apparent law: solved once per run for each other configuration
    key = replace(c, dR_NN=0.0, fig6_weight="k")
    memo = k.d.setdefault("memo", {})
    if key not in memo:
        memo[key] = (eta_along(k, np.array([20.0, 500.0])), study_sets(k, SETS[:1]),
                     k.pellet_beds(np.r_[OD_LAMS, 40.0, 200.0]))
    e, s, out = memo[key]
    v = study_overdesign(k, (0.5,), detail=False, out=out)
    o.update(ratio=float((e[:, 0] / e[:, 2]).min()), yy_pellet=s["c11_min"], nn_pellet=s["c12_max"],
             od20=v["c14_at20"], od500=v["c14_at500"], roots=v["c14_roots"])
    return o


def study_L66(k):
    """The bed with Lam = 66 1/h, T^0.5."""
    e = eta_along(k, 66.0)[0]
    v = k.pellet_beds(66.0, Tin=723.0, take=lambda b: np.array([b.ch4()[0], b.at(1.0)[2][0]]))
    return dict(pellet_L66_CH4_out=float(v[0]), pellet_L66_T_out=float(v[1]), pellet_L66_eta_in=float(e[0]),
                pellet_L66_eta_mid=float(e[1]), pellet_L66_eta_out=float(e[2]))


def study_family(k, EDs=(0.0, 20.0, 60.0, 100.0, 140.0), detail=True):
    """C13: diffusivities with an activation energy E_D; the E_D whose pellet gives the YY curve."""
    o, yy, EDs = {}, k.fig("fig11", "YY"), np.asarray(EDs)
    L, E = np.tile(LAMS, len(EDs)), np.repeat(EDs, 9)
    prof = k.pellet_beds(L, 0.0, E, Tin=723.0, take=lambda b: b.ch4(yy[:, 0] / 100)).reshape(len(EDs), 9, -1)
    best = [best_fit(LAMS, p, yy[:, 1], f"best Lam at E_D {e:g}") for e, p in zip(EDs, prof)]
    if detail:
        for e, (_, v) in zip(EDs, best):
            o[f"family_ED{e:g}_best_rms_YY"] = v
    f = CubicSpline(EDs, prof, axis=0)  # the profile as a smooth function of E_D at each Lam
    fit = lambda e: best_fit(LAMS, f(e), yy[:, 1], "family")  # noqa: E731
    e, v = one_minimum(lambda e: fit(e)[1], max(40.0, EDs[0]), EDs[-1], "best E_D", n=21)
    o.update(family_best_ED_kJ=e, family_best_rms_YY=v, family_best_Lam=fit(e)[0], family_best=best)
    # confirmed by a direct solve at the interpolated optimum
    direct = k.pellet_beds(o["family_best_Lam"], 0.0, e, Tin=723.0, take=lambda b: b.ch4(yy[:, 0] / 100))[0]
    o["family_best_rms_direct"] = float(rms(direct, yy[:, 1]))
    ed = np.linspace(40.0, 160.0, 7) if k.c.ER > 9e4 else np.linspace(0.0, 120.0, 7)
    q = eta_along(k, np.full(7, 43.0), 0.0, ed)
    s = CubicSpline(ed, np.log(q[:, 0] / q[:, 2]))
    o["family_ED_equal_ends_kJ"] = one_root(lambda v: float(s(v)), ed[0], ed[-1], "E_D with equal ends")
    return o


# R5 ------------------------------------------------------------------------------------------------
OD_LAMS = np.exp(np.linspace(np.log(20.0), np.log(500.0), 9))


def study_overdesign(k, powers=(0.5, 1.75), detail=True, out=None):
    """C14: extra volume of NN over the bed with pellets, against Lam."""
    o, ex = {}, ExcessVolume(k)
    base = k.bed(k.nn).ch4()[0]
    L = np.r_[OD_LAMS, 40.0, 200.0]
    M = len(powers)
    if out is None:
        out = k.pellet_beds(np.tile(L, M), np.repeat(powers, L.size))
    out = np.reshape(out, (M, -1))
    o["od_curve"] = {}
    for m, t in zip(powers, out):
        v = ex(t)
        o["od_curve"][m] = v[:9]
        for l_, w in zip(L, v):
            if any(abs(l_ - q) < 1e-9 for q in ((20.0, 40.0, 200.0, 500.0) if detail else (20.0, 500.0))):
                o[f"overdesign_pct_L{l_:.0f}_m{m:g}"] = float(w)
        s = CubicSpline(np.log(OD_LAMS), t[:9] - base)
        r = find_roots(lambda q: float(s(q)), np.log(20.0), np.log(500.0))["roots"]
        o[f"c14_roots_m{m:g}"] = len(r)
        if len(r) == 1:
            o[f"overdesign_zero_Lam_m{m:g}"] = float(np.exp(r[0]))
            s2 = CubicSpline(np.log(OD_LAMS), v[:9])
            if v[0] < 11.9 < v[8]:
                o[f"Lam_for_11p9_m{m:g}"] = float(np.exp(one_root(lambda q: float(s2(q)) - 11.9, np.log(20.0), np.log(500.0),
                                                                  "Lam for 11.9 %")))
    o["c14_at20"] = max(o[f"overdesign_pct_L20_m{m:g}"] for m in powers)
    o["c14_at500"] = min(o[f"overdesign_pct_L500_m{m:g}"] for m in powers)
    o["c14_roots"] = max(o[f"c14_roots_m{m:g}"] for m in powers) if M > 1 else o[f"c14_roots_m{powers[0]:g}"]
    return o


# R6 ------------------------------------------------------------------------------------------------
SHAPES = ("fig2", "z^0.25", "z^0.4", "z^0.6", "z^1", "z^1.6", "z^2.5")


def shape(k, name):
    """theta(z), 0 at the inlet and 1 at the outlet: curve 2 of Fig. 2 or a power of z (CHOSEN)."""
    if name != "fig2":
        p = float(name[2:])
        return lambda z: z**p
    d = k.fig("fig2")
    z, t = np.r_[0, d[:, 0] / 100, 1], np.r_[d[0, 1], d[:, 1], d[-1, 1]]
    t = (t - t[0]) / (t[-1] - t[0])
    return lambda s: np.interp(s, z, t)  # a profile read from a figure, not a result


def run_outlets(k, runs, shapes, solve):
    """CH4 and CO2 (wet %) at the outlet of beds with imposed temperature; each shape is marched on its own steps.

    ``runs`` (rows of Table 1) and ``shapes`` pair up; ``solve(sel, **bed)`` marches the selected beds.
    """
    out, shapes = np.empty((len(runs), 2)), np.asarray(shapes)
    for s in dict.fromkeys(shapes.tolist()):
        sel, f = np.flatnonzero(shapes == s), shape(k, s)
        r = runs[sel]
        Tz = lambda z, r=r, f=f: r[:, 3] + (r[:, 4] - r[:, 3]) * f(z)  # noqa: E731
        out[sel] = solve(sel, P=r[:, 0], sc=r[:, 1], sv=r[:, 2] * k.c.data_SV, Tz=Tz)
    return out


def _root_batch(f, members, target, lo, hi, n, what):
    """Per member of a batch, the free number at which the outlet CH4 equals ``target``.

    ``f(q)`` maps an array (scan, member) to outlets (scan, member, 2). Scan in ln q, root of the spline, two
    corrections with the slope of the spline. Returns the roots, the outlets there and the largest residual.
    """
    x = np.linspace(np.log(lo), np.log(hi), n)
    s = CubicSpline(x, f(np.repeat(np.exp(x)[:, None], members, axis=1))[..., 0] - target)
    q = np.array([one_root(lambda v: float(s(v)[j]), x[0], x[-1], what) for j in range(members)])
    slope = np.diag(s(q, 1))
    out = f(np.exp(q)[None])[0]
    for _ in range(2):
        q = q - (out[:, 0] - target) / slope
        out = f(np.exp(q)[None])[0]
    return np.exp(q), out, float(np.abs(out[:, 0] - target).max())


def study_run1(k, shapes=SHAPES, sets=SETS, parts=("const", "pellet", "nn")):
    """C15: CO2 of run 1 at the measured CH4, for a constant eta, for the pellet and for the law NN times a factor.

    The extra volume of the design case is computed at each Lam that run 1 asks for. The extremes of eta, Lam and the
    extra volume are returned only when both outer shapes are among ``shapes``.
    """
    c, o = k.c, {}
    law = ReformingLaw(k.th, c.kR0, c.ER, c.kS0 * c.run1_kS, c.ES, c.dR, c.K_source)
    r1, target = RUNS[0] * np.array([1, 1, c.run1_SV, 1, 1, 1, 1]), RUNS[0, 5]
    outer = {"z^0.25", "z^2.5"} <= set(shapes)

    def out(e, law=law):
        v = e.ravel()
        f = lambda i, **kw: k.bed(law, eta=v[i], eta_S=v[i] * c.eta_S_ratio, rtol=1e-7, **kw).outlet()  # noqa: E731
        return run_outlets(k, np.repeat(r1[None], v.size, 0), list(shapes) * len(e), f).reshape(*e.shape, 2)
    if "nn" in parts:
        nn = ReformingLaw(k.th, *k.nn.k[:2], k.nn.k[2] * c.run1_kS, k.nn.k[3], k.nn.dR, c.K_source)
        e, v, o["run1_residual_NN"] = _root_batch(lambda q: out(q, nn), len(shapes), target, 0.3, 40.0, 16, "run 1, NN")
        o["run1_NN"] = dict(zip(shapes, zip(e, v[:, 1])))
        o["run1_CO2_NN_min"], o["run1_CO2_NN_max"] = float(v[:, 1].min()), float(v[:, 1].max())
        o["run1_NN_eta_min"], o["run1_NN_eta_max"] = float(np.min(e)), float(np.max(e))
    if "const" in parts:
        e, v, o["run1_residual_const"] = _root_batch(out, len(shapes), target, 0.02, 0.6, 12, "run 1, eta")
        if outer:
            o["run1_eta_min"], o["run1_eta_max"] = float(e.min()), float(e.max())
        co2 = v[:, 1]
        o["run1_const"] = dict(zip(shapes, zip(e, co2)))
        o["run1_CO2_all_const_min"], o["run1_CO2_all_const_max"] = float(co2.min()), float(co2.max())
    if "pellet" in parts:
        combo = [(s, t) for t in sets for s in shapes]
        m, g = np.array([t[1] for _, t in combo]), np.array([t[2] for _, t in combo])

        def outp(L):
            j, v = len(L), L.ravel()
            mm, gg, fine = np.tile(m, j), np.tile(g, (j, 1)), j == 1  # the scan runs on a coarser grid than the corrections
            f = lambda i, **kw: k.pellet_beds(v[i], mm[i], g=gg[i], law=law, take=lambda b: b.outlet(),  # noqa: E731
                                              n=None if fine else 20, rtol=1e-5, **kw)
            return run_outlets(k, np.repeat(r1[None], v.size, 0), [s for s, _ in combo] * j, f).reshape(*L.shape, 2)
        L, v, o["run1_residual_pellet"] = _root_batch(outp, len(combo), target, 40.0, 4000.0, 6, "run 1, Lam")
        co2 = v[:, 1]
        o["run1_pellet"] = {(s, t[0]): (a, b) for (s, t), a, b in zip(combo, L, co2)}
        o["run1_CO2_all_pellet_min"], o["run1_CO2_all_pellet_max"] = float(co2.min()), float(co2.max())
        if outer:
            ex = ExcessVolume(k)(k.pellet_beds(L, m, g=g))
            o["run1_excess"] = {(s, t[0]): a for (s, t), a in zip(combo, ex)}
            o["run1_Lam_min"], o["run1_Lam_max"] = float(L.min()), float(L.max())
            o["run1_excess_min"], o["run1_excess_max"] = float(ex.min()), float(ex.max())
            o["run1_wrong_sign"] = int((ex <= 0).sum())
    for s in ("fig2", "z^1"):
        if s in shapes:
            if "const" in parts:
                o[f"run1_eta_const_{s}"], o[f"run1_CO2_const_{s}"] = (float(v) for v in o["run1_const"][s])
            if "pellet" in parts:
                o[f"run1_Lam_pellet_{s}"], o[f"run1_CO2_pellet_{s}"] = (float(v) for v in o["run1_pellet"][s, "equal_m0.5"])
    return o


def study_fig3(k):
    """The authors' own estimates in Fig. 3: that of the lowest measured value (CO2 of run 1), and the rms scatter."""
    d = k.fig("fig3") * np.array([1.0, k.c.fig3_scale])
    return dict(fig3_run1_CO2_est=float(d[np.argsort(d[:, 0])[0], 1]), fig3_scatter_rms=float(rms(d[:, 1], d[:, 0])))


# R7 ------------------------------------------------------------------------------------------------
ENERGIES = (30.0, 52.0, 80.0, 106.87, 140.0, 180.0)


def study_ident(k, energies=ENERGIES, shapes=("fig2", "z^1")):
    """C16: the ten outlet numbers of Table 1 refitted at an imposed E_R.

    Fitted at each energy: the two rate constants at 1000 K. Fixed: E_S = (54,531/106,870) E_R, delta_R, eta = 1.
    """
    c, o = k.c, {}
    data = RUNS[:, 5:]
    combo = [(s, E) for s in shapes for E in energies]
    constant = lambda s, e: run_outlets(k, RUNS, [s] * 5, lambda i, **kw: k.bed(  # noqa: E731
        k.yy, eta=e, rtol=1e-8, **kw).outlet())
    if c.data_SV != 1:  # synthetic outlets: Table 2 times eta at another space velocity
        syn = {s: constant(s, c.eta) for s in shapes}
    else:
        syn = {s: data for s in shapes}
    target = np.array([syn[s] for s, _ in combo])  # (fit, run, 2)
    E = np.array([e for _, e in combo]) * 1e3
    ES, nf = E * 54531.0 / 106870.0, len(combo)

    def outlets(q):  # q: (batch, fit, 2) = ln k_R(1000 K), ln k_S(1000 K)
        b = len(q)
        rep = lambda v: np.repeat(np.broadcast_to(v, (b, nf)).ravel(), 5)  # noqa: E731
        p = (np.exp(rep(q[..., 0] + E / R / 1e3)), rep(E), np.exp(rep(q[..., 1] + ES / R / 1e3)), rep(ES))

        def f(i, **kw):
            law = ReformingLaw(k.th, *(v[i] for v in p), c.dR, c.K_source)
            return k.bed(law, rtol=1e-6, **kw).outlet()
        sh = [s for s, _ in combo for _ in range(5)] * b
        return run_outlets(k, np.tile(RUNS, (b * nf, 1)), sh, f).reshape(b, nf, 5, 2)
    fun = lambda v: (outlets(v.reshape(1, nf, 2))[0] - target).ravel()  # noqa: E731

    def jac(v):  # the fits are independent: one batch with two perturbations gives every column
        q, h = v.reshape(nf, 2), 1e-3
        a = outlets(np.stack([q, q + h * np.eye(2)[0], q + h * np.eye(2)[1]]))
        d = [(a[1] - a[0]) / h, (a[2] - a[0]) / h]
        J = np.zeros((nf * 10, nf * 2))
        for i in range(nf):
            for p in (0, 1):
                J[10 * i:10 * i + 10, 2 * i + p] = d[p][i].ravel()
        return J
    r = least_squares(fun, np.tile([np.log(150.0), np.log(75.0)], nf), jac=jac, xtol=1e-7, ftol=1e-9, gtol=1e-7)
    if not r.success:
        raise RuntimeError("refit of Table 1 did not converge")
    fit = rms(r.fun.reshape(nf, 10), axis=1)
    o["fit_k1000"] = np.exp(r.x.reshape(nf, 2))
    for (s, e), v in zip(combo, fit):
        o[f"table1_fit_rms_{s}_ER{e:g}"] = float(v)
    o["c16_max"], o["c16_min"] = float(fit.max()), float(fit.min())
    if c.data_SV == 1:
        for s in shapes:
            for e in (0.054, 0.065):
                o[f"table1_rms_const_eta{e:g}_{s}"] = float(rms(constant(s, e), data))
    return o


# R8 ------------------------------------------------------------------------------------------------
XF_CONDITIONS = [(P, sc, T) for P, sc in ((5, 5), (5, 3), (10, 3), (15, 5), (3, 5), (3, 3)) for T in (773.0, 798.0, 823.0, 848.0)]


def study_xf(k):
    """C17: apparent activation energy and hydrogen order of both laws at the conditions of Xu and Froment."""
    o, par = {}, k.d["xf"]
    con = np.array(XF_CONDITIONS)
    n = np.stack([np.ones(24), con[:, 1], np.full(24, 1.25), np.zeros(24), np.zeros(24)], axis=1)
    p0 = con[:, :1] * n / n.sum(1, keepdims=True)
    i0 = XF_CONDITIONS.index((10, 3, 823.0))
    xf = XuFromentLaw(k.th, par)
    T0 = con[:, 2]
    centre = float(xf.at(T0)(p0)[0][i0])
    o["xf_rate_centre_kmol_kg_h"] = centre
    xf = XuFromentLaw(k.th, par, float(k.yy.at(T0)(p0)[0][i0]) / centre)
    up = np.array([1, 1, 1.02, 1, 1])
    p = np.concatenate([p0, p0, p0 * up, p0 / up, p0])  # T + 5, T - 5, more and less hydrogen, centre
    T = np.concatenate([T0 + 5, T0 - 5, T0, T0, T0])

    def lnr(law, L):
        if not L:
            return np.log(law.at(T)(p)[0]).reshape(5, 24)
        q = []
        for m in (40, 80):
            pel = pellet(m, T.size)
            for v in np.geomspace(max(3e4, L), L, 8):  # continuation in Lam from a nearly uniform pellet
                r = pel.solve(p, T, np.full(T.size, v), np.ones((T.size, 5)), law, damping="monotone")[0]
            q.append(r)
        return np.log(q[1] + (q[1] - q[0]) / 3).reshape(5, 24)
    names = [("intrinsic", k.c.xf_intrinsic)] + [(f"L{a:g}", b) for a, b in zip((100.0, 25.0), k.c.xf_lams)]
    for name, L in names:
        E, h = [], []
        for law in (k.yy, xf):
            v = lnr(law, L)
            if law is k.yy:
                o[f"xf_eta_{name}"] = float(np.exp(v[4, i0]) / law.at(T0)(p0)[0][i0])
            E.append(-R / 1e3 * (v[0] - v[1]) / (1 / (T0 + 5) - 1 / (T0 - 5)))
            h.append((v[2] - v[3]) / (2 * np.log(1.02)))
        o[f"xf_E_NK_{name}"], o[f"xf_E_XF_{name}"] = float(E[0][i0]), float(E[1][i0])
        o[f"xf_H2order_XF_{name}"], o[f"xf_H2order_NK_{name}"] = float(h[1][i0]), float(h[0][i0])
        o[f"xf_mean_E_gap_{name}"], o[f"xf_max_E_gap_{name}"] = float(np.abs(E[1] - E[0]).mean()), float(np.abs(E[1] - E[0]).max())
        o[f"xf_centre_E_gap_{name}"] = float(abs(E[1][i0] - E[0][i0]))
        o[f"xf_mean_H2order_gap_{name}"] = float(np.abs(h[1] - h[0]).mean())
    o["c17_in_pellet"] = max(o[f"xf_{a}_E_gap_{b}"] for a in ("mean", "centre") for b in ("L100", "L25"))
    return o


def study_reverse(k):
    """Apparent energy of this law in the pellet at the central condition, without the reverse term of reforming."""
    n = np.array([1.0, 3.0, 1.25, 0.0, 0.0])
    p, T = np.repeat((10 * n / n.sum())[None], 2, 0), np.array([828.0, 818.0])
    law = ReformingLaw(k.th, *k.yy.k, k.yy.dR, k.c.K_source)
    law.reverse, L, q = 0.0, k.c.xf_lams[0], []
    for m in (40, 80):
        pel = pellet(m, 2)
        for v in np.geomspace(max(3e4, L), L, 8):
            r = pel.solve(p, T, np.full(2, v), np.ones((2, 5)), law, damping="monotone")[0]
        q.append(r)
    r = q[1] + (q[1] - q[0]) / 3
    return dict(xf_E_NK_L100_no_reverse=float(-R / 1e3 * np.log(r[0] / r[1]) / (1 / T[0] - 1 / T[1])))


def jacobian_gap(k):
    """check_jacobian of the pellet residual at the test point, 40 cells, away from the solution."""
    p, T, L = _point()
    pel = FVPellet(40, 1)
    fun, _, _ = pel.system(p, T, L, np.ones((1, 5)), k.yy)
    s = np.linspace(0.3, 1.0, 40)[None, :, None]
    return float(check_jacobian(fun, (p[:, None, [0, 4]] * s).ravel())["max_rel_error"])


def flux_identity(k):
    """Volume average of the source against the face flux (Eq. 8), relative; zero by construction."""
    p, T, L = _point()
    pel, g = FVPellet(80, 1), np.ones((1, 5))
    a = pel.solve(p, T, L, g, k.yy)
    b = pel.face_flux(p, T, L, g)
    return float(max(abs(b[i][0] / a[i][0] - 1) for i in (0, 1)))

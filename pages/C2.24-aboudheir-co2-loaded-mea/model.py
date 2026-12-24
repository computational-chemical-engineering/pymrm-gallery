"""Rate law, bulk speciation and transient penetration model for CO2 in loaded aqueous MEA (page C2.24).

Units: mol/dm3, m, s, K, kPa. A flux is in mol m/(dm3 s); times 0.1 it is in mol/(cm2 s). Equation numbers are
those of Aboudheir et al. (2003), Chem. Eng. Sci. 58, 5195-5210; "Jassim" is Jassim et al. (2007), Ind. Eng.
Chem. Res. 46, 2823-2833.
"""

import warnings
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from pymrm import NumJac, construct_coefficient_matrix, construct_div, construct_grad, newton
from pymrm.checks import check_jacobian, observed_orders
from scipy.optimize import brentq, minimize_scalar, nnls
from scipy.special import erf
from scipy.stats import spearmanr

T_SET = (293, 303, 313, 323, 333)
LN10 = np.log(10.0)

# Table 2 (p. 5199): ln K = a1/T + a2 ln T + a3
TABLE2 = {"K1": (-13445.9, -22.4773, 140.932), "K2": (-12092.1, -36.7816, 235.482), "K3": (-12431.7, -35.4819, 220.067),
          "K8": (-3090.83, 0.0, 6.69425), "K9": (-5851.11, 0.0, -3.3636)}
# Table 3 (p. 5204): k_app = k [MEA]^n; order and constant of series A and series B
TABLE3 = {293: {"A": (1.04, 4615.0), "B": (1.29, 5338.0)}, 303: {"A": (1.08, 6674.0), "B": (1.37, 7691.0)},
          313: {"A": (1.16, 10119.0), "B": (1.42, 11643.0)}, 323: {"A": (1.21, 13479.0), "B": (1.45, 17141.0)},
          333: {"A": (1.31, 19635.0), "B": (1.36, 27706.0)}}
# Table 4 (p. 5205): k_RNH2, k_H2O in dm6/(mol2 s), AAD in k_app in %
TABLE4 = {293: (1372.0, 56.3, 16.8), 303: (2021.7, 108.7, 9.4), 313: (3541.8, 129.7, 12.6), 323: (5784.2, 122.1, 22.3),
          333: (7766.9, 287.1, 15.5)}
EQ42, EQ43 = (4.61e9, 4412.0), (4.55e6, 3287.0)


@dataclass(frozen=True)
class Inputs:
    """Inputs of the page that the paper does not print, the grid, and switches for the break table.

    Parameters
    ----------
    tau : float
        Contact time in s.
    ratio : float
        Diffusivity of MEA and of all ions over that of CO2.
    chi : float
        Solubility of CO2 over that in water at the same CO2 pressure.
    rho : float
        Density of the solution in kg/dm3, for the water content.
    p_co2 : float
        CO2 pressure at the interface in kPa.
    n, nt : int
        Cells and time steps.
    reverse : float
        Sign of the reverse term of Eq. 44: -1 gives a rate that vanishes at the bulk equilibrium, +1 is as printed.
    deplete : bool
        False keeps the reaction at the bulk composition everywhere.
    mea_per_co2 : int
        MEA consumed per CO2, 2 (carbamate and protonated MEA) or 1.
    frozen : float
        Not 0: first-order reaction with ``frozen`` times the bulk constant (a closed form exists).
    k8_scale, ratio_scale, wall_xi, shift_centres, water_const, jac_source :
        Defects used by the break table only.
    """

    tau: float = 0.01
    ratio: float = 1.0
    chi: float = 0.85
    rho: float = 1.05
    p_co2: float = 101.325
    n: int = 120
    nt: int = 40
    reverse: float = -1.0
    deplete: bool = True
    mea_per_co2: int = 2
    frozen: float = 0.0
    k8_scale: float = 1.0
    ratio_scale: float = 1.0
    wall_xi: float = 0.0
    shift_centres: float = 0.0
    water_const: float = 0.0
    jac_source: float = 1.0


BASE = Inputs()
COARSE = replace(BASE, n=60, nt=20)
PLAN = replace(BASE, ratio=0.6, chi=1.0)     # the inputs of check_values.csv


# --- equilibrium, rate law, properties ---------------------------------------------------------------------------

def equilibrium_constants(T, k8_scale=1.0):
    """Table 2: K1 in (mol/dm3)^2, K2, K3, K8, K9 in mol/dm3."""
    k = {n: float(np.exp(a / T + b * np.log(T) + c)) for n, (a, b, c) in TABLE2.items()}
    k["K8"] *= k8_scale
    return k


@lru_cache(maxsize=None)
def _speciate(T, M0, alpha, k8_scale):
    k, c_tot = equilibrium_constants(T, k8_scale), alpha * M0

    def free(h):
        """Free MEA at given proton concentration: the MEA balance with the carbon balance in it is a quadratic."""
        a, g = 1 + h / k["K9"], 1 + h / k["K2"] + k["K3"] / h
        p, q = a * g * k["K8"] + c_tot - M0, M0 * g * k["K8"]          # a m^2 + p m - q = 0
        s = np.sqrt(p * p + 4 * a * q)
        m = 2 * q / (p + s) if p > 0 else (s - p) / (2 * a)
        return m, c_tot / (g + m / k["K8"])

    def charge(u):
        h = np.exp(u)
        m, b = free(h)
        return m * h / k["K9"] + h - b - k["K1"] / h - 2 * k["K3"] * b / h - m * b / k["K8"]

    h = float(np.exp(brentq(charge, -14 * LN10, -3 * LN10, xtol=1e-14, rtol=1e-14)))
    m, b = free(h)
    return {"MEA": m, "MEAH": m * h / k["K9"], "CARB": m * b / k["K8"], "HCO3": b, "CO2": b * h / k["K2"],
            "CO3": k["K3"] * b / h, "OH": k["K1"] / h, "H": h}


def speciation(T, M0, alpha, k8_scale=1.0):
    """Bulk composition from Eqs. 15 to 22.

    Parameters
    ----------
    T, M0, alpha : float
        Temperature in K, total MEA in mol/dm3, loading in mol CO2/mol MEA.

    Returns
    -------
    dict
        Concentrations in mol/dm3. The charge balance rises with the proton concentration, so its root is unique.
    """
    return dict(_speciate(float(T), float(M0), float(alpha), float(k8_scale)))


@lru_cache(maxsize=None)
def loading(T, M0, m, k8_scale=1.0):
    """Loading at which a solution of ``M0`` total MEA has ``m`` free MEA; raises when there is none."""
    f = lambda a: speciation(T, M0, a, k8_scale)["MEA"] - m
    if f(1e-6) < 0 or f(0.9) > 0:
        raise ValueError(f"no loading below 0.9 gives {m} mol/dm3 free MEA in {M0} mol/dm3 at {T} K")
    return float(brentq(f, 1e-6, 0.9, xtol=1e-13))


def k_mea(T):
    """Eq. 42, dm6/(mol2 s)."""
    return EQ42[0] * np.exp(-EQ42[1] / T)


def k_water(T):
    """Eq. 43, dm6/(mol2 s)."""
    return EQ43[0] * np.exp(-EQ43[1] / T)


def water(M0, alpha, rho=1.05, const=0.0):
    """Water content in mol/dm3 by mass balance (CHOSEN: the paper prints no formula), or ``const`` when not 0."""
    return const if const else (1000.0 * rho - 61.08 * M0 - 44.01 * alpha * M0) / 18.015


def law(T, m, w):
    """Apparent rate constant of the termolecular law, Eq. 41 with Eqs. 42 and 43, in 1/s."""
    return (k_mea(T) * m + k_water(T) * w) * m


def table3(T, series, m, order_shift=0.0):
    """Power law of Table 3, 1/s; ``order_shift`` is a reading error of the order (break table)."""
    n, k = TABLE3[int(T)][series]
    return k * m ** (n + order_shift)


def d_co2(T, M0):
    """Diffusivity of CO2 in m2/s, N2O analogy, Jassim Eqs. 17 to 20 (Ko et al. 2001); no effect of the loading."""
    dn = (5.07e-6 + 8.65e-7 * M0 + 2.78e-7 * M0**2) * np.exp((-2371.0 - 93.4 * M0) / T)
    return dn * 2.35e-6 * np.exp(-2119.0 / T) / (5.07e-6 * np.exp(-2371.0 / T))


def henry_water(T):
    """Henry constant of CO2 in water, kPa dm3/mol, Jassim Eq. 21."""
    return 2.82e6 * np.exp(-2044.0 / T)


# --- closed forms ------------------------------------------------------------------------------------------------

def flux_first_order(D, k, dc, t):
    """Mean flux over the contact time for a first-order reaction with a uniform constant (Danckwerts)."""
    x = k * t
    r = np.sqrt(x)
    return dc * np.sqrt(D / t) * ((r + 0.5 / r) * erf(r) + np.exp(-x) / np.sqrt(np.pi))


def k_from_flux(N, D, dc, t):
    """Uniform first-order constant that gives the mean flux ``N`` (inverse of :func:`flux_first_order`)."""
    f = lambda u: flux_first_order(D, np.exp(u), dc, t) / N - 1
    return float(np.exp(brentq(f, np.log(1e-3), np.log(1e10), xtol=1e-13)))


# --- penetration model in pymrm ----------------------------------------------------------------------------------

class Penetration:
    """Transient penetration of CO2 into a loaded MEA solution, three fields per cell.

    The fields are ``c/C*`` (CO2 over its interface value), ``xi/m0`` (carbamate formed over the bulk free MEA) and
    ``theta`` (protonated over protonated plus free MEA). ``theta`` has no time derivative: its equation is the
    charge balance. The three are solved together by :func:`pymrm.newton`.

    Parameters
    ----------
    T, M0, alpha : float
        Temperature in K, total MEA in mol/dm3, loading in mol/mol.
    inp : Inputs
        Inputs that the paper does not print, grid and switches.
    f : float
        Factor on both rate constants.
    """

    def __init__(self, T, M0, alpha, inp=BASE, f=1.0):
        self.inp, i = inp, inp
        self.k, self.b = equilibrium_constants(T, i.k8_scale), speciation(T, M0, alpha, i.k8_scale)
        self.D = d_co2(T, M0)
        self.Da = i.ratio * i.ratio_scale * self.D
        self.Cs = i.chi * i.p_co2 / henry_water(T)
        self.kM, self.kW, self.w = f * k_mea(T), f * k_water(T), water(M0, alpha, i.rho, i.water_const)
        self.A0, self.S = self.b["MEA"] + self.b["MEAH"], self.b["HCO3"] + self.b["CO3"]
        self.KR = self.k["K2"] / self.k["K8"]
        self.k0 = (self.kM * self.b["MEA"] + self.kW * self.w) * self.b["MEA"]
        self.dc = self.Cs - self.b["CO2"]
        if self.dc <= 0:
            raise ValueError("the CO2 pressure is not above the equilibrium pressure of the solution: no absorption")
        self.shape = (i.n, 3)
        self._operators()

    def _operators(self):
        i, n = self.inp, self.inp.n
        L, d0 = 8.0 * np.sqrt(self.D * i.tau), 7.5 * np.sqrt(self.D / self.k0) / n
        if d0 * n < L:          # geometric grid: first cell resolves the reaction layer, length 8 sqrt(D tau)
            q = brentq(lambda q: d0 * (q**n - 1) / (q - 1) - L, 1 + 1e-9, 1 + 60 / n)
            xf = np.r_[0.0, np.cumsum(d0 * q ** np.arange(n))] / L
        else:
            xf = np.linspace(0.0, 1.0, n + 1)
        self.L, self.xf, self.dx = L, xf, np.diff(xf)
        xc = 0.5 * (xf[1:] + xf[:-1]) + i.shift_centres * self.dx
        # interface x = 0: c/C* = 1; no flux of carbamate and of protonated MEA. Far end: no flux of any field.
        bc = ({"a": np.array([[0.0, 1.0, 1.0]]), "b": np.array([[1.0, 0.0, 0.0]]), "d": np.array([[1.0, i.wall_xi, 0.0]])},
              {"a": 1, "b": 0, "d": 0})
        self.grad, self.grad_bc = construct_grad(self.shape, xf, xc, bc=bc)
        div = construct_div(self.shape, xf, nu=0)            # nu = 0: flat layer
        self.dif = construct_coefficient_matrix(np.array([[self.D, self.Da, 0.0]]) * i.tau / L**2, (n + 1, 3))
        self.A = div @ self.dif @ self.grad
        self.a = np.asarray((div @ self.dif @ self.grad_bc).todense()).ravel()
        self.numjac = NumJac(self.shape)
        self.M = sp.diags_array(np.tile([1.0, 1.0, 0.0], n), format="csc")

    def source(self, y):
        """Reaction (first two fields) and minus the charge balance (third field), in units of 1/tau."""
        i, X = self.inp, self.b["MEA"]
        c, xi, th = y[..., 0] * self.Cs, y[..., 1] * X, y[..., 2]
        h, B = self.k["K9"] * th / (1 - th), self.b["CARB"] + xi
        am = self.A0 - xi
        m = am * (1 - th)
        if i.frozen:
            r = i.frozen * self.k0 * (c - self.b["CO2"])
        elif not i.deplete:
            r = self.k0 * (c - self.b["CO2"])
        else:
            r = (self.kM * m + self.kW * self.w) * (m * c + i.reverse * B * h / self.KR)
        if i.mea_per_co2 == 2:
            charge = am * th + h - B - self.k["K1"] / h - self.S * (h + 2 * self.k["K3"]) / (h + self.k["K3"])
        else:                                   # defect: protonated MEA stays at its bulk value
            charge = am * th - self.b["MEAH"]
        return np.stack([-r * i.tau / self.Cs, r * i.tau / X, -charge / X], -1)

    def residual(self, u, old, dt):
        """Implicit Euler residual and Jacobian (constant operators plus the pointwise source)."""
        f, J = self.numjac(self.source, u.reshape(self.shape))
        return self.M @ (u.ravel() - old) / dt - self.A @ u.ravel() - self.a - f.ravel(), self.M / dt - self.A - self.inp.jac_source * J

    def initial(self):
        """Bulk composition in every cell."""
        y = np.empty(self.shape)
        y[:] = self.b["CO2"] / self.Cs, 0.0, self.b["H"] / (self.k["K9"] + self.b["H"])
        return y

    def solve(self):
        """March to the contact time with ``nt`` implicit Euler steps at ``t_k = tau (k/nt)^2``.

        Returns
        -------
        dict
            ``flux`` (mean over the contact time, from the CO2 taken up), ``closure`` (relative difference with the
            time integral of the flux through the interface), ``interface`` (free MEA at the interface over the
            bulk value), and the profiles ``x``, ``c``, ``mea``.
        """
        t = (np.arange(self.inp.nt + 1) / self.inp.nt) ** 2
        y, wall = self.initial().ravel(), 0.0
        for dt in np.diff(t):
            old = y.copy()
            s = newton(lambda u: self.residual(u, old, dt), old.copy(), tol=1e-10, maxfev=30)
            if not s.success:
                raise RuntimeError(f"newton stopped: {s.message}")
            y = s.x.ravel()
            g = self.grad @ y + np.asarray(self.grad_bc.todense()).ravel()
            wall -= dt * (self.dif @ g)[0] * self.Cs * self.L
        y = y.reshape(self.shape)
        X = self.b["MEA"]
        taken = (((y[:, 0] - self.b["CO2"] / self.Cs) * self.Cs + y[:, 1] * X) @ self.dx) * self.L
        m = (self.A0 - y[:, 1] * X) * (1 - y[:, 2]) / X
        xc = 0.5 * (self.xf[1:] + self.xf[:-1])
        m_wall = m[0] - (m[1] - m[0]) * xc[0] ** 2 / (xc[1] ** 2 - xc[0] ** 2)     # parabola with zero slope at the wall
        return {"flux": taken / self.inp.tau, "closure": abs(wall / taken - 1), "interface": float(m_wall),
                "x": xc * self.L, "c": y[:, 0], "mea": m, "y": y}


@lru_cache(maxsize=None)
def penetrate(T, M0, alpha, inp=BASE, f=1.0):
    """Cached ``(flux, interface MEA ratio, closure)`` of one :class:`Penetration` solve."""
    r = Penetration(T, M0, alpha, inp, f).solve()
    return r["flux"], r["interface"], r["closure"]


def flux(T, M0, alpha, inp=BASE, f=1.0):
    """Mean absorption flux in mol m/(dm3 s) on the grid of ``inp``."""
    return penetrate(T, M0, alpha, inp, f)[0]


def extrapolated(T, M0, alpha, inp=BASE, f=1.0, item=0):
    """Richardson value: first order in time (nt, 2 nt), then second order in space (n, 2 n)."""
    g = lambda n: 2 * penetrate(T, M0, alpha, replace(inp, n=n, nt=2 * inp.nt), f)[item] \
        - penetrate(T, M0, alpha, replace(inp, n=n), f)[item]
    return (4 * g(2 * inp.n) - g(inp.n)) / 3


def closed_form(T, M0, alpha, inp=BASE, k=None):
    """Mean flux when the constant is uniform over the depth; ``k`` defaults to the law at the bulk composition."""
    b = speciation(T, M0, alpha, inp.k8_scale)
    k = law(T, b["MEA"], water(M0, alpha, inp.rho, inp.water_const)) if k is None else k
    return float(flux_first_order(d_co2(T, M0), k, inp.chi * inp.p_co2 / henry_water(T) - b["CO2"], inp.tau))


def closed_form_bias(T, M0, alpha, inp=BASE, N=None):
    """Constant read from the model's flux with the closed form, over the constant that the model was given."""
    b = speciation(T, M0, alpha, inp.k8_scale)
    N = flux(T, M0, alpha, inp) if N is None else N
    dc = inp.chi * inp.p_co2 / henry_water(T) - b["CO2"]
    return k_from_flux(N, d_co2(T, M0), dc, inp.tau) / law(T, b["MEA"], water(M0, alpha, inp.rho, inp.water_const))


@lru_cache(maxsize=None)
def rate_factor(T, M0, alpha, ER, inp=BASE):
    """Factor on both rate constants that raises the predicted flux by ``1/ER``.

    At a fixed contact time and fixed properties a ratio of enhancement factors is a ratio of fluxes (Eq. 39). The
    flux rises with the factor, so the root is unique. Raises when no factor below ``exp(2.5)`` is enough.
    """
    N1 = flux(T, M0, alpha, inp)
    g = lambda u: flux(T, M0, alpha, inp, float(np.exp(u))) * ER / N1 - 1
    hi = 3.0 * abs(np.log(ER))
    while g(hi) < 0:
        hi *= 1.5
        if hi > 2.5:
            raise ValueError("MEA is so depleted at the interface that no factor below 12 on the rate gives this flux")
    return float(np.exp(brentq(g, 0.0, hi, xtol=1e-5)))


def thin_layer_flux(T, M0, alpha, inp=BASE, f=1.0, n=800, memory=True):
    """Mean flux without a partial differential equation, for a reaction layer much thinner than the penetration depth.

    The local flux is ``sqrt(D k1) (C* - ce)`` at the interface composition, and the carbamate at the interface is
    the convolution of that flux with ``1/sqrt(pi D_a (t - s))``.
    """
    p = Penetration(T, M0, alpha, replace(inp, n=4), f)
    k, b, tau, Da = p.k, p.b, inp.tau, p.Da
    tt = tau * (np.arange(n + 1) / n) ** 2

    def local(xi):
        A, B = p.A0 - xi, b["CARB"] + xi

        def charge(u):
            h = np.exp(u)
            return A * h / (k["K9"] + h) + h - B - k["K1"] / h - p.S * (h + 2 * k["K3"]) / (h + k["K3"])
        h = np.exp(brentq(charge, -14 * LN10, -2 * LN10, xtol=1e-13))
        m = A * k["K9"] / (k["K9"] + h)
        return np.sqrt(p.D * (p.kM * m + p.kW * p.w) * m) * (p.Cs - B * h / p.KR / m)
    N, top = np.zeros(n), local(0.0)
    for i in range(n):
        s = np.clip(tt[i + 1] - tt[: i + 2], 0.0, None)
        w = 2 * (np.sqrt(s[:-1]) - np.sqrt(s[1:])) / np.sqrt(np.pi * Da)
        hist = float(w[:i] @ N[:i]) if memory else 0.0
        N[i] = brentq(lambda v: v - local(hist + w[i] * v), 0.0, 1.0001 * top, xtol=1e-16, rtol=1e-12)
    return float((N * np.diff(tt)).sum() / tau)


def absorption_flux(T, M0, alpha, p_co2, tau, f=1.0, **inputs):
    """Mean CO2 flux in mol/(m2 s) for a user's own condition.

    Parameters
    ----------
    T, M0, alpha : float
        Temperature (293 to 333 K), total MEA (3 to 9 mol/dm3), loading (0 to 0.5 mol/mol): the ranges of the paper.
    p_co2 : float
        CO2 pressure at the interface in kPa. It must be above the equilibrium pressure of the solution.
    tau : float
        Contact time in s; for a column ``4 D/(pi kL^2)``.
    f : float
        Factor on both constants of the rate law.
    **inputs
        Other fields of :class:`Inputs`.
    """
    if not (293 <= T <= 333 and 3 <= M0 <= 9 and 0 < alpha < 0.5):
        raise ValueError("outside the range of the measurements: 293 to 333 K, 3 to 9 mol/dm3, loading below 0.5")
    if not (p_co2 > 0 and tau > 0 and f > 0):
        raise ValueError("p_co2, tau and f must be positive")
    return 1e3 * flux(T, M0, alpha, replace(BASE, p_co2=p_co2, tau=tau, **inputs), f)


# --- the studies of the page -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Study:
    """Choices of the comparison with the paper, and the defects of the break table.

    Parameters
    ----------
    inp : Inputs
        Inputs of the penetration model; the studies over many solutions use its coarse grid (60 cells, 20 steps).
    reading : str
        ``"second"`` (the blind reading of Figs. 7 and 8 used by the page) or ``"first"``.
    window : tuple
        Free MEA range in mol/dm3 of the markers that are compared at equal free MEA.
    rho_bound : float
        Density of both solutions for the bound on the ratio; the lower the density, the larger the bound.
    other fields
        Defects, off by default.
    """

    inp: Inputs = BASE
    reading: str = "second"
    window: tuple = (2.0, 2.2)
    window_A: tuple = (2.0, 2.2)
    rho_bound: float = 1.0
    log10_slope: bool = False
    kw_323: float = 122.1
    axis_stretch: float = 1.0
    drop_one: bool = False
    swap_total: bool = False
    er_shift: float = 0.0
    swap_series: bool = False
    swap_pair: bool = False
    one_mea_in_B: bool = False
    frozen_k: float = 1.0
    closed_dc_full: bool = False
    memory: bool = True
    invert_f: bool = False
    time_extrapolated: bool = False
    order_shift_B: float = 0.0
    fig15_scale: float = 1.0
    hikita_scale: float = 1.0
    sets15: tuple = ((1.0, 0.85), (0.6, 1.0), (1.0, 0.7), (2.0, 0.8))
    corners: tuple = ((0.005, 1.0, 0.7), (0.02, 0.4, 1.0))


GEO = lambda v: float(np.exp(np.mean(np.log(v))))
COARSEN = lambda inp: replace(inp, n=60, nt=20)
TEMPS = np.array(T_SET, float)


def regress(cfg):
    """Arrhenius regression of Table 4 against the four numbers of Eqs. 42 and 43."""
    out = {}
    ky = {t: (cfg.kw_323 if t == 323 else TABLE4[t][1]) for t in T_SET}
    for name, y, (k0, e) in (("mea", [TABLE4[t][0] for t in T_SET], EQ42), ("water", [ky[t] for t in T_SET], EQ43)):
        p = np.polyfit(1 / TEMPS, np.log10(y) if cfg.log10_slope else np.log(y), 1)
        out[f"c1_{name}_k0"], out[f"c1_{name}_E"] = np.exp(p[1]) / k0 - 1, -p[0] / e - 1
    return {"c1_worst": max(abs(v) for v in out.values()), "_c1": out}


def solutions14(D, cfg):
    """Fig. 14 as tuples ``(T, M0, m, ER, alpha)``. Three-digit free MEA too close to M0 for a root gets loading 0.007."""
    out = []
    for r in D["fig14"].itertuples():
        m = min(r.free_MEA_mol_dm3, 0.9985 * r.total_MEA_mol_dm3_inferred)
        try:
            al = loading(int(r.T_K), int(r.total_MEA_mol_dm3_inferred), float(m), cfg.inp.k8_scale)
        except ValueError:
            al = 0.007
        out.append((int(r.T_K), int(r.total_MEA_mol_dm3_inferred), float(r.free_MEA_mol_dm3), float(r.E_pred_over_E_exp) + cfg.er_shift, al))
    if cfg.drop_one:
        out.pop(max(i for i, q in enumerate(out) if q[1] == 5))
    return [(q[0], {3: 5, 5: 3}.get(q[1], q[1]), *q[2:]) for q in out] if cfg.swap_total else out


def series_of(M0, m, alpha):
    """Series of Table 3 in whose range a solution lies: A (about 1.8 mol/dm3 CO2), B (about 0.6), or none."""
    if alpha * M0 > 1.2 or m < 1.0:
        return "A"
    return "B" if m < 5.6 else "-"


def markers(D, cfg, reading=None):
    """Markers of Figs. 7 (293 to 323 K) and 8 (333 K) with series, inferred total MEA and loading.

    The series is that of the nearer line of Table 3; the total MEA is that of the nearest solution of Fig. 14 at the
    same temperature and in the same series. Returns a list of dictionaries.
    """
    first = (reading or cfg.reading) == "first"
    f7, f8 = D["fig7_first" if first else "fig7"], D["fig8_first" if first else "fig8"]
    rows = [(int(r.T_K), r.free_MEA_mol_dm3, r.kapp_1_s, getattr(r, "err_free_MEA", np.nan), getattr(r, "err_kapp", np.nan))
            for r in f7.itertuples() if r.T_K < 333]
    rows += [(333, r.free_MEA_mol_dm3, r.kapp_1_s, getattr(r, "err_free_MEA", np.nan), getattr(r, "err_kapp", np.nan))
             for r in f8.itertuples()]
    sol, out = solutions14(D, replace(cfg, drop_one=False, swap_total=False)), []
    for T, m, k, ex, ek in rows:
        k = 10 ** (3 + (np.log10(k) - 3) * cfg.axis_stretch)
        s = min("AB", key=lambda q: abs(np.log(k / table3(T, q, m))) + (10 if q == "B" and m < 1 else 0))
        M0 = min((q for q in sol if q[0] == T and series_of(q[1], q[2], q[4]) == s), key=lambda q: abs(np.log(q[2] / m)),
                 default=None)
        gap = abs(np.log(M0[2] / m)) if M0 else np.inf
        if gap > 0.06:      # no such solution in Fig. 14 at this temperature: take it from the other temperatures
            M0 = min((q for q in sol if series_of(q[1], q[2], q[4]) == s), key=lambda q: abs(np.log(q[2] / m)))
        out.append({"T": T, "m": m, "k": k, "ex": ex / m, "ek": ek / k, "s": s, "M0": M0[1],
                    "alpha": loading(T, M0[1], float(m), cfg.inp.k8_scale)})
    return out


def digits(D, cfg):
    """What the digitised figures give back of the printed numbers."""
    out, dev = {}, {}
    for rd in ("second", "first"):
        mk = markers(D, cfg, rd)
        for t in T_SET:
            for s in "AB":
                q = [r for r in mk if r["T"] == t and r["s"] == s]
                p = np.polyfit(np.log([r["m"] for r in q]), np.log([r["k"] for r in q]), 1)
                dev[rd, t, s] = (p[0] - TABLE3[t][s][0], np.exp(p[1]) / TABLE3[t][s][1] - 1)
    out["c2_fig8_order"] = max(abs(dev["second", 333, s][0]) for s in "AB")
    out["c2_fig8_k"] = max(abs(dev["second", 333, s][1]) for s in "AB")
    out["c2_fig8_order_first"] = max(abs(dev["first", 333, s][0]) for s in "AB")
    out["c2_fig8_k_first"] = max(abs(dev["first", 333, s][1]) for s in "AB")
    out["c2_fig7_order"] = max(abs(dev["second", t, s][0]) for t in T_SET[:4] for s in "AB")
    out["c2_fig7_k"] = max(abs(dev["second", t, s][1]) for t in T_SET[:4] for s in "AB")
    e = np.array([q[3] for q in solutions14(D, cfg)])
    out["c2_fig14_n"] = len(e)
    out["c2_fig14_mean"], out["c2_fig14_max"] = abs((1 - e).mean() - 0.159), abs((1 - e).max() - 0.335)
    out["c6_mean_low"], out["c6_max_low"] = (1 - e).mean(), (1 - e).max()
    f, d = D["fig15"], {}
    for a in (0.0996, 0.3015, 0.4725):
        q = {k: f[(f.kind == k) & (f.loading_mol_mol == a)].sort_values("contact_time_s") for k in ("measured", "model_line")}
        x, y = q["measured"].contact_time_s.to_numpy(), cfg.fig15_scale * q["measured"].absorption_rate_mol_cm2_s.to_numpy()
        d[a] = 1 - np.interp(x, q["model_line"].contact_time_s, q["model_line"].absorption_rate_mol_cm2_s) / y
    out["c2_fig15_low"], out["c2_fig15_high"] = np.r_[d[0.0996], d[0.3015]].mean(), d[0.4725].mean()
    out["_fits"] = dev
    return out


def solution_check(D, cfg):
    """Loadings that Table 2 gives for the 5 mol/dm3 block of Fig. 14 at 303 K, against those printed in Fig. 15."""
    q = sorted(r[4] for r in solutions14(D, cfg) if r[0] == 303 and r[1] == 5)[1:]
    mk = markers(D, cfg)
    ct = {s: float(np.mean([r["alpha"] * r["M0"] for r in mk if r["s"] == s])) for s in "AB"}
    return {"c3_worst": max(abs(a - b) for a, b in zip(q, (0.0996, 0.3015, 0.4725))), "c3_ct_A": ct["A"], "c3_ct_B": ct["B"],
            "_c3": q}


def pair(D, cfg, reading=None):
    """The two solutions at about equal free MEA: ratio of k_app per mole of free MEA, law, and bound, at each T."""
    mk, rows = markers(D, cfg, reading), []
    for t in T_SET:
        q = {s: [r for r in mk if r["T"] == t and r["s"] == s and w[0] < r["m"] < w[1]]
             for s, w in (("A", cfg.window_A), ("B", cfg.window))}
        if cfg.swap_series:
            q = {"A": q["B"], "B": q["A"]}
        M = {s: q[s][0]["M0"] for s in q}
        m = {s: GEO([r["m"] for r in q[s]]) for s in q}
        k = {s: GEO([r["k"] for r in q[s]]) for s in q}
        al = {s: loading(t, M[s], m[s]) for s in q}
        wt = {s: water(M[s], al[s], cfg.inp.rho, cfg.inp.water_const) for s in q}
        limit = lambda rB, rA: max(m["B"] / m["A"], water(M["B"], al["B"], rB, cfg.inp.water_const)
                                   / water(M["A"], al["A"], rA, cfg.inp.water_const))      # noqa: E731
        g = {s: [r["k"] / r["m"] for r in q[s]] for s in q}
        ratio = k["B"] / m["B"] / (k["A"] / m["A"])
        rho_need = (ratio * water(M["A"], al["A"], 1.05) * 18.015 + (61.08 + 44.01 * al["B"]) * M["B"]) / 1000 / 1.05 - 1
        var = sum(np.mean([r["ek"] for r in q[s]]) ** 2 / len(q[s]) + np.mean([r["ex"] for r in q[s]]) ** 2 for s in q)
        rows.append({"T": t, "mA": m["A"], "mB": m["B"], "alA": al["A"], "alB": al["B"], "nA": len(q["A"]), "nB": len(q["B"]),
                     "kA": k["A"], "kB": k["B"], "ratio": ratio, "lo": min(g["B"]) / max(g["A"]), "hi": max(g["B"]) / min(g["A"]),
                     "err": ratio * np.sqrt(var), "law": law(t, m["B"], wt["B"]) / m["B"] / (law(t, m["A"], wt["A"]) / m["A"]),
                     "bound": limit(cfg.rho_bound, cfg.rho_bound), "bound_page": limit(cfg.inp.rho, cfg.inp.rho), "bound_denser": limit(1.03, 1.07), "devA": law(t, m["A"], wt["A"]) / k["A"] - 1,
                     "devB": law(t, m["B"], wt["B"]) / k["B"] - 1, "rho": rho_need,
                     "table3": table3(t, "B", 2.15, cfg.order_shift_B) / table3(t, "A", 2.15)})
    return rows


def gap(D, cfg):
    """Claims on the two solutions at equal free MEA."""
    p, f = pair(D, cfg), pair(D, cfg, "first")
    col = lambda k, q=p: np.array([r[k] for r in q])
    r, b = col("ratio"), col("bound")
    x = np.log(r / b.max())
    out = {f"c4_ratio_{t}": v for t, v in zip(T_SET, r)}
    out |= {"c4_law_min": col("law").min(), "c4_law_max": col("law").max(), "c4_bound_max": b.max(),
            "c4_mean": GEO(r), "c4_mean_over_bound": GEO(r / b), "c4_se": x.std(ddof=1) / np.sqrt(5),
            "c4_above": int((r > b).sum()), "c4_above_margin": np.abs(r / b - 1).min(), "c4_hot_least": (r / b)[1:].min(),
            "c4_293": (r / b)[0], "c4_first_mean": GEO(col("ratio", f)), "c4_first_293": (col("ratio", f) / col("bound", f))[0],
            "c4_first_least": (col("ratio", f) / col("bound", f))[1:].min(),
            "c4_extremes_above": int((col("lo") > b).sum()), "c4_err_max": (col("err") / r)[:4].max(),
            "c4_rho_least": col("rho")[1:].min(), "c4_rho_most": col("rho")[1:].max(),
            "c4_table3_min": col("table3").min(), "c4_table3_max": col("table3").max(),
            "c4_limit_293": p[0]["bound_page"], "c4_limit_293_denser": p[0]["bound_denser"], "c4_err_293": p[0]["err"], "_pair": p, "_pair_first": f}
    out |= {"law_3M_least": -col("devB").max(), "law_3M_most": -col("devB").min(), "law_5M_least": col("devA").min(),
            "law_5M_most": col("devA").max(), "law_3M_mean": GEO(1 + col("devB")) - 1,
            "law_5M_mean": GEO(1 + col("devA")) - 1}
    q = D["fig7"]
    q = q[(q.T_K == 333) & q.free_MEA_mol_dm3.between(2.0, 2.2)]
    hi = q.kapp_1_s > 7e4
    y = q.kapp_1_s / q.free_MEA_mol_dm3
    out["c5_bitmap"] = (GEO(y[hi]) / GEO(y[~hi])) ** (-1 if cfg.swap_series else 1)
    return out


def fits(D, cfg):
    """Refits of the law to the markers at each temperature by relative least squares.

    ``two`` refits both constants; ``oh`` adds a term with hydroxyl; ``load``, ``co2`` and ``mea`` add a factor
    ``exp(-b z)`` on both terms, with z the loading, the total CO2 or the total MEA.
    """
    mk, rows = markers(D, cfg), []
    for t in T_SET:
        q = [r for r in mk if r["T"] == t]
        m, k, s = np.array([r["m"] for r in q]), np.array([r["k"] for r in q]), np.array([r["s"] for r in q])
        w = np.array([water(r["M0"], r["alpha"], cfg.inp.rho, cfg.inp.water_const) for r in q])
        oh = np.array([speciation(t, r["M0"], r["alpha"])["OH"] for r in q])
        near = (m > cfg.window[0]) & (m < cfg.window[1])
        rec = {"T": t, "aad_mass": 100 * np.abs((TABLE4[t][0] * m + TABLE4[t][1] * w) * m / k - 1).mean(),
               "aad_const": 100 * np.abs((TABLE4[t][0] * m + TABLE4[t][1] * 55.5) * m / k - 1).mean(), "printed": TABLE4[t][2]}
        for nm, X in (("two", np.c_[m * m, w * m]), ("oh", np.c_[m * m, w * m, oh * m])):
            c = nnls(X / k[:, None], np.ones(len(k)))[0]
            z = np.log(k / (X @ c))
            rec[nm], rec[f"left_{nm}"] = 100 * np.abs(X @ c / k - 1).mean(), np.exp(z[near & (s == "B")].mean() - z[near & (s == "A")].mean())
        X, al, M0 = np.c_[m * m, w * m], np.array([r["alpha"] for r in q]), np.array([float(r["M0"]) for r in q])
        for nm, z in (("load", al), ("co2", al * M0), ("mea", M0)):
            def misfit(b, full=False):
                Y = X * np.exp(-b * z)[:, None] / k[:, None]
                e = Y @ nnls(Y, np.ones(len(k)))[0] - 1
                return 100 * np.abs(e).mean() if full else float(e @ e)
            grid = np.linspace(-1.5, 1.5, 61) / np.ptp(z)      # bracket first: the misfit need not have one minimum
            j = int(np.argmin([misfit(b) for b in grid]))
            if j in (0, len(grid) - 1):
                raise ValueError("the best factor lies outside the range tried")
            rec[nm] = misfit(minimize_scalar(misfit, bounds=(grid[j - 1], grid[j + 1]), method="bounded", options={"xatol": 1e-9}).x, True)
        rows.append(rec)
    a = lambda n: np.array([r[n] for r in rows])
    return {"fit_left_min": a("left_two")[1:].min(), "fit_left_max": a("left_two").max(), "fit_left_293": a("left_two")[0],
            "fit_aad_two": a("two").mean(), **{f"fit_aad_{n}": a(n).mean() for n in ("oh", "load", "co2", "mea")}, "fit_oh_left_max": np.abs(np.log(a("left_oh"))).max(),
            "_fit": rows}


def signs(D, cfg):
    """Runs of Fig. 14 in which the predicted enhancement is below the measured one."""
    e = np.array([q[3] for q in solutions14(D, cfg)])
    return {"c6_below": int((e < 1).sum()), "c6_margin": np.abs(e - 1).min()}


def pair14(D, cfg, t):
    """The 3 mol/dm3 (loading 0.14) and the 5 mol/dm3 (0.29) solution of Fig. 14 at about 2.1 mol/dm3 free MEA."""
    q = {r[1]: r for r in solutions14(D, cfg) if r[0] == t and 2.0 < r[2] < 2.2}
    lean, rich = (q[5], q[3]) if cfg.swap_pair else (q[3], q[5])
    return lean, rich


def factors(D, cfg):
    """Factor on the rate that Fig. 14 asks for, against what the law leaves over in Figs. 7 and 8."""
    out, rows = {}, []
    left = {r["T"]: r["ratio"] / r["law"] for r in pair(D, replace(cfg, swap_series=False, inp=BASE))}
    for t in T_SET:
        a, b = pair14(D, cfg, t)
        fa, fb = (rate_factor(q[0], q[1], q[4], round(q[3], 12), cfg.inp) for q in (a, b))
        rows.append({"T": t, "3M": fa, "5M": fb, "ratio": fa / fb, "closed": (b[3] / a[3]) ** 2, "left": left[t]})
    col = lambda n: np.array([r[n] for r in rows])
    out = {"c7_least": (col("ratio") / col("left")).min(), "c7_most": (col("ratio") / col("left")).max(),
           "c7_ratio_min": col("ratio").min(), "c7_ratio_max": col("ratio").max(), "c7_3M_min": col("3M").min(),
           "c7_3M_max": col("3M").max(), "c7_5M_min": col("5M").min(), "c7_5M_max": col("5M").max(),
           "c8_least": (col("ratio") / col("closed")).min() - 1, "c8_most": (col("ratio") / col("closed")).max() - 1,
           "_factor": rows}
    return out


CORNERS = [dict(tau=t, ratio=r, chi=c) for t in (0.005, 0.02) for r in (0.4, 1.0) for c in (0.7, 1.0)]


def factor_corners(D, cfg, temps=(293, 313, 333)):
    """Range of the quotient of the two factors over the inputs, at equal and at unequal contact times."""
    same, cross, seven = [], [], []
    left = {r["T"]: r["ratio"] / r["law"] for r in pair(D, replace(cfg, inp=BASE))}
    for t in temps:
        a, b = pair14(D, cfg, t)
        f = {}
        for c in CORNERS:
            i = COARSEN(replace(cfg.inp, **c))
            f[c["tau"], c["ratio"], c["chi"]] = [rate_factor(q[0], q[1], q[4], round(q[3], 12), i) for q in (a, b)]
        v = [x / y for x, y in f.values()]
        same += v
        seven += [x / left[t] for x in v]
        cross += [f[p, r, c][0] / f[q, r, c][1] for p in (0.005, 0.02) for q in (0.005, 0.02) for r in (0.4, 1.0) for c in (0.7, 1.0)]
    return {"c7_corner_least": min(seven), "c7_corner_most": max(seven), "c7_same_min": min(same), "c7_same_max": max(same),
            "c7_cross_min": min(cross), "c7_cross_max": max(cross)}


def bias(D, cfg):
    """Constant read with the closed form over the true one, in the 5 mol/dm3 (A) and the 3 mol/dm3 (B) solution at 2.15 mol/dm3 free MEA."""
    def one(t, M0, inp):
        i = replace(inp, mea_per_co2=1) if (cfg.one_mea_in_B and M0 == 3) else inp
        return closed_form_bias(t, M0, loading(t, M0, 2.15), i)
    base = [(one(t, 5, cfg.inp), one(t, 3, cfg.inp)) for t in T_SET]
    q = [b / a for a, b in base]
    cross = []
    for t in (293, 333):
        v = {(M0, c["tau"], c["ratio"], c["chi"]): one(t, M0, COARSEN(replace(cfg.inp, **c))) for c in CORNERS for M0 in (3, 5)}
        q += [v[3, c["tau"], c["ratio"], c["chi"]] / v[5, c["tau"], c["ratio"], c["chi"]] for c in CORNERS]
        cross += [v[3, p, r, c] / v[5, s, r, c] for p in (0.005, 0.02) for s in (0.005, 0.02) for r in (0.4, 1.0) for c in (0.7, 1.0)]
    v = [x for p in base for x in p]
    return {"c9_least": min(q), "c9_most": max(q), "c9_bias_min": min(v), "c9_bias_max": max(v), "c9_cross_min": min(cross),
            "c9_cross_max": max(cross), "_bias": base}


def level(D, cfg, taus=(0.005, 0.01, 0.02), corners=True, refine=True, every=1):
    """Level of Fig. 14: the law with local concentrations against constants taken as uniform over the depth.

    ``law/uniform`` is the model's flux with the law at local concentrations over the closed form with the same law at
    bulk concentrations. For the runs inside the ranges of Table 3 the predicted ratio is the model's flux with the
    law over (i) the closed form with the constant of Table 3 (the constant is uniform over the depth) or (ii) the
    model's flux with the law scaled to that constant in the bulk (the constant follows the local free MEA).
    ``c14_law_mean`` is on the coarse grid, ``c14_low`` is 1 minus the
    mean with the first-order time error of that grid removed. ``every`` takes every n-th solution.
    """
    s, out = solutions14(D, replace(cfg, drop_one=False))[::every], {}
    lo, hi, count, means = np.inf, 0.0, len(s), []
    for c in cfg.corners if corners else ():
        i = COARSEN(replace(cfg.inp, tau=c[0], ratio=c[1], chi=c[2]))
        r = np.array([flux(q[0], q[1], q[4], i) / closed_form(q[0], q[1], q[4], i) for q in s])
        lo, hi, count = min(lo, r.min()), max(hi, r.max()), min(count, int((r < 0.99).sum()))
        means.append(r.mean())
    for tau in taus:
        i, rec = COARSEN(replace(cfg.inp, tau=tau)), []
        for T, M0, m, e, al in s:
            N, u = flux(T, M0, al, i), closed_form(T, M0, al, i)
            z = series_of(M0, m, al)
            if z == "-":
                rec.append((T, M0, m, al, e, N / u, np.nan, np.nan))
                continue
            kt = table3(T, z, m)
            kl = law(T, speciation(T, M0, al)["MEA"], water(M0, al, i.rho, i.water_const))
            rec.append((T, M0, m, al, e, N / u, N / closed_form(T, M0, al, i, kt), N / flux(T, M0, al, i, round(float(kt / kl), 12))))
        rec = np.array(rec)
        ok = np.isfinite(rec[:, 6])
        e, un, lc, ms = rec[ok, 4], rec[ok, 6], rec[ok, 7], round(1e3 * tau)
        out |= {f"c14_uniform_{ms}": np.abs(un - e).mean(), f"c14_local_{ms}": np.abs(lc - e).mean(),
                f"c14_mean_uniform_{ms}": un.mean(), f"c14_mean_local_{ms}": lc.mean(), f"_level_{ms}": rec}
        out[f"c14_gain_{ms}"] = out[f"c14_uniform_{ms}"] / out[f"c14_local_{ms}"]
        if ms == 10:
            j = replace(i, nt=2 * i.nt)
            fine = [2 * flux(q[0], q[1], q[4], j) / closed_form(q[0], q[1], q[4], j) - r for q, r in zip(s, rec[:, 5])] if refine else [np.nan]
            out |= {"c14_law_mean": rec[:, 5].mean(), "c14_low": 1 - float(np.mean(fine)), "c14_runs": int(ok.sum()), "c14_fig14_mean": e.mean(),
                    "c14_local_below": int((lc < 1).sum()), "c14_uniform_below": int((un < 1).sum()),
                    "c14_corr": np.corrcoef(un, e)[0, 1],
                    "c14_side_margin": min(np.abs(lc - 1).min(), np.abs(un - 1).min())}
    if corners:
        out |= {"c14_below": count, "c14_below_margin": abs(0.99 - hi), "c14_low_most": 1 - min(means), "c14_low_least": 1 - max(means), "c14_lo": lo, "c14_hi": hi}
    return out


def lines15(D, cfg):
    """Slope and level of the three model lines of Fig. 15 (303 K, 5 mol/dm3) against the page's model for several inputs."""
    f, L, out = D["fig15"], {}, []
    for a in (0.0996, 0.3015, 0.4725):
        q = f[(f.kind == "model_line") & (f.loading_mol_mol == a)].sort_values("contact_time_s")
        p = np.polyfit(np.log(q.contact_time_s), np.log(q.absorption_rate_mol_cm2_s), 1)
        L[a] = [(float(t), float(np.exp(np.polyval(p, np.log(t))))) for t in (q.contact_time_s.min(), q.contact_time_s.max())]
    for r, c in cfg.sets15:
        n = np.array([[0.1 * flux(303, 5, a, COARSEN(replace(cfg.inp, tau=t, ratio=r, chi=c))) / N for t, N in L[a]] for a in L])
        z = np.log(n)
        out.append({"ratio": r, "chi": c, "slope": np.exp(z[:, 0] - z[:, 1]), "level": np.exp(z.mean(1)),
                    "slope_err": float(np.sqrt(((z[:, 0] - z[:, 1]) ** 2).mean())), "level_err": float(np.sqrt((z.mean(1) ** 2).mean()))})
    return {"c15_slope_base": out[0]["slope_err"], "c15_slope_plan": out[1]["slope_err"], "c15_level_base": out[0]["level_err"],
            "c15_level_plan": out[1]["level_err"], "_lines": out, "_L": L}


PARTS = ("closed", "second", "space", "time", "thin", "balance", "jacobian")


def numerics(cfg, parts=PARTS):
    """Closed form, extrapolated flux, orders, thin-layer route, closure and Jacobian of the pymrm model (303 K, 5 mol/dm3)."""
    out, cases = {}, (0.0996, 0.3015, 0.4725)
    if "closed" in parts:
        w = []
        for a in cases:
            c = closed_form(303, 5, a, cfg.inp)
            if cfg.closed_dc_full:
                c *= Penetration(303, 5, a, cfg.inp).Cs / Penetration(303, 5, a, cfg.inp).dc
            w.append(abs(extrapolated(303, 5, a, replace(cfg.inp, frozen=cfg.frozen_k)) / c - 1))
        out["c10_gap"] = max(w)
    if "second" in parts:
        out["c11_flux"] = max(abs(extrapolated(303, 5, a, cfg.inp) / REFERENCE[a] - 1) for a in cases)
    if "space" in parts:
        orders, ends = [], []
        for a in cases:
            g = lambda n: 2 * flux(303, 5, a, replace(cfg.inp, n=n, nt=80)) - flux(303, 5, a, replace(cfg.inp, n=n, nt=40))
            s = observed_orders(g, (30, 60, 120, 240))
            orders += s["orders"]
            ends.append(abs(s["values"][-1] - s["values"][-2]) / s["values"][-1])
        out |= {"c11_space_min": min(orders), "c11_space_max": max(orders), "_space": orders,
                "c11_roundoff": min(ends) / max(penetrate(303, 5, a, cfg.inp)[2] for a in cases)}
    if "time" in parts:
        orders = []
        for a in cases:
            raw = lambda nt: flux(303, 5, a, replace(cfg.inp, n=60, nt=nt))
            h = (lambda nt: 2 * raw(2 * nt) - raw(nt)) if cfg.time_extrapolated else raw
            orders += observed_orders(h, (20, 40, 80, 160))["orders"]
        out |= {"c11_time_min": min(orders), "c11_time_max": max(orders), "_time": orders}
    if "thin" in parts:
        v = []
        for f in (1.0, 10.0, 100.0):      # C* scaled so that C*^2 k, and with it the depletion, stays the same
            i = replace(cfg.inp, chi=cfg.inp.chi / np.sqrt(f))
            v.append(abs(extrapolated(303, 5, 0.3015, i, f) / thin_layer_flux(303, 5, 0.3015, i, f, memory=cfg.memory) - 1))
        out |= {"c12_exponent": np.log10(v[2] / v[1]), "c12_gap_100": v[2], "_thin": v}
    if "balance" in parts:
        out["c13_closure"] = max(penetrate(303, 5, a, cfg.inp)[2] for a in cases)
    if "jacobian" in parts:
        p = Penetration(303, 5, 0.3015, replace(cfg.inp, n=30))
        y = p.initial()
        y[:, 0], y[:, 1] = np.linspace(1, 0.01, 30), np.linspace(0.3, 0.01, 30)
        out["jac_error"] = check_jacobian(lambda u: p.residual(u, p.initial().ravel(), 0.01), y.ravel())["max_rel_error"]
    return out


def printed_sign(cfg):
    """Relative change of the flux when the reverse term of Eq. 44 has the printed plus sign (303 K, 5 mol/dm3)."""
    return {n: flux(303, 5, a, replace(cfg.inp, reverse=1.0)) / flux(303, 5, a, cfg.inp) - 1
            for n, a in (("plus_low", 0.0996), ("plus_high", 0.4725))}


REFERENCE = {}      # fluxes of the second route at the page's inputs, set by the page from data/check_values_baseline.csv


def reuse(D, cfg, p_co2=10.0, taus=(0.01, 0.2)):
    """Packing height that the law gives, over the height with the measured rate, minus 1, at a flue-gas CO2 pressure.

    The CO2 flux is taken as liquid-side controlled, so the height for a small change of loading goes as one over the
    flux. The measured rate is read in two ways: the markers of Figs. 7 and 8 as constants at the local composition, and
    the factor that the enhancement factors of Fig. 14 ask for. ``invert_f`` divides by the factor instead (break table).
    """
    p = {r["T"]: r for r in pair(D, replace(cfg, inp=BASE))}
    fa = {r["T"]: r for r in factors(D, replace(cfg, inp=BASE))["_factor"]}
    out, rows = {}, []
    for t in T_SET:
        for who, M0, al, f1, f2 in (("3M", 3, p[t]["alB"], 1 / (1 + p[t]["devB"]), fa[t]["3M"]),
                                    ("5M", 5, p[t]["alA"], 1 / (1 + p[t]["devA"]), fa[t]["5M"])):
            for tau in taus:
                i = COARSEN(replace(cfg.inp, tau=tau, p_co2=p_co2))
                N = flux(t, M0, al, i)
                f1, f2 = (1 / f1, 1 / f2) if cfg.invert_f else (f1, f2)
                h = [flux(t, M0, al, i, round(float(x), 12)) / N - 1 for x in (f1, f2)]
                rows.append((t, who, tau, f1, f2, h[0], h[1], N / closed_form(t, M0, al, i)))
    for who in ("3M", "5M"):
        for j, nm in ((5, "markers"), (6, "fig14")):
            v = [r[j] for r in rows if r[1] == who]
            out[f"use_{who}_{nm}_min"], out[f"use_{who}_{nm}_max"] = min(v), max(v)
    out["use_closed_min"] = min(r[7] for r in rows)
    out["_use"] = rows
    return out


LOADINGS = {"near 0": (0.0, 0.05), "about 0.1": (0.05, 0.2), "about 0.28": (0.24, 0.35), "about 0.48": (0.4, 0.5)}


def one_variable(D, cfg):
    """Predicted over measured for every solution, and its quotient when only one variable changes.

    ``14`` holds the enhancement factors of Fig. 14, ``78`` the law over the geometric mean of the markers of Figs. 7
    and 8. The keys of a table are ``(T, total MEA, group of LOADINGS)``. Quotients at a fixed temperature: 5 over
    3 mol/dm3 in one loading group, and a higher over a lower loading at one total MEA.
    """
    group = lambda a: next(g for g, (lo, hi) in LOADINGS.items() if lo <= a < hi)
    e14 = {(q[0], q[1], group(q[4])): q[3] for q in solutions14(D, cfg)}
    seen = {}
    for r in markers(D, cfg):
        seen.setdefault((r["T"], {3: 5, 5: 3}.get(r["M0"], r["M0"]) if cfg.swap_total else r["M0"], group(r["alpha"])), []).append(r)
    e78 = {key: law(key[0], GEO([r["m"] for r in q]), water(q[0]["M0"], q[0]["alpha"], cfg.inp.rho, cfg.inp.water_const))
           / GEO([r["k"] for r in q]) for key, q in seen.items()}
    g0, g1, g2, g3 = LOADINGS
    total = lambda e, g: np.array([e[t, 5, g] / e[t, 3, g] for t in T_SET if (t, 5, g) in e and (t, 3, g) in e])
    load = lambda e, M0, a, b: np.array([e[t, M0, b] / e[t, M0, a] for t in T_SET if (t, M0, a) in e and (t, M0, b) in e])
    q14 = np.concatenate([total(e14, g) for g in LOADINGS])
    q78 = np.concatenate([total(e78, g) for g in (g1, g2, g3)])
    ends = [load(e14, M0, g0, g2) for M0 in (3, 5)]
    steps = np.concatenate([load(e14, M0, a, b) for M0 in (3, 5) for a, b in ((g0, g1), (g1, g2), (g0, g2))])
    both = [key for key in e78 if key in e14]
    top = sorted(e14, key=e14.get)[-4:]
    out = {"one_total_n": int((q14 > 1).sum()), "one_total_of": len(q14), "one_total_margin": np.abs(q14 - 1).min(),
           "one_total_least": (1 - 1 / q14).min(), "one_total_most": (1 - 1 / q14).max(),
           "one_load_most": np.abs(np.concatenate(ends) - 1).max(), "one_load_mean": max(abs(v.mean() - 1) for v in ends),
           "one_load_step": np.abs(steps - 1).max(), "one78_total_n": int((q78 > 1).sum()), "one78_total_of": len(q78),
           "one78_total_10": GEO(total(e78, g1)), "one78_total_28": GEO(total(e78, g2)), "one78_total_48": GEO(total(e78, g3)),
           "one78_load_3": GEO(load(e78, 3, g1, g2)), "one78_load_5": GEO(load(e78, 5, g1, g2)), "one78_load_7": GEO(load(e78, 7, g1, g2)),
           "one14_load_7": GEO(load(e14, 7, g1, g2)), "one78_5to7": GEO([e78[t, 7, g2] / e78[t, 5, g2] for t in T_SET if (t, 7, g2) in e78]),
           "rank_n": len(both), "rank_sets": float(spearmanr([e78[x] for x in both], [e14[x] for x in both])[0]),
           "rank_top": sum(x[1] in (7, 9) and x[2] == g2 for x in top)}
    pooled = lambda e: {(M0, g): GEO(v) for M0 in (3, 5, 7, 9) for g in LOADINGS if (v := [e[t, M0, g] for t in T_SET if (t, M0, g) in e])}
    return out | {"_mean14": pooled(e14), "_mean78": pooled(e78), "_n14": {(M0, g): sum((t, M0, g) in e14 for t in T_SET) for M0 in (3, 5, 7, 9) for g in LOADINGS},
                  "_n78": {(M0, g): sum((t, M0, g) in e78 for t in T_SET) for M0 in (3, 5, 7, 9) for g in LOADINGS},
                  "_quotients": [("5 over 3 mol/dm3", g, total(e14, g), total(e78, g) if g != g0 else np.array([])) for g in LOADINGS]
                  + [(f"loading {b} over {a}", f"{M0} mol/dm3", load(e14, M0, a, b), load(e78, M0, a, b))
                     for M0 in (3, 5, 7) for a, b in ((g0, g2), (g1, g2), (g1, g3))]}


def hikita(D, cfg):
    """Constant per mole of free MEA of the loaded and the unloaded solution near 1 mol/dm3 (Hikita et al. 1979, 298 K)."""
    out = {}
    for flag, nm in ((1, "loaded"), (0, "unloaded")):
        q = D["hikita"]
        q = q[(q.loaded == flag) & q.free_MEA_mol_dm3.between(0.9, 1.1)].iloc[0]
        out |= {f"hik_{nm}": cfg.hikita_scale * q.kapp_fig12_1_s / q.free_MEA_mol_dm3, f"hik_{nm}_fig10": q.kapp_fig10_1_s / q.free_MEA_mol_dm3,
                f"hik_{nm}_m": q.free_MEA_mol_dm3}
    return out


def factor_table(D, inp=BASE):
    """Factor on both rate constants that Fig. 14 asks for, for every run with 3, 5 or 7 mol/dm3 and a loading above 0.05.

    Returns ``{total MEA: {T: [(loading, factor), ...]}}``. A run for which no factor is enough is left out.
    """
    out = {}
    for T, M0, _, e, al in solutions14(D, Study(inp=inp)):
        if M0 < 9 and al > 0.05:
            try:
                out.setdefault(M0, {}).setdefault(T, []).append((al, rate_factor(T, M0, al, round(e, 12), COARSEN(inp))))
            except ValueError:
                continue
    return {M0: {T: sorted(v) for T, v in d.items()} for M0, d in out.items()}


def table_factor(table, T, M0, alpha):
    """Factor for a solution, linear in loading and temperature between the runs of :func:`factor_table`.

    There is no interpolation in total MEA. Outside the table the function warns and returns nan, which
    :func:`absorption_flux` refuses.
    """
    rows = table.get(M0, {})
    lo, hi = max((t for t in rows if t <= T), default=None), min((t for t in rows if t >= T), default=None)
    f = []
    for t in (lo, hi):
        a, v = zip(*rows[t]) if t is not None else ((np.inf,), (np.nan,))
        if not a[0] - 0.005 <= alpha <= a[-1] + 0.005:
            warnings.warn(f"no factor for {M0} mol/dm3 at a loading of {alpha} and {T} K: outside the runs of Fig. 14", stacklevel=2)
            return float("nan")
        f.append(float(np.interp(alpha, a, v)))
    return f[0] if lo == hi else f[0] + (f[1] - f[0]) * (T - lo) / (hi - lo)


def advice(cfg, table, T=313, M0=5, p_co2=10.0, tau=0.2):
    """Relative change of the flux with the factor of ``table`` at a loading of 0.15 and 0.45, and with that of 3 mol/dm3 at 0.15."""
    def gain(al, source):
        f = table_factor(table, T, source, al)
        f = 1 / f if cfg.invert_f else f
        return absorption_flux(T, M0, al, p_co2, tau, f) / absorption_flux(T, M0, al, p_co2, tau) - 1
    own, high, other = gain(0.15, M0), gain(0.45, M0), gain(0.15, 3)
    return {"adv_low": own, "adv_high": high, "adv_other": other, "adv_short": (1 + own) / (1 + other) - 1}


def by_solution(D, cfg, p_co2=10.0, tau=0.2):
    """Law against every solution of Figs. 7 and 8, grouped by total MEA and loading, with the runs of Fig. 14.

    ``height`` is the packing height that the law gives over the height with the marker's constant, minus 1, for a
    liquid-side controlled flux at ``p_co2`` and contact time ``tau``.
    """
    mk, sol, rows = markers(D, cfg), solutions14(D, cfg), []
    kinds = [(3, 0.1, 0.2), (3, 0.24, 0.3), (3, 0.4, 0.5), (5, 0.05, 0.15), (5, 0.24, 0.35), (5, 0.4, 0.5), (7, 0.05, 0.15),
             (7, 0.24, 0.35), (9, 0.24, 0.35)]
    i = COARSEN(replace(cfg.inp, tau=tau, p_co2=p_co2))
    for M0, a0, a1 in kinds:
        dev, height = {}, {}
        for t in T_SET:
            q = [r for r in mk if r["T"] == t and r["M0"] == M0 and a0 <= r["alpha"] < a1]
            if not q:
                continue
            m, al = GEO([r["m"] for r in q]), q[0]["alpha"]
            f = GEO([r["k"] for r in q]) / law(t, m, water(M0, al, cfg.inp.rho, cfg.inp.water_const))
            dev[t] = 1 / f - 1
            if speciation(t, M0, al)["CO2"] * henry_water(t) / i.chi < p_co2:      # else the solution gives off CO2
                height[t] = flux(t, M0, al, i, round(float(f), 12)) / flux(t, M0, al, i) - 1
        e = [r[3] for r in sol if r[1] == M0 and a0 <= r[4] < a1]
        rows.append({"M0": M0, "alpha": np.mean([r["alpha"] for r in mk if r["M0"] == M0 and a0 <= r["alpha"] < a1]),
                     "m": np.mean([r["m"] for r in mk if r["M0"] == M0 and a0 <= r["alpha"] < a1]), "nT": len(dev), "nH": len(height),
                     "dev_min": min(dev.values()), "dev_max": max(dev.values()), "h_min": min(height.values()),
                     "h_max": max(height.values()), "e_min": min(e), "e_max": max(e)})
    g = {(r["M0"], r["alpha"] > 0.2, r["alpha"] > 0.4): r for r in rows}
    three = [r for r in rows if r["M0"] == 3]
    rich = [g[7, True, False], g[9, True, False]]
    five = [g[5, False, False], g[5, True, False]]
    return {"sol_3M_min": min(r["dev_min"] for r in three), "sol_3M_max": max(r["dev_max"] for r in three),
            "sol_rich_min": min(r["dev_min"] for r in rich), "sol_rich_max": max(r["dev_max"] for r in rich),
            "sol_height_short": min(r["h_min"] for r in rich), "sol_height_long": max(r["h_max"] for r in three),
            "sol_5M_min": min(r["dev_min"] for r in five), "sol_5M_max": max(r["dev_max"] for r in five),
            "sol_rich_e_max": max(r["e_max"] for r in rich), "_solutions": rows}


def check_rows(D):
    """The page's value for every row of data/check_values.csv (inputs ``PLAN``, first reading of Fig. 8)."""
    out = {f"{k}_303": v for k, v in equilibrium_constants(303).items()}
    b = speciation(303, 5, 0.3015)
    out |= {f"bulk_{k}_303_5M_0.3015": v for k, v in b.items()}
    out |= {f"bulk_MEA_303_5M_{a}": speciation(303, 5, a)["MEA"] for a in (0.0996, 0.4725)}
    out["bulk_MEA_293_3M_0.49"] = speciation(293, 3, 0.49)["MEA"]
    for nm, j in (("kRNH2", 0), ("kH2O", 1)):
        p = np.polyfit(1 / TEMPS, np.log([TABLE4[t][j] for t in T_SET]), 1)
        out[f"table4_{nm}_prefactor"], out[f"table4_{nm}_activation_K"] = np.exp(p[1]), -p[0]
    out["eq42_298"], out["eq43_298"] = k_mea(298.0), k_water(298.0)
    m, s14 = 2.15, solutions14(D, Study())
    for t in T_SET:
        aA, aB = loading(t, 5, m), loading(t, 3, m)
        g = table3(t, "B", m) / table3(t, "A", m)
        ratio = lambda kM, kW: (kM * m + kW * water(3, aB)) / (kM * m + kW * water(5, aA))
        out |= {f"gap_table3_{t}": g, f"gap_law_eq42_43_{t}": ratio(k_mea(t), k_water(t)), f"loading_5M_{t}": aA,
                f"loading_3M_{t}": aB, f"gap_law_table4_{t}": ratio(*TABLE4[t][:2]), f"water_ratio_{t}": water(3, aB) / water(5, aA),
                f"water_ratio_rho1.00_{t}": water(3, aB, 1.0) / water(5, aA, 1.0), f"missing_table3_{t}": g / ratio(k_mea(t), k_water(t)),
                f"closed_form_bias_A_{t}": closed_form_bias(t, 5, aA, PLAN, extrapolated_time(t, 5, aA, PLAN)),
                f"closed_form_bias_B_{t}": closed_form_bias(t, 3, aB, PLAN, extrapolated_time(t, 3, aB, PLAN))}
        lean, rich = pair14(D, Study(), t)
        f = [rate_factor(q[0], q[1], q[4], round(q[3], 12), PLAN) for q in (lean, rich)]
        out |= {f"fig14_pair_floor_{t}": (rich[3] / lean[3]) ** 2, f"fig14_factor_lean_{t}": f[0], f"fig14_factor_loaded_{t}": f[1],
                f"fig14_missing_{t}": f[0] / f[1]}
    f8 = D["fig8_first"]
    near = {}
    for s in "AB":
        q = f8[f8.series == s]
        p = np.polyfit(np.log(q.free_MEA_mol_dm3), np.log(q.kapp_1_s), 1)
        out[f"fig8_order_{s}"], out[f"fig8_k_{s}"] = p[0], np.exp(p[1])
        near[s] = GEO(q[q.free_MEA_mol_dm3.between(2.1, 2.2)].kapp_1_s)
    e = np.array([q[3] for q in s14])
    d = digits(D, Study())
    out |= {"fig8_pair_ratio_333": near["B"] / near["A"], "fig14_mean_deviation": (1 - e).mean(), "fig14_max_deviation": (1 - e).max(),
            "fig14_largest_ratio": e.max(), "fig14_factor_floor": float(np.exp(-2 * np.log(e).mean())),
            "fig15_deviation_two_lower": d["c2_fig15_low"], "fig15_deviation_0.4725": d["c2_fig15_high"],
            "D_CO2_303_5M": d_co2(303, 5), "He_water_303": henry_water(303),
            "flux_layer_route_0.3015": thin_layer_flux(303, 5, 0.3015, PLAN, n=1600)}
    for a in (0.0996, 0.3015, 0.4725):
        N, mi, c, kb = at_303(a, PLAN)
        out |= {f"kapp_{a}": law(303, speciation(303, 5, a)["MEA"], water(5, a)), f"flux_{a}": N, f"interface_MEA_{a}": mi,
                f"flux_closed_form_{a}": c, f"k_from_closed_form_over_k_{a}": kb}
    return out


def extrapolated_time(T, M0, alpha, inp):
    """Flux with the first-order time error removed on the grid of ``inp``."""
    return 2 * flux(T, M0, alpha, replace(inp, nt=2 * inp.nt)) - flux(T, M0, alpha, inp)


def at_303(a, inp):
    """Extrapolated flux and interface MEA, closed form, and closed-form constant ratio at 303 K, 5 mol/dm3."""
    N = extrapolated(303, 5, a, inp)
    return N, extrapolated(303, 5, a, inp, item=1), closed_form(303, 5, a, inp), closed_form_bias(303, 5, a, inp, N)


def check_rows_baseline(D):
    """The page's value for every row of data/check_values_baseline.csv (inputs ``BASE``)."""
    out, cfg = {}, Study()
    for a in (0.0996, 0.3015, 0.4725):
        for k, v in zip(("base_flux", "base_interface_MEA", "base_flux_closed_form", "base_k_from_closed_form_over_k"), at_303(a, BASE)):
            out[f"{k}_{a}"] = v
    fa, pr, lv = factors(D, cfg)["_factor"], pair(D, cfg), level(D, cfg, (0.01,), False, False)
    for t, f, p in zip(T_SET, fa, pr):
        for s, M0 in (("A", 5), ("B", 3)):
            al = loading(t, M0, 2.15)
            out[f"base_bias_{s}_{t}"] = closed_form_bias(t, M0, al, BASE, extrapolated_time(t, M0, al, BASE))
        out |= {f"base_factor_lean_{t}": f["3M"], f"base_factor_loaded_{t}": f["5M"], f"base_factor_ratio_{t}": f["ratio"],
                f"markers_ratio_{t}": p["ratio"], f"markers_law_ratio_{t}": p["law"], f"markers_bound_{t}": p["bound"]}
    return out | {"fig14_law_over_uniform_mean": lv["c14_law_mean"], "fig14_uniform_table3_mean": lv["c14_mean_uniform_10"]}

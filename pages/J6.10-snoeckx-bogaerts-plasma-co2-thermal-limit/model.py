"""Equilibrium limits of thermal CO2 splitting, and heat that spreads from a hot core.

Three parts. ``Thermo`` and ``Gas`` give the equilibrium of CO2, CO, O2 and O at one temperature, its
conversion, enthalpy and energy efficiency, the best efficiency (the ceiling) and the two reuse functions
``Gas.ceiling`` and ``Gas.window``. ``HotCore`` is the pymrm model: heat spreads from a core into cold gas
in plug flow, with the composition at local equilibrium. ``BesselRoute`` solves the same linear enthalpy
equation by a series and serves as the independent check. The ``study_*`` functions collect what the page
claims as functions of one ``Config``, so that a break row is one changed field.

Units: kJ, mol, K, bar. Every extensive quantity is per mole of CO2 fed.
"""

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline
from scipy.optimize import fsolve, minimize_scalar
from scipy.special import j0, j1, jn_zeros, jv

from pymrm import NumJac, construct_div, construct_grad, newton
from pymrm.checks import find_roots, observed_orders

R = 8.314462618e-3      # gas constant, kJ/(mol K)
EV = 96.48533212        # kJ/mol per eV/molecule
P_ATM = 1.01325         # bar
T_FEED = 300.0          # feed temperature of the review's examples, K
DH = 283.0              # standard reaction enthalpy as printed (pp. 5808, 5825), kJ/mol
T_TOP = 5000.0          # end of the temperature axis of the review's Fig. 2, K
SPECIES = ("CO2", "CO", "O2", "O")
TAUS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 5.0)


# codehealth: allow params -- a root needs its function, two ends and the options of find_roots
def one_root(fun, lo, hi, **options):
    """Return the only root of ``fun`` on ``[lo, hi]``; raise when there is none or more than one."""
    found = find_roots(fun, lo, hi, **options)
    if len(found["roots"]) != 1 or found["failed"]:
        raise ValueError(f"expected one root on [{lo}, {hi}], found {found['roots']}")
    return found["roots"][0]


# ---------------------------------------------------------------- thermodynamic data

def _nasa7_h(T, a):
    poly = a[0] + T * (a[1] / 2 + T * (a[2] / 3 + T * (a[3] / 4 + T * a[4] / 5)))
    return R * (T * poly + a[5])


def _nasa7_s(T, a):
    return R * (a[0] * np.log(T) + T * (a[1] + T * (a[2] / 2 + T * (a[3] / 3 + T * a[4] / 4))) + a[6])


def _nasa9_h(T, a):
    poly = a[2] + T * (a[3] / 2 + T * (a[4] / 3 + T * (a[5] / 4 + T * a[6] / 5)))
    return R * (-a[0] / T + a[1] * np.log(T) + T * poly + a[7])


def _nasa9_s(T, a):
    poly = T * (a[3] + T * (a[4] / 2 + T * (a[5] / 3 + T * a[6] / 4)))
    return R * (-a[0] / (2 * T**2) - a[1] / T + a[2] * np.log(T) + poly + a[8])


def _shomate_h(T, a):
    t = T / 1000
    return t * (a[0] + t * (a[1] / 2 + t * (a[2] / 3 + t * a[3] / 4))) - a[4] / t + a[5]


def _shomate_s(T, a):
    t = T / 1000
    return 1e-3 * (a[0] * np.log(t) + t * (a[1] + t * (a[2] / 2 + t * a[3] / 3)) - a[4] / (2 * t**2) + a[6])


FORMS = {"nasa7": (_nasa7_h, _nasa7_s, [f"a{i}" for i in range(1, 8)]),
         "nasa9": (_nasa9_h, _nasa9_s, [f"a{i}" for i in range(1, 8)] + ["b1", "b2"]),
         "shomate": (_shomate_h, _shomate_s, list("ABCDEFG"))}


class Thermo:
    """Enthalpy (with formation) and standard entropy at 1 bar of the four species.

    Parameters
    ----------
    tables : dict
        ``{species: (form, rows)}`` with ``form`` a key of ``FORMS`` and ``rows`` the table rows of the
        species (one per temperature range, ascending).
    shift : dict, optional
        ``{species: kJ/mol}`` added to the enthalpy (used by a break row).
    """

    def __init__(self, tables, shift=None):
        self.shift = shift or {}
        self.parts = {}
        for name, (form, rows) in tables.items():
            h, s, columns = FORMS[form]
            self.parts[name] = (h, s, rows["T_max_K"].to_numpy(float)[:-1], rows[columns].to_numpy(float).T)

    @classmethod
    def nasa(cls, rows, shift=None):
        """Seven-coefficient fits of NASA TM-4513 (the page's first data set)."""
        return cls({q: ("nasa7", rows[rows.species == q]) for q in SPECIES}, shift)

    @classmethod
    def janaf(cls, shomate, oxygen_atom, shift=None):
        """NIST-JANAF Shomate rows for CO2, CO and O2 with the nine-coefficient fit of O (second set)."""
        tables = {q: ("shomate", shomate[shomate.species == q]) for q in SPECIES[:3]}
        tables["O"] = ("nasa9", oxygen_atom)
        return cls(tables, shift)

    def _coefficients(self, name, T):
        _, _, breaks, a = self.parts[name]
        return a[:, np.searchsorted(breaks, T, side="left")]

    def h(self, name, T):
        """Enthalpy with the enthalpy of formation, kJ/mol."""
        return self.parts[name][0](T, self._coefficients(name, T)) + self.shift.get(name, 0.0)

    def s(self, name, T):
        """Standard entropy at 1 bar, kJ/(mol K)."""
        return self.parts[name][1](T, self._coefficients(name, T))


# ---------------------------------------------------------------- equilibrium of one hot gas

@dataclass
class State:
    """Equilibrium per mole of CO2 fed: conversion X, O2, O, enthalpy H above the feed, efficiency eta."""

    T: float
    X: float
    O2: float
    O: float  # noqa: E741
    H: float
    eta: float
    y: float

    @property
    def yield_super(self):
        """CO per CO2 fed when every O atom takes an oxygen from a CO2 left (super-ideal quench)."""
        return self.X + np.minimum(self.O, 1 - self.X)


class Gas:
    """CO2 heated to one temperature at constant pressure, at equilibrium with CO, O2 and O.

    Parameters
    ----------
    thermo : Thermo
    p_bar : float
        Pressure in bar.
    atoms : float
        1 with O atoms; a tiny number leaves them out (a reading scored by the page).
    t_feed : float
        Feed temperature, K.
    """

    def __init__(self, thermo, p_bar=P_ATM, atoms=1.0, t_feed=T_FEED):
        self.thermo, self.p, self.atoms, self.t_feed = thermo, p_bar, atoms, t_feed
        self.h_feed = float(thermo.h("CO2", t_feed))
        self._best = None

    def constants(self, T):
        """K1 = p_CO y / p_CO2 and K2 = p_O / y with y = sqrt(p_O2 / 1 bar), and the enthalpies."""
        h = {q: self.thermo.h(q, T) for q in SPECIES}
        g = {q: h[q] - T * self.thermo.s(q, T) for q in SPECIES}
        k1 = np.exp(-(g["CO"] + g["O2"] / 2 - g["CO2"]) / (R * T))
        k2 = self.atoms * np.exp(-(g["O"] - g["O2"] / 2) / (R * T))
        return k1, k2, h

    def closure(self, T, y):
        """Composition, enthalpy and ln(sum of partial pressures / p) for given T and y."""
        k1, k2, h = self.constants(T)
        o2, o = y * y, k2 * y
        co = 2 * o2 + o                              # oxygen balance, O : C = 2
        carbon = co + co * y / k1
        X = co / carbon
        H = X * h["CO"] + (1 - X) * h["CO2"] + (o2 * h["O2"] + o * h["O"]) / carbon - self.h_feed
        return X, o2 / carbon, o / carbon, H, np.log((carbon + o2 + o) / self.p)

    def state(self, T):
        """Equilibrium at temperature(s) ``T``: one unknown per temperature, ln y, by Newton.

        The total pressure is 2 K2 y + (3 + K2/K1) y^2 + (2/K1) y^3. Its logarithm is convex and increasing
        in ln y, with a slope between 1 and 3, so Newton converges from any start.
        """
        T = np.asarray(T, float)
        k1, k2, _ = self.constants(T)
        ly = np.zeros_like(T)
        for _ in range(200):
            y = np.exp(ly)
            a, b, c = 2 * k2 * y, (3 + k2 / k1) * y**2, 2 * y**3 / k1
            total = a + b + c
            step = np.log(total / self.p) * total / (a + 2 * b + 3 * c)
            ly = ly - step
            if np.max(np.abs(step)) < 1e-13:
                break
        else:
            raise RuntimeError("equilibrium did not converge")
        y = np.exp(ly)
        X, o2, o, H, _ = self.closure(T, y)
        hot = H > 0
        return State(T, X, o2, o, H, np.where(hot, DH * X / np.where(hot, H, 1.0), 0.0), y)

    def best(self):
        """State of the largest efficiency on one temperature (the ceiling)."""
        if self._best is None:
            self._best = self.state(best_temperature(lambda T: self.state(T).eta))
        return self._best

    def at_x(self, X):
        """State with conversion ``X`` (all gas at one temperature)."""
        return self.state(one_root(lambda T: float(self.state(T).X) - X, 1200.0, 5950.0))

    def at_h(self, H):
        """State with enthalpy ``H`` above the feed, kJ/mol."""
        return self.state(one_root(lambda T: float(self.state(T).H) - H, 310.0, 5950.0))

    def super_ideal(self):
        """State of the largest super-ideal yield per energy: the kink where O = CO2, all CO2 used up."""
        T = one_root(lambda T: float(self.state(T).O - 1 + self.state(T).X), 2200.0, 5000.0)
        eta = [float(q.yield_super * DH / q.H) for q in map(self.state, (T - 5, T, T + 5))]
        if not eta[1] > max(eta[0], eta[2]):
            raise ValueError("the kink is not the optimum")
        return self.state(T), eta[1]

    def _check_range(self, X):
        if not 0.01 * P_ATM * (1 - 1e-12) <= self.p <= 10 * P_ATM * (1 + 1e-12):
            raise ValueError("the reuse functions were tried from 0.01 to 10 atm")
        if not 0 < X < 1:
            raise ValueError("the conversion is a fraction between 0 and 1")

    def ceiling(self, X):
        """Largest efficiency that equilibrium with ideal quench allows at total conversion ``X``.

        Any distribution of the heat over the gas is allowed, each part at one temperature up to 5000 K.
        Raises for a conversion above that of 5000 K and outside 0.01 to 10 atm.
        """
        self._check_range(X)
        if X <= self.best().X:
            return float(self.best().eta)
        if X > self.state(T_TOP).X:
            raise ValueError("the conversion needs more than 5000 K, where C atoms are no longer negligible")
        return float(self.at_x(X).eta)

    def window(self, X, eta):
        """Smallest and largest heated share for which equilibrium allows efficiency ``eta`` or more at ``X``.

        The share is heated to one temperature, the rest stays cold, and the CO is kept on cooling. Raises
        when no share reaches the point.
        """
        self._check_range(X)
        if eta >= self.best().eta:
            raise ValueError("at or above the ceiling: no window of heated shares gives this point")
        if eta < self.state(1200.0).eta:
            raise ValueError("the efficiency is a fraction; this one is below that of gas at 1200 K")
        t_best = float(self.best().T)

        def gap(T):
            return float(self.state(T).eta) - eta
        low = self.state(one_root(gap, 1200.0, t_best)).X
        high = self.state(one_root(gap, t_best, T_TOP) if gap(T_TOP) < 0 else T_TOP).X
        if X > high:
            raise ValueError("above the line for gas that is all heated, at a conversion where no gas can stay cold")
        return float(X / high), float(min(X / low, 1.0))


def best_temperature(eta, lo=2000.0, hi=5400.0, step=0.05):
    """Temperature of the only maximum of ``eta``: a scan, then the root of the central difference."""
    grid = np.linspace(lo, hi, 171)
    rise = np.sign(np.diff([float(eta(T)) for T in grid]))
    turn = np.flatnonzero(np.diff(rise))
    if len(turn) != 1 or rise[0] < 0:
        raise ValueError("expected one interior maximum")
    return one_root(lambda T: float(eta(T + step)) - float(eta(T - step)), grid[turn[0]], grid[turn[0] + 2], n_scan=5)


class GibbsRoute:
    """The same equilibrium by element potentials (Gibbs minimum): the second route for the limit.

    x_i = exp(-(g_i/RT + ln p) + a_iC l_C + a_iO l_O); unknowns l_C, l_O and ln(total moles per mole of C).
    Shares the thermodynamic data with ``Gas`` and nothing else. Always with O atoms.
    """

    A_C, A_O = np.array([1, 1, 0, 0]), np.array([2, 1, 2, 1])

    def __init__(self, thermo, p_bar=P_ATM):
        self.thermo, self.p = thermo, p_bar

    def state(self, T):
        """Equilibrium at one temperature."""
        h = np.array([float(self.thermo.h(q, T)) for q in SPECIES])
        g = (h - T * np.array([float(self.thermo.s(q, T)) for q in SPECIES])) / (R * T) + np.log(self.p)

        def moles(u):
            x = np.exp(-g + self.A_C * u[0] + self.A_O * u[1])
            return x, np.exp(u[2]) * x

        def balances(u):
            x, n = moles(u)
            return [np.log(x.sum()), np.log(n @ self.A_C), np.log(n @ self.A_O / 2)]
        l_o = 0.5 * (g[2] + np.log(0.3))
        u = fsolve(balances, [g[1] + np.log(0.3) - l_o, l_o, 0.2], xtol=1e-12)
        if np.max(np.abs(balances(u))) > 1e-10:
            raise RuntimeError("element potentials did not converge")
        n = moles(u)[1]
        H = n @ h - float(self.thermo.h("CO2", T_FEED))
        return State(T, n[1], n[2], n[3], H, DH * n[1] / H, float("nan"))

    def best(self):
        """State of the largest efficiency."""
        return self.state(best_temperature(lambda T: self.state(T).eta))


# ---------------------------------------------------------------- heat that spreads from a hot core

class HotCore:
    """Radial spreading of heat from a core into cold gas in plug flow, at local equilibrium (pymrm).

    Unknowns per ring: total enthalpy H/H*, temperature T/T* and ln(y)/10. Rows: transport of H (one
    diffusivity for heat and species, so O : C stays 2), H = h(T, y), and the sum of the partial pressures.
    The time-like variable is Z = D t / R_tube^2; tau = D t / r_core^2 = Z / share.

    Parameters
    ----------
    gas : Gas
    share : float
        Share of the gas flow in the core, (r_core / R_tube)^2.
    n : int
        Rings, half of them in the core, so that the step lies on a face.
    ratio : float
        Core enthalpy over H*, the enthalpy at the ceiling.
    expo : float
        Diffusivity proportional to (T/T*)^expo.
    diffusivity, nu, euler : break-row arguments
        Factor on D; geometry of the divergence (1 is cylindrical); backward Euler for the two-stage scheme.
    tol : float
        Newton tolerance on the scaled unknowns.
    """

    # codehealth: allow params -- physical inputs of one model and the arguments of its break rows
    def __init__(self, gas, share, n, ratio=1.0, expo=0.0, *, diffusivity=1.0, nu=1, euler=False, tol=1e-10):
        if not 0 < share < 1 or n % 2:
            raise ValueError("share is a fraction between 0 and 1, and n is even")
        self.gas, self.share, self.expo, self.euler, self.tol = gas, share, expo, euler, tol
        self.diffusivity = diffusivity
        self.H_ref, self.T_ref = float(gas.best().H), float(gas.best().T)
        edge = np.sqrt(share)
        self.r_f = np.concatenate([np.linspace(0, edge, n // 2 + 1), np.linspace(edge, 1, n // 2 + 1)[1:]])
        self.r_c = 0.5 * (self.r_f[1:] + self.r_f[:-1])
        self.dr = np.diff(self.r_f)
        self.weight = np.diff(self.r_f**2)              # share of the plug flow in each ring, sum 1
        self.shape = (n, 3)
        # dH/dr = 0 at the axis and at the wall
        closed = {"a": 1, "b": 0, "d": 0}
        self.grad, _ = construct_grad((n, 1), self.r_f, self.r_c, bc=(closed, closed), axis=0)
        self.div = construct_div((n, 1), self.r_f, nu=nu, axis=0)
        self.laplace = self.div @ self.grad
        self.unit = sp.eye_array(n, format="csc")
        self.first = sp.kron(self.unit, np.array([[1.0], [0.0], [0.0]]), format="csc")   # row and field H
        self.numjac = NumJac(self.shape)
        self.start_H = np.where(self.r_c < edge, ratio, 0.0)
        self.u = self._start(ratio)

    def _start(self, ratio):
        hot, cold = self.gas.at_h(ratio * self.H_ref), self.gas.state(T_FEED)
        u = np.empty(self.shape)
        for mask, H, q in ((self.start_H > 0, ratio, hot), (self.start_H == 0, 0.0, cold)):
            u[mask] = (H, float(q.T) / self.T_ref, np.log(float(q.y)) / 10)
        return u

    def _local(self, u):
        """The two algebraic rows (the transport row is added with its own exact Jacobian)."""
        _, _, _, H, pressure = self.gas.closure(u[:, 1] * self.T_ref, np.exp(10 * u[:, 2]))
        return np.stack([np.zeros(len(u)), u[:, 0] - H / self.H_ref, pressure], axis=1)

    def _spread(self, u):
        """Divergence of the enthalpy flux as a matrix; harmonic face mean for D(T)."""
        if self.expo == 0:
            return self.diffusivity * self.laplace
        d = self.diffusivity * u[:, 1]**self.expo
        face = np.ones(len(self.r_f))
        face[1:-1] = (self.dr[1:] + self.dr[:-1]) / (self.dr[1:] / d[1:] + self.dr[:-1] / d[:-1])
        return self.div @ sp.diags_array(face, format="csc") @ self.grad

    def _stage(self, known, dz, guess):
        def residual(u):
            matrix = self.unit - dz * self._spread(u)     # D(T) is lagged by one Newton iteration
            res, jac = self.numjac(self._local, u)
            res = res.reshape(self.shape).copy()
            res[:, 0] += matrix @ u[:, 0] - known
            return res, jac + self.first @ matrix @ self.first.T
        sol = newton(residual, guess, tol=self.tol, maxfev=60)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.x

    def _step(self, dz):
        """One step: backward Euler, or the two-stage L-stable scheme of second order."""
        old = self.u[:, 0].copy()
        if self.euler:
            self.u = self._stage(old, dz, self.u)
            return
        g = 1 - 1 / np.sqrt(2)
        mid = self._stage(old, g * dz, self.u)
        self.u = self._stage(old + (1 - g) / g * (mid[:, 0] - old), g * dz, mid)

    def conversion(self):
        """Conversion ring by ring."""
        return self.gas.closure(self.u[:, 1] * self.T_ref, np.exp(10 * self.u[:, 2]))[0]

    def march(self, m, taus=TAUS):
        """March with ``m`` steps equal in sqrt(tau) between read-outs.

        Returns efficiency, conversion and relative enthalpy error at each ``tau``.
        """
        out, z = [], 0.0
        total = self.weight @ self.start_H
        for tau in taus:
            nodes = np.linspace(np.sqrt(z), np.sqrt(tau * self.share), m + 1)**2
            for dz in np.diff(nodes):
                self._step(dz)
            z = tau * self.share
            X, H = self.weight @ self.conversion(), self.weight @ self.u[:, 0]
            out.append((DH * X / (H * self.H_ref), X, H / total - 1))
        return np.array(out).T


class BesselRoute:
    """The same spreading by a Bessel series for the enthalpy, which is linear when D is constant.

    X(H) is a spline through the equilibrium states and the mean is a Gauss quadrature. ``profile`` is
    ``"step"`` (core at one temperature) or ``"parabola"`` (enthalpy falls as 1 - r^2/(2 r_core^2) to zero, with the
    same energy for the same enthalpy scale).
    """

    def __init__(self, gas, share, profile="step"):
        self.gas, self.share, self.profile = gas, share, profile
        T = np.concatenate([np.linspace(T_FEED, 1000, 141), np.linspace(1002, 5900, 2450)])
        q = gas.state(T)
        self.X_of_H = CubicSpline(q.H, q.X)
        self.H_ref = float(gas.best().H)
        self.zeros = jn_zeros(1, 6000)
        self.weights = {}

    def _amplitude(self, lam):
        c = np.sqrt(self.share)
        if self.profile == "step":
            return 2 * c * j1(lam * c) / (lam * j0(lam)**2)
        return 4 * jv(2, lam * c * np.sqrt(2)) / (lam * j0(lam))**2

    def _nodes(self, tau):
        """Quadrature nodes (enthalpy over the core's scale) and weights at ``tau``; kept for the next call."""
        if tau in self.weights:
            return self.weights[tau]
        c, z = np.sqrt(self.share), tau * self.share
        edge = c if self.profile == "step" else c * np.sqrt(2)
        cut = np.concatenate([np.linspace(0, 1, 25), [edge], edge + np.sqrt(z) * np.linspace(-9, 9, 33)])
        cut = np.unique(np.clip(cut, 0, 1))
        g, w = np.polynomial.legendre.leggauss(20)
        half = 0.5 * np.diff(cut)
        r = (half[:, None] * g + 0.5 * (cut[1:] + cut[:-1])[:, None]).ravel()
        weight = (half[:, None] * w).ravel() * 2 * r
        if tau == 0:
            h = np.where(r < edge, 1.0 if self.profile == "step" else 1 - (r / edge)**2, 0.0)
        else:
            lam = self.zeros[self.zeros**2 * z < 45]
            if len(lam) == len(self.zeros):
                raise ValueError("the series is too short for this tau")
            h = self.share + j0(np.outer(r, lam)) @ (self._amplitude(lam) * np.exp(-lam**2 * z))
        self.weights[tau] = np.clip(h, 0, None), weight
        return self.weights[tau]

    def read(self, tau, ratio=1.0):
        """Efficiency and conversion at ``tau`` for a core enthalpy ``ratio`` times H*."""
        h, weight = self._nodes(tau)
        X = float(weight @ self.X_of_H(ratio * self.H_ref * h))
        return DH * X / (self.share * ratio * self.H_ref), X

    def best_core(self, tau, top):
        """Core enthalpy (over H*, at most ``top``) of the largest efficiency, and that efficiency."""
        grid = np.linspace(0.7, top, 60)
        eta = np.array([self.read(tau, r)[0] for r in grid])
        turn = np.flatnonzero(np.diff(np.sign(np.diff(eta))))
        if len(turn) == 0 and eta[-1] > eta[0]:
            return top, eta[-1]                         # still rising at the hottest core allowed
        if len(turn) != 1:
            raise ValueError("expected one maximum")
        q = minimize_scalar(lambda r: -self.read(tau, r)[0], method="bounded",
                            bounds=(grid[turn[0]], grid[turn[0] + 2]), options={"xatol": 1e-7})
        return q.x, -q.fun

    def core_for(self, tau, X, top):
        """Core enthalpy (over H*) that keeps the total conversion at ``X`` after spreading to ``tau``."""
        return one_root(lambda r: self.read(tau, r)[1] - X, 0.5, top)


def tau_at(gas, share, eta):
    """Spreading at which a core started at the ceiling has fallen to efficiency ``eta``."""
    route = BesselRoute(gas, share)

    def gap(log_tau):
        value = route.read(float(np.exp(log_tau)))[0] - eta
        route.weights.clear()
        return value
    return float(np.exp(one_root(gap, np.log(2e-3), np.log(3.0), n_scan=12, xtol=1e-9)))


# ---------------------------------------------------------------- what the page computes

@dataclass(frozen=True)
class Config:
    """Choices of the page; a break row changes one field."""

    p_atm: float = 1.0              # pressure of the limit
    atoms: float = 1.0              # 1: with O atoms; 1e-30: without
    recipe: bool = False            # energy cost by the recipe of the review's text
    share: float = 0.2              # heated share of the gas flow
    point: tuple = (0.10, 0.45)     # example point: conversion, efficiency
    line_at_share: bool = False     # read the line at the conversion of the heated share
    ceiling_atm: float = 0.0        # pressure for the ceiling of the example only (0: p_atm)
    low_atm: float = 0.05
    high_atm: float = 10.0
    super_atoms: bool = True        # O atoms take an oxygen from CO2 on cooling
    marker_level: str = "ceiling"   # compare the markers with the "ceiling", the "line" or the "super" value
    second_set_shift: float = 0.0   # kJ/mol on the enthalpy of O in the second data set
    core: str = "arc"               # "arc": conversion of the example; "best": T*
    diffusivity: float = 1.0        # factor on D in the pymrm model only
    nu: int = 1
    euler: bool = False
    mean_energy: float = 1.0        # factor on the mean energy of the far end
    conductivity: float = 1.4       # W/(m K), van den Bekerom et al., p. 10
    ladder: tuple = (50, 100, 200)  # rings; steps between read-outs are a tenth
    expo: float = 0.7               # exponent of the sensitivity run with D(T)
    target: float = 0.60            # efficiency target of the review, p. 5826
    quench_bar: float = 0.1         # pressure of the quench of Vermeiren and Bogaerts, bar (their 100 mbar)
    quench_atoms: float = 1e-30     # O atoms in the second pair of numbers of that quench: 1e-30 none, 1 with


# printed percentages of the review, p. 5808: quantity, temperature, value, one unit of the last digit
PRINTED = (("X", 2000, 1.5, 0.1), ("X", 3500, 80.0, 1.0), ("X", 5000, 100.0, 1.0), ("X", 1954, 1.2, 0.1),
           ("X", 3000, 45.0, 1.0), ("eta", 2000, 4.4, 0.1), ("eta", 3500, 47.0, 1.0), ("eta", 5000, 35.0, 1.0))
RECIPE = {2000: (92.0, 0.015, 245.0), 3500: (184.0, 0.80, 206.0)}   # heat, conversion, reaction enthalpy
COST_3500 = 602.0
# Vermeiren and Bogaerts (2020, manuscript pp. 31 to 33): purely thermal conversion with 4 eV per molecule,
# quenched at maximum conversion, at 100 mbar: conversion and efficiency as printed (fractions)
VERMEIREN = {"X": 0.81, "eta": 0.59, "eV": 4.0, "bar": 0.1}
WINDOWS = ((2000, 0.0145, 0.0155), (3500, 0.795, 0.805))            # printed conversions with half units


class Studies:
    """The page's results as functions of a ``Config``; solves are kept for the length of one run.

    Parameters
    ----------
    data : dict
        Data frames ``nasa``, ``oxygen9``, ``shomate``, ``fig2``, ``fig24``, ``markers`` and
        ``near`` (one marker).
    """

    def __init__(self, data):
        self.data = data
        self.nasa = Thermo.nasa(data["nasa"])
        self.kept = {}

    def _keep(self, key, make):
        if key not in self.kept:
            self.kept[key] = make()
        return self.kept[key]

    def gas(self, p_atm=1.0, atoms=1.0):
        """Gas at ``p_atm`` with the first data set."""
        return self._keep(("gas", p_atm, atoms), lambda: Gas(self.nasa, p_atm * P_ATM, atoms))

    def second_gas(self, shift=0.0):
        """Gas at 1 atm with the second data set."""
        return Gas(Thermo.janaf(self.data["shomate"], self.data["oxygen9"], {"O": shift}))

    def route(self, cfg, share=None, profile="step"):
        """Bessel route for the gas of ``cfg``."""
        share = share or cfg.share
        return self._keep(("bessel", cfg.p_atm, cfg.atoms, share, profile),
                          lambda: BesselRoute(self.gas(cfg.p_atm, cfg.atoms), share, profile))

    # ---- the printed limit
    def printed(self, cfg):
        """The review's printed values and figures against the calculation."""
        gas = self.gas(cfg.p_atm, cfg.atoms)
        rows = []
        for name, T, value, unit in PRINTED:
            calc = 100 * float(getattr(gas.state(float(T)), name))
            if cfg.recipe and name == "eta" and T in RECIPE:
                heat, X, dh = RECIPE[T]
                calc = 100 * DH / (heat / X + dh)
            rows.append((name, T, value, unit, calc, abs(calc - value) / unit))
        q = gas.state(3500.0)
        heat, X, dh = RECIPE[3500]
        cost = heat / X + dh if cfg.recipe else float(q.H / q.X)
        limits = [self.pressure_window(gas, *w) for w in WINDOWS]
        lo, hi = max(w[0] for w in limits), min(w[1] for w in limits)
        fig2, fig24 = self.data["fig2"], self.data["fig24"]
        out = {"c1_max_units": max(r[5] for r in rows), "c1_max_points": max(abs(r[4] - r[2]) for r in rows),
               "c1_rounds": sum(r[5] <= 0.5 for r in rows), "c1_margin": min(abs(r[5] - 0.5) for r in rows),
               "c2_cost_gap": abs(cost / COST_3500 - 1), "c2_cost": cost,
               "c3_lo": lo, "c3_hi": hi, "c3_width": hi - lo, "c3_inside": min(1 - lo, hi - 1),
               "rows": rows, "X3000": float(gas.state(3000.0).X)}
        for curve, name in (("conversion", "X"), ("efficiency", "eta")):
            d = fig2[fig2.curve == curve]
            calc = 100 * getattr(gas.state(d.T_K.to_numpy(float)), name)
            out[f"fig2_rms_{name}"] = float(np.sqrt(np.mean((calc - d.value_pct.to_numpy(float))**2)))
        calc = [100 * float(gas.at_x(x / 100).eta) for x in fig24.conversion_pct]
        out["fig24_rms"] = float(np.sqrt(np.mean((np.array(calc) - fig24.efficiency_pct.to_numpy(float))**2)))
        return out

    @staticmethod
    def pressure_window(gas, T, low, high):
        """Pressures (atm) between which the conversion at ``T`` rounds to the printed value."""
        def ends(X):
            return np.exp(one_root(lambda lp: float(Gas(gas.thermo, np.exp(lp), gas.atoms).state(float(T)).X) - X,
                                   np.log(0.05), np.log(20))) / P_ATM
        return float(ends(high)), float(ends(low))

    # ---- the ceiling
    def limits(self, cfg):
        """Ceiling, its second routes, its pressure dependence and the super-ideal quench."""
        gas = self.gas(cfg.p_atm, cfg.atoms)
        best = gas.best()
        low, high = self.gas(cfg.low_atm, cfg.atoms).best(), self.gas(cfg.high_atm, cfg.atoms).best()
        out = {"c4_eta": 100 * float(best.eta), "c4_X": 100 * float(best.X), "c4_T": float(best.T),
               "c4_O": float(best.O), "c4_H_eV": float(best.H) / EV,
               "c9_low": 100 * float(low.eta), "c9_high": 100 * float(high.eta)}
        gaps = []
        for p, q in ((cfg.p_atm, best), (cfg.low_atm, low), (cfg.high_atm, high)):
            second = self._keep(("gibbs", p), lambda p=p: GibbsRoute(self.nasa, p * P_ATM).best())
            gaps.append(max(abs(q.eta / second.eta - 1), abs(q.X / second.X - 1)))
        out["c4_gibbs_gap"] = float(max(gaps))
        out["c5_second_set"] = 100 * float(self.second_gas(cfg.second_set_shift).best().eta)
        out["c5_gap"] = abs(out["c5_second_set"] - out["c4_eta"])
        if cfg.atoms == 1.0:
            q, eta = gas.super_ideal()
            out["c10_T"] = float(q.T)
            out["c10_super"] = 100 * (eta if cfg.super_atoms else float(q.eta))
        return out

    # ---- the example point and the markers
    def example(self, cfg):
        """The point of the message between the line and the ceiling, and the share that reaches it."""
        gas = self.gas(cfg.p_atm, cfg.atoms)
        X, eta = cfg.point
        local = gas.at_x(X / cfg.share)
        line = local if cfg.line_at_share else gas.at_x(X)
        high = self.gas(cfg.ceiling_atm or cfg.p_atm, cfg.atoms).best()
        if X > high.X:
            raise ValueError("the example lies at a conversion below that of the ceiling")
        top = float(high.eta)
        lo, hi = gas.window(X, eta)
        second = GibbsRoute(self.nasa, cfg.p_atm * P_ATM)
        gibbs = max(abs(getattr(q, k) / getattr(second.state(float(q.T)), k) - 1) for q in (line, local) for k in ("X", "eta"))
        out = {"c6_gibbs_gap": float(gibbs), "c6_line": 100 * float(line.eta), "c6_share_line": 100 * float(local.eta), "c6_T": float(local.T),
               "c7_below_line": 100 * (eta - float(line.eta)), "c7_below_ceiling": 100 * (top - eta),
               "c16_lo": lo, "c16_hi": hi, "c16_margin": min(cfg.share - lo, hi - cfg.share)}
        for T in (1200, 2400, 2700):
            q = gas.state(float(T))
            out[f"x_X_{T}"], out[f"x_eta_{T}"] = 100 * float(q.X), 100 * float(q.eta)
        return out

    def markers(self, cfg):
        """Digitised gliding-arc markers above the ceiling (or, in a break row, above the line)."""
        gas, d = self.gas(cfg.p_atm, cfg.atoms), self.data["markers"]
        eta = d.efficiency_pct.to_numpy(float)
        flat = 100 * float(gas.best().eta)
        extra = 100 * gas.super_ideal()[1] if cfg.super_atoms else flat
        level = np.full(len(d), extra if cfg.marker_level == "super" else flat)
        if cfg.marker_level == "line":
            level = np.array([100 * float(gas.at_x(x / 100).eta) for x in d.conversion_pct])
        above = eta > level
        return {"c8_count": int(above.sum()), "c8_margin": float(np.min(np.abs(eta - level))),
                "c8_kim": int((above & d.series.str.startswith("Kim").to_numpy()).sum()),
                "c8_sun": int((above & d.series.str.startswith("Sun").to_numpy()).sum()),
                "c8_super": int((eta > extra).sum()), "c8_super_margin": float(np.min(np.abs(eta - extra))),
                "highest_below": float(eta[~above].max()) if (~above).any() else np.nan,
                "lowest_above": float(eta[above].min())}

    # ---- spreading
    def core_ratio(self, cfg):
        """Core enthalpy over H*: the core of the example, or the core at the ceiling."""
        if cfg.core == "best":
            return 1.0
        gas = self.gas(cfg.p_atm, cfg.atoms)
        return float(gas.at_x(cfg.point[0] / cfg.share).H / gas.best().H)

    def run(self, cfg, n, expo=0.0):
        """One pymrm solve with ``n`` rings and n/10 steps between read-outs."""
        key = ("core", cfg.p_atm, cfg.atoms, cfg.share, self.core_ratio(cfg), cfg.diffusivity, cfg.nu, cfg.euler, n, expo)
        return self._keep(key, lambda: HotCore(
            self.gas(cfg.p_atm, cfg.atoms), cfg.share, n, self.core_ratio(cfg), expo,
            diffusivity=cfg.diffusivity, nu=cfg.nu, euler=cfg.euler).march(n // 10))

    def limit_run(self, cfg, expo=0.0):
        """Efficiency and conversion at every read-out, Richardson from the two finest grids."""
        a, b = (self.run(cfg, n, expo=expo) for n in cfg.ladder[-2:])
        return b[:2] + (b[:2] - a[:2]) / 3

    def spreading(self, cfg):
        """Spreading from one core: read-outs, orders, second route, balance and far end."""
        eta = self.limit_run(cfg)[0]
        ratio = self.core_ratio(cfg)
        exact = np.array([self.route(cfg).read(tau, ratio)[0] for tau in TAUS])
        table = np.array([self.run(cfg, n)[0] for n in cfg.ladder])
        orders = np.array([observed_orders(lambda n, k=k: table[cfg.ladder.index(n), k], cfg.ladder)["orders"][0]
                           for k in range(len(TAUS) - 1)])
        against = np.log2(np.abs((table[:-1] - exact) / (table[1:] - exact)))
        used = orders[1:6]                               # tau 0.01 to 1
        balance = float(max(np.max(np.abs(self.run(cfg, n)[2])) for n in cfg.ladder))
        gas = self.gas(cfg.p_atm, cfg.atoms)
        far = gas.at_h(cfg.mean_energy * cfg.share * ratio * float(gas.best().H))
        i, j = TAUS.index(0.01), TAUS.index(0.1)
        return {"eta": eta, "X": self.limit_run(cfg)[1], "exact": exact, "table": table, "orders": orders, "against": against,
                "gap": float(max(abs(eta[i] / exact[i] - 1), abs(eta[j] / exact[j] - 1))),
                "gap_all": float(np.max(np.abs(eta / exact - 1))),
                "order_min": float(used.min()), "order_max": float(used.max()),
                "roundoff_ratio": float(np.min(np.abs(table[2] / table[1] - 1)[1:6]) / max(balance, 1e-16)),
                "far_gap": float(abs(eta[-1] / float(far.eta) - 1)), "far_eta": 100 * float(far.eta),
                "balance": balance,
                "eta_001": 100 * float(eta[i]), "eta_01": 100 * float(eta[j]),
                "X_01": 100 * float(self.limit_run(cfg)[1][j])}

    def arc(self, cfg):
        """The core of the example while its heat spreads (claims c11 to c15)."""
        q = self.spreading(cfg)
        line = self.gas(cfg.p_atm, cfg.atoms).at_x(q["X_01"] / 100)    # all gas at one temperature, same conversion
        return {"c13_eta_001": q["eta_001"], "c13_eta_01": q["eta_01"], "c13_gap": q["gap"],
                "c13_X_01": q["X_01"], "c13_line_01": 100 * float(line.eta),
                "c14_arc": q["far_gap"], "c15_arc": q["balance"], "arc": q}

    def base(self, cfg):
        """The core that starts at the ceiling."""
        q = self.spreading(replace(cfg, core="best"))
        return {"c11_gap": q["gap"], "c12_order_min": q["order_min"], "c12_order_max": q["order_max"],
                "c12_roundoff_ratio": q["roundoff_ratio"], "c14_far_gap": q["far_gap"], "c15_balance": q["balance"],
                "c13_best_001": q["eta_001"], "c13_best_01": q["eta_01"], "base": q}

    def cores(self, cfg):
        """Tables of the best core, the parabolic profile and the core that keeps the conversion."""
        gas = self.gas(cfg.p_atm, cfg.atoms)
        top = float(gas.state(T_TOP).H / gas.best().H)
        step, bowl = self.route(cfg), self.route(cfg, profile="parabola")
        taus = (0.0,) + TAUS[:4]
        keep = [step.core_for(tau, cfg.point[0], top) for tau in taus]
        H = np.array(keep) * step.H_ref
        out = {"taus": taus, "top": top, "keep_eta": [100 * step.read(t, k)[0] for t, k in zip(taus, keep)],
               "keep_T": [float(gas.at_h(h).T) for h in H],
               "step": [step.best_core(t, top) if t else (1.0, float(gas.best().eta)) for t in taus],
               "bowl": [bowl.best_core(t, top) for t in taus],
               "same_bowl": [100 * bowl.read(t, self.core_ratio(cfg))[0] for t in taus]}
        out["bowl_X"] = [100 * bowl.read(t, core[0])[1] for t, core in zip(taus, out["bowl"])]
        out.update(s_best_001=100 * out["step"][2][1], s_best_01=100 * out["step"][4][1],
                   s_best_X_01=100 * step.read(0.1, out["step"][4][0])[1],
                   s_bowl_0=100 * out["bowl"][0][1], s_bowl_01=100 * out["bowl"][4][1], s_keep_01=out["keep_eta"][4])
        return out

    def opening(self, cfg):
        """The numbers of the page's opening for other choices: a list of (label, seven numbers)."""
        cases = [("page: 1 atm, four species", self.gas(), cfg.share), ("lower end of the pressure window", self.gas(0.914), cfg.share),
                 ("upper end of the pressure window", self.gas(1.015), cfg.share), ("second data set", self.second_gas(), cfg.share),
                 ("0.05 atm", self.gas(0.05), cfg.share), ("10 atm", self.gas(10.0), cfg.share),
                 ("no O atoms", self.gas(1.0, 1e-30), cfg.share),
                 ("15 % heated", self.gas(), 0.15), ("40 % heated", self.gas(), 0.4)]
        rows = []
        for label, gas, share in cases:
            best, local = gas.best(), gas.at_x(cfg.point[0] / share)
            after = BesselRoute(gas, share).read(0.1, float(local.H / best.H))[0]
            rows.append((label, [100 * float(best.eta), 100 * float(best.X), float(local.T), 100 * float(local.eta),
                                 100 * float(gas.at_x(cfg.point[0]).eta), 100 * after]))
        gas = self.gas()
        best, local = gas.best(), gas.at_x(cfg.point[0] / cfg.share)
        line = 100 * float(gas.at_x(cfg.point[0]).eta)
        eta_after = 100 * self.limit_run(cfg, cfg.expo)[0][TAUS.index(0.1)]
        rows.append((f"D as T^{cfg.expo:g} (the core of the example)", [100 * float(best.eta), 100 * float(best.X), float(local.T),
                                                                          100 * float(local.eta), line, eta_after]))
        bowl = self.route(cfg, profile="parabola")             # parabolic core with the conversion of the example
        ratio = bowl.core_for(0.0, cfg.point[0], float(gas.state(T_TOP).H / best.H))
        rows.append(("parabolic core (T at its centre)", [100 * float(best.eta), 100 * float(best.X), float(gas.at_h(ratio * bowl.H_ref).T),
                                                          100 * bowl.read(0.0, ratio)[0], line, 100 * bowl.read(0.1, ratio)[0]]))
        return {"opening": rows}

    def quench(self, cfg):
        """Purely thermal conversion with 4 eV per molecule at 100 mbar (Vermeiren and Bogaerts, 2020): the equilibrium of this
        page, and the same without O atoms, against the printed 81 and 59 %."""
        energy = VERMEIREN["eV"] * EV
        q = Gas(self.nasa, cfg.quench_bar, cfg.atoms).at_h(energy)
        bare = Gas(self.nasa, cfg.quench_bar, cfg.quench_atoms).at_h(energy)
        best = Gas(self.nasa, cfg.quench_bar, cfg.atoms).best()
        gap = max(abs(100 * float(bare.X) - 100 * VERMEIREN["X"]), abs(100 * float(bare.eta) - 100 * VERMEIREN["eta"]))
        return {"v_T": float(q.T), "v_X": 100 * float(q.X), "v_eta": 100 * float(q.eta),
                "v_T_bare": float(bare.T), "v_X_bare": 100 * float(bare.X), "v_eta_bare": 100 * float(bare.eta), "v_gap_bare": gap,
                "v_best_eta": 100 * float(best.eta), "v_best_eV": float(best.H) / EV}

    def variable(self, cfg):
        """Core at the ceiling with a diffusivity that rises as a power of the temperature."""
        run = self.limit_run(replace(cfg, core="best"), cfg.expo)
        eta = 100 * run[0]
        return {"expo_X": 100 * run[1], "s_expo_001": float(eta[TAUS.index(0.01)]), "s_expo_01": float(eta[TAUS.index(0.1)]), "expo_eta": eta}

    def crossings(self, cfg):
        """Pressures (atm) at which the ceiling falls to 45 % and the super-ideal value to the target."""
        def atm(value):
            return float(np.exp(one_root(value, np.log(0.5), np.log(30.0), n_scan=12, xtol=1e-9)))
        eta = cfg.point[1]
        return {"c9_atm_45": atm(lambda lp: float(Gas(self.nasa, np.exp(lp) * P_ATM, cfg.atoms).best().eta) - eta),
                "c10_atm_60": atm(lambda lp: Gas(self.nasa, np.exp(lp) * P_ATM).super_ideal()[1] - cfg.target)}

    def marker(self, cfg):
        """The digitised marker nearest to the example: what equilibrium allows there."""
        gas, d = self.gas(cfg.p_atm, cfg.atoms), self.data["near"].iloc[0]
        X, eta = float(d.conversion_pct) / 100, float(d.efficiency_pct) / 100
        lo, hi = gas.window(X, eta)
        return {"c17_lo": lo, "c17_hi": hi, "c17_line": 100 * float(gas.at_x(X).eta),
                "c17_share": 100 * float(gas.at_x(X / cfg.share).eta), "near_X": 100 * X, "near_eta": 100 * eta}

    def estimate(self, cfg):
        """Order of magnitude of D t / r_core^2 for two gliding arcs described in the literature (ESTIMATE)."""
        p, T = 0.160, 3000.0
        gas = Gas(self.nasa, p)
        q, step = gas.state(T), 1.0
        kg = 44.0095e-3
        density = 1e5 * p / (1e3 * R * T) * kg / float(1 + q.O2 + q.O)
        heat = 1e3 * float(gas.state(T + step).H - gas.state(T - step).H) / (2 * step) / kg
        D = cfg.conductivity / (density * heat) * p / P_ATM      # D ~ 1/p, conductivity taken independent of p
        arcs = {"Sun 0.5 mm": (0.5e-3, 8e-3), "Sun 0.575 mm": (0.575e-3, 8e-3), "Wang": (1.0e-3, 10e-3)}
        tau = {k: D * t / r**2 for k, (r, t) in arcs.items()}
        time = {k: 1e6 * 0.1 * r**2 / D for k, (r, _) in arcs.items()}
        return {"x_est_tau_min": min(tau.values()), "x_est_tau_max": max(tau.values()),
                "x_est_us_min": min(time.values()), "x_est_us_max": max(time.values()), "x_est_D": D}


def run_studies(studies, cfg, names):
    """Merge the results of the named studies (methods of ``Studies`` that take a ``Config``)."""
    out = {}
    for name in names:
        out.update(getattr(studies, name)(cfg))
    return out


# ---------------------------------------------------------------- the rows of the check table

def _check_states(gas, second, bare):
    out = {}
    for T in (3000, 1954, 2000, 3500, 5000):
        q, j, n = (g.state(float(T)) for g in (gas, second, bare))
        out.update({f"eq_{T}_X": q.X, f"eq_{T}_O": q.O, f"eq_{T}_H": q.H, f"eq_{T}_eff": q.eta,
                    f"eq_{T}_cost_kJ_per_molCO": q.H / q.X, f"eqJ_{T}_X": j.X, f"eqJ_{T}_eff": j.eta,
                    f"eq_{T}_no_atoms_X": n.X, f"eq_{T}_no_atoms_eff": n.eta})
    out["T_at_X_1pct"] = gas.at_x(0.01).T
    return out


def _check_thermo(thermo):
    out = {f"s298_{q}_J_molK": 1e3 * thermo.s(q, 298.15) for q in SPECIES}
    out.update({f"hf298_{q}_kJ": thermo.h(q, 298.15) for q in ("CO2", "CO", "O")})

    def reaction(T, T_o2):
        return thermo.h("CO", T) + thermo.h("O2", T_o2) / 2 - thermo.h("CO2", T)
    for T in (2000.0, 3500.0):
        out[f"heat_CO2_300_{T:.0f}_kJ"] = thermo.h("CO2", T) - thermo.h("CO2", T_FEED)
        out[f"dHr_{T:.0f}_kJ"] = reaction(T, T)
        out[f"dHr_{T:.0f}_without_O2_heat_kJ"] = reaction(T, T_FEED)
    out["dHr_300_kJ"] = reaction(T_FEED, T_FEED)
    return out


def _check_recipe():
    out = {}
    for T, (heat, X, dh) in RECIPE.items():
        half = 0.0005 if X < 0.1 else 0.005
        corners = [(heat + i * 0.5) / (X + j * half) + dh + k * 0.5 for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
        cost = heat / X + dh
        out.update({f"rec_{T}_cost": cost, f"rec_{T}_cost_min": min(corners), f"rec_{T}_cost_max": max(corners),
                    f"rec_{T}_eff": DH / cost})
    out["rec_2000_cost_at_X_1.2pct"] = 92 / 0.012 + 245
    return out


def _check_limits(studies):
    gas = studies.gas()
    out = {}
    windows = {T: studies.pressure_window(gas, T, a, b) for T, a, b in WINDOWS + ((1954, 0.0115, 0.0125),)}
    for T, (lo, hi) in windows.items():
        out[f"p_window_{T}K_lo_atm"], out[f"p_window_{T}K_hi_atm"] = lo, hi
    out["p_window_lo_atm"] = max(w[0] for w in windows.values())
    out["p_window_hi_atm"] = min(w[1] for w in windows.values())
    b = gas.best()
    out.update(best_T=b.T, best_X=b.X, best_O=b.O, best_H=b.H, best_SEI_eV=b.H / EV, best_eff=b.eta,
               bestJ_eff=studies.second_gas().best().eta, best_no_atoms_eff=studies.gas(1.0, 1e-30).best().eta)
    for p in (0.05, 0.1, 0.15, 0.5, 2.0, 10.0):
        q = studies.gas(p).best()
        out[f"best_{p:g}atm_eff"], out[f"best_{p:g}atm_X"] = q.eta, q.X
    for p in (0.05, 1.0, 10.0):
        q, eta = studies.gas(p).super_ideal()
        out[f"super_{p:g}atm_eff"], out[f"super_{p:g}atm_T"] = eta, q.T
    out["ceiling_conversion_f0.2"], out["ceiling_conversion_f0.4"] = 0.2 * b.X, 0.4 * b.X
    return out


def _check_lines(gas):
    out = {}
    for X, share in ((0.05, 0.2), (0.10, 0.2), (0.15, 0.2), (0.20, 0.4)):
        out[f"line_eff_at_X{X:g}"] = gas.at_x(X).eta
        out[f"line_eff_f{share:g}_at_X{X:g}"] = gas.at_x(X / share).eta
    for s in (0.5, 1.0):
        out[f"line_eff_at_SEI{s:g}eV"] = gas.at_h(s * EV).eta
    for X, eta in ((0.06, 0.40), (0.10, 0.40), (0.10, 0.45), (0.029, 0.343)):
        lo, hi = gas.window(X, eta)
        out[f"window_X{X:g}_eff{eta:g}_fmin"], out[f"window_X{X:g}_eff{eta:g}_fmax"] = lo, hi
    low = Gas(gas.thermo, 0.1, t_feed=298.15)                    # condition of van den Bekerom et al.
    for s in (1, 2, 4, 4.89):
        q = low.at_h(s * EV)
        out[f"vdb_100mbar_SEI{s:g}_X"], out[f"vdb_100mbar_SEI{s:g}_eff"] = q.X, q.eta
    out["vdb_100mbar_best_SEI_eV"], out["vdb_100mbar_best_eff"] = low.best().H / EV, low.best().eta
    return out


def _check_spreading(studies, cfg):
    gas = studies.gas()
    routes = {f: studies.route(cfg, f) for f in (0.1, 0.2, 0.4)}
    top = float(gas.state(T_TOP).H / gas.best().H)
    out = {"core_ratio_5000K": top}
    best = replace(cfg, core="best")
    for tau, eta, eta_t in zip(TAUS, studies.limit_run(best)[0], studies.limit_run(best, 0.7)[0]):
        out[f"spread_f0.2_tau{tau:g}_eff"] = eta                 # pymrm; the table's rows are the series
        out[f"spread_f0.4_tau{tau:g}_eff"] = routes[0.4].read(tau)[0]
        if tau < 1:
            out[f"spread_f0.2_expo0.7_tau{tau:g}_eff"] = eta_t
    for f in (0.05, 0.1, 0.2):
        for e in (0.45, 0.40, 0.24):
            out[f"spread_f{f:g}_tau_at_eff{e:g}"] = tau_at(gas, f, e)
    for f, taus in ((0.2, (0.003, 0.01, 0.03, 0.1)), (0.1, (0.01, 0.1)), (0.4, (0.01, 0.03))):
        for tau in taus:
            ratio, eta = routes[f].best_core(tau, top)
            out[f"spread_f{f:g}_tau{tau:g}_best_ratio"], out[f"spread_f{f:g}_tau{tau:g}_best_eff"] = ratio, eta
    return out


def check_table(studies, cfg):
    """Every row of ``data/check_values.csv`` from the page's own functions."""
    gas = studies.gas()
    out = _check_thermo(studies.nasa)
    out.update(_check_states(gas, studies.second_gas(), studies.gas(1.0, 1e-30)))
    out.update(_check_recipe())
    out.update(_check_limits(studies))
    out.update(_check_lines(gas))
    out.update(_check_spreading(studies, cfg))
    return {k: float(v) for k, v in out.items()}

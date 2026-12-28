"""Models for page J6.3: the 17-reaction CO2 chemistry of Aerts et al. (2015) and the heat balance of the gap.

`Chemistry` holds the rate constants, `Pulsed` runs the gas through a train of discharge pulses (scipy),
`steady_conversion` and `stop_conversion` give the level at which the conversion stops, by integration and by hand.
`Gap` is the pymrm model: conduction in the annular gap, steady and marched in time. The chemistry works in cm, s and
molecules per cm3, as the paper does; the gap works in SI units.
"""

import warnings
from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import root

from pymrm import NumJac, checks, construct_div, construct_grad, newton

KB = 1.380649e-23          # J/K
R_GAS = 8.314462618        # J/(mol K)
P_ATM = 101325.0           # Pa
T_PULSE = 0.029            # s between two pulses (Aerts et al. 2015, PDF p. 16)
E_PULSE = 129.0 / 172.0    # J/cm3 per pulse in the model: 129 J/cm3 (Figs. 11, 12) in 5 s = 172 pulses
N_FIG = 172                # pulses covered by Fig. 11
SPECIES = ("CO2", "CO", "O", "O2", "O3")
N_A = 6.02214076e23        # 1/mol
R_CAL = 1.987204           # cal/(mol K)
NU_RATIO = np.pi**2 / 7.541   # Nusselt number of plug flow over that of laminar flow between two plates at constant temperature


def density(T, p_atm=1.0):
    """Molecules per cm3 of an ideal gas."""
    return p_atm * P_ATM / (KB * T) * 1e-6


def falloff_three_body(T, low, high=None, factor=1.0, p_atm=1.0):
    """Three-body constant (cm6/s) of a Lindemann fall-off reaction, for a gas that consists of the one collider.

    Parameters
    ----------
    T : float
        Temperature, K.
    low : tuple
        Low-pressure limit ``(A, E)``: A in cm6/mol2/s, E in cal/mol (GRI-Mech 3.0 units).
    high : tuple or None
        High-pressure limit ``(A, E)``: A in cm3/mol/s, E in cal/mol. None leaves the limit out.
    factor : float
        Collision efficiency of the gas as the third body, multiplying the low-pressure limit.
    p_atm : float
        Pressure in atm.
    """
    k0 = factor * low[0] / N_A**2 * np.exp(-low[1] / (R_CAL * T))
    if high is None:
        return float(k0)
    kinf = high[0] / N_A * np.exp(-high[1] / (R_CAL * T))
    return float(k0 / (1.0 + k0 * density(T, p_atm) / kinf))


def temperature_of(n_cm3, p_atm=1.0):
    """Temperature (K) of an ideal gas with `n_cm3` molecules per cm3."""
    return p_atm * P_ATM / (KB * n_cm3 * 1e6)


@dataclass(frozen=True)
class Chemistry:
    """Rate constants of Table 1 (PDF p. 9), in cm3/s and cm6/s.

    `k1` to `k10` are numbers. `k13` to `k17` are tuples `(A, n, Tref, E)` for `A (T/Tref)^n exp(-E/T)`.
    Reactions 7 and 12 are left out and reaction 11 is taken as immediate (see the page).
    """

    k1: float = 5.4e-11    # e + CO2 -> CO2+ + 2 e, followed at once by R11
    k2: float = 5.8e-11    # e + CO2 -> CO + O + e
    k3: float = 7.0e-12    # e + CO2 -> CO + O-
    k4: float = 2.0e-9     # e + O3 -> O + O2 + e
    k5: float = 2.0e-9     # e + O2 -> O + O + e
    k6: float = 4.0e-11    # e + O2 -> O + O-
    k8: float = 5.5e-10    # O- + CO -> CO2 + e
    k9: float = 1.0e-12    # O- + O2 -> O3 + e
    k10: float = 3.0e-10   # O- + O3 -> O2 + O2 + e
    n10: float = 2.0       # O2 made by R10 (defect: another number breaks the atom balance)
    k13: tuple = (5.2e-35, 0.0, 1.0, -900.0)            # O + O + M -> O2 + M
    k14: tuple = (4.5e-34, -2.70, 298.0, 0.0)           # O + O2 + M -> O3 + M
    k15: tuple = (8.0e-12, 0.0, 1.0, 17130.0 / R_GAS)   # O + O3 -> O2 + O2, 17.13 read as kJ/mol (CHOSEN)
    k16: tuple = (1.7e-33, 0.0, 1.0, 1510.0)            # O + CO + M -> CO2 + M
    k17: tuple = (4.1e-10, 0.0, 1.0, 11430.0)           # O3 + M -> O2 + O + M

    def k(self, name, T):
        """Value of `k13` to `k17` at temperature `T`."""
        A, n, Tref, E = getattr(self, name)
        return A * (T / Tref) ** n * np.exp(-E / T)

    def thermal(self, T):
        """`k13` to `k17` at `T` as plain floats."""
        return tuple(float(self.k(f"k{i}", T)) for i in range(13, 18))

    def scaled(self, name, factor):
        """A copy with one constant multiplied by `factor`."""
        old = getattr(self, name)
        return replace(self, **{name: (old[0] * factor, *old[1:]) if isinstance(old, tuple) else old * factor})

    def frozen(self, name, T):
        """A copy in which one thermal constant keeps its value at `T` at every temperature."""
        return replace(self, **{name: (float(self.k(name, T)), 0.0, 1.0, 0.0)})

    @property
    def split(self):
        """k1 + k2 + k3, all CO2 split by electrons."""
        return self.k1 + self.k2 + self.k3


@dataclass
class Run:
    """State after each pulse (rows) of a pulsed run; densities in cm-3, `r16` and `r8` are means over a pulse in cm-3 s-1."""

    y: np.ndarray
    r16: np.ndarray
    r8: np.ndarray
    fluence: np.ndarray

    @property
    def atom_gap(self):
        """Largest relative departure of O atoms from twice the C atoms."""
        co2, co, o, o2, o3 = self.y.T
        return float(np.abs((2 * co2 + co + o + 2 * o2 + 3 * o3) / (2 * (co2 + co)) - 1).max())

    @property
    def conversion(self):
        """CO/(CO + CO2) after each pulse."""
        return self.y[:, 1] / (self.y[:, 0] + self.y[:, 1])

    def at(self, energy):
        """Conversion after the pulse nearest to `energy` (J/cm3, model); the pulse is a data row, not a crossing."""
        return float(self.conversion[round(energy / E_PULSE) - 1])


class Pulsed:
    """The gas at one temperature under a train of instantaneous pulses, at constant volume between them.

    Parameters
    ----------
    chem : Chemistry
    T : float
        Gas temperature, K.
    fig11 : ndarray
        Columns t (s) and the rates of R1, R2 and R3 (cm-3 s-1) of Fig. 11.
    shares : {"table", "figure"}
        R1 : R2 : R3 from the constants of Table 1, or from Fig. 11 with the fluence from R2 alone.
    method, rtol, atol
        Of `solve_ivp`; `atol` in cm-3.
    """

    def __init__(self, chem, T, fig11, *, p_atm=1.0, shares="table", method="LSODA", rtol=1e-9, atol=1e4):
        self.chem, self.T, self.fig11 = chem, T, fig11
        self.M0 = density(T, p_atm)
        self.k = chem.thermal(T)
        self.shares = shares
        self.opt = dict(method=method, rtol=rtol, atol=atol)

    def _drawn(self, pulse):
        """R1, R2 and R3 of Fig. 11 at the time of a pulse, constant after pulse 172 (cm-3 s-1)."""
        t = min(pulse, N_FIG) * T_PULSE
        return np.array([np.interp(t, self.fig11[:, 0], self.fig11[:, j]) for j in (1, 2, 3)])

    def _events(self, pulse):
        """R1, R2 and R3 per unit fluence and per CO2 (cm3/s)."""
        c = self.chem
        if self.shares == "table":
            return np.array([c.k1, c.k2, c.k3])
        drawn = self._drawn(pulse)
        return c.k2 * drawn / drawn[1]

    def dose(self, y, phi, pulse=1):
        """Densities just after a pulse with fluence `phi` (the integral of the electron density, s/cm3), and the CO burnt by O-."""
        c = self.chem
        co2, co, o, o2, o3 = y
        r1, r2, r3 = self._events(pulse) * phi * co2
        total = r1 + r2 + r3
        r4 = -o3 * np.expm1(-c.k4 * phi)
        r5 = -o2 * np.expm1(-c.k5 * phi)
        r6 = c.k6 * phi * o2
        w = np.array([c.k8 * (co + total / 2), c.k9 * o2, c.k10 * o3])
        w8, w9, w10 = w / w.sum() * (r3 + r6)       # O- goes to CO, O2 or O3
        return [co2 - total + w8, co + total - w8, o + r1 + r2 + r4 + 2 * r5 + r6,
                o2 + r4 - r5 - r6 - w9 + c.n10 * w10, o3 - r4 + w9 - w10], w8

    def _rhs(self, t, y):
        co2, co, o, o2, o3, _ = y
        k13, k14, k15, k16, k17 = self.k
        M = co2 + co + o + o2 + o3
        a, b, c, d, e = k13 * o * o * M, k14 * o * o2 * M, k15 * o * o3, k16 * o * co * M, k17 * o3 * M
        return [d, -d, -2 * a - b - c - d + e, a - b + 2 * c + e, b - c - e, d]

    def between(self, y):
        """React for one pulse interval; returns the densities and the CO burnt by O atoms."""
        s = solve_ivp(self._rhs, (0.0, T_PULSE), [*y, 0.0], **self.opt)
        if s.status != 0:
            raise RuntimeError(f"integration between pulses stopped: {s.message}")
        return s.y[:5, -1], s.y[5, -1]

    def run(self, n, fluence=None):
        """`n` pulses from pure CO2. Without `fluence`, each pulse up to 172 splits the CO2 that Fig. 11 draws at its time."""
        y = np.array([self.M0, 0.0, 0.0, 0.0, 0.0])
        Y, r16, r8, F = np.empty((n, 5)), np.empty(n), np.empty(n), np.empty(n)
        for i in range(n):
            if fluence is not None:
                phi = fluence[min(i, len(fluence) - 1)]
            elif i < N_FIG:
                phi = self._drawn(i + 1).sum() * T_PULSE / (self._events(i + 1).sum() * y[0])
            else:
                phi = F[N_FIG - 1]
            y, w8 = self.dose(y, phi, i + 1)
            y, d = self.between(y)
            Y[i], r16[i], r8[i], F[i] = y, d / T_PULSE, w8 / T_PULSE, phi
        return Run(Y, r16, r8, F)

    def stop(self, phi, guess):
        """Conversion that one more pulse no longer changes: the fixed point of dose and reaction, atoms conserved."""
        n = self.M0

        def full(x):
            co, o2, o3 = x
            return np.array([1 - co, co, co - 2 * o2 - 3 * o3, o2, o3]) * n

        def change(x):
            y, _ = self.between(self.dose(full(x), phi, N_FIG)[0])
            return (y[[1, 3, 4]] / n - x) * 1e3

        s = root(change, guess[[1, 3, 4]] / n, options=dict(eps=1e-8))
        if not s.success or np.abs(s.fun).max() > 1e-6:
            raise RuntimeError(f"no stationary pulse cycle: {s.message}")
        return float(s.x[0])


def rms_factor(run, fig11, fig12):
    """Root-mean-square factor between a run and 13 drawn numbers: CO, O2, O3 (Fig. 12A) at 0.5, 2 and 5 s, R16 (Fig. 11) also at 0.03 s."""
    logs = []
    for t, co, o2, o3 in fig12:
        logs += list(np.log(run.y[round(t / T_PULSE) - 1, [1, 3, 4]] / (co, o2, o3)))
    for t, r16 in fig11:
        logs.append(np.log(run.r16[round(t / T_PULSE) - 1] / r16))
    return float(np.exp(np.sqrt(np.mean(np.square(logs))))), len(logs)


def steady_conversion(chem, T, *, ne=1e8, p_atm=1.0):
    """Conversion at which nothing changes any more under a steady electron density `ne` (cm-3), at constant pressure.

    Solved as four algebraic balances (O- goes to CO, O2 or O3) in the logarithms of CO, O, O2 and O3 per CO2 fed.
    """
    M, c = density(T, p_atm), chem
    k13, k14, k15, k16, k17 = chem.thermal(T)
    k13, k14, k16, k15, k17 = k13 * M * M, k14 * M * M, k16 * M * M, k15 * M, k17 * M    # densities per M

    def balances(z):
        co, o, o2, o3 = np.exp(z)
        co2 = 1.0 - co
        w = np.array([c.k8 * co, c.k9 * o2, c.k10 * o3])
        w8, w9, w10 = w / w.sum() * ne * (c.k3 * co2 + c.k6 * o2)
        r4, r5, r6 = c.k4 * ne * o3, c.k5 * ne * o2, c.k6 * ne * o2
        a, b, cc, d, e = k13 * o * o, k14 * o * o2, k15 * o * o3, k16 * o * co, k17 * o3
        rates = [c.split * ne * co2 - w8 - d, w9 - w10 - r4 + b - cc - e,
                 r4 - r5 - r6 - w9 + 2 * w10 + a - b + 2 * cc + e]
        return [r / (ne * 1e-10) for r in rates] + [10 * (co - o - 2 * o2 - 3 * o3)]

    x, o, rho = _rule(chem, T, p_atm, True, True)
    o2 = x / (2 + 3 * rho)
    guess = np.log([x, ne * (c.k5 + c.k6) * o / k14, o2, rho * o2])
    s = root(balances, guess, tol=1e-13)
    if np.abs(s.fun).max() > 1e-8:
        raise RuntimeError(f"no steady state found: {s.message}")
    return float(np.exp(s.x[0]))


def _rule(chem, T, p_atm, r6, e_o3):
    """The hand rule: conversion, O2 plus ozone split per O2 split, and O3/O2."""
    k6 = chem.k6 if r6 else 0.0
    kappa = chem.k4 / (chem.k5 + k6) if e_o3 else 0.0
    a = chem.k("k14", T) * density(T, p_atm) / chem.k("k15", T)
    o = (1 + np.sqrt(1 + 4 * kappa * a)) / 2
    rho = a / o
    ratio = (chem.k1 + chem.k2) / ((chem.k5 + k6) * o * chem.k("k16", T) / chem.k("k14", T) + k6 / (2 + 3 * rho))
    return float(ratio / (1 + ratio)), o, rho


def hand_rule(chem, T, *, p_atm=1.0, r6=True, e_o3=True):
    """The level at which the conversion stops, by hand (the page's own rule, see the page for its derivation)."""
    return _rule(chem, T, p_atm, r6, e_o3)[0]


def stop_conversion(T, k14, k15, k16, *, p_atm=1.0, k_split=1.12e-10, k_o3=2.0e-9, k_o2=2.0e-9, k_o2_ion=4.0e-11):
    """Conversion (fraction) at which this CO2 chemistry stops, from your own constants at your temperature.

    Parameters
    ----------
    T : float
        Gas temperature in K, 300 to 450 (the range in which the rule was compared with the full set).
    k14, k15, k16 : float
        Constants at `T` of O + O2 + M (cm6/s), O + O3 (cm3/s) and O + CO + M (cm6/s).
    p_atm : float
        Pressure in atm, 0.5 to 1.
    k_split, k_o3, k_o2, k_o2_ion : float
        Electron constants in cm3/s: k1 + k2, k4, k5 and k6 of Table 1 by default.

    Raises
    ------
    ValueError
        Outside these ranges, for a constant that is not positive and finite, for a three-body constant that is not in cm6/s
        or for k15 outside 1e-18 to 1e-9 cm3/s.

    Warns
    -----
    UserWarning
        When a constant is more than ten times larger or smaller than that of Table 1 at `T`.
    """
    if not 300.0 <= T <= 450.0:
        raise ValueError(f"T = {T} K: the rule was compared with the full set from 300 to 450 K")
    if not 0.5 <= p_atm <= 1.0:
        raise ValueError(f"p_atm = {p_atm}: the rule was compared with the full set from 0.5 to 1 atm")
    given = dict(k14=k14, k15=k15, k16=k16, k_split=k_split, k_o3=k_o3, k_o2=k_o2, k_o2_ion=k_o2_ion)
    for name, value in given.items():
        if not (np.isfinite(value) and value > 0):
            raise ValueError(f"{name} = {value}: a rate constant must be positive")
    for name in ("k14", "k16"):
        if not 1e-38 < given[name] < 1e-30:
            raise ValueError(f"{name} = {given[name]}: expected a three-body constant in cm6/s (1 m6/s = 1e12 cm6/s)")
    if not 1e-18 < k15 < 1e-9:
        raise ValueError(f"k15 = {k15}: expected a two-body constant in cm3/s (1 m3/s = 1e6 cm3/s)")
    table = Chemistry()
    default = dict(k14=table.k("k14", T), k15=table.k("k15", T), k16=table.k("k16", T), k_split=table.k1 + table.k2,
                   k_o3=table.k4, k_o2=table.k5, k_o2_ion=table.k6)
    for name, value in given.items():
        if not 0.1 <= value / default[name] <= 10.0:
            warnings.warn(f"{name} is {value / default[name]:.3g} times Table 1 at {T:g} K; the rule was tried within a factor 10", stacklevel=2)
    flat = lambda k: (k, 0.0, 1.0, 0.0)   # noqa: E731
    chem = Chemistry(k1=0.0, k2=k_split, k4=k_o3, k5=k_o2, k6=k_o2_ion, k14=flat(k14), k15=flat(k15), k16=flat(k16))
    return hand_rule(chem, T, p_atm=p_atm)


# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GapCase:
    """The annular gap: geometry of PDF p. 14; wall temperature and gas properties as stated on the page."""

    power: float = 40.0          # W
    r_in: float = 6.5e-3         # m, rod of 13 mm
    r_out: float = 8.27e-3       # m, tube of 16.54 mm inside
    length: float = 0.090        # m, outer electrode
    T_wall: float = 300.0        # K (CHOSEN)
    lam300: float = 0.01665      # W/(m K), CO2 at 300 K (Bird et al. 2002, Table 9.1-2)
    lam200: float = 0.00950      # W/(m K), CO2 at 200 K (same table)
    cp300: float = 37.1          # J/(mol K)
    cp_slope: float = 0.042      # J/(mol K2)
    lam_factor: float = 1.0      # defect: conductivity
    source_factor: float = 1.0   # defect: source in the pymrm model only
    nu: int = 1                  # defect: geometry of the divergence (1 = cylinder)

    def __post_init__(self):
        if not (self.power > 0 and self.length > 0 and self.T_wall > 0 and 0 < self.r_in < self.r_out):
            raise ValueError("a gap needs power, length and T_wall above zero and 0 < r_in < r_out")
        if self.r_out > 0.1 or self.length > 10 or self.T_wall < 200:
            raise ValueError("radii and length must be in m and T_wall in K (accepted: r_out up to 0.1 m, length up to 10 m, T_wall from 200 K)")

    @property
    def area(self):
        """Cross-section of the gap, m2."""
        return np.pi * (self.r_out**2 - self.r_in**2)

    @property
    def q(self):
        """Heat per volume, W/m3."""
        return self.power / (self.area * self.length)

    @property
    def m(self):
        """Exponent of the conductivity law."""
        return np.log(self.lam300 / self.lam200) / np.log(300.0 / 200.0)

    def lam(self, T):
        """Conductivity, W/(m K)."""
        return self.lam_factor * self.lam300 * (T / 300.0) ** self.m

    def heat_content(self, T):
        """Integral of p cp/(R T) dT from 300 K, J/m3: the heat stored per volume of gap at constant pressure."""
        return P_ATM / R_GAS * ((self.cp300 - 300.0 * self.cp_slope) * np.log(T / 300.0) + self.cp_slope * (T - 300.0))

    def velocity(self, ml_min):
        """Mean velocity (m/s) at the wall temperature of a flow in normal ml/min (273.15 K, 1 atm)."""
        if ml_min <= 0:
            raise ValueError("the flow must be positive")
        return ml_min * 1e-6 / 60 * self.T_wall / 273.15 / self.area


def exact_profile(case, r):
    """Steady temperature by the Kirchhoff transform: closed form in r."""
    lam0, m = case.lam_factor * case.lam300, case.m
    pre = lam0 * 300.0 / (m + 1)
    ri, ro = case.r_in, case.r_out
    rise = case.q / 4 * ((ro**2 - r**2) - (ro**2 - ri**2) * np.log(ro / r) / np.log(ro / ri))
    return 300.0 * ((case.T_wall / 300.0) ** (m + 1) + rise / pre) ** (1 / (m + 1))


def exact_mean_max(case):
    """Volume mean and maximum of the steady profile (maximum at the zero of the derivative of the closed form)."""
    ri, ro = case.r_in, case.r_out
    mean = quad(lambda r: exact_profile(case, r) * r, ri, ro, epsabs=0, epsrel=1e-12)[0] / ((ro**2 - ri**2) / 2)
    return mean, float(exact_profile(case, np.sqrt((ro**2 - ri**2) / (2 * np.log(ro / ri)))))


class Gap:
    """Conduction across the annular gap with pymrm: one unknown, T/T_wall, on `n` equal cells."""

    def __init__(self, case, n=40):
        self.case, self.n = case, n
        self.r_f = np.linspace(case.r_in, case.r_out, n + 1)
        self.r_c = 0.5 * (self.r_f[1:] + self.r_f[:-1])
        self.volume = 0.5 * (self.r_f[1:] ** 2 - self.r_f[:-1] ** 2)     # per radian and metre
        # both walls: T = T_wall, so T/T_wall = 1
        wall = {"a": 0.0, "b": 1.0, "d": 1.0}
        self.grad, self.grad_bc = construct_grad((n, 1), self.r_f, self.r_c, bc=(wall, wall), axis=0)
        self.div = construct_div((n, 1), self.r_f, nu=case.nu, axis=0)
        # a cell exchanges heat with its two neighbours through lambda(T_face): tridiagonal
        self.numjac = NumJac((n, 1), axes_diagonals=[0])

    def flux(self, u):
        """Heat flux (W/m2, positive outward) at the faces; lambda at the face temperature."""
        T = u.reshape(self.n, 1) * self.case.T_wall
        T_face = np.vstack([[[self.case.T_wall]], 0.5 * (T[1:] + T[:-1]), [[self.case.T_wall]]])
        slope = (self.grad @ u.reshape(-1, 1) + self.grad_bc).reshape(-1, 1) * self.case.T_wall
        return -self.case.lam(T_face) * slope

    def _solve(self, balance, guess):
        def residual(u):
            f, jac = self.numjac(balance, u.reshape(self.n, 1))
            return f.reshape(-1, 1), jac

        s = newton(residual, guess.reshape(-1, 1), tol=1e-11, stagnation=True, bounds=(0.2, 50.0))
        if not s.success:
            raise RuntimeError(f"heat balance did not converge: {s.message}")
        return np.asarray(s.x).reshape(self.n, 1)

    def balance(self, u, q, old=None, dt=None):
        """Heat balance of every cell divided by the heating rate of the electrode."""
        out = (self.div @ self.flux(u).reshape(-1, 1)).reshape(self.n, 1) - q
        if dt is not None:
            H = self.case.heat_content
            out = out + (H(u * self.case.T_wall) - H(old * self.case.T_wall)) / dt
        return out / self.case.q

    def mean(self, u):
        """Volume mean of T (K)."""
        return float((u[:, 0] * self.volume).sum() / self.volume.sum() * self.case.T_wall)

    def steady(self):
        """Steady profile T/T_wall under heating."""
        q = self.case.q * self.case.source_factor
        # start from the closed-form peak of a constant conductivity, as a parabola
        s = (self.r_c - self.case.r_in) / (self.case.r_out - self.case.r_in)
        guess = 1.0 + 0.3 * 4 * s * (1 - s)
        return self._solve(lambda u: self.balance(u, q), guess)

    def march(self, u0, q, dt, t_end, *, drop_inner_wall=False):
        """Backward Euler. Returns times, mean temperatures, the last profile and the gap in the heat balance (relative)."""
        u, t, means = u0, [0.0], [self.mean(u0)]
        V, H = self.volume, self.case.heat_content
        stored0 = float((H(u0[:, 0] * self.case.T_wall) * V).sum())
        put_in = lost = 0.0
        for i in range(round(t_end / dt)):
            old = u
            u = self._solve(lambda v, old=old: self.balance(v, q, old, dt), old)
            F = self.flux(u)[:, 0]
            put_in += q * V.sum() * dt
            lost += (F[-1] * self.r_f[-1] - (0.0 if drop_inner_wall else F[0] * self.r_f[0])) * dt
            t.append((i + 1) * dt)
            means.append(self.mean(u))
        stored = float((H(u[:, 0] * self.case.T_wall) * V).sum()) - stored0
        return np.array(t), np.array(means), u, abs(put_in - lost - stored) / max(put_in, abs(stored))


def peclet(case, ml_min):
    """Peclet number of the flow in the gap: mean velocity times gap width over the thermal diffusivity of CO2 at the wall temperature."""
    alpha = case.lam300 / (P_ATM / (R_GAS * case.T_wall) * case.cp300)
    return case.velocity(ml_min) * (case.r_out - case.r_in) / alpha


def length_behind(case, march, ml_min, *, expansion=True, laminar=True):
    """Distance (cm) behind the electrode at which the mean gas temperature is within 1 K of the wall, for a flow in normal ml/min (0 °C, 1 atm).

    Conduction along the flow is left out: use it where `peclet` is well above 1, below that the true length is longer.

    Parameters
    ----------
    march : dict
        Result of `thermal_times`: the mean temperature behind the electrode against time (``t_cool``, ``T_cool``) and the time ``tcool``.
    expansion : bool
        Let the velocity follow the mean temperature (constant pressure); otherwise it stays at its value at the wall temperature.
    laminar : bool
        Multiply by `NU_RATIO`, the slower loss of heat of a laminar profile against plug flow (heat conduction only, no conduction along the flow).
    """
    t, T, tc = march["t_cool"], march["T_cool"], march["tcool"]
    path = CubicSpline(t, T / case.T_wall).integrate(0.0, tc) if expansion else tc
    return 100.0 * case.velocity(ml_min) * path * (NU_RATIO if laminar else 1.0)


def crossing(t, y, level):
    """Time at which the spline through the step values passes `level`; raises unless it does so once."""
    s = CubicSpline(t, y)
    found = checks.find_roots(lambda x: float(s(x)) - level, t[0], t[-1], n_scan=400)["roots"]
    if len(found) != 1:
        raise RuntimeError(f"{len(found)} crossings of {level}")
    return float(found[0])


def thermal_times(case, n=40, dts=(1e-3, 5e-4, 2.5e-4), t_heat=0.25, t_cool=0.35, **defect):
    """Time to 90 % of the rise of the mean, and time behind the electrode until the mean is 1 K above the wall.

    Each is a crossing on three time steps, extrapolated (first order in dt). Returns a dictionary with the values,
    the orders seen and the largest gap in the heat balance.
    """
    gap = Gap(case, n)
    hot, cold = gap.steady(), np.ones((n, 1))
    T_hot, Tw = gap.mean(hot), case.T_wall
    q = case.q * case.source_factor
    t90, tcool, closure, history = [], [], 0.0, {}
    for dt in dts:
        t, T, _, c1 = gap.march(cold, q, dt, t_heat, **defect)
        t90.append(crossing(t, T, Tw + 0.9 * (T_hot - Tw)))
        history = dict(t_heat=t, T_heat=T)
        t, T, _, c2 = gap.march(hot, 0.0, dt, t_cool, **defect)
        tcool.append(crossing(t, T, Tw + 1.0))
        history.update(t_cool=t, T_cool=T)
        closure = max(closure, c1, c2)
    order = lambda v: float(np.log2((v[0] - v[1]) / (v[1] - v[2])))   # noqa: E731
    return dict(T_hot=T_hot, t90=2 * t90[2] - t90[1], tcool=2 * tcool[2] - tcool[1], order_t90=order(t90),
                order_tcool=order(tcool), closure=closure, **history)

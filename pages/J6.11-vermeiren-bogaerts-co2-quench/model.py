"""Kinetics of hot CO2: rate constants tested against equilibrium, a closed parcel of gas, and a hot core in cold gas.

``Thermo`` holds the thermodynamic data and gives equilibrium constants and equilibrium states. ``Kinetics`` turns the
rows of a table of printed rate constants into reaction rates. ``Parcel`` follows a closed parcel of gas at constant
pressure (SciPy). ``Core`` is the pymrm model: a hot core that mixes with cold gas in plug flow, with finite-rate
chemistry in every ring. ``pair_ratio`` and ``needed_cooling`` are the two reuse functions. ``Lab`` keeps each solve
of a run, so that a claim and its break row call the same function.

Units: SI, J, mol, K, Pa; number densities in 1/m3. Amounts are per mole of C, that is per mole of CO2 fed.
Species order: CO2, CO, O2, O. Reactions: 1 CO2 (+M) = CO + O (+M), 2 CO2 + O = CO + O2, 3 O2 (+M) = O + O (+M).
"""

import warnings
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from pymrm import construct_coefficient_matrix, construct_div, construct_grad, newton
from pymrm.checks import find_roots, observed_orders

R, NA, KB, QE = 8.314462618, 6.02214076e23, 1.380649e-23, 1.602176634e-19
R_CAL = 1.98720425864                    # cal/(mol K)
EV = QE * NA                             # J/mol for 1 eV per molecule
P0, T0 = 1e5, 300.0                      # standard pressure of the data, Pa; feed temperature, K
DH_EV = 2.93                             # printed reaction enthalpy of CO2 -> CO + 1/2 O2, eV per molecule (p. 10)
SPECIES = ("CO2", "CO", "O2", "O")
NU = np.array([[-1, 1, 0, 1], [-1, 1, 1, -1], [0, 0, -1, 2]], dtype=float)
R_TUBE, C_SLOW = 7e-3, 1e-3              # tube radius (p. 11) and cooling constant of the weakly cooled case
BALANCED = ("GRI", "KV", "CK")           # sets that print one direction; the other follows from equilibrium


def conductivity(T):
    """Heat conductivity of the gas as printed (p. 11), W/(m K)."""
    return (0.071 * T - 2.33) * 1e-3


# codehealth: allow params -- a root needs its function, two ends and the options of find_roots
def one_root(fun, lo, hi, **options):
    """Return the only root of ``fun`` on ``[lo, hi]``; raise when there is none or more than one."""
    found = find_roots(fun, lo, hi, **options)
    if len(found["roots"]) != 1 or found["failed"]:
        raise ValueError(f"expected one root on [{lo:g}, {hi:g}], found {found['roots']}")
    return found["roots"][0]


# ---------------------------------------------------------------------------------------------- thermodynamics
def _anharmonic(we, wx, top):
    """Vibrational energies of levels 0 to ``top`` above the ground level, K (``we`` and ``wx`` in 1/cm)."""
    v = np.arange(top + 1)
    return 1.4387769 * (we * v - wx * v * (v + 1))


class Thermo:
    """Seven-coefficient data of the four species.

    Parameters
    ----------
    rows : iterable
        Rows with ``species``, ``T_min_K``, ``T_max_K`` and ``a1`` to ``a7``, two ranges per species that meet at 1000 K.
    levels_share : float
        Moves the heat taken up by CO2 this share of the way to that of the vibrational levels that the paper lists
        (its Table 1). Equilibrium constants keep the full data. 0 is the data as they are.
    """

    def __init__(self, rows, levels_share=0.0):
        rows = list(rows)
        self.rows, self.levels_share = rows, levels_share
        table = [[[float(getattr(r, f"a{k}")) for k in range(1, 8)] for r in rows
                  if r.species == s and (r.T_min_K < 900) == cold] for cold in (True, False) for s in SPECIES]
        self.cold, self.hot = (np.array([t[0] for t in part]).T for part in (table[:4], table[4:]))
        # listed levels of CO2: four symmetric ones (pp. 8) with the degeneracies of their states, 21 asymmetric ones
        self.level = np.r_[0.0, np.array([0.083, 0.167, 0.252, 0.339]) * QE / KB, _anharmonic(2349.16 + 25, 12.5, 21)[1:]]
        self.weight = np.r_[1.0, 2, 4, 6, 9, np.ones(21)]
        self.h300 = self._h(T0, self.cold)[0]

    def _a(self, T):
        if not isinstance(T, np.ndarray):
            return self.cold if T.real < 1000 else self.hot
        return np.where(np.real(T) < 1000, self.cold[:, :, None], self.hot[:, :, None])

    @staticmethod
    def _sum(terms, a):
        """Sum over the coefficients: ``terms`` (7 powers of T) times ``a`` (7, species[, T])."""
        return np.array(terms) @ a if not isinstance(terms[1], np.ndarray) else sum(t * b for t, b in zip(terms, a))

    def _h(self, T, a):
        return R * self._sum((T, T * T / 2, T**3 / 3, T**4 / 4, T**5 / 5, 1.0, 0.0), a)

    def _levels(self, T):
        """Enthalpy above 300 K and heat capacity of CO2 with the listed levels only, J/mol and J/(mol K)."""
        def mean(t):
            w = self.weight * np.exp(-self.level / t)
            m = w @ self.level / w.sum()
            return m, (w @ self.level**2 / w.sum() - m * m) / t**2
        e, c = mean(T)
        return R * (3.5 * (T - T0) + e - mean(T0)[0]), R * (3.5 + c)

    def h(self, T):
        """Enthalpies, J/mol, elements at 298.15 K as reference."""
        h = self._h(T, self._a(T))
        if self.levels_share:
            h = h.copy()
            h[0] += self.levels_share * (self.h300 + self._levels(T)[0] - h[0])
        return h

    def cp(self, T):
        """Heat capacities, J/(mol K)."""
        a = self._a(T)
        c = R * self._sum((1.0, T, T * T, T**3, T**4, 0.0, 0.0), a)
        if self.levels_share:
            c = c.copy()
            c[0] += self.levels_share * (self._levels(T)[1] - c[0])
        return c

    def gibbs(self, T):
        """Gibbs energies over RT at 1 bar, always from the full data."""
        a = self._a(T)
        return self._sum((1 - np.log(T), -T / 2, -T * T / 6, -T**3 / 12, -T**4 / 20, 1 / T, -1.0), a)

    def K(self, T):
        """Equilibrium constants of reactions 1, 2, 3 in number densities: 1/m3, no unit, 1/m3."""
        g, n0 = self.gibbs(T), P0 / (KB * T)
        return np.array([n0 * np.exp(g[0] - g[1] - g[3]), np.exp(g[0] + g[3] - g[1] - g[2]), n0 * np.exp(g[2] - 2 * g[3])])

    def temperature(self, n, H, guess):
        """Temperature of amounts ``n`` with enthalpy ``H``, by Newton."""
        T = guess
        if not isinstance(H, np.ndarray):                                                   # one parcel: plain numbers, for speed
            T = float(T)
            for _ in range(60):
                step = float(n @ self.h(T) - H) / float(n @ self.cp(T))
                T = min(max(T - step, 200.0), 9000.0)
                if abs(step) < 1e-9 * T:
                    return T
            raise RuntimeError("temperature did not converge")
        for _ in range(60):
            step = ((n * self.h(T)).sum(0) - H) / (n * self.cp(T)).sum(0)
            T = np.clip(T - step, 200.0, 9000.0)
            if np.max(np.abs(step)) < 1e-9 * np.max(T):
                return T
        raise RuntimeError("temperature did not converge")

    def equilibrium(self, T, p):
        """Equilibrium amounts per mole of C at ``T`` and ``p``."""
        g = self.gibbs(T)
        k1, k2 = np.exp(g[0] - g[1] - g[2] / 2), np.exp(g[2] / 2 - g[3])       # CO2 = CO + O2/2; O2/2 = O, in bar

        def pressures(log_y):                                                 # y^2 is the pressure of O2 in bar
            y = np.exp(log_y)
            co = 2 * y * y + k2 * y                                           # O : C = 2
            return np.array([co * y / k1, co, y * y, k2 * y])
        x = pressures(brentq(lambda v: np.log(pressures(v).sum() * P0 / p), -80, 12, xtol=1e-14, rtol=1e-14))
        return x / (x[0] + x[1])

    def equilibrium_at(self, H, p):
        """Equilibrium amounts and temperature at enthalpy ``H`` per mole of C."""
        T = brentq(lambda t: self.equilibrium(t, p) @ self.h(t) - H, 900.0, 5900.0, xtol=1e-10, rtol=1e-14)
        return self.equilibrium(T, p), T

    def at_energy(self, eV, p):
        """Equilibrium of CO2 heated from 300 K with ``eV`` per molecule."""
        return self.equilibrium_at(self.h300 + eV * EV, p)


# ---------------------------------------------------------------------------------------------- rate constants
def _si(row):
    """One table row as (ln A in number densities and SI units, b, E/R in K)."""
    A, unit = float(row.A), row.A_unit
    A *= {"m3/s": 1.0, "m6/s": 1.0, "cm3/(mol s)": 1e-6 / NA, "cm6/(mol2 s)": 1e-12 / NA**2}[unit]
    return np.log(A), float(row.b), float(row.E) * {"K": 1.0, "eV": QE / KB, "cal/mol": 1 / R_CAL}[row.E_unit]


@dataclass(frozen=True)
class Spec:
    """Which rate constants a solve uses.

    ``keep`` has one letter per reaction pair: ``p`` both constants as the set has them, ``r`` the recombination constant
    kept and the other from equilibrium, ``f`` the dissociation constant kept. ``scale`` multiplies constants after that:
    entries ``("1f", 2.0)`` for one direction or ``("3", 0.5)`` for both. ``n4_factors`` replaces the factors 7, 3, 12, 1
    of N4 and ``n4_on_n1`` puts them on N1 too.
    """

    name: str
    keep: str = "ppp"
    scale: tuple = ()
    n4_factors: tuple = None
    n4_on_n1: bool = False


class Kinetics:
    """Reaction rates from a table of printed constants.

    Parameters
    ----------
    rows : iterable
        The rows of ``rate-constants.csv``.
    thermo : Thermo
    spec : Spec
    """

    def __init__(self, rows, thermo, spec):
        self.thermo, self.spec = thermo, spec
        rows = [r for r in rows if r.set == spec.name]
        if not rows:
            raise ValueError(f"no rate constants for the set {spec.name!r}")
        self.lnA, self.b, self.E = np.array([_si(r) for r in rows]).T
        self.F = np.array([[r.x_CO2, r.x_CO, r.x_O2, r.x_O] for r in rows], dtype=float)
        n4 = next((i for i, r in enumerate(rows) if r.label == "N4"), None)
        if spec.n4_factors is not None:
            self.F[n4] = spec.n4_factors
        if spec.n4_on_n1:
            self.F[[r.label == "N1" for r in rows]] = self.F[n4]
        self.free = np.isnan(self.F[:, 0])                       # no collision partner
        self.F[self.free] = 0.0
        self.low = np.array([r.limit == "low" for r in rows])
        self.high = np.array([r.limit == "high" for r in rows])
        self.to = {d: np.array([[float(r.pair == j and r.direction == d and r.limit != "high") for r in rows]
                                for j in (1, 2, 3)]) for d in "fr"}
        self.scale = {"f": np.ones(3), "r": np.ones(3)}
        for key, factor in spec.scale:
            for d in key[1:] or "fr":
                self.scale[d][int(key[0]) - 1] *= factor

    def constants(self, T, c):
        """Pseudo rate constants (3, ...) of both directions at ``T`` and number densities ``c``, collision partner included."""
        lnA, b, E, free = ((v[:, None] for v in (self.lnA, self.b, self.E, self.free)) if isinstance(T, np.ndarray)
                           else (self.lnA, self.b, self.E, self.free))
        k = np.exp(lnA + b * np.log(T) - E / T) * (self.F @ c + free)
        if self.low.any():
            k[self.low] = k[self.low] / (1 + k[self.low] / k[self.high])      # Lindemann fall-off
        kf, kr = self.to["f"] @ k, self.to["r"] @ k
        keep = self.spec.keep
        if self.spec.name in BALANCED or keep != "ppp":
            K = self.thermo.K(T)
            if self.spec.name in BALANCED:
                kf, kr = kf + kr * K, kr + kf / K
        for j, letter in enumerate(keep):
            if letter == "r":
                kf[j] = kr[j] * K[j]
            elif letter == "f":
                kr[j] = kf[j] / K[j]
        return (kf.T * self.scale["f"]).T, (kr.T * self.scale["r"]).T

    def rates(self, T, n, p):
        """Net rates of the three reactions, mol/(m3 s), for amounts ``n`` at ``T`` and ``p``."""
        c = n / n.sum(0) * p / (KB * T)
        kf, kr = self.constants(T, c)
        return np.array([kf[0] * c[0] - kr[0] * c[1] * c[3], kf[1] * c[0] * c[3] - kr[1] * c[1] * c[2],
                         kf[2] * c[2] - kr[2] * c[3]**2]) / NA

    def ratios(self, T, partner=0):
        """Printed ratio of forward and reverse constant over the equilibrium constant, for one collision partner."""
        T = np.atleast_1d(np.asarray(T, dtype=float))
        c = np.zeros((4, T.size))
        c[partner] = 1.0                                                      # it cancels in the ratio
        with np.errstate(divide="ignore", invalid="ignore"):                  # no constant for this partner: nan
            kf, kr = self.constants(T, c)
            return kf / kr / self.thermo.K(T)


# codehealth: allow params -- two constants, a temperature, the data and the reaction
def pair_ratio(kf, kr, T, thermo, reaction=(-1, 1, 1, -1)):
    """Ratio of two rate constants that belong together over the equilibrium constant; 1 when they fit.

    Parameters
    ----------
    kf, kr : float or callable of T
        Forward and reverse constant in molecules, m and s (m3/s, or m6/s with a collision partner).
    T : float or array
        Temperatures, K, inside the range of ``thermo``.
    thermo : Thermo
    reaction : sequence
        Change of the amounts of CO2, CO, O2 and O in the forward direction. Default: CO2 + O = CO + O2.

    Raises
    ------
    ValueError
        For a temperature outside the data, a constant that is not positive, or a reaction that does not balance.

    Warns
    -----
    UserWarning
        When the ratio is outside 1e-3 to 1e3: check the units (cm3 for m3 gives 1e6) and the order of the two constants.
    """
    T, nu = np.asarray(T, dtype=float), np.asarray(reaction, dtype=float)
    lo, hi = min(r.T_min_K for r in thermo.rows), max(r.T_max_K for r in thermo.rows)
    if np.any(T < lo) or np.any(T > hi):
        raise ValueError(f"temperature outside the thermodynamic data, {lo:g} to {hi:g} K")
    if nu.shape != (4,) or not nu.any() or nu[0] + nu[1] or nu @ [2, 1, 2, 1]:
        raise ValueError("the reaction must keep C and O atoms")
    kf, kr = (np.asarray(k(T) if callable(k) else k, dtype=float) for k in (kf, kr))
    if not (np.all(kf > 0) and np.all(kr > 0)):
        raise ValueError("rate constants must be positive")
    g = np.tensordot(nu, thermo.gibbs(np.atleast_1d(T)), 1).reshape(T.shape)
    ratio = kf / kr / (np.exp(-g) * (P0 / (KB * T))**nu.sum())
    if np.any(ratio > 1e3) or np.any(ratio < 1e-3):
        warnings.warn("ratio far from 1: check the units (cm3 for m3 gives 1e6 per collision) and which constant is forward",
                      stacklevel=2)
    return ratio


# ---------------------------------------------------------------------------------------------- closed parcel
HEATING = {2: 0.9753e-3, 3: 2.1220e-3, 4: 3.4584e-3, 5: 4.770e-3}        # s, marks of Fig. 1(a); see the page
FIRST_EV = 0.2216e-3                                                      # s, mark of 1 eV in Fig. 1(a)


def power_steps(eV, time, first=FIRST_EV):
    """Times and powers (W per mole of CO2) of a heating that deposits 1 eV per molecule between consecutive marks of Fig. 1(a).

    The marks are those of 1 eV, 2 eV and so on up to ``eV``, all stretched by ``time`` over the time of the paper.
    """
    marks = [0.0, first] + [HEATING[e] for e in range(2, int(eV) + 1)]
    marks = np.array(marks) * time / HEATING[eV]
    return marks, EV / np.diff(marks)


class Parcel:
    """Closed parcel of gas at constant pressure: heating, maximum of CO, and cooling (SciPy, LSODA or BDF).

    Unknowns: amounts of CO and O, and enthalpy / 1e5; CO2 and O2 follow from C and O atoms, T from the enthalpy.
    """

    def __init__(self, kinetics, p=1e4, rtol=1e-9):
        self.kin, self.thermo, self.p, self.rtol, self.T = kinetics, kinetics.thermo, p, rtol, T0
        # a recombination constant k_f/K grows without limit in cold gas: LSODA then tries states without a temperature
        self.method = "BDF" if "f" in kinetics.spec.keep[::2] else "LSODA"

    @staticmethod
    def amounts(co, o):
        """Amounts of the four species from those of CO and O."""
        return np.array([1 - co, co, 0.5 * (co - o), o])

    def _made(self, T, n):
        """Production of CO and O, per second and mole of C, and the volume."""
        V = n.sum() * R * T / self.p
        r = self.kin.rates(T, n, self.p) * V
        return r[0] + r[1], r[0] - r[1] + 2 * r[2], V

    def _open(self, t, y, power, c):
        n = self.amounts(y[0], y[1])
        self.T = T = float(self.thermo.temperature(n, y[2] * 1e5, self.T))
        co, o, V = self._made(T, n)
        loss = c * 8 * conductivity(T) * (T - T0) / R_TUBE**2 * V             # Eq. 9
        return [co, o, (power - loss) / 1e5]

    # codehealth: allow params -- the arguments of solve_ivp
    def _solve(self, fun, y, t_end, **options):
        s = solve_ivp(fun, (0.0, t_end), y, method=self.method, rtol=self.rtol, atol=1e-13, **options)
        if s.status < 0:
            raise RuntimeError(s.message)
        return s

    def _heating(self, eV, time, c, steps):
        """Time and state along the heating, at constant power or at the stepwise power of ``power_steps``."""
        y = [0.0, 0.0, self.thermo.h300 / 1e5]
        if not steps:
            a = self._solve(self._open, y, time, args=(eV * EV / time, c))
            return a.t, a.y
        marks, powers = power_steps(eV, time)
        t, out = [0.0], [np.array(y)]
        for t0, t1, power in zip(marks[:-1], marks[1:], powers):
            a = self._solve(self._open, out[-1], t1 - t0, args=(power, c))
            t.extend(t0 + a.t[1:])
            out.extend(a.y[:, 1:].T)
        return np.array(t), np.array(out).T

    def heat(self, eV, time=None, c=C_SLOW, steps=False):
        """Heat pure CO2 with ``eV`` per molecule in ``time`` seconds, then wait for the maximum of CO.

        The power is constant, or with ``steps`` it falls in steps between the marks of Fig. 1(a) (``power_steps``).
        Returns a dict with the end of the heating, the maximum and the equilibrium conversion at the enthalpy there.
        """
        time = time or HEATING[eV]
        self.T = T0
        a_t, a_y = self._heating(eV, time, c, steps)
        hot = a_y[:, -1]
        T_max = self.T = float(self.thermo.temperature(self.amounts(*hot[:2]), hot[2] * 1e5, self.T))

        def turn(t, y, power, cc):
            return 1e3 * self._open(t, y, power, cc)[0]
        turn.terminal, turn.direction = True, -1
        b = self._solve(self._open, hot, 1000.0, args=(0.0, c), events=turn)
        if b.status != 1:
            raise RuntimeError("no maximum of CO within 1000 s")
        top = b.y_events[0][0]
        n = self.amounts(*top[:2])
        self.T = T_top = float(self.thermo.temperature(n, top[2] * 1e5, T_max))
        eq = self.thermo.equilibrium_at(top[2] * 1e5, self.p)[0][1]
        return dict(X=top[0], O=top[1], T=T_top, T_max=T_max, X_eq=eq, excess=top[0] - eq, ms=1e3 * (time + b.t_events[0][0]),
                    top=top, hot=hot, path=(np.r_[a_t, time + b.t], np.c_[a_y, b.y]))

    def _given_T(self, y, T_of_t, t_end):
        s = self._solve(lambda t, x: self._made(T_of_t(t), self.amounts(*x))[:2], y[:2], t_end)
        return s.y[:, -1]

    def at_once(self, y):
        """Conversion after an instantaneous drop to 300 K and 100 s of reaction there."""
        return self._given_T(y, lambda t: T0, 100.0)[0]

    def by_law(self, top, c, time=1000.0, full=False):
        """Conversion after ``time`` seconds of cooling with Eq. 9 and the constant ``c``."""
        self.T = 3000.0
        s = self._solve(self._open, top, time, args=(0.0, c))
        return s if full else s.y[0, -1]

    def linear(self, y, T, rate):
        """Share of the CO kept when the gas cools from ``T`` at ``rate`` K/s to 300 K and stays there for 100 s."""
        x = self._given_T(y, lambda t: max(T - rate * t, T0), (T - T0) / rate)
        return self.at_once(x) / y[0]

    # codehealth: allow params -- a root needs its bracket
    def constant_for(self, top, share=0.9, lo=-3.0, hi=3.5, n_scan=8):
        """Cooling constant ``c`` of Eq. 9 that keeps ``share`` of the CO of the state ``top``."""
        return 10**one_root(lambda v: self.by_law(top, 10**v) / top[0] - share, lo, hi, n_scan=n_scan, xtol=1e-6)

    # codehealth: allow params -- a root needs its bracket
    def rate_for(self, top, T, share=0.9, lo=2.5, hi=9.5, n_scan=8):
        """Constant cooling rate, K/s, that keeps ``share`` of the CO of the state ``top``."""
        return 10**one_root(lambda v: self.linear(top, T, 10**v) - share, lo, hi, n_scan=n_scan, xtol=1e-7)


# ---------------------------------------------------------------------------------------------- hot core in cold gas
@dataclass(frozen=True)
class CoreSpec:
    """Conditions and grid of one core run, and the arguments of its break rows.

    ``radius`` of the core in m, ``p`` in Pa, ``ratio`` tube radius over core radius, ``hold`` seconds in the mixed gas,
    ``m`` grid level (10 m rings in the core, 15 m outside), ``steps`` in the marching direction, ``eV`` energy of the core.
    Break rows: ``nu`` geometry, ``gamma`` factor on the diffusivity, ``edge`` rings by which the core is too small,
    ``leak`` share of the flux lost at one face, ``euler`` for the first-order step, ``swapped`` for the marching
    variable with c_C on the wrong side (dt = dZ / c_C).
    """

    radius: float
    p: float = 1e4
    ratio: float = 5.0
    hold: float = 100.0
    m: int = 2
    steps: int = 150
    eV: float = 4.0
    nu: int = 1
    gamma: float = 1.0
    edge: int = 0
    leak: float = 0.0
    euler: bool = False
    swapped: bool = False


class Core:
    """A hot core of dissociated CO2 in cold CO2, plug flow with one molar flux of C, chemistry in every ring (pymrm).

    A reduced form of the ring model of Wolf et al. (2020). Unknowns per ring: the four amounts per mole of C and the
    enthalpy / 1e5. With Z = z / G (m3 s/mol), G the flux of C, every term is in mol/(m3 s):
    d n_i / dZ = (1/r) d/dr (r Gamma d n_i/dr) + w_i, the same without source for the enthalpy, and dt = c_C dZ in a ring,
    c_C = p / (R T sum n) being the concentration of C. Gamma = lambda / cp of CO2, one value for heat and species.
    """

    def __init__(self, kinetics, spec):
        self.kin, self.thermo, self.s = kinetics, kinetics.thermo, spec
        stretch = one_root(lambda a: np.expm1(1.5 * a) / a - (spec.ratio - 1), -3.0, 5.0, n_scan=31)
        core, outside = np.linspace(0, 1, 10 * spec.m + 1), 1.5 * np.arange(1, 15 * spec.m + 1) / (15 * spec.m)
        self.r_f = spec.radius * np.r_[core, 1 + np.expm1(stretch * outside) / stretch]
        self.r_c = 0.5 * (self.r_f[1:] + self.r_f[:-1])
        n = len(self.r_c)
        self.shape = (n, 5)
        closed = {"a": 1, "b": 0, "d": 0}                                     # d/dr = 0 at the axis and at the wall
        self.grad, _ = construct_grad(self.shape, self.r_f, self.r_c, bc=(closed, closed), axis=0)
        self.div = construct_div(self.shape, self.r_f, nu=spec.nu, axis=0)    # nu = 1: cylinder
        self.volume = np.diff(self.r_f**(spec.nu + 1)) / (spec.nu + 1)
        self.half = np.diff(self.r_f)[:, None]
        self.unit = sp.eye_array(5 * n, format="csc")
        n_hot, self.T_hot = self.thermo.at_energy(spec.eV, spec.p)
        self.hot = np.r_[n_hot, n_hot @ self.thermo.h(self.T_hot) / 1e5]
        self.cold = np.array([1.0, 0, 0, 0, self.thermo.h300 / 1e5])
        self.start = np.tile(self.cold, (n, 1))
        inside = 10 * spec.m
        self.start[:inside - spec.edge] = self.hot
        self.T = np.where(np.arange(n) < inside - spec.edge, self.T_hot, T0)
        self.CO_start = self.volume[:inside].sum() * self.hot[1]
        self.newton_steps = 0

    def _source(self, n, T):
        """Reaction source of n_i, mol/(m3 s), and the diffusivity of each ring; analytic, so complex arguments work."""
        w = NU.T @ self.kin.rates(T, n, self.s.p)
        if self.s.swapped:
            w = w * (R * T * n.sum(0) / self.s.p)**2
        return w, self.s.gamma * conductivity(T) / self.thermo.cp(T)[0]

    def _local(self, u):
        """Source (n, 5), its exact Jacobian (n, 5, 5), diffusivity (n) and its derivative (n, 5), by complex steps."""
        n, H = u[:, :4].T, u[:, 4] * 1e5
        self.T = T = self.thermo.temperature(n, H, self.T)
        heat = (n * self.thermo.cp(T)).sum(0)
        dT = np.r_[-self.thermo.h(T), [np.full_like(T, 1e5)]] / heat          # dT/dn_i at constant H, dT/d(H/1e5)
        rings, tiny = len(T), 1e-30
        nz = np.tile(n, 5).astype(complex)                                    # five copies, one per perturbed unknown
        for k in range(4):
            nz[k, k * rings:(k + 1) * rings] += 1j * tiny
        w, G = self._source(nz, np.tile(T, 5) + 1j * tiny * dT.ravel())
        S, dS = np.zeros(self.shape), np.zeros(self.shape + (5,))
        S[:, :4] = w[:, :rings].real.T
        dS[:, :4, :] = (w.imag / tiny).reshape(4, 5, rings).transpose(2, 0, 1)
        return S, dS, G[:rings].real, (G.imag / tiny).reshape(5, rings).T

    def _faces(self, G):
        """Harmonic mean of the diffusivity at the inner faces, weighted with the half rings, and its derivatives."""
        a, b, left, right = self.half[:-1, 0], self.half[1:, 0], G[:-1], G[1:]
        f = (a + b) / (a / left + b / right)
        return f, f**2 * a / (a + b) / left**2, f**2 * b / (a + b) / right**2

    def balance(self, u):
        """Right-hand side du/dZ and its exact Jacobian."""
        S, dS, G, dG = self._local(u)
        n = len(G)
        f, dl, dr = self._faces(G)
        slope = (self.grad @ u.ravel()).reshape(n + 1, 5)
        face = np.zeros((n + 1, 1))
        face[1:-1, 0] = f
        flux = self.div @ construct_coefficient_matrix(face, shape=self.shape, axis=0)
        if self.s.leak:                                                       # break row: the ring outside one face gets less
            j = 10 * self.s.m                                                 # (a small term, left out of the Jacobian)
            S[j] += self.s.leak * f[j - 1] * slope[j] * self.r_f[j]**self.s.nu / self.volume[j]
        # the flux also changes with the diffusivity: unknowns of a ring -> its Gamma -> the harmonic mean at the face -> flux
        gamma = construct_coefficient_matrix(dG, shape=((n, 1), self.shape))
        mean = sp.diags_array([np.r_[0.0, dr], np.r_[dl, 0.0]], offsets=[0, -1], shape=(n + 1, n), format="csc")
        through = construct_coefficient_matrix(slope, shape=((n + 1, 5), (n + 1, 1))) @ (mean @ gamma)
        local = construct_coefficient_matrix(dS, shape=((n, 5, 1), (n, 1, 5)))
        v = u.ravel()
        return flux @ (self.grad @ v) + S.ravel(), flux @ self.grad + self.div @ through + local

    def _stage(self, known, h, guess):
        def residual(v):
            f, J = self.balance(v.reshape(self.shape))
            self.newton_steps += 1
            return v - known - h * f, self.unit - h * J
        sol = newton(residual, guess, tol=1e-9, maxfev=40)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.x

    def march(self):
        """March to the end. Returns a dict with the share of the CO kept and the history of the axis."""
        s, g = self.s, 1 - 1 / np.sqrt(2)
        mean = self.volume @ self.start / self.volume.sum()
        self.T_mix = float(self.thermo.temperature(mean[:4], mean[4] * 1e5, 600.0))
        c_mix = s.p / (R * self.T_mix * mean[:4].sum())
        end = s.hold * c_mix if s.swapped else s.hold / c_mix
        first = 1e-6 * s.radius**2 / float(conductivity(2000.0) / self.thermo.cp(2000.0)[0])
        Z = np.r_[0.0, np.geomspace(first, end, s.steps)]
        v = self.start.ravel()
        T_axis, n_axis, kept = [self.T[0]], [self.start[0, :4].sum()], [self.kept(v)]
        for h in np.diff(Z):
            if s.euler:
                v = self._stage(v, h, v)
            else:                                                             # two stages, L-stable, second order
                a = self._stage(v, g * h, v)
                v = self._stage(v + (1 - g) / g * (a - v), g * h, a)
            u = v.reshape(self.shape)
            self.T = self.thermo.temperature(u[:, :4].T, u[:, 4] * 1e5, self.T)
            T_axis.append(self.T[0])
            n_axis.append(u[0, :4].sum())
            kept.append(self.kept(v))
        T_axis = np.array(T_axis)
        c = s.p / (R * T_axis * np.array(n_axis))
        clock = 1 / c if s.swapped else c
        t = np.r_[0.0, np.cumsum(np.diff(Z) * 0.5 * (clock[1:] + clock[:-1]))]
        u = v.reshape(self.shape)
        H = self.volume @ (u[:, 4] - self.start[:, 4]) / (self.volume @ (self.start[:, 4] - self.cold[4]))
        atoms = np.abs(u[:, :4] @ np.array([[1, 2.0], [1, 1], [0, 2], [0, 1]]) - [1, 2]).max()
        return dict(kept=kept[-1], path=np.array(kept), Z=Z, c_mix=c_mix, T_axis=T_axis, t=t, u=u, T=self.T.copy(), heat=H, atoms=atoms)

    def kept(self, v):
        """CO in the tube over CO in the core at the start."""
        return float(self.volume @ v.reshape(self.shape)[:, 1] / self.CO_start)


def axis_rate(run, hot=2500.0, cold=1500.0):
    """Mean cooling rate of the axis between two temperatures, K/s, from roots of an interpolant of the march."""
    x = np.log(run["t"][1:])
    T = PchipInterpolator(x, run["T_axis"][1:])
    t = [np.exp(one_root(lambda v: float(T(v)) - level, x[0], x[-1], n_scan=400)) for level in (hot, cold)]
    return (hot - cold) / (t[1] - t[0])


# ---------------------------------------------------------------------------------------------- studies
FACTORIAL = tuple(a + b + c for a in "prf" for b in "prf" for c in "pr")


@dataclass
class Lab:
    """All solves of one run of the page, each done once.

    Parameters
    ----------
    rate_rows, thermo_rows : list of rows of the two data files.
    """

    rate_rows: list
    thermo_rows: list
    store: dict = field(default_factory=dict)

    def __post_init__(self):
        self.thermo = Thermo(self.thermo_rows)

    def once(self, key, make):
        """Return the stored result of ``key``, or make and store it."""
        if key not in self.store:
            self.store[key] = make()
        return self.store[key]

    def kinetics(self, spec, share=0.0):
        """Rates for a ``Spec`` or a set name; ``share`` is the ``levels_share`` of the thermodynamics."""
        spec = Spec(spec) if isinstance(spec, str) else spec
        thermo = self.once(("thermo", share), lambda: Thermo(self.thermo_rows, share))
        return self.once(("kin", spec, share), lambda: Kinetics(self.rate_rows, thermo, spec))

    def parcel(self, spec, p=1e4, share=0.0):
        """A ``Parcel`` with these rates."""
        return Parcel(self.kinetics(spec, share), p)

    # codehealth: allow params -- the conditions of one heated parcel
    def top(self, spec, eV=4, p=1e4, time=1.0, c=C_SLOW, share=0.0, steps=False):
        """Heating and maximum of CO; ``time`` multiplies the heating time; ``steps`` heats with falling power."""
        return self.once(("top", spec, eV, p, time, c, share, steps),
                         lambda: self.parcel(spec, p, share).heat(eV, HEATING[eV] * time, c, steps))

    # codehealth: allow params -- the conditions of one heated parcel
    def quenched(self, spec, eV=4, p=1e4, time=1.0, c=C_SLOW, share=0.0, at="top", steps=False):
        """Conversion after an instantaneous quench at the maximum (``top``) or at the end of the heating (``hot``)."""
        state = self.top(spec, eV, p, time, c, share, steps)[at]
        return self.once(("quench", spec, eV, p, time, c, share, at, steps), lambda: self.parcel(spec, p, share).at_once(state))

    # codehealth: allow params -- the conditions of one heated parcel
    def slow(self, spec, eV=4, p=1e4, c=C_SLOW, share=0.0, c1=C_SLOW):
        """Conversion after cooling with Eq. 9 and the constant ``c`` from the maximum (heated with ``c1``)."""
        state = self.top(spec, eV, p, 1.0, c1, share)["top"]
        return self.once(("slow", spec, eV, p, c, share, c1), lambda: self.parcel(spec, p, share).by_law(state, c))

    def c90(self, spec, eV=4, p=1e4, share=0.9):
        """Cooling constant of Eq. 9 that keeps ``share`` of the CO of the set's own maximum."""
        return self.once(("c90", spec, eV, p, share),
                         lambda: self.parcel(spec, p).constant_for(self.top(spec, eV, p)["top"], share))

    def B90(self, spec, eV=4, p=1e4):
        """Linear cooling rate, K/s, that keeps nine tenths of the CO of the set's own maximum."""
        def make():
            q = self.top(spec, eV, p)
            return self.parcel(spec, p).rate_for(q["top"], q["T"])
        return self.once(("B90", spec, eV, p), make)

    def core(self, spec, core):
        """One run of the ring model."""
        return self.once(("core", spec, core), lambda: Core(self.kinetics(spec), core).march())

    def balance_factor(self, lo=4.0, hi=30.0):
        """Factor on N5 of Table S4 at which the maximum falls on the equilibrium at its own enthalpy."""
        return self.once(("flip",), lambda: one_root(
            lambda f: self.top(Spec("S4", scale=(("2r", f),)))["excess"], lo, hi, n_scan=6, xtol=1e-7))


# the runs behind the check table: radii in m and pressures in Pa of the core rows
CORE_ROWS = [(name, r, p) for name in ("B1", "CK", "S4_rrr", "S4") for r, p in ((1e-3, 1e4), (3e-3, 1e4), (1e-2, 1e4), (1e-3, 1e5), (3e-3, 1e5))]
NAMED = {"S4": Spec("S4"), "B1": Spec("B1"), "CK": Spec("CK"), "GRI": Spec("GRI"), "KV": Spec("KV"),
         "S4_n9": Spec("S4", scale=(("3f", 1e4),)), "S4_rrr": Spec("S4", "rrr"), "S4_fff": Spec("S4", "fff"),
         "S4_N5new": Spec("S4", "pfp"), "S4_N2new": Spec("S4", "prp"), "S4_N4new": Spec("S4", "fpp"), "S4_N1new": Spec("S4", "rpp")}
SETS = {k: NAMED[k] for k in ("B1", "CK", "GRI", "KV", "S4_rrr")}             # the sets whose pairs all fit


def rms(values):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(values))))


def scored(lab, spec, bars, share=0.0):
    """Quenched and slowly cooled conversion at 2 to 5 eV against the drawn bars, all in per cent, and the maximum at 4 eV."""
    E = (2, 3, 4, 5)
    quick = np.array([100 * lab.quenched(spec, e, share=share) for e in E])
    slow = np.array([100 * lab.slow(spec, e, share=share) for e in E])
    hot = np.array([lab.top(spec, e, share=share)["T_max"] for e in E])
    q = lab.top(spec, share=share)
    return dict(quick=quick, slow=slow, T_max=hot, rms=rms(quick - bars["quick"]), rms_slow=rms(slow - bars["slow"]),
                T_miss=hot / bars["T_max"] - 1, X=q["X"], O=q["O"], T=q["T"], ms=q["ms"], excess=q["excess"])


def factorial(lab):
    """Conversion above the equilibrium at its own enthalpy for the 18 combinations of kept and rebuilt pairs of Table S4."""
    return {code: lab.top(Spec("S4", code))["excess"] for code in FACTORIAL}


def off_balance(lab, factor=26.0, pairs=(1, 2, 3), sets=tuple(SETS)):
    """The same excess for sets whose pairs fit, with the reverse constant of one pair divided by ``factor``."""
    return {(s, j): lab.top(replace(SETS[s], scale=((f"{j}r", 1 / factor),)))["excess"] for s in sets for j in pairs}


def scaled_sets(lab, name="GRI", factors=(0.01, 1.0, 100.0), eV=4):
    """The same excess when each pair of a set is multiplied as a pair, so that all pairs still fit."""
    return {(a, b, c): lab.top(replace(NAMED[name], scale=(("1", a), ("2", b), ("3", c))), eV)["excess"]
            for a in factors for b in factors for c in factors}


def _check_ratios(lab, second, paper):
    """Rows on equilibrium constants, printed pairs, the paper's own state and equilibrium at given energy."""
    th, out = lab.thermo, {}
    out["K1_3000_m-3"], out["K2_3000"], out["K3_3000_m-3"] = th.K(3000.0)
    for T in (2000, 3000, 4000):
        q = lab.kinetics(NAMED["S4"]).ratios(T)[:, 0]
        out[f"ratio_N1N4_CO2_{T}"], out[f"ratio_N2N5_{T}"], out[f"ratio_N9N8_{T}"] = q
        out[f"ratio_N9N8_pre1e-12_{T}"] = lab.kinetics(NAMED["S4_n9"]).ratios(T)[2, 0]
    out["ratio_N2N5_3000_thermo2"] = second.kinetics(NAMED["S4"]).ratios(3000)[1, 0]
    pairs = printed_pairs(lab, "B1", np.linspace(1500, 4000, 251))
    out["B1_pairs_min"], out["B1_pairs_max"] = pairs.min(), pairs.max()
    out["B1_CO+O2_pair_3000"] = lab.kinetics("B1").ratios(3000)[1, 0]
    one = np.array([1.0, 0, 0, 0])
    k = {s: [v[1] for v in lab.kinetics(s).constants(3000.0, one)] for s in ("S4", "B1", "CK")}
    for s in ("B1", "CK"):
        out[f"k2_{s}_over_S4_3000"], out[f"k5_{s}_over_S4_3000"] = (a / b for a, b in zip(k[s], k["S4"]))
    n, Q, e = paper_state(th, *paper)
    out["paper_O_per_CO2"], out["paper_state_enthalpy_eV"] = n[3], e
    out.update({f"paper_Q_over_K_{r}": q for r, q in zip(("CO2=CO+O", "CO2+O=CO+O2", "O2=2O"), Q)})
    for e in (2, 3, 4, 5):
        n, T = th.at_energy(e, 1e4)
        out[f"eq_{e}eV_X"], out[f"eq_{e}eV_O"], out[f"eq_{e}eV_T"] = n[1], n[3], T
    return out


def _check_parcel(lab, name, eV):
    """Rows of one heated parcel."""
    spec = NAMED[name]
    q = lab.top(spec, eV)
    read = {"Xmax": "X", "O": "O", "Tm": "T", "Tmax": "T_max", "Xeq": "X_eq"}
    out = {f"{name}_{eV}eV_{k}": q[v] for k, v in read.items()}
    out[f"{name}_{eV}eV_Xslow"] = lab.slow(spec, eV)
    if name != "S4_fff":                                                      # no row: k_f/K is far too large at 300 K
        out[f"{name}_{eV}eV_Xinst"] = lab.quenched(spec, eV)
    return out


def _check_cooling(lab, second):
    """Rows on cooling rates and constants, heating times and the factor on N5."""
    out = {f"{s}_4eV_c2_{c:g}": lab.slow(NAMED[s], c=c) for s in ("S4", "B1", "CK") for c in (3e-3, 1e-2, 1.0)}
    for name in ("S4", "B1", "CK", "S4_rrr"):
        spec = NAMED[name]
        q = lab.top(spec)
        out[f"{name}_B90_100mbar"], out[f"{name}_B90_1bar"] = lab.B90(spec), lab.B90(spec, p=1e5)
        out[f"{name}_kept_1e5Kps"] = lab.parcel(spec).linear(q["top"], q["T"], 1e5)
        out[f"{name}_4eV_Xinst_at_heating_end"] = lab.quenched(spec, at="hot")
    out.update({f"{name}_B90_100mbar": lab.B90(NAMED[name]) for name in ("S4_N5new", "S4_N2new", "S4_N1new")})
    for name, f in (("S4", 0.1), ("S4", 10.0), ("CK", 0.1), ("CK", 10.0)):
        q = lab.top(NAMED[name], time=f)
        out[f"{name}_4eV_te_x{f:g}_Xmax"], out[f"{name}_4eV_te_x{f:g}_Xeq"] = q["X"], q["X_eq"]
    out["S4_N5_factor_without_excess"] = lab.balance_factor()
    out["Eq9_c1_Kps_3000K"] = law_rate(lab.thermo, Parcel.amounts(*lab.top(NAMED["S4"])["top"][:2]), 3000.0, 1e4)
    for name in ("GRI", "KV"):
        out[f"{name}_Xmax"], out[f"{name}_Xinst"] = second.top(NAMED[name])["X"], second.quenched(NAMED[name])
    out["GRI_Xslow"], out["GRI_B90"] = second.slow(NAMED["GRI"]), second.B90(NAMED["GRI"])
    out.update({f"{name}_c90": lab.c90(NAMED[name]) for name in ("GRI", "KV", "B1", "CK", "S4_rrr", "S4")})
    return out


def check_table(lab, second, paper):
    """The page's value for every row of ``check_values.csv``.

    ``second`` is a ``Lab`` with the thermodynamic data of Ranzi et al., used for the row that names it and for the rows
    ``GRI_*`` and ``KV_*``, which were computed with those data. The six ``*_c90`` rows are evaluated with the data of ``lab``. ``paper`` holds X, the O density and T.
    """
    out = _check_ratios(lab, second, paper)
    for name in NAMED:
        if name not in ("GRI", "KV"):
            out.update(_check_parcel(lab, name, 4))
    for name in ("S4", "B1", "CK"):
        for eV in (2, 3, 5):
            out.update(_check_parcel(lab, name, eV))
    out.update(_check_cooling(lab, second))
    for name, r, p in CORE_ROWS:
        out[f"{name}_core_{r * 1e3:g}mm_{p / 100:g}mbar_kept"] = without_grid_error(lab, NAMED[name], CoreSpec(r, p), (name, r, p) in FINE_ROWS)
    return out


# core rows at 1 bar whose gap to the SciPy route is within a factor 3 of the bound with 150 steps: run with 300
FINE_ROWS = {("B1", 3e-3, 1e5), ("S4", 3e-3, 1e5)}


def without_grid_error(lab, spec, core, halved=False):
    """CO kept, extrapolated from the grids m = 1 and m = 2 with the second order of the scheme (Richardson).

    With ``halved`` the marching step is halved (300 steps instead of 150).
    """
    steps = 2 * core.steps if halved else core.steps
    coarse, fine = (lab.core(spec, replace(core, m=m, steps=steps))["kept"] for m in (1, 2))
    return fine + (fine - coarse) / 3


# codehealth: allow params -- one run and the field that is refined
def ladder(lab, spec, core, field_name, values):
    """CO kept for three values of ``m`` or ``steps``, each twice the last, the observed order and the last change."""
    kept = {v: lab.core(spec, replace(core, **{field_name: v}))["kept"] for v in values}
    q = observed_orders(lambda v: kept[v], values)
    return dict(kept=list(kept.values()), order=float(np.atleast_1d(q["orders"])[-1]), change=abs(kept[values[2]] - kept[values[1]]))


def in_mixed_gas(run, seconds):
    """CO kept after ``seconds`` of a run, counted as residence time in the fully mixed gas."""
    return float(PchipInterpolator(run["Z"], run["path"])(seconds / run["c_mix"]))


def printed_pairs(lab, name, T):
    """All printed pairs of a set over K at temperatures ``T``: one row per pair and collision partner that has both constants."""
    rows = [lab.kinetics(NAMED[name]).ratios(T, partner=m) for m in range(4)]
    every = [rows[0][1]] + [r[j] for r in rows for j in (0, 2)]
    return np.array([r for r in every if np.all(np.isfinite(r))])


def law_rate(thermo, n, T, p):
    """Cooling rate, K/s, that Eq. 9 with c = 1 gives gas of composition ``n`` without reaction."""
    return 8 * conductivity(T) * (T - T0) / R_TUBE**2 * n.sum() * R * T / p / (n @ thermo.cp(T))


# codehealth: allow params -- the three readings of one state
def paper_state(thermo, X, O_density, T, p=1e4):
    """Reaction quotients over equilibrium constants at the paper's own maximum.

    ``X`` conversion, ``O_density`` the drawn density of O per initial volume (1/m3), ``T`` in K. Returns the amounts,
    the three quotients over K and the enthalpy above the feed in eV per molecule.
    """
    O = O_density * KB * T0 / p
    n = Parcel.amounts(X, O)
    c = n / n.sum() * p / (KB * T)
    Q = np.array([c[1] * c[3] / c[0], c[1] * c[2] / (c[0] * c[3]), c[3]**2 / c[2]]) / thermo.K(T)
    return n, Q, (n @ thermo.h(T) - thermo.h300) / EV


# codehealth: allow params -- the physical inputs of one question
def needed_cooling(lab, share, eV=4.0, p=1e4, sets=("GRI", "KV", "B1", "CK")):
    """Cooling that keeps ``share`` of the CO of heated CO2, for several sets of rate constants.

    Parameters
    ----------
    lab : Lab
    share : float
        Wanted share of the CO present at the maximum, between 0 and 1.
    eV : float
        Energy per CO2 molecule, 2 to 5 (the heating times of the paper cover this range).
    p : float
        Pressure in Pa, 5e3 to 1.2e5 (the page has runs at 1e4 and 1e5; the paper at 1e4 only).

    Returns
    -------
    dict
        Per set ``(c, rate)``: the constant of Eq. 9 for a 7 mm tube and the rate in K/s of a straight line to 300 K.

    Raises
    ------
    ValueError
        For an input outside its range, or a share that is kept at c = 0.001 already or lost at c = 3000.
    """
    if not 0 < share < 1:
        raise ValueError("share is a fraction between 0 and 1")
    if not 2 <= eV <= 5:
        raise ValueError("energy outside 2 to 5 eV per molecule")
    if not 5e3 <= p <= 1.2e5:
        raise ValueError("pressure outside 5e3 to 1.2e5 Pa (is it in Pa?)")
    time = float(PchipInterpolator(list(HEATING), list(HEATING.values()))(eV))
    out = {}
    for name in sets:
        q = lab.parcel(name, p)
        top = q.heat(eV, time)
        slow, fast = (q.by_law(top["top"], c) / top["X"] for c in (1e-3, 3e3))
        if not slow < share < fast:
            raise ValueError(f"set {name}: c from 0.001 to 3000 keeps {slow:.3f} to {fast:.3f} of the CO, not {share:g}")
        out[name] = q.constant_for(top["top"], share), q.rate_for(top["top"], top["T"], share)
    return out

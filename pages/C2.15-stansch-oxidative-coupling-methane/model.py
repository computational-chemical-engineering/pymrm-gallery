"""Oxidative coupling of methane over La2O3/CaO: the ten-step rate set of Stansch, Mleczko and Baerns (1997).

The rates (their Eqs. 12 to 17 with Table 3), a nine-species plug flow in contact time solved in one piece
by pymrm (:class:`StanschPlugFlow`), the same plug flow with the oxygen flow as independent variable
(:class:`OxygenMarch`, SciPy), and the closed forms and studies of page C2.15. SI units, except where a name
says otherwise: contact time in kg s/m3 (catalyst mass over STP gas flow), temperatures ``T_C`` in degrees C,
yields and conversions in %. No plotting and no data loading.
"""

from dataclasses import dataclass, field, replace
from itertools import combinations, product

import numpy as np
from pymrm import NumJac, construct_convflux_upwind, construct_div, newton
from pymrm.checks import find_roots, observed_orders
from scipy.integrate import solve_ivp
from scipy.optimize import minimize, minimize_scalar

R = 8.314462618                     # J/(mol K)
C_STP = 101325 / (R * 273.15)       # mol/m3 at 0 C and 1 atm (CHOSEN: the paper names T_N without a value)
SPECIES = ("CH4", "O2", "C2H6", "C2H4", "CO", "CO2", "H2O", "H2", "N2")
IX = {s: i for i, s in enumerate(SPECIES)}

# Table 3 (p. 2574): k0, Ea, K_CO2, dH_CO2, m, n. k0 in mol/(g s Pa^(m+n)); step 2 in mol/(g s Pa) (its oxygen
# factor is dimensionless); step 7 in mol/(m3 gas s Pa). Energies in kJ/mol, K in 1/Pa.
TABLE3 = {
    1: (0.20e-5, 48, 0.25e-12, -175, 0.24, 0.76),
    2: (23.2, 182, 0.83e-13, -186, 1.0, 0.40),
    3: (0.52e-6, 68, 0.36e-13, -187, 0.57, 0.85),
    4: (0.11e-3, 104, 0.40e-12, -168, 1.0, 0.55),
    5: (0.17, 157, 0.45e-12, -166, 0.95, 0.37),
    6: (0.06, 166, 0.16e-12, -211, 1.0, 0.96),
    7: (1.2e7, 226, 0.0, 0.0, 1.0, 0.0),
    8: (9.3e3, 300, 0.0, 0.0, 0.97, 0.0),
    9: (0.19e-3, 173, 0.0, 0.0, 1.0, 1.0),
    10: (0.26e-1, 220, 0.0, 0.0, 1.0, 1.0),
}
K_O2, DH_O2 = 0.23e-11, -124        # step 2, oxygen adsorption
# half a unit of the last printed digit of Table 3, for the steps in the printed ratios. Held exact: m2 (Eq. 12
# prints the methane pressure without an exponent), m4 (footnote c: set), n8 = 0, and m9, n9.
HALF = {
    "k2": 0.05, "E2": 0.5, "K2": 0.005e-13, "H2": 0.5, "n2": 0.005, "KO": 0.005e-11, "HO": 0.5,
    "k4": 0.005e-3, "E4": 0.5, "K4": 0.005e-12, "H4": 0.5, "n4": 0.005,
    "k5": 0.005, "E5": 0.5, "K5": 0.005e-12, "H5": 0.5, "m5": 0.005, "n5": 0.005,
    "k6": 0.005, "E6": 0.5, "K6": 0.005e-12, "H6": 0.5, "m6": 0.05, "n6": 0.005,
    "k8": 0.05e3, "E8": 0.5, "m8": 0.005, "k9": 0.005e-3, "E9": 0.5,
}
# the state of p. 2576, Pa; the pressures of CO and H2 are not printed and cancel in every ratio used
STATE_T = 1073.15
STATE = {"CH4": 63e3, "O2": 4.2e3, "C2H6": 1.9e3, "C2H4": 0.6e3, "H2O": 7.4e3, "CO2": 1.5e3}
STATE_HALF = {"CH4": 500.0, "O2": 50.0, "C2H6": 50.0, "C2H4": 50.0, "H2O": 50.0, "CO2": 50.0}
UNPRINTED = {"CO": 1e3, "H2": 1e3}
PRINTED = {"r5/r2": (5.0, 0.5), "r6/r2": (42.0, 0.5), "r6/r8": (230.0, 0.5), "r4/r9": (15.0, 0.5)}
PAIRS = {k: tuple(int(s[1:]) for s in k.split("/")) for k in PRINTED}
WRONG = ("r5/r2", "r6/r2", "r6/r8")

#               CH4   O2  C2H6 C2H4  CO  CO2 H2O  H2  N2      (Eqs. 2 to 11, p. 2573)
NU = np.array([[-1, -2.0, 0, 0, 0, 1, 2, 0, 0],
               [-2, -0.5, 1, 0, 0, 0, 1, 0, 0],
               [-1, -1.0, 0, 0, 1, 0, 1, 1, 0],
               [0, -0.5, 0, 0, -1, 1, 0, 0, 0],
               [0, -0.5, -1, 1, 0, 0, 1, 0, 0],
               [0, -2.0, 0, -1, 2, 0, 2, 0, 0],
               [0, 0.0, -1, 1, 0, 0, 0, 1, 0],
               [0, 0.0, 0, -1, 2, 0, -2, 4, 0],
               [0, 0.0, 0, 0, -1, 1, -1, 1, 0],
               [0, 0.0, 0, 0, 1, -1, 1, -1, 0]])
ELEMENTS = np.array([[1, 0, 2, 2, 1, 1, 0, 0, 0],       # C
                     [4, 0, 6, 4, 0, 0, 2, 2, 0],       # H
                     [0, 2, 0, 0, 1, 2, 1, 0, 0]])      # O
_A = np.array([0, 0, 0, 4, 2, 3, 2, 3, 4, 5])           # carbon species of each step
_B = np.array([1, 1, 1, 1, 1, 1, 1, 6, 6, 7])           # second reactant (step 7 has none: order 0)
_SMOOTH_A = np.array([1, 0, 1, 1, 1, 1, 0, 1, 0, 0], bool)
_SMOOTH_B = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0], bool)

FEED2 = {"CH4": 0.70, "O2": 0.10, "N2": 0.20}           # Fig. 2 caption
FEED4 = {"CH4": 0.682, "C2H4": 0.068, "H2O": 0.25}      # Fig. 4 caption
P0, VG0 = 101325.0, 0.37                                # CHOSEN: total pressure, Pa; gas volume, cm3/g


def table_constants():
    """Table 3 as a flat dictionary with keys ``k1, E1, K1, H1, m1, n1, ..., KO, HO``."""
    c = {f"{q}{j}": v for j, row in TABLE3.items() for q, v in zip("kEKHmn", row)}
    return c | {"KO": K_O2, "HO": DH_O2}


def _nz(p, n, delta):
    """``p**n``, made first order through zero below ``delta`` (Pa) when ``delta > 0``."""
    return p * (p * p + delta * delta) ** ((n - 1) / 2) if delta > 0 else p**n


# codehealth: allow params -- the state and the scored readings of Eqs. 12 and 13
def step_rates(c, T, p, nd=2.0, eq12="CO2", u_o2=1.0, u_co2=1.0, u_num=1.0):
    """The rates of steps 2, 4 to 9 by the printed equations, term by term; every input may be an array.

    Parameters
    ----------
    c : dict
        Constants, keys as in :func:`table_constants`.
    T : float or array
        Temperature, K.
    p : dict
        Partial pressures, Pa.
    nd : float or "nj"
        Exponent of the CO2 term of Eq. 13 (not printed); ``"nj"`` takes the oxygen order of the step.
    eq12 : {"CO2", "O2", "pO2"}
        Last term of Eq. 12: enthalpy and pressure of CO2 (used), both of O2 (as printed), or the enthalpy of
        CO2 with the pressure of O2.
    u_o2, u_co2, u_num : float
        Unit factors on the pressures in the oxygen adsorption term, the CO2 adsorption terms and the
        numerators (1e-3: that pressure in kPa while the constants stay per Pa).

    Returns
    -------
    dict
        ``{step: rate}``, mol/(g s); step 7 in mol/(m3 gas s).
    """
    def a(e):
        return np.exp(-e * 1e3 / (R * T))

    q = {s: v * u_num for s, v in p.items()}
    r = {}
    ko = (c["KO"] * a(c["HO"]) * p["O2"] * u_o2) ** c["n2"]
    last = a(c["HO"] if eq12 == "O2" else c["H2"]) * p["CO2" if eq12 == "CO2" else "O2"]
    r[2] = c["k2"] * a(c["E2"]) * ko * q["CH4"] ** c["m2"] / (1 + ko + c["K2"] * last * u_co2) ** 2
    for j, s in ((4, "CO"), (5, "C2H6"), (6, "C2H4")):
        e = c[f"n{j}"] if isinstance(nd, str) else nd
        r[j] = (c[f"k{j}"] * a(c[f"E{j}"]) * q[s] ** c[f"m{j}"] * q["O2"] ** c[f"n{j}"]
                / (1 + c[f"K{j}"] * a(c[f"H{j}"]) * p["CO2"] * u_co2) ** e)
    r[7] = c["k7"] * a(c["E7"]) * q["C2H6"]
    r[8] = c["k8"] * a(c["E8"]) * q["C2H4"] ** c["m8"] * q["H2O"] ** c["n8"]
    r[9] = c["k9"] * a(c["E9"]) * q["CO"] ** c["m9"] * q["H2O"] ** c["n9"]
    return r


@dataclass(frozen=True)
class Kinetics:
    """The ten rates as one array function, for the reactor.

    Parameters
    ----------
    constants : dict
        Changes to Table 3, keys as in :func:`table_constants`.
    factors : dict
        ``{step: factor}`` on whole rates.
    nd, eq12, u_ads
        As in :func:`step_rates`; ``u_ads`` multiplies both adsorption pressures.
    """

    constants: dict = field(default_factory=dict)
    factors: dict = field(default_factory=dict)
    nd: object = 2.0
    eq12: str = "CO2"
    u_ads: float = 1.0

    def scaled(self, factors):
        """The same kinetics with more factors on whole rates (they multiply)."""
        f = dict(self.factors)
        for j, v in factors.items():
            f[j] = f.get(j, 1.0) * v
        return replace(self, factors=f)

    def at(self, T, delta=0.0):
        """Return ``rates(p)`` at temperature ``T`` (K): ``p`` (..., 9) in Pa to (..., 10) in mol/(g s).

        ``delta`` (Pa) smooths the fractional orders through zero pressure.
        """
        c = table_constants() | self.constants
        def col(q):
            return np.array([c[f"{q}{j}"] for j in range(1, 11)], float)
        rt = 1e3 / (R * T)
        k = col("k") * np.exp(-col("E") * rt) * np.array([self.factors.get(j, 1.0) for j in range(1, 11)])
        K = col("K") * np.exp(-col("H") * rt) * self.u_ads
        m, n = col("m"), col("n")
        e = n.copy() if isinstance(self.nd, str) else np.full(10, float(self.nd))
        e[6:] = 0.0
        ko = c["KO"] * np.exp(-c["HO"] * rt) * self.u_ads
        k2o = c["K2"] * np.exp(-c["HO" if self.eq12 == "O2" else "H2"] * rt) * self.u_ads
        da, db = np.where(_SMOOTH_A, delta, 0.0), np.where(_SMOOTH_B, delta, 0.0)

        def rates(p):
            a, b = p[..., _A], p[..., _B]
            if delta > 0:
                fa = np.where(_SMOOTH_A, a * (a * a + da * da + (~_SMOOTH_A)) ** ((m - 1) / 2), a**m)
                fb = np.where(_SMOOTH_B, b * (b * b + db * db + (~_SMOOTH_B)) ** ((n - 1) / 2), b**n)
            else:
                fa, fb = a**m, b**n
            r = k * fa * fb / (1 + K * p[..., 5:6]) ** e
            o = p[..., 1]
            t = ko**n[1] * _nz(o, n[1], delta)
            last = K[1] * p[..., 5] if self.eq12 == "CO2" else k2o * o
            r[..., 1] = k[1] * t * a[..., 1] ** m[1] / (1 + t + last) ** 2
            return r
        return rates


def feed_vector(feed):
    """Feed composition as mole fractions in the order of ``SPECIES``."""
    y = np.array([feed.get(s, 0.0) for s in SPECIES], float)
    return y / y.sum()


def yields(y, y0):
    """Conversions and yields (%) on the methane fed, from flows ``y`` (..., 9) and the feed ``y0``."""
    c = y0[0]
    return {"X_O2": 100 * (1 - y[..., 1] / y0[1]), "X_CH4": 100 * (1 - y[..., 0] / c),
            "Y_C2H6": 200 * y[..., 2] / c, "Y_C2H4": 200 * y[..., 3] / c,
            "Y_CO": 100 * y[..., 4] / c, "Y_CO2": 100 * y[..., 5] / c}


NAMED = (1.75, 3.6, 7.65, 15.0, 25.0, 50.0)             # contact times of Fig. 2, all on faces


class StanschPlugFlow:
    """Isothermal plug flow in contact time, all cells and species in one Newton system (pymrm).

    Unknown: moles of each species per 100 mol fed, shape ``(n, 9)``. Balance: dF_i/dx = S_i(F), with
    x the catalyst mass over the STP gas flow. The operators are linear and assembled once.

    Parameters
    ----------
    kin : Kinetics
    T_C : float
        Temperature, degrees C.
    feed : dict
        Mole fractions of the feed.
    length : float
        Last contact time, kg s/m3.
    n : int
        Number of cells.
    P, vg : float
        Total pressure (Pa) and gas volume per gram of catalyst (cm3/g, for the gas-phase step 7).
    x1 : float
        The grid is uniform in ln(1 + x/x1) between the contact times of Fig. 2.
    delta : float
        Pressure (Pa) below which fractional orders become first order.
    o2_step5 : float
        Moles of O2 used by step 5 (0.5; another value only as a defect).
    """

    # codehealth: allow params -- the physical inputs of one run and the solver settings
    def __init__(self, kin, T_C, feed=None, length=50.0, n=768, P=P0, vg=VG0, x1=1.0, delta=1e-2, o2_step5=0.5):
        self.y0 = 100 * feed_vector(feed or FEED2)
        pts = [0.0] + [x for x in NAMED if x < length] + [float(length)]
        m = n // (len(pts) - 1)
        s = [np.linspace(np.log1p(a / x1), np.log1p(b / x1), m + 1) for a, b in zip(pts[:-1], pts[1:])]
        self.x_f = x1 * np.expm1(np.concatenate([s[0]] + [v[1:] for v in s[1:]]))
        self.x_f[0] = 0.0
        self.x_f[m * np.arange(len(pts))] = pts
        self.shape = (len(self.x_f) - 1, 9)
        # inlet: F = feed (a = 0, b = 1, d = feed); outlet: convection only, nothing prescribed
        bc = ({"a": 0, "b": 1, "d": self.y0[None, :]}, {"outflow": True})
        conv, conv_bc = construct_convflux_upwind(self.shape, self.x_f, bc=bc, v=1.0)
        div = construct_div(self.shape, self.x_f, nu=0)              # Cartesian: x is a plain coordinate
        self.A = div @ conv
        self.g = np.asarray((div @ conv_bc).todense()).ravel()
        self.nu = NU.copy()
        self.nu[4, 1] = -o2_step5
        self.rates = kin.at(T_C + 273.15, delta)
        self.P, self.vg = P, vg
        self.numjac = NumJac(self.shape, eps_jac=1e-7)               # couples the nine species of one cell

    def source(self, y):
        """Formation of each species, mol per 100 mol fed and per kg s/m3."""
        r = self.rates(self.P * y / y.sum(-1, keepdims=True))
        r[..., 6] *= self.vg * 1e-6                                  # step 7: per m3 gas to per g catalyst
        return 1e5 / C_STP * (r @ self.nu)

    def residual(self, y):
        """Residual and Jacobian of the steady balances."""
        f, jac = self.numjac(self.source, y.reshape(self.shape))
        return self.A @ y.ravel() + self.g - f.ravel(), self.A - jac

    def solve(self):
        """Solve from the feed composition in every cell; sets ``y`` (n, 9) and the iteration count ``nfev``."""
        s = newton(self.residual, np.tile(self.y0, (self.shape[0], 1)), tol=1e-9, maxfev=200,
                   damping="monotone", bounds=(0.0, np.inf), stagnation=True)
        if not s.success:
            raise RuntimeError(f"newton stopped: {s.message}")
        self.y, self.nfev = s.x.reshape(self.shape), s.nfev
        return self

    def on_faces(self):
        """Yields (%) on the faces ``x_f``: with upwind convection a cell value is the value at its right face."""
        return yields(np.vstack([self.y0, self.y]), self.y0)

    def at(self, x):
        """Yields (%) at contact times ``x`` (faces are met exactly; linear in between)."""
        return {q: np.interp(x, self.x_f, v) for q, v in self.on_faces().items()}


class OxygenMarch:
    """The same plug flow with the oxygen flow as independent variable (SciPy, no grid in contact time).

    With O2 = O2,0 (1 - u)^3 the extents of the ten steps follow from d(extent_j)/dO2 = r_j / (r nu)_O2 and
    the contact time is a quadrature, so the exhaustion of oxygen is the end point u = 1. After it, or for a
    feed without oxygen, steps 7 to 10 are integrated in contact time.
    """

    # codehealth: allow params -- the physical inputs of one run and the solver settings
    def __init__(self, kin, T_C, feed=None, P=P0, vg=VG0, rtol=1e-8):
        self.y0, self.P, self.rtol = feed_vector(feed or FEED2), P, rtol
        self.rates = kin.at(T_C + 273.15)
        self.w = np.ones(10)
        self.w[6] = vg * 1e-6
        self.o0 = self.y0[1]

    def _r(self, z, o=0.0):
        y = np.maximum(self.y0 + z[:10] @ NU, 0.0)
        y[1] = o
        return self.rates(self.P / y.sum() * y) * self.w

    def _rhs(self, u, z):
        w = max(1 - u, 1e-7)                                         # trial steps may pass the end point
        r = self._r(z, self.o0 * w**3)
        f = -3 * self.o0 * w**2 / (r @ NU[:, 1])                     # dO2/du over the oxygen source, > 0
        return np.append(r * f, f * C_STP / 1e3)

    def march(self, u_end=1 - 1e-6, events=None):
        """Integrate to ``u_end``; returns the SciPy solution (extents of steps 1 to 10, contact time)."""
        s = solve_ivp(self._rhs, (0, u_end), np.zeros(11), method="LSODA", rtol=self.rtol, atol=1e-14, events=events)
        if s.status < 0:
            raise RuntimeError(s.message)
        return s

    def exhaust(self):
        """March to exhaustion; sets ``x_ex``, ``extents``, ``y`` and ``c2_drop``.

        ``c2_drop`` is the largest C2 yield on the integrator's steps minus the one at exhaustion, points.
        """
        s = self.march()
        if not np.all(np.isfinite(s.y[:, -1])):
            raise RuntimeError("oxygen does not run out before methane")
        self.extents, self.x_ex = s.y[:10, -1], s.y[10, -1]
        self.y = self.y0 + self.extents @ NU
        self.y[1] = 0.0
        c2 = 200 * (s.y[1] - s.y[5] - s.y[7]) / self.y0[0]
        self.c2_drop = float(c2.max() - c2[-1])
        return self

    def flows(self, x):
        """Flows (mol per mol fed) at contact time ``x`` (kg s/m3)."""
        if self.o0 > 0:
            def reached(u, z):
                return z[10] - x
            reached.terminal = True
            s = self.march(events=reached)
            if s.status == 1:
                y = self.y0 + s.y_events[0][0][:10] @ NU
                y[1] = self.o0 * (1 - s.t_events[0][0]) ** 3
                return y
            z0, x0 = s.y[:10, -1], s.y[10, -1]
        else:
            z0, x0 = np.zeros(10), 0.0
        t = solve_ivp(lambda _, z: self._r(z) * 1e3 / C_STP, (x0, x), z0, method="LSODA", rtol=self.rtol, atol=1e-14)
        if t.status < 0:
            raise RuntimeError(t.message)
        y = self.y0 + t.y[:, -1] @ NU
        y[1] = 0.0
        return y

    def ethane_peak(self, x_max=250.0):
        """Largest ethane yield (%) up to ``x_max``: where r2 = r5 + r7, at exhaustion, or at ``x_max``."""
        def turn(u, z):
            r = self._r(z, self.o0 * (1 - u) ** 3)
            return r[1] - r[4] - r[6]

        def end(u, z):
            return z[10] - x_max
        turn.terminal = end.terminal = True
        turn.direction = -1
        s = self.march(events=(turn, end))
        z = s.y[:, -1] if s.status == 0 else [e for e in s.y_events if len(e)][0][0]
        return 200 * (z[1] - z[4] - z[6]) / self.y0[0]


# codehealth: allow params -- one run: rates, temperature, feed, pressure, gas volume, and solver settings
def c2_exhaustion(kin, T_C, feed=None, P=P0, vg=VG0, rtol=1e-8, parts=False):
    """C2 yield (%) at oxygen exhaustion; with ``parts`` the ethane and ethylene yields.

    The contact time at exhaustion is not checked against Table 2 (0.76 to 250 kg s/m3): below about 760 C
    feeds with much oxygen need more; read ``OxygenMarch(...).exhaust().x_ex``, or use :func:`contact_limit_T`. All ethane and ethylene at the end count, on
    the methane fed: with ethane in the feed subtract ``200 * y_C2H6 / y_CH4`` of the feed.
    """
    s = OxygenMarch(kin, T_C, feed, P, vg, rtol).exhaust()
    y = yields(s.y, s.y0)
    return (y["Y_C2H6"], y["Y_C2H4"]) if parts else y["Y_C2H6"] + y["Y_C2H4"]


# codehealth: allow params -- one run without its temperature, the two groups of steps and the halving factor
def crossing(kin, group_a=(1, 3), group_b=(5, 6), g=0.5, lo=700.0, hi=955.0, xtol=0.01, n_scan=6, **kw):
    """Temperature (C) at which slowing group a and slowing group b change the C2 yield equally.

    Returns the root and the margin (gain of a minus gain of b, points) at both ends; raises unless the
    margin changes sign exactly once on the scan.
    """
    ka, kb = kin.scaled({j: g for j in group_a}), kin.scaled({j: g for j in group_b})
    memo = {}

    def margin(T):
        if T not in memo:
            memo[T] = c2_exhaustion(ka, T, **kw) - c2_exhaustion(kb, T, **kw)
        return memo[T]
    s = find_roots(margin, lo, hi, n_scan=n_scan, xtol=xtol)
    if len(s["roots"]) != 1 or len(s["failed"]):
        raise RuntimeError(f"{len(s['roots'])} crossings, {len(s['failed'])} failed scan points")
    return s["roots"][0], margin(lo), margin(hi)


# codehealth: allow params -- the kinetics, the feed, the limit and its search window, and the solver settings
def contact_limit_T(kin, feed, limit=250.0, lo=700.0, hi=800.0, **kw):
    """Temperature (C) below which the contact time at oxygen exhaustion of ``feed`` exceeds ``limit`` (kg s/m3).

    Raises unless the contact time crosses ``limit`` exactly once between ``lo`` and ``hi``.
    """
    s = find_roots(lambda T: OxygenMarch(kin, T, feed, **kw).exhaust().x_ex - limit, lo, hi, n_scan=6, xtol=0.01)
    if len(s["roots"]) != 1 or len(s["failed"]):
        raise RuntimeError(f"{len(s['roots'])} crossings, {len(s['failed'])} failed scan points")
    return s["roots"][0]


# ---------------------------------------------------------------------------------------------------------
# The printed ratios: closed forms
# ---------------------------------------------------------------------------------------------------------
# codehealth: allow params -- the scored readings of the rate equations
def ratios(c=None, T=STATE_T, p=None, **kw):
    """The four printed ratios of p. 2576 that need no gas volume, from ``step_rates``."""
    r = step_rates(table_constants() | (c or {}), T, STATE | UNPRINTED | (p or {}), **kw)
    return {k: r[a] / r[b] for k, (a, b) in PAIRS.items()}


def worst_factor(q, keys=tuple(PRINTED)):
    """Largest factor (>= 1) between a computed and a printed ratio."""
    return np.exp(np.max(np.broadcast_arrays(*[abs(np.log(q[k] / PRINTED[k][0])) for k in keys]), axis=0))


# codehealth: allow params -- two steps, the constants and the direction of the rounding
def corner(num, den, c=None, sign=1, extra=None):
    """``r_num/r_den`` with every printed input moved by half its last digit in the worse direction."""
    c, half = table_constants() | (c or {}), HALF | (extra or {})

    def f(cc, pp):
        r = step_rates(cc, STATE_T, pp | UNPRINTED)
        return r[num] / r[den]
    f0, cc, pp = f(c, STATE), dict(c), dict(STATE)
    for k, h in half.items():
        cc[k] = c[k] + sign * np.sign(f(c | {k: c[k] + h}, STATE) - f0) * h
    for k, h in STATE_HALF.items():
        pp[k] = STATE[k] + sign * np.sign(f(c, STATE | {k: STATE[k] + h}) - f0) * h
    return float(f(cc, pp))


def corner_miss(name, c=None, extra=None):
    """Factor between the nearest rounding corner of a ratio and the printed value's own half unit."""
    v, h = PRINTED[name]
    a, b = PAIRS[name]
    return max((v - h) / corner(a, b, c, 1, extra), corner(a, b, c, -1, extra) / (v + h))


SCAN_INPUTS = tuple(HALF) + ("m2", "m4", "n8", "n9")    # m9 is left out: it needs the unprinted CO pressure


def single_input_scan(c=None):
    """Smallest worst miss over the four ratios when one printed input at a time is free.

    Ranges: factors 1e-6 to 1e6 on k and K, +-150 kJ/mol on energies, orders -1 to 4, factors 1e-4 to 1e4 on
    a pressure, 500 to 2000 K, one unit factor 1e-6 to 1e3 on all pressures. Scan, then a bounded search.
    """
    base = table_constants() | (c or {})
    jobs = []
    for k in SCAN_INPUTS:
        if k[0] in "EH":
            g, f = np.linspace(-150, 150, 601), lambda x, k=k: ratios(base | {k: base[k] + x})
        elif k[0] in "mn":
            g, f = np.linspace(-1, 4, 501), lambda x, k=k: ratios(base | {k: x})
        else:
            g, f = np.linspace(-6, 6, 601), lambda x, k=k: ratios(base | {k: base[k] * 10.0**x})
        jobs.append((k, g, f))
    for s in STATE:
        jobs.append((f"p_{s}", np.linspace(-4, 4, 801), lambda x, s=s: ratios(base, p={s: STATE[s] * 10.0**x})))
    jobs.append(("T", np.linspace(500, 2000, 1501), lambda x: ratios(base, T=x)))
    jobs.append(("unit of all pressures", np.linspace(-6, 3, 451),
                 lambda x: ratios(base, p={s: v * 10.0**x for s, v in STATE.items()})))
    out = []
    for name, g, f in jobs:
        v = worst_factor(f(g))
        i = int(np.argmin(v))
        m = minimize_scalar(lambda x: float(worst_factor(f(x))), method="bounded",
                            bounds=(g[max(i - 1, 0)], g[min(i + 1, len(g) - 1)]), options={"xatol": 1e-8})
        out.append((min(float(m.fun), float(v[i])), name, float(m.x)))
    return sorted(out)


READING_AXES = {
    "pressure unit in the O2 adsorption term": ("Pa", "kPa", "bar"),
    "pressure unit in the CO2 adsorption terms": ("Pa", "kPa", "bar"),
    "pressure unit in the numerators": ("Pa", "kPa", "bar"),
    "exponent of the CO2 term in Eq. 13": (2, 1, "nj"),
    "oxygen order in Eq. 12": (0.40, 0.5, 1.0),
    "gas in the last term of Eq. 12": ("CO2", "O2"),
    "orders of step 8 (C2H4, H2O)": ((0.97, 0.0), (0.0, 0.97), (0.97, 0.97)),
}


def reading_scan(keys=tuple(PRINTED)):
    """All combinations of the readings in ``READING_AXES``: list of choices, ratios (arrays), worst factors."""
    unit = {"Pa": 1.0, "kPa": 1e-3, "bar": 1e-5}
    rows = list(product(*READING_AXES.values()))
    n2, m8, n8 = (np.array(v) for v in ([r[4] for r in rows], [r[6][0] for r in rows], [r[6][1] for r in rows]))
    u = [np.array([unit[r[i]] for r in rows]) for i in range(3)]
    q = {k: np.zeros(len(rows)) for k in PRINTED}
    for nd in READING_AXES["exponent of the CO2 term in Eq. 13"]:
        for gas in ("CO2", "O2"):
            i = np.array([r[3] == nd and r[5] == gas for r in rows])
            z = ratios({"n2": n2[i], "m8": m8[i], "n8": n8[i]}, nd=nd, eq12=gas,
                       u_o2=u[0][i], u_co2=u[1][i], u_num=u[2][i])
            for k in q:
                q[k][i] = z[k]
    return rows, q, worst_factor(q, keys)


def ratio_factors(c=None):
    """Factors on steps 5, 6 and 8 that give the printed ratios with step 2 unchanged."""
    q = ratios(c)
    f = {5: 5 / q["r5/r2"], 6: 42 / q["r6/r2"]}
    return f | {8: f[6] * q["r6/r8"] / 230}


def ratio_family(a=1.0):
    """Factors of the sets that give all three printed ratios: ``a`` on step 2, the others follow."""
    return {2: a} | {j: a * v for j, v in ratio_factors().items()}


# ---------------------------------------------------------------------------------------------------------
# Comparison with the figures
# ---------------------------------------------------------------------------------------------------------
QUANT = {"X_O2": "X_O2", "X_CH4": "X_CH4", "Y_C2H6": "Y_C2H6", "Y_C2H4+": "Y_C2H4", "Y_CO": "Y_CO", "Y_CO2": "Y_CO2"}
FIVE = ("X_CH4", "Y_C2H6", "Y_C2H4+", "Y_CO", "Y_CO2")


# codehealth: allow params -- rate set, data, temperature and grid of one comparison
def fig2_errors(kin, fig2, T_C, n=768, P=P0, vg=VG0):
    """Mean relative error per quantity of Fig. 2 at each marker's own contact time.

    Markers below 0.05 % (the reading error of a yield) are left out of the mean.
    """
    s = StanschPlugFlow(kin, T_C, n=n, P=P, vg=vg).solve()
    out = {}
    for q, k in QUANT.items():
        d = fig2[(fig2.quantity == q) & (fig2.T_C == T_C) & (fig2.value_pct >= 0.05)]
        out[q] = float(np.mean(abs(s.at(d.contact_time_kg_s_m3.to_numpy())[k] / d.value_pct.to_numpy() - 1)))
    return out


def mean5(e):
    """Mean of the errors of the methane conversion and the four carbon yields."""
    return float(np.mean([e[q] for q in FIVE]))


def run_state(fig2, i, P=P0, T_C=830):
    """Exit pressures (Pa) of run ``i`` of Fig. 2, from the measured yields and the H and O balances."""
    v = {q: fig2[(fig2.quantity == q) & (fig2.T_C == T_C)].value_pct.to_numpy()[i] for q in QUANT}
    c = FEED2["CH4"]
    y = {"CH4": c * (1 - v["X_CH4"] / 100), "O2": FEED2["O2"] * (1 - v["X_O2"] / 100), "C2H6": c * v["Y_C2H6"] / 200,
         "C2H4": c * v["Y_C2H4+"] / 200, "CO": c * v["Y_CO"] / 100, "CO2": c * v["Y_CO2"] / 100}
    y["H2O"] = 2 * (FEED2["O2"] - y["O2"]) - y["CO"] - 2 * y["CO2"]
    y["H2"] = 2 * (c - y["CH4"]) - 3 * y["C2H6"] - 2 * y["C2H4"] - y["H2O"]
    tot = sum(y.values()) + FEED2["N2"]
    return {s: P * f / tot for s, f in y.items()}


def bracketing(fig2, P=P0, pair=(0, 1)):
    """Pressures of p. 2576 between the exits of two 830 C runs: count, lowest and highest total pressure."""
    a, b = (run_state(fig2, i, P) for i in pair)
    inside = [min(a[s], b[s]) <= v <= max(a[s], b[s]) for s, v in STATE.items()]
    low = max(P * v / max(a[s], b[s]) for s, v in STATE.items())
    high = min(P * v / min(a[s], b[s]) for s, v in STATE.items())
    return int(sum(inside)), low, high


def net_formation(fig2, dx_error=0.0, y_error=0.0):
    """Measured net formation of ethane and ethylene+ between the first two 830 C runs, mol/(kg s)."""
    out = []
    for q in ("Y_C2H6", "Y_C2H4+"):
        d = fig2[(fig2.quantity == q) & (fig2.T_C == 830)]
        dy = np.diff(d.value_pct.to_numpy()[:2])[0] - 2 * y_error
        out.append(dy / 200 * FEED2["CH4"] * C_STP / (np.diff(d.contact_time_kg_s_m3.to_numpy()[:2])[0] + 2 * dx_error))
    return out


def differential_rates(kin, T_C, p_kpa, x_o2=0.0):
    """Formation rates of C2 and of COx, mol/(kg s): at the inlet, or averaged up to an O2 conversion.

    ``p_kpa`` holds the inlet pressures of CH4, O2 and CO2; no other gas is assumed.
    """
    if x_o2 == 0:
        p = np.zeros(9)
        p[[0, 1, 5]] = 1e3 * np.asarray(p_kpa, float)
        r = 1e3 * kin.at(T_C + 273.15)(p)
        return r[1], r[0] + r[2]
    s = OxygenMarch(kin, T_C, dict(zip(("CH4", "O2", "CO2"), p_kpa)), P=1e3 * sum(p_kpa))
    z = s.march(1 - (1 - x_o2) ** (1 / 3)).y[:, -1]
    d = z[:10] @ NU * C_STP / z[10]
    return d[2] + d[3], d[4] + d[5]


def fig4_cox(kin, fig4, basis="total", P=P0):
    """COx yield (%) of the five runs of Fig. 4, on the total carbon fed or on the ethylene carbon."""
    out = []
    for x, T_C in zip(fig4.contact_time_kg_s_m3, fig4.T_C):
        s = OxygenMarch(kin, T_C, FEED4, P=P, rtol=1e-10)
        y = s.flows(float(x))
        out.append(100 * (y[4] + y[5]) / (2 * s.y0[3] + (s.y0[0] if basis == "total" else 0.0)))
    return np.array(out)


# codehealth: allow params -- one run: rates, temperature, contact time, pressure, gas volume
def c2_at(kin, T_C, x=25.0, P=P0, vg=VG0, feed=None):
    """C2 yield (%) at contact time ``x``."""
    s = OxygenMarch(kin, T_C, feed, P, vg, rtol=1e-7)
    y = s.flows(x)
    return 200 * (y[2] + y[3]) / s.y0[0]


def largest_c2(factor_sets, x=25.0):
    """Largest C2 yield at ``x`` over sets of factors, 650 to 1050 C, 100 and 130 kPa, 0.1 and 10 cm3/g.

    A scan over temperature, then a bounded search for each of the best three scan points.
    """
    T = np.linspace(650, 1050, 9)
    hits = []
    for f, P, vg in product(factor_sets, (100e3, 130e3), (0.1, 10.0)):
        k = Kinetics(factors=f)
        v = [c2_at(k, t, x, P, vg) for t in T]
        i = int(np.argmax(v))
        hits.append((v[i], i, k, P, vg))
    best = (-1.0,)
    for v, i, k, P, vg in sorted(hits, key=lambda h: -h[0])[:3]:
        m = minimize_scalar(lambda t: -c2_at(k, t, x, P, vg), method="bounded",
                            bounds=(T[max(i - 1, 0)], T[min(i + 1, 8)]), options={"xatol": 0.1})
        best = max(best, (max(-float(m.fun), v), k.factors.get(2, 1.0), float(m.x), P, vg), key=lambda h: h[0])
    return best


BOX = ((10.0, 95.0), (1.0, 20.0), (700.0, 955.0))        # Table 2: p_CH4, p_O2 (kPa), temperature (C)


def box_ceiling(kin, start=None):
    """Largest ethane yield (up to 250 kg s/m3) over the box of Table 2.

    Total pressure 100 kPa, or the sum of the two feeds where that is larger. A 4 x 4 x 5 scan, then a
    bounded Nelder-Mead search from the two best scan points. Returns (yield, p_CH4, p_O2, T_C).
    """
    def f(v):
        c, o, t = (float(np.clip(a, *b)) for a, b in zip(v, BOX))
        P = max(100.0, c + o)
        s = OxygenMarch(kin, t, {"CH4": c, "O2": o, "N2": P - c - o}, P=1e3 * P, rtol=1e-6)
        return -s.ethane_peak()
    grid = sorted(product((10.0, 30.0, 60.0, 95.0), (1.0, 4.0, 10.0, 20.0), np.linspace(700, 955, 5)), key=f)
    top = np.array([b[1] for b in BOX])
    best = None
    for v0 in np.array(grid[:2]):
        simplex = [v0] + [v0 + np.where(v0 + d > top, -d, d) for d in np.diag([10.0, 3.0, 25.0])]
        m = minimize(f, v0, method="Nelder-Mead", bounds=BOX,
                     options={"initial_simplex": np.array(simplex), "xatol": 0.5, "fatol": 1e-4, "maxiter": 120})
        if best is None or m.fun < best.fun:
            best = m
    return (-float(best.fun), *map(float, best.x))


def best_factor_from(kin, step, fig2, n=192):
    """One factor on one step that fits the 830 C runs of Fig. 2 best (mean over ``FIVE``), 1e-3 to 1e3.

    Returns factor, error, and the number of local minima of the scan.
    """
    def f(lf):
        return mean5(fig2_errors(kin.scaled({step: 10.0**lf}), fig2, 830, n=n))
    g = np.linspace(-3, 3, 19)
    v = np.array([f(a) for a in g])
    i = int(np.argmin(v))
    d = np.sign(np.diff(v))
    minima = int(np.sum((d[:-1] < 0) & (d[1:] > 0)))
    m = minimize_scalar(f, bounds=(g[max(i - 1, 0)], g[min(i + 1, len(g) - 1)]), method="bounded", options={"xatol": 3e-3})
    return 10.0 ** float(m.x), float(m.fun), minima


LADDER = (384, 768, 1536)
LADDER_Q = ("Y_C2H6", "Y_C2H4", "Y_CO", "Y_CO2")


# codehealth: allow params -- one run, its grids and two deliberate defects of the break table
def ladder(kin, T_C=830, x=25.0, ns=LADDER, x1_finest=1.0, **kw):
    """Grid ladder of the four carbon yields at contact time ``x``.

    Returns the values per grid, the self-convergence order per yield (``pymrm.checks.observed_orders``) and
    the Richardson limits 2 v(2n) - v(n) of the two finest grids (order 1 imposed). ``x1_finest`` stretches
    the finest grid differently (a defect: the grids are then not nested).
    """
    sol = {n: StanschPlugFlow(kin, T_C, n=n, x1=x1_finest if n == ns[-1] else 1.0, **kw).solve() for n in ns}
    v = {n: np.array([s.at(x)[q] for q in LADDER_Q]) for n, s in sol.items()}
    orders = np.array([observed_orders(lambda n, i=i: float(v[n][i]), ns)["orders"][-1] for i in range(4)], float)
    return {"values": v, "orders": orders, "limit": 2 * v[ns[-1]] - v[ns[-2]], "solves": sol}


# ---------------------------------------------------------------------------------------------------------
# The studies of the page: each takes one configuration, so a break row reruns the same code with one change
# ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    """What the studies depend on; a break row changes one field."""

    kin: Kinetics = Kinetics()
    P: float = P0
    vg: float = VG0
    group_a: tuple = (1, 3)             # direct oxidation of methane
    group_b: tuple = (5, 6)             # oxidation of ethane and of ethylene
    slip_units: tuple = (1e-3, 1e-3)    # C20: units of the O2 and CO2 adsorption pressures
    slip_runs: bool = True              # C23: the runs are computed with the slips
    scan_keys: tuple = tuple(PRINTED)   # C22: ratios that a reading must meet
    formation: str = "measured"         # C6: measured, or the printed ratios times the table's r2
    capped: bool = True                 # C14: r5/r2 = 5 imposed
    table_ceiling: tuple | None = None  # C14: box_ceiling of Table 3, reused when nothing is imposed
    off6: float = 0.0                   # factor on step 6 in the sets without ethylene oxidation
    family: tuple = (1e-4, 1e-2, 0.1, 1.0, 3.0)   # C13: factor on step 2 in the sets that give the ratios
    rescue_only5: bool = False          # C13: only step 5 raised
    run_pair: tuple = (0, 1)            # C5: the two runs that bracket the printed state
    o2_step5: float = 0.5               # pymrm route only
    x1_finest: float = 1.0              # pymrm route only, finest grid of the ladder
    refit: bool = True                  # joint refit: steps 1 to 5 take the factors of REFIT
    slow6: float = 0.187                # joint refit: the slower step 6; also the factor on step 5 or 6 alone in the crossing
    keep_kpa: tuple = (3.0, 5.0, 8.0)   # oxygen pressures, kPa, at which step 2 keeps its Table 3 rate when the order is changed
    tiny6: float = 0.02                 # factor on step 6 alone in the crossing: nearly switched off
    n2_750: float = 0.65                # order of oxygen adsorption in step 2 at 750 C (p. 2576)
    per_c2: int = 2                     # carbon atoms per mole in the C2 rate taken from Fig. 2


def first_order_constants(cfg):
    """Conversion per unit of partial pressure at the state of p. 2576: ethane and ethylene over methane.

    Methane is converted in steps 1, 2 (two per extent) and 3, ethane in steps 5 and 7, ethylene in step 6.
    """
    f = cfg.kin.at(STATE_T)(np.array([(STATE | UNPRINTED | {"N2": 0.0})[s] for s in SPECIES]))
    ch4 = (f[0] + 2 * f[1] + f[2]) / STATE["CH4"]
    return {"conv_c2h6": (f[4] + f[6] * cfg.vg * 1e-6) / STATE["C2H6"] / ch4, "conv_c2h4": f[5] / STATE["C2H4"] / ch4}


def study_ratios(cfg, data):
    """R1: the ratios of p. 2576, their rounding corners and the six pairs."""
    c, nd = cfg.kin.constants, cfg.kin.nd
    q = ratios(c, nd=nd)
    r = step_rates(table_constants() | c, STATE_T, STATE | UNPRINTED, nd=nd)
    want = {2: 1.0, 5: 5.0, 6: 42.0, 8: 42 / 230}
    pairs = {(a, b): abs(np.log(want[b] / want[a] / (r[b] / r[a]))) for a, b in combinations(want, 2)}
    miss = {k: corner_miss(k, c) for k in WRONG}
    return {"r5_r2": q["r5/r2"], "r6_r2": q["r6/r2"], "r6_r8": q["r6/r8"], "r4_r9": q["r4/r9"],
            "vg_1121": 1e6 * r[5] / (1121 * r[7]), "c1_miss": min(miss.values()), "miss": miss,
            "c3_pair": float(np.exp(min(pairs.values()))), "pairs": {k: float(np.exp(v)) for k, v in pairs.items()},
            "c7_ethane": 1 - corner(5, 2, c), "c7_ethylene": 1 - corner(6, 5, c),
            "first5": q["r5/r2"] * STATE["CH4"] / STATE["C2H6"], "first6": q["r6/r2"] * STATE["CH4"] / STATE["C2H4"]} | first_order_constants(cfg)


def study_single(cfg, data):
    """R1: one printed input free at a time."""
    s = single_input_scan(cfg.kin.constants)
    return {"c4_single": s[0][0], "c4_constant": min(v for v, k, _ in s if k in SCAN_INPUTS), "single": s}


def study_slips(cfg, data):
    """R1: the reconstruction by two slips, and the scan of readings."""
    a = ratios(u_o2=cfg.slip_units[0], u_co2=cfg.slip_units[1])
    b = ratios({"m8": 0.0, "n8": 0.97}, nd=cfg.kin.nd)
    both = ratios({"m8": 0.0, "n8": 0.97}, u_o2=cfg.slip_units[0], u_co2=cfg.slip_units[1])
    rows, q, w = reading_scan(cfg.scan_keys)
    i = int(np.argmin(w))
    near = worst_factor(q, ("r5/r2", "r6/r2")) <= 1.15
    near8 = abs(q["r6/r8"] / 230 - 1) <= 0.05
    return {"slip_r5_r2": a["r5/r2"], "slip_r6_r2": a["r6/r2"], "slip_r6_r8": b["r6/r8"], "both_r6_r8": both["r6/r8"],
            "c20_kpa": float(worst_factor(a, ("r5/r2", "r6/r2"))), "c21_exchange": abs(b["r6/r8"] / 230 - 1),
            "c22_best": float(w[i]), "readings": len(rows), "best_reading": rows[i],
            "near_pair": int(near.sum()), "near_r8": int(near8.sum()), "near_all": int((near & near8).sum())}


def study_sign(cfg, data):
    """R2: the printed state against two runs of Fig. 2."""
    n, low, high = bracketing(data["fig2"], cfg.P, cfg.run_pair)
    f = net_formation(data["fig2"])
    if cfg.formation != "measured":
        r2 = 1e3 * step_rates(table_constants(), STATE_T, STATE | UNPRINTED)[2]
        f = [(1 - 5) * r2, (5 - 42) * r2]
    return {"c5_count": n, "c5_margin": min(cfg.P - low, high - cfg.P) / cfg.P, "p_low": low, "p_high": high,
            "c6_ethane": f[0], "c6_ethylene": f[1]}


def fall(d, quantity):
    """First and last CO2 pressure of a series of Fig. 7 at 800 C, and last rate over first."""
    d = d[(d.quantity == quantity) & (d.T_C == 800)].sort_values("p_CO2_kPa")
    return d.p_CO2_kPa.iloc[0], d.p_CO2_kPa.iloc[-1], d.rate_mol_kg_s.iloc[-1] / d.rate_mol_kg_s.iloc[0]


def study_rates(cfg, data):
    """R3: the two open readings against Fig. 7, and the size of r2 against Fig. 6 at 800 C."""
    k, out = cfg.kin, {}
    for name, q, i in (("c8", "R_C2+", 0), ("c9", "R_COx", 1)):
        a, b, m = fall(data["fig7"], q)
        f = [differential_rates(k, 800, (51.0, 7.3, x))[i] for x in (a, b)]
        out |= {f"{name}_fall": f[1] / f[0], f"{name}_measured": m, f"{name}_ratio": f[1] / f[0] / m}
    d = data["fig6"]
    d = d[(d.quantity == "R_C2+") & (d.T_C == 800)]
    out["c10_r2"] = float(np.exp(np.mean([np.log(differential_rates(k, 800, (70.0, p, 0.0))[0] / m)
                                          for p, m in zip(d.p_O2_kPa, d.rate_mol_kg_s)])))
    return out


def rate_scores(kin, data, x_o2=0.0):
    """Table over measured formation rates of Figs. 5 (700 C), 6 and 7: geometric mean, smallest, largest, count."""
    out = {}
    for fig, key, state in (("fig5", "p_CH4_kPa", lambda v: (v, 7.5, 0.0)), ("fig6", "p_O2_kPa", lambda v: (70.0, v, 0.0)),
                            ("fig7", "p_CO2_kPa", lambda v: (51.0, 7.3, v))):
        for (q, T), d in data[fig].groupby(["quantity", "T_C"]):
            i = 0 if q == "R_C2+" else 1
            r = np.array([differential_rates(kin, T, state(v), x_o2)[i] / m for v, m in zip(d[key], d.rate_mol_kg_s)])
            out[fig, q, int(T)] = (float(np.exp(np.log(r).mean())), float(r.min()), float(r.max()), len(r))
    return out


def adsorption_factor_for_fall(kin, target):
    """One factor on K1 and K3 that makes the COx rate fall over Fig. 7 (800 C) by ``target``."""
    c = table_constants()

    def f(s):
        k = replace(kin, constants=kin.constants | {"K1": c["K1"] * s, "K3": c["K3"] * s})
        a, b = (differential_rates(k, 800, (51.0, 7.3, x))[1] for x in (0.31, 8.76))
        return b / a - target
    r = find_roots(f, 0.1, 100.0, n_scan=30, log=True)["roots"]
    if len(r) != 1:
        raise RuntimeError(f"{len(r)} factors")
    return r[0]


def ethane_pyrolysis(T_C, vg=VG0):
    """Ethane conversion (%) for the feed of Fig. 3 (5 % C2H6, 20 % H2O, rest N2) at 1000 kg s/m3."""
    s = OxygenMarch(Kinetics(), T_C, {"C2H6": 0.05, "H2O": 0.20, "N2": 0.75}, vg=vg)
    return 100 * (1 - s.flows(1000.0)[2] / s.y0[2])


def study_runs(cfg, data):
    """R4: the runs of Fig. 2 at 830 and 700 C."""
    e = {T: fig2_errors(cfg.kin, data["fig2"], T, P=cfg.P, vg=cfg.vg) for T in (830, 700)}
    d = data["fig2"][(data["fig2"].T_C == 700) & (data["fig2"].quantity == "X_O2")].sort_values("contact_time_kg_s_m3")
    s = StanschPlugFlow(cfg.kin, 700, P=cfg.P, vg=cfg.vg).solve()
    q = s.at(d.contact_time_kg_s_m3.to_numpy())["X_O2"] / d.value_pct.to_numpy()
    met = [e[700]["Y_C2H6"] <= 0.16, e[700]["X_CH4"] <= 0.15]
    return {"errors": e, "c11_ethane": e[830]["Y_C2H6"], "c11_methane": e[830]["X_CH4"],
            "c11b_ethane": e[700]["Y_C2H6"], "c11b_methane": e[700]["X_CH4"], "c11b_met": sum(met),
            "c11b_margin": min(abs(e[700]["Y_C2H6"] - 0.16), abs(e[700]["X_CH4"] - 0.15)),
            "c12_ethylene": e[830]["Y_C2H4+"], "mean5_830": mean5(e[830]),
            "co_830": e[830]["Y_CO"], "co2_830": e[830]["Y_CO2"],
            "xo2_700": q, **{f"xo2_700_{i + 1}": v for i, v in enumerate(q)}}


def study_first_point(cfg, data):
    """R4: mean rates of the first 700 C run of Fig. 2 (at the mean contact time of its markers) against Fig. 6 at the nearest O2 pressure, mol/(kg s)."""
    d = data["fig2"][data["fig2"].T_C == 700].sort_values("contact_time_kg_s_m3").groupby("quantity").first()
    tau = d.contact_time_kg_s_m3                  # the markers of one run are read at slightly different contact times: use their mean
    rate = d.value_pct / 100 * FEED2["CH4"] * C_STP / tau.mean()                     # mol carbon/(kg s)
    f = data["fig6"][data["fig6"].T_C == 700]
    f = f[(f.p_O2_kPa > 9) & (f.p_O2_kPa < 10)].set_index("quantity")
    c2, cox = (rate["Y_C2H6"] + rate["Y_C2H4+"]) / cfg.per_c2, rate["Y_CO"] + rate["Y_CO2"]
    x_o2 = d.value_pct["X_O2"] / 100
    t = differential_rates(cfg.kin, 700, (70.0, 10.0, 0.0), x_o2)
    return {"fig2_c2": c2, "fig2_cox": cox, "fig6_c2": f.rate_mol_kg_s["R_C2+"], "fig6_cox": f.rate_mol_kg_s["R_COx"],
            "fig6_p": f.p_O2_kPa["R_C2+"], "first_x_o2": 100 * x_o2, "fig2_tau": tau.mean(), "fig2_tau_min": tau.min(), "fig2_tau_max": tau.max(), "table_c2": t[0], "table_cox": t[1],
            "fig2_over_fig6": c2 / f.rate_mol_kg_s["R_C2+"], "fig2_over_fig6_cox": cox / f.rate_mol_kg_s["R_COx"]}


def study_fit(cfg, data):
    """R4: one factor on ethylene oxidation (step 6) fitted to the 830 C runs."""
    f, e, minima = best_factor_from(cfg.kin, 6, data["fig2"])
    return {"fit6_factor": f, "fit6_error": e, "fit6_minima": minima}


# Factors on steps 1 to 5 fitted together to the six 830 C runs of Fig. 2 (:func:`joint_refit`), for three given
# factors on step 6: as printed, slow, off. Each is the best of the starts tried: its error is an upper bound.
REFIT = {
    "printed": {1: 1.32, 2: 1.45, 3: 0.0332, 4: 0.726, 5: 1.94},
    "slow": {1: 2.52, 2: 1.15, 3: 0.64, 4: 0.0317, 5: 1.32},
    "off": {1: 2.67, 2: 1.08, 3: 0.809, 4: 0.0327, 5: 1.19},
}


# codehealth: allow params -- the rate of step 6, the start, the data and two settings of the search
def joint_refit(factor6, start, fig2, n=768, maxfev=400):
    """One factor on each of steps 1 to 5, fitted together to the 830 C runs of Fig. 2 (mean over ``FIVE``).

    Nelder-Mead in the logarithms, factors between 0.03 and 32. Takes about a minute; the page stores the results
    in ``REFIT`` and recomputes their errors. Returns the factors and the error.
    """
    def f(z):
        if np.any(abs(z) > 1.5):
            return 9 + abs(z).max()
        k = Kinetics(factors={j: 10.0**a for j, a in zip(range(1, 6), z)} | {6: factor6})
        return mean5(fig2_errors(k, fig2, 830, n=n))
    z0 = np.log10([start[j] for j in range(1, 6)])
    m = minimize(f, z0, method="Nelder-Mead", options={"maxfev": maxfev, "xatol": 1e-3, "fatol": 1e-5,
                                                       "initial_simplex": np.vstack([z0, z0 + 0.02 * np.eye(5)])})
    return {j: 10.0**a for j, a in zip(range(1, 6), m.x)}, float(m.fun)


def study_refit(cfg, data):
    """R2: with steps 1 to 5 refitted, do the 830 C runs still choose between three rates of step 6?"""
    six = {"printed": 1.0, "slow": cfg.slow6, "off": cfg.off6}
    kin = {k: cfg.kin.scaled((REFIT[k] if cfg.refit else {}) | {6: f}) for k, f in six.items()}
    out = {f"refit_{k}": mean5(fig2_errors(v, data["fig2"], 830, P=cfg.P, vg=cfg.vg)) for k, v in kin.items()}
    kw = dict(P=cfg.P, vg=cfg.vg)
    for k in ("printed", "slow"):
        out[f"refit_T_{k}"] = crossing(kin[k], cfg.group_a, cfg.group_b, **kw)[0]
    off = study_noswitch(replace(cfg, kin=kin["off"], off6=1.0), data)
    e = [out[f"refit_{k}"] for k in six]
    return out | {"refit_spread": max(e) - min(e), "refit_off_margin": off["noswitch_margin"]}


def step2_match(kin, n2, T_C, kPa):
    """Factor on step 2 that gives it, with the oxygen order ``n2``, the rate of Table 3 at ``kPa`` of O2 (no CO2)."""
    p = STATE | UNPRINTED | {"O2": kPa * 1e3, "CO2": 0.0}
    c0 = table_constants() | kin.constants
    r = [step_rates(c0 | {"n2": n}, T_C + 273.15, p, nd=kin.nd, eq12=kin.eq12)[2] for n in (c0["n2"], n2)]
    return r[0] / r[1]


def study_order750(cfg, data):
    """R2: the two gains at 750 C with the order of oxygen adsorption that the paper gives for 750 C.

    ``order_keep`` repeats it with step 2 scaled to its rate in Table 3 at each oxygen pressure of ``cfg.keep_kpa``.
    """
    k = replace(cfg.kin, constants=cfg.kin.constants | {"n2": cfg.n2_750})

    def gains(kin):
        y = {g: c2_exhaustion(kin.scaled({j: 0.5 for j in js}), 750.0, P=cfg.P, vg=cfg.vg)
             for g, js in (("base", ()), ("a", cfg.group_a), ("b", cfg.group_b))}
        return y["a"] - y["base"], y["b"] - y["base"]
    keep = [gains(k.scaled({2: step2_match(cfg.kin, cfg.n2_750, 750.0, q)})) for q in cfg.keep_kpa]
    a, b = gains(k)
    return {"order_gain_a": a, "order_gain_b": b, "order_keep": keep,
            "order_keep_a": (min(g[0] for g in keep), max(g[0] for g in keep)),
            "order_keep_b": (min(g[1] for g in keep), max(g[1] for g in keep))}


def study_rescue(cfg, data):
    """R4: largest C2 yield at 25 kg s/m3 for the sets that give the printed ratios, T, P and v_g free."""
    sets = [{5: ratio_factors()[5]}] if cfg.rescue_only5 else [ratio_family(a) for a in cfg.family]
    b = largest_c2(sets)
    return {"c13_c2": b[0], "c13_at": b[1:]}


def study_cap(cfg, data):
    """R4: largest ethane yield over the box of Table 2 with r5/r2 = 5 imposed through step 5 or step 2."""
    f5 = ratio_factors()[5] if cfg.capped else 1.0
    if f5 == 1.0 and cfg.table_ceiling is not None:
        a = b = cfg.table_ceiling
    else:
        a, b = box_ceiling(Kinetics(factors={5: f5})), box_ceiling(Kinetics(factors={2: 1 / f5}))
    return {"c14_r5up": a[0], "c14_r2down": b[0], "c14_at": (a[1:], b[1:])}


def study_fig4(cfg, data):
    """R5: steam reforming of ethylene without oxygen."""
    d = data["fig4"]
    m = (d.Y_CO_pct + d.Y_CO2_pct).to_numpy()
    r = fig4_cox(cfg.kin, d, P=cfg.P) / m
    return {"fig4": r, "c15_min": r.min(), "c15_max": r.max()}


def study_ladder(cfg, data):
    """Validation: the pymrm route on three grids against the check values at 830 C, 25 kg s/m3."""
    s = ladder(cfg.kin, x1_finest=cfg.x1_finest, o2_step5=cfg.o2_step5)
    ref = np.array([data["check"][f"pf_830_{q}_at25"] for q in LADDER_Q])
    err = {n: abs(v / ref - 1) for n, v in s["values"].items()}
    n = sorted(err)
    carbon = max(abs(v.y @ ELEMENTS[0] - v.y0 @ ELEMENTS[0]).max() / (v.y0 @ ELEMENTS[0]) for v in s["solves"].values())
    return {"c16_order": float(abs(s["orders"] - 1).max()), "orders": s["orders"], "limit_dev": s["limit"] / ref - 1,
            "orders_ref": np.log2(err[n[-2]] / err[n[-1]]), "c17_limit": float(abs(s["limit"] / ref - 1).max()),
            "err768": float(err[768].max()), "carbon": float(carbon), "nfev": [v.nfev for v in s["solves"].values()]}


TEMPS = (750.0, 830.0, 900.0)


def study_limit(cfg, data):
    """R6: what halving a group of steps adds to the C2 yield at oxygen exhaustion."""
    kw = dict(P=cfg.P, vg=cfg.vg, rtol=1e-9)
    groups = {"a": cfg.group_a, "b": cfg.group_b, "5": (5,), "6": (6,), "4": (4,)}
    out, drop, table = {}, 0.0, {}
    for T in TEMPS:
        z = {}
        for g, js in ({"base": ()} | groups).items():
            s = OxygenMarch(cfg.kin.scaled({j: 0.5 for j in js}), T, **kw).exhaust()
            drop = max(drop, s.c2_drop)
            y = yields(s.y, s.y0)
            z[g] = {"ethane": y["Y_C2H6"], "ethylene": y["Y_C2H4"], "c2": y["Y_C2H6"] + y["Y_C2H4"], "x": s.x_ex,
                    "o2": 100 * s.extents * -NU[:, 1] / s.y0[1], "extents": s.extents, "X_CH4": y["X_CH4"]}
        table[T] = z
        t = f"{T:.0f}"
        out[f"c2_{t}"] = z["base"]["c2"]
        out |= {f"gain_{g}_{t}": z[g]["c2"] - z["base"]["c2"] for g in groups}
        out[f"margin_{t}"] = out[f"gain_a_{t}"] - out[f"gain_b_{t}"]
    b = table[830.0]
    for g in ("5", "6"):
        for q in ("ethane", "ethylene"):
            out[f"split{g}_{q}"] = b[g][q] - b["base"][q]
    d = b["5"]["extents"] - b["base"]["extents"]                      # what the slower step 5 changes, extents
    y0 = feed_vector(FEED2)[0]
    out |= {"gain5_coupling": 200 * d[1] / y0, "gain5_burn": -200 * (d[5] + d[7]) / y0,
            "o2_56_base": b["base"]["o2"][4] + b["base"]["o2"][5], "o2_56_half5": b["5"]["o2"][4] + b["5"]["o2"][5],
            "x_ex_830": b["base"]["x"]}
    return out | {"c18_low": out["margin_750"], "c18_high": out["margin_900"], "c2_drop": drop, "limit": table}


def alternatives(kin):
    """The alternatives for the crossing: (label, listed in C19, keyword arguments of :func:`crossing`)."""
    def f(**k):
        return {"kin": kin.scaled({int(a[1:]): v for a, v in k.items()})}
    return [
        ("baseline", True, {}), ("rates x 0.9 instead of 0.5", True, {"g": 0.9}), ("rates x 2 instead of 0.5", True, {"g": 2.0}),
        ("130 kPa", True, {"P": 130e3}), ("gas volume 1.6 cm3/g", True, {"vg": 1.6}),
        ("exponent 1 in Eq. 13", True, {"kin": replace(kin, nd=1.0)}),
        ("feed with 5 % O2", True, {"feed": {"CH4": 0.7, "O2": 0.05, "N2": 0.25}}),
        ("feed with 18 % O2", True, {"feed": {"CH4": 0.7, "O2": 0.18, "N2": 0.12}}),
        ("feed with 30 % CH4", True, {"feed": {"CH4": 0.3, "O2": 0.1, "N2": 0.6}}),
        ("step 6 x 0.187 (fits Fig. 2 better)", True, f(s6=0.187)),
        ("steps switched off, not halved", False, {"g": 0.0}),
        ("step 5 x 1.8", False, f(s5=1.8)), ("step 2 x 0.6", False, f(s2=0.6)), ("steps 1 and 3 x 0.7", False, f(s1=0.7, s3=0.7)),
        ("step 5 alone against 1 and 3", False, {"group_b": (5,)}),
        ("step 6 alone against 1 and 3", False, {"group_b": (6,)}),
        ("step 6 alone, with step 6 x 0.187", False, {"group_b": (6,)} | f(s6=0.187)),
        ("exponent 1, K of steps 1 and 3 x 2.95 (fits Fig. 7 too)", False,
         {"kin": replace(kin, nd=1.0, constants=kin.constants | {"K1": 2.95 * TABLE3[1][2], "K3": 2.95 * TABLE3[3][2]})}),
        ("exponent 1, steps 1 and 3 x 0.7", False, {"kin": replace(kin, nd=1.0).scaled({1: 0.7, 3: 0.7})}),
    ]


C19 = (780.0, 850.0)


def _crossing_or_nan(*args, **kw):
    """:func:`crossing` (root only), or nan when the margin keeps its sign."""
    try:
        return crossing(*args, **kw)[0]
    except RuntimeError as err:
        if not str(err).startswith("0 crossings, 0 failed"):
            raise
        return np.nan


def crossings_one_rate(cfg):
    """Crossing with step 6 nearly switched off (``tiny6``), step 5 or step 6 slowed by ``slow6``; the other rates as in ``cfg.kin``."""
    return {key: _crossing_or_nan(cfg.kin.scaled({step: f}), cfg.group_a, cfg.group_b, P=cfg.P, vg=cfg.vg)
            for key, step, f in (("T_s6_tiny", 6, cfg.tiny6), ("T_s5_slow", 5, cfg.slow6))}


def study_crossing(cfg, data):
    """R6: the crossing temperature at the baseline and at every alternative."""
    rows = []
    for label, listed, kw in alternatives(cfg.kin):
        kw = {"kin": cfg.kin, "P": cfg.P, "vg": cfg.vg, "group_a": cfg.group_a, "group_b": cfg.group_b} | kw
        try:
            rows.append((label, listed, *crossing(**kw)))
        except RuntimeError as err:
            if not str(err).startswith("0 crossings, 0 failed"):
                raise
            rows.append((label, listed, np.nan, np.nan, np.nan))      # the margin keeps its sign: no crossing
    t4 = _crossing_or_nan(cfg.kin, (4,), cfg.group_b, hi=830.0, P=cfg.P, vg=cfg.vg)     # CO oxidation (step 4) against steps 5 and 6
    one = crossings_one_rate(cfg)
    t = [r[2] for r in rows if r[1]]
    x = [r[2] for r in rows if not r[1]]
    every = t + x
    return {"T_cross": rows[0][2], "c19_low": float(np.nanmin(t)), "c19_high": float(np.nanmax(t)), "crossings": rows,
            "T_low": float(np.nanmin(every)), "T_high": float(np.nanmax(every)), "T_6alone": rows[15][2], "T_6alone_slow": rows[16][2],
            "T_co": t4, "T_s6_slow": rows[9][2], **one, "T_nd1_k": rows[17][2], "T_nd1_13": rows[18][2],
            "c19_extra_inside": sum(C19[0] <= v <= C19[1] for v in x),
            "c19_extra_margin": float(np.nanmin(np.abs(np.subtract.outer(x, C19))))}


def study_noswitch(cfg, data):
    """R6: without ethylene oxidation, smallest gain (group a) minus gain (group b) from 700 to 955 C."""
    k = cfg.kin.scaled({6: cfg.off6})
    ka, kb = (k.scaled({j: 0.5 for j in js}) for js in (cfg.group_a, cfg.group_b))
    kw = dict(P=cfg.P, vg=cfg.vg)
    z = [(c2_exhaustion(ka, T, **kw) - c2_exhaustion(kb, T, **kw), T) for T in np.linspace(700.0, 955.0, 12)]
    return {"noswitch_margin": min(z)[0], "noswitch_at": min(z)[1]}


def study_fv_gain(cfg, data):
    """Validation of R6: the same gains from the pymrm route, largest C2 yield over contact time, extrapolated."""
    worst, rows = 0.0, []
    for T, L in ((750.0, 100.0), (830.0, 50.0), (900.0, 50.0)):
        v = {}
        for g, js in (("base", ()), ("a", cfg.group_a), ("b", cfg.group_b)):
            top = []
            for n in (384, 768):
                f = StanschPlugFlow(cfg.kin.scaled({j: 0.5 for j in js}), T, length=L, n=n, P=cfg.P, vg=cfg.vg,
                                    o2_step5=cfg.o2_step5).solve().on_faces()
                top.append(float((f["Y_C2H6"] + f["Y_C2H4"]).max()))
            v[g] = 2 * top[1] - top[0]
        for g in "ab":
            ref = c2_exhaustion(cfg.kin.scaled({j: 0.5 for j in (cfg.group_a if g == "a" else cfg.group_b)}), T,
                                P=cfg.P, vg=cfg.vg) - c2_exhaustion(cfg.kin, T, P=cfg.P, vg=cfg.vg)
            rows.append((T, g, v[g] - v["base"], ref))
            worst = max(worst, abs(rows[-1][2] - ref))
    return {"fv_gain_gap": worst, "fv_gains": rows}


def study_slip_runs(cfg, data):
    """R1, R4, R5: the runs computed with the two slips."""
    a = replace(cfg.kin, u_ads=1e-3) if cfg.slip_runs else cfg.kin
    b = replace(cfg.kin, constants=cfg.kin.constants | {"m8": 0.0, "n8": 0.97}) if cfg.slip_runs else cfg.kin
    d = data["fig4"]
    r = fig4_cox(b, d) / (d.Y_CO_pct + d.Y_CO2_pct).to_numpy()
    return {"c23_ethane": fig2_errors(a, data["fig2"], 830)["Y_C2H6"], "c23_fig4_min": r.min(), "c23_fig4_max": r.max()}


STUDIES = {f.__name__[6:]: f for f in (
    study_ratios, study_single, study_slips, study_sign, study_rates, study_runs, study_first_point, study_fit,
    study_refit, study_order750, study_rescue, study_cap,
    study_fig4, study_ladder, study_limit, study_crossing, study_noswitch,
    study_fv_gain, study_slip_runs)}


def run(cfg, only, data, times=None):
    """Run the named studies for one configuration and merge their results."""
    import time
    out = {}
    for name in only:
        t = time.time()
        out |= STUDIES[name](cfg, data)
        if times is not None:
            times[name] = time.time() - t
    return out


def check_quantities():
    """Every row of data/check_values.csv from this module.

    The plug-flow rows come from :class:`OxygenMarch`, the same choice of independent variable as the script
    behind the table; the pymrm route is compared with the table in :func:`study_ladder`.
    """
    k, k1, q = Kinetics(), Kinetics(nd=1.0), ratios()
    out = {}
    p = np.array([(STATE | UNPRINTED | {"N2": 0.0})[s] for s in SPECIES])
    out |= {f"state_r{j + 1}": v for j, v in enumerate(k.at(STATE_T)(p))}
    for name, key in (("ratio_r5_r2", "r5/r2"), ("ratio_r6_r2", "r6/r2"), ("ratio_r6_r8", "r6/r8"), ("ratio_r4_r9", "r4/r9")):
        out[name] = q[key]
    f = ratio_factors()
    s = study_ratios(Config(), None)
    out |= {"vg_for_1121_cm3_g": s["vg_1121"], "ratio_r4_r9_exponent1": ratios(nd=1.0)["r4/r9"],
            "ratio_r5_r2_eq12_printed": ratios(eq12="O2")["r5/r2"], "first_order_r5_r2": s["first5"],
            "first_order_r6_r2": s["first6"], "factor_r5": f[5], "factor_r6": f[6], "factor_r8": f[8],
            "factor_r8_over_r6": f[8] / f[6], "p_C2H6_where_r5_equals_r2_table_kPa": 1.9 * q["r5/r2"] ** (-1 / 0.95),
            "p_C2H6_where_r5_equals_r2_ratio_kPa": 1.9 * 5 ** (-1 / 0.95)}

    def rel(kin, i, a, b):
        return differential_rates(kin, 800, (51.0, 7.3, b))[i] / differential_rates(kin, 800, (51.0, 7.3, a))[i]
    out |= {"fig7_fall_C2": rel(k, 0, 0.32, 8.77), "fig7_fall_COx_exponent2": rel(k, 1, 0.31, 8.76),
            "fig7_fall_COx_exponent1": rel(k1, 1, 0.31, 8.76)}
    sets = {"830": k, "830_exponent1": k1, "830_ratios_r2kept": Kinetics(factors=ratio_family(1.0)),
            "830_ratios_r5kept": Kinetics(factors=ratio_family(1 / f[5])), "830_r5only": Kinetics(factors={5: f[5]}),
            "830_r6only": Kinetics(factors={6: f[6]})}
    for tag, kin in sets.items():
        m = OxygenMarch(kin, 830, rtol=1e-10).exhaust()
        y = yields(m.y, m.y0)
        out |= {f"pf_{tag}_x_exhaustion": m.x_ex, f"pf_{tag}_C2_at_exhaustion_pct": y["Y_C2H6"] + y["Y_C2H4"],
                f"pf_{tag}_X_CH4_final": y["X_CH4"]}
        out |= {f"pf_{tag}_{a}_at25": v for a, v in yields(m.flows(25.0), m.y0).items() if a[0] == "Y"}
        if tag == "830":
            for x in (1.75, 3.6):
                out |= {f"pf_830_{a}_at{x:g}": v for a, v in yields(m.flows(x), m.y0).items()}
    m = OxygenMarch(k, 700, rtol=1e-10)
    out |= {f"pf_700_{a}_at25": v for a, v in yields(m.flows(25.0), m.y0).items()}
    for T in (750, 830, 900):
        b = c2_exhaustion(k, T, rtol=1e-10)
        out[f"c2_at_exhaustion_{T}"] = b
        for js in ((1,), (3,), (5,), (6,), (1, 3), (5, 6)):
            out[f"gain_half_{''.join(map(str, js))}_{T}"] = c2_exhaustion(k.scaled({j: 0.5 for j in js}), T, rtol=1e-10) - b
    out |= {"T_cross_C": crossing(k)[0], "T_cross_C_P130": crossing(k, P=130e3)[0]}

    class Runs:
        contact_time_kg_s_m3 = (500, 500, 1000, 1000, 1000)
        T_C = (850, 880, 800, 850, 880)
    for x, t, v in zip(Runs.contact_time_kg_s_m3, Runs.T_C, fig4_cox(k, Runs)):
        out[f"fig4_COx_{x}_{t}"] = v
    out["fig4_COx_1000_880_r8x11.4"] = fig4_cox(k.scaled({8: f[8] / f[6]}), Runs)[-1]
    return out

"""Methanol and dimethyl ether from synthesis gas over two catalysts in one mixed reactor.

The rate law of Ng, Chadwick and Toseland (1999), Eqs. 8 to 10 with Table 1, in a perfectly mixed
reactor at 250 degrees C and 50 bar. Each feed has three unknowns, the extents per mole of carbon oxides
fed of CO2 + 3 H2 = CH3OH + H2O, CO2 + H2 = CO + H2O and 2 CH3OH = CH3OCH3 + H2O. All feeds are solved
together in one sparse system.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
from pymrm import NumJac, newton
from pymrm.checks import find_roots
from scipy.integrate import solve_ivp
from scipy.optimize import elementwise, least_squares, linprog, minimize_scalar

R_GAS = 8.314462618  # J/(mol K)
T = 523.15  # K, 250 degrees C
P = 50.0  # bar
C_PER_BAR = 1e5 / (R_GAS * T) / 1000.0  # kmol/m3 per bar, ideal gas (CHOSEN)
COX = 0.18  # mole fraction of CO + CO2 in the feeds of the paper
GHSV = 27500.0  # 1/h, printed
V_STP = 22.414  # L/mol, gas at 0 degrees C and 1 atm (CHOSEN)
BED = 34.8 / (np.pi / 4 * 1.6**2 * 15.0)  # g/cm3, Vanden Bussche and Froment, Table 3: mass over tube volume
CHOSEN_SCALE = 0.7  # CHOSEN after looking at Fig. 2: the share of the fitted mass with which the law stays near the measured totals
LIMIT, SPREAD = 0.7, 0.25  # CHOSEN: share of equilibrium and relative change of A per point of yield, above which a run fixes A badly

SPECIES = ("CO2", "CO", "H2", "H2O", "CH3OH", "DME", "He")
NU = np.array([[-1, 0, -3, 1, 1, 0, 0],  # CO2 + 3 H2 = CH3OH + H2O
               [-1, 1, -1, 1, 0, 0, 0],  # CO2 + H2 = CO + H2O
               [0, 0, 0, 1, -2, 1, 0]], float)  # 2 CH3OH = CH3OCH3 + H2O
ATOMS = {"C": np.array([1, 1, 0, 0, 1, 2, 0.0]), "H": np.array([0, 0, 2, 2, 4, 6, 0.0]),
         "O": np.array([2, 1, 0, 1, 1, 1, 0.0])}

# A and B (J/mol) of A exp(B/RT). Ng et al. (1999), Table 1, p. 3590; no units printed there.
TABLE1 = {"k1": (1.65, 36696.0), "K2": (3.61e3, 0.0), "K3": (0.37, 17197.0), "K4": (7.14e-11, 124119.0),
          "k5": (1.09e10, -94765.0), "KM": (7.9e-4, 70500.0), "k6": (3.7e10, -105000.0), "KW": (0.84e-1, 41100.0)}
# Vanden Bussche and Froment (1996), Table 2, p. 6: the same five groups; K3 is there sqrt(K_H2).
VBF_TABLE2 = {"k1": (1.07, 36696.0), "K2": (3453.38, 0.0), "K3": (0.499, 17197.0), "K4": (6.62e-11, 124119.0),
              "k5": (1.22e10, -94765.0)}
HALF_UNIT = {"k1": 0.005, "K2": 5.0, "K3": 0.005, "K4": 0.005e-11, "k5": 0.005e10}  # of the A in Table 1


def arrhenius(table):
    """Constants of a table at 250 degrees C, ``A exp(B/RT)``."""
    return {k: a * np.exp(b / (R_GAS * T)) for k, (a, b) in table.items()}


def keq_graaf():
    """Equilibrium constants of methanol (1/bar2) and of the reverse shift (-).

    The forms that Vanden Bussche and Froment (1996, p. 5) take from Graaf et al. (1986).
    """
    return 10 ** (3066 / T - 10.592), 10 ** (-2073 / T + 2.029)


def keq_nasa(frame):
    """The three equilibrium constants from NASA nine-coefficient polynomials (``frame`` has a row per species)."""
    a = frame.set_index("species").iloc[:, :9].T.astype(float)
    a.index = range(9)
    h = -a.loc[0] / T**2 + a.loc[1] * np.log(T) / T + a.loc[2] + a.loc[3] * T / 2 + a.loc[4] * T**2 / 3 \
        + a.loc[5] * T**3 / 4 + a.loc[6] * T**4 / 5 + a.loc[7] / T
    s = -a.loc[0] / T**2 / 2 - a.loc[1] / T + a.loc[2] * np.log(T) + a.loc[3] * T + a.loc[4] * T**2 / 2 \
        + a.loc[5] * T**3 / 3 + a.loc[6] * T**4 / 4 + a.loc[8]
    g = h - s  # G/(RT)
    return (float(np.exp(g["CO2"] + 3 * g["H2"] - g["CH3OH"] - g["H2O"])),
            float(np.exp(g["CO2"] + g["H2"] - g["CO"] - g["H2O"])),
            float(np.exp(2 * g["CH3OH"] - g["CH3OCH3"] - g["H2O"])))


@dataclass(frozen=True)
class Law:
    """One reading of Eqs. 8 to 10 with Table 1.

    Attributes
    ----------
    keq : tuple of float
        Equilibrium constants of methanol (1/bar2), reverse shift (-) and dehydration (-).
    k3_is_root : bool
        True: K3 of the table is sqrt(K_H2), so the hydrogen term is ``K3 sqrt(p_H2)``.
        False: the number of the table goes under the root, ``sqrt(K3 p_H2)``.
    k6_count : float
        Moles of ether formed per unit of r3: 0.5 when the rate counts methanol, 1 when it counts ether.
    k6_unit : float
        r3 in mol/(kg s) per unit of the table: 1/3.6 for mol/(g h), 1 for the unit of k1 and k5.
    conc : float
        Concentrations in Eq. 10 per kmol/m3: 1, or 1000 for mol/m3.
    table : dict
        A and B of the constants.
    factors : dict
        Multipliers on constants ("k1" ... "KW", "Keqm1", "Keqm2", "Keqm3"); a value may be an array with one
        entry per feed.
    nu : numpy.ndarray
        Stoichiometric matrix, reactions by species.
    """

    keq: tuple
    k3_is_root: bool = True
    k6_count: float = 0.5
    k6_unit: float = 1 / 3.6
    conc: float = 1.0
    table: dict = field(default_factory=lambda: TABLE1)
    factors: dict = field(default_factory=dict)
    nu: np.ndarray = field(default_factory=lambda: NU)

    def constants(self):
        """All constants at 250 degrees C, multipliers included."""
        c = arrhenius(self.table) | dict(zip(("Keqm1", "Keqm2", "Keqm3"), self.keq))
        return {k: v * self.factors.get(k, 1.0) for k, v in c.items()}

    def scaled(self, **factors):
        """The same law with further multipliers."""
        new = dict(self.factors)
        for k, v in factors.items():
            new[k] = new.get(k, 1.0) * v
        return replace(self, factors=new)


def rates(n, law, c=None):
    """Rates of Eqs. 8, 9 and 10 for flows ``n`` (..., 7); each in the unit of its own constant."""
    c = c or law.constants()
    co2, co, h2, w, m, d = np.moveaxis(P * n / n.sum(-1, keepdims=True), -1, 0)[:6]
    hyd = c["K3"] * np.sqrt(h2) if law.k3_is_root else np.sqrt(c["K3"] * h2)
    den = 1 + c["K2"] * w / h2 + hyd + c["K4"] * w
    r1 = c["k1"] * (h2 * co2 - m * w / (h2**2 * c["Keqm1"])) / den**3
    r2 = c["k5"] * (co2 - co * w / (h2 * c["Keqm2"])) / den
    q = C_PER_BAR * law.conc
    r3 = c["k6"] * c["KM"] ** 2 * q**2 * (m**2 - w * d / c["Keqm3"])
    r3 = r3 / (1 + 2 * np.sqrt(c["KM"] * m * q) + c["KW"] * w * q) ** 4
    return np.stack([r1, r2, r3], -1)


def feed(x, h=4.0, cox=COX):
    """Mole fractions (..., 7) of a feed: x = CO2/(CO2 + CO), h = H2/COx, the rest is helium."""
    x, h, cox = np.broadcast_arrays(*(np.asarray(v, float) for v in (x, h, cox)))
    o = np.zeros_like(x)
    return np.stack([cox * x, cox * (1 - x), cox * h, o, o, o, 1 - cox * (1 + h)], -1)


def _source(law, x, h, phi, A, cox):  # codehealth: allow params -- the operating point of the reactor
    """Feed flows and the function extents -> (mass per flow) x rates, both per mole of COx fed."""
    x, h, phi, A, cox = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float)) for v in (x, h, phi, A, cox)))
    n0, c = feed(x, h, cox), law.constants()
    s = (A / cox)[:, None] * np.stack([np.ones_like(phi), np.ones_like(phi), phi * law.k6_unit * law.k6_count], -1)
    flows = lambda z: n0 + cox[:, None] * (z @ law.nu)
    return x, flows, lambda z: s * rates(np.maximum(flows(z), 1e-13), law, c)


def residual_function(law, x, h=4.0, phi=0.0, A=15.0, cox=COX):  # codehealth: allow params -- operating point
    """Residual and sparse Jacobian of the steady balances, ``z - (mass per flow) rates(z)``."""
    x, _, src = _source(law, x, h, phi, A, cox)
    shape, jac = (x.size, 3), NumJac((x.size, 3))
    eye = sp.eye_array(3 * x.size, format="csc")

    def res(u):
        g, j = jac(src, u.reshape(shape))
        return u - g.ravel(), eye - j
    return res


STEPS = {"accepted": 0, "failed": 0, "cold restarts": 0}


def steady(law, x, h=4.0, phi=0.0, A=15.0, cox=COX, start=None, tol=1e-9, last=1e9):  # codehealth: allow params -- operating point
    """Steady state of the mixed reactor for many feeds in one sparse system.

    Implicit steps of the unsteady reactor, each three times longer than the one before, from a gas with a
    little product, until the step no longer matters. With ``start`` one Newton solve at the longest step is
    tried first.

    Parameters
    ----------
    x, h, phi, A, cox : float or array, one entry per feed
        CO2/(CO2 + CO) and H2/COx in the feed, g alumina per g CuO/ZnO/Al2O3, 3.6 times the mass of
        CuO/ZnO/Al2O3 per molar flow of feed (g h/mol), and the mole fraction of carbon oxides.
    start : array, optional
        A state nearby, tried first.
    tol, last : float
        Step tolerance of newton and length of the last step in residence times.

    Returns
    -------
    numpy.ndarray
        Extents (n_feeds, 3) per mole of COx fed.
    """
    x, flows, src = _source(law, x, h, phi, A, cox)
    shape = (x.size, 3)
    jac, eye = NumJac(shape), sp.eye_array(3 * x.size, format="csc")

    def step(old, dt):
        def res(u):
            g, j = jac(src, u.reshape(shape))
            return (u - old.ravel()) / dt + u - g.ravel(), eye * (1 / dt + 1) - j
        try:
            s = newton(res, old.ravel(), tol=tol, maxfev=25)
        except (ArithmeticError, RuntimeError, ValueError):  # NewtonBreakdown: a singular Jacobian
            return None
        z = s.x.reshape(shape)
        ok = s.success and flows(z)[:, [0, 2, 3, 4]].min() > -1e-12
        return z if ok else None

    if start is not None:
        z = step(np.broadcast_to(start, shape).copy(), last)
        if z is not None:
            return z
        STEPS["cold restarts"] += 1
    has_alumina = np.broadcast_to(np.asarray(phi, float), x.shape) > 0
    z = np.stack([0.1 * x, 0 * x, np.where(has_alumina, 0.02 * x, 0)], -1)
    dt = 1e-3
    for _ in range(400):
        new = step(z, dt)
        if new is None:
            STEPS["failed"] += 1
            dt /= 4
            continue
        STEPS["accepted"] += 1
        z, dt = new, dt * 3
        if dt > last:
            return z
    raise RuntimeError("the march to the steady state did not finish")


def steady_co2_free(law, h=4.0, phi=0.5, A=15.0):
    """The reacting state of a feed without CO2, reached from a feed with 0.0001 of the oxides as CO2."""
    return steady(law, 0.0, h, phi, A, start=steady(law, 1e-4, h, phi, A))


def rest_lsoda(law, x, h=4.0, phi=0.0, A=15.0, cox=COX):  # codehealth: allow params -- operating point
    """Second route: the unsteady mixed reactor of one feed integrated by LSODA until it rests."""
    _, _, src = _source(law, x, h, phi, A, cox)
    z0 = np.array([0.1 * x, 0.0, 0.02 * x if phi > 0 else 0.0])
    s = solve_ivp(lambda t, z: src(z[None])[0] - z, (0, 400), z0, method="LSODA", rtol=1e-10, atol=1e-13)
    if s.status != 0:
        raise RuntimeError(s.message)
    return s.y[:, -1]


def yields(z):
    """Total methanol (Eq. 5), methanol and ether yield in % of the COx fed; last axis total, methanol, ether."""
    return 100 * np.stack([z[..., 0], z[..., 0] - 2 * z[..., 2], z[..., 2]], -1)


def total(law, x, h=4.0, phi=0.0, A=15.0, cox=COX, start=None):  # codehealth: allow params -- operating point
    """Total methanol yield (%), Eq. 5."""
    return 100 * steady(law, x, h, phi, A, cox, start)[:, 0]


def outlet_fraction(z, x):
    """CO2/(CO2 + CO) in the outlet."""
    return (x - z[..., 0] - z[..., 1]) / (1 - z[..., 0])


def equilibrium_yield(x, h=4.0, cox=COX, keq=None):
    """Equilibrium methanol yield (%) without alumina from mass action alone, no kinetics."""
    k1, k2 = (keq or keq_graaf())[:2]

    def shift(a):  # extent b of the reverse shift at shift equilibrium: a quadratic
        p2, p1 = 1 - k2, (1 - x) + a + k2 * ((h - 3 * a) + (x - a))
        p0 = (1 - x) * a - k2 * (x - a) * (h - 3 * a)
        disc = p1**2 - 4 * p2 * p0
        return (-p1 + np.sqrt(disc)) / (2 * p2) if disc >= 0 else np.nan

    def gap(a):
        b = shift(a)
        p = P * feed(x, h, cox) + P * cox * (a * NU[0] + b * NU[1])
        p = p / (1 - 2 * cox * a)
        return p[4] * p[3] - k1 * p[0] * p[2] ** 3 if p[:3].min() > 0 else np.nan
    r = find_roots(gap, 1e-9, 0.999, n_scan=400, xtol=1e-15)["roots"]
    if len(r) != 1:
        raise ValueError(f"{len(r)} equilibrium states found")
    return 100 * r[0]


def one_root(f, lo, hi, *args, n_scan=25):  # codehealth: allow params -- function, bracket and its cases
    """Roots in ``lo`` to ``hi`` of ``f(t, *args)``, one per entry of the arguments.

    The interval is scanned first in one call; raises unless each entry has exactly one sign change.
    """
    if args:
        args = np.broadcast_arrays(*(np.atleast_1d(np.asarray(a, float)) for a in args))
    grid = np.linspace(lo, hi, n_scan)
    cases = args[0].size if args else 1
    val = f(np.tile(grid, cases), *(np.repeat(a, n_scan) for a in args)).reshape(-1, n_scan)
    change = np.sign(val[:, 1:]) != np.sign(val[:, :-1])
    if not np.all(change.sum(1) == 1):
        raise ValueError(f"sign changes per case: {change.sum(1)}")
    i = change.argmax(1)
    s = elementwise.find_root(f, (grid[i], grid[i + 1]), args=tuple(args), tolerances={"xatol": 1e-13, "xrtol": 1e-13})
    if not np.all(s.success):
        raise RuntimeError("root search failed")
    return s.x


# ---- the digitised lines ----------------------------------------------------

READINGS = {"methanol, mol/(g h)": (0.5, 1 / 3.6), "ether, mol/(g h)": (1.0, 1 / 3.6),
            "methanol, the unit of k1, k5": (0.5, 1.0), "ether, the unit of k1, k5": (1.0, 1.0)}
SERIES = {"total_yield": 0, "methanol_yield": 1, "dme_yield": 2}


class Fig1:
    """Points of Fig. 1 (methanol catalyst alone) and the misses of a law; yields in points, outlet fraction x 100."""

    def __init__(self, data, kind="line", border=0.01, every=1):
        series = data.series.str.replace("_on_frame", "")  # symbols on the frame of the figure
        pick = lambda s: data[(data.figure == 1) & (series == s) & (data.kind == kind) & (data.x > border)]
        y, r = pick("methanol_yield")[::every], pick("outlet_co2_fraction")[::every]
        self.x = np.r_[y.x, r.x]
        self.ny, self.value = len(y), np.r_[y.y, 100 * r.y]
        self.weight = np.ones(self.x.size)  # multiplies the misses in a fit of the mass; ``weigh_outlet`` changes it

    def weigh_outlet(self, weight):
        """Weigh the squared misses of the outlet fraction by ``weight`` against those of the yield in fits of the mass."""
        self.weight[self.ny:] = np.sqrt(weight)
        return self

    def misses(self, law, A, start=None):
        """Model minus figure for one law, and the states."""
        z = steady(law, self.x, A=A, start=start)
        m = 100 * np.where(np.arange(self.x.size) < self.ny, z[:, 0], outlet_fraction(z, self.x)) - self.value
        return m, z

    def score(self, law, A):
        """Largest and rms miss of the yield, largest and rms miss of the outlet fraction (x 100), and where."""
        m = self.misses(law, A)[0]
        y, r = m[: self.ny], m[self.ny:]
        i = np.abs(y).argmax()
        return {"y_max": abs(y[i]), "y_rms": rms(y), "o_max": np.abs(r).max(), "o_rms": rms(r), "x_at_max": self.x[i]}


def rms(v):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(v))))


def fit_mass(law, fig, lo=1.0, hi=60.0):
    """Mass per flow A by least squares on the yield (points) and the outlet fraction (x 100), weighted by ``fig.weight`` (equal by default); ``fig.weight`` multiplies the misses.

    A scan of ``lo`` to ``hi`` on every fourth point must show one minimum inside; a bounded search on all
    points follows.
    """
    masses = np.geomspace(lo, hi, 24)
    sub = np.arange(0, fig.x.size, 4 if fig.x.size > 60 else 1)
    a, x = np.repeat(masses, sub.size), np.tile(fig.x[sub], masses.size)
    z = steady(law, x, A=a)
    m = (100 * np.where(np.tile(sub, masses.size) < fig.ny, z[:, 0], outlet_fraction(z, x)) - np.tile(fig.value[sub], masses.size)) * np.tile(fig.weight[sub], masses.size)
    cost = np.square(m).reshape(masses.size, -1).sum(1)
    d = np.sign(np.diff(cost))
    if np.sum(d[1:] != d[:-1]) != 1 or d[0] > 0:
        raise ValueError("the scan does not show one minimum inside the interval")
    i = int(cost.argmin())
    keep = {"z": None}

    def f(la):
        r, keep["z"] = fig.misses(law, np.exp(la), keep["z"])
        return (r * fig.weight) @ (r * fig.weight)
    s = minimize_scalar(f, bounds=np.log(masses[[i - 1, i + 1]]), method="bounded", options={"xatol": 1e-7})
    return float(np.exp(s.x))


class FreeFit:
    """Fit the mass and further constants of a law to Fig. 1, by least squares or by the largest miss."""

    def __init__(self, law, fig, names):
        self.law, self.fig, self.names, self.z = law, fig, names, None

    def misses(self, p, jacobian=False):
        """Misses at the logarithms ``p`` (mass first); with their derivatives from one larger system."""
        k = len(p)
        points = np.vstack([p, p + 1e-4 * np.eye(k), p - 1e-4 * np.eye(k)]) if jacobian else np.array([p])
        n, x = self.fig.x.size, np.tile(self.fig.x, len(points))
        par = np.exp(np.repeat(points, n, axis=0))
        law = self.law.scaled(**{q: par[:, i + 1] for i, q in enumerate(self.names)})
        z = steady(law, x, A=par[:, 0], start=None if self.z is None else np.tile(self.z, (len(points), 1)))
        self.z = z[:n]
        val = 100 * np.where(np.arange(x.size) % n < self.fig.ny, z[:, 0], outlet_fraction(z, x))
        m = val.reshape(len(points), n) - self.fig.value
        return (m[0], ((m[1:k + 1] - m[k + 1:]) / 2e-4).T) if jacobian else m[0]

    def _result(self, p):
        m = self.misses(p)
        y, r = m[: self.fig.ny], m[self.fig.ny:]
        f = dict(zip(self.names, np.exp(p[1:])))
        return {"A": float(np.exp(p[0])), "factors": f, "y_max": np.abs(y).max(), "y_rms": rms(y), "o_max": np.abs(r).max(),
                "law": self.law.scaled(**f)}

    def least_squares(self, A):
        """Least squares from the mass ``A`` and the printed constants."""
        p0 = np.r_[np.log(A), np.zeros(len(self.names))]
        s = least_squares(self.misses, p0, jac=lambda p: self.misses(p, True)[1], bounds=(-7, 7), xtol=1e-10, max_nfev=80)
        self.p = s.x
        return self._result(s.x)

    def minimax(self, p=None):
        """Smallest largest miss by sequential linear programming in a trust region."""
        p, radius = self.p if p is None else p, 0.3
        m, j = self.misses(p, True)
        k = p.size
        for _ in range(60):
            up, down = np.c_[j, -np.ones(m.size)], np.c_[-j, -np.ones(m.size)]
            s = linprog(np.r_[np.zeros(k), 1], A_ub=np.vstack([up, down]), b_ub=np.r_[-m, m],
                        bounds=[(max(-radius, -7 - q), min(radius, 7 - q)) for q in p] + [(0, None)])
            trial, tj = self.misses(p + s.x[:k], True)
            if np.abs(trial).max() < np.abs(m).max() - 1e-9:
                gain = np.abs(m).max() - np.abs(trial).max()
                p, m, j, radius = p + s.x[:k], trial, tj, radius * 1.5
                if gain < 1e-6:
                    break
            else:
                radius /= 4
                if radius < 1e-7:
                    break
        return self._result(p)


class Figs345:
    """Points of Figs. 3, 4 and 5: both catalysts, and the methanol catalyst alone."""

    def __init__(self, data, kind="line"):
        d = data[(data.kind == kind) & data.figure.isin([3, 4, 5]) & ~data.series.str.contains("higher")]
        d = d[~((d.figure == 5) & (d.x <= 0.05))]  # Fig. 5: every line starts from the same point at no alumina
        self.frame = d.reset_index(drop=True)
        self.name = self.frame.series.str.replace("_on_frame", "")
        fig, x, alone = self.frame.figure, self.frame.x, self.name == "methanol_only_yield"
        # the runs of Fig. 3 without CO2 are compared with the reacting state at 0.0001 of the oxides as CO2
        self.at = {"x": np.where(fig == 3, np.maximum(x, 1e-4), 0.1), "h": np.where(fig == 4, x, 4.0),
                   "phi": np.where(alone, 0.0, np.where(fig == 5, x, 0.5))}
        self.states = None
        self.col = np.where(alone, 0, self.name.map(SERIES).fillna(0)).astype(int)

    def misses(self, law, A, warm=False):
        """Model minus figure, in points of yield; ``warm`` starts from the states of the call before."""
        z = self.states = steady(law, **self.at, A=A, start=self.states if warm else None)
        return yields(z)[np.arange(len(self.col)), self.col] - self.frame.y.to_numpy()

    def by_series(self, m):
        """Largest miss per figure and series."""
        return {f"fig{f}_{s}": float(np.abs(m[(self.frame.figure == f) & (self.name == s)]).max())
                for f, s in sorted(set(zip(self.frame.figure, self.name)))}


def with_k6(law, reading):
    """The law with one of the four readings of k6."""
    count, unit = READINGS[reading]
    return replace(law, k6_count=count, k6_unit=unit)


# ---- what the second catalyst gives -----------------------------------------

def gain(law, A, x, h=4.0, phi=0.5, cox=COX):  # codehealth: allow params -- operating point
    """Total yield without and with alumina at the same mass of CuO/ZnO/Al2O3 per flow, ratio and difference."""
    a, b = total(law, x, h, 0.0, A, cox), total(law, x, h, phi, A, cox)
    return {"without": a, "with": b, "ratio": b / a, "points": b - a}


def gain_at_approach(law, x, h, approach=0.9, phi=0.5):  # codehealth: allow params -- operating point
    """Mass at which the methanol catalyst alone reaches a share of its equilibrium yield, and the gain there."""
    x, h = np.atleast_1d(x).astype(float), np.atleast_1d(h).astype(float)
    eq = np.array([equilibrium_yield(a, b, keq=law.keq) for a, b in zip(x, h)])
    f = lambda la, a, b, e: total(law, a, b, 0.0, np.exp(la)) / e - approach
    la = one_root(f, np.log(0.02), np.log(2000.0), x, h, eq)
    return {"equilibrium": eq, "A": np.exp(la)} | gain(law, np.exp(la), x, h, phi)


def mass_factor(A, bed=BED, molar_volume=V_STP):
    """Fitted mass per flow over the mass that a bed of ``bed`` g/cm3 has at the printed space velocity."""
    return A / 3.6 / (bed * 1000.0 / GHSV * molar_volume)


def mass_for_yield(law, y, x, h=4.0, phi=0.0, cox=COX):  # codehealth: allow params -- one measured run each
    """Masses per flow that give the total yields y (%): 0 for a yield of 0 or less, inf at or above equilibrium."""
    y, x, h, phi, cox = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float)) for v in (y, x, h, phi, cox)))
    top = total(law, x, h, phi, 1e6, cox)
    out = np.where(y <= 0, 0.0, np.inf)
    ok = (y > 0) & (y < top)
    if ok.any():
        f = lambda la, y_, *a: total(law, *a[:3], np.exp(la), a[3]) - y_
        out[ok] = np.exp(one_root(f, np.log(1e-4), np.log(1e6), *(v[ok] for v in (y, x, h, phi, cox))))
    return out, top


def fit_to_run(law, measured, x, h=4.0, phi=0.0, cox=COX, limit=LIMIT, spread=SPREAD):  # codehealth: allow params -- one run
    """The number A from one measured total yield (%), and how well that run fixes it.

    A is 3.6 times the mass of methanol catalyst per molar flow of feed, in g h/mol (``theta``, in g per mol/h, is
    A / 3.6), at the flow of the run; for ``predict`` at another flow, scale it by the ratio of the flows. Returns A, ``theta``, the share of the equilibrium
    yield, and the values of A that a yield one point lower and one point higher would give (``inf`` when that
    yield is at or above equilibrium). Warns when the yield is above ``limit`` of the equilibrium yield or when
    one point moves A by more than ``spread``; the advice in the warning is to run at a higher flow only in the
    first case. Raises when the yield is not between zero and equilibrium, or when the feed has no CO2.
    """
    if not 0 < x <= 1:
        raise ValueError("the law has no path to methanol without CO2 in the feed: x must be in (0, 1]")
    (mass, low, high), top = mass_for_yield(law, measured + np.array([0.0, -1.0, 1.0]), x, h, phi, cox)
    if not 0 < measured < top[0]:
        raise ValueError(f"the yield must lie between 0 and the equilibrium yield of {top[0]:.1f} %")
    share = measured / top[0]
    if share > limit or max(high / mass - 1, 1 - low / mass) > spread:
        advice = "use a run at a higher flow" if share > limit else "use a feed with a larger yield, or several runs"
        warnings.warn(f"the yield is {share:.2f} of equilibrium and one point of yield changes A from "
                      f"{low:.3g} to {high:.3g}: {advice}", stacklevel=2)
    return {"A": mass, "theta": mass / 3.6, "share": share, "low": low, "high": high}


def predict(law, A, x, h=4.0, phi=0.5, cox=COX):  # codehealth: allow params -- operating point
    """Total methanol, methanol and ether yield (%) at 250 degrees C and 50 bar for A, 3.6 times the mass per flow (g h/mol).

    A is taken at the flow of the prediction: an A from a run at another flow is first multiplied by the flow of the
    run and divided by the new flow.
    """
    if np.min(x) <= 0:
        raise ValueError("the law has no path to methanol without CO2 in the feed")
    return yields(steady(law, x, h, phi, A, cox))


# ---- the studies of the page, each a function of one configuration ----------

MAP_H, MAP_X = np.array([1.0, 1.5, 2.0, 3.0, 4.0]), np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.6, 1.0])  # grid of the gain map
HE10 = lambda h: 0.9 / (1 + np.asarray(h, float))  # COx of a feed with a tenth of helium
BORDERS = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1)
SINGLES = ("K2", "K4", "k5", "Keqm1", "Keqm2")


@dataclass(frozen=True)
class Case:
    """What the studies vary: the two readings of K3, and the choices that break rows change."""

    root: Law
    printed: Law
    nasa: tuple
    vbf: dict = field(default_factory=lambda: VBF_TABLE2)
    bed: float = BED
    border: float = 0.01
    rival: tuple = ("K4",)  # constants refitted together with k6
    lsoda_K2: float = 1.0  # factor on K2 in the second route only
    action_K1: float = 1.0  # factor on Keqm1 in the mass action only
    companion_last: float = 1e9  # last step of the companion solve
    trace: float = 0.0  # CO2 in the CO2-free feed
    corner_size: float = 1.0  # half units moved at the rounding corners
    keq3_top: float = 25.0
    measured_shift: float = 0.0  # points added to the measured yields of Fig. 1


class Study:
    """The studies on the digitised figures; every method returns named numbers."""

    def __init__(self, case, data):
        self.c, self.data = case, data
        self.fig1, self.f345 = Fig1(data, border=case.border), Figs345(data)
        self.A = fit_mass(case.root, self.fig1)

    def documents(self):
        """Table 1 against Table 2 of Vanden Bussche and Froment."""
        a, b = arrhenius(TABLE1 | {"K3": self.c.root.table["K3"]}), arrhenius(self.c.vbf)
        change = {k: a[k] / b[k] for k in b}
        return {"doc_same_B": sum(TABLE1[k][1] == self.c.vbf[k][1] for k in b), "doc_K3_over_root": change["K3"],
                "doc_K3_under_root": b["K3"] ** 2 / a["K3"], "doc_k1": change["k1"]}

    def lines1(self):
        """Fig. 1: both readings with the mass fitted by least squares and by the largest miss."""
        out, every = {"A_root": self.A}, Fig1(self.data, border=0.0)
        self.Ap = out["A_printed"] = fit_mass(self.c.printed, self.fig1)
        for tag, law, A in (("root", self.c.root, self.A), ("printed", self.c.printed, self.Ap)):
            s, w = self.fig1.score(law, A), every.score(law, A)
            f = FreeFit(law, self.fig1, [])
            f.least_squares(A)
            out |= {f"f1_{k}_{tag}": s[k] for k in ("y_max", "y_rms", "o_max")}
            out |= {f"f1_every_{tag}": w["y_max"], f"f1_at_{tag}": s["x_at_max"], f"f1_minimax_{tag}": f.minimax()["y_max"]}
            out |= {f"factor_{tag}": mass_factor(A, self.c.bed), f"factor_dense_{tag}": mass_factor(A, 1.3 * self.c.bed),
                    f"factor_light_{tag}": mass_factor(A, 0.78 * self.c.bed)}
        return out

    def borders(self):
        """Fig. 1 again with other lower ends of the CO2 fraction, the mass refitted for each."""
        rows, best = [], []
        for b in BORDERS:
            f = Fig1(self.data, border=b)
            rows.append([f.score(law, fit_mass(law, f))["y_max"] for law in (self.c.root, self.c.printed)])
            fit = FreeFit(self.c.printed, f, [])
            fit.least_squares(fit_mass(self.c.printed, f))
            best.append(fit.minimax()["y_max"])  # the mass that makes the largest miss smallest
        v, best = np.array(rows), np.array(best)
        return {"border_table": np.c_[v, best], "border_root_worst": v[:, 0].max(), "border_printed_last": v[-1, 1],
                "border_printed_others": v[:-1, 1].min(), "border_best_from_005": best[BORDERS.index(0.05)], "border_best_up": best[[b >= 0.05 for b in BORDERS]].max(),
                "border_best_below_005": best[[b < 0.05 for b in BORDERS]].min()}

    def weights(self):
        """Fig. 1 again with the outlet fraction left out of the fit of the mass, and with three times its weight."""
        out = {}
        for tag, w in (("w0", 0.0), ("w3", 3.0)):
            f = Fig1(self.data, border=self.c.border).weigh_outlet(w)
            out |= {f"{tag}_{t}": f.score(law, fit_mass(law, f))["y_max"] for t, law in (("root", self.c.root), ("printed", self.c.printed))}
        return out

    def equilibria(self):
        """Fig. 1 with the NASA equilibrium constants, and with both constants free."""
        out = {}
        for tag, law in (("root", self.c.root), ("printed", self.c.printed)):
            other = replace(law, keq=self.c.nasa)
            A_nasa = fit_mass(other, self.fig1)
            out[f"nasa_{tag}"] = self.fig1.score(other, A_nasa)["y_max"]
            if tag == "root":  # the gain of the second catalyst with the other equilibrium constants, mass refitted
                g = gain(other, A_nasa, 0.1, [1.0, 4.0], cox=HE10([1.0, 4.0]))
                out |= {"he10_nasa_without_h1": g["without"][0], "he10_nasa_with_h1": g["with"][0],
                        "he10_nasa_points_h1": g["points"][0], "he10_nasa_points_h4": g["points"][1]}
            f = FreeFit(law, self.fig1, ["Keqm1", "Keqm2"])
            q = f.least_squares(fit_mass(law, self.fig1))
            out |= {f"free_{tag}": q["y_max"], f"free_{tag}_minimax": f.minimax()["y_max"],
                    f"free_K1_{tag}": q["factors"]["Keqm1"], f"free_K2_{tag}": q["factors"]["Keqm2"]}
        return out | {"nasa_least": min(out["nasa_root"], out["nasa_printed"])}

    def singles(self):
        """Fig. 1, the competing reading with one more constant refitted."""
        A, rows = fit_mass(self.c.printed, self.fig1), {}
        for name in SINGLES:
            f = FreeFit(self.c.printed, self.fig1, [name])
            q, m = f.least_squares(A), f.minimax()
            rows[name] = (q["factors"][name], q["y_max"], m["factors"][name], m["y_max"])
        return {"single_table": rows, "single_minimax": np.array([r[3] for r in rows.values()])}

    def _fours(self, law, A):
        """Largest miss of Figs. 3 to 5 with each of the four readings of k6."""
        return np.array([np.abs(self.f345.misses(with_k6(law, r), A)).max() for r in READINGS])

    def lines345(self):
        """Figs. 3 to 5 with the four readings of k6 for both readings of K3, no further constant changed."""
        own, Ap = self.f345.misses(self.c.root, self.A), fit_mass(self.c.printed, self.fig1)
        printed = self._fours(self.c.printed, Ap)
        return {"f345_root": np.abs(own).max(), "f345_series": self.f345.by_series(own), "f345_table_root": self._fours(self.c.root, self.A),
                "f345_table_printed": printed, "f345_printed_best": printed.min()}

    def joint(self):
        """Smallest largest miss over the yield lines of Figs. 1, 3, 4 and 5 together, one mass, from a CO2 fraction up.

        K3 under the root with the best of the four readings of k6, K3 as the root with the reading of the case.
        """
        fig1, starts = Fig1(self.data, border=0.05), {}
        cut = np.r_[fig1.x[: fig1.ny], self.f345.at["x"]]

        def size(law, la):  # size of the miss of every point, started from the states of the call before
            m, starts["fig1"] = fig1.misses(law, np.exp(la), starts.get("fig1"))
            return np.abs(np.r_[m[: fig1.ny], self.f345.misses(law, np.exp(la), True)])

        def smallest(law, borders):
            scan = np.log(np.geomspace(4.0, 25.0, 8))
            coarse, out = np.array([size(law, la) for la in scan]), []
            for border in borders:
                here = cut > border
                i = int(np.clip(coarse[:, here].max(axis=1).argmin(), 1, len(scan) - 2))
                out.append(minimize_scalar(lambda la, here=here: size(law, la)[here].max(), bounds=scan[[i - 1, i + 1]],
                                           method="bounded", options={"xatol": 1e-4}).fun)
            return out

        under = np.min([smallest(with_k6(self.c.printed, r), (0.05, 0.0999)) for r in READINGS], axis=0)
        return {"joint_printed_005": under[0], "joint_printed_010": under[1], "joint_root_005": smallest(self.c.root, (0.05,))[0]}

    def rival(self):
        """The competing reading with constants of the methanol catalyst refitted to Fig. 1, and with k6 refitted too."""
        f = FreeFit(self.c.printed, self.fig1, list(self.c.rival))
        q, out = f.least_squares(fit_mass(self.c.printed, self.fig1)), {}
        m, k4 = f.minimax(), self._fours(q["law"], q["A"])
        for tag, r in (("_lsq", q), ("", m)):
            self.f345.misses(r["law"].scaled(k6=5.0), r["A"])
            s = minimize_scalar(lambda v, r=r: np.abs(self.f345.misses(r["law"].scaled(k6=np.exp(v)), r["A"], True)).max(),
                                bounds=(0, 3), method="bounded", options={"xatol": 1e-4})
            out |= {f"rival_f345{tag}": s.fun, f"rival_f1{tag}": r["y_max"], f"rival_k6{tag}": float(np.exp(s.x)),
                    f"rival_K4{tag}": r["factors"].get("K4", 1.0), f"rival_A{tag}": r["A"]}
        g = gain(m["law"].scaled(k6=out["rival_k6"]), m["A"], 0.1, [1.0], cox=HE10([1.0]))
        return out | {"f345_table_K4": k4, "f345_K4_best": k4.min(), "rival_factor": mass_factor(m["A"], self.c.bed),
                      "he10_rival_without_h1": g["without"][0], "he10_rival_with_h1": g["with"][0]}

    def keq3(self):
        """Figs. 3 to 5 with other equilibrium constants of the dehydration."""
        v = [np.abs(self.f345.misses(replace(self.c.root, keq=(*self.c.root.keq[:2], k)), self.A)).max()
             for k in (8.0, 12.0, self.c.keq3_top)]
        return {"keq3_worst": max(v)}

    def corners(self):
        """The 32 rounding corners of the five constants of the methanol catalyst, mass refitted for each."""
        A, miss = [], []
        for i in range(32):
            t = dict(self.c.root.table)
            for j, (k, u) in enumerate(HALF_UNIT.items()):
                t[k] = (t[k][0] + (1 if i >> j & 1 else -1) * u * self.c.corner_size, t[k][1])
            q = FreeFit(replace(self.c.root, table=t), self.fig1, []).least_squares(self.A)
            A.append(q["A"])
            miss.append(q["y_max"])
        return {"corner_A_low": min(A), "corner_A_high": max(A), "corner_miss": max(miss)}

    def points(self):
        """The measured points: mass from the measured runs of Fig. 1, or from its lines."""
        m1, m345, out = Fig1(self.data, "marker"), Figs345(self.data, "marker"), {"points_n": len(Figs345(self.data, "marker").col)}
        for tag, law, k6 in (("root", self.c.root, None), ("printed", self.c.printed, "ether, mol/(g h)")):
            best = with_k6(law, k6) if k6 else law
            for src, fig in (("points", m1), ("lines", self.fig1)):
                A = fit_mass(law, fig)
                out |= {f"pt_{tag}_A_{src}": A, f"pt_{tag}_f1_{src}": m1.score(law, A)["y_rms"],
                        f"pt_{tag}_f345_{src}": rms(m345.misses(best, A))}
        return out

    def runs(self):
        """The mass from each measured run of Fig. 1 alone, and what it then predicts for Figs. 3 to 5."""
        d = self.data[(self.data.figure == 1) & (self.data.kind == "marker") & (self.data.series.str.replace("_on_frame", "") == "methanol_yield")]
        x, y, m345 = d.x.to_numpy(), d.y.to_numpy() + self.c.measured_shift, Figs345(self.data, "marker")
        n = x.size
        A, top = mass_for_yield(self.c.root, np.r_[y, y - 1, y + 1], np.tile(x, 3))
        A = A.reshape(3, n)
        err = np.array([(rms(v), np.abs(v).max()) for v in (m345.misses(self.c.root, a) for a in A[0])])
        t = np.c_[x, y, y / top[:n], A.T, err]
        i, j = np.abs(x - 0.1).argmin(), np.abs(x - 0.5).argmin()
        far = t[:, 2] <= LIMIT
        # one point of yield moves A by at most SPREAD, either way
        well = (t[:, 3] > 0) & (t[:, 5] <= (1 + SPREAD) * t[:, 3]) & (t[:, 4] >= (1 - SPREAD) * t[:, 3])
        return {"run_far_n": int(far.sum()), "run_both_n": int((far & well).sum()), "run_share_most": t[:, 2].max(), "run_table": t, "run_share_least": t[:, 2].min(), "run_A_least": A[0].min(), "run_A_most": A[0].max(),
                "run_i": i, "run_j": j, "run_near_A": A[0, i], "run_far_A": A[0, j], "run_near_worst": err[i, 1], "run_far_worst": err[j, 1]}

    def sensitivity(self):
        """Mass from a yield one point low or high, over the true mass."""
        at = np.array([(0.1, 4, 1), (0.3, 4, 1), (0.1, 2, 1), (0.1, 4, 7), (0.5, 4, 7), (0.1, 2, 7), (1.0, 4, 7)], float)
        x, h, flow = at.T
        y = total(self.c.root, x, h, 0.0, self.A / flow)
        lo, top = mass_for_yield(self.c.root, y - 1, x, h)
        hi, _ = mass_for_yield(self.c.root, y + 1, x, h)
        t = np.c_[at, y, y / top, lo * flow / self.A, hi * flow / self.A]
        return {"sens_table": t, "sens_low": t[0, 5], "sens_high": t[0, 6], "sens_low_7": t[3, 5], "sens_high_7": t[3, 6]}

    def gains(self):
        """What the second catalyst gives at the mass of the fit."""
        law, A = self.c.root, self.A
        he, lean = gain(law, A, 0.1, [1.0, 2.0, 4.0], cox=HE10([1.0, 2.0, 4.0])), gain(law, A, 0.1, [1.0, 4.0])
        low = gain(law, A, [0.005, 0.024])["ratio"]
        three = np.exp(one_root(lambda lx: gain(law, A, np.exp(lx))["ratio"] - 3, np.log(5e-4), np.log(0.05)))[0] \
            if gain(law, A, 5e-4)["ratio"][0] > 3 else 1.0
        load = predict(law, A, 0.1, phi=np.array([0.5, 1.0, 2.0]))
        ghsv = total(law, 0.1, phi=0.5, A=3.6 * self.c.bed * 1000 / GHSV * V_STP)[0]
        out = {f"he10_{k}_h{h}": he[k][i] for i, h in enumerate((1, 2, 4)) for k in ("without", "with", "points", "ratio")}
        cox = HE10([1.0, 2.0, 4.0])  # the same mass per mole of carbon oxides as in the paper's feeds, not per mole of feed
        per = gain(law, A * cox / COX, 0.1, [1.0, 2.0, 4.0], cox=cox)
        out |= {f"he10_cox_{k}_h{h}": per[k][i] for i, h in enumerate((1, 2, 4)) for k in ("without", "with", "points")}
        X, H = np.meshgrid(MAP_X, MAP_H)
        D = gain(law, A, X.ravel(), H.ravel(), cox=HE10(H.ravel()))["points"].reshape(X.shape)
        d, col = np.diff(D, axis=0), lambda v: int(np.flatnonzero(MAP_X == v)[0])
        out |= {"map_falls_x01_06": int(np.sum(d[:, col(0.1): col(0.6) + 1] < -1e-3)), "map_x005_first_step": d[0, col(0.05)],
                "map_x005_falls_after": int(np.sum(d[1:, col(0.05)] < -1e-3)), "map_x002_h_at_max": MAP_H[D[:, col(0.02)].argmax()],
                "map_co2only_max": D[:, col(1.0)].max(), "map_co2only_rises": int(np.sum(d[:, col(1.0)] > 1e-3))}
        out |= {f"lean_{k}_h{h}": lean[k][i] for i, h in enumerate((1, 4)) for k in ("without", "with", "ratio")}
        return out | {"ratio_x005": low[0], "ratio_x024": low[1], "x_ratio_3": three, "load_first": load[0, 0], "load_last": load[2, 0],
                      "load_step": load[2, 0] - load[1, 0], "load_ether_first": load[0, 2], "load_ether_last": load[2, 2], "ghsv_total": ghsv}

    def approach(self):
        """Gain against the approach of the methanol catalyst to its equilibrium: between feeds, and within one feed."""
        q = gain_at_approach(self.c.root, [0.6, 0.1, 0.1, 0.02], [4, 4, 1, 1])
        m = np.geomspace(1, 2000, 16)
        one = gain(self.c.root, m, 0.1)
        scan = np.linspace(0, np.log(2000.0), 120)  # a scan of the whole range, then a bounded search around its maximum
        top = int(gain(self.c.root, np.exp(scan), 0.02)["points"].argmax())
        if 0 < top < scan.size - 1:
            s = minimize_scalar(lambda la: -gain(self.c.root, np.exp(la), 0.02)["points"][0], bounds=scan[[top - 1, top + 1]], method="bounded", options={"xatol": 1e-8})
            peak, top_gain = gain(self.c.root, np.exp(s.x), 0.02), -s.fun
        else:  # the maximum lies at or beyond an end of the range: no interior maximum to report
            peak, top_gain = {"without": np.array([np.nan])}, np.nan
        out = {"ap_table": q, "ap_ratio_spread": q["ratio"].max() / q["ratio"].min(), "ap_points": one["points"], "ap_share": one["without"] / q["equilibrium"][1],
               "ap_steps_up": int(np.sum(np.diff(one["points"]) > 1e-3)), "ap_dry_max": top_gain, "ap_dry_share": peak["without"][0] / equilibrium_yield(0.02, keq=self.c.root.keq)}
        return out | {f"ap_{k}_{i}": q[k][i] for i in range(4) for k in ("ratio", "points")}

    def fig2(self):
        """Fig. 2 (no CO2, both catalysts, several flows): the law above the measured totals, with the fitted mass and with 0.7 of it."""
        d = self.data[(self.data.figure == 2) & (self.data.series == "combined_total_yield")]
        mass = self.A * GHSV / d.x.to_numpy()
        free = lambda scale: 100 * steady_co2_free(self.c.root, A=scale * mass)[:, 0] - d.y.to_numpy()
        e, e7 = free(1.0), free(CHOSEN_SCALE)
        return {"fig2_n": len(d), "fig2_excess_max": e.max(), "fig2_excess_min": e.min(), "fig2_gap_scaled": np.abs(e7).max()}

    def routes(self):
        """The states of the page by a second integrator, by a tighter tolerance and by mass action."""
        law, A = self.c.root, self.A
        at = np.array([(0.1, 4, 0, A), (0.1, 4, 0.5, A), (0.02, 1, 0.5, A), (0.6, 4, 2.0, A), (1.0, 4, 0, A / 7), (0.3, 2, 1.0, A / 7)])
        z = steady(law, *at.T)
        two = np.array([rest_lsoda(law.scaled(K2=self.c.lsoda_K2), *a) for a in at])
        tight = steady(law, *at.T, tol=1e-11, last=self.c.companion_last)
        x, h = np.array([0.02, 0.1, 0.1, 0.6, 1.0]), np.array([1.0, 1, 4, 4, 4])
        keq = (law.keq[0] * self.c.action_K1, law.keq[1])
        far = total(law, x, h, 0.0, 1e9)
        action = np.array([equilibrium_yield(a, b, keq=keq) for a, b in zip(x, h)])
        run = 100 * rest_lsoda(law, 0.3, 3.0, 0.0, A / 7)[0]
        back = mass_for_yield(self.c.root.scaled(K2=self.c.lsoda_K2), run, 0.3, 3.0)[0][0] / (A / 7) - 1
        return {"route_gap": np.abs(z - two).max(), "route_tol": np.abs(z - tight).max(), "route_action": np.abs(far - action).max(), "route_back": abs(back)}

    def balances(self):
        """Element balances of the solved feeds, and the rates in a feed without CO2 over the methanol catalyst."""
        law, x = self.c.root, np.array([0.02, 0.1, 0.6, 1.0])
        z = steady(law, x, phi=0.5, A=self.A)
        n0 = feed(x)
        n = n0 + COX * z @ law.nu
        gap = max(np.abs((n - n0) @ v).max() for v in ATOMS.values())
        r = rates(feed(self.c.trace), law)
        return {"balance_gap": gap, "co2_free_rate": float(np.abs(r).max())}

"""Oven test of a lithium-ion cell after Hatchard et al. (2001) (page J3.19).

Radial conduction with three exothermic reactions of immobile reactants and heat exchange with an oven. The resolved cell
is a pymrm finite-volume model marched in time by scipy BDF with the pymrm Jacobian. The uniform cell (scipy odeint, LSODA) and an
orthogonal collocation in the squared radius are separate codes and serve as its limit and as its reference. SI units
inside, with masses in g and heats in J/g as printed; oven temperatures and peaks in degC. No plotting, no data loading.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import exp, log, log1p, pi, sqrt

import numpy as np
import scipy.sparse as sps
from numpy.polynomial.legendre import leggauss
from pymrm import NumJac, compute_boundary_values, construct_div, construct_grad
from pymrm.checks import check_jacobian, find_roots, observed_orders
from scipy.integrate import odeint, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from scipy.special import j0, j1

KB = 8.617333262e-5       # Boltzmann constant, eV/K
SIGMA = 5.670374419e-8    # Stefan-Boltzmann constant, W/(m2 K4)
RGAS = 8.314462618        # gas constant, J/(mol K)
K0 = 273.15               # K at 0 degC
D2 = 0.1                  # K; step of the second difference that locates the steepest point
CAN = (7917.0, 460.0)     # density kg/m3 and specific heat J/(kg K) of the can (Table I)
BI_MAX = 0.2              # largest Biot number for which `closed_shift` was compared with the resolved cell


@dataclass(frozen=True)
class Cell:
    """A cell in an oven; the defaults are Table I and p. A760 of Hatchard et al. (2001), 18650 cell.

    The heats `H1` (SEI decomposition), `H2` (intercalated lithium) and `H3` (cathode) switch a reaction off when set to
    zero: the reactions act on each other through the temperature only.
    """

    A1: float = 1e17 / 60       # 1/s, SEI
    A2: float = 1.5e15 / 60     # 1/s, intercalated lithium
    A3: float = 4e13 / 60       # 1/s, cathode
    E1: float = 1.4             # eV
    E2: float = 1.4             # eV
    E3: float = 1.27            # eV
    H1: float = 257.0           # J per g carbon and unit of x_f
    H2: float = 1714.0          # J per g carbon and unit of x_i
    H3: float = 314.0           # J per g LiCoO2
    xf0: float = 0.15
    xi0: float = 0.75
    z0: float = 0.033           # start value of z and constant of the exponential
    a0: float = 0.04
    mc: float = 6.0             # g carbon
    mp: float = 12.0            # g LiCoO2
    R: float = 0.009            # m; radius, or half the thickness of a prismatic cell
    L: float = 0.065            # m
    W: float | None = None      # m; width of a prismatic cell, None is a cylinder
    rho: float = 2580.0         # kg/m3
    C: float = 830.0            # J/(kg K)
    k: float = 3.4              # W/(m K)
    hc: float = 7.17            # W/(m2 K), convection and conduction
    eps: float = 0.80           # emissivity
    fh: float = 1.0             # factor on the whole heat transfer coefficient
    T0: float = 28.0 + K0       # K
    t4: bool = False            # radiation as T_W^4 - T^4 instead of the printed linear form
    ends: bool = False          # heat exchange through the two end faces of the cylinder as well
    t_end: float = 36000.0      # s; horizon of an oven run (600 min); a much larger cell needs more
    inner: bool = False         # uniform cell only: conduction as a resistance R/(4 k) in series with 1/h

    @property
    def volume(self):
        """Volume in m3."""
        return pi * self.R**2 * self.L if self.W is None else 2 * self.R * self.L * self.W

    @property
    def area(self):
        """Heat exchange area in m2 (side of the cylinder, or the two large faces)."""
        if self.W is not None:
            return 2 * self.L * self.W
        return 2 * pi * self.R * self.L + (2 * pi * self.R**2 if self.ends else 0.0)

    @property
    def rhoc(self):
        """Heat capacity per volume, J/(m3 K)."""
        return self.rho * self.C

    def h(self, TwK):
        """Heat transfer coefficient h_c + 4 eps sigma T_W^3 (p. A760), W/(m2 K)."""
        return self.fh * (self.hc + 4 * self.eps * SIGMA * TwK**3)

    def biot(self, TwC):
        """Biot number h (volume/area)/k of p. A758 at the oven temperature `TwC`; end faces not counted."""
        return self.h(TwC + K0) * self.R / (2 if self.W is None else 1) / self.k


KIM = dict(A3=6.667e13, E3=1.396e5 / RGAS * KB)          # cathode constants of Kim et al. (2007), Table 1
HIGH_AREA = dict(H1=5 * 257.0, xf0=0.25)                 # high surface area carbon, p. A761
TABLE2 = {0.90: (6.0, 12.0), 1.00: (7.4, 14.8), 1.10: (9.0, 18.0), 1.20: (10.7, 21.3), 1.25: (11.6, 23.1), 1.30: (12.5, 25.0)}
THIN = dict(R=0.0018, L=0.062, W=0.035, rho=1700.0, mc=1.7, mp=4.1)    # prismatic cells of Table I
THICK = dict(R=0.0075, L=0.062, W=0.035, rho=1700.0, mc=7.2, mp=17.0)
VARIANTS = {"standard": {}, "thin prismatic": THIN, "thick prismatic": THICK, "A3 divided by 5": dict(A3=4e13 / 300),
            "A3 times 10": dict(A3=4e14 / 60), "high-area carbon": HIGH_AREA}


def of_radius(r_cm, **kw):
    """Cell of radius `r_cm` with the electrode masses of Table II (grams per cell, which do not follow the size)."""
    if round(r_cm, 2) not in TABLE2:
        raise ValueError(f"radius {r_cm} cm is not in Table II {sorted(TABLE2)}: the electrode masses mc and mp are grams per cell "
                         "and must be scaled with the volume for another size")
    mc, mp = TABLE2[round(r_cm, 2)]
    return Cell(R=r_cm / 100, mc=mc, mp=mp, **kw)


@dataclass(frozen=True)
class Peak:
    """Highest temperature of a run: `T` in degC at `t` in min, all maxima, and the state at the peak."""

    T: float
    t: float
    maxima: tuple = ()
    state: object = None
    sol: object = None


def _peak(times, temps, states, sol, last, first=False):
    """Pick the highest (or the first) of the maxima; `last` is the temperature at the horizon, or the highest stored one."""
    if len(temps) == 0 or (not first and last > max(temps) + 1e-3):
        raise RuntimeError("the cell is hottest at the end of the run: extend the horizon `t_end`")
    i = 0 if first else int(np.argmax(temps))
    return Peak(float(temps[i]) - K0, float(times[i]) / 60, tuple((float(a) / 60, float(b) - K0) for a, b in zip(times, temps)),
                states[i], sol)


# ----------------------------------------------------------------------------------------------- uniform cell

def uniform(cell, TwC, rtol=1e-9, first=False):
    """Oven test of a cell with one temperature (LSODA through `scipy.integrate.odeint`).

    The states are stored every 10 s; a maximum is where dT/dt changes sign, refined by integrating again from the
    stored state before it.

    Parameters
    ----------
    cell : Cell
    TwC : float
        Oven temperature, degC.
    first : bool
        Return the first maximum instead of the highest.

    Returns
    -------
    Peak
        States are (T, x_f, x_i, alpha); z follows from x_i. `sol` holds the times (s) and the states on (4, times).
    """
    c, Tw = cell, TwC + K0
    mC, h = c.rhoc * c.volume, c.h(Tw)
    if c.inner:
        if c.t4 or c.W is not None:
            raise ValueError("the series resistance is derived for a cylinder with linear heat exchange")
        h = 1 / (1 / h + c.R / (4 * c.k))
    e1, e2, e3 = c.E1 / KB, c.E2 / KB, c.E3 / KB
    q1, q2, q3 = c.mc * c.H1 / mC, c.mc * c.H2 / mC, c.mp * c.H3 / mC
    A = c.area / mC

    def rhs(t, y, exp=exp):
        T, xf, xi, a = y
        r1 = c.A1 * xf * exp(-e1 / T)
        r2 = c.A2 * xi * exp(-(c.z0 + c.xi0 - xi) / c.z0 - e2 / T)
        r3 = c.A3 * a * (1 - a) * exp(-e3 / T)
        flux = c.fh * (c.hc * (Tw - T) + c.eps * SIGMA * (Tw**4 - T**4)) if c.t4 else h * (Tw - T)
        return (A * flux + q1 * r1 + q2 * r2 + q3 * r3, -r1, -r2, r3)

    def march(y, t):
        out, info = odeint(lambda t, y: rhs(t, y.tolist()), y, t, tfirst=True, rtol=rtol, atol=[1e-7, 1e-12, 1e-12, 1e-12],
                           full_output=True, mxstep=20000)
        if info["message"] != "Integration successful.":
            raise RuntimeError(f"uniform cell: {info['message']}")
        return out

    t = np.arange(0.0, c.t_end + 5.0, 10.0)
    y = march([c.T0, c.xf0, c.xi0, c.a0], t)
    g = rhs(t, y.T, np.exp)[0]
    times, states = [], []
    for i in np.flatnonzero((g[:-1] > 0) & (g[1:] <= 0)):
        s = np.linspace(0.0, 10.0, 11)
        v = rhs(s, march(y[i], s).T, np.exp)[0]
        turn = np.flatnonzero((v[:-1] > 0) & (v[1:] <= 0))
        if len(turn) == 0:                                    # round-off of a cell at rest with the oven, not a maximum
            continue
        j = int(turn[0])
        dt = s[j] + v[j] / (v[j] - v[j + 1])                  # dT/dt is linear within 1 s
        times.append(t[i] + dt)
        states.append(march(y[i], [0.0, dt])[-1])
    return _peak(times, [q[0] for q in states], states, (t, y.T), y[:, 0].max(), first)


# ------------------------------------------------------------------------------------ resolved cell, pymrm

class Resolved:
    """Oven test with a radial temperature profile: pymrm finite volumes, fields (T, x_f, x_i, z, alpha) on (n, 5).

    Parameters
    ----------
    cell : Cell
    ovens : float or sequence of float
        Oven temperature, degC. Several ovens are independent cells marched with common time steps, which saves
        overhead where a second difference in the oven temperature is wanted.
    n : int
        Number of finite volumes of equal width.
    wall : {"face", "cell"}
        Temperature in the wall flux: the surface (a Robin condition), or the outer volume itself, as in Eq. 2 of the paper.
    can : {None, "conserved", "whole"}
        None, or half of the volume of the outer ring is can. "conserved" keeps the electrode masses of Table I;
        "whole" applies the heat density of the jelly roll to the whole outer ring.
    """

    def __init__(self, cell, ovens, n=10, wall="face", can=None):
        if cell.t4 or cell.inner:
            raise ValueError("the resolved cell has the printed linear radiation law and resolves its own conduction")
        if wall not in ("face", "cell") or can not in (None, "conserved", "whole"):
            raise ValueError(f"unknown wall {wall!r} or can {can!r}")
        self.cell, self.n = cell, n
        self.ovens = tuple(np.atleast_1d(ovens).astype(float))
        c, m = cell, len(self.ovens)
        self.rf = np.linspace(0, c.R, n + 1)
        self.rc = 0.5 * (self.rf[1:] + self.rf[:-1])
        nu = 1 if c.W is None else 0                          # cylinder, or the half slab of a prismatic cell
        vol = self.vol = np.diff(self.rf**(nu + 1)) / c.R**(nu + 1)      # volume fractions
        cap, heat = np.full(n, c.rhoc), np.ones(n)            # J/(m3 K); electrode content relative to the mean
        if can is not None:
            half = vol[-1] / 2
            cap[-1] = 0.5 * c.rhoc + 0.5 * CAN[0] * CAN[1]
            heat = heat / (1 - half)
            if can == "conserved":
                heat[-1] *= 0.5
        first = np.diag([1.0, 0.0, 0.0, 0.0, 0.0])            # T is field 0 of 5, the only one that conducts
        div = construct_div((n, 1), self.rf, nu=nu, axis=0)
        A, b, self.read = [], [], []
        for TwC in self.ovens:
            Tw, hw = TwC + K0, c.h(TwC + K0)
            h = hw if wall == "face" else 0.0
            # centre: dT/dr = 0;   surface, n outward: k dT/dr + h T = h T_W  (h = 0 when the outer volume carries the flux)
            bc = ({"a": 1, "b": 0, "d": 0}, {"a": c.k, "b": h, "d": h * Tw})
            grad, grad_bc = construct_grad((n, 1), self.rf, self.rc, bc, axis=0)
            loss = np.zeros(n)                                # W/(m3 K), exchange with the oven not at the outer face
            if wall == "cell":
                loss[-1] += hw * (nu + 1) / c.R / vol[-1]
            if c.ends:
                loss += 2 * hw / c.L
            scale = sps.diags_array(1 / cap, format="csc")
            A.append(sps.kron(scale @ (c.k * (div @ grad) - sps.diags_array(loss, format="csc")), first, format="csc"))
            b.append(np.kron((c.k * np.asarray((div @ grad_bc).todense()).ravel() + loss * Tw) / cap, first[0]))
            self.read.append({w: self._reader(w, bc) for w in ("surface", "axis", "mean")})
        self.A, self.b = sps.block_diag(A, format="csc"), np.concatenate(b)
        self.qc = np.tile(c.mc / c.volume * heat / cap, m)    # K per (J/g)
        self.qp = np.tile(c.mp / c.volume * heat / cap, m)
        self.shape = (m * n, 5)
        self.numjac = NumJac(self.shape)

    def _reader(self, where, bc):
        """Weights and constant of a temperature that is affine in the cell values."""
        if where == "mean":
            return self.vol, 0.0
        item = 2 if where == "surface" else 0                 # (value, gradient) at the centre, then at the surface

        def value(T):
            return compute_boundary_values(T[:, None], self.rf, self.rc, bc, axis=0)[item].item()
        zero = value(np.zeros(self.n))
        return np.array([value(e) - zero for e in np.eye(self.n)]), zero

    def rates(self, y):
        """Rates of Eqs. 5 to 9 in 1/s for fields on (..., 5)."""
        c, b = self.cell, 1 / (KB * y[..., 0])
        return (c.A1 * y[..., 1] * np.exp(-c.E1 * b), c.A2 * y[..., 2] * np.exp(-y[..., 3] / c.z0 - c.E2 * b),
                c.A3 * y[..., 4] * (1 - y[..., 4]) * np.exp(-c.E3 * b))

    def source(self, y):
        """Pointwise source of all five fields."""
        c, out = self.cell, np.empty_like(y)
        r1, r2, r3 = self.rates(y)
        out[..., 0] = self.qc * (c.H1 * r1 + c.H2 * r2) + self.qp * c.H3 * r3
        out[..., 1], out[..., 2], out[..., 3], out[..., 4] = -r1, -r2, r2, r3
        return out

    def rhs(self, t, y):
        """Time derivative of the flat state."""
        return self.A @ y + self.b + self.source(y.reshape(self.shape)).ravel()

    def jac(self, t, y):
        """Jacobian: the constant conduction matrix plus the pointwise source by NumJac."""
        return self.A + self.numjac(self.source, y.reshape(self.shape))[1]

    def temperature(self, state, i=0):
        """Cell temperatures (K) of oven `i` in the flat state."""
        return state[5 * self.n * i:5 * self.n * (i + 1):5]

    def march(self, rtol=1e-9, probe="surface", dense=False):
        """scipy BDF over the horizon with one event per oven: a maximum of the probed temperature."""
        last = [None, None]                                   # the rate of the state that all events look at

        def rate(t, y):
            if last[0] is not y:
                last[:] = y, self.rhs(t, y)
            return last[1]

        def top(i):
            w = self.read[i][probe][0]

            def event(t, y):
                return w @ self.temperature(rate(t, y), i)
            event.direction = -1
            return event
        c = self.cell
        s = solve_ivp(self.rhs, (0, c.t_end), np.tile([c.T0, c.xf0, c.xi0, c.z0, c.a0], self.shape[0]), method="BDF",
                      jac=self.jac, rtol=rtol, atol=np.tile([1e-6] + [1e-11] * 4, self.shape[0]),
                      events=[top(i) for i in range(len(self.ovens))], dense_output=dense)
        if s.status != 0:
            raise RuntimeError(f"resolved cell: {s.message}")
        return s

    def run(self, rtol=1e-9, probe="surface", first=False, dense=False):
        """Peak over the horizon (highest or first maximum of the probed temperature); a list when there are several ovens."""
        s, out = self.march(rtol, probe, dense), []
        for i in range(len(self.ovens)):
            w, w0 = self.read[i][probe]
            ys = s.y_events[i]
            out.append(_peak(s.t_events[i], [w @ self.temperature(y, i) + w0 for y in ys], ys, s,
                             w @ self.temperature(s.y[:, -1], i) + w0, first))
        return out[0] if len(out) == 1 else out

    def value(self, state, probe="surface", i=0):
        """Probed temperature of a state, degC."""
        w, w0 = self.read[i][probe]
        return float(w @ self.temperature(state, i) + w0) - K0

    def spread(self, state):
        """Axis minus surface temperature, K."""
        return self.value(state, "axis") - self.value(state, "surface")

    def check(self):
        """pymrm's Jacobian check at a hot, half-reacted state."""
        y = np.tile([450.0, 0.01, 0.65, 0.13, 0.3], self.shape[0])
        return check_jacobian(lambda q: (self.rhs(0, q.ravel()), self.jac(0, q.ravel())), y)


def collocation(cell, TwC, n=9, rtol=1e-11, react=True):
    """Peak at the surface of the resolved cylinder by orthogonal collocation in s = (r/R)^2 (no pymrm)."""
    c, Tw = cell, TwC + K0
    x, _ = leggauss(n)
    s = np.append((x + 1) / 2, 1.0)
    w = np.array([1 / np.prod(s[j] - np.delete(s, j)) for j in range(n + 1)])
    D = (w[None, :] / w[:, None]) / (s[:, None] - s[None, :] + np.eye(n + 1))
    np.fill_diagonal(D, 0)
    np.fill_diagonal(D, -D.sum(1))
    lap = 4 * (s[:-1, None] * (D @ D)[:-1] + D[:-1]) * c.k / (c.rhoc * c.R**2)
    h, g = c.h(Tw), 2 * c.k / c.R
    den = h + g * D[-1, -1]
    # surface temperature from the flux balance  g (D T)_wall = h (T_W - T_wall)
    wall_w, wall_0 = -g * D[-1, :-1] / den, h * Tw / den
    A, b = lap[:, :-1] + np.outer(lap[:, -1], wall_w), lap[:, -1] * wall_0
    qc, qp = c.mc / c.volume / c.rhoc, c.mp / c.volume / c.rhoc

    def rhs(t, y):
        T, xf, xi, a = y.reshape(4, n)
        r1 = c.A1 * xf * np.exp(-c.E1 / (KB * T))
        r2 = c.A2 * xi * np.exp(-(c.z0 + c.xi0 - xi) / c.z0 - c.E2 / (KB * T))
        r3 = c.A3 * a * (1 - a) * np.exp(-c.E3 / (KB * T))
        return np.concatenate([A @ T + b + qc * (c.H1 * r1 + c.H2 * r2) + qp * c.H3 * r3, -r1, -r2, r3])

    def top(t, y):
        return wall_w @ rhs(t, y)[:n]

    top.direction = -1
    s_ = solve_ivp(rhs, (0, c.t_end), np.repeat([c.T0, c.xf0, c.xi0, c.a0], n), method="LSODA", rtol=rtol,
                   atol=np.repeat([1e-7, 1e-12, 1e-12, 1e-12], n), events=top)
    ys = s_.y_events[0]
    return _peak(s_.t_events[0], [wall_w @ y[:n] + wall_0 for y in ys], ys, s_, wall_w @ s_.y[:n, -1] + wall_0)


# --------------------------------------------------------------------------------- critical oven temperature

@lru_cache(maxsize=None)
def _peak_T(cell, route, TwC, probe, n, wall, can):
    """One oven run, computed once per process."""
    if route == "uniform":
        return uniform(cell, TwC).T
    return Resolved(cell, TwC, n, wall, can).run(probe=probe).T


@dataclass(frozen=True)
class peak_of:      # noqa: N801 -- used as a function of the oven temperature
    """Peak (degC) as a function of the oven temperature (degC) by the "uniform" or the "resolved" route."""

    cell: Cell
    route: str = "uniform"
    probe: str = "surface"
    n: int = 10
    wall: str = "face"
    can: str | None = None

    def __call__(self, TwC):
        return _peak_T(self.cell, self.route, float(TwC), self.probe, self.n, self.wall, self.can)


def one_root(f, lo, hi, n_scan, xtol, what):
    """The single sign change of `f` on [lo, hi], or an error."""
    r = find_roots(f, lo, hi, n_scan=n_scan, xtol=xtol)
    if len(r["roots"]) != 1 or len(r["failed"]):
        raise ValueError(f"{what}: {len(r['roots'])} sign changes between {lo:g} and {hi:g} ({r['message']})")
    return r["roots"][0]


_TRIPLES = {}


def triples(F, *xs):
    """Peaks at the ovens x - D2, x and x + D2 for each x; the resolved cell runs all missing ones as one system."""
    new = [x for x in xs if (F, x) not in _TRIPLES]
    ovens = [x + d for x in new for d in (-D2, 0.0, D2)]
    if new and F.route == "uniform":
        peaks = [F(q) for q in ovens]
    elif new:
        peaks = [p.T for p in Resolved(F.cell, ovens, F.n, F.wall, F.can).run(probe=F.probe)]
    for i, x in enumerate(new):
        _TRIPLES[F, x] = tuple(peaks[3 * i:3 * i + 3])
    return [_TRIPLES[F, x] for x in xs]


def second_difference(F, x):
    """Second difference of the peak in the oven temperature, step `D2`."""
    lo, mid, hi = triples(F, float(x))[0]
    return hi - 2 * mid + lo


def slope(F, x):
    """Rise of the peak per K of oven temperature."""
    lo, _, hi = triples(F, float(x))[0]
    return (hi - lo) / (2 * D2)


def steepest(F, near, half, n_scan, xtol):
    """Oven temperature at which the peak rises fastest: the zero of its second difference within `near` +- `half`."""
    triples(F, *map(float, np.linspace(near - half, near + half, n_scan)))       # the scan of `one_root`, in one go
    r = one_root(lambda x: second_difference(F, x), near - half, near + half, n_scan, xtol, "steepest point")
    if slope(F, r) < 2:
        raise ValueError("the peak hardly depends on the oven temperature here: no steepest point")
    return r


def steepest_relative(cell, near=150.4):
    """Oven temperature (degC) at which the relative change of the temperature rise, d ln(peak - oven) / d oven, is largest.

    Zero of the second difference of ln(peak - oven), step `D2`; `D2.3` normalises its sensitivity in this way.
    """
    F, mid = peak_of(cell), coarse(cell, near)

    def g(x):
        lo, m, hi = triples(F, float(x))[0]
        return log(hi - x - D2) - 2 * log(m - x) + log(lo - x + D2)

    return one_root(g, mid - 3.0, mid + 1.0, 8, 1e-5, "relative steepest point")


def overshoot(F, dT, lo, hi, n_scan=5, xtol=1e-6):
    """Oven temperature at which the peak exceeds the oven by `dT` K; one crossing must lie between `lo` and `hi`."""
    return one_root(lambda x: F(x) - x - dT, lo, hi, n_scan, xtol, f"overshoot {dT} K")


DEFS = ("steepest", 20, 30, 50)


@lru_cache(maxsize=None)
def coarse(cell, near):
    """Middle of the 1 K step of oven temperature with the largest rise of the uniform cell's peak.

    The scan covers `near` +- 3 K and moves on while the largest rise is at its end.
    """
    F, near = peak_of(cell), round(near)
    for _ in range(12):
        x = np.arange(-3.0, 4.0) + near
        i = int(np.argmax(np.diff([F(q) for q in x])))
        if 0 < i < len(x) - 2:
            return x[i] + 0.5
        near += 4 if i else -4
    raise ValueError("no steepest rise found: give a better guess `near`")


@lru_cache(maxsize=None)
def critical(cell, d="steepest", near=150.4):
    """Critical oven temperature of the uniform cell (degC) under definition `d`: "steepest", or an overshoot in K.

    `near` is a guess in degC. The steepest point is refined within 1 K of the coarse one; an overshoot crossing is
    searched within 6 K of it.
    """
    F, mid = peak_of(cell), coarse(cell, near)
    return steepest(F, mid, 1.0, 5, 1e-5) if d == "steepest" else overshoot(F, d, mid - 6, mid + 6)


@lru_cache(maxsize=None)
def critical_resolved(cell, d="steepest", near=150.4, n=10, probe="surface", wall="face", can=None):
    """The same for the resolved cell, searched below the value of the uniform cell of the same content."""
    F = peak_of(cell, "resolved", probe, n, wall, can)
    guess = critical(ring_content(cell, n, can), d, near)
    width = 0.3 + 1.6 * cell.biot(guess) * 7                  # K; twice the closed estimate with a margin
    if d == "steepest":
        return steepest(F, guess - width / 2 + 0.1, width / 2 + 0.1, 2, 1e-4)
    return overshoot(F, d, guess - width, guess + 0.1, 2, 1e-5)


def shift(cell, d="steepest", near=150.4, **opt):
    """Critical oven temperature of the uniform cell minus that of the resolved cell of the same content, K."""
    return critical(ring_content(cell, opt.get("n", 10), opt.get("can")), d, near) - critical_resolved(cell, d, near, **opt)


def h_sensitivity(cell, near=150.4, step=0.10):
    """Critical oven temperatures at h (1 -+ step) and d Tc/d ln h (K)."""
    lo, hi = (critical(replace(cell, fh=cell.fh * f), "steepest", near) for f in (1 - step, 1 + step))
    return lo, hi, (hi - lo) / log((1 + step) / (1 - step))


def closed_shift(cell, TwC, lam, share=None):
    """Closed estimate of how much a uniform temperature raises the critical oven temperature, K.

    A uniform heat source makes the mean temperature exceed the surface by q R^2/(8 k) in a cylinder and q R^2/(3 k) in a
    slab (a prismatic cell, R half the thickness), so 1/h_eff = 1/h + R/(4 k) or 1/h + R/(3 k) and the shift is
    `lam` ln(1 + Bi `share`) with Bi = h (V/A)/k and `share` = 1/2 for the cylinder and 1/3 for the slab. `lam` = d Tc/d ln h
    comes from two runs of the uniform cell.
    """
    if not lam > 0:
        raise ValueError("lam = d Tc/d ln h must be positive")
    Bi = cell.biot(TwC)
    if not 0 < Bi <= BI_MAX:
        raise ValueError(f"Bi = {Bi:.3g} is outside 0 to {BI_MAX}, where the estimate was compared with the resolved cell")
    return lam * log1p((share if share is not None else (0.5 if cell.W is None else 1 / 3)) * Bi)


def conductivity_for(target, bracket, probe="surface", n=40):
    """Conductivity at which the resolved cell has its steepest point at the oven temperature `target`."""
    def g(k):
        F = peak_of(Cell(k=k), "resolved", probe=probe, n=n)
        return second_difference(F, target)
    return one_root(g, *bracket, 2, 1e-5, "conductivity")


def cathode_factor(TwC, near):
    """Factor on the cathode frequency factor that puts the steepest point of the uniform cell at `TwC`."""
    A3 = Cell().A3
    return one_root(lambda f: second_difference(peak_of(Cell(A3=A3 * f)), TwC), 0.93 * near, 1.07 * near, 4, 1e-7, "cathode factor")


# ------------------------------------------------------------------------------------------ rings and a can

def ring_content(cell, n, can):
    """Uniform cell with the same heat capacity and electrode content as `n` rings with (or without) a can."""
    if can is None:
        return cell
    half = (1 - (1 - 1 / n)**2) / 2
    C = cell.C * (1 - half) + half * CAN[0] * CAN[1] / cell.rho
    f = 1.0 if can == "conserved" else 1 / (1 - half)
    return replace(cell, C=C, mc=cell.mc * f, mp=cell.mp * f)


# --------------------------------------------------------------------------------- closed forms and side cases

def semenov(cell, a):
    """Oven temperature of the Semenov tangency for the cathode reaction with the conversion frozen at `a`, degC."""
    G = cell.mp * cell.H3 * cell.A3 * a * (1 - a)

    def gap(TwC):
        Tw = TwC + K0
        T = (1 - sqrt(1 - 4 * KB * Tw / cell.E3)) / (2 * KB / cell.E3)        # T - T_W = kB T^2 / E
        return log(G) - cell.E3 / (KB * T) - log(cell.area * cell.h(Tw) * (T - Tw))
    return one_root(gap, 60.0, 260.0, 20, 1e-10, "Semenov tangency")


def semenov_by_search(cell, a):
    """The same tangency without its formula: the oven at which the largest ratio of heat loss to generation is one."""
    G = cell.mp * cell.H3 * cell.A3 * a * (1 - a)

    def ratio(TwC):
        Tw = TwC + K0
        m = minimize_scalar(lambda T: log(G) - cell.E3 / (KB * T) - log(cell.area * cell.h(Tw) * (T - Tw)),
                            bounds=(Tw + 0.01, Tw + 60), method="bounded", options=dict(xatol=1e-9))
        return m.fun
    return one_root(ratio, 100.0, 220.0, 12, 1e-10, "Semenov tangency by search")


def dsc_peak(A, E, sweep, a0=0.04, H=314.0):
    """Peak of the cathode heat signal in a temperature ramp of `sweep` K/min: (degC, W/g)."""
    def rhs(T, a):
        return A * a * (1 - a) * np.exp(-E / (KB * T)) * 60 / sweep

    def top(T, a):                                            # d ln(rate)/dT = 0
        return (1 - 2 * a[0]) * A * exp(-E / (KB * T)) * 60 / sweep + E / (KB * T**2)
    s = solve_ivp(rhs, (320, 540), [a0], method="LSODA", rtol=1e-11, atol=1e-13, events=top)
    T, a = s.t_events[0][0], s.y_events[0][0][0]
    return T - K0, H * A * a * (1 - a) * exp(-E / (KB * T))


def heating_only(cell, TwC, t, x):
    """Temperature (degC) at r = x R after `t` s without reactions: the Bessel series for a convective surface."""
    Bi = cell.h(TwC + K0) * cell.R / cell.k                   # h R/k, twice the Biot number of the paper
    q = np.array(find_roots(lambda q: q * j1(q) - Bi * j0(q), 1e-6, 60 * pi, n_scan=2400, xtol=1e-14)["roots"])
    c = 2 * Bi / ((q**2 + Bi**2) * j0(q))
    return TwC + (cell.T0 - K0 - TwC) * float(np.sum(c * j0(q * x) * np.exp(-q**2 * cell.k / (cell.rhoc * cell.R**2) * t)))


def largest_overshoot(cell, lo, hi, step=20.0):
    """Largest peak minus oven for ovens from `lo` to `hi` degC, and where: a scan, then a bounded search beside its top."""
    F = peak_of(cell)
    x = np.arange(lo, hi + step / 2, step)
    v = np.array([F(q) - q for q in x])
    i = int(np.argmax(v))
    if i in (0, len(x) - 1):
        return float(v[i]), float(x[i]), x, v
    turns = int(np.sum(np.diff(np.sign(np.diff(v))) != 0))
    if turns != 1:
        raise ValueError(f"{turns} turning points in the scan")
    m = minimize_scalar(lambda q: q - F(q), bounds=(x[i - 1], x[i + 1]), method="bounded", options=dict(xatol=1e-3))
    return float(-m.fun), float(m.x), x, v


# ----------------------------------------------------------------------------- scores on the drawn curves

def curve_cell(row, **change):
    """Cell of a row of the digitised tables."""
    if "radius_cm" in row:
        c = of_radius(float(row["radius_cm"]), eps=float(row["emissivity"]))
    else:
        c = Cell(**VARIANTS[row["variant"]])
    return replace(c, **change)


def oven_offset(row, change=None, route="resolved", timed=True, lo=-1.0, hi=2.0):
    """Oven temperature change (K) with which the model meets a drawn peak: (by its height, by its time).

    Each oven is computed once. Both offsets are roots between `lo` and `hi`; without a root there is an error.
    """
    c, first = curve_cell(row, **(change or {})), row.get("maximum", "highest") == "first"

    @lru_cache(maxsize=None)
    def run(x):
        Tw = float(row["oven_label_degC"]) + x
        p = uniform(c, Tw, rtol=1e-8, first=first) if route == "uniform" else Resolved(c, Tw).run(rtol=1e-7, first=first)
        return p.T, p.t

    def root(i, target):
        return one_root(lambda x: run(x)[i] - target, lo, hi, 2, 1e-3, f"offset of {row['curve']}")
    return root(0, float(row["peak_degC"])), root(1, float(row["peak_time_min"])) if timed else np.nan


def offsets(rows, change=None, **opt):
    """Height and time offsets of several drawn curves, K, on (curves, 2)."""
    return np.array([oven_offset(r, change, **opt) for r in rows])


def rms(v):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(v))))


def dsc_misfit(rows, A, E):
    """Largest deviation from the drawn DSC peaks in K and in W/g; a curve "x 10" has ten times `A`."""
    dev = []
    for r in rows:
        T, w = dsc_peak(A * (10 if "x 10" in r["curve"] else 1), E, float(r["sweep_K_min"]))
        dev.append((T - float(r["peak_degC"]), w - float(r["peak_W_g"])))
    return np.array(dev)


# --------------------------------------------------------------------------------------------- comparisons

def four(cell, near=150.4, defs=DEFS):
    """Critical oven temperatures of the uniform cell under the definitions `defs`, degC."""
    return np.array([critical(cell, d, near) for d in defs])


def peak_errors(cell, TwC, reference, ns=(5, 10, 20, 40), wall="face"):
    """Errors of the finite-volume peak against `reference` (degC) on the grids `ns`."""
    return np.array([Resolved(cell, TwC, n, wall).run(rtol=1e-10).T - reference for n in ns])


def ladder_orders(errors):
    """Orders against the reference, and from successive differences, on grids refined twofold."""
    e, d = np.abs(errors), np.abs(np.diff(errors))
    return np.log2(e[:-1] / e[1:]), np.log2(d[:-1] / d[1:])


def heating_gap(n=20, k_series=None):
    """Surface temperature after 10 min in a 150 degC oven without reactions, finite volumes minus Bessel series, K."""
    c = Cell(H1=0.0, H2=0.0, H3=0.0, t_end=600.0)
    m = Resolved(c, 150.0, n)
    return m.value(m.march(rtol=1e-10).y[:, -1]) - heating_only(replace(c, k=k_series or c.k), 150.0, 600.0, 1.0)


def spent_time(cell, TwC, left=0.01):
    """Time (min) at which the fraction `left` of the SEI reactant remains in the uniform cell."""
    t, y = uniform(cell, TwC).sol
    x_f = CubicSpline(t / 60, y[1] / cell.xf0)
    return one_root(lambda q: x_f(q) - left, 1.0, 60.0, 20, 1e-8, "SEI spent")


def cathode_limits(lo=150, hi=155):
    """Factors on the cathode frequency factor that put the critical oven temperature at `hi` and at `lo` degC."""
    guess = {145: 1.49, 150: 1.03, 155: 0.72}
    return cathode_factor(hi, guess[hi]), cathode_factor(lo, guess[lo])


# ------------------------------------------------------------------------------------------ check values

def check_rows():
    """The page's value for every row of data/check_values.csv."""
    c, r = Cell(), {}
    kim, r13 = replace(c, **KIM), of_radius(1.3)
    r.update(h_150_W_m2K=c.h(150 + K0), Bi_150=c.biot(150), h_from_printed_Bi=0.0179 * c.k / (c.R / 2),
             Bi_steel=0.00125 * 0.45 / 0.14, tau_heat_150_s=c.rhoc * c.volume / (c.h(150 + K0) * c.area),
             dT_ad_cathode_K=c.mp * c.H3 * (1 - c.a0) / (c.rhoc * c.volume),
             kB_T2_over_E_cathode_150_K=KB * (150 + K0)**2 / c.E3,
             k_ratio_Kim_Hatchard_150=kim.A3 / c.A3 * exp((c.E3 - kim.E3) / (KB * (150 + K0))),
             T_equal_cathode_rates_degC=(kim.E3 - c.E3) / KB / log(kim.A3 / c.A3) - K0)
    for tag, A, E, sweeps in (("LiCoO2", c.A3, c.E3, (5, 1)), ("x10", 10 * c.A3, c.E3, (5, 1)), ("Kim", kim.A3, kim.E3, (5,))):
        for b in sweeps:
            r[f"dsc_{tag}_{b}_T_degC"], r[f"dsc_{tag}_{b}_W_g"] = dsc_peak(A, E, b)
    for Tw in (145, 150, 155):
        u, m = uniform(c, Tw), Resolved(c, Tw, 40)
        q = m.run()
        r.update({f"uniform_{Tw}_peak_degC": u.T, f"uniform_{Tw}_time_min": u.t, f"resolved_{Tw}_surface_degC": q.T,
                  f"resolved_{Tw}_time_min": q.t, f"resolved_{Tw}_axis_minus_surface_K": m.spread(q.state)})
        if Tw == 155:
            r["uniform_155_xi_end"] = u.sol[1][2, -1]
    r.update(no_reaction_10min_surface_degC=heating_only(c, 150, 600, 1.0), no_reaction_10min_axis_degC=heating_only(c, 150, 600, 0.0))
    T = critical(c)
    r.update(Tc_uniform_degC=T, slope_uniform=slope(peak_of(c), T), Tc_resolved_degC=critical_resolved(c), shift_K=shift(c))
    for d in (20, 30, 50):
        r[f"Tc_uniform_over{d}_degC"], r[f"shift_over{d}_K"] = critical(c, d), shift(c, d)
    r.update(Tc_uniform_R13_degC=critical(r13, near=145.3), shift_R13_K=shift(r13, near=145.3))
    lo, hi, lam = h_sensitivity(c)
    k3 = conductivity_for(T - 3, (0.10, 0.13))
    r.update(Tc_h_minus10_degC=lo, Tc_h_plus10_degC=hi, Lambda_K=lam, shift_law_K=closed_shift(c, T, lam), k_for_3K_W_mK=k3,
             Bi_for_3K=replace(c, k=k3).biot(T - 3))
    for tag, off, near in (("no_SEI", dict(H1=0.0), 150.4), ("no_Li", dict(H2=0.0), 153.3), ("cathode_only", dict(H1=0.0, H2=0.0), 153.3)):
        r[f"Tc_{tag}_degC"] = critical(replace(c, **off), near=near)
    r["shift_no_SEI_K"] = r["Tc_no_SEI_degC"] - T
    for Tw in (150, 200):
        r[f"no_cathode_{Tw}_overshoot_K"] = peak_of(replace(c, H3=0.0))(Tw) - Tw
    r.update(Tc_Kim_degC=critical(kim, near=151.2), Tc_Kim_over30_degC=critical(kim, 30), Kim_150_peak_degC=peak_of(kim)(150),
             Tc_end_faces_degC=critical(replace(c, ends=True), near=152.3), Tc_T4_degC=critical(replace(c, t4=True), near=151.0))
    for Tw, near in ((150, 1.03), (155, 0.72)):
        r[f"A3_factor_for_Tc_{Tw}"] = cathode_factor(Tw, near)
    r.update(Semenov_alpha_half_degC=semenov(c, 0.5), Semenov_alpha0_degC=semenov(c, c.a0))
    for tag, cell, Tw in (("A3_div5_165", Cell(**VARIANTS["A3 divided by 5"]), 165), ("A3_div5_175", Cell(**VARIANTS["A3 divided by 5"]), 175),
                          ("high_SEI_130", Cell(**HIGH_AREA), 130), ("high_SEI_140", Cell(**HIGH_AREA), 140),
                          ("A3_x10_140", Cell(**VARIANTS["A3 times 10"]), 140), ("R11_145", of_radius(1.1), 145),
                          ("R12_145", of_radius(1.2), 145), ("eps04_140", Cell(eps=0.4), 140), ("eps02_140", Cell(eps=0.2), 140)):
        r[f"peak_{tag}_degC"] = _peak_T(cell, "resolved", float(Tw), "surface", 40, "face", None)
    return r

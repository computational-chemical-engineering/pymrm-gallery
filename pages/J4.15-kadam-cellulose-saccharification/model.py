"""Enzymatic saccharification of cellulose after Kadam, Rydholm and McMillan (2004).

Unknowns per case: cellulose S, cellobiose G2, glucose G, free cellulase E1F and free
beta-glucosidase E2F, all in g per kg of total mass; time in h. The page's route is
:func:`march` (trapezoidal rule, the two adsorption balances as algebraic rows of one
:func:`pymrm.newton` system). :func:`rk4` and :func:`reference` are a second route: the
adsorption balance in closed form and an explicit integrator. Both routes share
:func:`rates`.
"""

from dataclasses import dataclass, field, replace

from functools import partial

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import least_squares

from pymrm import NumJac, newton
from pymrm.checks import find_roots, observed_orders

# Table 1 (p. 701). K_ad is used in kg/g and k1r, k2r in kg/(g h), as Eqs. 2 to 4 need.
P0 = dict(K1ad=0.4, K2ad=0.1, E1m=0.06, E2m=0.01, k1=22.3, K1G2=0.015, K1G=0.1, K1X=0.1,
          k2=7.18, K2G2=132.0, K2G=0.04, K2X=0.2, k3=285.5, K3M=24.3, K3G=3.9, K3X=201.0)
KI12 = ("K1G2", "K1G", "K1X", "K2G2", "K2G", "K2X")  # inhibition constants of r1 and r2
Y1, Y2, Y3 = 1.056, 1.111, 1.053                      # factors of Eqs. 7 and 8
EA, RGAS, TREF = -5540.0, 1.987, 318.15               # cal/mol, cal/(mol K), K (45 C)
E1T, E2T = 1.77, 0.0665                               # g/kg, CHOSEN (fit to Fig. 4)
CELLULOSE = 60.0                                      # g/kg charged: 10 % solids, 60 % cellulose

# First samples: G, G2, X, added G, added G2 (g/kg), temperature (C). DIGITISED or CHOSEN.
RUNS = {
    "standard": (6.5, 1.7, 0.0, 0.0, 0.0, 45.0),
    "glucose30": (30.0, 1.7, 0.0, 30.0, 0.0, 45.0),
    "glucose50": (51.0, 1.7, 0.0, 50.0, 0.0, 45.0),
    "xylose40": (4.9, 3.2, 40.0, 0.0, 0.0, 45.0),
    "cellobiose30": (7.0, 32.0, 0.0, 0.0, 30.0, 45.0),
    "T40": (5.25, 1.7, 0.0, 0.0, 0.0, 40.0),
    "T50": (6.0, 1.7, 0.0, 0.0, 0.0, 50.0),
    "T55": (6.0, 1.7, 0.0, 0.0, 0.0, 55.0),
}


def arrhenius(celsius):
    """Factor of Eq. 10 on all three rate constants, relative to 45 C."""
    return np.exp(-EA / RGAS * (1 / TREF - 1 / (celsius + 273.15)))


def s0_rule(run, runs=RUNS):
    """Cellulose at the first sample: 60 g/kg minus the sugar already formed (CHOSEN)."""
    g, c, _, dg, dc, _ = runs[run]
    return CELLULOSE - (g - dg) / Y2 - (c - dc) / Y1


def scale(s, p=None, rate=True, inhibition=True):
    """The exchange: k1r, k2r times ``s`` and the six inhibition constants of r1, r2 over ``s``."""
    q = dict(P0 if p is None else p)
    if rate:
        q["k1"], q["k2"] = q["k1"] * s, q["k2"] * s
    if inhibition:
        q.update({k: q[k] / s for k in KI12})
    return q


@dataclass(frozen=True)
class Case:
    """One batch: start, constants and the reading of the equations.

    ``held`` keeps glucose at its start value; ``power`` is the exponent of S/S0 in R_S
    (1 as printed); ``all_bound`` lets all cellulase act as bound; ``y3`` is the factor of
    r3 in Eq. 8; ``T`` and ``a`` (h) are the end and the first scale of the time grid.
    """

    S0: float
    C0: float
    G0: float
    X: float = 0.0
    p: dict = field(default_factory=lambda: dict(P0))
    E1: float = E1T
    E2: float = E2T
    kT: float = 1.0
    held: bool = False
    power: float = 1.0
    Sref: float = 0.0
    all_bound: bool = False
    y3: float = Y3
    T: float = 200.0
    a: float = 0.01


# codehealth: allow params -- the run and the Case settings, passed through
def run_case(run, runs=RUNS, s0=None, **kw):
    """The :class:`Case` of one of the paper's time courses."""
    g, c, x, _, _, celsius = runs[run]
    start = s0_rule(run, runs) if s0 is None else s0
    return Case(start, c, g, x, kT=float(arrhenius(celsius)), **kw)


def held_case(level, **kw):
    """The standard run with glucose held at ``level`` (g/kg)."""
    return replace(run_case("standard", **kw), G0=float(level), held=True)


# codehealth: allow params -- the design and the Case settings, passed through
def washed_case(solids, carried=0.0, **kw):
    """Sugar-free cellulose at ``solids`` g/kg, enzyme per g cellulose as in the paper.

    ``carried`` = 1 brings the sugar of the standard first sample along, diluted.
    """
    d = solids / CELLULOSE
    g, c = RUNS["standard"][:2]
    return Case(solids, carried * c * d, carried * g * d, E1=E1T * d, E2=E2T * d, T=30.0, a=1e-6, **kw)


class Stack:
    """The numbers of several cases as arrays over the first axis."""

    def __init__(self, cases):
        self.n = len(cases)
        self.p = {k: np.array([c.p[k] for c in cases]) for k in P0}
        for k in ("S0", "C0", "G0", "X", "E1", "E2", "kT", "power", "y3", "T", "a"):
            setattr(self, k, np.array([getattr(c, k) for c in cases], dtype=float))
        self.Sref = np.array([c.Sref or c.S0 for c in cases])
        self.free = np.array([not c.held for c in cases], dtype=float)
        self.bound_all = np.array([c.all_bound for c in cases])


# codehealth: allow params -- the five unknowns and their parameters
def rates(q, S, C, G, F1, F2):
    """Eqs. 3, 4, 5: r1, r2, r3 in g/(kg h) from the state and the free enzymes."""
    p = q.p
    S = np.maximum(S, 0.0)
    B1 = np.where(q.bound_all, q.E1, q.E1 - F1)
    w = q.kT * S * (S / q.Sref) ** q.power
    r1 = p["k1"] * B1 * w / (1 + C / p["K1G2"] + G / p["K1G"] + q.X / p["K1X"])
    r2 = p["k2"] * (B1 + q.E2 - F2) * w / (1 + C / p["K2G2"] + G / p["K2G"] + q.X / p["K2X"])
    r3 = q.kT * p["k3"] * F2 * C / (p["K3M"] * (1 + G / p["K3G"] + q.X / p["K3X"]) + C)
    return r1, r2, r3


# codehealth: allow params -- the five unknowns and their parameters
def balances(q, S, C, G, F1, F2):
    """Eqs. 6 to 8: dS/dt, dG2/dt, dG/dt (zero where glucose is held)."""
    r1, r2, r3 = rates(q, S, C, G, F1, F2)
    return -r1 - r2, Y1 * r1 - r3, q.free * (Y2 * r2 + q.y3 * r3)


def free_enzyme(ET, Emax, K, S):
    """Closed form of Eq. 2 with Eq. 9: the free enzyme at cellulose ``S``."""
    b = 1 + K * (Emax * S - ET)
    return 2 * ET / (b + np.sqrt(b * b + 4 * K * ET))


def free_both(q, S):
    """Closed form for both enzymes."""
    p = q.p
    return (free_enzyme(q.E1, p["E1m"], p["K1ad"], S), free_enzyme(q.E2, p["E2m"], p["K2ad"], S))


def residual(q, y):
    """Right-hand sides of Eqs. 6 to 8 and the two adsorption balances (Eq. 2 in Eq. 9)."""
    S, C, G, F1, F2 = np.moveaxis(y, -1, 0)
    p = q.p
    a1 = q.E1 - F1 - p["E1m"] * p["K1ad"] * F1 * S / (1 + p["K1ad"] * F1)
    a2 = q.E2 - F2 - p["E2m"] * p["K2ad"] * F2 * S / (1 + p["K2ad"] * F2)
    return np.stack([*balances(q, S, C, G, F1, F2), a1, a2], axis=-1)


class March:
    """Result of :func:`march`: node times ``t`` (N+1, n), states ``y`` (N+1, n, 5)."""

    def __init__(self, q, t, y):
        self.q, self.t, self.y = q, t, y
        self.dy = np.stack([residual(q, v) for v in y])[..., :3]
        self._spline = {}

    def spline(self, i, j):
        """Cubic Hermite interpolant of unknown ``j`` (0 S, 1 G2, 2 G) of case ``i``."""
        if (i, j) not in self._spline:
            self._spline[i, j] = CubicHermiteSpline(self.t[:, i], self.y[:, i, j], self.dy[:, i, j])
        return self._spline[i, j]

    def at(self, i, time):
        """S, G2, G of case ``i`` at ``time``; array times give one row per time.

        Raises ``ValueError`` for a time beyond the end of the march.
        """
        if np.max(time) > self.t[-1, i] * (1 + 1e-9):
            raise ValueError(f"time beyond the end of the march, {self.t[-1, i]:.4g} h")
        return np.stack([self.spline(i, j)(time) for j in range(3)], axis=-1)

    def time_of(self, i, conversion):
        """Hours to a conversion of the cellulose at the start; raises unless one root exists."""
        f = self.spline(i, 0)
        goal = (1 - conversion) * self.q.S0[i]
        return _one_root(lambda t: float(f(t)) - goal, self.t[1, i], self.t[-1, i])

    def time_to_glucose(self, i, level):
        """Hours until glucose reaches ``level``."""
        f = self.spline(i, 2)
        return _one_root(lambda t: float(f(t)) - level, self.t[1, i], self.t[-1, i])


def _one_root(f, lo, hi):
    roots = find_roots(f, float(lo), float(hi), log=True)["roots"]
    if len(roots) != 1:
        raise ValueError(f"{len(roots)} crossings between {lo:.3g} and {hi:.3g} h, expected one")
    return roots[0]


# codehealth: allow params -- one step of the theta rule: state, step and weight
def step_function(q, jac, y0, h, theta):
    """The function handed to newton for one step of the theta rule (theta 1/2: trapezoidal)."""
    differential = np.array([1.0, 1.0, 1.0, 0.0, 0.0])
    old = y0 * differential + (1 - theta) * h[:, None] * residual(q, y0) * differential
    weight = np.where(differential > 0, -theta * h[:, None], 1.0)
    mass = sp.diags_array(np.tile(differential, q.n), format="csc")
    scaling = sp.diags_array(weight.ravel(), format="csc")

    def fun(y):
        g, J = jac(lambda z: residual(q, z), y)
        return y * differential - old + weight * g, mass + scaling @ J

    return fun


def march(cases, N=400, theta=0.5):
    """March all cases in one Newton system with ``N`` steps, uniform in log(1 + t/a) per case."""
    q = Stack(cases)
    level = np.arange(N + 1)[:, None] / N
    t = q.a * ((1 + q.T / q.a) ** level - 1)
    y = np.stack([q.S0, q.C0, q.G0, *free_both(q, q.S0)], axis=-1)
    jac = NumJac((q.n, 5))
    out = [y]
    for h in np.diff(t, axis=0):
        sol = newton(step_function(q, jac, y, h, theta), y, tol=1e-10)
        if not sol.success:
            raise RuntimeError(f"newton: {sol.message}")
        y = sol.x
        out.append(y)
    return March(q, t, np.array(out))


class Extrapolated:
    """Richardson limit (4 fine - coarse)/3 of any number read from two marches."""

    def __init__(self, cases, N=400):
        self.coarse, self.fine = march(cases, N), march(cases, 2 * N)

    def __call__(self, read):
        return (4 * read(self.fine) - read(self.coarse)) / 3


# codehealth: allow params -- two cases, one unknown and the window
def largest_change(m, i, j, unknown=2, until=168.0):
    """Largest absolute difference of one unknown between cases ``i`` and ``j`` over 0 to ``until`` h.

    Both cases share one time grid; all stationary points of the difference are located.
    """
    a, b = m.spline(i, unknown), m.spline(j, unknown)
    d = CubicHermiteSpline(a.x, a(a.x) - b(b.x), a(a.x, 1) - b(b.x, 1))
    r = d.derivative().roots(discontinuity=False, extrapolate=False)
    r = r[np.isfinite(r) & (r <= until)]
    return float(np.abs(d(np.append(r, until))).max())


# ---------------------------------------------------------------- second route and fits

def closed_rhs(q):
    """dy/dt for y of shape (3, n) with the adsorption balance in closed form."""
    def fun(_, y):
        return np.stack(balances(q, *y, *free_both(q, np.maximum(y[0], 0.0))))
    return fun


def rk4(cases, times, refine=1):
    """Classical Runge-Kutta in time for all cases at once; returns (len(times), 3, n)."""
    q = Stack(cases)
    f = closed_rhs(q)
    y, t, out = np.stack([q.S0, q.C0, q.G0]), 0.0, []
    for goal in times:
        while t < goal - 1e-12:
            h = min(min(max(0.025, 0.06 * t), 2.0) / refine, goal - t)
            a = f(t, y)
            b = f(t, y + h / 2 * a)
            c = f(t, y + h / 2 * b)
            y = y + h / 6 * (a + 2 * b + 2 * c + f(t, y + h * c))
            t += h
        out.append(y)
    return np.array(out)


def reference(case, time):
    """S, G2, G of one case at ``time`` by an adaptive Runge-Kutta 8(5,3) at 1e-12."""
    q = Stack([case])
    f = closed_rhs(q)
    z = solve_ivp(lambda t, y: f(t, y[:, None])[:, 0], (0, time), [case.S0, case.C0, case.G0],
                  method="DOP853", rtol=1e-12, atol=1e-13)
    if z.status != 0:
        raise RuntimeError(z.message)
    return z.y[:, -1]


class Points:
    """Digitised values of several runs, arranged for one vectorised integration."""

    def __init__(self, table, runs=None):
        names = list(dict.fromkeys(table["run"]))
        self.runs = [r for r in names if runs is None or r in runs]
        t = table[table["run"].isin(self.runs)]
        self.times = np.unique(t["time_h"])
        self.it = np.searchsorted(self.times, t["time_h"])
        self.iq = np.where(t["quantity"] == "glucose", 2, 1)
        self.ir = np.array([self.runs.index(r) for r in t["run"]])
        self.value = t["value_g_per_kg"].to_numpy(float)
        self.n = len(self.value)

    def residuals(self, settings, s0=None, runs=RUNS):
        """Calculated minus digitised, one row per entry of ``settings`` (Case keywords)."""
        cases = [run_case(r, runs, s0=s0, **kw) for kw in settings for r in self.runs]
        y = rk4(cases, self.times).reshape(len(self.times), 3, len(settings), len(self.runs))
        return (y[self.it, self.iq, :, self.ir] - self.value[:, None]).T

    # codehealth: allow params -- the Case settings, passed through
    def rms(self, s0=None, runs=RUNS, **kw):
        """Root mean square of the residuals for one setting."""
        return rms(self.residuals([kw], s0, runs)[0])


def rms(r):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(r))))


# codehealth: allow params -- one least-squares call and its limits
def fit_log(points, start, build, s0=None, bound=7.0, max_nfev=30):
    """Least squares in the logarithms of ``start``; ``build(values)`` gives Case keywords."""
    start = np.asarray(start, dtype=float)
    step = 1e-5

    def values(u):
        return points.residuals([build(start * np.exp(u))], s0)[0]

    def jacobian(u):
        shifts = [u + step * e for e in np.eye(len(u))] + [u - step * e for e in np.eye(len(u))]
        r = points.residuals([build(start * np.exp(v)) for v in shifts], s0)
        return ((r[:len(u)] - r[len(u):]) / (2 * step)).T

    z = least_squares(values, np.zeros(len(start)), jac=jacobian, bounds=(-bound, bound), max_nfev=max_nfev)
    return start * np.exp(z.x), rms(z.fun)


# codehealth: allow params -- the data and the Case settings, passed through
def fit_enzymes(points, s0=None, **kw):
    """E1T and E2T fitted to the drawn curves of Fig. 4; returns (E1T, E2T), rms."""
    return fit_log(points, [1.5, 0.08], lambda v: dict(E1=v[0], E2=v[1], **kw), s0)


SEVEN = ("k1", "K1G2", "K1X", "k2", "K2G2", "K2X", "k3")
ELEVEN = SEVEN + ("K2G", "K3M", "K3G", "K3X")


def refit(points, K1G, free=SEVEN, first=None):
    """Refit the constants ``free`` at a held K_1IG; K_2IG = 0.4 K_1IG unless it is free.

    Starts from the exchange of the printed set (K_2IG2 at its printed value) or ``first``.
    """
    p = scale(P0["K1G"] / K1G) if first is None else dict(first)
    if first is None:
        p["K2G2"] = P0["K2G2"]
    v, score = fit_log(points, [p[k] for k in free], lambda v: dict(p={**p, **dict(zip(free, v))}))
    return {**p, **dict(zip(free, v))}, score


# ---------------------------------------------------------------- what slows the run

def slowdown_shares(m, i, time=168.0):
    """Rate of cellulose loss at ``time`` over the start, and the shares of its logarithm.

    The factors are S, R_S, bound cellulase and the sugar terms; their product is the ratio.
    """
    q, p = Stack([_case_of(m.q, i)]), {k: v[i] for k, v in m.q.p.items()}

    def factors(S, C, G):
        F1, F2 = (float(v[0]) for v in free_both(q, S))
        B1 = q.E1[0] if q.bound_all[0] else q.E1[0] - F1
        D1 = 1 + C / p["K1G2"] + G / p["K1G"]
        D2 = 1 + C / p["K2G2"] + G / p["K2G"]
        return np.array([S, S / q.Sref[0], B1, p["k1"] / D1 + p["k2"] * (1 + (q.E2[0] - F2) / B1) / D2])

    v = factors(*m.at(i, time)) / factors(q.S0[0], q.C0[0], q.G0[0])
    return float(v.prod()), np.log(v) / np.log(v.prod())


def _case_of(q, i):
    return Case(q.S0[i], q.C0[i], q.G0[i], p={k: v[i] for k, v in q.p.items()}, E1=q.E1[i], E2=q.E2[i],
                all_bound=bool(q.bound_all[i]))


# ---------------------------------------------------------------- studies of the page
# Each study takes the defect or competing reading of a break row as an argument.

SETS = {"x10": 10.0, "printed": 1.0, "div10": 0.1, "div100": 0.01}
LEVELS = (0.0, 0.03, 0.1, 0.3, 1.0, 2.0, 5.0)
OH = dict(P0, K1G2=6.1, K1G=12.4)                     # constants of Oh et al. as quoted, p. 702
RS2 = dict(E1=1.738, E2=0.0654, power=2.0)            # R_S squared; enzymes refitted to Fig. 4 with S0 = 60


# codehealth: allow params -- the choices of the study, one per break row
def plan(family=scale, runs=RUNS, s0=None, levels=LEVELS, T=200.0, **kw):
    """Cases of the exchange: every run and every held level for every set, with their index."""
    cases, at = [], {}
    common = dict(runs=runs, s0=s0, T=T, **kw)
    for tag, s in SETS.items():
        p = family(s)
        for r in runs:
            at[tag, r] = len(cases)
            cases.append(run_case(r, p=p, **common))
        for g in levels:
            at[tag, g] = len(cases)
            cases.append(held_case(g, p=p, **common))
    return cases, at


def read_plan(m, at, conversion=0.75, batch=True):
    """The numbers of one :func:`plan` from the extrapolated marches ``m``.

    ``by_run[set][run]`` is the largest change of glucose (g/kg) against the printed set over
    168 h, ``change`` its maximum over the runs and ``where`` that run; ``batch[set]`` and
    ``held[level][set]`` are hours to ``conversion``.
    """
    runs = [r for t, r in at if t == "printed" and isinstance(r, str)]
    levels = [g for t, g in at if t == "printed" and not isinstance(g, str)]
    by_run = {t: {r: m(lambda z: largest_change(z, at[t, r], at["printed", r])) for r in runs}
              for t in SETS if t != "printed"}

    def hours(tag, key):
        return m(lambda z: z.time_of(at[tag, key], conversion))

    return dict(m=m, at=at, by_run=by_run, change={t: max(c.values()) for t, c in by_run.items()},
                where={t: max(c, key=c.get) for t, c in by_run.items()},
                batch={t: hours(t, "standard") for t in SETS} if batch else {},
                held={g: {t: hours(t, g) for t in SETS} for g in levels})


# codehealth: allow params -- the choices of the study, one per break row
def exchange(N=400, conversion=0.75, batch=True, **kw):
    """The exchange on the paper's runs and on the standard run with glucose held."""
    cases, at = plan(**kw)
    return read_plan(Extrapolated(cases, N), at, conversion, batch)


def ratios(x, level):
    """Hours with glucose held at ``level`` for k x10 and k/10, over the printed set."""
    h = x["held"][level]
    return h["x10"] / h["printed"], h["div10"] / h["printed"]


def gains(x, level=1.0, sets=("x10", "printed", "div10")):
    """Hours of the batch over hours with glucose held at ``level``."""
    return [x["batch"][t] / x["held"][level][t] for t in sets]


def sugar_terms(p=None, runs=RUNS):
    """Sum of the three sugar terms of r1 and of r2 at each first sample."""
    p = P0 if p is None else p
    return {r: (c / p["K1G2"] + g / p["K1G"] + x / p["K1X"], c / p["K2G2"] + g / p["K2G"] + x / p["K2X"])
            for r, (g, c, x, *_) in runs.items()}


# codehealth: allow params -- the data and the Case settings, passed through
def redraw(curves, s0=None, **kw):
    """Fit the two enzyme amounts to Fig. 4 and score every drawn curve (rms, g/kg)."""
    (e1, e2), fit = fit_enzymes(Points(curves, ["standard"]), s0, **kw)
    score = {r: Points(curves, [r]).rms(s0, E1=e1, E2=e2, **kw) for r in Points(curves).runs}
    return dict(E1=e1, E2=e2, fit=fit, score=score)


# codehealth: allow params -- the data and the Case settings, passed through
def curves_at_chosen(curves, s0=None, runs=RUNS, **kw):
    """rms of every drawn curve at the CHOSEN enzyme amounts (or those in ``kw``)."""
    return {r: Points(curves, [r]).rms(s0, runs, **kw) for r in Points(curves).runs}


def efficiencies():
    """24-h hydrolysis efficiency (%) of the standard start at 0 and 50 g/kg xylose, three ways.

    ``counted`` includes the sugar of the first sample, ``net`` subtracts it, and
    ``no xylose terms`` counts it but leaves xylose out of Eqs. 3 to 5.
    """
    off = dict(P0, K1X=1e12, K2X=1e12, K3X=1e12)
    m = Extrapolated([replace(run_case("standard", p=p), X=x) for p in (P0, off) for x in (0.0, 50.0)])
    y = m(lambda z: np.stack([z.at(i, 24.0) for i in range(4)]))
    sugar = y[:, 2] + Y3 * y[:, 1]
    full = 100 / (CELLULOSE * Y2)
    g0, c0 = RUNS["standard"][:2]
    return {"counted": full * sugar[:2], "net": full * (sugar[:2] - g0 - Y3 * c0),
            "no xylose terms": full * sugar[2:]}


def variants():
    """The other splits, starts and readings on which the exchange is repeated."""
    kad = dict(P0, K1ad=1 / P0["K1ad"], K2ad=1 / P0["K2ad"])

    def start(g, c):
        return {**RUNS, "standard": (g, c, *RUNS["standard"][2:])}

    return {
        "as used": {},
        "both enzymes together 2.7 g/kg": dict(E1=2.7 - E2T),
        "E2T = 0.03 g/kg": dict(E2=0.03),
        "E2T = 0.2 g/kg": dict(E2=0.2),
        "S(0) = 60 g/kg": dict(s0=60.0),
        "S(0) = 60 g/kg, enzymes refitted": dict(s0=60.0, E1=0.873, E2=0.078),
        "K_ad as dissociation constant, enzymes refitted": dict(base=kad, E1=0.6525, E2=0.1964),
        "standard start 4 and 1 g/kg": dict(runs=start(4.0, 1.0)),
        "standard start 8 and 2.5 g/kg": dict(runs=start(8.0, 2.5)),
    }


def sensitivity(N=200):
    """Change, ratios and gain for every entry of :func:`variants`, from one march.

    The result is keyed by the lower set, ``"div10"`` or ``"div100"``, then by variant.
    """
    cases, ats = [], {}
    for name, v in variants().items():
        v = dict(v)
        base = v.pop("base", P0)
        more, at = plan(partial(scale, p=base), levels=(0.0, 1.0), T=500.0, **v)
        ats[name] = {k: i + len(cases) for k, i in at.items()}
        cases += more
    m = Extrapolated(cases, N)
    plans = {name: read_plan(m, at) for name, at in ats.items()}
    out = {}
    for low in ("div10", "div100"):
        out[low] = {}
        for name, x in plans.items():
            sets = ("x10", "printed", low)
            h0, h1 = x["held"][0.0], x["held"][1.0]
            out[low][name] = dict(change=max(x["change"]["x10"], x["change"][low]),
                                  at0=tuple(h0[t] / h0["printed"] for t in ("x10", low)),
                                  at1=tuple(h1[t] / h1["printed"] for t in ("x10", low)),
                                  gain=min(gains(x, sets=sets)), gain_printed=gains(x)[1])
    return out


def holds(row):
    """The verdicts of claims C5, C6, C7 and C15 for one row of :func:`sensitivity`."""
    return bool(row["change"] < 0.2 and row["at0"][0] < 0.2 and row["at0"][1] > 4
                and all(0.75 <= r <= 1.35 for r in row["at1"]) and row["gain"] > 8)


REFIT_K = (0.01, 0.1, 1.0, 3.0, 10.0, 100.0)


def refits(points, levels=(1.0, 0.3)):
    """Refits to the measured points at held K_1IG, and what each says about held glucose."""
    rows = []
    for K in REFIT_K:
        seven, s7 = refit(points, K)
        eleven, s11 = refit(points, K, ELEVEN, seven)
        rows += [dict(K=K, free=7, p=seven, rms=s7), dict(K=K, free=11, p=eleven, rms=s11)]
    n = len(rows)
    m = march([run_case("standard", p=r["p"], T=1000.0) for r in rows]
              + [held_case(g, p=r["p"], T=1000.0) for g in levels for r in rows], 400)
    for i, r in enumerate(rows):
        r["batch"] = m.time_of(i, 0.75)
        r["held"] = {g: m.time_of(n * (k + 1) + i, 0.75) for k, g in enumerate(levels)}
    return rows


def refit_range(rows, level=1.0, largest=3.0):
    """Range of hours and gain with glucose held, over the refits with K_1IG up to ``largest``."""
    use = [r for r in rows if r["K"] <= largest]
    hours = [r["held"][level] for r in use]
    gain = [r["batch"] / r["held"][level] for r in use]
    score = [r["rms"] for r in use]
    return dict(n=len(use), hours=(min(hours), max(hours)), gain=(min(gain), max(gain)),
                rms=(min(score), max(score)))


def shares(all_bound=False):
    """Rate ratio and shares of its logarithm at 24 and 168 h for the printed set, k/10 and k/100."""
    tags = ("printed", "div10", "div100")
    m = march([run_case("standard", p=scale(SETS[t]), all_bound=all_bound) for t in tags], 800)
    return {(t, h): slowdown_shares(m, i, h) for i, t in enumerate(tags) for h in (24.0, 168.0)}


def washed(carried=0.0):
    """Washed cellulose: glucose made and conversion by set, at (solids, hours)."""
    designs = ((2.0, 4.0), (5.0, 1.0), (60.0, 4.0), (60.0, 1.0))
    solids = (2.0, 5.0, 60.0)
    keys = [(sx, t) for sx in solids for t in SETS]
    cases = [washed_case(sx, carried, p=scale(SETS[t])) for sx, t in keys]
    m = Extrapolated(cases)
    out = {}
    for sx, h in designs:
        y = {t: m(lambda z: z.at(keys.index((sx, t)), h)) for t in SETS}
        g0 = cases[keys.index((sx, "printed"))].G0
        out[sx, h] = dict(glucose={t: float(v[2] - g0) for t, v in y.items()},
                          conversion={t: float(1 - v[0] / sx) for t, v in y.items()})
    if not carried:
        out["hours to first-sample glucose"] = {
            t: m(lambda z: z.time_to_glucose(keys.index((60.0, t)), RUNS["standard"][0])) for t in SETS}
    return out


def residue_assay(solids, x=0.5):
    """Fig. 2 in the model: 4-h glucose per g residue at S/S0 = ``x`` relative to ``x`` = 1, by set."""
    cases = [replace(washed_case(solids * f, p=scale(s)), Sref=solids) for s in SETS.values() for f in (1.0, x)]
    m = march(cases, 400)
    g = [m.at(i, 4.0)[2] / c.S0 for i, c in enumerate(cases)]
    return {t: float(g[2 * i + 1] / g[2 * i]) for i, t in enumerate(SETS)}


# codehealth: allow params -- the drawn start and the Case settings, passed through
def fig8_rate(shares0, times, **kw):
    """r1 of Eq. 3 over its start for 30 g/kg xylose; the start sugars follow from the drawn shares."""
    gs, cs, xs = shares0
    g = 30.0 * (P0["K1G"] / P0["K1X"]) * gs / xs
    c = 30.0 * (P0["K1G2"] / P0["K1X"]) * cs / xs
    case = Case(CELLULOSE - g / Y2 - c / Y1, c, g, 30.0, **kw)
    m = march([case], 800)
    y = m.at(0, np.asarray(times, dtype=float))
    r1 = np.array([rates(m.q, *v[:, None], *free_both(m.q, v[:1]))[0][0] for v in y])
    return r1 / r1[0]


def time_order(exact, theta=0.5, ns=(200, 400, 800)):
    """G at 168 h of the standard run on three time grids: orders by both definitions.

    ``self`` uses the three grids alone, ``exact`` the errors against the value ``exact``.
    """
    case = run_case("standard", T=168.0)
    study = observed_orders(lambda n: float(march([case], n, theta).y[-1, 0, 2]), ns)
    err = np.abs(np.array(study["values"], dtype=float).ravel() - exact)
    return dict(self=float(np.ravel(study["orders"])[-1]), exact=np.log2(err[:-1] / err[1:]).tolist(),
                err=err.tolist())


def references(runs=RUNS):
    """S, G2, G at 168 h of each run by :func:`reference`."""
    return np.array([reference(run_case(r, runs), 168.0) for r in runs])


def limit_gap(ref, y3=Y3):
    """Largest relative gap at 168 h between the extrapolated march and ``ref``, 8 runs, 3 unknowns."""
    m = Extrapolated([run_case(r, T=168.0, y3=y3) for r in RUNS])
    return float(np.abs(m(lambda z: z.y[-1, :, :3]) / ref - 1).max())


def closed_form_gap(m, n, K1ad_closed=None):
    """Largest relative gap between the algebraic rows and the closed form, first ``n`` cases."""
    q, y = m.q, m.y[1:, :n]
    K1 = q.p["K1ad"][:n] if K1ad_closed is None else K1ad_closed
    f1 = free_enzyme(q.E1[:n], q.p["E1m"][:n], K1, y[..., 0])
    f2 = free_enzyme(q.E2[:n], q.p["E2m"][:n], q.p["K2ad"][:n], y[..., 0])
    return float(max(np.abs(y[..., 3] / f1 - 1).max(), np.abs(y[..., 4] / f2 - 1).max()))


def mass_drift(y3=Y3):
    """Relative change of S + G2/1.056 + G/1.111 over 168 h of the standard run."""
    m = march([run_case("standard", T=168.0, y3=y3)], 400)
    total = m.y[:, 0, 0] + m.y[:, 0, 1] / Y1 + m.y[:, 0, 2] / Y2
    return float(total[-1] / total[0] - 1)


def check_rows(x, w, sh, eff):
    """The page's value for every row of data/check_values.csv.

    ``x`` is :func:`exchange`, ``w`` :func:`washed`, ``sh`` :func:`shares` and ``eff``
    :func:`efficiencies`. The table starts the 40 C run at 6.0 g/kg glucose, so that run and
    its part in the largest changes are solved here with 6.0.
    """
    runs = {**RUNS, "T40": (6.0, *RUNS["T40"][1:])}
    cases, at = plan(runs={"T40": runs["T40"]}, levels=())
    c = read_plan(Extrapolated(cases), at, batch=False)
    q = Stack([run_case("standard")])
    F1, F2 = (float(v[0]) for v in free_both(q, q.S0))
    terms = sugar_terms(runs=runs)
    out = dict(S0_standard=s0_rule("standard"), E1B_first_sample=E1T - F1, E2F_first_sample=F2,
               sugar_terms_r1_standard=terms["standard"][0], sugar_terms_r2_standard=terms["standard"][1],
               sugar_terms_min_8_runs=min(map(min, terms.values())),
               sugar_terms_r1_Oh=sugar_terms(OH)["standard"][0], factor_product=Y1 * Y3,
               Ea_from_slope=-1232.11 * np.log(10) * RGAS,
               efficiency_24h_no_xylose=eff["counted"][0] / 100,
               efficiency_24h_xylose50=eff["counted"][1] / 100)
    out.update({f"kT_{t}C": arrhenius(t) for t in (40, 50, 55)})

    def state(run, t):
        z = c if run == "T40" else x
        return z["m"](lambda v: v.at(z["at"]["printed", run], t))

    for t in (24, 72, 168):
        out.update({f"standard_{n}_{t}h": state("standard", t)[j] for j, n in enumerate(("S", "G2", "G"))})
    out.update({f"{r}_G_168h": state(r, 168.0)[2] for r in runs if r != "standard"})
    out.update({f"{r}_G2_24h": state(r, 24.0)[1] for r in ("xylose40", "cellobiose30")})
    out.update({f"max_dG_k_{t}": max({**v, **c["by_run"][t]}.values()) for t, v in x["by_run"].items()})
    out.update(_check_hours(x))
    ratio, share = sh["printed", 168.0]
    out["rate_ratio_168h"] = ratio
    out.update({f"share_{n}_168h": v for n, v in zip(("S", "Rs", "bound", "sugar"), share)})
    for t in ("printed", "div10"):
        out[f"washed60_G_4h_k_{t}"] = w[60.0, 4.0]["glucose"][t]
        out[f"washed2_conversion_4h_k_{t}"] = w[2.0, 4.0]["conversion"][t]
    return out


def hours_to(x, tag, key, conversion):
    """Hours to ``conversion`` for one set and one run or held level of :func:`exchange`."""
    return x["m"](lambda z: z.time_of(x["at"][tag, key], conversion))


def _check_hours(x):
    """The rows of the check table that are hours to a conversion."""
    three = ("x10", "printed", "div10")
    out = {f"t75_batch_k_{t}_h": v for t, v in x["batch"].items()}
    out.update({f"t75_glucose_held_{g:g}_k_{t}_h": v for g, h in x["held"].items() for t, v in h.items()})
    out.update({f"t90_glucose_removed_k_{t}_h": hours_to(x, t, 0.0, 0.9) for t in SETS})
    out.update({f"t90_glucose_held_{g:g}_k_{t}_h": hours_to(x, t, g, 0.9)
                for g in (0.1, 1.0, 5.0) for t in three})
    out.update({f"t50_batch_k_{t}_h": hours_to(x, t, "standard", 0.5) for t in three})
    return out

"""Weekman and Nace (1970), three-lump cracking over a decaying catalyst (page E2.13).

Gas oil (weight fraction y1, second order) cracks to gasoline (y2) and on to gas and coke while the
activity falls with the time the catalyst has been in use. Closed forms and quadratures are NumPy and
SciPy; ``Bed`` solves the same balances with pymrm as a second route. Times are in hours, rate
constants and the space velocity S in 1/h. No plotting and no data loading here.
"""

from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from pymrm import NumJac, compute_boundary_values, construct_convflux_upwind, construct_div, newton
from pymrm.checks import find_roots, observed_orders
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.special import expi, gamma

LEG = np.polynomial.legendre.leggauss
RUNS = (1.25, 2.5, 5.0, 10.0)      # run lengths, min: the curves of the paper's Figs. 4 and 5
GRIDS = (100, 200, 400)


# ---------------------------------------------------------------- decay laws
class Decay:
    """Rate constant of gas oil cracking against catalyst age: ``rate(t)`` and its integral from 0.

    Parameters
    ----------
    rate : callable
        ``K(t)`` in 1/h, ``t`` in h.
    integral : callable, optional
        ``int_0^t K dt``. The default is a 60-point Gauss rule in ``t = t_end x**4``.
    kinks : tuple of float
        Ages (h) at which ``K`` is not smooth; run averages are split there.
    mixed : callable, optional
        ``int_0^inf exp(-u) K(u t_c) du``, the mean over a perfectly mixed catalyst.
    """

    def __init__(self, rate, integral=None, kinks=(), mixed=None):
        self.rate, self.kinks, self.mixed = rate, kinks, mixed
        self.integral = integral or self._integral

    def _integral(self, t):
        x, w = LEG(60)
        x, w = (x + 1) / 2, w / 2
        t = np.asarray(t, float)
        return t * (self.rate(t[..., None] * x**4) * w * 4 * x**3).sum(-1)

    def mean(self, t):
        """Mean of K over the ages 0 to t: what a moving bed with residence time t works with."""
        return self.integral(t) / t


def exponential(K0, alpha):
    """First-order decay, Eq. 9."""
    return Decay(lambda t: K0 * np.exp(-alpha * t), lambda t: -K0 * np.expm1(-alpha * t) / alpha,
                 mixed=lambda tc: K0 / (1 + alpha * tc))


def power(K0, n):
    """Power-law decay, Eq. 10 (0 < n < 1)."""
    return Decay(lambda t: K0 * t**-n, lambda t: K0 * t ** (1 - n) / (1 - n),
                 mixed=lambda tc: K0 * tc**-n * gamma(1 - n))


def constant(K0):
    """No decay."""
    return Decay(lambda t: K0 + 0 * t, lambda t: K0 * t, mixed=lambda tc: K0)


def second_order(K0, k):
    """Decay of order 2: dPhi/dt = -k Phi**2."""
    return Decay(lambda t: K0 / (1 + k * t), lambda t: K0 * np.log1p(k * t) / k)


def residual(K0, alpha, f):
    """Exponential decay to a residual activity f."""
    return Decay(lambda t: K0 * (f + (1 - f) * np.exp(-alpha * t)),
                 lambda t: K0 * (f * t - (1 - f) * np.expm1(-alpha * t) / alpha))


def two_exponentials(K0, a, K1, b):
    """Two kinds of sites, each with exponential decay."""
    return Decay(lambda t: K0 * np.exp(-a * t) + K1 * np.exp(-b * t),
                 lambda t: -K0 * np.expm1(-a * t) / a - K1 * np.expm1(-b * t) / b)


def stretched(K10, n, m):
    """Stretched exponential exp(-(t/tau)**m), written from its value K10 at 10 min; m -> 0 is t**-n."""
    return Decay(lambda t: K10 * np.exp(-n * np.expm1(m * np.log(6 * t)) / m))


def shifted_power(K10, G, N):
    """(1 + G t)**-N, written from its value K10 at 10 min; G -> infinity is t**-N."""
    return Decay(lambda t: K10 * ((1 + G / 6) / (1 + G * t)) ** N)


def first_minutes(law, t0, kind):
    """``law`` with its first ``t0`` hours replaced by a constant.

    ``kind`` "capped": the value of the law at t0; "same integral": the mean of the law over 0 to t0,
    so that a moving bed with a residence time of t0 or more does not notice the change.
    """
    c = float(law.rate(t0) if kind == "capped" else law.mean(t0))
    return Decay(lambda t: np.where(t < t0, c, law.rate(np.maximum(t, t0))),
                 lambda t: np.where(t < t0, c * t, c * t0 + law.integral(np.maximum(t, t0)) - law.integral(t0)),
                 kinks=(t0,))


# ---------------------------------------------------------------- selectivity curve
def gasoline(y1, r, printed=False):
    """Gasoline yield on the common curve, Eq. 17 with y1/r2 in its second term.

    Parameters
    ----------
    y1 : array_like
        Gas oil left (weight fraction).
    r : tuple of float
        ``(K1/K0, K2/K0)``.
    printed : bool
        Use y1/r1 in the second term, as the paper prints it.
    """
    r1, r2 = r
    y1 = np.asarray(y1, float)
    z = r2 / y1
    big = z > 500                                      # exp(z) leaves the range of a double at about 700
    zs = np.where(big, 1.0, z)
    closed = r1 * (np.exp(r2 - zs) - y1 - r2 * np.exp(-zs) * (expi(r2) - expi(zs)))
    series = r1 / r2 * y1**2 * (1 + 2 / z + 6 / z**2 + 24 / z**3 + 120 / z**4)
    return np.where(big, series, closed) + ((r1 - r2) * y1 if printed else 0.0)


def one_root(f, lo, hi):
    """The only root of ``f`` on ``[lo, hi]``; raises when there is none or more than one."""
    q = find_roots(f, lo, hi, n_scan=48, xtol=1e-14)
    if len(q["roots"]) != 1 or q["failed"]:
        raise RuntimeError(f"expected one root on [{lo}, {hi}]: {q}")
    return q["roots"][0]


def optimum(r, printed=False):
    """Conversion and yield at the maximum of the curve, Eqs. 17 and 21."""
    e = one_root(lambda e: float(r[1] * gasoline(1 - e, r, printed) - r[0] * (1 - e) ** 2), 1e-3, 1 - 1e-3)
    return e, float(gasoline(1 - e, r, printed))


# ---------------------------------------------------------------- fixed bed over a run
def run_nodes(law, tc, q=6, n=160):
    """Ages and weights for a mean over a run of ``tc`` hours; ``t = t_end s**q`` in the first panel."""
    x, w = LEG(n)
    x, w = (x + 1) / 2, w / 2
    ends = [0.0, *[k for k in law.kinks if k < tc], tc]
    t, wt = [], []
    for i, (a, b) in enumerate(zip(ends[:-1], ends[1:])):
        p = q if i == 0 else 1
        t.append(a + (b - a) * x**p)
        wt.append(w * p * x ** (p - 1) * (b - a) / tc)
    return np.concatenate(t), np.concatenate(wt)


def collected(law, r, S, tc):
    """Conversion and gasoline yield of the product a fixed bed collects over a run of ``tc`` hours."""
    t, w = run_nodes(law, tc)
    y1 = 1 / (1 + law.rate(t) / S)
    return float(1 - w @ y1), float(w @ gasoline(y1, r))


def best(law, r, tc):
    """Space velocity, conversion and yield at the largest collected gasoline yield of a run."""
    t, w = run_nodes(law, tc)
    K = law.rate(t)

    def slope(ls):
        y1 = 1 / (1 + K * np.exp(-ls))
        return float((w * K * (r[0] * y1**2 - r[1] * gasoline(y1, r))).sum() * np.exp(-ls))
    S = float(np.exp(one_root(slope, np.log(0.01), np.log(100))))
    return (S, *collected(law, r, S, tc))


def at_conversion(law, r, tc, eps=0.5):
    """Collected gasoline yield, and the space velocity, at a given collected conversion."""
    t, w = run_nodes(law, tc)
    K = law.rate(t)
    S = float(np.exp(one_root(lambda ls: float(1 - eps - w @ (1 / (1 + K * np.exp(-ls)))), np.log(1e-5), np.log(1000))))
    return collected(law, r, S, tc)[1], S


# ---------------------------------------------------------------- the beds with pymrm
class Bed:
    """Eqs. 8 in plug flow, ``dy/dx = rate``, for a batch of activities at once.

    The unknowns have the shape (batch, n, 2): run times of a fixed bed (or one entry), cells along
    x = z/z0, and (gas oil, gasoline). First-order upwind convection on the faces ``(i/n)**stretch``.

    Parameters
    ----------
    n : int
        Number of cells.
    batch : int
        Number of independent beds.
    stretch : float
        Grading of the faces towards the inlet, where the power law is singular in a moving bed.
    """

    def __init__(self, n, batch=1, stretch=4):
        self.shape = (batch, n, 2)
        self.x_f = (np.arange(n + 1) / n) ** stretch
        # inlet x = 0: y1 = 1, y2 = 0; outlet x = 1: convection only, the face carries the cell value
        self.bc = ({"a": 0, "b": 1, "d": np.array([[[1.0, 0.0]]])}, {"outflow": True})
        conv, conv_bc = construct_convflux_upwind(self.shape, self.x_f, None, self.bc, 1.0, axis=1)
        div = construct_div(self.shape, self.x_f, nu=0, axis=1)      # nu = 0: constant cross-section
        self.jac = div @ conv
        self.g = np.asarray((div @ conv_bc).todense()).ravel()
        self.numjac = NumJac(self.shape)

    def solve(self, extent, r, extent2=None, tol=1e-11, backward_tol=1e-8):
        """Outlet gas oil and gasoline for ``extent[batch, cell]`` = the integral of K/S over each cell.

        ``extent2`` is the same integral with the activity of gasoline cracking; the default is equal decay.
        """
        dx = np.diff(self.x_f)
        a = np.broadcast_to(extent / dx, self.shape[:2])
        a2 = a if extent2 is None else np.broadcast_to(extent2 / dx, self.shape[:2])

        def rate(y):
            crack = a * y[..., 0] ** 2
            return np.stack([-crack, r[0] * crack - r[1] * a2 * y[..., 1]], axis=-1)

        def residual_and_jac(y):
            f, jf = self.numjac(rate, y)
            return self.jac @ y.ravel() + self.g - f.ravel(), self.jac - jf

        y0 = np.zeros(self.shape)
        y0[..., 0] = 1.0
        sol = newton(residual_and_jac, y0, tol=tol, maxfev=80, backward_tol=backward_tol)
        if not sol.success:
            raise RuntimeError(f"newton: {sol.message}")
        y = sol.x.reshape(self.shape)
        # residual of each cell balance times the cell size: the amount a cell gains or loses
        self.residual = float(np.abs(residual_and_jac(y)[0].reshape(self.shape) * dx[:, None]).max())
        self.nit = sol.nit
        out = compute_boundary_values(y, self.x_f, None, self.bc[1], axis=1, bound_id=1)[0]
        return np.squeeze(out, axis=1)


def solve_beds(law, r, S, tc, n, kind, law2=None, stretch=4, **kw):
    """Solve one bed with pymrm; returns conversion, gasoline yield and the residual.

    ``kind`` is "moving", "fluid", "fixed end" (the last instant of the run) or "collected" (32 run
    times, Gauss nodes in s with theta = s**3).
    """
    if kind == "collected":
        t, w = run_nodes(law, tc, q=3, n=32)
    else:
        t, w = np.array([tc]), np.ones(1)
    bed = Bed(n, len(t), stretch)

    def extent(lw):
        if kind == "moving":
            return np.diff(lw.integral(bed.x_f * tc)) / (S * tc)
        K = np.atleast_1d(lw.mixed(tc)) if kind == "fluid" else lw.rate(t)
        return K[:, None] * np.diff(bed.x_f) / S
    y = bed.solve(extent(law), r, None if law2 is None else extent(law2), **kw)
    return float(1 - w @ y[:, 0]), float(w @ y[:, 1]), bed.residual


def moving_ode(law, law2, r, S, tc):
    """Moving bed by DOP853, for laws that are finite at age zero."""
    def f(x, y):
        crack = law.rate(x * tc) * y[0] ** 2
        return [-crack / S, (r[0] * crack - r[1] * law2.rate(x * tc) * y[1]) / S]
    sol = solve_ivp(f, (0, 1), [1.0, 0.0], method="DOP853", rtol=1e-12, atol=1e-14)
    if sol.status != 0:
        raise RuntimeError(sol.message)
    return 1 - sol.y[0, -1], sol.y[1, -1]


# ---------------------------------------------------------------- points
def conversion(law, D, order=2):
    """Moving-bed conversion at the runs ``D[:, 0]`` = t_c (h), ``D[:, 1]`` = S, for a rate of order 1 or 2 in oil."""
    A = law.mean(D[:, 0]) / D[:, 1]
    return A / (1 + A) if order == 2 else -np.expm1(-A)


def sd(res, p=2):
    """Standard deviation with ``p`` fitted constants."""
    return float(np.sqrt((res**2).sum() / (len(res) - p)))


RIVALS = {  # name: (law, starting constants)
    "exponential": (exponential, (22.9, 42.7)),
    "power law": (power, (0.266, 0.72)),
    "decay order 2": (second_order, (89.0, 784.0)),
    "exponential + residual": (residual, (26.0, 70.0, 0.05)),
    "two exponentials": (two_exponentials, (20.0, 80.0, 3.0, 8.0)),
    "stretched exponential": (stretched, (1.0, 1.0, 0.3)),
    "(1 + G t)^-N": (shifted_power, (1.0, 400.0, 1.0)),
}


def refit(name, D, order=2):
    """Least squares in the conversion, all constants of the law free (in logarithms)."""
    make, q0 = RIVALS[name]
    s = least_squares(lambda q: conversion(make(*np.exp(q)), D, order) - D[:, 2], np.log(q0),
                      xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=2000)
    q = np.exp(s.x)
    return {"sd": sd(s.fun, len(q)), "q": q, "law": make(*q)}


def refit_joint(name, D, G):
    """Refit K0, the decay constant, r1 and r2 to conversions ``D`` and gasoline yields ``G`` together."""
    make, q0 = RIVALS[name]

    def res(q):
        law, r = make(*np.exp(q[:2])), tuple(np.exp(q[2:]))
        return np.r_[conversion(law, D) - D[:, 2], gasoline(1 - conversion(law, G), r) - G[:, 2]]
    s = least_squares(res, np.log([*q0, 0.79, 0.074]), xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=2000)
    k = len(D)
    return {"rms_eps": float(np.sqrt((s.fun[:k] ** 2).mean())), "rms_y2": float(np.sqrt((s.fun[k:] ** 2).mean()))}


def activity_between(D, tc_err=0.04):
    """Mean K between the residence times, from the points alone.

    ``t_c S eps/(1 - eps)`` is the integral of K over the ages 0 to t_c for any decay law, so the
    difference of two residence times is the integral between them. Returns rows
    (t_a, t_b, mean K, scatter, effect of a relative error ``tc_err`` in each t_c), ages in h.
    An error in a t_c moves both its integral and the length of the interval, so the mean K over
    (t_a, t_b) changes by ``tc_err * t_i (k_i - K) / (t_b - t_a)``, with k_i the mean K from 0 to t_i.
    """
    ts = np.unique(D[:, 0])
    k = D[:, 1] * D[:, 2] / (1 - D[:, 2])
    I = np.r_[0, [t * k[D[:, 0] == t].mean() for t in ts]]
    se = np.r_[0, [t * k[D[:, 0] == t].std(ddof=1) / np.sqrt((D[:, 0] == t).sum()) for t in ts]]
    ts = np.r_[0, ts]
    d = np.diff(ts)
    mean = np.diff(I) / d
    k0 = np.r_[0, I[1:] / ts[1:]]
    return np.c_[ts[:-1], ts[1:], mean, np.hypot(se[1:], se[:-1]) / d,
                 tc_err * np.hypot(ts[1:] * (k0[1:] - mean), ts[:-1] * (k0[:-1] - mean)) / d]


# ---------------------------------------------------------------- studies, with one field per defect
@dataclass(frozen=True)
class Config:
    """Printed constants and the settings that a break row changes, one at a time."""

    K0: float = 22.9               # 1/h, p. 401
    K1: float = 18.1
    K2: float = 1.7
    alpha: float = 42.7            # 1/h
    P0: float = 0.266              # h**(n - 1), p. 402
    P1: float = 0.214
    P2: float = 0.0188
    n: float = 0.72
    printed17: bool = False        # Eq. 17 with y1/r1, as printed
    theta: bool = True             # False: no run time in the power law of the fixed bed (Table 1)
    second_law: str = "pow"        # the law compared with the exponential one in a fixed bed
    rule: str = "fixed"            # Table 4 row used for the fixed-bed space velocity
    moving_rule: str = "moving"    # Table 4 row tried as a rule for the collected product
    points: str = "read"           # "exp": every measured point replaced by the exponential law
    minutes: bool = False          # second-order score with t_c in minutes, printed constants
    rivals: tuple = tuple(RIVALS)[1:]
    stretch: float = 4             # grading of the pymrm grid
    pymrm_K1: float = 1.0          # factor on K1 in pymrm only
    newton_tol: float = 1e-11
    slow: float = 0.5              # alpha of gasoline cracking over alpha, the unequal-decay case
    fast: float = 2.0
    ode_slow: float = 0.5          # the same two ratios in the ODE route
    ode_fast: float = 2.0
    curve_decay: float = 1.0       # the same ratio in the test of the common curve
    alpha_quad: float = 1.0        # factor on alpha in the quadrature of Table 2 (b) only
    residuals: tuple = (0.01, 0.02, 0.04)
    S_low: float = 1.5             # 1/h, lowest space velocity of the paper's runs (Fig. 6)
    eps_high: float = 0.85         # second collected conversion at which the two laws are compared
    eps_ref: float = 0.72          # conversion, about the highest measured one in Fig. 6
    swap_age: float = 5 / 60       # h, age from which the two laws are exchanged
    r2_other: tuple = (0.05, 0.10)  # K2/K0 on both sides of the fitted 0.074, with K1/K0 as fitted
    early: tuple = (0.93, 1.3)     # min, the shortest measured residence times (Figs. 3 and 4)

    @property
    def re(self):
        return self.K1 / self.K0, self.K2 / self.K0

    @property
    def rp(self):
        return self.P1 / self.P0, self.P2 / self.P0

    @property
    def exp(self):
        return exponential(self.K0, self.alpha)

    @property
    def pow(self):
        return power(self.P0, self.n)

    def fixed_pow(self, tc):
        """Power law in a fixed bed; without ``theta`` the activity stays at its value at t_c."""
        return self.pow if self.theta else constant(self.P0 * tc**-self.n)


def corners(q, units):
    """All combinations of the printed constants shifted by half a unit of their last digit."""
    return product(*[(a - u / 2, a + u / 2) for a, u in zip(q, units)])


def points(c, data):
    """Digitised runs as arrays (t_c in h, S in 1/h, conversion or yield)."""
    f4, f2, f5 = (data[k].to_numpy(float) for k in ("fig4", "fig2", "fig5"))
    P = {"4": np.c_[f4[:, 0] / 60, f4[:, 1:]], "2": np.c_[f2[:, 0] / 60, 1 / f2[:, 1], 1 - 1 / f2[:, 2]],
         "5": np.c_[f5[:, 0] / 60, f5[:, 1:]]}
    if c.points == "first":    # conversions of a first-order-in-gas-oil fit with exponential decay
        for k in ("4", "2"):
            law = refit("exponential", P[k], order=1)["law"]
            P[k][:, 2] = conversion(law, P[k], order=1)
    if c.points == "exp":
        for k in P:
            e = conversion(c.exp, P[k])
            P[k][:, 2] = gasoline(1 - e, c.re) if k == "5" else e
    return P


def study_curve(c, data):
    """Eq. 17 against the drawn curves of Figs. 7 and 10; the maxima."""
    f7, f10 = data["fig7"].to_numpy(float), data["fig10"].to_numpy(float)
    d = np.abs(np.array([gasoline(1 - f7[:, 0], (q, 0.1), c.printed17) for q in (0.9, 0.7, 0.5, 0.3)]).T - f7[:, 1:])
    m = f7[:, 0] < 0.8
    out = {"c1_fig7": d[m].max(), "fig7_all": d.max(),
           "c1_fig10": max(abs(optimum((0.79, q), c.printed17)[0] - e) for q, e in f10)}
    for k, r in (("exp", c.re), ("pow", c.rp)):
        out[f"c2_eps_{k}"], out[f"c2_y2_{k}"] = optimum(r)
    return out


def table4(c, rule, tc, law="exp"):
    """Space velocity of Table 4 (with K1 under each root) at which a bed reaches the curve's maximum."""
    L, r = (c.exp, c.re) if law == "exp" else (c.pow, c.rp)
    e = optimum(r)[0]
    K = {"fixed": L.rate, "moving": L.mean, "fluid": L.mixed}[rule](tc)
    return float(K) * (1 - e) / e


def study_best(c, data):
    """Largest collected yield for each run length, and Table 4 used for the collected product."""
    out = {}
    ye, yp = optimum(c.re)[1], optimum(c.rp)[1]
    for m in RUNS:
        tc = m / 60
        out[f"best_exp_{m:g}"] = b = best(c.exp, c.re, tc)
        out[f"best_pow_{m:g}"] = p = best(c.fixed_pow(tc), c.rp, tc)
        out[f"best_powr_{m:g}"] = best(c.fixed_pow(tc), c.re, tc)
        out[f"c4_{m:g}"], out[f"loss_{m:g}"] = b[2], ye - b[2]
        S = table4(c, c.rule, tc)
        out[f"at_table4_{m:g}"] = (S, collected(c.exp, c.re, S, tc)[1])
        out[f"c8_fixed_{m:g}"] = out[f"at_table4_{m:g}"][1] / b[2]
        Sm, Sp = table4(c, c.moving_rule, tc), table4(c, c.moving_rule, tc, "pow")
        out[f"rule_{m:g}"] = (collected(c.exp, c.re, Sm, tc)[1] / b[2], collected(c.pow, c.rp, Sp, tc)[1] / p[2],
                              collected(c.pow, c.rp, Sm, tc)[1] / p[2])
    out["c5_pow"] = out["best_pow_10"][2]
    out["c5_spread"] = np.ptp([out[f"best_pow_{m:g}"][2] for m in RUNS])
    out["mean_below_max"] = max(max(out[f"best_exp_{m:g}"][2] - ye, out[f"best_pow_{m:g}"][2] - yp) for m in RUNS)
    out["c8_fixed_worst"] = max(out["c8_fixed_5"], out["c8_fixed_10"])
    own, other = [v for m in RUNS for v in out[f"rule_{m:g}"][:2]], [out[f"rule_{m:g}"][2] for m in RUNS]
    out["c8_moving_min"], out["c8_moving_max"], out["c8_other_min"] = min(own), max(own), min(other)
    out["c8_other_max"] = max(other)
    out["best_same_r_10"] = out["best_powr_10"][2]
    return out


def study_cross(c, data):
    """Run lengths at which the best yields of the two laws cross and the exponential loss is 1.5 wt%."""
    f = lambda m: best(c.exp, c.re, m / 60)[2]                                # noqa: E731
    g, y = best(c.fixed_pow(1 / 6), c.rp, 1 / 6)[2], optimum(c.re)[1]
    return {"cross_min": one_root(lambda m: f(m) - g, 0.5, 10.0), "loss15_min": one_root(lambda m: y - f(m) - 0.015, 0.5, 10.0)}


def study_half(c, data):
    """Collected gasoline at 50 wt% collected conversion."""
    out = {"curve_exp": float(gasoline(0.5, c.re)), "curve_pow": float(gasoline(0.5, c.rp))}
    for m in RUNS:
        tc = m / 60
        L2 = c.exp if c.second_law == "exp" else c.fixed_pow(tc)
        out[f"half_exp_{m:g}"] = at_conversion(c.exp, c.re, tc)
        out[f"half_pow_{m:g}"] = at_conversion(L2, c.rp, tc)
        out[f"half_powr_{m:g}"] = at_conversion(L2, c.re, tc)
    out["h_exp"], out["h_exp_S"] = out["half_exp_10"]
    out["h_powr"], out["h_powr_S"] = out["half_powr_10"]
    out["c6_gap"] = out["h_powr"] - out["h_exp"]
    out["w69_y2"] = collected(c.exp, c.re, 2.0, 7.5 / 60)[1]    # Weekman (1969), Fig. 2: S = 2 1/h, 7.5 min
    out["s15_eps"], out["s15_exp"] = collected(c.exp, c.re, c.S_low, 1 / 6)
    L2 = c.exp if c.second_law == "exp" else c.fixed_pow(1 / 6)
    out["s15_pow"] = at_conversion(L2, c.re, 1 / 6, out["s15_eps"])[0]
    for m in (1.25, 5):
        Lm = c.exp if c.second_law == "exp" else c.fixed_pow(m / 60)
        out[f"gap85_{m:g}"] = (at_conversion(Lm, c.re, m / 60, c.eps_high)[0]
                               - at_conversion(c.exp, c.re, m / 60, c.eps_high)[0])
    A0 = c.K0 / out["h_exp_S"]                        # fresh catalyst in the 10 min run
    out["start_eps"] = A0 / (1 + A0)
    out["t_above"] = float(60 * np.log(A0 * (1 - c.eps_ref) / c.eps_ref) / c.alpha)    # minutes above eps_ref
    s = c.swap_age
    for k, a, b in (("exp_pow", c.exp, c.fixed_pow(1 / 6)), ("pow_exp", c.fixed_pow(1 / 6), c.exp)):
        law = Decay(lambda t, a=a, b=b: np.where(t < s, a.rate(t), b.rate(t)), kinks=(s,))    # a up to s, b after
        out[f"swap_{k}"] = at_conversion(law, c.re, 1 / 6)[0]
    out["below_curve_min"] = min(out["curve_exp"] - out[f"half_{k}_{m:g}"][0] for k in ("exp", "powr") for m in RUNS)
    tc = 1 / 6
    e = [at_conversion(exponential(q[0], q[3]), (q[1] / q[0], q[2] / q[0]), tc)[0]
         for q in corners((c.K0, c.K1, c.K2, c.alpha), (0.1,) * 4)]
    if c.second_law == "exp":
        p = e
    else:
        p = [at_conversion(power(q[0], q[3]) if c.theta else constant(q[0] * tc**-q[3]), (q[1] / q[0], q[2] / q[0]), tc)[0]
             for q in corners((c.P0, c.P1, c.P2, c.n), (1e-3, 1e-3, 1e-4, 1e-2))]
    out["corner_exp"], out["corner_pow"] = (min(e), max(e)), (min(p), max(p))
    out["c6_corners"] = min(b - a for a in e for b in p)
    for lab, r2 in zip(("low", "high"), c.r2_other):
        for k, L in (("exp", c.exp), ("pow", c.exp if c.second_law == "exp" else c.fixed_pow(tc))):
            out[f"r2{lab}_{k}"] = at_conversion(L, (c.re[0], r2), tc)[0]
    return out


def study_above(c, data):
    """Collected conversion above which the collected gasoline yield exceeds the common curve."""
    def gap(e, L, tc):
        return at_conversion(L, c.re, tc, e)[0] - float(gasoline(1 - e, c.re))
    x = {f"above_exp_{m:g}": one_root(lambda e: gap(e, c.exp, m / 60), 0.5, 0.99) for m in RUNS}
    x["above_pow"] = one_root(lambda e: gap(e, c.pow, 1 / 6), 0.5, 0.99)
    return {**x, "above_min": min(x.values()), "above_max": max(x.values())}


def study_residual(c, data):
    """A small residual activity added to the exponential law, 10 min."""
    out = {}
    tc = 1 / 6
    for lab, f in zip((1, 2, 4), c.residuals):
        L = residual(c.K0, c.alpha, f)
        out[f"res{lab}_best"] = best(L, c.re, tc)[2]
        out[f"res{lab}_half"] = at_conversion(L, c.re, tc)[0]
        out[f"res{lab}_mean"] = L.mean(tc) / c.exp.mean(tc)
    return out


def study_early(c, data):
    """The first minute of the power law, which no point resolves, replaced in two ways."""
    out = {"early": []}
    for t0, kind in product(c.early, ("capped", "same integral")):
        L = first_minutes(c.pow, t0 / 60, kind)
        out["early"].append((t0, kind, *[best(L, c.rp, m / 60)[2] for m in RUNS], at_conversion(L, c.rp, 1 / 6)[0]))
    a = np.array([q[2:] for q in out["early"]])
    out["early10_min"], out["early10_max"] = a[:, 3].min(), a[:, 3].max()
    out["early1_min"], out["early1_max"] = a[:, 0].min(), a[:, 0].max()
    out["early_half_min"], out["early_half_max"] = a[:, 4].min(), a[:, 4].max()
    return out


def study_equal_S(c, data):
    """Both laws with the ratios of the exponential fit at the same space velocity."""
    rows = [(S, m, *collected(c.exp, c.re, S, m / 60), *collected(c.exp if c.second_law == "exp" else c.fixed_pow(m / 60), c.re, S, m / 60))
            for m in (1.25, 5.0, 10.0) for S in (1.5, 5.0, 10.0)]
    gap = np.array([q[5] - q[3] for q in rows])
    return {"equal_S": rows, "equal_S_more": int((gap > 0).sum()), "equal_S_margin": np.abs(gap).min()}


def study_moving(c, data):
    """The two printed laws in the moving bed at the 19 conditions of Fig. 4."""
    D = points(replace(c, points="read"), data)["4"]
    e, p = conversion(c.exp, D), conversion(c.pow, D)
    return {"c7_eps": np.abs(e - p).max(), "c7_y2": np.abs(gasoline(1 - e, c.re) - gasoline(1 - p, c.rp)).max()}


def study_points(c, data):
    """Scores of the two laws on Figs. 2, 3, 4 and 5."""
    P = points(c, data)
    out = {}
    laws = {"exponential": c.exp, "power law": c.pow}
    for k in ("4", "2"):
        D = P[k]
        s = {q: sd(conversion(L, D) - D[:, 2]) for q, L in laws.items()}
        f = {q: refit(q, D) for q in laws}
        out[f"sd{k}_exp"], out[f"sd{k}_pow"] = s.values()
        out[f"fit{k}"] = f
        out[f"c9_printed{k}"] = s["exponential"] / s["power law"]
        out[f"c9_refit{k}"] = f["exponential"]["sd"] / f["power law"]["sd"]
        left = []
        for t in np.unique(D[:, 0]):
            Q = D[D[:, 0] != t]
            left.append(refit("exponential", Q)["sd"] / refit("power law", Q)["sd"])
        out[f"left{k}"] = left
        out[f"first{k}"] = {q: refit(q, D, order=1)["sd"] for q in laws}
        for q, t in (("exponential", "exp"), ("power law", "pow")):
            M = np.c_[D[:, 0] * 60, D[:, 1:]]
            two = sd(conversion(laws[q], M) - D[:, 2]) if c.minutes else f[q]["sd"]
            out[f"c12_{t}{k}"] = out[f"first{k}"][q] / two
    out["c9_left"] = min(out["left4"] + out["left2"])
    f3 = data["fig3"].to_numpy(float)
    ref = c.exp.mean(f3[:, 0] / 60) if c.points == "exp" else f3[:, 1]
    for t, L in (("exp", c.exp), ("pow", c.pow)):
        out[f"fig3_{t}"] = float(np.sqrt(((L.mean(f3[:, 0] / 60) / ref - 1) ** 2).mean()))
    G = P["5"]
    for t, L, r in (("exp", c.exp, c.re), ("pow", c.pow, c.rp)):
        out[f"sd5_{t}"] = sd(gasoline(1 - conversion(L, G), r) - G[:, 2])
    out["c17"] = out["sd5_exp"] / out["sd5_pow"]
    j = {t: refit_joint(q, P["4"], G) for t, q in (("exp", "exponential"), ("pow", "power law"))}
    out["joint"], out["joint_ratio"] = j, j["exp"]["rms_y2"] / j["pow"]["rms_y2"]
    for k in ("4", "2"):
        out[f"between{k}"] = q = activity_between(P[k])
        out[f"c16_fig{k}"] = q[-1, 2]
        out[f"c16_dist{k}"] = (q[-1, 2] - (c.exp.integral(1 / 6) - c.exp.integral(1 / 12)) * 12) / np.hypot(*q[-1, 3:])
    for t, L in (("exp", c.exp), ("pow", c.pow)):
        out[f"c16_{t}"] = float((L.integral(1 / 6) - L.integral(1 / 12)) * 12)
    out["n_runs"] = len(P["4"])
    out["eps_meas_max"] = float(P["4"][:, 2].max())
    return out


def study_rivals(c, data):
    """Other decay laws refitted to the points, and what each makes a fixed bed collect at 10 min."""
    P = points(replace(c, points="read"), data)
    out = {"rivals": []}
    for k in ("4", "2"):
        for q in c.rivals:
            f = refit(q, P[k])
            late = float(f["law"].integral(1 / 6) - f["law"].integral(1 / 12)) * 12
            out["rivals"].append((k, q, f["sd"], at_conversion(f["law"], c.re, 1 / 6)[0], late))
    h, late = [q[3] for q in out["rivals"]], [q[4] for q in out["rivals"]]
    out["rival_K_min"], out["rival_K_max"] = min(late), max(late)
    out["c11_min"], out["c11_max"] = min(h), max(h)
    return out


def study_beds(c, data):
    """pymrm on three grids: the three beds at the test condition and the collected product."""
    S, tc, kw = 5.0, 1 / 12, dict(stretch=c.stretch, tol=c.newton_tol, backward_tol=1e-8 if c.newton_tol < 1e-6 else None)
    cases = {}
    for k, L, r in (("exp", c.exp, c.re), ("pow", c.pow, c.rp)):
        L2 = exponential(c.K0, c.alpha * c.curve_decay) if k == "exp" and c.curve_decay != 1 else None
        for bed in ("moving", "fluid", "fixed end"):
            A = {"moving": L.mean, "fluid": L.mixed, "fixed end": L.rate}[bed](tc) / S
            cases[f"{bed}, {k}"] = (L, r, S, tc, bed, L2, (A / (1 + A), float(gasoline(1 / (1 + A), r))))
        Sb, *exact = best(L, r, 1 / 6)
        cases[f"collected at the best S, {k}"] = (L, r, Sb, 1 / 6, "collected", None, tuple(exact))
        y, Sh = at_conversion(L, c.re, 1 / 6)
        cases[f"collected at 50 wt%, {k}"] = (L, c.re, Sh, 1 / 6, "collected", None, (0.5, y))
    out = {"beds": []}
    curve, close, orders, selfs, errs, res = [], [], [], [], [], []
    for name, (L, r, S_, t_, bed, L2, exact) in cases.items():
        rr = (r[0] * c.pymrm_K1, r[1])
        v = {n: solve_beds(L, rr, S_, t_, n, bed, L2, **kw) for n in GRIDS}
        rich = 2 * np.array(v[400][:2]) - np.array(v[200][:2])
        res.append(max(q[2] for q in v.values()))
        for j, lab in enumerate(("conversion", "gasoline")):
            e = [v[n][j] - exact[j] for n in GRIDS]
            o = [float(np.log2(abs(a / b))) for a, b in zip(e[:-1], e[1:])]
            s = observed_orders(lambda n: v[n][j], GRIDS)["orders"][-1]
            out["beds"].append((name, lab, exact[j], v[400][j], e[-1], *o, s, rich[j] - exact[j]))
            orders += o
            selfs.append(s)
            errs.append(abs(e[-1]))
            if bed == "collected":
                close.append(abs(rich[j] - exact[j]))
        if bed != "collected":
            curve.append(abs(rich[1] - float(gasoline(1 - rich[0], r))))
    out.update(c3_curve=max(curve), c14_gap=max(close), c13_min=min(orders), c13_max=max(orders),
               self_min=min(selfs), self_max=max(selfs), newton_residual=max(res), err_over_res=min(errs) / max(res))
    return out


def study_unequal(c, data):
    """Moving bed at the test condition with a decay constant of gasoline cracking of its own (no closed form)."""
    out = {"c15_gap": 0.0}
    for t, f, g in (("slow", c.slow, c.ode_slow), ("fast", c.fast, c.ode_fast)):
        ode = moving_ode(c.exp, exponential(c.K0, g * c.alpha), c.re, 5.0, 1 / 12)[1]
        v = {n: solve_beds(c.exp, c.re, 5.0, 1 / 12, n, "moving", exponential(c.K0, f * c.alpha))[1] for n in (200, 400)}
        out[f"unequal_{t}"] = 2 * v[400] - v[200]
        out[f"unequal_{t}_ode"] = ode
        out["c15_gap"] = max(out["c15_gap"], abs(out[f"unequal_{t}"] - ode))
    return out


def study_table2b(c, data):
    """Collected conversion by quadrature against Table 2 (b), at the test condition."""
    lam, A0 = c.alpha / 12, c.K0 / 5
    q = collected(exponential(c.K0, c.alpha * c.alpha_quad), c.re, 5.0, 1 / 12)[0]
    return {"table2b_gap": abs(q - np.log((1 + A0) / (1 + A0 * np.exp(-lam))) / lam)}


STUDIES = {k[6:]: v for k, v in list(globals().items()) if k.startswith("study_")}


def run(c, names, data):
    """Run the named studies for one configuration and merge their results."""
    out = {}
    for k in names:
        out.update(STUDIES[k](c, data))
    return out


def check_rows(c, B, data):
    """The page's value for every row of ``data/check_values.csv``."""
    q = {"y2_printed_eq17_at_zero_conversion": float(gasoline(1.0, c.re, True))}
    for k, r in (("exp", c.re), ("pow", c.rp), ("table3_exp", (.79, .074)), ("table3_pow", (.80, .071)), ("fig11_900F", (.9, .1))):
        if k in ("exp", "pow"):
            q[f"r1_{k}"], q[f"r2_{k}"] = r
        q[f"eps_max_{k}"], q[f"y2_max_{k}"] = optimum(r)
    S, tc = 5.0, 1 / 12
    for k, L, r in (("exp", c.exp, c.re), ("pow", c.pow, c.rp)):
        for bed, K in (("moving", L.mean), ("fluid", L.mixed), ("fixed_end", L.rate)):
            A = float(K(tc)) / S
            q[f"{bed}_{k}_eps"], q[f"{bed}_{k}_y2"] = A / (1 + A), float(gasoline(1 / (1 + A), r))
        q[f"collected_{k}_eps"], q[f"collected_{k}_y2"] = collected(L, r, S, tc)
        q[f"mean_K_5_10min_{k}"] = B[f"c16_{k}"]
    q["unequal_decay_half_y2"], q["unequal_decay_double_y2"] = B["unequal_slow_ode"], B["unequal_fast_ode"]
    for m in RUNS:
        t = f"{m:g}min"
        q[f"collected_max_exp_{t}_S"], q[f"collected_max_exp_{t}_eps"], q[f"collected_max_exp_{t}_y2"] = B[f"best_exp_{m:g}"]
        q[f"loss_exp_{t}"] = B[f"loss_{m:g}"]
        for bed in ("moving", "fluid", "fixed"):
            q[f"Sstar_{bed}_{t}"] = table4(c, bed, m / 60)
        q[f"collected_at_Sstar_{t}"] = B[f"at_table4_{m:g}"][1]
        for a, b in (("exp", "exp"), ("pow", "pow"), ("powr", "pow_r_of_exp")):
            q[f"collected_y2_at_half_{b}_{t}"], q[f"S_at_half_{b}_{t}"] = B[f"half_{a}_{m:g}"]
    Sp, ep, yp = B["best_pow_10"]
    q.update(collected_max_pow_A=c.P0 * 6**c.n / Sp, collected_max_pow_eps=ep, collected_max_pow_y2=yp,
             loss_pow=q["y2_max_pow"] - yp, collected_max_pow_S_10min=Sp, collected_max_pow_ratios_of_exp=B["best_same_r_10"],
             gap_pow_minus_exp_10min=yp - B["c4_10"], tc_cross_exp_pow_min=B["cross_min"],
             sd_fig4_exp_printed=B["sd4_exp"], sd_fig4_pow_printed=B["sd4_pow"],
             moving_law_gap_eps_max=B["c7_eps"], moving_law_gap_y2_max=B["c7_y2"])
    D = points(c, data)["4"]
    for t, k in (("exp", "exponential"), ("pow", "power law"), ("hyp", "decay order 2")):
        f = B["fit4"][k] if k in B["fit4"] else refit(k, D)
        q[f"sd_fig4_{t}_refit"], (q[f"K0_fig4_{t}_refit"], q[f"k_fig4_{t}_refit"]) = f["sd"], f["q"]
        q[f"collected_max_{t}_refit_10min"] = best(f["law"], c.re, 1 / 6)[2]
        if t != "hyp":
            q[f"sd_fig4_{t}_first_order_oil"] = B["first4"][k]
    for p in (1, 2, 4):
        q[f"collected_max_residual{p}pct_10min"] = B[f"res{p}_best"]
    return q

"""Competing devolatilisation reactions of Kobayashi, Howard and Sarofim (1977), page B3.7.

Kinetics (NumPy, SciPy): weight loss along a prescribed particle temperature, the history-free
bound, linear heating ramps, recovery of a heating time from a drawn curve, and refits of the rate
constants. ``SphereModel`` solves radial conduction with the reactions in one particle with pymrm;
``sphere_series`` is the exact temperature series with the same kinetics.

Units: s, K, cal/mol; yields are fractions of the dry-ash-free coal.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.linalg.blas import dtbsv
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import exp1, exprel

from pymrm import NumJac, construct_div, construct_grad, newton
from pymrm.checks import find_roots

R_GAS = 1.987204  # cal/mol/K
T_REF = 1700.0    # K, the rate constants are fitted as ln k at this temperature
FURNACE = (1000, 1260, 1510, 1740, 1940, 2100)
COALS = ("lignite", "bituminous")


@dataclass(frozen=True)
class Pair:
    """Two reactions: yields ``a``, factors ``B`` (1/s) and energies ``E`` (cal/mol)."""

    a1: float = 0.3
    E1: float = 25e3
    B1: float = 2e5
    a2: float = 1.0
    E2: float = 40e3
    B2: float = 1.3e7


@dataclass(frozen=True)
class Single:
    """One reaction with a fixed final yield ``V``."""

    V: float = 0.7
    B: float = 6.6e4
    E: float = 25e3


PRINTED = Pair()


@dataclass(frozen=True)
class Config:
    """Everything the studies depend on; a break row changes one field."""

    pair: Pair = PRINTED                 # constants under test
    pair_hist: Pair = PRINTED            # constants the heating times are read with
    single: Single = Single()
    T0: float = 300.0                    # K, start of the particle (CHOSEN)
    eq6_sign: float = 1.0                # sign of the exponent of Eq. 6 as printed
    shape: str = "exp"                   # form of the temperature history (CHOSEN)
    curve_at: tuple = ()                 # (furnace K, K): run one bituminous curve at another temperature
    bound_pair: Pair = PRINTED           # constants of the random-history test
    alphas: tuple = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
    refit: bool = True                   # False: change alpha1 and keep the printed rates
    fast: float = 1e5                    # K/s
    mid: float = 1e4                     # K/s
    slow: float = 1e3                    # K/s (CHOSEN, below the range of the paper)
    consec_refit: bool = True
    exchange: bool = False               # exchange the two schemes, and the two coals, in the comparisons
    pool: tuple = COALS                  # coals of the "pooled" alpha1 search and 6-constant fit
    room: float = 1e-3                   # a fit closer than this to a bound counts as ending on it
    cut: bool = False                    # keep the symbols cut by an axis
    replicate_gap: float = 1e-3          # s
    plateau: tuple = (25e-3, 45e-3)      # s, bituminous and lignite at 1740 K
    test_T: tuple = (1940.0, 1260.0)     # K, temperatures of the two ramp statements
    test_rate: float = 1e4               # K/s, rate of the first ramp statement
    nu: int = 2                          # 2: sphere
    euler: bool = False                  # backward Euler in every step
    size_factor: float = 1.0             # 2: the diameter used where the radius belongs
    diameter: float = 44e-6              # m, upper mesh opening (usual value, not printed)
    a_th: float = 1e-7                   # m2/s, thermal diffusivity (CHOSEN)
    lag_Lam: float = 1.0                 # Lam at which the largest temperature difference is quoted
    pair_ode: Pair = PRINTED             # constants of the ODE routes only
    tau_companion: float = 1.0           # factor on the heating time of the companion solve


# ---------------------------------------------------------------------- rates and closed forms
def arrhenius(B, E, T):
    """First-order rate constant, 1/s."""
    return B * np.exp(-E / (R_GAS * T))


def rates(T, p):
    """Both rate constants of ``p`` at temperature ``T``."""
    return arrhenius(p.B1, p.E1, T), arrhenius(p.B2, p.E2, T)


def selectivity(T, p):
    """Yield of coal that reacts at the constant temperature ``T``."""
    k1, k2 = rates(T, p)
    return (p.a1 * k1 + p.a2 * k2) / (k1 + k2)


def share_reaction_2(T, p):
    """Part of the volatiles that reaction 2 makes at ``T``."""
    k1, k2 = rates(T, p)
    return p.a2 * k2 / (p.a1 * k1 + p.a2 * k2)


# codehealth: allow params -- function and bracket
def one_root(f, lo, hi, **kw):
    """The root of ``f`` on ``[lo, hi]``; raises unless the scan finds exactly one."""
    found = find_roots(f, lo, hi, **kw)
    if len(found["roots"]) != 1 or found["failed"]:
        raise RuntimeError(f"expected one root on [{lo}, {hi}]: {found}")
    return float(found["roots"][0])


def isothermal_loss(T, t, p, sign=1.0):
    """Weight loss at constant ``T``; ``sign=-1`` is Eq. 6 with its exponent as printed."""
    k = sum(rates(T, p))
    return selectivity(T, p) * sign * -np.expm1(-sign * k * t)


def bound_single(T, t, s):
    """Largest loss of the single reaction at time ``t`` for temperatures up to ``T``."""
    return s.V * -np.expm1(-arrhenius(s.B, s.E, T) * t)


# ---------------------------------------------------------------------- weight loss along a history
_GAUSS2 = 0.5 + np.array([-0.5, 0.5]) / np.sqrt(3.0)


# codehealth: allow params -- the terms of the history formula
def temperature(t, Tf, tau, shape="exp", m=1.0, T0=300.0):
    """Particle temperature: exponential approach (``exp``) or constant rate then hold (``ramp``)."""
    if shape == "exp":
        return Tf - (Tf - T0) * np.exp(-(t / tau) ** m)
    if shape == "ramp":
        return np.minimum(T0 + (Tf - T0) * t / tau, Tf)
    raise ValueError(shape)


class TimeGrid:
    """Uniform steps with two Gauss points per step."""

    def __init__(self, t_end=0.2, n=2000):
        self.h = t_end / n
        self.t = np.linspace(0.0, t_end, n + 1)
        self.nodes = self.t[:-1] + _GAUSS2[:, None] * self.h  # (2, n)


def loss_competing(T, h, p):
    """Eq. 6 (minus sign restored) at the step ends; ``T`` has shape (..., 2, n)."""
    k1, k2 = (k.mean(-2) for k in rates(T, p))
    K = np.cumsum((k1 + k2) * h, axis=-1)
    C = np.concatenate([np.ones(K.shape[:-1] + (1,)), np.exp(-K)], axis=-1)
    y = (p.a1 * k1 + p.a2 * k2) / np.maximum(k1 + k2, 1e-300)
    W = np.zeros_like(C)
    W[..., 1:] = np.cumsum(y * -np.diff(C, axis=-1), axis=-1)
    return W


def loss_single(T, h, s):
    """Eqs. 1 and 2 at the step ends."""
    k = arrhenius(s.B, s.E, T).mean(-2)
    W = np.zeros(k.shape[:-1] + (k.shape[-1] + 1,))
    W[..., 1:] = s.V * -np.expm1(-np.cumsum(k * h, axis=-1))
    return W


def loss_consecutive(T, h, p):
    """C -> a1 V + (1 - a1) R1, R1 -> a2 V + (1 - a2) R2 (CHOSEN stoichiometry of the scheme of p. 424).

    The intermediate obeys r[i+1] = r[i] exp(-k2 h) + q[i], exact for rates constant in a step; the
    recursion is one banded triangular solve.
    """
    k1, k2 = (k.mean(-2) for k in rates(T, p))
    n = k1.shape[-1]
    C = np.ones(k1.shape[:-1] + (n + 1,))
    C[..., 1:] = np.exp(-np.cumsum(k1 * h, axis=-1))
    # (exp(-k1 h) - exp(-k2 h))/(k2 - k1), written so that it stays exact where the rates cross
    made = h * np.exp(-np.minimum(k1, k2) * h) * exprel(-np.abs(k2 - k1) * h)
    q = np.zeros_like(C)
    q[..., 1:] = (1.0 - p.a1) * C[..., :-1] * k1 * made
    band = np.zeros((2, C.size))
    band[0] = 1.0
    sub = np.zeros_like(C)
    sub[..., :-1] = -np.exp(-k2 * h)
    band[1] = sub.ravel()
    r = dtbsv(1, np.asfortranarray(band), q.ravel(), lower=1).reshape(C.shape)
    return p.a1 * (1.0 - C) + p.a2 * ((1.0 - p.a1) * (1.0 - C) - r)


LOSS = {"compete": loss_competing, "single": loss_single, "consec": loss_consecutive}


# codehealth: allow params -- one case of the ODE check
def loss_ode(kind, Tf, tau, times, p, T0=300.0, rtol=1e-11):
    """The same loss by an adaptive ODE solver, at ``times``."""
    def rhs(t, y):
        T = temperature(t, Tf, tau, T0=T0)
        if kind == "single":
            return [p.V * arrhenius(p.B, p.E, T) * (1.0 - y[0] / p.V)]
        k1, k2 = rates(T, p)
        if kind == "compete":
            return [(p.a1 * k1 + p.a2 * k2) * y[1], -(k1 + k2) * y[1]]
        return [p.a1 * k1 * y[1] + p.a2 * k2 * y[2], -k1 * y[1], (1 - p.a1) * k1 * y[1] - k2 * y[2]]
    y0 = {"single": [0.0], "compete": [0.0, 1.0], "consec": [0.0, 1.0, 0.0]}[kind]
    s = solve_ivp(rhs, (0.0, times[-1]), y0, method="DOP853", rtol=rtol, atol=1e-14, t_eval=times)
    if s.status != 0:
        raise RuntimeError(s.message)
    return s.y[0]


# ---------------------------------------------------------------------- linear heating
_X8, _W8 = np.polynomial.legendre.leggauss(8)


def rate_integral(T, p):
    """Integral of k1 + k2 over temperature, by the exponential integral E1."""
    out = 0.0
    for B, E in ((p.B1, p.E1), (p.B2, p.E2)):
        a = E / R_GAS
        out = out + B * (T * np.exp(-a / T) - a * exp1(a / T))
    return out


# codehealth: allow params -- ramp, kinetics and quadrature
def ramp_yield(beta, Tf, p, T0=300.0, panels=400):
    """Yield after heating at ``beta`` (K/s) to ``Tf`` and holding there until all coal has reacted."""
    e = np.linspace(T0, Tf, panels + 1)
    hw = 0.5 * (e[1] - e[0])
    T = 0.5 * (e[:-1] + e[1:])[:, None] + hw * _X8
    S0 = rate_integral(T0, p)
    k1, k2 = rates(T, p)
    C = np.exp(-(rate_integral(T, p) - S0) / beta)
    made = ((p.a1 * k1 + p.a2 * k2) * C / beta) @ _W8 * hw
    return float(made.sum() + selectivity(Tf, p) * np.exp(-(rate_integral(Tf, p) - S0) / beta))


def ramp_yield_ode(beta, Tf, p, T0=300.0):
    """``ramp_yield`` by an adaptive ODE solver in temperature."""
    def rhs(T, y):
        k1, k2 = rates(T, p)
        return [(p.a1 * k1 + p.a2 * k2) * y[1] / beta, -(k1 + k2) * y[1] / beta]
    s = solve_ivp(rhs, (T0, Tf), [0.0, 1.0], method="LSODA", rtol=1e-11, atol=1e-14)
    if s.status != 0:
        raise RuntimeError(s.message)
    return float(s.y[0, -1] + s.y[1, -1] * selectivity(Tf, p))


def rate_half(Tf, p, T0=300.0):
    """Heating rate at which half of the coal has reacted when the ramp reaches ``Tf``."""
    return float((rate_integral(Tf, p) - rate_integral(T0, p)) / np.log(2.0))


# ---------------------------------------------------------------------- figure 6
SIG_W, SIG_T = 0.005, 0.3e-3   # reading error of the digitisation: weight loss (-) and time (s)
GRID = TimeGrid()


class Fig6:
    """Digitised Fig. 6: drawn curves and symbols, keyed by (coal, furnace temperature)."""

    def __init__(self, curves, points):
        self.curves, self.points = {}, {}
        for (coal, Tf), d in curves.groupby(["coal", "furnace_K"], sort=False):
            self.curves[coal, int(Tf)] = (d["t_ms"].to_numpy() / 1e3,
                                          d["weight_loss_pct_daf"].to_numpy() / 100)
        for (coal, Tf), d in points.groupby(["coal", "furnace_K"], sort=False):
            self.points[coal, int(Tf)] = (d["t_ms"].to_numpy() / 1e3,
                                          d["weight_loss_pct_daf"].to_numpy() / 100,
                                          (d["symbol"] != "cut").to_numpy())
        self.keys = tuple(self.curves)


# codehealth: allow params -- one curve under one reading of its history
def curve_residual(fig, key, tau, p, Tf=None, shape="exp", m=1.0, T0=300.0):
    """Residual of one drawn curve in units of the reading error."""
    t, w = fig.curves[key]
    W = loss_competing(temperature(GRID.nodes, Tf or key[1], tau, shape, m, T0), GRID.h, p)
    slope = np.interp(t, GRID.t, np.gradient(W, GRID.t))
    return (np.interp(t, GRID.t, W) - w) / np.hypot(SIG_W, SIG_T * slope)


TAU_STARTS = (0.003, 0.008, 0.02, 0.05)


# codehealth: allow params -- one curve under one reading of its history
def fit_history(fig, key, p, free=None, Tf=None, shape="exp", T0=300.0):
    """Heating time that returns one drawn curve, by a soft-L1 fit from four starts.

    ``free="Tend"`` also frees the end temperature, ``free="m"`` the exponent of the stretched form.
    """
    Tf = Tf or key[1]
    if free == "Tend":
        def f(x):
            return curve_residual(fig, key, np.exp(x[0]), p, 1e3 * x[1], shape, 1.0, T0)
        extra, lo, hi = [Tf / 1e3], [0.5], [4.0]
    elif free == "m":
        def f(x):
            return curve_residual(fig, key, np.exp(x[0]), p, Tf, shape, np.exp(x[1]), T0)
        extra, lo, hi = [0.0], [-1.5], [1.5]
    else:
        def f(x):
            return curve_residual(fig, key, np.exp(x[0]), p, Tf, shape, 1.0, T0)
        extra, lo, hi = [], [], []
    best = min((least_squares(f, [np.log(q)] + extra, loss="soft_l1",
                              bounds=([np.log(2e-4)] + lo, [np.log(0.3)] + hi)) for q in TAU_STARTS),
               key=lambda s: s.cost)
    z = np.abs(f(best.x))
    out = {"tau": float(np.exp(best.x[0])), "cost": float(best.cost), "median": float(np.median(z))}
    if free == "Tend":
        out["Tend"] = 1e3 * float(best.x[1])
    if free == "m":
        out["m"] = float(np.exp(best.x[1]))
    return out


@lru_cache(maxsize=None)
# codehealth: allow params -- cache key
def all_histories(fig, p, free=None, shape="exp", T0=300.0):
    """``fit_history`` for the twelve curves."""
    return {k: fit_history(fig, k, p, free, None, shape, T0) for k in fig.keys}


@lru_cache(maxsize=None)
def history_temperatures(fig, name):
    """Temperatures at the Gauss points under one reading of the histories, read with the printed constants."""
    if name == "stretched":
        q = all_histories(fig, PRINTED, "m")
        return {k: temperature(GRID.nodes, k[1], v["tau"], m=v["m"]) for k, v in q.items()}
    if name == "ramp":
        q = all_histories(fig, PRINTED, None, "ramp")
        return {k: temperature(GRID.nodes, k[1], v["tau"], "ramp") for k, v in q.items()}
    f = {"exp": 1.0, "tau x 0.7": 0.7, "tau x 1.3": 1.3}[name]
    q = all_histories(fig, PRINTED)
    return {k: temperature(GRID.nodes, k[1], f * v["tau"]) for k, v in q.items()}


HISTORIES = ("exp", "stretched", "tau x 0.7", "tau x 1.3")   # the four readings of the verdicts


class Symbols:
    """The symbols not cut by an axis, for a choice of series, under one reading of the histories."""

    # codehealth: allow params -- the selection of symbols
    def __init__(self, fig, history="exp", coals=COALS, drop=(), cut=False, t_min=0.0):
        self.keys = [k for k in fig.keys if k[0] in coals and k not in drop
                     and (cut or fig.points[k][2].any())]
        self.T = np.stack([history_temperatures(fig, history)[k] for k in self.keys])
        row, t, w = [], [], []
        for i, k in enumerate(self.keys):
            tt, ww, whole = fig.points[k]
            use = (whole | cut) & (tt >= t_min)
            row += [i] * int(use.sum())
            t += list(tt[use])
            w += list(ww[use])
        self.row, self.t, self.w = np.array(row), np.array(t), np.array(w)
        self.i = np.minimum((self.t / GRID.h).astype(int), GRID.t.size - 2)
        self.f = self.t / GRID.h - self.i

    def residual(self, kind, p):
        """Calculated minus measured weight loss, one number per symbol."""
        W = LOSS[kind](self.T, GRID.h, p)
        return W[self.row, self.i] * (1 - self.f) + W[self.row, self.i + 1] * self.f - self.w

    def rms(self, kind, p):
        """Root mean square of ``residual``."""
        return rms(self.residual(kind, p))


def rms(r):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(r))))


# x = ln k1(1700 K), E1/1e4, ln k2(1700 K), E2/1e4 (, alpha1, alpha2)
STARTS = {
    ("compete", 4): ((4.8, 2.5, 4.5, 4.0), (4.0, 1.0, 4.0, 3.0)),
    ("consec", 4): ((5.0, 2.5, 3.5, 4.0), (9.0, 7.0, 3.0, 2.4), (5.0, 3.0, 3.0, 3.0)),
    ("compete", 6): ((4.8, 2.5, 4.5, 4.0, 0.3, 1.0), (4.0, 1.0, 4.0, 2.0, 0.05, 0.7),
                     (4.0, 2.0, 4.0, 8.0, 0.4, 0.7)),
    ("consec", 6): ((5.0, 2.5, 3.5, 4.0, 0.3, 1.0), (9.0, 7.5, 4.0, 3.0, 0.27, 0.45),
                    (5.0, 3.0, 4.0, 6.0, 0.38, 0.4)),
}
_LO = np.array([-3.0, 0.1, -3.0, 0.1, 0.0, 0.0])
_HI = np.array([25.0, 10.0, 25.0, 15.0, 1.0, 1.0])
_LO_WIDE = np.array([-10.0, 1e-4, -10.0, 1e-4, 0.0, 0.0])   # E from 1 cal/mol to 400 kcal/mol
_HI_WIDE = np.array([60.0, 40.0, 60.0, 40.0, 1.0, 1.0])


def unpack(x, a1=None, a2=1.0):
    """Fit variables to a ``Pair``."""
    E1, E2 = 1e4 * x[1], 1e4 * x[3]
    if len(x) == 6:
        a1, a2 = x[4], x[5]
    return Pair(float(a1), float(E1), float(np.exp(x[0] + E1 / (R_GAS * T_REF))),
                float(a2), float(E2), float(np.exp(x[2] + E2 / (R_GAS * T_REF))))


# codehealth: allow params -- a fit and its options
def fit_rates(sym, kind, n=4, a1=0.3, a2=1.0, starts=None, wide=False, tol=1e-8):
    """Unweighted least squares on the symbols from several starts; the lowest rms is kept.

    Returns the pair, its rms, the rms from each start, the variables and their smallest distance to
    a bound of ln k or E.
    """
    lo, hi = (_LO_WIDE[:n], _HI_WIDE[:n]) if wide else (_LO[:n], _HI[:n])
    fits = [least_squares(lambda x: sym.residual(kind, unpack(x, a1, a2)), x0,
                          bounds=(lo, hi), x_scale=np.maximum(np.abs(x0), 0.3),
                          ftol=tol, xtol=tol, gtol=tol)
            for x0 in (starts or STARTS[kind, n])]
    best = min(fits, key=lambda s: s.cost)
    room = float(np.min(np.minimum(best.x - lo, hi - best.x)[:4]))
    return {"pair": unpack(best.x, a1, a2), "rms": rms(best.fun), "x": tuple(best.x), "room": room,
            "starts": [rms(s.fun) for s in fits]}


@lru_cache(maxsize=None)
# codehealth: allow params -- cache key
def cached_fit(fig, kind, n=4, a1=0.3, history="exp", coals=COALS, drop=(), warm=False, wide=False,
               a2=1.0):
    """``fit_rates`` on a selection of series.

    ``warm`` adds the solution of the undropped selection as a start; ``wide`` widens the bounds and adds the
    solution within the normal bounds. A fit that a verdict on the recovered histories rests on (both coals
    together with alpha1 up to 0.5, or one coal at alpha1 = 0.3) raises when it ends on a bound of ln k or E; for the other fits
    ``study_bound_hits`` counts them.
    """
    starts = STARTS[kind, n]
    if warm or wide:
        starts = (cached_fit(fig, kind, n, a1, history, coals, drop if wide else (), False, False, a2)["x"],) + starts
    out = fit_rates(Symbols(fig, history, coals, drop), kind, n, a1, a2, starts=starts, wide=wide)
    fatal = n == 4 and history == "exp" and not wide and a2 == 1.0 and (a1 == 0.3 or (coals == COALS and a1 <= 0.5))
    if fatal and out["room"] < 1e-3:
        raise RuntimeError(f"fit on a bound: {kind} {a1} {history} {coals} {drop} {out}")
    return out


# ---------------------------------------------------------------------- particle with radial conduction
class SphereModel:
    """One coal sphere: radial conduction and two competing reactions, solved with pymrm.

    Unknowns (n, 3): theta = (T - T0)/(Tf - T0), unreacted coal C, loss W. Radius in particle radii,
    time in heating times tau; ``Lam`` = Rp^2/(a_th tau). The surface follows 1 - exp(-t).
    """

    # codehealth: allow params -- the sphere and its grid
    def __init__(self, Tf, tau, Lam, p=PRINTED, T0=300.0, n=40, nu=2):
        self.shape, self.n = (n, 3), n
        self.Tf, self.tau, self.p, self.T0 = Tf, tau, p, T0
        self.x_f = np.linspace(0.0, 1.0, n + 1)
        # x = 0: d theta/dx = 0 (symmetry). x = 1: theta = surface value, an external unknown (shapes_d).
        # C and W do not move: zero gradient at both ends and zero diffusivity.
        wall = np.array([[1.0, 0.0, 0.0]])
        bc = ({"a": 1.0, "b": 0.0, "d": 0.0}, {"a": 1.0 - wall, "b": wall, "d": 1.0})
        grad, _, grad_wall = construct_grad(self.shape, self.x_f, bc=bc, shapes_d=(None, (1, 3)))
        div = construct_div(self.shape, self.x_f, nu=nu)  # nu = 2: sphere
        D = sp.diags_array(np.tile([1.0 / Lam, 0.0, 0.0], n + 1), format="csc")
        self.L, self.L_wall = div @ D @ grad, div @ D @ grad_wall
        self.eye = sp.eye_array(3 * n, format="csc")
        self.numjac = NumJac(self.shape)
        self.volume = np.diff(self.x_f ** (nu + 1))

    def source(self, u):
        """Reaction terms per heating time."""
        k1, k2 = rates(self.T0 + (self.Tf - self.T0) * u[..., 0], self.p)
        C = self.tau * u[..., 1]
        return np.stack([np.zeros_like(C), -(k1 + k2) * C, (self.p.a1 * k1 + self.p.a2 * k2) * C], axis=-1)

    def boundary(self, t):
        """Surface values at time ``t``."""
        return np.array([-np.expm1(-t), 0.0, 0.0])

    # codehealth: allow params -- one step of the time scheme
    def step_residual(self, u, old, f_old, t, h, w):
        """Residual and Jacobian of one theta step (weight ``w`` on the new level)."""
        s, J = self.numjac(self.source, u.reshape(self.shape))
        f = self.L @ u.ravel() + self.L_wall @ self.boundary(t) + s.ravel()
        return u.ravel() - old - h * (w * f + (1 - w) * f_old), self.eye - h * w * (self.L + J)

    def solve(self, nt, t_end=20.0, euler=False, tol=1e-11):
        """March to ``t_end``: four quarter steps of backward Euler, then Crank-Nicolson."""
        dt = t_end / nt
        u = np.zeros(self.shape)
        u[:, 1] = 1.0
        t = 0.0
        for i, h in enumerate([dt / 4] * 4 + [dt] * (nt - 1)):
            w = 1.0 if (i < 4 or euler) else 0.5
            old = u.ravel().copy()
            f_old = self.L @ old + self.L_wall @ self.boundary(t) + self.source(u).ravel()
            t += h
            s = newton(lambda v: self.step_residual(v, old, f_old, t, h, w), u, tol=tol)
            if not s.success:
                raise RuntimeError(f"newton stopped at t = {t}: {s.message}")
            u = s.x.reshape(self.shape)
        return {"yield": float(self.volume @ u[:, 2]), "coal": float(self.volume @ u[:, 1]), "u": u}


def _collocation(s):
    x, w = np.polynomial.legendre.leggauss(s)
    c, b = 0.5 * (x + 1.0), 0.5 * w
    V = np.vander(c, s, increasing=True)
    powers = c[:, None] ** np.arange(1, s + 1) / np.arange(1, s + 1)
    return c, b, powers @ np.linalg.inv(V)


def reaction_quadrature(T, h, p):
    """Final yield for temperatures ``T`` (..., steps, s) at Gauss points of steps ``h``; order 2 s."""
    _, b, A = _collocation(T.shape[-1])
    k1, k2 = rates(T, p)
    k = k1 + k2
    K = np.zeros(k.shape[:-1])
    K[..., 1:] = np.cumsum(h * (k @ b), axis=-1)[..., :-1]
    C = np.exp(-(K[..., None] + h * k @ A.T))
    return ((p.a1 * k1 + p.a2 * k2) * C @ b * h).sum(-1)


def _series_time(t, q):
    """(exp(-t) - exp(-q t))/(q - 1), regular at q = 1."""
    d = q - 1.0
    safe = np.where(np.abs(d) < 1e-9, 1.0, d)
    return np.exp(-t) * np.where(np.abs(d) < 1e-9, t, -np.expm1(-np.maximum(d * t, -700.0)) / safe)


@lru_cache(maxsize=None)
# codehealth: allow params -- the sphere, its kinetics and the resolution of the series
def sphere_series(Tf, tau, Lam, p=PRINTED, T0=300.0, nr=24, nm=200, nt=600, t_end=30.0):
    """Yield of the sphere from the exact temperature series; ``Lam = 0`` is the isothermal particle."""
    c = _collocation(4)[0]
    h = t_end / nt
    t = (h * (np.arange(nt)[:, None] + c)).ravel()
    if Lam == 0.0:
        th = -np.expm1(-t)[None]
        weight = np.ones(1)
    else:
        xg, wg = np.polynomial.legendre.leggauss(nr)
        x = 0.5 * (xg + 1.0)
        weight = 1.5 * wg * x ** 2
        j = np.arange(1, nm + 1)
        q = (j * np.pi) ** 2 / Lam
        modes = 2.0 * (-1.0) ** (j + 1) * np.sinc(j * x[:, None])
        th = np.maximum(-np.expm1(-t) - modes @ _series_time(t, q[:, None]), 0.0)
    T = (T0 + (Tf - T0) * th).reshape(-1, nt, 4)
    return float(weight @ reaction_quadrature(T, h * tau, p))


def largest_lag(Lam, nm=20000):
    """Largest surface-to-centre difference of theta and its time, a root of the time derivative."""
    j = np.arange(1, nm + 1)
    q, sign = (j * np.pi) ** 2 / Lam, 2.0 * (-1.0) ** (j + 1)
    t = one_root(lambda s: float((sign * (q * np.exp(-q * s) - np.exp(-s)) / (q - 1.0)).sum()), 0.03, 5.0)
    return float((sign * _series_time(t, q)).sum()), t


# ---------------------------------------------------------------------- studies (claims and break rows)
def study_constants(cfg, fig):
    """R1: what the printed constants say."""
    p = cfg.pair
    out = {f"c1_share_{T}": share_reaction_2(T, p) for T in (1000, 1260)}
    out["c1_T_share_1pct"] = one_root(lambda T: share_reaction_2(T, p) - 0.01, 300.0, 1900.0)
    out["r1_T_equal"] = one_root(lambda T: np.log(rates(T, p)[0] / rates(T, p)[1]), 500.0, 5000.0)
    out["r1_T_046"] = one_root(lambda T: selectivity(T, p) - 0.46, 500.0, 5000.0)
    out["c2_printed_sign"] = isothermal_loss(1510.0, 0.02, p, -cfg.eq6_sign)
    out["c2_minus_sign"] = isothermal_loss(1510.0, 0.02, p, cfg.eq6_sign)
    return out


def mean_rate(Tf, tau, part=0.95, T0=300.0):
    """Mean heating rate over the first ``part`` of the rise of the exponential history."""
    return part * (Tf - T0) / (-np.log(1.0 - part) * tau)


def study_histories(cfg, fig):
    """R2: heating times from the drawn curves."""
    p = cfg.pair_hist
    H = dict(all_histories(fig, p, None, cfg.shape, cfg.T0))
    if cfg.curve_at:
        k = ("bituminous", cfg.curve_at[0])
        H[k] = fit_history(fig, k, p, None, cfg.curve_at[1])
    out = {"c3_worst_median": max(v["median"] for v in H.values()),
           "c3_total_cost": sum(v["cost"] for v in H.values()),
           "c5_tau_min_ms": 1e3 * min(v["tau"] for v in H.values()),
           "c5_tau_max_ms": 1e3 * max(v["tau"] for v in H.values())}
    if cfg.shape == "exp":
        E = all_histories(fig, p, "Tend", cfg.shape, cfg.T0)
        dev = {k: abs(v["Tend"] / k[1] - 1.0) for k, v in E.items()}
        out["c4_dev_to_1740"] = max(v for k, v in dev.items() if k[1] <= 1740)
        out["c4_dev_all"] = max(dev.values())
        for a in (0.90, 0.95, 0.99):
            r = [mean_rate(k[1], v["tau"], a, cfg.T0) for k, v in H.items()]
            out[f"c5_rate_min_{a * 100:.0f}"], out[f"c5_rate_max_{a * 100:.0f}"] = min(r), max(r)
        out["c5_lowest"] = min(out[f"c5_rate_min_{a}"] for a in (90, 95, 99))
        out["c5_highest"] = max(out[f"c5_rate_max_{a}"] for a in (90, 95, 99))
        ratio = {T: H["bituminous", T]["tau"] / H["lignite", T]["tau"] for T in FURNACE}
        same = [ratio[T] for T in (1000, 1260, 1510, 2100)]
        out["c6_same_min"], out["c6_same_max"] = min(same), max(same)
        out["c6_fast_max"] = max(ratio[1740], ratio[1940])
    return out


def random_histories(n=300, steps=60, seed=37):
    """Seeded histories with piecewise constant temperature at or below a random furnace temperature."""
    g = np.random.default_rng(seed)
    Tf = g.uniform(1000.0, 2100.0, n)
    T = 300.0 + (Tf[:, None] - 300.0) * g.uniform(0.0, 1.0, (n, steps)) ** g.uniform(0.0, 1.0, (n, 1))
    h = 10.0 ** g.uniform(-5.0, -2.0, (n, 1)) * g.uniform(0.0, 1.0, (n, steps))
    return Tf, T, h


def study_bound(cfg, fig):
    """R3: the history-free bound on all symbols, and the bound on random histories."""
    excess = {k: w - isothermal_loss(k[1], t + SIG_T, cfg.pair) for k, (t, w, _) in fig.points.items()}
    out = {"c7_largest": max(float(v.max()) for v in excess.values()),
           "c7_above": sum(int((v > 0.01).sum()) for v in excess.values()),
           "c7_above_bituminous": sum(int((v > 0.01).sum()) for k, v in excess.items() if k[0] == "bituminous")}
    out["c7_margin"] = min(float(np.abs(v - 0.01).min()) for v in excess.values())
    Tf, T, h = random_histories()
    W = loss_competing(np.stack([T, T], axis=1), h, cfg.bound_pair)[:, 1:]
    out["c8_excess"] = float((W - isothermal_loss(Tf[:, None], np.cumsum(h, axis=1), cfg.bound_pair)).max())
    return out


def study_scores(cfg, fig):
    """R4: printed pair against printed single reaction; scatter of replicates."""
    out = {}
    for name, coals in (("both", COALS), ("lignite", COALS[:1]), ("bituminous", COALS[1:])):
        s = Symbols(fig, "exp", coals, cut=cfg.cut)
        a, b = s.rms("compete", cfg.pair), s.rms("single", cfg.single)
        out[f"c9_pair_{name}"], out[f"c9_single_{name}"], out[f"c9_ratio_{name}"] = a, b, a / b
        out[f"n_{name}"] = s.w.size
    out.update(replicates(fig, cfg.replicate_gap))
    for coal, start in zip(("bituminous", "lignite"), cfg.plateau):
        t, w, _ = fig.points[coal, 1740]
        out[f"r4_1740_{coal}"], out[f"r4_1740_n_{coal}"] = float(w[t >= start].mean()), int((t >= start).sum())
    return out


def replicates(fig, gap):
    """Pooled standard deviation of symbols of one series that follow each other within ``gap``."""
    ss = nu = 0
    for t, w, _ in fig.points.values():
        o = np.argsort(t, kind="stable")
        group = np.cumsum(np.r_[0, np.diff(t[o]) > gap])
        for j in range(group[-1] + 1):
            v = w[o][group == j]
            ss, nu = ss + float(((v - v.mean()) ** 2).sum()), nu + v.size - 1
    return {"r4_scatter": np.sqrt(ss / nu), "r4_scatter_dof": nu}


# codehealth: allow params -- the selection of a refit
def refit(cfg, fig, a1, history="exp", coals=COALS, drop=()):
    """Competing scheme with ``a1`` given and four rate constants refitted (or the printed ones kept)."""
    if not cfg.refit:
        p = replace(PRINTED, a1=a1)
        return {"pair": p, "rms": Symbols(fig, history, coals, drop).rms("compete", p)}
    return cached_fit(fig, "compete", 4, a1, history, coals, *((drop, True) if drop else ()))


def study_refits(cfg, fig):
    """R5 and R6: refits with alpha1 given, and what they say about the heating rate."""
    printed = Symbols(fig).rms("compete", PRINTED)
    fits = {a: refit(cfg, fig, a) for a in cfg.alphas}
    out = {"c10_ratio_max": max(f["rms"] for f in fits.values()) / printed,
           "c10_ratio_min": min(f["rms"] for f in fits.values()) / printed}
    for name, rate in (("fast", cfg.fast), ("mid", cfg.mid), ("slow", cfg.slow)):
        y = [ramp_yield(rate, 2100.0, f["pair"]) for f in fits.values()]
        out[f"c11_{name}_min"], out[f"c11_{name}_max"] = min(y), max(y)
        out[f"c11_{name}_spread"] = max(y) - min(y)
    return out


OTHER_YIELDS = tuple((a1, a2) for a2 in (0.65, 0.8) for a1 in (0.0, 0.3, 0.5))


def refits_other_yields(cfg, fig):
    """Competing refits with alpha2 below 1, and with both yields free (key ``"free"``)."""
    fits = {}
    for a1, a2 in OTHER_YIELDS:
        if cfg.refit:
            fits[a1, a2] = cached_fit(fig, "compete", 4, a1, "exp", COALS, (), False, False, a2)
        else:
            p = replace(PRINTED, a1=a1, a2=a2)
            fits[a1, a2] = {"pair": p, "rms": Symbols(fig).rms("compete", p)}
    fits["free"] = cached_fit(fig, "compete", 6, 0.3, "exp", COALS)
    return fits


def study_other_yields(cfg, fig):
    """R5 and R6: the ranges of ``study_refits`` when alpha2 may differ from 1 as well."""
    fits = [refit(cfg, fig, a) for a in cfg.alphas] + list(refits_other_yields(cfg, fig).values())
    out = {"r5_other_ratio_max": max(f["rms"] for f in fits) / Symbols(fig).rms("compete", PRINTED)}
    for name, rate in (("fast", cfg.fast), ("mid", cfg.mid), ("slow", cfg.slow)):
        y = [ramp_yield(rate, 2100.0, f["pair"]) for f in fits]
        out[f"r6_other_{name}_min"], out[f"r6_other_{name}_max"] = min(y), max(y)
    return out


def study_deletions(cfg, fig):
    """R5: the same comparison with one series left out, for every alpha1."""
    out = {}
    for a in cfg.alphas:
        for k in Symbols(fig).keys:
            out[a, k] = refit(cfg, fig, a, drop=(k,))["rms"] / Symbols(fig, drop=(k,)).rms("compete", PRINTED)
    return {"c10_deletion_max": max(out.values())}


def best_alpha(fig, coals):
    """alpha1 in [0, 0.5] with the lowest rms, and the largest alpha1 within 5 % of that rms."""
    @lru_cache(maxsize=None)
    def f(a):
        return cached_fit(fig, "compete", 4, float(a), "exp", coals)["rms"]
    grid = np.linspace(0.0, 0.5, 11)
    v = np.array([f(a) for a in grid])
    i = int(v.argmin())   # scan only; an interior minimum is refined below
    turns = int((np.diff(np.sign(np.diff(v))) != 0).sum())
    best = grid[i]
    if 0 < i < grid.size - 1:
        if turns != 1:
            raise RuntimeError(f"rms has {turns} turning points in alpha1: {v}")
        best = minimize_scalar(f, bounds=(grid[i - 1], grid[i + 1]), method="bounded",
                               options={"xatol": 1e-4}).x
    low = f(best)
    edge = one_root(lambda a: f(a) / low - 1.05, best, 0.5, n_scan=5, xtol=1e-4)
    return {"best": float(best), "rms": low, "edge": edge}


def study_alpha(cfg, fig):
    """R5: preferred alpha1 per coal (the config can exchange the coals)."""
    order = COALS[::-1] if cfg.exchange else COALS
    out = {}
    for name, coals in (("both", cfg.pool), ("lignite", order[:1]), ("bituminous", order[1:])):
        q = best_alpha(fig, coals)
        out[f"r5_best_{name}"], out[f"r5_edge_{name}"] = q["best"], q["edge"]
        if name != "both":
            for a in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
                out[f"r5_rms_{name}_{10 * a:.0f}"] = cached_fit(fig, "compete", 4, a, "exp", coals)["rms"]
    return out


def tabulated_fits():
    """The 4-constant fits of the page's tables, as arguments of ``cached_fit``."""
    fits = [("compete", 4, a, "exp", c) for a in Config().alphas for c in (COALS, COALS[:1], COALS[1:])]
    fits += [(kind, 4, 0.3, h, c) for kind in ("compete", "consec") for h in HISTORIES
             for c in (COALS, COALS[:1], COALS[1:])]
    return tuple(dict.fromkeys(fits))


def study_bound_hits(cfg, fig):
    """R5: how many of the tabulated fits end on a bound of ln k or E."""
    room = [cached_fit(fig, *q)["room"] for q in tabulated_fits()]
    return {"r5_hits": sum(r < cfg.room for r in room), "r5_fits": len(room),
            "r5_hits_margin": min(abs(r - cfg.room) for r in room)}


def study_consecutive(cfg, fig):
    """R5: consecutive against competing, four constants each, under four readings of the histories."""
    ratios = {}
    for h in HISTORIES:
        for name, coals in (("both", COALS), ("lignite", COALS[:1]), ("bituminous", COALS[1:])):
            s = Symbols(fig, h, coals)
            a = (cached_fit(fig, "consec", 4, 0.3, h, coals)["rms"] if cfg.consec_refit
                 else s.rms("consec", PRINTED))
            b = cached_fit(fig, "compete", 4, 0.3, h, coals)["rms"]
            ratios[h, name] = b / a if cfg.exchange else a / b
    out = {"c12_ratio_max": max(ratios.values()), "c12_ratio_min": min(ratios.values()),
           "c12_ratio_both": ratios["exp", "both"], "c12_ratio_lignite": ratios["exp", "lignite"],
           "c12_ratio_bituminous": ratios["exp", "bituminous"],
           "c12_ratio_both_max": max(v for k, v in ratios.items() if k[1] == "both")}
    for name, coals in (("both", COALS), ("lignite", COALS[:1])):
        a, b = (cached_fit(fig, k, 4, 0.3, "tau x 1.3", coals, (), False, True)["rms"] for k in ("consec", "compete"))
        out[f"c12_slow_{name}"] = ratios["tau x 1.3", name]
        out[f"c12_slow_wide_{name}"] = b / a if cfg.exchange else a / b
    q = cached_fit(fig, "consec", 6, 0.3, "exp", cfg.pool)
    f = q["pair"]
    out["r5_consec6_rms"] = q["rms"]
    out["r5_consec6_final"] = f.a1 + (1 - f.a1) * f.a2
    out["r5_best_over_scatter"] = q["rms"] / replicates(fig, cfg.replicate_gap)["r4_scatter"]
    return out


def study_left_out(cfg, fig):
    """R5: rms of the symbols at one furnace temperature, predicted by fits to the other five."""
    better, margin = 0, []
    for T in FURNACE:
        drop = tuple(k for k in fig.keys if k[1] == T)
        test = Symbols(fig, drop=tuple(k for k in fig.keys if k[1] != T))
        a, b = (test.rms(s, cached_fit(fig, s, 4, 0.3, "exp", COALS, drop)["pair"]) for s in ("consec", "compete"))
        better += (b < a) if cfg.exchange else (a < b)
        margin.append(abs(a / b - 1.0))
    return {"r5_left_out_better": int(better), "r5_left_out_margin": min(margin)}


def study_ramps(cfg, fig):
    """R6: heating rate against final temperature with the constants under test."""
    p = cfg.pair
    hot, cool = cfg.test_T
    return {"c13_hot": abs(ramp_yield(cfg.test_rate, hot, p) - ramp_yield(cfg.test_rate, 2100.0, p)),
            "c13_cool": ramp_yield(1e5, cool, p) - ramp_yield(1e4, cool, p),
            "r6_fast": ramp_yield(cfg.fast, 2100.0, p), "r6_mid": ramp_yield(cfg.mid, 2100.0, p),
            "r6_slow": ramp_yield(cfg.slow, 2100.0, p)}


SPHERES = {2100: 2.95e-3, 1740: 4.64e-3, 1510: 25.8e-3}   # furnace K: heating time s, rounded from R2
LADDER = (10, 20, 40)


@lru_cache(maxsize=None)
# codehealth: allow params -- cache key
def sphere_yield(Lam, n, nu=2, euler=False, tau_factor=1.0, tol=1e-11):
    """Yield of ``SphereModel`` at 2100 K on ``n`` cells with 20 ``n`` steps."""
    return SphereModel(2100, SPHERES[2100] * tau_factor, Lam, n=n, nu=nu).solve(20 * n, euler=euler, tol=tol)["yield"]


def study_sphere(cfg, fig):
    """R7: finite volumes against the exact series at Lam = 10."""
    y = np.array([sphere_yield(10.0, n, cfg.nu, cfg.euler) for n in LADDER])
    err = y - sphere_series(2100, SPHERES[2100], 10.0)
    order = np.log2(np.abs(err[:-1] / err[1:]))
    loose = sphere_yield(10.0, 40, cfg.nu, cfg.euler, cfg.tau_companion, 1e-9)
    return {"c14_order_min": order.min(), "c14_order_max": order.max(),
            "c14_self": np.log2(abs((y[0] - y[1]) / (y[1] - y[2]))),
            "c15_gap": abs(err[-1]), "c15_tolerance": abs(y[-1] - loose)}


def study_size(cfg, fig):
    """R7: yield lost to radial conduction at the size of the paper, and the size that loses 0.01."""
    tau = SPHERES[2100]
    f = cfg.size_factor
    Lam = (0.5 * cfg.diameter) ** 2 / (cfg.a_th * tau)
    out = {"c16_Lam": Lam, "c16_lag_K": 1800.0 * largest_lag(Lam)[0],
           "c16_lag_K_Lam1": 1800.0 * largest_lag(cfg.lag_Lam)[0],
           "c16_loss": sphere_series(2100, tau, 0.0) - sphere_series(2100, tau, Lam)}
    for T, tau in SPHERES.items():
        iso = sphere_series(T, tau, 0.0)
        out[f"c17_Lam_{T}"] = f ** 2 * one_root(
            lambda L: iso - sphere_series(T, tau, L) - 0.01, 5.0, 25.0, n_scan=8, xtol=1e-6)
    lims = [out[f"c17_Lam_{T}"] for T in SPHERES]
    out["c17_min"], out["c17_max"] = min(lims), max(lims)
    out["c17_size_um"] = 2e6 / f * np.sqrt(out["c17_Lam_2100"] * cfg.a_th * SPHERES[2100])
    return out


def study_routes(cfg, fig):
    """The Gauss sums and the exponential integral against adaptive ODE solvers."""
    times = np.array([0.05, 0.10, 0.20])
    T = temperature(GRID.nodes, 1510.0, 0.0258)
    ix = np.rint(times / GRID.h).astype(int)
    step = max(float(np.abs(LOSS[k](T, GRID.h, PRINTED)[ix] - loss_ode(k, 1510.0, 0.0258, times, cfg.pair_ode)).max())
               for k in ("compete", "consec"))
    ramp = max(abs(ramp_yield(b, Tf, PRINTED) - ramp_yield_ode(b, Tf, cfg.pair_ode))
               for b, Tf in ((1e3, 2100.0), (1e4, 1510.0), (1e5, 2100.0)))
    return {"v_ode_gap": step, "v_ramp_gap": ramp, "id_final_yield": final_yield_spread(PRINTED)}


def final_yield_spread(p):
    """Consecutive scheme held to completion after fast and slow heating: distance to a1 + (1 - a1) a2."""
    g = TimeGrid(4.0, 8000)
    T = np.stack([temperature(g.nodes, Tf, tau) for Tf, tau in ((2100.0, 0.003), (2100.0, 0.3), (1740.0, 0.05))])
    return float(np.abs(loss_consecutive(T, g.h, p)[:, -1] - (p.a1 + (1.0 - p.a1) * p.a2)).max())


def check_table(fig):
    """Every row of data/check_values.csv from the functions of this module."""
    p, one, c = PRINTED, Single(), {}
    c["k1_1510K"], c["k2_1510K"] = rates(1510.0, p)
    for T in FURNACE:
        c[f"iso_yield_{T}K"], c[f"beta_half_{T}K"] = selectivity(T, p), rate_half(T, p)
    b = run(Config(), ("constants", "histories", "scores", "ramps", "size"), fig)
    c.update({"T_equal_rates_K": b["r1_T_equal"], "T_iso_yield_046_K": b["r1_T_046"],
              "share2_1000K": b["c1_share_1000"], "share2_1260K": b["c1_share_1260"],
              "T_share2_1pct_K": b["c1_T_share_1pct"], "eq6_as_printed_iso_1510K_20ms": b["c2_printed_sign"],
              "bound_pair_1510K_100ms": isothermal_loss(1510.0, 0.1, p),
              "bound_single_1510K_100ms": bound_single(1510.0, 0.1, one),
              "heating_rate_effect_printed": b["r6_fast"] - b["r6_slow"],
              "mean_rate_min_K_per_s": min(0.95 * (k[1] - 300) / (3 * v["tau"]) for k, v in all_histories(fig, p).items()),
              "mean_rate_max_K_per_s": max(0.95 * (k[1] - 300) / (3 * v["tau"]) for k, v in all_histories(fig, p).items()),
              "centre_delay_Lam1_in_tau": -np.log(np.sin(1.0)),
              "max_dT_surface_centre_Lam1_2100K": b["c16_lag_K_Lam1"]})
    T = temperature(GRID.nodes, 1510.0, 0.0258)
    for kind, q in (("compete", p), ("single", one), ("consec", p)):
        W = LOSS[kind](T, GRID.h, q)
        for ms in (50, 100, 200):
            c[f"W_{kind}_1510K_{ms}ms"] = W[round(ms * 1e-3 / GRID.h)]
    for beta, Tf in ((1e3, 1260), (1e3, 2100), (1e4, 1510), (1e4, 2100), (1e5, 1260), (1e5, 1740), (1e5, 2100),
                     (2e5, 2100), (1e6, 2100)):
        c[f"ramp_yield_{beta:.0e}_{Tf}K"] = ramp_yield(beta, Tf, p)
    for Tf, tau in SPHERES.items():
        c[f"lumped_yield_{Tf}K"], c[f"Lam_yield_loss_001_{Tf}K"] = sphere_series(Tf, tau, 0.0), b[f"c17_Lam_{Tf}"]
        for L in (1.0, 10.0, 30.0):
            c[f"sphere_yield_{Tf}K_Lam{L:.0f}"] = sphere_series(Tf, tau, L)
    for k, v in all_histories(fig, p).items():
        c[f"tau_ms_{k[0]}_{k[1]}K"] = 1e3 * v["tau"]
    for name, coals in (("both", COALS), ("lignite", COALS[:1]), ("bituminous", COALS[1:])):
        c[f"rms_printed_pair_{name}"], c[f"rms_printed_single_{name}"] = b[f"c9_pair_{name}"], b[f"c9_single_{name}"]
        c[f"rms_consec4_{name}"] = cached_fit(fig, "consec", 4, 0.3, "exp", coals)["rms"]
        if name != "both":
            c[f"rms_compete4_{name}"] = cached_fit(fig, "compete", 4, 0.3, "exp", coals)["rms"]
    for a in Config().alphas:
        q = cached_fit(fig, "compete", 4, a, "exp", COALS)
        slow, fast = ramp_yield(1e3, 2100.0, q["pair"]), ramp_yield(1e5, 2100.0, q["pair"])
        c.update({f"rms_compete4_a1_{a:.1f}": q["rms"], f"slow_yield_a1_{a:.1f}_1e3_2100K": slow,
                  f"fast_yield_a1_{a:.1f}_1e5_2100K": fast, f"heating_rate_effect_a1_{a:.1f}": fast - slow})
    six = cached_fit(fig, "consec", 6, 0.3, "exp", COALS)
    f = six["pair"]
    c["rms_consec6_both"], c["final_yield_consec6"] = six["rms"], f.a1 + (1 - f.a1) * f.a2
    c["t_schemes_part_010_1260K_s"] = schemes_part(fig)
    return c


def schemes_part(fig, Tf=1260.0, tau=0.0181, apart=0.1):
    """Time (s) at which the refitted schemes (consecutive with 6, competing with 4 constants) differ by ``apart``."""
    six = cached_fit(fig, "consec", 6, 0.3, "exp", COALS)["pair"]
    four = cached_fit(fig, "compete", 4, 0.3, "exp", COALS)["pair"]

    def gap(t):
        g = TimeGrid(t, 4000)
        T = temperature(g.nodes, Tf, tau)
        return float(loss_consecutive(T, g.h, six)[-1] - loss_competing(T, g.h, four)[-1] - apart)
    return one_root(gap, 0.1, 5.0, n_scan=24)


STUDIES = {"constants": study_constants, "histories": study_histories, "bound": study_bound,
           "scores": study_scores, "refits": study_refits, "deletions": study_deletions,
           "other_yields": study_other_yields,
           "alpha": study_alpha, "bound_hits": study_bound_hits, "consecutive": study_consecutive, "left_out": study_left_out,
           "ramps": study_ramps, "sphere": study_sphere, "size": study_size, "routes": study_routes}


def run(cfg, only, fig):
    """Claim values of the named studies under one configuration."""
    out = {}
    for name in only:
        out.update(STUDIES[name](cfg, fig))
    return out

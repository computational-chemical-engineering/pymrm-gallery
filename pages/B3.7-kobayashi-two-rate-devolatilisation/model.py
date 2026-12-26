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
    held_E1: float = 20.0                # kcal/mol, first activation energy held fixed in the fits that test whether the data fix it
    hold_T: float = 1260.0               # K, final temperature of the spread of the refits after a hold to completion
    consec_refit: bool = True
    exchange: bool = False               # exchange the two schemes, and the two coals, in the comparisons
    pool: tuple = COALS                  # coals of the "pooled" alpha1 search and 6-constant fit
    room: float = 1e-3                   # a fit closer than this to a bound counts as ending on it
    cut: bool = False                    # keep the symbols cut by an axis
    replicate_gap: float = 1e-3          # s
    plateau: tuple = (25e-3, 45e-3)      # s, bituminous and lignite at 1740 K
    test_T: tuple = (1940.0, 1260.0)     # K, temperatures of the two ramp statements
    test_rate: float = 1e4               # K/s, rate of the first ramp statement
    long: str = "as drawn"               # the two symbols of Fig. 2: "as drawn", "exchanged", or "" to leave them out of the fits
    limit_history: str = "exp"           # reading of the histories behind the limits of alpha1
    losses: tuple = (0.02, 0.05)         # collection loss of lignite and bituminous coal, upper limits printed on p. 414
    condensed: float = 0.10              # added to the bituminous symbols above 30 % loss: condensed matter, "about 10 percent" (p. 423); the step at 30 % is a choice (p. 418)
    part_T: float = 1260.0               # K, long hold at which the schemes are compared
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


def _check_one_history(table, what):
    """Raise ``ValueError`` when the times of one (coal, furnace_K) series run back, as when two runs share a label."""
    for (coal, Tf), d in table.groupby(["coal", "furnace_K"], sort=False):
        if (d["t_ms"].diff().dropna() < 0).any():
            raise ValueError(f"{what} of ({coal}, {Tf}): the times run back, so two runs may share one furnace_K label; "
                             "give runs to the same temperature at different heating rates different whole numbers")


class Fig6:
    """Digitised Fig. 6: drawn curves and symbols, keyed by (coal, furnace temperature)."""

    def __init__(self, curves, points, long_hold=None):
        _check_one_history(curves, "curves")
        _check_one_history(points, "symbols")
        self.curves, self.points = {}, {}
        self.long = () if long_hold is None else tuple(
            (coal, int(Tf), t / 1e3, w / 100) for coal, Tf, t, w in
            zip(*(long_hold[c] for c in ("coal", "furnace_K", "t_ms", "weight_loss_pct_daf"))))
        for (coal, Tf), d in curves.groupby(["coal", "furnace_K"], sort=False):
            self.curves[coal, int(Tf)] = (d["t_ms"].to_numpy() / 1e3,
                                          d["weight_loss_pct_daf"].to_numpy() / 100)
        for (coal, Tf), d in points.groupby(["coal", "furnace_K"], sort=False):
            self.points[coal, int(Tf)] = (d["t_ms"].to_numpy() / 1e3,
                                          d["weight_loss_pct_daf"].to_numpy() / 100,
                                          (d["symbol"] != "cut").to_numpy())
        self.keys = tuple(self.curves)

    def long_holds(self, mode):
        """The two long-hold symbols of Fig. 2 (coal, furnace K, s, loss); "exchanged" swaps their temperatures."""
        if mode != "exchanged":
            return self.long if mode else ()
        return tuple((c, Tf, t, w) for (c, _, t, w), (_, Tf, _, _) in zip(self.long, self.long[::-1]))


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
    q = all_histories(fig, PRINTED)
    f = float(name[6:]) if name.startswith("tau x ") else 1.0
    return {k: temperature(GRID.nodes, k[1], f * v["tau"]) for k, v in q.items()}


HISTORIES = ("exp", "stretched", "tau x 0.7", "tau x 1.3")   # the four readings of the verdicts


def check_coals(coals):
    """Raise for a coal that is not in ``COALS``."""
    unknown = set(coals) - set(COALS)
    if unknown:
        raise ValueError(f"coal {sorted(unknown)} is not in COALS = {COALS}: set M.COALS to a tuple with your coal names")


def check_times(t):
    """Raise for a symbol later than the end of the time grid."""
    if t.max() > GRID.t[-1]:
        raise ValueError(f"a symbol at {t.max():g} s lies beyond the time grid, which ends at {GRID.t[-1]:g} s: "
                         "set M.GRID = M.TimeGrid(t_end, n) with a later end")


class Symbols:
    """The symbols not cut by an axis, for a choice of series, under one reading of the histories.

    ``long`` adds the two long-hold symbols of Fig. 2; ``lower`` subtracts a loss from the symbols of each coal;
    ``condensed`` is added to the bituminous symbols above 30 % loss. Raises for a coal that is not in ``COALS`` and for a
    symbol later than the end of the time grid ``GRID``.
    """

    # codehealth: allow params -- the selection of symbols
    def __init__(self, fig, history="exp", coals=COALS, drop=(), cut=False, t_min=0.0, long="", lower=(0.0, 0.0),
                 condensed=0.0):
        check_coals(coals)
        self.keys = [k for k in fig.keys if k[0] in coals and k not in drop
                     and (cut or fig.points[k][2].any())]
        self.T = np.stack([history_temperatures(fig, history)[k] for k in self.keys])
        row, t, w = [], [], []
        for i, k in enumerate(self.keys):
            tt, ww, whole = fig.points[k]
            use = (whole | cut) & (tt >= t_min)
            row += [i] * int(use.sum())
            t += list(tt[use])
            w += list(ww[use] - dict(zip(COALS, lower)).get(k[0], 0.0) + condensed * ((ww[use] > 0.30) & (k[0] == "bituminous")))
        for coal, Tf, tt, ww in fig.long_holds(long):
            row.append(self.keys.index((coal, Tf)))
            t.append(tt)
            w.append(ww)
        self.row, self.t, self.w = np.array(row), np.array(t), np.array(w)
        check_times(self.t)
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


def rms_first_energy_held(sym, a1, E1_kcal, tol=1e-8):
    """Lowest rms of the competing scheme (alpha2 = 1) with the first energy held at ``E1_kcal`` and the other three constants fitted."""
    keep = [0, 2, 3]
    held = E1_kcal * 1e3 / 1e4   # the variable is the energy in 1e4 cal/mol

    def full(y):
        return np.array([y[0], held, y[1], y[2]])

    fits = [least_squares(lambda y: sym.residual("compete", unpack(full(y), a1, 1.0)), np.array(x0)[keep],
                          bounds=(_LO[keep], _HI[keep]), x_scale=np.maximum(np.abs(np.array(x0)[keep]), 0.3), ftol=tol, xtol=tol, gtol=tol)
            for x0 in STARTS["compete", 4]]
    return rms(min(fits, key=lambda f: f.cost).fun)


@lru_cache(maxsize=None)
# codehealth: allow params -- cache key
def cached_fit(fig, kind, n=4, a1=0.3, history="exp", coals=COALS, drop=(), warm=False, wide=False,
               a2=1.0, long="", lower=(0.0, 0.0), tol=1e-8, condensed=0.0, strict=True):
    """``fit_rates`` on a selection of series.

    ``warm`` starts from the solution of the undropped selection only; ``wide`` widens the bounds and adds the
    solution within the normal bounds as a start. A fit that a verdict on the recovered histories rests on (both coals
    together with alpha1 up to 0.5, for the consecutive scheme from 0.3, or one coal at alpha1 = 0.3) raises when it ends on a bound of ln k or E; for the other fits
    ``study_bound_hits`` counts them.
    """
    starts = STARTS[kind, n]
    if warm or wide:
        starts = (cached_fit(fig, kind, n, a1, history, coals, drop if wide else (), False, False, a2, tol=tol)["x"],) + starts * wide
    out = fit_rates(Symbols(fig, history, coals, drop, long=long, lower=lower, condensed=condensed), kind, n, a1, a2, starts=starts, wide=wide, tol=tol)
    fatal = strict and n == 4 and history == "exp" and not wide and a2 == 1.0 and (
        a1 == 0.3 or (coals == COALS and (0.3 if kind == "consec" else 0.0) <= a1 <= 0.5))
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


def rise_times(shortest, longest):
    """Times in which the exponential history makes 80, 90 and 95 % of its rise, for the shortest and longest heating time."""
    return {f"c5_time{100 * a:.0f}_{e}_ms": -np.log(1.0 - a) * tau
            for a in (0.80, 0.90, 0.95) for e, tau in (("min", shortest), ("max", longest))}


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
        hot = [v["Tend"] for k, v in E.items() if k[1] == 2100]
        out["c4_Tend_2100_lo"], out["c4_Tend_2100_hi"] = min(hot), max(hot)
        out.update(rise_times(out["c5_tau_min_ms"], out["c5_tau_max_ms"]))
        for a in (0.90, 0.95, 0.99):
            r = [mean_rate(k[1], v["tau"], a, cfg.T0) for k, v in H.items()]
            out[f"c5_rate_min_{a * 100:.0f}"], out[f"c5_rate_max_{a * 100:.0f}"] = min(r), max(r)
        out["c5_lowest"] = min(out[f"c5_rate_min_{a}"] for a in (90, 95, 99))
        rate = {k: mean_rate(k[1], v["tau"], 0.95, cfg.T0) for k, v in H.items()}
        out["c5_rate_to1510_max_95"] = max(v for k, v in rate.items() if k[1] <= 1510)
        out["c5_rate_2100_min_95"] = min(v for k, v in rate.items() if k[1] == 2100)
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


def fit_single(sym):
    """Unweighted least squares of one reaction (final yield, ln k at 1700 K, E) from two starts."""
    def single(x):
        return Single(V=float(x[0]), B=float(np.exp(x[1] + 1e4 * x[2] / (R_GAS * T_REF))), E=1e4 * float(x[2]))
    fits = [least_squares(lambda x: sym.residual("single", single(x)), x0, bounds=([0.1, -5.0, 0.1], [1.0, 25.0, 15.0]))
            for x0 in ((0.7, 4.0, 2.5), (0.6, 4.0, 1.5))]
    best = min(fits, key=lambda q: q.cost)
    return {"single": single(best.x), "rms": rms(best.fun)}


def study_one_reaction(cfg, fig):
    """R4: one reaction with refitted constants, and the heating times at which the printed sets tie."""
    out = {}
    for name, coals in (("both", COALS), ("lignite", COALS[:1]), ("bituminous", COALS[1:])):
        s = Symbols(fig, "exp", coals)
        q = fit_single(s) if cfg.refit else {"single": cfg.single, "rms": s.rms("single", cfg.single)}
        out[f"r4_single_refit_{name}"] = q["rms"]
        if name == "both":
            out["r4_single_refit_V"] = q["single"].V
    out["r4_pair_refit_both"] = refit(cfg, fig, 0.3)["rms"]

    def lead(f):
        s = Symbols(fig, f"tau x {f!r}")
        return s.rms("compete", cfg.pair) / s.rms("single", cfg.single) - 1.0
    out["r4_flip_tau"] = one_root(lambda f: lead(float(f)), 0.7, 1.3, n_scan=7, xtol=1e-6)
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
    out["c10_range"] = out["c10_ratio_max"] / out["c10_ratio_min"] - 1.0
    for name, rate in (("fast", cfg.fast), ("mid", cfg.mid), ("slow", cfg.slow)):
        y = [ramp_yield(rate, 2100.0, f["pair"]) for f in fits.values()]
        out[f"c11_{name}_min"], out[f"c11_{name}_max"] = min(y), max(y)
        out[f"c11_{name}_spread"] = max(y) - min(y)
    for key, Tf in (("hold", cfg.hold_T), ("1400", 1400.0), ("1510", 1510.0)):
        y = [ramp_yield(cfg.fast, Tf, f["pair"]) for f in fits.values()]
        out[f"c11_{key}_spread"] = max(y) - min(y)
    return out


TIGHT = 1e-13   # tolerance of two fits whose rate constants matter, not their rms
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
    out["r6_other_fast_spread"] = out["r6_other_fast_max"] - out["r6_other_fast_min"]
    wide = (cached_fit(fig, "compete", 4, 0.5, "exp", COALS, (), False, True, 0.65, tol=TIGHT)["pair"] if cfg.refit
            else replace(PRINTED, a1=0.5, a2=0.65))
    out["r5_wide_E2"], out["r6_wide_fast"] = round(wide.E2 / 1e3, 1), ramp_yield(cfg.fast, 2100.0, wide)
    return out


def study_losses(cfg, fig):
    """R6: the yield of fast heating when the symbols are lowered by the printed collection losses."""
    y = [ramp_yield(cfg.fast, 2100.0, cached_fit(fig, "compete", 4, a, "exp", COALS, lower=cfg.losses, tol=TIGHT)["pair"])
         for a in cfg.alphas]
    return {"r6_loss_fast_min": min(y), "r6_loss_fast_max": max(y)}


def study_condensed(cfg, fig):
    """R4 and R6: the printed sets, and the yield of fast heating, with the bituminous symbols raised for condensed matter."""
    y = [ramp_yield(cfg.fast, 2100.0, cached_fit(fig, "compete", 4, a, "exp", COALS, tol=TIGHT, condensed=cfg.condensed)["pair"])
         for a in cfg.alphas]
    s = Symbols(fig, coals=COALS[1:], condensed=cfg.condensed)
    # rounded to 1e-4: the refits stop at a flat minimum and their yields scatter by about 1e-5 across BLAS kernels
    return {"r6_cond_fast_min": round(min(y), 4), "r6_cond_fast_max": round(max(y), 4),
            "r4_cond_ratio_bituminous": s.rms("compete", cfg.pair) / s.rms("single", cfg.single)}


def study_alpha_limit(cfg, fig):
    """R6: how far alpha1 can rise before the statements on the refits to both coals turn."""
    h = cfg.limit_history
    printed = Symbols(fig, h).rms("compete", PRINTED)

    def fit(a, wide=False):
        return cached_fit(fig, "compete", 4, float(a), h, COALS, (), False, wide)

    def fast(a):
        return ramp_yield(cfg.fast, 2100.0, fit(a)["pair"])
    grid = np.linspace(0.0, 0.6, 13)
    y = np.array([fast(a) for a in grid])
    i = int(y.argmin())   # scan only; refined below
    if not 0 < i < grid.size - 1 or (np.diff(np.sign(np.diff(y))) != 0).sum() != 1:
        raise RuntimeError(f"no single interior minimum of the fast yield: {y}")
    low = minimize_scalar(fast, bounds=(grid[i - 1], grid[i + 1]), method="bounded", options={"xatol": 1e-4})
    # the minimum is flat and the fits stop at 1e-8: locations are given to the digits they are determined to
    return {"r6_low_alpha": round(float(low.x), 3), "r6_low_fast": float(low.fun),
            "r6_alpha_spread": one_root(lambda a: fast(a) - low.fun - 0.04, low.x, 0.7, n_scan=7, xtol=1e-4),
            "r5_alpha_tie": one_root(lambda a: fit(a)["rms"] / printed - 1.0, 0.5, 0.8, n_scan=5, xtol=1e-4),
            # ln k2 at 1700 K reaches its lower bound; located with the wide bounds
            "r5_alpha_bound": round(one_root(lambda a: fit(a, True)["x"][2] - _LO[2], 0.4, 0.585, n_scan=5, xtol=1e-4), 4)}


def study_deletions(cfg, fig):
    """R5: the same comparison with one series left out, for every alpha1."""
    out = {}
    for a in cfg.alphas:
        for k in Symbols(fig).keys:
            out[a, k] = refit(cfg, fig, a, drop=(k,))["rms"] / Symbols(fig, drop=(k,)).rms("compete", PRINTED)
    return {"c10_deletion_max": max(out.values())}


def best_alpha(fig, coals):
    """alpha1 in [0, 0.5] with the lowest rms, the range within 5 % of that rms, and the ratio to it at 0."""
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
    low_edge = one_root(lambda a: f(a) / low - 1.05, 0.0, best, n_scan=5, xtol=1e-4) if f(0.0) > 1.05 * low else 0.0
    return {"best": float(best), "rms": low, "edge": edge, "low_edge": low_edge, "zero": f(0.0) / low}


def yield_range(key, rate, fits):
    """Lowest and highest yield of ``fits`` after a ramp to 2100 K."""
    y = [ramp_yield(rate, 2100.0, v["pair"]) for v in fits.values()]
    return {f"{key}_min": min(y), f"{key}_max": max(y)}


def study_alpha(cfg, fig):
    """R5: preferred alpha1 per coal (the config can exchange the coals)."""
    order = COALS[::-1] if cfg.exchange else COALS
    out = {}
    for name, coals in (("both", cfg.pool), ("lignite", order[:1]), ("bituminous", order[1:])):
        q = best_alpha(fig, coals)
        out[f"r5_best_{name}"], out[f"r5_edge_{name}"] = q["best"], q["edge"]
        if name == "bituminous":
            out["r5_low_edge_bituminous"], out["r5_zero_ratio_bituminous"] = q["low_edge"], q["zero"]
        if name != "both":
            fits = {a: cached_fit(fig, "compete", 4, a, "exp", coals) for a in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)}
            out.update({f"r5_rms_{name}_{10 * a:.0f}": v["rms"] for a, v in fits.items()})
            out.update(yield_range(f"r6_{name}_fast", 1e5, fits) | yield_range(f"r6_{name}_mid", 1e4, fits))
        if name == "lignite":
            sym = Symbols(fig, "exp", coals)
            out.update({f"r5_held_rms_lignite_{10 * a:.0f}": rms_first_energy_held(sym, a, cfg.held_E1) for a in (0.0, 0.3)})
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


def low_ratio(cfg, fig, a1):
    """rms consecutive over competing on Fig. 6, four constants each, for a first yield below 0.3."""
    a = (cached_fit(fig, "consec", 4, a1, "exp", COALS)["rms"] if cfg.consec_refit
         else Symbols(fig).rms("consec", replace(PRINTED, a1=a1)))
    b = cached_fit(fig, "compete", 4, a1, "exp", COALS)["rms"]
    return b / a if cfg.exchange else a / b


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
    out.update({f"c12_ratio_a{10 * a1:.0f}": low_ratio(cfg, fig, a1) for a1 in LOW_ALPHAS})
    for key, kind, a1, h in (("r5_consec_a5_rms", "consec", 0.5, "exp"), ("r5_compete_a5_rms", "compete", 0.5, "exp"),
                             ("r5_short_consec_rms", "consec", 0.3, "tau x 0.7"),
                             ("r5_short_compete_rms", "compete", 0.3, "tau x 0.7")):
        out[key] = cached_fit(fig, kind, 4, a1, h, cfg.pool)["rms"]
    q = cached_fit(fig, "consec", 6, 0.3, "exp", cfg.pool)
    f = q["pair"]
    out["r5_consec6_rms"] = q["rms"]
    out["r5_consec6_final"] = f.a1 + (1 - f.a1) * f.a2
    out["r5_best_over_scatter"] = q["rms"] / replicates(fig, cfg.replicate_gap)["r4_scatter"]
    return out


LOW_ALPHAS, LONG_ALPHAS = (0.0, 0.1, 0.2), (0.3, 0.4, 0.5)


# codehealth: allow params -- one series at one time
def loss_at(fig, kind, p, coal, Tf, t):
    """Weight loss of one series at time ``t`` with the recovered history."""
    return float(np.interp(t, GRID.t, LOSS[kind](history_temperatures(fig, "exp")[coal, Tf], GRID.h, p)))


# codehealth: allow params -- the selection of two fits
def scheme_ratio(fig, a1=0.3, n=4, coals=COALS, long=""):
    """rms of the consecutive over the competing refit, with or without the two symbols of Fig. 2."""
    a, b = (cached_fit(fig, k, n, a1, "exp", coals, long=long)["rms"] for k in ("consec", "compete"))
    return a / b


def study_long_holds(cfg, fig):
    """R5: the two long-hold lignite symbols of Fig. 2, predicted by the refits to Fig. 6 and then added to the fits."""
    out = {}
    pairs = {"a3": cached_fit(fig, "consec", 4, 0.3, "exp", COALS)["pair"],
             "a5": cached_fit(fig, "consec", 4, 0.5, "exp", COALS)["pair"],
             "free": cached_fit(fig, "consec", 6, 0.3, "exp", COALS)["pair"]}
    for (coal, Tf, t, _), (_, label, _, _) in zip(fig.long_holds(cfg.long or "as drawn"), fig.long):
        out.update({f"fig2_consec_{k}_{label}": loss_at(fig, "consec", p, coal, Tf, t) for k, p in pairs.items()})
        y = [loss_at(fig, "compete", cached_fit(fig, "compete", 4, a, "exp", COALS)["pair"], coal, Tf, t) for a in cfg.alphas]
        out[f"fig2_compete_min_{label}"], out[f"fig2_compete_max_{label}"] = min(y), max(y)
    out.update({f"c12_fig2_ratio_a{10 * a:.0f}": scheme_ratio(fig, a, long=cfg.long) for a in LOW_ALPHAS + LONG_ALPHAS})
    out["c12_fig2_ratio_lignite"] = scheme_ratio(fig, coals=COALS[:1], long=cfg.long)
    out["c12_fig2_ratio_free"] = scheme_ratio(fig, n=6, long=cfg.long)
    return out


def study_holds(cfg, fig):
    """R6: the consecutive scheme (alpha2 = 1) in a hold after a ramp to 2100 K, and a long hold that separates the schemes."""
    p = cached_fit(fig, "consec", 4, 0.3, "exp", COALS)["pair"]
    arrive = 1800.0 / cfg.fast
    g = TimeGrid(arrive + 0.05, 20000)
    W = loss_consecutive(np.minimum(300.0 + cfg.fast * g.nodes, 2100.0), g.h, p)
    out = {f"r6_hold_{ms}": float(np.interp(arrive + ms / 1e3, g.t, W)) for ms in (10, 20, 50)}
    out["r6_part_time"] = schemes_part(fig, cfg.part_T)
    g = TimeGrid(3.0, 30000)
    T = temperature(g.nodes, cfg.part_T, 0.0181)
    six = cached_fit(fig, "consec", 6, 0.3, "exp", COALS)["pair"]
    other = cached_fit(fig, "compete", 4, 0.5, "exp", COALS)["pair"]
    out["r6_part_gap_a5"] = float(np.abs(loss_consecutive(T, g.h, six) - loss_competing(T, g.h, other)).max())
    return out


def study_left_out(cfg, fig):
    """R5: rms of the symbols at one furnace temperature, predicted by fits to the other five.

    The count at ``alpha1 = 0.3`` is the claim; the counts at the other first yields include fits that end on a bound.
    """
    out = {}
    for a1 in (0.3, 0.0, 0.1, 0.2, 0.4, 0.5):
        better, margin = 0, []
        for T in FURNACE:
            drop = tuple(k for k in fig.keys if k[1] == T)
            test = Symbols(fig, drop=tuple(k for k in fig.keys if k[1] != T))
            a, b = (test.rms(s, cached_fit(fig, s, 4, a1, "exp", COALS, drop, strict=a1 == 0.3)["pair"]) for s in ("consec", "compete"))
            better += (b < a) if cfg.exchange else (a < b)
            margin.append(abs(a / b - 1.0))
        if a1 == 0.3:
            out.update({"r5_left_out_better": int(better), "r5_left_out_margin": min(margin)})
        else:
            out[f"r5_left_out_better_{int(10 * a1)}"] = int(better)
    return out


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
    tau = SPHERES[2100]
    iso = sphere_series(2100, tau, 0.0)
    for power, key in ((1.0, "lin"), (2.0, "sq")):   # heating time in proportion to the diameter, or to its square
        out[f"c17_heat_{key}_um"] = one_root(
            lambda d: iso - sphere_series(2100, tau * (d / 44.0) ** power, 0.0) - 0.01, 44.0, 120.0, n_scan=8, xtol=1e-4)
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
           "scores": study_scores, "one_reaction": study_one_reaction, "refits": study_refits, "deletions": study_deletions,
           "other_yields": study_other_yields, "losses": study_losses, "condensed": study_condensed, "alpha_limit": study_alpha_limit,
           "long_holds": study_long_holds, "holds": study_holds,
           "alpha": study_alpha, "bound_hits": study_bound_hits, "consecutive": study_consecutive, "left_out": study_left_out,
           "ramps": study_ramps, "sphere": study_sphere, "size": study_size, "routes": study_routes}


def run(cfg, only, fig):
    """Claim values of the named studies under one configuration."""
    out = {}
    for name in only:
        out.update(STUDIES[name](cfg, fig))
    return out

"""Ethanol dehydrogenation of Franckaerts and Froment (1964): rate equation, plug-flow reactor and scores.

The rate equation is eq. (5) of the paper without the water term; its constants follow the printed Arrhenius
lines with a gas constant ``R_g`` that is an argument everywhere. The reactor is solved twice: with pymrm
(first-order upwind march in ``W/F_A0``) and by the closed-form integral of ``dx/r``. The studies are functions
of one :class:`Config`, so that a break row changes one argument and calls the same code.

Units: atm, g catalyst (unreduced), h, mol, cal. Subscripts A, R, S, W: ethanol, acetaldehyde, hydrogen, water.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq, least_squares, minimize_scalar
from scipy.stats import t as student_t

from pymrm import NumJac, compute_boundary_values, construct_convflux_upwind, construct_div, newton
from pymrm.checks import check_jacobian, find_roots, observed_orders

TEMPS = (225, 235, 250, 265, 275, 285)      # deg C, p. 810
P_TOTAL = np.array([1.0, 3.0, 4.0, 7.0, 10.0])   # atm, pure feed, p. 810
WATER = 0.155                               # mol water per mol ethanol in the pure feed, eq. (3)
MIXED = ((67.2, 18.3, 14.5), (75.0, 11.9, 13.0), (73.2, 9.1, 16.7), (79.6, 4.0, 15.8))   # mole % A, R, W, p. 810
K_BOOK = 0.589                              # atm at 275 C, book p. 147
R_SI = 8.314462618                          # J/(mol K)


@dataclass(frozen=True)
class Config:
    """Choices of the page and the arguments through which break rows enter."""

    T0: float = 273.16              # K at 0 C (CHOSEN)
    R_usual: float = 1.987          # cal/(mol K)
    R_line: float = 2.00            # cal/(mol K)
    R_t6: float = 1.98              # cal/(mol K)
    Ik: float = 16.25               # intercept of ln k, eq. (16)
    IKA: float = -6.40              # intercept of ln K_A, eq. (16)
    lines_against: str = ""         # table whose cells replace a line's own ("" = its own)
    half_cell: float = 0.005        # half unit of the printed cells
    px6: float = 0.0                # pixels added to the ordinate of Fig. 6
    fK7: float = 1.0                # factor on K(250 C) for Fig. 7
    KA7: float = 0.0                # K_A for Fig. 7 (0 = Table 2)
    water_fv: float = WATER         # water ratio in the pymrm route only
    third_grid: int = 4             # refinement of the finest grid (1, 2, third_grid)
    cov_on_KA: bool = False         # multiply the printed limits of K_A by the covariance factor
    dof: int = 3                    # degrees of freedom of Table 1
    F_scale: float = 1.0            # factor on the printed F before the test
    sqrt5: bool = True              # Fig. 5's ordinate is a square root
    pairs_Ik: float = 0.0           # intercept of the k line of eq. (16) among the 16 pairs (0 = printed)
    nu_R: float = 1.0               # acetaldehyde formed per ethanol converted in the pymrm route
    rate_10atm: float = 1.0         # factor on the rates of Figs. 4 and 5 at 10 atm
    points: int = 5                 # pressures used in the regression behind Table 1
    reverse: bool = True            # keep the reverse reaction in the refits
    rk_steps: int = 12              # steps of the march used in the refits
    kr_diss: float = 1.0            # factor on K_R in the law with both adsorption terms and dissociated hydrogen
    x40: float = 0.40               # conversion of the sizing example (CHOSEN)


class Data:
    """The page's datasets as arrays.

    Parameters
    ----------
    frames : dict
        DataFrames by short name: ``arr, tab, t6, t3, k2, k2p, f3, f4, f5, f6, f7c, f7p, book``.
    """

    def __init__(self, frames):
        self.arr = {(str(r.table), r.constant): (float(r.E_cal_mol), float(r.intercept))
                    for r in frames["arr"].itertuples()}
        self.tab = {(str(r.table), r.constant, int(r.T_C)): (float(r.value), float(r.limit95))
                    for r in frames["tab"].itertuples()}
        t6 = frames["t6"]
        self.t6 = t6.initial_rate_data_pct.to_numpy(float)[:6]
        self.t6_mean, self.t6_all_mean = float(t6.initial_rate_data_pct.iloc[6]), float(t6.all_rate_data_pct.iloc[6])
        self.t6_all = t6.all_rate_data_pct.to_numpy(float)[:6]
        self.t3 = frames["t3"].to_numpy(float)
        self.k2 = frames["k2"].to_numpy(float)
        self.k2p = frames["k2p"].to_numpy(float)
        self.f3 = frames["f3"].to_numpy(float)
        self.f4 = frames["f4"].r_A0_mol_h_g.to_numpy(float).reshape(6, 5)
        self.f5 = frames["f5"].sqrt_pA0_over_rA0.to_numpy(float).reshape(6, 5)
        self.p5 = frames["f5"].p_A0_atm.to_numpy(float)[:5]          # p_t/1.155 as tabulated, four decimals
        self.f6 = {c: g[["inv_T_1e3_K", "ln_value"]].to_numpy(float) for c, g in frames["f6"].groupby("constant")}
        self.f7c = frames["f7c"].to_numpy(float)
        self.f7p = frames["f7p"].to_numpy(float)
        self.book = frames["book"].to_numpy(float)
        b = self.book
        self.conv29 = np.c_[np.full(len(b), 275.0), b[:, 1], b[:, 2], b[:, 4]]       # T, p_t, W/F_A0, x
        far = self.f7p[self.f7p[:, 1] != 1.0]
        self.conv43 = np.r_[self.f3, far]                   # every plotted run once, Fig. 3 before its copy in Fig. 7
        self.conv37 = self.conv43[self.conv43[:, 0] != 275.0]
        self.conv66 = np.r_[self.conv29, self.conv37]

    def cells(self, table, constant):
        """Printed cells of one constant at the six temperatures."""
        return np.array([self.tab[table, constant, t][0] for t in TEMPS])

    def k_line(self, t, T0=273.16):
        """Equilibrium constant (atm) at ``t`` deg C from the DIGITISED line of Fig. 2."""
        (x0, y0), (x1, y1) = self.k2
        return math.exp(y0 + (y1 - y0) / (x1 - x0) * (1e3 / (t + T0) - x0))

    def k_eq(self, t):
        """Printed 0.589 atm at 275 C, the line of Fig. 2 (DIGITISED) elsewhere."""
        return K_BOOK if t == 275 else self.k_line(t)


# ----------------------------------------------------------------------------------------------
# Rate equation, constants, closed form
# ----------------------------------------------------------------------------------------------

def eq16(data, t, R_g, cfg=Config()):
    """Constants ``k, K_A, K_R, K_S`` of eq. (16) at ``t`` deg C with gas constant ``R_g``."""
    T = t + cfg.T0
    icpt = {"k": cfg.Ik, "K_A": cfg.IKA}
    out = []
    for c in ("k", "K_A", "K_R", "K_S"):
        E, intercept = data.arr["5", c]
        out.append(math.exp(E / (R_g * T) + icpt.get(c, intercept)))
    return tuple(out)


def initial_rate(k, KA, p):
    """Eq. (4): initial rate for pure feed at ethanol pressure ``p``."""
    return k * KA * p / (1 + KA * p)**2


def rate(x, P, c, K, water=WATER):  # codehealth: allow params -- state, constants and feed of one rate
    """Eq. (5) without the water term, at conversion ``x`` of pure feed; mol/(h g)."""
    k, KA, KR, KS = c
    N = 1 + water + x
    pA, pR = (1 - x) * P / N, x * P / N
    return k * KA * (pA - pR**2 / K) / (1 + KA * pA + (KR + KS) * pR)**2


def x_equilibrium(P, K, water=WATER):
    """Conversion at which eq. (5) is zero."""
    q2, q1, q0 = -(1 + P / K), -water, 1 + water
    return (-q1 - math.sqrt(q1 * q1 - 4 * q2 * q0)) / (2 * q2)


def space_time(x, P, c, K, water=WATER):  # codehealth: allow params -- state, constants and feed of one reactor
    """``W/F_A0`` that reaches ``x``: the integral of ``dx/r`` in closed form (logarithmic branch)."""
    k, KA, KR, KS = c
    al, be = 1 + water + KA * P, 1 - KA * P + (KR + KS) * P
    q2 = -(1 + P / K)
    r2 = x_equilibrium(P, K, water)
    r1 = (1 + water) / (q2 * r2)
    A1 = (al + be * r1)**2 / (q2 * (r1 - r2))
    A2 = (al + be * r2)**2 / (q2 * (r2 - r1))
    return (be**2 * x / q2 + A1 * math.log1p(-x / r1) + A2 * math.log1p(-x / r2)) / (k * KA * P)


def conversion(W, P, c, K, water=WATER):  # codehealth: allow params -- state, constants and feed of one reactor
    """Conversion at ``W/F_A0``: inverse of :func:`space_time`, which rises monotonically on ``(0, x_eq)``."""
    top = x_equilibrium(P, K, water) * (1 - 1e-13)
    return brentq(lambda x: space_time(x, P, c, K, water) - W, 0.0, top, xtol=1e-15, rtol=1e-14)


def recalculated(data, runs, R_g, cfg=Config(), fk=1.0, fK=1.0, K_of=None, pf=1.0, water=WATER):  # codehealth: allow params -- readings of the same runs
    """Closed-form conversions of ``runs`` (rows T, p_t, W/F_A0, x) from eq. (16)."""
    K_of = K_of or data.k_eq
    out, memo = [], {}
    for t, P, W, _ in runs:
        if t not in memo:
            k, *ads = eq16(data, t, R_g, cfg)
            memo[t] = ((k * fk, *ads), K_of(t) * fK)
        out.append(conversion(W, P * pf, *memo[t], water))
    return np.array(out)


def stats(x, runs):
    """Mean and rms of the relative deviation, and the number of low points."""
    d = x / runs[:, 3] - 1
    return float(d.mean()), float(np.sqrt((d**2).mean())), int((d < 0).sum())


# ----------------------------------------------------------------------------------------------
# pymrm reactor
# ----------------------------------------------------------------------------------------------

class PlugFlow:
    """Isothermal plug-flow reactor in ``w = W/F_A0``: ``dF_j/dw = nu_j r``.

    Unknowns are the molar flows of A, R, S, W over the ethanol feed, shape ``(n, 4)``.

    Parameters
    ----------
    n : int
        Number of equal cells.
    length : float
        ``W/F_A0`` at the outlet, g h/mol.
    P, c, K : float, tuple, float
        Total pressure (atm), constants ``(k, K_A, K_R, K_S)`` and equilibrium constant (atm).
    water : float
        Mol water per mol ethanol in the feed.
    nu_R : float
        Mol acetaldehyde formed per mol ethanol converted.
    feed : array_like, optional
        Molar flows of A, R, S, W at the inlet per mol ethanol fed (first entry 1, so that the
        conversion is ``1 - F_A``). Default: ``(1, 0, 0, water)``; when given, ``water`` is not used.
    """

    def __init__(self, n, length, P, c, K, water=WATER, nu_R=1.0, feed=None):  # codehealth: allow params -- the physical inputs of one reactor
        self.nu = np.array([-1.0, nu_R, 1.0, 0.0])
        self.n, self.length, self.P, self.c, self.K = n, length, P, c, K
        self.shape = (n, 4)
        self.w_f = np.linspace(0.0, length, n + 1)
        self.feed = np.array([[1.0, 0.0, 0.0, water]]) if feed is None else np.array(feed, dtype=float).reshape(1, 4)
        # inlet: F = F_feed; outlet: pure outflow, the face carries the upstream cell value
        self.bc = ({"a": 0, "b": 1, "d": self.feed}, {"outflow": True})
        conv, conv_bc = construct_convflux_upwind(self.shape, self.w_f, bc=self.bc, v=1.0)
        div = construct_div(self.shape, self.w_f, nu=0)      # nu = 0: Cartesian
        self.A = div @ conv
        self.b = np.asarray((div @ conv_bc).todense()).ravel()
        self.numjac = NumJac(self.shape)

    def source(self, F):
        """Production of A, R, S, W per unit ``w``: ``nu_j r``."""
        k, KA, KR, KS = self.c
        p = F * self.P / F.sum(axis=-1, keepdims=True)
        r = k * KA * (p[..., 0] - p[..., 1] * p[..., 2] / self.K) / (1 + KA * p[..., 0] + KR * p[..., 1] + KS * p[..., 2])**2
        return self.nu * r[..., None]

    def residual(self, y):
        """Residual and Jacobian of the steady balances."""
        g, jac = self.numjac(self.source, y.reshape(self.shape))
        return self.A @ y + self.b - g.ravel(), self.A - jac

    def solve(self):
        """Return conversions on all faces, the Newton result and the worst change of ``F_A + F_R`` from the inlet."""
        sol = newton(self.residual, np.tile(self.feed, (self.n, 1)).ravel(), tol=1e-10)
        if not sol.success:
            raise RuntimeError(sol.message)
        F = sol.x.reshape(self.shape)
        _, _, F_out, _ = compute_boundary_values(F, self.w_f, bc=self.bc)
        faces = np.r_[self.feed, F[:-1], F_out.reshape(1, 4)]
        return 1 - faces[:, 0], sol, float(np.abs(faces[:, 0] + faces[:, 1] - self.feed[0, 0] - self.feed[0, 1]).max())

    def jacobian_check(self):
        """``checks.check_jacobian`` at a state with every species present."""
        y = np.tile(np.array([0.7, 0.3, 0.3, 0.155]), (self.n, 1)).ravel()
        return check_jacobian(self.residual, y)


def series_of(runs):
    """Runs grouped by temperature and pressure: ``{(T, p_t): row indices}``."""
    keys = [(float(t), float(p)) for t, p in runs[:, :2]]
    return {k: np.array([i for i, q in enumerate(keys) if q == k]) for k in dict.fromkeys(keys)}


def ladder(data, runs, R_g, cfg=Config()):
    """The conversions of ``runs`` on three grids with pymrm.

    275 C: ``[0, 4.54]`` with 454, 908, 1816 cells. Other temperatures: ``[0, 1.6]`` with 160, 320, 640 cells.
    Every ``W/F_A0`` of the runs is a face of each grid.
    """
    real = {1: 1, 2: 2, 4: cfg.third_grid}
    groups = series_of(runs)
    identity, iters = [], []

    def solve(m):
        out = np.empty(len(runs))
        for (t, P), idx in groups.items():
            length, n0 = (4.54, 454) if t == 275 else (1.6, 160)
            n = n0 * real[m]
            x, sol, gap = PlugFlow(n, length, P, eq16(data, t, R_g, cfg), data.k_eq(t), cfg.water_fv, cfg.nu_R).solve()
            pos = runs[idx, 2] * n / length
            face = np.rint(pos).astype(int)
            if np.abs(pos - face).max() > 1e-9:
                raise ValueError("a run is not on a face")
            out[idx] = x[face]
            identity.append(gap)
            iters.append(sol.nit)
        return out

    q = observed_orders(solve, (1, 2, 4))
    x1, x2, x3 = q["values"]
    return {"x": (x1, x2, x3), "richardson": 2 * x3 - x2, "orders": np.log2(np.abs(x1 - x2) / np.abs(x2 - x3)),
            "order_norm": float(q["orders"][0]),
            "identity": max(identity), "iterations": (min(iters), max(iters)), "solves": len(iters)}


# ----------------------------------------------------------------------------------------------
# Searches
# ----------------------------------------------------------------------------------------------

def bounded_min(f, lo, hi, n=161):
    """Lowest minimum of ``f`` on ``[lo, hi]``: scan, refine in the bracket of every interior minimum.

    Mean absolute deviations have kinks, so ``f`` can have several minima; each is refined and the lowest
    returned. Raises when an end of the interval is lower than every interior minimum.
    """
    x = np.linspace(lo, hi, n)
    y = np.array([f(v) for v in x])
    turns = np.flatnonzero((y[1:-1] <= y[:-2]) & (y[1:-1] < y[2:])) + 1
    best = (np.nan, np.inf)
    for i in turns:
        z = minimize_scalar(f, bounds=(x[i - 1], x[i + 1]), method="bounded", options={"xatol": 1e-10})
        best = min(best, (float(z.x), float(z.fun)), key=lambda q: q[1])
    if not best[1] <= min(y[0], y[-1]):
        raise RuntimeError(f"no interior minimum on [{lo}, {hi}]")
    return best


def one_root(f, lo, hi, **kw):
    """The only root of ``f`` on ``[lo, hi]``; raises when there is another number of roots."""
    q = find_roots(f, lo, hi, **kw)
    if len(q["roots"]) != 1 or q["failed"]:
        raise RuntimeError(f"{len(q['roots'])} roots on [{lo}, {hi}]")
    return float(q["roots"][0])


# ----------------------------------------------------------------------------------------------
# Study 1: the Arrhenius lines and Fig. 6
# ----------------------------------------------------------------------------------------------

def study_lines(cfg, data):
    """The gas constant that puts each printed line through its own table, and the offsets at two constants."""
    invT = np.array([1 / (t + cfg.T0) for t in TEMPS])
    X = float(invT.mean())
    rows = []
    for (table, c), (E, intercept) in data.arr.items():
        src = cfg.lines_against if cfg.lines_against and (cfg.lines_against, c, 225) in data.tab else table
        v = data.cells(src, c)
        m = float(np.log(v).mean())
        cell = float((cfg.half_cell / v).mean())
        allow = 5 * X / 2 + 0.005 + cell
        lo, hi = sorted((abs(E) + s * 5) * X / (abs(m - intercept) - s * (0.005 + cell)) for s in (-1, 1))
        slope = float(np.polyfit(invT, np.log(v), 1)[0])
        w = (invT - X) / ((invT - X)**2).sum()      # slope = sum(w ln v), so each cell moves it in the direction of its weight
        edge = [abs(float(w @ np.log(v + s * cfg.half_cell * np.sign(w)))) for s in (-1, 1)]
        slo, shi = (abs(E) - 5) / max(edge), (abs(E) + 5) / min(edge)   # R the slope allows, rounding of E' and of the cells
        rows.append(dict(table=table, c=c, E=E, m=m, allow=allow, R=E * X / (m - intercept), lo=lo, hi=hi, slope=slope, s_lo=slo, s_hi=shi,
                         usual=E * X / cfg.R_usual + intercept - m, line=E * X / cfg.R_line + intercept - m))
    g = lambda k: np.array([r[k] for r in rows])   # noqa: E731
    au, al, allow, R = np.abs(g("usual")), np.abs(g("line")), g("allow"), g("R")
    is_k = np.array([r["c"] == "k" for r in rows])
    ls = np.array([r["table"] in "15" for r in rows])
    es = g("E") / g("slope")
    allowed = lambda R_g: (g("s_lo") <= R_g) & (R_g <= g("s_hi"))   # noqa: E731
    edge = lambda R_g: np.minimum(np.abs(R_g / g("s_lo") - 1), np.abs(R_g / g("s_hi") - 1)).min()   # noqa: E731
    return {"rows": rows, "X": X, "c1_closer": int((al < au).sum()), "c1_closer_margin": float(np.abs(al - au).min()),
            "c1_inside_usual": int((au <= allow).sum()), "c1_usual_margin": float(np.abs(au / allow - 1).min()),
            "c1_inside_line": int((al <= allow).sum()), "c1_line_margin": float(np.abs(al / allow - 1).min()),
            "c2_min_ratio": float((au / allow)[is_k].min()), "c2_max_ratio": float((au / allow)[is_k].max()),
            "R_mean": float(R.mean()), "R_se": float(R.std(ddof=1) / math.sqrt(len(R))), "R_min": float(R.min()),
            "R_max": float(R.max()), "R_corner_lo": float(g("lo").min()),
            "R_ls_mean": float(R[ls].mean()), "R_ls_se": float(R[ls].std(ddof=1) / math.sqrt(ls.sum())),
            "slope_ok_usual": int(allowed(cfg.R_usual).sum()), "slope_ok_line": int(allowed(cfg.R_line).sum()),
            "slope_ok_margin": float(min(edge(cfg.R_usual), edge(cfg.R_line))),
            "slope_min": float(es.min()), "slope_max": float(es.max()),
            "slope_rms_usual": float(np.sqrt(((g("E") - cfg.R_usual * g("slope"))**2).mean())),
            "slope_rms_line": float(np.sqrt(((g("E") - cfg.R_line * g("slope"))**2).mean()))}


def study_fig6(cfg, data):
    """The gas constant that puts eq. (16) on each line drawn in Fig. 6 (DIGITISED)."""
    X = float(np.mean([1 / (t + cfg.T0) for t in TEMPS]))
    out = {}
    for c, ((x0, y0), (x1, y1)) in data.f6.items():
        E, intercept = data.arr["5", c]
        y = y0 + (y1 - y0) * (1e3 * X - x0) / (x1 - x0) + cfg.px6 / 234.2     # 234.2 px per unit of ln
        out[c] = E * X / (y - intercept)
    v = np.array(list(out.values()))
    return {"R6": out, "c3_min": float(v.min()), "c3_max": float(v.max())}


# ----------------------------------------------------------------------------------------------
# Study 2: Table 6
# ----------------------------------------------------------------------------------------------

NORMS = {"measured": lambda c, m: (c - m) / m, "calculated": lambda c, m: (c - m) / c,
         "their mean": lambda c, m: 2 * (c - m) / (c + m)}
AVERAGES = {"mean absolute": lambda e: np.abs(e).mean(axis=1), "rms": lambda e: np.sqrt((e**2).mean(axis=1))}


class Table6:
    """Deviation per temperature between calculated and measured initial rates, pure feed.

    ``rates`` holds three sets that stand for the measured rates: eq. (4) with the constants of Table 1
    (PRINTED), and the points of Figs. 5 and 4 (DIGITISED).
    """

    def __init__(self, cfg, data):
        self.cfg, self.data = cfg, data
        p = P_TOTAL / (1 + WATER)
        self.p = {"Table 1": p, "Fig. 5": data.p5, "Fig. 4": data.p5}
        self.rates = {"Table 1": initial_rate(data.cells("1", "k")[:, None], data.cells("1", "K_A")[:, None], p),
                      "Fig. 5": _rates(cfg, data, "Fig. 5"), "Fig. 4": _rates(cfg, data, "Fig. 4")}

    def calculated(self, R_g, p, k_line="5", KA_line="5", dT=0.0, fk=1.0, fA=1.0):  # codehealth: allow params -- one argument per rival explanation
        """Initial rates from a pair of printed lines (default eq. 16), with optional factors and shift."""
        T = np.array(TEMPS)[:, None] + self.cfg.T0 + dT
        (Ek, Ik), (EA, IA) = self.data.arr[k_line, "k"], self.data.arr[KA_line, "K_A"]
        if k_line == KA_line == "5":
            Ik, IA = self.cfg.Ik, self.cfg.IKA
        if self.cfg.pairs_Ik and k_line == "5":
            Ik = self.cfg.pairs_Ik
        return initial_rate(fk * np.exp(Ek / (R_g * T) + Ik), fA * np.exp(EA / (R_g * T) + IA), p)

    def column(self, R_g, rates="Table 1", norm="measured", average="mean absolute", **kw):  # codehealth: allow params -- the unprinted averaging rule
        """The six percentages that correspond to the first column of Table 6."""
        return 100 * AVERAGES[average](NORMS[norm](self.calculated(R_g, self.p[rates], **kw), self.rates[rates]))

    def gap(self, column, keep=slice(None)):
        """Root mean square distance to the printed column, in percentage points."""
        return float(np.sqrt(((column - self.data.t6)[keep]**2).mean()))

    def best(self, **kw):
        """Gas constant with the smallest gap on [1.95, 2.05], and that gap."""
        return bounded_min(lambda R: self.gap(self.column(R, **kw)), 1.95, 2.05, 201)


def study_table6(cfg, data):
    """Table 6 against eq. (16) with three gas constants and three sets of rates."""
    T = Table6(cfg, data)
    best, gap = T.best()
    col = {(s, R): T.column(R, s) for s in T.rates for R in (cfg.R_t6, cfg.R_usual, cfg.R_line)}
    sixteen = [(T.gap(T.column(cfg.R_line, norm=n, k_line=k, KA_line=a)), k, a, n)
               for k in "1245" for a in "1245" for n in ("measured", "calculated")]
    return {"T": T, "col": col, "c15_best": best, "c15_best_gap": gap,
            "c15_gap_198": T.gap(col["Table 1", cfg.R_t6]), "c15_gap_200": T.gap(col["Table 1", cfg.R_line]),
            "c15_gap_1987": T.gap(col["Table 1", cfg.R_usual]),
            "c15_mean_198": float(col["Table 1", cfg.R_t6].mean()), "c15_mean_200": float(col["Table 1", cfg.R_line].mean()),
            "c16_mean_198": float(col["Fig. 5", cfg.R_t6].mean()), "c16_mean_200": float(col["Fig. 5", cfg.R_line].mean()),
            "fig4_mean_200": float(col["Fig. 4", cfg.R_line].mean()),
            "sixteen": sorted(sixteen), "c17_pairs_min": min(sixteen)[0]}


def study_readings6(cfg, data):
    """Best gas constant for 18 readings of the averaging rule."""
    T = Table6(cfg, data)
    rows = []
    for s in T.rates:
        for n in NORMS:
            for a in AVERAGES:
                kw = dict(rates=s, norm=n, average=a)
                R, g = T.best(**kw)
                rows.append(dict(rates=s, norm=n, average=a, R=R, gap=g, mean2000=float(T.column(2.0, **kw).mean()),
                                 **{f"g{int(1000 * q)}": T.gap(T.column(q, **kw)) for q in (1.98, 1.987, 2.0)}))
    R = np.array([r["R"] for r in rows])
    return {"readings": rows, "c17_max_R": float(R.max()), "c17_min_R": float(R.min()), "c17_min_gap_200": min(r["g2000"] for r in rows),
            "c17_mean_200_lo": min(r["mean2000"] for r in rows), "c17_mean_200_hi": max(r["mean2000"] for r in rows)}


def study_rivals6(cfg, data):
    """What else reproduces Table 6: other pairs of lines, a factor on k or K_A, a temperature shift, mixed feeds."""
    T = Table6(cfg, data)
    pairs = []
    for k in "1245":
        for a in "1245":
            for n in ("measured", "calculated"):
                R, g = T.best(norm=n, k_line=k, KA_line=a)
                pairs.append((g, R, k, a, n))
    rival = {}
    for s in T.rates:
        for name, key, lo, hi in (("factor on k", "fk", 0.6, 0.98), ("factor on K_A", "fA", 1.05, 3.0), ("temperature shift, K", "dT", -15.0, -0.5)):
            rival[s, name] = bounded_min(lambda v: T.gap(T.column(cfg.R_line, s, **{key: v})), lo, hi)   # noqa: B023
    loo = [bounded_min(lambda R: T.gap(T.column(R), [j for j in range(6) if j != i]), 1.95, 2.05, 201)[0] for i in range(6)]   # noqa: B023
    return {"pairs": sorted(pairs), "rival": rival, "loo": loo, "mixed": _mixed_feeds(cfg, data, T),
            "scatter": second_column_scatter(cfg, data)}


def _mixed_feeds(cfg, data, T):
    """The same test with mixed-feed rates rebuilt from the cells of Table 4 (model values, not measurements)."""
    pA, pR = np.array([(f[0] / sum(f) * P, f[1] / sum(f) * P) for f in MIXED for P in (1.0, 3.0)]).T
    law = lambda k, KA, KR: k * KA * pA / (1 + KA * pA + KR * pR)**2   # noqa: E731
    meas = np.array([law(*(data.tab["4", c, t][0] for c in ("k", "K_A", "K_R"))) for t in TEMPS])
    out = []

    def column(R, s, n):
        calc = np.array([law(*eq16(data, t, R, cfg)[:3]) for t in TEMPS])
        return 0.5 * (T.column(R, s, n) + 100 * np.abs(NORMS[n](calc, meas)).mean(axis=1))

    for s in ("Fig. 5", "Fig. 4"):
        for n in ("measured", "calculated"):
            R, g = bounded_min(lambda q: T.gap(column(q, s, n)), 1.95, 2.05, 201)   # noqa: B023
            out.append(dict(rates=s, norm=n, R=R, gap=g, g1987=T.gap(column(cfg.R_usual, s, n)), g2000=T.gap(column(cfg.R_line, s, n)),
                            m2000=float(column(cfg.R_line, s, n).mean()),
                            a2000=float(2 * column(cfg.R_line, s, n).mean() - T.column(cfg.R_line, s, n).mean())))
    return out


def _slopes(way, w, x):
    """Rates ``dx/dw`` at the points of one conversion curve through the origin."""
    if way == "polynomial":
        q = np.linalg.lstsq(np.c_[w, w**1.5, w**2], x, rcond=None)[0]
        return np.c_[np.ones_like(w), 1.5 * w**0.5, 2 * w] @ q
    return {"cubic spline": CubicSpline, "pchip": PchipInterpolator}[way](np.r_[0, w], np.r_[0, x])(w, 1)


def second_column_scatter(cfg, data):
    """Mean absolute deviation (%) at 275 C from rates differentiated from the 29 conversions, three ways."""
    curves = []
    for idx in series_of(data.conv29).values():
        _, P, w, x = data.conv29[idx].T
        curves.append((P[0], w[w <= 1.6], x[w <= 1.6]))

    def deviation(way, R):
        c = eq16(data, 275, R, cfg)
        return float(np.mean(np.concatenate([100 * np.abs(rate(x, P, c, K_BOOK) / _slopes(way, w, x) - 1) for P, w, x in curves])))

    return {(way, R): deviation(way, R) for way in ("cubic spline", "pchip", "polynomial") for R in (cfg.R_t6, cfg.R_usual, cfg.R_line)}


# ----------------------------------------------------------------------------------------------
# Study 3: conversions
# ----------------------------------------------------------------------------------------------

def study_conversions(cfg, data):
    """The 29 printed conversions at 275 C recalculated with the pymrm reactor at two gas constants."""
    out = {}
    for tag, R in (("usual", cfg.R_usual), ("line", cfg.R_line)):
        q = ladder(data, data.conv29, R, cfg)
        out["x_" + tag] = q["richardson"]
        out["c4_mean_" + tag], out["c4_rms_" + tag], out["low_" + tag] = stats(q["richardson"], data.conv29)
    out["c5_ratio"] = out["c4_rms_usual"] / out["c4_rms_line"]
    return out


def study_numerics(cfg, data):
    """pymrm against the closed form on all 66 runs, two gas constants: gap, both orders, identity."""
    gaps, o_self, o_ref, errs, ident, its, norms, steps, nsol, table = [], [], [], [], [], [], [], [], 0, []
    for R in (cfg.R_usual, cfg.R_line):
        q = ladder(data, data.conv66, R, cfg)
        ex = recalculated(data, data.conv66, R, cfg)
        rel = [np.abs(x / ex - 1) for x in q["x"]]
        o = np.log2(np.abs(q["x"][1] - ex) / np.abs(q["x"][2] - ex))
        g = np.abs(q["richardson"] / ex - 1)
        gaps.append(g.max()), o_self.append(q["orders"]), o_ref.append(o), errs.append([r.max() for r in rel])
        ident.append(q["identity"]), its.append(q["iterations"])
        norms.append(q["order_norm"])
        steps.append(float(np.abs(q["x"][1] - q["x"][2]).min()))
        nsol += q["solves"]
        for name, mask in (("275 C, printed runs", data.conv66[:, 0] == 275), ("other, digitised runs", data.conv66[:, 0] != 275)):
            table.append((R, name, [float(r[mask].max()) for r in rel], float(g[mask].max()), float(q["orders"][mask].min()),
                          float(q["orders"][mask].max()), float(o[mask].min()), float(o[mask].max())))
    o_self, o_ref = np.concatenate(o_self), np.concatenate(o_ref)
    return {"c8_gap": float(max(gaps)), "c9_order_min": float(o_self.min()), "c9_order_max": float(o_self.max()),
            "ref_order_min": float(o_ref.min()), "ref_order_max": float(o_ref.max()), "errs": errs, "num_table": table,
            "identity": max(ident), "iterations": (min(i[0] for i in its), max(i[1] for i in its)), "solves": nsol,
            "order_norms": norms, "c9_roundoff": max(ident) / min(steps)}


def study_fig7(cfg, data):
    """Table 2 and K(250 C) from Fig. 2 put on the three calculated curves of Fig. 7 (DIGITISED)."""
    c = (data.tab["2", "k", 250][0], cfg.KA7 or data.tab["2", "K_A", 250][0], data.tab["2", "K_R+K_S", 250][0], 0.0)
    x = np.array([conversion(W, P, c, cfg.fK7 * data.k_line(250)) for _, P, W, _ in data.f7c])
    return {"x7": x, "c7_max": float(np.abs(x - data.f7c[:, 3]).max())}


def study_conv_readings(cfg, data):
    """Readings of the conversion test, in closed form: means and rms at both gas constants."""
    b, Rs = data.conv29, (cfg.R_usual, cfg.R_line)
    as_printed = b.copy()
    as_printed[:, 3] = data.book[:, 3]
    near = b[b[:, 2] <= 1.6]
    pts = np.polyfit(data.k2p[:, 1], data.k2p[:, 2], 1)
    three = lambda t: math.exp(np.polyval(pts, 1e3 / (t + cfg.T0)))   # noqa: E731
    d37, f3_275, f7_1 = data.conv37, data.f3[data.f3[:, 0] == 275], data.f7p[data.f7p[:, 1] == 1]
    go = lambda runs, c=cfg, **kw: [stats(recalculated(data, runs, R, c, **kw), runs) for R in Rs]   # noqa: E731
    table = [("29 printed runs", go(b)), ("row 3 as printed, 0.292", go(as_printed)), ("W/F_A0 up to 1.6 only, 26 runs", go(near)),
             ("p_t read in bar", go(b, pf=1 / 1.01325)), ("water ratio 0.1561 (13.5 mole %)", go(b, water=0.135 / 0.865)),
             ("K from the line of Fig. 2", go(b, K_of=data.k_line)), ("K x 0.8", go(b, fK=0.8)), ("K x 1.25", go(b, fK=1.25)), ("K x 2", go(b, fK=2.0)),
             ("T = t + 273.15 K", go(b, replace(cfg, T0=273.15))),
             ("37 plotted runs, other temperatures", go(d37)), ("the same, K from the 3 points of Fig. 2", go(d37, K_of=three)),
             ("the same, K x 0.8", go(d37, fK=0.8)), ("the same, K x 2", go(d37, fK=2.0)),
             ("all 66 runs", go(data.conv66)), ("left out: Fig. 3 at 275 C, 6 runs (in the book)", go(f3_275)),
             ("left out: Fig. 7 at 1 atm, 6 runs (in Fig. 3)", go(f7_1))]
    rms = lambda runs, R, **kw: stats(recalculated(data, runs, R, cfg, **kw), runs)[1]   # noqa: E731
    free = {(name, R): bounded_min(lambda f: rms(runs, R, fk=f), 0.7, 1.35, 27)   # noqa: B023
            for name, runs in (("29", b), ("66", data.conv66)) for R in Rs}
    flip_K = one_root(lambda f: rms(b, Rs[0], fK=f) - rms(b, Rs[1], fK=f), 0.5, 10.0, n_scan=24, xtol=1e-8)
    flip_k = one_root(lambda f: rms(b, Rs[0], fk=f) - rms(b, Rs[1], fk=f), 0.8, 1.4, n_scan=24, xtol=1e-8)
    d = {R: recalculated(data, data.conv66, R, cfg) / data.conv66[:, 3] - 1 for R in Rs}
    means = {k: (d[Rs[0]][i].mean(), d[Rs[1]][i].mean()) for k, i in series_of(data.conv66).items()}
    s = np.array([m[1] for m in means.values()])
    closer = np.abs(d[Rs[1]]) < np.abs(d[Rs[0]])
    return {"conv_table": table, "free_k": free, "flip_K": flip_K, "flip_k": flip_k, "series": means,
            "series_mean": float(s.mean()), "series_se": float(s.std(ddof=1) / math.sqrt(len(s))),
            "closer29": int(closer[:29].sum()), "closer66": int(closer.sum()),
            "closer_margin": float(np.abs(np.abs(d[Rs[1]]) - np.abs(d[Rs[0]])).min())}


# ----------------------------------------------------------------------------------------------
# Study 4: Table 1 and its limits
# ----------------------------------------------------------------------------------------------

def design(points=5):
    """Matrix ``(M'M)^-1`` of ``y = a + b p_A0`` at the five printed pressures (or the first ``points``)."""
    M = np.c_[np.ones(points), P_TOTAL[:points] / (1 + WATER)]
    return M, np.linalg.inv(M.T @ M)


def covariance_factors(k, KA, points=5):
    """Factors on the relative limits of ``k`` and ``K_A`` when the covariance of a and b is restored."""
    _, C = design(points)
    a, b = 1 / math.sqrt(k * KA), math.sqrt(KA / k)
    v = C[0, 0] / a**2 + C[1, 1] / b**2
    q = 2 * C[0, 1] / (a * b) / v
    return math.sqrt(1 + q), math.sqrt(1 - q)


def fit_fig5(data, i, dof=3, points=5):
    """Regression of Fig. 5 at temperature ``i``: k, K_A and the 95 % limit of k without and with the covariance."""
    M, C = design(points)
    y = data.f5[i, :points]
    coef, *_ = np.linalg.lstsq(M, y, rcond=None)
    a, b = coef
    s2 = float(((y - M @ coef)**2).sum()) / (points - 2)
    k, KA = 1 / (a * b), b / a
    v0 = s2 * (C[0, 0] / a**2 + C[1, 1] / b**2)
    v1 = v0 + s2 * 2 * C[0, 1] / (a * b)
    tq = float(student_t.ppf(0.975, dof))
    return k, KA, tq * k * math.sqrt(v0), tq * k * math.sqrt(v1)


def study_table1(cfg, data):
    """Equal relative limits (Tables 1, 2, 4, 5), Table 1 from Fig. 5, and the F values of Table 3."""
    fac = [covariance_factors(data.tab["1", "k", t][0], data.tab["1", "K_A", t][0], cfg.points) for t in TEMPS]
    overlap = 0
    for table in "1245":
        for i, t in enumerate(TEMPS):
            (k, dk), (a, da) = data.tab[table, "k", t], data.tab[table, "K_A", t]
            da, h = da * (fac[i][1] if cfg.cov_on_KA else 1.0), 0.005
            overlap += (dk - h) / (k + h) <= (da + h) / (a - h) and (da - h) / (a + h) <= (dk + h) / (k - h)
    fits = [fit_fig5(data, i, cfg.dof, cfg.points) for i in range(6)]
    gaps = []
    for t, (_, _, l0, l1) in zip(TEMPS, fits):
        printed = data.tab["1", "k", t][1]
        gaps.append(abs(math.log(l1 / printed)) - abs(math.log(l0 / printed)))
    F = data.t3[:, 5] * cfg.F_scale
    floor = data.t3[:, 2:5].max(axis=1)**2 / 3        # t of b, c, e: the three regressors
    return {"tab": data.tab, "fits": fits, "fac": fac, "c10_overlap": int(overlap), "c11_closer": int((np.array(gaps) > 0).sum()),
            "c11_margin": float(np.abs(gaps).min()), "F_floor": floor, "c12_count": int((floor > F).sum()),
            "c12_margin": float(np.abs(floor / F - 1).min())}


# ----------------------------------------------------------------------------------------------
# Study 5: rival rate laws, all constants refitted
# ----------------------------------------------------------------------------------------------

BOTH = "two sites, K_R and H2 diss."   # K_R p_R + sqrt(K_S p_S), both adsorption terms
LAWS = {  # name: (kind, exponent)
    "two sites": ("sites", 2), "three sites": ("sites", 3), "two sites, K_R=0, H2 diss.": ("diss", 2),
    "three sites, K_R=0, H2 diss.": ("diss", 3), "two sites, K_R and H2 diss.": ("dissK", 2), "single site": ("sites", 1), "desorption": ("des", 1), "adsorption": ("ads", 1)}
START = {  # ln and slope of k, K_A, K_R + K_S at 250 C
    "sites2": (0.67, 8.1, -0.76, -1.8, 1.2, -4.8), "sites3": (1.2, 8.0, -1.6, -1.4, 0.3, -4.4),
    "sites1": (-0.9, 8.4, 6.3, -7.3, 8.0, -8.4), "diss2": (0.7, 8.0, -0.7, -1.9, 0.6, -6.0),
    "diss3": (1.3, 8.0, -1.5, -1.5, -1.1, -5.6), "des1": (-0.5, -4.8, -0.9, 4.9, 0.4, -13.0), "ads1": (-1.6, 7.5, 0.5, 2.4, -8.0, -20.0)}


def rival_constants(q, z, nc=3):
    """``k, K_A, K_R + K_S`` (``nc = 3``) or ``k, K_A, K_R, K_S`` (``nc = 4``) at ``z = 1000/T - 1000/523.16`` from ln and slope of each."""
    return tuple(np.exp(q[2 * i] - q[2 * i + 1] * z) for i in range(nc))


def rival_rate(kind, n, c, P, x, K):  # codehealth: allow params -- one rate law, its constants and one state
    """Rival rate laws (CHOSEN by the page) for pure feed with constants ``c``."""
    k, KA, *KB = c
    N = 1 + WATER + x
    pA, pR = (1 - x) * P / N, x * P / N
    if kind == "dissK":   # K_R p_R + sqrt(K_S p_S) with p_S = p_R: every run is a pure feed
        ads = KA * pA + KB[0] * pR + np.sqrt(KB[1] * pR)
        return k * KA * (pA - pR**2 / K) / (1 + ads)**n
    KB = KB[0]
    if kind == "des":
        g = K * pA / np.maximum(pR, 1e-9)
        return k * (g - pR) / (1 + KA * pA + KB * g)
    if kind == "ads":
        return k * (pA - pR**2 / K) / (1 + KA * pR**2 / K + KB * pR)
    ads = KA * pA + (np.sqrt(KB * pR) if kind == "diss" else KB * pR)
    return k * KA * (pA - pR**2 / K) / (1 + ads)**n


class Refit:
    """Least squares of ``ln(model/measured)``, equal weights, over conversions and initial rates.

    Parameters
    ----------
    runs : array
        Conversions, rows T, p_t, W/F_A0, x.
    r0 : array or None
        Initial rates, shape (6, 5).
    K : array
        Equilibrium constant per run; ``free_K`` refits ``ln K`` and its slope instead.
    """

    def __init__(self, runs, r0, K, T0=273.16, free_K=False, kr=1.0):  # codehealth: allow params -- the data and settings of one fit
        self.kr = kr
        self.T, self.P, self.W, self.x = runs.T
        self.z = 1e3 * (1 / (self.T + T0) - 1 / (250 + T0))
        self.K, self.free_K = K, free_K
        self.r0 = None if r0 is None else r0.ravel()
        self.z0 = np.repeat([1e3 * (1 / (t + T0) - 1 / (250 + T0)) for t in TEMPS], 5)
        self.P0 = np.tile(P_TOTAL, 6)

    def consts(self, kind, q, z):
        """Constants at ``z``; ``kr`` scales K_R of the law with both adsorption terms."""
        c = rival_constants(q, z, 4 if kind == "dissK" else 3)
        return (c[0], c[1], c[2] * self.kr, c[3]) if kind == "dissK" else c

    def march(self, kind, n, q, K, steps=12):  # codehealth: allow params -- one rate law and its constants
        """Conversions by fixed-step RK4 in ``sqrt(W/F_A0)``; a tuple ``q`` holds the constants of each run."""
        x, h, c3 = np.full_like(self.W, 1e-8), 1 / steps, q if isinstance(q, tuple) else self.consts(kind, q, self.z)
        f = lambda x, u: 2 * u * self.W * rival_rate(kind, n, c3, self.P, np.minimum(np.maximum(x, 0), 0.95), K)   # noqa: E731
        for u in np.arange(steps) * h:
            a = f(x, u)
            b = f(x + h / 2 * a, u + h / 2)
            c = f(x + h / 2 * b, u + h / 2)
            x = x + h / 6 * (a + 2 * b + 2 * c + f(x + h * c, u + h))
        return x

    def residual(self, q, kind, n):
        """Logarithmic residuals; the exponent is the last unknown when ``n`` is None."""
        n = q[-1] if n is None else n
        j = 8 if kind == "dissK" else 6
        K = np.exp(q[j] - q[j + 1] * self.z) if self.free_K else self.K
        out = [np.log(np.maximum(self.march(kind, n, q, K), 1e-9) / self.x)]
        if self.r0 is not None:
            r = rival_rate(kind, n, self.consts(kind, q, self.z0), self.P0, np.full(30, 1e-8), 1e9)
            out.append(np.log(np.maximum(r, 1e-12) / self.r0))
        return np.clip(np.nan_to_num(np.concatenate(out), nan=5.0), -5, 5)

    def fit(self, kind, n, start=None):
        """Fit all constants; returns SSE, constants and, with a free exponent, its linearised 95 % half range."""
        q0 = list(start if start is not None else START[f"{kind}{n or 2}"])
        scale = [0.3, 3.0] * (4 if kind == "dissK" else 3)
        if self.free_K:
            q0, scale = q0 + [-1.8, 14.0], scale + [0.3, 3.0]
        if n is None:
            q0, scale = q0 + [2.0], scale + [0.3]
        s = least_squares(self.residual, q0, args=(kind, n), x_scale=scale, max_nfev=200, ftol=1e-11, xtol=1e-11, gtol=1e-11)
        out = {"sse": float(2 * s.cost), "q": s.x, "status": s.status, "rms_x": float(np.sqrt((s.fun[:len(self.x)]**2).mean()))}
        if n is None:
            dof = len(s.fun) - len(q0)
            var = 2 * s.cost / dof * np.linalg.inv(s.jac.T @ s.jac)[-1, -1]
            out["n"], out["half"] = float(s.x[-1]), float(student_t.ppf(0.975, dof) * math.sqrt(var))
        return out


def _rates(cfg, data, fig):
    """Initial rates of Fig. 4, or of Fig. 5 from its ordinate, shape (6, 5)."""
    r = data.f4 if fig == "Fig. 4" else data.p5 / (data.f5**2 if cfg.sqrt5 else data.f5)
    return r * np.array([1, 1, 1, 1, cfg.rate_10atm])


def study_rivals(cfg, data):
    """The verdict set of the discrimination: 66 conversions and the 30 rates of Fig. 5."""
    K66 = np.array([data.k_eq(t) for t in data.conv66[:, 0]])
    f = Refit(data.conv66, _rates(cfg, data, "Fig. 5"), K66, cfg.T0)
    two, three, free = f.fit("sites", 2), f.fit("sites", 3), f.fit("sites", None)
    again = max(abs(f.fit("sites", 2, START["sites3"])["sse"] / two["sse"] - 1), abs(f.fit("sites", 3, START["sites2"])["sse"] / three["sse"] - 1))
    # the fixed-step march of the refits against the closed form, eq. (16) at R_line, 66 runs
    c = [np.array(q) for q in zip(*(eq16(data, t, cfg.R_line, cfg) for t in data.conv66[:, 0]))]
    exact = recalculated(data, data.conv66, cfg.R_line, cfg)
    gap = np.abs(f.march("sites", 2, (c[0], c[1], c[2] + c[3]), K66, cfg.rk_steps) / exact - 1).max()
    return {"march_gap": float(gap), "second_start": float(again), "two": two, "three": three, "free": free, "c13_ratio": three["sse"] / two["sse"], "c13_n": free["n"],
            "c13_half": free["half"], "c13_upper": free["n"] + free["half"], "c13_lower": free["n"] - free["half"]}


def study_rival_sets(cfg, data):
    """Other data sets, a refitted K(T) and other laws: SSE relative to two sites."""
    off = 1.0 if cfg.reverse else 1e9
    K_of = lambda runs: off * np.array([data.k_eq(t) for t in runs[:, 0]])   # noqa: E731
    r5, r4 = _rates(cfg, data, "Fig. 5"), _rates(cfg, data, "Fig. 4")
    K43 = np.array([data.k_line(t) for t in data.conv43[:, 0]])
    sets = [("66 conversions + Fig. 5 rates", Refit(data.conv66, r5, K_of(data.conv66), cfg.T0, kr=cfg.kr_diss)),
            ("the same, K(T) refitted", Refit(data.conv66, r5, K_of(data.conv66), cfg.T0, True, cfg.kr_diss)),
            ("66 conversions + Fig. 4 rates", Refit(data.conv66, r4, K_of(data.conv66), cfg.T0, kr=cfg.kr_diss)),
            ("66 conversions alone", Refit(data.conv66, None, K_of(data.conv66), cfg.T0, kr=cfg.kr_diss)),
            ("43 plotted conversions + Fig. 5 rates", Refit(data.conv43, r5, K43, cfg.T0, kr=cfg.kr_diss)),
            ("the same, K(T) refitted ", Refit(data.conv43, r5, K43, cfg.T0, True, cfg.kr_diss))]
    table = {}
    for name, f in sets:
        ref = f.fit("sites", 2)
        row = {"two sites": (1.0, ref)}
        for law in ("three sites", "two sites, K_R=0, H2 diss.", "three sites, K_R=0, H2 diss."):
            q = f.fit(*LAWS[law])
            row[law] = (q["sse"] / ref["sse"], q)
        q = f.fit(*LAWS[BOTH], start=list(ref["q"][:6]) + [-4.0, 0.0])   # the two-site fit with K_S small
        row[BOTH] = (q["sse"] / ref["sse"], q)
        row["free"] = f.fit("sites", None)
        table[name] = row
    # one temperature: slopes have no meaning, so only the three constants are free
    b = data.conv29
    f = Refit(b, None, np.full(len(b), off * K_BOOK), cfg.T0, kr=cfg.kr_diss)
    f.z = np.zeros(len(b))
    one = {}
    for law in ("two sites", "three sites", "two sites, K_R=0, H2 diss.", "three sites, K_R=0, H2 diss.", BOTH):
        kind, n = LAWS[law]
        u0 = [1.5, -1.0, 1.0] + ([-4.0] if kind == "dissK" else [])
        s = least_squares(lambda u: f.residual(np.insert(u, np.arange(1, len(u) + 1), 0), kind, n),   # noqa: B023
                          u0, ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=400)
        one[law] = float(2 * s.cost)
    return {"rival_table": table, "one_T": {k: v / one["two sites"] for k, v in one.items()}}


def study_kr_law(cfg, data):
    """The law with both adsorption terms against two sites on the full set and on the 66 conversions alone (the two claims only)."""
    K66 = np.array([data.k_eq(t) for t in data.conv66[:, 0]])
    out = {}
    for tag, rates in (("kr_diss_66", _rates(cfg, data, "Fig. 5")), ("kr_diss_conv", None)):
        f = Refit(data.conv66, rates, K66, cfg.T0, kr=cfg.kr_diss)
        ref = f.fit("sites", 2)
        out[tag] = f.fit(*LAWS[BOTH], start=list(ref["q"][:6]) + [-4.0, 0.0])["sse"] / ref["sse"]
    return out


def study_rival_laws(cfg, data):
    """Laws with another rate-controlling step or one site on the verdict set: SSE relative to two sites."""
    f = Refit(data.conv66, _rates(cfg, data, "Fig. 5"), np.array([data.k_eq(t) for t in data.conv66[:, 0]]), cfg.T0)
    ref = f.fit("sites", 2)["sse"]
    return {"other_laws": {law: f.fit(*LAWS[law])["sse"] / ref for law in ("desorption", "single site", "adsorption")}}


def study_initial(cfg, data):
    """Initial rates alone, two constants per temperature: rms of three sites over two, in y and in ln r."""
    p = P_TOTAL / (1 + WATER)
    out, count = {}, {}
    for fig in ("Fig. 5", "Fig. 4"):
        r = _rates(cfg, data, fig)
        for kind in ("y", "ln"):
            s = {n: np.array([_profile(n, ri, p, kind) for ri in r]) for n in (2, 3)}
            out[fig, kind] = float(math.sqrt(s[3].sum() / s[2].sum()))
            count[fig, kind] = int((s[2] < s[3]).sum())
    return {"initial": out, "initial_count": count, "c14_fig5": out["Fig. 5", "y"], "c14_fig4": out["Fig. 4", "y"]}


def _profile(n, r, p, kind):
    """Smallest sum of squares for exponent ``n``: scale constant eliminated, K_A scanned and refined."""
    lk = np.linspace(-8, 8, 1601)
    y = np.sqrt(p / r)
    for _ in range(3):
        g = n * np.log1p(np.exp(lk)[:, None] * p)
        if kind == "ln":
            d = np.log(p) + lk[:, None] - g - np.log(r)
            s = ((d - d.mean(axis=1, keepdims=True))**2).sum(axis=1)
        else:
            h = np.exp((g - lk[:, None]) / 2)
            s = ((h * (h @ y / (h**2).sum(axis=1))[:, None] - y)**2).sum(axis=1)
        i = int(s.argmin())
        if i in (0, len(lk) - 1):
            raise RuntimeError("K_A at the end of its scan")
        lk = np.linspace(lk[i - 1], lk[i + 1], 401)
    return float(s.min())


# ----------------------------------------------------------------------------------------------
# Study 6: the constants free of R_g
# ----------------------------------------------------------------------------------------------

def study_restated(cfg, data):
    """``E/R_g`` of eq. (16) with the constant of the lines, and the catalyst for a chosen conversion at 275 C, 1 atm."""
    names = ("k", "K_A", "K_R", "K_S")
    E = {c: abs(data.arr["5", c][0]) / cfg.R_line for c in names}
    w = {R: space_time(cfg.x40, 1.0, eq16(data, 275, R, cfg), K_BOOK) for R in (cfg.R_usual, cfg.R_line)}
    sens = [E["k"] / (t + cfg.T0) for t in TEMPS]
    k5 = data.cells("5", "k")
    dev = {R: max(abs(eq16(data, t, R, cfg)[0] / v - 1) for t, v in zip(TEMPS, k5)) for R in (cfg.R_usual, cfg.R_line)}
    ratio = {t: [a / b - 1 for a, b in zip(eq16(data, t, cfg.R_usual, cfg), eq16(data, t, cfg.R_line, cfg))] for t in TEMPS}
    return {"E_over_R": E, "E_kJ": {c: v * R_SI / 1e3 for c, v in E.items()}, "WF": w, "catalyst": w[cfg.R_usual] / w[cfg.R_line] - 1,
            "reuse_k_dev": dev[cfg.R_line], "reuse_k_dev_usual": dev[cfg.R_usual],
            "sens_min": min(sens), "sens_max": max(sens), "ratio": ratio,
            "k_low_min": min(-v[0] for v in ratio.values()), "k_low_max": max(-v[0] for v in ratio.values()),
            "ads_high_min": min(min(v[1:]) for v in ratio.values()), "ads_high_max": max(max(v[1:]) for v in ratio.values())}


STUDIES = {"lines": study_lines, "fig6": study_fig6, "table6": study_table6, "readings6": study_readings6,
           "rivals6": study_rivals6, "conversions": study_conversions, "numerics": study_numerics, "fig7": study_fig7,
           "conv_readings": study_conv_readings, "table1": study_table1, "rivals": study_rivals,
           "rival_sets": study_rival_sets, "kr_law": study_kr_law, "rival_laws": study_rival_laws,
           "initial": study_initial, "restated": study_restated}


def _claims_table6(R, cfg):
    three = (R["c15_mean_200"], R["c16_mean_200"], R["fig4_mean_200"])
    share = R["T"].data.t6_mean
    return {"c16_line_lo": min(three), "c16_line_hi": max(three),
            "c16_share_lo": min(three) / share, "c16_share_hi": max(three) / share}


def _span(name, values):
    """``{name_lo, name_hi}`` of a list."""
    v = list(values)
    return {name + "_lo": min(v), name + "_hi": max(v)}


def _claims_rivals6(R, cfg):
    D = {"c17_pairs_max_R": max(p[1] for p in R["pairs"]), **_span("loo", R["loo"])}
    for tag, name in (("rival_fk", "factor on k"), ("rival_shift", "temperature shift, K")):
        v = [q for (_, n), q in R["rival"].items() if n == name]
        D.update(_span(tag, [q[0] for q in v]))
        D[tag + "_gap"] = max(q[1] for q in v)
    D.update(_span("mixed_R", [m["R"] for m in R["mixed"]]))
    D.update(_span("mixed_gap", [m["gap"] for m in R["mixed"]]))
    D.update(_span("mixed_mean", [m["m2000"] for m in R["mixed"]]))
    D.update(_span("mixed_alone", [m["a2000"] for m in R["mixed"]]))
    D.update(_span("scatter", R["scatter"].values()))
    return D


def _claims_conversions(R, cfg):
    return {"low29_usual": -R["c4_mean_usual"], "low29_line": -R["c4_mean_line"]}


def _claims_readings(R, cfg):
    usual, line = dict(R["conv_table"])["37 plotted runs, other temperatures"]
    D = {"conv37_usual": usual[0], "conv37_line": line[0], "series_285": float(R["series"][285.0, 1.0][1])}
    for (n, Rg), (factor, rms) in R["free_k"].items():
        tag = f"free{n}_" + ("usual" if Rg == cfg.R_usual else "line")
        D[tag], D[tag + "_rms"] = factor, rms
    return D


def _claims_table1(R, cfg):
    k1, a1 = (np.array([R["tab"]["1", c, t][0] for t in TEMPS]) for c in ("k", "K_A"))
    f = np.array(R["fits"])
    return {"fig5_k_dev": float(np.abs(f[:, 0] / k1 - 1).max()), "fig5_KA_dev": float(np.abs(f[:, 1] / a1 - 1).max()),
            **_span("cov_k", [q[0] for q in R["fac"]]), **_span("cov_KA", [q[1] for q in R["fac"]])}


def _claims_rivals(R, cfg):
    return {"c13_holds": int(R["c13_lower"] < 2 < R["c13_upper"] < 3),
            "c13_margin": min(abs(2 - R["c13_lower"]), abs(3 - R["c13_upper"]))}


def _claims_sets(R, cfg):
    t, diss = R["rival_table"], "two sites, K_R=0, H2 diss."
    return {"set_fig4": t["66 conversions + Fig. 4 rates"]["three sites"][0], "set_conv": t["66 conversions alone"]["three sites"][0],
            "set_29": R["one_T"]["three sites"], "diss_66": next(iter(t.values()))[diss][0], "diss_66_Kfree": t["the same, K(T) refitted"][diss][0],
            "diss_43_Kfree": t["the same, K(T) refitted "][diss][0],
            "kr_diss_66": next(iter(t.values()))[BOTH][0], "kr_diss_conv": t["66 conversions alone"][BOTH][0]}


def _claims_restated(R, cfg):
    return {**{f"r6_{c}": q for c, q in R["E_over_R"].items()}, **{f"r6_{c}_kJ": q for c, q in R["E_kJ"].items()}}


DERIVED = {  # a result that marks the study: its derived claim values
    "c15_mean_200": _claims_table6, "pairs": _claims_rivals6, "c4_mean_line": _claims_conversions, "conv_table": _claims_readings,
    "fits": _claims_table1, "c13_n": _claims_rivals, "rival_table": _claims_sets, "E_over_R": _claims_restated,
    "other_laws": lambda R, cfg: {"other_laws_min": min(R["other_laws"].values())},
    "initial": lambda R, cfg: {"ln_fig5": R["initial"]["Fig. 5", "ln"], "ln_fig4": R["initial"]["Fig. 4", "ln"]}}


def claim_values(R, cfg):
    """Flat ``{claim name: value}`` from the merged study results that are present in ``R``."""
    D = {k: v for k, v in R.items() if isinstance(v, (int, float, np.floating, np.integer))}
    for marker, derive in DERIVED.items():
        if marker in R:
            D.update(derive(R, cfg))
    return D


def run(cfg, only, data):
    """Run the named studies with one configuration and merge their results."""
    out = {}
    for name in only:
        out.update(STUDIES[name](cfg, data))
    return out


# ----------------------------------------------------------------------------------------------
# Check values
# ----------------------------------------------------------------------------------------------

def check_values(data):
    """The page's value for every row of ``data/check_values.csv``."""
    cfg, v = Config(), {}
    L = study_lines(cfg, data)
    v["mean_inv_T"], v["lines_closer_at_2000"] = L["X"], L["c1_closer"]
    for r in L["rows"]:
        tag = f"T{r['table']}_{r['c']}_"
        v[tag + "offset_R1987"], v[tag + "offset_R2000"], v[tag + "R_through_mean"] = r["usual"], r["line"], r["R"]
    for c, R in study_fig6(cfg, data)["R6"].items():
        v[f"fig6_{c}_R_through_line"] = R
    for t in TEMPS:
        v[f"Keq_{t}"] = data.k_line(t)
        for tag, R in (("R1987", 1.987), ("R2000", 2.0)):
            k, KA, KR, KS = eq16(data, t, R)
            v[f"k_{t}_{tag}"], v[f"KA_{t}_{tag}"], v[f"KRS_{t}_{tag}"] = k, KA, KR + KS
    v["k_ratio_1987_2000_250"] = v["k_250_R1987"] / v["k_250_R2000"]
    _check_conversions(data, v)
    _check_table6(cfg, data, v)
    _check_table1(data, v)
    return v


def _check_conversions(data, v):
    c, K = eq16(data, 250, 2.0), data.k_line(250)
    v["T_x"], v["T_x_eq"] = conversion(0.88, 1.0, c, K), x_equilibrium(1.0, K)
    v["T_rate_inlet"], v["T_rate_outlet"] = rate(0.0, 1.0, c, K), rate(v["T_x"], 1.0, c, K)
    v["T_x_R1987"] = conversion(0.88, 1.0, eq16(data, 250, 1.987), K)
    line = {"K_of": data.k_line}
    ends = [(225, 1, 1.6), (235, 1, 1.6), (250, 1, 1.6), (250, 4, 1.6), (250, 10, 0.88), (265, 1, 1.6), (275, 1, 1.6), (285, 1, 0.88)]
    for tag, R in (("R1987", 1.987), ("R2000", 2.0)):
        for t, P, W in ends:
            v[f"x_{t}_{P}atm_WF{W}_{tag}"] = conversion(W, P, eq16(data, t, R), data.k_line(t))
        s = stats(recalculated(data, data.conv43, R, **line), data.conv43)
        v[f"conv43_mean_{tag}"], v[f"conv43_rms_{tag}"], v[f"conv43_low_{tag}"] = s
        v[f"WF_x04_275_{tag}"] = space_time(0.4, 1.0, eq16(data, 275, R), data.k_line(275))
    v["WF_ratio_x04_275"] = v["WF_x04_275_R1987"] / v["WF_x04_275_R2000"]
    v["conv43_R_zero_mean"] = one_root(lambda R: stats(recalculated(data, data.conv43, R, **line), data.conv43)[0], 1.95, 2.05, n_scan=8)
    x7 = study_fig7(Config(), data)["x7"]
    for P in (1, 4, 10):
        v[f"fig7_curve_{P}atm_end_x_model"] = x7[data.f7c[:, 1] == P][-1]
    for tag, R in (("R1980", 1.98), ("R1987", 1.987), ("R2000", 2.0)):
        x = recalculated(data, data.conv29, R)
        v[f"conv29_mean_{tag}"], v[f"conv29_rms_{tag}"], _ = stats(x, data.conv29)
        v[f"x_275_1atm_WF4.54_{tag}"], v[f"x_275_10atm_WF1.6_{tag}"] = x[8], x[28]


def _check_table6(cfg, data, v):
    T = Table6(cfg, data)
    for tag, R in (("R1980", 1.98), ("R1987", 1.987), ("R2000", 2.0)):
        for s, key in (("Table 1", "table1"), ("Fig. 5", "fig5")):
            c = T.column(R, s)
            v[f"table6_from_{key}_mean_{tag}"], v[f"table6_from_{key}_rms_gap_{tag}"] = c.mean(), T.gap(c)
            if key == "table1":
                v.update({f"table6_from_table1_{t}_{tag}": q for t, q in zip(TEMPS, c)})


def _check_table1(data, v):
    p = P_TOTAL / (1 + WATER)
    v["t_975_3"], v["corr_ab_table1"] = float(student_t.ppf(0.975, 3)), -p.mean() / math.sqrt((p**2).mean())
    q = study_table1(Config(), data)
    for t, f, c in zip(TEMPS, q["fits"], q["fac"]):
        v[f"fig5_k_{t}"], v[f"fig5_KA_{t}"], v[f"fig5_limit_k_nocov_{t}"], v[f"fig5_limit_k_cov_{t}"] = f
        v[f"cov_factor_k_{t}"], v[f"cov_factor_KA_{t}"] = c
    for t, f in zip((225, 250, 275), q["F_floor"]):
        v[f"F_lower_bound_{t}"] = f

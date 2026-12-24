"""Virial isotherm rows of Lopes et al. (2009, 2011) and an isothermal pymrm column for J1.18.

Units: pressure in bar, loading in mol/kg, specific area in m2/kg, temperature in K, A in m2/mol,
B in m4/mol2. The equations are those of Table 3 of Lopes et al. (2009), p. 3979.
"""

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sps
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares, minimize_scalar

from pymrm import ConvFluxTVD, compute_boundary_values, construct_div, construct_grad, newton, upwind, vanleer
from pymrm.checks import find_roots, observed_orders

R = 8.314462618          # J/mol/K
GASES = ("H2", "CO2", "CO", "CH4", "N2")
# K_inf (mol/kg/bar), -dH (J/mol), A0, A1, B0, B1: Table 7 of the 2009 paper (p. 3984)
TABLE_2009 = {
    "CO2": (8.06e-5, 28020.0, 0.081e5, 45.31e6, -0.365e11, 92.247e11),
    "H2": (2.12e-3, 7260.0, -1.917e5, 0.1994e6, -4.015e11, 7315.4e11),
    "CH4": (2.29e-4, 23180.0, 12.808e5, -294.44e6, -6.101e11, 1745.7e11),
    "CO": (7.63e-5, 23230.0, -0.149e5, -105.46e6, -2.407e11, 528.18e11),
    "N2": (3.06e-4, 18270.0, 11.989e5, -278.79e6, -13.758e11, 3988.6e11),
}
# the same constants as printed in Table 3 of the 2011 paper (p. 305), typed separately
TABLE_2011 = {
    "H2": (2.12e-3, 7260.0, -1.917e5, 0.1994e6, -4.015e11, 7315.4e11),
    "CO2": (8.06e-5, 28020.0, 0.081e5, 45.31e6, -0.365e11, 92.247e11),
    "CO": (7.63e-5, 23230.0, -0.149e5, -105.46e6, -2.407e11, 528.18e11),
    "CH4": (2.29e-4, 23180.0, 12.808e5, -294.44e6, -6.101e11, 1745.7e11),
    "N2": (3.06e-4, 18270.0, 11.989e5, -278.79e6, -13.758e11, 3988.6e11),
}
HALF_UNIT = (0.005e-5, 5.0, 0.0005e5, 0.005e6, 0.0005e11, 0.005e11)      # half a unit of the CO entries
CONTROLS = (("CO2", 323), ("CH4", 303), ("CH4", 323), ("N2", 303), ("N2", 323), ("H2", 303), ("H2", 323))
FEEDS = {1: (0.70, 0.30, 0, 0, 0), 2: (0.90, 0.10, 0, 0, 0), 3: (0.20, 0.80, 0, 0, 0),
         4: (0.70, 0.26, 0.04, 0, 0), 5: (0.73, 0.23, 0.012, 0.021, 0.007)}        # 2011 Table 2, order GASES
FEED_PSA = (0.79, 0.17, 0.012, 0.021, 0.007)                                       # 2011 Table 8
DAX = {"FB1": 1.46e-5, "FB4": 1.37e-5, "FB5": 1.33e-5, "PSA1_4": 1.26e-5, "PSA5_14": 0.628e-5,
       "PSA15_17": 0.679e-5}                                                       # m2/s, 2011 Table 6
RATE = {"H2": (46.35, 8510.0), "CO2": (35.64, 17600.0), "CO": (4.955, 10800.0)}    # 1/s, J/mol, Table 6
# run: t_feed, t_blow, t_purge (s), recovery (%), productivity (mol/kg/day); 2011 Table 8, p. 307
TABLE8 = {1: (100, 200, 30, 70.96, 91.6), 2: (100, 200, 45, 68.68, 85.6), 5: (100, 200, 30, 47.10, 60.5),
          6: (120, 200, 30, 57.17, 84.7), 3: (100, 200, 30, 82.40, 106.3), 4: (100, 200, 45, 79.98, 99.4),
          7: (100, 200, 30, 67.50, 86.4), 8: (120, 200, 30, 74.17, 109.4), 9: (120, 150, 30, 74.34, 122.7),
          10: (120, 150, 20, 75.77, 128.8), 11: (110, 150, 20, 72.55, 115.6), 12: (110, 100, 20, 72.77, 133.1),
          13: (110, 70, 20, 72.88, 146.0), 14: (120, 70, 20, 76.14, 161.6), 15: (100, 200, 30, 70.26, 90.3),
          16: (120, 70, 20, 78.48, 165.9), 17: (120, 70, 35, 76.34, 154.7)}


class NoLoading(ValueError):
    """The isotherm row has no loading at the pressure asked for; ``last`` is the last pressure (bar) that has one."""

    def __init__(self, last, asked):
        super().__init__(f"no loading at {asked:.4g} bar: the row reaches {last:.4g} bar at most")
        self.last = last


@dataclass(frozen=True)
class Config:
    """Isotherm reading and bed; every defect of the break table enters through a field."""

    S: float = 0.971e6            # m2/kg, BET area of AC5-KS (2009 Table 1); CHOSEN as the S of the isotherm
    co_printed: tuple = TABLE_2009["CO"]
    A1_reversed: float = 105.46e6
    table_2011: tuple = tuple(TABLE_2011[g] for g in GASES)
    b_factor: float = 1.0         # 0 leaves the B term out
    heat_sign: float = 1.0        # -1 turns the sign of the heat term in K_H
    mix: float = 0.5              # A_ij = mix (A_i + A_j)
    bound_gas: str = "CO"         # row whose signs of A and B are judged
    border: float = 0.9           # bar; the comparison is made above it (CHOSEN)
    # bed and feed, 2011 Table 1 (p. 304) and Table 2 (p. 305)
    m: float = 0.2456             # kg
    L: float = 0.267              # m
    V: float = 5.24e-4            # m3
    eps: float = 0.404
    eps_p: float = 0.627
    d_p: float = 2.9e-3           # m
    Q: float = 5e-5               # m3/s, "Measured at 298 K"
    p_ref: float = 101325.0       # Pa, CHOSEN reference of Q
    P: float = 5.0                # bar
    T: float = 323.0              # K
    feed: tuple = FEEDS[4]        # fractions of H2, CO2, CO (all three positive), CH4, N2 (both zero in the column)
    omega_c: float = 15.0         # LDF factor, not printed: CHOSEN
    scale_line: bool = True       # the drawn outlet line of run 4 is scaled to end at the feed
    scale_line_co2: bool = False  # the drawn CO2 line of run 4 as read from the axis; True scales it to end at the feed
    border_high: float = 1.5      # bar; second border of the fit with A as printed (CHOSEN)
    read_p: float = 0.02          # bar; reading error of the pressures of Fig. 4 (sidecar)
    T_read_shift: float = 0.0     # K; defect: the drawn inlet temperature of Fig. 10a read too high

    @property
    def co_reversed(self):
        """The printed CO row with the sign of A1 reversed."""
        r = list(self.co_printed)
        r[3] = self.A1_reversed
        return tuple(r)

    @property
    def feed_flow(self):
        """Feed (mol/s)."""
        return self.Q * self.p_ref / (R * 298.0)

    @property
    def eps_total(self):
        """Bed voids plus pellet macropores."""
        return self.eps + (1 - self.eps) * self.eps_p

    def c_total(self, P=None, T=None):
        """Total gas concentration (mol/m3)."""
        return (P or self.P) * 1e5 / (R * (T or self.T))

    def velocity(self, P=None, T=None):
        """Superficial feed velocity (m/s)."""
        return self.feed_flow * self.L / (self.V * self.c_total(P, T))


# ---------------------------------------------------------------------------------------------- isotherm
def coefficients(row, T, cfg):
    """Henry constant, A and B of one row at T."""
    k, h, a0, a1, b0, b1 = row
    return k * np.exp(cfg.heat_sign * h / (R * T)), a0 + a1 / T, cfg.b_factor * (b0 + b1 / T)


def pressure(q, KH, A, B, S):
    """Pressure (bar) of a pure gas at loading q: the Virial equation as printed."""
    x = np.asarray(q, float) / S
    return q / KH * np.exp(2 * A * x + 1.5 * B * x * x)


def pressure_maximum(KH, A, B, S):
    """First maximum of the pressure over loading, ``(p, q)``; ``(inf, inf)`` when the pressure always rises.

    d ln p / d ln q = 1 + 2 A x + 3 B x**2 with x = q/S; its smallest positive root is the maximum.
    """
    disc = A * A - 3 * B
    if disc < 0:
        return np.inf, np.inf
    # x = 1/(-A +- sqrt(disc)), the form without cancellation
    x = [1 / d for d in (-A + np.sqrt(disc), -A - np.sqrt(disc)) if d > 0]
    if not x:
        return np.inf, np.inf
    q = min(x) * S
    return float(pressure(q, KH, A, B, S)), float(q)


def pure_loading(p, KH, A, B, S):
    """Loading (mol/kg) of a pure gas at p (bar), on the branch that starts at zero loading.

    Newton from zero, kept inside a bracket that ends at the pressure maximum, so the second solution of a row
    with a maximum is never returned. Raises `NoLoading` above the maximum.
    """
    p = np.asarray(p, float)
    pm, qm = pressure_maximum(KH, A, B, S)
    if np.any(p > pm):
        raise NoLoading(pm, float(np.max(p)))
    q, lo = np.zeros_like(p), np.zeros_like(p)
    if np.isfinite(qm):
        hi = np.full_like(p, qm)
    else:
        hi = np.maximum(KH * p, 1e-300)
        while np.any(pressure(hi, KH, A, B, S) < p):
            hi = np.where(pressure(hi, KH, A, B, S) < p, 2 * hi, hi)
    for _ in range(200):
        x = q / S
        e = np.exp(2 * A * x + 1.5 * B * x * x)
        f = q * e - KH * p
        lo, hi = np.where(f <= 0, q, lo), np.where(f > 0, q, hi)
        d = e * (1 + 2 * A * x + 3 * B * x * x)
        new = q - f / np.where(d > 0, d, np.inf)
        new = np.where((new > lo) & (new < hi) & (d > 0), new, 0.5 * (lo + hi))
        new = np.where(f == 0, q, new)
        done = np.all(np.abs(new - q) <= 4e-16 * np.maximum(np.abs(new), 1e-300))
        q = new
        if done:
            return q
    if np.all(hi - lo <= 1e-13 * hi):
        return q
    raise RuntimeError("pure_loading did not converge")


def exponents(q, A, B, S, mix=0.5):
    """Exponents of the extended Virial equation for loadings q (last axis: gases), and their derivatives."""
    Qt, W, M = q.sum(-1, keepdims=True), (q @ A)[..., None], (q @ B)[..., None]
    e = 2 * mix * (A * Qt + W) / S + (B * Qt**2 + 2 * Qt * M) / (2 * S**2)
    de = 2 * mix * (A[:, None] + A) / S + (Qt[..., None] * (B[:, None] + B) + M[..., None]) / S**2
    return e, de


def isotherm_residual(q, Kp, A, B, S, mix=0.5):
    """q exp(E(q)) - K_H p and its Jacobian over q; regular at p = 0."""
    e, de = exponents(q, A, B, S, mix)
    f = np.exp(e)
    return q * f - Kp, f[..., None] * (np.eye(len(A)) + q[..., None] * de)


def mixture_loading(p, KH, A, B, S, mix=0.5, smallest=1e-10):
    """Loadings at partial pressures p (bar), followed from zero pressure at fixed composition.

    The step in pressure is halved when Newton fails or the determinant of the Jacobian changes sign (a fold).
    Raises `NoLoading` with the last total pressure that has a loading.
    """
    p, KH, A, B = (np.asarray(v, float) for v in (p, KH, A, B))
    lam, step, q, slope = 0.0, 0.05, np.zeros_like(p), KH * p
    while lam < 1.0:
        new = min(1.0, lam + step)
        x, ok = q + (new - lam) * slope, False
        for _ in range(12):
            with np.errstate(over="ignore", invalid="ignore"):
                f, J = isotherm_residual(x, new * KH * p, A, B, S, mix)
            if not np.all(np.isfinite(J)) or np.linalg.det(J) <= 0:
                break
            d = np.linalg.solve(J, f)
            x = x - d
            if np.max(np.abs(d)) <= 1e-14 * max(np.max(np.abs(x)), 1e-30):
                ok = True
                break
        ok = ok or (np.all(np.isfinite(J)) and np.linalg.det(J) > 0 and np.max(np.abs(d)) <= 1e-12 * np.max(np.abs(x)))
        if ok and np.all(x >= 0):
            _, J = isotherm_residual(x, new * KH * p, A, B, S, mix)
            if np.linalg.det(J) > 0:
                q, lam, slope = x, new, np.linalg.solve(J, KH * p)
                step *= 1.6
                continue
        step /= 2
        if step < smallest:
            raise NoLoading(lam * float(p.sum()), float(p.sum()))
    return q


def rows_at(cfg, co, T, gases=GASES):
    """Arrays K_H, A, B of the gases at T with the CO row ``co``."""
    c = [coefficients(co if g == "CO" else TABLE_2009[g], T, cfg) for g in gases]
    return tuple(np.array(v) for v in zip(*c))


def feed_loading(cfg, co, y, T=None, P=None, S=None):
    """Loadings of the feed ``y`` (order GASES, helium the rest) for the gases that are in it, as a dict."""
    act = [g for g, v in zip(GASES, y) if v > 0]
    yy = np.array([v for v in y if v > 0])
    K, A, B = rows_at(cfg, co, T or cfg.T, act)
    q = mixture_loading((P or cfg.P) * yy, K, A, B, S or cfg.S, cfg.mix)
    return dict(zip(act, q))


def last_pressure(cfg, co, y, T, S=None, top=60.0):
    """Last total pressure (bar) at which the row gives a loading for the composition y; ``top`` when none below it."""
    try:
        feed_loading(cfg, co, y, T, top, S)
    except NoLoading as err:
        return err.last
    return top


def held(cfg, y, q, T=None):
    """Gas in the bed at equilibrium with the feed (mmol): voids plus adsorbed."""
    return 1e3 * (cfg.V * cfg.eps_total * cfg.c_total(T=T) * y + cfg.m * q)


# ---------------------------------------------------------------------------------------------- readings
def above(d, cfg):
    """Symbols above the border pressure."""
    k = d["p"] > cfg.border
    return d["p"][k], d["q"][k]


def deviation(row, T, d, cfg, line=False, S=None, everything=False):
    """Relative deviation of a row from the symbols (above the border) or from the authors' line."""
    p, q = (d["lp"], d["lq"]) if line else ((d["p"], d["q"]) if everything else above(d, cfg))
    return pure_loading(p, *coefficients(row, T, cfg), S or cfg.S) / q - 1


def rms(v):
    """Root mean square in per cent."""
    return 100 * float(np.sqrt(np.mean(np.square(v))))


def pooled(row, data, cfg, line=False, S=None, drop=None):
    """Deviations of a CO row at both temperatures; ``None`` when a point has no loading."""
    try:
        v = np.concatenate([deviation(row, T, data["CO", T], cfg, line, S) for T in (303, 323)])
    except NoLoading:
        return None
    return v if drop is None else np.delete(v, drop)


def one_constant_fit(i, lo, hi, data, cfg, line=False, S=None, drop=None, n=41):
    """Best value of constant i of the CO row, the others as printed: ``(value, rms %)``.

    A scan of the range, then a bounded search between the neighbours of its best node.
    """
    def score(v):
        row = list(cfg.co_printed)
        row[i] = v
        d = pooled(tuple(row), data, cfg, line, S, drop)
        return 1e3 if d is None else rms(d)

    grid = np.linspace(lo, hi, n)
    s = np.array([score(v) for v in grid])
    j = int(np.argmin(s))
    if j in (0, n - 1):
        raise RuntimeError("the best value lies at the end of the scan")
    w = grid[1] - grid[0]                                    # search in units of the scan step
    r = minimize_scalar(lambda u: score(grid[j] + u * w), bounds=(-1, 1), method="bounded", options={"xatol": 1e-9})
    return float(grid[j] + r.x * w), float(r.fun)


def specific_area_fit(gas, T, data, cfg):
    """Specific area that brings a row closest to the authors' line (relative rms)."""
    d = data[gas, T]

    def score(s):
        try:
            return rms(deviation(TABLE_2009[gas], T, d, cfg, True, s * 1e6))
        except NoLoading:
            return 1e3

    grid = np.linspace(0.3, 3.0, 55)
    j = int(np.argmin([score(s) for s in grid]))
    r = minimize_scalar(score, bounds=(grid[max(j - 1, 0)], grid[min(j + 1, 54)]), method="bounded",
                        options={"xatol": 1e-10})
    return 1e6 * float(r.x)


def free_fit(T, d, cfg, fixed_A=None, everything=False):
    """K_H and B (and A, unless fixed) free at one temperature: ``(K_H, A, B, rms %)``.

    ln(q/p) is linear in ln K_H, A and B: that gives the start for the search on the relative loadings.
    """
    p, q = (d["p"], d["q"]) if everything else above(d, cfg)
    x = q / cfg.S * 1e6
    cols, rhs = [np.ones_like(x), 1.5 * x**2], np.log(p / q)
    if fixed_A is None:
        cols.append(2 * x)
    else:
        rhs = rhs - 2 * fixed_A * 1e-6 * x
    start = np.linalg.lstsq(np.stack(cols, 1), rhs, rcond=None)[0]

    def unpack(u):
        return np.exp(-u[0]), (u[2] * 1e6 if fixed_A is None else fixed_A), u[1] * 1e12

    def residual(u):
        KH, A, B = unpack(u)
        pm, _ = pressure_maximum(KH, A, B, cfg.S)
        # beyond a maximum the loading at the maximum is used, and the missing pressure is added
        v = pure_loading(np.minimum(p, pm * (1 - 1e-12)), KH, A, B, cfg.S) / q - 1
        return v + np.maximum(p / pm - 1, 0)

    best = min((least_squares(residual, start + s, x_scale=0.1, xtol=1e-12, ftol=1e-12)
                for s in np.array([[0, 0, 0], [0.3, 0.2, 0.1], [-0.3, -0.2, -0.1]])[:, :len(start)]),
               key=lambda r: r.cost)
    return (*unpack(best.x), rms(best.fun))


def corners(row):
    """The 64 combinations of the six printed constants at the ends of their rounding intervals."""
    return [tuple(v + s * h for v, s, h in zip(row, signs, HALF_UNIT))
            for signs in np.array(np.meshgrid(*[[-1, 1]] * 6)).reshape(6, -1).T]


# ---------------------------------------------------------------------------------------------- two fronts
def two_fronts(cfg, co, S=None):
    """Equilibrium theory of a feed of H2, CO2 and CO (run 4): a CO2 front behind a plateau of H2 and CO, both sharp.

    Returns the CO flow of the plateau over the feed, its CO fraction, and the times of the CO and CO2 fronts.
    """
    cT, u, rb, y = cfg.c_total(), cfg.velocity(), cfg.m / cfg.V, cfg.feed
    q = feed_loading(cfg, co, y, S=S)

    def amount(c, load):
        return cfg.eps_total * cT * c + rb * load

    N = {g: amount(v, q[g]) for g, v in zip(GASES, y) if v > 0}
    w = u * cT * y[1] / N["CO2"]

    def state(x):
        q1 = feed_loading(cfg, co, (1 - x, 0, x, 0, 0), S=S)
        n1 = {g: amount(c, q1[g]) for g, c in (("H2", 1 - x), ("CO", x))}
        u1 = u - w * (sum(N.values()) - sum(n1.values())) / cT
        return u1, n1["CO"]

    def gap(x):
        u1, n = state(x)
        return u * cT * y[2] - u1 * cT * x - w * (N["CO"] - n)

    roots = find_roots(gap, 1e-5, 0.1, n_scan=24, xtol=1e-15)["roots"]
    if len(roots) != 1:
        raise RuntimeError(f"{len(roots)} plateau states found")
    x = roots[0]
    u1, n = state(x)
    return {"ratio": u1 * x / (u * y[2]), "y": x, "t_CO": cfg.L * n / (u1 * cT * x), "t_CO2": cfg.L / w}


# ---------------------------------------------------------------------------------------------- column
class Column:
    """Isothermal, isobaric bed fed with H2, CO2 and CO, helium at the start; gas velocity follows the uptake.

    Unknowns per cell: gas fractions y (n, 3), equilibrium loadings q* (n, 3) and the velocity at the downstream
    face over the feed velocity (n,). The loading q follows from q* inside a BDF2 step. One Newton system per step
    with the exact Jacobian.

    Parameters
    ----------
    cfg : Config
    co : tuple
        The CO row.
    n : int
        Cells.
    dax : float
        Axial dispersion (m2/s) per void area, as in 2011 Table 6.
    limiter : callable
        TVD limiter of the convective flux (``upwind`` for first order).
    constant_velocity : bool
        Keep the velocity at the feed value (a defect for the break table).
    eps_hold : float, optional
        Gas hold-up fraction used by the balances; the bed voids plus macropores by default.
    """

    gases = ("H2", "CO2", "CO")

    def __init__(self, cfg, co, n=100, dax=DAX["FB4"], limiter=vanleer, constant_velocity=False, eps_hold=None):
        self.cfg, self.n = cfg, n
        self.K, self.A, self.B = rows_at(cfg, co, cfg.T, self.gases)
        self.k = cfg.omega_c * np.array([RATE[g][0] * np.exp(-RATE[g][1] / (R * cfg.T)) for g in self.gases])
        self.y_in = np.array(cfg.feed[:3])
        if min(self.y_in) <= 0 or any(cfg.feed[3:]) or sum(self.y_in) > 1 + 1e-12:
            raise ValueError("the column takes a feed of H2, CO2 and CO, all positive, with helium as the rest")
        self.u, self.cT = cfg.velocity(), cfg.c_total()
        self.hold = cfg.eps_total if eps_hold is None else eps_hold
        self.alpha = cfg.m / cfg.V / self.cT                       # mol/kg into gas fraction units
        self.moving = 0.0 if constant_velocity else 1.0
        self.x_f = np.linspace(0, cfg.L, n + 1)
        self.x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        self.dz, shape = cfg.L / n, (n, 3)
        d = self.d = cfg.eps * dax / self.u                        # m; flux over u c_T is v y - d dy/dz
        # inlet: v y - d dy/dz = y_in with v = 1 (outward normal is -z); outlet: dy/dz = 0
        self.bc = ({"a": d, "b": 1.0, "d": self.y_in[None, :]}, {"a": 1.0, "b": 0.0, "d": 0.0})
        self.tvd = ConvFluxTVD(shape, self.x_f, self.x_c, bc=self.bc, tvd_limiter=limiter)
        self.grad, self.grad_bc = construct_grad(shape, self.x_f, self.x_c, self.bc)
        self.div = construct_div(shape, self.x_f)
        N = 3 * n
        # face velocity from the cell unknowns: face j+1 carries v[j], the inlet face carries 1
        self.to_faces = sps.kron(sps.eye_array(n + 1, n, k=-1), np.ones((3, 1)), format="csc")
        self.sum_gases = sps.kron(sps.eye_array(n), np.ones((1, 3)), format="csc")
        self.dv = sps.diags_array([np.ones(n), -np.ones(n - 1)], offsets=[0, -1], format="csc")
        idx = np.arange(N).reshape(n, 3)
        self.block = (np.repeat(idx[:, :, None], 3, 2).ravel(), np.repeat(idx[:, None, :], 3, 1).ravel())
        self.eye = sps.eye_array(N, format="csc")

    def residual(self, x, dt, a0, hy, hq):
        """Residual and Jacobian of one implicit step; a0, hy, hq are the BDF weight and histories."""
        n, N = self.n, 3 * self.n
        y, qs, v = x[:N].reshape(n, 3), x[N:2 * N].reshape(n, 3), x[2 * N:]
        faces = np.concatenate([[1.0], v])[:, None] * np.ones((1, 3))
        flux, jy, jv = self.tvd(y, faces, jac_v=True)
        flux = flux.reshape(-1, 1) - self.d * (self.grad @ y.reshape(-1, 1) + self.grad_bc)
        q = (hq + dt * self.k * qs) / (a0 + dt * self.k)
        uptake = dt * self.k * (qs - q)                             # mol/kg taken up in the step
        slope = np.tile(dt * self.k * a0 / (a0 + dt * self.k), n)
        c = dt * self.u
        r1 = self.hold * (a0 * y - hy) + c * np.asarray(self.div @ flux).reshape(n, 3) + self.alpha * uptake
        r2, j2 = isotherm_residual(qs, self.K * self.cfg.P * y, self.A, self.B, self.cfg.S, self.cfg.mix)
        g = self.moving * self.alpha * self.dz / c
        inlet = np.zeros(n)
        inlet[0] = 1.0
        r3 = self.dv @ v - inlet + g * uptake.sum(1)
        D = sps.diags_array(slope, format="csc")
        J = sps.block_array([
            [self.hold * a0 * self.eye + c * (self.div @ (jy - self.d * self.grad)), self.alpha * D,
             c * (self.div @ jv @ self.to_faces)],
            [sps.diags_array(np.tile(-self.K * self.cfg.P, n)), sps.csc_array((j2.ravel(), self.block), (N, N)), None],
            [None, g * (self.sum_gases @ D), self.dv]], format="csc")
        return np.concatenate([r1.ravel(), r2.ravel(), r3]), J

    def run(self, t_end, dt, outlet_velocity=True, first_order=False):
        """March from a clean bed. Returns times, outlet flows over the feed, amounts held and the closure.

        Two defects for the break table: ``outlet_velocity=False`` reads the outlet flow without its velocity in
        the balance, ``first_order=True`` keeps backward Euler after the first step.
        """
        n, N = self.n, 3 * self.n
        y = q = y_old = q_old = np.zeros((n, 3))
        x = np.concatenate([np.zeros(2 * N), np.ones(n)])
        fed = fed_old = np.zeros(3)                                 # net gas fed (mol), same BDF2 weights
        t, out, its, restarts = [0.0], [np.zeros(3)], 0, 0
        F = self.cfg.feed_flow
        for s in range(int(round(t_end / dt))):
            a0, w1, w2 = (1.0, 1.0, 0.0) if s == 0 or first_order else (1.5, 2.0, -0.5)
            hy, hq = w1 * y + w2 * y_old, w1 * q + w2 * q_old
            sol = newton(self.residual, x, args=(dt, a0, hy, hq), tol=1e-9, maxfev=30)
            if not sol.success:
                # the limiter can make plain Newton cycle: damp it, then accept a stall: stagnation is accepted within 100 tolerances, so 1e-5 in the unknowns
                restarts += 1
                for opt in ({"tol": 1e-9}, {"tol": 1e-7, "stagnation": True}):
                    sol = newton(self.residual, x, args=(dt, a0, hy, hq), maxfev=60, damping="monotone", **opt)
                    if sol.success:
                        break
            if not sol.success:
                raise RuntimeError(f"newton stopped at t = {t[-1] + dt:g} s: {sol.message}")
            x, its = sol.x, its + sol.nit
            y_old, q_old, y = y, q, x[:N].reshape(n, 3)
            q = (hq + dt * self.k * x[N:2 * N].reshape(n, 3)) / (a0 + dt * self.k)
            _, _, y_out, _ = compute_boundary_values(y, self.x_f, self.x_c, bc=self.bc)
            y_out = np.asarray(y_out).ravel()
            flow = x[-1] * y_out
            fed, fed_old = (w1 * fed + w2 * fed_old + dt * F * (self.y_in - (flow if outlet_velocity else y_out))) / a0, fed
            t.append(t[-1] + dt)
            out.append(flow / self.y_in)
        cell = self.cfg.V / n
        inventory = 1e3 * cell * (self.hold * self.cT * y + self.alpha * self.cT * q).sum(0)
        return {"t": np.array(t), "out": np.array(out), "held": inventory, "steps": len(t) - 1, "restarts": restarts, "newton": its / (len(t) - 1),
                "closure": float(np.max(np.abs(1e3 * fed / inventory - 1))), "state": x}


def first_crossing(t, f, level):
    """First time at which f rises through ``level``: a root of the monotone cubic of ln f between two steps."""
    j = int(np.flatnonzero(f >= level)[0])
    k = slice(max(j - 3, 1), j + 3)
    s = PchipInterpolator(t[k], np.log(np.maximum(f[k], 1e-30)))
    r = find_roots(lambda z: float(s(z)) - np.log(level), t[j - 1], t[j], n_scan=3)["roots"]
    if len(r) != 1:
        raise RuntimeError("no single crossing")
    return float(r[0])


def overshoot_end(t, f):
    """Time at which f falls back half-way from its highest value to 1, linear between nodes; nan without overshoot."""
    top, level = int(np.argmax(f)), 0.5 * (1 + float(np.max(f)))
    below = np.flatnonzero(f[top:] <= level)
    if level < 1.0005 or not len(below):
        return np.nan
    j = top + int(below[0])
    return float(t[j - 1] + (f[j - 1] - level) / (f[j - 1] - f[j]) * (t[j] - t[j - 1]))


def plateau(t, f):
    """Highest value of f: a bounded search on the cubic between the neighbours of the highest step."""
    j = int(np.argmax(f))
    if j >= len(f) - 2:
        return float(f[j])
    s = PchipInterpolator(t[j - 2:j + 3], f[j - 2:j + 3])
    r = minimize_scalar(lambda z: -float(s(z)), bounds=(t[j - 1], t[j + 1]), method="bounded")
    return max(float(-r.fun), float(f[j]))


# ---------------------------------------------------------------------------------------------- studies
# Each study returns a dict of named numbers for one configuration; the claims and the break table read these names.
S_SCAN = np.geomspace(0.8e6, 1e10, 30)
READ_P, READ_Q = 0.02, 0.0055                   # reading error of Fig. 4c (bar, mol/kg)


def study_signs(cfg, data):
    """Tables, signs of A and B, and the bound that needs no specific area."""
    B = {"tables_equal": sum(a == b for g, row in zip(GASES, cfg.table_2011) for a, b in zip(TABLE_2009[g], row))}
    judged = cfg.co_printed if cfg.bound_gas == "CO" else TABLE_2009[cfg.bound_gas]
    c = [coefficients(r, T, cfg) for r in corners(judged) for T in (303, 323)]
    B["A_corner_max"], B["B_corner_max"] = max(v[1] for v in c), max(v[2] for v in c)
    low = []
    for T in (303, 323):
        d, KH = data["CO", T], coefficients(cfg.co_printed, T, cfg)[0]
        p, q = above(d, cfg)
        r = KH * p / q
        low.append(KH * (p - READ_P) / (q + READ_Q))
        B[f"henry_ratio_first_{T}"], B[f"henry_ratio_last_{T}"] = r[0], r[-1]
        B[f"henry_ratio_min_{T}"] = r.min()
    B["henry_error_min"] = min(v.min() for v in low)
    B["henry_error_last"] = min(v[-1] for v in low)
    B["henry_7bar"] = 7 * min(coefficients(r, T, cfg)[0] for r in corners(cfg.co_printed) for T in (303, 303.15))
    c = coefficients(judged, 303, cfg)
    B["over_henry_S1.3e7"], B["over_henry_S1e10"] = (float(pure_loading(7.0, *c, s)) / (7 * c[0]) for s in (1.3e7, 1e10))
    return B


def study_limits(cfg, data):
    """Pressure maxima of the rows and what lies above them."""
    B, n = {}, []
    for T in (303, 323):
        c = coefficients(cfg.co_printed, T, cfg)
        B[f"pmax_{T}"], B[f"qmax_{T}"] = pressure_maximum(*c, cfg.S)
        v = [pressure_maximum(*coefficients(r, T, cfg), cfg.S)[0] for r in corners(cfg.co_printed)]
        B[f"pmax_corner_min_{T}"], B[f"pmax_corner_max_{T}"] = min(v), max(v)
        B[f"smin7_{T}"] = 7 * cfg.S / B[f"pmax_{T}"]
        p = data["CO", T]["p"]
        B[f"beyond_{T}"] = int(np.sum(p > B[f"pmax_{T}"]))
        n.append(np.abs(p / B[f"pmax_{T}"] - 1).min())
        B[f"pmax_reversed_{T}"] = pressure_maximum(*coefficients(cfg.co_reversed, T, cfg), cfg.S)[0]
        for g in ("CH4", "N2"):
            B[f"pmax_{g}_{T}"] = pressure_maximum(*coefficients(TABLE_2009[g], T, cfg), cfg.S)[0]
    B["beyond"], B["beyond_margin"] = B["beyond_303"] + B["beyond_323"], min(n)
    B["pmax_corner"] = max(B["pmax_corner_max_303"], B["pmax_corner_max_323"])
    B["reversed_pmax_min"] = min(B["pmax_reversed_303"], B["pmax_reversed_323"])
    return B


def study_controls(cfg, data):
    """The four control gases against the authors' lines and symbols."""
    B, S = {}, []
    line, sym = [], []
    for g, T in CONTROLS:
        s = specific_area_fit(g, T, data, cfg)
        S.append(s)
        B[f"S_{g}_{T}"] = s
        line.append(100 * np.abs(deviation(TABLE_2009[g], T, data[g, T], cfg, True)).max())
        sym.append(rms(deviation(TABLE_2009[g], T, data[g, T], cfg)))
        B[f"line_{g}_{T}"], B[f"rms_{g}_{T}"] = line[-1], sym[-1]
    B["S_min"], B["S_max"] = min(S), max(S)
    B["S_off"] = max(abs(s / cfg.S - 1) for s in S)
    B["control_line"], B["control_rms_min"], B["control_rms_max"] = max(line), min(sym), max(sym)
    B["co2_7bar_303"] = float(pure_loading(7.0, *coefficients(TABLE_2009["CO2"], 303, cfg), cfg.S))
    miss = []                                           # the rows of the other gases at their lowest point, when it is below 0.22 bar
    for g, T in CONTROLS:
        d = data[g, T]
        i = int(np.argmin(d["p"]))
        if d["p"][i] < 0.22:
            miss.append(abs(float(pure_loading(d["p"][i], *coefficients(TABLE_2009[g], T, cfg), cfg.S)) / d["q"][i] - 1))
    B["low_ctrl_n"], B["low_ctrl_min"], B["low_ctrl_max"] = len(miss), 100 * min(miss), 100 * max(miss)
    B["low_ctrl_k"], B["low_ctrl_margin"] = int(sum(m > 0.10 for m in miss)), min(abs(m - 0.10) for m in miss)
    B["low_offset"] = 100 * cfg.read_p / float(data["CO", 303]["p"].min())
    return B


def scores(row, data, cfg):
    """rms above the border at 303 and 323 K, and the largest deviation from the authors' line (%)."""
    r = [rms(deviation(row, T, data["CO", T], cfg)) for T in (303, 323)]
    return r[0], r[1], 100 * max(np.abs(deviation(row, T, data["CO", T], cfg, True)).max() for T in (303, 323))


def study_points(cfg, data):
    """The CO row with A1 reversed, and both rows at the low pressures."""
    B, printed, apart = {}, [], []
    row = cfg.co_reversed
    B["rev_rms_303"], B["rev_rms_323"], B["rev_line"] = scores(row, data, cfg)
    B["rev_rms_worse"] = max(B["rev_rms_303"], B["rev_rms_323"])
    for T in (303, 323):
        d = data["CO", T]
        B[f"rev_max_{T}"] = 100 * np.abs(deviation(row, T, d, cfg)).max()
        B[f"rev_q7_{T}"] = float(pure_loading(7.0, *coefficients(row, T, cfg), cfg.S))
        c = coefficients(cfg.co_printed, T, cfg)
        k = d["p"] < pressure_maximum(*c, cfg.S)[0]
        dp = 100 * (pure_loading(d["p"][k], *c, cfg.S) / d["q"][k] - 1)
        dr = 100 * deviation(row, T, d, cfg, everything=True)
        B[f"low_printed_{T}"], B[f"low_reversed_{T}"] = dp[0], dr[0]
        apart.append((1 + dp[0] / 100) / (1 + dr[0] / 100) - 1)
        printed += list(dp[1:])
        B[f"low_henry_{T}"] = 100 * (d["p"] * c[0] / d["q"] - 1)[0]
    B["printed_high_min"], B["printed_high_max"] = min(printed), max(printed)
    B["rev_worst"] = max(B["rev_max_303"], B["rev_max_323"])
    B["low_apart"] = max(apart)                                            # fraction, printed over reversed row
    B["read_q7"] = data["CO", 303]["q"][-1]
    return B


def study_borders(cfg, data):
    """The verdict on the row with A1 reversed at every choice of the border pressure: larger rms of 303 and 323 K."""
    B = {}
    for b in (0.0, 0.25, 0.5, 0.7, 0.9, 1.5, 2.5, 3.5, 4.5, 5.5):
        c = replace(cfg, border=b)
        fits = [rms(deviation(cfg.co_reversed, T, data["CO", T], c)) for T in (303, 323)]
        B[f"border_{b:g}"] = max(fits)
    # the same verdicts at other specific areas; the row with A0 changed is fitted at the configuration's own S and border
    rows = variants(cfg, 0.0, one_constant_fit(2, 4e5, 12e5, data, cfg)[0])
    worst = {name: [] for name in ("rev", "A0fit", "both")}
    for f in (0.95, 1.0):
        for b in (0.25, 0.5, 0.9, 1.5, 2.5, 3.5):
            c = replace(cfg, S=f * 1e6 * cfg.S / 0.971e6, border=b)
            for name in worst:
                worst[name].append(max(scores(rows[name], data, c)[:2]))
    for name, v in worst.items():
        B[f"turn_{name}_min"], B[f"turn_{name}_max"] = min(v), max(v)
    B["turn_line_S100"] = scores(rows["rev"], data, replace(cfg, S=1.0e6 * cfg.S / 0.971e6))[2]
    return B


def study_high(cfg, data):
    """The fit with A as printed and K_H, B free, on the points above the second border."""
    B, c = {}, replace(cfg, border=cfg.border_high)
    for T in (303, 323):
        KH, A, _ = coefficients(cfg.co_printed, T, cfg)
        f = free_fit(T, data["CO", T], c, fixed_A=A)
        B[f"fixedA_high_rms_{T}"], B[f"fixedA_high_KH_{T}"] = f[3], f[0] / KH
    return B


def study_fits(cfg, data):
    """Which changes of the CO row bring it to the points."""
    B = {}
    B["fit_A1"], B["fit_A1_rms"] = one_constant_fit(3, 60e6, 160e6, data, cfg)
    B["fit_A0"], B["fit_A0_rms"] = one_constant_fit(2, 4e5, 12e5, data, cfg)
    B["fit_A1_line"], B["fit_A1_line_rms"] = one_constant_fit(3, 60e6, 160e6, data, cfg, line=True)
    B["fit_A0_line"], B["fit_A0_line_rms"] = one_constant_fit(2, 4e5, 12e5, data, cfg, line=True)
    n = len(pooled(cfg.co_reversed, data, cfg))                          # leave-one-out: a row of the independent check table
    loo = [one_constant_fit(3, 0.85 * B["fit_A1"], 1.18 * B["fit_A1"], data, cfg, drop=i, n=15)[0] for i in range(n)]
    B["fit_A1_loo_min"], B["fit_A1_loo_max"] = min(loo), max(loo)
    B["fit_A1_S095"] = one_constant_fit(3, 60e6, 160e6, data, cfg, S=0.95e6)[0]
    B["fit_A1_S100"] = one_constant_fit(3, 60e6, 160e6, data, cfg, S=1.00e6)[0]
    others = {"K_inf": (0, 0.05 * 7.63e-5, 1.5 * 7.63e-5), "dH": (1, 15e3, 25e3), "B0": (4, -5e11, 60e11),
              "B1": (5, 0.0, 20000e11)}
    for name, (i, lo, hi) in others.items():
        B[f"other_{name}"] = one_constant_fit(i, lo, hi, data, cfg, n=81)[1]
    B["others_best"] = min(B[f"other_{k}"] for k in others)
    for name, row in variants(cfg, B["fit_A1"], B["fit_A0"]).items():
        r = scores(row, data, cfg)
        q = feed_loading(cfg, row, FEEDS[4])["CO"]
        B[f"{name}_303"], B[f"{name}_323"], B[f"{name}_line"], B[f"{name}_held"] = *r, held(cfg, 0.04, q)
        B[f"{name}_worst"] = 100 * np.abs(pooled(row, data, cfg)).max()
        B[f"{name}_q7"] = float(pure_loading(7.0, *coefficients(row, 303, cfg), cfg.S))
    # the two rows that follow the points, from 0.3 bar up and next to CO2
    rows = variants(cfg, B["fit_A1"], B["fit_A0"])
    c3 = replace(cfg, border=0.3)
    B["from03_worst"] = 100 * max(np.abs(pooled(rows[k], data, c3)).max() for k in ("rev", "A0fit"))
    gap = []
    for T in (303, 323):
        for yc in np.geomspace(0.002, 0.1, 8):                       # 0.01 to 0.5 bar CO next to 1.3 bar CO2 at 5 bar
            y = (1 - 0.26 - yc, 0.26, yc, 0, 0)
            a, b = (feed_loading(cfg, rows[k], y, T)["CO"] for k in ("rev", "A0fit"))
            gap.append(abs(a / b - 1))
    B["mix_two_rows_gap"] = max(gap)
    return B


def variants(cfg, A1, A0):
    """CO rows of the table of readings."""
    k, h, a0, a1, b0, b1 = cfg.co_printed
    return {"rev": cfg.co_reversed, "A1fit": (k, h, a0, A1, b0, b1), "A0fit": (k, h, A0, a1, b0, b1),
            "both": (k, h, -a0, cfg.A1_reversed, b0, b1)}


def study_window(cfg, data):
    """A(T) at each temperature: its window with K_H and B as printed, and fits with K_H and B free."""
    B, free, fixed = {}, [], []
    for T in (303, 323):
        KH, A, Bv = coefficients(cfg.co_printed, T, cfg)
        d = data["CO", T]
        p, q = above(d, cfg)

        def score(a):
            try:
                return rms(pure_loading(p, KH, a * 1e5, Bv, cfg.S) / q - 1) - 5
            except NoLoading:
                return 1e3

        r = find_roots(score, 1.0, 8.0, n_scan=57)["roots"]
        if len(r) != 2:
            raise RuntimeError("the window of A has not two ends")
        B[f"A_lo_{T}"], B[f"A_hi_{T}"] = 1e5 * r[0], 1e5 * r[1]
        for ev in (False, True):
            f = free_fit(T, d, cfg, everything=ev)
            free.append(f[1])
            B[f"free_A_{T}_{'all' if ev else 'above'}"] = f[1]
        f = free_fit(T, d, cfg, fixed_A=A)
        B[f"fixedA_rms_{T}"], B[f"fixedA_KH_{T}"] = f[3], f[0] / KH
        B[f"fixedA_all_{T}"] = free_fit(T, d, cfg, fixed_A=A, everything=True)[3]
    B["free_A_min"], B["free_A_max"] = min(free), max(free)
    B["fixedA_best"] = min(B["fixedA_rms_303"], B["fixedA_rms_323"])
    return B


def study_mixture(cfg, data):
    """Run 4 of 2011 at feed equilibrium with the two CO rows."""
    B, y = {}, FEEDS[4]
    rows = {"printed": cfg.co_printed, "rev": cfg.co_reversed}
    for name, co in rows.items():
        q = feed_loading(cfg, co, y)
        B[f"q4_{name}"], B[f"held_{name}"], B[f"q4_CO2_{name}"] = q["CO"], held(cfg, y[2], q["CO"]), q["CO2"]
        B[f"held5_{name}"] = held(cfg, FEEDS[5][2], feed_loading(cfg, co, FEEDS[5])["CO"])

    def ratio(T=None, S=None):
        h = [held(cfg, y[2], feed_loading(cfg, co, y, T=T, S=S)["CO"], T) for co in rows.values()]
        return h[0] / h[1]

    B["held_ratio"] = ratio()
    B["held_ratio_318"], B["held_ratio_328"] = ratio(318.0), ratio(328.0)
    B["held_ratio_S095"], B["held_ratio_S100"] = ratio(S=0.95e6), ratio(S=1.0e6)
    B["held_scan_min"] = min(held(cfg, y[2], feed_loading(cfg, cfg.co_printed, y, S=s)["CO"]) for s in S_SCAN)
    B["last_p_323"] = last_pressure(cfg, cfg.co_printed, y, 323)
    B["last_p_303"] = last_pressure(cfg, cfg.co_printed, y, 303)
    r = find_roots(lambda T: last_pressure(cfg, cfg.co_printed, y, T) - cfg.P, 300, 330, n_scan=5, xtol=1e-6)["roots"]
    B["lowest_T"] = r[0] if len(r) == 1 else np.nan
    for tag, yc in (("trace", 1e-5), ("low", 0.012), ("feed", 0.04)):
        a, b = (feed_loading(cfg, co, (0.70, 0.26, yc, 0, 0))["CO"] for co in rows.values())
        B[f"load_ratio_{tag}"] = a / b
        a, b = (feed_loading(cfg, co, (0.70, 0, yc, 0, 0))["CO"] for co in rows.values())
        B[f"load_ratio_noCO2_{tag}"] = a / b
    B["load_ratio_scan_min"] = min(np.divide(*(feed_loading(cfg, co, (0.70, 0.26, yc, 0, 0))["CO"] for co in rows.values()))
                                   for yc in np.geomspace(1e-6, 0.04, 12))
    return B


def study_fig8(cfg, data):
    """Loadings drawn at the inlet in Fig. 8 of 2011 (10 bar, feed of Table 8) against equilibrium with the feed.

    The temperature is the one drawn in Fig. 10a for the same simulation and step; the temperature fitted to the
    loadings of CO2, CH4 and N2 (CO left out) is the check on it.
    """
    B, drawn = {}, data["fig8"]
    fit = ("CO2", "CH4", "N2")
    T_d = float(data["fig10a"][0]) + cfg.T_read_shift

    def score(T):
        q = feed_loading(cfg, cfg.co_reversed, FEED_PSA, T, 10.0)
        return sum((q[g] / drawn[g] - 1) ** 2 for g in fit)

    grid = np.linspace(290, 323, 34)
    j = int(np.argmin([score(T) for T in grid]))
    r = minimize_scalar(score, bounds=(grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]), method="bounded",
                        options={"xatol": 1e-6})
    B["fig8_T"], B["fig8_T_drawn"] = float(r.x), T_d
    B["fig8_T_gap"] = abs(B["fig8_T"] - T_d)
    q = feed_loading(cfg, cfg.co_reversed, FEED_PSA, T_d, 10.0)
    for g in GASES:
        B[f"fig8_rev_{g}"] = q[g] / drawn[g] if g != "H2" else q[g]
    B["fig8_CO2_CH4_gap"] = max(abs(B["fig8_rev_CO2"] - 1), abs(B["fig8_rev_CH4"] - 1))
    B["fig8_last_p"] = last_pressure(cfg, cfg.co_printed, FEED_PSA, 303)
    B["fig8_last_p_drawn"] = last_pressure(cfg, cfg.co_printed, FEED_PSA, T_d)
    r = find_roots(lambda T: last_pressure(cfg, cfg.co_printed, FEED_PSA, T) - 10.0, 303, 323, n_scan=5, xtol=1e-6)["roots"]
    B["fig8_lowest_T"] = r[0] if len(r) == 1 else np.nan
    if last_pressure(cfg, cfg.co_printed, FEED_PSA, 323) > 10.0:
        B["fig8_printed_323"] = feed_loading(cfg, cfg.co_printed, FEED_PSA, 323, 10.0)["CO"] / drawn["CO"]
    low = []
    for s in S_SCAN:
        for T in (303, 308, 313, 318, 323):
            try:
                low.append(feed_loading(cfg, cfg.co_printed, FEED_PSA, T, 10.0, s)["CO"] / drawn["CO"])
            except NoLoading:
                pass
    B["fig8_scan_min"] = min(low)
    return B


def study_run4(cfg, data):
    """Measured and drawn CO outlet of run 4 (2011 Fig. 4), no model."""
    B, feed = {}, 1e3 * cfg.feed_flow * FEEDS[4][2]                        # mmol/s
    t, f = data["run4"]
    ln_t, ln_f = data["run4_line"]
    B["meas_peak"] = float(f.max() / feed)
    B["meas_above"], B["meas_margin"] = int(np.sum(f > 1.1 * feed)), float(np.abs(f / (1.1 * feed) - 1).min())
    ln = ln_f / (ln_f[-1] if cfg.scale_line else feed)
    B["drawn_end"], B["drawn_peak"] = ln_f[-1] / feed, float(ln.max())
    j = int(np.flatnonzero(ln >= 0.5)[0])
    B["drawn_t05"] = float(ln_t[j - 1] + (0.5 - ln[j - 1]) / (ln[j] - ln[j - 1]) * (ln_t[j] - ln_t[j - 1]))

    B["drawn_t_end"] = overshoot_end(ln_t, ln)

    def left(t, g):
        tt, gg = np.r_[0.0, t], np.r_[0.0, g]
        return feed * float(np.sum(np.diff(tt) * (1 - 0.5 * (gg[1:] + gg[:-1]))))

    B["drawn_held"] = left(ln_t, ln)
    B["meas_held_read"], B["meas_held_scaled"] = left(t, f / feed), left(t, f / f[t > 700].mean())
    tc, fc = data["run4_co2"]                                              # drawn CO2 line, mmol/s
    feed2 = 1e3 * cfg.feed_flow * FEEDS[4][1]
    fc = fc * (feed2 / fc[-1] if cfg.scale_line_co2 else 1.0)
    B["co2_held_drawn"] = float(feed2 * tc[-1] - np.trapezoid(fc, tc))
    B["co2_held_equil"] = held(cfg, FEEDS[4][1], feed_loading(cfg, cfg.co_reversed, FEEDS[4])["CO2"])
    B["co2_balance_gap"] = abs(B["co2_held_drawn"] / B["co2_held_equil"] - 1)
    B["co2_t05_drawn"], B["co2_t95_drawn"] = (first_crossing(tc, fc / feed2, v) for v in (0.5, 0.95))
    B["front_width"] = float(np.interp(0.5, ln[:j + 1], ln_t[:j + 1]) - np.interp(0.05, ln[:j + 1], ln_t[:j + 1]))
    return B


def study_fronts(cfg, data):
    """Two-front theory of run 4."""
    return {"fronts_rev": two_fronts(cfg, cfg.co_reversed)["ratio"], "fronts_printed": two_fronts(cfg, cfg.co_printed)["ratio"],
            "fronts_printed_S1e10": two_fronts(cfg, cfg.co_printed, 1e10)["ratio"],
            "fronts_CO2_323": two_fronts(cfg, cfg.co_reversed)["t_CO2"],
            "fronts_CO2_345": two_fronts(replace(cfg, T=345.0), cfg.co_reversed)["t_CO2"]}


STUDIES = {"signs": study_signs, "limits": study_limits, "controls": study_controls, "points": study_points,
           "borders": study_borders,
           "fits": study_fits, "high": study_high, "window": study_window, "mixture": study_mixture, "fig8": study_fig8,
           "run4": study_run4, "fronts": study_fronts}


def run(cfg, names, data):
    """Numbers of the named studies in one dict."""
    B = {}
    for name in names:
        B.update(STUDIES[name](cfg, data))
    return B


def column_numbers(cfg, co, n, dt, t_end, **kw):
    """One run of the column reduced to the numbers of the page: CO outlet over the feed, crossings, closure."""
    reads = {k: kw.pop(k) for k in ("outlet_velocity", "first_order") if k in kw}
    c = Column(cfg, co, n, **kw)
    r = c.run(t_end, dt, **reads)
    f = r["out"][:, 2]
    r["column"], r["peak"] = c, plateau(r["t"], f)
    k = r["t"] <= 700                                                  # the plateau is still there at 700 s
    r["t_front"] = float(np.trapezoid(1 - f[k] / r["peak"], r["t"][k]))   # centre of the CO front
    r["t_end"] = overshoot_end(r["t"], f)
    r["t01"], r["t05"] = first_crossing(r["t"], f, 0.01), first_crossing(r["t"], f, 0.5)
    h2 = np.maximum(r["out"][:, 0] * c.y_in[0], 1e-300)
    ppm = np.where(r["t"] > 100, f * c.y_in[2] / h2, 0.0)              # CO per H2 leaving, after the H2 front
    r["t_10ppm"], r["t_1000ppm"] = first_crossing(r["t"], ppm, 1e-5), first_crossing(r["t"], ppm, 1e-3)
    return r


def ladder(cfg, co, axis, levels, n=50, dt=1.0, t_end=400.0, **kw):
    """Half-feed time of CO on successively finer grids (``axis='space'``) or steps (``'time'``), with its orders."""
    def solve(k):
        return column_numbers(cfg, co, k if axis == "space" else n, dt if axis == "space" else levels[0] * dt / k,
                              t_end, **kw)["t05"]
    return observed_orders(solve, levels)


# ---------------------------------------------------------------------------------------------- check table
def check_rows(cfg, B, data):
    """The page's value for every row of data/check_values.csv."""
    C, rev, prt = {}, cfg.co_reversed, cfg.co_printed
    for T in (303, 323):
        for g in GASES:
            C[f"KH_{g}_{T}"], C[f"A_{g}_{T}"], C[f"B_{g}_{T}"] = coefficients(TABLE_2009[g], T, cfg)
        C[f"A_CO_flip_{T}"] = coefficients(rev, T, cfg)[1]
        for tag, row in (("CO2", TABLE_2009["CO2"]), ("CH4", TABLE_2009["CH4"]), ("N2", TABLE_2009["N2"]),
                         ("CO_printed", prt), ("CO_flip", rev)):
            pm, qm = pressure_maximum(*coefficients(row, T, cfg), cfg.S)
            C[f"pmax_{tag}_{T}"], C[f"qmax_{tag}_{T}"], C[f"Smin7_{tag}_{T}"] = pm, qm, 7 * cfg.S / pm
        d, KH = data["CO", T], C[f"KH_CO_{T}"]
        C[f"read_CO_{T}_last_p"], C[f"read_CO_{T}_last_q"] = d["p"][-1], d["q"][-1]
        C[f"henry_{T}_last"], C[f"henry_over_read_{T}_last"] = KH * d["p"][-1], B[f"henry_ratio_last_{T}"]
        C[f"henry_over_read_{T}_min_above_0.9bar"] = B[f"henry_ratio_min_{T}"]
        for p in (1, 3, 5, 7):
            C[f"q_pure_CO_flip_{T}_{p}bar"] = float(pure_loading(float(p), *coefficients(rev, T, cfg), cfg.S))
    for g, T in CONTROLS + (("CO", 303), ("CO", 323)):
        row, tag = (rev, f"CO_flip_{T}") if g == "CO" else (TABLE_2009[g], f"{g}_{T}")
        v, w = deviation(row, T, data[g, T], cfg), deviation(row, T, data[g, T], cfg, True)
        C[f"read_{tag}_symbols_rms_pct"], C[f"read_{tag}_symbols_max_pct"] = rms(v), 100 * np.abs(v).max()
        C[f"read_{tag}_line_rms_pct"], C[f"read_{tag}_line_max_pct"] = rms(w), 100 * np.abs(w).max()
        if g != "CO":
            C[f"read_S_line_{g}_{T}"] = B[f"S_{g}_{T}"]
    # bed
    C["F_mol_s"], C["F_mol_s_1bar"] = cfg.feed_flow, replace(cfg, p_ref=1e5).feed_flow
    C["u0_run4"], C["eps_total"], C["rho_b"] = cfg.velocity(), cfg.eps_total, cfg.m / cfg.V
    C["hold_total_mol"] = cfg.V * cfg.eps_total * cfg.c_total()
    C["hold_mmol_run4_CO"] = 1e3 * C["hold_total_mol"] * 0.04
    for r in (1, 2, 3):
        q = feed_loading(cfg, prt, FEEDS[r])["CO2"]
        C[f"q_run{r}_CO2"], C[f"inv_mmol_run{r}_CO2"] = q, held(cfg, FEEDS[r][1], q)
    for r in (4, 5):
        for tag, co in (("printed", prt), ("flip", rev)):
            q = feed_loading(cfg, co, FEEDS[r])
            for g in q:
                C[f"q_run{r}_{g}_{tag}"], C[f"inv_mmol_run{r}_{g}_{tag}"] = q[g], held(cfg, FEEDS[r][GASES.index(g)], q[g])
    C["q_run4_CO_henry"] = C["KH_CO_323"] * 5 * 0.04
    C["inv_mmol_run4_CO_henry"] = held(cfg, 0.04, C["q_run4_CO_henry"])
    for tag, co in (("printed", prt), ("flip", rev)):
        for s in (0.95, 1.00):
            C[f"q_run4_CO_{tag}_S{s:.2f}"] = feed_loading(cfg, co, FEEDS[4], S=s * 1e6)["CO"]
        C[f"q_pure_1bar_CO_{tag}"] = float(pure_loading(1.0, *coefficients(co, 323, cfg), cfg.S))
        f = two_fronts(cfg, co)
        C[f"front_ratio_{tag}"], C[f"front_tCO_{tag}"] = f["ratio"], f["t_CO"]
        C[f"front_tCO2_{tag}"], C[f"front_yCO_{tag}"] = f["t_CO2"], f["y"]
    C["front_ratio_printed_S1e10"] = B["fronts_printed_S1e10"]
    for g in ("CH4", "N2"):
        C[f"q_pure_1bar_{g}"] = float(pure_loading(1.0, *coefficients(TABLE_2009[g], 323, cfg), cfg.S))
    # the A of CO at 323 K that allows 7 bar, or that leaves a given amount of CO in run 4
    KH, _, Bv = coefficients(prt, 323, cfg)

    def with_A(a):
        return prt[:2] + (a, 0.0) + prt[4:]

    def one(f, lo, hi):
        r = find_roots(f, lo, hi, n_scan=9, xtol=1e-12 * hi)["roots"]
        assert len(r) == 1
        return r[0]

    C["Aco_exist_7bar_323"] = one(lambda a: pressure_maximum(KH, a, Bv, cfg.S)[0] - 7, 5e4, 4e5)
    for x in (9.8, 13.8):
        C[f"Aco_for_inv{x}"] = one(lambda a: held(cfg, 0.04, feed_loading(cfg, with_A(a), FEEDS[4])["CO"]) - x, 2e5, 8e5)
    # dispersion: the part of 2011 Table 5 that needs no diffusivity, against Table 6
    for tag, (P, T) in {"FB1": (5, 323), "FB4": (5, 323), "FB5": (5, 323), "PSA1_4": (5, 303), "PSA5_14": (10, 303),
                        "PSA15_17": (10, 323)}.items():
        floor = 0.5 * cfg.velocity(P, T) * cfg.d_p / cfg.eps
        C[f"Dax_floor_{tag}"], C[f"Dax_printed_over_floor_{tag}"] = floor, DAX[tag] / floor
    C["Dax_run4_table5"] = 20 * DAX["FB4"] / cfg.eps + C["Dax_floor_FB4"]
    C["Pe_run4_table6"] = cfg.velocity() * cfg.L / (cfg.eps * DAX["FB4"])
    C["Pe_run4_table5"] = cfg.velocity() * cfg.L / (cfg.eps * C["Dax_run4_table5"])
    for tag, F in (("", cfg.feed_flow), ("_1bar", C["F_mol_s_1bar"])):
        r = [pr / (rec / 100 * 0.79 * F * tf * 86400 / ((tf + tb + tp + 110) * cfg.m))
             for tf, tb, tp, rec, pr in TABLE8.values()]
        C[f"T8_ratio_min{tag}"], C[f"T8_ratio_max{tag}"] = min(r), max(r)
    # refits
    both, line = pooled(rev, data, cfg), pooled(rev, data, cfg, line=True)
    C["flip_symbols_rms_pct"], C["flip_line_rms_pct"] = rms(both), rms(line)
    C["fit_A1_symbols"], C["fit_A1_symbols_rms_pct"] = B["fit_A1"] / 1e6, B["fit_A1_rms"]
    C["fit_A0_symbols"], C["fit_A0_symbols_rms_pct"] = B["fit_A0"] / 1e5, B["fit_A0_rms"]
    C["fit_A1_line"], C["fit_A1_line_rms_pct"] = B["fit_A1_line"] / 1e6, B["fit_A1_line_rms"]
    C["fit_A0_line"], C["fit_A0_line_rms_pct"] = B["fit_A0_line"] / 1e5, B["fit_A0_line_rms"]
    C["fit_A1_symbols_leave_one_out_min"], C["fit_A1_symbols_leave_one_out_max"] = B["fit_A1_loo_min"] / 1e6, B["fit_A1_loo_max"] / 1e6
    C["fit_A1_symbols_S0.95"], C["fit_A1_symbols_S1.00"] = B["fit_A1_S095"] / 1e6, B["fit_A1_S100"] / 1e6
    return C


# ---------------------------------------------------------------------------------------------- reuse
def screen_row(row, T, p_max, S, cfg=Config()):
    """Look at one Virial row before it is used up to p_max (bar) at T (K) with the specific area S (m2/kg).

    Returns A and B, whether the row can only lie above its Henry line, its last pressure with a loading, and
    whether that covers p_max.
    """
    if not S > 1e4:
        raise ValueError("S is in m2/kg: 1000 m2/g is 1e6")
    if not (T > 150 and p_max > 0):
        raise ValueError("T is in K and p_max in bar, both positive")
    c = coefficients(row, T, cfg)
    last = pressure_maximum(*c, S)[0]
    return {"A": c[1], "B": c[2], "only_above_henry": bool(c[1] <= 0 and c[2] <= 0), "last_pressure": last,
            "covers": bool(last > p_max)}

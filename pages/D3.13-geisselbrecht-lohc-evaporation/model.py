"""Hydrogen release from a liquid carrier that evaporates with the hydrogen (page D3.13).

The model is that of Geißelbrecht et al. (2024), Energy Technology 12, 2300813: stirred tanks in
series, first-order reaction towards equilibrium (Eq. 3), equilibrium evaporation (Eq. 9), and gas
that leaves the bed where it forms. Here it is written per mole of carrier fed:

``n``   liquid molar flow; ``x`` degree of dehydrogenation (DoDH) of the liquid;
``X``   hydrogen released over hydrogen fed (overall DoDH); ``K`` = P18/p; ``a`` = P0/P18;
``Da``  Damkoehler number at the feed flow; ``Xe`` equilibrium DoDH; ``eps`` = 9 K/(1 - K).

The rule for the residence time of a tank is ``hold``: ``"time"`` (fixed by the feed) or
``"holdup"`` (computed from the liquid that is left, constant liquid volume in the tank).
Units: bar, K, min, L. Functions broadcast over arrays of conditions.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
import itertools

import numpy as np
from scipy.integrate import quad, solve_bvp, solve_ivp
from scipy.optimize import brentq, least_squares, minimize_scalar

from pymrm import (NumJac, compute_boundary_values, construct_convflux_upwind, construct_div,
                   construct_grad, newton)
from pymrm.checks import find_roots, observed_orders

R = 8.314462618        # J/(mol K)
T0 = 273.15            # K
ATM = 1.01325          # bar
NU = 9                 # H2 per H18-DBT (Fig. 3)
RULES = ("time", "holdup")
POWER = {"time": 1, "holdup": 0, "feedvolume": 2}    # rate per tank ~ (liquid flow)**POWER


@dataclass(frozen=True)
class Paper:
    """Printed constants of the paper, with the page."""

    k0: float = 6.35e6          # m3/(kg Pt s), p. 3
    Ea: float = 109e3           # J/mol, p. 3
    m_cat: float = 0.200        # kg, Fig. 9
    w_pt: float = 0.003         # kg Pt/kg, Fig. 9
    phi: float = 0.65           # liquid hold-up in the void space, p. 6
    rho_bulk: float = 0.55      # g/cm3, p. 6
    porosity: float = 0.3       # p. 6
    v_pore: float = 0.75        # cm3/g, p. 6
    tau_280: float = 15.5       # min, Table 1
    tanks: int = 10             # p. 5

    def void_volume(self):
        """Void volume of the bed, Eq. 5, in cm3."""
        return 1e3 * self.m_cat * (self.porosity / self.rho_bulk + self.v_pore)

    def k(self, T):
        """Rate constant of Eq. 3 in m3/(kg Pt s) at ``T`` in K."""
        return self.k0 * np.exp(-self.Ea / (R * T))

    def damkohler(self, T, feed, k=None):
        """Damkoehler number per unit density factor S; ``feed`` in mL/min, ``T`` in K."""
        k = self.k(T) if k is None else k
        return k * self.m_cat * self.w_pt * self.phi / (feed * 1e-6 / 60)


PAPER = Paper()


def eps_of(K, dilute=False):
    """Carrier evaporated per hydrogen released, 9 K/(1 - K); ``dilute`` drops the K in 1 - K."""
    return NU * K / (1.0 if dilute else 1 - K)


def released(x, eps):
    """Overall DoDH of plug flow with equally volatile carriers, (1 - exp(-eps x))/eps."""
    return -np.expm1(-eps * x) / eps


# ---------------------------------------------------------------- tanks in series
def tanks_equal(Da, eps, Xe, N=10, hold="time"):
    """Tanks in series for equal volatility: explicit recursion. Returns x, X, n of the last tank."""
    n, x, X = 1.0, 0.0, 0.0
    for _ in range(N):
        d = Da / N if hold == "time" else Da / N / n
        new = (x + d) / (1 + d / Xe)
        X += n * (new - x)
        n *= 1 - eps * (new - x)
        x = new
    return x, X, n


@dataclass(frozen=True)
class Group:
    """Dimensionless groups of a bed; every entry may be an array of conditions."""

    Da: object
    K: object
    Xe: object
    a: object = 1.0


def _tank(y, g, d, n, x, inlet):
    """Residual of the H0-DBT balance of a tank at outlet DoDH ``y``, its slope, release and vapour."""
    r = d * (1 - (x if inlet else y) / g.Xe)
    dr = 0.0 if inlet else -d / g.Xe
    m = 1 - y + g.a * y
    s = 1 - g.K * m
    gas = NU * r / s                              # H2 and vapour that leave the tank
    dgas = NU * dr / s + gas * g.K * (g.a - 1) / s
    v, dv = gas * g.K * m, g.K * (dgas * m + gas * (g.a - 1))
    F = n * x + r - (n - v) * y - gas * g.a * g.K * y
    return F, dr - (n - v) + dv * y - g.a * g.K * (dgas * y + gas), r, v


def _dry(g, n, x):
    """Release of a tank in which all liquid evaporates: v = n closes the H0-DBT balance."""
    # n x + r = a y n/m with r = n (1/(K m) - 1)/9, linear in y
    y = (x + 1 / (NU * g.K) - 1 / NU) / (g.a - (g.a - 1) * (x - 1 / NU))
    m = 1 - y + g.a * y
    return n * (1 / (g.K * m) - 1) / NU


def tanks(g, N=10, hold="time", inlet=False):
    """Tanks in series for any volatility ratio, vectorised over the conditions of ``g``.

    One safeguarded Newton iteration per tank, for the DoDH of the liquid between the value at the
    inlet and equilibrium. A tank that evaporates all its liquid releases what its feed can carry
    off, and the tanks after it are empty.

    Parameters
    ----------
    g : Group
        Groups of the bed.
    N : int
        Number of tanks.
    hold : {"time", "holdup", "feedvolume"}
        Residence time fixed by the feed, or by the liquid that enters the tank. ``feedvolume`` is a
        third reading: time fixed by the feed and concentrations per volume of feed.
    inlet : bool
        Rate at the composition of the inlet instead of the outlet.

    Returns
    -------
    x, X, n : ndarray
        DoDH of the liquid, overall DoDH and liquid flow at the outlet.
    """
    shape = np.broadcast_shapes(*(np.shape(q) for q in (g.Da, g.K, g.Xe, g.a)))
    g = Group(*(np.broadcast_to(np.asarray(q, float), shape) for q in (g.Da, g.K, g.Xe, g.a)))
    if np.any(g.K * np.maximum(1, g.a) >= 1):
        raise ValueError("the carrier boils: its vapour pressure reaches the total pressure")
    n, x, X = np.ones(shape), np.zeros(shape), np.zeros(shape)
    for _ in range(N):
        d = g.Da / N * np.where(n > 0, n ** POWER[hold], 0.0)
        lo, hi = (np.zeros(shape), np.ones(shape)) if inlet else (x.copy(), np.maximum(g.Xe, x))
        y = np.minimum(x + 0.5 * d / np.maximum(n, 1e-12), 0.5 * (x + hi))
        for _ in range(60):
            F, dF, r, v = _tank(y, g, d, n, x, inlet)
            lo, hi = np.where(F > 0, y, lo), np.where(F > 0, hi, y)
            new = y - F / np.where(dF == 0, -1.0, dF)
            new = np.where((new >= lo) & (new <= hi), new, 0.5 * (lo + hi))
            step, y = np.max(np.abs(new - y) * (n > 0), initial=0.0), new
            if step < 1e-14:
                break
        _, _, r, v = _tank(y, g, d, n, x, inlet)
        dry = (v >= n) & (n > 0)
        if dry.any():
            r = np.where(dry, _dry(g, n, x), r)
        r = np.where(n > 0, r, 0.0)
        x = np.where((n > 0) & ~dry, y, x)
        X, n = X + r, np.where(dry | (n == 0), 0.0, n - v)
    return x, X, n


# ---------------------------------------------------------------- plug flow
def plug_equal(Da, eps, Xe, hold="time"):
    """Plug flow for equal volatility in closed form (one quadrature for the hold-up rule)."""
    if hold == "time":
        x = -Xe * np.expm1(-Da / Xe)
    else:
        # 1 - x/Xe = exp(-u) removes the pole of 1/(1 - x/Xe)
        def need(u):
            return Xe * quad(lambda s: np.exp(eps * Xe * np.expm1(-s)), 0, u, epsabs=0, epsrel=1e-12)[0] - Da
        x = -Xe * np.expm1(-brentq(need, 0, Da / Xe * np.exp(eps * Xe) + 1e-9, xtol=1e-14, rtol=1e-14))
    return x, released(x, eps)


def _march(f, span, y0, event=None):
    s = solve_ivp(f, span, y0, method="DOP853", rtol=1e-12, atol=1e-14, events=event)
    if s.status < 0:
        raise RuntimeError(s.message)
    return s.y[:, -1]


def plug_flows(g, hold="time", law=None, stop_at=None):
    """Plug flow by marching the two liquid flows, any volatility ratio and any rate law.

    ``law(x)`` replaces Da (1 - x/Xe); ``stop_at`` ends the march at that liquid DoDH.
    Returns the liquid DoDH and the overall DoDH.
    """
    law = law or (lambda x: g.Da * (1 - x / g.Xe))

    def f(z, y):
        n = y[0] + y[1]
        x = y[1] / n
        r = law(x) * (n if hold == "time" else 1.0)
        gas = NU * r / (1 - g.K * (1 - x) - g.a * g.K * x)
        return [-r - gas * g.K * (1 - x), r - gas * g.a * g.K * x, r]

    event, end = None, 1.0
    if stop_at is not None:
        def event(z, y):
            return y[1] / (y[0] + y[1]) - stop_at
        event.terminal, end = True, 1e4
    y = _march(f, (0, end), [1.0, 0.0, 0.0], event)
    return y[1] / (y[0] + y[1]), y[2]


def released_any(x, K, a, dilute=False):
    """Overall DoDH of plug flow at liquid DoDH ``x`` for any volatility ratio; no kinetics needed."""
    def f(s, y):
        m = 1 - s + a * s
        g = NU * K / (1.0 if dilute else 1 - K * m)
        w = 1 + g * s * (1 - s) * (1 - a)
        if w <= 0 or 1 - K * m <= 0:
            raise ValueError("the liquid cannot reach this DoDH: H0-DBT leaves faster than it forms")
        return [-g * m / w, np.exp(y[0]) / w]
    try:
        return _march(f, (0, x), [0.0, 0.0])[1]
    except RuntimeError as error:  # the step size collapses where w reaches zero
        raise ValueError("the liquid cannot reach this DoDH: H0-DBT leaves faster than it forms") from error


def contact_x(X, K, a):
    """Liquid DoDH when all vapour stays in equilibrium with the liquid, at overall DoDH ``X``."""
    def f(x):
        m = 1 - x + a * x
        v = NU * X * K * m / (1 - K * m)
        return (1 - v) * x + v * a * x / m - X
    return brentq(f, 0, 1, xtol=1e-15)


def contact_plug(g, hold="time"):
    """Plug flow with equal volatility whose vapour stays with the liquid: overall DoDH at the end."""
    def f(z, y):
        x = contact_x(y[0], g.K, g.a)
        n = 1 - eps_of(g.K) * y[0]
        return [g.Da * (n if hold == "time" else 1.0) * (1 - x / g.Xe)]
    return _march(f, (0, 1), [0.0])[0]


def contact_overall(x, K, a):
    """Overall DoDH at liquid DoDH ``x`` when all vapour stays in equilibrium with the liquid."""
    out = find_roots(lambda X: contact_x(X, K, a) - x, 1e-6, min(0.999, (1 / K - 1) / NU - 1e-6), n_scan=32)
    if len(out["roots"]) != 1:
        raise RuntimeError(out["message"])
    return out["roots"][0]


# ---------------------------------------------------------------- the paper's tables and figures
@dataclass
class Data:
    """The transcribed tables and digitised figures of the paper as arrays."""

    T: np.ndarray            # K, operation points of Table 2
    p: np.ndarray            # bar
    feed: np.ndarray         # mL/min
    liquid: np.ndarray       # DoDH of the liquid, model output
    overall: np.ndarray      # overall DoDH, model output
    equilibrium: np.ndarray  # equilibrium DoDH
    measured: np.ndarray     # Nl/min, Fig. 9
    modelled: np.ndarray     # Nl/min, Fig. 9
    fig10: np.ndarray        # T (C), p (bar), flow (Nl/min)
    fig5: np.ndarray         # p (bar), t (min), DoDH
    line4: tuple             # slope (K) and intercept of the line drawn in Fig. 4
    table1: np.ndarray       # T (C), tau (min), Pe, tanks, flow (Nl/min)

    @classmethod
    def from_tables(cls, t1, t2, f4, f5, f9, f10):
        """Build from the data frames of the page's CSV files."""
        c = {n: t2[n].to_numpy(float) for n in t2.columns}
        line = f4.set_index("kind").ln_k
        return cls(T=c["T_C"] + T0, p=c["p_bar"], feed=c["feed_mL_min"], liquid=c["DoDH_liquid"],
                   overall=c["DoDH_overall"], equilibrium=c["DoDH_equilibrium"],
                   measured=f9.measured_Nl_min.to_numpy(float), modelled=f9.modelled_Nl_min.to_numpy(float),
                   fig10=f10.to_numpy(float), fig5=f5.to_numpy(float),
                   line4=(float(line["linefit_slope_K"]), float(line["linefit_intercept"])),
                   table1=t1.to_numpy(float))

    @property
    def full_flow(self):
        """Flow at complete release for 10 mL/min, from Fig. 9 (modelled) and Table 2, in Nl/min."""
        return float(np.mean(self.modelled / (self.overall * self.feed / 10)))

    def k_line(self, T):
        """Rate constant from the line drawn in Fig. 4."""
        return np.exp(self.line4[1] + self.line4[0] / T)


HALF = 5e-4            # half a unit in the last digit of Table 2


def eps_plug(x, X):
    """The eps at which plug flow returns the pair (liquid, overall) DoDH."""
    return brentq(lambda e: released(x, e) - X, 1e-6, 20, xtol=1e-15)


def invert_tanks(x, X, Xe, N=10, hold="time"):
    """The pair (eps, Da) at which N tanks with equal volatility return the liquid and overall DoDH."""
    def da(e):
        return brentq(lambda D: tanks_equal(D, e, Xe, N, hold)[0] - x, 1e-4, 60, xtol=1e-14)
    e = brentq(lambda e: tanks_equal(da(e), e, Xe, N, hold)[1] - X, 1e-4, 1.9, xtol=1e-13)
    return e, da(e)


def rate_factors(d, hold, points=slice(0, 5), N=10):
    """Density factor S that each point of Table 2 needs under one residence-time rule."""
    return np.array([invert_tanks(d.liquid[i], d.overall[i], d.equilibrium[i], N, hold)[1]
                     / PAPER.damkohler(d.T[i], d.feed[i]) for i in range(5)[points]])


def vapour_line(d, kind="plug", T5=None, N=10, hold="time"):
    """Vapour pressures inside Table 2 with their rounding windows, and the line ln P = c0 + c1/T."""
    def pv(i, s=0):
        x, X = d.liquid[i] + s * HALF, d.overall[i] - s * HALF
        e = eps_plug(x, X) if kind == "plug" else invert_tanks(x, X, d.equilibrium[i], N, hold)[0]
        return e / (NU + e) * d.p[i]

    T = d.T.copy()
    T[4] = T[4] if T5 is None else T5 + T0
    mid = np.array([pv(i) for i in range(5)])
    window = np.sort([[pv(i, s) for s in (1, -1)] for i in range(5)], axis=1)
    w = 2 / np.diff(np.log(window), axis=1)[:, 0]
    A = np.column_stack([np.ones(5), 1 / T])

    def fit(P):
        return np.linalg.lstsq(A * w[:, None], np.log(P) * w, rcond=None)[0]

    def boil(c):
        return c[1] / (np.log(ATM) - c[0]) - T0

    c = fit(mid)
    corners = [boil(fit(window[np.arange(5), j])) for j in itertools.product((0, 1), repeat=5)]
    return dict(P=mid, window=window, c=c, res=np.log(mid) - A @ c, w=w, boil=boil(c),
                lo=min(corners), hi=max(corners), T=T, refit=lambda P: boil(fit(P)))


def pair_pressure(d, i, a=1.0, s=0, dilute=False, half=HALF):
    """Vapour pressure of H18-DBT that plug flow needs at point ``i``; ``s`` is a rounding corner."""
    def f(K):
        return released_any(d.liquid[i] + s * half, K, a, dilute) - (d.overall[i] - s * half)
    return brentq(f, 1e-4, 0.2, xtol=1e-13) * d.p[i]


def volatility_window(d, dilute=False, half=HALF):
    """Volatility ratios P0/P18 at which points 1 and 3 (both 280 C) have one vapour pressure.

    Returns the central value and the ends of the window that the rounding of Table 2 leaves. With the
    ``dilute`` eps the upper end lies outside the scanned range 0.05 to 2.2 and is None.
    """
    def root(s1, s3):
        out = find_roots(lambda a: pair_pressure(d, 0, a, s1, dilute, half) - pair_pressure(d, 2, a, s3, dilute, half),
                         0.05, 2.2, n_scan=8, xtol=1e-10)
        if len(out["roots"]) != 1:
            raise RuntimeError(out["message"])
        return out["roots"][0]
    return root(0, 0), root(-1, 1), None if dilute else root(1, -1)


# ---------------------------------------------------------------- axial dispersion with pymrm
class Bed:
    """Bed with liquid flows n18 and n0, equilibrium evaporation in every cell, solved by ``newton``.

    N first-order upwind cells with an ``outflow`` outlet are N stirred tanks. A finite ``Pe`` adds
    axial dispersion of the mole fraction between closed ends (CHOSEN by the page).
    """

    def __init__(self, N, outlet=None):
        self.N, self.shape = N, (N, 2)
        self.z_f = np.linspace(0, 1, N + 1)
        self.dz = 1 / N
        # inlet z = 0: face flow = feed, (n18, n0) = (1, 0); outlet z = 1: the cell's own value leaves
        self.bc = ({"a": 0, "b": 1, "d": np.array([[1.0, 0.0]])}, outlet or {"outflow": True})
        conv, conv_bc = construct_convflux_upwind(self.shape, self.z_f, bc=self.bc, v=1.0, axis=0)
        closed = {"a": 1, "b": 0, "d": 0}            # dx/dz = 0 at both ends
        self.grad, _ = construct_grad(self.shape, self.z_f, bc=(closed, closed), axis=0)
        self.div = construct_div(self.shape, self.z_f, nu=0, axis=0)     # nu = 0: Cartesian
        self.lin, self.rhs = self.div @ conv, self.div @ conv_bc
        self.jac = NumJac(self.shape, axes_diagonals=[0])   # the source reads the neighbouring cells

    def rate(self, c, g, hold):
        """Release rate per unit z in every cell and the DoDH of its liquid."""
        n = c.sum(-1)
        x = c[:, 1] / n
        into = np.concatenate(([1.0], n[:-1]))         # liquid flow that enters the cell
        return g.Da * (into if hold == "time" else 1.0) * (1 - x / g.Xe), x

    def source(self, c, g, hold, Pe):
        """Loss of n18 and n0 by reaction and evaporation, and the divergence of the dispersive flux."""
        r, x = self.rate(c, g, hold)
        gas = NU * r / (1 - g.K * (1 - x) - g.a * g.K * x)
        loss = np.stack([r + gas * g.K * (1 - x), gas * g.a * g.K * x - r], -1)
        if Pe is None:
            return loss
        frac = np.stack([1 - x, x], -1).reshape(-1, 1)
        return loss - (self.div @ (self.grad @ frac)).reshape(self.shape) / Pe

    def solve(self, g, hold="time", Pe=None):
        """Steady state. Returns the liquid DoDH at the outlet face, the overall DoDH and n there."""
        def f(c):
            s, J = self.jac(lambda y: self.source(y, g, hold, Pe), c.reshape(self.shape))
            return self.lin @ c.reshape(-1, 1) + self.rhs + s.reshape(-1, 1), self.lin + J

        z = 0.5 * (self.z_f[1:] + self.z_f[:-1])
        x, n = -g.Xe * np.expm1(-g.Da * z / g.Xe), 1 - 0.3 * z
        sol = newton(f, np.stack([n * (1 - x), n * x], -1).reshape(-1, 1), tol=1e-12, stagnation=True)
        if not sol.success:
            raise RuntimeError(sol.message)
        c = np.asarray(sol.x).reshape(self.shape)
        out = np.ravel(compute_boundary_values(c, self.z_f, bc=self.bc, axis=0)[2])
        self.c = c
        return out[1] / out.sum(), self.rate(c, g, hold)[0].sum() * self.dz, out.sum()


def dispersed(g, Pe, hold="time"):
    """Second route for axial dispersion, equal volatility: collocation (solve_bvp). Returns x, X."""
    eps = eps_of(g.K)

    def f(z, y):
        x, w, n, X = y
        r = g.Da * (n if hold == "time" else 1.0) * (1 - x / g.Xe)
        return np.array([w, Pe * (n * w - r), -eps * r, r])

    def ends(a, b):
        return np.array([a[2] * a[0] - a[1] / Pe, a[2] - 1, a[3], b[1]])

    z = np.linspace(0, 1, 201)
    x0, X0 = plug_equal(g.Da, eps, g.Xe, hold)
    s = solve_bvp(f, ends, z, np.array([x0 * z, 0.5 * x0 + 0 * z, 1 - 0.3 * z, X0 * z]), tol=1e-10, max_nodes=200000)
    if not s.success:
        raise RuntimeError(s.message)
    return s.y[0, -1], s.y[3, -1]


TC = Group(Da=0.6, K=0.12, Xe=0.734)       # test condition of the numerics (Xe of point 1)


# ---------------------------------------------------------------- one set of constants for two outputs
NAMES = ("S", "b", "P280", "H", "a", "q0", "q1", "q2", "q3", "q4")
LOW = np.array([0.1, -80, 0.005, 10, 0, -9, -30, -9, -9, -9.0])
HIGH = np.array([5, 80, 0.5, 170, 2.5, 9, 30, 9, 9, 9.0])
SCALE = np.array([0.5, 10, 0.05, 30, 0.5, 1, 2, 1, 1, 1])
ALL_STARTS = ((0.82, 5.0, 0.12, 70.0, 0.9), (0.7, 0.0, 0.08, 60.0, 0.3), (1.0, 10.0, 0.12, 90.0, 1.2))
WEIGHTS = (0.01, 0.0015, 0.002)     # Nl/min on Fig. 10, DoDH on Table 2, DoDH on its equilibria


def equilibrium(q, T, p):
    """Equilibrium DoDH with ln Keq = q0 + q1 t + q2 ln p + q3 t ln p + q4 (ln p)^2 (CHOSEN form).

    ``T`` in K, ``p`` in bar, t = 1e4 (1/T - 1/573 K).
    """
    t, l = 1e4 * (1 / T - 1 / 573.0), np.log(p)
    return 1 / (1 + np.exp(-(q[0] + q[1] * t + q[2] * l + q[3] * t * l + q[4] * l * l)))


@dataclass(frozen=True)
class Reading:
    """One reading of the unprinted steps, scored by a joint fit of Table 2 and Fig. 10."""

    table: str = "time"          # residence-time rule behind Table 2, or None to leave it out
    figure: str = "holdup"       # residence-time rule behind Fig. 10, or None
    own: tuple = ()              # constants that Fig. 10 has for itself: (0, 1) S and Ea, (2, 3) vapour pressure
    points: tuple = (0, 1, 2, 3)  # points of Table 2 that are fitted
    edge: bool = True            # keep the vertices at 1 bar, read by eye
    fixed: tuple = ()            # ((index, value), ...) constants that are held
    T5: float = 306.0            # C, temperature of point 5
    N: int = 10
    inlet: bool = False          # rate at the inlet composition


class JointModel:
    """Flows of Fig. 10 and conversions of Table 2 from one vector of constants."""

    def __init__(self, d, reading=Reading()):
        self.d, self.r = d, reading
        f = d.fig10 if reading.edge else d.fig10[d.fig10[:, 1] > 1.01]
        self.fig = f[:, 0] + T0, f[:, 1], f[:, 2]
        self.T = d.T.copy()
        self.T[4] = reading.T5 + T0
        self.use = list(reading.points)

    @staticmethod
    def group(u, T, p, feed, evaporation=True, xe=None):
        """Dimensionless groups from the constants ``u`` (first axis) at T (K), p (bar), feed (mL/min)."""
        arr = 1e3 / R * (1 / T - 1 / 553.15)
        K = u[2] * np.exp(-u[3] * arr) / p if evaporation else 1e-12
        return Group(u[0] * np.exp(-u[1] * arr) * PAPER.damkohler(T, feed), K,
                     equilibrium(u[5:10], T, p) if xe is None else xe, u[4])

    def flow(self, u, T, p, hold, feed=10.0, **kw):
        """Hydrogen flow in Nl/min."""
        g = self.group(u, T, p, feed, **kw)
        return tanks(g, self.r.N, hold, self.r.inlet)[1] * self.d.full_flow * feed / 10

    def parts(self, u):
        """Deviations: Fig. 10 (Nl/min), Table 2 (liquid, then overall DoDH), equilibria."""
        d, r, i = self.d, self.r, self.use
        u = np.asarray(u)[..., None] if np.ndim(u) == 2 else np.asarray(u)
        out = [equilibrium(u[5:10], self.T, d.p) - d.equilibrium]
        if r.table:
            g = self.group(u, self.T[i], d.p[i], d.feed[i], xe=d.equilibrium[i])
            x, X, _ = tanks(g, r.N, r.table, r.inlet)
            out.insert(0, np.concatenate([x - d.liquid[i], X - d.overall[i]], -1))
        if r.figure:
            v = u.copy()
            v[list(r.own)] = u[10:]
            out.insert(0, self.flow(v, self.fig[0], self.fig[1], r.figure) - self.fig[2])
        return out

    def weighted(self, u):
        """All deviations over their weights, on the last axis."""
        w = [WEIGHTS[0]] * bool(self.r.figure) + [WEIGHTS[1]] * bool(self.r.table) + [WEIGHTS[2]]
        return np.concatenate([q / s for q, s in zip(self.parts(u), w)], -1)


def start_equilibrium(d):
    """Least-norm q0, q1, q2 through the five printed equilibria: start of the fit."""
    A = np.column_stack([np.ones(5), 1e4 * (1 / d.T - 1 / 573.0), np.log(d.p)])
    c = np.linalg.lstsq(A, np.log(d.equilibrium / (1 - d.equilibrium)), rcond=None)[0]
    return np.concatenate([c, [0.0, 0.0]])


def fit_reading(d, reading, starts=ALL_STARTS):
    """Fit all free constants of one reading from every start.

    Returns
    -------
    dict
        ``cost`` (half the sum of squares), ``costs`` of the starts, constants ``u``, rms and
        largest deviation on Fig. 10 and Table 2, and the number of data and free constants.
    """
    m = JointModel(d, reading)
    fixed = dict(reading.fixed)
    size = 10 + len(reading.own)
    free = [i for i in range(size) if i not in fixed]
    pick = np.array([*range(10), *reading.own])[free]      # constants from 10 on are those of Fig. 10
    lo, hi, sc = LOW[pick], HIGH[pick], SCALE[pick]

    def full(v):
        u = np.empty((size,) + np.shape(v)[1:])
        u[free] = v
        for i, value in fixed.items():
            u[i] = value
        return u

    def jac(v):
        h = 1e-6 * sc
        up, dn = np.minimum(v + h, hi), np.maximum(v - h, lo)
        V = np.concatenate([v[:, None] + np.diag(up - v), v[:, None] + np.diag(dn - v)], axis=1)
        q = m.weighted(full(V))
        k = len(v)
        return ((q[:k] - q[k:]) / (up - dn)[:, None]).T

    runs = []
    for s in starts:
        base = np.concatenate([s, start_equilibrium(d)])
        own = list(reading.own)
        u0 = np.concatenate([base, base[own] * np.where(np.array(own, int) == 0, 1.1, 1.0)])
        runs.append(least_squares(lambda v: m.weighted(full(v)), u0[free], jac, bounds=(lo, hi), x_scale=sc,
                                  max_nfev=200, xtol=1e-11, ftol=1e-11, gtol=1e-9))
    best = min(runs, key=lambda q: q.cost)
    u = full(best.x)
    dev = m.parts(u)
    out = dict(cost=float(best.cost), costs=sorted(float(q.cost) for q in runs), u=u, model=m,
               data=best.fun.size, free=len(free), Xe_dev=float(np.abs(dev[-1]).max()),
               at_bound=[NAMES[pick[j]] for j in np.flatnonzero(best.active_mask)])
    for name, q in zip(["fig"] * bool(reading.figure) + ["tab"] * bool(reading.table), dev):
        out[name + "_rms"], out[name + "_max"], out[name + "_dev"] = float(np.sqrt(np.mean(q**2))), float(np.abs(q).max()), q
    return out


# ---------------------------------------------------------------- the check table (data/check_values.csv)
FIG5_P = (1, 2, 3, 4)


def fig5_fits(d):
    """First-order curves through Fig. 5 (310 C): equilibrium DoDH, rate (1/min) and rms per pressure."""
    out = {}
    for p in FIG5_P:
        t, x = d.fig5[d.fig5[:, 0] == p][:, 1:].T
        q = least_squares(lambda u: -u[1] * np.expm1(-u[0] * t / u[1]) - x, [0.03, 0.8],
                          xtol=1e-15, ftol=1e-15, gtol=1e-15)
        out[p] = dict(Xe=q.x[1], k=q.x[0], rms=np.sqrt(np.mean(q.fun**2)))
    return out


class TableRoute:
    """Ten tanks, equal volatility, constants from Table 2 and Fig. 5: the route of the check table."""

    def __init__(self, d):
        self.d = d
        self.lines = {"pfr": vapour_line(d), "N10": vapour_line(d, "tanks"),
                      "N10holdup": vapour_line(d, "tanks", hold="holdup")}
        self.S = {h: rate_factors(d, h) for h in RULES}
        self.S0 = self.S["time"][:4].mean()
        self.fig5 = fig5_fits(d)
        odds = [f["Xe"] / (1 - f["Xe"]) for f in self.fig5.values()]
        self.c310 = np.polyfit(np.log(FIG5_P), np.log(odds), 2)
        self.odds5 = odds
        self.odds280 = [d.equilibrium[i] / (1 - d.equilibrium[i]) for i in (0, 2)]

    def pv(self, T, line="N10"):
        """Vapour pressure in bar at T in K."""
        c = self.lines[line]["c"]
        return np.exp(c[0] + c[1] / T)

    def xe(self, T, p):
        """Equilibrium DoDH at 280 C (points 1 and 3) or 310 C (Fig. 5)."""
        k1, k2 = self.odds280
        K = np.exp(np.polyval(self.c310, np.log(p))) if T > 570 else k1 * (k2 / k1) ** np.log2(p)
        return K / (1 + K)

    def release(self, T, p, hold, S=None, line="N10", evaporation=True):
        """Overall DoDH at 10 mL/min."""
        eps = eps_of(self.pv(T, line) / p) if evaporation else 1e-9
        return tanks_equal((S or self.S0) * PAPER.damkohler(T, 10.0), eps, self.xe(T, p), 10, hold)[1]

    def points(self, S, hold, b=0.0, evaporation=True):
        """Overall DoDH at the five operation points; S falls by the fraction b per K above 280 C."""
        d = self.d
        eps = eps_of(self.pv(d.T) / d.p) if evaporation else np.full(5, 1e-9)
        s = S * (1 - b * (d.T - 553.15))
        return np.array([tanks_equal(s[i] * PAPER.damkohler(d.T[i], d.feed[i]), eps[i], d.equilibrium[i], 10, hold)[1]
                         for i in range(5)])


def best_pressure(f, lo, hi, n=41):
    """Pressure of the largest release on [lo, hi]: scan of ``n`` points, then a bounded search.

    Raises when the scan has more than one turning point. Returns the pressure and the release.
    """
    p = np.linspace(lo, hi, n)
    v = np.array([f(q) for q in p])
    turns = np.count_nonzero(np.diff(np.sign(np.diff(v))))
    if turns > 1:
        raise RuntimeError(f"{turns} turning points in the pressure scan")
    j = int(v.argmax())
    s = minimize_scalar(lambda q: -f(q), bounds=(p[max(j - 1, 0)], p[min(j + 1, n - 1)]), method="bounded",
                        options=dict(xatol=1e-9))
    return (p[j], v[j]) if v[j] >= -s.fun else (float(s.x), float(-s.fun))


def _rows_test_condition():
    g, eps, V = TC, eps_of(TC.K), PAPER.void_volume()
    r = {"V_void_cm3": V, "C_kg_Pt_per_m3": PAPER.m_cat * PAPER.w_pt / (V * 1e-6),
         "S_from_15p5_min_and_holdup": PAPER.tau_280 / (PAPER.phi * V / 10), "k_280C_printed": PAPER.k(553.15),
         "k_280C_Ea_109p5_over_printed": replace(PAPER, Ea=109.5e3).k(553.15) / PAPER.k(553.15), "TC_eps": eps,
         "TC_ceiling": released(g.Xe, eps), "TC_N1_XL_equals_XO": tanks_equal(g.Da, eps, g.Xe, 1)[1],
         "R1_closed_form_XO_at_XL_0p405": released(0.405, eps),
         "BRK_volratio_1p25_XO_at_XL_0p405": released_any(0.405, g.K, 1.25)}
    for h in RULES:
        both = {f"TC_N10_{h}": tanks(g, 10, h)[:2], f"TC_pfr_{h}": plug_equal(g.Da, eps, g.Xe, h)}
        both |= {f"TC_pfr_{h}_a{a:g}": plug_flows(replace(g, a=a), h) for a in (0.75, 1.25)}
        both |= {f"TC_Pe{Pe:g}_{h}": richardson(np.array([Bed(n).solve(g, h, Pe)[:2] for n in GRIDS[1:]]))
                 for Pe in (25.9, 13.0)}
        for name, (x, X) in both.items():
            r[name + "_XL"], r[name + "_XO"] = x, X
    for Pe in (25.9, 13.0):
        r[f"N_from_Pe{Pe:g}_closed_closed"] = tanks_of_pe(Pe)
    return r


def tanks_of_pe(Pe):
    """Number of tanks with the variance of a closed-closed dispersed bed."""
    return 1 / (2 / Pe + 2 * np.expm1(-Pe) / Pe**2)


def _rows_vapour(t):
    d, r = t.d, {}
    for nm, q in t.lines.items():
        k = f"R1_{nm}_"
        r |= {f"{k}Pv_pt{i + 1}_bar": q["P"][i] for i in range(5)}
        r |= {k + "P1_over_P3": q["P"][0] / q["P"][2], k + "Tboil_C": q["boil"], k + "Tboil_lo_C": q["lo"],
              k + "Tboil_hi_C": q["hi"], k + "Hvap_kJ": -q["c"][1] * R / 1e3,
              k + "Pv280_bar": np.exp(q["c"][0] + q["c"][1] / 553.15),
              k + "maxres_lnP_pts1235": np.abs(q["res"][[0, 1, 2, 4]]).max(),
              k + "res_pt4_over_halfwidth": abs(q["res"][3]) * q["w"][3]}
        for i in (0, 2):
            r[f"{k}Pv_pt{i + 1}_lo"], r[f"{k}Pv_pt{i + 1}_hi"] = q["window"][i]
    others = {"pfr_T5_310": dict(T5=310.0), "N10_T5_310": dict(kind="tanks", T5=310.0),
              "N7": dict(kind="tanks", N=7), "N15": dict(kind="tanks", N=15)}
    for nm, kw in others.items():
        q = vapour_line(d, **kw)
        r |= {f"R1_{nm}_Tboil_C": q["boil"], f"R1_{nm}_Tboil_lo_C": q["lo"], f"R1_{nm}_Tboil_hi_C": q["hi"],
              f"R1_{nm}_maxres_lnP_pts1235": np.abs(q["res"][[0, 1, 2, 4]]).max()}
    r["R1_volratio_central"], r["R1_volratio_lo"], r["R1_volratio_hi"] = volatility_window(d)
    dry = {(i, s): pair_pressure(d, i, 0.0, s) for i in (0, 2) for s in (-1, 0, 1)}
    r["R1_nonvolatile_H0_P1_over_P3"] = dry[0, 0] / dry[2, 0]
    r["R1_nonvolatile_H0_P1lo_over_P3hi"] = min(dry[0, -1], dry[0, 1]) / max(dry[2, -1], dry[2, 1])
    r["BRK_dilute_volratio_central"], r["BRK_dilute_volratio_lo"], _ = volatility_window(d, dilute=True)
    e = np.array([eps_plug(x, X) for x, X in zip(d.liquid, d.overall)])
    r["BRK_dilute_formula_P1_over_P3"] = e[0] * d.p[0] / (e[2] * d.p[2])
    r["BRK_Tboil_6_H2_C"] = t.lines["pfr"]["refit"](e / (6 + e) * d.p)
    return r


def _rows_rate(t):
    d = t.d
    kr = d.k_line(553.15) / PAPER.k(553.15)
    r = {"k_280C_line_over_printed": kr, "R2_S0": t.S0}
    for h in RULES:
        s = t.S[h]
        r |= {f"R2_S_{h}_pt{i + 1}": s[i] for i in range(5)}
        r[f"R2_S_{h}_spread_pts1to4"] = np.ptp(s[:4]) / s[:4].mean()
        r[f"R2_S_{h}_pt1_over_pt3"] = s[0] / s[2]
    for i in range(5):
        r[f"R2_nofit_XL_pt{i + 1}"] = no_fit(d)[i]
        r[f"R2_nofit_absdev_pt{i + 1}"] = abs(no_fit(d)[i] - d.liquid[i])
        r[f"BRK_XL_printed_constants_pt{i + 1}"] = no_fit(d, printed=True)[i]
        e = eps_plug(d.liquid[i], d.overall[i])
        top = released(d.equilibrium[i], e)
        r[f"R3_ceiling_pt{i + 1}"], r[f"R3_XO_over_ceiling_pt{i + 1}"] = top, d.overall[i] / top
        for h in RULES:
            e, D = invert_tanks(d.liquid[i], d.overall[i], d.equilibrium[i], 10, h)
            r[f"R3_double_catalyst_gain_{h}_pt{i + 1}"] = tanks_equal(2 * D, e, d.equilibrium[i], 10, h)[1] / d.overall[i] - 1
    for i in (0, 4):
        D = invert_tanks(d.liquid[i], d.overall[i], d.equilibrium[i])[1]
        gain = tanks_equal(2 * D, 1e-9, d.equilibrium[i])[0] / d.liquid[i] - 1
        r[f"R3_double_catalyst_gain_no_evaporation_pt{i + 1}"] = gain
        r[f"R3_loss_of_maximum_pt{i + 1}"] = 1 - r[f"R3_ceiling_pt{i + 1}"] / d.equilibrium[i]
    return r


def bed_factor_range():
    """Density factor S from 15.5 min, 0.65 and Eq. 5, at the rounding corners of the printed bed data."""
    half = dict(tau_280=0.05, phi=0.005, rho_bulk=0.005, porosity=0.05, v_pore=0.005)
    out = []
    for signs in itertools.product((-1, 1), repeat=5):
        q = replace(PAPER, **{k: getattr(PAPER, k) + s * v for s, (k, v) in zip(signs, half.items())})
        out.append(q.tau_280 / (q.phi * q.void_volume() / 10))
    return min(out), max(out)


def no_fit(d, printed=False):
    """Liquid DoDH of Table 2 without a fitted number: 15.5 min, 0.65, ten tanks, fixed tank time.

    The rate constant is the line drawn in Fig. 4, or (``printed``) the printed k0 and Ea.
    """
    S = PAPER.tau_280 / (PAPER.phi * PAPER.void_volume() / 10)
    k = PAPER.k(d.T) if printed else d.k_line(d.T)
    return np.array([tanks_equal(S * PAPER.damkohler(d.T[i], d.feed[i], k[i]), 1.0, d.equilibrium[i])[0] for i in range(5)])


def _rows_best_pressure(t, T, hi, ps, h):
    """Release and best pressure at temperature ``T`` under rule ``h``, also with S and the line fixed."""
    c, line = f"{T - T0:.0f}C", "N10" if h == "time" else "N10holdup"
    r = {f"R3_{c}_{h}_XO_{p:g}bar": t.release(T, p, h) for p in ps}
    if (c, h) == ("280C", "holdup"):
        r["R3_280C_holdup_slope_at_1bar"] = (t.release(T, 1.001, h) - t.release(T, 1.0, h)) / 1e-3
    else:
        r[f"R3_{c}_{h}_best_p_bar"], r[f"R3_{c}_{h}_best_XO"] = best_pressure(lambda p: t.release(T, p, h), 1.0, hi, 61)
    for s in (0.6, 0.7, 0.8, 0.9, 1.0):
        r[f"FREE_best_p_{c}_{h}_S{s:g}"] = best_pressure(lambda p: t.release(T, p, h, s, line), 1.0, hi)[0]
    return r


def _rows_pressure(t):
    r = {}
    for p, f in t.fig5.items():
        r |= {f"R3_fig5_Xe_310C_{p}bar": f["Xe"], f"R3_fig5_kC_{p}bar_per_s": f["k"] / 60, f"R3_fig5_rms_{p}bar": f["rms"]}
    kc = np.mean([f["k"] / 60 for f in t.fig5.values()])
    r["R3_fig5_density_needed_kg_m3"] = kc / PAPER.k(583.15) * 174.24 / (65 * PAPER.w_pt)
    r["R3_Keq_exponent_280C"] = np.log2(t.odds280[0] / t.odds280[1])
    r["R3_Keq_exponent_310C_1to2bar"] = np.log2(t.odds5[0] / t.odds5[1])
    for T, hi, ps in ((583.15, 4.0, (1, 2, 3, 4)), (553.15, 2.0, (1, 1.5, 2))):
        for h in RULES:
            r |= _rows_best_pressure(t, T, hi, ps, h)
        none = best_pressure(lambda p: t.release(T, p, "time", evaporation=False), 1.0, hi)[0]
        r[f"BRK_best_p_no_evaporation_{T - T0:.0f}C"] = none
    return r | {f"R3_310C_no_evaporation_XO_{p}bar": t.release(583.15, p, "time", evaporation=False) for p in (1, 2, 3, 4)}


def rms(q):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(q))))


def _rows_measured(t):
    d, full = t.d, t.d.full_flow
    X = d.measured / (full * d.feed / 10)
    r = {"R4_full_release_flow_10mL_Nl_min": full, "R4_feed_density_g_mL": full / 22.414 / NU * 290.4 / 10,
         "R4_paper_rms": rms(d.overall / X - 1), "R4_table1_over_fig9_280C_2bar": d.table1[0, 4] / d.measured[2]}
    dev = {}
    for h in RULES:
        x = t.points(t.S0, h)
        dev[h] = x / X - 1
        r |= {f"R4_XO_{h}_pt{i + 1}": x[i] for i in range(5)}
        r[f"R4_rms_{h}"], r[f"R4_max_{h}"] = rms(dev[h]), np.abs(dev[h]).max()
    r["R4_leave_one_out_wins_holdup"] = sum(rms(np.delete(dev["holdup"], j)) < rms(np.delete(dev["time"], j)) for j in range(5))
    r |= {f"R4_no_evaporation_XO_pt{i + 1}": v for i, v in enumerate(t.points(t.S0, "time", evaporation=False))}
    for name, h, on in (("time", "time", True), ("holdup", "holdup", True), ("no_evaporation", "time", False)):
        for k in (1, 2):
            f = least_squares(lambda u: t.points(u[0], h, *u[1:], evaporation=on) / X - 1, [t.S0, 0.0][:k],
                              x_scale=[1, 0.01][:k], xtol=1e-14, ftol=1e-14, gtol=1e-14)
            r[f"FREE_R4_{name}_{k}free_rms"], r[f"FREE_R4_{name}_{k}free_S"] = rms(f.fun), f.x[0]
            if k == 1 and on:
                r[f"R4_refit_S_{h}"], r[f"R4_refit_rms_{h}"] = f.x[0], rms(f.fun)
    return r


def check_rows(d):
    """The page's value for every row of the check table."""
    t = TableRoute(d)
    out = _rows_test_condition()
    for f in (_rows_vapour, _rows_rate, _rows_pressure, _rows_measured):
        out |= f(t)
    return out, t


# ---------------------------------------------------------------- studies behind the claims
@dataclass(frozen=True)
class Config:
    """Inputs of the studies. A row of the break table changes one of them."""

    volatility: float = 1.0                # P0/P18 in the marches that test the relation
    dilute: bool = False                   # eps = 9 Pv/p instead of 9 Pv/(p - Pv)
    pair_volatility: float = 1.0           # P0/P18 in the test of the pair at 280 C
    excluded: float = 0.0                  # P0/P18 of the case that the pair excludes
    tanks_at_limit: int = 0                # 0: plug flow at the limit; 1: one tank
    contact_volatility: float = 1.0        # P0/P18 for vapour in contact with the liquid
    n1_point: int = 0                      # operation point at which Figs. 9 and 10 are compared
    corner_grey: int = 192                 # grey level of the corner of Fig. 10
    fall_T: float = 280.0                  # C, edge of Fig. 10 on which 1 and 1.5 bar are compared
    time_rule: str = "time"                # rule in the place of "fixed by the feed" for Table 2
    holdup_rule: str = "holdup"            # rule in the place of "constant hold-up" for Table 2
    printed_k: bool = False                # printed k0 and Ea instead of the line drawn in Fig. 4
    pairing: tuple = ("time", "holdup")    # the pairing that is claimed for (Table 2, Fig. 10)
    evaporation: bool = True               # carrier evaporates in the best-pressure and flow studies
    edge: bool = True                      # vertices at 1 bar in the joint fit
    half: float = HALF                     # half-width of the rounding windows of Table 2
    unequal: float = 0.67                  # P0/P18 at which the liquid-overall difference is quoted
    limit_point: int = 4                   # operation point of the limit study (4 is point 5)
    optimum_T: float = 280.0               # C, temperature of the best-pressure study
    table1_flow: bool = False              # flow of Table 1 (tracer run) in the place of point 3 of Fig. 9
    test_Da: float = TC.Da                 # Damkoehler number of the dispersion results
    cells: int = 10
    zero_gradient: bool = False            # zero-gradient outlet instead of outflow
    other_rule: bool = False               # closed form of the other rule as reference
    other_Pe: bool = False                 # collocation at the other Pe as reference


C0 = Config()
LAWS = {"towards equilibrium": lambda x: 1 - x / TC.Xe, "second order": lambda x: (1 - x) ** 2,
        "zero order": lambda x: 1 + 0 * x, "inhibited": lambda x: (1 - x / TC.Xe) / (1 + 5 * x)}


def study_relation(c, d):
    """C1, C2, C5: the relation, the pair at 280 C and the volatility ratios that it allows."""
    exact = released(0.405, eps_of(TC.K))
    g = replace(TC, a=c.volatility)
    X = {(name, h): plug_flows(g, h, law, 0.405)[1] for name, law in LAWS.items() for h in RULES}
    P = {(i, s): pair_pressure(d, i, c.pair_volatility, s, c.dilute, c.half) for i in (0, 2) for s in (-1, 0, 1)}
    win = {i: sorted((P[i, -1], P[i, 1])) for i in (0, 2)}
    central, lo, hi = volatility_window(d, c.dilute, c.half)
    gone = {(i, s): pair_pressure(d, i, c.excluded, s, c.dilute, c.half) for i in (0, 2) for s in (-1, 1)}
    return dict(c1_gap=max(abs(v / exact - 1) for v in X.values()), c1_X=X["towards equilibrium", "time"],
                c2_ratio=P[0, 0] / P[2, 0], c2_overlap=min(win[0][1], win[2][1]) - max(win[0][0], win[2][0]),
                c5_central=central, c5_low=lo, c5_high=hi if hi else np.nan,
                c5_equal_margin=min(1 - lo, (hi or 9.0) - 1), c5_070_margin=0.70 - lo,
                c5_excluded=min(gone[0, -1], gone[0, 1]) / max(gone[2, -1], gone[2, 1]),
                diff_pt5=difference_at(d, c.unequal)[4], diff_pt1=difference_at(d, c.unequal)[0],
                pair_windows=win, pair=(P[0, 0], P[2, 0]))


def study_limit(c, d):
    """C9, N6: the largest release at point 5 with the vapour removed, and with the vapour in contact."""
    x, X, Xe = (q[c.limit_point] for q in (d.liquid, d.overall, d.equilibrium))
    eps = eps_plug(x, X)
    K, top = eps / (NU + eps), released(Xe, eps)
    far = {h: plug_flows(Group(50.0, K, Xe), h)[1] for h in RULES}
    if c.tanks_at_limit:
        far = {h: tanks_equal(50.0, eps, Xe, c.tanks_at_limit, h)[1] for h in RULES}
    Da = {"time": -Xe * np.log1p(-x / Xe),
          "holdup": quad(lambda s: np.exp(-eps * s) / (1 - s / Xe), 0, x, epsabs=0, epsrel=1e-12)[0]}
    touch = {h: contact_plug(Group(Da[h], K, Xe), h) for h in RULES}
    e10, D10 = invert_tanks(x, X, Xe)
    exponent = np.log2(d.equilibrium[0] / (1 - d.equilibrium[0]) / (d.equilibrium[2] / (1 - d.equilibrium[2])))
    odds = Xe / (1 - Xe) * (1 - K) ** -exponent
    span = np.array([released_any(Xe, K, a) for a in np.linspace(0, 2, 21)])     # pressure of H18-DBT held
    surface = {(T, q): v for T, q, v in d.fig10}
    i = c.limit_point
    return dict(c9_limit=top, c9_ratio=top / Xe,
                meas_release=d.measured[i] / d.full_flow, fig10_release=surface[d.T[i] - T0, d.p[i]] / d.full_flow, c9_gap=max(abs(v / top - 1) for v in far.values()), c9_eps=eps,
                c9_far=far["time"], K5=K, n6_gap=abs(contact_overall(x, K, c.contact_volatility) - x),
                n6_limit_gap=abs(contact_plug(Group(50.0, K, Xe, c.contact_volatility), "holdup") - Xe),
                contact_time=touch["time"], contact_holdup=touch["holdup"],
                contact_gain_time=touch["time"] / X - 1, contact_gain_holdup=touch["holdup"] / X - 1,
                a_least=span.min(), a_most=span.max(), eps_ten=e10, c9_limit_ten=released(Xe, e10), dry_ten=1 / e10,
                double_ten=tanks_equal(2 * D10, e10, Xe)[1], partial_Xe=odds / (1 + odds),
                partial_limit=released(odds / (1 + odds), eps))


def difference_at(d, a):
    """Liquid minus overall DoDH at the points for P0/P18 = ``a``, with the pressure of H18-DBT held."""
    e = np.array([eps_plug(x, X) for x, X in zip(d.liquid, d.overall)])
    return np.array([x - released_any(x, q / (NU + q), a) for x, q in zip(d.liquid, e)])


def table_fit(d, hold, inlet=False, free_Ea=False, points=(0, 1, 2, 3)):
    """Rms misfit of Table 2 with S, Pv(280 C), its slope and P0/P18 free (and Ea)."""
    m = JointModel(d, Reading(table=hold, figure=None, inlet=inlet, points=points))
    idx = [0, 2, 3, 4] + [1] * free_Ea
    sc = SCALE[idx]

    def f(v):
        u = np.zeros(10)
        u[idx] = v
        return m.parts(u)[0]

    runs = [least_squares(f, [s, 0.1, 80.0, 0.7] + [0.0] * free_Ea, bounds=(LOW[idx], HIGH[idx]), x_scale=sc,
                          xtol=1e-12, ftol=1e-12, gtol=1e-12) for s in (0.65, 0.9)]
    q = min(runs, key=lambda r: r.cost)
    return rms(q.fun), dict(zip([NAMES[i] for i in idx], q.x))


def study_table(c, d):
    """C6, C7, C8: which rule Table 2 coincides with."""
    S = rate_factors(d, c.time_rule)
    both = {i: table_fit(d, c.holdup_rule, i)[0] for i in (False, True)}
    freed = [table_fit(d, c.holdup_rule, i, True)[0] for i in (False, True)]
    five = {h: min(table_fit(d, h, i, points=(0, 1, 2, 3, 4))[0] for i in (False, True)) for h in (c.time_rule, c.holdup_rule)}
    dev = no_fit(d, c.printed_k) - d.liquid
    return dict(c6_spread=np.ptp(S[:4]) / S[:4].mean(), c6_S5=S[4] / S[:4].mean(), S_time=S,
                c7_outlet=both[False], c7_inlet=both[True], c7_least=min(both.values()),
                c7_free_Ea=min(freed), five_time=five[c.time_rule], five_holdup=five[c.holdup_rule],
                c8_max=np.abs(dev[:4]).max(), c8_pt5=dev[4], nofit=dev + d.liquid)


_FITS = {}


def cached_fit(d, reading, starts=ALL_STARTS):
    """One fit per reading and run of the page."""
    if (reading, starts) not in _FITS:
        _FITS[reading, starts] = fit_reading(d, reading, starts)
    return _FITS[reading, starts]


def pairings(d, starts=ALL_STARTS, **kw):
    """Fits of the four pairings of rules, keyed by (rule of Table 2, rule of Fig. 10)."""
    return {(a, b): cached_fit(d, Reading(a, b, **kw), starts) for a in RULES for b in RULES}


def vant_hoff(d):
    """Equilibrium DoDH at 310 C and 2 bar, extrapolated from points 3 and 5 of Table 2 (both 2 bar)."""
    y = np.log(d.equilibrium / (1 - d.equilibrium))
    slope = (y[4] - y[2]) / (1 / d.T[4] - 1 / d.T[2])
    return 1 / (1 + np.exp(-(y[4] + slope * (1 / 583.15 - 1 / d.T[4]))))


def formula_error(level, Xe=0.85, ratios=(0.5, 1.5)):
    """Deviation of the limit from (1 - exp(-eps Xe))/eps at eps Xe = ``level`` for two P0/P18."""
    e = level / Xe
    return [released_any(Xe, e / (NU + e), a) / released(Xe, e) - 1 for a in ratios]


def lead(fits, pairing=("time", "holdup")):
    """Cost of the best other pairing over the cost of ``pairing``."""
    return min(f["cost"] for k, f in fits.items() if k != pairing) / fits[pairing]["cost"]


def study_joint(c, d):
    """N2: misfit of the four pairings, with one set of constants and with Fig. 10 on its own S and Ea."""
    shared, own = pairings(d, edge=c.edge), pairings(d, edge=c.edge, own=(0, 1))
    pv = {h: cached_fit(d, Reading("time", h, own=(2, 3), edge=c.edge)) for h in RULES}
    v = pv["time"]["u"][:10].copy()
    v[2:4] = pv["time"]["u"][10:]
    best = shared[c.pairing]
    alone = {h: cached_fit(d, Reading(None, h, edge=c.edge))["fig_rms"] for h in RULES}
    out = dict(n2_lead_shared=lead(shared, c.pairing), n2_lead_own=lead(own, c.pairing),
               feed_volume=cached_fit(d, Reading("feedvolume", c.pairing[1], edge=c.edge, own=(0, 1)))["cost"],
               feed_volume_shared=min(cached_fit(d, Reading("feedvolume", h, edge=c.edge))["cost"] for h in RULES),
               n2_cost_pv=pv["holdup"]["cost"], n2_cost_pv_tt=pv["time"]["cost"], n2_lead_pv=pv["time"]["cost"] / pv["holdup"]["cost"],
               pv_tt_fig=pv["time"]["fig_rms"], pv_tt_tab=pv["time"]["tab_rms"], pv_tt_ratio=pv["time"]["u"][10] / pv["time"]["u"][2],
               pv_tt_a=pv["time"]["u"][4], pv_tt_mesh=optimum(pv["time"]["model"], v, 280.0, "time")["mesh_p"],
               pv_costs={h: pv[h]["costs"] for h in RULES},
               feed_volume_rms=min(table_fit(d, "feedvolume", i)[0] for i in (False, True)),
               Xe310=equilibrium(best["u"][5:10], 583.15, np.array(FIG5_P)), n2_cost=best["cost"], n2_cost_own=own[c.pairing]["cost"], n2_fig_rms=best["fig_rms"],
               n2_tab_rms=best["tab_rms"], n2_fig_max=best["fig_max"], n2_a=best["u"][4], n2_S=best["u"][0],
               alone_time=alone["time"], alone_holdup=alone["holdup"], shared=shared, own=own)
    for k, tag in ((("time", "time"), "tt"), (("holdup", "holdup"), "hh"), (("holdup", "time"), "ht")):
        out[f"n2_cost_{tag}"], out[f"n2_cost_own_{tag}"] = shared[k]["cost"], own[k]["cost"]
    return out


VARIANTS = {"without the vertices at 1 bar": dict(edge=False), "rate at the inlet of a tank": dict(inlet=True),
            "7 tanks": dict(N=7), "15 tanks": dict(N=15), "P0/P18 = 1": dict(fixed=((4, 1.0),)),
            "point 5 added, 306 C": dict(points=(0, 1, 2, 3, 4)),
            "point 5 added, 310 C": dict(points=(0, 1, 2, 3, 4), T5=310.0)}


def study_variants(c, d):
    """The lead of the claimed pairing when one more unprinted input of the joint fit is changed."""
    out = {}
    for name, kw in VARIANTS.items():
        starts = ALL_STARTS if "points" in kw else ALL_STARTS[:1]
        for own in (False, True):
            out[name, own] = pairings(d, starts, own=(0, 1) * own, **kw)
    leads = {k: lead(f, c.pairing) for k, f in out.items()}
    return dict(variant_leads=leads, variant_fits=out, variant_least=min(leads.values()),
                variant_wins=sum(v > 1 for v in leads.values()), variant_three=sum(v > 3 for v in leads.values()),
                variant_wins_margin=min(abs(v - 1) for v in leads.values()),
                variant_three_margin=min(abs(v / 3 - 1) for v in leads.values()))


MESH = np.arange(1.0, 4.01, 0.5)           # pressures of the mesh of Fig. 10, bar


def liquid_in_bed(m, u, T, p, feed=10.0):
    """Liquid hold-up of the ten tanks under a fixed residence time, relative to that of the feed.

    Parameters
    ----------
    m : JointModel
        Model that turns the constants into dimensionless groups.
    u : array_like
        Constants of a joint fit.
    T, p : float
        Temperature (K) and pressure (bar).
    feed : float, optional
        Liquid feed, mL/min.

    Returns
    -------
    float
        Mean over the tanks of the liquid flow that sets the hold-up of a tank (its inflow), feed = 1.
    """
    g = m.group(u, np.array([T]), np.array([p]), feed)
    g = Group(*(float(np.ravel(v)[0]) for v in (g.Da, g.K, g.Xe, g.a)))
    N = m.r.N
    into = [1.0] + [float(tanks(replace(g, Da=g.Da * k / N), k, "time")[2]) for k in range(1, N)]
    return float(np.mean(into))


def optimum(m, u, T, hold, evaporation=True):
    """Best pressure between 1 and 4 bar, its flow, and the flows on the mesh of Fig. 10 (T in C)."""
    def f(p):
        return float(m.flow(u, np.array([T + T0]), np.array([p]), hold, evaporation=evaporation)[0])
    p, v = best_pressure(f, 1.0, 4.0)
    mesh = m.flow(u, np.full(7, T + T0), MESH, hold, evaporation=evaporation)
    top = np.sort(mesh)
    return dict(p=p, flow=v, mesh=mesh, mesh_p=float(MESH[mesh.argmax()]), margin=float(top[-1] - top[-2]))


def optimum_by_fit(d, evaporation=True):
    """Best pressure and flow at 1 bar, 280 C, when the constants come from other fits."""
    out = {}
    sources = {"joint fit": Reading(), "joint fit, own S and Ea": Reading(own=(0, 1)), "P0/P18 = 1": Reading(fixed=((4, 1.0),)),
               "P0/P18 = 0.7": Reading(fixed=((4, 0.7),)), "without the 1 bar vertices": Reading(edge=False),
               "Fig. 10 alone, fixed time": Reading(None, "time"), "Fig. 10 alone, hold-up": Reading(None, "holdup")}
    for name, r in sources.items():
        q = cached_fit(d, r)
        u = {"time": q["u"][:10], "holdup": np.concatenate([q["u"][10:12], q["u"][2:10]]) if r.own else q["u"]}
        o = {h: optimum(q["model"], u[h], 280.0, h, evaporation) for h in RULES if r.table or h == r.figure}
        out[name] = {h: (v["p"], v["mesh"][0]) for h, v in o.items()}
    return out


def study_optimum(c, d):
    """N3, N4: best pressure and release under the two rules, constants of the joint fit."""
    q = cached_fit(d, Reading())
    o = {(T, h): optimum(q["model"], q["u"], T, h, c.evaporation) for T in (280.0, 285.0, 290.0, 300.0, 310.0) for h in RULES}
    other = optimum_by_fit(d, c.evaporation)
    both = [v for v in other.values() if len(v) == 2]
    t, h = o[c.optimum_T, "time"], o[c.optimum_T, "holdup"]
    return dict(n3_mesh_time=t["mesh_p"], n3_mesh_holdup=h["mesh_p"], n3_p_time=t["p"], n3_p_holdup=h["p"],
                n3_apart=t["p"] - h["p"], n3_margin_time=t["margin"], n3_margin_holdup=h["margin"],
                n3_p310_time=o[310.0, "time"]["p"], n3_p310_holdup=o[310.0, "holdup"]["p"],
                n4_ratio=h["mesh"][0] / t["mesh"][0], n4_excess=h["mesh"][0] / t["mesh"][0] - 1,
                n4_time=t["mesh"][0], n4_holdup=h["mesh"][0], optima=o, by_fit=other,
                n3_apart_least=min(v["time"][0] - v["holdup"][0] for v in both),
                n4_ratio_least=min(v["holdup"][1] / v["time"][1] for v in both),
                n4_ratio_most=max(v["holdup"][1] / v["time"][1] for v in both),
                alone_p_time=other["Fig. 10 alone, fixed time"]["time"][0],
                alone_flow_time=other["Fig. 10 alone, fixed time"]["time"][1])


def study_flows(c, d):
    """N5: the five measured flows with the joint constants, and with S, or S and Ea, fitted again."""
    q = cached_fit(d, Reading())
    m, u0 = q["model"], q["u"]
    out, dev = {}, {}
    measured = d.measured.copy()
    if c.table1_flow:
        measured[2] = d.table1[0, 4]
    for h in RULES:
        def f(v):
            u = u0.copy()
            u[:len(v)] = v
            return m.flow(u, d.T, d.p, h, d.feed, xe=d.equilibrium, evaporation=c.evaporation) / measured - 1
        dev[h] = f(u0[:0])
        for k in (0, 1, 2):
            r = f(least_squares(f, u0[:k], x_scale=SCALE[:k], xtol=1e-12, ftol=1e-12, gtol=1e-12).x) if k else dev[h]
            out[f"n5_{h}_{k}"] = rms(r)
    out |= {f"n5_ratio_{k}": out[f"n5_time_{k}"] / out[f"n5_holdup_{k}"] for k in (0, 1, 2)}
    drop = [rms(np.delete(dev["time"], j)) / rms(np.delete(dev["holdup"], j)) for j in range(5)]
    return out | dict(n5_paper=rms(d.modelled / measured - 1), n5_dev=dev,
                      n5_deletions=sum(q > 1.001 for q in drop), n5_deletion_least=min(drop))


def study_figures(c, d, greys):
    """N1: Fig. 10 against Fig. 9 and Table 2 at one condition, and the fall from 1 to 1.5 bar."""
    surface = {(T, p): v for T, p, v in d.fig10}
    i = c.n1_point
    v = surface[d.T[i] - T0, d.p[i]]
    band = greys[(greys.item == "band") & (greys.grey == c.corner_grey)].iloc[0]
    ticks = greys.upper_Nl_min.dropna().to_numpy()
    step = (ticks[-1] - ticks[0]) / (len(ticks) - 1)
    lower = ticks[0] + step * (np.flatnonzero(ticks == band.lower_Nl_min)[0])      # unrounded level
    return dict(n1_diff=v - d.modelled[i], n1_fig10=v, n1_band=lower - d.modelled[0], n1_level=lower,
                n1_fall=surface[c.fall_T, 1.0] - surface[c.fall_T, 1.5], surface=surface)


GRIDS = (100, 200, 400, 800)


def _plug_ladder(beds, h, reference):
    """Errors, orders by both definitions and extrapolated limit of the cell ladder for rule ``h``."""
    ref = np.array(plug_equal(TC.Da, eps_of(TC.K), TC.Xe, reference))
    u = np.array([b.solve(TC, h)[:2] for b in beds])
    err = np.abs(u / ref - 1)
    own = observed_orders(lambda n: u[GRIDS.index(n)], GRIDS)["orders"]
    return dict(err=err, exact=np.log2(err[:-1] / err[1:]), self=np.array(own), limit=np.abs(richardson(u[1:]) / ref - 1))


def _dispersion_ladder(beds, h, Pe, reference):
    """Extrapolated finite volumes at ``Pe`` and their gap to collocation at Pe = ``reference``."""
    u = np.array([b.solve(TC, h, Pe)[:2] for b in beds])
    step, value = np.diff(u, axis=0), richardson(u[1:])
    return dict(value=value, gap=np.abs(value / np.array(dispersed(TC, reference, h)) - 1).max(),
                self=np.log2(np.abs(step[:-1] / step[1:])))


def _mixing_models(g):
    """Overall DoDH with dispersion, with the tanks of Table 1 and with ten tanks."""
    out, eps = {}, eps_of(g.K)
    for h in RULES:
        out |= {f"mix_Pe{Pe:g}_{h}": dispersed(g, Pe, h)[1] for Pe in (25.9, 13.0)}
        out |= {f"mix_N{N}_{h}": tanks_equal(g.Da, eps, g.Xe, N, h)[1] for N in (15, 7, 10)}
    return out


def study_mixing(c, d):
    """C12, C13, C14: ten cells as ten tanks, first order towards plug flow, axial dispersion."""
    outlet = {"a": 1, "b": 0, "d": 0} if c.zero_gradient else None
    ten = {h: (Bed(c.cells, outlet).solve(TC, h)[:2], tanks_equal(TC.Da, eps_of(TC.K), TC.Xe, 10, h)[:2]) for h in RULES}
    gap = max(abs(a / b - 1) for q in ten.values() for a, b in zip(*q))
    beds = [Bed(n) for n in GRIDS]
    reference = dict(zip(RULES, RULES[::-1] if c.other_rule else RULES))
    ladder = {h: _plug_ladder(beds, h, reference[h]) for h in RULES}
    x = np.concatenate([q["exact"][:, 0] for q in ladder.values()])
    err = {h: q["err"][-1, 0] for h, q in ladder.items()}
    swap = {25.9: 13.0, 13.0: 25.9}
    pe = {(Pe, h): _dispersion_ladder(beds, h, Pe, swap[Pe] if c.other_Pe else Pe) for Pe in swap for h in RULES}
    return dict(c12_gap=gap, c13_order_min=x.min(), c13_order_max=x.max(), c13_err_time=err["time"], c13_err_holdup=err["holdup"],
                c13_over_roundoff=min(err.values()) / max(gap, 2.2e-16),
                c13_limit_gap=max(q["limit"].max() for q in ladder.values()), ladder=ladder,
                c14_gap=max(q["gap"] for q in pe.values()), pe=pe, ten=ten) | _mixing_models(replace(TC, Da=c.test_Da))


def richardson(u):
    """Limit of a first-order ladder on three grids: the h and h^2 terms are removed."""
    r = 2 * u[1:] - u[:-1]
    return (4 * r[-1] - r[-2]) / 3


STUDIES = {"figures": study_figures, "table": study_table, "joint": study_joint, "variants": study_variants,
           "optimum": study_optimum,
           "flows": study_flows, "relation": study_relation, "limit": study_limit, "mixing": study_mixing}


def run(c, names, d, greys):
    """Results of the named studies for the configuration ``c``, in one dictionary."""
    out = {}
    for n in names:
        out |= STUDIES[n](c, d, greys) if n == "figures" else STUDIES[n](c, d)
    return out

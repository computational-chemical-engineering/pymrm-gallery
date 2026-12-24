"""Counter-current hollow-fibre membrane module of Coker, Freeman and Fleming (1998).

``Module`` solves the module as one Newton system with pymrm: with first-order upwind fluxes the N
cells are the N mixed stages of the paper (Eqs. 6 to 8 and 21), with van Leer fluxes the same cells
approach the plug-flow limit at second order. ``plug_flow_ode`` finds that limit without pymrm.
The studies at the end take every choice from ``Choices``, so that a break row is one changed field.
"""

from dataclasses import dataclass, replace

import numpy as np
from pymrm import (ConvFluxTVD, checks, construct_coefficient_matrix, construct_convflux_upwind, construct_div, newton,
                   vanleer)
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, root

GPU = 3.346e-13        # kmol/(m2 s Pa) per GPU, footnote of Table 2 (p. 1294)
R_GAS = 8314.46        # J/(kmol K)
V_STP = 22.414         # m3(STP)/kmol, 0 C and 1 atm
T_ZERO = 273.15        # K, 0 C
P_TRIPLE = 611.657     # Pa, triple point of water (Murphy and Koop 2005)
N2, O2, CO2, H2O = range(4)


# ---------------------------------------------------------------- vapour pressure of water

def p_ice(t):
    """Vapour pressure of ice (Pa) at ``t`` (K): Murphy and Koop (2005), Eq. 7."""
    return np.exp(9.550426 - 5723.265 / t + 3.53068 * np.log(t) - 0.00728332 * t)


def p_liquid(t):
    """Vapour pressure of liquid water (Pa) at ``t`` (K): Murphy and Koop (2005), Eq. 10."""
    return np.exp(54.842763 - 6763.22 / t - 4.210 * np.log(t) + 0.000367 * t
                  + np.tanh(0.0415 * (t - 218.8))
                  * (53.878 - 1331.22 / t - 9.44523 * np.log(t) + 0.014025 * t))


def p_ice_iapws(t):
    """Sublimation pressure (Pa) at ``t`` (K): IAPWS R14-08(2011), Eq. 6."""
    th = t / 273.16
    a = (-0.212144006e2, 0.273203819e2, -0.610598130e1)
    b = (0.333333333e-2, 0.120666667e1, 0.170333333e1)
    return P_TRIPLE * np.exp(sum(ai * th**bi for ai, bi in zip(a, b)) / th)


def dew_point(pw, liquid=False, ice=p_ice):
    """Dew (or frost) point in C at a water partial pressure ``pw`` (Pa).

    Over ice below the triple point and over liquid above it; ``liquid=True`` uses liquid water
    everywhere.
    """
    f = p_liquid if liquid or pw >= P_TRIPLE else ice
    return brentq(lambda t: np.log(f(t) / pw), 111.0, 331.0, xtol=1e-11, rtol=1e-14) - T_ZERO


# ---------------------------------------------------------------- module

@dataclass(frozen=True)
class Air:
    """The air case of Tables 1 and 2 (p. 1294); ``mu`` is the example value of p. 1302."""

    x_feed: tuple = (0.7841, 0.2084, 0.0003, 0.0072)   # N2, O2, CO2, H2O
    permeance: tuple = (3.57, 20.0, 60.0)              # GPU, dry gases; water is an argument
    p_feed: float = 10e5          # Pa
    p_perm: float = 1e5           # Pa
    temperature: float = 313.15   # K
    r_in: float = 75e-6           # m
    r_out: float = 150e-6         # m
    length: float = 0.8           # m, active length: 1 m less two pots of 0.1 m
    fibres: int = 300_000
    mu: float = 2e-5              # Pa s, CHOSEN
    bore_drop: bool = True        # Eq. 21; False keeps the feed pressure
    purge_returned: bool = True   # False: the purge leaves the residue but never reaches the permeate

    @property
    def area(self):
        """Active membrane area, m2."""
        return 2 * np.pi * self.r_out * self.length * self.fibres

    @property
    def x(self):
        """Feed mole fractions as an array."""
        return np.array(self.x_feed)

    def q(self, water):
        """Permeances, kmol/(m2 s Pa), for a water permeance in GPU."""
        return np.r_[self.permeance, water] * GPU

    def pressure_group(self):
        """8 mu R T L/(pi R_i^4 N_f P_F^2), s/kmol: times F it is the slope of P_L/P_F."""
        return (self.bore_drop * 8 * self.mu * R_GAS * self.temperature * self.length
                / (np.pi * self.r_in**4 * self.fibres * self.p_feed**2))

    def feed(self, per_area):
        """Feed flow, kmol/s, from m3(STP) per m2 of membrane and hour."""
        return per_area * self.area / V_STP / 3600

    def eq22(self, feed, water, dx=0.005):
        """Stage number of Eq. 22 for each gas, before the rounding up to hundreds."""
        x = self.x
        return self.area * (1 - x + dx) * self.q(water) * self.p_feed * x / (feed * dx)


def rule(largest):
    """Round the largest value of Eq. 22 up to hundreds, with the paper's minimum of 100."""
    return int(max(100, 100 * np.ceil(largest / 100)))


@dataclass(frozen=True)
class Outlet:
    """What leaves the module at the residue end, whatever route computed it."""

    x: np.ndarray        # mole fractions of the residue
    recovery: float      # R'/F: residue after the purge is taken out, over the feed
    pressure: float      # Pa, at the residue end
    feed: float          # kmol/s
    per_area: float      # feed flow per membrane area, m3(STP)/(m2 h)

    @property
    def pw(self):
        """Water partial pressure of the residue, Pa."""
        return self.x[H2O] * self.pressure

    @property
    def dew(self):
        """Dew point of the residue at its own pressure, C."""
        return dew_point(self.pw)


class Module:
    """Module with ``n`` cells, solved by Newton for a given feed flow or nitrogen purity.

    The state ``c`` has shape ``(n, 9)``: residue flows ``l_j/(F x_Fj)`` in fields 0 to 3 (moving to
    z = 0), permeate flows ``v_j/(F x_Fj)`` in fields 4 to 7 (moving to z = 1) and the bore pressure
    ``P_L/P_F`` in field 8. z runs from the residue end to the feed end.

    Parameters
    ----------
    air : Air
        Geometry, feed and dry permeances.
    n : int
        Number of cells; the paper's stage number when ``scheme`` is ``"stages"``.
    scheme : {"stages", "vanleer"}
        First-order upwind or van Leer fluxes.
    water : float
        Water permeance, GPU.
    purge : float
        Fraction of the residue leaving stage 1 that is fed to the permeate.
    """

    # codehealth: allow params -- independent operating conditions and the grid
    def __init__(self, air, n, scheme="stages", water=1000.0, purge=0.0):
        self.air, self.n, self.purge = air, n, purge
        self.q = air.q(water)
        self.shape, x_f = (n, 9), np.linspace(0, 1, n + 1)
        one, nil = np.ones(4), np.zeros(4)
        out = {"outflow": True}                                       # the stream leaves here
        feed = {"a": 0.0, "b": 1.0, "d": np.r_[one, nil, 1.0][None]}  # z = 1: l = F x_F, P_L = P_F
        none = {"a": 0.0, "b": 1.0, "d": 0.0}                         # z = 0: v = 0, purge added below
        self.v = (np.r_[-one, nil, -1.0][None], np.r_[nil, one, 0.0][None])
        bc = ((out, feed), (none, out))                               # one operator per direction
        self.div = construct_div(self.shape, x_f, nu=0)               # nu = 0: flat area
        self.tvd = None
        if scheme == "vanleer":
            self.tvd = [ConvFluxTVD(self.shape, x_f, bc=b, tvd_limiter=vanleer) for b in bc]
        else:
            ops = [construct_convflux_upwind(self.shape, x_f, bc=b, v=v) for b, v in zip(bc, self.v)]
            self.conv = self.div @ (ops[0][0] + ops[1][0])
            self.conv_bc = (self.div @ (ops[0][1] + ops[1][1])).toarray().ravel()
        block = np.zeros((n, 9, 9))                                   # purge: s l_1 enters cell 1 of v
        block[0, range(4, 8), range(4)] = -purge * n * air.purge_returned
        self.mix = self._cellwise(block)

    def _cellwise(self, block):
        """Sparse matrix of the 9 by 9 couplings inside each cell."""
        return construct_coefficient_matrix(block, ((self.n, 9, 1), (self.n, 1, 9)))

    def _source(self, c, feed):
        """Permeation and bore friction per cell, with the exact 9 by 9 cell Jacobian."""
        air, xf = self.air, self.air.x
        ntu = self.q * air.area * air.p_feed / feed
        g, kap = air.p_perm / air.p_feed, air.pressure_group() * feed
        l, v, p = c[:, :4], c[:, 4:8], c[:, 8:]
        lt, vt = (l @ xf)[:, None], (v @ xf)[:, None]
        q = ntu * (p * l / lt - g * v / vt)
        eye = np.eye(4)[None]
        dl = ntu[:, None] * p[..., None] * (eye - (l / lt)[..., None] * xf) / lt[..., None]
        dv = -ntu[:, None] * g * (eye - (v / vt)[..., None] * xf) / vt[..., None]
        jac = np.zeros((self.n, 9, 9))
        jac[:, :4, :4], jac[:, :4, 4:8], jac[:, :4, 8] = dl, dv, ntu * l / lt
        jac[:, 4:8] = -jac[:, :4]
        jac[:, 8, :4], jac[:, 8, 8] = kap * xf / p, -kap * (lt / p**2)[:, 0]
        return np.concatenate([q, -q, kap * lt / p], axis=1), jac

    def residual(self, c, feed):
        """Residual and exact sparse Jacobian of the whole module."""
        s, js = self._source(c, feed)
        if self.tvd is None:
            conv, jac = self.conv @ c.ravel() + self.conv_bc, self.conv
        else:
            (f1, j1), (f2, j2) = (t(c, v) for t, v in zip(self.tvd, self.v))
            conv, jac = self.div @ (f1 + f2).ravel(), self.div @ (j1 + j2)
        return conv + self.mix @ c.ravel() + s.ravel(), jac + self.mix + self._cellwise(js)

    def guess(self, c=None):
        """Cold start, or a profile from another grid interpolated in its logarithm."""
        z = (np.arange(self.n) + 0.5) / self.n
        if c is None:
            end = np.array([0.95, 0.7, 0.3, 0.02])
            l = end + (1 - end) * z[:, None]
            return np.c_[l, l - (1 - self.purge) * l[:1] + 1e-2, 1 - 0.02 * (1 - z)]
        if len(c) == self.n:
            return c
        zo = (np.arange(len(c)) + 0.5) / len(c)
        return np.exp(np.array([np.interp(z, zo, u) for u in np.log(c).T]).T)

    def solve(self, feed, start=None):
        """Newton solve at a feed flow (kmol/s); returns the profile, the iterations and success."""
        out = newton(lambda c: self.residual(c, feed), self.guess(start), tol=0.0, rtol=1e-11,
                     damping="monotone", bounds=(1e-300, np.inf), maxfev=60)
        return out.x, out.nit, out.success

    def outlet(self, c, feed):
        """Residue leaving cell 1 (its outflow face value is the cell value)."""
        l = c[0, :4] * self.air.x
        return Outlet(l / l.sum(), (1 - self.purge) * l.sum(), c[0, 8] * self.air.p_feed, feed,
                      feed * V_STP * 3600 / self.air.area)

    def imbalance(self, c):
        """Largest component imbalance: feed less product less permeate, over the feed."""
        return float(np.abs(1 - (1 - self.purge) * c[0, :4] - c[-1, 4:8]).max())


class Solver:
    """Module solves at fixed nitrogen purity, each kept for the length of the run."""

    def __init__(self, air=Air()):
        self.air, self.store, self.last = air, {}, {}
        self.newton_max = self.restarts = self.count = 0
        self.imbalance = 0.0

    def _solve(self, module, feed, start):
        c, nit, ok = module.solve(feed, start)
        if not ok:                                  # counted, and the page asserts that there is none
            self.restarts += 1
            c, nit, ok = module.solve(feed)
            if not ok:
                raise RuntimeError("Newton did not converge from a cold start")
        self.newton_max, self.count = max(self.newton_max, nit), self.count + 1
        return c

    # codehealth: allow params -- independent operating conditions and the grid
    def state(self, purity, purge=0.0, water=1000.0, n=100, scheme="stages"):
        """(module, profile, Outlet) at a residue N2 fraction, by a secant search on ln F."""
        key = (round(purity, 14), round(purge, 14), water, n, scheme)
        if key in self.store:
            return self.store[key]
        module = Module(self.air, n, scheme, water, purge)
        feed, c = self.last.get(water, (self.air.feed(0.75), None))
        old = None
        for _ in range(40):
            c = self._solve(module, feed, c)
            out = module.outlet(c, feed)
            err = np.log((1 - out.x[N2]) / (1 - purity))
            if abs(err) < 1e-12:
                break
            slope = 0.5 if old is None else (np.log(feed) - old[0]) / (err - old[1])
            old = (np.log(feed), err)
            feed = feed * np.exp(np.clip(-err * slope, -0.7, 0.7))
        else:
            raise RuntimeError("purity search did not converge")
        self.imbalance = max(self.imbalance, module.imbalance(c))
        self.last[water] = (feed, c)
        self.store[key] = (module, c, out)
        return self.store[key]

    # codehealth: allow params -- independent operating conditions and the grid
    def outlet(self, purity, purge=0.0, water=1000.0, n=100, scheme="stages"):
        """Outlet of :meth:`state`."""
        return self.state(purity, purge, water, n, scheme)[2]


# ---------------------------------------------------------------- plug flow without pymrm

def _permeate_start(q, g, p, x):
    """Composition of the first permeate where no purge enters: y_j in proportion to its own flux."""
    total = brentq(lambda m: np.sum(q * p * x / (m + q * g)) - 1, 1e-9 * q.max(), 2 * q.max(), xtol=1e-13)
    return q * p * x / (total + q * g)


# codehealth: allow params -- independent operating conditions and the grid
def plug_flow_ode(air, start, purity, purge=0.0, water=1000.0, z0=1e-8, rtol=1e-11):
    """Plug-flow limit by integration from the residue end (DOP853) and a root search on its state.

    Flows are in units of 1 GPU times area times feed pressure. The four unknowns are the logarithms
    of the residue flow, of its CO2 and H2O fractions and the residue-end pressure; the four conditions
    at the feed end are the feed composition and the feed pressure.

    Parameters
    ----------
    start : Outlet
        First estimate, for example the 100-stage solution.
    """
    q, xf, g = air.q(water) / GPU, air.x, air.p_perm / air.p_feed
    unit = GPU * air.area * air.p_feed
    kap = air.pressure_group() * unit

    def rhs(_, s):
        l, v, p = s[:4], s[4:8], s[8]
        m = q * (p * l / l.sum() - g * v / v.sum())
        return np.r_[m, m, kap * l.sum() / p]

    def march(th):
        x = np.r_[purity, 0.0, np.exp(th[1:3])]
        x[O2] = 1 - x.sum()
        l, p = np.exp(th[0]) * x, th[3]
        v = purge * l
        if purge == 0:
            y = _permeate_start(q, g, p, x)
            v = z0 * q * (p * x - g * y)
        s0 = np.r_[l, v, p]
        sol = solve_ivp(rhs, (z0 if purge == 0 else 0.0, 1.0), s0, method="DOP853", rtol=rtol,
                        atol=1e-3 * rtol * np.abs(s0))
        if sol.status != 0:
            raise RuntimeError(sol.message)
        return l, p, sol.y[:, -1]

    def miss(th):
        end = march(th)[2]
        r = np.log(end[:4] / xf)
        return np.r_[r[1:] - r[0], end[8] - 1]

    residue = start.recovery / (1 - purge) * start.feed / unit
    th0 = np.r_[np.log(residue), np.log(start.x[CO2]), np.log(start.x[H2O]), start.pressure / air.p_feed]
    sol = root(miss, th0, tol=1e-12)
    if np.abs(sol.fun).max() > 1e-8:
        raise RuntimeError("shooting did not close")
    l, p, end = march(sol.x)
    feed = end[:4].sum() * unit
    return Outlet(l / l.sum(), (1 - purge) * l.sum() / end[:4].sum(), p * air.p_feed, feed,
                  feed * V_STP * 3600 / air.area)


def vacuum_closed_form(air, feed, water=1000.0):
    """Permeate at zero pressure, no bore pressure drop: l_j = F x_Fj exp(-Q_j t).

    ``t`` follows from the area. Returns the residue mole fractions and the recovery.
    """
    q, x = air.q(water), air.x

    def area_gap(t):
        return np.sum(-x * np.expm1(-q * t) / q) - air.area * air.p_feed / feed

    t = brentq(area_gap, 0.0, 200 / q.max(), xtol=1e-9, rtol=1e-15)
    l = x * np.exp(-q * t)
    return l / l.sum(), l.sum()


# ---------------------------------------------------------------- studies

@dataclass(frozen=True)
class Choices:
    """What the studies compare; a break row changes one field."""

    stages: int = 100                  # grid of "the rule" in the drying studies
    limit: tuple = (400, "vanleer")    # grid and flux of the plug-flow limit
    dx: float = 0.005                  # change per stage in Eq. 22
    major: float = 0.86                # N2 fraction of the area comparison
    label: float = 0.0                 # added to the N2 fraction of the printed dew points
    fig6: str = "hundred"              # stage number held against Fig. 6
    fig8: str = "rule"                 # stage number held against Fig. 8
    order_scheme: str = "stages"       # flux of the first-order ladder
    vacuum_scheme: str = "vanleer"     # flux of the closed-form ladder
    vacuum_water: float = 1000.0       # water permeance of the ladder (the closed form keeps 1,000 GPU)
    ode_purge: float = 0.10            # stands for 10 % purge in the integration route only
    purge_left: bool = False           # purge as a fraction of the product, not of the residue
    liquid: bool = False               # dew point over liquid water everywhere
    common: float = 0.99               # N2 fraction at which Figs. 6 and 8 are compared
    fraction: float = 0.01             # change per stage as a fraction of the feed mole fraction
    fraction_coarse: float = 0.10      # a second, larger fraction for the same limit
    water: float = 1000.0              # water permeance of the area comparison, GPU
    dew_pressure: float = 0.0          # Pa at which the area comparison takes its dew point; 0: residue's own
    alt_liquid: bool = True            # phase of the dew point in the liquid-water variant
    alt_pressure: float = 1e5          # Pa in the variant with the dew point taken at 1 bar
    alt_water: float = 350.0           # GPU in the slower-water variant
    other_stages: int = 800            # second stage number held against the printed dew points
    far_stages: int = 1600             # stage number at which the distance from plug flow is taken
    read_error: float = 0.35           # K, reading error of a Fig. 10 symbol (data sidecar)


BASE = Choices()
WATERS, PURITIES, PURGES = (1000.0, 350.0), (0.82, 0.84, 0.86), (0.0, 0.025, 0.05, 0.075, 0.10)
PRINTED = ((1000.0, 0.86, 0.0, -41.6), (1000.0, 0.86, 0.10, -89.7),      # GPU, N2, purge, C (p. 1297)
           (350.0, 0.86, 0.0, -15.0), (350.0, 0.86, 0.10, -34.1))
PURITY_NODES = np.linspace(0.80, 0.92, 7)


def rms(x):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(x))))


def purge_in(ch, s):
    """Purge as a fraction of the residue leaving stage 1, for either reading of a printed purge."""
    return s / (1 + s) if ch.purge_left else s


# codehealth: allow params -- independent operating conditions and the grid
def pair(solver, ch, purity, purge, water=1000.0):
    """Outlets with the rule's stages and in plug flow, at one purity and purge."""
    n, scheme = ch.limit
    purge = purge_in(ch, purge)
    return (solver.outlet(purity, purge, water, ch.stages),
            solver.outlet(purity, purge, water, n, scheme))


def drying_runs(solver, ch=BASE):
    """The 30 runs of Fig. 10: rows (water, purity, purge, stages, plug flow, largest Eq. 22)."""
    rows = []
    for w in WATERS:
        for x in PURITIES:
            for s in PURGES:
                a, b = pair(solver, ch, x + ch.label, s, w)
                rows.append((w, x, s, a, b, solver.air.eq22(a.feed, w, ch.dx).max()))
    return rows


def dew_misses(solver, points, ch=BASE):
    """Computed less given dew points, K, with the rule's stages and in plug flow.

    ``points`` holds (water permeance, N2 fraction, purge fraction, dew point in C); ``ch.label`` is
    added to the N2 fraction. ``lead`` is by how much 100 stages lies nearer than plug flow.
    """
    dew = np.array([[dew_point(o.pw, ch.liquid) for o in pair(solver, ch, x + ch.label, s, w)]
                    for w, x, s, _ in points])
    miss = dew - np.array([p[3] for p in points])[:, None]
    return {"dew": dew, "miss": miss, "lead": np.abs(miss[:, 1]) - np.abs(miss[:, 0]),
            "rms_stages": rms(miss[:, 0]), "rms_plug": rms(miss[:, 1])}


def _one_root(f, x, y):
    """The one root of the spline through ``(x, y)``, polished with ``f`` itself."""
    steps = np.sign(np.diff(y))
    if np.count_nonzero(np.diff(np.sign(y))) != 1 or abs(steps.sum()) != len(steps):
        raise RuntimeError("the scan does not hold exactly one monotone crossing")
    spline = CubicSpline(x, y)
    found = checks.find_roots(lambda t: float(spline(t)), x[0], x[-1])["roots"]
    if len(found) != 1:
        raise RuntimeError(f"{len(found)} roots on the scan")
    t, slope = found[0], float(spline(found[0], 1))
    for _ in range(12):
        step = f(t) / slope
        t -= step
        if abs(step) < 1e-10:
            return t
    raise RuntimeError("root polishing did not converge")


# codehealth: allow params -- independent operating conditions, the grid and the choices
def purity_at_dew(solver, dew, purge, grid, ch=None):
    """N2 fraction at which the residue has the dew point ``dew`` (C); search on ln p_w.

    ``ch.water`` is the water permeance in GPU, ``ch.liquid`` takes the dew point over liquid water and
    a nonzero ``ch.dew_pressure`` takes it at that pressure in Pa instead of the residue's own.
    """
    ch = BASE if ch is None else ch
    target = np.log((p_liquid if ch.liquid else p_ice)(dew + T_ZERO))

    def f(x):
        out = solver.outlet(x, purge, ch.water, *grid)
        return np.log(out.x[H2O] * (ch.dew_pressure or out.pressure)) - target

    nodes = PURITY_NODES if purge == 0 else PURITY_NODES[PURITY_NODES < 0.885]
    return _one_root(f, nodes, np.array([f(x) for x in nodes]))


def purge_at_dew(solver, dew, purity, grid):
    """Purge at which the residue has the dew point ``dew`` (C) at a given N2 fraction."""
    target = np.log(p_ice(dew + T_ZERO))

    def f(s):
        return np.log(solver.outlet(purity, s, 1000.0, *grid).pw) - target

    return _one_root(f, np.array(PURGES), np.array([f(s) for s in PURGES]))


def area_for_purity(solver, ch, purge):
    """Membrane area per feed, rule's stages over plug flow, at the N2 fraction ``ch.major``."""
    a, b = pair(solver, ch, ch.major, purge)
    return b.per_area / a.per_area


def area_for_dew(solver, ch, dew, purge):
    """The same area ratio at a dew point; also per product, and the two N2 fractions."""
    grids = ((ch.stages, "stages"), ch.limit)
    x = [purity_at_dew(solver, dew, purge, g, ch) for g in grids]
    a, b = (solver.outlet(xi, purge, ch.water, *g) for xi, g in zip(x, grids))
    return {"ratio": b.per_area / a.per_area, "x": x,
            "per_product": b.per_area * b.recovery / (a.per_area * a.recovery)}


def purge_for_dew(solver, ch, dew=-40.0, purity=0.84):
    """Purge in percent with the rule's stages and in plug flow."""
    return [100 * purge_at_dew(solver, dew, purity, g) for g in ((ch.stages, "stages"), ch.limit)]


# codehealth: allow params -- independent operating conditions and the grid
def label_flip(solver, ch, water, purity, purge, printed):
    """Shift of the N2 label (points) at which stages and plug flow miss a printed value equally.

    Both dew points rise as the purity falls, so the two misses are equal and opposite where the mean
    of the two dew points is the printed value.
    """
    def f(d):
        return np.mean([o.dew for o in pair(solver, ch, purity + d / 100, purge, water)]) - printed

    nodes = np.linspace(-1.0, 0.0, 5)
    return _one_root(f, nodes, np.array([f(d) for d in nodes]))


def recovery_misses(solver, points, choice, ch=BASE):
    """Computed less drawn recovery R'/F in points, and the stage numbers used.

    ``points`` holds (N2 fraction, purge fraction, recovery in percent). ``choice`` is ``"hundred"``
    or ``"rule"`` (Eq. 22 at the feed flow of the 100-stage solution).
    """
    miss, used = [], []
    for x, s, drawn in points:
        s = purge_in(ch, s)
        out = solver.outlet(x, s)
        n = 100 if choice == "hundred" else rule(solver.air.eq22(out.feed, 1000.0).max())
        miss.append(100 * solver.outlet(x, s, n=n).recovery - drawn)
        used.append(n)
    return np.array(miss), np.array(used)


def fraction_rule(solver, ch, purity=0.86, purge=0.10):
    """Eq. 22 with the change per stage as a fraction of each feed mole fraction (p. 1294)."""
    feed = solver.outlet(purity, purge).feed
    n = rule(solver.air.eq22(feed, 1000.0, ch.fraction * solver.air.x).max())
    return n, solver.outlet(purity, purge, n=n).dew


def bore_pressure(air, n=100, permeate=0.05):
    """Residue-end over feed pressure at a given permeate recovery, no purge."""
    module, state = Module(air, n), {"c": None}

    def f(per_area):
        feed = air.feed(per_area)
        state["c"], _, ok = module.solve(feed, state["c"])
        if not ok:
            raise RuntimeError("bore pressure case did not converge")
        state["out"] = module.outlet(state["c"], feed)
        return 1 - permeate - state["out"].recovery

    brentq(f, 1.0, 6.0, xtol=1e-10)
    return state["out"].pressure / air.p_feed


def route_gap(solver, ch=BASE):
    """pymrm less integrated dew point, K, and the integrated outlets, at the four printed cases."""
    gaps, outs = [], []
    for w, x, s, _ in PRINTED:
        a, b = pair(solver, ch, x, s, w)
        outs.append(plug_flow_ode(solver.air, a, x, ch.ode_purge if s > 0 else 0.0, w))
        gaps.append(b.dew - outs[-1].dew)
    return np.array(gaps), outs


# codehealth: allow params -- independent operating conditions and the grid
def ladder(solver, ns, scheme, purge, purity=0.86, water=1000.0):
    """ln x_w and recovery on a series of grids at fixed purity."""
    outs = [solver.outlet(purity, purge, water, n, scheme) for n in ns]
    return np.log([o.x[H2O] for o in outs]), np.array([o.recovery for o in outs])


def order_self(y):
    """Orders from successive differences of a series refined by a factor 2."""
    d = np.abs(np.diff(y))
    return np.log2(d[:-1] / d[1:])


def order_exact(y, ref):
    """Orders from the errors against a reference, refinement by a factor 2."""
    e = np.abs(np.asarray(y) - ref)
    return np.log2(e[:-1] / e[1:])


def vacuum_ladder(ch, ns=(100, 200, 400), per_area=2.4):
    """ln x_w on a series of grids and in closed form, permeate at zero pressure."""
    air = replace(Air(), p_perm=0.0, bore_drop=False)
    feed = air.feed(per_area)
    x, _ = vacuum_closed_form(air, feed)
    y, start = [], None
    for n in ns:
        m = Module(air, n, ch.vacuum_scheme, ch.vacuum_water)
        start, _, ok = m.solve(feed, start)
        if not ok:
            raise RuntimeError("vacuum case did not converge")
        y.append(np.log(m.outlet(start, feed).x[H2O]))
    return np.array(y), float(np.log(x[H2O]))


def still_profile(n, scheme, permeance=0.0, purge=0.10):
    """Round-off companion: with every permeance zero the residue flows stay 1. Largest departure."""
    air = replace(Air(), permeance=(permeance,) * 3)
    feed = air.feed(0.8)
    c, _, ok = Module(air, n, "stages", permeance, purge).solve(feed)
    if ok and scheme != "stages":
        c, _, ok = Module(air, n, scheme, permeance, purge).solve(feed, c)
    if not ok:
        raise RuntimeError("companion case did not converge")
    return float(np.abs(c[:, :4] - 1).max())

"""Lumped kinetics of algae in hot water (Valdez, Tocco and Savage 2014) and a tube with axial mixing.

The state has six entries: protein, lipid and carbohydrate still in the solids, aqueous-phase products,
biocrude and gas. The kinetics is linear and isothermal, so a batch is a matrix exponential (scipy).
The steady tube with axial dispersion is solved with pymrm. No plotting and no data loading here: the
page passes the tables in as a :class:`Data` object.

Two names are used throughout. ``printed`` takes the rows of Table 3 with their row labels
(1p, 1l, 1c, 2p, 2l, 2c); ``component`` takes the first six rows as 1p, 2p, 1l, 2l, 1c, 2c.
"""

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares, minimize_scalar
from scipy.sparse.linalg import splu

from pymrm import (compute_boundary_values, construct_coefficient_matrix, construct_convflux_upwind,
                   construct_div, construct_grad)
from pymrm.checks import find_roots, observed_orders

NAN, CPR, SCE = ALGAE = ("Nannochloropsis", "C. protothecoides", "Scenedesmus")
PRODUCTS = ("solids", "aqueous", "biocrude", "gas")
TEMPERATURES = (250, 300, 350, 400)
TIMES = {250: (20, 30, 60, 90), 300: (10, 20, 40, 60), 350: (10, 20, 40, 60), 400: (10, 20, 30, 40)}
BC = 2                     # index of biocrude among PRODUCTS
SIGMA = 3.1                # wt%, the standard deviation the paper uses where none was measured (p. 127)

# Position, in the printed column, of (k1p, k1l, k1c, k2p, k2l, k2c)
ORDERS = {"printed": (0, 1, 2, 3, 4, 5),
          "component": (0, 2, 4, 1, 3, 5),
          "component, k2p and k2l exchanged": (0, 2, 4, 3, 1, 5)}


@dataclass(frozen=True)
class Data:
    """Tables of the page.

    Attributes
    ----------
    k : dict
        Temperature to the ten printed constants (Table 3, top to bottom), 1/min.
    half : dict
        Temperature to half a unit of the last printed digit of each constant.
    composition : dict
        Alga to (protein, lipid, carbohydrate, ash), wt% of the dry alga (Table 1).
    start : dict
        ``(alga, T)`` to ash-free solids, aqueous products and biocrude at time zero, wt% dry.
    measured, sd, drawn : dict
        ``(T, alga)`` to an array (4 times, 4 products), wt% dry; solids without ash.
    curves : dict
        ``(alga, product)`` to (time, yield) of the curves of Fig. 2 (300 C).
    """

    k: dict
    half: dict
    composition: dict
    start: dict
    measured: dict
    sd: dict
    drawn: dict
    curves: dict = field(default_factory=dict)


def fractions(comp):
    """Protein, lipid and carbohydrate as fractions of the ash-free alga."""
    p, l, c, ash = comp
    return np.array([p, l, c]) / (100.0 - ash)


def network(column, order, eq5="printed", exchange=1.0):
    """Matrix M of dx/dt = M x (Eqs. 1 to 6), 1/min.

    Parameters
    ----------
    column : array_like
        Ten constants from the top of Table 3 to the bottom; a leading batch axis is allowed.
    order : str or sequence of int
        Name in ``ORDERS``, or the six positions of k1p, k1l, k1c, k2p, k2l, k2c.
    eq5 : {'printed', 'aqueous'}
        ``printed`` is Eq. 5; ``aqueous`` has k2c x2 where Eq. 5 has k2c x1c.
    exchange : float
        Factor on k3 and k4 (1 is Table 3).
    """
    k = np.asarray(column, dtype=float)
    idx = list(ORDERS[order] if isinstance(order, str) else order)
    k1, k2 = k[..., idx[:3]], k[..., idx[3:]]
    k3, k4 = exchange * k[..., 6], exchange * k[..., 7]
    k5, k6 = k[..., 8], k[..., 9]
    m = np.zeros(k.shape[:-1] + (6, 6))
    for i in range(3):
        m[..., i, i] = -(k1[..., i] + k2[..., i])      # Eqs. 1 to 3
        m[..., 3, i] = k1[..., i]                      # Eq. 4
        m[..., 4, i] = k2[..., i]                      # Eq. 5
    m[..., 3, 3], m[..., 3, 4] = -(k4 + k5), k3
    m[..., 4, 3], m[..., 4, 4] = k4, -(k3 + k6)
    m[..., 5, 3], m[..., 5, 4] = k5, k6                # Eq. 6
    if eq5 == "aqueous":
        m[..., 4, 2] = 0.0
        m[..., 4, 3] = m[..., 4, 3] + k2[..., 2]
    elif eq5 != "printed":
        raise ValueError(f"eq5 must be 'printed' or 'aqueous', not {eq5!r}")
    return m


def batch(m, x0, times):
    """Yields (solids, aqueous, biocrude, gas) of an isothermal batch at ``times``.

    ``x0`` holds one start state of six entries or a stack of them (rows); the result has the shape
    ``x0.shape[:-1] + (len(times), 4)``.
    """
    t = np.atleast_1d(np.asarray(times, dtype=float))
    x = np.einsum("tij,...j->...ti", expm(np.asarray(m) * t[:, None, None]), np.asarray(x0, dtype=float))
    return np.concatenate([x[..., :3].sum(-1, keepdims=True), x[..., 3:]], axis=-1)


PURE = np.hstack([100.0 * np.eye(3), np.zeros((3, 3))])     # pure classes, all of it solids at time zero


def pure_biocrude(m, t):
    """Biocrude (wt%) of pure protein, lipid and carbohydrate after ``t`` min."""
    return batch(m, PURE, [t])[:, 0, BC]


def spread(m, t):
    """Largest minus smallest biocrude of the three pure classes, wt%."""
    return float(np.ptp(pure_biocrude(m, t)))


@dataclass(frozen=True)
class Config:
    """Choices of the page; each break row changes one of them.

    ``component`` and ``printed`` name the row order used in each role. ``runs`` selects the runs scored
    on measured biocrude, ``pair`` the algae of the two differences, ``basis`` the mass they refer to.
    """

    component: str = "component"
    printed: str = "printed"
    eq5: str = "printed"
    exchange: float = 1.0
    rank_T: tuple = (250, 300)
    runs: str = "all"
    pairs: tuple = ((CPR, SCE), (CPR, NAN))
    basis: str = "ash-free"
    replicates: int = 3
    slow_window: tuple = (60, 90)
    start_ash: bool = False
    tube_time: float = 12.0
    mixed_Pe: float = 1.0
    inlet_dispersion: bool = True
    k11_eq5: str = "aqueous"


class Study:
    """All results of the page for one :class:`Config`; every method can be a break row."""

    def __init__(self, data, cfg=None):
        self.d, self.cfg = data, cfg or Config()

    # -- building blocks ------------------------------------------------------
    def m(self, T, role="component", eq5=None):
        """Matrix at temperature ``T`` in the row order that plays ``role``."""
        order = getattr(self.cfg, role)
        return network(self.d.k[T], order, eq5 or self.cfg.eq5, self.cfg.exchange)

    def x0(self, alga, T, comp=None):
        """Start state: measured start, split by the fractions of Table 1 (or ``comp``)."""
        s, a, b = self.d.start[alga, T]
        f = fractions(self.d.composition[alga]) if comp is None else np.asarray(comp, dtype=float)
        return np.r_[s * f, a, b, 0.0]

    def calc(self, T, role="component", eq5=None, comp=None):
        """Calculated yields, shape (3 algae, 4 times, 4 products)."""
        x = np.array([self.x0(a, T, None if comp is None else comp[a]) for a in ALGAE])
        return batch(self.m(T, role, eq5), x, TIMES[T])

    def drawn(self, T):
        """Yields drawn in Fig. 3 (DIGITISED), same shape as :meth:`calc`."""
        return np.array([self.d.drawn[T, a] for a in ALGAE])

    def measured(self, T):
        """Measured yields: Table 2 for two algae, Fig. 3 (DIGITISED) for Nannochloropsis."""
        return np.array([self.d.measured[T, a] for a in ALGAE])

    # -- R1: the row order ----------------------------------------------------
    def bound(self, T, t, role="printed"):
        """Largest share of the solids that Eqs. 1 to 3 can leave after ``t``, for any composition."""
        slowest = min(-np.diag(self.m(T, role))[:3])
        return float(np.exp(-slowest * t))

    def left(self, T):
        """Share of the starting solids that Fig. 3 draws at its first time, one value per alga."""
        s0 = np.array([self.d.start[a, T][0] + (self.d.composition[a][3] if self.cfg.start_ash else 0.0)
                       for a in ALGAE])
        return self.drawn(T)[:, 0, 0] / s0

    def slow_part(self, T=250):
        """Rate (1/min) and share of the slow part of the drawn solids, one pair per alga."""
        i, j = (TIMES[T].index(t) for t in self.cfg.slow_window)
        x, (ti, tj) = self.drawn(T)[:, :, 0], self.cfg.slow_window
        rate = np.log(x[:, i] / x[:, j]) / (tj - ti)
        return rate, x[:, j] * np.exp(rate * tj) / [self.d.start[a, T][0] for a in ALGAE]

    def misses(self, T, role="component", eq5=None, comp=None):
        """Calculated minus drawn yields."""
        return self.calc(T, role, eq5, comp) - self.drawn(T)

    def ranking(self, comp=None):
        """All orders of the first six rows against the yields drawn at ``rank_T``.

        Returns the rms (wt%) of each different set of columns, sorted, the matching orders, and the
        rank and rms of the ``component`` role.
        """
        perms = np.array(list(itertools.permutations(range(6))))
        sse, n, key = np.zeros(len(perms)), 0, []
        for T in self.cfg.rank_T:
            col = np.asarray(self.d.k[T])
            full = np.hstack([col[perms], np.tile(col[6:], (len(perms), 1))])
            key.append(col[perms])
            m = network(full, range(6), self.cfg.eq5, self.cfg.exchange)
            x = np.array([self.x0(a, T, None if comp is None else comp[a]) for a in ALGAE])
            t = np.array(TIMES[T], dtype=float)
            y = np.einsum("ptij,aj->pati", expm(m[:, None] * t[None, :, None, None]), x)
            y = np.concatenate([y[..., :3].sum(-1, keepdims=True), y[..., 3:]], axis=-1)
            e = y - self.drawn(T)[None]
            sse, n = sse + (e**2).sum((1, 2, 3)), n + e[0].size
        # orders that give the same columns (equal printed constants) count once
        _, first = np.unique(np.hstack(key), axis=0, return_index=True)
        cols = np.hstack(key)
        order = first[np.argsort(sse[first], kind="stable")]
        rms = np.sqrt(sse / n)
        own = perms.tolist().index(list(ORDERS[self.cfg.component]))
        rank = 1 + next(i for i, j in enumerate(order) if np.array_equal(cols[j], cols[own]))
        others = [rms[j] for j in order if not np.array_equal(cols[j], cols[own])]
        return {"rms": rms[order], "orders": perms[order], "rank": rank, "own": float(rms[own]),
                "best_other": float(min(others)), "different": len(order)}

    def redraw(self, T):
        """Fit the ten constants inside the rounding of their printed digits to the drawn yields.

        Fractions: carbohydrate 0.33 for all three algae. Returns calculated minus drawn yields.
        """
        lo, w = self.d.k[T] - self.d.half[T], 2 * self.d.half[T]
        x = np.array([self.x0(a, T, REDRAWN[a]) for a in ALGAE])

        def miss(u):
            m = network(lo + w * u, self.cfg.component, self.cfg.k11_eq5)
            return (batch(m, x, TIMES[T]) - self.drawn(T)).ravel()

        fit = least_squares(miss, np.full(10, 0.5), bounds=(0, 1), xtol=1e-10, ftol=1e-10)
        if not fit.success:
            raise RuntimeError(f"redraw at {T} C: {fit.message}")
        return miss(fit.x).reshape(3, 4, 4)

    # -- R2: measured biocrude --------------------------------------------------
    def rms_measured(self, T, role="component"):
        """Rms distance of calculated and measured biocrude, wt%."""
        e = (self.calc(T, role) - self.measured(T))[:, :, BC]
        if self.cfg.runs == "C. protothecoides, first time":
            e = e[1:2, :1]
        return float(np.sqrt((e**2).mean()))

    def squares(self, T, role="component", algae=(1, 2)):
        """Sum of squares over the four products against the measured yields, wt%^2."""
        e = (self.calc(T, role) - self.measured(T))[list(algae)]
        return float((e**2).sum())

    # -- R3: when the composition stops to matter ---------------------------------
    def fade(self, T, role="component", eq5=None, level=SIGMA, t_max=90.0):
        """Last time (min) at which the spread of the pure classes exceeds ``level``; one crossing."""
        m = self.m(T, role, eq5)
        r = find_roots(lambda t: spread(m, t) - level, 0.01, t_max, n_scan=361, xtol=1e-11)
        down = [t for t in r["roots"] if spread(m, t + 1e-4) < spread(m, t - 1e-4)]
        if r["failed"] or len(down) != 1 or spread(m, t_max) > level:
            raise RuntimeError(f"{T} C, {role}: not one downward crossing: {r['roots']}")
        return float(down[0])

    def spread_after(self, T, t0=12.0, role="component", eq5=None, t_max=90.0):
        """Largest spread of the pure classes on [t0, t_max], wt%."""
        m = self.m(T, role, eq5)
        t = np.linspace(t0, t_max, 313)
        s = np.array([spread(m, q) for q in t])
        i = int(np.argmax(s))
        if i in (0, len(t) - 1):
            return float(s[i])                       # an end of the interval
        r = minimize_scalar(lambda q: -spread(m, q), bounds=(t[i - 1], t[i + 1]), method="bounded",
                            options={"xatol": 1e-10})
        return float(max(-r.fun, s[i]))

    def difference_extreme(self, T, a=CPR, b=SCE, role="component", t_max=90.0):
        """Extreme over time of the biocrude of alga ``a`` minus ``b``, ash-free solids at the start."""
        df = fractions(self.d.composition[a]) - fractions(self.d.composition[b])
        m = self.m(T, role)

        def f(t):
            return float(pure_biocrude(m, t) @ df)

        t = np.linspace(0.05, t_max, 1200)
        v = np.array([f(q) for q in t])
        i = int(np.argmin(v))
        turns = np.diff(np.sign(np.diff(v[max(i - 3, 0):i + 4])))
        if i in (0, len(t) - 1) or np.count_nonzero(turns) != 1 or abs(v).max() > abs(v[i]) + 1e-12:
            raise RuntimeError(f"{T} C: the extreme is not one interior minimum")
        r = minimize_scalar(f, bounds=(t[i - 1], t[i + 1]), method="bounded", options={"xatol": 1e-10})
        return float(r.fun)

    # -- R4: the three algae at 350 and 400 C ---------------------------------------
    def pair(self, a, b, what="measured", temperatures=(350, 400), basis=None):
        """Biocrude of alga ``a`` minus alga ``b``, one value per run, wt%."""
        out = []
        for T in temperatures:
            y = {"measured": self.measured, "drawn": self.drawn, "calculated": self.calc}[what](T)
            v = [y[ALGAE.index(q), :, BC] / ((1 - self.d.composition[q][3] / 100)
                                            if (basis or self.cfg.basis) == "ash-free" else 1) for q in (a, b)]
            out.append(v[0] - v[1])
        return np.concatenate(out)

    def pair_error(self, T=350):
        """Standard error of the mean difference C. protothecoides minus Scenedesmus at 350 C, dry."""
        v = sum((self.d.sd[T, a][:, BC]**2).sum() for a in (CPR, SCE)) / self.cfg.replicates
        return float(np.sqrt(v) / len(TIMES[T]))

    # -- R5: the tube ---------------------------------------------------------------
    def tube_spread(self, T, Pe, tau=None, role="component"):
        """Spread of the pure classes at the outlet of the tube, closed form, wt%."""
        m, tau = self.m(T, role), self.cfg.tube_time if tau is None else tau
        return float(np.ptp([tube_exact(m, tau, Pe, x)[4] for x in PURE]))

    def tube_grid(self, T, Pe, tau, x_in, ns=(100, 200, 400, 800)):
        """Biocrude at the outlet from pymrm on four grids, against the closed form."""
        exact = tube_exact(self.m(T), tau, Pe, x_in)[4]
        study = observed_orders(lambda n: Tube(self.m(T), tau, Pe, n, self.cfg.inlet_dispersion).outlet(x_in)[4], ns)
        q = np.array([float(v) for v in np.asarray(study["values"])])
        err = np.abs(q - exact)
        return {"values": q, "exact": exact, "orders_exact": np.log2(err[:-1] / err[1:]),
                "orders_self": np.asarray(study["orders"], dtype=float),
                "richardson_gap": abs(2 * q[-1] - q[-2] - exact), "richardson": 2 * q[-1] - q[-2]}


    # -- the numbers behind the claims --------------------------------------------------
    def numbers(self, names=None):
        """Values of the page's claims by name; a break row asks for the ones it targets."""
        hot = [(T, r, e) for T in (350, 400) for r in ("component", "printed") for e in ("printed", "aqueous")]
        cache = {}

        def once(key, f):
            if key not in cache:
                cache[key] = f()
            return cache[key]

        def largest(T, role, product=slice(None)):
            return float(np.abs(self.misses(T, role)[:, :, product]).max())

        def fades():
            return once("fade", lambda: [self.fade(*h) for h in hot])

        def tube():
            feeds = [np.r_[100 * fractions(self.d.composition[a]), 0, 0, 0] for a in (CPR, SCE)]
            return once("tube", lambda: [self.tube_grid(350, Pe, 10.0, x) for x in feeds for Pe in (100.0, 10.0, 1.0)])

        def curves():
            out = [np.abs(batch(self.m(300), self.x0(a, 300), t)[:, PRODUCTS.index(p)] - y).max()
                   for (a, p), (t, y) in self.d.curves.items()]
            return float(max(out))

        f = {
            "k1_ratio_250": lambda: float(min(self.left(250)) / self.bound(250, 20)),
            "k1_ratio_300": lambda: float(min(self.left(300)) / self.bound(300, 10)),
            "bound_250": lambda: self.bound(250, 20),
            "bound_300": lambda: self.bound(300, 10),
            "left_250": lambda: float(self.left(250).mean()),
            "left_300": lambda: float(self.left(300).mean()),
            "slow_rate": lambda: float(self.slow_part()[0].mean()),
            "slow_share": lambda: float(self.slow_part()[1].mean()),
            "k2_miss_250": lambda: largest(250, "component"),
            "k2_miss_300": lambda: largest(300, "component"),
            "k2_miss_fig2": curves,
            "miss_printed_250": lambda: largest(250, "printed"),
            "miss_printed_300": lambda: largest(300, "printed"),
            "k3_rank": lambda: once("rank", self.ranking)["rank"],
            "k3_next": lambda: (lambda r: r["best_other"] / r["own"])(once("rank", self.ranking)),
            "k4_component": lambda: largest(250, "component", BC),
            "k4_printed": lambda: largest(250, "printed", BC),
            "k5_max": lambda: max(abs(self.rms_measured(T) - self.rms_measured(T, "printed")) for T in TEMPERATURES),
            **{f"rms_{T}_{r}": (lambda T=T, r=r: self.rms_measured(T, r)) for T in (250, 300)
               for r in ("component", "printed")},
            "squares_component": lambda: self.squares(250),
            "squares_printed": lambda: self.squares(250, "printed"),
            "k6_latest": lambda: max(fades()),
            "fade_earliest": lambda: min(fades()),
            "spread_12": lambda: max(self.spread_after(T, 12.0, r, e) for T, r, e in hot),
            "k7_fade_300": lambda: self.fade(300),
            "k8_measured_1": lambda: float(self.pair(*self.cfg.pairs[0]).mean()),
            "k8_measured_2": lambda: float(self.pair(*self.cfg.pairs[1]).mean()),
            "k8_drawn_1": lambda: float(self.pair(*self.cfg.pairs[0], "drawn").mean()),
            "k8_drawn_2": lambda: float(self.pair(*self.cfg.pairs[1], "drawn").mean()),
            "pair_350": lambda: float(self.pair(*self.cfg.pairs[0], temperatures=(350,), basis="dry").mean()),
            "pair_350_se": self.pair_error,
            "nan_400_1min": lambda: float(batch(self.m(400), self.x0(NAN, 400), [1.0])[0, BC]),
            "k9_order": lambda: float(max(np.concatenate([g["orders_exact"] for g in tube()]), key=lambda q: abs(q - 1.02))),
            "k9_gap": lambda: float(max(g["richardson_gap"] for g in tube())),
            "k10_plug": lambda: max(self.tube_spread(T, np.inf) for T in (350, 400)),
            "k10_mixed": lambda: min(self.tube_spread(T, self.cfg.mixed_Pe) for T in (350, 400)),
            "k11_redraw": lambda: float(max(np.abs(self.redraw(T)).max() for T in TEMPERATURES)),
        }
        return {n: f[n]() for n in (names or f)}


# Fractions (protein, lipid, carbohydrate) that redraw Fig. 3 best: carbohydrate 0.33 for every alga
REDRAWN = {NAN: (0.58, 0.09, 0.33), CPR: (0.12, 0.57, 0.33), SCE: (0.56, 0.09, 0.33)}


def tube_exact(m, tau, Pe, x_in):
    """Outlet of a steady tube with axial dispersion, closed form through the eigenvalues of M.

    ``Pe = inf`` is plug flow and ``Pe = 0`` a stirred tank; ``tau`` is the mean time in min.
    """
    x_in = np.asarray(x_in, dtype=float)
    if np.isinf(Pe):
        return expm(tau * m) @ x_in
    if Pe == 0:
        return np.linalg.solve(np.eye(6) - tau * m, x_in)
    w, v = np.linalg.eig(m)
    a = np.sqrt(1 - 4 * w * tau / Pe + 0j)
    g = 4 * a * np.exp(Pe * (1 - a) / 2) / ((1 + a)**2 - (1 - a)**2 * np.exp(-a * Pe))
    return np.real(v @ (g * np.linalg.solve(v, x_in.astype(complex))))


class Tube:
    """Steady tube with axial dispersion, finite volumes in pymrm.

    0 = -dx/dz + (1/Pe) d2x/dz2 + tau M x on 0 < z < 1, for the six lumps together. The equations are
    linear: one sparse factorisation serves every feed.

    Parameters
    ----------
    m : ndarray, shape (6, 6)
        Rate matrix, 1/min.
    tau : float
        Mean time, min.
    Pe : float
        Velocity times length over dispersion coefficient.
    n : int
        Number of cells.
    inlet_dispersion : bool
        ``False`` leaves the dispersion flux out of the inlet condition (a break row).
    """

    def __init__(self, m, tau, Pe, n, inlet_dispersion=True):
        self.shape, self.z_f = (n, 6), np.linspace(0.0, 1.0, n + 1)
        # inlet, outward normal -z:  x - (1/Pe) dx/dz = x_in   ->  (1/Pe) dx/dn + x = x_in
        # outlet, outward normal +z: dx/dz = 0                 ->  dx/dn = 0
        self.a_in = 1.0 / Pe if inlet_dispersion else 0.0
        bc = self._bc(np.ones(6))
        grad, grad_bc = construct_grad(self.shape, self.z_f, bc=bc)
        conv, conv_bc = construct_convflux_upwind(self.shape, self.z_f, bc=bc, v=1.0)
        div = construct_div(self.shape, self.z_f, nu=0)                                # Cartesian
        react = construct_coefficient_matrix((tau * np.asarray(m))[None], shape=((n, 6, 1), (n, 1, 6)))
        self.lu = splu(div @ (conv - grad / Pe) - react)
        # right-hand side for x_in = 1 in every lump; it scales with x_in lump by lump
        self.rhs = -np.asarray((div @ (conv_bc - grad_bc / Pe)).todense()).reshape(self.shape)

    def _bc(self, x_in):
        return ({"a": self.a_in, "b": 1.0, "d": np.asarray(x_in, dtype=float)[None, :]},
                {"a": 1.0, "b": 0.0, "d": 0.0})

    def solve(self, x_in):
        """Profile of the six lumps at the cell centres, shape (n, 6)."""
        return self.lu.solve((self.rhs * np.asarray(x_in, dtype=float)).ravel()).reshape(self.shape)

    def outlet(self, x_in):
        """State on the outlet face."""
        value, _ = compute_boundary_values(self.solve(x_in), self.z_f, bc=self._bc(x_in)[1], bound_id=1)
        return np.asarray(value).ravel()


class CompositionFades(UserWarning):
    """The calculated biocrude hardly depends on the composition any more."""


def batch_yields(k, protein, lipid, carbohydrate, T, t, start):
    """Yields of an alga in a batch, component order, with the rate constants of Table 3.

    Parameters
    ----------
    k : dict
        Temperature to the ten constants of Table 3 (``Data.k``).
    protein, lipid, carbohydrate : float
        Fractions of the ash-free alga; they must add to 1 within 0.005.
    T : int
        250, 300, 350 or 400 C. The paper gives no law between these columns, so others raise.
    t : float
        Batch time in min, heat-up included. The runs lie between 10 min (20 min at 250 C) and 90, 60,
        60 and 40 min at the four temperatures; outside that range the function warns.
    start : tuple of float
        Ash-free solids, aqueous products and biocrude at time zero, wt% (an extraction at room
        temperature). Yields come back on the same basis.

    Returns
    -------
    dict
        ``solids``, ``aqueous``, ``biocrude``, ``gas`` in wt%, and ``pure_spread``: the difference in
        biocrude between the pure classes after ``t``, wt% of their ash-free mass.
    """
    f, s = np.array([protein, lipid, carbohydrate], dtype=float), np.array(start, dtype=float)
    if T not in TEMPERATURES:
        raise ValueError(f"T = {T} C: Table 3 has columns at {TEMPERATURES} C only, and no law between them")
    if not np.all(np.isfinite(f)) or np.any(f < 0) or abs(f.sum() - 1) > 0.005:
        raise ValueError(f"fractions {f.tolist()} must be non-negative and add to 1 (ash-free)")
    if s.shape != (3,) or not np.all(np.isfinite(s)) or np.any(s < 0) or not 0 < s.sum() <= 100.5:
        raise ValueError("start must be (solids without ash, aqueous, biocrude), non-negative, at most 100 wt%")
    if not (np.isfinite(t) and t >= 0):
        raise ValueError(f"t = {t} min must not be negative")
    if not TIMES[T][0] <= t <= TIMES[T][-1]:
        warnings.warn(f"no run of the paper at {T} C lies at {t} min: {TIMES[T][0]} to {TIMES[T][-1]} min", stacklevel=2)
    m = network(k[T], "component")
    y = batch(m, np.r_[s[0] * f, s[1:], 0.0], [t])[0]
    width = spread(m, t)
    if width < SIGMA and t >= 1:
        warnings.warn(f"at {T} C and {t} min pure protein, lipid and carbohydrate differ by {width:.1f} wt% "
                      "in biocrude: do not rank algae with this number", CompositionFades, stacklevel=2)
    return {**dict(zip(PRODUCTS, y.tolist())), "pure_spread": width}

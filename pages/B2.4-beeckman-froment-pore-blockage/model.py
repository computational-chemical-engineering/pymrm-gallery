"""Pores that coke covers and blocks, after Beeckman and Froment (1979, 1982). Page B2.4.

Part 1: pores without concentration gradients (closed sums of the 1979 paper), sets of pores, the size of a
concave start, and the search for the dead-end pores that imitate a given curve.
Part 2: the dead-end pore of the 1982 paper with diffusion and reaction, solved with pymrm for all open
lengths at once, and three descriptions of its coking: the exact chain of open lengths, the paper's averaged
covering rate, and a random simulation.
Part 3: the studies of the page as functions of one configuration, so that the break table can inject defects.
Part 4: closed forms used only for the table of independent check values.

``u`` is the reduced time r_s0 t of the 1979 paper; activity is relative to the fresh state; coverage is the
fraction of all sites covered.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, linprog, minimize, minimize_scalar
from scipy.special import ndtr, ndtri

from pymrm import NumJac, construct_coefficient_matrix, construct_div, construct_grad, newton
from pymrm.checks import find_roots


def one_root(f, lo, hi, n_scan=64, log=False, xtol=1e-12):
    """The single root of ``f`` on ``[lo, hi]``; raises when there is none or more than one."""
    q = find_roots(f, lo, hi, n_scan=n_scan, log=log, xtol=xtol)
    if len(q["roots"]) != 1 or len(q["failed"]):
        raise RuntimeError(f"expected one root on [{lo}, {hi}]: {q}")
    return float(q["roots"][0])


# --------------------------------------------------------------------------- 1. pores without gradients

def pore(N, u, ends, drop_last=False):
    """Mean activity, its u-derivative and mean coverage of a pore with N sites.

    Eqs. 21 and 23 (one open end), 32 and 34 (two open ends) of the 1979 paper.
    ``drop_last`` leaves out the last term of Eqs. 32 and 34 (a defect for the break table).
    """
    u = np.atleast_1d(np.asarray(u, float))
    n = np.arange(1, N + 1)
    E = np.exp(-np.outer(u, n))
    a, d, o = E.mean(1), -(E * n).mean(1), (-np.expm1(-np.outer(u, n)) / n).mean(1)
    if ends == 2:
        last = 0.0 if drop_last else 1.0
        a, d = 2 * a - last * E[:, -1], 2 * d + last * N * E[:, -1]
        o = 2 * o + last * np.expm1(-N * u) / N
    return a, d, o


@dataclass(frozen=True)
class PoreSet:
    """Independent pores: classes of blockable pores and sites in pores too wide to block.

    Parameters
    ----------
    sizes : tuple of int
        Sites per pore of each blockable class.
    weights : tuple of float
        Fraction of all sites in each class.
    free : float
        Fraction of the sites in pores that coke cannot block.
    """

    sizes: tuple
    weights: tuple
    free: float

    def curve(self, u, ends, one_ended=None, drop_last=False):
        """Activity, u-derivative and coverage, Eqs. 41 and 42; ``one_ended`` mixes in dead-end pores."""
        u = np.atleast_1d(np.asarray(u, float))
        f = one_ended if one_ended is not None else (1.0 if ends == 1 else 0.0)
        a, d, o = self.free * np.exp(-u), -self.free * np.exp(-u), -self.free * np.expm1(-u)
        for N, w in zip(self.sizes, self.weights):
            for x, e in ((f, 1), (1 - f, 2)):
                if x:
                    q = pore(N, u, e, drop_last)
                    a, d, o = a + w * x * q[0], d + w * x * q[1], o + w * x * q[2]
        return a, d, o

    def start(self, ends, one_ended=None):
        """Slope and second derivative of activity against coverage for the fresh set.

        A site with one path of n sites has u-derivatives -n and n^2; a site with x and y sites on its
        two sides has -1 and 1 - 2 x y.
        """
        f = one_ended if one_ended is not None else (1.0 if ends == 1 else 0.0)
        a1, a2 = -self.free, self.free
        for N, w in zip(self.sizes, self.weights):
            n = np.arange(1, N + 1)
            a1 -= w * (f * n.mean() + 1 - f)
            a2 += w * (f * (n**2).mean() + (1 - f) * (1 - 2 * ((n - 1) * (N - n)).mean()))
        return a1, a2 - a1**2

    def end(self, ends):
        """Coverage when no site works any more."""
        o = self.free
        for N, w in zip(self.sizes, self.weights):
            h = (1 / np.arange(1, N + 1)).mean()
            o += w * (h if ends == 1 else 2 * h - 1 / N)
        return o

    def half_gap(self, ends=2):
        """Half the largest height of the curve above its lower convex envelope.

        For a curve with one bend the envelope is the straight line from the fresh point to the point where it
        touches the curve; use ``hull_half_gap`` for other curves. No convex curve can come closer to this
        curve than half that height.
        """
        if self.start(ends)[1] >= 0:
            return 0.0
        _, am, om, _, _, m = self.bend(ends)
        return (am - 1 - m * om) / 2

    def bend(self, ends=2):
        """The bend of a curve with one bend and a concave start.

        Returns (reduced time, activity, coverage) where the curve is highest above the straight line from
        the fresh point, then (activity, coverage) where that line touches the curve, then its slope.
        """
        def slope(u):
            a, d, _ = self.curve(u, ends)
            return float(d[0] / a[0])

        def chord(u):
            a, _, o = self.curve(u, ends)
            return float((a[0] - 1) / o[0])
        ut = one_root(lambda u: slope(u) - chord(u), 1e-3, 6.0, log=True)
        m = chord(ut)
        um = one_root(lambda u: slope(u) - m, 1e-6, 0.95 * ut)
        a, _, o = self.curve(um, ends)
        at, _, ot = self.curve(ut, ends)
        return um, float(a[0]), float(o[0]), float(at[0]), float(ot[0]), m


def uniform(N):
    """A set with one kind of pore."""
    return PoreSet((N,), (1.0,), 0.0)


def printed_set(table, coke_size, strict=False, factor=1.0, total=1000):
    """Table II of the 1979 paper for one coke size in angstrom.

    ``strict`` blocks D < Dc instead of the printed D <= Dc; ``factor`` scales the sites per pore
    (rounded to whole sites).
    """
    D, N, pores = (table[c].to_numpy() for c in ("diameter_A", "sites_per_pore", "pores"))
    N = np.maximum(1, np.floor(N * factor + 0.5)).astype(int)
    wide = (total - table["sites"].sum()) * factor
    b = D < coke_size if strict else D <= coke_size
    s = N * pores
    T = s.sum() + wide
    return PoreSet(tuple(int(x) for x in N[b]), tuple(s[b] / T), float((s[~b].sum() + wide) / T))


def slope_rise(sites, share, rate, mass, u=None):
    """Smallest step of the slope d(activity)/d(coke) along the curve of a set of dead-end pores.

    Each class has ``sites`` sites per pore, a ``share`` of the sites, a covering rate and a coke mass
    per covered site. A step below zero means that the curve is not convex. Steps are relative to the
    start slope. Returns the smallest step and the slopes.
    """
    u = np.r_[0, np.geomspace(1e-5, 8, 1500)] if u is None else u
    num = den = 0.0
    for N, w, k, m in zip(sites, share, rate, mass):
        n = np.arange(1, N + 1)
        E = np.exp(-k * np.outer(u, n)) * w / N
        num, den = num - k * (E * n).sum(1), den + k * m * E.sum(1)
    s = num / den
    return float(np.diff(s).min() / abs(s[0])), s


def simulate(N, u, ends, pores, rng):
    """Random covering of pores, no formula of the paper: activity and coverage of each pore.

    Each site draws the time at which it would be covered. In a dead-end pore it is covered only if no
    site in front was covered before; with two open ends one free side is enough.
    """
    t = rng.exponential(size=(pores, N))
    big = np.full((pores, 1), np.inf)
    before = np.hstack([big, np.minimum.accumulate(t, 1)[:, :-1]])
    after = np.hstack([np.minimum.accumulate(t[:, ::-1], 1)[:, ::-1][:, 1:], big])
    reach = before if ends == 1 else np.maximum(before, after)
    a = np.array([((t > x) & (reach > x)).mean(1) for x in u])
    o = np.array([((t <= x) & (reach > t)).mean(1) for x in u])
    return a, o


def lower_hull(x, a):
    """Lower convex envelope of a sampled curve, on its own points."""
    h = []
    for p in zip(x, a):
        while len(h) > 1 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                              - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
            h.pop()
        h.append(p)
    h = np.array(h)
    return np.interp(x, h[:, 0], h[:, 1])


def hull_half_gap(x, a):
    """Half the largest height of a sampled curve above its lower convex envelope."""
    return float((a - lower_hull(x, a)).max() / 2)


U = np.r_[0, np.geomspace(1e-5, 45, 1600)]      # reduced times of a sampled curve


def on_axis(o, a, x):
    """Activity at the coke contents ``x``; zero beyond the end of the curve."""
    return np.interp(x, o, a, right=0.0)


def best_scale(law, target, lo, hi):
    """Scale s for which ``law(s)`` is closest to ``target``: (s, largest activity difference)."""
    def f(s):
        return float(np.abs(law(s) - target).max())
    S = np.linspace(lo, hi, 161)
    i = int(np.argmin([f(s) for s in S]))
    q = minimize_scalar(f, bounds=(S[max(i - 1, 0)], S[min(i + 1, len(S) - 1)]), method="bounded",
                        options=dict(xatol=1e-10))
    return float(q.x), float(q.fun)


class RivalSearch:
    """Dead-end pores with free sizes and a free coke scale against a given curve.

    Minimises the largest activity difference over the whole coke axis. ``linear_steps`` solves a
    sequence of linear programmes over the site shares of all sizes; ``pairs`` runs Nelder-Mead on
    the share and the scale for every pair of small sizes. ``ends`` and ``scale`` (a fixed coke scale for
    ``linear_steps``) serve the break table.
    """

    SIZES = tuple(range(1, 41)) + (50, 75, 100, 200)

    def __init__(self, coverage, activity, points=500, ends=1, scale=None):
        self.fixed = scale
        self.x = np.linspace(0, 1.25 * coverage[-1], points)
        self.target = on_axis(coverage, activity, self.x)
        q = [pore(N, U, ends) for N in self.SIZES]
        self.A, self.D, self.O = (np.array([p[k] for p in q]).T for k in range(3))

    def distance(self, w, s):
        """Largest activity difference for site shares ``w`` and coke scale ``s``."""
        return float(np.abs(on_axis(s * (self.O @ w), self.A @ w, self.x) - self.target).max())

    def linear_steps(self, starts=((5, 1.2), (4, 1.0), (4, 1.3), (2, 1.2)), steps=60):
        """Best (distance, shares, scale) over several starts, by linear programmes in a trust region."""
        best = (np.inf, None, None)
        n = len(self.SIZES)
        for N0, s in starts:
            s = s if self.fixed is None else self.fixed
            w = np.full(n, 0.1 / n)
            w[self.SIZES.index(N0)] += 0.9
            f, trust = self.distance(w, s), 0.3
            for _ in range(steps):
                a, d, o = self.A @ w, self.D @ w, self.O @ w
                ui = np.interp(self.x, s * o, U, right=np.nan)
                ok = np.isfinite(ui)
                i = np.clip(np.searchsorted(U, np.where(ok, ui, 0.0)) - 1, 0, len(U) - 2)
                t = ((np.where(ok, ui, 0.0) - U[i]) / (U[i + 1] - U[i]))[:, None]
                Ai, Oi = ((1 - t) * M[i] + t * M[i + 1] for M in (self.A, self.O))
                ai = Ai @ w
                sl = (((1 - t) * self.D[i] + t * self.D[i + 1]) @ w) / np.maximum(ai, 1e-300)
                J = np.c_[Ai - sl[:, None] * Oi, -sl * (Oi @ w) / s] * ok[:, None]
                r = np.where(ok, ai, 0.0) - self.target
                one = np.ones((len(r), 1))
                lp = linprog(np.r_[np.zeros(n + 1), 1.0],
                             A_ub=np.vstack([np.hstack([J, -one]), np.hstack([-J, -one])]), b_ub=np.r_[-r, r],
                             A_eq=[np.r_[np.ones(n), 0, 0]], b_eq=[0.0],
                             bounds=[(max(-wi, -trust), trust) for wi in w]
                             + [(-trust, trust) if self.fixed is None else (0, 0), (0, None)])
                if lp.status != 0:
                    break
                w2, s2 = np.maximum(w + lp.x[:n], 0), max(s + lp.x[n], 0.05)
                w2 = w2 / w2.sum()
                f2 = self.distance(w2, s2)
                if f2 < f - 1e-9:
                    w, s, f = w2, s2, f2
                    trust *= 1.5
                else:
                    trust *= 0.35
                if trust < 1e-6:
                    break
            if f < best[0]:
                best = (f, w, s)
        return best

    def pairs(self, largest=9, refine=10, at=None):
        """Best (distance, sizes, share, scale) over all pairs of sizes up to ``largest``.

        The distance is the largest activity difference, or with ``at`` the root of the sum of squares at
        those coke contents.
        """
        x = self.x if at is None else at
        target = self.target if at is None else np.interp(at, self.x, self.target)
        def f(p, i, j):
            if not (0 <= p[0] <= 1 and p[1] > 0.05):
                return 10.0
            a = p[0] * self.A[:, i] + (1 - p[0]) * self.A[:, j]
            o = p[0] * self.O[:, i] + (1 - p[0]) * self.O[:, j]
            d = on_axis(p[1] * o, a, x) - target
            return float(np.abs(d).max() if at is None else np.linalg.norm(d))
        coarse = [min((f((w, s), i, j), i, j, w, s) for w in (0.1, 0.35, 0.6, 0.85)
                      for s in np.linspace(0.6, 2.2, 17))
                  for i in range(largest) for j in range(i + 1, largest)]
        out = []
        for _, i, j, w, s in sorted(coarse)[:refine]:
            q = minimize(f, (w, s), args=(i, j), method="Nelder-Mead",
                         options=dict(xatol=1e-8, fatol=1e-10, maxiter=600))
            out.append((float(q.fun), (self.SIZES[i], self.SIZES[j]), float(q.x[0]), float(q.x[1])))
        return min(out)


def nearest_convex(x, y, sweeps=20000):
    """Convex sequence nearest to ``y`` at the points ``x`` in the sum of squares (Dykstra projections)."""
    z, p = y.copy(), np.zeros((len(y) - 2, 3))
    g = np.array([[-(x[i + 2] - x[i + 1]), x[i + 2] - x[i], -(x[i + 1] - x[i])] for i in range(len(y) - 2)])
    g /= np.linalg.norm(g, axis=1)[:, None]
    for _ in range(sweeps):
        old = z.copy()
        for i in range(len(g)):
            v = z[i:i + 3] + p[i]
            new = v - max(g[i] @ v, 0.0) * g[i]
            p[i], z[i:i + 3] = v - new, new
        if np.abs(z - old).max() < 1e-12:
            return z
    raise RuntimeError("projection did not converge")


def best_power(difference, sd, alarm=0.05):
    """Largest chance to reject a fixed rival curve (Neyman-Pearson, normal errors, 5 % false alarms).

    ``difference`` holds true minus rival activity at the measured points, or its norm. A test that keeps its false
    alarm rate for a family of curves has at most this power for each member of the family.
    """
    return float(ndtr(np.linalg.norm(difference) / sd - ndtri(1 - alarm)))


def design_power(q, sd, counts=(6, 8, 2), at=1.0, alarm=0.05):
    """Chance that a one-sided test on three coke contents finds the bend of a set with two open ends.

    ``counts`` points lie at the fresh state, at the coke content where the curve is highest above the straight
    line that touches it, and at the touching point. The test asks whether the middle mean lies above the chord
    of the outer two by more than a normal error ``sd`` allows with ``alarm`` false alarms; a convex curve lies
    on or below that chord. ``at`` scales the middle coke content (for the break table).
    """
    _, _, om, a_touch, o_touch, _ = q.bend(2)
    om *= at
    o, a = set_axis_curve(q, 2)
    t = om / o_touch
    effect = np.interp(om, o, a) - (1 - t) - t * a_touch
    se = sd * np.sqrt(1 / counts[1] + (1 - t)**2 / counts[0] + t**2 / counts[2])
    return float(ndtr(effect / se - ndtri(1 - alarm)))


def pair_library(x, ends=1):
    """Activity at the coke contents ``x`` for pairs of pore sizes, shares of the two and coke scales.

    Sizes are i = 1 to ``largest`` with i + 1 to i + ``span`` sites, all with ``ends`` open ends; the
    coke scale runs from 0.5 to 3.5.
    """
    return _pair_library(tuple(x), ends)


@lru_cache(maxsize=None)
def _pair_library(x, ends):
    x = np.array(x)
    P = {n: pore(n, U, ends) for n in range(1, 14)}
    s = np.linspace(0.5, 3.5, 121)
    pairs = [(i, j) for i in range(1, 10) for j in range(i + 1, i + 5)]
    mixes = [(w * P[i][0] + (1 - w) * P[j][0], w * P[i][2] + (1 - w) * P[j][2])
             for i, j in pairs for w in np.linspace(0, 1, 17)]
    return np.array([on_axis(v * o, a, x) for a, o in mixes for v in s])


def set_library(x, sets, ends=1, scales=601):
    """Activity at the coke contents ``x`` for given pore sets and coke scales from 0.4 to 3."""
    s = np.linspace(0.4, 3.0, scales)
    rows = []
    for q in sets:
        o, a = set_axis_curve(q, ends)
        rows.extend(on_axis(v * o, a, x) for v in s)
    return np.array(rows)


def _misfit(library, samples, chunk=200):
    """Smallest sum of squares of each sample against any curve of the library."""
    norms = (library**2).sum(1)
    out = []
    for i in range(0, len(samples), chunk):
        y = samples[i:i + chunk]
        out.append((norms[:, None] - 2 * library @ y.T).min(0) + (y**2).sum(1))
    return np.concatenate(out)


def fit_power(y, library, sd, rng, null=4000, runs=2000):
    """Simulated chance that fitting a family of curves rejects it, with its standard error.

    The test statistic is the smallest sum of squares over the library. The limit that gives 5 % false
    alarms is the quantile of ``null`` simulated experiments on the library curve nearest to the true values
    ``y``; the power is the share of ``runs`` experiments on ``y`` above that limit. The standard error holds
    the binomial part and, from 200 resamples, the part from the simulated limit.
    """
    distance = np.sqrt(((library - y)**2).sum(1))
    near = library[np.argmin(distance)]
    noise = [sd * rng.standard_normal((n, len(y))) for n in (null, runs)]
    # No curve further from y than this can be the best fit of any sample (triangle inequality)
    reach = distance.min() + 2 * max(np.linalg.norm(e, axis=1).max() for e in noise)
    library = library[distance <= reach]
    s0 = _misfit(library, near + noise[0])
    s1 = np.sort(_misfit(library, y + noise[1]))
    above = lambda t: 1 - np.searchsorted(s1, t, "right") / runs    # noqa: E731
    power = float(above(np.quantile(s0, 0.95)))
    boot = above(np.quantile(rng.choice(s0, (200, null)), 0.95, axis=1))
    return power, float(np.sqrt(boot.var() + power * (1 - power) / runs))


# --------------------------------------------------------------------------- 2. the dead-end pore of 1982

@dataclass(frozen=True)
class Pore82:
    """Constants of the 1982 paper, p. 245 (m, h, kmol, kg). ``DB`` is not printed: DB = DA assumed."""

    CA: float = 0.017           # kmol/m3 at the pore mouth; no B there
    DA: float = 0.04            # m2/h
    DB: float = 0.04            # m2/h, ASSUMED
    diameter: float = 35e-10    # m
    L: float = 0.2e-7           # m
    sigma: float = 0.6e9        # sites per m of pore
    K: float = 2.0              # equilibrium constant of A = B
    KA: float = 5.0             # m3/kmol
    KB: float = 3.0             # m3/kmol
    Ct: float = 1e-8            # kmol/kg
    kA: float = 0.3e7           # kmol/(kg h)
    kc_A: float = 15.0          # 1/h, coke from A (Eq. 14)
    kc_B: float = 300.0         # 1/h, coke from B (Eq. 15)
    NAv: float = 6.02214076e26  # 1/kmol

    @property
    def sites(self):
        """Mean number of sites in the pore, sigma L."""
        return self.sigma * self.L

    def group(self):
        """L^2 sigma kA KA / (DA s_p Ct NAv), the factor in front of the rate for a = CA/CA(mouth)."""
        s_p = np.pi * self.diameter**2 / 4
        return self.L**2 * self.sigma * self.kA * self.KA / (self.DA * s_p * self.Ct * self.NAv)

    def b(self, a):
        """CB over CA at the mouth; DA CA + DB CB is constant along the pore."""
        return self.DA / self.DB * (1 - a)

    def main(self, a):
        """Main reaction, (a - b/K)/(1 + KA CA + KB CB)."""
        b = self.b(a)
        return (a - b / self.K) / (1 + self.CA * (self.KA * a + self.KB * b))

    def coking(self, a, law):
        """Covering rate of a site in 1/h: coke from 'A', from 'B', or 'even' (rate 1 everywhere)."""
        if law == "even":
            return np.ones_like(a)
        b = self.b(a)
        den = 1 + self.CA * (self.KA * a + self.KB * b)
        return (self.kc_A * self.KA * a if law == "A" else self.kc_B * self.KB * b) * self.CA / den

    def thiele(self):
        """L sqrt(sigma (dr/dC) / (DA s_p)) with the slope of the rate at the mouth."""
        h = 1e-5
        return float(np.sqrt(self.group() * (self.main(1 + h) - self.main(1 - h)) / (2 * h)))

    def at_thiele(self, phi):
        """The same pore with kA changed to give this Thiele modulus."""
        return replace(self, kA=self.kA * (phi / self.thiele())**2)


class OpenLengths:
    """Quasi-steady concentration in the pore for every open length at once (pymrm).

    Solves a'' = group S(z) main(a) with a = 1 at the mouth and no flux at the blockage. The unknown has
    shape (cells, open lengths, 1). The face at the blockage and all faces behind it have diffusivity 0.
    Cells behind the blockage hold a dummy linear rate, which gives a = 0 there and no flux.

    Parameters
    ----------
    p : Pore82
    n : int
        Cells along the pore.
    closed : array of int
        Face index of the blockage for each open length.
    shift : bool
        Defect for the break table: every blockage half a cell too deep.
    zf : array, optional
        Cell faces from 0 to 1; default a uniform grid.
    """

    def __init__(self, p, n, closed, shift=False, zf=None):
        self.p, self.n, closed = p, n, np.asarray(closed)
        self.shape = (n, len(closed), 1)
        zf = np.linspace(0, 1, n + 1) if zf is None else zf
        # mouth z = 0: a = 1; end of the pore z = 1: da/dz = 0 (outward normal along +z)
        bc = ({"a": 0, "b": 1, "d": 1}, {"a": 1, "b": 0, "d": 0})
        grad, grad_bc = construct_grad(self.shape, zf, bc=bc, axis=0)
        div = construct_div(self.shape, zf, nu=0, axis=0)          # nu = 0: straight pore
        face, cell = np.arange(n + 1)[:, None], np.arange(n)[:, None]
        self.open = (cell < closed).astype(float)                  # share of each cell that is open
        D = (face < closed).astype(float)
        if shift:
            self.open += 0.5 * (cell == closed)
            D += (face == closed) * (closed < n)
        Dm = construct_coefficient_matrix(D[:, :, None])
        self.lap, src = div @ (Dm @ grad), div @ (Dm @ grad_bc)
        self.src = np.asarray(src.todense() if hasattr(src, "todense") else src).ravel()
        self.numjac = NumJac(self.shape)
        self.c = None

    def residual(self, c, S=1.0):
        """Residual and Jacobian of the quasi-steady balance."""
        w = (self.open * np.reshape(S, (-1, 1)))[:, :, None]
        dead = self.open[:, :, None] == 0
        g, c = self.p.group(), np.reshape(c, self.shape)
        rate, jac = self.numjac(lambda a: np.where(dead, a, g * w * self.p.main(a)), c)
        return rate.ravel() - self.lap @ c.ravel() - self.src, jac - self.lap

    def solve(self, S=1.0):
        """Concentration a (cells, open lengths); 0 behind the blockage."""
        c0 = np.where(self.open > 0, 0.8, 0.0)[:, :, None] if self.c is None else self.c
        s = newton(lambda c: self.residual(c, S), c0, tol=1e-10, maxfev=40)
        if not s.success:
            raise RuntimeError(s.message)
        self.c = s.x.reshape(self.shape)
        return self.c[:, :, 0]


def slice_table(p, law, cells=16, shift=False, frozen=False, field=None):
    """Covering rate K[m, j] of slice j and uptake A[m] with m open slices (m = 0 to N), from pymrm.

    The pore is cut into N = sigma L equal slices with one site each; a cell face lies on every border.
    ``frozen`` gives every site the covering rate of the pore without blockage (break table).
    ``field`` reuses a solved ``OpenLengths``.
    """
    N = int(round(p.sites))
    s = OpenLengths(p, N * cells, np.arange(1, N + 1) * cells, shift) if field is None else field
    a = s.solve() if s.c is None else s.c[:, :, 0]
    cells = s.n // N

    def mean(q):
        return (q * s.open).reshape(N, cells, N).mean(1)
    K, A = np.zeros((N + 1, N)), np.zeros(N + 1)
    K[1:] = mean(p.coking(a, law)).T * np.tri(N, N)
    A[1:] = mean(p.main(a)).sum(0)
    if frozen:
        K = np.tri(N + 1, N, -1) * K[N]
    return K, A


def slice_field(p, cells=16, shift=False):
    """Solved concentration for all open lengths of the pore cut into slices."""
    N = int(round(p.sites))
    s = OpenLengths(p, N * cells, np.arange(1, N + 1) * cells, shift)
    s.solve()
    return s


def scipy_table(p, laws=("even", "A", "B"), N=12):
    """The same tables by a second route that shares no code: shooting from the blockage with solve_ivp.

    The rates are written out again from the 1982 paper (rate of A on p. 245, Eqs. 14 and 15); ``p``
    supplies constants only. Returns {law: (K, A)}.
    """
    s_p = 3.141592653589793 * p.diameter**2 / 4
    K, A = {law: np.zeros((N + 1, N)) for law in laws}, np.zeros(N + 1)
    scale = p.kA * p.KA / (p.Ct * p.NAv)

    def rhs(_, q):
        ca = q[0]
        cb = p.DA * (p.CA - ca) / p.DB
        den = 1 + p.KA * ca + p.KB * cb
        r = (ca - cb / p.K) / den
        return [q[1], p.L**2 * p.sigma * scale * r / (p.DA * s_p), p.KA * ca / den, p.KB * cb / den, r]

    def run(c, x, t=None):
        s = solve_ivp(rhs, (0, x), [c, 0, 0, 0, 0], method="DOP853", rtol=1e-11, atol=1e-14, t_eval=t)
        if s.status != 0:
            raise RuntimeError(s.message)
        return s.y
    for m in range(1, N + 1):
        x = m / N
        c = brentq(lambda c: run(c, x)[0, -1] - p.CA, p.CA * 0.34, p.CA, xtol=1e-15, rtol=1e-13)
        y = run(c, x, np.linspace(0, x, m + 1))
        for law, q in (("even", np.linspace(0, x, m + 1)), ("A", p.kc_A * y[2]), ("B", p.kc_B * y[3])):
            if law in K:
                K[law][m, :m] = (np.diff(q) * N)[::-1]
        A[m] = y[4, -1]
    return {law: (K[law], A) for law in laws}


class Chain:
    """The exact chain of open lengths: with m open slices, site j < m is covered at rate K[m, j] and
    leaves j open slices."""

    def __init__(self, K, A):
        self.K, self.A, self.N = K, A / A[-1], K.shape[1]
        self.G = np.zeros((self.N + 1, self.N + 1))
        self.G[:, :-1] += K
        self.G[np.diag_indices(self.N + 1)] -= K.sum(1)

    def start(self):
        """Slope and second derivative of activity against coverage for the fresh pore (no differencing)."""
        c = self.K.sum(1) / self.N
        a1, c1 = self.G @ self.A, self.G @ c
        a2, w = self.G @ a1, c[-1]
        return a1[-1] / w, (a2[-1] / w - a1[-1] * c1[-1] / w**2) / w

    def start_averaged(self):
        """The same with the averaged covering rate of the 1982 paper (Eqs. 7 to 9 written for slices)."""
        K, A, k = self.K, self.A, self.K[-1]
        r1 = np.array([k[j + 1:] @ (K[j + 1:-1, j] - k[j]) for j in range(self.N)])
        front = np.cumsum(k) - k
        p2 = -2 * front * k + r1 - k**2
        a1, a2 = k @ (A[:-1] - 1), p2 @ (A[:-1] - 1)
        w, w1 = k.sum() / self.N, (r1 - k * (front + k)).sum() / self.N
        return a1 / w, (a2 / w - a1 * w1 / w**2) / w

    def curve(self, t):
        """Coverage and activity at the times ``t``, from the eigenvectors of the triangular generator."""
        lam, V = np.linalg.eig(self.G)
        lam, V = lam.real, V.real
        ca = V[-1] * np.linalg.solve(V, self.A)
        cc = V[-1] * np.linalg.solve(V, self.K.sum(1) / self.N)
        zero = lam == 0
        E = np.exp(np.outer(t, lam))
        I = np.where(zero, 0.0, np.expm1(np.outer(t, lam)) / np.where(zero, 1.0, lam))
        return I @ cc, E @ ca

    def curve_scipy(self, t):
        """The same by solve_ivp on the open-length probabilities."""
        rate = self.K.sum(1) / self.N
        z0 = np.zeros(self.N + 2)
        z0[self.N] = 1
        s = solve_ivp(lambda _, z: np.r_[z[:-1] @ self.G, z[:-1] @ rate], (0, t[-1]), z0, method="LSODA",
                      t_eval=t, rtol=1e-10, atol=1e-13)
        if s.status != 0:
            raise RuntimeError(s.message)
        return s.y[-1], self.A @ s.y[:-1]

    def curve_averaged(self, t):
        """Coverage and activity with the averaged covering rate (Eqs. 7 to 9 of the 1982 paper, slices)."""
        N, K = self.N, self.K

        def parts(lnS):
            P = np.exp(np.r_[0, np.cumsum(lnS)])        # first j sites uncovered
            p = np.r_[P[:-1] * -np.expm1(lnS), P[-1]]   # j open slices; last entry: no blockage
            r = np.array([p[j + 1:] @ K[j + 1:, j] / max(P[j + 1], 1e-290) for j in range(N)])
            return P, p, r

        def rhs(_, z):
            P, _, r = parts(z[:-1])
            return np.r_[-r, (P[1:] * r).sum() / N]
        s = solve_ivp(rhs, (0, t[-1]), np.zeros(N + 1), method="LSODA", t_eval=t, rtol=1e-10, atol=1e-13)
        if s.status != 0:
            raise RuntimeError(s.message)
        return s.y[-1], np.array([parts(z)[1] @ self.A for z in s.y[:-1].T])

    def times(self, n=1500, decades=12.0):
        """Geometric times from the fresh pore to ``decades`` mean covering times of the slowest site."""
        return np.r_[0, np.geomspace(1e-5 / self.K[-1].sum(), decades / self.K[1, 0], n)]

    def half_gap(self):
        """Half gap of the exact curve to the nearest convex curve."""
        return hull_half_gap(*self.curve(self.times()))


def axis_difference(c1, c2, points=2000):
    """Largest activity difference of two curves (coverage, activity) over their common coverage range."""
    x = np.linspace(0, min(c1[0][-1], c2[0][-1]), points)
    return float(np.abs(np.interp(x, *c1) - np.interp(x, *c2)).max())


class AveragedPore:
    """The 1982 paper as printed: Eqs. 1 and 6 to 13 with random sites and the averaged covering rate.

    The grid is finer at the mouth, faces at (i/n)^1.7: with coke from B the last working sites sit there.
    ``frozen`` gives every site the covering rate of the pore without blockage.
    """

    def __init__(self, p, law, n=48, power=1.7, frozen=False):
        self.p, self.law, self.n, self.frozen = p, law, n, frozen
        zf = np.linspace(0, 1, n + 1)**power
        self.field = OpenLengths(p, n, np.arange(1, n + 1), zf=zf)
        self.z, self.h = 0.5 * (zf[1:] + zf[:-1]), np.diff(zf)

    def state(self, S):
        """Accessibility P, covering rate (Eq. 7) and uptake (Eq. 10) for the field S(z)."""
        p, n = self.p, self.n
        q = p.sites * self.h * (1 - S)
        Pf = np.exp(-np.r_[0, np.cumsum(q)])
        P = Pf[:-1] * np.exp(-q / 2)
        a, is_open = self.field.solve(S), self.field.open > 0
        k = p.coking(a, self.law) * is_open                    # [cell, open to face 1..n]
        first = Pf[:-1] - Pf[1:]                               # chance of the first blockage in cell j
        # blockage in a deeper cell: mean of the profiles open to its two faces
        deeper = np.triu(0.5 * (np.c_[np.zeros(n), k[:, :-1]] + k), 1)
        r = (deeper @ first + np.diag(k) * (P - Pf[1:]) + Pf[-1] * k[:, -1]) / P
        if self.frozen:
            r = k[:, -1]
        A = np.r_[0, (p.main(a) * is_open * (S * self.h)[:, None]).sum(0)]
        return P, r, first @ (0.5 * (A[:-1] + A[1:])) + Pf[-1] * A[-1]

    def run(self, t):
        """March S and the coverage (midpoint rule) through the times ``t``."""
        lnS, w = np.zeros(self.n), np.zeros(self.n)
        out = {k: [] for k in ("local", "coverage", "activity", "sites", "coking")}
        for i, ti in enumerate(t):
            if i:
                dt = ti - t[i - 1]
                S = np.exp(lnS - 0.5 * dt * r)
                P, r, _ = self.state(S)
                lnS, w = lnS - dt * r, w + dt * P * S * r
            S = np.exp(lnS)
            P, r, W = self.state(S)
            for k, v in (("local", w), ("coverage", self.h @ w), ("activity", W),
                         ("sites", self.h @ (P * S)), ("coking", self.h @ (P * S * r))):
                out[k].append(v)
        out = {k: np.array(v) for k, v in out.items()}
        out["fresh"] = out["activity"][0]
        out["activity"] = out["activity"] / out["activity"][0]
        out["coking"] = out["coking"] / out["coking"][0]
        return out

    def start(self, eps=2e-3):
        """Slope and second derivative of activity against coverage for the fresh pore.

        S(t) is expanded to second order; derivatives in time by central differences of width ``eps``
        over the largest covering rate.
        """
        one = np.ones(self.n)
        _, k, W0 = self.state(one)
        e = eps / k.max()
        r1 = (self.state(one - e * k)[1] - self.state(one + e * k)[1]) / (2 * e)
        q = []
        for s in (-1, 1):
            S = one - s * e * k + 0.5 * e**2 * (k**2 - r1)
            P, r, W = self.state(S)
            q.append((W / W0, self.h @ (P * S * r)))
        a1, a2 = (q[1][0] - q[0][0]) / (2 * e), (q[1][0] - 2 + q[0][0]) / e**2
        w, w1 = self.h @ k, (q[1][1] - q[0][1]) / (2 * e)
        return a1 / w, (a2 / w - a1 * w1 / w**2) / w


def random_pores(p, law, t, pores, rng, n=48, frozen=False):
    """Random covering of single pores with sites at random places.

    The covering rate of each site follows from the blockage in its own pore, so nothing is averaged
    over the pores in the covering rate. Eq. 1 is kept, with the site density S(z, t) counted in the
    simulation. ``frozen`` uses the rate of the pore without blockage for every site.
    Returns coverage and uptake of each pore at the times ``t`` (uptake relative to the fresh mean).
    """
    f = OpenLengths(p, n, np.arange(1, n + 1))
    count = rng.poisson(p.sites, pores)
    k = count.max()
    pos = np.sort(np.where(np.arange(k) < count[:, None], rng.uniform(0, 1, (pores, k)), np.inf), 1)
    real = np.isfinite(pos)
    place = np.where(real, pos, 0.0)
    cell = np.minimum((place * n).astype(int), n - 1)
    covered = np.zeros_like(real)
    S, cov, up = np.ones(n), [], []
    for i, ti in enumerate(t):
        first = np.where(covered, pos, np.inf).min(1)
        x = np.minimum(first, 1.0)
        reach = real & (pos <= x[:, None])
        works = reach & (pos < first[:, None])
        n_reach, n_works = (np.bincount(cell[q], minlength=n) for q in (reach, works))
        S = np.where(n_reach > 0, n_works / np.maximum(n_reach, 1), S)
        a = f.solve(S)
        row, col = np.nonzero(works)
        y = place[row, col] * n
        j = np.minimum((x[row] * n).astype(int), n - 1)
        wx = x[row] * n - j
        c = 0.0
        for face, w in ((j, 1 - wx), (j + 1, wx)):         # linear between the two faces around the blockage
            last = np.maximum(face - 1, 0)
            i0 = np.clip((y - 0.5).astype(int), 0, last)
            i1 = np.minimum(i0 + 1, last)
            ci = a[i0, last] + np.clip(y - 0.5 - i0, 0, 1) * (a[i1, last] - a[i0, last])
            ci = np.where(y < 0.5, 1 + 2 * y * (a[0, last] - 1), ci)     # mouth a = 1 to the first centre
            c = c + w * np.where(face == 0, 1.0, ci)
        site = np.zeros_like(pos)
        site[row, col] = p.main(c)
        cov.append(covered.sum(1))
        up.append(site.sum(1))
        if i + 1 < len(t):
            if frozen:
                c = np.interp(y, np.r_[0, np.arange(n) + 0.5], np.r_[1, a[:, -1]])
            hit = np.full_like(pos, np.inf)
            hit[row, col] = rng.exponential(size=len(row)) / np.maximum(p.coking(c, law), 1e-300)
            before = np.hstack([np.full((pores, 1), np.inf), np.minimum.accumulate(hit, 1)[:, :-1]])
            covered |= (hit < t[i + 1] - ti) & (hit < before)
    return np.array(cov) / p.sites, np.array(up) / np.mean(up[0])


def simulated_difference(sim, coverage, activity):
    """Simulated minus given activity at equal coverage, with the standard error at each time."""
    cov, up = sim
    x, y = cov.mean(1), up.mean(1)
    ok = (x < coverage[-1]) & (x > 0)
    s = np.interp(x, coverage, np.gradient(activity, coverage))
    d = y - np.interp(x, coverage, activity)
    se = (up - s[:, None] * cov - y[:, None] * (up[0] - 1)).std(1) / np.sqrt(cov.shape[1])
    return x[ok], d[ok], se[ok]


# --------------------------------------------------------------------------- 3. the studies of the page

SIZES = (50, 75, 100)                                       # coke sizes of Fig. 6 (1979), angstrom
LAWS = ("B", "even", "A")
MARKS = {"A": (0.0366, 0.0848, 0.1649, 0.3372, 0.8711),     # h, table under Fig. 2 (1982)
         "B": (0.0127, 0.0356, 0.0931, 0.4453, 8.420)}


@dataclass(frozen=True)
class Config:
    """Settings of the page and the defects of the break table."""

    pore: Pore82 = Pore82()
    seed: int = 1979
    simulated: int = 200000         # pores per case, part 1
    drop_last: bool = False         # last term of Eqs. 32 and 34 left out
    ends: int = 2                   # open ends of the printed set
    mix: float = 0.0                # share of dead-end pores put into the random sets with two open ends
    strict: bool = False            # D < Dc blocked instead of D <= Dc
    factor: float = 1.0             # sites per pore of Table II
    uniform_sizes: tuple = (10, 51)  # sites per pore, first and last + 1
    few: float = 0.25               # smaller and larger site numbers tried
    many: float = 8.0
    mass_power: float = 0.0         # coke mass per site ~ (pore size)^power added to the random mixtures
    counter_power: float = 3.0      # the same in the counterexample
    counter_rate: float = 4.0       # covering rate of the one-site pores in the second counterexample
    hull_points: int = 1600         # points of the second route to the half gap
    rival_sizes: tuple = SIZES
    rival_ends: int = 1
    rival_scale: float = None       # fixed coke scale of the rival search
    known_scale: tuple = (0.4, 3.0)
    points: int = 16                # measured points
    mix_counter: float = 0.9        # share of dead-end pores in the set of the mixed counterexample
    design_counts: tuple = (6, 8, 2)  # points at the fresh state, the highest bend and the touching point
    design_at: float = 1.0          # the middle point, in units of the coke content of the highest bend
    fit_sd: float = 1.0             # measuring error in the fit test, in units of 0.01 or 0.02
    fit_ends: int = 1               # open ends of the pores fitted
    fit_null: int = 4000            # simulated experiments for the false-alarm limit
    fit_runs: int = 2000            # simulated experiments for the power
    known_sd: float = 0.5           # error with known pores, in units of the difference between the curves
    later: float = 10.0             # time for the last curve of Fig. 2b, h
    db_factors: tuple = (0.5, 2.0)  # D_B over D_A compared with Fig. 2b
    delay: float = 0.01
    inert: float = 0.05             # coke on inert places, in units of the coke on all sites
    inert_rate: float = 100.0       # its rate over the covering rate of a site
    cells: int = 8                  # cells per slice
    ladder: tuple = (4, 8, 16, 32)
    companion: tuple = (32, 64, 128)
    shift: bool = False             # blockage half a cell too deep, pymrm route only
    phi: float = None               # Thiele modulus in place of the printed constants
    phi_safe: float = 0.9           # Thiele modulus of the reuse advice
    averaged: bool = False          # averaged covering rate where the exact chain belongs
    frozen: bool = False            # covering rate independent of the blockage
    even_law: str = "even"
    figure_cells: int = 48
    figure_steps: int = 160
    swap: bool = False              # coke from A and from B exchanged in the figures
    random: int = 20000             # simulated pores, part 2
    steps: int = 60

    def pore82(self):
        """The pore of 1982, at ``phi`` when that is given."""
        return self.pore if self.phi is None else self.pore.at_thiele(self.phi)


def study_simulation(cfg, D):
    """The closed sums of one pore against a random simulation."""
    R, rng = {}, np.random.default_rng(cfg.seed)
    u = np.array([0.05, 0.1, 0.2, 0.5, 1.0, 2.0])
    z, se, rows = [], [], []
    for N in (3, 10, 31):
        for e in (1, 2):
            sim = simulate(N, u, e, cfg.simulated, rng)
            a, _, o = pore(N, u, e, cfg.drop_last)
            for v, w in zip(sim, (a, o)):
                s = v.std(1) / np.sqrt(cfg.simulated)
                z.append((v.mean(1) - w) / s)
                se.append(s)
            rows.append((N, e, u, sim[0].mean(1), sim[1].mean(1)))
    R["sim_z"], R["sim_se"], R["sim_means"] = np.abs(z).max(), np.max(se), np.size(z)
    R["_sim"] = rows
    return R


def study_rules(cfg, D):
    """Random sets of pores: the two rules at the start, and counterexamples."""
    R, rng = {}, np.random.default_rng(cfg.seed)
    # random mixtures of dead-end pores: 1 to 6 classes, 1 to 60 sites, one covering rate and one coke mass
    rise, two = [], []
    for _ in range(2000):
        k = rng.integers(1, 7)
        n, w = rng.integers(1, 61, k), rng.dirichlet(np.ones(k))
        rise.append(slope_rise(n, w, np.ones(k), (n / n.mean())**cfg.mass_power, U[::16])[0])
        two.append(PoreSet(tuple(n), tuple(w), 0.0).start(2, cfg.mix)[1])
    R["one_way_rise"], R["two_way_start"] = min(rise), max(two)
    c = (8.0, 31.0)
    step, s = slope_rise((8, 31), (0.825, 0.175), (1, 1), (1, (c[1] / c[0])**cfg.counter_power))
    R["counter_start"], R["counter_steepest"], R["counter_step"] = s[0], s.min(), step
    step, s = slope_rise((3, 1), (0.67, 0.33), (1, cfg.counter_rate), (1, 1))
    R["rate_start"], R["rate_steepest"] = s[0], s.min()
    R["mixed_start"] = uniform(3).start(2, cfg.mix_counter)[1]
    R["delay_gap"] = _delay(10, cfg.delay)
    # coke that first covers inert places: content inert (1 - exp(-inert_rate u)) on top of the covered sites
    a, _, o = pore(10, U, 1)
    R["inert_gap"] = hull_half_gap(o - cfg.inert * np.expm1(-cfg.inert_rate * U), a)
    return R


def study_sets(cfg, D):
    """The printed pore set: size of the concave start, known pores, empirical laws and the drawn curves."""
    R, best = {}, {}
    sizes = D["table2"]["diameter_A"].astype(int).tolist()
    known = [printed_set(D["table2"], d, cfg.strict, cfg.factor) for d in sizes]
    for Dc in SIZES:
        q = printed_set(D["table2"], Dc, cfg.strict, cfg.factor)
        o, a = set_axis_curve(q, cfg.ends)
        R[f"start_two_{Dc}"], R[f"start_one_{Dc}"] = q.start(cfg.ends)[1], q.start(1)[1]
        R[f"half_gap_{Dc}"] = q.half_gap(cfg.ends)
        u = np.r_[0, np.geomspace(1e-5, 45, cfg.hull_points)]
        ah, _, oh = q.curve(u, cfg.ends)
        R[f"hull_{Dc}"] = hull_half_gap(oh, ah)
        R[f"strict_{Dc}"] = printed_set(D["table2"], Dc, True, cfg.factor).half_gap()
        R[f"few_{Dc}"] = printed_set(D["table2"], Dc, factor=cfg.few).half_gap()
        R[f"many_{Dc}"] = printed_set(D["table2"], Dc, factor=cfg.many).half_gap()
        R[f"flip_{Dc}"] = one_root(lambda f: q.start(2, f)[1], 0.0, 1.0)
        for e in (1, 2):
            R[f"power_design_{Dc}_{e}"] = design_power(q, e / 100, cfg.design_counts, cfg.design_at)
        lo, hi = cfg.known_scale
        R[f"known_{Dc}"], best[Dc] = min((one_against_two(k, q, lo, hi, 4001)[1], d)
                                         for d, k in zip(sizes, known))
        R[f"same_size_{Dc}"] = one_against_two(q, q, lo, hi)[1]
        for e in (1, 2):
            oe, ae = set_axis_curve(q, e)
            x = np.linspace(0, 1.3 * oe[-1], 4001)
            t = on_axis(oe, ae, x)
            R[f"square_{e}_{Dc}"] = best_scale(lambda k: np.maximum(1 - x / k, 0)**2, t, 0.3 * oe[-1], 3 * oe[-1])[1]
            R[f"exp_{e}_{Dc}"] = best_scale(lambda k: np.exp(-x / k), t, 0.05, 3.0)[1]
    R["hull_route"] = max(abs(R[f"hull_{d}"] - R[f"half_gap_{d}"]) for d in SIZES)
    x = {}
    for N in range(*cfg.uniform_sizes):
        o, a = set_axis_curve(uniform(N), 1)
        g = np.linspace(0, 1.3 * o[-1], 2001)
        x[N] = best_scale(lambda k: np.maximum(1 - g / k, 0)**2, on_axis(o, a, g), 0.3 * o[-1], 3 * o[-1])[1]
    R["square_uniform"] = max(x.values())
    drawn = []
    for r in D["drawn"].itertuples():
        q, e = (uniform(int(r.curve)), 1) if r.figure == 5 else (printed_set(D["table2"], r.curve, cfg.strict), 2)
        o, a = set_axis_curve(q, e)
        drawn.append(abs(np.interp(-r.activity, -a, o) - r.coverage_drawn))
    R["drawn_max"], R["drawn_points"] = max(drawn), len(drawn)
    for strict, nm in ((cfg.strict, "dumez"), (not cfg.strict, "dumez_other")):
        d = []
        for r in D["dumez"].itertuples():
            o, a = set_axis_curve(printed_set(D["table2"], r.coke_size_A, strict), 2)
            d.append(abs(np.interp(-r.activity, -a, o) - r.coverage))
        R[nm] = max(d)
    R["_known"] = best
    return R


def study_rivals(cfg, D):
    """Dead-end pores that imitate the printed set with two open ends, and what 16 points can reject."""
    R, keep, gap = {}, {}, {}
    for Dc in cfg.rival_sizes:
        q = printed_set(D["table2"], Dc, cfg.strict, cfg.factor)
        o, a = set_axis_curve(q, cfg.ends)
        gap[Dc] = q.half_gap(cfg.ends)
        s = RivalSearch(o, a, ends=cfg.rival_ends, scale=cfg.rival_scale)
        d1, w, scale = s.linear_steps()
        d2 = s.pairs()
        R[f"rival_{Dc}"], R[f"rival_pairs_{Dc}"] = d1, d2[0]
        x = np.linspace(0, 0.95 * o[-1], cfg.points)
        y = np.interp(x, o, a)
        near, ro, ra = nearest_convex(x, y), scale * (s.O @ w), s.A @ w
        near_dead = min(np.linalg.norm(y - on_axis(ro, ra, x)), s.pairs(at=x)[0])
        for sd in (1, 2):
            R[f"power_convex_{Dc}_{sd}"] = best_power(y - near, sd / 100)
            R[f"power_envelope_{Dc}_{sd}"] = best_power(y - np.interp(x, o, lower_hull(o, a)), sd / 100)
            R[f"power_rival_{Dc}_{sd}"] = best_power(near_dead, sd / 100)
        keep[Dc] = dict(curve=(o, a), rival=(ro, ra), scale=scale,
                        mix={s.SIZES[j]: float(v) for j, v in enumerate(w) if v > 2e-3}, pair=d2)
    R["rival_route"] = max(abs(R[f"rival_{d}"] - R[f"rival_pairs_{d}"]) for d in cfg.rival_sizes)
    R["rival_margin"] = min(min(R[f"rival_{d}"], R[f"rival_pairs_{d}"]) - gap[d] for d in cfg.rival_sizes)
    R["_sets"] = keep
    return R


def _known(D, q, cfg):
    """Smallest difference to a two-ended set ``q`` from the same pores as dead ends, coke size and scale free."""
    lo, hi = cfg.known_scale
    sizes = D["table2"]["diameter_A"].astype(int).tolist()
    sets = [printed_set(D["table2"], d, cfg.strict, cfg.factor) for d in sizes]
    return min(one_against_two(k, q, lo, hi, 4001)[1] for k in sets), sets


def _measured(D, Dc, cfg):
    """The 16 noise-free points of the printed set with two open ends."""
    q = printed_set(D["table2"], Dc, cfg.strict, cfg.factor)
    o, a = set_axis_curve(q, 2)
    x = np.linspace(0, 0.95 * o[-1], cfg.points)
    return q, x, np.interp(x, o, a)


def study_fit(cfg, D):
    """Dead-end pores of free sizes and a free coke scale fitted to simulated data of the printed set."""
    R = {}
    for Dc in SIZES:
        _, x, y = _measured(D, Dc, cfg)
        library = pair_library(x, cfg.fit_ends)
        for e in (1, 2):
            rng = np.random.default_rng([cfg.seed, Dc, e])
            p, se = fit_power(y, library, cfg.fit_sd * e / 100, rng, cfg.fit_null, cfg.fit_runs)
            R[f"power_fit_{Dc}_{e}"], R[f"se_fit_{Dc}_{e}"] = p, se
    R["fit_se"] = max(R[f"se_fit_{d}_{e}"] for d in SIZES for e in (1, 2))
    return R


def study_fit_known(cfg, D):
    """The same test with the pore sizes known: coke size and scale free, and the coke size known as well."""
    R = {}
    for Dc in SIZES:
        q, x, y = _measured(D, Dc, cfg)
        gap, sets = _known(D, q, cfg)
        for name, library, sd in (("known", set_library(x, sets, cfg.fit_ends), cfg.known_sd * gap),
                                  ("same", set_library(x, [q], cfg.fit_ends), 0.02)):
            rng = np.random.default_rng([cfg.seed, Dc, len(library)])
            R[f"power_{name}_{Dc}"], R[f"se_{name}_{Dc}"] = fit_power(y, library, sd, rng, cfg.fit_null,
                                                                    cfg.fit_runs)
    return R


def study_figure_misses(cfg, D):
    """Fig. 2b: the last curve at the time ``cfg.later``, and the first four curves with another D_B."""
    p, R, later = cfg.pore82(), {}, cfg.later
    g = D["fig2"][D["fig2"].panel == "b"]

    def run(pore_, times):
        o = AveragedPore(pore_, "B", cfg.figure_cells)
        t = np.unique(np.r_[0, np.geomspace(1e-4, times[-1], cfg.figure_steps), times])
        return t, o.z, o.run(t)["local"]

    t, z, local = run(p, MARKS["B"][:4] + (later,))
    c = g[g.curve == 5]
    y = local[int(np.argmin(abs(t - later)))]
    slope = np.interp(c.z_over_L, z, np.gradient(y, z))
    R["fig2b_later"] = float((np.abs(np.interp(c.z_over_L, z, y) - c.coverage) / np.sqrt(1 + slope**2)).max())
    worst = []
    for f in cfg.db_factors:
        t, z, local = run(replace(p, DB=f * p.DA), MARKS["B"][:4])
        worst.append(max(float(np.abs(np.interp(q.z_over_L, z, local[int(np.argmin(abs(t - MARKS["B"][k - 1])))])
                                      - q.coverage).max()) for k, q in g[g.curve < 5].groupby("curve")))
    R["fig2b_DB_miss"] = min(worst)
    return R


def _vertical_misses(D, z, t, r):
    """Panel b of Figs. 2 and 3: the misses in coverage (Fig. 2) and in coking rate, drawn above calculated."""
    q = D["fig2"][D["fig2"].panel == "b"]
    drawn = [np.abs(np.interp(g.z_over_L, z, r["local"][int(np.argmin(abs(t - MARKS["B"][c - 1])))]) - g.coverage).max()
             for c, g in q.groupby("curve")]
    c3 = D["fig3"][(D["fig3"].panel == "b") & (D["fig3"].curve == "coking")]
    return {"fig2b_vertical": float(max(drawn)),
            "fig3b_vertical": float((c3.activity - np.interp(c3.coverage, r["coverage"], r["coking"])).max())}


def study_figures(cfg, D):
    """The averaged equations of the 1982 paper against its Figs. 2 and 3 (digitised)."""
    R, keep, p = {}, {}, cfg.pore82()
    outside = []
    for law, panel in (("A", "a"), ("B", "b")):
        t = np.unique(np.r_[0, np.geomspace(1e-4, MARKS[law][-1], cfg.figure_steps), MARKS[law]])
        o = AveragedPore(p, {"A": "B", "B": "A"}[law] if cfg.swap else law, cfg.figure_cells)
        r = o.run(t)
        # distance between a digitised point and the curve, measured across the curve
        d2, d3 = {}, {}
        for c, g in D["fig2"][D["fig2"].panel == panel].groupby("curve"):
            y = r["local"][int(np.argmin(abs(t - MARKS[law][c - 1])))]
            slope = np.interp(g.z_over_L, o.z, np.gradient(y, o.z))
            d2[c] = np.abs(np.interp(g.z_over_L, o.z, y) - g.coverage) / np.sqrt(1 + slope**2)
        for c, g in D["fig3"][D["fig3"].panel == panel].groupby("curve"):
            slope = np.interp(g.coverage, r["coverage"], np.gradient(r[c], r["coverage"]))
            d3[c] = np.abs(np.interp(g.coverage, r["coverage"], r[c]) - g.activity) / np.sqrt(1 + slope**2)
        R[f"fig2{panel}"], R[f"fig3{panel}"] = (float(max(v.max() for v in d.values())) for d in (d2, d3))
        outside.append(sum(int((v > 0.006).sum()) for v in d2.values()))
        if law == "B":
            R.update(_vertical_misses(D, o.z, t, r))
        keep[law] = dict(t=t, z=o.z, run=r, d2={c: float(v.max()) for c, v in d2.items()},
                         d3={c: float(v.max()) for c, v in d3.items()}, marks=MARKS[law])
        if law == "A":
            R["effectiveness"] = r["fresh"] / float(o.p.main(1.0))
        R[f"end_coverage_{panel}"] = r["coverage"][-1]
        R[f"end_activity_{panel}"] = r["activity"][-1]
    R["fig2b_first4"] = max(v for c, v in keep["B"]["d2"].items() if c < 5)
    R["fig2b_outside"] = outside[1]
    R["fig2b_points"] = int((D["fig2"].panel == "b").sum())
    R["figures_passed"] = sum(R[k] <= 0.006 for k in ("fig2a", "fig2b", "fig3a", "fig3b"))
    R["figures_margin"] = min(abs(R[k] - 0.006) for k in ("fig2a", "fig2b", "fig3a", "fig3b"))
    R["thiele"] = p.thiele()
    R["_figures"] = keep
    return R


def study_figure_grid(cfg, D):
    """Fig. 2b, last curve: change of the calculated coverage at the digitised points on a finer grid."""
    p, t_end, y = cfg.pore82(), MARKS["B"][-1], []
    g = D["fig2"][(D["fig2"].panel == "b") & (D["fig2"].curve == 5)]
    for n, steps in ((cfg.figure_cells, cfg.figure_steps), (96, 320)):
        o = AveragedPore(p, "B", n)
        w = o.run(np.r_[0, np.geomspace(1e-4, t_end, steps)])["local"][-1]
        y.append(np.interp(g.z_over_L, o.z, w))
    return {"fig2b_grid": float(np.abs(y[0] - y[1]).max())}


def _chains(p, cfg, cells=None, laws=LAWS):
    f = slice_field(p, cfg.cells if cells is None else cells, cfg.shift)
    return {q: Chain(*slice_table(p, cfg.even_law if q == "even" else q, field=f, frozen=cfg.frozen)) for q in laws}


def study_chain(cfg, D):
    """The exact chain for the pore of 1982: start of the curve, its bend, and the SciPy route."""
    R, p = {}, cfg.pore82()
    ref = {q: Chain(*v) for q, v in scipy_table(p).items()}
    keep = {}
    for q, c in _chains(p, cfg, 16).items():
        t = c.times()
        exact, averaged = c.curve(t), c.curve_averaged(t)
        R[f"start_{q}"] = (c.start_averaged() if cfg.averaged else c.start())[1]
        R[f"start_averaged_{q}"] = c.start_averaged()[1]
        R[f"route_{q}"] = axis_difference(exact, ref[q].curve_scipy(t))
        R[f"averaging_{q}"] = axis_difference(exact, averaged)
        keep[q] = dict(exact=exact, averaged=averaged, K=c.K)
    K = keep["B"]["K"]
    R["first_slice_ratio"] = K[-1, 0] / K[1, 0]
    R["sign_B"], R["sign_even"], R["sign_A"] = R["start_B"], R["start_even"], R["start_A"]
    R["_chain"] = keep
    return R


def study_thiele(cfg, D):
    """Thiele modulus at which the start is straight, and the size of the bend against the modulus."""
    R, p = {}, cfg.pore
    chains = {}

    def chain(phi):
        if phi not in chains:
            chains[phi] = _chains(p.at_thiele(phi), cfg)
        return chains[phi]

    def zero(q, averaged=False):
        return one_root(lambda x: (chain(x)[q].start_averaged() if averaged else chain(x)[q].start())[1],
                        0.8, 4.0, n_scan=10, xtol=1e-9)
    for q in LAWS:
        R[f"straight_{q}"] = zero(q, cfg.averaged)
    R["straight_averaged_B"] = zero("B", True)
    x = R["straight_B"]
    R["straight_scipy_gap"] = abs(one_root(
        lambda v: Chain(*scipy_table(p.at_thiele(v), ("B",))["B"]).start()[1], 1.0, 1.6, n_scan=3,
        xtol=1e-7) - x)
    grid = np.linspace(1.0, 3.5, 26)
    gaps = {q: np.array([chain(v)[q].half_gap() for v in grid]) for q in LAWS}
    R["gap_B_printed"] = chain(p.thiele())["B"].half_gap()
    for q in LAWS:
        R[f"gap_{q}_30"] = chain(3.0)[q].half_gap()
    for Dc in SIZES:
        g = printed_set(D["table2"], Dc).half_gap()
        R[f"equal_{Dc}"] = one_root(lambda v: chain(v)["B"].half_gap() - g, 1.3, 3.5, n_scan=8, xtol=1e-7)
    for f, nm in ((0.5, "slow"), (2.0, "fast")):
        q = replace(p, DB=f * p.DA)
        R[f"straight_B_{nm}"] = one_root(lambda v: _chains(q.at_thiele(v), cfg, laws=("B",))["B"].start()[1],
                                         0.8, 4.0, n_scan=8, xtol=1e-7)
    R["straight_averaged_random"] = one_root(lambda v: AveragedPore(p.at_thiele(v), "B").start()[1], 1.0, 3.0,
                                             n_scan=4, xtol=1e-6)
    R["_gaps"] = dict(phi=grid, **gaps)
    return R


def study_safe(cfg, D):
    """Reuse advice: the start of dead-end pores at one Thiele modulus, first order, 2 to 200 sites."""
    v = [_tanh_chain(N, cfg.phi_safe, q).start()[1] for N in tuple(range(2, 41)) + (60, 100, 200) for q in LAWS]
    return {"safe_start": float(min(v)), "safe_cases": len(v)}


def study_averaging(cfg, D):
    """The averaged equations of the paper against a random simulation, sites at random places."""
    R, p, keep = {}, cfg.pore82(), {}
    for q, end in (("B", MARKS["B"][-1]), ("A", MARKS["A"][-1])):
        t = np.r_[0, np.geomspace(1e-4, end, cfg.steps)]
        r = AveragedPore(p, q, frozen=cfg.frozen).run(t)
        sim = random_pores(p, q, t, cfg.random, np.random.default_rng(1982), n=32, frozen=cfg.frozen)
        x, d, se = simulated_difference(sim, r["coverage"], r["activity"])
        i = int(np.argmax(np.abs(d)))
        R[f"random_{q}"], R[f"random_{q}_errors"], R[f"random_{q}_se"] = abs(d[i]), abs(d[i]) / se[i], se[i]
        keep[q] = dict(x=x, d=d, se=se, coverage=r["coverage"], activity=r["activity"])
    R["_random"] = keep
    return R


def study_orders(cfg, D):
    """Grid refinement of the start second derivative, and of the uptake down to small errors."""
    R, p, table = {}, cfg.pore82(), []
    ref = {q: Chain(*v) for q, v in scipy_table(p).items()}
    both = {q: [] for q in LAWS}
    for c in cfg.ladder:
        for q, k in _chains(p, cfg, c).items():
            both[q].append(k.start()[1])
    exact, own = [], []
    for q in LAWS:
        v = np.array(both[q])
        e, d = np.abs(v - ref[q].start()[1]), np.abs(np.diff(v))
        exact.append(np.log2(e[:-1] / e[1:]))
        own.append(np.log2(d[:-1] / d[1:]))
        limit = v[-1] + (v[-1] - v[-2]) / 3
        table.append((q, v, e, exact[-1], own[-1], abs(limit / ref[q].start()[1] - 1)))
    R["order_low"], R["order_high"] = np.min(exact), np.max(exact)
    R["own_low"], R["own_high"] = np.min(own), np.max(own)
    R["limit_gap"] = max(t[-1] for t in table)
    A = scipy_table(p, ("even",))["even"][1]
    unit = p.CA / p.sites                                    # the two routes use different units for A
    e = np.array([abs(slice_table(p, "even", c, cfg.shift)[1][6] * unit / A[6] - 1) for c in cfg.companion])
    o = np.log2(e[:-1] / e[1:])
    R["companion_low"], R["companion_high"] = o.min(), o.max()
    R["_orders"] = dict(table=table, companion=e, companion_orders=o)
    return R


STUDIES = dict(simulation=study_simulation, rules=study_rules, sets=study_sets, rivals=study_rivals,
               figures=study_figures, figure_grid=study_figure_grid, chain=study_chain, thiele=study_thiele, safe=study_safe,
               averaging=study_averaging, orders=study_orders, fit=study_fit, fit_known=study_fit_known,
               figure_misses=study_figure_misses)


def run(cfg, only, D):
    """Results of the named studies for one configuration."""
    R = {}
    for k in only:
        R.update(STUDIES[k](cfg, D))
    return R


# --------------------------------------------------------------------------- 4. rows of the check table

def _tanh_chain(N, phi, law, flux=None):
    """Chain of a pore with first-order main reaction (closed forms); ``flux`` replaces tanh."""
    m, h = np.arange(N + 1), phi / N
    A = np.tanh(m * h) / phi if flux is None else np.array([0.0] + [flux(i * h) for i in m[1:]]) / phi
    K = np.tri(N + 1, N, -1)
    if law != "even":
        c = np.zeros((N + 1, N))
        for i in m[1:]:
            j = np.arange(i)
            c[i, :i] = (np.sinh(h * (i - j)) - np.sinh(h * (i - j - 1))) / (h * np.cosh(h * i))
        K = c if law == "A" else K * (1 - c)
    return Chain(K, A)


def _two_exits(N, phi):
    """Even coking, first order, two open ends: activity of the fresh pore and of the two parts left."""
    A = np.tanh(phi * np.arange(N + 1) / N) / phi
    n = np.arange(1, N + 1)
    fresh = 2 * np.tanh(phi / 2) / phi
    part = _tanh_chain(N, phi, "even").G @ A            # derivative of a part with one exit
    left = (A[n - 1] + A[N - n]) / fresh
    a1 = (left - 1).sum()
    a2 = ((part[n - 1] + part[N - n]) / fresh - a1).sum()
    c1 = ((n - 1 + N - n) / N - 1).sum()                # derivative of the covering rate
    return a1, a2 - a1 * c1


_GX, _GW = np.polynomial.legendre.leggauss(60)


def _flux(X, law):
    """Uptake of an open length X (in units of the reaction length) for the rates c^2 and 2c/(1+c)."""
    def G(e, d):                                        # mean of the rate between e and e + d
        if law == "n2":
            return ((e + d)**2 + (e + d) * e + e * e) / 3
        return 2 * (1 - np.log1p(d / (1 + e)) / d)

    def length(e):
        s = 0.5 * np.sqrt(1 - e) * (_GX + 1)
        return 0.5 * np.sqrt(1 - e) * _GW @ (2 / np.sqrt(2 * G(e, s * s)))
    e = brentq(lambda e: length(e) - X, 0.02, 1 - 1e-9, xtol=1e-15, rtol=1e-14)
    return np.sqrt(2 * G(e, 1 - e) * (1 - e))


def _delay(N, delay):
    """Half gap of a dead-end pore whose covered sites block only after ``delay`` (reduced time)."""
    n = np.arange(1, N + 1)

    def curve(u):
        v = u - delay                                   # activity and coverage for u >= delay
        q = np.exp(-delay)
        return q * np.exp(-n * v).mean(), 1 - q + q * (-np.expm1(-n * v) / n).mean(), n @ np.exp(-n * v)

    def f(u):
        a, o, d = curve(u)
        return -np.exp(-delay) * d / N / a - (a - 1) / o
    ut = one_root(f, 1.0001 * delay, 3.0, log=True)
    a, o, _ = curve(ut)
    a0, o0, _ = curve(delay)
    return (a0 - 1 - (a - 1) / o * o0) / 2


def _phi_error(N, ends, target=0.05):
    """Thiele modulus at which the activity without gradients is wrong by ``target`` at the worst time."""
    def worst(phi):
        A = np.tanh(phi * np.arange(N + 1) / N) / phi

        def err(u):
            P, S = np.exp(-u * np.arange(N + 1)), -np.expm1(-u)
            one = lambda A, m: (P[:m] * S) @ A[:m] + P[m] * A[m]
            if ends == 1:
                return one(A, N) / A[-1] - pore(N, u, 1)[0][0]
            fresh = 2 * np.tanh(phi / 2) / phi
            # each exit sees the first covered site from its side; the unblocked pore works from both ends
            return (2 * (P[:N] * S) @ A[:N] + P[N] * fresh) / fresh - pore(N, u, 2)[0][0]
        g = np.geomspace(0.01, 6, 80)
        i = int(np.argmax([err(u) for u in g]))
        q = minimize_scalar(lambda u: -err(u), bounds=(g[max(i - 1, 0)], g[min(i + 1, 79)]), method="bounded",
                            options=dict(xatol=1e-10))
        return -q.fun
    return one_root(lambda p: worst(p) - target, 0.3, 5.0, n_scan=12, xtol=1e-11)


def network_rows(table1):
    """Coverage of dead networks (types 1, 3 and 4 of the 1979 paper); not used by the page's results."""
    out = {"type1_r5_coverage_end": 2 / 15}
    y = -np.expm1(-0.1054)
    out["type1_r5_activity_u0.1054"] = (1 - y) * (1 - 25 * y**2)                 # Eq. 55
    for r in (0.5, 1, 2, 5, 10):                                                 # Eq. 73 at S = 0
        out[f"type4_r{r}_coverage_end"] = 0.8 / r * (2 * np.log1p(r) + 1 / (1 + r) - 1) + 0.2
    D, length = table1["diameter_A"].to_numpy(float), table1["total_length_m_g"].to_numpy(float)
    g = length / length.sum()
    rho = 2 * D / (g @ D)
    for Dc in (50, 75, 100):                                                     # Eqs. 49, 65 to 68
        b = D <= Dc

        def mean_pass(y):
            return (g[b] / (1 + rho[b] * y)).sum() + g[~b].sum()

        def ratio(y):
            q, m = 1 / (1 + rho[b] * y), mean_pass(y)
            P = max((2 * m - 1) / m**2, 0.0)
            return P * ((g[b] * rho[b] * (2 * q - P * q**2)).sum() + (g[~b] * rho[~b]).sum() * (2 - P)) / 2
        end = brentq(lambda y: mean_pass(y) - 0.5, 0, 1, xtol=1e-15) if mean_pass(1.0) < 0.5 else 1.0
        out[f"type3_{Dc}_coverage_end"] = quad(ratio, 0, end, epsabs=1e-13, epsrel=1e-12, limit=200)[0]
    return out


def set_axis_curve(s, ends):
    """(coverage, activity) of a pore set at the sampled reduced times."""
    a, _, o = s.curve(U, ends)
    return o, a


def collapse(sets, ends):
    """Activity spread of the curves for 50, 75 and 100 angstrom against Dc^p times coverage."""
    C = {Dc: set_axis_curve(s, ends) for Dc, s in sets.items()}

    def gap(p):
        x = np.linspace(0, max((Dc / 50)**p * o[-1] for Dc, (o, _) in C.items()), 12001)
        return float(np.ptp([on_axis((Dc / 50)**p * o, a, x) for Dc, (o, a) in C.items()], axis=0).max())
    g = np.linspace(0.3, 1.8, 61)
    i = int(np.argmin([gap(x) for x in g]))
    q = minimize_scalar(gap, bounds=(g[i - 1], g[i + 1]), method="bounded", options=dict(xatol=1e-9))
    return gap(1.4), float(q.x), float(q.fun)


def one_against_two(s1, s2, lo=0.8, hi=3.0, points=12001):
    """Two-ended set ``s2`` against the one-ended set ``s1``: (scale, difference, difference at scale 1)."""
    o2, a2 = set_axis_curve(s2, 2)
    o1, a1 = set_axis_curve(s1, 1)
    x = np.linspace(0, 1.2, points)
    t = on_axis(o2, a2, x)
    scale, d = best_scale(lambda s: on_axis(o1 * s, a1, x), t, lo, hi)
    return scale, d, float(np.abs(on_axis(o1, a1, x) - t).max())


def check_rows(table1, table2):
    """Every row of ``data/check_values.csv`` from the functions of this module."""
    R, ten = {}, uniform(10)
    sets = {Dc: printed_set(table2, Dc) for Dc in (50, 75, 100)}
    for e, nm in ((1, "one"), (2, "two")):
        a, _, o = ten.curve(0.5, e)
        s, k = ten.start(e)
        x = one_root(lambda u: float(ten.curve(u, e)[2][0]) - 0.2, 1e-6, 5)
        R.update({f"N10_{nm}_activity_u0.5": a[0], f"N10_{nm}_coverage_u0.5": o[0], f"N10_{nm}_start_slope": s,
                  f"N10_{nm}_start_curvature": k, f"N10_{nm}_coverage_end": ten.end(e),
                  f"N10_{nm}_activity_at_coverage_0.2": ten.curve(x, e)[0][0]})
        for Dc, q in sets.items():
            x = one_root(lambda u: float(q.curve(u, e)[0][0]) - 0.5, 1e-4, 3)
            R.update({f"set{Dc}_{nm}_coverage_end": q.end(e), f"set{Dc}_{nm}_start_curvature": q.start(e)[1],
                      f"set{Dc}_{nm}_coverage_at_activity_0.5": q.curve(x, e)[2][0]})
        R.update(zip((f"collapse_{nm}_gap_exponent_1.4", f"collapse_{nm}_best_exponent",
                      f"collapse_{nm}_best_gap"), collapse(sets, e)))
    for Dc, q in sets.items():
        R[f"set{Dc}_one_exit_fraction_at_flip"] = one_root(lambda f: q.start(2, f)[1], 0.0, 1.0)
        R[f"set{Dc}_two_half_gap"] = q.half_gap()
        _, R[f"set{Dc}_one_against_two_gap_free_scale"], R[f"set{Dc}_one_against_two_gap_same_scale"] = (
            one_against_two(q, q))
    # f = 1/10-site pores: the sign of the mixture's start changes once between two and one open ends
    R["N10_one_exit_fraction_at_flip"] = one_root(lambda f: ten.start(2, f)[1], 0.01, 1.0)
    R.update(network_rows(table1))

    def zero(law, N, lo=0.5, hi=3.0, flux=None):
        fx = None if flux is None else (lambda X: _flux(X, flux))
        return one_root(lambda p: _tanh_chain(N, p, law, fx).start()[1], lo, hi, n_scan=10, xtol=1e-13)
    for N in (3, 10, 31, 200):
        R[f"phistar_n1_even_N{N}"] = zero("even", N)
    for N in (3, 10, 31):
        R[f"phistar_n1_cokeB_N{N}"] = zero("B", N)
    R["phistar_n1_cokeA_N3"] = zero("A", 3)
    R["phistar_n1_even_two_exits_N10"] = one_root(lambda p: _two_exits(10, p)[1], 1.5, 5, n_scan=10)
    for ph in (1, 2):
        R[f"N10_one_start_curvature_phi{ph}"] = _tanh_chain(10, float(ph), "even").start()[1]
    R["N10_one_phi_error_0.05"], R["N10_two_phi_error_0.05"] = _phi_error(10, 1), _phi_error(10, 2)
    for law in ("n2", "LH1"):
        for N in (3, 10):
            R[f"phistar_{law}_even_N{N}"] = zero("even", N, 0.9, 2.4, flux=law)
    R["N10_one_delay0.01_half_gap"] = _delay(10, 0.01)
    return R

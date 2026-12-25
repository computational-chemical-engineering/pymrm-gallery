"""Random chain breaking with evaporation of short pieces: closed forms, chain-length balances and studies (C2.27).

A chain of ``i`` carbon atoms has ``i - 1`` bonds and every bond breaks with the same rate constant ``k``
(Westerhout et al. 1997, Eq. 3, one bond type). A piece shorter than ``L`` atoms evaporates at once
(``L = L_c + 1``). Dimensionless groups: ``y = (L - 1) k t`` for a batch, ``Y = (L - 1) k tau`` with ``tau`` the
melt turnover time (melt held over melt outflow) of a tank, and ``theta = (L - 1) k M / F`` for the melt holdup ``M`` per
feed rate ``F``.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from numpy.polynomial import Polynomial
from scipy.integrate import quad, simpson
from scipy.interpolate import PchipInterpolator

from pymrm import NumJac, newton
from pymrm.checks import check_jacobian, find_roots, observed_orders

RG = 8.314          # J/(mol K), Symbols, p. 1963
T0C = 273.0         # K, CHOSEN: 430 C is 703 K, the temperature of the k column of Tables 4 and 5
LC = 28             # carbon atoms of the largest piece that evaporates, Table 6 (430 C)


@dataclass(frozen=True)
class Config:
    """One configuration of the page; the break table changes one field at a time."""

    T: float = 703.0                 # K
    L: int = 29                      # shortest chain that stays in the melt
    L_scan: tuple = (2, 10, 29, 400)
    target: float = 0.95             # conversion asked for
    window: tuple = (0.7, 0.9)       # conversions that fix the first-order constant
    feed_rel: float = np.inf         # number-average length of the feed divided by L
    held: str = "melt"               # what an undersized tank keeps: "melt" (M/F) or "tau"
    N: int = 2000                    # feed chain length in the chain-length balance
    ladder: tuple = (100, 200, 400, 800)
    daughters: float = 2.0           # pieces of a given length per broken chain (chain-length balance only)
    scheme: str = "sdirk2"           # or "euler"
    average: str = "number"          # which average of the feed enters the closed form
    fig_L: int = 29                  # reading of the evaporation rule scored on Fig. 11
    fig_L_other: int = 28
    side_groups: bool = True          # count the side groups of PP and PS
    swap_mn: bool = False            # exponents of the Harmon rate law
    harmon_one: bool = False         # Harmon Eq. 1 with "1 + x"
    printed_in: str = "tank"         # printed pairs compared in a "tank" or in a "batch"
    drop_set: str = ""               # a set of Table 1 left out
    e_factor: float = 1.0            # on the activation energies of Table 1
    stop_early: float = 1e-10        # steady-state criterion of the holdup march
    holdup_change: float = 0.10      # relative change of the holdup
    cross_from: str = "first"        # table used for the crossings of two samples
    sample_min: float = 5.0          # spacing in minutes of the sampled batch curve (13 points up to 60 min)
    cut: float = 0.77                # conversion at which the sampled batch curve stops in the cut run
    direct_shift: int = 0            # error in L given to the direct formula only
    round: int = 3                   # decimals of the melt fraction in the sampled batch curve
    power_order: float = 2.0         # order in the melt left of the power law of conversion alone (R6)


C0 = Config()
STOPS = (0.60, 0.75, 0.90)   # conversions at which the batch curve is stopped (R2)


# ---------------------------------------------------------------- helpers
def arrhenius(k0, E, T):
    """Rate constant (1/s) from ``k0`` in 1/s and ``E`` in kJ/mol."""
    return k0 * np.exp(-E * 1e3 / (RG * T))


def one_root(f, lo, hi):
    """Return the only root of ``f`` on ``[lo, hi]``; raise when there is not exactly one."""
    r = find_roots(f, lo, hi, n_scan=96, log=True, xtol=1e-14)
    if len(r["roots"]) != 1 or r["failed"]:
        raise ValueError(f"{len(r['roots'])} roots on [{lo}, {hi}], one expected")
    return r["roots"][0]


def _fraction(X):
    if not 0.0 < X < 1.0:
        raise ValueError(f"a conversion between 0 and 1 is needed, not {X}")


# ---------------------------------------------------------------- closed forms
def start_share(L, Nn):
    """Share ``A0`` of the melt that starts in the first of the two steps, from the number average ``Nn``."""
    if Nn < L:
        raise ValueError("the feed must have a number-average length of at least L")
    return 1.0 - (L - 1.0) / Nn


def melt_batch(y, L=29, Nn=np.inf):
    """Mass fraction of the charge still in the melt of a batch at ``y = (L - 1) k t``."""
    A0, g = start_share(L, Nn), 1.0 / (L - 1.0)
    e1, e2 = np.exp(-y), np.exp(-y * (1.0 + g))
    return A0 * (e1 - (L - 1.0) * e1 * np.expm1(-y * g)) + (1.0 - A0) * e2


def rate_batch(y, L=29, Nn=np.inf):
    """Rate of evaporation per charge, ``d xi / d y``."""
    A0, g = start_share(L, Nn), 1.0 / (L - 1.0)
    e2 = np.exp(-y * (1.0 + g))
    return -A0 * L * np.exp(-y) * np.expm1(-y * g) + (1.0 - A0) * (1.0 + g) * e2


def melt_tank(Y, L=29, Nn=np.inf):
    """Melt outflow per feed of a steady stirred tank at ``Y = (L - 1) k tau``."""
    A0, b = start_share(L, Nn), 1.0 + Y * L / (L - 1.0)
    return A0 * (1.0 / (1.0 + Y) + Y / ((1.0 + Y) * b)) + (1.0 - A0) / b


def y_batch(X, L=29, Nn=np.inf):
    """Batch time ``y`` to conversion ``X``."""
    _fraction(X)
    start_share(L, Nn)                        # rejects a feed shorter than L
    return one_root(lambda y: melt_batch(y, L, Nn) - (1.0 - X), 1e-7, 700.0)


def Y_tank(X, L=29, Nn=np.inf):
    """Melt turnover time ``Y`` of a tank with conversion ``X``."""
    _fraction(X)
    start_share(L, Nn)
    return one_root(lambda Y: melt_tank(Y, L, Nn) - (1.0 - X), 1e-7, 1e7)


def theta_limit(L=29, Nn=np.inf):
    """Melt holdup at which no melt leaves any more (conversion 1)."""
    A0 = start_share(L, Nn)
    return A0 * (2.0 * L - 1.0) / L + (1.0 - A0) * (L - 1.0) / L


def theta_tank(X, L=29, Nn=np.inf):
    """Melt holdup ``theta`` for conversion ``X``: ``(1 - X) Y``."""
    return (1.0 - X) * Y_tank(X, L, Nn)


def theta_direct(X, L=29):
    """Melt holdup for conversion ``X`` from the quadratic of the two-step balance (long chains, no root search)."""
    _fraction(X)
    b = L / (L - 1.0)
    h = 0.5 * X * (1.0 + b) / b
    return h + np.sqrt(h * h + X * (1.0 - X) / b)


def conversion_at_holdup(theta, L=29, Nn=np.inf):
    """Conversion of a steady tank that holds ``theta``; raises at or above the holdup of full conversion."""
    if theta <= 0.0:
        raise ValueError("the holdup must be positive")
    if theta >= theta_limit(L, Nn):
        raise ValueError("no steady overflow: at this holdup all melt evaporates and the level falls to theta_limit")
    Y = one_root(lambda z: z * melt_tank(z, L, Nn) - theta, 1e-9, 1e9)
    return 1.0 - melt_tank(Y, L, Nn)


def slope(lo, hi, L=29, Nn=np.inf):
    """First-order constant over ``(L - 1) k`` that the end points of a batch window give."""
    y0 = 0.0 if lo == 0.0 else y_batch(lo, L, Nn)
    return np.log((1.0 - lo) / (1.0 - hi)) / (y_batch(hi, L, Nn) - y0)


# codehealth: allow params -- the case and two break-row arguments
def tank_design(X, L=29, Nn=np.inf, window=(0.7, 0.9), held="melt"):
    """Holdups for conversion ``X`` by the balance and by two short-cut rules, and what tanks of those holdups convert.

    ``rate`` divides ``X`` by the batch rate per melt left at ``X``; ``first`` uses the first-order law that fits
    the batch over ``window``. With ``held="tau"`` the undersized tanks keep the melt turnover time instead of
    the melt (the defect of the break table).
    """
    y, Y = y_batch(X, L, Nn), Y_tank(X, L, Nn)
    out = {"y": y, "Y": Y, "theta": (1.0 - X) * Y, "limit": theta_limit(L, Nn)}
    Yr = X / rate_batch(y, L, Nn)
    Yf = X / (1.0 - X) / slope(*window, L, Nn)
    for name, Z in (("rate", Yr), ("first", Yf)):
        th = (1.0 - X) * Z
        out["Y_" + name], out["theta_" + name], out["short_" + name] = Z, th, 1.0 - Z / Y
        out["tau_" + name] = 1.0 - melt_tank(Z, L, Nn)
        out["conv_" + name] = conversion_at_holdup(th, L, Nn) if held == "melt" else out["tau_" + name]
    return out


def tank_size(X, k, L=29, Nn=np.inf):
    """Melt holdup in seconds of feed for conversion ``X`` with bond constant ``k`` in 1/s."""
    if not k > 0.0:
        raise ValueError("the bond constant must be positive")
    return theta_tank(X, L, Nn) / ((L - 1.0) * k)


def _weighted_area(t, melt):
    """Functions ``hold(tau)`` and ``age(tau)`` of a sampled batch curve.

    ``hold`` is the integral of ``melt(t) exp(-t / tau)``, ``age`` the mean of ``t`` under that weight. Between the
    samples the curve is a monotone cubic (PCHIP), beyond the last sample a first-order decay through the last two.
    """
    t, melt = np.asarray(t, dtype=float), np.asarray(melt, dtype=float)
    if (t[0], melt[0]) != (0.0, 1.0) or np.diff(t).min() <= 0.0 or np.diff(melt).max() >= 0.0 or melt[-1] <= 0.0:
        raise ValueError("a batch curve from time 0 and melt 1, with rising time and falling positive melt, is needed")
    f = PchipInterpolator(t, melt)
    kt = np.log(melt[-2] / melt[-1]) / (t[-1] - t[-2])
    s = np.linspace(0.0, t[-1], 20001)

    def hold(tau):
        return simpson(f(s) * np.exp(-s / tau), x=s) + melt[-1] * np.exp(-t[-1] / tau) / (kt + 1.0 / tau)

    def age(tau):
        a = kt + 1.0 / tau
        tail = melt[-1] * np.exp(-t[-1] / tau) * (t[-1] / a + 1.0 / a**2)
        return (simpson(s * f(s) * np.exp(-s / tau), x=s) + tail) / hold(tau)
    return hold, age


def tank_from_batch(t, melt, X):
    """Melt holdup ``M/F`` of a steady stirred tank for conversion ``X``, from a sampled batch curve alone.

    The balance (A) is linear in the chains, so the holdup is the area under the batch curve of melt left against
    time, each time weighted with ``exp(-t / tau)``, the share of the feed that the melt outflow has not yet carried
    away: ``M/F`` is the integral of ``melt(t) exp(-t / tau)`` over ``t`` and the conversion is ``1 - M/F / tau``,
    with ``tau`` the melt turnover time (melt held over melt outflow). The root in ``tau`` is searched on a bracket;
    the curve between the samples is a monotone cubic (PCHIP) and beyond the last sample a first-order decay
    through the last two samples. No chain length and no rate constant enter.

    Parameters
    ----------
    t : array_like
        Sample times, increasing, ``t[0] = 0``, in any unit of time.
    melt : array_like
        Mass fraction of the charge still in the melt at those times, ``melt[0] = 1``, falling, positive.
    X : float
        Conversion asked for, between 0 and 1.

    Returns
    -------
    float
        Melt holdup in the unit of ``t`` (time of feed).

    Raises
    ------
    ValueError
        If the curve does not start at time 0 with melt 1, does not fall, or ``X`` is not between 0 and 1.
    """
    hold, _ = _weighted_area(t, melt)
    _fraction(X)
    t = np.asarray(t, dtype=float)
    return hold(one_root(lambda tau: hold(tau) / tau - (1.0 - X), 1e-3 * t[-1], 1e5 * t[-1]))


def batch_curve_averages(t, melt, X, tau_wrong=None):
    """Turnover time, mean age of the melt that leaves, and the conversion that a wrong turnover time gives.

    For the tank of ``tank_from_batch(t, melt, X)``: ``tau`` is its melt turnover time ``M/W``, ``age`` the mean age of
    the melt that leaves it (the mean of ``t`` under the weight ``melt(t) exp(-t / tau)``), and ``X_wrong`` the
    conversion ``1 - hold(tau_wrong) / tau_wrong`` that the same weighted area returns when the time given to the weight
    is ``tau_wrong`` (by default the mean stay ``M/F`` of the feed in the melt) instead of the turnover time.
    """
    hold, age = _weighted_area(t, melt)
    _fraction(X)
    t = np.asarray(t, dtype=float)
    tau = one_root(lambda q: hold(q) / q - (1.0 - X), 1e-3 * t[-1], 1e5 * t[-1])
    wrong = hold(tau) if tau_wrong is None else tau_wrong
    return {"tau": tau, "age": age(tau), "X_wrong": 1.0 - hold(wrong) / wrong}


# ---------------------------------------------------------------- side groups (PP, PS)
class SideGroupLaw:
    """Conversion of an infinite chain with ``side`` carbon atoms on every second backbone atom.

    ``xi`` is a polynomial in ``s = exp(-k t)``. ``side`` is 0 (PE), 1 (PP) or 6 (PS).
    """

    def __init__(self, side, lc=LC):
        one = Polynomial([1.0, -1.0])
        xi = Polynomial([0.0])
        for m in range(1, lc + 1):
            for n_side in ((m + 1) // 2, m // 2):
                c = m + side * n_side
                if c <= lc:
                    xi = xi + 0.5 * c / (1.0 + side / 2.0) * one**2 * Polynomial([0.0, 1.0])**(m - 1)
        self.xi = xi
        self.rate = -Polynomial([0.0, 1.0]) * xi.deriv()      # d xi / d(k t)

    def kt(self, X):
        """``k t`` at conversion ``X``."""
        _fraction(X)
        return one_root(lambda z: self.xi(np.exp(-z)) - X, 1e-6, 30.0)

    def slope(self, lo, hi):
        """First-order constant over the bond constant from a window of conversions."""
        return np.log((1.0 - lo) / (1.0 - hi)) / (self.kt(hi) - self.kt(lo))

    def rate_at(self, X):
        """Rate over the bond constant at conversion ``X``."""
        return self.rate(np.exp(-self.kt(X)))

    def maximum(self):
        """Conversion and rate (over the bond constant) at the largest rate, a root of the derivative."""
        d = self.rate.deriv()
        z = one_root(lambda z: d(np.exp(-z)), 1e-4, 1.0)
        return self.xi(np.exp(-z)), self.rate(np.exp(-z))


# ---------------------------------------------------------------- the rate law of Harmon et al. (2021), Eq. 6
def harmon_time(X0, X1, fit, T, q=0.99):
    """Time (s) from conversion ``X0`` to ``X1`` with the extended Prout-Tompkins law at constant ``T``.

    ``fit`` holds ``A`` (1/s), ``E`` (kJ/mol), ``m`` and ``n`` of one printed column.
    """
    A, E, m, n = fit
    z = lambda X: np.log1p(-q * (1.0 - X))    # noqa: E731
    f = lambda s: np.exp(s * (1.0 - m)) / q * ((1.0 - np.exp(s)) / q) ** (-n)    # noqa: E731
    return quad(f, z(X0), z(X1), epsabs=0.0, epsrel=1e-12, limit=400)[0] / arrhenius(A, E, T)


def harmon_rate(X, fit, T, q=0.99):
    """Conversion rate (1/s) per charge of the extended Prout-Tompkins law at conversion ``X``; a function of ``X`` alone."""
    A, E, m, n = fit
    z = np.log1p(-q * (1.0 - X))
    return arrhenius(A, E, T) * (1.0 - q * (1.0 - X)) / q / (np.exp(z * (1.0 - m)) / q * ((1.0 - np.exp(z)) / q) ** (-n))


def harmon_curve(fit, T, q=0.99, n=100):
    """Batch curve (time in s, melt fraction) of the extended Prout-Tompkins law, on a grid that is geometric in the melt."""
    melt = np.geomspace(1.0, 1e-4, n)
    X = 1.0 - melt
    return np.r_[0.0, np.cumsum([harmon_time(a, b, fit, T, q) for a, b in zip(X[:-1], X[1:])])], melt


# ---------------------------------------------------------------- balance over chain lengths with pymrm
class ChainBalance:
    """Number balance over the chain lengths ``L ... N``, unknowns ``(N n_i, N S_i)`` with ``S_i = sum_{j >= i} n_j``.

    Per unit of ``y``: ``d n_i = [-(i - 1) n_i + 2 S_{i+1}] / (L - 1)`` and ``0 = S_i - S_{i+1} - n_i``. The second
    field keeps the matrix sparse. ``n`` is per unit mass, so ``sum i n_i`` is the melt. ``feed`` maps a chain
    length to its mass fraction. ``daughters`` differs from 2 only as an injected defect.
    """

    def __init__(self, L=29, N=2000, feed=None, daughters=2.0):
        self.L, self.N, self.d = L, N, daughters
        self.i = np.arange(L, N + 1)
        self.shape = (len(self.i), 2)              # chain length first, field last
        feed = {N: 1.0} if feed is None else feed
        self.feed = np.zeros(self.shape)
        for length, mass in feed.items():
            self.feed[length - L, 0] = N * mass / length
        # S_{i+1} is a neighbour in chain length, so the stencil needs axes_diagonals=[0]
        # the balance is linear: evaluated once
        _, self.J = NumJac(self.shape, axes_diagonals=[0])(self.breaking, np.zeros(self.shape))
        m = self.shape[0]
        self.dn = sp.diags_array(np.tile([1.0, 0.0], m), format="csc")    # rows with a time derivative
        self.ds = sp.diags_array(np.tile([0.0, 1.0], m), format="csc")    # rows of the cumulative sum
        self.pick = self.dn[[0], :] @ sp.eye_array(2 * m, k=1, format="csc")      # row vector that selects S_L
        self.Jn, self.Js = self.dn @ self.J, self.ds @ self.J

    def breaking(self, u):
        """Rate of change by breaking (field 0) and the residual of the cumulative sum (field 1)."""
        n, S = u[..., 0], u[..., 1]
        up = np.concatenate([S[1:], [0.0]])
        return np.stack([(-(self.i - 1) * n + self.d * up) / (self.L - 1.0), S - up - n], axis=-1)

    def melt(self, u):
        """Mass of melt, ``sum i n_i``."""
        return float(self.i @ np.reshape(u, self.shape)[:, 0]) / self.N

    def number_average(self, u):
        """Number-average chain length of the melt."""
        n = np.reshape(u, self.shape)[:, 0]
        return float(self.i @ n / n.sum())

    def share_longer(self, u, length):
        """Share of the melt mass in chains longer than ``length``."""
        n = np.reshape(u, self.shape)[:, 0]
        return float((self.i * n)[self.i > length].sum() / (self.i @ n))

    def _solve(self, fun, u):
        sol = newton(fun, u, tol=1e-9, stagnation=True)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.x

    def _consistent(self, n_field):
        u = np.zeros(self.shape)
        u[:, 0] = n_field
        u[:, 1] = np.cumsum(n_field[::-1])[::-1]
        return u.ravel()

    def march(self, steps, y_end=4.0, at=(), scheme="sdirk2"):
        """Batch from the feed to ``y_end`` in equal steps; returns the melt at the times ``at`` and the last state."""
        h = y_end / steps
        g = 1.0 if scheme == "euler" else 1.0 - 1.0 / np.sqrt(2.0)
        A = self.dn - h * g * self.Jn - self.Js        # sum of three patterns, one LU per solve

        def stage(z, w):
            return self.dn @ (z - w) - h * g * (self.Jn @ z) - self.Js @ z, A
        u, out = self._consistent(self.feed[:, 0]), {}
        for s in range(1, steps + 1):
            z = self._solve(lambda q, w=u: stage(q, w), u)
            if scheme != "euler":
                z = self._solve(lambda q, w=u + h * (1.0 - g) * (self.Jn @ z): stage(q, w), z)
            u = z
            out.update({y: self.melt(u) for y in at if abs(s * h - y) < 1e-9})
        return out, u

    def tank(self, Y):
        """Steady tank at melt turnover time ``Y``: ``0 = feed - n + Y breaking``. One linear solve."""
        f = self.dn @ self.feed.ravel()
        A = -self.dn + Y * self.Jn + self.Js
        return self._solve(lambda q: (f + A @ q, A), self._consistent(self.feed[:, 0]))

    def no_overflow(self):
        """Steady melt per feed when no melt leaves: ``0 = feed + breaking``."""
        f = self.dn @ self.feed.ravel()
        A = self.Jn + self.Js
        return self._solve(lambda q: (f + A @ q, A), self._consistent(self.feed[:, 0]))

    def holdup_residual(self, u, old, h, theta):
        """Implicit Euler step of a tank with melt 1 and overflow ``W / F = 1 - theta L S_L``, with exact Jacobian.

        Each broken chain of ``i >= L`` atoms gives two pieces of every length below ``L``, so the mass that
        evaporates per ``y`` is ``L S_L``: one unknown makes the balance nonlinear.
        """
        c = self.L * theta / self.N                          # S_L is unknown number 1, scaled with N
        W = 1.0 - c * u[1]
        n = self.dn @ u
        res = (n - self.dn @ old) / h - (self.dn @ self.feed.ravel() - W * n) / theta - self.Jn @ u - self.Js @ u
        # W depends on unknown 1 only: a full column, the outer product of n and that unknown's row vector
        col = sp.csc_array((-c / theta * n)[:, None]) @ self.pick
        return res, (1.0 / h + W / theta) * self.dn - self.Jn - self.Js + col

    def fill_and_run(self, theta, start=None, tol=1e-10):
        """March a tank with a fixed melt holdup to steady state.

        ``start`` is a melt (default: the feed), rescaled to the holdup. Implicit Euler with growing steps: only
        the steady state is second-route evidence, the history is a drawing. Steady when the largest change per
        ``y`` is below ``tol`` times the largest unknown. Raises when more melt evaporates than is fed, because
        an overflow cannot keep the holdup then.
        """
        u = self._consistent(self.feed[:, 0]) if start is None else np.array(start) / self.melt(start)
        y, h, hist = 0.0, 0.02, [(0.0, self.L * theta / self.N * u[1])]
        while y < 400.0:
            new = self._solve(lambda q, w=u, d=h: self.holdup_residual(q, w, d, theta), u)
            change = float(np.max(np.abs(new - u)) / np.max(np.abs(new)) / h)
            y, u = y + h, new
            X = self.L * theta / self.N * u[1]
            if X > 1.0 + 1e-12:
                raise ValueError("more melt evaporates than is fed at this moment: the march at constant holdup stops here")
            hist.append((y, X))
            if change < tol:
                break
            h = min(1.15 * h, 2.0)
        return {"X": X, "u": u, "melt": self.melt(u), "change": change, "steps": len(hist) - 1,
                "steady": change < tol, "history": np.array(hist)}


# ---------------------------------------------------------------- data of the page
class Data:
    """The page's tables, as read by ``load_data``."""

    def __init__(self, load):
        a = load("westerhout-1997-tables-4-5.csv").set_index("polymer")
        self.first = {p: (r.k0_1_s_first, r.Eact_kJ_mol_first) for p, r in a.iterrows()}
        self.bond = {p: (r.k0_1_s_rcd, r.Eact_kJ_mol_rcd) for p, r in a.iterrows()}
        t = load("westerhout-1997-tables-1-2-3.csv")
        t = t[t.polymer == "PE"].fillna("")
        names = ["KloseI", "KloseT", "MadLo", "MadHi", "Sawaguchi", "UrzHDvac", "UrzHDN2", "UrzLDvac", "UrzLDN2",
                 "HDPE", "LDPE1", "LDPE2"]
        assert len(t) == len(names)
        self.sets = {n: dict(label=r.set, k0=float(r.k0), E=float(r.Eact_kJ_mol), notes=str(r.footnotes),
                             T_range=r.T_range_C, X_range=r.conversion_range)
                     for n, (_, r) in zip(names, t.iterrows())}
        h = load("harmon-2021-tables-1-2.csv")
        self.harmon = {(int(r.table), r.fit): (r.A_1_s, r.Ea_kJ_mol, r.m, r.n) for _, r in h.iterrows()}
        self.fig1 = load("westerhout-1997-fig1.csv")
        self.figs = pd.concat([load("westerhout-1997-fig6-9-10-11.csv"), load("westerhout-1997-fig11-high.csv")], ignore_index=True)

    def curve(self, name):
        """Conversion, rate and reading error of one digitised curve."""
        q = self.figs[self.figs.curve == name]
        return q.conversion.to_numpy(), q.rate_1_s.to_numpy(), q.reading_error_1_s.to_numpy()


SIDE = {"HDPE": 0, "LDPE1": 0, "LDPE2": 0, "PP1": 1, "PP2": 1, "PS": 6}
START_OTHER = 0.2                   # conversion of the batch melt that starts the tanks of the first-order law and of the balance in the march
FIG11_ASKED = (0.90, 0.93)         # conversions of Fig. 11 at which the drawn curve is compared with Eq. (B)
TARGETS = (0.5, 0.8, 0.9, 0.95, 0.99)   # conversions asked for in the table of R2
HARMON_WORST = (2, "extended Kissinger")   # an analysis of the ramped runs of Budrugeac only (Harmon et al., p. 6768)
HARMON3 = {"T1opt": (1, "n optimized"), "T1con": (1, "n constrained"), "T2mopt": (2, "m optimized")}
SPREAD_T = (673.0, 703.0, 723.0)


def bond_constant(data, polymer, T):
    """Bond constant of Table 5 in 1/s."""
    return arrhenius(*data.bond[polymer], T)


def side_laws(cfg):
    """The three side-group laws, or the plain chain for all when the defect is on."""
    return {s: SideGroupLaw(s if cfg.side_groups else 0) for s in (0, 1, 6)}


# ---------------------------------------------------------------- studies: one dictionary of numbers per part
def study_march(cfg):
    """R1: pymrm in time against the closed form."""
    at = (1.0, 2.0, 4.0)
    chain = ChainBalance(cfg.L, cfg.N, daughters=cfg.daughters)
    exact = np.array([melt_batch(y, cfg.L, cfg.N) for y in at])
    runs = {}

    def solve(n):
        out, _ = chain.march(n, 4.0, at, cfg.scheme)
        runs[n] = np.array([out[y] for y in at])
        return runs[n]
    res = {}
    if len(cfg.ladder) >= 3:
        selfc = observed_orders(solve, cfg.ladder)
        gaps = {n: runs[n] / exact - 1.0 for n in cfg.ladder}
        orders = np.array([np.log2(np.abs(gaps[a] / gaps[b])) for a, b in zip(cfg.ladder, cfg.ladder[1:])])
        so = np.array(selfc["orders"], dtype=float)
        res.update(r1_order_min=orders.min(), r1_order_max=orders.max(), r1_self_min=so.min(), r1_self_max=so.max(),
                   r1_limit_gap=np.max(np.abs(np.array(selfc["extrapolated"]) / exact - 1.0)),
                   _orders=orders, _self=so, _gaps=gaps)
    else:
        gaps = {n: solve(n) / exact - 1.0 for n in cfg.ladder}
        res["_gaps"] = gaps
    res["r1_route_gap"] = np.max(np.abs(gaps[400]))
    return res


def study_tank_routes(cfg):
    """R1 and R2: the steady tank with pymrm against the closed form, for two feeds."""
    Y = Y_tank(cfg.target, cfg.L)
    single = ChainBalance(cfg.L, cfg.N, daughters=cfg.daughters)
    feed = {60: 0.3, 300: 0.7}
    pair = ChainBalance(cfg.L, 300, feed, daughters=cfg.daughters)
    mean = 1.0 / sum(w / i for i, w in feed.items()) if cfg.average == "number" else sum(w * i for i, w in feed.items())
    u = single.tank(Y)
    gaps = [single.melt(u) / melt_tank(Y, cfg.L, cfg.N) - 1.0,
            pair.melt(pair.tank(3.0)) / melt_tank(3.0, cfg.L, mean) - 1.0]
    lim = single.melt(single.no_overflow()) / theta_limit(cfg.L, cfg.N) - 1.0
    return {"r1_tank_gap": np.max(np.abs(gaps)), "r2_limit_gap": abs(lim)}


def drawn_batch_curve(L, nodes, factors, n=1500):
    """Batch curve ``(y, melt)`` of Eq. (B) with its rate multiplied by ``factor(X)``, interpolated between ``nodes``.

    The time stretches by ``1 / factor`` at each conversion: ``dy_drawn = dy / factor(X(y))``. The factor is held at its last
    value beyond the last node.
    """
    y = np.linspace(0.0, y_batch(0.9999, L), n)
    melt = melt_batch(y, L)
    inv = 1.0 / np.interp(1.0 - melt, nodes, factors)
    return np.r_[0.0, np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(y))], melt


def drawn_over_model(data, cfg):
    """R1: Eq. (B) against the curve k2 = 0 of Fig. 11 above 60 % conversion, and what the drawn curve does to two sizes."""
    L = cfg.fig_L
    X, r, e = data.curve("fig11_k2_0_HDPE_high")
    k = bond_constant(data, "HDPE", cfg.T)
    gap = np.array([rate_batch(y_batch(x, L), L) * (L - 1.0) * k for x in X]) / r - 1.0
    nodes, factors = np.r_[0.6, X], np.r_[1.0, 1.0 / (1.0 + gap)]
    i90, i93 = (int(np.argmin(np.abs(X - x))) for x in FIG11_ASKED)
    y, melt = drawn_batch_curve(L, nodes, factors)
    return {"r1_fig11_hi_gap_90": gap[i90], "r1_fig11_hi_gap_93": gap[i93],
            "r1_fig11_move_rate_90": 1.0 / factors[1 + i90] - 1.0, "r1_fig11_move_rate_93": 1.0 / factors[1 + i93] - 1.0,
            "r1_fig11_move_tank_90": tank_from_batch(y, melt, 0.9) / theta_tank(0.9, L) - 1.0,
            "_fig11_hi": (X, gap, e / r)}


def study_figs(cfg, data):
    """R1: the evaporation rule scored on the model curves drawn in Figs. 9 and 11, and the misprinted equation."""
    k = bond_constant(data, "HDPE", cfg.T)

    def gaps(name, L):
        X, r, _ = data.curve(name)
        return np.array([rate_batch(y_batch(x, L), L) * (L - 1.0) * k for x in X]) / r - 1.0
    g, o = gaps("fig11_k2_0_HDPE", cfg.fig_L), gaps("fig11_k2_0_HDPE", cfg.fig_L_other)
    top, bot = gaps("fig9_band_top", cfg.fig_L), gaps("fig9_band_bottom", cfg.fig_L)
    N, L = 20000, 29
    hi = drawn_over_model(data, cfg)
    return {**hi, "r1_fig11_L29": np.max(np.abs(g)), "r1_fig11_L28": np.min(np.abs(o)),
            "r1_fig9_max": np.max(np.abs(top)), "r1_fig9_min": np.min(np.abs(bot)),
            "r1_harmon_eq1_x0": 1.0 if cfg.harmon_one else (N - L) * (L - 1.0) / N,
            "_fig11": (g, o), "_fig9": (top, bot)}


def study_design(cfg, data):
    """R2: sizes, shortages and conversions at the baseline and over the evaporating length."""
    k = bond_constant(data, "HDPE", cfg.T)
    c = (cfg.L - 1.0) * k
    D = {L: tank_design(cfg.target, L, cfg.feed_rel * L, cfg.window, cfg.held) for L in {*cfg.L_scan, cfg.L}}
    d = D[cfg.L]
    scan = [D[L] for L in cfg.L_scan]
    col = lambda q: np.array([s[q] for s in scan])    # noqa: E731
    res = {"r2_batch_min": d["y"] / c / 60, "r2_tau_h": d["Y"] / c / 3600, "r2_melt_min": d["theta"] / c / 60,
           "r2_rate_min": d["theta_rate"] / c / 60, "r2_first_min": d["theta_first"] / c / 60,
           "r2_tau_rate_h": d["Y_rate"] / c / 3600, "r2_tau_first_h": d["Y_first"] / c / 3600,
           "r2_limit_min": d["limit"] / c / 60, "r2_conv_rate": d["conv_rate"], "r2_conv_first": d["conv_first"],
           "r2_short_rate": d["short_rate"], "r2_short_first": d["short_first"],
           "r2_short_rate_lo": col("short_rate").min(), "r2_short_rate_hi": col("short_rate").max(),
           "r2_short_first_lo": col("short_first").min(), "r2_short_first_hi": col("short_first").max(),
           "r2_conv_rate_hi": col("conv_rate").max(), "r2_conv_first_hi": col("conv_first").max(),
           "r2_conv_lo": min(col("conv_rate").min(), col("conv_first").min()),
           "r2_limit_ratio": (col("limit") / col("theta")).max(),
           "r2_holdup_low": conversion_at_holdup((1.0 - cfg.holdup_change) * d["theta"], cfg.L, cfg.feed_rel * cfg.L),
           "_D": D}
    # number-average length of the melt: X / theta = L / N_n (melt)
    res["r2_length_batch"], res["r2_length_tank"] = (cfg.L * d[q] / cfg.target for q in ("theta_rate", "theta"))
    return res


def study_targets(cfg):
    """R2: the two rules at other conversions asked for, long chains."""
    X = np.array(TARGETS)
    D = [tank_design(x, cfg.L, cfg.feed_rel * cfg.L, cfg.window, cfg.held) for x in X]
    grid = np.linspace(0.02, 0.998, 200)
    gap = [abs((x + np.sqrt(x)) / theta_tank(x, cfg.L) - 1.0) for x in grid]
    direct = [abs(theta_direct(x, L + cfg.direct_shift) / theta_tank(x, L) - 1.0) for x in (0.05, 0.5, 0.95, 0.999) for L in (2, 10, 29, 400)]
    return {"r2_conv_rate_90": D[2]["conv_rate"], "r2_conv_first_90": D[2]["conv_first"], "r2_conv_rate_99": D[4]["conv_rate"], "r2_conv_first_99": D[4]["conv_first"], "r2_conv_rate_80": D[1]["conv_rate"],
            "r2_conv_first_80": D[1]["conv_first"], "r2_sqrt_gap": max(gap), "r2_direct_gap": max(direct),
            "_targets": list(zip(X, D))}


def study_holdup(cfg):
    """R2: tanks with a fixed melt holdup marched to steady state with pymrm."""
    chain = ChainBalance(cfg.L, cfg.N, daughters=cfg.daughters)
    d = tank_design(cfg.target, cfg.L)
    rows, runs = [], {}
    y95 = y_batch(cfg.target, cfg.L, cfg.N)
    _, melt95 = chain.march(100, y95)
    _, melt20 = chain.march(100, y_batch(START_OTHER, cfg.L, cfg.N))
    for name in ("theta_rate", "theta_first", "theta"):
        exact = conversion_at_holdup(d[name], cfg.L, cfg.N)
        starts = {"feed": None, "batch melt": melt95 if name == "theta_rate" else melt20}
        for start, u in starts.items():
            r = chain.fill_and_run(d[name], u, tol=cfg.stop_early)
            runs[name, start] = r
            rows.append((name, start, r["X"], exact, conversion_at_holdup(d[name], cfg.L), r["melt"], r["change"], r["steps"]))
    gap = max(abs(r[2] / r[3] - 1.0) for r in rows)
    u_tank = runs["theta", "feed"]["u"]
    return {"r2_march_gap": gap, "r2_march_melt": max(abs(r[5] - 1.0) for r in rows),
            "r2_march_change": max(r[6] for r in rows),
            "r2_start_rate": runs["theta_rate", "batch melt"]["history"][0, 1],
            "r2_finite_gap": max(abs(r[3] - r[4]) for r in rows),
            "r2_long_batch": chain.share_longer(melt95, 100), "r2_long_tank": chain.share_longer(u_tank, 100),
            "_rows": rows, "_runs": runs, "_melts": (chain, melt95, u_tank)}


def study_age(cfg, data):
    """R2: the tank from a sampled batch curve by its area weighted with ``exp(-t / tau)``, from curves that stop early, and from a curve with a constant first 10 %."""
    L, Nn = cfg.L, cfg.feed_rel * cfg.L
    c = (L - 1.0) * bond_constant(data, "HDPE", cfg.T) * 60.0           # 1/min: y = c t
    exact = theta_tank(cfg.target, L, Nn) / c
    t = np.arange(0.0, 60.0 + 1e-9, cfg.sample_min)
    melt = np.round(melt_batch(c * t, L, Nn), cfg.round)
    last = int(np.max(np.nonzero(melt >= 1.0 - cfg.cut)[0]))
    size, cut = tank_from_batch(t, melt, cfg.target), tank_from_batch(t[:last + 1], melt[:last + 1], cfg.target)
    # the mean stay M/F of the feed in the melt, used as the time of the weight, instead of the turnover time
    avg = batch_curve_averages(t, melt, cfg.target, tau_wrong=exact)
    stop = []
    for x_stop in STOPS:
        y_s = np.linspace(0.0, y_batch(x_stop, L, Nn), 1500)
        stop.append(tank_from_batch(y_s, melt_batch(y_s, L, Nn), cfg.target) / c)
    # the model has no constant stretch at the start; the early rule keeps the rate that Eq. (B) has at 10 %
    y = np.linspace(0.0, y_batch(0.9999, L, Nn), 1500)
    m = melt_batch(y, L, Nn)
    y10 = y_batch(0.1, L, Nn)
    r10 = rate_batch(y10, L, Nn)
    late = y >= y10
    y_early = np.r_[np.linspace(0.0, 0.1 / r10, 20)[:-1], y[late] - y10 + 0.1 / r10]
    m_early = np.r_[1.0 - r10 * np.linspace(0.0, 0.1 / r10, 20)[:-1], m[late]]
    dense = tank_from_batch(y, m, cfg.target) / c / exact - 1.0
    assert abs(dense) < 1e-3, f"the dense batch curve gives the balance only within {dense}"
    return {"r2_area_min": size, "r2_area_gap": abs(size / exact - 1.0), "r2_area_cut_min": cut,
            "r2_area_cut_gap": abs(cut / exact - 1.0), "r2_early_min": tank_from_batch(y_early, m_early, cfg.target) / c,
            "r2_melt_age_min": avg["age"], "r2_conv_mean_stay": avg["X_wrong"],
            **{f"r2_stop_{round(100 * x_stop)}_min": v for x_stop, v in zip(STOPS, stop)},
            "_age": (t, melt, last, exact, dense)}


def table_constants(data, T):
    """Constants of Table 4 (first order) and Table 5 (bond), 1/s, per polymer."""
    return ({p: arrhenius(*data.first[p], T) for p in SIDE}, {p: arrhenius(*data.bond[p], T) for p in SIDE})


def study_tables(cfg, data):
    """R5: the ratio of the constants of Tables 4 and 5 against chain breaking."""
    laws = side_laws(cfg)
    pred = {s: laws[s].slope(*cfg.window) for s in laws}
    k4, k5 = table_constants(data, cfg.T)
    printed = {p: k4[p] / k5[p] for p in SIDE}
    ratio = {p: printed[p] / pred[SIDE[p]] for p in SIDE}
    x1, r1, _ = data.curve("fig6_first_order_line")
    _, r2, _ = data.curve("fig6_RCD_maximum")
    return {"r5_printed_HDPE": printed["HDPE"], "r5_ratio_min": min(ratio.values()), "r5_ratio_max": max(ratio.values()),
            "r5_fig6": (r1[0] / (1.0 - x1[0])) / (r2[0] / (1.0 - 1.0 / cfg.L) ** (cfg.L - 1)),
            "_ratio": ratio, "_printed": printed, "_pred": pred}


HALF_K0 = {"HDPE": (0.05 / 1.9, 0.05 / 1.3), "LDPE1": (0.05 / 1.0, 0.05 / 9.2), "LDPE2": (0.05 / 9.8, 0.05 / 3.5)}   # half units of k0, Tables 4 and 5


def study_pairs(cfg, data):
    """R2: a tank (or batch) sized with Table 4 over the size with Table 5, as printed and at the worst rounding."""
    f = cfg.target / (1.0 - cfg.target) / Y_tank(cfg.target, cfg.L)
    if cfg.printed_in == "batch":
        f = -np.log(1.0 - cfg.target) / y_batch(cfg.target, cfg.L)
    pair, corner = {}, {}
    for p, (h4, h5) in HALF_K0.items():
        for t in SPREAD_T:
            pair[p, t] = f * (cfg.L - 1.0) * arrhenius(*data.bond[p], t) / arrhenius(*data.first[p], t)
            corner[p, t] = pair[p, t] * (1 + h5) / (1 - h4) * np.exp(2 * 0.5e3 / (RG * t))      # and 0.5 kJ/mol in each E
    v, w = np.array(list(pair.values())), np.array(list(corner.values()))
    return {"r2_pairs_below": int(np.sum(v < 1.0)), "r2_pairs_max": v.max(), "r2_pairs_min": v.min(), "r2_pairs_corner": int(np.sum(w < 1.0)),
            "_pairs_margin": np.abs(v - 1.0).min(), "_corner_margin": np.abs(w - 1.0).min(), "_pair": pair, "_corner": corner}


def study_times(cfg, data):
    """R6: batch times to 95 % with Tables 4 and 5, and where the two samples of a polymer agree."""
    laws, (k4, k5) = side_laws(cfg), table_constants(data, cfg.T)
    t5 = {p: laws[SIDE[p]].kt(0.95) / k5[p] for p in SIDE}
    t4 = {p: np.log(20.0) / k4[p] for p in SIDE}
    res = {"_t5": t5, "_t4": t4, "r6_first_HDPE": t4["HDPE"] / 60}
    table = data.first if cfg.cross_from == "first" else data.bond
    for tag in ("LDPE", "PP"):
        a, b = tag + "1", tag + "2"
        four = [t[p] / 60 for t in (t4, t5) for p in (a, b)]
        (ka, Ea), (kb, Eb) = table[a], table[b]
        res.update({f"r6_{tag}_lo": min(four), f"r6_{tag}_hi": max(four),
                    f"r6_cross_{tag}": (Ea - Eb) * 1e3 / RG / np.log(ka / kb),
                    f"r6_ratio500_{tag}": arrhenius(ka, Ea, 773.0) / arrhenius(kb, Eb, 773.0)})
    return res


def study_harmon(cfg, data):
    """R6: the fits of Harmon et al. as bond constants, the tank they ask for with two ways of matching, as printed (a rate of conversion alone), and the weighted area under their batch curves."""
    k4, k5 = (k["HDPE"] for k in table_constants(data, cfg.T))
    c = (cfg.L - 1.0) * k5 * 60
    k_batch = slope(*cfg.window, cfg.L) * c / 60
    th, lim, X = theta_tank(cfg.target, cfg.L), theta_limit(cfg.L), cfg.target
    t_own = SideGroupLaw(0).kt(0.95) / k5

    def convert(s):
        return conversion_at_holdup(s * th, cfg.L) if s * th < lim else 1.0

    def one(fit):
        k79 = np.log((1 - cfg.window[0]) / (1 - cfg.window[1])) / harmon_time(*cfg.window, fit, cfg.T)
        tt = harmon_time(0.0, 0.95, fit, cfg.T)
        s, s_t = k79 / k_batch, t_own / tt                   # factors on the bond constant: window match, time to 95 % match
        avg = tank_from_batch(*harmon_curve(fit, cfg.T), X)
        rule = X * (1.0 - X) / harmon_rate(X, fit, cfg.T)         # batch-rate rule, exact for a rate of conversion alone
        return dict(k79=k79, t95=tt, over_T4=k79 / k4, size=th / s, size_t=th / s_t, conv=convert(s), conv_t=convert(s_t),
                    area_over_rule=avg / rule, as_printed=rule)
    H = {key: one((A, E, n, m) if cfg.swap_mn else (A, E, m, n)) for key, (A, E, m, n) in data.harmon.items()}
    res = {"_H": H, "r6_conv_T4": convert(k4 / k_batch), "r6_size_T4": th * k_batch / k4 / c}
    for tag, q, f in (("size7", "size", 1 / c), ("conv7", "conv", 1.0), ("size7_t", "size_t", 1 / c), ("conv7_t", "conv_t", 1.0),
                      ("conv6", "conv", 1.0), ("area_harmon", "area_over_rule", 1.0)):
        v = [f * h[q] for key, h in H.items() if not (tag == "conv6" and key == HARMON_WORST)]
        res[f"r6_{tag}_lo"], res[f"r6_{tag}_hi"] = min(v), max(v)
    res["r6_size7_t_ratio"] = max(h["size_t"] for h in H.values()) / th
    # the fits taken as printed: a rate of conversion alone, for which the batch-rate rule is exact (minutes of feed)
    res["r6_own_lo"], res["r6_own_hi"] = (f(h["as_printed"] / 60 for h in H.values()) for f in (min, max))
    # a power law of conversion alone, order ``power_order`` in the melt left (unit rate constant): the weighted area over the rule
    n_p, t_p = cfg.power_order, np.linspace(0.0, 400.0, 6001)
    res["r6_area_power"] = tank_from_batch(t_p, (1.0 + (n_p - 1.0) * t_p) ** (-1.0 / (n_p - 1.0)), X) / (X * (1.0 - X) / (1.0 - X) ** n_p)
    return res


def study_constants(cfg, data):
    """R5 and R6: everything that rests on Tables 4 and 5 and on Harmon et al."""
    return {**study_tables(cfg, data), **study_pairs(cfg, data), **study_times(cfg, data), **study_harmon(cfg, data)}


def study_table1(cfg, data):
    """R3: the twelve first-order sets of Table 1."""
    use = {n: s for n, s in data.sets.items() if n != cfg.drop_set}
    k = {T: {n: arrhenius(s["k0"], s["E"] * cfg.e_factor, T) for n, s in use.items()} for T in SPREAD_T}
    flagged = [n for n, s in use.items() if "b" in s["notes"]]

    def spread(T, out=()):
        v = [x for n, x in k[T].items() if n not in out]
        return max(v) / min(v)
    fig = [abs(np.log(arrhenius(data.sets[r.set]["k0"], data.sets[r.set]["E"] * cfg.e_factor, 1.0 / r.inv_T_1_K)) - r.ln_k)
           for r in data.fig1.itertuples()]
    return {"r3_spread_673": spread(673.0), "r3_spread_703": spread(703.0), "r3_spread_723": spread(723.0),
            "r3_spread_unflagged": spread(703.0, flagged),
            "r3_spread_two_digits": float(f"{spread(703.0):.1e}"), "r3_unflagged_two_digits": float(f"{spread(703.0, flagged):.1e}"),
            "r3_fig1_gap": max(fig), "_k": k, "_flagged": flagged}


REUSE_CASES = (   # conversion, L, feed (chain length: mass fraction), bond constant 1/s
    (0.60, 29, {3000: 1.0}, "LDPE1", 688.0), (0.95, 29, {3000: 1.0}, "LDPE1", 688.0), (0.95, 25, {60: 0.3, 1500: 0.7}, "HDPE", 673.0),
    (0.99, 33, {2500: 1.0}, "LDPE2", 723.0), (0.05, 2, {400: 1.0}, "HDPE", 703.0))


def study_reuse(cfg, data):
    """Reuse: ``tank_size`` on other cases; the pymrm balance at the melt turnover time it implies must give ``X``."""
    rows = []
    for X, L, feed, p, T in REUSE_CASES:
        k, Nn = bond_constant(data, p, T), 1.0 / sum(w / i for i, w in feed.items())
        M = tank_size(X, k, L, Nn)
        chain = ChainBalance(L, max(feed), feed, daughters=cfg.daughters)
        got = 1.0 - chain.melt(chain.tank((L - 1.0) * k * M / (1.0 - X)))
        rows.append((X, L, Nn, p, T, M / 60, tank_size(X, k, L) / 60, got))
    return {"reuse_gap": max(abs(r[-1] - r[0]) for r in rows), "_reuse": rows}


STUDIES = {"march": study_march, "age": study_age, "routes": study_tank_routes, "figs": study_figs, "design": study_design,
           "targets": study_targets, "holdup": study_holdup, "constants": study_constants, "table1": study_table1,
           "reuse": study_reuse}
NEEDS_DATA = {"figs", "design", "constants", "table1", "reuse", "age"}


def run(cfg, data, parts):
    """Run the named studies and merge their results."""
    out = {}
    for p in parts:
        out.update(STUDIES[p](cfg, data) if p in NEEDS_DATA else STUDIES[p](cfg))
    return out


def jacobian_check(theta=1.5):
    """Exact Jacobian of the fixed-holdup step against central differences, on a short chain."""
    ch = ChainBalance(29, 200)
    old = ch.tank(3.0)
    r = check_jacobian(lambda q: ch.holdup_residual(q, old, 0.5, theta), 0.7 * old + 0.01)
    return r["ok"], r["max_rel_error"]


# ---------------------------------------------------------------- the rows of data/check_values.csv
def _rows_batch(data):
    """Rows of the batch, the side groups and the first-order fit."""
    k, laws = bond_constant(data, "HDPE", 703.0), side_laws(C0)
    v = {"k_bond_HDPE_703": k, "left_L29_bimodal60_300_y2": melt_batch(2.0, 29, 1.0 / (0.3 / 60 + 0.7 / 300)),
         "left_L29_N2000_y4": melt_batch(4.0, 29, 2000), "harmon_eq1_as_printed_x0_L29_N20000": study_figs(C0, data)["r1_harmon_eq1_x0"],
         "conv_at_max_rate_L29": 1.0 - melt_batch(-28.0 * np.log1p(-1.0 / 29), 29), "conv_at_max_rate_Linf": 1.0 - 2.0 / np.e}
    v.update({f"left_L29_N20000_y{y:g}": melt_batch(y, 29, 20000) for y in (0.5, 1.0, 2.0, 4.0)})
    v.update({f"max_rate_HDPE_703_L{n}": k * (n - 1) * rate_batch(-(n - 1.0) * np.log1p(-1.0 / n), n) for n in (28, 29)})
    v.update({f"rate_HDPE_703_L29_a{a:g}": 28.0 * k * rate_batch(y_batch(a, 29), 29) for a in (0.2, 0.4, 0.6)})
    v["conv_at_max_rate_PP"], r = laws[1].maximum()
    v["max_rate_PP_703_Lc28"] = r * bond_constant(data, "PP1", 703.0)
    v.update({"pred_ratio_" + tag: laws[s].slope(0.7, 0.9) for tag, s in (("PE", 0), ("PP", 1), ("PS", 6))})
    v["window_iso_70_90"] = slope(0.7, 0.9, 29)
    return v


def _rows_tank(data):
    """Rows of the tank at 95 % conversion."""
    v, c = {}, 28.0 * bond_constant(data, "HDPE", 703.0)
    for tag, n in (("2", 2), ("29", 29), ("inf", 1e7)):
        d, f = tank_design(0.95, n), slope(0.7, 0.9, n)
        v.update({f"slope_70_90_L{tag}": f, f"y95_batch_L{tag}": d["y"], f"Y95_tank_L{tag}": d["Y"],
                  f"short_batch_95_L{tag}": 1.0 - np.log(20.0) / f / d["y"], f"short_tank_95_L{tag}": d["short_first"]})
    for n in (2, 10, 29, 400):
        d = tank_design(0.95, n)
        v.update({f"tank_over_batch_L{n}": d["Y"] / d["y"], f"melt_over_batch_L{n}": d["theta"] / d["y"],
                  f"short_tank_rate_L{n}": d["short_rate"], f"short_tank_first_L{n}": d["short_first"],
                  f"conv_fixed_tau_rate_L{n}": d["tau_rate"], f"conv_fixed_tau_first_L{n}": d["tau_first"],
                  f"conv_fixed_melt_rate_L{n}": d["conv_rate"], f"conv_fixed_melt_first_L{n}": d["conv_first"],
                  f"melt_limit_over_95_L{n}": d["limit"] / d["theta"]})
    d = tank_design(0.95, 29)
    for n, x in (("tau_tank", "Y"), ("tau_rate", "Y_rate"), ("tau_first", "Y_first"), ("melt_tank", "theta"),
                 ("melt_rate", "theta_rate"), ("melt_first", "theta_first"), ("melt_limit", "limit")):
        v[n + "_s_HDPE_703"] = d[x] / c
    return v


def _rows_constants(data):
    """Rows of the printed tables."""
    t1, q, laws = study_table1(C0, data), study_constants(C0, data), side_laws(C0)
    v = {"k703_" + n: x for n, x in t1["_k"][703.0].items()}
    v["spread_PE_703_without_flagged"] = t1["r3_spread_unflagged"]
    v.update({f"spread_PE_s_{t:.0f}": t1[f"r3_spread_{t:.0f}"] for t in SPREAD_T})
    for tag, key in HARMON3.items():
        v["harmon_k7090_" + tag], v["harmon_t95_" + tag] = q["_H"][key]["k79"], q["_H"][key]["t95"]
    for p in SIDE:
        v["printed_ratio_" + p] = q["_printed"][p]
        for tC, t in ((430, 703.0), (500, 773.0)):
            v[f"t95_RCD_{p}_{tC}"] = laws[SIDE[p]].kt(0.95) / bond_constant(data, p, t)
            v[f"t95_first_{p}_{tC}"] = np.log(20.0) / arrhenius(*data.first[p], t)
    for tag in ("LDPE", "PP"):
        v[f"T_cross_{tag}1_{tag}2"], v[f"ratio_500_{tag}1_{tag}2"] = q["r6_cross_" + tag], q["r6_ratio500_" + tag]
    v.update({f"tank_T4_over_T5_{p}_{t:.0f}": x for (p, t), x in q["_pair"].items()})
    return v


def check_rows(data):
    """The page's value for every row of the check table."""
    return {**_rows_batch(data), **_rows_tank(data), **_rows_constants(data)}

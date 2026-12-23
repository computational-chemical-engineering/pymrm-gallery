"""Ruckenstein and Pulvermacher (1973): sintering of supported metal crystallites, model of page B2.5.

Crystallites migrate over a planar support and merge on contact. Two parts:

* ``capture``: transient cylindrical surface diffusion around one crystallite with a finite merging rate (Eqs. 4, 6, 8
  of the paper), solved with pymrm; ``capture_exact`` is the quadrature of Eqs. 9 and 9a, the second route.
* ``Pivots``, ``Run``, ``Discrete``: the population balance (Eq. 3) on fixed pivots (numbers and volume kept, the technique
  of page J2.4) and on the sizes 1, 2, 3, ...

Units of the balance: volumes in mean fresh volumes, numbers in fresh numbers, and a rate constant of 2 for two crystallites
of mean fresh volume, so for a start with one size the time is the paper's tau (p. 364).
"""

from functools import lru_cache

import numpy as np
from pymrm import construct_div, construct_grad
from scipy import sparse
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.optimize import brentq, least_squares, minimize_scalar
from scipy.sparse.linalg import splu
from scipy.special import gamma, j0, j1, ndtr, y0, y1

EULER = np.euler_gamma
CASES = {1: -2 / 3, 2: -1 / 3, 3: 0.0, 4: 1 / 3, 5: 2 / 3}  # exponent m of Eq. 13, Table 3
LIMIT = {k: 4 - 3 * m for k, m in CASES.items()}  # Eq. 32a
T11 = 1e8  # D11 theta*/R11^2 with the constants of Fig. 1 and theta* = 1 s
SMIN = 0.4  # a 2.5-fold loss of area


# ---------------------------------------------------------------- capture rate on the surface
def _spectral(x, H):
    """Integrand of Eq. 9 (magnitude) in ln(u R) = x, without the exponential; ``H=None`` is Eq. 9a."""
    inv = 0.0 if H is None else 1.0 / H
    if x < -18:  # Bessel functions for small arguments, before Y0 loses its use
        return 1 / (1 + (2 / np.pi * (x - np.log(2) + EULER - inv)) ** 2)
    u = np.exp(x)
    return 1 / ((inv * u * j1(u) + j0(u)) ** 2 + (inv * u * y1(u) + y0(u)) ** 2)


def capture_exact(T, H=None):
    """Quadrature of Eq. 9 (Eq. 9a for ``H=None``).

    Parameters
    ----------
    T : float
        Dimensionless time D theta/R^2 on the small scale.
    H : float, optional
        Merging rate over diffusion rate, alpha R/D; ``None`` is diffusion control.

    Returns
    -------
    float
        F = K/(4 pi D).
    """
    centre = np.log(2) - EULER + (0.0 if H is None else 1.0 / H)
    xt = -0.5 * np.log(T)
    top, low = xt + 0.5 * np.log(745.0), min(xt, 0.0) - 12
    f = lambda x: np.exp(-T * np.exp(2 * x)) * _spectral(x, H)
    v = quad(f, low, top, points=[xt - 3, xt - 1, xt, xt + 1], limit=400, epsabs=0, epsrel=1e-11)[0]
    # the tail falls as 1/x^2 only: x = centre - 1/z
    tail = lambda z: f(centre - 1 / z) / z**2 if z > 0 else np.pi**2 / 4
    v += quad(tail, 0, 1 / (centre - low), limit=400, epsabs=0, epsrel=1e-11)[0]
    return 2 / np.pi**2 * v


# codehealth: allow params -- grid, time steps and the defect switches of the break table
def capture(stops, H=None, n=200, ratio=1.1, T0=1e-2, r_out=3e7, nu=1, sign=1.0, cell_read=False, history=False, order_lu="COLAMD"):
    """Capture rate F = K/(4 pi D) by solving Eq. 4 around one crystallite with pymrm.

    Parameters
    ----------
    stops : sequence of float
        Increasing times T = D theta/R^2 at which the rate is wanted; the steps land on them.
    H : float, optional
        alpha R/D; ``None`` is diffusion control (c = 0 at contact).
    n : int
        Cells, equal steps in ln r from r = R to ``r_out`` R.
    ratio : float
        Growth of the time with each step after ``T0``.
    nu : int
        Geometry of the divergence (1: cylindrical; 0 is a defect).
    sign : float
        Factor on the merging term (-1 is a defect).
    cell_read : bool
        Defect: gradient at contact from the first cell and the contact value alone.
    history : bool
        Return all steps as an array of (T, F) instead.
    order_lu : str
        Column ordering of the factorisation; a second one shows the round-off.
    """
    r_f = np.exp(np.linspace(0, np.log(r_out), n + 1))
    # r = R, outward normal towards smaller r. Merging: D dc/dr = alpha c, so dc/dn + H c = 0. Diffusion control: c = 0.
    contact = {"a": 0, "b": 1, "d": 0} if H is None else {"a": 1, "b": sign * H, "d": 0}
    # r = r_out, far beyond the diffusion length: dc/dr = 0.
    grad, _ = construct_grad(n, r_f, bc=(contact, {"a": 1, "b": 0, "d": 0}))
    lap = construct_div(n, r_f, nu=nu) @ grad
    eye = sparse.eye_array(n, format="csc")
    half_cell = 0.5 * (r_f[1] - r_f[0])

    def flux(c):
        if not cell_read:
            return 0.5 * (grad @ c)[0]
        return 0.5 * c[0] / half_cell if H is None else 0.5 * H * c[0]

    c, T, dt, out = np.ones(n), 0.0, T0 / 100, []
    for stop in stops:
        while T < stop * (1 - 1e-12):
            step = min(dt, stop - T)
            whole, half = splu(eye - step * lap, order_lu), splu(eye - 0.5 * step * lap, order_lu)
            c = 2 * half.solve(half.solve(c)) - whole.solve(c)  # backward Euler, extrapolated to second order
            T += step
            dt = T * (ratio - 1) if T > T0 else dt * ratio
            if history:
                out.append((T, flux(c)))
        if not history:
            out.append(flux(c))
    return np.array(out)


class RateTable:
    """F(T, H) for the kernels, from pymrm solves on a table of merging rates.

    The interpolated quantity is 1/F - 2/H, the part of the resistance that is not merging: it is smooth, while F
    itself runs over many decades. Below ``H[0]`` the value at ``H[0]`` is held (the difference loses its digits), above T = 1e12
    the resistance grows as ln T. Rates are Richardson limits of the two grids ``n`` (their error depends on H, and an error
    that depends on H shifts a fitted order).
    """

    def __init__(self, n=(100, 200), H=None):
        self.H = np.geomspace(1e-3, 1e5, 25) if H is None else np.asarray(H)
        self.x = np.linspace(np.log(1e-2), np.log(1e12), 90)
        rows = [self._row(h, n) for h in self.H]
        self._mixed = RectBivariateSpline(np.log(self.H), self.x, np.array(rows))
        self._pure = CubicSpline(self.x, self._row(None, n))

    def _row(self, H, n):
        a, b = (capture([1e12], H, k, history=True) for k in n)
        rate = b[:, 1] + (b[:, 1] - a[:, 1]) / 3
        return np.exp(-CubicSpline(np.log(b[:, 0]), np.log(rate))(self.x)) - (0.0 if H is None else 2 / H)

    def __call__(self, T, H=None):
        """F at T and H (arrays broadcast); ``H=None`` is diffusion control."""
        x = np.log(T)
        xc = np.clip(x, self.x[0], self.x[-1])
        beyond = np.maximum(x - self.x[-1], 0.0)
        if H is None:
            return 1 / (self._pure(xc) + beyond)
        y = np.clip(np.log(H), np.log(self.H[0]), np.log(self.H[-1]))
        return 1 / (self._mixed.ev(y, xc) + beyond + 2 / np.asarray(H))


@lru_cache(maxsize=1)
def rate_table():
    """The table used by the page, built once per run."""
    return RateTable()


# ---------------------------------------------------------------- rate constants K(v, w)
def power_kernel(m):
    """Table 3 in the form of Eq. 13: K = v^m + w^m."""
    return lambda v, w: v**m + w**m


# codehealth: allow params -- the two size laws, the two rates and the treatment of the logarithm
def mixed_kernel(a, H11, T_ref=T11, with_size=False, merging="constant", F=None):
    """Rate constant with diffusion and merging in series (Eq. 9), 2 for two mean fresh crystallites.

    Parameters
    ----------
    a : float
        D_i ~ r_i^-a (Table 3: 2, 1 or 0).
    H11 : float or None
        alpha11 R11/D11 of two mean fresh crystallites; ``None`` is diffusion control.
    T_ref : float
        D11 theta*/R11^2.
    with_size : bool
        Let the logarithm depend on the sizes; the paper takes the value of the pair (1, 1) for all pairs (p. 360).
    merging : str or callable
        "constant" (T3-4), "growing" (T3-5) or a function alpha(r_i, r_j)/alpha11 of the radii in mean fresh radii,
        equal to 1 at (1, 1).
    F : callable, optional
        Capture rate F(T, H); default the page's table.
    """
    rate = F or rate_table()
    laws = {"constant": lambda r, s: 1.0, "growing": lambda r, s: (r**2 + s**2) / (r + s)}
    alpha = laws.get(merging, merging)

    def kernel(v, w):
        r, s = v ** (1 / 3), w ** (1 / 3)
        D, R = (r**-a + s**-a) / 2, (r + s) / 2
        T = T_ref * (D / R**2 if with_size else np.ones_like(D))
        if H11 is None:
            return 2 * D * rate(T) / rate(T_ref)
        return 2 * D * rate(T, H11 * alpha(r, s) * R / D) / rate(T_ref, H11)

    kernel.mean_volume_one = True  # H11 and T_ref belong to the mean fresh volume; Run checks it
    return kernel


def merging_share(H11, T_ref=T11, F=None):
    """Part of the resistance 1/K11 that is due to merging: 1 - F(T, H)/F(T, infinity)."""
    rate = F or rate_table()
    return float(1 - rate(T_ref, H11) / rate(T_ref))


# codehealth: allow params -- the balance and its area, the two rate constants and the fresh share
def area_weighted_share(balance, s, mixed, diffusion, share11):
    """Merging share at S/S0 = ``s`` averaged over all pairs, each weighted by the area it loses per unit time.

    Parameters
    ----------
    balance : Discrete
        The balance, solved with ``mixed``.
    s : float
        Remaining area S/S0.
    mixed, diffusion : callable
        Rate constants with and without the merging resistance, both 2 for two mean fresh crystallites.
    share11 : float
        Merging share of two mean fresh crystallites.
    """
    c = balance.state(balance.t_of(s))
    v = np.arange(1.0, len(c) + 1)[:, None]
    w, K = v.T, mixed(v, v.T)
    loss = K * np.outer(c, c) * (v ** (2 / 3) + w ** (2 / 3) - (v + w) ** (2 / 3))
    share = 1 - (1 - share11) * K / diffusion(v, w)
    return float(np.sum(loss * share) / np.sum(loss))


# ---------------------------------------------------------------- the power law and its fit
def power_law(n, lnk, t):
    """S/S0 = [1 + (n - 1) k t]^(-1/(n - 1)), the solution of dS/dt = -k S^n."""
    return (1 + (n - 1) * np.exp(lnk) * t) ** (-1 / (n - 1))


def fit_order(t, S):
    """Least squares of the relative residuals of the power law, S0 known.

    Returns
    -------
    tuple
        Order n and the largest relative residual.
    """
    n0, s = 4.0, S[-1]
    p0 = [n0, np.log((s ** (1 - n0) - 1) / (n0 - 1) / t[-1])]
    lo, hi = [1.02, -80], [60, 80]
    r = least_squares(lambda p: power_law(p[0], p[1], t) / S - 1, p0, bounds=(lo, hi), xtol=1e-13, ftol=1e-15, gtol=1e-15)
    if not r.success:
        raise RuntimeError(f"fit of the order failed: {r.message}")
    return r.x[0], np.max(np.abs(r.fun))


class Decay:
    """Area S(t)/S0 of one balance; subclasses give ``S``, ``te`` (time at ``Smin``) and ``local_state``."""

    def t_of(self, s):
        """Time at which S/S0 = s."""
        if s >= 1:
            return 0.0
        if abs(s - self.Smin) < 1e-13:
            return self.te
        if s < self.Smin:
            raise ValueError(f"S/S0 = {s} is beyond the end of the run, {self.Smin}")
        return brentq(lambda t: self.S(t) - s, 0, self.te, xtol=1e-13 * self.te, rtol=1e-14)

    def points(self, rule, end=None, n=21):
        """Sampling times and areas from 1 to ``end``: equal steps in time ("t") or in area ("S")."""
        end = self.Smin if end is None else end
        if rule == "t":
            t = np.linspace(0, self.t_of(end), n)
        else:
            t = np.array([self.t_of(s) for s in np.linspace(1, end, n)])
        return t, np.array([self.S(a) for a in t])

    def order(self, rule="t", end=None):
        """Fitted order over the loss from 1 to ``end``."""
        return fit_order(*self.points(rule, end))[0]

    def orders(self, end=None):
        """Fitted orders for both sampling rules, as an array (t, S)."""
        return np.array([self.order(r, end) for r in "tS"])

    def local(self, s):
        """Local order d ln(-dS/dt)/d ln S at S/S0 = s, from the balance itself (no differences of a table)."""
        return self.local_state(self.state(self.t_of(s)))

    def tabulate(self, n=400):
        """Replace S(t) by a spline of itself, for searches that call it often."""
        t = np.r_[0, np.geomspace(self.te * 1e-5, self.te, n)]
        spline = CubicSpline(t, [self.S(a) for a in t])
        self.S = lambda x: spline(x)
        return self


class Pivots:
    """Fixed pivots for merging (Eq. 3 in the continuous form of Eq. 19), numbers and volume kept.

    The technique is that of page J2.4. ``birth`` and ``lower_only`` are defects for the break table.
    """

    # codehealth: allow params -- the grid, the rate constant and the defect switches of the break table
    def __init__(self, x, kernel, birth=1.0, area=2 / 3, lower_only=False):
        self.x, self.w, M = x, x**area, len(x)
        self.K = kernel(x[:, None], x[None, :]) * np.ones((M, M))
        j, k = np.tril_indices(M)
        v = x[j] + x[k]
        i = np.minimum(np.searchsorted(x, v, side="right") - 1, M - 2)
        inside = v < x[-1]
        up = np.where(inside, (v - x[i]) / (x[i + 1] - x[i]), v / x[-1])  # beyond the last pivot: volume kept there
        low = np.where(inside, 1 - up, 0.0)
        if lower_only:
            up, low = np.zeros_like(up), np.ones_like(low)
        c = birth * np.where(j == k, 0.5, 1.0) * self.K[j, k]
        self.j, self.k = j, k
        eye = sparse.eye_array(M, format="csc")
        diag = lambda a: sparse.diags_array(a, format="csc")
        self.G = eye[:, i] @ diag(low * c) + eye[:, i + 1] @ diag(up * c)  # pivots x pairs
        self.Sj, self.Sk = eye[:, j].T.tocsc(), eye[:, k].T.tocsc()  # pairs x pivots

    def bilinear(self, p, q):
        """Symmetric bilinear form B with dN/dt = B(N, N)."""
        birth = self.G @ (0.5 * (p[self.j] * q[self.k] + q[self.j] * p[self.k]))
        return birth - 0.5 * (p * (self.K @ q) + q * (self.K @ p))

    def rhs(self, t, N):
        """dN/dt, that is ``bilinear(N, N)`` without its double work."""
        return self.G @ (N[self.j] * N[self.k]) - N * (self.K @ N)

    def jac(self, t, N):
        """Exact Jacobian of ``rhs``."""
        diag = lambda a: sparse.diags_array(a, format="csc")
        J = (self.G @ (diag(N[self.k]) @ self.Sj + diag(N[self.j]) @ self.Sk)).toarray() - N[:, None] * self.K
        J[np.diag_indices(len(N))] -= self.K @ N
        return J


def lognormal(x, sg, mean=1.0):
    """Number log-normal in diameter (geometric standard deviation ``sg``) on pivots, number and volume kept.

    ``sg = 1`` puts all crystallites at one size.
    """
    N = np.zeros(len(x))
    if sg == 1:
        i = np.searchsorted(x, mean * (1 + 1e-12), side="right") - 1
        N[i + 1] = max(mean - x[i], 0.0) / (x[i + 1] - x[i])
        N[i] = 1 - N[i + 1]
        return N
    s = 3 * np.log(sg)
    z = (np.log(x) - np.log(mean) + s * s / 2) / s
    number, volume, h = np.diff(ndtr(z)), mean * np.diff(ndtr(z - s)), np.diff(x)
    N[:-1] += (x[1:] * number - volume) / h
    N[1:] += (volume - x[:-1] * number) / h
    return N


class Run(Decay):
    """One balance on fixed pivots from fresh modes down to S/S0 = ``Smin``.

    Parameters
    ----------
    kernel : callable or float
        K(v, w), or the exponent m of Eq. 13.
    fresh : float or list of tuple
        Geometric standard deviation of one mode, or modes (number, mean volume, geometric standard deviation).
    Smin : float
        Remaining area at which the run stops.
    q : int
        Pivots per doubling of the volume.
    rtol : float
        Relative tolerance of the integrator.

    Raises
    ------
    ValueError
        For a rate constant of :func:`mixed_kernel` when the number-mean fresh volume is not 1.
    """

    # codehealth: allow params -- rate constant, fresh sizes, end of the run and two numerical settings
    def __init__(self, kernel, fresh, Smin=SMIN, q=6, rtol=1e-9, **defects):
        kernel = kernel if callable(kernel) else power_kernel(kernel)
        modes = fresh if isinstance(fresh, list) else [(1.0, 1.0, float(fresh))]
        total = sum(m[0] for m in modes)
        mean = sum(m[0] * m[1] for m in modes) / total
        if getattr(kernel, "mean_volume_one", False) and abs(mean - 1) > 1e-6:
            raise ValueError("divide the volumes by the number-mean fresh volume: H11 and T_ref belong to it")
        ends = [(np.log2(v) - 4.5 * np.log(g) ** 2 / np.log(2) + k * 18 * np.log(g) / np.log(2)) for _, v, g in modes for k in (-1, 1)]
        top = max(max(ends), np.log2(mean) - 3 * np.log2(Smin) + 7)  # room above the grown crystallites
        x = 2.0 ** (np.arange(int(np.floor(min(ends) * q)) - 1, int(np.ceil(top * q)) + 1) / q)
        self.p, self.Smin = Pivots(x, kernel, **defects), Smin
        self.N0 = sum(a * lognormal(x, g, v) for a, v, g in modes) / total
        self.S0 = self.p.w @ self.N0
        event = lambda t, N: self.p.w @ N / self.S0 - Smin
        event.terminal = True
        r = solve_ivp(self.p.rhs, (0, 1e14), self.N0, method="BDF", jac=self.p.jac, events=event, rtol=rtol, atol=1e-14, dense_output=True)
        if r.status != 1:
            raise RuntimeError(f"balance did not reach S/S0 = {Smin}: {r.message}")
        self.state, self.te = r.sol, r.t[-1]
        self.volume_gap = abs(x @ r.y[:, -1] / (x @ self.N0) - 1)

    def S(self, t):
        """S/S0 at time t."""
        return self.p.w @ self.state(t) / self.S0

    def local_state(self, N):
        """Local order S S''/S'^2 of a state."""
        f = self.p.bilinear(N, N)
        g = 2 * self.p.bilinear(N, f)
        w = self.p.w
        return (w @ N) * (w @ g) / (w @ f) ** 2


class Discrete(Decay):
    """Eq. 3 for crystallites of 1, 2, 3, ... fresh units, all of one unit at the start (the paper's own case).

    ``kernel`` as in :class:`Run`; for Eq. 13 the birth sum is a convolution, for any other kernel a sum over pairs.
    ``tau`` runs to a fixed time instead of an area.
    """

    def __init__(self, kernel, Smin=SMIN, kmax=None, tau=None):
        self.Smin, kmax = Smin, kmax or int((25 if callable(kernel) else 60) / Smin**3)
        k = np.arange(1.0, kmax + 1)
        self.w = k ** (2 / 3)
        self.bilinear = self._pairs(k, kernel) if callable(kernel) else self._convolution(k**kernel)
        event = lambda t, c: self.w @ c - Smin
        event.terminal = tau is None
        c0 = np.zeros(kmax)
        c0[0] = 1
        r = solve_ivp(lambda t, c: self.bilinear(c, c), (0, tau or 1e6), c0, method="DOP853", events=event, rtol=1e-10, atol=1e-14, dense_output=True)
        if r.status != (1 if tau is None else 0):
            raise RuntimeError(f"balance stopped early: {r.message}")
        self.state, self.te = r.sol, r.t[-1]
        self.volume_gap = abs(k @ r.y[:, -1] - 1)

    @staticmethod
    def _convolution(d):
        n = len(d)

        def bilinear(p, q):
            birth = np.zeros(n)
            birth[1:] = 0.5 * (np.convolve(d * p, q) + np.convolve(d * q, p))[: n - 1]
            return birth - 0.5 * (p * (d * q.sum() + d @ q) + q * (d * p.sum() + d @ p))

        return bilinear

    @staticmethod
    def _pairs(k, kernel):
        n = len(k)
        K = kernel(k[:, None], k[None, :]) * np.ones((n, n))
        i, j = np.tril_indices(n)
        keep = i + j + 1 < n
        i, j = i[keep], j[keep]
        c, to = np.where(i == j, 0.5, 1.0) * K[i, j], i + j + 1

        def bilinear(p, q):
            pairs = p[i] * p[j] if p is q else 0.5 * (p[i] * q[j] + q[i] * p[j])
            birth = np.bincount(to, c * pairs, n)
            if p is q:
                return birth - p * (K @ p)
            return birth - 0.5 * (p * (K @ q) + q * (K @ p))

        return bilinear

    def S(self, t):
        """S/S0 at time t."""
        return self.w @ self.state(t)

    def local_state(self, c):
        """Local order S S''/S'^2 of a state."""
        f = self.bilinear(c, c)
        g = 2 * self.bilinear(c, f)
        return (self.w @ c) * (self.w @ g) / (self.w @ f) ** 2


def richardson(f, q=(6, 12)):
    """Second-order limit of f(q) from two grids with a ratio of 2."""
    a, b = np.asarray(f(q[0])), np.asarray(f(q[1]))
    return b + (b - a) / 3


def two_modes(ratio, share, sg=1.2):
    """Fresh modes with sizes ``ratio`` apart in diameter; the coarse one holds ``share`` of the fresh area."""
    return [(1.0, 1.0, sg), (share / (1 - share) / ratio**2, float(ratio) ** 3, sg)]


def misfit(A, B, end=SMIN, n=21):
    """Smallest over the time scale of the largest relative gap between the area curves of B and A.

    Taken at ``n`` points of equal area of A down to ``end``; B must run further than A. Returns the gap and the factor
    that takes the time of A to the time of B.
    """
    t, S = A.points("S", end, n)
    centre = np.log(B.t_of(end) / t[-1])
    top = np.log(B.te / t[-1])
    gap = lambda x: np.max(np.abs(np.array([B.S(min(np.exp(x) * a, B.te)) for a in t]) / S - 1))
    r = minimize_scalar(gap, bounds=(centre - 0.8, min(centre + 0.8, top)), method="bounded", options=dict(xatol=1e-8))
    return r.fun, np.exp(r.x)


# ---------------------------------------------------------------- closed forms
def unisized_order(m, k12=None):
    """Local order at time zero for crystallites of one size (S' and S'' of Eq. 3 written out)."""
    k12 = 1 + 2**m if k12 is None else k12
    s2 = 2 ** (2 / 3)
    return ((8 - k12) - (4 + k12) * s2 + k12 * 3 ** (2 / 3)) / (s2 - 2) ** 2


class ConstantKernel(Decay):
    """S(t) for D constant (case 3) from any start, by the Laplace transform L(s) of the fresh distribution (no size grid).

    S(t) = 1/Gamma(1/3) int_0^inf s^(-2/3) (-L'(s)) / [1 + t (1 - L(s))]^2 ds. ``v`` and ``w`` are volumes and number
    fractions of the start.
    """

    def __init__(self, v, w, Smin=SMIN, h=0.05, span=(-90.0, 70.0)):
        w = np.asarray(w, float) / np.sum(w)
        v = np.asarray(v, float) / (w @ v)
        s = np.exp(np.arange(*span, h))
        sv = np.outer(s, v)
        self.om = -np.expm1(-sv) @ w
        self.weight = h * s ** (1 / 3) * (np.exp(-sv) @ (w * v)) / gamma(1 / 3)
        self.S0, self.Smin = self.weight.sum(), Smin
        hi = 30.0
        while self.S(hi) > Smin:
            hi *= 4
        self.te = brentq(lambda t: self.S(t) - Smin, 0, hi, xtol=1e-12 * hi)

    @classmethod
    def from_lognormal(cls, sg, **kw):
        """Log-normal start with geometric standard deviation ``sg`` in diameter."""
        z, s = np.linspace(-9, 9, 401), 3 * np.log(sg)
        return cls(np.exp(s * z), np.exp(-z * z / 2), **kw)

    def S(self, t):
        """S/S0 at time t."""
        return self.weight @ (1 + t * self.om) ** -2.0 / self.S0

    def state(self, t):
        """The Laplace variable 1 + t (1 - L)."""
        return 1 + t * self.om

    def local_state(self, q):
        """Local order, by differentiation under the integral."""
        w, om = self.weight, self.om
        return (w @ q**-2.0) * 6 * (w @ (om**2 * q**-4.0)) / (2 * w @ (om * q**-3.0)) ** 2


class EqualCrystallites(Decay):
    """Approximation: all crystallites have the same, growing size, and the two resistances add.

    With the volume fixed the radius is 1/S, and dS/dt = -S^4 K(S)/6. For D ~ 1/r^2 and a constant merging rate the resistance is
    1/K ~ share/r + (1 - share) r^2, which integrates in closed form; t is scaled with a constant.
    """

    def __init__(self, share, Smin=SMIN):
        self.share, self.Smin, self.te = share, Smin, None
        self.te = self.time(Smin)

    def time(self, s):
        """Time at which S/S0 = s."""
        return self.share * (s**-2.0 - 1) / 2 + (1 - self.share) * (s**-5.0 - 1) / 5

    def t_of(self, s):
        """Time at which S/S0 = s (closed form)."""
        return self.time(s)

    def S(self, t):
        """S/S0 at time t."""
        return 1.0 if t <= 0 else self.Smin if t >= self.te else brentq(lambda s: self.time(s) - t, self.Smin, 1, xtol=1e-14)

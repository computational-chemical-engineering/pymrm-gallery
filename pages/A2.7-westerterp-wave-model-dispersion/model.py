"""Models of page A2.7: the wave model for longitudinal dispersion against the laminar tube.

Westerterp, Dil'man and Kronberg (1995), AIChE J. 41(9), 2013-2028. Page units: length ``ubar a^2/D``,
time ``a^2/D``, velocity ``ubar``, concentration = feed (or released) value. A rate ``q = k c^n`` then has
one number, ``K = k c0^(n-1) a^2/D``, and ``Da = K x``. The outlet is the mixing cup, ``cbar + j``.

Finite volumes with pymrm, any rate law
    ``closure`` (Eqs. 23-25), ``ResolvedTube`` (Eq. 3), ``WaveStreams`` (Eqs. 21-22 as two streams,
    with Eqs. 41-42 as an option) and ``Dispersed`` (Eqs. 1-2, with or without the rate in its coefficient).
Closed forms and spectral solutions, first order
    ``SpectralTube``, ``wave_outlet``, ``dispersion_outlet`` and the fast-reaction limits.
Second order without a grid in x
    ``tube_second``, ``wave_second``, ``dispersion_second``.
Unsteady, no reaction
    ``moments`` and ``Front``.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss, legval, legder
from pymrm import (ConvFluxTVD, compute_boundary_values, construct_coefficient_matrix, construct_div,
                   construct_grad, newton, upwind, vanleer)
from pymrm.checks import find_roots, observed_orders
from scipy.integrate import solve_ivp
from scipy.linalg import eigh, expm
from scipy.optimize import minimize_scalar
from scipy.sparse import block_array, csc_array
from scipy.sparse.linalg import spsolve
from scipy.special import erfc, expn, ive, jn_zeros

NO_FLUX = {"a": 1.0, "b": 0.0, "d": 0.0}      # dc/dn = 0
OUTFLOW = {"outflow": True}                   # convection only: the face carries the last cell's value
DAS = (0.25, 1.0, 2.25, 4.0)                  # named outlets: faces s = 1/4, 1/2, 3/4, 1 of x = L s^2


@dataclass(frozen=True)
class Constants:
    """The three constants of Eq. 22 and the switches the page turns.

    ``rate`` scales the term ``tau q'`` of Eq. 22 (1 = as printed).
    ``v1`` is the fourth constant, used by Eq. 42 only.
    """

    De: float = 1 / 48
    tau: float = 1 / 15
    ua: float = 1 / 4
    v1: float = -7 / 8
    rate: float = 1.0

    def streams(self):
        """``v_plus, v_minus, p_plus, p_minus`` of Eqs. 36-37; the wave speeds are 1 + v_plus, 1 - v_minus."""
        root = np.sqrt(self.ua ** 2 / 4 + self.De / self.tau)
        vp, vm = self.ua / 2 + root, root - self.ua / 2
        return vp, vm, vm / (vp + vm), vp / (vp + vm)


PRINTED = Constants()                         # p. 2018: a^2 ubar^2/(48 D), a^2/(15 D), ubar/4


@dataclass(frozen=True)
class SaturatingRate:
    """Rate ``q = K c/(1 + b c)``, an example of a rate law without a closed form here."""

    K: float
    b: float

    def __call__(self, c):
        """Return ``q, q', q''`` at concentration ``c``."""
        d = 1 + self.b * c
        return self.K * c / d, self.K / d ** 2, -2 * self.K * self.b / d ** 3


@dataclass(frozen=True)
class PowerRate:
    """Rate ``q = K c^n`` with its first and second derivative."""

    K: float
    n: int = 1

    def __call__(self, c):
        """Return ``q, q', q''`` at concentration ``c``."""
        K, n = self.K, self.n
        return K * c ** n, K * n * c ** (n - 1), (K * n * (n - 1) * c ** (n - 2) if n > 1 else 0.0 * c)


# ---------------------------------------------------------------- pymrm: closure and three reactors

def closure(nr=200, nu=1, velocity="mean", border=1.0):
    """Constants of Eq. 22 from one radial solve of Eqs. 24-25, and the quadratic coefficient of Eq. 42.

    ``nu = 1`` is the parabola in a tube, ``nu = 0`` the parabola between parallel planes. The no-flux
    problem fixes ``g1`` up to a constant; the zero mean of Eq. 25 is added as a bordering row, scaled by
    ``border``. ``velocity`` = "outer" reads the profile on the outer face of each ring instead of its mean.

    Returns ``(Constants, coefficient)``. The coefficient multiplies ``(1/2) q'' j^2`` on the left-hand side
    of Eq. 42. It is computed here without ``v1``: with Eq. 12 the term ``(1/2) q'' (c - cbar)^2`` drives a
    concentration ``G``, ``div(D grad G) = g1^2 - mean(g1^2)``, whose dispersion flux it is.
    """
    r_f = np.linspace(0, 1, nr + 1)
    area = np.diff(r_f ** (nu + 1))
    if velocity == "outer":
        w = 2 * (1 - r_f[1:] ** 2) if nu else 1.5 * (1 - r_f[1:] ** 2)
        w = w - area @ w
    else:
        cumulative = 2 * r_f ** 2 - r_f ** 4 if nu else 1.5 * r_f - 0.5 * r_f ** 3
        w = np.diff(cumulative) / area - 1.0                  # exact cell means of u - ubar
    grad, _ = construct_grad((nr, 1), r_f, bc=(NO_FLUX, NO_FLUX), axis=0)
    lap = construct_div((nr, 1), r_f, nu=nu, axis=0) @ grad   # nu = 1: cylinder, nu = 0: plane
    bordered = block_array([[lap, csc_array(np.full((nr, 1), border))], [csc_array(border * area[None, :]), None]],
                           format="csc")

    def zero_mean(f):
        return spsolve(bordered, np.append(f, 0.0))[:-1]

    g1 = zero_mean(w)
    De = -(area * w) @ g1
    mean_square = area @ g1 ** 2
    tau = mean_square / De
    G = zero_mean(g1 ** 2 - mean_square)
    return (Constants(De=float(De), tau=float(tau), ua=float((area * w) @ g1 ** 2 / (De * tau))),
            float(-(area * w) @ G / De ** 2))


def _checked(sol):
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.x


def _axial(L, n):
    """Faces ``x = L s^2`` (small cells at the inlet) and centres."""
    x_f = L * np.linspace(0, 1, n + 1) ** 2
    return x_f, 0.5 * (x_f[1:] + x_f[:-1])


class ResolvedTube:
    """Steady Eq. 3 with a rate: ``u c_x = (1/r)(r c_r)_r - q(c)``, uniform feed. Field ``(n_x, n_r)``.

    ``nu`` is the geometry of the radial divergence (1 = cylinder); ``limiter`` the axial convection scheme.
    """

    # codehealth: allow params -- grid and scheme, each turned by a break row
    def __init__(self, L, nx=160, nr=64, nu=1, limiter=vanleer):
        self.shape = (nx, nr)
        self.x_f, x_c = _axial(L, nx)
        r_f = np.linspace(0, 1, nr + 1)
        self.area = np.diff(r_f ** 2)
        u = 2 - r_f[1:] ** 2 - r_f[:-1] ** 2                  # exact ring means of 2(1 - r^2)
        self.v_f = np.broadcast_to(u, (nx + 1, nr))
        grad, _ = construct_grad(self.shape, r_f, bc=(NO_FLUX, NO_FLUX), axis=1)   # axis and wall: dc/dr = 0
        self.diff = construct_div(self.shape, r_f, nu=nu, axis=1) @ grad
        self.div = construct_div(self.shape, self.x_f, nu=0, axis=0)
        inlet = {"a": 0.0, "b": 1.0, "d": 1.0}                # c = 1 at x = 0
        self.conv = ConvFluxTVD(self.shape, self.x_f, x_c, (inlet, OUTFLOW), limiter, axis=0)

    def residual(self, c, rate):
        """Residual and exact Jacobian."""
        flux, jac = self.conv(c, self.v_f)
        q, dq, _ = rate(c)
        g = self.div @ flux.reshape(-1, 1) - self.diff @ c.reshape(-1, 1) + q.reshape(-1, 1)
        return g, self.div @ jac - self.diff + construct_coefficient_matrix(dq, self.shape)

    def solve(self, rate, start=1.0):
        """Mixing cup on every axial face; ``start`` is the uniform first guess of ``newton``."""
        c = _checked(newton(lambda c: self.residual(c, rate), np.full(self.shape, start), tol=1e-10, maxfev=60,
                            bounds=(0.0, None)))
        flux, _ = self.conv(c, self.v_f)
        return flux.reshape(self.v_f.shape) @ self.area


class WaveStreams:
    """Steady Eqs. 21-22 as two streams, ``cbar = a1 + a2`` and ``j = v_plus a1 - v_minus a2``.

    Both streams run downstream, so each has an inlet value and an outflow end. Field ``(n_x, 2)``.
    ``refined`` adds the second-order terms of Eqs. 41-42: +1 as printed, -1 with the sign of its
    ``1/v1`` term reversed, 0 leaves them out.
    """

    # codehealth: allow params -- grid, constants and scheme, each turned by a break row
    def __init__(self, L, nx=400, const=PRINTED, refined=0, limiter=vanleer):
        self.const, self.refined, self.shape = const, refined, (nx, 2)
        vp, vm, pp, pm = const.streams()
        self.feed = np.array([pp, pm])
        self.M = np.array([[1.0, 1.0], [vp, -vm]])
        self.Mi = np.linalg.inv(self.M)
        self.x_f, x_c = _axial(L, nx)
        self.v_f = np.broadcast_to([1 + vp, 1 - vm], (nx + 1, 2))
        inlet = {"a": 0.0, "b": 1.0, "d": self.feed[None, :]}  # cbar = 1, j = 0 at x = 0 (Eq. 27)
        self.conv = ConvFluxTVD(self.shape, self.x_f, x_c, (inlet, OUTFLOW), limiter, axis=0)
        self.div = construct_div(self.shape, self.x_f, nu=0, axis=0)

    def residual(self, a, rate):
        """Residual and exact Jacobian (``q'''`` is zero for the orders used)."""
        k, on = self.const, abs(self.refined)
        c, j = a @ self.M[0], a @ self.M[1]
        q, q1, q2 = rate(c)
        s_c = q + on * 0.5 * q2 * k.tau / k.De * j ** 2
        s_j = j / k.tau + k.rate * q1 * j + self.refined * 0.5 * q2 / k.v1 * j ** 2
        dS = np.empty((len(c), 2, 2))
        dS[:, 0, 0], dS[:, 0, 1] = q1, on * q2 * k.tau / k.De * j
        dS[:, 1, 0], dS[:, 1, 1] = k.rate * q2 * j, 1 / k.tau + k.rate * q1 + self.refined * q2 / k.v1 * j
        source = np.stack([s_c, s_j], axis=-1) @ self.Mi.T
        flux, jac = self.conv(a, self.v_f)
        n = len(c)
        return (self.div @ flux.reshape(-1, 1) + source.reshape(-1, 1),
                self.div @ jac + construct_coefficient_matrix(self.Mi @ dS @ self.M, ((n, 2, 1), (n, 1, 2))))

    def solve(self, rate, start=1.0):
        """Mixing cup ``cbar + j`` on every axial face; ``start`` scales the first guess (the feed)."""
        a0 = start * np.tile(self.feed, (self.shape[0], 1))
        a = _checked(newton(lambda a: self.residual(a, rate), a0, tol=1e-10, maxfev=60))
        if (a.sum(axis=1) < 0).any():
            raise RuntimeError("newton found a root with a negative concentration")
        flux, _ = self.conv(a, self.v_f)
        return flux.reshape(-1, 2).sum(axis=1)


class Dispersed:
    """Steady Eqs. 1-2, ``cbar_x + j_x + q = 0`` with ``j = -D(cbar) cbar_x``, ``D = De/(1 + tau q')``.

    ``const.rate = 0`` is Taylor-Aris dispersion; ``const.rate = 1`` is Eq. 22 without its two flux
    derivatives. The flux is written as ``j = -d Phi(cbar)/dx`` with ``Phi' = D``, so one constant gradient
    operator serves any rate and the Jacobian holds ``dD/dc`` exactly.
    """

    def __init__(self, L, nx=200, const=PRINTED, limiter=vanleer):
        self.const, self.shape = const, (nx, 1)
        self.x_f = np.linspace(0, L, nx + 1)
        self.x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        # inlet, Eq. 2: cbar - D cbar_x = 1 is a total flux of 1; it enters as convected feed and no gradient
        self.bc = ({"a": 0.0, "b": 1.0, "d": 1.0}, NO_FLUX)   # outlet, Eq. 2: cbar_x = 0
        self.grad, _ = construct_grad(self.shape, self.x_f, self.x_c, (NO_FLUX, NO_FLUX), axis=0)
        self.div = construct_div(self.shape, self.x_f, nu=0, axis=0)
        self.conv = ConvFluxTVD(self.shape, self.x_f, self.x_c, self.bc, limiter, axis=0)
        self.v_f = np.ones((nx + 1, 1))

    def potential(self, c, rate):
        """``Phi`` and ``Phi' = D``; with the rate in the coefficient the rate is of order 1 or 2."""
        k = self.const
        _, dq, ddq = rate(c)
        D = k.De / (1 + k.rate * k.tau * dq)
        n = getattr(rate, "n", None)
        if k.rate == 0 or n == 1:
            return D * c, D
        if n != 2:
            raise ValueError("the rate in the coefficient needs a rate of order 1 or 2")
        b = k.rate * k.tau * ddq                              # 1 + tau q' = 1 + b c, b constant (order 2)
        return k.De * np.log1p(b * c) / b, D

    def residual(self, c, rate):
        """Residual and exact Jacobian."""
        flux, jac = self.conv(c, self.v_f)
        q, dq, _ = rate(c)
        phi, D = self.potential(c, rate)
        g = self.div @ (flux.reshape(-1, 1) - self.grad @ phi.reshape(-1, 1)) + q.reshape(-1, 1)
        return g, (self.div @ (jac - self.grad @ construct_coefficient_matrix(D, self.shape))
                   + construct_coefficient_matrix(dq, self.shape))

    def solve(self, rate):
        """Outlet concentration, read on the outlet face."""
        c = _checked(newton(lambda c: self.residual(c, rate), np.full(self.shape, 0.5), tol=1e-10, maxfev=60,
                            bounds=(0.0, None)))
        return float(compute_boundary_values(c, self.x_f, self.x_c, self.bc, axis=0)[2].item())


# codehealth: allow params -- one call for three models on nested grids
def fv_outlets(kind, K, n, level, const=PRINTED, start=1.0, **options):
    """Outlets at ``Da`` = 0.25, 1, 2.25, 4 on grid ``level`` 0, 1 or 2 (each doubles every count)."""
    rate, L, f = PowerRate(K, n), DAS[-1] / K, 2 ** level
    if kind == "dispersed":                                   # Eq. 2 puts a condition at L: one solve per length
        return np.array([Dispersed(Da / K, 50 * f, const, **options).solve(rate) for Da in DAS])
    if kind == "tube":
        cup = ResolvedTube(L, 40 * f, 16 * f, **options).solve(rate, start)
    else:
        cup = WaveStreams(L, 100 * f, const, **options).solve(rate, start)
    m = len(cup) - 1
    return cup[[m // 4, m // 2, 3 * m // 4, m]]


# ---------------------------------------------------------------- first order: spectral tube, closed forms

@lru_cache(None)
def legendre_system(N, profile="parabola"):
    """Radial diffusion ``S``, velocity ``W`` (of ``u - ubar``) and node values in orthonormal Legendre modes of r^2.

    ``profile`` is the velocity: ``parabola`` = 2(1 - s), or ``peaked`` = 3(1 - s)^2, with ``s = r^2``.
    """
    x, w = leggauss(2 * N + 4)
    s, w = 0.5 * (x + 1), 0.5 * w
    scale = np.sqrt(2 * np.arange(N) + 1)[:, None]
    P = scale * np.array([legval(x, np.eye(N)[n]) for n in range(N)])
    dP = scale * np.array([2 * legval(x, legder(np.eye(N)[n])) if n else 0 * x for n in range(N)])
    dev = 1 - 2 * s if profile == "parabola" else 3 * (1 - s) ** 2 - 1
    return 4 * (dP * w * s) @ dP.T, (P * w * dev) @ P.T, P, w


class SpectralTube:
    """Steady first-order tube by Legendre-Galerkin in ``r^2`` and eigenvalues in ``Da``."""

    def __init__(self, K, N=40):
        S, W, _, _ = legendre_system(N)
        mass = np.eye(N) + W                                  # u, positive
        self.lam, V = eigh(S / K + np.eye(N), mass)
        amp = V.T @ mass[:, 0]
        self.a_cup, self.a_mean = (V[0] + W[0] @ V) * amp, V[0] * amp

    def cup(self, Da):
        """Mixing cup."""
        return np.exp(-np.multiply.outer(np.asarray(Da, float), self.lam)) @ self.a_cup

    def mean(self, Da):
        """Area mean."""
        return np.exp(-np.multiply.outer(np.asarray(Da, float), self.lam)) @ self.a_mean


class FastTube:
    """Closed limit ``K -> infinity`` at fixed ``Da``: every fluid layer reacts on its own."""

    def cup(self, Da):
        """``2 E3(Da/2)``."""
        return 2 * expn(3, np.asarray(Da) / 2)

    def mean(self, Da):
        """``E2(Da/2)``."""
        return expn(2, np.asarray(Da) / 2)


@lru_cache(None)
def tube(K, N=40):
    """The first-order tube at ``K`` (``inf`` gives the closed limit)."""
    return FastTube() if np.isinf(K) else SpectralTube(K, N)


def wave_outlet(K, Da, k=PRINTED, mean=False):
    """First-order Eqs. 21-22 with ``cbar = 1``, ``j = 0`` at the inlet: two exponentials. ``K`` may be ``inf``."""
    C = np.linalg.solve([[1, 1], [k.De, k.tau * (1 + k.ua)]], np.diag([1.0, 1 / K + k.rate * k.tau]))
    half, root = np.trace(C) / 2, np.sqrt(np.trace(C) ** 2 / 4 - np.linalg.det(C))
    l1, l2 = half - root, half + root
    first = np.array([1.0, 0.0])
    a2 = (l1 * first - C[:, 0]) / (l1 - l2)
    a1 = first - a2
    e1, e2 = np.exp(-l1 * np.asarray(Da)), np.exp(-l2 * np.asarray(Da))
    return a1[0] * e1 + a2[0] * e2 if mean else a1.sum() * e1 + a2.sum() * e2


def dispersion_outlet(K, Da, k=replace(PRINTED, rate=0.0), semi_infinite=False):
    """First-order Eqs. 1-2 with ``D = De/(1 + rate tau K)`` (Danckwerts 1953, Eq. 34).

    ``semi_infinite`` replaces the outlet condition of Eq. 2 by a bounded solution in an endless tube.
    """
    Da = np.asarray(Da, float)
    if np.isinf(K):
        if k.rate == 0:                                       # D k/ubar^2 -> infinity: a stirred tank, or no reaction seen
            return np.ones_like(Da) if semi_infinite else 1 / (1 + Da)
        P = k.De / (k.rate * k.tau)
    else:
        P = K * k.De / (1 + k.rate * k.tau * K)               # D k/ubar^2
    a = np.sqrt(1 + 4 * P)
    slow = np.exp(-2 * Da / (1 + a))                          # (a - 1)/(2 P) = 2/(1 + a)
    if semi_infinite:
        return slow
    return 4 * a * slow / ((1 + a) ** 2 - (1 - a) ** 2 * np.exp(-a * Da / P))


TAYLOR = replace(PRINTED, rate=0.0)                           # for the dispersion functions: rate term off


# ---------------------------------------------------------------- second order, q = K c^2

# codehealth: allow params -- range, modes and tolerances
def tube_second(K, Da_max=12.0, N=28, rtol=1e-8, atol=1e-11):
    """Second-order tube in Legendre modes, implicit march in ``Da``; returns ``cup(Da)``."""
    S, W, P, w = legendre_system(N)
    inv = np.linalg.inv(np.eye(N) + W)

    def f(_, y):
        return -inv @ (S @ y / K + P @ (w * (P.T @ y) ** 2))

    def jac(_, y):
        return -inv @ (S / K + (P * w * 2 * (P.T @ y)) @ P.T)

    sol = solve_ivp(f, (0, Da_max), np.eye(N)[0], method="Radau", jac=jac, rtol=rtol, atol=atol, dense_output=True)
    if sol.status != 0:
        raise RuntimeError(sol.message)
    read = np.eye(N)[0] + W[0]
    return lambda Da: read @ sol.sol(Da)


# codehealth: allow params -- constants, sign and solver settings
def wave_second(K, k=PRINTED, refined=0, Da_max=12.0, rtol=1e-10, atol=1e-13, method="Radau"):
    """Second-order Eqs. 21-22, or 41-42 with ``refined`` = +1 (printed) or -1; returns ``cup(Da)``."""
    inv = np.linalg.inv([[1, 1], [k.De, k.tau * (1 + k.ua)]])
    on = abs(refined)

    def f(_, y):
        c, j = y
        return -inv @ [c * c + on * k.tau / k.De * j * j,
                       j / K + k.rate * 2 * k.tau * c * j + refined * k.tau / k.v1 * j * j]

    sol = solve_ivp(f, (0, Da_max), [1.0, 0.0], method=method, rtol=rtol, atol=atol, dense_output=True)
    if sol.status != 0:
        raise RuntimeError(sol.message)
    return lambda Da: sol.sol(Da).sum(axis=0)


def dispersion_second(K, outlet, k=PRINTED, Da_max=60.0):
    """Length ``Da`` at which second-order Eqs. 1-2, ``D = De/(1 + tau q')``, give the concentration ``outlet``.

    Marched upstream from the outlet (``cbar_x = 0``) until the total flux equals the feed.
    """
    def f(_, y):
        c, flux = y
        return [(flux - c) * (1 + 2 * k.rate * k.tau * K * c) / (k.De * K), c * c]

    def fed(_, y):
        return y[1] - 1

    fed.terminal = True
    sol = solve_ivp(f, (0, Da_max), [outlet, outlet], method="LSODA", rtol=1e-10, atol=1e-13, events=fed)
    if sol.status != 1:
        raise RuntimeError("the feed flux was not reached")
    return float(sol.t_events[0][0])


# ---------------------------------------------------------------- largest errors and crossings

def peak(f, grid, log=True, xtol=1e-8):
    """Largest ``f`` over ``grid`` and its place: scan, then a bounded search between the neighbours.

    Raises when the maximum lies on an end of the grid or when the bracket holds more than one turn.
    """
    q = np.log(grid) if log else np.asarray(grid)
    back = np.exp if log else (lambda z: z)
    v = np.asarray(f(back(q)))
    i = int(np.argmax(v))                                     # start of the bounded search, not a result
    if i in (0, len(q) - 1):
        raise RuntimeError("the maximum lies on an end of the scanned range")
    d = np.diff(np.asarray(f(back(np.linspace(q[i - 1], q[i + 1], 9)))))
    d = np.sign(np.where(np.abs(d) < 1e-13, 0.0, d))          # differences at round-off have no sign
    if np.count_nonzero(np.diff(d[d != 0])) != 1:
        raise RuntimeError("the bracket does not hold exactly one turning point")
    o = minimize_scalar(lambda z: -float(np.asarray(f(back(np.array([z])))).item()), bounds=(q[i - 1], q[i + 1]),
                        method="bounded", options={"xatol": xtol})
    return -o.fun, float(back(o.x))


LENGTHS = np.geomspace(1e-4, 100, 281)                        # Da scanned for a largest error


def outlet(kind, K, k=PRINTED):
    """First-order outlet function ``cup(Da)``; ``disp`` and ``rateonly`` differ in the constants they get."""
    table = {
        "wave": lambda Da: wave_outlet(K, Da, k),
        "wave_mean": lambda Da: wave_outlet(K, Da, k, mean=True),
        "norate": lambda Da: wave_outlet(K, Da, replace(k, rate=0.0)),
        "norate_mean": lambda Da: wave_outlet(K, Da, replace(k, rate=0.0), mean=True),
        "ua0": lambda Da: wave_outlet(K, Da, replace(k, ua=0.0)),
        "disp": lambda Da: dispersion_outlet(K, Da, k),
        "rateonly": lambda Da: dispersion_outlet(K, Da, k),
        "semiinf": lambda Da: dispersion_outlet(K, Da, k, True),
        "rateonly_semiinf": lambda Da: dispersion_outlet(K, Da, k, True),
        "plug": lambda Da: np.exp(-np.asarray(Da)),
    }
    return table[kind]


@lru_cache(None)
def _tube_scan(K):
    return tube(K).cup(LENGTHS), tube(K).mean(LENGTHS)


@lru_cache(None)
def max_error(kind, K, k=PRINTED, area_mean=False):
    """Largest first-order outlet error over all lengths, fraction of the feed, and its ``Da``."""
    f = outlet(kind, K, k)
    if np.isinf(K) and (kind == "norate" or kind == "wave" and k.rate == 0):
        return float(f(1e4)), np.inf                          # the error rises to its value at infinite length
    truth = tube(K).mean if area_mean else tube(K).cup
    scan = _tube_scan(K)[int(area_mean)]
    return peak(lambda Da: np.abs(f(Da) - (scan if len(Da) == len(LENGTHS) else truth(Da))), LENGTHS)


# codehealth: allow params -- range and scan of a root search
def crossings(f, lo, hi, n_scan=25, xtol=1e-9):
    """All roots of ``f(K)`` on ``[lo, hi]``, scanned and refined in ``ln K``."""
    r = find_roots(lambda z: f(float(np.exp(z))), np.log(lo), np.log(hi), n_scan=n_scan, xtol=xtol)
    if r["failed"]:
        raise RuntimeError(r["message"])
    return [float(np.exp(z)) for z in r["roots"]]


def relative_error(kind, K, k=PRINTED, floor=0.01):
    """Largest error relative to the tube's outlet, over all lengths with that outlet above ``floor``."""
    end = crossings(lambda Da: tube(K).cup(Da) - floor, 1e-2, 50)
    if len(end) != 1:
        raise RuntimeError("the outlet passes the floor more than once")
    f, Da = outlet(kind, K, k), np.geomspace(1e-3, end[0], 400)

    def err(x):
        return np.abs(f(x) / tube(K).cup(x) - 1)

    v = err(Da)
    if np.argmax(v) == len(Da) - 1:                           # largest where the outlet reaches the floor
        return float(v.max())
    return peak(err, Da)[0]


@lru_cache(None)
def second_max(K, kind, k=PRINTED):
    """Largest second-order outlet error for ``Da`` from 0.02 to 12, and its ``Da``."""
    cup = second_tube(K)
    if kind == "wave":
        f = wave_second(K, k)
        return peak(lambda Da: np.abs(f(Da) - cup(Da)), np.geomspace(0.02, 12, 60), xtol=1e-6)

    def err(c):                                               # dispersion: the outlet is the free variable
        Da = np.array([dispersion_second(K, float(v), k) for v in np.atleast_1d(c)])
        return np.where((Da >= 0.02) & (Da <= 12), np.abs(np.atleast_1d(c) - cup(np.clip(Da, 0, 12))), 0.0)

    e, c = peak(err, np.linspace(0.06, 0.985, 40), log=False, xtol=1e-6)
    return e, dispersion_second(K, c, k)


@lru_cache(None)
def second_tube(K):
    """Cached second-order tube to ``Da = 12``."""
    return tube_second(K)


def relative_error_second_limit(k=PRINTED, floor=0.01):
    """``relative_error`` of Eqs. 21-22 for ``q = K c^2`` in the closed limit ``K -> infinity``.

    The tube's mixing cup is then ``1 - Da + Da^2 ln(1 + 2/Da)/2``: every fluid layer reacts on its own.
    """
    def exact(x):
        return 1 - x + x * x / 2 * np.log1p(2 / x)

    end = crossings(lambda Da: exact(Da) - floor, 1.0, 500.0)
    if len(end) != 1:
        raise RuntimeError("the outlet passes the floor more than once")
    f, Da = wave_second(np.inf, k, Da_max=1.01 * end[0]), np.geomspace(1e-3, end[0], 400)

    def err(x):
        return np.abs(f(x) / exact(x) - 1)

    v = err(Da)
    if np.argmax(v) == len(Da) - 1:                           # largest where the outlet reaches the floor
        return float(v.max())
    return peak(err, Da)[0]


@lru_cache(None)
def fig3_tube():
    """Second-order tube at ``K = 100`` to ``Da = 20``, the case of Fig. 3 of Kronberg et al. (1996)."""
    return tube_second(100.0, Da_max=20.0)


def fig3_ratio(k, refined, Da):
    """Mixing cup of Eqs. 41-42 over the tube's at ``K = 100``; ``refined`` = +1 (sign as printed) or -1."""
    return wave_second(100.0, k, refined=refined, Da_max=20.0)(Da) / fig3_tube()(Da)


# ---------------------------------------------------------------- release and step without reaction

def variance_tube(t, zeros=400):
    """Variance of a uniform release in the tube (Eqs. A25-A27; eigenvalues are squared zeros of J1)."""
    mu = jn_zeros(1, zeros) ** 2
    b2 = (8 / mu) ** 2
    return float(2 * np.sum(b2 / mu ** 2 * (mu * t + np.expm1(-mu * t))))


def variance_wave(t, k=PRINTED):
    """Variance of a uniform release in the wave model."""
    return float(2 * k.De * k.tau * (t / k.tau + np.expm1(-t / k.tau)))


def moments(A, B, t):
    """Second and third moment about the mean speed of ``y_t = A y - B y_x`` from a uniform release."""
    n = len(A)
    M = np.zeros((4 * n, 4 * n))
    for q in range(4):
        M[q * n:(q + 1) * n, q * n:(q + 1) * n] = A
        if q:
            M[q * n:(q + 1) * n, (q - 1) * n:q * n] = q * B
    y = expm(M * t)[:, 0]
    return y[2 * n], y[3 * n]


def skewness(t, k=None, profile="parabola"):
    """Skewness of the cross-section mean: the tube (``k`` None) or the wave model with constants ``k``."""
    if k is None:
        S, W, _, _ = legendre_system(24, profile)
        m2, m3 = moments(-S, W, t)
    else:
        m2, m3 = moments(np.array([[0, 0], [0, -1 / k.tau]]), np.array([[0, 1], [k.De / k.tau, k.ua]]), t)
    return m3 / m2 ** 1.5


@lru_cache(None)
# codehealth: allow params -- cache key of a mode set
def _front_modes(index, N, reach=10.5, first=0.015, ratio=1.35):
    """Fourier modes shared by all times in ``first ratio^index <= t < first ratio^(index + 1)``."""
    t_low = first * ratio ** index
    period = 2.05 * t_low * ratio
    S, W, _, _ = legendre_system(N)
    count = int(np.ceil((reach / t_low) ** 2 * period / (2 * np.pi))) + 40
    q = 2 * np.pi * np.arange(1, count + 1) / period
    lam, weight = np.empty((count, N), complex), np.empty((count, N), complex)
    e0 = np.eye(N)[:, :1].astype(complex)
    for i in range(0, count, 200):
        lam[i:i + 200], V = np.linalg.eig(-S - 1j * q[i:i + 200, None, None] * W)
        y = np.linalg.solve(V, np.broadcast_to(e0, (len(V), N, 1)))[..., 0]
        weight[i:i + 200] = V[:, 0] * y
    return period, q, lam, weight


class TubeFront:
    """Distribution ``F(y, t)`` of a release in the tube, ``y = x - t``, as a Fourier series, ``t >= 0.015``.

    No fluid moves faster than ``ubar`` relative to the mean, so ``F`` is 0 below ``-t`` and 1 above ``t``
    and any period longer than ``2 t`` is exact. A step has ``cbar = 1 - F(x - t)``.
    """

    def __init__(self, t, N=None):
        index = int(np.floor(np.log(t / 0.015) / np.log(1.35) + 1e-12))
        if index < 0:
            raise ValueError("the series is set up for t >= 0.015")
        self.t = t
        self.period, self.q, lam, weight = _front_modes(index, N or (44 if index < 4 else 32))
        self.hat = np.sum(weight * np.exp(lam * t), axis=1)
        self._seen = {}

    def __call__(self, y):
        y = np.atleast_1d(y)
        if len(y) < 100:
            return self._sum(y)
        key = (len(y), y[0], y[-1])                           # uniform grids: kept, since every model is judged on them
        if key not in self._seen:
            self._seen[key] = self._sum(y)
        return self._seen[key]

    def _sum(self, y):
        z = np.clip(y, -self.t, self.t)
        E = np.exp(1j * np.outer(z, self.q)) - np.exp(-1j * self.t * self.q)
        return (z + self.t + 2 * (E @ (self.hat / (1j * self.q))).real) / self.period


class WaveFront:
    """The same distribution for Eqs. 21-22: two jumps and a Bessel-function part between them."""

    def __init__(self, t, k=PRINTED):
        self.t, self.tau = t, k.tau
        self.vp, self.vm, self.pp, self.pm = k.streams()
        self.jump_slow = self.pm * np.exp(-self.pp * t / k.tau)
        self.jump_fast = self.pp * np.exp(-self.pm * t / k.tau)
        self.places = (-self.vm * t, self.vp * t)

    def density(self, t1):
        """Density of the time ``t1`` spent in the fast stream, jumps left out."""
        a, b = self.pm / self.tau, self.pp / self.tau         # rates of leaving the fast and the slow stream
        t2 = self.t - t1
        z = 2 * np.sqrt(a * b * t1 * t2)
        ratio = np.where(z > 1e-9, ive(1, z) / np.maximum(z, 1e-300), 0.5)
        return np.exp(z - a * t1 - b * t2) * ((self.pp * a + self.pm * b) * ive(0, z)
                                              + 2 * a * b * (self.pp * t1 + self.pm * t2) * ratio)

    def __call__(self, y, side=1):
        """``side`` = +1 or -1: value just right or just left of a jump."""
        y = np.atleast_1d(y)
        x, w = leggauss(48)
        top = np.clip((y + self.vm * self.t) / (self.vp + self.vm), 0, self.t)
        smooth = 0.5 * top * (self.density(0.5 * top[:, None] * (x + 1)) @ w)
        e = side * 1e-13
        return smooth + self.jump_slow * (y + e >= self.places[0]) + self.jump_fast * (y + e >= self.places[1])


class TaylorFront:
    """Eq. 1 without reaction on an open line."""

    places = ()

    def __init__(self, t, k=PRINTED):
        self.t, self.De = t, k.De

    def __call__(self, y, side=1):
        return 0.5 * erfc(-np.atleast_1d(y) / np.sqrt(4 * self.De * self.t))


@lru_cache(None)
def tube_front(t):
    """Cached tube front, one per time."""
    return TubeFront(t)


def worst_point(front, truth, De=PRINTED.De):
    """Largest distance between two step curves, both sides of each jump included."""
    t = truth.t
    Y = max(t, 7 * np.sqrt(2 * De * t))
    y = np.linspace(-Y, Y, 1201)
    v = np.abs(front(y) - truth(y))
    i = int(np.argmax(v))                                     # start of the bounded search, not a result
    o = minimize_scalar(lambda z: -abs(front(z) - truth(z)).item(), bounds=(y[max(i - 1, 0)], y[min(i + 1, 1200)]),
                        method="bounded", options={"xatol": 1e-9})
    at_jumps = [abs(front(p, s) - truth(p)).item() for p in front.places for s in (1, -1)]
    return max([-o.fun, v[i], *at_jumps])


def area_between(front, truth, De=PRINTED.De):
    """Integral over x of the distance between two step curves, split at jumps and at the support."""
    t = truth.t
    Y = max(t, 8 * np.sqrt(2 * De * t))
    edges = sorted({-Y, -t, 0.0, t, Y, *front.places})
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a > 1e-12:
            y = np.linspace(a + 1e-12, b - 1e-12, 801)
            total += np.trapezoid(np.abs(front(y) - truth(y)), y)
    return float(total)


# codehealth: allow params -- point, response and its smooth pieces
def laplace_of_front(K, x, front, pieces, n=14):
    """``K int exp(-K t) cbar_step(x, t) dt``: the steady area mean at ``x`` that the step response implies.

    ``pieces`` are the ends of the smooth parts of the response in ``t``: 0 before the first, 1 after the last.
    """
    g, w = leggauss(n)
    total = 0.0
    for a, b in zip(pieces[:-1], pieces[1:]):
        for t, q in zip(a + 0.5 * (b - a) * (g + 1), 0.5 * (b - a) * w):
            total += K * q * np.exp(-K * t) * (1 - front(float(t))(x - t).item())
    return total + np.exp(-K * pieces[-1])


# ---------------------------------------------------------------- studies: claim values from one configuration

@dataclass(frozen=True)
class Config:
    """Everything a break row can change. The defaults are the page's results."""

    wave: Constants = PRINTED                                 # Eqs. 21-22
    rival: Constants = PRINTED                                # Eq. 22 without its flux derivatives, with Eq. 2
    taylor: Constants = TAYLOR                                # Eqs. 1-2
    wave_fv: Constants = None                                 # finite-volume wave model only (None: as ``wave``)
    disp_fv_De: float = 1.0                                   # factor on D_e, finite-volume Eqs. 1-2 only
    alternative_ua: float = 0.0                               # the ua that C12 compares with
    closure_nu: int = 1
    closure_velocity: str = "mean"
    tube_nu: int = 1
    tube_limiter: object = vanleer
    wave_limiter: object = vanleer
    disp_limiter: object = vanleer
    fv_refined_sign: int = 1                                  # factor on the Eq. 42 term, finite volumes only
    levels: tuple = (0, 1, 2)                                 # finite-volume grids
    area_mean: bool = False                                   # judge the fast limits on the area mean
    refit_truth: str = "tube"                                 # what D_e is fitted to
    profile: str = "parabola"                                 # velocity profile of the moment study
    steady_read: str = "mean"                                 # steady value the Laplace link is compared with
    modes: tuple = (40, 28, 32)                               # Legendre modes: first order, second order, front


C0 = Config()
KS = tuple(float(K) for K in np.geomspace(0.1, 1e5, 25))      # rate constants of the first-order scan
K_TABLE = (1.0, 5.0, 50.0, 500.0, 1e5, np.inf)
K_FV = (5.0, 50.0, 500.0)
TIMES12 = tuple(float(t) for t in np.geomspace(0.03, 3, 12))
BANDS = (10, 5, 3, 2, 1)                                      # settling bands of A2.3, %


def tag(K):
    """Name of a rate constant in a claim."""
    return "limit" if np.isinf(K) else f"K{K:g}"


def everywhere(cfg, **change):
    """``cfg`` with constants changed in all three one-dimensional models."""
    return replace(cfg, wave=replace(cfg.wave, **change), rival=replace(cfg.rival, **change),
                   taylor=replace(cfg.taylor, **change))


def _of(cfg, kind):
    return {"wave": cfg.wave, "norate": cfg.wave, "norate_mean": cfg.wave, "wave_mean": cfg.wave, "ua0": replace(cfg.wave, ua=0.0),
            "rateonly": cfg.rival, "rateonly_semiinf": cfg.rival, "plug": PRINTED}.get(kind, cfg.taylor)


# codehealth: allow params -- configuration, model, rate constant
def _err(cfg, kind, K, **options):
    return max_error("wave" if kind == "ua0" else kind, K, _of(cfg, kind), **options)[0]


def study_closure(cfg):
    """C1, C2 and the coefficient of Eq. 42 from the radial solve."""
    ns = (50, 100, 200)
    runs = {n: closure(n, cfg.closure_nu, cfg.closure_velocity) for n in ns}
    k, coeff = runs[200]
    vp, vm, _, _ = cfg.wave.streams()
    tau = observed_orders(lambda n: runs[n][0].tau, ns)
    other = closure(200, cfg.closure_nu, cfg.closure_velocity, border=30.0)[0]
    return {"c1_De_gap": abs(k.De / PRINTED.De - 1), "c1_tau_gap": abs(k.tau / PRINTED.tau - 1),
            "c1_ua_gap": abs(k.ua / PRINTED.ua - 1), "c1_tau_order": float(tau["orders"][-1]),
            "c2_u_fast": 1 + vp, "c2_u_slow": 1 - vm,
            "c14_coeff_direct": coeff, "c14_coeff_printed": cfg.wave.tau / cfg.wave.v1,
            "c14_sign": coeff / (cfg.wave.tau / cfg.wave.v1),
            "_closure": k, "_tau_values": [runs[n][0].tau for n in ns],
            "_closure_floor": abs(k.tau - other.tau) / abs(runs[200][0].tau - runs[100][0].tau)}


def _reference(kind, K, n, cfg):
    """Second route for the finite-volume outlets."""
    Da = np.array(DAS)
    if kind == "tube":
        return tube(K).cup(Da) if n == 1 else second_tube(K)(Da)
    return wave_outlet(K, Da, cfg.wave) if n == 1 else _second_wave(K, cfg.wave)(Da)


def _dispersed_reference(K, n, k, near):
    """Second route for Eqs. 1-2: the closed form, or the upstream march inverted near the value ``near``."""
    Da = np.array(DAS)
    if n == 1:
        return dispersion_outlet(K, Da, k)
    out = []
    for target, c in zip(Da, near):
        d0, d1 = dispersion_second(K, c, k), dispersion_second(K, c * (1 + 1e-4), k)
        out.append(c + (target - d0) * 1e-4 * c / (d1 - d0))
    return np.array(out)


@lru_cache(None)
def _second_wave(K, k, refined=0):
    return wave_second(K, k, refined)


@lru_cache(None)
# codehealth: allow params -- cache key of one refinement ladder
def fv_case(kind, K, n, k, levels, options, start=1.0):
    """Outlets on the three grids and their Richardson limit (second order)."""
    v = [fv_outlets(kind, K, n, level, k, start, **dict(options)) for level in levels]
    return v, v[2] + (v[2] - v[1]) / 3


def _fv(cfg, kind):
    """Gap, self-convergence orders, orders against the second route, and round-off companion."""
    k = {"tube": PRINTED, "wave": cfg.wave_fv or cfg.wave, "disp": cfg.taylor, "rival": cfg.rival}[kind]
    name = kind if kind in ("tube", "wave") else "dispersed"
    options = {"tube": (("nu", cfg.tube_nu), ("limiter", cfg.tube_limiter)), "wave": (("limiter", cfg.wave_limiter),)}
    options = options.get(kind, (("limiter", cfg.disp_limiter),))
    gap, orders, ref_orders, step, limits = [], [], [], [], {}
    for n in (1, 2):
        for K in K_FV:
            solved = replace(k, De=k.De * cfg.disp_fv_De) if name == "dispersed" else k
            v, rich = fv_case(name, K, n, solved, cfg.levels, options)
            ref = _reference(kind, K, n, cfg) if name == kind else _dispersed_reference(K, n, k, rich)
            limits[n, K] = rich
            gap.append(np.abs(rich - ref))
            step.append(np.abs(v[2] - v[1]))
            if np.all(step[-1] > 0):
                table = dict(zip((1, 2, 4), v))
                orders.append([observed_orders(lambda f: table[f][i], (1, 2, 4))["orders"][-1] for i in range(len(DAS))])
                ref_orders.append(np.log2(np.abs((v[1] - ref) / (v[2] - ref))))
    out = {"gap": float(np.max(gap)), "finest": float(np.max([np.abs(s) for s in step])) / 3, "limits": limits,
           "step": np.array(step)}
    if orders:
        out.update(lo=float(np.min(orders)), hi=float(np.max(orders)), ref_lo=float(np.min(ref_orders)),
                   ref_hi=float(np.max(ref_orders)))
    return out


def study_fv_tube(cfg):
    """C3: the finite-volume tube against the spectral tube."""
    r = _fv(cfg, "tube")
    options = (("nu", cfg.tube_nu), ("limiter", cfg.tube_limiter))
    again = fv_outlets("tube", K_FV[-1], 2, cfg.levels[-1], start=0.5, **dict(options))
    first = fv_case("tube", K_FV[-1], 2, PRINTED, cfg.levels, options)[0]
    floor = np.max(np.abs(again - first[2]))
    out = {"c3_gap": r["gap"], "c3_floor_ratio": float(np.min(np.abs(first[2] - first[1])) / max(floor, 1e-15)),
           "_c3_floor": float(floor), "_c3_finest": r["finest"]}
    if "lo" in r:
        out.update(c3_order_min=r["lo"], c3_order_max=r["hi"], c3_ref_order_min=r["ref_lo"], c3_ref_order_max=r["ref_hi"])
    return out


def study_fv_wave(cfg):
    """C4: the finite-volume streams against two exponentials or an implicit march."""
    r = _fv(cfg, "wave")
    options = (("limiter", cfg.wave_limiter),)
    k = cfg.wave_fv or cfg.wave
    again = fv_outlets("wave", K_FV[-1], 2, cfg.levels[-1], k, start=0.5, **dict(options))
    first = fv_case("wave", K_FV[-1], 2, k, cfg.levels, options)[0]
    floor = np.max(np.abs(again - first[2]))
    out = {"c4_gap": r["gap"], "c4_floor_ratio": float(np.min(np.abs(first[2] - first[1])) / max(floor, 1e-15)),
           "_c4_floor": float(floor)}
    if "lo" in r:
        out.update(c4_order_min=r["lo"], c4_order_max=r["hi"], c4_ref_order_min=r["ref_lo"], c4_ref_order_max=r["ref_hi"])
    return out


def study_fv_second(cfg):
    """C13 and the gaps of the two dispersion models, all from finite volumes."""
    r = {m: _fv(cfg, m) for m in ("tube", "wave", "disp", "rival")}
    e = {m: np.concatenate([r[m]["limits"][2, K] - r["tube"]["limits"][2, K] for K in K_FV]) for m in ("wave", "disp", "rival")}
    lead = np.abs(e["disp"]) - np.abs(e["wave"])
    lead_r = np.abs(e["rival"]) - np.abs(e["wave"])
    return {"c4_disp_gap": max(r["disp"]["gap"], r["rival"]["gap"]),
            "c13_wave_closer": int(np.sum(lead > 0)), "_c13_margin": float(np.min(np.abs(lead))),
            "c13_wave_max": float(np.max(np.abs(e["wave"]))), "c13_disp_max": float(np.max(np.abs(e["disp"]))),
            "c13_wave_closer_than_rival": int(np.sum(lead_r > 0)), "_c13_margin_r": float(np.min(np.abs(lead_r))),
            "_c13": e, "_c13_tube": np.concatenate([r["tube"]["limits"][2, K] for K in K_FV])}


def study_errors(cfg):
    """The term-by-term table, C5, C6, C21 and C23."""
    out = {}
    for kind in ("disp", "rateonly", "norate", "wave"):
        for K in K_TABLE:
            out[f"t_{kind}_{tag(K)}"] = _err(cfg, kind, K)
    e = {m: np.array([_err(cfg, m, K) for K in KS]) for m in ("wave", "disp", "rateonly", "plug", "norate", "ua0")}
    rise = np.diff(e["wave"])
    out.update(c5_max=float(e["wave"].max()), c5_rising=int(np.sum(rise > 0)), _c5_margin=float(np.min(np.abs(rise))),
               c6_ratio_min=float(np.min(e["disp"] / e["wave"])), c6_disp_K500=_err(cfg, "disp", 500.0),
               c21_max=float(e["rateonly"].max()), _scan=e)
    out["c23_wave"] = max(relative_error("wave", K, cfg.wave) for K in KS)
    out["c23_rival"] = max(relative_error("rateonly", K, cfg.rival) for K in KS)
    out["c23_disp"] = max(relative_error("disp", K, cfg.taylor) for K in KS)
    return out


def study_relative(cfg):
    """Errors relative to the outlet: where the rate in the coefficient passes Eqs. 1-2, and the values at K = 5.

    Counted for tube outlets above 1 % of the feed, and the crossing also for outlets above 10 %.
    """
    out = {f"rel_{name}_K5": relative_error(kind, 5.0, _of(cfg, kind))
           for name, kind in (("disp", "disp"), ("rival", "rateonly"), ("wave", "wave"))}
    for pct, floor in ((1, 0.01), (10, 0.1)):
        r = crossings(lambda K: relative_error("rateonly", K, cfg.rival, floor)
                      - relative_error("disp", K, cfg.taylor, floor), 1, 500, 13, 1e-7)
        if len(r) == 1:
            out[f"K_rel_{pct}pct"] = r[0]
    return out


def study_limits(cfg):
    """C7, C9: closed limits of a fast reaction."""
    k, out = np.inf, {}
    for kind in ("wave", "disp", "plug", "ua0", "rateonly"):
        out[f"c7_{kind}"], out[f"c7_{kind}_Da"] = max_error("wave" if kind == "ua0" else kind, k, _of(cfg, kind),
                                                            area_mean=cfg.area_mean)
    off = replace(cfg.wave, rate=0.0)
    out["c9_unreacted"] = off.De / (off.tau * (1 + off.ua))
    out["c9_K1e5_Da40"] = float(wave_outlet(1e5, 40.0, off))
    out["_c9_limit"] = float(wave_outlet(k, 1e4, off))
    return out


def study_roots(cfg):
    """C8, C12 and the rate constants at which an error passes 1 %."""
    def lead(a, b):
        return lambda K: _err(cfg, a, K) - _err(cfg, b, K)

    def alternative(K):
        return _err(cfg, "wave", K) - max_error("wave", K, replace(cfg.wave, ua=cfg.alternative_ua))[0]

    found = {"c8_K_plug": crossings(lead("disp", "plug"), 20, 1000), "c12_K_ua0": crossings(alternative, 5, 5000),
             "K_norate_disp": crossings(lead("norate", "disp"), 0.3, 50)}
    for m in ("disp", "rateonly", "wave"):
        found[f"K_1pct_{m}"] = crossings(lambda K: _err(cfg, m, K) - 0.01, 0.1, 1e5)
    def share_first(K):                                       # share of the gain from the rate term switched on first
        return (_err(cfg, "disp", K) - _err(cfg, "rateonly", K)) / (_err(cfg, "disp", K) - _err(cfg, "wave", K))

    found["K_share_half"] = crossings(lambda K: share_first(K) - 0.5, 1, 500)
    out = {"c8_count": len(found["c8_K_plug"]), "c12_count": len(found["c12_K_ua0"]),
           "share_first_K1": share_first(1.0),
           "share_last_K1": (_err(cfg, "norate", 1.0) - _err(cfg, "wave", 1.0))
           / (_err(cfg, "disp", 1.0) - _err(cfg, "wave", 1.0))}
    out.update({name: r[0] for name, r in found.items() if len(r) == 1})
    return out


def study_refit(cfg):
    """C10, C11: a dispersion coefficient fitted to the tube; and the best ua."""
    def scaled(f):
        return replace(cfg.taylor, De=cfg.taylor.De * float(f))

    def truth(K, Da):
        return {"tube": tube(K).cup, "disp": lambda x: dispersion_outlet(K, x, cfg.taylor),
                "wave": lambda x: wave_outlet(K, x, cfg.wave)}[cfg.refit_truth](Da)

    def misfit(K, f):
        scan = truth(K, LENGTHS)
        return peak(lambda Da: np.abs(dispersion_outlet(K, Da, scaled(f)) - (scan if len(Da) == len(LENGTHS) else truth(K, Da))),
                    LENGTHS)[0]

    out, needed, endless = {}, [], []
    for K in (5.0, 50.0, 500.0):
        for store, semi in ((needed, False), (endless, True)):
            r = crossings(lambda f: float(dispersion_outlet(K, 1.0, scaled(f), semi) - truth(K, 1.0)), 1e-3, 5)
            store.append(r[0] if len(r) == 1 else np.nan)
        out[f"c10_needed_K{K:g}"], out[f"_c10_endless_K{K:g}"] = needed[-1], endless[-1]
        if cfg.refit_truth != "disp":                         # fitted to itself the error is zero
            e, f = peak(lambda q: 1 - np.array([misfit(K, z) for z in np.atleast_1d(q)]), np.geomspace(3e-3, 10, 41), xtol=1e-6)
            out[f"c10_best_K{K:g}"], out[f"_c10_best_De_K{K:g}"] = 1 - e, f
    out["c10_falls"] = int(np.sum(np.diff(needed) < -0.05))
    if cfg.refit_truth == "disp":
        return out
    kr = [float(K) for K in np.geomspace(0.5, 50, 13)]

    e, out["c11_De"] = peak(lambda q: 1 - np.array([max(misfit(K, z) for K in kr) for z in np.atleast_1d(q)]),
                            np.geomspace(5e-3, 10, 41), xtol=1e-6)
    out["c11_best"] = 1 - e
    out["_c11_wave"] = max(_err(cfg, "wave", K) for K in kr)
    out["_c11_rival"] = max(_err(cfg, "rateonly", K) for K in kr)
    out["c11_ratio"] = out["c11_best"] / out["_c11_wave"]
    return out


def study_ua(cfg):
    """The ua that gives the smallest largest error over the 25 rate constants, ``D_e`` and ``tau`` kept."""
    e, u = peak(lambda q: 1 - np.array([max(max_error("wave", K, replace(cfg.wave, ua=float(z)))[0] for K in KS)
                                        for z in np.atleast_1d(q)]), np.linspace(-0.6, 0.6, 25), log=False, xtol=1e-5)
    return {"ua_best_error": 1 - e, "ua_best": u}


def study_readings(cfg):
    """Area mean instead of mixing cup, and an endless tube instead of the outlet condition of Eq. 2."""
    out = {}
    for K in (5.0, 50.0, 500.0, np.inf):
        for name, kind in (("wave", "wave_mean"), ("disp", "disp"), ("rateonly", "rateonly")):
            out[f"mean_{name}_{tag(K)}"] = max_error(kind, K, _of(cfg, kind), area_mean=True)[0]
    for name, kind in (("disp", "disp"), ("rateonly", "rateonly"), ("norate", "norate_mean"), ("wave", "wave_mean")):
        out[f"mean_{name}_{tag(1e5)}"] = max_error(kind, 1e5, _of(cfg, kind), area_mean=True)[0]
    out["mean_wave_limit_Da"] = max_error("wave_mean", np.inf, cfg.wave, area_mean=True)[1]
    out["endless_disp_K1e5"] = _err(cfg, "semiinf", 1e5)
    out["endless_rateonly_max"] = max(_err(cfg, "rateonly_semiinf", K) for K in KS)
    return out


def study_second(cfg):
    """C22: second-order rate, largest error over Da = 0.02 to 12."""
    @lru_cache(None)
    def pair(K):
        return second_max(K, "wave", cfg.wave), second_max(K, "rateonly", cfg.rival)

    out = {}
    for K in (1.0, 5.0, 50.0, 500.0):
        (out[f"o2_wave_K{K:g}"], a), (out[f"o2_rival_K{K:g}"], b) = pair(K)
        out[f"o2_disp_K{K:g}"], c = second_max(K, "disp", cfg.taylor)
        out[f"_o2_Da_K{K:g}"] = (a, b, c)
    r = crossings(lambda K: pair(K)[0][0] - pair(K)[1][0], 1, 500, 9, 1e-6)
    out["c22_count"] = len(r)
    out["c22_slow"] = out["o2_rival_K5"] / out["o2_wave_K5"]
    out["c22_fast"] = max(out[f"o2_rival_K{K}"] / out[f"o2_wave_K{K}"] for K in (50, 500))
    if len(r) == 1:
        out["c22_K"] = r[0]
    return out


@lru_cache(None)
def _fine_tube(K):
    return tube_second(K, 4.0, N=24, rtol=1e-11, atol=1e-15)


@lru_cache(None)
def _refined_wave(K, k, refined):
    return wave_second(K, k, refined, 4.0, rtol=1e-11, atol=1e-15, method="DOP853")


def refined_error(K, Da, refined, k=PRINTED):
    """Outlet error of Eqs. 41-42 with the printed sign (+1) or the reversed one (-1)."""
    return float(_refined_wave(K, k, refined)(Da) - _fine_tube(K)(Da))


def study_eq42(cfg):
    """C14: order in K of the error of Eqs. 41-42 at Da = 4 with either sign, and the count over 20 points."""
    Ks = (0.25, 0.5, 1.0, 2.0)
    e = {s: np.array([abs(refined_error(K, 4.0, s, cfg.wave)) for K in Ks]) for s in (1, -1)}
    o = {s: np.log2(e[s][1:] / e[s][:-1]) for s in e}
    lead = np.array([[abs(refined_error(K, Da, 1, cfg.wave)) / abs(refined_error(K, Da, -1, cfg.wave)) - 1
                      for Da in DAS] for K in (1.0, 2.0, 5.0, 50.0, 500.0)])
    fv = []
    for sign in (1, -1):                                      # Eqs. 41-42 as streams against the march
        cup = [WaveStreams(0.8, nx, cfg.wave, sign * cfg.fv_refined_sign).solve(PowerRate(5.0, 2))[nx // 4::nx // 4]
               for nx in (200, 400)]
        fv.append(cup[1] + (cup[1] - cup[0]) / 3 - _refined_wave(5.0, cfg.wave, sign)(np.array(DAS)))
    return {"c14_fv_gap": float(np.max(np.abs(fv))), "c14_minus_order_min": float(o[-1].min()), "c14_plus_order_max": float(o[1].max()),
            "c14_minus_closer": int(np.sum(lead > 0)), "_c14_margin": float(np.min(np.abs(lead))),
            "_c14_e": e, "_c14_o": o, "_c14_lead": lead}


def study_moments(cfg):
    """C15, C16, C17 and the two long-time identities."""
    k, out = cfg.wave, {}
    ts = np.geomspace(0.002, 0.8, 40)
    ratio = np.array([variance_wave(t, k) / variance_tube(t) for t in ts])
    out["c15_min"], out["c15_deficit"] = float(ratio.min()), float(np.min(1 - ratio))
    ts = np.geomspace(0.002, 20, 60)
    lead = np.array([skewness(t, k) / skewness(t, None, cfg.profile) - 1 for t in ts])
    out["c16_lead_min"] = float(lead.min())
    out["c16_tube_max"], out["c16_tube_max_t"] = peak(
        lambda q: np.array([skewness(float(t), None, cfg.profile) for t in np.atleast_1d(q)]), np.geomspace(0.02, 1, 24))
    out["upstream"] = float(TaylorFront(0.1, cfg.taylor)(-0.1).item())     # t = 0.1, the part at x < 0
    out["c16_wave_t0"] = k.ua / np.sqrt(k.De / k.tau)
    mu = jn_zeros(1, 400) ** 2
    out["id_variance"] = abs(PRINTED.De * PRINTED.tau / np.sum((8 / mu) ** 2 / mu ** 2) - 1)
    S, W, _, _ = legendre_system(24)
    growth = moments(-S, W, 6.0)[1] - moments(-S, W, 5.0)[1]
    out["id_third"] = abs(growth / (6 * PRINTED.De * PRINTED.tau * PRINTED.ua) - 1)
    return out


def settling(band, k=PRINTED, Pe=50.0):
    """Time at which the variance grows within ``band`` % of its final rate, axial diffusion included (Pe of A2.3)."""
    return k.tau * np.log(1 / (band / 100 * (1 + 192 / Pe ** 2)))


@lru_cache(None)
def _taylor_scores(t, k):
    F, G = tube_front(t), TaylorFront(t, k)
    return worst_point(G, F, k.De), area_between(G, F, k.De)


def front_scores(t, wave=PRINTED, taylor=TAYLOR):
    """Worst point and area for the wave front and the Taylor front at time ``t``."""
    F, G = tube_front(t), WaveFront(t, wave)
    return (worst_point(G, F), area_between(G, F), *_taylor_scores(t, taylor))


def study_front(cfg):
    """C18 and C19."""
    def lead(t):
        F = tube_front(t)
        return worst_point(WaveFront(t, cfg.wave), F) - _taylor_scores(t, cfg.taylor)[0]

    s = [front_scores(t, cfg.wave, cfg.taylor) for t in TIMES12]
    ratio = np.array([a / b for _, a, _, b in s])
    r = crossings(lead, 0.0151, 3, 14, 1e-7)
    out = {"c18_ratio_max": float(ratio.max()), "_c18": ratio, "c19_count": len(r)}
    if len(r) == 2:
        out["c19_from"], out["c19_to"] = r
    return out


def study_link(cfg, K=5.0, x=0.2):
    """C20: the steady reactor as the Laplace transform of the step response."""
    vp, vm, _, _ = PRINTED.streams()
    steady = tube(K).mean(K * x) if cfg.steady_read == "mean" else tube(K).cup(K * x)
    a = laplace_of_front(K, x, tube_front, (x / 2, x / 2 + 0.15, x / 2 + 0.8))
    b = laplace_of_front(K, x, WaveFront, (x / (1 + vp), x / (1 - vm)))
    return {"c20_tube_gap": abs(a / steady - 1), "c20_wave_gap": abs(b / wave_outlet(K, K * x, cfg.wave, mean=True) - 1),
            "_c20": a}


def study_modes(cfg):
    """Truncation of the Legendre basis: the page's number of modes against more."""
    a, b, c = cfg.modes
    first = max(np.max(np.abs(tube(K, a).cup(LENGTHS) - tube(K, 56).cup(LENGTHS))) for K in KS)
    Da = np.geomspace(0.02, 12, 60)
    second = np.max(np.abs(tube_second(500.0, N=b)(Da) - tube_second(500.0, N=40, rtol=1e-10, atol=1e-13)(Da)))
    y = np.linspace(-0.06, 0.06, 301)
    front = np.max(np.abs(TubeFront(0.06, c)(y) - TubeFront(0.06, 44)(y)))
    return {"modes_first": float(first), "modes_second": float(second), "modes_front": float(front)}


def study_reuse(cfg):
    """The saturating rate of the Reuse section: largest error of the wave model at the four outlets."""
    out = {}
    for b in (1.0,):
        e = []
        for K in K_FV:
            rate, L, v = SaturatingRate(K, b), DAS[-1] / K, []
            for f in (1, 2):
                t = ResolvedTube(L, 80 * f, 32 * f).solve(rate)[20 * f::20 * f]
                v.append(WaveStreams(L, 200 * f, cfg.wave).solve(rate)[50 * f::50 * f] - t)
            e.append(np.max(np.abs(v[1] + (v[1] - v[0]) / 3)))
        out[f"reuse_b{b:g}"], out[f"_reuse_b{b:g}"] = float(max(e)), e
    return out


def study_settling(cfg, reference):
    """C17: settling times against those of A2.3 (``reference``: band in % to time)."""
    d = [settling(b, cfg.wave) / reference[b] - 1 for b in BANDS]
    return {"c17_low": float(min(d)), "c17_high": float(max(d)),
            "c17_tau_alone": float(cfg.wave.tau * np.log(100 / BANDS[0]) / reference[BANDS[0]] - 1)}


def study_authors(cfg):
    """The limits and the refined curve that Kronberg et al. (1996) report for their comparison."""
    ratio = fig3_ratio(cfg.wave, -1, np.linspace(10, 20, 41))
    Da = np.array([10.0, 15.0, 20.0])
    table = [fig3_ratio(k, sign, Da) for k, sign in ((cfg.wave, -1), (cfg.wave, 1), (replace(cfg.wave, v1=7 / 1558), 1))]
    return {"c24_first": relative_error("wave", np.inf, cfg.wave), "c24_second": relative_error_second_limit(cfg.wave),
            "c25_fig3_dev": float(np.max(np.abs(ratio - 1))), "_c25_table": table}


STUDIES = {"closure": study_closure, "fv_tube": study_fv_tube, "fv_wave": study_fv_wave, "fv_second": study_fv_second,
           "errors": study_errors, "relative": study_relative, "limits": study_limits, "roots": study_roots, "refit": study_refit, "ua": study_ua,
           "readings": study_readings, "second": study_second, "eq42": study_eq42, "moments": study_moments,
           "front": study_front, "link": study_link, "modes": study_modes, "reuse": study_reuse, "authors": study_authors}


def run(cfg, names):
    """Merge the named studies for one configuration."""
    out = {}
    for name in names:
        out.update(STUDIES[name](cfg))
    return out


def check_rows(B):
    """Every row of data/check_values.csv from the page's functions; ``B`` holds the default studies."""
    P, inf = PRINTED, np.inf
    vp, vm, pp, pm = P.streams()
    x, w = leggauss(20)
    s, w = 0.5 * (x + 1), 0.5 * w
    g1 = -(1 / 3 - s + s ** 2 / 2) / 4                        # under Eq. 10
    dev = 1 - 2 * s
    De = -np.sum(w * dev * g1)
    tau = np.sum(w * g1 ** 2) / De
    cube = np.sum(w * g1 ** 3)
    v1 = np.sum(w * g1 ** 2) * De / cube
    R = {"De": De, "tau": tau, "ua": np.sum(w * dev * g1 ** 2) / (De * tau), "v1": v1, "mean_g1_cubed": cube,
         "eq42_quadratic_coeff_derived": -cube / De ** 2, "eq42_quadratic_coeff_printed": tau / v1,
         "u_fast": 1 + vp, "u_slow": 1 - vm, "p_fast": pp, "p_slow": pm, "graetz_kummer_K50_Da1": tube(50.0).cup(1.0)}
    for K in (0.5, 5.0, 50.0, 500.0):
        for Da in DAS:
            t = f"K{K:g}_Da{Da:g}"
            R["tube_cup_" + t], R["wave_cup_" + t] = tube(K).cup(Da), wave_outlet(K, Da)
            R["disp_cup_" + t], R["rateonly_cup_" + t] = dispersion_outlet(K, Da), dispersion_outlet(K, Da, P)
    for K in (1.0, 5.0, 15.0, 50.0, 100.0, 500.0, 5000.0):
        for m in ("wave", "disp", "plug", "norate", "ua0", "semiinf", "rateonly"):
            R[f"maxerr_{m}_K{K:g}"] = _err(C0, m, K)
    for K in (5.0, 50.0, 500.0):
        R[f"maxerr_wave_area_mean_K{K:g}"] = B[f"mean_wave_K{K:g}"]
    for m in ("wave", "disp", "plug", "rateonly"):
        R[f"limit_maxerr_{m}"], R[f"limit_maxerr_{m}_at_Da"] = max_error(m, inf, _of(C0, m))
    R["limit_maxerr_ua0"], R["limit_maxerr_wave_area_mean"] = B["c7_ua0"], B["mean_wave_limit"]
    R.update(K_ua0_equals_printed_ua=B["c12_K_ua0"], K_disp_equals_plug=B["c8_K_plug"], K_disp_error_1pct=B["K_1pct_disp"],
             K_wave_error_1pct=B["K_1pct_wave"], K_rateonly_error_1pct=B["K_1pct_rateonly"],
             K_norate_equals_disp=B["K_norate_disp"], min_ratio_disp_over_wave=B["c6_ratio_min"],
             max_rel_err_wave_outlet_above_1pct=B["c23_wave"], max_rel_err_rateonly_outlet_above_1pct=B["c23_rival"],
             K_o2_rateonly_equals_wave=B["c22_K"])
    needed = crossings(lambda f: float(dispersion_outlet(1.0, 1.0, replace(TAYLOR, De=P.De * f)) - tube(1.0).cup(1.0)), 0.1, 5)
    R["De_needed_over_De_K1_Da1"] = needed[0]
    for K in (5, 50, 500):
        R[f"De_needed_over_De_K{K}_Da1"] = B[f"c10_needed_K{K}"]
        R[f"o2_maxerr_wave_K{K}"], R[f"o2_maxerr_rateonly_K{K}"] = B[f"o2_wave_K{K}"], B[f"o2_rival_K{K}"]
    R["best_single_De_over_De_K0.5_50"], R["best_single_De_maxerr"] = B["c11_De"], B["c11_best"]
    big = 0.0
    for K in (1.0, 5.0, 50.0, 500.0):
        e, v = _fine_tube(K), _second_wave(K, P)
        d = fv_case("dispersed", K, 2, TAYLOR, C0.levels, (("limiter", vanleer),))[1]
        r = fv_case("dispersed", K, 2, P, C0.levels, (("limiter", vanleer),))[1] if K > 1 else d
        for i, Da in enumerate(DAS):
            t = f"o2_K{K:g}_Da{Da:g}"
            R["tube_cup_" + t], R["wave_cup_" + t], R["disp_cup_" + t] = float(e(Da)), float(v(Da)), d[i]
            R["rateonly_cup_" + t] = r[i]
            big = max(big, abs(float(v(Da) - e(Da))))
            if K <= 5:
                R["err_eq41_42_printed_" + t] = refined_error(K, Da, 1)
                R["err_eq41_42_minus_" + t] = refined_error(K, Da, -1)
    R["o2_max_err_wave_on_table"] = big
    R["var_ratio_wave_t0"] = P.De / P.tau / np.sum(w * dev ** 2)    # variances of the velocities themselves
    R["skew_wave_t0"] = B["c16_wave_t0"]
    for t in (0.02, 0.1, 0.2, 0.5, 1.0):
        n = f"_t{t:g}"
        R["var_tube" + n], R["var_wave" + n] = variance_tube(t), variance_wave(t)
        R["var_disp_over_tube" + n] = 2 * P.De * t / variance_tube(t)
        R["skew_tube" + n], R["skew_wave" + n] = skewness(t), skewness(t, P)
    R["skew_tube_max"], R["skew_tube_max_at_t"] = B["c16_tube_max"], B["c16_tube_max_t"]
    R["third_cumulant_rate"] = 6 * P.De * P.tau * P.ua
    for b in BANDS:
        R[f"settle_wave_{b}pct_Pe50"] = settling(b)
    for t in (0.05, 0.1, 0.2, 0.5, 1.0):
        n, front = f"_t{t:g}", WaveFront(t)
        (R["front_sup_wave" + n], R["front_area_wave" + n], R["front_sup_disp" + n],
         R["front_area_disp" + n]) = front_scores(t)
        R["wave_jump_slow" + n], R["wave_jump_fast" + n] = front.jump_slow, front.jump_fast
    R["front_t_disp_better_from"], R["front_t_wave_better_again"] = B["c19_from"], B["c19_to"]
    R["front_area_ratio_max_12_times"] = B["c18_ratio_max"]
    R["disp_upstream_fraction_t0.1"] = float(TaylorFront(0.1)(-0.1).item())      # y = -ubar t is x = 0
    R["laplace_of_front_K5_x0.2_cbar"] = B["_c20"]
    return R

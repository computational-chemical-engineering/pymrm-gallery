"""Models for page J6.8: light, diffusion, reaction and flow in a photocatalytic film.

Lengths inside the layer are measured in light decay lengths (``L`` is the layer thickness in that
unit, ``Lam`` the square root of ``kf / (Deff a^2)`` with ``kf`` the local rate constant at the lit
face and ``a`` the inverse decay length). Lengths in the channel are measured in its height ``H``,
and ``X = D x / (u_mean H^2)``. The light enters the layer from the ``"liquid"`` side or through the
``"support"``. The light intensity is proportional to ``kf`` (intrinsic order 1).

``CoatedChannel`` is the pymrm model: two domains, any rate law, an implicit march along the channel.
``FilmLayer`` is the layer below a stagnant film. ``Graetz`` (Galerkin), the Bessel forms and
``MethodOfLines`` (SciPy, own finite volumes) are second routes and use no pymrm operator.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from numpy.polynomial import Chebyshev
from numpy.polynomial import legendre as leg
from pymrm import (NumJac, checks, construct_div, construct_grad,
                   construct_interface_matrices, newton)
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar
from scipy.special import iv, ive, kv, kve

DECADE = np.log(10.0)


# ---------------------------------------------------------------- the layer alone, first order
def _bessel(z0, zd):
    """Scaled Bessel values at the lit face (z0) and the dark face (zd), and exp(-2 (z0 - zd))."""
    return ([ive(0, z0), ive(1, z0), kve(0, z0), kve(1, z0)],
            [ive(0, zd), ive(1, zd), kve(0, zd), kve(1, zd)], np.exp(-2.0 * (z0 - zd)))


def uptake(Lam, L, side="liquid"):
    """Uptake coefficient of the layer, K_L / (Deff a), for a rate first order in the reactant.

    Light from the liquid side is Eq. 17 with its two terms repaired (times phi^2 / L); light through
    the support is the same derivation with the light reversed.
    """
    z0 = 2.0 * np.asarray(Lam, float)
    zd = z0 * np.exp(-L / 2.0)
    (i0, i1, k0, k1), (j0, j1, m0, m1), e = _bessel(z0, zd)
    if side == "liquid":
        return z0 / 2 * (m1 * i1 - j1 * k1 * e) / (m1 * i0 + j1 * k0 * e)
    return zd / 2 * (i1 * m1 - k1 * j1 * e) / (k1 * j0 * e + i1 * m0)


def order_layer(Lam, L, side="liquid"):
    """Order in light of the layer alone: d ln(uptake) / d ln(light), in closed form.

    The integral of w c^2 has the primitive z^2 (c^2 - (dc/dz)^2) / 2 in the Bessel variable z.
    """
    Lam = np.asarray(Lam, float)
    z0 = 2.0 * Lam
    zd = z0 * np.exp(-L / 2.0)
    (i0, i1, k0, k1), (j0, j1, m0, m1), e = _bessel(z0, zd)
    q, half = uptake(Lam, L, side), np.sqrt(e)
    if side == "liquid":
        dark = half / zd / (m1 * i0 + j1 * k0 * e)      # c at the support, c = 1 at the liquid face
        return (Lam**2 - q**2 - Lam**2 * np.exp(-L) * dark**2) / q
    lit = half / z0 / (k1 * j0 * e + i1 * m0)           # c at the support
    return (Lam**2 * lit**2 - Lam**2 * np.exp(-L) + q**2) / q


def eta_eq17(phi, alpha, delta, fix_prefactor=True, fix_argument=True, gamma=1.0):
    """Eq. 17 (p. 5355), as printed or with one or both terms repaired.

    ``alpha`` and ``delta`` carry units; the printed form depends on which unit is used.
    """
    b = gamma * alpha * delta
    z0, zd = 2 * phi / b, 2 * phi * np.exp(-b / 2) / b
    zk = zd if fix_argument else zd * delta
    num = iv(1, zd) * kv(1, z0) - kv(1, zk) * iv(1, z0)
    den = iv(0, z0) * kv(1, zd) + kv(0, z0) * iv(1, zd)
    return -num / den / (phi if fix_prefactor else delta)


def mean_concentration(Lam, L, side="liquid", weighted=True, n=200):
    """Mean of c / c_surface over the reacting molecules, by Gauss quadrature of the Bessel profile.

    ``weighted=False`` gives the light-weighted mean instead (not weighted with the local rate).
    """
    x, g = leg.leggauss(n)
    s, g = L * (x + 1) / 2, g * L / 2
    dark = s if side == "liquid" else L - s              # distance from the lit face
    z, z0 = 2 * Lam * np.exp(-dark / 2), 2 * Lam
    zd = z0 * np.exp(-L / 2)
    ze, zs = (zd, z0) if side == "liquid" else (z0, zd)  # support, liquid face
    f = lambda v: iv(0, v) * kv(1, ze) + kv(0, v) * iv(1, ze)
    c, w = f(z) / f(zs), np.exp(-dark)
    return float(np.sum(g * w * c * c) / np.sum(g * w * c)) if weighted else float(np.sum(g * w * c) / np.sum(g * w))


def one_root(f, lo, hi, n_scan=64):
    """The single root of ``f`` on [lo, hi]; raises when the scan finds none or several."""
    r = checks.find_roots(f, lo, hi, n_scan=n_scan)
    if len(r["roots"]) != 1 or len(r["failed"]):
        raise ValueError(f"{len(r['roots'])} roots on [{lo:g}, {hi:g}]: {r['message']}")
    return float(r["roots"][0])


def interior_minimum(f, lo, hi, n_scan=200):
    """Minimum of ``f`` on [lo, hi]: a scan with one sign change of its differences, then refined."""
    x = np.linspace(lo, hi, n_scan)
    d = np.sign(np.diff([f(v) for v in x]))
    turn = np.flatnonzero(d[1:] != d[:-1])
    if len(turn) != 1 or d[0] > 0:
        raise ValueError("no single interior minimum")
    r = minimize_scalar(f, bounds=(x[turn[0]], x[turn[0] + 2]), method="bounded", options={"xatol": 1e-9})
    return float(r.x), float(r.fun)


def order_by_differences(f, t, h=0.02):
    """d ln f / dt by five-point central differences."""
    g = lambda e: np.log(f(t + e))
    return float((8 * (g(h) - g(-h)) - g(2 * h) + g(-2 * h)) / (12 * h))


def order_minimum(L, side="support"):
    """Smallest order of the layer alone over the light, Lam from 0.05 to 400."""
    return interior_minimum(lambda v: float(order_layer(np.exp(v), L, side)), np.log(0.05), np.log(400.0))


# ---------------------------------------------------------------- film above the layer, first order
def order_film(Lam, L, Bi, side="liquid"):
    """Order with a stagnant film in series; Bi = km / (Deff a) is on the light decay length."""
    return order_layer(Lam, L, side) / (1.0 + uptake(Lam, L, side) / Bi)


def width(order_of_log_light, lo, hi, window=(0.45, 0.55)):
    """Highest over lowest light with the order inside ``window``; each edge must be crossed once."""
    a = one_root(lambda t: order_of_log_light(t) - window[1], lo, hi)
    b = one_root(lambda t: order_of_log_light(t) - window[0], lo, hi)
    return float(np.exp(b - a))


def biot_for_decade(L=80.0, side="liquid", window=(0.45, 0.55), light_power=1.0, uniform=False):
    """Biot number at which the order stays inside ``window`` over a factor 10 in light.

    The light is Lam^2; ``light_power=2`` is a defect for the break table that reads the width in
    Lam^4. ``uniform=True`` is a thin evenly lit layer, with the Biot number on its thickness.
    """
    def excess(lnBi):
        Bi = np.exp(lnBi)

        def order(t):
            v = np.exp(t / 2)
            if uniform:
                return 0.5 * (1 + 2 * v / np.sinh(min(2 * v, 700.0))) / (1 + v * np.tanh(v) / Bi)
            return float(order_film(v, L, Bi, side))
        return light_power * np.log(width(order, -6.0, 18.0, window)) - DECADE
    return float(np.exp(one_root(excess, np.log(0.3), np.log(3000.0), n_scan=16)))


# ---------------------------------------------------------------- laminar channel, first order, Galerkin
class Graetz:
    """Laminar channel with one uptake wall, by Legendre-Galerkin modes; exact along the channel.

    6 y (1 - y) dc/dX = c_yy, c = 1 at X = 0, dc/dy = kap c at y = 0, no flux at y = 1.
    """

    def __init__(self, N=40):
        x, g = leg.leggauss(N + 8)
        y, g = (x + 1) / 2, g / 2
        norm = np.sqrt(2 * np.arange(N) + 1.0)
        V = leg.legvander(x, N - 1) * norm
        D = np.stack([leg.legval(x, leg.legder(np.eye(N)[k])) if k else 0 * x for k in range(N)], 1) * norm * 2
        f = 6 * y * (1 - y)
        self.M, self.S = V.T @ (V * (g * f)[:, None]), D.T @ (D * g[:, None])
        self.b, self.wall = V.T @ (g * f), norm * (-1.0) ** np.arange(N)
        T = np.eye(N)[:, 1:] / norm[:, None]              # basis that vanishes at the wall
        T[0, :] = (-1.0) ** np.arange(N - 1) / norm[0]
        self.T = T

    def _modes(self, kap):
        lam, U = _symmetric_modes(self.S + kap * np.outer(self.wall, self.wall), self.M)
        return lam, U.T @ self.b, U.T @ self.wall

    def kapp(self, kap, X):
        """-ln(cb) / X: the measured constant times H / D."""
        lam, a, _ = self._modes(kap)
        return float(-np.log(np.sum(a * a * np.exp(-lam * X))) / X)

    def both(self, kap, X):
        """The constant and its order d ln K / d ln kap (reversed-flow convolution)."""
        lam, a, w = self._modes(kap)
        e = np.exp(-lam * X)
        cb = np.sum(a * a * e)
        d = lam[:, None] - lam[None, :]
        near = np.abs(d) < 1e-9
        C = np.where(near, X * e[:, None], (e[None, :] - e[:, None]) / np.where(near, 1.0, d))
        dcb = -(a * w) @ C @ (a * w)
        K = -np.log(cb) / X
        return float(K), float(-dcb * kap / (cb * X * K))

    def sherwood(self, X=None):
        """Length-mean Sherwood number for c = 0 at the wall (``X=None``: the long-channel limit)."""
        lam, U = _symmetric_modes(self.T.T @ self.S @ self.T, self.T.T @ self.M @ self.T)
        if X is None:
            return float(lam[0])
        a = U.T @ (self.T.T @ self.b)
        return float(-np.log(np.sum(a * a * np.exp(-lam * X))) / X)


def _symmetric_modes(S, M):
    """Eigenpairs of S u = lam M u, the eigenvalues refined by one Rayleigh quotient."""
    _, U = eigh(S, M)
    U = U / np.sqrt(np.sum(U * (M @ U), 0))
    return np.sum(U * (S @ U), 0), U


@lru_cache(maxsize=None)
def graetz(N=40):
    """One shared solver (matrices only depend on ``N``)."""
    return Graetz(N)


@lru_cache(maxsize=None)
def channel_curve(X, lo=-14.0, hi=16.0, n=481):
    """Splines of ln K and of the order against ln(kap), both exact at the nodes."""
    v = np.linspace(lo, hi, n)
    K, o = np.array([graetz().both(np.exp(t), X) for t in v]).T
    return CubicSpline(v, np.log(K), extrapolate=False), CubicSpline(v, o, extrapolate=False)


@dataclass(frozen=True)
class Film:
    """A coated channel: lengths in micrometres, ``ratio`` = Deff / D, ``X`` = D x / (u H^2)."""

    H: float = 100.0
    decay: float = 1.0
    ratio: float = 0.045
    L: float = 5.0
    X: float = 0.01
    side: str = "liquid"

    @property
    def B(self):
        """(Deff / D) H / decay length: turns the layer's uptake into kap."""
        return self.ratio * self.H / self.decay

    def order(self, t):
        """Order of -ln(1 - conversion) at ln(light) = t, with light = Lam^2."""
        v = np.exp(np.asarray(t) / 2)
        return channel_curve(self.X)[1](np.log(self.B * uptake(v, self.L, self.side))) * order_layer(v, self.L, self.side)

    def log_rate(self, t):
        """ln K at ln(light) = t."""
        return channel_curve(self.X)[0](np.log(self.B * uptake(np.exp(np.asarray(t) / 2), self.L, self.side)))

    def exact(self, Lam):
        """K and its order from the Galerkin modes, without the spline."""
        K, o = graetz().both(self.B * float(uptake(Lam, self.L, self.side)), self.X)
        return K, o * float(order_layer(Lam, self.L, self.side))

    def half(self):
        """ln(light) at order 1/2; raises unless the order crosses 1/2 once."""
        return one_root(lambda t: float(self.order(t)) - 0.5, *self._range())

    def _range(self):
        t = np.linspace(-14, 24, 381)
        ok = np.isfinite(self.order(t)) & (self.order(t) > 0.02)
        return t[ok][0], t[ok][-1]

    def width(self, window=(0.45, 0.55)):
        """Factor in light over which the order stays inside ``window``."""
        return width(lambda t: float(self.order(t)), *self._range(), window)

    def span(self, decades=1.0):
        """Orders at both ends of a range of light centred on order 1/2, and the best power law.

        For a curve ln K(ln light) whose slope falls steadily, the straight line with the smallest
        largest deviation has the slope of the chord; its misfit is half the largest bulge.
        """
        c, h = self.half(), decades * DECADE / 2
        u = np.linspace(c - h, c + h, 81)
        if np.any(np.diff(self.order(u)) > 1e-9):
            raise ValueError("the order does not fall steadily over the range")
        slope = float(self.log_rate(c + h) - self.log_rate(c - h)) / (2 * h)
        top = one_root(lambda t: float(self.order(t)) - slope, c - h, c + h, n_scan=16)
        bulge = float(self.log_rate(top) - self.log_rate(c - h)) - slope * (top - c + h)
        return dict(low=float(self.order(c - h)), high=float(self.order(c + h)),
                    misfit=float(np.expm1(bulge / 2)), slope=slope, center=c)


# ---------------------------------------------------------------- pymrm: grids and light
def faces(n, length, beta=4.0):
    """Face positions from 0 to ``length``, the smallest cells at 0 (cell ratio about exp(beta))."""
    return length * np.expm1(beta * np.linspace(0, 1, n + 1)) / np.expm1(beta)


def cell_means(f, x):
    """Mean of ``f`` over each cell between the faces ``x`` (six Gauss points)."""
    p, g = leg.leggauss(6)
    a, b = np.minimum(x[:-1], x[1:]), np.maximum(x[:-1], x[1:])
    return (f(a[:, None] + (b - a)[:, None] * (p + 1) / 2) * g / 2).sum(1)


def first_order(c):
    """Rate relative to that at the feed concentration: first order."""
    return c


def saturating(K):
    """Langmuir-Hinshelwood rate c (1 + K) / (1 + K c), with K the adsorption constant times the feed."""
    return lambda c: c * (1 + K) / (1 + K * c)


class CoatedChannel:
    """Porous photocatalytic layer (y < 0) under a laminar channel (y > 0), two domains in one operator.

    Layer:   0 = (Deff / D) c_yy - strength * light(s) * rate(c)
    Channel: v(y) dc/dX = c_yy
    Face y = 0: c and the diffusive flux are continuous. Support and far wall: no flux.

    Parameters
    ----------
    n : int
        Cells in each domain; stretched towards the common face.
    H, thickness, decay : float
        Channel height, layer thickness and light decay length, in one unit of length.
    ratio : float
        Deff / D.
    side : {"liquid", "support"}
        Side from which the light enters the layer.
    rate : callable
        Rate at c (feed = 1) relative to the rate at the feed concentration.
    light : callable, optional
        Light at a distance from the lit face, relative to that face; default exp(-distance / decay).
    velocity : callable, optional
        v(y) / v_mean on 0..1; default 6 y (1 - y).
    light_rule : {"mean", "face"}
        Cell-mean light, or (a defect for the break table) the light at the lit face of each cell.
    flux_ratio : bool
        ``False`` is a defect for the break table: the flux condition without Deff / D.
    """

    def __init__(self, n, H=100.0, thickness=5.0, decay=1.0, ratio=0.045, side="liquid", rate=first_order,
                 light=None, velocity=None, light_rule="mean", flux_ratio=True):
        self.n, self.rate_law = n, rate
        self.scale = ratio * (H / decay) ** 2             # strength = scale * Lam^2
        d = thickness / H
        yl, yc = -faces(n, d)[::-1], faces(n, 1.0)
        shape = (n, 1)
        # Common face, outward normals: (Deff/D) dc0/dn0 + dc1/dn1 = 0 (flux) and c0 - c1 = 0.
        ic = ({"a": (ratio if flux_ratio else 1.0, 1.0), "b": (0.0, 0.0), "d": 0.0},
              {"a": (0.0, 0.0), "b": (1.0, -1.0), "d": 0.0})
        face0, _, face1, _ = construct_interface_matrices((shape, shape), (yl, yc), ic=ic)
        no_flux = {"a": 1.0, "b": 0.0, "d": 0.0}          # support and far wall: dc/dn = 0
        value = {"a": 0.0, "b": 1.0, "d": 1.0}            # common face: c = face value (an unknown)
        g0, _, b0 = construct_grad(shape, yl, bc=(no_flux, value), shapes_d=(None, (1, 1)))
        g1, b1, _ = construct_grad(shape, yc, bc=(value, no_flux), shapes_d=((1, 1), None))
        E0, E1 = sp.eye_array(n, 2 * n, format="csc"), sp.eye_array(n, 2 * n, k=n, format="csc")
        # Laplacians of both domains (nu = 0, Cartesian); constant, assembled once.
        self.A = sp.vstack([ratio * (construct_div(shape, yl, nu=0) @ (g0 @ E0 + b0 @ face0)),
                            construct_div(shape, yc, nu=0) @ (g1 @ E1 + b1 @ face1)], format="csc")
        s = -yl if side == "liquid" else d + yl           # distance from the lit face
        light = light or (lambda x: np.exp(-x / decay))
        w = cell_means(lambda x: light(x * H), s)
        if light_rule == "face":
            w = light(H * np.minimum(s[1:], s[:-1]))
        self.w = np.concatenate([w, np.zeros(n)])[:, None]
        v = cell_means(velocity or (lambda y: 6 * y * (1 - y)), yc)
        self.flow = v * np.diff(yc)                       # share of the flow in each channel cell
        self.m = np.concatenate([np.zeros(n), v])[:, None]
        self.numjac = NumJac((2 * n, 1))

    def strength(self, Lam):
        """kf H^2 / D for a given Lam."""
        return self.scale * Lam**2

    def _reaction(self, c, strength):
        return self.numjac(lambda u: strength * self.w * self.rate_law(u), c)

    def _implicit(self, rhs, h, guess, strength):
        """Solve m u - h (A u - r(u)) = rhs in the channel and A u - r(u) = 0 in the layer."""
        f = np.where(self.m > 0, h, 1.0)
        linear = sp.diags_array(self.m[:, 0], format="csc") - sp.diags_array(f[:, 0], format="csc") @ self.A

        def residual(u):
            r, jr = self._reaction(u, strength)
            jr.data *= f[jr.indices, 0]                   # rows scaled as in the residual
            return self.m * u - rhs - f * ((self.A @ u) - r), linear + jr
        res = newton(residual, guess, tol=1e-10, maxfev=60, damping="monotone", bounds=(0.0, np.inf))
        if not res.success:
            raise RuntimeError(f"newton: {res.message}")
        return res.x

    def march(self, strength, X, steps=None):
        """Mixing-cup concentration at ``X`` by an implicit two-stage march (SDIRK2, second order).

        ``steps`` defaults to the cells per domain; the steps grow geometrically from the inlet.
        """
        g = 1 - 1 / np.sqrt(2)
        c = np.ones((2 * self.n, 1))
        for h in np.diff(faces(steps or self.n, X, 6.0)):
            u = self._implicit(self.m * c, g * h, c, strength)
            slope = np.where(self.m > 0, self.A @ u, 0.0)
            c = self._implicit(self.m * c + (1 - g) * h * slope, g * h, u, strength)
        self.c = c
        return float(self.flow @ c[self.n:, 0])

    def exact_march(self, strength, X):
        """The same outlet for a first-order rate with the X direction exact, the layer eliminated.

        The matrix exponential is summed over the modes of the inverse operator: the slow modes, which
        carry the answer, are then the largest ones and keep full relative accuracy.
        """
        n = self.n
        A = self.A.toarray()
        A[:n, :n] -= np.diag(strength * self.w[:n, 0])
        S = A[n:, n:] - A[n:, :n] @ np.linalg.solve(A[:n, :n], A[:n, n:])
        mu, modes = np.linalg.eig(np.linalg.inv(S / self.m[n:]))
        c = modes @ (np.exp(X / mu) * np.linalg.solve(modes, np.ones(n)))
        return float(np.real(self.flow @ c))


def layer_fv(n, Lam, L, side="liquid"):
    """Uptake of the layer alone by pymrm (first order, c = 1 at the liquid face)."""
    s = faces(n, L)
    w = cell_means(lambda x: np.exp(-x), s if side == "liquid" else L - s)
    # liquid face s = 0: c = 1; support s = L: dc/ds = 0
    grad, gb = construct_grad((n, 1), s, bc=({"a": 0.0, "b": 1.0, "d": 1.0}, {"a": 1.0, "b": 0.0, "d": 0.0}))
    div = construct_div((n, 1), s, nu=0)
    c = sp.linalg.spsolve(div @ grad - sp.diags_array(Lam**2 * w, format="csc"), -(div @ gb).toarray().ravel())
    return float(Lam**2 * np.sum(w * np.diff(s) * c))


class FilmLayer:
    """The layer below a stagnant film, any rate law, steady; lengths in light decay lengths."""

    def __init__(self, n, L, Bi, side="liquid", rate=first_order):
        s = faces(n, L)
        self.w = cell_means(lambda x: np.exp(-x), s if side == "liquid" else L - s)[:, None]
        self.ds, self.rate_law, self.Bi, self.n = np.diff(s), rate, Bi, n
        # liquid face s = 0, outward normal -s: dc/dn + Bi c = Bi (film to a bulk at 1); support: dc/ds = 0
        grad, gb = construct_grad((n, 1), s, bc=({"a": 1.0, "b": Bi, "d": Bi}, {"a": 1.0, "b": 0.0, "d": 0.0}))
        div = construct_div((n, 1), s, nu=0)
        self.A, self.b = div @ grad, (div @ gb).toarray()
        self.numjac = NumJac((n, 1))

    def uptake(self, light):
        """Rate per area over Deff a c_bulk at Lam^2 = ``light``."""
        def residual(u):
            r, jr = self.numjac(lambda v: light * self.w * self.rate_law(v), u)
            return self.A @ u + self.b - r, self.A - jr
        res = newton(residual, np.ones((self.n, 1)), tol=1e-10, maxfev=100, damping="monotone", bounds=(0.0, np.inf))
        if not res.success:
            raise RuntimeError(f"newton: {res.message}")
        return float(light * np.sum(self.w * self.rate_law(res.x) * self.ds[:, None]))


# ---------------------------------------------------------------- order from rates at Chebyshev nodes
class OrderCurve:
    """Order in light from rates at Chebyshev nodes of ln(light) on [lo, hi]: the slope of the interpolant."""

    def __init__(self, rates, lo, hi, m=11):
        x = np.cos(np.pi * (np.arange(m) + 0.5) / m)[::-1]
        t = lo + (hi - lo) * (x + 1) / 2
        self.lo, self.hi = lo, hi
        self.log_rate = Chebyshev.fit(t, np.log(rates(np.exp(t))), m - 1, domain=[lo, hi])
        self.order = self.log_rate.deriv()

    def at(self, value):
        """ln(light) at which the order equals ``value`` (crossed once on the range)."""
        return one_root(lambda t: float(self.order(t)) - value, self.lo, self.hi)

    def decade(self):
        """Orders half a decade below and above the light of order 1/2."""
        c = self.at(0.5)
        if c - DECADE / 2 < self.lo - 1e-9 or c + DECADE / 2 > self.hi + 1e-9:
            raise ValueError("the range does not hold the decade")
        return np.array([float(self.order(c - DECADE / 2)), float(self.order(c + DECADE / 2))])


def local_decade(rates, guess, reach=0.25, m=5):
    """Orders half a decade below and above the light of order 1/2, each from its own short curve.

    ``guess`` is ln(light) near order 1/2. Returns the two orders and the ln(light) of order 1/2.
    """
    h = DECADE / 2
    c = OrderCurve(rates, guess - reach, guess + reach, m).at(0.5)
    ends = [float(OrderCurve(rates, t - reach, t + reach, m).order(t)) for t in (c - h, c + h)]
    return np.array([*ends, c])


def channel_rates(channel, X, steps=None):
    """Rates from the conversion, (1 - cb) / X, at light values Lam^2 (one march each)."""
    return lambda light: np.array([(1 - channel.march(channel.scale * v, X, steps)) / X for v in light])


# ---------------------------------------------------------------- second route, SciPy only
class MethodOfLines:
    """Channel and layer by own finite volumes, marched with ``solve_ivp`` (BDF); no pymrm.

    All light levels are marched together. Two-point fluxes on grids stretched quadratically to the
    common face; the layer has no storage, so its cells are solved (Newton, Thomas algorithm) for the
    first channel cell at every call.
    """

    def __init__(self, n, H=100.0, thickness=5.0, decay=1.0, ratio=0.045, K=0.0):
        yf, sf = np.linspace(0, 1, n + 1) ** 2, np.linspace(0, 1, n + 1) ** 2 * thickness / H
        yc, sc = (yf[1:] + yf[:-1]) / 2, (sf[1:] + sf[:-1]) / 2
        self.n, self.K, self.dy, self.ds = n, K, np.diff(yf), np.diff(sf)
        self.gy, self.gs = 1 / np.diff(yc), ratio / np.diff(sc)
        self.g0 = 1 / (yc[0] + sc[0] / ratio)             # half cells on both sides of the face, in series
        a = H / decay
        self.w = (np.exp(-a * sf[:-1]) - np.exp(-a * sf[1:])) / a
        self.flow = np.diff(3 * yf**2 - 2 * yf**3)
        self.scale = ratio * a**2

    def _layer(self, c1, k):
        """Layer cells for the first channel cell c1, for every light level."""
        K, c = self.K, self._c
        up = np.concatenate([[self.g0], self.gs])
        dn = np.concatenate([self.gs, [0.0]])
        for _ in range(50):
            f = c * (1 + K) / (1 + K * c)
            df = (1 + K) / (1 + K * c) ** 2
            left = np.vstack([c1, c[:-1]])
            right = np.vstack([c[1:], c[-1:]])
            res = up[:, None] * (left - c) + dn[:, None] * (right - c) - k * self.w[:, None] * f
            diag = up[:, None] + dn[:, None] + k * self.w[:, None] * df
            p, q = np.empty_like(c), np.empty_like(c)     # Thomas algorithm for the Newton step
            p[0], q[0] = dn[0] / diag[0], res[0] / diag[0]
            for i in range(1, self.n):
                den = diag[i] - up[i] * p[i - 1]
                p[i], q[i] = dn[i] / den, (res[i] + up[i] * q[i - 1]) / den
            for i in range(self.n - 2, -1, -1):
                q[i] += p[i] * q[i + 1]
            new = np.where(c + q > 0, c + q, c / 2)
            step, c = np.max(np.abs(new - c)), new
            if step < 1e-12:
                self._c = c
                return c
        raise RuntimeError("layer Newton did not converge")

    def rates(self, X, rtol=1e-8):
        """Function of the light values Lam^2 giving (1 - cb) / X."""
        def run(light):
            k, m, n = self.scale * np.asarray(light), len(light), self.n
            self._c = np.ones((n, m))

            def rhs(_, y):
                c = y.reshape(m, n).T
                wall = self.g0 * (c[0] - self._layer(c[0], k)[0])
                flux = np.vstack([wall, self.gy[:, None] * np.diff(c, axis=0), np.zeros(m)])
                return (np.diff(flux, axis=0) / self.flow[:, None]).T.ravel()
            band = sp.kron(sp.eye_array(m), sp.diags_array([np.ones(n - 1), np.ones(n), np.ones(n - 1)],
                                                           offsets=[-1, 0, 1]), format="csc")
            sol = solve_ivp(rhs, (0, X), np.ones(m * n), method="BDF", jac_sparsity=band, rtol=rtol, atol=rtol / 100)
            if sol.status != 0:
                raise RuntimeError(sol.message)
            return (1 - self.flow @ sol.y[:, -1].reshape(m, n).T) / X
        return run


# ---------------------------------------------------------------- recombination, no transport
def competition(QE, L=None):
    """Order when holes react (first order) or recombine in pairs, at quantum efficiency ``QE``.

    ``L=None``: evenly lit. Otherwise a layer of ``L`` decay lengths (``np.inf`` allowed) with the
    efficiency taken over the whole layer. Local law: h + h^2 = G (scaled), rate proportional to h.
    """
    if L is None:
        return 1.0 / (2.0 - QE)
    hole = lambda G: 2 * G / (1 + np.sqrt(1 + 4 * G))
    prim = lambda h: 2 * h - np.log1p(h)                  # integral of h dG / G

    def parts(lnG):
        G = np.exp(lnG)
        h0, hL = hole(G), hole(G * np.exp(-L))
        used = prim(h0) - prim(hL)
        return used / (G * -np.expm1(-L)), (h0 - hL) / used
    return float(parts(one_root(lambda v: parts(v)[0] - QE, -2.0, 25.0))[1])


def order_of_losses(QE, shares):
    """Order when the rate is first order in holes and the lost holes split over steps of given orders.

    ``shares`` maps the order of a loss step in holes to its share of the losses.
    """
    return 1.0 / (QE + (1 - QE) * sum(m * f for m, f in shares.items()))


def misfit_half_order(R):
    """Largest misfit of a half-order line to the film curve over a factor ``R`` centred on order 1/2."""
    return (2 * R**0.25 / (1 + R**0.5)) ** -0.5 - 1


def conversion_factor(x):
    """Order read from the conversion x itself over the order of -ln(1 - x)."""
    t = -np.log1p(-x)
    return t / np.expm1(t)


# ---------------------------------------------------------------- the page's studies
SIDES = ("liquid", "support")
CASES_L, CASES_X = (0.3, 1.0, 3.0, 5.0, 10.0), (0.01, 0.1, 1.0)
CASES_RATIO = (0.45, 0.55, 0.045, 0.055)               # porosity 0.45 and 0.55, tortuosity 1 and 10
POINTS = [(phi, a, d) for phi in (0.5, 2.0, 5.0)
          for a, d in ((0.5, 4.0), (1.0, 1.0), (0.5, 0.6), (1.0, 5.0))]   # phi, alpha (1/um), delta (um)


@dataclass(frozen=True)
class Config:
    """The page's choices; every other value of a field is a defect of the break table."""

    side: str = "liquid"             # lit side where a study says "light from the liquid side"
    readings: tuple = ((False, False), (True, False), (False, True))   # repairs of (prefactor, argument)
    repaired: tuple = (True, True)
    per_um: float = 1.0              # length unit of the readings: 1 micrometre
    weighted: bool = True
    decay_factor: float = 1.0        # light decay length in the layer model over the unit of L
    H: float = 100.0
    light_power: float = 1.0
    biot_on_thickness: bool = False
    light_rule: str = "mean"
    flux_ratio: bool = True
    perturb: float = 1e-13
    decades: tuple = (1.0, 2.0)      # ranges of light for the best power law
    saturation: tuple = (0.0, 1.0, 10.0)
    carberry: float = 0.1
    long_channel_sherwood: bool = False
    qe: float = 0.01
    first_order_share: float = 0.5
    conversions: tuple = (0.1, 0.5)
    grids: tuple = (40, 80, 160)


def study_eq17(c):
    """Eq. 17: the repaired form against the pymrm layer, and the readings of the printed form."""
    solved, gap = [], 0.0
    for phi, a, d in POINTS:
        L = a * d
        k = [layer_fv(n, phi / L, L, c.side) for n in c.grids]
        solved.append((4 * k[2] - k[1]) / 3 * L / phi**2)
        gap = max(gap, abs(solved[-1] / eta_eq17(phi, a, d, *c.repaired) - 1))

    def miss(r):
        q = np.array([eta_eq17(phi, a / c.per_um, d * c.per_um, *r) for phi, a, d in POINTS]) / solved
        return float(np.max(np.maximum(q, 1 / q)))
    m = [miss(r) for r in c.readings]
    first = c.readings[0]
    return dict(c1_gap=gap, c2_unit_ratio=eta_eq17(2.0, 0.5e6, 4e-6, *first) / eta_eq17(2.0, 0.5, 4.0, *first),
                c3_least_miss=min(m) - 1, c3_printed=m[0], c3_prefactor_only=m[1], c3_argument_only=m[2],
                c1_low_light=abs(eta_eq17(1e-3, 0.5, 4.0, *c.repaired) / ((1 - np.exp(-2.0)) / 2) - 1))


def study_layer(c):
    """The order of the layer alone, first order in the reactant."""
    f, gap = c.decay_factor, 0.0
    for side in SIDES:
        for L in (0.3, 1.0, 3.0, 10.0):
            for Lam in (0.3, 1.0, 3.0, 10.0):
                slope = order_by_differences(lambda t: uptake(np.exp(t / 2), L, side), 2 * np.log(Lam))
                gap = max(gap, abs(slope - mean_concentration(Lam, L, side, c.weighted)),
                          abs(slope - order_layer(Lam, L, side)) if c.weighted else 0.0)
    other = "support"
    scan = min(float(np.min(order_layer(np.geomspace(1e-2, 300, 400), L, c.side))) for L in np.geomspace(0.1, 40, 40))
    o = lambda L, side: float(order_layer(1.0, L / f, side))
    return dict(c4_identity_gap=gap, c5_lowest=scan, c5_asymptote=o(10.0, c.side) - o(40.0, c.side),
                front_L10=o(10.0, c.side), front_L1=o(1.0, c.side),
                back_L1=o(1.0, other), back_L3=o(3.0, other), back_L10=o(10.0, other),
                back_min_L3=order_minimum(3.0 / f, other)[1], back_min_L5=order_minimum(5.0 / f, other)[1],
                c6_L=one_root(lambda L: order_minimum(L / f, other)[1] - 0.45, 0.8, 4.0, 12))


def study_film(c):
    """The liquid film that would keep the order near 1/2 over a decade of light."""
    kw = dict(light_power=c.light_power)
    Bi, Bi40 = biot_for_decade(**kw), biot_for_decade(window=(0.4, 0.6), **kw)
    L = (0.3, 1.0, 3.0, 10.0)
    b = [biot_for_decade(x, **kw) * (x if c.biot_on_thickness else 1.0) for x in L]
    own = min(c.H / graetz().sherwood(X) for X in CASES_X)      # micrometres, the channel's own film
    film = lambda B: 10 / 0.45 / B                              # tortuosity 10, decay length 1 um
    return dict(c7_biot=Bi, c7_biot_40=Bi40, c8_film_um=film(Bi), c8_film_um_40=film(Bi40), c8_own_um=own,
                c8_ratio=own / film(Bi), c8_ratio_40=own / film(Bi40),
                c9_falls=sum(b[i + 1] < b[i] for i in range(3)), c9_margin=min(abs(b[i + 1] / b[i] - 1) for i in range(3)),
                c9_thick_gap=abs(b[-1] / Bi - 1), c9_biot_L03=b[0])


def case_films(H=100.0, Xs=CASES_X, ratios=CASES_RATIO, decay=1.0):
    """The channel of every case of the scan: lit side, thickness, diffusivity ratio and length."""
    return [Film(H=H, decay=decay, ratio=r, L=L, X=X, side=side)
            for side in SIDES for L in CASES_L for r in ratios for X in Xs]


def scan_cases(H=100.0, Xs=CASES_X, ratios=CASES_RATIO, decades=(1.0, 2.0), decay=1.0):
    """Every case of the scan with its spans over ``decades`` of light."""
    return [dict(film=f, **{k: f.span(d) for k, d in zip(("one", "two"), decades)})
            for f in case_films(H, Xs, ratios, decay)]


def study_scan(c):
    """The order over one decade of light centred on order 1/2, and the best power law."""
    R = scan_cases(c.H, decades=c.decades)
    v = lambda k, m: [r[k][m] for r in R]
    W = [r["film"].width() for r in R]
    W40 = [r["film"].width((0.4, 0.6)) for r in R]
    return dict(cases=len(R), c10_low_min=min(v("one", "low")), c10_low_max=max(v("one", "low")),
                c10_high_min=min(v("one", "high")), c10_high_max=max(v("one", "high")),
                c15_one_min=min(v("one", "misfit")), c15_one_max=max(v("one", "misfit")),
                c15_two_min=min(v("two", "misfit")), c15_two_max=max(v("two", "misfit")),
                slope_min=min(v("one", "slope")), slope_max=max(v("one", "slope")),
                width_min=min(W), width_max=max(W), width40_min=min(W40), width40_max=max(W40))


def study_outside(c):
    """The same scan outside the ranges of the message: a shorter channel, a slower layer."""
    a, b = scan_cases(c.H, Xs=(0.001,), decades=c.decades[:1]), scan_cases(c.H, ratios=(0.01,), decades=c.decades[:1])
    return dict(short_low=min(r["one"]["low"] for r in a), short_high=max(r["one"]["high"] for r in a),
                slow_low=min(r["one"]["low"] for r in b), slow_high=max(r["one"]["high"] for r in b),
                high_any_L=highest_upper_end(c.H)[0])


ROUTE_CASES = [(s, r, L, X, Lam) for s, r, L in (("liquid", 0.045, 5.0), ("liquid", 0.45, 5.0), ("support", 0.045, 3.0))
               for X in (0.001, 0.01, 0.1, 1.0) for Lam in (0.3, 1.0, 3.0)]


def route_pair(ch, Lam, X, factor=1.0):
    """K and its order from the two-domain operator with the X direction exact (first order)."""
    K = lambda t: -np.log(ch.exact_march(ch.strength(np.exp(t / 2)) * factor, X)) / X
    t = 2 * np.log(Lam)
    return np.array([K(t), order_by_differences(K, t, 0.05)])


def study_routes(c):
    """pymrm's two-domain operator against the Bessel and Galerkin route, 36 cases."""
    rows = []
    for side, r, L, X, Lam in ROUTE_CASES:
        exact = np.array(Film(ratio=r, L=L, X=X, side=side).exact(Lam))
        chs = {n: CoatedChannel(n, thickness=L, ratio=r, side=side, light_rule=c.light_rule, flux_ratio=c.flux_ratio)
               for n in c.grids}
        s = checks.observed_orders(lambda n: route_pair(chs[n], Lam, X), c.grids)
        v = np.array(s["values"])
        d = np.abs(np.diff(v, axis=0))
        rich = v[2] + (v[2] - v[1]) / 3
        noise = 1e-15 + np.max([np.abs(route_pair(chs[c.grids[-1]], Lam, X, 1 + k * c.perturb) - v[2]) for k in (1, 2)], 0)
        rows.append(dict(side=side, ratio=r, X=X, Lam=Lam, orders=np.log2(d[0] / d[1]), signal=float(np.min(d[1] / noise)),
                         gap=np.abs(rich - exact) / np.array([exact[0], 1.0]), rich=rich, exact=exact))
    front, back = ([r for r in rows if r["side"] == s] for s in SIDES)
    o = lambda R: np.array([r["orders"] for r in R])
    return dict(route_rows=rows, c11_K_gap=max(r["gap"][0] for r in front), c11_n_gap=max(r["gap"][1] for r in front),
                c11_order_min=float(o(front).min()), c11_order_max=float(o(front).max()),
                c11_back_gap=max(float(r["gap"].max()) for r in back), c11_back_order_min=float(o(back).min()),
                c11_back_order_max=float(o(back).max()), c11_signal=min(r["signal"] for r in rows))


def study_march(c):
    """The implicit march: refinement of both directions together, at Lam = 1."""
    out, X = {}, 0.01
    for K in (0.0, 1.0, 10.0):
        def rate(n, factor=1.0):
            ch = CoatedChannel(n, rate=saturating(K), light_rule=c.light_rule, flux_ratio=c.flux_ratio)
            return (1 - ch.march(ch.strength(1.0) * factor, X)) / X
        v = np.array([rate(n) for n in c.grids])
        d = np.abs(np.diff(v))
        rich = v[2] + (v[2] - v[1]) / 3
        out[K] = dict(values=v, order=float(np.log2(d[0] / d[1])), rich=float(rich))
        if K == 0:
            exact = -np.expm1(-Film().exact(1.0)[0] * X) / X
            ch = CoatedChannel(c.grids[-1], light_rule=c.light_rule, flux_ratio=c.flux_ratio)
            across = (1 - ch.exact_march(ch.strength(1.0), X)) / X
            out.update(m_gap=abs(rich / exact - 1), m_total=v[2] / exact - 1, m_across=across / exact - 1,
                       m_signal=float(d[1] / (abs(rate(c.grids[0], 1 + c.perturb) - v[0]) + 1e-15)))
        else:
            b = [lines_rate(K, n) for n in c.grids[:2]]
            out[K]["gap"] = abs(rich / (b[1] + (b[1] - b[0]) / 3) - 1)
    return dict(march=out, m_gap=out["m_gap"], m_signal=out["m_signal"], m_total=out["m_total"], m_across=out["m_across"], m_share=out["m_across"] / out["m_total"],
                m_order_min=min(out[K]["order"] for K in (0.0, 1.0, 10.0)),
                m_order_max=max(out[K]["order"] for K in (0.0, 1.0, 10.0)), m_sat_gap=max(out[K]["gap"] for K in (1.0, 10.0)))


def film_rates(K, Bi, n=160):
    """Rates of the layer (5 decay lengths) below a film with a saturating rate."""
    layer = FilmLayer(n, 5.0, Bi, rate=saturating(K))
    return lambda light: np.array([layer.uptake(v) for v in light])


def study_film_saturation(c):
    """Layer and film with a saturating rate: tortuosity 10 and 1 with the film of X = 0.01."""
    out = {}
    for tag, ratio in (("t10", 0.045), ("t1", 0.45)):
        Bi = graetz().sherwood(0.01) / (ratio * 100.0)
        D, share = [], []
        for K in c.saturation:
            rates = film_rates(K, Bi)
            wide = OrderCurve(rates, -7.0, 7.0, 33)        # finds the places; the orders come from short curves
            D.append(local_decade(rates, wide.at(0.5))[:2])
            t = wide.at(0.9)
            near = OrderCurve(rates, t - 0.4, t + 0.4, 7)
            share.append(float(np.exp(near.log_rate(near.at(0.9)))) / Bi)
        D = np.array(D)
        out.update({f"f_{tag}": D, f"f_{tag}_share": share, f"f_{tag}_share_0": share[0], f"f_{tag}_share_10": share[2],
                    f"c16_{tag}_low_rises": int(np.sum(np.diff(D[:, 0]) > 0)), f"c16_{tag}_high_falls": int(np.sum(np.diff(D[:, 1]) < 0)),
                    f"c16_{tag}_margin": float(np.min(np.abs(np.diff(D, axis=0)))),
                    **{f"f_{tag}_{e}_{i}": float(D[i, j]) for j, e in enumerate(("low", "high")) for i in range(3)}})
        out[f"Bi_{tag}"] = Bi
    return out


@lru_cache(maxsize=None)
def march_decade(K, grids, light_rule="mean", flux_ratio=True):
    """Decade orders of the pymrm march at tortuosity 10, X = 0.01, 5 decay lengths, extrapolated from two grids."""
    rates = lambda n: channel_rates(CoatedChannel(n, rate=saturating(K), light_rule=light_rule, flux_ratio=flux_ratio), 0.01)
    guess = OrderCurve(rates(20), -4.0, 3.0, 12).at(0.5)
    a, b = (local_decade(rates(n), guess) for n in grids)
    return (4 * b - a) / 3


@lru_cache(maxsize=None)
def lines_decade(K, grids=(40, 80)):
    """The same from the method of lines, one curve through 27 light levels on each grid."""
    a, b = (OrderCurve(MethodOfLines(n, K=K).rates(0.01), -1.4, 1.4, 27).decade() for n in grids)
    return (4 * b - a) / 3


@lru_cache(maxsize=None)
def lines_rate(K, n, X=0.01):
    """Rate from the method of lines at Lam = 1."""
    return float(MethodOfLines(n, K=K).rates(X)([1.0])[0])


def channel_misfit(K, n, light_rule="mean", flux_ratio=True):
    """Largest miss of the best power law over one decade in the channel, saturating rate (tortuosity 10, X = 0.01).

    One curve through 27 light levels on ``n`` cells; rate from the conversion, 5 decay lengths.
    """
    rates = channel_rates(CoatedChannel(n, rate=saturating(K), light_rule=light_rule, flux_ratio=flux_ratio), 0.01)
    mid = OrderCurve(rates, -4.0, 3.0, 12).at(0.5)
    curve = OrderCurve(rates, mid - 1.4, mid + 1.4, 27)
    lo, hi = curve.at(0.5) - DECADE / 2, curve.at(0.5) + DECADE / 2
    if np.any(np.diff(curve.order(np.linspace(lo, hi, 81))) > 0):
        raise ValueError("the order does not fall steadily over the range")
    slope = float(curve.log_rate(hi) - curve.log_rate(lo)) / (hi - lo)
    top = one_root(lambda t: float(curve.order(t)) - slope, lo, hi)
    return float(np.expm1((curve.log_rate(top) - curve.log_rate(lo) - slope * (top - lo)) / 2))


def study_channel_saturation(c):
    """Decade orders in the channel with a saturating rate, two routes, each extrapolated from two grids."""
    miss = {K: channel_misfit(K, c.grids[0], c.light_rule, c.flux_ratio) for K in {c.saturation[0], c.saturation[-1]}}
    A = np.array([march_decade(K, c.grids[:2], c.light_rule, c.flux_ratio)[:2] for K in c.saturation])
    B = np.array([lines_decade(K) for K in c.saturation])
    out = dict(ch=A, ch_lines=B, c17_gap=float(np.max(np.abs(A - B))),
               sat_misfit=miss[c.saturation[-1]], sat_misfit_0=miss[c.saturation[0]])
    if len(A) == 3:
        out.update(c16_ch_low_rises=int(np.sum(np.diff(A[:, 0]) > 0)), c16_ch_high_falls=int(np.sum(np.diff(A[:, 1]) < 0)),
                   c16_ch_margin=float(np.min(np.abs(np.diff(A, axis=0)))),
                   **{f"ch_{e}_{i}": float(A[i, j]) for j, e in enumerate(("low", "high")) for i in range(3)})
    return out


HEIGHT_L = np.r_[CASES_L, np.linspace(1.6, 4.0, 13)]   # thicknesses searched for the highest upper-end order


def highest_upper_end(H):
    """Highest upper-end order at X = 0.01, Deff / D = 0.045 over ``HEIGHT_L`` and both sides: (order, L, side)."""
    return max((Film(H=H, L=L, side=s).span()["high"], float(L), s) for s in SIDES for L in HEIGHT_L)


def height_for_a_third():
    """Channel height at which the upper-end order reaches 1/3 (X = 0.01, Deff / D = 0.045)."""
    return one_root(lambda H: highest_upper_end(H)[0] - 1 / 3, 45.0, 100.0, 6)


def study_far(c):
    """Far above the decade: the case with the largest return of the order, the rising cases, and ten decades up."""
    f = Film(H=c.H, L=10.0, side="support")
    t0 = f.half()
    o = lambda d: f.exact(np.exp((t0 + d * DECADE) / 2))[1]
    dip = interior_minimum(o, 0.5, 4.0, 15)
    top = interior_minimum(lambda d: -o(d), 2.8, 8.0, 27)
    ends, rises = [], []
    for g in case_films(c.H):
        h = g.half()
        curve = g.order(np.linspace(h, g._range()[1], 600))       # from order 1/2 down to 0.02
        back = curve - np.minimum.accumulate(curve)
        rises.append((g.side, back.max() > 1e-4, float(curve[np.argmax(back)])))
        ends.append(g.exact(np.exp((h + 10 * DECADE) / 2))[1])
    return dict(far_dip=dip[1], far_dip_at=dip[0], far_top=-top[1], far_top_at=top[0], far_end_max=max(ends),
                far_return_max=max((v for _, b, v in rises if b), default=0.0),
                far_rises_liquid=sum(b for s, b, _ in rises if s == c.side),
                far_rises_support=sum(b for s, b, _ in rises if s == "support"))


def study_estimates(c):
    """The film estimate of the channel's order, and Carberry's number read as an order."""
    gap, at, Xs = 0.0, None, (0.001, 0.01, 0.1, 1.0)
    for X in Xs:
        km = graetz().sherwood(None if c.long_channel_sherwood else X)
        f = lambda t: abs(1 / (1 + np.exp(t) / km) - graetz().both(np.exp(t), X)[1])
        t = np.linspace(np.log(1e-3), np.log(1e4), 121)
        v = np.array([f(x) for x in t])
        i = int(np.clip(v.argmax(), 1, len(t) - 2))
        r = minimize_scalar(lambda x: -f(x), bounds=(t[i - 1], t[i + 1]), method="bounded", options={"xatol": 1e-8})
        if max(v.max(), -r.fun) > gap:
            gap, at = max(v.max(), -r.fun), (X, float(np.exp(r.x)))
    orders = [1 / (1 + c.carberry)] + [graetz().both(c.carberry * graetz().sherwood(X), X)[1] for X in Xs]
    return dict(c12_gap=float(gap), c12_at=at, c13_min=min(orders), c13_channel_max=max(orders), c13_channel_min=min(orders[1:]),
                conv_low=1 - conversion_factor(c.conversions[0]), conv_high=1 - conversion_factor(c.conversions[1]))


def study_recombination(c):
    """Orders without any transport, from the order of the steps that lose holes."""
    thick = competition(c.qe, np.inf)
    layers = [competition(c.qe, L) for L in np.geomspace(0.1, 30, 13)]
    s = c.first_order_share
    return dict(c14_max=max(thick, *layers), c14_even=competition(c.qe), c14b=order_of_losses(c.qe, {1: s, 2: 1 - s}),
                third_order=order_of_losses(c.qe, {3: 1.0}), first_only=order_of_losses(c.qe, {1: 1.0}))


STUDIES = dict(eq17=study_eq17, layer=study_layer, film=study_film, scan=study_scan, outside=study_outside, far=study_far, routes=study_routes,
               march=study_march, film_saturation=study_film_saturation, channel_saturation=study_channel_saturation,
               estimates=study_estimates, recombination=study_recombination)


def run(c, only=None):
    """Results of the studies named in ``only`` (default all) for one configuration."""
    out = {}
    for name in only or STUDIES:
        out.update(STUDIES[name](c))
    return out


def check_quantities():
    """The page's value for every row of data/check_values.csv."""
    C, G = {}, graetz()
    names = dict(liquid="front", support="back")
    for side, tag in names.items():
        C[f"eta_{tag}"], C[f"order_{tag}"] = float(uptake(1.0, 2.0, side)) / 2, float(order_layer(1.0, 2.0, side))
        for L in (1, 3, 10):
            C[f"order_{tag}_L{L}_Lam1"] = float(order_layer(1.0, float(L), side))
    C.update(eta_uniform=np.tanh(2) / 2, eta_front_no_diffusion_limit=-np.expm1(-2.0) / 2,
             eq17_printed_metres=eta_eq17(2.0, 0.5e6, 4e-6, False, False),
             eq17_printed_micrometres=eta_eq17(2.0, 0.5, 4.0, False, False),
             order_front_thick_Lam1=float(order_layer(1.0, 80.0)), order_front_Bi1=float(order_film(1.0, 2.0, 1.0)),
             L_back_min_is_045=one_root(lambda L: order_minimum(L)[1] - 0.45, 0.8, 2.5, 8), width_film_limit=(0.55 / 0.45) ** 2)
    for L in (1, 3, 5):
        C[f"order_back_min_L{L}"] = order_minimum(float(L))[1]
    B, B40 = biot_for_decade(), biot_for_decade(window=(0.4, 0.6))
    C.update(Bi_plateau_decade=B, Bi_plateau_decade_window_040_060=B40,
             Bi_plateau_decade_window_0475_0525=biot_for_decade(window=(0.475, 0.525)),
             Bi_delta_plateau_decade_uniform=biot_for_decade(uniform=True),
             film_um_plateau_decade_tau1=1 / 0.45 / B, film_um_plateau_decade_tau10=10 / 0.45 / B,
             film_um_plateau_decade_tau10_window_040_060=10 / 0.45 / B40, film_um_plateau_decade_tau10_300nm=10 / 0.45 / B / 23)
    for L in ("10", "3", "1", "0.3"):
        C[f"Bi_plateau_decade_L{L}"] = biot_for_decade(float(L))
    exact_width = lambda f, hi=12.0: width(lambda t: f.exact(np.exp(t / 2))[1], -6.0, hi)
    C["sh_inf"] = G.sherwood()
    C["kapp_kap3_X01"], C["order_channel_kap3_X01"] = G.both(3.0, 0.1)
    for tag, X in (("0.001", 0.001), ("0.01", 0.01), ("0.1", 0.1), ("1", 1.0)):
        C[f"sh_mean_X{tag}"] = G.sherwood(X)
        C[f"width_channel_X{tag}"] = width(lambda t: G.both(np.exp(t), X)[1], -5.0, 9.0)
        for tau in (1, 10):
            C[f"width_channel_layer_tau{tau}_X{tag}"] = exact_width(Film(ratio=0.45 / tau, X=X))
    C["width_channel_layer_largest_X0.01"] = exact_width(Film(L=10.0))
    C["H_um_for_decade_tau10_X1e-3"] = one_root(lambda H: np.log(exact_width(Film(X=0.001, H=H), 16.0)) - DECADE, 3.0, 20.0, 6)
    C["order_film_carberry_01"] = 1 / 1.1
    for tag, X in (("0.001", 0.001), ("1", 1.0)):
        kap = 0.1 * G.sherwood(X)
        K, C[f"order_channel_carberry_01_X{tag}"] = G.both(kap, X)
        C[f"kapp_ratio_carberry_01_X{tag}"] = K / kap
    C.update(order_uniform_phi_01=0.5 * (1 + 0.2 / np.sinh(0.2)), order_competition_uniform_QE1pc=competition(0.01),
             order_competition_thick_QE1pc=competition(0.01, np.inf), order_competition_thick_QE10pc=competition(0.1, np.inf),
             misfit_half_order_R3=misfit_half_order(3.0), misfit_half_order_R10=misfit_half_order(10.0),
             conversion_order_factor_10pc=conversion_factor(0.1), conversion_order_factor_50pc=conversion_factor(0.5))
    return C


def film_shooting(light, K, L, Bi):
    """Second route for ``FilmLayer.uptake``: SciPy integration from the support, bulk matched at 1."""
    f = saturating(K)

    def shoot(ln_c):
        s = solve_ivp(lambda x, y: [y[1], light * np.exp(-(L - x)) * f(y[0])], (0, L), [np.exp(ln_c), 0.0],
                      method="DOP853", rtol=1e-11, atol=1e-14)
        if s.status != 0:
            raise RuntimeError(s.message)
        return s.y[0, -1], s.y[1, -1]
    root = one_root(lambda v: np.log(sum(np.array(shoot(v)) * [1.0, 1.0 / Bi])), -12.0, 0.0, 16)
    return float(shoot(root)[1])

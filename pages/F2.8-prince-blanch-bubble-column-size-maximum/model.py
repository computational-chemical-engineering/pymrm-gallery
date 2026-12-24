"""A bubble column as a population balance in height and bubble volume (Prince and Blanch, 1990).

Units: cm, g, s (bubble volumes in cm3, energy dissipation rates in cm2/s3, gas velocities in cm/s).

``Config`` holds the liquid, the column, the readings of the kernels, the size grid and the defects of the
break table. ``Balance`` holds the discrete coalescence and break-up terms at one gas velocity on
geometric pivots. ``Balance.march`` carries a size distribution up the column with scipy, ``column`` solves
height and size as one pymrm system, and ``Balance.equilibrium`` solves the balance without a rise.

The unknown is ``w_i = x_i n_i / phi``, the share of the gas volume on pivot ``x_i``. It sums to one.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from pymrm import (ConvFluxTVD, compute_boundary_values, construct_convflux_upwind, construct_div,
                   construct_grad, newton, vanleer)
from pymrm.checks import check_jacobian, find_roots, observed_orders
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import linprog, minimize_scalar
from scipy.sparse import csc_array
from scipy.special import gamma, gammaincc

GRAVITY = 981.0                        # cm/s2
LOWER_PORT = 80.0                      # height of the lower sampling port above the spargers, cm (p. 1492)
D30 = (6 / np.pi) ** (1 / 3)           # diameter of a sphere of volume 1


@dataclass(frozen=True)
class Config:
    """One column, one reading of the kernels, one size grid; the last block holds defects."""

    sigma: float = 72.0                # surface tension of water at 25 C, dyn/cm (CHOSEN)
    rho: float = 0.997                 # liquid density, g/cm3 (CHOSEN)
    nu: float = 0.00893                # kinematic viscosity, cm2/s (CHOSEN; only in the hold-up)
    p_top: float = 1.01325e6           # pressure above the liquid, dyn/cm2 (CHOSEN)
    depth: float = 200.0               # liquid depth, cm (p. 1492)
    diameter: float = 27.0             # column diameter, cm (p. 1492)
    contact: float = 2.0               # c, factor on the ratio of drainage to contact time (page J2.9)
    shear_above: float = 4.0           # gas velocity above which laminar shear acts, cm/s (p. 1487)
    holdup_factor: float = 1.0
    dissipation_factor: float = 1.0
    holdup_law: str = "akita"          # or "slip25", "drift", "swarm"
    eddy_cut: float = 0.2              # smallest eddy over bubble diameter (p. 1489)
    contact_length: str = "equivalent" # or "mean", "larger", "smaller"
    breakup: str = "prince"            # or "luo"
    eddy_floor: float = 0.0            # Luo and Svendsen: smallest eddy in dissipation lengths
    first: float = 1e-5                # first pivot, cm3
    ratio: float = 2 ** 0.25           # ratio of successive pivots
    last: float = 5.0                  # last pivot at or above, cm3
    # defects and switched-off terms
    coalescence_factor: float = 1.0
    breakup_factor: float = 1.0
    collision_exponent: float = 1 / 3  # exponent of the dissipation rate in Eq. 8
    buoyancy: bool = True
    dissipation_at: float = 0.0        # freeze Eq. 6 at this gas velocity
    efficiency_at: float = 0.0         # evaluate Eq. 6 inside the efficiency (Eq. 16) at this gas velocity
    volume_lost: float = 0.0           # share of each coalesced volume that disappears
    breakup_edge: bool = False         # break-up rate taken at the upper edge of each size cell
    dispersion_unit: float = 1.0       # factor on the diameter in Deckwer's Eq. 1 (10: millimetres)


BASE = Config()
FAST = replace(BASE, ratio=2 ** 0.5)                              # 39 pivots, for scans and searches
WATER20 = dict(sigma=72.8, rho=0.998, nu=0.01004)                 # water at 20 C


# ---------------------------------------------------------------- the state of the column

def radius(v):
    """Radius of a sphere of volume ``v``."""
    return (3 * np.asarray(v, float) / (4 * np.pi)) ** (1 / 3)


def dissipation(u_gas, cfg=BASE):
    """Energy dissipation rate per mass of liquid, cm2/s3 (Eq. 6, p. 1486)."""
    head = cfg.rho * GRAVITY * cfg.depth
    u = cfg.dissipation_at or u_gas
    return cfg.dissipation_factor * u * GRAVITY * cfg.p_top * np.log1p(head / cfg.p_top) / head


def single_root(f, lo, hi):
    """The root of ``f`` on ``[lo, hi]``; raises unless the scan finds exactly one."""
    found = find_roots(f, lo, hi, n_scan=24, xtol=1e-14)
    if len(found["roots"]) != 1:
        raise RuntimeError(f"expected one root: {found['message']}")
    return found["roots"][0]


@lru_cache(maxsize=4096)
# codehealth: allow params -- the law and the five liquid and column properties it depends on (cached by them)
def _holdup(u, law, sigma, rho, nu, diameter):
    if law == "akita":
        bond, galilei = GRAVITY * diameter ** 2 * rho / sigma, GRAVITY * diameter ** 3 / nu ** 2
        group = 0.20 * bond ** (1 / 8) * galilei ** (1 / 12) * u / np.sqrt(GRAVITY * diameter)
        return single_root(lambda p: p - group * (1 - p) ** 4, 0.0, 1.0)
    if law == "slip25":
        return u / 25.0
    if law == "drift":
        return u / (1.2 * u + 25.0)
    if law == "swarm":
        return single_root(lambda p: 25.0 * p * (1 - p) ** 1.4 - u, 0.0, 0.35)
    raise ValueError(law)


def holdup(u_gas, cfg=BASE):
    """Gas hold-up: Akita and Yoshida (1973), Eq. 11, or one of three other laws (``holdup_law``)."""
    return cfg.holdup_factor * _holdup(u_gas, cfg.holdup_law, cfg.sigma, cfg.rho, cfg.nu, cfg.diameter)


def liquid_dispersion(u_gas, cfg=BASE):
    """Axial dispersion coefficient of the LIQUID, cm2/s (Deckwer et al., 1974, Eq. 1)."""
    return 2.7 * (cfg.dispersion_unit * cfg.diameter) ** 1.4 * u_gas ** 0.3


# ---------------------------------------------------------------- kernels

def rise_velocity(d, cfg=BASE):
    """Rise velocity of a bubble of diameter ``d`` (Eq. 10, p. 1487), used for buoyant collisions."""
    return np.sqrt(2.14 * cfg.sigma / (cfg.rho * d) + 0.505 * GRAVITY * d)


def shear_rate(phi, cfg=BASE):
    """Mean shear rate of the circulating liquid, 1/s (Eqs. 13 to 15, pp. 1487 and 1488)."""
    nu_t = 0.0536 * cfg.diameter ** 1.77 / cfg.rho
    u_max = (1 - 0.75 * phi) / (1 - phi) * phi * GRAVITY * cfg.diameter ** 2 / (48 * nu_t)
    return 5.3 * u_max / (cfg.diameter / 2)


# codehealth: allow params -- a bubble pair and the three state variables of the column
def collision_rate(v1, v2, u_gas, phi, eps, cfg=BASE):
    """Collisions over ``n_i n_j``, cm3/s: turbulence (Eq. 8), buoyancy (Eq. 9), shear (Eq. 11)."""
    d1, d2 = 2 * radius(v1), 2 * radius(v2)
    rate = (0.089 * np.pi * (d1 + d2) ** 2 * eps ** cfg.collision_exponent
            * np.sqrt(d1 ** (2 / 3) + d2 ** (2 / 3)))
    if cfg.buoyancy:
        rate = rate + np.pi / 16 * (d1 + d2) ** 2 * np.abs(rise_velocity(d1, cfg) - rise_velocity(d2, cfg))
    if u_gas > cfg.shear_above:
        rate = rate + (d1 + d2) ** 3 / 6 * shear_rate(phi, cfg)
    return rate


def efficiency(v1, v2, eps, cfg=BASE):
    """Share of the collisions that coalesce, ``exp(-c t/tau)`` (Eqs. 16, 18, 20, p. 1488)."""
    r1, r2 = radius(v1), radius(v2)
    r_eq = 2 * r1 * r2 / (r1 + r2)
    length = dict(equivalent=r_eq, mean=(r1 + r2) / 2, larger=np.maximum(r1, r2),
                  smaller=np.minimum(r1, r2))[cfg.contact_length]
    drainage = np.sqrt(r_eq ** 3 * cfg.rho / (16 * cfg.sigma)) * np.log(1e-4 / 1e-8)
    eps = dissipation(cfg.efficiency_at, cfg) if cfg.efficiency_at else eps
    return np.exp(-cfg.contact * drainage * eps ** (1 / 3) / length ** (2 / 3))


# codehealth: allow params -- a bubble pair, the gas velocity, and two optional overrides of the state
def coalescence_kernel(v1, v2, u_gas, cfg=BASE, phi=None, eps=None):
    """Coalescence kernel ``K(v1, v2)``, cm3/s (Eq. 21 over ``n_i n_j``)."""
    phi = holdup(u_gas, cfg) if phi is None else phi
    eps = dissipation(u_gas, cfg) if eps is None else eps
    return cfg.coalescence_factor * collision_rate(v1, v2, u_gas, phi, eps, cfg) * efficiency(v1, v2, eps, cfg)


_GX, _GW = np.polynomial.legendre.leggauss(40)


def prince_breakup(v, eps, cfg=BASE):
    """Break-up rate per bubble, 1/s (Eqs. 25, 26, 29, 32), by 40 Gauss points in the eddy size."""
    d = 2 * radius(v)[..., None]
    half = 0.5 * (1 - cfg.eddy_cut) * d
    de = half * _GX + 0.5 * (1 + cfg.eddy_cut) * d
    u2_bubble, u2_eddy = 1.4 ** 2 * (eps * d) ** (2 / 3), 1.4 ** 2 * (eps * de) ** (2 / 3)
    u2_critical = 1.52 ** 2 * cfg.sigma / (cfg.rho * d / 2)
    rate = (0.1 / de ** 4 * np.pi / 16 * (d + de) ** 2 * np.sqrt(u2_bubble + u2_eddy)
            * np.exp(-u2_critical / u2_eddy))
    return (rate * half) @ _GW


_BETA = 8 * (0.6 * gamma(1 / 3) * 1.5) / (3 * np.pi)
_C4 = 15 / (2 * (2 * np.pi) ** (2 / 3) * gamma(1 / 3)) * np.pi * _BETA ** 0.5 / 4
_LX, _LW = np.polynomial.legendre.leggauss(60)
_S = 0.5 * (_LX + 1)
_F, _FW = 0.5 * _S ** 5, 1.25 * _LW * _S ** 4                     # f = s^5/2 on (0, 1/2)


def luo_partial(v, eps, cfg=BASE):
    """Eq. 27 of Luo and Svendsen (1996) over ``1 - phi`` at the nodes ``_F``, 1/s per unit ``f``.

    The eddy integral is written in incomplete gamma functions, as on page J2.8.
    """
    d = 2 * radius(v)[..., None]
    surface = _F ** (2 / 3) + (1 - _F) ** (2 / 3) - 1
    b = 12 * surface * cfg.sigma / (_BETA * cfg.rho * eps ** (2 / 3) * d ** (5 / 3))
    smallest = cfg.eddy_floor * (cfg.nu ** 3 / eps) ** 0.25 / d
    total = 0.0
    for weight, p in ((1, 8 / 11), (2, 5 / 11), (1, 2 / 11)):     # (1 + xi)^2 = 1 + 2 xi + xi^2
        part = gammaincc(p, b)
        if cfg.eddy_floor > 0:
            part = part - gammaincc(p, b * smallest ** (-11 / 3))
        total = total + weight * b ** (-p) * gamma(p) * part
    return np.where(smallest < 1, _C4 * (eps / d ** 2) ** (1 / 3) * 3 / 11 * total, 0.0)


def luo_total(v, eps, cfg=BASE):
    """Eq. 28 of Luo and Svendsen with its factor 1/2, over ``1 - phi``, 1/s per bubble."""
    return luo_partial(np.asarray(v, float), eps, cfg) @ _FW


# ---------------------------------------------------------------- pivots

@lru_cache(maxsize=16)
def pivots(first, ratio, last):
    """Geometric pivots and the tensor that shares each merged volume between its two neighbours.

    Returns ``x`` and ``S[k, i, j]``, the share of the event ``x_i + x_j`` given to pivot ``k``; number and
    volume are both kept. Pairs beyond the last pivot do not merge (``S = 0``).
    """
    n = int(np.ceil(np.log(last / first) / np.log(ratio) - 1e-9)) + 1
    x = first * ratio ** np.arange(n)
    total = x[:, None] + x[None]
    allowed = total <= x[-1] * (1 + 1e-12)
    low = np.clip(np.searchsorted(x, total * (1 + 1e-12), side="right") - 1, 0, n - 2)
    upper = (total - x[low]) / (x[low + 1] - x[low])
    share = np.zeros((n, n, n))
    i, j = np.nonzero(allowed)
    share[low[i, j], i, j] += 1 - upper[i, j]
    share[low[i, j] + 1, i, j] += upper[i, j]
    return x, share


def uniform_daughters(x):
    """Births per break-up, ``G[k, j]``: two daughters of parent ``x_j`` uniform in volume."""
    n, h = len(x), np.diff(x)
    births = np.zeros((n, n))
    for j in range(n):
        births[0, j] = x[0] / x[j]                                # below the first pivot: volume only
        births[:j, j] += h[:j] / x[j]
        births[1:j + 1, j] += h[:j] / x[j]
    return births


def luo_births(x, rates):
    """Birth rates ``G[k, j]``, 1/s, from the partial rates at the fractions ``f`` and ``1 - f``."""
    n = len(x)
    births = np.zeros((n, n))
    parent = np.broadcast_to(np.arange(n)[:, None], rates.shape)
    for fraction in (_F, 1 - _F):
        y = x[:, None] * fraction
        rate = rates * _FW
        low = np.searchsorted(x, y, side="right") - 1
        small = low < 0
        np.add.at(births, (0 * parent[small], parent[small]), (rate * y / x[0])[small])
        k, j = np.minimum(low[~small], n - 2), parent[~small]
        upper = (y[~small] - x[k]) / (x[k + 1] - x[k])
        np.add.at(births, (k, j), rate[~small] * (1 - upper))
        np.add.at(births, (k + 1, j), rate[~small] * upper)
    return births


class Balance:
    """Coalescence and break-up at one gas velocity on fixed pivots (Kumar and Ramkrishna; page J2.4).

    Parameters
    ----------
    u_gas : float
        Superficial gas velocity, cm/s.
    cfg : Config
        Column, readings, size grid and defects.
    phi, eps : float, optional
        Hold-up and dissipation rate, when they do not follow from ``cfg``.
    stretch : float, optional
        Actual bubble volume over pivot volume (gas expansion).
    """

    # codehealth: allow params -- the gas velocity and the overrides of the state for local conditions
    def __init__(self, u_gas, cfg=BASE, phi=None, eps=None, stretch=1.0):
        self.u_gas, self.cfg, self.stretch = u_gas, cfg, stretch
        self.phi = holdup(u_gas, cfg) if phi is None else phi
        self.eps = dissipation(u_gas, cfg) if eps is None else eps
        self.u_rise = u_gas / self.phi                            # Eq. A5, one velocity for all sizes
        self.x, share = pivots(cfg.first, cfg.ratio, cfg.last)
        self.volume = x = self.x * stretch
        kernel = coalescence_kernel(x[:, None], x[None], u_gas, cfg, self.phi, self.eps)
        kernel = np.where(share.any(axis=0), kernel, 0.0)
        self.kernel = kernel
        self.loss = self.phi * kernel / x[None]                   # w_k sum_j loss_kj w_j
        self.gain = (1 - cfg.volume_lost) * share * (0.5 * self.phi * kernel / (x[:, None] * x[None])) * x[:, None, None]
        self._set_breakup(x)

    def _set_breakup(self, x):
        cfg = self.cfg
        if cfg.breakup == "prince":
            at = x * np.sqrt(cfg.ratio) if cfg.breakup_edge else x
            self.rate = cfg.breakup_factor * prince_breakup(at, self.eps, cfg)
            births = uniform_daughters(x) * self.rate
        else:
            partial = cfg.breakup_factor * (1 - self.phi) * luo_partial(x, self.eps, cfg)
            self.rate, births = partial @ _FW, luo_births(x, partial)
        self.linear = births * x[:, None] / x[None] - np.diag(self.rate)

    def source(self, w):
        """Rate of change of ``w`` by coalescence and break-up, 1/s; ``w`` has shape ``(..., n)``."""
        return (np.einsum("...ki,...i->...k", self._paired(w), w) - w * (w @ self.loss.T) + w @ self.linear.T)

    def _paired(self, w):
        return np.moveaxis(np.tensordot(self.gain, w, axes=(2, -1)), (0, 1), (-2, -1))

    def jacobian(self, w):
        """Exact derivative of ``source``, shape ``(..., n, n)``."""
        jac = 2 * self._paired(w) - w[..., :, None] * self.loss + self.linear
        k = np.arange(len(self.x))
        jac[..., k, k] -= w @ self.loss.T
        return jac

    # -- size distributions

    def start(self, mean, shape="exponential"):
        """Distribution of mean volume ``mean`` (pivot volumes): exponential, gamma of order 3 or one size."""
        x = self.x
        if shape == "one size":
            k = np.searchsorted(x, mean) - 1
            upper = (mean - x[k]) / (x[k + 1] - x[k])
            number = np.zeros(len(x))
            number[k], number[k + 1] = 1 - upper, upper
        else:
            number = self._tilt(self._share_density(mean, shape), mean)
        w = number * x
        return w / w.sum()

    def _share_density(self, mean, shape):
        """Number on the pivots of a density in ``v``, each cell keeping its number and volume."""
        x, (g, q) = self.x, np.polynomial.legendre.leggauss(12)
        lo, hi = np.r_[0, x], np.r_[x, 4 * x[-1]]
        half = 0.5 * (hi - lo)[:, None]
        v = half * g + 0.5 * (hi + lo)[:, None]
        density = np.exp(-v / mean) if shape == "exponential" else v ** 2 * np.exp(-3 * v / mean)
        mass, upper = half * q * density, (v - lo[:, None]) / (2 * half)
        number = np.zeros(len(x))
        number[0] = (mass[0] * v[0]).sum() / x[0]                 # below the first pivot: volume only
        number += (mass[1:] * (1 - upper[1:])).sum(1)
        number[1:] += (mass[1:-1] * upper[1:-1]).sum(1)
        return number

    def _tilt(self, number, mean):
        """Factor ``exp(t x)`` that makes the mean volume on the pivots exactly ``mean`` (Newton in ``t``)."""
        x, t = self.x, 0.0
        for _ in range(12):
            tilted = number * np.exp(t * x / mean)
            m1, m2 = tilted @ x / tilted.sum(), tilted @ x ** 2 / tilted.sum()
            step = (mean - m1) * mean / (m2 - m1 ** 2)
            t += step
            if abs(step) < 1e-13:
                return number * np.exp(t * x / mean)
        raise RuntimeError("the start distribution has no tilt")

    def mean(self, w):
        """Number-mean volume, the quantity of Fig. 6, in pivot volumes (cm3)."""
        return w.sum() / (w / self.x).sum()

    def sauter(self, w):
        """Volume-to-surface mean diameter, cm."""
        return D30 * w.sum() / (w / self.volume ** (1 / 3)).sum()

    def area(self, w):
        """Interfacial area per volume of dispersion, 1/cm."""
        return 6 * self.phi * w.sum() / self.sauter(w)

    def coalescence_rate(self, w):
        """Coalescences per volume of dispersion, 1/(cm3 s) (Eq. 22)."""
        n = self.phi * w / self.volume
        return 0.5 * n @ self.kernel @ n

    def events_per_metre(self, w):
        """Coalescences per bubble during 1 m of rise."""
        return self.coalescence_rate(w) / (self.phi * w / self.volume).sum() * 100.0 / self.u_rise

    # -- solutions

    # codehealth: allow params -- the options of solve_ivp, passed through
    def _integrate(self, w0, height, **options):
        out = solve_ivp(lambda z, w: self.source(w) / self.u_rise, (0.0, height), w0, method="BDF",
                        jac=lambda z, w: self.jacobian(w) / self.u_rise, atol=1e-12, **options)
        if not out.success:
            raise RuntimeError(out.message)
        return out

    def march(self, w0, heights, rtol=1e-8):
        """Distributions at ``heights`` (cm above the start), rows; an initial value problem (scipy BDF)."""
        heights = np.atleast_1d(np.asarray(heights, float))
        return self._integrate(w0, heights.max(), t_eval=heights, rtol=rtol).y.T

    def equilibrium(self):
        """Distribution at which coalescence and break-up balance: ``pymrm.newton``, exact dense Jacobian."""
        def residual(w):
            res, jac = self.source(w), self.jacobian(w)
            res[-1], jac[-1] = w.sum() - 1.0, 1.0                 # one equation replaced by the gas volume
            return res, jac
        for guess in (0.05, 0.1, 0.2, 0.4, 0.02):
            out = newton(residual, self.start(guess), damping="none", tol=1e-11, maxfev=60)
            if out.success and out.x.min() > -1e-9:
                return out.x
        raise RuntimeError("no equilibrium distribution found")

    def rise_to(self, w0, target, limit=1e6):
        """Height (cm) over which the mean volume grows from that of ``w0`` to ``target``."""
        if self.mean(w0) >= target:
            return 0.0

        def reached(z, w):
            return self.mean(w) / target - 1.0
        reached.terminal = True
        events = self._integrate(w0, limit, events=reached, rtol=1e-8).t_events[0]
        if len(events) != 1:
            raise RuntimeError("the target size is not reached")
        return float(events[0])


# ---------------------------------------------------------------- the column in pymrm

def _block_diagonal(blocks):
    """CSC matrix with the dense ``blocks`` (cells, n, n) on its diagonal."""
    cells, n, _ = blocks.shape
    rows = (np.arange(cells * n).reshape(cells, 1, n) + np.zeros((1, n, 1), int)).ravel()
    return csc_array((np.swapaxes(blocks, 1, 2).ravel(), rows, np.arange(0, cells * n * n + 1, n)),
                     shape=(cells * n, cells * n))


class ColumnResult:
    """Solution of ``column``: cell values ``w``, face heights ``z_f`` and the Newton result."""

    def __init__(self, w, z_f, bc, result):
        self.w, self.z_f, self.bc, self.result = w, z_f, bc, result
        self.z = 0.5 * (z_f[1:] + z_f[:-1])

    def top(self):
        """Distribution on the upper face (outflow value)."""
        return compute_boundary_values(self.w, self.z_f, bc=self.bc, axis=0)[2].ravel()

    def at(self, height):
        """Distribution at ``height`` by the cubic through the four nearest cells."""
        k = np.clip(np.searchsorted(self.z, height), 2, len(self.z) - 2)
        near = np.arange(k - 2, k + 2)
        weights = [np.prod([(height - self.z[j]) / (self.z[i] - self.z[j]) for j in near if j != i]) for i in near]
        return np.array(weights) @ self.w[near]


# codehealth: allow params -- the discrete problem: balance, start, grid, dispersion, scheme and guess
def column(balance, w0, cells=100, height=100.0, dispersion=0.0, scheme="upwind", guess=None):
    """Height and size as one steady pymrm system.

    ``d/dz(u_b w - E dw/dz) = source(w)`` with ``w = w0`` at the lower port and ``dw/dz = 0`` at the top.

    Parameters
    ----------
    balance : Balance
        Coalescence and break-up at this gas velocity.
    w0 : numpy.ndarray
        Distribution at the lower port.
    cells : int
        Uniform cells over ``height`` (cm).
    dispersion : float
        Axial dispersion coefficient of the gas ``E``, cm2/s. With ``E = 0`` the problem is an initial value
        problem in ``z``; with ``E > 0`` it needs both ends.
    scheme : {"upwind", "vanleer"}
        Convection scheme.
    guess : numpy.ndarray, optional
        Starting state, shape ``(cells, n)``.
    """
    n = len(balance.x)
    shape, z_f = (cells, n), np.linspace(0.0, height, cells + 1)
    bc = ({"a": 0, "b": 1, "d": w0[None, :]},                     # w = w0 at the lower port
          {"outflow": True})                                      # dw/dz = 0 at the top
    div = construct_div(shape, z_f, nu=0, axis=0)                 # nu = 0: constant cross-section
    grad, grad_bc = construct_grad(shape, z_f, bc=bc, axis=0)
    operator, constant = -dispersion * (div @ grad), -dispersion * (div @ grad_bc)
    limited = None
    if scheme == "upwind":
        conv, conv_bc = construct_convflux_upwind(shape, z_f, bc=bc, v=balance.u_rise, axis=0)
        operator, constant = operator + div @ conv, constant + div @ conv_bc
    else:
        limited = ConvFluxTVD(shape, z_f, bc=bc, tvd_limiter=vanleer, axis=0)
    constant = np.asarray(constant.todense()).ravel()

    def residual(w):
        res = operator @ w.ravel() + constant - balance.source(w).ravel()
        jac = operator - _block_diagonal(balance.jacobian(w))
        if limited is not None:
            flux, flux_jac = limited(w, balance.u_rise)
            res, jac = res + div @ np.asarray(flux).ravel(), jac + div @ flux_jac
        return res.reshape(shape), jac

    start = np.broadcast_to(w0, shape).copy() if guess is None else guess
    out = newton(residual, start, tol=1e-10, maxfev=60, damping="none" if limited is None else "monotone")
    if not out.success:
        raise RuntimeError(f"column: {out.message}")
    return ColumnResult(out.x, z_f, bc, out)


def richardson_column(balance, w0, cells=(50, 100), height=100.0):
    """Upper-port distribution extrapolated from two upwind grids (first order in the cell size)."""
    coarse, fine = (column(balance, w0, m, height).top() for m in cells)
    return 2 * fine - coarse


# codehealth: allow params -- the discrete problem and the place that is read
def dispersed_port(balance, w0, multiple, cells=60, domain=None, port=None):
    """Upper-port distribution with gas dispersion ``multiple`` times the liquid value (van Leer).

    ``domain`` is the height from the lower port to the liquid surface and ``port`` the height read, both in cm above
    the lower port. They follow ``balance.cfg.depth``: the lower port stands 80 cm above the spargers and the upper
    port 20 cm below the surface (p. 1492), so a depth of 200 cm gives 120 and 100.
    Raises ``ValueError`` unless ``0 < port <= domain``, which a depth of 100 cm or less violates with the defaults.
    """
    domain = balance.cfg.depth - LOWER_PORT if domain is None else domain
    port = balance.cfg.depth - LOWER_PORT - 20.0 if port is None else port
    if not 0 < port <= domain:
        raise ValueError(f"port {port:g} cm must lie above the lower port and not above the surface, domain {domain:g} cm; "
                         "for a depth of 100 cm or less set domain and port")
    spread = multiple * liquid_dispersion(balance.u_gas, balance.cfg)
    guess = column(balance, w0, cells, domain, max(spread, 0.0)).w
    return column(balance, w0, cells, domain, spread, "vanleer", guess).at(port)


# ---------------------------------------------------------------- two variants of the rise

def sized_port(u_gas, v0, cfg=BASE, height=100.0):
    """Upper-port mean volume when each size rises at Eq. 10, scaled to the same gas flux at the start.

    Below 1.3 mm the velocity is held at its value for 1.3 mm, since Eq. 10 diverges for small bubbles.
    """
    s = Balance(u_gas, cfg)
    w0 = s.start(v0)
    u = np.minimum(rise_velocity(2 * radius(s.x), cfg), rise_velocity(0.13, cfg))
    u = u * s.u_rise / (u @ w0)
    out = solve_ivp(lambda z, y: s.source(y / u), (0.0, height), u * w0, method="BDF",
                    jac=lambda z, y: s.jacobian(y / u) / u, rtol=1e-7, atol=1e-10)
    if not out.success:
        raise RuntimeError(out.message)
    return s.mean(out.y[:, -1] / u)


# codehealth: allow params -- one gas velocity, one start and the two pressures of the correction
def expanding_port(u_gas, v0, cfg=BASE, rate_at="top", volumes_at="top", slabs=5):
    """Upper-port and equilibrium mean volume when the gas expands as it rises.

    Gas velocity, hold-up, dissipation rate (``g U``) and bubble volumes follow the local pressure in ``slabs``
    slabs of the metre between the ports. ``rate_at``: where the gas velocity is ``u_gas`` ("top" of the liquid or
    "base"); ``volumes_at``: the pressure to which volumes are corrected ("top" or the lower "port").
    """
    cfg = replace(cfg, shear_above=np.inf if u_gas <= cfg.shear_above else 0.0)
    liquid = 1 - holdup(u_gas, cfg)
    pressure = lambda z: cfg.p_top + cfg.rho * GRAVITY * liquid * max(cfg.depth / liquid - z, 0.0)   # noqa: E731
    p_rate = pressure(np.inf if rate_at == "top" else 0.0)
    p_volume = pressure(np.inf if volumes_at == "top" else 80.0)

    def local(z):
        u = u_gas * p_rate / pressure(z)
        return Balance(u, cfg, eps=GRAVITY * u, stretch=p_volume / pressure(z))
    w, slab = local(80.0).start(v0), 100.0 / slabs
    for k in range(slabs):
        s = local(80.0 + slab * (k + 0.5))
        w = s.march(w, slab, rtol=1e-7)[0]
    middle = local(130.0)
    return s.mean(w), middle.mean(middle.equilibrium())


# ---------------------------------------------------------------- scalar results, solved once per run

@dataclass(frozen=True)
class Ports:
    """Fig. 6: gas velocities (cm/s) and mean bubble volumes (cm3) at the lower and the upper port."""

    rates: tuple
    lower: tuple
    upper: tuple

    def first(self, count):
        """The lowest ``count`` gas velocities."""
        return Ports(self.rates[:count], self.lower[:count], self.upper[:count])


@lru_cache(maxsize=48)
def balance_at(u_gas, cfg):
    """``Balance(u_gas, cfg)``, kept for reuse."""
    return Balance(u_gas, cfg)


@lru_cache(maxsize=None)
# codehealth: allow params -- the arguments of one march (cached by them)
def risen(u_gas, v0, heights, cfg=BASE, shape="exponential"):
    """Mean volume and Sauter diameter after each of ``heights`` cm of rise; tuple of pairs."""
    s = balance_at(u_gas, cfg)
    return tuple((s.mean(w), s.sauter(w)) for w in s.march(s.start(v0, shape), heights))


@lru_cache(maxsize=None)
def balanced(u_gas, cfg=BASE):
    """Mean volume and Sauter diameter at equilibrium."""
    s = balance_at(u_gas, cfg)
    w = s.equilibrium()
    return s.mean(w), s.sauter(w)


@lru_cache(maxsize=None)
def approach(u_gas, cfg=BASE, v0=None, share=0.9):
    """Rise (cm) from mean volume ``v0`` to ``share`` of the equilibrium volume; default start 0.5 of it."""
    s, v_eq = balance_at(u_gas, cfg), balanced(u_gas, cfg)[0]
    return s.rise_to(s.start(0.5 * v_eq if v0 is None else v0), share * v_eq)


@lru_cache(maxsize=None)
def extrapolated(u_gas, v0, cfg=BASE):
    """Upper-port mean volume from the pymrm column on 50 and 100 cells."""
    s = balance_at(u_gas, cfg)
    return s.mean(richardson_column(s, s.start(v0)))


# codehealth: allow params -- the arguments of risen for a curve
def port_curve(cfg, ports, rise=100.0, shape="exponential", lower=None):
    """Computed upper-port volumes for the lower-port sizes of ``ports`` (or ``lower``)."""
    lower = ports.lower if lower is None else lower
    return np.array([risen(u, v, (rise,), cfg, shape)[0][0] for u, v in zip(ports.rates, lower)])


def equilibrium_curve(cfg, rates):
    """Equilibrium volumes at ``rates``."""
    return np.array([balanced(u, cfg)[0] for u in rates])


def prominence(curve):
    """Largest value over the larger end value, and its index; 1 when the largest value is at an end."""
    k = int(np.argmax(curve))
    return curve[k] / max(curve[0], curve[-1]), k


def largest_step(curve):
    """Largest ratio of successive values; below 1 the curve falls at every step."""
    return (curve[1:] / curve[:-1]).max()


# ---------------------------------------------------------------- studies: dictionaries of results

CONTACTS = (1.0, 2.0, 3.0)
FIVE = (1.0, 1.5, 2.0, 2.5, 3.0)
CASES = tuple((c, p, e) for c in FIVE for p in (0.75, 1.0, 1.25, 1.5) for e in (0.85, 1.0, 1.193))
CORNERS = tuple((c, p, e) for c in (1.0, 3.0) for p in (0.75, 1.5) for e in (0.85, 1.193))
EXTREME_CORNERS = ((1.0, 0.75, 0.85), (1.0, 1.5, 1.193), (3.0, 0.75, 0.85))   # the corners that hold the extremes of the maxima after 1 and 4 m


def vary(cfg, case):
    """``cfg`` with (contact, hold-up factor, dissipation factor) = ``case``."""
    return replace(cfg, contact=case[0], holdup_factor=case[1], dissipation_factor=case[2])


# codehealth: allow params -- the data, its reading error and two defects
def study_measured(ports, zero_salt, swapped=False, offset=0.0, error=0.0003):
    """C2b and R1: Fig. 6 itself (DIGITISED), without a model.

    ``zero_salt`` is the volume of Fig. 13 without salt; ``error`` the reading error in cm3. Defects: the two
    ports exchanged, or both read ``offset`` cm3 too high.
    """
    low, up = np.array(ports.lower) + offset, np.array(ports.upper) + offset
    if swapped:
        low, up = up, low
    a, b = ports.rates.index(3.493), ports.rates.index(1.746)
    six = Ports(ports.rates[:6], tuple(low[:6]), tuple(up[:6]))
    eight = Ports(ports.rates, tuple(low), tuple(up))
    return {"c2b_lower": low[a] / low[b], "c2b_upper": up[a] / up[b],
            "c2b_lower_worst": (low[a] - error) / (low[b] + error), "c2b_upper_worst": (up[a] + error) / (up[b] - error),
            "c2b_rate_lower": ports.rates[int(np.argmax(low))], "c2b_rate_upper": ports.rates[int(np.argmax(up))],
            "r1_growth_first": up[0] / low[0], "r1_growth_falls": int((np.diff(up / low) < 0).sum()),
            "r1_over_131": up[b] / up[b - 1], "r1_over_262": up[b] / up[b + 1], "r1_fig13": zero_salt / up[-1],
            "r8_constants": max(constant_factor(six.lower), constant_factor(six.upper)),
            "r8_power_law": power_law_factor(six), "r8_power_law_eight": power_law_factor(eight)}


def study_figure(cfg, ports, contacts=CONTACTS, read_at=100.0):
    """R1: upper-port sizes from the pymrm column (Richardson) and their gap to the scipy march."""
    curves = {c: np.array([extrapolated(u, v, replace(cfg, contact=c)) for u, v in zip(ports.rates, ports.lower)])
              for c in contacts}
    gaps = [np.abs(q / port_curve(replace(cfg, contact=c), ports, read_at) - 1).max() for c, q in curves.items()]
    return {"curves": curves, "c11_curve_gap": max(gaps)}


def study_growth(cfg, ports, contacts=CONTACTS):
    """R1: computed growth factor between the ports on the six rates; how many have an inner maximum."""
    six = ports.first(6)
    growth = {c: port_curve(replace(cfg, contact=c), six) / np.array(six.lower) for c in contacts}
    return {"growth": growth, "r1_growth_inner": sum(0 < int(np.argmax(q)) < 5 for q in growth.values())}


def study_shapes(cfg, ports, contacts=FIVE):
    """C1 and C2: equilibrium against gas velocity, and the upper port, for several ``contact``."""
    six = ports.first(6)
    steps, ratios, tops, places = [], [], [], []
    for c in contacts:
        k = replace(cfg, contact=c)
        eq = equilibrium_curve(k, six.rates)
        p, i = prominence(port_curve(k, six))
        steps.append(largest_step(eq)), ratios.append(eq[-1] / eq[0]), tops.append(p), places.append(six.rates[i])
    return {"c1_step": max(steps), "c1_ratio": max(ratios), "c2_prominence": min(tops),
            "c2_at_1746": sum(p == 1.746 for p in places), "c2_prominence_max": max(tops)}


def study_slope(cfg, contacts=CONTACTS, points=24):
    """C1 between the measured rates: largest ratio of successive equilibrium volumes on a fine scan."""
    rates = np.geomspace(0.58, 3.493, points)
    return {"c1_fine_step": max(largest_step(equilibrium_curve(replace(cfg, contact=c), rates)) for c in contacts)}


def study_scan(cfg, ports, cases=CASES):
    """C3: both statements over the inputs that the paper leaves open."""
    six, rows = ports.first(6), []
    for case in cases:
        k = vary(cfg, case)
        eq = equilibrium_curve(k, six.rates)
        p, i = prominence(port_curve(k, six))
        rows.append((six.rates[i], p, largest_step(eq), eq[0] / eq[-1]))
    at, prom, step, fall = np.array(rows).T
    inside = (at > six.rates[0]) & (at < six.rates[-1])
    return {"c3_lost": int((~inside).sum()), "c3_prominence": prom.min(),
            "c3_step": step.max(), "c3_fall_min": fall.min(), "c3_fall_max": fall.max(),
            "c3_at_1310": int((at == 1.31).sum()), "c3_at_1746": int((at == 1.746).sum()),
            "c3_at_2620": int((at == 2.62).sum())}


def study_distance(cfg, ports, cases=CASES, laws=("prince", "luo")):
    """C6 and C7: how far the lowest gas velocity is from equilibrium, over the inputs that the paper leaves open."""
    u, v0, out = ports.rates[0], ports.lower[0], {}
    for law in laws:
        rows = []
        for case in cases:
            k = replace(vary(cfg, case), breakup=law)
            (v, d32), (v_eq, d_eq) = risen(u, v0, (100.0,), k)[0], balanced(u, k)
            rows.append((v / v_eq, d32 / d_eq, approach(u, k, v0) / 100))
        share, area, rise = np.array(rows).T
        out[law] = dict(share_min=share.min(), share_max=share.max(), area_min=area.min(), area_max=area.max(),
                        rise_min=rise.min(), rise_max=rise.max())
    flat = {f"c7_{law}_{k}": v for law, q in out.items() for k, v in q.items()}
    return {**flat, "c6_rise_min": min(q["rise_min"] for q in out.values())}


def rate_of_maximum(volume, low=0.58, high=3.9, points=24):
    """Gas velocity at which ``volume(u)`` is largest: a scan, at most one turning point, a bounded search.

    Returns an end of the range when the curve rises or falls all the way.
    """
    rates = np.geomspace(low, high, points)
    values = np.array([volume(u) for u in rates])
    turns = int(np.count_nonzero(np.diff(np.sign(np.diff(values)))))
    if turns > 1:
        raise RuntimeError(f"{turns} turning points")
    k = int(np.argmax(values))
    if turns == 0:
        return float(rates[k])
    found = minimize_scalar(lambda u: -volume(u), bounds=(rates[k - 1], rates[k + 1]), method="bounded",
                            options=dict(xatol=1e-5))
    return float(found.x)


HEIGHTS = (50.0, 100.0, 200.0, 400.0, 800.0)


def maxima_over_rise(cfg, ports, heights):
    """Gas velocity of the largest mean volume after each of ``heights`` (cm); lower-port sizes by PCHIP."""
    lower = PchipInterpolator(ports.rates, ports.lower)

    def volume(u, i):
        return risen(float(u), float(lower(u)), heights, cfg)[i][0]
    return [rate_of_maximum(lambda u, i=i: volume(u, i)) for i in range(len(heights))]


def study_maximum(cfg, ports, contacts=CONTACTS, heights=HEIGHTS):
    """C4: gas velocity of the largest mean volume after several rises, for several ``contact``."""
    table = {}
    for c in contacts:
        table.update({(c, h): u for h, u in zip(heights, maxima_over_rise(replace(cfg, contact=c), ports, heights))})
    out = {"table": table}
    for h in heights:
        at = [table[c, h] for c in contacts]
        out[f"min_{h / 100:g}m"], out[f"max_{h / 100:g}m"] = min(at), max(at)
    ratios = [table[c, 2 * h] / table[c, h] for c in contacts for h in (100.0, 200.0) if (c, 2 * h) in table]
    return {**out, "ratio": max(ratios)} if ratios else out


def study_corner_maxima(cfg, ports, cases=CORNERS, heights=(100.0, 400.0)):
    """R3: range of the gas velocity of the largest mean volume after 1 and 4 m over ``cases`` (the corners of the scan)."""
    at = np.array([maxima_over_rise(vary(cfg, case), ports, heights) for case in cases])
    out = {f"c3_peak_{name}_{h / 100:g}m": float(f(at[:, i])) for i, h in enumerate(heights)
           for name, f in (("min", np.min), ("max", np.max))}
    return {**out, "lower_after_4m": int((at[:, -1] < at[:, 0]).sum()), "corners": len(at)}


def study_luo_limits(cfg, ports, firsts=(1e-5, 1e-3), cases=CORNERS):
    """R6: range of the upper-port over the equilibrium volume at 0.58 cm/s with the break-up of Luo and Svendsen,
    for each smallest bubble counted in ``firsts`` (cm3), over ``cases``."""
    per = {f: study_distance(replace(cfg, first=f), ports, cases, laws=("luo",)) for f in firsts}
    lows, highs = [q["c7_luo_share_min"] for q in per.values()], [q["c7_luo_share_max"] for q in per.values()]
    return {"c7_luo_share_lo": min(lows), "c7_luo_share_hi": max(highs), "lows": lows, "highs": highs}


def study_stable_cases(cfg, ports, cases=CORNERS):
    """R4: largest distance of the upper-port volume from equilibrium at 4.366 and 5.24 cm/s (with shear) over ``cases``."""
    top3 = Ports(ports.rates[5:], ports.lower[5:], ports.upper[5:])
    gaps = []
    for case in cases:
        k = vary(cfg, case)
        gaps.append(np.abs(port_curve(k, top3)[1:] / equilibrium_curve(k, top3.rates[1:]) - 1).max())
    return {"c5_gap_cases": max(gaps)}


def study_free_causes(cfg, ports, contacts=(2.0, 3.0), efficiency_at=(1.746, 3.493), start=0.030, rise=100.0, points=24):
    """R2: the weak maximum that stays without break-up, and whether it stays when a cause is removed.

    For each ``contact``: the gas velocity of the largest mean volume after ``rise`` cm and that volume over the volume at
    the upper end of the search, without break-up; the same with the dissipation rate in the efficiency held at each gas
    velocity of ``efficiency_at``; and with all gas rates started from the volume ``start`` (cm3). An end of the search
    (3.9 cm/s) means that the maximum has gone.
    """
    lower = PchipInterpolator(ports.rates, ports.lower)
    flat = PchipInterpolator(ports.rates, [start] * len(ports.rates))

    def peak(k, source):
        def volume(u):
            return risen(float(u), float(source(u)), (rise,), k)[0][0]
        u = rate_of_maximum(volume, points=points)
        return u, volume(u) / volume(3.9)
    out = {}
    for c in contacts:
        k = replace(cfg, contact=c, breakup_factor=0.0)
        out[c, "plain"] = peak(k, lower)
        out.update({(c, f"efficiency {a}"): peak(replace(k, efficiency_at=a), lower) for a in efficiency_at})
        out[c, "one size"] = peak(k, flat)
    return out


def study_stable(cfg, ports, contacts=(1.0, 2.0, 2.4, 3.0)):
    """C5: the two highest gas velocities, where the paper finds the size at equilibrium.

    ``step`` is the change of the upper-port volume from 3.493 to 4.366 cm/s, across the switch of laminar shear.
    """
    out = {"share": {}, "growth": {}, "step": {}}
    top3 = Ports(ports.rates[5:], ports.lower[5:], ports.upper[5:])
    for shear in (True, False):
        for c in contacts:
            k = replace(cfg, contact=c, shear_above=cfg.shear_above if shear else np.inf)
            v = port_curve(k, top3)
            out["share"][shear, c] = v[1:] / equilibrium_curve(k, top3.rates[1:])
            out["growth"][shear, c] = v[1:] / np.array(top3.lower[1:])
            out["step"][shear, c] = v[1] / v[0] - 1
    out["c5_gap"], out["c5_gap_no_shear"] = (
        max(np.abs(q - 1).max() for (s, _), q in out["share"].items() if s is shear) for shear in (True, False))
    return out


def factor(computed, data):
    """Largest factor between two sets of volumes."""
    return float(np.exp(np.abs(np.log(np.asarray(computed) / np.asarray(data))).max()))


def constant_factor(data):
    """Largest factor left by the best single constant size."""
    return float(np.sqrt(max(data) / min(data)))


# codehealth: allow params -- the scan of a bounded search
def best_contact(cfg, ports, low=0.5, high=4.0, points=8):
    """The ``contact`` that fits the upper port best (smallest largest factor), and that factor."""

    def score(c):
        return factor(port_curve(replace(cfg, contact=float(c)), ports), ports.upper)
    grid = np.linspace(low, high, points)
    values = np.array([score(c) for c in grid])
    if np.count_nonzero(np.diff(np.sign(np.diff(values)))) != 1:
        raise RuntimeError("the score has no single minimum on the scan")
    k = int(np.argmin(values))
    found = minimize_scalar(score, bounds=(grid[k - 1], grid[k + 1]), method="bounded", options=dict(xatol=1e-4))
    return float(found.x), float(found.fun)


def study_level(cfg, ports, stored=(3.05, 1.42)):
    """C8: factors to the upper-port sizes on the six rates; ``stored`` is a fitted (contact, hold-up factor)."""
    six, out = ports.first(6), {}
    pair = replace(cfg, contact=stored[0], holdup_factor=stored[1])
    out["c8_c1"] = factor(port_curve(replace(cfg, contact=1.0), six), six.upper)
    out["c8_best_c"], out["c8_alone"] = best_contact(cfg, six)
    out["c8_constant"] = constant_factor(six.upper)
    out["c8_pair"] = factor(port_curve(pair, six), six.upper)
    out["c8_pair_eight"] = factor(port_curve(pair, ports), ports.upper)
    out["c8_alone_over_constant"] = out["c8_alone"] / out["c8_constant"]
    out["c8_constant_over_pair"] = out["c8_constant"] / out["c8_pair"]
    return out


def study_swap(cfg, ports, contacts=CONTACTS, firsts=(1e-5, 1e-3)):
    """C9: the two statements with the break-up law of Luo and Svendsen in place of Eq. 32."""
    six, rows = ports.first(6), []
    for first in firsts:
        for c in contacts:
            k = replace(cfg, contact=c, breakup="luo", first=first)
            eq = equilibrium_curve(k, six.rates)
            p, i = prominence(port_curve(k, six))
            area = risen(six.rates[0], six.lower[0], (100.0,), k)[0][1] / balanced(six.rates[0], k)[1]
            rows.append((first, c, six.rates[i], p, largest_step(eq), eq[0] / eq[-1], area))
    _, _, at, prom, step, fall, area = np.array(rows).T
    inside = (at > six.rates[0]) & (at < six.rates[-1])
    return {"rows": rows, "c9_lost": int((~inside).sum()),
            "c9_prominence": prom.min(), "c9_step": step.max(), "c9_fall_min": fall.min(), "c9_fall_max": fall.max(),
            "c9_area_min": area.min(), "c9_area_max": area.max()}


def study_swap_holdup(cfg, ports, law="swarm", contact=1.0, firsts=(1e-5, 1e-3)):
    """C9: the break-up law of Luo and Svendsen with another hold-up law, at one contact-time factor.

    Each row is (smallest bubble counted, rate of the largest upper-port volume, rise of the equilibrium volume
    from the second highest to the highest of the six rates, in %, fall of the equilibrium volume over the six rates).
    """
    six, rows = ports.first(6), []
    for first in firsts:
        k = replace(cfg, contact=contact, breakup="luo", first=first, holdup_law=law)
        eq = equilibrium_curve(k, six.rates)
        _, i = prominence(port_curve(k, six))
        rows.append((first, six.rates[i], 100 * (eq[-1] / eq[-2] - 1), eq[0] / eq[-1]))
    return {"rows": rows, "c9_rise_pct": max(r[2] for r in rows)}


READINGS = (  # (name, changes of the configuration, start distribution, factor or value of the lower-port sizes)
    ("contact length: mean radius", dict(contact_length="mean"), "exponential", 1.0),
    ("contact length: larger radius", dict(contact_length="larger"), "exponential", 1.0),
    ("contact length: smaller radius", dict(contact_length="smaller"), "exponential", 1.0),
    ("smallest eddy 0.1 d", dict(eddy_cut=0.1), "exponential", 1.0),
    ("smallest eddy 0.3 d", dict(eddy_cut=0.3), "exponential", 1.0),
    ("largest bubble 0.16 cm³", dict(last=0.16), "exponential", 1.0),
    ("largest bubble 0.32 cm³", dict(last=0.32), "exponential", 1.0),
    ("start: gamma of order 3", {}, "gamma", 1.0),
    ("start: one size", {}, "one size", 1.0),
    ("lower-port sizes × 0.9", {}, "exponential", 0.9),
    ("lower-port sizes × 1.1", {}, "exponential", 1.1),
    ("lower port 0.018 cm³ at all rates", {}, "exponential", -0.018),
    ("lower port 0.030 cm³ at all rates", {}, "exponential", -0.030),
    ("lower port 0.043 cm³ at all rates", {}, "exponential", -0.043),
    ("water at 20 °C", WATER20, "exponential", 1.0),
    ("hold-up U/25", dict(holdup_law="slip25"), "exponential", 1.0),
    ("hold-up U/(1.2 U + 25)", dict(holdup_law="drift"), "exponential", 1.0),
    ("hold-up from U = 25 φ(1 − φ)^1.4", dict(holdup_law="swarm"), "exponential", 1.0),
)


def reading_curves(cfg, six, reading):
    """Port and equilibrium curves on the six rates for one entry of ``READINGS``."""
    _, changes, shape, scale = reading
    k = replace(cfg, **changes)
    lower = [-scale] * 6 if scale < 0 else [scale * v for v in six.lower]
    return port_curve(k, six, shape=shape, lower=lower), equilibrium_curve(k, six.rates)


def variant_curves(cfg, six, variant):
    """The same for a size-dependent rise or an expanding gas."""
    if variant == "rise by size":
        return np.array([sized_port(u, v, cfg) for u, v in zip(six.rates, six.lower)]), equilibrium_curve(cfg, six.rates)
    at = dict(rate_at="top", volumes_at="top") if variant.endswith("top") else dict(rate_at="base", volumes_at="port")
    return tuple(np.array([expanding_port(u, v, cfg, **at) for u, v in zip(six.rates, six.lower)]).T)


VARIANTS = (("rise by size", "rise velocity of Eq. 10 for each size"),
            ("expansion, top", "gas expands; U_g at the top"), ("expansion, base", "gas expands; U_g at the base"))


# codehealth: allow params -- the study and the subsets the break table runs
def study_readings(cfg, ports, contacts=CONTACTS, readings=READINGS, variants=VARIANTS):
    """R5: the two statements under other readings of the steps the paper leaves open.

    Each row is (reading, c, rate of the largest value, prominence, largest step of the equilibrium curve, fall of the
    equilibrium volume from 0.58 to 3.493 cm/s, upper-port volume over equilibrium volume at 0.58 cm/s).
    """
    six, rows = ports.first(6), []
    jobs = [(r[0], lambda k, r=r: reading_curves(k, six, r)) for r in readings]
    jobs += [(text, lambda k, v=v: variant_curves(k, six, v)) for v, text in variants]
    for name, curves in jobs:
        for c in contacts:
            port, eq = curves(replace(cfg, contact=c))
            p, i = prominence(port)
            rows.append((name, c, six.rates[i], p, largest_step(eq), eq[0] / eq[-1], port[0] / eq[0]))
    ok = [six.rates[0] < r[2] < six.rates[-1] and r[4] < 1 for r in rows]
    return {"rows": rows, "r5_lost": len(rows) - sum(ok), "r5_total": len(rows),
            "r5_prominence": min(r[3] for r in rows), "r5_step": max(r[4] for r in rows),
            "r5_fall_min": min(r[5] for r in rows), "r5_fall_max": max(r[5] for r in rows), "r5_share_max": max(r[6] for r in rows)}


def study_scaling(cfg, rates=(0.58, 3.493), phi=0.05, contacts=CONTACTS):
    """R3: ``V_eq eps^(6/5)`` at one hold-up without buoyant collisions, and the hold-up exponent of ``V_eq``."""
    k = replace(cfg, buoyancy=False)
    groups = []
    for u in rates:
        s = Balance(u, k, phi=phi)
        groups.append(s.mean(s.equilibrium()) * s.eps ** 1.2)
    exponents = []
    for c in contacts:
        for u in (0.58, 1.31, 3.493):
            q = replace(cfg, contact=c)
            pair = [(lambda s: s.mean(s.equilibrium()))(Balance(u, q, phi=holdup(u, q) * f)) for f in (1 / 1.1, 1.1)]
            exponents.append(np.log(pair[1] / pair[0]) / (2 * np.log(1.1)))
    # d ln phi / d ln U of Eq. 11; the size falls while the hold-up exponent stays below 1.2 over this slope
    needed = [1.2 * (1 + 4 * p / (1 - p)) for p in (holdup(u, cfg) for u in rates)]
    return {"r3_group_gap": abs(groups[1] / groups[0] - 1), "r3_exponent_min": min(exponents),
            "r3_exponent_max": max(exponents), "r3_needed_min": min(needed), "r3_needed_max": max(needed)}


def power_law_factor(ports):
    """Largest factor left by ``a U^m`` with one more factor for the upper port: a linear programme."""
    n = len(ports.rates)
    lines = np.c_[np.ones(2 * n), np.tile(np.log(ports.rates), 2), np.r_[np.zeros(n), np.ones(n)]]
    data, one = np.log(np.r_[ports.lower, ports.upper]), np.ones((2 * n, 1))
    out = linprog([0, 0, 0, 1], A_ub=np.block([[lines, -one], [-lines, -one]]), b_ub=np.r_[data, -data],
                  bounds=[(None, None)] * 4)
    if not out.success:
        raise RuntimeError(out.message)
    return float(np.exp(out.fun))


SPARGER_FIT = dict(prince=(0.0116, 1.97), luo=(0.0045, 0.61))     # start volume cm3, contact; fitted once, stored


def study_spargers(cfg, ports, fits=SPARGER_FIT):
    """R8: one rise from the spargers with one start volume at every gas velocity, both curves of Fig. 6."""
    six, out = ports.first(6), {}
    for law, (v0, c) in fits.items():
        k = replace(cfg, contact=c, breakup=law)
        both = np.array([[q[0] for q in risen(u, v0, (80.0, 180.0), k)] for u in ports.rates])
        low, up = both[:6].T
        out[law] = both
        out[f"r8_{law}"] = factor(np.r_[low, up], np.r_[six.lower, six.upper])
        out[f"r8_{law}_eight"] = factor(both.T.ravel(), np.r_[ports.lower, ports.upper])
        out[f"r8_{law}_rate_80"], out[f"r8_{law}_rate_180"] = (six.rates[int(np.argmax(q))] for q in (low, up))
    out["r8_margin"] = power_law_factor(six) / out["r8_prince"]
    return out


def study_dispersion(cfg, ports, multiples=(1.0, 2.0), sign=1.0):
    """C10: the upper port with backmixing of the gas, in multiples of the liquid dispersion coefficient."""
    six, table = ports.first(6), {}
    plain = port_curve(cfg, six)
    for m in multiples:
        table[m] = np.array([(lambda s: s.mean(dispersed_port(s, s.start(v), sign * m)))(balance_at(u, cfg))
                             for u, v in zip(six.rates, six.lower)])
    out = {"table": table, "plain": plain}
    for m, curve in table.items():
        p, i = prominence(curve)
        out[f"c10_drop_{m:g}"], out[f"c10_rate_{m:g}"] = (1 - curve / plain).max(), six.rates[i]
        out[f"c10_least_{m:g}"], out[f"c10_prominence_{m:g}"] = (1 - curve / plain).min(), p
    return out


# codehealth: allow params -- the test condition, the grid ladder and two defects
def study_height_grid(cfg, u_gas, v0, ladder=(25, 50, 100, 200), scheme="upwind", read_at=100.0):
    """C11: upwind cells in height; orders by self-convergence and against scipy's BDF."""
    s = balance_at(u_gas, cfg)
    w0 = s.start(v0)
    orders = observed_orders(lambda m: s.mean(column(s, w0, m, scheme=scheme).top()), ladder)
    values, exact = np.array(orders["values"]), s.mean(s.march(w0, read_at, rtol=1e-11)[0])
    errors = np.abs(values / exact - 1)
    against = np.log2(errors[:-1] / errors[1:])
    return {"values": values, "errors": errors, "self": np.array(orders["orders"]),
            "against": against, "c11_against_min": against.min(), "c11_against_max": against.max(),
            "c11_order_min": min(orders["orders"]),
            "c11_order_max": max(orders["orders"]), "c11_gap": abs((2 * values[2] - values[1]) / exact - 1)}


def study_size_grid(cfg, u_gas, reference, powers=(1.0, 0.5, 0.25, 0.125)):
    """C12: equilibrium volume on four pivot ratios ``2**power``, its orders and its limit."""
    found = observed_orders(lambda m: balanced(u_gas, replace(cfg, ratio=2.0 ** (1 / m)))[0],
                            [1 / p for p in powers])
    errors = np.abs(np.array(found["values"]) / reference - 1)
    against = np.log2(errors[:-1] / errors[1:])
    return {"c12_against_min": against.min(), "c12_against_max": against.max(), "against": against,
            "c12_order_min": min(found["orders"]), "c12_order_max": max(found["orders"]),
            "c12_gap": abs(found["extrapolated"] / reference - 1), "values": found["values"], "orders": found["orders"]}


def study_volume(cfg, u_gas, v0):
    """C13: gas volume at the upper port over the gas volume at the lower port, minus one."""
    s = Balance(u_gas, cfg)
    return {"c13_volume": abs(column(s, s.start(v0), 50).top().sum() - 1)}


def study_jacobian(cfg, u_gas, v0, scale=1.0):
    """C14: exact Jacobian of ``Balance.source`` against central differences on 20 pivots."""
    s = Balance(u_gas, replace(cfg, ratio=2.0))
    return {"c14_jacobian": check_jacobian(lambda w: (s.source(w), scale * s.jacobian(w)), s.start(v0))["max_rel_error"]}


# codehealth: allow params -- the numbers that describe another column
def study_other_column(cfg, u_gas=2.0, v0=0.03, diameter=60.0, depth=400.0, contacts=CONTACTS):
    """Reuse: rise from ``v0`` to 0.9 of the equilibrium volume in another column, m."""
    k = replace(cfg, diameter=diameter, depth=depth)
    return {f"reuse_rise_c{c:g}": approach(u_gas, replace(k, contact=c), v0) / 100 for c in contacts}


def study_inputs(cfg):
    """The hold-up and what follows from it at the lowest velocity and at 3.493 cm/s."""
    out = {}
    for u in (0.58, 3.493):
        phi = holdup(u, cfg)
        out.update({f"r0_phi_{u}": phi, f"r0_rise_{u}": u / phi, f"r0_time_{u}": 100.0 * phi / u})
    return out


def exponential_bars(volumes, bars, shape="exponential"):
    """Largest difference between measured bars and the shares of a distribution with the same mean."""
    volumes, bars = np.asarray(volumes, float), np.asarray(bars, float)
    mean = volumes @ bars / bars.sum()
    edges = np.r_[volumes - 0.5 * (volumes[1] - volumes[0]), volumes[-1] + 0.5 * (volumes[1] - volumes[0])]
    q = edges / mean
    above = np.exp(-q) if shape == "exponential" else np.exp(-3 * q) * (1 + 3 * q + 4.5 * q ** 2)
    return {"r1_fig8": np.abs(above[:-1] - above[1:] - bars).max()}


def tracer_only(u_gas, v0, rate, rise=100.0):
    """Upper-port volume when coalescence runs at a measured ``rate`` (1/(cm3 s)) without break-up."""
    return 1 / (1 / v0 - rate * rise / u_gas)


# ---------------------------------------------------------------- check values

def _balance_rows(u, v0, c, ports):
    s = Balance(u, replace(BASE, contact=c))
    top, eq = s.march(s.start(v0), 100.0)[0], s.equilibrium()
    v_eq = s.mean(eq)
    return dict(V_top=s.mean(top), V_eq=v_eq, d32_top=s.sauter(top), d32_eq=s.sauter(eq),
                area_top_over_eq=s.sauter(eq) / s.sauter(top), L90_cm=s.rise_to(s.start(0.5 * v_eq), 0.9 * v_eq),
                events_per_m=s.events_per_metre(eq))


def _input_rows(ports):
    out = {}
    for u in ports.rates:
        out.update({f"eps_{u}_W_kg": dissipation(u) * 1e-4, f"phi_{u}": holdup(u), f"rise_{u}_cm_s": u / holdup(u)})
    out["residence_time_T_s"] = 100 * holdup(1.746) / 1.746
    for c in (1, 2):
        out[f"K_0.02_0.05_c{c}_T_cm3_s"] = coalescence_kernel(0.02, 0.05, 1.746, replace(BASE, contact=c))
    out["K_0.02_0.05_c2_5.24_cm3_s"] = coalescence_kernel(0.02, 0.05, 5.24)
    for u in (1.746, 5.24):
        eps = dissipation(u)
        out.update({f"b_{v:g}_{u}_1_s": float(prince_breakup(np.array(v), eps)) for v in (0.05, 0.1)})
        out[f"luo_total_0.05_{u}_1_s"] = float(luo_total(0.05, eps))
    out["deckwer_E_T_cm2_s"] = liquid_dispersion(1.746)
    out["rival_constant_size_factor"] = constant_factor(ports.upper)
    out["rival_lower_port_factor"] = factor(ports.lower, ports.upper)
    return out


def _variant_rows(ports):
    lower, out = dict(zip(ports.rates, ports.lower)), {}
    calm = replace(BASE, shear_above=np.inf)
    for u in (4.366, 5.24):
        out[f"V_top_c2_noshear_{u}"] = risen(u, lower[u], (100.0,), calm)[0][0]
        out[f"V_eq_c2_noshear_{u}"] = balanced(u, calm)[0]
    for u in (0.58, 0.873, 1.31, 1.746):
        for h, (v, _) in zip(("0.5", "2", "4"), risen(u, lower[u], (50.0, 200.0, 400.0))):
            out[f"V_{h}m_c2_{u}"] = v
    for u in (1.746, 3.493):
        out[f"V_top_nobreakup_c2_{u}"] = risen(u, lower[u], (100.0,), replace(BASE, breakup_factor=0.0))[0][0]
    out["V_top_gamma3_c2_T"] = risen(1.746, lower[1.746], (100.0,), BASE, "gamma")[0][0]
    for u in (0.58, 1.746):
        s = balance_at(u, BASE)
        out[f"V_top_dispersed_c2_{u}"] = s.mean(dispersed_port(s, s.start(lower[u]), 1.0))
        k = replace(BASE, contact=1.0, breakup="luo")
        d_top, d_eq = risen(u, lower[u], (100.0,), k)[0][1], balanced(u, k)[1]
        out.update({f"d32_top_luo_c1_{u}": d_top, f"d32_eq_luo_c1_{u}": d_eq,
                    f"area_top_over_eq_luo_c1_{u}": d_eq / d_top})
    return out


def check_values(ports):
    """Every row of ``data/check_values.csv`` from the functions of this page (77 pivots)."""
    out = {**_input_rows(ports), **_variant_rows(ports)}
    for u, v0 in zip(ports.rates, ports.lower):
        for c in ((1, 2, 3) if u in (0.58, 1.746, 3.493) else (2,)):
            out.update({f"{name}_c{c}_{u}": x for name, x in _balance_rows(u, v0, c, ports).items()})
    return out

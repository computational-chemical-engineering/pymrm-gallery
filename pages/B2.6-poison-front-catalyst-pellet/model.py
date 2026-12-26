"""B2.6: a poison front in a catalyst pellet, coupled to a stirred reactor.

Notation (reduced): r radius over pellet radius; s free fraction of the sites; theta exposure
(k_D times the time integral of the poison concentration at the surface); phi_J and phi_B Thiele moduli
of the poison and of benzene; alpha poisoned fraction of the pellet; u benzene over its inlet value.
The poison pellet is solved in W = -ln(s), which turns its history into one steady problem per exposure:

    lap W = phi_J^2 (1 - exp(-W)),   W'(0) = 0,   W(1) = theta.

The data are passed in; nothing here loads files or plots.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.linalg import solve_banded
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.sparse import eye_array, kron
from pymrm import NumJac, compute_boundary_values, construct_div, construct_grad, newton
from pymrm.checks import find_roots, observed_orders

RG = 8.314  # J/(mol K)
RUNS = (0, 3)  # runs 1 (413 K) and 4 (346 K): the only ones with exit curves (Figs. 2 and 3)

# Table 2 (p. 383), runs 1 to 5
T = np.array([413.0, 389.7, 356.0, 346.0, 327.7])  # K
CB0 = np.array([1.73, 1.83, 2.00, 2.06, 2.18])  # inlet benzene, mol/m3
CJ0 = np.array([0.032, 0.034, 0.037, 0.038, 0.039])  # inlet thiophene, mol/m3
V0 = np.array([0.598, 0.674, 0.586, 0.607, 0.568]) * 1e-6  # flow rate, m3/s
WCAT = np.array([0.6615, 0.6900, 0.6250, 0.6599, 0.6877]) * 1e-3  # catalyst, kg
PTOT = np.array([1.31, 1.30, 1.31, 1.30, 1.30]) * 1e5  # pressure, Pa
AJ = np.array([0.513, 0.503, 0.486, 0.449, 0.416])  # a_J*, mol/kg
# Table 1 (p. 383): catalyst diameter 1.25 to 1.4 mm; the mean radius is CHOSEN
R_PELLET = 0.5 * 0.5 * (1.25 + 1.40) * 1e-3  # m
R_MAX = 0.7e-3  # m, largest printed radius, used for the bound on phi_J


@dataclass(frozen=True)
class Config:
    """Everything a break row can change. The defaults are the page.

    ``nu`` is the pellet geometry used everywhere (2 sphere, 1 cylinder, 0 slab), ``nu_route`` the geometry
    of the finite-volume route alone, ``wall`` the distance from the last cell centre to the wall in cells.
    """

    nu: int = 2
    nu_route: int = 2
    wall: float = 0.5
    march_sites: bool = True
    march_implicit: float = 1.0
    phi_b_half: float = 5.0
    benzene_diffusion: bool = True
    dj_factor: float = 1.0
    dj_cut: float = 100.0
    gamma: float = 0.2228
    f: float = 0.537
    as_captioned: bool = False
    refit_da: bool = True
    hydrogen_total: bool = False
    rho: float = 1500.0
    fine_factor: int = 2
    base_divisor: int = 1
    n_table: int = 16
    companion_single: bool = False
    exact_volumes: bool = True
    phi_b_max: float = 200.0
    kw_factor: float = 1.0
    n_exposures: int = 96
    fig4_quantity: str = "Phi"
    fig4_kappa: float = 1.0
    fresh_as_printed: bool = False
    fig5_poisoned: bool = False
    fig5_exchanged: bool = False
    shared_refit: bool = True
    shared_at_low: bool = False
    matched_rate: bool = True
    reading_scale: float = 1.0
    curve1_shift: float = 0.0
    edge_factor: float = 1.0


C0 = Config()


# ---------------------------------------------------------------------------------------------------------
# Constants of the source
# ---------------------------------------------------------------------------------------------------------
def constants(i, cfg=C0):
    """Printed constants (Table 3, p. 386) and reduced groups of run ``i`` (0 to 4).

    Returns
    -------
    dict
        ``tau`` feed time of the poison (min), ``Da`` and ``Da1`` poison uptake numbers of the one-type and
        two-type laws, ``kappa`` benzene adsorption number, ``M`` benzene rate number, ``kS`` (m/s),
        ``DJ`` (m2/s), ``kD`` (m3/(mol s)), ``ratio`` c_J0/c_B0.
    """
    arr = lambda k, e: k * np.exp(-e * 1e3 / (RG * T[i]))
    kw, kb = arr(0.588e-2 * cfg.kw_factor, 35.36), arr(0.287e-5, -24.22)
    kd, kd1 = arr(6.183, 12.41), arr(2.367, 9.18)
    pb0 = CB0[i] * RG * T[i]
    ph = PTOT[i] - (0.0 if cfg.hydrogen_total else pb0)
    load = AJ[i] * WCAT[i] / V0[i]
    return dict(tau=load / CJ0[i] / 60.0, Da=kd * load, Da1=kd1 * load, kappa=kb * pb0,
                M=kw * ph * kb * RG * T[i] * WCAT[i] / V0[i], kS=arr(29.08, 17.91),
                DJ=arr(0.856 * cfg.dj_factor, 22.7), kD=kd, ratio=CJ0[i] / CB0[i])


def exit_flat(phi, kappa, M):
    """Exit benzene for a uniform activity ``phi``: the root in (0, 1) of 1 - u = M phi u/(1 + kappa u)."""
    b = 1.0 + M * phi - kappa
    return 2.0 / (b + np.sqrt(b * b + 4.0 * kappa))


# ---------------------------------------------------------------------------------------------------------
# The resolved pellet in pymrm
# ---------------------------------------------------------------------------------------------------------
class Tridiagonal:
    """Direct solver for ``pymrm.newton``: the pellets are independent rows, so the Jacobian has three bands."""

    def factorize(self, jac):
        n = jac.shape[0]
        ab = np.zeros((3, n))
        ab[0, 1:], ab[1], ab[2, :-1] = jac.diagonal(1), jac.diagonal(0), jac.diagonal(-1)
        return _Banded(ab)


class _Banded:
    def __init__(self, ab):
        self.ab = ab

    def solve(self, rhs):
        return solve_banded((1, 1), self.ab, rhs)


U_SLACK = 1e-9  # round-off allowed on 0 <= u <= 1
STATS = dict(solves=0, iterations=0, failed=0, u_min=1.0, u_max=0.0)


class Pellet:
    """``m`` pellets of ``n`` cells, solved together: fields have the shape ``(m, n)``, radius on axis 1.

    Parameters
    ----------
    m, n : int
        Number of exposures and of radial cells (uniform).
    nu : int
        Geometry of the divergence: 2 sphere, 1 cylinder, 0 slab.
    wall : float
        Distance from the last cell centre to the wall in cells; 0.5 is right, 1 is a break row.
    solver : object or None
        Linear solver for ``newton``; None is its sparse LU.
    """

    def __init__(self, m, n, nu=2, wall=0.5, solver=Tridiagonal()):
        self.shape, self.nu, self.solver = (m, n), nu, solver
        self.x_f = np.linspace(0.0, 1.0, n + 1)
        self.x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        self.x_g = self.x_f.copy()  # faces seen by the gradient
        self.x_g[-1] = self.x_c[-1] + wall / n
        self.weight = np.diff(self.x_f ** (nu + 1))  # exact cell volumes, sum 1
        self.div = construct_div(self.shape, self.x_f, nu=nu, axis=1)
        self.lap, self.wall_term = self._laplacian(0.0)

    def bc(self, a):
        # centre: dy/dr = 0 (symmetry);  surface: a dy/dr + y = d, outward normal = +r
        return ({"a": 1, "b": 0, "d": 0}, {"a": a, "b": 1, "d": 1})

    def _laplacian(self, a):
        grad, _, right = construct_grad(self.shape, self.x_g, self.x_c, self.bc(a), axis=1,
                                        shapes_d=(None, (self.shape[0], 1)))
        return self.div @ grad, self.div @ right

    def _add_diagonal(self, mat, d):
        jac = mat.copy()
        jac.setdiag(mat.diagonal() + d.ravel())
        return jac

    def _newton(self, fun, guess, tol=1e-9, **kw):
        out = newton(fun, guess, tol=tol, rtol=1e-13, maxfev=80, solver=self.solver, stagnation=True, **kw)
        STATS["solves"] += 1
        STATS["iterations"] += out.nit
        if not out.success:
            STATS["failed"] += 1
            raise RuntimeError(f"newton: {out.message}")
        return out.x

    def poison(self, phi, theta):
        """Site field after the exposures ``theta``.

        Returns
        -------
        dict
            ``s`` free fraction, ``c`` poison concentration over the surface value, ``alpha`` poisoned
            fraction (volume integral), ``alpha_flux`` the same from the wall flux, ``dalpha`` its derivative
            with respect to the exposure.
        """
        theta = np.broadcast_to(np.asarray(theta, float), (self.shape[0],))[:, None]
        src = (self.wall_term @ theta).reshape(self.shape)

        def fun(w):
            e = np.exp(-w)
            g = (self.lap @ w.ravel()).reshape(self.shape) + src + phi**2 * np.expm1(-w)
            return g, self._add_diagonal(self.lap, -phi**2 * e)

        w = self._newton(fun, front_profile(self.x_c, theta, phi, self.nu))
        s = np.exp(-w)
        rhs = -(self.wall_term @ np.ones_like(theta))
        jac = self._add_diagonal(self.lap, -phi**2 * s)
        lu = (self.solver or _Sparse()).factorize(jac)
        c = lu.solve(np.asarray(rhs).ravel()).reshape(self.shape)
        flux = np.array([compute_boundary_values(w[k], self.x_g, self.x_c, ({"a": 1, "b": 0, "d": 0}, {"a": 0, "b": 1, "d": theta[k, 0]}))[3]
                         for k in range(min(self.shape[0], 3))]).ravel()
        return dict(w=w, s=s, c=c, alpha=-np.expm1(-w) @ self.weight, dalpha=(s * c) @ self.weight,
                    alpha_flux=(self.nu + 1) * flux / phi**2)

    def benzene(self, s, phi_b2, kappa, M=None):
        """Benzene in the pellet on the free sites ``s``.

        ``lap u = phi_b2 s u/(1 + kappa u)``. With ``M`` the surface sees the stirred reactor, which is the
        Robin condition ``(3 M/phi_b2) du/dr + u = 1``; without it the surface value is 1.

        Returns
        -------
        dict
            ``u`` field, ``surface`` value (the reactor exit), ``rate`` volume mean of ``s u/(1 + kappa u)``.
        """
        # Unknown x = 1 - u (converted fraction): a used-up pellet has x = 0, and round-off in the Robin condition,
        # whose coefficient a exceeds 1e6 at small phi_b2, then stays relative to x.
        # surface: a dx/dr + x = 0, the same operator as for u without the inhomogeneous term
        a = 0.0 if M is None else (self.nu + 1) * M / phi_b2
        lap = self.lap if a == 0 else self._laplacian(a)[0]

        def fun(x):
            q = 1.0 + kappa * (1.0 - x)
            g = (lap @ x.ravel()).reshape(self.shape) + phi_b2 * s * (1.0 - x) / q
            return g, self._add_diagonal(lap, -phi_b2 * s / q**2)

        # From u = 0 the first step is the first-order solution, a lower bound on u; the concave rate then
        # makes u rise to the solution, so the iterates stay inside (0, 1).
        x = self._newton(fun, np.ones(self.shape), tol=1e-7, bounds=(-U_SLACK, 1 + U_SLACK))
        u = 1.0 - x
        STATS["u_min"], STATS["u_max"] = min(STATS["u_min"], u.min()), max(STATS["u_max"], u.max())
        if not (u.min() >= -U_SLACK and u.max() <= 1.0 + U_SLACK):
            raise RuntimeError("benzene outside [0, 1]")
        rate = (s * u / (1.0 + kappa * u)) @ self.weight
        surface = 1.0 - compute_boundary_values(x, self.x_g, self.x_c, ({"a": 1, "b": 0, "d": 0}, {"a": a, "b": 1, "d": 0}),
                                                axis=1)[2]
        return dict(u=u, surface=np.asarray(surface).ravel(), rate=rate)


class _Sparse:
    """scipy's sparse LU with the same interface as :class:`Tridiagonal` (round-off companion)."""

    def factorize(self, jac):
        from scipy.sparse.linalg import splu
        return splu(jac)


@lru_cache(maxsize=64)
def pellet(m, n, nu=2, wall=0.5):
    """Operators are assembled once per shape."""
    return Pellet(m, n, nu, wall)


# ---------------------------------------------------------------------------------------------------------
# The two limits
# ---------------------------------------------------------------------------------------------------------
def _resistance(x, nu):
    """theta/phi_J^2 at which a sharp front stands at radius ``x``."""
    if nu == 2:
        return 1 / 6 - x**2 / 2 + x**3 / 3
    if nu == 1:
        return (1 - x**2) / 4 + x**2 * np.log(np.maximum(x, 1e-300)) / 2
    return (1 - x) ** 2 / 2


def core_radius(theta, phi, nu=2):
    """Radius of a sharp front after the exposure ``theta`` (0 when the pellet is used up)."""
    q = np.asarray(theta, float) / phi**2
    lo, hi = np.zeros_like(q), np.ones_like(q)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        up = _resistance(mid, nu) > q
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return np.where(q >= 0.5 / (nu + 1), 0.0, 0.5 * (lo + hi))


def front_profile(r, theta, phi, nu):
    """W of the sharp-front limit: the starting point of Newton."""
    x = core_radius(theta, phi, nu)
    late = theta - phi**2 * (1 - r**2) / (2 * (nu + 1))
    if nu == 2:
        w = r**2 / 6 + x**3 / (3 * r) - x**2 / 2
    elif nu == 1:
        w = (r**2 - x**2) / 4 + x**2 * np.log(np.maximum(x, 1e-300) / r) / 2
    else:
        w = (r - x) ** 2 / 2
    return np.where(x > 0, phi**2 * w * (r > x), np.maximum(late, 0.0))


def shell_limit(theta, phi, nu=2):
    """Poisoned fraction of the sharp shell and its derivative with respect to the exposure."""
    x = core_radius(theta, phi, nu)
    inner = np.where(x > 0, x, 0.5)
    slope = {2: inner - inner**2, 1: -inner * np.log(inner), 0: 1 - inner}[nu]
    with np.errstate(divide="ignore"):
        d = np.where(x > 0, (nu + 1) * inner**nu / (phi**2 * slope), 0.0)
    return 1 - x ** (nu + 1), d


def one_root(f, lo, hi, n_scan, xtol=1e-10):
    """The single root of ``f`` on [lo, hi]; raises when there is none or more than one."""
    out = find_roots(f, lo, hi, n_scan=n_scan, xtol=xtol)
    if len(out["roots"]) != 1 or out["failed"]:
        raise RuntimeError(f"expected one root on [{lo}, {hi}], found {out['roots']}")
    return out["roots"][0]


def limit_error(phi, kind, n, nu=2, n_scan=48):
    """Largest gap between a limit law and the resolved pellet over the whole exposure.

    The gap ``uniform - resolved`` or ``shell - resolved`` is scanned over all exposures; the derivative (from
    ``dalpha``) must change sign once, and its root is the place of the maximum.

    Returns
    -------
    tuple
        (largest gap, exposure where it occurs).
    """
    end = phi**2 / (2 * (nu + 1)) + 12.0
    th = np.geomspace(0.05, end, n_scan)

    def gap(t, m):
        q = pellet(m, n, nu).poison(phi, t)
        a, d = (-np.expm1(-t), np.exp(-t)) if kind == "uniform" else shell_limit(t, phi, nu)
        return a - q["alpha"], d - q["dalpha"]

    g, d = gap(th, n_scan)
    k = int(np.argmax(g))  # bracket only; the maximum is the root of the derivative below
    turns = np.flatnonzero((np.diff(g) > 0)[:-1] & (np.diff(g) < 0)[1:])
    if turns.size != 1 or not 0 < k < n_scan - 1:
        raise RuntimeError("the gap to the limit does not have a single interior maximum")
    t = brentq(lambda z: float(gap(np.array([z]), 1)[1][0]), th[k - 1], th[k + 1], xtol=1e-7)
    return float(gap(np.array([t]), 1)[0][0]), t


def richardson(f, n):
    """Second-order extrapolation from ``n`` and ``2 n`` cells."""
    a, b = np.asarray(f(n), float), np.asarray(f(2 * n), float)
    return b + (b - a) / 3.0


# ---------------------------------------------------------------------------------------------------------
# Studies R1 and R2 and the numerical checks
# ---------------------------------------------------------------------------------------------------------
CONDITIONS = {"TC": (5.0, 3.0, 100.0), "FC": (20.0, 30.0, 1000.0)}  # phi_J, theta, Da; run 1, delta = 1


def condition(tag, n, cfg=C0, nu=2, wall=0.5, companion=False):
    """alpha, dalpha and exit benzene at a check condition on ``n`` cells."""
    phi, theta, da = CONDITIONS[tag]
    q = constants(0)
    p = Pellet(1, n, nu, wall, _Sparse()) if companion else pellet(1, n, nu, wall)
    a = p.poison(phi, theta)
    b2 = q["M"] * phi**2 / da
    u = p.benzene(a["s"], b2, q["kappa"], q["M"])
    return np.array([a["alpha"][0], a["dalpha"][0], u["surface"][0]])


def march(phi, theta, steps, n, sites=True, implicit=1.0):
    """Poisoned fraction by a time march of c and s themselves, with the surface concentration held at 1.

    ``lap c = phi_J^2 s c`` and ``ds/dtheta = -s c``; fields ``(n, 2)``, ``NumJac`` for the sink. ``implicit``
    is 1 for backward Euler, 0.5 for the trapezoidal rule in s; ``sites=False`` drops s from the sink of c.
    """
    p = pellet(1, n)
    # last axis is the field: the Laplacian acts on c (0), minus the identity on s (1)
    mat = (kron(p.lap, np.diag([1.0, 0.0])) + kron(eye_array(n), np.diag([0.0, -1.0]))).tocsc()
    src = np.zeros((n, 2))
    src[:, 0] = np.asarray(p.wall_term @ np.ones(1)).ravel()
    h = theta / steps

    def sink(y):
        c, s = y[..., 0], y[..., 1]
        return np.stack([-phi**2 * (s if sites else 1.0) * c, -h * implicit * s * c], axis=-1)

    nj = NumJac((n, 2))
    y = np.ones((n, 2))
    # c consistent with s = 1 at the start
    y[:, 0] = pellet(1, n).poison(phi, 1e-9)["c"][0]
    for _ in range(steps):
        old = src.copy()
        old[:, 1] += y[:, 1] - h * (1 - implicit) * y[:, 0] * y[:, 1]

        def fun(z):
            g, jac = nj(sink, z)
            return (mat @ z.ravel()).reshape(z.shape) + g + old, mat + jac

        out = newton(fun, y, tol=1e-10)
        if not out.success:
            raise RuntimeError(f"march: {out.message}")
        y = out.x
    return 1.0 - float(y[:, 1] @ p.weight)


def half_activity(phi, phi_b, n, nu=2):
    """Activity of a half-poisoned pellet for a first-order reaction at fixed surface concentration.

    The exposure of half poisoning is found by Newton on ``alpha(theta) = 1/2``; alpha rises with theta
    (``dalpha > 0``), so there is one.
    """
    p = pellet(1, n, nu)
    t = np.log(2.0) + phi**2 / 60.0
    for _ in range(40):
        a = p.poison(phi, t)
        dt = (0.5 - a["alpha"][0]) / a["dalpha"][0]
        t = max(t + dt, 0.2 * t)
        if abs(dt) < 1e-10 * t:
            break
    else:
        raise RuntimeError("half poisoning not found")
    s = p.poison(phi, t)["s"]
    fresh = p.benzene(np.ones_like(s), phi_b**2, 0.0)["rate"][0]
    return p.benzene(s, phi_b**2, 0.0)["rate"][0] / fresh


def half_limits(phi_b):
    """Closed form of :func:`half_activity` for a uniform poison and for a sharp front."""
    g = lambda z: z / np.tanh(z) - 1.0
    x = 0.5 ** (1 / 3)
    b = phi_b / 2**0.5
    return g(b) / g(phi_b), x * g(phi_b * x) / (1 + g(phi_b * x) * (1 - x)) / g(phi_b)


def study_numerics(cfg, check):
    """C1 to C3: the finite volumes against the collocation rows, orders, round-off, and the march."""
    out = {}
    gaps = []
    for tag in CONDITIONS:
        v = richardson(lambda n: condition(tag, n, nu=cfg.nu_route, wall=cfg.wall), 200)
        ref = np.array([check[f"{tag}_{k}"] for k in ("alpha", "dalpha", "uw")])
        out[f"{tag}_values"] = v
        gaps += list(np.abs(v / ref - 1))
    out["c1_gap"] = max(gaps)
    ns = (100, 200, 400, 800)
    lad = observed_orders(lambda n: condition("FC", n, nu=cfg.nu_route, wall=cfg.wall)[0], ns)
    val = np.array(lad["values"], float).ravel()
    out["ladder"] = val
    out["orders"] = np.array(lad["orders"], float).ravel()
    out["c2_order_min"], out["c2_order_max"] = out["orders"].min(), out["orders"].max()
    err = np.abs(val - check["FC_alpha"])
    out["orders_ref"] = np.log2(err[:-1] / err[1:])
    other = condition("FC", 800, cfg, nu=cfg.nu_route, wall=cfg.wall, companion=True)[0]
    if cfg.companion_single:
        other = float(np.float32(other))
    out["roundoff"] = max(abs(other - val[-1]), np.finfo(float).eps)
    out["c2_over_roundoff"] = abs(val[-1] - val[-2]) / out["roundoff"]
    steps = (50, 100, 200)
    phi, theta, _ = CONDITIONS["TC"]
    mar = observed_orders(lambda k: march(phi, theta, k, 100, cfg.march_sites, cfg.march_implicit), steps)
    ref = condition("TC", 100)[0]
    out["march_values"] = np.array(mar["values"], float).ravel()
    out["march_ref"] = ref
    out["c3_gap"] = abs(float(np.ravel(mar["extrapolated"])[0]) / ref - 1)
    out["c3_order"] = float(np.ravel(mar["orders"])[-1])
    err = np.abs(out["march_values"] - ref)
    out["march_orders_ref"] = np.log2(err[:-1] / err[1:])
    p = pellet(3, 200)
    a = p.poison(5.0, np.array([0.3, 3.0, 6.0]))
    volume = a["alpha"] if cfg.exact_volumes else (1 - a["s"]) @ (3 * p.x_c**2 / p.x_c.size)
    out["id_flux"] = float(np.abs(a["alpha_flux"] / volume - 1).max())
    return out


def study_limits(cfg):
    """C4 to C6: where the two limit laws hold."""
    nu = cfg.nu
    eu = lambda phi: float(richardson(lambda n: limit_error(phi, "uniform", n, nu)[0], 100))
    es = lambda phi, n=200: float(richardson(lambda k: limit_error(phi, "shell", k, nu)[0], n))
    return dict(c4_phi=one_root(lambda p: eu(p) - 0.05, 1.0, 3.0, 8, 1e-7),
                c5_phi=one_root(lambda p: es(p) - 0.05, 20.0, 50.0, 8, 1e-6),
                c6_uniform=eu(0.3) / (0.3**2 / 60), c6_shell=80 * es(80.0, 400), eu072=eu(0.72))


def study_half(cfg):
    """C7: the sign of the change of activity at half poisoning."""
    b = cfg.phi_b_half
    if not cfg.benzene_diffusion:
        b = 1e-3  # a uniform benzene field: the activity is the free fraction
        return dict(zip(("c7_uniform", "c7_sharp"), half_limits(b)))
    f = lambda p: float(richardson(lambda n: half_activity(p, b, n, cfg.nu), 200)) - 0.5
    out = dict(zip(("c7_uniform", "c7_sharp"), half_limits(b)))
    out["c7_phi"] = one_root(f, 3.0, 20.0, 8, 1e-7)
    return out


# ---------------------------------------------------------------------------------------------------------
# The source's three models in the reactor
# ---------------------------------------------------------------------------------------------------------
TH = np.r_[0.0, np.geomspace(1e-4, 60.0, 16000)]   # linear interpolation error of F below 2e-6
TH_FIT = np.r_[0.0, np.geomspace(1e-4, 60.0, 4000)]   # for the refits, below 3e-5


def curve_uniform(i, da=None, cfg=C0):
    """One type of sites, uniform poison: columns t (min), c_J/c_J0, u, free fraction, activity."""
    q = constants(i, cfg)
    return curve_two_type(i, cfg=replace(cfg, gamma=1.0, f=1.0), da=q["Da"] if da is None else da)


def curve_two_type(i, cfg=C0, da=None):
    """Two types of sites, eqs. (23) to (29); the main reaction sees type 1 only."""
    q = constants(i, cfg)
    da = q["Da1"] if da is None else da
    p = np.exp(-TH)
    free = cfg.gamma * p + (1 - cfg.gamma) * p**cfg.f
    uptake = cfg.gamma * p + cfg.f * (1 - cfg.gamma) * p**cfg.f
    return np.c_[q["tau"] * (1 - free + TH / da), 1 / (1 + da * uptake), exit_flat(p, q["kappa"], q["M"]), free, p]


def shell_time(i, x, cfg=C0, dj=1.0, rho=None):
    """Time (min) at which the shell of eqs. (35) to (37) has shrunk to the core radius ``x``, in the reactor."""
    q = constants(i, cfg)
    bi = q["kS"] * R_PELLET / (q["DJ"] * dj)
    das = 3 * WCAT[i] * q["kS"] / ((cfg.rho if rho is None else rho) * R_PELLET * V0[i])
    t = q["tau"] * ((1 - x**3) + 3 / das * ((1 - x) + bi * _resistance(x, 2)))
    return t, 1 / (1 + das * x**2 / (1 + bi * x * (1 - x)))


def curve_shell(i, cfg=C0, dj=1.0):
    """The printed shell model: same columns as :func:`curve_uniform`."""
    q = constants(i, cfg)
    x = np.linspace(1.0, 0.0, 4001)
    t, c = shell_time(i, x, cfg, dj)
    out = np.c_[t, c, exit_flat(x**3, q["kappa"], q["M"]), x**3, x**3]
    return np.vstack([out, [t[-1] + 1e-6, 1.0, 1.0, 0.0, 0.0]])


def misfit(curve, obs):
    """Mean squared deviations (thiophene, benzene) of a curve from the digitised points ``obs = (J, B)``."""
    j, b = obs
    t = curve[:, 0]
    return (float(((np.interp(j[0], t, curve[:, 1]) - j[1]) ** 2).mean()),
            float(((np.interp(b[0], t, curve[:, 2]) - b[1]) ** 2).mean()))


def score(curve, obs, i, weight="b"):
    """Criterion (51) with means: ``a`` as printed (weights 1/c0, over c_B0), ``b`` relative (1/c0^2)."""
    j, b = misfit(curve, obs)
    return b + j * (1.0 if weight == "b" else CJ0[i] / CB0[i])


def adsorbed(i, thiophene):
    """a_J* (mol/kg) from eq. (50) on breakthrough points: zero until 10 min before the first point."""
    t = np.r_[0.0, thiophene[0][0] - 10.0, thiophene[0]]
    y = np.r_[0.0, 0.0, thiophene[1]]
    return float(np.trapezoid(1 - y, t)) * 60 * V0[i] * CJ0[i] / WCAT[i]


def study_source(cfg, data):
    """C8 to C11, C15: the printed shell constants, Fig. 6, the panels of Fig. 3, and the insensitivity to D_J."""
    out = {}
    q = [constants(i, cfg) for i in range(5)]
    front = np.array([k["DJ"] / k["kS"] / R_PELLET for k in q])
    out["front"] = front
    out["c8_front_min"], out["c8_front_max"] = front.min(), front.max()
    bound = np.array([R_MAX * np.sqrt(k["kD"] * a * 8900.0 / k["DJ"]) for k, a in zip(q, AJ)])
    out["phi_bound"], out["c9_bound"] = bound, bound.max()
    low = np.array([R_PELLET * np.sqrt(k["kD"] * a * cfg.rho * cfg.dj_cut / k["DJ"]) for k, a in zip(q, AJ)])
    out["phi_low_dj_min"], out["phi_low_dj_max"] = low.min(), low.max()  # phi_J with D_J divided by dj_cut
    fig6 = data["fig6"]
    dev = {}
    for rho in (1000.0, 1500.0, 2500.0):
        d = [shell_time(int(np.abs(T - tk).argmin()), x, cfg, rho=rho)[0] / t - 1 for tk, x, t in fig6]
        dev[rho] = float(np.abs(d).max())
    out["fig6"], out["c10_dev"] = dev, max(dev.values())
    other = {0: 3, 3: 0}
    out["ads"] = {i: adsorbed(i, data["obs"][other[i] if cfg.as_captioned else i][0]) for i in RUNS}
    out["c11_dev"] = max(abs(out["ads"][i] / AJ[i] - 1) for i in RUNS)
    ch = []
    for i in RUNS:
        full = score(curve_shell(i, cfg), data["obs"][i], i)
        ch.append(score(curve_shell(i, cfg, 1 / cfg.dj_cut), data["obs"][i], i) / full - 1)
    out["dj_changes"], out["c15_change"] = ch, max(np.abs(ch))
    return out


# ---------------------------------------------------------------------------------------------------------
# The one-site family in the reactor
# ---------------------------------------------------------------------------------------------------------
def exposures(phi, n):
    """Exposures evenly spaced in the core radius for BOTH limit laws, plus the start and the tail."""
    x = 1 - np.arange(1, n) / n
    return np.unique(np.r_[1e-6, 0.02, -3 * np.log(x), phi**2 * _resistance(x, 2),
                           phi**2 / 6 + np.geomspace(0.05, 14.0, n // 2)])


def cells(phi):
    """Radial cells: at least 5 per front thickness R/phi_J, and at least 200."""
    return max(200, int(np.ceil(5 * phi / 100.0)) * 100)


@lru_cache(maxsize=64)
def poison_table(phi, n_exp, n):
    """Site fields at all exposures; depends on phi_J only."""
    th = exposures(phi, n_exp)
    p = pellet(th.size, n)
    q = p.poison(phi, th)
    return p, th, q["alpha"], q["dalpha"], q["s"]


def poison_curve(i, da, phi, cfg=C0, n_exp=None, n=None):
    """Time (min) and exit thiophene of the resolved pellet; ``da`` is Da_D = 3 Da/phi_J^2 when phi_J = inf."""
    tau = constants(i, cfg)["tau"]
    e = n_exp or cfg.n_exposures
    if np.isinf(phi):
        x = sharp_radii(e)
        with np.errstate(divide="ignore"):
            c = 1 / (1 + da * np.where(x < 1, x / np.maximum(1 - x, 1e-300), np.inf))
        end = tau * (1 + 0.5 / da)
        return np.r_[tau * (1 - x**3 + 3 / da * _resistance(x, 2)), end, end + 1], np.r_[c, 1.0, 1.0]
    _, th, alpha, dalpha, _ = poison_table(phi, e, n or cells(phi))
    return tau * (alpha + th / da), 1 / (1 + da * dalpha)


def sharp_radii(n_exp):
    """Core radii of the sharp-front curve, denser at both ends."""
    return np.r_[1.0, 1 - np.linspace(0, 1, n_exp + 2)[1:-1] ** 1.5]


def curve_one_site(i, da, phi, delta, cfg=C0, n_exp=None, n=None, M=None):
    """The resolved one-site pellet in the reactor: columns t (min), c_J/c_J0, u, free fraction, activity (49)."""
    q = constants(i, cfg)
    M = q["M"] if M is None else M
    p, th, alpha, dalpha, s = poison_table(phi, n_exp or cfg.n_exposures, n or cells(phi))
    b2 = M * phi**2 / (da * delta)
    u = p.benzene(s, b2, q["kappa"], M)["surface"]
    act = (1 - u) * (1 + q["kappa"] * u) / (q["M"] * u)
    return np.c_[q["tau"] * (alpha + th / da), 1 / (1 + da * dalpha), u, 1 - alpha, act]


def curve_sharp(i, dad, delta, cfg=C0, n=400, n_exp=None):
    """phi_J to infinity at fixed Da_D = 3 Da/phi_J^2: an exact front between a dead shell and a fresh core."""
    q = constants(i, cfg)
    e = n_exp or cfg.n_exposures
    x = sharp_radii(e)
    p = pellet(x.size, n)
    f3 = p.x_f**3
    s = np.clip((x[:, None] ** 3 - f3[:-1]) / np.diff(f3), 0, 1)
    u = p.benzene(s, 3 * q["M"] / (dad * delta), q["kappa"], q["M"])["surface"]
    act = (1 - u) * (1 + q["kappa"] * u) / (q["M"] * u)
    t, c = poison_curve(i, dad, np.inf, cfg, e)
    return np.c_[t, c, np.r_[u, 1, 1], np.r_[x**3, 0, 0], np.r_[act, 0, 0]]


def refine(f, grid, values, keep=1):
    """Bounded minimisation in ln(Da) around the ``keep`` lowest local minima of a scan.

    The misfit has several minima in Da when the front is sharp (the breakthrough step passes one measured point
    after another), so a dense scan comes first.

    Returns
    -------
    tuple
        (minimum, Da, label): the label is "interior", or the end of the scan when the lowest value lies there.
    """
    values = np.asarray(values)
    low = 1 + np.flatnonzero((values[1:-1] <= values[:-2]) & (values[1:-1] <= values[2:]))
    k = int(np.argmin(values))  # used as an end check and as a fallback; minima are refined below
    best = (float(values[k]), float(grid[k]), {0: "low end", len(grid) - 1: "high end"}.get(k, "interior"))
    for m in low[np.argsort(values[low])][:keep]:
        r = minimize_scalar(lambda z: f(np.exp(z)), bounds=(np.log(grid[m - 1]), np.log(grid[m + 1])), method="bounded",
                            options=dict(xatol=1e-5))
        if r.fun < best[0]:
            best = (float(r.fun), float(np.exp(r.x)), "interior")
    return best


PHIS = (0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0, 40.0, 60.0, 80.0, np.inf)
DELTAS = (0.03, 0.1, 0.3, 1.0, 3.0)
N_DA = 400


def da_grid(phi, num=N_DA):
    """Da from max(30, 0.8 phi_J^2/3) to 1e5 (below that a sharp front needs over 1.4 feed times); for the
    sharp limit the values are Da_D = 3 Da/phi_J^2 from 0.8 to 3000."""
    if np.isinf(phi):
        return np.geomspace(0.8, 3000.0, num)
    return np.geomspace(max(30.0, 0.8 * phi**2 / 3), 1e5, num)


class Family:
    """All curves of one run at one phi_J: benzene is solved at ``n_table`` values of Da delta only.

    At fixed site fields the exit benzene depends on Da and delta through ``phi_B^2 = M phi_J^2/(Da delta)``, so a
    cubic spline in ``ln(Da delta)`` gives it for any pair. Times and thiophene follow without interpolation.
    """

    def __init__(self, i, phi, deltas, cfg=C0, n_table=None):
        self.i, self.phi, self.sharp = i, phi, np.isinf(phi)
        n_table = n_table or cfg.n_table
        g = da_grid(phi, 2)
        nodes = np.geomspace(g[0] * min(deltas), g[-1] * max(deltas), n_table)
        # a solve that fails raises: no table is built with a hole in it
        u = [curve_at(i, (phi, None, y), 1.0, cfg)[:, 2] for y in nodes]
        self.points = n_table
        self.spline = CubicSpline(np.log(nodes), np.log(np.array(u)))
        self.cfg = cfg

    def scores(self, da, delta, obs):
        """F with the weights a and b."""
        u = np.exp(self.spline(np.log(da * delta)))
        t, c = poison_curve(self.i, da, self.phi, self.cfg)
        j, b = misfit(np.c_[t, c, u], obs)
        return b + CJ0[self.i] / CB0[self.i] * j, b + j


def scan(i, obs, deltas=DELTAS, cfg=C0, phis=PHIS, n_table=None):
    """Scan phi_J, Da and delta for one run, both weights of (51); phi_J = inf is the sharp-front limit.

    Returns
    -------
    dict
        ``profile[delta, w]`` list of (phi_J, F, Da, label), minimised over Da at each phi_J; ``best[delta, w]`` the
        lowest of them; ``solved`` number of benzene curves, ``points`` number of scored (phi_J, Da, delta).
    """
    out = dict(points=0, solved=0, profile={}, best={})
    for phi in phis:
        fam = Family(i, phi, deltas, cfg, n_table)
        out["solved"] += fam.points
        grid = da_grid(phi)
        for d in deltas:
            vals = np.array([fam.scores(x, d, obs) for x in grid])
            out["points"] += len(grid)
            for k, w in enumerate("ab"):
                best = refine(lambda x: fam.scores(x, d, obs)[k], grid, vals[:, k], keep=4)
                out["profile"].setdefault((d, w), []).append((phi, *best))
    for key, prof in out["profile"].items():
        out["best"][key] = min(prof, key=lambda z: z[1])
    return out


def curve_at(i, point, delta, cfg=C0, **kw):
    """Curve of a scan point ``(phi_J, F, Da, ...)``; phi_J = inf is the sharp limit."""
    if np.isinf(point[0]):
        return curve_sharp(i, point[2], delta, cfg, **kw)
    return curve_one_site(i, point[2], point[0], delta, cfg, **kw)


def apparent_m(i, phi, da, delta, n=400):
    """Rate number with which the FRESH pellet gives the exit of eq. (39) (reading ii of the kinetics)."""
    q = constants(i)
    target = exit_flat(1.0, q["kappa"], q["M"])
    p = pellet(1, n)

    def f(z):
        m = q["M"] * np.exp(z)
        return p.benzene(np.ones((1, n)), m * phi**2 / (da * delta), q["kappa"], m)["surface"][0] - target

    if f(14.0) > 0:
        return np.nan  # no such pellet: the wall resistance alone exceeds the target
    return q["M"] * np.exp(brentq(f, -0.1, 14.0, xtol=1e-6))


FINE = 192  # exposures of the converged scores


def base_cells(point, cfg=C0):
    """Cells on which the scan solved a point."""
    return (400 if np.isinf(point[0]) else cells(point[0])) // cfg.base_divisor


def study_scan(cfg, data):
    """R6: all scans. The slow study of the page."""
    out = dict(profile={}, best={}, points=0, solved=0)
    for i in RUNS:
        sc = scan(i, data["obs"][i], cfg=cfg)
        for key in ("points", "solved"):
            out[key] += sc[key]
        for key in ("profile", "best"):
            out[key].update({(i, *k): v for k, v in sc[key].items()})
    return out


def study_grid(cfg, data, base, deltas=DELTAS):
    """Best points solved directly: against the spline, with the cells doubled, and with twice the exposures."""
    ds, dn, de, fine = [], [], [], {}
    for (i, d, w), pt in base["best"].items():
        if d not in deltas:
            continue
        n = base_cells(pt, cfg)
        f = lambda n, e: score(curve_at(i, pt, d, cfg, n=n, n_exp=e), data["obs"][i], i, w)
        f0, f1 = f(n, cfg.n_exposures), f(cfg.fine_factor * n, cfg.n_exposures)
        fine[i, d, w] = f(cfg.fine_factor * n, FINE)
        ds.append(abs(pt[1] / f0 - 1))
        dn.append(abs(f1 / f0 - 1))
        de.append(abs(fine[i, d, w] / f1 - 1))
    return dict(fine=fine, grid_change=max(dn), exposure_change=max(de), spline_change=max(ds))


def study_models(cfg, data):
    """R5: the three printed models on the digitised points of runs 1 and 4: rms thiophene, rms benzene, F_a, F_b."""
    out = {}
    obs = {i: ((data["obs"][3 - i][0] if cfg.as_captioned else data["obs"][i][0]), data["obs"][i][1]) for i in RUNS}
    for i in RUNS:
        for name, c in (("two", curve_two_type(i, cfg)), ("uniform", curve_uniform(i, cfg=cfg)), ("shell", curve_shell(i, cfg))):
            out[i, name] = (*(m**0.5 for m in misfit(c, obs[i])), score(c, obs[i], i, "a"), score(c, obs[i], i, "b"))
    return out


def study_ratio(cfg, data, base, fine):
    """C12 and C13: the one-site family over the two-type model, and the leave-one-out ratios."""
    two = {(i, w): score(curve_two_type(i, cfg), data["obs"][i], i, w) for i in RUNS for w in "ab"}
    ratio = {k: v / two[k[0], k[2]] for k, v in fine.items()}
    loo = {}
    for i in RUNS:
        for d in (0.3, 1.0):
            pt = base["best"][i, d, "b"]
            one, tw = curve_at(i, pt, d, n=2 * base_cells(pt), n_exp=FINE), curve_two_type(i, cfg)
            r = []
            for k in (0, 1):
                for m in range(data["obs"][i][k].shape[1]):
                    o = list(data["obs"][i])
                    o[k] = np.delete(o[k], m, 1)
                    r.append(score(one, o, i) / score(tw, o, i))
            loo[i, d] = (min(r), max(r), len(r))
    main = [v for k, v in ratio.items() if k[1] >= 0.3]
    return dict(two=two, ratio=ratio, loo=loo, c12_min=min(main), c12_wide=min(ratio.values()),
                c13_min=min(v[0] for v in loo.values()))


def study_flat(cfg, data, base):
    """C14: spread over phi_J (0.5 to 80) of the misfit, at delta = 1, with Da refitted or kept as printed."""
    out = {}
    for i in RUNS:
        if cfg.refit_da:
            f = [z[1] for z in base["profile"][i, 1.0, "b"] if np.isfinite(z[0])]
        else:
            f = [score(curve_one_site(i, constants(i)["Da"], p, 1.0), data["obs"][i], i) for p in PHIS if p <= 20]
        out[i] = max(f) / min(f)
    return dict(flat=out, c14_spread=max(out.values()))


def study_thiophene(data):
    """The thiophene curve alone: lowest rms over Da at each phi_J (needs no benzene)."""
    out = {}
    for i in RUNS:
        j = data["obs"][i][0]
        for phi in PHIS:
            f = lambda d: float(np.mean((np.interp(j[0], *poison_curve(i, d, phi)) - j[1]) ** 2))
            grid = da_grid(phi)
            m, d, lab = refine(f, grid, [f(x) for x in grid], keep=4)
            out[i, phi] = (m**0.5, d, lab)
    return out


def study_uniform(data):
    """Da that minimises the uniform law: both weights and the thiophene curve alone."""
    out = {}
    grid = np.geomspace(10.0, 1e5, 60)
    for i in RUNS:
        obs = data["obs"][i]
        for w, f in (("a", lambda d: score(curve_uniform(i, d), obs, i, "a")), ("b", lambda d: score(curve_uniform(i, d), obs, i, "b")),
                     ("thiophene", lambda d: misfit(curve_uniform(i, d), obs)[0])):
            out[i, w] = refine(f, grid, [f(x) for x in grid])
    return out


def study_apparent(data, deltas=(0.3, 1.0)):
    """Reading ii of eq. (39): its constants already hold the fresh pellet's diffusion resistance.

    Six values of Da per phi_J without refinement, so the lowest value is an upper bound of the minimum. Points whose
    phi_B exceeds 200 (wall layer thinner than 2 of the 400 cells) are left out and counted.

    Returns
    -------
    list of tuple
        (run, delta, phi_B, F_a, F_b) for every point; F is nan where phi_B exceeds 200.
    """
    rows = []
    for i in RUNS:
        for d in deltas:
            for phi in (1.0, 3.0, 8.0, 20.0, 40.0, 80.0):
                for da in da_grid(phi, 6):
                    m = apparent_m(i, phi, da, d)
                    pb = np.sqrt(m * phi**2 / (da * d))
                    if not pb <= C0.phi_b_max:
                        rows.append((i, d, pb, np.nan, np.nan))
                        continue
                    c = curve_one_site(i, da, phi, d, n=400, n_exp=48, M=m)
                    rows.append((i, d, pb, score(c, data["obs"][i], i, "a"), score(c, data["obs"][i], i, "b")))
    return rows


def apparent_ratios(rows, two, cfg=C0):
    """Lowest ratio to the two-type model per run, delta and weight, and the number of points left out per run."""
    ratio, skipped = {}, {}
    for i in RUNS:
        skipped[i] = sum(1 for r in rows if r[0] == i and not r[2] <= cfg.phi_b_max)
        for d in sorted({r[1] for r in rows}):
            f = np.array([r[3:] for r in rows if r[0] == i and r[1] == d and r[2] <= C0.phi_b_max])
            for k, w in enumerate("ab"):
                ratio[i, d, w] = float(f[:, k].min()) / two[i, w]
    return ratio, skipped


def study_hydrogen(data):
    """Reading P_H = P (total pressure): lowest one-site scores at delta = 0.3 (three values of phi_J and the sharp limit)."""
    cfg = replace(C0, hydrogen_total=True)
    out = {}
    for i in RUNS:
        sc = scan(i, data["obs"][i], (0.3,), cfg, (8.0, 20.0, 40.0, np.inf), 12)
        for w in "ab":
            out[i, w] = sc["best"][0.3, w][1]
    return out


def hydrogen_ratios(best, data, cfg=C0):
    """The scores of :func:`study_hydrogen` over the two-type model under the same reading."""
    c = replace(cfg, hydrogen_total=True)
    return {k: v / score(curve_two_type(k[0], c), data["obs"][k[0]], *k) for k, v in best.items()}


def study_table(cfg, data, base):
    """Spline tables against a direct solve at the best point of run 1, delta = 0.3, weight b."""
    pt = base["best"][0, 0.3, "b"]
    direct = score(curve_at(0, pt, 0.3), data["obs"][0], 0)
    return dict(spline_one=abs(Family(0, pt[0], DELTAS, cfg).scores(pt[2], 0.3, data["obs"][0])[1] / direct - 1))


FREE = {"none": (), "k_w": ("kw",), "capacity": ("cap",), "K": ("ads",), "k_w and capacity": ("kw", "cap")}


def curve_free(i, gamma, f, da, kw=1.0, cap=1.0, ads=1.0):
    """Uniform poisoning (one type: gamma = f = 1) with factors on k_w, on the capacity a_J* and on K."""
    q = constants(i)
    p = np.exp(-TH_FIT)
    free = gamma * p + (1 - gamma) * p**f
    uptake = gamma * p + f * (1 - gamma) * p**f
    return np.c_[q["tau"] * cap * (1 - free + TH_FIT / da), 1 / (1 + da * uptake), exit_flat(p, q["kappa"] * ads, q["M"] * kw * ads)]


def study_free(cfg, data, labels=tuple(FREE)):
    """Both uniform laws refitted to each run with their poison rate and further constants (``labels``) free.

    Returns
    -------
    dict
        ``(run, model, constants, weight)`` to (F, poison rate number, factors), weight a for k_w only; the model is "one" or "two" (gamma and f
        as printed).
    """
    out = {}
    for i in RUNS:
        obs = observed(i, cfg, data)
        for model, g, f in (("one", 1.0, 1.0), ("two", cfg.gamma, cfg.f)):
            for label in labels:
                names = FREE[label]
                for w in "ab" if label == "k_w" else "b":
                    def fun(z):
                        fac = dict(zip(names, np.exp(z[1:])))
                        return score(curve_free(i, g, f, np.exp(min(z[0], np.log(1e5))), **fac), obs, i, w)
                    runs = [minimize(fun, [np.log(d)] + [k] * len(names), method="Nelder-Mead",
                                     options=dict(maxiter=4000, xatol=1e-6, fatol=1e-13))
                            for d in (60.0, 300.0) for k in ((0.0, -1.0) if names else (0.0,))]
                    r = min(runs, key=lambda r: r.fun)
                    out[i, model, label, w] = (float(r.fun), float(np.exp(min(r.x[0], np.log(1e5)))), *np.exp(r.x[1:]))
    return out


def observed(i, cfg, data):
    """Digitised points (thiophene, benzene) of run ``i``, with the panels of Fig. 3 as assigned or as captioned."""
    return data["obs"][3 - i if cfg.as_captioned else i][0], data["obs"][i][1]


# ---------------------------------------------------------------------------------------------------------
# The fresh rate from Figs. 2 and 4, and the two uniform laws at that rate
# ---------------------------------------------------------------------------------------------------------
U_FRESH_346 = 0.034  # DIGITISED read of the symbol at t = 0 of Fig. 2b; not among the scored points


def fresh_from_figures(cfg, data):
    """Fresh rate over the printed one, from the exit benzene (Fig. 2) and the activity (Fig. 4) at the same time.

    The activity is the rate over the fresh rate at the same concentration (eqs. (1), (49)), so
    ``k_w / k_w,printed = (1 - u)(1 + kappa u)/(M u Phi)`` holds at every point without a deactivation model. Points
    with u below 0.03 or an activity below 0.05 are left out, because there the reading errors dominate.

    Returns
    -------
    dict
        run to the array of factors and ``("time", run)`` to their times (min); ``"t0"`` the factor from the symbol at t = 0 of run 4, where the activity is 1.
    """
    out = {}
    for i in RUNS:
        q = constants(i, cfg)
        fac = lambda u, act: (1 - u) * (1 + cfg.fig4_kappa * q["kappa"] * u) / (q["M"] * u * act)
        t, u = data["obs"][i][1]
        act = np.interp(t, *data["fig4"][i, cfg.fig4_quantity], left=np.nan, right=np.nan)
        ok = (u > 0.03) & (act > 0.05)
        out[i] = fac(u[ok], act[ok])
        out["time", i] = t[ok]
    out["t0"] = fac(U_FRESH_346, 1.0)  # q is that of run 4, the last of RUNS
    return out


def refit_rate(i, gamma, f, kw, obs, w):
    """Lowest score of a uniform law over its poison rate alone, with ``kw`` times the printed k_w."""
    grid = np.geomspace(5.0, 1e5, 40)
    g = lambda d: score(curve_free(i, gamma, f, d, kw), obs, i, w)
    return refine(g, grid, [g(d) for d in grid], keep=2)[0]


def refit_two_type(i, kw, obs, w):
    """The two-type law with its poison rate, gamma and f refitted to one run: (lowest score, gamma, f)."""
    def fun(z):
        return score(curve_free(i, 1 / (1 + np.exp(-z[1])), np.exp(z[2]), np.exp(min(z[0], np.log(1e5))), kw), obs, i, w)
    runs = [minimize(fun, z, method="Nelder-Mead", options=dict(maxiter=6000, maxfev=6000, xatol=1e-6, fatol=1e-12))
            for z in ((np.log(60.0), -1.25, -0.6), (np.log(300.0), 0.0, -1.5))]
    r = min(runs, key=lambda r: r.fun)
    return float(r.fun), float(1 / (1 + np.exp(-r.x[1]))), float(np.exp(r.x[2]))


def study_fresh(cfg, data):
    """One type of sites over two types, both uniform, at the fresh rate of the figures.

    One constant, the poison rate, is refitted to each run in both models; gamma and f of the two-type law stay as printed.

    Returns
    -------
    dict
        ``factors`` of :func:`fresh_from_figures`; ``at[i]`` the named factors (low, median, high and, for run 4, t0);
        ``ratio[i, name, w]`` the ratio of the scores; ``turned[w]`` how many points of run 4 give a rate at which
        one type scores lower, ``below[w]`` which ones.
    """
    fac = fresh_from_figures(cfg, data)
    if cfg.fresh_as_printed:
        fac = {k: v if isinstance(k, tuple) else np.ones_like(v) for k, v in fac.items()}

    def ratio(i, kw, w):
        return refit_rate(i, 1.0, 1.0, kw, data["obs"][i], w) / refit_rate(i, cfg.gamma, cfg.f, kw, data["obs"][i], w)

    at = {i: dict(low=fac[i].min(), median=np.median(fac[i]), high=fac[i].max()) for i in RUNS}
    at[3]["t0"] = fac["t0"]
    out = {(i, k, w): ratio(i, x, w) for i in RUNS for k, x in at[i].items() for w in "ab"}
    below = {w: np.array([ratio(3, x, w) < 1 for x in fac[3]]) for w in "ab"}
    turned = {w: int(b.sum()) for w, b in below.items()}
    return dict(factors=fac, at=at, ratio=out, turned=turned, below=below)


def study_fresh_front(data, fresh, n_fine=384, fine=(0.5, 3.0, np.inf)):
    """The resolved pellet at the median fresh rate of the figures: profiles over phi_J, for delta 0.1, 0.3 and 1.

    The fresh pellet of the figures is slower than the printed one, so the best Da of the uniform end lies at the end of
    the scan and the end of the breakthrough is steep: ``n_fine`` exposures for the values of phi_J in ``fine`` (the
    uniform end, 3 and the sharp limit, where the ratios of the page move by several per cent with fewer), the default
    ``C0.n_exposures`` for the others.
    """
    phis = (0.5, 3.0, 8.0, 20.0, np.inf)
    out = {}
    for i in RUNS:
        kw = float(fresh["at"][i]["median"])
        parts = [scan(i, data["obs"][i], (0.1, 0.3, 1.0), replace(C0, kw_factor=kw, n_exposures=n if n else C0.n_exposures), group, 12)["profile"]
                 for n, group in ((n_fine, tuple(p for p in phis if p in fine)), (None, tuple(p for p in phis if p not in fine))) if group]
        out[i] = {key: sum((p[key] for p in parts), []) for key in parts[0]}
    return out


def front_gain(profile, i, w="b"):
    """Lowest score with a front (phi_J from 3 up) over the score at phi_J = 0.5, delta = 0.3 and 1."""
    low = lambda test: min(z[1] for d in (0.3, 1.0) for z in profile[i][d, w] if test(z[0]))
    return low(lambda p: p >= 3) / low(lambda p: p == 0.5)


def study_refit(cfg, data, fresh):
    """The two-type law with three constants refitted to each run: over the printed one, and against one type of sites.

    Returns
    -------
    dict
        ``two[i, w]`` score at the printed k_w over that of the printed two-type model; ``fresh[i]`` the one-type score
        (one constant refitted) over the two-type score (three refitted) at the median fresh rate, weights b; ``sites[i]`` the gamma and f of the latter.
    """
    two, at_fresh, sites = {}, {}, {}
    for i in RUNS:
        obs = observed(i, cfg, data)
        for w in "ab":
            two[i, w] = refit_two_type(i, 1.0, obs, w)[0] / score(curve_two_type(i, cfg), obs, i, w)
        kw = fresh["at"][i]["median"]
        score_two, *sites[i] = refit_two_type(i, kw, obs, "b")
        at_fresh[i] = refit_rate(i, 1.0, 1.0, kw, obs, "b") / score_two
    return dict(two=two, fresh=at_fresh, sites=sites)


def refit_shared(kw, obs, w, refit=True, gamma=C0.gamma, f=C0.f, starts=((0.25, 0.5), (0.8, 0.15))):
    """The two-type law with one gamma and one f for both runs and a poison rate per run: four constants for two runs.

    Minimises the sum over the runs of the score over the score with the printed gamma and f, at ``kw[i]`` times the
    printed k_w. With ``refit=False`` the given gamma and f are kept.

    Returns
    -------
    tuple
        (gamma, f, dict of run to score).
    """
    base = {i: refit_rate(i, gamma, f, kw[i], obs[i], w) for i in RUNS}
    if not refit:
        return gamma, f, base
    unpack = lambda z: (1 / (1 + np.exp(-z[0])), np.exp(z[1]), np.exp(np.minimum(z[2:], np.log(1e5))))

    def scores(z):
        g, x, da = unpack(z)
        return {i: score(curve_free(i, g, x, d, kw[i]), obs[i], i, w) for i, d in zip(RUNS, da)}

    fun = lambda z: sum(v / base[i] for i, v in scores(z).items())
    runs = []
    for g, x in starts:
        z = [np.log(g / (1 - g)), np.log(x), np.log(100.0), np.log(100.0)]
        for _ in range(2):  # a restart, because one simplex can stall in four dimensions
            r = minimize(fun, z, method="Nelder-Mead", options=dict(maxiter=6000, maxfev=6000, xatol=1e-7, fatol=1e-13))
            z = r.x
        runs.append(r)
    z = min(runs, key=lambda r: r.fun).x
    return float(unpack(z)[0]), float(unpack(z)[1]), scores(z)


def study_shared(cfg, data, fresh):
    """One type of sites (uniform, poison rate per run) over two types with one gamma and f for both runs.

    Returns
    -------
    dict
        ``sites[rate, w]`` the pair (gamma, f), ``two[rate, w, i]`` the two-type score and ``ratio[rate, w, i]`` the one-type
        score over it; the rate is "median", "top" (highest point at 413 K, symbol at t = 0 at 346 K) or "printed" (k_w of Table 3).
    """
    names = {"median": ("median", "median"), "top": ("high", "t0")}
    out = dict(sites={}, two={}, ratio={})
    rates = {r: {i: float(fresh["at"][i][k]) for i, k in zip(RUNS, ks)} for r, ks in names.items()} | {"printed": {i: 1.0 for i in RUNS}}
    for rate, kw in rates.items():
        kw_two = {i: float(fresh["at"][i]["low"]) for i in RUNS} if cfg.shared_at_low else kw
        for w in "ab":
            g, f, two = refit_shared(kw_two, data["obs"], w, cfg.shared_refit)
            out["sites"][rate, w] = (g, f)
            for i in RUNS:
                out["two"][rate, w, i] = two[i]
                out["ratio"][rate, w, i] = refit_rate(i, 1.0, 1.0, kw[i], data["obs"][i], w) / two[i]
    return out


def front_over_shared(profile, shared, i, w, deltas):
    """Lowest score of one type with a front (phi_J and Da refitted to the run) over the shared two-type score."""
    return min(z[1] for d in deltas for z in profile[i][d, w]) / shared["two"]["median", w, i]


def matched_profile(i, obs, kw, phi, deltas=(0.3, 1.0), n_exp=384, n_solve=64, n_table=14, cfg=C0):
    """One type of sites whose FRESH pellet has ``kw`` times the printed rate, whatever its diffusion resistance.

    The intrinsic rate is raised for each value of ``Da delta`` until the fresh pellet gives the exit benzene of the
    law (39) at ``kw`` times the printed constant. Values of ``Da delta`` with no such pellet, or with phi_B above
    ``cfg.phi_b_max`` (wall layer thinner than 2 of the 400 cells), are left out of the scan. Benzene is solved at
    ``n_solve`` exposures and interpolated (monotone cubic in ln u) to ``n_exp``, because at large Da the steep end of the
    breakthrough lies between few exposures.

    Returns
    -------
    dict
        ``(delta, weight)`` to (lowest score over Da, that Da, label of :func:`refine`).
    """
    q, grid = constants(i), da_grid(phi)
    target = exit_flat(1.0, q["kappa"], q["M"] * kw)
    fresh, sharp = pellet(1, 400), np.isinf(phi)
    if sharp:
        x, at = sharp_radii(n_solve), 1 - sharp_radii(n_exp)
        p, here = pellet(x.size, 400), 1 - x
        f3 = p.x_f**3
        s = np.clip((x[:, None] ** 3 - f3[:-1]) / np.diff(f3), 0, 1)
    else:
        p, here, _, _, s = poison_table(phi, n_solve, cells(phi))
        at = exposures(phi, n_exp)
    nodes, logs = [], []
    for y in np.geomspace(grid[0] * min(deltas), grid[-1] * max(deltas), n_table):
        b2 = lambda m: m * (3.0 if sharp else phi**2) / y
        m_of = lambda z: q["M"] * np.exp(z)
        gap = lambda z: fresh.benzene(np.ones((1, 400)), b2(m_of(z)), q["kappa"], m_of(z))["surface"][0] - target
        if gap(12.0) > 0:
            continue
        m = m_of(brentq(gap, -3.0, 12.0, xtol=1e-6))
        if np.sqrt(b2(m)) > cfg.phi_b_max:
            continue
        u = p.benzene(s, b2(m), q["kappa"], m)["surface"]
        nodes.append(y)
        if sharp:  # the used-up pellet closes the curve
            logs.append(np.r_[PchipInterpolator(np.r_[here, 1.0], np.log(np.r_[u, 1.0]))(at), 0.0, 0.0])
        else:
            logs.append(PchipInterpolator(np.log(here), np.log(u))(np.log(at)))
    spline = CubicSpline(np.log(nodes), np.array(logs))
    out = {}
    for d in deltas:
        def scores(da):
            t, c = poison_curve(i, da, phi, n_exp=n_exp)
            j, b = misfit(np.c_[t, c, np.exp(spline(np.log(max(da * d, nodes[0]))))], obs)
            return b + CJ0[i] / CB0[i] * j, b + j
        g = grid[grid * d >= nodes[0] * (1 - 1e-12)]
        v = np.array([scores(da) for da in g])
        for k, w in enumerate("ab"):
            out[d, w] = refine(lambda da: scores(da)[k], g, v[:, k], keep=4)
    return out


MATCHED_PHIS = (3.0, 8.0, np.inf)


def study_matched(data, fresh):
    """Lowest scores of one type with a front whose fresh pellet has the median rate of the figures: run, phi_J, delta, weight."""
    return {(i, phi, *k): v for i in RUNS for phi in MATCHED_PHIS
            for k, v in matched_profile(i, data["obs"][i], float(fresh["at"][i]["median"]), phi).items()}


def matched_ratios(matched, shared, i, w):
    """phi_J to the lowest score (delta 0.3 and 1) over that of two types with the shared site constants."""
    return {phi: min(matched[i, phi, d, w][0] for d in (0.3, 1.0)) / shared["two"]["median", w, i] for phi in MATCHED_PHIS}


READING = (0.7, 0.004)  # min and ordinate: the reading errors of the sidecars of Figs. 2 and 3


def study_reading(data, fresh, scale=1.0, draws=16, seed=3, refit=True):
    """The front over the shared two-type fit at 413 K (weights a) when every point is moved by a random reading error.

    Normal errors with the standard deviations ``READING`` times ``scale``; the fresh rate stays at the median of the
    figures. Both models are refitted to each draw, the two-type law from one start near its fit to the points themselves
    (with ``refit=False`` it keeps the printed gamma and f).

    Returns
    -------
    ndarray
        Shape (draws, 2): per draw the lowest score of the front and the score of one uniform type, each over the score of
        the two types.
    """
    kw = {i: float(fresh["at"][i]["median"]) for i in RUNS}
    cfg = replace(C0, kw_factor=kw[0])
    family = [Family(0, phi, (0.3, 1.0), cfg) for phi in (8.0, 20.0, np.inf)]
    rng = np.random.default_rng(seed)

    def lowest(fam, d, obs):
        g = da_grid(fam.phi, 150)
        f = lambda da: fam.scores(da, d, obs)[0]
        return refine(f, g, [f(da) for da in g], keep=3)[0]

    out = []
    for _ in range(draws):
        obs = {i: tuple(o + scale * np.vstack([rng.normal(0, e, o.shape[1]) for e in READING]) for o in data["obs"][i]) for i in RUNS}
        two = refit_shared(kw, obs, "a", refit, starts=((0.86, 0.05),))[2][0]
        front = min(lowest(fam, d, obs[0]) for fam in family for d in (0.3, 1.0))
        out.append((front / two, refit_rate(0, 1.0, 1.0, kw[0], obs[0], "a") / two))
    return np.array(out)


def study_curve1(cfg, data):
    """Curve 1 of Fig. 2, the authors' own two-type curve (DIGITISED), against the points and against Table 3.

    Between the first and the last read of the curve; a monotone cubic runs through the 12 reads.

    Returns
    -------
    dict
        run to ``n`` points, ``drawn`` and ``table3`` (rms deviation of the measured benzene from the drawn curve and from the
        two-type curve of Table 3), ``gap`` and ``above`` (rms and largest value of drawn minus Table 3 at the reads), ``factor`` on
        k_w that brings the Table 3 curve closest to the drawn one and ``left``, the rms that remains.
    """
    out = {}
    for i in RUNS:
        t, u = data["curve1"][i]
        t = t + cfg.curve1_shift
        tm, um = data["obs"][i][1]
        ok = (tm >= t[0]) & (tm <= t[-1])
        rms = lambda y: float(np.sqrt(np.mean(y**2)))
        table3 = lambda at, kw=1.0: np.interp(at, *curve_two_type(i, replace(cfg, kw_factor=kw)).T[[0, 2]])
        r = minimize_scalar(lambda z: rms(table3(t, np.exp(z)) - u), bounds=(-1.0, 0.5), method="bounded", options=dict(xatol=1e-8))
        out[i] = dict(n=int(ok.sum()), drawn=rms(PchipInterpolator(t, u)(tm[ok]) - um[ok]), table3=rms(table3(tm[ok]) - um[ok]),
                      gap=rms(u - table3(t)), above=float((u - table3(t)).max()), factor=float(np.exp(r.x)), left=float(r.fun))
    return out


def study_edges(cfg):
    """The activity (first-order reactant, fixed surface concentration) of the limit laws at the 5 % edges of the poisoned fraction.

    Returns
    -------
    dict
        ``shell[phi_B]`` the largest error of a sharp shell at equal exposure, phi_J = 33.1; ``uniform[phi_B]`` that of the
        uniform law at phi_J = 1.8.
    """
    out = dict(shell={}, uniform={})
    for kind, phi, moduli in (("shell", 33.1, (5.0, 20.0)), ("uniform", 1.8, (1.0, 5.0, 20.0, 50.0))):
        phi *= cfg.edge_factor
        th = exposures(phi, 40)
        p, one = pellet(th.size, 800), pellet(1, 800)
        s = p.poison(phi, th)["s"]
        for pb in moduli:
            fresh = one.benzene(np.ones((1, 800)), pb**2, 0.0)["rate"][0]
            act = p.benzene(s, pb**2, 0.0)["rate"] / fresh
            if kind == "shell":
                law = sharp_front_activity(np.clip(core_radius(th, phi), 1e-6, 1 - 1e-9), pb)
            else:
                law = p.benzene(np.repeat(np.exp(-th)[:, None], 800, 1), pb**2, 0.0)["rate"] / fresh
            out[kind][pb] = float(np.abs(act - law).max())
    return out


def sharp_front_activity(x, phi_b):
    """Activity of a pellet with a sharp front at core radius ``x``: first-order reactant, over the fresh pellet's rate."""
    h = lambda z: z / np.tanh(z) - 1  # rate of a sphere with modulus z, over 4 pi D R c
    return 1 / ((1 / x - 1) + 1 / (x * h(phi_b * x))) / h(phi_b)


def study_fig5(cfg, data, shared):
    """Fig. 5 without exit curve or poison rate: rms deviation of the free fraction at the measured activity.

    Returns
    -------
    dict
        run to (two types, eq. (28); uniform poisoning of one type; sharp front with one modulus fitted; that modulus;
        two types with the shared refitted gamma and f, weights a and b).
    """
    x = np.linspace(1e-2, 1, 4000)
    out = {}
    for i, (act, free) in data["fig5"].items():
        free = 1 - free if cfg.fig5_poisoned else free
        act, free = (free, act) if cfg.fig5_exchanged else (act, free)
        rms = lambda y: float(np.sqrt(np.mean((y - free) ** 2)))
        g = lambda z: rms(np.interp(act, sharp_front_activity(x, np.exp(z)), x**3))
        z = np.linspace(-1.0, 4.0, 26)
        k = int(np.argmin([g(v) for v in z]))
        r = minimize_scalar(g, bounds=(z[max(k - 1, 0)], z[min(k + 1, 25)]), method="bounded", options=dict(xatol=1e-7))
        two = lambda g, f: rms(g * act + (1 - g) * act**f)
        out[i] = (two(cfg.gamma, cfg.f), rms(act), float(r.fun), float(np.exp(r.x)), *(two(*shared["sites"]["median", w]) for w in "ab"))
    return out


# ---------------------------------------------------------------------------------------------------------
# Check values: every row of data/check_values.csv from the page's own functions
# ---------------------------------------------------------------------------------------------------------
def check_rows(data):
    """The page's value for each row of the check table."""
    out = {}
    for i in RUNS:
        q = constants(i)
        out |= {f"run{i + 1}_{k}": q[k] for k in ("tau", "Da", "Da1", "kappa", "M")}
        obs = data["obs"][i]
        out[f"run{i + 1}_F_two_type"] = score(curve_two_type(i), obs, i)
        out[f"run{i + 1}_F_uniform_printed"] = score(curve_uniform(i), obs, i)
    src = study_source(C0, data)
    out |= {f"run{i + 1}_DJ_over_kS_R": v for i, v in enumerate(src["front"])}
    out["run5_phiJ_upper_bound"] = src["phi_bound"][4]
    q = constants(0)
    for tag, (phi, theta, da) in CONDITIONS.items():
        a, d, u = richardson(lambda n: condition(tag, n), 200)
        out |= {f"{tag}_alpha": a, f"{tag}_dalpha": d, f"{tag}_uw": u, f"{tag}_phiB": np.sqrt(q["M"] * phi**2 / da),
                f"{tag}_t_min": q["tau"] * (a + theta / da), f"{tag}_cJ_ratio": 1 / (1 + da * d)}
    lim = study_limits(C0)
    slab = lambda t: 3 * (np.sqrt(2 * t) - np.sqrt(2 * (t - 1 + np.exp(-t))))
    r = minimize_scalar(lambda t: -slab(t), bounds=(0.2, 3.0), method="bounded", options=dict(xatol=1e-7))
    out |= {"uniform_error_phiJ_0.72": lim["eu072"], "shell_error_slab_constant": -r.fun,
            "shell_error_phiJ_80_times_80": lim["c6_shell"], "phiJ_uniform_5pct": lim["c4_phi"], "phiJ_shell_5pct": lim["c5_phi"]}
    hl = half_limits(5.0)
    out |= {"activity_half_uniform": hl[0], "activity_half_sharp_front": hl[1]}
    for p in (1.0, 40.0):
        out[f"activity_half_phiJ_{p:g}"] = float(richardson(lambda n: half_activity(p, 5.0, n), 200))
    out["phiJ_activity_equals_free_sites"] = study_half(C0)["c7_phi"]
    out["run1_F_one_site_Da1000_phiJ8"] = score(curve_one_site(0, 1000.0, 8.0, 1.0), data["obs"][0], 0)
    return out


# ---------------------------------------------------------------------------------------------------------
# Claims from the studies
# ---------------------------------------------------------------------------------------------------------
def claims_from(cfg, only, data, check, base):
    """Claim values of the studies in ``only`` under ``cfg``.

    ``base`` holds the results of the slow studies (``scan``, ``grid``, ``apparent``, ``hydrogen``, ``free``, ``fresh``,
    ``fresh_front``, ``refit``, ``shared``, ``matched``, ``reading``), which break rows reuse: a defect of the two-type model or of the data treatment does not change them.
    """
    D = {}
    pick = lambda r, *names: D.update({k: float(r[k]) for k in names if k in r})
    if "numerics" in only:
        pick(study_numerics(cfg, check), "c1_gap", "c2_order_min", "c2_order_max", "c2_over_roundoff", "c3_gap", "c3_order", "id_flux")
    if "limits" in only:
        pick(study_limits(cfg), "c4_phi", "c5_phi", "c6_uniform", "c6_shell")
    if "half" in only:
        pick(study_half(cfg), "c7_uniform", "c7_sharp", "c7_phi")
    if "source" in only:
        r = study_source(cfg, data)
        pick(r, "c8_front_min", "c8_front_max", "c9_bound", "c10_dev", "c11_dev", "c15_change", "phi_low_dj_min", "phi_low_dj_max")
        D |= {"c11_aj_413": r["ads"][0], "c11_aj_346": r["ads"][3]}
    if "models" in only:
        for (i, name), v in study_models(cfg, data).items():
            tag = f"{name}_{int(T[i])}"
            D |= {f"r5_rmsJ_{tag}": v[0], f"r5_rmsB_{tag}": v[1], f"r5_Fa_{tag}": v[2], f"r5_Fb_{tag}": v[3]}
    if "ratio" in only:
        r = study_ratio(cfg, data, base["scan"], base["grid"]["fine"])
        pick(r, "c12_min", "c12_wide", "c13_min")
        low = lambda i, w, dmin: min(v for k, v in r["ratio"].items() if k[0] == i and k[2] == w and k[1] >= dmin)
        for i in RUNS:
            for w in "ab":
                D[f"c12_{w}_{int(T[i])}"] = low(i, w, 0.3)
                D[f"c12_wide_{w}_{int(T[i])}"] = low(i, w, 0.0)
            D[f"c13_{int(T[i])}"] = min(r["loo"][i, d][0] for d in (0.3, 1.0))
        D["read_ii_min"] = min(apparent_ratios(base["apparent"], r["two"], cfg)[0].values())
        D["read_hydrogen_min"] = min(hydrogen_ratios(base["hydrogen"], data, cfg).values())
    if "free" in only:
        r = base["free"] if cfg == C0 else study_free(cfg, data, ("k_w", "capacity"))
        for i in RUNS:
            t, q = int(T[i]), constants(i, cfg)
            two = {w: score(curve_two_type(i, cfg), observed(i, cfg, data), i, w) for w in "ab"}
            for w in "ab":
                D[f"free_kw_{w}_{t}"] = r[i, "one", "k_w", w][0] / two[w]
                D[f"free_kw_both_{w}_{t}"] = r[i, "one", "k_w", w][0] / r[i, "two", "k_w", w][0]
            fac = r[i, "one", "k_w", "b"][2]
            D[f"free_kw_factor_{t}"] = fac
            D[f"free_cap_b_{t}"] = r[i, "one", "capacity", "b"][0] / two["b"]
            D[f"fresh_exit_{t}"] = exit_flat(1.0, q["kappa"], q["M"])
            D[f"free_exit_{t}"] = exit_flat(1.0, q["kappa"], q["M"] * fac)
            u = data["obs"][i][1][1]
            D[f"free_activity_{t}"] = max((1 - u) * (1 + q["kappa"] * u) / (q["M"] * fac * u))
    if "fresh" in only:
        r = base["fresh"] if cfg == C0 else study_fresh(cfg, data)
        for i in RUNS:
            t = int(T[i])
            D |= {f"kwfig_{k}_{t}".replace("_median", ""): float(v) for k, v in r["at"][i].items()}
            D |= {f"kwfig_ratio_{k}_{w}_{t}".replace("_median", ""): r["ratio"][i, k, w] for k in r["at"][i] for w in "ab"}
            D[f"kwfig_points_{t}"] = len(r["factors"][i])
        D |= {f"kwfig_turned_{w}_346": n for w, n in r["turned"].items()}
        D["kwfig_sign_413"] = max(r["ratio"][0, k, w] for k in r["at"][0] for w in "ab")
        D["kwfig_sign_346"] = min(r["ratio"][3, k, w] for k in ("median", "t0") for w in "ab")
        prof = base["fresh_front"]
        if cfg.fresh_as_printed:
            prof = {i: {(d, w): v for (j, d, w), v in base["scan"]["profile"].items() if j == i} for i in RUNS}
        D |= {f"kwfig_front_{w}_{int(T[i])}": front_gain(prof, i, w) for i in RUNS for w in "ab"}
        D["kwfig_front_two_413"] = max(front_gain(prof, 0, w) * r["ratio"][0, "median", w] for w in "ab")
    if "shared" in only:
        r = base["shared"] if cfg == replace(C0, matched_rate=cfg.matched_rate) else study_shared(cfg, data, base["fresh"])
        table = base["matched"] if cfg.matched_rate else {(i, z[0], d, w): z[1:] for i in RUNS for (d, w), prof in base["fresh_front"][i].items() for z in prof}
        for i in RUNS:
            for w in "ab":
                D[f"matched_{w}_{int(T[i])}"] = min(matched_ratios(table, r, i, w).values())
        D["matched_sharp_a_413"] = matched_ratios(table, r, 0, "a")[np.inf]
        for w in "ab":
            for rate, tag in (("median", ""), ("top", "top_")):
                D |= {f"shared_ratio_{tag}{w}_{int(T[i])}": r["ratio"][rate, w, i] for i in RUNS}
            D[f"shared_gamma_{w}"], D[f"shared_f_{w}"] = r["sites"]["median", w]
            if w == "b":  # with weights a gamma goes to 0 at the printed rate
                D["shared_gamma_printed_b"], D["shared_f_printed_b"] = r["sites"]["printed", w]
            for i in RUNS:
                D[f"shared_front_ratio_{w}_{int(T[i])}"] = front_over_shared(base["fresh_front"], r, i, w, (0.3, 1.0))
                D[f"shared_front_stress_{w}_{int(T[i])}"] = front_over_shared(base["fresh_front"], r, i, w, (0.1,))
    if "reading" in only:
        r = base["reading"] if cfg == C0 else study_reading(data, base["fresh"], cfg.reading_scale, draws=4, refit=cfg.shared_refit)
        D |= {"reading_low_413": float(r[:, 0].min()), "reading_high_413": float(r[:, 0].max()), "reading_uniform_low_413": float(r[:, 1].min())}
    if "curve1" in only:
        for i, v in study_curve1(cfg, data).items():
            t = int(T[i])
            D |= {f"curve1_drawn_rms_{t}": v["drawn"], f"curve1_table3_rms_{t}": v["table3"], f"curve1_left_{t}": v["left"]}
            if i == 3:
                D |= {"curve1_above_346": v["above"], "curve1_factor_346": v["factor"]}
    if "edges" in only:
        r = study_edges(cfg)
        D |= {"edge_shell_phiB5": r["shell"][5.0], "edge_shell_phiB20": r["shell"][20.0], "edge_uniform_max": max(r["uniform"].values())}
    if "refit" in only:
        r = base["refit"] if cfg == C0 else study_refit(cfg, data, base["fresh"])
        D |= {f"refit_two_{w}_{int(T[i])}": v for (i, w), v in r["two"].items()}
        D |= {f"refit_fresh_b_{int(T[i])}": v for i, v in r["fresh"].items()}
    if "fig5" in only:
        r = study_fig5(cfg, data, base["shared"])
        for k, name in enumerate(("two", "uniform", "front")):
            D |= {f"fig5_{name}_run{i + 1}": v[k] for i, v in r.items()}
        for k, name in ((0, "printed"), (4, "shared_a"), (5, "shared_b")):
            D[f"fig5_uniform_worse_{name}"] = sum(v[1] > v[k] for v in r.values())
            D[f"fig5_front_wins_{name}"] = sum(v[2] < v[k] for v in r.values())
    if "skipped" in only:
        q = apparent_ratios(base["apparent"], {(i, w): 1.0 for i in RUNS for w in "ab"}, cfg)[1]
        D |= {"read_ii_skipped_413": q[0], "read_ii_skipped_346": q[3]}
    if "flat" in only:
        pick(study_flat(cfg, data, base["scan"]), "c14_spread")
    if "grid" in only:
        pick(base["grid"] if cfg == C0 else study_grid(cfg, data, base["scan"], (0.03,)), "grid_change", "exposure_change")
    if "table" in only:
        D["spline_change"] = base["grid"]["spline_change"] if cfg == C0 else study_table(cfg, data, base["scan"])["spline_one"]
    if "thiophene" in only:
        r = study_thiophene(data if not cfg.as_captioned else dict(obs={i: data["obs"][3 - i] for i in RUNS}))
        for i in RUNS:
            D[f"thio_uniform_{int(T[i])}"] = r[i, 0.5][0]
            D[f"thio_sharp_{int(T[i])}"] = min(r[i, p][0] for p in PHIS if p >= 8)
    return D

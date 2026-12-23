"""Luo and Svendsen (1996) breakage kernel and a breakage-only population balance (page J2.8).

The kernel (Eqs. 9-29 of the paper) is NumPy and SciPy: the eddy integral of Eq. 27 in incomplete
gamma functions, Gauss-Legendre rules in the breakage volume fraction f. The balance is a fixed
pivot solved by ``pymrm.newton``, with an adjoint Volterra equation as the second route. SI units;
every rate is Omega_B/[(1 - eps_d) n] in 1/s. No plotting and no data loading here.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from pymrm import newton
from pymrm.checks import check_jacobian, find_roots, observed_orders
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import gamma, gammaincc, roots_jacobi

G13 = gamma(1 / 3)
LG = lru_cache(maxsize=None)(np.polynomial.legendre.leggauss)   # nodes and weights, computed once


@dataclass(frozen=True)
class Config:
    """Constants, properties, readings and numerical settings; a break row changes one of them."""

    # constants of the paper (p. 1228-1229)
    alpha: float = 1.5             # energy spectrum, Eq. 14
    betat: float | None = None     # beta-tilde; None is (3/5) Gamma(1/3) alpha, Eq. 12
    beta: float | None = None      # beta; None is 8 beta-tilde/(3 pi), Eq. 12
    c3_from: str = "gamma"         # "gamma": 15/[2 (2 pi)^(2/3) Gamma(1/3)]; "alpha": 9 alpha/[2 (2 pi)^(2/3) beta-tilde]
    printed_c3: float = 0.822
    printed_betat: float = 2.41
    r_low: float = 11.4            # lambda_min/lambda_d, printed range (p. 1229)
    r_high: float = 31.4
    # properties: water at 25 C is CHOSEN; sigma_ow is printed (Figs. 3, 6, 7)
    sigma_aw: float = 0.0720       # N/m
    sigma_ow: float = 0.05         # N/m
    rho: float = 997.0             # kg/m3
    nu: float = 0.893e-6           # m2/s
    # model parts a defect can change
    cf_kind: str = "area"          # "area": Eq. 22; "f": min(f, 1 - f)
    eddy_power: float = 4.0        # eddy number density as lambda^(-eddy_power), Eq. 15
    gamma_p2: float = 5 / 11       # second exponent, gamma route of the route comparison only
    half: float = 0.5              # the factor of Eq. 28
    figure_factor: float = 2.0     # factor on Eq. 28 that the drawn curves of Figs. 5 to 7 are scored with
    limit_power: float = 8 / 11    # large-bubble shape c_f^(-limit_power)
    # quadrature in f
    n_first: int = 300             # first interval of 0.05, mapped f = 0.05 s^5
    n_rest: int = 40
    gauss_n: int = 10              # the scored reading: Gauss points per 0.05 interval
    gauss_scan: tuple = tuple(range(6, 17))
    single_n: int = 46             # the alternative: one Gauss rule on 0 < f < 1
    # conditions of single claims
    edge_weight_d: float = 1e-4    # m, oil drop on which the edge exponent is tried as a quadrature weight
    edge_weight_n: int = 20        # its number of points in the first interval
    c7_small: tuple = (1.5e-3, 1.0)  # (d, eps) of the smallest digitised point of Fig. 5
    betat_alt: float = 2.0         # measured value printed on p. 1228
    c7_extra: tuple = ()           # further (d, eps) in the eddy-limit comparison
    c8_reference_xi: float = 0.0   # xi_min of the reference rate in the deficit
    exponent_rule: str = "exact"   # C12
    fig7_rule: str = "exact"       # C13
    laso_curve: str = "eq28"       # C15: "eq28" or "drawn"
    hesketh_cond: tuple = (3e-3, 13.3)
    px_fig1: float = 0.0054        # one pixel in eta v on Fig. 1 (sidecar luo1996-fig1.meta.yaml)
    px_fig2: float = 0.0013        # one pixel in the fraction on Fig. 2 (sidecar luo1996-fig2.meta.yaml)
    read_err_fig1: float = 0.01    # reading error of the circles of Fig. 1 (sidecar: +-0.01, 2 px)
    sigma_alt: float = 0.0705      # N/m, an unprinted step that takes Figs. 1 and 2 to about one pixel
    # population balance (CHOSEN)
    d0: float = 6e-3
    eps_pbe: float = 1.0
    taus: tuple = (1.0, 2.0, 10.0)
    pivots: tuple = (81, 161, 321)
    v_first: float = 1e-12         # first pivot, in units of the feed volume
    one_point: bool = False        # one-point daughter cells in the fixed pivot
    pbe_factor: float = 2.0


C0 = Config()
CONDITIONS = (("T", 3e-3, 0.5), ("d6e05", 6e-3, 0.5), ("d3e1", 3e-3, 1.0), ("d6e1", 6e-3, 1.0),
              ("d3e13", 3e-3, 13.3), ("d6e13", 6e-3, 13.3))


def area_increase(f):
    """c_f = f^(2/3) + (1 - f)^(2/3) - 1 (Eq. 22), without cancellation for small f."""
    f = np.asarray(f, dtype=float)
    return f ** (2 / 3) + np.expm1(2 / 3 * np.log1p(-f))


def upper_gamma(p, x):
    """Upper incomplete gamma function Gamma(p, x) for x > 0 and p > -1, p not 0."""
    if p > 0:
        return gamma(p) * gammaincc(p, x)
    return (gamma(p + 1) * gammaincc(p + 1, x) - x**p * np.exp(-x)) / p


def eddy_integral(B, xi_min, eddy_power=4.0, p2=None):
    """int_xi_min^1 (1 + xi)^2 xi^(1/3 - m) exp(-B xi^(-11/3)) dxi, m the eddy power (4 in Eq. 27).

    With t = B xi^(-11/3) each term of (1 + xi)^2 is a difference of upper incomplete gamma
    functions with exponents 8/11, 5/11 and 2/11 (for m = 4). ``p2`` replaces the second one.
    """
    B = np.asarray(B, dtype=float)
    out = np.zeros_like(B)
    for j, c in enumerate((1.0, 2.0, 1.0)):
        p = 3 * (eddy_power - 4 / 3 - j) / 11
        if j == 1 and p2 is not None:
            p = p2
        term = upper_gamma(p, B)
        if xi_min > 0:
            term = term - upper_gamma(p, B * xi_min ** (-11 / 3))
        out = out + c * 3 / 11 * B ** (-p) * term
    return out


def eddy_integral_edge(xi_min):
    """The same integral at B = 0 (f -> 0), finite for xi_min > 0."""
    def prim(x):
        return -3 / 8 * x ** (-8 / 3) - 6 / 5 * x ** (-5 / 3) - 3 / 2 * x ** (-2 / 3)
    return prim(1.0) - prim(xi_min)


def eddy_quadrature(B, xi_min):
    """The integral of Eq. 27 by adaptive quadrature in xi (second route)."""
    return quad(lambda x: (1 + x) ** 2 * x ** (-11 / 3) * np.exp(-B * x ** (-11 / 3)), xi_min, 1.0,
                epsabs=0.0, epsrel=1e-12, limit=400)[0]


def exact_rule(cfg=C0):
    """Nodes, weights and interval index on 0 < f < 1/2: ten intervals, f = 0.05 s^5 in the first."""
    x, w = LG(cfg.n_first)
    s = (x + 1) / 2
    f, W, k = [0.05 * s**5], [0.05 * 5 * s**4 * w / 2], [np.zeros(cfg.n_first, int)]
    x, w = LG(cfg.n_rest)
    for i in range(1, 10):
        f.append(0.05 * (i + (x + 1) / 2))
        W.append(0.025 * w)
        k.append(np.full(cfg.n_rest, i))
    return np.concatenate(f), np.concatenate(W), np.concatenate(k)


def edge_weight_rule(cfg=C0):
    """The nodes of ``exact_rule`` with another first interval: Gauss-Jacobi, weight f^(-16/33).

    The weight is the edge exponent of the partial rate without an eddy limit. It holds only for
    f far below b^(-3/2), so this rule loses the rate of small particles (R2).
    """
    f, w, k = exact_rule(cfg)
    x, wj = roots_jacobi(cfg.edge_weight_n, 0.0, -16 / 33)
    f1 = 0.05 * (x + 1) / 2
    w1 = wj * 0.025 ** (17 / 33) * f1 ** (16 / 33)
    return (np.concatenate([f1, f[k > 0]]), np.concatenate([w1, w[k > 0]]),
            np.concatenate([np.zeros(cfg.edge_weight_n, int), k[k > 0]]))


def gauss_rule(n):
    """n-point Gauss-Legendre in each 0.05 interval of 0 < f < 1/2."""
    x, w = LG(n)
    return (np.concatenate([0.05 * (i + (x + 1) / 2) for i in range(10)]), np.tile(0.025 * w, 10),
            np.repeat(np.arange(10), n))


def gauss_single(n):
    """One n-point Gauss-Legendre rule on 0 < f < 1, folded onto min(f, 1 - f)."""
    x, w = LG(n)
    f = (x + 1) / 2
    f = np.minimum(f, 1 - f)
    return f, w / 4, np.minimum((f / 0.05).astype(int), 9)


class Kernel:
    """The breakage kernel for one fluid pair.

    Parameters
    ----------
    cfg : Config
        Constants and readings.
    system : str, optional
        ``"aw"`` (air-water, the default) takes ``cfg.sigma_aw``, ``"ow"`` (oil-water) ``cfg.sigma_ow``.
        Only the surface tension differs, because Eqs. 27 and 28 contain no property of the
        dispersed phase.

    Raises
    ------
    ValueError
        When ``cfg.sigma_ow`` is changed and ``system`` is not given: the default would ignore it.
    """

    def __init__(self, cfg=C0, system=None):
        if system is None:
            if cfg.sigma_ow != Config.sigma_ow:
                raise ValueError('sigma_ow is changed but Kernel(cfg) reads sigma_aw: name the system, "ow" or "aw"')
            system = "aw"
        self.cfg = cfg
        bt = 0.6 * G13 * cfg.alpha if cfg.betat is None else cfg.betat
        self.betat = bt
        self.beta = 8 * bt / (3 * np.pi) if cfg.beta is None else cfg.beta
        if cfg.c3_from == "gamma":
            self.c3 = 15 / (2 * (2 * np.pi) ** (2 / 3) * G13)
        else:
            self.c3 = 9 * cfg.alpha / (2 * (2 * np.pi) ** (2 / 3) * bt)
        self.c4 = self.c3 * np.pi * self.beta**0.5 / 4
        self.sigma = cfg.sigma_aw if system == "aw" else cfg.sigma_ow
        self.exact = exact_rule(cfg)

    def group(self, d, eps):
        """b = 12 sigma/(beta rho_c eps^(2/3) d^(5/3)), so that B = b c_f (page notation)."""
        return 12 * self.sigma / (self.beta * self.cfg.rho * eps ** (2 / 3) * d ** (5 / 3))

    def lambda_d(self, eps):
        """(nu^3/eps)^(1/4), m: the page's reading of the "eddy size of viscous dissipation"."""
        return (self.cfg.nu**3 / eps) ** 0.25

    def prefactor(self, d, eps):
        """c_4 (eps/d^2)^(1/3) of Eq. 27, 1/s."""
        return self.c4 * (eps / d**2) ** (1 / 3)

    def shape_integral(self, f, b, xi_min=0.0):
        """The eddy integral of Eq. 27 at fraction f and group b (f and 1 - f are equivalent)."""
        f = np.asarray(f, dtype=float)
        c = area_increase(f) if self.cfg.cf_kind == "area" else f
        return eddy_integral(b * c, xi_min, self.cfg.eddy_power)

    def partial(self, f, d, eps, r=0.0):
        """Eq. 27, 1/s per unit f; r = lambda_min/lambda_d. Zero when lambda_min >= d."""
        xi_min = r * self.lambda_d(eps) / d
        if xi_min >= 1:
            return np.zeros_like(np.asarray(f, dtype=float))
        return self.prefactor(d, eps) * self.shape_integral(f, self.group(d, eps), xi_min)

    def total(self, d, eps, r=0.0, rule=None):
        """Eq. 28, 1/s (cfg.half = 1/2 times the integral over the whole interval)."""
        f, w, _ = self.exact if rule is None else rule
        return float(2 * self.cfg.half * np.dot(w, self.partial(f, d, eps, r)))

    def fractions(self, d, eps, r=0.0, rule=None):
        """Breakage fractions of the ten intervals of 0.05 in f (p. 1230); their sum is 1."""
        f, w, k = self.exact if rule is None else rule
        g = w * self.partial(f, d, eps, r)
        return np.bincount(k, g, 10) / g.sum()

    def eta_v(self, f, d, eps, r=0.0, rule=None):
        """Eq. 29 times v: 2 omega/int_0^1 omega df; its integral over 0 < f < 1 is 2."""
        fn, w, _ = self.exact if rule is None else rule
        return self.partial(f, d, eps, r) / np.dot(w, self.partial(fn, d, eps, r))

    def shape(self, b):
        """(eta v at f = 1/2, first-interval fraction) without an eddy limit: functions of b alone."""
        f, w, k = self.exact
        g = w * self.shape_integral(f, b)
        return float(self.shape_integral(0.5, b) / g.sum()), float(g[k == 0].sum() / g.sum())

    def limit_shape(self):
        """Large-bubble limit b -> 0 without an eddy limit: eta v proportional to c_f^(-8/11)."""
        f, w, k = self.exact
        p = self.cfg.limit_power
        g = w * area_increase(f) ** (-p)
        J = g.sum()
        return dict(J=float(J), etav_half=float(area_increase(0.5) ** (-p) / J),
                    first=float(g[k == 0].sum() / J), last=float(g[k == 9].sum() / J))


def one_root(f, lo, hi, n_scan=64):
    """The single root of f on [lo, hi]; raises unless the scan finds exactly one."""
    out = find_roots(f, lo, hi, n_scan=n_scan, xtol=1e-15)
    if len(out["roots"]) != 1 or len(out["failed"]):
        raise RuntimeError(f"expected one root on [{lo}, {hi}], got {out['roots']}")
    return out["roots"][0]


def turning_point(values, sign, grid, fun):
    """Bounded search for the one interior extreme of ``fun``; sign = 1 minimum, -1 maximum.

    ``values`` is ``fun`` on ``grid``. The differences must change sign exactly once.
    """
    turns = int((np.diff(np.sign(np.diff(values))) != 0).sum())
    k = int(np.argmin(sign * np.asarray(values)))
    if turns != 1 or not 0 < k < len(grid) - 1:
        raise RuntimeError(f"{turns} turning points, extreme at node {k}")
    o = minimize_scalar(lambda v: sign * fun(v), bounds=(grid[k - 1], grid[k + 1]), method="bounded",
                        options=dict(xatol=1e-7))
    return float(sign * o.fun), float(o.x), turns


# ---- population balance -------------------------------------------------------------------------

class BreakageBalance:
    """Steady stirred vessel, breakage only, monodisperse feed, on fixed pivots.

    n_i (1 + tau Omega_i) = n_in,i + tau sum_k M_ik n_k, with M_ik the daughters given to pivot i per
    second by one parent at pivot k (number and mass kept; below the first pivot only mass). Volumes
    are in units of the feed volume, numbers per fed particle.

    Parameters
    ----------
    kernel : Kernel
        Breakage kernel.
    n : int
        Number of geometric pivots from ``cfg.v_first`` to 1.
    r : float
        Lower eddy limit lambda_min/lambda_d.
    """

    def __init__(self, kernel, n, r):
        cfg = kernel.cfg
        self.cfg, self.n = cfg, n
        self.x = np.geomspace(cfg.v_first, 1.0, n)
        d = cfg.d0 * self.x ** (1 / 3)
        nq, ne, p = (1, 1, 1) if cfg.one_point else (8, 24, 4)
        xg, wg = LG(nq)
        xe, we = LG(ne)
        s, ws = (xe + 1) / 2, we / 2
        self.M = np.zeros((n, n))
        self.rate = np.zeros(n)
        for k in range(n):
            edges = np.unique(np.r_[0.0, self.x[:k + 1] / self.x[k], 0.5])
            h0, h1 = edges[1], 1 - edges[-2]         # cells touching f = 0 and f = 1: f = h s^4
            mid = (edges[1:-2] + edges[2:-1]) / 2
            hw = (edges[2:-1] - edges[1:-2]) / 2
            fi = (mid[:, None] + hw[:, None] * xg).ravel()
            f = np.r_[h0 * s**p, fi, 1 - h1 * s**p]
            fm = np.r_[h0 * s**p, np.minimum(fi, 1 - fi), h1 * s**p]
            w = np.r_[h0 * p * s ** (p - 1) * ws, (hw[:, None] * wg).ravel(), h1 * p * s ** (p - 1) * ws]
            births = w * kernel.partial(fm, d[k], cfg.eps_pbe, r)
            self.rate[k] = cfg.half * births.sum()
            v = f * self.x[k]
            low = v < self.x[0]
            self.M[0, k] += np.dot(births[low], v[low]) / self.x[0]
            v, births = v[~low], births[~low]
            i = np.clip(np.searchsorted(self.x, v, side="right") - 1, 0, n - 2)
            t = (v - self.x[i]) / (self.x[i + 1] - self.x[i])
            self.M[:, k] += np.bincount(i, births * (1 - t), n) + np.bincount(i + 1, births * t, n)
        self.feed = np.zeros(n)
        self.feed[-1] = 1.0

    def fun(self, y, tau):
        """(residual, exact dense Jacobian) for ``pymrm.newton``; the balance is linear."""
        jac = np.diag(1 + tau * self.rate) - tau * self.M
        return jac @ y - self.feed, jac

    def solve(self, tau):
        """Steady numbers per fed particle at each pivot; raises when newton reports failure."""
        res = newton(self.fun, self.feed, args=(tau,), tol=1e-9, maxfev=10)
        if not res.success:
            raise RuntimeError(f"newton did not converge: {res.message}")
        y = res.x
        return dict(y=y, d32=float(self.cfg.d0 * np.dot(y, self.x) / np.dot(y, self.x ** (2 / 3))),
                    number=float(y.sum()), mass=float(np.dot(y, self.x)), nit=int(res.nit))

    def daughters(self):
        """Daughters kept on the pivots per breakage of the largest particle (2 when none is lost)."""
        return float(self.M[:, -1].sum() / self.rate[-1])

    def jacobian_gap(self, tau):
        """Largest relative mismatch of the Jacobian against central differences."""
        y = 1.0 + np.linspace(0, 1, self.n)
        return float(check_jacobian(lambda z: self.fun(z, tau), y)["max_rel_error"])


def _chebyshev(n):
    """Chebyshev points of the first kind on (-1, 1) and their barycentric weights."""
    th = np.pi * (2 * np.arange(n) + 1) / (2 * n)
    return np.cos(th), (-1.0) ** np.arange(n) * np.sin(th)


def _interpolation(z, w, t):
    """Barycentric interpolation matrix from nodes z to points t."""
    D = t[:, None] - z[None, :]
    hit = np.abs(D) < 1e-14
    D[hit] = 1.0
    L = w / D
    L /= L.sum(axis=1)[:, None]
    row = hit.any(axis=1)
    L[row] = hit[row]
    return L


def adjoint(kernel, r, taus, n=64, nq=32):
    """Second route: the Volterra equation for expected exit sums per fed particle.

    a_m(d) is the expected exit sum of v^m per particle fed at size d, divided by v^m:
    (1 + tau Omega) a_m = 1 + tau int_0^1 omega(f; d) f^m a_m(d f^(1/3)) df, a_m = 1 for
    d <= lambda_min. Chebyshev collocation in d^(1/2); number a_0, d32 = d0/a_(2/3), mass a_1.
    """
    cfg = kernel.cfg
    lam = min(r * kernel.lambda_d(cfg.eps_pbe), cfg.d0)
    z0 = (lam / cfg.d0) ** 0.5
    z, wb = _chebyshev(n)
    d = cfg.d0 * (z0 + (1 - z0) * (z + 1) / 2) ** 2
    xg, wg = LG(nq)
    s, ws = (xg + 1) / 2, wg / 2
    grade = 0.5 * 8.0 ** -np.arange(9)
    ms = (0.0, 2 / 3, 1.0)
    K = {m: np.zeros((n, n)) for m in ms}
    src = {m: np.zeros(n) for m in ms}
    om = np.zeros(n)
    for i, di in enumerate(d):
        pts = np.r_[0.0, grade, 1 - grade, 1.0]
        fc = (lam / di) ** 3                         # daughters below f = fc never break again
        if 0 < fc < 1:
            pts = np.r_[pts, fc, 1 - fc]
        pts = np.unique(pts)
        a, h = pts[:-1, None], np.diff(pts)[:, None]
        f, w = a + h * s, h * ws
        fm = np.minimum(f, 1 - f)
        f[0], w[0] = h[0] * s**5, h[0] * 5 * s**4 * ws
        fm[0] = f[0]
        fm[-1], w[-1] = h[-1] * s**5, h[-1] * 5 * s**4 * ws
        f[-1] = 1 - fm[-1]
        g = (w * kernel.partial(fm, di, cfg.eps_pbe, r)).ravel()
        f = f.ravel()
        om[i] = cfg.half * g.sum()
        dd = di * f ** (1 / 3)
        low = dd <= lam
        t = 2 * ((dd[~low] / cfg.d0) ** 0.5 - z0) / (1 - z0) - 1
        L = _interpolation(z, wb, t)
        for m in ms:
            src[m][i] = np.dot(g[low], f[low] ** m)
            K[m][i] = (g[~low] * f[~low] ** m) @ L
    top = _interpolation(z, wb, np.array([1.0]))
    out = {}
    for tau in taus:
        a = {m: float((top @ np.linalg.solve(np.diag(1 + tau * om) - tau * K[m], 1 + tau * src[m]))[0])
             for m in ms}
        out[tau] = dict(number=a[0.0], d32=cfg.d0 / a[2 / 3], mass=a[1.0])
    return out


# ---- studies: each returns {claim or printed quantity: value} --------------------------------------

def _rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def _log2_ratio(a, b):
    return float(np.log2(a / b))


def study_constants(cfg, data=None):
    """R1: Eqs. 12, 16 and 18 recomputed, and the rounding path of c4."""
    k = Kernel(cfg)
    rounded = cfg.printed_c3 * np.pi / 4 * (8 * cfg.printed_betat / (3 * np.pi)) ** 0.5
    return dict(c1_c3=k.c3, c1_c4=k.c4, c1_c4_rounded_inputs=float(rounded), betat=k.betat, beta=k.beta,
                c1_c3_round=round(k.c3, 3), c1_c4_round=round(k.c4, 3), c1_c4_rounded_round=round(rounded, 3),
                r_low=2 * np.pi / 0.55, r_high=2 * np.pi / 0.2)


def study_gamma(cfg, data=None):
    """R2: gamma form against quadrature in xi; the edge exponent, also as a weight; the symmetry in f."""
    gap = 0.0
    for xm in (0.06, 0.13, 0.36, 0.8):
        for B in np.geomspace(1e-3, 300.0, 13):
            ref = eddy_quadrature(B, xm)
            gap = max(gap, abs(float(eddy_integral(B, xm, p2=cfg.gamma_p2)) / ref - 1))
    k = Kernel(cfg)
    b = k.group(3e-3, 0.5)
    h = 1e-3
    lo, hi = (k.shape_integral(1e-24 * np.exp(q), b) for q in (-h, h))
    f = np.linspace(0.02, 0.48, 24)
    sym = np.abs(k.shape_integral(f, b) / k.shape_integral(1 - f, b) - 1).max()
    o, d = Kernel(cfg, "ow"), cfg.edge_weight_d                    # rates over the exact rate, 1 m2/s3, no eddy limit
    exact = o.total(d, 1.0)
    same_n = exact_rule(replace(cfg, n_first=cfg.edge_weight_n))
    return dict(c2_gamma_gap=gap, c2_edge_exponent=float(np.log(hi / lo) / (2 * h)), id_symmetry=float(sym),
                c2_edge_weight_ratio=o.total(d, 1.0, rule=edge_weight_rule(cfg)) / exact,
                map_ratio=o.total(d, 1.0, rule=same_n) / exact, edge_f=o.group(d, 1.0) ** -1.5)


def _fig1_residuals(cfg, data):
    """Eq. 29 minus the digitised circles of Fig. 1 (exact integral, no eddy limit)."""
    k = Kernel(cfg)
    F1 = data["fig1"][data["fig1"].marker == "circle"]
    return np.array([float(k.eta_v(q.f_BV, q.d_mm * 1e-3, q.eps_m2_s3)) - q.eta_v for q in F1.itertuples()])


def _shape_scores(cfg, data, rule=None, r=0.0):
    k = Kernel(cfg)
    F1 = data["fig1"][data["fig1"].marker == "circle"]
    r1 = [float(k.eta_v(q.f_BV, q.d_mm * 1e-3, q.eps_m2_s3, r, rule=rule)) - q.eta_v for q in F1.itertuples()]
    bars = {c: k.fractions(c[0] * 1e-3, c[1], r, rule=rule) for c in ((3.0, 0.5), (3.0, 1.0), (6.0, 0.5), (6.0, 1.0))}
    r2 = [bars[float(q.d_mm), q.eps_m2_s3][int(round((q.f_mid - 0.025) / 0.05))] - q.fraction
          for q in data["fig2"].itertuples()]
    return _rms(r1), _rms(r2), len(r1), len(r2), bars


def at_20C(cfg):
    """Water at 20 C instead of 25 C (CHOSEN): sigma, density, kinematic viscosity."""
    return replace(cfg, sigma_aw=cfg.sigma_aw + 0.0008, rho=cfg.rho + 1.2, nu=1.004e-6)


def study_shapes(cfg, data):
    """R3: Eq. 29 on the digitised Figs. 1 and 2 and on the four values printed in the text."""
    out = {}
    g10 = gauss_rule(cfg.gauss_n)
    last = []
    for tag, c in (("25", cfg), ("20", at_20C(cfg))):
        out[f"c3_fig1_rms_{tag}"], out[f"c4_fig2_rms_{tag}"], n1, n2, bars = _shape_scores(c, data)
        k = Kernel(c)
        last += [k.fractions(6e-3, 1.0)[9], k.fractions(6e-3, 1.0, rule=g10)[9]]
        if tag == "25":
            out.update(n_fig1=n1, n_fig2=n2, first_T=bars[3.0, 0.5][0], last_T=bars[3.0, 0.5][9],
                       first_d6e1=bars[6.0, 1.0][0], c5_last_d6e1=bars[6.0, 1.0][9],
                       first_d6e1_gauss=k.fractions(6e-3, 1.0, rule=g10)[0])
    # Fig. 1 against its reading error and the pixel; three unprinted steps that take it to about one pixel
    for tag, c in (("25", cfg), ("20", at_20C(cfg))):
        res = _fig1_residuals(c, data)
        gap = np.abs(np.abs(res) - cfg.read_err_fig1)
        out[f"c3_fig1_inside_{tag}"] = int(np.sum(np.abs(res) <= cfg.read_err_fig1))
        out[f"c3_fig1_inside_margin_{tag}"] = float(gap.min())
        if tag == "25":
            out.update(c3_fig1_px=out["c3_fig1_rms_25"] / cfg.px_fig1, c4_fig2_px=out["c4_fig2_rms_25"] / cfg.px_fig2,
                       fig1_mean_res=float(np.mean(res)), fig1_same_sign=int(max(np.sum(res < 0), np.sum(res > 0))))
    out["alt_sigma"] = _shape_scores(replace(cfg, sigma_aw=cfg.sigma_alt), data)[:2]
    out["alt_gauss"] = _shape_scores(cfg, data, rule=g10)[:2]
    out["alt_limit"] = _shape_scores(cfg, data, r=cfg.r_high)[:2]
    out["c5_last_max"] = float(max(last))
    out["c5_last_all"] = last
    return out


def sigma_flips(cfg, data, lo=0.068, hi=0.076):
    """Air-water surface tensions on [lo, hi] N/m at which a verdict of C3 to C6 changes (find_roots)."""
    seen = {}

    def ratio(s):
        if s not in seen:
            seen[s] = study_rates(replace(cfg, sigma_aw=s), data)["c6_ratio_mean"]
        return seen[s]

    def last(s):
        k = Kernel(replace(cfg, sigma_aw=s))
        return max(k.fractions(6e-3, 1.0)[9], k.fractions(6e-3, 1.0, rule=gauss_rule(cfg.gauss_n))[9])
    tests = {"c3": lambda s: _shape_scores(replace(cfg, sigma_aw=s), data)[0] - 0.03,
             "c4": lambda s: _shape_scores(replace(cfg, sigma_aw=s), data)[1] - 0.005,
             "c5": lambda s: last(s) - 0.065,
             "c6_low": lambda s: ratio(s) - 1.95, "c6_high": lambda s: ratio(s) - 2.05}
    return {nm: find_roots(f, lo, hi, n_scan=7, xtol=1e-7)["roots"] for nm, f in tests.items()}


def sigma_pass(cfg, data, lo=0.060, hi=0.076):
    """Air-water surface tensions on [lo, hi] N/m between which Fig. 1 (C3) and Fig. 2 (C4) pass: both roots (find_roots)."""
    tests = {"c3": lambda s: _shape_scores(replace(cfg, sigma_aw=s), data)[0] - 0.03,
             "c4": lambda s: _shape_scores(replace(cfg, sigma_aw=s), data)[1] - 0.005}
    out = {nm: sorted(find_roots(f, lo, hi, n_scan=9, xtol=1e-7)["roots"]) for nm, f in tests.items()}
    for nm, v in out.items():
        if len(v) != 2:
            raise ValueError(f"{nm}: expected a pass interval with two ends on [{lo}, {hi}], got {v}")
    return out


def nu_flip(cfg, lo=0.8e-6, hi=1.3e-6):
    """Kinematic viscosity (m2/s) at which the largest rate change between the two limits is 3 % (C7)."""
    def change(nu):
        k = Kernel(replace(cfg, nu=nu))
        return max(1 - k.total(d, e, cfg.r_high) / k.total(d, e, cfg.r_low) for _, d, e in CONDITIONS) - 0.03
    return one_root(change, lo, hi, n_scan=9)


def study_rates(cfg, data):
    """R4: digitised Fig. 5 over Eq. 28 for the points with d >= 4 mm."""
    k = Kernel(cfg)
    F5 = data["fig5"][data["fig5"].d_mm >= 4]
    q = np.array([p.rate_1_s / k.total(p.d_mm * 1e-3, p.eps_m2_s3) for p in F5.itertuples()])
    return dict(c6_ratio_mean=float(q.mean()), c6_ratio_min=float(q.min()), c6_ratio_max=float(q.max()), n_fig5=len(q))


def study_limit(cfg, data=None):
    """R5: the open lower eddy limit: rate, first interval, the 17/6 law, the 10 % size, beta-tilde."""
    k = Kernel(cfg)
    d_rate, d_first = [], []
    for d, e in [(d, e) for _, d, e in CONDITIONS] + list(cfg.c7_extra):
        d_rate.append(1 - k.total(d, e, cfg.r_high) / k.total(d, e, cfg.r_low))
        d_first.append(abs(k.fractions(d, e, cfg.r_high)[0] / k.fractions(d, e, cfg.r_low)[0] - 1))
    out = dict(c7_rate_change=max(d_rate), c7_first_change=max(d_first), c7_all=d_rate)
    out["c7_change_small"] = 1 - k.total(*cfg.c7_small, cfg.r_high) / k.total(*cfg.c7_small, cfg.r_low)
    for e, t in ((0.5, "e05"), (1.0, "e1")):
        def gap(d, e=e):
            return 1 - k.total(d, e, cfg.r_high) / k.total(d, e, cfg.r_low) - 0.1
        out[f"c9_d10_{t}_mm"] = 1e3 * one_root(gap, 1.02 * cfg.r_high * k.lambda_d(e), 2e-2)
    T = k.total(3e-3, 0.5)
    alt = [Kernel(replace(cfg, betat=cfg.betat_alt, c3_from=c)).total(3e-3, 0.5) for c in ("gamma", "alpha")]
    out.update(c10_change_c3_kept=alt[0] / T - 1, c10_change_alpha=alt[1] / T - 1, alt=alt)
    out["c10_over_limit"] = min(abs(out["c10_change_c3_kept"]), abs(out["c10_change_alpha"])) / out["c7_rate_change"]
    return out


def study_deficit(cfg, data=None):
    """R5: the rate removed by the lower limit at condition T, xi_min = 0.4 to 0.05, and its orders."""
    k = Kernel(cfg)
    b = k.group(3e-3, 0.5)
    f, w, _ = k.exact

    def total(x):
        return float(np.dot(w, k.shape_integral(f, b, x)))
    D = [total(cfg.c8_reference_xi) - total(x) for x in (0.4, 0.2, 0.1, 0.05)]
    orders = [_log2_ratio(D[i], D[i + 1]) for i in range(3)]
    self_orders = list(observed_orders(lambda n: total(0.4 / n), (1, 2, 4, 8))["orders"])
    return dict(c8_orders=orders, c8_order_last=orders[-1], c8_falling=int(np.sum(np.diff(orders) < 0)),
                c8_self_orders=self_orders, c8_self_last=float(self_orders[-1]))


def study_forbidden(cfg, data):
    """R6: drawn points at which the printed eddy limit leaves no breakage (eps = 1 m2/s3)."""
    k = Kernel(cfg)
    d = np.sort(data["fig7"].d_mm.to_numpy()) * 1e-3
    lam = cfg.r_low * k.lambda_d(1.0)
    n = int(np.sum(lam >= d))

    def nu_at(size):                                # kinematic viscosity at which r_low lambda_d = size
        return (size / cfg.r_low) ** (4 / 3)
    out = dict(c11_count=n, c11_margin=float(np.min(np.abs(d / lam - 1))), c11_n=len(d), c11_nu_needed=float(nu_at(d[0])),
               c11_lambda_um=lam * 1e6)
    out["c11_nu_flip"] = (float(nu_at(d[n - 1])) if n > 0 else 0.0, float(nu_at(d[n])) if n < len(d) else np.inf)
    F6 = data["fig6"]
    out["fig6_forbidden"] = int(sum(cfg.r_low * k.lambda_d(q.eps_m2_s3) >= q.d_mm * 1e-3 for q in F6.itertuples()))
    out["fig6_n"] = len(F6)
    return out


def log_residuals(cfg, data, rule, factor=None, r=0.0):
    """log10(model/figure) on the 15 nodes of the "This work" curve of Fig. 7."""
    k = Kernel(cfg, "ow")
    F = cfg.figure_factor if factor is None else factor
    return np.array([np.log10(F * k.total(q.d_mm * 1e-3, 1.0, r, rule)) - q.log10_rate_this_work
                     for q in data["fig7"].itertuples()])


def fig6_residuals(cfg, data, rule, factor=None, r=0.0):
    """Model minus figure on the digitised points of Fig. 6, 1/s."""
    k = Kernel(cfg, "ow")
    F = cfg.figure_factor if factor is None else factor
    return np.array([F * k.total(q.d_mm * 1e-3, q.eps_m2_s3, r, rule) - q.rate_1_s for q in data["fig6"].itertuples()])


def local_exponent(k, d, eps=1.0, rule=None, h=1e-3):
    """d ln Omega/d ln d by a central difference."""
    a, b = (np.log(k.total(d * np.exp(q), eps, rule=rule)) for q in (h, -h))
    return float((a - b) / (2 * h))


def study_small(cfg, data):
    """R6: small oil drops: the 11/6 law, Fig. 7, the quadrature reading, the Laso curve."""
    k = Kernel(cfg, "ow")
    g = gauss_rule(cfg.gauss_n)
    rule = g if cfg.exponent_rule == "gauss" else None
    out = dict(c12_exponent_100um=local_exponent(k, 1e-4, rule=rule))
    if rule is None:                                # the Gauss reading underflows to 0 at 10 um
        out["c12_exponent_10um"] = local_exponent(k, 1e-5)
    F7 = data["fig7"].sort_values("d_mm")
    r7 = g if cfg.fig7_rule == "gauss" else None
    out["c13_ratio_100um"] = float(cfg.figure_factor * k.total(1e-4, 1.0, rule=r7) / 10 ** F7.log10_rate_this_work.iloc[0])
    dev = log_residuals(cfg, data, g)
    out.update(c14_fig7_maxdev=float(np.abs(dev).max()), c14_fig7_rms=_rms(dev), c14_fig6_rms=_rms(fig6_residuals(cfg, data, g)))
    alt = gauss_single(cfg.single_n)
    out.update(c14_alt_fig7_rms=_rms(log_residuals(cfg, data, alt)), c14_alt_fig6_rms=_rms(fig6_residuals(cfg, data, alt)),
               c14_first_node=float(g[0].min()), c14_alt_first_node=float(alt[0].min()))
    res7 = {n: log_residuals(cfg, data, gauss_rule(n)) for n in cfg.gauss_scan}
    res6 = {n: fig6_residuals(cfg, data, gauss_rule(n)) for n in cfg.gauss_scan}
    s7 = {n: _rms(v) for n, v in res7.items()}
    s6 = {n: _rms(v) for n, v in res6.items()}
    out.update(c14_best_n_fig7=min(s7, key=s7.get), c14_best_n_fig6=min(s6, key=s6.get), s7=s7, s6=s6)
    # the factor left free at n = gauss_n, from the scan's residuals (no new kernel call), and the factor 1 at its best n
    y6 = data["fig6"].rate_1_s.to_numpy()
    t6 = (res6[cfg.gauss_n] + y6) / cfg.figure_factor
    out.update(free_factor_fig7=float(cfg.figure_factor * 10 ** (-res7[cfg.gauss_n].mean())),
               free_factor_fig6=float(np.dot(t6, y6) / np.dot(t6, t6)))
    s1 = {n: _rms(v - np.log10(cfg.figure_factor)) for n, v in res7.items()}
    out.update(factor1_best_n_fig7=min(s1, key=s1.get), factor1_best_score_fig7=min(s1.values()))
    for nm, s in (("fig7", s7), ("fig6", s6)):      # margin: second-best score over the best
        v = sorted(s.values())
        out[f"c14_margin_{nm}"] = v[1] / v[0] - 1
    drawn = cfg.laso_curve == "drawn"
    m = np.array([np.log10((cfg.figure_factor if drawn else 1.0) * k.total(q.d_mm * 1e-3, 1.0, rule=g if drawn else None))
                  - q.log10_rate_laso1987 for q in F7.itertuples()])
    out.update(c15_above=int(np.sum(m > 0)), c15_margin=float(m.min()), c15_n=len(m), c15_d_mm=float(F7.d_mm.iloc[int(np.argmin(m))]))
    return out


def study_large(cfg, data=None):
    """R7: the large-bubble limit and the extremes over the group b."""
    L = Kernel(cfg).limit_shape()
    out = dict(c16_etav_half=L["etav_half"], c16_first=L["first"], c16_last=L["last"], c16_J=L["J"])
    k = Kernel(cfg)
    grid = np.linspace(-6, 2.5, 35)
    s = np.array([k.shape(10.0**v) for v in grid])
    out["c17_min_first"], x, t1 = turning_point(s[:, 1], 1, grid, lambda v: k.shape(10.0**v)[1])
    out["c17_max_half"], y, t2 = turning_point(s[:, 0], -1, grid, lambda v: k.shape(10.0**v)[0])
    out.update(c17_b_min_first=10.0**x, c17_b_max_half=10.0**y, c17_turns=t1 + t2, scan=(10.0**grid, s))
    # the bubble of the first-interval minimum at 1 m2/s3: the inverse of Kernel.group
    out["c17_d_min_first_mm"] = 1e3 * (12 * k.sigma / (k.beta * cfg.rho * 10.0**x)) ** 0.6
    return out


def study_hesketh(cfg, data):
    """R7: Fig. 4: rms against the Hesketh bars, all bins and every bin left out."""
    F4 = data["fig4"]
    D = F4.data_hesketh.to_numpy()
    d, e = cfg.hesketh_cond
    m = dict(ls=Kernel(cfg).fractions(d, e), flat=np.full(10, 0.1), hesketh=F4.model_hesketh.to_numpy())
    r = {nm: _rms(v - D) for nm, v in m.items()}
    n, gap = 0, np.inf
    for i in range(10):
        a, b, c = (_rms(np.delete(m[nm] - D, i)) for nm in ("ls", "flat", "hesketh"))
        n += a < b < c
        gap = min(gap, b - a, c - b)
    m6 = dict(m, ls=Kernel(cfg).fractions(6e-3, e))                # the same comparison with 6 mm
    n6 = sum(_rms(np.delete(m6["ls"] - D, i)) < _rms(np.delete(m6["flat"] - D, i)) < _rms(np.delete(m6["hesketh"] - D, i))
             for i in range(10))
    return dict(c18_rms_ls=r["ls"], c18_rms_flat=r["flat"], c18_rms_hesketh=r["hesketh"], c18_count=int(n),
                c18_min_gap=float(gap), c18_first=float(m["ls"][0]), c18_first_data=float(D[0]),
                c18_count_6mm=int(n6), c18_rms_ls_6mm=_rms(m6["ls"] - D))


def study_systems(cfg, data=None):
    """R7: oil against air at equal d and eps: only the surface tension differs."""
    a, o = Kernel(cfg, "aw"), Kernel(cfg, "ow")
    q = [o.total(d, 1.0) / a.total(d, 1.0) for d in (0.38e-3, 1e-3)]
    return dict(c19_ratio_380um=q[0], c19_ratio_1mm=q[1], c19_ratio_min=min(q))


def study_balance(cfg, data=None):
    """R8: fixed pivot on three grids against the adjoint route; eddy limit and factor 2."""
    k = Kernel(cfg)
    rs = (0.0, cfg.r_low, cfg.r_high)
    out, sol, adj, bal, table = {}, {}, {}, {}, []
    for r in rs:
        adj[r] = adjoint(k, r, cfg.taus)
        for n in cfg.pivots:
            bal[r, n] = BreakageBalance(k, n, r)
            for tau in cfg.taus:
                sol[r, n, tau] = bal[r, n].solve(tau)
    N1, N2, N3 = cfg.pivots
    for r in rs:
        for tau in cfg.taus:
            ref = adj[r][tau]
            e = [abs(sol[r, n, tau]["d32"] / ref["d32"] - 1) for n in cfg.pivots]
            so = observed_orders(lambda m: sol[r, m + 1, tau]["d32"], [n - 1 for n in cfg.pivots])
            table.append(dict(r=r, tau=tau, err=e, orders=(_log2_ratio(e[0], e[1]), _log2_ratio(e[1], e[2])),
                              self_order=float(so["orders"][-1]), extrapolated=float(so["extrapolated"] / ref["d32"] - 1),
                              number_err=sol[r, N3, tau]["number"] / ref["number"] - 1,
                              mass=sol[r, N3, tau]["mass"] - 1, d32=sol[r, N3, tau]["d32"], number=sol[r, N3, tau]["number"],
                              d32_adj=ref["d32"], number_adj=ref["number"], nit=sol[r, N3, tau]["nit"]))
    allo = [o for t in table for o in t["orders"]]
    out.update(c20_order_min=min(allo), c20_order_max=max(allo), c20_err_max=max(t["err"][-1] for t in table),
               c20_self_min=min(t["self_order"] for t in table), c20_self_max=max(t["self_order"] for t in table),
               c20_extrap_gap=max(abs(t["extrapolated"]) for t in table),
               c23_mass=max(abs(t["mass"]) for t in table), adj_mass=max(abs(q["mass"] - 1) for a in adj.values() for q in a.values()))
    # the changes are read from the adjoint (error about 1e-8); the fixed pivot on the finest grid is kept beside them
    for tau, t in ((cfg.taus[0], "tau1"), (cfg.taus[-1], "tau10")):
        lo, hi = adj[cfg.r_low][tau], adj[cfg.r_high][tau]
        out[f"c21_d32_change_{t}"] = hi["d32"] / lo["d32"] - 1
        out[f"c21_number_change_{t}"] = hi["number"] / lo["number"] - 1
        lo, hi = sol[cfg.r_low, N3, tau], sol[cfg.r_high, N3, tau]
        out[f"fixed_d32_change_{t}"] = hi["d32"] / lo["d32"] - 1
        out[f"fixed_number_change_{t}"] = hi["number"] / lo["number"] - 1
    out["c21_d32_worst"] = max(abs(out["c21_d32_change_tau1"]), abs(out["c21_d32_change_tau10"]))
    out["c21_number_least"] = max(out["c21_number_change_tau1"], out["c21_number_change_tau10"])
    tau2 = cfg.pbe_factor * cfg.taus[0]                      # the rate enters only as tau times Omega
    two = bal[0.0, N3].solve(tau2)
    out["fixed_c22_change"] = two["d32"] / sol[0.0, N3, cfg.taus[0]]["d32"] - 1
    out["c22_change"] = adjoint(k, 0.0, (tau2,))[tau2]["d32"] / adj[0.0][cfg.taus[0]]["d32"] - 1
    out.update(table=table, sol=sol, adj=adj, x=bal[0.0, N3].x)
    return out


def study_onpivot(cfg, data=None):
    """R8: the order test with the first pivot placed so that lambda_min lies on a pivot (th = 0) or halfway (th = 0.5).

    Upper eddy limit, longest residence time, water at 25 C and at 20 C; orders against the adjoint on the
    pivot grids of ``cfg.pivots``. ``v_first`` makes pivot ``m`` from the top fall on (or half a cell short of)
    the volume of an eddy-limited bubble.
    """
    r, tau, n0 = cfg.r_high, cfg.taus[-1], cfg.pivots[0]
    table = []
    for label, c in (("25 C", cfg), ("20 C", at_20C(cfg))):
        k = Kernel(c)
        vl = (r * k.lambda_d(c.eps_pbe) / c.d0) ** 3
        ref = adjoint(k, r, (tau,))[tau]["d32"]
        m = round(np.log(vl) / np.log(c.v_first) * (n0 - 1))     # pivot index from the top nearest to lambda_min
        for th in (0.0, 0.5):
            v1 = float(np.exp(np.log(vl) * (n0 - 1) / (m - th)))
            kk = Kernel(replace(c, v_first=v1))
            e = [abs(BreakageBalance(kk, n, r).solve(tau)["d32"] / ref - 1) for n in cfg.pivots]
            table.append(dict(water=label, th=th, v1=v1, err=e, orders=(_log2_ratio(e[0], e[1]), _log2_ratio(e[1], e[2]))))
    on = [o for t in table if t["th"] == 0.0 for o in t["orders"]]
    return dict(c20_onpivot_order_min=min(on), c20_onpivot_err_max=max(t["err"][-1] for t in table), onpivot=table)


def study_readings(cfg, data):
    """R3, R4, R6: the scored readings; claims on the reading that is used and on its competitors."""
    t = readings_table(cfg, data)
    s = dict(t)
    out = {f"read_gauss_fig{i}": s["2; 0; 10-point Gauss"][i] for i in range(1, 8)}
    out.update(read_factor1_fig5=s["1; 0; exact"][5], read_exact_fig3=s["2; 0; exact"][3], read_exact_fig4=s["2; 0; exact"][4],
               read_exact_fig6=s["2; 0; exact"][6],
               read_exact_fig7=s["2; 0; exact"][7], read_factor1_fig7=s["1; 0; 10-point Gauss"][7], readings=t)
    return out


def readings_table(cfg, data):
    """Score readings of the unprinted steps on Figs. 1 to 7: list of (label, {figure: rms or None}).

    None means that lambda_min > d at a drawn point, so that the model has no rate there, or that the
    rule does not resolve the 0.05 intervals.
    """
    g10 = gauss_rule(cfg.gauss_n)
    rows = [("1; 0; exact", 1, 0.0, None), ("2; 0; exact", 2, 0.0, None),
            ("2; 11.4; exact", 2, cfg.r_low, None), ("2; 31.4; exact", 2, cfg.r_high, None),
            ("2; 0; 10-point Gauss", 2, 0.0, g10), ("1; 0; 10-point Gauss", 1, 0.0, g10),
            ("2; 11.4; 10-point Gauss", 2, cfg.r_low, g10),
            ("2; 0; one 46-point Gauss rule", 2, 0.0, gauss_single(cfg.single_n))]
    return [(label, score(cfg, data, F, r, rule)) for label, F, r, rule in rows]


STUDIES = dict(constants=study_constants, gamma=study_gamma, shapes=study_shapes, rates=study_rates,
               limit=study_limit, deficit=study_deficit, forbidden=study_forbidden, small=study_small, large=study_large,
               hesketh=study_hesketh, systems=study_systems, readings=study_readings, balance=study_balance,
               onpivot=study_onpivot)


def run(cfg=C0, only=None, data=None):
    """Run the named studies (all by default) on one configuration; one dictionary of results."""
    out = {}
    for name in only or STUDIES:
        out.update(STUDIES[name](cfg, data))
    return out


def score(cfg, data, factor, r, rule):
    """rms of model minus figure per figure (Fig. 7 in decades); None where a point has no rate, and
    on Figs. 2 and 4 for a rule whose nodes do not fill each 0.05 interval evenly."""
    a, o = Kernel(cfg), Kernel(cfg, "ow")
    s = {}
    F1 = data["fig1"][data["fig1"].marker == "circle"]
    s[1] = _rms([float(a.eta_v(q.f_BV, q.d_mm * 1e-3, q.eps_m2_s3, r, rule)) - q.eta_v for q in F1.itertuples()])
    bars = {(d, e): a.fractions(d * 1e-3, e, r, rule) for d in (3.0, 6.0) for e in (0.5, 1.0, 13.3)}
    s[2] = _rms([bars[float(q.d_mm), q.eps_m2_s3][int(round((q.f_mid - 0.025) / 0.05))] - q.fraction
                 for q in data["fig2"].itertuples()])
    F3 = data["fig3"]
    ok = all(r * o.lambda_d(e) < 2e-4 for e in F3.eps_m2_s3.unique())
    s[3] = _rms([float(o.eta_v(q.f_BV, 2e-4, q.eps_m2_s3, r, rule)) - q.eta_v for q in F3.itertuples()]) if ok else None
    F4 = data["fig4"]
    s[4] = _rms(np.r_[bars[3.0, 13.3] - F4.model_3mm, bars[6.0, 13.3] - F4.model_6mm])
    s[5] = _rms([factor * a.total(q.d_mm * 1e-3, q.eps_m2_s3, r, rule) - q.rate_1_s for q in data["fig5"].itertuples()])
    s[6] = _rms(fig6_residuals(cfg, data, rule, factor, r))
    ok = np.all(r * o.lambda_d(1.0) < data["fig7"].d_mm.to_numpy() * 1e-3)
    s[7] = _rms(log_residuals(cfg, data, rule, factor, r)) if ok else None
    if rule is not None and np.unique(np.bincount(rule[2])).size > 1:
        s[2] = s[4] = None
    return s


def check_rows(cfg, B):
    """The page's value for every row of data/check_values.csv; ``B`` is the baseline ``run``."""
    a, o = Kernel(cfg), Kernel(cfg, "ow")
    g10 = gauss_rule(10)
    v = dict(beta_tilde=a.betat, beta=a.beta, c3=a.c3, c4=a.c4, c4_from_printed_0822_241=B["c1_c4_rounded_inputs"],
             lam_ratio_low=B["r_low"], lam_ratio_high=B["r_high"], cf_half=float(area_increase(0.5)))
    lims = (("r0", 0.0), ("r11", cfg.r_low), ("r31", cfg.r_high))
    for tag, d, e in CONDITIONS:
        v[f"{tag}_b"], v[f"{tag}_lambda_d_um"] = a.group(d, e), a.lambda_d(e) * 1e6
        for t, r in lims:
            if r:
                v[f"{tag}_ximin_{t}"] = r * a.lambda_d(e) / d
            fr = a.fractions(d, e, r)
            v[f"{tag}_rate_{t}"], v[f"{tag}_etav_half_{t}"] = a.total(d, e, r), float(a.eta_v(0.5, d, e, r))
            v[f"{tag}_first_bin_{t}"], v[f"{tag}_last_bin_{t}"] = fr[0], fr[9]
        fr = a.fractions(d, e, rule=g10)
        v[f"{tag}_gl10_rate"], v[f"{tag}_gl10_first_bin"], v[f"{tag}_gl10_last_bin"] = a.total(d, e, rule=g10), fr[0], fr[9]
    d, e = 3e-3, 0.5
    v["T_partial_half_r0"] = float(a.partial(0.5, d, e))
    for t, r in lims[1:]:
        v[f"T_partial_edge_{t}"] = a.prefactor(d, e) * eddy_integral_edge(r * a.lambda_d(e) / d)
    v["T_deficit_order_02_01"], v["T_deficit_order_01_005"] = B["c8_orders"][1:]
    v["T_rate_betat2_c3_kept"], v["T_rate_betat2_alpha15"] = B["alt"]
    v["T_first_bin_betat2"] = Kernel(replace(cfg, betat=2.0)).fractions(d, e)[0]
    v["d10pct_mm_e05"], v["d10pct_mm_e1"], v["nu_needed_d10"] = B["c9_d10_e05_mm"], B["c9_d10_e1_mm"], B["c11_nu_needed"]
    v["small_S"], v["small_exponent_d"] = SMALL_S, 11 / 6
    lam = o.lambda_d(1.0) * 1e6
    v["oil_lambda_min_r11_um"], v["oil_lambda_min_r31_um"] = cfg.r_low * lam, cfg.r_high * lam
    for d in (0.10, 0.20, 0.30, 0.38):
        t, dm = f"oil_d{int(round(100 * d))}", d * 1e-3
        v[f"{t}_b"], v[f"{t}_rate_r0"] = o.group(dm, 1.0), o.total(dm, 1.0)
        v[f"{t}_rate_over_asymptote"] = o.total(dm, 1.0) / small_drop_rate(o, dm, 1.0)
        v[f"{t}_rate_gl10_times2"] = 2 * o.total(dm, 1.0, rule=g10)
    v["oil_d38_rate_r11"], v["gl10_first_node"] = o.total(0.38e-3, 1.0, cfg.r_low), float(g10[0][0])
    for um in (10, 100, 400):
        v[f"oil_local_exponent_d{um}um"] = local_exponent(o, um * 1e-6)
    v["oil_over_air_rate_d380um"], v["oil_over_air_rate_d1000um"] = B["c19_ratio_380um"], B["c19_ratio_1mm"]
    v.update(limit_J_half=B["c16_J"], limit_etav_half=B["c16_etav_half"], limit_first_bin=B["c16_first"],
             limit_last_bin=B["c16_last"], max_etav_half=B["c17_max_half"], max_etav_half_at_b=B["c17_b_max_half"],
             min_first_bin=B["c17_min_first"], min_first_bin_at_b=B["c17_b_min_first"])
    for tau in cfg.taus:
        for t, r in lims:
            q = B["adj"][r][tau]
            v[f"pbe_tau{tau:g}_d32_mm_{t}"], v[f"pbe_tau{tau:g}_number_{t}"] = q["d32"] * 1e3, q["number"]
    return v


SMALL_S = 6 / 17 + 12 / 23 + 6 / 29


def small_drop_rate(k, d, eps):
    """Small-drop asymptote of Eq. 28 without an eddy limit: c4 (eps/d^2)^(1/3) Gamma(5/2) S b^(-3/2)."""
    return k.prefactor(d, eps) * gamma(2.5) * SMALL_S * k.group(d, eps) ** (-1.5)

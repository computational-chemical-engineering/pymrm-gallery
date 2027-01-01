"""Prince and Blanch (1990): coalescence and break-up rates of bubbles, and a steady balance.

Units are cm, g and s, as in the figures of the paper. ``Config`` holds every constant, so a
break-table row is one changed field. The kernels, the class balance and the collocation are
NumPy; pymrm supplies ``newton`` and the checks.
"""

import math
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from pymrm import newton
from pymrm.checks import check_jacobian, find_roots, observed_orders

G = 981.0                                   # cm/s2
VC = np.arange(0.01, 0.16, 0.02)            # the eight class volumes of Figs. 1, 2 and 8, cm3
GX, GW = np.polynomial.legendre.leggauss(40)


@dataclass(frozen=True)
class Config:
    """Constants of the paper, choices of the page and the switches of the break table."""

    # water, CHOSEN by the page (the paper prints none): 25 C
    sigma: float = 72.0                     # dyn/cm
    rho: float = 0.997                      # g/cm3
    nu: float = 0.00893                     # cm2/s
    mu_c: float = 0.890                     # mPa s, water
    mu_d: float = 0.0184                    # mPa s, air
    p2: float = 1.01325e6                   # dyn/cm2, pressure at the top, CHOSEN
    # printed in the paper
    H_T: float = 200.0                      # cm, liquid depth (p. 1492)
    D_T: float = 27.0                       # cm, column diameter (p. 1487)
    c_u: float = 1.4                        # Eq. 7
    c_turb: float = 0.089                   # Eq. 8
    c_shear: float = 5.3                    # Eq. 13
    c_uc: float = 1.52                      # Eq. 29
    c_eddy: float = 0.1                     # Eq. 26
    cut: float = 0.20                       # smallest eddy over bubble size (p. 1489)
    log_h: float = math.log(1e4)            # ln(h_o/h_f), 1e-4 and 1e-8 m (p. 1488)
    B_ret: float = 1.5e-19                  # erg cm (p. 1495)
    half: float = 0.5                       # the 1/2 of Eq. 22
    # readings
    k_de: float = 1.0                       # k d_e
    length: str = "harm"                    # radius in Eq. 20 for an unequal pair: harm, mean, max, min
    contact: float = 1.0                    # factor on that radius
    eps_factor: float = 1.0                 # factor on Eq. 6
    visc_exp: float = 0.1                   # viscosity exponent of Eq. 28
    alpha: float = 0.7                      # transition point (p. 1487)
    alpha_net: float = math.sqrt(0.5)       # no net flow of the parabola
    # comparison choices
    closures: tuple = (0.75 / 8, 1 / 8, 0.75, 1.0)
    fit_target: str = "drawn"               # or "c1": fit fed the curve at c = 1
    c_cross: float = 2.0
    small_cut: float = 0.05
    holdup_factor: float = 1.0
    cross_section: float = 1.0              # factor on S_ij in Eqs. 8 and 9
    buoy_section: float = 1.0               # factor on S_ij in Eq. 9 alone
    film_power_closed: float = 0.0          # added to m in the closed form alone
    v_bottom: tuple = ()                    # ((row, cm3), ...) misread bottom volumes of Fig. 6
    contact_B: float = 0.25                 # contact length of reading B over r
    read_shift: float = 0.0                 # 1/(cm3 s) added to the drawn coalescence curve
    partners: float = 0.15                  # cm3, largest partner class in the sums of Fig. 1, CHOSEN
    partners_wide: float = 0.25             # cm3, the wider range at which the shape verdicts are repeated
    c_level: float = 1.0                    # factor c of the level bound: the largest printed closure
    drop_node: int = 0                      # node of the coalescence curve left out in the repeated shape score
    v_top: float = 0.16                     # cm3, upper end of the class range of the figures
    v_band_factor: float = 1.0              # factor on the zero-salt mean volume of Fig. 13 that sets the hold-up band
    band: tuple | None = None               # hold-up band (low, high); set by ``with_band`` from the figures
    # class balance
    daughters: str = "uniform"              # or "halves"
    edge_split: bool = True                 # the 1/4 share of the edge cell of the daughters
    jac_factor: float = 1.0                 # factor on the coalescence loss in the Jacobian


WATER_25 = Config()
WATER_20 = Config(sigma=72.8, rho=0.998, nu=0.01004, mu_c=1.002, mu_d=0.0181)


# ---- kernels -------------------------------------------------------------------------------
def radius(v):
    """Radius of a sphere of volume ``v``."""
    return (3 * np.asarray(v, float) / (4 * np.pi)) ** (1 / 3)


def dissipation(U, cfg=WATER_25):
    """Energy dissipation rate of Eq. 6, cm2/s3, at the superficial velocity ``U``."""
    dp = cfg.rho * G * cfg.H_T
    return cfg.eps_factor * U * G * cfg.p2 * math.log1p(dp / cfg.p2) / dp


def rise_velocity(r, cfg=WATER_25):
    """Eq. 10."""
    d = 2 * r
    return np.sqrt(2.14 * cfg.sigma / (cfg.rho * d) + 0.505 * G * d)


def circulation(phi, cfg=WATER_25):
    """Centre-line velocity (Eqs. 14, 15) and mean shear rate (Eq. 13) at hold-up ``phi``."""
    nu_t = 0.0536 * cfg.D_T**1.77 / cfg.rho
    u_max = (1 - 0.75 * phi) / (1 - phi) * phi * G * cfg.D_T**2 / (48 * nu_t)
    return u_max, cfg.c_shear * u_max / (cfg.D_T / 2)


def collision_kernels(v1, v2, U, phi, cfg=WATER_25):
    """Collision rates over ``n_i n_j``, cm3/s: turbulence, buoyancy, laminar shear (Eqs. 8 to 15)."""
    r1, r2 = radius(v1), radius(v2)
    s = r1 + r2
    turb = cfg.cross_section * cfg.c_turb * np.pi * (2 * s) ** 2 * dissipation(U, cfg) ** (1 / 3) * np.sqrt(
        (2 * r1) ** (2 / 3) + (2 * r2) ** (2 / 3))
    buoy = cfg.cross_section * cfg.buoy_section * np.pi / 4 * s**2 * np.abs(
        rise_velocity(r1, cfg) - rise_velocity(r2, cfg))
    return turb, buoy, 4 / 3 * s**3 * circulation(phi, cfg)[1]


def drainage_time(r, cfg=WATER_25):
    """Eq. 18, s, for the equivalent radius ``r``."""
    return np.sqrt(r**3 * cfg.rho / (16 * cfg.sigma)) * cfg.log_h


def contact_time(r, U, cfg=WATER_25):
    """Eq. 20, s, with the characteristic length ``contact * r``."""
    return (cfg.contact * r) ** (2 / 3) / dissipation(U, cfg) ** (1 / 3)


def time_ratio(v1, v2, U, cfg=WATER_25):
    """Drainage time over contact time, the exponent of Eq. 16 at c = 1."""
    r1, r2 = radius(v1), radius(v2)
    harm = 2 * r1 * r2 / (r1 + r2)
    length = {"harm": harm, "mean": (r1 + r2) / 2, "max": np.maximum(r1, r2),
              "min": np.minimum(r1, r2)}[cfg.length]
    return drainage_time(harm, cfg) / contact_time(length, U, cfg)


def coalescence_kernel(v1, v2, U, c, phi=0.0, shear=False, cfg=WATER_25):
    """Collision rate times the efficiency ``exp(-c t/tau)``, cm3/s. ``shear=True`` needs ``phi > 0``."""
    if shear and not phi > 0:
        raise ValueError("shear=True needs the gas hold-up phi > 0")
    turb, buoy, lam = collision_kernels(v1, v2, U, phi, cfg)
    return (turb + buoy + (lam if shear else 0.0)) * np.exp(-c * time_ratio(v1, v2, U, cfg))


def breakup_frequency(v, U, cfg=WATER_25):
    """Break-up rate per bubble, 1/s: Eqs. 25, 26, 29 and 32, 40 Gauss points in d_e/d_b."""
    v = np.asarray(v, float)
    e = dissipation(U, cfg)
    d = 2 * radius(v)[..., None]
    de = d * (0.5 * (1 - cfg.cut) * GX + 0.5 * (1 + cfg.cut))
    ub2, ue2 = ((cfg.c_u * (e * x) ** (1 / 3)) ** 2 for x in (d, de))
    eddies = cfg.c_eddy * cfg.k_de**3 / de**4                 # 0.1 k2 dk with k = k_de/d_e
    uc2 = cfg.c_uc**2 * cfg.sigma / (cfg.rho * d / 2)         # density added to Eq. 29
    f = eddies * np.pi / 4 * ((d + de) / 2) ** 2 * np.sqrt(ub2 + ue2) * np.exp(-uc2 / ue2)
    return (f @ GW) * 0.5 * (1 - cfg.cut) * d[..., 0]


def holdup_akita(U, cfg=WATER_25):
    """Gas hold-up of Akita and Yoshida (1973), Eq. 11, by Newton on phi/(1 - phi)^4."""
    D = cfg.D_T
    q = 0.20 * (G * D**2 * cfg.rho / cfg.sigma) ** 0.125 * (G * D**3 / cfg.nu**2) ** (1 / 12) * U / math.sqrt(G * D)
    x = 0.0
    for _ in range(50):
        step = (x - q * (1 - x) ** 4) / (1 + 4 * q * (1 - x) ** 3)
        x -= step
        if abs(step) < 1e-15:
            return cfg.holdup_factor * x
    raise RuntimeError("hold-up iteration did not converge")


# ---- constants -----------------------------------------------------------------------------
def critical_weber(cfg=WATER_25):
    """Critical Weber number on the diameter from Eqs. 28, 27 and 7."""
    return cfg.c_u**2 * 1.12 ** (5 / 3) * (cfg.mu_c / cfg.mu_d) ** (cfg.visc_exp * 5 / 3)


def shear_constant(a):
    """The constant of Eq. 13 for a transition point ``a R_T`` (closed form)."""
    return 4 / (3 * a) + 4 * (1 - a**3) / (3 * a**2 * (1 - a**2))


def film_log(r, h0, hf, B, m, cfg=WATER_25, dm=0.0):
    """Drainage time over (r^3 rho/16 sigma)^(1/2) with attraction, closed form.

    ``m = 4``: attraction B/h^4 with ``B`` in erg cm. ``m = 3``: A/(6 pi h^3) with ``B`` = A in erg.
    ``dm`` spoils the exponent of the closed form only (break table).
    """
    hs = film_scale(r, B, m, cfg)
    p = (m + dm) / 2
    return (np.arcsinh((h0 / hs) ** p) - np.arcsinh((hf / hs) ** p)) / p


def film_scale(r, B, m, cfg=WATER_25):
    """Film thickness at which attraction equals the capillary pressure, cm."""
    return (B * r / (2 * cfg.sigma)) ** 0.25 if m == 4 else (B * r / (12 * np.pi * cfg.sigma)) ** (1 / 3)


def film_log_quad(r, h0, hf, B, m, cfg=WATER_25):
    """The same by adaptive quadrature of Eq. 17 in ln h."""
    def f(x):
        h = math.exp(x)
        attraction = B / h**4 if m == 4 else B / (6 * np.pi * h**3)
        return math.sqrt((2 * cfg.sigma / r) / (2 * cfg.sigma / r + attraction))
    return quad(f, math.log(hf), math.log(h0), epsabs=0, epsrel=1e-12, limit=400)[0]


# ---- scores on Fig. 1 ----------------------------------------------------------------------
def one_root(f, lo, hi, n_scan=64, xtol=1e-12):
    """The single root of ``f`` on ``[lo, hi]``; raises unless there is exactly one."""
    out = find_roots(f, lo, hi, n_scan=n_scan, xtol=xtol)
    if len(out["roots"]) != 1:
        raise RuntimeError(f"{len(out['roots'])} roots on [{lo}, {hi}]")
    return out["roots"][0]


def minimax(model, drawn):
    """Best single scale in the logarithm and the largest relative deviation after it."""
    q = np.log(drawn / model)
    return math.exp((q.max() + q.min()) / 2), math.exp((q.max() - q.min()) / 2) - 1


class Fig1:
    """Fig. 1 at 3.5 cm/s: eight classes with equal numbers ``n_i``, no laminar shear.

    The partners of a class are the eight drawn classes, and further classes with the same number up
    to ``cfg.partners`` when that is above 0.15 cm3.
    """

    def __init__(self, cfg, drawn_coal, drawn_break, weights=None):
        self.cfg, self.U = cfg, 3.5
        self.w = np.ones(8) if weights is None else np.asarray(weights) * 8 / np.sum(weights)
        vp = 0.01 + 0.02 * np.arange(int(round((cfg.partners - 0.01) / 0.02)) + 1)
        self.wp = np.concatenate([self.w, np.ones(len(vp) - 8)])
        self.vp = vp
        vi, vj = VC[:, None], vp[None, :]
        turb, buoy, _ = collision_kernels(vi, vj, self.U, 0.0, cfg)
        self.K0, self.X = turb + buoy, time_ratio(vi, vj, self.U, cfg)
        self.b = breakup_frequency(VC, self.U, cfg) * self.w
        self.drawn_break = np.asarray(drawn_break, float)
        self.n, self.dev_break = minimax(self.b[1:], self.drawn_break[1:])
        self.dev_break_all = minimax(self.b, self.drawn_break)[1]                     # first node included
        self.curve = np.asarray(drawn_coal, float)           # the drawn coalescence curve
        self.drawn = self.curve if cfg.fit_target == "drawn" else self.sums(1.0)     # target of the shape fit

    def sums(self, c):
        """Sum over j of the kernel, per class, cm3/s."""
        return self.w * ((self.K0 * np.exp(-c * self.X)) @ self.wp)

    def rate(self, c):
        """Coalescence rate per class with the number of the break-up curve, 1/(cm3 s)."""
        return self.cfg.half * self.n**2 * self.sums(c)

    def gas_fraction(self):
        """Gas volume fraction of the classes that carry the number ``n_i`` (partner classes included)."""
        return float(self.n * (self.wp @ self.vp))

    def dev(self, c):
        """Shape deviation at the factor ``c``."""
        return minimax(self.sums(c), self.drawn)[1]

    def level(self, c):
        """Mean over the nodes of computed over drawn rate."""
        return float(np.mean(self.rate(c) / self.curve))

    def ratio(self, c):
        """Computed over drawn rate at each node, with the scale of the break-up curve."""
        return self.rate(c) / self.curve

    def shape_fit(self, drawn=None, keep=slice(None)):
        """The factor with the smallest shape deviation: scan of 0 to 5, one minimum, bounded search."""
        y = self.drawn if drawn is None else drawn
        f = lambda c: minimax(self.sums(c)[keep], y[keep])[1]                       # noqa: E731
        grid = np.linspace(0.0, 5.0, 51)
        sign = np.sign(np.diff([f(c) for c in grid]))
        turn = np.flatnonzero(sign[1:] != sign[:-1])
        if len(turn) != 1 or sign[0] > 0:
            raise RuntimeError("the shape deviation has no single minimum on [0, 5]")
        k = turn[0]
        s = minimize_scalar(f, bounds=(grid[k], grid[k + 2]), method="bounded", options=dict(xatol=1e-9))
        return float(s.x), float(s.fun)

    def level_fit(self):
        """The factor at which computed and drawn level agree (mean logarithm)."""
        return one_root(lambda c: float(np.mean(np.log(self.rate(c) / self.curve))), 0.0, 6.0)

    def crossing(self, coal, brk):
        """Volume at which two polylines through the eight nodes cross (the figure draws polylines)."""
        gap = coal - brk
        return one_root(lambda v: float(np.interp(v, VC, gap)), VC[0], VC[-1], n_scan=57)


# ---- steady balance, page route ------------------------------------------------------------
class ClassBalance:
    """Coalescence and break-up in a closed vessel on equal volume classes ``(i + 1/2) h``.

    The sum of two class volumes lies midway between two classes and half goes to each. Daughters
    are uniform in volume. The number per event and the gas volume are kept exactly.
    """

    def __init__(self, U, c, shear, h, cfg=WATER_25, v_max=1.2):
        self.U, self.c, self.shear, self.h, self.cfg = U, c, shear, h, cfg
        N = self.N = int(round(v_max / h))
        i = np.arange(N)
        self.v = (i + 0.5) * h
        self.b = breakup_frequency(self.v, U, cfg)
        self.b[0] = 0.0                                  # both daughters would stay in the class
        turb, buoy, lam = collision_kernels(self.v[:, None], self.v[None, :], U, 0.1, cfg)
        eff = np.exp(-c * time_ratio(self.v[:, None], self.v[None, :], U, cfg))
        eff[np.add.outer(i, i) > N - 2] = 0.0            # pairs beyond the last class do not merge
        self.K_tb, self.K_ls = (turb + buoy) * eff, lam * eff / circulation(0.1, cfg)[1]
        D = np.zeros((N, N))
        j = i[1:]
        if cfg.daughters == "uniform":
            D = np.triu(np.broadcast_to(2 * h / self.v, (N, N)), 1).copy()
            D[j, j] = 0.75 * h / self.v[j]
            if cfg.edge_split:
                D[j - 1, j] += 0.25 * h / self.v[j]
        else:                                            # two equal halves
            D[(j - 1) // 2, j] += 1.0
            D[j // 2, j] += 1.0
        self.birth = D * self.b
        self.k_minus = i[:, None] - i[None, :]           # partner of class j for the sum class k

    def kernel(self, phi):
        """Coalescence kernel at hold-up ``phi`` (enters through the laminar shear only)."""
        return self.K_tb + (circulation(phi, self.cfg)[1] * self.K_ls if self.shear else 0.0)

    def rhs(self, n, K):
        """Net rate per class and its exact Jacobian."""
        Kn = K @ n
        gain = np.where(self.k_minus >= 0, np.take_along_axis(K * n[:, None], np.maximum(self.k_minus, 0), 0), 0.0)
        gain[1:] += gain[:-1].copy()                     # half to class i + j, half to i + j + 1
        gain *= 0.5
        R = 0.5 * gain @ n - n * Kn + self.birth @ n - self.b * n
        J = gain - n[:, None] * K + self.birth
        J[np.diag_indices(self.N)] -= self.b + self.cfg.jac_factor * Kn
        return R, J

    def residual(self, n, K, phi):
        """Residual and Jacobian with the last equation replaced by the gas volume."""
        R, J = self.rhs(n, K)
        R[-1], J[-1] = n @ self.v - phi, self.v
        return R, J

    def start(self, phi):
        """Starting distribution exp(-v/0.05) with the gas volume ``phi``."""
        n = np.exp(-self.v / 0.05)
        return n * phi / (n @ self.v)

    def solve(self, phi):
        """Steady distribution at hold-up ``phi``; raises when newton does not converge."""
        K = self.kernel(phi)
        s = newton(lambda n: self.residual(n, K, phi), self.start(phi), damping="none", tol=1e-13, maxfev=40)
        if not s.success:
            raise RuntimeError("newton did not converge")
        n = s.x
        total = n.sum()
        return dict(n_i=n, n=total, r=float(radius(phi / total)), rate=0.5 * n @ K @ n / total, breakup=self.b @ n / total,
                    tail=n[-1] / n.max(), K=K, nit=s.nit)

    def bins(self, n):
        """Number fractions in the paper's classes of 0.02 cm3, the last one open."""
        m = int(round(0.02 / self.h))
        q = np.add.reduceat(n, np.arange(0, 8 * m, m))
        return q / n.sum()


# ---- steady balance, second route ----------------------------------------------------------
class Collocation:
    """The same balance at Gauss points in ``s = v^(1/3)``, with piecewise polynomials.

    Every integral is split at its kink and at the panel edges; the gas volume enters as a border row
    with one multiplier. Its Newton iteration is plain NumPy. It shares with the class scheme the two
    kernel functions and nothing of the discretisation.
    """

    EDGES = (0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.95, 1.1, 1.3, 1.5)
    COARSE = (0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.25, 1.5)

    def __init__(self, U, c, shear, phi, cfg=WATER_25, edges=EDGES, order=12, n_quad=20):
        self.edges, self.order, self.phi = np.array(edges, float), order, phi
        x, w = np.polynomial.legendre.leggauss(order)
        self.xq, self.wq = np.polynomial.legendre.leggauss(n_quad)
        lo, hi = self.edges[:-1, None], self.edges[1:, None]
        self.nodes = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
        self.bary = np.array([1 / np.prod(x[k] - np.delete(x, k)) for k in range(order)])
        s = self.s = self.nodes.ravel()
        self.v = s**3
        self.w = (0.5 * (hi - lo) * w).ravel() * 3 * s**2
        K = lambda a, b: coalescence_kernel(a, b, U, c, phi, shear, cfg)             # noqa: E731
        self.b = breakup_frequency(self.v, U, cfg)
        N = len(s)
        self.loss, self.birth, self.gain = np.zeros((N, N)), np.zeros((N, N)), []
        for i in range(N):
            y, wy = self._rule(np.append(self.edges, s[i]))
            P = self.interpolate(y)
            self.loss[i] = (wy * K(self.v[i], y**3)) @ P
            up = y > s[i]
            self.birth[i] = (wy[up] * 2 / y[up] ** 3 * breakup_frequency(y[up] ** 3, U, cfg)) @ P[up]
            half = (self.v[i] / 2) ** (1 / 3)            # pairs v', v - v' counted once, v' < v/2
            e3 = self.edges**3
            kinks = (self.v[i] - e3[(e3 > self.v[i] / 2) & (e3 < self.v[i])]) ** (1 / 3)
            y, wy = self._rule(np.concatenate([[0.0, half], self.edges[self.edges < half], kinks]))
            z = (self.v[i] - y**3) ** (1 / 3)
            self.gain.append((wy * K(y**3, z**3), self.interpolate(y), self.interpolate(z)))

    def _rule(self, cuts):
        c = np.unique(cuts)
        lo, hi = c[:-1, None], c[1:, None]
        y = (0.5 * (hi - lo) * self.xq + 0.5 * (hi + lo)).ravel()
        return y, (0.5 * (hi - lo) * self.wq).ravel() * 3 * y**2

    def interpolate(self, y):
        """Matrix from the node values to the values at ``y`` (barycentric, per panel)."""
        k = np.clip(np.searchsorted(self.edges, y, side="right") - 1, 0, len(self.edges) - 2)
        d = y[:, None] - self.nodes[k]
        hit = np.abs(d) < 1e-15
        a = self.bary / np.where(hit, 1.0, d)
        a /= a.sum(axis=1, keepdims=True)
        a = np.where(hit.any(axis=1, keepdims=True), hit, a)
        P = np.zeros((len(y), self.nodes.size))
        P[np.arange(len(y))[:, None], k[:, None] * self.order + np.arange(self.order)] = a
        return P

    def solve(self):
        """Steady distribution; the multiplier of the volume row measures the quadrature error."""
        n = np.exp(-self.v / 0.05)
        vol = self.w * self.v
        n *= self.phi / (vol @ n)
        N = len(n)
        for _ in range(50):
            Ln = self.loss @ n
            F = self.birth @ n - n * Ln - self.b * n
            J = self.birth - np.diag(Ln + self.b) - n[:, None] * self.loss
            for i, (k, P, Q) in enumerate(self.gain):
                p, q = P @ n, Q @ n
                F[i] += k @ (p * q)
                J[i] += (k * q) @ P + (k * p) @ Q
            M = np.block([[J, n[:, None]], [vol[None, :], np.zeros((1, 1))]])
            step = np.linalg.solve(M, -np.append(F, vol @ n - self.phi))
            n = n + step[:N]
            if np.abs(step[:N]).max() < 1e-12 * n.max():
                total = self.w @ n
                return dict(n=total, r=float(radius(self.phi / total)), rate=0.5 * (self.w * n) @ (self.loss @ n) / total,
                            breakup=(self.w * self.b) @ n / total, multiplier=step[N])
        raise RuntimeError("the collocation did not converge")


# ---- cached solves (inside one run) --------------------------------------------------------
@lru_cache(maxsize=None)
def balance(U, c, shear, h, cfg, v_max=1.2):
    """Cached class balance."""
    return ClassBalance(U, c, shear, h, cfg, v_max)


@lru_cache(maxsize=None)
def steady(U, c, shear, phi, h, cfg, v_max=1.2):
    """Cached steady state of the class balance."""
    return balance(U, c, shear, h, cfg, v_max).solve(phi)


@lru_cache(maxsize=None)
def reference(U, c, shear, phi, cfg, coarse=False):
    """Cached steady state of the collocation (12 nodes per panel; ``coarse``: 8 on wider panels)."""
    if coarse:
        return Collocation(U, c, shear, phi, cfg, Collocation.COARSE, 8).solve()
    return Collocation(U, c, shear, phi, cfg).solve()


HOLDUPS = 0.02 * 1.25 ** np.arange(15)      # 0.02 to 0.455, scanned upwards


@lru_cache(maxsize=None)
def holdup_needed(U, c, shear, r_target, cfg, h=0.005, v_max=1.2):
    """Hold-up at which the balance has the mean radius ``r_target``.

    Scans ``HOLDUPS`` upwards, requires one sign change over the part of the scan that converges, and
    refines it. Returns ``inf`` when the radius stays below the target on the whole scan.
    """
    f = lambda p: steady(U, c, shear, float(p), h, cfg, v_max)["r"] - r_target              # noqa: E731
    scan = []
    for p in HOLDUPS:
        try:
            scan.append(f(p))
        except (RuntimeError, np.linalg.LinAlgError):
            break
    scan = np.array(scan)
    k = np.flatnonzero(scan[:-1] * scan[1:] < 0)
    if len(k) == 0 and len(scan) == len(HOLDUPS) and scan.max() < 0:
        return math.inf
    if len(k) != 1:
        raise RuntimeError(f"{len(k)} hold-ups give the radius {r_target}")
    return one_root(f, HOLDUPS[k[0]], HOLDUPS[k[0] + 1], n_scan=3, xtol=1e-9)


@lru_cache(maxsize=None)
def factor_needed(U, shear, r_target, phi, cfg, h=0.005, v_max=1.2):
    """Factor c at which the balance at hold-up ``phi`` has the mean radius ``r_target``."""
    return one_root(lambda c: steady(U, float(c), shear, phi, h, cfg, v_max)["r"] - r_target, 0.5, 4.0, n_scan=15, xtol=1e-9)


# ---- studies: each returns the claim values of one configuration ---------------------------
CASES = ((1.0, False), (1.0, True), (2.0, False), (2.0, True))
PRINTED_R = {4.4: 0.24, 5.2: 0.23}          # cm, predicted mean radii (p. 1494)
PARTNERS = (0.15, 0.19, 0.25, 0.31)         # cm3, largest partner classes of the scan
RULES = ("harm", "mean", "max")             # radius in Eq. 20: equivalent, mean, larger
EPS_SCAN = tuple(np.round(np.arange(0.85, 1.2501, 0.05), 2))
CLASS_ONLY = dict(daughters="uniform", edge_split=True, jac_factor=1.0)


def band_values(cfg, data):
    """Hold-up band of R3 at 5.2 cm/s: (low, high with the page's break-up rate, high from the figures alone).

    The rates per volume of Figs. 5 and 7 and the rates per bubble of Figs. 11 and 14 are divided into one
    another and multiplied by the zero-salt mean volume of Fig. 13 (times ``cfg.v_band_factor``).
    """
    f, z = data["fig567"], data["zero"]
    v = float(data["fig13"].bubble_volume_cm3.iloc[0]) * cfg.v_band_factor
    z11 = float(z[z.figure == 11].per_bubble_1_s.iloc[0])
    z14 = float(z[(z.figure == 14) & (z.kind == "model")].per_bubble_1_s.iloc[0])
    low = f.coalescence_model.iloc[7] / z11 * v
    high = f.breakup_model.iloc[7] / (bars(data["fig8"]["data"]) @ breakup_frequency(VC, 5.2, cfg)) * v
    return low, high, f.breakup_model.iloc[7] / z14 * v


def band_measured(cfg, data):
    """Lower band edge from the measured points: Fig. 5 over Fig. 12, times the volume of Fig. 13 and of Fig. 6.

    The volume of Fig. 13 carries ``cfg.v_band_factor``; the volume of Fig. 6 at 5.24 cm/s carries ``cfg.v_bottom``.
    """
    z = data["zero"]
    z12 = float(z[(z.figure == 12) & (z.kind == "data")].per_bubble_1_s.iloc[0])
    rate = float(data["fig567"].coalescence_data.iloc[7]) / z12
    return rate * float(data["fig13"].bubble_volume_cm3.iloc[0]) * cfg.v_band_factor, rate * float(bottom_volumes(cfg, data)[7])


def band_fig6(data):
    """The band had the zero-salt mean volume been that of Fig. 6 (lower port, 5.24 cm/s), rounded to 0.001."""
    factor = float(data["fig567"].V_bottom_cm3.iloc[7]) / float(data["fig13"].bubble_volume_cm3.iloc[0])
    low, high, _ = band_values(replace(WATER_25, v_band_factor=factor), data)
    return round(low, 3), round(high, 3)


def with_band(cfg, data):
    """``cfg`` with its hold-up band filled in (rounded to 0.001), from the baseline water properties."""
    if cfg.band is not None:
        return cfg
    low, high, _ = band_values(replace(WATER_25, v_band_factor=cfg.v_band_factor), data)
    return replace(cfg, band=(round(low, 3), round(high, 3)))


def at_20C(cfg):
    """The configuration with water at 20 C and every other field kept."""
    w = WATER_20
    return replace(cfg, sigma=w.sigma, rho=w.rho, nu=w.nu, mu_c=w.mu_c, mu_d=w.mu_d)


def pressure_ratio(cfg=WATER_25):
    """P1/P2 of Eq. 6."""
    return 1 + cfg.rho * G * cfg.H_T / cfg.p2


def bars(values):
    """Bar heights as whole percents, normalised to one."""
    x = np.round(np.asarray(values, float), 2)
    return x / x.sum()


def fractions(U, c, shear, phi, cfg):
    """Number fractions of the steady state in the eight classes of Fig. 8."""
    return balance(U, c, shear, 0.0025, cfg).bins(steady(U, c, shear, phi, 0.0025, cfg)["n_i"])


def fig1(cfg, data, weights=None):
    """Fig. 1 scores for one configuration."""
    f = data["fig1"]
    return Fig1(cfg, f.coalescence_1_cm3_s.to_numpy() + cfg.read_shift, f.breakup_1_cm3_s.to_numpy(), weights)


def study_constants(cfg, data):
    """R0: printed constants recomputed."""
    cold = at_20C(cfg)
    out = {f"c1_uc_{t}": math.sqrt(critical_weber(k) / 2) for t, k in ((25, cfg), (20, cold))}
    out |= {f"c1_we_radius_{t}": critical_weber(k) / 2 for t, k in ((25, cfg), (20, cold))}
    out["c1_we_diameter_25"] = critical_weber(cfg)
    s7, sn = shear_constant(cfg.alpha), shear_constant(cfg.alpha_net)
    out |= dict(c18_const_07=s7, c18_const_net=sn, c18_tenths_07=round(10 * s7), c18_tenths_net=round(10 * sn))
    out |= {f"c18_margin_{k}": 0.05 - abs(x - round(10 * x) / 10) for k, x in (("07", s7), ("net", sn))}
    out["c18_alpha_low"] = one_root(lambda a: shear_constant(a) - cfg.c_shear - 0.05, 0.6, 0.76)
    out["c18_alpha_high"] = one_root(lambda a: shear_constant(a) - cfg.c_shear + 0.05, 0.6, 0.76)
    out["r0_energy_ratio"] = cfg.cut ** (11 / 3)
    out["r0_turb_const"] = cfg.c_u / 16
    for U in (0.58, 5.2):
        out[f"r0_microscale_{U}"] = 2 * cfg.nu**0.75 / dissipation(U, cfg) ** 0.25
    out["r0_eps_3.5"] = dissipation(3.5, cfg) * 1e-4
    out["r0_pressure_ratio"] = pressure_ratio(cfg)
    return out


def study_breakup(cfg, data):
    """R1: the break-up curve of Fig. 1, k = 1/d_e and the small eddies."""
    out, ratio = {}, []
    x8 = [bars(data["fig8"][k]) for k in ("data", "model")]
    z = data["zero"]
    drawn = float(z[(z.figure == 14) & (z.kind == "model")].per_bubble_1_s.iloc[0])
    for t, k in ((25, cfg), (20, at_20C(cfg))):
        out[f"c2_dev_{t}"] = fig1(k, data).dev_break
        ratio += [x @ breakup_frequency(VC, 5.2, k) / drawn for x in x8]
    F = fig1(cfg, data)
    small = replace(cfg, cut=cfg.small_cut)
    b52, s52 = (breakup_frequency(VC, 5.2, k) for k in (cfg, small))
    s35 = breakup_frequency(VC, 3.5, small) / breakup_frequency(VC, 3.5, cfg) - 1
    gap = F.drawn_break[0] - F.n * F.b[0]
    out |= dict(c2_first_gap=gap, c2_dev_all=F.dev_break_all, c2_dev_all_20=fig1(at_20C(cfg), data).dev_break_all)
    out |= dict(c2_n_i=F.n, c2_first_computed=F.n * F.b[0], c3_ratios=ratio, c3_ratio_min=min(ratio), c3_ratio_max=max(ratio),
                c3_b_data=x8[0] @ b52, c3_b_model=x8[1] @ b52, c4_share_fig8=x8[0] @ s52 / (x8[0] @ b52) - 1,
                c4_share_003=s35[1], c4_share_015=s35[-1])
    return out


def study_readings(cfg, data):
    """Competing readings of the break-up steps, scored on Fig. 1 and per bubble."""
    x = bars(data["fig8"]["data"])
    dev = lambda **k: fig1(replace(cfg, **k), data).dev_break                        # noqa: E731
    out = {f"read_cut_{q:g}": dev(cut=q) for q in (0.10, 0.15, 0.25, 0.30)}
    out["read_we_diameter"] = dev(c_uc=cfg.c_uc / math.sqrt(2))
    out["read_eps_base"] = dev(eps_factor=pressure_ratio(cfg))
    out["read_fig2_weights"] = fig1(cfg, data, data["fig2"].fraction).dev_break
    out["read_k_radius"] = x @ breakup_frequency(VC, 5.2, replace(cfg, k_de=2 * cfg.k_de))
    kr = replace(cfg, k_de=2 * cfg.k_de)                       # k = 1/r_e: the scale n_i is refitted to the break-up curve
    out["read_k_radius_lvl_min"] = level_min(kr, data, cfg.c_level)
    out["read_k_radius_lvl_max"] = max(float(fig1(replace(kr, length=q, partners=p), data).ratio(cfg.c_level).max()) for q in RULES for p in PARTNERS)
    s = fig1(replace(cfg, length="min"), data).shape_fit()
    larger = fig1(replace(cfg, length="max"), data).dev(1.0)
    return out | dict(read_min_radius_c=s[0], read_min_radius_dev=s[1], read_max_radius_dev_c1=larger)


def study_coalescence(cfg, data):
    """R2: the coalescence curve of Fig. 1."""
    cold = at_20C(cfg)
    F = fig1(cfg, data)
    closures = [fig1(replace(k, length=q), data).dev(c) for k in (cfg, cold) for q in ("harm", "mean") for c in cfg.closures]
    fits = {(t, q): fig1(replace(k, length=q), data) for t, k in ((25, cfg), (20, cold)) for q in ("harm", "mean", "max")}
    shape = {k: f.shape_fit() for k, f in fits.items()}
    level = {k: f.level_fit() for k, f in fits.items()}
    scan = [fig1(replace(cfg, eps_factor=cfg.eps_factor * e), data).shape_fit()[0] for e in EPS_SCAN]
    two = [level[t, q] for t in (25, 20) for q in ("harm", "mean")]
    cs = [s[0] for s in shape.values()]
    worst = [fig1(replace(cfg, length=q, eps_factor=cfg.eps_factor * e), data).dev(1.0) for q in ("harm", "mean") for e in EPS_SCAN]
    out = dict(c5_min=min(closures), c5_eps_min=min(worst), closures=closures, shape=shape, level=level, eps_scan=scan,
               c6_min=min(cs), c6_max=max(cs), c6_harm=shape[25, "harm"][0], c6_harm_dev=shape[25, "harm"][1],
               c6_mean_dev=shape[25, "mean"][1], c6_eps_min=min(scan), c6_eps_max=max(scan), c7_min=min(two), c7_max=max(two),
               c7_harm=level[25, "harm"], c7_radius_max=max(level[25, "max"], level[20, "max"]))
    for c in (0.09375, 0.75, 1.0, 1.5, 2.0, 2.5):
        out[f"r2_dev_{c:g}"] = F.dev(c)
    out |= {"r2_level_1": F.level(1.0), "r2_level_2": F.level(2.0)}
    out["c9_drawn"] = F.crossing(F.curve, F.drawn_break)
    out["c9_model"] = F.crossing(F.rate(cfg.c_cross), F.n * F.b)
    out["c9_gap"] = abs(out["c9_model"] - out["c9_drawn"])
    b = replace(cfg, contact=cfg.contact_B, log_h=cfg.log_h * 0.75)    # reading B: length r/4, h_o = 1e-3 cm
    FB = fig1(b, data)
    out |= dict(readB_factor=float(time_ratio(0.05, 0.05, 3.5, b) / time_ratio(0.05, 0.05, 3.5, cfg)), readB_dev=FB.dev(1.0),
                readB_level=FB.level(1.0), readB_dev_mean=fig1(replace(b, length="mean"), data).dev(1.0),
                readA_dev_mean=fig1(replace(cfg, length="mean"), data).dev(2.0))
    return out


def level_min(cfg, data, c, top=PARTNERS):
    """Smallest ratio of computed to drawn coalescence over the nodes, length rules and partner ranges."""
    return min(float(fig1(replace(cfg, length=q, partners=p), data).ratio(c).min()) for q in RULES for p in top)


def study_partners(cfg, data):
    """R2: what the unprinted partner range and length rule do to the level and the shape of Fig. 1."""
    out, table = {}, {}
    for p in PARTNERS:
        for q in RULES:
            F = fig1(replace(cfg, length=q, partners=p), data)
            x = F.ratio(1.0)
            table[p, q] = (*F.shape_fit(), F.dev(1.0), float(x.min()), float(x.max()))
    out["partner_table"] = table
    k = lambda e, base=cfg: replace(base, eps_factor=base.eps_factor * float(e))     # noqa: E731
    out["lvl_closures"] = {c: level_min(cfg, data, c) for c in cfg.closures}
    out["lvl_min_100"] = level_min(cfg, data, cfg.c_level)
    out["lvl_smallest_100"] = out["lvl_min_100"]     # quoted as a value beside the bound
    out["lvl_max_100"] = max(x[4] for x in table.values())
    out["lvl_min_110"] = level_min(k(1.10), data, cfg.c_level)
    out |= {f"k1_phi_{t}": fig1(replace(cfg, partners=p), data).gas_fraction() for p, t in zip(PARTNERS, ("8", "19", "25", "31"))}
    out["k1_phi_ay"] = holdup_akita(3.5, cfg)
    for t, base in ((25, cfg), (20, at_20C(cfg))):
        out[f"lvl_eps_one_{t}"] = one_root(lambda e: math.log(level_min(k(e, base), data, cfg.c_level)), 0.9, 1.4, 8, 1e-10)
    wide = {q: fig1(replace(cfg, length=q, partners=cfg.partners_wide), data) for q in RULES}
    for q, F in wide.items():
        out[f"wide_c_{q}"], out[f"wide_dev1_{q}"] = F.shape_fit()[0], F.dev(1.0)
    cs = [fig1(replace(b, length=q, partners=cfg.partners_wide), data).shape_fit()[0] for b in (cfg, at_20C(cfg)) for q in RULES]
    out |= dict(wide_c_min=min(cs), wide_c_max=max(cs))
    out["wide_dev1_worst"] = max(out[f"wide_dev1_{q}"] for q in RULES)
    # the eight classes again: Eq. 6 scan for all rules, and the score with one node left out
    scan = {q: [fig1(replace(k(e), length=q), data) for e in EPS_SCAN] for q in RULES}
    cs = [F.shape_fit()[0] for q in RULES for F in scan[q]]
    larger = [F.dev(1.0) for F in scan["max"]]
    keep = np.arange(8) != cfg.drop_node
    eight = [fig1(replace(cfg, length=q), data) for q in RULES]
    d1 = [minimax(F.sums(1.0)[keep], F.drawn[keep])[1] for F in eight]
    c1 = [F.shape_fit(keep=keep)[0] for F in eight]
    return out | dict(c6_eps3_min=min(cs), c6_eps3_max=max(cs), larger_eps_min=min(larger), larger_eps_max=max(larger),
                      drop_dev1_min=min(d1), drop_dev1_max=max(d1), drop_c_min=min(c1), drop_c_max=max(c1))


def study_corners(cfg, data, err=0.0009):
    """Range of the shape fit over the 256 corners of the reading error."""
    F = fig1(cfg, data)
    c = [F.shape_fit(F.drawn + err * (2 * np.array(s) - 1))[0] for s in np.ndindex(*(2,) * 8)]
    return dict(c6_corner_min=min(c), c6_corner_max=max(c))


def study_contact(cfg, data):
    """R2: contact times of Eq. 20 in ms."""
    r = radius(np.array([0.01, 0.15]))
    tau = np.array([[1e3 * contact_time(x, U, cfg) for x in r] for U in (0.58, 3.5, 5.2)])
    out = dict(c8_min=tau.min(), c8_tau_022=1e3 * float(contact_time(0.22, 5.2, cfg)), c8_tau_large=tau[-1, -1],
               c8_tau_quarter=1e3 * float(contact_time(0.22, 5.2, replace(cfg, contact=0.25 * cfg.contact))))
    out["c8_eps_flip"] = (out["c8_min"] / 15.0) ** 3
    out["c8_eps_10ms"] = (out["c8_min"] / 10.0) ** 3
    return out


def study_film(cfg, data):
    """R4: drainage with attraction, closed form against quadrature."""
    gap, ratio = [], []
    for r in (0.16, 0.22):
        for h0 in (1e-2, 1e-3):
            for m, B in ((4, cfg.B_ret), (3, 1e-13)):         # A = 1e-13 erg is an example, not printed
                x = film_log(r, h0, 1e-6, B, m, cfg, cfg.film_power_closed)
                gap.append(abs(x / film_log_quad(r, h0, 1e-6, B, m, cfg) - 1))
                if m == 4:
                    ratio.append(x / math.log(h0 / 1e-6))
    return dict(c10_gap=max(gap), c11_min=min(ratio), c11_max=max(ratio), film_ratios=ratio)


LADDER = (0.02, 0.01, 0.005, 0.0025)


def study_balance(cfg, data):
    """R3: the class balance against the collocation at 5.2 cm/s, c = 2, with shear."""
    base = replace(cfg, **CLASS_ONLY)
    U, c, shear = 5.2, 2.0, True
    phi = holdup_akita(U, cfg)
    ref = reference(U, c, shear, phi, base)
    s = [steady(U, c, shear, phi, h, cfg) for h in LADDER]
    er, eg = np.array([x["r"] - ref["r"] for x in s]), np.array([x["rate"] / ref["rate"] - 1 for x in s])
    order = np.log2(np.abs(eg[:-1] / eg[1:]))
    own = observed_orders(lambda k: s[int(k) - 1]["rate"] if k < 3 else s[int(round(math.log2(k)))]["rate"], (1, 2, 4, 8))
    out = dict(gap_r=er, gap_rate=eg, order_rate=order, order_r=np.log2(np.abs(er[:-1] / er[1:])), own_orders=own["orders"],
               own_limit=own["extrapolated"], reference=ref, c12_r_gap=abs(er[-1]), c12_rate_gap=abs(eg[-1]),
               c13_order_min=order[1:].min(), c13_order_max=order[1:].max(), c12_limit_gap=abs(own["extrapolated"] / ref["rate"] - 1))
    B = balance(U, c, shear, LADDER[-1], cfg)
    vol = []
    for n in (B.start(phi), s[-1]["n_i"]):
        R, _ = B.rhs(n, s[-1]["K"])
        vol.append(abs(B.v @ R) / (B.v @ (B.b * n)))
    small = balance(U, c, shear, LADDER[0], cfg)
    K = small.kernel(phi)
    jac = check_jacobian(lambda n: small.residual(n, K, phi), small.start(phi))
    out |= dict(c20_volume=max(vol), c20_number=abs(s[-1]["rate"] / s[-1]["breakup"] - 1), c20_jacobian=float(jac["max_rel_error"]),
                jacobian_ok=bool(jac["ok"]), nit=s[-1]["nit"], tail=s[-1]["tail"])
    return out


def study_holdup(cfg, data):
    """R3: hold-up that each reading needs for the printed radii, against the band."""
    out, outside, depths, b6, inside6 = {}, 0, [], band_fig6(data), 0
    for c, shear in CASES:
        lo, mid, hi = (holdup_needed(5.2, c, shear, r, cfg) for r in (0.225, 0.23, 0.235))
        out[f"need_{c:g}_{'shear' if shear else 'none'}"] = (lo, mid, hi)
        inside6 += b6[0] <= lo and hi <= b6[1]
        depth = min(hi, cfg.band[1]) - max(lo, cfg.band[0])      # overlap of the interval with the band, negative: a gap
        outside += depth < 0
        depths.append(abs(depth))
    lo, mid, hi = out["need_2_shear"]
    return out | dict(c14_inside_fig6=int(inside6), band6=b6, c14_outside=int(outside), c14_margin=min(depths), c14_edge_gap=abs(lo - cfg.band[0]),
                      c14_need_2_shear=mid, c14_need_2_low=lo, c14_need_2_high=hi, c14_need_1_none=out["need_1_none"][1],
                      c14_need_1_none_high=out["need_1_none"][2])


def study_radii(cfg, data):
    """R3: factor wanted, and radii found, at the hold-up of Akita and Yoshida."""
    phi = {U: holdup_akita(U, cfg) for U in PRINTED_R}
    need = {(U, s): [factor_needed(U, s, r + d, phi[U], cfg) for d in (0.005, 0.0, -0.005)] for U, r in PRINTED_R.items() for s in (True, False)}
    flat = need[4.4, True] + need[5.2, True]
    out = dict(phi_ay=phi, c_need=need, c15_need_44=need[4.4, True][1], c15_need_52=need[5.2, True][1], c15_min=min(flat), c15_max=max(flat),
               c15_none_44=need[4.4, False][1], c15_none_52=need[5.2, False][1])
    for U in PRINTED_R:
        out[f"r3_phi_ay_{U}"] = phi[U]
        for name, c, s in (("1_none", 1.0, False), ("1_shear", 1.0, True), ("2_none", 2.0, False), ("2_shear", 2.0, True), ("B_shear", 0.75 * 4 ** (2 / 3), True)):
            out[f"r3_radius_{name}_{U}"] = steady(U, c, s, phi[U], 0.0025, cfg)["r"]
    return out


def study_eight(cfg, data):
    """R3: the class balance on the classes of the figures alone (``v_top``, width 0.02 cm3)."""
    phi = {U: holdup_akita(U, cfg) for U in PRINTED_R}
    out, inside, gaps, b6, inside6 = {}, 0, [], band_fig6(data), 0
    for c, shear in CASES:
        need = tuple(holdup_needed(5.2, c, shear, r, cfg, 0.02, cfg.v_top) for r in (0.225, 0.23, 0.235))
        out[f"x8_need_{c:g}_{'shear' if shear else 'none'}"] = need
        inside6 += b6[0] <= need[0] and need[2] <= b6[1]
        inside += cfg.band[0] <= need[0] and need[2] <= cfg.band[1]
        gaps += [abs(a - b) for a in (need[0], need[2]) for b in cfg.band if math.isfinite(a)]
    for U, r in PRINTED_R.items():
        x = steady(U, 1.0, False, phi[U], 0.02, cfg, cfg.v_top)["r"]
        t = f"{10 * U:.0f}"
        out |= {f"x8_r_{t}": x, f"x8_hundredths_{t}": round(100 * x), f"x8_margin_{t}": 0.005 - abs(x - round(100 * x) / 100)}
        for s, name in ((False, "none"), (True, "shear")):
            out[f"x8_c_{name}_{t}"] = factor_needed(U, s, r, phi[U], cfg, 0.02, cfg.v_top)
    share = []                                       # gas volume above the figures' classes, open range
    for c, shear in CASES:
        s = steady(5.2, c, shear, holdup_needed(5.2, c, shear, 0.23, cfg), 0.005, cfg)
        v = balance(5.2, c, shear, 0.005, cfg).v
        share.append(float((s["n_i"] * v)[v > 0.16].sum() / (s["n_i"] @ v)))
    return out | dict(x8_inside_fig6=int(inside6), x8_inside=int(inside), x8_gap=min(gaps, default=math.inf), x8_hold_none=out["x8_need_1_none"][1],
                      x8_hold_shear=out["x8_need_2_shear"][1], x8_above_min=min(share), x8_above_max=max(share))


def study_mechanisms(cfg, data):
    """R5: shares of the three collision mechanisms."""
    x = bars(data["fig8"]["data"])
    share, over = {}, {}
    for U in (4.4, 5.2):
        for phi in (holdup_akita(4.4, cfg), holdup_akita(U, cfg), cfg.band[1]):
            t, b, s = (x @ k @ x for k in collision_kernels(VC[:, None], VC[None, :], U, phi, cfg))
            share[U, phi], over[U, phi] = s / (t + b + s), s / t
    out = dict(share=share, over=over, c16_share_min=min(share.values()), c16_share_max=max(share.values()),
               c16_over_turb_52=over[5.2, holdup_akita(5.2, cfg)], c16_u_max_52=circulation(holdup_akita(5.2, cfg), cfg)[0])
    for U in (0.58, 3.5):
        t, b, _ = collision_kernels(VC[:, None], VC[None, :], U, 0.0, cfg)
        out[f"c17_ratio_{U}"] = float((b / t).max())
    return out


def bottom_volumes(cfg, data):
    """Mean volumes at the bottom port (Fig. 6), with the misreadings of the break table."""
    vb = data["fig567"].V_bottom_cm3.to_numpy().copy()
    for i, x in cfg.v_bottom:
        vb[i] = x
    return vb


def study_ports(cfg, data):
    """R6: number balance between the ports, plotted points of Figs. 5 to 7 against needed."""
    f, vb = data["fig567"], bottom_volumes(cfg, data)
    need = f.U_cm_s.to_numpy() / 100.0 * (1 / f.V_top_cm3.to_numpy() - 1 / vb)
    plotted = (f.breakup_data - f.coalescence_data).to_numpy()
    out = dict(need=need, plotted=plotted)
    names = ("058", "087", "131", "175", "262", "349", "437")          # at 5.24 cm/s nothing is needed
    return out | {f"c19_ratio_{t}": plotted[i] / need[i] for i, t in enumerate(names)}


def study_figures(cfg, data):
    """Shown beside the verdicts: Figs. 2, 5, 7 and 8 and the hold-ups they imply."""
    model = bars(data["fig8"]["model"])
    q = {k: fractions(5.2, *k, holdup_needed(5.2, *k, PRINTED_R[5.2], cfg), cfg) for k in CASES}
    out = dict(fig8_bins=q, fig8_gap={k: float(np.abs(x - model).max()) for k, x in q.items()})
    out["fig8_gap_max"], out["fig8_gap_min"] = max(out["fig8_gap"].values()), min(out["fig8_gap"].values())
    x2 = data["fig2"].fraction.to_numpy()
    v2 = float(x2 @ VC / x2.sum())
    out["fig2_mean_volume"] = v2
    for c in (1.0, 2.0):
        out[f"fig2_need_{c:g}"] = holdup_needed(3.5, c, False, float(radius(v2)), cfg)
    r2, phi35 = float(radius(v2)), holdup_akita(3.5, cfg)
    out["fig2_c_ay"] = factor_needed(3.5, False, r2, phi35, cfg)
    out["need_2_shear_44"] = holdup_needed(4.4, 2.0, True, PRINTED_R[4.4], cfg)
    f, fits = data["fig567"], {}
    for U, row, name, x in ((3.5, 5, "Fig. 2 bars", x2 / x2.sum()), (3.5, 5, "Fig. 8 data bars", bars(data["fig8"]["data"])),
                            (5.2, 7, "Fig. 8 data bars", bars(data["fig8"]["data"])), (5.2, 7, "Fig. 8 model bars", model)):
        n = f.breakup_model.iloc[row] / (x @ breakup_frequency(VC, U, cfg))
        for shear in ((False,) if U < 4 else (False, True)):
            fits[U, name, shear] = one_root(lambda c: math.log(0.5 * n**2 * (x @ coalescence_kernel(
                VC[:, None], VC[None, :], U, c, n * (x @ VC), shear, cfg) @ x) / f.coalescence_model.iloc[row]), 0.0, 6.0)
    out |= dict(fig57_factors=fits, fig57_min=min(fits.values()), fig57_max=max(fits.values()))
    band_low, band_high, out["band_high_fig"] = band_values(cfg, data)        # the last from the figures alone
    high = holdup_needed(5.2, 2.0, True, 0.235, cfg)
    out |= dict(band_fig_fits=int(high <= out["band_high_fig"]), band_fig_margin=abs(high - out["band_high_fig"]))
    out |= dict(band_low=band_low, band_high=band_high)
    out["band_meas_13"], out["band_meas_6"] = band_measured(cfg, data)
    return out


def study_flips(cfg, data):
    """Factors on Eq. 6 at which the supporting verdicts change."""
    k = lambda e: replace(cfg, eps_factor=cfg.eps_factor * float(e))                 # noqa: E731
    r1 = lambda e: steady(5.2, 1.0, False, cfg.band[0], 0.005, k(e))["r"]                # noqa: E731
    out = dict(flip_level_15=one_root(lambda e: fig1(k(e), data).level_fit() - 1.5, 0.9, 1.25, 8, 1e-10),
               flip_level_17=one_root(lambda e: fig1(k(e), data).level_fit() - 1.7, 0.9, 1.25, 8, 1e-10),
               flip_level_base=fig1(k(pressure_ratio(cfg)), data).level_fit(),
               flip_dev_base=fig1(k(pressure_ratio(cfg)), data).dev_break,
               flip_dev_low=one_root(lambda e: fig1(k(e), data).dev_break - 0.08, 0.85, 1.0, 8, 1e-10),
               flip_dev_high=one_root(lambda e: fig1(k(e), data).dev_break - 0.08, 1.05, 1.25, 8, 1e-10),
               flip_agree=one_root(lambda e: fig1(k(e), data).level_fit() - fig1(k(e), data).shape_fit()[0], 0.9, 1.1, 8, 1e-10),
               flip_c1_enters=one_root(lambda e: r1(e) - 0.23, 0.95, 1.25, 7, 1e-9),
               flip_c2_leaves=one_root(lambda e: steady(5.2, 2.0, True, cfg.band[1], 0.005, k(e))["r"] - 0.235, 0.8, 1.3, 7, 1e-9),
               flip_c15_16=min(one_root(lambda e: steady(U, 1.6, True, holdup_akita(U, cfg), 0.005, k(e))["r"] - r - 0.005, 0.8, 1.3, 7, 1e-9)
                               for U, r in PRINTED_R.items()),
               flip_c1_edge=one_root(lambda e: r1(e) - 0.235, 0.95, 1.25, 7, 1e-9))
    for name, e in (("110", 1.10), ("base", pressure_ratio(cfg))):
        out |= {f"c15_{name}_{10 * U:.0f}": factor_needed(U, True, r, holdup_akita(U, cfg), k(e)) for U, r in PRINTED_R.items()}
    out["flip_level_all"] = fig1(replace(cfg, half=1.0), data).level_fit()
    half = replace(cfg, c_shear=cfg.c_shear / 2)
    out["flip_half_shear_high"] = holdup_needed(5.2, 2.0, True, 0.235, half)
    return out


STUDIES = dict(constants=study_constants, breakup=study_breakup, readings=study_readings, coalescence=study_coalescence,
               partners=study_partners, corners=study_corners, eight=study_eight,
               contact=study_contact, film=study_film, balance=study_balance, holdup=study_holdup, radii=study_radii,
               mechanisms=study_mechanisms, ports=study_ports, figures=study_figures, flips=study_flips)


_KEYS = {}                                   # claim names of each study, learnt from its first successful run


def run(cfg, only, data):
    """Values of the studies named in ``only`` (all when ``None``) for one configuration.

    A study whose root search finds no root (a defect that leaves no solution) returns nan for all its keys.
    """
    out, cfg = {}, with_band(cfg, data)
    for name in only or STUDIES:
        try:
            got = STUDIES[name](cfg, data)
        except RuntimeError:                  # no root for this configuration: the claims of the study are nan
            if name not in _KEYS:
                raise
            got = dict.fromkeys(_KEYS[name], math.nan)
        else:
            _KEYS.setdefault(name, tuple(got))
        out |= got
    return out


# ---- check values --------------------------------------------------------------------------
def check_values(data, cfg=WATER_25):
    """The page's value for every row of ``data/check_values.csv``."""
    out, m2, cfg = {}, 1e-4, with_band(cfg, data)
    for U in (0.58, 3.5, 4.4, 5.2):
        out[f"eps_{U}_W_kg"] = dissipation(U, cfg) * m2
        out[f"microscale_{U}_cm"] = 2 * cfg.nu**0.75 / dissipation(U, cfg) ** 0.25
    for t, k in ((20, WATER_20), (25, WATER_25)):
        out[f"We_c_diameter_{t}C"], out[f"uc_const_{t}C"] = critical_weber(k), math.sqrt(critical_weber(k) / 2)
    out["We_c_from_1.52_on_radius"] = cfg.c_uc**2
    for t, a in (("0.7", 0.7), ("sqrt_half", math.sqrt(0.5))):
        out[f"eq13_const_alpha_{t}"], out[f"section_mean_shear_alpha_{t}"] = shear_constant(a), 4 / (3 * a**2)
    out["energy_ratio_20pct_eddy"] = cfg.cut ** (11 / 3)
    phi = {U: holdup_akita(U, cfg) for U in (3.5, 4.4, 5.2)}
    out |= {f"phi_akita_{U}": p for U, p in phi.items()}
    for t, a, b in (("01_05", 0.01, 0.05), ("05_05", 0.05, 0.05)):
        turb, buoy, lam = collision_kernels(a, b, 5.2, phi[5.2], cfg)
        r = 2 / (1 / radius(a) + 1 / radius(b))
        x = time_ratio(a, b, 5.2, cfg)
        out |= {f"thetaT_{t}_cm3_s": turb, f"thetaLS_{t}_cm3_s": lam, f"thetaB_{t}_cm3_s": buoy, f"ratio_{t}": x,
                f"t_drain_{t}_ms": 1e3 * drainage_time(r, cfg), f"tau_{t}_ms": 1e3 * contact_time(r, 5.2, cfg),
                f"lambda_c1_{t}": np.exp(-x), f"lambda_c2_{t}": np.exp(-2 * x)}
    out["ul_max_5.2_cm_s"] = circulation(phi[5.2], cfg)[0]
    c = study_contact(cfg, data)
    out |= {"tau_min_over_range_ms": c["c8_min"], "tau_0.22cm_5.2_ms": c["c8_tau_022"], "tau_quarter_radius_0.22cm_5.2_ms": c["c8_tau_quarter"]}
    for r in (0.16, 0.22):
        out[f"hstar_retarded_r{r}_nm"] = 1e7 * film_scale(r, cfg.B_ret, 4, cfg)
        for t, h0 in (("1e-4m", 1e-2), ("1e-5m", 1e-3)):
            x = film_log(r, h0, 1e-6, cfg.B_ret, 4, cfg)
            out[f"drain_log_retarded_r{r}_h0_{t}"], out[f"drain_ratio_retarded_r{r}_h0_{t}"] = x, x / math.log(h0 / 1e-6)
    out["drain_log_A1e-20J_r0.22_h0_1e-4m"] = film_log(0.22, 1e-2, 1e-6, 1e-13, 3, cfg)
    for U in (3.5, 5.2):
        out |= {f"b_{U}_V{v:.2f}_1_s": b for v, b in zip(VC, breakup_frequency(VC, U, cfg))}
    F, B, Z = fig1(cfg, data), study_breakup(cfg, data), study_figures(cfg, data)
    s = F.shape_fit()
    out |= {"fig1_n_i_1_cm3": F.n, "fig1_breakup_dev": F.dev_break, "fig1_c_shape": s[0], "fig1_c_shape_dev": s[1], "fig1_c_level": F.level_fit()}
    for c in (0.75, 1.0, 2.0):
        out[f"fig1_dev_c{c}"], out[f"fig1_level_c{c}"] = F.dev(c), F.level(c)
    x8 = {k: bars(data["fig8"][k]) for k in ("data", "model")}
    out |= {f"fig8_{k}_beta_per_bubble": B[f"c3_b_{k}"] for k in x8} | {f"fig8_{k}_mean_radius_cm": radius(x @ VC) for k, x in x8.items()}
    out |= {"small_eddy_share_fig8_5.2": B["c4_share_fig8"], "small_eddy_share_V0.15_3.5": B["c4_share_015"], "small_eddy_share_V0.03_3.5": B["c4_share_003"]}
    M = study_mechanisms(cfg, data)
    out |= {f"max_buoyancy_over_turbulence_{U}": M[f"c17_ratio_{U}"] for U in (0.58, 3.5)}
    for U, p in ((4.4, phi[4.4]), (5.2, phi[5.2]), (5.2, 0.1004), (5.2, 0.163)):
        k = [x8["data"] @ q @ x8["data"] for q in collision_kernels(VC[:, None], VC[None, :], U, p, cfg)]
        out[f"shear_share_{U}_phi{p:.4f}"] = k[2] / sum(k)
    for U, r in PRINTED_R.items():
        for c, shear in CASES:
            t, q = f"c{c:.0f}_{'shear' if shear else 'noshear'}_{U}", steady(U, c, shear, phi[U], 0.0025, cfg)
            out |= {f"r_{t}_cm": q["r"], f"n_{t}_1_cm3": q["n"], f"rate_{t}_1_s": q["rate"], f"phi_need_{t}": holdup_needed(U, c, shear, r, cfg)}
        for t, shear in (("shear", True), ("noshear", False)):
            out[f"c_need_{t}_{U}"] = factor_needed(U, shear, r, phi[U], cfg)
    out |= {f"bin_c2_shear_5.2_V{v:.2f}": x for v, x in zip(VC, fractions(5.2, 2.0, True, phi[5.2], cfg))}
    out["fig2_mean_volume_cm3"] = Z["fig2_mean_volume"]
    return out | {f"phi_need_fig2_c{c}": Z[f"fig2_need_{c}"] for c in (1, 2)}

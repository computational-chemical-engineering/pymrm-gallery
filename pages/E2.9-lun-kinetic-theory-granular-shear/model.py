"""Kinetic theory of granular shear flow of Lun, Savage, Jeffrey and Chepurniy (1984), page E2.9.

Section 3: the collisional stresses and dissipation of inelastic spheres in simple shear as integrals over the
collision sphere (eqs 3.10-3.11), their curve fits (eqs 3.12-3.16) and the relation e(R) (eq 3.17). Section 3.3: the
other theories as the paper restates them. Section 4: the closures for slightly inelastic particles (eqs 4.9-4.28).
The CHOSEN plane Couette problem with these closures: a pymrm finite-volume route and a scipy solve_bvp route.

Every quantity is dimensionless, in the paper's groups. Every printed constant arrives through one dictionary ``C``
(``constants``), read from the printed-numbers file, so a mistyped constant is one changed entry.
"""

from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy.integrate import quad, solve_bvp
from scipy.special import erfc, roots_legendre

from pymrm import NumJac, construct_div, construct_grad, interp_cntr_to_stagg, newton
from pymrm.checks import find_roots

PI = np.pi
SQPI = np.sqrt(PI)


def constants(printed):
    """Floats from the printed strings ``{name: str}`` (a fraction ``p/q`` is evaluated exactly)."""
    return {k: float(Fraction(v)) for k, v in printed.items()}


# ------------------------------------------------------------------------------------------- section 3
@lru_cache(maxsize=None)
def _leggauss(n):
    """Gauss-Legendre nodes and weights on [-1, 1], computed once per n."""
    return roots_legendre(n)


def _zeta_integrals(P):
    """erfc(P) times int_0^inf z^k exp(-(z+P)^2) dz for k = 2 and 3, the zeta integrals in closed form."""
    E, X = erfc(P), np.exp(-P**2)
    return (E * ((SQPI / 4) * (1 + 2 * P**2) * E - 0.5 * P * X),
            E * (0.5 * (1 + P**2) * X - (SQPI / 4) * P * (3 + 2 * P**2) * E))


def collision_integrals(R, nm=None, nf=None, root=np.sqrt(3.0)):
    """(p_yy*, p_zz*, p_xy*, gamma*) of eqs 3.10-3.11 over the full unit sphere.

    Gauss-Legendre in k_y (``nm`` nodes) times the trapezoid rule in the azimuth (``nf`` nodes, even; the integrand
    is even in the azimuth about the x axis, so the nodes 0..nf/2 carry it), the zeta integral in closed form.
    ``root`` is the root of 3 in the prefactor of eq 3.11 (printed 3^(1/3), read 3^(1/2)).
    """
    if nm is None:
        nm, nf = (300, 600) if R < 20 else (600, 1600)
    mu, w = _leggauss(nm)
    f = np.arange(nf // 2 + 1) * 2 * PI / nf
    wf = np.full(f.size, 2 * (2 * PI / nf))
    wf[0] = wf[-1] = 2 * PI / nf
    MU, FF = np.meshgrid(mu, f, indexing="ij")
    W = np.outer(w, wf)
    s = np.sqrt(1 - MU**2)
    kx, ky, kz = s * np.cos(FF), MU, s * np.sin(FF)
    P = np.sqrt(3) / 2 * R * kx * ky                        # Phi of eq 3.2
    i2, i3 = _zeta_integrals(P)
    g2, g3 = W * i2, W * i3
    c = 4 * PI**-1.5 / R**2
    return np.array([c * np.sum(g2 * ky * ky), c * np.sum(g2 * kz * kz), c * np.sum(g2 * kx * ky),
                     2 * PI**-1.5 / (root * R**3) * np.sum(g3)])


def collision_integrals_polar(R, nt=200, nf=400, nz=80):
    """Second route for eqs 3.10-3.11: polar axis along z, Gauss-Legendre in the polar angle and in zeta on
    [0, max(0, -Phi) + 8], the trapezoid rule in the azimuth."""
    t, wt = _leggauss(nt)
    t, wt = (t + 1) * PI / 2, wt * PI / 2
    f = np.arange(nf) * 2 * PI / nf
    T, FQ = np.meshgrid(t, f, indexing="ij")
    W = np.outer(wt, np.full(nf, 2 * PI / nf)) * np.sin(T)
    kx, ky, kz = np.sin(T) * np.cos(FQ), np.sin(T) * np.sin(FQ), np.cos(T)
    P = np.sqrt(3) / 2 * R * kx * ky
    L = np.maximum(0.0, -P) + 8.0
    z, wz = _leggauss(nz)
    I2, I3 = np.zeros_like(P), np.zeros_like(P)
    for zi, wi in zip(z, wz):
        zeta = (zi + 1) / 2 * L
        g = wi * L / 2 * np.exp(-(zeta + P)**2)
        I2 += zeta**2 * g
        I3 += zeta**3 * g
    E = W * erfc(P)
    c = 4 * PI**-1.5 / R**2
    return np.array([c * np.sum(E * I2 * ky * ky), c * np.sum(E * I2 * kz * kz), c * np.sum(E * I2 * kx * ky),
                     2 * PI**-1.5 / (np.sqrt(3) * R**3) * np.sum(E * I3)])


def rho_n(R, d):
    """Eq 3.12."""
    return R**2 / (R**2 + d)


def d12(C, exchanged=False):
    """d_1, d_2 of eqs 3.13-3.14 from the printed d_1^2, d_2^2 (``exchanged`` swaps them)."""
    d1, d2 = np.sqrt(C["d1sq_factor"] * (4 - PI)), np.sqrt(C["d2sq_factor"] * (4 - PI))
    return (d2, d1) if exchanged else (d1, d2)


READINGS = {  # reading: (d taken as d^2 printed, rho squared, d1 and d2 exchanged)
    "RA": (False, False, False), "RA2": (True, False, False), "RB": (False, True, False),
    "RC": (False, True, True), "RD": (False, False, True)}


def _reading_d(C, reading):
    """(d_1, d_2, rho squared) of a reading in ``READINGS``."""
    dsq, square, exch = READINGS[reading]
    d1, d2 = d12(C, exch)
    return (d1**2, d2**2, square) if dsq else (d1, d2, square)


def fit_normal(R, C, reading="RA"):
    """Eqs 3.13-3.14, (p_yy*, p_zz*) under a reading of the printed d_n and rho_n (``READINGS``)."""
    d1, d2, square = _reading_d(C, reading)
    r1, r2 = rho_n(R, d1), rho_n(R, d2)
    if square:
        r1, r2 = r1**2, r2**2
    pyy = 4 / (3 * R**2) + 6 * (4 + PI) / (35 * PI) - 6 * (4 - PI) / (35 * PI) * r1
    pzz = 4 / (3 * R**2) + 2 * (4 + PI) / (35 * PI) - 2 * (4 - PI) / (35 * PI) * r2
    return pyy, pzz


def _pxy_bracket(r, d, C):
    return 12 + (d - 6) * r - (C["pxy_c2"] * d**2 - d / 2 + 1.5) * r**2


def _gam_bracket(r, d, C):
    return (4 + (C["gam_c1"] * d - 6) * r + (C["gam_c2a"] * d**2 - C["gam_c2b"] * d + 1.5) * r**2
            + (-C["gam_c3a"] * d**3 + C["gam_c3b"] * d**2 - C["gam_c3c"] * d + 0.25) * r**3)


def fit_pxy(R, C, d3=None):
    """Eq 3.15."""
    d = C["d3"] if d3 is None else d3
    r = rho_n(R, d)
    return -(d * r)**-0.5 / (5 * np.sqrt(3 * PI)) * _pxy_bracket(r, d, C)


def fit_gam(R, C, d4=None):
    """Eq 3.16."""
    d = C["d4"] if d4 is None else d4
    r = rho_n(R, d)
    return (d * r)**-1.5 / np.sqrt(3 * PI) * _gam_bracket(r, d, C)


def pxy_inf(d, C):
    """R -> inf limit of eq 3.15 (rho_3 = 1) as a function of d_3."""
    return -d**-0.5 / (5 * np.sqrt(3 * PI)) * _pxy_bracket(1.0, d, C)


def gam_inf(d, C):
    """R -> inf limit of eq 3.16 (rho_4 = 1) as a function of d_4."""
    return d**-1.5 / np.sqrt(3 * PI) * _gam_bracket(1.0, d, C)


LIMITS = np.array([12 / 35, 4 / 35, -32 / (35 * PI), 8 / (35 * PI)])   # R -> inf, printed on p. 230
SERIES = {  # exact small-R series of eqs 3.10-3.11 (derived; checked against the quadrature by Richardson)
    "pyy": {-2: 4 / 3, 0: 6 * (4 + PI) / (35 * PI), 2: 0.0, 4: -1 / (2145 * PI)},
    "pzz": {-2: 4 / 3, 0: 2 * (4 + PI) / (35 * PI), 2: 0.0, 4: -1 / (15015 * PI)},
    "pxy": {-1: -12 / (5 * np.sqrt(3 * PI)), 1: -1 / (5 * np.sqrt(3 * PI)), 3: 285 / 8008 / (5 * np.sqrt(3 * PI))},
    "gam": {-3: 4 / np.sqrt(3 * PI), -1: 1.2 / np.sqrt(3 * PI), 1: 9 / 280 / np.sqrt(3 * PI),
            3: -9 / 8008 / np.sqrt(3 * PI)}}


def _binom_series(alpha, N):
    """Coefficients of (1 + x)^alpha up to x^N (exact rationals)."""
    c = [Fraction(1)]
    for k in range(1, N + 1):
        c.append(c[-1] * (alpha - k + 1) / k)
    return c


def _trunc_mul(a, b, N):
    return [sum(a[i] * b[k - i] for i in range(k + 1) if i < len(a) and k - i < len(b)) for k in range(N + 1)]


def fit_series(kind, C, N=3):
    """Small-R series of eq 3.15 (``pxy``) or 3.16 (``gam``), ``{power of R: coefficient}``.

    With x = R^2/d, rho = x/(1 + x) and d rho = R^2/(1 + x), the fit is a prefactor R^-1 (1 + x)^(1/2) or R^-3
    (1 + x)^(3/2) times a polynomial in rho; expanding in x and putting x = R^2/d gives the coefficients. The
    expansion runs in exact rational arithmetic on the floating-point constants (the coefficients cancel strongly).
    """
    F = {k: Fraction(v) for k, v in C.items()}
    d = F["d3"] if kind == "pxy" else F["d4"]
    rho = _trunc_mul([Fraction(0), Fraction(1)], _binom_series(Fraction(-1), N), N)    # x/(1 + x)
    rpow = [[Fraction(1)] + [Fraction(0)] * N]
    for _ in range(3):
        rpow.append(_trunc_mul(rpow[-1], rho, N))
    if kind == "pxy":
        b = [Fraction(12), d - 6, -(F["pxy_c2"] * d**2 - d / 2 + Fraction(3, 2))]
        pre, lead, alpha = -1 / (5 * np.sqrt(3 * PI)), -1, Fraction(1, 2)
    else:
        b = [Fraction(4), F["gam_c1"] * d - 6, F["gam_c2a"] * d**2 - F["gam_c2b"] * d + Fraction(3, 2),
             -F["gam_c3a"] * d**3 + F["gam_c3b"] * d**2 - F["gam_c3c"] * d + Fraction(1, 4)]
        pre, lead, alpha = 1 / np.sqrt(3 * PI), -3, Fraction(3, 2)
    poly = [sum(bk * rpow[k][j] for k, bk in enumerate(b)) for j in range(N + 1)]
    ser = _trunc_mul(_binom_series(alpha, N), poly, N)
    return {lead + 2 * k: pre * float(ser[k] / d**k) for k in range(N + 1)}


def normal_fit_coefficient(C, reading, which, power):
    """Coefficient of R^power (2 or 4) of eq 3.13 (``yy``) or 3.14 (``zz``) under a reading."""
    d1, d2, square = _reading_d(C, reading)
    a, d = (6 * (4 - PI) / (35 * PI), d1) if which == "yy" else (2 * (4 - PI) / (35 * PI), d2)
    # rho = R^2/d - R^4/d^2 + ...; rho^2 = R^4/d^2 + ...
    if square:
        return {2: 0.0, 4: -a / d**2}[power]
    return {2: -a / d, 4: a / d**2}[power]


def e_of_R(pxy, gam, printed_sign=False):
    """Eq 3.17 read with |p_xy*| (``printed_sign`` keeps the printed form e = 1 - p_xy*/(2 gamma*))."""
    return 1 - 0.5 * (pxy if printed_sign else np.abs(pxy)) / gam


def one_root(f, lo, hi, n_scan=24, xtol=1e-13):
    """The single root of ``f`` on [lo, hi] (raises unless there is exactly one)."""
    r = find_roots(f, lo, hi, n_scan=n_scan, xtol=xtol)
    if len(r["roots"]) != 1 or r["failed"]:
        raise ValueError(f"expected one root on [{lo}, {hi}], found {r['roots']} ({r['message']})")
    return r["roots"][0]


# ------------------------------------------------------------------------------------------- section 3.3
def g0_cs(v):
    """Eq 3.3, Carnahan and Starling as cited."""
    return 1 / (1 - v) + 3 * v / (2 * (1 - v)**2) + v**2 / (2 * (1 - v)**3)


def dg0_cs(v):
    return (1 / (1 - v)**2 + 1.5 * (1 / (1 - v)**2 + 2 * v / (1 - v)**3)
            + 0.5 * (2 * v / (1 - v)**3 + 3 * v**2 / (1 - v)**4))


def g0_one(v):
    return 1.0 + 0.0 * v


def dg0_one(v):
    return 0.0 * v


def ogawa(C, nu, nustar, psi="psi3", g0=g0_cs):
    """Ogawa et al. as restated: gamma_o* R^3 (eqs 3.24-3.26) and R at e = 0 (eq 3.27)."""
    psi1 = nu / (8 * (1 - (nu / nustar)**(1 / 3)))
    p = psi1 * (nu / nustar)**(1 / 3) if psi == "psi3" else psi1
    return 4 * p / (3 * nu**2 * g0(nu)), np.sqrt(C["ogawa_c"] * (nu / nustar)**(2 / 3))


def shen_R0(C, nu, nustar, factor=1.0):
    """Shen as restated, R at e = 0: eq 3.41 (``factor`` 5/4 when (3.38) is balanced against (3.39))."""
    return np.sqrt(factor * (nu / nustar)**(1 / 3) / C["shen_c"])


def chi0(C, v):
    """Eq 3.56."""
    return 1 + C["chi0_c1"] * v + C["chi0_c2"] * v**2


def ce_shear_ratio(C, v, g0=g0_cs):
    """Eq 3.58 with g0 for chi0, over eq 3.60."""
    return ((C["ce_shear"] / 12) * np.sqrt(PI / 3) * (v + C["ce_c"] / 5 * v**2 * g0(v))
            / (12 * v**2 * g0(v) / (5 * np.sqrt(3 * PI))))


# ------------------------------------------------------------------------------------------- section 4
class Closures:
    """Section 4 closures at restitution coefficient ``e`` (units: rho_p, sigma; T per unit mass).

    ``c64`` is the constant 64/(25 pi) of eq 4.21, ``c768`` the 768/(25 pi) of eq 4.28; ``drop768_source`` removes
    the latter from the shear viscosity inside the energy source only.

    ``g0`` and ``dg0`` are the pair-distribution function at contact and its derivative with respect to the solids
    fraction (default: Carnahan and Starling, eq 3.3). The derivative enters the energy flux (eq 4.21) and the isobar
    through ``d_nu2g0``, so a different ``g0`` needs its own ``dg0``: giving one without the other raises ValueError.
    """

    def __init__(self, e, g0=None, dg0=None, c64=64 / (25 * PI), c768=768 / (25 * PI), drop768_source=False):
        if (g0 is None) != (dg0 is None):
            raise ValueError("g0 and dg0 go together: pass both, or neither for Carnahan and Starling")
        if g0 is None:
            g0, dg0 = g0_cs, dg0_cs
        self.e, self.eta = e, (1 + e) / 2
        self.g0, self.dg0, self.c64, self.c768 = g0, dg0, c64, c768
        self.drop768_source = drop768_source

    def F(self, v, c768=None):
        """Eq 4.28."""
        eta, g = self.eta, self.g0(v)
        c = self.c768 if c768 is None else c768
        return ((1 + 1.6 * eta * v * g) * (1 + 1.6 * eta * v * g * (3 * eta - 2)) / (eta * (2 - eta) * g)
                + c * eta * v**2 * g)

    def R(self, v):
        """Eq 4.26."""
        eta = self.eta
        return np.sqrt(1536 / (5 * PI) * eta * (1 - eta) * v**2 * self.g0(v) / self.F(v))

    def tanphi(self, v):
        """Eq 4.27."""
        eta, g = self.eta, self.g0(v)
        return np.sqrt(2.5 * eta * (1 - eta) * g * self.F(v)) / (1 + 4 * eta * v * g)

    def pxy_group(self, v):
        """|p_xy|/(rho_p sigma^2 (du/dy)^2) from eqs 4.24 and 4.26."""
        return self.F(v) * 5 / 96 * np.sqrt(PI / 3) / self.R(v)

    def pyy_group(self, v):
        """p_yy/(rho_p sigma^2 (du/dy)^2) from eqs 4.25 and 4.26."""
        return v * (1 + 4 * self.eta * v * self.g0(v)) / (3 * self.R(v)**2)

    def d_nu2g0(self, v):
        return 2 * v * self.g0(v) + v**2 * self.dg0(v)

    def kT(self, v, T):
        """Coefficient of grad T in eq 4.21."""
        eta, g = self.eta, self.g0(v)
        lam_i = 8 * (25 / 128) * np.sqrt(PI * T) / (eta * (41 - 33 * eta))
        return lam_i / g * ((1 + 2.4 * eta * v * g) * (1 + 2.4 * eta**2 * (4 * eta - 3) * v * g)
                            + self.c64 * (41 - 33 * eta) * (eta * v * g)**2)

    def kv(self, v, T):
        """Coefficient of grad nu in eq 4.21 with eq 4.22."""
        eta, g = self.eta, self.g0(v)
        lam_i = 8 * (25 / 128) * np.sqrt(PI * T) / (eta * (41 - 33 * eta))
        return (lam_i / g * (1 + 2.4 * eta * v * g) * 2.4 * eta * (2 * eta - 1) * (eta - 1)
                * self.d_nu2g0(v) * T / v)

    def mus(self, v, T, source=False):
        """Shear viscosity of simple shear, p_xy = -mu_s du/dy (eq 4.24)."""
        c = 0.0 if (source and self.drop768_source) else None
        return self.F(v, c) * 5 / 96 * np.sqrt(PI * T)

    def gam(self, v, T):
        """Eq 4.23."""
        eta = self.eta
        return 48 / SQPI * eta * (1 - eta) * v**2 * self.g0(v) * T**1.5

    def source(self, v, T, tau):
        """Net production of fluctuation energy at shear stress tau: tau^2/mu_s - gamma."""
        return tau**2 / self.mus(v, T, source=True) - self.gam(v, T)

    def pyy(self, v, T):
        """Eq 4.25 over rho_p."""
        return v * T * (1 + 4 * self.eta * v * self.g0(v))

    def dnu_dT(self, v, T):
        """d nu/dT along p_yy = const."""
        eta = self.eta
        return -(v * (1 + 4 * eta * v * self.g0(v))) / (T * (1 + 4 * eta * self.d_nu2g0(v)))

    def peak18(self, v):
        """Largest Psi/Psi_0 of eq 4.41 at phi = pi/2, a_1 T^(3/2) divided by sigma."""
        eta, g = self.eta, self.g0(v)
        a1t = -(5 / 48) * (1 + 1.6 * eta * (3 * eta - 2) * v * g) / (eta * (2 - eta) * v * g)
        return 1 + 0.5 * (1 - a1t) * np.sqrt(3 * PI) / 2 * self.R(v)


def identity_gaps(cl, v, rhoT=0.7, mu=1.3, divu=0.37, lam=0.9, Tn=0.45):
    """Relative gaps of the section 4 sums at solids fraction ``v``: (4.17) - (4.14) - (4.15) (isotropic and S parts),
    (4.21) - (4.19) - (4.20) (grad T and grad n parts), (4.27) against (4.24)/(4.25) with (4.26), and (4.26) against
    (3.1) with (4.23)-(4.24). Arbitrary positive values stand for rho T, mu, div u, lambda and T/n."""
    eta, g = cl.eta, cl.g0(v)
    A = 1 + 1.6 * eta * (3 * eta - 2) * v * g
    mub = 256 * mu * v**2 * g / (5 * PI)
    iso14, s14 = rhoT, -2 * mu / (eta * (2 - eta) * g) * A
    iso15 = 4 * rhoT * eta * v * g - 256 / (5 * PI) * eta * mu * v**2 * g * divu
    s15 = -16 * mu * v / (5 * (2 - eta)) * A - 256 / (5 * PI) * eta * mu * v**2 * g * 1.2
    iso17 = rhoT * (1 + 4 * eta * v * g) - eta * mub * divu
    s17 = -(2 * mu / (eta * (2 - eta) * g) * (1 + 1.6 * eta * v * g) * A + 1.2 * mub * eta)
    lam_i = 8 * lam / (eta * (41 - 33 * eta))
    B = 1 + 2.4 * eta**2 * (4 * eta - 3) * v * g
    Dn = 2.4 * eta * (2 * eta - 1) * (eta - 1) * cl.d_nu2g0(v) * Tn
    t19, n19 = lam_i / g * B, lam_i / g * Dn
    t20 = 12 * eta * lam_i * v / 5 * (B + 16 / (15 * PI) * (41 - 33 * eta) * eta * v * g)
    n20 = 12 * eta * lam_i * v / 5 * Dn
    t21 = lam_i / g * ((1 + 2.4 * eta * v * g) * B + cl.c64 * (41 - 33 * eta) * (eta * v * g)**2)
    n21 = lam_i / g * (1 + 2.4 * eta * v * g) * Dn
    tan_q = cl.pxy_group(v) / cl.pyy_group(v)
    # (3.1): F (5/96) (pi T)^(1/2) (du/dy)^2 = gamma, with sigma = rho_p = 1 and R^2 = (du/dy)^2/(3 T)
    T = 1.0
    dudy = np.sqrt(3 * T) * cl.R(v)
    bal = cl.F(v) * 5 / 96 * np.sqrt(PI * T) * dudy**2 / cl.gam(v, T)
    gaps = [iso17 / (iso14 + iso15) - 1, s17 / (s14 + s15) - 1, t21 / (t19 + t20) - 1,
            (n21 / (n19 + n20) - 1) if np.all(n19 + n20 != 0) else n21 - (n19 + n20),
            tan_q / cl.tanphi(v) - 1, bal - 1]
    return np.max(np.abs(np.array(gaps, dtype=float)), axis=0)


def complex_step(f, x, h=1e-20):
    """df/dx by the complex step."""
    return np.imag(f(x + 1j * h)) / h


# ------------------------------------------------------------------------------------------- CHOSEN Couette problem
class Couette:
    """Steady plane Couette flow between walls at y = 0 and y = H with the section 4 closures (CHOSEN problem).

    Units: sigma for length, the uniform normal stress P = p_yy for stress, P/rho_p for T. The shear stress tau is
    tan phi_D at the homogeneous state (nu_h, T_h), so that state solves the problem with adiabatic walls.
    """

    def __init__(self, cl, nu_h=0.5, H=10.0):
        self.cl, self.nu_h, self.H = cl, nu_h, H
        self.Th = 1 / cl.pyy(nu_h, 1.0)
        self.tau = cl.tanphi(nu_h)

    def nu_of_T(self, T):
        """nu on the isobar p_yy = 1, by Newton from nu_h."""
        T = np.asarray(T, dtype=float)
        v = np.full_like(T, self.nu_h)
        for _ in range(60):
            dv = (self.cl.pyy(v, T) - 1) / (T * (1 + 4 * self.cl.eta * self.cl.d_nu2g0(v)))
            v = v - dv
            if np.max(np.abs(dv)) < 1e-16:
                break
        return v

    def linear(self, h=1e-20):
        """S' = dS/dT along the isobar, k_eff, d nu/dT, mu_s and d mu_s/dT at the homogeneous state."""
        cl, v, T = self.cl, self.nu_h, self.Th
        dvdT = cl.dnu_dT(v, T)
        Sp = (complex_step(lambda x: cl.source(v, x, self.tau), T, h)
              + complex_step(lambda x: cl.source(x, T, self.tau), v, h) * dvdT)
        keff = cl.kT(v, T) + cl.kv(v, T) * dvdT
        dmus = complex_step(lambda x: cl.mus(v, x), T, h) + complex_step(lambda x: cl.mus(x, T), v, h) * dvdT
        return dict(Sp=Sp, keff=keff, dvdT=dvdT, mus=cl.mus(v, T), dmus=dmus)

    def linear_solution(self, theta, cosh=False):
        """Linearised closed form for walls at T = theta T_h: T(H/2), mean nu, U and q(0).
        ``cosh`` takes the profile of S' < 0 (cosh in place of cos)."""
        L = self.linear()
        H, dT = self.H, (theta - 1) * self.Th
        ell = np.sqrt(L["keff"] / abs(L["Sp"]))
        a = H / (2 * ell)
        tn, cs = (np.tanh(a), np.cosh(a)) if cosh else (np.tan(a), np.cos(a))
        q0 = -L["keff"] * dT * (tn / ell) * (-1 if cosh else 1)
        return dict(Tc=self.Th + dT / cs, nubar=self.nu_h + L["dvdT"] * dT * tn / a,
                    U=H * self.tau / L["mus"] - self.tau / L["mus"]**2 * L["dmus"] * dT * 2 * ell * tn,
                    q0=q0, ell=ell)

    def solve_bvp(self, theta, tol=1e-10):
        """Second route: scipy solve_bvp on (T, q), walls at T = theta T_h."""
        cl, Tw = self.cl, theta * self.Th

        def fun(y, Y):
            T, q = Y
            v = self.nu_of_T(T)
            return np.vstack((-q / (cl.kT(v, T) + cl.kv(v, T) * cl.dnu_dT(v, T)), cl.source(v, T, self.tau)))

        def bc(Ya, Yb):
            return np.array([Ya[0] - Tw, Yb[0] - Tw])

        y = np.linspace(0, self.H, 401)
        sol = solve_bvp(fun, bc, y, np.vstack((np.full_like(y, Tw), np.zeros_like(y))), tol=tol,
                        max_nodes=200000, bc_tol=1e-12)
        if not sol.success:
            raise RuntimeError(f"solve_bvp: {sol.message}")
        nub = quad(lambda s: self.nu_of_T(sol.sol(s)[0]), 0, self.H, epsabs=1e-14, epsrel=1e-13, limit=200)[0]
        U = quad(lambda s: self.tau / cl.mus(self.nu_of_T(sol.sol(s)[0]), sol.sol(s)[0]), 0, self.H,
                 epsabs=1e-14, epsrel=1e-13, limit=200)[0]
        Tc = float(sol.sol(self.H / 2)[0])
        return dict(Tc=Tc, nuc=float(self.nu_of_T(Tc)), nubar=nub / self.H, U=U, q0=float(sol.sol(0.0)[1]))


class CouetteFV:
    """The Couette problem as one pymrm Newton system: unknowns (T/T_h, nu) per cell, layout (n, 2).

    Row 0 of each cell is the energy balance dq/dy = tau^2/mu_s - gamma with q = -k_T dT/dy - k_nu dnu/dy, row 1 the
    isobar p_yy = 1 (algebraic). Face conductivities: the cell values interpolated to the faces by
    interp_cntr_to_stagg, at the walls the wall state.

    Parameters
    ----------
    prob : Couette
    n : int
        Cells on the uniform grid of [0, H].
    theta : float
        Wall temperature over T_h (Dirichlet), ignored when ``wall_flux`` is given.
    wall_flux : float or None
        Energy flux into the layer through each wall (the tacit adiabatic walls are 0).
    src_h, drop_kv : float, bool
        Defects of this route only: the source times (1 + src_h h/H), and k_nu = 0.
    """

    def __init__(self, prob, n, theta=0.9, wall_flux=None, src_h=0.0, drop_kv=False):
        self.p, self.n, self.theta = prob, n, theta
        self.wall_flux, self.src_h, self.drop_kv = wall_flux, src_h, drop_kv
        self.x_f = np.linspace(0.0, prob.H, n + 1)
        self.x_c = 0.5 * (self.x_f[:-1] + self.x_f[1:])
        self.h = prob.H / n
        cl, Th = prob.cl, prob.Th
        self.Tw = theta * Th
        self.nuw = float(prob.nu_of_T(np.array([self.Tw]))[0])
        if wall_flux is None:
            # y = 0 and y = H: T = theta T_h and nu = nu_w for both fields (Dirichlet; a = 0, so the outward
            # normal does not enter)
            d = np.array([theta, self.nuw])
            bc = ({"a": 0.0, "b": 1.0, "d": d}, {"a": 0.0, "b": 1.0, "d": d})
        else:
            # zero gradient of both fields at both walls (a = 1, b = 0, d = 0); the wall flux is then set on the
            # two end faces directly
            bc = ({"a": 1.0, "b": 0.0, "d": 0.0}, {"a": 1.0, "b": 0.0, "d": 0.0})
        shape = (n, 2)
        self.grad, gbc = construct_grad(shape, self.x_f, self.x_c, bc, axis=0)
        self.gbc = gbc.toarray().ravel()
        self.div = construct_div((n, 1), self.x_f, nu=0, axis=0)     # nu = 0: Cartesian slab
        self.numjac = NumJac(shape, axes_diagonals=[0])               # the fluxes couple neighbouring cells
        self.kw = (cl.kT(self.nuw, self.Tw), 0.0 if drop_kv else cl.kv(self.nuw, self.Tw))

    def face_flux(self, x):
        cl, Th = self.p.cl, self.p.Th
        T, v = x[:, 0] * Th, x[:, 1]
        g = (self.grad @ x.reshape(-1) + self.gbc).reshape(self.n + 1, 2)
        kc = np.column_stack((cl.kT(v, T), 0.0 * v if self.drop_kv else cl.kv(v, T)))
        kf = interp_cntr_to_stagg(kc, self.x_f, self.x_c)
        kf[0], kf[-1] = self.kw, self.kw
        q = -(kf[:, 0] * Th * g[:, 0] + kf[:, 1] * g[:, 1])
        if self.wall_flux is not None:
            q[0], q[-1] = self.wall_flux, -self.wall_flux
        return q

    def cell_source(self, x, tau=None):
        T, v = x[:, 0] * self.p.Th, x[:, 1]
        tau = self.p.tau if tau is None else tau
        return self.p.cl.source(v, T, tau) * (1 + self.src_h * self.h / self.p.H)

    def _res(self, x):
        r0 = self.div @ self.face_flux(x) - self.cell_source(x)
        r1 = self.p.cl.pyy(x[:, 1], x[:, 0] * self.p.Th) - 1.0
        return np.column_stack((r0, r1))

    def solve(self, x0=None, tol=1e-11):
        """Newton from T = T_w, nu = nu_w (or ``x0``); raises unless newton reports success."""
        if x0 is None:
            x0 = np.column_stack((np.full(self.n, self.Tw / self.p.Th), np.full(self.n, self.nuw)))
        r = newton(lambda x: self.numjac(self._res, x), x0, tol=tol, stagnation=True)
        if not r.success:
            raise RuntimeError(f"newton: {r.message}")
        self.x, self.nit = r.x.reshape(self.n, 2), int(r.nit)
        return self

    def results(self, tau_sum=None):
        """Mean nu, U, T(H/2), q(0) and the round-off companion |sum h S - (q_N - q_0)| / max|q|."""
        p, x, h = self.p, self.x, self.h
        T, v = x[:, 0] * p.Th, x[:, 1]
        q = self.face_flux(x)
        k = self.n // 2
        Tc = 0.5 * (T[k - 1] + T[k]) if self.n % 2 == 0 else T[k]
        comp = abs(np.sum(h * self.cell_source(x, tau_sum)) - (q[-1] - q[0])) / np.max(np.abs(q))
        return dict(nubar=float(np.sum(h * v) / p.H), U=float(np.sum(h * p.tau / p.cl.mus(v, T))), Tc=float(Tc),
                    q0=float(q[0]), companion=float(comp), maxdev=float(np.max(np.abs(T / p.Th - 1))),
                    nit=self.nit)

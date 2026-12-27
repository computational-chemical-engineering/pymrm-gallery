"""Packed-bed heat transfer after Dixon and Cresswell (1979): models, relations and studies of page A3.11.

Temperatures are ``(T - T_o)/(T_w - T_o)``, lengths are divided by the tube radius (``x = z/R``,
``y = r/R``). Peclet numbers without a remark are based on ``R`` (primed in the paper).

- ``TwoPhaseBed``: the full bed (Eqs. 1-11) on pymrm operators, layout ``(n_x, n_y, 2)``, one linear solve.
- ``SpectralBed``: the same equations by collocation in ``y**2`` with exact exponentials in ``x``; with one
  collocation point it is the paper's collocated bed (Eqs. A10, A11).
- ``relations``, ``perturbation``, ``groups``: the printed formulas and correlations.
- ``fit_profile``, ``deep_parameters``: the page's definition of the apparent parameters.
- ``run(cfg, names, data)``: the studies behind the claims, as functions of one configuration, so that a
  break row is the same call with a defect in the configuration.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, least_squares, minimize_scalar
from scipy.sparse import csc_array, eye_array, kron
from scipy.sparse.linalg import spsolve
from scipy.special import j0, j1, jn_zeros, jv

from pymrm import (compute_boundary_values, construct_coefficient_matrix, construct_convflux_upwind,
                   construct_div, construct_grad)
from pymrm.checks import find_roots, observed_orders

INF = np.inf
R_TUBE = 35.4   # mm, d_t = 70.8 mm (Fig. 5)
PR = 0.72       # air (p. 668)
J0_1 = float(jn_zeros(0, 1)[0])
J0Z, J1Z = jn_zeros(0, 60), jn_zeros(1, 60)

# Case (1) of the Appendix, every group as printed on p. 675 (Bi_s infinite)
CASE1 = dict(PeRF=34.9, PeAF=8.18, Bif=3.97, Bis=INF, NS=21.94, NF=102.1, K=1.0)

# Printed solutions of p. 675 as (amplitudes, exponents): T1 and t1, minus their value far downstream
PRINTED = {
    1: {"T+": ((0.033, -0.894), (-6.2, -0.8)), "T-": ((0.148, -0.0085), (4.1, 11.1)),
        "t+": ((-0.088, -0.662), (-6.2, -0.8)), "t-": ((0.259, 0.002), (4.1, 11.1))},
    2: {"T+": ((0.062, -0.64), (-7.7, -2.7)), "T-": ((0.416, 0.0036), (2.9, 15.6)),
        "t+": ((-0.002, -0.505), (-7.7, -2.7)), "t-": ((0.487, 0.0003), (2.9, 15.6))},
}
PRINTED_POLY = {1: (("0.12", 0), ("6.70", 1), ("29.94", 2), ("26.82", 3)), 2: (("0.13", 0), ("16.31", 1))}
PRINTED_LINE = {1: (0.88, 0.77), 2: (0.69, 1.95)}   # perturbation solutions 1 - A exp(-r x)
DEPTHS = (1.0, 8 / 3, 5.0)       # x = z/R; 8/3 is 10 d_p at d_t/d_p = 7.5
WEIGHTS = ("area", "equal 0-1", "equal 0-0.9")


# ----------------------------------------------------------------------------------------------------
# Correlations and printed relations
# ----------------------------------------------------------------------------------------------------
def zehner_schluender(kp, eps, c_shape=1.25):
    """Eq. 25: k_rs/k_g from k_p/k_g and the voidage (spheres: ``c_shape = 1.25``)."""
    b = c_shape * ((1 - eps) / eps) ** (10 / 9)
    a = 1 - b / kp
    return np.sqrt(1 - eps) * 2 / a * ((1 - 1 / kp) * b / a**2 * np.log(kp / b) - (b + 1) / 2 - (b - 1) / a)


@lru_cache(maxsize=None)
def particle_conductivity(krs, eps):
    """k_p/k_g that returns ``krs`` in Eq. 25."""
    return brentq(lambda lk: zehner_schluender(np.exp(lk), eps) - krs, np.log(3.0), np.log(1e7), xtol=1e-14)


def groups(Re, krs, dtdp, eps=0.4, fw="31", rf="26", nufs="30", nufs_factor=1.0, Bis=INF):
    """Dimensionless groups of the two-phase bed from the paper's correlations, for air (``PR`` = 0.72).

    Parameters
    ----------
    Re, krs, dtdp : float
        Reynolds number on d_p, k_rs/k_g and d_t/d_p.
    eps : float
        Voidage.
    fw : {"31", "32"}
        Equation for Nu_fw ("32" with a wall voidage of 0.5).
    rf : {"26", "10"}
        Eq. 26 with Pe_RF(infinity) = 10, or the constant 10.
    nufs : {"30", "wakao"} or float
        Eq. 30, 2 + 1.1 Pr^(1/3) Re^0.6, or a constant.
    nufs_factor : float
        Multiplies Nu_fs.
    Bis : float or {"34", "Bif"}
        Solid/wall Biot number; "34" is 2.12 R/d_p.
    """
    rp, h, third = Re * PR, dtdp / 2, PR ** (1 / 3)
    pe_rf = 10.0 if rf == "10" else 1 / (0.1 + (2 / 3) * eps / rp)
    pe_af = 1 / (0.73 * eps / rp + 0.5 / (1 + 9.7 * eps / rp))
    if fw == "31":
        nu_fw = third * (0.6 * Re**0.5 if Re < 40 else 0.2 * Re**0.8)
    else:
        nu_fw = third * 0.06 / 0.5**2 * Re**0.75
    if nufs == "30":
        nu_fs = 0.255 / eps * third * Re ** (2 / 3)
    elif nufs == "wakao":
        nu_fs = 2 + 1.1 * third * Re**0.6
    else:
        nu_fs = float(nufs)
    kp = np.exp(particle_conductivity(krs, eps))
    ns = 1.5 * (1 - eps) * dtdp**2 / (krs * (1 / (nufs_factor * nu_fs) + 0.1 / kp))
    bif = h * nu_fw * pe_rf / rp
    bis = {"34": 2.12 * h, "Bif": bif}.get(Bis, Bis)
    return dict(PeRF=h * pe_rf, PeAF=h * pe_af, Bif=bif, Bis=bis, NS=ns, NF=ns * krs * pe_rf / rp, K=1.0)


def case2(n_s=10.16 - 8.0, bif=None):
    """Case (2), Re = 1: groups from Eqs. 26, 28 and 31; N_S from the printed D coefficient N_S + 8 = 10.16."""
    g = groups(1.0, 18.0, 7.5)
    g.update(NS=n_s, NF=n_s * 18.0 * (g["PeRF"] / 3.75) / PR)
    if bif is not None:
        g["Bif"] = bif
    return g


def biot_fraction(bi):
    """Bi/(Bi + 4), 1 for an infinite Biot number."""
    return 1.0 if np.isinf(bi) else bi / (bi + 4)


def relations(g, use_bis=True):
    """Eqs. 22 to 24 (= A28, A31, A33), based on R: returns Pe'_R, Pe'_A, Bi."""
    al = biot_fraction(g["Bis"]) if use_bis else 1.0
    pe_a = 1 / (1 / g["PeAF"] + (g["K"] / 8) * g["NS"] * g["NF"] / (8 * g["PeRF"] * (g["NS"] / 8 + al) ** 2))
    pe_r = g["PeRF"] / (1 + (g["NF"] / 8) * al / ((g["NS"] / 8 + al) * biot_fraction(g["Bif"])))
    return pe_r, pe_a, g["Bif"]


def parallel_sum(g):
    """Eq. 44 based on R: the two phases conduct in parallel."""
    return g["PeRF"] / (1 + g["NF"] / g["NS"])


def perturbation(g, reading="derived"):
    """Amplitude and rate of 1 - A exp(-r x), Eqs. A16 to A19.

    ``reading`` says where Pe'_AF replaces the hatted number of Eq. A16: "derived" (nowhere), "beta",
    "both" or "exponent".
    """
    pe_r, pe_a, bi = relations(g)
    gam = 8 * biot_fraction(bi) / pe_r
    pb = g["PeAF"] if reading in ("beta", "both") else pe_a
    px = g["PeAF"] if reading in ("exponent", "both") else pe_a
    b = np.sqrt(1 + 4 * gam / pb)
    return (1 + b) / (2 * b), px * (b - 1) / 2


def perturbation_from_print(d4, d2, d1, d0, reading="derived"):
    """Amplitude and rate of ``perturbation`` from the four coefficients of Eq. A36 alone (K = 1, Bi_s infinite).

    gamma is d0/d1, and the axial term of Eq. 23 follows from N_S + 8 = d1 and from d2.
    """
    fluid = (d0 - 8 * (d2 - d1 * d4)) / (d1 - 8)          # 8 Bi_f/((Bi_f + 4) Pe'_RF)
    pe_a = 1 / (d4 + (d1 - 8) * (d2 - d1 * d4 - fluid) / d1**2)
    b = np.sqrt(1 + 4 * (d0 / d1) * (d4 if reading == "beta" else 1 / pe_a))
    return (1 + b) / (2 * b), pe_a * (b - 1) / 2


def polynomial(g):
    """Coefficients of D^4, D^2, D and 1 in Eq. A36 (that of D^3 is -K); Bi_s infinite."""
    f = 8 * biot_fraction(g["Bif"])
    return np.array([g["K"] / g["PeAF"], -((g["NS"] + 8) / g["PeAF"] + g["K"] / g["PeRF"] * (g["NF"] + f)),
                     g["NS"] + 8, 8 / g["PeRF"] * ((g["NS"] + 8) * f / 8 + g["NF"])])


# ----------------------------------------------------------------------------------------------------
# One-phase bed
# ----------------------------------------------------------------------------------------------------
def eigenvalues(bi, n=40):
    """First ``n`` roots of lambda J1(lambda) = Bi J0(lambda) (Eq. 50)."""
    if np.isinf(bi):
        return J0Z[:n].copy()
    lo = np.r_[0.0, J1Z[:n - 1]]
    hi = J0Z[:n].copy()
    a, b = lo.copy(), hi.copy()
    for _ in range(60):                       # bisection on brackets that hold exactly one root each
        m = 0.5 * (a + b)
        neg = np.where((m * j1(m) - bi * j0(m)) * np.where(np.arange(n) % 2 == 0, 1, -1) < 0, True, False)
        a, b = np.where(neg, m, a), np.where(neg, b, m)
    return 0.5 * (a + b)


def one_phase(pe_r, pe_a, bi, x, y, n=40, slope=False):
    """Exact one-phase bed (Eqs. A21 to A25) for x > 0; with ``slope`` also the derivative in y."""
    lam = eigenvalues(bi, n)
    be = np.sqrt(1 + 4 * lam**2 / (pe_a * pe_r))
    c = 2 * bi / ((bi**2 + lam**2) * j0(lam)) * (1 + be) / (2 * be) * np.exp(pe_a * (1 - be) * x / 2)
    arg = np.outer(np.atleast_1d(y), lam)
    val = 1 - j0(arg) @ c
    return (val, j1(arg) @ (c * lam)) if slope else val


def one_point(pe_r, pe_a, bi, x, y, k=32.0, slope=False):
    """One-point collocation solution of the one-phase bed (Eq. A26, beta' of A27 with ``k = 32``)."""
    b = np.sqrt(1 + k * bi / (bi + 4) / (pe_a * pe_r))
    e = (1 + b) / b * np.exp(pe_a * x * (1 - b) / 2) / (bi + 4)
    y = np.atleast_1d(y)
    val = 1 + (bi * (y**2 - 1) - 2) * e
    return (val, 2 * bi * y * e) if slope else val


def decay_rate(pe_r, pe_a, bi):
    """Slowest decay rate mu of the one-phase bed: mu + mu^2/Pe'_A = lambda_1^2/Pe'_R."""
    lam = eigenvalues(bi, 1)[0]
    return pe_a / 2 * (np.sqrt(1 + 4 * lam**2 / (pe_a * pe_r)) - 1)


def one_point_loss(bi, y2=0.5):
    """Radial loss of a phase, 4/(2/Bi + 1 - y2), for one collocation point at ``y2 = y1**2``."""
    return 4 / ((0.0 if np.isinf(bi) else 2 / bi) + 1 - y2)


def villadsen_point(bi):
    """The point of Villadsen and Michelsen (p. 675), y1^2 = (Bi + 6)/(3 (Bi + 4))."""
    return 1 / 3 if np.isinf(bi) else (bi + 6) / (3 * (bi + 4))


def loss_ratio(bi, y2=0.5):
    """Radial loss of one-point collocation (8 Bi/(Bi + 4) at the paper's ``y2 = 1/2``) over the exact lambda_1^2."""
    return one_point_loss(bi, y2) / eigenvalues(bi, 1)[0] ** 2


def one_point_radial(g, y2=0.5, y2_solid=None):
    """Pe'_R from one collocation point at any ``y2``; ``y2 = 1/2`` is Eq. 24.

    ``y2_solid`` puts the solid's point elsewhere (a defect for the break table: both phases share one point).
    """
    lf, ls = one_point_loss(g["Bif"], y2), one_point_loss(g["Bis"], y2 if y2_solid is None else y2_solid)
    return g["PeRF"] / (1 + g["NF"] * ls / ((g["NS"] + ls) * lf))


# ----------------------------------------------------------------------------------------------------
# The two-phase bed on pymrm
# ----------------------------------------------------------------------------------------------------
def stretched(length, n, ratio):
    """Faces of ``n`` cells on [0, length], widths growing geometrically by about ``ratio`` in all."""
    s = np.linspace(0, 1, n + 1)
    return length * np.expm1(np.log(ratio) * s) / np.expm1(np.log(ratio))


class TwoPhaseBed:
    """Steady fluid (field 0) and solid (field 1) temperature of the wall-heated bed, Eqs. A1 to A7.

    Parameters
    ----------
    g : dict
        Groups ``PeRF, PeAF, Bif, Bis, NS, NF, K`` (see ``groups``).
    m : int
        Grid multiplier; ``m = 1`` is 42 x 15 cells.
    x_out : float
        Outlet position; the inlet is at -4 and the wall temperature steps at the face x = 0. Do not read closer than
        about one tube radius to the outlet, and not beyond it: ``profile`` extrapolates without a warning.
    nu : int
        Geometry of the radial divergence: 1 is a cylinder.
    central : bool
        Add ``v (x_f - x_c) dT/dx`` to the upwind flux, which makes it second order.
    coupled : bool
        False removes the solid from the fluid balance (a defect for the break table).
    """

    def __init__(self, g, m=4, x_out=8.0, nu=1, central=True, coupled=True):
        self.g, self.m = g, m
        n_y, n_up = 15 * m, 12 * m
        n_down = int(30 * m * max(1.0, np.log(x_out) / np.log(8.0)))
        y_f = 1 - stretched(1.0, n_y, 6.0)[::-1]
        y_f[0], y_f[-1] = 0.0, 1.0
        x_f = np.concatenate([-stretched(4.0, n_up, 20.0)[::-1][:-1], [0.0], stretched(x_out, n_down, 20.0)[1:]])
        self.x_f, self.y_f = x_f, y_f
        self.x_c, self.y_c = 0.5 * (x_f[1:] + x_f[:-1]), 0.5 * (y_f[1:] + y_f[:-1])
        self.area = np.diff(y_f**2)            # exact ring areas, sum 1
        self.shape = (self.x_c.size, n_y, 2)
        self._build(nu, central, coupled)

    def _build(self, nu, central, coupled):
        g, sh = self.g, self.shape
        x_f, x_c, y_f, y_c = self.x_f, self.x_c, self.y_f, self.y_c
        step = (x_c > 0).astype(float)[:, None, None]
        a, b = np.ones((1, 1, 2)), np.array([g["Bif"], g["Bis"]], float).reshape(1, 1, 2)
        if np.isinf(g["Bis"]):
            a[..., 1], b[..., 1] = 0.0, 1.0     # solid at the wall temperature: t = H(x)
        # y = 0: dT/dy = dt/dy = 0.  y = 1: dT/dy + Bif T = Bif H(x), dt/dy + Bis t = Bis H(x)
        self.bc_y = ({"a": 1, "b": 0, "d": 0}, {"a": a, "b": b, "d": b * step})
        # inlet x = -4: T = t = 0.  outlet: dT/dx = dt/dx = 0
        bc_x = ({"a": 0, "b": 1, "d": 0}, {"a": 1, "b": 0, "d": 0})

        def per_field(p, q):
            return np.array([p, q], float).reshape(1, 1, 2)

        k_y, k_x, v = per_field(1 / g["PeRF"], 1.0), per_field(1 / g["PeAF"], g["K"]), per_field(1.0, 0.0)
        grad_y, grad_y_bc = construct_grad(sh, y_f, y_c, self.bc_y, axis=1)
        grad_x, grad_x_bc = construct_grad(sh, x_f, x_c, bc_x, axis=0)
        div_y = construct_div(sh, y_f, nu=nu, axis=1)      # nu = 1: cylinder
        div_x = construct_div(sh, x_f, nu=0, axis=0)       # nu = 0: Cartesian
        conv, conv_bc = construct_convflux_upwind(sh, x_f, x_c, bc_x, v=v, axis=0)
        # upwind face value + (x_f - x_c) dT/dx = linear interpolation at the inner faces (v > 0)
        shift = np.zeros(sh[0] + 1)
        shift[1:-1] = x_f[1:-1] - x_c[:-1]
        cond_x = np.broadcast_to(k_x, (sh[0] + 1, sh[1], 2)) - (v * shift[:, None, None] if central else 0.0)
        cond_y = np.broadcast_to(k_y, (sh[0], sh[1] + 1, 2)).copy()
        cond_x = construct_coefficient_matrix(cond_x, shape=(sh[0] + 1, sh[1], 2))
        cond_y = construct_coefficient_matrix(cond_y, shape=(sh[0], sh[1] + 1, 2))
        exchange = np.array([[g["NF"], -g["NF"]], [-g["NS"], g["NS"]]])
        exchange[0] *= (1 / g["PeRF"]) if coupled else 0.0
        self.matrix = (div_y @ (-cond_y @ grad_y) + div_x @ (-cond_x @ grad_x + conv)
                       + kron(eye_array(sh[0] * sh[1], format="csc"), csc_array(exchange), format="csc"))
        self.rhs = -(div_y @ (-cond_y @ grad_y_bc) + div_x @ (-cond_x @ grad_x_bc + conv_bc)).toarray().ravel()

    def solve(self, permc_spec=None, dtype=float):
        """One direct solve; another elimination order or precision gives the round-off companion."""
        a = csc_array(self.matrix).astype(dtype)
        self.c = np.asarray(spsolve(a, self.rhs.astype(dtype), permc_spec=permc_spec)).reshape(self.shape)
        return self

    def profile(self, x, phase=0):
        """Cell values over y at depth x (cubic spline along x on the cells with x > 0)."""
        k = self.x_c > 0
        return CubicSpline(self.x_c[k], self.c[k, :, phase], axis=0)(x)

    def at(self, x, y, phase=0):
        """Value at one point; centre line and wall are face values under the wall conditions."""
        inner, _, wall, _ = compute_boundary_values(self.c, self.y_f, self.y_c, self.bc_y, axis=1)
        k = self.x_c > 0
        ends = [CubicSpline(self.x_c[k], np.asarray(q).reshape(self.shape[0], 2)[k, phase])(x)
                for q in (inner, wall)]
        return float(CubicSpline(np.r_[0.0, self.y_c, 1.0], np.r_[ends[0], self.profile(x, phase), ends[1]])(y))


# ----------------------------------------------------------------------------------------------------
# The two-phase bed by collocation in y**2, exact in x
# ----------------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def collocation(n, points="gauss"):
    """Points and operators for n points in u = y^2 plus the wall.

    ``points`` is "gauss" (zeros of the Legendre polynomial P_n(2u - 1); n = 1 is the paper's point) or
    "lobatto" (Chebyshev extrema, which include the centre line). Returns ``u`` (wall last), the Gauss
    weights for the mean over the section, the Laplacian on the n points and the slope d/dy at the wall,
    both acting on the n + 1 values.
    """
    z, w = np.polynomial.legendre.leggauss(n)
    u = np.r_[0.5 * (z + 1), 1.0] if points == "gauss" else 0.5 * (1 - np.cos(np.pi * np.arange(n + 1) / n))
    diff = u[:, None] - u[None, :] + np.eye(n + 1)
    c = diff.prod(1)
    d = c[:, None] / (c[None, :] * diff)
    np.fill_diagonal(d, 0.0)
    np.fill_diagonal(d, (1 / diff - np.eye(n + 1)).sum(1))
    d2 = d @ d
    return u, w / 2, 4 * (u[:n, None] * d2[:n] + d[:n]), 2 * d[n]


class SpectralBed:
    """Eqs. A1 to A7 on an infinite bed: collocation in y**2, exact exponentials in x.

    ``n = 1`` is the paper's collocated pair, Eqs. A10 and A11.
    """

    def __init__(self, g, n=24, amplitudes=True, points="gauss"):
        self.g, self.n = g, n
        self.u, self.w, lap, slope = collocation(n, points)
        ops, self.wall = [], []
        for bi in (g["Bif"], g["Bis"]):
            row = np.zeros(n) if np.isinf(bi) else -slope[:n] / (slope[n] + bi)   # wall value of a decaying part
            self.wall.append(row)
            ops.append(lap[:, :n] + np.outer(lap[:, n], row))
        eye, zero = np.eye(n), np.zeros((n, n))
        a0 = np.block([[(ops[0] - g["NF"] * eye) / g["PeRF"], g["NF"] / g["PeRF"] * eye],
                       [g["NS"] * eye, ops[1] - g["NS"] * eye]])
        inv2 = np.r_[np.full(n, g["PeAF"]), np.full(n, 1 / g["K"])][:, None]
        a1 = np.block([[-eye, zero], [zero, zero]])
        comp = np.block([[np.zeros((2 * n, 2 * n)), np.eye(2 * n)], [-inv2 * a0, -inv2 * a1]])
        mu, vec = np.linalg.eig(comp)
        if np.abs(mu.imag).max() > 1e-6 * np.abs(mu).max():
            raise ValueError("complex decay rates")
        mu, vec = mu.real, vec[: 2 * n].real
        down, up = np.flatnonzero(mu < 0), np.flatnonzero(mu > 0)
        down, up = down[np.argsort(-mu[down])], up[np.argsort(mu[up])]
        self.mu_down, self.v_down = mu[down], vec[:, down]
        self.mu_up, self.v_up = mu[up], vec[:, up]
        if amplitudes:                              # T, t and their slopes are continuous at x = 0
            lhs = np.block([[self.v_down, -self.v_up],
                            [self.v_down * self.mu_down, -self.v_up * self.mu_up]])
            s = np.linalg.norm(lhs, axis=0)
            q = np.linalg.solve(lhs / s, np.r_[-np.ones(2 * n), np.zeros(2 * n)]) / s
            self.v_down, self.v_up = self.v_down * q[: down.size], self.v_up * q[down.size:]

    def values(self, x, phase=0):
        """Values at the n points and the wall for a depth x > 0."""
        dev = self.v_down[phase * self.n:(phase + 1) * self.n] @ np.exp(self.mu_down * x)
        return 1 + np.r_[dev, self.wall[phase] @ dev]

    def interpolate(self, values, y):
        """Polynomial in y**2 through the values at the n points and the wall."""
        z = np.atleast_1d(y) ** 2
        diff = self.u[:, None] - self.u[None, :] + np.eye(self.n + 1)
        bw = 1 / diff.prod(1)
        d = z[:, None] - self.u[None, :]
        hit = np.abs(d) < 1e-15
        k = bw / np.where(hit, 1.0, d)
        out = k @ values / k.sum(1)
        rows, cols = np.nonzero(hit)
        out[rows] = values[cols]
        return out

    def at(self, x, y, phase=0):
        return self.interpolate(self.values(x, phase), y)

    def branch(self, phase, side):
        """Exponential sum (amplitudes, exponents) of point 1, relative to its value far away."""
        v, mu = (self.v_down, self.mu_down) if side == "+" else (self.v_up, self.mu_up)
        return v[phase * self.n], mu


@lru_cache(maxsize=None)
def _deep_mode(key, n, points):
    b = SpectralBed(dict(key), n, amplitudes=False, points=points)
    shape = b.v_down[:n, 0]
    values = np.r_[shape, b.wall[0] @ shape]
    y = np.sqrt(collocation(24)[0][:-1])
    centre = b.interpolate(values, 0.0)[0]
    return -b.mu_down[0], b.interpolate(values, y) / centre, collocation(24)[1], y


def deep_mode(g, n=24, points="gauss"):
    """Decay rate and fluid shape of the slowest mode downstream.

    The shape is 1 on the centre line and is given at 24 Gauss points ``y`` with weights ``w`` for the
    mean over the section: returns ``mu, shape, w, y``.
    """
    return _deep_mode(tuple(sorted(g.items())), n, points)


# ----------------------------------------------------------------------------------------------------
# Apparent parameters: the page's definition
# ----------------------------------------------------------------------------------------------------
def fit_profile(y, w, f, x, pe_a, form="series", hold=None):
    """One-phase parameters that best reproduce a fluid profile at one depth.

    Unknowns are ln Pe'_R and ln Bi, Pe'_A is held, the weights are ``w``. Returns a dictionary with
    ``PeR``, ``Bi``, the root mean square misfit ``rms`` and the correlation ``corr`` of the two unknowns.
    With ``hold`` the Biot number is fixed at that value and only Pe'_R is fitted.
    """
    s = np.sqrt(w / w.sum())
    model = one_phase if form == "series" else one_point
    start = [7.0, 6.0] if hold is None else [7.0]
    r = least_squares(lambda q: s * (model(np.exp(q[0]), pe_a, np.exp(q[1]) if hold is None else hold, x, y) - f),
                      np.log(start), xtol=1e-12, ftol=1e-13, gtol=1e-13, bounds=(np.log(1e-2), np.log(1e4)))
    if r.status <= 0:
        raise RuntimeError("fit did not converge")
    if hold is not None:
        return dict(PeR=float(np.exp(r.x[0])), Bi=hold, rms=float(np.sqrt(2 * r.cost)), corr=np.nan)
    cov = np.linalg.inv(r.jac.T @ r.jac)
    return dict(PeR=float(np.exp(r.x[0])), Bi=float(np.exp(r.x[1])), rms=float(np.sqrt(2 * r.cost)),
                corr=float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])))


def apparent(bed, x, pe_a, weights="area", form="series"):
    """Fit of the one-phase bed to the fluid profile of ``bed`` at depth x."""
    if weights == "area":
        if isinstance(bed, TwoPhaseBed):
            y, w, f = bed.y_c, bed.area, bed.profile(x)
        else:
            y, w, f = np.sqrt(bed.u[:-1]), bed.w, bed.values(x)[:-1]
    else:
        y = np.linspace(0, 1, 11) if weights == "equal 0-1" else np.linspace(0, 0.9, 10)
        w = np.ones(y.size)
        if isinstance(bed, TwoPhaseBed):
            f = np.array([bed.at(x, q) for q in y])
        else:
            f = bed.at(x, y)
    return fit_profile(y, w, f, x, pe_a, form)


def fit_depths(bed, xs, pe_a):
    """One pair Pe'_R, Bi for the fluid profiles of ``bed`` at all depths ``xs`` together (weights y dy, equal per depth)."""
    y, w = np.sqrt(bed.u[:-1]), bed.w / bed.w.sum()
    f = [bed.values(x)[:-1] for x in xs]
    s = np.sqrt(w / len(xs))
    r = least_squares(lambda q: np.concatenate([s * (one_phase(np.exp(q[0]), pe_a, np.exp(q[1]), x, y) - v)
                                                for x, v in zip(xs, f)]),
                      np.log([7.0, 6.0]), xtol=1e-12, ftol=1e-13, gtol=1e-13, bounds=(np.log(1e-2), np.log(1e4)))
    if r.status <= 0:
        raise RuntimeError("fit did not converge")
    return dict(PeR=float(np.exp(r.x[0])), Bi=float(np.exp(r.x[1])), rms=float(np.sqrt(2 * r.cost)))


def single_root(f, lo, hi, n_scan=64):
    """The one root of f on [lo, hi]; raises for none or several."""
    r = find_roots(f, lo, hi, n_scan=n_scan)
    if len(r["roots"]) != 1 or r["failed"]:
        raise RuntimeError(f"{len(r['roots'])} roots on [{lo}, {hi}]")
    return r["roots"][0]


def yagi_wakao(ratio, parabola=False):
    """Eqs. 49 and 50: lambda_1 and Bi from (T_w - T_b)/(T_w - T_bc).

    ``parabola`` replaces J0 by the one-point parabola (a defect for the break table).
    """
    if parabola:
        return np.sqrt(8 * (1 - ratio)), (2 - 2 * ratio) / (ratio - 0.5)
    lam = brentq(lambda s: 2 * j1(s) / s - ratio, 1e-6, 3.83, xtol=1e-14)
    return lam, lam * j1(lam) / j0(lam)


def deep_parameters(g, n=24, use_bis=True, hold_bi=False, points="gauss", pe_a_fixed=None):
    """Apparent parameters far downstream, where the fluid profile is one mode.

    lambda comes from the least-squares fit of a J0(lambda y) to the mode (weights y dy), or from the
    ratio rule of Eq. 49; then Bi = lambda J1/J0 and Pe'_R = lambda^2/(mu + mu^2/Pe'_A), Pe'_A by Eq. 23.
    ``hold_bi`` fixes Bi at Bi_f instead of fitting it; ``pe_a_fixed`` replaces the axial Peclet number of Eq. 23 in the rate.
    """
    mu, phi, w, y = deep_mode(g, n, points)
    pe_r, pe_a, _ = relations(g, use_bis)
    rate = mu + mu**2 / (relations(g)[1] if pe_a_fixed is None else pe_a_fixed)

    def slope(lam):                             # derivative of the squared correlation, up to a factor > 0
        p, dp = j0(lam * y), -y * j1(lam * y)
        return (w @ (phi * dp)) * (w @ (p * p)) - (w @ (phi * p)) * (w @ (p * dp))

    lam = eigenvalues(g["Bif"], 1)[0] if hold_bi else _lsq_root(slope)
    ratio = w @ phi
    lam_r, bi_r = yagi_wakao(ratio)
    return dict(mu=mu, ratio=ratio, Bi=lam * j1(lam) / j0(lam), PeR=lam**2 / rate, Bi_ratio=bi_r,
                PeR_ratio=lam_r**2 / rate, PeR24=pe_r, PeA=pe_a, mu_formulas=decay_rate(pe_r, pe_a, g["Bif"]))


def _lsq_root(slope):
    """Root of the least-squares condition on 0 < lambda < 2.4048; exactly one sign change is required."""
    s = np.linspace(0.05, J0_1 - 1e-9, 24)
    v = np.array([slope(q) for q in s])
    k = np.flatnonzero(v[:-1] * v[1:] < 0)
    if k.size != 1:
        raise RuntimeError(f"{k.size} stationary points of the deep fit")
    return brentq(slope, s[k[0]], s[k[0] + 1], xtol=1e-14)


def deep_rate_bessel(g, k_factor=1.0):
    """Decay rate from the 2 x 2 wall determinant with Bessel functions (no discretisation)."""
    K = g["K"] * k_factor

    def det(mu):
        a = np.array([[g["PeRF"] * (mu + mu**2 / g["PeAF"]) - g["NF"], g["NF"]],
                      [g["NS"], K * mu**2 - g["NS"]]])
        tr, dd = np.trace(a), a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]
        s = np.sqrt(tr**2 / 4 - dd)
        rows = []
        for sq in (tr / 2 + s, tr / 2 - s):
            root = np.sqrt(complex(sq))
            j_0, sl = jv(0, root).real, (root * jv(1, root)).real
            scale = abs(j_0) + abs(sl)
            p, q = g["NF"], sq - a[0, 0]                  # eigenvector (fluid, solid)
            solid = j_0 if np.isinf(g["Bis"]) else g["Bis"] * j_0 - sl
            rows.append((p * (g["Bif"] * j_0 - sl) / scale, q * solid / scale))
        return rows[0][0] * rows[1][1] - rows[1][0] * rows[0][1]

    r = find_roots(det, 1e-3, 3.0, n_scan=200)
    if r["failed"] or not r["roots"]:
        raise RuntimeError("no decay rate found")
    return r["roots"][0]


def equal_biot(g):
    """Closed form of the slowest mode for Bi_s = Bi_f: both phases follow J0(lambda_1 y)."""
    l2 = eigenvalues(g["Bif"], 1)[0] ** 2
    mu = brentq(lambda m: l2 + g["NF"] * (1 - g["NS"] / (g["NS"] + l2 - g["K"] * m**2))
                - g["PeRF"] * (m + m**2 / g["PeAF"]), 1e-9, np.sqrt((g["NS"] + l2) / g["K"]) * (1 - 1e-9), xtol=1e-15)
    return mu, l2 / (mu + mu**2 / relations(g)[1])


# ----------------------------------------------------------------------------------------------------
# Extremes
# ----------------------------------------------------------------------------------------------------
def largest_exp_sum(amp, rate, length):
    """Largest |f| of f = sum amp exp(rate x) between x = 0 and ``length`` (signed value and place).

    Candidates are both ends and every root of the derivative.
    """
    amp, rate = np.asarray(amp, float), np.asarray(rate, float)

    def f(x):
        return float(amp @ np.exp(rate * x))

    lo, hi = min(0.0, length), max(0.0, length)
    cand = [lo, hi] + find_roots(lambda x: float((amp * rate) @ np.exp(rate * x)), lo, hi, n_scan=400)["roots"]
    x = max(cand, key=lambda q: abs(f(q)))
    return f(x), x


def extremes(f, lo, hi, n=17):
    """Minimum and maximum of f on [lo, hi]: a scan, then a bounded search in each turning bracket.

    Raises when the scan turns more than once.
    """
    s = np.linspace(lo, hi, n)
    v = np.array([f(q) for q in s])
    d = np.sign(np.diff(v))
    turn = np.flatnonzero(d[:-1] * d[1:] < 0) + 1
    if turn.size > 1:
        raise RuntimeError(f"{turn.size} turning points")
    best = [v.min(), v.max()]
    for k in turn:
        sign = 1 if d[k - 1] < 0 else -1
        r = minimize_scalar(lambda q: sign * f(q), bounds=(s[k - 1], s[k + 1]), method="bounded",
                            options=dict(xatol=1e-6))
        best = [min(best[0], sign * r.fun), max(best[1], sign * r.fun)]
    return best[0], best[1], int(turn.size)


def mean_factor(a, b):
    """exp(mean |ln(a/b)|): the average factor between two sets of positive numbers."""
    return float(np.exp(np.mean(np.abs(np.log(np.asarray(a) / np.asarray(b))))))


# ----------------------------------------------------------------------------------------------------
# Studies
# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    """Everything a study depends on; a break row changes one entry."""

    Bif: float = 3.97                 # case (1), printed
    NS: float = 21.94                 # case (1), printed
    Bis: float = INF                  # case (1), printed; the paper's recommended value
    bif_from_37: bool = False         # Bi_f of both worked cases from Eq. 37
    slip_case: int = 2                # worked case in which the slip reading is scored
    line_with_slip: bool = False      # take the slip reading for the derived line of case (2)
    a27_number: float = 32.0          # the 32 of Eq. A27
    central: bool = True
    nu: int = 1
    companion: type = float           # precision of the round-off companion
    bessel_k: float = 1.0             # factor on K in the determinant route
    equal_ratio: float = 1.0          # Bi_s/Bi_f in the test with equal Biot numbers
    use_bis: bool = True              # keep Bi_s in Eq. 24
    hold_bi: bool = False             # hold Bi at Bi_f in the deep fit
    pair: str = "formulas"            # pair whose decay rate is compared with the full bed
    flip: float = 1.10                # factor that defines the change of verdict (CHOSEN)
    loss_bi: tuple = (INF, 2.0)
    ladder: int = 4
    fig5_bis: object = INF            # Bi_s for the symbols of Fig. 5
    krs_factor: float = 1.0
    fig5_shift: float = 0.0           # shift of all digitised Pe_R
    parabola: bool = False
    t_wall: float = 0.0               # 0: the printed T_w
    depth: float = 0.0                # 0: the printed bed depths, mm
    runs_central: bool = True         # second-order convection in the beds of Table 1 (pymrm route only)
    scan_nufs: float = 1.0            # factor on Nu_fs in the scan of eight conditions
    printed_line: bool = True         # False: score Eqs. A16 to A19 in place of the printed line of case (2)
    outlet: float = 8.0               # outlet position compared with x = 14
    low_bis: float = 2.12 * 3.75      # least Bi_s of the narrower scan: the paper's lower bound, Eq. 34
    point: str = "vm"                 # single collocation point: "vm" (Villadsen and Michelsen) or "paper" (y1^2 = 1/2)
    solid_point: object = None        # y1^2 of the solid alone (None: the same point as the fluid)
    case2_K: float = 1.0              # K of case (2)
    unique_fw: str = "31"             # equation for Nu_fw in the uniqueness test
    unique_low_bis: object = "34"     # lower Bi_s of the uniqueness test

    def case1(self, **kw):
        g = {**CASE1, "Bif": self.Bif, "Bis": self.Bis, "NS": self.NS, "NF": CASE1["NF"] * self.NS / CASE1["NS"]}
        if self.bif_from_37:
            g["Bif"] = 3.0 * 50**-0.25 * 3.75
        return {**g, **kw}

    def case2(self, **kw):
        return {**case2(bif=3.0 * 3.75 if self.bif_from_37 else None, **kw), "K": self.case2_K}


C0 = Config()
HALF_UNITS = dict(PeRF=0.05, PeAF=0.005, Bif=0.005, NS=0.005, NF=0.05)   # half a unit of the last printed digit, case (1)


def study_cases(c, data=None):
    """R1, R2: worked cases of p. 675 and the statement on Fig. A1."""
    out = {}
    g = {1: c.case1(), 2: c.case2()}
    margins, inside = [], 0
    for k, items in PRINTED_POLY.items():
        p = np.abs(polynomial(g[k]))
        for text, i in items:
            half = 0.5 * 10.0 ** -len(text.split(".")[1])
            q = abs(p[i] - float(text)) / half
            inside += q <= 1
            margins.append(abs(1 - q))
    out.update(c1_rounded=inside, c1_margin=min(margins), c1_D0_case2=polynomial(g[2])[3])
    gaps = {}
    for k in (1, 2):
        bed = SpectralBed(g[k], 1)
        for name, (amp, rate) in PRINTED[k].items():
            a, r = bed.branch(0 if name[0] == "T" else 1, name[1])
            gaps[k, name] = abs(largest_exp_sum(np.r_[amp, -a], np.r_[rate, r], 6.0 if name[1] == "+" else -3.0)[0])
    out.update(c2_gap=max(gaps.values()), gaps=gaps)
    s_amp, s_rate = perturbation(g[c.slip_case], "beta")
    out.update(c3_amp=s_amp, c3_rate=s_rate)
    d_amp, d_rate = perturbation(g[c.slip_case])
    out["c3_rate_off"] = abs(d_rate - PRINTED_LINE[c.slip_case][1])
    ns = single_root(lambda n: polynomial(c.case2(n_s=n))[3] - 121.23, 2.0, 2.4, n_scan=8)
    out["c1_D2_at_NS"], out["ns_121"] = -polynomial(c.case2(n_s=ns))[1], ns
    reading = "beta" if c.line_with_slip else "derived"
    corner = [perturbation({**g[1], **{k: g[1][k] + q * h for (k, h), q in zip(HALF_UNITS.items(), sg)}}, reading)[1]
              for sg in product((-1, 1), repeat=5)]
    out.update(c1_rate_low=min(corner), c1_rate_high=max(corner))
    corner = [perturbation_from_print(0.13 + 0.005 * a, 16.31 + 0.005 * b, 10.16 + 0.005 * d, 121.23 + 0.005 * e, reading)[1]
              for a, b, d, e in product((-1, 1), repeat=4)]
    out.update(c3_poly_low=min(corner), c3_poly_high=max(corner))
    out["readings"] = {(k, q): perturbation(g[k], q) for k in (1, 2) for q in ("derived", "beta", "both", "exponent")}
    out["corners"] = [(n, polynomial(case2(n_s=n))[3], *perturbation(case2(n_s=n), "beta")) for n in (2.155, 2.165)]
    amp, rate = perturbation(g[2], "beta" if c.line_with_slip else "derived")
    a, r = SpectralBed(g[2], 1).branch(0, "+")
    out["c4_derived"], out["c4_derived_x"] = largest_exp_sum(np.r_[-amp, -a], np.r_[-rate, r], 1.4)
    pa, pr = PRINTED_LINE[2] if c.printed_line else perturbation(g[2])
    out["c4_printed"], out["c4_printed_x"] = largest_exp_sum(np.r_[-pa, -a], np.r_[-pr, r], 1.4)
    a, r = SpectralBed(g[1], 1).branch(0, "+")
    amp, rate = perturbation(g[1])
    out["line_case1"] = abs(largest_exp_sum(np.r_[-amp, -a], np.r_[-rate, r], 6.0)[0])

    def gap(x):
        def ratio(y):
            return one_point(12.5, 1.0, 2.0, x, y, c.a27_number)[0] / one_phase(12.5, 1.0, 2.0, x, y)[0] - 1

        def slope(y):
            p, dp = one_point(12.5, 1.0, 2.0, x, y, c.a27_number, slope=True)
            e, de = one_phase(12.5, 1.0, 2.0, x, y, slope=True)
            return float(dp[0] * e[0] - p[0] * de[0])
        return max(abs(ratio(y)) for y in [0.0, 1.0] + find_roots(slope, 1e-6, 1.0)["roots"])

    out["c5_gap"] = gap(4.0)
    out["fig_a1"] = {x: gap(x) for x in (2.0, 3.0, 4.0)}
    return out


def _gap(bed, ref):
    """Largest |T| and |t| difference over the cells in y at the three depths."""
    return np.array([[np.abs(bed.profile(x, p) - ref.at(x, bed.y_c, p)).max() for p in (0, 1)]
                     for x in DEPTHS]).max(0)


def study_grid(c, data=None):
    """R3, C6: grid refinement of the full bed against the spectral route, and by itself."""
    g = c.case1()
    ref = SpectralBed(g, 28)
    beds = {m: TwoPhaseBed(g, m, nu=c.nu, central=c.central).solve() for m in (1, 2, 4, 8)}
    e = np.array([_gap(beds[m], ref) for m in (1, 2, 4, 8)])
    orders = np.log2(e[:-1] / e[1:])
    spots = [(x, y, p) for x in DEPTHS for y in (0.0, 0.5, 1.0) for p in (0, 1)
             if not (y == 1.0 and p == 1)]                # the solid wall value is imposed
    obs = observed_orders(lambda m: np.array([beds[m].at(*s) for s in spots]), (1, 2, 4, 8))
    exact = np.array([ref.at(x, y, p)[0] for x, y, p in spots])
    fine = beds[8]
    other = TwoPhaseBed(g, 8, nu=c.nu, central=c.central).solve("MMD_AT_PLUS_A", c.companion)
    rnd = float(np.abs(other.c - fine.c).max())
    return dict(c6_order_min=orders.min(), c6_order_max=orders.max(), c6_gap=e[-1].max(), c6_roundoff=rnd,
                c6_gap_over_roundoff=e[-1].max() / rnd, gaps_grid=e, orders=orders, self_orders=np.asarray(obs["orders"]),
                extrapolated_gap=float(np.abs(np.asarray(obs["extrapolated"]) - exact).max()),
                fine_gap_spots=float(np.abs(np.asarray(obs["values"][-1]) - exact).max()), beds=beds, ref=ref,
                n_spots=len(spots))


def study_routes(c, data=None):
    """Second route for the deep mode: Bessel determinant against collocation."""
    gap = []
    for bis in (2.0, 3.97, 7.95, INF):
        g = c.case1(Bis=bis)
        gap.append(abs(deep_rate_bessel(g, c.bessel_k) / deep_mode(g)[0] - 1))
    return dict(route_bessel=max(gap))


def study_outlet(c, data=None):
    """Change of the fluid profile at x = 5 when the outlet moves from ``c.outlet`` to 14."""
    a, b = (TwoPhaseBed(c.case1(), 4, x_out=q).solve().profile(5.0) for q in (c.outlet, 14.0))
    return dict(outlet_change=float(np.abs(a - b).max()))


def study_equal(c, data=None):
    """C7: equal Biot numbers."""
    g = c.case1(Bis=c.Bif * c.equal_ratio)
    mu, pe_r = equal_biot({**g, "Bis": g["Bif"]})
    a = apparent(TwoPhaseBed(g, 8).solve(), 5.0, relations(g)[1])
    d = deep_parameters(g)
    return dict(c7_Bi=a["Bi"], c7_PeR=a["PeR"], c7_Bi_off=abs(a["Bi"] / g["Bif"] - 1), c7_PeR_off=abs(a["PeR"] / pe_r - 1),
                c7_deep_identity=max(abs(d["Bi"] / g["Bif"] - 1), abs(d["PeR"] / pe_r - 1), abs(d["mu"] / mu - 1)),
                closed=(mu, pe_r), formula_PeR=relations(g)[0])


def study_depth10(c, data=None):
    """R3, C8: apparent parameters of the full bed at 10 particle diameters, three weightings."""
    g = c.case1()
    pe_r, pe_a, bi = relations(g)
    bed = TwoPhaseBed(g, 8).solve()
    fits = {w: apparent(bed, DEPTHS[1], pe_a, w) for w in WEIGHTS}
    out = {"fits": fits, "c8_Bi": fits["area"]["Bi"], "c8_PeR": fits["area"]["PeR"]}
    out["c8_Bi_min"] = min(f["Bi"] / bi for f in fits.values())
    out["c8_Bi_max"] = max(f["Bi"] / bi for f in fits.values())
    out["c8_PeR_min"] = min(f["PeR"] / pe_r for f in fits.values())
    out["c8_PeR_max"] = max(f["PeR"] / pe_r for f in fits.values())
    near = [apparent(bed, DEPTHS[0], pe_a, w) for w in WEIGHTS]
    out.update(d4_Bi_min=min(f["Bi"] for f in near) / bi, d4_Bi_max=max(f["Bi"] for f in near) / bi,
               d4_PeR_min=min(f["PeR"] for f in near) / pe_r, d4_PeR_max=max(f["PeR"] for f in near) / pe_r)
    single = [f for f in fits.values()] + [apparent(bed, DEPTHS[2], pe_a, w) for w in WEIGHTS]
    out["free_fits"] = {f: apparent(bed, DEPTHS[1], pe_a * f) for f in (0.5, 2.0, 1e6)}
    out["point_fit"] = apparent(bed, DEPTHS[1], pe_a, form="point")
    d = deep_parameters(g)
    single += [*out["free_fits"].values(), out["point_fit"], d, dict(Bi=d["Bi_ratio"], PeR=d["PeR_ratio"])]
    lead = np.array([min(f["Bi"] / bi / 2, f["PeR"] / pe_r / 1.25) for f in single])   # above 1: both stay away
    out.update(back_count=int((lead <= 1).sum()), back_margin=float(np.abs(lead - 1).min()), n_single=len(single))
    prof = bed.profile(DEPTHS[1])
    out["held"] = fit_profile(bed.y_c, bed.area, prof, DEPTHS[1], pe_a, hold=bi)
    out["rms_formulas"] = float(np.sqrt(bed.area @ (one_phase(pe_r, pe_a, bi, DEPTHS[1], bed.y_c) - prof) ** 2))
    out["r3_centre_gap"] = one_phase(pe_r, pe_a, bi, DEPTHS[1], 0.0)[0] - bed.at(DEPTHS[1], 0.0)
    return out


JOINT = {"x1to5": np.linspace(1, 5, 9), "entry": np.linspace(0.1, 5, 15), "to10dp": np.linspace(0.5 / 3.75, DEPTHS[1], 20)}


def study_joint(c, data=None):
    """R3: one pair of parameters for several depths together."""
    g = c.case1()
    pe_r, pe_a, bi = relations(g)
    bed = SpectralBed(g, 40)
    out = {"joint": {k: fit_depths(bed, xs, pe_a) for k, xs in JOINT.items()}}
    for k, f in out["joint"].items():
        out[f"joint_{k}_Bi"], out[f"joint_{k}_PeR"] = f["Bi"] / bi, f["PeR"] / pe_r
    return out


def study_flip10(c, data=None):
    """R4: the change of verdict of C8 at 10 particle diameters."""
    bif = c.Bif

    def ratio(s, key):
        g = c.case1(Bis=1 / s)
        pe_r, pe_a, _ = relations(g)
        a = apparent(SpectralBed(g), DEPTHS[1], pe_a)
        return a["Bi"] / bif if key == "Bi" else a["PeR"] / pe_r

    return {f"flip_{k}_10": 1 / single_root(lambda s: ratio(s, k) - c.flip, 0.02, 1 / bif, n_scan=16) for k in ("Bi", "PeR")}


def study_scan(c, data=None):
    """R4, C8 flips, C9, C10: the solid/wall Biot number from 2 to infinity, case (1), deep bed."""
    def par(s):
        return deep_parameters(c.case1(Bis=INF if s == 0 else 1 / s), use_bis=c.use_bis, hold_bi=c.hold_bi)

    out = {}
    for key, q in (("c9_PeR", "PeR"), ("c9_Bi", "Bi"), ("c9_eq24", "PeR24")):
        lo, hi, n = extremes(lambda s: par(s)[q], 0.0, 0.5)
        out[key], out[key + "_range"] = hi / lo, (lo, hi, n)
    lo, hi, _ = extremes(lambda s: par(s)["Bi"] / par(s)["PeR"], 0.0, 1 / c.low_bis)
    out["bound_hw"] = hi / lo
    for tag, low in (("bound", c.low_bis), ("ten", c.low_bis * 10 / 7.95)):
        for key in ("PeR", "Bi", "PeR24"):
            lo, hi, _ = extremes(lambda s: par(s)[key], 0.0, 1 / low)
            out[f"{tag}_{key}"] = hi / lo
    g = c.case1()
    d = deep_parameters(g)
    bif = g["Bif"]
    pairs = {"formulas": (d["PeR24"], bif), "PeR": (d["PeR"], bif), "Bi": (d["PeR24"], d["Bi"]),
             "full": (d["PeR"], d["Bi"])}
    mu = {k: decay_rate(p, d["PeA"], b) / d["mu"] for k, (p, b) in pairs.items()}
    out.update(c10_pair=mu[c.pair], c10_only_PeR=mu["PeR"], c10_only_Bi=mu["Bi"], mu_pairs=mu, deep=d,
               deep_Bi_ratio=d["Bi"] / bif, deep_Bi_ratio_rule=d["Bi_ratio"] / bif, deep_PeR_ratio=d["PeR"] / d["PeR24"])
    if not c.hold_bi and c.use_bis and np.isinf(c.Bis):
        out["flip_Bi"] = 1 / single_root(lambda s: par(s)["Bi"] / bif - c.flip, 0.02, 1 / bif)
        out["flip_PeR"] = 1 / single_root(lambda s: par(s)["PeR"] / par(s)["PeR24"] - c.flip, 0.02, 1 / bif)
    return out


CONDITIONS = tuple((Re, krs, d) for Re, d in ((50, 7.5), (200, 5.0), (200, 12.0), (1000, 7.5))
                   for krs in ((8.3, 17.8) if d == 7.5 else (7.0, 18.0)))


def study_conditions(c, data=None):
    """R4: the same scan at eight conditions of the paper's range."""
    rows = []
    for Re, krs, d in CONDITIONS:
        def par(s, Re=Re, krs=krs, d=d):
            return deep_parameters(groups(Re, krs, d, nufs_factor=c.scan_nufs, Bis=INF if s == 0 else 1 / s), use_bis=c.use_bis)
        row = []
        for f in (lambda s: par(s)["PeR"], lambda s: par(s)["Bi"], lambda s: par(s)["PeR24"]):
            lo, hi, _ = extremes(f, 0.0, 0.5)
            row.append(hi / lo)
        lo, hi, _ = extremes(lambda s: par(s)["mu_formulas"] / par(s)["mu"], 0.0, 0.5)
        p = par(0.0)
        bif = groups(Re, krs, d, nufs_factor=c.scan_nufs)["Bif"]
        rows.append((Re, krs, d, *row, lo, hi, p["PeR"] / p["PeR24"], p["Bi"] / bif, p["mu_formulas"] / p["mu"],
                     decay_rate(p["PeR24"], p["PeA"], p["Bi"]) / p["mu"]))
    a = np.array(rows)
    return dict(cond=a, cond_PeR_min=a[:, 3].min(), cond_PeR_max=a[:, 3].max(), cond_Bi_min=a[:, 4].min(),
                cond_Bi_max=a[:, 4].max(), cond_eq24_min=a[:, 5].min(), cond_eq24_max=a[:, 5].max(),
                cond_f_PeR_min=a[:, 8].min(), cond_f_PeR_max=a[:, 8].max(), cond_f_Bi_min=a[:, 9].min(),
                cond_f_Bi_max=a[:, 9].max(), cond_mu_min=a[:, 6].min(), cond_mu_max=a[:, 7].max(),
                cond_set_min=a[:, 10].min(), cond_set_max=a[:, 10].max(), cond_mix_min=a[:, 11].min(), cond_mix_max=a[:, 11].max(),
                cond_count=int((a[:, 3] < a[:, 5]).sum()), cond_margin=float((a[:, 5] / a[:, 3] - 1).min()))


def study_case2(c, data=None):
    """Case (2), Re = 1: the split of the contact over Bi and Pe'_R, and the decay rate of the formulas."""
    lo, hi = (deep_parameters({**c.case2(), "Bis": b}) for b in (c.low_bis, INF))
    pa = relations({**c.case2(), "Bis": INF})[1]
    lo_a, hi_a = (deep_parameters({**c.case2(), "Bis": b}, pe_a_fixed=pa) for b in (c.low_bis, INF))
    mix = decay_rate(hi["PeR24"], hi["PeA"], hi["Bi"]) / hi["mu"]
    return dict(case2_Bi=hi["Bi"] / lo["Bi"], case2_PeR=hi["PeR"] / lo["PeR"], case2_PeR24=lo["PeR24"] / hi["PeR24"],
                case2_PeR_one_PeA=hi_a["PeR"] / lo_a["PeR"], case2_PeA=pa, case2_set=hi["mu_formulas"] / hi["mu"], case2_mix=mix)


def study_cause(c, data=None):
    """R5, C11: radial loss of one collocation point, and more collocation points."""
    g = c.case1()
    ref = deep_parameters(g)
    lad = {(p, n): deep_parameters(g, n, points=p) for p in ("lobatto", "gauss") for n in (2, 3, 4, 6, 8)}

    def off(points):
        q = lad[points, c.ladder]
        return max(abs(q["Bi"] / ref["Bi"] - 1), abs(q["Bi_ratio"] / ref["Bi_ratio"] - 1))

    at = {k: 0.5 if c.point == "paper" else villadsen_point(b) for k, b in (("fluid", g["Bif"]), ("solid", INF))}
    lo, hi, _ = extremes(lambda q: one_point_radial(g, q, c.solid_point), 0.02, 0.98)
    any_point = dict(point_y2=at, point_max=hi, point_min=lo, point_axis=one_point_radial(g, 0.0, c.solid_point))
    for k, y2 in at.items():
        any_point[f"point_loss_{k}"], any_point[f"point_PeR_{k}"] = loss_ratio(INF, y2), one_point_radial(g, y2, c.solid_point)
    return dict(**any_point, c11_loss_inf=loss_ratio(c.loss_bi[0]), c11_loss_2=loss_ratio(c.loss_bi[1]),
                c11_ladder=off("lobatto"), c11_ladder_gauss=off("gauss"),
                ladder_table=lad, loss_397=loss_ratio(3.97))


def fig5_scores(rows, bis=INF, shift=0.0, krs_factor=1.0, **corr):
    """Measured Pe_R of Fig. 5 over Eq. 24, Eq. 44 and the deep full bed, one row per symbol."""
    out = []
    for dp, krs, Re, pe in rows:
        d = 2 * R_TUBE / dp
        g = groups(Re, krs * krs_factor, d, Bis=bis, **corr)
        q = deep_parameters(g)
        out.append(np.array([q["PeR24"], parallel_sum(g), q["PeR"]]) * 2 / d / (pe + shift))
    return 1 / np.array(out)


def _score(r):
    ln = np.abs(np.log(r))
    m = np.exp(ln.mean(0))
    return m, int((ln[:, 0] < ln[:, 2]).sum()), float(np.abs(ln[:, 2] - ln[:, 0]).min())


READINGS = (("base", {}), ("Nu_fw by Eq. 32", dict(fw="32")), ("Pe_RF = 10", dict(rf="10")), ("eps = 0.36", dict(eps=0.36)),
            ("eps = 0.45", dict(eps=0.45)), ("Nu_fs x 1/4", dict(nufs_factor=0.25)), ("Nu_fs x 4", dict(nufs_factor=4.0)),
            ("Nu_fs = 11, Pe_RF = 10", dict(nufs=11.0, rf="10")), ("Nu_fs = 2 + 1.1 Pr^(1/3) Re^0.6", dict(nufs="wakao")),
            ("Bi_s = 2.12 R/d_p (Eq. 34)", dict(bis="34")))


def study_fig5(c, data):
    """R6, C12, C13: the 22 digitised symbols."""
    rows = data["fig5"]
    kw = dict(shift=c.fig5_shift, krs_factor=c.krs_factor)
    r = fig5_scores(rows, c.fig5_bis, **kw)
    m, n, margin = _score(r)
    three = {b: _score(fig5_scores(rows, b, **kw))[0][2] for b in ("Bif", "34", INF)}
    worst = int(np.abs(np.log(r[:, 0])).argmax())
    return dict(fig5=r, c12_eq24_worst=float(np.exp(np.abs(np.log(r[:, 0])).max())), c12_worst_Re=rows[worst][2],
                c12_worst_dp=rows[worst][0], c12_worst_krs=rows[worst][1], c12_eq24=m[0], c12_full=m[2], c12_eq44=m[1], c12_count=n, c12_margin=margin,
                c13_min=min(three.values()), three=three, fig5_full_over_44=(r[:, 1] / r[:, 2]).min(),
                full_over_44=((r[:, 1] / r[:, 2]).min(), (r[:, 1] / r[:, 2]).max()))


def fig5_at_depth(rows, depth, bis=INF, shift=0.0, krs_factor=1.0):
    """Full bed over measured Pe_R when the fit is made at ``depth(dp)`` in mm, one value per symbol."""
    out = []
    for dp, krs, Re, pe in rows:
        g = groups(Re, krs * krs_factor, 2 * R_TUBE / dp, Bis=bis)
        out.append(apparent(SpectralBed(g), depth(dp) / R_TUBE, relations(g)[1])["PeR"] * dp / R_TUBE / (pe + shift))
    return np.array(out)


def study_fig5_depth(c, data):
    """R6: the full bed fitted at finite depths, and the k_rs/k_g at which both predictions are equally far."""
    out = {}
    for tag, depth in (("10dp", lambda dp: 10 * dp), ("178", lambda dp: 178.0), ("204", lambda dp: 204.0)):
        out[f"fig5_{tag}"] = mean_factor(fig5_at_depth(data["fig5"], depth, c.fig5_bis, c.fig5_shift, c.krs_factor), 1.0)
    full51 = fig5_at_depth(data["fig5"], lambda dp: 51.0, c.fig5_bis, c.fig5_shift, c.krs_factor)
    eq24 = fig5_scores(data["fig5"], c.fig5_bis, shift=c.fig5_shift, krs_factor=c.krs_factor)[:, 0]
    out["fig5_51"] = mean_factor(full51, 1.0)
    out["fig5_51_closer"] = int((np.abs(np.log(eq24)) < np.abs(np.log(full51))).sum())
    out["krs_flip"], out["krs_flip_factor"] = krs_flip(data, c.fig5_shift)
    return out


def study_bars(c, data):
    """R6: symbols whose drawn 95 % interval (both ends read) holds Eq. 24 or the deep full bed."""
    r = fig5_scores(data["fig5"], c.fig5_bis, 0.0, c.krs_factor)
    pe = np.array([q[3] for q in data["fig5"]])
    bars = np.array(data["bars"])
    ok = np.isfinite(bars).all(1)
    out = dict(bars_read=int(ok.sum()))
    for key, col in (("bars_eq24", 0), ("bars_full", 2)):
        v = pe / r[:, col]
        room = np.minimum(v - bars[:, 0], bars[:, 1] - v)[ok]          # > 0: inside, in units of Pe_R
        out[key], out[key + "_margin"] = int((room > 0).sum()), float(np.abs(room).min())
        out[key + "_near"] = int((np.abs(room) <= 0.03).sum())
        out[key + "_room"] = room
    out["full_above"] = int((pe / r[:, 2] > np.where(np.isfinite(bars[:, 1]), bars[:, 1], np.inf)).sum())
    return out


def study_readings(c, data):
    """The ten readings of the unprinted choices, scored on the 22 symbols."""
    tab = []
    for name, kw in READINGS:
        kw = dict(kw)
        bis = kw.pop("bis", c.fig5_bis)
        m, n, _ = _score(fig5_scores(data["fig5"], bis, c.fig5_shift, c.krs_factor, **kw))
        tab.append((name, *m, n))
    e24, full = np.array([t[1] for t in tab]), np.array([t[3] for t in tab])
    return dict(readings_table=tab, read_24_max=e24.max(), read_full_min=full.min(), read_full_max=full.max(),
                read_24_below=int((e24 < 1.10).sum()), read_24_margin=float(np.abs(e24 / 1.10 - 1).min()),
                read_all22=int(sum(t[4] == 22 for t in tab)))


def fig5_scan(data, n=9):
    """Mean factor between the symbols and the full bed for Bi_f/Bi_s from 1 to 0."""
    out = []
    for s in np.linspace(1.0, 0.0, n):
        f = []
        for dp, krs, Re, pe in data["fig5"]:
            g = groups(Re, krs, 2 * R_TUBE / dp)
            g["Bis"] = INF if s == 0 else g["Bif"] / s
            f.append(deep_parameters(g)["PeR"] * dp / R_TUBE / pe)
        out.append((s, mean_factor(f, 1.0)))
    return out


def krs_flip(data, shift=0.0):
    """Factor on both printed k_rs/k_g at which Eq. 24 and the full bed are equally far from the symbols, and how far."""
    def score(q):
        return _score(fig5_scores(data["fig5"], shift=shift, krs_factor=q))[0]
    root = single_root(lambda q: float(np.log(score(q)[2] / score(q)[0])), 1.0, 1.6, n_scan=7)
    return root, float(score(root)[0])


def nearest_symbol(data, dp, Re):
    """Digitised Pe_R of the ceramic symbol nearest in Re."""
    return min((abs(r[2] - Re), r[3]) for r in data["fig5"] if r[0] == dp and r[1] == 8.3)[1]


def study_runs(c, data):
    """R6: the 11 runs of Table 1 (9 distinct beds) on pymrm and by the spectral route."""
    beds, tab = {}, []
    for t in data["table1"]:
        dp, Re, L = t["dp"], t["Re"], t["L"]
        g = groups(Re, 8.3, 2 * R_TUBE / dp)
        if (dp, Re) not in beds:
            beds[dp, Re] = (TwoPhaseBed(g, 4, x_out=14.0, central=c.runs_central).solve(), SpectralBed(g))
        pe_r, pe_a, bi = relations(g)
        a, s = (apparent(b, L / R_TUBE, pe_a) for b in beds[dp, Re])
        h = R_TUBE / dp
        tab.append(dict(dp=dp, Re=Re, L=L, Bif=bi, Bi=a["Bi"], Bi_s=s["Bi"], PeR=a["PeR"] / h, PeR_s=s["PeR"] / h,
                        PeR24=pe_r / h, PeR44=parallel_sum(g) / h, NLLS=t["Bi_NLLS"], data=nearest_symbol(data, dp, Re), g=g))
    return dict(runs=tab, n_beds=len(beds), runs_Bi_gap=max(abs(t["Bi"] / t["Bi_s"] - 1) for t in tab),
                runs_PeR_gap=max(abs(t["PeR"] / t["PeR_s"] - 1) for t in tab),
                runs_Bi_min=min(t["Bi"] / t["Bif"] for t in tab), runs_Bi_max=max(t["Bi"] / t["Bif"] for t in tab))


def run_ratios(data, **kw):
    """Bi of the full bed over Bi_f for the 11 runs under another correlation (spectral route)."""
    out = []
    for t in data["table1"]:
        g = groups(t["Re"], 8.3, 2 * R_TUBE / t["dp"], **kw)
        a = apparent(SpectralBed(g), t["L"] / R_TUBE, relations(g)[1])
        out.append((a["Bi"], g["Bif"], t["Bi_NLLS"]))
    return np.array(out)


RANGE_671 = (0.7, 1.2)     # printed range of the measured Bi d_p/R for 40 <= Re <= 400 (p. 671)


def _inside(v):
    """Number of values in the printed range and the least relative distance of any value from its ends."""
    v = np.asarray(v, float)
    return int(((v >= RANGE_671[0]) & (v <= RANGE_671[1])).sum()), float(min(np.abs(v / q - 1).min() for q in RANGE_671))


def study_unique(c, data=None):
    """R7, C16: Bi d_p/R of the deep full bed at one Re, for six packings, and the printed range of the measurements."""
    ds = [d for _ in (7.0, 18.0) for d in (5.0, 7.5, 12.0)]

    def bi_values(Re, bis):
        return np.array([deep_parameters(groups(Re, k, d, fw=c.unique_fw, Bis=bis))["Bi"]
                         for k in (7.0, 18.0) for d in (5.0, 7.5, 12.0)])

    def group(Re, bis):
        return bi_values(Re, bis) * 2 / np.array(ds)

    out = {Re: group(Re, c.fig5_bis) for Re in (100, 200, 400)}
    with34 = {Re: group(Re, c.unique_low_bis) for Re in (50, 100, 200, 400)}
    bound = np.concatenate(list(with34.values()))
    (n_100, m_100), (n_400, m_400) = _inside(with34[100]), _inside(with34[400])
    eq36 = [groups(Re, 7.0, 7.5, fw=c.unique_fw)["Bif"] / 3.75 for Re in out]
    full = np.concatenate(list(out.values()))
    n_gt10 = int((np.concatenate([bi_values(Re, c.fig5_bis) for Re in out]) > 10.0).sum())
    spread = {Re: v.max() / v.min() for Re, v in out.items()}
    (n_full, m_full), (n_36, m_36) = _inside(full), _inside(eq36)
    return dict(unique=out, spread=spread, c16_min=min(spread.values()), c16_max=max(spread.values()), unique_n=full.size,
                unique_full_inside=n_full, unique_full_margin=m_full, unique_eq36_inside=n_36, unique_eq36_margin=m_36,
                unique_low=full.min(), unique_high=full.max(), unique_Bi_gt10=n_gt10, unique34_low=bound.min(), unique34_high=bound.max(),
                unique34_in_100=n_100, unique34_in_100_margin=m_100, unique34_in_400=n_400, unique34_in_400_margin=m_400)


def study_table1(c, data):
    """R8, C14, C15: Table 1 recomputed, and Eqs. 49 and 50 applied to a noise-free one-phase bed."""
    tab, inside, edge = [], 0, []
    u, _, _, _ = collocation(24)
    y, w = np.sqrt(u[:-1]), collocation(24)[1]
    for t in data["table1"]:
        lam, bi = yagi_wakao(t["ratio"], c.parabola)
        tw = c.t_wall or t["Tw"]
        cor = [(tw + p - t["Tb"] - q) / (tw + p - t["Tbc"] - r) for p in (-0.05, 0.05) for q in (-0.05, 0.05)
               for r in (-0.05, 0.05)]
        dist = max(min(cor) - (t["ratio"] + 5e-4), (t["ratio"] - 5e-4) - max(cor))   # < 0: intervals overlap
        inside += dist < 0
        edge.append(abs(dist))
        g = groups(t["Re"], 8.3, 2 * R_TUBE / t["dp"])
        pe_r, pe_a, _ = relations(g)
        x = (c.depth or t["L"]) / R_TUBE
        alt = []                      # the same with the measured Pe_R of Fig. 5, and with plug flow
        for a, b in ((nearest_symbol(data, t["dp"], t["Re"]) * R_TUBE / t["dp"], pe_a), (pe_r, 1e6)):
            dev = 1 - one_phase(a, b, t["Bi_NLLS"], x, np.r_[0.0, y], 60)
            alt.append(yagi_wakao(w @ dev[1:] / dev[0])[1] / t["Bi_NLLS"])
        dev = 1 - one_phase(pe_r, pe_a, t["Bi_NLLS"], x, np.r_[0.0, y], 60)
        rec = yagi_wakao(w @ dev[1:] / dev[0])[1] / t["Bi_NLLS"]
        tb = t["Tw"] - (w @ dev[1:] / dev[0]) * (t["Tw"] - t["Tbc"])
        tab.append(dict(t, lam_c=lam, bi_c=bi, lo=min(cor), hi=max(cor), rec=rec, alt=alt, printed=t["Bi_YW"] / t["Bi_NLLS"],
                        ratio_t=(tw - t["Tb"]) / (tw - t["Tbc"]), Tb_up=tb - t["Tb"], ok=dist < 0))
    deep, short = [t["rec"] for t in tab if t["L"] > 60], [t["rec"] for t in tab if t["L"] < 60]
    share = [t["bi_c"] / t["Bi_NLLS"] for t in tab if t["L"] > 60]
    return dict(table1=tab, yw_share_min=min(share), yw_share_max=max(share),
                ratio_429=[t["ratio_t"] for t in tab if t["Re"] == 429][0],
                rows_ok=int(sum(abs(t["bi_c"] - t["Bi_YW"]) < 0.015 and abs(t["lam_c"] - t["lambda1"]) < 0.005 for t in tab)),
                c14_Bi=max(abs(t["bi_c"] - t["Bi_YW"]) for t in tab),
                c14_lam=max(abs(t["lam_c"] - t["lambda1"]) for t in tab), c14_inside=int(inside), c14_margin=min(edge),
                c15_deep=min(deep), c15_short=short[0], n_deep=len(deep),
                printed_deep=(min(t["printed"] for t in tab), max(t["printed"] for t in tab)))


STUDIES = {"cases": study_cases, "grid": study_grid, "routes": study_routes, "outlet": study_outlet, "equal": study_equal,
           "depth10": study_depth10, "joint": study_joint, "flip10": study_flip10, "scan": study_scan, "conditions": study_conditions, "case2": study_case2, "cause": study_cause,
           "fig5": study_fig5, "fig5_depth": study_fig5_depth, "bars": study_bars, "readings": study_readings, "runs": study_runs, "unique": study_unique,
           "table1": study_table1}


def run(cfg, names, data):
    """Results of the named studies under one configuration."""
    out = {}
    for n in names:
        out.update(STUDIES[n](cfg, data))
    return out


def variant(**kw):
    """The page's configuration with one change."""
    return replace(C0, **kw)


def check_rows(B):
    """The page's value for every row of data/check_values.csv."""
    v = {}
    for name, bi in (("2", 2.0), ("3.97", 3.97), ("inf", INF)):
        v[f"lambda1_Bi_{name}"] = eigenvalues(bi, 1)[0]
        v[f"onept_decay_over_exact_Bi_{name}"] = loss_ratio(bi)
    v["eq37_constant_from_eq32"] = 0.06 / 0.5**2 * PR ** (1 / 3) * 10 / PR
    g2 = case2()
    v.update(c2_PeRF=g2["PeRF"], c2_PeAF=g2["PeAF"], c2_Bif=g2["Bif"], c2_NF=g2["NF"])
    for tag, g in (("c1", CASE1), ("c2", g2)):
        for d, q in zip(("D4", "D2", "D1", "D0"), polynomial(g)):
            v[f"{tag}_poly_{d}"] = q
        bed = SpectralBed(g, 1)
        for side, sg in (("x>0", "+"), ("x<0", "-")):
            for i, speed in enumerate(("slow", "fast")):
                a, mu = bed.branch(0, sg)
                v[f"{tag}_rate_{side}_{speed}"] = abs(mu[i])
                v[f"{tag}_T1_amp_{side}_{speed}"] = a[i]
                if sg == "+":
                    v[f"{tag}_t1_amp_{side}_{speed}"] = bed.branch(1, sg)[0][i]
        v[f"{tag}_eq33_PeR_on_R"], v[f"{tag}_eq31_PeA_on_R"], _ = relations(g)
        v[f"{tag}_pert_amplitude"], v[f"{tag}_pert_rate"] = perturbation(g)
        v[f"{tag}_slip_amplitude"], v[f"{tag}_slip_rate"] = perturbation(g, "beta")
    for x in (2, 4):
        for y in (0, 1):
            v[f"figA1_exact_x{x}_y{y}"] = one_phase(12.5, 1.0, 2.0, x, y)[0]
            v[f"figA1_onept_x{x}_y{y}"] = one_point(12.5, 1.0, 2.0, x, y)[0]
    bed, pe_a = B["beds"][8], relations(CASE1)[1]
    for x in DEPTHS:
        for y in (0.0, 0.5, 1.0):
            v[f"full_c1_T_x{x:.3f}_y{y}"] = bed.at(x, y)
        v[f"full_c1_t_x{x:.3f}_y0.5"] = bed.at(x, 0.5, 1)
        a = apparent(bed, x, pe_a)
        v[f"full_c1_fit_Bi_x{x:.3f}"], v[f"full_c1_fit_PeR_x{x:.3f}"] = a["Bi"], a["PeR"]
    for name, bis in (("inf", INF), ("7.95", 7.95), ("3.97", 3.97), ("2", 2.0)):
        d = deep_parameters({**CASE1, "Bis": bis})
        for row, key in (("mu", "mu"), ("ratio", "ratio"), ("Bi_ratio", "Bi_ratio"), ("PeR_ratio", "PeR_ratio"),
                         ("Bi_lsq", "Bi"), ("PeR_lsq", "PeR"), ("PeR_eq24", "PeR24"), ("mu_eq22-24", "mu_formulas")):
            v[f"deep_c1_Bis{name}_{row}"] = d[key]
    v["equalBi_mu_closed"], v["equalBi_PeR_closed"] = equal_biot({**CASE1, "Bis": 3.97})
    v["c1_PeR_eq44_on_R"] = parallel_sum(CASE1)
    for n in (2, 3, 4, 8):
        v[f"ladder_Bi_ratio_N{n}"] = deep_parameters(CASE1, n, points="lobatto")["Bi_ratio"]
    for t in B["runs"]:
        tag, h = f"run_Re{t['Re']:.0f}_L{t['L']:.0f}", R_TUBE / t["dp"]
        v.update({f"{tag}_Bif": t["Bif"], f"{tag}_NS": t["g"]["NS"], f"{tag}_NF": t["g"]["NF"],
                  f"{tag}_PeR_eq24_on_dp": relations(t["g"])[0] / h, f"{tag}_fit_Bi": t["Bi"],
                  f"{tag}_fit_PeR_on_dp": t["PeR"]})
    return {k: float(q) for k, q in v.items()}

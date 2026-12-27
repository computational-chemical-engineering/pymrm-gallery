"""Floyd, Choi, Taylor and Ray (1986), J. Appl. Polym. Sci. 32, 2935: the multigrain model.

Closed forms of the paper (micro and macro effectiveness factors, regime maps), the
non-isothermal macroparticle by finite volumes and by shooting, both diffusion levels
resolved together, and a particle whose shells grow at their own rates.  Such shells
are the multigrain model itself (Yermakov et al. 1970, as cited on p. 2936); the growth
balance here was derived for the page, because the paper prints none.  Units are the
paper's: cm, s, mol, cal, K, g; monomer in mol/L.

Notation: ``a02`` is alpha_0^2 = R_c^2 k_p C*/D_l of the original particle, ``a`` is
alpha_s^2/3, ``W`` is the observable alpha_l^2 eta_l, ``g`` the volume of a shell over
its original volume, ``y`` the cube root of the enclosed catalyst mass fraction.
"""

from dataclasses import dataclass

import numpy as np
from pymrm import (BlockLayout, NumJac, compute_boundary_values, construct_div, construct_grad,
                   newton)
from pymrm.checks import check_jacobian, find_roots, observed_orders
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.linalg import solve_banded
from scipy.optimize import brentq, minimize_scalar
from scipy.sparse import csc_array, diags_array, vstack
from scipy.sparse.linalg import splu

R_GAS = 1.987          # cal/(mol K), p. 2959
E_ACT = 1.0e4          # cal/mol, Table I


@dataclass(frozen=True)
class System:
    """One column of Table I (p. 2941); the molar mass is not printed."""

    M: float           # monomer, mol/L
    T: float           # K
    dH: float          # -dH_p, cal/mol
    ke: float          # cal/(cm s K)
    rho_p: float       # g/cm3
    MW: float          # g/mol, handbook (CHOSEN)
    D_l: tuple         # printed range, cm2/s
    D_b: float         # cm2/s
    rho_m: float       # monomer density, g/cm3
    D_s: tuple = (1e-8, 1e-6)

    @property
    def gamma(self):
        """E/(R T_S)."""
        return E_ACT / (R_GAS * self.T)

    def max_rise(self, D):
        """Eqs. 21 and 30 with a monomer-free centre: the largest possible rise, K."""
        return self.dH * D * self.M * 1e-3 / self.ke

    def beta(self, D):
        """Eq. 38: largest rise over T_S."""
        return self.max_rise(D) / self.T

    @property
    def kappa(self):
        """Monomer in the pores per volume of polymer it could form, M MW/(1000 rho_p)."""
        return self.M * self.MW / (1000.0 * self.rho_p)


TABLE1 = {
    "PPs": System(4.0, 343.0, 20500.0, 3.5e-4, 0.905, 42.08, (1e-6, 1e-5), 8e-5, 0.46),
    "PPg": System(1.0, 343.0, 24800.0, 2.6e-4, 0.905, 42.08, (1e-4, 1e-3), 4e-3, 0.042),
    "PEs": System(2.0, 353.0, 22700.0, 5.6e-4, 0.96, 28.05, (1e-6, 1e-5), 1e-4, 0.38),
    "PEg": System(1.0, 353.0, 25700.0, 4.8e-4, 0.96, 28.05, (1e-4, 1e-3), 6e-3, 0.028),
}


# ------------------------------------------------------------------ closed forms
def eta_s(phi, a):
    """Eq. 23: micro effectiveness factor, ``a = alpha_s^2/3``; ``phi`` may be inf."""
    return 1.0 / (1.0 + a * (1.0 - 1.0 / phi))


def eta_l(x):
    """Eq. 42: isothermal macro effectiveness factor at ``x = alpha_l^2``."""
    x = np.asarray(x, dtype=float)
    s = np.sqrt(np.maximum(x, 1e-3))
    out = np.where(x < 1e-3, 1.0 - x / 15.0 + 2.0 * x * x / 315.0, 3.0 * (s / np.tanh(s) - 1.0) / s**2)
    return float(out) if out.ndim == 0 else out


def eta_slab(x):
    """Defect for the break table: a slab with the sphere's volume-to-surface ratio."""
    s = np.sqrt(x) / 3.0
    return np.tanh(s) / s


def one_root(f, lo, hi, log=False, n_scan=64):
    """The single root of ``f`` on ``[lo, hi]``; raises when the scan finds another number."""
    r = find_roots(f, lo, hi, n_scan=n_scan, log=log, xtol=1e-15 if hi < 1 else 1e-13)
    if len(r["roots"]) != 1 or r["failed"]:
        raise RuntimeError(f"expected one root on [{lo}, {hi}]: {r['message']}")
    return r["roots"][0]


def x_of_eta(e, law=eta_l):
    """alpha_l^2 at which the effectiveness factor is ``e``."""
    return np.exp(one_root(lambda z: law(np.exp(z)) - e, -12.0, 16.0))


def x_of_W(W):
    """alpha_l^2 at a given observable alpha_l^2 eta_l (isothermal)."""
    return np.exp(one_root(lambda z: np.log(np.exp(z) * eta_l(np.exp(z)) / W), -12.0, 22.0))


def observable(Rob, dc_um, D_phi, sys, rho_c):
    """Eq. 41: ``W = rho_c R_ob R_c^2/(3.6 M MW D_l Phi_g)``."""
    return rho_c * Rob * (dc_um * 0.5e-4) ** 2 / (3.6 * sys.M * sys.MW * D_phi)


def kinetic_activity(kC, rho_c=2.0, sys=None):
    """Kinetic activity in g/(g cat h) of a rate constant ``k_p C*`` (1/s): the rate with no resistance."""
    sys = TABLE1["PPs"] if sys is None else sys
    return 3.6 * sys.M * sys.MW * kC / rho_c


def observed_particle(Rob, dc_um=60.0, D=1e-6, rho_c=2.0, sys=None):
    """``a02`` and ``kC`` of the particle that shows ``Rob`` g/(g cat h): Eqs. 41 and 42, no film."""
    sys = TABLE1["PPs"] if sys is None else sys
    a02 = x_of_W(observable(Rob, dc_um, D, sys, rho_c))
    return dict(a02=a02, kC=a02 * D / (dc_um * 0.5e-4) ** 2)


# ------------------------------------------------------------- shooting (second route)
def _shoot(f, y0, stop):
    """Integrate y'' + 2 y'/x = f(y) from the centre value to ``y = stop``: (x, y')."""
    k = f(y0)
    x0 = 1e-3 * min(1.0, np.sqrt(abs(y0 / k)))
    hit = lambda x, y: y[0] - stop                                         # noqa: E731
    hit.terminal = True
    s = solve_ivp(lambda x, y: [y[1], f(y[0]) - 2.0 * y[1] / x], (x0, 1e4),
                  [y0 + k * x0**2 / 6.0, k * x0 / 3.0], method="DOP853", rtol=1e-13,
                  atol=1e-15 * abs(y0), events=hit)
    if s.status != 1:
        raise RuntimeError("the shot did not reach the surface")
    return s.t_events[0][0], s.y_events[0][0][1]


def pellet_shot(c0, beta, gamma):
    """Eq. 37 from the centre value ``c0``: (alpha_l, eta_l, W)."""
    x, d = _shoot(lambda c: c * np.exp(beta * gamma * (1 - c) / (1 + beta * (1 - c))), c0, 1.0)
    return x, 3.0 * d / x, 3.0 * d * x


def _centre(z):
    """Centre value from a coordinate that covers 1 > c0 > 0 without crowding."""
    return 1.0 / (1.0 + np.exp(z))


def pellet_by_shooting(beta, gamma, W=None, alpha=None):
    """Eq. 37 at a given ``W`` or ``alpha``: (c0, alpha_l, eta_l, W)."""
    k, target = (2, W) if alpha is None else (0, alpha)
    z = one_root(lambda z: np.log(pellet_shot(_centre(z), beta, gamma)[k] / target), -9.0, 12.0, n_scan=22)
    return (_centre(z),) + pellet_shot(_centre(z), beta, gamma)


def fk_shot(theta0, gamma=np.inf):
    """Eq. 32 from the centre temperature: (delta, delta built with the observed rate)."""
    f = (lambda t: -np.exp(t)) if np.isinf(gamma) else (lambda t: -np.exp(t / (1 + t / gamma)))
    x, d = _shoot(f, theta0, 0.0)
    return x * x, -3.0 * d * x


# ---------------------------------------------------- finite volumes: frozen particle
def graded_faces(n):
    """Faces ``1 - (1 - u)^2``: fine at the surface, where the reaction layer sits."""
    return 1.0 - (1.0 - np.linspace(0.0, 1.0, n + 1)) ** 2


# a dc/dn + b c = d with n the OUTWARD normal
SYMMETRY = {"a": 1.0, "b": 0.0, "d": 0.0}         # y = 0: dc/dy = 0
SURFACE_ONE = {"a": 0.0, "b": 1.0, "d": 1.0}      # y = 1: c = 1, the paper's Eq. 3b


class Pellet:
    """Eqs. 32 and 37 on ``n`` graded cells, solved by ``pymrm.newton``.

    Parameters
    ----------
    n : int
        Number of cells.
    """

    def __init__(self, n=200):
        self.n, self.z_f = n, graded_faces(n)
        self.z_c = 0.5 * (self.z_f[:-1] + self.z_f[1:])
        self.dm = np.diff(self.z_f**3)                               # exact volume weights, sum 1
        self.lap, self.lap_bc = {}, {}
        div = construct_div((n, 1), self.z_f, nu=2)                  # nu = 2: sphere
        for key, d in (("mass", 1.0), ("heat", 0.0)):                # c(1) = 1; theta(1) = 0
            grad, grad_bc = construct_grad((n, 1), self.z_f, self.z_c, (SYMMETRY, dict(SURFACE_ONE, d=d)))
            self.lap[key], self.lap_bc[key] = div @ grad, (div @ grad_bc).toarray().reshape(-1, 1)
        self.numjac = NumJac((n, 1))
        self.layout = BlockLayout({"pellet": (n, 1), "modulus": (1, 1)}, axis=0)

    def _centre_value(self, c):
        return float(compute_boundary_values(c, self.z_f, self.z_c, SYMMETRY, bound_id=0)[0].squeeze())

    @staticmethod
    def _checked(sol):
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.x

    def heat(self, delta, gamma=np.inf):
        """Eq. 32: centre temperature theta(0); finite ``gamma`` keeps the full Arrhenius form."""
        def fun(t):
            s, ds = self.numjac(lambda u: delta * np.exp(u / (1 + u / gamma)), t)
            return self.lap["heat"] @ t + self.lap_bc["heat"] + s, self.lap["heat"] + ds
        return self._centre_value(self._checked(newton(fun, np.zeros((self.n, 1)), tol=1e-10)))

    def rate(self, c, beta, gamma):
        """The reaction term of Eq. 37 without alpha_l^2."""
        return c * np.exp(beta * gamma * (1 - c) / (1 + beta * (1 - c)))

    def reaction(self, beta, gamma, alpha=None, W=None):
        """Eq. 37 at a given modulus, or at a given observed rate with the modulus unknown.

        Returns
        -------
        dict
            ``drop`` (1 - c at the centre), ``alpha2``, ``eta`` and ``W``.
        """
        if W is None:
            lap, bc, x = self.lap["mass"], self.lap_bc["mass"], alpha**2

            def fun(c):
                r, dr = self.numjac(lambda u: self.rate(u, beta, gamma), c)
                return lap @ c + bc - x * r, lap - x * dr
            c = self._checked(newton(fun, self._isothermal(x), tol=1e-10, damping="monotone"))
        else:
            fun, u0 = self.observed_system(beta, gamma, W)
            u = self._checked(newton(fun, u0, tol=1e-9, damping="monotone"))
            c, x = u[:self.n], float(u[self.n, 0])
        eta = float(self.dm @ self.rate(c, beta, gamma).ravel())     # equals 3 c'(1)/alpha^2 on this scheme
        return {"drop": 1.0 - self._centre_value(c), "alpha2": x, "eta": eta, "W": x * eta}

    def _isothermal(self, x):
        s = np.sqrt(x)
        return (np.exp(s * (self.z_c - 1)) * np.expm1(-2 * s * self.z_c) / np.expm1(-2 * s) / self.z_c).reshape(-1, 1)

    def observed_system(self, beta, gamma, W, border=True):
        """Residual and Jacobian with alpha_l^2 as an extra unknown, and a first guess.

        ``border=False`` drops the derivative with respect to the modulus (a defect for
        the break table of the Jacobian check).
        """
        lap, bc, n, lay, w = self.lap["mass"], self.lap_bc["mass"], self.n, self.layout, self.dm.reshape(1, -1)

        def fun(u):
            c, x = lay.view(u, "pellet"), u[n, 0]
            r, dr = self.numjac(lambda v: self.rate(v, beta, gamma), c)
            res = np.concatenate([lap @ c + bc - x * r, [[x * (w @ r)[0, 0] - W]]])
            jac = (lay.place(lap - x * dr, "pellet", "pellet") + lay.place(csc_array(x * (w @ dr)), "modulus", "pellet")
                   + lay.place(csc_array(w @ r), "modulus", "modulus"))
            return res, (jac + lay.place(csc_array(-r), "pellet", "modulus") if border else jac)
        x0 = x_of_W(W)
        return fun, np.concatenate([self._isothermal(x0), [[x0]]])

    def rise_at(self, Rob, dc_um, D, Phi, sys, rho_c):
        """Centre temperature rise in K at an observed rate (Fig. 9 letters)."""
        b = sys.beta(D)
        return b * sys.T * self.reaction(b, sys.gamma, W=observable(Rob, dc_um, D * Phi, sys, rho_c))["drop"]


def nested_effectiveness(n, a02, a, phi, Phi, flux="face"):
    """Rate over kinetic rate with both diffusion levels resolved on ``n`` by ``n`` cells.

    The polymer shell round the crystallite (radius in units of r_c, 1 to ``phi``) hangs
    on every macro cell; the macro concentration enters each shell through ``shapes_d``.
    One linear system; its exact solution is the product of Eq. 40.  ``flux="cells"``
    reads the flux at the outer face from the last two cells (a defect for the break table).
    """
    z_f, x_f = graded_faces(n), np.linspace(1.0, phi, n + 1)
    lay = BlockLayout({"macro": (n, 1), "micro": (n, n)}, axis=None)
    grad, grad_bc = construct_grad((n, 1), z_f, None, (SYMMETRY, SURFACE_ONE))
    div = construct_div((n, 1), z_f, nu=2)
    # x = 1 (crystallite, Eq. 6): dm/dx = a m, outward normal -x, so dm/dn + a m = 0
    # x = phi (Eq. 7 with M_eq = M_l): m = c, an external vector with coefficient 1
    gs, _, gs_c = construct_grad((n, n), x_f, None, ({"a": 1.0, "b": a, "d": 0.0}, SURFACE_ONE), axis=1,
                                 shapes_d=((n, 1), (n, 1)))
    ds = construct_div((n, n), x_f, nu=2, axis=1)
    outer = np.arange(n) * (n + 1) + n                               # last face of every shell
    if flux == "cells":
        outer = outer - 1
    sink = a02 / Phi * phi**2 / a                                    # eta_s c = phi^2 m'(phi)/a
    jac = (lay.place(div @ grad - sink * gs_c[outer, :], "macro", "macro")
           + lay.place(-sink * gs[outer, :], "macro", "micro")
           + lay.place(ds @ gs, "micro", "micro") + lay.place(ds @ gs_c, "micro", "macro"))
    rhs = np.zeros(lay.size)
    rhs[:n] = -(div @ grad_bc).toarray().ravel()
    u = splu(csc_array(jac)).solve(rhs)
    es_c = phi**2 / a * (gs[outer, :] @ u[n:] + gs_c[outer, :] @ u[:n])
    return float(np.diff(z_f**3) @ es_c)


# ------------------------------------------------------- the growing particle (own balance)
def _band_map(div, face_op):
    """Sparse map from face coefficients k to the banded storage of ``div @ diag(k) @ face_op``.

    Face j lies between the cells j - 1 and j; the first and the last face may also read
    the second cell from the boundary.  Block r of the map gives row r of the storage.
    """
    n = face_op.shape[1]
    inner, outer = div.diagonal(0), div.diagonal(1)                  # of cell j: faces j and j + 1
    left, right = face_op.diagonal(-1), face_op.diagonal(0)          # of face j: cells j - 1 and j
    upper, lower, first, last = (np.zeros(n) for _ in range(4))
    upper[1:], lower[:-1] = outer[:-1] * right[1:], inner[1:] * left[:-1]
    first[1], last[-2] = inner[0] * face_op.diagonal(1)[0], outer[-1] * face_op.diagonal(-2)[-1]
    band = lambda *d: diags_array([x for x, _ in d], offsets=[o for _, o in d], shape=(n, n + 1))  # noqa: E731
    out = csc_array(vstack([band((upper, 0), (first[1:], -1)),
                            band((inner * right, 0), (outer * left, 1)),
                            band((lower, 1), (last[:-1], 2))]))
    full = div @ face_op                                             # the bands must hold every entry
    if abs((out @ np.ones(n + 1)).sum() - full.sum()) > 1e-9 * abs(full).sum():
        raise ValueError("the operator is not tridiagonal")
    return out


class GrowingParticle:
    """A particle whose shells grow at their own rates, in the catalyst-mass coordinate.

    Parameters
    ----------
    a02, a : float
        alpha_0^2 of the original particle and ``alpha_s^2/3``.
    n : int
        Number of shells (cells in ``y``).
    q : float
        Pore diffusivity of a shell proportional to ``g^q``.
    Bi : float or None
        ``k_s R_c/D_l`` at t = 0, constant Sherwood number; None is ``c = 1`` at the surface.
    s : float
        Storage number ``kappa eps/(1 - eps)``; 0 is the quasi-steady state.
    phi_m : float
        Volume fraction of monomer, ``M MW/(1000 rho_m)`` (in a gas its mole fraction): the
        fluid drawn in to replace the monomer consumed.  Needs ``s > 0`` in the march.
    face : {"mean", "cell"}
        Growth factor on a face: width-weighted mean of the neighbours, or (a defect for
        the break table) the value of the inner cell.
    """

    def __init__(self, a02, a=0.0, n=200, q=0.0, Bi=None, s=0.0, phi_m=0.0, face="mean"):
        self.a02, self.a, self.n, self.q, self.Bi, self.s, self.phi_m, self.face = a02, a, n, q, Bi, s, phi_m, face
        y = self.y_f = graded_faces(n)
        self.y_c, self.h = 0.5 * (y[:-1] + y[1:]), np.diff(y)
        self.dm = np.diff(y**3)
        # y = 0: dc/dy = 0; y = 1: c = c_s, an external value with coefficient 1
        self.grad, _, gb = construct_grad((n, 1), y, self.y_c, (SYMMETRY, SURFACE_ONE), shapes_d=(None, (1, 1)))
        self.div = construct_div((n, 1), y, nu=2)
        self.g_s = float(gb[n, 0])                         # gradient at the surface per unit c_s
        w = self.h[1:] / (self.h[:-1] + self.h[1:])
        self.interp = csc_array(diags_array([np.r_[w, 0.0], np.r_[0.0, 1 - w]], offsets=[-1, 0], shape=(n + 1, n)))
        self.map_grad, self.map_conv = _band_map(self.div, self.grad), _band_map(self.div, self.interp)
        self.div_s = float(self.div[n - 1, n])
        self.last = np.array([self.grad[n, n - 2], self.grad[n, n - 1]])               # surface gradient from the last two cells

    # -- geometry of the grown shells
    def volumes(self, g):
        """Present volume inside every face (original particle = 1)."""
        return np.concatenate([[0.0], np.cumsum(g * self.dm)])

    def conductance(self, g, V):
        """``K = V^(4/3)/(y^4 g) g^q`` on the faces; the resistance ``g^(1-q)`` is averaged."""
        r = g ** (1.0 - self.q)
        rf = np.empty(self.n + 1)
        if self.face == "cell":
            rf[1:], rf[0] = r, r[0]
        else:
            h = self.h
            rf[1:-1] = (h[:-1] * r[:-1] + h[1:] * r[1:]) / (h[:-1] + h[1:])
            rf[0], rf[-1] = r[0], r[-1] + (r[-1] - r[-2]) * h[-1] / (h[-1] + h[-2])
        K = np.empty(self.n + 1)
        K[1:] = V[1:] ** (4.0 / 3.0) / self.y_f[1:] ** 4 / rf[1:]
        K[0] = 1.0                                                   # face of zero area
        return K

    def film(self, V):
        """``Bi V^(1/3)``: Eq. 3a with k_s ~ 1/R_l."""
        return self.Bi * np.cbrt(V[-1])

    def surface(self, c, K, V):
        """Surface concentration from ``K dc/dy = Bi V^(1/3) (1 - c)``."""
        if self.Bi is None:
            return 1.0
        B = self.film(V)
        return (B - K[-1] * (self.last @ c[-2:])) / (B + K[-1] * self.g_s)

    # -- quasi-steady state
    def steady(self, g, flow=None):
        """Concentration for given growth factors; linear, so the film scales the solution."""
        V, e = self.volumes(g), eta_s(np.cbrt(g), self.a)
        K = self.conductance(g, V)
        ab = (self.map_grad @ K).reshape(3, self.n)
        b_s = self.div_s * K[-1] * self.g_s
        if flow is not None:
            ab, b_s = ab + (self.map_conv @ flow).reshape(3, self.n), b_s + self.div_s * flow[-1]
        ab[1] -= self.a02 * e
        rhs = np.zeros(self.n)
        rhs[-1] = -b_s
        c = solve_banded((1, 1), ab, rhs)
        if self.Bi is not None:
            B = self.film(V)
            c = c * B / (B + K[-1] * (self.g_s + self.last @ c[-2:]))
        return c, e

    def replaced_liquid(self, rate):
        """Inflow velocity (over D_l) through the faces that replaces the consumed monomer."""
        F = np.zeros(self.n + 1)
        F[1:] = self.phi_m * self.a02 * np.cumsum(rate * self.dm) / (3.0 * self.y_f[1:] ** 2)
        return F

    def start(self):
        """Quasi-steady concentration of the original particle, with the monomer flow if kept."""
        g = np.ones(self.n)
        c, e = self.steady(g)
        if self.phi_m == 0.0:
            return c
        for _ in range(200):
            new, _ = self.steady(g, self.replaced_liquid(e * c))
            if np.abs(new - c).max() < 1e-11:   # round-off floor of the graded grid: about 2e-12
                return new
            c = new
        raise RuntimeError("the starting state with the monomer flow did not converge")

    def rate0(self):
        """E(0): rate over kinetic rate of the original particle."""
        return float(self.dm @ (eta_s(1.0, self.a) * self.start()))

    def rate_of(self, g):
        """Quasi-steady E for given growth factors."""
        c, e = self.steady(g)
        return float(self.dm @ (e * c))

    def slope(self, h=1e-4, uniform=False):
        """Quasi-steady dE/dtau at t = 0 by a central difference along dg = eta_s c dtau."""
        c, e = self.steady(np.ones(self.n))
        d = np.full(self.n, self.dm @ (e * c)) if uniform else e * c
        return (self.rate_of(1 + h * d) - self.rate_of(1 - h * d)) / (2 * h)

    # -- marches in tau = k_g t
    def march(self, T, start=None):
        """Integrate to ``tau = T``; returns ``rate(tau)`` and ``volume(tau)`` as functions.

        Raises ``ValueError`` for ``phi_m`` without storage: the monomer flow needs ``s > 0``.
        """
        if self.s == 0.0 and self.phi_m != 0.0:
            raise ValueError("phi_m needs s > 0 in the march: pass s=storage_number(sys)")
        if self.s == 0.0:
            def rhs(t, g):
                c, e = self.steady(g)
                return e * c
            o = solve_ivp(rhs, (0.0, T), np.ones(self.n), method="DOP853", rtol=1e-8, atol=1e-10, dense_output=True)
            rate = lambda t: self.rate_of(o.sol(t))                          # noqa: E731
            volume = lambda t: float(self.dm @ o.sol(t))                     # noqa: E731
        else:
            c0 = self.start() if start is None else np.full(self.n, start)
            y0 = np.column_stack([c0, np.ones(self.n)]).ravel()              # (n, 2) = (g c, g), interleaved
            o = solve_ivp(self._rhs, (0.0, T), y0, method="LSODA", jac=self._jac, lband=2, uband=3,
                          rtol=1e-7, atol=1e-9, dense_output=True)

            def rate(t):
                u = o.sol(t).reshape(-1, 2)
                return float(self.dm @ (eta_s(np.cbrt(u[:, 1]), self.a) * u[:, 0] / u[:, 1]))
            volume = lambda t: float(self.dm @ o.sol(t).reshape(-1, 2)[:, 1])  # noqa: E731
        if not o.success:
            raise RuntimeError(o.message)
        return rate, volume

    def _split(self, u):
        g = u[1::2]
        c = u[0::2] / g
        V, e = self.volumes(g), eta_s(np.cbrt(g), self.a)
        K = self.conductance(g, V)
        # inflow through the faces: pores of the new polymer, plus the liquid that replaces monomer
        F = (1.0 + self.phi_m / self.s) * self.volumes(e * c)
        F[1:] /= 3.0 * self.y_f[1:] ** 2
        return c, g, e, K, F, self.surface(c, K, V), V

    def _rhs(self, t, u):
        c, g, e, K, F, c_s, _ = self._split(u)
        k = K / (self.s * self.a02)
        flux = k * (self.grad @ c) + F * (self.interp @ c)
        flux[-1] += (k[-1] * self.g_s + F[-1]) * c_s
        out = np.empty_like(u)
        out[0::2], out[1::2] = self.div @ flux - e * c / self.s, e * c
        return out

    def _jac(self, t, u):
        """Banded Jacobian of the local terms (volumes and K lagged): LSODA only iterates with it."""
        c, g, e, K, F, _, V = self._split(u)
        k = K / (self.s * self.a02)
        L = (self.map_grad @ k + self.map_conv @ F).reshape(3, self.n)
        L[1] -= e / self.s
        if self.Bi is not None:                                      # c_s follows the last two cells
            f = -self.div_s * (k[-1] * self.g_s + F[-1]) * K[-1] / (self.film(V) + K[-1] * self.g_s)
            L[2, -2] += f * self.last[0]
            L[1, -1] += f * self.last[1]
        J = np.zeros((6, 2 * self.n))                                # J[i - j + 3, j]
        up, mid, lo = L                                              # columns: d(cell k - 1, k, k + 1)/dc_k
        J[1, 0::2], J[3, 0::2], J[5, 0::2] = up / g, mid / g, lo / g
        J[0, 1::2], J[2, 1::2], J[4, 1::2] = -up * c / g, -mid * c / g, -lo * c / g
        J[4, 0::2], J[3, 1::2] = e / g, -e * c / g
        return J


class ShellSolution:
    """Second route: literal shells with true radii and the exact sinh solution in each.

    No mapped coordinate, no grid inside a shell and no pymrm.  With ``u = r c`` the
    concentration of a shell obeys ``u'' = k^2 u``, ``k^2 = alpha_0^2 eta_s/g``; ``u`` and
    ``u'`` are continuous, which gives a tridiagonal system for ``u`` at the shell radii.
    """

    def __init__(self, a02, a, N):
        self.a02, self.a = a02, a
        self.dm = np.diff(graded_faces(N) ** 3)

    def shell_rates(self, g):
        """Mean of eta_s c in every shell."""
        r = np.concatenate([[0.0], np.cbrt(np.cumsum(g * self.dm))])
        k = np.sqrt(self.a02 * eta_s(np.cbrt(g), self.a) / g)
        x = k * np.diff(r)
        co, cs = k / np.tanh(x), k / np.sinh(x)
        N = len(g)
        ab, b = np.zeros((3, N)), np.zeros(N)                        # unknown u at r_1 .. r_N
        ab[1, :-1], ab[1, -1], b[-1] = co[:-1] + co[1:], 1.0, r[-1]  # c = 1 at the surface
        ab[0, 1:], ab[2, :-2] = -cs[1:], -cs[1:-1]
        u = np.concatenate([[0.0], solve_banded((1, 1), ab, b)])
        flux = np.concatenate([[0.0], r[1:] * (co * u[1:] - cs * u[:-1]) - u[1:]])      # r^2 c'
        return 3.0 * np.diff(flux) / (self.a02 * self.dm)

    def rates(self, taus):
        """E at the times ``taus``."""
        o = solve_ivp(lambda t, g: self.shell_rates(g), (0.0, max(taus)), np.ones(len(self.dm)), method="DOP853",
                      t_eval=taus, rtol=1e-9, atol=1e-10)
        if not o.success:
            raise RuntimeError(o.message)
        return np.array([self.dm @ self.shell_rates(g) for g in o.y.T])


def uniform_growth(a02, a, taus):
    """The paper's own picture (Eqs. 31, 38, 42): one growth factor; returns (Phi^3, E)."""
    E = lambda G: eta_s(np.cbrt(G), a) * eta_l(a02 * eta_s(np.cbrt(G), a) / np.cbrt(G))  # noqa: E731
    o = solve_ivp(lambda t, G: [E(G[0])], (0.0, max(taus)), [1.0], method="DOP853", t_eval=taus, rtol=1e-12, atol=1e-12)
    if not o.success:
        raise RuntimeError(o.message)
    return o.y[0], np.array([E(G) for G in o.y[0]])


def loss(rate, E0, T, t0=1e-3, back=True, n_scan=140):
    """Deepest point of ``rate/E0`` after the start and the return to 1.

    The scan in log tau must show exactly one interior minimum (one sign change of the
    differences from falling to rising); a bounded search then refines it.

    Returns
    -------
    tuple
        Minimum of E/E0, its tau, and the tau of the return (nan if not requested).  When
        the scan holds no interior minimum the first entry is the smallest scanned value.
    """
    L = np.linspace(np.log10(t0), np.log10(T), n_scan)
    v = np.array([rate(10**x) for x in L]) / E0
    d = np.diff(v)
    j = np.where((d[:-1] < 0) & (d[1:] >= 0))[0] + 1
    if len(j) == 0:
        return float(v.min()), np.nan, np.nan
    if len(j) > 1:
        raise RuntimeError(f"{len(j)} interior minima")
    j = j[0]
    m = minimize_scalar(lambda x: rate(10**x) / E0, bounds=(L[j - 1], L[j + 1]), method="bounded",
                        options={"xatol": 1e-6})
    if not back or m.fun >= 1 or v[-1] <= 1:
        return float(m.fun), 10**m.x, np.nan
    return float(m.fun), 10**m.x, 10 ** brentq(lambda x: rate(10**x) / E0 - 1, m.x, L[-1], xtol=1e-9)


def smallest(rate, E0, lo=1e-2, hi=10**2.4, n_scan=300):
    """Smallest E/E0 on a fixed window of tau: above 1 means no loss there."""
    return min(rate(t) for t in np.geomspace(lo, hi, n_scan)) / E0


# ------------------------------------------------------------- slope at t = 0, closed form
def _slope_integrals(al, q=0.0):
    c = lambda y: np.sinh(al * y) / (y * np.sinh(al)) if y > 1e-6 else al / np.sinh(al)      # noqa: E731

    def cy(y):
        t = al * y
        if t < 1e-3:
            return al**3 * y * (1 + t * t / 10) / 3 / np.sinh(al)
        return (t * np.cosh(t) - np.sinh(t)) / (y * y * np.sinh(al))
    opt = dict(epsabs=1e-15, epsrel=1e-12, limit=400)
    I1 = quad(lambda y: y * y * cy(y) ** 2 * c(y) * (4 / 3 * eta_l((al * y) ** 2) - 1 + q), 0, 1, **opt)[0]
    I2 = quad(lambda y: y * y * c(y) ** 3, 0, 1, **opt)[0]
    return 3 / al**2 * I1, I2


def slope_shells(al, a=0.0, q=0.0):
    """dE/dtau at t = 0 when every shell grows at its own rate (envelope theorem)."""
    I1, I2 = _slope_integrals(al, q)
    return I1 - a * I2


def slope_uniform(al, a=0.0):
    """dE/dtau at t = 0 for one growth factor: Eq. 42 differentiated along Eq. 38."""
    E = eta_l(al * al)
    # d eta_l/d ln(alpha^2)
    d = 1.5 / al * (1 / np.tanh(al) - al / np.sinh(al) ** 2) - E
    return E * (-a / 3 * E - d * (1 + a) / 3)


def micro_limit():
    """(a, alpha_0): the micro resistance above which the initial slope is negative for every size."""
    f = lambda al: -np.divide(*_slope_integrals(al))                 # noqa: E731
    v = np.diff([f(x) for x in np.linspace(0.3, 2.7, 25)])
    if (np.diff(np.sign(v)) != 0).sum() != 1:
        raise RuntimeError("more than one turning point")
    m = minimize_scalar(f, bounds=(0.3, 2.7), method="bounded", options={"xatol": 1e-9})
    return -m.fun, m.x


# ------------------------------------------------------------------------------ studies
# Each study returns the values of its claims.  A break row calls the same study with one
# argument changed, so the check and its defect share every line.
A60 = 118.8            # alpha_0^2: propylene slurry, d_c 60 um, D_l 1e-6, k_p C* 13.2 1/s
EPS = 0.4              # porosity of catalyst and product, CHOSEN ("0.4 or less", p. 2940)
RHOS = (1.83, 2.0, 2.07)
_CACHE = {}


def alpha02(dc_um, kC, D):
    """alpha_0^2 of the original particle."""
    return (dc_um * 0.5e-4) ** 2 * kC / D


def k_growth(kC, sys=TABLE1["PPs"], eps=EPS):
    """k_g, 1/s: growth rate of a shell at the surface concentration."""
    return kC * sys.kappa / (1.0 - eps)


def storage_number(sys=TABLE1["PPs"], eps=EPS):
    """s = kappa eps/(1 - eps)."""
    return sys.kappa * eps / (1.0 - eps)


def monomer_fraction(sys=TABLE1["PPs"]):
    """Volume fraction of liquid monomer in the pores, M MW/(1000 rho_m)."""
    return sys.M * sys.MW / (1000.0 * sys.rho_m)


def run(T=1000.0, start=None, **kw):
    """March one particle (cached inside this process): (E0, rate, volume)."""
    key = (T, start, tuple(sorted(kw.items())))
    if key not in _CACHE:
        p = GrowingParticle(**kw)
        _CACHE[key] = (p.rate0(),) + p.march(T, start)
    return _CACHE[key]


def loss_of(T=1000.0, start=None, t0=1e-3, back=True, **kw):
    """:func:`loss` of one particle."""
    E0, rate, _ = run(T, start, **kw)
    return loss(rate, E0, T, t0, back)


def smallest_of(**kw):
    """:func:`smallest` of one particle, tau 0.01 to 251."""
    E0, rate, _ = run(260.0, **kw)
    return smallest(rate, E0)


def no_loss_at(params, lo, hi, n=200, xtol=2e-4):
    """Parameter value at which the interior minimum of E/E0 reaches 1."""
    def f(x):
        m, t, _ = loss_of(T=40.0, t0=1e-4, back=False, n=n, **params(x))
        return m - 1.0 if np.isfinite(t) else 0.01
    r = find_roots(f, lo, hi, n_scan=6, xtol=xtol)
    if len(r["roots"]) != 1 or r["failed"]:
        raise RuntimeError(f"expected one limit on [{lo}, {hi}]: {r['message']}")
    return r["roots"][0]


def study_table(D_s_max=1e-6, D_slurry=1e-5, ke_PPg=2.6e-4):
    """C1, C2: bounds from Eqs. 21, 30 and 38 with Table I."""
    g = TABLE1["PPg"]
    beta = lambda D: g.dH * D * g.M * 1e-3 / (ke_PPg * g.T)          # noqa: E731
    # smallest beta that the rounding of the printed entries allows; D_l is an exact range end
    low = lambda D: 24750.0 * D * 0.95e-3 / ((ke_PPg + 0.05e-4) * 343.5)  # noqa: E731
    return {"c1_micro_max": max(s.max_rise(D_s_max) for s in TABLE1.values()),
            "c1_macro_PP": TABLE1["PPs"].max_rise(D_slurry), "c1_macro_PE": TABLE1["PEs"].max_rise(D_slurry),
            "c2_beta_hi": beta(1e-3), "c2_beta_lo": beta(1e-4), "c2_beta_hi_least": low(1e-3), "c2_beta_lo_least": low(1e-4)}


def _dec_rms(d):
    return float(np.sqrt(np.mean(np.square(d))))


def fig8_curve(beta, gamma):
    """(alpha_l, eta_l) along the curve, by shooting (beta > 0) or Eq. 42."""
    key = ("fig8", beta, gamma)
    if key not in _CACHE:
        if beta == 0.0:
            a = np.logspace(-2, 3, 400)
            _CACHE[key] = a, eta_l(a * a)
        else:
            z = np.concatenate([np.linspace(-8.0, 10.0, 110), np.geomspace(10.5, 340.0, 50)])
            al, et = np.array([pellet_shot(_centre(x), beta, gamma)[:2] for x in z]).T
            # the shooting stops below the largest alpha_l the reading alpha/3 needs; beyond it
            # the particle reacts in a thin outer layer, so eta_l is proportional to 1/alpha_l
            far = np.geomspace(1.05 * al[-1], 1e3, 60)
            _CACHE[key] = np.r_[al, far], np.r_[et, et[-1] * al[-1] / far]
    return _CACHE[key]


def implied_densities(data, law=eta_l, fig5_rc=0.01, fig6_eta=0.95):
    """rho_c that puts each drawn line of Figs. 5, 6 and 9 to 12 on its equation."""
    out = {}

    def add(fig, curve, slope):
        d = data[fig][data[fig].curve == curve]
        X, Y = d.iloc[:, 1].to_numpy(), d.iloc[:, 2].to_numpy()
        out[fig, curve] = 10 ** np.mean(np.log10(Y / (X * slope)))
    for e in (0.95, 0.5, 0.1):
        add("fig5", f"eta_s={e:g}", (fig5_rc * 1e-4) ** 2 / (10.8 * (1 - e)))
    for r in (0.1, 0.05, 0.01, 0.005):
        add("fig6", f"r_c={r:g}um", (r * 1e-4) ** 2 / (10.8 * (1 - fig6_eta)))
    for d in (100, 60, 20, 5):
        add("fig9", f"d_c={d}um", (d * 0.5e-4) ** 2 / 3.6)           # lines alpha_l = eta_l = 1, so W = 1
    for fig, d in (("fig10", 20), ("fig11", 60), ("fig12", 100)):
        for e in (0.95, 0.9, 0.5, 0.1):
            x = x_of_eta(e, law)
            add(fig, f"eta_l={e:g}", (d * 0.5e-4) ** 2 / 3.6 / (x * law(x)))
    return out


def _maps_fig4(data, fig4_scale, phi_far):
    r = []
    for curve, d in data["fig4"].groupby("curve"):
        phi = np.inf if "inf" in curve else float(curve.split("=")[1])
        r += list(np.log10(d.iloc[:, 2] / eta_s(phi, (fig4_scale * d.iloc[:, 1]) ** 2)))
    return {"c3_fig4_rms": _dec_rms(r), "c3_phi_ratio": eta_s(2.0, 100.0) / eta_s(phi_far, 100.0)}


def _maps_density(data, law, fig5_rc, fig6_eta, fig5_line):
    rho = implied_densities(data, law, fig5_rc, fig6_eta)
    v = np.array([x for (f, _), x in rho.items() if f != "fig5"])
    v5 = np.array([x for (f, _), x in rho.items() if f == "fig5"])

    def level(fig, curve):
        d = data[fig][data[fig].curve == curve]
        return np.mean(np.log10(d.iloc[:, 2].to_numpy() / d.iloc[:, 1].to_numpy()))
    return {"c4_count": len(v), "c4_min": v.min(), "c4_max": v.max(), "c4_spread": v.max() / v.min(),
            "c5_rho_caption": v5.mean() * (0.01 / 0.05) ** 2, "c5_rho_001": v5.mean(),
            "c5_over_005": 10 ** (level(*fig5_line) - level("fig6", "r_c=0.05um")),
            "c5_over_001": 10 ** (level(*fig5_line) - level("fig6", "r_c=0.01um"))}


def _maps_fig7(data, fig7_factor):
    out = {}
    for lab, gam in (("table", None), ("20", 20.0)):
        w = []
        for curve, d in data["fig7"].groupby("curve"):
            s = TABLE1["PEg" if curve.startswith("PE") else "PPg"]
            dc2 = 14400.0 * s.ke * s.T * s.MW * float(curve.split("=")[1]) / (s.dH * (gam or s.gamma) * d.iloc[:, 1])
            w.append(10 ** np.mean(np.log10(fig7_factor * dc2 / (d.iloc[:, 2] * 1e-4) ** 2)))
        out[f"fig7_rho_{lab}_min"], out[f"fig7_rho_{lab}_max"] = min(w), max(w)
    return out


def _maps_fig8(data, gamma8, reading_W, reading_A):
    abscissa = {"W": lambda a, e: a * a * e, "alpha/3": lambda a, e: a / 3, "alpha^2/9": lambda a, e: a * a / 9}
    out = {}
    for lab, beta in (("b0", 0.0), ("b02", 0.2)):
        d = data["fig8"][data["fig8"].curve == ("beta=0" if beta == 0 else "beta=0.2")]
        al, et = fig8_curve(beta, gamma8)
        for key, reading in (("W", reading_W), ("A", reading_A)):
            X = np.log10(abscissa[reading](al, et))
            f = PchipInterpolator(X, np.log10(et), extrapolate=False)
            r = np.log10(d.iloc[:, 2].to_numpy()) - f(np.log10(d.iloc[:, 1].to_numpy()))
            if np.isnan(r).any():
                raise RuntimeError(f"Fig. 8, beta = {beta}: {np.isnan(r).sum()} nodes outside the curve read as {reading}")
            out[f"c6_rms_{key}_{lab}"] = _dec_rms(r)
            out[f"c6_nodes_{lab}"] = len(r)
    return out


def study_maps(data, fig4_scale=1.0, law=eta_l, fig5_rc=0.01, fig6_eta=0.95,
               fig5_line=("fig5", "eta_s=0.95"), gamma8=20.0, reading_W="W",
               reading_A="alpha/3", phi_far=np.inf, fig7_factor=1.0):
    """C3 to C6: the drawn curves against the equations (all figures DIGITISED)."""
    return {**_maps_fig4(data, fig4_scale, phi_far), **_maps_density(data, law, fig5_rc, fig6_eta, fig5_line),
            **_maps_fig7(data, fig7_factor), **_maps_fig8(data, gamma8, reading_W, reading_A)}


def study_heat(delta=1.0, n=200):
    """C7, C8: Eq. 32 at the criterion delta = 1, by finite volumes."""
    p = Pellet(n)
    PP, PE = TABLE1["PPg"], TABLE1["PEg"]
    t = p.heat(delta)
    obs = one_root(lambda x: fk_shot(x)[1] - delta, 1e-3, 1.0)       # delta built with the observed rate (Eq. 36)
    rise = [t * s.T / g for s in (PP, PE) for g in (s.gamma, 20.0)]
    full = [p.heat(delta, s.gamma) * s.T / s.gamma for s in (PP, PE)]
    return {"c7_theta0": t, "c7_over_bound": t / (1.0 / 6.0), "c8_rise_PP": rise[0], "c8_rise_PE": rise[2],
            "c8_rise_least": min(rise + full + [obs * PP.T / PP.gamma]), "c8_rise_obs_PP": obs * PP.T / PP.gamma}


def study_heat_limit(target=2.0):
    """The delta at which Eq. 32 gives ``target`` K, by shooting, and the diameter it allows."""
    f = lambda s: fk_shot(target * s.gamma / s.T)[0]                 # noqa: E731
    d = f(TABLE1["PPg"])
    return {"c8_delta_2K_PP": d, "c8_delta_2K_PE": f(TABLE1["PEg"]), "c8_dc_factor": np.sqrt(d)}


def study_criterion(beta=0.2, gamma=20.0, T=343.0, n=200):
    """C9: the rise at alpha_l = 1, at W = 1 and at W = 1/3 (alpha_l = 1 as Fig. 8 is labelled)."""
    p = Pellet(n)
    r, w = p.reaction(beta, gamma, alpha=1.0), p.reaction(beta, gamma, W=1.0)
    w3 = p.reaction(beta, gamma, W=1.0 / 3.0)
    return {"c9_rise_alpha1": beta * T * r["drop"], "c9_rise_W1": beta * T * w["drop"],
            "c9_rise_W13": beta * T * w3["drop"], "c9_eta_alpha1": r["eta"]}


def rises(Rob, dc_um, rho=2.0, systems=("PPg", "PEg"), n=200):
    """Rise in K at the typical gas points for both ends of the D_l range, Phi_g = 1."""
    p = _CACHE.setdefault(("pellet", n), Pellet(n))
    return {(s, d, D): p.rise_at(Rob, d, D, 1.0, TABLE1[s], rho) for s in systems for d in dc_um for D in TABLE1[s].D_l}


def study_typical(low=400.0, high=4000.0, small=20.0):
    """C10: which typical points exceed the 2.5 K line, for three catalyst densities."""
    lo = [v for r in RHOS for v in rises(low, (small, 60.0, 100.0), r).values()]
    sm = [v for r in RHOS for v in rises(high, (small,), r).values()]
    hi = [v for r in RHOS for v in rises(high, (60.0, 100.0), r).values()]
    top = [v for r in RHOS for v in rises(low, (100.0,), r, ("PPg",)).values()]
    return {"c10_max_small": max(sm), "c10_max_low": max(lo), "c10_min_high": min(hi), "c10_max_high": max(hi),
            "c10_line_lo": min(top), "c10_line_hi": max(top)}


def study_point2(Rob=4000.0, Phi_a=10.0, Phi_b=1.0):
    """C11: point 2 of Fig. 9 at one product D_l Phi_g = 1e-3 and two diffusivities."""
    p, s = _CACHE.setdefault(("pellet", 200), Pellet(200)), TABLE1["PEg"]
    return {"c11_rise_1e4": p.rise_at(Rob, 60.0, 1e-4, Phi_a, s, 2.0), "c11_rise_1e3": p.rise_at(Rob, 60.0, 1e-3, Phi_b, s, 2.0)}


def study_growth_ends(Rob=4000.0):
    """Growth factor Phi_g at which the rise has fallen to 2 K (D_l = 1e-3)."""
    p = _CACHE.setdefault(("pellet", 200), Pellet(200))
    return {f"c10_Phi_2K_{s[:2]}_{d}": one_root(lambda P: p.rise_at(Rob, d, 1e-3, P, TABLE1[s], 2.0) - 2.0, 1.0, 40.0, n_scan=8)
            for s in ("PPg", "PEg") for d in (60, 100)}


def study_nested(a_closed=0.352, flux="face", ns=(20, 40, 80, 160)):
    """C12: both levels resolved against the product of Eq. 40 (a02 118.8, a 0.352, phi = Phi = 2)."""
    r = observed_orders(lambda n: nested_effectiveness(n, A60, 0.352, 2.0, 2.0, flux), ns)
    es = eta_s(2.0, a_closed)
    exact = es * eta_l(A60 / 2.0 * es)
    e = np.abs(np.array(r["values"]) - exact)
    return {"c12_order_min": min(r["orders"]), "c12_order_max": max(r["orders"]), "c12_gap": abs(r["extrapolated"] / exact - 1),
            "c12_product": exact, "table_nested": (r["values"], r["orders"], np.log2(e[:-1] / e[1:]))}


def eta_s_bulk(sys, rho, rc_um=0.1, D_s=1e-8, meq=1.0):
    """Eq. 28 at 4000 g/(g cat h) with ``M_eq = meq M_b``: no macro resistance, an upper bound of eta_s."""
    x = 4000.0 / (meq * sys.M * sys.MW)
    return 1.0 - x * rho * (rc_um * 1e-4) ** 2 / (10.8 * D_s)


def corner(sys, rho, dc_um=60.0, rc_um=0.1, Phi=1.0, D_l=None, D_s=1e-8, meq=1.0, Rob=4000.0):
    """Both levels at an observed rate ``Rob``: Eqs. 23 (thick shell), 40 and 42 solved together.

    With ``b = 3 D_s/r_c^2`` Eq. 23 gives ``eta_s k_p C* = b (1 - eta_s) < b``: the crystallites take
    up monomer no faster than ``b`` times the concentration round them, so the rate has a cap.
    A bound: with constant porosity a particle of original size (``Phi`` = 1) has no shells and eta_s = 1.

    Returns
    -------
    dict
        ``eta_l`` that the rate requires; ``eta_s`` and ``kC`` (k_p C*, 1/s), nan when no k_p C* gives
        the rate; ``cap``, the largest rate in g/(g cat h).
    """
    D = (D_l or sys.D_l[0]) * Phi
    b, m = 3.0 * D_s / (rc_um * 1e-4) ** 2, (dc_um * 0.5e-4) ** 2 * meq / D        # alpha_l^2 = m eta_s k_p C*
    x = x_of_W(observable(Rob, dc_um, D, sys, rho))
    es = 1.0 - x / (m * b)
    ok = es > 0.0
    return {"eta_l": eta_l(x), "eta_s": es if ok else np.nan, "kC": x / (m * es) if ok else np.nan,
            "cap": meq * kinetic_activity(b, rho, sys) * eta_l(m * b)}


def corner_at(kC, sys, rho, dc_um=60.0, rc_um=0.1, D_l=None, D_s=1e-8, meq=1.0):
    """(eta_s, eta_l, observed rate) at a given ``k_p C*``: Eqs. 23 (thick shell), 42 and 40 in turn."""
    es = eta_s(np.inf, (rc_um * 1e-4) ** 2 * kC / (3.0 * D_s))
    el = eta_l((dc_um * 0.5e-4) ** 2 * es * kC * meq / (D_l or sys.D_l[0]))
    return es, el, es * el * meq * kinetic_activity(kC, rho, sys)


KC_TABLE_MAX = 400.0   # 1/s, upper end of k_p C* of Table I (transcribed)


def study_corner(dc_um=60.0, rc_um=0.1, D_gas=1e-4, coupled=True):
    """C13: ethylene gas (D) and slurry (C) at the worst corner of Table I.

    ``coupled=False`` is a defect for the break table: eta_s from Eq. 28 at the bulk concentration.
    """
    D, C = TABLE1["PEg"], TABLE1["PEs"]
    size = dict(dc_um=dc_um, rc_um=rc_um)
    gas = dict(size, D_l=D_gas, meq=0.5)

    def solve(sys, rho, **k):
        r = corner(sys, rho, **k)
        if not coupled:
            e = eta_s_bulk(sys, rho, rc_um, meq=k.get("meq", 1.0))
            r.update(eta_s=e, kC=r["kC"] * r["eta_s"] / e)
        return r
    g = solve(D, 2.0, **gas)
    margin = [r["eta_l"] - r["eta_s"] for r in (solve(D, rho, Phi=Phi, **gas) for rho in RHOS for Phi in (1.0, 10.0))]
    back = corner_at(g["kC"], D, 2.0, **gas)
    e400, g400, r400 = corner_at(KC_TABLE_MAX, D, 2.0, **gas)
    _, s400, q400 = corner_at(KC_TABLE_MAX, C, 2.0, **size)
    return {"c13_both_gas_eta_s": g["eta_s"], "c13_gas_eta_l": g["eta_l"], "c13_both_gas_kC": g["kC"],
            "c13_both_gas_margin": float(np.min(margin)), "c13_identity_eta_s": abs(back[0] / g["eta_s"] - 1),
            "c13_identity_rate": abs(back[2] / 4000.0 - 1),
            "c13_slurry_cap": corner(C, 2.0, **size)["cap"], "c13_slurry_cap_most": max(corner(C, rho, **size)["cap"] for rho in RHOS),
            "c13_400_eta_s": e400, "c13_400_gas_eta_l": g400, "c13_400_slurry_eta_l": s400,
            "c13_400_gas_rate": r400, "c13_400_slurry_rate": q400}


def shells_reference(taus=(10.0, 100.0)):
    """E of the exact-shell route, extrapolated from 100 and 200 shells (second order)."""
    if "shells" not in _CACHE:
        e1, e2 = (ShellSolution(A60, 0.0, N).rates(taus) for N in (100, 200))
        _CACHE["shells"] = e2 + (e2 - e1) / 3.0
    return _CACHE["shells"]


def study_convergence(face="mean", ns=(50, 100, 200), ref_scale=1.0):
    """C14: E at tau 10 and 100 on three grids, and the same ladder at tau = 0 (closed form known)."""
    ref = shells_reference()
    r = observed_orders(lambda n: np.array([run(a02=A60, n=n, face=face)[1](t) for t in (10.0, 100.0)]), ns)
    v = np.array(r["values"])
    self_o = [np.log2(np.abs((v[0] - v[1]) / (v[1] - v[2])))[k] for k in (0, 1)]
    ref_o = np.log2(np.abs((v[:-1] - ref) / (v[1:] - ref)))
    N = 100 * 2 ** np.arange(8)
    err = np.array([abs(GrowingParticle(A60, n=int(m)).rate0() / eta_l(ref_scale * A60) - 1) for m in N])
    o = np.log2(err[:-1] / err[1:])
    return {"c14_order_min": min(self_o), "c14_order_max": max(self_o), "c14_gap": np.abs(v[-1] / ref - 1).max(),
            "c14_start_order_min": o[:5].min(), "c14_start_order_max": o[:5].max(), "c14_start_err": err[-1],
            "table_convergence": (v, self_o, ref_o, N, err, o)}


def _rich(f, ns=(100, 200)):
    a, b = f(ns[0]), f(ns[1])
    return b + (b - a) / 3.0


def study_slope(a02s=(A60, A60 / 10), a_uniform=0.0, face="mean"):
    """C15: initial slopes by finite volumes (extrapolated), shells against uniform growth."""
    sh = [_rich(lambda n: GrowingParticle(x, n=n, face=face).slope()) for x in a02s]
    un = [_rich(lambda n: GrowingParticle(x, a_uniform, n=n, face=face).slope(uniform=True)) for x in a02s]
    closed = [slope_shells(np.sqrt(x)) for x in a02s] + [slope_uniform(np.sqrt(x), a_uniform) for x in a02s]
    return {"c15_shells_max": max(sh), "c15_uniform_min": min(un), "c15_shells_A60": sh[0], "c15_shells_a60": sh[1],
            "c15_uniform_A60": un[0], "c15_uniform_a60": un[1],
            "c15_gap": max(abs(p / c - 1) for p, c in zip(sh + un, closed))}


def study_critical(q=0.0, uniform=False, low=2.6, high=2.8):
    """C16: critical modulus of the quasi-steady slope, no film."""
    al = one_root(lambda x: slope_shells(x, q=q), 1.0, 6.0)
    f = lambda x: GrowingParticle(x * x, q=q).slope(uniform=uniform)  # noqa: E731
    return {"c16_alpha": al, "c16_eta": eta_l(al**2), "c16_W": al**2 * eta_l(al**2), "c16_fv_low": f(low), "c16_fv_high": f(high)}


def study_critical_film(Bi=(80.0, 8.0), q=0.0):
    """C16, printed beside it: the critical modulus with a film (quasi-steady)."""
    return {f"c16_alpha_film{k}": one_root(lambda x: GrowingParticle(x * x, Bi=b, q=q).slope(), 2.0, 7.0, n_scan=12)
            for k, b in zip((80, 8), Bi)}


def study_limits(s=None, Bi=80.0):
    """Parameter values at which the loss vanishes once storage is kept."""
    s = storage_number() if s is None else s
    phi, M0 = monomer_fraction(), TABLE1["PPs"].M          # s and phi_m are proportional to the monomer content
    return {"lim_M_flow": no_loss_at(lambda x: dict(a02=A60, s=s * x / M0, Bi=Bi, phi_m=phi * x / M0), 7.0, 10.0, xtol=1e-3),
            "loss_M9_no_flow": 1.0 - loss_of(a02=A60, s=s * 9.0 / M0, Bi=Bi)[0],
            "lim_alpha_storage": no_loss_at(lambda x: dict(a02=x * x, s=s), 3.0, 5.0),
            "lim_alpha_storage_film": no_loss_at(lambda x: dict(a02=x * x, s=s, Bi=Bi), 3.0, 5.0),
            "lim_q_storage": no_loss_at(lambda x: dict(a02=A60, q=x, s=s), 0.3, 0.62),
            "lim_q_storage_film": no_loss_at(lambda x: dict(a02=A60, q=x, s=s, Bi=Bi), 0.3, 0.6),
            "lim_Dl": no_loss_at(lambda x: dict(a02=A60 / x, s=s, Bi=Bi / x), 2.0, 8.0, xtol=1e-3),
            "lim_kC": no_loss_at(lambda x: dict(a02=x * x, s=s, Bi=Bi), 3.0, 5.0) ** 2 * 1e-6 / (60.0 * 0.5e-4) ** 2,
            "lim_Dl_flow": no_loss_at(lambda x: dict(a02=A60 / x, s=s, Bi=Bi / x, phi_m=phi), 1.5, 5.0, xtol=1e-3)}


def study_loss(tag, a02=A60, kC=13.2, s=0.0, Bi=None, q=0.0, phi_m=0.0, T=1000.0, start=None):
    """C17, C21, C22, C25: depth and length of the loss of one propylene-slurry particle, times in seconds.

    ``d_min`` is the diameter at the minimum over the original one.
    """
    k = k_growth(kC)
    m, t, b = loss_of(T=T, start=start, a02=a02, s=s, Bi=Bi, q=q, phi_m=phi_m)
    E0, _, vol = run(T, start, a02=a02, s=s, Bi=Bi, q=q, phi_m=phi_m)
    return {f"{tag}_min": m, f"{tag}_loss": 1 - m, f"{tag}_back_min": b / k / 60, f"{tag}_d_min": np.cbrt(vol(t)) if np.isfinite(t) else np.nan, f"{tag}_t_min": t / k, f"{tag}_back": b / k, f"{tag}_E0": E0,
            f"{tag}_obs": kinetic_activity(kC) * E0}                      # observed activity at the start


def study_point4(D=1e-6, s=None):
    """C18: W of the paper's point 4 (400 g/g cat h, 60 um) against the limit with storage and film."""
    w = [observable(400.0, 60.0, D, TABLE1["PPs"], r) for r in RHOS]
    x = study_limits(s)["lim_alpha_storage_film"] ** 2
    lim = x * GrowingParticle(x, Bi=80.0).rate0()
    return {"c18_over_limit": min(w) / lim, "c18_W": w[1], "c18_W_limit": lim}


def study_size(kC=(1.32, 13.2), uniform=False):
    """C19: 20 against 100 um, initial rate and mean rate over one hour."""
    out = {}
    for lab, k in zip(("low", "high"), kC):
        T, e0, me = 3600.0 * k_growth(k), [], []
        for d in (20.0, 100.0):
            x = alpha02(d, k, 1e-6)
            e0.append(eta_l(x))
            me.append((uniform_growth(x, 0.0, [T])[0][0] - 1) / T if uniform else (run(T, a02=x)[2](T) - 1) / T)
        out[f"c19_initial_{lab}"], out[f"c19_yield_{lab}"] = e0[0] / e0[1], me[0] / me[1]
        out[f"c19_{lab}"] = out[f"c19_yield_{lab}"] / out[f"c19_initial_{lab}"]
    return out


def study_micro(scale=1.0):
    """C20: largest initial slope over all sizes at two micro resistances."""
    ac, al = micro_limit()

    def top(a):
        f = lambda z: -slope_shells(np.exp(z), a)                    # noqa: E731
        z = np.linspace(np.log(0.3), np.log(30.0), 60)
        v = np.array([f(x) for x in z])
        j = int(np.argsort(v)[0])
        # one turning point inside; the slope tends to -a/3 (small sizes) and to 0 from below (large)
        if (np.diff(np.sign(np.diff(v))) != 0).sum() > 2 or j in (0, len(z) - 1):
            raise RuntimeError("the largest slope is not inside the scan")
        return -minimize_scalar(f, bounds=(z[j - 1], z[j + 1]), method="bounded", options={"xatol": 1e-9}).fun
    return {"c20_a_crit": ac / scale, "c20_alpha": al, "c20_at_012": top(0.12 * scale), "c20_at_005": top(0.05 * scale)}


def study_low_activity(s=None, Bi=80.0, a02=A60 / 10):
    """C21, second part: the low-activity particle with storage, without and with the film."""
    s = storage_number() if s is None else s
    return {"c21_low": smallest_of(a02=a02, s=s), "c21_low_film": smallest_of(a02=a02, s=s, Bi=Bi)}


def study_diffusivity(s=None, Bi=80.0, a02=A60):
    """C23: smallest E/E0 when D_l of a shell rises as g^q, and the quasi-steady flip in q."""
    s = storage_number() if s is None else s
    k = dict(a02=a02, s=s, Bi=Bi)
    return {"c23_q04": smallest_of(q=0.4, **k), "c23_q05": smallest_of(q=0.5, **k)}


def study_q_flip(a02=A60):
    """C23: exponent at which the quasi-steady slope at t = 0 vanishes (no film)."""
    return {"c23_q_flip": one_root(lambda q: GrowingParticle(a02, q=q).slope(), 0.0, 1.0, n_scan=8)}


def study_range(dc_um=60.0):
    """C24: smallest E/E0 inside Table I's D_l range, storage and film at Sh = 2."""
    s, f = storage_number(), (dc_um / 60.0) ** 2
    return {f"c24_Dl{x}": smallest_of(a02=A60 * f / x, s=s, Bi=80.0 / x) for x in (4, 6)}


def study_beyond(q=(0.5, 0.7, 1.0), D=(5.0, 6.0, 8.0, 10.0), kC=(1.5, 1.32, 1.0, 0.66)):
    """Smallest E/E0 with storage and film on the far side of each limit (D in 1e-6 cm2/s, k_p C* in 1/s)."""
    s = storage_number()
    v = ([smallest_of(a02=A60, s=s, Bi=80.0, q=x) for x in q] + [smallest_of(a02=A60 / x, s=s, Bi=80.0 / x) for x in D]
         + [smallest_of(a02=alpha02(60.0, x, 1e-6), s=s, Bi=80.0) for x in kC])
    return {"beyond_min": min(v)}


def study_porosity(eps=0.2, Bi=80.0):
    """The A60 loss with storage and film at another porosity (k_p C* per particle volume kept)."""
    m, t, b = loss_of(T=1500.0, a02=A60, s=storage_number(eps=eps), Bi=Bi)
    return {"por_min": m, "por_back": b / k_growth(13.2, eps=eps)}


def study_storage_cost(s=None):
    """C21: change of the A60 minimum when storage in the pores is kept."""
    s = storage_number() if s is None else s
    return {"c21_gap": abs(loss_of(a02=A60, s=s)[0] - loss_of(a02=A60)[0])}


def study_exact_limits(Phi_power=1.0, a_closed=0.88):
    """Two limits of the finite volumes: uniform growth (Eq. 38) and micro resistance only."""
    g = np.full(200, 27.0)
    u = GrowingParticle(A60).rate_of(g) / eta_l(A60 / 3.0**Phi_power) - 1
    _, _, vol = run(9.2, a02=1e-6, a=0.88)
    tau = lambda G: (1 + a_closed) * (G - 1) - 1.5 * a_closed * (G ** (2 / 3) - 1)      # noqa: E731
    return {"lim_uniform_gap": abs(u), "lim_micro_gap": abs(vol(9.2) / one_root(lambda G: tau(G) - 9.2, 1.0, 40.0) - 1)}


def study_jacobian(border=True):
    """The Jacobian of the pellet with the modulus as unknown against central differences."""
    fun, u = Pellet(40).observed_system(0.2, 20.0, 1.0, border)
    return {"jac_gap": check_jacobian(fun, u)["max_rel_error"]}


# -------------------------------------------------------------------------- check table
def check_values():
    """Every row of data/check_values.csv from this module's functions, by row name.

    The finite-volume values are those of 200 cells, except the rows of Eq. 32 (``fk_*``),
    extrapolated from 100 and 200 cells.  Closed forms and shooting give the other rows.
    """
    o, T1 = {}, TABLE1
    PPs, PPg, PEg = T1["PPs"], T1["PPg"], T1["PEg"]
    for k, c in T1.items():
        o[f"gamma_{k}"], o[f"kappa_{k}"], o[f"dT_micro_max_{k}"] = c.gamma, c.kappa, c.max_rise(c.D_s[1])
        for lab, D in zip(("lo", "hi"), c.D_l):
            o[f"dT_macro_max_{k}_{lab}"], o[f"beta_{k}_{lab}"] = c.max_rise(D), c.beta(D)
    t = study_table()
    o["beta_PPg_lo_corner_min"], o["beta_PPg_hi_corner_min"] = t["c2_beta_lo_least"], t["c2_beta_hi_least"]
    for k in ("PPg", "PEg"):
        o[f"Dl_at_beta_002_{k}"] = 0.02 / T1[k].beta(1.0)
    W_of = lambda x: x * eta_l(x)                                    # noqa: E731
    for e in (0.95, 0.9, 0.5, 0.1):
        o[f"weisz_at_eta_{e:g}"] = W_of(x_of_eta(e))
    for p in (2, 5):
        o[f"etas_fig4_x1_phi{p}"], o[f"etas_fig4_x10_phi{p}"] = eta_s(p, 1.0), eta_s(p, 100.0)
    o["etas_alphas1_inf"], o["etas_fig4_x10_inf"] = eta_s(np.inf, 1 / 3), eta_s(np.inf, 100.0)
    for lab, r in (("rc005", 5e-6), ("rc001", 1e-6)):
        o[f"Ds_over_rhoc_x1000_{lab}_eta95"] = 1000.0 * r * r / (10.8 * 0.05)
    o["fig8_eta_weisz10_beta0"], o["fig8_eta_alpha30_beta0"] = eta_l(x_of_W(10.0)), eta_l(900.0)
    m = minimize_scalar(lambda z: -pellet_shot(_centre(z), 0.2, 20.0)[1], bounds=(-2.0, 5.0), method="bounded", options={"xatol": 1e-9})
    top = pellet_shot(_centre(m.x), 0.2, 20.0)
    o["fig8_max_eta_beta02"], o["fig8_weisz_at_max_beta02"] = top[1], top[2]
    o["fig8_eta_weisz10_beta02"] = pellet_by_shooting(0.2, 20.0, W=10.0)[2]
    for k, c in (("PE", PEg), ("PP", PPg)):
        o[f"dc_eq36_{k}_Rob4000_um"] = 1e4 * np.sqrt(14400 * c.ke * c.T**2 * c.MW / (c.dH * E_ACT / R_GAS * 2.0 * 4000))
    # Eq. 32
    pel = {n: Pellet(n) for n in (100, 200)}
    heat = lambda d, g=np.inf: _rich(lambda n: pel[n].heat(d, g))    # noqa: E731
    t1, d_obs = heat(1.0), one_root(lambda x: fk_shot(x)[1] - 1.0, 1e-3, 1.0)
    d_obs = heat(fk_shot(d_obs)[0])
    lim = study_heat_limit()
    o.update(fk_theta0_delta1=t1, fk_lower_bound=1 / 6, fk_delta_at_theta0_01=fk_shot(0.1)[0], fk_theta0_observable_delta1=d_obs,
             fk_rise_K_PP_observable_delta1=d_obs * PPg.T / PPg.gamma, fk_dc_factor_2K_PP=lim["c8_dc_factor"])
    for k, c in (("PP", PPg), ("PE", PEg)):
        o[f"fk_rise_K_{k}"], o[f"fk_rise_K_{k}_gamma20"] = t1 * c.T / c.gamma, t1 * c.T / 20.0
        o[f"theta01_rise_K_{k}"], o[f"fk_delta_for_2K_{k}"] = 0.1 * c.T / c.gamma, lim[f"c8_delta_2K_{k}"]
        o[f"fk_rise_K_{k}_arrhenius"] = heat(1.0, c.gamma) * c.T / c.gamma
    # Eq. 37 on 200 cells
    P = pel[200]
    o["etal_alpha1_beta0"] = eta_l(1.0)
    for lab, b, g, T in (("b02_g20", 0.2, 20.0, 343.0), ("PPg_hi", PPg.beta(1e-3), PPg.gamma, PPg.T), ("PEg_hi", PEg.beta(1e-3), PEg.gamma, PEg.T)):
        r = P.reaction(b, g, alpha=1.0)
        o[f"rise_alpha1_{lab}_K"], o[f"eta_alpha1_{lab}"] = b * T * r["drop"], r["eta"]
        o[f"rise_weisz1_{lab}_K"] = b * T * P.reaction(b, g, W=1.0)["drop"]
    o["alpha_for_2K_b02_g20"] = one_root(lambda a: 0.2 * 343 * P.reaction(0.2, 20.0, alpha=a)["drop"] - 2.0, 0.1, 1.0, n_scan=8)
    o["bound_rise_beta002_K"] = 0.02 * 343
    for k, Rob, c in (("b", 400.0, "PPg"), ("B", 4000.0, "PPg"), ("d", 400.0, "PEg"), ("D", 4000.0, "PEg")):
        for (_, dc, D), v in rises(Rob, (20.0, 60.0, 100.0), 2.0, (c,)).items():
            o[f"rise_{k}_{dc:.0f}um_Dl{D:.0e}_K"] = v
    p2, ends = study_point2(), study_growth_ends()
    o["point2_rise_Dl1e-4_Phi10_K"], o["point2_rise_Dl1e-3_Phi1_K"] = p2["c11_rise_1e4"], p2["c11_rise_1e3"]
    for k, c in (("B", "PP"), ("D", "PE")):
        for dc in (60, 100):
            o[f"Phi_at_2K_{k}_{dc}um_Dl1e-3"] = ends[f"c10_Phi_2K_{c}_{dc}"]
    o["point2_boundary_DlPhi"] = observable(4000.0, 60.0, 1.0, PEg, 2.0)
    for k, c, meq in (("C", T1["PEs"], 1.0), ("D", PEg, 0.5)):
        for Phi in (1, 10):
            o[f"etas_min_{k}"], o[f"etal_min_{k}_Phi{Phi}"] = eta_s_bulk(c, 2.0, meq=meq), corner(c, 2.0, Phi=Phi, meq=meq)["eta_l"]
    # size at which eta_l equals the upper bound of eta_s (Eq. 28 at the bulk concentration)
    o["dc_equal_resistance_D_um"] = 60.0 * np.sqrt(W_of(x_of_eta(eta_s_bulk(PEg, 2.0, meq=0.5))) / observable(4000.0, 60.0, 1e-4, PEg, 2.0))
    o["nested_eta_A60_phi2_a0352"] = nested_effectiveness(160, A60, 0.352, 2.0, 2.0)
    # slopes and limits at t = 0
    c16, c20 = study_critical(), study_micro()
    o["alpha_crit"], o["etal_at_alpha_crit"], o["weisz_at_alpha_crit"] = c16["c16_alpha"], c16["c16_eta"], c16["c16_W"]
    for lab, x in (("A60", A60), ("a60", A60 / 10)):
        o[f"slope0_{lab}"] = GrowingParticle(x).slope()
        o[f"slope0_uniform_{lab}"] = slope_uniform(np.sqrt(x))
    W4 = observable(400.0, 60.0, 1e-6, PPs, 2.0)
    o["point4_weisz_Dl1e-6"], o["point4_alphasq_Dl1e-6"], o["point4_etal_Dl1e-6"] = W4, x_of_W(W4), eta_l(x_of_W(W4))
    o["slope0_alpha2.6"], o["slope0_alpha2.8"] = c16["c16_fv_low"], c16["c16_fv_high"]
    o["a_crit_any_alpha"], o["alpha_at_a_crit"], o["a_crit_solid_catalyst"] = c20["c20_a_crit"], c20["c20_alpha"], c20["c20_a_crit"] / (1 - EPS)
    o["a_corner_TableI_gas"], o["a_B_rc01"] = 1e-10 * 264.0 / 3e-8, 1e-10 * 105.6 / 3e-8
    o["etas_corner_inf"], o["tau_micro_only_g8_a088"] = eta_s(np.inf, 0.88), 1.88 * 7 - 1.5 * 0.88 * 3
    # growing particles
    k60, T60 = k_growth(13.2), 3600.0 * k_growth(13.2)
    o["alpha0sq_A60"], o["kg_A60_per_s"], o["tau_1h_A60"] = alpha02(60.0, 13.2, 1e-6), k60, T60
    B = dict(a02=alpha02(60.0, 105.6, 1e-4), a=0.352 / (1 - EPS))
    for lab, kw, T in (("A60", dict(a02=A60), T60), ("a60", dict(a02=A60 / 10), T60 / 10), ("x4", dict(a02=4.0), T60 / 10),
                       ("B60g", B, 3600.0 * k_growth(105.6, PPg) / 2)):
        _, rate, vol = run(T, **kw)
        x, a = kw["a02"], kw.get("a", 0.0)
        o[f"E_{lab}_tau0"] = eta_l(x)
        for tau in (1, 10, 100, 500):
            o[f"E_{lab}_tau{tau}"] = rate(float(tau))
        o[f"E_{lab}_tau1h"], o[f"meanE_1h_{lab}"] = rate(T), (vol(T) - 1) / T
        G, E = uniform_growth(x, a, [100.0, T])
        o[f"E_uniform_{lab}_tau100"], o[f"meanE_1h_uniform_{lab}"] = E[0], (G[1] - 1) / T
    E0, rate, vol = run(T60, a02=A60)
    m, t, b = loss_of(T=T60, a02=A60)
    o.update(Emin_A60=m * E0, Emin_over_E0_A60=m, tau_min_A60=t, t_min_A60_s=t / k60, tau_back_A60=b, t_back_A60_s=b / k60, Phi_back_A60=np.cbrt(vol(b)))
    o["Emin_over_E0_a60"] = loss_of(T=T60 / 10, a02=A60 / 10)[0]
    o["Emin_over_E0_B60g"] = loss_of(T=3600.0 * k_growth(105.6, PPg) / 2, **B)[0]
    o["E_discrete_N200_A60_tau10"] = ShellSolution(A60, 0.0, 200).rates([10.0])[0]
    s = storage_number()
    o["storage_PPs"], o["Bi_A60_Sh2"], o["E0_A60_film80"] = s, PPs.D_b / 1e-6, GrowingParticle(A60, Bi=80.0).rate0()
    st = run(a02=A60, s=s)[1]
    for tau in (1, 10, 100, 500):
        o[f"E_storage_A60_tau{tau}"] = st(float(tau))
    o["storage_max_rel_A60"] = max(abs(st(x) / rate(x) - 1) for x in (1.0, 10.0, 100.0, 500.0))
    for lab, kw in (("storage", dict(s=s)), ("film80", dict(Bi=80.0)), ("storage_film80", dict(s=s, Bi=80.0)), ("film8", dict(Bi=8.0)),
                    ("q0.4", dict(q=0.4)), ("storage_startfull", dict(s=s, start=1.0))):
        m, t, b = loss_of(a02=A60, **kw)
        o[f"Emin_over_E0_A60_{lab}"], o[f"tau_min_A60_{lab}"], o[f"tau_back_A60_{lab}"], o[f"t_back_A60_{lab}_s"] = m, t, b, b / k60
    m, t, b = loss_of(T=8000.0, a02=330.0, s=s, Bi=80.0)
    for k, v in (("Emin_over_E0", m), ("t_min", t / k60), ("t_back", b / k60)):
        o[f"{k}_high_100um_storage_film80" + ("" if k.startswith("E") else "_s")] = v
    for lab, kw in (("a60_storage", dict(a02=A60 / 10, s=s)), ("Dl1e-5_storage_film8", dict(a02=A60 / 10, s=s, Bi=8.0))):
        E0, r1, _ = run(260.0, **kw)
        o[f"E_tau1_over_E0_{lab}"] = r1(1.0) / E0
    f16, lims = study_critical_film(), study_limits()
    o["alpha_crit_Bi80"], o["alpha_crit_Bi8"] = f16["c16_alpha_film80"], f16["c16_alpha_film8"]
    o["q_flip_A60"] = study_q_flip()["c23_q_flip"]
    o["Bi_flip_A60"] = one_root(lambda z: GrowingParticle(A60, Bi=z).slope(), 2.0, 20.0, n_scan=8)
    o["q_limit_A60_storage"], o["q_limit_A60_storage_film80"] = lims["lim_q_storage"], lims["lim_q_storage_film"]
    for lab, key, Bi in (("storage", "lim_alpha_storage", None), ("storage_film80", "lim_alpha_storage_film", 80.0)):
        o[f"alpha_limit_{lab}"] = al = lims[key]
        o[f"weisz_limit_{lab}"] = al**2 * GrowingParticle(al**2, Bi=Bi).rate0()
    o["Dl_limit_A60_storage_film_1e-6"] = lims["lim_Dl"]
    q, d = study_diffusivity(), study_range()
    o["floor_storage_film_q0.4"], o["floor_storage_film_q0.5"] = q["c23_q04"], q["c23_q05"]
    o["floor_storage_film_Dl4e-6"], o["floor_storage_film_Dl6e-6"] = d["c24_Dl4"], d["c24_Dl6"]
    o["floor_storage_film_Dl6e-6_100um"] = study_range(100.0)["c24_Dl6"]
    o["floor_storage_film_a60"] = study_low_activity()["c21_low_film"]
    o["floor_storage_film_Bi8"], o["floor_A60_storage_x10"] = smallest_of(a02=A60, s=s, Bi=8.0), smallest_of(a02=A60, s=10 * s)
    for lab, kC in (("low", 1.32), ("high", 13.2)):
        T = 3600.0 * k_growth(kC)
        for dc in (20.0, 100.0):
            x = alpha02(dc, kC, 1e-6)
            o[f"E0_{lab}_{dc:.0f}um"], o[f"meanE_1h_{lab}_{dc:.0f}um"] = eta_l(x), (run(T, a02=x)[2](T) - 1) / T
    E0, rate, _ = run(T60, a02=330.0)
    m, t, b = loss_of(T=T60, a02=330.0)
    o["Emin_over_E0_high_100um"], o["t_min_high_100um_s"], o["t_back_high_100um_s"] = m, t / k60, b / k60
    o["E1h_over_E0_high_100um"] = rate(T60) / E0
    return o

"""Oxygen exchange of a ceria cylinder: diffusion in the solid, a rate at its surface, and the gas around it.

The page's functions for Ackermann, Scheffe and Steinfeld (2014), J. Phys. Chem. C 118, 5216-5225 (A),
Knoblauch et al. (2015), Phys. Chem. Chem. Phys. 17, 5849-5860 (K) and Ji et al. (2016), Phys. Chem. Chem.
Phys. 18, 21554-21561 (J). Units: cm, s, K; oxygen pressure in atm; ``delta`` is the number of oxygen
vacancies per cerium atom.

The balance is ``d(delta)/dt = div(D grad delta)`` with ``D = Z c^(m-1) / delta^m`` and ``c = 0.015``
(``m = 1`` is A Eq. 7). With ``w = delta / c`` it reads ``dw/dt = (Z/c) lap(phi(w))``, where
``phi' = w^-m``: the operators are constant and the nonlinearity sits in ``phi``.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import j0, j1, jn_zeros, roots_jacobi

from pymrm import construct_div, construct_grad, newton
from pymrm.checks import find_roots

R_GAS = 8.314            # J/(mol K), A p. 5218
D0_CM2_S = 3.0888e4      # cm2/s, A p. 5222, caption of Fig. 8
EA_J_MOL = 344.56e3      # J/mol, A p. 5222
Z_PRINTED = 8.07e-5 / 60.0   # cm2/s at 1723 K, A p. 5221 (printed 8.07e-5 cm2/min)
C_REF = 0.015            # reference delta of the laws D = Z c^(m-1)/delta^m
P_REF = 1.31e-3          # atm, reference pressure of the surface rate k = k1 (p/P_REF)^n
M_CEO2 = 172.115         # g/mol
EQ15 = {1673.0: (0.2105, 2.613), 1723.0: (0.2168, 2.4585),
        1773.0: (0.2231, 2.304), 1823.0: (0.2295, 2.1495)}   # A p. 5219, Eq. 15


# ---------------------------------------------------------------- printed laws

def z_arrhenius(T, d0=D0_CM2_S, ea=EA_J_MOL):
    """Fitted factor ``Z(T) = D delta`` of A Eq. 7, cm2/s."""
    return d0 * np.exp(-ea / (R_GAS * T))


def eq15_constants(T):
    """Constants ``(a, b)`` of A Eq. 15 at ``T``, linear in ``T`` between the printed temperatures."""
    Ts = sorted(EQ15)
    if not Ts[0] <= T <= Ts[-1]:
        raise ValueError(f"A Eq. 15 covers {Ts[0]:.0f} to {Ts[-1]:.0f} K, not {T:.0f} K")
    return tuple(float(np.interp(T, Ts, [EQ15[t][i] for t in Ts])) for i in (0, 1))


def delta_eq(p, T=1723.0):
    """Equilibrium ``delta`` at the oxygen pressure ``p`` (atm), A Eq. 15."""
    a, b = eq15_constants(T)
    return 10.0 ** -(a * np.log10(p) + b)


def p_eq(delta, T=1723.0):
    """Oxygen pressure (atm) in equilibrium with ``delta``, the inverse of A Eq. 15."""
    a, b = eq15_constants(T)
    return 10.0 ** (-(np.log10(delta) + b) / a)


def k_ji(p):
    """Surface rate of J Eq. 11 at 1400 degC, cm/s (measured for 5e-5 to 1e-2 atm)."""
    return 10.0 ** (0.84 * np.log10(p) - 0.99)


# ---------------------------------------------------------------- laws and pieces

@dataclass(frozen=True)
class Law:
    """Diffusion and surface step of one reading.

    ``z`` in cm2/s (``inf``: no resistance in the solid), ``m`` the exponent in ``D = z c^(m-1)/delta^m``,
    ``k1`` in cm/s at ``P_REF`` (``inf``: surface at equilibrium), ``n`` the exponent of the oxygen pressure.
    """

    z: float = Z_PRINTED
    m: float = 1.0
    k1: float = np.inf
    n: float = 0.0

    def rate(self, p):
        """Surface rate ``k`` (cm/s) at the oxygen pressure ``p`` (atm)."""
        if np.isinf(self.k1):
            return np.full_like(np.asarray(p, float), np.inf)
        return self.k1 * (np.asarray(p, float) / P_REF) ** self.n


@dataclass(frozen=True)
class Piece:
    """Solid cylinder with radius and full length in cm."""

    radius: float
    length: float

    @property
    def v_over_s(self):
        """Volume over surface, cm."""
        return 1.0 / (2.0 / self.radius + 2.0 / self.length)


LARGE = Piece(1.095 / 2, 0.72)      # A Table 1
SMALL = Piece(0.62 / 2, 0.35)       # A Table 1
STRUT = Piece(0.02, 0.08)           # A Fig. 11: d = 0.4 mm, L = 2 d
PARTICLE = Piece(5e-4, 1e-3)        # A Fig. 11: d = 10 um, L = d
PELLET = Piece(1.344 / 2, 0.105)    # K Table 1


@dataclass(frozen=True)
class Gas:
    """Gas read from a figure: the equilibrium ``delta`` runs in straight lines between ``(t, eq)`` (s, -).

    After the last point it is constant. The oxygen pressure for the surface rate follows from A Eq. 15;
    ``p_end`` (atm), when given, scales it so that the last point has this printed pressure.
    """

    t: tuple
    eq: tuple
    T: float = 1723.0
    p_end: float | None = None

    def delta(self, t):
        """Equilibrium ``delta`` at the times ``t`` (s)."""
        return np.interp(t, self.t, self.eq)

    def pressure(self, t):
        """Oxygen pressure (atm) at the times ``t``."""
        shift = 1.0 if self.p_end is None else delta_eq(self.p_end, self.T) / self.eq[-1]
        return p_eq(self.delta(t) * shift, self.T)

    @property
    def knots(self):
        """Times (s) at which the lines meet."""
        return tuple(x for x in self.t if x > 0)


@dataclass(frozen=True)
class LaggedGas:
    """Gas switched from ``p0`` to ``p1`` (atm) that follows with the time constant ``lag`` (s).

    The equilibrium ``delta`` is a power law of the pressure through the two values ``eq0`` and ``eq1``.
    ``lag = 0`` is a jump.
    """

    eq0: float
    eq1: float
    p0: float
    p1: float
    lag: float = 0.0
    knots = ()

    def pressure(self, t):
        """Oxygen pressure (atm) at the times ``t`` (s)."""
        t = np.asarray(t, float)
        left = np.zeros_like(t) if self.lag == 0 else np.exp(-t / self.lag)
        return self.p1 + (self.p0 - self.p1) * left

    def delta(self, t):
        """Equilibrium ``delta`` at the times ``t`` (s)."""
        a = np.log(self.eq0 / self.eq1) / np.log(self.p1 / self.p0)
        return self.eq1 * (self.pressure(t) / self.p1) ** -a


# codehealth: allow params -- a step rule with its three constants
def time_steps(t_end, dt0, growth, dt_max, knots=()):
    """Step times from 0 to ``t_end``: steps grow from ``dt0`` by ``growth`` to ``dt_max`` and land on ``knots``."""
    stops = sorted({float(k) for k in knots if 0.0 < k < t_end} | {float(t_end)})
    t, dt, out = 0.0, float(dt0), [0.0]
    for stop in stops:
        while stop - t > 1e-9 * stop:
            left = stop - t
            h = left if left <= dt else (left / 2 if left < 2 * dt else dt)
            t = stop if h == left else t + h
            out.append(t)
            dt = min(dt * growth, dt_max)
    return np.array(out)


# ---------------------------------------------------------------- the pymrm model

class CylinderModel:
    """Finite cylinder on ``(n_r, n_x, n_case)`` cells: half length by symmetry, one gas, several laws at once.

    The last axis holds independent cases (laws) that share the piece, the gas and the time steps, so one
    Newton solve advances them together. ``axial_factor`` multiplies the axial operator (1; a defect otherwise).
    """

    # codehealth: allow params -- the discretisation of one piece
    def __init__(self, piece, laws, n=(14, 14), stretch=1.5, axial_factor=1.0):
        self.piece, self.laws = piece, tuple(laws)
        self.shape = (*n, len(self.laws))
        nr, nx, nc = self.shape
        # faces, closer together towards the surface; x = 0 is the mid-plane of the cylinder
        self.r_f = piece.radius * (1 - (1 - np.linspace(0, 1, nr + 1)) ** stretch)
        self.x_f = piece.length / 2 * (1 - (1 - np.linspace(0, 1, nx + 1)) ** stretch)
        self.vol = np.diff(self.r_f ** 2)[:, None] * np.diff(self.x_f)[None, :]
        self.vol = self.vol / self.vol.sum()
        self.z = np.array([law.z for law in self.laws]) / C_REF
        self.m = np.array([law.m for law in self.laws])
        self.at_eq = np.array([np.isinf(law.k1) for law in self.laws])
        self.lap = 0.0
        self.faces = []
        for axis, (f, nu, factor) in enumerate(((self.r_f, 1, 1.0), (self.x_f, 0, axial_factor))):
            # left end: d(phi)/dn = 0 (axis, mid-plane); right end: phi = phi_s, an external vector
            bc = ({"a": 1, "b": 0, "d": 0}, {"a": 0, "b": 1, "d": 1})
            s_shape = tuple(1 if a == axis else q for a, q in enumerate(self.shape))
            grad, _, grad_s = construct_grad(self.shape, f, bc=bc, axis=axis, shapes_d=(None, s_shape))
            div = construct_div(self.shape, f, nu=nu, axis=axis) * factor
            self.lap = self.lap + div @ grad
            rows = np.flatnonzero(np.abs(grad_s).sum(axis=1) > 0)      # the surface faces of this end
            self.faces.append(dict(grad=sp.csr_array(grad)[rows, :], into=div @ grad_s, shape=s_shape,
                                   coef=np.asarray(grad_s.sum(axis=1)).ravel()[rows],
                                   z=np.broadcast_to(self.z, s_shape).ravel(),
                                   m=np.broadcast_to(self.m, s_shape).ravel(),
                                   at_eq=np.broadcast_to(self.at_eq, s_shape).ravel()))
        self.z_all = np.broadcast_to(self.z, self.shape).ravel()
        self.m_all = np.broadcast_to(self.m, self.shape).ravel()
        # positions in the stored Laplacian of the diagonal and of the cells next to each surface face
        self.lap.sum_duplicates()               # also sorts the rows of every column
        size = self.z_all.size
        key = np.repeat(np.arange(size), np.diff(self.lap.indptr)) * size + self.lap.indices     # sorted: column, then row

        def place(row, col):
            return np.searchsorted(key, col * size + row)
        self.diag = place(np.arange(size), np.arange(size))
        for face in self.faces:
            into = sp.coo_array(face["into"])
            order = np.argsort(into.col)
            face["cells"], face["into"] = into.row[order], into.data[order]
            face["line"] = np.repeat(np.arange(face["cells"].size), np.diff(face["grad"].indptr))
            face["where"] = place(face["cells"][face["line"]], face["grad"].indices.astype(np.int64))
            face["into_nz"] = face["into"][face["line"]]

    # phi as a function of u = ln(w): phi = u for m = 1, else (exp((1-m) u) - 1)/(1-m)
    @staticmethod
    def _phi(u, m):
        e = 1.0 - m
        return np.where(e == 0.0, u, np.expm1(e * u) / np.where(e == 0.0, 1.0, e))

    def _surface(self, face, phi, w_eq, k):
        """Surface value on each face of one end: -(Z/c) d(phi)/dn = k (w_s - w_eq), and d(phi_s)/d(b)."""
        b = face["grad"] @ phi
        z, a, m = face["z"], face["coef"], face["m"]
        eq, at_eq = np.full(b.shape, w_eq), face["at_eq"]
        kk = np.where(at_eq, 1.0, np.broadcast_to(k, face["shape"]).ravel())
        u = np.where(at_eq, np.log(eq), face.get("last", np.log(eq)))
        for _ in range(60):
            slope = z * a * np.exp((1.0 - m) * u) + kk * np.exp(u)
            step = np.where(at_eq, 0.0, (z * (b + a * self._phi(u, m)) + kk * (np.exp(u) - eq)) / slope)
            u = u - np.clip(step, -1.0, 1.0)
            if np.max(np.abs(step)) < 1e-12:
                break
        else:
            raise RuntimeError("surface value not found")
        face["last"] = u
        slope = z * a * np.exp((1.0 - m) * u) + kk * np.exp(u)
        return self._phi(u, m), np.where(at_eq, 0.0, -z * np.exp((1.0 - m) * u) / slope)

    # codehealth: allow params -- the state of one time step
    def residual(self, u, w_old, dt, w_eq, k):
        """Residual of one implicit Euler step in ``u = ln(delta/c)`` and its exact Jacobian."""
        u = u.ravel()
        phi, w = self._phi(u, self.m_all), np.exp(u)
        s, lap = self.lap @ phi, self.lap.data.copy()
        for face in self.faces:
            phi_s, slope = self._surface(face, phi, w_eq, k)
            s[face["cells"]] += face["into"] * phi_s
            # the surface value follows the cells of its own line: d(phi_s)/d(phi) = slope * grad
            lap[face["where"]] += face["into_nz"] * slope[face["line"]] * face["grad"].data
        jac = sp.csc_array((-dt * self.z_all[self.lap.indices] * lap
                            * np.repeat(np.exp((1.0 - self.m_all) * u), np.diff(self.lap.indptr)),
                            self.lap.indices, self.lap.indptr), shape=self.lap.shape)
        jac.data[self.diag] += w
        return w - w_old - dt * self.z_all * s, jac

    def mean(self, w):
        """Volume average of ``delta`` for each case."""
        return C_REF * np.einsum("ij,ijc->c", self.vol, w.reshape(self.shape))

    def march(self, delta0, gas, times):
        """Implicit Euler through ``times`` (s); returns the mean ``delta``, shape ``(len(times), n_case)``."""
        w = np.full(self.z_all.size, delta0 / C_REF)
        for face in self.faces:
            face.pop("last", None)
        out = [self.mean(w)]
        eqs = gas.delta(times) / C_REF
        ks = np.array([law.rate(gas.pressure(times)) for law in self.laws]).T
        for i in range(1, len(times)):
            res = newton(self.residual, np.log(w), args=(w, times[i] - times[i - 1], eqs[i], ks[i]), tol=1e-9)
            if not res.success:
                raise RuntimeError(f"step {i} did not converge: {res.message}")
            w = np.exp(res.x)
            out.append(self.mean(w))
        return np.array(out)

    def curve(self, delta0, gas, times):
        """Mean ``delta`` extrapolated from steps ``dt`` and ``dt/2`` (twice the fine value minus the coarse one)."""
        fine = np.sort(np.concatenate([times, 0.5 * (times[1:] + times[:-1])]))
        return 2.0 * self.march(delta0, gas, fine)[::2] - self.march(delta0, gas, times)


# ---------------------------------------------------------------- no resistance in the solid

# codehealth: allow params -- one run: piece, law, start, gas and times
def surface_only(piece, law, delta0, gas, times, nodes=8):
    """Mean ``delta`` when only the surface step resists: ``d(mean)/dt = -k(t) (S/V) (mean - eq(t))``.

    The exact solution with its two integrals by Gauss-Legendre quadrature on every interval of ``times``.
    """
    x, wg = np.polynomial.legendre.leggauss(nodes)
    x, wg = 0.5 * (x + 1), 0.5 * wg
    # integrals from 0 to each node of the polynomial through the nodes
    van = np.vander(x, increasing=True)
    part = (x[:, None] ** np.arange(1, nodes + 1) / np.arange(1, nodes + 1)) @ np.linalg.inv(van)
    h = np.diff(times)[:, None]
    ts = times[:-1, None] + h * x
    kv = law.rate(gas.pressure(ts)) / piece.v_over_s
    total = (h * kv) @ wg
    done = (h * kv) @ part.T
    gain = ((h * kv * gas.delta(ts)) * np.exp(done - total[:, None])) @ wg
    out = [float(delta0)]
    for q, f in zip(gain, np.exp(-total)):
        out.append(out[-1] * f + q)
    return np.array(out)


# ---------------------------------------------------------------- A Eq. 12 as printed

class PrintedScheme:
    """A Eq. 12 as printed (p. 5218), on ``n`` by ``n`` nodes with the node mean of p. 5219.

    The diffusivity stands outside the second differences, ``dC/dt = D(C) lap(C)`` with ``D = Z/C``. The radial
    nodes run from the axis to the surface, the axial ones over the full length (as the mesh of A Fig. 7b), of
    which one half is computed; the surface nodes hold the gas value. NumPy and SciPy only.

    Two options leave the nodes as they are: ``form='Eq. 8'`` puts the diffusivity inside the differences, as the
    mean of the two nodes, and ``weights='volume'`` weights a node by the volume around it in the mean.
    """

    # codehealth: allow params -- the printed scheme and its two options
    def __init__(self, piece, z, n=21, form="Eq. 12", weights="nodes"):
        if n % 2 == 0:
            raise ValueError("n must be odd: one axial node lies on the mid-plane")
        if form not in ("Eq. 12", "Eq. 8") or weights not in ("nodes", "volume"):
            raise ValueError("form is 'Eq. 12' or 'Eq. 8', weights is 'nodes' or 'volume'")
        self.z, self.form = z, form
        nr, nx = n - 1, (n - 1) // 2       # unknown nodes per direction
        self.shape = (nr, nx)
        self.r = np.linspace(0.0, piece.radius, n)
        # over the full length the mid-plane counts once and every other node twice
        self.r_weight, self.x_weight = self.r, np.r_[1.0, np.full(nx, 2.0)]
        if weights == "volume":
            faces = np.r_[0.0, (self.r[1:] + self.r[:-1]) / 2, piece.radius]
            self.r_weight, self.x_weight = np.diff(faces ** 2), np.r_[1.0, np.full(nx - 1, 2.0), 1.0]
        dr, dx = self.r[1], piece.length / 2 / nx
        i = np.arange(1, nr)
        up, down = 1 + dr / (2 * self.r[i]), 1 - dr / (2 * self.r[i])
        rad = sp.diags_array([np.r_[down, 0.0][:nr - 1], np.full(nr, -2.0), np.r_[1.0, up][:nr - 1]],
                             offsets=[-1, 0, 1], format="lil") / dr ** 2
        rad = sp.lil_array(rad)
        rad[0, 0], rad[0, 1] = -4 / dr ** 2, 4 / dr ** 2         # limit of the radial term on the axis
        axi = sp.lil_array(sp.diags_array([np.ones(nx - 1), np.full(nx, -2.0), np.ones(nx - 1)],
                                          offsets=[-1, 0, 1], format="lil") / dx ** 2)
        axi[0, 1] = 2 / dx ** 2                                  # mirror node at the mid-plane
        self.lap = sp.csc_array(sp.kron(rad, sp.eye_array(nx)) + sp.kron(sp.eye_array(nr), axi), copy=False)
        edge = np.zeros(self.shape)
        edge[-1, :] += (1 + dr / (2 * self.r[nr - 1])) / dr ** 2
        edge[:, -1] += 1 / dx ** 2
        self.edge = edge.ravel()

    def mean(self, c, surface):
        """Mean over the nodes; on p. 5219 each is weighted by its radius and equally along the axis."""
        full = np.full((self.shape[0] + 1, self.shape[1] + 1), surface)
        full[:-1, :-1] = c.reshape(self.shape)
        return float(self.r_weight @ full @ self.x_weight / (self.r_weight.sum() * self.x_weight.sum()))

    def curve(self, delta0, gas, times, rtol=1e-7):
        """Mean ``delta`` at ``times`` (s), by the BDF method of ``solve_ivp`` between the knots of the gas."""
        def rate(t, c):
            s, d = self.lap @ c + self.edge * gas.delta(t), self.z / c
            if self.form == "Eq. 12":
                return d * s
            # (D_i + D_j)/2 times (c_j - c_i) summed over the neighbours j; D c is constant, so its Laplacian is zero
            return (d * s - c * (self.lap @ d + self.edge * self.z / gas.delta(t))) / 2

        def jac(t, c):
            s, d = self.lap @ c + self.edge * gas.delta(t), self.z / c
            out = sp.diags_array(d, format="csc") @ self.lap - sp.diags_array(d * s / c, format="csc")
            if self.form == "Eq. 12":
                return out
            q = self.lap @ d + self.edge * self.z / gas.delta(t)
            return (out - sp.diags_array(q, format="csc")
                    + sp.diags_array(c, format="csc") @ self.lap @ sp.diags_array(d / c, format="csc")) / 2

        c, t0, out = np.full(self.edge.size, float(delta0)), 0.0, {0.0: float(delta0)}
        t_end = float(max(times))
        for t1 in sorted({k for k in gas.knots if k < t_end} | {t_end}):
            at = np.unique([t for t in times if t0 < t <= t1] + [t1])
            sol = solve_ivp(rate, (t0, t1), c, method="BDF", jac=jac, t_eval=at, rtol=rtol, atol=rtol * 1e-3)
            if not sol.success:
                raise RuntimeError(sol.message)
            out.update({t: self.mean(sol.y[:, i], gas.delta(t)) for i, t in enumerate(at)})
            c, t0 = sol.y[:, -1], t1
        return np.array([out[float(t)] for t in times])


class PrintedForm(CylinderModel):
    """A Eq. 12 as printed on the finite volumes of ``CylinderModel``: ``(D times the Laplacian of delta)``."""

    # codehealth: allow params -- the state of one time step
    def residual(self, u, w_old, dt, w_eq, k):
        """Residual of one implicit Euler step in ``u = ln(delta/c)`` and its exact Jacobian."""
        w = np.exp(u.ravel())
        s = self.lap @ w
        for face in self.faces:
            s[face["cells"]] += face["into"] * w_eq
        d = dt * self.z_all * w ** -self.m_all
        jac = sp.diags_array(w + self.m_all * d * s, format="csc") - \
            sp.diags_array(d, format="csc") @ self.lap @ sp.diags_array(w, format="csc")
        return w - w_old - d * s, sp.csc_array(jac)


# ---------------------------------------------------------------- independent routes

# codehealth: allow params -- the arguments of the closed form
def series_mean(piece, D, t, k=np.inf, terms=200):
    """Fraction of the change still to come for a constant diffusivity ``D`` after a step at ``t = 0``.

    Product of the cylinder and the slab series, with the surface at equilibrium or a surface rate ``k``.
    """
    a, h = piece.radius, piece.length / 2
    if np.isinf(k):
        lam = jn_zeros(0, terms)
        mu = (np.arange(terms) + 0.5) * np.pi
        return float((4 / lam ** 2 * np.exp(-lam ** 2 * D * t / a ** 2)).sum()
                     * (2 / mu ** 2 * np.exp(-mu ** 2 * D * t / h ** 2)).sum())
    br, bx = k * a / D, k * h / D
    lam, mu = np.empty(terms), np.empty(terms)
    low = np.r_[0.0, jn_zeros(1, terms)]
    for i, (lo, hi) in enumerate(zip(low, jn_zeros(0, terms))):      # x J1(x) = B J0(x)
        lam[i] = brentq(lambda x: x * j1(x) - br * j0(x), lo, hi, xtol=1e-14)
        mu[i] = brentq(lambda x: x * np.sin(x) - bx * np.cos(x), i * np.pi, (i + 0.5) * np.pi, xtol=1e-14)
    return float((4 * br ** 2 / (lam ** 2 * (lam ** 2 + br ** 2)) * np.exp(-lam ** 2 * D * t / a ** 2)).sum()
                 * (2 * bx ** 2 / (mu ** 2 * (mu ** 2 + bx ** 2 + bx)) * np.exp(-mu ** 2 * D * t / h ** 2)).sum())


class Collocation:
    """The same balance by polynomial collocation in ``(r/R)^2`` and ``(2x/L)^2``, marched by ``solve_ivp`` (Radau).

    Interior nodes are Gauss points of the volume, so the mean is their Gauss sum. NumPy and SciPy only.
    """

    def __init__(self, piece, law, n=9):
        self.law, self.piece = law, piece
        xs, ws = roots_jacobi(n, 0.0, 0.0)
        xy, wy = roots_jacobi(n, 0.0, -0.5)          # weight y^(-1/2) on (0, 1)
        self.weights = np.outer(ws / ws.sum(), wy / wy.sum())
        self.s, self.y = np.r_[(xs + 1) / 2, 1.0], np.r_[(xy + 1) / 2, 1.0]
        self.ds, self.dy = self._diff(self.s), self._diff(self.y)
        self.ds2, self.dy2 = self.ds @ self.ds, self.dy @ self.dy
        self.n = n

    @staticmethod
    def _diff(x):
        d = x[:, None] - x[None, :] + np.eye(x.size)
        c = d.prod(axis=1)
        m = c[:, None] / (c[None, :] * d)
        np.fill_diagonal(m, 0.0)
        np.fill_diagonal(m, -m.sum(axis=1))
        return m

    # codehealth: allow params -- one line of surface nodes
    def _edge(self, phi_rows, row, scale, eq, k):
        """Surface ``phi`` on every line: at equilibrium, or from -(Z/c) d(phi)/dn = k (w_s - w_eq)."""
        m, z = self.law.m, self.law.z / C_REF
        phi = CylinderModel._phi
        if np.isinf(self.law.k1):
            return np.full(phi_rows.shape[1], phi(np.log(eq), m))
        b, a = scale * (row[:-1] @ phi_rows), scale * row[-1]
        u = np.full(b.shape, np.log(eq))
        for _ in range(80):
            f = z * (b + a * phi(u, m)) + k * (np.exp(u) - eq)
            step = f / (z * a * np.exp((1 - m) * u) + k * np.exp(u))
            u = u - np.clip(step, -1, 1)
            if np.abs(step).max() < 1e-13:
                return phi(u, m)
        raise RuntimeError("surface value not found")

    def curve(self, delta0, gas, times, rtol=1e-8):
        """Mean ``delta`` at ``times`` (s)."""
        n, a, h = self.n, self.piece.radius, self.piece.length / 2
        s, y = self.s[:-1, None], self.y[None, :-1]

        def rate(t, u):
            u = u.reshape(n, n)
            phi = np.empty((n + 1, n + 1))
            phi[:-1, :-1] = CylinderModel._phi(u, self.law.m)
            eq = float(gas.delta(t)) / C_REF
            k = float(self.law.rate(gas.pressure(t)))
            phi[-1, :-1] = self._edge(phi[:-1, :-1], self.ds[-1], 2 / a, eq, k)
            phi[:-1, -1] = self._edge(phi[:-1, :-1].T, self.dy[-1], 2 / h, eq, k)
            radial = 4 / a ** 2 * (s * (self.ds2 @ phi[:, :-1])[:-1] + (self.ds @ phi[:, :-1])[:-1])
            axial = (4 * y * (phi[:-1] @ self.dy2.T)[:, :-1] + 2 * (phi[:-1] @ self.dy.T)[:, :-1]) / h ** 2
            return (self.law.z / C_REF * (radial + axial) * np.exp(-u)).ravel()

        u, t0, out = np.full(n * n, np.log(delta0 / C_REF)), 0.0, {0.0: float(delta0)}
        t_end = float(max(times))
        for t1 in sorted({q for q in gas.knots if q < t_end} | {t_end}):
            at = np.unique([t for t in times if t0 < t <= t1] + [t1])
            sol = solve_ivp(rate, (t0, t1), u, method="Radau", t_eval=at, rtol=rtol, atol=rtol)
            if not sol.success:
                raise RuntimeError(sol.message)
            for i, t in enumerate(at):
                out[float(t)] = C_REF * float((self.weights * np.exp(sol.y[:, i].reshape(n, n))).sum())
            u, t0 = sol.y[:, -1], t1
        return np.array([out[float(t)] for t in times])


# ---------------------------------------------------------------- curves, scores and times

# codehealth: allow params -- one run plus its discretisation
def mean_curves(piece, laws, delta0, gas, times, grids=(8, 16), stretch=2.0, axial_factor=1.0, form=CylinderModel):
    """Mean ``delta`` of each law at ``times`` (s), extrapolated from the two ``grids`` (second order in cells).

    Laws without resistance in the solid use ``surface_only``. A single entry in ``grids`` skips the extrapolation.
    """
    out = np.empty((len(times), len(laws)))
    solid = [i for i, law in enumerate(laws) if np.isfinite(law.z)]
    for i, law in enumerate(laws):
        if i not in solid:
            out[:, i] = surface_only(piece, law, delta0, gas, times)
    if solid:
        ys = [form(piece, [laws[i] for i in solid], (n, n), stretch, axial_factor).curve(delta0, gas, times) for n in grids]
        r2 = (grids[-1] / grids[0]) ** 2
        out[:, solid] = ys[0] if len(ys) == 1 else (r2 * ys[1] - ys[0]) / (r2 - 1)
    return out


@dataclass(frozen=True)
class Run:
    """One measured weight curve: the piece, its start, its gas and the measured mean ``delta``.

    ``sample`` holds the times (min) at which model and measurement are compared, ``t`` (min) and ``delta`` the
    points read from the figure, ``t_end`` (min) the end of the computed curve, ``steps`` the arguments
    ``(dt0, growth, dt_max)`` of ``time_steps`` in s.
    """

    piece: Piece
    delta0: float
    gas: object
    t: np.ndarray
    delta: np.ndarray
    sample: np.ndarray
    t_end: float
    steps: tuple = (0.1, 1.15, 12.0)

    @property
    def swing(self):
        """Total change of the equilibrium value, the unit of the scores."""
        return abs(float(self.gas.delta(1e9)) - self.delta0)

    def times(self):
        """Step times (s) of the computed curve."""
        return time_steps(60 * self.t_end, *self.steps, self.gas.knots)

    def score(self, times, curve, shift):
        """RMS difference over the swing with the measured time read at ``t + shift`` (min), and the RMS itself."""
        t = np.maximum(self.sample + shift, 0.0) * 60.0
        rms = np.sqrt(np.mean((CubicSpline(times, curve)(t) - np.interp(self.sample, self.t, self.delta)) ** 2))
        return float(rms / self.swing), float(rms)

    def score_exact(self, law, shift):
        """The score of a law without resistance in the solid, computed at the sample times themselves."""
        t = np.maximum(self.sample + shift, 0.0) * 60.0
        times = time_steps(max(t), 0.1, 1.3, 15.0, sorted(set(self.gas.knots) | set(t)))
        y = surface_only(self.piece, law, self.delta0, self.gas, times)
        y = y[np.abs(times[None, :] - t[:, None]).argmin(axis=1)]
        rms = np.sqrt(np.mean((y - np.interp(self.sample, self.t, self.delta)) ** 2))
        return float(rms / self.swing)


def joint(scores):
    """Joint score of several runs: the root of the mean square."""
    return float(np.sqrt(np.mean(np.square(scores))))


# codehealth: allow params -- one step of the gas for one piece
def _times_alone(piece, law, start, p, left):
    """Estimates (s) of the surface step alone and of diffusion alone until the part ``left`` is still to come."""
    slow = 0.0 if np.isinf(law.k1) else -np.log(left) * piece.v_over_s / float(law.rate(p))
    if np.isinf(law.z):
        return slow, 0.0
    d = law.z * C_REF ** (law.m - 1) / start ** law.m
    unit = piece.v_over_s ** 2
    return slow, brentq(lambda q: series_mean(piece, 1.0, q * unit) - left, 1e-4, 1e2) * unit / d


def _one_crossing(times, rest):
    """The one zero of the cubic spline through ``(times, rest)``."""
    spline, end = CubicSpline(times, rest), float(times[-1])
    found = find_roots(lambda t: float(spline(t)), 0.0, end, n_scan=200, xtol=1e-10 * end)["roots"]
    if len(found) != 1:
        raise RuntimeError(f"expected one crossing, found {len(found)}")
    return found[0]


# codehealth: allow params -- one step of the gas for one piece, plus the discretisation
def time_for_fraction(piece, laws, delta0, delta1, p, fraction=0.9, grids=(6, 12), divisions=80):
    """Time (s) in which ``fraction`` of the change to ``delta1`` is made after a jump of the gas at ``t = 0``.

    Laws whose times are alike are marched together. The end of a march is estimated from the surface step alone
    plus the constant-diffusivity series; the crossing is the one root of a cubic spline through the steps.
    """
    gas, left = LaggedGas(delta0, delta1, 1e-9, p), 1.0 - fraction
    alone = [_times_alone(piece, law, max(delta0, delta1), p, left) for law in laws]
    out = np.array([slow for slow, _ in alone])           # exact for a law without resistance in the solid
    plan = sorted((1.3 * sum(alone[i]), i) for i, law in enumerate(laws) if np.isfinite(law.z))
    while plan:
        group = [q for q in plan if q[0] <= 2.0 * plan[0][0]]
        plan = plan[len(group):]
        t_end, index = group[-1][0], [i for _, i in group]
        times = time_steps(t_end, 1e-4 * t_end, 1.12, t_end / divisions)
        y = mean_curves(piece, [laws[i] for i in index], delta0, gas, times, grids)
        out[index] = [_one_crossing(times, (col - delta1) / (delta0 - delta1) - left) for col in y.T]
    return out


# ---------------------------------------------------------------- the oxygen that the gas must carry

# codehealth: allow params -- the inputs of the balance
def _check_gas(mass_g, flow_sccm, p_in, delta0, delta1, exponent):
    if min(mass_g, flow_sccm, p_in, delta0, delta1, exponent) <= 0:
        raise ValueError("mass, flow, pressure, both values of delta and the exponent must be positive")
    if p_in > 0.1:
        raise ValueError("the balance holds for a small oxygen pressure (p_in in atm, at most 0.1)")
    if delta0 == delta1 or max(delta0, delta1) >= 0.5:
        raise ValueError("delta0 and delta1 must differ and lie below 0.5 vacancies per cerium")
    if flow_sccm < 1e-3:
        raise ValueError("flow_sccm is in cm3 (standard) per minute")


# codehealth: allow params -- the inputs of the balance
def gas_time(mass_g, flow_sccm, p_in, delta0, delta1, exponent, fraction=0.9):
    """Shortest time (s) in which a gas stream can carry the oxygen of ``fraction`` of a change of ``delta``.

    The oxygen balance of J Eq. 6: the gas leaves in equilibrium with a uniform solid (perfect contact, no
    resistance in the solid or at its surface), ``n d(delta)/dt = 2 F (p(delta) - p_in)`` with ``n`` the moles
    of ceria and ``F`` the molar flow. The equilibrium is ``p = p_in (delta/delta1)^(-1/exponent)``, so ``delta1``
    is the value in equilibrium with the entering gas; the function has no temperature and cannot check that. With
    no other source or sink of oxygen a real time cannot be shorter; it may be longer.
    """
    _check_gas(mass_g, flow_sccm, p_in, delta0, delta1, exponent)
    if not 0 < fraction < 1:
        raise ValueError("fraction must lie between 0 and 1")
    n, flow = mass_g / M_CEO2, flow_sccm / 22414.0 / 60.0
    stop = delta0 + fraction * (delta1 - delta0)
    value, _ = quad(lambda d: 1.0 / ((d / delta1) ** (-1.0 / exponent) - 1.0), delta0, stop, epsabs=0, epsrel=1e-10)
    return n * value / (2.0 * flow * p_in)


# codehealth: allow params -- the inputs of the balance
def gas_time_constant(mass_g, flow_sccm, p_in, delta1, exponent):
    """Time constant (s) of the same balance for a small change near ``delta1``, J Eq. 8."""
    _check_gas(mass_g, flow_sccm, p_in, 0.5 * delta1, delta1, exponent)
    return mass_g / M_CEO2 * exponent * delta1 / (2.0 * flow_sccm / 22414.0 / 60.0 * p_in)


# codehealth: allow params -- the inputs a user has at hand
def time_for_change(diameter_m, length_m, z, k, delta0, delta1, m=1.0, T=1723.0, fraction=0.9):
    """Time (s) for ``fraction`` of a change of ``delta`` in a cylinder or a disc after a jump of the gas.

    ``z`` in cm2/s and ``m`` give ``D = z 0.015^(m-1)/delta^m``, ``k`` is the surface rate in cm/s at the
    gas used (``inf``: surface at equilibrium; ``z = inf``: no resistance in the solid). Sizes in m.
    """
    if min(diameter_m, length_m, z, k, delta0, delta1) <= 0:
        raise ValueError("sizes, z, k and both values of delta must be positive")
    if max(diameter_m, length_m) > 0.1:
        raise ValueError("sizes are in m; a size over 0.1 m suggests another unit")
    if delta0 == delta1 or max(delta0, delta1) >= 0.5:
        raise ValueError("delta0 and delta1 must differ and lie below 0.5 vacancies per cerium")
    if np.isinf(z) and np.isinf(k):
        raise ValueError("z and k are both infinite: nothing resists the change")
    if not 1673.0 <= T <= 1823.0:
        warnings.warn(f"{T:.0f} K lies outside 1673 to 1823 K, the range that Ackermann et al. (2014) covered",
                      stacklevel=2)
    piece = Piece(50.0 * diameter_m, 100.0 * length_m)
    return float(time_for_fraction(piece, [Law(z, m, k, 0.0)], delta0, delta1, P_REF, fraction)[0])

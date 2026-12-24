"""Flow profile in a packed tube: extended Brinkman equation, closed formula, voidage curves.

Everything is dimensionless: ``u`` is the superficial velocity over its mean, ``z`` the distance
from the wall over the particle diameter, ``m`` the effective viscosity over that of the fluid and
``G = -(dp/dx) dp**2/(eta w_mean)`` the pressure gradient group.
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.sparse import block_array, csc_array, diags_array
from scipy.special import ive

from pymrm import construct_div, construct_grad, newton
from pymrm.checks import find_roots

KINK_DEKLERK = 0.637


# --- voidage curves -----------------------------------------------------------------------------

class Voidage:
    """A voidage curve ``eps(z)`` with an optional kink that the grid must resolve.

    Parameters
    ----------
    fun : callable
        Voidage as a function of the wall distance ``z``.
    kink : float, optional
        Wall distance where the slope of the curve jumps; a cell face is put there.
    """

    def __init__(self, fun, kink=None):
        self.fun, self.kink = fun, kink

    def __call__(self, z):
        return self.fun(np.asarray(z, dtype=float))


def averaged(c, eps0=0.4):
    """Vortmeyer and Schuster, Eq. 6: ``eps0 [1 + c exp(1 - 2 z)]``."""
    return Voidage(lambda z: eps0 * (1 + c * np.exp(1 - 2 * z)))


def exponential(eps0, eps_wall, k):
    """``eps0 + (eps_wall - eps0) exp(-k z)``."""
    return Voidage(lambda z: eps0 + (eps_wall - eps0) * np.exp(-k * z))


def deklerk(eps_b):
    """De Klerk (2003), Eqs. 3a and 3b, for equal spheres."""
    def fun(z):
        near = 2.14 * z**2 - 2.53 * z + 1
        far = (eps_b + 0.29 * np.exp(-0.6 * z) * np.cos(2.3 * np.pi * (z - 0.16))
               + 0.15 * np.exp(-0.9 * z))
        return np.where(z <= KINK_DEKLERK, near, far)
    return Voidage(fun, KINK_DEKLERK)


def deklerk_continuous_eps_b():
    """The ``eps_b`` for which the two branches of Eq. 3 meet at ``z = 0.637``."""
    z = KINK_DEKLERK
    return float(2.14 * z**2 - 2.53 * z + 1 - 0.29 * np.exp(-0.6 * z)
                 * np.cos(2.3 * np.pi * (z - 0.16)) - 0.15 * np.exp(-0.9 * z))


def table(z, eps, shift=0.0, offset=0.0, eps_wall=None):
    """Monotone cubic (pchip) through a table, constant beyond its last point.

    Parameters
    ----------
    z, eps : array_like
        The table; ``z`` increases from 0.
    shift : float, optional
        Moves the curve away from the wall by this distance.
    offset : float, optional
        Added to every voidage; the result is kept at or below 1.
    eps_wall : float, optional
        New wall voidage: the part between the wall and the first minimum is scaled linearly.
    """
    z, eps = np.asarray(z, float), np.asarray(eps, float).copy()
    if eps_wall is not None:
        i = int(np.flatnonzero(np.diff(eps) > 0)[0])      # the first minimum, a table row
        eps[:i] = eps[i] + (eps[:i] - eps[i]) * (eps_wall - eps[i]) / (eps[0] - eps[i])
    curve = PchipInterpolator(z, eps)
    return Voidage(lambda s: np.minimum(curve(np.clip(s - shift, 0, z[-1])) + offset, 1.0))


# --- closed formula -----------------------------------------------------------------------------

def formula_n(re):
    """Vortmeyer and Schuster, Eqs. 18a to 18c, with "+" for the misprinted sign in Eq. 18b."""
    if re < 1:
        return 112.5 - 26.31 * re + 10.97 * re**2 - 0.1804 * re**3
    if re > 1000:
        return 27.0
    s = np.log(re) + 4
    return -1803 + 201.62 * s - 3737 * s**0.5 + 5399 * s**(1 / 3)


class ClosedFormula:
    """Closed velocity formula of Vortmeyer and Schuster (Eqs. 16 to 20) in a tube.

    The factor beta follows from the exact integral over the tube, not from the misprinted Eq. 23.

    Parameters
    ----------
    re : float
        Particle Reynolds number.
    d_ratio : float
        Tube over particle diameter.
    n_factor : float, optional
        Multiplies the coefficient n (for the break table).
    """

    def __init__(self, re, d_ratio, n_factor=1.0):
        self.a = d_ratio / 2
        self.n = formula_n(re) * n_factor
        self.alpha = 4 * self.n / (4 - self.n)
        self.beta = self.a**2 / 2 / self._flow(self.a)

    def _flow(self, z):
        """Integral of ``w_semi (a - s)`` for s from 0 to z."""
        a, n, k = self.a, self.n, self.alpha
        e = np.exp(k * z)
        j0 = (e - 1) / k
        j1 = z * e / k - j0 / k
        j2 = z**2 * e / k - 2 * j1 / k
        return a * z - z**2 / 2 - (a * j0 - (1 + n * a) * j1 + n * j2)

    def u(self, z):
        """Velocity over its mean at wall distance ``z``."""
        z = np.asarray(z, float)
        return self.beta * (1 - np.exp(self.alpha * z) * (1 - self.n * z))

    def share(self, z0=0.5):
        """Part of the flow that passes within ``z0`` of the wall."""
        return float(2 / self.a**2 * self.beta * self._flow(z0))


# --- extended Brinkman equation -----------------------------------------------------------------

@dataclass(frozen=True)
class Physics:
    """Constants and defects of the momentum balance.

    ``law`` is "ergun" (Giese et al., Eq. 2) or "molerus" (their Eq. 3). ``nu`` is the geometry of
    the divergence (1 is a tube). ``face_voidage`` reads the voidage at a cell face instead of the
    centre, and ``jac_factor`` is the derivative factor of the quadratic drag; both are there for
    the break table.
    """

    viscous: float = 150.0
    inertial: float = 1.75
    law: str = "ergun"
    nu: int = 1
    face_voidage: bool = False
    jac_factor: float = 2.0


def wall_faces(a, n, kink=None, h_ref=4e-4, n_ref=800):
    """Cell faces ``z = a sinh(b i/n)/sinh(b)``; the first cell is ``h_ref n_ref/n`` wide.

    With ``kink`` the nearest face moves onto it by a smooth local stretch.
    """
    h1 = h_ref * n_ref / n
    roots = find_roots(lambda b: a * np.sinh(b / n) / np.sinh(b) - h1, 1e-6, 60.0)["roots"]
    if len(roots) != 1:
        raise RuntimeError("the grid stretching has no unique solution")
    z = a * np.sinh(roots[0] * np.arange(n + 1) / n) / np.sinh(roots[0])
    z[-1] = a
    if kink is not None:
        i = int(np.abs(z - kink).argmin())
        z[1:-1] += (kink - z[i]) * np.exp(-((z[1:-1] - z[i]) / 0.15)**2)
    if not (np.diff(z) > 0).all():
        raise RuntimeError("the cell faces are not in order")
    return z


class WallFlow:
    """Velocity profile and pressure gradient of a packed tube at a given mean velocity.

    Solves ``-(m/r) d/dr(r du/dr) + f1 u + f2 u|u| = G`` with no slip at the wall, zero gradient on
    the axis and a mean velocity of 1. The unknowns are ``u`` in every cell and ``G``.

    Parameters
    ----------
    d_ratio : float
        Tube over particle diameter.
    voidage : Voidage
        Voidage against the wall distance.
    n : int
        Number of cells, graded towards the wall.
    physics : Physics, optional
        Constants of the drag law.
    """

    def __init__(self, d_ratio, voidage, n=800, physics=Physics()):
        self.a, self.n, self.physics = d_ratio / 2, n, physics
        self.z_f = wall_faces(self.a, n, voidage.kink)
        r_f = (self.a - self.z_f)[::-1]           # from the axis to the wall
        r_f[0] = 0.0
        r_c = 0.5 * (r_f[1:] + r_f[:-1])
        self.r_f, self.r_c, self.z = r_f, r_c, self.a - r_c
        self.volume = np.diff(r_f**(physics.nu + 1))
        self.volume = self.volume / self.volume.sum()
        # axis: du/dr = 0;  wall: u = 0
        bc = ({"a": 1, "b": 0, "d": 0}, {"a": 0, "b": 1, "d": 0})
        self.grad, _ = construct_grad((n, 1), r_f, r_c, bc)      # both d are 0
        self.lap = construct_div((n, 1), r_f, nu=physics.nu) @ self.grad   # nu = 1: tube
        e = voidage(self.a - r_f[1:]) if physics.face_voidage else voidage(self.z)
        self.eps = e
        if physics.law == "ergun":
            self.k1 = physics.viscous * (1 - e)**2 / e**3
            self.k2 = physics.inertial * (1 - e) / e**3
        elif physics.law == "molerus":
            self.k1 = 18 * (1 - e) / e**2 + 49.5 * (1 - e)**2 / e**3
            self.k2 = 0.69 * (1 - e) / e**4
        else:
            raise ValueError(f"unknown drag law {physics.law!r}")

    def mean_voidage(self):
        """Voidage averaged over the cross-section."""
        return float(self.volume @ self.eps)

    def system(self, x, re, m, g_ref):
        """Residual and exact Jacobian; ``x`` holds u and ``G/g_ref``."""
        u, g = x[:-1], x[-1]
        f2 = re * self.k2
        res = np.append((-m * (self.lap @ u) + self.k1 * u + f2 * u * np.abs(u)) / g_ref - g,
                        self.volume @ u - 1)
        drag = diags_array((self.k1 + self.physics.jac_factor * f2 * np.abs(u)) / g_ref,
                           format="csc")
        jac = block_array([[drag - (m / g_ref) * self.lap, csc_array(-np.ones((self.n, 1)))],
                           [csc_array(self.volume[None, :]), None]], format="csc")
        return res, jac

    def solve(self, re, m=1.0, guess=None):
        """Solve at particle Reynolds number ``re`` and viscosity ratio ``m``; returns a Profile."""
        g_ref = max(float(self.volume @ self.k1 + re * (self.volume @ self.k2)), m / self.a**2)
        x0 = np.ones(self.n + 1) if guess is None else np.asarray(guess, float)
        sol = newton(self.system, x0, args=(re, m, g_ref), tol=1e-10, stagnation=True, maxfev=40)
        if not sol.success:
            raise RuntimeError(f"newton: {sol.message}")
        return Profile(self, sol.x[:-1], float(sol.x[-1] * g_ref), re, m, sol.nit)


class Profile:
    """A solved velocity profile (cells from the axis to the wall) with its derived numbers."""

    def __init__(self, flow, u, G, re, m, nit):
        self.flow, self.G, self.re, self.m, self.nit = flow, G, re, m, nit
        self.u_cells = u
        self._u = CubicSpline(np.append(0.0, flow.z[::-1]), np.append(0.0, u[::-1]))
        self._cum = CubicSpline(flow.z_f, np.append(0.0, np.cumsum((flow.volume * u)[::-1])))

    def u(self, z):
        """Velocity over its mean at wall distance ``z``."""
        return self._u(z)

    def share(self, z0=0.5):
        """Part of the flow that passes within ``z0`` of the wall."""
        return float(self._cum(z0))

    def peak(self, z_max=0.6):
        """Wall distance and height of the largest maximum closer to the wall than ``z_max``.

        The candidates are the roots of the derivative of the spline through the cell values.
        """
        z = self._u.derivative().roots(extrapolate=False)
        z = z[(z > 0) & (z < z_max)]
        if z.size == 0:
            raise RuntimeError("no maximum in the window")
        i = int(np.argmax(self._u(z)))
        return float(z[i]), float(self._u(z[i]))

    def force_gap(self, inertial=None):
        """Pressure force minus wall shear and drag, over the pressure force (an identity)."""
        f, q = self.flow, self.flow.physics
        k2 = f.k2 * (1 if inertial is None else inertial / q.inertial)
        shear = -self.m * 2 / f.a * float((f.grad @ self.u_cells)[-1])
        drag = float(f.volume @ (f.k1 * self.u_cells + self.re * k2 * self.u_cells
                                 * np.abs(self.u_cells)))
        return (self.G - shear - drag) / self.G


def richardson(fun, n=400):
    """Second-order extrapolation of ``fun(n)`` and ``fun(2 n)``."""
    return (4 * np.asarray(fun(2 * n)) - np.asarray(fun(n))) / 3


# --- share from measured points -----------------------------------------------------------------

def marker_share(z, v, a, z0=0.5, merge=0.012, wall_point=True, keep_wall_marker=False):
    """Share of the flow within ``z0`` of the wall from points (the page's fixed rule).

    Negative distances are set to 0, points closer than ``merge`` are averaged, the no-slip point
    (0, 0) replaces a marker at distance 0, and the velocity is linear between the points and
    constant beyond the last one. The integral of ``v (a - z)`` is exact for that curve.

    Parameters
    ----------
    z, v : array_like
        Wall distance and velocity over its mean.
    a : float
        Tube radius over the particle diameter.
    wall_point : bool, optional
        Without it the velocity is constant between the wall and the first point.
    keep_wall_marker : bool, optional
        Keep a marker at distance 0 as a jump from the no-slip value.
    """
    merged = []
    for p, w in sorted(zip(np.maximum(z, 0.0), v)):
        if merged and p - merged[-1][0] < merge:
            merged[-1] = ((merged[-1][0] + p) / 2, (merged[-1][1] + w) / 2)
        else:
            merged.append((float(p), float(w)))
    if wall_point:
        merged = [(0.0, 0.0)] + [q for q in merged if q[0] > 0 or keep_wall_marker]
    elif merged[0][0] > 0:
        merged = [(0.0, merged[0][1])] + merged
    merged.append((max(z0, merged[-1][0]) + 1.0, merged[-1][1]))
    total = 0.0
    for (p, w), (q, y) in zip(merged[:-1], merged[1:]):
        if p >= z0 or q == p:
            continue
        end = min(q, z0)
        slope = (y - w) / (q - p)
        # integrand (w + slope (s - p)) (a - s) is quadratic: Simpson's rule is exact
        mid = (p + end) / 2
        f = [(w + slope * (s - p)) * (a - s) for s in (p, mid, end)]
        total += (end - p) / 6 * (f[0] + 4 * f[1] + f[2])
    return 2 / a**2 * total


# --- limits -------------------------------------------------------------------------------------

def empty_tube_G(d_ratio, m=1.0):
    """Pressure gradient group of Poiseuille flow, ``8 m/a**2``."""
    return 8 * m / (d_ratio / 2)**2


def uniform_bed_G(d_ratio, eps, m=1.0, viscous=150.0):
    """Pressure gradient group at constant voidage and Re = 0 (Bessel functions)."""
    a, f1 = d_ratio / 2, viscous * (1 - eps)**2 / eps**3
    k = np.sqrt(f1 / m)
    return f1 / (1 - 2 * ive(1, k * a) / (k * a * ive(0, k * a)))

"""Models for page J3.36: the solid electrolyte and the electrode film of Danilov, Niessen and Notten (2011).

``TwoSpecies`` solves Eqs. 15 to 17 of the paper (lithium ions and negative charges, one electroneutral
concentration, the potential) with pymrm. ``reduced_march`` solves the paper's reduction, Eq. 18, with one
tridiagonal system per step and is used for the refits. The limiting current is a quadrature of the steady
form of Eq. 18, and the electrode film (Eq. 21) is a series. Currents are positive on discharge and every
overpotential is negative on discharge, as in the paper's figures. SI units unless a name says otherwise.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded
from scipy.optimize import least_squares
from scipy.sparse import csc_array, eye_array, kron

from pymrm import (NumJac, construct_coefficient_matrix, construct_div, construct_grad,
                   interp_cntr_to_stagg, newton)
from pymrm.checks import find_roots, observed_orders

F, R, T = 96485.0, 8.314, 298.15   # C/mol and J/(mol K) (p. A215); 25 C in K (p. A219)
VT = 1e3 * R * T / F               # RT/F in mV
A_PER_C = 0.1                      # A/m2 per C: 10 uAh on 1 cm2 (pp. A215, A220)


@dataclass(frozen=True)
class Film:
    """Constants of the electrolyte film (Table II of the paper; ``kr`` as printed)."""

    L: float = 1500e-9       # thickness, m
    a0: float = 6.01e4       # total lithium in the matrix, mol/m3
    kr: float = 0.90e-8      # recombination constant, m3/(mol s)
    delta: float = 0.18      # mobile fraction at equilibrium
    Dp: float = 0.90e-15     # diffusion coefficient of Li+, m2/s
    Dn: float = 5.10e-15     # diffusion coefficient of the negative charge, m2/s

    @property
    def ae(self):
        """Equilibrium concentration of mobile lithium, mol/m3."""
        return self.delta * self.a0

    @property
    def kd(self):
        """Dissociation constant from detailed balance, 1/s (text above Eq. 15)."""
        return self.kr * self.a0 * self.delta**2 / (1 - self.delta)

    @property
    def Da(self):
        """Diffusion coefficient of Eq. 18, m2/s."""
        return 2 * self.Dp * self.Dn / (self.Dp + self.Dn)

    @property
    def rate(self):
        """Linear rate of the reaction near equilibrium, 1/s."""
        return self.kd + 2 * self.kr * self.ae

    @property
    def length(self):
        """Reaction length, m."""
        return np.sqrt(self.Da / self.rate)

    @property
    def conductivity(self):
        """Ionic conductivity at equilibrium, S/m."""
        return F**2 / (R * T) * (self.Dp + self.Dn) * self.ae

    def slope(self, i):
        """Magnitude of the concentration gradient at both walls (Eq. 18), mol/m4."""
        return i / (2 * F * self.Dp)

    def instant_loss(self, i):
        """Loss at the moment of switch-on, before any gradient exists, mV."""
        return -1e3 * i * self.L / self.conductivity


@dataclass(frozen=True)
class Electrode:
    """Constants of the LiCoO2 film (Table II); ``x0`` is read from Fig. 12."""

    M: float = 320e-9        # thickness, m
    a_max: float = 2.33e4    # largest lithium concentration, mol/m3
    D: float = 1.76e-15      # diffusion coefficient of Li, m2/s
    x0: float = 0.5          # lithium content at t = 0

    def _q(self, i):
        return i * self.M / (F * self.D * self.a_max)

    def content(self, i, t, depth, nterm=400):
        """Lithium content x at ``depth`` (m, from the electrolyte side) after ``t`` s of constant current."""
        k = np.arange(1, nterm + 1)[:, None]
        z = np.atleast_1d(np.asarray(depth, float)) / self.M
        tau = self.D * t / self.M**2
        s = (np.cos(k * np.pi * z) * np.exp(-(k * np.pi)**2 * tau) / k**2).sum(0)
        return self.x0 + self._q(i) * (tau + (3 * (1 - z)**2 - 1) / 6 - 2 / np.pi**2 * s)

    def mean(self, i, t):
        """Mean lithium content."""
        return self.x0 + i * t / (F * self.M * self.a_max)

    def full_mean(self, i):
        """Mean content when the surface reaches x = 1 (transient terms of the series dropped)."""
        return 1 - self._q(i) / 3

    def full_charge(self, i):
        """Charge passed when the surface reaches x = 1, uAh/cm2."""
        return (self.full_mean(i) - self.x0) * self.charge_per_x

    def full_time(self, i):
        """Time at which the surface reaches x = 1 with the full series, s."""
        top = (1 - self.x0) * F * self.M * self.a_max / i         # the whole film full
        r = find_roots(lambda t: self.content(i, t, 0.0)[0] - 1, 1e-6 * top, top, xtol=1e-11)["roots"]
        if len(r) != 1:
            raise RuntimeError(f"{len(r)} times with a full surface")
        return r[0]

    @property
    def charge_per_x(self):
        """Charge per unit of x, uAh/cm2 (1 uAh/cm2 is 36 C/m2)."""
        return F * self.M * self.a_max / 36


class Trace:
    """A march on the time grid t = T s^2, with cubic interpolation in s.

    ``a_li`` and ``a_cath`` are the wall concentrations (mol/m3), ``dif``, ``mig`` and ``tot`` the parts of
    the overpotential (mV), ``y`` the cell centres and walls (m) and ``a`` the profiles there (mol/m3).
    """

    def __init__(self, T_end, s, y, a, dif, mig, current_error=0.0):
        self.T_end, self.s, self.y, self.a = T_end, s, y, a
        self.dif, self.mig, self.tot = dif, mig, dif + mig
        self.a_li, self.a_cath = a[:, 0], a[:, -1]
        self.current_error = current_error

    def at(self, name, t):
        """Quantity ``name`` at times ``t`` (s) inside the march."""
        t = np.asarray(t, float)
        if t.min() < 0 or t.max() > self.T_end * (1 + 1e-12):
            raise ValueError("time outside the march")
        return CubicSpline(self.s, getattr(self, name), axis=0)(np.sqrt(t / self.T_end))

    def profile(self, t, y):
        """Concentration (mol/m3) at time ``t`` and positions ``y`` (m)."""
        return CubicSpline(self.y, self.at("a", t))(y)


def tanh_faces(n, beta=2.0):
    """Face positions on (0, 1), graded towards both walls."""
    return 0.5 * (1 + np.tanh(beta * np.linspace(-1, 1, n + 1)) / np.tanh(beta))


def _bdf2(dt, dt_old):
    """Coefficients (c0, c1, c2) of da/dt = c0 a - c1 a_old + c2 a_older; Euler when dt_old is None."""
    if dt_old is None:
        return 1 / dt, 1 / dt, 0.0
    w = dt / dt_old
    return (1 + 2 * w) / (1 + w) / dt, (1 + w) / dt, w * w / (1 + w) / dt


class TwoSpecies:
    """Eqs. 15 to 17 on (n, 2): field 0 is a/a_eq, field 1 is psi = F phi/(RT).

    Row 0 of a cell is the balance of the negative charge, whose flux is zero at both walls. Row 1 says that
    J+ - J- equals i/F at the left face of the cell; in the first cell it is the gauge psi = 0.

    Parameters
    ----------
    film : Film
        Constants of the electrolyte.
    n : int
        Number of cells.
    face : {'linear', 'upstream'}
        Face value of a in the migration flux; 'upstream' (the left cell) is a defect for the break table.
    wall : {'flux', 'cell'}
        Wall value from the wall flux, or from the cell centre (a defect).
    charge : float
        Factor on the current that is imposed (1; another value is a defect).
    tol : float
        Newton tolerance on the step (and, when it is looser than 1e-8, on the backward error).
    """

    def __init__(self, film, n, face="linear", wall="flux", charge=1.0, tol=1e-9):
        self.film, self.n, self.wall, self.charge, self.tol = film, n, wall, charge, tol
        self.x_f = tanh_faces(n)
        self.x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        shape, x_f, x_c = (n, 2), self.x_f, self.x_c
        # da/dy = 0 and dpsi/dy = 0 in the operator at both walls: with both zero J- = 0 there (Eqs. 17c, d).
        # The current enters through row 1, and the wall values follow from the wall gradient -i/(2 F D+).
        zero = {"a": 1, "b": 0, "d": 0}
        self.grad, _ = construct_grad(shape, x_f, x_c, bc=(zero, zero), axis=0)
        div = construct_div(shape, x_f, nu=0, axis=0)              # nu = 0: a flat film
        if face == "linear":
            interp = interp_cntr_to_stagg(np.eye(n), x_f, x_c, axis=0)
        else:
            interp = np.vstack([np.eye(n)[:1], np.eye(n)])
        self.avg = csc_array(np.kron(interp, np.eye(2)))
        # rows: divergence of flux 0 (J-) for field 0; flux 1 (J+ - J-) at the left face for field 1
        keep = construct_coefficient_matrix(np.tile([1.0, 0.0], (n, 1)), shape=shape)
        inner, first = np.zeros(shape), np.zeros(shape)
        inner[1:, 1] = first[0, 1] = 1.0
        left_face = kron(eye_array(n, n + 1, format="csc"), np.eye(2), format="csc")
        self.rows = keep @ div + construct_coefficient_matrix(inner, shape=shape) @ left_face
        self.gauge = construct_coefficient_matrix(first, shape=shape)
        self.numjac = NumJac(shape)
        self.time_diag = keep

    def _source(self, u):
        """Recombination minus dissociation, per a_eq (1/s), in field 0."""
        p, out = self.film, np.zeros_like(u)
        out[:, 0] = p.kr * p.ae * u[:, 0]**2 - p.kd * (p.a0 / p.ae - u[:, 0])
        return out

    def _flux(self, u):
        """Fluxes J- and J+ - J- at the faces (per a_eq, y in units of L) and their derivatives."""
        p = self.film
        dp, dn = p.Dp / p.L**2, p.Dn / p.L**2
        g = (self.grad @ u.ravel()).reshape(-1, 2)
        af = (self.avg @ u.ravel()).reshape(-1, 2)[:, 0]
        jn = -dn * (g[:, 0] - af * g[:, 1])
        jp = -dp * (g[:, 0] + af * g[:, 1])
        return np.stack([jn, jp - jn], axis=1), g, af

    def _residual(self, u, c0, rhs, cur):
        p, n = self.film, self.n
        dp, dn = p.Dp / p.L**2, p.Dn / p.L**2
        flux, g, af = self._flux(u)
        s, js = self.numjac(self._source, u)
        res = (self.rows @ flux.ravel()).reshape(n, 2) + s
        res[:, 0] += c0 * u[:, 0] - rhs
        res[1:, 1] -= cur
        res[0, 1] = u[0, 1]
        k = np.empty((n + 1, 2, 2))                    # d flux / d gradient, one 2 x 2 block per face
        k[:, 0, 0], k[:, 0, 1] = -dn, dn * af
        k[:, 1, 0], k[:, 1, 1] = dn - dp, -(dp + dn) * af
        m = np.zeros((n + 1, 2, 2))                    # d flux / d face value
        m[:, 0, 0], m[:, 1, 0] = dn * g[:, 1], -(dp + dn) * g[:, 1]
        blocks = ((n + 1, 2, 1), (n + 1, 1, 2))
        jac = (self.rows @ (construct_coefficient_matrix(k, shape=blocks) @ self.grad
                            + construct_coefficient_matrix(m, shape=blocks) @ self.avg)
               + js + c0 * self.time_diag + self.gauge)
        # row 1 in units of the current at 51.2 C, row 0 in units of c0
        scale = np.empty((n, 2))
        scale[:, 0], scale[:, 1] = 1 / c0, 1 / self._current(5.12)
        scale[0, 1] = 1.0
        return res * scale, construct_coefficient_matrix(scale, shape=(n, 2)) @ jac

    def _current(self, i):
        """i/F in units of a_eq L per second."""
        return i / (F * self.film.ae * self.film.L)

    def march(self, i, T_end, nt, start=None):
        """March ``nt`` steps on t = T s^2 at constant current ``i`` (A/m2) and return a :class:`Trace`.

        ``start`` is a trace whose last state is the initial state (the rest period).
        """
        p, n = self.film, self.n
        cur = self.charge * self._current(i)
        u = np.ones((n, 2))
        u[:, 1] = -(self.x_c - self.x_c[0]) * cur * p.L**2 / (p.Dp + p.Dn)
        if start is not None:
            u = start.state.copy()
        s = np.linspace(0, 1, nt + 1)
        t = T_end * s**2
        states, old, dt_old, self.gap = [u], None, None, 0.0
        for dt in np.diff(t):
            c0, c1, c2 = _bdf2(dt, dt_old)
            rhs = c1 * u[:, 0] - (c2 * old[:, 0] if old is not None else 0.0)
            guess = u if old is None else u + dt / dt_old * (u - old)
            guess = np.column_stack([np.maximum(guess[:, 0], 0.5 * u[:, 0]), guess[:, 1]])
            sol = newton(lambda v: self._residual(v, c0, rhs, cur), guess, tol=self.tol,
                         backward_tol=max(1e-8, self.tol), maxfev=20)
            if not sol.success:
                raise RuntimeError(f"newton failed: {sol.message}")
            old, u, dt_old = u, sol.x, dt
            states.append(u)
            if i:                                      # the current row, whose round-off grows as 1/i
                j = self._flux(u)[0][1:-1, 1] / self._current(i)
                if self.tol <= 1e-9 and np.abs(j - self.charge).max() > 1e-12 * max(1.0, 5.12 / i):
                    raise RuntimeError("the current row is not converged")
                self.gap = max(self.gap, np.abs(j - 1).max())
        return self._trace(T_end, s, np.array(states), i, start)

    def _trace(self, T_end, s, states, i, start):
        p = self.film
        a, psi = states[:, :, 0], states[:, :, 1]
        g = self.charge * p.slope(i) * p.L / p.ae
        x = self.x_c
        a_l, a_r = a[:, 0], a[:, -1]
        if self.wall == "flux":                        # da/dy = -i/(2 F D+) at both walls
            a_l, a_r = a_l + g * x[0], a_r - g * (1 - x[-1])
        # J- = 0 at a wall makes psi - ln a constant there
        psi_l, psi_r = psi[:, 0] + np.log(a_l / a[:, 0]), psi[:, -1] + np.log(a_r / a[:, -1])
        if start is None:                              # the state at t = 0+ is flat: only the field exists
            a_l[0] = a_r[0] = 1.0
            psi_l[0], psi_r[0] = 0.0, p.instant_loss(self.charge * i) / VT
        tr = Trace(T_end, s, np.r_[0, x, 1] * p.L, p.ae * np.column_stack([a_l, a, a_r]),
                   VT * np.log(a_r / a_l), VT * (psi_r - psi_l), self.gap)
        tr.state = states[-1]
        return tr


def richardson(coarse, fine):
    """Extrapolate two marches (n, nt) and (2 n, 2 nt) to second order at the common times."""
    pick = slice(None, None, 2)
    out = Trace.__new__(Trace)
    out.T_end, out.s, out.y = coarse.T_end, coarse.s, None
    for name in ("dif", "mig", "tot", "a_li", "a_cath"):
        setattr(out, name, (4 * getattr(fine, name)[pick] - getattr(coarse, name)) / 3)
    out.current_error = max(coarse.current_error, fine.current_error)
    out.fine = fine
    out.profile = fine.profile
    return out


def two_species(film, i, T_end, n=60, start=None, **kw):
    """Richardson trace of the two-species model from (n, 2 n) and (2 n, 4 n) cells and steps."""
    pair = [TwoSpecies(film, m, **kw).march(i, T_end, 2 * m, None if start is None else s0)
            for m, s0 in zip((n, 2 * n), start.pair if start is not None else (None, None))]
    out = richardson(*pair)
    out.pair = pair
    return out


def reduced_march(film, i, T_end, n=80, nt=120, start=None):
    """Eq. 18 by finite volumes and variable-step BDF2, one tridiagonal system per step.

    The recombination term is linearised about the value extrapolated from the last two steps, which
    keeps second order. The potential follows from Eq. 19, integrated by the trapezoidal rule.
    """
    p = film
    x_f = tanh_faces(n) * p.L
    x = 0.5 * (x_f[1:] + x_f[:-1])
    h = np.diff(x_f)
    d = p.Da / np.diff(x)
    lo, up = d / h[1:], d / h[:-1]
    band = np.zeros((3, n))
    band[0, 1:], band[2, :-1] = -up, -lo
    diag = np.r_[up, 0] + np.r_[0, lo]
    g = p.slope(i)
    supply = np.full(n, p.kd * p.a0)
    supply[0] += p.Da * g / h[0]
    supply[-1] -= p.Da * g / h[-1]
    s = np.linspace(0, 1, nt + 1)
    a = np.full(n, p.ae) if start is None else start.a[-1, 1:-1].copy()
    out, old, dt_old = [a], None, None
    for dt in np.diff(T_end * s**2):
        c0, c1, c2 = _bdf2(dt, dt_old)
        rhs = c1 * a + supply
        star = a
        if old is not None:
            rhs -= c2 * old
            star = a + dt / dt_old * (a - old)
        band[1] = c0 + diag + p.kd + 2 * p.kr * star
        old, a, dt_old = a, solve_banded((1, 1), band, rhs + p.kr * star**2, check_finite=False), dt
        out.append(a)
    a = np.array(out)
    a = np.column_stack([a[:, 0] + g * x[0], a, a[:, -1] - g * (p.L - x[-1])])
    if start is None:
        a[0] = p.ae
    y = np.r_[0, x, p.L]
    with np.errstate(all="ignore"):                    # a depleted wall gives nan, which the callers test
        ln = np.log(a[:, -1] / a[:, 0])
        mig = -(i / (F * (p.Dp + p.Dn)) * np.trapezoid(1 / a, y, axis=1) + (p.Dp - p.Dn) / (p.Dp + p.Dn) * ln)
    return Trace(T_end, s, y, a, VT * ln, VT * mig)


def depletion_time(film, i, T_end, n=100):
    """Time at which the wall at the electrode runs out of mobile lithium (Eq. 18), s; extrapolated.

    ``nan`` when that does not happen within ``T_end``.
    """
    t = []
    for m in (n, 2 * n):
        tr = reduced_march(film, i, T_end, m, 2 * m)
        r = find_roots(lambda s: float(CubicSpline(tr.s, tr.a_cath)(s)), 0.0, 1.0, n_scan=200)["roots"]
        if len(r) > 1:
            raise RuntimeError(f"{len(r)} depletion times")
        if not r:
            return np.nan
        t.append(T_end * r[0]**2)
    return (4 * t[1] - t[0]) / 3


def wall_without_reaction(film, i, t, nterm=400):
    """Concentration at the lithium wall with kr = kd = 0 (series), mol/m3."""
    k = np.arange(1, 2 * nterm, 2)
    s = (np.exp(-(k * np.pi / film.L)**2 * film.Da * t) / k**2).sum()
    return film.ae + film.slope(i) * film.L * (0.5 - 4 / np.pi**2 * s)


def limit_long_film(film):
    """Largest steady current of a film much thicker than its reaction length, A/m2 (closed form)."""
    p, d = film, film.delta
    return 2 * F * p.Dp * np.sqrt(2 * p.kr * p.a0**3 / p.Da * (d**3 * (1 - d / 2) / (1 - d) - d**3 / 3))


def limiting_current(film):
    """Largest steady current of the film, A/m2, by quadrature.

    At this current a(L) = 0. The first integral of the steady Eq. 18 is
    (Da/2) a'^2 = phi(a) + C, with phi' = kr a^2 - kd (a0 - a). Equal slopes at both walls give phi(a(0)) =
    phi(0), and the film thickness fixes the slope.
    """
    p = film
    b = p.kd / p.kr
    top = (-b / 2 + np.sqrt(b * b / 4 + 4 * b * p.a0 / 3)) * 1.5          # a(0), from phi(a(0)) = 0
    g_inf = limit_long_film(p) / (2 * F * p.Dp)

    def curvature(a):                                  # (phi(a) - phi(a_eq)) / (a - a_eq)^2, times 2/Da
        return 2 / p.Da * (p.kr * (a + 2 * p.ae) / 3 + p.kd / 2)

    def thickness(log_eps):
        w = g_inf * np.exp(log_eps / 2) / np.sqrt(curvature(p.ae))        # a = a_eq + w sinh(v)
        ends = np.arcsinh((0 - p.ae) / w), np.arcsinh((top - p.ae) / w)

        def f(v):
            z = w * np.sinh(v)
            return 1 / np.sqrt(curvature(p.ae) * (1 / np.cosh(v))**2 + curvature(p.ae + z) * np.tanh(v)**2)
        return (quad(f, ends[0], 0, epsabs=0, epsrel=1e-11, limit=200)[0]
                + quad(f, 0, ends[1], epsabs=0, epsrel=1e-11, limit=200)[0])
    r = find_roots(lambda e: np.log(thickness(e) / p.L), -1000.0, 25.0, n_scan=60)["roots"]
    if len(r) != 1:
        raise RuntimeError(f"{len(r)} limiting currents")
    return 2 * F * p.Dp * g_inf * np.sqrt(1 + np.exp(r[0]))


def exchange_current(k1s, a_co, a_li_plus, a_lico, alpha):
    """Eq. 8 per unit area, A/m2."""
    return F * k1s * (a_co * a_li_plus)**alpha * a_lico**(1 - alpha)


# comparison with the drawn curves -------------------------------------------------------------------------
T_OFF = 65.85                                          # s, end of the current in Fig. 11 (last vertex)
T_OFFSET = 0.74                                        # s, CHOSEN: drawn time minus model time
T_ON = np.array([4, 6, 8, 10, 14, 18, 22, 26, 30, 36, 42, 48, 54, 60, 64.0])    # s, points on Fig. 11
T_REST = np.array([72, 80, 90, 100, 120, 150, 180.0])                         # s, after the switch-off
T_DENSE = np.arange(2.0, 65.0, 2.0)                    # s, the denser set
Y_FIG12 = np.linspace(0, 1500e-9, 31)                  # m, points on each profile of Fig. 12


def rms(x):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(x))))


class Drawn:
    """The drawn curves, read from the digitised tables at the comparison points."""

    def __init__(self, fig11, fig12, fig8a, fig8b):
        self.t11 = {c: g.sort_values("time_min", kind="stable") for c, g in fig11.groupby("component")}
        self.p12 = {k: g.sort_values("y_um", kind="stable") for k, g in fig12.groupby(["layer", "time_s"])}
        self.e8a, self.e8b = (f[f.component == "electrolyte"].sort_values("time_min", kind="stable")
                              for f in (fig8a, fig8b))
        self.on = np.array([self.fig11(c, T_ON) for c in ("dif", "mig")])
        self.profiles = {t: self.fig12(t, Y_FIG12) for t in (20, 50)}

    def fig11(self, name, t):
        """Fig. 11 at ``t`` s, mV."""
        c = self.t11[{"dif": "diffusion", "mig": "migration", "tot": "total"}[name]]
        return np.interp(np.asarray(t) / 60, c.time_min, c.eta_mV)

    def fig12(self, t, y):
        """Electrolyte profile of Fig. 12 at ``y`` m, mol/m3."""
        c = self.p12["electrolyte", t]
        return 1e3 * np.interp(np.asarray(y) * 1e6, c.y_um, c.a_kmol_m3)

    def fig8(self, panel, t):
        """Electrolyte line of Fig. 8a or 8b at ``t`` s, mV."""
        c = self.e8a if panel == "a" else self.e8b
        return np.interp(np.asarray(t) / 60, c.time_min, c.eta_mV)


def fit_electrolyte(drawn, free, start, a0_min=None, n=60, nt=90, offset_range=None):
    """Least squares of Eq. 18 on Figs. 11 and 12 with the time offset and the constants in ``free``.

    The residuals are the diffusion and migration parts at ``T_ON`` (weight 1 mV) and the profiles at 20 and
    50 s at ``Y_FIG12`` (weight 0.1 kmol/m3). ``free`` holds field names of :class:`Film`, or ``"area"`` for
    the electrode area in units of the printed 1 cm2, which scales the current density. The constants are
    fitted as logarithms (``delta`` as the logarithm of delta/(1 - delta), so it stays below 1) relative to
    ``start``, with ``a0`` at or above ``a0_min`` when that is given, and the offset (s) inside
    ``offset_range`` when that is given. Points that a large offset puts before
    the switch-on are taken at 1 ms.

    Returns
    -------
    dict
        ``film``, ``area``, ``offset`` (s), ``S`` (sum of squares), ``rms11`` (mV) and ``max12`` (kmol/m3).
    """
    free = list(free)
    shift = 10.0                                       # keeps the finite-difference step of every unknown finite
    odds = start.delta / (1 - start.delta)

    def unpack(v):
        ratio = {k: float(np.exp(w - shift)) for k, w in zip(free, v[1:])}
        area = ratio.pop("area", 1.0)
        new = {k: q * getattr(start, k) for k, q in ratio.items()}
        if "delta" in new:
            new["delta"] = ratio["delta"] * odds / (1 + ratio["delta"] * odds)
        return replace(start, **new), area, v[0] - shift

    def parts(v):
        film, area, off = unpack(v)
        t_on = np.maximum(T_ON - off, 1e-3)
        tr = reduced_march(film, 5.12 / area, max(t_on[-1], 50 - off), n, nt)
        if not np.all(np.isfinite(tr.tot)) or tr.a.min() <= 0:
            return None                                # a depleted wall: no overpotential exists
        e11 = np.array([tr.at(c, t_on) for c in ("dif", "mig")]) - drawn.on
        e12 = [(np.interp(Y_FIG12, tr.y, tr.at("a", t - off)) - drawn.profiles[t]) / 1e3 for t in (20, 50)]
        return e11, np.array(e12)

    def fun(v):
        e = parts(v)
        if e is None:
            return np.full(2 * T_ON.size + 2 * Y_FIG12.size, 300.0)
        return np.clip(np.r_[e[0].ravel(), e[1].ravel() / 0.1], -300, 300)

    lo, hi = np.full(len(free) + 1, shift - 12), np.full(len(free) + 1, shift + 12)
    lo[0], hi[0] = shift - 20, shift + 19
    if offset_range:
        lo[0], hi[0] = shift + offset_range[0], shift + offset_range[1]
    if a0_min and "a0" in free:
        lo[free.index("a0") + 1] = shift + np.log(a0_min / start.a0)
    v0 = np.full(len(free) + 1, shift)
    v0[0] += 0.7
    s = least_squares(fun, np.clip(v0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi),
                      x_scale=np.r_[0.3, np.full(len(free), 0.05)], diff_step=1e-5, max_nfev=400)
    e = parts(s.x)
    if e is None or not s.success:
        raise RuntimeError(f"fit of {free} failed: {s.message}")
    film, area, off = unpack(s.x)
    return dict(film=film, area=area, offset=float(off), S=2 * float(s.cost), rms11=rms(e[0]),
                max12=float(np.abs(e[1]).max()), nfev=s.nfev)


# studies: one function per group of claims, called with the page's configuration and with each defect ------

@dataclass(frozen=True)
class Config:
    """The page's configuration; a break row changes one entry."""

    printed: Film = Film()                             # Table II
    figure: Film = Film(kr=0.90e-6)                    # Table II with the other recombination constant
    electrode: Electrode = Electrode()
    face: str = "linear"
    wall: str = "flux"
    charge: float = 1.0
    loose_tol: float = 1e-6                            # Newton tolerance compared with the page's
    row_times: tuple = (1.0, 5.0, 20.0, 50.0, 60.0, 65.0)
    fit_start: Film = Film(kr=0.90e-6)                 # free fits start here
    fit_free: tuple = ("kr", "Dp", "Dn", "a0", "delta")
    refit_kr: float = 0.90e-8                          # held in the refits of the other constants
    kazemi: Film = Film(delta=0.04, kr=9.0e-9, Dp=6.0e-15, Dn=6.0e-17)     # Kazemi et al. (2019), Table II
    reuse_ratio: float = 5.0                           # smallest thickness over reaction length
    near_held: tuple = ((0.5e-6, 1.9e4, 0.57), (0.7e-6, 2.4e4, 0.45), (1.1e-6, 2.0e5, 0.054))  # kr, a0, delta
    near_free: tuple = ("Dp", "Dn", "a0", "delta")     # fitted at each held constant
    current: float = 5.12                              # 51.2 C, A/m2, for the measured discharge time
    alt_current: float = 5.0                           # the other reading of a C-rate, A/m2
    total_held: float = None                           # total lithium of the held fits; None: Table II, mol/m3

    @property
    def route(self):
        """Arguments of the two-species route."""
        return dict(face=self.face, wall=self.wall, charge=self.charge)


FACE_ROWS = (("a_li", "a_li_face_{}", ""), ("a_cath", "a_cathode_face_{}", ""), ("dif", "eta_diffusion_{}", "_mV"),
             ("mig", "eta_migration_{}", "_mV"), ("tot", "eta_total_{}", "_mV"))


def two_species_rows(cfg, slow=True):
    """Check-table rows of the two-species model, one march per printed time."""
    out = {}
    for lab, film in (("kr100", cfg.figure), ("krprinted", cfg.printed)):
        for t in cfg.row_times:
            tr = two_species(film, 5.12, t, **cfg.route)
            for name, stem, unit in FACE_ROWS:
                out[f"{stem.format(lab)}_{t:g}s{unit}"] = getattr(tr, name)[-1]
        if slow:
            out[f"eta_total_{lab}_3.2C_1100s_mV"] = two_species(film, 0.32, 1100.0, **cfg.route).tot[-1]
    return out


def closed_rows(cfg):
    """The other check-table rows: scales, limits and the electrode film."""
    p, e, i = cfg.printed, cfg.electrode, 5.12
    out = {}
    for lab, film in (("kr100", cfg.figure), ("krprinted", p)):
        out[f"lambda_{lab}_1_s"] = film.rate
        out[f"reaction_length_{lab}_um"] = film.length * 1e6
        out[f"lambda_L2_over_Da_{lab}"] = film.rate * film.L**2 / film.Da
        out[f"slowest_relaxation_{lab}_s"] = 1 / (film.rate + np.pi**2 * film.Da / film.L**2)
        out[f"limiting_current_{lab}_A_m2"] = limiting_current(film)
    out.update(kd_kr100_1_s=cfg.figure.kd, a_equilibrium=p.ae, D_ambipolar=p.Da, eta_instant_mV=p.instant_loss(i),
               kappa_S_m=p.conductivity, film_resistance_ohm_cm2=1e4 * p.L / p.conductivity,
               transference_number_li=p.Dp / (p.Dp + p.Dn),
               sand_time_noreaction_s=np.pi / p.Da * (p.ae / (2 * p.slope(i)))**2,
               depletion_time_krprinted_s=depletion_time(p, i, 75.0),
               a_li_face_noreaction_20s=wall_without_reaction(p, i, 20.0),
               x_mean_when_surface_full_51_2C=e.full_mean(i), charge_when_surface_full_51_2C_uAh_cm2=e.full_charge(i),
               time_when_surface_full_51_2C_s=e.full_time(i), charge_per_unit_x_uAh_cm2=e.charge_per_x,
               i0_printed_ks_x0_75_A_m2=exchange_current(5.1e-6, 0.25 * e.a_max, p.ae, 0.75 * e.a_max, 0.6))
    for old in ("51_2C", "x0_75"):
        out = {k.replace(old, old.replace("_", ".")): v for k, v in out.items()}
    for t in (20.0, 50.0):
        xs, xb = e.content(i, t, [0.0, e.M])
        xm = e.mean(i, t)
        out.update({f"x_surface_{t:g}s": xs, f"x_back_{t:g}s": xb, f"x_mean_{t:g}s": xm,
                    f"concentration_term_{t:g}s_mV": -VT * np.log(xs / (1 - xs) * (1 - xm) / xm)})
    return out


def study_rows(cfg, data, rows=None):
    """C2: worst gap to the collocation rows, in units of each row's tolerance."""
    rows = rows if rows is not None else two_species_rows(cfg, slow=False)
    ref = data.check
    return dict(c2_worst_over_rtol=max(abs(v / ref.value[k] - 1) / ref.rtol[k] for k, v in rows.items()))


def study_orders(cfg, data):
    """C3: orders of the total loss at 50 s on 30, 60 and 120 cells, and the effect of the Newton tolerance."""
    ref = data.check.value["eta_total_kr100_50s_mV"]

    def total(n, **kw):
        return TwoSpecies(cfg.figure, n, **cfg.route, **kw).march(5.12, 50.0, 2 * n).tot[-1]
    r = observed_orders(total, (30, 60, 120))
    e = np.abs(np.array(r["values"]) - ref)
    return dict(c3_order_reference_coarse=np.log2(e[0] / e[1]), c3_order_reference_fine=np.log2(e[1] / e[2]),
                c3_order_self=r["orders"][0],
                c3_newton_effect=abs(total(60, tol=cfg.loose_tol) - r["values"][1]) / e[2])


def study_end(cfg, data):
    """C4 and C10: the march to the end of the drawn current without a time offset, against Eq. 18."""
    out, gaps, red = {}, [], []
    for lab, film in (("figure", cfg.figure), ("printed", cfg.printed)):
        tr = two_species(film, 5.12, T_OFF, **cfg.route)
        two = richardson(*(reduced_march(film, 5.12, T_OFF, n, 2 * n) for n in (60, 120)))
        out[f"c10_loss_end_{lab}"] = -tr.tot[-1]
        out[f"c10_loss_50s_{lab}"] = -float(tr.at("tot", 50.0))
        gaps.append(tr.current_error)
        red.append(abs(tr.at("tot", 50.0) / two.at("tot", 50.0) - 1))
        red.append(abs(tr.tot[-1] / two.tot[-1] - 1))
    return out | dict(c4_current_gap=max(gaps), c2_reduction_gap=max(red))


def figure_scores(film, data, cfg, offset=T_OFFSET):
    """Gaps of one film to the drawn electrolyte curves; the traces are returned for the figures."""
    d = data.drawn
    end = T_OFF - offset
    tr = two_species(film, 5.12, end, **cfg.route)
    rest = two_species(film, 0.0, 180.0 - T_OFF, start=tr, **cfg.route)
    low = two_species(film, 0.32, 1100.0, **cfg.route)

    def gap(names, times, off):
        return np.array([tr.at(c, times - off) - d.fig11(c, times) for c in names])
    two, three = ("dif", "mig"), ("dif", "mig", "tot")
    t8 = np.arange(5.0, 51.0, 5.0)
    p12 = {o: max(np.abs(tr.profile(t - o, Y_FIG12) - d.profiles[t]).max() for t in (20, 50)) / 1e3
           for o in (0.0, offset)}
    on0 = two_species(film, 5.12, T_OFF, **cfg.route)
    rest0 = two_species(film, 0.0, 180.0 - T_OFF, start=on0, **cfg.route)
    out = dict(
        rest_no_offset=rms([rest0.at(c, T_REST - T_OFF) - d.fig11(c, T_REST) for c in two]),
        rms11=rms(gap(two, T_ON, offset)), rms11_no_offset=rms(gap(two, T_ON, 0.0)),
        rms11_dense=rms(gap(three, T_DENSE, offset)), rms11_dense_no_offset=rms(gap(three, T_DENSE, 0.0)),
        max11_dense_no_offset=np.abs(gap(three, T_DENSE, 0.0)).max(),
        time_of_max11=T_DENSE[np.abs(gap(three, T_DENSE, 0.0)).max(axis=0).argmax()],
        max12=p12[offset], max12_no_offset=p12[0.0],
        rest=rms([rest.at(c, T_REST - T_OFF) - d.fig11(c, T_REST) for c in two]),
        low=abs(low.tot[-1] - d.fig8("a", 1100.0)),
        rms8b_no_offset=rms(tr.at("tot", t8) - d.fig8("b", t8)), rms8b=rms(tr.at("tot", t8 - offset) - d.fig8("b", t8)),
        total_65=tr.tot[-1])
    return out, dict(on=tr, rest=rest, low=low)


def study_figures(cfg, data, keep=None):
    """C5, C6, C9 and C10: both films against Figs. 8a, 8b, 11 and 12."""
    names = dict(rms11="c5_rms", rms11_no_offset="c5_rms_no_offset", rms11_dense_no_offset="c5_dense_no_offset",
                 max12="c6_max", low="c9_low_current", rest="c9_rest",
                 rest_no_offset="c9_rest_no_offset", total_65="c10_total_65s",
                 rms8b_no_offset="c9_fig8b_no_offset")
    out = {}
    for lab, film in (("figure", cfg.figure), ("printed", cfg.printed)):
        if lab == "figure" or film != cfg.figure:      # a break row may give both the same constant
            scores, traces = figure_scores(film, data, cfg)
        out.update({f"{v}_{lab}": scores[k] for k, v in names.items()})
        if keep is not None:
            keep[lab] = scores, traces
        if lab == "figure":
            s = find_roots(lambda t: float(traces["on"].at("tot", t)) + 40, 0.05, 10.0, n_scan=100)["roots"]
            if len(s) != 1:
                raise RuntimeError(f"{len(s)} times with a loss of 40 mV")
            out["time_40mV"] = s[0]
    return out


SINGLE = ("Dp", "Dn", "delta", "a0", "L", "area")


def study_refits(cfg, data, keep=None):
    """C8: refits of the other constants at the recombination constant ``cfg.refit_kr``."""
    d, film = data.drawn, replace(cfg.printed, kr=cfg.refit_kr)
    top = data.top12
    single = {k: fit_electrolyte(d, (k,), film) for k in SINGLE}
    joint = ("Dp", "Dn", "a0", "delta")
    free = [fit_electrolyte(d, joint, s) for s in (film, replace(film, a0=1.2e4, delta=0.9))]
    bound = [fit_electrolyte(d, joint, s, a0_min=top)
             for s in (film, replace(film, a0=2.0e4, delta=0.55), replace(film, a0=2.0e5, delta=0.054))]
    six = [fit_electrolyte(d, SINGLE, s, a0_min=top, offset_range=(0.0, 1.5))
           for s in (film, replace(film, a0=2.0e4, delta=0.55))]
    best, held, wide = (min(f, key=lambda r: r["S"]) for f in (free, bound, six))
    if keep is not None:
        keep.update(single=single, free=free, bound=bound, best=best, held=held, wide=wide)
    return dict(c8_a0_over_drawn=best["film"].a0 / top, c8_a0_free=best["film"].a0 / 1e3,
                c8_rms_bounded=held["rms11"], c8_rms_free=best["rms11"],
                c8_single_best_rms=min(r["rms11"] for r in single.values()), c8_rms_six=wide["rms11"])


def study_near(cfg, data, keep=None):
    """C14: fits with the recombination constant held near the one of the drawn curves, and their limits."""
    fits = {k: fit_electrolyte(data.drawn, cfg.near_free, replace(cfg.printed, kr=k, a0=a0, delta=delta),
                               a0_min=data.top12) for k, a0, delta in cfg.near_held}
    limits = [limiting_current(r["film"]) / A_PER_C for r in fits.values()]
    if keep is not None:
        keep.update(fits=fits, limits=dict(zip(fits, limits)))
    rates = [r["film"].rate for r in fits.values()]
    totals = [r["film"].a0 / 1e3 for r in fits.values()]
    return dict(c14_near_a0_low=min(totals), c14_near_a0_high=max(totals), c14_near_rate_low=min(rates), c14_near_rate_high=max(rates), c14_near_worst_rms=max(r["rms11"] for r in fits.values()),
                c14_near_limit_low=min(limits), c14_near_limit_high=max(limits))


TOTAL_KR = {"05": 0.5e-6, "08": 0.8e-6, "09": 0.9e-6, "10": 1.0e-6, "11": 1.1e-6}


def study_total(cfg, data, keep=None):
    """C15: Fig. 11 with the constant held and the total lithium at its measured value.

    D+, D-, the mobile fraction and the time offset are fitted; the mobile concentration at the start of the
    search is that of Table II.
    """
    a0 = cfg.total_held or cfg.printed.a0
    delta = cfg.printed.ae / a0
    out = {}
    for lab, kr in TOTAL_KR.items():
        fits = [fit_electrolyte(data.drawn, ("Dp", "Dn", "delta"), replace(cfg.printed, kr=kr, a0=a0, delta=d),
                                n=120, nt=240) for d in (delta, 1.2 * delta)]
        out[f"c15_rms_total_{lab}"] = min(fits, key=lambda r: r["S"])["rms11"]
    return out


def study_alt(cfg, data):
    """Gap to Fig. 11 without the time offset when 51.2 C is ``cfg.alt_current``."""
    tr = two_species(cfg.figure, cfg.alt_current, T_OFF, **cfg.route)
    return dict(rms_no_offset_alt=rms([tr.at(c, T_ON) - data.drawn.fig11(c, T_ON) for c in ("dif", "mig")]))


def study_free_fit(cfg, data, keep=None):
    """C7: the recombination constant that the drawn curves return."""
    d, film = data.drawn, cfg.fit_start
    offset, alone = (fit_electrolyte(d, free, film, n=120, nt=240) for free in ((), ("kr",)))
    fits = [fit_electrolyte(d, cfg.fit_free, s) for s in (film, replace(film, kr=3e-7, a0=1.7e4, delta=0.6))]
    best = min(fits, key=lambda r: r["S"])
    if keep is not None:
        keep.update(offset=offset, alone=alone, best=best, fits=fits)
    return dict(fit_offset=offset["offset"], c7_kr_alone=alone["film"].kr / 0.90e-6,
                c7_kr_all_free=best["film"].kr / 0.90e-6)


def study_limit(cfg, data):
    """C11: largest steady current, its closed form and the constant at which it is the 51.2 C current."""
    a, b = limiting_current(cfg.figure), limiting_current(cfg.printed)
    r = find_roots(lambda k: limiting_current(replace(cfg.figure, kr=k)) - 5.12, 1e-7, 0.9e-6, n_scan=24,
                   log=True)["roots"]
    return dict(c11_limit_figure=a, c11_limit_printed=b, c11_rate_figure=a / A_PER_C, c11_rate_printed=b / A_PER_C,
                c11_rate_slow=limiting_current(replace(cfg.printed, kr=1e-12)) / A_PER_C,
                c11_closed_gap=1 - limit_long_film(cfg.figure) / a, c11_roots=len(r),
                c11_kr_at_51C=r[0] * 1e6 if len(r) == 1 else np.nan)


def study_electrode(cfg, data):
    """C12 and C13: the electrode of Table II against Figs. 12, 8b and 3."""
    e = cfg.electrode
    out = {}
    for t in (20, 50):
        c = data.drawn.p12["electrode", t]
        x = e.content(5.12, t - T_OFFSET, (c.y_um.to_numpy() - 1.5) * 1e-6)
        out[f"c12_rms_{t}s"] = rms(x * e.a_max / 1e3 - c.a_kmol_m3.to_numpy())
    q = e.full_charge(5.12)
    y20, y50 = (data.drawn.p12["electrode", t] for t in (20, 50))
    means = [np.trapezoid(c.a_kmol_m3, c.y_um) / np.ptp(c.y_um) * 1e3 for c in (y20, y50)]
    kazemi = replace(e, x0=11650.0 / e.a_max)          # their Table II, concentration at the start
    return out | dict(current_from_fig12=F * e.M * (means[1] - means[0]) / 30.0,
                      time_full_kazemi=kazemi.full_time(5.12),
                      measured_time=data.q_measured * 36.0 / cfg.current, c13_charge=q, c13_against_measured=q / data.q_measured - 1,
                      c13_against_fig8b=q / data.q_fig8b - 1, c13_time_full=e.full_time(5.12))


def reuse_gap(delta, ratio):
    """Relative gap of the closed-form limit to the quadrature for a film of ``ratio`` reaction lengths.

    The film has none of the page's constants: 10 um, a0 = 2e4 mol/m3, D+ = 3e-14 and D- = 1e-14 m2/s.
    """
    f = Film(L=1e-5, a0=2e4, kr=1e-6, delta=delta, Dp=3e-14, Dn=1e-14)
    f = replace(f, kr=f.kr * (ratio * f.length / f.L)**2)
    return limit_long_film(f) / limiting_current(f) - 1


def study_scales(cfg, data):
    """Loss at switch-on for two published sets of constants, and the range of the closed-form limit."""
    k = cfg.kazemi
    grid = [reuse_gap(d, cfg.reuse_ratio) for d in (0.001, 0.01, 0.04, 0.18, 0.5, 0.8, 0.95, 0.99)]
    start = data.drawn.p12["electrolyte", 0].a_kmol_m3.iloc[0] * 1e3       # mobile lithium drawn at t = 0
    cap = replace(cfg.printed, a0=data.top12, delta=start / data.top12)     # the smallest total the curves allow
    mig = data.drawn.t11["migration"]
    reached = mig.time_min[np.abs(mig.eta_mV) >= np.abs(cfg.printed.instant_loss(5.12))]
    return dict(rate_figure=100 * cfg.figure.rate, rate_printed_max=1e4 * cap.rate, kd_kazemi=k.kd,
                time_drawn_instant=60 * reached.min() if reached.size else np.nan,
                instant_loss=cfg.printed.instant_loss(5.12), instant_loss_kazemi=k.instant_loss(5.12),
                length_figure=cfg.figure.length * 1e6, length_printed=cfg.printed.length * 1e6,
                depletion_printed=depletion_time(cfg.printed, 5.12, 75.0),
                reuse_worst=max(abs(g) for g in grid))


STUDIES = dict(rows=study_rows, orders=study_orders, end=study_end, figures=study_figures, refits=study_refits,
               free=study_free_fit, near=study_near, total=study_total, alt=study_alt, limit=study_limit, electrode=study_electrode, scales=study_scales)


def run(cfg, only, data):
    """Claim values of the named studies for one configuration."""
    out = {}
    for name in only:
        out.update(STUDIES[name](cfg, data))
    return out

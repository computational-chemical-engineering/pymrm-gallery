"""Pulse and relaxation in a symmetric lithium cell with a binary electrolyte (page J3.20).

One salt balance per cell, solved with pymrm for many cells at once (cells along the last axis), the
evaluation recipes of Landesfeind and Gasteiger (2019, "LG") and Ehrl et al. (2017, "E2"), the linear finite
cell in closed form, and the studies of the page as functions of one configuration for the break table.

Units: concentrations in mol/L (M) in every property function, D in m2/s, times in s, U in V.
"""

from dataclasses import dataclass, replace

import numpy as np
from pymrm import (compute_boundary_values, construct_coefficient_matrix, construct_convflux_upwind, construct_div,
                   construct_grad, newton)
from pymrm.checks import check_jacobian, find_roots, observed_orders
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize_scalar

F, R = 96485.33212, 8.314462618        # C/mol, J/mol/K (CODATA)

# ------------------------------------------------------------------ printed constants
# LG Table II (A3090), D: p1..p4 of Eq. 18; LG Table III (A3095): p1 c^2 + p2 c + p3 per set-point temperature
D_P = {"DMC": (1.47e3, 1.33, -1.69e3, -5.63e2), "EMC": (1.01e3, 1.01, -1.56e3, -4.87e2),
       "FEC": (5.86e2, 1.33, -1.38e3, -5.82e2)}
TDF_P = {
    "DMC": {0: (7.79e-1, -1.76e-1, 1.08), 10: (7.00e-1, -7.02e-2, 1.17), 20: (4.88e-1, 2.56e-1, 1.22),
            30: (5.44e-1, 2.58e-1, 1.38), 40: (4.85e-1, 5.43e-1, 1.45), 50: (4.76e-1, 7.89e-1, 1.52)},
    "EMC": {0: (7.23e-1, 9.80e-2, 5.00e-1), 10: (7.36e-1, -1.55e-1, 8.63e-1), 20: (6.65e-1, -2.57e-1, 1.03),
            30: (3.70e-1, 7.60e-1, 7.17e-1), 40: (1.85e-2, 1.75, 4.80e-1), 50: (-3.29e-2, 1.76, 6.75e-1)},
    "FEC": {0: (8.37e-1, -3.70e-1, 4.79e-1), 10: (7.83e-1, -4.13e-1, 5.93e-1), 20: (6.18e-1, -2.60e-1, 5.40e-1),
            30: (1.33e-1, 1.13, 2.48e-1), 40: (2.90e-1, 6.54e-1, 5.28e-1), 50: (3.27e-2, 1.21, 4.30e-1)}}
T_P = {
    "DMC": {0: (8.94e-2, -3.76e-1, 4.12e-1), 10: (6.53e-2, -3.25e-1, 4.56e-1), 20: (2.73e-2, -2.53e-1, 5.00e-1),
            30: (1.84e-2, -2.00e-1, 5.57e-1), 40: (3.05e-3, -1.37e-1, 5.93e-1), 50: (-3.82e-3, -8.89e-2, 6.13e-1)},
    "EMC": {0: (1.04e-1, -3.38e-1, 2.13e-1), 10: (1.09e-1, -4.12e-1, 3.98e-1), 20: (1.40e-1, -5.74e-1, 5.57e-1),
            30: (2.97e-2, -2.10e-1, 4.92e-1), 40: (-1.39e-2, -9.01e-2, 5.26e-1), 50: (-5.87e-3, -1.30e-1, 6.12e-1)},
    "FEC": {0: (2.04e-1, -7.32e-1, 4.76e-1), 10: (2.08e-1, -7.92e-1, 6.08e-1), 20: (2.09e-1, -8.18e-1, 5.96e-1),
            30: (-4.75e-3, -1.46e-1, 4.77e-1), 40: (6.49e-2, -3.83e-1, 6.46e-1), 50: (2.77e-2, -2.80e-1, 6.34e-1)}}
# printed 90 % bounds of p1, p2, p3 of the t+ fits, as fractions (LG Table III)
T_BOUND = {("DMC", 20): (1.05, 0.31, 0.08), ("DMC", 50): (4.36, 0.59, 0.06), ("EMC", 20): (0.64, 0.51, 0.31),
           ("EMC", 50): (7.91, 1.16, 0.15)}
CELL_T = {-10: 265.65, 0: 275.65, 10: 285.15, 20: 293.15, 30: 303.15, 40: 313.15, 50: 323.15}  # K, LG A3081
CURRENT = {-10: 100e-6, 0: 300e-6, 10: 300e-6, 20: 300e-6, 30: 300e-6, 40: 300e-6, 50: 500e-6}  # A, LG Table I
TEMPS = (0, 10, 20, 30, 40, 50)
SOLVENTS = {"DMC": "EC:DMC", "EMC": "EC:EMC", "FEC": "EMC:FEC"}


@dataclass(frozen=True)
class Cell:
    """A symmetric cell: separator thickness (m), porosity, tortuosity, electrode area (m2)."""

    L: float = 500e-6
    eps: float = 0.30
    tau: float = 4.8
    area: float = 2.27e-4

    def __post_init__(self):
        if not (0 < self.L < 0.01 and 0 < self.eps <= 1 and self.tau >= 1 and self.area > 0):
            raise ValueError("Cell: L in m (below 0.01), 0 < eps <= 1, tau >= 1, area in m2")


LG_CELL = Cell()                                  # LG A3081, A3082, A3080 (porosity)
E2_CELL = Cell(eps=0.55, tau=2.6)                 # simulated cell, Ehrl et al. part I, Table II (A831)


@dataclass(frozen=True)
class Electrolyte:
    """Property functions of concentration (M) at one temperature ``T`` (K).

    ``D`` in m2/s, ``t`` the transference number, ``tdf`` the thermodynamic factor 1 + dln f/dln c.
    """

    D: callable
    t: callable
    tdf: callable
    T: float

    def scaled(self, q):
        """The electrolyte with 1 - t divided by ``q`` and tdf multiplied by it; tdf (1 - t) is unchanged."""
        return Electrolyte(self.D, lambda c: 1 - (1 - self.t(c)) / q, lambda c: self.tdf(c) * q, self.T)

    def a(self, c):
        """Factor a = tdf (1 - t), LG Eq. 9."""
        return self.tdf(c) * (1 - self.t(c))


def poly(p, c):
    """p1 c^2 + p2 c + p3."""
    return (p[0] * c + p[1]) * c + p[2]


def d_lg(solvent, c, T):
    """LG Eq. 18: diffusivity in m2/s at ``c`` (M) and ``T`` (K)."""
    p = D_P[solvent]
    return p[0] * np.exp(p[1] * c + p[2] / T + p[3] * c / T) * 1e-10


def lg_electrolyte(solvent, th, d_factor=1.0):
    """LG set at set-point temperature ``th`` (C): D of Table II at the cell temperature, t and tdf of Table III."""
    T = CELL_T[th]
    return Electrolyte(lambda c: d_factor * d_lg(solvent, c, T), lambda c: poly(T_P[solvent][th], c),
                       lambda c: poly(TDF_P[solvent][th], c), T)


# Ehrl et al. part I, Table II (A831). The temperature is not printed there; it cancels in t.
E2_ELECTROLYTE = Electrolyte(lambda c: 2.84e-10 * np.exp(-0.45 * c), lambda c: 0.4 + 0.2 * c - 0.125 * c**2,
                             lambda c: 1 - 0.5 * 3.95 * np.sqrt(c) / (1 + 63.05 * np.sqrt(c))**2 + 0.907 * c, 298.15)


# ------------------------------------------------------------------ linear finite cell, closed form
_N2 = (np.pi * np.arange(1, 4001, 2.0))**2


def surf(fo):
    """Face deviation over (gradient at the electrode times L/2) after a constant flux for Fo = D* t / L^2."""
    fo = np.asarray(fo, float)
    s = 1 - 8 * np.sum(np.exp(-_N2 * fo[..., None]) / _N2, axis=-1)
    return np.where(fo > 1e-5, s, half_space(fo))


def half_space(fo):
    """The same for semi-infinite diffusion: 4 sqrt(Fo/pi)."""
    return 4 * np.sqrt(np.asarray(fo, float) / np.pi)


def rho(fo):
    """U at the end of the pulse in the finite cell over the semi-infinite value."""
    return surf(fo) / half_space(fo)


def rest_of_x(x):
    """(t - T_I)/T_I at x = 1 - tau*, with tau* = sqrt(T_I)/(sqrt(t) + sqrt(t - T_I))."""
    return ((1 / (1 - x) - (1 - x)) / 2)**2


def relaxation(fo, x):
    """U/U(T_I) of the linear finite cell at x = 1 - tau*."""
    r = rest_of_x(np.asarray(x, float))
    return (surf(fo * (1 + r)) - surf(fo * r)) / surf(fo)


def fit_line(x, y):
    """Slope and intercept of a straight line."""
    k, b = np.polyfit(x, y, 1)
    return k, b


def rho_window(fo, window, m=61):
    """rho with U(T_I) extrapolated from a straight line through ``window`` in x, as LG do (A3087)."""
    x = np.linspace(*window, m)
    return fit_line(x, relaxation(fo, x))[1] * float(rho(fo))


def relaxation_slope(fo, x):
    """-d(U/U(T_I))/dx of the linear finite cell, from the differentiated series."""
    p, dp = (1 / (1 - x) - (1 - x)) / 2, (1 / (1 - x)**2 + 1) / 2
    ds = lambda f: 8 * np.sum(np.exp(-_N2 * f)) if f > 1e-5 else 2 / np.sqrt(np.pi * f)
    return -(ds(fo * (1 + p * p)) - ds(fo * p * p)) * fo * 2 * p * dp / float(surf(fo))


def s_shape(fo, x_early=0.10):
    """Steepest slope over the slope at ``x_early``: the strength of the s-shape. Scan, then bounded search."""
    xs = np.linspace(x_early, 0.97, 120)
    v = np.array([relaxation_slope(fo, x) for x in xs])
    up = np.diff(v) > 0
    if np.sum(up[1:] != up[:-1]) != 1:
        raise RuntimeError("the slope has no single interior maximum")
    i = int(np.flatnonzero(up)[-1]) + 1
    m = minimize_scalar(lambda x: -relaxation_slope(fo, x), bounds=(xs[i - 1], xs[i + 1]), method="bounded",
                        options={"xatol": 1e-9})
    return -m.fun / v[0], m.x


# ------------------------------------------------------------------ the cell in pymrm
@dataclass(frozen=True)
class Pulse:
    """One experiment: electrolyte, cell, start concentration (M), current (A), duration (s), window in x."""

    el: Electrolyte
    cell: Cell
    c0: float
    current: float
    T_I: float
    window: tuple = (0.075, 0.225)

    def __post_init__(self):
        if not (self.c0 > 0 and self.current > 0 and self.T_I > 0 and 0 < self.window[0] < self.window[1] < 1):
            raise ValueError("Pulse: c0 (M), current (A) and T_I (s) positive, window inside (0, 1)")
        if not 1e-14 < float(self.el.D(self.c0)) < 1e-7:
            raise ValueError("Pulse: the diffusivity must be in m2/s")


@dataclass(frozen=True)
class Grid:
    """Cells, pulse steps and rest steps; ``refine`` multiplies all three."""

    n: int = 50
    n_pulse: int = 40
    n_rest: int = 80
    stretch: float = 3.0

    def refine(self, k):
        return replace(self, n=self.n * k, n_pulse=self.n_pulse * k, n_rest=self.n_rest * k)


class PulseBatch:
    r"""Pulse and rest of several cells, solved together; unknown c with shape (n, number of cells), in M.

    LG Eq. 1 with div i = 0, written for the anion flux and divided by the porosity,

        dc/dt = -dJ/dx,   J = -(D/tau) dc/dx - (1 - t(c)) i / (F eps),   J = 0 at both electrodes,

    in z = x/L. Time runs in s = sqrt(t/T_I) in the pulse and sigma = sqrt((t - T_I)/t_rest) in the rest, where the
    solution starts linearly in s; BDF2 with variable steps, first step implicit Euler.
    """

    def __init__(self, pulses, grid=Grid(), face="extrapolated"):
        self.p, self.grid, self.face = list(pulses), grid, face
        g = lambda f: np.array([f(q) for q in self.p], float)
        self.T_I, self.c0 = g(lambda q: q.T_I), g(lambda q: q.c0)
        self.L, self.T = g(lambda q: q.cell.L), g(lambda q: q.el.T)
        self.k = g(lambda q: 1 / q.cell.tau / q.cell.L**2)                    # D*/L^2 = k D, 1/s
        # i/(F eps L) in M/s; the salt collects at the anode, z = 0
        self.w = g(lambda q: q.current / q.cell.area / F / q.cell.eps / q.cell.L / 1e3)
        n, m = grid.n, len(self.p)
        xi = np.linspace(-1, 1, n + 1)
        self.z_f = 0.5 * (1 + np.tanh(grid.stretch * xi) / np.tanh(grid.stretch))
        self.z_f[0], self.z_f[-1] = 0.0, 1.0
        self.z_c = 0.5 * (self.z_f[1:] + self.z_f[:-1])
        self.shape = (n, m)
        # electrodes: J = 0 (no anion passes), so diffusion and migration cancel there. The gradient operator is
        # built with dc/dn = 0 and the migration term is switched off at the two end faces, which gives J = 0.
        zero = {"a": 1, "b": 0, "d": 0}
        self.grad, _ = construct_grad(self.shape, self.z_f, self.z_c, bc=(zero, zero), axis=0)
        self.div = construct_div(self.shape, self.z_f, nu=0, axis=0)                     # nu = 0: Cartesian
        self.inside = np.ones((n + 1, 1))
        self.inside[[0, -1]] = 0.0
        # linear interpolation to the faces: the value of the cell on the left plus the gradient times the distance;
        # the values at the two end faces are not used: gradient and migration are zero there
        left, _ = construct_convflux_upwind(self.shape, self.z_f, self.z_c, bc=(zero, zero), v=1.0, axis=0)
        reach = np.zeros((n + 1, m))
        reach[1:] = (self.z_f[1:] - self.z_c)[:, None]
        self.avg = left + construct_coefficient_matrix(reach, shape=self.shape, axis=0) @ self.grad
        self.eye = construct_coefficient_matrix(np.ones(self.shape), shape=self.shape)

    def _prop(self, name, c):
        """Property ``name`` of every cell at its column of ``c``."""
        return np.stack([getattr(q.el, name)(c[:, j]) for j, q in enumerate(self.p)], axis=1)

    def rate(self, c, on):
        """dc/dt (M/s) and its Jacobian; ``on`` is 1 in the pulse and 0 in the rest."""
        n, m = self.shape
        cf = (self.avg @ c.ravel()).reshape(n + 1, m)
        g = (self.grad @ c.ravel()).reshape(n + 1, m)
        h = 1e-5 * np.maximum(cf, 1e-3)
        D, dD = self.k * self._prop("D", cf), self.k * (self._prop("D", cf + h) - self._prop("D", cf - h)) / (2 * h)
        J = -D * g
        dJ = -dD * g
        if on:
            J = J - self.inside * (1 - self._prop("t", cf)) * self.w
            dJ = dJ + self.inside * (self._prop("t", cf + h) - self._prop("t", cf - h)) / (2 * h) * self.w
        diag = lambda v: construct_coefficient_matrix(v, shape=self.shape, axis=0)
        jac = -self.div @ (diag(-D) @ self.grad + diag(dJ) @ self.avg)
        return -(self.div @ J.ravel()), jac

    def _march(self, c, s, scale, on, keep):
        """March dc/ds = 2 s scale dc/dt over the nodes ``s``; ``scale`` is the time unit of each cell."""
        hist, old = [c], None
        for j in range(1, len(s)):
            h = s[j] - s[j - 1]
            w = 0.0 if old is None else h / (s[j - 1] - s[j - 2])
            a0, a1, a2 = (1 + 2 * w) / (1 + w), -(1 + w), w * w / (1 + w)
            known = a1 * c + (0 if old is None else a2 * old)
            f = 2 * s[j] * h * np.broadcast_to(scale, self.shape)
            Fm = construct_coefficient_matrix(f, shape=self.shape)

            def residual(y):
                r, jac = self.rate(y, on)
                return a0 * y.ravel() + known.ravel() - f.ravel() * r, a0 * self.eye - Fm @ jac

            guess = c if old is None else c + w * (c - old)
            guess = np.where(guess > 0.2 * c, guess, c)
            sol = newton(residual, guess, tol=1e-10, maxfev=30)
            if not sol.success:
                raise RuntimeError(f"newton failed at node {j}: {sol.message}")
            old, c = c, np.asarray(sol.x).reshape(self.shape)
            if keep:
                hist.append(c)
        return hist if keep else c

    def faces(self, c, on):
        """Concentrations at the anode (z = 0) and the cathode (z = 1), second order (first with ``face='cell'``)."""
        if self.face == "cell":
            return c[0], c[-1]
        v = [c[0].copy(), c[-1].copy()]
        for _ in range(60):
            bc = []
            for side, sgn in ((0, 1.0), (1, 1.0)):
                y = v[side]
                D = np.array([q.el.D(y[j]) for j, q in enumerate(self.p)]) * self.k
                omt = np.array([1 - q.el.t(y[j]) for j, q in enumerate(self.p)])
                grad = -on * omt * self.w / D                       # J = 0 at the electrode: D* dc/dz = -(1 - t) i/(F eps)
                # outward normal: dc/dn = -dc/dz at z = 0 and +dc/dz at z = 1
                bc.append({"a": 1, "b": 0, "d": (-grad if side == 0 else grad)[None, :]})
            left, _, right, _ = compute_boundary_values(c, self.z_f, self.z_c, bc=tuple(bc), axis=0)
            new = [np.ravel(left), np.ravel(right)]
            step = max(np.max(np.abs(p - q)) for p, q in zip(new, v))
            v = new
            if step < 1e-13:
                return v[0], v[1]
        raise RuntimeError("the face values did not converge")

    def voltage(self, c, on):
        """LG Eq. 6 between the two faces: U = (2RT/F) int tdf (1 - t)/c dc, 24-point Gauss rule in ln c."""
        ca, cb = self.faces(c, on)
        x, w = np.polynomial.legendre.leggauss(24)
        la, lb = np.log(ca), np.log(cb)
        c_q = np.exp(lb + (la - lb) * (x[:, None] + 1) / 2)
        a = self._prop("tdf", c_q) * (1 - self._prop("t", c_q))
        return 2 * R * self.T / F * (la - lb) / 2 * (w @ a)

    def solve(self, rest=True):
        """Run the pulse and the rest. Returns a dictionary with the faces, voltages and profiles."""
        g = self.grid
        c = np.tile(self.c0, (g.n, 1)) * 1.0
        c = self._march(c, np.linspace(0, 1, g.n_pulse + 1), self.T_I, 1, False)
        vol = np.diff(self.z_f)
        out = {"c_end": c, "faces": self.faces(c, 1), "U_end": self.voltage(c, 1),
               "salt": float(np.max(np.abs(vol @ c / self.c0 - 1)))}
        if not rest:
            return out
        # long enough for U < 0.3 mV and for the whole window; the late decay rate is pi^2 D*/L^2
        m = np.pi**2 * self.k * np.array([q.el.D(q.c0) for q in self.p])
        t_rest = np.maximum((np.log(np.maximum(out["U_end"] / 3e-4, 1.0)) + 0.7) * 1.15 / m,
                            1.2 * self.T_I * np.array([rest_of_x(q.window[1]) for q in self.p]))
        e = np.linspace(0, 1, g.n_rest + 1)
        sigma = np.expm1(2.0 * e) / np.expm1(2.0)
        hist = self._march(c, sigma, t_rest, 0, True)
        out |= {"sigma": sigma, "t_rest": t_rest,
                "U": np.stack([self.voltage(h, 0) for h in hist])}
        out["salt"] = max(out["salt"], float(np.max(np.abs(vol @ hist[-1] / self.c0 - 1))))
        return out


# ------------------------------------------------------------------ the recipes
@dataclass(frozen=True)
class Recipe:
    """How a voltage trace is evaluated: end (V) and start (fraction) of the late range, LG A3086."""

    u_floor: float = 3e-4
    late: tuple = (0.15, 1.0)
    eps_factor: float = 1.0


def evaluate(batch, out, recipe=Recipe()):
    """LG Eqs. 3, 9, 11, 13 and 14 for every cell of a solved batch.

    Returns arrays: ``Dstar`` (Eq. 3), ``U0`` (window extrapolation), ``b`` (Eq. 11), ``t`` and ``tdf`` (Eqs. 13, 14),
    ``D_ratio``, ``b_ratio`` (over the input of the cell), ``slope`` (slope over intercept in the window).
    """
    res = {k: [] for k in ("Dstar", "U0", "b", "t", "tdf", "D_ratio", "b_ratio", "slope")}
    for j, q in enumerate(batch.p):
        if out["U_end"][j] < 1.5 * recipe.u_floor:
            raise ValueError(f"cell {j}: U is {1e3 * out['U_end'][j]:.2f} mV at the end of the pulse, too close to the "
                             f"floor of {1e3 * recipe.u_floor} mV; use a larger current or a longer pulse")
        U = CubicSpline(out["sigma"], out["U"][:, j])
        at = lambda t: U(np.sqrt(t / out["t_rest"][j]))
        x = np.linspace(*q.window, 61)
        k, U0 = fit_line(x, at(rest_of_x(x) * q.T_I))
        hit = find_roots(lambda s: float(U(s)) - recipe.u_floor, 0.0, 1.0)["roots"]
        if len(hit) != 1:
            raise RuntimeError(f"{len(hit)} times with U = {recipe.u_floor} V in cell {j}")
        t_e = hit[0]**2 * out["t_rest"][j]
        t = np.linspace(max(recipe.late[0], 1e-3) * t_e, recipe.late[1] * t_e, 201)
        m_ln = -fit_line(t, np.log(at(t)))[0]
        Dstar = q.cell.L**2 / np.pi**2 * m_ln
        b = b_factor(U0, Dstar, q, recipe.eps_factor)
        a, omt = q.el.a(q.c0), 1 - q.el.t(q.c0)
        for key, v in (("Dstar", Dstar), ("U0", U0), ("b", b), ("t", 1 - b / a), ("tdf", a * a / b),
                       ("D_ratio", Dstar * q.cell.tau / q.el.D(q.c0)), ("b_ratio", b / (a * omt)),
                       ("slope", k / U0)):
            res[key].append(float(v))
    return {k: np.array(v) for k, v in res.items()}


def b_factor(U0, Dstar, q, eps_factor=1.0):
    """LG Eq. 11 (E2 Eqs. 25 and 26 times sqrt(D*)): b = tdf (1 - t)^2 from U(T_I)."""
    return (np.sqrt(Dstar) * np.sqrt(np.pi) / 8 * F**2 / (R * q.el.T) * q.cell.area * q.cell.eps * eps_factor
            * q.c0 * 1e3 * U0 / (q.current * np.sqrt(q.T_I)))


def correct(pulses, grid=Grid(), q0=None, recipe=Recipe(), tol=1e-6, maxit=25):
    """Find q such that the electrolyte ``scaled(q)`` in the cell is reported as the given one.

    ``pulses`` carry the reported electrolyte. Returns a dictionary with q, the t and tdf the cell model needs, the
    values the recipe reports for them, and the number of passes.
    """
    q = np.array([rho_window(fo_of(p), p.window) for p in pulses]) if q0 is None else np.array(q0, float)
    for it in range(1, maxit + 1):
        b = PulseBatch([replace(p, el=p.el.scaled(v)) for p, v in zip(pulses, q)], grid)
        out = b.solve()
        e = evaluate(b, out, recipe)
        if np.max(np.abs(e["b_ratio"] - q)) < tol:
            break
        q = e["b_ratio"]
    else:
        raise RuntimeError("the correction did not converge")
    t = np.array([p.el.scaled(v).t(p.c0) for p, v in zip(pulses, q)])
    tdf = np.array([p.el.scaled(v).tdf(p.c0) for p, v in zip(pulses, q)])
    return {"q": q, "t": t, "tdf": tdf, "t_reported": e["t"], "tdf_reported": e["tdf"], "passes": it,
            "D_ratio": e["D_ratio"], "salt": out["salt"], "faces": out["faces"], "U_end": out["U_end"], "t_rest": out["t_rest"]}


def pulse_bias(D, tau, L, T_I, window=(0.075, 0.225)):
    """Fo and the factor q of the linear finite cell for a pulse of ``T_I`` seconds.

    ``D`` is the diffusivity in the free electrolyte (m2/s), ``tau`` the tortuosity in D* = D/tau, ``L`` the distance
    between the electrodes (m). A recipe with t = 1 - b/a reports 1 - t too low by q and the thermodynamic factor too
    high by 1/q. Raises for values that cannot be in these units, and for a pulse below 20 s: a time in minutes would
    report no bias.
    """
    if T_I < 20:
        raise ValueError(f"T_I = {T_I} s: the pulse is given in seconds, at least 20")
    if not (1e-14 < D < 1e-7 and tau >= 1 and 0 < L < 0.01 and 0 < window[0] < window[1] < 1):
        raise ValueError("D in m2/s, tau >= 1, L in m, T_I in s, window inside (0, 1)")
    fo = D / tau * T_I / L**2
    return fo, rho_window(fo, window)


def fo_of(p, tau_power=1):
    """Fo = D* T_I / L^2 of a pulse, D* = D/tau (LG Eq. 3)."""
    return float(p.el.D(p.c0) / p.cell.tau**tau_power * p.T_I / p.cell.L**2)


def steady_ends(el, cell, c0, current, tau=None):
    """Steady faces (cathode, anode) by quadrature: i L tau/(F eps) = int D/(1 - t) dc, with the salt conserved."""
    x, w = np.polynomial.legendre.leggauss(60)
    G = lambda c: el.D(c) / (1 - el.t(c))
    need = current / cell.area * cell.L * (cell.tau if tau is None else tau) / cell.eps / F / 1e3

    def integral(cb, ca, f):
        c = cb + (ca - cb) * (x + 1) / 2
        return (ca - cb) / 2 * float(w @ (G(c) * f(c)))

    def anode(cb):
        r = find_roots(lambda ca: (integral(cb, ca, np.ones_like) - need) / need, cb, cb + 2.0, xtol=1e-14)["roots"]
        if len(r) != 1:
            raise RuntimeError("no single anode value")
        return r[0]

    r = find_roots(lambda cb: integral(cb, anode(cb), lambda c: c - c0) / need, 0.3 * c0, 0.9999 * c0, n_scan=12,
                   xtol=1e-14)["roots"]
    if len(r) != 1:
        raise RuntimeError("no single steady state")
    return r[0], anode(r[0])


# ------------------------------------------------------------------ Nyman et al. (2008), Valoen and Reimers (2005)
def nyman(c, sign=1, tdf_one=False, ions=2):
    """Nyman et al. Tables 1 and 3 at 25 C, ``c`` in M. ``ions``: c_tot = c_0 + ions c (reading)."""
    d = 8.794e-11 * c**2 - 3.972e-10 * c + 4.862e-10
    t0 = -0.1287 * c**3 + 0.4106 * c**2 - 0.4717 * c + 0.4492
    tdf = 1.0 if tdf_one else (0.28687 * c**2 + sign * 0.74678 * c + 0.44103) / (1 - t0)
    v = 1 - 1e3 * c * 59e-6
    c_s = v / 87e-6                                       # solvent, mol/m3
    factor = tdf * (c_s + ions * 1e3 * c) / c_s
    return {"D_thermo": d, "t_solvent": t0, "tdf": tdf, "factor": factor, "D_fick": d * factor * v,
            "t_room": 1 - (1 - t0) * v}


def valoen_d(c, T, log10=True):
    """Valoen and Reimers Eqs. 14 to 16 with Table II, m2/s; ``log10`` is the reading that gives their magnitude."""
    e = -4.43 - 54 / (T - 229 - 5.0 * c) - 0.22 * c
    return 1e-4 * (10.0**e if log10 else np.exp(e))


# ------------------------------------------------------------------ studies: one configuration, one dictionary
# Independent values of t+ (and one tdf) at 1 M: label, set compared with, temperature (C), value, same solvent
INDEPENDENT = (
    ("Farkhondeh et al., EC:DMC, 25 C", "DMC", 25, 0.42, True),              # LG A3092
    ("Nyman et al., EC:EMC, 25 C, solvent frame", "EMC", 25, None, True),    # Table 3
    ("Nyman et al., EC:EMC, 25 C, room frame", "EMC", 25, None, True),       # Table 1
    ("Valoen and Reimers, PC/EC/DMC, 21 C", "DMC", 20, 0.38, False),         # A886
    ("Lehnert et al. 2025, eNMR, EC:EMC, 20 C", "EMC", 20, 0.343, True),     # arXiv 2512.13225, Table 2
    ("Lehnert et al. 2025, simulation, EC:EMC, 20 C", "EMC", 20, 0.373, True),
    ("Krachkovskiy et al., NMR, EC:DMC, 5 C", "DMC", 5, 0.35, True),         # LG A3092, A3093
    ("Krachkovskiy et al., NMR, EC:DMC, 35 C", "DMC", 35, 0.32, True))
FIG7_TI = (30, 75, 150, 300, 400, 500, 1000, 2000, 3000)
GRID_C = (0.1, 0.5, 1.0, 1.5, 2.0, 3.0)


@dataclass(frozen=True)
class Config:
    """Everything a study reads; a break row replaces fields."""

    grid: Grid = Grid().refine(2)
    ladder: tuple = (1, 2, 4, 8)
    result_level: int = 2                   # refinement whose error the ladder reports (that of ``grid``)
    face: str = "extrapolated"
    nyman_sign: int = 1
    nyman_tdf_one: bool = False
    steady_tau: float = None                # tortuosity in the quadrature route only
    late: tuple = (0.15, 1.0)               # late range of LG Eq. 3
    eps_factor: float = 1.0                 # porosity used by the recipe over that of the cell
    T_I: float = 900.0
    short: float = 120.0
    middle: float = 300.0
    tau_power: int = 1                      # power of tau in D* of the closed form (2: length L tau)
    fig7_route: str = "given tdf"           # or "b/a", the 2019 recipe
    fig7_long: str = "b/a"
    corrected: bool = True
    d_factor: float = 1.0
    d_measured: tuple = (3.0e-10, 3.9e-10)  # LG A3091, 1 M EC:DMC, 20 and 30 C
    corner_centres: tuple = (0.10, 0.15, 0.25)
    corner_d: tuple = (0.85, 1.0, 1.15)
    e2_tau: float = 2.5
    e2_d: float = 2.36e-10                  # Ehrl et al. part I, Eq. 18 (A835)
    criterion_star: bool = True
    x_early: float = 0.10
    fig6_fo_factor: float = 1.0
    fit_shift: int = 0                      # independent values: temperature of the printed fit minus their own, K
    fig6_shift: float = 0.0                 # shift of the printed windows in x
    low_temps: tuple = (10, 20, 30, 40, 50)  # 0.1 M EC:DMC; the authors discard -10 C, and 0 C is left out (CHOSEN)
    forward: float = None                    # pulse (s) of the last forward run; None: that of T_I
    fig6_measured: bool = True              # Fig. 6: compare the fits of the measured diffusivity (False: that of Table II)
    fig6_scale: bool = True                 # Fig. 6: the cell alone is fitted with a free scale
    fig6_d_factor: float = 1.0              # factor on the measured diffusivity of Fig. 8e


def lg_pulse(cfg, solvent, th, c0, win, T_I=None, d_factor=None, window=None):
    """The 2019 experiment at one condition."""
    return Pulse(lg_electrolyte(solvent, th, cfg.d_factor if d_factor is None else d_factor), LG_CELL, c0,
                 CURRENT[th], cfg.T_I if T_I is None else T_I, window or win[th])


_SOLVED = {}                                # solves kept within a run, by all their inputs


def study_ladder(cfg, data):
    p = [lg_pulse(cfg, s, th, 1.0, data["win"]) for s, th in (("DMC", 20), ("DMC", 50), ("EMC", 50))]
    runs = {}

    def solve(k):
        key = ("ladder", k, cfg.face, cfg.T_I, cfg.d_factor)        # every input of these solves
        if key not in _SOLVED:
            b = PulseBatch(p, Grid().refine(k), face=cfg.face)
            o = b.solve()
            _SOLVED[key] = np.r_[o["U_end"] * 1e3, o["faces"][0], evaluate(b, o)["b_ratio"]]
        runs[k] = _SOLVED[key]
        return runs[k]

    orders = []
    for j in range(3):
        r = observed_orders(lambda k: (runs[k] if k in runs else solve(k))[j], cfg.ladder)
        orders += list(r["orders"])
    a, b = runs[cfg.ladder[-2]], runs[cfg.ladder[-1]]
    lim = b + (b - a) / 3                                  # second order, from the two finest levels
    chk = np.array([data["check"][n] for n in data["ladder_names"]])
    prod = runs[cfg.result_level]
    return {"c3_order_min": min(orders), "c3_order_max": max(orders), "c3_rich_gap": np.max(np.abs(lim[:3] / chk[:3] - 1)),
            "c3_grid_error": np.max(np.abs(prod[:3] / lim[:3] - 1)), "ladder": runs, "limit": lim, "orders": orders,
            "c3_b_error": np.max(np.abs(prod[6:] / lim[6:] - 1))}


def study_steady(cfg, data):
    p = replace(lg_pulse(cfg, "DMC", 20, 1.0, data["win"]), T_I=60000.0)
    b = PulseBatch([p], cfg.grid, face=cfg.face)
    o = b.solve(rest=False)
    ca, cb = (float(v[0]) for v in o["faces"])
    qb, qa = steady_ends(p.el, p.cell, 1.0, p.current, tau=cfg.steady_tau)
    return {"c4_anode_gap": abs(ca - qa), "c4_cathode_gap": abs(cb - qb), "steady": (ca, cb, qa, qb)}


def study_nyman(cfg, data):
    n1, n2 = (nyman(c, cfg.nyman_sign, cfg.nyman_tdf_one) for c in (1.0, 2.0))
    alt = nyman(1.0, cfg.nyman_sign, cfg.nyman_tdf_one, ions=1)
    return {"c1_tdf": n1["tdf"], "c2_factor_1M": n1["factor"], "c2_factor_alt": alt["factor"],
            "c2_factor_2M": n2["factor"]}


def study_fig7(cfg, data):
    """Fig. 7 of Ehrl et al. part II: apparent t+ of the simulated 2017 cell against the pulse time."""
    p = [Pulse(E2_ELECTROLYTE, E2_CELL, 1.0, 0.454e-3, float(T)) for T in FIG7_TI]
    b = PulseBatch(p, cfg.grid)
    o = b.solve()
    x = np.linspace(*p[0].window, 61)
    U0 = []
    for j, q in enumerate(p):
        U = CubicSpline(o["sigma"], o["U"][:, j])
        U0.append(fit_line(x, U(np.sqrt(rest_of_x(x) * q.T_I / o["t_rest"][j])))[1])
    Dstar = np.array([q.el.D(1.0) / q.cell.tau for q in p])
    tdf, a = E2_ELECTROLYTE.tdf(1.0), E2_ELECTROLYTE.a(1.0)

    def t_of(U, route):
        bb = np.array([b_factor(u, d, q) for u, d, q in zip(U, Dstar, p)])
        return 1 - np.sqrt(bb / tdf) if route == "given tdf" else 1 - bb / a

    direct, window = t_of(o["U_end"], cfg.fig7_route), t_of(U0, cfg.fig7_route)
    read = data["fig7"]
    fo = Dstar * np.array(FIG7_TI) / E2_CELL.L**2
    true = float(E2_ELECTROLYTE.t(1.0))
    long = t_of(U0, cfg.fig7_long)                              # the 2019 recipe reads U(T_I) from the window
    i5, i30 = FIG7_TI.index(500), FIG7_TI.index(3000)
    return {"c13_gap_direct": np.max(np.abs(direct - read)), "c13_gap_window": np.max(np.abs(window - read)),
            "c13_second_route": max(np.max(np.abs(direct[3:] - data["fig7_route2"][0])),
                                    np.max(np.abs(window[3:] - data["fig7_route2"][1]))),
            "c13_dev_500": direct[i5] / true - 1, "c13_dev_500_2019": long[i5] / true - 1,
            "c13_t_3000_2019": long[i30], "fig7": (fo, direct, window, long, read, true)}


def study_place(cfg, data):
    """Where the pulses of 2019 and 2017 lie in Fo at 1 M."""
    r = {}
    for s in ("DMC", "EMC"):
        for th in (20, 30, 40, 50):
            r[f"Fo_{s}_{th}"] = fo_of(lg_pulse(cfg, s, th, 1.0, data["win"]), cfg.tau_power)
    for c in (1, 2):
        for T in (360, 960):
            r[f"Fo_2017_{c}M_{T}"] = cfg.e2_d * np.exp(-0.375 * c) / cfg.e2_tau * T / 500e-6**2
    r["Fo_EMC_2M_50"] = fo_of(lg_pulse(cfg, "EMC", 50, 2.0, data["win"]), cfg.tau_power)
    return {"c14_Fo_DMC_50": r["Fo_DMC_50"], "c14_Fo_DMC_20": r["Fo_DMC_20"], "c14_Fo_2017_used": r["Fo_2017_1M_360"],
            "c14_Fo_2017_left": r["Fo_2017_1M_960"], "place": r, "c23_steady_50": float(surf(r["Fo_DMC_50"])),
            "c23_steady_20": float(surf(r["Fo_DMC_20"]))}


def study_shape(cfg, data):
    """s-shape against bias in the linear cell."""
    fo = (0.10, 0.22, 0.39, 0.84)
    s = [s_shape(f, cfg.x_early)[0] for f in fo]
    return {"c15_shape_022": s[1], "shape": (fo, s, [float(rho(f)) for f in fo])}


def trace_shape(out, j, T_I, x_early=0.10):
    """Steepest slope of the simulated U against x over the slope at ``x_early``, and where; the end of the rest is left out."""
    U, r = CubicSpline(out["sigma"], out["U"][:, j]), out["t_rest"][j] / T_I
    x = np.linspace(x_early, 0.97, 1500)
    x = x[rest_of_x(x) < 0.95 * r]
    s = -np.gradient(U(np.sqrt(rest_of_x(x) / r)), x)
    i = int(np.argmax(s))
    return s[i] / s[1], x[i], s[-1] / s[i]


def study_headline(cfg, data):
    """1 M at 50 C: what the cell model needs for the recipe to report the published value, and shorter pulses."""
    p = [lg_pulse(cfg, s, 50, 1.0, data["win"]) for s in ("DMC", "EMC")]
    rec = Recipe(late=cfg.late, eps_factor=cfg.eps_factor)
    k = correct(p, cfg.grid, recipe=rec)
    q = k["q"] if cfg.corrected else np.ones(2)
    needed = np.array([v.el.scaled(z).t(1.0) for v, z in zip(p, q)])
    runs = [replace(v, el=v.el.scaled(z), T_I=T) for T in (cfg.short, cfg.middle, cfg.forward or cfg.T_I) for v, z in zip(p, k["q"])]
    runs += p                                                  # last two: the published set itself in the cell
    b = PulseBatch(runs, cfg.grid)
    o = b.solve()
    e = evaluate(b, o, rec)
    t = e["t"].reshape(4, 2)
    shape = trace_shape(o, 4, runs[4].T_I, cfg.x_early)
    extra = (e["U0"][4:6] - e["U0"][6:8]) / e["U0"][4:6]
    rep = np.array([v.el.t(1.0) for v in p])
    return {"c7_t_DMC": needed[0], "c7_t_EMC": needed[1], "c7_fall_DMC": rep[0] - needed[0],
            "c7_reported_DMC": t[2, 0], "c15_shape_cell": shape[0], "trace_shape": shape,
            "c7_short_shift": np.max(np.abs(t[0] - k["t"])), "c7_middle_shift": np.max(t[1] - k["t"]),
            "c7_closure": np.max(np.abs(t[2] - rep)), "c19_extra_share": extra[0],
            "c19_extra_mV": 1e3 * (e["U0"][4] - e["U0"][6]), "headline": (rep, needed, t, k)}


def _table_solves(cfg, pk, nk):
    """The corrections of the table; kept within a run for configurations that share every input of the solves."""
    # the dilute cells need more passes, so they are solved as a batch of their own
    parts = []
    for part, pulses, low in (("main", pk[:nk], None), ("dilute", pk[nk:], cfg.low_temps)):
        key = (part, low, cfg.grid, cfg.T_I, cfg.d_factor, cfg.late, cfg.eps_factor, tuple(p.window for p in pulses))
        if key not in _SOLVED:
            _SOLVED[key] = correct(pulses, cfg.grid, recipe=Recipe(late=cfg.late, eps_factor=cfg.eps_factor))
        parts.append(_SOLVED[key])
    k = {n: np.concatenate([v[n] for v in parts]) for n in ("q", "t", "tdf", "t_reported", "tdf_reported", "D_ratio")}
    k["faces"] = tuple(np.concatenate([v["faces"][j] for v in parts]) for j in (0, 1))
    k["passes"], k["salt"] = [v["passes"] for v in parts], max(v["salt"] for v in parts)
    k["rest_h"] = max(float(np.max(v["t_rest"])) for v in parts) / 3600
    return k


def study_table(cfg, data):
    """t+ and tdf over 0 to 50 C and 0.5, 1, 2 M, two solvents, and 0.1 M EC:DMC from 10 to 50 C."""
    keys = [(s, c, th) for s in ("DMC", "EMC") for c in (0.5, 1.0, 2.0) for th in TEMPS]
    low = [("DMC", 0.1, th) for th in cfg.low_temps]
    pk = [lg_pulse(cfg, s, th, c, data["win"]) for s, c, th in keys + low]
    nk = len(keys)
    k = _table_solves(cfg, pk, nk)
    q = k["q"] if cfg.corrected else np.ones(len(pk))
    rep = np.array([(p.el.t(p.c0), p.el.tdf(p.c0)) for p in pk])
    new = np.array([(p.el.scaled(z).t(p.c0), p.el.scaled(z).tdf(p.c0)) for p, z in zip(pk, q)])
    lin = np.array([rho_window(fo_of(p, cfg.tau_power), p.window) for p in pk])
    ix = {key: i for i, key in enumerate(keys + low)}
    rise = {}
    for s in ("DMC", "EMC"):
        for c in (0.5, 1.0, 2.0):
            i, j = ix[s, c, 0], ix[s, c, 50]
            rise[s, c] = (rep[j, 1] - rep[i, 1], new[j, 1] - new[i, 1])
    ratio = np.array([v[1] / v[0] for v in rise.values()])
    ca, cb = k["faces"]
    ind = []
    source = lambda lab: lab.split(" et al.")[0].split(" and ")[0]
    for lab, s, th, val, same in INDEPENDENT:
        if val is None:
            val = data["check"]["nyman_t_solvent_1M" if "solvent" in lab else "nyman_t_room_1M"]
        at = th + cfg.fit_shift
        tt = (at,) if at % 10 == 0 else (at - 5, at + 5)         # between set points: the mean of the two fits
        pr, co = (np.mean([z[ix[s, 1.0, h], 0] for h in tt]) for z in (rep, new))
        ind.append((lab, th, val, pr, co, same))
    near = [v for v in ind if 20 <= v[1] <= 25]
    gain = [abs(v[4] - v[2]) - abs(v[3] - v[2]) for v in near]   # positive: the printed value is closer
    # one measurement in two frames of reference counts once; it counts as closer only if both frames agree
    single = {}
    for v, g in zip(near, gain):
        lab = v[0].replace("solvent frame", "").replace("room frame", "")
        single[lab] = min(g, single.get(lab, g))
    return {"c5_D_error": np.max(np.abs(k["D_ratio"][:nk] - 1)), "c6_gap": np.max(np.abs(k["q"][:nk] - lin[:nk])),
            "c8_ratio_max": np.max(ratio), "c8_count": int(np.sum(ratio <= 0.5)),
            "c8_margin": float(np.min(np.abs(ratio - 0.5))),
            "c12_spread": np.ptp(new[nk:, 0]), "c12_spread_reported": np.ptp(rep[nk:, 0]),
            "c12_c_low": float(np.min(cb[nk:])), "c12_c_high": float(np.max(ca[nk:])),
            "c17_factor_50": 1 / q[ix["DMC", 1.0, 50]], "c17_factor_30": 1 / q[ix["DMC", 1.0, 30]],
            "c17_factor_20": 1 / q[ix["DMC", 1.0, 20]],
            "c21_shift_20_EMC": rep[ix["EMC", 1.0, 20], 0] - new[ix["EMC", 1.0, 20], 0],
            "c21_shift_20_DMC": rep[ix["DMC", 1.0, 20], 0] - new[ix["DMC", 1.0, 20], 0],
            "c22_printed_closer": sum(g > 0 for g in single.values()), "c22_margin": float(np.min(np.abs(gain))),
            "c22_above_least": min(v[2] - v[3] for v in near), "c22_above_most": max(v[2] - v[3] for v in near),
            "c22_n": len(single), "c22_sources": len({source(v[0]) for v in near}),
            "c22_simulated": sum("simulation" in lab for lab in single), "dilute_linear": 1 - (1 - rep[nk:, 0]) / lin[nk:],
            "dilute_q": (lin[nk:], q[nk:]), "salt": k["salt"], "closure": float(np.max(np.abs(k["t_reported"] - rep[:, 0]))),
            "table": (keys + low, rep, new, q, lin, rise, k), "independent": ind}


def study_corners(cfg, data):
    """Fall of t+ at 1 M and 50 C at every pair of window centre and diffusivity factor."""
    key = [(s, x, d) for s in ("DMC", "EMC") for x in cfg.corner_centres for d in cfg.corner_d]
    p = [lg_pulse(cfg, s, 50, 1.0, data["win"], d_factor=d, window=(x - 0.075, x + 0.075)) for s, x, d in key]
    k = correct(p, cfg.grid)
    fall = np.array([v.el.t(1.0) for v in p]) - k["t"]
    return {"c7_fall_least": np.min(fall), "corners": (key, fall)}


def study_closed(cfg, data):
    """Closed form: the printed example, the measured points of the text, the criterion, the two lengths."""
    fo = lambda s, c, th: d_lg(s, c, CELL_T[th]) * cfg.d_factor / LG_CELL.tau**cfg.tau_power * cfg.T_I / LG_CELL.L**2
    q = rho_window(fo("DMC", 1.0, 40), data["win"][40])
    a, b = 1.43, 0.75                                                                 # LG A3087
    meas = []
    for th, D, t, tdf in ((20, cfg.d_measured[0], 0.27, 2.2), (30, cfg.d_measured[1], 0.41, 2.6)):   # LG A3091, A3092
        z = rho_window(D / LG_CELL.tau**cfg.tau_power * cfg.T_I / LG_CELL.L**2, data["win"][th])
        meas.append((th, D / d_lg("DMC", 1.0, CELL_T[th]), t, 1 - (1 - t) / z, tdf, tdf * z))
    grid = np.array([fo(s, c, th) for s in D_P for th in CELL_T for c in GRID_C])
    grid = grid if cfg.criterion_star else grid * LG_CELL.tau
    f50 = float(d_lg("DMC", 1.0, CELL_T[50]) / LG_CELL.tau * cfg.T_I / LG_CELL.L**2)
    return {"c10_t": 1 - b / a / q, "c10_tdf": a * a / b * q, "c11_count": int(np.sum(grid < 1 / 16)),
            "c11_margin": float(np.min(np.abs(grid * 16 - 1))), "c11_n": len(grid),
            "c16_t_20": meas[0][3], "c16_t_30": meas[1][3], "measured": meas,
            "c18_rho_Ltau": float(rho(f50 / LG_CELL.tau)) if cfg.tau_power == 1 else float(rho(f50)),
            "c18_length_um": 1e6 * LG_CELL.L * LG_CELL.tau**(cfg.tau_power / 2)}


def fit_trace(fo, x, y, window):
    """FIT of a trace: p1 (linear finite cell at ``fo``) + p2 exp(-(t - T_I)/(p3 T_I)); three starts, the best one.

    Returns the share of the extrapolated U(T_I) that the added voltage has, the rms of the fit, and the constants.
    """
    g, r = relaxation(fo, x), rest_of_x(x)
    fits = [least_squares(lambda p: p[0] * g + p[1] * np.exp(-r / p[2]) - y, [0.8, 0.2, s], bounds=([0, -1, 0.01], [2, 1, 5]))
            for s in (0.03, 0.3, 2.0)]
    p = min(fits, key=lambda s: s.cost)
    xs = np.linspace(*window, 61)
    cell = p.x[0] * fit_line(xs, relaxation(fo, xs))[1]
    extra = p.x[1] * fit_line(xs, np.exp(-rest_of_x(xs) / p.x[2]))[1]
    return extra / (cell + extra), float(np.sqrt(np.mean(p.fun**2))), p.x


def study_fig6(cfg, data):
    """LG Fig. 6 (2 M, EC:EMC) against the linear finite cell with the diffusivity of Table II and with that of Fig. 8e.

    Per temperature: slope over intercept in the printed windows, and the share of the extrapolated voltage that a fit
    with one added voltage gives that voltage, beside the share 1 - rho_w that would cancel the shift.
    """
    rows, share = [], []
    to_fo = 1e-10 / LG_CELL.tau * 900 / LG_CELL.L**2 * cfg.fig6_fo_factor
    for th, w in data["win"].items():
        w = (w[0] + cfg.fig6_shift, w[1] + cfg.fig6_shift)
        x, y = data["fig6"][th].T
        m = (x >= w[0]) & (x <= w[1])
        k, b = fit_line(x[m], y[m])
        fit, (read, low, high) = 1e10 * float(d_lg("EMC", 2.0, CELL_T[th])), data["fig8"]["EMC", 2.0, th]
        fo = [to_fo * d for d in (fit, read * cfg.fig6_d_factor)]
        xs, long = np.linspace(*w, 61), (x >= w[0]) & (x <= 0.8)
        km = [np.divide(*fit_line(xs, relaxation(f, xs))) for f in fo]
        rows.append((th, *fo, float(rho(fo[0])), k / b, *km, int(m.sum()), read * cfg.fig6_d_factor / fit))
        f3 = [fit_trace(f, x[long], y[long], w) for f in fo]
        free = least_squares(lambda p: (p[0] if cfg.fig6_scale else 1.0) * relaxation(fo[0] * p[1], x[long]) - y[long], [1.0, 1.2],
                             bounds=([0, 0.2], [2, 5]))
        share.append((th, f3[0][0], 1 - rho_window(fo[0], w), f3[1][0], 1 - rho_window(fo[1], w), f3[0][1], f3[1][1],
                      free.x[1], float(np.sqrt(np.mean(free.fun**2)))))
        if th == 50:                                                       # the ends of the error bar of Fig. 8e
            ends = [(fit_trace(to_fo * d, x[long], y[long], w)[0], 1 - rho_window(to_fo * d, w)) for d in (low, high)]
    r, s = np.array(rows), np.array(share)
    warm = r[:, 0] >= 20
    closed = ((r[:, 6] - r[:, 5]) / (r[:, 4] - r[:, 5]))[warm]              # part of the gap that the measured D closes
    hot = s[s[:, 0] == 50][0]
    pick = hot[3:5] if cfg.fig6_measured else hot[1:3]
    cool = s[s[:, 0] == 20][0]
    pick20 = cool[3:5] if cfg.fig6_measured else cool[1:3]
    return {"c20_steeper": int(np.sum(np.all(r[:, 4:5] < r[:, 5:7], axis=1))), "c20_margin": float(np.min(np.abs(r[:, 4:5] - r[:, 5:7]))),
            "c20_measured_m10": r[r[:, 0] == -10, 4][0], "c20_model_m10": r[r[:, 0] == -10, 5][0],
            "c24_gap_least": float(closed.min()), "c24_gap_most": float(closed.max()),
            "c25_share_over_needed": float(pick[0] / pick[1]), "c25_rms": float(s[:, 5:7].max()),
            "c25_share_20_over_needed": float(pick20[0] / pick20[1]),
            "c25_rms_free": float(s[:, 8].max()), "fig6": rows, "fig6_share": share, "fig6_ends": ends,
            "fig6_d_ratio": (float(r[warm, 8].min()), float(r[warm, 8].max()))}


STUDIES = {"ladder": study_ladder, "steady": study_steady, "nyman": study_nyman, "fig7": study_fig7,
           "place": study_place, "shape": study_shape, "headline": study_headline, "table": study_table,
           "corners": study_corners, "closed": study_closed, "fig6": study_fig6}


def run(cfg=Config(), only=None, data=None):
    """Run the named studies (all by default) and merge their results."""
    out = {}
    for name in only or STUDIES:
        out |= STUDIES[name](cfg, data)
    return out


def check_values(ladder, win):
    """Every row of the check table; the nine cell values come from the ladder limit of :func:`study_ladder`."""
    r = {}
    for s in ("DMC", "EMC"):
        for th in (20, 50):
            e, fo = lg_electrolyte(s, th), float(d_lg(s, 1.0, CELL_T[th]) / LG_CELL.tau * 900 / LG_CELL.L**2)
            k, q = f"{s}_1M_{th}C", rho_window(d_lg(s, 1.0, CELL_T[th]) / LG_CELL.tau * 900 / LG_CELL.L**2, win[th])
            r |= {f"lg_D_{k}_m2_s": e.D(1.0), f"lg_t_{k}": e.t(1.0), f"lg_tdf_{k}": e.tdf(1.0), f"Fo_{k}": fo,
                  f"rho_{k}": float(rho(fo)), f"rho_window_{k}": q, f"t_linear_corrected_{k}": 1 - (1 - e.t(1.0)) / q}
    r["pulse_limit_DMC_1M_50C_s"] = 900 / 16 / r["Fo_DMC_1M_50C"]
    r["rho_at_Fo_1_16"] = float(rho(1 / 16))
    q = rho_window(d_lg("DMC", 1.0, CELL_T[40]) / LG_CELL.tau * 900 / LG_CELL.L**2, win[40])
    r |= {"example_t_printed": 1 - 0.75 / 1.43, "example_t_corrected": 1 - 0.75 / 1.43 / q,
          "example_tdf_corrected": 1.43**2 / 0.75 * q}
    for j, k in enumerate(("DMC_1M_20C", "DMC_1M_50C", "EMC_1M_50C")):
        r |= {f"U_end_of_pulse_{k}_mV": ladder[j], f"c_anode_end_of_pulse_{k}_M": ladder[3 + j],
              f"b_ratio_{k}": ladder[6 + j]}
    cb, ca = steady_ends(lg_electrolyte("DMC", 20), LG_CELL, 1.0, 300e-6)
    r |= {"steady_c_cathode_DMC_1M_20C_300uA_M": cb, "steady_c_anode_DMC_1M_20C_300uA_M": ca}
    for c in (1, 2):
        n = nyman(float(c))
        r |= {f"nyman_D_thermodynamic_{c}M_m2_s": n["D_thermo"], f"nyman_D_fick_{c}M_m2_s": n["D_fick"],
              f"nyman_omitted_factor_{c}M": n["factor"]}
    n = nyman(1.0)
    return r | {"nyman_t_solvent_1M": n["t_solvent"], "nyman_t_room_1M": n["t_room"], "nyman_tdf_plus_sign_1M": n["tdf"],
                "nyman_tdf_printed_sign_1M": nyman(1.0, -1)["tdf"], "vr_D_log10_1M_25C_m2_s": valoen_d(1.0, 298.15),
                "vr_D_ln_as_printed_1M_25C_m2_s": valoen_d(1.0, 298.15, log10=False)}

"""Ceramic slab heated by a plane microwave: uniform and full model.

The equations are those of Kriegsmann (1992), J. Appl. Phys. 71, 1960-1966; the
constants and the applied power are those of Gupta et al. (1999), J. Electrochem.
Soc. 146, 4659-4665. Distances are scaled with the slab thickness d,
``v = T/T0 - 1`` and ``u`` is the electric field over the incident field. In the
text the turning point at the top of the heating branch is the *upper power*
(``"up"``) and the one at the bottom of the hot branch the *lower power*
(``"lo"``).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import minimize_scalar
from scipy.sparse import block_array, csc_array, eye_array
from scipy.sparse.linalg import splu

from pymrm import (construct_coefficient_matrix, construct_div, construct_grad,
                   newton)
from pymrm.checks import find_roots

C_LIGHT = 299792458.0          # m/s (CODATA)
SIGMA_SB = 5.670374419e-8      # W/(m2 K4) (CODATA)


@dataclass(frozen=True)
class Slab:
    """One slab with its constants; the defaults are Table I of Gupta et al. (1999).

    Parameters
    ----------
    d : float
        Thickness, m.
    h, K : float
        Heat-transfer coefficient W/(m2 K) and thermal conductivity W/(m K).
    emissivity, eps_r, freq, tan_d, T0 : float
        Emissivity, relative permittivity, frequency Hz, loss tangent at ``T0``,
        and temperature of the surroundings, K.
    chi : float
        Temperature exponent of the absorption.
    law : {"exponential", "arrhenius"}
        ``exp(chi v)`` or ``1 + sigma1 exp(-chi/v)``.
    sigma1 : float
        Constant of the Arrhenius law.
    field : {"wave", "even", "held"}
        Solve the wave equation with the temperature of the slab, take ``|u| = 1`` at
        every depth, or hold the field of the full model at that of a slab which has
        everywhere the mean temperature of its two faces.
    loss_scale : float
        Factor on the surface loss in both models (0.5 is the reading hd/2K).
    faces : float
        Number of faces that lose heat in the uniform model (break table only).
    source_h : float
        Source of the full model times ``1 + source_h / n`` (break table only).
    k_back : float
        Factor on the wave number in the back-face condition (break table only).
    """

    d: float = 0.01
    h: float = 170.0
    K: float = 10.0
    emissivity: float = 0.7
    eps_r: float = 10.0
    freq: float = 2.45e9
    tan_d: float = 0.0012
    T0: float = 300.0
    chi: float = 1.0
    law: str = "exponential"
    sigma1: float = 1000.0
    field: str = "wave"
    loss_scale: float = 1.0
    faces: float = 2.0
    source_h: float = 0.0
    k_back: float = 1.0

    @property
    def a(self):
        """Biot number on the full thickness, hd/K."""
        return self.h * self.d / self.K

    @property
    def g(self):
        """Radiation group, e sigma T0^3 / h."""
        return self.emissivity * SIGMA_SB * self.T0**3 / self.h

    @property
    def k(self):
        """Wave number in free space times d."""
        return 2 * np.pi * self.freq / C_LIGHT * self.d

    @property
    def k1(self):
        """Wave number in the slab times d, without loss."""
        return self.k * np.sqrt(self.eps_r)

    @property
    def power_unit(self):
        """Applied power (kW/cm3) at p = 1, with p = sigma0 d E0^2/(2 T0 h), half the
        p printed by Kriegsmann."""
        return self.h * self.T0 / (self.d * self.tan_d) * 1e-9

    @property
    def flux_per_power(self):
        """Incident flux (W/cm2) per kW/cm3 of applied power."""
        omega = 2 * np.pi * self.freq
        return 1e9 * C_LIGHT / (omega * self.eps_r) * 1e-4

    def absorb(self, v):
        """Relative absorption f(v), its derivative and its second derivative."""
        v = np.asarray(v, dtype=float)
        if self.law == "exponential":
            f = np.exp(self.chi * v)
            return f, self.chi * f, self.chi**2 * f
        w = np.maximum(v, 1e-3)          # exp(-chi/v) is 0 to round-off below
        s = self.sigma1 * np.exp(-self.chi / w)
        return (1 + s, s * self.chi / w**2,
                s * (self.chi**2 / w**4 - 2 * self.chi / w**3))

    def loss(self, v):
        """Dimensionless heat loss L(v) of one face and its derivative."""
        s = self.loss_scale
        return (s * (v + self.g * ((1 + v)**4 - 1)), s * (1 + 4 * self.g * (1 + v)**3))

    def biot(self, v, slope="whole"):
        """Biot number on half the thickness and a slope of the heat loss at v.

        ``"whole"`` is the slope of convection and radiation together,
        ``"convection"`` leaves the radiation out, ``"secant"`` is loss over
        temperature rise.
        """
        loss, dloss = self.loss(v)
        s = {"whole": dloss, "convection": self.loss_scale, "secant": loss / v}[slope]
        return self.a * s / 2


# ---------------------------------------------------------------- uniform model

def field_integral(slab, v):
    """Mean of |u|^2 over a slab of uniform temperature v, and its derivative.

    Kriegsmann's Eqs. 9a to 9e, integrated in closed form.
    """
    v = np.asarray(v, dtype=float)
    if slab.field == "even":
        return np.ones_like(v), np.zeros_like(v)
    f, df, _ = slab.absorb(v)
    k = slab.k
    K = slab.k1 * np.sqrt(1 + 1j * slab.tan_d * f)
    dK = slab.k1**2 * 1j * slab.tan_d * df / (2 * K)
    # Delta exp(iK), and B written as b exp(iK): no term grows with the damping Im K
    E = np.exp(1j * K)
    D = (K - k)**2 * E**2 - (K + k)**2
    dD = (2 * (K - k) + 2j * (K - k)**2) * E**2 - 2 * (K + k)
    A, b = -2 * k * (K + k) / D, -2 * k * (K - k) * E / D
    dA = A * (1 / (K + k) - dD / D) * dK
    db = b * (1 / (K - k) + 1j - dD / D) * dK
    r, m, dr, dm = K.real, K.imag, dK.real, dK.imag
    decay = -np.expm1(-2 * m) / (2 * m)
    ddecay = (np.exp(-2 * m) - decay) / m * dm
    beat = np.expm1(2j * r) / (2j * r)
    dbeat = (np.exp(2j * r) - beat) / r * dr
    AB = A * np.conj(b * E)
    dAB = dA * np.conj(b * E) + A * np.conj((db + 1j * dK * b) * E)
    val = (abs(A)**2 + abs(b)**2) * decay + 2 * np.real(AB * beat)
    der = (2 * np.real(np.conj(A) * dA + np.conj(b) * db) * decay
           + (abs(A)**2 + abs(b)**2) * ddecay + 2 * np.real(dAB * beat + AB * dbeat))
    return val, der


def uniform_power(slab, v):
    """Applied power (kW/cm3) that holds a uniform slab at v (Kriegsmann's Eq. 13)."""
    return (slab.faces * slab.loss(v)[0] / (slab.absorb(v)[0] * field_integral(slab, v)[0])
            * slab.power_unit)


def uniform_slope(slab, v):
    """d ln(power)/dv of :func:`uniform_power`; its roots are the turning points."""
    (loss, dloss), (f, df, _) = slab.loss(v), slab.absorb(v)
    mean, dmean = field_integral(slab, v)
    return dloss / loss - df / f - dmean / mean


def uniform_turning_points(slab, v_max=12.0, n_scan=241):
    """All turning points of the uniform model for 0.02 <= v <= v_max.

    Returns
    -------
    list of (v, power) with the power in kW/cm3, in order of temperature.
    """
    grid = np.linspace(0.02, v_max, n_scan)
    sign = np.sign(uniform_slope(slab, grid))
    if not np.all(np.isfinite(sign)):
        raise RuntimeError("the uniform model could not be evaluated on the whole scan")
    out = []
    for i in np.flatnonzero(sign[1:] != sign[:-1]):
        found = find_roots(lambda v: float(uniform_slope(slab, v)), grid[i], grid[i + 1],
                           n_scan=3)
        if len(found["roots"]) != 1 or found["failed"]:
            raise RuntimeError(found["message"])
        v = found["roots"][0]
        out.append((v, float(uniform_power(slab, v))))
    return out


# ------------------------------------------------------------------- full model

class SlabModel:
    """Heat conduction and the wave equation on n uniform cells.

    The unknowns are the cells ``c[n, 3] = (v, Re u, Im u)``, the same three
    quantities on both faces, and the dimensionless power p (half the p printed by
    Kriegsmann). Either the mean
    temperature is given and p follows, or p is given.

    Parameters
    ----------
    slab : Slab
    n : int
        Number of cells.
    """

    def __init__(self, slab, n):
        self.slab, self.n = slab, n
        self.x_f = np.linspace(0.0, 1.0, n + 1)
        self.x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        self.nc, self.nx = 3 * n, 3 * n + 7
        self._build_operators()

    def _build_operators(self):
        n, s, shape = self.n, self.slab, (self.n, 3)
        # c = c_wall on both faces (a = 0, b = 1, d = 1 times the unknown wall value)
        wall = {"a": 0.0, "b": 1.0, "d": 1.0}
        grad, left, right = construct_grad(shape, self.x_f, self.x_c, bc=(wall, wall),
                                           axis=0, shapes_d=((1, 3), (1, 3)))
        div = construct_div(shape, self.x_f, nu=0, axis=0)     # flat slab
        gw = block_array([[left, right]], format="csc")
        # Linear part of the wave equation: k1^2 u (the lossless slab)
        k1sq = construct_coefficient_matrix(np.array([0.0, s.k1**2, s.k1**2]), shape=shape)
        wave = 0.0 if s.field == "even" else 1.0
        # Outward normal gradient: -d/dx at x = 0, +d/dx at x = 1
        faces = eye_array(3 * (n + 1), format="csc")[[0, 1, 2, 3 * n, 3 * n + 1, 3 * n + 2]]
        out = construct_coefficient_matrix(np.array([-1.0, -1, -1, 1, 1, 1])) @ faces
        # Wave conditions, multiplied by the sign of the outward normal:
        #   x = 0: u' + i k u = 2 i k  ->  (-u') - i k u = -2 i k
        #   x = 1: u' - i k u = 0
        # both read  du/dn - i k u = source, with -i k (ur + i ui) = k ui - i k ur
        kb = s.k * s.k_back
        rob = np.zeros((6, 6))
        rob[1, 2], rob[2, 1], rob[4, 5], rob[5, 4] = s.k, -s.k, kb, -kb
        self.wall_source = np.array([0.0, 0.0, 2 * s.k, 0.0, 0.0, 0.0])
        self.lin = block_array([[div @ grad + wave * k1sq, div @ gw],
                                [out @ grad, out @ gw + csc_array(rob)]], format="csc")
        self.source = s.a * (1 + s.source_h / n)

    def _nonlinear(self, y, p):
        """Residual and Jacobian blocks of source, damping and surface loss."""
        s, n = self.slab, self.n
        c, w = y[:self.nc].reshape(n, 3), y[self.nc:].reshape(2, 3)
        f, df, _ = s.absorb(c[:, 0])
        ur, ui = c[:, 1], c[:, 2]
        even = s.field == "even"
        nu = 0.0 if even else s.k1**2 * s.tan_d
        sq = np.ones(n) if even else ur**2 + ui**2
        heat = self.source * f * sq                    # per unit p
        res = np.zeros(self.nx - 1)
        r = res[:self.nc].reshape(n, 3)
        r[:, 0] = p * heat                             # + a p f |u|^2
        g, dg, to_wall = self._damping(c, w, nu)
        r[:, 1], r[:, 2] = -nu * g * ui, nu * g * ur    # + i k1^2 nu f u
        blk = np.zeros((n, 3, 3))
        blk[:, 0, 0] = p * self.source * df * sq
        if not even:
            blk[:, 0, 1], blk[:, 0, 2] = (2 * p * self.source * f * ur,
                                          2 * p * self.source * f * ui)
        blk[:, 1, 0], blk[:, 2, 0] = -nu * dg * ui, nu * dg * ur
        blk[:, 1, 2], blk[:, 2, 1] = -nu * g, nu * g
        loss, dloss = s.loss(w[:, 0])
        # dv/dn + a L(v) = 0 on both faces: -v' + a L = 0 at x = 0, v' + a L = 0 at x = 1
        res[self.nc::3] = s.a * loss
        dw = np.zeros((2, 3))
        dw[:, 0] = s.a * dloss
        jc = construct_coefficient_matrix(blk, shape=((n, 3, 1), (n, 1, 3)))
        dp = np.zeros(self.nx - 1)
        dp[:self.nc:3] = heat
        return res, block_array([[jc, to_wall], [None, construct_coefficient_matrix(dw)]], format="csc"), dp

    def _damping(self, c, w, nu):
        """Absorption that damps the wave, its derivative in the cell, and the
        Jacobian block to the faces (only when the field is held)."""
        if self.slab.field != "held":
            return *self.slab.absorb(c[:, 0])[:2], None
        g, dg, _ = self.slab.absorb(w[:, 0].mean())
        block = np.zeros((self.n, 3, 6))
        for j in (0, 3):                        # v on the two faces, half each
            block[:, 1, j], block[:, 2, j] = -nu * dg / 2 * c[:, 2], nu * dg / 2 * c[:, 1]
        return np.full(self.n, g), np.zeros(self.n), csc_array(block.reshape(self.nc, 6))

    # codehealth: allow params -- the state, what is given, and the two of a time step
    def residual(self, x, mean=None, power=None, old=None, dt=None):
        """Residual and exact Jacobian; give ``mean`` or ``power`` (dimensionless).

        With ``old`` and ``dt`` the term ``-(v - v_old)/dt`` is added to the heat
        balance of every cell (implicit Euler).
        """
        y, p = x[:-1], x[-1]
        res, jac, dp = self._nonlinear(y, p)
        res = res + self.lin @ y
        res[self.nc:] += self.wall_source
        jac = jac + self.lin
        if dt is not None:
            res[:self.nc:3] -= (y[:self.nc:3] - old[:self.nc:3]) / dt
            dia = np.zeros(self.nx - 1)
            dia[:self.nc:3] = -1 / dt
            jac = jac + construct_coefficient_matrix(dia)
        last = np.zeros(self.nx)
        if power is None:                       # mean temperature pinned
            last[:self.nc:3] = 1 / self.n
            end = np.mean(y[:self.nc:3]) - mean
        else:                                   # power given
            last[-1] = 1.0
            end = p - power
        full = block_array([[jac, csc_array(dp[:, None])],
                            [csc_array(last[None, :-1]), csc_array(last[None, -1:])]],
                           format="csc")
        return np.append(res, end), full

    def start(self, mean):
        """Guess: uniform temperature, its power, and the field of one linear solve."""
        s = self.slab
        x = np.zeros(self.nx)
        x[:-1:3] = mean
        x[-1] = float(uniform_power(s, mean)) / s.power_unit
        if s.field == "even":
            return x
        res, jac = self.residual(x, mean=mean)
        iu = np.flatnonzero(np.arange(self.nx - 1) % 3)
        x[iu] -= splu(jac[iu][:, iu]).solve(res[iu])
        return x

    def solve(self, guess, **given):
        """Solve for the steady state (or one time step); raises when not converged."""
        out = newton(lambda x: self.residual(x, **given), guess, tol=1e-9, maxfev=40,
                     stagnation=True)
        if not out.success:
            raise RuntimeError(f"newton: {out.message}")
        return out.x

    def tangent(self, x, mean):
        """Change of the state with the mean temperature, last column of the inverse
        Jacobian; its last entry is dp/d(mean)."""
        jac = self.residual(x, mean=mean)[1]
        rhs = np.zeros(self.nx)
        rhs[-1] = 1.0
        return splu(jac).solve(rhs)

    def curve(self, means):
        """States along increasing mean temperatures, each started from the last.

        Returns
        -------
        states : list of numpy.ndarray
        slopes : numpy.ndarray
            dp/d(mean) at each state.
        """
        states, slopes, x, old = [], [], None, None
        for m in means:
            x = self.start(m) if x is None else self.solve(x + t * (m - old), mean=m)
            if old is None:
                x = self.solve(x, mean=m)
            t, old = self.tangent(x, m), m
            states.append(x)
            slopes.append(t[-1])
        return states, np.array(slopes)

    def refine(self, lo, hi, near):
        """Turning point between the mean temperatures ``lo`` and ``hi``.

        Root of dp/d(mean) by ``pymrm.checks.find_roots``, started from ``near``.
        """
        memo = {"x": near, "m": self.mean(near)}

        def slope(m):
            t = self.tangent(memo["x"], memo["m"])
            x = self.solve(memo["x"] + t * (m - memo["m"]), mean=m)
            memo.update(x=x, m=m)
            return self.tangent(x, m)[-1]

        found = find_roots(slope, lo, hi, n_scan=3, xtol=1e-9)
        if len(found["roots"]) != 1 or found["failed"]:
            raise RuntimeError(f"turning point between {lo} and {hi}: {found}")
        slope(found["roots"][0])
        return memo["x"]

    def turning_points(self, means=None):
        """Every turning point on the scan of mean temperatures, as states.

        The default scan ends at 9, or at 12/chi for the exponential law when that is
        lower: a hotter slab lets almost nothing of the wave in.
        """
        if means is None:
            s = self.slab
            means = scan_means(min(9.0, 12 / s.chi) if s.law == "exponential" else 9.0)
        states, slopes = self.curve(means)
        flips = np.flatnonzero(np.sign(slopes[1:]) != np.sign(slopes[:-1]))
        return [self.refine(means[i], means[i + 1], states[i]) for i in flips]

    def follow(self, near, step=0.05):
        """The turning point next to the state ``near`` (of this or another slab)."""
        x = near if near.size == self.nx else self.start(self.mean(near))
        m = self.mean(near)
        x = self.solve(x, mean=m)
        t = self.tangent(x, m)
        for width in step * 1.6**np.arange(12):
            for side in (m - width, m + width):
                if side > 0.02 and self._flips(x, t, m, side):
                    return self.refine(min(m, side), max(m, side), x)
        raise RuntimeError("no turning point near the given state")

    def _flips(self, x, t, m, other):
        """Whether dp/d(mean) has another sign at ``other`` than at ``m``."""
        y = self.solve(x + t * (other - m), mean=other)
        return np.sign(self.tangent(y, other)[-1]) != np.sign(t[-1])

    def from_grid(self, old, x):
        """State ``x`` of the model ``old`` on another grid, carried to this one."""
        pos = np.r_[0.0, old.x_c, 1.0]
        w = x[old.nc:-1].reshape(2, 3)
        c = np.vstack([w[:1], x[:old.nc].reshape(-1, 3), w[1:]])
        cells = np.column_stack([np.interp(self.x_c, pos, c[:, j]) for j in range(3)])
        return np.r_[cells.ravel(), x[old.nc:]]

    # -- readings ------------------------------------------------------------

    def mean(self, x):
        """Mean of v over the slab."""
        return float(np.mean(x[:-7:3]))

    def power(self, x):
        """Applied power, kW/cm3."""
        return float(x[-1] * self.slab.power_unit)

    def profile(self, x):
        """Positions (faces included), v and |u|^2."""
        c, w = x[:self.nc].reshape(self.n, 3), x[self.nc:-1].reshape(2, 3)
        c = np.vstack([w[:1], c, w[1:]])
        return np.r_[0.0, self.x_c, 1.0], c[:, 0], c[:, 1]**2 + c[:, 2]**2

    def centre(self, x):
        """v in the middle plane: cubic through the four nearest cells (n even)."""
        c, i = x[:self.nc:3], self.n // 2
        return float((9 * (c[i - 1] + c[i]) - c[i - 2] - c[i + 1]) / 16)

    def hottest(self, x):
        """Largest v and its position, from a quartic through the five nearest cells."""
        c = x[:self.nc:3]
        i = int(np.clip(np.argmax(c), 2, self.n - 3))
        q = np.polynomial.Polynomial.fit(self.x_c[i - 2:i + 3], c[i - 2:i + 3], 4)
        r = q.deriv().roots()
        r = r[(abs(r.imag) < 1e-12) & (abs(r.real - self.x_c[i]) <= 1.5 / self.n)].real
        if r.size != 1:
            raise RuntimeError("no single hottest point inside the slab")
        return float(q(r[0])), float(r[0])

    def wave_balance(self, x):
        """Absorbed part of the incident wave, and one minus reflected minus passed."""
        s = self.slab
        c, w = x[:self.nc].reshape(self.n, 3), x[self.nc:-1].reshape(2, 3)
        absorbed = (s.k1**2 * s.tan_d / s.k
                    * np.mean(s.absorb(c[:, 0])[0] * (c[:, 1]**2 + c[:, 2]**2)))
        reflected = (w[0, 1] - 1)**2 + w[0, 2]**2
        passed = w[1, 1]**2 + w[1, 2]**2
        return float(absorbed), float(1 - reflected - passed)

    def march(self, x0, power, t_end, dt):
        """Implicit Euler at constant power (kW/cm3) from the state ``x0``.

        Returns times, mean v, and the last state. Time is in units of d^2/diffusivity.
        """
        p = power / self.slab.power_unit
        x, steps = x0.copy(), int(round(t_end / dt))
        x[-1] = p
        history = [self.mean(x)]
        for _ in range(steps):
            x = self.solve(x, power=p, old=x, dt=dt)
            history.append(self.mean(x))
        return dt * np.arange(steps + 1), np.array(history), x


def scan_means(v_max=9.0):
    """Pinned mean temperatures: 0.1 to 1.5 in steps of 0.1, then steps of 0.25."""
    return np.r_[np.linspace(0.1, 1.5, 15), np.arange(1.75, v_max + 1e-9, 0.25)]


def uniform_march(slab, v0, power, t_end):
    """Uniform model in time (Kriegsmann's Eq. 10a), t in units of d^2/diffusivity."""
    p = power / slab.power_unit

    def rate(_, v):
        return slab.a * (-slab.faces * slab.loss(v)[0]
                         + p * slab.absorb(v)[0] * field_integral(slab, v)[0])

    out = solve_ivp(rate, (0.0, t_end), [v0], method="LSODA", rtol=1e-9, atol=1e-10,
                    dense_output=True)
    if out.status != 0:
        raise RuntimeError(out.message)
    return out


# ------------------------------------------------------ grids, both models, rule

def richardson(values):
    """Limit from results on grids n, 2n, 4n ... of a second-order scheme."""
    q = [np.asarray(v, dtype=float) for v in values]
    factor = 4.0
    while len(q) > 1:
        q = [b + (b - a) / (factor - 1) for a, b in zip(q[:-1], q[1:])]
        factor *= 4.0
    return q[0]


def _limits(models, states):
    """Power and mean temperature of one turning point on several grids, extrapolated."""
    powers = [m.power(x) for m, x in zip(models, states)]
    return {"powers": powers, "power": float(richardson(powers)),
            "mean": float(richardson([m.mean(x) for m, x in zip(models, states)])),
            "states": states, "models": models}


def full_turning_points(slab, grids=(200, 400), means=None, readings=None):
    """Turning points of the full model on several grids with their limits.

    Mean temperatures up to v = 9 (12/chi when lower) are scanned on the coarsest
    grid unless ``means`` is given; the finer grids start from the turning points
    found there. With the field computed the turning points come in pairs: an odd
    number gives a warning, because the scan stopped too early.

    Returns
    -------
    list of dict, in order of temperature, with the limits ``power`` (kW/cm3) and
    ``mean``, the list ``powers`` per grid, ``states`` and ``models``, and the limit
    of every entry of ``readings`` (name: function of model and state).
    """
    models = [SlabModel(slab, n) for n in grids]
    states = [[x] for x in models[0].turning_points(means)]
    if len(states) % 2 and slab.field != "even":
        warnings.warn(f"{len(states)} turning point(s) found, an odd number: the scan of "
                      "the mean temperature stopped before the last one; give a higher "
                      "range, for example means=scan_means(14.0)", stacklevel=2)
    for old, m in zip(models[:-1], models[1:]):
        for s in states:
            s.append(m.follow(m.from_grid(old, s[-1]), step=0.01))
    out = []
    for s in states:
        row = _limits(models, s)
        for name, fun in (readings or {}).items():
            row[name] = richardson([fun(m, x) for m, x in zip(models, s)])
        out.append(row)
    return out


@dataclass
class Comparison:
    """Both models at one turning point of one slab."""

    full: float             # kW/cm3
    uniform: float          # kW/cm3
    v: float                # critical v of the uniform model
    biot: float             # Bi_s at that v
    excess: float           # uniform / full - 1
    left: float             # excess that remains after dividing by 1 + Bi_s/3
    row: dict               # full-model row


# codehealth: allow params -- the slab and the knobs of the two searches
def compare(slab, grids=(200, 400), slope="whole", means=None, readings=None, v_max=12.0):
    """Uniform against full model at the upper (``"up"``) and lower (``"lo"``) power.

    Raises unless both models have exactly two turning points.
    """
    lumped = uniform_turning_points(slab, v_max)
    full = full_turning_points(slab, grids, means, readings)
    if len(lumped) != 2 or len(full) != 2:
        raise RuntimeError(f"turning points: uniform {len(lumped)}, full {len(full)}")
    return {key: _pair(slab, u, f, slope) for key, u, f in zip(("up", "lo"), lumped, full)}


def _pair(slab, lumped, row, slope="whole"):
    v, pu = lumped
    b = float(slab.biot(v, slope))
    ratio = pu / row["power"]
    return Comparison(row["power"], pu, v, b, ratio - 1, ratio / (1 + b / 3) - 1, row)


class ThicknessScan:
    """Both models against thickness, each call started from the nearest known state.

    Parameters
    ----------
    slab : Slab
    grids : tuple of int
        Grids for the Richardson limit.
    """

    def __init__(self, slab, grids=(100, 200)):
        self.slab, self.grids = slab, grids
        self.known = {"up": {}, "lo": {}}

    def add(self, d):
        """Full scan over temperature at thickness ``d`` (m); stores both points."""
        pair = compare(replace(self.slab, d=d), self.grids)
        for key, c in pair.items():
            self.known[key][d] = c
        return pair

    def at(self, d, key):
        """Comparison at thickness ``d``, from the state of the nearest thickness."""
        known = self.known[key]
        if d in known:
            return known[d]
        near = known[min(known, key=lambda q: abs(q - d))]
        slab = replace(self.slab, d=d)
        models = [SlabModel(slab, n) for n in self.grids]
        states = [m.follow(x) for m, x in zip(models, near.row["states"])]
        row = _limits(models, states)
        lumped = uniform_turning_points(slab)
        if len(lumped) != 2:
            raise RuntimeError(f"uniform model: {len(lumped)} turning points at {d} m")
        known[d] = _pair(slab, lumped[0 if key == "up" else 1], row)
        return known[d]

    def extremes(self, nodes, fun, key, sense):
        """Every interior extreme of ``fun(comparison)`` along the thickness.

        The nodes bracket each extreme (one sign change of the differences), then a
        bounded search runs between the two neighbours.

        Parameters
        ----------
        nodes : array_like
            Thicknesses, m.
        fun : callable
            Number taken from a :class:`Comparison`.
        key : {"up", "lo"}
        sense : {1, -1}
            1 for maxima, -1 for minima.

        Returns
        -------
        list of (thickness in m, value)
        """
        y = sense * np.array([fun(self.at(d, key)) for d in nodes])
        out = []
        for i in range(1, len(nodes) - 1):
            if not (y[i] > y[i - 1] and y[i] >= y[i + 1]):
                continue
            # thickness in cm inside the search, so that its tolerance has a size
            r = minimize_scalar(lambda q: -sense * fun(self.at(q / 100, key)),
                                bounds=(100 * nodes[i - 1], 100 * nodes[i + 1]),
                                method="bounded", options={"xatol": 1e-4})
            if not r.success:
                raise RuntimeError(r.message)
            out.append((float(r.x) / 100, float(-sense * r.fun)))
        return out


# ------------------------------------------------------ closed Frank-Kamenetskii

def fk_critical(biot, half=1.0):
    """Critical heating parameter of a slab with absorption exp(v) and even field.

    Frank-Kamenetskii's slab with a surface resistance: half thickness, Biot number
    ``biot = h (d/2)/K`` and convection only. ``half`` multiplies the Biot number
    (break table only).

    Returns
    -------
    delta : float
        Critical value of the full model.
    excess : float
        Uniform model (``biot/e``) over full model, minus one.
    """
    b = biot * half

    def crit(z):
        t, s2 = np.tanh(z), 1 / np.cosh(z)**2
        return 1 / z - t - (t + z * s2) / b

    found = find_roots(crit, 1e-6, 3.0, n_scan=200, xtol=1e-14)
    if len(found["roots"]) != 1:
        raise RuntimeError(found["message"])
    z = found["roots"][0]
    delta = 2 * z**2 / np.cosh(z)**2 * np.exp(-2 * z * np.tanh(z) / b)
    return float(delta), float(biot / np.e / delta - 1)


# ----------------------------------------------------- collocation, second route

def collocation_turning_point(slab, v_guess, p_guess, tol=1e-9):
    """Turning point by ``scipy.integrate.solve_bvp``, without the finite volumes.

    Thirteen first-order equations: the state ``(v, v', Re u, Re u', Im u, Im u')``,
    its change along the curve at constant power, and the integral of that change,
    set to one. Together with the power as unknown parameter they fix the turning
    point itself, so no scan and no root search is needed.

    Returns
    -------
    power : float
        kW/cm3.
    mean : float
        Mean of v.
    """
    a, k, k1sq, nu = slab.a, slab.k, slab.k1**2, slab.tan_d

    def rhs(x, y, par):
        v, dv, r, dr, i, di, w, dw, s, ds, j, dj, _ = y
        f, f1, f2 = slab.absorb(v)
        sq = r * r + i * i
        dsq = 2 * (r * s + i * j)
        return np.array([
            dv, -a * par[0] * f * sq,
            dr, -k1sq * (r - nu * f * i),
            di, -k1sq * (i + nu * f * r),
            dw, -a * par[0] * (f1 * w * sq + f * dsq),
            ds, -k1sq * (s - nu * (f1 * w * i + f * j)),
            dj, -k1sq * (j + nu * (f1 * w * r + f * s)),
            w])

    def bc(l, r, par):
        (la, dla), (lb, dlb) = slab.loss(l[0]), slab.loss(r[0])
        return np.array([
            -l[1] + a * la, r[1] + a * lb,
            l[3] - k * l[4], l[5] + k * l[2] - 2 * k,
            r[3] + k * r[4], r[5] - k * r[2],
            -l[7] + a * dla * l[6], r[7] + a * dlb * r[6],
            l[9] - k * l[10], l[11] + k * l[8],
            r[9] + k * r[10], r[11] - k * r[8],
            l[12], r[12] - 1.0])

    x = np.linspace(0, 1, 101)
    y = np.zeros((13, x.size))
    K = slab.k1 * np.sqrt(1 + 1j * nu * slab.absorb(v_guess)[0])
    D = (K - k)**2 * np.exp(1j * K) - (K + k)**2 * np.exp(-1j * K)
    up = -2 * k * (K + k) * np.exp(1j * K * (x - 1)) / D
    dn = -2 * k * (K - k) * np.exp(-1j * K * (x - 1)) / D
    u, du = up + dn, 1j * K * (up - dn)
    y[0], y[2], y[3], y[4], y[5] = v_guess, u.real, du.real, u.imag, du.imag
    y[6], y[12] = 1.0, x
    out = solve_bvp(rhs, bc, x, y, p=[p_guess / slab.power_unit], tol=tol, max_nodes=50000)
    if out.status != 0:
        raise RuntimeError(out.message)
    xs, ws = np.polynomial.legendre.leggauss(200)
    return float(out.p[0] * slab.power_unit), float(0.5 * ws @ out.sol(0.5 * (xs + 1))[0])


# ------------------------------------------------------------------------ reuse

#: Ranges covered by the slabs solved with both models on the page. There one or two
#: constants at a time differ from Table I, so the ranges are no tested box.
TESTED = {"d": (1e-4, 0.08), "h": (10.0, 170.0), "K": (10.0, 100.0),
          "emissivity": (0.0, 0.7), "tan_d": (2e-4, 0.03), "chi": (0.6, 3.0),
          "eps_r": (10.0, 10.0), "freq": (2.45e9, 2.45e9), "T0": (300.0, 300.0)}


def _refuse(slab):
    """Raise ``ValueError`` for constants that no slab can have."""
    for name in ("d", "h", "K", "freq", "tan_d", "T0", "chi"):
        x = getattr(slab, name)
        if not (np.isfinite(x) and x > 0):
            raise ValueError(f"{name} must be positive, not {x}")
    if not 0 <= slab.emissivity <= 1:
        raise ValueError(f"emissivity must lie between 0 and 1, not {slab.emissivity}")
    if not (np.isfinite(slab.eps_r) and slab.eps_r >= 1):
        raise ValueError(f"eps_r must be at least 1, not {slab.eps_r}")
    if slab.law not in ("exponential", "arrhenius"):
        raise ValueError(f"law must be 'exponential' or 'arrhenius', not {slab.law!r}")
    if slab.law == "arrhenius" and not slab.sigma1 > 0:
        raise ValueError(f"sigma1 must be positive, not {slab.sigma1}")


def _untested(slab):
    """Names of the constants outside :data:`TESTED`."""
    checked = ("d", "h", "K", "emissivity", "tan_d", "eps_r", "freq", "T0")
    if slab.law == "exponential":
        checked += ("chi",)
    outside = [n for n in checked
               if not TESTED[n][0] * (1 - 1e-9) <= getattr(slab, n) <= TESTED[n][1] * (1 + 1e-9)]
    if slab.law == "arrhenius":
        outside.append("law")
    return outside


def critical_powers(slab, v_max=12.0):
    """Both critical powers of the uniform model and their first correction.

    Parameters
    ----------
    slab : Slab
        Your slab, in SI units; exponential or Arrhenius absorption.
    v_max : float
        Highest T/T0 - 1 that is searched.

    Returns
    -------
    dict
        For ``"up"`` (runaway) and ``"lo"`` (a hot slab cools): ``uniform`` and
        ``corrected`` power (kW/cm3), ``biot`` (Bi_s) and the critical ``T`` (K).

    Raises
    ------
    ValueError
        For constants that no slab can have, and when the uniform model does not
        have exactly two turning points.

    Warns
    -----
    UserWarning
        When a Bi_s is above 1, or a constant lies outside the tested cases.
    """
    _refuse(slab)
    points = uniform_turning_points(slab, v_max)
    if len(points) != 2:
        raise ValueError(f"the uniform model has {len(points)} turning points up to "
                         f"v = {v_max:g}, not 2: check the units (m, W, K, Hz; chi has "
                         "no unit), then solve the full model")
    out = {}
    for key, (v, power) in zip(("up", "lo"), points):
        b = float(slab.biot(v))
        out[key] = {"uniform": power, "corrected": power / (1 + b / 3), "biot": b,
                    "T": slab.T0 * (1 + v)}
        if b > 1:
            warnings.warn(f"Bi_s = {b:.2f} is above 1 at the "
                          f"{'upper' if key == 'up' else 'lower'} power: solve the full "
                          "model", stacklevel=2)
    outside = _untested(slab)
    if outside:
        warnings.warn("outside the cases solved with both models on the page: "
                      + ", ".join(outside) + ". For constants outside these cases, "
                      "check one thickness with `compare`.", stacklevel=2)
    return out

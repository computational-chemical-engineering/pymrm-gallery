"""Axial dispersion of a liquid in a packed bed (page A2.11).

Three parts, all in dimensionless groups:

* closed equations of the two papers: the simple rule, Delgado's correlation, Gunn's equation, the
  length criterion, the transverse correlation, and the leading terms of Koch and Brady's theory;
* a bed with slowly exchanging liquid (this page's own model): its transfer function, the numerical
  inversion, the dispersion coefficient that a fit of the step response would report, and the fit of
  the model to measurements at several distances from the inlet;
* the same bed solved in time with pymrm (`ExchangeBed`).

Notation: ``Pe_m = u d/D_m`` (flow over molecular diffusion) and ``Pe_L = u d/D_L`` (flow over axial
dispersion), both with the interstitial velocity ``u``; ``Sc = nu/D_m``; lengths in particle diameters
``d`` and times in ``d/u``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse.linalg import splu
from scipy.special import erfcx, jn_zeros

from pymrm import (construct_coefficient_matrix, construct_convflux_upwind, construct_div,
                   construct_grad)
from pymrm.checks import find_roots, observed_orders

TAU = np.sqrt(2.0)
"""Tortuosity of a bed of spheres, printed by both papers."""
ALPHA1 = float(jn_zeros(0, 1)[0])
"""First zero of the Bessel function J0, in Gunn's equation."""


# ----------------------------------------------------------------- closed equations of the papers

def simple_rule(Pe_m, limit=2.0):
    """``Pe_L`` of the simple rule ``1/Pe_L = 1/(tau Pe_m) + 1/2`` (Delgado Eq. 12, Augier Eq. 15)."""
    return 1.0 / (1.0 / (TAU * np.asarray(Pe_m, float)) + 1.0 / limit)


def p_delgado(Pe_m, Sc, constant=75.0):
    """The parameter ``p`` of Delgado's correlation (Eq. 19)."""
    p_low = 0.48 / np.asarray(Sc, float) ** 0.15
    return p_low + (0.5 - p_low) * np.exp(-constant * np.asarray(Sc, float) / np.asarray(Pe_m, float))


def _two_region(Pe_m, p, a):
    # Eqs. 13 and 18 share one form; expm1 keeps the digits that the large terms cancel
    x = np.asarray(Pe_m, float) / a
    q = 1.0 - p
    return 1.0 / (x * q**2 + x**2 * p * q**3 * np.expm1(-1.0 / (p * q * x)) + 1.0 / (TAU * Pe_m))


def delgado(Pe_m, Sc, constant=75.0):
    """``Pe_L`` of Delgado's correlation (Eqs. 18 and 19), without any check of the range."""
    return _two_region(np.asarray(Pe_m, float), p_delgado(Pe_m, Sc, constant), 5.0)


def gunn(Pe_m, Sc, eps):
    """``Pe_L`` of Gunn's equation for spheres (Delgado Eqs. 13 and 14a), ``Re = eps Pe_m/Sc``."""
    Re = eps * np.asarray(Pe_m, float) / Sc
    return _two_region(np.asarray(Pe_m, float), 0.17 + 0.33 * np.exp(-24.0 / Re),
                       4.0 * ALPHA1**2 * (1.0 - eps) / eps)


def length_criterion(L, Pe_m, eps):
    """Left side of the length criterion ``(L/d)(1/Pe_m)((1-eps)/eps)^2 >= 0.3`` (Delgado Eq. 11)."""
    return L / np.asarray(Pe_m, float) * ((1.0 - eps) / eps) ** 2


def koch_brady(Pe_m, eps, velocity="bed"):
    """``Pe_L`` from the leading terms of Koch and Brady (1985) at high Peclet number.

    ``D/D_m = 1 + (3/4) P + (pi^2/6) phi P ln P`` with ``P = U a/D_m``, ``a`` the particle radius and
    ``phi = 1 - eps`` (their Table 1 for impermeable particles; their closed-streamline contribution, of order
    ``phi^2 P^2``, is not included, as in their Fig. 2, p. 420).

    Parameters
    ----------
    velocity : {"bed", "interstitial"}
        ``U`` as they define it, volume flux per cross-section of the bed (p. 403), or the reading in
        which ``U`` is the interstitial velocity.
    """
    P = 0.5 * np.asarray(Pe_m, float) * (eps if velocity == "bed" else 1.0)
    return Pe_m / (1.0 + 0.75 * P + np.pi**2 / 6.0 * (1.0 - eps) * P * np.log(P))


def transverse_low_sc(Pe_m, Sc, constant=14.0, rising=None):
    """Transverse ``Pe_T`` for ``Sc <= 550`` (Delgado Eqs. 44a and 44b).

    ``constant`` is 14 in Delgado's Eq. 44b and 0.14 in Augier's Eq. 18. ``rising`` selects the branch;
    ``None`` switches at ``Pe_m = 1600``.
    """
    rising = Pe_m <= 1600 if rising is None else rising
    if rising:
        return 1.0 / (1.0 / (TAU * Pe_m) + 1.0 / 12.0
                      - (Sc / 1500.0) ** 4.8 * (TAU * Pe_m) ** (3.83 - 1.3 * np.log10(Sc)))
    return 0.058 * Sc + constant - (0.058 * Sc + 2.0) * np.exp(-352.0 * np.sqrt(Sc) / Pe_m)


def transverse_high_sc(Pe_m, Sc, rising=None):
    """Transverse ``Pe_T`` for ``Sc > 550`` (Delgado Eqs. 45a and 45b; 45a is Augier's Eq. 17)."""
    rising = Pe_m <= 1600 if rising is None else rising
    if rising:
        return 1.0 / (1.0 / (TAU * Pe_m) + 1.0 / 12.0 - 8.1e-3 * (TAU * Pe_m) ** 0.268)
    return 45.9 - 33.9 * np.exp(-15.0 * Sc / Pe_m)


def danckwerts_outlet(k_tau, L, Pe_L):
    """Unconverted fraction of a first-order reactant, dispersed plug flow with closed ends."""
    Pe = Pe_L * L
    a = np.sqrt(1.0 + 4.0 * k_tau / Pe)
    return (4.0 * a * np.exp(0.5 * Pe * (1.0 - a))
            / ((1.0 + a) ** 2 - (1.0 - a) ** 2 * np.exp(-a * Pe)))


# --------------------------------------------------------------------------------- step response

def plain_step(T, L, Pe_L):
    """Step response of plain axial dispersion with a fixed inlet concentration (Augier Eq. 12).

    ``erfcx`` replaces ``exp(Pe_L L) erfc(...)``, which overflows in long beds.
    """
    a = 0.5 * (L - T) * np.sqrt(Pe_L / T)
    b = 0.5 * (L + T) * np.sqrt(Pe_L / T)
    ga = np.exp(-a**2)
    left = np.where(a > 0, 0.5 * erfcx(np.maximum(a, 0.0)) * ga,
                    1.0 - 0.5 * erfcx(np.maximum(-a, 0.0)) * ga)
    return left + 0.5 * ga * erfcx(b)


def _step_slopes(T, L, Pe_L):
    # derivatives of plain_step to ln(Pe_L) and to ln(T)
    a = 0.5 * (L - T) * np.sqrt(Pe_L / T)
    b = 0.5 * (L + T) * np.sqrt(Pe_L / T)
    ga = np.exp(-a**2)
    return (ga * (0.5 * L * Pe_L * erfcx(b) - (a + b) / (2.0 * np.sqrt(np.pi))),
            0.5 * L * np.sqrt(Pe_L / (np.pi * T)) * ga)


def fit_plain(tl, c, L, free_velocity=False):
    """Least-squares ``Pe_L`` of :func:`plain_step` for one curve per bed.

    Parameters
    ----------
    tl : ndarray, shape (m,)
        Times over the mean residence time (``T/L``), common to all beds.
    c : ndarray, shape (k, m)
        Concentration at the end of each bed.
    L : ndarray, shape (k,)
        Bed lengths.
    free_velocity : bool
        Fit the velocity as well (one factor on the time per bed).

    Returns
    -------
    ndarray, shape (k,)

    Raises
    ------
    RuntimeError
        When the iteration does not settle to 1e-9 in ``ln Pe_L``.
    """
    L = np.atleast_1d(np.asarray(L, float))[:, None]
    T = tl[None, :] * L
    trial = np.geomspace(0.05, 20.0, 14)
    sse = np.array([((plain_step(T, L, q) - c) ** 2).sum(1) for q in trial])
    y = np.log(trial[sse.argmin(0)])[:, None]           # start only; refined below
    w = np.zeros_like(y)
    for _ in range(200):
        Pe, Tv = np.exp(y), T * np.exp(w)
        r = plain_step(Tv, L, Pe) - c
        jy, jw = _step_slopes(Tv, L, Pe)
        if free_velocity:
            A, B, D = (jy**2).sum(1), (jy * jw).sum(1), (jw**2).sum(1)
            gy, gw = (jy * r).sum(1), (jw * r).sum(1)
            det = A * D - B**2
            dy, dw = -(D * gy - B * gw) / det, -(A * gw - B * gy) / det
        else:
            dy, dw = -(jy * r).sum(1) / (jy**2).sum(1), np.zeros(len(L))
        dy, dw = np.clip(dy, -0.7, 0.7), np.clip(dw, -0.2, 0.2)
        y, w = y + dy[:, None], w + dw[:, None]
        if max(np.abs(dy).max(), np.abs(dw).max()) < 1e-10:
            return np.exp(y[:, 0])
    if np.abs(dy).max() < 1e-9:
        return np.exp(y[:, 0])
    raise RuntimeError("the fit of the step response did not settle")


# ------------------------------------------------------------- the bed with slowly exchanging liquid

@dataclass(frozen=True)
class Exchange:
    """Slowly exchanging liquid: held fraction ``beta`` with exchange time ``theta`` (in d/u).

    ``beta`` and ``theta`` may be arrays with one value per bed. ``Pe0`` is the ``Pe_L`` of the moving
    liquid alone.
    """

    theta: object
    beta: object
    Pe0: float = 2.0

    def phi(self, s):
        """``phi(s)``: accumulation term of moving plus held liquid."""
        b = np.asarray(self.beta)[..., None]
        return s * (1.0 - b + b / (1.0 + s * np.asarray(self.theta)[..., None]))

    def transfer(self, s, L):
        """Transfer function of the moving liquid from the inlet to ``zeta = L``."""
        L = np.asarray(L, float)[..., None]
        return np.exp(0.5 * self.Pe0 * L * (1.0 - np.sqrt(1.0 + 4.0 * self.phi(s) / self.Pe0)))


@lru_cache(maxsize=8)
def _waves(times, n_nodes):
    tl = np.frombuffer(times)
    ang = np.pi * np.outer(np.arange(n_nodes + 1), tl) / (2.0 * tl[-1])
    return np.cos(ang), np.sin(ang)


# codehealth: allow params -- the bed, the record and the two knobs of the inversion
def step_response(ex, L, tl, n_nodes=700, shift=12.0):
    """Step response at the end of beds of length ``L`` by a Fourier sum over the transfer function.

    ``f(t) = e^{at}/T [F(a)/2 + sum Re F(a + i k pi/T) e^{i k pi t/T}]`` with ``T`` twice the last time
    and ``a T = shift``; the aliasing error is ``e^{-2 shift}``. All beds share the nodes because time is
    counted in residence times ``tl = T/L``.
    """
    L = np.atleast_1d(np.asarray(L, float))
    period = 2.0 * tl[-1]
    k = np.arange(n_nodes + 1)
    sig = shift / period + 1j * np.pi * k / period
    s = sig[None, :] / L[:, None]
    F = ex.transfer(s, L) / sig[None, :]
    F[:, 0] *= 0.5
    cos, sin = _waves(tl.tobytes(), n_nodes)
    return np.exp(shift * tl / period) / period * (F.real @ cos - F.imag @ sin)


# codehealth: allow params -- the bed, the times and the two knobs of the sum
def step_euler(ex, L, T, M=30, K=12):
    """Step response of one bed at times ``T`` by the Euler-summed Fourier series (second inversion).

    Every time has its own nodes, so this shares no node and no summation with :func:`step_response`.
    """
    A = 20.0
    T = np.atleast_1d(np.asarray(T, float))
    k = np.arange(M + K + 1)
    s = (A + 2j * np.pi * k[None, :]) / (2.0 * T[:, None])
    F = (ex.transfer(s, np.full(len(T), float(L))) / s).real * (-1.0) ** k
    F[:, 0] *= 0.5
    part = np.cumsum(F, axis=1)[:, M:]
    w = np.ones(K + 1)
    for j in range(1, K + 1):
        w[j] = w[j - 1] * (K - j + 1) / j
    return np.exp(0.5 * A) / T * (part @ w) / 2.0**K


def transform_moments(ex, L, radius=0.01, n=64):
    """Mean and variance of the residence time from ``ln G`` on a small circle around ``s = 0``."""
    z = radius * np.exp(2j * np.pi * np.arange(n) / n)
    lg = 0.5 * ex.Pe0 * L * (1.0 - np.sqrt(1.0 + 4.0 * ex.phi(z) / ex.Pe0))
    c1 = (lg / z).mean().real
    c2 = (lg / z**2).mean().real
    return -c1, 2.0 * c2


@dataclass(frozen=True)
class Reading:
    """One variant of the length model: what is fixed, what is fitted and to which points.

    ``n`` : exponent of the exchange time; ``None`` means fitted. ``Pe_m_min`` : leave out points below it.
    ``free_velocity`` : the fit of each step response has the velocity as a second unknown, as in Han et al.
    ``window`` : length of the fitted record in residence times. ``spread`` : standard deviation, in d,
    of a fixed extra inlet or probe spread in the measured values. ``beta_const`` : the held fraction is one
    fitted constant (between 0 and 1) and ``Pe_inf`` follows the flow rate, instead of the other way round.
    ``Pe_inf`` : a value of ``Pe_inf`` held fixed instead of fitted (``None``: fitted).
    """

    label: str = "baseline"
    Pe0: float = 2.0
    n: float | None = None
    Pe_m_min: float = 900.0
    free_velocity: bool = True
    window: float = 3.0
    spread: float = 0.0
    beta_const: bool = False
    Pe_inf: float | None = None


# codehealth: allow params -- the three fitted constants and Pe_0
def closure(Pe_m, C, n, Pe_inf, Pe0=2.0, beta=None):
    """Exchange time ``theta = C Pe_m^n`` and held fraction ``beta = (1/Pe_inf - 1/Pe0)/theta``.

    ``beta`` cannot pass 1: where it would, ``theta`` is raised to the value that gives 1.
    With ``beta`` given (``Pe_inf`` is then not used) the held fraction is that constant at every flow rate.
    """
    if beta is not None:
        theta = C * np.asarray(Pe_m, float) ** n
        return theta, np.full_like(theta, beta)
    extra = max(1.0 / Pe_inf - 1.0 / Pe0, 0.0)
    theta = np.maximum(C * np.asarray(Pe_m, float) ** n, extra)
    return theta, extra / theta


def _constants(x, rd):
    # C, n and Pe_inf (with beta_const: the held fraction, through a logistic transform) from the fitted vector
    if rd.Pe_inf is not None:
        return float(np.exp(x[0])), float(x[1]) if rd.n is None else rd.n, rd.Pe_inf
    last = 1.0 / (1.0 + np.exp(-x[-1])) if rd.beta_const else np.exp(x[-1])
    return float(np.exp(x[0])), float(x[1]) if rd.n is None else rd.n, float(last)


def _exchange(x, rd, Pe_m):
    C, n, last = _constants(x, rd)
    return Exchange(*closure(Pe_m, C, n, last, rd.Pe0, beta=last if rd.beta_const else None), rd.Pe0)


def apparent(ex, L, window=3.0, free_velocity=True, **inversion):
    """``Pe_L`` that a fit of plain dispersion reports for beds of length ``L`` (300 equal times)."""
    tl = window * np.arange(1, 301) / 300.0
    return fit_plain(tl, step_response(ex, L, tl, **inversion), L, free_velocity)


class LengthModel:
    """The exchange model fitted to measurements at several distances from the inlet of one bed.

    Parameters
    ----------
    reading : Reading
    L, Pe_m, Pe_L : array_like
        Bed length over particle diameter, molecular Peclet number and measured ``Pe_L``.

    Attributes
    ----------
    x : ndarray
        Fitted parameters (logarithms, except the exponent).
    rms : float
        Root mean square of the deviations in ``ln Pe_L``.
    """

    def __init__(self, reading, L, Pe_m, Pe_L):
        rd = self.reading = reading
        L, Pe_m, Pe_L = (np.asarray(v, float) for v in (L, Pe_m, Pe_L))
        keep = Pe_m > rd.Pe_m_min
        self.L, self.Pe_m, self.Pe_L = L[keep], Pe_m[keep], Pe_L[keep]
        start = [0.7, 0.27, -0.74] if rd.n is None else [2.5 - 7.0 * rd.n, -0.74]
        if rd.beta_const:
            start = [*start[:-1], 0.0]
        if rd.Pe_inf is not None:
            start = start[:-1]
        best = least_squares(lambda x: np.log(self._measured(x) / self.Pe_L), start,
                             diff_step=1e-5, xtol=1e-10, ftol=1e-12, gtol=1e-12)
        if not best.success:
            raise RuntimeError(f"fit of variant {rd.label!r}: {best.message}")
        self.x, self.jac = best.x, best.jac
        self.rms = float(np.sqrt(np.mean(best.fun**2)))

    def _measured(self, x):
        rd = self.reading
        pe = apparent(_exchange(x, rd, self.Pe_m), self.L, rd.window, rd.free_velocity)
        return 1.0 / (1.0 / pe + rd.spread**2 / (2.0 * self.L))

    @property
    def parameters(self):
        """``C``, ``n``, ``Pe_inf``."""
        return _constants(self.x, self.reading)

    def standard_errors(self):
        """Standard errors of the fitted parameters (linear, equal weights)."""
        dof = len(self.L) - len(self.x)
        s2 = self.rms**2 * len(self.L) / dof
        return np.sqrt(s2 * np.diag(np.linalg.inv(self.jac.T @ self.jac)))

    def exchange(self, Pe_m):
        """The :class:`Exchange` at ``Pe_m`` with the fitted parameters."""
        return _exchange(self.x, self.reading, np.atleast_1d(np.asarray(Pe_m, float)))

    # codehealth: allow params -- length, flow and the inversion's own knobs
    def predict(self, L, Pe_m, **inversion):
        """``Pe_L`` at other lengths and flow rates, without the extra spread of the measured beds."""
        rd = self.reading
        Pe_m = np.atleast_1d(np.asarray(Pe_m, float))
        L = np.broadcast_to(np.asarray(L, float), Pe_m.shape)
        return apparent(self.exchange(Pe_m), L, rd.window, rd.free_velocity, **inversion)


# ------------------------------------------------------------------------ the same bed with pymrm

class ExchangeBed:
    """The bed with slowly exchanging liquid as a transient pymrm model, shape ``(n_z, 2)``.

    Field 0 is the moving liquid, field 1 the held liquid:

    ``(1-beta) dc_m/dT + dc_m/dzeta - (1/Pe0) d2c_m/dzeta2 + (beta/theta)(c_m - c_s) = 0``,
    ``beta dc_s/dT = (beta/theta)(c_m - c_s)``.

    The model is linear, so its operators are assembled once and each time step is one back
    substitution. The upwind flux carries the numerical dispersion ``h/2``; the dispersion on the
    interior faces is lowered by ``h/2``, which makes the flux central (needs ``h < 2/Pe0``).

    Parameters
    ----------
    theta, beta, Pe0 : float
        Exchange time, held fraction, ``Pe_L`` of the moving liquid.
    L : float
        Bed length at which the curve is read, a cell face.
    n : int
        Cells up to ``L``.
    extension : float
        Extra bed behind ``L`` with a zero-gradient end.
    central : bool
        ``False`` leaves the numerical dispersion of the upwind flux in (a defect for the break table).
    unit : float
        Length and time unit in ``d`` and ``d/u``; the answer cannot depend on it, so a value other than
        1 measures the round-off.
    """

    # codehealth: allow params -- bed, grid and scheme, each turned by a break row
    def __init__(self, theta, beta, Pe0, L, n, extension=10.0, central=True, unit=1.0):
        h = L / n / unit
        self.n, self.L, self.unit = n, L, unit
        n_z = n + int(np.ceil(extension / unit / h - 1e-9))
        self.shape = shape = (n_z, 2)
        x_f = h * np.arange(n_z + 1)
        D = 1.0 / Pe0 / unit
        # inlet: c = 1 in both fields (the held liquid is not transported); outlet: dc/dn = 0
        bc = ({"a": 0.0, "b": 1.0, "d": 1.0}, {"a": 1.0, "b": 0.0, "d": 0.0})
        moves = np.array([[1.0, 0.0]])
        conv, conv_bc = construct_convflux_upwind(shape, x_f, bc=bc, v=moves)
        grad, grad_bc = construct_grad(shape, x_f, bc=bc)
        D_f = np.full((n_z + 1, 1), D)
        if central:
            D_f[1:-1] -= 0.5 * h
        D_mat = construct_coefficient_matrix(D_f * moves, shape, axis=0)
        div = construct_div(shape, x_f, nu=0)                       # nu = 0: flat geometry
        rate = beta / theta * unit
        exchange = construct_coefficient_matrix(rate * np.array([[[1.0, -1.0], [-1.0, 1.0]]]),
                                                shape=((n_z, 2, 1), (n_z, 1, 2)))
        self.A = div @ (conv - D_mat @ grad) + exchange
        self.b = np.asarray((div @ (conv_bc - D_mat @ grad_bc)).todense()).ravel()
        self.M = construct_coefficient_matrix(np.array([[1.0 - beta, beta]]), shape)

    def run(self, t_end, n_t):
        """Step at the inlet from an empty bed; BDF2 after one backward Euler step.

        Returns
        -------
        T, c : ndarray, shape (n_t + 1,)
            Times and the concentration of the moving liquid on the face at ``L`` (the mean of its two
            cells, which is what the central flux carries).
        """
        dt = t_end / self.unit / n_t
        first = splu(self.M / dt + self.A)
        later = splu(1.5 / dt * self.M + self.A)
        i = 2 * (self.n - 1)
        out = np.zeros(n_t + 1)
        old = np.zeros(self.A.shape[0])
        c = first.solve(-self.b)
        out[1] = 0.5 * (c[i] + c[i + 2])
        for k in range(2, n_t + 1):
            old, c = c, later.solve(self.M @ (2.0 * c - 0.5 * old) / dt - self.b)
            out[k] = 0.5 * (c[i] + c[i + 2])
        return np.linspace(0.0, t_end, n_t + 1), out


def step_moments(T, c):
    """Mean and variance of the residence time from a step response recorded from ``T = 0``."""
    mean = np.trapezoid(1.0 - c, T)
    return mean, 2.0 * np.trapezoid(T * (1.0 - c), T) - mean**2


# ------------------------------------------------------------------------- functions for reuse

FIG7_RANGE = {
    57.0: (21, 7772), 71.0: (23, 8776), 102.0: (28, 10605), 143.0: (129, 8518), 200.0: (40,
    15001), 283.0: (120, 17876), 424.0: (59, 22257), 754.0: (53, 40145), 993.0: (125, 47177),
    1930.0: (90, 68073)}
"""Smallest and largest ``Pe_m`` of the measured points per Schmidt number (Delgado Fig. 7, digitised).

The series Sc 1358 is left out: only 3 of its markers could be read."""

HAN_D = {5: 421.71, 4: 320.29, 3: 211.43, 2: 73.43}
"""Distance from the inlet over particle diameter of the probes of Han et al. (1985): 147.6, 112.1, 74.0 and 25.7 cm
over 0.35 cm (pp. 282 to 284)."""

HAN_RANGE = {HAN_D[2]: (1400.0, 4723.0), HAN_D[3]: (1400.0, 12043.0), HAN_D[4]: (1400.0, 11944.0),
             HAN_D[5]: (1400.0, 12449.0)}
"""Range of ``Pe_m`` of the length model per distance: from 1400, just below the lowest fitted points
(1413 to 1427), to the highest measured point (Han et al. Fig. 9, digitised)."""

HAN_FIT = (31.839, -0.096819, 0.56156)
"""``C``, ``n``, ``Pe_inf`` of the length model fitted to the four distances of Han et al. (baseline)."""


def data_limits(table, key):
    """Range of ``Pe_m`` covered by the measurements at ``key``, interpolated between the series."""
    keys = np.array(sorted(table))
    lo, hi = (np.log([table[k][i] for k in keys]) for i in (0, 1))
    return (float(np.exp(np.interp(np.log(key), np.log(keys), lo))),
            float(np.exp(np.interp(np.log(key), np.log(keys), hi))))


# codehealth: allow params -- one range check for both reuse functions
def _checked(name, table, key, Pe_m, extrapolate, below=""):
    key, q = float(key), np.asarray(Pe_m, float)
    if not (np.isfinite(key) and key > 0 and np.all(np.isfinite(q)) and np.all(q > 0)):
        raise ValueError(f"{name} and Pe_m must be positive numbers")
    if extrapolate:
        return q
    if not 0.999 * min(table) <= key <= 1.001 * max(table):
        raise ValueError(f"{name} = {key:g} is outside the measured {min(table):g} to {max(table):g}")
    lo, hi = data_limits(table, key)
    if np.any(q < lo * (1 - 1e-9)) or np.any(q > hi * (1 + 1e-9)):
        hint = below if np.any(q < lo) else ""
        raise ValueError(f"at {name} = {key:g} the range of Pe_m is {lo:.0f} to {hi:.0f}{hint}")
    return q


def axial_peclet(Pe_m, Sc, extrapolate=False):
    """``Pe_L = u d/D_L`` of a long column of liquid from Delgado's correlation (Eqs. 18 and 19).

    Parameters
    ----------
    Pe_m : float or array_like
        ``u d/D_m`` with the interstitial velocity ``u`` (superficial velocity over porosity).
    Sc : float
        Schmidt number ``nu/D_m`` at the temperature of the column.
    extrapolate : bool
        Allow a point outside the measurements.

    Notes
    -----
    For random, well-packed beds of spheres (Delgado, p. 289) and beds at least as long as the length
    criterion :func:`length_criterion` asks. The allowed range is that of the measured points of Fig. 7
    read for this page, interpolated between the Schmidt numbers, not a rectangle around them.

    Raises
    ------
    ValueError
        For a value that is not positive, or outside the measurements unless ``extrapolate`` is true.
    """
    return delgado(_checked("Sc", FIG7_RANGE, Sc, Pe_m, extrapolate), Sc)


def fitted_axial_peclet(L_over_d, Pe_m, extrapolate=False):
    """``Pe_L`` that a fit of plain dispersion reports at ``L_over_d`` from the inlet (model fitted to Han).

    For a liquid with ``Sc`` near 560 only: the model has no Schmidt number of its own. The range is ``Pe_m``
    1400 to about 12,000 and 73.4 to 422 particle diameters; the fitted points begin at ``Pe_m`` 1413. The bed of 16.4 d of the simulation is an
    extrapolation and needs ``extrapolate=True``; its result depends on the assumed ``Pe_0`` (here 2).

    Raises
    ------
    ValueError
        As :func:`axial_peclet`; also for a scalar ``L_over_d`` that is not positive.
    """
    q = np.atleast_1d(_checked("L/d", HAN_RANGE, L_over_d, Pe_m, extrapolate,
                               "; below it use axial_peclet, but at low flow the measurements scatter by a factor of two or more"))
    out = apparent(Exchange(*closure(q, *HAN_FIT)), np.full(q.shape, float(L_over_d)))
    return out if np.ndim(Pe_m) else float(out[0])


def front_width(ex, L, low=0.1, high=0.9):
    """Time between 10 % and 90 % of a step at the end of a bed of ``L``, in ``d/u``."""
    def crossing(level):
        r = find_roots(lambda T: float(step_euler(ex, L, T, M=200)[0]) - level, 0.1 * L, 6.0 * L, n_scan=80)
        if len(r["roots"]) != 1:
            raise RuntimeError(f"{len(r['roots'])} crossings of {level}")
        return r["roots"][0]

    return crossing(high) - crossing(low)


# ------------------------------------------------------- the studies of the page, one configuration

FLOWS = ("70", "1421", "5638", "7608", "17275", "27696", "68538")
"""Names of the seven flow rates of the simulation without wall (rounded ``Pe_m``)."""

BASE = Reading("$Pe_0$ = 2 (baseline)")
N_ONE = Reading("the same with $n$ = 1, exchange by diffusion", n=1.0, beta_const=True)
PE0_1 = Reading("$Pe_0$ = 1", Pe0=1.0)
PE0_5 = Reading("$Pe_0$ = 5", Pe0=5.0)
PE0_10 = Reading("$Pe_0$ = 10", Pe0=10.0)
PE0_50 = Reading("$Pe_0$ = 50", Pe0=50.0)
PE_INF_CORR = 0.46   # CHOSEN: Delgado's correlation at Sc 560 gives 0.46 for Pe_m 1421 to 7608
PE0_1_HELD, PE0_08_HELD, PE0_07_HELD = LOW_HELD = tuple(
    Reading(f"$Pe_0$ = {x:g} and $Pe_\\infty$ = {PE_INF_CORR}", Pe0=x, Pe_inf=PE_INF_CORR) for x in (1.0, 0.8, 0.7))
VARIANTS = (BASE, PE0_1, PE0_5, PE0_10, PE0_50, *LOW_HELD,
            Reading("$n$ = 0, exchange time constant in $d/u$", n=0.0),
            Reading("held fraction the same at all flow rates ($Pe_0$ = 2, $n$ fitted)", beta_const=True), N_ONE,
            Reading("$Pe_0$ = 5 and 5 d of extra spread in the data", Pe0=5.0, spread=5.0))
"""The variants of the length model in the table of the page."""

_LEGACY = dict(Pe_m_min=0.0, free_velocity=False)
CHECK_READINGS = (Reading("check", **_LEGACY), Reading("check, n = 1/3", n=1 / 3, **_LEGACY),
                  Reading("check, n = 1", n=1.0, **_LEGACY))
"""Fits to the points of Delgado's Fig. 2, used for the rows of the check table only."""


@dataclass(frozen=True)
class Config:
    """Every choice that a row of the break table changes."""

    Sc: float = 700.0                 # simulation (Augier p. 1061)
    Sc_fig7: float | None = None      # one Sc for all series of Fig. 7 instead of the printed ones
    constant75: float = 75.0          # Eq. 19
    rule_limit: float = 2.0           # Pe_L of the simple rule at high flow
    Sc_jv: float = 820.0              # Jacques and Vermeulen (Delgado Table 1)
    eps_jv: float = 0.40              # CHOSEN inside the printed 0.26 to 0.40
    Sc_points: float = 754.0          # measured series set beside the simulation
    Sc_maier: float = 476.0           # Maier et al. p. 2068: Pe = 476 corresponds to Re = 1
    maier_factor: float = 1.0         # on the Peclet number of Maier et al.
    eps_sim: float = 0.37             # Augier p. 1059
    axis_eps: float = 1.0             # below 1: flow axis of Fig. 14 made with the superficial velocity
    eps_gunn: float = 0.375           # Gunn's equation, middle of the beds of Fig. 7
    crit_L: float = 16.4
    crit_L_high: float = 16.4
    jv_reach: float = 5.0             # CHOSEN: Jacques and Vermeulen points up to this multiple of Han's highest Pe_m
    eps_han: float = 0.41             # Han et al. p. 283; turns their Pe_p into Pe_m
    han_reference: int = 5            # the probe to which D_L at the shortest distance is compared
    han_middle: int = 3               # a second probe for the same comparison
    variants: tuple = VARIANTS
    rms_limit: float = 0.16           # CHOSEN with the values known: variants that describe the measurements
    jv_length: float = 640.0 / 5.6    # d, the longest bed over the smallest particles of Jacques and Vermeulen (Delgado Table 1)
    known_velocity: bool = True       # False: the "known velocity" set is the fits with the velocity free
    held: bool = True                 # False: no held liquid in the prediction at 16.4 d
    central: bool = True
    theta_pymrm: float = 1.0          # factor on the exchange time in the pymrm bed only
    unit: float = 1.1                 # of the round-off companion
    companion_type: type = np.float64
    record: float = 20.0
    short_record: float = 6.0
    eq18_constant: float = 0.14
    design_Sc: float = 700.0
    k_tau: float = 3.0
    design_low: float = 20.0          # lower end of the root scan, in d


def _low_high(prefix, v):
    return {f"{prefix}_min": float(np.min(v)), f"{prefix}_max": float(np.max(v))}


def study_correlation(cfg, data):
    """Delgado's correlation beside the points of his Figs. 7 and 8."""
    Sc, q, pe = data["fig7"]
    dev = delgado(q, Sc if cfg.Sc_fig7 is None else cfg.Sc_fig7, cfg.constant75) / pe - 1.0
    g = gunn(q, Sc, cfg.eps_gunn) / pe - 1.0
    rule = simple_rule(q, cfg.rule_limit)
    Re, pj = data["jv"]
    jv = lambda e: delgado(Re * cfg.Sc_jv / e, cfg.Sc_jv, cfg.constant75) / pj   # noqa: E731
    r = jv(cfg.eps_jv)
    return {"c1_share": float(np.mean(np.abs(dev) <= 0.2)), "c1_count": int(np.sum(np.abs(dev) <= 0.2)),
            "c1_largest_dev": float(np.abs(dev).max()), "c1_gunn_count": int(np.sum(np.abs(g) <= 0.2)),
            "c1_rule_count": int(np.sum(np.abs(rule / pe - 1.0) <= 0.2)),
            "c1_max_factor": float((rule / pe).max()), "c2_count_bound": float(np.sum(np.abs(r - 1) <= 0.2)),
            "c2_count": int(np.sum(np.abs(r - 1) <= 0.2)), "c2_mean_ratio": float(np.exp(np.log(r).mean())),
            "c1_count_corr": int(np.sum(np.abs(pe / delgado(q, Sc if cfg.Sc_fig7 is None else cfg.Sc_fig7, cfg.constant75) - 1.0) <= 0.2)),
            "c2_count_corr": int(np.sum(np.abs(1.0 / r - 1) <= 0.2)),
            "c2_count_026": int(np.sum(np.abs(jv(0.26 if cfg.eps_jv == 0.40 else cfg.eps_jv) - 1) <= 0.2))}


def study_simulation(cfg, data):
    """The simulated coefficients beside the correlation, the measurements and the other sources."""
    q, sim = (v / cfg.axis_eps for v in data["sim"])
    qw, wall = data["wall"]
    qc, col = data["columns"]
    ratio = sim / delgado(q, cfg.Sc)
    out = {f"ratio_{k}": float(v) for k, v in zip(FLOWS, ratio)}
    out |= _low_high("c3", ratio[:3]) | _low_high("c4", ratio[3:])
    for sc in (300.0, 1000.0):
        r = sim / delgado(q, sc if cfg.Sc == 700.0 else cfg.Sc)
        out |= _low_high(f"sc{sc:.0f}_low", r[:3]) | _low_high(f"sc{sc:.0f}_high", r[3:])
    w = wall / delgado(qw, cfg.Sc)
    out |= {"c5_wall_dev": float(np.abs(w[:4] - 1).max())} | _low_high("wall_high", w[4:])
    w3 = wall / delgado(qw, 300.0 if cfg.Sc == 700.0 else cfg.Sc)
    out |= {"wall300_below_min": float(1 - w3[:4].max()), "wall300_below_max": float(1 - w3[:4].min())}
    pe_re, left_out = figure_ratios(data["transverse"][0] / cfg.axis_eps, data["re15"])
    out |= {"pe_re_min": float(pe_re.min()), "pe_re_max": float(pe_re.max()), "pe_re_mean": float(pe_re.mean()),
            "sc_fig_mean": float(pe_re.mean() * cfg.eps_sim), "sc_fig_min": float(pe_re.min() * cfg.eps_sim),
            "sc_fig_max": float(pe_re.max() * cfg.eps_sim), "sc_fig_round": float(np.round(pe_re.mean() * cfg.eps_sim, -1)),
            "_n_pairs": pe_re.shape[1], "_left_out": left_out}
    out |= _low_high("columns", col / delgado(qc, cfg.Sc))
    r = measured_ratio(data, cfg.Sc_points)
    out |= _low_high("c17", r)
    out["c17_bound"] = out["c17_min"]
    m = data["maier"][0] * cfg.maier_factor
    pm = m / data["maier"][1]
    high = m > 900.0 * cfg.maier_factor
    out |= _low_high("c16", pm[high])
    out["c16_correlation"] = float(delgado(m[high], cfg.Sc_maier).max())
    out["c18_bed"] = float(koch_brady(q[1], cfg.eps_sim))
    out["c18_interstitial"] = float(koch_brady(q[1], cfg.eps_sim, "interstitial"))
    return out


def figure_ratios(Pe_m, re15, tol=1.2):
    """``Pe_m/Re`` of the flow rates that Figs. 14 and 15 of Augier et al. share, one row per contraction.

    The ``n`` flow rates of the transverse series of Fig. 14 are paired with the top ``n`` of the ``n + 1``
    flow rates of Fig. 15, in order from the highest. A pair whose ratio is more than ``tol`` times the
    median of all of them has no partner (Pe_m 20,523 against Re 15) and is left out.
    Returns the ratios of the pairs kept and the ``Pe_m`` left out.
    """
    q = np.sort(np.asarray(Pe_m, float))
    ratios = np.array([q / np.sort(np.asarray(re, float))[-len(q):] for re in re15.values()])
    med = np.median(ratios)
    keep = np.all((ratios < tol * med) & (ratios > med / tol), axis=0)
    return ratios[:, keep], q[~keep]


def study_jv(cfg, data):
    """The fitted length model at the beds of Jacques and Vermeulen, beyond the flow range of Han et al."""
    Re, pj = data["jv"]
    q = Re * cfg.Sc_jv / cfg.eps_jv
    hmax = max(hi for _, hi in HAN_RANGE.values())
    far = (q > hmax) & (q < cfg.jv_reach * hmax)
    model = np.array([fitted_axial_peclet(cfg.jv_length, v, extrapolate=True) for v in q[far]])
    r = model / pj[far]
    return {"jv_ratio_min": float(r.min()), "jv_ratio_max": float(r.max()), "_jv_pem": q[far], "_jv_model": model,
            "_jv_measured": pj[far]}


def measured_ratio(data, Sc):
    """Simulated ``Pe_L`` over the measured series ``Sc``, interpolated in ``ln Pe_m``.

    Only the flow rates inside the measured range; two points at one ``Pe_m`` count as their mean.
    """
    S, q, pe = data["fig7"]
    x = np.unique(q[S == Sc])
    y = np.array([np.log(pe[(S == Sc) & (q == v)]).mean() for v in x])
    qs, sim = data["sim"]
    ok = (qs >= x[0]) & (qs <= x[-1])
    return sim[ok] / np.exp(np.interp(np.log(qs[ok]), np.log(x), y))


def han_points(cfg, data):
    """Distance, ``Pe_m`` and ``Pe_L`` of Han et al.: ``Pe_m = Pe_p (1-eps)/eps`` with their Eq. 5."""
    L, Pe_p, D = data["han"]
    Pe_m = Pe_p * (1.0 - cfg.eps_han) / cfg.eps_han
    return L, Pe_m, Pe_m / D


def study_han(cfg, data):
    """What the points of Han et al. show without any model."""
    L, q, pe = han_points(cfg, data)
    k = ((1.0 - cfg.eps_han) / cfg.eps_han) ** 2
    low = q < 500.0
    ref = np.isclose(L, HAN_D[cfg.han_reference])
    out = _low_high("han_low", pe[low])
    # the bed at the greatest distance below Pe_m 900, over the correlation at its Schmidt number
    far = ref & (q < 900.0)
    out |= _low_high("han422_low_ratio", pe[far] / delgado(q[far], 560.0))
    # D_L at the shortest distance over D_L at 422 d, at the same flow, as in their Fig. 10
    near = np.isclose(L, HAN_D[2]) & (q > 900.0)
    mid = np.isclose(L, HAN_D[cfg.han_middle])
    at_ref, at_mid = (np.exp(np.interp(np.log(q[near]), np.log(q[k_]), np.log(pe[k_]))) for k_ in (ref, mid))
    out |= _low_high("near_far", at_ref / pe[near]) | _low_high("near_mid", at_mid / pe[near])
    i = np.argmin((L / q * k)[near])       # the point farthest below the length criterion
    out |= {"han_theta_min": float((L / q * k)[near][i]), "near_far_there": float((at_ref / pe[near])[i])}
    # the same measurements as drawn in Delgado's Fig. 2, at the greatest distance
    Lo, qo, po = data["han_fig2"]
    far = Lo == 420.0
    new = np.exp(np.interp(np.log(qo[far]), np.log(q[ref]), np.log(pe[ref])))
    out["drawing_low"] = float((new / po[far])[0])
    out["drawing_high"] = float(np.abs(new / po[far] - 1.0)[qo[far] > 5000.0].max())
    out["_drawing"] = (qo[far][0], po[far][0], new[0])
    return out


def study_criterion(cfg, data):
    """The length criterion for the bed of the simulation, for porosities 0.33, 0.37 and 0.414."""
    q, eps = data["sim"][0], np.array([0.33, 0.37, 0.414])
    return {"c6_low": float(length_criterion(cfg.crit_L, q[0], eps).min()),
            "c6_high": float(length_criterion(cfg.crit_L_high, q[1], eps).max()),
            "crit_sim": float(length_criterion(cfg.crit_L_high, q[1], cfg.eps_sim)),
            "crit_coef": float(0.3 / length_criterion(1.0, 1.0, cfg.eps_sim))}   # L/d over Pe_m at which the criterion is met


_FITS = {}   # fits by variants and porosity: the break rows that change neither use them again


def study_length(cfg, data):
    """The length model fitted to Han et al. and carried to 16.4 d: baseline and variants."""
    q, sim = data["sim"]
    key = (cfg.variants, cfg.eps_han)
    if key not in _FITS:
        _FITS[key] = all_readings(cfg.variants, han_points(cfg, data), q)
    fits = _FITS[key]
    first = fits[0][1]
    out = {"fit_rms": first.rms, "fit_n": first.parameters[1], "fit_Pe_inf": first.parameters[2],
           "_points": len(first.L), "_fits": fits}
    if first.reading.n is None:
        out["fit_n_se"] = float(first.standard_errors()[1])
    pred = fits[0][2] if cfg.held else fit_no_held(16.4, q, first.reading.Pe0)
    out |= {f"pred_{k}": float(v) for k, v in zip(FLOWS[1:], pred[1:])}
    good = np.array([p for _, m, p in fits if m.rms < cfg.rms_limit] if cfg.held else [pred])[:, 1:4]
    for i, k in enumerate(FLOWS[1:4]):
        out[f"span_{k}_min"] = float(good[:, i].min())
    wide = [p for rd, _, p in fits if rd.Pe0 == 50.0 and rd.n is None and not rd.beta_const]
    if wide and cfg.held:
        out["pe0_50_1421"] = float(wide[0][1])
    # the same beds read with the velocity known, since the paper does not print how the simulation was fitted
    known = np.array([apparent(m.exchange(q[1:3]), np.full(2, 16.4), free_velocity=False)
                      for _, m, _ in fits if m.rms < cfg.rms_limit]) if cfg.held and cfg.known_velocity else good[:, :2]
    out |= _low_high("known_1421", known[:, 0]) | _low_high("known_5638", known[:, 1])
    corr = delgado(q[1:3], cfg.Sc)
    out["above_corr_min"] = float(min((good[:, :2] / corr).min(), (known / corr).min()))   # every value at 16.4 d over the correlation's
    out["inside"] = float((sim[1:4] / good.min(0)).min())      # simulated value over the lower end, at the three flow rates
    out["known_gap"] = float(sim[1] / known[:, 0].max())       # above 1: a part of the gap remains with the velocity known
    n1 = [(m, p) for rd, m, p in fits if rd.n == 1.0 and rd.beta_const]
    if n1:
        out |= {"rms_n1": n1[0][0].rms, **{f"n1_{k}": float(v) for k, v in zip(FLOWS[1:4], n1[0][1][1:4])}}
    for name, like in (("pe0_1", PE0_1), ("held", PE0_1_HELD), ("held08", PE0_08_HELD), ("held07", PE0_07_HELD)):   # low Pe_0, with Pe_inf fitted or held
        one = [(m, p) for rd, m, p in fits if rd.n is None and not rd.beta_const and (rd.Pe0, rd.Pe_inf) == (like.Pe0, like.Pe_inf)]
        if one:
            out |= {f"{name}_rms": one[0][0].rms, **{f"{name}_{k}": float(v) for k, v in zip(FLOWS[1:4], one[0][1][1:4])}}
            if like.Pe_inf is None:
                out["pe0_1_Pe_inf"] = float(one[0][0].parameters[2])
    # the baseline at the nearest distance of Han et al., against the measurements there and between there and 211 d
    m = first
    near = np.isclose(m.L, HAN_D[2])
    model_at = m._measured(m.x)[near]
    dev = model_at / m.Pe_L[near] - 1.0
    out |= {"dev_73_mean": float(dev.mean()), "dev_73_min": float(dev.min()), "dev_73_max": float(dev.max())}
    out["dev_73_above"] = int(np.sum(model_at > m.Pe_L[near]))
    out["_dev_73_n"] = int(near.sum())
    ratio = m.predict(HAN_D[3], m.Pe_m[near]) / m.predict(HAN_D[2], m.Pe_m[near])
    out |= {"model_ratio_min": float(ratio.min()), "model_ratio_max": float(ratio.max())}
    return out


def fit_no_held(L, Pe_m, Pe0):
    """``Pe_L`` at ``L`` without held liquid: plain dispersion, which gives ``Pe0`` back."""
    one = np.ones(len(Pe_m))
    return apparent(Exchange(one, 0.0 * one, Pe0), L * one)


def all_readings(readings, points, Pe_m):
    """Fit every variant to ``points``; returns a list of ``(variant, model, prediction at 16.4 d)``."""
    models = [LengthModel(rd, *points) for rd in readings]
    return [(rd, m, m.predict(16.4, Pe_m)) for rd, m in zip(readings, models)]


def study_front(cfg, data=None):
    """Width of a front (10 to 90 %) with held liquid over that with the simple rule's ``Pe_L = 2``."""
    one, zero = np.ones(1), np.zeros(1)
    ex = Exchange(*closure(np.array([1421.0]), *HAN_FIT)) if cfg.held else Exchange(one, zero)
    plain = Exchange(one, zero)
    return {f"front_{L:.0f}": front_width(ex, L) / front_width(plain, L)
            for L in (73.43, 160.0, 420.0)}


# codehealth: allow params -- grid, unit and fitted constants, turned by the grid study and break rows
def pymrm_bed(cfg, Pe_m, n, fit=HAN_FIT, unit=1.0):
    """The bed of 16.4 d at ``Pe_m`` with the fitted model, solved by :class:`ExchangeBed`."""
    theta, beta = closure(Pe_m, *fit)
    return ExchangeBed(float(theta) * cfg.theta_pymrm, float(beta), 2.0, 16.4, n, central=cfg.central,
                       unit=unit)


def study_pymrm(cfg, data=None, grids=(82, 164, 328, 656)):
    """Grid study of the pymrm bed, its gap to the transform and the variance of its curve.

    The fit of this study has the velocity known: with a fitted velocity the errors nearly cancel (about 1e-4 on
    the coarsest grid) and show no clean order there.
    """
    tl = np.arange(1, 301) / 100.0

    def fitted(n, unit=1.0, kind=np.float64):
        step = n // 82
        _, c = pymrm_bed(cfg, 1421.0, n, unit=unit).run(3 * 16.4, 300 * step)
        return float(fit_plain(tl, c.astype(kind)[None, step::step], [16.4], free_velocity=False)[0])

    def by_variance(n, Pe_m=1421.0, record=None):
        record = cfg.record if record is None else record
        bed = pymrm_bed(cfg, Pe_m, n)
        return 2 * 16.4 / step_moments(*bed.run(record * 16.4, int(round(record * 100 * n / 82))))[1]

    st = observed_orders(fitted, grids)
    v = np.array(st["values"])
    other = np.array([fitted(n, cfg.unit, cfg.companion_type) for n in grids])
    exact = float(apparent(Exchange(*closure(np.array([1421.0]), *HAN_FIT)), np.array([16.4]), free_velocity=False)[0])
    sv = observed_orders(by_variance, grids[:3])
    out = {"c10_order_min": min(st["orders"]), "c10_order_max": max(st["orders"]),
           "c10_roundoff": float(np.abs(other - v).max() / abs(v[-1] - v[-2])),
           "c11_gap": abs(st["extrapolated"] - exact), "pe_fit_limit": st["extrapolated"],
           "pe_fit_finest": v[-1],
           "c12_variance_gap": abs(sv["extrapolated"] - HAN_FIT[2]), "c12_order": sv["orders"][0]}
    for Pe_m, tag in ((1421.0, "1421"), (68538.0, "68538")):
        for rec in (cfg.short_record, 2 * cfg.short_record):
            s = observed_orders(lambda n: by_variance(n, Pe_m, rec), grids[:3])
            out[f"record{2 if rec > cfg.short_record else 1}_{tag}"] = s["extrapolated"]
    out["_ladders"] = (grids, v, st["orders"], sv["values"])
    return out


def study_transverse(cfg, data):
    """The transverse coefficient beside Delgado's Eq. 45 (ratios for the check table) and the printed constant of Augier's Eq. 18."""
    q, pe = data["transverse"]
    r = pe / np.array([transverse_high_sc(v, cfg.Sc) for v in q])
    return {"pet_limit_printed": float(cfg.eq18_constant - 2.0), "_ratio": r}


def study_design(cfg, data=None):
    """What the difference does to a front and to a first-order reaction in a long bed."""
    w = lambda q, sc: float(np.sqrt(simple_rule(q) / delgado(q, sc)))   # noqa: E731
    Sc = cfg.design_Sc
    out = {f"width_{q:g}": w(q, Sc) for q in (70.0, 300.0, 1421.0, 1e4, 6e4)}
    pe = float(delgado(1421.0, Sc))

    def length(ratio, hi=4000.0):
        r = find_roots(lambda x: ratio(np.exp(x)) - 1.05, np.log(cfg.design_low), np.log(hi), n_scan=80)
        if len(r["roots"]) != 1:
            raise RuntimeError(f"{len(r['roots'])} lengths for a 5 % difference")
        return float(np.exp(r["roots"][0]))

    kt = cfg.k_tau
    out["length_closed"] = length(lambda L: danckwerts_outlet(kt, L, pe) / danckwerts_outlet(kt, L, 2.0))
    out["length_estimate"] = kt**2 * (1 / pe - 0.5) / np.log(1.05)
    ex = Exchange(*closure(np.array([1421.0]), *HAN_FIT))
    plain = Exchange(np.ones(1), np.zeros(1))
    g = lambda m, L: float(m.transfer(np.array([kt / L]), np.array([L]))[0, 0])   # noqa: E731
    out["length_exchange"] = length(lambda L: g(ex, L) / g(plain, L))
    return out


STUDIES = {"correlation": study_correlation, "simulation": study_simulation, "length": study_length,
           "criterion": study_criterion, "han": study_han, "front": study_front, "pymrm": study_pymrm, "transverse": study_transverse,
           "design": study_design, "jv": study_jv}


def run(cfg, only, data):
    """Run the named studies with one configuration and merge their numbers."""
    out = {}
    for name in only:
        out |= STUDIES[name](cfg, data)
    return out


def check_rows(data, B):
    """The page's value for every row of ``data/check_values.csv``.

    ``B`` holds the results of the studies. The rows of the length model are fits to the points of Delgado's
    Fig. 2, made here for the check only.
    """
    q, sim = data["sim"]
    qw, wall = data["wall"]
    qc, col = data["columns"]
    Sc, q7, pe7 = data["fig7"]
    r = {f"pe18_Sc700_Pem{v:.0f}": delgado(v, 700.0) for v in q}
    p_low = lambda sc: 0.48 / sc**0.15   # noqa: E731
    r |= {f"plateau_2p_over_1mp_Sc{sc}": 2 * p_low(sc) / (1 - p_low(sc)) for sc in (1, 57, 700, 1930)}
    r |= {"pe12_Pem70": simple_rule(q[0]), "p19_Sc700_Pem68538": p_delgado(q[-1], 700.0),
          "pe13_Gunn_Pem1421_Sc700_eps037": gunn(1421.0, 700.0, 0.37),
          "crit11_16.4_Pem70_eps037": length_criterion(16.4, q[0], 0.37),
          "crit11_16.4_Pem1421_eps037": length_criterion(16.4, 1421.0, 0.37),
          "crit11_length_Pem1421": 0.3 / length_criterion(1.0, 1421.0, 0.37)}
    r |= {f"cfd_over_pe18_Pem{v:.0f}": x for v, x in zip(q, sim / delgado(q, 700.0))}
    r |= {f"wall_over_pe18_Pem{v:.0f}": x for v, x in zip(qw, wall / delgado(qw, 700.0))}
    r |= {f"column_over_pe18_Pem{v:.0f}": x for v, x in zip(qc, col / delgado(qc, 700.0))}
    r |= {"fig7_points": len(q7), "fig7_within20_eq18": B["c1_count"],
          "fig7_within20_gunn_eps0375": B["c1_gunn_count"], "fig7_largest_dev_eq18": B["c1_largest_dev"],
          "jv_within20": B["c2_count"], "jv_mean_ratio": B["c2_mean_ratio"], "han_points": len(data["han_fig2"][0]),
          "long_beds_mean_pe": data["long_beds"].mean()}
    theta, beta = closure(np.array([1421.0]), 1.797, 0.271, 0.476)
    ex = Exchange(theta, beta)
    tag = "step_C1.797_n0.271_Pinf0.476_Pem1421_L16.4_T"
    r |= {tag + t: v for t, v in zip(("10", "16.4", "30"), step_euler(ex, 16.4, [10.0, 16.4, 30.0]))}
    var = transform_moments(ex, 16.4)[1]
    r |= {"beta_named": beta[0], "theta_named": theta[0], "pe_fit_named": apparent(ex, [16.4], free_velocity=False)[0],
          "variance_named": var, "pe_from_variance_named": 2 * 16.4 / var}
    (_, model, pred), (_, third, _), (_, one, _) = all_readings(CHECK_READINGS, data["han_fig2"], q)
    C, n, Pe_inf = model.parameters
    r |= {"fit_C": C, "fit_n": n, "fit_Pinf": Pe_inf, "fit_rms_ln": model.rms,
          "fit_rms_ln_n1": one.rms, "fit_rms_ln_n1over3": third.rms}
    for v, x, s in zip(q, pred, sim):
        r |= {f"pred16_Pem{v:.0f}": x, f"cfd_over_pred_Pem{v:.0f}": s / x}
    root = find_roots(lambda x: float(model.predict(np.exp(x), 1421.0)[0]) - 1.1 * Pe_inf,
                      np.log(20.0), np.log(2000.0), n_scan=20)["roots"]
    if len(root) != 1:
        raise RuntimeError(f"{len(root)} lengths within 10 % of the long-bed value")
    r["length_10pct_Pem1421"] = np.exp(root[0])
    qt = data["transverse"][0]
    r |= {f"pet_raw_over_eq45_Pem{v:.0f}": x for v, x in zip(qt, B["_ratio"])}
    r |= {"pet45_at_1600_below": transverse_high_sc(1600.0, 700.0, rising=True),
          "pet45_at_1600_above": transverse_high_sc(1600.0, 700.0, rising=False),
          "pet_a18_limit_c0.14": B["pet_limit_printed"],
          "pet_a18_Pem68538_c0.14": transverse_low_sc(qt[-1], 700.0, 0.14),
          "pet_b44_Pem68538_c14": transverse_low_sc(qt[-1], 700.0), "fig15_curve_max": data["curve_max"]}
    r |= {f"fig15_factor_{k}": v for k, v in data["factors"].items()}
    pe = delgado(1421.0, 700.0)
    r |= {"eq19_factor_printed_porosities": (0.33 / 0.37) ** 3, "length_5pct_outlet_ktau3": B["length_closed"],
          "length_5pct_outlet_ktau1": study_design(Config(k_tau=1.0, design_low=5.0))["length_closed"],
          "outlet_ktau3_L100_eq18": danckwerts_outlet(3.0, 100.0, pe),
          "outlet_ktau3_L100_rule2": danckwerts_outlet(3.0, 100.0, 2.0)}
    return r

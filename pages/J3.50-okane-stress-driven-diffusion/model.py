"""Diffusion with stress-driven transport in a spherical electrode particle (page J3.50).

The particle is solved with pymrm; the loss of active material and the growth of cracks are integrals of the
surface stress over the half cycle in which that stress is tensile. Constants are those of O'Kane et al.
(2022), article and supplement (ESI); the coupling is that of Ai et al. (2020), eqs. 11 and 12.

Units are SI (concentrations in mol/m3, stresses in Pa) except the charge, which is in A h. A flux is positive
when lithium leaves the particle.
"""

import warnings
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize_scalar

from pymrm import construct_div, construct_grad, newton
from pymrm.checks import check_jacobian

F, R, T_REF = 96485.0, 8.314, 298.15       # ESI Table S3; T_REF p. 7912
ONE_C = 5.0                                 # A, nominal capacity 5 A h (ESI Table S3)
AREA = 0.1027                               # m2, planar electrode area (ESI Table S2)
Q_START = 10.0                              # A h, throughput of the first complete cycle, start of the losses (CHOSEN)
I_CUT = 0.05                                # A, end of the constant-voltage tail (C/100)
C_MAX_POS = 63104.0                         # mol/m3, ESI Table S2
K_CR, B_CR, M_CR, L_CR0 = 3.9e-20, 1.12, 2.2, 2e-8  # ESI Tables S5, S4; crack length as in the parameter file


@dataclass(frozen=True)
class Electrode:
    """Constants of one electrode and of the material of its particles.

    Attributes
    ----------
    a, delta : float
        Surface area per volume (1/m) and thickness (m) of the electrode.
    D, E_D : float
        Diffusivity at 298.15 K (m2/s) and its activation energy (J/mol).
    Rp, eps : float
        Particle radius (m) and volume fraction of active material.
    c_full : float
        Lithium concentration of the fully charged cell (mol/m3).
    E, nu, Omega : float
        Young's modulus (Pa), Poisson's ratio, partial molar volume (m3/mol).
    sigma_c, beta, t0, m2 : float
        Critical stress (Pa), loss constant, its time (s) and the stress exponent (eq. 23).
    """

    a: float
    delta: float
    D: float
    E_D: float
    Rp: float
    eps: float
    c_full: float
    E: float
    nu: float
    Omega: float
    sigma_c: float
    beta: float = 1e-3
    t0: float = 3600.0
    m2: float = 2.0

    def theta(self, T):
        """Coupling constant 2 Omega^2 E / (9 R T (1 - nu)), m3/mol (Ai et al., below eq. 11)."""
        return self.Omega / (R * T) * 2 * self.Omega * self.E / (9 * (1 - self.nu))

    def diffusivity(self, T):
        """Arrhenius law, ESI eq. S1."""
        return self.D * np.exp(self.E_D / (R * T_REF) - self.E_D / (R * T))

    def stress_factor(self):
        """Hydrostatic surface stress per unit of (mean - surface) concentration, Pa m3/mol (eqs. 17, 18)."""
        return 2 * self.Omega * self.E / (9 * (1 - self.nu))

    def flux(self, current):
        """Flux at the particle surface (mol/m2/s) for a cell current (A), uniform over the electrode."""
        return current / (F * AREA * self.a * self.delta)

    def swing(self, charge):
        """Change of the mean concentration (mol/m3) for a charge (A h)."""
        return 3600 * charge / (F * AREA * self.delta * self.eps)


# ESI Tables S2 and S4
NEGATIVE = Electrode(a=3.84e5, delta=8.52e-5, D=3.3e-14, E_D=30300.0, Rp=5.86e-6, eps=0.75, c_full=29866.0,
                     E=1.5e10, nu=0.3, Omega=3.1e-6, sigma_c=6e7)
POSITIVE = Electrode(a=3.82e5, delta=7.56e-5, D=4e-15, E_D=25000.0, Rp=5.22e-6, eps=0.665, c_full=17038.0,
                     E=3.75e11, nu=0.2, Omega=1.25e-5, sigma_c=3.75e8)


@dataclass(frozen=True)
class Protocol:
    """One cycling protocol: rates in C and temperature (Table 1), capacity (A h) and hours per A h (Fig. S4)."""

    discharge: float
    charge: float
    T: float
    Q: float
    hours: float


PROTOCOLS = {
    "i": Protocol(1.0, 0.3, 298.15, 4.940, 0.469),
    "ii": Protocol(1.0, 1.2, 298.15, 4.940, 0.265),
    "iii": Protocol(0.5, 0.3, 298.15, 5.002, 0.568),
    "iv": Protocol(2.0, 0.3, 298.15, 4.813, 0.421),
    "v": Protocol(1.0, 0.3, 278.15, 4.798, 0.517),
    "vi": Protocol(1.0, 0.3, 318.15, 5.002, 0.456),
}


@dataclass(frozen=True)
class Segment:
    """A part of a half cycle: duration (s), flux at its start (mol/m2/s), decay constant of the flux (1/s)."""

    duration: float
    flux0: float
    decay: float = 0.0

    def flux(self, t):
        """Flux at time ``t`` after the start of the segment."""
        return self.flux0 * np.exp(-self.decay * t)


def thermodynamic_factor(c):
    """d ln(activity)/d ln(c) of the positive electrode from the open-circuit voltage, Chen et al. (2020) eq. 8."""
    x = np.asarray(c) / C_MAX_POS

    def dtanh(k, x0):
        return k * (1 - np.tanh(k * (x - x0)) ** 2)

    slope = (-0.8090 - 0.0428 * dtanh(18.5138, 0.5542) - 17.7326 * dtanh(15.7890, 0.3117)
             + 17.5842 * dtanh(15.9308, 0.3120))
    return -F / (R * T_REF) * x * slope


class _Law:
    """Flux potential W(c) with dW = g(c) dc, so that the flux is -D dW/dr. ``g`` is the diffusion factor."""

    def __init__(self, theta, kind):
        self.theta, self.kind = theta, kind
        if kind != "ideal":
            c = np.linspace(0.22, 0.92, 4001) * C_MAX_POS
            gamma = thermodynamic_factor(c)
            if gamma.min() <= 0:
                raise ValueError("the thermodynamic factor must be positive over the range of the spline")
            self._g = CubicSpline(c, gamma + theta * c if kind == "mobility" else 1 + theta * c / gamma)
            self._W = self._g.antiderivative()

    def g(self, c):
        """Diffusion factor."""
        return 1 + self.theta * c if self.kind == "ideal" else self._g(c)

    def W(self, c):
        """Flux potential."""
        return c + 0.5 * self.theta * c * c if self.kind == "ideal" else self._W(c)

    def surface(self, c_n, qh):
        """Surface value from W(c_s) = W(c_n) - q h."""
        if self.kind == "ideal":
            b = 1 + self.theta * c_n
            return c_n - 2 * qh / (b + np.sqrt(b * b - 2 * self.theta * qh))
        c = c_n
        for _ in range(20):
            step = (self._W(c) - self._W(c_n) + qh) / self._g(c)
            c = c - step
            if abs(step) < 1e-10 * c_n:
                return float(c)
        raise RuntimeError("surface value not converged")


@lru_cache(maxsize=None)
def grid(n, omit_flux=False):
    """Sphere of unit radius with ``n`` cells clustered at the surface, and its operators, assembled once.

    Returns the operator Div Grad, the source vector of a unit flux leaving through the surface, the cell
    weights of the mean and the half width of the last cell.
    """
    r_f = 1 - (1 - np.linspace(0, 1, n + 1)) ** 1.5
    r_c = 0.5 * (r_f[1:] + r_f[:-1])
    # dW/dr = 0 at r = 0 (symmetry); at r = 1 the operator carries no flux, the known flux q enters as a source
    no_flux = {"a": 1, "b": 0, "d": 0}
    grad, _ = construct_grad((n,), r_f, r_c, bc=(no_flux, no_flux))
    div = construct_div((n,), r_f, nu=2)      # nu = 2: sphere
    unit = np.zeros(n + 1)
    unit[-1] = 0.0 if omit_flux else 1.0
    return ScaledOperator(div @ grad), div @ unit, np.diff(r_f ** 3), 1 - r_c[-1]


class ScaledOperator:
    """Constant operator L (CSC) with the Jacobian a0 I - L diag(slope) built on its own sparsity pattern."""

    def __init__(self, L):
        L.sort_indices()
        self.L = L
        self.column = np.repeat(np.arange(L.shape[1]), np.diff(L.indptr))
        self.diagonal = np.flatnonzero(L.indices == self.column)
        if self.diagonal.size != L.shape[1]:
            raise ValueError("the operator must store its whole diagonal")

    def jacobian(self, a0, slope):
        """a0 I - L diag(slope)."""
        data = -self.L.data * slope[self.column]
        data[self.diagonal] += a0
        return sp.csc_array((data, self.L.indices, self.L.indptr), shape=self.L.shape)


@dataclass(frozen=True)
class Trace:
    """History of a half cycle: per segment the duration, the graded time variable and (mean - surface)."""

    parts: tuple
    mean_end: float

    def integral(self, factor, m):
        """Integral over time of the positive part of (factor * deficit) to the power ``m``."""
        total = 0.0
        for duration, s, deficit in self.parts:
            total += duration * np.trapezoid(np.maximum(factor * deficit, 0.0) ** m * 2 * s, s)
        return total

    def largest(self, factor):
        """Largest tensile stress."""
        return max(float(np.max(factor * d)) for _, _, d in self.parts)


def step_residual(u, rhs, a0, law, op, scale, frozen=False):
    """Residual and Jacobian of one implicit step, unknown u = c/scale: a0 u - L W(c)/scale - rhs.

    ``frozen`` is a defect: the Jacobian of Fick's law.
    """
    c = u * scale
    slope = np.ones_like(c) if frozen else law.g(c)
    return a0 * u - op.L @ law.W(c) / scale - rhs, op.jacobian(a0, slope)


@lru_cache(maxsize=None)
def solve_particle(D, Rp, theta, c0, segments, n=80, *, kind="ideal", surface="flux", omit_flux=False, tol=1e-9):
    """March one particle through a half cycle with BDF2, 2n steps per segment graded as the square of a uniform variable.

    Parameters
    ----------
    D, Rp, theta : float
        Diffusivity (m2/s), radius (m), coupling constant (m3/mol; 0 for Fick's law).
    c0 : float
        Uniform concentration at the start (mol/m3).
    segments : tuple of Segment
        Flux at the surface.
    n : int
        Number of cells.
    kind : {"ideal", "mobility", "chemical"}
        Diffusion factor 1 + theta c, Gamma + theta c or 1 + theta c/Gamma.
    surface : {"flux", "cell"}
        Surface value from the flux through the outer half cell, or (a defect) the last cell itself.
    omit_flux : bool
        Defect: no flux leaves the last cell.
    tol : float
        Step tolerance of ``newton`` for c/c0.

    Returns
    -------
    Trace
    """
    op, source, weights, h = grid(n, omit_flux)
    law, tau = _Law(theta, kind), Rp ** 2 / D
    u, parts = np.ones(n), []

    def deficit(u, q):
        c = u * c0
        return weights @ c - (c[-1] if surface == "cell" else law.surface(c[-1], q * h))

    for k_seg, seg in enumerate(segments):
        s = np.linspace(0, 1, 2 * n + 1)
        t = seg.duration / tau * s ** 2
        q = seg.flux(t * tau) * Rp / D                 # flux in units of concentration
        d = [0.0 if k_seg == 0 else deficit(u, q[0])]  # the particle starts uniform
        before, h_before = None, None
        for k in range(2 * n):
            dt = t[k + 1] - t[k]
            if before is None:
                a0, old = 1 / dt, u / dt
            else:
                r = dt / h_before
                a0 = (1 + 2 * r) / ((1 + r) * dt)
                old = (1 + r) / dt * u - r * r / ((1 + r) * dt) * before
            rhs = old - q[k + 1] * source / c0
            res = newton(lambda x: step_residual(x, rhs, a0, law, op, c0), u, tol=tol)
            if not res.success:
                raise RuntimeError(f"newton failed at step {k}: {res.message}")
            before, u, h_before = u, res.x, dt
            d.append(deficit(u, q[k + 1]))
        parts.append((seg.duration, s, np.array(d)))
    return Trace(tuple(parts), float(weights @ u * c0))


def richardson(fn, n=80):
    """Second-order extrapolation of ``fn`` from ``n`` and ``2n`` cells (with 2n and 4n steps)."""
    return (4 * np.asarray(fn(2 * n)) - np.asarray(fn(n))) / 3


# --- the two half cycles that strain a particle ------------------------------------------------------------

def discharge_segments(p, prot):
    """Discharge at constant current: lithium leaves the negative particles."""
    current = ONE_C * prot.discharge
    return (Segment(3600 * prot.Q / current, p.flux(current)),)


def charge_plan(prot, tail=True, hours_factor=1.0, cut_charge=False):
    """Charge at constant current, then an exponential fall of the current to 50 mA (CHOSEN shape).

    Returns ``(share, t_cc, t_tail, decay)``: share of the charge at constant current, the two durations (h) and
    the decay constant (1/h). The length follows from the hours per A h of throughput. With ``cut_charge`` the 50 mA
    at the end of the tail are counted in its charge, so that the cycle has exactly the length asked for.
    """
    current = ONE_C * prot.charge
    if not tail:
        return 1.0, prot.Q / current, 0.0, 0.0
    t_charge = hours_factor * prot.hours * 2 * prot.Q - prot.Q / (ONE_C * prot.discharge)
    log = np.log(current / I_CUT)
    # Q_cc/I + log (Q - Q_cc)/(I - I_cut) = t_charge, with the small I_cut of the tail neglected in its own charge
    q_cc = min((current * t_charge - prot.Q * log) / (1 - log), 0.9999 * prot.Q)
    if cut_charge:
        rate = log / (current - I_CUT)
        q_cc = min((t_charge - prot.Q * rate) / (1 / current - rate), 0.9999 * prot.Q)
    decay = (current - I_CUT) / (prot.Q - q_cc)
    return q_cc / prot.Q, q_cc / current, log / decay, decay


def charge_segments(p, prot, **kw):
    """Charge: lithium leaves the positive particles."""
    _, t_cc, t_tail, decay = charge_plan(prot, **kw)
    j = p.flux(ONE_C * prot.charge)
    first = Segment(3600 * t_cc, j)
    return (first,) if t_tail == 0 else (first, Segment(3600 * t_tail, j, decay / 3600))


def half_cycle(side, p, prot, n, *, theta=None, theta_T=None, theta_scale=1.0, D_scale=1.0, tail=True, hours_factor=1.0, cut_charge=False,
               c_ref=0.0, **kw):
    """Trace of the half cycle in which lithium leaves the particles of ``side`` ("neg" or "pos").

    ``theta_T`` (K), ``theta_scale`` and ``D_scale`` change the temperature in the coupling constant, the constant
    and the diffusivity: they are the defects of the break table. ``c_ref`` (mol/m3) is the stress-free reference
    concentration: the factor 1 + theta (c - c_ref) gives the same equation for c - c_ref.
    """
    th = theta_scale * (p.theta(theta_T or prot.T) if theta is None else theta)
    if side == "neg":
        segments, c0 = discharge_segments(p, prot), p.c_full
    else:
        segments = charge_segments(p, prot, tail=tail, hours_factor=hours_factor, cut_charge=cut_charge)
        c0 = p.c_full + p.swing(prot.Q)
    return solve_particle(D_scale * p.diffusivity(prot.T), p.Rp, th, c0 - c_ref, segments, n, **kw)


def loss_from_trace(trace, p, Q):
    """Loss constant K per A h of throughput: (1/eps) d eps per A h at the start of life (eq. 23)."""
    return p.beta / p.t0 * trace.integral(p.stress_factor(), p.m2) / p.sigma_c ** p.m2 / (2 * Q * p.eps)


def loss_constant(side, p=None, prot="i", n=80, extrapolate=True, **kw):
    """Loss constant K (1/(A h)) of one electrode under one protocol; eps^3 = eps0^3 (1 - 3 K (Q - Q0))."""
    p = p or {"neg": NEGATIVE, "pos": POSITIVE}[side]
    pr = PROTOCOLS[prot]

    def one(m):
        return loss_from_trace(half_cycle(side, p, pr, m, **kw), p, pr.Q)
    return float(richardson(one, n) if extrapolate else one(n))


def crack_constant(prot="i", n=80, **kw):
    """Relative growth of the crack length per A h of throughput, negative electrode (eqs. 19, 20)."""
    pr = PROTOCOLS[prot]

    def one(m):
        integral = half_cycle("neg", NEGATIVE, pr, m, **kw).integral(1.5 * NEGATIVE.stress_factor(), M_CR)
        return K_CR / 3600.0 * (B_CR * np.sqrt(np.pi * L_CR0)) ** M_CR * integral / (L_CR0 * 2 * pr.Q)
    return float(richardson(one, n))


def largest_stress(side, prot="i", n=80, **kw):
    """Largest hydrostatic surface stress (Pa) of the half cycle."""
    p = {"neg": NEGATIVE, "pos": POSITIVE}[side]
    return float(richardson(lambda m: half_cycle(side, p, PROTOCOLS[prot], m, **kw).largest(p.stress_factor()), n))


def fraction_left(K, throughput):
    """Active material left over its initial value after a throughput (A h) counted from the first cycle."""
    return np.cbrt(np.maximum(1 - 3 * K * np.asarray(throughput, dtype=float), 0.0))


# --- closed forms ------------------------------------------------------------------------------------------

def quasi_steady_loss(p, prot, side, coupled=True, one_end=False):
    """Closed form of K at constant current: parabolic profile, mean concentration linear in time.

    ``one_end`` is a defect: the concentration of the charged cell used for both ends.
    """
    pr = PROTOCOLS[prot]
    current = ONE_C * (pr.discharge if side == "neg" else pr.charge)
    end = p.c_full + (-1 if side == "neg" else 1) * p.swing(pr.Q)
    th = p.theta(pr.T) if coupled else 0.0
    stress = p.stress_factor() * p.flux(current) * p.Rp / (5 * p.diffusivity(pr.T))
    damp = (1 + th * p.c_full) * (1 + th * (p.c_full if one_end else end))
    return p.beta / p.t0 * (stress / p.sigma_c) ** 2 / damp * 3600 / current / (2 * p.eps)


def limit_stress(p, current, c, T=T_REF):
    """Surface stress for theta c >> 1: R T j Rp/(5 D Omega c), without modulus and Poisson's ratio."""
    return R * T * p.flux(current) * p.Rp / (5 * p.diffusivity(T) * p.Omega * c)


def series_deficit(tau, terms=400):
    """(mean - surface) D/(j Rp) of a sphere under constant flux, constant D (eigenfunction series)."""
    x = (np.arange(1, terms + 1) + 0.5) * np.pi
    x = x - 1 / x
    for _ in range(8):                          # tan x = x
        x = x - (np.sin(x) - x * np.cos(x)) / (x * np.sin(x))
    return 0.2 - 2 * np.sum(np.exp(-x ** 2 * tau) / x ** 2)


# --- readings from the figures ----------------------------------------------------------------------------

def fit_loss_constant(Q, eps, eps0):
    """Least squares of eps = e0 (1 - 3 K (Q - Q_START))^(1/3) in e0 and K."""
    Q, eps = np.asarray(Q, dtype=float), np.asarray(eps, dtype=float)
    fit = least_squares(lambda x: x[0] * np.cbrt(1 - 3e-6 * x[1] * (Q - Q_START)) - eps, [eps0, 1.0],
                        xtol=1e-14, ftol=1e-14, gtol=1e-14)
    if not fit.success:
        raise RuntimeError(fit.message)
    return 1e-6 * fit.x[1]


def read_constants(fig5, figS3):
    """Loss constants read from the DIGITISED Figs. 5c, 5d and S3 (per A h; S3 divided by its factor on beta)."""
    out = {}
    for panel, side, eps0 in (("5c", "neg", 0.75), ("5d", "pos", 0.665)):
        for prot in PROTOCOLS:
            d = fig5[(fig5.panel == panel) & (fig5.series == prot)]
            out[side, prot] = fit_loss_constant(d.throughput_Ah, d.value, eps0)
    for panel, side, eps0, names in (("S3b", "pos", 0.665, {"n1p1": 1, "n1p10": 10, "n1p20": 20}),
                                     ("S3a", "neg", 0.75, {"n1p1": 1, "n10p1": 10, "n20p1": 20})):
        for name, factor in names.items():
            d = figS3[(figS3.panel == panel) & (figS3.series == name)]
            j = np.abs(d.current_density_A_m2.to_numpy())
            out[side, name] = fit_loss_constant(np.abs(d.throughput_Ah), eps0 * j[0] / j, eps0) / factor
    return out


def fit_hours(Q, capacity, T, free_start=False, rate=1.0):
    """Hours per A h of throughput from a surface-SEI curve of Fig. S4: L dL/dt = c_sol D_sol V_SEI (eqs. 5, 7).

    One lithium per unit of SEI. The thickness at the first discharge is CHOSEN: 5 nm grown for 17.8 h at 25 C
    (rest, C/10 discharge and recharge); fitted are the hours per A h and an offset of the capacity axis.
    With ``free_start`` that thickness is fitted instead, and the curve passes through its first point.
    ``rate`` multiplies the growth rate; eq. 6 prints 0.5.
    Returns the hours per A h and the largest misfit (A h).
    """
    V, kappa_ref = 9.585e-5, rate * 2 * 2636.0 * 2.5e-22 * 9.585e-5 * 3600 * 1e18      # m3/mol; nm2/h
    kappa = kappa_ref * np.exp(37000.0 / R * (1 / T_REF - 1 / T))
    per_nm = 1e-9 * F * AREA * NEGATIVE.a * NEGATIVE.delta / V / 3600           # A h per nm of SEI
    Q, capacity = np.asarray(Q, dtype=float), np.asarray(capacity, dtype=float)
    start = np.sqrt(25.0 + kappa_ref * 17.8)

    def misfit(x):
        L1 = x[1] if free_start else start
        grown = per_nm * np.sqrt(L1 ** 2 + kappa * x[0] * (Q - (Q[0] if free_start else Q_START)))
        return ((capacity[0] + grown[0] if free_start else x[1]) - grown - capacity) * 1e3
    x0 = [0.5, start if free_start else capacity[0]]
    fit = least_squares(misfit, x0, xtol=1e-14, ftol=1e-14, gtol=1e-14)
    if not fit.success:
        raise RuntimeError(fit.message)
    return float(fit.x[0]), float(np.max(np.abs(fit.fun)) / 1e3)


def fit_crack_constant(figS2):
    """Relative crack growth per A h (1x cracking rate) from Fig. S2, least squares on ln(area), 10x, 30x and 50x.

    The initial area is 2 rho_cr l_cr w_cr = 1.908, two faces of cracks of 20 nm by 15 nm. With m_cr = 2.2 eq. 19 integrates to a = a0 (1 - 0.1 f s (Q - Q_START))^(-10), f the factor on the rate.
    """
    parts = []
    for name in ("10x", "30x", "50x"):
        d = figS2[figS2.series == name]
        d = d[d.throughput_Ah > 20]                             # the curves start after the first discharge
        parts.append((float(name[:-1]), d.throughput_Ah.to_numpy(), d.crack_area_ratio.to_numpy()))
    b, a0 = M_CR / 2 - 1, 2 * 3.18e15 * L_CR0 * 1.5e-8

    def misfit(x):
        return np.concatenate([np.log(a0) - np.log(1 - b * f * x[0] * 1e-6 * (Q - Q_START)) / b - np.log(y)
                               for f, Q, y in parts])
    fit = least_squares(misfit, [7.0], xtol=1e-14, ftol=1e-14, gtol=1e-14)
    if not fit.success:
        raise RuntimeError(fit.message)
    return float(1e-6 * fit.x[0])


# --- rivals without the coupling, refitted to Fig. 5d -------------------------------------------------------

def _spread(log_ratio):
    centred = np.asarray(log_ratio) - np.mean(log_ratio)
    return float(np.exp(centred.min())), float(np.exp(centred.max()))


def rival_level(read, side="pos", theta=0.0, n=40, **kw):
    """One common factor free (critical stress, beta or t0): smallest and largest predicted/read."""
    logs = [np.log(loss_constant(side, prot=k, theta=theta, n=n, **kw) / read[side, k]) for k in PROTOCOLS]
    return _spread(logs) + (float(np.exp(-np.mean(logs))),)


def rival_diffusivity(read, n=20, theta=0.0, **kw):
    """Diffusivity and its activation energy free, by default without coupling. Returns factor, activation energy, ratios."""
    def logs(x):
        p = replace(POSITIVE, D=POSITIVE.D * np.exp(x[0]), E_D=1e4 * x[1])
        return [np.log(loss_constant("pos", p, k, theta=theta, n=n, **kw) / read["pos", k]) for k in PROTOCOLS]
    fit = least_squares(logs, [5.3, 2.3] if theta == 0.0 else [0.0, 2.5], diff_step=1e-3)
    return float(np.exp(fit.x[0])), float(1e4 * fit.x[1]), np.exp(fit.fun)


def exponent_residuals(m2, read, side="pos", n=40, **kw):
    """Ratios predicted/read after one common factor, with the stress exponent ``m2``; and the critical stress (Pa)."""
    p = replace({"neg": NEGATIVE, "pos": POSITIVE}[side], m2=float(m2))
    e = np.array([np.log(loss_constant(side, p, k, n=n, **kw) / read[side, k]) for k in PROTOCOLS])
    return np.exp(e - e.mean()), float(p.sigma_c * np.exp(e.mean() / m2))


def rival_exponent(read, n=40, **kw):
    """Stress exponent and critical stress free, no coupling. Returns exponent, critical stress (Pa), ratios."""
    fit = least_squares(lambda x: np.log(exponent_residuals(x[0], read, n=n, theta=0.0, **kw)[0]), [1.9], diff_step=1e-4)
    if not fit.success:
        raise RuntimeError(fit.message)
    ratios, sigma_c = exponent_residuals(fit.x[0], read, n=n, theta=0.0, **kw)
    return float(fit.x[0]), sigma_c, ratios


# --- the quantities of data/check_values.csv ---------------------------------------------------------------

def scaled(p, **factors):
    """Electrode with constants multiplied: ``scaled(POSITIVE, E=10)``."""
    return replace(p, **{k: getattr(p, k) * v for k, v in factors.items()})


def _closed_rows():
    rows, T, Q = {}, T_REF, PROTOCOLS["i"].Q
    for side, p in (("neg", NEGATIVE), ("pos", POSITIVE)):
        for t in (278.15, 298.15, 318.15):
            rows[f"A_theta_{side}_{t:g}_m3_mol"] = p.theta(t)
    c1, c2 = POSITIVE.c_full, POSITIVE.c_full + POSITIVE.swing(Q)
    j = POSITIVE.flux(0.3 * ONE_C)
    rows.update({
        "A_thetac_neg_start": NEGATIVE.theta(T) * NEGATIVE.c_full,
        "A_thetac_neg_end": NEGATIVE.theta(T) * (NEGATIVE.c_full - NEGATIVE.swing(Q)),
        "A_thetac_pos_charged": POSITIVE.theta(T) * c1,
        "A_thetac_pos_discharged": POSITIVE.theta(T) * c2,
        "A_dc_swing_pos_mol_m3": POSITIVE.swing(Q),
        "A_volume_strain_pos": POSITIVE.Omega * POSITIVE.swing(Q),
        "A_j_neg_1C_mol_m2_s": NEGATIVE.flux(ONE_C),
        "A_j_pos_0p3C_mol_m2_s": j,
        "A_sigma_h_pos_printed_MPa": POSITIVE.stress_factor() * j * POSITIVE.Rp / (5 * POSITIVE.D) / 1e6,
        "A_sigma_h_pos_limit_c0_MPa": limit_stress(POSITIVE, 0.3 * ONE_C, c1) / 1e6,
        "A_Kpos_i_limit_per_Ah": (POSITIVE.beta / POSITIVE.t0 * limit_stress(POSITIVE, 0.3 * ONE_C, c1)
                                  * limit_stress(POSITIVE, 0.3 * ONE_C, c2) / POSITIVE.sigma_c ** 2
                                  * 3600 / (0.3 * ONE_C) / (2 * POSITIVE.eps)),
        "A_Kpos_i_quasi_per_Ah": quasi_steady_loss(POSITIVE, "i", "pos"),
        "A_Kneg_i_quasi_per_Ah": quasi_steady_loss(NEGATIVE, "i", "neg"),
        "G_factor_charged": float(thermodynamic_factor(c1)),
        "G_factor_discharged": float(thermodynamic_factor(c2)),
        "G_factor_mean": float(np.mean(thermodynamic_factor(np.linspace(c1, c2, 20001)))),
    })
    return rows


def _rate_rows(read):
    rows = {}
    for (side, name), k in read.items():
        tag = "" if name in PROTOCOLS else ("S3b_" if side == "pos" else "S3a_")
        rows[f"B_K{side}_{tag}{name}_per_Ah"] = k
    for name, pr in PROTOCOLS.items():
        rows[f"C_CC_share_{name}"] = charge_plan(pr)[0]
        for side, p in (("neg", NEGATIVE), ("pos", POSITIVE)):
            k = loss_constant(side, prot=name)
            rows[f"C_K{side}_{name}_per_Ah"] = k
            rows[f"C_ratio_{side}_{name}"] = k / read[side, name]
            rows[f"C_ratio_{side}_printed_{name}"] = loss_constant(side, prot=name, theta=0.0) / read[side, name]
            rows[f"C_quasi_over_solution_{side}_{name}"] = (quasi_steady_loss(p, name, side)
                                                           / loss_constant(side, prot=name, tail=False))
    for name in ("i", "v"):
        rows[f"C_s_crack_{name}_per_Ah"] = crack_constant(name)
    for name in ("i", "ii"):
        rows[f"C_ratio_pos_no_tail_{name}"] = loss_constant("pos", prot=name, tail=False) / read["pos", name]
    for x in (0.95, 1.05):
        rows[f"C_ratio_pos_ii_hours_x{x:g}"] = loss_constant("pos", prot="ii", hours_factor=x) / read["pos", "ii"]
    for name in ("v", "vi"):
        rows[f"C_ratio_pos_theta_298_{name}"] = (loss_constant("pos", prot=name, theta=POSITIVE.theta(T_REF))
                                                 / read["pos", name])
    k0 = loss_constant("pos", theta=0.0)
    cycle = 2 * PROTOCOLS["i"].Q
    rows.update({"C_sigma_h_pos_max_i_MPa": largest_stress("pos") / 1e6, "C_Kpos_printed_i_per_Ah": k0,
                 "C_first_cycle_loss_printed": float(1 - fraction_left(k0, cycle)),
                 "C_cycles_to_zero_printed": 1 / (3 * k0) / cycle})
    return rows


def with_volume_change(strain):
    """Positive electrode whose partial molar volume gives a volume change ``strain`` over the swing of (i)."""
    return replace(POSITIVE, Omega=strain / POSITIVE.swing(PROTOCOLS["i"].Q))


def largest_loss_volume(n=20):
    """Partial molar volume (m3/mol) of the largest loss of the positive electrode, bounded search after a scan."""
    def loss(omega_1e6):
        return loss_constant("pos", replace(POSITIVE, Omega=omega_1e6 * 1e-6), n=n)
    scan = np.geomspace(0.1, 12.5, 15)
    k = np.array([loss(o) for o in scan])
    if np.count_nonzero(np.diff(np.sign(np.diff(k)))) != 1:
        raise RuntimeError("the scan does not show one maximum")
    top = int(np.argmax(k))
    fit = minimize_scalar(lambda o: -loss(o), bounds=(scan[top - 1], scan[top + 1]), method="bounded",
                          options={"xatol": 1e-3})
    if not fit.success:
        raise RuntimeError(fit.message)
    return 1e-6 * float(fit.x)


def _change_rows(k_pos, k_neg):
    rows = {}

    def pos(**f):
        return loss_constant("pos", scaled(POSITIVE, **f)) / k_pos
    k0 = loss_constant("pos", theta=0.0)
    for x in (0.01, 0.1, 10.0):
        rows[f"D_Epos_x{x:g}"] = pos(E=x)
        rows[f"D_Epos_x{x:g}_printed"] = loss_constant("pos", scaled(POSITIVE, E=x), theta=0.0) / k0
    for x in (0.05, 0.1, 0.2, 0.5, 2.0):
        rows[f"D_Omegapos_x{x:g}"] = pos(Omega=x)
    for s in (0.04, 0.05, 0.06):
        p = with_volume_change(s)
        k = loss_constant("pos", p)
        rows[f"D_volume_strain_{s:g}"] = k / k_pos
        rows[f"D_volume_strain_{s:g}_E_x10"] = loss_constant("pos", scaled(p, E=10)) / k
        rows[f"D_volume_strain_{s:g}_E_half"] = loss_constant("pos", scaled(p, E=0.5)) / k
    best = largest_loss_volume()
    rows["D_Omegapos_at_maximum_1e6"] = best * 1e6
    rows["D_maximum_over_Omega"] = loss_constant("pos", replace(POSITIVE, Omega=best)) / k_pos
    rows["D_Dpos_x2"] = pos(D=2)
    for x in (2.0, 10.0):
        rows[f"D_Eneg_x{x:g}"] = loss_constant("neg", scaled(NEGATIVE, E=x)) / k_neg
    return rows


def _rival_rows(read, rates):
    rows = {}
    rows["E_free_sigma_c_min"], rows["E_free_sigma_c_max"], _ = rival_level(read)
    rows["E_theta_one_factor_min"], rows["E_theta_one_factor_max"] = _spread(
        [np.log(rates[f"C_ratio_pos_{k}"]) for k in PROTOCOLS])
    factor, activation, ratios = rival_diffusivity(read)
    rows.update({"E_free_D_and_ED_factor": factor, "E_free_D_and_ED_ED": activation,
                 "E_free_D_and_ED_max": float(ratios.max())})
    return rows


def _gamma_rows(k_pos):
    rows = {}
    for kind in ("mobility", "chemical"):
        k = loss_constant("pos", kind=kind)
        rows[f"G_K_{kind}_over_ideal"] = k / k_pos
        for x in (0.1, 10.0):
            rows[f"G_Epos_x{x:g}_{kind}"] = loss_constant("pos", scaled(POSITIVE, E=x), kind=kind) / k
        rows[f"G_Omegapos_x0.1_{kind}"] = loss_constant("pos", scaled(POSITIVE, Omega=0.1), kind=kind) / k
    return rows


def series_rows(**kw):
    """Deficit at the end of a 1C discharge with constant D: series and pymrm."""
    p, pr = NEGATIVE, PROTOCOLS["i"]
    unit = p.flux(ONE_C) * p.Rp / p.D
    d = richardson(lambda n: half_cycle("neg", p, pr, n, theta=0.0, **kw).parts[-1][2][-1])
    return {"V_deficit_series_1C_end": float(series_deficit(p.D * 3600 * pr.Q / ONE_C / p.Rp ** 2)),
            "V_deficit_FV_1C_end": float(d / unit)}


def check_rows(read, fig5):
    """Every quantity of ``data/check_values.csv``, computed with the functions of this module."""
    rows = {**_closed_rows(), **_rate_rows(read)}
    last = fig5[(fig5.panel == "5d") & (fig5.series == "i")].iloc[-1]
    k_pos, k_neg = rows["C_Kpos_i_per_Ah"], rows["C_Kneg_i_per_Ah"]
    rows["C_loss_1000_cycles_i"] = float(1 - fraction_left(k_pos, last.throughput_Ah - Q_START))
    rows["B_loss_1000_cycles_i"] = 1 - last.value / POSITIVE.eps
    rows.update(_change_rows(k_pos, k_neg))
    rows.update(_rival_rows(read, rows))
    rows.update(_gamma_rows(k_pos))
    rows.update(series_rows())
    return rows


# --- studies: the claims of the page as functions of a defect ------------------------------------------------

def study_figures(read, n=80, **kw):
    """Predicted over read loss constants for the six protocols and Fig. S3."""
    out, ratios = {}, {}
    for side, tag in (("pos", "c1"), ("neg", "c2")):
        k = {name: loss_constant(side, prot=name, n=n, **kw) for name in PROTOCOLS}
        r = ratios[side] = np.array([k[name] / read[side, name] for name in PROTOCOLS])
        out[f"{tag}_ratio_min"], out[f"{tag}_ratio_max"] = r.min(), r.max()
        out[f"{tag}_one_factor_min"], out[f"{tag}_one_factor_max"] = _spread(np.log(r))
        s3 = [k["i"] / v for (sd, name), v in read.items() if sd == side and name not in PROTOCOLS]
        tag3 = "c3_S3b" if side == "pos" else "c3_S3a"
        out[f"{tag3}_min"], out[f"{tag3}_max"] = min(s3), max(s3)
    out["c1_ratio_ii_refit"] = loss_constant("pos", prot="ii", n=n, **{"hours_factor": 0.2715 / 0.265, **kw}) / read["pos", "ii"]
    return out, ratios


def study_uncoupled(read, crack, n=80, **kw):
    """The same ratios with Fick's law, and what they mean for the positive electrode under protocol (i)."""
    out = {}
    for side, tag in (("pos", "c1"), ("neg", "c2")):
        r = [loss_constant(side, prot=name, n=n, theta=0.0, **kw) / read[side, name] for name in PROTOCOLS]
        out[f"{tag}_uncoupled_min"], out[f"{tag}_uncoupled_max"] = min(r), max(r)
    k, cycle = loss_constant("pos", n=n, theta=0.0, **kw), 2 * PROTOCOLS["i"].Q
    k5 = loss_constant("pos", with_volume_change(0.05), n=n, theta=0.0, **kw)
    out.update({"c5_first_cycle_pct": 100 * float(1 - fraction_left(k, cycle)), "c5_cycles_to_zero": 1 / (3 * k * cycle),
                "r5_cycles_5pct_volume": 1 / (3 * k5 * cycle),
                "c4_crack_uncoupled": crack_constant(n=n, theta=0.0, **kw) / crack,
                "r2_stress_uncoupled_MPa": largest_stress("pos", n=n, theta=0.0, **kw) / 1e6})
    return out


def study_level(fig5, crack, prot="i", n=80, **kw):
    """Loss in 1000 cycles of (i), computed and read; crack rate against Fig. S2; largest stress."""
    last = fig5[(fig5.panel == "5d") & (fig5.series == prot)].iloc[-1]
    k = loss_constant("pos", n=n, **kw)
    return {"c5_loss_computed_pct": 100 * float(1 - fraction_left(k, last.throughput_Ah - Q_START)),
            "c5_loss_read_pct": 100 * (1 - last.value / POSITIVE.eps),
            "c4_crack_ratio": crack_constant(n=n, **kw) / crack,
            "r2_stress_coupled_MPa": largest_stress("pos", n=n, **kw) / 1e6}


def study_sensitivity(n=80, **kw):
    """Loss relative to the printed constants when one constant changes, protocol (i)."""
    base = {"pos": loss_constant("pos", n=n, **kw), "neg": loss_constant("neg", n=n, **kw)}

    def rel(side, p):
        return loss_constant(side, p, n=n, **kw) / base[side]
    out = {"c6_E_x10": rel("pos", scaled(POSITIVE, E=10)), "r3_E_x0p1": rel("pos", scaled(POSITIVE, E=0.1)),
           "r3_E_x0p01": rel("pos", scaled(POSITIVE, E=0.01)), "c7_Eneg_x2": rel("neg", scaled(NEGATIVE, E=2)),
           "r3_Eneg_x10": rel("neg", scaled(NEGATIVE, E=10)), "c8_Omega_x0p1": rel("pos", scaled(POSITIVE, Omega=0.1)),
           "r3_Omega_x0p5": rel("pos", scaled(POSITIVE, Omega=0.5)), "r3_Omega_x2": rel("pos", scaled(POSITIVE, Omega=2)),
           "r3_D_x2": rel("pos", scaled(POSITIVE, D=2))}
    out["c6_E_x10_change_pct"] = 100 * (out["c6_E_x10"] - 1)
    for s in (4, 5, 6):
        p = with_volume_change(s / 100)
        out[f"r4_volume_{s}pct"] = rel("pos", p)
        out[f"r4_volume_{s}pct_E_x10"] = rel("pos", scaled(p, E=10)) / out[f"r4_volume_{s}pct"]
    return out


def study_ratio(T=T_REF, charge=PROTOCOLS["i"].Q):
    """The ratio theta c, the volume change and the diffusivity that the coupled equation works with."""
    c1, c2 = POSITIVE.c_full, POSITIVE.c_full + POSITIVE.swing(charge)
    tp, small, large = POSITIVE.theta(T), with_volume_change(0.04).theta(T), with_volume_change(0.06).theta(T)
    return {"theta_c_pos_charged": tp * c1, "theta_c_pos_discharged": tp * c2,
            "r3_rigid_pct": 100 * ((1 + 1 / (tp * c1)) * (1 + 1 / (tp * c2)) - 1),
            "r4_volume_printed_pct": 100 * POSITIVE.Omega * (c2 - c1),
            "theta_c_neg_charged": NEGATIVE.theta(T) * NEGATIVE.c_full,
            "r4_theta_c_4pct_low": small * c1, "r4_theta_c_6pct_high": large * c2,
            "r5_D_eff_low_1e13": POSITIVE.D * (1 + tp * c1) * 1e13, "r5_D_eff_high_1e13": POSITIVE.D * (1 + tp * c2) * 1e13}


def study_closed_form(n=80, one_end=False, coupled=True):
    """Closed form over the solution at constant current, twelve cases; the same for changed constants."""
    cases = [quasi_steady_loss(p, name, side, coupled=coupled, one_end=one_end)
             / loss_constant(side, prot=name, tail=False, n=n)
             for side, p in (("neg", NEGATIVE), ("pos", POSITIVE)) for name in PROTOCOLS]
    changed = [quasi_steady_loss(scaled(p, **f), "i", side, coupled=coupled, one_end=one_end)
               / loss_constant(side, scaled(p, **f), n=40, tail=False)
               for side, p in (("neg", NEGATIVE), ("pos", POSITIVE))
               for f in ({"E": 0.01}, {"E": 0.1}, {"E": 10}, {"Omega": 0.1}, {"Omega": 2}, {"D": 2})]
    return {"c9_closed_min": min(cases), "c9_closed_max": max(cases),
            "c9_changed_min": min(changed), "c9_changed_max": max(changed)}


def study_rivals(read, m2_negative=1.85, **kw):
    """Equations without the coupling, refitted to Fig. 5d, and the exponent in Fig. 5c."""
    factor, activation, r = rival_diffusivity(read, **kw)
    m2, sigma_c, q = rival_exponent(read, **kw)
    low, high, _ = rival_level(read, **kw)
    neg_low, neg_high, neg_factor = rival_level(read, "neg", **kw)
    neg = exponent_residuals(m2_negative, read, "neg", **kw)[0]
    return {"c10_D_ED_largest": float(max(r.max(), 1 / r.min())), "c10_D_factor": factor, "c10_ED_kJ": activation / 1e3,
            "c10_m2_largest": float(max(q.max(), 1 / q.min())), "c10_m2": m2, "c10_sigma_c_GPa": sigma_c / 1e9,
            "c10_sigma_c_factor": sigma_c / POSITIVE.sigma_c, "c10_level_min": low, "c10_level_max": high,
            "c10_neg_level_min": neg_low, "c10_neg_level_max": neg_high, "c10_neg_t0_h": 1 / neg_factor,
            "c10_neg_exponent_min": float(neg.min()), "c10_neg_exponent_max": float(neg.max())}


def study_gamma(kinds=("mobility", "chemical"), n=80):
    """Loss with the thermodynamic factor of the open-circuit voltage, two readings of the printed diffusivity."""
    out, ideal = {}, loss_constant("pos", n=n)
    for tag, kind in zip(("mobility", "chemical"), kinds):
        k = loss_constant("pos", kind=kind, n=n)
        out[f"c13_E_x10_{tag}"] = loss_constant("pos", scaled(POSITIVE, E=10), kind=kind, n=n) / k
        out[f"c13_E_x0p1_{tag}"] = loss_constant("pos", scaled(POSITIVE, E=0.1), kind=kind, n=n) / k
        out[f"c13_loss_{tag}"] = k / ideal
    c = np.linspace(POSITIVE.c_full, POSITIVE.c_full + POSITIVE.swing(PROTOCOLS["i"].Q), 4001)
    gamma = np.ones_like(c) if kinds[0] == "ideal" else thermodynamic_factor(c)
    tc = POSITIVE.theta(T_REF) * c

    def rule(f):
        return np.trapezoid(f ** 2 / (gamma + f * tc) ** 2, c)
    out.update({"c13_gamma_charged": gamma[0], "c13_gamma_discharged": gamma[-1], "c13_gamma_mean": gamma.mean(),
                "c13_ratio_charged": tc[0] / gamma[0], "c13_ratio_discharged": tc[-1] / gamma[-1],
                "c13_rule_E_x10": rule(10.0) / rule(1.0), "c13_rule_E_x0p1": rule(0.1) / rule(1.0)})
    return out


def study_both(n=40, kinds=("mobility", "chemical"), **kw):
    """Reported volume change and thermodynamic factor together, positive electrode, protocol (i).

    Returns the claims and the rows ``(kind, volume change, loss / printed case, E x 10, E x 2, largest ratio)``.
    """
    rows, printed = [], loss_constant("pos", n=n, **kw)
    for kind in kinds:
        for percent in (4, 5, 6):
            p = with_volume_change(percent / 100)
            k, ten, two = (loss_constant("pos", scaled(p, E=f), kind=kind, n=n, **kw) for f in (1.0, 10.0, 2.0))
            c = np.linspace(p.c_full, p.c_full + p.swing(PROTOCOLS["i"].Q), 4001)
            gamma = np.ones_like(c) if kind == "ideal" else thermodynamic_factor(c)
            rows.append((kind, percent, k / printed, ten / k, two / k, float(np.max(p.theta(T_REF) * c / gamma))))
    low, high = np.array([r[2] for r in rows[:3]]), np.array([r[2] for r in rows[3:]])
    ten = [r[3] for r in rows]
    return {"c18_both_E_x10_min": min(ten), "c18_both_E_x10_max": max(ten), "c18_both_ratio_max": max(r[5] for r in rows),
            "c18_both_loss_mobility_min": low.min(), "c18_both_loss_mobility_max": low.max(),
            "c18_both_loss_chemical_min": high.min(), "c18_both_loss_chemical_max": high.max(),
            "c18_both_readings_min": (high / low).min(), "c18_both_readings_max": (high / low).max()}, rows


def study_unprinted(read, n=40, t0_cycles=1.0, reference=0.5, **kw):
    """The level with other values of the two constants that the paper does not print.

    ``t0_cycles`` is the time constant in units of the duration of a cycle, ``reference`` the reference
    concentration in units of the concentration of the charged positive electrode (protocol (i)).
    """
    def ratios(side, **more):
        return [loss_constant(side, prot=name, n=n, **{**kw, **more}) / read[side, name] / (t0_cycles * 2 * pr.Q * pr.hours)
                for name, pr in PROTOCOLS.items()]
    coupled = ratios("pos") + ratios("neg")
    return {"c16_t0_cycle_min": min(coupled), "c16_t0_cycle_max": max(coupled), "c16_t0_cycle_uncoupled_min": min(ratios("pos", theta=0.0)),
            "c16_reference_half": loss_constant("pos", n=n, c_ref=reference * POSITIVE.c_full, **kw) / read["pos", "i"]}


def study_eq6(figS4, read, rate=0.5, n=40, **kw):
    """Hours per A h and level when the film grows at the rate of eq. 6 (half that of eq. 5), one lithium per unit of film."""
    factor = {}
    for name, pr in PROTOCOLS.items():
        d = figS4[(figS4.panel == name) & (figS4.series == "sei")]
        factor[name] = fit_hours(d.throughput_Ah, d.capacity_Ah.to_numpy(), pr.T, rate=rate)[0] / pr.hours
    level = [loss_constant("pos", prot=name, n=n, hours_factor=f, **kw) / read["pos", name]
             for name, f in factor.items() if name != "ii"]
    return {"c16_eq6_hours_min": min(factor.values()), "c16_eq6_hours_max": max(factor.values()),
            "c16_eq6_ratio_min": min(level), "c16_eq6_ratio_max": max(level),
            "c16_eq6_share_ii": charge_plan(PROTOCOLS["ii"], hours_factor=factor["ii"])[0]}


def study_tail(n=40, tail=True):
    """What neglecting the 50 mA in the charge of the tail does: largest effect on K (positive) and on the cycle, in %."""
    low, long = [], []
    for name, pr in PROTOCOLS.items():
        low.append(100 * (1 - loss_constant("pos", prot=name, n=n, tail=tail) / loss_constant("pos", prot=name, n=n, cut_charge=True)))
        _, t_cc, t_tail, _ = charge_plan(pr, tail=tail)
        long.append(100 * ((pr.Q / (ONE_C * pr.discharge) + t_cc + t_tail) / (2 * pr.Q * pr.hours) - 1))
    return {"c16_tail_K_low_pct": max(low), "c16_tail_cycle_long_pct": max(long)}


def study_common(read, n=40, thetas=(None, 0.0), **kw):
    """One common factor (beta or t0) for the twelve rates of both electrodes: with the coupling, then without."""
    out = {}
    for tag, theta in zip(("coupled", "uncoupled"), thetas):
        r = np.array([loss_constant(side, prot=name, n=n, theta=theta, **kw) / read[side, name] for side in ("pos", "neg") for name in PROTOCOLS])
        low, high = _spread(np.log(r))
        out[f"c17_common_{tag}_spread"] = high / low
        if tag == "coupled":
            out["c17_common_coupled_pct"] = 100 * max(high - 1, 1 - low)
    return out


def study_refit(read, theta=None, **kw):
    """Diffusivity and activation energy free in the coupled equation: what Fig. 5d returns for them."""
    factor, activation, _ = rival_diffusivity(read, theta=theta, **kw)
    return {"c10_coupled_D_factor": factor, "c10_coupled_ED_kJ": activation / 1e3}


def study_reasons(read, n=40, fast="ii", m2=2.0, **kw):
    """The authors' reasons for the small loss of the positive electrode: critical stress, charge current, modulus."""
    p = replace(POSITIVE, m2=m2)
    base = loss_constant("pos", p, n=n, **kw)
    return {"r3_sigma_c_negative": loss_constant("pos", replace(p, sigma_c=NEGATIVE.sigma_c), n=n, **kw) / base,
            "r3_E_sigma_x0p1": loss_constant("pos", scaled(p, E=0.1, sigma_c=0.1), n=n, **kw) / base,
            "r3_fast_charge_read": read["pos", fast] / read["pos", "i"],
            "r3_fast_charge": loss_constant("pos", p, fast, n=n, **kw) / base}


def study_reuse_gamma(kind="chemical", n=40):
    """Loss with the factor 1 + theta c/Gamma over that of :func:`loss_per_throughput`, positive electrode, constant current."""
    p, pr = POSITIVE, PROTOCOLS["i"]
    m = Material(E=p.E, nu=p.nu, Omega=p.Omega, D=p.D, Rp=p.Rp, eps=p.eps, sigma_c=p.sigma_c)
    ideal = loss_per_throughput(m, p.c_full + p.swing(pr.Q), p.c_full, 3600 * pr.Q / (ONE_C * pr.charge), pr.Q)
    return {"u6_gamma_over_function": loss_constant("pos", kind=kind, n=n, tail=False) / ideal}


def study_hours(figS4, swap=False):
    """Hours per A h from Fig. S4 by two recipes against the values of ``PROTOCOLS``; ``swap`` exchanges the recipes."""
    fits = {}
    for free in (False, True):
        for name, pr in PROTOCOLS.items():
            d = figS4[(figS4.panel == name) & (figS4.series == "sei")]
            fits[free, name] = fit_hours(d.throughput_Ah, d.capacity_Ah.to_numpy(), pr.T, free_start=free)
    first, second = swap, not swap
    gap = max(abs(fits[first, k][0] - PROTOCOLS[k].hours) for k in PROTOCOLS)
    return {"h_gap": gap, "h_ii_second": fits[second, "ii"][0], "h_ii_misfit_first": fits[first, "ii"][1],
            "h_ii_misfit_second": fits[second, "ii"][1]}, fits


def outside_reading(ratios, fig5):
    """Deviation of each of the twelve ratios from 1 in units of its reading error, one pixel over the whole loss."""
    out = []
    for panel, side, pixel in (("5d", "pos", 1.4e-5), ("5c", "neg", 1.4e-4)):
        for r, name in zip(ratios[side], PROTOCOLS):
            v = fig5[(fig5.panel == panel) & (fig5.series == name)].value
            out.append(abs(r - 1) / (pixel / (v.iloc[0] - v.iloc[-1])))
    return np.array(out)


def ladder(side, ns=(20, 40, 80, 160), **kw):
    """Loss constants of protocol (i) on a ladder of grids (cells and steps refined together)."""
    return [loss_constant(side, n=n, extrapolate=False, **kw) for n in ns]


def study_numerics(reference, surface="flux", omit_flux=False, frozen=False):
    """Observed orders by both definitions, gap to the independent route, balance, series and Jacobian."""
    out, orders, gaps = {}, [], []
    for side in ("neg", "pos"):
        k = np.array(ladder(side, surface=surface))
        d, e = np.diff(k), np.abs(k / reference[side] - 1)
        self_order, ref_order = np.log2(d[:-1] / d[1:]), np.log2(e[:-1] / e[1:])
        out[f"orders_{side}"] = (self_order, ref_order)
        orders += [*self_order, *ref_order]
        gaps.append(abs((4 * k[3] - k[2]) / 3 / reference[side] - 1))
    out.update({"c11_order_min": float(min(orders)), "c11_order_max": float(max(orders)), "c11_gap_scipy": float(max(gaps))})
    p, pr = NEGATIVE, PROTOCOLS["i"]
    end = half_cycle("neg", p, pr, 80, omit_flux=omit_flux).mean_end
    out["c12_balance"] = abs((p.c_full - end) * p.Rp / (3 * p.flux(ONE_C) * 3600 * pr.Q / ONE_C) - 1)
    v = series_rows(surface=surface)
    out["c14_series_gap"] = abs(v["V_deficit_FV_1C_end"] / v["V_deficit_series_1C_end"] - 1)
    out["c15_jacobian"] = jacobian_gap(frozen)
    return out


def jacobian_gap(frozen=False, n=40):
    """Largest relative mismatch of the exact Jacobian of a step with central differences."""
    op, source, _, _ = grid(n)
    law, scale = _Law(POSITIVE.theta(T_REF), "ideal"), POSITIVE.c_full
    u = 1 + 0.3 * np.sin(np.arange(n))
    return check_jacobian(lambda x: step_residual(x, source, 50.0, law, op, scale, frozen), u)["max_rel_error"]


# --- reuse: any particle ------------------------------------------------------------------------------------

# name: (unit, range of the two sources (Ai et al. Table III, O'Kane et al. Tables S1 to S4), hard limits)
RANGES = {
    "E": ("Pa", 1.5e10, 3.75e11, 1e8, 3e12),
    "nu": ("-", 0.2, 0.3, 0.0, 0.499),
    "Omega": ("m3/mol, absolute value", 7.28e-7, 1.25e-5, 1e-9, 1e-4),
    "D": ("m2/s", 4e-15, 3.9e-14, 1e-19, 1e-9),
    "Rp": ("m", 3e-6, 5.86e-6, 1e-9, 1e-3),
    "eps": ("-", 0.61, 0.75, 1e-3, 1.0),
    "sigma_c": ("Pa", 6e7, 3.75e8, 1e5, 1e13),
    "T": ("K", 278.15, 318.15, 200.0, 400.0),
    "c": ("mol/m3", 190.0, 52800.0, 1.0, 1.5e5),
}


def check_input(**values):
    """Raise for a value that no electrode particle has (a wrong unit), warn outside the range of the two sources."""
    for name, value in values.items():
        unit, low, high, hard_low, hard_high = RANGES[name]
        v = np.abs(np.atleast_1d(np.asarray(value, dtype=float))) if name == "Omega" else np.atleast_1d(value)
        if not (np.all(np.isfinite(v)) and np.all(v >= hard_low) and np.all(v <= hard_high)):
            raise ValueError(f"{name} = {value} is outside {hard_low:g} to {hard_high:g} {unit}: check the unit")
        if np.any(v < low * (1 - 1e-9)) or np.any(v > high * (1 + 1e-9)):
            warnings.warn(f"{name} = {value} is outside the range of the sources, {low:g} to {high:g} {unit}",
                          stacklevel=3)


@dataclass(frozen=True)
class Coupling:
    """Result of :func:`theta_c`: the ratio (divided by the thermodynamic factor) and the exponents of the loss."""

    ratio: np.ndarray
    exponent_E: np.ndarray
    exponent_Omega: np.ndarray
    counts: str


def theta_c(E, nu, Omega, c, T=T_REF, gamma=1.0):
    """Ratio of stress-driven to ordinary diffusion, and which constants then set the loss (stress exponent 2).

    Parameters
    ----------
    E, nu, Omega : float
        Young's modulus (Pa), Poisson's ratio, partial molar volume (m3/mol, either sign).
    c : array_like
        Lithium concentration at both ends of the half cycle (mol/m3).
    T : float
        Temperature (K).
    gamma : array_like
        Thermodynamic factor at the same concentrations; 1 is an ideal solution.

    Returns
    -------
    Coupling
    """
    check_input(E=E, nu=nu, Omega=Omega, c=c, T=T)
    gamma = np.asarray(gamma, dtype=float)
    if np.any(gamma <= 0):
        raise ValueError("the thermodynamic factor must be positive")
    y = 2 * Omega ** 2 * E / (9 * R * T * (1 - nu)) * np.atleast_1d(np.asarray(c, dtype=float)) / gamma
    if y.min() > 10:
        text = "partial molar volume and diffusivity; the modulus hardly"
    elif y.max() < 0.1:
        text = "modulus, partial molar volume and diffusivity; the coupling hardly"
    else:
        text = "all of them: modulus, partial molar volume, diffusivity and the coupling"
    return Coupling(y, 2 / (1 + y), 2 * (1 - y) / (1 + y), text)


@dataclass(frozen=True)
class Material:
    """A particle for :func:`loss_per_throughput`; units as in :class:`Electrode`, ``D`` at the temperature used."""

    E: float
    nu: float
    Omega: float
    D: float
    Rp: float
    eps: float
    sigma_c: float
    beta: float = 1e-3
    t0: float = 3600.0


def loss_per_throughput(m, c_start, c_end, duration, charge, T=T_REF, coupled=True, route="closed"):  # codehealth: allow params -- one half cycle
    """Relative loss of active material per A h of throughput, for one half cycle at constant current.

    Ideal solution: no thermodynamic factor.

    Parameters
    ----------
    m : Material
        Constants of the particle.
    c_start, c_end : float
        Mean concentration at the start and the end of the half cycle (mol/m3).
    duration : float
        Duration of the half cycle (s).
    charge : float
        Charge of the half cycle (A h); one cycle passes twice this charge.
    coupled : bool
        With or without stress-driven diffusion. Take False when ``D`` was fitted with Fick's law.
    route : {"closed", "pymrm"}
        Quasi-steady closed form, or the particle solved with 80 and 160 cells.

    Returns
    -------
    float
        K in 1/(A h); the loss per cycle is 2 K charge as long as it is small.

    Raises
    ------
    ValueError
        For a wrong unit, or when the surface is compressed in this half cycle, so that eq. 23 gives no loss.
    """
    check_input(E=m.E, nu=m.nu, Omega=m.Omega, D=m.D, Rp=m.Rp, eps=m.eps, sigma_c=m.sigma_c, T=T, c=[c_start, c_end])
    if not (duration > 0 and charge > 0 and m.beta > 0 and m.t0 > 0):
        raise ValueError("duration, charge, beta and t0 must be positive")
    if m.Omega * (c_start - c_end) <= 0:
        raise ValueError("the surface is compressed in this half cycle (or nothing moves): no loss here, take the other half cycle")
    stress_factor = 2 * m.Omega * m.E / (9 * (1 - m.nu))
    theta = 2 * m.Omega ** 2 * m.E / (9 * R * T * (1 - m.nu)) if coupled else 0.0
    flux = m.Rp * (c_start - c_end) / (3 * duration)
    fickian = flux * m.Rp / (5 * m.D)                          # mean minus surface without coupling
    damp = (1 + theta * c_start) * (1 + theta * c_end)
    if c_end - fickian / (1 + theta * c_end) <= 0:
        raise ValueError("the surface concentration would fall below zero: the particle cannot deliver this current")
    if route == "pymrm":
        integral = richardson(lambda n: solve_particle(m.D, m.Rp, theta, c_start, (Segment(duration, flux),), n)
                              .integral(stress_factor, 2.0))
    elif route == "closed":
        number = m.D * duration * (1 + theta * min(c_start, c_end)) / m.Rp ** 2
        if number < 1.2:
            warnings.warn(f"D t/Rp^2 = {number:.2g}: the start of the half cycle counts, use route='pymrm'", stacklevel=2)
        integral = (stress_factor * fickian) ** 2 * duration / damp
    else:
        raise ValueError("route must be 'closed' or 'pymrm'")
    return float(m.beta / m.t0 * integral / m.sigma_c ** 2 / (2 * charge * m.eps))


# the positive electrode of the cell of Ai et al. (2020), Table III (LiCoO2); its critical stress is not printed
# there: CHOSEN equal to that of O'Kane et al. for the positive electrode
COBALT = Material(E=3.75e11, nu=0.2, Omega=-7.28e-7, D=5.387e-15, Rp=3e-6, eps=0.62, sigma_c=3.75e8)
COBALT_C = (0.435 * 49943.0, 0.9651 * 49943.0)     # fully charged, fully discharged


def study_reuse(duration=3600.0, coupled=True, c=COBALT_C):
    """The reuse functions on the LiCoO2 particle of Ai et al., discharged in ``duration`` (s)."""
    def loss(m=COBALT, route="pymrm", on=coupled):
        return loss_per_throughput(m, *c, duration, 1.0, coupled=on, route=route)

    def exponent(name):
        up, down = (replace(COBALT, **{name: getattr(COBALT, name) * f}) for f in (1.02, 0.98))
        return np.log(loss(up) / loss(down)) / np.log(1.02 / 0.98)
    ratio = theta_c(COBALT.E, COBALT.nu, COBALT.Omega, c)
    mean = 1 + ratio.ratio.mean()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = {"u1_exponent_E": exponent("E"), "u2_coupled_over_fick": loss() / loss(on=False),
               "u2_converted_over_fick": loss(replace(COBALT, D=COBALT.D / mean)) / loss(on=False),
               "u3_closed_over_solution": loss(route="closed") / loss()}
    out.update({"u1_theta_c_low": float(ratio.ratio.min()), "u1_theta_c_high": float(ratio.ratio.max()),
                "u1_exponent_rule": float(ratio.exponent_E.mean())})
    p = POSITIVE
    middle = 1 + p.theta(T_REF) * (p.c_full + p.swing(PROTOCOLS["i"].Q) / 2)
    scale = 0.0 if not coupled else 1.0
    out["u2_nmc_converted_over_fick"] = (loss_constant("pos", n=40, D_scale=1 / middle, theta_scale=scale)
                                         / loss_constant("pos", n=40, theta=0.0))
    ten = scaled(p, Omega=(10 / (p.theta(T_REF) * p.c_full)) ** 0.5)          # theta c = 10 in the charged state
    base = loss_constant("pos", ten, n=40, theta_scale=scale)
    for tag, f in (("half", 0.5), ("twice", 2.0)):
        out[f"u5_{tag}_E_at_10"] = loss_constant("pos", scaled(ten, E=f), n=40, theta_scale=scale) / base
    return out


def study_ends(duration=3600.0):
    """Closed form over the solution for the LiCoO2 particle with one input at an end of the sources' range.

    Returns the rows ``(input, value, ratio, warned)``; the partial molar volume keeps its negative sign.
    """
    rows = []
    for name in ("E", "nu", "Omega", "D", "Rp", "T"):
        for value in RANGES[name][1:3]:
            m = COBALT if name == "T" else replace(COBALT, **{name: -value if name == "Omega" else value})
            kw = {"T": value} if name == "T" else {}
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                closed = loss_per_throughput(m, *COBALT_C, duration, 1.0, **kw)
            solved = loss_per_throughput(m, *COBALT_C, duration, 1.0, route="pymrm", **kw)
            rows.append((name, value, closed / solved, len(seen) > 0))
    return rows


def refusals(radius=3.0):
    """Inputs with a wrong unit or on the wrong side, and whether the reuse functions refuse them."""
    c = COBALT_C

    def loss(m=COBALT, ends=c, duration=3600.0, **kw):
        return loss_per_throughput(m, *ends, duration, 1.0, **kw)
    cases = {
        "modulus in GPa (375)": lambda: theta_c(375.0, 0.2, -7.28e-7, c),
        "partial molar volume in cm3/mol (-0.728)": lambda: theta_c(3.75e11, 0.2, -0.728, c),
        "temperature in degrees Celsius (25)": lambda: theta_c(3.75e11, 0.2, -7.28e-7, c, T=25.0),
        "concentration in mol/cm3 (0.022, 0.048)": lambda: theta_c(3.75e11, 0.2, -7.28e-7, (0.022, 0.048)),
        "negative thermodynamic factor": lambda: theta_c(3.75e11, 0.2, -7.28e-7, c, gamma=-1.0),
        f"radius {radius:g} (micrometre typed for metre)": lambda: loss(replace(COBALT, Rp=radius)),
        "fraction of active material 1.2": lambda: loss(replace(COBALT, eps=1.2)),
        "negative duration": lambda: loss(duration=-3600.0),
        "the half cycle in which the surface is compressed": lambda: loss(ends=c[::-1]),
        "discharge in 20 s, more than the particle can deliver":
            lambda: loss(replace(COBALT, Omega=7.28e-7), ends=c[::-1], duration=20.0, coupled=False),
    }
    out = {}
    for label, call in cases.items():
        try:
            call()
            out[label] = None
        except ValueError as err:
            out[label] = str(err)
    return out

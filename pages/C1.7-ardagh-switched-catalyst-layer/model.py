"""A catalyst whose binding energy is switched by a square wave (page C1.7).

The kinetics are those of Ardagh, Abdelrahman and Dauenhauer (2019): A + * = A*, A* = B*, B* = B + *,
with every rate constant a function of one number, the relative binding energy ``x`` of B* in eV.
Three routes give the cycle-averaged turnover frequency:

* ``periodic_mean``: fixed gas, exact periodic state from matrix exponentials (no time step);
* ``run_state`` and friends: the stirred reactor with its gas balance, stopped after a number of cycles;
* ``SwitchedLayer``: a porous layer fed by diffusion, one periodic space-time problem solved with pymrm.

``layer_quadrature`` is the closed first integral of the layer for a rate that depends on the gas
composition only; it shares no grid and no time step with ``SwitchedLayer``.
"""

import warnings
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from pymrm import NumJac, construct_div, construct_grad, newton
from pymrm.checks import find_roots

R_GAS = 8.314459848      # J/(mol K), SI p. S2
EV = 96.485e3            # J/mol per eV, SI p. S2
P_TOTAL = 100.0          # bar, feed pressure of A, SI p. S4
Y_OUT = 0.01             # mole fraction of B in the gas, the 1 % yield of the paper
SITES_PER_GRAM = 20e-6   # mol/g, SI p. S4
DENSITY = 3.578e6        # g/m3, SI p. S4 (3.578 g-cat/mL-cat)
N_SITES = SITES_PER_GRAM * DENSITY    # mol sites per m3 of catalyst
X_START = 0.02           # eV, static state from which a run starts (a reading)


# --------------------------------------------------------------------------- kinetics
@dataclass(frozen=True)
class Kinetics:
    """Energies and prefactors of the three surface steps.

    Parameters
    ----------
    alpha, e0 : float
        Slope (-) and offset (J/mol) of the activation energy of A* = B* (Eqs. 1 and 12).
    dh_ovr : float
        Enthalpy of A = B in the gas, J/mol.
    be_a0, be_b0 : float
        Binding energies of A* and B* at ``x = 0``, eV.
    slope_a : float
        Shift of the binding energy of A* per shift of that of B*.
    sign : float
        Sign of (BE_A - BE_B) in the surface enthalpy; ``-1`` is a competing reading.
    temp : float
        Temperature, K.
    """

    alpha: float = 0.8
    e0: float = 102e3
    dh_ovr: float = -20e3
    be_a0: float = 1.3
    be_b0: float = 1.0
    slope_a: float = 0.5
    sign: float = 1.0
    temp: float = 423.15

    def surface_enthalpy(self, x):
        """Enthalpy of A* = B*, J/mol."""
        return self.dh_ovr + self.sign * EV * (self.be_a0 + self.slope_a * x - self.be_b0 - x)

    def constants(self, x):
        """Rate constants at relative binding energy ``x`` (eV).

        Returns
        -------
        numpy.ndarray
            ``k1f`` (1/(bar s)), ``k1r``, ``k2f``, ``k2r``, ``k3f`` (1/s), ``k3r`` (1/(bar s)).
        """
        rt = R_GAS * self.temp
        dh = self.surface_enthalpy(x)
        k2f = 1e13 * np.exp(-(self.alpha * dh + self.e0) / rt)
        return np.array([1e6, 1e13 * np.exp(-EV * (self.be_a0 + self.slope_a * x) / rt),
                         k2f, k2f * np.exp(dh / rt),
                         1e13 * np.exp(-EV * (self.be_b0 + x) / rt), 1e6])


BASE = Kinetics()


def steady_rate(k, y=Y_OUT, p=P_TOTAL):
    """Steady turnover frequency (1/s) of the three-step cycle with constants ``k`` at mole fraction ``y`` of B.

    The pattern (King-Altman) form has one difference only, that of the two directions.
    """
    k1, m1, k2, m2, k3, m3 = k[0] * p * (1 - y), k[1], k[2], k[3], k[4], k[5] * p * y
    trees = ((k2 + m1) * k3 + m1 * m2 + k1 * (k3 + m2) + m2 * m3 + k1 * k2 + (m1 + k2) * m3)
    return (k1 * k2 * k3 - m1 * m2 * m3) / trees


def static_tof(kin, x, y=Y_OUT):
    """Turnover frequency of a catalyst with a constant binding energy."""
    return steady_rate(kin.constants(x), y)


def _top(log_rate, lo, hi):
    """Place of the one maximum of ``log_rate`` on ``[lo, hi]``: the root of its derivative (complex step)."""
    slope = lambda x: float(np.imag(log_rate(x + 1e-30j)) / 1e-30)
    roots = find_roots(slope, lo, hi, n_scan=200, xtol=1e-14)["roots"]
    if len(roots) != 1 or not (slope(lo) > 0 > slope(hi)):
        raise RuntimeError("not exactly one maximum inside the scan")
    return float(roots[0])


@lru_cache(maxsize=None)
def static_optimum(kin, y=Y_OUT):
    """Binding energy (eV) and turnover frequency (1/s) at the top of the volcano curve."""
    x = _top(lambda x: np.log(static_tof(kin, x, y)), -1.5, 1.5)
    return x, float(static_tof(kin, x, y))


@dataclass(frozen=True)
class Wave:
    """Square wave between a strong and a weak binding energy (eV), half a period each."""

    strong: float = 0.5
    weak: float = -0.1

    def constants(self, kin):
        """Rate constants of the strong and of the weak half period."""
        return kin.constants(self.strong), kin.constants(self.weak)

    def mean_constants(self, kin, of_energy=False):
        """Time-averaged rate constants (``of_energy``: those at the mean binding energy instead)."""
        if of_energy:
            return kin.constants(0.5 * (self.strong + self.weak))
        return 0.5 * sum(self.constants(kin))


def plateau(kin, wave, y=Y_OUT):
    """Turnover frequency for infinitely fast switching: the steady rate of the averaged constants."""
    return steady_rate(wave.mean_constants(kin), y)


@lru_cache(maxsize=None)
def best_wave(kin, amplitude, printed=True):
    """Wave of a given amplitude: the pair with the largest plateau (``printed``: the paper's pair at 0.6 eV)."""
    if printed and kin == BASE and abs(amplitude - 0.6) < 1e-12:
        return Wave()
    if amplitude == 0:
        x = static_optimum(kin)[0]
        return Wave(x, x)
    w = _top(lambda w: np.log(plateau(kin, Wave(w + amplitude, w))), -amplitude - 0.5, 0.5)
    return Wave(w + amplitude, w)


def equal_rate_wave(kin, amplitude, window=None, shift=0.0):
    """Wave of a given amplitude whose two ends lie at equal rate on straight lines through the sides of the volcano curve.

    Parameters
    ----------
    window : (float, float), optional
        Distances (eV) from the volcano top between which a line is fitted to log10 of the steady rate, on each
        side. By default the exact straight sides are used: log10 of ``k2f`` (strong end) and of ``k3f`` (weak end).
    shift : float
        Moves both ends, eV.
    """
    if window is None:
        x = np.array([0.0, 1.0])
        rising, falling = (np.polyfit(x, np.log10([kin.constants(z)[j] for z in x]), 1) for j in (2, 4))
    else:
        top, away = static_optimum(kin)[0], np.linspace(*window, 31)
        rising, falling = (np.polyfit(x, np.log10([static_tof(kin, z) for z in x]), 1)
                           for x in (top - away, top + away))
    weak = (falling[1] - rising[1] - rising[0] * amplitude) / (rising[0] - falling[0]) + shift
    return Wave(float(weak + amplitude), float(weak))


# --------------------------------------------------------------------------- well mixed, exact periodic state
def _half(k, t, y, p=P_TOTAL):
    """Linear surface balance of one half period: ``A``, ``b``, ``P = int exp(A s) ds`` and the steady state."""
    k1, m1, k2, m2, k3, m3 = k[0] * p * (1 - y), k[1], k[2], k[3], k[4], k[5] * p * y
    a = np.array([[-k1 - m1 - k2, m2 - k1], [k2 - m3, -m2 - k3 - m3]])
    b = np.array([k1, m3])
    lam, v = np.linalg.eig(a)
    if np.any(np.imag(lam)):
        raise RuntimeError("complex eigenvalues")
    lam, v = np.real(lam), np.real(v)
    vi = np.linalg.inv(v)
    big = (v * (np.expm1(lam * t) / lam)) @ vi
    return a, b, big, np.linalg.solve(a, -b), (v * np.expm1(lam * t)) @ vi


def periodic_state(kin, wave, f, y=Y_OUT):
    """Exact periodic state of the surface at fixed gas.

    Each half period is linear in the two coverages, so it is a matrix exponential; the periodic start
    state follows from one 2 x 2 solve, written without a difference of two nearly equal matrices.

    Returns
    -------
    dict
        ``mean`` (cycle-averaged turnover frequency, 1/s), ``start`` and ``middle`` (coverages of A* and B*
        at the start of the strong and of the weak half).
    """
    t = 0.5 / f
    ks, kw = wave.constants(kin)
    a1, b1, p1, s1, e1 = _half(ks, t, y)
    a2, b2, p2, s2, e2 = _half(kw, t, y)
    u0 = np.linalg.solve(e1 + e2 + e2 @ e1, -(p1 @ b1 + p2 @ b2 + e2 @ (p1 @ b1)))
    u1 = u0 + p1 @ (a1 @ u0 + b1)
    total = 0.0
    for k, s, big, u in ((ks, s1, p1, u0), (kw, s2, p2, u1)):
        integral = s * t + big @ (u - s)
        total += k[4] * integral[1] - k[5] * P_TOTAL * y * (t - integral.sum())
    return {"mean": float(total * f), "start": u0, "middle": u1}


def periodic_mean(kin, wave, f, y=Y_OUT):
    """Cycle-averaged turnover frequency (1/s) at frequency ``f`` (Hz)."""
    return periodic_state(kin, wave, f, y)["mean"]


def turnover_ceiling(kin, wave, f, weak_term=True):
    """Largest turnovers per site per cycle that the balance of B* over each half period allows."""
    ks, kw = wave.constants(kin)
    return 1.0 + (kw[2] / (2 * f) if weak_term else 0.0) + ks[4] / (2 * f)


# --------------------------------------------------------------------------- stirred reactor, stopped run
def sites_pressure(kin, n_sites=N_SITES):
    """Pressure (bar) of the gas that holds one molecule per site in the reactor volume."""
    return n_sites * R_GAS * kin.temp * 1e-5


def surface_rate(k, y, th):
    """Rate of B* = B + * (1/s) with vacancies eliminated (adsorption much faster than the other steps)."""
    return (1 - y) * k[4] * th - y * k[1] * (1 - th)


def _reactor(k, d, g):
    """Right-hand side and Jacobian of (y, theta_B) in the stirred reactor; ``g`` = sites per gas molecule."""
    def fun(t, u):
        r3 = surface_rate(k, *u)
        return [-d * u[0] + g * r3, k[2] * (1 - u[1]) - k[3] * u[1] - r3]

    def jac(t, u):
        ry, rt = -k[4] * u[1] - k[1] * (1 - u[1]), (1 - u[0]) * k[4] + u[0] * k[1]
        return [[-d + g * ry, g * rt], [-ry, -k[2] - k[3] - rt]]
    return fun, jac


def reactor_start(kin, d, x0=X_START):
    """Settled state (y, theta_B) of the unswitched catalyst at flow ``d`` (1/s, flow over volume)."""
    k, g = kin.constants(x0), sites_pressure(kin) / P_TOTAL
    th = lambda y: (k[2] + y * k[1]) / (k[2] + k[3] + (1 - y) * k[4] + y * k[1])
    y = brentq(lambda y: d * y - g * surface_rate(k, y, th(y)), 0.0, 1.0, xtol=1e-16, rtol=1e-14)
    return np.array([y, th(y)])


# codehealth: allow params -- kinetics, wave and the settings of one run
def cycles_to_yield(kin, wave, f, tof, x0=X_START, y=Y_OUT, rtol=1e-9, flow_tof=None):
    """Number of cycles after which a run whose reported rate is ``tof`` reaches the yield ``y``.

    The reported turnover frequency is (B leaving)/(sites), so ``tof`` and ``y`` fix the flow. The run
    starts from the static state at ``x0`` with that flow and uses the averaged constants, which holds
    when a cycle is much shorter than the run. With ``flow_tof`` the flow is the one that belongs to that
    rate instead, and the run is followed until its reported rate is ``tof`` (a competing reading).

    Returns
    -------
    dict
        ``cycles``, ``time`` (s) and ``drift``, the relative change of the reported rate per cycle there.
    """
    g = sites_pressure(kin) / P_TOTAL
    d = (tof if flow_tof is None else flow_tof) * g / y
    y = tof * g / d
    fun, jac = _reactor(wave.mean_constants(kin), d, g)
    u0 = reactor_start(kin, d, x0)
    if u0[0] >= y:
        raise ValueError("the rate asked for is not above that of the start state")
    hit = lambda t, u: u[0] / y - 1.0
    hit.terminal, hit.direction = True, 1.0
    s = solve_ivp(fun, (0.0, 1e9), u0, method="Radau", jac=jac, rtol=rtol, atol=rtol * 1e-4, events=hit)
    if s.status != 1:
        raise RuntimeError("the run never reaches the yield")
    t = float(s.t_events[0][0])
    return {"cycles": t * f, "time": t, "drift": float(fun(t, s.y_events[0][0])[0] / y / f)}


# codehealth: allow params -- kinetics, wave and the settings of one run
def stopped_run(kin, wave, f, cycles, x0=X_START, y=Y_OUT, rtol=1e-9):
    """Reported turnover frequency (1/s) of a run stopped after ``cycles`` at the yield ``y``.

    The flow is the unknown: it is set so that the outlet holds ``y`` at the end.
    """
    g, km, time = sites_pressure(kin) / P_TOTAL, wave.mean_constants(kin), cycles / f
    lo, hi = static_tof(kin, x0, y), plateau(kin, wave, y)

    def miss(ln_tof):
        d = np.exp(ln_tof) * g / y
        fun, jac = _reactor(km, d, g)
        s = solve_ivp(fun, (0.0, time), reactor_start(kin, d, x0), method="Radau", jac=jac, rtol=rtol,
                      atol=rtol * 1e-4)
        if s.status != 0:
            raise RuntimeError("the stopped run failed")
        return s.y[0, -1] / y - 1.0
    a, b = np.log(0.9 * lo), np.log(1.1 * hi)
    return float(np.exp(brentq(miss, a, b, xtol=1e-9)))


# codehealth: allow params -- kinetics, the printed table and the two limits of the selection
def implied_runs(kin, waves, log_f, table, start, x0=None, fixed_flow=False, on_rate=False, rise=4.5e-4, top=0.95):
    """Number of cycles after which a run gives each printed entry that lies part-way between start and level rate.

    An entry counts when it is printed at 1e5 Hz or faster, lies at least ``rise`` above ``start`` (the printed
    rate of the unswitched catalyst) and has covered at most ``top`` of the way to the largest entry of its
    column between 1e3 and 1e7 Hz. The part of the way, ``phi``, is then looked up in the computed run.

    Parameters
    ----------
    waves : sequence of Wave
        One per column of ``table``.
    log_f, table : array_like
        Logarithm of the frequency (Hz) per row; printed turnover frequencies.
    x0 : float, optional
        Binding energy of the start state (default: the volcano top).
    fixed_flow : bool
        Competing reading: the flow that belongs to the level rate, kept during the run.
    on_rate : bool
        Look up the printed rate itself instead of the part of the way. An entry at or above the computed level
        rate is never reached: its ``cycles`` and ``time`` are infinite.

    Returns
    -------
    list of dict
        ``column``, ``log_f``, ``printed``, ``phi`` and the entries of :func:`cycles_to_yield`.
    """
    log_f, table = np.asarray(log_f, float), np.asarray(table, float)
    x0 = static_optimum(kin)[0] if x0 is None else x0
    low, band, out = static_tof(kin, x0), (log_f >= 3) & (log_f <= 7), []
    for i in np.flatnonzero(log_f >= 5):
        for j, wave in enumerate(waves):
            phi = (table[i, j] - start) / (table[band, j].max() - start)
            if table[i, j] - start < rise or phi > top:
                continue
            level = plateau(kin, wave)
            if fixed_flow:            # the start state at that flow holds less B and reports a little more
                g = sites_pressure(kin) / P_TOTAL
                low = reactor_start(kin, level * g / Y_OUT, x0)[0] / Y_OUT * level
            asked = table[i, j] if on_rate else low + phi * (level - low)
            run = {"cycles": np.inf, "time": np.inf, "drift": np.nan}
            if asked < level:
                run = cycles_to_yield(kin, wave, 10.0**log_f[i], asked, x0, flow_tof=level if fixed_flow else None)
            out.append({"column": j, "log_f": float(log_f[i]), "printed": float(table[i, j]), "phi": phi, **run})
    return out


# codehealth: allow params -- kinetics, wave, frequency and two numerical settings
def reactor_cycle(kin, wave, f, n_cycles=40, rtol=1e-8):
    """Range of the reported rate (1/s) and of the coverage of B* over the last of ``n_cycles`` cycles.

    The stirred reactor has the flow that gives ``Y_OUT`` at the exact periodic mean rate.
    """
    g = sites_pressure(kin) / P_TOTAL
    d = periodic_mean(kin, wave, f) * g / Y_OUT
    halves = [_reactor(k, d, g) for k in wave.constants(kin)]
    u = reactor_start(kin, d)
    for c in range(n_cycles):
        last = [u[:, None]]
        for fun, jac in halves:
            s = solve_ivp(fun, (0.0, 0.5 / f), u, method="Radau", jac=jac, rtol=rtol, atol=rtol * 1e-4)
            if s.status != 0:
                raise RuntimeError("the reactor cycle failed")
            u = s.y[:, -1]
            last.append(s.y)
    y, th = np.concatenate(last, axis=1)
    return {"rate": (float(y.min() * d / g), float(y.max() * d / g)), "theta_B": (float(th.min()), float(th.max()))}


# --------------------------------------------------------------------------- layer: groups and first integral
@dataclass(frozen=True)
class LayerData:
    """Porous layer around the switched surface.

    Parameters
    ----------
    depth : float
        Distance from the outer face to the sealed centre, m.
    de : float
        Effective diffusivity of the pair A, B in the layer, m2/s.
    porosity : float
        Pore volume over layer volume.
    n_sites : float
        Sites per volume of layer, mol/m3.
    temp, pressure : float
        K and bar; they set the gas concentration.
    """

    depth: float = 0.5e-3
    de: float = 3e-8
    porosity: float = 0.4
    n_sites: float = N_SITES
    temp: float = 423.15
    pressure: float = P_TOTAL

    @property
    def gas(self):
        """Gas concentration, mol/m3."""
        return self.pressure * 1e5 / (R_GAS * self.temp)

    @property
    def tau_supply(self):
        """Time (s) in which diffusion can supply one molecule per site."""
        return self.n_sites * self.depth**2 / (self.de * self.gas)

    @property
    def sigma(self):
        """Sites per gas molecule in the pores."""
        return self.n_sites / (self.porosity * self.gas)


def averaged_rate_form(k):
    """``(p, q, s, t)`` of the steady rate ``(p - q y)/(s - t y)`` for constants ``k`` and fast adsorption."""
    p = k[4] * k[2]
    return p, p + k[1] * k[3], k[2] + k[3] + k[4], k[4] - k[1]


_GX, _GW = np.polynomial.legendre.leggauss(48)
_GX, _GW = 0.5 * (_GX + 1), 0.5 * _GW


def layer_quadrature(slope, y_e, tau, y_b=Y_OUT):
    """Depth-averaged rate of a slab whose local rate is ``slope(y) (y_e - y)``, from its first integral.

    With the centre value ``yc``, ``delta = y_e - yc`` and ``y_e - y = delta cosh(w)`` the two integrals of
    ``y'' = -tau r(y)`` are smooth, and the only unknown is the value ``W`` of ``w`` at the outer face.

    Returns
    -------
    tuple
        Turnover frequency (1/s) and mole fraction of B at the centre.
    """
    def mean_slope(w, delta):       # 2 int_0^w slope cosh sinh dw / sinh(w)^2
        ww = np.multiply.outer(w, _GX)
        g = slope(y_e - delta * np.cosh(ww))
        return 2 * (g * np.cosh(ww) * np.sinh(ww)) @ _GW * w / np.sinh(w)**2

    def depth(w_out):
        delta = (y_e - y_b) / np.cosh(w_out)
        edges = np.linspace(0, w_out, 5)
        return sum((b - a) * float(_GW @ (1 / np.sqrt(tau * mean_slope(a + (b - a) * _GX, delta))))
                   for a, b in zip(edges[:-1], edges[1:]))
    hi = 1e-3
    while depth(hi) < 1:
        hi *= 2
        if hi > 300:
            raise RuntimeError("no outer value: the layer is too thick for this form")
    w = brentq(lambda w: depth(w) - 1, 1e-9, hi, xtol=1e-14, rtol=1e-14)
    delta = (y_e - y_b) / np.cosh(w)
    flux = np.sqrt(tau * mean_slope(np.array([w]), delta)[0]) * delta * np.sinh(w)
    return float(flux / tau), float(y_e - delta)


# codehealth: allow params -- kinetics, wave, layer and the gas at its face
def layer_fast(kin, wave, layer, y_b=Y_OUT, k=None):
    """Turnover frequency and centre mole fraction of a slab for infinitely fast switching (``k``: other constants)."""
    p, q, s, t = averaged_rate_form(wave.mean_constants(kin) if k is None else k)
    return layer_quadrature(lambda y: q / (s - t * y), p / q, layer.tau_supply, y_b)


# codehealth: allow params -- kinetics, wave, layer, frequency and the gas at its face
def layer_frozen(kin, wave, layer, f, y_b=Y_OUT, n=40):
    """Estimate at finite ``f``: the periodic mean rate at frozen gas, put in a steady layer."""
    rate = lambda y: periodic_mean(kin, wave, f, y)
    y_e = brentq(rate, 0.5, 1.0, xtol=1e-15, rtol=1e-14)
    poly = np.polynomial.Chebyshev.interpolate(lambda yy: [rate(y) / (y_e - y) for y in np.atleast_1d(yy)], n,
                                               domain=[y_b, y_e])
    return layer_quadrature(poly, y_e, layer.tau_supply, y_b)[0]


# --------------------------------------------------------------------------- layer: pymrm
def radau_mesh(rates, half, n_el):
    """Periodic Radau IIA collocation over two half periods.

    Parameters
    ----------
    rates : sequence of float
        Fastest surface rate (1/s) in each half; the first element is 0.3 over it.
    half : float
        Half a period, s.
    n_el : int
        Elements per half period, growing geometrically.

    Returns
    -------
    tuple
        Node times, quadrature weights (sum 1), number of nodes per half, periodic derivative matrix (1/s).
    """
    s6 = np.sqrt(6.0)
    c = np.array([(4 - s6) / 10, (4 + s6) / 10, 1.0])
    nodes = np.r_[0.0, c]
    # derivative of the Lagrange polynomials through (0, c1, c2, c3) at c1, c2, c3; weights integrate exactly
    vander = np.vander(nodes, 4, increasing=True)
    deriv = np.column_stack([np.zeros(3), np.ones(3), 2 * c, 3 * c**2]) @ np.linalg.inv(vander)
    weights = np.linalg.solve(np.vander(c, 3, increasing=True).T, [1, 1 / 2, 1 / 3])
    steps = []
    for rate in rates:
        first = min(0.3 / rate, half / n_el)
        total = lambda ln_g: first * np.sum(np.exp(ln_g * np.arange(n_el))) - half
        ln_g = 0.0 if total(0.0) >= -1e-12 * half else brentq(total, 0.0, 10.0, xtol=1e-14)
        h = first * np.exp(ln_g * np.arange(n_el))
        steps.append(h * half / h.sum())
    h = np.concatenate(steps)
    start = np.r_[0.0, np.cumsum(h)[:-1]]
    nt = 3 * len(h)
    d_t = np.zeros((nt, nt))                         # small: each element sees itself and the last node before it
    for e, he in enumerate(h):
        d_t[3 * e:3 * e + 3, [(3 * e - 1) % nt, 3 * e, 3 * e + 1, 3 * e + 2]] = deriv / he
    d_t = sparse.csc_array(d_t)
    return (start[:, None] + h[:, None] * c).ravel(), np.outer(h, weights).ravel() / (2 * half), 3 * n_el, d_t


class SwitchedLayer:
    """Slab or sphere of switched catalyst, periodic in time, solved as one Newton problem with pymrm.

    The unknown ``c[nt, nx, 2]`` holds the mole fraction of B in the pores and the coverage of B*:

        (1/sigma) dy/dt = (1/tau_s) div grad y + r3,     dth/dt = k2f (1 - th) - k2r th - r3,

    with ``r3 = (1 - y) k3f th - y k1r (1 - th)``, depth scaled to one, no flux at the centre and
    ``y = y_b`` at the outer face.

    Parameters
    ----------
    kin, wave, layer : Kinetics, Wave, LayerData
    f : float
        Frequency, Hz.
    nx, n_el : int
        Cells over the depth and time elements per half period.
    nu : int
        0 for a slab, 2 for a sphere (``layer.depth`` is then the radius).
    sigma_factor : float
        Multiplies the sites per gas molecule in the pores, all else equal.
    outer_gradient : float
        1; the value 0.5 takes the gradient at the outer face over a full cell (a defect for the checks).
    """

    # codehealth: allow params -- the physics objects, the grid and two defects for the checks
    def __init__(self, kin, wave, layer, f, nx=40, n_el=12, nu=0, y_b=Y_OUT, sigma_factor=1.0, outer_gradient=1.0):
        self.f, self.y_b, self.nu = f, y_b, nu
        ks, kw = wave.constants(kin)
        self.t, self.w_t, half, d_t = radau_mesh([k[2] + k[3] + k[4] for k in (ks, kw)], 0.5 / f, n_el)
        nt = len(self.t)
        self.shape = (nt, nx, 2)
        u = np.linspace(0, 1, nx + 1)
        self.x_f = np.tanh(2 * u) / np.tanh(2)                     # cells refined to the outer face
        self.x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        self.w_x = np.diff(self.x_f**(nu + 1))                     # exact volume fractions
        k = np.where(np.arange(nt)[:, None] < half, ks, kw)        # constants per time node
        self.k1r, self.k2f, self.k2r, self.k3f = (k[:, i, None] for i in (1, 2, 3, 4))
        bc = ({"a": 1.0, "b": 0.0, "d": 0.0},                      # centre: dy/dx = 0 (no flux)
              {"a": np.array([[[0.0, 1.0]]]),                      # outer face: y = y_b for the gas,
               "b": np.array([[[1.0, 0.0]]]),                      # no flux for the coverage (it does not move)
               "d": np.array([[[y_b, 0.0]]])})
        grad, grad_bc = construct_grad(self.shape, self.x_f, self.x_c, bc, axis=1)
        div = construct_div(self.shape, self.x_f, nu=nu, axis=1)   # nu: 0 slab, 2 sphere
        face = np.zeros((nt, nx + 1, 2))
        face[:, :, 0] = 1.0 / layer.tau_supply                     # only the gas diffuses
        face[:, -1, 0] *= outer_gradient
        flux = sparse.diags_array(face.ravel(), format="csc")
        store = np.array([1.0 / (layer.sigma * sigma_factor), 1.0])
        d_time = sparse.kron(sparse.kron(d_t, sparse.eye_array(nx, format="csc"), format="csc"),
                             sparse.diags_array(store, format="csc"), format="csc")
        self.linear = d_time - div @ (flux @ grad)
        self.constant = -(div @ (flux @ grad_bc)).toarray().ravel()
        self.numjac = NumJac(self.shape)                           # couples y and theta_B within a cell

    def sources(self, c):
        """Production of gaseous B and of B* (1/s) in every cell and time node."""
        y, th = c[..., 0], c[..., 1]
        r3 = (1 - y) * self.k3f * th - y * self.k1r * (1 - th)
        return np.stack([r3, self.k2f * (1 - th) - self.k2r * th - r3], axis=-1)

    def residual(self, c):
        """Residual and Jacobian for :func:`pymrm.newton`."""
        s, js = self.numjac(self.sources, c)
        return self.linear @ c.ravel() + self.constant - s.ravel(), self.linear - js

    def solve(self, guess=0.5, bounds=(-0.1, 1.1)):
        """Solve for the periodic state; raises when Newton does not converge.

        Returns
        -------
        float
            Turnover frequency (1/s), the mean of ``r3`` over the cycle and the layer volume.
        """
        res = newton(self.residual, np.full(self.shape, guess), bounds=bounds)
        if not res.success:
            raise RuntimeError(f"Newton failed: {res.message}")
        self.c = res.x.reshape(self.shape)
        self.rate = float(self.w_t @ self.sources(self.c)[..., 0] @ self.w_x)
        return self.rate


# codehealth: allow params -- kinetics, wave, layer, frequency and the grid
def layer_rate(kin, wave, layer, f, nx=40, **options):
    """Turnover frequency (1/s) of :class:`SwitchedLayer`, Richardson-extrapolated from ``nx`` and ``nx/2`` cells."""
    coarse, fine = (SwitchedLayer(kin, wave, layer, f, nx=n, **options).solve() for n in (nx // 2, nx))
    return fine + (fine - coarse) / 3


# codehealth: allow params -- kinetics, wave, layer, frequency and the grid
def layer_frozen_grid(kin, wave, layer, f, nx=40, y_b=Y_OUT, n=40):
    """The estimate of :func:`layer_frozen` on the cells of :class:`SwitchedLayer` (steady slab, pymrm)."""
    rate = lambda y: periodic_mean(kin, wave, f, y)
    poly = np.polynomial.Chebyshev.interpolate(lambda yy: [rate(y) for y in np.atleast_1d(yy)], n, domain=[0.0, 1.0])
    slope = poly.deriv()
    u = np.linspace(0, 1, nx + 1)
    x_f = np.tanh(2 * u) / np.tanh(2)
    bc = ({"a": 1.0, "b": 0.0, "d": 0.0}, {"a": 0.0, "b": 1.0, "d": y_b})    # centre: no flux; outer face: y = y_b
    grad, grad_bc = construct_grad((nx, 1), x_f, None, bc, axis=0)
    div = construct_div((nx, 1), x_f, nu=0, axis=0)
    lap, con = div @ grad / layer.tau_supply, (div @ grad_bc).toarray().ravel() / layer.tau_supply

    def residual(y):
        v = y.ravel()
        return -(lap @ v + con) - poly(v), -lap - sparse.diags_array(slope(v), format="csc")
    res = newton(residual, np.full((nx, 1), 0.5), bounds=(0.0, 1.0))
    if not res.success:
        raise RuntimeError(f"Newton failed: {res.message}")
    return float(poly(res.x.ravel()) @ np.diff(x_f))


# --------------------------------------------------------------------------- how much of the rate a layer keeps
NINE_CASES = tuple((alpha, amplitude) for alpha in (0.4, 0.8, 1.0) for amplitude in (0.3, 0.6, 1.0))


def part_kept(kin, wave, phi, y_b=Y_OUT):
    """Part of the well-mixed rate that a slab keeps under fast switching.

    ``phi`` is the turnovers that each site makes in the well-mixed case while diffusion supplies one molecule
    per site: (well-mixed rate) x (sites per volume) x depth^2 / (diffusivity x gas concentration).
    """
    mixed = plateau(kin, wave, y_b)
    p, q, s, t = averaged_rate_form(wave.mean_constants(kin))
    return layer_quadrature(lambda y: q / (s - t * y), p / q, phi / mixed, y_b)[0] / mixed


def part_kept_observed(kin, wave, phi_observed, y_b=Y_OUT):
    """The same part, looked up with the group that holds the OBSERVED rate (the Weisz-Prater form)."""
    miss = lambda ln_phi: np.exp(ln_phi) * part_kept(kin, wave, np.exp(ln_phi), y_b) / phi_observed - 1
    top = 2 * phi_observed + 1.2 * phi_observed**2 / (1 - y_b)
    return part_kept(kin, wave, np.exp(brentq(miss, np.log(phi_observed), np.log(top), xtol=1e-12)), y_b)


def _need_positive(**values):
    for name, v in values.items():
        if not (np.isfinite(v) and v > 0):
            raise ValueError(f"{name} must be a positive number")


# codehealth: allow params -- the measured quantities of one layer, each with its own unit
def supply_check(rate, n_sites, depth, de, temp, pressure, observed=False, frequency=None, porosity=0.4, face=Y_OUT):
    """Does diffusion keep up with a switched catalyst in a slab? An estimate from a cycle-averaged rate.

    It holds for fast switching, a wave with the best end points for its amplitude, little product at the open
    face, and A and B adsorbing equally fast.

    Parameters
    ----------
    rate : float
        Cycle-averaged turnover frequency, 1/s: that of the well-mixed case, or with ``observed=True`` the one
        measured on the layer.
    n_sites, depth, de, temp, pressure : float
        Sites per layer volume (mol/m3), depth from open face to sealed centre (m), effective diffusivity (m2/s),
        temperature (K) and total pressure (bar).
    frequency, porosity : float
        With a frequency (Hz) the gas in the pores is checked too: it must hold much more than half a period uses.
    face : float
        Mole fraction of the product at the open face, used in the estimate; a warning above 0.05.

    Returns
    -------
    dict
        ``group``; ``kept_fast``, smallest and largest part kept over the nine cases for fast switching; and
        ``kept_ceiling``, the part for a rate that does not feel the gas composition. With slower switching the
        part lies between the smallest and the ceiling (tested at 0.6 and 1.0 eV, 1 to 1000 Hz).
    """
    _need_positive(rate=rate, n_sites=n_sites, depth=depth, de=de, temp=temp, pressure=pressure,
                   frequency=1.0 if frequency is None else frequency)
    if not 0 < porosity < 1:
        raise ValueError("porosity must lie between 0 and 1")
    if not 0 <= face < 0.9:
        raise ValueError("face must lie between 0 and 0.9")
    if face > 0.05:
        warnings.warn(f"product fraction {face:g} at the face: the part kept was tested at 0.01 only", stacklevel=2)
    layer = LayerData(depth, de, porosity, n_sites, temp, pressure)
    group = rate * layer.tau_supply
    if group > (50.0 if observed else 5000.0):
        raise ValueError(f"group {group:.3g}: almost the whole layer is without reactant, no estimate is made")
    if not 0.05 <= group <= (17.0 if observed else 140.0):
        warnings.warn(f"group {group:.3g} is outside the tested range", stacklevel=2)
    if abs(temp - 423.15) > 50:
        warnings.warn("the part kept was tested from 100 to 200 C only", stacklevel=2)
    look = part_kept_observed if observed else part_kept
    kept = [look(Kinetics(alpha=a), best_wave(Kinetics(alpha=a), u), group, face) for a, u in NINE_CASES]
    ceiling = min(1.0, 2 / group if observed else np.sqrt(2 / group))
    if frequency is not None:
        used = layer.sigma * rate * (1.0 if observed else min(kept)) / (2 * frequency)
        if used > 0.03:
            warnings.warn(f"half a period uses {used:.2g} of the gas in the pores: the estimate is too high",
                          stacklevel=2)
    return {"group": group, "kept_fast": (min(kept), max(kept)), "kept_ceiling": ceiling}


# --------------------------------------------------------------------------- rows of data/check_values.csv
def check_rows(log_f, table):
    """Values for the rows of ``data/check_values.csv``, named as there.

    ``log_f`` and ``table`` are the rows and the amplitude columns 0.1 to 1.0 eV of Table S1. Runs start at
    ``X_START``; the ``plateau_alpha1_*`` rows use end points rounded to 0.01 eV.
    """
    log_f, table = np.asarray(log_f, float), np.asarray(table, float)
    kin, wave, kin1 = BASE, Wave(), Kinetics(alpha=1.0)
    layer, thin = LayerData(), LayerData(depth=25e-6)
    amps = [round(0.1 * j, 1) for j in range(1, 11)]
    waves = [best_wave(kin, a) for a in amps]
    top = waves[-1]
    c = {"dHsr_base_kJmol": kin.surface_enthalpy(0) / 1e3, "site_density_mol_m3": N_SITES,
         "gas_concentration_mol_m3": layer.gas, "sigma_100bar": layer.sigma,
         "tau_supply_L0.5mm_s": layer.tau_supply, "tau_supply_L25um_s": thin.tau_supply,
         "bend_frequency_L0.5mm_Hz": 2 / layer.tau_supply, "bend_frequency_L25um_Hz": 2 / thin.tau_supply}
    for name, k in zip(("strong", "weak"), wave.constants(kin)):
        for j, s in ((1, "kdesA"), (2, "k2f"), (3, "k2r"), (4, "kdesB")):
            c[f"{s}_{name}_0.6eV"] = k[j]
    x_opt, rate_opt = static_optimum(kin)
    level, mean_k = plateau(kin, wave), wave.mean_constants(kin)
    c.update({"static_optimum_x_eV": x_opt, "static_optimum_tof": rate_opt, "plateau_0.6eV": level,
              "gain_mixed_0.6eV": level / rate_opt, "theta_B_plateau_0.6eV": _half(mean_k, 1.0, Y_OUT)[3][1],
              "weak_end_1.0eV": top.weak, "plateau_1.0eV": plateau(kin, top),
              "weak_end_1.5eV_alpha1": best_wave(kin1, 1.5).weak})
    for e in (-4, -2, -1, 0, 1, 2, 3, 7, 11):
        c[f"tof_0.6eV_1e{e}Hz"] = periodic_mean(kin, wave, 10.0**e)
    for strong, weak in ((0.5, -0.1), (0.75, -0.25), (1.08, -0.42)):
        c[f"plateau_alpha1_{strong - weak:.1f}eV"] = plateau(kin1, Wave(strong, weak))
    f = 10.0**log_f
    exact = np.array([[periodic_mean(kin, w, fi) for w in waves] for fi in f])
    dev = exact / table - 1
    ok, band = abs(dev) <= 0.1, (log_f >= 3) & (log_f <= 5)
    c.update({"table_pass10_1e3_to_1e5_of30": ok[band].sum(), "table_pass10_1e-4_to_1e5_of100": ok[log_f <= 5].sum(),
              "table_pass10_1e6_to_1e10_periodic_of50": ok[log_f >= 6].sum(),
              "table_offset_min_1e3_to_1e5": dev[band].min()})
    mid = (log_f >= 0) & (log_f <= 2)
    c["max_turnovers_per_cycle_exact_1_to_100Hz"] = (exact[mid] / f[mid, None]).max()
    c["max_turnovers_per_cycle_printed_1_to_100Hz"] = (table[mid] / f[mid, None]).max()
    high = log_f >= 6
    runs = np.array([[stopped_run(kin, w, fi, 2e5) for w in waves] for fi in f[high]])
    c["table_pass10_1e6_to_1e10_run2e5_of50"] = (abs(runs / table[high] - 1) <= 0.1).sum()
    c["run2e5_0.6eV_1e7Hz"], c["run2e5_0.9eV_1e8Hz"] = runs[1, 5], runs[2, 8]
    part = [r for r in implied_runs(kin, waves, log_f, table, 0.2609, X_START) if r["phi"] > 0.05]
    for r in part:
        c[f"implied_cycles_{amps[r['column']]}eV_1e{int(r['log_f'])}Hz"] = r["cycles"]
    c["implied_cycles_median"], c["implied_cycles_count"] = np.median([r["cycles"] for r in part]), len(part)
    fast, centre = layer_fast(kin, wave, layer)
    static = layer_fast(kin, wave, layer, k=kin.constants(x_opt))[0]
    c.update({"layer_L0.5mm_0.6eV_fast": fast, "layer_centre_yB_fast": centre, "layer_L0.5mm_static_optimum": static,
              "gain_layer_0.6eV_fast": fast / static, "layer_L25um_0.6eV_fast": layer_fast(kin, wave, thin)[0],
              "layer_L0.5mm_1.0eV_fast": layer_fast(kin, top, layer)[0],
              "layer_L25um_1.0eV_fast": layer_fast(kin, top, thin)[0],
              "depth_mm_90pct_of_plateau_0.6eV": 1e3 * depth_kept(kin, wave, layer, 0.9),
              "layer_0.6eV_fast_De_x3": layer_fast(kin, wave, LayerData(de=9e-8))[0],
              "layer_0.6eV_fast_De_div3": layer_fast(kin, wave, LayerData(de=1e-8))[0],
              "layer_0.6eV_fast_sites_div10": layer_fast(kin, wave, LayerData(n_sites=N_SITES / 10))[0]})
    for fi in (1, 10, 100):
        c[f"layer_L0.5mm_0.6eV_{fi}Hz"] = layer_rate(kin, wave, layer, fi)
    a, b = (layer_rate(kin, top, layer, fi) for fi in (30, 100))
    c.update({"layer_L0.5mm_1.0eV_30Hz": a, "layer_L0.5mm_1.0eV_100Hz": b,
              "order_in_f_1.0eV_30_to_100Hz": np.log(b / a) / np.log(100 / 30),
              "sqrt_rule_1.0eV_30Hz": np.sqrt(60 / layer.tau_supply)})
    frozen = layer_frozen_grid(kin, wave, layer, 10)
    c["full_over_frozen_10Hz_100bar"] = SwitchedLayer(kin, wave, layer, 10).solve() / frozen
    c["full_over_frozen_10Hz_sigma6.3"] = SwitchedLayer(kin, wave, layer, 10, sigma_factor=100).solve() / frozen
    return c


# codehealth: allow params -- kinetics, wave, layer and the part asked for
def depth_kept(kin, wave, layer, part, y_b=Y_OUT):
    """Depth (m) at which a slab keeps ``part`` of the well-mixed rate under fast switching."""
    phi = brentq(lambda p: part_kept(kin, wave, p, y_b) - part, 1e-3, 1e3, xtol=1e-14, rtol=1e-13)
    return layer.depth * np.sqrt(phi / (plateau(kin, wave, y_b) * layer.tau_supply))

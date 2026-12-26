"""Three-way catalytic converter with an oxygen store, after Kumar et al. (2012).

The seven balances of the paper (Eqs. 1 to 18 and Table 3) are written once, in
:func:`local_rates`. Three routes use them: pymrm marches one mixed cell, cells in
series or the channel for many cases at once (:class:`Converter`); SciPy integrates
one cell or a few cells (:func:`cells_by_radau`); the light-off curves follow the
steady state along the conversion (:class:`LightOff`).

Fields, in this order on the last axis: X_A and X_O (mole fractions of the reductant
and of the oxidant in the gas), w_A and w_O (the same, averaged over the washcoat),
theta (share of the ceria that is oxidised), T_f and T_s (gas and wall temperature, K).
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from types import SimpleNamespace
import warnings

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize_scalar
from scipy.signal import lfilter

from pymrm import ConvFluxTVD, NumJac, clip_approach, construct_div, minmod, newton, upwind
from pymrm.checks import find_roots

R_GAS = 8.314                 # J/mol/K
P_ATM = 101325.0              # Pa, "assumed constant as one atm" (p. 375)
XA, XO, WA, WO, TH, TF, TS = range(7)
SCALE = np.array([1e-2, 1e-2, 1e-2, 1e-2, 1.0, 1e3, 1e3])


@dataclass(frozen=True)
class Constants:
    """The printed constants (Tables 2 to 5) and what a variant changes.

    ``f1``, ``f2``, ``f3`` multiply the three rates, ``capacity`` the oxygen store at
    unchanged rates, ``resist`` the diffusion resistance of the washcoat (0 removes
    it), ``thiele`` the second term of Eq. 13 (0 leaves the asymptotic value).
    """

    a: float = 10e-9          # m, pore radius
    R_om: float = 181e-6      # m, hydraulic radius of a channel
    d_c: float = 30e-6        # m, thickness of the washcoat
    d_s: float = 63.5e-6 / 2  # m, half thickness of the wall
    k_f: float = 0.0386       # W/m/K
    cp_f: float = 1068.0      # J/kg/K
    cp_w: float = 1000.0      # J/kg/K
    rho_w: float = 2000.0     # kg/m3
    eps_w: float = 0.41
    tau: float = 8.0
    sh: float = 3.2
    nu: float = 3.2
    sh_i: float = 2.65
    lam: float = 0.58
    A1: float = 1.5e20        # mol K/m3/s
    E1: float = 105e3         # J/mol (Table 4 prints kJ/mol K)
    A2: float = 4.95e10       # 1/s
    E2: float = 80e3
    A3: float = 3.0e7         # 1/s
    E3: float = 75e3
    Aa: float = 65.5
    Ea: float = -7.99e3
    tosc: float = 200.0       # mol O2 per m3 of washcoat, fresh catalyst
    a_c: float = 1.0          # activity: 1 fresh, 0.4 aged
    H1: float = 283e3         # J/mol
    H2: float = 100e3
    H3: float = 183e3
    M_A: float = 28.0         # g/mol
    M_O: float = 32.0
    L: float = 3.09 * 0.0254  # m, length of the brick
    M_gas: float = 0.028      # kg/mol, not printed: from the 142 degC of p. 384
    per_o2: float = 2.0       # the 2 of Eq. 8
    f1: float = 1.0
    f2: float = 1.0
    f3: float = 1.0
    capacity: float = 1.0
    resist: float = 1.0
    thiele: float = 1.0
    thermal: float = 1.0      # 0 holds both temperatures

    def __post_init__(self):
        """Refuse values without a physical meaning."""
        for name in ("R_om", "d_c", "tosc", "a_c", "L", "capacity", "eps_w", "tau"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        for name in ("f1", "f2", "f3", "resist", "thiele"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")

    @property
    def store(self):
        """Oxygen that a full store holds, mol O2 per m2 of open channel."""
        return self.a_c * self.tosc * self.capacity * self.d_c * self.L / self.R_om


PRINTED = Constants()
AGED = Constants(a_c=0.4)


def stack(constants):
    """Put constants of several cases on a leading axis, each of shape (cases, 1)."""
    return SimpleNamespace(**{f.name: np.array([[getattr(k, f.name)] for k in constants], float)
                              for f in fields(Constants)})


# -- the equations of the paper -----------------------------------------------------------

def total_concentration(T_in):
    """Eq. 9: mol/m3 at the inlet temperature."""
    return P_ATM / (R_GAS * T_in)


def gas_diffusivity(T_f):
    """The correlation below Eq. 10, m2/s."""
    return 1.4813e-9 * T_f ** 1.68


def washcoat_diffusivity(T_s, M, k=PRINTED):
    """Eq. 12, m2/s, with the pore radius in m and M in g/mol."""
    return k.eps_w / k.tau * 97 * k.a * np.sqrt(T_s / M)


def film_coefficient(T_f, k=PRINTED):
    """Eq. 10, m/s."""
    return gas_diffusivity(T_f) * k.sh / (4 * k.R_om)


def heat_coefficient(k=PRINTED):
    """Eq. 18, W/m2/K."""
    return k.nu * k.k_f / (4 * k.R_om)


def rate_coefficients(T_s, k):
    """The factors of Table 3 that depend on the temperature: b1, b2, b3 and K_a1."""
    g = k.a_c * k.tosc
    return (k.a_c * k.f1 * k.A1 * np.exp(-k.E1 / (R_GAS * T_s)) / T_s,
            g * k.f2 * k.A2 * np.exp(-k.E2 / (R_GAS * T_s)),
            g * k.f3 * k.A3 * np.exp(-k.E3 / (R_GAS * T_s)),
            k.Aa * np.exp(-k.Ea / (R_GAS * T_s)))


# codehealth: allow params -- the state at a point, as in Table 3
def rates(w_a, w_o, theta, T_s, k=PRINTED, coef=None):
    """Table 3: the three rates in mol per m3 of washcoat per s."""
    b1, b2, b3, K = rate_coefficients(T_s, k) if coef is None else coef
    return b1 * w_o * w_a / (1 + K * w_a) ** 2, b2 * w_o * (1 - theta), b3 * w_a * theta


# codehealth: allow params -- the state at a point, as in Eqs. 3 to 17
def transfer_coefficients(gas, theta, T_s, C, k=PRINTED, coef=None):
    """Eqs. 3, 11, 13 and 17: overall coefficients of reductant and oxidant, m/s.

    ``gas`` is (X_A, X_O, T_f). The effective rate constants of Eq. 17 are taken at the
    composition of the gas and written without the division by the mole fraction.
    """
    x_a, x_o, T_f = gas
    b1, b2, b3, K = rate_coefficients(T_s, k) if coef is None else coef
    b1 = b1 / (1 + K * x_a) ** 2
    film = 1 / film_coefficient(T_f, k)
    out = []
    for M, k_eff in ((k.M_A, (b1 * x_o + b3 * theta) / C),
                     (k.M_O, (b1 * x_a + b2 * (1 - theta)) / (2 * C))):
        D = washcoat_diffusivity(T_s, M, k)
        phi = k.d_c * np.sqrt(np.maximum(k_eff, 0.0) / D)
        sh_i = k.sh_i + k.thiele * k.lam * phi ** 2 / (1 + k.lam * phi)
        out.append(1 / (film + k.resist * k.d_c / (D * sh_i)))
    return out


def local_rates(y, C, k):
    """Eqs. 1, 2, 4, 5 and 8 without the flow terms: d/dt of the seven fields (last axis)."""
    x_a, x_o, w_a, w_o, th, T_f, T_s = np.moveaxis(y, -1, 0)
    coef = rate_coefficients(T_s, k)
    k_a, k_o = transfer_coefficients((x_a, x_o, T_f), th, T_s, C, k, coef)
    r1, r2, r3 = rates(w_a, w_o, th, T_s, k, coef)
    h = heat_coefficient(k)
    n_a, n_o = k_a * (x_a - w_a), k_o * (x_o - w_o)
    q = h * (T_f - T_s)
    heat = k.d_c * (k.H1 * r1 + k.H2 * r2 + k.H3 * r3)
    return np.stack([-n_a / k.R_om, -n_o / k.R_om,
                     (n_a / k.d_c - (r1 + r3) / C) / k.eps_w,
                     (n_o / k.d_c - (r1 + r2) / (2 * C)) / k.eps_w,
                     (r2 - r3) / (k.per_o2 * k.a_c * k.tosc * k.capacity),
                     -k.thermal * q / (k.R_om * C * k.M_gas * k.cp_f),
                     k.thermal * (q + heat) / ((k.d_s + k.d_c) * k.rho_w * k.cp_w)], -1)


# -- pymrm: one cell, cells in series, the channel ------------------------------------------

class Converter:
    """Cases side by side on ``n`` cells along the brick, marched by implicit Euler.

    The state has shape (cases, n, 7). One cell is the model of the paper; ``n`` cells
    with ``limiter=upwind`` are ``n`` mixed cells in series; with ``limiter=minmod`` the
    cells are a grid on the channel. A step whose Newton iteration does not converge is
    repeated as two half steps; ``repeated`` counts them.

    Parameters
    ----------
    constants : sequence of Constants
        One per case.
    u : sequence of float
        Gas velocity of each case, m/s.
    n : int
        Number of cells.
    limiter : callable
        ``upwind`` for mixed cells, ``minmod`` for the channel.
    maxfev : int
        Newton iterations before a step is halved.
    eps_jac : float
        Relative perturbation of ``NumJac`` for the local balances.
    """

    # codehealth: allow params -- the cases, the grid and two solver settings
    def __init__(self, constants, u, n=1, limiter=upwind, maxfev=14, eps_jac=1e-8):
        self.k = stack(constants)
        self.n, self.nc = n, len(constants)
        self.shape = sh = (self.nc, n, 7)
        self.L = constants[0].L
        if any(c.L != self.L for c in constants):
            raise ValueError("all cases of one run need the same length")
        if n < 1 or not np.all(np.asarray(u, float) > 0):
            raise ValueError("the number of cells and the gas velocity must be positive")
        self.x_f = np.linspace(0.0, self.L, n + 1)
        x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        # inlet: X = X_in(t) at z = 0; outlet: plain outflow, no condition
        self.flux = ConvFluxTVD(sh, self.x_f, x_c,
                                bc=({"a": 0, "b": 1, "d": 1}, {"outflow": True}),
                                tvd_limiter=limiter, axis=1, shapes_d=((self.nc, 1, 7), None))
        self.div = construct_div(sh, self.x_f, nu=0, axis=1)   # flat geometry
        moving = np.isin(np.arange(7), (XA, XO, TF)).astype(float)
        self.v = np.broadcast_to(np.asarray(u, float).reshape(-1, 1, 1) * moving, (self.nc, n + 1, 7))
        self.numjac = NumJac(sh, eps_jac=eps_jac)               # the seven fields of one cell
        self.eye = sp.eye_array(int(np.prod(sh)), format="csc")
        self.upper = np.full(7, np.inf)
        self.upper[TH] = 1.0
        self.maxfev = maxfev
        self.steps = self.repeated = self.iterations = 0

    def _keep_physical(self, x, _):
        """Pull mole fractions and theta back inside their range after a Newton step."""
        clip_approach(x.reshape(self.shape), None, lower_bounds=0.0, upper_bounds=self.upper, factor=0.05)

    def residual(self, y, old, dt, feed):
        """Implicit Euler for the scaled state: residual and exact flow Jacobian."""
        y = y.reshape(self.shape)
        C = total_concentration(feed[:, 2:3])
        d_in = np.zeros((self.nc, 1, 7))
        d_in[:, 0, [XA, XO, TF]] = feed / SCALE[[XA, XO, TF]]
        flux, j_flux, _, _ = self.flux(y, self.v, d=(d_in, None))
        src, j_src = self.numjac(lambda z: local_rates(z * SCALE, C, self.k) / SCALE, y)
        res = y - old + dt * ((self.div @ flux.reshape(-1)).reshape(self.shape) - src)
        return res, self.eye + dt * (self.div @ j_flux - j_src)

    def _step(self, old, dt, feed, level=0):
        """One step, or two half steps when Newton does not converge."""
        try:
            sol = newton(self.residual, old, args=(old, dt, feed), tol=1e-8, maxfev=self.maxfev,
                         damping="none", backward_tol=1e-7, callback=self._keep_physical)
            self.iterations += sol.nfev
            if sol.success and np.all(np.isfinite(sol.x)) and sol.x.min() > -1e-10:
                return sol.x
        except (ArithmeticError, np.linalg.LinAlgError, RuntimeError):
            pass
        if level > 9:
            raise RuntimeError("a time step does not converge after ten halvings")
        self.repeated += 1
        half = self._step(old, dt / 2, feed, level + 1)
        return self._step(half, dt / 2, feed, level + 1)

    def march(self, t, feed, start):
        """March through the feed records.

        Parameters
        ----------
        t : array, shape (times,)
            Times in s, shared by the cases.
        feed : array, shape (cases, times, 3)
            X_A, X_O and T at the inlet.
        start : array, shape (cases, n, 7)
            State at ``t[0]``.

        Returns
        -------
        SimpleNamespace
            ``t``, the outlet ``A``, ``O``, ``T`` and the mean ``theta``, each of shape
            (cases, times), and the ``state`` at the end.
        """
        y = np.broadcast_to(start, self.shape) / SCALE
        out = np.empty((4, self.nc, len(t)))
        for i in range(len(t)):
            if i:
                self.steps += 1
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    y = self._step(y, t[i] - t[i - 1], feed[:, i])
            # a plain outflow carries the value of the last cell through the outlet face
            out[:3, :, i] = (y[:, -1] * SCALE)[:, [XA, XO, TF]].T
            out[3, :, i] = y[:, :, TH].mean(1)
        return SimpleNamespace(t=np.asarray(t), A=out[0], O=out[1], T=out[2], theta=out[3],
                               state=y * SCALE)

    def warm_up(self, feed, seconds=1500.0):
        """State after ``seconds`` of a constant feed (cases, 3) from a full store."""
        feed = np.asarray(feed, float)
        y0 = np.zeros((self.nc, 1, 7))
        y0[:, 0, [XA, XO]] = feed[:, :2]
        y0[:, 0, [WA, WO]] = feed[:, :2] / 2
        y0[:, 0, TH] = 0.999
        y0[:, 0, [TF, TS]] = feed[:, 2:3]
        t = np.r_[0.0, np.geomspace(1e-2, seconds, 60)]
        return self.march(t, np.repeat(feed[:, None], len(t), 1), y0).state


def run_records(records, constants, n=1, limiter=upwind, maxfev=14):
    """March several (record, constants) pairs side by side.

    Each record is a :class:`Record`; shorter ones are held at their last feed. The start
    of a run is the state after 1500 s on the mean feed of its first ``settle`` seconds
    (CHOSEN).
    """
    nt = max(len(r.t) for r in records)
    feed = np.stack([np.stack([np.r_[v, np.full(nt - len(v), v[-1])]
                               for v in (r.feed_A, r.feed_O, r.T_in)], -1) for r in records])
    dt = records[0].t[1] - records[0].t[0]
    if any(abs(r.t[1] - r.t[0] - dt) > 1e-9 for r in records):
        raise ValueError("the records of one run need the same time step")
    conv = Converter(constants, [r.u for r in records], n, limiter, maxfev)
    start = conv.warm_up([f[:max(int(round(r.settle / dt)), 1)].mean(0) for f, r in zip(feed, records)])
    sol = conv.march(np.arange(nt) * dt, feed, start)
    runs = [SimpleNamespace(t=r.t, A=sol.A[i, :len(r.t)], O=sol.O[i, :len(r.t)],
                            theta=sol.theta[i, :len(r.t)]) for i, r in enumerate(records)]
    return runs, conv


# -- records and what is read from them ------------------------------------------------------

@dataclass
class Record:
    """One run of the car on an even time axis: feed, measured gas and the authors' curve.

    Mole fractions, s, K and m/s. ``constants`` are those the paper uses for the run.
    """

    name: str
    t: np.ndarray
    feed_A: np.ndarray
    feed_O: np.ndarray
    T_in: np.ndarray
    u: float
    constants: Constants = PRINTED
    settle: float = 25.0      # s at the start over which the feed is averaged for the warm start
    meas_A: np.ndarray | None = None
    meas_O: np.ndarray | None = None
    calc_A: np.ndarray | None = None
    calc_O: np.ndarray | None = None

    def __post_init__(self):
        """Refuse an uneven time axis, arrays of another length and unphysical inputs."""
        self.t = np.asarray(self.t, float)
        steps = np.diff(self.t)
        if len(self.t) < 3 or np.any(steps <= 0) or np.ptp(steps) > 1e-6 * steps.mean() + 1e-9:
            raise ValueError("the time axis must rise in even steps")
        for name in ("feed_A", "feed_O", "T_in"):
            v = np.broadcast_to(np.asarray(getattr(self, name), float), self.t.shape)
            setattr(self, name, v)
        for v in (self.feed_A, self.feed_O):
            if v.min() < 0 or v.max() > 1:
                raise ValueError("a mole fraction lies between 0 and 1 (ppm times 1e-6)")
        if not self.u > 0:
            raise ValueError("the gas velocity must be positive")
        if self.T_in.min() < 273.15:
            raise ValueError("the inlet temperature is in K")

    def _cut(self, index):
        """The record on some of its samples."""
        arrays = ("t", "feed_A", "feed_O", "T_in", "meas_A", "meas_O", "calc_A", "calc_O")
        return replace(self, **{f: getattr(self, f)[index] for f in arrays if getattr(self, f) is not None})

    def every(self, m):
        """The same record on every ``m``-th time."""
        return self._cut(slice(None, None, m))

    def until(self, t_end):
        """The record up to ``t_end``."""
        return self._cut(self.t <= t_end)


def curve(frame, series):
    """One curve of a digitised figure: sorted abscissa, double abscissae averaged."""
    g = frame[frame.series == series].groupby("x").y.mean()
    return g.index.to_numpy(float), g.to_numpy(float)


def feed_steps(t, x, gap=3.0, span=(15, 90)):
    """Times at which a square-wave feed rises and falls through its middle level.

    The middle lies halfway between the two percentiles of ``span``; crossings closer than ``gap`` seconds
    to the one before are noise. Returns two lists.
    """
    lo, hi = np.percentile(x, span)
    s = x - 0.5 * (lo + hi)
    i = np.flatnonzero((s[:-1] < 0) != (s[1:] < 0))
    cross = t[i] + (t[i + 1] - t[i]) * s[i] / (s[i] - s[i + 1])
    out = {True: [], False: []}
    for tc, up in zip(cross, s[i + 1] > s[i]):
        if not out[up] or tc - out[up][-1] > gap:
            out[up].append(float(tc))
    return out[True], out[False]


def feed_level(t, feed, t_step):
    """Median of the feed from a step until it falls below 60 % again.

    Raises when the feed does not stay at least 10 % above its value before the step.
    """
    after = np.flatnonzero(t >= t_step)
    settled = after[(t[after] > t_step + 1) & (t[after] < t_step + 6)]
    if not len(settled):
        raise ValueError("the record ends less than a second after the step")
    level = np.median(feed[settled])
    before = (t > t_step - 2) & (t < t_step - 0.5)
    if before.any() and level < 1.1 * np.median(feed[before]):
        raise ValueError("the feed does not stay up after this step")
    down = after[(t[after] > t_step + 1) & (feed[after] < 0.6 * level)]
    return np.median(feed[settled[0]:down[0] if len(down) else len(t)])


def _below_before_rise(s, after, top):
    """Last sample below zero before ``s`` first reaches ``top``; None when there is none."""
    reach = after[s[after] >= top]
    if not len(reach):
        raise ValueError("the outlet does not reach the level of the main rise after this step; read the outlet itself")
    below = after[(after < reach[0]) & (s[after] <= 0)]
    return below[-1] if len(below) else None


def _below_before_stay(s, after, m):
    """Last sample before ``s`` first stays above zero for ``m`` samples; None when it does from the start."""
    for i in after[:-m]:
        if np.all(s[i:i + m] > 0):
            return i - 1 if i > after[0] else None
    raise ValueError("the outlet does not stay above the limit after this step")


# codehealth: allow params -- two signals, the step and the four choices of the reading rule
def slip_time(t, outlet, feed, t_step, limit=0.02, background=0.0, confirm=0.35, hold=None):
    """Seconds after a step of the feed until the outlet passes ``limit`` of the feed for good.

    The feed level is the median of ``feed`` between the step and the next return of the
    feed below 60 % of it. "For good": the last upward crossing of the limit before the
    outlet first reaches ``confirm`` of the feed level. With ``hold`` (s) the rule is the
    first time from which the outlet stays above the limit for that long. The crossing is
    interpolated linearly between two samples.

    Parameters
    ----------
    t, outlet, feed : arrays
        Even time axis and the two signals in the same unit.
    t_step : float
        Time of the step.
    limit, confirm : float
        Shares of the feed level, 0 < limit < confirm < 1.
    background : float
        What the analyser shows without slip; subtracted from ``outlet``.
    hold : float, optional
        Persistence in s, instead of ``confirm``.

    Returns
    -------
    float
        Time in s; 0 when the outlet is above the limit already at the step.

    Raises
    ------
    ValueError
        For a limit outside its range, a step outside the record, or a record in which
        the outlet does not reach ``confirm`` (a pulse that the converter absorbs).
    """
    t, outlet, feed = (np.asarray(v, float) for v in (t, outlet, feed))
    if not 0 < limit < confirm < 1:
        raise ValueError("0 < limit < confirm < 1 is needed")
    if not t[0] <= t_step < t[-1]:
        raise ValueError("the step lies outside the record")
    if background < 0:
        raise ValueError("the background is a mole fraction and cannot be negative")
    after = np.flatnonzero(t >= t_step)
    s = (outlet - background) / feed_level(t, feed, t_step) - limit
    if hold is None:
        j = _below_before_rise(s, after, confirm - limit)
    else:
        j = _below_before_stay(s, after, max(int(round(hold / (t[1] - t[0]))), 1))
    if j is None:
        return 0.0
    cross = t[j] + (t[j + 1] - t[j]) * s[j] / (s[j] - s[j + 1])
    return float(max(cross - t_step, 0.0))


def fitness(rec, A, O, basis="conversion"):
    """Eqs. 24 to 28: one minus the mean of two rms deviations of the conversion.

    ``basis="mole fraction"`` leaves out the division by the feed.
    """
    dev = []
    for x, m, f in ((A, rec.meas_A, rec.feed_A), (O, rec.meas_O, rec.feed_O)):
        dev.append(np.sqrt(np.mean(((x - m) / (f if basis == "conversion" else 1.0)) ** 2)))
    return 1 - 0.5 * sum(dev)


def analyser(x, dt, lag=0.7, delay=0.0):
    """A signal seen through a first-order response of ``lag`` s after ``delay`` s."""
    n = np.arange(len(x))
    y = np.interp(n - delay / dt, n, x)
    if lag <= 0:
        return y
    e = np.exp(-dt / lag)
    return lfilter([1 - e], [1.0, -e], y, zi=[e * y[0]])[0]


def analyser_fit(t, inlet, exit_):
    """Offset, gain, delay and lag that turn the inlet signal into the exit signal (least squares)."""
    dt = t[1] - t[0]
    scale = np.ptp(inlet)

    def gap(p):
        return (p[0] + p[1] * analyser(inlet - inlet[0], dt, p[3], p[2]) + inlet[0] - exit_) / scale
    fits = [least_squares(gap, [0.0, 1.0, d, lag], x_scale=[scale, 1, 1, 1], diff_step=1e-3,
                          bounds=([-scale, 0.5, -3, 0.01], [scale, 1.5, 3, 10]))
            for d, lag in ((0.0, 0.5), (0.5, 2.0))]
    return min(fits, key=lambda f: f.cost).x


def mean_in(t, y, a, b):
    """Mean of the samples with a < t < b."""
    m = (t > a) & (t < b)
    return float(y[m].mean())


# codehealth: allow params -- a signal and its window
def amount(t, y, a, b, background=0.0):
    """Trapezoidal integral over the samples with a <= t <= b, less a background."""
    m = (t >= a) & (t <= b)
    return float(np.trapezoid(y[m] - background, t[m]))


def pulse_windows(starts, stops, t_end, first=1):
    """Windows of the pulses that begin at ``starts`` and end at ``stops``.

    One tuple per complete pulse: from 0.5 s before it to 1 s before the next start (or
    to the end of the record), and the feed interval itself.
    """
    out = []
    for i, x in enumerate(starts):
        later = [v for v in stops if v > x]
        if i < first or not later:
            continue
        end = starts[i + 1] - 1 if i + 1 < len(starts) else t_end
        out.append((x - 0.5, end, x, later[0]))
    return out


# codehealth: allow params -- two signals and their windows
def pulse_slip(t, outlet, feed, windows, background=0.0):
    """Share of the fed amount that leaves, for each window of :func:`pulse_windows`."""
    return np.array([amount(t, outlet, a, b, background) / amount(t, feed, c, d) for a, b, c, d in windows])


# codehealth: allow params -- two signals and their window
def oxygen_given_off(rec, A, O, a, b, offset=0.0):
    """Oxygen the store gives off between a and b, mol O2 per m3 of washcoat.

    From the gas alone: the reductant that disappears needs half its amount of oxygen,
    and what the gas does not lose comes from the store. Needs the gas velocity.
    """
    k = rec.constants
    net = (rec.feed_A - A) / 2 - (rec.feed_O - O) - offset
    per_volume = rec.u * k.R_om / (k.d_c * k.L)
    return amount(rec.t, net * total_concentration(rec.T_in), a, b) * per_volume


def oxygen_closure(out, constants, u, case=0):
    """Imbalance of the oxygen over one run at a constant feed, relative to what the store lost.

    Implicit Euler makes the flow terms a sum of step times end values, so the balance of
    the discrete equations closes to the tolerance of Newton. It counts two reductant per
    stored O2, as the stoichiometry does.
    """
    k, C = constants, total_concentration(out.feed[case, 0, 2])
    dt = np.diff(out.t)
    net_in = out.feed[case, 1:, 0] / 2 - out.feed[case, 1:, 1]
    net_out = out.A[case, 1:] / 2 - out.O[case, 1:]
    flow = u * C * k.R_om / (k.d_c * k.L) * np.sum(dt * (net_in - net_out))
    d = (out.state[case] - out.start[case]).mean(0)
    gas = C * k.R_om / k.d_c * (d[XA] / 2 - d[XO]) + C * k.eps_w * (d[WA] / 2 - d[WO])
    store = -k.a_c * k.tosc * k.capacity * d[TH]
    return float((flow - gas - store) / store)


# -- SciPy: one cell or a few cells ----------------------------------------------------------

# codehealth: allow params -- the problem and the settings of the integrator
def cells_by_radau(constants, u, M, feed, start, t_span, tol=(1e-8, 1e-13), max_step=np.inf):
    """``M`` mixed cells in series by SciPy's Radau IIA of order 5.

    ``feed`` is (X_A, X_O, T) or a function of time that returns it, ``start`` the seven
    values of every cell or a flat state, ``t_span`` the first and the last time. Returns
    the ``solve_ivp`` result with dense output; the state is the (M, 7) array flattened.
    """
    k = SimpleNamespace(**{f.name: getattr(constants, f.name) for f in fields(Constants)})
    s = u * M / constants.L
    inlet = feed if callable(feed) else (lambda _: feed)

    def rhs(t, y):
        y = y.reshape(M, 7)
        now = inlet(t)
        d = local_rates(y, total_concentration(now[2]), k)
        for q, x in zip((XA, XO, TF), now):
            d[0, q] -= s * (y[0, q] - x)
            d[1:, q] -= s * (y[1:, q] - y[:-1, q])
        return d.ravel()

    y0 = np.broadcast_to(start, (M, 7)).ravel() if np.size(start) == 7 else np.asarray(start)
    atol = np.tile(np.r_[np.full(4, tol[1]), 1e-11, 1e-6, 1e-6], M)
    sol = solve_ivp(rhs, t_span, y0, method="Radau", rtol=tol[0], atol=atol, dense_output=True,
                    max_step=max_step)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol


def one_root(f, lo, hi, n_scan=60):
    """The single root of ``f`` on [lo, hi]; raises when there is none or more than one."""
    r = find_roots(f, lo, hi, n_scan=n_scan)["roots"]
    if len(r) != 1:
        raise RuntimeError(f"{len(r)} roots on [{lo:g}, {hi:g}] where one is expected")
    return r[0]


# -- steady state of one cell: the light-off curves of Figs. 12 and 13 --------------------------

class LightOff:
    """Steady states of one cell for a stoichiometric feed, followed along the conversion.

    At steady state r2 = r3, so reductant and oxidant are converted alike, and the heat
    balances give both temperatures. What is left are four equations in the inlet
    temperature, theta and the two washcoat fractions. The inlet temperature is a single
    valued function of the conversion, so ignition is a maximum of it and extinction a
    minimum, and no branch has to be guessed.
    """

    def __init__(self, k=PRINTED, u=1.0, feed_A=0.015):
        self.k, self.u, self.feed_A = k, u, feed_A
        self.numjac = NumJac((1, 4), eps_jac=1e-7)
        self.x, self.z = self._follow()

    def temperatures(self, x, T_in):
        """Gas and wall temperature at the conversion ``x`` from the two heat balances."""
        k = self.k
        rise = k.H1 * self.feed_A * x / (k.M_gas * k.cp_f)
        flow = self.u / k.L * k.R_om * total_concentration(T_in) * k.M_gas * k.cp_f
        return T_in + rise, T_in + rise * (1 + flow / heat_coefficient(k))

    def equations(self, z, x):
        """Two transfer balances, the reductant balance and r2 = r3 (as logarithms)."""
        k = self.k
        T_in = 100 * z[..., 0]
        th = 1 / (1 + np.exp(-z[..., 1]))
        a, o = self.feed_A * (1 - x), self.feed_A / 2 * (1 - x)
        w_a, w_o = a * np.exp(z[..., 2]), o * np.exp(z[..., 3])
        C = total_concentration(T_in)
        T_f, T_s = self.temperatures(x, T_in)
        k_a, k_o = transfer_coefficients((a, o, T_f), th, T_s, C, k)
        r1, r2, r3 = rates(w_a, w_o, th, T_s, k)
        n = self.u / k.L * self.feed_A * x                         # 1/s, reductant converted
        return np.stack([1 - np.exp(z[..., 2]) - n * k.R_om / (k_a * a),
                         1 - np.exp(z[..., 3]) - n * k.R_om / (2 * k_o * o),
                         np.log((r1 + r3) * k.d_c / (C * k.R_om * n)), np.log(r2 / r3)], -1)

    def state(self, x, guess):
        """Solve the four equations at the conversion ``x``."""
        with np.errstate(all="ignore"):                            # trial steps may leave the range
            sol = newton(lambda z: self.numjac(lambda q: self.equations(q, x), z), guess,
                         tol=1e-10, maxfev=60, damping="monotone", stagnation=True)
        if not sol.success:
            raise RuntimeError(f"no steady state found at conversion {x:g}")
        return sol.x

    def _follow(self):
        z = np.array([[4.0, 5.0, -1e-3, -1e-3]])
        xs = np.r_[np.geomspace(1e-3, 0.03, 12), np.linspace(0.04, 0.96, 93)]
        out = []
        for x in xs:
            z = self.state(x, z)
            out.append(z)
        return xs, np.array(out)

    def inlet_temperature(self, x):
        """Inlet temperature, K, at which the cell converts the share ``x``."""
        i = int(np.argmin(np.abs(self.x - x)))                     # nearest stored state as the guess
        return float(self.state(x, self.z[i])[0, 0]) * 100

    def folds(self):
        """Ignition and extinction temperatures: the extremes of T_in(x).

        The scan must show exactly one maximum and one minimum; each is refined by a
        bounded search between the neighbours of the scan point.
        """
        T = self.z[:, 0, 0]
        d = np.sign(np.diff(T))
        turn = np.flatnonzero(d[1:] != d[:-1]) + 1
        if len(turn) != 2:
            raise RuntimeError(f"{len(turn)} turning points where two are expected")
        out = []
        for j, sign in zip(turn, (-1, 1)):
            m = minimize_scalar(lambda x, s=sign: s * self.inlet_temperature(x),
                                bounds=(self.x[j - 1], self.x[j + 1]), method="bounded",
                                options={"xatol": 1e-7})
            out.append(sign * m.fun)
        return tuple(out)

    def conversion(self, T_in, lo=0.3, hi=0.999):
        """Conversion on the ignited branch at the inlet temperature ``T_in``."""
        z = self.z[-1]

        def gap(x):
            nonlocal z
            z = self.state(x, z)
            return 100 * z[0, 0] - T_in
        return one_root(gap, lo, hi, 30)


# -- closed forms -----------------------------------------------------------------------------

def transfer_units(T, u, k=PRINTED):
    """Linear limit (no oxidant, theta held at 1): number of transfer units of the brick."""
    C = total_concentration(T)
    k_a = transfer_coefficients((0.0, 0.0, T), 1.0, T, C, k)[0]
    b3 = rate_coefficients(T, k)[2]
    return k.L / (k.R_om * u) / (1 / k_a + C / (b3 * k.d_c))


def external_units(T, u, k=PRINTED):
    """Transfer units of the gas film alone."""
    return float(film_coefficient(T, k) * k.L / (k.R_om * u))


def cells_by_paper_rule(T, u, k=PRINTED):
    """p. 385: the integer value of (1 + Pe_T)/Pe_T, with Pe_T = R_om^2 u/(L D_f)."""
    pe = k.R_om ** 2 * u / (k.L * gas_diffusivity(T))
    return int((1 + pe) / pe), pe


# -- constant feeds: condition T and case S -----------------------------------------------------

RICH = (0.0206, 0.0034)       # the rounded mean feeds of Fig. 6
LEAN = (0.0068, 0.0141)


# codehealth: allow params -- the cases, the grid and the conditions of the step
def step_response(constants, n, dt, limiter=minmod, u=1.2, start=1.0, t_end=22.0):
    """Outlet after a switch to rich gas, for several constants at once.

    Cases with ``thermal=0`` are condition T: 800 K held, empty gas and washcoat, the
    store at ``start``. The others are case S: 1000 s of lean gas at 745 K first, with
    both heat balances. Returns the solution, time in s after the switch, with the end
    state of the lean phase as ``lean_T`` (gas temperature at the outlet).
    """
    held = np.array([k.thermal == 0 for k in constants])
    T_in = np.where(held, 800.0, 745.0)
    u = np.broadcast_to(np.asarray(u, float), held.shape)
    start = np.broadcast_to(np.asarray(start, float), held.shape)
    y0 = np.zeros((len(constants), n, 7))
    y0[..., TH] = start[:, None]
    y0[..., [TF, TS]] = T_in[:, None, None]
    lean_T = np.full(len(constants), np.nan)
    if np.any(~held):
        i = np.flatnonzero(~held)
        lean = Converter([constants[j] for j in i], u[i], n, limiter)
        t = np.r_[0.0, np.geomspace(1e-2, 1000.0, 60)]
        feed = np.tile([*LEAN, 745.0], (len(i), len(t), 1))
        sol = lean.march(t, feed, y0[i])
        y0[i], lean_T[i] = sol.state, sol.T[:, -1]
    conv = Converter(constants, u, n, limiter)
    t = np.r_[0.0, np.geomspace(dt / 50, dt, 8), np.arange(2, int(round(t_end / dt)) + 1) * dt]
    feed = np.empty((len(constants), len(t), 3))
    feed[..., 0], feed[..., 1], feed[..., 2] = *RICH, T_in[:, None]
    out = conv.march(t, feed, y0)
    out.lean_T, out.converter, out.start, out.feed = lean_T, conv, y0, feed
    return out


def state_at_slip(out, case, limit=0.02):
    """Time after the switch and mean oxidation state when the slip passes ``limit`` for good."""
    slip = out.A[case] / RICH[0]
    i = np.flatnonzero((slip[:-1] < limit) & (slip[1:] >= limit))
    if not len(i):
        raise RuntimeError("the slip does not pass the limit in this run")
    i = i[-1]
    w = (limit - slip[i]) / (slip[i + 1] - slip[i])
    th = out.theta[case]
    return float(out.t[i] + w * (out.t[i + 1] - out.t[i])), float(th[i] + w * (th[i + 1] - th[i]))


def linear_ratio(n, limiter=minmod, constants=PRINTED, u=1.2):
    """Linear limit on ``n`` cells: calculated -ln(slip) over the transfer units in closed form.

    800 K, reductant alone at 1e-3, and a store a million times larger, so that theta stays 1.
    """
    k = replace(constants, thermal=0.0, capacity=1e6)
    conv = Converter([k], [u], n, limiter)
    y0 = np.tile([1e-3, 0.0, 5e-4, 0.0, 1.0, 800.0, 800.0], (1, n, 1))
    t = np.r_[0.0, np.geomspace(1e-3, 50.0, 40)]
    out = conv.march(t, np.tile([1e-3, 1e-12, 800.0], (1, len(t), 1)), y0)
    return float(-np.log(out.A[0, -1] / 1e-3) / transfer_units(800.0, u))


def store_table(t, slip, theta, limits=(0.01, 0.05, 0.10)):
    """What the check table lists for one curve: slip and store at 5 s, at each limit and at half the store.

    The curves are read through cubic splines; every level must be crossed once.
    """
    f_slip, f_theta = CubicSpline(t, slip), CubicSpline(t, theta)
    out = {"slip_5s": float(f_slip(5.0)), "theta_5s": float(f_theta(5.0))}
    for q in limits:
        tc = one_root(lambda x, lim=q: float(f_slip(x)) - lim, 0.5, t[-1], 200)
        out[f"t{100 * q:.0f}pct"], out[f"theta_at_{100 * q:.0f}pct"] = tc, float(f_theta(tc))
    half = one_root(lambda x: float(f_theta(x)) - 0.5 * theta[0], 0.5, t[-1], 200)
    out["t_half_store"], out["slip_at_half_store"] = half, float(f_slip(half))
    return out


# -- for another converter -----------------------------------------------------------------------

SOURCE_RANGE = {"gas velocity, m/s": (0.42, 1.29), "inlet temperature, K": (631.0, 767.0),
                "reductant in the feed": (0.006, 0.036), "oxidant in the feed": (0.0017, 0.0166),
                "activity a_c": (0.4, 1.0)}


def outside_source(record, constants):
    """Names of the inputs of a run that lie outside the three car runs of the paper."""
    seen = {"gas velocity, m/s": record.u, "inlet temperature, K": record.T_in,
            "reductant in the feed": record.feed_A, "oxidant in the feed": record.feed_O,
            "activity a_c": constants.a_c}
    return [name for name, v in seen.items()
            if np.min(v) < SOURCE_RANGE[name][0] or np.max(v) > SOURCE_RANGE[name][1]]


def rich_step(t, feed, t_step=None):
    """The first rich step, or the one given; a rich phase under 2 % of the record is not seen."""
    if t_step is None:
        rises = feed_steps(t, feed, span=(2, 98))[0]
        if not rises:
            raise ValueError("no rich step found in the feed; give t_step")
        t_step = rises[0]
    return t_step


# codehealth: allow params -- the inputs a user sets
def predict(record, cells=10, constants=None, limit=0.02, t_step=None):
    """Outlet of a warm converter for a feed record, and the time to a slip limit.

    Parameters
    ----------
    record : Record
        Feed, inlet temperature and gas velocity on an even time axis (0.2 s was used on the
        page) that begins with at least 3 s of lean gas before its first rich step. The run starts from
        1500 s on the mean feed of the first seconds, so the store is taken as full there.
    cells : int
        Mixed cells in series; 1 is the model of the paper.
    constants : Constants, optional
        Those of the record when left out.
    limit : float
        Share of the feed reductant, 0 < limit < 0.35.
    t_step : float, optional
        Time of the rich step; the first one of the record when left out.

    Returns
    -------
    SimpleNamespace
        ``t``, ``A``, ``O``, ``theta`` and ``slip_time`` in s after the first rich step; nan, with
        a warning, when the outlet does not reach 35 % of the feed level.
    """
    k = record.constants if constants is None else constants
    if int(cells) != cells or cells < 1:
        raise ValueError("cells is a whole number from 1")
    if not 0 < limit < 0.35:
        raise ValueError("0 < limit < 0.35 is needed")
    t_step = rich_step(record.t, record.feed_A, t_step)
    before = t_step - record.t[0]
    if before < 3:
        raise ValueError("the record needs at least 3 s of lean gas before the rich step")
    far = outside_source(record, k)
    if far:
        warnings.warn("outside the runs of the paper: " + ", ".join(far), stacklevel=2)
    runs, _ = run_records([replace(record, settle=min(record.settle, before - 2))], [k], int(cells))
    out = runs[0]
    try:
        out.slip_time = slip_time(out.t, out.A, record.feed_A, t_step, limit)
    except ValueError as err:
        warnings.warn(str(err), stacklevel=2)
        out.slip_time = np.nan
    return out


# codehealth: allow params -- two signals and the choices of the reading
def measured_time(t, outlet, feed, background_window, limit=0.02, t_step=None):
    """Time to a slip limit in a measured record.

    ``outlet`` and ``feed`` are in the same unit. The background is the mean of ``outlet`` between the two times of ``background_window``,
    a stretch of lean gas in which the converter lets no reductant pass. Returns the time
    in s and the background; warns when the limit is less than three times the scatter of
    the signal there. The signal has to be the measured one, with its background still in it: a record from which the
    background has been subtracted is refused when its noise lies below zero.
    """
    t, outlet, feed = (np.asarray(v, float) for v in (t, outlet, feed))
    a, b = background_window
    m = (t > a) & (t < b)
    if m.sum() < 5:
        raise ValueError("the background window holds fewer than five samples")
    if outlet.min() < 0 or feed.min() < 0:
        raise ValueError("a negative mole fraction (the signal is read with its background still in it; noise about zero of a record with the background subtracted is refused)")
    if outlet.max() > 3 * feed.max():
        raise ValueError("the outlet is more than three times the feed: are both in the same unit?")
    t_step = rich_step(t, feed, t_step)
    background = float(outlet[m].mean())
    if limit * np.percentile(feed, 90) < 3 * outlet[m].std():
        warnings.warn("the limit is less than three times the scatter of the background", stacklevel=2)
    return slip_time(t, outlet, feed, t_step, limit, background), background

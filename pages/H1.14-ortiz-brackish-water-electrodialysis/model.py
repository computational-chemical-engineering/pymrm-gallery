"""Batch electrodialysis stack of Ortiz et al. (2005): mixed cells in series with pymrm, and what a batch says about k_m.

Units: concentrations mol/m3, current density A/m2 on the membrane area of one cell pair, voltages V, flows m3/h
(stack total of one stream), times s unless the name says otherwise. "diluate" is the water that loses salt,
"concentrate" the water that takes it up.
"""

import warnings
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product

import numpy as np
from pymrm import NumJac, construct_convflux_upwind, construct_div, construct_grad, newton
from pymrm.checks import find_roots, observed_orders
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import least_squares
from scipy.sparse import csc_array, eye_array, kron
from scipy.sparse.linalg import splu

F, R, T = 96485.0, 8.31, 293.0      # C/mol, J/(mol K), K; Table 1
PPM = 35.453                        # mg chloride per litre for 1 mol/m3
C_END = 5.64                        # mol/m3, end of a run (200 ppm chloride), p. 72
SCALE = 30.0                        # mol/m3, makes the unknowns of order one
NODES = 26                          # tank concentrations per run
C_LAST = 1.5                        # mol/m3, last tank concentration of the table of outlets
PLUG = "plug"                       # plug flow: extrapolated from CELLS mixed cells in series
CELLS = (10, 20)
STALL = 0.03                        # a pass that takes out less than this fraction ends the table of outlets


@dataclass(frozen=True)
class Config:
    """Stack, membranes and water of Ortiz et al. (2005); fields are floats, or arrays of shape (cases, 1)."""

    km: float = 0.77e-3         # m/s, mass transfer coefficient (Table 1, fitted by the paper)
    n_pairs: float = 80         # cell pairs (Table 1)
    area: float = 0.055         # m2, membrane area of one cell pair (550 cm2, p. 66)
    gap: float = 6e-4           # m, membrane gap (Table 1)
    phi: float = 0.92           # current efficiency (Table 1)
    d_mem: float = 3.28e-11     # m2/s, salt in both membranes (Table 1)
    l_mem: float = 0.17e-3      # m, thickness of each membrane (Table 1)
    r_mem: float = 53e-4        # ohm m2, anion plus cation membrane, 29 + 24 ohm cm2 (Table 1)
    t_plus: float = 0.40        # transport number of sodium in water (Table 1)
    v_dil: float = 0.3          # m3, diluate tank (Table 1)
    v_conc: float = 0.1         # m3, concentrate tank (Table 1)
    v_cell: float = 0.033e-3    # m3, one compartment (Table 1)
    b0: float = 0.3277          # Table 1; works with mol/L and angstrom
    b1: float = 0.2271          # Table 1
    b2: float = 54.164          # Table 1; S cm2/mol
    u: float = 4.0              # angstrom (Table 1)
    lam0: float = 0.01137       # S m2/mol, conductivity at infinite dilution, 20 C (CHOSEN)
    act: float = 0.5046         # Debye-Hueckel slope, 20 C (CHOSEN); 0 switches the activity coefficients off
    e_el: float = 1.5           # V, taken by the electrodes (p. 70; subtracted: CHOSEN)
    d_salt: float = 1.6e-9      # m2/s, NaCl in water (Table 1); open channel only
    spacer: float = 1.0         # factor on the resistance of the water (1: none)
    membranes: float = 1.0      # factor on r_mem
    back: float = 1.0           # factor on the back diffusion through the membranes

    @property
    def back_coefficient(self):
        """m/s, back diffusion through both membranes, D/l each."""
        return self.back * self.d_mem / self.l_mem


# ---------------------------------------------------------------------------------------------------------
# One place in the channel
# ---------------------------------------------------------------------------------------------------------

def molar_conductivity(conc, cfg):
    """Molar conductivity of NaCl in water, S m2/mol (Eq. 8)."""
    s = np.sqrt(conc / 1000)
    return cfg.lam0 - 1e-4 * (cfg.b1 * cfg.lam0 * 1e4 + cfg.b2) * s / (1 + cfg.b0 * cfg.u * s)


def ln_gamma(conc, cfg):
    """Natural logarithm of the mean activity coefficient and its derivative to the concentration (CHOSEN)."""
    s = np.sqrt(conc / 1000)
    den = 1 + cfg.b0 * cfg.u * s
    a = cfg.act * np.log(10)
    return -a * s / den, -a / den ** 2 / (2000 * s)


def area_resistance(c_dil, c_conc, cfg):
    """Ohmic resistance of a cell pair, ohm m2 (Eqs. 6, 7, 9)."""
    water = 1 / (molar_conductivity(c_dil, cfg) * c_dil) + 1 / (molar_conductivity(c_conc, cfg) * c_conc)
    return cfg.spacer * cfg.gap * water + cfg.membranes * cfg.r_mem


def cell_voltage(j, c_dil, c_conc, cfg):
    """Voltage of a cell pair at current density ``j`` (Eqs. 5 to 9, 13, 18 to 21)."""
    g = cfg.phi * j / (F * cfg.km)
    potential = 0.0
    for drop in (cfg.t_plus * g, (1 - cfg.t_plus) * g):      # anion membrane: 1 - t- = t+; cation membrane: 1 - t+
        high, low = c_conc + drop, c_dil - drop
        potential = potential + np.log(high / low) + ln_gamma(high, cfg)[0] - ln_gamma(low, cfg)[0]
    return j * area_resistance(c_dil, c_conc, cfg) + R * T / F * potential


def limiting_current(c_dil, cfg):
    """Current density at which the water at the cation membrane has no salt left, A/m2 (Eq. 20 with zero wall value)."""
    return F * cfg.km * c_dil / (cfg.phi * (1 - cfg.t_plus))


# codehealth: allow params -- state of one place and its voltage
def local_current(c_dil, c_conc, volts, cfg, maxit=80):
    """Current density and share of the limiting current at ``volts`` per cell pair.

    Newton with a bracket in ``w = -ln(1 - share)``, so that the salt left at the wall, ``c_dil exp(-w)``, stays
    resolved close to the limit. Returns ``(j, share)``.
    """
    j_lim = limiting_current(c_dil, cfg)
    res = area_resistance(c_dil, c_conc, cfg)
    a = (1 - cfg.t_plus) * j_lim * cfg.phi / (F * cfg.km)      # wall drops at the limiting current
    b = cfg.t_plus * j_lim * cfg.phi / (F * cfg.km)
    vt = R * T / F
    lo, hi = np.zeros(np.shape(j_lim)), np.full(np.shape(j_lim), 2.0 * np.max(volts) / vt + 50)
    w = np.minimum(-np.log1p(-np.minimum(0.8 * volts / res / j_lim, 0.995)), 30.0)
    for _ in range(maxit):
        left = np.exp(-w)
        s = -np.expm1(-w)
        walls = (c_conc + b * s, c_conc + a * s, c_dil - b * s, c_dil * left)
        g = [ln_gamma(np.maximum(c, 1e-200), cfg) for c in walls]
        f = (j_lim * s * res - volts + vt * (np.log(walls[0]) + np.log(walls[1]) - np.log(walls[2]) - np.log(c_dil) + w
                                             + g[0][0] + g[1][0] - g[2][0] - g[3][0]))
        df = (j_lim * left * res + vt * (left * (b / walls[0] + a / walls[1] + b / walls[2]) + 1
                                         + left * (b * g[0][1] + a * g[1][1] + b * g[2][1] + c_dil * g[3][1])))
        lo, hi = np.where(f <= 0, w, lo), np.where(f > 0, w, hi)
        new = w - f / df
        new = np.where((new >= lo) & (new <= hi), new, 0.5 * (lo + hi))
        step = np.max(np.abs(new - w) / (1e-6 + new))
        w = new
        if step < 1e-12:
            break
    else:
        raise RuntimeError("local_current: no convergence")
    share = -np.expm1(-w)
    return j_lim * share, share


def salt_flux(j, c_dil, c_conc, cfg):
    """Salt leaving the diluate per membrane area of a cell pair, mol/(m2 s) (Eqs. 1, 2 with 18 to 21)."""
    wall = cfg.phi * j / (F * cfg.km)
    return cfg.phi * j / F - 2 * cfg.back_coefficient * (c_conc - c_dil + wall)


# ---------------------------------------------------------------------------------------------------------
# The channel: mixed cells in series (pymrm)
# ---------------------------------------------------------------------------------------------------------

SOLVES = []     # (cells, newton success, iterations) of every solve


@lru_cache(maxsize=32)
def _operators(m, n):
    """Upwind convection along ``n`` cells for ``m`` independent states; fields: diluate, concentrate."""
    shape = (m, n, 2)
    x_f = np.linspace(0, 1, n + 1)
    # inlet: c = tank concentration (external vector, d = 1); outlet: the last cell flows out
    bc = ({"a": 0, "b": 1, "d": 1}, {"outflow": True})
    conv, conv_in, _ = construct_convflux_upwind(shape, x_f, None, bc, 1.0, axis=1, shapes_d=((m, 1, 2), None))
    div = construct_div(shape, x_f, axis=1)      # nu = 0: flat channel, flow area constant
    return div @ conv, div @ conv_in, NumJac(shape)


# codehealth: allow params -- state arrays, grid and solver settings
def cells_in_series(c_dil, c_conc, volts, flow, cfg, n, maxfev=60, tol=1e-9):
    """Steady outlet of ``n`` equal mixed cells in series for arrays of tank concentrations.

    One solve holds all states: shape (states, cells, 2). Both streams run in the same direction with flow
    ``flow`` (m3/h, stack total); every cell has the same voltage and its own current density, which comes from
    :func:`local_current` inside the source.

    Returns a dict with ``j`` (mean current density) and ``out`` (diluate at the outlet).
    """
    c_dil, c_conc = np.atleast_1d(c_dil).astype(float), np.atleast_1d(c_conc).astype(float)
    m = c_dil.size
    volts = np.broadcast_to(volts, m)[:, None]
    flow = np.broadcast_to(flow, m)[:, None]
    per_pair = (volts - cfg.e_el) / cfg.n_pairs
    residence = cfg.area / (flow / 3600 / cfg.n_pairs)      # s/m: area over flow of one channel
    lap, inlet, numjac = _operators(m, n)
    feed = np.stack([c_dil, c_conc], axis=-1)[:, None, :] / SCALE

    def source(u):
        c = u * SCALE
        j = local_current(c[..., 0], c[..., 1], per_pair, cfg)[0]
        moved = residence * salt_flux(j, c[..., 0], c[..., 1], cfg) / SCALE
        return np.stack([moved, -moved], axis=-1)

    def residual(u):
        s, jac = numjac(source, u)
        return (lap @ u.ravel() + inlet @ feed.ravel() + s.ravel()).reshape(-1, 1), lap + jac

    drop = 0.55 if n == 1 else 0.6 * (np.arange(n) + 0.5) / n
    dil = feed[..., 0] * (1 - drop)
    guess = np.stack([np.broadcast_to(dil, (m, n)), feed[..., 1] + feed[..., 0] - dil], axis=-1)
    sol = newton(residual, guess, tol=tol, maxfev=maxfev, bounds=(1e-6, np.inf))
    SOLVES.append((n, bool(sol.success), int(sol.nit)))
    u = sol.x.reshape(m, n, 2) * SCALE
    j = local_current(u[..., 0], u[..., 1], per_pair, cfg)[0]
    # upwind cells with an outflow outlet: the outlet face carries the value of the last cell
    return {"j": j.mean(axis=1), "out": u[:, -1, 0], "success": bool(sol.success)}


# codehealth: allow params -- state arrays of the tanks
def channel(c_dil, c_conc, volts, flow, cfg, mixing=1):
    """Outlet of the stack: ``mixing`` is a number of mixed cells, or PLUG (extrapolated from CELLS).

    Adds ``share``: current density over limiting current at the cation membrane, both at the outlet water.
    """
    c_dil, c_conc = np.atleast_1d(c_dil).astype(float), np.atleast_1d(c_conc).astype(float)
    if mixing == PLUG:
        a, b = (cells_in_series(c_dil, c_conc, volts, flow, cfg, n) for n in CELLS)
        # first order in the cell size; a batch time is linear in 1/(tank - outlet), so that is extrapolated.
        # A tank that hardly loses salt any more (STALL) is not extrapolated
        gain_a, gain_b = c_dil - a["out"], c_dil - b["out"]
        fine = np.minimum(gain_a, gain_b) > STALL * c_dil
        ga, gb = np.where(fine, gain_a, 1.0), np.where(fine, gain_b, 1.0)
        r = {"j": 2 * b["j"] - a["j"], "out": c_dil - np.where(fine, 1 / (2 / gb - 1 / ga), np.minimum(gain_a, gain_b))}
        ok = a["success"] and b["success"]
    else:
        r = cells_in_series(c_dil, c_conc, volts, flow, cfg, mixing)
        ok = r["success"]
    if not ok:
        raise RuntimeError(f"channel: newton failed for {mixing} cells")
    v = (np.broadcast_to(volts, c_dil.size)[:, None] - cfg.e_el) / cfg.n_pairs
    out = r["out"][:, None]
    r["share"] = local_current(out, (c_dil + c_conc)[:, None] - out, v, cfg)[1][:, 0]
    return r


# codehealth: allow params -- the same state arguments as channel
def plug_flow_rk4(c_dil, c_conc, volts, flow, cfg, steps=40):
    """Plug flow by classical Runge-Kutta steps in the membrane area (no pymrm); second route for ``channel``."""
    volts, flow = np.asarray(volts, float), np.asarray(flow, float)
    e = (volts - cfg.e_el) / cfg.n_pairs
    total = c_dil + c_conc
    h = cfg.area / (flow / 3600 / cfg.n_pairs) / steps

    def slope(c):
        j = local_current(c, total - c, e, cfg)[0]
        return -salt_flux(j, c, total - c, cfg), j

    c, j_sum = np.array(c_dil, float), 0.0
    for _ in range(steps):
        k1, j1 = slope(c)
        k2, j2 = slope(c + h / 2 * k1)
        k3, j3 = slope(c + h / 2 * k2)
        k4, j4 = slope(c + h * k3)
        c = c + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        j_sum = j_sum + (j1 + 2 * j2 + 2 * j3 + j4) / 6
    return {"j": j_sum / steps, "out": c}


# codehealth: allow params -- the same state arguments as channel
def highest_current(c_dil, c_conc, flow, cfg, mixing=1):
    """Highest mean current density a channel can carry at any voltage, A/m2.

    The water at the cation membrane has no salt left anywhere: phi j/F = k' C with k' = k_m/(1 - t+). The salt
    balance is then linear in C and is solved in closed form (``mixing`` = PLUG) or cell by cell.
    """
    k = cfg.km / (1 - cfg.t_plus)
    b = 2 * cfg.back_coefficient
    total = c_dil + c_conc
    loss = k + b * (2 - 1 / (1 - cfg.t_plus))      # dC/ds = -(loss C - b total), s = area over flow
    rest = b * total / loss
    s = cfg.area / (np.asarray(flow) / 3600 / cfg.n_pairs)
    if mixing == PLUG:
        mean = rest + (c_dil - rest) * -np.expm1(-loss * s) / (loss * s)
    else:
        c, mean = c_dil, 0.0
        for _ in range(mixing):
            c = (c + s / mixing * b * total) / (1 + s / mixing * loss)
            mean = mean + c / mixing
    return F * k * mean / cfg.phi


# ---------------------------------------------------------------------------------------------------------
# The batch: tanks in time
# ---------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Run:
    """One batch: stack voltage (V), flow of each stream (m3/h), starting water of the two tanks (mol/m3)."""

    volts: float
    flow: float
    c_dil: float
    c_conc: float

    def concentrate(self, c, cfg):
        """Concentrate tank when the diluate tank is at ``c`` (salt balance of the two tanks, steady channel)."""
        return self.c_conc + cfg.v_dil / cfg.v_conc * (self.c_dil - c)


class Batch:
    """Tank concentration, time and charge of one run, from the outlet of the channel at NODES tank concentrations.

    Eq. 4 with a steady channel is dt = V dC / (Q (C - C_out(C))); the integrals over ln C use a cubic spline.
    """

    def __init__(self, run, cfg, conc, res):
        gain = conc - res["out"]
        keep = gain > STALL * conc                      # below this the tank has almost stopped losing salt
        n = conc.size if keep.all() else max(4, int(np.argmin(keep)))
        self.run, self.cfg = run, cfg
        self.x = -np.log(conc[:n])
        rate = cfg.v_dil * conc[:n] / (run.flow / 3600 * gain[:n])
        self._time = CubicSpline(self.x, rate).antiderivative()
        self._charge = CubicSpline(self.x, rate * res["j"][:n] * cfg.area / cfg.v_dil).antiderivative()
        self.t = self._time(self.x)
        self._x_of_t = CubicSpline(self.t, self.x)
        self.j, self.share = res["j"][:n], res["share"][:n]

    def time(self, c_end=C_END):
        """Minutes until the diluate tank is at ``c_end``; inf when the table of outlets ends before it."""
        if -np.log(c_end) > self.x[-1] + 1e-12:
            return np.inf
        return float(self._time(-np.log(c_end))) / 60

    def charge(self, c_end=C_END):
        """Charge through one cell pair per m3 of diluate at ``c_end``, kC/m3."""
        return float(self._charge(-np.log(c_end))) / 1e3

    def ppm(self, hours):
        """Chloride in the diluate tank (ppm) at ``hours``; beyond the last node at the last rate of decay."""
        t = np.asarray(hours, float) * 3600
        x = self._x_of_t(np.minimum(t, self.t[-1])) + self._x_of_t(self.t[-1], 1) * np.maximum(t - self.t[-1], 0)
        return PPM * np.exp(-x)


@lru_cache(maxsize=4096)
def batches(runs, cfg, mixing=1):
    """All ``runs`` (a tuple of Run) in one solve; returns a tuple of Batch."""
    conc = [np.exp(np.linspace(np.log(r.c_dil), np.log(C_LAST), NODES)) for r in runs]
    res = channel(np.concatenate(conc), np.concatenate([r.concentrate(c, cfg) for r, c in zip(runs, conc)]),
                  np.repeat([r.volts for r in runs], NODES), np.repeat([r.flow for r in runs], NODES), cfg, mixing)
    part = [slice(i * NODES, (i + 1) * NODES) for i in range(len(runs))]
    return tuple(Batch(r, cfg, c, {k: res[k][p] for k in ("j", "out", "share")}) for r, c, p in zip(runs, conc, part))


def run_times(runs, cfg, mixing=1):
    """Minutes to 5.64 mol/m3 of each run."""
    return np.array([b.time() for b in batches(runs, cfg, mixing)])


def times_from(outlet, runs, cfg):
    """Batch times (min) with another route for the outlet: ``outlet(c_dil, c_conc, volts, flow, cfg)``."""
    out = []
    for r in runs:
        c = np.exp(np.linspace(np.log(r.c_dil), np.log(C_LAST), NODES))
        res = dict(outlet(c, r.concentrate(c, cfg), r.volts, r.flow, cfg))
        res["share"] = np.zeros_like(c)
        out.append(Batch(r, cfg, c, res).time())
    return np.array(out)


def full_balances(run, cfg, volume=1.0):
    """Eqs. 1 to 4 with the volume of the compartments (one mixed cell), by BDF: minutes and final concentrate (ppm)."""
    e = (run.volts - cfg.e_el) / cfg.n_pairs
    q = run.flow / 3600
    v_all = volume * cfg.n_pairs * cfg.v_cell

    def rhs(_, y):
        j = local_current(y[2:3], y[3:4], e, cfg)[0]
        moved = cfg.n_pairs * cfg.area * salt_flux(j, y[2:3], y[3:4], cfg)[0]
        return [q / cfg.v_dil * (y[2] - y[0]), q / cfg.v_conc * (y[3] - y[1]),
                (q * (y[0] - y[2]) - moved) / v_all, (q * (y[1] - y[3]) + moved) / v_all]

    def done(_, y):
        return y[0] - C_END

    done.terminal = True
    sol = solve_ivp(rhs, (0, 3e4), [run.c_dil, run.c_conc] * 2, method="BDF", rtol=1e-7, atol=1e-8, events=done)
    if sol.status != 1:
        raise RuntimeError("full_balances: the end of the run was not reached")
    return sol.t[-1] / 60, sol.y[1, -1] * PPM


# ---------------------------------------------------------------------------------------------------------
# Scores and refits
# ---------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Measured:
    """Digitised symbols: ``chloride`` = per run (hours, ppm) of the diluate; ``current`` = (hours, A/m2) of run 1."""

    chloride: tuple
    current: tuple

    def current_at(self, hours):
        """Measured current density of run 1 at ``hours``, A/m2 (monotone cubic between the symbols of Fig. 5)."""
        return PchipInterpolator(*self.current)(hours)


def rms(x):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(x))))


def chloride_error(runs, data, cfg, mixing=1):
    """Computed minus measured chloride (ppm) at every diluate symbol, one array per run."""
    return [b.ppm(t) - c for b, (t, c) in zip(batches(runs, cfg, mixing), data.chloride)]


def current_error(runs, data, cfg, mixing=1):
    """Run 1: computed over measured current density minus 1, at the measured tank concentrations (Figs. 5 and 6a)."""
    hours, ppm = data.chloride[0]
    c = ppm / PPM
    return channel(c, runs[0].concentrate(c, cfg), runs[0].volts, runs[0].flow, cfg, mixing)["j"] / data.current_at(hours) - 1


FREE = {"km": (3e-5, 1.3e-5, 1e-2), "membranes": (0.6, 0.2, 3.0), "spacer": (1.1, 1.0, 2.5)}      # start, bounds
KM_STARTS = (3e-5, 1.5e-4)


# codehealth: allow params -- what is fitted and to what
def refit(runs, data, cfg, mixing, free, current_weight=0.0):
    """Least squares on the chloride symbols, all four runs, unweighted in ppm (CHOSEN).

    ``free`` names fields of Config (keys of FREE). With ``current_weight`` = 1 the current of run 1 is scored too:
    residuals over 16 ppm and over 4 % (CHOSEN). Two starts for k_m; the better end is kept. Returns ``(cfg, sum of
    squares)``.
    """
    def make(x):
        return replace(cfg, **{k: float(np.exp(v)) for k, v in zip(free, x)})

    def res(x):
        c = make(x)
        e = np.concatenate(chloride_error(runs, data, c, mixing)) / 16.0
        return e if not current_weight else np.r_[e, current_weight * current_error(runs, data, c, mixing) / 0.04]

    lo, hi = (np.log([FREE[k][i] for k in free]) for i in (1, 2))
    best = None
    for start in KM_STARTS if "km" in free else (None,):
        x0 = np.log([start if k == "km" else FREE[k][0] for k in free])
        fit = least_squares(res, x0, bounds=(lo - 1e-9, hi + 1e-9), diff_step=1e-3, xtol=1e-7, ftol=1e-9)
        best = fit if best is None or fit.cost < best.cost else best
    return make(best.x), 2 * best.cost


# ---------------------------------------------------------------------------------------------------------
# Lower bounds for k_m
# ---------------------------------------------------------------------------------------------------------

SOURCE_CONC = (0.34, 77.0)          # mol/m3, range the paper gives for its model (p. 71)
SOURCE_FLOW = (0.50, 0.75)          # m3/h, flows of the runs (p. 71)


def _positive(**values):
    for name, v in values.items():
        if not (np.all(np.isfinite(v)) and np.all(np.asarray(v) > 0)):
            raise ValueError(f"{name} must be positive and finite, got {v}")


def _fraction(**values):
    for name, v in values.items():
        if not 0 < v < 1:
            raise ValueError(f"{name} must lie between 0 and 1, got {v}")


def _warn_range(conc, flow, area, n_pairs):
    if min(conc) < SOURCE_CONC[0] or max(conc) > SOURCE_CONC[1]:
        warnings.warn(f"concentration outside {SOURCE_CONC} mol/m3, the range of the source", stacklevel=3)
    ref = Config()
    per_area = np.array(SOURCE_FLOW) / (ref.n_pairs * ref.area)
    if not per_area[0] * (1 - 1e-9) <= flow / (n_pairs * area) <= per_area[1] * (1 + 1e-9):
        warnings.warn("flow per membrane area outside the range of the source, "
                      f"{per_area[0]:.3f} to {per_area[1]:.3f} m/h", stacklevel=3)


# codehealth: allow params -- the five quantities of the formula
def removal_per_pass(volume, flow, c_start, c_end, minutes):
    """Mean fraction of the salt that one pass through the stack takes out, from a batch time (Eq. 4 integrated)."""
    return volume * np.log(c_start / c_end) / (flow * minutes / 60)


def transfer_units(removed, mixed=False):
    """Mass transfer units k_m A/((1 - t+) q) that take out the fraction ``removed`` at the limiting current."""
    return removed / (1 - removed) if mixed else -np.log1p(-removed)


def units_from_current(moved, c_tank, c_out, mixing):
    """Mass transfer units k_m A/((1 - t+) q) needed for a current that moves ``moved`` mol per m3 of water.

    The current stays below the local limit, phi j/F <= k_m C/(1 - t+), so units >= moved / <C>. Mixed: <C> = c_out.
    "plug": at the limiting current all along; back diffusion makes the fall of ln C slow down with distance, so <C>
    is at most the logarithmic mean. "plug, any current": only C <= c_tank and the local limit are used.
    """
    if mixing == "mixed":
        return moved / c_out
    if mixing == "plug":
        return moved * np.log(c_tank / c_out) / (c_tank - c_out)
    if mixing == "plug, any current":
        return np.log(c_tank / c_out) + (moved - (c_tank - c_out)) / c_tank
    raise ValueError("mixing must be 'mixed', 'plug' or 'plug, any current'")


# codehealth: allow params -- keyword-only inputs of a user function
def mean_current_shown(c_tank, removal, flow, area, n_pairs, phi):
    """Mean current density F q C x/(phi A), A/m2, that carries the salt which one pass removes from water of ``c_tank``."""
    return F * flow / 3600 / (n_pairs * area) * c_tank * removal / phi


# codehealth: allow params -- keyword-only inputs of a user function
def floor_from_time(*, area, n_pairs, volume, flow, t_plus, c_start, c_end, minutes, phi):
    """Lower bound for the mass transfer coefficient from one batch time, and the mean current that the stack has shown.

    Parameters
    ----------
    area, n_pairs : membrane area of one cell pair (m2) and number of cell pairs.
    volume, flow : diluate tank (m3) and flow of the diluate through the whole stack (m3/h).
    t_plus : transport number of the cation in the water. The membrane with the larger 1 - t sets the bound.
    c_start, c_end : salt in the diluate tank at the start and at the end (mol/m3).
    minutes : measured batch time.
    phi : current efficiency; it enters the current shown only, not the bound.

    Returns
    -------
    dict with ``km`` (m/s), ``removal`` (mean fraction removed per pass) and ``j_shown_start``, ``j_shown_end``
    (A/m2): the mean current density F q C x/(phi A) that carries the salt which one pass was seen to remove, with
    q the flow of one channel, A the membrane area of a cell pair, x the removal and C the water in the tank at the
    start or at the end. The highest mean current of the channel is at least this; in plug flow the outlet can be at its
    limit below it, and the current at the voltage of the run can be lower.
    Back diffusion is left out, which lowers it.

    Raises
    ------
    ValueError
        For an input on the wrong side, or when the time is shorter than one pass per tank volume allows.
    """
    _positive(area=area, n_pairs=n_pairs, volume=volume, flow=flow, c_start=c_start, c_end=c_end, minutes=minutes)
    _fraction(t_plus=t_plus)
    if not 0 < phi <= 1:
        raise ValueError(f"phi must lie between 0 and 1, got {phi}")
    if c_end >= c_start:
        raise ValueError("c_end must be lower than c_start: the diluate loses salt")
    x = removal_per_pass(volume, flow, c_start, c_end, minutes)
    if x >= 1:
        raise ValueError(f"the batch time asks for a removal of {x:.2f} per pass; check the time, the flow and the volume")
    _warn_range((c_start, c_end), flow, area, n_pairs)
    t = max(t_plus, 1 - t_plus)
    km = t * flow / 3600 / (n_pairs * area) * transfer_units(x)
    shown = [mean_current_shown(c, x, flow, area, n_pairs, phi) for c in (c_start, c_end)]
    return {"km": km, "removal": x, "j_shown_start": shown[0], "j_shown_end": shown[1]}


# codehealth: allow params -- keyword-only inputs of a user function
def floor_from_current(*, j, c_tank, decay, area, n_pairs, volume, flow, t_plus, phi, mixing):
    """Lower bound for the mass transfer coefficient from a current measured late in a batch.

    Parameters
    ----------
    j : measured mean current density, A/m2 of membrane area of one cell pair.
    c_tank : salt in the diluate tank at that time, mol/m3.
    decay : -d ln(c_tank)/dt at that time, 1/h, from the measured fall of the salt.
    area, n_pairs, volume, flow, t_plus : as in :func:`floor_from_time`.
    phi : fraction of the current that carries salt. No default: the bound falls with it.
    mixing : "mixed" (each channel is one mixed cell), "plug" (plug flow, the channel at its limiting current all
        along), or "plug, any current" (plug flow with any distribution of the current; a weaker bound).

    Returns
    -------
    dict with ``km`` (m/s), ``c_out`` (outlet, mol/m3) and ``carried``: salt moved by the current over salt that
    enters the channel. Above 1, back diffusion has to supply the rest.
    """
    _positive(j=j, c_tank=c_tank, decay=decay, area=area, n_pairs=n_pairs, volume=volume, flow=flow)
    _fraction(t_plus=t_plus)
    if not 0 < phi <= 1:
        raise ValueError(f"phi must lie between 0 and 1, got {phi}")
    removed = volume / flow * decay
    if removed >= 1:
        raise ValueError(f"the fall of the salt asks for a removal of {removed:.2f} per pass; check decay, flow and volume")
    q = flow / 3600 / (n_pairs * area)                  # m/s, flow of one channel over its membrane area
    c_out = c_tank * (1 - removed)
    _warn_range((c_tank, c_out), flow, area, n_pairs)
    moved = phi * j / F / q                             # mol/m3, salt moved by the current per volume of water
    if moved < (c_tank - c_out) * (1 - 1e-3):
        raise ValueError("the current moves less salt than the tank loses; check j, phi and decay")
    units = units_from_current(moved, c_tank, c_out, mixing)
    return {"km": max(t_plus, 1 - t_plus) * q * units, "c_out": c_out, "carried": moved / c_tank}


# codehealth: allow params -- options of the reading-error scan
def current_floors(data, cfg, last=4, dj=0.0, points=2):
    """Floors from the current of run 1 at the last ``points`` symbols of Fig. 6a; decay from a line through ``last``."""
    hours, ppm = data.chloride[0]
    decay = -np.polyfit(hours[-last:], np.log(ppm[-last:]), 1)[0]
    out = {"decay": decay, "hours": hours[-points:]}
    for mixing in ("mixed", "plug", "plug, any current"):
        r = [floor_from_current(j=float(data.current_at(h)) + dj, c_tank=c / PPM, decay=decay, area=cfg.area, n_pairs=cfg.n_pairs,
                                volume=cfg.v_dil, flow=0.75, t_plus=cfg.t_plus, phi=cfg.phi, mixing=mixing)
             for h, c in zip(hours[-points:], ppm[-points:])]
        out[mixing] = np.array([v["km"] for v in r])
        out["carried"] = np.array([v["carried"] for v in r])
    return out


# ---------------------------------------------------------------------------------------------------------
# Open channel without a spacer (2-D, pymrm)
# ---------------------------------------------------------------------------------------------------------

def open_channel(flow, cfg, n, ratio=None):
    """Salt removed per pass by a laminar channel of the printed gap at its limiting current.

    Solves 6 y (1 - y) dc/dz = d2c/dy2 with z = D A x/(q L), on ``n`` by ``n`` cells: c = 1 at the inlet, c = 0 at the
    cation membrane (y = 0), and at the anion membrane (y = 1) an outward flux of ``ratio`` times that at the cation
    membrane, t+/(1 - t+) by default.
    """
    ratio = cfg.t_plus / (1 - cfg.t_plus) if ratio is None else ratio
    length = cfg.d_salt * cfg.area / (flow / 3600 / cfg.n_pairs * cfg.gap)
    z_f = length * np.linspace(0, 1, n + 1) ** 3                                  # fine at the inlet
    y_f = 0.5 * (1 + np.tanh(2 * np.linspace(-1, 1, n + 1)) / np.tanh(2.0))       # fine at both membranes
    y_c = 0.5 * (y_f[1:] + y_f[:-1])
    shape = (n, n)
    vel = np.diff(3 * y_f ** 2 - 2 * y_f ** 3) / np.diff(y_f)                     # cell means, so the flow is exact
    conv, conv_in = construct_convflux_upwind(shape, z_f, None, ({"a": 0, "b": 1, "d": 1.0}, {"outflow": True}),   # c = 1; outflow
                                              np.broadcast_to(vel, (n + 1, n)).copy(), axis=0)
    # y = 0: c = 0. y = 1: dc/dy = 0 here; the outward flux is added below
    grad, _ = construct_grad(shape, y_f, y_c, ({"a": 0, "b": 1, "d": 0.0}, {"a": 1, "b": 0, "d": 0.0}), axis=1)
    tie = np.zeros((n + 1, n + 1))                                                # faces of one row of cells, y = 0 first
    tie[-1, 0] = -ratio
    diff = -grad
    diff = diff + kron(eye_array(n), tie, format="csc") @ diff      # flux along +y at y = 1 = ratio times the outward (-y) flux at y = 0
    mat = csc_array(construct_div(shape, z_f, axis=0) @ conv + construct_div(shape, y_f, axis=1) @ diff)
    rhs = construct_div(shape, z_f, axis=0) @ conv_in
    c = splu(mat).solve(-np.asarray(rhs.todense() if hasattr(rhs, "todense") else rhs).ravel()).reshape(shape)
    return 1 - float(np.sum(c[-1] * vel * np.diff(y_f)))      # outflow outlet: the face carries the last cell


# ---------------------------------------------------------------------------------------------------------
# The studies of the page: each returns {claim name: value} for one Case, so the break table reruns the same code
# ---------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Case:
    """Choices of the page; the break table changes one at a time."""

    cfg: Config = Config()
    mixing: object = 1                  # flow pattern of the paper
    k_low: float = 1e-4                 # m/s, lower end of the plateau
    k_high: float = 1e-2                # m/s, "no polarisation"
    k_pair: float = 7e-5                # m/s, partner of the paper's value in the refitted pair
    k_profile: tuple = (5e-5, 7e-5, 1e-4, 2e-4, 0.77e-3, 3e-3, 1e-2)
    pair_free: tuple = ("membranes", "spacer")
    k_plug: float = 0.0                 # m/s, 0: fitted
    floor_mixed: bool = False           # use the mixed-cell form for the bound from the time
    share_at: str = "outlet"            # "tank": local current of the outlet over the limit of the tank water
    step: tuple = (60.0, 80.0)          # V
    ratio_page: float = 2 / 3           # flux ratio of the two walls of the open channel (page's route)
    levels: tuple = (10, 20, 40)        # cells of the order study
    order_of: str = "times"             # "pairs": times already extrapolated from n and 2n cells
    single: bool = False                # plug flow from 20 cells without extrapolation in the route gap
    volume: float = 1.0                 # factor on the compartment volume in the full balances
    maxfev: int = 60                    # newton iterations allowed in the solver count
    last: int = 4                       # symbols in the line that gives the fall of the salt
    misread: float = 1.0                # factor on the digitised chloride and current in the study of the printed data
    limit_volts: float = 4000.0         # V, stands for "any voltage" in the check of the closed form
    shown_local: bool = False           # the local limit at the tank water in place of the mean current shown


# Scan of the voltage step: ranges (CHOSEN) of k_m, factors on membranes, spacer, back diffusion, and efficiency
SCAN = {"km": (3e-5, 1e-3), "membranes": (0.25, 1.2), "spacer": (1.0, 1.6), "phi": (0.8, 1.0), "back": (0.5, 2.0)}
SCAN_FLOWS = (0.5, 0.75, 1.5)       # m3/h; the manufacturer recommends 0.5 to 1.5 (p. 71)
SLOW_FLOWS = (0.1, 0.25)            # m3/h, below that range
SCAN_MIXING = (1, 2, 4, PLUG)
SCAN_CASES = 100                    # per flow and mixing
END_WATER = (5.64, 34.22 + 3 * (34.22 - 5.64))      # mol/m3, tanks at the end of a batch from 34.22 mM


# codehealth: allow params -- state and step
def voltage_step(cfg, mixing, flow, water, step):
    """Relative rise of the current for a voltage step at fixed water, and the shares at the higher voltage.

    Returns ``(rise, share, use)``: ``share`` at the outlet water, ``use`` = mean current over the highest mean
    current of this flow.
    """
    m = np.broadcast(cfg.km, np.atleast_2d(np.asarray(flow, float)).T, np.atleast_2d(np.asarray(water[0], float)).T).size
    c_dil, c_conc, flow = (np.broadcast_to(v, m).astype(float) for v in (water[0], water[1], flow))
    low, high = (channel(c_dil, c_conc, v, flow, cfg, mixing) for v in step)
    top = highest_current(c_dil[:, None], c_conc[:, None], flow[:, None], cfg, mixing)[:, 0]
    return high["j"] / low["j"] - 1, high["share"], high["j"] / top


# codehealth: allow params -- state and step
def voltage_step_now(cfg, flow, water, step):
    """Relative rise of the current of one mixed channel directly after the step, while it still holds the water of ``step[0]``."""
    m = np.broadcast(cfg.km, np.atleast_2d(np.asarray(flow, float)).T, np.atleast_2d(np.asarray(water[0], float)).T).size
    c_dil, c_conc, flow = (np.broadcast_to(v, m).astype(float) for v in (water[0], water[1], flow))
    low = cells_in_series(c_dil, c_conc, step[0], flow, cfg, 1)
    out = low["out"][:, None]
    per_pair = (step[1] - cfg.e_el) / cfg.n_pairs
    return local_current(out, (c_dil + c_conc)[:, None] - out, per_pair, cfg)[0][:, 0] / low["j"] - 1


# codehealth: allow params -- ranges of the scan
def step_scan(ranges=SCAN, flows=SCAN_FLOWS, water=END_WATER, step=(60.0, 80.0), seed=7, base=Config()):
    """Voltage step over random descriptions of the stack; arrays (rise, share, use, flow)."""
    rng = np.random.default_rng(seed)
    rows = []
    for flow in flows:
        for mixing in SCAN_MIXING:
            draw = {k: rng.uniform(*v, size=(SCAN_CASES, 1)) for k, v in ranges.items() if k != "km"}
            draw["km"] = np.exp(rng.uniform(*np.log(ranges["km"]), size=(SCAN_CASES, 1)))
            rows.append(np.vstack([*voltage_step(replace(base, **draw), mixing, flow, water, step), np.full(SCAN_CASES, flow)]))
    return np.hstack(rows)


class Page:
    """Runs, digitised data and the studies of the page."""

    # codehealth: allow params -- the digitised data sets
    def __init__(self, runs, data, table, lines, conc_line, last_symbol):
        self.runs, self.data, self.table = runs, data, table
        self.lines, self.conc_line, self.last_symbol = lines, conc_line, last_symbol
        self._fits = {}

    # -- shared pieces ------------------------------------------------------------------------------------

    def fit(self, cfg, mixing, free, weight=0.0):
        """:func:`refit`, solved once per description."""
        if "km" in free:
            cfg = replace(cfg, km=Config.km)        # the start of the fit does not depend on it
        key = (cfg, mixing, free, weight)
        if key not in self._fits:
            self._fits[key] = refit(self.runs, self.data, cfg, mixing, free, weight)
        return self._fits[key]

    def score(self, cfg, mixing):
        """rms of the chloride in the diluate tank over the 46 free symbols, ppm."""
        return rms(np.concatenate(chloride_error(self.runs, self.data, cfg, mixing)))

    def start_share(self, cfg, mixing, at="outlet"):
        """Share of the limiting current at the start of run 1."""
        r = self.runs[0]
        res = channel(r.c_dil, r.c_conc, r.volts, r.flow, cfg, mixing)
        share = float(res["share"][0])
        return share * float(res["out"][0]) / r.c_dil if at == "tank" else share

    def plug_fit(self, case):
        """Plug flow with the printed inputs and k_m fitted to the chloride symbols (or set by the case)."""
        if case.k_plug:
            return replace(case.cfg, km=case.k_plug)
        return self.fit(case.cfg, PLUG, ("km",))[0]

    def pair(self, case):
        """Mixed channels with membranes and spacer refitted at two values of k_m."""
        return tuple(self.fit(replace(case.cfg, km=k), case.mixing, case.pair_free)[0] if case.pair_free
                     else replace(case.cfg, km=k) for k in (case.k_pair, case.cfg.km))

    def descriptions(self, case):
        """The descriptions compared on the page: name -> (Config, mixing)."""
        low, high = self.pair(case)
        plug = self.plug_fit(case)
        c = case.cfg
        return {"A": (c, case.mixing), "A low": (replace(c, km=case.k_low), case.mixing),
                "M low": (low, case.mixing), "M high": (high, case.mixing), "B": (plug, PLUG),
                "E": (self.fit(c, PLUG, ("km", "membranes"))[0], PLUG),
                "F": (self.fit(c, PLUG, ("membranes",))[0], PLUG), "G": (replace(c, km=case.k_high), 2)}

    # -- studies ------------------------------------------------------------------------------------------

    def published(self, case):
        """The published stack: Table 2 and the drawn lines."""
        cfg, tab, out = case.cfg, self.table, {}
        t = run_times(self.runs, cfg, case.mixing)
        dev = t / tab["time_calculated_min"] - 1
        conc = np.array([full_balances(r, cfg)[1] for r in self.runs])
        cdev = conc / tab["concentrate_calculated_ppm"] - 1
        for i in range(4):
            out[f"c1_time_run{i + 1}"] = t[i]
            out[f"c1_dev_run{i + 1}"] = dev[i]
        out["c1_worst"] = np.max(np.abs(dev))
        out["c2_worst"] = np.max(np.abs(cdev[:3]))
        out["c2_run4_ppm"] = conc[3]
        out["lines_rms_A"] = rms(self.line_gap(cfg, case.mixing))
        out["rms_A"] = self.score(cfg, case.mixing)
        return out

    def line_gap(self, cfg, mixing):
        """Computed minus drawn chloride at the nodes of the drawn diluate lines, all runs."""
        return np.concatenate([b.ppm(t[1:]) - c[1:] for b, (t, c) in zip(batches(self.runs, cfg, mixing), self.lines)])

    def paper_error(self):
        """Drawn diluate lines minus measured chloride at the 46 free symbols, ppm."""
        return np.concatenate([PchipInterpolator(*ln)(t) - c for ln, (t, c) in zip(self.lines, self.data.chloride)])

    def printed(self, case):
        """What the paper's own numbers say about each other: times, salt and charge, energies."""
        out, tab = {}, self.table
        salt = []
        for i, r in enumerate(self.runs):
            t, ppm = self.lines[i]
            out[f"line_time_run{i + 1}"] = 60 * float(np.interp(-np.log(C_END * PPM), -np.log(case.misread * ppm), t))
            t, ppm = self.data.chloride[i]
            out[f"symbol_time_run{i + 1}"] = 60 * float(np.interp(-np.log(C_END * PPM), -np.log(case.misread * ppm), t))
            salt.append((case.misread * r.c_dil - C_END) * F / (1e3 * tab["charge_measured_kC_m3"][i]) / case.cfg.n_pairs)
            out[f"salt_per_charge_run{i + 1}"] = salt[-1]
        hours = np.linspace(0, tab["time_measured_min"][0] / 60, 2001)
        amp = case.misread * self.data.current_at(hours) * case.cfg.area
        out["charge_fig5"] = 3.6 * np.sum((amp[1:] + amp[:-1]) / 2) * (hours[1] - hours[0]) / case.cfg.v_dil
        out["energy_run4"] = tab["voltage_V"][3] * tab["charge_measured_kC_m3"][3] / 3.6
        out["time_gap_run3"] = tab["time_calculated_min"][2] / tab["time_measured_min"][2] - 1
        t, ppm = self.conc_line
        out["line_concentrate_run4"] = case.misread * float(np.interp(out["line_time_run4"] / 60, t, ppm))
        out["paper_rms"] = rms(self.paper_error() if case.misread == 1 else np.concatenate(
            [PchipInterpolator(*ln)(t) - case.misread * c for ln, (t, c) in zip(self.lines, self.data.chloride)]))
        return out

    def readings(self, case):
        """Steps the paper leaves open, in the paper's model: (label, worst deviation of a time, line rms, start current)."""
        c, rows = case.cfg, []
        for label, cfg in (("the page", c), ("conductivity 0.0110", replace(c, lam0=0.0110)), ("conductivity 0.0117", replace(c, lam0=0.0117)),
                           ("activity coefficients 1", replace(c, act=0.0)), ("electrodes take 1 V", replace(c, e_el=1.0)),
                           ("electrodes take 3 V", replace(c, e_el=3.0)), ("signs of Eq. 5 as printed", replace(c, e_el=-1.5)),
                           ("area 0.555 m2", replace(c, area=0.555))):
            t = run_times(self.runs, cfg, case.mixing)
            r = self.runs[0]
            low, high = (run_times(self.runs, replace(cfg, km=k), case.mixing) for k in (case.k_low, case.k_high))
            rows.append({"label": label, "times": t, "dev": t / self.table["time_calculated_min"] - 1, "lines": rms(self.line_gap(cfg, case.mixing)),
                         "j0": channel(r.c_dil, r.c_conc, r.volts, r.flow, cfg, case.mixing)["j"][0] / 10,
                         "plateau": np.max(low / high - 1), "share": self.start_share(cfg, case.mixing),
                         "share_low": self.start_share(replace(cfg, km=case.k_low), case.mixing)})
        return rows

    def reading_claims(self, case):
        """Numbers of :meth:`readings` that the text uses."""
        rows = {r["label"]: r for r in self.readings(case)}
        sign, seven = rows["signs of Eq. 5 as printed"], [r for k, r in rows.items() if k != "area 0.555 m2"]
        return {"read_sign_lines": sign["lines"], "read_area_run1": rows["area 0.555 m2"]["times"][0],
                "read_plateau_max": max(r["plateau"] for r in seven), "read_share_low_min": min(r["share_low"] for r in seven),
                "read_share_low_max": max(r["share_low"] for r in seven), "read_share_max": max(r["share"] for r in seven),
                "read_run3_max": max(abs(r["dev"][2]) for r in seven), "read_over10": int(sum(abs(r["dev"][2]) > 0.10 for r in seven))}

    def survive(self, case):
        """Plug flow with k_m refitted after one other input is changed."""
        out, none = {}, 0
        for tag, kw in (("mem09", {"membranes": 0.9 * case.cfg.membranes}), ("mem11", {"membranes": 1.1 * case.cfg.membranes}), ("spacer113", {"spacer": 1.13}),
                        ("back19", {"back": 1.9}), ("phi086", {"phi": 0.86})):
            cfg = self.fit(replace(case.cfg, **kw), PLUG, ("km",))[0]
            out[f"surv_km_{tag}"], out[f"surv_rms_{tag}"] = cfg.km, self.score(cfg, PLUG)
            none += cfg.km > 0.9 * FREE["km"][2]
        out["surv_none"] = int(none)
        return out

    def with_last_symbol(self, case):
        """Scores with the last diluate symbol of run 4, which touches the axis, as a 47th point."""
        t, ppm = self.data.chloride[3]
        data = Measured((*self.data.chloride[:3], (np.r_[t, self.last_symbol[0]], np.r_[ppm, self.last_symbol[1]])), self.data.current)
        d = self.descriptions(case)
        return {"rms47_" + k: rms(np.concatenate(chloride_error(self.runs, data, *d[k]))) for k in ("A", "B")}

    def plateau(self, case):
        """Batch times and chloride score against k_m."""
        out = {}
        for name, mixing in (("mixed", case.mixing), ("two", 2), ("plug", PLUG)):
            low, high, more = (run_times(self.runs, replace(case.cfg, km=k), mixing) for k in (case.k_low, case.k_high, 1.0))
            out[f"c3_{name}"] = np.max(low / high - 1)
            if name == "mixed":
                out["c3_beyond"] = np.max(high / more - 1)
        score = np.array([self.score(replace(case.cfg, km=k), case.mixing) for k in case.k_profile])
        out["c4_rises"] = int(np.sum(np.diff(score) > 0))
        out["c4_margin"] = np.min(np.abs(np.diff(score)))
        out["rms_low"] = score[2]
        return out

    def shares(self, case):
        """Distance to the limiting current in the paper's model with two values of k_m."""
        out, r = {}, self.runs[0]
        for name, cfg in (("A", case.cfg), ("low", replace(case.cfg, km=case.k_low))):
            b = batches(self.runs, cfg, case.mixing)[0]
            c = np.array([r.c_dil, C_END])
            res = channel(c, r.concentrate(c, cfg), r.volts, r.flow, cfg, case.mixing)
            top = highest_current(c, r.concentrate(c, cfg), r.flow, cfg, case.mixing)
            out[f"c7_{name}"] = self.start_share(cfg, case.mixing, case.share_at)
            out[f"c7_{name}_end"] = res["share"][1]
            out[f"c7_{name}_use"], out[f"c7_{name}_use_end"] = res["j"] / top
            out[f"c7_{name}_time"] = b.time()
        out["c7_A_room"] = 1 / out["c7_A_use"]
        return out

    def refitted_pair(self, case):
        """Two descriptions with mixed channels that fit equally well."""
        low, high = self.pair(case)
        t = [run_times(self.runs, c, case.mixing) for c in (low, high)]
        s = [self.start_share(c, case.mixing) for c in (low, high)]
        e = [self.score(c, case.mixing) for c in (low, high)]
        j = [rms(current_error(self.runs, self.data, c, case.mixing)) for c in (low, high)]
        return {"c6_times": np.max(np.abs(t[0] / t[1] - 1)), "c6_rms": max(e), "c6_current": max(j), "c6_ratio": s[0] / s[1],
                "c6_share_low": s[0], "c6_share_high": s[1], "c6_rms_low": e[0], "c6_rms_high": e[1],
                "c6_run3_low": t[0][2], "c6_run3_high": t[1][2],
                "c6_membranes_low": low.membranes, "c6_spacer_low": low.spacer,
                "c6_membranes_high": high.membranes, "c6_spacer_high": high.spacer}

    def plug_fits(self, case):
        """Plug flow with the printed inputs: the chloride curves give a k_m."""
        d = self.descriptions(case)
        b, e = d["B"][0], d["E"][0]
        t = self.table["time_measured_min"]
        fit = least_squares(lambda x: run_times(self.runs, replace(case.cfg, km=np.exp(x[0])), PLUG) / t - 1, [np.log(3.3e-5)], diff_step=1e-3)
        return {"c5_km": b.km, "c5_rms": self.score(b, PLUG), "c5_ratio": self.score(b, PLUG) / rms(self.paper_error()),
                "c5_rms_high": self.score(replace(case.cfg, km=case.k_high), PLUG), "c5_km_times": float(np.exp(fit.x[0])),
                "c5_share": self.start_share(b, PLUG), "e_km": e.km, "e_membranes": e.membranes, "e_rms": self.score(e, PLUG),
                "e_time_run1": run_times(self.runs, e, PLUG)[0], "e_rms_high": self.fit_score(case.cfg, PLUG),
                "run3_least": run_times(self.runs, replace(case.cfg, km=case.k_high), PLUG)[2],
                "run3_printed_least": run_times(self.runs, replace(case.cfg, km=case.k_high, e_el=-1.5), PLUG)[2],
                "run3_printed_mixed": run_times(self.runs, replace(case.cfg, e_el=-1.5), case.mixing)[2],
                "f_rms": self.score(*d["F"]), "g_rms": self.score(*d["G"])}

    def fit_score(self, cfg, mixing):
        """Score with the membranes refitted at the k_m of ``cfg``."""
        return self.score(self.fit(cfg, mixing, ("membranes", "spacer"))[0], mixing)

    def joint(self, case):
        """Chloride of four runs plus the current of run 1, membranes and spacer refitted at each k_m."""
        out = {}
        for name, k, mixing in (("mixed_53", 5.3e-5, case.mixing), ("mixed_70", 7e-5, case.mixing), ("mixed_770", 0.77e-3, case.mixing),
                                ("plug_34", 3.38e-5, PLUG), ("plug_770", 0.77e-3, PLUG)):
            out["joint_" + name] = self.fit(replace(case.cfg, km=k), mixing, ("membranes", "spacer"), 1.0)[1]
        return out

    def voltage(self, case):
        """Run 1 against run 2, and the current after a voltage step at the end of a batch."""
        d, out = self.descriptions(case), {}
        for name in ("A", "A low", "M low", "M high", "B"):
            t = run_times(self.runs, *d[name])
            out["c8_" + name.replace(" ", "_")] = t[0] / t[1] - 1
        t = self.table
        out["c8_measured"] = t["time_measured_min"][0] / t["time_measured_min"][1] - 1
        out["c8_calculated"] = t["time_calculated_min"][0] / t["time_calculated_min"][1] - 1
        rise, share = [], []
        for name, (cfg, mixing) in d.items():
            a, b, _ = voltage_step(cfg, mixing, 0.75, END_WATER, case.step)
            if case.share_at == "tank":
                res = channel(*END_WATER, case.step[1], 0.75, cfg, mixing)
                b = b * res["out"] / END_WATER[0]
            rise.append(a[0])
            share.append(b[0])
            out["step_" + name.replace(" ", "_")], out["step_share_" + name.replace(" ", "_")] = a[0], b[0]
        rise, share = np.array(rise), np.array(share)
        flat, steep = rise < 0.05, rise > 0.10
        out["c9_flat_n"], out["c9_steep_n"] = int(flat.sum()), int(steep.sum())
        out["c9_flat_min"] = share[flat].min() if flat.any() else np.nan
        out["c9_steep_min"], out["c9_steep_max"] = (share[steep].min(), share[steep].max()) if steep.any() else (np.nan, np.nan)
        return out

    def scan(self, case):
        """The voltage step over 1200 random descriptions."""
        rise, share, use, _ = step_scan(step=case.step)
        flat = rise < 0.05
        far = share < 0.99
        slow = step_scan(flows=SLOW_FLOWS, step=case.step, seed=5)
        dry = slow[0] < 0.05
        thin = step_scan(step=case.step, seed=12, base=replace(case.cfg, gap=0.5 * case.cfg.gap))
        lean = thin[0] < 0.05
        return {"thin_flat": int(lean.sum()), "thin_margin": np.min(np.abs(thin[0] - 0.05)),
                "thin_min_share": thin[1][lean].min(), "thin_min_use": thin[2][lean].min(),
                "slow_flat": int(dry.sum()), "slow_min_share": slow[1][dry].min(), "slow_min_use": slow[2][dry].min(),
                "scan_margin": np.min(np.abs(rise - 0.05)), "slow_margin": np.min(np.abs(slow[0] - 0.05)),
                "scan_flat": int(flat.sum()), "scan_min_share": share[flat].min(), "scan_min_use": use[flat].min(),
                "scan_steep_min": share[rise > 0.10].min(initial=1.0), "scan_steep_max": share[rise > 0.10].max(initial=0.0),
                "scan_far_rise": rise[far].min()}

    def current(self, case):
        """Current of run 1 at equal tank concentration, and the bound for k_m that it gives."""
        d, out = self.descriptions(case), {}
        hours, ppm = self.data.chloride[0]
        c, j = ppm / PPM, self.data.current_at(hours)
        for name, (cfg, mixing) in d.items():
            tag = name.replace(" ", "_")
            out["cur_rms_" + tag] = rms(current_error(self.runs, self.data, cfg, mixing))
            out["cur_top184_" + tag], out["cur_top200_" + tag] = (
                highest_current(c, self.runs[0].concentrate(c, cfg), 0.75, cfg, mixing) / j - 1)[-2:]
        out["c10_A_worst"] = np.max(np.abs(current_error(self.runs, self.data, *d["A"])))
        out["c10_B_least"] = max(out["cur_top184_B"], out["cur_top200_B"])
        out["c10_A_worst_printed"] = np.max(np.abs(current_error(self.runs, self.data, replace(d["A"][0], e_el=-1.5), d["A"][1])))
        f = current_floors(self.data, case.cfg, last=case.last)
        out["c18_decay"] = f["decay"]
        for tag, key in (("mixed", "mixed"), ("plug", "plug"), ("any", "plug, any current")):
            out[f"c18_{tag}_184"], out[f"c18_{tag}_200"] = f[key]
            out[f"c18_{tag}_low"] = np.max(self.lowest_floor(case.cfg, key))
        out["c18_carried_184"], out["c18_carried_200"] = f["carried"]
        out["c18_mixed_min"], out["c18_plug_min"], out["c18_any_min"] = (f[k].min() for k in ("mixed", "plug", "plug, any current"))
        out["c18_phi_plug"] = case.cfg.phi * d["B"][0].km / f["plug"].max()       # efficiency at which B meets the bound
        roots = find_roots(lambda p: current_floors(self.data, replace(case.cfg, phi=p), last=case.last)["plug, any current"].max() - d["B"][0].km,
                           0.5, 1.0, n_scan=11)["roots"]         # the general form is not proportional to the efficiency
        out["c18_phi_any"] = roots[0] if len(roots) == 1 else np.nan      # nan: no crossing between 0.5 and 1
        return out

    def lowest_floor(self, cfg, key):
        """Smallest floor at each of the two last symbols over the reading errors and 3, 4 or 5 symbols in the line."""
        hours, ppm = self.data.chloride[0]
        low = np.full(2, np.inf)
        for corner in np.ndindex(2, 2, 2, 2, 2):
            shifted = ppm.copy()
            shifted[-5:] += 3.0 * (2 * np.array(corner) - 1)
            data = Measured(((hours, shifted),), self.data.current)
            for last in (3, 4, 5):
                low = np.minimum(low, current_floors(data, cfg, last=last, dj=-0.2)[key])
        return low

    def floors(self, case):
        """Bound for k_m from the batch times, applied to the measured runs and to the page's own batches."""
        c, out, tab = case.cfg, {}, self.table

        def floor(run, minutes):
            x = removal_per_pass(c.v_dil, run.flow, run.c_dil, C_END, minutes)
            return (1 - c.t_plus) * run.flow / 3600 / (c.n_pairs * c.area) * transfer_units(x, case.floor_mixed)

        for i, r in enumerate(self.runs):
            out[f"c11_floor_run{i + 1}"] = floor(r, tab["time_measured_min"][i])
        out["c11_times_paper"] = 0.77e-3 / out["c11_floor_run1"]
        b = [floor(r, t) / cfg.km for cfg, mixing in self.descriptions(case).values()
             for r, t in zip(self.runs, run_times(self.runs, cfg, mixing))]
        out["c11_cases"], out["c11_worst"] = len(b), max(b)
        out["c11_symbols"] = floor(self.runs[0], self.symbol_time(0))
        out["c11_removal"] = removal_per_pass(c.v_dil, 0.75, self.runs[0].c_dil, C_END, tab["time_measured_min"][0])
        out["c11_anion"] = out["c11_floor_run1"] * c.t_plus / (1 - c.t_plus)
        return out

    def symbol_time(self, i):
        """Minutes at which the diluate symbols of run ``i`` pass 200 ppm (straight line in the logarithm)."""
        t, ppm = self.data.chloride[i]
        return 60 * float(np.interp(-np.log(C_END * PPM), -np.log(ppm), t))

    def shown(self, case):
        """Mean current shown by the batch time of run 1, and its test against the highest mean current of computed stacks."""
        c, out = case.cfg, {}
        t = max(c.t_plus, 1 - c.t_plus)

        def current(run, minutes, cfg, flow):
            r = floor_from_time(area=cfg.area, n_pairs=cfg.n_pairs, volume=cfg.v_dil, flow=flow, t_plus=cfg.t_plus,
                                c_start=run.c_dil, c_end=C_END, minutes=minutes, phi=cfg.phi)
            if case.shown_local:                                    # the local limit at the tank water
                return tuple(F * r["km"] * w / (cfg.phi * t) for w in (run.c_dil, C_END))
            return r["j_shown_start"], r["j_shown_end"]

        for i, run in enumerate(self.runs):
            out[f"shown_start_run{i + 1}"] = current(run, self.table["time_measured_min"][i], c, run.flow)[0]
        out["c19_shown_start"], out["c19_shown_end"] = current(self.runs[0], self.table["time_measured_min"][0], c, 0.75)
        ratios, skipped = [], 0
        base = self.runs[0]
        out["c19_cap"] = float(highest_current(base.c_dil, base.c_conc, 0.75, replace(c, km=1.0)))     # all salt that enters
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # a flow of 0.1 m3/h is outside the range of the runs, on purpose
            for km, mixing, flow, gap, volts in product((3e-5, 1e-4, 0.77e-3), (1, PLUG), (0.1, 0.75, 1.5), (0.3e-3, 0.6e-3), (40.0, 80.0)):
                cfg = replace(c, km=km, gap=gap)
                run = Run(volts, flow, base.c_dil, base.c_conc)
                minutes = run_times((run,), cfg, mixing)[0]
                if not np.isfinite(minutes) or removal_per_pass(cfg.v_dil, flow, run.c_dil, C_END, minutes) >= 1:
                    skipped += 1
                    continue
                top = (highest_current(run.c_dil, run.c_conc, flow, cfg, mixing), highest_current(C_END, run.concentrate(C_END, cfg), flow, cfg, mixing))
                ratios.extend(np.asarray(current(run, minutes, cfg, flow)) / np.asarray(top).ravel())
        out["c19_over_highest"], out["c19_least_over_highest"] = max(ratios), min(ratios)
        out["c19_cases"], out["c19_skipped"] = len(ratios) // 2, skipped
        return out

    def settle(self, case):
        """Reading after a voltage step: the current falls with the tank, and a reading directly after the step is higher."""
        out, run = {}, self.runs[0]
        hours, ppm = self.data.chloride[0]
        decay = -np.polyfit(hours[-4:], np.log(ppm[-4:]), 1)[0] / 60            # 1/min, fall of ln C in the tank
        fall, d = [], self.descriptions(case)
        for name in ("A", "M low", "M high"):
            cfg, mixing = d[name]
            later = C_END * np.exp(-decay)
            j0, j1 = (channel(c, run.concentrate(c, cfg), run.volts, run.flow, cfg, mixing)["j"][0] for c in (C_END, later))
            fall.append(1 - j1 / j0)
        out["c20_fall_min"], out["c20_fall_max"] = min(fall), max(fall)
        rng, gap = np.random.default_rng(11), []
        for flow in (*SLOW_FLOWS, *SCAN_FLOWS):
            draw = {k: rng.uniform(*v, size=(SCAN_CASES, 1)) for k, v in SCAN.items() if k != "km"}
            draw["km"] = np.exp(rng.uniform(*np.log(SCAN["km"]), size=(SCAN_CASES, 1)))
            cfg = replace(case.cfg, **draw)
            rise = voltage_step(cfg, 1, flow, END_WATER, case.step)[0]
            now = voltage_step_now(cfg, flow, END_WATER, case.step)
            gap.extend((now - rise)[rise < 0.05])
        out["c20_now_n"], out["c20_now_gap_min"], out["c20_now_median"] = len(gap), min(gap), float(np.median(gap))
        return out

    def bound_check(self, case):
        """The floor from a current, applied to computed channels with back diffusion: floor over k_m."""
        waters = np.array([34.22, 11.0, 5.64, 3.0, 2.0])
        conc = 34.22 + 3 * (34.22 - waters)
        ratios = {"mixed": [], "plug": [], "any": [], "cells": [], "unequal": []}
        for km, back, volts in product((3e-5, 5e-5, 1e-4, 0.77e-3), (0.0, 1.0, 3.0), (20.0, 80.0, 4000.0)):
            cfg = replace(case.cfg, km=km, back=back)
            s = cfg.area / (0.75 / 3600 / cfg.n_pairs)

            def collect(res, tag, key):
                lost = res["out"] < waters                  # no salt removed: the bound does not apply
                c, o, moved = waters[lost], res["out"][lost], cfg.phi * res["j"][lost] / F * s
                units = units_from_current(moved, c, o, "mixed" if case.floor_mixed else key)
                ratios[tag].extend(units * (1 - cfg.t_plus) / s / km)

            collect(cells_in_series(waters, conc, volts, 0.75, cfg, 1), "mixed", "mixed")
            plug = plug_flow_rk4(waters, conc, volts, 0.75, cfg)
            collect(plug, "plug", "plug")
            collect(plug, "any", "plug, any current")
            for n in (2, 4):                                # whatever distribution: mixed cells in series
                collect(cells_in_series(waters, conc, volts, 0.75, cfg, n), "cells", "plug, any current")
            weights = (0.5, 1.5)                            # channels of unequal flow in parallel, three cells each
            groups = [cells_in_series(waters, conc, volts, 0.75 * w, cfg, 3) for w in weights]
            collect({"j": sum(g["j"] for g in groups) / 2, "out": sum(w * g["out"] for w, g in zip(weights, groups)) / sum(weights)},
                    "unequal", "plug, any current")
        return {**{f"bound_{k}": max(v) for k, v in ratios.items()}, **{f"bound_{k}_n": len(v) for k, v in ratios.items()}}

    def open_slit(self, case, reference):
        """A laminar channel without a spacer; ``reference``: removals of the independent route."""
        out, gap = {}, []
        for flow in (0.75, 0.50):
            v = [open_channel(flow, case.cfg, n, case.ratio_page) for n in (40, 80, 160)]
            limit = 2 * v[2] - v[1]
            out[f"slit_{int(100 * flow)}"] = limit
            out[f"slit_order_{int(100 * flow)}"] = np.log2((v[1] - v[0]) / (v[2] - v[1]))
            gap.append(abs(limit - reference[flow]))
        c = case.cfg
        out["slit_gap"] = max(gap)
        out["slit_km"] = (1 - c.t_plus) * 0.75 / 3600 / (c.n_pairs * c.area) * transfer_units(out["slit_75"])
        out["slit_factor"] = self.floors(case)["c11_floor_run1"] / out["slit_km"]
        return out

    def numerics(self, case):
        """Order in the number of cells, plug flow by a second route, the full balances."""
        out, orders, ref_orders, gap, finest = {}, [], [], [], []
        for km in (case.cfg.km, 3.4e-5):
            cfg = replace(case.cfg, km=km)
            ref = times_from(plug_flow_rk4, self.runs, cfg)
            levels = {n: run_times(self.runs, cfg, n) for n in {*case.levels, *(2 * n for n in case.levels)}}
            t = [levels[n] if case.order_of == "times" else 2 * levels[2 * n] - levels[n] for n in case.levels]
            at = dict(zip(case.levels, t))
            orders += [observed_orders(lambda n, i=i: at[n][i], case.levels)["orders"][0] for i in range(len(self.runs))]
            ref_orders += list(np.log2(np.abs((t[1] - ref) / (t[2] - ref))))
            gap += list(np.abs((run_times(self.runs, cfg, 20 if case.single else PLUG)) / ref - 1))
            finest.append(np.min(np.abs(t[2] - t[1]) / t[2]))
        out["c13_gap"], out["c14_finest"] = max(gap), min(finest)
        out["c14_low"], out["c14_high"] = min(orders), max(orders)
        out["c14_ref_low"], out["c14_ref_high"] = min(ref_orders), max(ref_orders)
        full = np.array([full_balances(r, case.cfg, case.volume)[0] for r in self.runs]) / run_times(self.runs, case.cfg, case.mixing) - 1
        out["c16_low"], out["c16_high"] = full.min(), full.max()
        return out

    def solver(self, case):
        """Newton on the base states: failed solves, and the closed form of the highest current against the solver."""
        failed = 0
        for km in (case.cfg.km, case.k_low, 3.4e-5):
            cfg = replace(case.cfg, km=km)
            for n in (1, 2, 10, 20):
                conc = np.concatenate([np.exp(np.linspace(np.log(r.c_dil), np.log(C_LAST), NODES)) for r in self.runs])
                other = np.concatenate([r.concentrate(conc[i * NODES:(i + 1) * NODES], cfg) for i, r in enumerate(self.runs)])
                state = (conc, other, np.repeat([r.volts for r in self.runs], NODES), np.repeat([r.flow for r in self.runs], NODES), cfg, n)
                failed += not cells_in_series(*state, maxfev=case.maxfev)["success"]
        c = np.array([34.22, 11.0, 5.64, 2.0])
        other = 34.22 + 3 * (34.22 - c)
        gap = [np.max(np.abs(cells_in_series(c, other, case.limit_volts, 0.75, replace(case.cfg, km=km), n)["j"]
                             / highest_current(c, other, 0.75, replace(case.cfg, km=km), n) - 1)) for km in (3.4e-5, 1e-4, 0.77e-3) for n in (1, 2)]
        return {"c17_failed": int(failed), "top_gap": max(gap)}


def check_rows(page):
    """The page's value for every row of data/check_values.csv."""
    cfg, out = Config(), {}
    low, plug = replace(cfg, km=1e-4), replace(cfg, km=3.4e-5)
    out["molar_conductivity_34.22_S_m2_mol"], out["molar_conductivity_5.64_S_m2_mol"] = molar_conductivity(np.array([34.22, 5.64]), cfg)
    out["cell_voltage_j90_at_16_52_km_0.77e-3_V"] = cell_voltage(90.0, 16.0, 52.44, cfg)
    for tag, c in (("0.77e-3", cfg), ("3.4e-5", plug)):
        for name, mixing in (("mixed", 1), ("two_cells", 2), ("plug", PLUG)):
            r = channel(34.22, 34.22, 80.0, 0.75, c, mixing)
            out[f"start_{name}_{tag}_j_A_m2"], out[f"start_{name}_{tag}_Cout_mM"] = r["j"][0], r["out"][0]
    for tag, c, mixing in (("mixed_0.77e-3", cfg, 1), ("mixed_1e-4", low, 1), ("plug_3.4e-5", plug, PLUG)):
        for volts in (80, 120):
            b = batches((Run(volts, 0.75, 34.22, 34.22),), c, mixing)[0]
            out[f"batch_{tag}_{volts}V_min"], out[f"batch_{tag}_{volts}V_kC_m3"] = b.time(), b.charge()
    for tag, c, mixing in (("mixed_0.77e-3", cfg, 1), ("mixed_1e-4", low, 1), ("mixed_1e-2", replace(cfg, km=1e-2), 1), ("plug_3.4e-5", plug, PLUG)):
        for i, t in enumerate(run_times(page.runs, c, mixing)):
            out[f"run{i + 1}_{tag}_min"] = t
    for i, r in enumerate(page.runs):
        out[f"run{i + 1}_full_mixed_min"], out[f"run{i + 1}_full_mixed_concentrate_ppm"] = full_balances(r, cfg)
        minutes = page.table["time_measured_min"][i]
        x = removal_per_pass(cfg.v_dil, r.flow, r.c_dil, C_END, minutes)
        out[f"run{i + 1}_mean_removal_per_pass"] = x
        out[f"run{i + 1}_floor_km_m_s"] = floor_from_time(area=cfg.area, n_pairs=cfg.n_pairs, volume=cfg.v_dil, flow=r.flow, t_plus=cfg.t_plus,
                                                         c_start=r.c_dil, c_end=C_END, minutes=minutes, phi=cfg.phi)["km"]
    out["run1_full_mixed_from_34.22_concentrate_ppm"] = full_balances(Run(80.0, 0.75, 34.22, 34.22), cfg)[1]
    out["share_start_run1_mixed_0.77e-3"] = page.start_share(cfg, 1)
    out["share_start_run1_plug_3.4e-5"] = page.start_share(plug, PLUG)
    for tag, c, mixing in (("mixed_0.77e-3", cfg, 1), ("plug_3.4e-5", plug, PLUG)):
        a, b = (channel(*END_WATER, v, 0.75, c, mixing)["j"][0] for v in (60.0, 80.0))
        out[f"end_{tag}_j60_A_m2"], out[f"end_{tag}_j80_A_m2"], out[f"end_{tag}_ratio_80_60"] = a, b, b / a
    for flow in (0.75, 0.5):
        x = 2 * open_channel(flow, cfg, 160) - open_channel(flow, cfg, 80)
        out[f"open_channel_removal_Q{flow}"] = x
        out[f"open_channel_equivalent_km_Q{flow}"] = (1 - cfg.t_plus) * flow / 3600 / (cfg.n_pairs * cfg.area) * transfer_units(x)
    out["rms_mixed_0.77e-3_ppm"], out["rms_mixed_1e-4_ppm"] = page.score(cfg, 1), page.score(low, 1)
    best = page.fit(cfg, PLUG, ("km",))[0]
    out["rms_plug_3.4e-5_ppm"], out["rms_plug_best_ppm"] = page.score(plug, PLUG), page.score(best, PLUG)
    out["km_best_plug_1e-5_m_s"] = 1e5 * best.km
    return out

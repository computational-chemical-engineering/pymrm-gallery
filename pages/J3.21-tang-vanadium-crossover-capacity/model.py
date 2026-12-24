"""Vanadium crossover in a flow battery: the mixed-tank model of Tang, Bao and Skyllas-Kazacos (2011).

Four concentrations in time (V2+ and V3+ in the negative tank, V4+ and V5+ in the positive one), cycled between two
cell voltages. Route 1, :class:`Cycler`: trapezoidal steps with the time of the half cycle as an unknown, solved by
``pymrm.newton``; it also gives the periodic state in one solve. Route 2, :func:`exact_march`: the balances are linear
with constant coefficients inside a half cycle, so the state is the matrix exponential, summed as a power series, and
only the end time is a root; it takes many coefficient sets at once. Units: mol/L, dm/s, dm2, L, A, V, s; capacity in Ah.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from pymrm import BlockLayout, checks, newton

F, R = 96485.0, 8.314  # C/mol, J/(mol K), as printed (p. 10740)
MEMBRANES = {  # Table 1 (p. 10740): k2, k3, k4, k5 in dm/s, read as diffusion coefficient over thickness
    "CMV": (3.17e-7, 0.716e-7, 2e-7, 1.25e-7),
    "AMV": (3.53e-8, 2.18e-8, 0.91e-8, 2.57e-8),
    "N115": (6.9e-7, 2.54e-7, 5.37e-7, 4.64e-7),
}
TIME_SCALE = 1000.0  # s, scale of the half-cycle time in the Newton system


@dataclass(frozen=True)
class Cell:
    """One cell with its membrane and its operating limits.

    Parameters
    ----------
    k : tuple of float
        Coefficients k2 to k5 of V2+ to V5+ through the membrane, dm/s.
    current, r_cell, area, volume : float
        Current (A), cell resistance (ohm cm2), membrane and electrode area (dm2), volume of each tank (L).
    v_up, v_low : float
        Cell voltage at the end of charge and of discharge, V.
    e0, temp : float
        Formal potential (V) and temperature (K).
    eta : float
        Current efficiency factor on the charging current of the ions named by ``eta_on``.
    start : tuple of float
        c2, c3, c4, c5 at the start, mol/L.
    eta_on : {"negative", "all", "both_ways"}
        Where ``eta`` acts: V2+ and V3+ on charge (the paper); all four ions on charge; V2+ and V3+ on both.
    v5_used, v4_made : float
        V5+ used and V4+ made per V2+ that crosses (reaction 3: 2 and 3).
    v3_made : float
        V3+ made per V4+ that crosses (reaction 7: 2).
    """

    k: tuple
    current: float = 180.0
    r_cell: float = 2.0
    area: float = 30.0
    volume: float = 1.0
    v_up: float = 1.7
    v_low: float = 1.1
    e0: float = 1.4
    temp: float = 298.15
    eta: float = 1.0
    start: tuple = (0.01, 1.99, 1.99, 0.01)
    eta_on: str = "negative"
    v5_used: float = 2.0
    v4_made: float = 3.0
    v3_made: float = 2.0

    def crossover(self, k=None):
        """Matrix of the crossover terms of Eq. 10, 1/s; shape (4, 4), or (n, 4, 4) for ``k`` of shape (4, n)."""
        k2, k3, k4, k5 = np.asarray(self.k if k is None else k, float)
        z = np.zeros_like(k2)
        m = np.array([[-k2, z, -k4, -2 * k5],
                      [z, -k3, self.v3_made * k4, 3 * k5],
                      [self.v4_made * k2, 2 * k3, -k4, z],
                      [-self.v5_used * k2, -k3, z, -k5]])
        return np.moveaxis(m, (0, 1), (-2, -1)) * self.area / self.volume

    def source(self, charge):
        """Rate of the electrode reactions, mol/(L s). Charge makes V2+ and V5+, discharge V3+ and V4+."""
        s = self.current / (F * self.volume) * np.array([1.0, -1.0, -1.0, 1.0]) * (1 if charge else -1)
        if charge or self.eta_on == "both_ways":
            s = s * (np.full(4, self.eta) if self.eta_on == "all" else np.array([self.eta, self.eta, 1.0, 1.0]))
        return s

    def log_ratio(self, charge):
        """ln[c2 c5/(c3 c4)] at the end of a half cycle: Eq. 12 with the resistance added on charge, taken off on discharge."""
        drop = self.current * self.r_cell / (100 * self.area)
        e = self.v_up - drop if charge else self.v_low + drop
        return (e - self.e0) * F / (R * self.temp)


class Cycler:
    """Constant-current cycles with ``m`` implicit steps per half cycle and the half-cycle time as an unknown.

    Parameters
    ----------
    cell : Cell
        Cell and operating limits.
    m : int
        Steps per half cycle.
    tol : float
        Tolerance of ``pymrm.newton``.
    theta : float
        Weight of the new time level: 1/2 trapezoidal (second order), 1 implicit Euler.
    """

    def __init__(self, cell, m=8, tol=1e-12, theta=0.5):
        self.cell, self.m, self.tol, self.theta = cell, m, tol, theta
        self.mat = cell.crossover()
        self.src = np.array([cell.source(True), cell.source(False)])
        self.lim = np.array([cell.log_ratio(True), cell.log_ratio(False)])
        self._half = self._operators(1, False)
        self._whole = self._operators(2, True)

    def _operators(self, halves, closed):
        """Constant matrices: difference in time, and the crossover terms weighted over the old and new level."""
        n = halves * self.m
        old = np.eye(n, k=-1)
        old[0, -1] += closed  # a closed cycle takes its first old state from its last new one
        diff = np.kron(np.eye(n) - old, np.eye(4))
        cross = np.kron(self.theta * np.eye(n) + (1 - self.theta) * old, self.mat)
        layout = BlockLayout({"c": (n, 4), "time": (halves, 1)}, axis=None)
        return layout, diff, cross

    def residual(self, u, halves, c0=None):
        """Residual and exact Jacobian of the half cycles ``halves`` (0 charge, 1 discharge).

        ``c0`` is the state before the first step; None closes the cycle on itself.
        """
        layout, diff, cross = self._half if c0 is not None else self._whole
        m, nc = self.m, 4 * self.m * len(halves)
        c, h = layout.view(u, "c"), layout.view(u, "time")[:, 0] * TIME_SCALE / self.m
        rate = cross @ c.ravel() + np.repeat(self.src[list(halves)], m, axis=0).ravel()
        res, jac = np.empty(layout.size), np.zeros((layout.size, layout.size))
        res_c = diff @ c.ravel()
        if c0 is not None:
            res_c[:4] -= c0
            rate[:4] += (1 - self.theta) * self.mat @ c0
        rows_h = np.repeat(h, 4 * m)
        res[:nc] = res_c - rows_h * rate
        jac[:nc, :nc] = diff - rows_h[:, None] * cross
        for a, half in enumerate(halves):
            rows = slice(4 * m * a, 4 * m * (a + 1))
            jac[rows, nc + a] = -rate[rows] * TIME_SCALE / m
            x = c[(a + 1) * m - 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                res[nc + a] = np.log(x[0] * x[3] / (x[1] * x[2])) - self.lim[half]
            jac[nc + a, rows.stop - 4:rows.stop] = [1 / x[0], -1 / x[1], -1 / x[2], 1 / x[3]]
        if c0 is None:
            # total vanadium and oxidation sum hold for any state, so two of the four closed balances are redundant
            for r, w in ((2, np.ones(4)), (3, np.arange(2.0, 6.0))):
                res[r], jac[r] = w @ c[0] - w @ np.array(self.cell.start), 0.0
                jac[r, :4] = w
        return res, jac

    def _solve(self, guess, halves, c0=None):
        sol = newton(lambda u: self.residual(u, halves, c0), guess, tol=self.tol, bounds=(0.0, np.inf))
        if not sol.success:
            raise RuntimeError(f"newton: {sol.message}")
        return sol

    def march(self, cycles):
        """Run ``cycles`` cycles from the start state.

        Returns
        -------
        dict
            ``q`` and ``q_charge`` (discharge and charge capacity of each cycle, Ah), ``time`` (end of each half
            cycle, h, shape (cycles, 2)), ``state`` (state there, (cycles, 2, 4)), ``last`` (the two last solutions).
        """
        cell, m = self.cell, self.m
        c, last = np.array(cell.start, float), [None, None]
        tau, state = np.empty((cycles, 2)), np.empty((cycles, 2, 4))
        for n in range(cycles):
            for a in (0, 1):
                if last[a] is None:
                    s = self.src[a]
                    t0 = 0.97 * np.min(c[s < 0] / -s[s < 0])
                    last[a] = np.append((c + np.arange(1, m + 1)[:, None] / m * t0 * s).ravel(), t0 / TIME_SCALE)
                last[a] = self._solve(last[a], (a,), c).x
                c = last[a][-5:-1].copy()
                tau[n, a], state[n, a] = last[a][-1] * TIME_SCALE, c
        q = tau * cell.current / 3600
        return {"q": q[:, 1], "q_charge": q[:, 0], "time": np.cumsum(tau.ravel()).reshape(-1, 2) / 3600,
                "state": state, "last": last}

    def periodic(self, start_cycle=60):
        """The cycle that repeats itself, from one Newton solve started at a cycle of the march."""
        a, b = self.march(start_cycle)["last"]
        sol = self._solve(np.concatenate([a[:-1], b[:-1], a[-1:], b[-1:]]), (0, 1))
        c = self._whole[0].view(sol.x, "c")
        return {"q": sol.x[-1] * TIME_SCALE * self.cell.current / 3600, "n_neg": c[-1, :2].sum(), "nit": sol.nit, "x": sol.x}

    def jacobian_error(self):
        """Largest relative mismatch of the exact Jacobian and central differences, away from the solution."""
        x = self.periodic()["x"] * np.linspace(0.9, 1.1, self._whole[0].size)
        return checks.check_jacobian(lambda u: self.residual(u, (0, 1)), x)["max_rel_error"]


# codehealth: allow params -- the cell, the number of cycles and the three choices of the stepping, passed through
@lru_cache(maxsize=None)
def march(cell, cycles, m=8, tol=1e-12, theta=0.5):
    """:meth:`Cycler.march`, kept for the run."""
    return Cycler(cell, m, tol, theta).march(cycles)


@lru_cache(maxsize=None)
def level(cell, m=8, start_cycle=60):
    """:meth:`Cycler.periodic`, kept for the run."""
    return Cycler(cell, m).periodic(start_cycle)


def _series(coefficients, tau):
    """Sum of a power series and its derivative at ``tau`` (Horner)."""
    x, dx = coefficients[-1], np.zeros_like(coefficients[-1])
    for b in reversed(coefficients[:-1]):
        x, dx = x * tau + b, dx * tau + x
    return x, dx


def _exact_half_cycle(coefficients, ratio, charge):
    """Duration and end state: the first root in time of c2 c5 = ratio c3 c4, by Newton from zero."""
    w = (1 / ratio, 1.0) if charge else (1.0, ratio)  # f = w0 c2 c5 - w1 c3 c4, scaled to order one
    tau = np.zeros(coefficients[0].shape[1])
    for _ in range(80):
        x, dx = _series(coefficients, tau)
        f = w[0] * x[0] * x[3] - w[1] * x[1] * x[2]
        df = w[0] * (dx[0] * x[3] + x[0] * dx[3]) - w[1] * (dx[1] * x[2] + x[1] * dx[2])
        step = -f / df
        tau = tau + step
        if np.all(np.abs(step) <= 1e-12 * tau):
            break
    else:
        raise RuntimeError("end of the half cycle not found")
    x = _series(coefficients, tau)[0]
    if x.min() <= 0:
        raise RuntimeError("the root found is not the first one")
    return tau, x


# codehealth: allow params -- the cell, the number of cycles, two overrides for many cases at once and the series length
def exact_march(cell, cycles, k=None, start=None, terms=16):
    """Cycles by the exact solution of the linear balances, for many membranes or start states at once.

    Inside a half cycle c(t) is a power series (the matrix exponential). The limit c2 c5 = r c3 c4 is a root in t of a
    smooth, concave function, so Newton from t = 0 climbs to the first root without passing it.

    Parameters
    ----------
    cell : Cell
        Operating limits; its ``k`` and ``start`` serve when the next two are None.
    cycles : int
        Number of cycles.
    k, start : numpy.ndarray, optional
        Coefficients and start states, shape (4, n).
    terms : int
        Terms of the series.

    Returns
    -------
    dict
        ``q`` (discharge capacity, (cycles, n)), ``time`` (h), ``state`` after each discharge ((cycles, 4, n)).
    """
    k = np.array(cell.k)[:, None] if k is None else np.asarray(k, float)
    c = np.array(cell.start)[:, None] if start is None else np.asarray(start, float)
    n = max(k.shape[1], c.shape[1])
    k, c = np.broadcast_to(k, (4, n)), np.broadcast_to(c, (4, n)).copy()
    mat = cell.crossover(k)
    q, time, state, t = np.empty((cycles, n)), np.empty((cycles, n)), np.empty((cycles, 4, n)), np.zeros(n)
    for j in range(cycles):
        for charge in (True, False):
            a = [c, np.einsum("nij,jn->in", mat, c) + cell.source(charge)[:, None]]
            for i in range(2, terms):
                a.append(np.einsum("nij,jn->in", mat, a[-1]) / i)
            tau, c = _exact_half_cycle(a, np.exp(cell.log_ratio(charge)), charge)
            t = t + tau
        q[j], time[j], state[j] = tau * cell.current / 3600, t / 3600, c
    return {"q": q, "time": time, "state": state}


# ---------------------------------------------------------------- the vanadium balance derived on the page
def closed_level(k, c0=2.0, rule="limiting"):
    """Level of the slow-crossover, full-swing limit, for equal tanks of ``c0`` mol/L.

    Parameters
    ----------
    k : array_like
        k2 to k5, each a float or an array.
    rule : {"limiting", "half"}
        "limiting" is the page's balance (the depleted tank ends each half cycle); "half" is the rival that keeps
        every ion at half of its tank.

    Returns
    -------
    dict
        ``negative`` (the tank that loses vanadium is the negative one), ``fraction`` (capacity over c0 F V),
        ``has_level`` (True when a level above zero exists), ``n_neg`` (level of the negative-tank total, mol/L),
        ``rate`` (1/(S/V s), relaxation).

    Notes
    -----
    Call :func:`level` only where ``has_level`` is True. With the tank that loses chosen by ``k2 + k3 > k4 + k5``
    (negative tank) or its mirror, the denominator of ``fraction`` exceeds the numerator by ``k2 + k3 - k4 - k5``
    (``k4 + k5 - k2 - k3``), which is positive. So a positive numerator gives ``0 < fraction < 1`` and a
    non-positive one gives ``fraction <= 0`` or, when the denominator is negative too, ``fraction > 1`` with a
    relaxation rate that is negative: the total runs away from the fraction instead of towards it. The two rules
    "numerator > 0" and "0 < fraction < 1" are therefore the same rule, and ``has_level`` is the first. For
    ``rule="half"`` the fraction is 1 - |2 n / c0 - 2|, and a level exists where it is positive.
    """
    k2, k3, k4, k5 = (np.asarray(x, float) for x in k)
    neg = k2 + k3 > k4 + k5
    if rule == "half":
        n = 2 * c0 * (k4 + k5) / (k2 + k3 + k4 + k5)
        frac = 1 - np.abs(2 * n / c0 - 2)
        return {"negative": neg, "fraction": frac, "has_level": frac > 0, "n_neg": n, "rate": 0.5 * (k2 + k3 + k4 + k5)}
    rate = np.where(neg, k3 + 2 * k4 - k5, k4 + 2 * k3 - k2)
    numerator = np.where(neg, 3 * k4 - k2, 3 * k3 - k5)
    x = numerator / rate
    n = np.where(neg, 0.5 * c0 * (1 + x), 0.5 * c0 * (3 - x))
    return {"negative": neg, "fraction": x, "has_level": numerator > 0, "n_neg": n, "rate": rate}


def closed_total(cell, hours, rule="limiting"):
    """Negative-tank total after ``hours`` in the slow-crossover, full-swing limit, from equal tanks, mol/L."""
    c0 = 0.5 * sum(cell.start)
    lim = closed_level(cell.k, c0, rule)
    return lim["n_neg"] + (c0 - lim["n_neg"]) * np.exp(-lim["rate"] * cell.area / cell.volume * 3600 * np.asarray(hours))


def corner_gains(k):
    """Gain of the negative tank in units of S/V at the three corners of all states with N <= c0 = 2 mol/L.

    Charged (2, 0, 0, 2), discharged (0, 2, 2, 0) and empty (1, 0, 3, 0) for c2 to c5. The gain is linear in the
    concentrations, so every other state with N <= 2 lies between these values.
    """
    k2, k3, k4, k5 = k
    return np.array([2 * (k5 - k2), 2 * (k4 - k3), 3 * k4 - k2])


def discharged_state(cell, n_neg):
    """End-of-discharge state for given negative-tank totals: total 4 mol/L, oxidation sum 14, voltage limit."""
    n = np.atleast_1d(np.asarray(n_neg, float))
    r = np.exp(cell.log_ratio(False))
    # c2 (c2 + n - 2) = r (n - c2)(6 - 2 n - c2), a quadratic in c2; the larger root is the physical one
    a, b, c = 1 - r, (n - 2) + r * (6 - n), -r * n * (6 - 2 * n)
    c2 = 0.5 * (-b + np.sqrt(b * b - 4 * a * c)) / a
    small = c2 + n - 2  # c5 from its own quadratic, free of cancellation
    bb, cc = (2 - n) + r * (2 + n), -r * (2 * n - 2) * (4 - n)
    c5 = np.where(n < 2, 0.5 * (-bb + np.sqrt(bb * bb - 4 * a * cc)) / a, small)
    c2 = np.where(n < 2, c5 + 2 - n, c2)
    return np.array([c2, n - c2, 4 - n - c5, c5])


def cycle_gain(cell, n_neg):
    """Change of the negative-tank total over one cycle that starts discharged at ``n_neg``, mol/L (exact route)."""
    out = exact_march(cell, 1, start=discharged_state(cell, n_neg))
    return out["state"][0, :2].sum(0) - np.atleast_1d(n_neg)


def crossing(y, limit):
    """Cycle number at which the falling sequence ``y`` (cycles 1, 2, ...) passes ``limit``, linear between cycles."""
    y = np.asarray(y)
    below = np.flatnonzero(y < limit)
    if not below.size or below[0] == 0:
        return np.nan
    j = below[0]
    return j + (y[j - 1] - limit) / (y[j - 1] - y[j])



# ---------------------------------------------------------------- studies, as functions of one configuration
FIGURES = (  # figure, membrane, efficiency factor, cycles, end capacity in % as printed in the text box (pp. 10741-10744)
    (3, "CMV", 1.0, 200, "85.5"), (7, "AMV", 1.0, 200, "81.2"), (10, "N115", 1.0, 200, "89.4"),
    (13, "CMV", 0.98, 100, "11.1"), (15, "CMV", 0.9, 20, "13"), (17, "CMV", 0.95, 40, "12.5"),
    (18, "N115", 0.98, 40, "33.5"))
OPERATING = (("60A", {"current": 60.0}), ("360A", {"current": 360.0}),
             ("narrow", {"v_up": 1.6, "v_low": 1.2}), ("wide", {"v_up": 1.9, "v_low": 0.9}))
LEVELLED = ("CMV", "N115")
KNEHR = tuple(d * 1e-12 / 203e-6 * 10 for d in (3.125, 5.93, 5.0, 1.17))  # Knehr et al. (2012), Table V, m2/s over 203 um, in dm/s
COUNTEREXAMPLE = (3.5e-7, 10e-7, 1e-7, 12e-7)  # CHOSEN, dm/s
NO_LEVEL_SETS = ((3.5e-7, 10e-7, 1e-7, 12.2e-7), (10e-8, 1e-8, 1e-8, 4e-8))  # CHOSEN, dm/s: a positive fraction, and no level


@dataclass(frozen=True)
class Config:
    """Everything the studies depend on; a break row is one changed field."""

    base: Cell = Cell(MEMBRANES["CMV"])
    factors: tuple = ()  # (membrane or "all", ion index or None for all four, factor on k)
    m: int = 8
    theta: float = 0.5
    capacity: str = "q"  # "q" discharge, "q_charge" charge capacity
    first: int = 1  # the cycle that counts as 100 % in the printed percentages
    rule: str = "limiting"
    level_cycles: int = 1000  # length of the march that the periodic state is compared with
    sizes: tuple = (0.1, 2.0)
    size_ion: int | None = None  # None scales all four coefficients
    step_sizes: tuple = (0.5, 1.0, 2.0)
    wide: tuple = (2.2, 0.6)
    flip_total: float = 1.001
    counter_narrow: tuple = (1.54, 1.26)
    counter_factor_k4: float = 1.0
    draws: int = 1000
    seed: int = 321
    spread: float = 1.0  # factor on the assumed errors
    shifted: tuple = (("CMV", 1.8), ("N115", 2.15), ("AMV", 2.2))
    gas_limits: tuple = (2.2, 0.6)
    defect_one_route: tuple = ()  # fields of Cell changed in the time-stepping route only
    companion_m: int = 32
    knehr_thickness: float = 1.0
    level_rule: str = "numerator"  # "numerator" (has_level) or "fraction" (the fraction is positive)
    no_level_size: float = 1.0  # factor on the coefficients of NO_LEVEL_SETS
    no_level_k2: float = 1.0  # factor on k2 of NO_LEVEL_SETS
    low_current: float = 60.0  # A, 20 mA/cm2 on 30 dm2: the remixing counts and the sealed cell of Fig. 1b of the paper

    # codehealth: allow params -- the membrane, one factor and any fields of Cell to change
    def cell(self, membrane, size=1.0, **changes):
        """The cell with one membrane of Table 1, its coefficients times ``size``."""
        k = np.array(MEMBRANES[membrane]) * size
        for name, ion, factor in self.factors:
            if name in (membrane, "all"):
                k[slice(None) if ion is None else ion] *= factor
        return replace(self.base, k=tuple(float(x) for x in k), **changes)

    def run(self, cell, cycles):
        """March with the steps of this configuration."""
        return march(cell, cycles, self.m, 1e-12, self.theta)


C0 = Config()


def kept(q):
    """Capacity in % of the first cycle."""
    return 100 * q / q[0]


def limits(pair):
    """Voltage limits as fields of :class:`Cell`."""
    return {"v_up": pair[0], "v_low": pair[1]}


def study_figures(cfg, data):
    """Printed end capacities, drawn capacity curves and drawn tank totals; the two conserved sums."""
    out, miss, gaps, ends, times, inner, dv, dox = {}, [], [], [], [], [], [], []
    for fig, mem, eta, n, printed in FIGURES:
        r = cfg.run(cfg.cell(mem, eta=eta), n)
        q = r[cfg.capacity]
        half = 0.5 * 10.0 ** -len(printed.partition(".")[2])
        out[f"kept_fig{fig}"] = 100 * q[-1] / q[cfg.first - 1]
        miss.append(abs(out[f"kept_fig{fig}"] - float(printed)) / half)
        d = data["curves"][data["curves"].figure == fig]
        gaps.append(np.abs(q[d.cycle.to_numpy(int) - 1] - d.capacity_Ah.to_numpy()).max())
        if eta == 1.0:
            c = r["state"]
            dv.append(np.abs(c.sum(-1) - 4).max())
            dox.append(np.abs(c @ np.arange(2.0, 6.0) - 14).max())
            t, total = r["time"], {"negative": c[..., :2].sum(-1), "positive": c[..., 2:].sum(-1)}
            for tank, y in total.items():
                d = data["totals"][(data["totals"].membrane == mem) & (data["totals"].tank == tank)]
                x, z = d.time_h.to_numpy(), d.total_vanadium_mol_L.to_numpy()
                ends.append(abs(y[-1, 1] - z[-1]))
                times.append(abs(t[-1, 1] - x[-1]))
                mid = 0.5 * (np.interp(x, t[:, 0], y[:, 0]) + np.interp(x, t[:, 1], y[:, 1]))  # through the saw-tooth
                inner.append(np.abs(mid - z)[1:-1].max())
    out |= {"c1_miss": max(miss), "c1_hits": sum(x <= 1 for x in miss), "c2_gap": max(gaps), "c3_end_gap": max(ends),
            "c3_time_gap": max(times), "c3_inner_gap": max(inner), "c4_vanadium": max(dv), "c4_oxidation": max(dox)}
    return out


def study_levels(cfg, data=None):
    """Level of capacity: closed form, periodic state, long march."""
    out, gaps = {}, []
    for mem in LEVELLED:
        cell = cfg.cell(mem)
        lev, lim = level(cell, cfg.m), closed_level(cell.k, rule=cfg.rule)
        q = cfg.run(cell, cfg.level_cycles)["q"]
        out |= {f"level_{mem}": 100 * lev["q"] / q[0], f"level_Ah_{mem}": lev["q"], f"level_n_{mem}": lev["n_neg"],
                f"closed_n_{mem}": float(lim["n_neg"]), f"c5_gap_{mem}": abs(float(lim["n_neg"]) - lev["n_neg"])}
        gaps.append(abs(lev["q"] - q[-1]))
    return out | {"c6_gap": max(gaps)}


def level_percent(cfg, cell):
    """Level in % of the first cycle."""
    return 100 * level(cell, cfg.m)["q"] / cfg.run(cell, 1)["q"][0]


def half_loss(cfg, cell):
    """Cycle at which half of the loss between cycle 1 and the level is reached."""
    q = cfg.run(cell, 120)["q"]
    return crossing(q, 0.5 * (q[0] + level(cell, cfg.m)["q"]))


def study_size(cfg, data=None):
    """All four coefficients times one factor: the level hardly moves, the time does."""
    shift, steps, out = [], [], {}
    for mem in LEVELLED:
        base, *scaled = [level_percent(cfg, replace(cfg, factors=cfg.factors + ((mem, cfg.size_ion, s),)).cell(mem))
                         for s in (1.0, *cfg.sizes)]
        shift += [abs(x - base) for x in scaled]
        small, one, large = [half_loss(cfg, cfg.cell(mem, s)) for s in cfg.step_sizes]
        steps += [small / one, one / large]
        out[f"half_loss_{mem}"] = one
    return out | {"c7_shift": max(shift), "c7_step_min": min(steps), "c7_step_max": max(steps)}


def study_operating(cfg, data=None):
    """Levels at other currents and voltage limits, and over the one printed digit of k4 of CMV."""
    out = {}
    for mem in LEVELLED:
        for tag, kw in OPERATING:
            cell = cfg.cell(mem, **kw)
            out[f"level_{mem}_{tag}"] = 100 * level(cell, cfg.m)["q"] / cfg.run(cell, 1)["q"][0]
    for tag, f in (("low", 0.75), ("high", 1.25)):
        cell = replace(cfg, factors=cfg.factors + (("CMV", 2, f),)).cell("CMV")
        out[f"level_CMV_k4_{tag}"] = 100 * level(cell, cfg.m)["q"] / cfg.run(cell, 1)["q"][0]
    return out


def study_corners(cfg, data=None):
    """The largest corner gain of AMV and the smaller of those of the other two membranes, 1e-8 mol/L dm/s."""
    return {"c8_corner_AMV": 1e8 * corner_gains(cfg.cell("AMV").k).max(),
            "c8_corner_other": 1e8 * min(corner_gains(cfg.cell(m).k).max() for m in LEVELLED)}


def study_amv(cfg, data=None):
    """The AMV cell to cycle 4000 and its closed-form total."""
    cell = cfg.cell("AMV")
    r = cfg.run(cell, 4000)
    y, n = kept(r["q"]), r["state"][:, 1, :2].sum(-1)
    lim = closed_level(cell.k, rule=cfg.rule)
    out = {f"amv_kept_{c}": y[c - 1] for c in (10, 200, 500, 1000, 4000)}
    out |= {f"amv_hours_{c}": r["time"][c - 1, 1] for c in (200, 500, 1000, 4000)}
    out |= {"c8_closed_gap": np.abs(closed_total(cell, r["time"][:, 1], cfg.rule) - n).max(),
            "amv_v4_200": r["state"][199, 1, 2], "amv_v4_1000": r["state"][999, 1, 2],
            "amv_v5_200": r["state"][199, 0, 3], "amv_v5_1000": r["state"][999, 0, 3]}
    nn = float(lim["n_neg"])
    # the capacity is zero at a total of 1 mol/L; a rule whose level lies above that has no such time
    out["amv_zero_h"] = np.log((2 - nn) / (1 - nn)) / (float(lim["rate"]) * cell.area / cell.volume * 3600) if nn < 1 else np.nan
    return out


def flip_ratio(cell, total):
    """k2/k4 at which the gain per cycle vanishes at one tank total, with k4 as the unknown."""
    k2, k3, _, k5 = cell.k
    found = checks.find_roots(lambda x: cycle_gain(replace(cell, k=(k2, k3, x * k2, k5)), total)[0], 0.25, 0.5, n_scan=12, xtol=1e-12)
    if len(found["roots"]) != 1 or found["failed"]:
        raise RuntimeError(found["message"])
    return 1 / found["roots"][0]


def study_rule(cfg, data=None):
    """The factor 3, its rounding margin for AMV, and the case that shows it is no necessary condition."""
    cell = cfg.cell("AMV")
    k2, _, k4, _ = cell.k
    ce = replace(cfg.base, k=tuple(x * f for x, f in zip(COUNTEREXAMPLE, (1, 1, cfg.counter_factor_k4, 1))))
    near = replace(ce, **limits(cfg.counter_narrow))
    q = cfg.run(near, 1000)["q"]
    return {"c9_flip": flip_ratio(cell, cfg.flip_total), "c9_ratio": k2 / k4,
            "c9_ratio_min": (k2 - 0.005e-8) / (k4 + 0.005e-8), "counter_ratio": ce.k[0] / ce.k[2],
            "counter_full": kept(cfg.run(ce, 1000)["q"])[-1], "counter_narrow": kept(q)[-1],
            "counter_level": 100 * level(near, cfg.m)["q"] / q[0], "counter_level_n": level(near, cfg.m)["n_neg"]}


def study_nolevel(cfg, data=None):
    """Two sets of coefficients with a positive fraction and no level: ``closed_level`` against a march of 3000 cycles."""
    out, miscalled, kept_end = {}, 0, []
    for j, k in enumerate(NO_LEVEL_SETS):
        k = tuple(x * cfg.no_level_size * (cfg.no_level_k2 if i == 0 else 1.0) for i, x in enumerate(k))
        lev = closed_level(k)
        y = kept(exact_march(replace(cfg.base, k=k), 3000)["q"][:, 0])[-1]  # % of cycle 1 at the end of the march
        kept_end.append(y)
        miscalled += int(bool(has_level(cfg, lev)) != (y > 1.0))
        out[f"nolevel_fraction_{j + 1}"] = float(lev["fraction"])
    return out | {"nolevel_miscalled": miscalled, "nolevel_kept": max(kept_end)}


def study_ranks(cfg, data=None):
    """Order of the three membranes in time, and what the first ten cycles suggest."""
    q = {mem: cfg.run(cfg.cell(mem), 200)["q"] for mem in MEMBRANES}
    y = {mem: kept(q[mem]) for mem in MEMBRANES}
    out, changes = {}, 0
    for mem in LEVELLED:
        d = y["AMV"] - y[mem]
        changes += int(np.sum(np.diff(np.sign(d[9:])) != 0))
        out[f"cross_{mem}"] = crossing(d[9:], 0.0) + 9
        out[f"cross_Ah_{mem}"] = crossing((q["AMV"] - q[mem])[9:], 0.0) + 9
    out |= {"c10_changes": changes, "c10_lead_10": y["AMV"][9] - max(y[x][9] for x in LEVELLED),
            "c10_lead_200": y["AMV"][199] - min(y[x][199] for x in LEVELLED)}
    first, wide = [], []
    for mem in MEMBRANES:
        out[f"line10_{mem}"] = 100 - (100 - y[mem][9]) / 9 * 199
        loss = -np.diff(q[mem])
        first.append(loss[0] / loss.max())
        loss = -np.diff(cfg.run(cfg.cell(mem, **limits(cfg.wide)), 60)["q"])
        wide.append(loss[0] / loss.max())
    return out | {"c11_first": max(first), "c11_wide": min(wide)}


def draw(cfg, s):
    """Lognormal errors on all twelve coefficients: ``{membrane: (4, draws)}``."""
    rng = np.random.default_rng(cfg.seed)
    return {mem: np.array(cfg.cell(mem).k)[:, None] * np.exp(cfg.spread * s * rng.standard_normal((4, cfg.draws)))
            for mem in MEMBRANES}


def has_level(cfg, lev):
    """Where a level exists, by the rule of the configuration: ``has_level`` of :func:`closed_level`, or a positive fraction."""
    return lev["has_level"] if cfg.level_rule == "numerator" else lev["fraction"] > 0


def study_errors(cfg, data=None):
    """What relative errors of 10 and 20 % in every coefficient do to the levels and to cycle 200."""
    out = {}
    for s in (10, 20):
        k = draw(cfg, s / 100)
        lev = {m: closed_level(k[m], rule=cfg.rule) for m in k}
        has = {m: has_level(cfg, lev[m]) for m in k}
        frac = {m: np.where(has[m], lev[m]["fraction"], 0.0) for m in k}
        out[f"err{s}_no_level"] = 100 * np.mean(~has["AMV"])
        out[f"err{s}_lowest"] = 100 * np.mean((frac["AMV"] <= frac["CMV"]) & (frac["AMV"] <= frac["N115"]))
        for m in LEVELLED:
            out[f"err{s}_other_tank_{m}"] = 100 * np.mean(lev[m]["negative"] != (m == "CMV"))
        stay = {}
        for m in k:
            q = exact_march(cfg.cell(m), 200, k=k[m])["q"]
            out[f"err{s}_p5_{m}"], out[f"err{s}_p95_{m}"] = np.percentile(100 * q[-1] / q[0], (5, 95))
            below = 100 * q / q[0] < 95
            stay[m] = np.where(below.any(0), below.argmax(0), len(q))  # cycles at or above 95 % before the first drop below
        out[f"err{s}_amv_first_95"] = 100 * np.mean((stay["AMV"] > stay["CMV"]) & (stay["AMV"] > stay["N115"]))  # ties do not count
    return out


def study_knehr(cfg, data=None):
    """The model with the Nafion 117 coefficients of Knehr et al. (2012)."""
    r = cfg.run(replace(cfg.base, k=tuple(x / cfg.knehr_thickness for x in KNEHR)), 200)
    return {"knehr_kept": kept(r["q"])[-1], "knehr_n": r["state"][-1, 1, :2].sum()}


def study_remix(cfg, data=None):
    """Cycle at which the kept fraction passes 95 and 90 %, and at the lower current (``low_current``) 95 %, with the
    smallest distance of a whole cycle to the limit and the smallest ratio of that distance to the error of the
    march at that cycle (exact route)."""
    out, margin, safety = {}, [], []
    for tag, changes, limit_list in (("", {}, (95, 90)), ("low_", {"current": cfg.low_current}, (95,))):
        for mem in MEMBRANES:
            cell = cfg.cell(mem, **changes)
            y = kept(cfg.run(cell, 200)["q"])
            exact = kept(exact_march(cell, 200)["q"][:, 0])
            error = np.abs(y - exact)
            for lim in limit_list:
                out[f"remix_{tag}{lim}_{mem}"] = crossing(y, lim)
                margin.append(np.abs(exact - lim).min())
                safety.append((np.abs(y - lim)[1:] / error[1:]).min())  # cycle 1 is 100 % in both routes
    return out | {"remix_margin": min(margin), "remix_safety": min(safety)}


def start_state(a):
    """Discharged start with ``a`` mol/L in the negative and 4 - a in the positive tank."""
    return (0.01, a - 0.01, 3.99 - a, 0.01)


def study_start(cfg, data=None):
    """The same 4 mol of vanadium, unequally shared between two equal volumes."""
    out = {}
    for mem, a in cfg.shifted:
        for tag, total in (("equal", 2.0), ("shift", a)):
            cell = cfg.cell(mem, start=start_state(total))
            q = cfg.run(cell, 200)["q"]
            out |= {f"{tag}_first_{mem}": q[0], f"{tag}_last_{mem}": q[-1], f"{tag}_mean_{mem}": q.mean()}
            if mem != "AMV":
                out[f"{tag}_level_{mem}"] = level(cell, cfg.m)["q"]
        cell = cfg.cell(mem)
        grid = np.round(np.arange(1.5, 2.501, 0.05), 2)
        mean = exact_march(cell, 200, start=np.array([start_state(a) for a in grid]).T)["q"].mean(0)
        best = int(mean.argmax())  # the best of the 21 shares tried, not an optimum
        out |= {f"best_share_{mem}": float(grid[best]), f"best_mean_{mem}": mean[best]}
    return out | _amv_unequal(cfg)


def _amv_unequal(cfg):
    """AMV from unequal tanks: the level from the lowest start of the scan, and the start at which the level vanishes.

    The start share is ``a`` mol/L in the negative and 4 - a in the positive tank. The factor of the balance is
    (a + 2 (4 - a)) / a, so the level vanishes at a = 8 / (1 + k2/k4); two levels just inside that share are
    extrapolated linearly to zero capacity as a check.
    """
    amv = cfg.cell("AMV")
    flip = 8 / (1 + amv.k[0] / amv.k[2])
    shares = (0.98 * flip, 0.99 * flip)
    q = [level(replace(amv, start=start_state(a)), cfg.m)["q"] for a in shares]
    root = shares[1] + q[1] * (shares[1] - shares[0]) / (q[0] - q[1])
    low = replace(amv, start=start_state(1.5))
    first = cfg.run(low, 1)["q"][0]
    return {"amv_start_flip": flip, "amv_start_flip_gap": abs(root - flip),
            "amv_start15_level_Ah": level(low, cfg.m)["q"], "amv_start15_level_pct": 100 * level(low, cfg.m)["q"] / first}


def study_sealed(cfg, data=None):
    """Nafion 115 at 20 mA/cm2: the capacity of cycle 40 over that of cycle 3, the span of the paper's Fig. 1b, and
    the same at a tenth of the tank volume."""
    cell = cfg.cell("N115", current=cfg.low_current)
    q = cfg.run(cell, 40)["q"]
    small = cfg.run(replace(cell, volume=0.1 * cell.volume), 40)["q"]
    return {"sealed_kept": 100 * q[39] / q[2], "sealed_volume_gap": abs((small[39] / small[2]) / (q[39] / q[2]) - 1)}


def study_gassing(cfg, data=None):
    """No crossover, full swing: the capacity falls by the factor eta in every cycle."""
    y = kept(cfg.run(replace(cfg.base, k=(0.0,) * 4, eta=0.99, **limits(cfg.gas_limits)), 100)["q"])[-1]
    return {"c12_gap": abs(y / (100 * 0.99**99) - 1)}


def study_steps(cfg, data=None):
    """Orders in the number of steps per half cycle, against the exact route and from the steps alone."""
    ref_orders, own_orders, limit, ladder = [], [], [], {}
    for mem in MEMBRANES:
        cell = cfg.cell(mem)
        stepped = replace(cell, **dict(cfg.defect_one_route))
        exact = exact_march(cell, 200)["q"][-1, 0]
        q = {m: march(stepped, 200, m, 1e-12, cfg.theta)["q"][-1] for m in (1, 2, 4, 8, 16, 32)}
        e = np.array([abs(q[m] - exact) for m in (1, 2, 4, 8)])
        ladder[mem] = e
        ref_orders += list(np.log2(e[:-1] / e[1:]))
        own_orders += list(checks.observed_orders(lambda m, q=q: q[m], (1, 2, 4, 8))["orders"])
        limit.append(abs((4 * q[32] - q[16]) / 3 - exact))
    return {"c13_order_min": min(ref_orders), "c13_order_max": max(ref_orders), "c13_own_min": min(own_orders),
            "c13_own_max": max(own_orders), "c13_limit_gap": max(limit),
            "ladder": ladder, "ref_orders": ref_orders, "own_orders": own_orders}


def study_companion(cfg, data=None):
    """The same march with a Newton tolerance of 1e-10 in place of 1e-12: the round-off companion of the orders."""
    q = [[march(cfg.cell(mem), 200, m, tol, cfg.theta)["q"][-1] for m, tol in ((cfg.companion_m, 1e-10), (32, 1e-12))]
         for mem in MEMBRANES]
    return {"c13_companion": max(abs(a - b) for a, b in q)}


STUDIES = {f.__name__[6:]: f for f in (
    study_figures, study_levels, study_size, study_operating, study_corners, study_amv, study_rule, study_nolevel, study_ranks,
    study_errors, study_knehr, study_remix, study_start, study_sealed, study_gassing, study_steps, study_companion)}


def run(cfg, names, data):
    """Results of the named studies in one dictionary."""
    out = {}
    for name in names:
        out |= STUDIES[name](cfg, data)
    return out


def _rows_figures(cfg):
    """Rows of the seven printed runs."""
    v = {}
    for fig, mem, eta, n, _ in FIGURES:
        r, t = cfg.run(cfg.cell(mem, eta=eta), n), f"fig{fig}_"
        q, c = r["q"], r["state"][-1, 1]
        v |= {t + "Q1_Ah": q[0], t + "Qn_Ah": q[-1], t + "kept_pct": kept(q)[-1], t + "time_h": r["time"][-1, 1],
              t + "Nneg_end": c[:2].sum()}
        if eta == 1.0:
            w = -np.diff(cfg.run(cfg.cell(mem, **limits(cfg.wide)), 60)["q"])
            v |= {t + "total_V": c.sum(), t + "oxidation_sum": c @ np.arange(2.0, 6.0), t + "kept10_pct": kept(q)[9],
                  t + "line10_at200_pct": 100 - (100 - kept(q)[9]) / 9 * 199, t + "loss12_Ah": q[0] - q[1],
                  t + "maxloss_Ah": -np.diff(q).min(), t + "wide_loss12_over_max": w[0] / w.max()}
    return v


def _rows_closed(cfg):
    """Rows of the closed forms and of the remixing counts."""
    v = {}
    for mem in MEMBRANES:
        cell = cfg.cell(mem)
        lim = closed_level(cell.k)
        v |= {f"{mem}_closed_Nneg": lim["n_neg"], f"{mem}_closed_fraction": lim["fraction"],
              f"{mem}_halfcharge_Nneg": closed_level(cell.k, rule="half")["n_neg"],
              f"{mem}_tau_h": 1 / (lim["rate"] * 30 * 3600), f"{mem}_relax_Nneg_100h": closed_total(cell, 100.0)}
        y = kept(cfg.run(cell, 200)["q"])
        for x in (95, 90):
            v[f"{mem}_last_cycle_at_{x}pct"] = np.floor(crossing(y, x))
    return v


def _rows_levels(cfg):
    """Rows of the levels and half-loss cycles of CMV and Nafion 115."""
    v = {}
    for mem in LEVELLED:
        for s in (0.1, 1.0, 2.0):
            cell = cfg.cell(mem, s)
            lev = level(cell, cfg.m)
            v |= {f"{mem}_x{s:g}_level_Nneg": lev["n_neg"], f"{mem}_x{s:g}_level_Ah": lev["q"],
                  f"{mem}_x{s:g}_level_pct": level_percent(cfg, cell)}
        v[f"{mem}_x0.01_wide_level_Nneg"] = level(cfg.cell(mem, 0.01, **limits(cfg.wide)), cfg.m)["n_neg"]
        v |= {f"{mem}_x{s:g}_half_loss_cycle": half_loss(cfg, cfg.cell(mem, s)) for s in (0.5, 1.0, 2.0)}
        v |= {f"{mem}_{tag}_level_pct": level_percent(cfg, cfg.cell(mem, **kw)) for tag, kw in OPERATING}
    return v


def _rows_amv(cfg):
    """Rows of the AMV cell: its course, the gain per cycle and the flip of the condition."""
    v, amv = {}, cfg.cell("AMV")
    r = cfg.run(amv, 4000)
    for n in (500, 1000, 2000, 4000):
        v |= {f"AMV_kept{n}_pct": kept(r["q"])[n - 1], f"AMV_time{n}_h": r["time"][n - 1, 1]}
    v |= {"AMV_Nneg1000": r["state"][999, 1, :2].sum(), "AMV_relax_Nneg1000": closed_total(amv, r["time"][999, 1]),
          "AMV_k2_over_k4": amv.k[0] / amv.k[2], "AMV_time_to_zero_h": study_amv(cfg)["amv_zero_h"]}
    totals = np.r_[1.005, np.linspace(1.02, 1.98, 25), 1.999]
    for tag, kw in (("base", {}),) + OPERATING:
        v[f"AMV_{tag}_max_gain"] = cycle_gain(cfg.cell("AMV", **kw), totals).max()
    for n in (1.01, 1.001):
        v[f"AMV_flip_k2_over_k4_N{n}"] = flip_ratio(amv, n)
    cell = replace(cfg, factors=(("AMV", 2, 1.4),)).cell("AMV")
    v["AMV_k4x1.4_level_pct"] = level_percent(cfg, cell)
    ranks = study_ranks(cfg)
    return v | {"AMV_below_CMV_cycle": ranks["cross_CMV"], "AMV_below_N115_cycle": ranks["cross_N115"]}


def _rows_gassing(cfg):
    """Rows of the runs with side reactions, without and with crossover."""
    v = {}
    none = replace(cfg.base, k=(0.0,) * 4)
    for eta, n in ((0.98, 100), (0.95, 40), (0.9, 20), (0.99, 100)):
        t = f"gas_{eta}_{n}_"
        v |= {t + "law_pct": 100 * eta ** (n - 1), t + "nocross_pct": kept(cfg.run(replace(none, eta=eta), n)["q"])[-1],
              t + "nocross_wide_pct": kept(cfg.run(replace(none, eta=eta, **limits(cfg.wide)), n)["q"])[-1]}
    for mem in LEVELLED:
        v[f"gas_0.99_100_{mem}_pct"] = kept(cfg.run(cfg.cell(mem, eta=0.99), 100)["q"])[-1]
    return v


def check_rows(cfg=C0):
    """The page's value for every row of ``data/check_values.csv``."""
    v = {}
    for rows in (_rows_figures, _rows_closed, _rows_levels, _rows_amv, _rows_gassing):
        v |= rows(cfg)
    rule, start = study_rule(cfg), study_start(cfg)
    return v | {"counterexample_x10_fullswing_kept1000_pct": rule["counter_full"],
                "counterexample_x10_narrow_kept1000_pct": rule["counter_narrow"],
                "CMV_start_1.8_2.2_last200_Ah": start["shift_last_CMV"], "CMV_start_1.8_2.2_mean200_Ah": start["shift_mean_CMV"]}

"""The pause of a trickle bed whose liquid feed is switched on and off (Gabarain et al. 1997).

Model code for gallery page G1.11. Rates are per whole catalyst bed (mol/s), lengths and
volumes in cm, energies in J, temperatures in K, times in s inside the solvers and in min in
the results. A *product* is always given in minutes of steady rate: moles made, divided by the
rate of the bed under steady liquid feed.

- :class:`Bed` holds every constant (printed, from the NIST WebBook, or recovered);
- :func:`printed_pause` integrates the paper's own equations for the pause until the liquid is gone;
- :func:`fit_constants` recovers the four constants that the paper does not print;
- :func:`dry_rate` is the rate of the dry bed with the balance on the gas, in closed form;
- :class:`BalancedBed` is the whole pause along the bed with the balance on the gas, solved by pymrm;
- :func:`pause_by_bdf` solves the same equations by another discretisation and integrator;
- :func:`vapour_supply`, :func:`gain_bound` and :func:`pause_model` are meant for reuse.

No plotting and no data loading here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from pymrm import (NumJac, compute_boundary_values, construct_coefficient_matrix,
                   construct_convflux_upwind, construct_div, construct_grad, newton, NewtonBreakdown)
from pymrm.checks import find_roots

R_GAS = 8.314462618  # J/(mol K)
ZERO_C = 273.15      # K
ATM = 101325.0       # Pa


@dataclass(frozen=True)
class Bed:
    """Constants of the catalyst bed. The defaults are those of the paper with constant set 1.

    ``k``, ``U``, ``heat`` and ``steady`` are not printed in the paper; they are recovered from
    its drawn curves (:func:`fit_constants`). ``delta`` is chosen on the page.
    """

    k: float = 280.3          # cm3/s, film-to-gas transfer, V_R K_Lg a_p (recovered)
    U: float = 0.1708         # W/K, heat loss, V_R h_f a_p (recovered)
    heat: float = 4.574       # J/K, heat capacity, m_c c_p (recovered)
    steady: float = 4.145e-6  # mol/s, rate under steady feed, m_c R_CSS (recovered)
    film: float = 0.0045      # mol, h_0^ext (Table 4)
    total: float = 0.0145     # mol, h_tot (Table 4)
    k0: float = 50.0          # cm3/(g s), Table 4
    Ea: float = 2000.0        # J/mol, Table 4
    mass: float = 3.48        # g, Table 1
    TG: float = 41.0 + ZERO_C  # K, Table 4
    flow: float = 900.0 / 60  # cm3/s, Table 3
    dH: float = 109e3         # J/mol, p. 167
    latent: float = 45.9e3    # J/mol, NIST WebBook at 340 K
    cp_gas: float = 28.9      # J/(mol K), hydrogen
    p_factor: float = 1.0     # multiplies the NIST vapour pressure
    delta: float = 0.02       # CHOSEN, share of pore liquid below which the pores stop feeding

    def psat(self, T):
        """Vapour pressure of alpha-methylstyrene in Pa (NIST WebBook, SRD 69)."""
        return self.p_factor * 1e5 * 10 ** (5.21967 - 2326.867 / (np.asarray(T, float) + 7.23))

    def Cs(self, T):
        """Saturation concentration in mol/cm3 by the ideal gas law."""
        return self.psat(T) / (R_GAS * np.asarray(T, float)) * 1e-6

    def kd(self, T):
        """Rate constant of the dry patches times the catalyst mass, cm3/s."""
        return self.mass * self.k0 * np.exp(-self.Ea / (R_GAS * np.asarray(T, float)))

    def series(self, T):
        """Transfer from the gas and reaction on a dry patch in series, cm3/s."""
        kd = self.kd(T)
        return self.k * kd / (self.k + kd)

    @property
    def supply(self):
        """Vapour that saturated gas brings, mol/s."""
        return self.flow * float(self.Cs(self.TG))

    @property
    def heat_flow(self):
        """Heat capacity flow of the gas, W/K."""
        return self.cp_gas * self.flow * 1e-6 * ATM / (R_GAS * self.TG)

    @property
    def store_minutes(self):
        """The liquid left in the bed at the start of the pause, in minutes of steady rate."""
        return self.total / self.steady / 60


SET1 = Bed()
SET2 = Bed(k=321.0, U=0.171, heat=5.12, steady=3.76e-6)


# ---------------------------------------------------------------------------
# The printed model of the pause (zone B) and its constants
# ---------------------------------------------------------------------------

def printed_pause(bed, *, inlet=1.0, heat_sign=1.0, cut=0.05, debit_wet=0.0, count_wet=1.0, rtol=1e-10,
                  dense=False):
    """Integrate the printed equations of zone B from the end of the feed until the liquid is gone.

    Parameters
    ----------
    bed : Bed
    inlet : float
        ``C_B^0`` as a share of the saturation at the gas temperature (not defined in the paper).
    heat_sign : float
        1: evaporation cools; -1: the sign as printed; 0: no heat of evaporation.
    cut : float
        Relative wetting at which the drawn curve of Fig. 8 drops to zero.
    debit_wet : float
        1 takes the reaction in the wet part from film and store; the paper does not (0).
    count_wet : float
        0 leaves the reaction in the wet part out of the product (a defect for the break table).
    rtol : float
        Relative tolerance of DOP853; the states are scaled to order one.
    dense : bool
        Also return the history on a fine time axis.

    Returns
    -------
    dict
        ``end`` (min), ``peak`` (degC), ``product`` (min of steady rate), ``wet`` (time integral of
        the wetting, min), ``film_gone`` (mol evaporated), ``film_takes`` (mol that the gas can take
        up from the film while it lasts), ``P`` (callable product against pause length), and with
        ``dense`` the arrays ``t``, ``w``, ``H``, ``T``.
    """
    Cs0, cap = float(bed.Cs(bed.TG)), bed.total
    c_in = inlet * Cs0

    def rhs(t, y, wet):
        T = bed.TG + 10 * y[2]
        w = max(y[0], 0.0) if wet else 0.0
        Cs = bed.Cs(T)
        evap = w * bed.k * (Cs - c_in)
        dry = (1 - w) * bed.kd(T) * Cs
        lost = evap + dry + debit_wet * w * bed.steady
        q = bed.dH * (w * bed.steady + dry) - heat_sign * bed.latent * (evap + dry) - bed.U * (T - bed.TG)
        return 60 * np.array([-(evap + debit_wet * w * bed.steady) / bed.film, -lost / cap, q / bed.heat / 10,
                              (count_wet * w * bed.steady + dry) / bed.steady / 60, w / 60,
                              wet * bed.flow * (Cs - Cs0) / cap])

    def empty(t, y, wet):
        return y[1]

    def patchy(t, y, wet):
        return y[0] - cut

    empty.terminal = patchy.terminal = True
    empty.direction = patchy.direction = -1
    opt = dict(method="DOP853", rtol=rtol, atol=1e-2 * rtol, dense_output=True)
    a = solve_ivp(rhs, (0, 200), [1, 1, 0, 0, 0, 0], args=(1,), events=(patchy, empty), **opt)
    if a.status != 1:
        raise RuntimeError(f"wet part of the pause: {a.message}")
    parts, y1, t1 = [a], a.y[:, -1].copy(), a.t[-1]
    if y1[1] > 1e-9:
        b = solve_ivp(rhs, (t1, 400), y1, args=(0,), events=(empty,), **opt)
        if b.status != 1:
            raise RuntimeError(f"dry part of the pause: {b.message}")
        parts.append(b)
    end = parts[-1].t[-1]

    def at(t, i):
        t = np.clip(np.asarray(t, float), 0, end)
        return np.where(t <= t1, parts[0].sol(np.minimum(t, t1))[i],
                        parts[-1].sol(np.clip(t, parts[-1].t[0], end))[i])

    out = dict(end=end, peak=bed.TG + 10 * parts[-1].y[2, -1] - ZERO_C, product=float(parts[-1].y[3, -1]),
               wet=float(parts[-1].y[4, -1]), film_gone=bed.film * (1 - y1[0]), film_takes=cap * y1[5], t_film=t1,
               P=lambda t: at(t, 3))
    if dense:
        t = np.unique(np.r_[np.linspace(0, end, 600), t1])
        out.update(t=t, w=np.where(t <= t1, at(t, 0), 0.0), H=cap * at(t, 1),
                   T=bed.TG + 10 * at(t, 2) - ZERO_C)
    return out


def curve_gaps(bed, curves, **kw):
    """Differences of the printed model from the drawn curves of Figs. 7A and 8.

    ``curves`` holds ``wetting`` and ``holdup`` (time in the pause in min, value) and ``rise``
    (time in the pause in min, degC, 42 to 65.5 degC). Returns wetting, holdup over the store, and time
    at a given temperature in min.
    """
    q = printed_pause(bed, dense=True, rtol=1e-7, **kw)
    tw, w = curves["wetting"]
    th, H = curves["holdup"]
    tr, T = curves["rise"]
    return (np.interp(tw, q["t"], q["w"], right=0.0) - w,
            (np.interp(th, q["t"], q["H"], right=0.0) - H) / bed.total,
            np.interp(T, np.maximum.accumulate(q["T"]), q["t"]) - tr, q)


def rms(x):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(x))))


def fit_constants(curves, start=SET1, product=None, weight=3.0, free=("k", "U", "heat", "steady"), **kw):
    """Recover the constants that are not printed, by least squares on Figs. 7A and 8.

    All points have equal weight; times are divided by 8 min. With ``product`` (min of steady rate)
    the product of a pause joins the fit with ``weight`` on its relative gap. Each constant is held
    within a factor 10 of ``start``. Returns the bed and
    the three rms gaps.
    """
    def unpack(p):
        return replace(start, **dict(zip(free, np.exp(p - 1) * [getattr(start, f) for f in free])))

    def cost(p):
        a, b, c, q = curve_gaps(unpack(p), curves, **kw)
        r = np.r_[a, b, c / 8]
        return r if product is None else np.r_[r, weight * (q["product"] / product - 1)]

    s = least_squares(cost, np.ones(len(free)), bounds=(1 - np.log(10), 1 + np.log(10)), diff_step=1e-4, xtol=1e-8, ftol=1e-11, gtol=1e-11, max_nfev=200)
    if s.status <= 0:
        raise RuntimeError(f"fit of the constants: {s.message}")
    bed = unpack(s.x)
    a, b, c, q = curve_gaps(bed, curves, **kw)
    return bed, dict(wetting=rms(a), holdup=rms(b), time=rms(c), end=q["end"], product=q["product"])


# ---------------------------------------------------------------------------
# The dry bed (zone C)
# ---------------------------------------------------------------------------

def dry_rate(bed, saturation, balance=True):
    """Rate of the dry bed in steady rates and its temperature in degC.

    ``saturation`` is the degree of saturation of the entering gas. With ``balance`` the gas is in
    plug flow and loses what reacts; without it the whole bed sees the entering gas, as in the paper.
    The temperature follows from the heat loss ``U (T - T_G)``.
    """
    c = saturation * float(bed.Cs(bed.TG))
    if c == 0:
        return 0.0, bed.TG - ZERO_C

    def rate(T):
        K = float(bed.series(T))
        return bed.flow * c * -np.expm1(-K / bed.flow) if balance else K * c

    found = find_roots(lambda T: bed.dH * rate(T) - bed.U * (T - bed.TG), bed.TG, bed.TG + 400, n_scan=200)
    if len(found["roots"]) != 1:
        raise RuntimeError(f"temperature of the dry bed: {found['message']}")
    T = found["roots"][0]
    return rate(T) / bed.steady, T - ZERO_C


def printed_with_tail(bed, tail, **kw):
    """Product against pause length: zone B as printed, then the dry bed at ``tail`` steady rates."""
    q = printed_pause(bed, **kw)
    return lambda t: q["P"](t) + tail * np.maximum(np.asarray(t, float) - q["end"], 0.0)


def gain(split, period, product):
    """Normalized rate of a cycle: wet part at the steady rate plus the product of the pause."""
    pause = (1 - np.asarray(split, float)) * np.asarray(period, float)
    return split + product(pause) / period


# ---------------------------------------------------------------------------
# The pause along the bed with a balance on the gas
# ---------------------------------------------------------------------------

def local_rates(bed, closure, w, u, T, C, film_used=1.0, frozen=False):
    """Rates per whole bed at film share ``w``, pore share ``u``, temperature and vapour ``C``.

    Closure 1: the pores feed the dry patches as printed, whatever the gas holds. Closure 2: pore
    liquid evaporates into the gas and the patches burn from the gas. Returns film loss, pore
    loss, reaction, evaporation and the net source for the gas, all in mol/s. ``frozen`` keeps the
    saturation at the gas temperature (a defect for the break table).
    """
    Cs, kd, Ks = bed.Cs(bed.TG if frozen else T), bed.kd(T), bed.series(T)
    s = u / (u + bed.delta)
    evap = w * bed.k * (Cs - C)
    wet = w * bed.steady
    if closure == 1:
        pore = (1 - w) * s * kd * Cs
        burnt = (1 - w) * (1 - s) * Ks * C
        react, source = wet + pore + burnt, evap - burnt
    elif closure == 2:
        pore = bed.k * (1 - w) * s * (Cs - C)
        burnt = (1 - w) * Ks * C
        react, source = wet + burnt, evap + pore - burnt
    else:
        raise ValueError(f"closure must be 1 or 2, not {closure!r}")
    return evap + film_used * wet, pore, react, evap + pore, source


def time_axis(m, t_fine, t_end):
    """Step times in min: ``m`` equal steps to ``t_fine``, then ``m/4`` equal steps to ``t_end``."""
    if t_end <= t_fine:
        return np.linspace(0, t_end, m + 1)
    return np.r_[np.linspace(0, t_fine, m + 1), np.linspace(t_fine, t_end, m // 4 + 1)[1:]]


class BalancedBed:
    """The pause along the catalyst bed, solved by pymrm.

    Unknowns per cell, all of order one: film share ``w``, pore share ``u``, ``(T - T_G)/20 K`` and
    the vapour concentration over its saturation at ``T_G``; shape ``(n, 4)``, space first. The gas
    has no storage term (it stays in the bed for a quarter of a second), so its balance is
    algebraic; time stepping is SDIRK2 (two stages, L-stable, stiffly accurate).

    Parameters
    ----------
    bed : Bed
    saturation : float
        Degree of saturation of the entering gas at ``T_G``.
    closure : int
        See :func:`local_rates`.
    n : int
        Number of cells.
    central : bool
        Central instead of upwind face values for the gas (a defect for the break table).
    film_used, frozen
        Passed to :func:`local_rates`.
    balance : bool
        False keeps the gas at its entering concentration everywhere, as in the paper (a defect for
        the break table).
    tol : float
        Step tolerance of ``newton``; the unknowns are of order one.
    guard : bool
        True (default) halves a step whose stage leaves the range of the model; False accepts any state that
        converges (a defect for the break table).
    """

    T_SCALE = 20.0

    def __init__(self, bed, saturation, closure=1, n=40, central=False, film_used=1.0, frozen=False,
                 balance=True, tol=1e-10, guard=True):
        self.balance, self.tol, self.guard = balance, tol, guard
        self.bed, self.phi, self.closure, self.n = bed, float(saturation), closure, n
        self.opt = dict(film_used=film_used, frozen=frozen)
        self.shape = (n, 4)
        self.x_f = np.linspace(0, 1, n + 1)
        self.C0 = float(bed.Cs(bed.TG))
        self._build_operators(central)

    def _build_operators(self, central):
        # Gas only: velocity 1 for the last field and 0 for the stores and the temperature.
        v = np.array([[0.0, 0.0, 0.0, 1.0]])
        inlet = np.array([[0.0, 0.0, 0.0, self.phi]])
        # x = 0: c = phi (Dirichlet: the gas enters as it leaves the beads); x = 1: convection only.
        self.bc = ({"a": 0, "b": 1, "d": inlet}, {"outflow": True})
        flux, flux_bc = construct_convflux_upwind(self.shape, self.x_f, bc=self.bc, v=v)
        if central:  # add v dx/2 dc/dx on the inner faces: the mean of the two neighbours
            grad, grad_bc = construct_grad(self.shape, self.x_f, bc=self.bc)
            half = np.zeros((self.n + 1, 4))
            half[1:-1, 3] = 0.5 / self.n
            add = construct_coefficient_matrix(half)
            flux, flux_bc = flux + add @ grad, flux_bc + add @ grad_bc
        div = construct_div(self.shape, self.x_f, nu=0)  # nu = 0: a bed of constant cross-section
        self.conv, self.conv_bc = div @ flux, div @ flux_bc
        # which equations carry a time derivative: the gas does not
        self.stores = np.tile([1.0, 1.0, 1.0, 0.0], self.n)
        self.mass = construct_coefficient_matrix(self.stores.reshape(self.shape))
        self.numjac = NumJac(self.shape)
        # u / (u + delta) has a pole at u = -delta: keep the iterates of the pore share away from it
        self.lower = np.tile([-np.inf, -0.5 * self.bed.delta, -np.inf, -np.inf], self.n)

    def _split(self, y):
        return y[..., 0], y[..., 1], self.bed.TG + self.T_SCALE * y[..., 2], self.C0 * y[..., 3]

    def rates(self, y):
        """Rates of :func:`local_rates` at the state ``y``."""
        return local_rates(self.bed, self.closure, *self._split(y), **self.opt)

    def source(self, y):
        """Right-hand sides: d/dt of the three stores per min, and the gas source over ``Q C_s``."""
        b = self.bed
        film, pore, react, evap, gas = self.rates(y)
        T = b.TG + self.T_SCALE * y[..., 2]
        q = b.dH * react - b.latent * evap - b.U * (T - b.TG)
        return np.stack([-60 * film / b.film, -60 * pore / (b.total - b.film),
                         60 * q / b.heat / self.T_SCALE, self.balance * gas / (b.flow * self.C0)], axis=-1)

    def equations(self, y, known, a):
        """Residual and Jacobian of one implicit stage; ``a`` is dt times the diagonal weight."""
        f, jac = self.numjac(self.source, y.reshape(self.shape))
        scale = np.where(self.stores > 0, a, 1.0)
        g = self.stores * (y.ravel() - known) + self.conv @ y.ravel() + _dense(self.conv_bc) - scale * f.ravel()
        weights = construct_coefficient_matrix(scale.reshape(self.shape))
        return g, self.mass + self.conv - weights @ jac

    def _physical(self, y):
        """False if a stage left the range of the model: film, pore and gas shares and the pore share's pole."""
        y = np.asarray(y).reshape(self.shape)
        w, u, c = y[:, 0], y[:, 1], y[:, 3]
        return bool(w.min() >= -1e-6 and u.min() >= -0.55 * self.bed.delta and c.min() >= -1e-6
                    and w.max() <= 1.5 and u.max() <= 1 + 1e-6)

    def _step(self, y0, dt, level=0):
        """One SDIRK2 step of ``dt`` min: new state, product (min of steady rate) and vapour out (mol).

        A step is replaced by two of half the length, up to 8 times, when a stage does not converge, raises
        ``NewtonBreakdown`` or leaves the range of the model (negative shares, a film above 1.5, a pore share
        above 1). A step that still fails raises ``RuntimeError``.
        """
        gam, bed = 1 - 1 / np.sqrt(2), self.bed
        y, slope, product, vapour = y0, 0.0, 0.0, 0.0
        for ahead, weight in ((0.0, 1 - gam), (1 - gam, gam)):
            try:
                sol = newton(self.equations, y, args=(y0 + dt * ahead * slope, dt * gam), tol=self.tol,
                             bounds=(self.lower, np.inf), scale=np.ones(len(y0)))
                good, why = sol.success and (not self.guard or self._physical(sol.x)), "no convergence or a state outside the model"
            except NewtonBreakdown as err:
                good, why = False, str(err)
            if not good:
                if level == 8:
                    raise RuntimeError(f"a stage of {dt:.2e} min fails after 8 halvings: {why}")
                y1, p1, v1 = self._step(y0, dt / 2, level + 1)
                y2, p2, v2 = self._step(y1, dt / 2, level + 1)
                return y2, p1 + p2, v1 + v2
            y = sol.x
            state = y.reshape(self.shape)
            slope = self.source(state).ravel()
            product += weight * dt * float(np.mean(self.rates(state)[2])) / bed.steady
            vapour += weight * dt * 60 * bed.flow * self.C0 * self.outlet(state)
        return y, product, vapour

    def march(self, times):
        """March from the end of the feed (wet, full, at ``T_G``) over the step times in min."""
        y = np.tile([1.0, 1.0, 0.0, 1.0], (self.n, 1)).ravel()
        states, product, vapour = [y.reshape(self.shape)], [0.0], [0.0]
        for dt in np.diff(times):
            y, p, v = self._step(y, dt)
            states.append(y.reshape(self.shape))
            product.append(product[-1] + p)
            vapour.append(vapour[-1] + v)
        return Pause(self, np.asarray(times), np.array(states), np.array(product), np.array(vapour))

    def outlet(self, y):
        """Vapour in the leaving gas over the saturation at ``T_G``, read on the outlet face."""
        return float(compute_boundary_values(y, self.x_f, bc=self.bc)[2].ravel()[3])


def _dense(a):
    return np.asarray(a.todense()).ravel() if hasattr(a, "todense") else np.asarray(a).ravel()


class Pause:
    """History of a pause: step times (min), states ``(time, cell, field)``, product, vapour out."""

    def __init__(self, solver, t, y, product, vapour):
        self.solver, self.t, self.y, self.product, self.vapour = solver, t, y, product, vapour
        b = solver.bed
        self.liquid = b.film * y[:, :, 0].mean(1) + (b.total - b.film) * y[:, :, 1].mean(1)
        self.rate = np.array([solver.rates(s)[2].mean() for s in y]) / b.steady
        self._P = CubicSpline(t, product)

    def P(self, t):
        """Product at a pause of ``t`` min, in minutes of steady rate."""
        return self._P(np.asarray(t, float))

    def balance_gap(self):
        """Largest gap of the reactant balance over the pause, over the store at its start."""
        b = self.solver.bed
        brought = self.solver.phi * b.supply * 60 * self.t
        gap = self.liquid + self.product * 60 * b.steady + self.vapour - b.total - brought
        return float(np.max(np.abs(gap)) / b.total)

    def time_used(self, share=0.98):
        """Time in min at which ``share`` of the liquid is gone."""
        s = CubicSpline(self.t, self.liquid / self.solver.bed.total - (1 - share))
        found = find_roots(s, 0, self.t[-1], n_scan=400)
        if len(found["roots"]) != 1:
            raise RuntimeError(f"end of the liquid: {found['message']}")
        return found["roots"][0]


def richardson(values, order=1):
    """Limit of a sequence on doubled grids from its last two values and the known order."""
    return values[-1] + (values[-1] - values[-2]) / (2 ** order - 1)


def pause_by_bdf(bed, saturation, closure, n, t_out, rtol=1e-8, frozen=False):
    """The balanced pause by a second route: exact gas march per cell, BDF in time.

    Within a cell the stores and the temperature are uniform and the gas balance is linear, so
    the gas leaves each cell with an exponential; no matrix, no pymrm. Returns the product at
    ``t_out`` (min), in minutes of steady rate.
    """
    Q, C0 = bed.flow, float(bed.Cs(bed.TG))

    def rhs(t, y):
        y = y.reshape(3 * n + 1, -1)
        w, u, T = y[:n], y[n:2 * n], bed.TG + 20 * y[2 * n:3 * n]
        Cs, Ks, s = bed.Cs(bed.TG if frozen else T), bed.series(T), u / (u + bed.delta)
        give = w * bed.k if closure == 1 else (w + (1 - w) * s) * bed.k
        take = give + (1 - w) * Ks * ((1 - s) if closure == 1 else 1.0)
        z, eq = take / (n * Q), give * Cs / take
        E = np.exp(-z)
        lead = np.cumprod(E, axis=0)
        c_out = lead * (saturation * C0 + np.cumsum(eq * (1 - E) / lead, axis=0))
        c_in = np.vstack([np.full((1, y.shape[1]), saturation * C0), c_out[:-1]])
        C = eq + (c_in - eq) * (1 - E) / z
        film, pore, react, evap, _ = local_rates(bed, closure, w, u, T, C, frozen=frozen)
        q = bed.dH * react - bed.latent * evap - bed.U * (T - bed.TG)
        return 60 * np.vstack([-film / bed.film, -pore / (bed.total - bed.film), q / bed.heat / 20,
                               react.mean(0, keepdims=True) / bed.steady / 60])

    y0 = np.r_[np.ones(2 * n), np.zeros(n + 1)]
    s = solve_ivp(lambda t, y: rhs(t, y).reshape(y.shape), (0, max(t_out)), y0, method="BDF", vectorized=True,
                  t_eval=np.sort(t_out), rtol=rtol, atol=1e-2 * rtol)
    if s.status != 0:
        raise RuntimeError(f"BDF route: {s.message}")
    return s.y[-1]


# ---------------------------------------------------------------------------
# Numbers of the page, each computed by one function with the defects as arguments
# ---------------------------------------------------------------------------

DEPLETION_DRAWN = 8.03   # min, end of the drawn holdup curve of Fig. 8 (14.03 min less 6 min)
PLATEAU_DRAWN = 44.58    # degC, plateau after the spike in Fig. 7B (sidecar of the Fig. 7A file)


def figure_curves(wetting, holdup, rise):
    """Points of Figs. 8 and 7A with time counted from the start of the pause (frames of ``data/``)."""
    inside = rise[(rise.temperature_C >= 42) & (rise.temperature_C <= 65.5)]
    return dict(wetting=(wetting.time_min.to_numpy() - 6, wetting.relative_wetting.to_numpy()),
                holdup=(holdup.time_min.to_numpy() - 6, holdup.total_holdup_mol.to_numpy()),
                rise=(inside.time_in_pause_min.to_numpy(), inside.temperature_C.to_numpy()))


def drawn_products(frame, figure, series):
    """Pause (min) and product per pause, ``(R_N - S) period``, of one drawn series of Figs. 5 and 6.

    Periods are rounded up to the next whole minute (the markers sit 0.1 to 0.2 min low).
    """
    d = frame[(frame.figure == figure) & (frame.series == series)]
    S, period = d.split.to_numpy(), np.ceil(d.period_min.to_numpy() - 0.15)
    return (1 - S) * period, (d.normalized_rate.to_numpy() - S) * period


def drawn_dry_rate(frame, figure, series="RNm2"):
    """Slope of the product against the pause for pauses longer than the depletion time: the rate
    of the dry bed in the paper's curves, in steady rates."""
    t, P = drawn_products(frame, figure, series)
    late = t > DEPLETION_DRAWN
    return float(np.polyfit(t[late], P[late], 1)[0])


def fixed_product(frame, series="RNm1"):
    """Mean and half-spread of the product per pause over all pauses longer than the depletion time."""
    P = np.concatenate([p[t > DEPLETION_DRAWN] for t, p in (drawn_products(frame, f, series) for f in (5, 6))])
    return float(P.mean()), float(np.ptp(P) / 2), len(P)


def second_steady_rate(wetting, product, bed=SET1):
    """Steady rate from the liquid inside the pellets, the drawn wetting and the drawn product.

    The dry part of the product is ``total - film``; the wet part lasts for the time integral of the
    wetting. No vapour pressure and no fit.
    """
    t = np.r_[6, wetting.time_min.to_numpy(), 13.72]
    w = np.r_[1, wetting.relative_wetting.to_numpy(), 0.05]
    return (bed.total - bed.film) / (60 * (product - float(np.trapezoid(w, t))))


def plateau_rate(bed, plateau=PLATEAU_DRAWN):
    """Rate that holds the dry bed at the drawn plateau against the heat loss, in mol/s."""
    return bed.U * (plateau + ZERO_C - bed.TG) / bed.dH


def saturation_floor(bed, plateau, drift=0.0):
    """Degree of saturation whose complete reaction keeps the bed at ``plateau`` (degC) when the gas
    takes up all the heat. ``drift`` is the rate of change of the bed temperature in K/min (negative
    while the bed cools): the bed then gives off (or takes up) ``heat * drift`` and the reaction needs
    to supply that much less (or more)."""
    return (bed.heat_flow * (plateau + ZERO_C - bed.TG) + bed.heat * drift / 60) / (bed.dH * bed.supply)


def wet_bulb(bed):
    """Temperature (degC) of a wet packing without heat supply under dry gas at ``T_G``, and its
    vapour pressure over that at ``T_G``."""
    found = find_roots(lambda T: bed.cp_gas * (bed.TG - T) - bed.latent * float(bed.psat(T)) / ATM, 281.0, bed.TG)
    if len(found["roots"]) != 1:
        raise RuntimeError(f"wet bulb: {found['message']}")
    T = found["roots"][0]
    return T - ZERO_C, float(bed.psat(T) / bed.psat(bed.TG))


def saturation_needed(bed, target, split=0.1, period=60.0, hi=1.6):
    """Degree of saturation that gives the gain ``target`` with zone B as printed and a balanced zone C."""
    q = printed_pause(bed)
    pause = (1 - split) * period
    need = ((target - split) * period - q["product"]) / (pause - q["end"])
    found = find_roots(lambda phi: dry_rate(bed, phi)[0] - need, 1e-3, hi, n_scan=40)
    if len(found["roots"]) != 1:
        raise RuntimeError(f"saturation needed: {found['message']}")
    return found["roots"][0]


def ladder(bed, saturation, closure, ns=(20, 40, 80), m=200, t_end=54.0, **kw):
    """Solve the balanced pause on doubled grids; returns the list of :class:`Pause`."""
    times = time_axis(m, 20.0, t_end)
    return [BalancedBed(bed, saturation, closure, n, **kw).march(times) for n in ns]


def limit_product(runs):
    """Product against pause length, extrapolated to zero cell size from the two finest runs."""
    return CubicSpline(runs[-1].t, richardson([r.product for r in runs]))


# ---------------------------------------------------------------------------
# For reuse
# ---------------------------------------------------------------------------

def _require(ok, text):
    if not ok:
        raise ValueError(text)


def vapour_supply(flow, saturation_concentration, saturation):
    """Reactant vapour that the gas brings, in mol/s (flow in cm3/s, concentration in mol/cm3).

    Parameters
    ----------
    flow : float
        Gas flow at the temperature and pressure of the bed, cm3/s.
    saturation_concentration : float
        Vapour concentration in equilibrium with the liquid at the inlet temperature, mol/cm3.
    saturation : float
        Degree of saturation of the gas that enters the catalyst, 0 to 1.
    """
    _require(flow >= 0, "the gas flow must not be negative")
    _require(saturation_concentration >= 0, "the saturation concentration must not be negative")
    _require(0 <= saturation <= 1, "the degree of saturation must lie between 0 and 1")
    return flow * saturation_concentration * saturation


def gain_bound(split, period, store, supply, steady_rate):
    """Upper bound of the gain of a cycle from the reactant that is available in the pause.

    ``split + (store + supply * pause) / (steady_rate * period)``: everything that is left in the bed
    and everything that the gas brings reacts. The bound holds if the part with the liquid on runs at
    the steady rate or slower, no liquid drips in during the pause, and the gas is saturated at most at
    the temperature that ``supply`` was computed for. ``steady_rate`` belongs to steady feed at the same
    mean liquid flow as the cycle. Any consistent units, for example min, mol and mol/min.
    """
    _require(0 <= split <= 1, "the split must lie between 0 and 1")
    _require(period > 0, "the period must be positive")
    _require(store >= 0 and supply >= 0, "store and supply must not be negative")
    _require(steady_rate > 0, "the steady rate must be positive")
    return split + (store + supply * (1 - split) * period) / (steady_rate * period)


def pause_model(bed, saturation, pause, closure=1, n=40, m=200):
    """Solve a pause of ``pause`` min along the bed and return its :class:`Pause`.

    Units: amounts in mol, flows in cm3/s, heat loss in W/K, heat capacity in J/K, rates in mol/s, times
    in min and temperatures in K (``bed.TG`` of 200 K or more is required: a temperature in degC is
    refused). ``m`` steps go to the first 20 min and ``m/4`` to the rest. The product read from the
    result has a first-order grid error; solve at ``n`` and ``2 n`` and use :func:`richardson` where it
    matters. A stage that does not converge or leaves the range of the model halves the step; one that
    still fails after 8 halvings raises ``RuntimeError``.
    """
    _require(0 <= saturation <= 1, "the degree of saturation must lie between 0 and 1")
    _require(pause > 0, "the pause must be positive")
    _require(bed.flow > 0, "the gas flow must be positive")
    _require(bed.TG >= 200.0, "the gas temperature is in K and must be 200 K or more")
    _require(min(bed.k, bed.U, bed.heat, bed.steady, bed.film) > 0 and bed.total > bed.film,
             "transfer, heat loss, heat capacity, steady rate and film must be positive, and the store "
             "must be larger than the film")
    return BalancedBed(bed, saturation, closure, n).march(time_axis(m, 20.0, pause))


def best_pause(product, wet_time, lo, hi, wet_product=None):
    """Pause length in min with the largest mean rate of a cycle, and that rate.

    The mean rate is ``(wet_product + P(t)) / (wet_time + t)``, with ``wet_time`` the minutes with the
    liquid on and ``wet_product`` what that part makes, in min of steady rate (default: ``wet_time``, a
    wet part at the steady rate). It peaks where the rate in the pause has passed its peak and fallen
    to the mean rate of the cycle so far; a crossing on the way up (the rate rises above a mean that
    the wet part has lowered) is a minimum and is skipped. ``product`` needs derivatives (a spline).
    Raises when there is no single such pause between ``lo`` and ``hi``: with much vapour in the gas
    the rate can stay above the mean, and every longer pause then raises the mean.
    """
    _require(wet_time >= 0, "the wet time must not be negative")
    wet_product = wet_time if wet_product is None else wet_product
    dP, d2P = product.derivative(), product.derivative(2)
    found = find_roots(lambda t: float(dP(t) * (wet_time + t) - wet_product - product(t)), lo, hi, n_scan=300)
    peaks = [t for t in found["roots"] if float(d2P(t)) < 0]
    if len(peaks) != 1:
        raise RuntimeError(f"no single best pause between {lo} and {hi} min (maxima of the mean rate: {len(peaks)})")
    t = peaks[0]
    return t, float((wet_product + product(t)) / (wet_time + t))

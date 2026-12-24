"""Boundary layer of a CO2-reducing cathode in bicarbonate solution (Gupta, Gattrell and MacDougall 2006).

Four dissolved species (CO2, HCO3-, CO3(2-), OH-) diffuse and react in a stagnant layer between the bulk
(``x = 0``) and the electrode (``x = delta``). Concentrations are in mol/m3 inside the module; results are
in mol/L (suffix ``_M``) and as pH. No plotting and no data loading here.

Contents: `Case` (one set of inputs), `Layer` (pymrm finite volumes: steady state and time march), `run_pulse`,
`limits` (two closed-form limits), `rest_equilibrium_route` (a second route for the pulse, without pymrm),
`fit` helpers for the figures of the paper.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.sparse import csc_array, diags_array, eye_array, kron
from pymrm import (compute_boundary_values, construct_coefficient_matrix, construct_div, construct_grad,
                   newton)
from pymrm.checks import find_roots, observed_orders

FARADAY = 96486.0        # C/mol, Nomenclature p. 161
CO2_BULK = 0.0342        # mol/L, Table 4
K1B, K2 = 4.44e7, 4.66e3  # 1/M, Eqs. 3b and 4
K1F, K2F = 5.93e3, 1e8   # 1/(M s), Table 1; K2F is "(assumed)" there
KW_WENG = 3.71e-2        # 1/s, CO2 + H2O, Weng et al. (2018) Table 1
# Table 2 of the paper, m2/s: the values under each heading, and with HCO3- and CO3(2-) interchanged
D_PRINTED = (1.91e-9, 9.23e-10, 1.19e-9, 5.27e-9)
D_INTERCHANGED = (1.91e-9, 1.19e-9, 9.23e-10, 5.27e-9)
# Table 4: KHCO3 (mol/L) and viscosity (mPa s); the first pair is the straight line through the first two rows at 0
VISC_C = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
VISC_MU = (1.003, 1.009, 1.015, 1.027, 1.067, 1.145, 1.319)
# Table 3: product, current efficiency, CO2 used and OH- made per electron (reactions 10 to 14)
PRODUCTS = {"CH4": (0.25, 1 / 8, 1.0), "C2H4": (0.20, 2 / 12, 1.0), "CO": (0.05, 1 / 2, 1.0),
            "HCOO": (0.10, 1 / 2, 1 / 2), "H2": (0.40, 0.0, 1.0)}
TABLE3 = {k: v[0] for k, v in PRODUCTS.items()}
CHARGE = np.array([0.0, 1.0, 2.0, 1.0])  # number of negative charges


@dataclass(frozen=True)
class Case:
    """One set of inputs. The defaults are the paper's scheme with both input corrections.

    Attributes
    ----------
    khco3 : float
        KHCO3 concentration, mol/L.
    current : float
        Current density, A/m2.
    delta : float
        Thickness of the layer, m.
    diff : tuple of float
        Diffusion coefficients of CO2, HCO3-, CO3(2-) and OH- at the reference viscosity, m2/s.
    mu_ref : float
        Reference viscosity of `diff`, mPa s.
    k1f, k2f : float
        Rate constants of CO2 + OH- and HCO3- + OH-, 1/(M s).
    kw : float
        Rate constant of CO2 + H2O, 1/s; 0 is the scheme of the paper.
    k1b, k2 : float
        Equilibrium constants of reactions (3b) and (4), 1/M.
    hydrogen : bool
        Count the OH- made with hydrogen (reaction 14).
    mix : tuple of pairs or None
        Current efficiencies ``(("CH4", 0.25), ...)``; None is Table 3.
    migration : bool
        Add the electric migration of the anions.
    n : int
        Number of cells.
    h_wall : float
        Size of the cell at the electrode, m; 0 gives a uniform mesh.
    co2_bulk : float
        CO2 in the bulk, mol/L; the default is that of 101.3 kPa CO2 at 25 C (Table 4).
    mu : float or None
        Viscosity of the solution, mPa s; None takes Table 4 (KHCO3 up to 2 M).
    """

    khco3: float = 0.5
    current: float = 50.0
    delta: float = 1e-4
    diff: tuple = D_INTERCHANGED
    mu_ref: float = 1.003
    k1f: float = K1F
    k2f: float = K2F
    kw: float = 0.0
    k1b: float = K1B
    k2: float = K2
    hydrogen: bool = True
    mix: tuple | None = None
    migration: bool = False
    n: int = 200
    h_wall: float = 5e-10
    co2_bulk: float = CO2_BULK
    mu: float | None = None


def per_electron(mix=None, hydrogen=True):
    """CO2 used and OH- made per electron (Eqs. 15 and 16, with hydrogen in Eq. 16 when asked)."""
    mix = TABLE3 if mix is None else dict(mix)
    co2 = sum(e * PRODUCTS[p][1] for p, e in mix.items())
    oh = sum(e * PRODUCTS[p][2] for p, e in mix.items() if hydrogen or p != "H2")
    return co2, oh


def bulk_state(khco3, k1b=K1B, k2=K2, co2=CO2_BULK):
    """Bulk equilibrium (CO2, HCO3-, CO3(2-), OH-) in mol/m3 from K+ = HCO3- + 2 CO3(2-)."""
    p = k1b * co2
    oh = 2 * khco3 / (p + np.sqrt(p * p + 8 * p * k2 * khco3))
    return 1e3 * np.array([co2, p * oh, k2 * p * oh * oh, oh])


def wall_fluxes(case):
    """CO2 consumption and OH- formation at the electrode, mol/(m2 s)."""
    co2, oh = per_electron(case.mix, case.hydrogen)
    return case.current / FARADAY * co2, case.current / FARADAY * oh


def diffusivities(case):
    """Diffusion coefficients at the viscosity of the solution (D mu / T constant, p. 164), m2/s."""
    mu = np.interp(case.khco3, VISC_C, VISC_MU) if case.mu is None else case.mu
    return np.asarray(case.diff) * case.mu_ref / mu


def mesh_faces(delta, n, h_wall):
    """Cell faces from 0 to `delta`, stretched exponentially towards the electrode; `h_wall` = 0 is uniform."""
    s = np.linspace(0.0, 1.0, n + 1)
    if h_wall <= 0 or h_wall * n >= delta:
        return delta * s

    def excess(b):
        return np.expm1(b / n) / np.expm1(b) - h_wall / delta

    b = find_roots(excess, 1e-6, 60.0, n_scan=30)["roots"]
    if len(b) != 1:
        raise RuntimeError("mesh stretching not found")
    x = delta * (1 - np.expm1(b[0] * (1 - s)) / np.expm1(b[0]))
    x[0], x[-1] = 0.0, delta
    return x


def ph_of(oh):
    """pH from OH- in mol/m3 (K1a/K1b = 1e-14)."""
    return 11.0 + np.log10(oh)


class Layer:
    """Finite volumes for the four species on a mesh refined at the electrode.

    The unknowns have shape ``(n, 4)``, species last, each divided by its bulk value. The operators are
    assembled once; the wall fluxes enter through ``shapes_d``, so a pulse needs no new operator.

    Parameters
    ----------
    case : Case
        Inputs; `Case.current` sets the wall fluxes unless others are given.
    fluxes : tuple of float, optional
        CO2 consumption and OH- formation at the electrode, mol/(m2 s).
    x_f : numpy.ndarray, optional
        Faces of the mesh; default from `mesh_faces`.
    """

    def __init__(self, case, fluxes=None, x_f=None):
        self.case = case
        self.bulk = bulk_state(case.khco3, case.k1b, case.k2, case.co2_bulk)
        self.fluxes = np.array(wall_fluxes(case) if fluxes is None else fluxes)
        self.x_f = mesh_faces(case.delta, case.n, case.h_wall) if x_f is None else x_f
        self.n = len(self.x_f) - 1
        self.x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        self.shape = (self.n, 4)
        self.diff = diffusivities(case)
        # x = 0: c = c_bulk. x = delta, outward normal +x: D dc/dx = -J_CO2 for CO2, 0 for HCO3- and
        # CO3(2-), +J_OH for OH-. In c/c_bulk; the right-hand sides are passed as vectors.
        one = np.ones((1, 4))
        self.bc = ({"a": 0.0, "b": 1.0, "d": one},
                   {"a": (self.diff * self.bulk)[None, :], "b": 0.0, "d": one})
        self.grad, self.grad_in, self.grad_wall = construct_grad(
            self.shape, self.x_f, self.x_c, self.bc, shapes_d=((1, 4), (1, 4)))
        self.div = construct_div(self.shape, self.x_f, nu=0)
        self.d_face = construct_coefficient_matrix(-self.diff[None, :], self.shape, axis=0)
        self.lap = self.div @ self.d_face @ self.grad
        k = case.k1b / 1e3, case.k2 / 1e3                      # m3/mol
        self.k1b, self.k2 = k
        self.k1f, self.k2f = case.k1f / 1e3, case.k2f / 1e3    # m3/(mol s)
        if case.migration:
            self._prepare_migration()

    def _prepare_migration(self):
        """Face interpolation of the cells (bulk value at x = 0) and the row sum over the charges."""
        n, w = self.n, (self.x_f[1:-1] - self.x_c[:-1]) / np.diff(self.x_c)
        left, right = np.append(1 - w, 1.0), np.append(0.0, w)  # face i from cells i - 1 and i
        self.to_face = kron(diags_array([left, right], offsets=(-1, 0), shape=(n + 1, n)), eye_array(4), format="csc")
        q = np.broadcast_to((CHARGE * self.bulk)[None, None, :], (n + 1, 4, 4))
        self.charge_sum = construct_coefficient_matrix(q, ((n + 1, 4, 1), (n + 1, 1, 4)))

    def _migration(self, u, grad_u):
        """Migration flux -D z c K'/K (K+ does not move) and its Jacobian, per bulk value."""
        face = (self.to_face @ u.ravel()).reshape(-1, 4)
        face[0] = 1.0
        kp, dkp = face @ (CHARGE * self.bulk), grad_u @ (CHARGE * self.bulk)
        pre = -self.diff * CHARGE * np.ones((self.n + 1, 1))
        pre[-1] = 0.0                                          # the wall flux is the total flux
        flux = pre * face * (dkp / kp)[:, None]
        shape = (self.n + 1, 4)
        a = construct_coefficient_matrix(pre * (dkp / kp)[:, None], shape)
        b = construct_coefficient_matrix(pre * face / kp[:, None], shape)
        c = construct_coefficient_matrix(pre * face * (dkp / kp**2)[:, None], shape)
        jac = a @ self.to_face + b @ self.charge_sum @ self.grad - c @ self.charge_sum @ self.to_face
        return flux, jac

    def reaction(self, u):
        """Rates of formation per bulk value and their exact Jacobian blocks."""
        b, kw = self.bulk, self.case.kw
        co2, hco3, co3, oh = (u * b).T
        gap = co2 - hco3 / (self.k1b * oh)                     # zero at equilibrium of (3b)
        freq = self.k1f * oh + kw
        r1 = freq * gap
        r2 = self.k2f * (hco3 * oh - co3 / self.k2)
        rate = np.stack([-r1, r1 - r2, r2, -r1 - r2], axis=1) / b
        zero = np.zeros_like(co2)
        d1 = np.stack([freq, -freq / (self.k1b * oh), zero,
                       self.k1f * gap + freq * hco3 / (self.k1b * oh**2)], axis=1)
        d2 = np.stack([zero, self.k2f * oh, zero - self.k2f / self.k2, self.k2f * hco3], axis=1)
        jac = np.stack([-d1, d1 - d2, d2, -d1 - d2], axis=1) * b[None, None, :] / b[None, :, None]
        return rate, construct_coefficient_matrix(jac, ((self.n, 4, 1), (self.n, 1, 4)))

    def wall_vector(self, part):
        """Right-hand sides at the electrode for a fraction `part` of the wall fluxes."""
        return part * np.array([-self.fluxes[0], 0.0, 0.0, self.fluxes[1]])

    def net_inflow(self, u, part=1.0):
        """Flux in at the bulk face minus flux out at the electrode, per species, mol/(m2 s); no migration."""
        grad_u = (self.grad @ u.ravel() + self.grad_in @ np.ones(4)
                  + self.grad_wall @ self.wall_vector(part)).reshape(-1, 4)
        flux = -self.diff * grad_u * self.bulk
        return flux[0] - flux[-1]

    def inventory(self, u):
        """Moles of each species in the layer, mol/m2."""
        return np.diff(self.x_f) @ (u * self.bulk)

    def residual(self, u, part=1.0, dt=None, u_old=None):
        """Balance ``div(N) - r (+ du/dt) = 0`` per bulk value, with its exact Jacobian."""
        grad_u = (self.grad @ u.ravel() + self.grad_in @ np.ones(4)
                  + self.grad_wall @ self.wall_vector(part)).reshape(-1, 4)
        flux = -self.diff * grad_u
        rate, jac_r = self.reaction(u)
        jac = self.lap - jac_r
        if self.case.migration:
            extra, jac_m = self._migration(u, grad_u)
            flux = flux + extra
            jac = jac + self.div @ jac_m
        res = (self.div @ flux.ravel()).reshape(self.shape) - rate
        if dt is not None:
            res = res + (u - u_old) / dt
            jac = jac + diags_array(np.full(4 * self.n, 1 / dt), format="csc")
        return res, jac

    def solve(self, u, part=1.0, dt=None, tol=1e-9, maxfev=40, u_old=None):
        """One Newton solve from the guess `u`; returns the state and whether it converged with positive ions."""
        sol = newton(self.residual, u, args=(part, dt, u_old), tol=tol, rtol=tol, maxfev=maxfev,
                     backward_tol=max(tol, 1e-8), stagnation=True)
        return sol.x, bool(sol.success and np.all(sol.x[:, 1:] > 0))

    def steady(self, guess=None, tol=1e-9):
        """Steady state, from `guess` or from the bulk state with continuation in the current when needed."""
        if guess is not None and guess.shape == self.shape:
            u, ok = self.solve(guess, tol=tol)
            if ok:
                return u
        for steps in (1, 5, 20, 80):
            u = np.ones(self.shape)
            for part in np.linspace(0, 1, steps + 1)[1:]:
                u, ok = self.solve(u, part, tol=tol)
                if not ok:
                    break
            if ok:
                return u
        raise RuntimeError(f"no steady state with positive ions for {self.case}")

    def surface(self, u, part=1.0):
        """State at the electrode face: dict of pH and concentrations in mol/L."""
        bc = (self.bc[0], {**self.bc[1], "d": self.wall_vector(part)[None, :]})
        value, _ = compute_boundary_values(u, self.x_f, self.x_c, bc[1], bound_id=1)
        c = value.ravel() * self.bulk
        return {"pH": float(ph_of(c[3])), "co2": c[0] / 1e3, "hco3": c[1] / 1e3, "co3": c[2] / 1e3, "oh": c[3] / 1e3}


def surface_state(case, **kw):
    """Steady state at the electrode for one `Case`."""
    layer = Layer(case)
    return layer.surface(layer.steady(**kw))


def _doubled_step(layer, u, slope, part, step, tol, extrapolate):
    """One backward Euler step, whole and in two halves, with the moles that crossed the faces in it.

    None when a solve fails or an ion turns negative."""
    guess = u + step * slope
    if np.any(guess[:, 1:] <= 0):
        guess = u
    whole, ok = layer.solve(guess, part, step, tol, u_old=u)
    if ok:
        mid, ok = layer.solve((u + whole) / 2, part, step / 2, tol, u_old=u)
    if ok:
        half, ok = layer.solve(whole, part, step / 2, tol, u_old=mid)
    if not ok:
        return None
    new = 2 * half - whole if extrapolate else half
    if not np.all(new[:, 1:] > 0):
        return None
    inflow = step / 2 * (layer.net_inflow(mid, part) + layer.net_inflow(half, part))
    if extrapolate:
        inflow = 2 * inflow - step * layer.net_inflow(whole, part)
    return new, inflow


@lru_cache(maxsize=64)
def run_pulse(case, t_on=5.0, t_off=5.0, phases=2, dt0=1e-7, growth=1.2, dt_max=0.1, tol=1e-8, extrapolate=True):
    """March a square current pulse from the bulk state.

    Backward Euler with step doubling: each step is taken once whole and once in two halves, and
    ``2 u_halves - u_whole`` is kept (second order in the step), or ``u_halves`` alone when `extrapolate` is
    False (first order). After each switch of the current the step
    starts at `dt0` and grows by `growth` up to `dt_max`. A step that fails or gives a negative ion is halved.

    Returns
    -------
    dict
        Kept in memory for the run, so a repeated case costs nothing: do not change it in place. ``t``, ``pH``, ``co2``,
        ``co3``, ``oh`` (mol/L), ``phase``, one entry per step and one just after each switch. ``balance``: largest
        difference over the steps between the change of the carbon and the alkalinity in the layer and what crossed
        its faces, mol/m2.
    """
    layer = Layer(case)
    u, t, out = np.ones(layer.shape), 0.0, []
    slope = np.zeros(layer.shape)                              # of the last step, for the Newton guess
    end = 0.0
    # carbon = CO2 + HCO3- + CO3(2-); alkalinity = HCO3- + 2 CO3(2-) + OH-
    count = np.array([[1.0, 1.0, 1.0, 0.0], [0.0, 1.0, 2.0, 1.0]])
    held, crossed, balance = count @ layer.inventory(u), np.zeros(2), np.zeros(2)
    for phase in range(phases):
        part = 1.0 if phase % 2 == 0 else 0.0
        end += t_on if phase % 2 == 0 else t_off
        s = layer.surface(u, part)
        out.append((t, s["pH"], s["co2"], phase, s["co3"], s["oh"]))
        dt = dt0
        slope = 0 * slope
        while end - t > 1e-10:
            step = min(dt, end - t)
            if 0 < end - t - step < 1e-3 * step:
                step = end - t
            for _ in range(20):
                taken = _doubled_step(layer, u, slope, part, step, tol, extrapolate)
                if taken is not None:
                    break
                step /= 2
            else:
                raise RuntimeError(f"time step below {step:.1e} s at t = {t:.4g} s")
            new, inflow = taken
            slope, u, t = (new - u) / step, new, t + step
            crossed += count @ inflow
            balance = np.maximum(balance, np.abs(count @ layer.inventory(u) - held - crossed))
            s = layer.surface(u, part)
            out.append((t, s["pH"], s["co2"], phase, s["co3"], s["oh"]))
            dt = min(step * growth, dt_max)
        t = end
    a = np.array(out)
    return {"t": a[:, 0], "pH": a[:, 1], "co2": a[:, 2], "phase": a[:, 3].astype(int), "co3": a[:, 4], "oh": a[:, 5],
            "balance": balance}


def pulse_end(p, phase):
    """pH and CO2 at the end of a phase of a pulse."""
    i = np.flatnonzero(p["phase"] == phase)[-1]
    return float(p["pH"][i]), float(p["co2"][i])


def pulse_mean_co2(p, phases):
    """Time mean of the surface CO2 over the first `phases` phases, trapezoidal over the steps."""
    area = sum(np.trapezoid(p["co2"][p["phase"] == k], p["t"][p["phase"] == k]) for k in range(phases))
    return float(area / p["t"][p["phase"] == phases - 1][-1])


def pulse_at(p, t, name, period=5.0):
    """Linear interpolation of a pulse record at times `t`, inside the phase each time belongs to."""
    t = np.asarray(t, float)
    k = np.minimum((t // period).astype(int), p["phase"].max())
    return np.array([np.interp(a, p["t"][p["phase"] == b], p[name][p["phase"] == b]) for a, b in zip(t, k)])


def limits(case):
    """Surface state in the two limits, from the integrated balances of carbon and alkalinity.

    Both take reaction (4) at equilibrium. ``"equilibrium"``: reaction (3b) at equilibrium as well.
    ``"none"``: CO2 does not react, so its profile is a straight line. Neither has migration.
    """
    d, b, d_x = diffusivities(case), bulk_state(case.khco3, case.k1b, case.k2, case.co2_bulk), case.delta
    j_co2, j_oh = wall_fluxes(case)
    k1b, k2 = case.k1b / 1e3, case.k2 / 1e3
    alk = d[3] * b[3] + d[1] * b[1] + 2 * d[2] * b[2] + j_oh * d_x
    out = {}
    for name, reacts in (("equilibrium", True), ("none", False)):
        carbon = d[1] * b[1] + d[2] * b[2] + (d[0] * b[0] - j_co2 * d_x if reacts else 0.0)

        def bicarbonate(oh):
            return carbon / (d[1] + d[2] * k2 * oh + (d[0] / (k1b * oh) if reacts else 0.0))

        def balance(lg):
            oh = 10.0**lg
            return (d[3] * oh + bicarbonate(oh) * (d[1] + 2 * d[2] * k2 * oh)) / alk - 1

        r = find_roots(balance, -6.0, 5.0, n_scan=60, xtol=1e-14)["roots"]
        if len(r) != 1:
            raise RuntimeError(f"{len(r)} roots in the limit {name}")
        oh = 10.0**r[0]
        co2 = bicarbonate(oh) / (k1b * oh) if reacts else b[0] - j_co2 * d_x / d[0]
        out[name] = {"pH": float(ph_of(oh)), "co2": co2 / 1e3}
    return out


def crossover_ph(k1f=K1F, kw=KW_WENG):
    """pH at which CO2 reacts equally fast with OH- and with water, kw = k1f [OH-]."""
    return 14.0 + np.log10(kw / k1f)


def _route(case, n):
    """Integrator and wall pH of the route without pymrm, shared by `rest_equilibrium_route` and `rest_course`."""
    d, b = diffusivities(case), bulk_state(case.khco3, case.k1b, case.k2, case.co2_bulk)
    k1b, k2 = case.k1b / 1e3, case.k2 / 1e3
    j_co2, j_oh = wall_fluxes(case)
    h = case.delta / n
    scale = np.array([b[0], b[1] + b[2], b[3] + b[1] + 2 * b[2]])

    def split(tot, q):
        p = 1 + 2 * k2 * tot - k2 * q                          # k2 O^2 + p O + (T - Q) = 0
        s = np.sqrt(p * p + 4 * k2 * (q - tot))
        oh = np.where(p > 0, 2 * (q - tot) / (s + np.abs(p)), (s - p) / (2 * k2))
        hco3 = tot / (1 + k2 * oh)
        return oh, hco3, k2 * oh * hco3

    def rhs(_, y, on):
        co2, tot, q = y.reshape(n, 3).T * scale[:, None]
        oh, hco3, co3 = split(tot, q)
        c = np.vstack([b, np.stack([co2, hco3, co3, oh], axis=1)])
        flux = -d * np.diff(c, axis=0) / h
        flux[0] *= 2                                           # half cell to the bulk
        f3 = np.zeros((n + 1, 3))
        f3[:-1] = np.stack([flux[:, 0], flux[:, 1] + flux[:, 2], flux[:, 3] + flux[:, 1] + 2 * flux[:, 2]], axis=1)
        f3[-1] = on * j_co2, 0.0, -on * j_oh
        r1 = (case.k1f / 1e3 * oh + case.kw) * (co2 - hco3 / (k1b * oh))
        dy = -np.diff(f3, axis=0) / h
        dy[:, 0] -= r1
        dy[:, 1] += r1
        return (dy / scale).ravel()

    band = diags_array([np.ones(n - abs(k)) for k in (-1, 0, 1)], offsets=(-1, 0, 1)).toarray()
    pattern = csc_array(np.kron(band, np.ones((3, 3))))

    def march(y, on, time, **kw):
        sol = solve_ivp(rhs, (0, time), y, method="BDF", rtol=1e-7, atol=1e-10, args=(on,), jac_sparsity=pattern, **kw)
        if sol.status != 0:
            raise RuntimeError(sol.message)
        return sol

    def wall_ph(y, on):
        _, tot, q = y.reshape(n, 3)[-1] * scale
        oh, hco3, co3 = split(tot, q)
        carbon = d[1] * hco3 + d[2] * co3
        alk = d[3] * oh + d[1] * hco3 + 2 * d[2] * co3 + on * j_oh * h / 2

        def wall(lg):
            o = 10.0**lg
            return (d[3] * o + carbon * (d[1] + 2 * d[2] * k2 * o) / (d[1] + d[2] * k2 * o)) / alk - 1

        r = find_roots(wall, -6.0, 5.0, n_scan=60)["roots"]
        if len(r) != 1:
            raise RuntimeError("wall value of the second route not found")
        return float(ph_of(10.0**r[0]))

    return march, wall_ph


@lru_cache(maxsize=64)
def rest_equilibrium_route(case, t_on=5.0, t_off=5.0, n=200):
    """pH at the electrode at the end of the current and of the rest, by a route without pymrm.

    Reaction (4) is at equilibrium. Unknowns: CO2, T = HCO3- + CO3(2-) and Q = OH- + HCO3- + 2 CO3(2-) in the
    cells of a uniform mesh; method of lines with scipy's BDF. The wall value during the current comes from
    the wall fluxes of T (zero) and Q over the last half cell.
    """
    march, wall_ph = _route(case, n)
    y, out = np.ones(3 * n), []
    for on, time in ((1.0, t_on), (0.0, t_off)):
        y = march(y, on, time).y[:, -1]
        out.append(wall_ph(y, on))
    return tuple(out)


@lru_cache(maxsize=64)
def rest_course(case, t_on=5.0, t_max=20.0, n=200):
    """pH at the electrode as a function of the time since the current stopped, up to `t_max`.

    The route of `rest_equilibrium_route`, with the dense output of the integrator during the rest.
    """
    march, wall_ph = _route(case, n)
    y = march(np.ones(3 * n), 1.0, t_on).y[:, -1]
    rest = march(y, 0.0, t_max, dense_output=True)
    return lambda t: wall_ph(rest.sol(t), 0.0)


def return_time(case, within=0.3, t_on=5.0, t_max=25.0):
    """Time of rest after which the pH at the electrode is within `within` of that of the bulk, s."""
    course = rest_course(case, t_on, t_max)
    target = ph_of(bulk_state(case.khco3, case.k1b, case.k2, case.co2_bulk)[3]) + within
    r = find_roots(lambda t: course(t) - target, 0.5, t_max, n_scan=25, xtol=1e-6)["roots"]
    if len(r) != 1:
        raise RuntimeError(f"{len(r)} return times")
    return float(r[0])


class Figures:
    """Steady symbols of Figs. 6 and 8 as model residuals, with warm starts for the fits.

    Parameters
    ----------
    fig6 : sequence of (panel, delta in m, KHCO3 in mol/L, current in A/m2, pH)
    fig8 : sequence of dict with the partial currents (A/m2) keyed by product, ``pH`` and ``co2`` (mol/L)
    """

    def __init__(self, fig6, fig8):
        self.fig6, self.fig8 = list(fig6), list(fig8)
        self._warm = {}

    def _surface(self, key, case, fluxes=None):
        layer = Layer(case, fluxes)
        u = layer.steady(self._warm.get(key))
        self._warm[key] = u
        return layer.surface(u)

    def ph6(self, case):
        """Surface pH at every symbol of Fig. 6."""
        return np.array([self._surface(("6", i), replace(case, delta=d, khco3=c, current=j))["pH"]
                         for i, (_, d, c, j, _) in enumerate(self.fig6)])

    def state8(self, case):
        """Surface pH and CO2 (mol/L) at every potential of Fig. 8 (0.1 M, 0.1 mm)."""
        out = []
        for i, row in enumerate(self.fig8):
            total = sum(row["mix"].values())
            mix = tuple((p, v / total) for p, v in row["mix"].items())
            s = self._surface(("8", i), replace(case, khco3=0.1, delta=1e-4, current=total, mix=mix))
            out.append((s["pH"], s["co2"]))
        return np.array(out)

    def gaps(self, case):
        """Model minus figure: pH of Fig. 6, pH of Fig. 8, relative CO2 of Fig. 8."""
        s = self.state8(case)
        return (self.ph6(case) - np.array([r[4] for r in self.fig6]),
                s[:, 0] - np.array([r["pH"] for r in self.fig8]),
                s[:, 1] / np.array([r["co2"] for r in self.fig8]) - 1)

    def fit(self, make_case, start, bounds):
        """Least squares on all symbols of Figs. 6 and 8 at once, equal weights (0.01 pH, 1 % CO2)."""
        def fun(p):
            return np.concatenate(self.gaps(make_case(p))) / 0.01
        s = least_squares(fun, start, bounds=bounds, diff_step=2e-3, x_scale=np.abs(start), xtol=1e-6, ftol=1e-6)
        if not s.success:
            raise RuntimeError("fit did not converge")
        cov = np.linalg.pinv(s.jac.T @ s.jac) * 2 * s.cost / (len(s.fun) - len(s.x))
        return s.x, np.sqrt(np.diag(cov)), s.nfev


# --- studies: one function per result, so that a break row reruns the same code with a defect ---------------

def study_steady(base, refs, kw=KW_WENG):
    """Headline steady state, its two limits, the state with CO2 + H2O, and the gap to the check values."""
    s, lim = surface_state(base), limits(base)
    w = surface_state(replace(base, kw=kw))
    return {"oh_per_electron": per_electron(base.mix, base.hydrogen)[1],
            "base_pH": s["pH"], "base_co2": s["co2"],
            "equilibrium_pH": lim["equilibrium"]["pH"], "equilibrium_co2": lim["equilibrium"]["co2"],
            "none_pH": lim["none"]["pH"], "none_co2": lim["none"]["co2"],
            "position": (lim["none"]["co2"] - s["co2"]) / (lim["none"]["co2"] - lim["equilibrium"]["co2"]),
            "water_pH": w["pH"], "water_co2": w["co2"], "crossover_pH": crossover_ph(base.k1f, kw),
            "colloc_gap_pH": abs(s["pH"] - refs["pH"]), "colloc_gap_co2": abs(s["co2"] / refs["co2"] - 1)}


def study_limits(base, fast=1e8, slow=1e-7, k2f_fast=1e13, k2f_slow=1e12):
    """Finite volumes with k1f times `fast` and times `slow`, and reaction (4) made fast, against `limits`."""
    lim = limits(base)
    e = surface_state(replace(base, k1f=base.k1f * fast, k2f=k2f_fast))
    n = surface_state(replace(base, k1f=base.k1f * slow, k2f=k2f_slow))
    return {"limit_gap_equilibrium": abs(e["pH"] - lim["equilibrium"]["pH"]),
            "limit_gap_none": abs(n["pH"] - lim["none"]["pH"])}


def study_fig6a(base, figures):
    """Largest pH gap over the 14 symbols of Fig. 6a."""
    gap = figures.ph6(base) - np.array([r[4] for r in figures.fig6])
    return {"fig6a_gap": float(np.abs(gap[[r[0] == "a" for r in figures.fig6]]).max())}


def study_free_fit(base, figures, start=(8.5, 1.19, 0.923, 1.0), made_with=None):
    """Free fit of k2f, both ion coefficients and the reference viscosity to Figs. 6 and 8.

    `made_with`: replace the figures by points computed with this `Case` (a test of the fit itself).
    """
    if made_with is not None:
        s8 = figures.state8(made_with)
        figures = Figures([(*r[:4], p) for r, p in zip(figures.fig6, figures.ph6(made_with))],
                          [{**r, "pH": a, "co2": b} for r, (a, b) in zip(figures.fig8, s8)])
    x, err, _ = figures.fit(lambda p: free_case(base, p), list(start), ([7, .3, .3, .5], [10., 3, 3, 2]))
    return {"free_fit_ratio": x[1] / x[2], "x": x, "err": err}


def free_case(base, p):
    """`Case` with log10 k2f, D(HCO3-) and D(CO3(2-)) in 1e-9 m2/s and a factor on the reference viscosity."""
    return replace(base, k2f=10 ** p[0], diff=(D_PRINTED[0], p[1] * 1e-9, p[2] * 1e-9, D_PRINTED[3]),
                   mu_ref=1.003 * p[3])


def study_pulse(base, printed=(9.79, 8.31, 0.0263), mean_phases=4):
    """The paper's pulse with the paper's scheme, against the three numbers printed on p. 171."""
    p = run_pulse(base, phases=mean_phases)
    on, off, mean = pulse_end(p, 0)[0], pulse_end(p, 1)[0], pulse_mean_co2(p, mean_phases)
    return {"pulse_on_pH": on, "pulse_rest_pH": off, "pulse_mean_co2": mean,
            "pulse_gap_on": abs(on - printed[0]), "pulse_gap_rest": abs(off - printed[1]),
            "pulse_gap_mean": abs(mean - printed[2]), "record": p}


def study_rest(base, kw=KW_WENG, k1fs=(K1F, 2.23e3, 1.42 * K1F)):
    """pH after the rest with and without CO2 + H2O for several k1f; the smallest drop is the claim."""
    rest = {k: (pulse_end(run_pulse(replace(base, k1f=k, kw=0.0)), 1)[0],
                pulse_end(run_pulse(replace(base, k1f=k, kw=kw)), 1)[0]) for k in k1fs}
    return {"water_rest_pH": rest[k1fs[0]][1], "rest_drop_min": min(a - b for a, b in rest.values()), "rest": rest}


def study_second_route(base, kw=KW_WENG, kw_second=KW_WENG):
    """pH after the rest from the four-species march and from the route with reaction (4) at equilibrium."""
    first = pulse_end(run_pulse(replace(base, kw=kw)), 1)[0]
    second = rest_equilibrium_route(replace(base, kw=kw_second))[1]
    return {"route_gap": abs(first - second), "routes": (first, second)}


def study_half_molar(base, kw=KW_WENG):
    """What CO2 + H2O takes off the pH after the rest in 0.5 M KHCO3 (second route)."""
    off, on = (rest_equilibrium_route(replace(base, khco3=0.5, kw=k))[1] for k in (0.0, kw))
    return {"rest_drop_half_molar": off - on}


def study_grid(base, h_finest=5e-10, ns=(50, 100, 200, 400, 800), tol_loose=1e-1):
    """Self-convergence of the surface pH on nested meshes, and what the Newton tolerance adds to it."""
    faces = mesh_faces(base.delta, max(ns), h_finest)

    def solve(n, tol=1e-9):
        layer = Layer(base, x_f=faces[::max(ns) // n])
        return layer.surface(layer.steady(tol=tol))["pH"]

    r = observed_orders(solve, ns)
    finest = abs(r["values"][-1] - r["values"][-2])
    return {"grid_order": float(r["orders"][-1]), "grid_orders": np.array(r["orders"]), "grid_values": np.array(r["values"]),
            "grid_limit": float(r["extrapolated"]), "newton_share": abs(solve(ns[-1], tol_loose) - r["values"][-1]) / finest}


def study_time(base, extrapolate=True, levels=(1, 2, 4, 8)):
    """Self-convergence of the pH after the rest when the whole step schedule is refined."""
    def solve(m):
        p = run_pulse(base, dt0=4e-7 / m, growth=1.2 ** (4 / m), dt_max=0.4 / m, extrapolate=extrapolate)
        return pulse_end(p, 1)[0]

    r = observed_orders(solve, levels)
    return {"time_order": float(r["orders"][-1]), "time_orders": np.array(r["orders"]), "time_error": float(r["error_estimate"])}


def study_corrections(base, figures):
    """Largest pH gaps on Fig. 6 for the inputs as printed and corrected, and with k2f fitted once per order."""
    printed = replace(base, diff=D_PRINTED)
    a = np.array([r[0] == "a" for r in figures.fig6])

    def worst(case, panel=slice(None)):
        return float(np.abs(figures.gaps(case)[0][panel]).max())

    def fitted(case):
        x, _, _ = figures.fit(lambda p: replace(case, k2f=10 ** p[0]), [8.5], ([7], [10.0]))
        return 10 ** x[0]

    k_both, k_printed = fitted(base), fitted(printed)
    return {"fig6a_as_printed": worst(replace(printed, hydrogen=False), a), "fig6a_with_hydrogen": worst(printed, a),
            "fig6_fitted_corrected": worst(replace(base, k2f=k_both)),
            "fig6_fitted_printed": worst(replace(printed, k2f=k_printed)), "k2f_corrected": k_both, "k2f_printed": k_printed}


def study_return(base, kw=KW_WENG, k1f=K1F, within=0.3):
    """Rest after which the pH is within `within` of the bulk value, paper's scheme and with CO2 + H2O."""
    case = replace(base, k1f=k1f)
    return {"return_paper_s": return_time(replace(case, kw=0.0), within), "return_water_s": return_time(replace(case, kw=kw), within)}


def study_fig8_water(base, figures, kw=KW_WENG, small=14.0):
    """What CO2 + H2O takes off the steady pH at the potentials of Fig. 8, below and above `small` A/m2."""
    s, w = figures.state8(replace(base, kw=0.0)), figures.state8(replace(base, kw=kw))
    drop, low = s[:, 0] - w[:, 0], np.array([sum(r["mix"].values()) < small for r in figures.fig8])
    return {"fig8_drop_small_min": float(drop[low].min()), "fig8_drop_small_max": float(drop[low].max()),
            "fig8_drop_rest_max": float(drop[~low].max()), "n_small": int(low.sum()), "paper": s, "water": w}


def study_between(base, figures, current_factor=1.0):
    """How many states of Fig. 6 have the CO2 and the pH between the two limits of `limits`."""
    co2, ph, negative = 0, 0, 0
    for _, delta, khco3, current, _ in figures.fig6:
        case = replace(base, delta=delta, khco3=khco3, current=current * current_factor)
        s, lim = surface_state(case), limits(case)
        e, n = lim["equilibrium"], lim["none"]
        co2 += e["co2"] < s["co2"] < n["co2"]
        negative += s["co2"] < 0
        ph += min(e["pH"], n["pH"]) <= s["pH"] <= max(e["pH"], n["pH"])
    return {"between_co2": co2, "between_pH": ph, "n_negative": negative}


def study_fig6_other(base, figures, mu_water=0.890):
    """Largest pH gaps on Fig. 6b (both corrections, and hydrogen alone) and on Fig. 6a with `mu_water` as reference."""
    measured = np.array([r[4] for r in figures.fig6])
    a = np.array([r[0] == "a" for r in figures.fig6])

    def worst(case, panel):
        return float(np.abs(figures.ph6(case) - measured)[panel].max())

    return {"fig6b_gap": worst(base, ~a), "fig6b_with_hydrogen": worst(replace(base, diff=D_PRINTED), ~a),
            "fig6a_water_viscosity": worst(replace(base, mu_ref=mu_water), a)}

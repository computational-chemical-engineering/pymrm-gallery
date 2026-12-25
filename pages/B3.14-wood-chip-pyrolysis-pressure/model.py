"""Pyrolysis of a dry wood sphere: the model of Park, Atreya and Baum (2010) with and without its pressure equation.

Two routes to the same equations (Combust. Flame 157, 481-494, Eqs. 2 to 15):

- `Sphere`: pymrm finite volumes, one Newton system per implicit step, variable-step BDF2, first-order upwind gas;
- `march`: method of lines with second-order upwind gas, integrated by LSODA (scipy), compiled with numba.

Each route solves two models. `full` has Darcy's law and gas stored in the pores. `outflow` leaves both out: the gas that is
made flows out at once, at the outside pressure. The pressure, and an estimate of the oil that it costs, are calculated
afterwards from that flow (:func:`afterwards`).
"""

import warnings
from dataclasses import dataclass, field, replace
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from numba import njit
from pymrm import NumJac, construct_div, construct_grad, newton
from pymrm.checks import check_jacobian, find_roots, observed_orders
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.optimize import least_squares

RG = 8.314          # J/(mol K), Table 7
SIGMA = 5.67e-8     # W/(m2 K4), Table 7
T_GAS = {638.0: 585.0, 688.0: 635.0, 736.0: 670.0, 783.0: 720.0, 831.0: 770.0, 879.0: 820.0}  # Table 8, K
T_FURNACE = tuple(T_GAS)
LAMBDA_TABLE = ((0.1046 + 2 * 0.255) / 3, (0.071 + 2 * 0.105) / 3)   # Table 7: tangential = grain
LAMBDA_TEXT = ((2 * 0.1046 + 0.255) / 3, (2 * 0.071 + 0.105) / 3)    # text, pp. 491-492: tangential = radial


@dataclass(frozen=True)
class Wood:
    """One case: a sphere in a furnace. Defaults are Tables 7, 8 and 10 of the paper; SI units, K.

    ``perm_wood`` and ``perm_char`` multiply the two printed permeabilities separately, ``crack`` both cracking
    rates, ``gas_heat`` the heat taken up by the flowing gas (0 leaves it out). Reactions: t, g, is, c, c2, g2.
    """

    Tf: float = 831.0
    Tg: float | None = None
    d: float = 0.0254
    T0: float = 310.0
    A: tuple = (1.08e10, 4.38e9, 3.75e6, 1.38e10, 1.0e5, 4.28e6)
    E: tuple = (148000.0, 152700.0, 111700.0, 161000.0, 108000.0, 108000.0)
    dh: tuple = (80e3, 80e3, 80e3, -300e3, -42e3, -42e3)
    rho_w: float = 630.0
    eps_w: float = 0.4
    lam_w: float = LAMBDA_TABLE[0]
    lam_c: float = LAMBDA_TABLE[1]
    lam_v: float = 0.0258
    B_w: float = 5e-16
    B_c: float = 1e-13
    perm_wood: float = 1.0
    perm_char: float = 1.0
    mu: float = 3.0e-5
    M_t: float = 0.11
    M_g: float = 0.038
    h: float = 20.0
    e_w: float = 0.7
    e_c: float = 0.92
    P0: float = 101300.0
    crack: float = 1.0
    gas_heat: float = 1.0
    sink_porosity: float = 0.0

    def __post_init__(self):
        if self.Tg is None:
            if float(self.Tf) not in T_GAS:
                raise ValueError(f"Tg is needed: Table 8 has no gas temperature for a furnace at {self.Tf} K")
            object.__setattr__(self, "Tg", T_GAS[float(self.Tf)])

    @property
    def rates(self):
        """Pre-exponential factors with the factor on cracking."""
        return np.array(self.A) * np.array([1, 1, 1, 1, self.crack, self.crack])


def time_scale(w):
    """Estimate of the conversion time, s, used only to scale the time axis (from the page's own runs)."""
    T = [638, 688, 736, 783, 831, 879]
    size = np.interp(w.Tf, T, [800, 440, 345, 285, 246, 219])
    slow = np.interp(w.Tf, T, [290, 92, 38, 20, 12, 7])
    return float(size * (w.d / 0.0254) ** 1.75 + slow)


# ---------------------------------------------------------------- closures
def arrhenius(w, T):
    """The six rate constants, 1/s (last axis)."""
    return w.rates * np.exp(-np.array(w.E) / (RG * np.asarray(T, float)[..., None]))


# codehealth: allow params -- one argument per physical quantity or per setting of the run
def closures(w, T, a, s, c):
    """Conversion, porosity, permeability and conductivity (below Eq. 8, below Eq. 6, Eq. 8, Eq. 12)."""
    eta = 1 - (a + s) / w.rho_w
    eps = 1 - (a + s + c) / w.rho_w * (1 - w.eps_w)
    B = (1 - eta) * w.B_w * w.perm_wood + eta * w.B_c * w.perm_char
    pore = 5e-5 * (1 - eta) + 1e-4 * eta
    lam = (1 - eta) * w.lam_w + eta * w.lam_c + eps * w.lam_v + 13.5 * SIGMA * T**3 * pore
    return eta, eps, B, lam


def heat_capacities(T):
    """Wood, char, tar, gas, J/(kg K), Table 7."""
    return (1500 + T, 420 + 2.09 * T + 6.85e-4 * T**2, -100 + 4.4 * T - 1.57e-3 * T**2,
            770 + 0.629 * T - 1.91e-4 * T**2)


def emissivity(T, e_w, e_c):
    """Eq. 15 and its slope."""
    x = np.clip((T - 450) / 100, 0, 1)
    return e_w + x * (e_c - e_w), np.where((T > 450) & (T < 550), (e_c - e_w) / 100, 0.0)


def final_temperature(w):
    """Temperature at which Eq. 14 gives no heat flux, K (Newton from the furnace temperature)."""
    T = w.Tf
    for _ in range(50):
        e, de = emissivity(T, w.e_w, w.e_c)
        f = w.h * (w.Tg - T) + SIGMA * e * (w.Tf**4 - T**4)
        step = f / (-w.h - 4 * SIGMA * e * T**3 + SIGMA * de * (w.Tf**4 - T**4))
        T -= step
        if abs(step) < 1e-12 * T:
            return float(T)
    raise RuntimeError("final temperature not found")


def tar_share(w, T):
    """Share of the wood that becomes tar at one constant temperature."""
    k = arrhenius(w, T)
    return float(k[0] / k[:3].sum())


# ---------------------------------------------------------------- route 1: pymrm
class Sphere:
    """Finite volumes with pymrm for several cases side by side.

    The state has shape (n, m, 6) for m cases: T/1000 K, wood, intermediate solid and char over the wood density,
    mole fraction of tar in the pores, and P/P0 (``full``) or the scaled molar flow through the outer face of the
    shell (``outflow``). Time is scaled per case with ``time_scale``. ``cell_surface`` names cases that take the
    surface temperature equal to that of the last cell, and ``stencil`` = () leaves the neighbouring shells out of the
    Jacobian: two defects for the break table.
    """

    def __init__(self, cases, n=60, model="full", cell_surface=(), stencil=(0,)):
        if model not in ("full", "outflow"):
            raise ValueError(f"unknown model {model!r}")
        self.cases, self.n, self.m = list(cases), n, len(cases)
        self.full = model == "full"
        self.cell = np.isin(np.arange(self.m), cell_surface)
        self.shape = (n, self.m, 6)
        names = [f for f in Wood.__dataclass_fields__ if f not in ("A", "E", "dh")]
        self.p = {f: np.array([getattr(w, f) for w in cases], float) for f in names}
        self.k0 = np.array([w.rates for w in cases])
        self.E = np.array([w.E for w in cases])
        self.dh = np.array([w.dh for w in cases])
        self.r0 = self.p["d"] / 2
        self.tref = np.array([time_scale(w) for w in cases])
        self.Nref = self.p["rho_w"] / 0.05 * self.r0 / 3 / self.tref      # mol/(m2 s)
        x_f = np.linspace(0, 1, n + 1)                                    # r/r0
        self.div = construct_div((n, self.m), x_f, nu=2)                  # nu = 2: sphere
        # r = 0: dc/dr = 0 (symmetry); r = r0: c equals the given surface value (external vector, shapes_d)
        bc = ({"a": 1, "b": 0, "d": 0}, {"a": 0, "b": 1, "d": 1})
        self.grad, _, self.grad_s = construct_grad((n, self.m), x_f, bc=bc, shapes_d=(None, (1, self.m)))
        self.gs = (self.grad_s @ np.ones(self.m)).reshape(n + 1, self.m)[-1]
        self.vol = np.diff(x_f**3)
        self.Ts_guess = self.p["T0"].copy()                               # start of the surface Newton loop
        self.jac = NumJac(self.shape, axes_blocks=[-1], axes_diagonals=list(stencil))

    def _grad(self, c, c_s):
        return (self.grad @ c.ravel() + self.grad_s @ c_s).reshape(self.n + 1, self.m) / self.r0

    def _div(self, f):
        return (self.div @ f.ravel()).reshape(self.n, self.m) / self.r0

    def _surface_temperature(self, T, lam):
        """lambda dT/dr = h (Tg - T) + sigma e (Tf^4 - T^4) at r = r0 (Eq. 14), by Newton on the surface value."""
        p, Ts = self.p, self.Ts_guess
        g0 = self._grad(T, np.zeros(self.m))[-1]
        slope = lam[-1] * self.gs / self.r0
        for _ in range(40):
            e, de = emissivity(Ts, p["e_w"], p["e_c"])
            f = p["h"] * (p["Tg"] - Ts) + SIGMA * e * (p["Tf"]**4 - Ts**4) - lam[-1] * g0 - slope * Ts
            step = f / (-p["h"] - 4 * SIGMA * e * Ts**3 + SIGMA * de * (p["Tf"]**4 - Ts**4) - slope)
            Ts = Ts - step
            if np.abs(step).max() < 1e-9:
                break
        self.Ts_guess = Ts
        return np.where(self.cell, T[-1], Ts)

    def _heat_flux(self, T, Ts, lam, lam_f):
        """Heat flux into the sphere at the faces, W/m2."""
        q = lam_f * self._grad(T, Ts)
        if self.cell.any():
            p = self.p
            e, _ = emissivity(Ts, p["e_w"], p["e_c"])
            q[-1] = np.where(self.cell, p["h"] * (p["Tg"] - Ts) + SIGMA * e * (p["Tf"]**4 - Ts**4), q[-1])
        return q

    @staticmethod
    def _harmonic(c):
        """Harmonic mean on the inner faces; the last cell at the surface."""
        f = np.empty((c.shape[0] + 1,) + c.shape[1:])
        f[0], f[-1] = c[0], c[-1]
        f[1:-1] = 2 * c[1:] * c[:-1] / (c[1:] + c[:-1])
        return f

    def physics(self, u):
        """All balances at state ``u``: storage terms, rates, outflows."""
        p = self.p
        T, y = 1000 * u[..., 0], u[..., 4]
        a, s, c = (u[..., j] * p["rho_w"] for j in (1, 2, 3))
        P = u[..., 5] * p["P0"] if self.full else np.broadcast_to(p["P0"], T.shape)
        eta = 1 - (a + s) / p["rho_w"]
        eps = 1 - (a + s + c) / p["rho_w"] * (1 - p["eps_w"])
        lam = ((1 - eta) * p["lam_w"] + eta * p["lam_c"] + eps * p["lam_v"]
               + 13.5 * SIGMA * T**3 * (5e-5 * (1 - eta) + 1e-4 * eta))
        conc = P / (RG * T)                                               # mol/m3 of pore
        rho_t, rho_g = p["M_t"] * y * conc, p["M_g"] * (1 - y) * conc
        k = self.k0 * np.exp(-self.E / (RG * T[..., None]))
        Ts = self._surface_temperature(T, lam)
        T_f = np.concatenate([T[:1], 0.5 * (T[1:] + T[:-1]), Ts[None]])
        if self.full:                      # N = -B P/(mu R T) dP/dr, written with P^2
            B = (1 - eta) * p["B_w"] * p["perm_wood"] + eta * p["B_c"] * p["perm_char"]
            N = -self._harmonic(B) / (2 * p["mu"] * RG * T_f) * self._grad(P**2, p["P0"]**2)
        else:                              # the flow itself is the unknown
            N = np.concatenate([np.zeros((1, self.m)), u[..., 5] * self.Nref])
        y_up = np.concatenate([y[:1], np.where(N[1:-1] >= 0, y[:-1], y[1:]), y[-1:]])
        flux_t, flux_g = p["M_t"] * N * y_up, p["M_g"] * N * (1 - y_up)   # kg/(m2 s)
        r_t, r_g, r_is = (k[..., j] * a for j in range(3))
        r_c = k[..., 3] * s
        z = rho_t * np.where(p["sink_porosity"] > 0, eps, 1.0)            # Eq. 5 as printed: no porosity in the sink
        r_c2, r_g2 = k[..., 4] * z, k[..., 5] * z
        S_t, S_g = r_t - r_c2 - r_g2, r_g + r_g2
        cw, cc, ct, cg = heat_capacities(T)
        cap = cw * (a + s) + cc * c + (eps * (ct * rho_t + cg * rho_g) if self.full else 0.0)
        Q = -sum(r * self.dh[:, j] for j, r in enumerate((r_t, r_g, r_is, r_c, r_c2, r_g2)))
        carried = (ct * (self._div(flux_t * T_f) - T * self._div(flux_t))
                   + cg * (self._div(flux_g * T_f) - T * self._div(flux_g)))
        heat = self._div(self._heat_flux(T, Ts, lam, self._harmonic(lam))) - p["gas_heat"] * carried + Q
        store = np.stack([T, a, s, c, eps * rho_t if self.full else 0 * T, eps * conc if self.full else 0 * T], -1)
        rate = np.stack([heat, -(r_t + r_g + r_is), r_is - r_c, r_c + r_c2, S_t - self._div(flux_t),
                         S_t / p["M_t"] + S_g / p["M_g"] - self._div(N)], -1)
        area = 3 / self.r0 / p["rho_w"]
        out = np.stack([area * flux_t[-1], area * flux_g[-1], self.vol @ (r_c2 + r_g2) / p["rho_w"]])
        return store, rate, cap, out, (Ts, N, T_f, eta, r_t, r_c2 + r_g2)

    def _residual(self, v, a0, old, dt):
        """Scaled residual of one BDF step; ``old`` is the history part of the time derivative."""
        store, rate, cap, _, _ = self.physics(v)
        dt = dt * self.tref[:, None]
        e = np.empty_like(v)
        e[..., 0] = (cap * (a0 * store[..., 0] + old[..., 0]) - dt[:, 0] * rate[..., 0]) / 1e6
        if self.full:
            scale = np.concatenate([[1, 1, 1], [2e-3, 2e-2]])[None] * np.r_[[630.0] * 3, 630.0, 630.0]
            e[..., 1:] = (a0 * store[..., 1:] + old[..., 1:] - dt * rate[..., 1:]) / scale
        else:
            e[..., 1:4] = (a0 * store[..., 1:4] + old[..., 1:4] - dt * rate[..., 1:4]) / 630.0
            e[..., 4] = -rate[..., 4] * (self.tref / 630.0)
            e[..., 5] = -rate[..., 5] * (self.tref * 0.05 / 630.0)
        return e

    def start(self):
        """Dry wood at T0 with the pores filled with gas at P0 (CHOSEN: the paper names expanded air)."""
        u = np.zeros(self.shape)
        u[..., 0], u[..., 1] = self.p["T0"] / 1000, 1.0
        u[..., 5] = 1.0 if self.full else 0.0
        return u

    def solve(self, tol=1e-3, tau=3.0, dt_max=0.05):
        """March to ``tau`` time scales with variable-step BDF2; ``tol`` bounds the change predicted per step.

        Returns a dictionary of histories, arrays (steps + 1, m), and the summary values of :func:`summary`.
        """
        u = self.start()
        store, _, _, out, _ = self.physics(u)
        hist = [(0.0, u, store, np.zeros((3, self.m)))]
        rec, t, dt, count = [self._record(0.0, u, hist[0][3])], 0.0, 1e-4, dict(steps=0, rejected=0, failed=0)
        while t < tau:
            dt = min(dt, max(tau - t, 1e-9))
            t0, u0, S0, X0 = hist[-1]
            if len(hist) > 1:
                t1, u1, S1, X1 = hist[-2]
                g = dt / (t0 - t1)
                a0, a1, a2 = (1 + 2 * g) / (1 + g), -(1 + g), g * g / (1 + g)
                guess, old, old_x = u0 + (u0 - u1) * g, a1 * S0 + a2 * S1, a1 * X0 + a2 * X1
            else:
                a0, guess, old, old_x = 1.0, u0, -S0, -X0
            sol = newton(lambda v: self.jac(lambda w: self._residual(w, a0, old, dt), v), guess, tol=1e-5,
                         backward_tol=1e-6, maxfev=12)
            err = np.abs(sol.x[..., :4] - guess[..., :4]).max() / (3 if len(hist) > 1 else 1)
            if not sol.success or err > 4 * tol:
                count["rejected"] += 1
                count["failed"] += not sol.success
                dt *= 1 / 3 if not sol.success else max(0.3, 0.8 * (tol / err) ** 0.5)
                if dt < 1e-9:
                    raise RuntimeError("time step too small")
                continue
            store, _, _, out, _ = self.physics(sol.x)
            X = (dt * self.tref * out - old_x) / a0                       # outflows by the same BDF formula
            t += dt
            count["steps"] += 1
            hist = [hist[-1], (t, sol.x, store, X)]
            rec.append(self._record(t, sol.x, X))
            dt = min(dt * min(1.8, 0.9 * (tol / max(err, 1e-12)) ** 0.5), dt_max)
        self.count, self.u = count, sol.x
        return self._collect(rec)

    def jacobian_error(self, dt=1e-3):
        """Largest relative error of the assembled Jacobian of one implicit step at the last state of :meth:`solve`."""
        old = -self.physics(self.u)[0]
        v = self.u * (1 + 1e-3 * np.cos(np.arange(self.u.size)).reshape(self.shape))
        return check_jacobian(lambda x: self.jac(lambda w: self._residual(w, 1.0, old, dt), x), v)["max_rel_error"]

    def _record(self, t, u, X):
        store, _, _, _, (Ts, N, T_f, eta, made, sink) = self.physics(u)
        T = 1000 * u[..., 0]
        Tc = T[0] + (T[0] - T[1]) / 8                                     # parabola with zero slope at r = 0
        if self.full:
            Pc, lost = u[0, :, 5] + (u[0, :, 5] - u[1, :, 5]) / 8, np.zeros(self.m)
        else:
            v = self.vol[:, None] / self.p["rho_w"]
            Pc, lost = np.array([afterwards(w, N[1:, j], T_f[1:, j], eta[:, j], (made * v)[:, j], (sink * v)[:, j])
                                 for j, w in enumerate(self.cases)]).T
        pore = self.vol @ (store[..., 4] + self.p["M_g"] * (store[..., 5] - store[..., 4] / self.p["M_t"]))
        return dict(t=t * self.tref, Y=self.vol @ u[..., 1:4].sum(-1), wood=self.vol @ u[..., 1], Tc=Tc,
                    Ts=Ts, Pc=Pc, oil=X[0], gas=X[1], crack=X[2], pore=pore / self.p["rho_w"], lost=lost)

    def _collect(self, rec):
        H = {k: np.array([r[k] for r in rec]) for k in rec[0]}
        H["lost"] = cumulative_trapezoid(H["lost"], H["t"], axis=0, initial=0)
        return [summary({k: v[:, j] for k, v in H.items()}) for j in range(self.m)]


def summary(H):
    """Add conversion time, yields and peaks to a history.

    ``t95`` is the time at which 95 % of the final mass loss is reached; ``oil`` the tar that left through the
    surface, ``crack`` the tar cracked inside, ``char`` the solid at the end, all over the initial dry wood. ``open``
    is the part of the mass balance that does not close (starting pore gas included). ``lost`` is the estimate of
    :func:`afterwards` for the oil that the pressure would take away (outflow model; 0 in the full model).
    """
    Y, t = H["Y"], H["t"]
    level = Y[-1] + 0.05 * (1 - Y[-1])
    i = int(np.nonzero(Y > level)[0][-1])
    H["t95"] = float(t[i] + (t[i + 1] - t[i]) * (Y[i] - level) / (Y[i] - Y[i + 1]))
    H["open"] = float(Y[-1] + H["oil"][-1] + H["gas"][-1] + H["pore"][-1] - 1 - H["pore"][0])
    H["oil_t"] = H.pop("oil")
    H["crack_t"], H["lost_t"] = H.pop("crack"), H.pop("lost")
    H["lost"] = float(H["lost_t"][-1])
    H["char"], H["oil"], H["crack"] = float(Y[-1]), float(H["oil_t"][-1]), float(H["crack_t"][-1])
    H["gas_made"] = 1 - H["char"] - H["oil"]
    H["Tmax"], H["Pmax"] = float(H["Tc"].max()), float(H["Pc"].max())
    return H


# codehealth: allow params -- one argument per physical quantity or per setting of the run
def afterwards(w, N, T_f, eta, made, sink, weight=True):
    """Centre pressure over P0 and the rate at which that pressure would take oil away, both from an outflow run.

    P dP/dr = -mu R T N/B is integrated inwards from r = r0. In a slice, at given flow and temperature, the share of
    the tar that cracks is proportional to P; so (P/P0 - 1) times the cracking of the outflow model, times the
    share of the tar at that radius that leaves the sphere uncracked, summed over the shells, estimates the excess oil of the simple model.

    Parameters
    ----------
    N, T_f : array (..., n)
        Molar flow, mol/(m2 s), and temperature, K, on the outer faces of the n shells.
    eta : array (..., n)
        Conversion.
    made, sink : array (..., n)
        Tar made and tar cracked per shell, fraction of the dry wood per second.
    weight : bool
        False leaves out the share that leaves uncracked (a defect for the break table).

    Returns
    -------
    tuple of arrays (...)
        Centre pressure over P0; oil that the pressure takes away, fraction of the dry wood per second.
    """
    B = (1 - eta) * w.B_w * w.perm_wood + eta * w.B_c * w.perm_char
    half = 0.25 * w.d / eta.shape[-1] / B
    resist = np.concatenate([half[..., :-1] + half[..., 1:], half[..., -1:]], -1)
    inward = np.cumsum((N * T_f * resist)[..., ::-1], -1)[..., ::-1]
    P = np.sqrt(w.P0**2 + 2 * w.mu * RG * inward) / w.P0                  # at the shell centres
    sink = np.maximum(sink, 0)                                            # round-off after the reactions
    out = np.maximum(np.cumsum(made - sink, -1), 0)                       # tar that leaves each shell outwards
    stay = np.where(out > 0, out / np.maximum(out + sink, 1e-300), 0.0)
    share = np.cumprod(stay[..., ::-1], -1)[..., ::-1] if weight else 1.0
    return P[..., 0], np.sum((P - 1) * sink * share, -1)


# ---------------------------------------------------------------- route 2: LSODA, second-order upwind
@njit(cache=True)
# codehealth: allow params -- one argument per physical quantity or per setting of the run
def _solid(p, k0, E, T, a, s, c):
    """Rate constants, porosity, conductivity, conversion of one shell."""
    k = k0 * np.exp(-E / (8.314 * T))
    eta = 1 - (a + s) / p[0]
    eps = 1 - (a + s + c) / p[0] * (1 - p[1])
    lam = (1 - eta) * p[2] + eta * p[3] + eps * p[4] + 13.5 * 5.67e-8 * T**3 * (5e-5 * (1 - eta) + 1e-4 * eta)
    return k, eta, eps, lam


@njit(cache=True)
def _surface(p, Tn, g):
    """Surface temperature from g (Ts - Tn) = h (Tg - Ts) + sigma e (Tf^4 - Ts^4)."""
    Ts = Tn
    for _ in range(60):
        x = min(max((Ts - 450) / 100, 0.0), 1.0)
        e, de = p[8] + x * (p[9] - p[8]), ((p[9] - p[8]) / 100 if 0 < x < 1 else 0.0)
        f = p[7] * (p[6] - Ts) + 5.67e-8 * e * (p[5]**4 - Ts**4) - g * (Ts - Tn)
        step = f / (-p[7] - 4 * 5.67e-8 * e * Ts**3 + 5.67e-8 * de * (p[5]**4 - Ts**4) - g)
        Ts -= step
        if abs(step) < 1e-10 * Ts:
            break
    return Ts


@njit(cache=True)
# codehealth: allow params -- one argument per physical quantity or per setting of the run
def _shell(f, j, p, dh, T, a, s, c, k, rho, gas_cap, dq, up, dn):
    """Right-hand sides of T, solids and cracked tar of one shell; ``up``, ``dn``: gas heat in and out (W/m3)."""
    r_t, r_g, r_is, r_c, r_c2, r_g2 = k[0] * a, k[1] * a, k[2] * a, k[3] * s, k[4] * rho, k[5] * rho
    cap = (1500 + T) * (a + s) + (420 + 2.09 * T + 6.85e-4 * T * T) * c + gas_cap
    Q = -(r_t * dh[0] + r_g * dh[1] + r_is * dh[2] + r_c * dh[3] + r_c2 * dh[4] + r_g2 * dh[5])
    f[j] = (dq - p[14] * (up + dn) + Q) / cap
    f[j + 1], f[j + 2], f[j + 3], f[j + 4] = -(r_t + r_g + r_is), r_is - r_c, r_c + r_c2, r_c2 + r_g2
    return r_t - r_c2 - r_g2, r_g + r_g2


@njit(cache=True)
def _cp(T):
    return -100 + 4.4 * T - 1.57e-3 * T * T, 770 + 0.629 * T - 1.91e-4 * T * T


@njit(cache=True)
# codehealth: allow params -- one argument per physical quantity or per setting of the run
def _rhs_full(t, z, n, p, k0, E, dh):
    """Full model; per shell T, wood, intermediate, char, cracked tar, eps rho_t, eps rho_g; then oil and gas out."""
    m, f, dr = 7, np.zeros_like(z), p[10] / n
    K, lam, B = np.empty((n, 6)), np.empty(n), np.empty(n)
    rt, rg, P, eps = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        j = m * i
        K[i], eta, eps[i], lam[i] = _solid(p, k0, E, z[j], z[j + 1], z[j + 2], z[j + 3])
        B[i] = (1 - eta) * p[11] + eta * p[12]
        rt[i], rg[i] = z[j + 5] / eps[i], z[j + 6] / eps[i]
        P[i] = 8.314 * z[j] * (rt[i] / p[15] + rg[i] / p[16])
    Ft, Fg, q, Tf = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1), np.empty(n + 1)
    Ts = _surface(p, z[m * (n - 1)], 2 * lam[-1] / dr)
    Tf[0], Tf[n] = z[0], Ts
    for i in range(1, n + 1):
        if i < n:
            V = -2 / (1 / B[i] + 1 / B[i - 1]) / p[13] * (P[i] - P[i - 1]) / dr
            Tf[i] = 0.5 * (z[m * i] + z[m * (i - 1)])
            q[i] = 2 / (1 / lam[i] + 1 / lam[i - 1]) * (z[m * i] - z[m * (i - 1)]) / dr
        else:
            V = B[n - 1] / p[13] * (P[n - 1] - p[17]) / (dr / 2)
            q[n] = 2 * lam[n - 1] * (Ts - z[m * (n - 1)]) / dr
        if V >= 0 or i == n:
            o = 0.0 if i == 1 else 0.5
            ct, cg = rt[i - 1] + o * (rt[i - 1] - rt[i - 2]), rg[i - 1] + o * (rg[i - 1] - rg[i - 2])
        else:
            ct, cg = rt[i], rg[i]
        Ft[i], Fg[i] = V * ct * i * i, V * cg * i * i               # times (dr i)^2 / dr^2
    for i in range(n):
        j, vol = m * i, dr * ((i + 1.0)**3 - float(i)**3) / 3
        T = z[j]
        ct, cg = _cp(T)
        dq = ((i + 1.0)**2 * q[i + 1] - float(i)**2 * q[i]) / vol
        dn = (ct * Ft[i + 1] + cg * Fg[i + 1]) * (Tf[i + 1] - T) / vol
        up = (ct * Ft[i] + cg * Fg[i]) * (T - Tf[i]) / vol
        rho = rt[i] * (eps[i] if p[18] > 0 else 1.0)
        St, Sg = _shell(f, j, p, dh, T, z[j + 1], z[j + 2], z[j + 3], K[i], rho,
                        ct * z[j + 5] + cg * z[j + 6], dq, up, dn)
        f[j + 5] = St - (Ft[i + 1] - Ft[i]) / vol
        f[j + 6] = Sg - (Fg[i + 1] - Fg[i]) / vol
    area = 3 / p[10] / p[0] / n**2
    f[m * n], f[m * n + 1] = area * Ft[n], area * Fg[n]
    return f


@njit(cache=True)
# codehealth: allow params -- one argument per physical quantity or per setting of the run
def _flow(z, n, p, k0, E, N, y, Tf, lam, eta, K, eps):
    """Outflow model: molar flow and tar fraction shell by shell, the face value of the fraction at second order."""
    m, dr = 5, p[10] / n
    for i in range(n):
        j = m * i
        K[i], eta[i], eps[i], lam[i] = _solid(p, k0, E, z[j], z[j + 1], z[j + 2], z[j + 3])
    Tf[0], Tf[n] = z[0], _surface(p, z[m * (n - 1)], 2 * lam[n - 1] / dr)
    N[0], F, yp = 0.0, 0.0, 0.0
    for i in range(n):
        T, a = z[m * i], z[m * i + 1]
        if i > 0:
            Tf[i] = 0.5 * (T + z[m * (i - 1)])
        vol = dr * ((i + 1.0)**3 - float(i)**3) / 3
        rho0 = p[15] * p[17] / (8.314 * T) * (eps[i] if p[18] > 0 else 1.0)      # kg/m3 of pure tar at P0
        kk = K[i, 4] + K[i, 5]
        o = 0.0 if i == 0 else 0.5
        # flow out A + D y; tar balance p15 (A + D y)((1 + o) y - o yp) = F + (k_t a - kk rho0 y) vol: a quadratic in y
        A = N[i] + a * (K[i, 0] / p[15] + K[i, 1] / p[16]) * vol
        D = rho0 * (K[i, 5] / p[16] - kk / p[15]) * vol
        qa = p[15] * D * (1 + o)
        qb = p[15] * (A * (1 + o) - D * o * yp) + kk * rho0 * vol
        qc = F + K[i, 0] * a * vol + p[15] * A * o * yp
        # round-off below zero where all tar has cracked, and after the reactions: the bounds keep the fraction finite there
        y[i] = min(max(2 * qc / (qb + np.sqrt(max(qb * qb + 4 * qa * qc, 0.0)) + 1e-300), 0.0), 1.0)
        F += (K[i, 0] * a - kk * rho0 * y[i]) * vol
        N[i + 1], yp = A + D * y[i], y[i]
    return F


@njit(cache=True)
# codehealth: allow params -- one argument per physical quantity or per setting of the run
def _rhs_outflow(t, z, n, p, k0, E, dh):
    """Outflow model; per shell T, wood, intermediate, char, cracked tar; then oil and gas out."""
    m, f, dr = 5, np.zeros_like(z), p[10] / n
    N, y, Tf, lam, eta, eps = np.empty(n + 1), np.empty(n), np.empty(n + 1), np.empty(n), np.empty(n), np.empty(n)
    K = np.empty((n, 6))
    Fout = _flow(z, n, p, k0, E, N, y, Tf, lam, eta, K, eps)
    Ft = Fg = qm = 0.0
    for i in range(n):
        j, vol = m * i, dr * ((i + 1.0)**3 - float(i)**3) / 3
        T = z[j]
        if i < n - 1:
            qp = 2 / (1 / lam[i] + 1 / lam[i + 1]) * (z[j + m] - T) / dr
        else:
            qp = 2 * lam[i] * (Tf[n] - T) / dr
        ct, cg = _cp(T)
        rho = p[15] * p[17] / (8.314 * T) * y[i] * (eps[i] if p[18] > 0 else 1.0)
        a = z[j + 1]
        Fto = Ft + (K[i, 0] * a - (K[i, 4] + K[i, 5]) * rho) * vol
        Fgo = Fg + (K[i, 1] * a + K[i, 5] * rho) * vol
        dn, up = (ct * Fto + cg * Fgo) * (Tf[i + 1] - T) / vol, (ct * Ft + cg * Fg) * (T - Tf[i]) / vol
        _shell(f, j, p, dh, T, a, z[j + 2], z[j + 3], K[i], rho, 0.0,
               ((i + 1.0)**2 * qp - float(i)**2 * qm) / vol, up, dn)
        Ft, Fg, qm = Fto, Fgo, qp
    area = 3 / p[10] / p[0] / n**2
    f[m * n], f[m * n + 1] = area * Fout, area * Fg
    return f


def _vector(w):
    return np.array([w.rho_w, w.eps_w, w.lam_w, w.lam_c, w.lam_v, w.Tf, w.Tg, w.h, w.e_w, w.e_c, w.d / 2,
                     w.B_w * w.perm_wood, w.B_c * w.perm_char, w.mu, w.gas_heat, w.M_t, w.M_g, w.P0, w.sink_porosity])


@lru_cache(maxsize=160)
# codehealth: allow params -- one argument per physical quantity or per setting of the run
def march(w, model="full", n=60, rtol=1e-6, nt=1501, span=4.0):
    """Second route: solve one case with LSODA and return the dictionary of :func:`summary` (cached: do not change it)."""
    p, full = _vector(w), model == "full"
    m = 7 if full else 5
    z0 = np.zeros(m * n + 2)
    z0[0:m * n:m], z0[1:m * n:m] = w.T0, w.rho_w
    if full:
        z0[6:m * n:m] = w.eps_w * w.P0 * w.M_g / (RG * w.T0)
    atol = np.full(z0.size, 10 * rtol)
    atol[0:m * n:m] = 100 * rtol
    if full:
        atol[5:m * n:m] = atol[6:m * n:m] = 0.1 * rtol
    atol[-2:] = 0.1 * rtol
    t = np.linspace(0, span * time_scale(w), nt)
    args = (n, p, np.array(w.rates, float), np.array(w.E, float), np.array(w.dh, float))
    sol = solve_ivp(_rhs_full if full else _rhs_outflow, (0, t[-1]), z0, method="LSODA", t_eval=t, args=args, rtol=rtol,
                    atol=atol, lband=3 * m - 1 if full else 2 * m, uband=2 * m - 1, max_step=t[-1] / 50)
    if not sol.success:
        raise RuntimeError(sol.message)
    return _history(w, full, n, sol, args)


# codehealth: allow params -- one argument per physical quantity or per setting of the run
def _history(w, full, n, sol, args):
    m = 7 if full else 5
    Z = sol.y[:-2].reshape(n, m, -1)
    vol = np.diff(np.linspace(0, 1, n + 1)**3)
    T, eta = Z[:, 0], 1 - (Z[:, 1] + Z[:, 2]) / w.rho_w
    H = dict(t=sol.t, Y=vol @ (Z[:, 1] + Z[:, 2] + Z[:, 3]) / w.rho_w, Tc=T[0] + (T[0] - T[1]) / 8,
             Ts=_surface_history(w, args[1], n, T[-1], Z[-1]), crack=vol @ Z[:, 4] / w.rho_w, oil=sol.y[-2],
             gas=sol.y[-1], pore=np.zeros(sol.t.size), lost=np.zeros(sol.t.size), wood=vol @ Z[:, 1] / w.rho_w)
    if full:
        eps = 1 - (Z[:, 1] + Z[:, 2] + Z[:, 3]) / w.rho_w * (1 - w.eps_w)
        P = RG * T * (Z[:, 5] / w.M_t + Z[:, 6] / w.M_g) / eps / w.P0
        H["Pc"], H["pore"] = P[0] + (P[0] - P[1]) / 8, vol @ (Z[:, 5] + Z[:, 6]) / w.rho_w
        H["pore_tar"] = vol @ Z[:, 5] / w.rho_w
        k, z = arrhenius(w, T[0]), Z[0]
        rates = np.stack([k[:, 0] * z[1], k[:, 1] * z[1], k[:, 2] * z[1], k[:, 3] * z[2],
                          k[:, 4] * z[5] / eps[0], k[:, 5] * z[5] / eps[0]])
        H["Qc"] = -np.array(w.dh) @ rates / 1000                          # heat generation at the centre, kW/m3
        H["Pm"] = 0.5 * (P[(n - 1) // 2] + P[n // 2])                     # r = r0/2 for an even n
        return summary(H)
    N, Tf, made, sink = (np.empty((sol.t.size, n)) for _ in range(4))
    b = [np.empty(k) for k in (n + 1, n, n + 1, n, n)] + [np.empty((n, 6)), np.empty(n)]
    r2 = np.arange(1.0, n + 1)**2
    for i in range(sol.t.size):
        _flow(np.ascontiguousarray(sol.y[:, i]), n, *args[1:4], *b)
        N[i], Tf[i] = b[0][1:] / r2, b[2][1:]
        made[i] = b[5][:, 0] * Z[:, 1, i] * vol / w.rho_w
        rho_t = w.M_t * w.P0 / (RG * T[:, i]) * b[1] * (b[6] if w.sink_porosity > 0 else 1.0)
        sink[i] = (b[5][:, 4] + b[5][:, 5]) * rho_t * vol / w.rho_w
    H.update(N=N, T_f=Tf, eta=eta.T, made=made, sink=sink)
    H["Pc"], H["lost"] = again(w, H)
    return summary(H)


# codehealth: allow params -- one argument per physical quantity or per setting of the run
def _surface_history(w, p, n, T, z):
    """Surface temperature at the stored times, from the state of the last shell."""
    _, _, _, lam = closures(w, T, z[1], z[2], z[3])
    return np.array([_surface(p, a, 2 * b * n / p[10]) for a, b in zip(T, lam)])


def again(w, H, weight=True):
    """Histories of the centre pressure and of the oil taken away by the pressure for the permeabilities of ``w``, from a stored outflow run."""
    Pc, rate = afterwards(w, H["N"], H["T_f"], H["eta"], H["made"], H["sink"], weight)
    return Pc, cumulative_trapezoid(rate, H["t"], initial=0)


def centre_pressure(w, H):
    """Centre pressure history of an outflow run for the permeabilities of ``w`` (no new solve is needed)."""
    return again(w, H)[0]


# ---------------------------------------------------------------- the model to use, with its self-check
ESTIMATE_LIMIT = 1.0     # points of oil: above this estimate, solve the full model (CHOSEN)
B_WOOD_TESTED = 5e-17    # m2, a tenth of the printed permeability of wood
WOOD_LEFT = 1e-5         # part of the wood that may be left when cost and estimate are compared


N_SHELLS_LARGE = 120      # shells for a sphere above 50 mm (measured at 100 mm, 879 K, cracking x3: the excess over the estimate is below 0.1 point with this number)


def _range_notes(w, n=60):
    """Notes on what lies outside the cases tried, from the inputs alone (no solve).

    Checked: the density and the permeabilities of the wood, size, furnace temperature, outside pressure, the cracking rates
    themselves (not their constants: the smallest and largest ratio to the printed rate at 600, 688 and 879 K), own rate constants
    of the wood, and, above 50 mm, the number of shells ``n``.
    """
    notes = []
    ref = Wood(831.0)
    T = np.array([600.0, 688.0, 879.0])                                    # K, where tar cracks
    c = (arrhenius(w, T) / arrhenius(ref, T))[:, 4:]                        # cracking rate over the printed one
    if w.rho_w < 630 * (1 - 1e-9):
        notes.append("wood lighter than 630 kg/m3: more vapour stays in the pores than the 0.1 point allows for")
    if w.B_w * w.perm_wood < B_WOOD_TESTED * (1 - 1e-9):
        notes.append("wood is tighter than a tenth of the printed value: the calculated pressure is too low")
    if not (0.01 <= w.d <= 0.1 and 688 <= w.Tf <= 879 and 1 - 1e-9 <= c.min() and c.max() <= 3 + 1e-9 and abs(w.P0 / 101300 - 1) < 0.05):
        notes.append("outside 10 to 100 mm, 688 to 879 K, one to three times the printed cracking or 1 atm: not tested")
    if c.min() < 1 - 1e-9:
        notes.append("cracking slower than printed: tar vapour left in the pores can exceed the 0.1 point")
    if tuple(w.A[:4]) != tuple(ref.A[:4]) or tuple(w.E[:4]) != tuple(ref.E[:4]):
        notes.append("own rate constants for the wood: the 0.1 point was not tried with them")
    if w.d > 0.0508 and n < N_SHELLS_LARGE:
        notes.append(f"fewer than {N_SHELLS_LARGE} shells above 50 mm: the difference between two runs can come out 0.1 point too large")
    return notes


def without_pressure(w, route="lsoda", n=60):
    """Oil, char and conversion time of a dry sphere without a pressure equation, with a check of that shortcut.

    ``estimate`` is the oil, in points of the dry wood, that the pressure would take away, calculated afterwards. The simple
    model gave at most this plus 0.1 point more oil than the full model in every case tried with dry wood of 630 kg/m3 and cracking at
    the printed rate or faster. The estimate says nothing about the time. Warns, before any solve, when size, furnace,
    density, permeability of the wood, cracking rate, rate constants of the wood, outside pressure or (above 50 mm) the number
    of shells lies outside what was tested, and after it when the estimate exceeds one point or wood is left. All notes are also in
    ``.notes`` of the result (Python's standard filter shows the same warning once, also in a loop). Raises ``ValueError`` for a diameter above 1 m
    (millimetres given for metres). ``route`` is "pymrm" or "lsoda".
    """
    if w.d > 1.0:
        raise ValueError(f"diameter {w.d:g} m: give the diameter in metres (Wood(Tf, d=0.0254) is 25.4 mm)")
    notes = _range_notes(w, n)
    for text in notes:
        warnings.warn(text, stacklevel=2)
    H = Sphere([w], n, "outflow").solve()[0] if route == "pymrm" else march(w, "outflow", n)
    estimate = 100 * H["lost"]
    late = []
    if estimate > ESTIMATE_LIMIT:
        late.append(f"the pressure may cost up to about {estimate:.1f} points of oil (the estimate can be nearly twice the loss): solve the full model")
    if H["wood"][-1] > WOOD_LEFT:
        late.append("wood is left at the end of the run: the estimate does not hold yet")
    for text in late:
        warnings.warn(text, stacklevel=2)
    return SimpleNamespace(oil=H["oil"], char=H["char"], t95=H["t95"], pressure=H["Pmax"], estimate=estimate, notes=notes + late)


# ---------------------------------------------------------------- studies: every claim, and every row of the break table
SHORT = (688.0, 831.0, 879.0)
FIT_T = (688.0, 736.0, 783.0, 831.0, 879.0)
SIZES = (1.0, 2.0, 5.0, 10.0, 25.4, 50.8, 100.0, 200.0)       # mm; 200 is looked at only
# Cases for the estimate: diameter mm, furnace K, cracking factor, factors on the permeability of wood and char.
ESTIMATE_CASES = tuple((25.4, T, 1.0, 1.0, 1.0) for T in T_FURNACE) \
    + tuple((25.4, T, 1.0, a, b) for T in SHORT for a, b in ((1.0, 0.1), (0.01, 1.0))) + (
    (50.8, 879.0, 3.0, 1.0, 1.0), (50.8, 879.0, 3.0, 1.0, 0.34), (50.8, 879.0, 3.0, 60.0, 0.18),
    (50.8, 879.0, 3.0, 60.0, 0.505), (50.8, 831.0, 3.0, 60.0, 0.146), (50.8, 831.0, 3.0, 60.0, 0.42),
    (50.8, 831.0, 3.0, 2000.0, 0.185), (35.0, 879.0, 3.0, 2000.0, 0.217), (100.0, 879.0, 1.0, 1.0, 1.0),
    (100.0, 879.0, 1.0, 60.0, 0.171), (100.0, 688.0, 1.0, 1.0, 1.0), (100.0, 688.0, 1.0, 1.0, 0.06),
    (10.0, 831.0, 1.0, 1.0, 1.0), (10.0, 831.0, 1.0, 1.0, 0.02), (25.4, 831.0, 30.0, 1.0, 1.0),
    (25.4, 831.0, 30.0, 0.427, 0.427), (25.4, 879.0, 10.0, 1.0, 1.0), (25.4, 879.0, 10.0, 60.0, 0.1))
FEW_CASES = tuple(c for c in ESTIMATE_CASES if c[4] < 1 and (c[0], c[3]) != (25.4, 0.01))[:8]   # for the break table


@dataclass(frozen=True)
class Setup:
    """What a study computes with. The defaults are the page; each break row changes one entry.

    ``both``, ``full`` and ``outflow`` are changes of :class:`Wood` in both models or in one of them.
    """

    both: dict = field(default_factory=dict)
    full: dict = field(default_factory=dict)
    outflow: dict = field(default_factory=dict)
    fig2_shift_638: float = 0.0          # K, furnace and gas for the 638 K score
    no_crack: float = 0.0                # cracking factor of the test without cracking
    wood_only: tuple = (0.01, 1.0)       # (wood, char) factors, "wood alone"
    char_only: tuple = (1.0, 0.1)        # "char alone"
    after_perm: tuple = (1.0, 1.0)       # factors in the pressure afterwards only
    tight: tuple = ((0.1, 0.1), (0.1, 1.0))
    heat_left: float = 0.0               # gas heat kept in the model "without gas heat"
    lam_other: tuple = LAMBDA_TEXT
    cases: tuple = ESTIMATE_CASES
    second: tuple = (60.0, 0.3)          # (wood, char) factors of the second set of permeabilities (Corbetta et al.)
    estimate_char: float = 0.0           # the estimate uses at least this factor on the permeability of char
    survival: bool = True                # False: the estimate counts tar that would crack further out anyway
    pair: tuple = ((1.0, 0.34), (60.0, 0.18))   # two chips of 50.8 mm at 879 K, cracking x 3: (wood, char) factors
    light: float = 400.0                 # kg/m3, the lighter wood
    split_times: dict = field(default_factory=dict)
    rival_heat: float = 0.0              # gas heat in the refit "without" and in the refit "with"
    fit_heat: float = 1.0
    small_T: float | None = None         # temperature of the closed form for the small particle
    sizes: tuple = SIZES
    size_T: tuple = (688.0, 736.0, 831.0, 879.0)
    stencil: tuple = (0,)                # neighbours in the pymrm Jacobian
    ladder: int = 0                      # column of LADDER
    outside: float = 3.0                 # atm, outside pressure of the study "outside_pressure"
    n: int = 60


def _pair(cfg, w):
    return replace(w, **cfg.both, **cfg.full), replace(w, **cfg.both, **cfg.outflow)


def _cost(f, o):
    """Oil gained (points), time and centre maximum changed when the pressure equation is left out."""
    return 100 * (o["oil"] - f["oil"]), 100 * (o["t95"] / f["t95"] - 1), o["Tmax"] - f["Tmax"]


def _fine(f, o):
    """Cost in oil and time, and the full and outflow runs on 80 shells, extrapolated from 40 and 80 shells (order 2)."""
    a, b = (_cost(march(f, n=n), march(o, "outflow", n)) for n in (40, 80))
    return [(4 * y - x) / 3 for x, y in zip(a, b)] + [march(f, n=80), march(o, "outflow", 80)]


def base_runs(cfg, route="lsoda", temps=T_FURNACE):
    """Full and outflow model at the furnace temperatures: two dictionaries by temperature, and solver counts."""
    f, o = zip(*(_pair(cfg, Wood(T)) for T in temps))
    if route == "lsoda":
        return ({T: march(w, "full", cfg.n) for T, w in zip(temps, f)},
                {T: march(w, "outflow", cfg.n) for T, w in zip(temps, o)}, None)
    A, B = Sphere(f, cfg.n, "full"), Sphere(o, cfg.n, "outflow")
    return dict(zip(temps, A.solve())), dict(zip(temps, B.solve())), (A.count, B.count)


# codehealth: allow params -- one argument per physical quantity or per setting of the run
def curve_distance(t, v, H, key, scale):
    """Rms distance of the points (t, v) to a computed curve in the plane divided by ``scale`` = (s, unit of v)."""
    x, y = H["t"] / scale[0], H[key] / scale[1]
    px, py = np.asarray(t)[:, None] / scale[0], np.asarray(v)[:, None] / scale[1]
    dx, dy = np.diff(x), np.diff(y)
    s = np.clip(((px - x[:-1]) * dx + (py - y[:-1]) * dy) / (dx**2 + dy**2 + 1e-300), 0, 1)
    d2 = (px - x[:-1] - s * dx)**2 + (py - y[:-1] - s * dy)**2
    return float(np.sqrt(d2.min(axis=1).mean()) * scale[1])


def _rms_Y(q, H):
    return float(np.sqrt(np.mean((np.interp(q.t_s, H["t"], H["Y"]) - q.Y)**2)))


def _of(D, name, T):
    return D[name][D[name].series == T]


def score_lines(runs, D):
    """Distances to the lines and markers that the authors drew for this model (Figs. 11, 13, 16, 12)."""
    out = {}
    for T, H in runs.items():
        q, r = _of(D, "fig13", T), _of(D, "fig16", T)
        out[f"line_Y_{T:.0f}"] = _rms_Y(_of(D, "fig11", T), H)
        out[f"line_T_{T:.0f}"] = curve_distance(q.t_s, q.T_K, H, "Tc", (1200, 600))
        out[f"line_P_{T:.0f}"] = curve_distance(r.t_s, r.P_over_P0, H, "Pc", (1000, 0.6))
    for k in "YTP":
        out[f"line_{k}_max"] = max(v for n, v in out.items() if n.startswith(f"line_{k}_"))
    q = D["fig12"].copy()
    q["T"] = [min(T_FURNACE, key=lambda x: abs(x - t)) for t in q.Tf_K]
    gap = [abs(runs[r.T][{"tar": "oil", "char": "char", "gas": "gas_made"}[r.product]] - r.fraction)
           for r in q.itertuples() if r.T in runs]
    out["line_products_max"] = float(max(gap))
    return out


def study_lines(cfg, D, runs=None):
    """C1 and C2: the model against the authors' own lines."""
    return score_lines((runs or base_runs(cfg))[0], D)


def study_measured(cfg, D, runs=None):
    """C3: mass (Fig. 2) and centre temperature (Fig. 3) as measured."""
    full = dict((runs or base_runs(cfg))[0])
    if cfg.fig2_shift_638:
        full[638.0] = march(replace(Wood(638.0 + cfg.fig2_shift_638, 585.0 + cfg.fig2_shift_638), **cfg.both), n=cfg.n)
    out = {}
    for T, H in full.items():
        out[f"measured_Y_{T:.0f}"] = _rms_Y(_of(D, "fig2", T), H)
        for key, name, k in (("fig3", "T", "Tc"), ("fig3s", "Ts", "Ts")):
            q = _of(D, key, T)
            out[f"measured_{name}_{T:.0f}"] = curve_distance(q.t_s, q.T_K, H, k, (1200, 600))
    out["measured_Y_max"] = max(out[f"measured_Y_{T:.0f}"] for T in FIT_T)
    return out


def study_cost(cfg, D, runs=None):
    """C4 and C7 at 25.4 mm: what changes without the pressure equation, and the pressure calculated afterwards."""
    full, outf, _ = runs or base_runs(cfg)
    out, gap, history = {}, [], []
    for T in full:
        c = _cost(full[T], outf[T])
        out[f"cost_oil_{T:.0f}"], out[f"cost_t95_{T:.0f}"], out[f"cost_Tmax_{T:.0f}"] = c
        out[f"estimate_{T:.0f}"] = 100 * outf[T]["lost"]
        Pc = outf[T]["Pc"]
        if cfg.after_perm != (1.0, 1.0):
            w = replace(Wood(T), perm_wood=cfg.after_perm[0], perm_char=cfg.after_perm[1])
            Pc = centre_pressure(w, march(Wood(T), "outflow", cfg.n))
        P = float(Pc.max())
        out[f"Pmax_{T:.0f}"], out[f"Pafter_{T:.0f}"] = full[T]["Pmax"], P
        gap.append(abs(P - full[T]["Pmax"]))
        history.append(float(np.max(full[T]["Pc"] - np.interp(full[T]["t"], outf[T]["t"], Pc))))
    for k in ("oil", "t95", "Tmax"):
        out[f"cost_{k}_max"] = max(abs(out[f"cost_{k}_{T:.0f}"]) for T in full)
    out["after_gap_max"] = max(gap)
    out["after_history_gap"] = max(history)          # largest full minus afterwards over the run and the furnaces: positive where afterwards is too low
    return out


def study_split_cost(cfg, D):
    """How much of the cost is pressure and how much the gas stored in the pores: both permeabilities x 30.

    The pressure part falls as one over that factor. Larger factors make the pressure differences too small for LSODA.
    """
    out = {}
    for T in T_FURNACE:
        f, o = _pair(cfg, Wood(T))
        a, b = march(f, n=cfg.n), march(replace(f, perm_wood=30.0, perm_char=30.0), n=cfg.n)
        out[f"pressure_alone_{T:.0f}"] = 100 * (b["oil"] - a["oil"])
        out[f"storage_alone_{T:.0f}"] = 100 * (march(o, "outflow", cfg.n)["oil"] - b["oil"])
    return out


def study_size(cfg, D):
    """C5: the same comparison from 1 to 100 mm at four furnace temperatures; 200 mm at 879 K is looked at."""
    out = {}
    for T in cfg.size_T:
        for d in cfg.sizes if T == 879.0 else cfg.sizes[:7]:
            f, o = _pair(cfg, Wood(T, d=d / 1e3))
            tag = f"{T:.0f}_{d:g}"
            out[f"size_oil_{tag}"], out[f"size_t95_{tag}"], _, H, _ = _fine(f, o)
            out[f"size_full_oil_{tag}"], out[f"size_P_{tag}"] = H["oil"], H["Pmax"]
    for k in ("oil", "t95"):
        out[f"size_{k}_max"] = max(abs(v) for n, v in out.items() if n.startswith(f"size_{k}_") and n[-4:] != "_200")
    return out


def study_permeability(cfg, D):
    """C6, C7 and the two permeabilities apart: cost and pressure for tighter wood, tighter char, or both."""
    out = {}
    for T in SHORT:
        f, o = _pair(cfg, Wood(T))
        ref = march(o, "outflow", cfg.n)
        cases = dict(both_0p1=(0.1, 0.1), both_0p01=(0.01, 0.01), wood_0p1=(0.1, 1.0), wood=cfg.wood_only,
                     char=cfg.char_only, char_as_wood=(1.0, 0.005), corbetta=cfg.second)
        base = 100 * (ref["oil"] - march(f, n=cfg.n)["oil"])
        for tag, (a, b) in cases.items():
            w = replace(f, perm_wood=a, perm_char=b)
            H = march(w, n=cfg.n)
            out[f"perm_{tag}_{T:.0f}"] = 100 * (ref["oil"] - H["oil"])
            out[f"perm_{tag}_P_{T:.0f}"] = H["Pmax"]
            Pc, lost = again(w, ref)
            out[f"perm_{tag}_after_{T:.0f}"], out[f"perm_{tag}_estimate_{T:.0f}"] = float(Pc.max()), 100 * float(lost[-1])
        out[f"perm_wood_change_{T:.0f}"] = abs(out[f"perm_wood_{T:.0f}"] - base)
        out[f"perm_char_change_{T:.0f}"] = abs(out[f"perm_char_{T:.0f}"] - base)
        tight = [march(replace(f, perm_wood=a, perm_char=b), n=cfg.n)["Pmax"]
                 / float(centre_pressure(replace(f, perm_wood=a, perm_char=b), ref).max()) - 1 for a, b in cfg.tight]
        out[f"after_tight_{T:.0f}"] = max(abs(x) for x in tight)
        no = replace(f, crack=cfg.no_crack)
        out[f"no_crack_{T:.0f}"] = 100 * abs(march(replace(no, perm_wood=0.01, perm_char=0.01), n=cfg.n)["oil"]
                                             - march(no, n=cfg.n)["oil"])
    for k, pick in (("perm_wood_change", max), ("perm_char_change", min), ("after_tight", max), ("no_crack", max)):
        out[f"{k}_all"] = pick(out[f"{k}_{T:.0f}"] for T in SHORT)
    return out


def study_one_point(cfg, D, n=40):
    """For the check rows: factor on BOTH permeabilities at which the simple model gives one point more oil than the full model (25.4 mm), and the pressure there."""
    out = {}
    for T in SHORT:
        f, o = _pair(cfg, Wood(T))
        ref = march(o, "outflow", n)

        def cost(z, f=f, ref=ref):
            return 100 * (ref["oil"] - march(replace(f, perm_wood=10**z, perm_char=10**z), n=n)["oil"]) - 1
        r = find_roots(cost, -2.4, 0, n_scan=5, xtol=3e-3)
        if len(r["roots"]) != 1 or r["failed"]:
            raise RuntimeError(f"one-point search, {T} K: {r['message']}")
        x = 10 ** r["roots"][0]
        out[f"one_factor_{T:.0f}"] = x
        out[f"one_P_{T:.0f}"] = march(replace(f, perm_wood=x, perm_char=x), n=n)["Pmax"]
    return out


# codehealth: allow params -- one argument per physical quantity or per setting of the run
def case_name(d, T, crack, a, b):
    """Name of one case of the estimate, as in ``check_values_extra.csv``."""
    return f"{d:.1f}mm_{T:.0f}_crack_x{crack:g}_wood_x{a:g}_char_x{b:g}"


# codehealth: allow params -- one argument per physical quantity or per setting of the run
def compare(cfg, d, T, crack, a, b, rho_w=630.0, P0=101300.0):
    """One case: oil that the simple model gives more than the full model (cost) and its estimate from the outflow model, in points.

    Both are extrapolated from 40 and 80 shells: the cost with order 2 (second-order upwind), the estimate with order
    1 (its sum over the shells counts the own shell whole). ``excess`` is cost minus estimate: at the end, and its
    largest value while more than 0.1 % of the wood is left, and after that (80 shells).
    """
    f, o = _pair(cfg, Wood(T, d=d / 1e3, crack=crack, rho_w=rho_w, P0=P0))
    f = replace(f, perm_wood=f.perm_wood * a, perm_char=f.perm_char * b)
    w = replace(f, perm_char=max(f.perm_char, cfg.estimate_char))
    cost, est, dt = [], [], []
    for n in (40, 80):
        O, F = march(o, "outflow", n), march(f, n=n)
        P, lost = again(w, O, cfg.survival)
        cost.append(100 * (O["oil"] - F["oil"]))
        est.append(100 * lost[-1])
        dt.append(100 * (O["t95"] / F["t95"] - 1))
    gap, left = 100 * (O["oil_t"] - F["oil_t"] - lost), np.maximum(O["wood"], F["wood"])
    return dict(cost=(4 * cost[1] - cost[0]) / 3, estimate=2 * est[1] - est[0], dt=(4 * dt[1] - dt[0]) / 3, P=F["Pmax"], after=float(P.max()),
                left=float(left[-1]), early=float(gap[left > 1e-3].max()), late=float(gap[left <= 1e-3].max()))


def study_estimate(cfg, D):
    """The estimate against the real cost over ``cfg.cases``."""
    out, runs = {}, []
    for case in cfg.cases:
        c = compare(cfg, *case)
        runs.append(c)
        out.update({f"{k}_{case_name(*case)}": v for k, v in c.items()})
    out["left_max"] = max(c["left"] for c in runs)
    out["excess_max"] = max(c["cost"] - c["estimate"] for c in runs)
    out["excess_min"] = min(c["cost"] - c["estimate"] for c in runs)
    out["excess_early"], out["excess_late"] = (max(c[k] for c in runs) for k in ("early", "late"))
    out["ratio_max"] = max(c["estimate"] / c["cost"] for c in runs if c["cost"] > 0.5 and c["P"] < 2.5)
    out["ratio_any"] = max(c["estimate"] / c["cost"] for c in runs if c["cost"] > 0.5)
    out["estimate_dt_max"] = max(abs(c["dt"]) for c in runs)
    return out


def study_pair(cfg, D):
    """Two chips with the same highest pressure and a different cost, and the estimate for a lighter wood."""
    out = {}
    a, b = (compare(cfg, 50.8, 879.0, 3.0, *p) for p in cfg.pair)
    out["pair_cost_gap"], out["pair_P_gap"] = b["cost"] - a["cost"], abs(b["P"] - a["P"])
    c = compare(cfg, 25.4, 831.0, 1.0, 1.0, 1.0, cfg.light)
    out["light_excess"] = c["cost"] - c["estimate"]
    big = compare(cfg, 100.0, 879.0, 3.0, 1.0, 0.03)
    out["ratio_big"], out["big_cost"], out["big_estimate"] = big["estimate"] / big["cost"], big["cost"], big["estimate"]
    return out


def study_slow(cfg, D):
    """Cracking switched off (25.4 mm, 688 K): the oil that the simple model gives more than the full model, its estimate, and the tar still in the pores."""
    c = compare(cfg, 25.4, 688.0, 0.0, 1.0, 1.0)
    w = replace(Wood(688.0, crack=0.0), **cfg.both)
    return dict(slow_cost=c["cost"], slow_estimate=c["estimate"], slow_pore=100 * march(w, n=80)["pore_tar"][-1])


def study_outside_pressure(cfg, D):
    """25.4 mm at 831 K with an outside pressure of ``cfg.outside`` atm: oil that the simple model gives more than the full model, minus its estimate (points)."""
    c = compare(cfg, 25.4, 831.0, 1.0, 1.0, 1.0, P0=cfg.outside * 101300.0)
    return dict(outside_excess=c["cost"] - c["estimate"])


def study_leave_out(cfg, D):
    """R5: change of time and oil when one part of the full model is left out or changed."""
    out = {}
    for T in T_FURNACE:
        w = _pair(cfg, Wood(T))[0]
        ref = march(w, n=cfg.n)
        lw, lc = cfg.lam_other
        for tag, change in dict(no_gas_heat=dict(gas_heat=cfg.heat_left), no_cracking=dict(crack=0.0),
                                no_reaction_heat=dict(dh=(0.0,) * 6), text_lambda=dict(lam_w=lw, lam_c=lc)).items():
            H = march(replace(w, **change), n=cfg.n)
            out[f"{tag}_dt95_{T:.0f}"] = 100 * (H["t95"] / ref["t95"] - 1)
            out[f"{tag}_doil_{T:.0f}"] = 100 * (H["oil"] - ref["oil"])
    out["no_gas_heat_least"] = max(out[f"no_gas_heat_dt95_{T:.0f}"] for T in FIT_T)
    out["no_gas_heat_most"] = min(out[f"no_gas_heat_dt95_{T:.0f}"] for T in FIT_T)
    out["gas_heat_shorter_min"], out["gas_heat_shorter_max"] = -out["no_gas_heat_least"], -out["no_gas_heat_most"]
    out["gas_heat_oil_max"] = max(out[f"no_gas_heat_doil_{T:.0f}"] for T in FIT_T)
    out["text_lambda_least"] = min(out[f"text_lambda_dt95_{T:.0f}"] for T in T_FURNACE)
    return out


def study_ends(cfg, D):
    """The advice at the ends of its range: 10 and 100 mm, 688 and 879 K, cracking as printed and three times that."""
    out = {}
    for d in (10.0, 100.0):
        for T in (688.0, 879.0):
            for c in (1.0, 3.0):
                f, o = _pair(cfg, Wood(T, d=d / 1e3, crack=c))
                tag = f"{d:g}_{T:.0f}_x{c:g}"
                out[f"ends_oil_{tag}"], out[f"ends_t95_{tag}"], _, H, S = _fine(f, o)
                cold = march(replace(o, gas_heat=0.0), "outflow", 80)
                out[f"ends_P_{tag}"], out[f"ends_after_{tag}"] = H["Pmax"], S["Pmax"]
                out[f"ends_heat_{tag}"] = 100 * (cold["t95"] / S["t95"] - 1)
                out[f"ends_estimate_{tag}"] = 200 * S["lost"] - 100 * march(o, "outflow", 40)["lost"]
                out[f"ends_excess_{tag}"] = out[f"ends_oil_{tag}"] - out[f"ends_estimate_{tag}"]
    out["ends_excess_max"] = max(v for k, v in out.items() if k.startswith("ends_excess_"))
    out["ends_oil_max"] = max(abs(v) for k, v in out.items() if k.startswith("ends_oil_"))
    heat = [v for k, v in out.items() if k.startswith("ends_heat_")]
    out["ends_heat_least"], out["ends_heat_most"] = max(heat), min(heat)
    return out


def study_hot(cfg, D):
    """Furnaces above the measured range (Fig. 16 draws them): the gas temperature is CHOSEN 60 K below the furnace."""
    out = {}
    for T in (980.0, 1080.0, 1180.0):
        f, o = _pair(cfg, Wood(T, T - 60))
        out[f"hot_oil_{T:.0f}"], out[f"hot_t95_{T:.0f}"], _, H, _ = _fine(f, o)
        out[f"hot_P_{T:.0f}"], out[f"hot_drawn_{T:.0f}"] = H["Pmax"], float(_of(D, "fig16", T).P_over_P0.max())
    return out


def study_small(cfg, D):
    """C12: a sphere of 0.05 mm makes the tar share of an isothermal particle at its final temperature."""
    w = replace(Wood(688.0, d=5e-5), **cfg.both)
    H = march(w, "outflow", 30)
    x = tar_share(w, cfg.small_T or final_temperature(w))
    return dict(small_tar=H["oil"] + H["crack"], small_gap=abs(H["oil"] + H["crack"] - x))


def study_splits(cfg, D):
    """C13: share of the measured mass loss at the observed splits; tar that cracks in the model after them."""
    first = D["splits"].groupby("Tf_K").t_s.min().to_dict()
    out = {}
    for T in (736.0, 783.0, 831.0, 879.0):
        t = cfg.split_times.get(T, first[T])
        q = _of(D, "fig2", T)
        out[f"split_share_{T:.0f}"] = float((1 - np.interp(t, q.t_s, q.Y)) / (1 - q.Y.iloc[-1]))
        H = march(replace(Wood(T), **cfg.both), n=cfg.n)
        out[f"split_crack_after_{T:.0f}"] = 100 * (H["crack"] - float(np.interp(t, H["t"], H["crack_t"])))
        out[f"split_crack_all_{T:.0f}"] = 100 * H["crack"]
    out["split_share_min"] = min(out[f"split_share_{T}"] for T in (736, 783, 831))
    return out


def _refit_once(D, gas_heat, free, store={}):
    """One refit per setting and process: the break row that keeps the gas heat reuses it."""
    if (gas_heat, free) not in store:
        store[gas_heat, free] = refit(D, gas_heat, free)
    return store[gas_heat, free]


def refit(D, gas_heat, free=2, temps=FIT_T):
    """Refit heats of reaction (and, for ``free`` = 4, h and the conductivity) to the measured Figs. 2 and 3.

    Outflow model, 25 shells. Score: sum over the furnace temperatures of (rms Y / 0.02)^2 + (distance T / 7 K)^2,
    both scales CHOSEN. Bounded least squares with a coarse tolerance.
    """
    def runs(x):
        x = np.append(x, [1.0, 1.0])[:4]
        dh = (x[0] * 1e5,) * 3 + (-x[1] * 3e5, -42e3, -42e3)
        for T in temps:
            w = Wood(T, gas_heat=gas_heat, dh=dh, h=20 * x[2], lam_w=LAMBDA_TABLE[0] * x[3], lam_c=LAMBDA_TABLE[1] * x[3])
            yield T, march(w, "outflow", 25, 1e-6, 801)

    def misfit(x):
        r = []
        for T, H in runs(x):
            q = _of(D, "fig3", T)
            r += [_rms_Y(_of(D, "fig2", T), H) / 0.02, curve_distance(q.t_s, q.T_K, H, "Tc", (1200, 600)) / 7]
        return np.array(r)
    x0 = np.array([1.2 if gas_heat < 0.5 else 0.8, 1.0, 1.0, 1.0][:free])
    fit = least_squares(misfit, x0, bounds=([0.0, 0.0, 0.3, 0.5][:free], [4.0, 3.0, 3.0, 2.0][:free]), diff_step=0.03,
                        xtol=3e-3, ftol=3e-3, max_nfev=12)
    return dict(score=float(2 * fit.cost), x=fit.x, nfev=fit.nfev, t95={T: H["t95"] for T, H in runs(fit.x)})


def study_refit(cfg, D):
    """The gas heat after a refit of the constants that Park et al. fitted themselves."""
    out = {}
    for free in (2, 4):
        a, b = _refit_once(D, cfg.rival_heat, free), _refit_once(D, cfg.fit_heat, free)
        out[f"refit{free}_without"], out[f"refit{free}_with"] = a["score"], b["score"]
        out[f"refit{free}_ratio"] = a["score"] / b["score"]
        for T in (688, 879):
            out[f"refit{free}_dt95_{T}"] = 100 * (a["t95"][T] / b["t95"][T] - 1)
        for tag, r in (("without", a), ("with", b)):
            for i, v in enumerate(r["x"]):
                out[f"refit{free}_{tag}_x{i}"] = float(v)
    return out


LADDER = ("as printed", "tar sink times porosity", "surface temperature from the last cell centre")


@lru_cache(maxsize=1)
def ladder_runs(ns=(30, 60, 120), tol=3e-4):
    """Refinement of the pymrm route at 831 K, full model: the three columns of LADDER side by side in one system."""
    cases = [Wood(831.0), Wood(831.0, sink_porosity=1.0), Wood(831.0)]
    return {n: Sphere(cases, n, cell_surface=(2,)).solve(tol) for n in ns}


def study_ladder(cfg, D):
    """C11: orders of the pymrm route and the gap between its limit and that of the second route."""
    out, q = {}, ladder_runs()
    ns = tuple(q)
    a, b = march(Wood(831.0), n=100, rtol=1e-7), march(Wood(831.0), n=200, rtol=1e-7)
    for k in ("oil", "t95"):
        r = observed_orders(lambda n, k=k: q[n][cfg.ladder][k], ns)
        exact = b[k] + (b[k] - a[k]) / 3
        e = [abs(q[n][cfg.ladder][k] - exact) for n in ns]
        out[f"order_{k}"], out[f"order_exact_{k}"] = float(r["orders"][-1]), float(np.log2(e[-2] / e[-1]))
        out[f"limit_gap_{k}"] = abs(float(r["extrapolated"]) - exact) / (1 if k == "oil" else exact)
        out[f"ladder_diff_{k}"] = abs(q[ns[-1]][cfg.ladder][k] - q[ns[-2]][cfg.ladder][k])
    return out


def study_omitted(cfg, D):
    """Figures that show the same runs again: Figs. 17 and 18 (mass, pressures at r = 0 and r0/2) and the peaks of Fig. 15."""
    out = {}
    for T, Y, P in ((638.0, "fig17Y", "fig17P"), (879.0, "fig18Y", "fig18P")):
        H = march(replace(Wood(T), **cfg.both), n=cfg.n)
        out[f"repeat_Y_{T:.0f}"] = _rms_Y(D[Y], H)
        q, d = D[P], []
        for r in q.itertuples():
            d.append(min(curve_distance([r.t_s], [r.P_over_P0], H, k, (1000, 0.6)) for k in ("Pc", "Pm")))
        out[f"repeat_P_{T:.0f}"] = float(np.sqrt(np.mean(np.square(d))))
    late = []
    for T in FIT_T:
        H, q = march(replace(Wood(T), **cfg.both), n=cfg.n), _of(D, "fig15", T)
        out[f"heat_t_{T:.0f}"] = float(H["t"][np.argmax(H["Qc"])])
        out[f"heat_drawn_{T:.0f}"] = float(q.t_s[q.Q_kW_m3.idxmax()])
        late.append(abs(out[f"heat_t_{T:.0f}"] - out[f"heat_drawn_{T:.0f}"]))
    out["heat_dt_max"] = max(late)
    out["repeat_Y_max"], out["repeat_P_max"] = (max(out[f"repeat_{k}_{T}"] for T in (638, 879)) for k in "YP")
    return out


def study_routes(cfg, D):
    """The two routes against each other: oil and time of both models, and the cost of leaving the pressure out."""
    a, b, _ = D["pymrm"]
    f, o, _ = base_runs(cfg)
    out = {}
    out["route_oil_gap"] = max(abs(x[T]["oil"] - y[T]["oil"]) for x, y in ((a, f), (b, o)) for T in f)
    out["route_t95_gap"] = max(abs(x[T]["t95"] / y[T]["t95"] - 1) for x, y in ((a, f), (b, o)) for T in f)
    out["route_cost_gap"] = max(abs(_cost(a[T], b[T])[0] - _cost(f[T], o[T])[0]) for T in f)
    out["route_estimate_gap"] = max(100 * abs(b[T]["lost"] - o[T]["lost"]) for T in f)
    out["mass_open"] = max(abs(x[T]["open"]) for x in (a, b) for T in f)
    return out


def study_jacobian(cfg, D):
    """The Jacobian of one implicit step of the pymrm route against central differences, 12 shells, both models."""
    err = []
    for model in ("full", "outflow"):
        S = Sphere([Wood(831.0)], 12, model)
        S.solve(tol=1e-2, tau=0.6)
        S.jac = NumJac(S.shape, axes_blocks=[-1], axes_diagonals=list(cfg.stencil))
        err.append(S.jacobian_error())
    return dict(jacobian_error=max(err))


READINGS = {
    "as printed, Table 7": {},
    "conductivities of the text": dict(lam_w=LAMBDA_TEXT[0], lam_c=LAMBDA_TEXT[1]),
    "wood of the table, char of the text": dict(lam_c=LAMBDA_TEXT[1]),
    "wood 0.1937 W/(m K) (Corbetta et al.)": dict(lam_w=0.1937),
    "tar sink times porosity": dict(sink_porosity=1.0),
    "start at 300 K": dict(T0=300.0),
    "no heat taken up by the gas": dict(gas_heat=0.0),
}

STUDIES = dict(lines=study_lines, measured=study_measured, cost=study_cost, split_cost=study_split_cost, size=study_size,
               outside_pressure=study_outside_pressure, permeability=study_permeability, one_point=study_one_point, estimate=study_estimate, pair=study_pair, slow=study_slow, leave_out=study_leave_out,
               ends=study_ends, hot=study_hot, small=study_small, splits=study_splits, refit=study_refit,
               ladder=study_ladder, omitted=study_omitted, routes=study_routes, jacobian=study_jacobian)


def run(cfg, names, D, runs=None):
    """Run the named studies; ``runs`` hands the base runs of the pymrm route to the studies that use them."""
    out = {}
    for name in names:
        kw = dict(runs=runs) if runs is not None and name in ("lines", "measured", "cost") else {}
        out.update(STUDIES[name](cfg, D, **kw))
    return out


def readings(D):
    """Each reading of the printed model: its distance to the authors' figures, and what it does to the message."""
    out = {}
    for name, change in READINGS.items():
        cfg = Setup(both=change)
        runs = base_runs(cfg)
        s, c = score_lines(runs[0], D), study_cost(cfg, D, runs)
        hot = [100 * (march(replace(Wood(T), **{**change, "gas_heat": 0.0}), "outflow")["t95"] / runs[1][T]["t95"] - 1)
               for T in FIT_T]
        w = Wood(831.0, **change)
        O, F = march(w, "outflow"), march(replace(w, perm_char=0.1))
        gap = [c[f"cost_oil_{T:.0f}"] - c[f"estimate_{T:.0f}"] for T in T_FURNACE]
        gap.append(100 * (O["oil"] - F["oil"] - again(replace(w, perm_char=0.1), O)[1][-1]))
        out[name] = dict(Y=s["line_Y_max"], T=s["line_T_max"], P=s["line_P_max"], products=s["line_products_max"],
                         oil=c["cost_oil_max"], t95=c["cost_t95_max"], heat=(max(hot), min(hot)), excess=max(gap))
    return out


# ---------------------------------------------------------------- the independent check values
def _closure_rows():
    w, T, (a, s, c) = Wood(), np.array(700.0), (200.0, 100.0, 60.0)
    eta, eps, B, lam = closures(w, T, a, s, c)
    _, cc, ct, cg = heat_capacities(T)
    out = {f"k_{q}_700K": v for q, v in zip(("t", "g", "is", "c", "c2", "g2"), arrhenius(w, T))}
    out.update(lambda_w_table=w.lam_w, lambda_c_table=w.lam_c, lambda_w_text=LAMBDA_TEXT[0],
               ratio_table_to_radial=w.lam_w / 0.1046, ratio_text_to_radial=LAMBDA_TEXT[0] / 0.1046, eta_point=eta,
               eps_point=eps, B_point=B, lambda_point=lam, Cc_700K=cc, Cpt_700K=ct, Cpg_700K=cg)
    for T in T_FURNACE:
        out[f"T_final_{T:.0f}"] = final_temperature(Wood(T))
    for T in SHORT:
        out[f"tar_isothermal_{T:.0f}"] = tar_share(Wood(T), final_temperature(Wood(T)))
    return out


def check_rows(R, runs):
    """The page's value for every row of ``check_values.csv`` from the study results ``R`` and the pymrm base runs."""
    out = _closure_rows()
    out["tar1_688_d0.05mm"] = R["small_tar"]
    full, outf, _ = runs
    for T in T_FURNACE:
        F, S, t = full[T], outf[T], f"{T:.0f}"
        out.update({f"full_t95_{t}": F["t95"], f"full_char_{t}": F["char"], f"full_tar_{t}": F["oil"],
                    f"full_gas_{t}": F["gas_made"], f"full_crack_{t}": F["crack"], f"full_Tcmax_{t}": F["Tmax"],
                    f"full_pmax_{t}": F["Pmax"], f"simple_t95_{t}": S["t95"], f"simple_tar_{t}": S["oil"],
                    f"simple_pmax_{t}": S["Pmax"], f"dtar_points_{t}": R[f"cost_oil_{t}"],
                    f"dt95_percent_{t}": R[f"cost_t95_{t}"], f"dtar_pressure_only_points_{t}": R[f"pressure_alone_{t}"]})
    for T in SHORT:
        t = f"{T:.0f}"
        out.update({f"dtar_points_B0.1_{t}": R[f"perm_both_0p1_{t}"], f"dtar_points_B0.01_{t}": R[f"perm_both_0p01_{t}"],
                    f"B_factor_one_point_{t}": R[f"one_factor_{t}"], f"Pc_one_point_{t}": R[f"one_P_{t}"],
                    f"Pc_afterwards_B0.1_{t}": R[f"perm_both_0p1_after_{t}"], f"Pc_full_B0.1_{t}": R[f"perm_both_0p1_P_{t}"]})
        for d in (5.0, 50.8, 100.0):
            out[f"full_tar_{t}_d{d:g}mm"] = R[f"size_full_oil_{t}_{d:g}"]
            out[f"dtar_points_{t}_d{d:g}mm"] = R[f"size_oil_{t}_{d:g}"]
    for T in (688, 736, 831):
        for k in ("no_gas_heat", "no_cracking", "no_reaction_heat", "text_lambda"):
            out[f"{k}_dt95_percent_{T}"], out[f"{k}_dtar_points_{T}"] = R[f"{k}_dt95_{T}"], R[f"{k}_doil_{T}"]
    return out


def check_rows_extra(R):
    """The same for ``check_values_extra.csv``."""
    out = {}
    cases = {(1, 1): None, (0.01, 1): "wood", (0.1, 1): "wood_0p1", (1, 0.1): "char", (1, 0.005): "char_as_wood"}
    for T in SHORT:
        for (a, b), tag in cases.items():
            name = f"{T:.0f}_wood_x{a:g}_char_x{b:g}"
            out[f"cost_points_{name}"] = R[f"cost_oil_{T:.0f}"] if tag is None else R[f"perm_{tag}_{T:.0f}"]
            out[f"Pc_full_{name}"] = R[f"Pmax_{T:.0f}"] if tag is None else R[f"perm_{tag}_P_{T:.0f}"]
    for case in ESTIMATE_CASES:
        name = case_name(*case)
        out[f"cost_{name}"], out[f"estimate_{name}"] = R[f"cost_{name}"], R[f"estimate_{name}"]
    return out

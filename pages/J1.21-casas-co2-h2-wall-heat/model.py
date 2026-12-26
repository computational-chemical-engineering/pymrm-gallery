"""Column model, front theory and hand rules for page J1.21 (CO2/H2 on activated carbon, wall heat).

The equations are those of Casas et al. (2012), Adsorption 18, 143-161, Eqs. 1 to 6, 9, 11, 12, 14, 15 and 19.
"The lab column" is the bed with its metal (tube and heating jacket, lumped as the wall); "the bed that keeps its heat" is the same bed with ``hL = 0``.
Units are SI, loadings in mol/kg.
"""

import warnings
from dataclasses import dataclass, fields, replace

import numpy as np
import scipy.sparse as sps
from pymrm import (ConvFluxTVD, NewtonBreakdown, NumJac, construct_convflux_upwind, construct_div, construct_grad,
                   newton, vanleer)
from pymrm.checks import find_roots, observed_orders

R = 8.314                     # J/(mol K)
LEVEL = 0.002                 # breakthrough mole fraction, p. 158
Z_TC = (0.10, 0.35, 0.60, 0.85, 1.10)   # thermocouples, m from the inlet, p. 145
UF = 0.863                    # velocity factor fitted by the page's makers to the reference run
HL_REF, HL_EXP = 55.6, 0.32   # bed-to-wall coefficient at 15 bar and its pressure exponent, same fit

# isotherm constants, Table 4 (p. 152): omega mol/kg, theta J/mol, Omega 1/Pa, Theta J/mol, s1, s2 1/K, s_ref, T_ref K
SIPS = {"H2": (6.66, 0.0, 0.70e-9, -9826.0, 0.0, 0.0, 0.9556, 273.0),
        "CO2": (1.38, -5628.0, 16.80e-9, -9159.0, 0.072, 0.106, 0.827, 329.0)}
LANGMUIR = {"H2": (5.35, 0.0, 0.88e-9, -10162.0, 0.0, 0.0, 1.0, 273.0),
            "CO2": (2.07, -4174.0, 5.59e-9, -13133.0, 0.0, 0.0, 1.0, 273.0)}
BANDED = {"permc_spec": "NATURAL", "diag_pivot_thresh": 0.0, "relax": 12, "panel_size": 4}   # cells in order: narrow band
P_RANGE = (1e5, 40e5)         # Pa: pressures of Table 1 and Fig. 2
T_RANGE = (298.15, 413.15)    # K: temperatures of the isotherms in Fig. 2


@dataclass(frozen=True)
class Bed:
    """One column and its feed; the defaults are the reference run (Tables 2 and 3) with the page's fits.

    ``hL = 0`` gives the bed that keeps its heat. ``Q`` is the feed flow at the pressure and temperature of
    the column. ``wall`` multiplies the cross-section of the wall, ``capacity`` both loadings. ``warm`` is the
    start temperature of bed and wall above the feed temperature.
    """

    p: float = 15e5
    T0: float = 298.15
    y: float = 0.5            # mole fraction CO2 in the feed, the rest is H2
    Q: float = UF * 1e-5
    hL: float = HL_REF
    hW: float = 5.0
    L: float = 1.20
    Ri: float = 0.0125
    Ro: float = 0.02
    eps_b: float = 0.403
    eps_t: float = 0.742
    rho_b: float = 507.0
    dp: float = 0.003
    Cs: float = 1000.0
    Cw: float = 4e6
    Dm: float = 4.3e-6
    dH_CO2: float = 26000.0   # heat released, J/mol (the paper prints -26000)
    dH_H2: float = 9800.0
    k_CO2: float = 0.15
    k_H2: float = 1.0
    cp_He: float = 20.8       # CHOSEN: the paper prints no gas heat capacities
    cp_H2: float = 29.0       # CHOSEN
    cp_CO2: float = 42.0      # CHOSEN
    wall: float = 1.0
    capacity: float = 1.0
    warm: float = 0.0
    langmuir: float = 0.0
    dispersion: float = 1.0
    floor: float = 1.0        # Pa: below it the isotherm goes on linearly
    eps_gas: float = 1.0      # factor on eps_t in the balances (break table)
    gas_heat: float = 1.0     # factor on the heat carried by the gas flow (break table)


def hl_law(p, h0=HL_REF, a=HL_EXP):
    """Bed-to-wall coefficient ``h0 (p / 15 bar)**a``, W/(m2 K)."""
    return h0 * (p / 15e5) ** a


def loadings(T, p_H2, p_CO2, langmuir=0.0, floor=0.0):
    """Equilibrium loadings of H2 and CO2, mol/kg (Eqs. 14 and 15 with Table 4).

    Below ``floor`` (Pa) the term ``(K p)**s`` goes on linearly to zero, because its slope is infinite at p = 0.
    """
    below = np.all(np.asarray(floor) > 0)

    def term(par, p):
        om, th, Om, Th, s1, s2, sr, Tr = par
        s = s1 * np.arctan(s2 * (T - Tr)) + sr
        pf = np.maximum(p, floor) if below else p
        x = (Om * np.exp(-Th / (R * T)) * pf) ** s
        if below:
            x = x * np.where(p < floor, p / floor, 1.0)
        return x, om * np.exp(-th / (R * T))

    def both(tab):
        a, qa = term(tab["H2"], p_H2)
        b, qb = term(tab["CO2"], p_CO2)
        d = 1.0 + a + b
        return qa * a / d, qb * b / d

    if not np.any(langmuir):
        return both(SIPS)
    s, la = both(SIPS), both(LANGMUIR)
    return tuple(np.where(np.asarray(langmuir) > 0, j, i) for i, j in zip(s, la))


class Column:
    """Several beds in one Newton system: axes (case, z, field), fields y_H2, y_CO2, T/100 K, F/F_feed.

    The loadings and the wall temperature are eliminated by the time step, so four fields remain. The gas flow F is the
    molar flux at the downstream face of the cell; the total balance gives it.
    """

    def __init__(self, beds, n=100, limiter=vanleer):
        self.beds, self.n = list(beds), n
        self.m = m = len(self.beds)
        self.g = {f.name: np.array([[float(getattr(b, f.name))] for b in self.beds]) for f in fields(Bed)}
        g = self.g
        self.A = np.pi * g["Ri"] ** 2
        self.u = g["Q"] / self.A                                    # superficial feed velocity, m/s
        self.F0 = self.u * g["p"] / (R * g["T0"])                   # mol/(m2 s)
        self.DL = (0.7 * g["Dm"] + 0.5 * g["dp"] * self.u / g["eps_b"]) * g["dispersion"]     # Eq. 19
        aw = np.pi * (g["Ro"] ** 2 - g["Ri"] ** 2) * g["wall"]
        self.wall_in = 2 * np.pi * g["hL"] * g["Ri"] / (g["Cw"] * aw)       # Eq. 6, 1/s
        self.wall_out = 2 * np.pi * g["hW"] * g["Ro"] / (g["Cw"] * aw)
        self.z = (np.arange(n) + 0.5) / n                           # cell centres over L
        self.scale = np.concatenate([self.F0, self.F0, self.F0, self.F0 * 3e3], 1)[:, None, :]
        x_f = np.linspace(0.0, 1.0, n + 1)
        self.shape = (m, n, 4)
        feed = np.concatenate([1 - g["y"], g["y"], g["T0"] / 100], 1)[:, None, :]
        # inlet z = 0: F y - eps_b D_L c dy/dz = F_feed y_feed, set as y = y_feed in the convective part and no
        # dispersive flux through the face; outlet z = L: zero gradient, the outflow carries the value of the last cell
        self.faces = ConvFluxTVD((m, n, 3), x_f, bc=({"a": 0, "b": 1, "d": feed}, {"outflow": True}),
                                 tvd_limiter=limiter, axis=1)
        still = {"a": 1, "b": 0, "d": 0}
        grad, _ = construct_grad((m, n, 3), x_f, bc=(still, still), axis=1)
        carry, carry_bc = construct_convflux_upwind((m, n, 1), x_f, axis=1, v=1.0,
                                                    bc=({"a": 0, "b": 1, "d": 1.0}, {"outflow": True}))
        self.div = construct_div((m, n, 4), x_f, nu=0, axis=1)      # nu = 0: Cartesian
        eye = lambda k, w, off, size: sps.kron(sps.eye_array(size), sps.eye_array(k, w, k=off), format="csc")
        cells, nf = m * n, m * (n + 1)
        self._three = eye(3, 4, 0, cells)                           # (y, y, T) out of the four fields
        flow = eye(1, 4, 3, cells)
        self._put_faces = eye(7, 3, 0, nf)                          # 7 face quantities: y, y, T, F, and three slopes
        put_flow, put_grad = eye(7, 1, -3, nf), eye(7, 3, -4, nf)
        self._fixed = (put_flow @ carry @ flow + put_grad @ grad @ self._three).tocsc()  # one constant matrix
        self._fixed_bc = np.asarray((put_flow @ carry_bc).todense()).ravel()
        self._jac_cell = NumJac(self.shape)
        self._jac_face = NumJac(shape_in=(m, n + 1, 7), shape_out=(m, n + 1, 4))
        self.nit = 0

    def _q_eq(self, T, yH, yC):
        g = self.g
        a, b = loadings(T, yH * g["p"], yC * g["p"], g["langmuir"], g["floor"])
        return a * g["capacity"], b * g["capacity"]

    def _hold(self, T, yH, yC, qH, qC):
        """H2, CO2, all moles and enthalpy per m3 of bed; the enthalpy is zero for the clean bed at T0."""
        g = self.g
        c, rb = g["eps_t"] * g["eps_gas"] * g["p"] / (R * T), g["rho_b"]
        cp = g["cp_He"] + (g["cp_H2"] - g["cp_He"]) * yH + (g["cp_CO2"] - g["cp_He"]) * yC
        heat = (c * cp + rb * (g["Cs"] + g["cp_H2"] * qH + g["cp_CO2"] * qC)) * (T - g["T0"])
        return np.stack([c * yH + rb * qH, c * yC + rb * qC, c + rb * (qH + qC),
                         heat - rb * (g["dH_H2"] * qH + g["dH_CO2"] * qC)], -1)

    def _flux(self, w):
        """Fluxes of H2, CO2, all moles and enthalpy from the face values and slopes, over ``scale``."""
        g = self.g
        yH, yC, T, F = w[..., 0], w[..., 1], 100 * w[..., 2], w[..., 3] * self.F0
        d = g["eps_b"] * self.DL * g["p"] / (R * T) / g["L"]
        jH, jC = F * yH - d * w[..., 4], F * yC - d * w[..., 5]
        cp = g["cp_He"] + (g["cp_H2"] - g["cp_He"]) * yH + (g["cp_CO2"] - g["cp_He"]) * yC
        carried = g["cp_He"] * F + (g["cp_H2"] - g["cp_He"]) * jH + (g["cp_CO2"] - g["cp_He"]) * jC
        heat = g["gas_heat"] * carried * (T - g["T0"]) - d * cp * 100 * w[..., 6]        # K_L = D_L C_g, p. 151
        return np.stack([jH, jC, F, heat], -1) / self.scale

    def _update(self, v, old, tau):
        """Loadings and wall temperature at the new time from the implicit step (Eqs. 3 and 6)."""
        g = self.g
        T = 100 * v[..., 2]
        eH, eC = self._q_eq(T, v[..., 0], v[..., 1])
        qH = (old[1] + tau * g["k_H2"] * eH) / (1 + tau * g["k_H2"])
        qC = (old[2] + tau * g["k_CO2"] * eC) / (1 + tau * g["k_CO2"])
        Tw = (old[3] + tau * (self.wall_in * T + self.wall_out * g["T0"])) / (1 + tau * (self.wall_in + self.wall_out))
        return T, qH, qC, Tw

    def _cell(self, v, old, tau):
        g = self.g
        T, qH, qC, Tw = self._update(v, old, tau)
        out = (self._hold(T, v[..., 0], v[..., 1], qH, qC) - old[0]) / tau[..., None]
        out[..., 3] += 2 * g["hL"] / g["Ri"] * (T - Tw)                                     # Eq. 5, heat to the wall
        return out * g["L"][..., None] / self.scale

    def residual(self, v, old, tau):
        """Residual and Jacobian of one implicit step."""
        v = v.reshape(self.shape)
        cell, J = self._jac_cell(lambda x: self._cell(x, old, tau), v)
        value, dvalue = self.faces(v[..., :3], 1.0)
        w = (self._fixed @ v.ravel() + self._fixed_bc + self._put_faces @ value.ravel()).reshape(self.m, self.n + 1, 7)
        flux, dflux = self._jac_face(self._flux, w)
        dw = self._fixed + self._put_faces @ (dvalue @ self._three)
        self.last_flux = flux
        return cell.ravel() + self.div @ flux.ravel(), J + (self.div @ dflux) @ dw

    def _solve(self, v, ahead, old, tau, tol):
        """Newton for one step from the extrapolated state ``ahead``; damping, from ``v``, only when that cycles."""
        for guess, option in ((ahead, {"damping": "none", "maxfev": 12}), (v, {"damping": "monotone", "maxfev": 25})):
            try:
                with np.errstate(all="ignore"):         # a trial state may be unphysical; the accepted one is not
                    sol = newton(self.residual, guess, args=(old, tau), tol=tol, backward_tol=None,
                                 lin_solver_kwargs=BANDED, **option)
            except NewtonBreakdown:
                continue
            self.nit += sol.nit
            if sol.success:
                return sol.x.reshape(self.shape)
        return None

    def run(self, t_end, steps=160, tol=1e-4, keep=False, second_order=True, early=None):
        """March all cases to their own ``t_end`` in ``steps`` equal steps.

        Second-order backward differences for a variable step, written as a backward Euler step from a shifted old
        state; the first step is backward Euler. A step on which Newton cycles between two branches of the limiter is
        cut in four. ``tol`` is the Newton tolerance on the scaled unknowns. ``second_order=False`` keeps backward Euler.
        ``early = (x, m)`` takes the first part ``x`` of the time in ``m`` steps, for the fast H2 front.
        """
        g, m, n = self.g, self.m, self.n
        dt0 = (np.broadcast_to(np.asarray(t_end, float), (m,)) / steps)[:, None]
        todo = [1.0] * steps if early is None else \
            [1 - early[0]] * steps + [steps * early[0] / early[1]] * early[1]
        v = np.zeros(self.shape)
        T = np.repeat(g["T0"] + g["warm"], n, 1)
        v[..., 2], v[..., 3] = T / 100, 1.0
        zero = np.zeros((m, n))
        # state: holdups, loadings of H2 and CO2, wall temperature, what entered minus what left, H2 that left
        now = (self._hold(T, zero, zero, zero, zero), zero, zero, T.copy(), np.zeros((m, 4)), np.zeros((m, 1)))
        before, v_old, r_old = None, v, 1.0
        start = now[0].mean(1)
        rows = []

        def record(s, v, now):
            T = 100 * v[..., 2]
            tc = [[np.interp(np.array(Z_TC) / bed.L, self.z, a[j]) for j, bed in enumerate(self.beds)] for a in (T, now[3])]
            # the outflow face carries the value of the last cell
            rows.append((s * dt0[:, 0], v[:, -1, 0], v[:, -1, 1], v[:, -1, 3], T.max(1), now[2].mean(1), now[5][:, 0],
                         np.array(tc[0]), np.array(tc[1])) + ((T, v[..., 1].copy(), now[2]) if keep else ()))

        record(0.0, v, now)
        s, self.cuts = 0.0, 0
        while todo:
            r = todo.pop()
            w = r / r_old
            if before is None or not second_order:
                old, tau = now, r * dt0
            else:
                old = tuple(((1 + w) ** 2 * a - w ** 2 * b) / (1 + 2 * w) for a, b in zip(now, before))
                tau = r * dt0 * (1 + w) / (1 + 2 * w)
            v_new = self._solve(v, v + 0.8 * min(w, 1.0) * (v - v_old), old, tau, tol)
            if v_new is None:
                if r < 0.01:
                    raise RuntimeError(f"no convergence at {s:.3f} of {steps} steps")
                todo += [r / 4] * 4
                self.cuts += 1
                continue
            T, qH, qC, Tw = self._update(v_new, old, tau)
            fl = self.last_flux * self.scale
            gain = fl[:, 0] - fl[:, -1]
            gain[:, 3] -= (2 * g["hL"] / g["Ri"] * (T - Tw)).mean(1) * g["L"][:, 0]
            new = (self._hold(T, v_new[..., 0], v_new[..., 1], qH, qC), qH, qC, Tw, old[4] + tau * gain,
                   old[5] + tau * fl[:, -1, :1])
            before, now, v_old, v, r_old = now, new, v, v_new, r
            s += r
            record(s, v, now)
        fed = np.concatenate([self.F0 * (1 - g["y"]), self.F0 * g["y"], self.F0, self.F0 * 3e3], 1) * steps * dt0
        closure = np.abs((now[0].mean(1) - start) * g["L"] - now[4]) / fed
        return History(self, [np.array(a) for a in zip(*rows)], closure)


def crossing(t, v, level, log=False):
    """First time at which ``v`` passes ``level`` upwards; nan when it does not."""
    above = np.flatnonzero(v > level)
    if not above.size or above[0] == 0:
        return np.nan
    i = above[0]
    a, b = v[i - 1], v[i]
    if log and a > 0:
        return t[i - 1] + (t[i] - t[i - 1]) * np.log(level / a) / np.log(b / a)
    return t[i - 1] + (t[i] - t[i - 1]) * (level - a) / (b - a)


def peak(v):
    """Maximum along axis 0, by the parabola through the highest sample and its two neighbours."""
    v = np.asarray(v)
    i = np.clip(v.argmax(0), 1, len(v) - 2)
    a, b, c = (np.take_along_axis(v, (i + s)[None], 0)[0] for s in (-1, 0, 1))
    den = a - 2 * b + c
    return np.where(den < 0, b - (c - a) ** 2 / np.where(den < 0, 8 * den, 1.0), np.maximum(b, np.maximum(a, c)))


class History:
    """Result of a march: outlet, thermocouples and holdup of every case against its own time."""

    def __init__(self, col, rows, closure):
        self.col, self.closure = col, closure
        self.t, self.yH2, self.yCO2, self.F, self.Tmax, self.qCO2, self.H2, self.T, self.Tw = rows[:9]
        self.profiles = rows[9:]                                    # T, y_CO2 and q_CO2 against z when kept

    def summary(self, j, level=LEVEL):
        """Breakthrough times (s), CO2 loading (mol/kg) and pure H2 (mol) at CO2 breakthrough, hottest point (K)."""
        t = self.t[:, j]
        tC = crossing(t, self.yCO2[:, j], level, log=True)
        at = lambda v: float(np.interp(tC, t, v)) if np.isfinite(tC) else np.nan
        return {"tH2": crossing(t, self.yH2[:, j], level, log=True), "tCO2": tC, "qCO2": at(self.qCO2[:, j]),
                "H2": at(self.H2[:, j]) * float(self.col.A[j, 0]), "Tmax": float(peak(self.Tmax[:, j])),
                "peaks": peak(self.T[:, j])}


# ---------------------------------------------------------------------------------------------------------------
# Closed forms and the front theory: no column, no grid
# ---------------------------------------------------------------------------------------------------------------

def feed_loadings(bed, T=None):
    """Loadings of H2 and CO2 in equilibrium with the feed at ``T`` (default: the feed temperature)."""
    a, b = loadings(bed.T0 if T is None else T, (1 - bed.y) * bed.p, bed.y * bed.p, bed.langmuir)
    return float(a) * bed.capacity, float(b) * bed.capacity


def _one_root(f, lo, hi):
    r = find_roots(f, lo, hi, n_scan=80)["roots"]
    if len(r) != 1:
        raise RuntimeError(f"{len(r)} roots between {lo:g} and {hi:g}, expected one")
    return float(r[0])


def _feed(bed):
    """Superficial velocity (m/s) and molar flux (mol/(m2 s)) of the feed."""
    u = bed.Q / (np.pi * bed.Ri ** 2)
    return u, u * bed.p / (R * bed.T0)


def hand_rule(bed, adsorbed_heat=True, voids=True, check=False):
    """Plateau temperature, loading and CO2 breakthrough time of the bed that keeps its heat, by two balances.

    Heat: the CO2 held per kg, ``q``, warms the carbon and itself, ``q dH = (Cs + q cp_CO2) (T2 - T0)`` with ``q`` the
    loading in equilibrium with the feed gas at ``T2``. CO2: what was fed up to ``t`` fills the bed,
    ``F0 y t = L (rho_b q + eps_t c2 y)``. ``check`` tests the inputs and warns outside the conditions in which the rule was tried.
    """
    if check:
        check_bed(bed)
        if not 0.25 <= bed.y <= 0.75 or bed.warm or not 298.1 <= bed.T0 <= 318.2 or not 5e5 <= bed.p <= 35e5:
            warnings.warn("outside the 24 tested conditions (25 to 75 % CO2, 25 to 45 C, 5 to 35 bar, bed at feed temperature): the time can be late by "
                          "more than 10 %", stacklevel=2)
    cp = bed.cp_CO2 if adsorbed_heat else 0.0

    def gap(T):
        q = feed_loadings(bed, T)[1]
        return T - bed.T0 - q * bed.dH_CO2 / (bed.Cs + cp * q)

    T2 = _one_root(gap, bed.T0 + 1e-6, bed.T0 + 200.0)
    q = feed_loadings(bed, T2)[1]
    gas = bed.eps_t * bed.p / (R * T2) * bed.y if voids else 0.0
    t = bed.L * (bed.rho_b * q + gas) / (_feed(bed)[1] * bed.y)
    if check and bed.k_CO2 * t < RATE_TESTED:
        warnings.warn(f"k_CO2 t = {bed.k_CO2 * t:.0f} is below the {RATE_TESTED:g} of the tested conditions: the rule leaves out the "
                      "uptake rate, and the time can be far too late in a short bed or at a high flow", stacklevel=2)
    if check and bed.L < SHORTEST:
        warnings.warn(f"the bed is shorter than {SHORTEST:g} m: dispersion widens the front, and the time can be more than 10 % late", stacklevel=2)
    return {"T2": T2, "q2": q, "t": t}


SHORTEST = 0.6                # m, shortest bed for which the rule was compared with the column
RATE_TESTED = 28.0            # smallest k_CO2 t of the 24 conditions, rounded down


def isothermal_front(bed):
    """CO2 breakthrough time when the bed stays at the feed temperature (s)."""
    u, F0 = _feed(bed)
    c = bed.p / (R * bed.T0)
    return bed.L * (bed.eps_t * c * bed.y + bed.rho_b * feed_loadings(bed)[1]) / (F0 * bed.y)


def slice_temperature(bed):
    """Temperature of a slice of bed and wall that has taken up its CO2 and H2 and shares the heat (K).

    ``rho_b A sum(q dH) = [Cw a_w + rho_b A (Cs + sum(q cp))] (T - T0)``, loadings in equilibrium with the feed at ``T``.
    """
    A = np.pi * bed.Ri ** 2
    wall = bed.Cw * bed.wall * np.pi * (bed.Ro ** 2 - bed.Ri ** 2)

    def gap(T):
        h, c = feed_loadings(bed, T)
        return (bed.rho_b * A * (h * bed.dH_H2 + c * bed.dH_CO2)
                - (wall + bed.rho_b * A * (bed.Cs + bed.cp_H2 * h + bed.cp_CO2 * c)) * (T - bed.T0))

    return _one_root(gap, bed.T0 + 1e-6, bed.T0 + 200.0)


def fronts(bed):
    """Adiabatic equilibrium fronts: He at T0 | pure H2 at T1 | plateau at T2, y2 | feed at T0.

    CO2, H2 (or He) and energy balances over three jumps give nine equations for T1, T2, y2, the flows of the three
    states (over the feed flow) and the three speeds (over the feed velocity). Local equilibrium, no dispersion, the slow
    heat front taken as one jump.
    """
    F0 = bed.p / (R * bed.T0)
    guess = hand_rule(bed)

    def state(T, yH, yC):
        c = bed.p / (R * T)
        a, b = loadings(T, yH * bed.p, yC * bed.p, bed.langmuir)
        a, b, y0 = a * bed.capacity, b * bed.capacity, 1 - yH - yC
        n = np.array([bed.eps_t * c * yH + bed.rho_b * a, bed.eps_t * c * yC + bed.rho_b * b, bed.eps_t * c * y0])
        cap = n @ np.array([bed.cp_H2, bed.cp_CO2, bed.cp_He]) + bed.rho_b * bed.Cs
        return np.append(n, cap * (T - bed.T0) - bed.rho_b * (a * bed.dH_H2 + b * bed.dH_CO2))

    def flow(F, T, yH, yC):
        y0 = 1 - yH - yC
        cp = yH * bed.cp_H2 + yC * bed.cp_CO2 + y0 * bed.cp_He
        return F * np.array([yH, yC, y0, cp * (T - bed.T0) * bed.gas_heat])

    S0, SF = state(bed.T0, 0.0, 0.0), state(bed.T0, 1 - bed.y, bed.y)
    JF = flow(F0, bed.T0, 1 - bed.y, bed.y)
    row = np.array([F0, F0, F0, F0 * 3e3])

    def balance(x):
        x = np.asarray(x).reshape(-1, 9)
        out = np.empty_like(x)
        for i, (a, b, y2, F1, F2, F3, wH, wC, wt) in enumerate(x):
            T1, T2 = bed.T0 + 100 * a, bed.T0 + 100 * b
            S1, S2 = state(T1, 1.0, 0.0), state(T2, 1 - y2, y2)
            J1, J2, J3 = flow(F0 * F1, T1, 1.0, 0.0), flow(F0 * F2, T2, 1 - y2, y2), flow(F0 * F3, bed.T0, 0.0, 0.0)
            heat = (0.1 * wt * (SF - S2) - (JF - J2)) / row
            co2 = (0.1 * wC * (S2 - S1) - (J2 - J1)) / row
            h2 = (0.1 * wH * (S1 - S0) - (J1 - J3)) / row
            out[i] = [heat[0], heat[1], heat[3], co2[0], co2[1], co2[3], h2[0], h2[2], h2[3]]
        return out

    # the time of the hand rule over L/u_feed starts the speeds
    w = 10 * bed.y * F0 / (bed.rho_b * guess["q2"] + bed.eps_t * bed.p / (R * guess["T2"]) * bed.y)
    start = np.array([0.04, (guess["T2"] - bed.T0) / 100, bed.y, 0.6, 1.0, 0.5, 3 * w, w, 0.1 * w])
    jac = NumJac((1, 9))
    sol = newton(lambda x: jac(balance, x), start[None], tol=1e-11, maxfev=60, damping="monotone")
    if not sol.success:
        raise RuntimeError(f"front theory: {sol.message}")
    a, b, y2, F1, F2, _, wH, wC, wt = sol.x.ravel()
    if not wt < wC < wH:
        raise RuntimeError("front theory: the three fronts are not in the assumed order")
    u, T2 = _feed(bed)[0], bed.T0 + 100 * b
    q2 = loadings(T2, (1 - y2) * bed.p, y2 * bed.p, bed.langmuir)[1] * bed.capacity
    return {"T1": bed.T0 + 100 * a, "T2": T2, "y2": y2, "F1": F1, "F2": F2, "q2": float(q2),
            "tCO2": bed.L / (0.1 * wC * u), "tH2": bed.L / (0.1 * wH * u), "t_heat": bed.L / (0.1 * wt * u)}


def printed_nusselt(bed, eta=(41.13, 0.32), K_from="D_L", length="dp", viscosity=1.5e-5, interstitial=False, exponential=True):
    """``h_L`` from the printed expression ``Nu = eta1 Re**eta2 exp(-6 dp / 2 Ri)`` (p. 152) with one reading of K_L and Re."""
    u, F0 = _feed(bed)
    c = bed.p / (R * bed.T0)
    D = {"D_L": 0.7 * bed.Dm + 0.5 * bed.dp * u / bed.eps_b, "0.7 D_m": 0.7 * bed.Dm, "D_m": bed.Dm}[K_from]
    K = D * c * ((1 - bed.y) * bed.cp_H2 + bed.y * bed.cp_CO2)
    size = {"dp": bed.dp, "2 R_i": 2 * bed.Ri}[length]
    Re = c * (0.044 * bed.y + 0.002 * (1 - bed.y)) * u / (bed.eps_b if interstitial else 1.0) * size / viscosity
    f = np.exp(-6 * bed.dp / (2 * bed.Ri)) if exponential else 1.0
    return {"D_L": D, "K_L": K, "Re": Re, "hL": eta[0] * Re ** eta[1] * f * K / (2 * bed.Ri)}


# ---------------------------------------------------------------------------------------------------------------
# For reuse
# ---------------------------------------------------------------------------------------------------------------

def check_bed(bed):
    """Raise on an input on the wrong side; warn outside the range of the isotherm measurements."""
    if not 0 < bed.y < 1:
        raise ValueError(f"feed fraction of CO2 y = {bed.y:g}: give a value between 0 and 1")
    for name in ("p", "T0", "Q", "L", "Ri", "rho_b", "Cs", "Cw", "k_CO2", "k_H2"):
        if not getattr(bed, name) > 0:
            raise ValueError(f"{name} = {getattr(bed, name):g} must be positive")
    if bed.hL < 0 or bed.hW < 0 or bed.Ro <= bed.Ri:
        raise ValueError("hL and hW must not be negative, and Ro must be larger than Ri")
    if not P_RANGE[0] <= bed.p <= P_RANGE[1]:
        raise ValueError(f"p = {bed.p / 1e5:g} bar is outside the {P_RANGE[0] / 1e5:g} to {P_RANGE[1] / 1e5:g} bar of the source "
                         "(give p in Pa)")
    if not T_RANGE[0] - 0.01 <= bed.T0 <= T_RANGE[1]:
        raise ValueError(f"T0 = {bed.T0:g} K is outside the {T_RANGE[0]:g} to {T_RANGE[1]:g} K of the isotherms")


def breakthrough(bed, n=100, steps=200, t_end=None):
    """First pass through a clean bed: CO2 breakthrough time (s), CO2 held then (mol/kg), pure H2 (mol), hottest point (K).

    ``bed.hL = 0`` is the bed that keeps its heat. With ``t_end`` given, a run that stops before breakthrough raises.
    """
    check_bed(bed)
    ends = [t_end] if t_end else [1.3 * isothermal_front(bed), 2.5 * isothermal_front(bed)]
    for end in ends:
        s = Column([bed], n).run(end, steps).summary(0)
        if np.isfinite(s["tCO2"]):
            break
    else:
        raise RuntimeError(f"no CO2 breakthrough (y = {LEVEL:g}) before {ends[-1]:.0f} s: give a longer t_end")
    if s["Tmax"] > T_RANGE[1]:
        warnings.warn(f"the bed reaches {s['Tmax']:.0f} K, above the isotherm measurements ({T_RANGE[1]:g} K)", stacklevel=2)
    return {"t": s["tCO2"], "q": s["qCO2"], "H2": s["H2"], "Tmax": s["Tmax"]}


def without_wall(bed):
    """The same bed without its metal: it keeps its heat."""
    return replace(bed, hL=0.0)


# ---------------------------------------------------------------------------------------------------------------
# Batches of runs and scores
# ---------------------------------------------------------------------------------------------------------------

LOW_RUN = (45.0, 0.25, 5.0)     # the model does not reach T_set + 12 K beyond 10 cm in this run
DELAYS = (60.0, 120.0, 200.0)      # s after the arrival: where the cooling curve is compared
BASE = {"h0": 51.2, "a": 0.257}    # h_L law refitted together with one velocity per run


def march(beds, n=100, steps=160, t_end=None, chunk=24, **kw):
    """Run named beds until CO2 has broken through; ``{name: summary}`` with the histories attached.

    The end time of a case starts from the hand rule and the isothermal front unless ``t_end`` gives it; a case that has
    not broken through is run again for longer. ``chunk`` cases share one Newton system.
    """
    ends = {}
    for k, b in beds.items():
        hot = hand_rule(b)["t"]
        ends[k] = (t_end or {}).get(k, 1.12 * hot if b.hL == 0 else 0.62 * (hot + isothermal_front(b)))
    out, todo = {}, list(beds)
    for stretch in (1.0, 1.4, 2.0, 3.0):
        late = []
        for i in range(0, len(todo), chunk):
            names = todo[i:i + chunk]
            col = Column([beds[k] for k in names], n)
            h = col.run([stretch * ends[k] for k in names], steps, **kw)
            for j, k in enumerate(names):
                s = h.summary(j)
                if not np.isfinite(s["tCO2"]) and k not in (t_end or {}):
                    late.append(k)
                    continue
                s.update(t=h.t[:, j], yCO2=h.yCO2[:, j], yH2=h.yH2[:, j], T=h.T[:, j], Tw=h.Tw[:, j], closure=h.closure[j],
                         z=col.z * beds[k].L, profiles=[a[:, j] for a in h.profiles])
                out[k] = s
        todo = late
        if not todo:
            return out
    raise RuntimeError(f"no breakthrough: {todo}")


def cell_count_study(beds, ns=(50, 100, 200), steps=180, early=(0.25, 220), limiter=None, **kw):
    """The same beds on several grids at one time step: ``{name: {n: summary}}``."""
    ends = {k: 620.0 if b.hL > 0 else 420.0 for k, b in beds.items()}
    out = {k: {} for k in beds}
    for n in ns:
        names = list(beds)
        col = Column([beds[k] for k in names], n, **({"limiter": limiter} if limiter else {}))
        h = col.run([ends[k] for k in names], steps, tol=1e-7, early=early, **kw)
        for j, k in enumerate(names):
            out[k][n] = {**h.summary(j), "closure": h.closure[j], "y_end": float(h.yCO2[-1, j]),
                         "T_end": h.T[-1, j], "t": h.t[:, j], "yCO2": h.yCO2[:, j]}
    return out


def orders(q):
    """Observed order from three grids at a ratio of two, and the limit with order 2."""
    values = dict(zip((1, 2, 4), q))
    return observed_orders(values.get, (1, 2, 4))["orders"][-1], q[2] + (q[2] - q[1]) / 3


def ref_bed(T_C, y, p_bar, **kw):
    """A bed at one of the paper's conditions, with the page's h_L law and velocity unless given."""
    p = p_bar * 1e5
    return Bed(**{"p": p, "T0": T_C + 273.15, "y": y, "hL": hl_law(p), **kw})


def refit_bed(cond, uf, h0, a, beta=1.0, **kw):
    """A bed of one refit: ``h_L = h0 (p/15 bar)**a`` and its own velocity factor. ``beta`` acts on the readings."""
    T_C, y, p_bar = cond
    return ref_bed(T_C, y, p_bar, Q=uf * 1e-5, hL=hl_law(p_bar * 1e5, h0, a), **kw)


class Runs:
    """The thermocouple readings of the 21 runs, and the score of a model against them."""

    def __init__(self, features, thinned):
        self.keys, self.obs = [], {}
        for key, g in features.groupby(["T_set_C", "y_CO2", "p_bar"], sort=False):
            g = g.sort_values("z_cm")
            key = tuple(float(x) for x in key)
            self.keys.append(key)
            sym = thinned[(thinned.T_set_C == key[0]) & (thinned.y_CO2 == key[1]) & (thinned.p_bar == key[2])]
            sym = [sym[sym.z_cm == z][["t_s", "T_K"]].to_numpy() for z in (10, 35, 60, 85, 110)]
            level, arrive = 12.0, g.t_arrival_meas_s.to_numpy(float)
            drawn = g.t_arrival_drawn_s.to_numpy(float)
            if key == LOW_RUN:            # the model does not reach T_set + 12 K beyond 10 cm
                level = 8.0
                arrive = np.array([crossing(s[:, 0], s[:, 1], key[0] + 273.15 + level) for s in sym])
            last = float(g.t_last_meas_s.min())
            tail = np.array([[np.interp(t + d, s[:, 0], s[:, 1]) if t + d < last - 2 else np.nan for d in DELAYS]
                             for t, s in zip(arrive, sym)])
            self.obs[key] = {"level": level, "arrive": arrive, "peak": g.T_peak_meas_K.to_numpy(float), "tail": tail,
                             "end": min(last, arrive.max() + 215), "drawn_arrive": drawn, "last": last,
                             "drawn_peak": g.T_peak_drawn_K.to_numpy(float), "T_last_35": float(g.T_last_meas_K.iloc[1]), "t_last_35": float(g.t_last_meas_s.iloc[1]),
                             "symbols": sym}

    def t_end(self, key):
        return 1.15 * self.obs[key]["end"]

    def compare(self, key, s, beta=1.0):
        """Relative arrival errors, peak errors (K) and cooling errors (K) at the five thermocouples.

        ``beta`` = 1 reads the mean bed temperature; above 1 the reading lies nearer the axis: T_w + beta (T - T_w).
        """
        o, T0, t = self.obs[key], key[0] + 273.15, s["t"]
        T = s["Tw"] + beta * (s["T"] - s["Tw"])
        arrive = np.array([crossing(t, T[:, j] - T0, o["level"]) for j in range(5)])
        tail = np.array([[np.interp(a + d, t, T[:, j]) if a + d < t[-1] else np.nan for d in DELAYS]
                         for j, a in enumerate(arrive)])
        # an arrival that the model misses counts as -50 %
        ea = np.where(np.isfinite(arrive), arrive / o["arrive"] - 1, -0.5)
        return ea, peak(T) - o["peak"], (tail - o["tail"]).ravel()

    def score(self, res, beta=1.0, first=1):
        """Scores over all runs; ``first=1`` leaves the thermocouple at 10 cm out of the arrivals, as the refits do."""
        c = {k: self.compare(k, res[k], beta) for k in self.keys}
        ea = np.array([v[0] for v in c.values()])
        ep = np.array([v[1] for v in c.values()])
        et = np.array([v[2] for v in c.values()])
        et = np.where(np.isfinite(et), et, 0.0)
        weight = np.array([0.3, 1, 1, 1, 1])
        total = ((ea * weight / 0.05) ** 2).sum() + ((ep / 3) ** 2).sum() + ((et / 3) ** 2).sum() / 3
        return self._numbers(100 * ea[:, first:], ep, total)

    def score_drawn(self, first=1):
        """The authors' own drawn lines against the same readings (20 runs; one line could not be separated)."""
        keys = [k for k in self.keys if k != LOW_RUN]
        ea = np.array([self.obs[k]["drawn_arrive"] / self.obs[k]["arrive"] - 1 for k in keys])
        ep = np.array([self.obs[k]["drawn_peak"] - self.obs[k]["peak"] for k in keys])
        return self._numbers(100 * ea[:, first:], ep, np.nan)

    @staticmethod
    def _numbers(ea, ep, total):
        rms = lambda v, **k: np.sqrt(np.mean(v ** 2, **k))
        return {"arrival_mean": ea.mean(), "arrival_rms": rms(ea), "peak_mean": ep.mean(), "peak_rms": rms(ep), "score": total,
                "run_arrival": rms(ea, axis=1), "run_peak": rms(ep, axis=1), "run_peak_mean": ep.mean(1), "n_arrivals": ea.size}


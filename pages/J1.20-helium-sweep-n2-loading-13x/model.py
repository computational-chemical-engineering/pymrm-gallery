"""Model of page J1.20: isotherms, a non-isothermal column with helium as the third gas, and the helium balance.

The column follows Eqs. 1 to 11 and 19 to 21 of Wilkins and Rajendran (2019) at constant pressure. Several
experiments are solved side by side in one Newton system. No plotting and no data loading here.
"""

import time
import warnings
from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sps
from pymrm import (ConvFluxTVD, NumJac, construct_convflux_upwind, construct_div, construct_grad, newton,
                   checks, vanleer)
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize, minimize_scalar

R_GAS = 8.314  # m3 Pa/(mol K), Table 3

# Table 3 (p. 132). The printed unit of the heat capacities is J/(mol K); 856 and 502 are used as J/(kg K).
TABLE3 = {
    "m_ads": 23.02e-3,   # kg
    "L": 6.4e-2,         # m
    "d_in": 2.82e-2,     # m
    "d_out": 3.18e-2,    # m
    "eps": 0.4,          # void fraction of the bed
    "eps_p": 0.35,       # void fraction of a particle
    "tau": 3.0,          # tortuosity
    "rho_p": 961.7,      # kg/m3
    "rho_w": 7800.0,     # kg/m3
    "Cps": 856.0,        # J/(kg K)
    "Cpw": 502.0,        # J/(kg K)
    "Dm": 1.6e-5,        # m2/s
    "Kz": 0.19,          # W/(m K)
    "h_in": 11.0,        # W/(m2 K)
    "h_out": 10.0,       # W/(m2 K)
}
V_DEAD = 0.6e-6          # m3, volume outside the bed (p. 118)
Z_T = 0.8                # place of the thermocouple over the bed length (caption of Fig. 7)

# CHOSEN, not printed as one value
R_P = 5e-4               # m, radius; p. 117 prints diameters of 0.8 to 1.2 mm
CPG = 30.0               # J/(mol K), gas and adsorbed phase
DH_N2 = 16.25e3 + R_GAS * 298.15  # J/mol, Eq. 17 with the energy of the EES row, for every N2 row

# Eq. 18: heat of adsorption of CO2, J/mol, linear in the loading (mol/kg)
DH_CO2 = (50.907e3, -5156.0)

AREA = np.pi / 4 * TABLE3["d_in"] ** 2
V_BED = AREA * TABLE3["L"]
V_VOID = TABLE3["eps"] * V_BED
# gas in the pores of the particles over the gas between them, with the particle void fraction of Table 3
PORE_RATIO = TABLE3["eps_p"] * (1 - TABLE3["eps"]) / TABLE3["eps"]
V_INTERNAL = 2.995e-4    # m3/kg, "internal pore volume" (p. 118)
PORE_RATIO_INTERNAL = PORE_RATIO + V_INTERNAL * TABLE3["m_ads"] / V_VOID


def isotherm_rows(table2):
    """CO2 row and the four N2 rows (qsat_b, b0, U_b, qsat_d, d0, U_d in SI units) from Table 2.

    The single-site row of N2 is used twice: on the site b of CO2 (SSL-PP) and on its site d (SSL-PN).
    """
    cols = ["qsat_b", "b0", "minus_dU_b", "qsat_d", "d0", "minus_dU_d"]
    rows = {(r["gas"], r["model"]): np.array([float(r[c]) for c in cols]) * [1, 1, 1e3, 1, 1, 1e3]
            for _, r in table2.iterrows()}
    ssl = rows["N2", "SSL"]
    return rows["CO2", "DSL"], {"SSL-PP": ssl, "SSL-PN": np.roll(ssl, 3), "EES": rows["N2", "EES"],
                                "UES": rows["N2", "UES"]}


def loading_over_conc(c1, c2, T, co2, n2):
    """Equilibrium loadings of CO2 and N2 divided by their concentrations, Eqs. 19 to 21, in m3/kg.

    ``co2`` and ``n2`` hold six constants along the first axis. The ratio stays finite at zero concentration.
    """
    beta = 1.0 / (R_GAS * T)
    b1, d1 = co2[1] * np.exp(co2[2] * beta), co2[4] * np.exp(co2[5] * beta)
    b2, d2 = n2[1] * np.exp(n2[2] * beta), n2[4] * np.exp(n2[5] * beta)
    site_b, site_d = 1.0 + b1 * c1 + b2 * c2, 1.0 + d1 * c1 + d2 * c2
    return co2[0] * b1 / site_b + co2[3] * d1 / site_d, n2[0] * b2 / site_b + n2[3] * d2 / site_d


def equilibrium(y1, y2, T_C, P_bar, co2, n2):
    """Equilibrium loadings (CO2, N2) in mol/kg at mole fractions y1, y2, temperature in C, pressure in bar."""
    T = T_C + 273.15
    c = P_bar * 1e5 / (R_GAS * T)
    g1, g2 = loading_over_conc(c * y1, c * y2, T, co2, n2)
    return g1 * c * y1, g2 * c * y2


def gas_unit(T_C, P_bar, void=V_VOID, mass=TABLE3["m_ads"]):
    """Gas that fills the voids of the bed once, per mass of adsorbent (mol/kg)."""
    return void * P_bar * 1e5 / (R_GAS * (T_C + 273.15)) / mass


@dataclass(frozen=True)
class Case:
    """One experiment. ``mode`` 'des': bed saturated with (y1, y2), swept with helium; 'ads': helium bed, feed (y1, y2)."""

    row: str
    T_C: float
    P_bar: float
    y1: float
    y2: float
    Q: float = 50.0          # inlet flow, cm3/min at T_C and P_bar
    mode: str = "des"
    P0: float | None = None  # pressure (bar) at which the bed was saturated; None: P_bar
    scale: float = 1.0       # factor on b0 and d0 of N2
    h_factor: float = 1.0    # factor on both heat transfer coefficients
    Dm: float = TABLE3["Dm"]
    Cpg: float = CPG
    isothermal: bool = False
    pore_ratio: float = 0.0  # gas in the pores over gas between the particles; 0 as in Eq. 1
    constant_flow: bool = False  # defect: the molar flow is held at its inlet value


class Column:
    """Packed column with CO2, N2 and helium, solved for many cases at once.

    Unknowns per cell: y_CO2, y_N2, T/100 K and F/F_in, the molar flow leaving the cell. The loadings and the
    wall temperature are local and are eliminated in the implicit time step. Time is counted in volumes of gas
    fed over the void volume of the bed.

    Parameters
    ----------
    cases : sequence of Case
        The experiments.
    co2 : array
        Constants of CO2 (Table 2).
    n2_rows : dict
        Constants of N2 per isotherm row.
    n : int
        Number of cells.
    """

    def __init__(self, cases, co2, n2_rows, n=40):
        self.cases, self.co2, self.n = list(cases), co2, n
        m = self.m = len(self.cases)
        col = lambda f: np.array([[f(c)] for c in self.cases], float)  # noqa: E731
        p = TABLE3
        self.n2 = [col(lambda c, k=k: n2_rows[c.row][k] * (c.scale if k in (1, 4) else 1.0)) for k in range(6)]
        self.T0, self.P = col(lambda c: c.T_C) + 273.15, col(lambda c: c.P_bar) * 1e5
        self.P0 = col(lambda c: c.P0 or c.P_bar) * 1e5
        self.y1, self.y2 = col(lambda c: c.y1), col(lambda c: c.y2)
        self.gas = 1 + col(lambda c: c.pore_ratio)                            # gas stored over gas in the voids
        self.des = np.array([c.mode == "des" for c in self.cases])
        self.Dm, self.Cpg, h = col(lambda c: c.Dm), col(lambda c: c.Cpg), col(lambda c: c.h_factor)
        self.v = col(lambda c: c.Q) * 1e-6 / 60 / (AREA * p["eps"])           # interstitial, m/s
        self.F_in = self.v * self.P / (R_GAS * self.T0)                       # mol/(m2 s) of void area
        self.DL = 0.7 * self.Dm + self.v * R_P                                # Eq. 11
        self.k0 = 15 * p["eps_p"] * self.Dm / p["tau"] / R_P**2 / p["rho_p"]  # Eqs. 6 and 7, loading per kg
        self.S = (1 - p["eps"]) / p["eps"] * p["rho_p"]                       # kg of particles per m3 of void
        ri, ro, rc = p["d_in"] / 2, p["d_out"] / 2, p["rho_w"] * p["Cpw"]
        self.w_in = 2 * ri * p["h_in"] * h / (ro**2 - ri**2) / rc             # Eq. 10
        self.w_out = 2 * ro * p["h_out"] * h / (ro**2 - ri**2) / rc
        self.h_bed = 2 * p["h_in"] * h / (p["eps"] * ri)                      # Eq. 9
        self.u = gas_unit(self.T0 - 273.15, self.P / 1e5)[:, 0]
        self.bed_mass = self.S * p["eps"] * V_BED                             # kg, from rho_p and eps
        self.shape = (m, n, 4)
        self.scale = np.concatenate([self.F_in] * 3 + [self.F_in * 3e3], 1)[:, None, :]
        self._operators()

    def _operators(self):
        m, n = self.m, self.n
        x_f = np.linspace(0, 1, n + 1)
        ads = ~self.des[:, None]
        feed = np.concatenate([ads * self.y1, ads * self.y2, self.T0 / 100], 1)[:, None, :]
        # inlet, convective part: y = y_feed, T = T_0. Outlet: the gas leaves with the values of the last cell.
        self.faces = ConvFluxTVD((m, n, 3), x_f, bc=({"a": 0, "b": 1, "d": feed}, {"outflow": True}),
                                 tvd_limiter=vanleer, axis=1)
        # dispersion and conduction: no flux at both ends (dy/dn = 0), so the total inlet flux is F_in y_feed
        still = {"a": 1, "b": 0, "d": 0}
        grad, _ = construct_grad((m, n, 3), x_f, bc=(still, still), axis=1)
        # molar flow: F/F_in = 1 on the inlet face, the unknown of a cell on its downstream face
        carry, carry_bc = construct_convflux_upwind((m, n, 1), x_f, axis=1, v=1.0,
                                                    bc=({"a": 0, "b": 1, "d": 1.0}, {"outflow": True}))
        self.div = construct_div((m, n, 4), x_f, nu=0, axis=1)  # nu = 0: straight column
        cells, nf = m * n, m * (n + 1)

        def pick(rows, cols, k, size):
            return sps.kron(sps.eye_array(size), sps.eye_array(rows, cols, k=k), format="csc")

        # face vector w = (y1, y2, T/100, F, dy1/dx, dy2/dx, d(T/100)/dx)
        self.three = pick(3, 4, 0, cells)
        self.put = pick(7, 3, 0, nf)
        self.fixed = pick(7, 1, -3, nf) @ carry @ pick(1, 4, 3, cells) + pick(7, 3, -4, nf) @ grad @ self.three
        self.fixed_bc = np.asarray((pick(7, 1, -3, nf) @ carry_bc).todense()).ravel()
        self.jac_cell = NumJac(self.shape)
        self.jac_face = NumJac(shape_in=(m, n + 1, 7), shape_out=(m, n + 1, 4))
        # cases with a fixed temperature or a fixed flow: that balance is replaced by unknown = target
        fixed_T = np.array([c.isothermal for c in self.cases], float)
        fixed_F = np.array([c.constant_flow for c in self.cases], float)
        drop, target = np.zeros(self.shape), np.zeros(self.shape)
        drop[..., 3], target[..., 3] = fixed_T[:, None], fixed_T[:, None] * self.T0 / 100
        drop[..., 2], target[..., 2] = fixed_F[:, None], fixed_F[:, None]
        self.target, self.pins = target.ravel(), None
        if drop.any():
            e = np.eye(4)
            pin = (sps.kron(sps.diags_array(np.repeat(fixed_T, n)), np.outer(e[3], e[2]), format="csc")
                   + sps.kron(sps.diags_array(np.repeat(fixed_F, n)), np.outer(e[2], e[3]), format="csc"))
            self.pins = sps.diags_array(1 - drop.ravel(), format="csc"), pin

    def hold(self, T, y1, y2, q1, q2):
        """Content of a cell per m3 of void: CO2, N2, all gas (mol) and enthalpy above T_0 (J).

        The gas in the pores of the particles, if any, has the composition of the gas between them.
        """
        c = self.gas * self.P / (R_GAS * T)
        heat = (c * self.Cpg + self.S * (TABLE3["Cps"] + self.Cpg * (q1 + q2))) * (T - self.T0)
        heat = heat - self.S * (DH_CO2[0] * q1 + DH_CO2[1] / 2 * q1**2 + DH_N2 * q2)
        return np.stack([c * y1 + self.S * q1, c * y2 + self.S * q2, c + self.S * (q1 + q2), heat], -1)

    def flux(self, w):
        """Fluxes through a face, over their scales: CO2, N2, all gas and enthalpy."""
        T, F = 100 * w[..., 2], w[..., 3] * self.F_in
        d = self.DL * self.P / (R_GAS * T) / TABLE3["L"]
        cond = TABLE3["Kz"] / TABLE3["eps"] / TABLE3["L"]
        return np.stack([F * w[..., 0] - d * w[..., 4], F * w[..., 1] - d * w[..., 5], F,
                         self.Cpg * F * (T - self.T0) - cond * 100 * w[..., 6]], -1) / self.scale

    def local(self, v, old, tau):
        """Loadings and wall temperature at the end of an implicit step (linear equations, solved here)."""
        T, y1, y2 = 100 * v[..., 2], v[..., 0], v[..., 1]
        c = self.P / (R_GAS * T)
        g1, g2 = loading_over_conc(y1 * c, y2 * c, T, self.co2, self.n2)
        q1 = (old[1] + tau * self.k0 * y1 * c) / (1 + tau * self.k0 / g1)
        q2 = (old[2] + tau * self.k0 * y2 * c) / (1 + tau * self.k0 / g2)
        Tw = (old[3] + tau * (self.w_in * T + self.w_out * self.T0)) / (1 + tau * (self.w_in + self.w_out))
        return T, q1, q2, Tw

    def _cell(self, v, old, tau):
        T, q1, q2, Tw = self.local(v, old, tau)
        out = (self.hold(T, v[..., 0], v[..., 1], q1, q2) - old[0]) / tau[..., None]
        out[..., 3] += self.h_bed * (T - Tw)
        return out * TABLE3["L"] / self.scale

    def residual(self, v, old, tau):
        """Residual and Jacobian of one implicit step."""
        v = v.reshape(self.shape)
        cell, jac = self.jac_cell(lambda x: self._cell(x, old, tau), v)
        value, dvalue = self.faces(v[..., :3], 1.0)
        w = (self.fixed @ v.ravel() + self.fixed_bc + self.put @ value.ravel()).reshape(self.m, self.n + 1, 7)
        f, df = self.jac_face(self.flux, w)
        res = cell.ravel() + self.div @ f.ravel()
        jac = jac + (self.div @ df) @ (self.fixed + self.put @ (dvalue @ self.three))
        if self.pins is not None:
            keep, pin = self.pins
            res = keep @ res + pin @ v.ravel() - self.target
            jac = keep @ jac + pin
        return res, jac

    def start(self):
        """State at time zero and its local fields."""
        one = np.ones((self.m, self.n))
        y1, y2 = one * self.y1 * self.des[:, None], one * self.y2 * self.des[:, None]
        c0 = self.P0 / (R_GAS * self.T0)
        g1, g2 = loading_over_conc(c0 * y1, c0 * y2, self.T0, self.co2, self.n2)
        v = np.stack([y1, y2, one * self.T0 / 100, one], -1)
        return v, (self.hold(one * self.T0, y1, y2, g1 * c0 * y1, g2 * c0 * y2), g1 * c0 * y1, g2 * c0 * y2,
                   one * self.T0)

    def march(self, tbar_end=25.0, steps=500, euler=False, tol=1e-8):
        """March to ``tbar_end``; the first unit step is split in fifteen because the feed jumps at time zero.

        Second-order backward differences (``euler=True``: first order). The outlet integrals use the same
        formula. Returns a dictionary of histories (first axis: time) and of numbers per case.
        """
        v, now = self.start()
        dt0 = tbar_end * TABLE3["L"] / self.v / steps
        before, v_old, r_old, s = None, v, 1.0, 0.0
        acc = acc_old = np.zeros((3, self.m))
        first, self.q0 = now[0], now[2][:, 0]
        out = [(0.0, v[:, -1, 0], v[:, -1, 1], np.ones(self.m), self._thermocouple(v))]
        self.newton_steps, moved, he_max = 0, 0.0, 0.0
        for r in [0.05] * 10 + [0.1] * 5 + [1.0] * (steps - 1):
            w = r / r_old
            if before is None or euler:
                old, base, tau = now, acc, r * dt0
            else:
                a, b = (1 + w) ** 2 / (1 + 2 * w), w**2 / (1 + 2 * w)
                old, base = tuple(a * x - b * z for x, z in zip(now, before)), a * acc - b * acc_old
                tau = r * dt0 * (1 + w) / (1 + 2 * w)
            sol = newton(self.residual, v, args=(old, tau), tol=tol, backward_tol=None, damping="none", maxfev=25)
            if not sol.success:
                raise RuntimeError(f"no convergence at step {s}: {sol.message}")
            self.newton_steps += sol.nit
            v_old, v = v, sol.x.reshape(self.shape)
            T, q1, q2, Tw = self.local(v, old, tau)
            y1, y2, F = v[:, -1, 0], v[:, -1, 1], v[:, -1, 3]  # outflow face: values of the last cell
            he = 1 - y1 - y2
            rate = np.array([y2 / np.where(he > 1e-6, he, np.nan), y2, F * y2])  # no ratio without helium
            before, acc_old = now, acc
            acc = base + (tau * self.v / TABLE3["L"])[:, 0] * rate
            now = (self.hold(T, v[..., 0], v[..., 1], q1, q2), q1, q2, Tw)
            r_old = r
            s += r
            he_max = np.maximum(he_max, ((1 - v[..., 0] - v[..., 1]) * self.T0 / T).mean(1))
            moved = np.maximum(moved, np.abs(T - self.T0).max(1))
            out.append((s * tbar_end / steps, y1, y2, F, self._thermocouple(v)))
        h = dict(zip(("tbar", "y1", "y2", "F", "T8"), (np.array(x) for x in zip(*out))))
        c0 = (self.P / (R_GAS * self.T0))[:, 0]
        self.state = v
        h.update(I=acc[0], area=acc[1], n2_out=acc[2], q0=self.q0, left=q2.mean(1), u=self.u, moved=moved, he_max=he_max,
                 content0=first[..., 1].mean(1) / c0, content=now[0][..., 1].mean(1) / c0)
        return h

    def _thermocouple(self, v):
        x = (np.arange(self.n) + 0.5) / self.n
        return np.array([np.interp(Z_T, x, a) for a in 100 * v[..., 2]]) - 273.15

    def kappa(self, h):
        """Helium-storage term of a desorption in units of y20^2/y_He0.

        From I = q/u + g (y20 + kappa y20^2/y_He0), with q the adsorbed N2 and g the gas stored over the gas between
        the particles (1 without gas in the pores).
        """
        y1, y2, g = self.y1[:, 0], self.y2[:, 0], self.gas[:, 0]
        return (h["I"] - g * y2 - self.q0 / self.u) * (1 - y1 - y2) / y2**2 / g


def ratio_integral(y1, y2, tbar_end=25.0, lag=0.0, points=5001):
    """Integrals of y2/y_He and of y2 over 0 to ``tbar_end``: straight lines between points, trapezoid rule.

    ``lag`` reads the curves that much later: the gas at the outlet of the bed was there ``lag`` before it was
    recorded. ``y1`` and ``y2`` are pairs (times, values).
    """
    t = np.linspace(0, tbar_end, points)

    def on(p):
        o = np.argsort(p[0], kind="stable")
        return np.interp(t + lag, np.asarray(p[0])[o], np.asarray(p[1])[o])

    a, b = on(y1), on(y2)
    return np.trapezoid(b / (1 - a - b), t), np.trapezoid(b, t)


def helium_balance(I, y1, y2, u, kappa, pore_ratio):
    """N2 loading q = u (I - y20 - (1 + pore_ratio) kappa y20^2/y_He0), in mol/kg, N2 in the pores included."""
    return u * (I - y2 - (1 + pore_ratio) * kappa * y2**2 / (1 - y1 - y2))


def bracket(I, y1, y2, u, pore_ratio):
    """Smallest and largest N2 loading without a column: the helium stored lies between 0 and all it can be."""
    return u * (I - y2 - (1 + pore_ratio) * y2 * (y1 + y2) / (1 - y1 - y2)), u * (I - y2)


# --- functions for reuse ---------------------------------------------------------------------------------------

def bearable_flow_error(accuracy, selectivity, time_ratio=1.0):
    """Relative error of the outlet amount that an adsorption breakthrough may have.

    When the strongly held gas has filled the bed, the weakly held gas that has left is (selectivity - 1) times the
    amount held. For a longer balance the gas in the voids is neglected: the outlet amount is then larger by
    (time_ratio - 1) times the weakly held gas in the voids, so the bearable error is a little smaller.

    Parameters
    ----------
    accuracy : float
        Wanted relative accuracy of the loading of the weakly held gas, between 0 and 1.
    selectivity : float
        (q1/y1)/(q2/y2) at the feed, above 1 (gas 1 is held more strongly).
    time_ratio : float
        Length of the integration over the time at which the strongly held gas has filled the bed, at least 1.

    Returns
    -------
    float
        ``accuracy / (selectivity * time_ratio - 1)``.
    """
    if not 0 < accuracy < 1:
        raise ValueError("accuracy is a fraction between 0 and 1")
    if not (np.isfinite(selectivity) and selectivity > 1):
        raise ValueError("selectivity must be above 1: gas 1 is the strongly held one")
    if not (np.isfinite(time_ratio) and time_ratio >= 1):
        raise ValueError("time_ratio must be 1 or more: the balance runs at least until the bed is full")
    return accuracy / (selectivity * time_ratio - 1)


# the four runs behind the page's numbers: smallest and largest value of each input
TESTED = {"T_C": (23.9, 24.6), "P_bar": (0.95, 0.97), "sweep_ccm": (50.0, 50.0), "y_He0": (0.5, 0.5)}


def helium_sweep_loading(time_s, y_strong, y_weak, y_strong0, y_weak0, sweep_ccm, void_m3, mass_kg, T_C, P_bar,
                         pore_ratio, kappa=None, lag_s=0.0, end_fraction=0.02):
    """Loading of a weakly held gas from the outlet composition while the bed is swept with helium.

    Parameters
    ----------
    time_s, y_strong, y_weak : array
        Time since the switch to helium (s, increasing, first value at or near 0) and outlet mole fractions of
        the strongly and the weakly held gas. The rest must be helium.
    y_strong0, y_weak0 : float
        Composition of the gas that saturated the bed; the rest is helium and must not be zero.
    sweep_ccm : float
        Helium flow, cm3/min at ``T_C`` and ``P_bar``.
    void_m3, mass_kg : float
        Gas volume between the particles (m3) and mass of adsorbent (kg).
    T_C, P_bar : float
        Temperature and pressure of the bed.
    pore_ratio : float
        Gas in the pores of the particles over the gas between them, eps_p (1 - eps)/eps. There is no default: give 0
        only for particles without pores. The loading counts the weakly held gas in the pores; for the adsorbed
        amount alone subtract pore_ratio times that gas between the particles.
    kappa : float, optional
        Helium-storage term from a column model. Without it only the bracket is returned.
    lag_s : float
        Delay of the recorded composition, from a blank run.
    end_fraction : float
        The last y_weak must be below this part of ``y_weak0``.

    Returns
    -------
    dict
        ``low`` and ``high`` (mol/kg), and ``value`` when ``kappa`` is given. ``low`` is not below zero. The
        width of the bracket grows as (1 + pore_ratio) y_weak0 (1 - y_He0)/y_He0: with little helium at the start it says nothing.
    """
    t, y1, y2 = (np.asarray(a, float) for a in (time_s, y_strong, y_weak))
    he0 = 1 - y_strong0 - y_weak0
    if min(sweep_ccm, void_m3, mass_kg, P_bar) <= 0 or T_C <= -273.15:
        raise ValueError("flow, void volume, mass, pressure and absolute temperature must be positive")
    if not 1e-5 <= void_m3 / mass_kg <= 1e-2:
        raise ValueError(f"{void_m3 / mass_kg:.3g} m3 of voids per kg is not that of a packed bed: give m3 and kg")
    if not (np.isfinite(pore_ratio) and pore_ratio >= 0):
        raise ValueError("pore_ratio must be 0 or more")
    if y_weak0 <= 0 or y_strong0 < 0 or he0 <= 1e-9:
        raise ValueError("the starting gas needs the weakly held gas and some helium: without helium at the "
                         "start there is no flow standard")
    if not (t.ndim == 1 and t.shape == y1.shape == y2.shape and t.size > 2 and np.all(np.diff(t) > 0)):
        raise ValueError("time must increase, with one composition per time")
    if lag_s < 0 or t[0] < 0 or lag_s >= t[-1]:
        raise ValueError("times and lag must not be negative, and the lag must be shorter than the record")
    if not np.all(np.isfinite(y1 + y2)) or min(y1.min(), y2.min()) < -0.005 or np.max(y1 + y2) >= 1:
        raise ValueError("mole fractions must lie between 0 and 1 and leave room for helium")
    if y2[-1] > end_fraction * y_weak0:
        raise ValueError("the curve of the weakly held gas has not come down: integrate longer")
    if kappa is not None and not 0 <= kappa <= (y_strong0 + y_weak0) / y_weak0:
        raise ValueError("kappa lies between 0 and (1 - y_He0)/y_weak0")
    per_bed = void_m3 / (sweep_ccm * 1e-6 / 60)      # s for one bed volume of gas
    if t[0] > 0.5 * per_bed:
        raise ValueError("the record starts too late: the first half bed volume is missing")
    for name, x in (("T_C", T_C), ("P_bar", P_bar), ("sweep_ccm", sweep_ccm), ("y_He0", he0)):
        lo, hi = TESTED[name]
        if not lo * (1 - 1e-9) <= x <= hi * (1 + 1e-9):
            warnings.warn(f"{name} = {x:.4g} lies outside the measured runs of this page ({lo:g} to {hi:g})",
                          stacklevel=2)
    I, _ = ratio_integral((t / per_bed, y1), (t / per_bed, y2), (t[-1] - lag_s) / per_bed, lag_s / per_bed,
                          20001)
    u = gas_unit(T_C, P_bar, void_m3, mass_kg)
    low, high = bracket(I, y_strong0, y_weak0, u, pore_ratio)
    if high <= 0:
        raise ValueError("less of the weakly held gas came out than the voids hold: check the units of time (s) and flow "
                         "(cm3/min)")
    out = {"low": max(0.0, float(low)), "high": float(high)}
    if kappa is not None:
        out["value"] = float(helium_balance(I, y_strong0, y_weak0, u, kappa, pore_ratio))
    return out


# --- the studies of the page ------------------------------------------------------------------------------------

ROWS = ("UES", "EES", "SSL-PN", "SSL-PP")
STD_T, STD_P = 273.15, 1.01325  # K and bar behind sccm in this page (0 C, 1 atm)
SCALES = (0.7, 1.0, 1.3)        # N2 constants at which the helium-storage term is computed
FIT_SCALES = (0.1, 0.3, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5)
DM_HELIUM = 7e-5                # m2/s, reading: a diffusivity for pairs with helium (general knowledge)
V_FLOW_T = 294.15               # K, reading: 50 cm3/min counted at 21 C and 1 atm


@dataclass(frozen=True)
class Config:
    """Switches for the break table; the defaults are the page's own choices."""

    n2_row: str | None = None          # flow worth with the N2 loading of an isotherm row instead of Table 1
    fractions: bool = True             # selectivity with the mole fractions (Eq. 26)
    table_factor: float = 1.0          # factor on the printed N2 loadings
    flow_out: str = "helium"           # outlet flow in the balance: 'helium', 'constant' or 'column'
    baseline: bool = True              # subtract the gas in the voids
    storage: bool = True               # subtract the helium-storage term
    spread_row: str = "UES"            # isotherm row behind the printed spreads
    printed_runs: str = "helium"       # runs behind the printed spread: 'helium', 'none' or 'all'
    time_factor: float = 1.0           # factor on the time axis of every digitised curve
    column_constant_flow: bool = False
    euler: bool = False
    ladder_runs: int = 4
    Dm: float = TABLE3["Dm"]
    last_face: bool = True             # count the N2 that leaves through the last face
    jac_factor: float = 1.0
    cells: tuple = (30, 60)            # grids of the space check
    loose_tol: float = 1e-8            # Newton tolerance whose effect is measured
    storage_row: str = "UES"           # row behind the helium stored in the bed
    fit_P0: float | None = None        # start pressure (bar) of the fitted column
    fit_h: float = 1.0                 # factor on the heat transfer coefficients of the fitted column
    Cpg_page: float = CPG
    Cpg_table: float = 1600.0          # J/(mol K), Table 3 read as printed
    end_from: float = 15.0             # bed volumes after which the end value of y_N2 is taken
    langmuir: float = 2.0              # constant of the one-parameter shape y2/(1 + K y1)
    ads_h: float = 1.0                 # factor on the heat transfer coefficients in the CO2 breakthroughs
    new_row: str = "EES"               # isotherm row of the reuse case
    new_case_lag: float = 0.0          # delay (bed volumes) left in the record of the reuse case
    pores: float = 1.0                 # factor on the gas in the pores in the balance of measured curves (0: left out)
    late: float = 0.0                  # delay (bed volumes) left in the measured desorption curves
    sweep: float = 1.0                 # factor on the helium flow used in the balance of a desorption
    warm: bool = True                  # correct the test on N2 alone for the bed that is still warm


@dataclass(frozen=True)
class Reading:
    """One way to read a measured desorption curve."""

    label: str
    lag: float = 0.0
    stretch: tuple = (1.0, 1.0, 1.0, 1.0)
    offset: bool = False          # subtract the mean y_N2 after 15 bed volumes
    tail: bool = False            # hold that mean until 500 bed volumes
    voids: float = 1.0            # factor on the gas volume in the baseline
    y_factor: float = 1.0
    source: str = "UES"           # column behind the storage term
    pores: float = PORE_RATIO     # gas in the pores over the gas in the voids of Table 3
    mid: float = 0.0              # y_N2 recorded too low halfway up the curve, by this part of the feed


NO_PORES = Reading("no helium in the pores", pores=0.0)


def _static_at(static, T_C, method, p):
    """Loading (mol/kg) of the printed static rows of one temperature and method at N2 pressure ``p`` (bar), linear between rows."""
    r = static[(static.temperature_C == T_C) & (static.method == method)].sort_values("pressure_bar")
    x, q = r.pressure_bar.to_numpy(float), r.loading_mol_kg.to_numpy(float)
    if not x[0] <= p <= x[-1]:
        raise ValueError(f"N2 pressure {p:.3f} bar outside the {method} rows at {T_C} C ({x[0]} to {x[-1]} bar)")
    return float(np.interp(p, x, q))


class Lab:
    """Data of the paper, columns solved so far, and the studies of the page.

    Parameters
    ----------
    table1, table2, fig4a, fig6, fig7, fig5a : DataFrame
        The page's CSV files.
    static : DataFrame, optional
        Static N2 loadings of the authors at 0 and 25 C (supplement, Table 2), columns ``temperature_C``,
        ``method`` (volumetric, gravimetric or origin), ``pressure_bar``, ``loading_mol_kg``; needed by ``static_n2``.
    """

    def __init__(self, table1, table2, fig4a, fig6, fig7, fig5a, static=None):  # codehealth: allow params -- the page's CSV files, one per source
        self.static = static
        self.co2, self.n2 = isotherm_rows(table2)
        self.done, self.seconds = {}, 0.0
        ads = table1[(table1.type == "adsorption") & table1.y_CO2.notna() & table1.y_N2.notna()]
        des = table1[table1.type == "desorption"]
        self.ads = ads[["Q_in_ccm", "T_C", "P_bar", "y_CO2", "y_N2", "q_CO2"]].astype(float).to_numpy()
        self.des = des[["T_C", "P_bar", "y_CO2", "y_N2", "q_N2"]].astype(float).to_numpy()
        single = table1[(table1.type == "adsorption") & table1.y_CO2.isna()]
        self.single = single[["Q_in_ccm", "T_C", "P_bar", "y_N2", "q_N2"]].astype(float).to_numpy()
        self.half = fig5a.tbar_half.to_numpy(float)
        self.ci = fig6.ci95_half_width.to_numpy(float)
        self.runs = [tuple(r) for r in self.des[5:]]
        self.P_fill = tuple(self.ads[5:, 2])  # bar, breakthrough runs with the same four gases
        self.names = [f"{r[2]:.2f}/{r[3]:.2f}" for r in self.runs]
        self.fig7 = {k: (g.tbar.to_numpy(float), g.value.to_numpy(float))
                     for k, g in fig7.groupby(["quantity", "run_yCO2_yN2", "series"])}
        self.fig4a = {(float(k[0]), k[1]): (g.tbar.to_numpy(float), g.y_N2.to_numpy(float))
                      for k, g in fig4a.groupby(["y_N2_feed", "series"])}
        self.y1, self.y2 = (np.array([r[k] for r in self.runs]) for k in (2, 3))
        self.y_he0 = 1 - self.y1 - self.y2
        self.u = np.array([gas_unit(r[0], r[1]) for r in self.runs])
        self.table = np.array([r[4] for r in self.runs])

    @property
    def spacing(self):
        """Mean distance (bed volumes) between the measured CO2 points of each run."""
        t = [self.curve(i, "experiment", "yCO2")[0] for i in range(4)]
        return np.array([(x.max() - x.min()) / (len(x) - 1) for x in t])

    # -- columns, each solved once per run of the page --

    def solve(self, cases, n=40, steps=500, tbar_end=25.0, euler=False, tol=1e-8):
        """March ``cases`` (cached within this run)."""
        key = (tuple(cases), n, steps, tbar_end, euler, tol)
        if key not in self.done:
            t0 = time.perf_counter()
            col = Column(cases, self.co2, self.n2, n)
            self.done[key] = col, col.march(tbar_end, steps, euler, tol)
            self.seconds += time.perf_counter() - t0
        return self.done[key]

    def case(self, i, row="UES", **kw):
        """Desorption run ``i`` (0 to 3) with one isotherm row."""
        T, P, y1, y2, _ = self.runs[i]
        return Case(row, T, P, y1, y2, **kw)

    def storage(self, source="UES", P0=None):
        """Nodes (loading, kappa) per run, and the histories at the row's own constants (every third case from 1).

        The four isotherm rows at one start pressure are one solve, the three other sources another.
        """
        other = {"isothermal": dict(isothermal=True), "helium pairs": dict(Dm=DM_HELIUM), "filled": {}}
        if source in other:
            cases = [self.case(i, scale=s, P0=self.P_fill[i] if name == "filled" else None, **kw)
                     for name, kw in other.items() for i in range(4) for s in SCALES]
            first = 12 * list(other).index(source)
        else:
            cases = [self.case(i, row, P0=P0, scale=s) for row in ROWS for i in range(4) for s in SCALES]
            first = 12 * ROWS.index(source)
        col, h = self.solve(cases, steps=250)
        part = slice(first, first + 12)
        h, k = {a: x if a == "tbar" else x[..., part] for a, x in h.items()}, col.kappa(h)[part]
        return h["q0"].reshape(4, 3), k.reshape(4, 3), h

    def curve(self, i, series, quantity, factor=1.0):
        """Points of Fig. 7 for run ``i``."""
        t, y = self.fig7[quantity, self.names[i], series]
        return t * factor, y

    def equilibrium(self, i, row="UES", P0=None):
        """N2 loading of an isotherm row at the start of run ``i``."""
        T, P, y1, y2, _ = self.runs[i]
        return equilibrium(y1, y2, T, P0 or P, self.co2, self.n2[row])[1]

    def end_offset(self, i, start=15.0):
        """Mean of the measured y_N2 after ``start`` bed volumes."""
        t, y = self.curve(i, "experiment", "yN2")
        return float(y[t > start].mean())

    # -- the flow that the N2 is worth --

    def flow_worth(self, row=None, fractions=True, Q=None, table_factor=1.0):
        """Selectivity, flow worth of all N2 held (cm3/min and sccm) and desorption factor of the nine mixtures."""
        Qin, T, P, y1, y2, q1 = self.ads.T
        Qin = Qin if Q is None else Q
        q2 = self.des[:, 4] * table_factor
        if row:
            q2 = equilibrium(y1, y2, T, P, self.co2, self.n2[row])[1]
        alpha = q1 / q2 * (y2 / y1 if fractions else 1.0)
        ccm = Qin * y2 / alpha
        u = gas_unit(self.des[:, 0], self.des[:, 1])
        factor = 1 + u * y2 * (1 + V_DEAD / V_VOID) / q2
        return alpha, ccm, ccm * P / STD_P * STD_T / (T + 273.15), factor

    def fill_time(self):
        """Bed volumes fed until the CO2 fed equals the CO2 held, nine mixtures."""
        _, T, P, y1, _, q1 = self.ads.T
        return q1 / (y1 * gas_unit(T, P)) + 1

    # -- the helium balance --

    def balance(self, i, I, pores, voids=1.0, base=None, source="UES", P0=None, storage=True):
        """N2 loading of run ``i`` from the ratio integral ``I``, N2 in the pores included, and the kappa used.

        ``pores`` and ``voids``: helium stored in the pores and between the particles, over the voids of Table 3.
        ``base``: the N2 between the particles that is subtracted, in the same unit (default ``voids``). kappa comes
        from the column without gas in the pores, at the adsorbed part of the loading.
        """
        y2, u, base = self.y2[i], self.u[i], voids if base is None else base
        q_nodes, k_nodes, _ = self.storage(source, P0)
        q, k = self.equilibrium(i, "UES"), 0.0
        for _ in range(60):
            k = float(np.interp(q - u * pores * y2, q_nodes[i], k_nodes[i])) if storage else 0.0
            q = u * (I - base * y2 - (voids + pores) * k * y2**2 / self.y_he0[i])
        return q, k

    def loading(self, i, series, reading=Reading("as planned"), P0=None, cfg=Config(), source=None):
        """N2 loading of run ``i`` from one curve of Fig. 7, with the bracket and the constant-flow value."""
        r, y1, y2, u = reading, self.y1[i], self.y2[i], self.u[i]
        tn, yn = self.curve(i, series, "yN2", cfg.time_factor)
        t1, yc = self.curve(i, series, "yCO2", cfg.time_factor)
        end = self.end_offset(i) if (r.offset or r.tail) else 0.0
        yn = (yn - (end if r.offset else 0.0)) * r.y_factor
        yn = yn + r.mid * 4 * yn * (1 - yn / y2)
        I, area = ratio_integral((t1, yc), (tn, yn), lag=r.lag - cfg.late)
        I, area = I * r.stretch[i] * cfg.sweep, area * r.stretch[i] * cfg.sweep
        if r.tail:
            I, area = I + 475 * end / (1 - end - yc[np.argmax(t1)]), area + 475 * end
        voids = r.voids if cfg.baseline else 0.0
        pores = r.pores * cfg.pores
        flat = u * (area - voids * y2)
        if cfg.flow_out == "constant":
            I = area
        source = source or r.source
        q, k = self.balance(i, I, pores, r.voids, voids, source, P0, cfg.storage and cfg.flow_out == "helium")
        if cfg.flow_out == "column":
            h = self.storage(source, P0)[2]
            t = np.linspace(0, 25, 5001)
            o = np.argsort(tn, kind="stable")
            q = flat = u * (np.trapezoid(np.interp(t, tn[o], yn[o]) * np.interp(t, h["tbar"], h["F"][:, 3 * i + 1]), t)
                            - y2)
        most = (y1 + y2) / self.y_he0[i] * y2
        store = r.voids + pores
        return {"q": q, "low": u * (I - r.voids * y2 - store * most), "high": u * (I - r.voids * y2), "flat": flat,
                "I": I, "area": area, "kappa": k, "stored": u * store * k * y2**2 / self.y_he0[i]}

    def flow_margin(self, cfg=Config()):
        """Factor on the sweep flow at which each run, read as planned, reaches the (lower, upper) end of its interval."""
        r = self.measured(cfg=cfg)
        store = (1 + PORE_RATIO * cfg.pores) * self.y2**2 / self.y_he0
        out = []
        for end in (self.table - self.ci[5:], self.table + self.ci[5:]):
            k = [np.interp(end[i] - self.u[i] * PORE_RATIO * cfg.pores * self.y2[i], *(x[i] for x in self.storage()[:2]))
                 for i in range(4)]
            out.append((end / self.u + self.y2 + store * np.array(k)) / r["I"])
        return np.array(out)

    def pore_test(self, cfg=Config(), runs=(0, 3)):
        """The balance on beds of known loading with gas in the pores (column, UES): value over truth.

        The truth is the loading of Eq. 15, the adsorbed N2 and the N2 in the pores. Returns two rows: with the pores in
        the balance (times ``cfg.pores``) and without them.
        """
        _, h = self.solve([self.case(i, pore_ratio=PORE_RATIO) for i in runs], steps=250)
        out = []
        for j, i in enumerate(runs):
            true = h["q0"][j] + self.u[i] * PORE_RATIO * self.y2[i]
            out.append([self.balance(i, h["I"][j] * cfg.sweep, p)[0] / true for p in (PORE_RATIO * cfg.pores, 0.0)])
        return np.array(out).T

    def measured(self, reading=Reading("as planned"), cfg=Config()):
        """The four measured curves under one reading."""
        rows = [self.loading(i, "experiment", reading, cfg=cfg) for i in range(4)]
        return {k: np.array([r[k] for r in rows]) for k in rows[0]}

    def control(self, row, P0=None, cfg=Config()):
        """Helium balance on the drawn line of an isotherm row over the loading of that row (no gas in the pores)."""
        return np.array([self.loading(i, row, NO_PORES, P0=P0, cfg=cfg, source=row)["q"] / self.equilibrium(i, row, P0)
                         for i in range(4)])

    def line_rms(self, row, P0=None, constant_flow=False):
        """Distance of the column to the drawn N2 line, rms over 0.3 to 25 bed volumes, over the feed."""
        t = np.linspace(0.3, 25, 495)
        if constant_flow:
            _, h = self.solve([self.case(i, row, P0=P0, constant_flow=True) for i in range(4)], steps=125)
            pick = range(4)
        else:
            h, pick = self.storage(row, P0)[2], [3 * i + 1 for i in range(4)]
        out = []
        for i, j in enumerate(pick):
            a, b = self.curve(i, row, "yN2")
            o = np.argsort(a, kind="stable")
            out.append(np.sqrt(np.mean((np.interp(t, h["tbar"], h["y2"][:, j]) - np.interp(t, a[o], b[o])) ** 2))
                       / self.y2[i])
        return np.array(out)

    # -- the three N2/He curves of Fig. 4a --

    def single_gas(self, series="experiment", scaled=True, cfg=Config(), row="EES", steps=250, h_factor=1.0, mid=0.0):
        """Helium balance on the adsorption of N2 from N2/He into a helium bed.

        q = u [y_in t_end - (1 - y_in) int y/(1 - y) dt - (1 + beta) s - y_in], t_end = 50. The column gives s (helium
        leaving the voids) and the factor for the bed that is still warm at t_end. beta: gas in the pores over gas in
        the voids for the measured curves, 0 for the drawn lines. mid: as in ``Reading``, the part of the feed by which
        y_N2 was recorded too low halfway up the curve.
        """
        pores = PORE_RATIO * cfg.pores if series == "experiment" else 0.0
        cases = [Case(row, T, P, 0.0, y, Q=Q, mode="ads", h_factor=h_factor) for Q, T, P, y, _ in self.single]
        _, h = self.solve(cases, steps=steps, tbar_end=50.0)
        y_in = self.single[:, 3]
        s = (1 + pores) * (h["n2_out"] - (1 - y_in) * h["I"])
        cold = np.array([self.single_equilibrium(k, row) for k in range(3)]) / h["left"] if cfg.warm else np.ones(3)
        t, out = np.linspace(0, 50, 20001), {}
        rows = []
        for k, y0 in enumerate(y_in):
            a, b = self.fig4a[y0, series]
            o = np.argsort(a, kind="stable")
            y = np.interp(t, a[o] * cfg.time_factor, b[o])
            if scaled:
                y = y - y[t < 6].mean()
                y = y * y0 / y[t > 35].mean()
            y = y + mid * 4 * y * (1 - y / y0)
            u = gas_unit(self.single[k, 1], self.single[k, 2])
            base = y0 if cfg.baseline else 0.0
            A = y0 * 50 - (1 - y0) * np.trapezoid(y / (1 - y), t)
            flat = u * (np.trapezoid(y0 - y, t) - base)
            q = flat if cfg.flow_out == "constant" else u * (A - s[k] - base)
            rows.append((q, flat, A, u))
        q, flat, A, u = np.array(rows).T
        tab = self.single[:, 4]
        iso = np.array([self.single_equilibrium(k, row) for k in range(3)])
        out.update(q=q, warm=q * cold, flat=flat, s=s, cold=cold, table=tab, row=iso,
                   lag_table=(q * cold - tab) / (cold * u * y_in) * 50 / self.single[:, 0],
                   lag_row_pores=(q * cold - iso - u * pores * y_in) / (cold * u * y_in) * 50 / self.single[:, 0],
                   lag_row=(q * cold - iso) / (cold * u * y_in) * 50 / self.single[:, 0],
                   factor_table=(tab / (cold * u) + s + y_in) / A, factor_row=(iso / (cold * u) + s + y_in) / A)
        return out

    def signal_error(self, cfg=Config()):
        """Error of y_N2 halfway up the curve, over the feed, that a composition signal would need.

        Returns two arrays: the error that brings each of the three curves of N2 alone down to its printed loading, and
        the error at which desorption runs 1 and 2, read as planned, reach the upper end of their intervals. The error
        has the shape 4 y (1 - y), so it is zero at both ends of the curve. It is sought between 0 and 0.6; without a root there the nearer end is returned.
        """
        def root(f):
            a, b = f(0.0), f(0.6)
            if a * b < 0:
                return brentq(f, 0.0, 0.6, xtol=1e-7)
            return 0.0 if abs(a) < abs(b) else 0.6

        def excess(e, k):
            o = self.single_gas(cfg=cfg, mid=e)
            return o["warm"][k] - o["table"][k] * cfg.table_factor

        def over(e, i):
            q = self.loading(i, "experiment", Reading("signal", mid=e), cfg=cfg)["q"]
            return q - self.table[i] * cfg.table_factor - self.ci[5 + i]

        return (np.array([root(lambda e, k=k: excess(e, k)) for k in range(3)]),
                np.array([root(lambda e, i=i: over(e, i)) for i in (0, 1)]))

    def static_n2(self, k, method="volumetric"):
        """Static N2 loading (mol/kg, adsorbed phase only) of the authors' data at the conditions of N2/He run ``k``.

        The N2 pressure of the run is p = P y. Volumetric rows: ln q is interpolated in p at 0 and at 25 C (linear
        in p between printed rows) and then taken linear in 1/T between the two temperatures. The table has
        no gravimetric rows at 0 C: the gravimetric loading at 25 C and p is multiplied by the ratio of the volumetric loading at the run temperature
        to the volumetric loading at 25 C. No extrapolation: a pressure or a temperature outside the printed rows
        raises ``ValueError``. The N2 in the pores of the particles, which the loading of this page also counts, is
        not included; ``pore_n2`` gives it.
        """
        _, T, P, y, _ = self.single[k]
        p = P * y
        if not 0.0 <= T <= 25.0:
            raise ValueError(f"temperature {T} C outside the printed isotherms, 0 to 25 C")
        w = (1 / (T + 273.15) - 1 / 298.15) / (1 / 273.15 - 1 / 298.15)
        v0, v25 = (_static_at(self.static, T_, "volumetric", p) for T_ in (0.0, 25.0))
        warm = v25 * (v0 / v25) ** w
        if method == "volumetric":
            return warm
        if method == "gravimetric":
            return _static_at(self.static, 25.0, "gravimetric", p) * warm / v25
        raise ValueError(f"method {method!r}: volumetric or gravimetric")

    def pore_n2(self, k):
        """N2 (mol/kg) in the pores of the particles of N2/He run ``k``, which the loading of this page counts."""
        Q, T, P, y, _ = self.single[k]
        return gas_unit(T, P) * PORE_RATIO * y

    def single_equilibrium(self, k, row="EES"):
        """N2 loading of an isotherm row without CO2 at the conditions of N2/He run ``k``."""
        _, T, P, y, _ = self.single[k]
        return equilibrium(0.0, y, T, P, self.co2, self.n2[row])[1]

    # -- the column fitted to the measured curves --

    def fit_curves(self, runs, h_quantity, **kw):
        """Outlet histories of the column at the scan of N2 constants: loadings (Eq. 15 basis) and a spline per run."""
        solved = runs if kw.get("h_factor", 1.0) != 1 else range(4)  # one solve serves all fits at the printed values
        _, h = self.solve([self.case(i, scale=s, **kw) for i in solved for s in FIT_SCALES], steps=125)
        m, out = len(FIT_SCALES), []
        for i in runs:
            a = list(solved).index(i)
            part = slice(a * m, (a + 1) * m)
            q = h["q0"][part] + self.u[i] * kw.get("pore_ratio", 0.0) * self.y2[i]
            out.append((q, CubicSpline(q, h[h_quantity][:, part], axis=1)))
        return h["tbar"], out

    def fit(self, quantity, P0=None, h_factor=1.0, runs=(0, 1, 2, 3), time_factor=1.0, pore_ratio=PORE_RATIO):
        """N2 loading at which the column comes nearest to a measured curve of Fig. 7.

        Both N2 constants of the UES row get one factor. Least squares over the points between 0.5 and 25 bed
        volumes; temperatures count from their own start. The loading is the adsorbed N2 and the N2 in the pores.
        ``nan``: the best value lies at an end of the scan.
        """
        key = {"yN2": "y2", "yCO2": "y1", "T": "T8"}[quantity]
        tbar, curves = self.fit_curves(runs, key, P0=P0, h_factor=h_factor, pore_ratio=pore_ratio)
        out = []
        for i, (q, spline) in zip(runs, curves):
            t, y = self.curve(i, "experiment", quantity, time_factor)
            zero = y[np.argsort(t)[:4]].mean() - self.runs[i][0] if quantity == "T" else 0.0
            on = (t > 0.5) & (t < 25)
            rms = lambda x: float(np.sqrt(np.mean((np.interp(t[on], tbar, spline(x)) - y[on] + zero) ** 2)))  # noqa: E731,B023
            grid = np.linspace(q[0], q[-1], 201)
            turn = np.diff(np.sign(np.diff([rms(x) for x in grid])))
            j = np.flatnonzero(turn)
            if len(j) != 1:
                out.append((np.nan, np.nan))
                continue
            best = minimize_scalar(rms, bounds=(grid[j[0]], grid[j[0] + 2]), method="bounded",
                                   options={"xatol": 1e-9})
            out.append((best.x, best.fun))
        return np.array(out).T

    def fit_delay(self, Dm=TABLE3["Dm"], late=0.0):
        """Loading and delay (bed volumes) that bring the column nearest to the measured y_N2, four runs."""
        tbar, curves = self.fit_curves(range(4), "y2", Dm=Dm, pore_ratio=PORE_RATIO)
        out = []
        for i, (q, spline) in enumerate(curves):
            t, y = self.curve(i, "experiment", "yN2")
            on = (t > 0.5) & (t < 25)
            t, y, mid = t[on] + late, y[on], np.interp(0.5, (0, 1), (q[0], q[-1]))
            miss = lambda p: float(np.mean((np.interp(t - p[1], tbar, spline(p[0] * mid)) - y) ** 2)) / self.y2[i]**2  # noqa: E731,B023
            best = min((minimize(miss, (0.6, x), method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-14, maxiter=800))
                        for x in (0.0, 0.4)), key=lambda b: b.fun)
            if not (best.success and q[0] < best.x[0] * mid < q[-1]):
                raise RuntimeError(f"fit of loading and delay failed for run {i + 1}")
            out.append((best.x[0] * mid, best.x[1]))
        return np.array(out).T

    # -- numerics --

    def ladder(self, cfg=Config(), steps=(250, 500, 1000)):
        """Column area (int y2 dt / y20) and kappa of the desorption runs on a ladder of time steps."""
        cases = [self.case(i, Dm=cfg.Dm) for i in range(cfg.ladder_runs)]
        y2 = self.y2[:cfg.ladder_runs]

        def one(s):
            col, h = self.solve(cases, steps=s, euler=cfg.euler)
            return np.array([h["area"] / y2, col.kappa(h)])

        return np.array([one(s) for s in steps])

    def tolerance_effect(self, tol=1e-8):
        """Change of kappa (250 steps) between Newton tolerances ``tol`` and 1e-11."""
        cases = [self.case(i) for i in range(4)]
        a, b = (self.solve(cases, steps=250, tol=x) for x in (tol, 1e-11))
        return float(np.abs(a[0].kappa(a[1]) - b[0].kappa(b[1])).max())

    def grid(self, cells=(15, 30, 60)):
        """The same two numbers on a ladder of cells, 250 steps."""
        out = []
        for n in cells:
            col, h = self.solve([self.case(i) for i in range(4)], n=n, steps=250)
            out.append([h["area"] / self.y2, col.kappa(h)])
        return np.array(out)

    def closure(self, last_face=True):
        """N2 lost by the bed minus N2 out through the last face, over the N2 at the start: zero by construction."""
        _, h = self.solve([self.case(i) for i in range(4)])
        return np.abs(h["content"] - h["content0"] + (h["n2_out"] if last_face else 0.0)) / h["content0"]

    def jacobian(self, factor=1.0):
        """Largest relative mismatch between the Jacobian of a step and central differences.

        The test state keeps every first cell away from the inlet value, where the limiter has a kink.
        """
        col = Column([self.case(0), self.case(3)], self.co2, self.n2, n=10)
        v, old = col.start()
        x = np.linspace(0, 1, 10)
        v = v * np.stack([1 - 0.3 * x, 0.2 + 0.7 * x, 0.997 - 0.01 * x, 1 + 0.4 * x], -1)

        def fun(w):
            res, jac = col.residual(w, old, np.full((2, 1), 5.0))
            return res, jac * factor

        return checks.check_jacobian(fun, v)["max_rel_error"]

    def temperature_rms(self, Cpg):
        """Distance (C) of the column to the drawn UES temperature line of run 1, bed started at 1.0 bar."""
        _, h = self.solve([self.case(0, P0=1.0, Cpg=Cpg)], steps=250)
        t = np.linspace(0.3, 25, 495)
        a, b = self.curve(0, "UES", "T")
        return float(np.sqrt(np.mean((np.interp(t, h["tbar"], h["T8"][:, 0]) - np.interp(t, a, b)) ** 2)))

    # -- the shape of the four loadings --

    def shapes(self, q, langmuir=2.0):
        """Largest misfit after one free factor on the four loadings ``q``, per isotherm row and two plain forms."""
        p2 = self.y2 * np.array([r[1] for r in self.runs])
        forms = {row: np.array([self.equilibrium(i, row) for i in range(4)]) for row in ROWS}
        forms["y2/(1 + K y1)"] = self.y2 / (1 + langmuir * self.y1)
        forms["p_N2"] = p2

        def misfit(m):
            e = np.log(q / m)
            return float(np.exp((e.max() - e.min()) / 2) - 1)

        return {k: misfit(m) for k, m in forms.items()}

    def spread(self, q, which="helium", row="UES"):
        """Largest over smallest ratio of an isotherm row to the loadings ``q`` of a set of runs."""
        part = {"helium": slice(5, 9), "none": slice(0, 5), "all": slice(0, 9)}[which]
        rows = self.des[part]
        ues = np.array([equilibrium(r[2], r[3], r[0], r[1], self.co2, self.n2[row])[1] for r in rows])
        e = ues / q
        return float(e.max() / e.min())


RANGE = ("as planned", "recorded 0.19 bed volumes late", "recorded 0.29 bed volumes late", "times 13 % shorter")
LINES = ("UES", "EES")


def readings(lab, lags=(0.1, 0.19, 0.29, 0.3, 0.4), factor=0.87):
    """The readings of the measured curves that the page prints."""
    same = lambda f: (f,) * 4  # noqa: E731
    # cm3/min at T and P of the run over 50, if the 50 cm3/min are counted at 21 C and 1 atm
    flow = tuple(STD_P / r[1] * (r[0] + 273.15) / V_FLOW_T for r in lab.runs)
    space = lab.spacing[0] / lab.spacing[1]
    return [
        Reading("as planned"),
        Reading("recorded 0.1 bed volumes late", lag=lags[0]),
        Reading("recorded 0.19 bed volumes late", lag=lags[1]),
        Reading("recorded 0.29 bed volumes late", lag=lags[2]),
        Reading("recorded 0.3 bed volumes late", lag=lags[3]),
        Reading("recorded 0.40 bed volumes late", lag=lags[4]),
        Reading("times 13 % shorter", stretch=same(factor)),
        Reading("sweep flow 4 % higher", stretch=same(1.04)),
        Reading("sweep flow 4 % lower", stretch=same(0.96)),
        Reading("50 cm3/min counted at 21 C, 1 atm", stretch=flow),
        Reading("run 2 on the time spacing of the others", stretch=(1.0, space, 1.0, 1.0)),
        Reading("the others on the time spacing of run 2", stretch=(1 / space, 1.0, 1 / space, 1 / space)),
        Reading("end value of y_N2 subtracted", offset=True),
        Reading("end value of y_N2 real up to 500 bed volumes", tail=True),
        Reading("y_N2 3 % higher", y_factor=1.03),
        Reading("y_N2 3 % lower", y_factor=0.97),
        Reading("y_N2 5 % of the feed too low at half scale", mid=0.05),
        NO_PORES,
        Reading("helium also in the internal pore volume of p. 118", pores=PORE_RATIO_INTERNAL),
        Reading("0.6 mL outside the bed counted", voids=1 + V_DEAD / V_VOID),
        Reading("void fraction 0.44", voids=1.1),
        Reading("void fraction 0.48", voids=1.2),
        Reading("storage term from EES", source="EES"),
        Reading("storage term from SSL-PP", source="SSL-PP"),
        Reading("storage term from SSL-PN", source="SSL-PN"),
        Reading("storage term from an isothermal bed", source="isothermal"),
        Reading("storage term with D_m = 7e-5 m2/s", source="helium pairs"),
    ]



NEW_CASE = Case("EES", 35.0, 1.2, 0.15, 0.15, Q=80.0, pore_ratio=PORE_RATIO)  # CHOSEN: warmer, denser, more helium, faster sweep


def some_reading(lab, label):
    """The reading of the table with this label."""
    return next(r for r in readings(lab) if r.label == label)


def study_worth(lab, cfg):
    """Flow that the N2 held is worth, and what both routes weigh it against."""
    alpha, _, sccm, factor = lab.flow_worth(cfg.n2_row, cfg.fractions, table_factor=cfg.table_factor)
    d = dict(w_max=sccm.max(), w_max_printed=sccm.max(), w_min=sccm.min(), alpha_min=alpha.min(), alpha_max=alpha.max(),
             des_min=factor.min(), des_max=factor.max(), alpha_over_des=alpha.min() / factor.max())
    for row, tag in (("UES", "ues"), ("EES", "ees"), ("SSL-PN", "pn")):
        a, _, w, f = lab.flow_worth(row, cfg.fractions)
        d[f"w_max_{tag}"], d[f"alpha_over_des_{tag}"] = w.max() * cfg.table_factor, a.min() / f.max()
    Q = lab.ads[:, 0].copy()
    Q[2:5] = 350.0
    d["w_max_350"] = lab.flow_worth(Q=Q, table_factor=cfg.table_factor)[2].max()
    d["fill_ratio_15"] = 2000 / lab.fill_time()[2] * cfg.time_factor
    d["bearable_min"] = bearable_flow_error(0.1, alpha.max())
    d["bearable_max"] = bearable_flow_error(0.1, alpha.min())
    return d


def study_balance(lab, cfg, check):
    """The four measured curves of Fig. 7 under every reading."""
    tab, ci, d = lab.table * cfg.table_factor, lab.ci[5:], {}
    res = {r.label: lab.measured(replace(r, source=cfg.storage_row) if r.source == "UES" else r, cfg)
           for r in readings(lab)}
    base, some = res["as planned"], np.array([res[k]["q"] for k in RANGE])
    lo, hi = some.min(0), some.max(0)
    for i in range(4):
        d[f"q_{i + 1}"], d[f"q_low_{i + 1}"], d[f"q_high_{i + 1}"] = base["q"][i], lo[i], hi[i]
        d[f"ratio_low_{i + 1}"], d[f"ratio_high_{i + 1}"] = lo[i] / tab[i], hi[i] / tab[i]
        d[f"flat_{i + 1}"] = base["flat"][i]
    ref = np.array([check[f"q_he_{i}"] for i in (1, 2, 3, 4)])  # check values: no gas in the pores
    d["q_check_gap"] = np.abs(res[NO_PORES.label]["q"] / ref - 1).max()
    d["pore_ratio"], d["pore_ratio_internal"] = PORE_RATIO * cfg.pores, PORE_RATIO_INTERNAL * cfg.pores
    test = lab.pore_test(cfg)
    d["pore_test"] = np.abs(test[0] - 1).max()
    d["pore_without_1"], d["pore_without_4"] = test[1] - 1
    more = res["helium also in the internal pore volume of p. 118"]
    late = lab.measured(replace(some_reading(lab, RANGE[2]), pores=PORE_RATIO_INTERNAL), cfg)["q"]
    fast = lab.measured(replace(some_reading(lab, RANGE[3]), pores=PORE_RATIO_INTERNAL), cfg)["q"]
    for i, (q, x) in enumerate(zip(more["q"], np.minimum(late, fast))):
        d[f"internal_{i + 1}"], d[f"internal_low_{i + 1}"] = q / tab[i], x / tab[i]
    margin = lab.flow_margin(cfg)
    d["flow_margin_2"] = margin[1][1] - 1
    d["flow_margin_other"] = min((margin[1][[0, 2, 3]] - 1).min(), (1 - margin[0]).min())
    d["flow4_min"], d["flow4_max"] = (lambda x: (x.min(), x.max()))(res["sweep flow 4 % higher"]["q"] / base["q"] - 1)
    x = res["y_N2 5 % of the feed too low at half scale"]["q"] / base["q"] - 1
    d["mid_min"], d["mid_max"] = x.min(), x.max()
    d["signal_out_1"], d["signal_out_2"] = lab.signal_error(cfg)[1]
    voids = 1 + V_DEAD / V_VOID
    dead = np.array([lab.measured(replace(some_reading(lab, k), voids=voids, source=cfg.storage_row), cfg)["q"] for k in RANGE])
    d["dead_min"], d["dead_max"] = (1 - dead / some).min(), (1 - dead / some).max()
    fill = lab.measured(Reading("filled at the breakthrough pressures", source="filled"), cfg)["q"] / base["q"] - 1
    d["fill_min"], d["fill_max"] = fill.min(), fill.max()
    for i in (0, 1):
        d[f"ues_{i + 1}"] = lab.equilibrium(i, cfg.spread_row)
    d["zero_error"] = 0.0005 * 475 * lab.u.max()  # mol/kg: an error of 0.0005 in the zero of y_N2 from 25 to 500
    margin = 1 - np.abs(some - tab) / ci
    d["inside_range"], d["inside_margin"] = int((margin > 0).sum()), np.abs(margin).min()
    every = np.array([1 - np.abs(r["q"] - tab) / ci for r in res.values()])
    # a loading within 1 % of an end (of the half width, of the printed loading) is on the edge and in no count
    edge = np.abs(every) < 0.01
    d["readings"], d["readings_all_inside"] = len(res), int(((every > 0) & ~edge).all(1).sum())
    d["inside_readings_margin"] = np.abs(every[~edge]).min()
    away = np.array([np.maximum(r["low"] - tab, tab - r["high"]) / tab for r in res.values()])
    edge = np.abs(away) < 0.01
    d["outside_margin"], away[edge] = np.abs(away[~edge]).min(), np.nan
    d["outside_bracket"] = int((away[:, [1, 3]] > 0).sum())
    d["run1_in_bracket"], d["run3_in_bracket"] = (int((away[:, i] < 0).sum()) for i in (0, 2))
    d["spread"], d["spread_range"] = lab.spread(base["q"]), max(lab.spread(q) for q in some)
    d["spread_adsorbed"] = lab.spread(base["q"] - lab.u * PORE_RATIO * cfg.pores * lab.y2)
    part = {"helium": slice(5, 9), "none": slice(0, 5), "all": slice(0, 9)}
    for which in part:
        d[f"spread_printed_{which}"] = lab.spread(lab.des[part[which], 4], which, cfg.spread_row)
    d["spread_printed"] = d[f"spread_printed_{cfg.printed_runs}"]
    loss = 1 - base["flat"] / base["q"]
    d["loss_min"], d["loss_max"] = loss.min(), loss.max()
    late = [1 - res[k]["flat"] / res[k]["q"] for k in RANGE]
    d["loss_range_max"] = max(x.max() for x in late)
    for tag, k in (("lag01", "recorded 0.1 bed volumes late"), ("lag03", "recorded 0.3 bed volumes late")):
        cost = 1 - res[k]["q"] / base["q"]
        d[f"{tag}_cost_min"], d[f"{tag}_cost_max"] = cost.min(), cost.max()
    end = np.array([lab.end_offset(i, cfg.end_from) for i in range(4)])
    d["end_min"], d["end_max"] = end.min(), end.max()
    tail = res["end value of y_N2 real up to 500 bed volumes"]["q"] / base["q"] - 1
    d["tail_add_min"], d["tail_add_max"] = tail.min(), tail.max()
    share = base["stored"] / base["q"]
    d["share_min"], d["share_max"] = share.min(), share.max()
    half = (base["high"] - base["low"]) / 2 / base["q"]
    d["half_min"], d["half_max"] = half.min(), half.max()
    d["w_corrected"] = lab.flow_worth(table_factor=cfg.table_factor)[2].max() * (hi / tab).max()
    bar = np.array([r[1] * r[3] for r in lab.runs])
    d["per_bar_first"], d["per_bar_last"] = base["q"][0] / bar[0], base["q"][3] / bar[3]
    d["per_bar_table_first"], d["per_bar_table_last"] = tab[0] / bar[0], tab[3] / bar[3]
    for k, v in lab.shapes(base["q"], cfg.langmuir).items():
        d["shape_" + {"y2/(1 + K y1)": "plain", "p_N2": "proportional"}.get(k, k.lower().replace("-", "_"))] = v
    return d


def study_delay(lab, cfg):
    """The desorption curves with the delay of the N2 curves taken as a volume of gas, and fitted as an unknown."""
    o, d, left = lab.single_gas(cfg=cfg), {}, []
    for k in ("table", "row"):
        d[f"volume_lag_{k}"] = o[f"lag_{k}"].mean() * lab.single[0, 0] / 50
        left.append(lab.measured(Reading("late by a fixed volume", lag=d[f"volume_lag_{k}"]), cfg)["q"])
    d["volume_left_max"] = np.max(left)
    d["volume_left_1"], d["volume_left_2"], d["volume_left_3"], d["volume_left_4"] = np.max(left, axis=0)
    for tag, Dm in (("", TABLE3["Dm"]), ("_he", DM_HELIUM)):
        q, x = lab.fit_delay(Dm, cfg.late)
        d[f"fit_delay{tag}_min"], d[f"fit_delay{tag}_max"] = x.min(), x.max()
        for i in range(4):
            d[f"fit_delay{tag}_q{i + 1}"] = q[i]
    return d


def study_control(lab, cfg):
    """Helium balance on the lines the paper draws from known isotherms."""
    d = {}
    for tag, rows in (("control", LINES), ("control_pn", ("SSL-PN",)), ("control_pp", ("SSL-PP",))):
        c = np.array([lab.control(r, P0, cfg) for r in rows for P0 in (None, 1.0)])
        d[f"{tag}_min"], d[f"{tag}_max"] = c.min(), c.max()
    return d


def study_lines(lab, cfg):
    """The column against the drawn N2 lines."""
    k = cfg.column_constant_flow
    one, printed = (np.array([lab.line_rms(r, P0, k) for r in LINES]) for P0 in (1.0, None))
    pn = np.array([lab.line_rms("SSL-PN", P0, k) for P0 in (1.0, None)])
    h = lab.storage()[2]
    if k:
        h = lab.solve([lab.case(i, constant_flow=True) for i in range(4)], steps=125)[1]
    at = slice(None) if k else [1, 4, 7, 10]  # the row's own constants
    late = h["y2"][np.searchsorted(h["tbar"], 15.0 - 1e-9), at].max()
    return dict(moved=h["moved"][at].max(), he_max=h["he_max"][at].max(), late_y2=late, rms_max=one.max(), rms_min=one.min(), rms_printed_max=printed.max(), rms_printed_min=printed.min(),
                rms_pn_min=pn.min())


def static_ratios(lab, o):
    """Range over the three N2/He runs of the balance and of the plain flow assumption over the static loading plus the N2 in the pores."""
    d = {}
    for tag, m in (("v", "volumetric"), ("g", "gravimetric")):
        ref = np.array([lab.static_n2(k, m) + lab.pore_n2(k) for k in range(3)])
        for name, x in (("static", o["warm"]), ("static_flat", o["flat"])):
            d[f"{name}_{tag}_min"], d[f"{name}_{tag}_max"] = (x / ref).min(), (x / ref).max()
    return d


def study_single(lab, cfg):
    """Helium balance on the three N2/He curves of Fig. 4a."""
    o, raw, line = (lab.single_gas(s, k, cfg) for s, k in (("experiment", True), ("experiment", False),
                                                           ("EES", True)))
    t = o["table"] * cfg.table_factor
    d = {}
    for tag, x in (("single", o["warm"]), ("single_cold", o["q"]), ("single_flat", o["flat"]),
                   ("single_raw", raw["warm"])):
        d[f"{tag}_min"], d[f"{tag}_max"] = (x / t).min(), (x / t).max()
    d["single_excess_min"], d["single_excess_max"] = d["single_min"] - 1, d["single_max"] - 1
    if lab.static is not None:
        d.update(static_ratios(lab, o))
    d["single_cold_excess_min"], d["single_cold_excess_max"] = d["single_cold_min"] - 1, d["single_cold_max"] - 1
    need = lab.signal_error(cfg)[0]
    d["signal_zero_min"], d["signal_zero_max"] = need.min(), need.max()
    fast = lab.single_gas(cfg=cfg, h_factor=3.0)["warm"] / t - 1
    d["single_3h_min"], d["single_3h_max"] = fast.min(), fast.max()
    d["lag_seconds"] = o["lag_table"].mean() * V_VOID / (50e-6 / 60)
    d["single_line_max"] = np.abs(line["warm"] / o["row"] - 1).max()
    d["lag_table"], d["lag_row"] = o["lag_table"].mean(), o["lag_row"].mean()
    d["lag_row_pores"] = o["lag_row_pores"].mean()
    for k, x in enumerate(o["lag_table"]):
        d[f"lag_seconds_{k + 1}"] = x * V_VOID / (50e-6 / 60)
    d["factor_table"], d["factor_row"] = o["factor_table"].mean(), o["factor_row"].mean()
    return d


def study_fit(lab, cfg):
    """The column fitted to the measured curves of Fig. 7."""
    q = lab.fit("yN2", cfg.fit_P0, time_factor=cfg.time_factor)[0]
    d = {f"fit_{i + 1}": q[i] for i in range(4)}
    for i, x in enumerate(lab.fit("yN2", 1.0, time_factor=cfg.time_factor)[0]):
        d[f"fit_1bar_{i + 1}"] = x
    d["fit_gap"] = np.abs(q / lab.measured(cfg=cfg)["q"] - 1).max()
    for tag, h in (("fit_T", cfg.fit_h), ("fit_T_2h", 2 * cfg.fit_h)):
        d[f"{tag}_1"], d[f"{tag}_2"] = lab.fit("T", 1.0, h, (0, 1))[0]
    return d


def study_numerics(lab, cfg, check):
    """Time and space refinement, closure and Jacobian."""
    lad = lab.ladder(cfg)
    m = cfg.ladder_runs
    ref = np.array([[check[f"col_{k}_{i + 1}"] for i in range(m)] for k in ("area", "kappa")])
    gap = np.abs(lad[1] / ref - 1).max(1)
    ladder = dict(zip((250, 500, 1000), lad))
    seen = [[checks.observed_orders(lambda s, k=k, i=i: ladder[s][k, i], (250, 500, 1000)) for i in range(m)]
            for k in (0, 1)]
    order = np.array([[o["orders"][0] for o in row] for row in seen])
    ext = np.array([[o["extrapolated"] for o in row] for row in seen])
    a, b = lab.grid(cfg.cells)
    return dict(area_gap=gap[0], kappa_gap=gap[1], order_min=order.min(), order_max=order.max(),
                limit_gap=np.abs(ext / ref - 1).max(),
                order_floor=np.abs(lad[2] - lad[1])[1].min() / lab.tolerance_effect(cfg.loose_tol),
                grid_change=np.abs(b / a - 1).max(), closure=lab.closure(cfg.last_face).max(),
                jacobian=lab.jacobian(cfg.jac_factor))


def study_breakthrough(lab, cfg):
    """CO2 breakthrough of the three CO2/N2 runs of Fig. 5: bed volumes at half the feed, column (UES) over drawn line.

    ``front_3h``: the same with three times the heat transfer coefficients.
    """
    cases = [Case("UES", T, P, y1, y2, Q=Q, mode="ads", h_factor=cfg.ads_h * f)
             for f in (1.0, 3.0) for Q, T, P, y1, y2, _ in lab.ads[2:5]]
    _, h = lab.solve(cases, n=20, steps=375, tbar_end=1500.0)
    out = []
    for k, c in enumerate(cases):
        y = h["y1"][:, k] - c.y1 / 2
        j = np.flatnonzero(np.diff(np.sign(y)))
        if len(j) != 1:
            raise RuntimeError("the CO2 curve must cross half its feed once")
        a = j[0]
        out.append(h["tbar"][a] - y[a] * (h["tbar"][a + 1] - h["tbar"][a]) / (y[a + 1] - y[a]))
    r = np.array(out).reshape(2, 3) / lab.half
    return dict(front_1=out[0], front_2=out[1], front_3=out[2], front_ratio_min=r[0].min(), front_ratio_max=r[0].max(),
                front_3h_min=r[1].min(), front_3h_max=r[1].max(),
                **{f"peak_3h_{k + 1}": x for k, x in enumerate(h["T8"].max(0)[3:])})


def study_temperature(lab, cfg):
    """Table 3 heat capacity of the gas read per mole, against the page's value."""
    return dict(T_rms_page=lab.temperature_rms(cfg.Cpg_page), T_rms_table3=lab.temperature_rms(cfg.Cpg_table))


def new_case(lab, lag=0.0, row="EES", flow=1.0, pores=1.0):
    """The reuse function on a bed that the page has not used.

    The record is ``lag`` bed volumes late, the sweep flow given to the function is ``flow`` times the true one, and
    ``pores`` times the gas in the pores is counted. ``value`` uses the kappa of the same column.
    """
    c = replace(NEW_CASE, row=row)
    col, h = lab.solve([c], tbar_end=40.0, steps=400)
    per_bed = V_VOID / (c.Q * 1e-6 / 60)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t = h["tbar"]
        rec = [np.interp(t - lag, t, h[k][:, 0]) for k in ("y1", "y2")]
        out = helium_sweep_loading(t * per_bed, *rec, c.y1, c.y2, c.Q * flow, V_VOID, TABLE3["m_ads"], c.T_C, c.P_bar,
                                   c.pore_ratio * pores, kappa=float(col.kappa(h)[0]))
    out["true"] = float(h["q0"][0] + h["u"][0] * c.pore_ratio * c.y2)
    out["warnings"] = [str(x.message) for x in w]
    return out


def study_reuse(lab, cfg):
    """Place of the true loading in the bracket of the new case (0: lower end, 1: upper end)."""
    o, high = (new_case(lab, cfg.new_case_lag, cfg.new_row, f * cfg.sweep, cfg.pores) for f in (1.0, 1.04))
    return dict(new_true=o["true"], new_low=o["low"], new_high=o["high"],
                new_place=(o["true"] - o["low"]) / (o["high"] - o["low"]), new_flow4=high["value"] / o["true"] - 1,
                new_flow4_place=(o["true"] - high["low"]) / (high["high"] - high["low"]))


STUDIES = {"worth": study_worth, "balance": study_balance, "control": study_control, "lines": study_lines,
           "single": study_single, "delay": study_delay, "fit": study_fit, "numerics": study_numerics, "temperature": study_temperature, "breakthrough": study_breakthrough,
           "reuse": study_reuse}


def numbers(lab, check, cfg=Config(), only=tuple(STUDIES)):
    """All numbers behind the claims for one configuration, from the studies named in ``only``."""
    out = {}
    for name in only:
        args = (lab, cfg, check) if name in ("balance", "numerics") else (lab, cfg)
        out.update(STUDIES[name](*args))
    return out


def check_table(lab):
    """The page's value for every row of the check table."""
    out = {}
    alpha, ccm, _, factor = lab.flow_worth()
    for k in range(9):
        out[f"alg_alpha_{k + 1}"], out[f"alg_n2_worth_sccm_{k + 1}"] = alpha[k], ccm[k]
        out[f"alg_des_factor_{k + 1}"] = factor[k]
    lad = lab.ladder()
    m = lab.measured(NO_PORES)
    ctrl = {(row, P0): lab.control(row, P0) for row in LINES for P0 in (None, 1.0)}
    for i in range(4):
        j, (_, P, _, y2, tab) = i + 1, lab.runs[i]
        out[f"alg_gas_unit_{j}"] = lab.u[i]
        for row in ROWS:
            out[f"alg_q_n2_{row}_{j}"] = lab.equilibrium(i, row)
        out[f"dig_I_{j}"], out[f"dig_area_{j}"] = m["I"][i], m["area"][i] / y2
        out[f"dig_q_high_{j}"], out[f"dig_q_low_{j}"] = m["high"][i], m["low"][i]
        out[f"dig_q_flow_constant_{j}"] = m["flat"][i]
        out[f"col_area_{j}"], out[f"col_kappa_{j}"] = lad[1][0][i], lad[1][1][i]
        q = m["q"][i]
        out[f"q_he_{j}"], out[f"q_he_over_table_{j}"] = q, q / tab
        out[f"q_ues_over_he_{j}"] = lab.equilibrium(i) / q
        out[f"alg_table_per_bar_{j}"], out[f"q_he_per_bar_{j}"] = tab / (y2 * P), q / (y2 * P)
        for row in LINES:
            out[f"control_{row}_{j}"], out[f"control_start1bar_{row}_{j}"] = ctrl[row, None][i], ctrl[row, 1.0][i]
    return {k: float(v) for k, v in out.items()}

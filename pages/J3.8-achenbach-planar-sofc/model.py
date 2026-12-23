"""Planar solid oxide fuel cell of Achenbach (1994) for page J3.8.

Three coupled temperature fields (fuel, air, solid) and three molar fluxes in the
plane of one cell, under one uniform voltage that is fixed by the mean current
density. Fields have shape ``(n_x, n_y, 6)``: methane flux, oxidised fuel, fuel
temperature, oxygen flux, air temperature, solid temperature. ``x`` is the fuel
direction. Air runs in ``+x`` (co), ``-x`` (counter) or ``+y`` (cross).
Everything the paper does not print enters through :class:`Config`.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_bvp, solve_ivp
from scipy.interpolate import CubicSpline, PchipInterpolator, RectBivariateSpline, RegularGridInterpolator
from scipy.optimize import brentq, curve_fit, least_squares, minimize
from scipy.special import lambertw
import scipy.sparse.linalg as sla

from pymrm import (NumJac, compute_boundary_values, construct_convflux_upwind, construct_div, construct_grad,
                   continuation, newton)

R, F = 8.314462618, 96485.33212      # J/(mol K), C/mol
T0C = 273.15
FLOWS = ("cross", "co", "counter")
SPECIES = ("H2", "CH4", "H2O", "CO", "CO2")
N_FIELD, N_FLUX, N_OUT = 6, 6, 15


@dataclass(frozen=True)
class Config:
    """Every printed, read and chosen number of the cell (SI units unless noted)."""

    # printed: Table 1 (p. 340) and the reference cell (p. 337)
    n_fuel: float = 0.674 / 3600     # mol/s
    n_air: float = 10.97 / 3600      # mol/s
    x_in: tuple = (0.2626, 0.1710, 0.4934, 0.0294, 0.0436)   # H2, CH4, H2O, CO, CO2
    T_in: float = 1173.15            # K
    j_mean: float = 3000.0           # A/m2
    side: float = 0.1                # side of the square active area, m
    frame_width: float = 0.015       # m
    # printed: Eqs. 9 to 12 (pp. 335, 336)
    k_c: float = 1.49e10             # A/m2
    k_H2: float = 2.13e8
    k_CO: float = 2.98e8
    E_c: float = 160e3               # J/mol
    E_A: float = 110e3
    m: float = 0.25
    k_CH4: float = 4274.0            # mol/(m2 bar s)
    E_CH4: float = 82e3
    # read off Figs. 2 and 3(a), rounded
    R_o: float = 0.243               # ohm cm2 at 1000 degC
    E_o: float = 44.5e3              # J/mol
    R_add: float = 0.0               # ohm cm2, constant part (0 in the two-parameter law)
    f_r: float = 0.533               # area factor of Eq. 12
    # chosen by the page
    a_f: float = 600.0               # W/(m2 K) per cell area
    a_a: float = 200.0
    ld: float = 0.006                # in-plane conductivity times thickness, W/K
    x_O2: float = 0.21
    frame: bool = True
    shift_at: str = "fuel"           # temperature of the shift equilibrium: "fuel" or "solid"
    # numerics
    eps_jac: float = 1e-7            # step of NumJac on unknowns of order one
    stretch: float = 2.0


BASE = Config()
EASY = dict(R_o=0.3, E_o=0.0, R_add=0.0, f_r=1.0, ld=0.0125)     # start of the continuation


def frozen(cfg, which="all", T_C=1000.0):
    """Activation energies set to zero, rate constants at their values at ``T_C`` degC.

    ``which="ohmic"`` freezes the ohmic resistance only.
    """
    T = T_C + 273.15
    R_o = cfg.R_o * float(np.exp(cfg.E_o / R * (1 / T - 1 / 1273.15)))
    if which == "ohmic":
        return replace(cfg, R_o=R_o, E_o=0.0)
    arr = lambda E: np.exp(-E / (R * T))
    return replace(cfg, R_o=R_o, E_o=0.0, E_c=0.0, E_A=0.0, k_c=cfg.k_c * arr(cfg.E_c),
                   k_H2=cfg.k_H2 * arr(cfg.E_A), k_CO=cfg.k_CO * arr(cfg.E_A))


# --------------------------------------------------------------------------- thermodynamics
class Thermo:
    """Molar enthalpy, entropy and heat capacity from the NIST Shomate rows.

    Rows that end at or below 1000 K are not used. The coefficients F and G of each
    later row are shifted so that enthalpy and entropy are continuous.
    """

    def __init__(self, table):
        self.rows, self.steps, self.hf = {}, {}, {}
        for name, block in table.groupby("species"):
            rows = [list(map(float, r[["T_max_K", *"ABCDEFG"]]))
                    for _, r in block.sort_values("T_min_K").iterrows() if float(r.T_max_K) > 1000.0]
            for a, b in zip(rows[:-1], rows[1:]):
                dh, ds = self._h(a, a[0]) - self._h(b, a[0]), self._s(a, a[0]) - self._s(b, a[0])
                self.steps[name, a[0]] = -dh
                b[6] += dh / 1e3
                b[7] += ds
            self.rows[name] = rows
            self.hf[name] = 1e3 * float(block.H.iloc[0])

    @staticmethod
    def _h(r, T):
        t = T / 1e3
        return 1e3 * (r[1] * t + r[2] * t**2 / 2 + r[3] * t**3 / 3 + r[4] * t**4 / 4 - r[5] / t + r[6])

    @staticmethod
    def _s(r, T):
        t = T / 1e3
        return r[1] * np.log(t) + r[2] * t + r[3] * t**2 / 2 + r[4] * t**3 / 3 - r[5] / (2 * t**2) + r[7]

    @staticmethod
    def _cp(r, T):
        t = T / 1e3
        return r[1] + r[2] * t + r[3] * t**2 + r[4] * t**3 + r[5] / t**2

    def _pick(self, f, name, T):
        rows = self.rows[name]
        out = f(rows[-1], T)
        for r in rows[-2::-1]:
            out = np.where(T <= r[0], f(r, T), out)
        return out

    def h(self, name, T):
        """Molar enthalpy including formation, J/mol."""
        return self._pick(self._h, name, T)

    def s(self, name, T):
        """Standard molar entropy, J/(mol K)."""
        return self._pick(self._s, name, T)

    def cp(self, name, T):
        """Molar heat capacity, J/(mol K)."""
        return self._pick(self._cp, name, T)

    def g(self, name, T):
        """Standard molar Gibbs energy, J/mol."""
        return self.h(name, T) - T * self.s(name, T)

    def K_shift(self, T):
        """Equilibrium constant of CO + H2O = CO2 + H2 (Eq. 13)."""
        dG = self.g("CO2", T) + self.g("H2", T) - self.g("CO", T) - self.g("H2O", T)
        return np.exp(-dG / (R * T))

    def dh_shift(self, T):
        """Enthalpy of the shift reaction, J/mol."""
        return self.h("CO2", T) + self.h("H2", T) - self.h("CO", T) - self.h("H2O", T)

    def U_std(self, T):
        """Standard potential of H2 + 1/2 O2 = H2O, V (first term of Eq. 14)."""
        return -(self.g("H2O", T) - self.g("H2", T) - 0.5 * self.g("O2", T)) / (2 * F)


class ThermoMemo(Thermo):
    """Thermo for one evaluation of the pointwise laws: each property once per temperature array."""

    def __init__(self, th):
        self.rows, self.steps, self.hf, self.seen = th.rows, th.steps, th.hf, {}

    def _pick(self, f, name, T):
        key = (f, name, id(T))
        if key not in self.seen:
            self.seen[key] = (T, super()._pick(f, name, T))      # T is kept, so its id stays unique
        return self.seen[key][1]


# --------------------------------------------------------------------------- pointwise laws
def fuel_fluxes(th, cfg, c, e, T):
    """Species fluxes, mol/(s m), from methane flux, oxidised fuel and shift equilibrium at ``T``."""
    q = cfg.n_fuel / cfg.side
    xH2, xCH4, xH2O, xCO, xCO2 = cfg.x_in
    r = q * xCH4 - c
    H2, H2O = q * xH2 + 3 * r - e, q * xH2O - r + e
    CO, CO2 = q * xCO + r, q * xCO2 + 0 * c
    K = th.K_shift(T)
    a, b, d = 1 - K, CO2 + H2 + K * (CO + H2O), CO2 * H2 - K * CO * H2O
    s = -2 * d / (b + np.sqrt(b * b - 4 * a * d))
    return {"H2": H2 + s, "CH4": c, "H2O": H2O - s, "CO": CO - s, "CO2": CO2 + s}


def R_cathode(cfg, T, pO2):
    """Eq. 9, ohm m2 (pressures in bar, p0 = 1 bar)."""
    return 1 / (4 * F / (R * T) * cfg.k_c * pO2**cfg.m * np.exp(-cfg.E_c / (R * T)))


def anode_conductances(cfg, T, pH2, pCO):
    """Eqs. 10 and 11 as conductances, 1/(ohm m2)."""
    a = 2 * F / (R * T) * np.exp(-cfg.E_A / (R * T))
    return a * cfg.k_H2 * pH2**cfg.m, a * cfg.k_CO * pCO**cfg.m


def R_ohmic(cfg, T):
    """Ohmic law read off the maps, ohm m2."""
    return 1e-4 * (cfg.R_add + cfg.R_o * np.exp(cfg.E_o / R * (1 / T - 1 / 1273.15)))


def ocp(th, T, y_H2, y_H2O, pO2):
    """Open-circuit potential, Eq. 14, V."""
    return th.U_std(T) - R * T / (2 * F) * np.log(y_H2O / (y_H2 * np.sqrt(pO2)))


def local_laws(th, cfg, c, e, Tf, o, Ta, Ts, U):
    """Rates, current density, fluxes and heat flows at a point (Eqs. 9 to 20)."""
    n = fuel_fluxes(th, cfg, c, e, Tf if cfg.shift_at == "fuel" else Ts)
    tot = sum(n.values())
    nN2 = (1 - cfg.x_O2) * cfg.n_air / cfg.side
    pO2 = o / (o + nN2)
    U0 = ocp(th, Ts, n["H2"] / tot, n["H2O"] / tot, pO2)
    gH, gC = anode_conductances(cfg, Ts, n["H2"] / tot, n["CO"] / tot)
    j = (U0 - U) / (R_ohmic(cfg, Ts) + R_cathode(cfg, Ts, pO2) + 1 / (gH + gC))
    r = cfg.f_r * cfg.k_CH4 * n["CH4"] / tot * np.exp(-cfg.E_CH4 / (R * Ts))
    return {"n": n, "nN2": nN2, "U0": U0, "j": j, "r": r, "fH": gH / (gH + gC)}


def fuel_heat(th, cfg, d, Tf, Ts):
    """Heat brought to the fuel by transfer, products at Ts and educts at Tf (Eq. 19), W/m2."""
    h, s, fH = th.h, d["j"] / (2 * F), d["fH"]
    return (cfg.a_f * (Ts - Tf)
            + d["r"] * (3 * h("H2", Ts) + h("CO", Ts) - h("CH4", Tf) - h("H2O", Tf))
            + s * (fH * (h("H2O", Ts) - h("H2", Tf)) + (1 - fH) * (h("CO2", Ts) - h("CO", Tf))))


# --------------------------------------------------------------------------- finite volumes
def grid_faces(n, n_frame, stretch, frame):
    """Faces in units of the side: active part stretched towards 0, uniform cells over ``frame`` outside."""
    s = np.linspace(0, 1, n + 1)
    a = np.expm1(stretch * s) / np.expm1(stretch) if stretch else s
    if not n_frame:
        return a
    f = np.linspace(0, frame, n_frame + 1)
    return np.r_[-f[:0:-1], a, 1 + f[1:]]


@lru_cache(maxsize=16)
def pointwise_jacobian(nx, ny, eps_jac):
    """``NumJac`` of the pointwise laws: 7 inputs to 15 outputs in every cell, shared by equal grids."""
    return NumJac(shape_in=(nx, ny, N_FIELD + 1), shape_out=(nx, ny, N_OUT), eps_jac=eps_jac)


class Cell:
    """Finite-volume model of one cell in ``flow`` on ``nx`` by ``ny`` active cells.

    All constant operators are assembled once. With ``x = (u, U)`` the residual is
    ``A @ g + B @ x + b`` plus the shift-reaction heat in the fuel row, where ``g`` collects
    the pointwise fluxes and sources and is differentiated by one :class:`pymrm.NumJac`.
    """

    def __init__(self, th, cfg, flow, nx, ny, n_frame=0, stretch=None):
        self.th, self.cfg, self.flow = th, cfg, flow
        frame = cfg.frame_width / cfg.side
        self.x_f = grid_faces(nx, n_frame, cfg.stretch if stretch is None else stretch, frame)
        self.y_f = grid_faces(ny, n_frame if ny > 1 else 0, 0.0, frame)
        self.x_c, self.y_c = (0.5 * (f[1:] + f[:-1]) for f in (self.x_f, self.y_f))
        self.dx, self.dy = np.diff(self.x_f), np.diff(self.y_f)
        NX, NY = self.x_c.size, self.y_c.size
        self.shape, self.N = (NX, NY, N_FIELD), NX * NY
        self.ax, self.ay = (slice(n_frame, n_frame + nx),
                            slice(n_frame, n_frame + ny) if ny > 1 else slice(0, 1))
        self.mask = np.zeros((NX, NY))
        self.mask[self.ax, self.ay] = 1.0
        self.set_scales()
        self.build_operators()
        self.numjac = pointwise_jacobian(NX, NY, cfg.eps_jac)

    def set_scales(self):
        """Inlet values and the scales of the unknowns (fluxes by inlet values, T by 1000 K)."""
        cfg, th = self.cfg, self.th
        self.q, self.o0 = cfg.n_fuel / cfg.side, cfg.x_O2 * cfg.n_air / cfg.side
        self.E = cfg.j_mean * cfg.side                            # W/m at 1 V
        c0, T = self.q * cfg.x_in[1], np.array(cfg.T_in)
        n = fuel_fluxes(th, cfg, np.array(c0), np.array(0.0), T)     # the equilibrated inlet gas
        nN2 = (1 - cfg.x_O2) * cfg.n_air / cfg.side
        self.Hf_printed = float(sum(self.q * x * th.h(k, T) for k, x in zip(SPECIES, cfg.x_in)))
        self.Hf_in = float(sum(n[k] * th.h(k, T) for k in n))
        self.Ha_in = float(self.o0 * th.h("O2", T) + nN2 * th.h("N2", T))
        # inlet values of the six upwinded fluxes: CH4, e, H_fuel, O2, H_air, CO2
        self.inlet = np.array([cfg.x_in[1], 0.0, self.Hf_in / self.E, 1.0, self.Ha_in / self.E,
                               float(n["CO2"]) / self.q])

    def build_operators(self):
        """Upwind gas fluxes, conduction in the solid, field coupling and the current row."""
        NX, NY, _ = self.shape
        N, eye = self.N, sp.eye_array(self.N, format="csc")
        shp = (NX, NY, N_FLUX)
        # gas inlet: flux = inlet value (Dirichlet); outlet: {"outflow": True}
        inlet, out = {"a": 0, "b": 1, "d": self.inlet.reshape(1, 1, -1)}, {"outflow": True}
        fuel, air = np.array([1.0, 1, 1, 0, 0, 1]), np.array([0.0, 0, 0, 1, 1, 0])
        up, up_bc = construct_convflux_upwind(shp, self.x_f, self.x_c, (inlet, out), v=fuel, axis=0)
        div_x = construct_div(shp, self.x_f, nu=0, axis=0)        # nu = 0: Cartesian
        D, d0 = div_x @ up, div_x @ up_bc
        if self.flow == "cross":
            up, up_bc = construct_convflux_upwind(shp, self.y_f, self.y_c, (inlet, out), v=air, axis=1)
            div_a = construct_div(shp, self.y_f, nu=0, axis=1)
        elif self.flow == "co":
            up, up_bc = construct_convflux_upwind(shp, self.x_f, self.x_c, (inlet, out), v=air, axis=0)
            div_a = div_x
        else:                                                     # counter-flow enters at x = side
            up, up_bc = construct_convflux_upwind(shp, self.x_f, self.x_c, (out, inlet), v=-air, axis=0)
            div_a = div_x
        D, d0 = D + div_a @ up, d0 + div_a @ up_bc

        def pick(rows, cols, entries):
            """Constant coupling of the last axis, the same in every cell."""
            M = np.zeros((rows, cols))
            for i, k, v in entries:
                M[i, k] = v
            return sp.kron(eye, sp.csc_array(M), format="csc")

        flux = pick(N_FLUX, N_OUT, [(i, i, 1.0) for i in range(N_FLUX)])
        # balances: fuel and air rows are divergences; the solid row is minus both enthalpy rows
        mix = pick(N_FIELD, N_FLUX, [(0, 0, 1), (1, 1, 1), (2, 2, 1), (3, 3, 1), (4, 4, 1), (5, 2, -1), (5, 4, -1)])
        src = pick(N_FIELD, N_OUT, [(0, 6, 1), (1, 7, -1), (2, 8, -1), (3, 9, 1), (4, 10, -1), (5, 11, -1)])
        balance = mix @ D @ flux + src
        self.weights = self.mask * np.outer(self.dx, self.dy)     # active area 1 in units of side^2
        row_j = sp.csc_array(self.weights.reshape(1, -1)) @ pick(1, N_OUT, [(0, 12, 1.0)])
        self.A = sp.vstack([balance, row_j], format="csc")
        # net shift rate = div(CO2) - CO2 made at the anode; its heat leaves the gas for the solid
        co2 = pick(1, N_FLUX, [(0, 5, 1.0)])
        self.shift = co2 @ D @ flux + pick(1, N_OUT, [(0, 14, -1.0)])
        self.shift0 = (co2 @ d0.reshape(-1, 1)).toarray().ravel() if sp.issparse(d0) else co2 @ np.asarray(d0).ravel()
        self.dh_row = pick(1, N_OUT, [(0, 13, 1.0)])
        self.to_fuel = sp.vstack([pick(N_FIELD, 1, [(2, 0, 1.0)]), sp.csc_array((1, N))], format="csc")
        # conduction in the solid, dT/dn = 0 at the outer edge
        s1, wall = (NX, NY, 1), {"a": 1, "b": 0, "d": 0}
        cond = construct_div(s1, self.x_f, axis=0) @ construct_grad(s1, self.x_f, self.x_c, (wall, wall), axis=0)[0]
        if NY > 1:
            cond = cond + construct_div(s1, self.y_f, axis=1) @ construct_grad(
                s1, self.y_f, self.y_c, (wall, wall), axis=1)[0]
        lam = self.cfg.ld * 1e3 / (self.cfg.j_mean * self.cfg.side**2)
        Ts = pick(1, N_FIELD, [(0, 5, 1.0)])
        self.B = sp.block_diag([lam * (Ts.T @ cond @ Ts), sp.csc_array((1, 1))], format="csc")
        d0 = d0.toarray().ravel() if sp.issparse(d0) else np.asarray(d0).ravel()
        self.b = np.append(mix @ d0, -1.0)
        # (u, U) -> pointwise inputs (u, U in every cell)
        self.P = sp.hstack([pick(N_FIELD + 1, N_FIELD, [(i, i, 1.0) for i in range(N_FIELD)]),
                            pick(N_FIELD + 1, 1, [(N_FIELD, 0, 1.0)]) @ sp.csc_array(np.ones((N, 1)))],
                           format="csc")

    def physical(self, w):
        """Unscaled fields c, e, Tf, o, Ta, Ts, U from the scaled last axis."""
        s = (self.q, self.q, 1e3, self.o0, 1e3, 1e3, 1.0)
        return [w[..., k] * s[k] for k in range(N_FIELD + 1)]

    def pointwise(self, w):
        """Fluxes (0 to 5) and masked sources (6 to 14) in every cell, scaled."""
        cfg, th, q, E = self.cfg, ThermoMemo(self.th), self.q, self.E
        c, e, Tf, o, Ta, Ts, U = self.physical(w)
        d = local_laws(th, cfg, c, e, Tf, o, Ta, Ts, U)
        n, a, jm = d["n"], self.mask, cfg.j_mean
        s = d["j"] / (2 * F)
        out = np.empty(w.shape[:-1] + (N_OUT,))
        out[..., 0], out[..., 1], out[..., 3] = w[..., 0], w[..., 1], w[..., 3]
        out[..., 2] = sum(n[k] * th.h(k, Tf) for k in n) / E
        hO2 = th.h("O2", Ta)
        out[..., 4] = (o * hO2 + d["nN2"] * th.h("N2", Ta)) / E
        out[..., 5] = n["CO2"] / q
        out[..., 6] = a * d["r"] * cfg.side / q
        out[..., 7] = a * s * cfg.side / q
        out[..., 8] = a * fuel_heat(th, cfg, d, Tf, Ts) / jm
        out[..., 9] = a * s / 2 * cfg.side / self.o0
        out[..., 10] = a * (cfg.a_a * (Ts - Ta) - s / 2 * hO2) / jm
        out[..., 11] = a * U * d["j"] / jm
        out[..., 12] = a * d["j"] / jm
        out[..., 13] = th.dh_shift(Tf) * q / E
        out[..., 14] = a * (1 - d["fH"]) * s * cfg.side / q
        return out

    def residual(self, x):
        """Residual and Jacobian of the bordered system ``x = (u.ravel(), U)``."""
        w = (self.P @ x).reshape(self.shape[:2] + (N_FIELD + 1,))
        g, Jg = self.numjac(self.pointwise, w)
        g = g.ravel()
        rate, dh = self.shift @ g + self.shift0, self.dh_row @ g
        res = self.A @ g + self.B @ x + self.b - self.to_fuel @ (rate * dh)
        A = self.A - self.to_fuel @ (sp.diags_array(dh, format="csc") @ self.shift
                                     + sp.diags_array(rate, format="csc") @ self.dh_row)
        return res, A @ Jg @ self.P + self.B

    def guess(self):
        """Linear profiles along the streams."""
        xi, yi = np.clip(self.x_c, 0, 1)[:, None], np.clip(self.y_c, 0, 1)[None]
        s = {"co": xi, "counter": 1 - xi, "cross": yi}[self.flow] + 0 * xi * yi
        e1 = self.cfg.j_mean * self.cfg.side / (2 * F)
        T = self.cfg.T_in / 1e3
        u = np.empty(self.shape)
        u[..., 0] = self.cfg.x_in[1] * np.exp(-xi / 0.05)
        u[..., 1] = e1 / self.q * xi
        u[..., 2] = T + 0.08 * s
        u[..., 3] = 1 - e1 / 2 / self.o0 * s
        u[..., 4] = u[..., 5] = T + 0.09 * s
        return np.append(u.ravel(), 0.68)

    def interpolate_from(self, other, x):
        """Solution ``x`` of the model ``other`` on this grid (linear, clamped at the edges)."""
        u = x[:-1].reshape(other.shape)
        X = np.clip(self.x_c, other.x_c[0], other.x_c[-1])
        if other.shape[1] == 1:
            u = np.stack([np.interp(X, other.x_c, u[:, 0, k]) for k in range(N_FIELD)], axis=-1)
            return np.append(np.repeat(u[:, None], self.shape[1], axis=1).ravel(), x[-1])
        Y = np.clip(self.y_c, other.y_c[0], other.y_c[-1])
        f = RegularGridInterpolator((other.x_c, other.y_c), u)
        return np.append(f(np.stack(np.meshgrid(X, Y, indexing="ij"), axis=-1)).ravel(), x[-1])


class BorderedLU:
    """Linear solver for ``newton``: LU of the field block, the voltage by its Schur complement.

    The last row and column are dense (the mean current and the uniform voltage) and
    are kept out of the sparse factorisation.
    """

    def factorize(self, jac):
        lu = sla.splu(jac[:-1, :-1], permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.1)
        col, row, corner = jac[:-1, [-1]].toarray().ravel(), jac[[-1], :-1].toarray().ravel(), jac[-1, -1]
        z = lu.solve(col)
        self.lu, self.z, self.row, self.schur = lu, z, row, corner - row @ z
        return self

    def solve(self, rhs):
        rhs = np.asarray(rhs).ravel()
        y = self.lu.solve(rhs[:-1])
        s = (rhs[-1] - self.row @ y) / self.schur
        return np.append(y - s * self.z, s)


NEWTON = dict(tol=1e-9, maxfev=25, stagnation=True, solver=BorderedLU())


def solve_cell(th, cfg, flow, nx, ny, n_frame, start=None, stretch=None):
    """Solve one cell. ``start``: ``(cell, x)`` on another grid, ``(cell, x)`` of another
    configuration on the same grid (then followed by continuation), or None (from the easy case)."""
    cell = Cell(th, cfg, flow, nx, ny, n_frame, stretch)
    if start is not None and start[0].shape != cell.shape:
        sol = newton(cell.residual, cell.interpolate_from(*start), **NEWTON)
        if not sol.success:
            raise RuntimeError(f"{flow}: {sol.message}")
        return cell, sol.x, sol.nit
    if start is None:
        first, x0, steps = replace(cfg, **EASY), cell.guess(), (0.0, 1 / 3, 2 / 3, 1.0)
    else:
        first, x0, steps = start[0].cfg, start[1], (0.0, 1.0)
    keys = [k for k, v in vars(first).items() if v != getattr(cfg, k) and not isinstance(v, (tuple, bool, str))]
    models = {}

    def fun(x, s):
        if s not in models:
            c = replace(cfg, **{k: getattr(first, k) + s * (getattr(cfg, k) - getattr(first, k)) for k in keys})
            models[s] = cell if s == 1.0 else Cell(th, c, flow, nx, ny, n_frame, stretch)
        return models[s].residual(x)

    sol = continuation(fun, x0, steps, max_change=None, newton_kwargs=NEWTON)
    if not sol.success:
        raise RuntimeError(f"{flow}: {sol.message}")
    return cell, sol.x, sum(r.nit for r in sol.results)


# --------------------------------------------------------------------------- reading a solution
def _edges(f, x):
    """Values at 0 and 1 by the parabola through the three nearest cell centres."""
    def at(p, i):
        a, b, c = x[i]
        return (f[i[0]] * (p - b) * (p - c) / ((a - b) * (a - c)) + f[i[1]] * (p - a) * (p - c) / ((b - a) * (b - c))
                + f[i[2]] * (p - a) * (p - b) / ((c - a) * (c - b)))
    return np.concatenate([at(0.0, [0, 1, 2])[None], f, at(1.0, [-1, -2, -3])[None]])


def _largest(f, dims):
    """Maximum of ``f(x, y)`` on the unit square: scan, then a bounded search from the best node."""
    xs, ys = np.linspace(0, 1, 241), np.linspace(0, 1, 121) if dims == 2 else np.zeros(1)
    v = f(xs, ys, True)
    i, k = np.unravel_index(np.argmax(v), v.shape)
    hx, hy = xs[1], ys[1] if dims == 2 else 0.0
    box = [(max(xs[i] - hx, 0), min(xs[i] + hx, 1)), (max(ys[k] - hy, 0), min(ys[k] + hy, 1))]
    s = minimize(lambda p: -float(f(p[0], p[1], False)), (xs[i], ys[k]), bounds=box, method="L-BFGS-B")
    return max(-float(s.fun), float(v[i, k]))


class Solution:
    """Numbers of Table 2 and map values of a solved cell (temperatures in degC)."""

    def __init__(self, cell, x):
        self.cell, self.x = cell, x
        th, cfg = cell.th, cell.cfg
        self.u = x[:-1].reshape(cell.shape)
        self.U = float(x[-1])
        self.dims = 2 if cell.shape[1] > 1 else 1
        w = np.concatenate([self.u, np.full(cell.shape[:2] + (1,), self.U)], axis=-1)
        self.laws = local_laws(th, cfg, *cell.physical(w))
        self.g = cell.pointwise(w)
        self.wx, self.wy = cell.dx[cell.ax], cell.dy[cell.ay]
        self.Ts, self.j = self._solid_spline(), self._current_spline()

    def _solid_spline(self):
        """Cubic interpolant of the solid temperature, wall values from the boundary condition."""
        c, wall = self.cell, {"a": 1, "b": 0, "d": 0}
        T, xs, ys = 1e3 * self.u[..., 5] - T0C, np.r_[c.x_f[0], c.x_c, c.x_f[-1]], None
        lo, _, hi, _ = compute_boundary_values(T, c.x_f, c.x_c, (wall, wall), axis=0)
        T = np.concatenate([np.reshape(lo, (1, -1)), T, np.reshape(hi, (1, -1))])
        if self.dims == 1:
            return xs, T[:, 0]
        lo, _, hi, _ = compute_boundary_values(T, c.y_f, c.y_c, (wall, wall), axis=1)
        ys = np.r_[c.y_f[0], c.y_c, c.y_f[-1]]
        return RectBivariateSpline(xs, ys, np.concatenate([np.reshape(lo, (-1, 1)), T, np.reshape(hi, (-1, 1))], axis=1))

    def _current_spline(self):
        c = self.cell
        j = _edges(self.laws["j"][c.ax, c.ay] / 10, c.x_c[c.ax])
        xs = np.r_[0.0, c.x_c[c.ax], 1.0]
        if self.dims == 1:
            return xs, j[:, 0]
        return RectBivariateSpline(xs, np.r_[0.0, c.y_c[c.ay], 1.0], _edges(j.T, c.y_c[c.ay]).T)

    @staticmethod
    def _call(s, nu=0):
        if isinstance(s, tuple):
            f = CubicSpline(*s)
            return lambda x, y, grid: f(x, nu)[:, None] if grid else f(x, nu)
        return lambda x, y, grid: s(x, y, grid=grid)

    def temperature(self, x, y):
        """Solid temperature at points of the active area (units of the side), degC."""
        if self.dims == 1:
            return np.interp(x, *self.Ts)
        return self.Ts(x, y, grid=False)

    def gradient(self):
        """Largest gradient of the solid temperature on the active area, K/mm."""
        if self.dims == 1:
            d = self._call(self.Ts, 1)
            f = lambda x, y, grid: np.abs(d(x, y, grid))
        else:
            f = lambda x, y, grid: np.hypot(self.Ts(x, y, dx=1, grid=grid), self.Ts(x, y, dy=1, grid=grid))
        return _largest(f, self.dims) / (1e3 * self.cell.cfg.side)

    def outlets(self):
        """Mean air and fuel outlet temperature (K) and fuel composition (%).

        The outflow face of an upwinded stream carries the value of its last cell.
        """
        c, u = self.cell, self.u[self.cell.ax, self.cell.ay]
        Ta = {"co": u[-1, :, 4] @ self.wy, "counter": u[0, :, 4] @ self.wy, "cross": self.wx @ u[:, -1, 4]}[c.flow]
        out = {k: v[c.ax, c.ay][-1] @ self.wy for k, v in self.laws["n"].items()}
        tot = sum(out.values())
        return 1e3 * Ta, 1e3 * (u[-1, :, 2] @ self.wy), {k: 100 * v / tot for k, v in out.items()}

    def energy_gap(self, printed_inlet=False):
        """(enthalpy in - enthalpy out - electric power) / electric power.

        ``printed_inlet`` takes the inlet enthalpy at the printed composition instead of the
        equilibrated one that the cell uses.
        """
        c, g = self.cell, self.g[self.cell.ax, self.cell.ay]
        Ha = {"co": g[-1, :, 4] @ self.wy, "counter": g[0, :, 4] @ self.wy, "cross": self.wx @ g[:, -1, 4]}[c.flow]
        return (((c.Hf_printed if printed_inlet else c.Hf_in) + c.Ha_in) / c.E - g[-1, :, 2] @ self.wy - Ha - self.U) / self.U

    def summary(self):
        """All scalar results; every entry can be extrapolated over grids."""
        c = self.cell
        T, j = self._call(self.Ts), self._call(self.j)
        neg = lambda f: (lambda x, y, grid: -f(x, y, grid))
        Ta, Tf, comp = self.outlets()
        u = self.u[c.ax, c.ay]
        ch4 = np.array([np.interp(0.015 / c.cfg.side, c.x_c[c.ax], u[:, k, 0]) for k in range(u.shape[1])]) @ self.wy
        out = dict(U=self.U, Tsmax=_largest(T, self.dims), Tsmin=-_largest(neg(T), self.dims), Taout=Ta - T0C,
                   grad=self.gradient(), dj=_largest(j, self.dims) + _largest(neg(j), self.dims), Tfout_K=Tf,
                   Tsmean=self.wx @ (1e3 * u[..., 5]) @ self.wy - T0C, CH4_15mm=ch4 / c.cfg.x_in[1])
        out.update({f"out_{k}": v for k, v in comp.items()})
        return out


def richardson(coarse, fine):
    """First-order extrapolation ``2 fine - coarse`` of two summaries (grid ratio 2)."""
    return {k: 2 * fine[k] - coarse[k] for k in fine}


GRIDS = ((24, 12, 2), (48, 24, 4), (96, 48, 8))


class Runner:
    """Solves cells, keeps every solution of this run and starts new cases from the base case."""

    def __init__(self, th, base=BASE):
        self.th, self.base, self.store, self.solves = th, base, {}, 0

    def solution(self, cfg, flow, level=0, dims=2, stretch=None):
        """Solved cell on a level of the ladder; ``dims=1`` drops the frame and the width."""
        key = (cfg, flow, level, dims, stretch)
        if key in self.store:
            return self.store[key]
        if dims == 1:
            nx, ny, nf = 25 * 2**level, 1, 0
        else:
            nx, ny, nf = GRIDS[level] if cfg.frame else GRIDS[level][:2] + (0,)
        if level:
            c = self.solution(cfg, flow, level - 1, dims, stretch if dims == 1 else None)
            start = (c.cell, c.x)
        elif cfg == replace(self.base, frame=cfg.frame):
            start = None
        else:
            c = self.solution(replace(self.base, frame=cfg.frame), flow, 0, dims)
            start = (c.cell, c.x)
        cell, x, _ = solve_cell(self.th, cfg, flow, nx, ny, nf, start, stretch)
        self.solves += 1
        self.store[key] = Solution(cell, x)
        return self.store[key]

    def summary(self, cfg, flow, level=0, **kw):
        """Cached :meth:`Solution.summary`."""
        s = self.solution(cfg, flow, level, **kw)
        if not hasattr(s, "numbers"):
            s.numbers = s.summary()
        return s.numbers

    def limit(self, cfg, flow, fine=1, **kw):
        """Richardson value from levels ``fine - 1`` and ``fine``."""
        return richardson(self.summary(cfg, flow, fine - 1, **kw), self.summary(cfg, flow, fine, **kw))

    def isotherm_error(self, cfg, flow, points, fine=1):
        """Cell minus contour value at digitised points ``(x_cm, y_cm, degC)``, extrapolated."""
        x, y = (points[:, 0] - 1.5) / 10, (points[:, 1] - 1.5) / 10
        a, b = (self.solution(cfg, flow, k).temperature(x, y) for k in (fine - 1, fine))
        return 2 * b - a - points[:, 2]

    def calibrate_R(self, E_o, U=0.682):
        """R_o (ohm cm2) that gives the cross-flow cell the voltage ``U`` at activation energy ``E_o``."""
        f = lambda r: self.limit(replace(self.base, R_o=r, E_o=E_o), "cross")["U"] - U
        return brentq(f, 0.20, 0.30, xtol=1e-6)


# --------------------------------------------------------------------------- 1-D second routes
def bvp_cell(th, cfg, sol, tol=1e-6):
    """Co- or counter-flow without the frame by scipy ``solve_bvp``.

    The total energy balance is integrated once: ``ld dTs/dx = Hf + s Ha + 2 F U e - K`` with
    ``s = 1`` (co) or ``-1`` (counter), so the solid needs no second derivative. Gas balances are
    written for the temperatures. The unknown constants are U and K. ``sol`` gives the first guess.
    """
    q, o0, sg = cfg.n_fuel / cfg.side, cfg.x_O2 * cfg.n_air / cfg.side, 1.0 if sol.cell.flow == "co" else -1.0
    S = np.array([q, q, 1e3, o0, 1e3, 1e3])
    E = cfg.j_mean * cfg.side

    def parts(Y, p):
        c, e, Tf, o, Ta, Ts = Y * S[:, None]
        d = local_laws(th, cfg, c, e, Tf, o, Ta, Ts, p[0])
        n, s, h = d["n"], d["j"] / (2 * F), th.h
        Hf = sum(n[k] * h(k, Tf) for k in n)
        Ha = o * h("O2", Ta) + d["nN2"] * h("N2", Ta)
        dTs = (Hf + sg * Ha + 2 * F * p[0] * e - p[1] * E) / cfg.ld
        # products enter at Ts, so only their sensible heat changes the gas temperature
        w = lambda k: h(k, Ts) - h(k, Tf)
        Qf = (cfg.a_f * (Ts - Tf) + d["r"] * (3 * w("H2") + w("CO"))
              + s * (d["fH"] * w("H2O") + (1 - d["fH"]) * w("CO2")))
        dTf = Qf / sum(n[k] * th.cp(k, Tf) for k in n)
        dTa = sg * cfg.a_a * (Ts - Ta) / (o * th.cp("O2", Ta) + d["nN2"] * th.cp("N2", Ta))
        return np.array([-d["r"], s, dTf, -sg * s / 2, dTa, dTs]) * cfg.side / S[:, None], d["j"]

    def bc(a, b, p):
        air = a if sg > 0 else b
        slope = lambda y: parts(y[:, None], p)[0][5, 0] * 1e3 * cfg.ld / cfg.side / E
        return np.array([a[0] - cfg.x_in[1], a[1], a[2] - cfg.T_in / 1e3, air[3] - 1, air[4] - cfg.T_in / 1e3,
                         slope(a), slope(b), b[1] - E / (2 * F) / q])

    c = sol.cell
    x = np.linspace(0, 1, 401)
    Y = np.array([np.interp(x, c.x_c, sol.u[:, 0, k]) for k in range(N_FIELD)])
    K = (c.Hf_in + sg * (c.Ha_in if sg > 0 else sol.g[0, 0, 4] * c.E)) / E
    s = solve_bvp(lambda x, y, p: parts(y, p)[0], bc, x, Y, p=[sol.U, K], tol=tol, max_nodes=40000)
    if s.status != 0:
        raise RuntimeError(s.message)
    T = lambda x, y, grid: (1e3 * s.sol(x)[5] - T0C)[:, None] if grid else 1e3 * s.sol(x)[5] - T0C
    return dict(U=float(s.p[0]), Tsmax=_largest(T, 1), Tsmin=-_largest(lambda *a: -T(*a), 1), nodes=s.x.size)


def isothermal_voltage(th, cfg, T_C, flow):
    """Voltage of a cell at one uniform temperature, with the oxygen path of ``flow``."""
    q, o0, et = cfg.n_fuel / cfg.side, cfg.x_O2 * cfg.n_air / cfg.side, cfg.j_mean * cfg.side / (2 * F)
    T = np.array(T_C + T0C)

    def excess(U):
        def rhs(x, y):
            o = o0 - (y[1] if flow == "co" else et - y[1]) / 2
            d = local_laws(th, cfg, y[0], y[1], T, o, T, T, U)
            return [-float(d["r"]) * cfg.side, float(d["j"]) / (2 * F) * cfg.side]
        s = solve_ivp(rhs, (0, 1), [q * cfg.x_in[1], 0.0], method="LSODA", rtol=1e-10, atol=1e-15)
        if s.status != 0:
            raise RuntimeError(s.message)
        return s.y[1, -1] - et

    return brentq(excess, 0.3, 0.8, xtol=1e-12)


# --------------------------------------------------------------------------- R1: the printed tables
def quotient(x):
    """Shift quotient of a composition ``{species: %}``."""
    return x["CO2"] * x["H2"] / (x["CO"] * x["H2O"])


def T_equilibrium(th, K):
    """Temperature (K) at which the shift constant is ``K``."""
    return brentq(lambda T: float(th.K_shift(T)) - K, 900, 1600)


def prereformed(th, extent, T):
    """Composition (%) of H2O/CH4 = 2.5 after ``extent`` of reforming, at shift equilibrium."""
    K = float(th.K_shift(T))
    x = brentq(lambda x: x * (3 * extent + x) - K * (extent - x) * (2.5 - extent - x), 0, extent)
    n = {"H2": 3 * extent + x, "CH4": 1 - extent, "H2O": 2.5 - extent - x, "CO": extent - x, "CO2": x}
    return {k: 100 * v / sum(n.values()) for k, v in n.items()}


def air_outlet_closing(th, cfg, Tf_K, U, I=30.0):
    """Air outlet temperature (degC) that closes the adiabatic energy balance."""
    fo = fuel_fluxes(th, cfg, np.array(0.0), np.array(I / (2 * F) / cfg.side), np.array(Tf_K))
    o_in, nN2 = cfg.x_O2 * cfg.n_air, (1 - cfg.x_O2) * cfg.n_air
    h, T = th.h, cfg.T_in
    Hin = cfg.n_fuel * sum(x * h(k, T) for k, x in zip(SPECIES, cfg.x_in)) + o_in * h("O2", T) + nN2 * h("N2", T)
    Hf = cfg.side * sum(fo[k] * h(k, Tf_K) for k in fo)
    f = lambda T: float(Hin - Hf - (o_in - I / (4 * F)) * h("O2", T) - nN2 * h("N2", T) - U * I)
    return brentq(f, 1100, 1500) - T0C


FUEL_OUT = {"cross": (1259.5, 1260.0, 1260.5),                       # printed 1260 K
            "co": tuple(T0C + t for t in (1008.0, 1010.5, 1013.0)),  # between air outlet and hottest solid
            "counter": tuple(T0C + t for t in (900.0, 910.0, 920.0))}  # around the coldest solid


def closure_range(th, cfg, flow, U):
    """Centre, minimum and maximum of the closing air outlet over rounding and fuel-outlet corners."""
    lo, mid, hi = FUEL_OUT[flow]
    v = [air_outlet_closing(th, replace(cfg, n_fuel=cfg.n_fuel + b * 5e-4 / 3600, n_air=cfg.n_air + c * 5e-3 / 3600),
                            T, U + a * 5e-4)
         for T in (lo, hi) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    return air_outlet_closing(th, cfg, mid, U), min(v), max(v)


# --------------------------------------------------------------------------- R2, R3: the maps
LINES = (10.9, 9.6, 8.6, 5.7, 5.2, 3.3)          # y of the six lines, cm
X_POINTS = np.arange(3.0, 11.3, 0.4)             # x of the readings, cm


class Maps:
    """Digitised contour crossings, interpolated along each line by a monotone cubic."""

    def __init__(self, table):
        self.raw = {k: g[["x_cm", "value"]].to_numpy(float)[np.argsort(g.x_cm.to_numpy(float))]
                    for k, g in table.groupby(["figure", "y_cm"])}

    def curve(self, fig, y):
        return PchipInterpolator(*self.raw[fig, y].T, extrapolate=False)

    def isotherms(self, fig):
        """All crossings of a panel as rows ``x_cm, y_cm, value``."""
        return np.array([(x, y, v) for (f, y), a in self.raw.items() if f == fig for x, v in a])

    def steepest(self, fig, y, width_cm=13.0, step=10.0):
        """Largest gradient between neighbouring isotherms on a line, K/mm."""
        return step / (10 * width_cm / 13.0 * np.diff(self.raw[fig, y][:, 0]).min())


def ohmic_from_maps(th, cfg, maps, y, xs=X_POINTS, U=0.682):
    """Ohmic resistance (ohm cm2) at points of a line: ``(OCP - U)/j - R_c - R_a``.

    The oxidised fuel follows from the drawn OCP and temperature; methane decays over
    0.63 cm and the oxygen use is linear in ``y`` (CHOSEN). Rows: temperature (K), resistance.
    """
    fU, fj, fT = (maps.curve(f, y) for f in ("2d", "2e", "3a"))
    q, xH2, xCH4, _, xCO, _ = (cfg.n_fuel / cfg.side, *cfg.x_in)
    used = 0.85 / 7 * (y - 1.5) / 10
    pO2 = cfg.x_O2 * (1 - used) / (1 - cfg.x_O2 * used)
    out = []
    for x in xs:
        T, U0, j = float(fT(x)) + T0C, float(fU(x)), 10 * float(fj(x))
        if not np.isfinite(T + U0 + j):
            continue
        c = q * xCH4 * np.exp(-(x - 1.5) / 0.63)

        def comp(e):
            n = fuel_fluxes(th, cfg, np.array(c), np.array(e), np.array(T))
            tot = sum(n.values())
            return {k: v / tot for k, v in n.items()}

        def miss(e):
            z = comp(e)
            return float(ocp(th, T, z["H2"], z["H2O"], pO2)) - U0

        z = comp(brentq(miss, -0.1 * q, q * (4 * (xCH4 - c / q) + xH2 + xCO) * 0.9995))
        gH, gC = anode_conductances(cfg, T, z["H2"], z["CO"])
        out.append((T, 1e4 * ((U0 - U) / j - R_cathode(cfg, T, pO2) - 1 / (gH + gC))))
    return np.array(out)


def fit_law(points):
    """Unweighted least squares of ``R_o exp[E_o/R (1/T - 1/1273.15)]``: (R_o, E_o in kJ/mol), residuals."""
    law = lambda T, a, E: a * np.exp(1e3 * E / R * (1 / T - 1 / 1273.15))
    p, _ = curve_fit(law, points[:, 0], points[:, 1], (0.25, 45.0))
    return p, points[:, 1] - law(points[:, 0], *p)


def fit_law_with_constant(points):
    """Least squares of a constant plus the Arrhenius term of :func:`fit_law`: (constant, R_o, E_o), rms."""
    law = lambda T, c, a, E: c + a * np.exp(1e3 * E / R * (1 / T - 1 / 1273.15))
    p, _ = curve_fit(law, points[:, 0], points[:, 1], (0.15, 0.1, 90.0), ftol=1e-13, xtol=1e-13)
    return p, float(np.sqrt(np.mean((points[:, 1] - law(points[:, 0], *p))**2)))


def read_law(th, cfg, maps, xs=X_POINTS, U=0.682):
    """Fit over the six lines and the six fits that leave one line out."""
    pts = {y: ohmic_from_maps(th, cfg, maps, y, xs, U) for y in LINES}
    p, e = fit_law(np.vstack(list(pts.values())))
    loo = np.array([fit_law(np.vstack([pts[z] for z in LINES if z != y]))[0] for y in LINES])
    return dict(points=pts, R_o=p[0], E_o=p[1], rms=np.sqrt(np.mean(e**2)), max_dev=np.abs(e).max(), n=e.size, loo=loo)


def methane_along(cfg, maps, y, f_r, xs, edge_drop=3.0):
    """CH4 flux over its inlet value along a line of Fig. 2(a), Eq. 12 at the temperature of Fig. 3(a).

    The equation separates: quadrature of the rate constant along the line and a Lambert W function.

    Upstream of the first drawn isotherm the temperature falls linearly by ``edge_drop`` K to the
    edge of the active area (CHOSEN).
    """
    fT, x0, q, xCH4 = maps.curve("3a", y), maps.raw["3a", y][0, 0], cfg.n_fuel / cfg.side, cfg.x_in[1]
    T0 = float(fT(x0))
    xs = np.asarray(xs, dtype=float)

    def rate(x):
        T = np.where(x > x0, fT(np.maximum(x, x0)), T0 - edge_drop * (x0 - x) / (x0 - 1.5)) + T0C
        return 0.01 * cfg.k_CH4 * np.exp(-cfg.E_CH4 / (R * T)) / q

    # integral of the rate constant from the edge, by Gauss points between the knots of T(x)
    knots = np.unique(np.r_[1.5, maps.raw["3a", y][:, 0], xs])
    knots = knots[(knots >= 1.5) & (knots <= xs.max())]
    z, w = np.polynomial.legendre.leggauss(8)
    h = np.diff(knots)[:, None] / 2
    part = (rate(knots[:-1, None] + h * (1 + z)) * w * h).sum(axis=1)
    K = np.r_[0.0, np.cumsum(part)][np.searchsorted(knots, xs)]
    # with u = c/c0 Eq. 12 separates: ln u - a (u - 1) = -f_r K/(1 + 2 x_CH4)
    a = 2 * xCH4 / (1 + 2 * xCH4)
    return -np.real(lambertw(-a * np.exp(-a - f_r * K / (1 + 2 * xCH4)))) / a


def read_area_factor(cfg, maps, y, f_r=None, x_left=3.0, edge_drop=3.0):
    """Label scale and area factor of Eq. 12 on one line of Fig. 2(a) (``f_r`` fixed when given)."""
    a = maps.raw["2a", y]
    opt = dict(xtol=1e-12, ftol=1e-12, gtol=1e-12)
    if f_r is None:
        s = least_squares(lambda p: p[0] * methane_along(cfg, maps, y, p[1], a[:, 0], edge_drop) - a[:, 1],
                          [0.215, 0.6], **opt)
    else:
        m = methane_along(cfg, maps, y, f_r, a[:, 0], edge_drop)
        s = least_squares(lambda p: p[0] * m - a[:, 1], [0.215], **opt)
    left = float(PchipInterpolator(*a.T)(x_left)) / s.x[0]
    return dict(scale=s.x[0], f_r=s.x[-1] if f_r is None else f_r, rms=np.sqrt(np.mean(s.fun**2)), left=left)

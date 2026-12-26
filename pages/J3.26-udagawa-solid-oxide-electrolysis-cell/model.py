"""Solid oxide steam electrolysis cell of Udagawa, Aguiar and Brandon (2007) for page J3.26.

One dimension along the cell, two gas streams (cathode: hydrogen and steam; anode: oxygen,
with sweep air as an option), the cell itself ("solid") and the metal plate between two cells
("interconnect"), under one cell voltage that is fixed by the mean current. Fields have shape
``(n, 6)``: four temperatures, the share of the current passed so far, the local current.
Dense border: the voltage and, for the heat balance as printed, its two flow averages.
Equation numbers are those of the paper. Everything the paper does not print enters through
:class:`Config` or :class:`Thermo`.
"""

from dataclasses import dataclass, field, replace
from functools import lru_cache
import warnings

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.optimize import brentq

from pymrm import (NumJac, construct_boundary_value_matrices, construct_convflux_upwind, construct_div,
                   construct_grad, newton)
from pymrm.checks import check_jacobian, find_roots, observed_orders

F, R, SIGMA = 96485.33212, 8.31446261815324, 5.670374419e-8      # C/mol, J/(mol K), W/(m2 K4)
T_REF = 1023.0                                                   # K, inlet temperature of Table 3
TC, TA, TS, TI, Q, J = range(6)                                  # fields on the last axis
N_FIELD, N_OUT = 6, 5
DT = 100.0                                                       # K, scale of the temperature unknowns


@dataclass(frozen=True)
class Config:
    """One cell and its operation. Defaults: Tables 2 and 3 of the paper; "chosen" marks the page's own."""

    j_mean: float = 5000.0      # A/m2, mean current density
    T_in: float = 1023.0        # K, inlet of the cathode stream (and of the sweep air)
    use: float = 0.8            # steam use: share of the steam fed that is converted
    x_H2: float = 0.1           # hydrogen fraction of the feed, the rest is steam
    L: float = 0.4              # m, cell length
    W: float = 0.1              # m, cell width
    h_C: float = 1e-3           # m, cathode channel height
    h_A: float = 1e-3           # m, anode channel height
    h_S: float = 570e-6         # m, solid structure
    h_I: float = 500e-6         # m, interconnect
    tau_c: float = 500e-6       # m, cathode
    tau_e: float = 20e-6        # m, electrolyte
    tau_a: float = 50e-6        # m, anode
    sigma_c: float = 80e3       # 1/(ohm m)
    sigma_a: float = 8.4e3      # 1/(ohm m)
    sigma_e0: float = 33.4e3    # 1/(ohm m), electrolyte pre-exponential
    E_e: float = 10.3e3         # K, electrolyte exponent
    D_eff: float = 36.6e-6      # m2/s (Table 3 prints m-2 s-1)
    eps_S: float = 0.8          # emissivity of the solid
    eps_I: float = 0.1          # emissivity of the interconnect
    lam_S: float = 2.0          # W/(m K)
    lam_I: float = 25.0         # W/(m K)
    Nu: float = 3.09            # both streams
    k_c: float = 654e9          # 1/(ohm m2), Table 2
    k_a: float = 235e9          # 1/(ohm m2), Table 2
    E_c: float = 140e3          # J/mol, Table 2
    E_a: float = 137e3          # J/mol, Table 2
    P: float = 1e5              # Pa
    lam_C: float = 0.25         # W/(m K), cathode gas, chosen
    lam_A: float = 0.07         # W/(m K), anode gas, chosen
    f_c: float = 1.0            # factor on the cathode exchange current density (1: fresh)
    f_a: float = 1.0            # factor on the anode exchange current density (1: fresh)
    f_e: float = 1.0            # factor on the electrolyte resistance (1: fresh)
    r_add: float = 0.0          # ohm m2, extra contact resistance that does not depend on temperature
    dS_extra: float = 4.0       # J/(mol K), added to the NIST entropy of reaction (read from Fig. 3)
    dH_extra: float = 0.0       # J/mol, added to the NIST enthalpy of reaction
    ratios: str = "printed"     # Eq. 10: "printed", "exchanged" or "none"
    balance: str = "paper"      # heat balance: "paper", "molar" (one molar mean) or "closed"
    h_loss: float = 0.0         # W/(m2 K), interconnect to surroundings at T_in, chosen
    air: float = 0.0            # sweep air ratio: oxygen in the air per oxygen made ("closed" only)
    f_cp_C: float = 1.0         # factor on the cathode gas heat capacity
    f_cp_O: float = 1.0         # factor on the heat capacity of the oxygen made
    f_cp_air: float = 1.0       # factor on the heat capacity of the sweep air
    f_rad: float = 1.0          # factor on the radiation term
    frozen: str = ""            # at T_REF: "exp" all exponentials, "j0" also the prefactor of Eq. 12, "electrolyte"
    loss_faces: float = 1.0     # number of interconnect faces that lose heat
    box: bool = False           # gas mean of both faces in the exchange terms (second order)
    start_U: float = 1.28       # V, starting guess of Newton's iteration
    start_dT: float = 0.0       # K, starting guess: all temperatures minus T_in


BASE = Config()
HALVED = dict(f_c=0.5, f_a=0.5)


@dataclass(frozen=True)
class Thermo:
    """Heat capacities (J/(mol K), constant) and reaction data at ``T_REF``: H2O -> H2 + 1/2 O2."""

    c_H2: float
    c_H2O: float
    c_O2: float
    c_N2: float
    dH: float                   # J/mol
    dS: float                   # J/(mol K)

    @classmethod
    def from_shomate(cls, table):
        """Evaluate the Shomate rows that hold at ``T_REF`` (columns as in the CSV of page D3.8)."""
        t = T_REF / 1000.0
        c, h, s = {}, {}, {}
        for name in ("H2", "H2O", "O2", "N2"):
            row = table[(table.species == name) & (table.T_min_K <= T_REF) & (table.T_max_K > T_REF)]
            a, b, cc, d, e, f, g = (float(row[k].iloc[0]) for k in "ABCDEFG")
            c[name] = a + b * t + cc * t**2 + d * t**3 + e / t**2
            h[name] = 1e3 * (a * t + b * t**2 / 2 + cc * t**3 / 3 + d * t**4 / 4 - e / t + f)
            s[name] = a * np.log(t) + b * t + cc * t**2 / 2 + d * t**3 / 3 - e / (2 * t**2) + g
        return cls(c["H2"], c["H2O"], c["O2"], c["N2"], h["H2"] + h["O2"] / 2 - h["H2O"],
                   s["H2"] + s["O2"] / 2 - s["H2O"])

    @property
    def dc(self):
        """Heat capacity change of the reaction, J/(mol K)."""
        return self.c_H2 + self.c_O2 / 2 - self.c_H2O

    def enthalpy(self, cfg, T):
        """Reaction enthalpy, J per mol hydrogen."""
        return self.dH + cfg.dH_extra + self.dc * (T - T_REF)

    def entropy(self, cfg, T):
        """Reaction entropy at 1 bar, J/(mol K)."""
        return self.dS + cfg.dS_extra + self.dc * np.log(T / T_REF)

    def U0(self, cfg, T):
        """Standard potential, V."""
        return (self.enthalpy(cfg, T) - T * self.entropy(cfg, T)) / (2 * F)


def thermoneutral(th, cfg, T=None):
    """Voltage at which the electric input equals the heat of reaction, V."""
    return th.enthalpy(cfg, cfg.T_in if T is None else T) / (2 * F)


# --------------------------------------------------------------------------- the voltage law, Eqs. 1 to 12
def voltage_parts(th, cfg, j, T, x, y_O2=1.0):  # codehealth: allow params -- the arguments of a published local law
    """Reversible potential and losses (ohmic, concentration, cathode, anode), V.

    ``j`` local current density (A/m2), ``T`` solid temperature (K), ``x`` hydrogen fraction.
    """
    f = R * T / F
    Tk = T_REF if cfg.frozen in ("exp", "j0") else T  # temperature inside the exponentials of Eq. 12
    Te = T_REF if cfg.frozen else T                  # and in the electrolyte conductivity
    Tp = T_REF if cfg.frozen == "j0" else T          # temperature in the prefactor of Eq. 12
    j0c = R * Tp / (2 * F) * cfg.k_c * np.exp(-cfg.E_c / (R * Tk)) * cfg.f_c              # Eq. 12
    j0a = R * Tp / (2 * F) * cfg.k_a * np.exp(-cfg.E_a / (R * Tk)) * cfg.f_a
    rev = th.U0(cfg, T) + f / 2 * np.log(x / (1 - x)) + f / 4 * np.log(y_O2 * cfg.P * 1e-5)  # Eq. 2
    ohm = j * (cfg.tau_c / cfg.sigma_c + cfg.tau_a / cfg.sigma_a + cfg.r_add
               + cfg.f_e * cfg.tau_e / (cfg.sigma_e0 * np.exp(-cfg.E_e / Te)))               # Eqs. 3, 4
    d = cfg.tau_c * j / (2 * F * cfg.D_eff) / (cfg.P / (R * T))
    a, b = 1 + d / x, 1 - d / (1 - x)                # Eqs. 8, 9 over the bulk values
    conc = f / 2 * np.log(a / b)                     # Eq. 7
    up, down = {"printed": (a, b), "exchanged": (b, a), "none": (1.0, 1.0)}[cfg.ratios]
    s = j / j0c                                      # Eq. 10 with alpha = 0.5: s = up e^z - down e^-z
    cathode = f * np.log((s + np.sqrt(s**2 + 4 * up * down)) / (2 * up))
    anode = f * np.arcsinh(j / (2 * j0a))            # Eq. 11
    return rev, ohm, conc, cathode, anode


def voltage(th, cfg, j, T, x, y_O2=1.0):  # codehealth: allow params -- the arguments of a published local law
    """Cell voltage at one place, V (Eq. 1)."""
    return sum(voltage_parts(th, cfg, j, T, x, y_O2))


def limiting_current(cfg, T, x):
    """Current at which the steam at the reaction zone runs out, A/m2 (Eq. 9)."""
    return (1 - x) * cfg.P / (R * T) * 2 * F * cfg.D_eff / cfg.tau_c


def local_current(th, cfg, U, T, x, y_O2=1.0):  # codehealth: allow params -- the arguments of a published local law
    """Current density at one place for a given voltage, A/m2 (the law is monotone in ``j``)."""
    top = limiting_current(cfg, T, x) * (1 - 1e-12)
    low = 0.0 if voltage(th, cfg, 0.0, T, x, y_O2) < U else -limiting_current(cfg, T, 1 - x) * (1 - 1e-12)
    return brentq(lambda j: voltage(th, cfg, j, T, x, y_O2) - U, low, top, xtol=1e-9, rtol=1e-14)


def oxygen_fraction(cfg, q):
    """Oxygen fraction of the anode gas where the share ``q`` of the current has passed."""
    return (q + cfg.air) / (q + cfg.air / 0.21)


# --------------------------------------------------------------------------- finite volumes
def faces(n):
    """Cell faces on 0 to 1, refined at the inlet: 0.7 (e^(5u) - 1)/(e^5 - 1) + 0.3 u^2 (3 - 2u)."""
    u = np.linspace(0, 1, n + 1)
    return 0.7 * np.expm1(5 * u) / np.expm1(5) + 0.3 * u**2 * (3 - 2 * u)


@lru_cache(maxsize=16)
def operators(n):
    """Constant operators of one grid: transport, conduction, inlet value of the solids, NumJac."""
    shp, x_f = (n, 1), faces(n)
    x_c = 0.5 * (x_f[1:] + x_f[:-1])
    # gas inlet at x = 0: value given from outside (d = 1 multiplies it); outlet: outflow
    up, up_in, _ = construct_convflux_upwind(shp, x_f, x_c, ({"a": 0, "b": 1, "d": 1}, {"outflow": True}),
                                             v=1.0, shapes_d=((1, 1), None))
    div = construct_div(shp, x_f, nu=0)              # nu = 0: Cartesian
    no_flux = {"a": 1, "b": 0, "d": 0}               # Eqs. 21, 23: dT/dn = 0 at both ends
    grad, _ = construct_grad(shp, x_f, x_c, (no_flux, no_flux))
    ends = [construct_boundary_value_matrices(shp, x_f, x_c, no_flux, bound_id=k)[0] for k in (0, 1)]
    numjac = NumJac(shape_in=(n, N_FIELD + 1), shape_out=(n, N_OUT))
    return dict(x_f=x_f, x_c=x_c, dx=np.diff(x_f), conv=div @ up, conv_in=(div @ up_in).toarray(),
                cond=div @ grad, left=ends[0], right=ends[1], numjac=numjac)


def pick(n, rows, cols, entries):
    """Constant coupling of the last axis, the same in every cell."""
    m = np.zeros((rows, cols))
    for i, k, v in entries:
        m[i, k] = v
    return sp.kron(sp.eye_array(n, format="csc"), sp.csc_array(m), format="csc")


class BorderedLU:
    """Linear solver for ``newton``: LU of the field block and a dense Schur complement for ``m`` border unknowns."""

    def __init__(self, m):
        self.m = m

    def factorize(self, jac):
        k = jac.shape[0] - self.m
        lu = sla.splu(jac[:k, :k], permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.1)
        col, row, corner = jac[:k, k:].toarray(), jac[k:, :k], jac[k:, k:].toarray()
        z = lu.solve(col)
        self.k, self.lu, self.z, self.row = k, lu, z, row
        self.schur = la.lu_factor(corner - row @ z)
        return self

    def solve(self, rhs):
        rhs = np.asarray(rhs).ravel()
        y = self.lu.solve(rhs[:self.k])
        s = la.lu_solve(self.schur, rhs[self.k:] - self.row @ y)
        return np.append(y - self.z @ s, s)


class Cell:
    """Steady cell on ``n`` cells. ``T_fixed`` (K; number or one value per cell) makes it a cell held at temperature.

    Unknown vector: the fields ``(T - T_in)/100 K`` of the cathode gas, the anode gas, the solid and the
    interconnect, the share ``q`` of the current passed so far, ``j/j_mean``; then the voltage and, for
    ``balance="paper"`` or ``"molar"``, the two flow averages. Heat rows are divided by ``j_mean`` (V).
    """

    def __init__(self, th, cfg, n, T_fixed=None):
        if not 0 < cfg.use < 1:
            raise ValueError(f"steam use {cfg.use} is outside (0, 1)")
        if cfg.air and cfg.balance != "closed" and T_fixed is None:
            raise ValueError("sweep air needs balance='closed'")
        self.th, self.cfg, self.n = th, cfg, n
        self.op, self.held = operators(n), T_fixed is not None
        self.closed = cfg.balance == "closed" or self.held
        self.m = 1 if self.closed else 3
        self.t_fixed = None if T_fixed is None else (np.broadcast_to(T_fixed, n) - cfg.T_in) / DT
        self.N = cfg.j_mean * cfg.L / (2 * F * cfg.use * (1 - cfg.x_H2))   # mol/(s m), cathode stream
        self.N_O = cfg.j_mean * cfg.L / (4 * F)                            # mol/(s m), oxygen made
        self.N_air = self.N_O * cfg.air / 0.21
        self.k_C, self.k_A = (cfg.Nu * lam * (cfg.W + h) / (2 * cfg.W * h)                 # Eqs. 24, 25
                              for lam, h in ((cfg.lam_C, cfg.h_C), (cfg.lam_A, cfg.h_A)))
        self.c_H2, self.c_H2O = th.c_H2 * cfg.f_cp_C, th.c_H2O * cfg.f_cp_C
        self.c_O2 = th.c_O2 * cfg.f_cp_O
        self.c_air = (0.21 * th.c_O2 + 0.79 * th.c_N2) * cfg.f_cp_air
        self.c_ref = 40.0
        self.scale = DT / (cfg.j_mean * cfg.L)                             # W/(m K) -> V
        self.build()

    def build(self):
        """Constant part of the residual: conduction, current balance, inputs of the pointwise laws."""
        n, op, cfg = self.n, self.op, self.cfg
        field = [pick(n, 1, N_FIELD, [(0, k, 1.0)]) for k in range(N_FIELD)]
        cond = cfg.L * self.scale / cfg.L**2 * op["cond"]
        B = [None] * N_FIELD
        zero = sp.csc_array((n, n * N_FIELD))
        for k in (TC, TA, TS, TI):
            B[k] = field[k] if self.held else zero
        if not self.held:
            B[TS] = cond @ field[TS] * (-cfg.lam_S * cfg.h_S)
            B[TI] = cond @ field[TI] * (-cfg.lam_I * cfg.h_I)
        B[Q] = op["conv"] @ field[Q] - field[J]                            # dq/dx = j/j_mean, q(0) = 0
        B[J] = zero
        self.B = sum(field[k].T @ B[k] for k in range(N_FIELD))
        self.field = field
        # value of the anode gas at x = 0: Eq. 19; with the closed balance no oxygen enters there
        self.tA0 = op["left"] @ (field[TS] + field[TI]) / 2
        # inputs of the pointwise laws: cell values (upwind: the downstream face), U in every cell
        lift = pick(n, N_FIELD + 1, N_FIELD, [(i, i, 1.0) for i in range(N_FIELD)])
        if cfg.box:
            back = sp.diags_array(np.ones(n - 1), offsets=-1, shape=(n, n), format="csc")
            first = sp.csc_array(np.eye(n, 1))
            for k in (TC, TA, Q):
                to = pick(n, N_FIELD + 1, 1, [(k, 0, 1.0)])
                lift = lift + to @ (0.5 * (back @ field[k]) - 0.5 * field[k])
            lift = lift + 0.5 * pick(n, N_FIELD + 1, 1, [(TA, 0, 1.0)]) @ first @ (
                op["left"] @ field[TS] if self.closed and not cfg.air else 0.0 * self.tA0 if cfg.air else self.tA0)
        u_col = pick(n, N_FIELD + 1, 1, [(N_FIELD, 0, 1.0)]) @ sp.csc_array(np.ones((n, 1)))
        self.lift = sp.hstack([lift, u_col] + [sp.csc_array((n * (N_FIELD + 1), 1))] * (self.m - 1), format="csc")
        self.to_rows = pick(n, N_FIELD, N_OUT, [(TC, 0, 1.0), (TA, 1, 1.0), (TS, 2, 1.0), (TI, 3, 1.0), (J, 4, 1.0)])

    def hydrogen(self, q):
        """Hydrogen fraction of the cathode gas (Eqs. 13 to 15)."""
        return self.cfg.x_H2 + q * self.cfg.use * (1 - self.cfg.x_H2)

    def pointwise(self, w):
        """Minus the heat sources of the four temperature rows (V) and the voltage law, in every cell."""
        cfg, th = self.cfg, self.th
        tc, ta, ts, ti, q, js, U = (w[:, k] for k in range(N_FIELD + 1))
        T_S, T_I, j = cfg.T_in + DT * ts, cfg.T_in + DT * ti, js * cfg.j_mean
        out = np.zeros((w.shape[0], N_OUT))
        y = oxygen_fraction(cfg, q) if cfg.air else 1.0
        out[:, 4] = voltage(th, cfg, j, T_S, self.hydrogen(q), y) - U
        if self.held:
            return out
        r = j / (2 * F)                                                    # Eq. 15, mol/(m2 s)
        to_C, to_A = self.k_C * DT * (ts + ti - 2 * tc), self.k_A * DT * (ts + ti - 2 * ta)
        rad = cfg.f_rad * 2 * SIGMA * (T_S**4 - T_I**4) / (1 / cfg.eps_S + 1 / cfg.eps_I - 1)
        solid = (self.k_C * DT * (ts - tc) + self.k_A * DT * (ts - ta) + rad
                 + r * th.enthalpy(cfg, T_S) - j * U)                      # Eq. 20 without conduction
        if self.closed:                                                    # species carry their enthalpy
            to_C = to_C + r * DT * (self.c_H2 * ts - self.c_H2O * tc)
            to_A = to_A + r / 2 * self.c_O2 * DT * ts
            solid = solid + r * self.c_H2O * DT * (ts - tc)
        plate = (self.k_C * DT * (ti - tc) + self.k_A * DT * (ti - ta) - rad + cfg.loss_faces * cfg.h_loss * DT * ti)
        out[:, 0], out[:, 1], out[:, 2], out[:, 3] = -to_C, -to_A, solid, plate
        out[:, :4] /= cfg.j_mean
        return out

    def carried(self, u, a):
        """Heat carried by the two gas streams (V), its derivatives to the fields and to the averages."""
        n, s = self.n, self.scale
        tc, ta, q = u[:, TC], u[:, TA], u[:, Q]
        if self.closed:                                                    # local composition and oxygen flow
            x, dxq = self.hydrogen(q), self.cfg.use * (1 - self.cfg.x_H2)
            cC = x * self.c_H2 + (1 - x) * self.c_H2O
            flow = self.N_O * self.c_O2 * q + self.N_air * self.c_air
            eC, eA = s * self.N * cC * tc, s * flow * ta
            dC = sp.diags_array(s * self.N * cC, format="csc") @ self.field[TC] + sp.diags_array(
                s * self.N * dxq * (self.c_H2 - self.c_H2O) * tc, format="csc") @ self.field[Q]
            dA = sp.diags_array(s * flow, format="csc") @ self.field[TA] + sp.diags_array(
                s * self.N_O * self.c_O2 * ta, format="csc") @ self.field[Q]
            return eC, eA, dC, dA, None, None
        gC, gA = s * self.N * self.c_ref, s * self.N_O * self.c_O2
        return (gC * a[0] * tc, gA * a[1] * ta, gC * a[0] * self.field[TC], gA * a[1] * self.field[TA],
                gC * tc, gA * ta)

    def averages(self, w):
        """The two flow averages of the printed heat balance and their derivatives to the cell values.

        ``aC c_ref = T_C(L) <M/T_C> <c/M>`` and ``aA = T_A(L) <1/T_A>``: mean density, mean specific heat
        capacity and a velocity from the outlet flow (p. 131). ``balance="molar"`` takes ``<c>`` and 1.
        """
        cfg, d = self.cfg, self.op["dx"]
        x, dxq = self.hydrogen(w[:, Q]), cfg.use * (1 - cfg.x_H2)
        c = x * self.c_H2 + (1 - x) * self.c_H2O
        if cfg.balance == "molar":
            return (d @ c / self.c_ref, 1.0), (0 * d, d * dxq * (self.c_H2 - self.c_H2O) / self.c_ref, 0.0), (0 * d, 0.0)
        m, dm = x * 2.01588 + (1 - x) * 18.01528, dxq * (2.01588 - 18.01528)
        T_C, T_A = cfg.T_in + DT * w[:, TC], cfg.T_in + DT * w[:, TA]
        rho, cp, inv = d @ (m / T_C), d @ (c / m), d @ (1 / T_A)
        dcp = dxq * (self.c_H2 - self.c_H2O) / m - c / m**2 * dm
        return (rho * cp, inv), (-d * m / T_C**2 * DT * cp, d * dm / T_C * cp + rho * d * dcp, None), (
            -d / T_A**2 * DT, None)

    def residual(self, z):
        """Residual and Jacobian of the bordered system."""
        n, op, k = self.n, self.op, self.n * N_FIELD
        u, border = z[:k].reshape(n, N_FIELD), z[k:]
        w = (self.lift @ z).reshape(n, N_FIELD + 1)
        g, Jg = op["numjac"](self.pointwise, w)
        res = self.B @ z[:k] + self.to_rows @ g.ravel()
        jac = self.to_rows @ Jg @ self.lift
        jac = jac + sp.hstack([self.B, sp.csc_array((k, self.m))], format="csc")
        if self.held:
            res = res - np.stack([self.t_fixed] * 4 + [0 * self.t_fixed] * 2, axis=1).ravel()
        else:
            eC, eA, dC, dA, daC, daA = self.carried(u, border[1:])
            fC, fA = self.field[TC].T, self.field[TA].T
            res = res + fC @ (op["conv"] @ eC) + fA @ (op["conv"] @ eA)
            block = fC @ op["conv"] @ dC + fA @ op["conv"] @ dA
            extra = [sp.csc_array((k, 1))] * self.m
            if not self.closed:                                            # Eq. 19 at the anode inlet
                gA = self.scale * self.N_O * self.c_O2
                t0 = float((self.tA0 @ z[:k])[0])
                inlet = sp.csc_array(op["conv_in"])
                res = res + fA @ (op["conv_in"].ravel() * gA * border[2] * t0)
                block = block + gA * border[2] * (fA @ inlet @ self.tA0)
                extra[1] = sp.csc_array((fC @ (op["conv"] @ daC)).reshape(-1, 1))
                extra[2] = sp.csc_array((fA @ (op["conv"] @ daA + op["conv_in"].ravel() * gA * t0)).reshape(-1, 1))
            jac = jac + sp.hstack([block] + extra, format="csc")
        rows, tail = [], [op["dx"] @ u[:, J] - 1.0]                        # the mean current is given
        rows.append(sp.hstack([sp.csc_array(op["dx"].reshape(1, -1)) @ self.field[J],
                               sp.csc_array((1, self.m))], format="csc"))
        if not self.closed:
            r1, r2 = self.average_rows(z, u, w, border)
            tail += [r1[0], r2[0]]
            rows += [r1[1], r2[1]]
        return np.append(res, tail), sp.vstack([jac] + rows, format="csc")

    def average_rows(self, z, u, w, border):
        """The two equations of the averages with their hand-written derivatives."""
        n, k, cfg = self.n, self.n * N_FIELD, self.cfg
        (vC, vA), (dT, dq, _), (dA, _) = self.averages(w)
        T_C, T_A = cfg.T_in + DT * u[-1, TC], cfg.T_in + DT * u[-1, TA]
        molar = cfg.balance == "molar"
        TCo, TAo = (1.0, 1.0) if molar else (T_C, T_A)
        ref = 1.0 if molar else self.c_ref
        f1, f2 = border[1] - TCo * vC / ref, border[2] - TAo * vA
        cells = np.zeros((2, n, N_FIELD + 1))
        cells[0, :, TC], cells[0, :, Q], cells[1, :, TA] = -TCo * dT / ref, -TCo * dq / ref, -TAo * dA
        out = []
        for i, (f, row) in enumerate(((f1, cells[0]), (f2, cells[1]))):
            line = np.asarray(self.lift.T @ row.ravel())
            if not molar:
                line[(n - 1) * N_FIELD + (TC, TA)[i]] -= DT * (vC / ref, vA)[i]
            line[k + 1 + i] += 1.0
            out.append((f, sp.csc_array(line.reshape(1, -1))))
        return out

    def guess(self, factor=1.0):
        """Uniform temperature, straight current profile."""
        x = self.op["x_c"]
        u = np.zeros((self.n, N_FIELD))
        u[:, Q], u[:, J] = np.clip(x * (1.3 - 0.3 * x), 0, 1), 1.3 - 0.6 * x
        u[:, :4] = self.t_fixed[:, None] if self.held else self.cfg.start_dT / DT
        return np.concatenate([u.ravel(), [self.cfg.start_U * factor], [1.0] * (self.m - 1)])


@dataclass
class Solution:
    """A solved cell: voltage, outlet temperatures and profiles."""

    cell: Cell
    z: np.ndarray
    nit: int

    def __post_init__(self):
        c, cfg = self.cell, self.cell.cfg
        self.u = self.z[:c.n * N_FIELD].reshape(c.n, N_FIELD)
        self.U = float(self.z[c.n * N_FIELD])
        self.dT, self.dT_A = float(DT * self.u[-1, TC]), float(DT * self.u[-1, TA])  # outflow: last cell is the outlet
        self.T_S = cfg.T_in + DT * self.u[:, TS]
        self.dTm = float(c.op["dx"] @ self.T_S - cfg.T_in)                           # mean rise of the solid
        self.j = cfg.j_mean * self.u[:, J]

    def ends(self):
        """Solid temperature minus inlet temperature and local current at both ends (face values)."""
        c, cfg = self.cell, self.cell.cfg
        out = []
        for name, q in (("left", 0.0), ("right", 1.0)):
            t = float((c.op[name] @ self.u[:, TS])[0]) * DT
            y = oxygen_fraction(cfg, q) if cfg.air else 1.0
            out += [t, local_current(c.th, cfg, self.U, cfg.T_in + t, float(c.hydrogen(q)), y)]
        return out

    def parts(self):
        """The five parts of the voltage in every cell, V."""
        c = self.cell
        q = self.u[:, Q]
        y = oxygen_fraction(c.cfg, q) if c.cfg.air else 1.0
        return np.array(voltage_parts(c.th, c.cfg, self.j, self.T_S, c.hydrogen(q), y))

    def check(self):
        """Raise when the local current changes sign or the steam at the reaction zone runs out."""
        c = self.cell
        lim = limiting_current(c.cfg, self.T_S, c.hydrogen(self.u[:, Q]))
        if self.j.min() <= 0:
            raise ValueError("the local current changes sign: part of the cell runs as a fuel cell")
        if np.any(self.j >= lim):
            raise ValueError("the steam runs out at the reaction zone")
        return self


def solve(th, cfg, n, T_fixed=None, start=None, restarts=None):
    """Solve one cell; ``start`` is a :class:`Solution` on the same grid. A failed solve is retried in steps
    of the mean current and counted in ``restarts`` (a list)."""
    cell = Cell(th, cfg, n, T_fixed)
    z0 = cell.guess() if start is None or start.z.size != cell.n * N_FIELD + cell.m else start.z
    opts = dict(tol=1e-9, maxfev=40, stagnation=True, solver=BorderedLU(cell.m))

    def attempt(c, z):
        try:
            with np.errstate(all="ignore"):
                s = newton(c.residual, z, **opts)
        except (ValueError, ArithmeticError, RuntimeError):
            return None
        return s if s.success and np.all(np.isfinite(s.x)) else None

    sol = attempt(cell, z0)
    if sol is None:
        if restarts is not None:
            restarts.append(cfg)
        easy = replace(cfg, start_U=1.28, start_dT=0.0)
        z = Cell(th, replace(easy, j_mean=0.2 * cfg.j_mean), n, T_fixed).guess()
        for s in (0.2, 0.4, 0.6, 0.8, 1.0):
            sol = attempt(Cell(th, replace(easy, j_mean=s * cfg.j_mean), n, T_fixed), z)
            if sol is None:
                raise RuntimeError(f"no solution found at {s * cfg.j_mean:.0f} A/m2 on the way to "
                                   f"{cfg.j_mean:.0f}: Newton's iteration failed; the steam may run out")
            z = sol.x
    return Solution(cell, sol.x, sol.nit)


def richardson(coarse, fine):
    """Limit of a first-order result from a grid and its refinement by two."""
    return 2 * np.asarray(fine) - np.asarray(coarse)


class Runner:
    """Solves cells once per configuration and grid within a run."""

    def __init__(self, th):
        self.th, self.store, self.restarts, self.count = th, {}, [], 0

    def stack(self, cfg, n=100):
        """Insulated stack (or one with the heat loss and air of ``cfg``)."""
        key = (cfg, n)
        if key not in self.store:
            self.store[key] = solve(self.th, cfg, n, restarts=self.restarts).check()
            self.count += 1
        return self.store[key]

    def twin(self, cfg, n=100, T=None, profile_of=None):
        """The same cell held at ``T`` (default the inlet temperature) or at the solid profile of another stack."""
        fixed = self.stack(profile_of, n).T_S if profile_of is not None else (cfg.T_in if T is None else T)
        key = (replace(cfg, balance="closed", h_loss=0.0), n, "held", profile_of if profile_of is not None else fixed)
        if key not in self.store:
            self.store[key] = solve(self.th, key[0], n, T_fixed=fixed, restarts=self.restarts).check()
            self.count += 1
        return self.store[key]


def isothermal_voltage(th, cfg, T=None, points=16):
    """Voltage of a cell at one temperature by quadrature: the mean of ``1/j(U, q)`` over ``q`` is ``1/j_mean``.

    A second route for the held cell: no grid along the cell, no Newton system.
    """
    T = cfg.T_in if T is None else T
    g, w = np.polynomial.legendre.leggauss(points)
    q, w = 0.5 * (g + 1), 0.5 * w
    x = cfg.x_H2 + q * cfg.use * (1 - cfg.x_H2)
    y = oxygen_fraction(cfg, q) if cfg.air else np.ones_like(q)

    def excess(U):
        return sum(wi / local_current(th, cfg, U, T, xi, yi) for wi, xi, yi in zip(w, x, y)) * cfg.j_mean - 1

    lo = max(voltage(th, cfg, 1e-3, T, xi, yi) for xi, yi in zip(x, y))
    hi = min(voltage(th, cfg, limiting_current(cfg, T, xi) * (1 - 1e-9), T, xi, yi) for xi, yi in zip(x, y))
    return brentq(excess, lo + 1e-6, hi, xtol=1e-13, rtol=1e-14)


# --------------------------------------------------------------------------- the hand rule
def kappa(th, cfg=BASE, oxygen=True):
    """Voltage above thermoneutral per kelvin of outlet rise when the heat balance closes, V/K."""
    x = cfg.x_H2 + cfg.use * (1 - cfg.x_H2)
    gas = (x * th.c_H2 + (1 - x) * th.c_H2O) * cfg.f_cp_C / (2 * F * cfg.use * (1 - cfg.x_H2))
    air = cfg.air / 0.21 * (0.21 * th.c_O2 + 0.79 * th.c_N2) * cfg.f_cp_air / (4 * F)
    return gas + (th.c_O2 * cfg.f_cp_O / (4 * F) if oxygen else 0.0) + air


def rule(beta, kap, theta=0.5, loss=0.0):
    """Hand rule ``M = 1 + theta |beta| / (kappa + theta loss)`` with ``loss = h/j_mean`` (V/K)."""
    return 1 + theta * abs(beta) / (kap + theta * loss)


def measured_rule(th, r1, r2, T=1023.15, T1=1023.15, T2=1123.15, y_O2=0.21, cfg=BASE, constant=False, x_H2=0.5):
    """The rule with a measured area-specific resistance ``r1`` at ``T1`` and ``r2`` at ``T2`` (ohm cm2).

    The cell runs at its thermoneutral voltage, cathode gas of hydrogen fraction ``x_H2`` (default 50/50), NIST entropy. Returns the resistance slope
    E/R (K), the current density at that voltage (A/m2) and the masking factor.
    """
    c = replace(cfg, dS_extra=0.0)
    e = 0.0 if constant else np.log(r1 / r2) / (1 / T1 - 1 / T2)

    def rev(t):
        return th.U0(c, t) + R * t / (2 * F) * np.log(x_H2 / (1 - x_H2)) + R * t / (4 * F) * np.log(y_O2)

    loss = th.enthalpy(c, T) / (2 * F) - rev(T)
    slope = -loss * e / T**2 + (rev(T + 0.5) - rev(T - 0.5))
    return e, 1e4 * loss / (r1 * np.exp(e * (1 / T - 1 / T1))), rule(slope, kappa(th, c))


# --------------------------------------------------------------------------- reuse
WINDOW = dict(j_mean=(2000.0, 10000.0), T_in=(973.0, 1073.0), use=(0.4, 0.9), air=(0.0, 8.5), h_loss=(0.0, 200.0))


def current_at_voltage(run, cfg, U, n=100, twin=False, hold="use", lo=0.2, hi=2.0):
    """Mean current density (A/m2) at which the stack, or its twin held at the inlet temperature, needs ``U``.

    ``hold="use"`` keeps the steam use (the feed follows the current); ``hold="feed"`` keeps the steam feed of
    ``cfg`` (the use follows the current). Searched between ``lo`` and ``hi`` times ``cfg.j_mean``.
    """
    top = hi if hold == "use" else min(hi, 0.98 / cfg.use)

    def case(j):
        return replace(cfg, j_mean=j, use=cfg.use if hold == "use" else cfg.use * j / cfg.j_mean)

    def gap(j):
        return (run.twin if twin else run.stack)(case(j), n).U - U

    found = find_roots(gap, lo * cfg.j_mean, top * cfg.j_mean, n_scan=5, xtol=1e-3)
    if len(found["roots"]) != 1:
        raise ValueError(f"{len(found['roots'])} currents give {U:.4f} V between {lo} and {top:.2f} times {cfg.j_mean:.0f} A/m2")
    return found["roots"][0], case(found["roots"][0])


def stack_and_twin(run, cell=BASE, current=None, voltage=None, use=None, T_in=None, air=None, h_loss=None,
                   n=100, balance="closed"):
    """Voltage, outlet temperature and current of a stack and of the same cell held at the inlet temperature.

    Give ``current`` (A/m2) or ``voltage`` (V), the other is computed; ``use`` is kept. ``cell`` carries the
    constants, the ageing factors and the operation: ``use``, ``T_in``, ``air`` and ``h_loss`` are taken from
    ``cell`` unless given, and a voltage is searched from ``cell.j_mean``. Values are extrapolated from ``n/2``
    and ``n`` cells. Raises when a solve fails, the steam use is outside (0, 1), the local current changes sign
    or the steam runs out; warns outside the window that the page has scanned (``WINDOW``).
    """
    if (current is None) == (voltage is None):
        raise ValueError("give either the current or the voltage")
    use, T_in, air, h_loss = (getattr(cell, k) if v is None else v for k, v in
                              (("use", use), ("T_in", T_in), ("air", air), ("h_loss", h_loss)))
    if not 0 < use < 1:
        raise ValueError(f"steam use {use} is outside (0, 1)")
    if air < 0 or h_loss < 0:
        raise ValueError("the sweep air ratio and the heat loss coefficient cannot be negative")
    if current is not None and current <= 0:
        raise ValueError("the current must be positive")
    cfg = replace(cell, j_mean=cell.j_mean if current is None else float(current), use=use, T_in=T_in, air=air,
                  h_loss=h_loss, balance=balance)
    out, currents = {}, []
    for name, twin in (("stack", False), ("held cell", True)):
        rows = []
        for m in (n // 2, n):
            c = cfg if voltage is None else current_at_voltage(run, cfg, voltage, m, twin)[1]
            s = (run.twin if twin else run.stack)(c, m)
            rows.append((s.U, T_in + s.dT, c.j_mean))
        out[name] = dict(zip(("voltage_V", "outlet_K", "current_A_m2"), map(float, richardson(*rows))))
        currents.append(out[name]["current_A_m2"])
    warn_outside(j_mean=currents, T_in=[T_in], use=[use], air=[air], h_loss=[h_loss])
    return out


def warn_outside(**seen):
    """Warn when an operating value lies outside ``WINDOW``."""
    outside = [k for k, (a, b) in WINDOW.items() if min(seen[k]) < a or max(seen[k]) > b]
    if outside:
        warnings.warn("outside the window scanned on the page: " + ", ".join(outside), stacklevel=3)


def hand_rule(run, cell=BASE, current=None, use=None, T_in=None, air=None, h_loss=None, theta=0.5):
    """Hand estimate of the masking factor: rise of the held cell over rise of the stack at constant current.

    ``current``, ``use``, ``T_in``, ``air`` and ``h_loss`` are taken from ``cell`` unless given. A size, not a
    trend: it does not warn inside the scanned window, where the page's tables show that it misses the solved
    cell by up to a factor of about two in either direction.
    """
    current, use, T_in, air, h_loss = (getattr(cell, k) if v is None else v for k, v in
                                       (("j_mean", current), ("use", use), ("T_in", T_in), ("air", air), ("h_loss", h_loss)))
    if not 0 < use < 1:
        raise ValueError(f"steam use {use} is outside (0, 1)")
    if current <= 0 or air < 0 or h_loss < 0:
        raise ValueError("the current must be positive; sweep air and heat loss cannot be negative")
    warn_outside(j_mean=[current], T_in=[T_in], use=[use], air=[air], h_loss=[h_loss])
    c = replace(cell, j_mean=current, use=use, T_in=T_in, air=air, h_loss=0.0, balance="closed")
    beta = isothermal_voltage(run.th, c, T_in + 0.5) - isothermal_voltage(run.th, c, T_in - 0.5)
    return dict(beta_V_K=beta, kappa_V_K=kappa(run.th, c), M=rule(beta, kappa(run.th, c), theta, h_loss / current))


# =========================================================================== the studies of the page
# Functions of one base configuration and one set of options: the page and every row of its
# break table call the same code.
mV = 1e3
CORNERS = [(T, j) for T in (973.0, 1023.0, 1073.0) for j in (2000.0, 5000.0, 8000.0, 10000.0)]
R_CONTACT = 0.110 / 5000.0                                # ohm m2: 110 mV at 5000 A/m2
LAYERS = {
    "cathode, half the activity": dict(f_c=0.5),
    "anode, half the activity": dict(f_a=0.5),
    "electrolyte, twice the resistance": dict(f_e=2.0),
    "contact resistance, 0.22 ohm cm2 added": dict(r_add=R_CONTACT),
    "both electrodes, 0.9 of the activity": dict(f_c=0.9, f_a=0.9),
    "both electrodes, a quarter of the activity": dict(f_c=0.25, f_a=0.25),
    "active area, 30 % less": {k: 0.7 * getattr(BASE, k) for k in ("k_c", "k_a", "sigma_c", "sigma_a", "sigma_e0", "D_eff")},
}
USES = (0.6, 0.7, 0.9)
USES_EDGE = (0.4, 0.9)
FIVE = [dict(), dict(j_mean=2000.0), dict(j_mean=8000.0), dict(T_in=973.0), dict(T_in=1073.0)]
RULE_CASES = [("printed", dict()), ("closed", dict()), ("printed", dict(j_mean=10000.0)),
              ("printed", dict(T_in=973.0, j_mean=8000.0)), ("closed", dict(T_in=973.0, j_mean=8000.0)),
              ("closed", dict(T_in=1073.0, j_mean=2500.0, use=0.5))]
INLETS = (973.0, 998.0, 1023.0, 1048.0, 1073.0)


@dataclass(frozen=True)
class Options:
    """Choices of the evaluation, not of the cell; a break row changes one of them."""

    aged: tuple = (("f_c", 0.5), ("f_a", 0.5))
    theta: float = 0.5                      # hand rule: mean rise of the solid over the outlet rise
    kappa_oxygen: bool = True               # oxygen in the closing balance
    fig8_shift: float = 0.0                 # V, reading error put on the drawn voltage of Fig. 8
    read_at: tuple = (5000.0, 7000.0)       # A/m2, where Figs. 3 and 6 are read
    fig_shift: float = 0.0                  # V, reading error put on the drawn lines of Figs. 3 and 4
    constant_resistance: bool = False       # measured resistances taken as constant in temperature
    asr: tuple = (0.55, 0.26)               # ohm cm2 at 750 and 850 C
    hold_current: bool = False              # compare the aged stack at constant current
    voltage_hold: str = "use"               # what is kept at constant voltage
    small: float = 0.98                     # factor of the small ageing in the check of the rule
    route: tuple = ()                       # changes made in the pymrm route only
    furnace_eps: tuple = (0.1, 0.8)         # emissivities of the plate in the furnace estimate
    no_loss: bool = False                   # leave the furnace loss out
    correct: bool = True                    # correct the stack voltage to the inlet temperature
    freeze: tuple = ("exp", "j0")          # what the two runs without temperature dependence freeze
    twin_T: float = 0.0                     # K, offset of the temperature at which the cell is held
    feed_hold: str = "feed"                 # what the five conditions of the feed table keep at constant voltage
    air_ratio: float = 4.28                 # air ratio of the constant-voltage row with sweep air (the root of R5)
    scale_current: float = 1.1              # factor on the current of the scale of the message
    scale_inlet: float = -10.0              # K, change of the inlet temperature of the scale of the message


@dataclass
class Context:
    """Runner, digitised figures and check values shared by all studies."""

    run: Runner
    figs: dict
    check: dict = field(default_factory=dict)

    @property
    def th(self):
        return self.run.th


def line(frame, curve):
    """One digitised line as two arrays."""
    d = frame[frame.curve == curve]
    return d.iloc[:, 1].to_numpy(float), d.iloc[:, 2].to_numpy(float)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def aged(cfg, opt):
    return replace(cfg, **dict(opt.aged))


def pair(ctx, cfg, change, n=100, limit=False):
    """Fresh and changed cell at constant current: rises of the stack, the outlet and the held cells."""
    old, run = replace(cfg), ctx.run
    new = replace(cfg, **change)

    def at(m):
        a, b = run.stack(old, m), run.stack(new, m)
        h0, h1 = run.twin(old, m).U, run.twin(new, m).U
        p0, p1 = run.twin(old, m, profile_of=old).U, run.twin(new, m, profile_of=old).U
        Tm = cfg.T_in + a.dTm
        return np.array([b.U - a.U, b.dT - a.dT, h1 - h0, p1 - p0, a.U, a.dT, b.U, b.dT, b.dTm - a.dTm, Tm])

    v = richardson(at(100), at(200)) if limit else at(n)
    d = dict(zip(("stack", "outlet", "held", "profile", "U", "dT", "U_aged", "dT_aged", "mean", "Tm"), map(float, v)))
    d.update(M=d["held"] / d["stack"], M_profile=d["profile"] / d["stack"], theta=d["mean"] / d["outlet"])
    return d


# --------------------------------------------------------------------------- R1, R2: the published cell
def stacked(parts):
    """The five lines of Figs. 3, 4, 7 and 8 from the five parts of the voltage."""
    rev, ohm, conc, cathode, anode = parts
    return [rev + ohm + conc + cathode + anode, rev + ohm + conc + cathode, rev + ohm + conc, rev + ohm, rev]


def law_scores(ctx, cfg, opt=Options()):
    """RMS gaps (V, kJ/mol) between the voltage law and the drawn lines of Figs. 3, 4 and 6."""
    out = {"fig3": [], "fig4": []}
    for k in range(5):
        j, v = line(ctx.figs[3], k)
        keep = j > 2500.0
        out["fig3"].append(rms(stacked(voltage_parts(ctx.th, cfg, j[keep], 1023.0, 0.1))[k] - v[keep] - opt.fig_shift))
        T, v = line(ctx.figs[4], k)
        out["fig4"].append(rms(stacked(voltage_parts(ctx.th, cfg, 5000.0, T, 0.1))[k] - v - opt.fig_shift))
    j, e = line(ctx.figs[6], 0)
    out["fig6"] = rms(2 * F / 1e3 * sum(voltage_parts(ctx.th, cfg, j, 1023.0, 0.46)[1:]) - e)
    out["fig3"], out["fig4"] = max(out["fig3"]), max(out["fig4"])
    return out


def electro(ctx, base, opt):
    """R1, voltage law: Figs. 1, 3, 4 and 6 and the numbers printed on p. 133."""
    th, s = ctx.th, law_scores(ctx, base, opt)
    rev, ohm, conc, cat, an = (float(v) for v in voltage_parts(th, base, 8000.0, 1023.0, 0.1))
    U8, U5 = rev + ohm + conc + cat + an, voltage(th, base, 5000.0, 1023.0, 0.1)
    U973, U1073 = (float(voltage(th, base, 5000.0, T, 0.1)) for T in (973.0, 1073.0))
    loss = [sum(voltage_parts(th, base, 5000.0, T, 0.1)[1:]) for T in (973.0, 1073.0)]
    cut = float(1 - loss[1] / loss[0])
    # (value, printed, unit of the last digit); then "less than 0.02" and "more than 60 %"
    near = [(U8, 1.28, 0.01), (an, 0.18, 0.01), (ohm, 0.11, 0.01), (cat, 0.09, 0.01), (U973, 1.36, 0.01), (U1073, 1.03, 0.01)]
    room = [0.5 - abs(v - p) / u for v, p, u in near] + [(0.02 - conc) / 0.02, (cut - 0.60) / 0.60]
    flat = line(ctx.figs[3], 4)
    cross = find_roots(lambda j: 2 * F * sum(voltage_parts(th, base, j, 1023.0, 0.46)[1:]) - 1023.0 * th.entropy(base, 1023.0)
                       + R * 1023.0 * np.log(0.46 / 0.54), 500.0, 1e4, n_scan=16)["roots"]
    if len(cross) != 1:
        raise ValueError("Fig. 6: not exactly one crossing")
    f1 = {k: float(np.interp(1023.0, *line(ctx.figs[1], k))) for k in (0, 1, 2)}
    return dict(c1_fig3=mV * s["fig3"], c1_fig4=mV * s["fig4"], c1_fig6=s["fig6"], c2_total=U8, c2_anode=an, c2_ohmic=ohm,
                c2_cathode=cat, c2_conc=conc, c2_973=U973, c2_1073=U1073, c2_cut=cut,
                c2_count=sum(r > 0 for r in room), c2_margin=min(abs(r) for r in room), law_5000=float(U5),
                offset_mV=mV * (float(voltage_parts(th, replace(base, dS_extra=0.0), 0.0, 1023.0, 0.1)[0]) - float(np.mean(flat[1]))),
                offset_left=mV * (rev - float(np.mean(flat[1]))),
                fig6_cross=float(cross[0]), fig1_read=f1, fig1_dH=f1[0] - th.dH / 1e3 - base.dH_extra / 1e3,
                fig1_dG=f1[1] - (th.dH + base.dH_extra - 1023.0 * (th.dS + base.dS_extra - 4.0 * (base.dS_extra > 0))) / 1e3)


def profile_scores(ctx, cfg, j_mean):
    """RMS gaps between the solved cell and Figs. 5, 7 or 8, and 9 at one current (Richardson profiles)."""
    cfg = replace(cfg, j_mean=j_mean)
    which = 0 if j_mean == 7000.0 else 1
    volts = ctx.figs[8 if j_mean == 7000.0 else 7]

    def at(n):
        s = ctx.run.stack(cfg, n)
        x_f, x_c = s.cell.op["x_f"], s.cell.op["x_c"]
        out = [np.interp(line(ctx.figs[5], which)[0], x_f, np.append(cfg.T_in, cfg.T_in + DT * s.u[:, TC]))]
        st = stacked(s.parts())
        for k in range(5):
            x = line(volts, k)[0]
            out.append(np.full(x.size, s.U) if k == 0 else np.interp(x, x_c, st[k]))
        out.append(np.interp(line(ctx.figs[9], which)[0], x_c, s.j))
        return out, s

    (a, sa), (b, sb) = at(100), at(200)
    v = [richardson(p, q) for p, q in zip(a, b)]
    T = rms(v[0] - line(ctx.figs[5], which)[1])
    V = max(rms(v[1 + k] - line(volts, k)[1]) for k in range(5))
    j = line(ctx.figs[9], which)[1]
    return dict(T=T, V=mV * V, j=100 * rms(v[6] / j - 1), U=float(richardson(sa.U, sb.U)), dT=float(richardson(sa.dT, sb.dT)),
                dTA=float(richardson(sa.dT_A, sb.dT_A)))


def order_of_curves(ctx):
    """Which digitised curve of Figs. 5 and 9 belongs to 7000 A/m2: the higher one is curve 0."""
    return [bool(line(ctx.figs[f], 0)[1].mean() > line(ctx.figs[f], 1)[1].mean()) for f in (5, 9)]


def published(ctx, base, opt):
    """R1, full cell: Figs. 5, 7, 8, 9 and the printed voltages; heat that the printed balance does not carry."""
    a, b = profile_scores(ctx, base, 5000.0), profile_scores(ctx, base, 7000.0)
    room = [0.5 - abs(v - p) / 0.01 for v, p in ((a["U"], 1.28), (b["U"], 1.30))]
    E = 2 * F * b["U"] / 1e3
    old = pair(ctx, base, dict(opt.aged), limit=True)
    Utn, kap, extra = thermoneutral(ctx.th, base), kappa(ctx.th, base), ctx.th.c_O2 / (4 * F)
    s1, s2 = (ctx.run.stack(aged(base, opt), n) for n in (100, 200))
    over = old["U_aged"] - Utn
    carried = kap * old["dT_aged"] + extra * float(richardson(s1.dT_A - s1.dT, s2.dT_A - s2.dT))
    x5, T5 = line(ctx.figs[5], 0), line(ctx.figs[5], 1)
    drawn = (x5[1][-1] - T5[1][-1]) / (mV * (drawn_voltage(ctx, 8, opt) - drawn_voltage(ctx, 7, opt)))
    ca, cb = (richardson(*([s.dT, mV * s.U] for s in (ctx.run.stack(closed(replace(base, j_mean=j)), n) for n in (100, 200))))
              for j in (5000.0, 7000.0))
    return dict(slope_closed=float((cb[0] - ca[0]) / (cb[1] - ca[1])), c3_kWh=E / 3600 / 22.414e-3, c3_U5000=a["U"], c3_U7000=b["U"], c3_count=sum(r > 0 for r in room), c3_margin=min(abs(r) for r in room),
                c3_energy=E, c3_energy_gap=abs(E - 250.1), c3_dT5000=a["dT"], c3_dT7000=b["dT"],
                c4_T5000=a["T"], c4_T7000=b["T"], c4_V5000=a["V"], c4_V7000=b["V"], c4_j5000=a["j"], c4_j7000=b["j"],
                heat_left_out=1 - carried / over, heat_left_out_fresh=1 - (kap * a["dT"] + extra * (a["dTA"] - a["dT"])) / (a["U"] - Utn),
                slope_model=(b["dT"] - a["dT"]) / (mV * (b["U"] - a["U"])), slope_drawn=float(drawn))


def drawn_voltage(ctx, fig, opt=Options()):
    """Cell voltage drawn in Fig. 7 or 8 (a flat line), V."""
    return float(np.mean(line(ctx.figs[fig], 0)[1])) + (opt.fig8_shift if fig == 8 else 0.0)


def drawn(ctx, base, opt):
    """R2: rise of the voltage from 5000 to 7000 A/m2 in the drawn curves, stack against fixed temperature."""
    stack = drawn_voltage(ctx, 8, opt) - drawn_voltage(ctx, 7, opt)
    f3 = np.interp(opt.read_at, *line(ctx.figs[3], 0))
    f6 = np.interp(opt.read_at, *line(ctx.figs[6], 0)) * 1e3 / (2 * F)
    px3, px6 = 0.0015, 250.0 / (2 * F)                  # V, one pixel of the voltage figures and of Fig. 6
    worst = min((f3[1] - f3[0] - 2 * px3) / (stack + 2 * px3), (f6[1] - f6[0] - 2 * px6) / (stack + 2 * px3))
    return dict(c5_worst=float(worst), c5_stack=mV * stack, c5_fig3=mV * float(f3[1] - f3[0]), c5_fig6=mV * float(f6[1] - f6[0]),
                c5_ratio3=float(f3[1] - f3[0]) / stack, c5_ratio6=float(f6[1] - f6[0]) / stack)


# --------------------------------------------------------------------------- R3: the message
def closed(cfg):
    return replace(cfg, balance="closed")


def headline(ctx, base, opt):
    """Both activities halved at the printed operation, both heat balances; the cause."""
    p, c = (pair(ctx, b, dict(opt.aged), limit=True) for b in (base, closed(base)))
    f1, f2 = (pair(ctx, replace(base, frozen=k), dict(opt.aged), limit=True) for k in opt.freeze)
    Tm = p["Tm"]
    mean = [isothermal_voltage(ctx.th, x, Tm) for x in (base, aged(base, opt))]
    out = dict(c6_held=mV * p["held"], c6_held_profile=mV * p["profile"], c6_held_mean=mV * (mean[1] - mean[0]),
               c6_least_outlet=min(p["outlet"], c["outlet"]), c6_most_stack=mV * max(p["stack"], c["stack"]),
               c6_M=p["M"], c6_M_closed=c["M"], c6_M_profile=p["M_profile"], c6_M_profile_closed=c["M_profile"],
               c6_stack=mV * p["stack"], c6_stack_closed=mV * c["stack"], c6_outlet=p["outlet"], c6_outlet_closed=c["outlet"],
               c6_theta=p["theta"], c6_theta_closed=c["theta"],
               c7_M=min(p["M"], c["M"]), c7_frozen=f1["M"], c7_frozen_all=f2["M"], c7_frozen_stack=mV * f1["stack"],
               c7_frozen_outlet=f1["outlet"])
    return out | dict(_paper=p, _closed=c)


def corrections(ctx, c, d, opt):
    """Ageing recovered from the stack's voltage rise with a temperature correction, over the rise of the cell held at
    the stack's first profile: (outlet temperature alone, mean temperature of the cell). ``c`` is the fresh cell."""
    th = ctx.th

    def slope(T):
        return abs(isothermal_voltage(th, c, T + 0.5) - isothermal_voltage(th, c, T - 0.5))

    on = 1.0 if opt.correct else 0.0
    return ((d["stack"] + on * slope(c.T_in) * d["outlet"] / 2) / d["profile"],
            (d["stack"] + on * slope(d["Tm"]) * d["mean"]) / d["profile"])


def layers(ctx, base, opt):
    """Each layer alone, two other activities, three other steam uses, and 0.4 as a stated limit."""
    rows = {k: pair(ctx, base, v, limit=True) for k, v in LAYERS.items()}
    rows |= {f"both electrodes halved, steam use {u}": pair(ctx, replace(base, use=u), dict(opt.aged), limit=True) for u in USES}
    m = [r["M"] for r in rows.values()]
    low = pair(ctx, replace(base, use=0.4), dict(opt.aged), limit=True)
    key = "contact resistance, 0.22 ohm cm2 added"
    c = pair(ctx, closed(base), LAYERS[key], limit=True)
    ca = pair(ctx, closed(base), LAYERS["active area, 30 % less"], limit=True)
    cont = max(corrections(ctx, b, d, opt)[1] for b, d in ((base, rows[key]), (closed(base), c)))
    return dict(c8_layers_min=min(m), c8_layers_max=max(m), c8_layers_n=len(m), c8_contact=rows[key]["M"],
                c8_contact_closed=c["M"], c8_electrolyte=rows["electrolyte, twice the resistance"]["M"], c8_use04=low["M"],
                c8_area=rows["active area, 30 % less"]["M"], c8_area_closed=ca["M"], c20_contact=cont,
                _layers=rows | {"both electrodes halved, steam use 0.4": low})


def corners(ctx, base, opt):
    """Twelve combinations of current and inlet temperature, both heat balances."""
    rows = []
    for T, j in CORNERS:
        c = replace(base, T_in=T, j_mean=j)
        p, q = pair(ctx, c, dict(opt.aged), limit=True), pair(ctx, closed(c), dict(opt.aged), limit=True)
        beta = [isothermal_voltage(ctx.th, c, t + 0.5) - isothermal_voltage(ctx.th, c, t - 0.5) for t in (T, p["Tm"])]
        kap = kappa(ctx.th, c)
        r = [rule(b, kap, opt.theta) for b in beta]
        # voltage of the aged stack corrected with half the outlet rise, and with the mean rise of the solid; both over the
        # rise of the cell held at the stack's first profile
        cor = [corrections(ctx, c, d, opt) for d in (p, q)]
        rows.append(dict(T=T, j=j, corrected_mean=[x[1] for x in cor], held=mV * p["held"], p=p, c=q, rule=r[0], rule_mean=r[1],
                         corrected=[x[0] for x in cor]))
    m = np.array([[r["p"]["M"], r["c"]["M"]] for r in rows])
    mp = np.array([[r["p"]["M_profile"], r["c"]["M_profile"]] for r in rows])
    cor = np.array([r["corrected"] for r in rows])
    return dict(c8_count=int((m > 3).sum()), c8_margin=float(np.min(np.abs(m - 3)) / 3), c8_min=float(m[:, 0].min()),
                c8_max=float(m[:, 0].max()), c8_min_closed=float(m[:, 1].min()), c8_max_closed=float(m[:, 1].max()),
                c8_profile_min=float(mp.min()), c8_profile_max=float(mp.max()),
                c8_least_outlet=min(min(r["p"]["outlet"], r["c"]["outlet"]) for r in rows),
                c8_stack_max=mV * max(max(r["p"]["stack"], r["c"]["stack"]) for r in rows),
                c9_rule_min=min(r["rule"] for r in rows), c9_rule_max=max(r["rule"] for r in rows),
                c9_mean_min=min(r["rule_mean"] for r in rows), c9_mean_max=max(r["rule_mean"] for r in rows),
                c9_corner_min=min(r["rule"] / r["c"]["M"] for r in rows), c9_corner_max=max(r["rule"] / r["c"]["M"] for r in rows),
                c19_min=float(cor.min()), c19_max=float(cor.max()), c20_min=min(min(r["corrected_mean"]) for r in rows),
                c20_max=max(max(r["corrected_mean"]) for r in rows), _corners=rows)


def corners_use(ctx, base, opt):
    """The twelve conditions of ``corners`` at the two steam uses of ``USES_EDGE``, both balances."""
    m = [pair(ctx, b, dict(opt.aged), limit=True)["M"] for u in USES_EDGE for T, j in CORNERS
         for b in (replace(base, T_in=T, j_mean=j, use=u), closed(replace(base, T_in=T, j_mean=j, use=u)))]
    return dict(c8_edge_min=min(m), c8_edge_max=max(m))


def scale(ctx, base, opt):
    """What the fresh stack's voltage does when the current rises or the inlet is colder: the scale of the message."""
    out = {}
    for key, change in (("cur", dict(j_mean=base.j_mean * opt.scale_current)), ("in", dict(T_in=base.T_in + opt.scale_inlet))):
        v = []
        for b in (base, closed(base)):
            def rise(n, b=b):
                return ctx.run.stack(replace(b, **change), n).U - ctx.run.stack(b, n).U
            v.append(mV * abs(float(richardson(rise(100), rise(200)))))
        out |= {f"c21_{key}_min": min(v), f"c21_{key}_max": max(v)}
    return out


def ranking(ctx, base, opt):
    """Masking factor when one input group changes by 20 %, down and up, all changes of the same size."""
    RT = R * 1023.0

    def both_E(s, **only):
        k = {}
        if only.get("electrodes", True):
            for e in "ca":
                E = getattr(base, f"E_{e}")
                k |= {f"E_{e}": s * E, f"k_{e}": getattr(base, f"k_{e}") * np.exp((s - 1) * E / RT)}
        if only.get("electrolyte", False):
            k |= dict(E_e=s * base.E_e, sigma_e0=base.sigma_e0 * np.exp((s - 1) * base.E_e / 1023.0))
        return k

    def factor(*names):
        return lambda s: {k: s * getattr(base, k) for k in names}

    changes = {
        "activation energies of both electrodes*": both_E,
        "electrolyte exponent*": lambda s: both_E(s, electrodes=False, electrolyte=True),
        "heat capacity of the cathode gas": factor("f_cp_C"), "heat capacity of the oxygen": factor("f_cp_O"),
        "pre-exponentials of both electrodes": factor("k_c", "k_a"), "electrolyte conductivity": factor("sigma_e0"),
        "conduction in the solids": factor("lam_S", "lam_I"), "gas conductivities": factor("lam_C", "lam_A"),
        "emissivities": factor("eps_S", "eps_I"), "cathode diffusivity": factor("D_eff"),
    }
    rows = {k: [pair(ctx, replace(base, **f(s)), dict(opt.aged))["M"] for s in (0.8, 1.2)] for k, f in changes.items()}
    v = np.array(list(rows.values()))
    return dict(c18_min=float(v.min()), c18_max=float(v.max()), _ranking=rows)


READINGS = {
    "baseline (as printed, entropy + 4.0)": dict(),
    "entropy of NIST": dict(dS_extra=0.0),
    "ratios of Eq. 10 exchanged": dict(ratios="exchanged"),
    "Eq. 10 without the ratios": dict(ratios="none"),
    "one molar mean heat capacity": dict(balance="molar"),
    "closed heat balance": dict(balance="closed"),
    "closed balance and NIST entropy": dict(balance="closed", dS_extra=0.0),
    "gas conductivities halved": dict(lam_C=0.125, lam_A=0.035),
    "no conduction in the solids": dict(lam_S=1e-6, lam_I=1e-6),
    "no radiation": dict(f_rad=0.0),
}


def readings(ctx, base, opt):
    """Score of every reading on the drawn figures, and what it does to the message."""
    rows = {}
    for name, change in READINGS.items():
        c = replace(base, **change)
        s, a, b = law_scores(ctx, c, opt), profile_scores(ctx, c, 5000.0), profile_scores(ctx, c, 7000.0)
        p = pair(ctx, c, dict(opt.aged), limit=True)
        rows[name] = dict(fig34=mV * max(s["fig3"], s["fig4"]), T=max(a["T"], b["T"]), V=max(a["V"], b["V"]), j=max(a["j"], b["j"]),
                          stack=mV * p["stack"], held=mV * p["held"], outlet=p["outlet"], M=p["M"],
                          ratio=voltage_row(ctx, c, opt, held=False)["stack"])
    g = [rows[k] for k in READINGS]
    return dict(r_nist_M=g[1]["M"], r_nist_stack=g[1]["stack"], r_nist_outlet=g[1]["outlet"], r_nist_T=g[1]["T"], r_nist_V=g[1]["V"],
                r_exchanged_M=g[2]["M"], r_exchanged_fig=g[2]["fig34"], r_molar_M=g[4]["M"], r_closed_T=g[5]["T"], r_closed_V=g[5]["V"],
                r_stack_min=min(r["stack"] for r in g), r_stack_max=max(r["stack"] for r in g),
                r_outlet_min=min(r["outlet"] for r in g), r_outlet_max=max(r["outlet"] for r in g),
                r_ratio_min=min(r["ratio"] for r in g), r_ratio_max=max(r["ratio"] for r in g),
                r_M_min=min(r["M"] for r in g), r_M_max=max(r["M"] for r in g), _readings=rows)


# --------------------------------------------------------------------------- R4: the hand rule
def rule_study(ctx, base, opt):
    """The rule against the solved cell: base case in both balances, and a table of cases where it fails."""
    rows = []
    for balance, change in RULE_CASES:
        c = replace(base, **change)
        c = closed(c) if balance == "closed" else c
        small = pair(ctx, c, dict(f_c=opt.small, f_a=opt.small), limit=True)
        half = pair(ctx, c, dict(opt.aged), limit=True)
        beta = [isothermal_voltage(ctx.th, c, t + 0.5) - isothermal_voltage(ctx.th, c, t - 0.5) for t in (c.T_in, small["Tm"])]
        own, kap = small["stack"] / small["outlet"], kappa(ctx.th, c, opt.kappa_oxygen)
        rows.append(dict(balance=balance, j=c.j_mean, T=c.T_in, use=c.use, M=half["M"], M_small=small["M_profile"], theta=small["theta"],
                         theta_half=half["theta"], beta=mV * beta[0], kappa=mV * kap, own=mV * own, rule=rule(beta[0], kap, opt.theta),
                         rule_own=rule(beta[0], own, opt.theta), full=rule(beta[1], own, small["theta"] * opt.theta / 0.5)))
    p, c = rows[0], rows[1]
    th = ctx.th
    return dict(c9_closed_dev=c["rule"] / c["M"] - 1, c9_paper_dev=p["rule_own"] / p["M"] - 1, c9_rule=c["rule"], c9_rule_own=p["rule_own"],
                c9_beta=c["beta"], c9_kappa=c["kappa"], c9_kappa_own=p["own"], c9_full_worst=max(abs(r["full"] / r["M_small"] - 1) for r in rows),
                c9_miss_max=max(r["rule"] / r["M"] for r in rows), c9_miss_min=min(r["rule"] / r["M"] for r in rows),
                c9_printed=1 + (1.36 - 1.03) / 100 * opt.theta / kappa(th, base, opt.kappa_oxygen),
                c9_theta_min=min(r["theta"] for r in rows), c9_theta_max=max(r["theta"] for r in rows), _rule=rows)


def measured(ctx, base, opt):
    """The rule with the resistances measured by Jensen et al. (2007), as Menon et al. (2014) print them."""
    r1, r2 = opt.asr
    e, j, m = measured_rule(ctx.th, r1, r2, cfg=base, constant=opt.constant_resistance)
    edge = [measured_rule(ctx.th, r1 + a, r2 + b, cfg=base, constant=opt.constant_resistance)[2]
            for a in (-0.005, 0.005) for b in (-0.005, 0.005)]
    x_out = base.x_H2 + base.use * (1 - base.x_H2)
    gas = [measured_rule(ctx.th, r1, r2, cfg=base, constant=opt.constant_resistance, x_H2=x, y_O2=y)[2]
           for x in (base.x_H2, 0.5 * (base.x_H2 + x_out)) for y in (1.0,)]
    return dict(c13_M=m, c13_low=min(edge), c13_high=max(edge), c13_j=j, c13_E=e, c13_gas_min=min(gas), c13_gas_max=max(gas))


def closure(ctx, base, opt):
    """Identity of the closed balance: U - U_tn = kappa dT, with each gas at its own outlet temperature."""
    gap = []
    for j in (5000.0, 7000.0):
        c = closed(replace(base, j_mean=j))
        s = ctx.run.stack(c, 100)
        gap.append(s.U - thermoneutral(ctx.th, c) - kappa(ctx.th, c, opt.kappa_oxygen) * s.dT
                   - (ctx.th.c_O2 / (4 * F) * (s.dT_A - s.dT) if opt.kappa_oxygen else 0.0))
    return dict(c10_gap=max(map(abs, gap)))


# --------------------------------------------------------------------------- R5: where it ends
def factor(ctx, cfg, opt, n=100, limit=False):
    """Masking factor of a pair on one grid, or extrapolated from 100 and 200 cells."""
    new, run = aged(cfg, opt), ctx.run

    def at(m):
        return np.array([run.twin(new, m).U - run.twin(cfg, m).U, run.stack(new, m).U - run.stack(cfg, m).U])

    r = richardson(at(100), at(200)) if limit else at(n)
    return float(r[0] / r[1])


def one_root(f, lo, hi, n_scan):
    found = find_roots(f, lo, hi, n_scan=n_scan, log=True, xtol=1e-4)
    if len(found["roots"]) != 1 or found["failed"]:
        raise ValueError(f"expected one root: {found['message']}")
    return float(found["roots"][0])


def ends(ctx, base, opt):
    """Heat loss and sweep air at which the masking factor is 2; radiation to a furnace wall; colder inlets."""
    c = closed(base)
    h2 = one_root(lambda h: factor(ctx, replace(base, h_loss=h), opt, limit=True) - 2, 1.0, 200.0, 7)
    air2 = one_root(lambda a: factor(ctx, replace(c, air=a), opt, limit=True) - 2, 0.5, 30.0, 6)
    h_rad = [0.0 if opt.no_loss else 4 * e * SIGMA * 1023.0**3 for e in opt.furnace_eps]
    m_rad = [factor(ctx, replace(base, h_loss=h), opt, limit=True) for h in h_rad]
    hs, airs = (0.0, 1.0, 3.0, 10.0, 30.0, 100.0), (0.0, 0.5, 1.0, 2.0, 4.0, 8.5)
    return dict(c11_h=h2, c11_air=air2, c11_h_low=h_rad[0], c11_h_high=h_rad[1], c11_M_low=m_rad[0], c11_M_high=m_rad[1],
                _h=[(h, pair(ctx, replace(base, h_loss=h), dict(opt.aged), limit=True)) for h in hs],
                _air=[(a, pair(ctx, replace(c, air=a), dict(opt.aged), limit=True)) for a in airs])


def inlets(ctx, base, opt):
    """Outlet temperature against the inlet temperature at constant current and steam use."""
    def rise(T):
        c = replace(base, T_in=T)
        return 2 * ctx.run.stack(c, 100).dT - ctx.run.stack(c, 50).dT      # first-order scheme, extrapolated
    T_out = [T + rise(T) for T in INLETS]
    return dict(c12_fall=float(min(-np.diff(T_out))), c12_cold=T_out[0], c12_hot=T_out[-1], _T_out=T_out)


def constant_voltage(ctx, base, opt):
    """Current of the aged cell over the fresh current when each cell keeps its own fresh voltage."""
    rows = []
    for change in FIVE:
        c = closed(replace(base, **change))
        rows.append(voltage_row(ctx, c, opt))
    p, air = voltage_row(ctx, base, opt), voltage_row(ctx, closed(replace(base, air=opt.air_ratio)), opt)
    kept = replace(opt, voltage_hold=opt.feed_hold)
    fives = [voltage_row(ctx, closed(replace(base, **change)), kept) for change in FIVE]
    feed = fives[0]
    return dict(c17_gap=max(abs(r["stack"] - r["held"]) for r in rows), c17_stack=p["stack"], c17_stack_closed=rows[0]["stack"],
                c17_held=rows[0]["held"], c17_current=p["stack"] * base.j_mean, c17_feed=feed["stack"], c17_air=air["stack"],
                c17_shift=max(abs(r["shift"]) for r in rows), c17_max=max(r["stack"] for r in rows), c17_min=min(r["stack"] for r in rows),
                c22_feed_min=min(r["stack"] for r in fives), c22_feed_max=max(r["stack"] for r in fives),
                c22_held_min=min(r["held"] for r in fives), c22_held_max=max(r["held"] for r in fives), air_ratio=opt.air_ratio,
                _voltage=rows, _voltage_feed=feed, _voltage_paper=p, _voltage_air=air)


def voltage_row(ctx, c, opt, held=True):
    """One cell at constant voltage; ``stack`` and ``held`` are current ratios, ``shift`` the outlet's change."""
    run, new = ctx.run, aged(c, opt)
    a = run.stack(c, 100)
    if opt.hold_current:
        js, cs = c.j_mean, new
    else:
        js, cs = current_at_voltage(run, new, a.U, hold=opt.voltage_hold, hi=1.2)
    jh = current_at_voltage(run, new, run.twin(c, 100).U, twin=True, hold=opt.voltage_hold, hi=1.2)[0] if held else np.nan
    return dict(j=c.j_mean, T=c.T_in, U=a.U, stack=js / c.j_mean, held=jh / c.j_mean, dT=a.dT, shift=run.stack(cs, 100).dT - a.dT)


# --------------------------------------------------------------------------- validation
ROUTES = {"paper": dict(), "paper_aged": HALVED, "paper_7000": dict(j_mean=7000.0), "closed": dict(balance="closed")}


def grids(ctx, base, opt):
    """Observed orders of voltage and outlet temperature, and the gap to the solve_bvp route."""
    orders, errors, gU, gT, floor = [], [], [], [], []
    for tag, change in ROUTES.items():
        c = replace(base, **(change | dict(opt.route)))

        def f(n, c=c):
            s = ctx.run.stack(c, n)
            return np.array([s.U, s.dT / 100])

        orders.append([observed_orders(lambda n, k=k: f(n)[k], (50, 100, 200))["orders"][-1] for k in (0, 1)])
        v = np.array([f(n) for n in (100, 200)])
        lim = richardson(*v)
        if ctx.check:
            ref = np.array([ctx.check[f"{tag}_U"], ctx.check[f"{tag}_dT"] / 100])
            errors.append(np.log2(np.abs((v[0] - ref) / (v[1] - ref))))
            gU.append(abs(lim[0] - ref[0]))
            gT.append(100 * abs(lim[1] - ref[1]))
        floor.append(np.min(np.abs(v[1] - v[0])))
    held = richardson(*(ctx.run.twin(base, n, T=base.T_in + opt.twin_T).U for n in (100, 200)))
    return dict(c14_min=float(np.min(orders)), c14_max=float(np.max(orders)), c14_floor=float(min(floor)) / 1e-9,
                c14_err_min=float(np.min(errors)), c14_err_max=float(np.max(errors)),
                c15_U=float(max(gU)), c15_T=float(max(gT)), c15_held=abs(float(held) - isothermal_voltage(ctx.th, base)),
                _orders=orders, _err=errors)


def jacobian(ctx, base, opt, n=10):
    """Worst relative mismatch of the Jacobian with central differences, away from the solution."""
    worst = 0.0
    for c, T in ((base, None), (replace(base, balance="molar"), None), (closed(base), None), (closed(replace(base, air=2.0, h_loss=5.0)), None), (base, 1023.0)):
        cell = Cell(ctx.th, c, n, T)
        z = cell.guess()
        z = z * (1 + 0.02 * np.sin(np.arange(z.size))) + 0.01 * np.cos(np.arange(z.size))
        fun = cell.residual if not opt.route else (lambda x, c=cell: (c.residual(x)[0], 1.001 * c.residual(x)[1]))
        worst = max(worst, check_jacobian(fun, z)["max_rel_error"])
    return dict(jac_error=worst)


def restarts(ctx, base, opt):
    """Restarts of Newton's iteration for the four cells of ``ROUTES`` from the starting guess of ``base``."""
    run = Runner(ctx.th)
    for change in ROUTES.values():
        for n in (100, 200):
            run.stack(replace(base, **change), n)
    return dict(c16_restarts=len(run.restarts))


NEW_CASE = dict(current=6500.0, T_in=1000.0, use=0.75)


def reuse(ctx, base, opt):
    """The two reuse functions on a case that the page has not solved: another current, inlet and steam use."""
    run, old = ctx.run, aged(base, opt)
    a, b = stack_and_twin(run, base, **NEW_CASE), stack_and_twin(run, old, **NEW_CASE)
    rise = {k: b[k]["voltage_V"] - a[k]["voltage_V"] for k in a}
    v = stack_and_twin(run, old, voltage=a["stack"]["voltage_V"], T_in=NEW_CASE["T_in"], use=NEW_CASE["use"])
    r = hand_rule(run, base, **NEW_CASE, theta=opt.theta)
    return dict(reuse_stack=mV * rise["stack"], reuse_held=mV * rise["held cell"], reuse_M=rise["held cell"] / rise["stack"],
                reuse_rule=r["M"], reuse_outlet=b["stack"]["outlet_K"] - a["stack"]["outlet_K"], reuse_current=v["stack"]["current_A_m2"],
                _fresh=a, _aged=b, _voltage_mode=v)


STUDIES = dict(electro=electro, published=published, drawn=drawn, headline=headline, layers=layers, corners=corners, corners_use=corners_use,
               scale=scale, ranking=ranking,
               readings=readings, hand_rule=rule_study, measured=measured, closure=closure, ends=ends, inlets=inlets,
               constant_voltage=constant_voltage, grids=grids, jacobian=jacobian, restarts=restarts, reuse=reuse)


def compute(ctx, base=BASE, opt=Options(), only=None):
    """Results of the named studies as one dictionary (keys with a leading underscore hold tables)."""
    out = {}
    for name in only or STUDIES:
        out |= STUDIES[name](ctx, base, opt)
    return out


def check_rows(ctx):
    """Every row of data/check_values.csv from the page's own functions."""
    th, run, B = ctx.th, ctx.run, BASE
    A = replace(B, **HALVED)

    def lim(f):
        return float(richardson(f(100), f(200)))

    out = {"cp_H2_1023": th.c_H2, "cp_H2O_1023": th.c_H2O, "cp_O2_1023": th.c_O2, "dH_1023": th.dH, "dS_1023_nist": th.dS}
    nist = replace(B, dS_extra=0.0)
    out |= {"U0_1023_nist": th.U0(nist, 1023.0), "Utn_1023": thermoneutral(th, B)}
    out |= {f"fig3_5000_{k}": v for k, v in zip(("rev", "ohm", "conc", "cathode", "anode"), voltage_parts(th, B, 5000.0, 1023.0, 0.1))}
    out |= {"fig3_7000_total": voltage(th, B, 7000.0, 1023.0, 0.1), "fig4_973_total": voltage(th, B, 5000.0, 973.0, 0.1),
            "fig4_1073_total": voltage(th, B, 5000.0, 1073.0, 0.1), "fig3_5000_total_nist": voltage(th, nist, 5000.0, 1023.0, 0.1)}
    held = {k: lim(lambda n, c=c: run.twin(c, n).U) for k, c in
            dict(iso_U_5000=B, iso_U_5000_aged=A, iso_U_7000=replace(B, j_mean=7000.0), iso_U_5000_Rel2=replace(B, f_e=2.0)).items()}
    out |= held
    rise = held["iso_U_5000_aged"] - held["iso_U_5000"]
    beta = lim(lambda n: run.twin(B, n, T=1023.5).U - run.twin(B, n, T=1022.5).U)
    out |= {"iso_rise_aged": rise, "beta_5000": beta}
    S = {}
    for tag, c in dict(paper=B, paper_aged=A, paper_7000=replace(B, j_mean=7000.0), paper_Rel2=replace(B, f_e=2.0), nist=nist,
                       h10=replace(B, h_loss=10.0), h10_aged=replace(A, h_loss=10.0), closed=closed(B), closed_aged=closed(A)).items():
        U, dT = lim(lambda n: run.stack(c, n).U), lim(lambda n: run.stack(c, n).dT)
        e = richardson(run.stack(c, 100).ends(), run.stack(c, 200).ends())
        S[tag] = (U, dT, e)
        out |= {f"{tag}_U": U, f"{tag}_dT": dT, f"{tag}_jL": e[3]}
    out |= {"paper_TS0": S["paper"][2][0], "paper_j0": S["paper"][2][1]}
    kap = kappa(th)
    out |= {"kappa": kap, "rule": rule(beta, kap), "rule_printed_text": rule((1.36 - 1.03) / 100, kap),
            "rule_h10": rule(beta, kap, loss=10.0 / 5000.0)}
    for t in ("paper", "h10", "closed"):
        a, b = S[t], S[f"{t}_aged"]
        out |= {f"M_{t}": rise / (b[0] - a[0]), f"stack_rise_{t}": b[0] - a[0], f"outlet_rise_{t}": b[1] - a[1]}
    out |= {"M_Rel2": (held["iso_U_5000_Rel2"] - held["iso_U_5000"]) / (S["paper_Rel2"][0] - S["paper"][0]),
            "ratio_5000_7000": (held["iso_U_7000"] - held["iso_U_5000"]) / (S["paper_7000"][0] - S["paper"][0])}
    e, j, m = measured_rule(th, 0.55, 0.26)
    out |= {"jensen_E_over_R": e, "jensen_j_thermoneutral": j, "jensen_M": m, "jensen_M_low": measured_rule(th, 0.545, 0.265)[2],
            "jensen_M_high": measured_rule(th, 0.555, 0.255)[2], "jensen_M_1123": measured_rule(th, 0.55, 0.26, T=1123.15)[2]}
    return {k: float(v) for k, v in out.items()}

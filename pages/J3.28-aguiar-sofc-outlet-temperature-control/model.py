"""Dynamic one-dimensional solid oxide fuel cell of Aguiar, Adjiman and Brandon (2004, 2005) and its controller.

Fuel and air flow side by side (co-flow) over a cell plate and an interconnect plate. The gases are
quasi-steady, the two plates store heat, one voltage holds along the cell. SI units, unless a docstring says
otherwise: current density in A/m2, temperature in K, length in m.

* ``Config``, ``Thermo``, ``Cell``: the cell, its finite volumes and its residual with Jacobian;
* ``Runner``: steady states by continuation, with a cache and a count of the restarts;
* ``Linear``, ``Controller``: the linearised cell, the loop and their eigenvalues;
* ``march``: time runs with BDF2;
* ``reuse_*``, ``conduction_number``: the functions meant for another cell, with checks of their inputs;
* ``Options`` and the studies: the page's results as functions of one set of options, for the break table.
"""

from dataclasses import dataclass, fields, replace
from functools import lru_cache

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from pymrm import (NumJac, construct_boundary_value_matrices, construct_convflux_upwind, construct_div,
                   construct_grad, newton)
from pymrm.checks import find_roots, observed_orders

F = 96485.33212              # C/mol
R = 8.31446261815324         # J/(mol K)
SIGMA = 5.670374419e-8       # W/(m2 K4)
BAR = 1e5                    # Pa
T_REF, DT = 1023.0, 100.0    # temperature unknowns are (T - T_REF)/DT
AIR = 10.0                   # the air-ratio unknown is lam/AIR
O2 = 0.21                    # mole fraction of oxygen in the air feed (Table 7)
TF, TA, Q, M, TP, TI, J = range(7)                       # fields
U_, A_, D_TF, D_TA, D_Q, D_M, D_C = range(7, 14)         # further inputs of the local laws
N_FIELD, N_IN, N_OUT = 7, 14, 8
LHV = {"CH4": 802.3e3, "H2": 241.8e3, "CO": 283.0e3}     # J/mol, handbook values (not printed)


@dataclass(frozen=True)
class Config:
    """One cell and one operating point. Defaults: Tables 5 and 7 of part I with the air ratio of part II."""

    j_mean: float = 5000.0      # mean current density, A/m2
    air: float = 8.93           # air ratio: oxygen fed per oxygen needed for the current (part II, p. 141)
    use: float = 0.75           # fuel utilisation
    upstream: float = 0.10      # fraction of the methane reformed before the cell
    T_fuel: float = 1023.0      # fuel inlet, K
    T_air: float = 1023.0       # air inlet, K
    P: float = 1.0              # bar
    L: float = 0.4              # cell length, m
    W: float = 0.1              # cell width, m
    h: float = 1e-3             # height of both channels, m
    t_anode: float = 500e-6     # m
    t_cathode: float = 50e-6    # m
    t_electrolyte: float = 20e-6  # m
    t_I: float = 500e-6         # interconnect, m
    s_anode: float = 80e3       # 1/(ohm m)
    s_cathode: float = 8.4e3    # 1/(ohm m)
    s_el: float = 33.4e3        # electrolyte: s_el exp(-T_el/T), 1/(ohm m)
    T_el: float = 10.3e3        # K
    rc_P: float = 5900 * 500.0  # density times heat capacity of the cell plate, J/(m3 K)
    rc_I: float = 8000 * 500.0  # the same of the interconnect
    lam_P: float = 2.0          # conductivity of the cell plate, W/(m K)
    lam_I: float = 25.0         # conductivity of the interconnect, W/(m K)
    eps_P: float = 0.8
    eps_I: float = 0.1
    Nu: float = 3.09
    D_anode: float = 3.66e-5    # m2/s
    D_cathode: float = 1.37e-5  # m2/s
    k_anode: float = 6.54e11    # 1/(ohm m2), Table 5
    k_cathode: float = 2.35e11
    E_anode: float = 140e3      # J/mol
    E_cathode: float = 137e3
    k0: float = 4274.0          # reforming, mol/(s m2 bar), p. 124
    E_ref: float = 82e3         # J/mol
    lam_fuel: float = 0.15      # gas conductivities, W/(m K): CHOSEN, not printed
    lam_air: float = 0.07
    pressure: str = "CRT"       # partial pressures: "CRT" (p = C R T at the inlet velocity) or "yP"
    balance: str = "paper"      # "paper"; "closed" (local flows and heat capacities, y P); "reversible"
    dS_extra: float = 0.0       # added to the entropy of the cell reaction, J/(mol K)
    scheme: str = "upwind"      # gas streams: "upwind" (first order) or "box" (second order)
    conduct: float = 1.0        # factor on the conduction along both plates

    @property
    def t_P(self):
        """Thickness of the cell plate, m (Eq. 18)."""
        return self.t_anode + self.t_electrolyte + self.t_cathode


BASE = Config()


# --------------------------------------------------------------------------- thermochemistry
SPECIES = ("CH4", "H2O", "CO", "H2", "CO2", "O2", "N2")
STEPS = {"reform": dict(CH4=-1, H2O=-1, CO=1, H2=3), "shift": dict(CO=-1, H2O=-1, CO2=1, H2=1),
         "cell": dict(H2=-1, O2=-0.5, H2O=1)}


class Thermo:
    """Heat capacity, enthalpy and entropy from Shomate rows: one coefficient vector per species or reaction."""

    def __init__(self, table, h2_low=False):
        """``table``: columns species, T_min_K, T_max_K, A..G. ``h2_low``: hydrogen from its 298-1000 K row."""
        at = {s: 1023.0 for s in SPECIES}
        if h2_low:
            at["H2"] = 900.0
        self.c = {}
        for s in SPECIES:
            row = table[(table.species == s) & (table.T_min_K <= at[s]) & (table.T_max_K > at[s])]
            self.c[s] = np.array([float(row[k].iloc[0]) for k in "ABCDEFG"])
        for name, nu in STEPS.items():
            self.c[name] = sum(n * self.c[s] for s, n in nu.items())

    def cp(self, s, T):
        """Heat capacity, J/(mol K)."""
        a, b, c, d, e = self.c[s][:5]
        t = T * 1e-3
        return a + t * (b + t * (c + t * d)) + e / t**2

    def H(self, s, T):
        """Enthalpy (of a reaction: its change), J/mol."""
        a, b, c, d, e, f = self.c[s][:6]
        t = T * 1e-3
        return 1e3 * (t * (a + t * (b / 2 + t * (c / 3 + t * d / 4))) - e / t + f)

    def S(self, s, T):
        """Entropy at 1 bar, J/(mol K)."""
        a, b, c, d, e, _, g = self.c[s]
        t = T * 1e-3
        return a * np.log(t) + t * (b + t * (c / 2 + t * d / 3)) - e / (2 * t * t) + g

    def K(self, s, T):
        """Equilibrium constant (pressures in bar)."""
        return np.exp(self.S(s, T) / R - self.H(s, T) / (R * T))

    def U0(self, T, dS_extra=0.0):
        """Standard potential of the cell reaction, V."""
        return -(self.H("cell", T) - T * (self.S("cell", T) + dS_extra)) / (2 * F)


def composition(th, methane, oxygen, T):
    """Fuel gas in mol per mol carbon with the shift reaction at equilibrium (part I, Eq. 10).

    ``methane``: mol CH4 left, ``oxygen``: mol O taken up from the cell, both per mol carbon; steam/carbon 2.
    """
    a = 1 - methane                                   # carbon in CO and CO2
    h, w = 3 * a - oxygen, 2 - a + oxygen             # H2 and H2O before the shift
    K = th.K("shift", T)
    b = h + K * (a + w)
    co2 = 2 * K * a * w / (b + np.sqrt(b * b + 4 * (1 - K) * K * a * w))
    return {"CH4": methane, "H2O": w - co2, "CO": a - co2, "H2": h + co2, "CO2": co2}


def voltage_parts(th, cfg, j, T, p_H2, p_H2O, p_O2):  # codehealth: allow params -- the arguments of a published local law
    """Open-circuit voltage and the five losses (V) at current density ``j`` (part I, Eqs. 22 to 37); bar, K."""
    b = R * T / F
    d = R * T * cfg.t_anode * j / (2 * F * cfg.D_anode) / BAR
    a1, b1 = 1 - d / p_H2, 1 + d / p_H2O
    ocv = th.U0(T, cfg.dS_extra) + b / 2 * np.log(p_H2 * np.sqrt(p_O2) / p_H2O)
    ohmic = j * (cfg.t_anode / cfg.s_anode + cfg.t_electrolyte / (cfg.s_el * np.exp(-cfg.T_el / T))
                 + cfg.t_cathode / cfg.s_cathode)
    p_tpb = cfg.P - (cfg.P - p_O2) * np.exp(R * T * cfg.t_cathode * j / (4 * F * cfg.D_cathode * cfg.P * BAR))
    y = j / (b / 2 * cfg.k_anode * np.exp(-cfg.E_anode / (R * T)))
    act_a = b * np.log((y + np.sqrt(y * y + 4 * a1 * b1)) / (2 * a1))
    act_c = b * np.arcsinh(j / (b * cfg.k_cathode * np.exp(-cfg.E_cathode / (R * T))))
    return {"open circuit": ocv, "ohmic": ohmic, "conc anode": b / 2 * np.log(b1 / a1),
            "conc cathode": b / 4 * np.log(p_O2 / p_tpb), "act anode": act_a, "act cathode": act_c}


def voltage(th, cfg, j, T, p_H2, p_H2O, p_O2):  # codehealth: allow params -- the arguments of a published local law
    """Local voltage (V), part I, Eq. 23."""
    p = voltage_parts(th, cfg, j, T, p_H2, p_H2O, p_O2)
    return 2 * p["open circuit"] - sum(p.values())


# --------------------------------------------------------------------------- finite volumes
def pick(n, rows, cols, entries):
    """Constant coupling of the last axis, the same in every cell."""
    m = np.zeros((rows, cols))
    for i, k, v in entries:
        m[i, k] = v
    return sp.kron(sp.eye_array(n, format="csc"), sp.csc_array(m), format="csc")


def one_row(size, entries):
    """One sparse row of the given size with ``entries`` as ``{column: value}``."""
    row = np.zeros((1, size))
    for i, v in entries.items():
        row[0, i] = v
    return sp.csc_array(row)


@lru_cache(maxsize=16)
def operators(n, scheme):
    """Constant operators on ``n`` equal cells of 0 <= x/L <= 1."""
    shp, x_f = (n, 1), np.linspace(0, 1, n + 1)
    x_c = 0.5 * (x_f[1:] + x_f[:-1])
    # gases, inlet x = 0: the value is given (d = 1 multiplies it); outlet: pure outflow
    up, up_in, _ = construct_convflux_upwind(shp, x_f, x_c, ({"a": 0, "b": 1, "d": 1}, {"outflow": True}),
                                             v=1.0, shapes_d=((1, 1), None))
    div = construct_div(shp, x_f, nu=0)                  # nu = 0: Cartesian
    no_flux = {"a": 1, "b": 0, "d": 0}                   # part I, Eqs. 19, 21: dT/dx = 0 at both ends
    grad, _ = construct_grad(shp, x_f, x_c, (no_flux, no_flux))
    conv, conv_in = div @ up, (div @ up_in).toarray().ravel()
    end = construct_boundary_value_matrices(shp, x_f, x_c, no_flux, bound_id=1)[0]
    # inputs of the local laws: fields, voltage, air ratio, gradients of the four transported fields
    gases = (TF, TA, Q, M)
    lift = pick(n, N_IN, N_FIELD, [(k, k, 1.0) for k in range(N_FIELD)])
    slope = sum(pick(n, N_IN, 1, [(g, 0, 1.0)]) @ conv @ pick(n, 1, N_FIELD, [(0, k, 1.0)])
                for g, k in zip((D_TF, D_TA, D_Q, D_M), gases))
    lift = lift + slope
    first = np.eye(n, 1).ravel()
    inlet = {g: np.kron(conv_in, np.eye(N_IN)[g]) for g in (D_TF, D_TA, D_Q, D_M)}
    if scheme == "box":                                  # local laws at the mean of the two faces of a cell
        back = sp.diags_array(np.ones(n - 1), offsets=-1, shape=(n, n), format="csc")
        half = 0.5 * (back - sp.eye_array(n, format="csc"))
        for g, k in zip((D_TF, D_TA, D_Q, D_M), gases):
            lift = lift + pick(n, N_IN, 1, [(k, 0, 1.0)]) @ half @ pick(n, 1, N_FIELD, [(0, k, 1.0)])
            inlet[g] = inlet[g] + 0.5 * np.kron(first, np.eye(N_IN)[k])
    ones = sp.csc_array(np.ones((n, 1)))
    cols = [pick(n, N_IN, 1, [(k, 0, 1.0)]) @ ones for k in (U_, A_)]
    lift = sp.hstack([lift] + cols, format="csc")
    return dict(x_f=x_f, x_c=x_c, conv=conv, conv_in=conv_in, lap=div @ grad, grad=grad, end=end, lift=lift,
                inlet=inlet, to_c=pick(n, N_IN, 1, [(D_C, 0, 1.0)]),
                shift_in=pick(n, 3, N_FIELD, [(0, TF, 1.0), (1, Q, 1.0), (2, M, 1.0)]),
                out=pick(n, N_FIELD, N_OUT, [(k, k, 1.0) for k in range(N_FIELD)]),
                volts=pick(n, 1, N_OUT, [(0, 7, 1.0)]),
                field=[pick(n, 1, N_FIELD, [(0, k, 1.0)]) for k in range(N_FIELD)],
                jac_shift=NumJac(shape_in=(n, 3), shape_out=(n, 1)),
                jac_local=NumJac(shape_in=(n, N_IN), shape_out=(n, N_OUT)))


class Cell:
    """The cell on ``n`` equal finite volumes.

    Unknown vector: per volume (T_fuel, T_air, q, m, T_plate, T_I, j) in scaled form, then the voltage and the
    air ratio divided by ``AIR``. ``q`` is the share of the current collected up to x, ``m`` the methane left per
    methane fed, ``T_plate`` the cell plate, ``T_I`` the interconnect. The heat rows are divided by the mean
    current density (V). ``frozen``: a given profile of j; the voltage is then the current-weighted mean of the
    local voltages.
    """

    def __init__(self, th, cfg, n=100, frozen=None):
        self.th, self.cfg, self.n, self.op = th, cfg, n, operators(n, cfg.scheme)
        self.k = n * N_FIELD
        self.frozen = None if frozen is None else np.asarray(frozen) / np.mean(frozen)
        self.N_C = cfg.j_mean * cfg.L / (8 * F * cfg.use)            # mol carbon/(s m), part I Eq. 38
        self.feed = composition(th, 1 - cfg.upstream, 0.0, cfg.T_fuel)
        self.n_feed = sum(self.feed.values())                        # mol per mol carbon
        self.c_fuel = sum(v * th.cp(s, cfg.T_fuel) for s, v in self.feed.items())    # J/(K mol C)
        self.c_air = O2 * th.cp("O2", cfg.T_air) + (1 - O2) * th.cp("N2", cfg.T_air)
        d_h = 2 * cfg.W * cfg.h / (cfg.W + cfg.h)                    # Eqs. 11, 12
        self.k_f, self.k_a = cfg.Nu * cfg.lam_fuel / d_h, cfg.Nu * cfg.lam_air / d_h
        self.rad = SIGMA / (1 / cfg.eps_I + 1 / cfg.eps_P - 1)
        inlet = self.op["inlet"]
        self.v0 = ((cfg.T_fuel - T_REF) / DT * inlet[D_TF] + (cfg.T_air - T_REF) / DT * inlet[D_TA] + inlet[D_M])
        self.v0 = self.v0 + np.kron(self.op["conv_in"], np.eye(N_IN)[D_C]) * self.feed["CO2"]
        s = cfg.conduct * DT / (cfg.L**2 * cfg.j_mean)
        f = self.op["field"]
        self.cond = sp.csc_array(-s * (cfg.lam_P * cfg.t_P * (f[TP].T @ self.op["lap"] @ f[TP])
                                       + cfg.lam_I * cfg.t_I * (f[TI].T @ self.op["lap"] @ f[TI])))
        self.mass = np.zeros(self.k + 2)                             # V s, heat stored by the two plates
        self.mass[TP:self.k:N_FIELD] = cfg.rc_P * cfg.t_P * DT / cfg.j_mean
        self.mass[TI:self.k:N_FIELD] = cfg.rc_I * cfg.t_I * DT / cfg.j_mean

    # ---- local laws
    def pressures(self, gas, q, T_f, T_a, lam):
        """Partial pressures (bar) of the fuel species and of oxygen."""
        cfg = self.cfg
        if cfg.balance == "paper" and cfg.pressure == "CRT":         # concentration at the inlet velocity
            scale = cfg.P / self.n_feed * T_f / cfg.T_fuel
            return {s: v * scale for s, v in gas.items()}, cfg.P * O2 * (1 - q / lam) * T_a / cfg.T_air
        total = sum(gas.values())
        return {s: cfg.P * v / total for s, v in gas.items()}, cfg.P * O2 * (1 - q / lam) / (1 - O2 * q / lam)

    def local(self, v):
        """Seven local residuals (heat rows in V) and the local voltage, for the inputs of ``operators``."""
        cfg, th, jm = self.cfg, self.th, self.cfg.j_mean
        T_f, T_a, T_p, T_i = (T_REF + DT * v[..., k] for k in (TF, TA, TP, TI))
        q, m, j, U, lam = v[..., Q], v[..., M], v[..., J] * jm, v[..., U_], v[..., A_] * AIR
        N_a = lam * jm * cfg.L / (4 * F) / O2                        # mol air/(s m), Eq. 39
        gas = composition(th, (1 - cfg.upstream) * m, 4 * cfg.use * q, T_f)
        p, p_O2 = self.pressures(gas, q, T_f, T_a, lam)
        drive = p["CH4"]
        if cfg.balance == "reversible":
            drive = drive - p["CO"] * p["H2"]**3 / (p["H2O"] * th.K("reform", T_f))
        rate = cfg.k0 * drive * np.exp(-cfg.E_ref / (R * T_f))       # Eq. 7, mol/(m2 s)
        shift = self.N_C / cfg.L * v[..., D_C]
        r = j / (2 * F)                                              # Eq. 1
        to_f = self.k_f * (T_p + T_i - 2 * T_f) - th.H("reform", T_f) * rate - th.H("shift", T_f) * shift
        to_a = self.k_a * (T_p + T_i - 2 * T_a)
        if cfg.balance == "paper":                                   # inlet heat capacities and flows, p. 128
            c_f, c_a = self.N_C * self.c_fuel, N_a * self.c_air
            heat = -th.H("cell", T_p) * r - j * U
        else:                                                        # each species carries its enthalpy
            c_f = self.N_C * sum(x * th.cp(s, T_f) for s, x in gas.items())
            c_a = O2 * N_a * (1 - q / lam) * th.cp("O2", T_a) + (1 - O2) * N_a * th.cp("N2", T_a)
            to_f = to_f + r * (th.H("H2O", T_p) - th.H("H2O", T_f))
            heat = r * (th.H("H2", T_f) + 0.5 * th.H("O2", T_a) - th.H("H2O", T_p)) - j * U
        rad = self.rad * (T_i**4 - T_p**4)
        V = voltage(th, cfg, j, T_p, p["H2"], p["H2O"], p_O2)
        out = np.empty(v.shape[:-1] + (N_OUT,))
        out[..., TF] = (c_f * DT * v[..., D_TF] / cfg.L - to_f) / jm                                    # Eq. 13
        out[..., TA] = (c_a * DT * v[..., D_TA] / cfg.L - to_a) / jm                                    # Eq. 15
        out[..., Q] = v[..., D_Q] - v[..., J]                                                          # charge
        out[..., M] = v[..., D_M] + rate * cfg.L / ((1 - cfg.upstream) * self.N_C)                      # Eq. 2
        out[..., TP] = (self.k_f * (T_p - T_f) + self.k_a * (T_p - T_a) - heat - rad) / jm              # Eq. 17
        out[..., TI] = (self.k_f * (T_i - T_f) + self.k_a * (T_i - T_a) + rad) / jm                     # Eq. 20
        out[..., J] = V - U                                                                             # Eq. 23
        out[..., 7] = V
        self.seen = dict(heat=heat, to_plates=-to_a, reform=th.H("reform", T_f) * rate, p=p, p_O2=p_O2, T_p=T_p,
                         j=j, gas=gas)
        return out

    def residual(self, z, last=None, jacobian=True):
        """Steady residual and Jacobian. ``last``: ``("air", lam)``, ``("outlet", K)`` or ``("law", a, b)`` for
        an air ratio ``a + b T`` clipped nowhere, with T the fuel outlet temperature in K."""
        n, op, k = self.n, self.op, self.k
        last = last or ("air", self.cfg.air)
        with np.errstate(all="ignore"):                              # newton shortens a step that is not finite
            v = op["lift"] @ z + self.v0
            w = (op["shift_in"] @ z[:k]).reshape(n, 3)

            def co2(s):
                return composition(self.th, (1 - self.cfg.upstream) * s[..., 2], 4 * self.cfg.use * s[..., 1],
                                   T_REF + DT * s[..., 0])["CO2"][..., None]
            c, Jc = op["jac_shift"](co2, w)
            v = (v + op["to_c"] @ (op["conv"] @ c.ravel())).reshape(n, N_IN)
            g, Jg = op["jac_local"](self.local, v)
        res = op["out"] @ g.ravel() + self.cond @ z[:k]
        T_out = T_REF + DT * z[(n - 1) * N_FIELD + TF]
        if self.frozen is None:
            row_U, tail = None, z[(n - 1) * N_FIELD + Q] - 1.0       # the whole current: q(L) = 1
        else:
            res[J::N_FIELD] = z[J:k:N_FIELD] - self.frozen
            row_U = self.frozen / n
            tail = row_U @ g[:, 7] - z[k]
        kind = last[0]
        end = {"air": lambda: z[k + 1] - last[1] / AIR, "outlet": lambda: (T_out - last[1]) / DT,
               "law": lambda: z[k + 1] - (last[1] + last[2] * T_out) / AIR}[kind]()
        res = np.concatenate([res, [tail, end]])
        if not jacobian:
            return res, None
        dc = op["to_c"] @ op["conv"] @ Jc @ op["shift_in"]
        dv = op["lift"] + sp.hstack([dc, sp.csc_array((n * N_IN, 2))], format="csc")
        dg = sp.csc_array(Jg) @ dv
        jac = op["out"] @ dg + sp.hstack([self.cond, sp.csc_array((k, 2))], format="csc")
        i_T, i_q = (n - 1) * N_FIELD + TF, (n - 1) * N_FIELD + Q
        if self.frozen is None:
            row1 = one_row(k + 2, {i_q: 1.0})
        else:
            keep = np.ones(k)
            keep[J::N_FIELD] = 0
            jac = sp.diags_array(keep, format="csc") @ jac + sp.hstack(
                [sp.diags_array(1 - keep, format="csc"), sp.csc_array((k, 2))], format="csc")
            row1 = sp.csc_array(row_U.reshape(1, -1)) @ (op["volts"] @ dg) - one_row(k + 2, {k: 1.0})
        e_T, e_a = {"air": (0.0, 1.0), "outlet": (1.0, 0.0), "law": (-last[-1] * DT / AIR, 1.0)}[kind]
        row2 = one_row(k + 2, {i_T: e_T, k + 1: e_a})
        return res, sp.vstack([jac, sp.csc_array(row1), row2], format="csc")

    # ---- solving
    def guess(self, U=0.7):
        """A first guess for a load near 0.5 A/cm2: straight temperature profiles, uniform current."""
        x = self.op["x_c"]
        u = np.zeros((self.n, N_FIELD))
        T = 0.6 * x - 0.2 + (min(self.cfg.T_fuel, self.cfg.T_air) - T_REF) / DT
        u[:, [TF, TA, TP, TI]] = T[:, None]
        u[:, Q], u[:, M], u[:, J] = x, np.exp(-4 * x), 1.0
        return np.concatenate([u.ravel(), [U, self.cfg.air / AIR]])

    def solve(self, z, last=None, maxfev=30):
        """Steady state from the start ``z``; raises RuntimeError when newton does not converge."""
        try:
            sol = newton(lambda y: self.residual(y, last), z, tol=1e-9, maxfev=maxfev, damping="monotone",
                         stagnation=True)
        except (ArithmeticError, RuntimeError, ValueError) as err:
            raise RuntimeError(str(err)) from err
        if not sol.success or sol.x[J:self.k:N_FIELD].min() <= 0:
            raise RuntimeError(sol.message)
        return State(self, sol.x)


@dataclass
class State:
    """A solved state: ``z`` and the quantities the page prints."""

    cell: Cell
    z: np.ndarray

    def __post_init__(self):
        c, u = self.cell, self.z[:-2].reshape(-1, N_FIELD)
        self.x = c.op["x_c"]
        self.T_f, self.T_a, self.T_P, self.T_I = (T_REF + DT * u[:, k] for k in (TF, TA, TP, TI))
        self.q, self.m, self.j = u[:, Q], u[:, M], u[:, J] * c.cfg.j_mean
        self.U, self.air = float(self.z[-2]), float(self.z[-1] * AIR)

    def report(self):
        """Scalars: voltage (V), air ratio, temperatures (K), steepest rise and fall of the plate (K/cm)."""
        op, c = self.cell.op, self.cell
        slope = (op["grad"] @ self.T_P) / (100 * c.cfg.L)            # K/cm at the faces; 0 at both ends
        end = op["end"]
        return {"U": self.U, "lam": self.air, "Tf": self.T_f[-1], "Ta": self.T_a[-1],     # downstream faces
                "TpL": float((end @ self.T_P)[0]), "TiL": float((end @ self.T_I)[0]),
                "Tpmin": self.T_P.min(), "Tpmax": float(max((end @ self.T_P)[0], self.T_P.max())),
                "Tfmin": self.T_f.min(), "Tmean": self.T_P.mean(), "grad": slope.max(), "fall": slope.min(),
                "jL": 1.5 * self.j[-1] - 0.5 * self.j[-2]}

    def heats(self):
        """Heat per width and length (W/m2) in every volume: from the air, made in the plate, taken by reforming."""
        z, c = self.z, self.cell
        c.residual(z, jacobian=False)
        # one evaluation at the state itself (the Jacobian evaluates perturbed inputs last)
        v = (c.op["lift"] @ z + c.v0)
        w = (c.op["shift_in"] @ z[:-2]).reshape(c.n, 3)
        co2 = composition(c.th, (1 - c.cfg.upstream) * w[:, 2], 4 * c.cfg.use * w[:, 1], T_REF + DT * w[:, 0])["CO2"]
        g = c.local((v + c.op["to_c"] @ (c.op["conv"] @ co2)).reshape(c.n, N_IN))
        return dict(c.seen, V=g[:, 7])


def richardson(coarse, fine, order=1):
    """Limit of a quantity (number or dictionary) of the given order from ``n`` and ``2 n`` cells."""
    if isinstance(coarse, dict):
        return {k: richardson(coarse[k], fine[k], order) for k in coarse}
    return fine + (fine - coarse) / (2**order - 1)


class Runner:
    """Steady states with a cache; every state is reached by continuation from the design load."""

    def __init__(self, th, maxfev=30):
        self.th, self.store, self.restarts, self.solves, self.maxfev = th, {}, 0, 0, maxfev

    def follow(self, start, cfg, last):
        """Move from the state ``start`` to ``cfg`` with the closing condition ``last``; halve a step that fails."""
        a, n = start.cell.cfg, start.cell.n
        keys = [k for k, v in vars(a).items() if v != getattr(cfg, k) and not isinstance(v, str)]
        base = replace(cfg, **{k: getattr(a, k) for k in keys})
        first = start.report()["Tf"] if last[0] == "outlet" else start.air
        s, step, now = 0.0, 1.0, start
        while s < 1 - 1e-12:
            t = min(1.0, s + step)
            c = replace(base, **{k: getattr(a, k) + t * (getattr(cfg, k) - getattr(a, k)) for k in keys})
            try:
                now = Cell(self.th, c, n).solve(now.z, (last[0], first + t * (last[1] - first)), self.maxfev)
                self.solves += 1
                s, step = t, min(1.0, 2 * step)
            except RuntimeError:
                self.restarts += 1
                step /= 2
                if step < 1e-3:
                    raise
        return now

    def base(self, cfg, n, outlet=None):
        """State at 0.5 A/cm2 of the same cell: at the air ratio of ``cfg`` or with a given fuel outlet (K)."""
        cfg = replace(cfg, j_mean=BASE.j_mean)
        key = (cfg, n, outlet)
        if key not in self.store:
            plain = replace(BASE, scheme=cfg.scheme, balance=cfg.balance, pressure=cfg.pressure)
            root = (plain, n, None)
            if root not in self.store:
                cell = Cell(self.th, plain, n)
                self.store[root] = cell.solve(cell.guess())
            last = ("air", cfg.air) if outlet is None else ("outlet", outlet)
            self.store[key] = self.follow(self.store[root], cfg, last)
        return self.store[key]

    def state(self, cfg, n=100, outlet=None):
        """Steady state of ``cfg``, at its air ratio or with the fuel outlet held at ``outlet`` K."""
        key = (cfg, n, outlet)
        if key not in self.store:
            last = ("air", cfg.air) if outlet is None else ("outlet", outlet)
            j, start = BASE.j_mean, self.base(cfg, n)
            while abs(cfg.j_mean - j) > 1000.0 + 1e-9:               # at most 0.1 A/cm2 at a time
                j += np.sign(cfg.j_mean - j) * 1000.0
                start = self.state(replace(cfg, j_mean=j), n, outlet if outlet and outlet >= 1110 else None)
            self.store[key] = self.follow(start, cfg, last)
        return self.store[key]

    def value(self, cfg, outlet=None, n=100):
        """``report`` of the state extrapolated from ``n`` and ``2 n`` cells (order 1, or 2 for the box scheme)."""
        order = 2 if cfg.scheme == "box" else 1
        return richardson(self.state(cfg, n, outlet).report(), self.state(cfg, 2 * n, outlet).report(), order)

    def pair(self, cfg, n=100, outlet=None, rise=None):
        """The states "let go" and "held" at the load of ``cfg``.

        ``rise``: the air ratio of the let-go state is the one that gives the fuel outlet this many K above the
        inlet at 0.5 A/cm2 (the authors' rule); None keeps the air ratio of ``cfg``. Held: the fuel outlet at
        ``outlet`` (default: the inlet temperature plus 100 K).
        """
        target = cfg.T_fuel + 100.0 if outlet is None else outlet
        if rise is not None:
            cfg = replace(cfg, air=self.base(cfg, n, cfg.T_fuel + rise).air)
        return self.state(cfg, n), self.state(cfg, n, target)


# --------------------------------------------------------------------------- linearised cell and loop
@dataclass(frozen=True)
class Controller:
    """Air ratio = bias + gain [ e + I/reset + (derivative/filter)(T - f) ], e = T - set-point.

    ``gain`` in 1/K, the times in s; I is the time integral of e, f follows T with the time constant ``filter``.
    """

    gain: float
    reset: float
    derivative: float
    filter: float


def residence_time(th, cfg):
    """Time of the fuel in the channel at its inlet velocity, s."""
    c = Cell(th, cfg, 2)
    return cfg.L * cfg.h * cfg.P * BAR / (c.n_feed * c.N_C * R * cfg.T_fuel)


def reference_controller(th, cfg, gain=0.021, times=100.0):
    """The controller read from the drawn curves: the printed 100 as 100 fuel residence times."""
    t = times * residence_time(th, cfg)
    return Controller(gain, t, t, t)


SECONDS_PID = Controller(0.0275, 100.0, 100.0, 100.0)      # the printed 100 read as seconds; the gain is not the printed 0.5 (no unit)
SECONDS_PI = Controller(0.0275, 100.0, 0.0, 100.0)


class Linear:
    """Linearised cell ``dy/dt = A y + B lam'`` for the two plate temperatures (K), and its outputs.

    ``oxygen=False`` leaves the oxygen pressure out of the derivative to the air ratio (a defect row).
    """

    def __init__(self, state, oxygen=True):
        c, k = state.cell, state.cell.k
        jac = c.residual(state.z, ("air", state.air))[1].tocsr()     # rows are selected below
        dyn = np.flatnonzero(c.mass)
        alg = np.setdiff1d(np.arange(k + 1), dyn)                    # the air ratio is the input
        b = jac[:, [k + 1]].toarray().ravel()
        if not oxygen:
            b[J:k:N_FIELD] = 0.0
        a_rows, d_rows = jac[alg], jac[dyn]
        lu = sla.splu(a_rows[:, alg].tocsc())
        X = -lu.solve(np.column_stack([a_rows[:, dyn].toarray(), b[alg] / AIR]))
        mass = c.mass[dyn]
        Jda = d_rows[:, alg]
        self.A = -(d_rows[:, dyn].toarray() + Jda @ X[:, :-1]) / mass[:, None]
        self.B = -(b[dyn] / AIR + Jda @ X[:, -1]) / mass * DT
        i = int(np.searchsorted(alg, (c.n - 1) * N_FIELD + TF))
        self.C, self.D = X[i, :-1], X[i, -1] * DT
        self.n, self.x, self.state, self._modes = c.n, c.op["x_c"], state, None

    def mean_plate(self, places=None):
        """Output row: the mean plate temperature, or the mean at the given x/L (linear between the volumes)."""
        c = np.zeros(2 * self.n)
        if places is None:
            c[0::2] = 1 / self.n
            return c, 0.0
        for x in places:
            i = min(max(int(np.searchsorted(self.x, x)), 1), self.n - 1)
            w = (x - self.x[i - 1]) / (self.x[i] - self.x[i - 1])
            c[2 * i - 2] += (1 - w) / len(places)
            c[2 * i] += w / len(places)
        return c, 0.0

    def gain(self, output=None):
        """Steady change of an output (default: the fuel outlet) per unit of air ratio, K."""
        c, d = output or (self.C, self.D)
        return float(d - c @ la.solve(self.A, self.B))

    def profile_gain(self):
        """Steady change of the plate temperature along the cell per unit of air ratio, K."""
        return -la.solve(self.A, self.B)[0::2]

    def loop_matrix(self, ctrl, output=None):
        """Matrix of the closed loop: the plates, the integral (K s), the filtered measurement (K)."""
        c, d = output or (self.C, self.D)
        n, r, K = 2 * self.n, ctrl.derivative / ctrl.filter, ctrl.gain
        law = np.concatenate([K * (1 + r) * c, [K / ctrl.reset, -K * r]]) / (1 - K * (1 + r) * d)
        meas = np.concatenate([c, [0.0, 0.0]]) + d * law
        out = np.zeros((n + 2, n + 2))
        out[:n, :n] = self.A
        out[:n] += np.outer(self.B, law)
        out[n] = meas
        out[n + 1] = meas / ctrl.filter
        out[n + 1, n + 1] -= 1 / ctrl.filter
        return out

    @staticmethod
    def leading(matrix, vector=False):
        """Eigenvalue with the largest real part (imaginary part >= 0), 1/s; optionally its eigenvector."""
        w, v = la.eig(matrix) if vector else (la.eigvals(matrix), None)
        i = int(np.argmax(w.real + 1e-9 * (w.imag > 0) * abs(w).max()))
        return (w[i], v[:, i]) if vector else w[i]

    def cell_eigenvalue(self):
        """Leading eigenvalue of the cell alone (air ratio fixed), 1/s."""
        return self.leading(self.A)

    def loop_eigenvalue(self, ctrl, output=None):
        """Leading eigenvalue of cell and controller, 1/s."""
        return self.leading(self.loop_matrix(ctrl, output))

    def modes(self):
        """Poles, residues and feedthrough of the transfer function from the air ratio to the fuel outlet."""
        if self._modes is None:
            w, V = la.eig(self.A)
            self._modes = w, (self.C @ V) * la.solve(V, self.B.astype(complex)), self.D
        return self._modes

    def zero(self, near):
        """Zero of the transfer function next to ``near`` (1/s): the motion left when the outlet is held exactly."""
        w, r, d = self.modes()
        s = complex(near)
        for _ in range(60):
            step = (d + np.sum(r / (s - w))) / (-np.sum(r / (s - w)**2))
            s -= step
            if abs(step) < 1e-13:
                return s
        raise RuntimeError("no zero found")


def follow_root(lin, ctrl, start):
    """Root s of 1 = K(s) G(s) next to ``start`` (1/s): the loop eigenvalue on another grid, without its matrix."""
    w, r, d = lin.modes()
    s = complex(start)
    for _ in range(80):
        G, dG = d + np.sum(r / (s - w)), -np.sum(r / (s - w)**2)
        K = ctrl.gain * (1 + 1 / (ctrl.reset * s) + ctrl.derivative * s / (1 + ctrl.filter * s))
        dK = ctrl.gain * (-1 / (ctrl.reset * s * s) + ctrl.derivative / (1 + ctrl.filter * s)**2)
        step = (1 - K * G) / -(dK * G + K * dG)
        s -= step
        if abs(step) < 1e-12:
            return s
    raise RuntimeError("the loop root was not found")


# --------------------------------------------------------------------------- time runs
def march(cell, z, t_end, dt, ctrl=None, set_point=None, bias=None, memory=None, limits=(2.0, 14.0)):
    """Time run from the state ``z`` with BDF2 (first step: two implicit Euler steps of ``dt/2``).

    Without ``ctrl`` the air ratio is the one of ``cell.cfg``. With it: controller law around ``bias``, clipped to
    ``limits``, its integral held while clipped. ``memory``: ``(z_before, I, I_before, f, f_before)``, one step
    back in time, for a start on a known motion. Returns the table (time s, fuel outlet K, air ratio, voltage V,
    steepest rise K/cm, highest plate temperature K) and the number of clipped steps.
    """
    i_T, mass = (cell.n - 1) * N_FIELD + TF, cell.mass
    T0 = T_REF + DT * z[i_T]
    I, f = [0.0, 0.0], [T0, T0]
    hist = [z.copy(), z.copy()]                                      # newest first
    if memory is not None:
        hist = [z.copy(), memory[0].copy()]
        I, f = [memory[1], memory[2]], [memory[3], memory[4]]
    rows, clipped, t = [], 0, 0.0

    def record(y, time):
        r = State(cell, y).report()
        rows.append((time, r["Tf"], r["lam"], r["U"], r["grad"], r["Tpmax"]))

    def advance(a, y_old, I_old, f_old, guess):
        """One implicit step: d()/dt = a () + (known part)."""
        def fun(y, last):
            res, jac = cell.residual(y, last)
            return res + mass * (a * y + y_old), jac + sp.diags_array(mass * a, format="csc")

        def run(last):
            sol = newton(fun, guess, args=(last,), tol=1e-8, maxfev=25, stagnation=True)
            if not sol.success:
                raise RuntimeError(f"time step at t = {t:.0f} s: {sol.message}")
            return sol.x
        if ctrl is None:
            return run(("air", cell.cfg.air)), 0.0, 0.0, 0
        # I = (e - I_old)/a and f = (T/filter - f_old)/(a + 1/filter) put the law in the form lam = p + s T
        r, tau = ctrl.derivative / ctrl.filter, ctrl.filter
        b = a + 1 / tau
        s = ctrl.gain * (1 + 1 / (a * ctrl.reset) + r * (1 - 1 / (tau * b)))
        p = bias + ctrl.gain * (-set_point - (set_point + I_old) / (a * ctrl.reset) + r * f_old / b)
        y = run(("law", p, s))
        lam, out = y[-1] * AIR, 0
        if not limits[0] <= lam <= limits[1]:
            y, out = run(("air", float(np.clip(lam, *limits)))), 1
        T = T_REF + DT * y[i_T]
        return y, I[0] if out else (T - set_point - I_old) / a, (T / tau - f_old) / b, out

    record(z, 0.0)
    if memory is None:
        for _ in range(2):
            h = dt / 2
            y, I_new, f_new, out = advance(1 / h, -hist[0] / h, -I[0] / h, -f[0] / h, hist[0])
            clipped += out
            t += h
            I[0], f[0], hist[0] = I_new, f_new, y
        record(y, t)
    while t < t_end - 1e-9:
        old = [(-2 * q[0] + 0.5 * q[1]) / dt for q in (hist, I, f)]
        y, I_new, f_new, out = advance(1.5 / dt, *old, 2 * hist[0] - hist[1] if t > 3 * dt else hist[0])
        clipped += out
        t += dt
        hist, I, f = [y, hist[0]], [I_new, I[0]], [f_new, f[0]]
        record(y, t)
    return np.array(rows), clipped


def on_eigenvector(state, ctrl, size=0.02, dt=10.0):
    """Start of a time run on the leading eigenvector of the loop: ``size`` is the swing of the fuel outlet, K.

    Returns the eigenvalue (1/s), the state and the ``memory`` for ``march``.
    """
    lin = Linear(state)
    w, v = lin.leading(lin.loop_matrix(ctrl), vector=True)
    n, r = 2 * lin.n, ctrl.derivative / ctrl.filter
    lam = ctrl.gain * ((1 + r) * (lin.C @ v[:n]) + v[n] / ctrl.reset - r * v[n + 1]) / (1 - ctrl.gain * (1 + r) * lin.D)
    T = lin.C @ v[:n] + lin.D * lam
    scale = size / T
    T0 = T_REF + DT * state.z[(lin.n - 1) * N_FIELD + TF]
    out = []
    for time in (0.0, -dt):
        g = scale * np.exp(w * time)
        z = state.z.copy()
        z[TP:-2:N_FIELD] += (g * v[0:n:2]).real / DT
        z[TI:-2:N_FIELD] += (g * v[1:n:2]).real / DT
        z[-1] += (g * lam).real / AIR
        z[(lin.n - 1) * N_FIELD + TF] += (g * T).real / DT
        out.append((z, (g * v[n]).real, T0 + (g * v[n + 1]).real))
    return w, out[0][0], (out[1][0], out[0][1], out[1][1], out[0][2], out[1][2])


def swing(t, y):
    """Growth rate and frequency (1/s) of a small swing from equally spaced values: y[k+1] = p y[k] - q y[k-1]."""
    (p, q), *_ = np.linalg.lstsq(np.column_stack([y[1:-1], -y[:-2]]), y[2:], rcond=None)
    w = np.log(complex(p / 2, np.sqrt(max(q - p * p / 4, 0.0)))) / (t[1] - t[0])
    return w.real, w.imag


# --------------------------------------------------------------------------- the controller from the drawn curves
def drawn_run(T_curve, lam_curve, set_point, T0=1123.1, dt=2.0, t_end=1790.0):
    """One drawn run on equal time steps: time, outlet temperature (from ``T0`` at t = 0), points of the air ratio."""
    t = np.arange(0, t_end, dt)
    T = np.interp(t, np.append(0.0, T_curve[:, 0]), np.append(T0, T_curve[:, 1]))
    return dict(t=t, T=T, set_point=set_point, lam=lam_curve)


def law_on_curve(run, gain, reset, derivative, filt, bias=8.93, on_error=False):  # codehealth: allow params -- controller constants
    """Air ratio that controllers (arrays of constants) give for a drawn temperature, clipped to 2 to 14.

    The derivative acts on the measured temperature; ``on_error`` puts it on the error signal, as p. 140 describes it
    (the error then starts from zero, so a lowered set-point gives a kick at time zero).
    """
    t, T, h = run["t"], run["T"], run["t"][1] - run["t"][0]
    gain, reset, derivative, filt = (np.atleast_1d(np.asarray(v, float)) for v in (gain, reset, derivative, filt))
    e = T - run["set_point"]
    I = np.append(0.0, np.cumsum(0.5 * (e[1:] + e[:-1]) * h))
    x = e if on_error else T
    g, f = np.exp(-h / filt), np.full(filt.shape, 0.0 if on_error else T[0])
    lag = np.empty((len(t),) + filt.shape)
    lag[0] = f
    for i in range(1, len(t)):
        f = g * f + (1 - g) * 0.5 * (x[i] + x[i - 1])
        lag[i] = f
    raw = bias + gain * (e[:, None] + I[:, None] / reset + derivative / filt * (x[:, None] - lag))
    return np.clip(raw, 2.0, 14.0)


def controller_misfit(runs, loads, gain, reset, derivative, filt, on_error=False):  # codehealth: allow params -- controller constants
    """Rms of the air ratio on every drawn run; the times hold at 0.5 A/cm2 and are proportional to 1/load."""
    out = []
    for run, load in zip(runs, loads):
        s = 0.5 / load
        law = law_on_curve(run, gain, np.multiply(reset, s), np.multiply(derivative, s), np.multiply(filt, s), on_error=on_error)
        at = np.clip(np.searchsorted(run["t"], run["lam"][:, 0]), 1, len(run["t"]) - 1)
        w = (run["lam"][:, 0] - run["t"][at - 1]) / (run["t"][at] - run["t"][at - 1])
        inside = run["lam"][:, 0] <= run["t"][-1]
        fit = law[at - 1] * (1 - w)[:, None] + law[at] * w[:, None]
        out.append(np.sqrt(np.mean((fit - run["lam"][:, 1:2])[inside]**2, axis=0)))
    return np.array(out)


def draw_controllers(number, seed=1):
    """Random controllers: constants at 0.5 A/cm2, log-uniform; a fifth without derivative action.

    Gain 0.008 to 0.06 1/K, reset 15 to 300 s, derivative and filter 5 to 300 s; gain/reset 1e-4 to 1.2e-3 1/(K s).
    """
    rng, out = np.random.default_rng(seed), []
    while len(out) < number:
        gain, reset = np.exp(rng.uniform(np.log([0.008, 15.0]), np.log([0.06, 300.0])))
        derivative, filt = np.exp(rng.uniform(np.log(5.0), np.log(300.0), 2))
        if rng.random() < 0.2:
            derivative = 0.0
        if 1e-4 < gain / reset < 1.2e-3:
            out.append((gain, reset, derivative, filt))
    return np.array(out).T


# --------------------------------------------------------------------------- hand rules
def heat_flow_air(th, cfg, air=None):
    """Heat capacity flow of the air per width, W/(m K), at the air ratio ``air`` (default: that of ``cfg``)."""
    lam = cfg.air if air is None else air
    return lam * cfg.j_mean * cfg.L / (4 * F) / O2 * Cell(th, cfg, 2).c_air


def conduction_number(th, cfg, air=None):
    """Conduction along the two plates over the heat carried by the let-go air flow (dimensionless)."""
    plates = cfg.conduct * (cfg.lam_P * cfg.t_P + cfg.lam_I * cfg.t_I)
    return plates / (heat_flow_air(th, cfg, air) * cfg.L)


def blower(cfg, air, T=1040.0, efficiency=0.6):
    """Air channel at a mean temperature ``T`` (K): velocity m/s, Reynolds number, pressure drop Pa, blower power W.

    Laminar flow between parallel plates, viscosity by Sutherland's law; the blower takes in air at 298.15 K.
    """
    N = air * cfg.j_mean * cfg.L * cfg.W / (4 * F) / O2              # mol/s
    mu = 1.716e-5 * (T / 273.15)**1.5 * (273.15 + 110.4) / (T + 110.4)
    u = N * R * T / (cfg.P * BAR) / (cfg.W * cfg.h)
    drop = 12 * mu * u * cfg.L / cfg.h**2
    Re = u * 2 * cfg.h * cfg.P * BAR * 0.02897 / (R * T) / mu
    return dict(u=u, Re=Re, drop=drop, power=N * R * 298.15 / (cfg.P * BAR) * drop / efficiency)


# --------------------------------------------------------------------------- for another cell
OWN = replace(BASE, balance="closed")


def check_inputs(cfg, outlet=None):
    """Raise ValueError for an input outside the range in which the model was tried, or in another unit.

    Eight fields have their own range; every other numeric field must lie within a factor of 5 of its default in
    ``BASE`` (fields whose default is zero are not checked). Nothing else is checked: not a combination of inputs, not
    the plausibility of a result.
    """
    ranges = {"j_mean": (1000.0, 7000.0, "A/m2 (0.2 A/cm2 is 2000 A/m2)"), "air": (1.5, 25.0, "oxygen fed per needed"),
              "use": (0.5, 0.9, "fraction"), "upstream": (0.0, 0.7, "fraction of the methane"),
              "L": (0.08, 0.5, "m (40 cm is 0.4 m)"), "T_fuel": (950.0, 1100.0, "K"), "T_air": (900.0, 1100.0, "K"),
              "lam_I": (2.0, 400.0, "W/(m K)"), "t_I": (1e-4, 5e-3, "m")}
    for name, (lo, hi, unit) in ranges.items():
        v = getattr(cfg, name)
        if not lo <= v <= hi:
            raise ValueError(f"{name} = {v} is outside {lo} to {hi}, {unit}")
    for f in fields(cfg):                      # every other number: within a factor of 5 of its default (zero defaults left out)
        v, d = getattr(cfg, f.name), getattr(BASE, f.name)
        if f.name not in ranges and not isinstance(d, str) and d and not 0.2 <= v / d <= 5:
            raise ValueError(f"{f.name} = {v} is more than a factor 5 from {d} (SI units, pressure in bar)")
    if cfg.balance == "paper":
        raise ValueError("use balance='closed' or 'reversible' for an own cell")
    if outlet is not None and not cfg.T_fuel + 20 <= outlet <= 1200:
        raise ValueError(f"set-point {outlet} K is not between the fuel inlet + 20 K and 1200 K")


def reuse_steady(run, cfg=OWN, outlet=None, n=100):
    """Steady cell for an own configuration, with the closed heat balance by default.

    ``cfg``: SI units (``j_mean`` A/m2, ``L`` m, temperatures K, fractions 0 to 1). ``outlet``: hold the fuel outlet
    at this temperature (K) by the air ratio; None keeps ``cfg.air``. Returns voltage (V), air ratio, temperatures (K),
    steepest rise towards the outlet (K/cm), extrapolated from ``n`` and ``2 n`` cells. The fall behind the inlet is
    left out: these grids do not resolve it. Raises ValueError on an input outside the tried range, and when the held
    state needs an air ratio outside 1.5 to 25 or the outlet of the let-go state is hotter than 1250 K.
    """
    check_inputs(cfg, outlet)
    out = run.value(cfg, outlet, n)
    if not 1.5 <= out["lam"] <= 25:
        raise ValueError(f"the outlet {outlet} K needs an air ratio of {out['lam']:.2f}, outside 1.5 to 25")
    if out["Tf"] > 1250:
        raise ValueError(f"the fuel leaves at {out['Tf']:.0f} K, above 1250 K: more air is needed")
    del out["fall"]
    return out


def reuse_conduction_number(run, cfg=OWN, rise=100.0):
    """Conduction number at the load of ``cfg`` (dimensionless) and the let-go air ratio behind it.

    The air ratio is the one that puts the fuel outlet ``rise`` K above the fuel inlet at 0.5 A/cm2.
    """
    check_inputs(cfg)
    if not 40 <= rise <= 150:
        raise ValueError(f"rise = {rise} K is outside 40 to 150 K")
    air = run.base(cfg, 100, cfg.T_fuel + rise).air
    return conduction_number(run.th, cfg, air), air


def reuse_loop(run, ctrl, cfg=OWN, outlet=1123.0, n=100):
    """Leading eigenvalue (1/s, complex) of an own cell with an own controller on the fuel outlet.

    ``ctrl``: gain in 1/K (positive: hotter means more air), times in s. ``outlet`` in K. A positive real part means
    that a small swing grows. Extrapolated from ``n`` and ``2 n`` cells. The value says nothing about large swings.
    """
    check_inputs(cfg, outlet)
    if not 0 < ctrl.gain <= 1 or min(ctrl.reset, ctrl.filter) <= 0 or ctrl.derivative < 0:
        raise ValueError("gain in 1/K between 0 and 1, reset and filter positive, derivative not negative, in s")
    a, b = (Linear(run.state(cfg, k, outlet)) for k in (n, 2 * n))
    first = a.loop_eigenvalue(ctrl)
    return richardson(first, follow_root(b, ctrl, first)) if abs(first.imag) > 1e-9 else richardson(
        first, b.loop_eigenvalue(ctrl))


def enthalpy_gap(state):
    """Enthalpy fed minus enthalpy leaving minus electric power, over the electric power (dimensionless)."""
    c, th, cfg = state.cell, state.cell.th, state.cell.cfg
    out = composition(th, (1 - cfg.upstream) * state.m[-1], 4 * cfg.use * state.q[-1], state.T_f[-1])
    N_a = state.air * cfg.j_mean * cfg.L / (4 * F) / O2
    fed = c.N_C * sum(v * th.H(s, cfg.T_fuel) for s, v in c.feed.items()) + N_a * (
        O2 * th.H("O2", cfg.T_air) + (1 - O2) * th.H("N2", cfg.T_air))
    left = c.N_C * sum(v * th.H(s, state.T_f[-1]) for s, v in out.items()) + N_a * (
        O2 * (1 - 1 / state.air) * th.H("O2", state.T_a[-1]) + (1 - O2) * th.H("N2", state.T_a[-1]))
    power = state.U * cfg.j_mean * cfg.L
    return float((fed - left - power) / power)


# --------------------------------------------------------------------------- the page's studies
FITTED = {"gain": 0.022, "reset": 24.0, "derivative": 21.0, "filter": 31.0}     # times per load in A/cm2, s


def fitted_controller(cfg):
    """The controller fitted to the drawn curves (times proportional to 1/load)."""
    load = cfg.j_mean / 1e4
    return Controller(FITTED["gain"], *(FITTED[k] / load for k in ("reset", "derivative", "filter")))


@dataclass(frozen=True)
class Options:
    """What a study varies: the cell, the grids, the time steps, the controller and one defect at a time."""

    base: Config = BASE
    grids: tuple = (100, 200)       # extrapolated from these; one number: that grid alone
    grid: int = 100                 # grid of the time runs and of the scores against the paper
    dt: float = 20.0                # s
    dt_growth: float = 10.0         # s
    seconds: bool = False           # the printed 100 of the controller as seconds
    frozen: bool = False            # loop with the current profile kept
    gain_factor: float = 1.0        # on the gain of the controllers in the loop study
    count_load: float = 0.2         # A/cm2, where the redrawing controllers are tested
    signal_sign: float = 1.0        # sign of the controller on the thermocouples
    oxygen: bool = True             # oxygen pressure in the derivative to the air ratio
    law_only: bool = False          # the "100 s" law instead of the drawn air ratio
    draws: int = 4000
    seed: int = 1
    order_scheme: str = "upwind"
    number_conduct: float = 1.0     # conduction told to the conduction number over the one in the cell
    maxfev: int = 30
    keep_balance: bool = False      # the balance study with the paper's balance
    design: float = 0.5             # design load, A/cm2: the loads of the page are quoted as shares of it
    short_length: float = 0.1       # m, the short cell of R4
    identity_factor: float = 4.0    # conduction of the cell of the full length that equals half the length, in the identity check
    error_derivative: bool = False  # derivative action on the error signal (p. 140), not on the measured temperature
    rises_first: int = 0            # study_rises: only the first so many variants (0: all)


def at_load(cfg, load, **changes):
    """``cfg`` at ``load`` in A/cm2."""
    return replace(cfg, j_mean=load * 1e4, **changes)


def extrapolate(o, fun):
    """``fun(n)`` on the grids of the options, extrapolated with order 1 when there are two."""
    vals = [fun(n) for n in o.grids]
    return vals[0] if len(vals) == 1 else richardson(*vals)


def rms(x):
    """Root of the mean square."""
    return float(np.sqrt(np.mean(np.square(x))))


def efficiency(state):
    """Fuel efficiency on the lower heating value, part I Eq. 41 (%)."""
    c = state.cell
    return 100 * state.U * c.cfg.j_mean * c.cfg.L / (c.N_C * sum(c.feed[s] * v for s, v in LHV.items()))


def study_rebuilt(run, o, data):
    """Part I and the twelve printed states of part II, on one grid."""
    b, n = o.base, o.grid
    s = run.state(replace(b, air=8.5), n)
    r = s.report()
    out = {"c1_plate_max": r["Tpmax"], "c1_plate_min": r["Tpmin"], "c1_fuel_min": r["Tfmin"], "part1_U": r["U"]}
    dT, dU = [], []
    for row in data["states"].itertuples():
        q = run.state(at_load(b, row.load_A_cm2, air=row.air_ratio), n)
        dT.append(q.report()["Tf"] - row.T_fuel_out_K)
        dU.append(1e3 * (q.U - row.voltage_V))
    out.update(c2_T_rms=rms(dT), c2_T_max=np.abs(dT).max(), c2_U_max=np.abs(dU).max(), states_dT=dT, states_dU=dU)
    curves = data["part1"]
    for name, y in (("T_PEN", s.T_P), ("T_fuel", s.T_f), ("T_I", s.T_I), ("T_air", s.T_a), ("j", s.j / 1e4)):
        x = s.x if name in ("T_PEN", "T_I", "j") else s.cell.op["x_f"][1:]
        out[f"c3_{name}"] = rms(np.interp(curves[name][:, 0], x, y) - curves[name][:, 1])
    q = run.state(at_load(b, 0.3), n, 1123.0)
    d8 = data["fig8"]
    out["c3_fig8"] = rms(np.interp(d8[:, 0], q.x, q.T_P) - d8[:, 1])
    cases = [({}, 46.8), (dict(T_fuel=973.0, T_air=973.0), 40.2), (dict(T_fuel=1073.0, T_air=1073.0), 52.0),
             (dict(use=0.85), 53.6), (dict(use=0.95), 59.8), (dict(j_mean=7500.0), 42.7)]
    out["efficiencies"] = [(efficiency(run.state(replace(b, air=8.5, **k), n)), printed) for k, printed in cases]
    out["c4_gap"] = max(abs(x - y) for x, y in out["efficiencies"])
    out["limits"] = [limiting_current(run.th, b, u) for u in (0.5, 0.75, 0.85)]
    out["lim_75"] = out["limits"][1]
    out["inlet_drop"] = inlet_drop(s)
    out["shares"] = heat_shares(run.th, s)
    out["share_reform"] = out["shares"]["page"]
    return out


def limiting_current(th, cfg, use, T=1073.0):
    """Anode limiting current density (A/cm2) of a fully reformed fuel at fuel utilisation ``use``: 2 F D y P / (R T t)."""
    g = composition(th, 0.0, 4 * use, T)
    return 2 * F * cfg.D_anode * g["H2"] / sum(g.values()) * cfg.P * BAR / (R * T * cfg.t_anode) / 1e4


def inlet_drop(state):
    """Fall of the plate temperature behind the inlet (K): the plate at the inlet face (zero gradient, quadratic
    extrapolation) minus its lowest value."""
    T = state.T_P
    return float((9 * T[0] - T[1]) / 8 - T.min())


def heat_shares(th, state):
    """Heat taken up by the reforming over the heat produced in the cell (%), under five definitions.

    ``page``: over the heat released in the cell plate. ``net``: reforming and shift together. ``shift_added``: the heat
    of the shift reaction counted as produced. ``net_shift_added``: both. ``hhv``: heat of condensing the product water
    added to the heat produced (higher heating value of hydrogen).
    """
    h, c = state.heats(), state.cell
    dx = c.cfg.L / c.n
    ref, heat = h["reform"].sum() * dx, h["heat"].sum() * dx
    shift = float((c.N_C * np.diff(np.append(c.feed["CO2"], h["gas"]["CO2"])) * th.H("shift", state.T_f)).sum())
    latent = 44e3 * c.cfg.j_mean * c.cfg.L / (2 * F)
    return {"page": 100 * ref / heat, "net": 100 * (ref + shift) / heat, "shift_added": 100 * ref / (heat - shift),
            "net_shift_added": 100 * (ref + shift) / (heat - shift), "hhv": 100 * ref / (heat + latent)}


def crossing(let, held):
    """Position x/L up to which the held cell is colder: last sign change of the plate temperature difference."""
    d = held.T_P - let.T_P
    i = np.flatnonzero((d[:-1] < 0) & (d[1:] >= 0))
    if not len(i):
        return float(d[-1] < 0)
    i = i[-1]
    return float(let.x[i] - d[i] * (let.x[i + 1] - let.x[i]) / (d[i + 1] - d[i]))


def mean_voltage_terms(th, state):
    """Mean open-circuit voltage and mean sum of the losses along the cell (V); their difference is the voltage."""
    h = state.heats()
    p = voltage_parts(th, state.cell.cfg, h["j"], h["T_p"], h["p"]["H2"], h["p"]["H2O"], h["p_O2"])
    return float(p["open circuit"].mean()), float(sum(v.mean() for k, v in p.items() if k != "open circuit"))


def compare(run, cfg, n, outlet=1123.0, rise=None):
    """Held against let go on one grid: voltage and temperature differences, steepest rises, crossing."""
    a, b = run.pair(cfg, n, outlet, rise)
    p, q = a.report(), b.report()
    (oa, la_), (ob, lb) = (mean_voltage_terms(run.th, s) for s in (a, b))
    return {"dU": 1e3 * (q["U"] - p["U"]), "dT": q["Tmean"] - p["Tmean"], "drop": outlet - p["Tf"],
            "d_open": 1e3 * (ob - oa), "d_loss": 1e3 * (lb - la_), "colder": float(np.mean(b.T_P < a.T_P)),
            "rise_let": p["grad"], "rise_held": q["grad"], "ratio": q["grad"] / p["grad"], "cross": crossing(a, b),
            "air_let": p["lam"], "air_held": q["lam"], "U_let": p["U"], "U_held": q["U"], "T_let": p["Tf"],
            "largest": float((b.T_P - a.T_P).min())}


def study_message(run, o, data=None):
    """Held against let go at 0.2 A/cm2, and the paper's own case at 0.3 A/cm2."""
    c = extrapolate(o, lambda n: compare(run, at_load(o.base, 0.2), n))
    e = extrapolate(o, lambda n: compare(run, at_load(o.base, 0.3), n))
    return {"c5_loss": -c["dU"], "c5_rise_let": c["rise_let"], "c5_rise_held": c["rise_held"], "c5_cross": c["cross"],
            "c5_drop": c["drop"], "c5_ratio": c["rise_held"] / c["rise_let"], "c5_dT": c["dT"], "c6_loss": -e["dU"],
            "pct_02": 100 * 0.2 / o.design, "pct_03": 100 * 0.3 / o.design,
            "c6_gap": abs(-e["dU"] - 11.0), "c10_air": c["air_held"], "message": c, "at03": e}


def kept_profile(run, cfg, n, outlet=1123.0):
    """The air of the held cell with the current profile of the let-go cell: (let go, this state, held)."""
    a, b = run.pair(cfg, n, outlet)
    c = Cell(run.th, replace(cfg, air=b.air), n, frozen=a.j)
    return a, c.solve(a.z), b


def study_cause(run, o, data=None):
    """Mean plate temperature when only the air is cut, and when the current may move too."""
    def fun(n):
        cfg = at_load(o.base, 0.2)
        a, k, b = kept_profile(run, cfg, n)
        c = Cell(run.th, replace(cfg, air=a.air), n, frozen=b.j).solve(b.z)      # the other order: the current moves first
        colder = lambda s, r: float(np.mean(s.T_P < r.T_P))
        return {"cause_air": k.T_P.mean() - a.T_P.mean(), "cause_all": b.T_P.mean() - a.T_P.mean(),
                "cause_cur1": c.T_P.mean() - a.T_P.mean(),
                "steps_colder": np.array([colder(k, a), colder(b, k), colder(c, a), colder(b, c)])}
    out = extrapolate(o, fun)
    return dict(out, steps_colder_min=float(out["steps_colder"].min()))


def study_sign(run, o, data=None):
    """Effect of one more unit of air ratio at 0.2 A/cm2 and 1123 K."""
    def fun(n):
        lin = Linear(run.state(at_load(o.base, 0.2), n, 1123.0), o.oxygen)
        return {"c7_outlet": lin.gain(), "c7_mean": lin.gain(lin.mean_plate()),
                "c7_three": lin.gain(lin.mean_plate((0.25, 0.5, 0.75)))}
    return extrapolate(o, fun)


def study_curves(run, o, data):
    """Integral gain of the controller from the drawn curves alone."""
    out = []
    for r, load in zip(data["runs"], data["loads"]):
        e = r["T"] - r["set_point"]
        total = np.sum(0.5 * (e[1:] + e[:-1])) * (r["t"][1] - r["t"][0])
        end = (law_on_curve(r, SECONDS_PID.gain, 100.0, 100.0, 100.0)[-1, 0] if o.law_only
               else np.interp(r["t"][-1], r["lam"][:, 0], r["lam"][:, 1]))
        out.append((load, (end - 8.93) / total))
    four = np.array(out[:4])
    per = four[:, 1] / four[:, 0]
    jumps = [((law_on_curve(r, SECONDS_PID.gain, 100.0, 100.0, 100.0)[0, 0] if o.law_only else r["lam"][0, 1]) - 8.93)
             / (r["T"][0] - r["set_point"]) for r in data["runs"][4:]]       # the two runs with a lowered set-point
    return {"c8_ratio": four[:, 1].max() / four[:, 1].min(), "c8_per_load": per.max() / per.min(), "integral": out,
            "c8_jump_gain": float(np.mean(jumps))}


def load_step(run, o, load, set_point=None, ctrl=None, air=8.93, t_end=1800.0, dt=None):
    """Time run after the step from 0.5 A/cm2. The set-point is shifted by the start of the cell (see ``shift``)."""
    start = run.state(o.base, o.grid)
    shift = start.report()["Tf"] - 1123.0
    cell = Cell(run.th, at_load(o.base, load, air=air), o.grid)
    table, clipped = march(cell, start.z, t_end, dt or o.dt, ctrl, None if set_point is None else set_point + shift, air)
    return dict(table=table, clipped=clipped, shift=shift)


SCORED = (("c9_03", 0.3, 1123.0, "4b_0.3", "5_0.3"), ("c9_07", 0.7, 1123.0, "4b_0.7", "5_0.7"),
          ("c9_02", 0.2, 1073.0, "9_ASP0.2", "10_ASP0.2"))


def study_redraw(run, o, data, only=None):
    """Three controlled load steps against the drawn outlet temperatures (K) and air ratios."""
    out = {"runs": {}}
    for name, load, set_point, T, lam in SCORED:
        if only and name not in only:
            continue
        ctrl = SECONDS_PID if o.seconds else reference_controller(run.th, at_load(o.base, load))
        r = load_step(run, o, load, set_point, ctrl)
        t, y = r["table"][:, 0], r["table"]
        out[name] = rms(np.interp(data[T][:, 0], t, y[:, 1]) - r["shift"] - data[T][:, 1])
        out[name + "_air"] = rms(np.interp(data[lam][:, 0], t, y[:, 2]) - data[lam][:, 1])
        out["runs"][name] = r
    return out


def study_cell(run, o, data=None):
    """Leading eigenvalue of the cell alone with the outlet at 1123 K, real part in 1/ks."""
    w = [1e3 * extrapolate(o, lambda n, j=j: Linear(run.state(at_load(o.base, j), n, 1123.0)).cell_eigenvalue())
         for j in (0.1, 0.2, 0.3, 0.5, 0.7)]
    return {"c10_worst": max(x.real for x in w), "cell_eigenvalues": w}


def loop_value(run, o, load, ctrl, n, outlet=1123.0):
    """Leading eigenvalue of the loop, 1/s."""
    s = run.state(at_load(o.base, load), n, outlet)
    if o.frozen:
        s = Cell(run.th, replace(s.cell.cfg, air=s.air), n, frozen=s.j).solve(s.z)
    return Linear(s, o.oxygen).loop_eigenvalue(replace(ctrl, gain=ctrl.gain * o.gain_factor))


def study_loop(run, o, data=None):
    """Real part (1/ks) of the loop with the reference and the fitted controller at 0.2 and 0.3 A/cm2."""
    out = {}
    for load, tag in ((0.2, "02"), (0.3, "03")):
        cfg = at_load(o.base, load)
        for name, ctrl in (("ref", reference_controller(run.th, cfg)), ("fit", fitted_controller(cfg))):
            w = 1e3 * extrapolate(o, lambda n, c=ctrl, j=load: loop_value(run, o, j, c, n))
            out[f"c11_{name}_{tag}"], out[f"im_{name}_{tag}"] = w.real, abs(w.imag)
    return out


JUMPED = {"gain": 0.0270, "reset": 57.5, "derivative": 42.2, "filter": 74.1}   # times at 0.5 A/cm2, s: least squares on the six runs with the jump of Fig. 10 as extra data


def study_jump(run, o, data):
    """The controller whose gain follows the jump of Fig. 10: rms of the air ratio on the six drawn runs, loop at 0.2 and 0.3 A/cm2 (1/ks)."""
    q = JUMPED
    misfit = controller_misfit(data["runs"], data["loads"], q["gain"] * o.gain_factor, q["reset"], q["derivative"], q["filter"])[:, 0]
    out = {"jump_misfit": misfit, "jump_worst": float(misfit.max())}
    for load, tag in ((0.2, "02"), (0.3, "03")):
        ctrl = Controller(q["gain"], *(q[k] * 0.5 / load for k in ("reset", "derivative", "filter")))
        out[f"c11_jump_{tag}"] = 1e3 * extrapolate(o, lambda n, c=ctrl, j=load: loop_value(run, o, j, c, n)).real
    return out


def study_count(run, o, data):
    """Random controllers that redraw the six drawn air ratios, and how many of them damp the loop."""
    P = draw_controllers(o.draws, o.seed)
    worst = controller_misfit(data["runs"], data["loads"], *P, on_error=o.error_derivative).max(axis=0)
    keep = np.flatnonzero(worst < 0.25)
    lin = [Linear(run.state(at_load(o.base, o.count_load), n, 1123.0)) for n in o.grids]
    s, real = 0.5 / o.count_load, []
    for i in keep:
        ctrl = Controller(P[0, i], *(P[1:, i] * s))
        w = lin[0].loop_eigenvalue(ctrl)
        try:
            fine = follow_root(lin[1], ctrl, w) if abs(w.imag) > 1e-6 else lin[1].loop_eigenvalue(ctrl)
        except RuntimeError:
            fine = lin[1].loop_eigenvalue(ctrl)
        real.append(1e3 * richardson(w, fine).real)
    real = np.array(real)
    return {"c11_not_growing": int(np.sum(real <= 0)), "c11_kept": len(keep), "count_real": real,
            "count_worst": worst[keep], "count_margin": float(np.abs(real).min()),
            "kept_margin": float(np.abs(worst - 0.25).min())}


def study_critical(run, o, data=None):
    """Load (A/cm2) at which the loop with the reference controller starts to grow, outlet at 1123 K."""
    def growth(load):
        ctrl = reference_controller(run.th, at_load(o.base, load))
        return extrapolate(o, lambda n: loop_value(run, o, load, ctrl, n)).real
    roots = find_roots(growth, 0.12, 0.35, n_scan=6, xtol=1e-4)["roots"]
    if len(roots) != 1:
        raise RuntimeError(f"{len(roots)} critical loads")
    return {"c12_load": roots[0]}


def study_growth(run, o, data=None):
    """Growth of a small swing in the nonlinear time run against the eigenvalue of the same grid."""
    s = run.state(at_load(o.base, 0.2), o.grid, 1123.0)
    ctrl = reference_controller(run.th, s.cell.cfg)
    w, z, memory = on_eigenvector(s, ctrl, 0.02, o.dt_growth)
    cell = Cell(run.th, replace(s.cell.cfg, air=s.air), o.grid)
    table, _ = march(cell, z, 1600.0, o.dt_growth, ctrl, 1123.0, s.air, memory)
    rate, freq = swing(table[:, 0], table[:, 1] - 1123.0)
    return {"c13_rate": abs(rate / w.real - 1), "c13_frequency": abs(freq / w.imag - 1), "growth": (rate, freq, w),
            "growth_table": table}


def study_thermocouples(run, o, data=None):
    """Real part (1/ks) of the loop when the controller reads the mean of three thermocouples in the plate."""
    out, cfg = {}, at_load(o.base, 0.2)
    ref = reference_controller(run.th, cfg)
    for f, tag in ((1.0, "full"), (0.1, "tenth"), (0.01, "hundredth")):
        def fun(n, f=f):
            lin = Linear(run.state(cfg, n, 1123.0))
            return lin.loop_eigenvalue(replace(ref, gain=o.signal_sign * f * ref.gain),
                                       lin.mean_plate((0.25, 0.5, 0.75)))
        out[f"c14_{tag}"] = 1e3 * extrapolate(o, fun).real
    out["c14_least"] = min(out.values())
    return out


def study_order(run, o, data=None):
    """Order of the deciding eigenvalue (real part, 0.2 A/cm2) from three grids."""
    b = replace(o.base, scheme=o.order_scheme)
    ctrl = reference_controller(run.th, at_load(b, 0.2))
    p = observed_orders(lambda n: loop_value(run, replace(o, base=b), 0.2, ctrl, n).real, (50, 100, 200))
    coarse = 1e3 * loop_value(run, replace(o, base=b), 0.2, ctrl, 25).real
    return {"c15_order": p["orders"][-1], "order_values": [1e3 * v for v in p["values"]], "grid_25": coarse,
            "grid_50": 1e3 * p["values"][0]}


def study_check(run, o, data):
    """The extrapolated finite volumes against the check values, 0.2 A/cm2 and 1123 K."""
    cv, cfg = data["check"], at_load(o.base, 0.2)
    ctrl = reference_controller(run.th, cfg)
    w = extrapolate(o, lambda n: loop_value(run, o, 0.2, ctrl, n))
    g = extrapolate(o, lambda n: Linear(run.state(cfg, n, 1123.0), o.oxygen).gain())
    U = extrapolate(o, lambda n: run.state(cfg, n, 1123.0).U)
    return {"c16_re": abs(w.real / cv["S02_loop_ref_re"] - 1), "c16_im": abs(w.imag / cv["S02_loop_ref_im"] - 1),
            "c16_gain": abs(g / cv["S02_gain_outlet"] - 1), "c16_U": abs(U - cv["S02_U"])}


def study_restarts(run, o, data=None):
    """Continuation steps halved on the way to five controlled steady states, in a fresh runner."""
    r = Runner(run.th, o.maxfev)
    r.store[(BASE, o.grid, None)] = run.state(BASE, o.grid)
    for load in (0.1, 0.2, 0.3, 0.5, 0.7):
        r.state(at_load(o.base, load), o.grid, 1123.0)
    return {"c17_restarts": r.restarts}


def voltage_change(run, o, load=0.2, **changes):
    """Voltage held minus let go (mV); the let-go air ratio by the authors' rule (outlet 100 K above the inlet)."""
    cfg = at_load(o.base, load, **changes)
    return extrapolate(o, lambda n: compare(run, cfg, n, cfg.T_fuel + 100.0, 100.0)["dU"])


def zero_of(run, o, name, lo, hi, load=0.2, **changes):
    """Value of the field ``name`` between ``lo`` and ``hi`` at which ``voltage_change`` is zero."""
    r = find_roots(lambda v: voltage_change(run, o, load, **{name: v}, **changes), lo, hi, n_scan=4, xtol=1e-3 * hi)
    if len(r["roots"]) != 1:
        raise RuntimeError(f"{len(r['roots'])} zeros in {name}")
    return r["roots"][0]


def number_at(run, o, load=0.2, **changes):
    """Conduction number at the let-go air ratio of the authors' rule."""
    cfg = at_load(o.base, load, **changes)
    air = run.base(cfg, 100, cfg.T_fuel + 100.0).air
    return conduction_number(run.th, replace(cfg, conduct=cfg.conduct * o.number_conduct), air)


def study_ends(run, o, data=None):
    """Conduction number at which the voltage change is zero, on the path of the length and of the conductivity."""
    L = zero_of(run, o, "L", 0.08, 0.4)
    lam = zero_of(run, o, "lam_I", 25.0, 900.0 if o.base.conduct < 1 else 400.0)
    at_zero = extrapolate(o, lambda n: compare(run, at_load(o.base, 0.2, L=L), n, 1123.0, 100.0))
    return {"c18_length": number_at(run, o, L=L), "c18_conductivity": number_at(run, o, lam_I=lam),
            "zero_L": L, "zero_lam_I": lam, "zero_dT": at_zero["dT"], "zero_cross": at_zero["cross"]}


def study_identity(run, o, data=None):
    """Half the length against ``identity_factor`` times the conduction at the full length: same equations (mV)."""
    short = voltage_change(run, o, L=o.base.L / 2)
    equal = voltage_change(run, replace(o, base=replace(o.base, conduct=o.base.conduct * o.identity_factor)))
    return {"c18_identity": abs(short - equal), "len_base": o.base.L}


R4_PATHS = {"length": [dict(L=v) for v in (0.4, 0.3, 0.2, 0.15, 0.13, 0.1)],
            "conductivity": [dict(lam_I=v) for v in (25.0, 50.0, 100.0, 200.0, 400.0)],
            "length, half the conductivity": [dict(L=v, lam_I=12.5) for v in (0.2, 0.1)]}
R4_UPSTREAM, R4_JOINT_L, R4_JOINT_U = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6), (0.1, 0.2, 0.4), (0.1, 0.3, 0.5)
R4_OTHER = {"base": {}, "inlets at 973 K": dict(T_fuel=973.0, T_air=973.0), "fuel utilisation 0.85": dict(use=0.85),
            "fuel utilisation 0.65": dict(use=0.65), "closed balance": dict(balance="closed")}


def study_rises(run, o, data=None):
    """Steepest rise held over let go at 0.2 A/cm2 (100 volumes) in every variant of R4: the smallest ratio."""
    variants = [c for v in R4_PATHS.values() for c in v] + [dict(upstream=u) for u in R4_UPSTREAM] + [
        dict(L=L, upstream=u) for L in R4_JOINT_L for u in R4_JOINT_U] + list(R4_OTHER.values())
    ratios = []
    for c in variants[:o.rises_first or None]:
        cfg = at_load(o.base, 0.2, **c)
        q = compare(run, cfg, 100, cfg.T_fuel + 100.0, 100.0)
        ratios.append(q["rise_held"] / q["rise_let"])
    return {"rise_ratio_min": min(ratios), "rise_ratios": ratios, "n_variants": len(ratios)}


def study_short(run, o, data=None):
    """The cell of 0.1 m at 0.2 A/cm2, held against let go."""
    c = extrapolate(o, lambda n: compare(run, at_load(o.base, 0.2, L=o.short_length), n, 1123.0, 100.0))
    return {"c19_dU": c["dU"], "c19_dT": c["dT"], "c19_cross": c["cross"], "c19_rise_held": c["rise_held"],
            "len_short": o.short_length, "short": c}


def study_upstream(run, o, data=None):
    """Fraction of the methane reformed upstream at which the voltage change is zero."""
    return {"c20_upstream": zero_of(run, o, "upstream", 0.1, 0.6), "c20_half": voltage_change(run, o, upstream=0.5)}


def study_balances(run, o, data=None):
    """Voltage given up (mV) and enthalpy gap with the closed heat balance, without and with reverse reforming."""
    out, sets = {}, {}
    for name in ("closed", "reversible"):
        b = replace(o.base, balance=name) if o.base.balance == "paper" and not o.keep_balance else o.base
        cfg = at_load(b, 0.2)
        c = extrapolate(o, lambda n, k=cfg: compare(run, k, n, 1123.0, 100.0))
        ctrl = reference_controller(run.th, cfg)
        w = 1e3 * extrapolate(o, lambda n, k=b, q=ctrl: loop_value(run, replace(o, base=k), 0.2, q, n))
        sets[name], out[f"loss_{name}"] = dict(c, loop=w.real), -c["dU"]
        out[f"gap_{name}"] = abs(enthalpy_gap(run.state(cfg, o.grids[-1], 1123.0)))
    return dict(out, sets=sets)


def sensitivity(run, o, data, **changes):
    """Voltage given up at 0.2 A/cm2 (mV), real part of the reference loop at 0.2 and 0.3 A/cm2 (1/ks) and rms of the
    outlet temperature on the twelve printed states (K) for a cell with ``changes`` in its ``Config``."""
    oo = replace(o, base=replace(o.base, **changes))
    loops = [1e3 * extrapolate(oo, lambda n, j=j: loop_value(run, oo, j, reference_controller(run.th, at_load(oo.base, j)), n)).real
             for j in (0.2, 0.3)]
    dT = [run.state(at_load(oo.base, r.load_A_cm2, air=r.air_ratio), o.grid).report()["Tf"] - r.T_fuel_out_K
          for r in data["states"].itertuples()]
    loss = -extrapolate(oo, lambda n: compare(run, at_load(oo.base, 0.2), n)["dU"])
    return {"loss": loss, "loop_02": loops[0], "loop_03": loops[1], "T_rms": rms(dT)}


def study_set_point(run, o, data=None):
    """Highest outlet temperature (K) at 0.2 A/cm2 with a damped loop, and with a rise of at most 10 K/cm."""
    cfg = at_load(o.base, 0.2)
    ctrl = reference_controller(run.th, cfg)
    loop = find_roots(lambda T: extrapolate(o, lambda n: loop_value(run, o, 0.2, ctrl, n, T)).real, 1063.0, 1123.0,
                      n_scan=5, xtol=0.02)["roots"]
    rise = find_roots(lambda T: extrapolate(o, lambda n: run.state(cfg, n, T).report()["grad"]) - 10.0, 1063.0, 1123.0,
                      n_scan=5, xtol=0.02)["roots"]
    if len(loop) != 1 or len(rise) != 1:
        raise RuntimeError("not one set-point limit")
    return {"set_damped": loop[0], "set_rise": rise[0]}


def check_rows(run, names):  # codehealth: allow -- one table of names against the functions of this module
    """Every row of the check table, computed with the functions of this page."""
    th, out, b = run.th, {}, BASE
    for T in (1023.0, 1073.0):
        out[f"U0_{T:.0f}"], out[f"Kshift_{T:.0f}"] = th.U0(T), th.K("shift", T)
    for name, s in (("ox", "cell"), ("ref", "reform"), ("shift", "shift")):
        out[f"dH_{name}_1023"] = th.H(s, 1023.0)
    c = Cell(th, b, 2)
    out.update(cp_fuel_inlet_per_C=c.c_fuel, cp_air_inlet=c.c_air, feed_H2=c.feed["H2"] / c.n_feed,
               feed_CO2=c.feed["CO2"] / c.n_feed, residence_03=residence_time(th, at_load(b, 0.3)),
               residence_07=residence_time(th, at_load(b, 0.7)),
               ASR_cathode_1073=1e4 / (b.k_cathode * np.exp(-b.E_cathode / (R * 1073.0))),
               ASR_anode_1073=1e4 / (b.k_anode * np.exp(-b.E_anode / (R * 1073.0))))
    for T, peak in ((1073.0, 2.07), (1023.0, 1.36), (973.0, 0.823)):
        out.update({f"iso{T:.0f}_{k}": v for k, v in isothermal(th, b, T, peak).items()})
    for tag, k in (("CRT", 5 / c.n_feed * 1135 / 1023), ("yP", 1.0)):
        p = voltage_parts(th, b, 8880.0, 1135.0, 0.15 * k, 0.65 * k, 0.19)
        out[f"fig8_outlet_conc_{tag}"], out[f"fig8_outlet_anode_act_{tag}"] = p["conc anode"], p["act anode"]
    short = replace(b, L=0.1)
    let = [run.base(short, n, 1123.0).air for n in (100, 200)]
    cases = {"part1": (replace(b, air=8.5), None), "base": (b, None), "part1_yP": (replace(b, air=8.5, pressure="yP"), None),
             "OL03": (at_load(b, 0.3), None), "OL02": (at_load(b, 0.2), None), "OL07": (at_load(b, 0.7), None),
             "S05": (b, 1123.0), "S03": (at_load(b, 0.3), 1123.0), "S02": (at_load(b, 0.2), 1123.0),
             "S01": (at_load(b, 0.1), 1123.0), "S02_1073": (at_load(b, 0.2), 1073.0)}
    values = {k: run.value(*v) for k, v in cases.items()}
    values["L01_S05"] = {"lam": richardson(*let)}
    pairs = [[s.report() for s in run.pair(at_load(short, 0.2), n, 1123.0, 100.0)] for n in (100, 200)]
    values["L01_OL02"], values["L01_S02"] = (richardson(x, y) for x, y in zip(*pairs))
    for tag, v in values.items():
        out.update({f"{tag}_{k}": x for k, x in v.items()})
    for tag in ("S05", "S03", "S02", "S01", "S02_1073"):
        cfg, T = cases[tag]
        lin = [Linear(run.state(cfg, n, T)) for n in (100, 200)]

        def limit(fun):
            return richardson(*[fun(x) for x in lin])
        ref = reference_controller(th, cfg)
        out[f"{tag}_gain_outlet"], out[f"{tag}_gain_mean"] = limit(Linear.gain), limit(lambda x: x.gain(x.mean_plate()))
        ev = {"pole": Linear.cell_eigenvalue, "loop_ref": lambda x: x.loop_eigenvalue(ref),
              "loop_pi100": lambda x: x.loop_eigenvalue(SECONDS_PI)}
        for k, fun in ev.items():
            if f"{tag}_{k}_re" in names:
                w = limit(fun)
                out[f"{tag}_{k}_re"], out[f"{tag}_{k}_im"] = w.real, abs(w.imag)
        if tag == "S02":
            w = limit(lambda x: x.zero(1e-3 + 11e-3j))
            out["S02_zero_re"], out["S02_zero_im"] = w.real, abs(w.imag)
    out["critical_load_ref"] = 1e4 * study_critical(run, Options())["c12_load"]
    return {k: float(out[k]) for k in names}


def isothermal(th, cfg, T, peak):
    """Part I, Figs. 3 and 4: reformed gas (steam/carbon 2) without utilisation, one temperature; A/cm2, V, W/cm2."""
    g = composition(th, 0.0, 0.0, T)
    total = sum(g.values())

    def U(j):
        return voltage(th, cfg, j * 1e4, T, g["H2"] / total, g["H2O"] / total, O2)
    h = 1e-4
    top = find_roots(lambda j: (j + h) * U(j + h) - (j - h) * U(j - h), 0.2, 4.0, n_scan=20, xtol=1e-10)["roots"][0]
    zero = find_roots(U, 1.0, 9.0, n_scan=20)["roots"][0]
    return {"peak_power": top * U(top), "U_at_printed_peak": U(peak), "j_zero_voltage": zero}


STUDIES = {f.__name__[6:]: f for f in (study_rebuilt, study_message, study_cause, study_sign, study_curves, study_redraw,
                                       study_cell, study_loop, study_count, study_critical, study_growth,
                                       study_thermocouples, study_order, study_check, study_restarts, study_ends,
                                       study_short, study_upstream, study_balances, study_set_point, study_jump,
                                       study_identity, study_rises)}

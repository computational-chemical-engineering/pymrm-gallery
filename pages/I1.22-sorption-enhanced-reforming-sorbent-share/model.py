"""Fixed bed of reforming catalyst and CO2 sorbent (Ding and Alpay, 2000), and the account of the CO2 held.

The bed (Eqs. 5 to 15 of the paper) is solved with pymrm as one Newton system for a batch of beds:
fields of shape ``(n_z, n_bed, 8)`` with, per cell, the five mole fractions, the temperature, the
load of the sorbent and the total molar flux. The kinetic constants of Xu and Froment (1989) are
passed in as a table (page C2.1 holds them); this module loads no data and draws nothing.
"""

import warnings
from dataclasses import dataclass, replace

import numpy as np
import pymrm as mrm
import scipy.sparse as sp
from pymrm.checks import find_roots
from scipy.integrate import solve_ivp

R = 8.314462618                      # J/(mol K)
V_STP = 22414.0                      # ml/mol at 0 C and 1 atm (CHOSEN meaning of the paper's "STP")
SPECIES = ("CH4", "H2O", "H2", "CO", "CO2")
NU = np.array([[-1.0, -1, 3, 1, 0], [-1, -2, 4, 0, 1], [0, -1, 1, -1, 1]])   # Eqs. 1 to 3
DH = (206e3, 164.9e3, -41e3)         # J/mol at 298 K, p. 3930
D_R, L_R = 1.27e-2, 0.22             # m, Table 2
AREA = np.pi / 4 * D_R**2            # m2
VOLUME = AREA * L_R                  # m3
RHO_CAT, RHO_SORB = 139.0, 609.3     # kg of catalyst, of sorbent per m3 of bed, Table 2
EPS_B, EPS_T = 0.47, 0.64            # Table 2
C_PG, C_PS = 42.0, 850.0             # J/(mol K), J/(kg K), Table 2
K_G, K_S = 0.09, 0.3                 # W/(m K), Table 2
MU_G = 2.87e-5                       # Pa s, Table 2
M_CH4, M_H2O = 0.016043, 0.018015    # kg/mol
T_ISOTHERM = (673.0, 753.0)          # K, range of the companion paper's isotherms
F_BASE = 250.0 / V_STP / 60          # mol CH4/s, caption of Fig. 2


class Kinetics:
    """Rate law of Xu and Froment (Eqs. 6a to 6d of the paper) in SI units.

    Parameters
    ----------
    table : pandas.DataFrame
        Constants ``k1, k2, k3, K_CO, K_H2, K_CH4, K_H2O`` with columns ``symbol``, ``A`` and
        ``E_or_dH_kJ_per_mol`` (kmol, bar, h, kg), as stored by page C2.1.
    """

    def __init__(self, table):
        t = table.set_index("symbol")
        self.const = {s: (float(t.loc[s, "A"]), 1e3 * float(t.loc[s, "E_or_dH_kJ_per_mol"])) for s in t.index}

    def arr(self, name, T):
        """Arrhenius or van 't Hoff value of a constant at ``T`` (K)."""
        a, e = self.const[name]
        return a * np.exp(-e / (R * T))

    @staticmethod
    def equilibrium(T):
        """K_I (bar2), K_II (bar2) and K_III (-): the correlations that page C2.1 uses."""
        k1, k3 = np.exp(30.114 - 26830.0 / T), np.exp(4400.0 / T - 4.036)
        return k1, k1 * k3, k3

    def rates(self, p, T):
        """Rates R_I, R_II, R_III (mol/(kg s)), last axis; ``p`` in bar, species on the last axis."""
        c, w, h, o, d = np.moveaxis(p, -1, 0)
        h = np.maximum(h, 1e-8)      # guards the inverse powers; not active in an accepted state
        k1, k2, k3 = self.equilibrium(T)
        den = (1 + self.arr("K_CO", T) * o + self.arr("K_H2", T) * h + self.arr("K_CH4", T) * c
               + self.arr("K_H2O", T) * w / h)
        f = 1e3 / 3600 / den**2
        # the paper's k_II is k3 of Xu and Froment, its k_III is their k2 (they number the shift 2)
        return np.stack([self.arr("k1", T) * f / h**2.5 * (c * w - h**3 * o / k1),
                         self.arr("k3", T) * f / h**3.5 * (c * w * w - h**4 * d / k2),
                         self.arr("k2", T) * f / h * (o * w - h * d / k3)], axis=-1)


# NIST Webbook Shomate coefficients A..H (T/1000 in K; kJ/mol for H), gas phase: CH4 and CO to 1300 K, H2O 500 to 1700 K,
# CO2 to 1200 K, H2 to 1000 K. The enthalpy relative to 298.15 K is A t + B t^2/2 + C t^3/3 + D t^4/4 - E/t + F - H.
SHOMATE = {
    "CH4": (-0.703029, 108.4773, -42.52157, 5.862788, 0.678565, -76.84376, 158.7163, -74.87310),
    "H2O": (30.09200, 6.832514, 6.793435, -2.534480, 0.082139, -250.8810, 223.3967, -241.8264),
    "H2": (33.066178, -11.363417, 11.432816, -2.772874, -0.158558, -9.980797, 172.707974, 0.0),
    "CO": (25.56759, 6.096130, 4.054656, -2.671301, 0.131021, -118.0089, 227.3665, -110.5271),
    "CO2": (24.99735, 55.18696, -33.69137, 7.948387, -0.136638, -403.6075, 228.2431, -393.5224),
}


def reaction_heats(T):
    """Heats of reactions 1 to 3 (J/mol) at ``T`` from the heats at 298 K of the paper and the NIST heat capacities."""
    def dh(sp_, t):
        a, b, c, d, e, f, _, h = SHOMATE[sp_]
        t = t / 1000
        return 1e3 * (a * t + b * t**2 / 2 + c * t**3 / 3 + d * t**4 / 4 - e / t + f - h)
    return tuple(d0 + sum(n * dh(s_, T) for n, s_ in zip(nu, SPECIES)) for d0, nu in zip(DH, NU))


def static_conductivity(T=700.0, d_p=3.57e-4):
    """Static effective conductivity K_z0 (W/(m K)), companion paper Eqs. 3b to 3d."""
    e, beta, phi, gam = 0.35, 0.95, 0.2, 0.667
    h_rv = 0.1952 / (1 + EPS_B / (2 * (1 - EPS_B)) * (1 - e) / e) * (T / 100) ** 3
    h_rs = 0.1952 * e / (2 - e) * (T / 100) ** 3
    return K_G * (EPS_B * (1 + beta * h_rv * d_p / K_G)
                  + beta * (1 - EPS_B) / (1 / (1 / phi + d_p * h_rs / K_G) + gam * K_G / K_S))


def wall_coefficient(G, d_p=3.57e-4):
    """Re_p, the two terms of Eqs. 10 and 11, and their sum U0 (W/(m2 K)) at mass flux ``G`` (kg/(m2 s))."""
    re = G * d_p / MU_G
    a = 2.03 * re**0.8 * np.exp(-6 * d_p / D_R) * K_G / D_R
    b = 6.15 * static_conductivity(700.0, d_p) / D_R
    return re, a, b, a + b


@dataclass(frozen=True)
class Case:
    """One bed and its feed; the defaults are the base run (caption of Fig. 2) with Table 2 as printed."""

    ratio: float = 6.0               # H2O per CH4 in the feed
    T: float = 723.15                # K: wall, feed and start temperature
    P: float = 445.7                 # kPa at the outlet
    F: float = F_BASE                # mol CH4/s
    activity: float = 1.0            # multiplies the three rates
    rho_cat: float = RHO_CAT         # kg/m3
    rho_sorb: float = RHO_SORB       # kg/m3
    sorbent: bool = True             # False: the same bed, the solid takes up nothing
    U0: float | None = None          # W/(m2 K); None: Eqs. 10 and 11 at the run's flow
    k: float = 0.2                   # 1/s, linear driving force
    m: float = 0.65                  # mol/kg
    b: float = 2.36e-4               # 1/Pa
    H_ad: float = -17000.0           # J/mol
    dH: tuple = DH                   # J/mol
    D_z: float = 1e-4                # m2/s
    K_z: float | None = None         # W/(m K); None: Eq. 9
    d_p: float = 3.57e-4             # m
    rho_heat: float | None = None    # kg/m3 of solid in the heat capacity; None: catalyst plus sorbent
    rho_heat_bare: float | None = None   # the same for the bed without uptake; None: equal beds (CHOSEN)
    isothermal: bool = False
    printed_flow: bool = False       # heat balance with the flow term as printed in Eq. 8: C_pg d(N T)/dz, without - C_pg T dN/dz
    wall_defect: bool = False        # break row: wall term times 1 - sqrt(dz/L), an error of order 1/2

    @property
    def G(self):
        """Superficial mass flux, kg/(m2 s)."""
        return self.F / AREA * (M_CH4 + self.ratio * M_H2O)

    @property
    def wall(self):
        """Wall coefficient used, W/(m2 K)."""
        return wall_coefficient(self.G, self.d_p)[3] if self.U0 is None else self.U0

    def without(self):
        """The bed without uptake: same solids and heat capacity (CHOSEN); uptake constants set to defaults."""
        heat = self.rho_heat if self.rho_heat_bare is None else self.rho_heat_bare
        return replace(self, sorbent=False, k=0.2, m=0.65, b=2.36e-4, H_ad=-17000.0, rho_heat=heat, rho_heat_bare=None)

    def more(self, sorbent=1.0, catalyst=1.0):
        """The bed with the sorbent mass or the catalyst activity multiplied."""
        return replace(self, rho_sorb=self.rho_sorb * sorbent, activity=self.activity * catalyst)


def faces(n, stretch=2.0):
    """``n + 1`` cell faces from 0 to the bed length, narrow at the inlet where the cold spot forms."""
    return L_R * np.expm1(stretch * np.arange(n + 1) / n) / np.expm1(stretch)


class Beds:
    """A batch of beds on one grid, solved as one Newton system of shape ``(n, n_bed, 8)``.

    The last axis holds y_CH4, y_H2O, y_H2, y_CO, y_CO2, T/100 K, q (mol/kg) and N/N_feed. The mole
    fractions sum to one in every cell; that algebraic equation fixes the total flux N.

    Parameters
    ----------
    cases : sequence of Case
    kin : Kinetics
    n : int
        Number of cells.
    """

    T_S = 100.0

    def __init__(self, cases, kin, n):
        self.cases, self.kin, self.n, self.nb = list(cases), kin, n, len(cases)
        nb = self.nb
        self.z_f = faces(n)
        self.dz = np.diff(self.z_f)
        self.z = 0.5 * (self.z_f[1:] + self.z_f[:-1])

        def col(f):
            return np.array([f(c) for c in self.cases], dtype=float)
        self.N0 = col(lambda c: c.F / AREA * (1 + c.ratio))
        self.F0 = col(lambda c: c.F / AREA)
        self.T0 = col(lambda c: c.T)
        self.feed = np.array([[1, c.ratio, 0, 0, 0] for c in self.cases]) / (1 + col(lambda c: c.ratio)[:, None])
        self.act = col(lambda c: c.activity * c.rho_cat)[:, None]
        self.rho_s = col(lambda c: c.rho_sorb * c.sorbent)
        self.takes_up = col(lambda c: c.sorbent)
        self.k, self.m, self.b, self.H_ad = (col(lambda c, a=a: getattr(c, a)) for a in ("k", "m", "b", "H_ad"))
        self.dH = np.array([c.dH for c in self.cases])
        self.D = col(lambda c: c.D_z)
        self.iso = col(lambda c: c.isothermal)
        self.fl = np.tile(1.0 - col(lambda c: c.printed_flow), n)       # 0 for the flow term as printed in Eq. 8
        self.heat = C_PS * col(lambda c: c.rho_cat + c.rho_sorb if c.rho_heat is None else c.rho_heat)
        # Eq. 9 with Pr Re_p k_g = C_pg N d_p and a = 0.5
        self.K = col(lambda c: static_conductivity(700.0, c.d_p) + 0.5 * C_PG * c.F / AREA * (1 + c.ratio) * c.d_p
                     if c.K_z is None else c.K_z)
        self.wall = 4 * col(lambda c: c.wall) / D_R * (
            1 - col(lambda c: c.wall_defect) * np.sqrt(self.dz / L_R)[:, None])
        # Eqs. 14b and 14c: pressure from the inlet velocity, constant in time; P_L at the outlet (Pa)
        dp, P = col(lambda c: c.d_p), 1e3 * col(lambda c: c.P)
        u0 = self.N0 * R * self.T0 / P
        k_d = 150 * MU_G * (1 - EPS_B) ** 2 / (dp**2 * EPS_B**3)
        k_v = 1.75 * (1 - EPS_B) * col(lambda c: c.G) / u0 / (dp * EPS_B**3)
        self.P = P + (k_d * u0 + k_v * u0**2) * (L_R - self.z)[:, None]
        self._build_operators()

    def _build_operators(self):
        n, nb = self.n, self.nb
        s5, s1 = (n, nb, 5), (n, nb, 1)
        flat = {"a": 1, "b": 0, "d": 0}                                      # no gradient
        # inlet, Eq. 15a: total flux N y_feed enters, so the convected face value is the feed and the
        # dispersive flux at z = 0 is zero; outlet, Eq. 15d: dy/dz = 0, the last cell flows out
        self.up_y, up_b = mrm.construct_convflux_upwind(s5, self.z_f, bc=({"a": 0, "b": 1, "d": self.feed[None]},
                                                                          {"outflow": True}))
        self.up_y_b = up_b.toarray().ravel()
        self.grad_y = mrm.construct_grad(s5, self.z_f, bc=(flat, flat))[0]
        self.div_y = mrm.construct_div(s5, self.z_f)                          # nu = 0, Cartesian
        # the same for the heat, Eqs. 15b and 15e, with the feed temperature
        self.up_T, up_b = mrm.construct_convflux_upwind(
            s1, self.z_f, bc=({"a": 0, "b": 1, "d": self.T0[None, :, None] / self.T_S}, {"outflow": True}))
        self.up_T_b = up_b.toarray().ravel()
        self.div_1 = mrm.construct_div(s1, self.z_f)
        kz = sp.diags_array(np.tile(self.K, n + 1), format="csc")
        self.cond = -self.div_1 @ kz @ mrm.construct_grad(s1, self.z_f, bc=(flat, flat))[0]
        # total flux at the faces: feed at z = 0, the cell's own unknown at its downstream face
        self.to_face = sp.diags_array([np.ones(n * nb)], offsets=[-nb], shape=((n + 1) * nb, n * nb), format="csc")
        self.N_in = np.concatenate([np.ones(nb), np.zeros(n * nb)])
        # selections of one field from all unknowns, and their transposes: rows and columns of the identity
        idx = np.arange(n * nb * 8).reshape(n, nb, 8)
        j_y, j_T, j_N = idx[..., :5].ravel(), idx[..., 5].ravel(), idx[..., 7].ravel()
        one = sp.eye_array(idx.size, format="csc")
        self.S_y, self.S_T, self.S_N = one[j_y], one[j_T], one[j_N]
        self.S_yt, self.S_Tt = one[:, j_y], one[:, j_T]
        self.rep = sp.kron(sp.eye_array((n + 1) * nb, format="csc"), np.ones((5, 1)), format="csc")
        self.Nf_S = self.rep @ self.to_face @ self.S_N
        self.Nf_1 = self.to_face @ self.S_N
        self.mean = sp.diags_array([np.full(n * nb, 0.5), np.full(n * nb, 0.5)], offsets=[0, -nb],
                                   shape=((n + 1) * nb, n * nb), format="csc")   # end faces unused: no gradient
        self.numjac = mrm.NumJac((n, nb, 8))
        self.c_ref = self.P[-1] / (R * self.T0)
        self.t_ref = (EPS_T * self.c_ref)[None, :, None]

    def stored(self, x):
        """What accumulates per cell: gas concentrations (mol/m3), T/100 K and the load."""
        w = x.copy()
        w[..., :5] = x[..., :5] * (self.P / (R * x[..., 5] * self.T_S))[..., None]
        w[..., 7] = 0.0
        return w

    def _local(self, x, w_old, h):
        """Accumulation, reaction, uptake and wall exchange: everything that stays inside a cell."""
        T, q = x[..., 5] * self.T_S, x[..., 6]
        y = x[..., :5]
        c = self.P / (R * T)
        r = self.kin.rates(y * (self.P / 1e5)[..., None], T) * self.act
        p = y[..., 4] * self.P
        dq = self.k * (self.m * self.b * p / (1 + self.b * p) - q) * self.takes_up         # Eqs. 12 and 13
        out = np.empty_like(x)
        out[..., :5] = EPS_T * (y * c[..., None] - w_old[..., :5]) / h - r @ NU
        out[..., 4] += self.rho_s * dq
        out[..., :5] /= self.t_ref
        cap = self.heat + EPS_T * c * C_PG
        heat = -(r * self.dH).sum(-1) - self.rho_s * self.H_ad * dq + self.wall * (self.T0 - T)
        out[..., 5] = np.where(self.iso > 0, x[..., 5] - self.T0 / self.T_S,
                               cap / self.heat * (x[..., 5] - w_old[..., 5]) / h - heat / self.heat / self.T_S)
        out[..., 6] = (q - w_old[..., 6]) / h - dq
        out[..., 7] = y.sum(-1) - 1
        return out

    def residual(self, x, w_old, h):
        """Residual and Jacobian of one implicit stage: ``stored(x) = w_old + h * rate(x)``."""
        x = x.reshape(self.n, self.nb, 8)
        g, jac = self.numjac(lambda u: self._local(u, w_old, h), x)
        y, th = x[..., :5].ravel(), x[..., 5].ravel()
        nf = self.to_face @ x[..., 7].ravel() + self.N_in                      # N/N_feed at the faces
        row = np.tile(np.repeat(self.N0 / self.t_ref[0, :, 0], 5), self.n + 1)  # flux scale per species row
        y_f, gy = self.up_y @ y + self.up_y_b, self.grad_y @ y
        c = self.P.ravel() / (R * th * self.T_S)
        disp = np.repeat((self.mean @ c) * np.tile(self.D / self.t_ref[0, :, 0], self.n + 1), 5)
        nf5 = np.repeat(nf, 5) * row
        g = g.ravel() + self.S_yt @ (self.div_y @ (nf5 * y_f - disp * gy))
        j_y = self.div_y @ (sp.diags_array(nf5, format="csc") @ self.up_y
                            - sp.diags_array(disp, format="csc") @ self.grad_y)
        dc = np.repeat(np.tile(self.D / self.t_ref[0, :, 0], self.n + 1), 5) * gy
        j_c = self.div_y @ sp.diags_array(dc, format="csc") @ self.rep @ self.mean @ sp.diags_array(c / th, format="csc")
        j_n = self.div_y @ sp.diags_array(y_f * row, format="csc") @ self.Nf_S
        # heat: C_pg N dT/dz = C_pg [d(N T)/dz - T dN/dz]; the printed Eq. 8 has C_pg d(N T)/dz only (printed_flow)
        keep = np.tile((1 - self.iso) / self.heat, self.n)
        flow = np.tile(C_PG * self.N0, self.n + 1)
        t_f, div_n = self.up_T @ th + self.up_T_b, self.div_1 @ (flow * nf)
        g += self.S_Tt @ (keep * (self.div_1 @ (flow * nf * t_f) - self.fl * th * div_n + self.cond @ th))
        kp = sp.diags_array(keep, format="csc")
        j_t = kp @ (self.div_1 @ sp.diags_array(flow * nf, format="csc") @ self.up_T
                    - sp.diags_array(self.fl * div_n, format="csc") + self.cond)
        j_tn = kp @ (self.div_1 @ sp.diags_array(flow * t_f, format="csc")
                     - sp.diags_array(self.fl * th, format="csc") @ self.div_1 @ sp.diags_array(flow, format="csc")) @ self.Nf_1
        jac = jac + self.S_yt @ (j_y @ self.S_y + j_c @ self.S_T + j_n) + self.S_Tt @ (j_t @ self.S_T + j_tn)
        return g, jac

    def start(self):
        """Clean bed at T_0 with steam and hydrogen in the feed's H2O : CH4 ratio (Eq. 14, Table 1 note a)."""
        x = np.zeros((self.n, self.nb, 8))
        x[..., 0], x[..., 1], x[..., 2] = 1e-9, [c.ratio for c in self.cases], 1.0
        x[..., 3], x[..., 4] = 1e-9, 1e-9
        x[..., :5] /= x[..., :5].sum(-1, keepdims=True)
        x[..., 5], x[..., 7] = self.T0 / self.T_S, 1.0
        return x

    def observe(self, x):
        """Conversion from the reaction rates, outlet flows per CH4 fed, mean load and temperatures."""
        T = x[..., 5] * self.T_S
        r = self.kin.rates(x[..., :5] * (self.P / 1e5)[..., None], T) * self.act
        out = x[-1, :, 7:8] * x[-1, :, :5] * (self.N0 / self.F0)[:, None]      # outflow face: the last cell
        return np.concatenate([(((r[..., 0] + r[..., 1]) * self.dz[:, None]).sum(0) / self.F0)[:, None], out,
                               (x[..., 6] * self.dz[:, None]).sum(0)[:, None] / L_R,
                               T.min(0)[:, None], T[-1][:, None]], axis=1)

    # codehealth: allow params -- time-step controls
    def run(self, t_end=600.0, at=(), dt0=0.05, grow=1.12, dt_max=8.0, tol=1e-5):
        """March with SDIRK2 (both stages implicit). Steps grow from ``dt0`` by ``grow`` to ``dt_max``.

        Returns
        -------
        dict
            ``t``; per bed on axis 1: ``X``, ``out`` (5 species), ``q``, ``T_min``, ``T_out``;
            ``T_at`` (profiles at the times ``at``) and ``x`` (the last state).
        """
        a = 1 - 1 / np.sqrt(2)
        x, t, dt = self.start(), 0.0, dt0
        stops = sorted({*at, t_end})
        rec, prof, times = [self.observe(x)], {}, [0.0]
        low = np.zeros(8)
        low[5], low[6], low[7] = 3.0, -1e-6, -np.inf
        self.iterations, self.min_h2 = 0, np.inf
        slope = None

        def stage(w, h, guess):
            s = mrm.newton(lambda u: self.residual(u, w, h), guess, tol=tol, backward_tol=1e-5, maxfev=40,
                           bounds=(np.broadcast_to(low, guess.shape), np.full(guess.shape, np.inf)))
            if not s.success:
                raise RuntimeError(f"newton failed at t = {t:.3g} s: {s.message}")
            self.iterations += s.nit
            return s.x.reshape(self.n, self.nb, 8)

        while t < t_end - 1e-9:
            h = min(dt, min(s for s in stops if s > t + 1e-9) - t)
            w0 = self.stored(x)
            x1 = stage(w0, a * h, x if slope is None else np.maximum(x + a * h * slope, 0.5 * x))
            rate = (self.stored(x1) - w0) / (a * h)
            x2 = stage(w0 + (1 - a) * h * rate, a * h, np.maximum(x1 + (1 - a) / a * (x1 - x), 0.5 * x1))
            slope, x = (x2 - x) / h, x2
            t += h
            dt = min(dt * grow, dt_max)
            times.append(t)
            rec.append(self.observe(x))
            self.min_h2 = min(self.min_h2, float((x[..., 2] * self.P).min() / 1e5))
            for s in at:
                if abs(s - t) < 1e-9:
                    prof[s] = x[..., 5] * self.T_S
        if self.min_h2 < 1e-6:
            raise RuntimeError("hydrogen pressure near the guard of the rate law: the result depends on it")
        rec = np.array(rec)
        return {"t": np.array(times), "X": rec[..., 0], "out": rec[..., 1:6], "q": rec[..., 6],
                "T_min": rec[..., 7], "T_out": rec[..., 8], "T_at": prof, "x": x}


def crossing(t, y, level, after=5.0):
    """First time after ``after`` at which the step values ``y`` pass ``level`` upwards (linear between steps).

    Returns nan when ``y`` is already at or above ``level`` at ``after``, so that the level was passed before it.
    """
    if np.interp(after, t, y) >= level:
        return float("nan")
    up = np.flatnonzero((y[1:] > level) & (t[1:] > after))
    if up.size == 0:
        raise ValueError("the outlet flow does not reach the level before the end time")
    i = up[0]
    return float(t[i] + (level - y[i]) / (y[i + 1] - y[i]) * (t[i + 1] - t[i])) if y[i] < level else float(t[i + 1])


# codehealth: allow params -- the two runs and their clock
def account(case, t, a, b, t_end=None):
    """The CO2 account of a bed with uptake (``a``) against the same bed without (``b``).

    ``a`` and ``b`` are dicts with ``X``, ``out`` and ``q`` over the times ``t``. Moles in mmol.
    ``share`` is extra methane converted over CO2 held, both from 0 to the end time.
    """
    f = case.F * 1e3

    def integral(y):
        return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))])
    ia, ib = integral(a["X"]), integral(b["X"])
    extra = (ia - ib) * f
    held = a["q"] * case.rho_sorb * VOLUME * 1e3
    slipped = integral((b["out"][:, 3:].sum(1) - a["out"][:, 3:].sum(1))) * f
    e = len(t) - 1 if t_end is None else int(np.flatnonzero(np.isclose(t, t_end))[0])
    cs = a["out"][e, 4]
    t5, th = crossing(t, a["out"][:, 4], 0.05 * cs), crossing(t, a["out"][:, 4], 0.5 * cs)

    def at(s, y):
        return float(np.interp(s, t, y))
    return {
        "X_steady": float(b["X"][e]), "X60": at(60.0, a["X"]), "t_half": th, "t5": t5,
        "extra": float(extra[e]), "held": float(held[e]), "share": float(extra[e] / held[e]),
        "balance": float((held[e] - extra[e] - slipped[e]) / held[e]),
        "rule_half": 1 - at(th, ib) / at(th, ia), "rule5": 1 - at(t5, ib) / at(t5, ia),
        "rule5_moment": 1 - at(t5, b["X"]) / at(t5, a["X"]),          # E(t) of the paper at one moment, the misuse
        "late": float(1 - at(0.9 * t[e], held) / held[e]),            # share of the final load still taken up in the last tenth
        "share5": at(t5, extra) / at(t5, held), "load5": at(t5, held) / float(held[e]),
        "H2_per_extra": float(np.trapezoid((a["out"][:, 2] - b["out"][:, 2])[:e + 1], t[:e + 1]) * f / extra[e]),
        "T_out": float(b["T_out"][e]), "T_min": float(b["T_min"][e]),
        "loaded": float(a["out"][e, 4] / b["out"][e, 4]),
    }


# codehealth: allow params -- cases, grid and end times
def run_accounts(cases, kin, n, t_end=600.0, ends=None, keep=False, **steps):
    """Accounts of a list of cases, each with and without uptake, solved as one batch.

    Beds without uptake that several cases share are solved once. ``ends`` gives an own end time per case.
    ``steps`` goes to :meth:`Beds.run`.
    """
    beds = list(dict.fromkeys([c for c in cases] + [c.without() for c in cases]))
    ends = [t_end] * len(cases) if ends is None else ends
    s = Beds(beds, kin, n).run(max(ends), at=tuple(ends), **steps)

    def part(c):
        j = beds.index(c)
        return {k: s[k][:, j] for k in ("X", "out", "q", "T_min", "T_out")}
    res = []
    for c, e in zip(cases, ends):
        res.append(account(c, s["t"], part(c), part(c.without()), e))
        if keep:
            res[-1].update(t=s["t"], a=part(c), b=part(c.without()))
    return res


def extrapolated(coarse, fine):
    """Richardson for first order in the cell size: 2 fine - coarse, for every scalar of two accounts."""
    return [{k: 2 * f[k] - c[k] for k in f if np.isscalar(f[k])} for c, f in zip(coarse, fine)]


# ------------------------------------------------------------------ equilibrium and the limit of the share
def _co2_made(x, a, ratio, k3):
    """CO2 made per CH4 fed at shift equilibrium, for conversion ``x``; ``a`` = p/(P - p) of the CO2 left, or None."""
    if a is None:                    # no uptake: (3x + z) z = K3 (x - z)(r - x - z)
        qa, qb, qc = k3 - 1, k3 * ratio + 3 * x, k3 * x * (ratio - x)
    else:                            # CO2 at the partial pressure p, the rest taken up
        qa, qb, qc = k3 + a, k3 * ratio + a * (1 + ratio - x), k3 * x * (ratio - x) - 3 * a * x * (1 + ratio + 2 * x)
    return 2 * qc / (qb + np.sqrt(qb**2 - 4 * qa * qc))


def equilibrium(T, ratio, P):
    """Conversion of methane and CO2 made per CH4 fed at equilibrium; ``T`` in K, ``P`` in kPa."""
    _, k2, k3 = Kinetics.equilibrium(T)

    def f(x):
        z, n = _co2_made(x, None, ratio, k3), 1 + ratio + 2 * x
        return (2 * np.log(P / 100 / n) + 4 * np.log(3 * x + z) + np.log(z) - np.log(1 - x)
                - 2 * np.log(ratio - x - z) - np.log(k2))
    roots = find_roots(f, 1e-6, min(1.0, ratio / 2) - 1e-9, xtol=1e-15)["roots"]
    if len(roots) != 1:
        raise ValueError(f"{len(roots)} equilibrium conversions found")
    return roots[0], float(_co2_made(roots[0], None, ratio, k3))


def _check_temperature(T):
    if not T_ISOTHERM[0] <= T <= T_ISOTHERM[1]:
        warnings.warn(f"{T:.1f} K is outside {T_ISOTHERM[0]:g} to {T_ISOTHERM[1]:g} K, the range of the "
                      "companion paper's isotherms", stacklevel=3)


WINDOW_MARGIN = 0.1                    # the pressures and feeds of the paper's runs, widened by this fraction, make the window of ``bed_share``


def _check_feed_window(P, F):
    """Warn for a pressure (kPa) or a methane feed (mol/s) outside the runs of the paper (``CONDITIONS``), widened by :data:`WINDOW_MARGIN`."""
    runs = [Case(**kw) for kw in CONDITIONS.values()]
    for what, value, unit, key in (("pressure", P, "kPa", "P"), ("methane feed", F, "mol/s", "F")):
        values = [getattr(c, key) for c in runs]
        lo, hi = (1 - WINDOW_MARGIN) * min(values), (1 + WINDOW_MARGIN) * max(values)
        if not lo <= value <= hi:
            warnings.warn(f"the {what} {value:g} {unit} is outside {lo:.3g} to {hi:.3g} {unit}, the range of the paper's runs; check the units",
                          stacklevel=3)


# codehealth: allow params -- physical state of the feed
def share_limit(T=723.15, ratio=6.0, P=445.7, b=2.36e-4, n=3000):
    """Share of the CO2 held that stands for extra methane when reaction and uptake are infinitely fast.

    Constant temperature and pressure, no dispersion, clean sorbent at the start, filled to the end.
    States leave the bed in the order of the lower convex envelope of q(s), with s the carbon still in
    the gas per methane fed. The capacity of the isotherm cancels, its affinity ``b`` (1/Pa) does not.
    Raises ``ValueError`` for fewer than two H2O per CH4. Warns outside the temperature range of the isotherms.
    """
    if ratio < 2:
        raise ValueError("less than two H2O per CH4: complete conversion to CO2 is not possible")
    _check_temperature(T)
    _, k2, k3 = Kinetics.equilibrium(T)
    x0, z0 = equilibrium(T, ratio, P)
    y0 = z0 / (1 + ratio + 2 * x0)
    d = y0 * np.geomspace(1e-9, 1.0, n)                 # mole fraction of CO2 along the front
    a = d / (1 - d)

    def terms(u):
        x = -np.expm1(u)                                # u = ln(1 - x)
        z = _co2_made(x, a, ratio, k3)
        moles = (1 + ratio + 2 * x - z) / (1 - d)
        return x, z, moles, (2 * np.log(P / 100 / moles) + 4 * np.log(3 * x + z) + np.log(d * moles) - u
                             - 2 * np.log(ratio - x - z) - np.log(k2))
    lo, hi = np.full(n, -60.0), np.full(n, np.log1p(-x0) + 1e-12)
    for _ in range(80):                                 # bisection: the residual falls with u at every d
        mid = 0.5 * (lo + hi)
        up = terms(mid)[3] > 0
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    x, z, moles, _ = terms(0.5 * (lo + hi))
    s = np.concatenate([[0.0], 1 - z + d * moles])
    q = np.concatenate([[0.0], b * d * P * 1e3 / (1 + b * d * P * 1e3)])
    x = np.concatenate([[1.0], x])
    hull = [0]
    for i in range(1, n + 1):
        while len(hull) > 1 and ((q[hull[-1]] - q[hull[-2]]) * (s[i] - s[hull[-2]])
                                 >= (q[i] - q[hull[-2]]) * (s[hull[-1]] - s[hull[-2]])):
            hull.pop()
        hull.append(i)
    t = np.diff(q[hull]) / np.diff(s[hull])
    return float(((1 - x0) * t[0] + np.sum((x[hull][1:-1] - x0) * np.diff(t))) / q[-1])


# ------------------------------------------------------------------ the function to reuse
# codehealth: allow params -- the inputs of a bed, one by one, for reuse
def bed_share(kin, catalyst_g, sorbent_g, F_CH4, ratio, T, P, U0, k, t_end=600.0, m=0.65, b=2.36e-4, activity=1.0,
              n=(30, 60)):
    """Extra methane, CO2 held and the share for one filling of a bed in the paper's tube.

    Parameters
    ----------
    kin : Kinetics
    catalyst_g, sorbent_g : float
        Masses in the tube of 12.7 mm by 0.22 m, in g; the heat capacity follows the masses.
    F_CH4 : float
        Methane feed, mol/s.
    ratio, T, P : float
        H2O per CH4, temperature (K) of feed, wall and start, pressure (kPa).
    U0 : float or None
        Wall coefficient, W/(m2 K); None for Eqs. 10 and 11.
    k : float
        Linear driving force constant, 1/s.
    t_end : float
        End time, s.
    m, b : float
        Capacity (mol/kg) and affinity (1/Pa) of the isotherm.
    activity : float
        Factor on all rates: 1 for the reference catalyst of Xu and Froment, 2.246 for their fresh one.

    Returns
    -------
    dict
        ``extra`` and ``held`` (mmol), ``share``, ``share5`` (stopped at 5 % slip), ``X_steady``, ``t_half``.

    Raises
    ------
    ValueError
        For masses, feed, ratio or rates that are not positive, a ratio below 2, or an end time at which
        the bed is not full (outlet CO2 below 99 % of the bed without uptake, or more than 0.5 % of the final load taken up in the last tenth of the time).

    Warns
    -----
    UserWarning
        For a temperature outside 673 to 753 K, where the isotherm was not measured, and for a pressure or a methane feed
        outside the range of the paper's runs (308 to 721.5 kPa, space times 5.37 to 17.89 g h/mol on 7.2 g of catalyst,
        both widened by 10 %), which is what a pressure in bar or a feed in mol/min gives.
    """
    if min(catalyst_g, sorbent_g, F_CH4, ratio, T, P, k, m, b, activity) <= 0 or (U0 is not None and U0 < 0):
        raise ValueError("masses, feed, ratio, temperature, pressure and rate constants must be positive")
    if ratio < 2:
        raise ValueError("less than two H2O per CH4: complete conversion to CO2 is not possible")
    _check_temperature(T)
    _check_feed_window(P, F_CH4)
    c = Case(ratio=ratio, T=T, P=P, F=F_CH4, rho_cat=catalyst_g / VOLUME / 1e3, rho_sorb=sorbent_g / VOLUME / 1e3,
             U0=U0, k=k, m=m, b=b, activity=activity)
    try:
        two = [run_accounts([c], kin, i, t_end)[0] for i in n]
    except ValueError as err:
        raise ValueError(f"the bed is not full at t_end = {t_end:g} s: {err}") from err
    if two[-1]["loaded"] < 0.99:
        raise ValueError(f"the bed is not full at t_end = {t_end:g} s: the outlet carries "
                         f"{100 * two[-1]['loaded']:.1f} % of the CO2 flow of the bed without uptake")
    if two[-1]["late"] > 0.005:
        raise ValueError(f"the bed is not full at t_end = {t_end:g} s: it still takes up CO2 "
                         f"({100 * two[-1]['late']:.1f} % of the final load in the last tenth of the time)")
    r = extrapolated(two[:1], two[1:])[0]
    return {key: r[key] for key in ("extra", "held", "share", "share5", "X_steady", "t_half")}


# ------------------------------------------------------------------ validation and the published curves
def plug_flow(case, kin):
    """Steady bed without uptake, dispersion, conduction and pressure drop: (conversion, outlet T) by an ODE."""
    f0, p = case.F / AREA, case.P / 100
    feed = np.array([1.0, case.ratio, 0, 0, 0])

    def rhs(z, s):
        n = np.maximum(feed + s[:3] @ NU, 1e-12)
        r = kin.rates(n / n.sum() * p, s[3]) * case.activity * case.rho_cat
        return [*(r / f0), (-(r @ np.array(case.dH)) + 4 * case.wall / D_R * (case.T - s[3])) / (f0 * n.sum() * C_PG)]
    s = solve_ivp(rhs, (0, L_R), [0, 1e-7, 0, case.T], method="Radau", rtol=1e-10, atol=1e-12)
    if s.status != 0:
        raise RuntimeError(s.message)
    return float(s.y[0, -1] + s.y[1, -1]), float(s.y[3, -1])


# codehealth: allow params -- a profile and its reading
def wall_from_profile(z, T, X, T_w=735.0, case=Case(), literal=False):
    """Wall coefficient (W/(m2 K)) that closes the steady heat balance over a temperature profile, no kinetics.

    Heat through the wall = reaction heat (all methane to CO2, reaction 2) plus the change of the gas heat.
    ``literal=True`` takes d(N C_pg T)/dz of Eq. 8 as printed; else C_pg N dT/dz with the mean gas flow.
    """
    area = np.trapezoid(T_w - T, z) * np.pi * D_R
    n0 = 1 + case.ratio
    if literal:
        gas = (n0 + 2 * X) * T[-1] - n0 * T_w
    else:
        gas = (n0 + X) * (T[-1] - T_w)
    return float(case.F * (X * DH[1] + C_PG * gas) / area)


# codehealth: allow params -- isotherm and feed state
def langmuir_load(X, ratio, P, m=0.65, b=2.36e-4):
    """Load (mol/kg) in equilibrium with the steady gas when all product carbon is CO2; ``P`` in kPa."""
    p = X / (1 + ratio + 2 * X) * P * 1e3
    return m * b * p / (1 + b * p)


# ------------------------------------------------------------------ the measured run (digitised)
def area_to(t, y, t_end):
    """Trapezoids over the points of a curve from 0 to ``t_end`` (linear between points)."""
    g = np.unique(np.concatenate([[0.0, t_end], t[(t > 0) & (t < t_end)]]))
    return np.trapezoid(np.interp(g, t, y), g)


class MeasuredRun:
    """The run of Figs. 2 and 3: extra methane and CO2 held from the digitised points (time in min)."""

    X0 = 0.2398                      # steady conversion, caption of Fig. 4

    def __init__(self, fig2, fig3):
        def s3(name, start):
            q = fig3[(fig3.series == name) & (fig3.t_min > 0)]
            return np.r_[0.0, q.t_min], np.r_[start, q.value_pct]

        def s2(panel, species):
            q = fig2[(fig2.panel == panel) & (fig2.series == "measured") & (fig2.species == species) & (fig2.t_min > 0)]
            return np.r_[0.0, q.t_min], np.r_[0.0, q.y_dry]
        self.F = F_BASE * 6e4                                               # mmol/min
        self.t0, self.x0 = s3("X without sorbent", 100.0)
        self.t1, self.x1 = s3("X with sorbent", 100.0)
        self.co2_with, self.co2_with_gc = s3("CO2 dry with sorbent", 0.0), s2("b with", "CO2")
        self.co2_without = s2("a without", "CO2")
        k = len(self.t0)
        self.t0_fig2, self.t1_fig2 = s2("a without", "CH4")[0][:k], s2("b with", "CH4")[0][:k]
        self.offset = float((self.x1 - self.x0)[-3:].mean())

    @staticmethod
    def delay(curve, last):
        """Mean delay of a CO2 curve against its own end level (min), to 9 min."""
        t, y = curve
        return area_to(t, 1 - y / y[-last:].mean(), 9.0)

    def extra_pointwise(self, first=True, offset=True, end=9.2):
        """Extra methane (mmol) from the differences at the sample times of the bed without sorbent.

        ``first=False`` drops the first sample and holds the difference at its 1.2 min value before it.
        """
        d = self.x1 - self.x0 - (self.offset if offset else 0.0)
        d[0] = 0.0
        if not first:
            d[0] = d[1] = d[2]
        return area_to(self.t0, d, end) / 100 * self.F

    def extra(self, t0=None, t1=None, shift_s=0.0, end=9.2):
        """Extra methane (mmol); the bed with sorbent read ``shift_s`` seconds later than the clock says.

        The paper's conversion counts methane that has not arrived as converted, so a shift between the
        clocks adds or removes ``F (1 - X0)`` times the shift.
        """
        a = area_to(self.t1 if t1 is None else t1, self.x1, end) - area_to(self.t0 if t0 is None else t0, self.x0, end)
        return (a - self.offset * end) / 100 * self.F - self.F * (1 - self.X0) * shift_s / 60

    def share_at(self, t_end, rule=False, delay=True):
        """Share of the CO2 held at ``t_end`` (min) before any CO2 slips through the bed with sorbent.

        ``rule=True`` gives 1 - (integral of X without)/(integral of X with), the rule E/(1+E) on the conversions
        of Fig. 3. Otherwise the account: extra methane (offset removed) over extra plus the CO2 that the bed
        without sorbent has let out by ``t_end``, ``X0 F`` times the integral of its CO2 curve over its end level
        (``delay=False``: ``X0 F t_end``, which counts CO2 that had not yet reached the detector).
        """
        i0, i1 = area_to(self.t0, self.x0, t_end), area_to(self.t1, self.x1, t_end)
        if rule:
            return 1 - i0 / i1
        extra = (i1 - i0 - self.offset * t_end) / 100 * self.F
        t, y = self.co2_without
        out = area_to(t, y / y[-5:].mean(), t_end) if delay else t_end
        return extra / (extra + self.X0 * self.F * out)

    def held(self, extra, gc=False):
        """CO2 held (mmol) = extra + CO2 that the bed without sorbent would have let out."""
        d = self.delay(self.co2_with_gc, 5) if gc else self.delay(self.co2_with, 3)
        return extra + self.X0 * self.F * (d - self.delay(self.co2_without, 5))


# ------------------------------------------------------------------ the check table
TAU = 10.7                           # g h/mol, space time on 7.2 g of catalyst (Table 1)


def feed_of(space_time):
    """Methane feed (mol/s) at a space time in g h/mol on the 7.2 g of the text."""
    return 7.2 / space_time / 3600


CONDITIONS = {
    "": {},
    "s2": dict(ratio=2.0, T=728.15, F=feed_of(TAU)), "s3": dict(ratio=3.0, T=728.15, F=feed_of(TAU)),
    "p308": dict(ratio=3.0, T=730.65, F=feed_of(TAU), P=308.0),
    "p721": dict(ratio=3.0, T=730.65, F=feed_of(TAU), P=721.5),
    "tau17p89": dict(ratio=3.0, T=728.15, F=feed_of(17.89)), "tau5p37": dict(ratio=3.0, T=728.15, F=feed_of(5.37)),
}
CHECK_CASES = {f"{s}_{c}" if c else s: Case(**kw, **CONDITIONS[c])
               for s, kw in (("printed", {}), ("lines", dict(U0=10.0, activity=4.0))) for c in CONDITIONS}
CHECK_CASES.update({f"printed_act{a:g}".replace(".", "p"): Case(activity=a) for a in (0.5, 2.0, 8.0, 16.0)})
FAST = Case(activity=1000.0, k=20.0, isothermal=True)
FAST_PLUG = replace(FAST, D_z=1e-7)      # without dispersion, as the limit assumes
_KEYS = {"Xss": "X_steady", "X60s_with": "X60", "t_half_s": "t_half", "extra_mmol": "extra", "held_mmol": "held",
         "share": "share", "rule_share": "rule_half", "Tout_K": "T_out", "Tmin_K": "T_min",
         "H2_per_extra_CH4": "H2_per_extra", "share_stop_5pct": "share5", "load_fraction_stop_5pct": "load5"}


READING_ERROR = 2.0          # points of enhancement, the sidecar of Figs. 6 to 9
READING_ERROR_FIG8 = 4.0     # points of enhancement, Fig. 8
T_CAPTION = 5.0              # K, the caption of Fig. 6 gives 455 +-5 C: curves that differ by less in T are one run


def fig69_curves(fig69, sorbent_g=14.8, reading=0.0):
    """The curves of Figs. 6 to 9 that have a printed steady conversion: extra methane to 5 min and its share.

    The share is the extra methane over the isotherm load of ``sorbent_g`` (g) at the printed steady conversion.
    Each entry carries ``case``: the keyword arguments of the :class:`Case` for the same feed (activity and wall
    coefficient are the caller's). ``reading`` moves every enhancement point after t = 0 by that many reading
    errors of the sidecar (:data:`READING_ERROR`, :data:`READING_ERROR_FIG8` for Fig. 8): -1 lowers them, +1 raises them.
    """
    out = []
    for (fig, level), g in fig69[fig69.X_ss_caption_pct.notna()].groupby(["figure", "level"]):
        x = float(g.X_ss_caption_pct.iloc[0]) / 100
        feed = feed_of(level if fig == 6 else TAU) * 6e4
        t = g.t_min.to_numpy()
        err = READING_ERROR_FIG8 if int(fig) == 8 else READING_ERROR
        e = g.E_pct.to_numpy() + np.where(t > 0, reading * err, 0.0)
        low = area_to(t, e / 100 * x, 5.0) * feed
        case = {6: dict(ratio=3.0, T=728.15, F=feed_of(level)), 7: dict(ratio=level, T=728.15, F=feed_of(TAU)),
                8: dict(ratio=3.0, T=level + 273.15, F=feed_of(TAU)),
                9: dict(ratio=3.0, T=730.65, F=feed_of(TAU), P=level)}[int(fig)]
        out.append({"name": f"fig{fig}_{level:g}".replace(".", "p"), "figure": int(fig), "level": float(level), "x": x,
                    "extra_low": low, "case": case,
                    "share_low": low / (sorbent_g * langmuir_load(x, level if fig == 7 else 3.0, level if fig == 9 else 445.72))})
    return out


def run_ids(curves, t_tol=T_CAPTION):
    """Run of each curve: curves with the same feed, steam ratio and pressure, and temperatures within ``t_tol`` K, are one run."""
    def key(q):
        c = q["case"]
        return np.array([c["F"], c["ratio"], c.get("P", Case.P)]), c["T"]
    ids = []
    for i, q in enumerate(curves):
        a, t = key(q)
        same = [ids[j] for j in range(i) if np.allclose(key(curves[j])[0], a, rtol=1e-3) and abs(key(curves[j])[1] - t) <= t_tol]
        ids.append(same[0] if same else max(ids, default=-1) + 1)
    return ids


def runs_against_model(fig69, calc, sorbent_g=14.8):
    """Measured share against the calculated share, run by run, with the reading error of the sidecar.

    ``calc`` is the calculated share of each curve of :func:`fig69_curves` (same order). A run is clearly above
    when its share, made again with every enhancement point lowered by the reading error, is above the calculated share
    in every figure where the run is drawn; clearly below when, with the points raised, it is below in every figure.
    Returns the run ids and, per run, the smallest gap of the lowered share above the calculated share
    (``above``) and the smallest gap of the calculated share above the raised share (``below``).
    """
    ids = run_ids(fig69_curves(fig69, sorbent_g))
    calc = np.asarray(calc, dtype=float)
    lo = np.array([q["share_low"] for q in fig69_curves(fig69, sorbent_g, reading=-1.0)])
    hi = np.array([q["share_low"] for q in fig69_curves(fig69, sorbent_g, reading=+1.0)])
    runs = sorted(set(ids))
    above = np.array([np.min((lo - calc)[[i == r for i in ids]]) for r in runs])
    below = np.array([np.min((calc - hi)[[i == r for i in ids]]) for r in runs])
    return runs, above, below


# codehealth: allow params -- all sources of the check table
def check_rows(kin, coarse, fine, fast60, run, fig69):
    """Every row of ``data/check_values.csv`` from this module's functions.

    ``coarse`` and ``fine`` are the accounts of :data:`CHECK_CASES` on 30 and 60 cells, ``fast60`` that of
    :data:`FAST` on 60, ``run`` the :class:`MeasuredRun` and ``fig69`` the table of Figs. 6 to 9.
    """
    base = Case()
    re, a, b, u = wall_coefficient(base.G)
    c = {"F_CH4_mol_s": base.F, "space_time_from_250ml_7p2g": 7.2 / (base.F * 3600), "bed_volume_m3": VOLUME,
         "catalyst_g_from_table2": 1e3 * RHO_CAT * VOLUME, "sorbent_g_from_table2": 1e3 * RHO_SORB * VOLUME,
         "G_base_kg_m2s": base.G, "Re_p_base": re, "U0_eq10_base": a, "U0_eq11_base": b, "U0_base": u,
         "Kz0_700K": static_conductivity()}
    states = {"450C_s6": (723.15, 6.0, 445.7), "455C_s3": (728.15, 3.0, 445.72), "735K_s6": (735.0, 6.0, 445.7),
              "694p3K_s6": (694.3, 6.0, 445.7), "455C_s2": (728.15, 2.0, 445.72), "457p5C_308": (730.65, 3.0, 308.0),
              "457p5C_721": (730.65, 3.0, 721.5)}
    c.update({f"Xeq_{n}": equilibrium(*s)[0] for n, s in states.items()})
    c["CO2_over_CH4_eq_450C_s6"] = equilibrium(*states["450C_s6"])[1]
    c.update({f"ceiling_share_{n}": share_limit(*s) for n, s in states.items() if "K_s6" not in n})
    for tag, bb in (("b753", 1.93e-4), ("b10", 2.36e-3), ("b01", 2.36e-5)):
        c[f"ceiling_share_450C_s6_{tag}"] = share_limit(b=bb)
    load = langmuir_load(run.X0, 6.0, 445.7)
    c.update({"isotherm_load_s6_X2398": load, "isotherm_mmol_14p8g_s6": 14.8 * load,
              "isotherm_mmol_17p0g_s6": 1e3 * RHO_SORB * VOLUME * load,
              "isotherm_mmol_14p8g_s6_753K": 14.8 * langmuir_load(run.X0, 6.0, 445.7, 0.58, 1.93e-4)})
    e, raw, cut = run.extra_pointwise(), run.extra_pointwise(offset=False, end=5.2), run.extra_pointwise(first=False)
    c.update({"meas_offset_pct": run.offset, "meas_extra_mmol": e, "meas_CO2_delay_with_min": run.delay(run.co2_with, 3),
              "meas_CO2_delay_without_min": run.delay(run.co2_without, 5), "meas_D_mmol": run.held(0.0),
              "meas_held_mmol": run.held(e), "meas_share": e / run.held(e),
              "meas_held_over_isotherm_14p8g": run.held(e) / (14.8 * load), "meas_extra_raw_mmol": raw,
              "meas_share_raw_CO2_from_GC": raw / run.held(raw, gc=True),
              "meas_share_first_sample_dropped": cut / run.held(cut)})
    for q in fig69_curves(fig69):
        c[q["name"] + "_extra_low_mmol"] = q["extra_low"]
        c[q["name"] + "_share_low"] = q["share_low"]
    for n, r30, r in zip(CHECK_CASES, coarse, extrapolated(coarse, fine)):
        c.update({f"{n}_{k}": r[v] for k, v in _KEYS.items()})
        tag = n if "_" in n else n + "_s6"
        c.update({f"{tag}_{k}_n30": r30[_KEYS[k]] for k in ("Xss", "extra_mmol", "share")})
    for n in ("printed", "lines"):
        c[f"plug_Xss_{n}"], c[f"plug_Tout_{n}"] = plug_flow(CHECK_CASES[n], kin)
    c["fast_limit_share_n60"] = fast60["share"]
    return c

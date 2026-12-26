"""Packed bed of copper oxide that takes turns between methane and air, with or without mixing between the turns.

After Noorman, van Sint Annaland and Kuipers (2007), Ind. Eng. Chem. Res. 46, 4212-4220 (N07) and
Noorman et al. (2010), Chem. Eng. Sci. 65, 92-97 (N10).

``Case``          one bed: size, solid, gases, rate laws, stop rules, mixing scheme
``Beds``          many beds side by side in pymrm, fields (bed, n, 3), one time step per bed
``run_cycles``    fuel and air half cycles until the beds repeat, with the heat budget
``front_theory``  front velocities, temperature rises and the plateau of an unmixed bed, by hand
``heat_budget``   the checked entry point for a new case
"""

import warnings
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import pymrm as mrm
import scipy.sparse as sp
from scipy.linalg import solve_banded
from scipy.optimize import brentq

R_GAS = 8.314462618        # J/(mol K)
T_REF = 1273.0             # K, temperature of the two heats of reaction (N07 Table 2, footnote b: 1000 C)
SCALE_T = 100.0            # K, unit of the temperature unknown
M = dict(O2=0.0319988, N2=0.0280134, CH4=0.0160425, CO2=0.0440095, H2O=0.01801528,
         CuO=0.079545, Cu=0.063546, Al2O3=0.101961)       # kg/mol
# NIST WebBook, Shomate coefficients A to E: cp = A + B t + C t^2 + D t^3 + E/t^2, t = T/1000, J/(mol K)
SHOMATE = dict(
    O2=(30.03235, 8.772972, -3.988133, 0.788313, -0.741599),
    N2=(19.50583, 19.88705, -8.598535, 1.369784, 0.527601),
    CH4=(-0.703029, 108.4773, -42.52157, 5.862788, 0.678565),
    CO2=(24.99735, 55.18696, -33.69137, 7.948387, -0.136638),
    H2O=(30.09200, 6.832514, 6.793435, -2.534480, 0.082139),
    CuO=(48.56494, 7.498607, -0.055980, 0.013851, -0.760082),
    Cu=(17.72891, 28.09870, -31.25289, 13.97243, 0.068611),
    Al2O3=(102.4290, 38.74980, -15.91090, 2.628181, -3.007551))


def cp(species, T=1100.0):
    """Molar heat capacity, J/(mol K), at ``T`` (K)."""
    a, b, c, d, e = SHOMATE[species]
    t = T / 1000.0
    return a + b * t + c * t**2 + d * t**3 + e / t**2


CP = {s: cp(s) for s in SHOMATE}      # CHOSEN: constant values at 1100 K


@dataclass(frozen=True)
class Case:
    """One bed. Printed values are those of N07 Table 4; the defaults are set F with the rate of Fig. 16."""

    L: float = 1.0                  # m, bed length
    rho_b: float = 1800.0           # kg/m3, bed density, 0.6 x 3000
    w_CuO: float = 0.2              # mass fraction of CuO in the oxidised carrier
    P: float = 3.0e5                # Pa
    T_feed: float = 873.0           # K, both gases
    G_air: float = 1.0              # kg/(m2 s)
    w_O2: float = 0.23              # mass fraction of O2 in the air
    G_fuel: float = 0.1             # kg/(m2 s)
    w_CH4: float = 1.0              # mass fraction of CH4 in the fuel, the rest is N2
    q_ox: float = 249317.3700505413       # J/mol O2 at 1273 K, fitted to Fig. 8 (Table 4 prints 296e3)
    q_red: float = 210.0e3          # J/mol CH4 at 1273 K
    cp_solid: float = 1.0885922352200246  # factor on the tabulated heat capacities of the solids
    lam0: float = 4.399762556432461       # W/(m K), lambda = lam0 + lam1 C + lam2 C^2
    lam1: float = 0.0               # m, C = heat capacity flow of the gas, W/(m2 K)
    lam2: float = 0.0               # m3 K/W
    k_ox: float = 126.5522331940111       # 1/s per m3 of bed
    E_ox: float = 15.0e3            # J/mol
    k_red: float = 15878.354847443241     # (mol/m3)^0.6/s per m3 of bed
    E_red: float = 60.0e3           # J/mol
    n_fuel: float = 0.4             # order in methane
    m_oxide: float = 0.0            # order in the oxide; 0 is rounded as X/(X + eps_X)
    eps_X: float = 0.02             # CHOSEN rounding where a solid runs out
    eps_y: float = 0.01             # CHOSEN: below this share of the feed the order in methane goes to 1
    T_stop: float = 1200.0          # K, outlet temperature that ends the air period
    w_stop: float = 0.05            # outlet mass fraction of methane that ends the fuel period
    mix_before_air: bool = True
    mix_after_air: bool = True
    mix_oxide: bool = True          # False: a defect, the mixing levels the temperature only
    mix_share: float = 1.0          # share of the differences that a mixing levels: 1 complete, 0.5 half
    limiter: str = "vanleer"        # or "upwind"

    @property
    def a0(self):
        """mol of Cu per m3 of bed."""
        return self.rho_b * self.w_CuO / M["CuO"]

    @property
    def C_inert(self):
        """Heat capacity of the alumina, J/(m3 K)."""
        return self.cp_solid * self.rho_b * (1 - self.w_CuO) / M["Al2O3"] * CP["Al2O3"]

    def C_bed(self, X):
        """Heat capacity of the bed with oxidised fraction ``X``, J/(m3 K)."""
        return self.C_inert + self.cp_solid * self.a0 * (X * CP["CuO"] + (1 - X) * CP["Cu"])

    @property
    def flows(self):
        """Molar flows O2, N2 in the air, CH4, N2 in the fuel, mol/(m2 s)."""
        return (self.G_air * self.w_O2 / M["O2"], self.G_air * (1 - self.w_O2) / M["N2"],
                self.G_fuel * self.w_CH4 / M["CH4"], self.G_fuel * (1 - self.w_CH4) / M["N2"])

    def q_ox_at(self, T):
        """Heat of oxidation at ``T`` by Kirchhoff, J/mol O2."""
        return self.q_ox - (2 * self.cp_solid * (CP["CuO"] - CP["Cu"]) - CP["O2"]) * (T - T_REF)

    def q_red_at(self, T):
        """Heat of reduction at ``T`` by Kirchhoff, J/mol CH4."""
        d = 4 * self.cp_solid * (CP["Cu"] - CP["CuO"]) + CP["CO2"] + 2 * CP["H2O"] - CP["CH4"]
        return self.q_red - d * (T - T_REF)

    def q_fuel(self, T=None):
        """Heat of combustion of methane at ``T`` (default: the feed temperature), J/mol."""
        T = self.T_feed if T is None else T
        return 2 * self.q_ox_at(T) + self.q_red_at(T)


# --- the four sets -----------------------------------------------------------------------------------------------
HEAT_F = {}                                                                          # the defaults of Case
HEAT_P = dict(q_ox=296.0e3, cp_solid=1.0, lam0=1.017, lam1=1.0e-3, lam2=1.358e-6, k_ox=123.74238934220827)
RATE_FIG16 = dict(k_red=15878.354847443241, m_oxide=0.0)
RATE_MEASURED = dict(k_red=39608.65604174181, m_oxide=1.0)
SETS = {("F", "Fig. 16"): {**HEAT_F, **RATE_FIG16}, ("F", "measured"): {**HEAT_F, **RATE_MEASURED},
        ("P", "Fig. 16"): {**HEAT_P, **RATE_FIG16}, ("P", "measured"): {**HEAT_P, **RATE_MEASURED}}
SCHEMES = {"both": (True, True), "before the air": (True, False), "after the air": (False, True), "none": (False, False)}


def make(heat, rate, scheme="both", **kw):
    """The ``Case`` of one set of heat data, one rate law and one mixing scheme."""
    a, b = SCHEMES[scheme]
    return replace(Case(mix_before_air=a, mix_after_air=b, **SETS[heat, rate]), **kw)


# --- front theory ------------------------------------------------------------------------------------------------
def front_theory(case, X_red=1.0, T0=None, M_act=None, gas_heat=True):
    """Two sharp fronts, no grid (N07 Eqs. 1 to 5, N10 Eqs. 1 to 4).

    Parameters
    ----------
    case : Case
    X_red : float
        Share of the oxide that reacts.
    T0 : float, optional
        Bed temperature before the air, K. Default: the temperature that the reduction front leaves behind in an
        unmixed bed that starts at the feed temperature.
    M_act : float, optional
        Molar mass of the active material in the oxygen balance, kg/mol. Default CuO, for a carrier whose content is
        given as CuO.
    gas_heat : bool
        False leaves out the heat that the air carries from the hot zone to the reaction front (a defect).

    Returns
    -------
    dict
        v_reaction, v_heat, v_reduction (m/s), rise_ox, rise_red, plateau (K).
    """
    if not 0 < X_red <= 1:
        raise ValueError("X_red is a share between 0 and 1")
    fo, fn, fm, fnf = case.flows
    a0 = case.a0 if M_act is None else case.rho_b * case.w_CuO / M_act
    c_air = fo * CP["O2"] + fn * CP["N2"]
    v_ox, v_red, v_heat = 2 * fo / (a0 * X_red), 4 * fm / a0, c_air / case.C_bed(1.0)
    rise_red = fm * case.q_red_at(case.T_feed) / (v_red * case.C_bed(0.0) - fm * CP["CH4"] - fnf * CP["N2"])
    start = case.T_feed + rise_red if T0 is None else T0
    if v_ox <= v_heat:
        raise ValueError("the reaction front is slower than the heat front: no plateau")
    rise_ox = fo * case.q_ox_at(start) / (v_ox * case.C_bed(1.0) - (c_air if gas_heat else 0.0))
    return dict(v_reaction=v_ox, v_heat=v_heat, v_reduction=v_red, rise_ox=rise_ox, rise_red=rise_red,
                plateau=start + rise_ox)


def loss_per_100K(case):
    """Heat of a stream that leaves 100 K above the feed, % of the heat of the fuel: products, nitrogen of the air."""
    fo, fn, _, _ = case.flows
    q = case.q_fuel()
    return (CP["CO2"] + 2 * CP["H2O"]) / q * 1e4, 2 * fn / fo * CP["N2"] / q * 1e4


def conductivity(dp=2.0e-3, void=0.4, k_gas=0.069, mu=4.3e-5, k_solid=6.0, emissivity=0.9, cp_gas=1150.0, G=1.0,
                 T=1050.0, film=True):
    """Effective axial conductivity of the bed at rest and at flow ``G`` (kg/(m2 s)), W/(m K).

    Zehner-Schluender with a radiation term, axial mixing with a Peclet number of 2, and the gas-solid film with the
    Wakao correlation. All inputs CHOSEN for air at about 1050 K and alumina.
    """
    radiation = 4 * 5.670374419e-8 * T**3 * dp / (2 / emissivity - 1)
    B, ks = 1.25 * ((1 - void) / void) ** (10 / 9), k_solid / k_gas
    N = 1 - B / ks
    core = 2 / N * ((1 - 1 / ks) * B / N**2 * np.log(ks / B) - (B + 1) / 2 - (B - 1) / N)
    rest = k_gas * (1 - np.sqrt(1 - void) + np.sqrt(1 - void) * core) + radiation
    h_a = (2 + 1.1 * (mu * cp_gas / k_gas) ** (1 / 3) * (dp * G / mu) ** 0.6) * k_gas / dp * 6 * (1 - void) / dp
    return rest, rest + cp_gas * G * dp / 2 + (cp_gas * G) ** 2 / h_a * film


# --- the bed in pymrm --------------------------------------------------------------------------------------------
_NUM = [f for f in Case.__dataclass_fields__ if f not in ("mix_before_air", "mix_after_air", "mix_oxide", "limiter")]
GAMMA = 1 - 1 / np.sqrt(2)      # SDIRK2, L-stable


@lru_cache(maxsize=64)
def _operators(nb, n, limiter):
    """Constant pymrm operators for ``nb`` beds of ``n`` cells on the unit length, assembled once."""
    shape, x_f = (nb, n, 1), np.linspace(0.0, 1.0, n + 1)
    outlet = {"outflow": True}
    # inlet: gas reactant over its feed = 1; temperature above the feed = 0; outlet: carried out by the gas
    tvd = mrm.ConvFluxTVD(shape, x_f, bc=({"a": 0, "b": 1, "d": 0.0}, outlet), axis=1,
                          tvd_limiter=dict(vanleer=mrm.vanleer, upwind=mrm.upwind)[limiter])
    up, up_bc = mrm.construct_convflux_upwind(shape, x_f, bc=({"a": 0, "b": 1, "d": 1.0}, outlet), v=1.0, axis=1)
    flat = {"a": 1, "b": 0, "d": 0}                      # dT/dn = 0: no conduction through the two ends
    grad, _ = mrm.construct_grad(shape, x_f, bc=(flat, flat), axis=1)
    div = mrm.construct_div(shape, x_f, nu=0, axis=1)    # nu = 0: flat geometry
    return dict(tvd=tvd, up=up, up_bc=up_bc.toarray().ravel(), grad=grad, div=div, jac=mrm.NumJac((nb, n, 3)),
                **_maps(nb, n, up, up_bc.toarray().ravel(), div))


def _pick(size, col, ncol):
    """Selects field ``col`` of ``ncol`` out of a flat vector: (size, ncol size)."""
    return sp.kron(sp.eye_array(size), np.eye(ncol)[[col]], format="csc")


def _maps(nb, n, up, up_bc, div):
    """Fixed index maps of the Jacobian.

    The reaction sees the gas at the mean of the two faces of its cell: ``z = Z u + z0``. ``gas`` is the constant
    Jacobian of the gas balance without reaction.
    """
    size = nb * n
    kron = lambda k: sp.kron(sp.eye_array(nb), sp.eye_array(n, n + 1, k=k), format="csc")   # noqa: E731
    half = 0.5 * (kron(0) + kron(1))
    S = [_pick(size, c, 3) for c in range(3)]
    Z = S[0].T @ (half @ up) @ S[0] + S[1].T @ S[1] + S[2].T @ S[2]
    return dict(S=S, Z=Z, mean_bc=half @ up_bc, gas=S[0].T @ (div @ up / n) @ S[0])


class NotConverged(RuntimeError):
    """newton did not converge in one stage."""


class Beds:
    """Beds side by side: unknowns (gas reactant leaving the cell over its feed, (T - T_feed)/100, oxidised fraction).

    Gas: quasi-steady, an algebraic row. Heat: conservative, enthalpy of solid and gas counted from 1273 K, so the
    two heats of reaction enter at that temperature only. Time: SDIRK2 with ``pymrm.newton`` and a banded solver.
    """

    def __init__(self, cases, n=100):
        self.cases, self.n, self.nb = list(cases), n, len(cases)
        self.p = {k: np.array([getattr(c, k) for c in self.cases], float)[:, None] for k in _NUM}
        lim = {c.limiter for c in self.cases}
        if len(lim) != 1:
            raise ValueError("one limiter per batch")
        self.op = _operators(self.nb, n, lim.pop())
        g = lambda f: np.array([f(c) for c in self.cases], float)[:, None]     # noqa: E731
        self.a0, self.C_inert = g(lambda c: c.a0), g(lambda c: c.C_inert)
        self.c1, self.c0 = self.p["cp_solid"] * CP["CuO"], self.p["cp_solid"] * CP["Cu"]
        self.fo, self.fn, self.fm, self.fnf = (g(lambda c, i=i: c.flows[i]) for i in range(4))
        self.t_ref = (T_REF - self.p["T_feed"]) / SCALE_T
        self.steps = self.iterations = self.halved = 0

    # local physics ------------------------------------------------------------------------------------------------
    def gas(self, air):
        """Select the gas: reactant and inert flow, and the heat capacity flow C = ca + cb F/F_in, W/(m2 K)."""
        self.air = air
        if air:
            self.f_in, self.f_n = self.fo, self.fn
            self.ca, self.cb = self.fn * CP["N2"], self.fo * CP["O2"]
        else:
            self.f_in, self.f_n = self.fm, self.fnf
            prod = self.fm * (CP["CO2"] + 2 * CP["H2O"])
            self.ca, self.cb = self.fnf * CP["N2"] + prod, self.fm * CP["CH4"] - prod
        self.hot = self.p["q_ox"] if air else self.p["q_red"]
        self.uptake = (2.0 if air else -4.0) / self.a0

    def rate(self, phi, T, X):
        """Reaction rate, mol of gas reactant per m3 of bed and s."""
        p = self.p
        c_tot = p["P"] / (R_GAS * T)
        F = phi * self.f_in
        if self.air:
            v = 1 - X
            return p["k_ox"] * np.exp(-p["E_ox"] / (R_GAS * T)) * v / (np.abs(v) + p["eps_X"]) * c_tot * F / (F + self.f_n)
        m = p["m_oxide"]      # order 0 is rounded where the oxide runs out; X^m is made linear below X = 0.001
        u = np.where(m > 0, X * (X * X + 1e-6) ** (0.5 * (m - 1)), X / (np.abs(X) + p["eps_X"]))
        y = F / (F + 3 * (self.f_in - F) + self.f_n)
        y_s = p["eps_y"] * self.f_in / (self.f_in + self.f_n)
        return (p["k_red"] * np.exp(-p["E_red"] / (R_GAS * T)) * u * c_tot ** p["n_fuel"]
                * y * (y * y + y_s**2) ** (0.5 * (p["n_fuel"] - 1)))

    def enthalpy(self, theta, X):
        """Enthalpy of the bed above 1273 K, per 100 K and m3."""
        return (theta - self.t_ref) * (self.C_inert + self.a0 * (X * self.c1 + (1 - X) * self.c0))

    # one implicit stage -------------------------------------------------------------------------------------------
    def _residual(self, v, E_old, X_old, h):
        """Residual and exact Jacobian of ``u - u_old - h f(u) = 0`` (gas row without a time derivative)."""
        nb, n, op, L = self.nb, self.n, self.op, self.p["L"]
        u = v.reshape(nb, n, 3)
        z = (op["Z"] @ v).reshape(nb, n, 3)
        z[..., 0] += op["mean_bc"].reshape(nb, n)
        scale_E = 1 / self.C_inert

        def local(z_):
            """Reaction and storage: all terms that need one cell only."""
            r = self.rate(z_[..., 0], self.p["T_feed"] + SCALE_T * z_[..., 1], z_[..., 2])
            out = np.empty(z_.shape)
            out[..., 0] = r * L / self.f_in / n
            out[..., 1] = (self.enthalpy(z_[..., 1], z_[..., 2]) - E_old - h * r * self.hot / SCALE_T) * scale_E
            out[..., 2] = z_[..., 2] - X_old - h * self.uptake * r
            return out

        g, J_loc = op["jac"](local, z)
        phi_f = (op["up"] @ u[..., 0].ravel() + op["up_bc"]).reshape(nb, n + 1)
        T_f, J_T = op["tvd"](u[..., 1:2], 1.0)
        C = self.ca + self.cb * phi_f
        slope = (op["grad"] @ u[..., 1].ravel()).reshape(nb, n + 1) / L
        lam = self.p["lam0"] + self.p["lam1"] * C + self.p["lam2"] * C * C
        dT_f = T_f.reshape(nb, n + 1) - self.t_ref
        flux = C * dT_f - lam * slope                    # heat flux on the faces, per 100 K
        w = h * scale_E / L                              # weight of the heat flux in the energy row
        g = g.reshape(nb, n, 3)
        g[..., 0] += (op["div"] @ phi_f.ravel()).reshape(nb, n) / n
        g[..., 1] += (op["div"] @ (w * flux).ravel()).reshape(nb, n)
        d_phi = self.cb * (dT_f - (self.p["lam1"] + 2 * self.p["lam2"] * C) * slope)
        J = self._jacobian(J_loc, J_T, (w * C).ravel(), (w * d_phi).ravel(), (w * lam / L).ravel())
        self.flux_out = C[:, -1] * T_f.reshape(nb, n + 1)[:, -1]      # W/m2 per 100 K, above the feed temperature
        return g.ravel(), J

    def _jacobian(self, J_loc, J_T, w_T, w_phi, w_lam):
        """Chain rule: J_loc Z + div (dflux/dT + dflux/dphi), each face row scaled in place."""
        op, S = self.op, self.op["S"]

        def rows(A, w):
            B = A.copy()
            B.data = B.data * w[B.indices]
            return B

        heat_T = op["div"] @ (rows(J_T, w_T) - rows(op["grad"], w_lam))
        heat_phi = op["div"] @ rows(op["up"], w_phi)
        return J_loc @ op["Z"] + op["gas"] + S[1].T @ (heat_T @ S[1] + heat_phi @ S[0])

    @staticmethod
    def _solve(J, rhs, **_):
        """Banded LU: every bed is a block, the band holds the couplings of three fields over neighbouring cells."""
        A = J.tocoo()
        k = A.row - A.col
        lo, up = 6, 3
        band = np.zeros((lo + up + 1, J.shape[0]))
        band[up + k, A.col] = A.data          # the products of csc arrays hold no entry twice
        return solve_banded((lo, up), band, rhs.ravel(), check_finite=False)

    def _stage(self, guess, E_old, X_old, h):
        try:
            with np.errstate(all="ignore"):      # a diverging iterate ends in NewtonBreakdown, not in a warning
                sol = mrm.newton(lambda v: self._residual(v, E_old, X_old, h), guess.ravel(), tol=1e-6, maxfev=40,
                                 damping="none", solver=self._solve, backward_tol=1e-6)
        except mrm.NewtonBreakdown as err:
            raise NotConverged(str(err)) from err
        if not sol.success:
            raise NotConverged(f"newton: {sol.message}")
        self.iterations += sol.nit
        return sol.x.reshape(self.nb, self.n, 3)

    def step(self, u, h, depth=0):
        """One step with a time step per bed (0 leaves a bed as it is); two halves when newton does not converge.

        Same return as ``_sdirk``. ``halved`` counts the steps that had to be split.
        """
        try:
            return self._sdirk(u, h)
        except NotConverged:
            if depth == 6:
                raise
            self.halved += 1
            half = 0.5 * np.asarray(h, float)
            v, q1, s1 = self.step(u, half, depth + 1)
            w, q2, s2 = self.step(v, half, depth + 1)
            return w, q1 + q2, s1 + s2

    def _sdirk(self, u, h):
        """One SDIRK2 step.

        Returns the new state and the integrals over the step of the heat flux out (J/m2, above the feed temperature)
        and of the unreacted share of the gas (s), with the weights of the scheme, so that the budget closes.
        """
        h = np.asarray(h, float).reshape(self.nb, 1)
        E0, X0 = self.enthalpy(u[..., 1], u[..., 2]), u[..., 2]
        a = self._stage(u, E0, X0, GAMMA * h)
        q1, s1 = self.flux_out.copy(), a[:, -1, 0]
        c = (1 - GAMMA) / GAMMA
        b = self._stage(a + c * (a - u) * 0.4, E0 + c * (self.enthalpy(a[..., 1], a[..., 2]) - E0),
                        X0 + c * (a[..., 2] - X0), GAMMA * h)
        self.steps += 1
        heat = h[:, 0] * SCALE_T * ((1 - GAMMA) * q1 + GAMMA * self.flux_out)
        return b, heat, h[:, 0] * ((1 - GAMMA) * s1 + GAMMA * b[:, -1, 0])

    def _gas_profile(self, u):
        """Gas reactant along the beds for given temperature and oxide: cell after cell, by bisection."""
        phi, before = np.empty((self.nb, self.n)), np.ones((self.nb, 1))
        width = self.p["L"] / self.f_in / self.n
        for i in range(self.n):
            T, X = self.p["T_feed"] + SCALE_T * u[:, i:i + 1, 1], u[:, i:i + 1, 2]
            lo, hi = np.zeros_like(before), before
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                high = mid + width * self.rate(0.5 * (mid + before), T, X) > before
                lo, hi = np.where(high, lo, mid), np.where(high, mid, hi)
            before = 0.5 * (lo + hi)
            phi[:, i] = before[:, 0]
        return phi

    # half cycles --------------------------------------------------------------------------------------------------
    def signal(self, u):
        """Stop signal, positive when the half cycle must end."""
        if self.air:
            return self.p["T_stop"][:, 0] - self.p["T_feed"][:, 0] - SCALE_T * u[:, -1, 1]
        f = self.f_in[:, 0] * u[:, -1, 0]
        burnt = self.f_in[:, 0] - f
        mass = f * M["CH4"] + burnt * (M["CO2"] + 2 * M["H2O"]) + self.f_n[:, 0] * M["N2"]
        return f * M["CH4"] / mass - self.p["w_stop"][:, 0]

    def half_cycle(self, u, air, dt, t_end=None):
        """Feed one gas until the outlet reaches the stop value, or until ``t_end``.

        Parameters
        ----------
        u : ndarray, shape (bed, n, 3)
        air : bool
        dt : callable
            Time step per bed as a function of the times per bed.
        t_end : float, optional
            Fixed end time without a stop rule.

        Returns
        -------
        dict
            state ``u``, end times ``t``, integrals ``heat`` (J/m2 above the feed temperature) and ``unreacted`` (s),
            hottest point ``T_max``, and the outlet record ``rec`` = (t, T, gas) with one row per step.
        """
        self.gas(air)
        u = u.copy()
        u[..., 0] = self._gas_profile(u)
        nb = self.nb
        t, heat, lost = np.zeros(nb), np.zeros(nb), np.zeros(nb)
        done, t_test = np.zeros(nb, bool), np.zeros(nb)
        if air:     # CHOSEN: the stop test starts at half the time of the heat front
            t_test = np.array([0.5 * c.L / front_theory(c, T0=c.T_feed)["v_heat"] for c in self.cases])
        out = lambda v: (self.p["T_feed"][:, 0] + SCALE_T * v[:, -1, 1], v[:, -1, 0].copy())     # noqa: E731
        rec = [(t.copy(), out(u)[0], np.zeros(nb))]
        T_max = u[..., 1].max(1)
        while not done.all():
            h = np.where(done, 0.0, dt(t))
            if t_end is not None:
                h = np.minimum(h, t_end - t)
            v, q, s = self.step(u, h)
            if t_end is None:
                hit = ~done & (self.signal(v) > 0) & (t + h > t_test) & (t > 0)
                for b in np.flatnonzero(hit):            # end of this bed: the step length is a root, solved alone
                    v[b], h[b], q[b], s[b], hit[b] = self._last_step(b, u[b], h[b])
            else:
                hit = t + h >= t_end - 1e-9
            u, t, heat, lost, done = v, t + h, heat + q, lost + s, done | hit
            T_max = np.maximum(T_max, u[..., 1].max(1))
            rec.append((t.copy(), *out(u)))
            if len(rec) > 5000:
                raise RuntimeError("half cycle does not end")
        return dict(u=u, t=t, heat=heat, unreacted=lost, T_max=self.p["T_feed"][:, 0] + SCALE_T * T_max,
                    rec=[np.array(r) for r in zip(*rec)])

    def _last_step(self, b, u, h):
        """The step at whose end bed ``b`` reaches its stop value: state, length, integrals and whether it does."""
        one = Beds([self.cases[b]], self.n)
        one.gas(self.air)
        f = lambda x: float(one.signal(one.step(u[None], [x])[0])[0])     # noqa: E731
        reached = True
        if f(1e-6 * h) > 0:      # the stop value was passed before the test started
            x = 1e-6 * h
        elif f(h) <= 0:          # solved alone the bed is still just short of the stop value: go on
            x, reached = h, False
        else:
            x = brentq(f, 1e-6 * h, h, xtol=1e-3, rtol=1e-10)
        v, q, s = one.step(u[None], [x])
        self.iterations += one.iterations
        self.halved += one.halved
        return v[0], x, q[0], s[0], reached

    def mix(self, u, who):
        """Level the beds ``who``: mean enthalpy and mean oxide, each over a share ``mix_share`` of the differences.

        Complete and instant for ``mix_share = 1`` (CHOSEN), no heat taken away.
        """
        E_cell = self.enthalpy(u[..., 1], u[..., 2])
        E, X = E_cell.mean(1), u[..., 2].mean(1)
        v = u.copy()
        for b in np.flatnonzero(who):
            c = self.cases[b]
            m = c.mix_share
            if c.mix_oxide:
                x = (1 - m) * u[b, :, 2] + m * X[b]
                v[b, :, 1] = self.t_ref[b] + ((1 - m) * E_cell[b] + m * E[b]) / c.C_bed(x)
                v[b, :, 2] = x
            else:
                v[b, :, 1] = (1 - m) * u[b, :, 1] + m * u[b, :, 1].mean()
        return v


# --- cycles and heat budget --------------------------------------------------------------------------------------
def _clocks(cases, fine):
    """Time steps per bed, scaled with the front times of each bed (N07 Table 4: 315 s for the reaction front)."""
    th = [front_theory(c, T0=c.T_feed) for c in cases]
    a = np.array([c.L / f["v_reaction"] for c, f in zip(cases, th)]) / 314.8
    r = np.array([c.L / f["v_reduction"] for c, f in zip(cases, th)]) / 181.5
    f_fuel, fine = fine if np.ndim(fine) else (fine, fine)
    fuel = lambda t: 2 * f_fuel * r * np.minimum(1.0, 0.1 + t / r / 10)     # noqa: E731

    def air(t):
        s = t / a
        return a * np.where(s < 380, np.minimum(2 * fine, 0.2 + 0.2 * s),
                            np.where(s < 520, 5 * fine, np.where(s < 1000, 15 * fine, 10 * fine)))
    return fuel, air


def hot_air(case, t, T, gas, T_hot=None, T0=298.0):
    """Hot part of one air period from the outlet record.

    It starts when the outlet passes ``T_hot`` (default: the stop temperature) after the oxygen front and ends with the
    air. Returns start (s), length (s), heat above the feed (J/m2), plateau (K, median of the middle 60 %), the
    largest dip below the plateau after the start (K), and the share of the heat that an ideal engine could turn into
    work at ``T0`` (K).
    """
    T_hot = case.T_stop if T_hot is None else T_hot
    fo, fn, _, _ = case.flows
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, T, gas = t[keep], T[keep], gas[keep]
    o2 = gas * fo * M["O2"] / (gas * fo * M["O2"] + fn * M["N2"])
    front = int(np.argmax(o2 > 0.5 * case.w_O2))
    k = front + int(np.argmax(T[front:] > T_hot))
    if T[k] <= T_hot:
        return dict(start=t[-1], hot=0.0, heat=0.0, plateau=np.nan, dip=np.nan, work=np.nan)
    t0, T0_ = (t[k], T[k]) if T[k - 1] >= T_hot else (np.interp(T_hot, [T[k - 1], T[k]], [t[k - 1], t[k]]), T_hot)
    tt, TT = np.append(t0, t[k:]), np.append(T0_, T[k:])
    c_air, hot = fo * CP["O2"] + fn * CP["N2"], t[-1] - t0
    heat = c_air * np.trapezoid(TT - case.T_feed, tt)
    plateau = float(np.median(np.interp(np.linspace(t0 + 0.15 * hot, t0 + 0.75 * hot, 301), tt, TT)))
    early = (tt > t0 + 20) & (tt < t0 + 0.75 * hot)
    work = c_air * np.trapezoid(TT - case.T_feed - T0 * np.log(TT / case.T_feed), tt) / heat
    return dict(start=float(t0), hot=float(hot), heat=float(heat), plateau=plateau,
                dip=float(plateau - TT[early].min()), work=float(work))


def run_cycles(cases, n=100, fine=2.0, start=None, max_cycles=12, heat_at=None, keep=False, tol=1.0, cycles=None):
    """Repeat fuel, mixing, air, mixing until every bed gives the same cycle again.

    Parameters
    ----------
    cases : sequence of Case
    n : int
        Cells per bed.
    fine : float or (float, float)
        Factor on the time steps, for fuel and air separately when two are given.
    start : list of ndarray, optional
        One state (n, 3) per bed before the fuel. Default: 873 K (the feed temperature) and fully oxidised.
    max_cycles : int
    heat_at : float, optional
        Temperature at which the heat of the fuel is taken, K. Default: the feed temperature (another one is a defect).
    keep : bool
        Keep the profiles and outlet records of the last cycle.
    tol : float
        Factor on the test for a repeated cycle: shares 0.01 points, times 0.3 s, plateau 0.05 K, oxide 0.01 points.
    cycles : int, optional
        Run exactly this number of cycles for every bed, repeated or not.

    Returns
    -------
    list of dict
        One budget per bed, in % of the heat of the methane fed: ``share`` (air above the stop temperature),
        ``cooler`` (the other gas of the air period), ``products`` (CO2 and steam), ``slip`` (unburnt methane), their
        sum over what was burnt ``closure``; and ``plateau``, ``hot``, ``oxide`` (unused, %), ``T_max``, times, and
        ``halved``, the time steps of the last cycle that newton could only take in halves.
    """
    cases = list(cases)
    active = list(range(len(cases)))
    if start is None:
        start = [np.stack([np.ones(n), np.zeros(n), np.ones(n)], 1) for _ in cases]
    state = [resample(s, n) for s in start]
    last, hist = [None] * len(cases), [[] for _ in cases]
    for cycle in range(cycles or max_cycles):
        sub = [cases[i] for i in active]
        beds = Beds(sub, n)
        dt_fuel, dt_air = _clocks(sub, fine)
        u0 = np.array([state[i] for i in active])
        r = beds.half_cycle(u0, False, dt_fuel)
        u1 = beds.mix(r["u"], [c.mix_before_air for c in sub])
        a = beds.half_cycle(u1, True, dt_air)
        u2 = beds.mix(a["u"], [c.mix_after_air for c in sub])
        still = []
        for b, i in enumerate(active):
            c = cases[i]
            q = _budget(c, r, a, b, u1, heat_at)
            q.update(cycle=cycle + 1, halved=beds.halved, T_before_fuel=c.T_feed + 100 * u0[b, :, 1].mean())
            if keep:
                q["profiles"] = {k: v[b] for k, v in dict(before_fuel=u0, after_fuel=r["u"], before_air=u1,
                                                          after_air=a["u"]).items()}
                q["record"] = [x[:, b] for x in a["rec"]]
                q["record_fuel"] = [x[:, b] for x in r["rec"]]
            hist[i].append(q)
            state[i] = u2[b]
            old = last[i]
            last[i] = q
            if old is None or max(abs(q["share"] - old["share"]) / 0.01, abs(q["hot"] - old["hot"]) / 0.3,
                                  abs(q["plateau"] - old["plateau"]) / 0.05,
                                  abs(q["oxide"] - old["oxide"]) / 0.01) > tol:
                still.append(i)
        active = list(range(len(cases))) if cycles else still
        if not active:
            break
    else:
        if not cycles:
            raise RuntimeError(f"not periodic after {max_cycles} cycles: beds {active}")
    for i, q in enumerate(last):
        q["history"], q["state"] = hist[i][:-1] + [dict(q)], state[i]
    return last


def _budget(c, fuel, air, b, u1, heat_at):
    """Heat budget of one cycle of bed ``b``, % of the heat of the methane fed."""
    fm = c.flows[2]
    fed = fm * fuel["t"][b]
    q = c.q_fuel(heat_at)
    slip = fm * fuel["unreacted"][b] / fed
    h = hot_air(c, *(x[:, b] for x in air["rec"]))
    pc = 100 / (fed * q)
    return dict(share=pc * h["heat"], cooler=pc * (air["heat"][b] - h["heat"]), products=pc * fuel["heat"][b],
                slip=100 * slip, closure=pc * (air["heat"][b] + fuel["heat"][b]) / (1 - slip),
                plateau=h["plateau"], hot=h["hot"], start=h["start"], dip=h["dip"], work=h["work"],
                oxide=100 * fuel["u"][b, :, 2].mean(), t_fuel=fuel["t"][b], t_air=air["t"][b],
                T_max=max(fuel["T_max"][b], air["T_max"][b]), T_before_air=c.T_feed + 100 * u1[b, :, 1].mean(),
                fuel_heat=fed * q)


def warm(T, X, n):
    """An even bed at ``T`` (K, on a feed of 873 K) and oxide ``X`` to start from, saves cycles."""
    return np.stack([np.ones(n), np.full(n, (T - 873.0) / SCALE_T), np.full(n, float(X))], 1)


def resample(state, n):
    """Bring one state (n_old, 3) to ``n`` cells (cell means kept where one grid divides the other)."""
    m = len(state)
    if m == n:
        return state.copy()
    if m % n == 0:
        return state.reshape(n, m // n, 3).mean(1)
    x, y = (np.arange(n) + 0.5) / n, (np.arange(m) + 0.5) / m
    return np.stack([np.interp(x, y, state[:, k]) for k in range(3)], 1)


# --- the entry point for a new case ------------------------------------------------------------------------------
# what was run on this page, for the warning of heat_budget
# (the scan has beds of 0.75 to 2 m; a bed of 5 m was run once, with `fine` divided by L, and takes about three minutes;
# 20 bar with the flows of Table 4 stopped with the default cells and ran with n = 200)
RUN_RANGE = dict(L=(0.75, 2.0), rho_b=(1800.0, 1800.0), w_CuO=(0.2, 0.25), P=(3.0e5, 3.0e5), T_feed=(873.0, 923.0),
                 G_air=(0.5, 2.0), G_fuel=(0.05, 0.1), w_O2=(0.23, 0.23), w_CH4=(1.0, 1.0), T_stop=(1100.0, 1200.0),
                 w_stop=(0.02, 0.10))


def check_case(case):
    """Raise on inputs that make no sense (or have the wrong unit), warn outside the range run on this page."""
    c = case
    limits = dict(L=(0.05, 20.0, "m"), rho_b=(100.0, 5000.0, "kg/m3"), P=(5.0e4, 1.0e7, "Pa"),
                  T_feed=(600.0, 1300.0, "K"), T_stop=(600.0, 1700.0, "K"), G_air=(1e-3, 50.0, "kg/(m2 s)"),
                  G_fuel=(1e-4, 10.0, "kg/(m2 s)"), k_ox=(1e-6, np.inf, "1/s"), k_red=(1e-6, np.inf, "(mol/m3)^0.6/s"))
    for k, (lo, hi, unit) in limits.items():
        if not lo <= getattr(c, k) <= hi:
            raise ValueError(f"{k} = {getattr(c, k):g} is outside {lo:g} to {hi:g} {unit}")
    for k in ("w_CuO", "w_O2", "w_CH4", "w_stop"):
        if not 0 < getattr(c, k) <= 1:
            raise ValueError(f"{k} is a mass fraction between 0 and 1")
    if c.w_stop >= c.w_CH4:
        raise ValueError("w_stop must be below the methane content of the feed")
    if c.T_stop <= c.T_feed:
        raise ValueError("T_stop must be above the feed temperature")
    f = front_theory(c)
    if f["plateau"] <= c.T_stop:
        raise ValueError(f"the plateau by hand, {f['plateau']:.0f} K, is not above T_stop: no hot air")
    out = [k for k, (lo, hi) in RUN_RANGE.items() if not lo * (1 - 1e-9) <= getattr(c, k) <= hi * (1 + 1e-9)]
    if out:
        warnings.warn("outside the range run on page I1.17: " + ", ".join(out), stacklevel=3)
    return f


def heat_budget(case, schemes=tuple(SCHEMES), n=None, fine=None, max_cycles=30):
    """Heat budget of the periodic cycle of one bed for several mixing schemes.

    Parameters
    ----------
    case : Case
        Bed (length, density, content), gases (feed temperature, pressure, flows, composition), rate laws and stop
        rules. Its own mixing flags are replaced by those of ``schemes``.
    schemes : sequence of str
        Names out of ``SCHEMES``: "both", "before the air", "after the air", "none".
    n : int, optional
        Cells. Default: 1 cm per cell, at least 50. The reaction front is 0.1 to 0.2 m long on this page.
    fine : float or (float, float), optional
        Factor on the time steps, as in ``run_cycles``. Default 2, divided by the bed length in m above 1 m: the steps
        grow with the front times. At 1 m and below nothing changes. Run on this page: beds of 0.75 to 2 m; a bed of 5 m
        was run once and takes about three minutes; at 20 bar and the flows of Table 4 the default cells are too few and
        ``n = 200`` was needed (3 to 4 minutes). The 5 m and 20 bar cases are not run in the notebook.
    max_cycles : int
        As in ``run_cycles``.

    Returns
    -------
    dict
        Budget per scheme (see ``run_cycles``) and, under "by hand", the result of ``front_theory``.

    Raises
    ------
    ValueError
        For inputs that make no sense, a plateau below the stop temperature, or an unknown scheme.
    RuntimeError
        When a bed does not repeat within ``max_cycles`` cycles, or when the solver stops ("singular matrix", "did
        not converge"): use a larger ``n``.
    """
    for s in schemes:
        if s not in SCHEMES:
            raise ValueError(f"unknown scheme {s!r}; use one of {list(SCHEMES)}")
    hand = check_case(case)
    n = max(50, int(np.ceil(100 * case.L))) if n is None else n
    beds = [replace(case, mix_before_air=SCHEMES[s][0], mix_after_air=SCHEMES[s][1]) for s in schemes]
    fine = 2.0 / max(1.0, case.L) if fine is None else fine
    try:
        out = dict(zip(schemes, run_cycles(beds, n, fine, max_cycles=max_cycles)))
    except (np.linalg.LinAlgError, RuntimeError) as err:
        text = str(err).lower()
        if not (isinstance(err, np.linalg.LinAlgError) or "singular" in text or "converge" in text):
            raise
        raise RuntimeError(f"the solver stopped ({err}): use a larger n (now {n}); n = 200 worked at 20 bar") from err
    if min(q["slip"] for q in out.values()) < -0.01:
        warnings.warn("the reaction front is thinner than the cells: use a larger n", stacklevel=2)
    cold = [s for s, q in out.items() if not q["hot"] > 0]
    if cold:
        raise ValueError(f"the outlet never passes T_stop with mixing: {cold}")
    return {**out, "by hand": hand}

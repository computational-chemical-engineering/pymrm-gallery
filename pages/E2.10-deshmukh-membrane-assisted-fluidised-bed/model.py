"""Two-phase model of a membrane-assisted fluidised bed (Deshmukh et al., 2005, parts 1 and 2).

``Bed`` solves the printed tank balances of both phases, all tanks and any number of operating
conditions, as one coupled pymrm system. ``march_tanks`` solves the same tanks one after the other
without pymrm, and ``plug_flow`` is the limit of infinitely many tanks as an initial-value problem.
``OnePhase`` is the same feed and kinetics without bubbles.

Species order: CH3OH, O2, HCHO, H2O, CO, DME, DMM, N2. SI units; partial pressures in atm, equal to
mole fractions because the pressure is 1 atm.
"""

from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sps
from scipy.integrate import solve_ivp

from pymrm import NumJac, construct_coefficient_matrix, construct_convflux_upwind, construct_div, newton

GAS_R, GRAV, PRESSURE, D_T = 8.314, 9.81, 101325.0, 0.05
SPECIES = ("CH3OH", "O2", "HCHO", "H2O", "CO", "DME", "DMM", "N2")
M, O, F_, W, CO, DME, DMM, N2 = range(8)
NU = np.array([            # rows: HCHO, CO, DME, DMM formation, DME oxidation; columns: SPECIES
    [-1, -0.5, 1, 1, 0, 0, 0, 0],
    [0, -0.5, -1, 1, 1, 0, 0, 0],
    [-2, 0, 0, 1, 0, 1, 0, 0],
    [-2, 0, -1, 1, 0, 0, 1, 0],
    [0, -1, 2, 1, 0, -1, 0, 0]], dtype=float)
CARBON = np.array([1, 0, 1, 0, 1, 2, 3, 0], dtype=float)
OXYGEN = np.array([1, 2, 1, 1, 1, 1, 2, 0], dtype=float)


@dataclass(frozen=True)
class Reading:
    """Unprinted inputs, readings of ambiguous steps, and defects for the break table.

    The defaults are the page's baseline: the printed formulas in SI units, with the local gas velocity
    in all bubble closures. The velocity is the page's choice; ``velocity="total"`` puts the overall
    velocity, the paper's definition of u_0, in the diameter and rise formulas.
    """

    mu: float = 2.74e-5          # gas viscosity, Pa s (CHOSEN)
    rho_g: float = 0.646         # gas density, kg/m3 (CHOSEN)
    rho_p: float = 1750.0        # particle density, kg/m3 (part 1, p. 5956)
    d_p: float = 112.5e-6        # particle size, m (CHOSEN, middle of 75-150 um)
    D_g: float = 4.84e-5         # gas diffusivity, m2/s (CHOSEN)
    u_unit: float = 0.0193       # superficial velocity per unit u/u_mf (room), m/s (inferred)
    T: float = 548.15            # K
    growth: str = "SI"           # exponent 0.55 z/(H_mf D_T): "SI", "cm", or "z/D_T"
    bubble_inlet: str = "part 2"  # u_b,0: (1-F) u_tot delta_b0, or "part 1 Table 2": u_br,0 delta_b0
    expansion: str = "SI"        # exponent 0.275/D_T: "SI" or "cm"
    velocity: str = "local"      # u_0: "local", "total" (overall, in diameter and rise), "d_b total" (diameter alone)
    cap: bool = False            # d_b0 limited to D_T
    membrane: str = "fraction"   # membrane gas split by phase fraction, or all to the "bubbles"
    mole_change: bool = True     # reactions change the gas flow
    factors: tuple = ()          # ((constant, multiplier), ...) for the kinetics
    oxygen: str = "printed"      # "printed", or "no order": rates independent of O2 above a trace
    trace: float = 1e-5          # mole fraction scale of that trace
    nu_dme_hcho: float = 2.0     # HCHO made per DME oxidised
    oxygen_use: float = 1.0      # 0: the reactions consume no oxygen (a hypothetical run)

    @property
    def nu(self):
        """Coefficients of the reactions; row 5 of ``NU`` is DME oxidation and takes ``nu_dme_hcho``."""
        if len(NU) < 5:
            raise ValueError("Reading.nu writes into row 5 of NU (DME oxidation): with fewer than five reactions, override Reading.nu")
        nu = NU.copy()
        nu[4, F_] = self.nu_dme_hcho
        nu[:, O] *= self.oxygen_use
        return nu

    @property
    def c_tot(self):
        return PRESSURE / (GAS_R * self.T)


BASE = Reading()
LOCAL = "local gas velocity (the page's choice)"      # the baseline
OVERALL = "overall velocity in d_b and rise"          # u_0 as part 1 defines it (p. 5964)
READINGS = {
    LOCAL: BASE,
    "exp(-0.55 z/D_T)": replace(BASE, growth="z/D_T"),
    "exp(-0.55 z/(H_mf D_T)) in cm": replace(BASE, growth="cm"),
    "u_b0 = u_br0 delta_b0 (part 1)": replace(BASE, bubble_inlet="part 1 Table 2"),
    "u_br0 delta_b0 and z/D_T": replace(BASE, bubble_inlet="part 1 Table 2", growth="z/D_T"),
    "exp(-0.275/D_T) in cm": replace(BASE, expansion="cm"),
    OVERALL: replace(BASE, velocity="total"),
    "d_b0 capped at D_T": replace(BASE, cap=True),
    "membrane gas to the bubbles": replace(BASE, membrane="bubbles"),
    "no mole change": replace(BASE, mole_change=False),
    "D_g -30 %": replace(BASE, D_g=0.7 * BASE.D_g),
    "D_g +30 %": replace(BASE, D_g=1.3 * BASE.D_g),
    "d_p 75 um": replace(BASE, d_p=75e-6),
    "d_p 150 um": replace(BASE, d_p=150e-6),
    "u -10 %": replace(BASE, u_unit=0.9 * BASE.u_unit),
    "u +10 %": replace(BASE, u_unit=1.1 * BASE.u_unit),
}


def constants(T=548.15, factors=()):
    """Rate, adsorption and equilibrium constants of part 2, Table 5 (atm, mol, kg, s)."""
    def arr(A, E):
        return A * np.exp(-E * 1e3 / (GAS_R * T))
    k = dict(KM=arr(2.6e-4, -56.78), KO=arr(1.423e-5, -60.32), KW=arr(5.5e-7, -86.45),
             k1=arr(1.5e7, 86.0), k2=arr(3.5e2, 46.0), k3=arr(1.9e5, 77.0),
             Kq3=np.exp(-2.2158 + 2606.8 / T), k4=arr(4.26e-6, 46.5),
             Kq4=np.exp(-20.416 + 9346.8 / T), KD=arr(5e-7, -96.72), k5=arr(6.13e5, 98.73))
    for name, factor in factors:
        k[name] *= factor
    return k


def rates(x, k, oxygen="printed", trace=1e-5):
    """The five rates of part 2, Table 4, in mol/(kg s).

    Parameters
    ----------
    x : numpy.ndarray
        Mole fractions, species on the last axis.
    k : dict
        Output of ``constants``.
    oxygen : str
        ``"no order"`` replaces the oxygen term by its value at 9 % O2 times x/(x + trace).

    Returns
    -------
    numpy.ndarray
        Rates on the last axis, in the row order of ``NU``.
    """
    pm = np.maximum(x[..., M], 1e-14)
    po, pf, pw, pd, pq = (np.maximum(x[..., i], 0.0) for i in (O, F_, W, DME, DMM))
    den = 1.0 + k["KM"] * pm + k["KW"] * pw
    if oxygen == "printed":
        s = k["KO"] * np.sqrt(po)
        th_o = s / (1.0 + s)
    else:
        s = k["KO"] * np.sqrt(0.09)
        th_o = s / (1.0 + s) * po / (po + trace)
    return np.stack([
        k["k1"] * k["KM"] * pm / den * th_o,
        k["k2"] * pf / den * th_o,
        k["k3"] * (pm - pd * pw / (pm * k["Kq3"])),
        k["k4"] * (pf * pm - pq * pw / (pm * k["Kq4"])),
        k["k5"] * k["KD"] * pd / (1.0 + k["KD"] * pd) * th_o], axis=-1)


@dataclass
class Conditions:
    """Operating conditions; every entry may be an array, one value per case.

    ``share`` optionally gives the part of the membrane gas in each of the 20 cells, shape (20, K).
    ``feed="fixed totals"`` keeps the overall feed; ``"distributor kept"`` is the other basis: the
    distributor gas stays at the overall fraction of O2 whatever the membranes add.
    """

    H: np.ndarray                 # packed height, m
    N: np.ndarray                 # u/u_mf corresponding to room temperature
    F: np.ndarray = 0.0           # fraction of the gas fed through the membranes
    f: np.ndarray = 1.0           # bubble diameter factor
    xm: np.ndarray = 0.09         # O2 mole fraction of the membrane gas
    xm_M: np.ndarray = 0.0        # CH3OH mole fraction of the membrane gas (0 in the paper)
    xM: np.ndarray = 0.17         # overall CH3OH
    xO: np.ndarray = 0.09         # overall O2
    share: np.ndarray = None
    feed: str = "fixed totals"
    size: int = field(init=False)

    def __post_init__(self):
        names = ("H", "N", "F", "f", "xm", "xm_M", "xM", "xO")
        arrays = np.broadcast_arrays(*[np.atleast_1d(np.asarray(getattr(self, n), float)) for n in names])
        for n, a in zip(names, arrays):
            setattr(self, n, a.copy())
        self.size = len(self.H)

    def gases(self):
        """Mole fractions of the distributor gas and the membrane gas, and the oxygen fed."""
        bot, mem = np.zeros((self.size, 8)), np.zeros((self.size, 8))
        bot[:, M] = (self.xM - self.F * self.xm_M) / (1 - self.F)
        bot[:, O] = self.xO if self.feed == "distributor kept" else (self.xO - self.F * self.xm) / (1 - self.F)
        bot[:, N2] = 1 - bot[:, M] - bot[:, O]
        mem[:, M], mem[:, O] = self.xm_M, self.xm
        mem[:, N2] = 1 - self.xm - self.xm_M
        if bot.min() < 0:
            raise ValueError("negative fraction in the distributor gas: more oxygen in the membrane gas than fed")
        return bot, mem, (1 - self.F) * bot[:, O] + self.F * mem[:, O]

    def take(self, i):
        """The conditions selected by an index or a mask."""
        a = {n: getattr(self, n)[i] for n in ("H", "N", "F", "f", "xm", "xm_M", "xM", "xO")}
        return Conditions(**a, share=None if self.share is None else self.share[:, i], feed=self.feed)


class Hydrodynamics:
    """Closures of part 1, Table 2, for a set of conditions under one reading."""

    def __init__(self, c, r):
        self.r, self.f = r, c.f
        self.Ar = r.d_p**3 * r.rho_g * (r.rho_p - r.rho_g) * GRAV / r.mu**2
        self.u_mf = r.mu / (r.rho_g * r.d_p) * (np.sqrt(27.2**2 + 0.0408 * self.Ar) - 27.2)
        self.eps_mf = 0.586 * self.Ar**-0.029 * (r.rho_g / r.rho_p) ** 0.021
        self.u_tot = r.u_unit * c.N
        u_av = self.u_tot * (1 - c.F / 2)
        a = 0.3 * c.H / D_T            # mean of d_b over the packed height
        d_av = c.f * (D_T - (D_T - self._d_b0(u_av)) * (1 - np.exp(-a)) / a)
        ub_av = u_av - self.u_mf + 0.711 * np.sqrt(GRAV * d_av)
        ub_0 = u_av - self.u_mf + 0.711 * np.sqrt(GRAV * self.d_b(0.0, u_av))
        e = np.exp(-0.275 / (D_T if r.expansion == "SI" else 100 * D_T))
        c1, c2 = 1 - ub_0 / ub_av * e, (u_av - self.u_mf) / ub_av * (1 - e)
        self.H_f = c.H * c1 / (c1 - c2)
        self.u_in = (1 - c.F) * self.u_tot
        delta_0 = 1 - c.H / self.H_f
        if r.bubble_inlet == "part 2":
            self.us_b0 = self.u_in * delta_0
        else:
            self.us_b0 = 0.711 * np.sqrt(GRAV * self.d_b(0.0, self.u_in)) * delta_0
        self.decay = {"SI": 0.55 / (c.H * D_T), "z/D_T": 0.55 / D_T, "cm": 0.55 / (100 * c.H * D_T)}[r.growth]
        self.ok = (self.H_f > c.H) & (self.us_b0 > 0) & (self.us_b0 < self.u_in)

    def _d_b0(self, u):
        d = 0.376 * np.maximum(u - self.u_mf, 0.0) ** 2
        return np.minimum(d, D_T) if self.r.cap else d

    def d_b(self, z, u):
        """Bubble diameter (part 1, Eq. 1), m."""
        return self.f * (D_T - (D_T - self._d_b0(u)) * np.exp(-0.3 * z / D_T))

    def local(self, z, u0):
        """d_b, u_b, delta_b, K_be and the superficial bubble flow at height z and gas velocity u0."""
        u_all = np.broadcast_to(self.u_tot, np.shape(u0))
        u = u_all if self.r.velocity == "total" else u0
        d = self.d_b(z, u0 if self.r.velocity == "local" else u_all)
        ub = u - self.u_mf + 0.711 * np.sqrt(GRAV * d)
        e = np.exp(-self.decay * z)
        us = (u0 - self.u_mf) * (1 - e) + self.us_b0 * e
        k_bc = 4.5 * self.u_mf / d + 5.85 * np.sqrt(self.r.D_g) * GRAV**0.25 / d**1.25
        k_ce = 6.77 * np.sqrt(self.r.D_g * self.eps_mf * ub / d**3)
        return d, ub, us / ub, 1 / (1 / k_bc + 1 / k_ce), us


def damkohler(c, r, u_tot):
    """Catalyst mass over the total molar feed, kg s/mol (400 g per 0.15 m of packed bed, p. 5967)."""
    return 0.4 / 0.15 * c.H / (r.c_tot * D_T**2 * u_tot)


def summary(out, c, o_fed):
    """Conversion, carbon-based selectivities, yield and atom balances from the outlet flows."""
    used = c.xM - out[:, M]
    return dict(X=used / c.xM, SF=out[:, F_] / used, SCO=out[:, CO] / used, SD=2 * out[:, DME] / used,
                Y=out[:, F_] / c.xM, O2=out[:, O], grow=out.sum(1),
                C=out @ CARBON / c.xM - 1, O=out @ OXYGEN / (c.xM + 2 * o_fed) - 1)


def check_physical(q, balance=True):
    """Raise when a solution breaks a bound or an atom balance."""
    if not (np.all(q["X"] > 0) and np.all(q["X"] < 1) and np.all(q["O2"] >= 0)):
        raise RuntimeError("solution outside its physical bounds")
    if balance and max(np.abs(q["C"]).max(), np.abs(q["O"]).max()) > 1e-9:
        raise RuntimeError("atom balance does not close")
    return q


class Bed:
    """Both phases, all tanks and K conditions as one Newton system.

    Unknowns, shape (n, K, 17): component fluxes of the bubble gas and of the emulsion gas over
    u_tot C_tot (8 + 8), and the flow handed from the emulsion to the bubbles per unit of s = z/H_f.
    Convection is linear in these unknowns, so its operator is assembled once. First-order upwind on
    n cells is a cascade of n stirred tanks.

    Parameters
    ----------
    n, n_e : int
        Tanks of the bubble phase and of the emulsion; n is a multiple of n_e.
    size : int
        Number of conditions K solved together.
    stretch : float
        Cell faces at (exp(a s) - 1)/(exp(a) - 1); 0 gives equal cells.
    outlet : str
        ``"tank"`` or, as a defect, ``"zero gradient"``.
    """

    def __init__(self, n=20, n_e=5, size=1, stretch=0.0, outlet="tank"):
        self.n, self.n_e, self.size, self.shape = n, n_e, size, (n, size, 17)
        s = np.linspace(0, 1, n + 1)
        self.s_f = s if stretch == 0 else np.expm1(stretch * s) / np.expm1(stretch)
        self.s = 0.5 * (self.s_f[1:] + self.s_f[:-1])
        v = np.ones((1, 1, 17))
        v[..., 16] = 0.0
        # Inlet: 0 dn/dn + 1 n = n_in, with n_in an external vector (shapes_d). Outlet of a stirred
        # tank: the tank value leaves. Zero gradient would extrapolate the face from two cells.
        out = {"outflow": True} if outlet == "tank" else {"a": 1, "b": 0, "d": 0}
        conv, inflow, _ = construct_convflux_upwind(
            self.shape, self.s_f, self.s, bc=({"a": 0, "b": 1, "d": 1.0}, out), v=v, axis=0,
            shapes_d=((1, size, 17), None))
        self.div = construct_div(self.shape, self.s_f, nu=0, axis=0)     # flat geometry
        self.conv, self.inflow = self.div @ conv, self.div @ inflow
        self.jac = NumJac(self.shape, eps_jac=1e-7)     # the source couples the 17 unknowns of a cell
        self._stirred_emulsion()

    def _stirred_emulsion(self):
        """Operators that merge n/n_e emulsion cells into one tank.

        The first cell of a group carries the summed component balances. Every other cell gets seven
        equalities of mole fractions with the cell below and its own total balance.
        """
        self.merge = self.equal = self.sum_flows = None
        grp = self.n // self.n_e
        if grp * self.n_e != self.n:
            raise ValueError("n must be a multiple of n_e")
        if grp == 1:
            return
        cells, cases, comp = np.arange(self.n), sps.eye_array(self.size, format="csc"), np.arange(17)
        later = cells % grp > 0                              # cells above the first one of their group
        first = sps.csc_array(np.equal.outer(cells, cells // grp * grp).astype(float))      # (first cell, cell)
        below = sps.csc_array(np.diag(later.astype(float)) - np.diag(later[1:].astype(float), -1))
        flows, seven = (comp >= 8) & (comp < 16), (comp >= 8) & (comp < 15)
        total = np.outer(comp == 15, flows).astype(float)    # row 15: sum of the emulsion balances

        def expand(cell, field):
            """Matrix that acts on the cells and on the 17 unknowns, the same for every case."""
            return sps.kron(sps.kron(cell, cases, format="csc"), sps.csc_array(field), format="csc")
        one = sps.eye_array(self.n, format="csc")
        self.merge = (expand(one, np.diag(~flows).astype(float)) + expand(first, np.diag(flows).astype(float))
                      + expand(sps.csc_array(np.diag(later.astype(float))), total))
        self.equal = expand(below, np.diag(seven).astype(float))
        self.sum_flows = expand(one, np.outer(flows, flows).astype(float))

    def _emulsion_fractions(self, U):
        """Mole fractions x = n/sum(n) of the emulsion in slots 8 to 15, and their exact Jacobian."""
        tot = U[..., 8:16].sum(-1, keepdims=True)
        x = np.zeros(self.shape)
        x[..., 8:16] = U[..., 8:16] / tot
        return x, (construct_coefficient_matrix(np.broadcast_to(1 / tot, self.shape), self.shape)
                   - construct_coefficient_matrix(x / tot, self.shape) @ self.sum_flows)

    def problem(self, c, r=BASE):
        """Residual function, inlet vector and hydrodynamics for conditions ``c`` under reading ``r``."""
        if c.size != self.size:
            raise ValueError("number of conditions differs from the size of the operators")
        h = Hydrodynamics(c, r)
        if not h.ok.all():
            raise ValueError("closure reading gives no expanded bed")
        k, nu = constants(r.T, r.factors), r.nu
        bot, mem, _ = c.gases()
        z = self.s[:, None] * h.H_f
        da = damkohler(c, r, h.u_tot)[:, None]
        share = np.ones((self.n, self.size)) if c.share is None else c.share * self.n
        feed = c.F * share
        qb0, qe0 = h.us_b0 / h.u_tot, (h.u_in - h.us_b0) / h.u_tot
        inlet = np.concatenate([qb0[:, None] * bot, qe0[:, None] * bot, np.zeros((self.size, 1))], axis=1)
        b = np.asarray(self.inflow @ inlet.ravel()).ravel()
        ds = np.diff(self.s_f)[:, None]
        fixed = None
        if not r.mole_change:              # the gas flow is then known beforehand
            u0 = h.u_in + h.u_tot * np.cumsum(feed * ds, axis=0)
            _, _, delta, _, us = h.local(z, u0)
            mb = delta if r.membrane == "fraction" else 1.0
            fixed = u0, np.diff(np.vstack([h.us_b0, us]), axis=0) / h.u_tot / ds - feed * mb

        def source(U):
            nb, ne, chi = U[..., :8], U[..., 8:16], U[..., 16]
            u0 = (nb.sum(-1) + ne.sum(-1)) * h.u_tot if fixed is None else fixed[0]
            _, _, delta, k_be, us = h.local(z, u0)
            if fixed is None:
                xb, xe = nb / nb.sum(-1, keepdims=True), ne / ne.sum(-1, keepdims=True)
                last = us / h.u_tot - nb.sum(-1)
            else:
                xb, xe = nb / (us / h.u_tot)[..., None], ne / ((u0 - us) / h.u_tot)[..., None]
                last = fixed[1] - chi
            mb = delta if r.membrane == "fraction" else np.ones_like(delta)
            made = rates(xe, k, r.oxygen, r.trace) @ nu * da
            exchange = (k_be * delta * h.H_f / h.u_tot)[..., None] * (xb - xe)
            over = np.maximum(chi, 0)[..., None] * xe + np.minimum(chi, 0)[..., None] * xb
            out = np.empty_like(U)
            out[..., :8] = (feed * mb)[..., None] * mem + over - exchange
            out[..., 8:16] = (feed * (1 - mb))[..., None] * mem - over + exchange + made
            out[..., 16] = last
            return out

        def fun(U):
            S, J = self.jac(source, U)
            g = self.conv @ U.ravel() + b - S.ravel()
            J = self.conv - J
            if self.merge is not None:
                x, dx = self._emulsion_fractions(U)
                g = self.merge @ g + self.equal @ x.ravel()
                J = self.merge @ J + self.equal @ dx
            return g.reshape(U.shape), J
        return fun, inlet, h

    def guess(self, inlet):
        """Half the methanol in the bubbles and a tenth in the emulsion, some product everywhere."""
        U = np.tile(inlet, (self.n, 1, 1))
        U[..., 0] *= 0.5
        U[..., 8] *= 0.1
        U[..., [1, 9]] *= 0.6
        U[..., [2, 3, 10, 11]] = 0.05
        U[..., [4, 5, 6, 12, 13, 14]] = 1e-3
        U[..., 16] = 0.1
        return U

    def solve(self, c, r=BASE, guess=None, balance=True, step=1e-7):
        """Solve all conditions; return a dict of arrays (one value per condition) and the profiles.

        ``step`` is the absolute perturbation of ``NumJac``. It must stay small against the oxygen
        left, which enters the rates as a square root. Each call sets ``self.jac.eps_jac`` to ``step``,
        so a value assigned there beforehand is overwritten.
        """
        self.jac.eps_jac = step
        fun, inlet, h = self.problem(c, r)
        low = np.full(self.shape, 1e-14)
        low[..., [2, 3, 4, 5, 6, 10, 11, 12, 13, 14]] = -1e-12      # products may be zero
        low[..., 16] = -np.inf
        sol = newton(fun, self.guess(inlet) if guess is None else guess, tol=1e-11, backward_tol=1e-7,
                     maxfev=50, bounds=(low, np.inf))
        if not sol.success:
            raise RuntimeError(f"newton: {sol.message}")
        U = sol.x                          # upwind: the flux through the outlet face is the last cell's
        q = summary(U[-1, :, :8] + U[-1, :, 8:16], c, c.gases()[2])
        check_physical(q, balance and r.oxygen_use == 1.0)
        q.update(H_f=h.H_f, nit=sol.nit, U=U, z=self.s[:, None] * h.H_f)
        return q


_BEDS = {}
RESTARTS = []       # one entry per solve that needed the continuation in the oxygen consumption


def solve(c, r=BASE, n_e=5, guess=None, balance=True):
    """``Bed(20, n_e)`` for a set of conditions; the operators are kept per (n_e, K)."""
    key = (n_e, c.size)
    if key not in _BEDS:
        _BEDS[key] = Bed(20, n_e, c.size)
    bed = _BEDS[key]
    if r.oxygen == "no order" and guess is None:       # follow the trace down from 1e-2
        for trace in (1e-2, 1e-3, 1e-4):
            if trace > r.trace:
                guess = bed.solve(c, replace(r, trace=trace), guess, balance)["U"]
    try:
        return bed.solve(c, r, guess, balance)
    except RuntimeError:
        if guess is not None or r.oxygen_use != 1.0:
            raise
    RESTARTS.append(c.size)       # oxygen nearly used up: a smaller step, and the consumption from zero
    for use in (0.0, 0.5, 0.8, 0.9, 0.95, 0.98):
        guess = bed.solve(c, replace(r, oxygen_use=use), guess, balance, step=1e-9)["U"]
    return bed.solve(c, r, guess, balance, step=1e-9)


def march_tanks(c, r=BASE, n=20, n_e=5):
    """The same tanks solved one emulsion tank after the other (no pymrm), for one condition."""
    h = Hydrodynamics(c, r)
    k, nu = constants(r.T, r.factors), r.nu
    bot, mem, o_fed = (np.squeeze(a, 0) if a.ndim == 2 else a for a in c.gases())
    ut, Hf, F = float(h.u_tot[0]), float(h.H_f[0]), float(c.F[0])
    da, grp, ds = float(damkohler(c, r, h.u_tot)[0]) / n, n // n_e, 1.0 / n
    qb, qe = float(h.us_b0[0]) / ut, float(h.u_in[0] - h.us_b0[0]) / ut
    xb, xe = bot.copy(), bot.copy()

    def tank(y, j, qb, qe, xb, xe):
        """Residual of the summed emulsion balance for the composition y of emulsion tank j."""
        made = rates(y, k, r.oxygen, r.trace) @ nu * da
        gain = made.sum()
        rest = qe * xe
        for i in range(j * grp, (j + 1) * grp):
            z = (i + 0.5) * ds * Hf
            m = F * ds
            u0 = np.array([qb + qe + m + gain]) * ut
            _, _, delta, k_be, us = (float(a[0]) for a in h.local(z, u0))
            qb1, qe1 = us / ut, float(u0[0]) / ut - us / ut
            mb = delta if r.membrane == "fraction" else 1.0
            chi = qb1 - qb - m * mb
            ex = k_be * delta * ds * Hf / ut
            up, down = max(chi, 0.0), max(-chi, 0.0)
            xb1 = (qb * xb + m * mb * mem + (up + ex) * y) / (qb1 + ex + down)
            rest = rest + m * (1 - mb) * mem - up * y + down * xb1 + ex * (xb1 - y) + made
            qb, qe, xb = qb1, qe1, xb1
        return rest - qe * y, qb, qe, xb

    for j in range(n_e):
        y = np.maximum(xe, 1e-6)
        for _ in range(100):               # Newton with central differences; no fraction falls below a tenth
            res = tank(y, j, qb, qe, xb, xe)[0]
            step = np.diag(1e-5 * np.maximum(y, 1e-6))
            J = np.stack([(tank(y + e, j, qb, qe, xb, xe)[0] - tank(y - e, j, qb, qe, xb, xe)[0]) / (2 * e.sum())
                          for e in step], axis=1)
            new = np.maximum(y - np.linalg.solve(J, res), 0.1 * y)
            small = np.abs(new - y).max() < 1e-14
            y = new
            if small:
                break
        res, qb, qe, xb = tank(y, j, qb, qe, xb, xe)
        if np.abs(res).max() > 1e-13:
            raise RuntimeError("tank not converged")
        xe = y
    q = summary((qb * xb + qe * xe)[None], c, o_fed)
    check_physical(q)
    q["H_f"] = h.H_f
    return q


def plug_flow(c, r=BASE, rtol=1e-11, atol=1e-13):
    """Plug flow in both phases (infinitely many tanks) with scipy's solve_ivp, for one condition."""
    h = Hydrodynamics(c, r)
    k, nu = constants(r.T, r.factors), r.nu
    bot, mem, o_fed = (np.squeeze(a, 0) if a.ndim == 2 else a for a in c.gases())
    ut, Hf, F = float(h.u_tot[0]), float(h.H_f[0]), float(c.F[0])
    da, decay, usb0 = float(damkohler(c, r, h.u_tot)[0]), float(np.squeeze(h.decay)), float(h.us_b0[0])

    def rhs(s, y):
        nb, ne = y[:8], y[8:]
        z, u0 = s * Hf, y.sum() * ut
        xb, xe = nb / nb.sum(), ne / ne.sum()
        made = rates(xe, k, r.oxygen, r.trace) @ nu * da
        _, _, delta, k_be, us = (float(a[0]) for a in h.local(z, np.array([u0])))
        e = np.exp(-decay * z)
        du0 = (F + made.sum()) * ut
        dus = du0 * (1 - e) + (u0 - h.u_mf - usb0) * decay * Hf * e
        mb = delta if r.membrane == "fraction" else 1.0
        chi = dus / ut - F * mb
        ex = k_be * delta * Hf / ut * (xb - xe)
        over = max(chi, 0.0) * xe + min(chi, 0.0) * xb
        return np.concatenate([F * mb * mem + over - ex, F * (1 - mb) * mem - over + ex + made])

    y0 = np.concatenate([usb0 / ut * bot, (float(h.u_in[0]) - usb0) / ut * bot])
    s = solve_ivp(rhs, (0, 1), y0, method="LSODA", rtol=rtol, atol=atol)
    if s.status != 0:
        raise RuntimeError(s.message)
    out = s.y[:8, -1] + s.y[8:, -1]
    return check_physical(summary(out[None], c, o_fed))


def homogeneous_pfr(w_over_f, factors=(), xM=0.17, xO=0.09, T=548.15, rtol=1e-10):
    """Conversion in plug flow without bubbles at catalyst mass over total molar feed, kg s/mol."""
    k = constants(T, factors)
    y0 = np.zeros(8)
    y0[[M, O, N2]] = xM, xO, 1 - xM - xO
    w = np.atleast_1d(np.asarray(w_over_f, float))
    order = np.argsort(w)
    s = solve_ivp(lambda _, n: rates(n / n.sum(), k) @ NU, (0, w.max()), y0, method="Radau", rtol=rtol, atol=1e-13, t_eval=w[order])
    if s.status != 0:
        raise RuntimeError(s.message)
    X = np.empty(w.size)
    X[order] = 1 - s.y[M] / xM
    return X


class OnePhase:
    """One gas phase in 20 tanks with the same feeds and kinetics: the model without bubbles.

    The catalyst mass is multiplied by ``activity``, since a single phase has no exchange resistance.
    """

    def __init__(self, n=20, size=1):
        self.n, self.size, self.shape = n, size, (n, size, 8)
        s_f = np.linspace(0, 1, n + 1)
        # inlet: n = n_in (external vector); outlet: the tank value leaves
        conv, inflow, _ = construct_convflux_upwind(
            self.shape, s_f, bc=({"a": 0, "b": 1, "d": 1.0}, {"outflow": True}), v=1.0, axis=0, shapes_d=((1, size, 8), None))
        div = construct_div(self.shape, s_f, nu=0, axis=0)     # flat geometry
        self.conv, self.inflow = div @ conv, div @ inflow
        self.jac = NumJac(self.shape, eps_jac=1e-7)

    def solve(self, c, activity, r=BASE):
        k, nu = constants(r.T, r.factors), r.nu
        bot, mem, o_fed = c.gases()
        da = damkohler(c, r, r.u_unit * c.N)[:, None] * activity
        b = np.asarray(self.inflow @ ((1 - c.F)[:, None] * bot).ravel()).ravel()

        def fun(n):
            S, J = self.jac(lambda q: c.F[:, None] * mem + rates(q / q.sum(-1, keepdims=True), k, r.oxygen, r.trace) @ nu * da, n)
            return (self.conv @ n.ravel() + b - S.ravel()).reshape(n.shape), self.conv - J
        g = np.tile(c.xM[:, None] * np.array([0.4, 0.3, 0.6, 0.6, 0.01, 0.01, 0.001, 4.0]), (self.n, 1, 1))
        sol = newton(fun, g, tol=1e-11, maxfev=200, bounds=(-1e-9, np.inf))
        if not sol.success:
            raise RuntimeError(f"newton: {sol.message}")
        return check_physical(summary(sol.x[-1], c, o_fed), r.oxygen_use == 1.0)


def bundle_shares(split, H_f, n=20, centres=(0.064, 0.128, 0.192), half=0.024):
    """Part of the membrane gas in each of n equal cells when each bundle's gas is spread evenly
    over 4.8 cm about its centre (CHOSEN; the centres are printed below Table 2 of part 2)."""
    e = np.linspace(0, H_f, n + 1)
    w = sum(b * np.clip(np.minimum(e[1:], z + half) - np.maximum(e[:-1], z - half), 0, None) for b, z in zip(split, centres))
    return w / w.sum()


# ---------------------------------------------------------------- studies of the page
# Each returns plain numbers and takes its defects as arguments, so the break table reruns the
# function that makes the claim. Gains are in points (percent of the methanol fed).

HEIGHTS, SPEEDS = (0.15, 0.20, 0.25), (6, 8, 10)
NINE = [(H, N) for H in HEIGHTS for N in SPEEDS]
TEST = NINE.index((0.20, 10))
X_M = (0.0, 0.05, 0.09, 0.15, 0.21)


def one_sign_change(values, what):
    """Index of the interior extreme of a scan; raises unless its differences change sign once."""
    d = np.sign(np.diff(values))
    if np.count_nonzero(np.diff(d)) != 1 or (d == 0).any():
        raise RuntimeError(f"{what}: the scan does not hold exactly one extreme")
    return int(np.flatnonzero(np.diff(d))[0]) + 1


def sweep(r=BASE, x_m=X_M, F=0.4, f=0.9, f_staged=None, pairs=NINE, xM=0.17, xO=0.09, feed="fixed totals", xm_M=0.0, n_e=5):
    """Yield against the oxygen fraction of the membrane gas at fixed total feed.

    Returns the unstaged results (one per condition), the staged ones (conditions by ``x_m``) and the
    gain in yield ``dY`` over the unstaged feed, in points.
    """
    H, N = np.array(pairs, float).T
    k, m = len(H), len(x_m)
    c = Conditions(np.r_[H, np.repeat(H, m)], np.r_[N, np.repeat(N, m)], np.r_[np.zeros(k), np.full(k * m, F)],
                   np.r_[np.full(k, f), np.full(k * m, f if f_staged is None else f_staged)],
                   np.r_[np.full(k, xO), np.tile(x_m, k)], np.r_[np.zeros(k), np.full(k * m, xm_M)], xM, xO, feed=feed)
    q = solve(c, r, n_e=n_e)
    out = {n: (q[n][:k], q[n][k:].reshape(k, m)) for n in ("X", "Y", "SCO", "SD", "SF")}
    out["dY"] = 100 * (out["Y"][1] - out["Y"][0][:, None])
    out["U"], out["chi_min"] = q["U"], q["U"][..., 16].min()
    out["atoms"] = max(np.abs(q["C"]).max(), np.abs(q["O"]).max())
    return out


def headline(s):
    """The numbers of claims C4 to C6 from a sweep over ``X_M``."""
    d = s["dY"]
    return dict(n2_min=d[:, 0].min(), n2_max=d[:, 0].max(), uni_min=d[:, 2].min(), uni_max=d[:, 2].max(),
                air_min=d[:, -1].min(), air_max=d[:, -1].max(), step_max=np.diff(d, axis=1).max())


def crossings(r=BASE, f=0.9, f_staged=0.9, feed="fixed totals", F=0.4):
    """x_m at which staging leaves the yield unchanged, one root per condition on [0, 0.21]."""
    from pymrm.checks import find_roots
    found = []
    for H, N in NINE:
        y0 = solve(Conditions(H, N, 0.0, f), r)["Y"][0]
        s = find_roots(lambda v: solve(Conditions(H, N, F, f_staged, v, feed=feed), r)["Y"][0] - y0, 0.0, 0.21, n_scan=8, xtol=1e-11)
        if len(s["roots"]) != 1 or s["failed"]:
            raise RuntimeError(f"H {H}, N {N}: {s['message']}")
        found.append(s["roots"][0])
    return np.array(found)


def one_phase(r=BASE, x_m=X_M, feed="fixed totals", target=0.84, activity=None):
    """The feeds of the test condition without bubbles; catalyst scaled so that X(F = 0) = target."""
    from pymrm.checks import find_roots
    if activity is None:
        single = OnePhase(size=1)
        s = find_roots(lambda a: single.solve(Conditions(0.20, 10), a)["X"][0] - target, 0.02, 1.0, n_scan=10)
        if len(s["roots"]) != 1:
            raise RuntimeError(s["message"])
        activity = s["roots"][0]
    c = Conditions(0.20, 10, np.r_[0.0, np.full(len(x_m), 0.4)], 1.0, np.r_[0.09, x_m], feed=feed)
    q = OnePhase(size=c.size).solve(c, activity, r)
    return dict(activity=activity, dY=100 * (q["Y"][1:] - q["Y"][0]), X=q["X"])


def factor_steps(r=BASE, pairs=NINE, F=0.4):
    """Staging alone (membrane gas with 9 % O2) and the step f 0.9 to 0.8 alone, in points of conversion and yield."""
    H, N = np.array(pairs, float).T
    k = len(H)
    c = Conditions(np.tile(H, 4), np.tile(N, 4), np.repeat([0, 0, F, F], k), np.repeat([0.9, 0.8, 0.9, 0.8], k))
    q = solve(c, r)
    out = {}
    for n in ("X", "Y"):
        a, b, sa, sb = 100 * q[n].reshape(4, k)
        out[n] = dict(step=b - a, staged_09=sa - a, staged_08=sb - b)
    return out


def split_gain(r=BASE):
    """Nitrogen staging in two steps, one change each, in points of yield at the nine conditions.

    First 40 % of the feed enters through the membranes with the composition of the total feed (only
    the place of the gas changes). Then all reactants move to the distributor and nitrogen stays in
    the membranes (only the compositions change; the flows into the bed are the same).
    """
    H, N = np.array(NINE, float).T
    c = Conditions(np.tile(H, 3), np.tile(N, 3), np.repeat([0, 0.4, 0.4], 9), 0.9, np.repeat([0.09, 0.09, 0.0], 9), np.repeat([0, 0.17, 0], 9))
    y0, mix, n2 = 100 * solve(c, r)["Y"].reshape(3, 9)
    return dict(place=mix - y0, composition=n2 - mix, total=n2 - y0)


def scores(data, r=BASE, high=True):
    """Computed against drawn model points (DIGITISED), nothing fitted: rms in points of conversion.

    ``high=False`` leaves out the points of Fig. 10 beyond 10 u_mf.
    """
    f8, f9, f10, f11 = (data[k] for k in ("fig8", "fig9", "fig10", "fig11"))
    f8 = f8[f8.N_e.isin([2, 4])]
    f10 = f10[f10.f_db != "PFR"]
    x11 = f11[f11.quantity == "X"].reset_index(drop=True)
    e8 = np.concatenate([solve(Conditions(g.H_packed_m, 10, 0, 1.0), r, n_e=int(n))["X"] - g.X_pct / 100 for n, g in f8.groupby("N_e")])
    H = np.r_[np.full(len(f9), 0.20), np.full(len(f10), 0.25), x11.H_packed_m]
    N = np.r_[np.full(len(f9), 10), f10.u_over_umf_room, np.full(len(x11), 10)]
    F = np.r_[np.zeros(len(f9)), f10.F, x11.F]
    f = np.r_[f9.f_db, f10.f_db.astype(float), x11.f_db]
    drawn = np.r_[f9.X_pct / 100, f10.X, x11.value_pct / 100]
    fig = np.repeat([9, 10, 11], [len(f9), len(f10), len(x11)])
    c = Conditions(H, N, F, f)
    use = Hydrodynamics(c, r).ok & (high | (N <= 10))
    q = solve(c.take(use), r)
    err, sco = np.full(len(H), np.nan), np.full(len(H), np.nan)
    err[use], sco[use] = q["X"] - drawn[use], q["SCO"]

    def rms(e):
        e = np.asarray(e)[np.isfinite(e)]
        return 100 * np.sqrt(np.mean(e**2))
    co = f11[(f11.quantity == "S_CO") & (f11.F == 0)].sort_values("H_packed_m")
    pos = [np.flatnonzero((fig == 11) & (F == 0) & np.isclose(H, h))[0] for h in co.H_packed_m]
    return dict(fig8=rms(e8), fig9=rms(err[fig == 9]), fig10=rms(err[fig == 10]), fig10_low=rms(err[(fig == 10) & (N <= 10)]),
                fig11=rms(err[fig == 11]), no_bed=int(np.sum((fig == 10) & ~Hydrodynamics(c, r).ok)),
                co_ratio=co.value_pct.to_numpy() / 100 / sco[pos], X=(err + drawn), sco=sco, fig=fig, H=H, N=N, F=F, f=f)


# ---- the paper's own curves (DIGITISED), no model
class DrawnCurves:
    """Conversion of Fig. 10 as a function of the factor f and the residence time of the marker.

    Monotone cubic in the residence time, piecewise linear in f. (A parabola through the three curves
    has a second root in f.) ``height`` is the inferred packed height of the drawn curves.
    """

    def __init__(self, fig10, F, height=0.25, use_height=True):
        from scipy.interpolate import PchipInterpolator
        d = fig10[(fig10.F == F) & (fig10.f_db != "PFR")]
        self.F, self.height, self.use_height = F, height, use_height
        self.fs = sorted(d.f_db.astype(float).unique())
        self.curves = []
        for f in self.fs:
            g = d[d.f_db.astype(float) == f].assign(q=lambda t: 1 / t.u_over_umf_room).sort_values("q")
            self.curves.append(PchipInterpolator(g.q, g.X))

    def abscissa(self, H, N):
        return (H / self.height if self.use_height else 1.0) / N

    def X(self, f, q):
        y = [float(c(q)) for c in self.curves]
        k = 0 if f < self.fs[1] else 1
        return y[k] + (f - self.fs[k]) / (self.fs[k + 1] - self.fs[k]) * (y[k + 1] - y[k])


def least_squares_factor(sq, lo, hi, n=141):
    """Minimum of a scalar function: scan, one sign change of the differences, bounded refinement."""
    from scipy.optimize import minimize_scalar
    g = np.linspace(lo, hi, n)
    j = one_sign_change([sq(v) for v in g], "least squares in f")
    s = minimize_scalar(sq, bounds=(g[j - 1], g[j + 1]), method="bounded", options=dict(xatol=1e-9))
    if not s.success:
        raise RuntimeError(s.message)
    return float(s.x)


def fit_drawn(fig10, fig5, **kw):
    """f per measured conversion of Fig. 5 on the drawn curves of Fig. 10, and by least squares."""
    from scipy.optimize import brentq
    out = {}
    for F in (0.0, 0.4):
        cur, d = DrawnCurves(fig10, F, **kw), fig5[fig5.F == F]
        pts = [(cur.abscissa(H, N), x / 100) for H, N, x in zip(d.H_packed_m, d.u_over_umf_room, d.X_pct)]
        out[F] = np.array([brentq(lambda f: cur.X(f, q) - x, 0.0, 2.5) for q, x in pts])     # X falls with f: one root
        out["ls", F] = least_squares_factor(lambda f: np.mean([(cur.X(f, q) - x) ** 2 for q, x in pts]), 0.4, 1.4)
    d = out[0.4] - out[0.0]
    out["step"], out["se"] = d.mean(), d.std(ddof=1) / np.sqrt(d.size)
    return out


class Refit:
    """X(f) at the measured conditions of Fig. 5 as splines, and the least-squares factor."""

    f_grid = np.linspace(0.3, 1.7, 15)

    def __init__(self, fig5, F, r=BASE, x_m=0.09):
        from scipy.interpolate import CubicSpline
        d = fig5[fig5.F == F]
        self.x = d.X_pct.to_numpy() / 100
        n, m = len(d), self.f_grid.size
        c = Conditions(np.repeat(d.H_packed_m.to_numpy(), m), np.repeat(d.u_over_umf_room.to_numpy(), m), F, np.tile(self.f_grid, n), x_m)
        self.spline = CubicSpline(self.f_grid, solve(c, r)["X"].reshape(n, m), axis=1)

    def best(self, keep=slice(None)):
        def sq(f):
            return np.mean((self.spline(f) - self.x)[keep] ** 2)
        f = least_squares_factor(sq, self.f_grid[0], self.f_grid[-1])
        return f, 100 * np.sqrt(sq(f))


def refit_step(a, b):
    """f(40 %) - f(0 %) and its paired delete-one jackknife error over the eight conditions."""
    n = a.x.size
    loo = np.array([b.best(k)[0] - a.best(k)[0] for k in (np.arange(n) != j for j in range(n))])
    return b.best()[0] - a.best()[0], np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2))


def mean_bubble_ratio(r=BASE, H=0.20, N=10, f=0.9):
    """Mean d_b over the 20 cells with 40 % nitrogen staged over the mean without staging, and d_b in the first cell, m."""
    c = Conditions(H, N, [0.0, 0.4], f, [0.09, 0.0])
    h, q = Hydrodynamics(c, r), solve(c, r)
    d = h.local(q["z"], q["U"][..., :16].sum(-1) * h.u_tot)[0]
    return float(d[:, 1].mean() / d[:, 0].mean()), d[0]


def velocity_ratio(d_p, mu=BASE.mu, mu_room=1.76e-5, rho_room=1.206):
    """The velocity of 10 u_mf at room temperature in units of u_mf at 548 K, for one particle size.

    First with the printed correlation at both temperatures and the thermal expansion of the gas, then
    with the velocity inferred from Fig. 10. The gas properties are CHOSEN.
    """
    c = Conditions(0.20, 10, 0.0, 0.9)
    hot = Hydrodynamics(c, replace(BASE, d_p=d_p, mu=mu))
    room = Hydrodynamics(c, replace(BASE, d_p=d_p, mu=mu_room, rho_g=rho_room))
    return 10 * BASE.T / 293.15 * room.u_mf / hot.u_mf, float(hot.u_tot[0] / hot.u_mf)


def tank_match(fig10, n, factors=()):
    """The drawn plug-flow curve of Fig. 10a against the printed kinetics in n tanks of one phase: smallest rms, points."""
    from scipy.optimize import minimize_scalar
    d = fig10[(fig10.F == 0) & (fig10.f_db == "PFR")]
    c = Conditions(0.25, d.u_over_umf_room.to_numpy(float), 0.0, 1.0)
    bed, r = OnePhase(n, c.size), replace(BASE, factors=factors)

    def rms(ln):
        return 100 * np.sqrt(np.mean((bed.solve(c, np.exp(ln), r)["X"] - d.X.to_numpy()) ** 2))
    g = np.linspace(-3, 1, 13)
    j = one_sign_change([rms(v) for v in g], "one-phase tank scale")
    s = minimize_scalar(rms, bounds=(g[j - 1], g[j + 1]), method="bounded", options=dict(xatol=1e-7))
    if not s.success:
        raise RuntimeError(s.message)
    return float(s.fun)


def pfr_match(fig10, factors=()):
    """The drawn plug-flow curve of Fig. 10a against the printed kinetics at the best catalyst-to-flow ratio."""
    from scipy.optimize import minimize_scalar
    d = fig10[(fig10.F == 0) & (fig10.f_db == "PFR")]
    r = BASE
    w = damkohler(Conditions(0.25, d.u_over_umf_room), r, r.u_unit * d.u_over_umf_room.to_numpy(float))

    def rms(ln):
        return 100 * np.sqrt(np.mean((homogeneous_pfr(np.exp(ln) * w, factors, rtol=1e-8) - d.X.to_numpy()) ** 2))
    g = np.linspace(-3, 1, 13)
    j = one_sign_change([rms(v) for v in g], "plug-flow scale")
    s = minimize_scalar(rms, bounds=(g[j - 1], g[j + 1]), method="bounded", options=dict(xatol=1e-7))
    return float(np.exp(s.x)), float(s.fun)


TABLE2 = np.array([     # part 2, Table 2 (p. 5970): bundle 1, 2, 3; X, S_HCHO, Y_HCHO, S_CO, S_DME, all in %
    (33, 33, 33, 95.40, 89.63, 85.51, 8.43, 1.43), (50, 50, 0, 94.05, 90.30, 84.93, 7.23, 1.62),
    (66, 33, 0, 93.32, 91.02, 84.94, 6.60, 1.63), (33, 66, 0, 94.22, 90.65, 85.41, 7.11, 1.53),
    (50, 0, 50, 92.69, 91.21, 84.54, 6.14, 1.75), (40, 40, 20, 94.01, 91.42, 85.41, 6.86, 1.73),
    (50, 30, 20, 92.98, 91.38, 84.96, 6.36, 1.74)])


def table2_closure(S_row6=91.42, Y_row6=85.41):
    """S X/100 - Y of each row of Table 2; the row 40/40/20 and the largest size among the others."""
    t = TABLE2.copy()
    t[5, 4], t[5, 5] = S_row6, Y_row6
    gap = t[:, 3] * t[:, 4] / 100 - t[:, 5]
    return dict(row6=gap[5], others=np.abs(np.delete(gap, 5)).max(), S_from_Y=100 * t[5, 5] / t[5, 3])


def bundle_splits(r=BASE, x_m=0.09):
    """Conversion (%) for the seven splits of Table 2: 0.25 m, 8 u_mf, F 0.2, f 0.9."""
    H_f = Hydrodynamics(Conditions(0.25, 8, 0.2, 0.9), r).H_f[0]
    share = np.stack([bundle_shares(t[:3], H_f) for t in TABLE2], axis=1)
    return 100 * solve(Conditions(np.full(7, 0.25), 8, 0.2, 0.9, x_m, share=share), r)["X"]


def grid_study(cells=(160, 320, 640), stretch=3.0, bed_reading=BASE):
    """Plug-flow limit: conversions on refined grids against solve_ivp, F 0 (f 0.9) and F 0.4 (f 0.8)."""
    c = Conditions(0.20, 10, [0, 0.4], [0.9, 0.8])
    X = np.array([Bed(n, n, 2, stretch).solve(c, bed_reading)["X"] for n in cells])
    exact = np.array([plug_flow(c.take([i]))["X"][0] for i in range(2)])
    err = X - exact
    return dict(X=X, exact=exact, err=err, orders=np.log2(np.abs(err[:-1] / err[1:])),
                self_order=np.log2(np.abs((X[1] - X[0]) / (X[2] - X[1]))), rich_gap=np.abs(2 * X[2] - X[1] - exact))


def route_gap(outlet="tank"):
    """Largest gap in X and S_CO between the coupled solve and the marched tanks."""
    worst = 0.0
    pairs = ((0.20, 10), (0.15, 6), (0.25, 50), (0.25, 100))
    for n_e in (5, 20):
        for F, f in ((0.0, 0.9), (0.4, 0.8)):
            H, N = np.array(pairs, float).T
            c = Conditions(H, N, F, f)
            q = Bed(20, n_e, 4, outlet=outlet).solve(c, balance=outlet == "tank")
            for i in range(4):
                m = march_tanks(c.take([i]), n_e=n_e)
                worst = max(worst, abs(q["X"][i] - m["X"][0]), abs(q["SCO"][i] - m["SCO"][0]))
    return worst


def oxygen_order(x_o2, T=548.15):
    """Local reaction order in oxygen of the printed law, 1/(2 (1 + K_O2 P^(1/2)))."""
    return 0.5 / (1 + constants(T)["KO"] * np.sqrt(x_o2))


def feed_split(F=0.4, x_m=(0.09, 0.15, 0.21), xM=0.17, xO=0.09):
    """Share of all oxygen in the membrane gas and the O2 and CH3OH fractions of the distributor gas."""
    x = np.asarray(x_m, float)
    return F * x / xO, (xO - F * x) / (1 - F), xM / (1 - F)

"""Steam rinse of a sorption-enhanced water-gas shift column (Boon et al. 2015), for page I1.30.

Isotherm of Boon et al. (2014), the closed form for the gas behind the hydrogen front, and an
isobaric, isothermal rinse column with variable flow solved with pymrm. The studies at the end
take one :class:`Config`, so that the break table can inject a defect through an argument.
Units: MPa, K, mol/kg, m, s; mole fractions are dimensionless.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product

import numpy as np
import scipy.sparse as sp
from scipy.optimize import brentq, least_squares

from pymrm import BlockLayout, ConvFluxTVD, NumJac, construct_div, construct_grad, newton, vanleer
from pymrm.checks import check_jacobian, find_roots

R_GAS = 8.314462618  # J/(mol K)

# Critical pressure (MPa) and temperature (K): general knowledge, printed in neither paper.
CRITICAL = {"CO2": (7.374, 304.12), "H2O": (22.064, 647.14)}

# Table 4 of Boon et al. (2014), p. 411: estimate, half-width of the 90 % interval, half a unit
# of the last printed digit. Order: q_s, K_CO2, E_CO2, m_CO2, K_H2O, n, E_H2O, m_H2O, V_0.
NAMES = ("qs", "K1", "E1", "m1", "K2", "n", "E2", "m2", "V0")
PRINTED = (0.45, 28.0, 23e3, 5.2, 0.37, 1.9, 12e3, 3.6, 74.0)
INTERVAL = (0.13, 26.0, 1e3, 1.5, 0.07, 0.5, 1e3, 0.8, 17.0)
HALF_UNIT = (0.005, 0.5, 0.5e3, 0.05, 0.005, 0.05, 0.5e3, 0.05, 0.5)
# CHOSEN inside the printed rounding, fitted to Fig. 2 of Boon et al. (2015).
PAGE = (0.4488, 28.334, 23199.0, 5.1749, 0.3714, 1.9403, 12236.0, 3.6318, 73.590)

VARIANTS = {  # (steam lowers the CO2 loading, CO2 lowers the steam loading, steam is taken up)
    "full": (True, True, True),
    "uptake only": (False, True, True),
    "displacement only": (True, True, False),
    "no competition": (False, False, True),
}

MOLAR = {"Ar": 39.948, "H2O": 18.015, "H2": 2.016, "CO": 28.010, "CO2": 44.009, "N2": 28.014}
FEED_MASS = {"Ar": 0.008, "H2O": 0.276, "H2": 0.036, "CO": 0.071, "CO2": 0.544, "N2": 0.065}


@dataclass(frozen=True)
class Config:
    """Everything the page can change. Printed values are from Boon et al. (2015), pp. 222-223."""

    p: float = 2.4  # MPa, rinse
    T: float = 673.15  # K
    length: float = 12.2  # m
    d_col: float = 3.66  # m
    rho_p: float = 1329.0  # kg/m3
    eps_b: float = 0.38
    eps_p: float = 0.65
    d_p: float = 4.75e-3  # m
    feed_mass_flow: float = 15.05  # kg/s
    t_cycle: float = 700.0  # s
    steam_to_carbon: float = 0.06  # rinse
    consts: tuple = PAGE
    p0_exponent: float = 2.0  # Eq. 7 of the 2014 paper
    vm_exponent: float = 0.6  # Eq. 8
    y_plateau: tuple = (0.2513, 0.2964)  # CO2, H2O ahead of the rinse (Fig. 5 at 156 s)
    D_p: float = 6.5e-7  # m2/s, CHOSEN from Fig. 9
    D_z: float = 7e-4  # m2/s, CHOSEN, a compromise between Fig. 5d-f at 194 s and 233 s
    K_shift: float = 7.2  # only for the start composition of the column runs (the check table's)
    sweep: tuple = (2.3e-4, 7e-4, 8.7e-4)  # m2/s
    cells_per_m: int = 100
    steps: int = 100  # coarse level of the extrapolation in time; the fine level has twice as many
    extrapolate: bool = True
    equilibrium_steps: int = 200
    bed: float = 1.6  # m of bed in the runs from a uniform plateau
    fit_z: tuple = (0.08, 1.0)  # m, part of Fig. 5d-f that is scored
    # competing readings and defects, used by the break table only
    uptake_variant: str = "uptake only"
    displacement_variant: str = "displacement only"
    last_ladder_steps: int = 400
    sweep_solved: tuple | None = None  # dispersion solved in place of ``sweep``
    figure_time: int = 233  # s, curve of Fig. 5 read for the drawn peak
    plateau_z: float = 2.47  # m, where the plateau of Fig. 5 is read
    column_pressure: float | None = None  # pressure of the column route alone
    old_outlet: bool = False  # balance with the outlet flux of the old time level
    slope: str = "tangent"  # slope of the isotherm in k_LDF: tangent or secant
    test_pressure: float | None = None  # pressure at which Fig. 5e is recomputed
    corner_signs: tuple = (-1, 1, 1, -1, -1, 1, 1, 1, 1)  # ends of the 90 % intervals, order of NAMES
    corner_at_page: bool = False  # the corner column on the page's constants instead
    table_exchanged: bool = False  # read the corner table with the two shares exchanged
    roots_plateau: tuple = (0.25, 0.05)  # CO2, H2O ahead, for the count of roots
    columns_fed: int = 1  # columns that share the feed of Table 4
    store_gas: bool = True  # count the CO2 in bed and pore gas in the stored amount
    rinse_2014_time: float = 135.0  # s, end of the rinse drawn in Fig. 8a of the 2014 paper
    rinse_2014_slpm_T: float = 273.15  # K, reference temperature of the standard litre (nomenclature of 2014)
    rinse_2014_variant: str = "full"  # isotherm of the run of the measured rinse

    @property
    def c_t(self):
        """Total gas concentration, mol/m3."""
        return self.p * 1e6 / (R_GAS * self.T)

    @property
    def t_rinse(self):
        """Duration of the rinse, 2/18 of the cycle, s."""
        return self.t_cycle * 2 / 18

    @property
    def eps_t(self):
        """Gas volume per bed volume, voids and particle pores."""
        return self.eps_b + (1 - self.eps_b) * self.eps_p


def feed_fractions():
    """Mole fractions of the feed of Table 4 (2015, p. 223), from its mass fractions."""
    n = {k: w / MOLAR[k] for k, w in FEED_MASS.items()}
    s = sum(n.values())
    return {k: v / s for k, v in n.items()}


def feed_flux(cfg):
    """Molar flux of the feed per bed cross section, mol/(m2 s)."""
    n = sum(w / MOLAR[k] for k, w in FEED_MASS.items()) * 1e3
    return cfg.feed_mass_flow * n / (np.pi * cfg.d_col**2 / 4)


def rinse_flux(cfg):
    """Molar flux of rinse steam: S/C times the carbon fed (4/18 of the cycle) over the rinse (2/18)."""
    y = feed_fractions()
    return cfg.steam_to_carbon * feed_flux(cfg) * (y["CO2"] + y["CO"]) * 4 / 2


def shifted_plateau(K):
    """CO2 and H2O fractions of the feed after the shift reaction with equilibrium constant ``K``."""
    y = feed_fractions()

    def f(e):
        return (y["CO2"] + e) * (y["H2"] + e) - K * (y["CO"] - e) * (y["H2O"] - e)

    e = brentq(f, -0.1, y["CO"] - 1e-12, xtol=1e-15)
    return y["CO2"] + e, y["H2O"] - e


class Isotherm:
    """Eqs. 4 to 8 of Boon et al. (2014); Eqs. 4 to 6 are also printed in Boon et al. (2015).

    Parameters
    ----------
    consts : tuple of float
        The nine constants in the order of ``NAMES``.
    T : float
        Temperature, K.
    variant : str or tuple of bool
        Key of ``VARIANTS``, or ``"surface steam"``: steam on the surface sites only.
    p0_exponent, vm_exponent : float
        Exponents of T/T_c in Eqs. 7 and 8.
    """

    # codehealth: allow params -- constants, variant and the two exponents, each turned by a break row
    def __init__(self, consts=PAGE, T=673.15, variant="full", p0_exponent=2.0, vm_exponent=0.6):
        self.c = dict(zip(NAMES, consts))
        self.RT = R_GAS * T
        self.p0, self.vm = {}, {}
        for s, (pc, Tc) in CRITICAL.items():
            self.p0[s] = pc * (T / Tc) ** p0_exponent
            self.vm[s] = R_GAS * Tc / (8 * pc) * (T / Tc) ** vm_exponent  # J/(mol MPa) = cm3/mol
        self.pores = variant != "surface steam"
        self.lowers_1, self.lowers_2, self.uptake = VARIANTS["uptake only" if not self.pores else variant]

    def filling(self, p, s):
        """Eq. 6, the filled fraction of the nanopores for species ``s`` alone."""
        E, m = (self.c["E1"], self.c["m1"]) if s == "CO2" else (self.c["E2"], self.c["m2"])
        return np.exp(-((self.RT / E * np.log(self.p0[s] / np.maximum(p, 1e-12))) ** m))

    def __call__(self, p1, p2):
        """Loadings of CO2 and H2O (mol/kg) at partial pressures ``p1`` and ``p2`` (MPa)."""
        c = self.c
        a1, a2 = self.filling(p1, "CO2"), self.filling(p2, "H2O")
        b2 = a2 if self.lowers_1 else 0.0  # steam as CO2 sees it
        b1 = a1 if self.lowers_2 else 0.0  # CO2 as steam sees it
        q1 = c["qs"] * c["K1"] * p1 / (1 + c["K1"] * p1) + c["V0"] / self.vm["CO2"] * a1 * (1 - b2) / (1 - a1 * b2)
        q2 = c["K2"] * np.maximum(p2, 0.0) ** (1 / c["n"])
        if self.pores:
            q2 = q2 + c["V0"] / self.vm["H2O"] * a2 * (1 - b1) / (1 - b1 * a2)
        return q1, q2 if self.uptake else 0.0 * q2


def isotherm(cfg, variant="full", consts=None):
    """The isotherm of a configuration."""
    return Isotherm(cfg.consts if consts is None else consts, cfg.T, variant, cfg.p0_exponent, cfg.vm_exponent)


# ---------------------------------------------------------------- closed form behind the front
def front_condition(y1, loads, plateau, p):
    """Zero when the gas (y1, 1 - y1) has the composition of what the sorbent takes up."""
    q1, q2 = loads(y1 * p, (1 - y1) * p)
    q1p, q2p = loads(plateau[0] * p, plateau[1] * p)
    return y1 * (q2 - q2p) - (1 - y1) * (q1 - q1p)


def front_gas(loads, plateau, p):
    """CO2 fraction behind the hydrogen front, the only root between the plateau and 0.95.

    The gas behind the front holds CO2 and steam only. Raises when the scan finds another number of roots.
    """
    r = find_roots(lambda y: float(front_condition(y, loads, plateau, p)), plateau[0] + 1e-9, 0.95, n_scan=200, xtol=1e-14)
    if len(r["roots"]) != 1:
        raise RuntimeError(f"{len(r['roots'])} roots of the front condition")
    return r["roots"][0]


def flow_ratio(cfg, loads, y1):
    """Molar flow behind over ahead of the front, from the sum of the two sorbate balances."""
    p, y = cfg.p, cfg.y_plateau
    dq = sum(loads(y1 * p, (1 - y1) * p)) - sum(loads(y[0] * p, y[1] * p))
    return 1 + (1 - cfg.eps_b) * cfg.rho_p / (cfg.eps_t * cfg.c_t) * dq


def split(cfg, consts=None, plateau=None):
    """Front gas of the four variants and the shares of the full rise."""
    P = cfg.y_plateau if plateau is None else plateau
    names = {"full": "full", "uptake only": cfg.uptake_variant, "displacement only": cfg.displacement_variant,
             "no competition": "no competition"}
    y = {k: front_gas(isotherm(cfg, v, consts), P, cfg.p) for k, v in names.items()}
    return y, {k: (v - P[0]) / (y["full"] - P[0]) for k, v in y.items()}


def corner_shares(cfg, half_widths, n_scan=400):
    """Shares at the 512 corners of the nine constants, PRINTED plus or minus ``half_widths``.

    Returns the array (512, 2) of the uptake and displacement shares. Each root is bracketed on a
    scan from the plateau to 0.95 that must show exactly one sign change.
    """
    P, out = cfg.y_plateau, []
    grid = np.linspace(P[0] + 1e-9, 0.95, n_scan)
    for signs in product((-1, 1), repeat=9):
        c = tuple(np.array(PRINTED) + np.array(signs) * np.array(half_widths))
        rise = []
        for v in ("full", cfg.uptake_variant, cfg.displacement_variant):
            iso = isotherm(cfg, v, c)
            f = front_condition(grid, iso, P, cfg.p)
            i = np.flatnonzero(f[:-1] * f[1:] < 0)
            if len(i) != 1:
                raise RuntimeError(f"{len(i)} roots at corner {signs}, {v}")
            rise.append(brentq(front_condition, grid[i[0]], grid[i[0] + 1], args=(iso, P, cfg.p), xtol=1e-12) - P[0])
        out.append((rise[1] / rise[0], rise[2] / rise[0]))
    return np.array(out)


# ---------------------------------------------------------------- the rinse column
class RinseColumn:
    """Isobaric, isothermal bed rinsed with pure steam; layout (N, 7).

    The state per cell is the bed gas y (CO2, H2O, rest), the particle gas x (the same three) and the
    molar flow g at the downstream face, divided by the inlet flow. Backward Euler in time, one
    ``newton`` solve per step for all fields together.

    Parameters
    ----------
    cfg : Config
    loads : callable
        ``loads(p1, p2) -> (q1, q2)`` in MPa and mol/kg; any two-component isotherm.
    length, cells : float, int
        Length of bed (m) and number of cells.
    D_z : float
        Axial dispersion coefficient on the bed voids, m2/s.
    rate_factor : float
        Multiplies the particle rate; a large value gives local equilibrium.
    """

    # codehealth: allow params -- isotherm, grid, dispersion and rate, each varied on the page
    def __init__(self, cfg, loads, length, cells, D_z, rate_factor=1.0, limiter=vanleer):
        self.cfg, self.loads, self.N = cfg, loads, cells
        self.p = cfg.p if cfg.column_pressure is None else cfg.column_pressure
        self.c_t = self.p * 1e6 / (R_GAS * cfg.T)
        self.z_f = np.linspace(0.0, length, cells + 1)
        self.z = 0.5 * (self.z_f[1:] + self.z_f[:-1])
        self.u_in = rinse_flux(cfg) / self.c_t  # superficial velocity of the rinse steam, m/s
        self.k_p = 15 * cfg.D_p / (cfg.d_p / 2) ** 2 * rate_factor  # 1/s
        self.layout = BlockLayout({"y": (cells, 3), "x": (cells, 3), "g": (cells, 1)}, axis=-1)
        # Inlet (z = 0): the entering gas is steam and the inlet face has no gradient, so the total inlet
        # flux is u_in y_in (the Danckwerts condition). Outlet: outflow, zero gradient (nu = 0, Cartesian).
        steam = np.array([[0.0, 1.0, 0.0]])
        self.tvd = ConvFluxTVD((cells, 3), self.z_f, self.z, ({"a": 0, "b": 1, "d": steam}, {"outflow": True}),
                               tvd_limiter=limiter, axis=0)
        self.div = construct_div((cells, 3), self.z_f, nu=0, axis=0)
        no_flux = {"a": 1, "b": 0, "d": 0}
        grad, _ = construct_grad((cells, 3), self.z_f, self.z, bc=(no_flux, no_flux), axis=0)
        self.dispersion = self.div @ (-cfg.eps_b * D_z * grad)
        # faces 1..N carry g of the cell upstream; face 0 carries the inlet flow
        self.to_faces = sp.eye_array(cells + 1, cells, k=-1, format="csc")
        self.numjac = NumJac((cells, 7), eps_jac=1e-7)

    def stored(self, U):
        """Moles held per bed volume over c_t: bed gas in fields 0-2, particle gas and sorbate in 3-5."""
        cfg, S = self.cfg, np.zeros_like(U)
        S[:, :3] = cfg.eps_b * U[:, :3]
        S[:, 3:6] = (1 - cfg.eps_b) * cfg.eps_p * U[:, 3:6]
        q = self.loads(U[:, 3] * self.p, U[:, 4] * self.p)
        S[:, 3:5] += (1 - cfg.eps_b) * cfg.rho_p / self.c_t * np.stack(q, axis=-1)
        return S

    def _pointwise(self, U, dt):
        f = self.stored(U) / dt
        exchange = (1 - self.cfg.eps_b) * self.k_p * (U[:, :3] - U[:, 3:6])
        f[:, :3] += exchange
        f[:, 3:6] -= exchange
        f[:, 6] = U[:, :3].sum(axis=1) - 1.0
        return f

    def velocity(self, U):
        """Superficial velocity at the N + 1 faces, m/s."""
        return self.u_in * np.concatenate([[1.0], U[:, 6]])[:, None]

    def residual(self, u, S_old, dt):
        """Residual and Jacobian of one backward Euler step."""
        U = u.reshape(self.N, 7)
        f, J = self.numjac(lambda V: self._pointwise(V.reshape(self.N, 7), dt), U)
        f = f.reshape(self.N, 7).copy()
        f[:, :6] -= S_old[:, :6] / dt
        flux, jac_y, jac_v = self.tvd(U[:, :3], self.velocity(U), jac_v=True)
        f[:, :3] += (self.div @ flux.ravel() + self.dispersion @ U[:, :3].ravel()).reshape(self.N, 3)
        J = J + self.layout.place(self.div @ jac_y + self.dispersion, "y", "y")
        J = J + self.layout.place(self.div @ (jac_v @ self.to_faces) * self.u_in, "y", "g")
        return f.ravel(), J

    def uniform(self, plateau):
        """Bed and particles in equilibrium at one composition (CO2, H2O)."""
        y = np.array([plateau[0], plateau[1], 1 - plateau[0] - plateau[1]])
        return np.hstack([np.tile(y, (self.N, 2)), np.ones((self.N, 1))])

    def run(self, U, duration, steps, keep=()):
        """March ``steps`` equal steps; returns the last state, the kept states and the balance gap.

        The gap is the largest of the CO2 and H2O balances, moles in minus out minus stored, over the
        moles stored at the start.
        """
        dt, saved, S0 = duration / steps, {}, self.stored(U)
        S, out, self.iterations = S0, np.zeros(3), 0
        flow = self._outflow(U)
        for k in range(steps):
            sol = newton(self.residual, U.ravel(), args=(S, dt), tol=1e-7, maxfev=40, damping="monotone")
            if not sol.success:
                raise RuntimeError(f"newton stopped at step {k + 1}: {sol.message}")
            U = sol.x.reshape(self.N, 7)
            self.iterations += sol.nit
            new = self._outflow(U)
            out += dt * (flow if self.cfg.old_outlet else new)
            flow, S = new, self.stored(U)
            saved[k + 1] = U
        if U[:, :6].min() < -1e-8:
            raise RuntimeError("negative mole fraction")
        dz = self.z_f[1] - self.z_f[0]
        held = lambda s: (s[:, :3] + s[:, 3:6]).sum(axis=0) * dz  # noqa: E731
        fed = duration * self.u_in * np.array([0.0, 1.0, 0.0])
        gap = np.abs(held(S) - held(S0) - fed + out)[:2] / held(S0)[:2]
        return U, {k: saved[k] for k in keep}, float(gap.max())

    def _outflow(self, U):
        """Outlet flux u y at the face; the outflow face value is the last cell and has no gradient."""
        flux = self.tvd(U[:, :3], self.velocity(U))[0].reshape(self.N + 1, 3)
        return flux[-1]

    def jacobian_error(self, dt=0.5):
        """Largest relative mismatch of the Jacobian against central differences.

        Taken on a smooth state whose fields change in every cell: on a flat plateau the limiter's
        ratio of differences is undefined and a finite difference crosses its kink.
        """
        s = self.z / self.z_f[-1]
        y1, y2 = 0.15 + 0.2 * s**2, 0.6 - 0.3 * s - 0.1 * s**2
        U = np.column_stack([y1, y2, 1 - y1 - y2, 0.9 * y1, 0.95 * y2, 1 - 0.9 * y1 - 0.95 * y2, 1 - 0.4 * s])
        return check_jacobian(lambda u: self.residual(u, self.stored(U), dt), U.ravel())["max_rel_error"]


# ---------------------------------------------------------------- figures of the 2015 paper
def drawn(data, panel, t):
    """z and value of one curve of Fig. 5; ``data`` is the digitised table, ``t`` the printed time."""
    q = data[(data.panel == panel) & (data.t_s == t)].sort_values("z_m")
    return q.z_m.to_numpy(), q.value.to_numpy()


def on_grid(z, data, panel, t):
    """A drawn curve at the positions ``z`` (linear between vertices, constant beyond the ends)."""
    return np.interp(z, *drawn(data, panel, t))


def gas_from_loadings(loads, q1, q2, p):
    """Mole fractions (x_CO2, x_H2O) at which the isotherm gives the loadings ``q1`` and ``q2``."""
    out, guess = np.empty((len(q1), 2)), np.array([0.25, 0.3])
    for i, q in enumerate(zip(q1, q2)):
        r = least_squares(lambda u: np.array(loads(u[0] * p, u[1] * p)) - q, guess, bounds=(1e-7, 1.0),
                          x_scale=(0.1, 0.1), xtol=1e-13, ftol=1e-13)
        if np.abs(r.fun).max() > 1e-6:
            raise RuntimeError("loading outside the isotherm")
        out[i], guess = r.x, np.clip(r.x, 1e-6, 0.999)
    return out


# ---------------------------------------------------------------- studies, one Config in, one dict out
def fig2_residuals(cfg, fig2, consts):
    """Eqs. 4 to 8 minus the 443 vertices of Fig. 2, mol/kg."""
    iso, p, o = isotherm(cfg, "full", consts), fig2.p_bar.to_numpy() / 10, fig2.p_other_bar.to_numpy() / 10
    co2 = (fig2.species == "CO2").to_numpy()
    model = np.where(co2, iso(p, o)[0], iso(o, p)[1])
    return model - fig2.q_mol_kg.to_numpy()


def refit_fig2(cfg, fig2, fixed_n=None):
    """Nine constants free within half a printed unit (``fixed_n`` pins n); constants and largest gap."""
    base, half = np.array(PRINTED), np.array(HALF_UNIT)
    if fixed_n is not None:
        base[NAMES.index("n")], half[NAMES.index("n")] = fixed_n, 0.0
    r = least_squares(lambda u: fig2_residuals(cfg, fig2, tuple(base + u * half)), np.zeros(9), bounds=(-1, 1))
    return tuple(base + r.x * half), float(np.abs(r.fun).max())


def study_isotherm(cfg, data):
    """R1: the isotherm against Fig. 2, against Fig. 5e, and D_p from Fig. 9."""
    fig2, fig5, fig9 = data["fig2"], data["fig5"], data["fig9"]
    iso, r = isotherm(cfg), fig2_residuals(cfg, fig2, cfg.consts)
    out = {"c1_fig2_max": np.abs(r).max(), "c1_fig2_rms": np.sqrt((r**2).mean()),
           "c1_printed_max": np.abs(fig2_residuals(cfg, fig2, PRINTED)).max(),
           "c1_vm_CO2": iso.vm["CO2"], "c1_vm_H2O": iso.vm["H2O"], "c1_n": len(r)}
    # Fig. 5e recomputed from Fig. 5d and 5f at 233 s, behind which Fig. 2 does not stand
    z, q1 = drawn(fig5, "e", 233)
    z, q1 = z[z > 0.7], q1[z > 0.7]
    y1, q2 = on_grid(z, fig5, "d", 233), on_grid(z, fig5, "f", 233)
    p = cfg.p if cfg.test_pressure is None else cfg.test_pressure

    def loading(isoth):
        y2 = [brentq(lambda s: isoth(a * p, s * p)[1] - b, 1e-6, 1.0) for a, b in zip(y1, q2)]
        return isoth(y1 * p, np.array(y2) * p)[0]

    out["c2_fig5e_rms"] = np.sqrt(((loading(iso) - q1) ** 2).mean())
    out["c2_no_competition_rms"] = np.sqrt(((loading(isotherm(cfg, "no competition")) - q1) ** 2).mean())
    out["c2_n"] = len(z)
    # D_p from k_LDF of Fig. 9 and Table 2 F, the slope taken at the particle state
    D = []
    for step, (a, b), t in (("adsorption", "bc", 156), ("rinse", "ef", 233)):
        q = fig9[(fig9.end_of_step == step) & (fig9.z_m > 0.1) & (fig9.z_m < 12.1)]
        x = gas_from_loadings(iso, on_grid(q.z_m, fig5, a, t), on_grid(q.z_m, fig5, b, t), cfg.p)
        h = 1e-5
        if cfg.slope == "tangent":
            dq = (iso((x[:, 0] + h) * cfg.p, x[:, 1] * cfg.p)[0] - iso((x[:, 0] - h) * cfg.p, x[:, 1] * cfg.p)[0]) / (2 * h)
        else:
            dq = iso(x[:, 0] * cfg.p, x[:, 1] * cfg.p)[0] / x[:, 0]
        D.append(q.kLDF_CO2_1_s.to_numpy() * (cfg.d_p / 2) ** 2 * (cfg.eps_p + cfg.rho_p * dq / cfg.c_t) / 15)
    out["c3_spread"] = max(d.max() / d.min() for d in D)
    D = np.concatenate(D)
    out.update(c3_Dp_min=D.min() * 1e7, c3_Dp_max=D.max() * 1e7, c3_n=len(D))
    return out


def cross_slopes(cfg, consts):
    """dq_CO2/dln p_H2O and dq_H2O/dln p_CO2 behind the front, mol/kg."""
    iso, p, h = isotherm(cfg, "full", consts), cfg.p, 1e-6
    y = front_gas(iso, cfg.y_plateau, p)
    p1, p2 = y * p, (1 - y) * p
    d12 = (iso(p1, p2 * np.exp(h))[0] - iso(p1, p2 * np.exp(-h))[0]) / (2 * h)
    d21 = (iso(p1 * np.exp(h), p2)[1] - iso(p1 * np.exp(-h), p2)[1]) / (2 * h)
    return d12, d21


def study_front(cfg, data=None):
    """R2: the gas behind the hydrogen front and the split of its CO2 rise, in closed form."""
    y, s = split(cfg)
    _, sp_ = split(cfg, PRINTED)
    iso, P, p = isotherm(cfg), cfg.y_plateau, cfg.p
    ahead, behind = iso(P[0] * p, P[1] * p), iso(y["full"] * p, (1 - y["full"]) * p)
    d12, d21 = cross_slopes(cfg, cfg.consts)
    return {"front_full": y["full"], "front_uptake": y["uptake only"], "front_displacement": y["displacement only"],
            "front_none": y["no competition"], "share_uptake": s["uptake only"], "share_displacement": s["displacement only"],
            "share_none": s["no competition"], "share_sum": s["uptake only"] + s["displacement only"],
            "share_uptake_printed": sp_["uptake only"], "share_displacement_printed": sp_["displacement only"],
            "q1_ahead": ahead[0], "q2_ahead": ahead[1], "q1_behind": behind[0], "q2_behind": behind[1],
            "q1_gain": behind[0] - ahead[0], "flow_ratio": flow_ratio(cfg, iso, y["full"]),
            "dry_basis_ahead": P[0] / sum(P), "slope_12": d12, "slope_21": d21, **dict(zip(
                ("slope_12_printed", "slope_21_printed"), cross_slopes(cfg, PRINTED)))}


def study_corners(cfg, data=None):
    """R2: the shares at the corners of the printed rounding and of the 90 % intervals."""
    out = {}
    for tag, half in (("round", HALF_UNIT), ("interval", INTERVAL)):
        s = corner_shares(cfg, half)
        for j, name in enumerate(("uptake", "displacement")):
            out[f"{name}_{tag}_min"], out[f"{name}_{tag}_max"] = s[:, j].min(), s[:, j].max()
        out[f"corners_{tag}"] = len(s)
        out[f"order_{tag}"] = (s[:, 0] - s[:, 1]).min()
    return out


def study_equilibrium(cfg, data=None):
    """Column with a 40 times faster particle rate and no dispersion against the closed form."""
    P, out, n = shifted_plateau(cfg.K_shift), {}, cfg.equilibrium_steps
    for v in VARIANTS:
        iso = isotherm(cfg, v)
        for steps in (n, 2 * n) if v == "displacement only" else (n,):
            col = RinseColumn(cfg, iso, 1.0, 200, 0.0, rate_factor=40.0)
            U, _, _ = col.run(col.uniform(P), cfg.t_rinse, steps)
            y = float(np.interp(0.25, col.z, U[:, 0]))
            key = "c6_" + {"full": "full", "uptake only": "uptake", "displacement only": "displacement", "no competition": "none"}[v]
            out[key + ("_fine" if steps > n else "")] = abs(y - front_gas(iso, P, cfg.p))
    return out


@lru_cache(maxsize=None)
# codehealth: allow params -- the key of the cache
def _march(cfg, variant, D_z, length, cells, steps):
    """One backward Euler march from the uniform start; solved once per run of the page."""
    col = RinseColumn(cfg, isotherm(cfg, variant), length, cells, D_z)
    U, _, gap = col.run(col.uniform(shifted_plateau(cfg.K_shift)), cfg.t_rinse, steps)
    return col.z, U[:, 0], gap


# codehealth: allow params -- grid and time step are varied by the ladders
def rinse(cfg, variant, D_z, length=None, cells_per_m=None, steps=None):
    """One rinse from the uniform start: peak, extra CO2 (integral of the rise, m), profile, balance gap.

    With ``cfg.extrapolate`` both numbers are 2 f(2 n) - f(n), the extrapolation of backward Euler in time.
    """
    P, L = shifted_plateau(cfg.K_shift), cfg.bed if length is None else length
    n = int(round(L * (cfg.cells_per_m if cells_per_m is None else cells_per_m)))
    steps, vals, gap = cfg.steps if steps is None else steps, [], 0.0
    for m in (steps, 2 * steps) if cfg.extrapolate else (steps,):
        # fields that do not enter a march are reset, so that equal marches share one cache entry
        key = replace(cfg, sweep=(), sweep_solved=None, extrapolate=True, last_ladder_steps=0, steps=0, uptake_variant="", displacement_variant="")
        z, y, g = _march(key, variant, D_z, L, n, m)
        gap = max(gap, g)
        vals.append((y.max(), np.clip(y - P[0], 0, None).sum() * L / n))
    a = np.array(vals)
    peak, extra = 2 * a[1] - a[0] if len(a) == 2 else a[0]
    return {"peak": peak, "rise": peak - P[0], "extra": extra, "z": z, "y": y, "gap": gap}


def study_split(cfg, data=None):
    """R3: the split of the peak height and of the extra CO2 in the column, against dispersion."""
    names = {"full": "full", "uptake": cfg.uptake_variant, "displacement": cfg.displacement_variant, "none": "no competition"}
    runs = {(D, k): rinse(cfg, v, D if cfg.sweep_solved is None else S)
            for D, S in zip(cfg.sweep, cfg.sweep_solved or cfg.sweep) for k, v in names.items()}
    out = {"runs": runs, "c13_balance": max(r["gap"] for r in runs.values())}
    for D in cfg.sweep:
        f = runs[D, "full"]
        out[f"peak_{D * 1e5:.0f}"] = f["peak"]
        for k in ("uptake", "displacement", "none"):
            out[f"height_{k}_{D * 1e5:.0f}"] = runs[D, k]["rise"] / f["rise"]
            out[f"extra_{k}_{D * 1e5:.0f}"] = runs[D, k]["extra"] / f["extra"]
    out["c8_order"] = min(out[f"height_uptake_{D * 1e5:.0f}"] - out[f"height_displacement_{D * 1e5:.0f}"] for D in cfg.sweep)
    return out


def study_corner_column(cfg, data=None):
    """Height shares in the column at one corner of the 90 % intervals."""
    consts = tuple(np.array(PRINTED) + np.array(cfg.corner_signs) * np.array(INTERVAL))
    c = cfg if cfg.corner_at_page else replace(cfg, consts=consts)
    rise = {v: rinse(c, v, cfg.D_z)["rise"] for v in ("full", "uptake only", "displacement only")}
    return {"corner_height_uptake": rise["uptake only"] / rise["full"],
            "corner_height_displacement": rise["displacement only"] / rise["full"]}


def study_rinse_2014(cfg, data=None):
    """Dry gas (mol) released in the measured rinse of Boon et al. (2014), Fig. 8a, pp. 409-413.

    The bed starts uniform at 17 % CO2 and 25 % steam in nitrogen, 27 bar, 400 C, and is rinsed with
    30 slpm of steam (Table 3: 6 m by 38 mm). Isotherm, D_p and D_z are those of the page.
    """
    c = replace(cfg, p=2.7, eps_b=0.4, eps_p=0.3, rho_p=1074.0, d_p=4.4e-3)
    area = np.pi * 0.038**2 / 4  # m2
    steam = 30e-3 / 60 * 101325 / (R_GAS * cfg.rinse_2014_slpm_T)  # mol/s
    out = {}
    for key, variant in (("rinse_2014", cfg.rinse_2014_variant), ("rinse_2014_no_uptake", cfg.displacement_variant)):
        col = RinseColumn(c, isotherm(c, variant), 6.0, 120, c.D_z)
        col.u_in = steam / area / col.c_t
        U0 = col.uniform((0.17, 0.25))
        U, _, _ = col.run(U0, c.rinse_2014_time, 100)
        lost = (col.stored(U0) - col.stored(U)).sum(axis=0) * (col.z_f[1] - col.z_f[0]) * col.c_t * area
        out[key] = float(lost[[0, 2, 3, 5]].sum())  # CO2 and nitrogen, gas and sorbate; none enters
    return out


def study_corner_table(cfg, data):
    """The 512 corners in the column, from the table computed offline with this module."""
    t = data["corners"]
    u, d = t.share_uptake.to_numpy(), t.share_displacement.to_numpy()
    if cfg.table_exchanged:
        u, d = d, u
    worst = np.argmin(u - d)
    return {"corners_reversed": float((u < d).sum()), "table_worst_uptake": u[worst],
            "table_worst_displacement": d[worst]}


def study_ratio(cfg, data=None):
    """Rise of the closed form over the rise of the column at cfg.D_z."""
    y, _ = split(cfg)
    return {"rise_ratio": (y["full"] - cfg.y_plateau[0]) / rinse(cfg, "full", cfg.D_z)["rise"]}


def study_roots(cfg, data=None):
    """Number of roots of the front condition below 0.95 for the state cfg.roots_plateau."""
    iso, P = isotherm(cfg), cfg.roots_plateau
    r = find_roots(lambda y: float(front_condition(y, iso, P, cfg.p)), P[0] + 1e-9, 0.95, n_scan=200, xtol=1e-14)
    return {"front_roots_low_steam": float(len(r["roots"]))}


def study_feed(cfg, data):
    """CO2 stored in the adsorption step (Fig. 5a, b) and carbon fed to one column, kmol/m2."""
    fig5, z = data["fig5"], np.linspace(0.0, cfg.length, 2001)

    def gain(panel):
        return np.trapezoid(on_grid(z, fig5, panel, 156) - on_grid(z, fig5, panel, 0), z)

    stored = (1 - cfg.eps_b) * cfg.rho_p * gain("b") + cfg.store_gas * cfg.eps_t * cfg.c_t * gain("a")
    y = feed_fractions()
    fed = feed_flux(cfg) * (y["CO2"] + y["CO"]) * cfg.t_cycle * 4 / 18 / cfg.columns_fed
    return {"co2_stored": stored / 1e3, "carbon_fed": fed / 1e3}


def study_time(cfg, data=None):
    """Baseline peak with 100, 200 and 400 steps, its order in time and the error left at 200 steps."""
    c = replace(cfg, extrapolate=False)
    t = [rinse(c, "full", cfg.D_z, steps=n)["peak"] for n in (100, 200, cfg.last_ladder_steps)]
    return {"time_ladder": t, "time_order": np.log2((t[1] - t[0]) / (t[2] - t[1])), "time_error": 2 * (t[2] - t[1])}


def study_grid(cfg, data=None):
    """Baseline peak (100 steps) on 50, 100 and 200 cells per m."""
    c = replace(cfg, extrapolate=False)
    g = [rinse(c, "full", cfg.D_z, cells_per_m=n)["peak"] for n in (50, 100, 200)]
    return {"grid_ladder": g, "c9_grid": abs(g[1] - g[0]), "grid_100_200": abs(g[2] - g[1])}


def start_from_figure(cfg, fig5, cells):
    """Column state at 156 s from Fig. 5d-f: bed CO2 as drawn, the particle gas from the drawn loadings,
    bed steam equal to particle steam (CHOSEN; the figure does not draw it)."""
    z = (np.arange(cells) + 0.5) * cfg.length / cells
    x = gas_from_loadings(isotherm(cfg), on_grid(z, fig5, "e", 156), on_grid(z, fig5, "f", 156), cfg.p)
    y1 = on_grid(z, fig5, "d", 156)
    return np.column_stack([y1, x[:, 1], 1 - y1 - x[:, 1], x[:, 0], x[:, 1], 1 - x.sum(axis=1), np.ones(cells)])


# codehealth: allow params -- dispersion scan from one shared start state
def study_figure(cfg, data, D_z=None, steps=200, start=None):
    """R3: the rinse on the paper's 200 cells from the drawn 156 s state, scored on Fig. 5d-f."""
    fig5, iso, D = data["fig5"], isotherm(cfg), cfg.D_z if D_z is None else D_z
    U0 = start_from_figure(cfg, fig5, 200) if start is None else start
    col = RinseColumn(cfg, iso, cfg.length, 200, D)
    U, saved, gap = col.run(U0, cfg.t_rinse, steps, keep=(steps // 2,))
    k, out = (col.z > cfg.fit_z[0]) & (col.z < cfg.fit_z[1]), {"z": col.z, "fig_gap": gap, "profiles": {}}
    for t, V in ((194, saved[steps // 2]), (233, U)):
        q = iso(V[:, 3] * cfg.p, V[:, 4] * cfg.p)
        for name, panel, v in (("y", "d", V[:, 0]), ("qc", "e", q[0]), ("qw", "f", q[1])):
            out[f"c4_{name}_{t}"] = np.sqrt(((v - on_grid(col.z, fig5, panel, t)) ** 2)[k].mean())
            out["profiles"][t, name] = v
        # summed rms, each over the size of its curve: 0.25, 0.85 and 0.75 mol/kg (CHOSEN)
        out[f"score_{t}"] = out[f"c4_y_{t}"] / 0.25 + out[f"c4_qc_{t}"] / 0.85 + out[f"c4_qw_{t}"] / 0.75
        out[f"fig_peak_{t}"] = out["profiles"][t, "y"][col.z < 1].max()
    return out


def study_drawn(cfg, data):
    """What Fig. 5d and 5e show at the end of the rinse: the peak and the CO2 loading there."""
    fig5, t = data["fig5"], cfg.figure_time
    return {"drawn_peak": drawn(fig5, "d", t)[1].max(), "drawn_q1_peak": drawn(fig5, "e", t)[1].max(),
            "drawn_y_plateau": float(on_grid(cfg.plateau_z, fig5, "d", 156)), "drawn_q1_plateau": float(on_grid(cfg.plateau_z, fig5, "e", 156)),
            "drawn_xw_plateau": float(gas_from_loadings(isotherm(cfg), [on_grid(cfg.plateau_z, fig5, "e", 156)],
                                                        [on_grid(cfg.plateau_z, fig5, "f", 156)], cfg.p)[0, 1])}


def study_wakao(cfg, data=None):
    """Dispersion by Eq. 7.11 of Ruthven (1984) for the two most different gas pairs, 1e-4 m2/s."""
    d = {k: 1e4 * wakao_dispersion(cfg, k) for k in (("CO2", "H2O"), ("H2O", "H2"))}
    return {"wakao_low": min(d.values()), "wakao_high": max(d.values())}


STUDIES = {"drawn": study_drawn, "wakao": study_wakao, "isotherm": study_isotherm, "front": study_front, "corners": study_corners, "equilibrium": study_equilibrium,
           "split": study_split, "corner_column": study_corner_column, "corner_table": study_corner_table, "ratio": study_ratio,
           "roots": study_roots, "rinse_2014": study_rinse_2014, "feed": study_feed, "time": study_time, "grid": study_grid, "figure": study_figure}


def run(cfg, names, data):
    """Results of the named studies in one dictionary."""
    out = {}
    for n in names:
        out.update(STUDIES[n](cfg, data))
    return out


def wakao_dispersion(cfg, pair):
    """Eq. 7.11 of Ruthven (1984, p. 213) at the rinse velocity, m2/s.

    The molecular diffusivity is from the method of Fuller et al. (general knowledge, not from a source
    read for the page).
    """
    volume = {"CO2": 26.9, "H2O": 13.1, "H2": 6.12}
    a, b = pair
    D_m = (1.013e-2 * cfg.T**1.75 * np.sqrt(1 / MOLAR[a] + 1 / MOLAR[b])
           / (cfg.p * 1e6 * (volume[a] ** (1 / 3) + volume[b] ** (1 / 3)) ** 2))
    v = rinse_flux(cfg) / cfg.c_t / cfg.eps_b
    return 20 / cfg.eps_b * D_m + 0.5 * v * cfg.d_p


def check_rows(cfg, split_runs):
    """The page's value for the rows of data/check_values.csv; the four column rows at D_z = 6e-4 are left out."""
    y, c0 = feed_fractions(), cfg
    out = {f"feed_y_{k}": v for k, v in y.items()}
    iso, K = isotherm(c0), 7.2
    P = shifted_plateau(K)
    area = np.pi * c0.d_col**2 / 4
    mass = area * c0.length * (1 - c0.eps_b) * c0.rho_p
    q = iso(0.6, 0.72)
    out.update({
        "feed_pH2O_bar": y["H2O"] * c0.p * 10, "sorbent_mass_kg": mass, "feed_flux_mol_m2_s": feed_flux(c0),
        "gas_conc_mol_m3": c0.c_t, "rinse_steam_mol_kg": rinse_flux(c0) * area * c0.t_rinse / mass,
        "rinse_flux_mol_m2_s": rinse_flux(c0), "void_eps_t": c0.eps_t,
        "void_gas_mol_kg": c0.eps_t * c0.c_t / ((1 - c0.eps_b) * c0.rho_p),
        "K_of_feed": y["CO2"] * y["H2"] / (y["CO"] * y["H2O"]), "plateau_yCO2_K7p2": P[0], "plateau_yH2O_K7p2": P[1],
        "p0_CO2_MPa": iso.p0["CO2"], "vm_CO2_cm3_mol": iso.vm["CO2"], "p0_H2O_MPa": iso.p0["H2O"], "vm_H2O_cm3_mol": iso.vm["H2O"],
        "q_CO2_at_6_and_7p2_bar": q[0], "q_H2O_at_6_and_7p2_bar": q[1]})
    for tag, plateau in (("drawn", c0.y_plateau), ("K7p2", P)):
        for name, consts in (("page", PAGE), ("printed", PRINTED)):
            f, s = split(c0, consts, plateau)
            out.update({f"front_yCO2_{v.replace(' ', '_')}_{tag}_{name}": f[v] for v in VARIANTS})
            out.update({f"share_{v.replace(' ', '_')}_{tag}_{name}": s[v] for v in VARIANTS if v != "full"})
    keys = {"full": "full", "uptake": "uptake_only", "displacement": "displacement_only", "none": "no_competition"}
    for (D, k), r in split_runs.items():
        out[f"column_peak_{keys[k]}_Dz{D:g}"] = r["peak"]
    return out

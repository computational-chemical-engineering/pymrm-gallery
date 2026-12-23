"""Krishna and Sie (2000): a Fischer-Tropsch slurry bubble column with plug-flow large bubbles and an
axially dispersed dense phase (page F2.4).

The closures are those of Krishna and Sie, Fuel Process. Technol. 64 (2000) 73-105, eqs 1-7 and 9-19; the
two-phase dispersion model, its boundary conditions and the readings are CHOSEN by the page (see the notebook).
Everything here is a function of a parameter dictionary ``p`` (the printed numbers as floats) and a
:class:`Config`, so that every break-table defect enters through one argument.

Unknowns of the pymrm model, per cell, in the layout ``(n, 2 phases, 2 species)``: ``y_i = F_i/F_in,i`` (large
bubbles, molar flux scaled by its inlet value) and ``x_i = w_i/c_in,i`` (dense phase, gas-equivalent
concentration scaled by the feed), species order (CO, H2).
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import root

from pymrm import (NumJac, compute_boundary_values, construct_convflux_upwind, construct_div, construct_grad,
                   newton)

G = 9.81          # m/s2 (CHOSEN)
R_GAS = 8.314     # J/(mol K) (CHOSEN)
NU = np.array([1.0, 2.0])   # mol consumed per mol CO reacted: CO, H2
MEASURED = 1.0 / 3.0        # factor on a that turns mol (H2 + CO) (Yates and Satterfield 1991, p. 168) into mol CO
# Maretto and Krishna (1999), eq. 9 (p. 283): eps_b = 0.3 D_T^-0.18 (U - U_df)^(4/5 - 0.22), D_T = 1 m above 1 m
MK_EB = dict(c=0.3, n_dt=-0.18, n_u=0.58, dt_cap=1.0)


@dataclass(frozen=True)
class Config:
    """One configuration of the page: test condition, readings and break-table defects.

    Parameters
    ----------
    reading : {"B", "A", "MK"}
        Large bubbles at pressure: B eq. 3 (DF = 1, baseline), A eq. 10 with DF of eq. 11, MK the holdup
        relation of Maretto and Krishna (1999, eq. 9) in place of eqs 2-7.
    U, eps_s, D_T : float
        Inlet superficial gas velocity [m/s], solids fraction [-], column diameter [m].
    phi : float or None
        Contraction factor; None takes the printed -0.48.
    kla_fac : float
        Factor on eq. 14.
    pore : bool
        Dissolved inventory includes the pore liquid of the particles (CHOSEN alternative).
    dax : {"ks", "sk"}
        Dispersion recipe: eq. 16 (KS) or 0.25 V_b D_T (SK).
    dax_dt_pow : float
        Exponent of the outer D_T of eq. 16 (break row: 2, a dimensional slip).
    nu_table : bool
        nu_L = mu_L/rho_L of Table 1 in eq. 15 (break row of C1).
    rho_ideal : bool
        Ideal-gas syngas density at 3 MPa and 513 K in eq. 11 (break row of C2).
    sk_df : bool
        DF of eq. 11 applied in the SK recipe's V_b (break row of C3).
    e_no_m : {"none", "all", "pymrm"}
        Drop the 1/m_i of the dissolved inventory in E_i: nowhere, everywhere, or in the pymrm route only.
    e_equal : bool
        E_CO = E_H2 at their mean (an alternative of C10 that removes the species ratio of E).
    a_fac : float
        Factor on a of eq. 18. 1 takes the rate as mol CO, as Krishna and Sie print it (p. 98); ``MEASURED``
        (1/3) takes it as measured, in mol H2 + CO (Yates and Satterfield 1991, p. 168).
    meas_fac : float
        The ``a_fac`` of the rate as measured in the studies of it (break row: 1/2.5, a wrong usage ratio).
    b_fac : float
        Factor on b of eq. 19.
    central : bool
        Central face values for both convective fluxes of the pymrm route (break row of the orders).
    drop_udf_wm : bool
        Small-bubble outflow dropped in the well-mixed route only (break row of C18).
    pilot_dax_7m : bool
        At a diameter other than 7 m, use the 7 m eq. 16 value (break row of C12).
    rate : {"ys", "zero", "linear"}
        Yates-Satterfield (eq. 17); zero order at the feed rate; linear surrogate R = k p_CO.
    score_as : {"", "A"}
        Score both readings against Fig. 18 as reading A (break row of C4); "" scores each as itself.
    plug_phi0 : bool
        Contraction dropped in the plug-flow IVP only (break row of the plug-route gap).
    nu_h2_fv : float
        H2 consumed per CO in the pymrm residual only (break row of the identities; the balance uses 3).
    asf_alpha, tubes_N : float or None
        Misread chain-growth factor and tube count in the README evidence (break rows).
    phi_water_liquid : bool
        Water counted as liquid in the stoichiometric contraction (break row).
    """

    reading: str = "B"
    U: float = 0.35
    eps_s: float = 0.30
    D_T: float = 7.0
    phi: float | None = None
    kla_fac: float = 1.0
    pore: bool = False
    dax: str = "ks"
    dax_dt_pow: float = 1.0
    nu_table: bool = False
    rho_ideal: bool = False
    sk_df: bool = False
    e_no_m: str = "none"
    e_equal: bool = False
    a_fac: float = 1.0
    meas_fac: float = MEASURED
    b_fac: float = 1.0
    central: bool = False
    drop_udf_wm: bool = False
    pilot_dax_7m: bool = False
    rate: str = "ys"
    score_as: str = ""
    plug_phi0: bool = False
    nu_h2_fv: float = 2.0
    asf_alpha: float | None = None
    tubes_N: float | None = None
    phi_water_liquid: bool = False


def rho_gas(p, cfg):
    """Gas density in eqs 9 and 11 [kg/m3]: the printed 7, or the ideal-gas syngas density (break row)."""
    if not cfg.rho_ideal:
        return p["rho_G"]
    m_syn = (28.010 + 2.0 * 2.016) / 3.0 * 1e-3      # kg/mol of H2/CO = 2 syngas
    return p["P"] * 1e6 * m_syn / (R_GAS * p["T"])


def density_factor(p, rho_g):
    """Eq. 11: DF = sqrt(1.29/rho_G)."""
    return np.sqrt(p["rho_G_ref"] / rho_g)


# codehealth: allow params -- the operating point (U, eps_s, D_T), the reading and the gas density are the closure's inputs
def hydrodynamics(p, U, eps_s, D_T, reading, rho_g):
    """Eqs 9, 1, 6, 4, 5, 3 or 10, 2 and 12 at one condition (reading MK: eps_b of ``MK_EB``, V_b from eq. 2).

    Returns
    -------
    dict
        edf, vs, udf, ub0 (= U - U_df), db, sf, af, df, vb, eb, e.

    Raises
    ------
    ValueError
        If eq. 9 gives a negative small-bubble holdup (eps_s above eps_df0 / c_edf).
    """
    edf = p["eps_df0"] * (rho_g / p["rho_G_ref"]) ** p["n_edf"] * (1 - p["c_edf"] / p["eps_df0"] * eps_s)  # (9)
    if edf < 0.0:
        lim = p["eps_df0"] / p["c_edf"]
        raise ValueError(f"eq. 9 gives a negative small-bubble holdup {edf:.4f} at solids fraction eps_s = {eps_s:g}: "
                         f"the closures hold only for eps_s below {lim:.3f}")
    vs = p["V_small0"] * (1 + p["c_vs"] / p["V_small0"] * eps_s)                                            # (1)
    udf = vs * edf
    ub0 = U - udf
    db = p["gamma"] * ub0 ** p["delta"]                                                                     # (6)
    r = db / D_T
    sf = 1.0 if r < p["sf_lo"] else (p["sf_c2"] * np.exp(-r) if r < p["sf_hi"] else p["sf_c3"] * np.sqrt(1 / r))
    af = p["alpha"] + p["beta"] * ub0                                                                       # (5)
    df = density_factor(p, rho_g) if reading == "A" else 1.0                                                # (11)
    vb = p["c_vb"] * np.sqrt(G * db) * sf * af * df                                                         # (3), (10)
    eb = ub0 / vb                                                                                           # (2)
    if reading == "MK":
        eb = MK_EB["c"] * min(D_T, MK_EB["dt_cap"]) ** MK_EB["n_dt"] * ub0 ** MK_EB["n_u"]
        vb = ub0 / eb
    e = eb + edf * (1 - eb)                                                                                 # (12)
    return dict(edf=edf, vs=vs, udf=udf, ub0=ub0, db=db, sf=sf, af=af, df=df, vb=vb, eb=eb, e=e)


# codehealth: allow params -- eq. 15-16 inputs plus the two break-row switches
def dax_eq16(p, U, D_T, nu=None, dt_pow=1.0):
    """Eqs 15-16: D_ax,L = 0.31 V_L(0) D_T with V_L(0) = 0.2 (g D_T)^(1/2) (U^3/(g nu_L))^(1/8) [m2/s]."""
    nu = p["nu_L"] if nu is None else nu
    vl0 = p["VL_c"] * np.sqrt(G * D_T) * (U ** 3 / (G * nu)) ** 0.125
    return p["Dax_c"] * vl0 * D_T ** dt_pow


def dax_sk(p, vb, D_T, dt_pow=1.0):
    """Sie and Krishna (1999), p. 67: D_ax = 0.25 V_b D_T [m2/s] (dt_pow: break row)."""
    return p["SK_c"] * vb * D_T ** dt_pow


def kinetic_constants(p, b_fac=1.0, a_fac=1.0):
    """Eqs 18-19 at the reactor temperature: a [mol CO/(s kg bar2)], b [1/bar]."""
    T = p["T"]
    a = a_fac * p["a0"] * np.exp(p["Ea"] * (1 / p["T_ref"] - 1 / T))
    b = b_fac * p["b0"] * np.exp(-p["Eb"] * (1 / p["T_ref"] - 1 / T))
    return a, b


def feed(p):
    """Feed concentrations of CO and H2 [mol/m3]: 5 % inerts, H2/CO = 2, ideal gas at P and T."""
    c_tot = p["P"] * 1e6 / (R_GAS * p["T"])
    syn = (1 - p["inerts"] / 100) * c_tot
    return np.array([syn / (1 + p["H2_CO"]), syn * p["H2_CO"] / (1 + p["H2_CO"])])


def dense_dax(p, cfg, h, rho_g):
    """Liquid axial dispersion coefficient of the configuration's recipe [m2/s].

    Eq. 16 (KS) at the configuration's diameter, or SK's 0.25 V_b D_T with V_b of the hydrodynamics ``h``.
    """
    if cfg.dax == "sk":
        vb_sk = h["vb"] if cfg.reading == "A" or not cfg.sk_df else h["vb"] * density_factor(p, rho_g)
        return dax_sk(p, vb_sk, cfg.D_T, cfg.dax_dt_pow)
    d_t = 7.0 if cfg.pilot_dax_7m else cfg.D_T
    return dax_eq16(p, cfg.U, d_t, nu=p["mu_L"] / p["rho_L"] if cfg.nu_table else None, dt_pow=cfg.dax_dt_pow)


class Case:
    """All derived quantities of one :class:`Config`, plus the rate in scaled form."""

    def __init__(self, p, cfg, dax=None):
        self.p, self.cfg = p, cfg
        self.rho_g = rho_gas(p, cfg)
        self.h = hydrodynamics(p, cfg.U, cfg.eps_s, cfg.D_T, cfg.reading, self.rho_g)
        h = self.h
        self.U, self.H = cfg.U, p["H"]
        self.udf, self.ub0 = h["udf"], h["ub0"]
        self.m = np.array([p["m_CO"], p["m_H2"]])
        D_L = np.array([p["D_CO_L"], p["D_H2_L"]])
        self.K = cfg.kla_fac * p["kla_c"] * h["eb"] * np.sqrt(D_L / p["D_L_ref"]) / self.m   # (14), per m_i
        self.cat = (1 - h["e"]) * cfg.eps_s * p["rho_p"]                                      # kg_cat/m3
        eps_p = p["V_o"] * p["rho_p"]
        self.eL = (1 - h["e"]) * ((1 - cfg.eps_s) + (cfg.eps_s * eps_p if cfg.pore else 0.0))
        self.esb = h["edf"] * (1 - h["eb"])
        self.phi = p["phi"] if cfg.phi is None else cfg.phi
        self.c_in = feed(p)
        self.wgt = self.c_in / self.c_in.sum()
        self.a, self.b = kinetic_constants(p, cfg.b_fac, cfg.a_fac)
        self.pfac = R_GAS * p["T"] * 1e-5                         # bar per mol/m3
        self.nu = NU
        self.dax = dense_dax(p, cfg, h, self.rho_g) if dax is None else dax
        self.r0 = self._rate_ys(self.c_in)
        self.klin = self.r0 / (self.c_in[0] * self.pfac)

    def E(self, dax=None, no_m=False):
        """Effective dispersion of the dense phase per species, D_ax (eps_L/m_i + eps_sb) [m2/s]."""
        dax = self.dax if dax is None else dax
        e = dax * (self.eL / (np.ones(2) if no_m else self.m) + self.esb)
        return np.full(2, e.mean()) if self.cfg.e_equal else e

    def _rate_ys(self, w):
        pco, ph2 = w[..., 0] * self.pfac, w[..., 1] * self.pfac
        return self.a * ph2 * pco / (1 + self.b * pco) ** 2                     # (17)

    def rate(self, w):
        """CO consumption rate [mol/(kg_cat s)] at dense-phase gas-equivalent concentrations w [mol/m3]."""
        if self.cfg.rate == "zero":
            return np.full(np.shape(w)[:-1], self.r0)
        if self.cfg.rate == "linear":
            return self.klin * w[..., 0] * self.pfac
        return self._rate_ys(w)

    def sink(self, x):
        """Consumption per scaled species, nu_i rho_cat R(w)/c_in,i [1/s], with x = w/c_in."""
        r = self.rate(x * self.c_in)
        return self.cat * r[..., None] * self.nu / self.c_in

    def contraction(self, y):
        """s = 1 + phi chi_b, chi_b the molar syngas conversion of the large bubbles."""
        return 1.0 + self.phi * (1.0 - y @ self.wgt)

    def chi(self, yH, xH):
        """Syngas conversion from the outlet faces of both phases."""
        return 1.0 - (self.ub0 * (self.c_in * yH).sum() + self.udf * (self.c_in * xH).sum()) / (
            self.U * self.c_in.sum())


WM_STARTS = (0.5, 0.2, 0.05, 0.9)     # starts of the well-mixed root, in order


def well_mixed(case):
    """Well-mixed dense phase (E -> infinity): bubble IVP at fixed x and the global dense-phase balance.

    Returns
    -------
    dict
        chi, x (dense phase, scaled), y_of_z (callable bubble profile), retries (starts of
        ``WM_STARTS`` rejected before the physical root).

    Raises
    ------
    RuntimeError
        When no start gives a root with residual at most 1e-12 and 0 < x < 1 for every unknown.
    """
    c = case

    def bubbles(x):
        def f(z, y):
            return -c.K / c.ub0 * (y / c.contraction(y) - x)
        s = solve_ivp(f, (0.0, c.H), np.ones(2), method="LSODA", rtol=1e-12, atol=1e-14, dense_output=True)
        if s.status != 0:
            raise RuntimeError("well-mixed bubble IVP failed")
        return s

    def res(x):
        s = bubbles(x)
        yH = s.y[:, -1]
        outflow = 0.0 if c.cfg.drop_udf_wm else c.udf * x
        return c.udf - outflow + c.ub0 * (1 - yH) - c.sink(x) * c.H

    for retries, x0 in enumerate(WM_STARTS):     # the first start whose root is physical, 0 < x < 1
        sol = root(res, np.full(2, x0), method="hybr", options={"xtol": 1e-13})
        if np.max(np.abs(res(sol.x))) <= 1e-12 and np.all((sol.x > 0.0) & (sol.x < 1.0)):
            break
    else:
        raise RuntimeError("well-mixed root: no root with 0 < x < 1 from any start")
    x = sol.x
    s = bubbles(x)
    xH = np.zeros(2) if c.cfg.drop_udf_wm else x
    return dict(chi=c.chi(s.y[:, -1], xH), x=x, y_of_z=s.sol, retries=retries)


def plug_ivp(case):
    """Plug-flow dense phase (E = 0): both phases as an initial value problem from the inlet."""
    c = case

    phi = 0.0 if c.cfg.plug_phi0 else c.phi

    def f(z, u):
        y, x = u[:2], u[2:]
        tr = c.K * (y / (1.0 + phi * (1.0 - y @ c.wgt)) - x)
        return np.concatenate([-tr / c.ub0, (tr - c.sink(x)) / c.udf])
    s = solve_ivp(f, (0.0, c.H), np.ones(4), method="LSODA", rtol=1e-12, atol=1e-14)
    if s.status != 0:
        raise RuntimeError("plug IVP failed")
    return dict(chi=c.chi(s.y[:2, -1], s.y[2:, -1]))


def linear_exact(case, dax=None):
    """CO conversion of the linear surrogate (phi = 0, R = k p_CO) from the eigenmodes.

    The CO equations decouple: Y = (y, x, G) with G = U_df x - E dx/dz obeys Y' = A Y,
    y(0) = 1, G(0) = U_df, G(H) = U_df x(H). Each mode is anchored at the end where it decays
    (z = 0 for a negative eigenvalue, z = H for a positive one), so no exponential overflows.
    """
    c = case
    E = c.E(dax, no_m=c.cfg.e_no_m == "all")[0]
    K, k = c.K[0], c.cat * c.klin * c.pfac
    A = np.array([[-K / c.ub0, K / c.ub0, 0.0],
                  [0.0, c.udf / E, -1.0 / E],
                  [K, -K - k, 0.0]])
    lam, V = np.linalg.eig(A)
    lam, V = lam.real, V.real          # the three eigenvalues of this system are real
    z0 = np.where(lam > 0, c.H, 0.0)
    e0, eH = np.exp(lam * (0.0 - z0)), np.exp(lam * (c.H - z0))
    Y0, YH = V * e0, V * eH            # columns: mode values at z = 0 and z = H
    B = np.vstack([Y0[0], Y0[2], YH[2] - c.udf * YH[1]])
    coef = np.linalg.solve(B, np.array([1.0, c.udf, 0.0]))
    yH, xH = YH[0] @ coef, YH[1] @ coef
    return 1.0 - (c.ub0 * yH + c.udf * xH) / c.U


# codehealth: allow params -- the case, the warm-start mesh and profile, the dispersion and the tolerance
def bvp(case, z0, u0, dax=None, tol=1e-9):
    """The dispersed model by scipy solve_bvp on (y, x, G), warm-started from a profile.

    Parameters
    ----------
    z0 : array
        Mesh of the initial guess (cell centres plus the two ends).
    u0 : array, shape (6, len(z0))
        Initial guess (y_CO, y_H2, x_CO, x_H2, G_CO, G_H2), with G = U_df x - E dx/dz.
    """
    c = case
    E = c.E(dax, no_m=c.cfg.e_no_m == "all")

    def f(z, u):
        y, x, g = u[:2], u[2:4], u[4:]
        s = c.contraction(y.T)
        tr = c.K[:, None] * (y / s - x)
        return np.vstack([-tr / c.ub0, (c.udf * x - g) / E[:, None], tr - c.sink(x.T).T])

    def bc(ua, ub):
        return np.concatenate([ua[:2] - 1.0, ua[4:] - c.udf, ub[4:] - c.udf * ub[2:4]])

    s = solve_bvp(f, bc, z0, u0, tol=tol, max_nodes=200000)
    if s.status != 0:
        raise RuntimeError(f"solve_bvp failed: {s.message}")
    yH, xH = s.y[:2, -1], s.y[2:4, -1]
    return dict(chi=c.chi(yH, xH), xco_ratio=s.y[2, -1] / s.y[2, 0], xco_0=s.y[2, 0])


def _dense(a):
    """A boundary vector from pymrm as a flat dense array."""
    return np.asarray(a.todense() if sparse.issparse(a) else a).ravel()


class DispersedFV:
    """The dispersed two-phase model in pymrm: one monolithic Newton system on a uniform cell-centred grid.

    Parameters
    ----------
    case : Case
    n : int
        Number of cells.
    dax : float, optional
        Dense-phase dispersion coefficient [m2/s]; default the case's. ``0`` gives the plug-flow dense phase;
        for a small value at high conversion start :meth:`solve` from the solution at a larger one.
    """

    def __init__(self, case, n, dax=None):
        c = self.c = case
        self.n = n
        self.dax = c.dax if dax is None else dax
        self.E = c.E(self.dax, no_m=c.cfg.e_no_m in ("all", "pymrm"))
        self.z_f = np.linspace(0.0, c.H, n + 1)
        self.z_c = 0.5 * (self.z_f[1:] + self.z_f[:-1])
        self.dz = np.diff(self.z_f)
        # Large bubbles, z = 0: F_i = (U - U_df) c_in,i, i.e. y = 1 (Dirichlet a = 0, b = 1, d = 1).
        # z = H: convective outflow, the face carries the last cell.
        self.bc_g = ({"a": 0.0, "b": 1.0, "d": 1.0}, {"outflow": True})
        # Dense phase, z = 0, outward normal -z: U_df x - E dx/dz = U_df (Danckwerts), i.e.
        # (E/U_df) dx/dn + x = 1. z = H, outward normal +z: dx/dz = 0. E = 0 makes the inlet Dirichlet x = 1.
        self.bc_d = [({"a": E_i / c.udf, "b": 1.0, "d": 1.0}, {"a": 1.0, "b": 0.0, "d": 0.0}) for E_i in self.E]
        self._build_operators()

    def _conv(self, shape, bc):
        conv, conv_bc = construct_convflux_upwind(shape, self.z_f, self.z_c, bc, v=1.0)
        if self.c.cfg.central:   # break row: central face values at the interior faces
            n = self.n
            d0 = np.r_[0.0, 0.5 * np.ones(n - 1)]       # (f, f): +0.5 at the interior faces f = 1..n-1
            dm = np.r_[-0.5 * np.ones(n - 1), 0.0]      # (f, f - 1): -0.5 at the same faces
            conv = conv + sparse.diags_array([d0, dm], offsets=[0, -1], shape=conv.shape, format="csc")
        return conv, conv_bc

    def _build_operators(self):
        """Assemble the constant linear part once; layout (n, 2 phases, 2 species), four fields per cell."""
        c, n = self.c, self.n
        shape = (n, 1)   # one operator per field: each dense species has its own Danckwerts coefficient
        div = construct_div(shape, self.z_f, nu=0)   # nu = 0: constant cross-section
        # per field: convective coefficient, conv, conv_bc, diffusive coefficient, grad, grad_bc
        self.ops = []
        conv_g, conv_g_bc = self._conv(shape, self.bc_g)
        zero = (sparse.csc_array(conv_g.shape), np.zeros(n + 1))
        for _ in range(2):   # gas fields: (U - U_df) dy/dz
            self.ops.append((c.ub0, conv_g, _dense(conv_g_bc), 0.0, *zero))
        for i in range(2):   # dense fields: d/dz (U_df x - E_i dx/dz), the same bc in both operators
            conv_d, conv_d_bc = self._conv(shape, self.bc_d[i])
            grad, grad_bc = construct_grad(shape, self.z_f, self.z_c, self.bc_d[i])
            self.ops.append((c.udf, conv_d, _dense(conv_d_bc), self.E[i], grad, _dense(grad_bc)))
        self.div = div
        lin = [div @ (v * cv - d * gr) for v, cv, _, d, gr, _ in self.ops]
        self.lin = sum(sparse.kron(lin[k], sparse.diags_array(np.eye(4)[k], format="csc"), format="csc")
                       for k in range(4))
        self.numjac = NumJac((n, 2, 2), axes_blocks=[-2, -1])   # pointwise source: phases and species of a cell

    def fluxes(self, u):
        """Face fluxes of the four fields, shape (n + 1, 4): convective minus diffusive, bc included."""
        u = u.reshape(self.n, 4)
        return np.column_stack([v * (cv @ u[:, k] + cb) - d * (gr @ u[:, k] + gb)
                                for k, (v, cv, cb, d, gr, gb) in enumerate(self.ops)])

    def source(self, u):
        """Interphase transfer and reaction per cell, shape (n, 2, 2)."""
        c = self.c
        u = u.reshape(self.n, 2, 2)
        y, x = u[:, 0], u[:, 1]
        tr = c.K * (y / c.contraction(y)[:, None] - x)
        snk = c.sink(x) * np.array([1.0, c.cfg.nu_h2_fv / 2.0])
        return np.stack([tr, -tr + snk], axis=1)

    def residual(self, u):
        """Residual (divergence of the face fluxes plus the source) and its Jacobian.

        The fluxes are formed first and differenced once, so that a large dispersion coefficient
        multiplies differences of neighbouring values, not the values themselves.
        """
        src, jac_src = self.numjac(self.source, u.reshape(self.n, 2, 2))
        return (self.div @ self.fluxes(u)).ravel() + src.ravel(), self.lin + jac_src

    def guess_well_mixed(self, wm):
        """Initial state: the well-mixed solution (uniform x, its bubble profile)."""
        y = wm["y_of_z"](self.z_c).T
        x = np.tile(wm["x"], (self.n, 1))
        return np.stack([y, x], axis=1).ravel()

    # codehealth: allow state_writes -- the solved state and its iteration count are the object's result
    def solve(self, u0):
        """Newton from ``u0``; raises unless it converges to a state with positive concentrations.

        The positivity check is skipped for the zero-order rate, which does not vanish with the concentration.
        """
        sol = newton(self.residual, u0, tol=1e-9, maxfev=60, stagnation=True)
        if not sol.success:
            raise RuntimeError(f"newton failed at n = {self.n}: status {sol.status}")
        if self.c.cfg.rate != "zero" and sol.x.min() <= 0:
            raise RuntimeError(f"non-physical root at n = {self.n}, dax = {self.dax:g} (smallest unknown "
                               f"{sol.x.min():.2g}): start from a solution at a larger dax")
        self.u = sol.x
        self.its = int(sol.nit) if hasattr(sol, "nit") else len(getattr(sol, "history", []))
        return self

    def faces(self):
        """Inlet and outlet face values of the four fields from compute_boundary_values under their bc."""
        u = self.u.reshape(self.n, 4)
        lo, hi = np.empty(4), np.empty(4)
        for k in range(4):
            bc = self.bc_g if k < 2 else self.bc_d[k - 2]
            v0, _, v1, _ = compute_boundary_values(u[:, k:k + 1], self.z_f, self.z_c, bc)
            lo[k], hi[k] = np.ravel(v0)[0], np.ravel(v1)[0]
        return lo, hi

    def results(self):
        """chi, the outlet-to-inlet ratio of dissolved CO and the relative syngas balance."""
        c = self.c
        lo, hi = self.faces()
        chi = c.chi(hi[:2], hi[2:])
        x = self.u.reshape(self.n, 2, 2)[:, 1]
        consumed = 3.0 * (c.cat * c.rate(x * c.c_in) * self.dz).sum()
        out = c.ub0 * (c.c_in * hi[:2]).sum() + c.udf * (c.c_in * hi[2:]).sum()
        bal = (c.U * c.c_in.sum() - out - consumed) / (c.U * c.c_in.sum())
        return dict(chi=chi, xco_ratio=hi[2] / lo[2], balance=bal, its=self.its)

    def profile(self):
        """Cell-centre profiles: z, y (n, 2), x (n, 2)."""
        u = self.u.reshape(self.n, 2, 2)
        return self.z_c, u[:, 0], u[:, 1]

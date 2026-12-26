"""Marangio, Santarelli and Cali (2009): PEM electrolyser voltage and a resolved membrane (page J3.9).

Two parts. The cell-voltage expression of the paper (Eq. 65), its inversion on the drawn curves and
the refits of the measured points are NumPy and SciPy. The water balance over the membrane is a
finite-volume model in pymrm: electro-osmotic drag, diffusion and Darcy back flow, with one algebraic
row at the cathode face through which water may leave but not enter.

Units: current density i and exchange current densities in A/cm2, area resistance in ohm cm2, voltage
in V, every other quantity in SI. No plotting and no data loading here.
"""

from dataclasses import dataclass, replace

import numpy as np
from pymrm import NumJac, construct_div, construct_grad, interp_cntr_to_stagg, newton
from pymrm.checks import check_jacobian, find_roots, observed_orders
from scipy.optimize import least_squares, minimize_scalar
from scipy.sparse import block_array, csc_array

R = 8.314            # J/(mol K)
F = 96485.0          # C/mol, p. 1144
PAIRS = ((1, 1), (0, 0), (1, 0), (0, 1))     # exponents (drag, Darcy) in the water content
STARVED = {(1, 1): (1.0, 1.7), (0, 0): (1.0, 1.7), (1, 0): (1.0, 1.5), (0, 1): (1.5, 15.0)}   # (Peo, Ppe)


@dataclass(frozen=True)
class Config:
    """Constants, readings and numerical settings; a break row changes one of them."""

    # printed constants (p. 1144 unless stated)
    a_an: float = 2.0              # p. 1146
    a_cat: float = 0.5             # p. 1146
    C_H: float = 1000.0            # mol/m3
    Dw: float = 1.28e-10           # m2/s
    K_darcy: float = 1.58e-18      # m2
    K_e: float = 1.13e-19          # m2
    nd: float = 7.0                # mol H2O per mol H+
    rho: float = 1000.0            # kg/m3
    mu: float = 1.1e-3             # Pa s
    s1: float = 0.005139           # Eq. 63 (p. 1152)
    s2: float = 0.00326
    s_T: float = 1268.0            # K, temperature coefficient of Eq. 63 (reference 303 K)
    printed_step: tuple = ((40, 0.130), (55, 0.100))      # V, 1 to 7 MPa at 1 A/cm2, p. 1157
    printed_T_step: tuple = (0.070, 0.100)                # V, 40 to 55 C at 1 and 7 MPa, p. 1157
    carmo: tuple = (1.0e-7, 1.0e-3)                       # A/cm2, Carmo et al. Table 6
    # chosen by the page
    Mw: float = 0.018              # kg/mol
    dm: float = 254e-6             # m, nominal Nafion 110 (10 mil)
    lam0: float = 22.0             # liquid-equilibrated water content
    dP_high: float = 6.9e6         # Pa, 7 MPa against 0.1 MPa
    dP_low: float = 0.9e6          # Pa, 1 MPa against 0.1 MPa
    i0an: float = 1.5e-10          # A/cm2, read from the drawn curves (R2)
    dEdT: float = 0.846e-3         # V/K, 163.3/(2F), fall of the reversible voltage with temperature
    i_cut: float = 0.03            # A/cm2, measured points used in the refits
    i_low: float = 0.25            # A/cm2, end of the low-current group
    i_max_drop: float = 1.2        # A/cm2, upper end of the reduced sets of test B: drops its two points at equal voltage
    ln_i0cat_max: float = 5.0      # upper end of the scan of ln i0cat in the refits
    # parts a defect can change
    o2_per_h2: float = 0.5         # mol O2 per mol H2 in the pressure term with both sides at pressure
    i_max_fit: float = np.inf      # A/cm2, upper end of the points of test B used in the refits
    i_zero: float = -1.0           # A/cm2, lower end of the sets that include the point near zero current
    z: float = 2.0                 # electrons per H2 in the Nernst term
    i_read: float = 1.0            # A/cm2, where the curves of Fig. 23 are read
    carmo_an_only: bool = False
    p_high_40: int = 70            # bar, curve that supplies R of the high-pressure state at 40 C
    i0cat_55_10: bool = False      # force the 2 MPa value of i0cat on the 55 C, 1 MPa curve
    fig_1MPa: str = "23"           # or "22a": figure that supplies the 1 MPa state of the split
    T_table: float = 298.15        # K, where Table 1 is evaluated
    second_ref: int = 20           # bar, second reference pressure of the split
    hold_K1: bool = False          # keep the paper's K1 in the fit without a cathode loss
    a_an_anode_route: float = 2.0  # transfer coefficient in the fit with a free i0an only
    nernst_sign: float = 1.0       # pressure term in the K1 carried from test A to test B
    D_all: float | None = None     # one D_H+ (m2/s) for all tests in the water-content reading
    K_drop: float | None = None    # permeability in the pressure term of Eq. 60
    dP_ic: float = 6.9e6           # Pa, for the current of zero net water flux
    flat_pe: tuple = (3.0, 1.0)    # (Peo, Ppe) of the flat-state test
    cathode: str = "leave only"    # or "wet": liquid at the cathode face, water may enter
    wet_run: str = "wet"           # cathode row of the test with liquid at the cathode face
    bar_factor: float = 1.0        # half bar of Fig. 19 used, over the drawn one
    low_bar_factor: float = 1.0    # the same for the points at or below i_cut (the lowest point of each test)
    bar_floor: float = 5e-3        # V, added in quadrature to a drawn half bar for the weights of a refit
    open_tol: float = 1e-3         # V rms, how closely a curve must be redrawn for its i0cat to count
    face: str = "central"          # or "upwind": face value in the drag and Darcy terms
    T_fv: float = 313.15           # K, finite-volume route of the membrane resistance only
    nd_fv: float = 7.0             # finite-volume route of the dry-out permeability only
    tol: float = 1e-11             # newton step tolerance
    ladder: tuple = (25, 50, 100, 200, 400)


C0 = Config()


# ------------------------------------------------------------------------------- closed forms
def nernst(cfg, T, ratio):
    """Pressure term of Eqs. 2 and 4 (V) for a hydrogen pressure ratio."""
    return R * T / (cfg.z * F) * np.log(ratio)


def nernst_both_sides(cfg, T, ratio):
    """Pressure term (V) when the hydrogen and the oxygen pressure both rise by ``ratio``."""
    return nernst(cfg, T, ratio) * (1 + cfg.o2_per_h2)


def hydrogen_fraction(cfg):
    """Hydrogen mole fraction of Eq. 37 with the drag water counted and no back flow: 1/2 H2 and n_d H2O per proton."""
    return 0.5 / (0.5 + cfg.nd)


def eta_act(T, i, i0, alpha):
    """Activation overvoltage, Eqs. 11 and 12 (V)."""
    return R * T / (alpha * F) * np.arcsinh(np.asarray(i) / (2 * i0))


def sigma_ion(cfg, D, T, C=None):
    """Conductivity of Eq. 62, S/m; D in m2/s."""
    return F**2 * (cfg.C_H if C is None else C) * D / (R * T)


def arrhenius(T, E=1268.0):
    """Temperature factor of Eq. 63; ``E`` in K."""
    return np.exp(E * (1 / 303 - 1 / T))


def sigma_lambda(cfg, lam, T):
    """Conductivity of Eq. 63, S/cm."""
    return (cfg.s1 * lam - cfg.s2) * arrhenius(T, cfg.s_T)


def lambda_equivalent(cfg, D, T):
    """Water content at which Eq. 63 gives the conductivity of Eq. 62."""
    return (sigma_ion(cfg, D, T) / 100 / arrhenius(T, cfg.s_T) + cfg.s2) / cfg.s1


# codehealth: allow params -- the inputs of Eq. 60; K and C are the readings the page compares
def dropped_term(cfg, dP, sigma, K=None, C=None):
    """Eq. 60 at zero current (V): the pressure term absent from Eq. 61. ``sigma`` in S/m."""
    C = cfg.C_H if C is None else C
    K = cfg.K_darcy if K is None else K
    return F * dP * K * C / (sigma * cfg.mu + F**2 * cfg.K_e * C**2)


def diffusion_scale(cfg):
    """Water flux scale C0 Dw/delta_m, mol/(m2 s)."""
    return cfg.rho / cfg.Mw * cfg.Dw / cfg.dm


def darcy_flux(cfg, K, dP):
    """Eq. 24 with the pressure gradient, mol/(m2 s)."""
    return K * cfg.rho / cfg.Mw * dP / (cfg.mu * cfg.dm)


def peclet_drag(cfg, i, nd=None):
    """Drag flux over the diffusion scale; i in A/cm2."""
    return (cfg.nd if nd is None else nd) * i * 1e4 / F / diffusion_scale(cfg)


def peclet_darcy(cfg, K, dP):
    """Darcy flux over the diffusion scale."""
    return darcy_flux(cfg, K, dP) / diffusion_scale(cfg)


def current_zero_flux(cfg, dP, nd=None):
    """Current density (A/cm2) at which drag and Darcy back flow of a wet membrane cancel."""
    return darcy_flux(cfg, cfg.K_darcy, dP) * F / (cfg.nd if nd is None else nd) / 1e4


def w_dry(cfg):
    """Scaled water content at which Eq. 63 loses its conductivity."""
    return cfg.s2 / (cfg.s1 * cfg.lam0)


def profile(peo, ppe, pair, zeta):
    """Closed-form w(zeta) for the cathode row 'leave only'."""
    zeta = np.asarray(zeta, dtype=float)
    if peo >= ppe:
        return np.ones_like(zeta)
    if pair == (0, 0):
        return 1 - (ppe - peo) * zeta
    k, u = {(1, 1): (peo - ppe, 0.0), (0, 1): (-ppe, peo / ppe), (1, 0): (peo, ppe / peo)}[pair]
    return u + (1 - u) * np.exp(k * zeta)


# codehealth: allow params -- the state of one membrane: two Peclet numbers, law pair, temperature, water content
def resistance(cfg, peo, ppe, pair, T, lam0=None):
    """Closed-form membrane resistance (ohm cm2); inf when the cathode face is dry."""
    A, s = cfg.s1 * (cfg.lam0 if lam0 is None else lam0), arrhenius(T, cfg.s_T)
    unit = cfg.dm * 100 / s
    if peo >= ppe:
        return unit / (A - cfg.s2)
    if pair == (0, 0):
        q = ppe - peo
        end = A * (1 - q) - cfg.s2
        return np.inf if end <= 0 else unit * np.log((A - cfg.s2) / end) / (A * q)
    k, u = {(1, 1): (peo - ppe, 0.0), (0, 1): (-ppe, peo / ppe), (1, 0): (peo, ppe / peo)}[pair]
    al, be = A * u - cfg.s2, A * (1 - u)
    end = al + be * np.exp(k)
    return np.inf if end <= 0 else unit * (k - np.log(end / (al + be))) / (k * al)


def ppe_dry(cfg, peo, pair):
    """Ppe at which the starved cathode face reaches ``w_dry``; pairs (1,1), (0,0), (1,0)."""
    wd = w_dry(cfg)
    return {(1, 1): peo + np.log(1 / wd), (0, 0): peo + 1 - wd,
            (1, 0): peo * (np.exp(peo) - wd) / np.expm1(peo)}[pair]


# ------------------------------------------------------------------------------- resolved membrane
class Membrane:
    """Water balance over the membrane on ``n`` uniform cells, w = lambda/lambda0, zeta from the anode.

    ``dN/dzeta = 0`` with ``N = Peo w^p - Ppe w^m - dw/dzeta`` and ``w(0) = 1``. The cathode face value
    ``w_c`` is an extra unknown with the algebraic row ``min(N_c, 1 - w_c) = 0``: water may leave, not
    enter. With ``cathode = "wet"`` the row is ``w_c = 1`` whatever the sign of the flux.

    Parameters
    ----------
    cfg : Config
    n : int
        Number of cells.
    pair : tuple of int
        Exponents ``(p, m)`` of the drag and Darcy laws.
    """

    def __init__(self, cfg, n, pair):
        self.cfg, self.n, (self.p, self.m) = cfg, n, pair
        self.x_f = np.linspace(0, 1, n + 1)
        self.x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        # zeta = 0: w = 1; zeta = 1: w = w_c, an external unknown (shapes_d), so the matrices are constant
        bc = ({"a": 0, "b": 1, "d": 1.0}, {"a": 0, "b": 1, "d": 1.0})
        self.grad, g_an, g_cat = construct_grad((n, 1), self.x_f, self.x_c, bc, axis=0, shapes_d=(None, (1, 1)))
        self.g_an = g_an.toarray().ravel()
        self.g_cat = g_cat.toarray().ravel()
        self.div = construct_div((n, 1), self.x_f, nu=0, axis=0)      # nu = 0: Cartesian
        self.jac_diff = -(self.div @ self.grad)
        self.numjac = NumJac((n, 1), axes_diagonals=[0])              # the face value couples neighbours

    def _faces(self, w, wc, upwind_left):
        wf = interp_cntr_to_stagg(w, self.x_f, self.x_c).ravel()
        if self.cfg.face == "upwind":
            v = w.ravel()
            wf = np.r_[1.0, v[:-1] if upwind_left else v[1:], wc]
        wf[0], wf[-1] = 1.0, wc
        return wf

    def _carried(self, w, wc, peo, ppe):
        wf = self._faces(w, wc, peo >= ppe)
        return peo * wf**self.p - ppe * wf**self.m

    def flux(self, x, peo, ppe):
        """Scaled water flux to the cathode on all faces."""
        w, wc = x[:self.n].reshape(-1, 1), x[self.n]
        return self._carried(w, wc, peo, ppe) - (self.grad @ w.ravel() + self.g_an + self.g_cat * wc)

    def residual(self, x, peo, ppe=None, w_target=None):
        """Residual and Jacobian; with ``w_target`` the last unknown is Ppe and the last row sets w_c."""
        n = self.n
        bordered = w_target is not None
        w, wc = x[:n].reshape(-1, 1), x[n]
        ppe = x[n + 1] if bordered else ppe
        _, jac_c = self.numjac(lambda y: (self.div @ self._carried(y, wc, peo, ppe)).reshape(-1, 1), w)
        flux = self.flux(x, peo, ppe)
        d_wc = -self.g_cat.copy()                                     # dN/dw_c on the faces
        d_wc[-1] += peo * self.p * wc**max(self.p - 1, 0) - ppe * self.m * wc**max(self.m - 1, 0)
        starved = bordered or (self.cfg.cathode == "leave only" and flux[-1] < 1 - wc)
        if starved:                                                   # N_c = 0
            alg, row, corner = flux[-1], -self.grad[[n], :], d_wc[-1]
        else:                                                         # w_c = 1
            alg, row, corner = 1 - wc, csc_array((1, n)), -1.0
        g = np.r_[self.div @ flux, alg]
        J = [[jac_c + self.jac_diff, csc_array((self.div @ d_wc).reshape(-1, 1))], [row, csc_array([[corner]])]]
        if bordered:
            d_ppe = -self._faces(w, wc, peo >= ppe)**self.m
            J[0].append(csc_array((self.div @ d_ppe).reshape(-1, 1)))
            J[1].append(csc_array([[d_ppe[-1]]]))
            J.append([csc_array((1, n)), csc_array([[1.0]]), csc_array((1, 1))])
            g = np.r_[g, wc - w_target]
        return g, block_array(J, format="csc")

    def _newton(self, x0, args):
        sol = newton(self.residual, x0, args=args, tol=self.cfg.tol, stagnation=True)
        if not sol.success:
            raise RuntimeError(f"membrane solve failed: {sol.message}")
        return sol.x

    def solve(self, peo, ppe):
        """Cell values of w followed by the cathode face value, from the uniform state w = 1."""
        return self._newton(np.ones(self.n + 1), (peo, ppe))

    def solve_dry(self, peo, w_target):
        """Ppe at which the starved cathode face reaches ``w_target`` (one bordered solve)."""
        x0 = np.r_[1 + (w_target - 1) * self.x_c, w_target, peo + 2.0]
        return float(self._newton(x0, (peo, None, w_target))[-1])

    def resistance(self, x, T):
        """delta_m int dzeta/sigma (Eq. 63) by the midpoint rule, ohm cm2."""
        s = sigma_lambda(self.cfg, self.cfg.lam0 * x[:self.n], T)
        return float(np.sum(np.diff(self.x_f) / s) * self.cfg.dm * 100)


# ------------------------------------------------------------------------------- curve fits (NumPy, SciPy)
def _lsq(cols, b, w=None):
    A = np.column_stack(cols)
    ww = np.ones_like(b) if w is None else w
    z = np.linalg.lstsq(A * ww[:, None], b * ww, rcond=None)[0]
    e = A @ z - b
    return z, e, float(np.sqrt(np.sum((ww * e)**2) / np.sum(ww**2)))


def _scan_min(f, lo, hi, n=131):
    """Minimum of f on [lo, hi]: scan, then a bounded search next to the best node; an end is returned as such."""
    ls = np.linspace(lo, hi, n)
    j = int(np.argmin([f(q) for q in ls]))
    if j in (0, n - 1):
        return float(ls[j]), True
    s = minimize_scalar(f, bracket=(ls[j - 1], ls[j], ls[j + 1]), tol=1e-12)
    return float(s.x), False


# codehealth: allow params -- one curve, its temperature and one optional held constant
def invert_curve(cfg, x, y, T, i0cat=None):
    """Fit V = c + (RT/a_an F) ln i + cathode term + r i to a drawn curve (c, r and i0cat free)."""
    m = x > 0.004
    x, y = x[m], y[m]
    b = y - R * T / (cfg.a_an * F) * np.log(x)
    one = np.ones_like(x)

    def at(q):
        return _lsq([one, x], b - eta_act(T, x, np.exp(q), cfg.a_cat))

    q, edge = (np.log(i0cat), False) if i0cat else _scan_min(lambda s: at(s)[2], -9.0, 6.0)
    z, e, rms = at(q)
    return dict(T=T, c=z[0], r=z[1], i0cat=float(np.exp(q)), rms=rms, edge=edge, at=at)


# codehealth: allow params -- one data set and the choices the page compares (which constant is held, weights)
def refit(cfg, x, y, T, K1=None, cathode="free", w=None):
    """Refit of measured points with i0an fixed.

    ``K1 = None`` frees the constant voltage; ``cathode`` is "free", None (no cathode loss) or a value of
    i0cat. The ohmic resistance is always free. Returns K1, r, i0cat, the residuals and their rms (V).
    """
    b0 = y - eta_act(T, x, cfg.i0an, cfg.a_an) - (0.0 if K1 is None else K1)
    cols = [x] + ([np.ones_like(x)] if K1 is None else [])

    def at(q):
        return _lsq(cols, b0 - (0.0 if q is None else eta_act(T, x, np.exp(q), cfg.a_cat)), w)

    q, edge = None, False
    if cathode == "free":
        q, edge = _scan_min(lambda s: at(s)[2], -8.0, cfg.ln_i0cat_max)
    elif cathode is not None:
        q = np.log(cathode)
    z, e, rms = at(q)
    return dict(r=z[0], K1=z[1] if K1 is None else K1, i0cat=np.inf if q is None else float(np.exp(q)),
                e=e, rms=rms, edge=edge, at=at)


# codehealth: allow params -- one data set and the held constant voltage
def refit_anode(x, y, T, K1, a_an):
    """No cathode loss, K1 held, i0an and the resistance free: nonlinear least squares with the arcsinh."""
    def f(q):
        return 1e3 * (K1 + R * T / (a_an * F) * np.arcsinh(x / 2 * np.exp(-q[1])) + q[0] * x - y)
    s = least_squares(f, [0.6, -23.0], x_scale=[0.1, 1.0], xtol=1e-14, ftol=1e-14, gtol=1e-14)
    return dict(r=s.x[0], ln_i0an=s.x[1], rms=float(np.sqrt(np.mean(s.fun**2))) / 1e3)


# codehealth: allow params -- one data set and the held constant voltage
def refit_slope(cfg, x, y, T, K1):
    """No cathode loss, K1 and i0an held, the anode transfer coefficient and the resistance free."""
    z, e, rms = _lsq([x, R * T / F * np.arcsinh(x / (2 * cfg.i0an))], y - K1)
    return dict(r=z[0], a_an=1 / z[1], rms=rms)


def predict(cfg, f, x, T):
    """Voltage of a refit ``f`` at current x."""
    cat = 0.0 if np.isinf(f["i0cat"]) else eta_act(T, x, f["i0cat"], cfg.a_cat)
    return f["K1"] + eta_act(T, x, cfg.i0an, cfg.a_an) + cat + f["r"] * x


# ------------------------------------------------------------------------------- data access
TK = {"A": 328.15, "B": 313.15}
P_BAR = {"A": 10, "B": 70}


def drawn(data, fig, T_C, p):
    """Vertices (i, V) of a drawn fit of Fig. 19 or 23."""
    d = data["fits"]
    q = d[(d.figure.astype(str) == fig) & (d.curve == f"{T_C}C {p}bar")]
    return q.i_A_cm2.to_numpy(float), q.V.to_numpy(float)


def grid22(data, panel, T_C, p):
    """Drawn fit of Fig. 22 on the current grid of its file."""
    d = data["grid"]
    q = d[(d.figure.astype(str) == panel) & (d.curve == f"{T_C}C {p // 10}MPa")]
    return q.i_A_cm2.to_numpy(float), q.V_fit.to_numpy(float)


def v0(data, fig, T_C, p):
    """Voltage of a drawn fit at zero current, K1 of Eq. 65; ``p`` as labelled in the figure."""
    d = data["ends"]
    return float(d[(d.figure.astype(str) == fig) & (d.T_C == T_C) & (d.p_label_bar == p)].V0.iloc[0])


def fitted(data, quantity, T_C, p):
    """D_H+ (1e-9 m2/s) or i0cat (A/cm2) of Figs. 20 and 21; nan where the figure has no point."""
    d = data["par"]
    q = d[(d.quantity == quantity) & (d.T_C == T_C) & (d.p_cat_bar == p)].upper_panel
    return float(q.iloc[0]) if len(q) else np.nan


# codehealth: allow params -- one test and the two ends of the current range used
def measured(cfg, data, test, cut=None, top=np.inf):
    """Measured points of Fig. 19 above the cut and below ``top``: i, V, half bar."""
    d = data["points"]
    q = d[(d.test == test) & (d.i_A_cm2 > (cfg.i_cut if cut is None else cut)) & (d.i_A_cm2 < top)]
    return q.i_A_cm2.to_numpy(float), q.V_exp.to_numpy(float), q.half_bar_V.to_numpy(float)


# ------------------------------------------------------------------------------- studies
TABLE_1 = {"H2O": (180.0, -85.4, 15.6, -0.858), "H2": (79.5, -26.3, 4.23, -0.197), "O2": (10.3, 5.4, -0.18, 0.0)}


def table1_voltage(T):
    """Size of Delta G*/(2F), Eqs. 2 and 5 to 8, with Table 1 as printed and the pressure term R ln P0 set to zero."""
    def h(q):
        a, b, c, d = q
        return a * T + 4 / 5 * b * T**1.25 + 2 / 3 * c * T**1.5 + 4 / 7 * d * T**1.75

    def s(q):
        a, b, c, d = q
        return a * np.log(T) + 4 * b * T**0.25 + 2 * c * T**0.5 + 4 / 3 * d * T**0.75
    g = [h(TABLE_1[k]) - T * s(TABLE_1[k]) for k in ("H2", "O2", "H2O")]
    return abs(g[0] + g[1] / 2 - g[2]) / (2 * F)


def study_penalty(cfg, data=None):
    """R1: the printed voltage steps against the Nernst term."""
    out = {"table1_V": table1_voltage(cfg.T_table)}
    for t, dV in cfg.printed_step:
        n = nernst(cfg, t + 273.15, 7.0)
        out |= {f"nernst_{t}_mV": 1e3 * n, f"c1_ratio_{t}": dV / n, f"c1_ratio_low_{t}": (dV - 0.005) / n,
                f"ratio_high_{t}": (dV + 0.005) / n, f"share_{t}": n / dV, f"work_{t}": 2 * F * dV / 1e3,
                f"ideal_work_{t}": R * (t + 273.15) * np.log(7.0) / 1e3,
                f"gauge_ratio_{t}": dV / nernst(cfg, t + 273.15, 7.1 / 1.1)}
        both = nernst_both_sides(cfg, t + 273.15, 7.0)
        wet = nernst(cfg, t + 273.15, 7.0 / hydrogen_fraction(cfg))         # the fraction rises from Eq. 37 to 1
        out |= {f"both_sides_{t}_mV": 1e3 * both, f"both_sides_share_{t}": both / dV,
                f"diluted_{t}_mV": 1e3 * wet, f"diluted_share_{t}": wet / dV}
    out["id_energy"] = max(abs(2 * F * nernst(C0, T, 7.0) / (R * T * np.log(7.0)) - 1) for T in TK.values())
    return out


CURVES = tuple(("23", t, p) for t in (40, 55) for p in (10, 40, 70)) + (("19", 55, 10), ("19", 40, 70))
CUT_BY_FRAME = ("23", 55, 40)          # its first vertex lies on the lower frame of the figure


def study_curves(cfg, data):
    """R2 and R3: the drawn fits inverted with Eq. 65, and the split of the pressure step."""
    inv = {k: invert_curve(cfg, *drawn(data, *k), k[1] + 273.15) for k in CURVES}
    for k, v in inv.items():
        v["K1"] = v0(data, *k)
        v["mln_i0an"] = (v["c"] - v["K1"]) * cfg.a_an * F / (R * v["T"])
    out = {"inv": inv, "c3_rms_max_mV": 1e3 * max(v["rms"] for v in inv.values())}
    ln = [v["mln_i0an"] for k, v in inv.items() if k != CUT_BY_FRAME]
    fac = F**2 * cfg.C_H / R * 1e-13 * 1e6                # r D/T (ohm cm2, 1e-9 m2/s) to um
    dm = {k: v["r"] * fitted(data, "D_H", *k[1:]) / v["T"] * fac for k, v in inv.items()
          if np.isfinite(fitted(data, "D_H", *k[1:]))}
    out |= {"c4_mln_min": min(ln), "c4_mln_max": max(ln), "n_ln": len(ln), "dm": dm, "n_dm": len(dm),
            "c4_dm_min_um": min(dm.values()), "c4_dm_max_um": max(dm.values()), "i0an_mean": float(np.exp(-np.mean(ln)))}
    V = {(t, p): float(np.interp(cfg.i_read, *drawn(data, "23", t, p))) for t in (40, 55) for p in (10, 40, 70)}
    steps = [V[40, 70] - V[40, 10], V[55, 70] - V[55, 10], V[40, 10] - V[55, 10], V[40, 70] - V[55, 70]]
    printed = [q for _, q in cfg.printed_step] + list(cfg.printed_T_step)
    out |= {f"c2_step_{n}_mV": 1e3 * s for n, s in zip(("p40", "p55", "T10", "T70"), steps)}
    out["c2_worst_mV"] = 1e3 * max(abs(a - b) for a, b in zip(steps, printed))
    # the measured points of test B against the curve fitted to them, linear between points
    pts = measured(cfg, data, "B")
    gap = float(np.interp(cfg.i_read, pts[0], pts[1]) - np.interp(cfg.i_read, *drawn(data, "19", 40, 70)))
    out |= {"gap_measured_B_mV": 1e3 * gap, "ratio_measured_40": (dict(cfg.printed_step)[40] + gap) / nernst(cfg, 313.15, 7.0)}
    # the same with the 7 MPa end moved to the lower and upper end of the drawn bar, linear between points
    bar = cfg.bar_factor * float(np.interp(cfg.i_read, pts[0], pts[2]))
    span = bar / nernst(cfg, 313.15, 7.0)
    out |= {"half_bar_B_mV": 1e3 * bar, "ratio_bar_low_40": out["ratio_measured_40"] - span, "ratio_bar_high_40": out["ratio_measured_40"] + span}
    # reading of Carmo et al. (2013), Table 6
    T, (ia, ic) = 313.15, cfg.carmo
    ic = 0.0604 if cfg.carmo_an_only else ic
    out["c5_shift_mV"] = 1e3 * float(eta_act(T, 1.0, ia, cfg.a_an) + eta_act(T, 1.0, ic, cfg.a_cat)
                                     - eta_act(T, 1.0, cfg.i0an, cfg.a_an) - eta_act(T, 1.0, 0.0604, cfg.a_cat))
    return out | study_split(cfg, data, inv, steps[0])


def study_split(cfg, data, inv, step40):
    """R3: the step from 1 (or 2) to 7 MPa divided over K1, cathode and ohmic loss, from the inverted curves."""
    out = {"inv": inv}
    # Fig. 22 at 2 MPa: the reference without the 1 MPa test
    low = {t: invert_curve(cfg, *grid22(data, "22a", t, 20), t + 273.15) for t in (40, 55)}
    for t in (40, 55):
        low[t]["K1"] = v0(data, "22a", t, 20)
    out["low"] = low
    if cfg.fig_1MPa == "22a":
        for t in (40, 55):
            inv["23", t, 10] = inv["23", t, 10] | invert_curve(cfg, *grid22(data, "22a", t, 10), t + 273.15) | dict(K1=v0(data, "22a", t, 10))
    if cfg.i0cat_55_10:
        a = inv["23", 55, 10]
        x, y = drawn(data, "23", 55, 10)
        m = x > 0.004
        q = refit(Config(i0an=float(np.exp(-a["mln_i0an"]))), x[m], y[m], a["T"], K1=a["K1"], cathode=low[55]["i0cat"])
        inv["23", 55, 10] = a | dict(r=q["r"], i0cat=q["i0cat"], rms=q["rms"])
        out["forced_rms_mV"] = 1e3 * q["rms"]

    def cat(v, i0=None):
        return 1e3 * float(eta_act(v["T"], 1.0, v["i0cat"] if i0 is None else i0, cfg.a_cat))

    def split(a, b, r_b=None):
        return dict(K1=1e3 * (b["K1"] - a["K1"]), cathode=cat(b) - cat(a),
                    ohmic=1e3 * ((b["r"] if r_b is None else r_b) - a["r"]))

    S = {("10", t): split(inv["23", t, 10], inv["23", t, 70],
                          inv["23", 40, cfg.p_high_40]["r"] if t == 40 else None) for t in (40, 55)}
    S |= {("20", t): split(low[t] if cfg.second_ref == 20 else inv["23", t, 10], inv["23", t, 70]) for t in (40, 55)}
    out["split"] = S
    if cfg.i_read == 1.0:                                 # the split is made at 1 A/cm2
        out["c6_ohmic_share_40"] = S["10", 40]["ohmic"] / (1e3 * step40)
    out["c7_cathode_lead_1MPa_mV"] = S["10", 55]["cathode"] - S["10", 55]["ohmic"]
    out["c7_ohmic_lead_2MPa_mV"] = S["20", 55]["ohmic"] - S["20", 55]["cathode"]
    out["ohmic_lead_2MPa_40_mV"] = S["20", 40]["ohmic"] - S["20", 40]["cathode"]
    for (ref, t), s in S.items():
        out |= {f"split_{ref}_{t}_{k}_mV": q for k, q in s.items()}
    out["open"] = open_i0cat(cfg, data, out)
    if out["open"]:
        out["c7_open_lead_mV"] = out["open"]["cathode_low"] - out["open"]["ohmic_low"]
    out |= {f"i_equal_{t}": equal_current(cfg, data, t) for t in (40, 55)}
    return out


def equal_current(cfg, data, t):
    """Current (A/cm2) at which the step from 1 to 7 MPa between the drawn curves equals the Nernst term."""
    a, b = drawn(data, "23", t, 10), drawn(data, "23", t, 70)
    q = find_roots(lambda i: np.interp(i, *b) - np.interp(i, *a) - nernst(cfg, t + 273.15, 7.0), 0.03, 1.2)["roots"]
    assert len(q) == 1, "one crossing expected"
    return q[0]


def penalty_scan(cfg, data, B, currents=(0.1, 0.25, 0.5, 0.75, 1.0, 1.2)):
    """Drawn step from 1 to 7 MPa and its cathode and ohmic parts (mV) at several currents, Fig. 23."""
    rows = []
    for t in (40, 55):
        a, b = B["inv"]["23", t, 10], B["inv"]["23", t, 70]
        for i in currents:
            step = np.interp(i, *drawn(data, "23", t, 70)) - np.interp(i, *drawn(data, "23", t, 10))
            cat = eta_act(b["T"], i, b["i0cat"], cfg.a_cat) - eta_act(a["T"], i, a["i0cat"], cfg.a_cat)
            rows.append((t, i, 1e3 * float(step), 1e3 * float(cat), 1e3 * (b["r"] - a["r"]) * i))
    return rows


def open_i0cat(cfg, data, B):
    """Range of i0cat on the 55 C, 1 MPa curve of Fig. 23: smallest value that redraws it within ``open_tol``, K1 held."""
    a, b = B["inv"]["23", 55, 10], B["inv"]["23", 55, 70]
    x, y = drawn(data, "23", 55, 10)
    m = x > 0.004
    c = Config(i0an=float(np.exp(-a["mln_i0an"])))
    f = refit(c, x[m], y[m], a["T"], K1=a["K1"], cathode=None)
    q = find_roots(lambda s: f["at"](s)[2] - cfg.open_tol, np.log(0.05), np.log(400.0), n_scan=200)["roots"]
    if len(q) != 1:            # a defective Eq. 65 never comes that close to the drawn curve
        return None
    lo = float(np.exp(q[0]))
    c_b = 1e3 * float(eta_act(b["T"], 1.0, b["i0cat"], cfg.a_cat))
    return dict(i0cat_low=lo, cathode_low=c_b - 1e3 * float(eta_act(a["T"], 1.0, lo, cfg.a_cat)), cathode_high=c_b,
                ohmic_low=1e3 * (b["r"] - f["at"](q[0])[0][0]), ohmic_high=1e3 * (b["r"] - f["r"]), rms_none=1e3 * f["rms"])


def no_cathode_on_drawn(cfg, data, B):
    """Misfit (mV) of the drawn fits of Figs. 19, 22 and 23 when redrawn without a cathode term, i above 0.05 A/cm2."""
    sets = [(k, *drawn(data, *k)) for k in CURVES]
    sets += [((f, t, p), *grid22(data, f, t, p)) for f, ps in (("22a", (10, 20)), ("22b", (60, 70))) for t in (40, 55) for p in ps]
    return {k: refit(cfg, x[x > 0.05], y[x > 0.05], k[1] + 273.15, cathode=None) for k, x, y in sets}


def label_swap(cfg, data):
    """Fig. 22, lower panel, 40 C: thickness (um) from each curve with the D_H+ of 6 and of 7 MPa."""
    out = {}
    fac = F**2 * cfg.C_H / R * 1e-13 * 1e6
    for p in (60, 70):
        v = invert_curve(cfg, *grid22(data, "22b", 40, p), 313.15)
        out[p] = {q: v["r"] * fitted(data, "D_H", 40, q) / 313.15 * fac for q in (60, 70)}
    return out


def study_refits(cfg, data):
    """R4: refits of the measured points of Fig. 19 with and without a cathode loss."""
    out = {"fits": {}}
    for t, T in TK.items():
        x, y, bar = measured(cfg, data, t, top=cfg.i_max_fit if t == "B" else np.inf)
        K1 = v0(data, "19", {"A": 55, "B": 40}[t], P_BAR[t])
        hold = K1 if cfg.hold_K1 else None
        lo = x < cfg.i_low
        def rms(e):                                              # noqa: E306
            return 1e3 * float(np.sqrt(np.mean(e**2)))
        cat, noc = refit(cfg, x, y, T, K1=K1), refit(cfg, x, y, T, K1=hold, cathode=None)
        free = refit(cfg, x, y, T, K1=hold)
        an, sl = refit_anode(x, y, T, K1, cfg.a_an_anode_route), refit_slope(cfg, x, y, T, K1)
        wins, gaps, held = 0, [], {"cat": [], "noc": []}
        for j in range(len(x)):
            s = np.arange(len(x)) != j
            a, b = refit(cfg, x[s], y[s], T, K1=K1), refit(cfg, x[s], y[s], T, K1=hold, cathode=None)
            wins += b["rms"] < a["rms"]
            gaps.append(1 - b["rms"] / a["rms"])
            for n, f in (("cat", a), ("noc", b)):
                held[n].append(float(predict(cfg, f, x[j], T)) - y[j])
        floor = refit(cfg, x, y, T, K1=hold)
        ref = min(floor["rms"], noc["rms"])
        rt = find_roots(lambda q: floor["at"](q)[2] - 1.1 * ref, -8.0, cfg.ln_i0cat_max, n_scan=200)["roots"]
        out["fits"][t] = dict(x=x, y=y, bar=bar, K1=K1, cat=cat, noc=noc, free=free, an=an, sl=sl, lo=lo)
        out |= {f"rms_cat_{t}_mV": 1e3 * cat["rms"], f"rms_noc_{t}_mV": 1e3 * noc["rms"],
                f"c8_ratio_{t}": noc["rms"] / cat["rms"], f"c8_wins_{t}": int(wins), f"c8_wins_margin_{t}": min(np.abs(gaps)),
                f"held_cat_{t}_mV": rms(np.array(held["cat"])), f"held_noc_{t}_mV": rms(np.array(held["noc"])),
                f"low_cat_{t}_mV": rms(cat["e"][lo]), f"low_noc_{t}_mV": rms(noc["e"][lo]), f"n_{t}": len(x), f"n_low_{t}": int(lo.sum()),
                f"rms_free_{t}_mV": 1e3 * free["rms"], f"anode_gap_{t}": abs(an["rms"] / noc["rms"] - 1),
                f"ln_i0an_{t}": an["ln_i0an"], f"i0cat_low_{t}": float(np.exp(rt[0])) if rt else np.nan,
                f"free_drop_{t}_mV": 1e3 * (free["rms"] - noc["rms"])}
        out[f"c8_held_ratio_{t}"] = out[f"held_noc_{t}_mV"] / out[f"held_cat_{t}_mV"]
        # without a cathode loss the misfit is lowest: scan of 1/i0cat with the resistance (and K1) free
        out[f"scan_min_{t}_mV"] = 1e3 * min(floor["at"](-np.log(g))[2] - noc["rms"] for g in np.geomspace(0.05, 200, 60))
    out["c11_i0cat_low"] = min(out["i0cat_low_A"], out["i0cat_low_B"])
    out["c11_scan_min_mV"] = min(out["scan_min_A_mV"], out["scan_min_B_mV"])
    out["c8_anode_gap"] = max(out["anode_gap_A"], out["anode_gap_B"])
    # K1 of test A carried to test B: 15 K colder, seven times the hydrogen pressure
    A, B = out["fits"]["A"], out["fits"]["B"]
    KB = A["noc"]["K1"] + cfg.dEdT * 15 + cfg.nernst_sign * nernst(cfg, TK["B"], 7.0)
    q = refit(cfg, B["x"], B["y"], TK["B"], K1=KB, cathode=None)
    out |= {"K1_carried": KB, "r_carried": q["r"], "c10_rms_mV": 1e3 * q["rms"]}
    return out


def study_sets(cfg, data):
    """R4: test B refitted on four sets of points, with and without its lowest and its two highest currents."""
    lo, zero, top, T = cfg.i_cut, cfg.i_zero, cfg.i_max_drop, TK["B"]
    K1 = v0(data, "19", 40, P_BAR["B"])
    out = {"sets": {}}
    for name, a, b in (("base", lo, np.inf), ("zero", zero, np.inf), ("nolast", lo, top), ("both", zero, top)):
        x, y, _ = measured(cfg, data, "B", a, b)
        cat, noc = refit(cfg, x, y, T, K1=K1), refit(cfg, x, y, T, cathode=None)
        free = refit(cfg, x, y, T)
        best = min(free["rms"], noc["rms"])
        rt = find_roots(lambda q: free["at"](q)[2] - 1.1 * best, -8.0, cfg.ln_i0cat_max, n_scan=200)["roots"]  # noqa: B023
        out["sets"][name] = dict(n=len(x), free=free)
        out |= {f"set_{name}_cat_mV": 1e3 * cat["rms"], f"set_{name}_noc_mV": 1e3 * noc["rms"],
                f"set_{name}_free_mV": 1e3 * free["rms"], f"set_{name}_ratio": noc["rms"] / cat["rms"],
                f"set_{name}_gain_mV": 1e3 * (noc["rms"] - free["rms"]), f"set_{name}_i0cat": free["i0cat"],
                f"set_{name}_i0cat_low": float(np.exp(rt[0])) if rt else np.nan,
                f"set_{name}_i0cat_high": float(np.exp(rt[1] if len(rt) > 1 else cfg.ln_i0cat_max))}
    return out


CUTS = (0.03, 0.08, 0.13, 0.18, 0.23, 0.28, 0.35)      # A/cm2, each drops one more point


def study_cuts(cfg, data):
    """R4: the comparison repeated with every measured point and with 0 to 6 of the lowest ones left out, and with weights from the bars."""
    out = {"cuts": {}}
    for t, T in TK.items():
        K1 = v0(data, "19", {"A": 55, "B": 40}[t], P_BAR[t])
        rows = []
        for cut in (-1.0,) + CUTS:
            x, y, _ = measured(cfg, data, t, cut)
            a = refit(cfg, x, y, T, K1=K1)["rms"]
            b = refit(cfg, x, y, T, K1=K1 if cfg.hold_K1 else None, cathode=None)["rms"]
            rows.append((cut, len(x), 1e3 * a, 1e3 * b, b / a))
        out["cuts"][t] = rows
        out[f"c8_ratio_all_{t}"] = rows[0][-1]
        out[f"c8_ratio_cut_max_{t}"] = max(q[-1] for q in rows[1:])
    # test B, every point, weights from the drawn bars (the bar of the lowest point is the one the axis cuts)
    x, y, bar = measured(cfg, data, "B", -1.0)
    bar = bar * np.where(x <= cfg.i_cut, cfg.low_bar_factor, 1.0)
    w = 1 / np.hypot(bar, cfg.bar_floor)
    K1 = v0(data, "19", 40, P_BAR["B"])
    a = refit(cfg, x, y, TK["B"], K1=K1, w=w)["rms"]
    b = refit(cfg, x, y, TK["B"], K1=K1 if cfg.hold_K1 else None, cathode=None, w=w)["rms"]
    out |= {"c8_bar_cat_B_mV": 1e3 * a, "c8_bar_noc_B_mV": 1e3 * b, "c8_ratio_bar_B": b / a, "bar_low_B_mV": 1e3 * float(bar[0])}
    return out


def three_constants(cfg, data, test, cut=None):
    """Misfit (mV) with three free constants: K1, r, i0cat; and K1 held, no cathode loss, i0an, a_an, r free."""
    x, y, _ = measured(cfg, data, test, cut)
    T, K1 = TK[test], v0(data, "19", {"A": 55, "B": 40}[test], P_BAR[test])

    def f(q):
        return 1e3 * (K1 + R * T / (q[2] * F) * np.arcsinh(x / 2 * np.exp(-q[1])) + q[0] * x - y)
    s = least_squares(f, [0.6, -23.0, 2.0], x_scale=[0.1, 1.0, 0.1])
    return 1e3 * refit(cfg, x, y, T)["rms"], float(np.sqrt(np.mean(s.fun**2))), s.x[2]


def ratio_over_K1(cfg, data, test, K1):
    """Misfit ratio, no cathode loss (K1 free) over the paper's form (K1 given), and the latter in mV."""
    x, y, _ = measured(cfg, data, test)
    a = refit(cfg, x, y, TK[test], K1=K1)["rms"]
    return refit(cfg, x, y, TK[test], cathode=None)["rms"] / a, 1e3 * a


def refit_readings(cfg, data):
    """Scores of both forms with other choices: weights from the drawn bars, all points, one Tafel slope."""
    rows = []
    for t, T in TK.items():
        K1 = v0(data, "19", {"A": 55, "B": 40}[t], P_BAR[t])
        for name, cut, floor in (("all points, equal weight", -1.0, None), ("weights 1/hypot(bar, 1 mV)", None, 1e-3),
                                 ("weights 1/hypot(bar, 5 mV)", None, 5e-3)):
            x, y, bar = measured(cfg, data, t, cut)
            w = None if floor is None else 1 / np.hypot(bar, floor)
            a, b = refit(cfg, x, y, T, K1=K1, w=w), refit(cfg, x, y, T, cathode=None, w=w)
            rows.append((t, name, len(x), 1e3 * a["rms"], 1e3 * b["rms"]))
    return rows


def smooth_misfit(cfg, data, test):
    """Misfit (mV) of a constant, a logarithm, a linear and a quadratic term in the current, all four free."""
    x, y, _ = measured(cfg, data, test)
    return 1e3 * _lsq([np.ones_like(x), np.log(x), x, x**2], y)[2]


# codehealth: allow params -- one temperature and the two pressures compared
def split_fitted(cfg, data, T_C, p_low, p_high=70):
    """Ohmic and cathode part (mV, 1 A/cm2) of a pressure step from the constants of Figs. 20 and 21."""
    T = T_C + 273.15
    r = [cfg.dm / sigma_ion(cfg, 1e-9 * fitted(data, "D_H", T_C, p), T) * 1e4 for p in (p_low, p_high)]
    c = [float(eta_act(T, 1.0, fitted(data, "i0cat", T_C, p), cfg.a_cat)) for p in (p_low, p_high)]
    return 1e3 * (r[1] - r[0]), 1e3 * (c[1] - c[0])


def tafel_scan(cfg, data, test, slopes=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)):
    """Misfit (mV) with one Tafel term RT/(a F), K1 and the resistance free, against a."""
    x, y, _ = measured(cfg, data, test)
    return {a: 1e3 * _lsq([x, np.ones_like(x)], y - R * TK[test] / (a * F) * np.log(x))[2] for a in slopes}


def study_conductivity(cfg, data):
    """R5: the fitted D_H+ as a membrane property, and the pressure term dropped from Eq. 60."""
    d = data["par"]
    d = d[d.quantity == "D_H"]
    D = d.upper_panel.to_numpy(float) * 1e-9 if cfg.D_all is None else np.full(len(d), cfg.D_all)
    lam = np.array([lambda_equivalent(cfg, q, t + 273.15) for q, t in zip(D, d.T_C)])
    out = {"lam": lam, "lam_T": d.T_C.to_numpy(float), "lam_p": d.p_cat_bar.to_numpy(float), "n_D": len(D),
           "c12_lambda_max": lam.max(), "c12_lambda_min": lam.min()}
    printed = dict(cfg.printed_step)
    for t in (40, 55):
        T = t + 273.15
        lo = fitted(data, "D_H", t, 10)
        lo = fitted(data, "D_H", t, 20) if np.isnan(lo) else lo        # no 1 MPa point at 55 C in Fig. 20
        g = [dropped_term(cfg, dP, sigma_ion(cfg, q * 1e-9, T), K=cfg.K_drop)
             for dP, q in ((cfg.dP_low, lo), (cfg.dP_high, fitted(data, "D_H", t, 70)))]
        out |= {f"drop_low_{t}_mV": 1e3 * g[0], f"drop_high_{t}_mV": 1e3 * g[1], f"c13_growth_{t}_mV": 1e3 * (g[1] - g[0]),
                f"c13_excess_{t}_mV": 1e3 * (g[1] - g[0] - printed[t])}
    m = data["model"]
    m = m[(m.figure == 12) & (m.i_A_cm2 <= 1.8)]
    s = {c: np.polyfit(q.i_A_cm2, q.V, 1) for c, q in m.groupby("curve")}
    s12 = sigma_ion(cfg, 4.5e-9, 343.15, 1200.0)
    out |= {"fig12_slope_read": s["simplified"][0], "fig12_ratio_read": s["simplified"][0] / s["complete"][0],
            "fig12_intercept_mV": 1e3 * s["complete"][1], "fig12_slope": cfg.dm / s12 * 1e4,
            "fig12_ratio": 1 + F**2 * cfg.K_e * 1200.0**2 / (s12 * cfg.mu),
            "fig12_ratio_Kdarcy": 1 + F**2 * cfg.K_darcy * 1200.0**2 / (s12 * cfg.mu),
            "fig12_dP_MPa": s["complete"][1] / dropped_term(cfg, 1.0, s12, C=1200.0) / 1e6}
    return out


def study_water(cfg, data):
    """R6: flat state, current of zero net flux."""
    i_max = float(measured(cfg, data, "B")[0].max())
    out = {"i_c": current_zero_flux(cfg, cfg.dP_ic), "i_c_1MPa": current_zero_flux(cfg, cfg.dP_low), "i_max_B": i_max}
    out |= {"c15_ratio": out["i_c"] / i_max, "K_flip": cfg.K_darcy * i_max / out["i_c"], "nd_flip": cfg.nd * out["i_c"] / i_max}
    w = []
    for pair in PAIRS:
        x = Membrane(cfg, 50, pair).solve(*cfg.flat_pe)
        w.append(float(np.max(np.abs(x - 1))))
    out["c14_flat"] = max(w)
    # the same balance with liquid at the cathode face, at the states where a face without liquid starves
    wet = replace(cfg, cathode=cfg.wet_run)
    flat = resistance(cfg, 1.0, 0.0, (1, 1), 313.15)
    dev = []
    for pair, pe in STARVED.items():
        m = Membrane(wet, 50, pair)
        dev.append(abs(m.resistance(m.solve(*pe), 313.15) / flat - 1))
    out["c14_wet"] = max(dev)
    out["starved_over_flat"] = {pair: resistance(cfg, *pe, pair, 313.15) / flat for pair, pe in STARVED.items()}
    out["starved_11"] = out["starved_over_flat"][1, 1]
    return out


def study_ladder(cfg, data):
    """R7: grid ladders of the starved resistance and of the dry-out permeability against the closed forms."""
    out, lad, gaps, orders, step = {}, {}, [], [], []
    for pair, (peo, ppe) in STARVED.items():
        def solve(n):
            m = Membrane(cfg, n, pair)                              # noqa: B023
            return m.resistance(m.solve(peo, ppe), cfg.T_fv)        # noqa: B023
        o = observed_orders(solve, cfg.ladder)
        v, ex = np.ravel(o["values"]), resistance(cfg, peo, ppe, pair, 313.15)
        lad[pair] = dict(values=v, orders=np.ravel(o["orders"]), limit=float(np.ravel(o["extrapolated"])[0]), exact=ex,
                         against=np.log2(np.abs(v[:-1] - ex) / np.abs(v[1:] - ex)))
        gaps.append(abs(lad[pair]["limit"] / ex - 1))
        orders.append(lad[pair]["orders"][-1])
        step.append(abs(v[-1] - v[-2]) / cfg.tol)
    out |= {"ladder": lad, "c16_order_min": min(orders), "c16_order_max": max(orders),
            "c16_order_dev": max(abs(q - 2) for q in orders), "c16_limit_gap": max(gaps),
            "c16_step_over_tol": min(step)}
    i1 = float(measured(cfg, data, "B")[0].min())                   # lowest measured current above the cut
    peo, unit = peclet_drag(cfg, i1), peclet_darcy(cfg, 1e-20, cfg.dP_high)
    dry, dgap = {}, []
    for pair in PAIRS[:3]:
        v = np.array([Membrane(cfg, n, pair).solve_dry(peclet_drag(cfg, i1, cfg.nd_fv), w_dry(cfg)) / unit
                      for n in cfg.ladder])
        lim = v[-1] + (v[-1] - v[-2]) / 3                           # second-order extrapolation (pair (0,0) is exact)
        ex = ppe_dry(cfg, peo, pair) / unit
        d = np.abs(np.diff(v))
        dry[pair] = dict(values=v, limit=lim, exact=ex, orders=np.log2(d[:-1] / d[1:]) if d.min() > 1e-9 else None)
        dgap.append(abs(lim / ex - 1))
    out |= {"dry": dry, "c17_gap": max(dgap)}
    return out


def study_permeability(cfg, data):
    """R6: permeabilities at which a starved membrane alone takes the whole measured overvoltage of test B."""
    t = permeability_table(cfg, data)
    return {"perm": t, "perm_ratio_min": min(q["ratio"] for q in t.values()), "perm_ratio_max": max(q["ratio"] for q in t.values())}


STUDIES = dict(penalty=study_penalty, curves=study_curves, refits=study_refits, sets=study_sets, cuts=study_cuts, conductivity=study_conductivity,
               water=study_water, ladder=study_ladder, permeability=study_permeability)


def run(cfg=C0, only=None, data=None):
    """Results of the named studies (all by default) for one configuration."""
    out = {}
    for n in STUDIES if only is None else only:
        out |= STUDIES[n](cfg, data)
    return out


# ------------------------------------------------------------------------------- permeability and checks
# codehealth: allow params -- the state of one measured point and the law pair
def largest_permeability(cfg, i, V, K1, pair, nd=None, lam0=None):
    """Permeability (1e-20 m2) at which the starved membrane loss alone takes the whole V - K1 at current i."""
    lim, peo = (V - K1) / i, peclet_drag(cfg, i, nd)
    lam = cfg.lam0 if lam0 is None else lam0

    def g(ppe):
        return 1 / min(resistance(cfg, peo, ppe, pair, 313.15, lam), 1e9) - 1 / lim
    q = find_roots(g, peo + 1e-9, peo * cfg.s1 * lam / cfg.s2 + 10, n_scan=200)["roots"]
    return (q[0] if q else peo) / peclet_darcy(cfg, 1e-20, cfg.dP_high)


def permeability_table(cfg, data):
    """Per law pair: smallest limit over test B, the printed value over it, and points it excludes."""
    x, y, _ = measured(cfg, data, "B")
    K1 = v0(data, "19", 40, 70)
    ppe = peclet_darcy(cfg, cfg.K_darcy, cfg.dP_high)
    out = {}
    for pair in PAIRS:
        k = [largest_permeability(cfg, i, v, K1, pair) for i, v in zip(x, y)]
        n = sum(i * min(resistance(cfg, peclet_drag(cfg, i), ppe, pair, 313.15), 1e9) > v - K1 for i, v in zip(x, y))
        assert int(np.argmin(k)) == 0, "the lowest current sets the limit"
        out[pair] = dict(K=min(k), ratio=cfg.K_darcy * 1e20 / min(k), excluded=int(n))
    return out


def jacobian_errors(cfg):
    """Largest relative Jacobian error in the flat, starved and bordered regimes, away from the solution."""
    out = {}
    m = Membrane(cfg, 12, (1, 1))
    bump = 1 + 0.05 * np.sin(5 * m.x_c)
    for name, x, args in (("flat", np.r_[bump, 0.999], (3.0, 1.0)), ("starved", np.r_[bump * 0.8, 0.7], (1.0, 1.7)),
                          ("bordered", np.r_[bump * 0.8, 0.7, 2.0], (1.0, None, 0.5))):
        r = check_jacobian(lambda y: m.residual(y, *args), x)       # noqa: B023
        assert r["ok"], (name, r)
        out[name] = r["max_rel_error"]
    return out


def check_rows(cfg, B):
    """The page's value for every row of data/check_values.csv."""
    c, T = {}, 313.15
    for t in (40, 55):
        c |= {f"nernst_1_to_7MPa_{t}C_V": B[f"nernst_{t}_mV"] / 1e3, f"penalty_over_nernst_{t}C": B[f"c1_ratio_{t}"],
              f"penalty_over_nernst_{t}C_lo": B[f"c1_ratio_low_{t}"], f"penalty_over_nernst_{t}C_hi": B[f"ratio_high_{t}"],
              f"breakeven_isothermal_efficiency_{t}C": B[f"share_{t}"], f"penalty_work_{t}C_kJ_mol": B[f"work_{t}"],
              f"nernst_bound_yH2_{t}C_V": nernst(cfg, t + 273.15, 7.0 * 15)}
        for lam in (14, 22):
            c[f"Rm_flat_eq63_{t}C_lam{lam}_ohm_cm2"] = resistance(cfg, 1.0, 0.0, (1, 1), t + 273.15, lam)
    D = 1.1322e-9
    s = sigma_ion(cfg, D, T)
    s12 = sigma_ion(cfg, 4.5e-9, 343.15, 1200.0)
    i1 = B["fits"]["B"]["x"][0]
    unit = peclet_darcy(cfg, 1e-20, cfg.dP_high)
    c |= {"REF_sigma_eq62_S_cm": s / 100, "REF_eta_act_an_V": eta_act(T, 1.0, cfg.i0an, cfg.a_an),
          "REF_eta_act_cat_V": eta_act(T, 1.0, 0.0604, cfg.a_cat), "REF_Rm_eq61_ohm_cm2": cfg.dm / s * 1e4,
          "REF_lambda_equiv_eq63": lambda_equivalent(cfg, D, T), "REF_eq60_dropped_term_V": dropped_term(cfg, cfg.dP_high, s),
          "eq60_dropped_term_40C_10bar_V": dropped_term(cfg, cfg.dP_low, sigma_ion(cfg, 1.3779e-9, T)),
          "fig12_slope_eq61_ohm_cm2": B["fig12_slope"], "fig12_slope_ratio_eq61_eq60": B["fig12_ratio"],
          "fig12_dP_from_8.3mV_MPa": 0.0083 / dropped_term(cfg, 1.0, s12, C=1200.0) / 1e6,
          "REF_shift_carmo_table6_pair_V": B["c5_shift_mV"] / 1e3, "flux_diffusion_scale_mol_m2_s": diffusion_scale(cfg),
          "REF_flux_drag_mol_m2_s": peclet_drag(cfg, 1.0) * diffusion_scale(cfg),
          "REF_flux_darcy_printed_K_mol_m2_s": darcy_flux(cfg, cfg.K_darcy, cfg.dP_high)}
    for nd in (0.27, 2.5, 7.0):
        c[f"i_c_printed_K_7MPa_nd{nd:g}_A_cm2"] = current_zero_flux(cfg, cfg.dP_high, nd)
    q = np.log(1 / w_dry(cfg))
    c |= {"i_c_printed_K_1MPa_nd7_A_cm2": current_zero_flux(cfg, cfg.dP_low),
          "dP_c_printed_K_1A_cm2_nd7_MPa": 1 / current_zero_flux(cfg, 1e6), "q_dry_proportional": q,
          "i_dry_printed_K_7MPa_nd7_A_cm2": (peclet_darcy(cfg, cfg.K_darcy, cfg.dP_high) - q) / peclet_drag(cfg, 1.0),
          "REF_Rm_max_lowest_current_ohm_cm2": (B["fits"]["B"]["y"][0] - B["fits"]["B"]["K1"]) / i1,
          "Kmax_1e-20_net_water_to_cathode_nd7": peclet_drag(cfg, i1) / unit}
    for (p, m), (peo, ppe) in STARVED.items():
        c[f"Rm_Peo{peo:g}_Ppe{ppe:g}_drag{p}_darcy{m}_ohm_cm2"] = B["ladder"][p, m]["limit"]
    for (p, m), d in B["dry"].items():
        c[f"Kdry_1e-20_lowest_i_drag{p}_darcy{m}"] = d["limit"]
    for (p, m), d in B["perm"].items():
        c |= {f"Kmax_1e-20_drag{p}_darcy{m}": d["K"], f"printed_K_over_Kmax_drag{p}_darcy{m}": d["ratio"],
              f"n_points_excluded_printed_K_drag{p}_darcy{m}": d["excluded"]}
    v1, k1 = B["fits"]["B"]["y"][0], B["fits"]["B"]["K1"]
    for p, m in ((1, 1), (0, 1)):
        for name, cc, kw in (("nd2.5", cfg, dict(nd=2.5)), ("lam14", cfg, dict(lam0=14.0)), ("lam25", cfg, dict(lam0=25.0)),
                             ("Dw_x2", replace(cfg, Dw=2 * cfg.Dw), {}), ("dP6.55", replace(cfg, dP_high=6.55e6), {})):
            c[f"Kmax_1e-20_drag{p}_darcy{m}_{name}"] = largest_permeability(cc, i1, v1, k1, (p, m), **kw)
    for t in "AB":
        f = B["fits"][t]
        c |= {f"fit_{t}_paper_rms_mV": B[f"rms_cat_{t}_mV"], f"fit_{t}_paper_R_ohm_cm2": f["cat"]["r"],
              f"fit_{t}_nocat_rms_mV": B[f"rms_noc_{t}_mV"], f"fit_{t}_nocat_R_ohm_cm2": f["noc"]["r"],
              f"fit_{t}_nocat_K1_V": f["noc"]["K1"], f"fit_{t}_paper_rms_low_i_mV": B[f"low_cat_{t}_mV"],
              f"fit_{t}_nocat_rms_low_i_mV": B[f"low_noc_{t}_mV"], f"fit_{t}_loo_wins_nocat": B[f"c8_wins_{t}"]}
    c |= {"fit_B_paper_i0cat_A_cm2": B["fits"]["B"]["cat"]["i0cat"], "fit_B_predicted_K1_V": B["K1_carried"],
          "fit_B_predicted_K1_only_R_rms_mV": B["c10_rms_mV"], "fit_B_predicted_K1_only_R_ohm_cm2": B["r_carried"]}
    return c

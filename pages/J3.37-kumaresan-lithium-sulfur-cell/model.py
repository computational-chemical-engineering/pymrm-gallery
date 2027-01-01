"""Lithium-sulfur cell of Kumaresan, Mikhaylik and White (2008): closed forms, a 0-D route and the 1-D model.

Equation numbers are those of the paper (J. Electrochem. Soc. 155(8), A576-A582). No plotting and no data
loading here; every defect of the page's break table enters through a field of :class:`Case`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.sparse import csc_array, diags_array

from pymrm import NewtonBreakdown, NumJac, construct_coefficient_matrix, construct_div, construct_grad, newton
from pymrm.checks import find_roots

F = 96485.33212  # C/mol, CODATA
R = 8.314462618  # J/(mol K), CODATA
M_S8 = 256.52  # g/mol, not printed in the paper (CHOSEN)

SPECIES = ("Li+", "S8(l)", "S8^2-", "S6^2-", "S4^2-", "S2^2-", "S^2-", "A-")
SOLIDS = ("S8(s)", "Li2S8", "Li2S4", "Li2S2", "Li2S")

# Table I: rows are reactions 2 to 6 (cathode), columns the species; oxidised species negative
S_IJ = np.array([[0, -0.5, 0.5, 0, 0, 0, 0, 0],
                 [0, 0, -1.5, 2, 0, 0, 0, 0],
                 [0, 0, 0, -1, 1.5, 0, 0, 0],
                 [0, 0, 0, 0, -0.5, 1, 0, 0],
                 [0, 0, 0, 0, 0, -0.5, 1, 0]])
P_ORD = np.maximum(S_IJ, 0.0)  # Eq. 19, anodic orders
Q_ORD = np.maximum(-S_IJ, 0.0)  # Eq. 20, cathodic orders
# Table II
I0_ANODE = 0.394  # A/m2, reaction 1
I0 = np.array([1.972, 0.019, 0.019, 1.97e-4, 1.97e-7])  # A/m2, reactions 2 to 6
U_THETA = np.array([2.39, 2.37, 2.24, 2.04, 2.01])  # V, reactions 2 to 6 (reaction 1: 0 V)
# Table III
Z = np.array([1.0, 0, -2, -2, -2, -2, -2, -1])
D0 = np.array([1e-10, 1e-9, 6e-10, 6e-10, 1e-10, 1e-10, 1e-10, 4e-10])  # m2/s
C_REF = np.array([1001.04, 19.0, 0.178, 0.324, 0.020, 5.229e-7, 8.267e-10, 1000.0])  # mol/m3
# Table IV
L_SEP, L_CAT = 9e-6, 41e-6  # m
EPS0_SEP, EPS0_CAT = 0.37, 0.778
SOL0_SEP = np.array([1e-12, 1e-6, 1e-6, 1e-6, 1e-7])
SOL0_CAT = np.array([0.160, 1e-6, 1e-6, 1e-6, 1e-7])
A0 = 132762.0  # m2/m3
# Table V, the digits as printed
K_RATE = np.array([1.0, 1e-4, 9.98e-5, 9.98e-4, 27.5])
K_SP = np.array([19.0, 38.09, 11.26, 5.1e-3, 3.0e-5])
V_MOL = np.array([1.239e-4, 1.361e-4, 7.415e-5, 4.317e-5, 2.768e-5])  # m3/mol
# moles of species i in one mole of solid k (Eqs. 7 to 11)
GAMMA = np.array([[0, 1, 0, 0, 0, 0, 0, 0],
                  [2, 0, 1, 0, 0, 0, 0, 0],
                  [2, 0, 0, 0, 1, 0, 0, 0],
                  [2, 0, 0, 0, 0, 1, 0, 0],
                  [2, 0, 0, 0, 0, 0, 1, 0]], dtype=float)
S_ATOMS = np.array([0, 8, 8, 6, 4, 2, 1, 0.0])  # sulfur atoms per species
S_ATOMS_SOLID = np.array([8, 8, 4, 2, 1.0])  # sulfur atoms per formula unit of a solid

V_MAX = 1e-2  # m3/mol; a larger molar volume is refused (a value in cm3/mol would pass otherwise)
MOLAR_K = 1e-6  # (L/mol)^2 to (m3/mol)^2
MOLAR_KSP = 1e9  # (mol/L)^3 to (mol/m3)^3


@dataclass(frozen=True)
class Case:
    """One set of inputs of the cell model.

    Parameters
    ----------
    molar_k, molar_ksp : tuple of bool
        For Li2S8, Li2S4, Li2S2 and Li2S: read the digits of Table V in mol/L (True) or in the printed
        unit, mol/m3 (False).
    k_factor, ksp_factor : tuple of float
        Multipliers of the five rate constants and solubility products, S8(s) first.
    v_li2s : float
        Molar volume of Li2S, m3/mol.
    keep_kv : bool
        Divide k(Li2S) by the ratio of ``v_li2s`` to the printed volume, so that k V stays as printed.
    seed : float
        Initial volume fraction of Li2S.
    xi : float
        Exponent of the area law, Eq. 16.
    transport : float
        Exponent m of N_i = -D_io eps^m (...).
    deposit : {"both", "cathode"}
        0-D route only: where the four salts can form.
    gamma_li : float
        Li+ per Li2S in Eq. 26 (2; another value is a defect).
    """

    current: float = 0.394
    temperature: float = 298.15
    molar_k: tuple = (True,) * 4
    molar_ksp: tuple = (True,) * 4
    k_factor: tuple = (1.0,) * 5
    ksp_factor: tuple = (1.0,) * 5
    v_li2s: float = 2.768e-5
    keep_kv: bool = True
    seed: float = 1e-7
    xi: float = 1.5
    transport: float = 1.5
    deposit: str = "both"
    gamma_li: float = 2.0
    k_override: tuple | None = None
    ksp_override: tuple | None = None

    @property
    def f2(self):
        """F/(2RT), 1/V."""
        return F / (2 * R * self.temperature)

    def rate_constants(self):
        """The five k in SI units (s-1; m6 mol-2 s-1)."""
        if self.k_override is not None:
            return np.array(self.k_override, dtype=float)
        k = K_RATE * np.array(self.k_factor)
        k[1:] *= np.where(self.molar_k, MOLAR_K, 1.0)
        if self.keep_kv:
            k[4] *= V_MOL[4] / self.v_li2s
        return k

    def solubility_products(self):
        """The five K in SI units (mol/m3; mol3 m-9)."""
        if self.ksp_override is not None:
            return np.array(self.ksp_override, dtype=float)
        ksp = K_SP * np.array(self.ksp_factor)
        ksp[1:] *= np.where(self.molar_ksp, MOLAR_KSP, 1.0)
        return ksp

    def volumes(self):
        """The five molar volumes, m3/mol."""
        return np.append(V_MOL[:4], self.v_li2s)

    def gamma(self):
        """Stoichiometry of the solids, Eq. 26."""
        g = GAMMA.copy()
        g[4, 0] = self.gamma_li
        return g

    def solids0(self):
        """Initial volume fractions of the solids in separator and cathode."""
        a, b = SOL0_SEP.copy(), SOL0_CAT.copy()
        a[4] = b[4] = self.seed
        return a, b


PRINTED = Case(molar_k=(False,) * 4, molar_ksp=(False,) * 4)


# ---------------------------------------------------------------- closed forms

def reference_potentials(temperature=298.15):
    """Eq. 21: the potentials of reactions 2 to 6 at the reference concentrations, V."""
    return U_THETA - R * temperature / F * (S_IJ @ np.log(C_REF / 1000))


def anode_reference(temperature=298.15):
    """Eq. 21 for the lithium electrode (s = -1 for Li+), V."""
    return R * temperature / F * np.log(C_REF[0] / 1000)


def initial_concentrations():
    """Table III, with Li+ set to exact electroneutrality, mol/m3."""
    c = C_REF.copy()
    c[0] = -(Z[1:] @ c[1:])
    return c


def sulfur_load(current=0.394, eps=SOL0_CAT[0], thickness=L_CAT):
    """Solid sulfur of the cathode: mol/m2, g/m2, the capacity 16 F (Ah/g) and the time it lasts (h)."""
    n = eps / V_MOL[0] * thickness
    return dict(mol=n, g=n * M_S8, capacity=16 * F / 3600 / M_S8, hours=16 * F * n / current / 3600)


def solid_bound(eps_sulfur, v_sulfur, v_product, per_sulfur=8.0, dissolved=0.0):
    """Largest volume fraction of product that the sulfur of an electrode can form.

    Parameters
    ----------
    eps_sulfur : float
        Initial volume fraction of solid sulfur in the electrode.
    v_sulfur, v_product : float
        Molar volumes of the solid sulfur (per S8) and of the product, m3/mol.
    per_sulfur : float
        Moles of product per mole of solid sulfur (8 for Li2S from S8).
    dissolved : float
        Further product from dissolved sulfur, mol per m3 of electrode.
    """
    if not (0 < eps_sulfur < 1 and 0 < v_sulfur <= V_MAX and 0 < v_product <= V_MAX and per_sulfur > 0
            and 0 <= dissolved < np.inf):
        raise ValueError("volume fraction in (0, 1), molar volumes in m3/mol (positive, at most 1e-2), "
                         "dissolved amount not negative")
    return (per_sulfur * eps_sulfur / v_sulfur + dissolved) * v_product


def dissolved_sulfur(ions=True):
    """Sulfur atoms dissolved at t = 0 in separator and cathode, mol per m3 of cathode; ``ions=False``: S8(l) only."""
    atoms = S_ATOMS if ions else S_ATOMS * (np.arange(8) == 1)
    return atoms @ initial_concentrations() * (EPS0_SEP * L_SEP + EPS0_CAT * L_CAT) / L_CAT


def supersaturation(c_cation, c_anion, ksp, nu_cation=2, nu_anion=1, ksp_unit="mol/m3"):
    """Ionic product over solubility product, for concentrations in mol/m3.

    Parameters
    ----------
    c_cation, c_anion : float
        Concentrations, mol/m3.
    ksp : float
        Solubility product in (``ksp_unit``)^(nu_cation + nu_anion).
    ksp_unit : {"mol/m3", "mol/L"}
        Concentration unit in which ``ksp`` is given.
    """
    if not (0 <= c_cation < np.inf and 0 <= c_anion < np.inf and 0 < ksp < np.inf
            and nu_cation >= 1 and nu_anion >= 1):
        raise ValueError("finite numbers only: concentrations not negative, solubility product positive, stoichiometry at least 1")
    if ksp_unit not in ("mol/m3", "mol/L"):
        raise ValueError("ksp_unit is 'mol/m3' or 'mol/L'")
    scale = 1.0 if ksp_unit == "mol/m3" else 1000.0 ** (nu_cation + nu_anion)
    return c_cation**nu_cation * c_anion**nu_anion / (ksp * scale)


# ---------------------------------------------------------------- shared kinetics

def precipitation(case, lnc, sol):
    """Eq. 27 for the five solids, mol/(m3 s); arrays with the species or solids last."""
    return case.rate_constants() * sol * (np.exp(lnc @ GAMMA.T) - case.solubility_products())


def anode_potential(case, c_li):
    """phi2 next to the lithium (phi1 = 0) that carries the current, Eqs. 17 and 18 with alpha = 0.5."""
    q = case.current / I0_ANODE
    eta = np.log((q + np.sqrt(q * q + 4 * c_li / C_REF[0])) / 2) / case.f2
    return -eta - anode_reference(case.temperature)


def interior_minimum(fun, lo, hi, n=400):
    """The one interior minimum of ``fun`` on (lo, hi): a scan, one sign change of the slope, a bounded search.

    Raises
    ------
    ValueError
        When the interval is empty or the scan does not show exactly one change from falling to rising.
    """
    from scipy.optimize import minimize_scalar
    if not lo < hi:
        raise ValueError("the discharge ends before the interval")
    x = np.linspace(lo, hi, n)
    y = np.array([fun(v) for v in x])
    s = np.sign(np.diff(y))
    turn = np.flatnonzero((s[:-1] < 0) & (s[1:] >= 0))
    if len(turn) != 1:
        raise ValueError(f"{len(turn)} minima on ({lo}, {hi})")
    i = turn[0]
    r = minimize_scalar(fun, bounds=(x[i], x[i + 2]), method="bounded", options=dict(xatol=1e-7))
    return float(r.x), float(r.fun)


# ---------------------------------------------------------------- 0-D route (scipy)

class Cell0D:
    """Well-mixed liquid over separator and cathode; scipy BDF in logarithms.

    The unknowns are ln C (8) and ln eps_k in separator and cathode (5 + 5). With all transfer coefficients
    0.5 the charge balance over the five cathode reactions is a quadratic in exp(F E/2RT).

    Parameters
    ----------
    case : Case
    v_cut : float
        Cut-off voltage, V (CHOSEN; the curve is vertical there).
    """

    def __init__(self, case, v_cut=1.8, rtol=1e-7):
        self.case, self.v_cut, self.rtol = case, v_cut, rtol
        self.sep0, self.cat0 = case.solids0()
        self.u = reference_potentials(case.temperature)
        self.g_load = sulfur_load()["g"]
        self.k, self.ksp, self.v = case.rate_constants(), case.solubility_products(), case.volumes()
        self.k_sep = self.k.copy()
        if case.deposit == "cathode":
            self.k_sep[1:] = 0.0
        self.gam = case.gamma()

    def _split(self, y):
        """ln C, solids and porosities from states (18, m); returns arrays with m first."""
        y = np.clip(y.T, -400.0, 25.0)
        lnc, es, ec = y[:, :8], np.exp(np.minimum(y[:, 8:13], 1.0)), np.exp(np.minimum(y[:, 13:], 1.0))
        return (lnc, es, ec, EPS0_SEP - (es - self.sep0).sum(1), EPS0_CAT - (ec - self.cat0).sum(1))

    def electrode(self, lnc, eps_c):
        """phi1 - phi2 (V), the five current densities (A/m2) and the area (m2/m3)."""
        c, f2 = self.case, self.case.f2
        a = A0 * (np.maximum(eps_c, 1e-6) / EPS0_CAT) ** c.xi
        lr = lnc - np.log(C_REF)
        la = np.log(I0) + lr @ P_ORD.T - f2 * self.u
        lb = np.log(I0) + lr @ Q_ORD.T + f2 * self.u
        ma, mb = la.max(1, keepdims=True), lb.max(1, keepdims=True)
        # A x - B / x = -i, with x = exp(f2 E), solved in scaled form x = exp((mb - ma)/2) w
        half = np.exp(np.clip((ma + mb) / 2, -300, 300))[:, 0]
        ea, eb = np.exp(la - ma).sum(1), np.exp(lb - mb).sum(1)
        i = c.current / (a * L_CAT) / half
        w = 2 * eb / (i + np.sqrt(i * i + 4 * ea * eb))
        lx = (mb - ma)[:, 0] / 2 + np.log(w)
        ij = np.exp(np.clip(la + lx[:, None], -700, 300)) - np.exp(np.clip(lb - lx[:, None], -700, 300))
        return lx / f2, ij, a

    def rhs(self, t, y):
        """Time derivatives of the 18 unknowns; ``y`` is (18,) or (18, m)."""
        one = y.ndim == 1
        lnc, es, ec, ps, pc = self._split(y.reshape(18, -1))
        _, ij, a = self.electrode(lnc, pc)
        drive = np.exp(np.minimum(lnc @ GAMMA.T, 200.0)) - self.ksp
        rs, rc = self.k_sep * es * drive, self.k * ec * drive
        dn = L_CAT * (-(a / F)[:, None] * (ij @ S_IJ) - rc @ self.gam) - L_SEP * (rs @ self.gam)
        dn[:, 0] += self.case.current / F
        vol = L_SEP * ps + L_CAT * pc
        dvol = -(L_SEP * rs + L_CAT * rc) @ self.v
        dlnc = (dn * np.exp(-lnc) - dvol[:, None]) / vol[:, None]
        out = np.concatenate([dlnc, self.v * self.k_sep * drive, self.v * self.k * drive], 1).T
        return out[:, 0] if one else out

    def jac(self, t, y):
        """Central differences with a fixed step of 1e-5 in the logarithms."""
        h = 1e-5
        e = h * np.eye(18)
        f = self.rhs(t, np.concatenate([y[:, None] + e, y[:, None] - e], 1))
        return (f[:, :18] - f[:, 18:]) / (2 * h)

    def voltage(self, y):
        """Cell voltage (V) of states (18,) or (18, m)."""
        lnc, _, _, _, pc = self._split(y.reshape(18, -1))
        v = self.electrode(lnc, pc)[0] + anode_potential(self.case, np.exp(lnc[:, 0]))
        return v[0] if y.ndim == 1 else v

    def solve(self):
        """Discharge to the cut-off voltage."""
        y0 = np.concatenate([np.log(initial_concentrations()), np.log(self.sep0), np.log(self.cat0)])

        def cut(t, y):
            return self.voltage(y) - self.v_cut
        cut.terminal = True
        t_max = 1.2 * sulfur_load(self.case.current)["hours"] * 3600
        with np.errstate(over="ignore"):  # trial states that the integrator rejects
            s = solve_ivp(self.rhs, (0, t_max), y0, method="BDF", jac=self.jac, rtol=self.rtol, atol=1e-9,
                          first_step=1e-6, events=cut, dense_output=True)
        if s.status != 1:
            raise RuntimeError(f"0-D run did not reach the cut-off voltage: {s.message}")
        self.sol, self.t_end = s.sol, s.t[-1]
        self.q_end = self.capacity(self.t_end)
        return self

    def capacity(self, t):
        """Discharge capacity, Ah per g of solid sulfur."""
        return self.case.current * t / 3600 / self.g_load

    def time(self, q):
        """Time (s) at the capacity ``q`` (Ah/g)."""
        return q * 3600 * self.g_load / self.case.current

    def state(self, q=None, hours=None):
        """Dictionary of the state at a capacity (Ah/g) or a time (h); the end when both are None."""
        t = self.t_end if q is None and hours is None else (self.time(q) if hours is None else hours * 3600)
        y = self.sol(t)
        lnc, es, ec, ps, pc = self._split(y[:, None])
        c = np.exp(lnc[0])
        return dict(V=self.voltage(y), c=c, sep=es[0], cat=ec[0], eps_sep=ps[0], eps_cat=pc[0],
                    c_li_sep=c[0], U1=R * self.case.temperature / F * np.log(c[0] / 1000))

    def point_a(self):
        """Capacity at which [Li+]^2 [S2-] reaches K(Li2S); None when the start is above it or it is not reached."""
        def f(q):
            y = self.sol(self.time(q))
            return 2 * y[0] + y[6] - np.log(self.ksp[4])
        if f(0.0) > 0:
            return None
        r = find_roots(f, 1e-3, min(0.45, 0.99 * self.q_end), n_scan=60)["roots"]
        return r[0] if r else None  # the first crossing: precipitation starts there

    def point_b(self, lo=0.25, hi=0.55):
        """Capacity of the largest supersaturation [Li+]^2 [S2-] / K(Li2S), and its value."""
        def f(q):
            y = self.sol(self.time(q))
            return np.log(self.ksp[4]) - 2 * y[0] - y[6]
        q, v = interior_minimum(f, lo, min(hi, 0.99 * self.q_end))
        return q, float(np.exp(-v))

    def dip(self, lo=0.25, hi=0.55):
        """Capacity and voltage of the voltage dip, the minimum between the two plateaus."""
        return interior_minimum(lambda q: self.voltage(self.sol(self.time(q))), lo, min(hi, 0.99 * self.q_end))

    def curve(self, n=600):
        """Capacity and voltage for plotting."""
        t = np.linspace(0, self.t_end, n)
        return self.capacity(t), self.voltage(self.sol(t))


# ---------------------------------------------------------------- 1-D model (pymrm)

N_FIELDS = 15
TRACE = 1e-100  # volume fraction at which the dissolution of a solid stops
SP, SO, PH2, PH1 = slice(0, 8), slice(8, 13), 13, 14


def soft_floor(e, delta=1e-3):
    """Smooth positive floor of the porosity: (e + sqrt(e^2 + 4 delta^2))/2 and its derivative."""
    r = np.sqrt(e * e + 4 * delta**2)
    return (e + r) / 2, (1 + e / r) / 2


class Cell1D:
    """The one-dimensional cell: 15 fields per cell in one Newton system per time step.

    Fields: ln C of the eight species, ln eps_k of the five solids, the liquid potential phi2 and the solid
    potential phi1 (V). Finite volumes in x (Cartesian, nu = 0), variable-step BDF2.

    Parameters
    ----------
    case : Case
    n_sep, n_cat : int
        Cells in separator and cathode, graded towards their interface by the factor ``grade``.
    tol : float
        Tolerance of the step control: a third of the difference between predictor and solution, weighted
        by 0.1 on the logarithms and 4 per V on phi2.
    order : {2, 1}
        BDF2, or backward Euler at the same step control (a defect).
    sigma : float
        Conductivity of the solid, S/m (CHOSEN).
    floor : float
        Parameter delta of :func:`soft_floor`.
    """

    def __init__(self, case, n_sep=8, n_cat=12, grade=1.25, tol=2e-3, order=2, sigma=1.0, floor=1e-3,
                 v_cut=1.9):
        self.case, self.tol, self.order, self.v_cut, self.floor = case, tol, order, v_cut, floor
        self.n_sep, self.n = n_sep, n_sep + n_cat
        w_s, w_c = grade ** np.arange(n_sep)[::-1], grade ** np.arange(n_cat)
        h = np.concatenate([w_s / w_s.sum() * L_SEP, w_c / w_c.sum() * L_CAT])
        self.x_f = np.concatenate([[0], np.cumsum(h)])
        self.x_c, self.h = 0.5 * (self.x_f[1:] + self.x_f[:-1]), h
        self.cat = np.arange(self.n) >= n_sep
        self.shape = (self.n, N_FIELDS)
        self.k, self.ksp, self.v, self.gam = (case.rate_constants(), case.solubility_products(),
                                              case.volumes(), case.gamma())
        self.u = reference_potentials(case.temperature)
        self.f_rt = F / (R * case.temperature)
        s, c = case.solids0()
        self.sol0 = np.where(self.cat[:, None], c, s)
        self.eps0 = np.where(self.cat, EPS0_CAT, EPS0_SEP)
        self.sigma_f = np.zeros(self.n + 1)
        self.sigma_f[n_sep + 1:-1] = sigma  # faces inside the cathode
        self._build_operators()

    def _build_operators(self):
        """Constant operators, assembled once."""
        n, nf = self.n, N_FIELDS
        # zero gradient at both ends: dc/dn = 0. The two currents that cross the ends enter as given
        # face fluxes: N_Li = I/F and i_e = I at x = 0 (Eqs. 37, 39), i_s = I at x = L (Eq. 31).
        wall = {"a": 1, "b": 0, "d": 0}
        self.grad, _ = construct_grad(self.shape, self.x_f, self.x_c, (wall, wall))
        self.div = construct_div(self.shape, self.x_f, nu=0)  # Cartesian
        self.flux_in = np.zeros((n + 1, nf))
        self.flux_in[0, 0], self.flux_in[0, PH2] = self.case.current / F, self.case.current
        self.flux_in[-1, PH1] = self.case.current
        # face values of cell quantities, interior faces only: arithmetic mean, and the half-cell weights
        # that make the mean of 1/D the series resistance of two half cells (harmonic mean of D)
        w = self.h[:-1] / (self.h[:-1] + self.h[1:])
        self.w_left = np.concatenate([[0], w, [0]])
        self.w_right = np.concatenate([[0], 1 - w, [0]])
        half = np.full(n * nf, 0.5)
        size = ((n + 1) * nf, n * nf)
        self.mean = csc_array(diags_array([half, half], offsets=[-nf, 0], shape=size, format="csc"))
        lo, hi = np.repeat(self.w_left[1:], nf), np.repeat(self.w_right[:-1], nf)
        self.series = csc_array(diags_array([lo, hi], offsets=[-nf, 0], shape=size, format="csc"))
        off = np.zeros((n + 1, nf))
        off[1:-1] = 1.0
        keep = construct_coefficient_matrix(off, (n + 1, nf))  # no mean on the two end faces
        self.mean, self.series = keep @ self.mean, keep @ self.series
        self.numjac = NumJac(self.shape)  # couples the 15 fields of a cell, not the cells

    # -- pointwise part --------------------------------------------------------

    def porosity(self, sol):
        """Porosity with the smooth floor, and its derivative to the sum of the solids."""
        e, de = soft_floor(self.eps0 - (sol - self.sol0).sum(-1), self.floor)
        return e, -de

    def stored(self, y):
        """Stored amounts per volume of cell: eps C_i (mol/m3) and eps_k."""
        sol = np.exp(y[:, SO])
        return np.concatenate([self.porosity(sol)[0][:, None] * np.exp(y[:, SP]), sol], 1)

    def rates(self, y):
        """Reaction currents (A/m2), area (m2/m3) and precipitation rates (mol/(m3 s)) per cell."""
        sol = np.exp(y[:, SO])
        eps = self.porosity(sol)[0]
        area = np.where(self.cat, A0 * (eps / self.eps0) ** self.case.xi, 0.0)
        lr, f2 = y[:, SP] - np.log(C_REF), self.case.f2
        eta = (y[:, PH1] - y[:, PH2])[:, None] - self.u  # Eq. 18
        ij = I0 * (np.exp(lr @ P_ORD.T + f2 * eta) - np.exp(lr @ Q_ORD.T - f2 * eta))  # Eq. 17
        # Eq. 27; TRACE keeps ln eps_k of a dissolved solid finite (eps_k decays exponentially, to 1e-200)
        rk = self.k * (sol * (np.exp(y[:, SP] @ GAMMA.T) - self.ksp) + TRACE * self.ksp)
        return ij, area, rk

    def local(self, y, m_old, beta, dt, weight):
        """Storage, reactions and precipitation; also the two gauge rows."""
        ij, area, rk = self.rates(y)
        src = np.concatenate([-(area / F)[:, None] * (ij @ S_IJ) - rk @ self.gam, self.v * rk], 1)
        out = np.empty(self.shape)
        out[:, :13] = (beta * self.stored(y) - m_old - dt * src) / weight
        i_v = area * ij.sum(1) * L_CAT / self.case.current
        out[:, PH2] = -i_v  # Eq. 24
        out[:, PH1] = np.where(self.cat, i_v, y[:, PH1])  # Eq. 25; phi1 = 0 where there is no solid
        # The charge rows and the phi1 rows add up to 0 = 0, so one of them is spare. In the first cell the
        # charge row is replaced by the lithium electrode (phi1 = 0), which fixes the level of phi2.
        out[0, PH2] = (y[0, PH2] - anode_potential(self.case, np.exp(y[0, 0]))) * 10
        return out

    # -- transport -------------------------------------------------------------

    def fluxes(self, y, jac=True):
        """Face fluxes N_i (mol/(m2 s)), i_e and i_s (A/m2), and their Jacobian to the fields."""
        n, nf = self.n, N_FIELDS
        u = y.copy()
        u[:, :13] = np.exp(y[:, :13])
        eps, deps = self.porosity(u[:, SO])
        m = self.case.transport
        inv = np.append(np.append(eps[0], eps), eps[-1]) ** -m
        res = self.w_left * inv[:-1] + self.w_right * inv[1:]
        df = np.zeros(n + 1)
        df[1:-1] = 1 / res[1:-1]  # harmonic face mean of eps^m
        g = (self.grad @ u.ravel()).reshape(n + 1, nf)
        c_f = (self.mean @ u.ravel()).reshape(n + 1, nf)[:, SP]
        mig = Z * self.f_rt * c_f
        drive = -D0 * (g[:, SP] + mig * g[:, [PH2]])  # Eq. 13 without the porosity factor
        flux = np.zeros((n + 1, nf))
        flux[:, SP] = df[:, None] * drive
        flux[:, PH2] = F * flux[:, SP] @ Z  # Eq. 22
        flux[:, PH1] = -self.sigma_f * g[:, PH1]  # Eq. 23
        flux += self.flux_in
        if not jac:
            return flux, None
        i = np.arange(8)
        b_g = np.zeros((n + 1, nf, nf))  # d flux / d gradient
        b_g[:, i, i] = -df[:, None] * D0
        b_g[:, SP, PH2] = -df[:, None] * D0 * mig
        b_m = np.zeros((n + 1, nf, nf))  # d flux / d face mean of C
        b_m[:, i, i] = -df[:, None] * D0 * Z * self.f_rt * g[:, [PH2]]
        b_s = np.zeros((n + 1, nf, nf))  # d flux / d mean resistance, carried by the five solids
        b_s[:, SP, SO] = (-(df**2)[:, None] * drive)[:, :, None]
        for b in (b_g, b_m, b_s):
            b[:, PH2, :] = F * np.einsum("i,fij->fj", Z, b[:, SP, :])
        b_g[:, PH1, PH1] = -self.sigma_f
        d_u = np.ones(self.shape)
        d_u[:, :13] = u[:, :13]
        d_r = np.zeros(self.shape)
        d_r[:, SO] = (-m * eps ** (-m - 1) * deps)[:, None] * u[:, SO]
        shp = ((n + 1, nf, 1), (n + 1, 1, nf))
        cm = construct_coefficient_matrix
        jac_u = cm(b_g, shp) @ self.grad + cm(b_m, shp) @ self.mean
        return flux, jac_u @ cm(d_u, self.shape) + cm(b_s, shp) @ self.series @ cm(d_r, self.shape)

    def residual(self, y, m_old, beta, dt, weight):
        """Residual of one time step and its Jacobian."""
        loc, j_loc = self.numjac(lambda v: self.local(v, m_old, beta, dt, weight), y)
        scale = np.zeros(self.shape)
        scale[:, SP] = dt / weight[:, SP]
        scale[1:, PH2] = L_CAT / self.case.current
        scale[self.cat, PH1] = L_CAT / self.case.current
        flux, j_flux = self.fluxes(y)
        res = loc + scale * (self.div @ flux.ravel()).reshape(self.shape)
        return res, j_loc + construct_coefficient_matrix(scale, self.shape) @ self.div @ j_flux

    # -- time march ------------------------------------------------------------

    def initial(self):
        """Uniform start: Table III and Table IV, phi1 at the reference potential."""
        y = np.empty(self.shape)
        y[:, SP] = np.log(initial_concentrations())
        y[:, SO] = np.log(self.sol0)
        y[:, PH2] = anode_potential(self.case, initial_concentrations()[0])
        y[:, PH1] = np.where(self.cat, self.u.mean() + y[:, PH2] - 0.01, 0.0)
        return y

    def solve(self, dt0=1e-3, dt_max=1500.0, max_steps=20000):
        """Discharge to the cut-off voltage; stores the steps in ``t`` and ``y``."""
        start = time.time()
        y, t, dt = self.initial(), 0.0, dt0
        m = self.stored(y)
        ts, ys = [t], [y]
        y_old = m_prev = dt_old = None
        n_newton = n_reject = 0
        while y[-1, PH1] > self.v_cut:
            if len(ts) > max_steps or dt < 1e-7:
                raise RuntimeError(f"1-D run stopped at t = {t / 3600:.2f} h, step {dt:.1e} s")
            if y_old is None:
                w, beta, m_hist, guess = 0.0, 1.0, m, y
            else:
                w = dt / dt_old
                guess = y + w * (y - y_old)
                if self.order == 2:
                    beta = (1 + 2 * w) / (1 + w)
                    m_hist = (1 + w) * m - w * w / (1 + w) * m_prev
                else:
                    beta, m_hist = 1.0, m
            try:
                with np.errstate(over="raise", invalid="raise"):
                    r = newton(self.residual, guess, args=(m_hist, beta, dt, m), tol=1e-8, maxfev=12)
                ok, n_newton = bool(r.success), n_newton + r.nit
            except (NewtonBreakdown, FloatingPointError):
                ok = False
            if ok:
                d = np.abs(r.x - guess)
                err = max(0.1 * d[:, :13].max(), 4 * d[:, PH2].max()) / (3.0 if y_old is not None else 1.0)
            if not ok or (y_old is not None and err > 4 * self.tol and dt > 1e-4):
                n_reject += 1
                dt *= 0.35
                continue
            y_old, m_prev, dt_old = y, m, dt
            y, t = r.x, t + dt
            m = self.stored(y)
            ts.append(t)
            ys.append(y)
            dt = min(dt_max, dt * min(1.8, max(0.3, (self.tol / max(err, 1e-12)) ** 0.4)))
        self.t, self.y = np.array(ts), np.array(ys)
        self.info = dict(steps=len(ts) - 1, newton=n_newton, rejected=n_reject, seconds=time.time() - start)
        self._reduce()
        return self

    # -- results ---------------------------------------------------------------

    def _reduce(self):
        """Averages over the cathode (Eq. 40) and separator at every step, and the end of the discharge."""
        q = self.case.current * self.t / 3600 / sulfur_load()["g"]
        c, sol = np.exp(self.y[..., SP]), np.exp(self.y[..., SO])
        eps = self.eps0 - (sol - self.sol0).sum(-1)
        w_c, w_s = self.h * self.cat / L_CAT, self.h * ~self.cat / L_SEP
        self.q, self.volt = q, self.y[:, -1, PH1]
        self.q_end = float(np.interp(-self.v_cut, -self.volt[-2:], q[-2:]))
        self.c_cat, self.c_sep = np.einsum("tni,n->ti", c, w_c), np.einsum("tni,n->ti", c, w_s)
        self.sol_cat, self.sol_sep = np.einsum("tni,n->ti", sol, w_c), np.einsum("tni,n->ti", sol, w_s)
        self.eps_cat, self.eps_sep = eps @ w_c, eps @ w_s
        self.eps_min = float(eps.min())
        self.floor_shift = float((soft_floor(eps, self.floor)[0] - eps).max())

    def at(self, series, q):
        """A stored series at the capacity ``q`` (Ah/g), by monotone cubic interpolation over the steps."""
        return PchipInterpolator(self.q, series, axis=0)(q)

    def capacity(self, hours):
        """Capacity (Ah/g) at a time in h."""
        return self.case.current * hours / sulfur_load()["g"]

    def point_a(self):
        """Capacity at which the cathode averages reach the solubility product of Li2S."""
        f = CubicSpline(self.q, 2 * np.log(self.c_cat[:, 0]) + np.log(self.c_cat[:, 6]) - np.log(self.ksp[4]))
        r = find_roots(f, 1e-3, 0.45, n_scan=60)["roots"]
        if len(r) != 1:
            raise ValueError(f"{len(r)} crossings of the solubility product")
        return r[0]

    def point_b(self, lo=0.25, hi=0.55):
        """Capacity of the largest supersaturation of the cathode averages (cubic spline), and its value."""
        f = CubicSpline(self.q, np.log(self.ksp[4]) - 2 * np.log(self.c_cat[:, 0]) - np.log(self.c_cat[:, 6]))
        q, v = interior_minimum(f, lo, hi)
        return q, float(np.exp(-v))

    def dip(self, lo=0.25, hi=0.55):
        """Capacity and voltage of the voltage dip between the plateaus (cubic spline through the steps)."""
        return interior_minimum(CubicSpline(self.q, self.volt), lo, hi)

    def balances(self):
        """Largest relative drift of sulfur, of lithium against the charge passed, and of the net charge."""
        m = np.array([self.stored(y) for y in self.y])
        s = ((m[..., SP] @ S_ATOMS + (m[..., SO] / self.v) @ S_ATOMS_SOLID) @ self.h)
        li = (m[..., 0] + (m[..., SO] / self.v) @ GAMMA[:, 0]) @ self.h
        passed = li[0] + self.case.current * self.t / F
        charge = np.abs((m[..., SP] @ Z) @ self.h) / (m[..., 0] @ self.h)
        return dict(sulfur=float(np.abs(s / s[0] - 1).max()), lithium=float(np.abs(li / passed - 1).max()),
                    charge=float(charge.max()))


# ---------------------------------------------------------------- studies: page results and break rows call these

V_FIG = 7.6e-5  # m3/mol, molar volume of Li2S that returns the published curves (CHOSEN from the scan below)
K7B = 0.05 / 9.98e-4  # curve b of Fig. 7 over curve a: factor on k(Li2S2)
K7B_FIT = 0.0575 / 9.98e-4  # 15 % more: fitted to curve b on the page's side, not a value of the paper
THESIS = dict(k_override=(1.0, 1e-11, 9.98e-12, 9.98e-9, 6.875e-5),
              ksp_override=(19.0, 183400.0, 21480.0, 0.6006, 9.95e-4))  # Ghaznavi (2015), Table 2.7, p. 25

_RUN0, _RUN1 = {}, {}


def run0(case, **options):
    """0-D discharge, solved once per case and process."""
    key = (case, tuple(sorted(options.items())))
    if key not in _RUN0:
        _RUN0[key] = Cell0D(case, **options).solve()
    return _RUN0[key]


def run1(case, **options):
    """1-D discharge, solved once per case and process."""
    options = {"tol": 5e-4, **options}
    key = (case, tuple(sorted(options.items())))
    if key not in _RUN1:
        _RUN1[key] = Cell1D(case, **options).solve()
    return _RUN1[key]


def factors(**kw):
    """Five multipliers from names: ``factors(li2s=3)`` is (1, 1, 1, 1, 3)."""
    names = ("s8", "li2s8", "li2s4", "li2s2", "li2s")
    if set(kw) - set(names):
        raise ValueError(f"solids are {names}")
    return tuple(float(kw.get(n, 1.0)) for n in names)


def one_printed(k):
    """Table V in mol/L except salt ``k`` (0 to 3: Li2S8, Li2S4, Li2S2, Li2S), which keeps the printed unit."""
    flags = tuple(i != k for i in range(4))
    return dict(molar_k=flags, molar_ksp=flags)


def spread(temperature):
    """Largest difference of the five reference potentials, V."""
    return float(np.ptp(reference_potentials(temperature)))


def windows(case, a=(0.3235, 0.3245), b=(0.4085, 0.4095), nodes_k=(0.6, 0.9, 1.0, 1.1), nodes_ksp=(0.9, 1.0, 1.1),
            feature="point_b"):
    """Factors on K(Li2S) and k(Li2S) that return the rounding intervals of points A and B.

    ``feature="dip"`` takes the voltage dip in the place of point B. Inverse interpolation (a
    polynomial in the logarithm of the factor) through one 0-D run per node.
    """
    from dataclasses import replace

    def invert(name, nodes, read, targets):
        y = [read(run0(replace(case, **{name: factors(li2s=n)}))) for n in nodes]
        p = np.polyfit(np.array(y) - y[-2], np.log(nodes), len(nodes) - 1)
        return sorted(float(np.exp(np.polyval(p, t - y[-2]))) for t in targets)
    return dict(ksp=invert("ksp_factor", nodes_ksp, lambda o: o.point_a(), a),
                k=invert("k_factor", nodes_k, lambda o: getattr(o, feature)()[0], b))


SIX_READS = ("Li+ at the end", "Li2S at the end", "Li2S at 1.0 Ah/g", "Li2S at 1.5 Ah/g", "V at 1.5 Ah/g",
             "end of the discharge")


def six_reads(o):
    """The six numbers of Figs. 3a, 4 and 5 that depend on the volume of Li2S, from a 0-D run."""
    e = o.state()
    return np.array([e["c"][0], e["cat"][4], o.state(1.0)["cat"][4], o.state(1.5)["cat"][4],
                     o.state(1.5)["V"], o.q_end])


def volumes_from_reads(case, targets, nodes=(7.3e-5, 7.6e-5, 7.9e-5)):
    """Molar volume of Li2S (m3/mol) that hits each of the six reads; quadratic inverse interpolation."""
    from dataclasses import replace
    y = np.array([six_reads(run0(replace(case, v_li2s=v))) for v in nodes])
    out = []
    for j, t in enumerate(targets):
        s = np.ptp(y[:, j])
        out.append(np.polyval(np.polyfit((y[:, j] - y[1, j]) / s, nodes, 2), (t - y[1, j]) / s))
    return np.array(out)


def end_profile(o, s4_at_33):
    """Profiles of S4^2- and S^2- at the time when S4^2- at 33 um has fallen to ``s4_at_33`` (mol/m3).

    Returns functions of x (um), the capacity and the voltage of that state.
    """
    last = o.q > 1.0
    ly = o.y[last]

    def at_x(field, x):
        return PchipInterpolator(o.x_c * 1e6, ly[:, :, field], axis=1)(x)
    v = at_x(4, 33.0) - np.log(s4_at_33)
    f = PchipInterpolator(o.q[last], v)
    r = find_roots(f, o.q[last][0], o.q[last][-1], n_scan=400)["roots"]
    if len(r) != 1:
        raise ValueError(f"{len(r)} times with this concentration at 33 um")
    y = PchipInterpolator(o.q[last], ly, axis=0)(r[0])
    xc = o.x_c * 1e6
    prof = [PchipInterpolator(xc, y[:, i]) for i in (4, 6)]
    # no flux through the two ends: the profile is taken flat over the outer half of the first and last cell
    return dict(s4=lambda x: np.exp(prof[0](np.clip(x, xc[0], xc[-1]))),
                s=lambda x: np.exp(prof[1](np.clip(x, xc[0], xc[-1]))), q=r[0], V=float(y[-1, PH1]))


def march_fixed(o, hours, minutes, n, order=2):
    """Voltage after ``minutes``, marched in ``n`` equal steps from the state stored nearest to ``hours``.

    The first step is backward Euler in both cases; one such step keeps the second order of BDF2.
    """
    i = int(np.abs(o.t / 3600 - hours).argmin())
    dt = minutes * 60 / n
    y, m = o.y[i], o.stored(o.y[i])
    m_old = None
    for _ in range(n):
        if m_old is None or order == 1:
            beta, hist = 1.0, m
        else:
            beta, hist = 1.5, 2 * m - 0.5 * m_old
        r = newton(o.residual, y, args=(hist, beta, dt, m), tol=1e-9, maxfev=30)
        if not r.success:
            raise RuntimeError("a fixed step did not converge")
        m_old, y = m, r.x
        m = o.stored(y)
    return float(y[-1, PH1])

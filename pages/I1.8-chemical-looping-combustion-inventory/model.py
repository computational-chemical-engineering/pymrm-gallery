"""Model functions of page I1.8: chemical-looping combustion, circulation and solids inventory.

Source: J. Adanez, A. Abad, F. Garcia-Labiano, P. Gayan and L. F. de Diego, "Progress in Chemical-Looping
Combustion and Reforming technologies", Prog. Energy Combust. Sci. 38 (2012) 215-282 (journal pages cited).

Four groups of functions:

- circulation (Section 2.1.3, pp. 220-224): Hess windows of Table 2, Eq. 4 flows and the minimum oxygen
  transport capacity; arithmetic only;
- characteristic reactivity (Section 6.4, p. 262): Table 12 as printed, its nontrivial root, and Eq. 66 by
  quadrature under the review's per-visit rule or under a continuation reading;
- mean-inlet closure inventories (Section 6.5.3, pp. 264-265): the inventory per reactor derived from Eq. 67
  and the oxygen balance, its optimum and the Fig. 24 reading;
- the loop of two perfectly mixed reactors: the constant-rate law as a coupled population balance in the
  oxidation degree x solved with pymrm (``LoopPBE``), its exact solution (``loop_exact``), and the
  shrinking-core law by a transfer operator (``transfer_loop``) and by Monte Carlo (``mc_loop``).

The studies at the end (``Config``, ``run``) compute every number the page states from one configuration,
so a break-table defect is one argument. No plotting and no data loading here; the notebook loads the data
and passes it in.
"""

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq, minimize_scalar
from scipy.sparse import block_array, csc_array, eye_array
from scipy.sparse.linalg import spsolve

from pymrm import construct_convflux_upwind, construct_div
from pymrm.checks import find_roots, observed_orders

FUELS = ("CH4", "H2", "CO")
FUEL_NMP = {"CH4": (1, 2, 0), "H2": (0, 1, 0), "CO": (1, 0, 1)}  # C_nH_2mO_p of reaction (3), p. 220
DELTA = {1: 1.0, 2: 3.0, 3: 1.0}  # Table 12, last column (p. 262)


# --------------------------------------------------------------------------------------------------------
# Circulation (Section 2.1.3)

def stoich_d(fuel):
    """Stoichiometric O2 coefficient d = n + m/2 - p/2 of reaction (3) (p. 220).

    Parameters
    ----------
    fuel : str
        One of ``FUELS``.

    Returns
    -------
    float
        Mol O2 per mol fuel.
    """
    n, m, p = FUEL_NMP[fuel]
    return n + m / 2 - p / 2


def hess_window(table, fuel, d):
    """Interval of |Delta H_c| common to the rounding corners of every row of Table 2.

    By Hess's law Delta H_c = Delta H_r(fuel column) + d Delta H_r(O2 column) for every redox couple; each
    printed entry carries plus or minus half a unit of its last digit.

    Parameters
    ----------
    table : dict
        ``{couple: {column: (value, half_unit)}}``, columns CH4, H2, CO, C, O2 in kJ/mol.
    fuel : str
        Fuel column.
    d : float
        O2 coefficient used in the combination.

    Returns
    -------
    tuple of float
        ``(lo, hi)`` in kJ/mol; ``hi - lo`` is negative when the rows are not Hess-consistent.
    """
    lo, hi = -math.inf, math.inf
    for row in table.values():
        (v, hv), (o, ho) = row[fuel], row["O2"]
        c, w = abs(v + d * o), hv + d * ho
        lo, hi = max(lo, c - w), min(hi, c + w)
    return lo, hi


# codehealth: allow params -- Table 2, the fuel, reaction (3)'s d, Eq. 4's M_O and factor, the riser limit and Fig. 4's R_O
def circulation(table, fuel, d, M_O, o_factor, riser, R_O, ref="NiO/Ni"):
    """Fuel and oxygen flows per MWth (Eq. 4 with Delta X_s = 1) and the minimum R_OC at the riser limit.

    Parameters
    ----------
    table : dict
        Table 2 as for :func:`hess_window`.
    fuel : str
        Fuel.
    d : float
        O2 coefficient of reaction (3).
    M_O : float
        Atomic weight of oxygen, g/mol (16, Nomenclature p. 268).
    o_factor : float
        Factor in front of d M_O in Eq. 4 (2: atoms O per O2).
    riser : float
        Largest circulation rate, kg/s per MWth (16, p. 223).
    R_O : dict
        Oxygen transport capability per oxide (Fig. 4).
    ref : str
        Table 2 row whose combination gives the central Delta H_c (CHOSEN: NiO/Ni).

    Returns
    -------
    dict
        Hess window, central Delta H_c, fuel flow (mol/s) and oxygen flow (g/s) with their corners, the
        minimum R_OC in percent and the minimum active-oxide content in wt% per oxide.
    """
    lo, hi = hess_window(table, fuel, d)
    (v, _), (o, _) = table[ref][fuel], table[ref]["O2"]
    hc = abs(v + d * o)
    k = o_factor * d * M_O
    m_o = k * 1000.0 / hc  # g O / s per MWth
    roc = m_o / 1000.0 / riser  # Eq. 4 at m_OC = riser, Delta X_s = 1
    out = dict(lo=lo, hi=hi, width=hi - lo, hc=hc, n=1000.0 / hc, n_lo=1000.0 / hi, n_hi=1000.0 / lo,
               m_o=m_o, m_o_lo=k * 1000.0 / hi, m_o_hi=k * 1000.0 / lo, roc_pct=100 * roc)
    out["wt"] = {ox: 100 * roc / r for ox, r in R_O.items()}
    return out


# Standard atomic weights (IUPAC 2021, abridged to five digits), for R_O of Eq. 7 from formulas.
ATOMIC_WEIGHT = {"O": 15.999, "Ni": 58.693, "Cu": 63.546, "Mn": 54.938, "Fe": 55.845, "Co": 58.933,
                 "Al": 26.982, "Ca": 40.078, "S": 32.06, "Ti": 47.867}
# Fully oxidised formula of each couple and the O atoms it releases (balanced reduction).
REDOX = {"NiO/Ni": ({"Ni": 1, "O": 1}, 1), "CuO/Cu": ({"Cu": 1, "O": 1}, 1),
         "Mn3O4/MnO": ({"Mn": 3, "O": 4}, 1), "Fe2O3/Fe3O4": ({"Fe": 6, "O": 9}, 1),  # 3 Fe2O3 -> 2 Fe3O4 + O
         "Co3O4/CoO": ({"Co": 3, "O": 4}, 1), "CuAl2O4/Cu·Al2O3": ({"Cu": 1, "Al": 2, "O": 4}, 1),
         "CuAlO2/Cu·Al2O3": ({"Cu": 2, "Al": 2, "O": 4}, 1),  # 2 CuAlO2 -> 2 Cu + Al2O3 + O
         "Fe2O3·Al2O3/FeAl2O4": ({"Fe": 2, "Al": 4, "O": 9}, 1),  # balanced as Fe2O3·2Al2O3/2 FeAl2O4
         "CaSO4/CaS": ({"Ca": 1, "S": 1, "O": 4}, 4), "Co3O4/Co": ({"Co": 3, "O": 4}, 4),
         "CoO/Co": ({"Co": 1, "O": 1}, 1), "CuO/Cu2O": ({"Cu": 2, "O": 2}, 1),  # 2 CuO -> Cu2O + O
         "Cu2O/Cu": ({"Cu": 2, "O": 1}, 1), "CuAl2O4/CuAlO2": ({"Cu": 2, "Al": 4, "O": 8}, 1),  # 2 CuAl2O4 -> 2 CuAlO2 + Al2O3 + O
         "Fe2O3/FeO": ({"Fe": 2, "O": 3}, 1),
         "Fe2TiO5/FeTiO3": ({"Fe": 2, "Ti": 2, "O": 7}, 1),  # balanced as Fe2TiO5·TiO2/2 FeTiO3
         "Mn2O3/MnO": ({"Mn": 2, "O": 3}, 1), "Mn2O3/Mn3O4": ({"Mn": 6, "O": 9}, 1),  # 3 Mn2O3 -> 2 Mn3O4 + O
         "NiAl2O4/Ni·Al2O3": ({"Ni": 1, "Al": 2, "O": 4}, 1)}


def r_o(couple, o_factor=1.0):
    """Oxygen transport capability R_O = (m_o - m_r)/m_o (Eq. 7) of a redox couple from atomic weights.

    Parameters
    ----------
    couple : str
        Key of ``REDOX``.
    o_factor : float
        Multiplies the mass of the released oxygen (1; a break-table defect otherwise).

    Returns
    -------
    float
        R_O, -.
    """
    comp, n_o = REDOX[couple]
    m_ox = sum(ATOMIC_WEIGHT[e] * k for e, k in comp.items())
    return n_o * ATOMIC_WEIGHT["O"] * o_factor / m_ox


# --------------------------------------------------------------------------------------------------------
# Characteristic reactivity (Section 6.4)

def law_F(r, th):
    """Conversion of a fresh particle at reduced time th = t/tau for Table 12 row r."""
    if r == 1:
        return min(th, 1.0)
    if r == 2:
        return 1.0 - (1.0 - min(th, 1.0)) ** 3
    return -math.expm1(-th)


def law_dF(r, th):
    """d(conversion)/d(t/tau) at th for Table 12 row r (zero after full conversion)."""
    if r == 1:
        return 1.0 if th < 1.0 else 0.0
    if r == 2:
        return 3.0 * (1.0 - th) ** 2 if th < 1.0 else 0.0
    return math.exp(-th)


def law_theta(r, X):
    """Reduced time t/tau at which a fresh particle reaches conversion X (the printed kinetic equation)."""
    if r == 1:
        return X
    if r == 2:
        return 1.0 - (1.0 - X) ** (1.0 / 3.0)
    return math.inf if X >= 1.0 else -math.log1p(-X)


def t12_rhs(r, P, X, dX):
    """Right-hand side of Table 12 row r as printed, at Phi_j = P, Xbar_s,in = X, Delta X_s = dX."""
    if r == 1:
        return -math.expm1(-(1.0 - X) / dX * P)
    if r == 2:
        a = X ** (1.0 / 3.0)
        e = math.exp(-(1.0 - a) / dX * P)
        return (3.0 * (1.0 - a * a * e) - 6.0 * dX / P * (1.0 - a * e)
                - 6.0 * dX ** 2 / P ** 2 * math.expm1(-(1.0 - a) / dX * P))
    if X <= 0.0:  # ln(X) -> -inf: the exponential term is zero (guarded, no log of 0)
        return P / (P + dX)
    return P / (P + dX) * (1.0 - math.exp((dX + P) / dX * math.log(X)))


def closure_phi(r, X, dX):
    """Nontrivial root Phi_j of Table 12 row r (Phi = 0 is always a root).

    Located by halving down from delta until the residual turns positive, then brentq (CHOSEN).

    Parameters
    ----------
    r : int
        Table 12 row (1 constant rate, 2 shrinking core, 3 first order).
    X : float
        Mean conversion of the reaction at the reactor inlet, Xbar_s,in.
    dX : float
        Delta X_s; must be below 1 - X.

    Returns
    -------
    float
        Phi_j in (0, delta].

    Raises
    ------
    ValueError
        When dX >= 1 - X (no nontrivial root).
    """
    if not 0.0 < dX < 1.0 - X:
        raise ValueError("Delta X_s must lie in (0, 1 - Xbar_s,in)")

    def g(P):
        return t12_rhs(r, P, X, dX) - P

    hi = DELTA[r]
    lo = hi
    while g(lo) <= 0.0:
        lo *= 0.5
        if lo < 1e-14:
            raise ValueError("no nontrivial root")
    return brentq(g, lo, min(2 * lo, hi), xtol=1e-15, rtol=1e-15, maxiter=300)


def eq66_phi(r, X, kappa, rule="per_visit"):
    """Phi_j and Delta X_s from Eq. 66 with a perfectly mixed reactor, E(t) = exp(-t/t_m)/t_m.

    Parameters
    ----------
    r : int
        Kinetic law (Table 12 row).
    X : float
        Xbar_s,in.
    kappa : float
        t_m/tau, mean residence time over the full-conversion time.
    rule : {"per_visit", "continuation"}
        ``per_visit``: the review's rule (p. 262): each visit runs the fresh curve from X_s = 0, stopped at
        1 - X. ``continuation``: the particle continues its own curve from conversion X (a reading the
        review does not use).

    Returns
    -------
    tuple of float
        ``(Phi, dX)`` with Phi = tau (mean rate)/R_OC and dX = kappa Phi.
    """
    def integrand(th, th0):
        return law_dF(r, th0 + th) * math.exp(-th / kappa) / kappa

    if rule == "per_visit":
        th0, th_end = 0.0, law_theta(r, 1.0 - X)
    else:
        th0 = law_theta(r, X)
        th_end = math.inf if r == 3 else 1.0 - th0
    P = quad(integrand, 0.0, th_end, args=(th0,), epsabs=1e-15, epsrel=1e-13, limit=400)[0]
    return P, kappa * P


def level_dX(r, level, Xo, rule="per_visit"):
    """Delta X_s on the Phi_j = level curve of Fig. 21 at Xbar_o,inFR = Xo (FR: Xbar_s,in = 1 - Xo).

    ``per_visit``: the root in Delta X_s of Table 12 row r; ``continuation``: the root in kappa of
    :func:`eq66_phi` under the continuation reading, dX = kappa level. Returns nan when the level is not
    reached (no root on the physical range); raises when there is more than one root.
    """
    X = 1.0 - Xo
    if rule == "per_visit":
        res = find_roots(lambda d: t12_rhs(r, level, X, d) - level, 1e-5, Xo * (1 - 1e-9), n_scan=64)
        scale = 1.0
    else:
        res = find_roots(lambda k: eq66_phi(r, X, k, "continuation")[0] - level, 1e-4, 1e2, n_scan=32,
                         log=True)
        scale = level
    roots = res["roots"]
    if len(roots) > 1:
        raise ValueError(f"{len(roots)} roots for level {level} at Xo {Xo}")
    return roots[0] * scale if roots else math.nan


# --------------------------------------------------------------------------------------------------------
# Mean-inlet closure inventories (Section 6.5.3)

def closure_total(x, dX, rho, laws=(2, 2)):
    """Total inventory of the closure in units of m_O tau_red / R_OC.

    m_j = m_O tau_j/(R_OC Phi_j) per reactor (Eq. 67 with the oxygen balance; "Eq. (70)" is not printed).
    x = Xbar_o,inFR = Xbar_o,outAR; FR inlet Xbar_s,in = 1 - x, AR inlet Xbar_s,in = x - dX;
    rho = tau_ox/tau_red. Returns inf outside the domain dX < x < 1.
    """
    try:
        return 1.0 / closure_phi(laws[0], 1.0 - x, dX) + rho / closure_phi(laws[1], x - dX, dX)
    except ValueError:
        return math.inf


# codehealth: allow params -- the closure's dX, rho and laws, and the two CHOSEN settings of the search
def closure_opt(dX, rho, laws=(2, 2), n_scan=9, h=1e-5):
    """Inlet oxidation degree x of the smallest closure inventory at fixed dX.

    A scan of the whole window (dX, 1) brackets the minimum; x is then the root of the central-difference
    derivative of :func:`closure_total` (step h, CHOSEN) between the neighbours of the best scan point, which
    locates a flat minimum to about 1e-10 where a bounded search stops near 1e-8. Falls back to a bounded
    search when the derivative does not change sign in the bracket.

    Returns
    -------
    tuple of float
        ``(x_opt, total at x_opt)``.
    """
    def f(x):
        return closure_total(x, dX, rho, laws)

    xs = np.linspace(dX, 1.0, n_scan + 2)[1:-1]
    k = int(np.argmin([f(x) for x in xs]))
    a = xs[k - 1] if k > 0 else dX + 2 * h
    b = xs[k + 1] if k < n_scan - 1 else 1.0 - 2 * h

    def g(x):
        return (f(x + h) - f(x - h)) / (2 * h)

    ga, gb = g(a), g(b)
    if np.isfinite(ga - gb) and ga < 0.0 < gb:  # both finite, and a sign change
        x = brentq(g, a, b, xtol=1e-14, rtol=1e-15)
    else:
        x = minimize_scalar(f, bounds=(a, b), method="bounded", options={"xatol": 1e-11}).x
    return float(x), float(f(x))


# --------------------------------------------------------------------------------------------------------
# The loop, constant-rate law: pymrm population balance and exact solution

class LoopPBE:
    """Fuel/air loop of two perfectly mixed reactors with the constant-rate law, as a population balance.

    x in [0, 1] is the oxidation degree. In the FR a particle loses oxygen at the constant rate 1/tau_red,
    in the AR it gains it at 1/tau_ox; mu_F = t_F/tau_red, mu_A = t_A/tau_ox. With densities g (FR) and h
    (AR) and atoms P0 (FR at x = 0) and P1 (AR at x = 1)::

        d(-mu_F g)/dx + g - h = 0,   d(mu_A h)/dx + h - g = 0,
        flux of g at x = 1 is -P1,   flux of h at x = 0 is P0,
        P0 = mu_F g(0+),             h-integral + P1 = 1 is implied by g-integral + P0 = 1.

    Unknowns [g (n), h (n), P0, P1] form one sparse linear system: first-order upwind fluxes with the
    atoms as external boundary unknowns (``shapes_d``), the FR atom from the operator's own outflow-face
    flux, the normalisation of the FR in place of the P1 equation.

    Parameters
    ----------
    n : int
        Cells in x per reactor.
    mu_F, mu_A : float
        Mean residence over the full-conversion time in the FR and the AR.
    defect : str or None
        Break-table defects: ``"atom_mid"`` feeds the AR atom into the middle FR cell instead of the x = 1
        face; ``"velocity"`` uses mu_F (1 + n^-1/2) inside the FR; ``"a0_extrap"`` takes P0 from a
        linearly extrapolated face value instead of the outflow-face flux.
    """

    def __init__(self, n, mu_F, mu_A, defect=None):
        self.n, self.mu_F, self.mu_A, self.defect = n, mu_F, mu_A, defect
        x_f = np.linspace(0.0, 1.0, n + 1)
        self.h = 1.0 / n
        self.x_c = 0.5 * (x_f[1:] + x_f[:-1])
        v_F = -mu_F * (1.0 + n ** -0.5) if defect == "velocity" else -mu_F
        # FR: oxygen leaves the carrier, x moves down. Inflow face x = 1 carries the AR atom: flux v_F (d P1)
        # with d = -1/v_F, i.e. flux = -P1. Outflow face x = 0: {"outflow": True}, the face value is the
        # adjacent cell value. nu = 0: x is an internal coordinate (Cartesian).
        bc_F = ({"outflow": True}, {"a": 0.0, "b": 1.0, "d": -1.0 / v_F})
        cF, _, cF_in = construct_convflux_upwind((n, 1), x_f, bc=bc_F, v=v_F, shapes_d=(None, (1, 1)))
        # AR: x moves up. Inflow face x = 0 carries the FR atom: flux mu_A (P0/mu_A) = P0. Outflow at x = 1.
        bc_A = ({"a": 0.0, "b": 1.0, "d": 1.0 / mu_A}, {"outflow": True})
        cA, cA_in, _ = construct_convflux_upwind((n, 1), x_f, bc=bc_A, v=mu_A, shapes_d=((1, 1), None))
        div = construct_div((n, 1), x_f, nu=0)
        eye = eye_array(n, format="csc")
        col_in_F = div @ cF_in
        if defect == "atom_mid":  # the AR atom enters as a source in the middle FR cell
            e = np.zeros((n, 1))
            e[n // 2, 0] = -1.0 / self.h
            col_in_F = csc_array(e)
        face0 = cF[[0], :]  # flux through x = 0 (negative: leaving)
        if defect == "a0_extrap":  # P0 = mu_F g(0) with g(0) = 1.5 g_0 - 0.5 g_1
            r = np.zeros((1, n))
            r[0, :2] = (1.5 * mu_F, -0.5 * mu_F)
            p0_row = -csc_array(r)
        else:
            p0_row = face0  # P0 + flux(x = 0) = 0
        ones = csc_array(np.full((1, n), self.h))
        one = csc_array(np.ones((1, 1)))
        self.A = block_array([[div @ cF + eye, -eye, None, col_in_F],
                              [-eye, div @ cA + eye, div @ cA_in, None],
                              [p0_row, None, one, None],
                              [ones, None, one, None]], format="csc")
        self.b = np.zeros(2 * n + 2)
        self.b[-1] = 1.0
        self.cA = cA

    def solve(self):
        """Solve the linear system once and return the loop quantities.

        Returns
        -------
        dict
            P0, P1, xinF (mean oxidation degree at the FR inlet = AR content), xinA, dX = xinF - xinA,
            dX_F = mu_F (1 - P0), norm_A (AR normalisation minus 1, not imposed), residual (max abs of
            A z - b), and the inventory ratios loop/closure (Phi_closure over Phi_loop) per reactor (Table 12 row 1).
        """
        n, h = self.n, self.h
        z = spsolve(self.A, self.b)
        resid = float(np.max(np.abs(self.A @ z - self.b)))
        g, hh, P0, P1 = z[:n], z[n:2 * n], z[2 * n], z[2 * n + 1]
        xinA = h * float(self.x_c @ g)
        xinF = h * float(self.x_c @ hh) + P1
        dX = xinF - xinA
        out = dict(P0=P0, P1=P1, xinF=xinF, xinA=xinA, dX=dX, dX_F=self.mu_F * (1 - P0),
                   norm_A=h * float(hh.sum()) + P1 - 1.0, residual=resid, g=g, h=hh)
        out.update(inventory_ratios(self.mu_F, self.mu_A, xinF, xinA, dX))
        return out


# codehealth: allow params -- the loop's two residence times, its two mean inlets, its dX and the closure law
def inventory_ratios(mu_F, mu_A, xinF, xinA, dX, law=1):
    """Loop over closure inventory per reactor, Phi_closure at the mean inlet over Phi_loop = dX/mu."""
    return dict(ratio_FR=closure_phi(law, 1.0 - xinF, dX) / (dX / mu_F),
                ratio_AR=closure_phi(law, xinA, dX) / (dX / mu_A))


def loop_exact(mu_F, mu_A):
    """Exact constant-rate loop: y' = M y for y = (g, h), integrals by one block matrix exponential.

    Valid at mu_F = mu_A as well. Returns P0, P1, dX, xinF, xinA and the inventory ratios.
    """
    M = np.array([[1 / mu_F, -1 / mu_F], [1 / mu_A, -1 / mu_A]])
    C = np.zeros((6, 6))
    C[:2, :2] = M
    C[:2, 2:4] = np.eye(2)
    C[2:4, 4:6] = np.eye(2)
    EC = expm(C)
    E, J, K = EC[:2, :2], EC[:2, 2:4], EC[:2, 4:6]  # e^M, int e^{Ms} ds, int (1 - s) e^{Ms} ds on [0, 1]
    S1 = J - K  # int s e^{Ms} ds
    A = np.zeros((4, 4))  # unknowns g(0), h(0), P0, P1
    A[0, 1], A[0, 2] = 1.0, -1 / mu_A  # h(0) = P0/mu_A
    A[1, :2], A[1, 3] = E[0, :], -1 / mu_F  # g(1) = P1/mu_F
    A[2, :2], A[2, 2] = J[0, :], 1.0  # int g + P0 = 1
    A[3, :2], A[3, 3] = J[1, :], 1.0  # int h + P1 = 1
    g0, h0, P0, P1 = np.linalg.solve(A, np.array([0.0, 0.0, 1.0, 1.0]))
    xinA = float(S1[0, :] @ [g0, h0])
    xinF = float(S1[1, :] @ [g0, h0]) + P1
    dX = xinF - xinA
    out = dict(P0=P0, P1=P1, dX=dX, xinF=xinF, xinA=xinA, dX_F=mu_F * (1 - P0), dX_A=mu_A * (1 - P1))
    out.update(inventory_ratios(mu_F, mu_A, xinF, xinA, dX))
    return out


def loop_sym_closed(mu):
    """Symmetric constant-rate loop in closed form: uniform densities, P0 = P1 = dX = mu/(1 + mu)."""
    dX = mu / (1.0 + mu)
    return dict(dX=dX, P0=dX, P1=dX, xinF=(1.0 + dX) / 2, xinA=(1.0 - dX) / 2)


def ratio_sym_closed(dX):
    """Inventory ratio loop/closure of the symmetric constant-rate loop: Phi_cl/(1 - dX)."""
    return closure_phi(1, 1.0 - (0.5 + dX / 2), dX) / (1.0 - dX)


def mu_A_for(mu_F, dX):
    """mu_A at which the exact constant-rate loop has the given dX (one root on [1e-3, 1e3])."""
    res = find_roots(lambda m: loop_exact(mu_F, m)["dX"] - dX, 1e-3, 1e3, n_scan=24, log=True, xtol=1e-14)
    if len(res["roots"]) != 1:
        raise ValueError(f"{len(res['roots'])} roots for mu_A at mu_F {mu_F}, dX {dX}")
    return res["roots"][0]


def loop_min_total(dX, rho=1.0, n_scan=9):
    """Split of the constant-rate loop with the smallest total inventory (mu_F + rho mu_A)/dX at fixed dX:
    scan of mu_F on (dX, 5), then a bounded search around the best scan point."""
    def tot(mf):
        try:
            return (mf + rho * mu_A_for(mf, dX)) / dX
        except ValueError:
            return math.inf
    ms = np.geomspace(dX * 1.001, 5.0, n_scan)
    vals = [tot(m) for m in ms]
    k = int(np.argmin(vals))
    a, b = ms[max(k - 1, 0)], ms[min(k + 1, n_scan - 1)]
    res = minimize_scalar(tot, bounds=(a, b), method="bounded", options={"xatol": 1e-10})
    return float(res.x), float(res.fun)


# --------------------------------------------------------------------------------------------------------
# The loop under the per-visit rule, Table 12 rows 1 and 2: transfer operator and Monte Carlo

def decrement_cdf(r, s, kappa):
    """P(D <= s) for the decrement D = F(T/tau) of one visit, T exponential with mean kappa tau, s < 1."""
    return -math.expm1(-law_theta(r, s) / kappa)


def decrement_I(r, u, kappa):
    """I(u) = integral of P(D <= s) over [0, u], 0 <= u <= 1, in closed form (rows 1 and 2)."""
    u = np.asarray(u, dtype=float)
    if r == 1:
        return u - kappa * (-np.expm1(-u / kappa))
    w0 = np.cbrt(1.0 - u)
    k2, k3 = kappa ** 2, kappa ** 3
    return (u - 3.0 * (kappa - 2.0 * k2 + 2.0 * k3)
            + 3.0 * np.exp(-(1.0 - w0) / kappa) * (kappa * w0 ** 2 - 2.0 * k2 * w0 + 2.0 * k3))


def visit_matrix(r, n, kappa, weights="exact"):
    """Column-stochastic transfer matrix of one FR visit on [atom 0, n cells, atom 1].

    x_out = max(x_in - D, 0); a particle in a cell is uniform over it. ``weights="exact"`` integrates the
    decrement distribution over the cell exactly (second differences of :func:`decrement_I`);
    ``"midpoint"`` (a break-table defect) evaluates it at the cell centre.
    """
    h = 1.0 / n
    T = np.zeros((n + 2, n + 2))
    T[0, 0] = 1.0
    k = np.arange(n + 1)
    if weights == "exact":
        Ik = decrement_I(r, k * h, kappa)
        Im = np.concatenate(([0.0], Ik[:-1]))  # I((k - 1) h), zero below 0
        w = (np.concatenate((Ik[1:], [np.nan])) - 2 * Ik + Im)[:n] / h  # cell i -> cell i - k
        to0 = 1.0 - (Ik[1:] - Ik[:-1]) / h  # cell i -> atom 0
    else:
        cdf = np.array([decrement_cdf(r, s, kappa) for s in np.minimum(k * h, 1 - 1e-15)])
        mid = np.concatenate(([cdf[0]], np.diff(cdf)))[:n]  # crude: D-cell mass placed at the centre
        w = mid
        to0 = 1.0 - np.cumsum(w)
    i, j = np.tril_indices(n)
    T[1 + j, 1 + i] = w[i - j]
    T[0, 1:n + 1] = to0
    edges = np.array([decrement_cdf(r, s, kappa) for s in np.clip(1.0 - k * h, 0.0, 1.0 - 1e-300)])
    edges[0] = -math.expm1(-1.0 / kappa)  # P(D < 1)
    T[1:n + 1, n + 1] = edges[:-1] - edges[1:]  # atom 1 -> cell j: D in (1 - (j+1) h, 1 - j h]
    T[0, n + 1] = math.exp(-1.0 / kappa)  # D >= 1: fully reduced
    return T


# codehealth: allow params -- the law, the grid, the two residence times, the weights and the closure law
def transfer_loop(r, n, kappa_F, kappa_A, weights="exact", closure_law=None):
    """Stationary loop of two perfectly mixed reactors under the per-visit rule, by the transfer operator.

    Parameters
    ----------
    r : int
        Kinetic law in both reactors (Table 12 row 1 or 2).
    n : int
        Cells in x.
    kappa_F, kappa_A : float
        t_F/tau_red and t_A/tau_ox.
    weights : str
        As for :func:`visit_matrix`.
    closure_law : int or None
        Table 12 row used for the mean-inlet closure of the FR; None takes the row ``r`` of the loop.

    Returns
    -------
    dict
        dX, xinF, xinA, Phi (FR, = dX/kappa_F), ratio (closure Phi over loop Phi in the FR), mass_gap.
    """
    if r not in (1, 2):
        raise ValueError(f"Table 12 row {r}: only rows 1 and 2 are implemented")
    F = visit_matrix(r, n, kappa_F, weights)
    R = np.eye(n + 2)[::-1]
    A = R @ visit_matrix(r, n, kappa_A, weights) @ R  # AR: reflection x -> 1 - x
    L = np.eye(n + 2) - A @ F
    L[-1, :] = 1.0  # normalisation replaces one balance
    rhs = np.zeros(n + 2)
    rhs[-1] = 1.0
    q = np.linalg.solve(L, rhs)  # FR inlet distribution
    p = F @ q  # FR outlet = AR inlet
    x = np.concatenate(([0.0], (np.arange(n) + 0.5) / n, [1.0]))
    xinF, xinA = float(x @ q), float(x @ p)
    dX = xinF - xinA
    Phi = dX / kappa_F
    return dict(dX=dX, xinF=xinF, xinA=xinA, Phi=Phi, ratio=closure_phi(r if closure_law is None else closure_law, 1.0 - xinF, dX) / Phi,
                mass_gap=abs(float(p.sum()) - 1.0))


# codehealth: allow params -- the law, kappa, the five Monte Carlo settings and the break-row factor
def mc_loop(r, kappa, chains, steps, burn, batches, seed, kappa_A_factor=1.0):
    """Monte Carlo of the symmetric loop: independent particles alternating FR and AR visits.

    Each visit draws T ~ Exp(kappa tau) and moves x by D = F(T/tau) (per-visit rule), truncated at 0 or 1.
    Per-particle time averages after ``burn`` visits; batch means over ``batches`` groups of particles give
    the value and its standard error. Returns ``{name: (mean, standard error)}`` for dX, xinF, Phi, ratio;
    ``ratio`` compares the FR with the closure of the same row ``r``.
    """
    if r not in (1, 2):
        raise ValueError(f"Table 12 row {r}: only rows 1 and 2 are implemented")
    rng = np.random.default_rng(seed)

    def F(th):
        th = np.minimum(th, 1.0)
        return th if r == 1 else 1.0 - (1.0 - th) ** 3

    x = np.ones(chains)
    sF = np.zeros(chains)
    sA = np.zeros(chains)
    for k in range(steps):
        xin = x
        xa = np.maximum(xin - F(rng.exponential(kappa, chains)), 0.0)
        x = np.minimum(xa + F(rng.exponential(kappa * kappa_A_factor, chains)), 1.0)
        if k >= burn:
            sF += xin
            sA += xa
    mF, mA = sF / (steps - burn), sA / (steps - burn)
    vals = {"dX": [], "xinF": [], "Phi": [], "ratio": []}
    for idx in np.array_split(np.arange(chains), batches):
        xF, xA = mF[idx].mean(), mA[idx].mean()
        dX = xF - xA
        vals["dX"].append(dX)
        vals["xinF"].append(xF)
        vals["Phi"].append(dX / kappa)
        vals["ratio"].append(closure_phi(r, 1.0 - xF, dX) / (dX / kappa))
    return {k: (float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(batches))) for k, v in vals.items()}

# codehealth: allow params -- the two rate functions and the two residence times of the loop
def _finite_conversion_time(rate, a_far=1e-6, a_near=1e-12, growth=1.5):
    """True when ``rate`` completes the conversion in a finite time at both ends of (0, 1).

    The time to convert is the integral of 1/rate. It is finite at x = 0 when rate/x grows without bound
    as x -> 0 (``x^p`` with p < 1), and infinite when rate/x stays bounded (a first-order rate, or
    slower). The test compares rate/a at a = ``a_far`` and ``a_near`` at each end and asks for growth
    by at least ``growth``; ``x^p`` grows by ``10^(6 (1 - p))``, so p up to 0.95 passes.
    """
    for end in (0, 1):
        v = []
        for a in (a_far, a_near):
            x, y = (a, 1.0 - a) if end == 0 else (1.0 - a, a)
            v.append(rate(x, y) / a)
        if not v[1] >= growth * v[0]:
            return False
    return True


def loop_quadrature(rate_F, rate_A, mu_F, mu_A):
    """Exact loop for rates of the oxidation degree x only that complete the conversion in a finite time.

    The FR moves x down at the speed ``v_F = mu_F rate_F(x, 1 - x)``, the AR up at ``v_A = mu_A rate_A(x,
    1 - x)``. Adding the two balances of :class:`LoopPBE` gives one flux ``u = v_F g = v_A h`` at every x,
    so ``du/dx = u (1/v_F - 1/v_A)``; the atoms are ``P0 = u(0)`` and ``P1 = u(1)``, and the normalisation
    ``int g dx + P0 = 1`` fixes ``u(0)``. The integrals are taken in ``x = s^6/(s^6 + c^6)``, ``s = sin p``,
    ``c = cos p``, which removes endpoint singularities such as ``x^(-2/3)``.

    Parameters
    ----------
    rate_F, rate_A : callable
        ``rate(x, y)`` with ``y = 1 - x`` passed separately because it is exact near x = 1; positive on
        (0, 1) and, at each end, going to zero more slowly than linearly (``x^p`` with p < 1), so that
        full conversion takes a finite time.
    mu_F, mu_A : float
        Mean residence over the full-conversion time in the FR and the AR.

    Returns
    -------
    dict
        P0, P1, xinF, xinA and dX = xinF - xinA.

    Raises
    ------
    ValueError
        If a rate is zero in proportion to ``x`` or ``1 - x`` or faster at an end (a first-order rate):
        full conversion then takes an infinite time, the atom at the end is zero and the recipe has no
        solution.
    """
    for rate in (rate_F, rate_A):
        if not _finite_conversion_time(rate):
            raise ValueError("loop_quadrature: the conversion takes an infinite time for a rate that is zero in "
                             "proportion to x or 1 - x (or faster) at an end; the loop is not solved by quadrature")

    def rhs(p, z):
        s, c = math.sin(p), math.cos(p)
        a, b = s ** 6, c ** 6
        x, y = a / (a + b), b / (a + b)
        dx = 6.0 * s * c * (s ** 4 * b + a * c ** 4) / (a + b) ** 2
        iF, iA = 1.0 / (mu_F * rate_F(x, y)), 1.0 / (mu_A * rate_A(x, y))
        u = math.exp(z[0])
        return [(iF - iA) * dx, u * iF * dx, x * u * iF * dx, u * iA * dx, x * u * iA * dx]

    eps = 1e-6
    sol = solve_ivp(rhs, (eps, 0.5 * math.pi - eps), np.zeros(5), method="DOP853", rtol=1e-12, atol=1e-14)
    lnu1, G, GX, H, HX = sol.y[:, -1]
    u0 = 1.0 / (1.0 + G)
    P0, P1 = u0, u0 * math.exp(lnu1)
    xinA, xinF = u0 * GX, u0 * HX + P1
    return dict(P0=P0, P1=P1, xinF=xinF, xinA=xinA, dX=xinF - xinA)


def scm_continuing_loop(dX, kA_factor=1.0, rule="continuation"):
    """Symmetric shrinking-core loop whose particles continue on their own conversion curve, against the
    mean-inlet closures of the review.

    The rates are ``3 x^(2/3)`` (FR) and ``3 (1 - x)^(2/3)`` (AR) over the full-conversion time, so
    ``x^(1/3)`` falls linearly in the FR. ``kappa`` is the mean residence over that time in both reactors
    (the AR's times ``kA_factor``, a break-table defect). Three inventory factors at the loop's own
    Delta X_s (an inventory is proportional to kappa at fixed Delta X_s): ``f_dist`` loop over the mean-inlet
    closure of the same continuing core, ``f_rule`` that closure over Table 12 row 2 (the review's per-visit
    rule), ``f_total`` their product.

    Parameters
    ----------
    dX : float
        Delta X_s of the loop.
    kA_factor : float
        AR residence time over the FR's (1).
    rule : {"continuation", "per_visit"}
        Rule of the closure of the continuing core (see :func:`eq66_phi`); ``per_visit`` is a defect.

    Returns
    -------
    dict
        kappa, xinF, kappa_closure, kappa_row2, f_dist, f_rule, f_total.
    """
    r_F = lambda x, y: 3.0 * x ** (2.0 / 3.0)
    r_A = lambda x, y: 3.0 * y ** (2.0 / 3.0)
    res = find_roots(lambda k: loop_quadrature(r_F, r_A, k, kA_factor * k)["dX"] - dX, 0.05, 5.0, n_scan=8,
                     log=True, xtol=1e-12)
    if len(res["roots"]) != 1:
        raise ValueError(f"{len(res['roots'])} roots for kappa at dX {dX}")
    k = res["roots"][0]
    xinF = loop_quadrature(r_F, r_A, k, kA_factor * k)["xinF"]
    X = 1.0 - xinF
    kc = find_roots(lambda q: eq66_phi(2, X, q, rule)[1] - dX, 1e-3, 20.0, n_scan=16, log=True,
                    xtol=1e-12)["roots"]
    if len(kc) != 1:
        raise ValueError(f"{len(kc)} roots for the closure kappa at dX {dX}")
    k2 = dX / closure_phi(2, X, dX)
    return dict(kappa=k, xinF=xinF, kappa_closure=kc[0], kappa_row2=k2, f_dist=k / kc[0], f_rule=kc[0] / k2,
                f_total=k / k2)


# codehealth: allow params -- kappa, the five Monte Carlo settings and the break-row factor
def mc_continuing_scm(kappa, chains, steps, burn, batches, seed, kA_factor=1.0):
    """Monte Carlo of the symmetric shrinking-core loop with particles that continue on their own curve.

    ``x^(1/3)`` in the FR and ``(1 - x)^(1/3)`` in the AR fall at the rate 1/tau until zero, a visit lasting
    ``T ~ Exp(kappa tau)`` (the AR's ``kappa kA_factor``). Returns ``{name: (mean, standard error)}`` for dX and
    xinF from batch means.
    """
    rng = np.random.default_rng(seed)
    x = np.ones(chains)
    sF = np.zeros(chains)
    sA = np.zeros(chains)
    for k in range(steps):
        xa = np.maximum(np.cbrt(x) - rng.exponential(kappa, chains), 0.0) ** 3
        w = np.maximum(np.cbrt(1.0 - xa) - rng.exponential(kappa * kA_factor, chains), 0.0)
        x_new = 1.0 - w ** 3
        if k >= burn:
            sF += x
            sA += xa
        x = x_new
    mF, mA = sF / (steps - burn), sA / (steps - burn)
    vals = {"dX": [], "xinF": []}
    for idx in np.array_split(np.arange(chains), batches):
        vals["dX"].append(mF[idx].mean() - mA[idx].mean())
        vals["xinF"].append(mF[idx].mean())
    return {k: (float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(batches))) for k, v in vals.items()}


# ========================================================================================================
# Studies: R1-R5 and the validations as functions of one configuration. ``run(cfg, data, only)`` returns
# the numbers the page states and, for the default configuration, the values of the independent check
# table. A break-table row is a ``Config`` with one defect, so a defect enters through an argument
# everywhere the quantity is used, post-processing included.

OXIDES = ("NiO", "CuO", "Mn3O4", "Fe2O3")
T12_POINTS = [(r, X, k) for r in (1, 2, 3)
              for X, k in ((0.0 if r < 3 else 0.1, 0.2), (0.3, 0.1), (0.5, 0.5))]  # row 3 needs X > 0
DXS = (0.2, 0.4, 0.6)  # Delta X_s of the headline, within the review's "about 0.2-0.6" (p. 264)
ASYM = ((0.5, 0.2), (0.2, 0.6))  # CHOSEN asymmetric loops (mu_F, mu_A)
MC_KAPPAS = (("0.08", 0.08), ("0.2", 0.2), ("0.3", 0.3), ("0.5", 0.5), ("0.7", 0.7))
SPLIT_Q = (0.7, 0.85, 1.0, 1.2, 1.4)  # CHOSEN kappa_A/kappa_F of the shrinking-core split scan
RO_PRINTED = {"NiO/Ni": "R_O_NiO", "CuO/Cu": "R_O_CuO", "Mn3O4/MnO": "R_O_Mn3O4", "Fe2O3/Fe3O4": "R_O_Fe2O3",
              "Co3O4/CoO": "R_O_Co3O4", "CuAl2O4/Cu·Al2O3": "R_O_CuAl2O4", "CuAlO2/Cu·Al2O3": "R_O_CuAlO2",
              "Fe2O3·Al2O3/FeAl2O4": "R_O_Fe2O3Al2O3", "CaSO4/CaS": "R_O_CaSO4", "Co3O4/Co": "R_O_Co3O4Co",
              "CoO/Co": "R_O_CoO", "CuO/Cu2O": "R_O_CuOCu2O", "Cu2O/Cu": "R_O_Cu2O",
              "CuAl2O4/CuAlO2": "R_O_CuAl2O4CuAlO2", "Fe2O3/FeO": "R_O_Fe2O3FeO", "Fe2TiO5/FeTiO3": "R_O_Fe2TiO5",
              "Mn2O3/MnO": "R_O_Mn2O3", "Mn2O3/Mn3O4": "R_O_Mn2O3Mn3O4", "NiAl2O4/Ni·Al2O3": "R_O_NiAl2O4"}


@dataclass(frozen=True)
class Config:
    """One configuration of the page; the defaults are the page, every other value is a break-table defect."""
    d_override: tuple = ()  # ((fuel, d), ...) replacing d = n + m/2 - p/2 of reaction (3)
    d_factor: float = 1.0  # multiplies d of every fuel
    M_O: float = None  # None: the printed 16 g/mol
    o_factor: float = 2.0  # the 2 of 2 d M_O in Eq. 4
    R_O_shift: float = 0.0  # added to each Fig. 4 R_O, in units of its last printed digit
    rule: str = "per_visit"  # Eq. 66 rule in the C4 quadrature and the Fig. 21 levels
    delta2: float = 3.0  # delta of Table 12 row 2 in Phi/delta
    laws: tuple = (2, 2)  # Table 12 rows of the closure in (FR, AR), C7 and C8
    fig24_bin: str = "mean"  # abscissa of a Fig. 24 bin: mean of its reads or its left edge
    fig24_law: int = 2  # Table 12 row of the Fig. 24 reading in both reactors
    fig24_allow: float = 0.004  # CHOSEN widening of the rounding corners of 32 kg/MWth, in Delta X_s (dash thickness)
    fig24_shift: float = 0.004  # shift of the dashed line in X_o,outAR for the rho-hat range (its dash thickness)
    fig21_err: float = 0.0025  # reading error of a Fig. 21 level read in Delta X_s (sidecar, line width)
    pbe_defect: str = None  # LoopPBE defect (pymrm route only)
    split_rho: float = 1.0  # rho weighting the AR in the split searches
    op_kA_factor: float = 1.0  # kappa_A = factor kappa in the transfer operator only
    op_weights: str = "exact"  # cell weights of the transfer operator
    mc_kA_factor: float = 1.0  # kappa_A = factor kappa in the Monte Carlo only
    cq_kA_factor: float = 1.0  # kappa_A = factor kappa in the continuing-core quadrature only
    cq_rule: str = "continuation"  # rule of the continuing core's closure (per_visit is a defect)
    cq_mc: tuple = (4000, 1500, 200, 40, 20261224)  # chains, visits, burn-in, batches, seed (CHOSEN)
    fv_levels: tuple = (800, 1600, 3200)
    sym_levels: tuple = (50, 200, 800, 3200)
    op_levels: tuple = (400, 800, 1600)
    mc: tuple = (4000, 6000, 300, 40, 20261221)  # chains, visits, burn-in, batches, seed (CHOSEN)
    cache: dict = field(default_factory=dict, compare=False, hash=False)


C0 = Config()


def _tables(data):
    return data["table2"], data["printed"]


# ----------------------------------------------------------------------------------------------- R1
def _flow_overlaps(pr, fuel, c, B):
    """Overlap of each printed flow's rounding interval with Table 2's window, with its half unit (C2)."""
    out = []
    for key, lo, hi in ((f"fuel_flow_{fuel}", c["n_lo"], c["n_hi"]),
                        (f"oxygen_flow_{fuel}", c["m_o_lo"], c["m_o_hi"])):
        p, half = pr[key]
        m = min(p + half, hi) - max(p - half, lo)  # overlap length: > 0 when consistent
        B[f"overlap_{key}"] = m
        out.append((m, half))
    return out


def _study_ro(pr, M_O, R_O, B):
    """Fig. 4 R_O against the formulas (M6), and Table 11's 14 wt% CuO row (M5)."""
    n_high, n_round, m_ro = 0, 0, []
    for couple, name in RO_PRINTED.items():
        comp = r_o(couple, M_O / pr["M_O"][0])
        p, half = pr[name]
        unit = 2 * half
        n_high += round((p - round(comp / unit) * unit) / unit) == 1
        n_round += round((p - round(comp / unit) * unit) / unit) == 0
        m_ro.append((0.5 - abs(comp / unit - round(comp / unit))) / 0.5)
        B[f"ro_{name}"] = comp
    B.update(m6_n_high=n_high, m6_n_round=n_round, m6_margin=min(m_ro), m6_n=len(RO_PRINTED),
             m5_roc=pr["table11_x_CuO"][0] / 100 * R_O["CuO"] * 100,
             m5_roc_NiO=60.0 * r_o("NiO/Ni", M_O / pr["M_O"][0]))  # 60 wt% NiO, Table 11 p. 260


def _record_fuel(fuel, c, B, CV):
    """Store one fuel's circulation results (C1-C3) and its check-table rows."""
    B.update({f"c1_lo_{fuel}": c["lo"], f"c1_hi_{fuel}": c["hi"], f"c1_width_{fuel}": c["width"],
              f"n_{fuel}": c["n"], f"mO_{fuel}": c["m_o"], f"roc_{fuel}": c["roc_pct"],
              f"mO_lo_{fuel}": c["m_o_lo"], f"mO_hi_{fuel}": c["m_o_hi"]})
    B.update({f"wt_{ox}_{fuel}": c["wt"][ox] for ox in OXIDES})
    CV.update({f"hess_{fuel}_abs_lo_kJmol": c["lo"], f"hess_{fuel}_abs_hi_kJmol": c["hi"],
               f"hess_{fuel}_window_width_kJmol": c["width"], f"Hc_{fuel}_NiO_row_kJmol": c["hc"],
               f"fuel_flow_{fuel}_molps_per_MW": c["n"], f"fuel_flow_{fuel}_corner_lo": c["n_lo"],
               f"fuel_flow_{fuel}_corner_hi": c["n_hi"], f"oxygen_flow_{fuel}_gps_per_MW": c["m_o"],
               f"oxygen_flow_{fuel}_corner_lo": c["m_o_lo"], f"oxygen_flow_{fuel}_corner_hi": c["m_o_hi"],
               f"ROC_min_{fuel}_percent": c["roc_pct"]})
    CV.update({f"min_wt_{ox}_{fuel}_percent": c["wt"][ox] for ox in OXIDES})


def _circ_inputs(cfg, pr):
    """M_O, Fig. 4's R_O and reaction (3)'s d per fuel, with the configuration's defects applied."""
    M_O = pr["M_O"][0] if cfg.M_O is None else cfg.M_O
    R_O = {ox: pr[f"R_O_{ox}"][0] + cfg.R_O_shift * 2 * pr[f"R_O_{ox}"][1] for ox in OXIDES}
    over = dict(cfg.d_override)
    return M_O, R_O, {fuel: over.get(fuel, stoich_d(fuel) * cfg.d_factor) for fuel in FUELS}


def _circ_counts(overlaps, rounds, wts):
    """Counts and margins of C2 (flows), C3 (0.4 % rounding) and C3 (2 wt%)."""
    return (sum(m > 0 for m, _ in overlaps), [abs(m) / half for m, half in overlaps],
            sum(r < 0 for r in rounds), [abs(r) for r in rounds],
            sum(v <= 0 for v in wts), [abs(v) for v in wts])


def study_circulation(cfg, data, B, CV):
    """Hess windows, flows, minimum R_OC and oxide contents (C1-C3)."""
    t2, pr = _tables(data)
    M_O, R_O, ds = _circ_inputs(cfg, pr)
    overlaps, rounds, wts = [], [], []
    for fuel in FUELS:
        d = ds[fuel]
        c = circulation(t2, fuel, d, M_O, cfg.o_factor, pr["riser_limit"][0], R_O)
        _record_fuel(fuel, c, B, CV)
        overlaps += _flow_overlaps(pr, fuel, c, B)
        rounds.append(abs(c["roc_pct"] - pr["roc_threshold"][0]) - pr["roc_threshold"][1])
        wts += [c["wt"][ox] - pr["wt_NiO_CuO"][0] for ox in ("NiO", "CuO")]
    n_ok, m_flow, n_round, m_round, n_wt, m_wt = _circ_counts(overlaps, rounds, wts)
    chain = pr["fuel_flow_CO"][0] * M_O  # the printed 3.53 mol/s times M_O
    p, half = pr["oxygen_flow_CO"]
    B.update(c2_n_ok=n_ok, c2_margin=min(m_flow), c2_chain=chain,
             c2_chain_margin=min(p + half - chain, chain - (p - half)),
             c3_n_round=n_round, c3_margin=min(m_round), c3_n_wt=n_wt, c3_wt_margin=min(m_wt),
             c2_n_flows=2 * len(FUELS), c3_n_fuels=len(FUELS), c3_n_pairs=2 * len(FUELS), t2_n_rows=len(t2),
             c2_mO_CO_lo=B["mO_lo_CO"], c2_mO_CO_hi=B["mO_hi_CO"])
    B.update({f"wt04_{ox}": pr["roc_threshold"][0] / R_O[ox] for ox in OXIDES})
    CV["oxygen_flow_CO_from_rounded_3p53"] = chain
    _study_ro(pr, M_O, R_O, B)
    CV["ROC_at_0p4pct_min_wt_NiO_percent"] = B["wt04_NiO"]


# ----------------------------------------------------------------------------------------------- R2
def study_table12(cfg, data, B, CV):
    """Table 12 against Eq. 66 at nine points (C4) and Phi/delta at a fresh inlet (C5)."""
    devs = []
    for r, X, k in T12_POINTS:
        P, dX = eq66_phi(r, X, k, cfg.rule)
        devs.append(closure_phi(r, X, dX) / P - 1.0)
        if cfg.rule == "per_visit":
            CV[f"t12_r{r}_X{X}_k{k}_Phi"], CV[f"t12_r{r}_X{X}_k{k}_dXs"] = P, dX
    B["c4_dev_max"] = max(abs(v) for v in devs)
    moved = [v for (r, X, _), v in zip(T12_POINTS, devs) if r > 1 and X > 0]  # where the rule matters
    B["c4_dev_lo"], B["c4_dev_hi"], B["c4_n_moved"] = min(moved), max(moved), len(moved)
    for r in (1, 2, 3):
        CV[f"t12_r{r}_delta_from_law"] = law_dF(r, 0.0)
    n_up, steps, top = 0, [], 0.0
    for dX in (0.5, 0.2, 0.1):
        tag = f"{dX}".replace(".", "p")
        B[f"c5_fresh_{tag}"] = closure_phi(2, 0.0, dX) / cfg.delta2
        CV[f"t12_r2_fresh_Phi_over_delta_dX{dX}"] = B[f"c5_fresh_{tag}"]
        ph = np.array([closure_phi(2, 1.0 - xo, dX) for xo in np.linspace(dX, 1.0, 22)[1:]]) / cfg.delta2
        n_up += int(np.sum(np.diff(ph) > 0))
        steps.append(float(np.min(np.abs(np.diff(ph)))))
        top = max(top, float(ph.max()))
    B.update(c5_n_up=n_up, c5_up_margin=min(steps), c5_max_over_delta=top)


def study_fig21(cfg, data, B, CV):
    """Fig. 21 reads against the level curves of Table 12 row 2 (C6)."""
    F = data["fig21"]
    dev, unreach = [], 0
    for Xo, L, dXd in F[:, :3]:
        pred = Xo if L == 0.0 else level_dX(2, L, Xo, cfg.rule)
        unreach += int(not np.isfinite(pred))
        dev.append(dXd - pred)
    dev = np.array(dev)
    ok = np.isfinite(dev)
    diag = F[:, 1] == 0.0
    lev = ok & ~diag
    gap = np.abs(np.abs(dev[lev]) - cfg.fig21_err) / cfg.fig21_err
    B.update(c6_n_within=int(np.sum(np.abs(dev[lev]) <= cfg.fig21_err)), c6_within_margin=float(gap.min()),
             c6_read_err=cfg.fig21_err)
    B.update(c6_maxdev=float(np.max(np.abs(dev[ok]))), c6_diagdev=float(np.max(np.abs(dev[diag]))),
             c6_n_reads=len(F), c6_n_unreach=unreach, c6_n_levels=int(np.sum(~diag)))
    iw = int(np.nanargmax(np.abs(dev)))
    CV.update(fig21_n_points_len=len(F), fig21_n_rows_len=len(np.unique(F[:, 0])),
              fig21_max_abs_dev_dXs=B["c6_maxdev"], fig21_mean_dev_dXs=float(np.mean(dev[ok])),
              fig21_diagonal_max_abs_dev=B["c6_diagdev"], fig21_worst_level=F[iw, 1], fig21_worst_Xo=F[iw, 0])
    for L in (2.9, 2.0, 1.0, 0.5):
        CV[f"fig21_level{L}_dXs_at_Xo0.95"] = level_dX(2, L, 0.95)
    B["fig21_dev"] = dev


# ----------------------------------------------------------------------------------------------- R3
# codehealth: allow params -- the configuration, dX and its label, and the two outputs
def _rule_penalties(cfg, dX, tag, B, CV):
    """Closure optimum and the 0.5 + dX/2 rule's penalty at rho 1/4 and 4 (C8); returns the optima."""
    xs = {}
    for rho in (0.25, 4.0):
        xo, mo = closure_opt(dX, rho, cfg.laws)
        pen = 100 * (closure_total(0.5 + dX / 2, dX, rho, cfg.laws) / mo - 1.0)
        xs[rho] = xo
        B[f"c8_pen_{tag}_rho{rho}"] = pen
        CV[f"closure_rho{rho}_dX{dX}_xopt"] = xo
        CV[f"closure_rho{rho}_dX{dX}_rule_penalty_percent"] = pen
    return xs


def study_closure(cfg, data, B, CV):
    """The optimum 0.5 + dX/2 as a symmetry identity (C7) and the rule's penalty at rho != 1 (C8)."""
    rule_dev, sum_dev, n_end = 0.0, 0.0, 0
    for dX in DXS:
        tag = f"{dX}".replace(".", "p")
        x1, m1 = closure_opt(dX, 1.0, cfg.laws)
        rule_dev = max(rule_dev, abs(x1 - (0.5 + dX / 2)))
        xs = _rule_penalties(cfg, dX, tag, B, CV)
        sum_dev = max(sum_dev, abs(xs[0.25] + xs[4.0] - (1.0 + dX)))
        rhos = np.geomspace(0.25, 4.0, 21)
        pens = [closure_total(0.5 + dX / 2, dX, r_, cfg.laws) / closure_opt(dX, r_, cfg.laws)[1] - 1
                for r_ in rhos]
        n_end += int(np.argmax(pens) in (0, len(rhos) - 1))
        if dX == 0.4:
            CV["closure_rho1_dX0.4_xopt"], CV["closure_rho1_dX0.4_mtot_tau_units"] = x1, m1
    B.update(c7_rule_dev=rule_dev, c7_sum_dev=sum_dev, c8_n_end=n_end)


def fig24_bins(line, how):
    """Means of the Fig. 24 dashed-line reads in 8 bins of width 0.1 from 0.2 (CHOSEN)."""
    edges = np.round(np.arange(0.2, 1.0001, 0.1), 10)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (line[:, 0] >= a) & (line[:, 0] < b)
        out.append((line[m, 0].mean() if how == "mean" else a, line[m, 1].mean()))
    return np.array(out)


def fig24_fit(bins, law):
    """rho = tau_ox/tau_red whose closure optimum follows the binned line: scan of log rho on [0.1, 10],
    then a bounded search between the neighbours of the best scan point. Returns rho, rms, rms at rho 1."""
    laws = (law, law)

    def sse(lr):
        return sum((closure_opt(d, math.exp(lr), laws)[0] - X) ** 2 for d, X in bins)

    lrs = np.linspace(math.log(0.1), math.log(10.0), 9)
    vals = [sse(v) for v in lrs]
    k = int(np.argmin(vals))
    res = minimize_scalar(sse, bounds=(lrs[max(k - 1, 0)], lrs[min(k + 1, 8)]), method="bounded",
                          options={"xatol": 1e-7})
    n = len(bins)
    return math.exp(res.x), math.sqrt(res.fun / n), math.sqrt(sse(0.0) / n)


def fig24_crossing(level, scale, rho, law):
    """Delta X_s at which the smallest closure total, scaled to ``scale`` kg/MWth at Delta X_s -> 0,
    reaches ``level``: (1 + rho)/delta is the closure total at Delta X_s -> 0 in tau_red units."""
    m0 = (1.0 + rho) / DELTA[law]
    res = find_roots(lambda d: scale * closure_opt(d, rho, (law, law))[1] / m0 - level, 0.01, 0.97,
                     n_scan=8)
    if len(res["roots"]) != 1:
        raise ValueError(f"{len(res['roots'])} crossings for level {level}")
    return res["roots"][0]


def _fig24_crossings(cfg, data, rho, law):
    """Level crossings of the closure at rho against the DIGITISED ones: rows (level, read, prediction,
    prediction at the two rounding corners of the printed 32, margin to the widened corners), count inside."""
    s32, half = data["printed"]["fig24_scale"]
    rows = []
    for L, dXd in zip(data["fig24_cross"][:, 0], data["fig24_cross"][:, 3]):
        p0, plo, phi = (fig24_crossing(L, s, rho, law) for s in (s32, s32 + half, s32 - half))
        m = min(dXd - (plo - cfg.fig24_allow), (phi + cfg.fig24_allow) - dXd)
        rows.append((L, dXd, p0, plo, phi, m))
    return rows, sum(r[-1] >= 0 for r in rows)


def study_fig24(cfg, data, B, CV):
    """READING of Fig. 24: rho from the dashed line (C9) and the level crossings (C10)."""
    line = data["fig24_line"]
    bins = fig24_bins(line, cfg.fig24_bin)
    rho, rms, rms1 = fig24_fit(bins, cfg.fig24_law)
    B.update(c9_rho=rho, c9_rms=rms, c9_rms_rho1=rms1, c9_n_bins=len(bins))
    # the line read one dash thickness lower and higher in X_o,outAR
    rhos = [fig24_fit(bins + np.array([0.0, sgn * cfg.fig24_shift]), cfg.fig24_law)[0] for sgn in (-1.0, 1.0)]
    B.update(c9_rho_lo=min(rhos), c9_rho_hi=max(rhos), c9_shift=cfg.fig24_shift)
    rows, n_in = _fig24_crossings(cfg, data, rho, cfg.fig24_law)
    margins = [r[-1] for r in rows]
    for L, dXd, p0, plo, phi, m in rows:
        CV.update({f"fig24_level{int(L)}_pred_dXs": p0, f"fig24_level{int(L)}_pred_dXs_corner32p5": plo,
                   f"fig24_level{int(L)}_pred_dXs_corner31p5": phi,
                   f"fig24_level{int(L)}_dev_digitised_minus_pred": dXd - p0})
    B.update(c10_n_in=n_in, c10_margin=min(margins), c10_rows=rows, c10_n=len(rows), c10_allow=cfg.fig24_allow)
    # the row 1 law in both reactors fits the line better and misses the crossings
    rho_r1, rms_r1, _ = fig24_fit(bins, 1)
    rows_r1, n_r1 = _fig24_crossings(cfg, data, rho_r1, 1)
    B.update(c9_rms_row1=rms_r1, c10_n_in_row1=n_r1, c10_miss_row1=-min(r[-1] for r in rows_r1),
             c10_margin_row1=min(abs(r[-1]) for r in rows_r1))
    CV.update(fig24_n_dash_points_len=len(line), fig24_n_bins_len=len(bins),
              fig24_rho_hat_reading=rho, fig24_rho_hat_rms_dev=rms, fig24_rho1_rms_dev=rms1)


# ----------------------------------------------------------------------------------------------- R4
def pbe(cfg, n, mu_F, mu_A):
    """pymrm loop solve, cached within one run."""
    key = ("pbe", cfg.pbe_defect, n, mu_F, mu_A)
    if key not in cfg.cache:
        cfg.cache[key] = LoopPBE(n, mu_F, mu_A, cfg.pbe_defect).solve()
    return cfg.cache[key]


# codehealth: allow params -- configuration, case, two residence times, quantity, exact values, output
def _fv_ladder(cfg, case, mf, ma, q, ex, B):
    """Observed order and Richardson value of one loop quantity on the pymrm ladder (C11)."""
    vals = [pbe(cfg, n, mf, ma)[q] for n in cfg.fv_levels]
    oo = observed_orders(lambda n: pbe(cfg, n, mf, ma)[q], cfg.fv_levels)
    rich = 2 * vals[-1] - vals[-2]  # Richardson with the theory order 1
    B[f"c11_order_{case}_{q}"] = float(oo["orders"][-1])
    B[f"c11_rich_{case}_{q}"] = abs(rich / ex[q] - 1.0)
    B[f"rich_{case}_{q}"] = rich
    B[f"ladder_{case}_{q}"] = vals


# codehealth: allow params -- the configuration, the case label, its two residence times and the two outputs
def _fv_case(cfg, case, mf, ma, B, CV):
    """One asymmetric loop: ladders of every quantity, exact values; returns the largest AR imbalance."""
    ex = loop_exact(mf, ma)
    for q in ("dX", "xinF", "P0", "ratio_FR", "ratio_AR"):
        _fv_ladder(cfg, case, mf, ma, q, ex, B)
    cons = max(abs(pbe(cfg, n, mf, ma)["norm_A"]) for n in cfg.fv_levels)
    B[f"exact_{case}"] = ex
    tag = f"loop1_mu{mf}_{ma}"
    CV.update({f"{tag}_{k}": ex[k] for k in ("dX", "xinF", "xinA", "P0", "P1", "ratio_FR", "ratio_AR")})
    return cons


def study_fv(cfg, data, B, CV):
    """pymrm loop against the exact solution on the asymmetric cases (C11, C12, C13)."""
    cons = 0.0
    for case, (mf, ma) in zip("AB", ASYM):
        cons = max(cons, _fv_case(cfg, case, mf, ma, B, CV))
    B["c12_cons_fv"] = cons
    B["c13_jensen_margin"] = min(min(B[f"exact_{c}"]["ratio_FR"], B[f"exact_{c}"]["ratio_AR"]) for c in "AB") - 1


def study_sym(cfg, data, B, CV):
    """Symmetric loop: pymrm companion (C11), conservation (C12) and the constant-rate headline (C14)."""
    gap, cons = 0.0, 0.0
    c = loop_sym_closed(0.25)
    for n in cfg.sym_levels:
        s = pbe(cfg, n, 0.25, 0.25)
        gap = max(gap, max(abs(s[q] / c[q] - 1.0) for q in ("dX", "xinF", "P0")))
        cons = max(cons, abs(s["norm_A"]))
    B.update(c11_sym_gap=gap, c12_cons_sym=cons, c12_cons=max(cons, B.get("c12_cons_fv", 0.0)))
    for mu in (0.3, 0.25):
        s = pbe(cfg, 200, mu, mu)
        CV.update({f"loop1_sym_mu{mu}_dXs": s["dX"], f"loop1_sym_mu{mu}_xinFR": s["xinF"],
                   f"loop1_sym_mu{mu}_P0": s["P0"]})
    route_gap = 0.0
    for dX in DXS:
        mu = dX / (1.0 - dX)
        s, e, cl = pbe(cfg, 200, mu, mu), loop_exact(mu, mu), ratio_sym_closed(dX)
        B[f"c14_ratio_{dX}".replace(".", "p")] = s["ratio_FR"]
        route_gap = max(route_gap, abs(s["ratio_FR"] / cl - 1), abs(e["ratio_FR"] / cl - 1))
    B["c14_route_gap"] = route_gap
    for dX in (0.18, 0.2, 0.4, 0.6):
        CV[f"loop1_sym_dX{dX}_Phi_closure"] = closure_phi(1, 1.0 - (0.5 + dX / 2), dX)
        CV[f"loop1_sym_dX{dX}_inventory_ratio"] = ratio_sym_closed(dX)
    # closed form: bounded search for the largest ratio over Delta X_s in [0.05, 0.9]
    mx = minimize_scalar(lambda d: -ratio_sym_closed(d), bounds=(0.05, 0.9), method="bounded",
                         options={"xatol": 1e-12})
    CV["loop1_sym_ratio_max"], CV["loop1_sym_ratio_argmax_dXs"] = -mx.fun, mx.x
    # pymrm route: the same search over mu (Delta X_s 0.05 to 0.9), and the smallest ratio on 0.2-0.6
    def neg(mu):
        return -pbe(cfg, 200, mu, mu)["ratio_FR"]
    res = minimize_scalar(neg, bounds=(0.05 / 0.95, 9.0), method="bounded", options={"xatol": 1e-12})
    s = pbe(cfg, 200, res.x, res.x)
    B["c14_max"], B["c14_argmax_dX"] = s["ratio_FR"], s["dX"]
    # the smallest ratio on Delta X_s 0.2 to 0.6: the ratio has one interior maximum there (scan), so the
    # smaller of the two ends is the minimum
    dxs = np.linspace(DXS[0], DXS[-1], SCAN_N)
    _one_interior_max([ratio_sym_closed(d) for d in dxs], "constant-rate ratio")
    ends = [pbe(cfg, 200, d / (1.0 - d), d / (1.0 - d)) for d in (DXS[0], DXS[-1])]
    B["c14_min"] = min(e["ratio_FR"] for e in ends)
    B["c14_argmin_dX"] = min(ends, key=lambda e: e["ratio_FR"])["dX"]
    B["h_cr_min_pct"], B["h_cr_max_pct"] = 100 * (B["c14_min"] - 1), 100 * (B["c14_max"] - 1)


def study_split(cfg, data, B, CV):
    """The constant-rate loop's own best split at fixed Delta X_s is the symmetric one (C14)."""
    dev = 0.0
    for dX in (0.2, 0.4):
        mf, tot = loop_min_total(dX, cfg.split_rho)
        mus = dX / (1.0 - dX)
        dev = max(dev, abs(mf / mus - 1.0))
        B[f"split_total_{dX}"] = tot
        CV.update({f"loop1_min_total_dX{dX}_symmetric": 2 * mus / dX, f"loop1_min_total_dX{dX}_argmin_muF": mf,
                   f"loop1_min_total_dX{dX}_search_value": tot})
    B["c14_split_dev"] = dev


# ----------------------------------------------------------------------------------------------- R5
SCAN_N = 25  # points of the scan that shows one interior maximum


def _one_interior_max(vals, what):
    """Raise unless successive differences of vals change sign exactly once, from rising to falling."""
    d = np.diff(np.asarray(vals, dtype=float))
    flips = int(np.sum(np.sign(d[1:]) != np.sign(d[:-1])))
    rises_first = d[0] > 0 and d[-1] < 0
    if flips != 1 or not rises_first:
        raise ValueError(f"{what}: not one interior maximum on the scan ({flips} sign changes)")
def op(cfg, n, kappa, r=2):
    """Transfer-operator loop with kappa_F = kappa, cached within one run."""
    key = ("op", cfg.op_kA_factor, cfg.op_weights, r, n, kappa)
    if key not in cfg.cache:
        cfg.cache[key] = transfer_loop(r, n, kappa, kappa * cfg.op_kA_factor, cfg.op_weights)
    return cfg.cache[key]


def kappa_at(cfg, dX, n):
    """kappa at which the symmetric shrinking-core loop has the given Delta X_s (one root)."""
    res = find_roots(lambda k: op(cfg, n, k)["dX"] - dX, 0.01, 5.0, n_scan=12, log=True, xtol=1e-12)
    if len(res["roots"]) != 1:
        raise ValueError(f"{len(res['roots'])} roots for kappa at dX {dX}")
    return res["roots"][0]


def _operator_kappas(cfg, n0):
    """The kappas of the headline Delta X_s, of the largest ratio and of the MC comparison; computed once
    in the baseline run and reused by every break row."""
    base = C0.cache.get("kappas") if cfg is not C0 else None
    if base is not None:
        return base
    kap = {f"at_dX{d}": kappa_at(cfg, d, n0) for d in DXS}
    res = minimize_scalar(lambda k: -op(cfg, n0, k)["ratio"], bounds=(kap["at_dX0.2"], kap["at_dX0.6"]),
                          method="bounded", options={"xatol": 1e-9})
    kap["at_argmax"] = float(res.x)
    kap.update(dict(MC_KAPPAS))
    if cfg is C0:
        C0.cache["kappas"] = kap
    return kap


# codehealth: allow params -- the configuration, the kappa and its label, the finest grid and the two outputs
def _operator_values(cfg, tag, k, nf, B, CV):
    """Operator values at one kappa on the finest grid; returns the ladder gap N800-N1600 for the
    headline kappas and 0 for the fixed MC kappas."""
    v = {n: op(cfg, n, k) for n in cfg.op_levels}
    for q in ("dX", "xinF", "Phi", "ratio"):
        CV[f"loop2_sym_kappa{tag}_{q}_MC"] = v[nf][q]
        B[f"op_{tag}_{q}"] = v[nf][q]
    if tag.replace(".", "").isdigit():
        return 0.0
    return max(abs(v[nf][q] / v[cfg.op_levels[-2]][q] - 1) for q in ("dX", "ratio"))


def _mc_row_margin(cvt, row, value):
    """(rtol - relative deviation)/rtol of a value against a Monte Carlo check row; >= 0 inside."""
    ref, rt = cvt[row]
    return (rt - abs(value / ref - 1.0)) / rt


def study_operator(cfg, data, B, CV):
    """Shrinking-core loop by the transfer operator: headline, ladder, companion (C15)."""
    n0, nf = cfg.op_levels[0], cfg.op_levels[-1]
    kap = _operator_kappas(cfg, n0)
    B["kappas"] = kap
    ks = np.linspace(kap["at_dX0.2"], kap["at_dX0.6"], SCAN_N)
    _one_interior_max([op(cfg, n0, float(k))["ratio"] for k in ks], "shrinking-core ratio")
    B["c15_scan_n"] = SCAN_N
    B["c15_ladder_gap"] = max(_operator_values(cfg, tag, k, nf, B, CV) for tag, k in kap.items())
    # the ratio has one interior maximum, so the smallest ratio is the smaller of the two ends
    B["h_scm_min_pct"] = 100 * (min(B["op_at_dX0.2_ratio"], B["op_at_dX0.6_ratio"]) - 1)
    B["h_scm_max_pct"] = 100 * (B["op_at_argmax_ratio"] - 1)
    cvt = data["check"]
    marg = []
    for tag in kap:
        marg += [_mc_row_margin(cvt, f"loop2_sym_kappa{tag}_{q}_MC", B[f"op_{tag}_{q}"])
                 for q in ("dX", "xinF", "Phi", "ratio")]
    n_in = sum(m >= 0 for m in marg)
    B.update(c15_n_in=n_in, c15_n_rows=len(marg), c15_margin=min(marg))
    B["c15_companion"] = abs(op(cfg, n0, 0.25, r=1)["dX"] / loop_sym_closed(0.25)["dX"] - 1.0)


def _split_dX(cfg, n0, k, q):
    """Delta X_s of the shrinking-core loop at kappa_F = k, kappa_A = q k, cached within one run."""
    key = ("split", cfg.op_weights, n0, k, q)
    if key not in cfg.cache:
        cfg.cache[key] = transfer_loop(2, n0, k, q * k, cfg.op_weights)["dX"]
    return cfg.cache[key]


def _split_kappa(cfg, n0, q):
    """kappa_F at which the loop with split q has Delta X_s = 0.4 (one root)."""
    res = find_roots(lambda k: _split_dX(cfg, n0, k, q) - 0.4, 0.01, 5.0, n_scan=12, log=True, xtol=1e-12)
    if len(res["roots"]) != 1:
        raise ValueError(f"{len(res['roots'])} roots at q {q}")
    return res["roots"][0]


def study_op_split(cfg, data, B, CV):
    """Shrinking-core loop: total inventory over the split q = kappa_A/kappa_F at Delta X_s = 0.4 (C15)."""
    n0 = cfg.op_levels[0]
    tots = []
    for q in SPLIT_Q:
        k = _split_kappa(cfg, n0, q)
        tots.append((k + cfg.split_rho * q * k) / 0.4)
    tots = np.array(tots)
    i = int(np.argmin(tots))
    srt = np.sort(tots)
    B.update(c15_split_q=SPLIT_Q[i], c15_split_margin=(srt[1] - srt[0]) / srt[0], c15_split_totals=tots,
             c15_split_q1=tots[SPLIT_Q.index(1.0)])


def study_mc(cfg, data, B, CV):
    """Monte Carlo second route at the operator's kappas, against the check table's MC rows (C15)."""
    chains, steps, burn, batches, seed = cfg.mc
    kap = C0.cache["kappas"]
    n_in, marg, se_max = 0, [], 0.0
    for tag, k in kap.items():
        res = mc_loop(2, k, chains, steps, burn, batches, seed, cfg.mc_kA_factor)
        for q, (val, se) in res.items():
            ref, rt = data["check"][f"loop2_sym_kappa{tag}_{q}_MC"]
            m = rt - abs(val / ref - 1.0)
            n_in += m >= 0
            marg.append(m / rt)
            B[f"mc_{tag}_{q}"] = (val, se)
            se_max = max(se_max, se / abs(val))
    B.update(c15_mc_n_in=n_in, c15_mc_n_rows=len(marg), c15_mc_margin=min(marg), mc_se_max=se_max)


STUDIES = {"circ": study_circulation, "t12": study_table12, "fig21": study_fig21, "closure": study_closure,
           "fig24": study_fig24, "fv": study_fv, "sym": study_sym, "split": study_split,
           "op": study_operator, "op_split": study_op_split, "mc": study_mc}


def study_continuing(cfg, data, B, CV):
    """Shrinking core that continues on its own curve: the three inventory factors, the quadrature against the
    constant-rate exact loop and against a Monte Carlo of the same loop (K1)."""
    for dX in DXS:
        tag = f"{dX:.1f}".replace(".", "p")
        r = scm_continuing_loop(dX, cfg.cq_kA_factor, cfg.cq_rule)
        for name, f in (("dist", "f_dist"), ("rule", "f_rule"), ("tot", "f_total")):
            B[f"cq_{name}_pct_{tag}"] = 100 * (r[f] - 1)
        if dX == DXS[-1]:
            mc = mc_continuing_scm(r["kappa"], *cfg.cq_mc)
            B["cq_mc_gap"] = abs(mc["dX"][0] - dX) / dX
            B["cq_mc_se"] = mc["dX"][1] / dX
    mF, mA = ASYM[0]
    one = lambda x, y: 1.0
    q = loop_quadrature(one, one, mF, mA * cfg.cq_kA_factor)
    B["cq_const_gap"] = abs(q["dX"] / loop_exact(mF, mA)["dX"] - 1.0)


STUDIES["cont"] = study_continuing


def run(cfg, data, only=None, times=None):
    """Run the selected studies (all by default) under ``cfg``; returns (results, check values)."""
    B, CV = {}, {}
    for name, f in STUDIES.items():
        if only is None or name in only:
            t = time.time()
            f(cfg, data, B, CV)
            if times is not None:
                times[name] = time.time() - t
    return B, CV


def half_unit(text):
    """Half a unit of the last printed digit of ``text``."""
    s = str(text).strip()
    return 0.5 * 10.0 ** -(len(s.split(".")[1]) if "." in s else 0)


# codehealth: allow params -- the six data files of the page, one argument each
def prepare_data(table2, printed, fig21, fig24_line, fig24_cross, check):
    """Convert the loaded tables (pandas DataFrames, Table 2 and the printed values read as text) into the
    structures the studies use; no file is read here."""
    t2 = {row["couple"]: {c: (float(row[c]), half_unit(row[c])) for c in ("CH4", "H2", "CO", "C", "O2")}
          for _, row in table2.iterrows()}
    pr = {row["name"]: (float(row["value"]), half_unit(row["printed"])) for _, row in printed.iterrows()}
    pr["roc_threshold"] = (pr["roc_threshold"][0], 0.05)  # rounds to 0.4 at one decimal
    cv = {row["name"]: (float(row["value"]), float(row["rtol"])) for _, row in check.iterrows()}
    return dict(table2=t2, printed=pr, fig21=fig21.to_numpy(float), fig24_line=fig24_line.to_numpy(float),
                fig24_cross=fig24_cross.to_numpy(float), check=cv)

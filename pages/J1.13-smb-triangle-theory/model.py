"""Model functions of page J1.13: the complete-separation triangle of a four-section countercurrent adsorber.

Source: G. Storti, M. Mazzotti, M. Morbidelli and S. Carra, "Robust Design of Binary Countercurrent
Adsorption Separation Processes", AIChE J. 39 (1993) 471-492 (journal pages cited; PDF page = page - 470).

Four groups of functions:

- the region (pp. 475-481): Eq. 14, the implicit conditions Eqs. 39-42 and 60-64, the explicit boundaries
  Eqs. 65-69 and the vertices Eqs. 70-78, as printed;
- the purities outside the region: the tangency capacities g* and h* and the closed-form equilibrium purities
  per zone. These are the PAGE's derivation; the paper prints no formula for them and refers to Storti et al.
  (1989) for the calculation outside the region (p. 481). That paper was not read, so whether it has the closed
  forms is not known;
- the staged true moving bed (``StagedTMB``): first-order upwind finite volumes of the steady Eq. 1 with zero
  dispersion, which is the countercurrent cascade of N equilibrium stages per section (CHOSEN, not the paper's
  model), with the 16 node values as external unknowns, solved with pymrm's newton as one sparse system;
- an equilibrium-dispersive route (``ed_purities``) by scipy's solve_bvp, a third, independent route.

The studies at the end (``Config``, ``run``) compute every number the page states from one configuration, so a
break-table defect is one argument. No plotting and no data loading here; the notebook passes the data in.
"""

import itertools
import math
import time
from dataclasses import dataclass, field, replace
from fractions import Fraction

import numpy as np
from scipy.integrate import solve_bvp
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse import block_array, csc_array, bsr_array

from pymrm import construct_convflux_upwind, construct_div, newton
from pymrm.checks import check_jacobian, find_roots, observed_orders

# Printed systems (captions of Figs. 8, 9, 14 and Table 2): (K_A, K_B, K_D, y_A^F, y_B^F)
SYSTEMS = {"fig8": (2.67, 1.0, 2.21, 0.5, 0.5), "fig9": (5.71, 1.0, 1.9, 0.3, 0.7),
           "fig14": (1.95, 1.0, 1.50, 0.49, 0.51)}
CAPTION_OMEGA = {"fig8": ((2.67, 1.0, 0.5, 0.5), "1.46"), "fig9": ((5.71, 1.0, 0.3, 0.7), "2.37"),
                 "fig14": ((1.95, 1.0, 0.49, 0.51), "1.33"), "fig13b_yA0.6": ((2.67, 1.0, 0.6, 0.4), "1.33"),
                 "fig13c_yA0.4": ((2.67, 1.0, 0.4, 0.6), "1.60")}
HALF = (0.005, 0.005, 0.005, 0.0005, 0.0005)  # half units of K_A, K_D, y_A^F, m2, m3 (K_B = 1 exact, CHOSEN)


# ---------------------------------------------------------------------------------------------------- region
def omega_F(KA, KB, yA, yB):
    """Eq. 14 (p. 475): Omega_F = K_A K_B / (K_A y_A^F + K_B y_B^F), feed free of desorbent."""
    return KA * KB / (KA * yA + KB * yB)


def conds(m2, m3, P, b2_sign=1.0):
    """The five implicit conditions of Eqs. 60-64 with the coefficients of Eqs. 39-42 (pp. 478, 480).

    Parameters
    ----------
    m2, m3 : float or ndarray
        Flow rate ratios of sections 2 and 3.
    P : tuple
        (K_A, K_B, K_D, y_A^F, y_B^F).
    b2_sign : float
        Sign of the y_A^F term in b2 (Eq. 41); -1 is a break-table defect.

    Returns
    -------
    dict
        e60 ... e64; complete separation is all five > 0. A negative discriminant enters the square roots as 0,
        which leaves the test unchanged because e62 or e63 is then negative.
    """
    KA, KB, KD, yA, yB = P
    a = m3 - m2
    b1 = KB + KD * m3 - (KD - KB) * yB * a
    c1 = KB * KD * m3
    b2 = KA + KD * m2 - b2_sign * (KA - KD) * yA * a
    c2 = KA * KD * m2
    d1, d2 = b1 * b1 - 4 * c1, b2 * b2 - 4 * c2
    s1, s2 = np.sqrt(np.maximum(d1, 0.0)), np.sqrt(np.maximum(d2, 0.0))
    return {"e60": (b2 - s2) - (b1 - s1), "e61": (b2 + s2) - (b1 + s1), "e62": d2, "e63": d1, "e64": a}


def implicit_inside(m2, m3, P, b2_sign=1.0):
    """True where all five conditions of Eqs. 60-64 hold strictly."""
    e = conds(m2, m3, P, b2_sign)
    return (e["e60"] > 0) & (e["e61"] > 0) & (e["e62"] > 0) & (e["e63"] > 0) & (e["e64"] > 0)


def vertices(P, feed_swap=False):
    """Points A, B, D, W, U (Eqs. 70-74) and Q, R or S, T (Eqs. 75-78), p. 481.

    ``feed_swap`` computes Omega_F with y_A^F and y_B^F exchanged (a break-table defect).
    """
    KA, KB, KD, yA, yB = P
    W = omega_F(KA, KB, yB, yA) if feed_swap else omega_F(KA, KB, yA, yB)
    v = {"A": (KA / KD, KA / KD), "B": (KB / KD, KB / KD), "D": (W / KD, W / KD), "W": (W / KA, W / KB),
         "U": (1.0, 1.0)}
    if W < KD:
        v["Q"] = (KD / KA, (W * (KA - KB) - KD * (W - KB)) / (KB * (KA - W)))
        v["R"] = (W * (KD * (KA - KB) - W * (KA - KD)) / (KA * KD * (KD - KB)), W * W / (KB * KD))
    else:
        v["S"] = ((W * (KA - KB) - KD * (KA - W)) / (KA * (W - KB)), KD / KB)
        v["T"] = (W * W / (KA * KD), W * (KD * (KA - KB) - W * (KD - KB)) / (KB * KD * (KA - KD)))
    return v


# which conditions vanish at each vertex (derived by the page from Eqs. 60-64; the paper names the equations
# each boundary comes from, p. 480-481)
VANISH = {"W": ("e60", "e61"), "Q": ("e61", "e62"), "R": ("e60", "e63"), "S": ("e60", "e63"), "T": ("e61", "e62")}


def explicit_inside(m2, m3, P, swap_y=False):
    """The region bounded by Eqs. 65-69 between the vertices of Eqs. 70-78 (pp. 480-481).

    For Omega_F < K_D: left boundary line WR (Eq. 65) above R, curve RB (Eq. 68) below it; upper boundary line WQ
    (Eq. 66) left of Q, curve QA (Eq. 67) right of it. For Omega_F > K_D the lines exchange roles (WS is Eq. 66, WT is
    Eq. 65) and S, T replace R, Q. Diagonal Eq. 69.
    ``swap_y`` exchanges y_A^F and y_B^F in Eqs. 66-68 (a break-table defect).
    """
    KA, KB, KD, yA, yB = P
    W = omega_F(KA, KB, yA, yB)
    ya, yb = (yB, yA) if swap_y else (yA, yB)
    v = vertices(P)
    lo, up = ("R", "Q") if W < KD else ("S", "T")
    m2_65 = (W * (KA - KB) - KB * (KA - KD) * m3) / (KA * (KD - KB))
    m3_66 = (1.0 - yb * m2) / ya
    m3_67 = m2 + (math.sqrt(KA) - np.sqrt(KD * np.maximum(m2, 0.0))) ** 2 / (ya * (KA - KD))
    m2_68 = m3 - (math.sqrt(KB) - np.sqrt(KD * np.maximum(m3, 0.0))) ** 2 / (yb * (KD - KB))
    # Omega_F < K_D: WR is Eq. 65 and WQ is Eq. 66; Omega_F > K_D: WS is Eq. 66 and WT is Eq. 65 (p. 480-481)
    m2_66 = (1.0 - ya * m3) / yb
    m3_65 = (W * (KA - KB) - KA * (KD - KB) * m2) / (KB * (KA - KD))
    left_line, up_line = (m2_65, m3_66) if W < KD else (m2_66, m3_65)
    left = np.where(m3 >= v[lo][1], m2 >= left_line, (m3 >= v["B"][1]) & (m2 >= m2_68))
    upper = np.where(m2 <= v[up][0], m3 <= up_line, (m2 <= v["A"][0]) & (m3 <= m3_67))
    return (m3 > m2) & left & upper


def round_half_up(x, places=2):
    """Round a float half up in exact rational arithmetic (fractions.Fraction); returns the decimal string."""
    q = Fraction(x) * 10 ** places
    n = math.floor(q + Fraction(1, 2))
    return f"{n / 10 ** places:.{places}f}"


def caption_check(feed_swap=False):
    """C1: Eq. 14 rounded half up to the printed decimals against the five printed Omega_F.

    Returns (rows, n_match, margin) with margin the smallest distance of an unrounded value to its rounding edge.
    """
    rows, margin = [], np.inf
    for key, ((KA, KB, yA, yB), printed) in CAPTION_OMEGA.items():
        w = omega_F(KA, KB, yB, yA) if feed_swap else omega_F(KA, KB, yA, yB)
        r = round_half_up(w, 2)
        edge = abs((w * 100) % 1.0 - 0.5) / 100  # distance to the nearest x.xx5
        margin = min(margin, edge)
        rows.append((key, w, r, printed, r == printed))
    return rows, sum(r[-1] for r in rows), margin


# ---------------------------------------------------------------------------------------- closed forms (page's)
def gstar(m3, P, swap_K=False):
    """Largest net upward B flux in section 3 with no A (page's derivation): (sqrt(K_D m3) - sqrt K_B)^2/(K_D - K_B).

    Holds for K_B/K_D < m3 < K_D/K_B, where the maximum lies between y = 0 and y = 1; for m3 <= K_B/K_D the largest
    upward flux is 0 (at y = 0), not this value. Eq. 68 is exactly (m3 - m2) y_B^F = g*(m3). ``swap_K`` exchanges K_B and K_D (a break-table defect).
    """
    KA, KB, KD, yA, yB = P
    if swap_K:
        KB, KD = KD, KB
    return (math.sqrt(KD * m3) - math.sqrt(KB)) ** 2 / (KD - KB)


def hstar(m2, P, swap_K=False):
    """Largest A flux section 2 carries down with the solid (page's derivation): (sqrt K_A - sqrt(K_D m2))^2/(K_A - K_D).

    Holds for K_D/K_A < m2 < K_A/K_D; for m2 >= K_A/K_D the largest downward flux is 0, not this value. Eq. 67 is exactly (m3 - m2) y_A^F = h*(m2). ``swap_K`` exchanges K_A and K_D (a break-table defect).
    """
    KA, KB, KD, yA, yB = P
    if swap_K:
        KA, KD = KD, KA
    return (math.sqrt(KA) - math.sqrt(KD * m2)) ** 2 / (KA - KD)


def regenerating(m1, m4, P, m4_low):
    """Table 1 (p. 477): sections 1 and 4 regenerate for m1 > K_A/K_D and m4_low < m4 < K_B/K_D."""
    KA, KB, KD, _, _ = P
    return m1 > KA / KD and m4_low < m4 < KB / KD


def et_zone(m2, m3, P, b2_sign=1.0, limits=True):
    """Zone of (m2, m3): 'inside', 'feed', 'RB', 'QA', or None where the page derives no closed form.

    RB: below R (S) with e63 < 0 < e62 (raffinate pure, B in excess of g* leaves with the extract);
    QA: right of Q (T) with e62 < 0 < e63 (extract pure); feed: m2 < Omega_F/K_A and m3 > Omega_F/K_B.
    RB needs m3 > K_B/K_D and QA needs m2 < K_A/K_D: beyond these limits the largest flux of ``gstar`` (``hstar``)
    is 0, all B (all A) leaves with the other product, and the zone is None. ``limits=False`` leaves the two limits
    out (a break-table defect).
    """
    if bool(implicit_inside(m2, m3, P, b2_sign)):
        return "inside"
    KA, KB, KD, yA, yB = P
    W = omega_F(KA, KB, yA, yB)
    if m2 < W / KA and m3 > W / KB:
        return "feed"
    v = vertices(P)
    lo, up = ("R", "Q") if W < KD else ("S", "T")
    e = conds(m2, m3, P, b2_sign)
    a = m3 - m2
    if e["e63"] < 0 < e["e62"] and m3 < v[lo][1] and a > 0 and a * yB > gstar(m3, P) \
            and (m3 > KB / KD or not limits):
        return "RB"
    if e["e62"] < 0 < e["e63"] and m2 > v[up][0] and a > 0 and a * yA > hstar(m2, P) \
            and (m2 < KA / KD or not limits):
        return "QA"
    return None


def et_purities(m2, m3, P, m1, m4, m4_low, swap_K=False, theta_swap=False, limits=True):
    """Equilibrium-theory purities (%) outside and inside the region: the PAGE's closed forms, not the paper's.

    Valid only with sections 1 and 4 regenerating and in the zones of ``et_zone``; raises ValueError elsewhere.
    ``theta_swap`` computes theta^F of the feed zone from the exchanged feed, ``limits=False`` drops the limits of
    ``et_zone`` (break-table defects).

    Returns
    -------
    tuple
        (P_E, P_R, zone).
    """
    if not regenerating(m1, m4, P, m4_low):
        raise ValueError("sections 1 and 4 do not regenerate (Table 1): no closed form")
    zone = et_zone(m2, m3, P, limits=limits)
    KA, KB, KD, yA, yB = P
    a = m3 - m2
    s = yA + yB
    if zone == "inside":
        return 100.0, 100.0, zone
    if zone == "RB":
        return 100 * a * yA / (a * s - gstar(m3, P, swap_K)), 100.0, zone
    if zone == "QA":
        return 100.0, 100 * a * yB / (a * s - hstar(m2, P, swap_K)), zone
    if zone == "feed":
        fa, fb = (yB, yA) if theta_swap else (yA, yB)
        S = KA * fa + KB * fb
        tA, tB = KA * fa / S, KB * fb / S
        return (100 * (tA - m2 * yA) / (tA + tB - m2 * (yA + yB)),
                100 * (m3 * yB - tB) / (m3 * (yA + yB) - tA - tB), zone)
    raise ValueError(f"no closed form at m2 = {m2}, m3 = {m3} (between the zones or beyond their limits)")


# --------------------------------------------------------------------------------------- staged true moving bed
def theta(y, K, drop_S=False):
    """Eq. 8 (p. 473) for A and B: theta_i = K_i y_i / (K_A y_A + K_B y_B + K_D y_D), y_D = 1 - y_A - y_B.

    ``y`` has shape (..., 2); ``K`` = (K_A, K_B, K_D). Returns theta (..., 2) and dtheta/dy (..., 2, 2).
    """
    KA, KB, KD = K
    Kv = np.array([KA, KB])
    S = KD + (KA - KD) * y[..., 0] + (KB - KD) * y[..., 1]
    th = Kv * y / S[..., None]
    dS = np.array([KA - KD, KB - KD])
    J = (np.eye(2) * Kv)[None] / S[..., None, None]
    if not drop_S:  # drop_S: the derivative of the denominator left out (a break-table defect)
        J = J - (th[..., :, None] * dS[None, None, :]) / S[..., None, None]
    return th, J


class StagedTMB:
    """Steady four-section true moving bed with N equilibrium stages per section (CHOSEN; not the paper's model).

    Per section j, x in [0, 1], unknowns y (N, 2) = (y_A, y_B). The fluid moves in +x with velocity m_j, the solid
    in -x with velocity 1 carrying theta(y) (Eq. 1 at steady state, zero dispersion). First-order upwind finite
    volumes give m_j (y_k - y_k-1) = theta(y_k+1) - theta(y_k): the countercurrent cascade of N equilibrium stages.
    Fluid and solid are two operators (``construct_convflux_upwind``), each with its inlet value as an external
    unknown (``shapes_d``, d = 1) and ``{"outflow": True}`` at its outlet; ``construct_div`` with nu = 0 (Cartesian).
    The 16 node unknowns (fluid and solid inlet of each section) close with 16 node rows, the page's TMB reading
    of Eqs. 19-30: m1 y_in,1 = m4 y_out,4 (desorbent free of A and B), y_in,2 = y_out,1 (extract withdrawn at that
    composition), m3 y_in,3 = m2 y_out,2 + (m3 - m2) y^F, y_in,4 = y_out,3, and theta_in,j = theta_out,j+1 (section 4
    receives section 1's). Outlet values are the outlet face fluxes divided by the velocity. One sparse Newton system
    of 8N + 16 unknowns with the analytic Jacobian.

    Parameters
    ----------
    N : int
        Cells (stages) per section.
    K : tuple
        (K_A, K_B, K_D).
    defect : str or None
        Break-table defects, pymrm route only: ``"feed_node_m3"`` writes m3 y_out,2 for the recycled stream in
        the feed node; ``"feed_yF"`` feeds y_A^F + 0.01, y_B^F - 0.01 in the feed node; ``"velocity"`` uses m3 (1 + 0.2 N^-1/2) in
        the section-3 cells (the nodes keep m3).
    """

    def __init__(self, N, K, defect=None):
        self.N, self.K, self.defect = N, K, defect
        x_f = np.linspace(0.0, 1.0, N + 1)
        n2 = 2 * N
        # fluid, unit velocity (scaled by m_j in the residual): inlet x = 0 is the node value through shapes_d
        # (d = 1 is a coefficient on the external vector), outlet x = 1 is a pure outflow face
        cf, cf_in, _ = construct_convflux_upwind((N, 2), x_f, bc=({"a": 0, "b": 1, "d": 1}, {"outflow": True}),
                                                 v=1.0, shapes_d=((1, 2), None))
        # solid, velocity -1: it enters at x = 1 with the node value theta_in, leaves at x = 0 (outflow face)
        cs, _, cs_in = construct_convflux_upwind((N, 2), x_f, bc=({"outflow": True}, {"a": 0, "b": 1, "d": 1}),
                                                 v=-1.0, shapes_d=(None, (1, 2)))
        div = construct_div((N, 2), x_f, nu=0)  # nu = 0: Cartesian, x is the section coordinate
        self.Af, self.af_in = div @ cf, div @ cf_in
        self.As, self.as_in = div @ cs, div @ cs_in
        self.Ef = cf[[n2, n2 + 1], :]  # flux through the outlet face x = 1 (unit velocity): y_out
        self.Es = cs[[0, 1], :]  # flux through x = 0 (velocity -1): -theta_out
        self._bidx, self._bptr = np.arange(N), np.arange(N + 1)  # one 2 x 2 block per cell
        self.n = 8 * N + 16
        self.jac_defect = False  # break-table defect of the checked Jacobian only (see ``theta``)

    def split(self, z):
        N2 = 2 * self.N
        y = [z[j * N2:(j + 1) * N2].reshape(self.N, 2) for j in range(4)]
        yin = z[4 * N2:4 * N2 + 8].reshape(4, 2)
        thin = z[4 * N2 + 8:].reshape(4, 2)
        return y, yin, thin

    def _dth(self, J):
        # block diagonal of the N pointwise 2 x 2 blocks d theta / d y of one section
        return bsr_array((J, self._bidx, self._bptr), shape=(2 * self.N, 2 * self.N))

    def fun(self, z, m, yF):
        """Residual and Jacobian at the flat state z for flow rate ratios m = (m1, ..., m4)."""
        y, yin, thin = self.split(z)
        out = []
        th, dth, yout, thout = [], [], [], []
        for j in range(4):
            t, J = theta(y[j], self.K, self.jac_defect)
            th.append(t.ravel())
            dth.append(self._dth(J))
            yout.append(self.Ef @ y[j].ravel())
            thout.append(-(self.Es @ t.ravel()))
        mc = list(m)
        if self.defect == "velocity":  # section-3 cell velocity m3 (1 + N^-1/2); the nodes keep m3
            mc[2] = m[2] * (1.0 + 0.2 * self.N ** -0.5)
        for j in range(4):
            out.append(mc[j] * (self.Af @ y[j].ravel() + self.af_in @ yin[j])
                       + self.As @ th[j] + self.as_in @ thin[j])
        m1, m2, m3, m4 = m
        rec = m3 if self.defect == "feed_node_m3" else m2
        yFn = yF + np.array([0.01, -0.01]) if self.defect == "feed_yF" else yF
        node_y = [m1 * yin[0] - m4 * yout[3], yin[1] - yout[0],
                  m3 * yin[2] - rec * yout[1] - (m3 - m2) * yFn, yin[3] - yout[2]]
        node_t = [thin[0] - thout[1], thin[1] - thout[2], thin[2] - thout[3], thin[3] - thout[0]]
        g = np.concatenate(out + node_y + node_t)
        # Jacobian, block rows: 4 sections, 4 fluid nodes, 4 solid nodes; columns: 4 sections, yin (4), thin (4)
        I2 = csc_array(np.eye(2))
        B = [[None] * 12 for _ in range(12)]
        for j in range(4):
            B[j][j] = mc[j] * self.Af + self.As @ dth[j]
            B[j][4 + j] = mc[j] * self.af_in
            B[j][8 + j] = self.as_in
        B[4][4], B[4][3] = m1 * I2, -m4 * self.Ef
        B[5][5], B[5][0] = I2, -self.Ef
        B[6][6], B[6][1] = m3 * I2, -rec * self.Ef
        B[7][7], B[7][2] = I2, -self.Ef
        for j, src in enumerate((1, 2, 3, 0)):
            B[8 + j][8 + j] = I2
            B[8 + j][src] = self.Es @ dth[src]
        return g, block_array(B, format="csc")

    def initial(self, yF, frac=0.3):
        """Cold start: every cell and inlet at frac * y^F."""
        y0 = frac * np.asarray(yF)
        th0, _ = theta(y0, self.K)
        return np.concatenate([np.tile(y0, 4 * self.N), np.tile(y0, 4), np.tile(th0, 4)])

    def refine_from(self, z_coarse, N_coarse):
        """State interpolated from a solution on N_coarse cells (piecewise constant per cell)."""
        r = self.N / N_coarse
        idx = np.minimum((np.arange(self.N) / r).astype(int), N_coarse - 1) if r != int(r) else \
            np.repeat(np.arange(N_coarse), int(r))
        if r < 1:
            idx = np.minimum(((np.arange(self.N) + 0.5) / r).astype(int), N_coarse - 1)
        N2c = 2 * N_coarse
        parts = [z_coarse[j * N2c:(j + 1) * N2c].reshape(N_coarse, 2)[idx].ravel() for j in range(4)]
        return np.concatenate(parts + [z_coarse[4 * N2c:]])

    def solve(self, m, yF, z0, tol=1e-12, bounds=None):
        """Newton solve (pymrm.newton, analytic Jacobian). Raises on failure or a negative mole fraction.

        ``bounds`` = (0, 1) is used on the cut (CHOSEN): there a full step across the edge of the region can
        leave the basin of the root (measured at N = 200, m2 = 0.768). The ladders run without bounds.
        """
        if min(m) <= 0:
            raise ValueError("the fluid operator is upwind for m_j > 0 only (unit velocity scaled by m_j)")
        yF = np.asarray(yF, float)
        if bounds is not None:  # a warm start from another N or m2 may sit a round-off outside the bounds
            z0 = np.clip(z0, *bounds)
        sol = newton(lambda z: self.fun(z, m, yF), z0, tol=tol, maxfev=60, stagnation=True, bounds=bounds)
        if not sol.success:
            raise RuntimeError(f"newton failed at N = {self.N}, m = {m}: {sol.message}")
        z = sol.x
        y, yin, thin = self.split(z)
        if min(float(np.min(v)) for v in y) < -1e-10:
            raise RuntimeError(f"spurious root with a negative mole fraction at N = {self.N}, m = {m}")
        yE = self.Ef @ y[0].ravel()
        yR = self.Ef @ y[2].ravel()
        m1, m2, m3, m4 = m
        bal = (m1 - m2) * yE + (m3 - m4) * yR - (m3 - m2) * yF
        return dict(z=z, nit=int(sol.nit), status=int(sol.status), PE=100 * yE[0] / yE.sum(),
                    PR=100 * yR[1] / yR.sum(), balance=float(np.max(np.abs(bal))))


# ----------------------------------------------------------------------------------- equilibrium-dispersive route
def ed_solve(m, P, delta, guess, tol=1e-8, max_nodes=200000):
    """Equilibrium-dispersive TMB by solve_bvp: a third route, independent of the staged cascade and the closed forms.

    Per section, total flux F = m_j y - theta(y) - delta dy/dx is constant (states y_A, y_B, F_A, F_B of four
    sections on one x in [0, 1]). At each node the fluid mole fractions are continuous and the total flux jumps by
    the external stream: -(m1 - m2) y (extract), +(m3 - m2) y^F (feed), -(m3 - m4) y (raffinate), 0 (desorbent).
    ``guess`` is (x, Y) with Y of shape (16, len(x)).
    """
    KA, KB, KD, yA, yB = P
    K, yF = (KA, KB, KD), np.array([yA, yB])
    mm = np.asarray(m, float)

    def f(x, Y):
        dY = np.zeros_like(Y)
        for j in range(4):
            yj = Y[4 * j:4 * j + 2].T
            th, _ = theta(yj, K)
            dY[4 * j:4 * j + 2] = ((mm[j] * yj - th).T - Y[4 * j + 2:4 * j + 4]) / delta
        return dY

    def jac(x, Y):
        Jf = np.zeros((16, 16, Y.shape[1]))
        for j in range(4):
            _, dth = theta(Y[4 * j:4 * j + 2].T, K)
            blk = (mm[j] * np.eye(2)[None] - dth) / delta  # (n, 2, 2)
            Jf[4 * j:4 * j + 2, 4 * j:4 * j + 2] = np.moveaxis(blk, 0, -1)
            Jf[4 * j:4 * j + 2, 4 * j + 2:4 * j + 4] = (-np.eye(2) / delta)[..., None]
        return Jf

    def bc(Ya, Yb):
        r = []
        ext = [-(mm[0] - mm[1]) * Yb[0:2], (mm[2] - mm[1]) * yF, -(mm[2] - mm[3]) * Yb[8:10], np.zeros(2)]
        for j in range(4):
            k = (j + 1) % 4
            r.append(Ya[4 * k:4 * k + 2] - Yb[4 * j:4 * j + 2])
            r.append(Ya[4 * k + 2:4 * k + 4] - Yb[4 * j + 2:4 * j + 4] - ext[j])
        return np.concatenate(r)

    sol = solve_bvp(f, bc, guess[0], guess[1], tol=tol, max_nodes=max_nodes, fun_jac=jac)
    if sol.status != 0:
        raise RuntimeError(f"solve_bvp failed (delta {delta}): {sol.message}")
    yE, yR = sol.y[0:2, -1], sol.y[8:10, -1]
    return dict(PE=100 * yE[0] / yE.sum(), PR=100 * yR[1] / yR.sum(), x=sol.x, Y=sol.y, nodes=sol.x.size)


def ed_guess(tmb, z, m):
    """Initial guess for ``ed_solve`` from a staged state (cell centres, fluxes from the cell values)."""
    y, _, _ = tmb.split(z)
    N = tmb.N
    x = np.concatenate([[0.0], (np.arange(N) + 0.5) / N, [1.0]])
    Y = np.zeros((16, N + 2))
    for j in range(4):
        yj = np.vstack([y[j][:1], y[j], y[j][-1:]])
        th, _ = theta(yj, tmb.K)
        Y[4 * j:4 * j + 2] = yj.T
        Y[4 * j + 2:4 * j + 4] = np.mean(m[j] * y[j] - theta(y[j], tmb.K)[0], axis=0)[:, None]
    return x, Y


# ------------------------------------------------------------------------------------------------------- studies
@dataclass(frozen=True)
class Config:
    """One configuration of the page; the defaults are the page, every other value is a break-table defect."""
    c1_feed_swap: bool = False  # y_A^F and y_B^F exchanged in Eq. 14 for the caption check (C1)
    explicit_swap: bool = False  # y_A^F and y_B^F exchanged in Eqs. 66-68 of the explicit region (C2)
    vertex_feed_swap: bool = False  # Omega_F of the vertices from the exchanged feed (C2 vertices, C3)
    b2_sign: float = 1.0  # sign of the y_A^F term in b2, Eq. 41 (C4)
    tmb_defect: str = None  # StagedTMB defect, pymrm route only (C5, C6, C8)
    swap_K: bool = False  # K_B, K_D exchanged in g* and K_A, K_D in h*: closed forms only (C5, C7, ED gap)
    order_ratio: float = None  # refinement ratio in the order and Richardson formulas (None: from the ladder)
    jac_defect: bool = False  # dtheta/dy without the S-derivative term, in the checked Jacobian only
    feed_theta_swap: bool = False  # theta^F from the exchanged feed in the feed-zone closed forms (C7, run B)
    half_scale: float = 1.0  # multiplies the half units of the rounding corners (C4)
    KA: float = 1.95  # K_A of the Table 2 system (a break row misreads one digit)
    yA_feed: float = 0.49  # y_A^F of the Table 2 system (y_B^F = 1 - y_A^F, CHOSEN reading)
    ladder: tuple = (100, 200, 400, 800, 1600, 3200)  # staged ladder for G, C, J, B (CHOSEN)
    ladder_short: tuple = (100, 200, 400, 800)  # F, H
    ladder_runs: tuple = ("G", "C", "J", "B", "F", "H")  # runs on the staged ladders
    cut_levels: tuple = (50, 200, 800)  # stages on the cut through run F (CHOSEN)
    cut_a: float = 1.167 - 0.798  # m3 - m2 of run F
    limit_N: int = 200  # stages at the two points beyond the limits of the closed forms (CHOSEN)
    target: float = 99.0  # purity target of the edges, % (CHOSEN)
    ed_deltas: tuple = (0.001, 0.0005)  # dispersion of the equilibrium-dispersive route (CHOSEN)
    joint_starts: int = 60  # SLSQP starts of the joint min-max (CHOSEN), seed 1
    zone_limits: bool = True  # the limits m3 > K_B/K_D (RB) and m2 < K_A/K_D (QA) of the closed forms (C10)
    PR_J: float = None  # run J's printed calculated raffinate purity in the sample (None: Table 3's)
    joint_scale: float = 1.0  # multiplies the half units of the joint min-max boxes (C9 sensitivity rows)
    cache: dict = field(default_factory=dict, compare=False, hash=False)


C0 = Config()


def system14(cfg):
    """The Table 2 system with the configuration's feed (y_B^F = 1 - y_A^F)."""
    return (cfg.KA, 1.0, 1.50, cfg.yA_feed, 1.0 - cfg.yA_feed)


def m4_low(table2):
    """Lower bound of m4 in Table 1: -eps_p / (sigma (1 - eps_p)), sigma = rho_s Gamma_inf / rho_f."""
    sigma = table2["rho_s"] * table2["Gamma_inf"] / table2["rho_f"]
    return -table2["eps_p"] / (sigma * (1 - table2["eps_p"]))


def study_region(cfg, data, B, CV):
    """R1, R2: Eq. 14 against the captions (C1), explicit against implicit (C2), W the maximum (C3), Figs. 10-13."""
    t2 = data["table2"]
    rows, n, margin = caption_check(cfg.c1_feed_swap)
    B["c1_rows"], B["c1_n_match"], B["c1_margin"], B["c1_n"] = rows, n, margin, len(rows)
    for key, w, *_ in rows:
        CV[f"OmegaF_{key}"] = w
    CV["table2_sigma"] = t2["rho_s"] * t2["Gamma_inf"] / t2["rho_f"]
    CV["table2_eps_star"] = t2["eps"] + t2["eps_p"] * (1 - t2["eps"])
    mism, vres_q, vres_s, vmin, wgap = 0, 0.0, 0.0, np.inf, {}
    for k, P in SYSTEMS.items():
        v = vertices(P, cfg.vertex_feed_swap)
        for nm, pt in v.items():
            CV[f"vertex_{k}_{nm}_m2"] = pt[0]
            if nm in ("W", "Q", "R", "S", "T"):
                CV[f"vertex_{k}_{nm}_m3"] = pt[1]
            if nm in VANISH:
                e = conds(*pt, P)
                for c in ("e60", "e61", "e62", "e63"):
                    if c in VANISH[nm]:
                        if c in ("e62", "e63"):
                            vres_q = max(vres_q, abs(float(e[c])))
                        else:
                            vres_s = max(vres_s, abs(float(e[c])))
                    else:
                        vmin = min(vmin, float(e[c]))
        top = max(v["W"][1], v["A"][1]) + 0.1 if not cfg.vertex_feed_swap else \
            max(vertices(P)["W"][1], v["A"][1]) + 0.1
        g = np.linspace(0.0, top, 1201)
        M2, M3 = np.meshgrid(g, g, indexing="ij")
        imp = implicit_inside(M2, M3, P)
        exp = explicit_inside(M2, M3, P, cfg.explicit_swap)
        CV[f"grid1201_{k}_inside_implicit"] = imp.sum()
        CV[f"grid1201_{k}_inside_explicit"] = exp.sum()
        B[f"c2_inside_{k}"] = int(imp.sum())
        mism += int((imp != exp).sum())
        gW = v["W"][1] - v["W"][0]
        grid_max = float((M3 - M2)[imp].max())
        vt = vertices(P)  # the local grid is centred on Eq. 73's W in every configuration
        g2 = np.linspace(vt["W"][0] - 0.02, vt["W"][0] + 0.02, 801)
        g3 = np.linspace(vt["W"][1] - 0.02, vt["W"][1] + 0.02, 801)
        L2, L3 = np.meshgrid(g2, g3, indexing="ij")
        loc = float((L3 - L2)[implicit_inside(L2, L3, P)].max())
        CV[f"maxgap_{k}_grid1201_m3_minus_m2"] = grid_max
        CV[f"maxgap_{k}_localgrid_step5e-5_m3_minus_m2"] = loc
        CV[f"maxgap_{k}_W_m3_minus_m2"] = gW
        s = corner_search(P, vertices(P))
        wgap[k] = dict(W=gW, grid=grid_max, h=g[1] - g[0], local=loc, search=s)
    B["c2_mismatch"], B["c2_cells"] = mism, 3 * 1201 ** 2
    B["c2_vertex_disc"], B["c2_vertex_root"], B["c2_vertex_others"] = vres_q, vres_s, vmin
    B["c3"] = wgap
    B["c3_W_minus_grid_min"] = min(d["W"] - d["grid"] for d in wgap.values())
    B["c3_W_minus_grid_steps_max"] = max((d["W"] - d["grid"]) / d["h"] for d in wgap.values())
    B["c3_W_minus_search_min"] = min(d["W"] - d["search"]["max"] for d in wgap.values())
    B["c3_W_minus_search_max"] = max(d["W"] - d["search"]["max"] for d in wgap.values())
    B["c3_W14"] = wgap["fig14"]["W"]
    # Fig. 10 (Eq. 34): m3 - m2 = (1/mu_F) / (sigma (1 - eps_p)) at sigma 72.6, eps_p 0.21 (caption p. 482)
    for inv in (60, 45, 30, 15):
        CV[f"fig10_m3_minus_m2_at_invmuF_{inv}"] = inv / (72.6 * (1 - 0.21))
    study_figs(data, B, CV)


def corner_search(P, v, n_scan=41, width=0.15):
    """Largest m3 - m2 on the implicit boundary near W, by a scan in angle and a bounded search (C3).

    Boundary points lie on rays from C0 = (W + U + D)/3, each the single root of min(e60, ..., e64) along its ray
    (``find_roots``). The scan must change direction exactly once; the bounded search runs between the scan
    neighbours of the largest sample.
    """
    C0 = (np.array(v["W"]) + np.array(v["U"]) + np.array(v["D"])) / 3
    if not implicit_inside(*C0, P):
        raise ValueError("ray centre outside the region")
    dW = np.array(v["W"]) - C0
    phiW, rW = math.atan2(dW[1], dW[0]), float(np.hypot(*dW))

    def point(phi):
        d = np.array([math.cos(phi), math.sin(phi)])
        f = lambda r: min(float(x) for x in conds(*(C0 + r * d), P).values())
        roots = find_roots(f, 0.0, 1.6 * rW, n_scan=48, xtol=1e-14)["roots"]
        if len(roots) != 1:
            raise ValueError(f"{len(roots)} boundary roots on the ray at {phi}")
        return C0 + roots[0] * d

    gap = lambda phi: float(np.diff(point(phi))[0])
    phis = np.linspace(phiW - width, phiW + width, n_scan) + 0.3 * 2 * width / (n_scan - 1)  # W off the scan nodes
    vals = np.array([gap(p) for p in phis])
    sgn = np.sign(np.diff(vals))
    if int(np.sum(sgn[1:] != sgn[:-1])) != 1:
        raise ValueError("the scan of m3 - m2 does not change direction exactly once")
    i = int(np.argmax(vals))
    res = minimize_scalar(lambda p: -gap(p), bounds=(phis[i - 1], phis[i + 1]), method="bounded",
                          options={"xatol": 1e-12, "maxiter": 2000})
    return dict(max=-float(res.fun), lo=float(vals[i - 1]), hi=float(vals[i + 1]), scan_max=float(vals[i]))


def study_figs(data, B, CV):
    """R7: the Fig. 11 erosion readings and the Fig. 13 caption check (no claim rests on them but the counts)."""
    f11 = {r["point"]: np.array([r["m2"], r["m3"]]) for _, r in data["fig11"].iterrows()}
    P = SYSTEMS["fig8"]
    KA, KB, KD, yA, yB = P
    W = omega_F(KA, KB, yA, yB)
    la, lb, lc = KA * (KD - KB), KB * (KA - KD), W * (KA - KB)  # Eq. 65, inside: >=
    ua, ub, uc = yB, yA, 1.0  # Eq. 66, inside: <=
    M = np.array([[la, lb], [ua, ub]])
    dm = 0.02
    er = {"box": np.linalg.solve(M, [lc + (la + lb) * dm, uc - (ua + ub) * dm]),
          "disk": np.linalg.solve(M, [lc + math.hypot(la, lb) * dm, uc - math.hypot(ua, ub) * dm]),
          "shift": np.linalg.solve(M, [lc + la * dm, uc - ub * dm])}
    B["fig11"] = {}
    for nm, pt in er.items():
        d = float(np.hypot(*(pt - f11["W_prime"])))
        CV[f"fig11_Wprime_{nm}_m2"], CV[f"fig11_Wprime_{nm}_m3"] = pt
        CV[f"fig11_Wprime_{nm}_dist_to_digitised"] = d
        B["fig11"][nm] = d
    Wex = np.array(vertices(P)["W"])
    CV["fig11_W_digitised_minus_exact_dist"] = B["fig11_W_cal"] = float(np.hypot(*(f11["W"] - Wex)))
    CV["fig11_W_to_Wprime_digitised_dist"] = B["fig11_WWp"] = float(np.hypot(*(f11["W_prime"] - f11["W"])))
    f13 = {r["point"]: np.array([r["m2"], r["m3"]]) for _, r in data["fig13"].iterrows()}
    cap = {"W_a": (2.67, 1.0, 2.21, 0.5, 0.5), "W_b": (2.67, 1.0, 2.21, 0.6, 0.4), "W_c": (2.67, 1.0, 2.21, 0.4, 0.6)}
    ratios = []
    for nm, Pc in cap.items():
        Wt = np.array(vertices(Pc)["W"])
        CV[f"fig13_{nm}_caption_m2"], CV[f"fig13_{nm}_caption_m3"] = Wt
        r = f13[nm] / Wt
        CV[f"fig13_{nm}_ratio_digitised_over_caption_m2"], CV[f"fig13_{nm}_ratio_digitised_over_caption_m3"] = r
        CV[f"fig13_{nm}_bound_1_over_yA"] = 1 / Pc[3]
        ratios += list(r)
    # W'': Eq. 65 line of case c with the Eq. 66 line of case b (the intersection the figure marks)
    KA, KB, KD, yA, yB = cap["W_c"]
    Wc = omega_F(KA, KB, yA, yB)
    _, _, _, yAb, yBb = cap["W_b"]
    Wdd = np.linalg.solve([[KA * (KD - KB), KB * (KA - KD)], [yBb, yAb]], [Wc * (KA - KB), 1.0])
    CV["fig13_Wdprime_caption_m2"], CV["fig13_Wdprime_caption_m3"] = Wdd
    CV["fig13_Wdprime_ratio_m2"], CV["fig13_Wdprime_ratio_m3"] = f13["W_dprime"] / Wdd
    ratios += list(f13["W_dprime"] / Wdd)
    B["fig13_ratio_min"], B["fig13_ratio_max"] = min(ratios), max(ratios)
    B["fig13_Wa_m3"], B["fig13_Wa_bound"] = float(f13["W_a"][1]), 1 / 0.5


def _runs(data):
    t3 = data["table3"]
    return {r["run"]: tuple(float(r[c]) for c in ("m1", "m2", "m3", "m4")) for _, r in t3.iterrows()}


def _corner_P(s, P, scale=1.0):
    KA, KB, KD, yA, _ = P
    h = [scale * x for x in HALF]
    return (KA + s[0] * h[0], KB, KD + s[1] * h[1], yA + s[2] * h[2], 1 - yA - s[2] * h[2])


def match_J(cfg, data, n=200_000, seed=2):
    """Run J: a uniform random sample of the rounding box of its inputs against its printed calculated raffinate purity.

    Inside the region the equilibrium raffinate purity is 100 %; right of Q beyond curve QA it is the closed form of
    ``et_purities``. Sample size and seed are CHOSEN.

    Returns
    -------
    dict
        n, n_in (samples inside the region), n_other (samples in neither zone), printed, n_match (samples whose
        purity rounds to the printed value), n_inside (matches inside the region) and e62_max (largest e62 of a
        match; negative is outside).
    """
    u = np.random.default_rng(seed).uniform(-1.0, 1.0, (5, n)) * np.array(HALF)[:, None]
    P0, (_, m2, m3, _) = system14(cfg), _runs(data)["J"]
    KA, KD, yA, m2, m3 = P0[0] + u[0], P0[2] + u[1], P0[3] + u[2], m2 + u[3], m3 + u[4]
    P = (KA, P0[1], KD, yA, 1.0 - yA)
    e, inside = conds(m2, m3, P, cfg.b2_sign), implicit_inside(m2, m3, P, cfg.b2_sign)
    qa = ~inside & (e["e62"] < 0) & (e["e63"] > 0) & (m2 > KD / KA) & (m2 < KA / KD)
    a = m3 - m2
    PR = np.where(inside, 100.0, np.nan)
    PR[qa] = (100 * a * P[4] / (a - (np.sqrt(KA) - np.sqrt(KD * m2)) ** 2 / (KA - KD)))[qa]
    printed = cfg.PR_J or float(data["table3"].set_index("run").loc["J", "PR_calc"])
    hit = np.abs(PR - printed) <= 0.05
    return dict(n=n, n_in=int(inside.sum()), n_other=int(np.isnan(PR).sum()), printed=printed, n_match=int(hit.sum()),
                n_inside=int((hit & inside).sum()), e62_max=float(e["e62"][hit].max()) if hit.any() else float("nan"))


def study_runs(cfg, data, B, CV):
    """R3, R5: run placement under rounding corners (C4), closed forms and Table 3 windows (C7), cut ET edges."""
    P = system14(cfg)
    runs, ml = _runs(data), m4_low(data["table2"])
    corners = list(itertools.product((-1, 1), repeat=5))
    B["c4"] = {}
    for r, (m1, m2, m3, m4) in runs.items():
        n_in, marg = 0, np.inf
        for s in corners:
            Pc = _corner_P(s, P, cfg.half_scale)
            a2, a3 = m2 + s[3] * HALF[3] * cfg.half_scale, m3 + s[4] * HALF[4] * cfg.half_scale
            e = conds(a2, a3, Pc, cfg.b2_sign)
            n_in += bool(implicit_inside(a2, a3, Pc, cfg.b2_sign))
            marg = min(marg, abs(min(float(x) for x in e.values())))
        CV[f"corners_run{r}_inside_count_plus_half_of_32"] = n_in + 0.5
        e = conds(m2, m3, P, cfg.b2_sign)
        for c in (("e60", "e61", "e62", "e63", "e64") if r in ("F", "H") else ("e62", "e63", "e64")):
            CV[f"run{r}_{c}"] = float(e[c])
        B["c4"][r] = dict(n_in=n_in, margin=marg, label="inside" if n_in == 32 else "outside" if n_in == 0
                          else "undecided")
    B["c4_n_corners"] = len(corners)
    # run J: the value of e62 at the printed inputs, which of the five rounded inputs flips it on its own, and the
    # y_A^F below which J is inside (a root; nan when the range holds none, which the row then records)
    m1, m2, m3, m4 = runs["J"]
    B["c4_J_e62"] = float(conds(m2, m3, P, cfg.b2_sign)["e62"])
    flips = []
    for k, nm in enumerate(("K_A", "K_D", "y_A^F", "m2", "m3")):
        for sg in (-1, 1):
            s = [0] * 5
            s[k] = sg
            Pc = _corner_P(s, P, cfg.half_scale)
            a2, a3 = m2 + s[3] * HALF[3] * cfg.half_scale, m3 + s[4] * HALF[4] * cfg.half_scale
            if implicit_inside(a2, a3, Pc, cfg.b2_sign):
                flips.append(nm)
                break
    B["c4_J_flip_names"], B["c4_J_n_flip_inputs"] = flips, len(flips)
    flip = find_roots(lambda y: float(conds(m2, m3, (P[0], P[1], P[2], y, 1 - y), cfg.b2_sign)["e62"]),
                      0.40, 0.60, xtol=1e-15)
    B["c4_J_yA_flip"] = flip["roots"][0] if len(flip["roots"]) == 1 else float("nan")
    B["c4_J_match"] = match_J(cfg, data)
    if B["c4_J_match"]["n_match"]:  # without a match there is nothing to place
        B["c4_J_match_inside"], B["c4_J_match_e62"] = B["c4_J_match"]["n_inside"], B["c4_J_match"]["e62_max"]
        B["c4_J_match_margin"] = abs(B["c4_J_match_e62"])
    a = lambda r: runs[r][2] - runs[r][1]
    CV["runG_zone_margin_a_yB_minus_gstar"] = a("G") * P[4] - gstar(runs["G"][2], P)
    CV["runC_zone_margin_a_yA_minus_hstar"] = a("C") * P[3] - hstar(runs["C"][1], P)
    CV["runJ_zone_margin_a_yA_minus_hstar"] = a("J") * P[3] - hstar(runs["J"][1], P)
    W = omega_F(P[0], P[1], P[3], P[4])
    CV["runB_feedzone_margin_WM2_minus_m2"] = W / P[0] - runs["B"][1]
    CV["runB_feedzone_margin_m3_minus_WM3"] = runs["B"][2] - W / P[1]
    # closed forms at the runs and their windows over the 32 corners
    t3 = data["table3"].set_index("run")
    targets = [("G", 0), ("C", 1), ("J", 1), ("B", 0), ("B", 1)]
    B["c7"], n_ok, marg = {}, 0, np.inf
    for r, idx in targets:
        m1, m2, m3, m4 = runs[r]
        tag = ("PE", "PR")[idx]
        nom = et_purities(m2, m3, P, m1, m4, ml, cfg.swap_K, theta_swap=cfg.feed_theta_swap)
        vals = [et_purities(m2 + s[3] * HALF[3], m3 + s[4] * HALF[4], _corner_P(s, P), m1, m4, ml,
                            cfg.swap_K, theta_swap=cfg.feed_theta_swap)[idx] for s in corners]
        printed = float(t3.loc[r, f"{tag}_calc"])
        lo, hi = min(vals), max(vals)
        meets = lo <= printed + 0.05 and hi >= printed - 0.05
        m_ = min(printed + 0.05 - lo, hi - (printed - 0.05))
        n_ok += meets
        marg = min(marg, m_)
        B["c7"][f"{r}_{tag}"] = dict(nominal=nom[idx], zone=nom[2], lo=lo, hi=hi, printed=printed,
                                     diff=nom[idx] - printed, margin=m_)
        CV[f"run{r}_{tag}_ET_closed"] = nom[idx]
        CV[f"corners_run{r}_{tag}_count"], CV[f"corners_run{r}_{tag}_min"] = len(corners), lo
        CV[f"corners_run{r}_{tag}_max"] = hi
    B["c7_n_ok"], B["c7_n"], B["c7_margin"] = n_ok, len(targets), marg


def study_cut_et(cfg, data, B, CV):
    """The cut through run F (m3 - m2 = 0.369): ET boundary crossings and 99 % edges of the closed forms."""
    P = system14(cfg)
    runs, ml = _runs(data), m4_low(data["table2"])
    ac = cfg.cut_a
    m1F, m4F = runs["F"][0], runs["F"][3]
    one = lambda res: _one_root(res, "cut")
    mL = one(find_roots(lambda x: float(conds(x, x + ac, P)["e63"]), 0.70, 0.79, xtol=1e-15))
    mR = one(find_roots(lambda x: float(conds(x, x + ac, P)["e62"]), 0.80, 0.90, xtol=1e-15))
    L99 = one(find_roots(lambda x: et_purities(x, x + ac, P, m1F, m4F, ml, cfg.swap_K)[0] - cfg.target,
                         0.70, mL - 1e-9, xtol=1e-15))
    R99 = one(find_roots(lambda x: et_purities(x, x + ac, P, m1F, m4F, ml, cfg.swap_K)[1] - cfg.target,
                         mR + 1e-9, 0.90, xtol=1e-15))
    CV["cutF_ET_boundary_left_m2"], CV["cutF_ET_boundary_right_m2"] = mL, mR
    CV["cutF_ET_99pct_left_m2"], CV["cutF_ET_99pct_right_m2"], CV["cutF_ET_99pct_width"] = L99, R99, R99 - L99
    B["cut_ET"] = dict(bL=mL, bR=mR, L99=L99, R99=R99)
    B["cut_ET_width"] = R99 - L99


def _one_root(res, what):
    if len(res["roots"]) != 1:
        raise ValueError(f"{what}: {len(res['roots'])} roots ({res['message']})")
    return res["roots"][0]


def joint_minmax(P0, runs, printed, reading, starts, seed=1, scale=1.0):
    """C9: the smallest largest excess (pp) of the five closed-form purities beyond the printed +-0.05 when the
    shared inputs and each run's m2, m3 move within ``scale`` half units.

    ``reading`` names the feed rounding: ``"one"`` (CHOSEN) shares K_A, K_D and y_A^F with y_B^F = 1 - y_A^F;
    ``"indep"`` rounds y_A^F and y_B^F independently under y_A^F + y_B^F <= 1 (the feed carries desorbent
    y_D = 1 - y_A^F - y_B^F, counted in the purity as a balance); ``"perrun"`` shares K_A, K_D and gives every run
    its own y_A^F with y_B^F = 1 - y_A^F. The printed calculated purities of Table 3 are the targets taken as
    exact to +-0.05; K_B = 1 exact. SLSQP on min t subject to excess_i <= t from ``starts`` random starts (seed
    fixed, CHOSEN).

    Returns
    -------
    tuple
        (excess, {run: (K_A, K_B, K_D, y_A^F, y_B^F) at the optimum}).
    """
    names = ["G", "C", "J", "B"]
    nsh = {"one": 3, "indep": 4, "perrun": 2}[reading]
    npr = 3 if reading == "perrun" else 2
    tg = [("G", 0), ("C", 1), ("J", 1), ("B", 0), ("B", 1)]
    hy, hm = 5e-3 * scale, 5e-4 * scale

    def unpack(z):
        KA, KD = P0[0] + hy * z[0], P0[2] + hy * z[1]
        out = {}
        for i, n in enumerate(names):
            if reading == "perrun":
                yA = P0[3] + hy * z[nsh + npr * i + 2]
                yB = 1 - yA
            else:
                yA = P0[3] + hy * z[2]
                yB = P0[4] + hy * z[3] if reading == "indep" else 1 - yA
            m2, m3 = runs[n][1] + hm * z[nsh + npr * i], runs[n][2] + hm * z[nsh + npr * i + 1]
            out[n] = ((KA, 1.0, KD, yA, yB), m2, m3)
        return out

    zone_of = {"G": "RB", "C": "QA", "J": "QA", "B": "feed"}

    def value(P, n, idx, m2, m3):
        a, s = m3 - m2, P[3] + P[4]
        if zone_of[n] == "RB":
            return 100 * a * P[3] / (a * s - gstar(m3, P))
        if zone_of[n] == "QA":
            return 100 * a * P[4] / (a * s - hstar(m2, P))
        KA, KB, KD, yA, yB = P
        S = KA * yA + KB * yB + KD * (1 - yA - yB)  # the desorbent of the feed counts in theta^F
        tA, tB = KA * yA / S, KB * yB / S
        return (100 * (tA - m2 * yA) / (tA + tB - m2 * s) if idx == 0 else 100 * (m3 * yB - tB) / (m3 * s - tA - tB))

    def dev(z):
        pk = unpack(z)
        return np.array([value(pk[n][0], n, i, pk[n][1], pk[n][2]) - printed[(n, i)] for n, i in tg])

    def ex(z):
        return np.abs(dev(z)) - 0.05

    nv = nsh + npr * 4
    rng = np.random.default_rng(seed)
    best = None
    # |dev_i| - 0.05 <= t as two smooth inequalities (the optimum of "perrun" sits where every dev_i is zero)
    cons = [{"type": "ineq", "fun": (lambda zz, i=i, sg=sg: zz[-1] + 0.05 - sg * dev(zz[:-1])[i])}
            for i in range(len(tg)) for sg in (1.0, -1.0)]
    if reading == "indep":  # a physical feed: y_A^F + y_B^F <= 1
        cons.append({"type": "ineq", "fun": lambda zz: 1 - (P0[3] + hy * zz[2]) - (P0[4] + hy * zz[3])})
    for _ in range(starts):
        z0 = np.concatenate([rng.uniform(-1, 1, nv), [1.0]])
        res = minimize(lambda zz: zz[-1], z0, method="SLSQP", bounds=[(-1, 1)] * nv + [(-1, 5)],
                       constraints=cons, options={"maxiter": 500, "ftol": 1e-13})
        if res.success:
            w = float(ex(res.x[:-1]).max())
            if best is None or w < best[0]:
                best = (w, res.x[:-1])
    w, z = best
    pk = unpack(z)
    for n in names:  # the zone forms are valid at the optimum
        if et_zone(pk[n][1], pk[n][2], pk[n][0]) != zone_of[n]:
            raise ValueError(f"joint optimum leaves the zone of run {n}")
    return w, {n: pk[n][0] for n in names}


def study_joint(cfg, data, B, CV):
    """C9: the joint min-max over shared inputs, three readings of the feed rounding (no verdict on the paper)."""
    runs = _runs(data)
    t3 = data["table3"].set_index("run")
    printed = {(r, i): float(t3.loc[r, ("PE_calc", "PR_calc")[i]]) for r, i in
               (("G", 0), ("C", 1), ("J", 1), ("B", 0), ("B", 1))}
    P = SYSTEMS["fig14"]
    w1, P1 = joint_minmax(P, runs, printed, "one", cfg.joint_starts, scale=cfg.joint_scale)
    w2, P2 = joint_minmax(P, runs, printed, "indep", cfg.joint_starts, scale=cfg.joint_scale)
    w3, P3 = joint_minmax(P, runs, printed, "perrun", cfg.joint_starts, scale=cfg.joint_scale)
    CV["joint_minmax_excess_pp_yB_is_1_minus_yA"], CV["joint_argmin_yA_yB_is_1_minus_yA"] = w1, P1["G"][3]
    CV["joint_minmax_excess_pp_yA_yB_independent"] = w2
    CV["joint_argmin_sum_yA_yB_independent"] = P2["G"][3] + P2["G"][4]
    B["c9"] = dict(w1=w1, yA1=P1["G"][3], w2=w2, sum2=P2["G"][3] + P2["G"][4], wpr=w3)


def _ladder(cfg, P, m, Ns, key):
    """Staged solves along Ns with continuation in N from a cold start at Ns[0]; cached per configuration."""
    ck = (key, cfg.tmb_defect, P, m, Ns)
    if ck in cfg.cache:
        return cfg.cache[ck]
    out, z, Nprev = [], None, None
    for N in Ns:
        tmb = _tmb(cfg, N, P)
        z0 = tmb.initial(P[3:]) if z is None else tmb.refine_from(z, Nprev)
        s = tmb.solve(m, P[3:], z0)
        z, Nprev = s["z"], N
        out.append(dict(N=N, PE=s["PE"], PR=s["PR"], nit=s["nit"], status=s["status"], balance=s["balance"],
                        z=z))
    cfg.cache[ck] = out
    return out


def _tmb(cfg, N, P):
    k = ("tmb", N, P[:3], cfg.tmb_defect)
    if k not in cfg.cache:
        cfg.cache[k] = StagedTMB(N, P[:3], cfg.tmb_defect)
    return cfg.cache[k]


def study_ladder(cfg, data, B, CV):
    """R4: staged ladders for G, C, J, B (to 3200) and F, H (to 800); C5 orders, Richardson; C6 balance."""
    P = system14(cfg)
    runs, ml = _runs(data), m4_low(data["table2"])
    B["ladder"], nits, bal, stat = {}, [], 0.0, []
    for r in cfg.ladder_runs:
        Ns = cfg.ladder if r in ("G", "C", "J", "B") else cfg.ladder_short
        L = _ladder(cfg, P, runs[r], Ns, r)
        B["ladder"][r] = [{k: v for k, v in d.items() if k != "z"} for d in L]
        nits += [d["nit"] for d in L]
        stat += [d["status"] for d in L]
        bal = max(bal, max(d["balance"] for d in L))
    B["c6_balance"] = bal
    B["newton_nit_max"], B["newton_nit_total"], B["newton_solves"] = max(nits), sum(nits), len(nits)
    B["newton_status_max"] = max(stat)
    for r, key in (("G", "PE"), ("C", "PR"), ("J", "PR")):
        m1, m2, m3, m4 = runs[r]
        cf = et_purities(m2, m3, P, m1, m4, ml, cfg.swap_K)[0 if key == "PE" else 1]
        vals = np.array([d[key] for d in B["ladder"][r]])
        err = vals - cf
        q = cfg.order_ratio or cfg.ladder[1] / cfg.ladder[0]
        lg = math.log(q)
        order_self = math.log(abs(vals[-3] - vals[-2]) / abs(vals[-2] - vals[-1])) / lg
        if cfg.order_ratio is None:  # the same order by pymrm.checks.observed_orders
            oo = observed_orders(lambda N, v=dict(zip(cfg.ladder, vals)): v[N], cfg.ladder[-3:])
            assert abs(float(oo["orders"][-1]) - order_self) < 1e-9
        rich = vals[-1] + (vals[-1] - vals[-2]) / (q ** 2 - 1)  # p = 2 (CHOSEN)
        B[f"c5_{r}"] = dict(cf=cf, vals=vals, err=err, order_cf=math.log(abs(err[-2] / err[-1])) / lg,
                            order_self=order_self, rich=rich, rich_gap=rich - cf,
                            orders_cf_all=[math.log(abs(err[i] / err[i + 1])) / lg for i in range(len(err) - 1)])
    m1, m2, m3, m4 = runs["B"]
    pe, pr, _ = et_purities(m2, m3, P, m1, m4, ml, cfg.swap_K, theta_swap=cfg.feed_theta_swap)
    B["c5_B_dev"] = max(max(abs(d["PE"] - pe), abs(d["PR"] - pr)) for d in B["ladder"]["B"])
    B["c5_B_cf"] = (pe, pr)
    if "F" in B["ladder"] and "H" in B["ladder"]:
        B["FH_min_purity"] = min(min(d["PE"], d["PR"]) for r in ("F", "H") for d in B["ladder"][r])


# one point beyond each limit of the closed forms in the Table 2 system (CHOSEN; m1 and m4 of run F)
LIMIT_POINTS = {"low": (0.30, 0.50), "high": (1.45, 1.55)}


def study_limits(cfg, data, B, CV):
    """R4: beyond m3 = K_B/K_D and m2 = K_A/K_D, staged purity against the RB and QA formulas used there (C10)."""
    P = system14(cfg)
    runs, ml = _runs(data), m4_low(data["table2"])
    m1, m4 = runs["F"][0], runs["F"][3]
    tmb = _tmb(cfg, cfg.limit_N, P)
    B["c10_n_raise"] = 0
    for k, (m2, m3) in LIMIT_POINTS.items():
        s = tmb.solve((m1, m2, m3, m4), P[3:], tmb.initial(P[3:]))
        i = 0 if k == "low" else 1
        B[f"c10_{k}_staged"] = (s["PE"], s["PR"])[i]
        B[f"c10_{k}_formula"] = et_purities(m2, m3, P, m1, m4, ml, cfg.swap_K, limits=False)[i]
        try:
            et_purities(m2, m3, P, m1, m4, ml, limits=cfg.zone_limits)
        except ValueError:
            B["c10_n_raise"] += 1


def study_jac(cfg, data, B, CV):
    """pymrm.checks.check_jacobian once, N = 20, at a perturbed cold start of run G (away from the solution)."""
    P = system14(cfg)
    tmb = StagedTMB(20, P[:3], cfg.tmb_defect)
    z = tmb.initial(P[3:]) * (1 + 0.3 * np.random.default_rng(3).uniform(-1, 1, tmb.n))
    yF = np.array(P[3:])

    tmb.jac_defect = cfg.jac_defect
    fun = lambda x: tmb.fun(x, _runs(data)["G"], yF)

    cj = check_jacobian(fun, z)
    B["jac_ok"], B["jac_err"] = bool(cj["ok"]), float(cj["max_rel_error"])


def _cut_purity(cfg, P, m1, m4, N, m2, which):
    """Staged purity on the cut, warm-started from the nearest solved m2 at the same N."""
    key = ("cut", N, cfg.tmb_defect, P)
    store = cfg.cache.setdefault(key, {})
    if m2 in store:
        return store[m2][which]
    tmb = _tmb(cfg, N, P)
    near = min(store, key=lambda x: abs(x - m2))
    z, x, h = store[near]["z"], near, 0.004  # continuation in m2: steps of at most 0.004, halved on failure (CHOSEN)
    while x != m2:
        xn = m2 if abs(m2 - x) <= h else x + math.copysign(h, m2 - x)
        try:
            s = tmb.solve((m1, xn, xn + cfg.cut_a, m4), P[3:], z, bounds=(0.0, 1.0))
        except RuntimeError:
            h *= 0.5
            cfg.cache["cut_halvings"] = cfg.cache.get("cut_halvings", 0) + 1
            if h < 1e-6:
                raise
            continue
        z, x = s["z"], xn
        cfg.cache["cut_nit"] = cfg.cache.get("cut_nit", 0) + s["nit"]
        cfg.cache["cut_solves"] = cfg.cache.get("cut_solves", 0) + 1
    store[m2] = s
    return s[which]


def study_cut(cfg, data, B, CV):
    """R6: the 99 % edges of the staged model on the cut through run F at N = 50, 200, 800 (C8)."""
    P = system14(cfg)
    runs = _runs(data)
    m1, m2F, m3F, m4 = runs["F"]
    if "cut_ET" not in B:
        study_cut_et(cfg, data, B, {})
    et = B["cut_ET"]
    Lf = _ladder(cfg, P, runs["F"], cfg.ladder_short, "F")
    B["c8"] = {}
    for N in cfg.cut_levels:
        tmb = _tmb(cfg, N, P)
        if N in cfg.ladder_short:
            z = next(d["z"] for d in Lf if d["N"] == N)
        else:
            src = next(d for d in Lf if d["N"] >= N)
            z = tmb.solve(runs["F"], P[3:], tmb.refine_from(src["z"], src["N"]))["z"]
        cfg.cache.setdefault(("cut", N, cfg.tmb_defect, P), {m2F: dict(z=z)})
        mid = 0.5 * (et["bL"] + et["bR"])
        fL = lambda x: _cut_purity(cfg, P, m1, m4, N, x, "PE") - cfg.target
        fR = lambda x: _cut_purity(cfg, P, m1, m4, N, x, "PR") - cfg.target
        L = _one_root(find_roots(fL, et["L99"] - 0.03, mid, n_scan=12, xtol=1e-10), f"left edge N={N}")
        R = _one_root(find_roots(fR, mid, et["R99"] + 0.03, n_scan=12, xtol=1e-10), f"right edge N={N}")
        B["c8"][N] = dict(L=L, R=R, dL=L - et["L99"], dR=R - et["R99"])
    d = [max(abs(v["dL"]), abs(v["dR"])) for v in B["c8"].values()]
    dl = [abs(v["dL"]) for v in B["c8"].values()]
    dr = [abs(v["dR"]) for v in B["c8"].values()]
    B["c8_decreasing"] = int(all(np.diff(dl) < 0) and all(np.diff(dr) < 0))
    B["c8_dev_800"] = d[-1]
    B["c8_dL_800"], B["c8_dR_800"] = B["c8"][cfg.cut_levels[-1]]["dL"], B["c8"][cfg.cut_levels[-1]]["dR"]
    B["c8_dev_200"] = d[1]
    B["cut_solves"], B["cut_nit"] = cfg.cache.get("cut_solves", 0), cfg.cache.get("cut_nit", 0)
    B["cut_halvings"] = cfg.cache.get("cut_halvings", 0)


def study_ed(cfg, data, B, CV):
    """Third route: the equilibrium-dispersive TMB (solve_bvp, tol 1e-8) for G, C and B, delta continuation."""
    P = system14(cfg)
    runs, ml = _runs(data), m4_low(data["table2"])
    B["ed"] = {}
    for r, idx in (("G", 0), ("C", 1), ("B", 0)):
        ck = ("ed", P, runs[r], cfg.ed_deltas)  # the route does not depend on the staged or closed-form defects
        if ck not in cfg.cache:
            L = _ladder(cfg, P, runs[r], cfg.ladder, r)
            tmb = _tmb(cfg, 200, P)
            x, Y = ed_guess(tmb, L[1]["z"], runs[r])  # initial guess only
            vals = []
            for delta in (0.01, 0.003) + cfg.ed_deltas:  # continuation in delta
                s = ed_solve(runs[r], P, delta, (x, Y))
                x, Y = s["x"], s["Y"]
                if delta in cfg.ed_deltas:
                    vals.append((s["PE"], s["PR"], s["nodes"]))
            cfg.cache[ck] = vals
        vals = cfg.cache[ck]
        m1, m2, m3, m4 = runs[r]
        cf = et_purities(m2, m3, P, m1, m4, ml, cfg.swap_K, theta_swap=cfg.feed_theta_swap)
        q1, q2 = vals[0][idx], vals[1][idx]
        ratio = cfg.ed_deltas[0] / cfg.ed_deltas[1]
        rich = q2 + (q2 - q1) / (ratio ** 2 - 1)  # order 2 in delta (CHOSEN)
        B["ed"][r] = dict(vals=vals, rich=rich, cf=cf[idx], gap=rich - cf[idx], gap_raw=q2 - cf[idx],
                          other=(vals[1][1 - idx], cf[1 - idx]))


STUDIES = {"region": study_region, "runs": study_runs, "cut_et": study_cut_et, "joint": study_joint, "ladder": study_ladder,
           "cut": study_cut, "limits": study_limits, "ed": study_ed, "jac": study_jac}


def run(cfg, data, only=tuple(STUDIES), times=None):
    """Run the named studies at one configuration; returns (results, computed check values)."""
    B, CV = {}, {}
    for k in only:
        t = time.time()
        STUDIES[k](cfg, data, B, CV)
        if times is not None:
            times[k] = times.get(k, 0.0) + time.time() - t
    return B, CV


__all__ = ["Config", "C0", "replace", "run", "StagedTMB", "et_purities", "conds", "vertices", "explicit_inside",
           "omega_F", "gstar", "hstar", "ed_solve"]

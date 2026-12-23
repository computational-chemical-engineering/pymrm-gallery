"""Models of page I1.10: a switched ring of columns against the true moving bed.

``SwitchedRing`` marches four sections of fixed columns between two port shifts and finds the cyclic steady
state; ``MovingBed`` is the steady true moving bed with Fickian dispersion. The closed forms (the paper's
region and the page's equilibrium purities) are plain functions of a :class:`Case`. Defects for the break
table enter through arguments, never through edited results.
"""

import itertools
from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.interpolate import PchipInterpolator

from pymrm import construct_convflux_upwind, construct_div, construct_grad, newton
from pymrm.checks import check_jacobian, find_roots

GAMMA = 1.0 - 1.0 / np.sqrt(2.0)       # SDIRK2, L-stable

# Isotherm and unit constants as printed by Mazzotti, Storti and Morbidelli (1997), with the half unit of the
# last printed digit: epoxide p. 20, EMD 53986 p. 21 (Eqs. 49 and 50 print N_i K_i as one number).
EPOXIDE = dict(NA=165.0, NB=220.0, KA=0.0321, KB=0.0175, h=0.0, eps=0.67)
EMD = dict(gA=15.96, gB=7.07, KA=0.317, KB=0.140, h=3.96, eps=0.358)
HALF_EPOXIDE = dict(NA=0.5, NB=0.5, KA=5e-5, KB=5e-5, cT=0.5)
HALF_EMD = dict(gA=5e-3, gB=5e-3, KA=5e-4, KB=5e-4, h=5e-3, cT=0.05)
HALF_M = 5e-3


@dataclass(frozen=True)
class Case:
    """One operating point: isotherm, voidage, feed and flow-rate ratios.

    Attributes
    ----------
    g, K : tuple of float
        Adsorptivities ``N_i K_i`` (-) and equilibrium constants (l/g) of A and B.
    h : float
        Coefficient of the linear term of the modified Langmuir isotherm, Eq. 32 (-).
    eps : float
        Total void fraction eps* of the bed (-).
    cF : tuple of float
        Feed concentrations of A and B (g/l).
    m : tuple of float
        Flow-rate ratios m1 to m4, Eq. 7 (-).
    eps_flow : float or None
        Void fraction that turns m into flow; ``None`` means ``eps`` (another value is a defect).
    """

    g: tuple
    K: tuple
    h: float
    eps: float
    cF: tuple
    m: tuple
    eps_flow: float = None

    @property
    def phi(self):
        """Fluid volume per switch over bed volume in the four sections, ``Q_j t*/V`` (Eq. 7 rearranged)."""
        e = self.eps if self.eps_flow is None else self.eps_flow
        return np.array(self.m) * (1.0 - e) + e

    @property
    def cT(self):
        """Overall feed concentration (g/l)."""
        return float(sum(self.cF))

    def with_m(self, **changes):
        """The same case with some ratios replaced: ``case.with_m(m4=8.66)``."""
        m = list(self.m)
        for key, value in changes.items():
            m[int(key[1]) - 1] = value
        return replace(self, m=tuple(m))

    def shifted(self, d):
        """All four ratios shifted by ``d``."""
        return replace(self, m=tuple(v + d for v in self.m))


def make_case(system, cT, m, feed_share=0.5):
    """Case from printed constants; each component's feed is ``feed_share * cT`` (0.5: racemate)."""
    s = dict(system)
    gA = s["NA"] * s["KA"] if "NA" in s else s["gA"]
    gB = s["NB"] * s["KB"] if "NB" in s else s["gB"]
    return Case((gA, gB), (s["KA"], s["KB"]), s["h"], s["eps"], (feed_share * cT, feed_share * cT),
                tuple(float(v) for v in m))


def corner_cases(system, half, cT, m):
    """All cases with every printed input moved to one end of its rounding interval.

    Returns
    -------
    signs : ndarray, shape (2**n, n)
        The end taken by each input, in the order of ``half`` and then m1 to m4.
    cases : list of Case
    """
    keys = list(half)
    signs = np.array(list(itertools.product((-1, 1), repeat=len(keys) + 4)))
    return signs, [corner_case(system, half, cT, m, s) for s in signs]


def corner_case(system, half, cT, m, s):
    """One corner: input ``k`` moved by ``s[k]`` half units."""
    base = dict(system, cT=cT)
    for key, sign in zip(half, s):
        base[key] = base[key] + sign * half[key]
    return make_case(base, base.pop("cT"), np.array(m) + HALF_M * np.array(s[len(half):]))


# ---------------------------------------------------------------------------------------------------------
# The paper's region and the page's equilibrium purities
# ---------------------------------------------------------------------------------------------------------

def omegas(case):
    """Roots ``(w_F, w_G)`` of Eq. 30, ``w_G > w_F > 0``."""
    (gA, gB), (KA, KB), (cA, cB) = case.g, case.K, case.cF
    a = 1.0 + KA * cA + KB * cB
    b = gA * (1.0 + KB * cB) + gB * (1.0 + KA * cA)
    r = np.sqrt(b * b - 4.0 * a * gA * gB)
    return (b - r) / (2.0 * a), (b + r) / (2.0 * a)


def m4_max(case, m2=None, m3=None):
    """Upper bound of m4, Eq. 20, with the shift by h of Eq. 35."""
    gB, h = case.g[1], case.h
    m2 = (case.m[1] if m2 is None else m2) - h
    m3 = (case.m[2] if m3 is None else m3) - h
    b = gB + m3 + case.K[1] * case.cF[1] * (m3 - m2)
    return 0.5 * (b - np.sqrt(b * b - 4.0 * gB * m3)) + h


def optimum(case):
    """Optimal ratios m1 to m4 of Eqs. 43 to 46 (plus h)."""
    gA, gB = case.g
    wF, wG = omegas(case)
    m2 = gB * wG / gA + case.h
    m3 = wG * (wF * (gA - gB) + gB * (gB - wF)) / (gB * (gA - wF)) + case.h
    return np.array([gA + case.h, m2, m3, m4_max(case, m2, m3)])


def feed_ratio(case):
    """Feed flow ``m3 - m2`` over the largest one inside the region, that of the optimum (p. 12)."""
    o = optimum(case)
    return (case.m[2] - case.m[1]) / (o[2] - o[1])


def equilibrium_purities(case, w1_defect=False):
    """Purities of the true moving bed without mixing, outside the region (the page's derivation).

    Hypotheses: sections 1 and 4 regenerate; section 2 holds ``w2 = w_G`` with a standing rarefaction in w1.
    A corner that leaves no A for the raffinate returns ``P_R = 100`` and ``P_E = nan``.

    Returns
    -------
    PE, PR, w1 : float
        Purities (%) and the smaller characteristic parameter in section 2.
    """
    gA, gB = case.g
    KA, KB = case.K
    m2, m3 = case.m[1] - case.h, case.m[2] - case.h
    wF, w2 = omegas(case)
    if not (case.m[0] > gA + case.h and case.m[3] < m4_max(case) and m2 < w2 * w2 / gA):
        raise ValueError("closed form: sections 1 and 4 must regenerate and m2' must lie left of point r")
    w1 = gB if w1_defect else min(np.sqrt(m2 * gA * gB / w2), gB)
    cA = gB * (gA - w1) * (gA - w2) / (w1 * w2 * (gA - gB)) / KA
    cB = gA * (gB - w1) * (w2 - gB) / (w1 * w2 * (gA - gB)) / KB
    D = gA * gB / (w1 * w2)
    F2 = np.array([m2 * cA - gA * cA / D, m2 * cB - gB * cB / D])
    R = (m3 - m2) * np.array(case.cF) + F2
    if R[0] <= 0.0:
        return np.nan, 100.0, w1
    if not w1 > wF:
        raise ValueError("closed form: w1 must exceed w_F")
    return 100.0 * F2[0] / F2.sum(), 100.0 * R[1] / R.sum(), w1


# ---------------------------------------------------------------------------------------------------------
# The isotherm and small sparse helpers
# ---------------------------------------------------------------------------------------------------------

def loading(case, c, jac_defect=False):
    """Loading n(c) of Eq. 32 and its derivative.

    Parameters
    ----------
    c : ndarray, shape (..., 2)
    jac_defect : bool
        Leave out the derivative of the denominator (break row of the Jacobian check).

    Returns
    -------
    n : ndarray, shape (..., 2)
    dn : ndarray, shape (..., 2, 2)
    """
    g, K = np.array(case.g), np.array(case.K)
    D = 1.0 + c @ K
    q = g * c / D[..., None]
    dn = np.zeros(c.shape + (2,)) if jac_defect else -(q / D[..., None])[..., None] * K
    i = np.arange(2)
    dn[..., i, i] += g / D[..., None] + case.h
    return q + case.h * c, dn


def block_diagonal(B):
    """Sparse matrix (CSC) with the 2 by 2 blocks ``B``, shape (M, 2, 2), on its diagonal."""
    M = len(B)
    rows = (2 * np.arange(M)[:, None] + np.array([0, 1, 0, 1])).ravel()
    return sp.csc_array((B.transpose(0, 2, 1).ravel(), rows, 2 * np.arange(2 * M + 1)), shape=(2 * M, 2 * M))


def root_of(result, scale):
    """The root of a :func:`pymrm.newton` result, or an error."""
    if not result.success:
        raise RuntimeError(f"newton: {result.message}")
    if result.x.min() < -1e-6 * scale:
        raise RuntimeError(f"negative concentration {result.x.min():.1e} g/l")
    return result.x


def purities(E, R):
    """Eqs. 8 and 9 in percent from the product concentrations (A, B) of extract and raffinate."""
    return np.array([100.0 * E[0] / (E[0] + E[1]), 100.0 * R[1] / (R[0] + R[1])])


# ---------------------------------------------------------------------------------------------------------
# The switched ring
# ---------------------------------------------------------------------------------------------------------

class SwitchedRing:
    """A ring of ``sum(S)`` fixed columns of ``NP`` mixed tanks whose ports jump one column per switch.

    Unknown: concentrations ``c`` (g/l), shape ``(M, 2)``, tank first and component last, in the frame of the
    ports. Time is counted in switch periods. The first-order upwind face value is the physics of a tank (its
    outflow has the tank's own concentration), so the tanks are the model and not a grid.

    Parameters
    ----------
    case : Case
    S : int or sequence of int
        Columns in sections 1 to 4 (an int means the same number in each).
    NP : int
        Tanks per column.
    nt : int
        SDIRK2 steps per switch period.
    feed_late : int
        Defect: the feed's solute enters this many columns after its port.
    scheme : {'sdirk2', 'euler'}
        ``'euler'`` (backward Euler) is a defect for the time-order check.
    mean : {'stages', 'second'}
        ``'second'`` takes the product means from the second stage only, a defect for the balance.
    """

    def __init__(self, case, S, NP, nt, feed_late=0, scheme="sdirk2", mean="stages"):
        S = np.full(4, S) if np.isscalar(S) else np.array(S)
        self.case, self.S, self.NP, self.nt = case, S, NP, nt
        self.scheme, self.mean = scheme, mean
        self.M = M = int(S.sum()) * NP
        phi, cF = case.phi, np.array(case.cF)
        first = np.r_[0, np.cumsum(S)] * NP                      # first tank of each section
        x_f = np.arange(M + 1) / NP                              # length in columns
        # inlet: c = value handed in (the last tank closes the ring); outlet: the last tank's own value
        bc = ({"a": 0, "b": 1, "d": 1}, {"outflow": True})
        conv, conv_in, _ = construct_convflux_upwind((M, 2), x_f, bc=bc, v=1.0, axis=0,
                                                     shapes_d=((1, 2), (1, 2)))
        last = sp.eye_array(2, 2 * M, k=2 * M - 2, format="csc")
        face = conv + conv_in @ last                             # concentration at every face
        flow = np.r_[phi[3], np.repeat(phi, S * NP)]             # flow that arrives at each face
        div = construct_div((M, 2), x_f, nu=0, axis=0)
        # products leave at the inlet faces of sections 2 (extract) and 4 (raffinate)
        draw = np.zeros(2 * M)
        draw[2 * first[1]:2 * first[1] + 2] = NP * (phi[0] - phi[1])
        draw[2 * first[3]:2 * first[3] + 2] = NP * (phi[2] - phi[3])
        inlet = sp.eye_array(2 * M, 2 * M + 2, format="csc")
        self.A = sp.csc_array(div @ sp.diags_array(np.repeat(flow, 2), format="csc") @ face
                              + sp.diags_array(draw, format="csc") @ inlet @ face)
        self.b = np.zeros(2 * M)
        k = 2 * ((first[2] + feed_late * NP) % M)
        self.b[k:k + 2] = NP * (phi[2] - phi[1]) * cF
        self.iE, self.iR = 2 * (first[1] - 1), 2 * (first[3] - 1)
        # one sparsity pattern for every stage matrix: the operator plus the 2 by 2 blocks of the isotherm
        ones = block_diagonal(np.ones((M, 2, 2)))
        tag = sp.csc_array(abs(self.A) + ones)
        tag.sort_indices()
        cols = np.repeat(np.arange(2 * M), np.diff(tag.indptr))
        key = cols * 2 * M + tag.indices
        ops = self.A.copy()
        ops.sum_duplicates()
        self._op_data = np.zeros(tag.nnz)
        self._op_data[np.searchsorted(key, np.repeat(np.arange(2 * M), np.diff(ops.indptr)) * 2 * M
                                      + ops.indices)] = ops.data
        self._blocks = np.searchsorted(key, np.repeat(np.arange(2 * M), 2) * 2 * M + ones.indices)
        self._pattern = tag

    def content(self, c, jac_defect=False):
        """Solute per bed volume ``eps* c + (1 - eps*) n(c)`` and the 2 by 2 blocks of its derivative."""
        n, dn = loading(self.case, c.reshape(-1, 2), jac_defect)
        e = self.case.eps
        dn = (1.0 - e) * dn
        dn[:, [0, 1], [0, 1]] += e
        return e * c + (1.0 - e) * n.ravel(), dn

    def _matrix(self, dn, a):
        data = a * self._op_data
        data[self._blocks] += dn.transpose(0, 2, 1).ravel()
        J = self._pattern
        return sp.csc_array((data, J.indices, J.indptr), shape=J.shape)

    def stage_residual(self, c, rhs, a, jac_defect=False):
        """Residual ``w(c) + a A c - rhs`` of one implicit stage and its exact Jacobian."""
        w, dn = self.content(c, jac_defect)
        return w + a * (self.A @ c) - rhs, self._matrix(dn, a)

    def _stage(self, rhs, c, a):
        r = newton(self.stage_residual, c, args=(rhs, a), tol=1e-10 * self.case.cT, maxfev=30)
        return root_of(r, self.case.cT)

    def switch(self, c, sensitivity=False):
        """March one period with fixed ports, then shift the ports by one column.

        Returns
        -------
        c_new : ndarray
            State after the shift.
        products : ndarray, shape (2, 2)
            Period means of (A, B) in extract and raffinate.
        series : ndarray, shape (nt, 2, 2)
            The same concentrations at the end of every step.
        Y : ndarray or None
            Derivative of ``c_new`` with respect to ``c``.
        c_end : ndarray
            State before the shift.
        """
        dt = 1.0 / self.nt
        euler = self.scheme == "euler"
        a = dt if euler else GAMMA * dt
        w, dn = self.content(c)
        X = self._matrix(dn, 0.0).toarray() if sensitivity else None
        total, series = np.zeros((2, 2)), []

        def ports(v):
            return np.array([v[self.iE:self.iE + 2], v[self.iR:self.iR + 2]])
        Y, before = None, c                                      # both stages start from linear extrapolation in time
        for _ in range(self.nt):
            if euler:
                c2 = self._stage(w + a * self.b, c, a)
                total += dt * ports(c2)
                w, dn = self.content(c2)
                if sensitivity:
                    Y = sla.splu(self._matrix(dn, a)).solve(X)
            else:
                c1 = self._stage(w + a * self.b, c + GAMMA * (c - before), a)
                c2 = self._stage(w - (dt - a) * (self.A @ c1) + dt * self.b, c + (c1 - c) / GAMMA, a)
                total += dt * ports(c2) if self.mean == "second" else (dt - a) * ports(c1) + a * ports(c2)
                w, dn = self.content(c2)
                if sensitivity:
                    Y1 = sla.splu(self._matrix(self.content(c1)[1], a)).solve(X)
                    Y = sla.splu(self._matrix(dn, a)).solve(X - (dt - a) * (self.A @ Y1))
            if sensitivity:
                X = self._matrix(dn, 0.0) @ Y
            before, c = c, c2
            series.append(ports(c))
        k = 2 * self.NP
        return (np.roll(c, -k), total, np.array(series), None if Y is None else np.roll(Y, -k, axis=0), c)

    def _newton(self, c, tol):
        """Newton on ``c - shift(march(c))`` with the exact sensitivity of the march; returns c and Y."""
        eye, store = np.eye(2 * self.M), {}

        def fun(c):
            c_new, *_, Y, _ = self.switch(c, sensitivity=True)
            store["Y"] = Y
            return c - c_new, eye - Y
        r = newton(fun, c, tol=tol * self.case.cT, maxfev=40, bounds=(0.0, np.inf))
        return root_of(r, self.case.cT), store["Y"]

    def solve(self, c0, pre=5, tol=1e-11):
        """Cyclic steady state: the root of ``c - shift(march(c))``.

        With eight steps per period or more, newton first solves the same ring with a quarter of the steps
        and its exact sensitivity; that sensitivity is then the Jacobian for the root at the full number of
        steps. The root does not depend on the Jacobian, and the balance and the step test are checked on it.

        Parameters
        ----------
        c0 : ndarray, shape (M, 2)
        pre : int
            Plain switches before newton starts.

        Returns
        -------
        dict
            ``P`` (P_E, P_R in %), ``c`` and ``c_end`` (profiles just after and just before a shift),
            ``mean``, ``max`` and ``min`` of the products (the value just after the shift included),
            ``series`` (the products at the end of every step) and ``balance`` (largest relative error of the
            overall balance).
        """
        c = np.array(c0, float).ravel()
        coarse = self if self.nt < 8 else self._coarser(min(self.nt, max(self.nt // 4, (self.NP + 1) // 2)))
        for _ in range(pre):
            c = coarse.switch(c)[0]
        if coarse is self:
            c, Y = self._newton(c, tol)
        else:
            c, Y = coarse._newton(c, 1e-3)
            J = np.eye(2 * self.M) - Y
            r = newton(lambda c: (c - self.switch(c)[0], J), c, tol=tol * self.case.cT, maxfev=60,
                       bounds=(0.0, np.inf))
            c = root_of(r, self.case.cT)
        _, q, series, _, c_end = self.switch(c)
        phi, cF = self.case.phi, np.array(self.case.cF)
        gap = ((phi[0] - phi[1]) * q[0] + (phi[2] - phi[3]) * q[1]) / ((phi[2] - phi[1]) * cF) - 1.0
        first = np.array([[c[self.iE:self.iE + 2], c[self.iR:self.iR + 2]]])
        series = np.concatenate([first, series])
        out = dict(P=purities(*q), c=c.reshape(-1, 2), c_end=c_end.reshape(-1, 2), mean=q, series=series,
                   max=series.max(0), min=series.min(0), balance=float(np.abs(gap).max()))
        return out

    def eigenvalue(self, c):
        """Largest eigenvalue modulus of the switch map at the state ``c``."""
        return float(np.abs(np.linalg.eigvals(self.switch(np.ravel(c), sensitivity=True)[3])).max())

    def _coarser(self, nt):
        """The same ring with ``nt`` steps per period."""
        twin = object.__new__(SwitchedRing)
        twin.__dict__.update(self.__dict__, nt=nt)
        return twin


# ---------------------------------------------------------------------------------------------------------
# The true moving bed
# ---------------------------------------------------------------------------------------------------------

class MovingBed:
    """Steady true moving bed: four sections of ``N`` cells with Fickian dispersion ``phi_j / (2 P)``.

    Unknown: cell concentrations, shape ``(4, N, 2)`` (section, position, component), followed by the four
    node concentrations, shape ``(4, 2)``; node j is the inlet of section j. The operators are assembled once.
    """

    def __init__(self, N):
        self.N = N
        x_f = np.linspace(0.0, 1.0, N + 1)
        node = {"a": 0, "b": 1, "d": 1}                          # c = node value at both ends of a section
        grad, g0, g1 = construct_grad((4, N, 2), x_f, bc=(node, node), axis=1, shapes_d=((4, 1, 2), (4, 1, 2)))
        self.div = construct_div((4, N, 2), x_f, nu=0, axis=1)
        e2, e4 = sp.eye_array(2, format="csc"), sp.eye_array(4, format="csc")
        above = sp.kron(sp.csc_array(np.roll(np.eye(4), 1, axis=1)), e2, format="csc")   # node j + 1
        inner = np.r_[0.0, np.full(N - 1, 0.5), 0.0]             # mean of the two cells at interior faces
        mid = sp.diags_array(inner, format="csc") @ (sp.eye_array(N + 1, N, format="csc")
                                                     + sp.eye_array(N + 1, N, k=-1, format="csc"))

        def lift(M):
            return sp.kron(e4, sp.kron(M, e2, format="csc"), format="csc")
        bottom = lift(sp.eye_array(N + 1, 1, format="csc"))
        top = lift(sp.eye_array(N + 1, 1, k=-N, format="csc"))
        self.face = sp.hstack([lift(mid), bottom + top @ above], format="csc")           # face values
        self.grad = sp.hstack([grad, g0 + g1 @ above], format="csc")
        # rows: cell balances, then node balances (arriving from the section below minus leaving upward)
        self.rows = sp.vstack([self.div, above.T @ top.T - bottom.T], format="csc")

    def residual(self, z, case, P, jac_defect=False):
        """Balances of the cells and the nodes, and the exact Jacobian."""
        nf = 2 * (self.N + 1)
        e, phi = 1.0 - case.eps, case.phi
        cf = self.face @ z
        n, dn = loading(case, cf.reshape(-1, 2), jac_defect)
        disp = np.repeat(phi / (2.0 * P), nf)
        net = phi - case.eps                                     # (1 - eps*) m_j, Eq. 7
        flux = np.repeat(net, nf) * cf - e * n.ravel() - disp * (self.grad @ z)
        dn = -e * dn
        dn[:, [0, 1], [0, 1]] += np.repeat(net, self.N + 1)[:, None]
        dflux = block_diagonal(dn) @ self.face - sp.diags_array(disp, format="csc") @ self.grad
        draw = np.zeros(8 * self.N + 8)
        draw[-8:] = np.repeat([0.0, phi[0] - phi[1], 0.0, phi[2] - phi[3]], 2)
        g = self.rows @ flux - draw * z
        g[-4:-2] += (phi[2] - phi[1]) * np.array(case.cF)
        return g, self.rows @ dflux - sp.diags_array(draw, format="csc")

    def solve(self, case, P, z0):
        """Steady state from ``z0``; returns ``(purities, z)``."""
        r = newton(self.residual, z0, args=(case, P), tol=1e-10 * case.cT, maxfev=200, bounds=(0.0, np.inf))
        z = root_of(r, case.cT)
        nodes = z[-8:].reshape(4, 2)
        return purities(nodes[1], nodes[3]), z

    def on_grid(self, z, N):
        """A state of ``N`` cells per section moved to this grid."""
        if N == self.N:
            return z
        x, xc = (np.arange(self.N) + 0.5) / self.N, (np.arange(N) + 0.5) / N
        cells = z[:-8].reshape(4, N, 2)
        new = [[np.interp(x, xc, cells[j, :, k]) for k in range(2)] for j in range(4)]
        return np.r_[np.array(new).transpose(0, 2, 1).ravel(), z[-8:]]

    def tanks(self, z, counts):
        """Averages over ``counts[j]`` equal pieces of section j, shape ``(sum(counts), 2)``: a ring's start."""
        x_f = np.linspace(0.0, 1.0, self.N + 1)
        cells, out = z[:-8].reshape(4, self.N, 2), []
        for j, n in enumerate(counts):
            total = np.vstack([np.zeros((1, 2)), np.cumsum(cells[j], axis=0) / self.N])
            q = np.linspace(0.0, 1.0, n + 1)
            out.append(np.column_stack([np.diff(np.interp(q, x_f, total[:, k])) * n for k in range(2)]))
        return np.vstack(out)


def balance_moving_bed(case, z):
    """Largest relative error of the overall balance of a moving-bed state."""
    nodes, phi = z[-8:].reshape(4, 2), case.phi
    q = (phi[0] - phi[1]) * nodes[1] + (phi[2] - phi[3]) * nodes[3]
    return float(np.abs(q / ((phi[2] - phi[1]) * np.array(case.cF)) - 1.0).max())


# ---------------------------------------------------------------------------------------------------------
# The cascade of equilibrium stages
# ---------------------------------------------------------------------------------------------------------

def stage_cascade(case, N, c0, feed_late=0):
    """True moving bed as a countercurrent cascade of ``N`` equilibrium stages per section.

    Stage k: ``in_k c[k-1] + n(c[k+1]) + feed = m_k c[k] + n(c[k])``. The liquid ratio ``m_j`` runs down the ring,
    the loading runs the other way. A stage that follows an outlet receives what the outlet leaves; desorbent
    and feed add liquid.

    Parameters
    ----------
    c0 : ndarray, shape (4 N, 2)
        Start of the iteration.
    feed_late : int
        Stages by which the feed enters after the first stage of section 3 (a defect).

    Returns
    -------
    P : ndarray
        Extract and raffinate purity (%).
    balance : float
        Largest relative error of the overall balance of the two components.
    """
    M, m = 4 * N, np.array(case.m)
    own = np.repeat(m, N)
    from_above = own.copy()
    from_above[::N] = np.minimum(np.roll(m, 1), m)
    if feed_late:                                                # the feed liquid joins later: section 2 runs on
        own[2 * N:2 * N + feed_late] = from_above[2 * N + 1:2 * N + feed_late + 1] = m[1]
    one = np.ones(M)                                             # offsets M - 1 and 1 - M close the ring
    liquid = sp.diags_array([-own, from_above[1:], from_above[:1]], offsets=[0, -1, M - 1], format="csc")
    solid = sp.diags_array([-one, one[1:], one[:1]], offsets=[0, 1, 1 - M], format="csc")
    pair = sp.eye_array(2, format="csc")
    L, G = sp.kron(liquid, pair, format="csc"), sp.kron(solid, pair, format="csc")
    feed = np.zeros((M, 2))
    feed[2 * N + feed_late] = (m[2] - m[1]) * np.array(case.cF)

    def balances(c):
        n, dn = loading(case, c.reshape(M, 2))
        return L @ c.ravel() + G @ n.ravel() + feed.ravel(), L + G @ block_diagonal(dn)
    scale = max(case.cF)
    c = root_of(newton(balances, c0.ravel(), tol=1e-11 * scale, maxfev=60, stagnation=True), scale).reshape(M, 2)
    E, R = c[N - 1], c[3 * N - 1]
    error = ((m[0] - m[1]) * E + (m[2] - m[3]) * R) / ((m[2] - m[1]) * np.array(case.cF)) - 1.0
    return purities(E, R), float(np.abs(error).max())


# ---------------------------------------------------------------------------------------------------------
# A cache of solves, and the equivalent number of tanks
# ---------------------------------------------------------------------------------------------------------

def steps(S, product=120):
    """Steps per period for S columns per section: ``steps * S`` is ``product`` (rounded up, at least 2 steps)."""
    return max(2, int(np.ceil(product / S)))


class Lab:
    """Solves each ring and each moving bed once per run of the page and keeps the results."""

    def __init__(self):
        self._beds, self._z, self._rings, self._stages = {}, {}, {}, {}
        self.worst_balance = 0.0

    def grid(self, N):
        """The moving bed with N cells per section."""
        if N not in self._beds:
            self._beds[N] = MovingBed(N)
        return self._beds[N]

    def bed(self, case, P, N=240):
        """Purities (%) and state of the moving bed, by continuation in P from a uniform state at P = 1."""
        N = max(N, P)
        if (case, P, N) not in self._z:
            lower = [k[1] for k in self._z if k[0] == case and k[2] == N and k[1] <= P]
            if lower:
                P0 = max(lower)
                z = self._z[case, P0, N][1]
            else:
                P0, z = 1, np.tile(np.array(case.cF) / 2.0, 4 * N + 4)
                z = self._store(case, P0, N, z)
            while P0 < P:
                P0 = min(2 * P0, P)
                z = self._store(case, P0, N, z)
        return self._z[case, P, N]

    def _store(self, case, P, N, z0):
        p, z = self.grid(N).solve(case, P, z0)
        self.worst_balance = max(self.worst_balance, balance_moving_bed(case, z))
        self._z[case, P, N] = (p, z)
        return z

    def ring(self, case, S, NP, nt=None, start=None, **defect):
        """Cyclic steady state of a switched ring; ``nt`` defaults to ``steps * S = 120``.

        The iteration starts from the moving-bed profile, or from ``start``, shape (tanks, 2). The state does not
        depend on it.
        """
        layout = (S,) * 4 if np.isscalar(S) else tuple(S)
        nt = steps(min(layout) if np.isscalar(S) else 3) if nt is None else nt
        key = (case, layout, NP, nt, tuple(sorted(defect.items())))
        if key not in self._rings:
            counts = np.array(layout) * NP
            P = int(round(counts.mean()))
            c0 = self.grid(240).tanks(self.bed(case, min(P, 240))[1], counts) if start is None else start
            r = SwitchedRing(case, layout, NP, nt, **defect).solve(c0)
            if not defect:
                self.worst_balance = max(self.worst_balance, r["balance"])
            self._rings[key] = r
        return self._rings[key]

    def fine(self, case, P, product=120):
        """Purities of the ring whose ports jump one tank at a time (S = P, one tank per column)."""
        return self.ring(case, P, 1, nt=steps(P, product))["P"]

    def stages(self, case, N, feed_late=0):
        """Purities of the cascade of N equilibrium stages per section, started from the moving-bed profile."""
        if (case, N, feed_late) not in self._stages:
            c0 = self.grid(240).tanks(self.bed(case, min(N, 240))[1], np.full(4, N))
            p, error = stage_cascade(case, N, c0, feed_late)
            if not feed_late:
                self.worst_balance = max(self.worst_balance, error)
            self._stages[case, N, feed_late] = p
        return self._stages[case, N, feed_late]

    def equivalent(self, case, target, k, P_own, reference=None, step=None):
        """Tanks per section at which the reference gives the purity ``target``.

        Walks down from ``P_own`` over integer P to the first interval that brackets the target, and finds the
        root on a monotone cubic through the four nodes around it.

        Parameters
        ----------
        target : float
            Purity (%); ``k`` is 0 for the extract and 1 for the raffinate.
        reference : callable, optional
            ``reference(case, P) -> (P_E, P_R)``; default :meth:`fine`.

        Returns
        -------
        float
            ``nan`` when no interval below ``P_own`` brackets the target, or when the purity is not monotone
            over the nodes used.
        """
        reference = self.fine if reference is None else reference
        step = max(1, P_own // 20) if step is None else step
        value = {}

        def f(P):
            if P not in value:
                value[P] = reference(case, P)[k] - target
            return value[P]
        P = P_own
        while P - step >= 4 and f(P) * f(P - step) > 0:
            P -= step
        if P - step < 4:
            return np.nan
        nodes = np.array([P - 2 * step, P - step, P, P + step])
        nodes = nodes[nodes >= 3]
        g = np.array([f(int(n)) for n in nodes])
        if not (np.all(np.diff(g) > 0) or np.all(np.diff(g) < 0)):
            return np.nan
        roots = find_roots(PchipInterpolator(nodes, g), float(P - step), float(P))["roots"]
        if len(roots) != 1:
            raise RuntimeError(f"equivalent tanks: {len(roots)} roots")
        return roots[0]


# ---------------------------------------------------------------------------------------------------------
# The studies of the page: each returns numbers, with its defects as arguments
# ---------------------------------------------------------------------------------------------------------

RUNS = ("1", "2", "3", "X")
PRODUCTS = ("E", "R")                                            # index 0 extract, 1 raffinate


def printed_case(runs, name, feed_share=0.5, **m):
    """Case of a printed row: ``runs[name]`` holds ``cT`` and ``m``; keywords replace single ratios."""
    system = EMD if name in ("X", "optimum") else EPOXIDE
    case = make_case(system, runs[name]["cT"], runs[name]["m"], feed_share)
    return case.with_m(**m) if m else case


def study_inputs(runs, feed_share=0.5, x_row="X", run3_m3=None):
    """Printed brackets and optimum, and the place of the runs at their rounding corners (C1 to C3)."""
    out = {}
    cases = {n: printed_case(runs, n, feed_share) for n in RUNS}
    o = optimum(cases["X"])
    made = [("m1,min, epoxide", cases["1"].g[0], runs["1"]["m1min"])]
    made += [(f"m4,max, run {n}", m4_max(cases[n]), runs[n]["m4max"]) for n in "123"]
    made += [(f"m{j + 1}, optimum", o[j], runs["optimum"]["m_text"][j]) for j in range(4)]
    out["digits"] = [(label, value, text, f"{value:.{len(text.split('.')[1])}f}" == text)
                     for label, value, text in made]
    out["c1_count"] = sum(row[3] for row in out["digits"])
    ratios = {}
    for n in "123":
        m = list(runs[n]["m"])
        if n == "3" and run3_m3 is not None:
            m[2] = run3_m3
        ratios[n] = np.array([feed_ratio(c) for c in corner_cases(EPOXIDE, HALF_EPOXIDE, runs[n]["cT"], m)[1]])
        out[f"c3_run{n}_min"], out[f"c3_run{n}_max"] = ratios[n].min(), ratios[n].max()
    corners = corner_cases(EMD, HALF_EMD, runs["X"]["cT"], runs[x_row]["m"])[1]
    ratio = np.array([feed_ratio(c) for c in corners])
    over4 = np.array([c.m[3] - m4_max(c) for c in corners])
    over1 = np.array([c.m[0] - c.g[0] - c.h for c in corners])
    out.update(c2_count=int(np.sum((ratio > 1.0) & (over4 > 0.0))), c2_corners=len(corners),
               c2_ratio_min=ratio.min(), c2_m4_min=over4.min(), c2_m1_max=over1.max())
    phi_x, phi_o = printed_case(runs, x_row).phi, printed_case(runs, "optimum").phi
    out["c2_flow3_percent"], out["c2_flow4_percent"] = 100.0 * (phi_x / phi_o - 1.0)[2:]
    return out


def study_equilibrium_corners(runs):
    """Range of the closed raffinate purity, and the number of corners without A in the raffinate, over the rounding corners of runs 1 to 3."""
    out = {}
    for n in "123":
        p = np.array([equilibrium_purities(c)[:2] for c in
                      corner_cases(EPOXIDE, HALF_EPOXIDE, runs[n]["cT"], runs[n]["m"])[1]])
        out[n] = dict(pure=int(np.isnan(p[:, 0]).sum()), corners=len(p), PR=(p[:, 1].min(), p[:, 1].max()))
    return out


def bed_reference(lab):
    """The Fickian moving bed as reference for :meth:`Lab.equivalent`."""
    return lambda case, P: lab.bed(case, P)[0]


def fine_reference(lab, product):
    """The finest port motion with ``steps * S = product`` as reference for :meth:`Lab.equivalent`."""
    return lambda case, P: lab.fine(case, P, product)


def stage_equivalents(lab, case, S, NP, start=130, **defect):
    """Equilibrium stages per section with which the cascade gives the purities of one ring, (E, R).

    ``nan`` where the cascade does not reach the purity over 4 to ``start`` stages.
    """
    p = lab.ring(case, S, NP)["P"]
    return np.array([lab.equivalent(case, p[k], k, start, lambda c, N: lab.stages(c, N, **defect), step=10) for k in (0, 1)])


def cost(lab, case, S, NP, reference=None, **defect):
    """Purities of one ring, of the reference with the same tanks, and the tanks the ring is worth.

    Returns
    -------
    dict
        ``P`` ring, ``ref`` reference, ``cost = P - ref`` (points), ``tanks`` and ``share`` (%), each (E, R).
    """
    P_own = S * NP
    ref = lab.fine if reference is None else reference
    p = lab.ring(case, S, NP, **defect)["P"]
    tanks = np.array([lab.equivalent(case, p[k], k, P_own, reference) for k in (0, 1)])
    return dict(P=p, ref=ref(case, P_own), cost=p - ref(case, P_own), tanks=tanks, share=100.0 * tanks / P_own)


def reference_peak(lab, case, k, P_own, P_low=5):
    """Largest purity of the finest port motion over integer P from ``P_low`` to ``P_own``.

    Scans every second P, asserts one change of sign of the differences, then looks at both neighbours.
    """
    P = np.arange(P_own, P_low - 1, -2)[::-1]
    v = np.array([lab.fine(case, int(n))[k] for n in P])
    if np.sum(np.diff(np.sign(np.diff(v))) != 0) != 1:
        raise RuntimeError("the reference purity has no single interior maximum")
    i = int(v.argmax())
    near = {int(n): lab.fine(case, int(n))[k] for n in (P[i] - 1, P[i], P[i] + 1)}
    best = max(near, key=near.get)
    return best, near[best]


def study_limit(lab, case, ladder=(120, 240, 480, 960), w1_defect=False):
    """Gap in P_E (points) between the closed form and the moving bed along P (C4)."""
    exact = equilibrium_purities(case, w1_defect)[0]
    gap = np.array([exact - lab.bed(case, P)[0][0] for P in ladder])
    return gap, gap[:-1] / gap[1:]


def self_orders(values):
    """Orders from three levels with ratio 2: ``log2(|q1 - q2| / |q2 - q3|)`` per component."""
    q1, q2, q3 = (np.asarray(v) for v in values)
    return np.log2(np.abs(q1 - q2) / np.abs(q2 - q3))


def port_ladder(lab, case, S_values, P=60, feed_port_late=0):
    """Purities at P tanks per section for several S; ``feed_port_late`` columns lengthen section 2 and
    shorten section 3 (a feed port in the wrong place, a defect)."""
    k = feed_port_late
    return np.array([lab.ring(case, (S, S + k, S - k, S) if k else S, P // S, nt=steps(S))["P"] for S in S_values])


def study_corners_x(lab, runs, row="X", P=120, signs=None):
    """Range of the moving-bed purities over the rounding corners of the ten printed inputs (C9).

    With ``signs`` only those corners are solved. Returns the extremes and the four corners that give them.
    """
    keys = (EMD, HALF_EMD, runs["X"]["cT"], runs[row]["m"])
    signs = corner_cases(*keys)[0] if signs is None else signs
    grid, z0 = lab.grid(120), lab.bed(printed_case(runs, row), P, 120)[1]
    p = np.array([grid.solve(corner_case(*keys, s), P, z0)[0] for s in signs])
    ends = np.array([signs[p[:, 0].argmin()], signs[p[:, 0].argmax()], signs[p[:, 1].argmin()], signs[p[:, 1].argmax()]])
    return dict(PE=(p[:, 0].min(), p[:, 0].max()), PR=(p[:, 1].min(), p[:, 1].max()), ends=ends, n=len(p))


def study_one_input(lab, runs, percent=1.0, P=120):
    """Change of run X's moving-bed purities (points) for each input moved by plus and minus ``percent``."""
    base = printed_case(runs, "X")
    p0, z0 = lab.bed(base, P)
    grid, rows = lab.grid(240), {}
    for key in list(HALF_EMD) + ["m1", "m2", "m3", "m4"]:
        change = []
        for s in (1, -1):
            f = 1.0 + 0.01 * s * percent
            if key[0] == "m":
                case = base.with_m(**{key: base.m[int(key[1]) - 1] * f})
            else:
                printed = dict(EMD, cT=runs["X"]["cT"])
                printed[key] *= f
                case = make_case(printed, printed.pop("cT"), base.m)
            change.append(grid.solve(case, P, z0)[0] - p0)
        rows[key] = np.array(change)
    return rows


def study_shift(lab, runs, pairs, shifts, tanks):
    """Largest miss (points) of the pairs of runs 1 and 3 against the moving bed with all m shifted (C14).

    Returns
    -------
    ndarray, shape (len(shifts), len(tanks), 2)
        One miss per run; a common shift is judged by the larger of the two.
    """
    return np.array([[[np.abs(lab.bed(printed_case(runs, n).shifted(d), P)[0] - pairs[n]).max() for n in "13"]
                      for P in tanks] for d in shifts])


def least_feed_share_of_A(PE, PR):
    """Least share of A in the feed of a unit with these two purities (%), at a periodic state.

    The feed is a mixture of the two products, so its share of A lies between ``1 - P_R`` and ``P_E``.
    """
    return min(PE, 100.0 - PR) / 100.0


def swing(ring_result):
    """``(max - min) / mean`` of A in the extract within one period."""
    return (ring_result["max"][0, 0] - ring_result["min"][0, 0]) / ring_result["mean"][0, 0]


def study_jacobians(lab, case, jac_defect=False):
    """Largest relative error of the ring's stage Jacobian and of the moving bed's (``check_jacobian``)."""
    ring = SwitchedRing(case, 3, 4, 8)
    c = 0.5 * case.cT * (1.0 + 0.5 * np.sin(np.arange(2 * ring.M)))
    bed = lab.grid(24)
    z = 0.5 * case.cT * (1.0 + 0.5 * np.sin(np.arange(8 * 24 + 8)))
    e1 = check_jacobian(lambda v: ring.stage_residual(v, 0.0 * v, 0.03, jac_defect), c)["max_rel_error"]
    e2 = check_jacobian(lambda v: bed.residual(v, case, 30, jac_defect), z)["max_rel_error"]
    return max(e1, e2)

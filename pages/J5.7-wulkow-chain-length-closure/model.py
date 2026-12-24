"""Wulkow (1996), Eq. 12: radical polymerisation with transfer to polymer, as moment equations and as full distributions.

Two routes to the averages of the dead polymer:

* ``solve_moments``: the moments up to order 4 of the growing chains and of ALL chains (11 ODEs, SciPy). The third moment
  of the dead chains comes from its own balance (``closure="free"``) or from the relation of Hulburt and Katz.
* ``ChainLengthModel``: the concentrations of growing and dead chains on a graded grid in the chain length, with pymrm
  operators for the propagation and ``pymrm.newton`` for each implicit stage.

Concentrations are in the unit of the printed M(0) = 10; the paper prints no unit. Time is in s.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags_array
from scipy.special import gammaincc, gammaln

from pymrm import construct_convflux_upwind, construct_div, construct_grad, newton
from pymrm.checks import check_jacobian, find_roots


@dataclass(frozen=True)
class Kinetics:
    """Constants of Eq. 12 as printed on pp. 412 and 413, and the page's choices.

    Attributes
    ----------
    ks, kp, kf, kt0, kl : float
        Initiation, propagation, transfer to monomer, termination, transfer to polymer.
    pair_share : float
        Share of combination in the termination, ``ktc = pair_share * kt``.
    gel : {'none', 'exp', 'lin'}
        Termination constant ``kt0``, ``kt0 exp(-X)`` (text, p. 412) or ``kt0 (1 - X)`` (label in Table 3).
    alpha : float
        Exponent of the chain-length dependent termination ``kt0 / (s + r)**alpha`` (distribution route only).
    law : {'I', 'IM', 'IMrel'}
        Rate of initiation ``ks I`` (the page's reading), ``ks I M`` (as printed) or ``ks I M / M(0)``.
    """

    ks: float = 1e-4
    kp: float = 200.0
    kf: float = 0.01
    kt0: float = 3e7
    kl: float = 0.0
    pair_share: float = 2 / 3
    gel: str = "none"
    alpha: float = 0.0
    law: str = "I"
    I0: float = 0.01
    M0: float = 10.0
    t_end: float = 150000.0

    def initiation(self, I, M):
        """Rate of initiation and its derivatives to I and M."""
        if self.law == "I":
            return self.ks * I, self.ks, 0.0
        k = self.ks / (self.M0 if self.law == "IMrel" else 1.0)
        return k * I * M, k * M, k * I

    def termination(self, M):
        """Termination constant at monomer concentration ``M`` and its derivative to ``M``."""
        X = 1 - M / self.M0
        if self.gel == "exp":
            return self.kt0 * np.exp(-X), self.kt0 * np.exp(-X) / self.M0
        if self.gel == "lin":
            return self.kt0 * (1 - X), self.kt0 / self.M0
        return self.kt0, 0.0


BASIC = Kinetics()
RUNS = {
    "Basic model": BASIC,
    "Gel-effect": replace(BASIC, gel="exp"),
    "Termination": replace(BASIC, alpha=0.4, kt0=5e8),
    "Transfer": replace(BASIC, kl=0.5),
}

# ---------------------------------------------------------------------------------------------- moment equations

# I, M, l0..l3 (growing chains), T0..T4 (all chains)
MOMENT_SCALE = np.array([1e-2, 10.0] + [1e-9 * 1e3**k for k in range(4)] + [1e-2 * 1e3**k for k in range(5)])


def relation(m0, m1, m2, two=2.0):
    """Closing relation of Hulburt and Katz (1964), Eq. 3.14; ``two`` is its factor 2 (1 only as a defect)."""
    if m0 <= 1e-30 or m1 <= 1e-30:
        return 0.0
    return m2 * (two * m2 * m0 - m1 * m1) / (m1 * m0)


@dataclass(frozen=True)
class Closure:
    """How the third moment of the dead chains is supplied, and the defects of the break table.

    Attributes
    ----------
    kind : {'free', 'T3', 'relation'}
        ``free``: m3 = T3 - l3 from the balances over all chains. ``T3``: the same with the growing share l3 dropped.
        ``relation``: the relation of Hulburt and Katz.
    factor : float
        Multiplies the third moment that ``kind`` supplies.
    two : float
        The factor 2 inside the relation.
    leak : float
        Defect: the dead chains lose only ``1 - leak`` of the squared length that the growing chains gain.
    pair_l1 : float
        Defect: multiplies the combination term ``ktc l1**2`` in the second moment.
    """

    kind: str = "free"
    factor: float = 1.0
    two: float = 2.0
    leak: float = 0.0
    pair_l1: float = 1.0


FREE = Closure()
RELATION = Closure(kind="relation")


def moment_rhs(y, kin, clo):
    """Right-hand side of the 11 moment equations, unscaled. All sums over chains follow from Eq. 12."""
    I, M, l0, l1, l2, l3, T0, T1, T2, T3, T4 = y
    m0, m1, m2 = T0 - l0, T1 - l1, T2 - l2
    m3 = clo.factor * (relation(m0, m1, m2, clo.two) if clo.kind == "relation" else T3 - l3 * (clo.kind == "free"))
    R = kin.initiation(I, M)[0]
    kt = kin.termination(M)[0]
    ktc = kin.pair_share * kt
    p, f, b, kl = kin.kp * M, kin.kf * M, kt * l0, kin.kl
    return np.array([
        -R,
        -R - (kin.kp + kin.kf) * M * l0,
        R - b * l0,
        R + p * l0 + f * (l0 - l1) - b * l1 + kl * (l0 * m2 - m1 * l1),
        R + p * (2 * l1 + l0) + f * (l0 - l2) - b * l2 + kl * (l0 * m3 - m1 * l2),
        R + p * (3 * l2 + 3 * l1 + l0) + f * (l0 - l3) - b * l3 + kl * (l0 * T4 - m1 * l3),
        R + f * l0 - ktc / 2 * l0**2,
        R + p * l0 + f * l0,
        R + p * (2 * l1 + l0) + f * l0 + clo.pair_l1 * ktc * l1**2 + clo.leak * kl * l0 * m3,
        R + p * (3 * l2 + 3 * l1 + l0) + f * l0 + 3 * ktc * l1 * l2,
        R + p * (4 * l3 + 6 * l2 + 4 * l1 + l0) + f * l0 + ktc * (4 * l1 * l3 + 3 * l2**2),
    ])


def moment_averages(y, kin, two=2.0):
    """Averages of the dead chains from one state of the 11 moments."""
    I, M, l0, l1, l2, l3, T0, T1, T2, T3, T4 = y
    m0, m1, m2, m3 = T0 - l0, T1 - l1, T2 - l2, T3 - l3
    return {"X": 1 - M / kin.M0, "Pn": m1 / m0, "Pw": m2 / m1, "D": m2 * m0 / m1**2, "Pz": m3 / m2,
            "Pz_relation": relation(m0, m1, m2, two) / m2, "live_share": l2 / T2, "m0": m0, "m1": m1}


def solve_moments(kin=BASIC, clo=FREE, times=None, rtol=1e-10):
    """Integrate the moment equations from no chains at all.

    Parameters
    ----------
    kin : Kinetics
    clo : Closure
    times : sequence of float, optional
        Times at which the averages are returned; default the end of the batch.

    Returns
    -------
    dict or list of dict
        ``moment_averages`` at the end, or one dictionary per entry of ``times``.
    """
    y0 = np.zeros(11)
    y0[:2] = kin.I0, kin.M0
    t_eval = [kin.t_end] if times is None else list(times)
    sol = solve_ivp(lambda t, z: moment_rhs(z * MOMENT_SCALE, kin, clo) / MOMENT_SCALE, (0.0, t_eval[-1]),
                    y0 / MOMENT_SCALE, method="BDF", rtol=rtol, atol=1e-14, t_eval=t_eval)
    if sol.status != 0:
        raise RuntimeError(f"moment equations: {sol.message}")
    out = [moment_averages(z * MOMENT_SCALE, kin, clo.two) for z in sol.y.T]
    return out[0] if times is None else out


def growing_quasi_steady(M, I, kin):
    """Growing-chain sums used by the two reduced studies: l0, and the loss frequency without transfer to polymer."""
    l0 = np.sqrt(kin.ks * I / kin.kt0)
    return l0, kin.kf * M + kin.kt0 * l0


BLOWUP_T2 = 1e12                        # second moment at which a run of the order study counts as run away (CHOSEN)


def _reduced_conditions(kin):
    """Stop for the settings of ``Kinetics`` that the reduced studies do not have."""
    if kin.law != "I" or kin.gel != "none" or kin.alpha:
        raise ValueError("needs the rate ks I and a constant kt")


def order_study(kin, power, factor, k_attack, blowup=False):
    """Weight average when the rate of attack goes as ``k_attack * r**power`` (growing chains quasi-steady, l2 dropped).

    With ``power = 1`` the balance of l1 needs m2, with ``power = 2`` it needs m3, taken as ``factor`` times the relation.
    With ``blowup`` the return value is the time at which T2 passes ``BLOWUP_T2``, or the end of the batch if it does not.
    Needs the rate ``ks I`` and a constant ``kt``.
    """
    _reduced_conditions(kin)
    scale = np.array([10.0, 1e-2, 1e4])

    def rhs(t, z):
        M, T0, T2 = z * scale
        I = kin.I0 * np.exp(-kin.ks * t)
        l0, loss = growing_quasi_steady(M, I, kin)
        T1, R = kin.M0 - M, kin.ks * I
        gain, attacked = (T2, T1) if power == 1 else (factor * relation(T0, T1, T2), T2)
        l1 = (R + (kin.kp + kin.kf) * M * l0 + k_attack * l0 * gain) / (loss + k_attack * attacked)
        ktc = kin.pair_share * kin.kt0
        return np.array([-R - (kin.kp + kin.kf) * M * l0, R + kin.kf * M * l0 - ktc / 2 * l0**2,
                         R + kin.kp * M * (2 * l1 + l0) + kin.kf * M * l0 + ktc * l1**2]) / scale

    def run_away(t, z):
        return z[2] * scale[2] - BLOWUP_T2

    run_away.terminal = True
    sol = solve_ivp(rhs, (0.0, kin.t_end), np.array([kin.M0, 0.0, 0.0]) / scale, method="LSODA", rtol=1e-10, atol=1e-13,
                    events=run_away if blowup else None)
    if sol.status < 0:
        raise RuntimeError(f"order study: {sol.message}")
    if blowup:
        return float(sol.t[-1])
    M, _, T2 = sol.y[:, -1] * scale
    return T2 / (kin.M0 - M)


def three_equations(kin):
    """Weight average from ODEs for M, T0 and T2 only, with no closure (reuse advice).

    The balance over all chains contains no transfer to polymer; the squared length of the growing chains is dropped. Needs
    the rate ``ks I``, a constant ``kt`` and an attack proportional to the length.
    """
    _reduced_conditions(kin)
    return order_study(kin, 1, 0.0, kin.kl)


def inverse_second_moment(kl, kin=BASIC, t_switch=1000.0):
    """1/T2 at the end of the batch (growing chains quasi-steady, l2 dropped); negative when T2 diverged on the way.

    The inverse passes through zero smoothly, so the divergence is an ordinary root in ``kl``. Needs the rate ``ks I``
    and a constant ``kt``.
    """
    _reduced_conditions(kin)
    ktc = kin.pair_share * kin.kt0

    def rates(t, M):
        I = kin.I0 * np.exp(-kin.ks * t)
        l0, loss = growing_quasi_steady(M, I, kin)
        R, w = kin.ks * I, loss + kl * (kin.M0 - M)
        c0, c1 = (R + (kin.kp + kin.kf) * M * l0) / w, kl * l0 / w          # l1 = c0 + c1 T2
        return -R - (kin.kp + kin.kf) * M * l0, c0, c1, R + kin.kp * M * l0 + kin.kf * M * l0, 2 * kin.kp * M

    def direct(t, y):
        dM, c0, c1, a, g = rates(t, y[0])
        l1 = c0 + c1 * y[1]
        return [dM, a + g * l1 + ktc * l1**2]

    def inverse(t, y):
        dM, c0, c1, a, g = rates(t, y[0])
        u = y[1]
        n1 = c0 * u + c1                                                     # l1 u
        return [dM, -(a * u**2 + g * n1 * u + ktc * n1**2)]

    s = solve_ivp(direct, (0.0, t_switch), [kin.M0, 0.0], method="LSODA", rtol=1e-11, atol=1e-10)
    s = solve_ivp(inverse, (t_switch, kin.t_end), [s.y[0, -1], 1 / s.y[1, -1]], method="LSODA", rtol=1e-11, atol=1e-16)
    if s.status != 0:
        raise RuntimeError(f"divergence study: {s.message}")
    return s.y[1, -1]


def critical_kl(kin=BASIC, lo=0.5, hi=2.0):
    """Transfer constant at which the second moment just diverges at the end of the batch."""
    out = find_roots(lambda k: 1e4 * inverse_second_moment(k, kin), lo, hi, n_scan=16, xtol=1e-8)
    if len(out["roots"]) != 1 or out["failed"]:
        raise RuntimeError(f"critical kl: {out['message']}")
    return out["roots"][0]


def start_values(kin=BASIC):
    """Constant conditions of t = 0: ratio of the geometric growing chains, and P_n, P_w of the dead chains they make."""
    R = kin.initiation(kin.I0, kin.M0)[0]
    l0 = np.sqrt(R / kin.kt0)
    p, f, b = kin.kp * kin.M0, kin.kf * kin.M0, kin.kt0 * l0
    ratio = p / (p + f + b)
    l1, l2 = l0 / (1 - ratio), l0 * (1 + ratio) / (1 - ratio)**2
    ktc = kin.pair_share * kin.kt0
    d0, d1, d2 = f * l0 + b * l0 - ktc / 2 * l0**2, f * l1 + b * l1, f * l2 + b * l2 + ktc * l1**2
    return ratio, d1 / d0, d2 / d1


# ------------------------------------------------------------------------------- gamma distribution of the relation

class GammaDistribution:
    """Gamma density with the number m0 and the averages P_n and P_w: the distribution behind Eq. 3.14.

    Parameters
    ----------
    m0, Pn, Pw : float
        Number of chains, number and weight average.
    """

    def __init__(self, m0, Pn, Pw):
        self.m0, self.Pn = m0, Pn
        self.shape = 1 / (Pw / Pn - 1)
        self.scale = Pn / self.shape

    def mass_above(self, s):
        """Share of the mass in chains longer than ``s``."""
        return gammaincc(self.shape + 1, np.asarray(s) / self.scale)

    def s2D(self, s):
        """``s**2`` times the density, the ordinate of Figs. 5 to 7."""
        x = np.asarray(s) / self.scale
        return self.m0 * self.scale * np.exp((self.shape + 1) * np.log(x) - x - gammaln(self.shape))

    @property
    def peak(self):
        """Position and height of the maximum of ``s2D`` (closed form)."""
        s = (self.shape + 1) * self.scale
        return s, float(self.s2D(s))


# ------------------------------------------------------------------------------------------- full distributions

def graded_cells(q, longest=4e5, singles=10):
    """First and last chain length of each cell: ``singles`` cells of one length, then widths growing by ``q``."""
    last = list(range(1, singles + 1))
    while last[-1] < longest:
        last.append(max(last[-1] + 1, int(round(last[-1] * q))))
    last = np.array(last, float)
    return np.r_[1.0, last[:-1] + 1], last


@dataclass(frozen=True)
class Numerics:
    """Grid and time-step settings of the distribution route.

    Attributes
    ----------
    steps : int
        Time steps.
    face : {'last', 'half', 'upwind'}
        Where the growing chains are evaluated for the propagation flux: at the last length of the cell (the discrete
        equation), at the half-integer face (a continuous chain length) or at the cell centre (plain upwind).
    longest : float
        Upper end of the grid.
    singles : int
        Number of cells that hold one chain length.
    tol : float
        Step tolerance of ``newton`` in the scaled unknowns.
    gamma : float
        Implicit share of a time stage; 1 turns the scheme into the backward Euler method.
    """

    steps: int = 100
    face: str = "last"
    longest: float = 4e5
    singles: int = 10
    tol: float = 1e-9
    gamma: float = 1 - np.sqrt(0.5)


class ChainLengthModel:
    """Growing and dead chains of Eq. 12 on a graded grid in the chain length.

    Parameters
    ----------
    kin : Kinetics
    q : float
        Growth factor of the last length of a cell.
    num : Numerics
    """

    def __init__(self, kin=BASIC, q=1.1, num=Numerics()):
        self.kin, self.q, self.num = kin, q, num
        first, self.last = graded_cells(q, num.longest, num.singles)
        self.x_f = np.r_[0.5, self.last + 0.5]
        self.x = (first + self.last) / 2
        self.width = np.diff(self.x_f)
        self.n = self.x.size
        self.scale = np.r_[1e-2, 10.0, np.full(self.n, 1e-9), np.full(self.n, 1e-5)]
        self.growth = self._propagation(num.face).toarray()
        self._combination()
        # sum over r of (s + r)**-alpha P_r
        self.partner = (self.x[:, None] + self.x[None, :]) ** -kin.alpha * self.width[None, :]

    def _propagation(self, face):
        """Matrix of (P_s - P_{s-1}) averaged over the cells: div(P at the last length of the cell)."""
        shape = (self.n,)
        # left: P_0 = 0 (no chain of length zero); right: the chains leave with the value of the last cell
        bc = ({"a": 0, "b": 1, "d": 0}, {"outflow": True})
        conv, _ = construct_convflux_upwind(shape, self.x_f, self.x, bc, v=1.0)
        grad, _ = construct_grad(shape, self.x_f, self.x, bc)
        offset = {"last": (self.width - 1) / 2, "half": self.width / 2, "upwind": 0 * self.width}[face]
        shift = diags_array(np.r_[0.0, offset], format="csc")
        return construct_div(shape, self.x_f, nu=0) @ (conv + shift @ grad)

    def _combination(self):
        """Fixed pivot of page J2.4 that keeps number and mass; the matrix gives d(formation)/dP as a linear map of P."""
        x, n = self.x, self.n
        i, j = np.triu_indices(n)
        v = x[i] + x[j]
        k = np.searchsorted(x, v, side="right") - 1
        i, j, v, k = (a[k < n - 1] for a in (i, j, v, k))
        w = (x[k + 1] - v) / (x[k + 1] - x[k])
        rate = np.where(i == j, 0.5, 1.0) * self.width[i] * self.width[j] * v ** -self.kin.alpha
        row, a, b = np.r_[k, k + 1], np.r_[i, i], np.r_[j, j]
        val = np.r_[w * rate, (1 - w) * rate] / self.width[row]
        self._entry = np.r_[row * n + a, row * n + b]          # position in the flattened n x n matrix
        self._partner_cell, self._weight = np.r_[b, a], np.r_[val, val]

    def rates(self, y):
        """Time derivatives of ``(I, M, P, D)`` and their dense Jacobian."""
        kin, n, x, d = self.kin, self.n, self.x, self.width
        I, M, P, D = y[0], y[1], y[2:2 + n], y[2 + n:]
        R, R_I, R_M = kin.initiation(I, M)
        kt, dkt = kin.termination(M)
        l0, m1, share = P @ d, D @ (x * d), kin.pair_share
        grow = self.growth @ P
        dform = np.bincount(self._entry, self._weight * P[self._partner_cell], minlength=n * n).reshape(n, n)
        form = 0.5 * dform @ P
        meet = self.partner @ P
        swap = kin.kl * (m1 * P - x * D * l0)                        # growing -> dead minus dead -> growing
        dP = -kin.kp * M * grow - kin.kf * M * P - kt * meet * P - swap
        dP[0] += R + kin.kf * M * l0
        dD = kin.kf * M * P + kt * ((1 - share) * meet * P + share * form) + swap
        F = np.r_[-R, -R - (kin.kp + kin.kf) * M * l0, dP, dD]

        J = np.zeros((2 * n + 2, 2 * n + 2))
        p, q, diag = slice(2, 2 + n), slice(2 + n, None), np.arange(n)
        J[0, :2] = -R_I, -R_M
        J[1, :2] = -R_I, -R_M - (kin.kp + kin.kf) * l0
        J[1, p] = -(kin.kp + kin.kf) * M * d
        J[p, 1] = -kin.kp * grow - kin.kf * P - dkt * meet * P
        J[2, :2] += R_I, R_M + kin.kf * l0
        J[q, 1] = kin.kf * P + dkt * ((1 - share) * meet * P + share * form)
        loss = kt * P[:, None] * self.partner
        loss[diag, diag] += kt * meet
        swap_P = -np.outer(kin.kl * x * D, d)
        swap_P[diag, diag] += kin.kl * m1
        swap_D = np.outer(kin.kl * P, x * d)
        swap_D[diag, diag] -= kin.kl * x * l0
        J[p, p] = -kin.kp * M * self.growth - loss - swap_P
        J[2 + diag, 2 + diag] -= kin.kf * M
        J[2, p] += kin.kf * M * d
        J[p, q] = -swap_D
        J[q, p] = (1 - share) * loss + share * kt * dform + swap_P
        J[2 + n + diag, 2 + diag] += kin.kf * M
        J[q, q] = swap_D
        return F, J

    def stage(self, start, known, step):
        """Solve ``y = known + step * f(y)`` in scaled unknowns with ``pymrm.newton`` and the exact Jacobian."""
        s = self.scale

        def residual(z):
            F, J = self.rates(z * s)
            A = -step * J * s[None, :] / s[:, None]
            A[np.arange(s.size), np.arange(s.size)] += 1.0
            return z - (known + step * F) / s, A

        sol = newton(residual, start / s, tol=self.num.tol, maxfev=30, stagnation=True)
        if not sol.success:
            raise RuntimeError(f"Newton: {sol.message}")
        self.iterations = max(self.iterations, sol.nit)
        y = sol.x * s
        # a consumed initiator may end at round-off below zero (rate ks I M: 1e-33); a real undershoot is far larger
        if y[0] <= -1e-12 * self.kin.I0 or y[2:2 + self.n] @ self.width <= 0:
            raise RuntimeError(f"unphysical root: I = {y[0]:.3g}, growing chains {y[2:2 + self.n] @ self.width:.3g}")
        return y

    def solve(self):
        """Two-stage L-stable time steps, uniform in ``1 - exp(-ks t / 6)``, from no chains to the end of the batch.

        Returns
        -------
        dict
            The averages of ``averages`` plus the largest Newton iteration count.
        """
        kin, g = self.kin, self.num.gamma
        c = BASIC.ks / 6
        t = -np.log(1 - np.linspace(0, 1, self.num.steps + 1) * (1 - np.exp(-c * kin.t_end))) / c
        y = np.zeros(2 * self.n + 2)
        y[:2] = kin.I0, kin.M0
        self.iterations = 0
        start = y.copy()                                              # only a starting point for the first Newton solve
        start[2:2 + self.n] = np.sqrt(kin.ks * kin.I0 / BASIC.kt0) / 1000 * np.exp(-self.x / 1000)
        for h in np.diff(t):
            y1 = self.stage(start, y, g * h)
            y = self.stage(y1, y + (1 - g) / g * (y1 - y), g * h)
            start = y
        self.y = y
        return self.averages()

    def averages(self):
        """Averages of the dead chains, the peak of ``s**2 D_s`` and the shares of mass above 10 000 and 20 000 units."""
        n, x, d = self.n, self.x, self.width
        P, D = self.y[2:2 + n], self.y[2 + n:]
        m = [(x**k * d * D).sum() for k in range(4)]
        peak_s, peak = self.peak()
        return {"X": 1 - self.y[1] / self.kin.M0, "Pn": m[1] / m[0], "Pw": m[2] / m[1], "Pz": m[3] / m[2],
                "D": m[2] * m[0] / m[1]**2, "units": (m[1] + (x * d * P).sum() + self.y[1]) / self.kin.M0 - 1,
                "peak_s": peak_s, "peak_s2D": peak, "above_1e4": self.mass_above(1e4), "above_2e4": self.mass_above(2e4),
                "last_cell": x[-1] * d[-1] * D[-1] / m[1], "iterations": self.iterations}

    @property
    def s2D(self):
        """``s**2 D_s`` at the cell centres."""
        return self.x**2 * self.y[2 + self.n:]

    def peak(self, band=0.2):
        """Maximum of ``s**2 D_s`` from a local fit (CHOSEN).

        A cubic in ln s through the cells within ``band`` of the highest cell, or a parabola through that cell and its
        neighbours when the band holds fewer than five cells. ``band=0`` always takes the three cells.
        """
        w = self.s2D
        k = int(np.argmax(w))
        u = np.log(self.x / self.x[k])
        near = np.abs(u) <= band
        cubic = near.sum() >= 5
        if not cubic:
            near = np.abs(np.arange(self.n) - k) <= 1
        c = np.polyfit(u[near], w[near], 3 if cubic else 2)
        slope, bend = np.polyder(c), np.polyder(c, 2)
        top = [r.real for r in np.atleast_1d(np.roots(slope)) if abs(r.imag) < 1e-12 and np.polyval(bend, r.real) < 0]
        if len(top) != 1:
            raise RuntimeError("peak: the local fit has no single maximum")
        return self.x[k] * np.exp(top[0]), float(np.polyval(c, top[0]))

    def scatter(self, lo=800.0, hi=4000.0):
        """Relative rms scatter of ``s**2 D_s`` about a smooth curve (degree 6 in ln s) near the maximum."""
        i = (self.x > lo) & (self.x < hi)
        u, w = np.log(self.x[i] / 1500.0), self.s2D[i]
        return float(np.std(w / np.polyval(np.polyfit(u, w, 6), u) - 1))

    def mass_above(self, s):
        """Share of the dead mass above ``s``: cumulative mass at the cell ends, linear in ln s between them."""
        mass = np.cumsum(self.x * self.width * self.y[2 + self.n:])
        return float(1 - np.interp(np.log(s), np.log(self.last), mass / mass[-1]))


# --------------------------------------------------------------------------------------------- studies of the page

@lru_cache(maxsize=None)
def moments(kin=BASIC, clo=FREE, times=None):
    """``solve_moments``, each case solved once per run of the notebook."""
    return solve_moments(kin, clo, times)


@lru_cache(maxsize=None)
def _grid(kin, q, num):
    model = ChainLengthModel(kin, q, num)
    model.result = model.solve()
    return model


def grid(kin=BASIC, q=1.1, num=Numerics()):
    """One solved ``ChainLengthModel``, each case solved once per run of the notebook."""
    return _grid(kin, q, num)


def limit(kin, name, levels=(1.1, 1.05), num=Numerics()):
    """Value of ``name`` extrapolated from two grids with the order 2 of the scheme."""
    a, b = (grid(kin, q, num).result[name] for q in levels)
    return b + (b - a) / 3


# Constants for the rate of initiation. The pairs come from a search done before this page; only their scores are computed.
RATE_SETS = {
    "ks I, constants as printed": BASIC,
    "ks I M (printed rate), constants as printed": replace(BASIC, law="IM"),
    "ks I M/M(0), constants as printed": replace(BASIC, law="IMrel"),
    "ks I M, ks = 1.35e-5": replace(BASIC, law="IM", ks=1.35e-5),
    "ks I M, ks = 9.32e-6, kt = 4.33e7": replace(BASIC, law="IM", ks=9.32e-6, kt0=4.33e7),
    "ks I M, ks = 1.04e-5, kp = 171": replace(BASIC, law="IM", ks=1.04e-5, kp=171.0),
    "ks I M, ks = 1.29e-5, kf = 0.0185": replace(BASIC, law="IM", ks=1.29e-5, kf=0.0185),
    "ks I M/M(0), kt = 3.49e7, kp = 183": replace(BASIC, law="IMrel", kt0=3.49e7, kp=183.0),
}


@dataclass(frozen=True)
class Config:
    """The page's case; every other value of a field is a row of the break table."""

    base: Kinetics = BASIC
    kl: float = 0.5
    gel: str = "exp"
    table_levels: tuple = (1.1, 1.05)      # grids of the termination row
    printed_law: str = "IM"
    pair_scale: float = 1.0                # factor on kt0 of the rate sets
    leak: float = 0.0
    pair_l1: float = 1.0
    two: float = 2.0
    power: int = 2
    grid_share: float = None               # combination share in the grid route only
    grid_alpha: float = 0.4                # termination exponent in the grid route only
    face: str = "last"
    order_levels: tuple = (1.2, 1.1, 1.05)
    levels: tuple = (1.1, 1.05)
    companion_steps: int = 100
    gamma: float = 1 - np.sqrt(0.5)
    longest: float = 4e5
    peak_band: float = 0.2
    narrow_band: float = 0.0               # the reading by three cells, for comparison
    gap_column: str = "Pw"
    scatter_q: float = 1.05
    jacobian_kl: float = None
    gamma_input: bool = True               # feed the relation its own gamma distribution
    advice_kl: float = None                # kl in the three-equation route only

    @property
    def transfer(self):
        return replace(self.base, kl=self.kl)

    def closure(self, kind="free", factor=1.0):
        return Closure(kind, factor, self.two, self.leak, self.pair_l1)

    def on_grid(self, kin):
        return kin if self.grid_share is None else replace(kin, pair_share=self.grid_share)


def table3(cfg, table):
    """Printed over computed minus 1 for the ten averages of Table 3, as ``{row: (P_n, P_w)}``, and the computed values."""
    b = cfg.base
    term = replace(b, alpha=0.4, kt0=5e8)
    rows = {"Basic model": moments(b), "Gel-effect": moments(replace(b, gel=cfg.gel)),
            "Termination": {k: limit(term, k, cfg.table_levels, Numerics(steps=100 if b.law == "I" else 400)) for k in ("Pn", "Pw")},
            "Transfer": moments(cfg.transfer), "Closing relation": moments(cfg.transfer, RELATION)}
    printed = table.set_index("example")
    comp = {r: (o["Pn"], o["Pw"]) for r, o in rows.items()}
    dev = {r: (printed.loc[r, "Pn"] / v[0] - 1, printed.loc[r, "Pw"] / v[1] - 1) for r, v in comp.items()}
    return dev, comp


def study_table(cfg, data):
    """R1: how many of the ten averages are met within 2.5 %."""
    out = {}
    for tag, law in (("ksI", cfg.base.law), ("printed", cfg.printed_law)):
        c = replace(cfg, base=replace(cfg.base, law=law), table_levels=cfg.table_levels if tag == "ksI" else (1.2, 1.1))
        dev, comp = table3(c, data["table3"])
        d = np.abs([v for pair in dev.values() for v in pair])
        out |= {f"r1_met_{tag}": int((d <= 0.025).sum()), f"r1_margin_{tag}": float(np.abs(d - 0.025).min()),
                f"r1_largest_{tag}": float(d.max()), f"dev_{tag}": dev, f"comp_{tag}": comp,
                f"r1_X_{tag}": moments(c.base)["X"]}
    p = data["table3"].set_index("example")[cfg.gap_column]
    out["r1_printed_gap"] = p["Transfer"] / p["Closing relation"] - 1
    out["r1_table_transfer_Pw"], out["r1_table_closing_Pw"] = float(p["Transfer"]), float(p["Closing relation"])
    out["r1_print_resolution"] = 1 / p["Closing relation"]
    out["r1_transfer_dev"] = out["dev_ksI"]["Transfer"][1]
    out["r1_termination_dev"] = out["dev_ksI"]["Termination"][1]
    return out


def score_rates(kin, data):
    """Worst miss (printed over computed minus 1) of a rate set over seven printed numbers, and on Fig. 4 (DIGITISED)."""
    p, fig = data["table3"].set_index("example"), data["fig4"]
    fig = fig[(fig.t_ks >= 20) & (fig.t_ks <= 100)]
    g, h = moments(replace(kin, gel="exp")), moments(replace(kin, kl=0.5), RELATION)
    course = moments(kin, FREE, tuple(1e3 * t for t in fig.t_ks))
    b = moments(kin)
    miss = [p.loc[r, k] / o[k] - 1 for r, o in (("Basic model", b), ("Gel-effect", g), ("Closing relation", h)) for k in ("Pn", "Pw")]
    pw = [v / o["Pw"] - 1 for o, v in zip(course, fig.Pw)]
    return {"averages": max(np.abs(miss)), "worst": max(np.abs(miss + [0.52 / b["X"] - 1])), "X20": fig.conversion.iloc[0] / course[0]["X"] - 1,
            "X20_value": course[0]["X"], "Pw_lo": min(pw), "Pw_hi": max(pw)}


def rate_sets(cfg):
    return {k: replace(v, kt0=v.kt0 * cfg.pair_scale) for k, v in RATE_SETS.items()}


def study_rates(cfg, data):
    """R1: scores of the rates of initiation on seven numbers, and of two refits of the printed rate on all ten."""
    sets = rate_sets(cfg)
    score = {k: score_rates(v, data) for k, v in sets.items()}
    names = list(sets)
    worst = np.array([score[k]["worst"] for k in names])
    out = {}
    for tag, k in (("kskp", names[5]), ("kskf", names[6])):
        dev, _ = table3(replace(cfg, base=sets[k], table_levels=(1.2, 1.1)), data["table3"])
        d = np.abs([v for pair in dev.values() for v in pair])
        out |= {f"r1_{tag}_met": int((d <= 0.025).sum()), f"r1_{tag}_margin": float(np.abs(d - 0.025).min())}
    return {**out, "rates": score, "r1_rate_ksI": worst[0], "r1_rate_printed": worst[1], "r1_rate_one": worst[3],
            "r1_rate_ks_kt": worst[4], "r1_rate_ks_kf_averages": score[names[6]]["averages"],
            "r1_rate_ks_kp": worst[5], "r1_rate_kt_kp": worst[7],
            "r1_fig4_X20": score[names[0]]["X20"], "r1_fig4_X20_value": score[names[0]]["X20_value"],
            "r1_fig4_Pw": max(abs(score[names[0]]["Pw_lo"]), abs(score[names[0]]["Pw_hi"]))}


def study_sets(cfg, data):
    """R2: what the message does under the rate sets."""
    sets = rate_sets(cfg)
    shifts = {}
    for k, v in sets.items():
        t = replace(v, kl=cfg.kl)
        f, z, h = moments(t, cfg.closure()), moments(t, cfg.closure("relation", 0.0)), moments(t, cfg.closure("relation"))
        shifts[k] = (z["Pw"] / f["Pw"] - 1, h["Pw"] / f["Pw"] - 1, h["Pz_relation"] / f["Pz"], 3188 / f["Pw"] - 1)
    s = np.array(list(shifts.values()))
    return {"rate_shifts": shifts, "r2_sets_x0_max": np.abs(s[:, 0]).max(), "r2_sets_x1_max": np.abs(s[:, 1]).max(),
            "r2_sets_Pz_min": s[:, 2].min(), "r2_sets_Pz_max": s[:, 2].max()}


FACTORS = (0.0, 0.5, 1.0, 2.0, 10.0, 100.0)
KLS = (0.5, 0.9, 1.0, 1.2, 1.3)


def study_closure(cfg, data):
    """R2: the weight average with the closing relation multiplied by a factor, and the higher average."""
    t = cfg.transfer
    free = moments(t, cfg.closure())
    runs = {f: moments(t, cfg.closure("relation", f)) for f in FACTORS}
    shift = {f: o["Pw"] / free["Pw"] - 1 for f, o in runs.items()}
    hk = runs[1.0]
    course = moments(t, cfg.closure(), (10.0, 1e3, 1e4, 3e4, t.t_end))
    out = {"r2_Pw_free": free["Pw"], "r2_Pw_relation": hk["Pw"], "r2_max_shift_0_to_10": max(abs(shift[f]) for f in (0.0, 0.5, 1.0, 2.0, 10.0)),
           "r2_Pz_true": free["Pz"], "r2_Pz_relation": hk["Pz_relation"], "r2_Pz_own": hk["Pz"],
           "r2_relation_below_true": 1 - hk["Pz_relation"] / free["Pz"], "r2_relation_below_own": 1 - hk["Pz_relation"] / hk["Pz"],
           "r2_own_x2": moments(t, cfg.closure("free", 2.0))["Pw"] / free["Pw"] - 1,
           "r2_own_x10": moments(t, cfg.closure("free", 10.0))["Pw"] / free["Pw"] - 1, "shift": shift}
    times = (1e3, 3e3, 1e4, 3e4, 6e4, 1e5, t.t_end)          # supplied over true third moment from 1000 s on
    true, rel, own = (moments(t, c, times) for c in (cfg.closure(), cfg.closure("relation", 10.0), cfg.closure("free", 10.0)))
    third = [o["m1"] * o["Pw"] * o["Pz"] for o in true]
    supplied_rel = [10 * o["Pz_relation"] * o["m1"] * o["Pw"] / m for o, m in zip(rel, third)]
    supplied_own = [10 * o["Pz"] * o["m1"] * o["Pw"] / m for o, m in zip(own, third)]
    out |= {"r2_rel10_supplied_lo": min(supplied_rel), "r2_rel10_supplied_hi": max(supplied_rel),
            "r2_own10_supplied_1e4": supplied_own[times.index(1e4)], "r2_own10_share_max": max(o["live_share"] for o in own),
            "own10_course": list(zip(times, supplied_rel, supplied_own, [o["live_share"] for o in own], [o["Pw"] for o in own]))}
    out["r2_direct_gap"] = abs(free["Pw"] / data["direct"]["transfer_Pw"] - 1)
    out |= {f"r2_shift_x{f:g}": s for f, s in shift.items()}
    out |= {f"r2_share_{n}": o["live_share"] for n, o in zip(("10s", "1000s", "10000s", "30000s", "end"), course)}
    return out


def study_kl(cfg, data):
    """R2: range of kl, the divergence of the second moment, and an attack that goes as the length squared."""
    out = {}
    for kl in KLS:
        t = replace(cfg.base, kl=kl)
        f = moments(t, cfg.closure())["Pw"]
        out[f"r2_kl{kl:g}_x0"] = moments(t, cfg.closure("relation", 0.0))["Pw"] / f - 1
        out[f"r2_kl{kl:g}_x1"] = moments(t, cfg.closure("relation"))["Pw"] / f - 1
        out[f"r2_kl{kl:g}_Pw"] = f
    out["r2_kl_divergence"] = critical_kl(cfg.base)
    one = replace(cfg.base, kl=1.0)
    out["r2_kl1_T3"] = abs(moments(one, cfg.closure("T3"))["Pw"] / out["r2_kl1_Pw"] - 1)
    k = 0.5 if cfg.power == 1 else 0.5 / 3071
    for f in (0.0, 0.5, 1.0):
        out[f"r2_square_x{f:g}"] = order_study(cfg.base, cfg.power, f, k)
    for n, f in (("11", 1.1), ("20", 2.0)):
        out[f"r2_square_blowup_{n}"] = order_study(cfg.base, cfg.power, f, k, blowup=True)
    ratio = [abs(out[f"r2_kl{kl:g}_x0"] / out[f"r2_kl{kl:g}_x1"] - 1) for kl in KLS]
    out["r2_zero_over_error_lo"], out["r2_zero_over_error_hi"] = min(ratio), max(ratio)
    return out


ADVICE_CASES = ((0.5, 2 / 3), (0.8, 0.3), (1.0, 2 / 3), (1.2, 2 / 3))


def study_advice(cfg, data):
    """Reuse: three equations for M, T0 and T2 without any closure against the full moments and the grid route."""
    out = {"advice": {}}
    for kl, share in ADVICE_CASES:
        kin = replace(cfg.base, kl=kl, pair_share=share)
        out["advice"][kl, share] = three_equations(replace(kin, kl=cfg.advice_kl or kl)) / moments(kin)["Pw"] - 1
    out["reuse_max_gap"] = max(abs(out["advice"][c]) for c in ADVICE_CASES[:3])
    out["reuse_gap_kl1.2"] = abs(out["advice"][ADVICE_CASES[3]])
    kin = replace(cfg.base, kl=0.8, pair_share=0.3)
    out["reuse_other_Pw"] = three_equations(replace(kin, kl=cfg.advice_kl or 0.8))
    out["reuse_grid_gap"] = abs(out["reuse_other_Pw"] / limit(kin, "Pw", (1.2, 1.1)) - 1)
    return out


def gamma_of(o):
    """Gamma distribution with the number and the averages of a result of ``moments``."""
    return GammaDistribution(o["m0"], o["Pn"], o["Pw"])


def study_distribution(cfg, data):
    """R3: the computed distribution with transfer to polymer against the gamma distribution of the relation."""
    kin = cfg.on_grid(cfg.transfer)
    free = moments(cfg.transfer, cfg.closure())
    g = gamma_of(free)
    fine = grid(kin, cfg.levels[-1])
    s, h = fine.peak(cfg.peak_band)
    a4, a42 = (limit(kin, n, cfg.levels) for n in ("above_1e4", "above_2e4"))
    s3 = np.exp(np.linspace(np.log(1e-9), np.log(4e5), 40001))          # trapezoidal rule in ln s
    w = g.s2D(s3) if cfg.gamma_input else np.interp(s3, fine.x, fine.s2D)
    m = [np.trapezoid(w * s3 ** (k - 1), np.log(s3)) for k in range(1, 4)]
    m0 = g.m0
    fed = abs(relation(m0, m[0], m[1], cfg.two) / m[2] - 1)
    return {"r3_above_1e4": a4, "r3_above_2e4": a42, "r3_gamma_above_1e4": float(g.mass_above(1e4)),
            "r3_gamma_above_2e4": float(g.mass_above(2e4)), "r3_peak": h, "r3_peak_s": s, "r3_gamma_peak": g.peak[1],
            "r3_gamma_peak_s": g.peak[0], "r3_gamma_shape": g.shape, "r3_gamma_scale": g.scale, "r3_relation_on_gamma": fed,
            "r3_tail_gap": abs(a4 / data["direct"]["transfer_mass_above_10000"] - 1)}


def study_grid(cfg, data):
    """Validation of the grid route: orders, limits, time steps, identities."""
    trans, base = cfg.on_grid(cfg.transfer), cfg.on_grid(cfg.base)
    term = replace(base, alpha=cfg.grid_alpha, kt0=5e8)
    out, num = {}, Numerics(face=cfg.face)
    for n, kin in (("basic", base), ("transfer", trans), ("termination", term)):
        v = [grid(kin, q, num).result["Pw"] for q in cfg.order_levels]
        out[f"v_order_{n}"] = float(np.log2((v[0] - v[1]) / (v[1] - v[2])))
        out[f"ladder_{n}"] = v
    out["v_order_min"] = min(out[f"v_order_{n}"] for n in ("basic", "transfer", "termination"))
    out["v_order_max"] = max(out[f"v_order_{n}"] for n in ("basic", "transfer", "termination"))
    refs = (("basic", base, moments(cfg.base)["Pw"]), ("transfer", trans, moments(cfg.transfer)["Pw"]),
            ("termination", term, data["direct"]["termination_Pw"]))
    for n, kin, ref in refs:
        out[f"v_limit_{n}"] = abs(limit(kin, "Pw", cfg.levels, num) / ref - 1)
    fine, tight = grid(base, 1.2, num), grid(base, 1.2, replace(num, tol=1e-6, steps=cfg.companion_steps))
    noise = max(abs(fine.result["Pw"] / tight.result["Pw"] - 1), 1e-15)
    v = out["ladder_basic"]
    out["v_order_roundoff"] = abs(v[2] / v[1] - 1) / noise
    out["v_units"] = grid(trans, cfg.levels[-1], num).result["units"]
    return out


def study_steps(cfg, data):
    """Time steps, the last cell, the operator on cells of one length and the Jacobian (all with transfer to polymer)."""
    v = [grid(cfg.transfer, 1.1, Numerics(steps=n, gamma=cfg.gamma)).result["Pw"] for n in (50, 100, 200)]
    ones = ChainLengthModel(cfg.base, num=Numerics(face=cfg.face, longest=60, singles=60))
    exact = np.eye(60) - np.eye(60, k=-1)
    m = ChainLengthModel(replace(cfg.transfer, gel="exp"), 1.4)
    y = m.scale * np.r_[0.7, 0.8, np.exp(-m.x / 1500), np.exp(-m.x / 2500)]
    other = m if cfg.jacobian_kl is None else ChainLengthModel(replace(m.kin, kl=cfg.jacobian_kl), 1.4)
    s = m.scale

    def scaled(z):
        return m.rates(z * s)[0] / s, other.rates(z * s)[1] * s[None, :] / s[:, None]

    jac = check_jacobian(scaled, y / s)
    big = grid(cfg.transfer, 1.1, Numerics(longest=cfg.longest))
    return {"v_step_order": float(np.log2((v[1] - v[0]) / (v[2] - v[1]))), "v_step_change": abs(v[2] / v[1] - 1),
            "v_operator": float(np.abs(ones.growth - exact).max()), "v_jacobian": float(jac["max_rel_error"]),
            "v_last_cell": abs(float(big.result["last_cell"]))}


PEAK_RUNS = {"basic": "Basic model", "gel-effect": "Gel-effect", "termination": "Termination", "transfer": "Transfer"}


def study_peaks(cfg, data):
    """Peak heights of the four runs against Figs. 5 to 7, and the scatter that the local fit removes."""
    top = {}
    for n, row in PEAK_RUNS.items():
        kin = cfg.transfer if n == "transfer" else RUNS[row]
        top[n] = grid(kin, 1.1 if n == "gel-effect" else cfg.levels[-1]).peak(cfg.peak_band)
    f = data["peaks"]
    diff = [r.peak_s2D - top[r.run][1] for r in f.itertuples()]
    m = grid(cfg.transfer, cfg.scatter_q)
    return {"tops": top, "peak_diff": diff, "r3_figure_gap": max(abs(d) for d in diff), "v_scatter": m.scatter(),
            "v_three_point": abs(grid(cfg.transfer, 1.05).peak(cfg.narrow_band)[0] / data["direct"]["transfer_peak_s"] - 1)}


STUDIES = {"table": study_table, "rates": study_rates, "sets": study_sets, "closure": study_closure, "kl": study_kl, "advice": study_advice,
           "distribution": study_distribution, "grid": study_grid, "steps": study_steps, "peaks": study_peaks}


def run(cfg, only, data):
    """Results of the named studies for one configuration."""
    out = {}
    for name in only:
        out |= STUDIES[name](cfg, data)
    return out


def check_values():
    """The page's value for every row of ``data/check_values.csv``.

    The two rows ``transfer_kl1_Pw`` and ``transfer_kl1_D`` are defined with m3 = T3 (growing share dropped). The rows ``d_``
    are compared with the distributions: averages extrapolated from q = 1.1 and 1.05, peaks read on q = 1.05.
    """
    transfer, c = RUNS["Transfer"], {}
    printed = {"law": "IM"}
    free, hk = moments(transfer), moments(transfer, RELATION)
    cases = {"basic": moments(), "gel_exp": moments(replace(BASIC, gel="exp")), "gel_lin": moments(replace(BASIC, gel="lin")),
             "transfer": free, "closure": hk, "transfer_kl1": moments(replace(transfer, kl=1.0), Closure("T3")),
             "printed_basic": moments(replace(BASIC, **printed)), "printed_gel": moments(replace(BASIC, gel="exp", **printed)),
             "printed_transfer": moments(replace(transfer, **printed)), "printed_closure": moments(replace(transfer, **printed), RELATION),
             "own_basic": moments(), "own_transfer": free}
    for n, o in cases.items():
        c |= {f"{n}_{k}": o[k] for k in ("X", "Pn", "Pw", "D", "Pz")}
    for t, o in zip((20, 40, 60, 80, 100), moments(BASIC, FREE, (2e4, 4e4, 6e4, 8e4, 1e5))):
        c |= {f"basic_{k}_t{t}": o[k] for k in ("X", "Pn", "Pw")}
    c |= dict(zip(("t0_growing_ratio", "t0_dead_Pn", "t0_dead_Pw"), start_values()))
    c |= {"own_closure_Pw": hk["Pw"], "own_closure_Pz_of_relation": hk["Pz_relation"], "own_closure_Pz_of_T3_balance": hk["Pz"]}
    for f in (0, 0.5, 2, 10, 100):
        c[f"relation_x{f:g}_shift_Pw"] = moments(transfer, Closure("relation", float(f)))["Pw"] / free["Pw"] - 1
    for kl in (0.9, 1, 1.2, 1.3):
        t = replace(transfer, kl=float(kl))
        c[f"no_third_moment_kl{kl:g}_shift_Pw"] = moments(t, Closure("relation", 0.0))["Pw"] / moments(t)["Pw"] - 1
    for t, o in zip((1000, 10000, 30000), moments(transfer, FREE, (1e3, 1e4, 3e4))):
        c[f"live_share_mu2_t{t}"] = o["live_share"]
    g = gamma_of(free)
    c |= {"gamma_shape": g.shape, "gamma_scale": g.scale, "gamma_mass_above_10000": float(g.mass_above(1e4)),
          "gamma_mass_above_20000": float(g.mass_above(2e4))}
    for n, kin in (("basic", BASIC), ("transfer", transfer)):
        c |= {f"d_{n}_{k}": limit(kin, k) for k in ("Pn", "Pw", "Pz")}
        c |= {f"d_{n}_{k}": grid(kin, 1.05).result[k] for k in ("peak_s", "peak_s2D")}
    return c

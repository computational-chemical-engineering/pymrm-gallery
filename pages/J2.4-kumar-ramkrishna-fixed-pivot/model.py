"""The fixed pivot technique of Kumar and Ramkrishna (1996) for aggregation and breakage.

Pure aggregation (Eq. 42) and pure breakage (Eq. 32) population balances on fixed pivots,
with the two preserved properties chosen among numbers (v^0), mass (v^1) and v^2 (Eq. 21).
The discretisation is numpy and scipy (sparse assembly, ``solve_ivp`` with Radau and the
analytic Jacobian). The schemes the paper reprints (Eqs. 14 and 15), the page's
closed forms and the studies behind every claim are functions of one configuration, so a
break-table row is one call with one changed argument.

Units (CHOSEN): v0 = N0 = Q0 = 1; volumes in units of v0, times in units of 1/(Q0 N0) for
the constant kernel, 1/(Q0 v0) for the sum kernel and 1/(Q0 N0 v0^2) for the product kernel.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.special import erf, gammainc, gammaincc, gamma as gamma_fn

PAIRS = {"01": (0, 1), "12": (1, 2), "02": (0, 2)}   # every pair `weights` accepts; study_rates tests them all
_THIRD = {"01": 2, "02": 1, "12": 0}   # the one moment of M0, M1, M2 outside the pair
KERNELS = ("constant", "sum", "product")


# --------------------------------------------------------------------------------------
# Grids and the two-pivot weights (Eq. 21)
# --------------------------------------------------------------------------------------

def pivots(q=1, k_lo=-10, k_hi=44, s=None):
    """Geometric pivots anchored at v0 = 1.

    Parameters
    ----------
    q : int
        Pivots 2**(k/q), so that s = 2**(1/q) and the ladders are nested.
    k_lo, k_hi : int
        First and last exponent (inclusive).
    s : float, optional
        A grid ratio that is no power of 2; pivots s**k.

    Returns
    -------
    numpy.ndarray
        Increasing pivot volumes.
    """
    k = np.arange(k_lo, k_hi + 1, dtype=float)
    return s ** k if s is not None else 2.0 ** (k / q)


# codehealth: allow params -- grid bounds, refinement and the rule for the top pivot
def grid_for(x_lo=1e-3, x_hi=1e8, q=1, s=None, top="floor"):
    """Pivots from the largest s**k at or below ``x_lo`` to ``x_hi``.

    Parameters
    ----------
    x_lo : float
        Smallest pivot at most this (CHOSEN 1e-3 v0, the paper's "2000 times smaller").
    x_hi : float
        Largest pivot: the last at or below ``x_hi`` (``top="floor"``).
    q, s : see :func:`pivots`.
    top : str
        "floor" or "ceil" for the largest pivot.

    Returns
    -------
    numpy.ndarray
    """
    ls = np.log(s) if s is not None else np.log(2.0) / q
    k_lo = -int(np.ceil(np.log(1.0 / x_lo) / ls - 1e-9))
    r = np.log(x_hi) / ls
    k_hi = int(np.floor(r + 1e-9)) if top == "floor" else int(np.ceil(r - 1e-9))
    return pivots(q, k_lo, k_hi, s)


def weights(v, xl, xr, pair="01"):
    """Fractions a (to xl) and b (to xr) of a particle of volume v in [xl, xr] (Eq. 21).

    Closed forms of the 2 x 2 system a xl^z + b xr^z = v^z for the two exponents of
    ``pair``; "01" is Eq. 39.

    Parameters
    ----------
    v, xl, xr : array_like
    pair : str
        "01" numbers and mass, "12" mass and v^2, "02" numbers and v^2.

    Returns
    -------
    a, b : numpy.ndarray

    Raises
    ------
    ValueError
        For a pair that is not listed in ``PAIRS``: the identity check (``study_rates``) loops
        over ``PAIRS``, so a pair with weights is always a tested pair.
    """
    if pair not in PAIRS:
        raise ValueError(f"pair {pair!r} is not in PAIRS: list its two exponents there, so that "
                         "study_rates tests its weights")
    v, xl, xr = (np.asarray(t, dtype=float) for t in (v, xl, xr))
    d = xr - xl
    if pair == "01":
        return (xr - v) / d, (v - xl) / d
    if pair == "12":
        return v * (xr - v) / (xl * d), v * (v - xl) / (xr * d)
    if pair == "02":
        d2 = xr ** 2 - xl ** 2
        return (xr ** 2 - v ** 2) / d2, (v ** 2 - xl ** 2) / d2
    raise ValueError(f"no weights for pair {pair!r}")


def _third_exponent(pair):
    """Exponent of the moment outside ``pair``; the excess is derived for three pairs only."""
    if pair not in _THIRD:
        raise ValueError(f"the excess per event is derived for the pairs {', '.join(_THIRD)} only, not for "
                         f"{pair!r}: derive it again for every moment outside the pair")
    return _THIRD[pair]


def event_excess(v, xl, xr, pair="01"):
    """Excess of the third property per event, from the page's closed forms (identity I2).

    (0,1): a xl^2 + b xr^2 - v^2 = (v - xl)(xr - v); (0,2): a xl + b xr - v =
    -(v - xl)(xr - v)/(xl + xr); (1,2): a + b - 1 = (v - xl)(xr - v)/(xl xr).

    Returns
    -------
    numpy.ndarray

    Raises
    ------
    ValueError
        For any other pair.
    """
    _third_exponent(pair)
    p = (v - xl) * (xr - v)
    return {"01": p, "02": -p / (xl + xr), "12": p / (xl * xr)}[pair]


# codehealth: allow params -- one event: size, its two pivots, the pair and a defect switch
def event_excess_direct(v, xl, xr, pair="01", swap=False):
    """The same excess from the weights themselves (``swap`` exchanges a and b: a defect).

    Holds for the pairs of :func:`event_excess`; any other pair raises ``ValueError``.
    """
    third = _third_exponent(pair)
    a, b = weights(v, xl, xr, pair)
    if swap:
        a, b = b, a
    return a * xl ** third + b * xr ** third - v ** third


def kernel(name, x, y):
    """Aggregation kernel Q(x, y) with Q0 = 1."""
    if name == "constant":
        return np.ones(np.broadcast(x, y).shape)
    if name == "sum":
        return x + y
    if name == "product":
        return x * y
    raise ValueError(f"unknown kernel {name!r}")


# --------------------------------------------------------------------------------------
# Aggregation on fixed pivots (Eq. 42)
# --------------------------------------------------------------------------------------

class FixedPivotAggregation:
    """Eq. 42: aggregation on fixed pivots with a chosen preserved pair.

    An aggregate of volume v = x_j + x_k (j >= k) between x_i and x_{i+1} is split with the
    weights of Eq. 21. An aggregate beyond the last pivot has a loss term and no birth term
    (Eq. 42 as printed; CHOSEN edge rule).

    Parameters
    ----------
    x : numpy.ndarray
        Pivots.
    kname : str
        "constant", "sum" or "product".
    pair : str
        Preserved pair for the weights.
    half : bool
        Keep the factor (1 - delta_jk / 2); False is a defect.
    lower_only : bool
        Defect: the whole aggregate goes to the lower pivot.
    q0 : float
        Kernel prefactor in Eq. 42 (1; a defect when the closed forms keep 1).
    """

    # codehealth: allow params -- grid, kernel, pair and the three defect switches of the break table
    def __init__(self, x, kname, pair="01", half=True, lower_only=False, q0=1.0):
        self.x = np.asarray(x, dtype=float)
        self.kname, self.pair = kname, pair
        M = self.M = self.x.size
        j, k = np.triu_indices(M)          # k >= j: pairs counted once
        v = self.x[j] + self.x[k]
        c = q0 * kernel(kname, self.x[j], self.x[k])
        if half:
            c = np.where(j == k, 0.5 * c, c)
        i = np.searchsorted(self.x, v, side="right") - 1
        inside = v < self.x[-1]
        at_top = v == self.x[-1]
        ii = np.minimum(i, M - 2)
        a, b = weights(np.where(inside, v, self.x[ii]), self.x[ii], self.x[ii + 1], pair)
        if lower_only:
            a, b = np.ones_like(a), np.zeros_like(b)
        a = np.where(inside, a, 0.0)
        b = np.where(inside, b, 0.0)
        a = np.where(at_top, 0.0, a)
        b = np.where(at_top, 1.0, b)
        # columns of the identity pick, for each pair, the pivot it lands on (W) or comes from (E)
        eye = sparse.eye_array(M, format="csc")
        self.W = (eye[:, ii] @ sparse.diags_array(a, format="csc")
                  + eye[:, ii + 1] @ sparse.diags_array(b, format="csc"))
        self.j, self.k, self.c = j, k, c
        self.Sj, self.Sk = eye[:, j].T, eye[:, k].T
        self.Q = q0 * kernel(kname, self.x[:, None], self.x[None, :])

    def rhs(self, N):
        """dN/dt of Eq. 42."""
        birth = self.W @ (self.c * N[self.j] * N[self.k])
        return birth - N * (self.Q @ N)

    def jac(self, N, defect=False):
        """Analytic Jacobian of :meth:`rhs` (dense); ``defect`` drops the -N_i Q_ik term."""
        Jb = self.W @ (sparse.diags_array(self.c * N[self.k], format="csc") @ self.Sj
                       + sparse.diags_array(self.c * N[self.j], format="csc") @ self.Sk)
        J = Jb.toarray()
        J[np.diag_indices(self.M)] -= self.Q @ N
        if not defect:
            J -= N[:, None] * self.Q
        return J

    def moment(self, N, mu):
        """Discrete moment sum x_i^mu N_i."""
        return (self.x ** mu) @ N

    # codehealth: allow params -- initial state, end time, output times and the solver tolerances
    def solve(self, N0, t_end, rtol=1e-10, atol_scale=1.0, dense=False, t_eval=None):
        """Integrate Eq. 42 with Radau and the analytic Jacobian.

        atol_i = min(1e-12, 1e-4 / x_i^2) * atol_scale (CHOSEN).

        Returns
        -------
        scipy.integrate OdeResult (status checked).
        """
        atol = np.minimum(1e-12, 1e-4 / self.x ** 2) * atol_scale
        sol = solve_ivp(lambda t, N: self.rhs(N), (0.0, t_end), N0, method="Radau",
                        jac=lambda t, N: self.jac(N), rtol=rtol, atol=atol,
                        dense_output=dense, t_eval=t_eval)
        if sol.status != 0:
            raise RuntimeError(f"Radau failed: {sol.message}")
        return sol


def eq12_rate(x, N, kname, mu):
    """Eq. 12: dM_mu/dt of the discrete number density, with its magnitude scale.

    Returns
    -------
    rate, scale : float
        The rate and 0.5 sum |x_i^mu + x_j^mu + (x_i + x_j)^mu| Q N N (for relative defects).
    """
    X, Y = x[:, None], x[None, :]
    Q = kernel(kname, X, Y) * N[:, None] * N[None, :]
    t = X ** mu + Y ** mu - (X + Y) ** mu
    return -0.5 * np.sum(t * Q), 0.5 * np.sum((X ** mu + Y ** mu + (X + Y) ** mu) * Q)


def eq15_rhs(x, N, kname, last_from="i"):
    """Eq. 15 (Hounslow et al., as the paper reprints it), geometric grid of ratio 2.

    ``last_from="1"`` is the last sum as printed (j = 1 to M); ``"i"`` starts it at j = i.
    """
    M = x.size
    Q = kernel(kname, x[:, None], x[None, :])
    d = np.zeros(M)
    for i in range(M):           # 0-based: i here is i - 1 of the paper
        if i >= 1:
            js = np.arange(0, i - 1)
            d[i] += N[i - 1] * np.sum(2.0 ** (js - i + 1) * Q[i - 1, js] * N[js])
            d[i] += 0.5 * Q[i - 1, i - 1] * N[i - 1] ** 2
        js = np.arange(0, i)
        d[i] -= N[i] * np.sum(2.0 ** (js - i) * Q[i, js] * N[js])
        js = np.arange(0 if last_from == "1" else i, M)
        d[i] -= N[i] * np.sum(Q[i, js] * N[js])
    return d


def eq14_rhs(x, N, kname, c38=3.0 / 8.0):
    """Eq. 14 (Batterham et al., as the paper reprints it); ``c38`` is the printed 3/8."""
    M = x.size
    Q = kernel(kname, x[:, None], x[None, :])
    d = np.zeros(M)
    for i in range(M):
        if i >= 2:
            d[i] += c38 * N[i - 1] * N[i - 2] * Q[i - 1, i - 2]
        if i >= 1:
            d[i] += 0.75 * N[i] * N[i - 1] * Q[i, i - 1]
            d[i] += N[i - 1] * N[i - 1] * Q[i - 1, i - 1]
        js = np.arange(0, max(i - 1, 0))
        d[i] += np.sum((1.0 + 2.0 ** (js - i)) * N[js] * N[i] * Q[i, js])
        d[i] -= np.sum(N[i] * N * Q[i, :]) + N[i] * N[i] * Q[i, i]
    return d


# --------------------------------------------------------------------------------------
# Initial conditions
# --------------------------------------------------------------------------------------

def _partial_gamma(m, lo, hi):
    """int_lo^hi v^m e^-v dv, from the lower or upper incomplete gamma function."""
    g = gamma_fn(m + 1)
    low = g * (gammainc(m + 1, hi) - gammainc(m + 1, lo))
    upp = g * (gammaincc(m + 1, lo) - gammaincc(m + 1, hi))
    return np.where(lo >= m + 1, upp, low)


def project_eq44(x, pair="01"):
    """Eq. 44 (n = v e^-v, N0 = v0 = 1) onto the pivots with the pair's own weights.

    The part below x_1 and above x_M is dropped (CHOSEN; printed on the page).
    """
    xl, xr = x[:-1], x[1:]
    I = {m: _partial_gamma(m + 1, xl, xr) for m in range(3)}   # int v^m n dv
    d = xr - xl
    if pair == "01":
        A, B = (xr * I[0] - I[1]) / d, (I[1] - xl * I[0]) / d
    elif pair == "12":
        A, B = (xr * I[1] - I[2]) / (xl * d), (I[2] - xl * I[1]) / (xr * d)
    elif pair == "02":
        d2 = xr ** 2 - xl ** 2
        A, B = (xr ** 2 * I[0] - I[2]) / d2, (I[2] - xl ** 2 * I[0]) / d2
    else:
        raise ValueError(pair)
    N = np.zeros(x.size)
    N[:-1] += A
    N[1:] += B
    return N


def ic_truncation(x1):
    """Number and mass of Eq. 44 below x_1 (N0 = v0 = 1), relative to N0 and M1(0) = 2."""
    return float(_partial_gamma(1, 0.0, x1)), float(_partial_gamma(2, 0.0, x1)) / 2.0


def monodisperse(x, v=1.0):
    """N0 = 1 at the pivot equal to v."""
    N = np.zeros(x.size)
    i = int(np.argmin(np.abs(x - v)))
    if abs(x[i] - v) > 1e-12 * v:
        raise ValueError("no pivot at the monodisperse size")
    N[i] = 1.0
    return N


# --------------------------------------------------------------------------------------
# Closed forms (the page's derivations; verified on the page)
# --------------------------------------------------------------------------------------

def const_density(x, T):
    """Constant kernel, Eq. 44 start: n(x, T) = e^-x sinh(a x) / ((1 + T)^2 a)."""
    a = np.sqrt(T / (1.0 + T))
    x = np.asarray(x, dtype=float)
    # e^-x sinh(a x) written without overflow: -0.5 e^{-(1-a) x} expm1(-2 a x)
    return -0.5 * np.exp(-(1.0 - a) * x) * np.expm1(-2.0 * a * x) / ((1.0 + T) ** 2 * a)


def const_moments(T):
    """Constant kernel, Eq. 44 start: M0..M4 at T = Q0 N0 t / 2."""
    return {0: 1.0 / (1.0 + T), 1: 2.0, 2: 6.0 + 8.0 * T, 3: 24.0 + 72.0 * T + 48.0 * T ** 2,
            4: 120.0 + 600.0 * T + 864.0 * T ** 2 + 384.0 * T ** 3}


def sum_moments(tau):
    """Sum kernel, Eq. 44 start: M0 = e^-tau, M1 = 2, M2 = 6 e^(2 tau), tau = Q0 M1 t."""
    return {0: np.exp(-tau), 1: 2.0, 2: 6.0 * np.exp(2.0 * tau)}


def prod_moments(t):
    """Product kernel, Eq. 44 start, before the gel point t = 1/6."""
    return {0: 1.0 - 2.0 * t, 1: 2.0, 2: 6.0 / (1.0 - 6.0 * t), 3: 24.0 / (1.0 - 6.0 * t) ** 3}


def breakage_number(t, l=1.0, factor=2.0):
    """Binary breakage, beta = 2/v', Gamma = v^2, monodisperse at l: N(t)/N0.

    ``factor`` is the 2 of the continuous density 2 l t e^{-v^2 t} (a defect when not 2).
    """
    return np.exp(-l ** 2 * t) + factor / 2 * l * np.sqrt(np.pi * t) * erf(l * np.sqrt(t))


def const_pbe_residual(x, T, h=1e-4):
    """Residual of the constant-kernel closed form in Eq. 1 (quadrature), relative to its largest term."""
    from scipy.integrate import quad
    n = lambda y: const_density(y, T)
    dndT = (const_density(x, T + h) - const_density(x, T - h)) / (2 * h)
    birth = quad(lambda y: n(x - y) * n(y), 0, x, epsabs=0, epsrel=1e-13, limit=200)[0]
    M0 = quad(n, 0, np.inf, epsabs=0, epsrel=1e-13, limit=200)[0]
    # dn/dt = 1/2 birth - n M0 with Q0 = N0 = 1; T = t/2 so dn/dT = birth - 2 n M0
    terms = np.array([dndT, birth, 2 * n(x) * M0])
    return abs(dndT - birth + 2 * n(x) * M0) / np.max(np.abs(terms))


# codehealth: allow params -- state, time, grid and the defect factor of the break table
def breakage_residual(v, t, h=1e-5, l=1.0, factor=2.0):
    """Residual of the continuous part of the breakage closed form in Eq. 1, relative.

    n_c(v, t) = 2 l t e^{-v^2 t} for v < l: dn/dt = -v^2 n + int_v^l beta Gamma n dv'
    + beta(v, l) Gamma(l) e^{-l^2 t} (the delta part).
    """
    from scipy.integrate import quad
    nc = lambda y, s: factor * l * s * np.exp(-y ** 2 * s)
    dn = (nc(v, t + h) - nc(v, t - h)) / (2 * h)
    gain = quad(lambda y: 2.0 / y * y ** 2 * nc(y, t), v, l, epsabs=0, epsrel=1e-13)[0]
    gain += 2.0 / l * l ** 2 * np.exp(-l ** 2 * t)
    terms = np.array([dn, v ** 2 * nc(v, t), gain])
    return abs(dn + v ** 2 * nc(v, t) - gain) / np.max(np.abs(terms))


# --------------------------------------------------------------------------------------
# Breakage on fixed pivots (Eqs. 29, 32)
# --------------------------------------------------------------------------------------

class FixedPivotBreakage:
    """Binary breakage beta = 2/v', Gamma = v^2 with numbers and mass preserved (Eq. 29).

    Parameters
    ----------
    x : numpy.ndarray
        Pivots; ``x[0] = 0`` is the zero pivot of Eq. 33 (Q10).
    """

    def __init__(self, x):
        self.x = x = np.asarray(x, dtype=float)
        M = x.size
        A = np.zeros((M, M))
        G = x ** 2
        for k in range(1, M):
            col = np.zeros(M)
            for i in range(k + 1):
                if i < k:       # first integral of Eq. 29, x_i..x_{i+1}: int (x_{i+1}-v)/(dx) 2/x_k dv
                    col[i] += (x[i + 1] - x[i]) / x[k]
                if i > 0:       # second integral, x_{i-1}..x_i
                    col[i] += (x[i] - x[i - 1]) / x[k]
            A[:, k] = col * G[k]
            A[k, k] -= G[k]
        self.A = A

    def solve(self, t_end, l=1.0, rtol=1e-10, t_eval=None):
        """Radau on the linear system from a monodisperse start at l (N0 = 1)."""
        N0 = monodisperse(self.x[1:], l) if self.x[0] == 0 else monodisperse(self.x, l)
        if self.x[0] == 0:
            N0 = np.concatenate([[0.0], N0])
        sol = solve_ivp(lambda t, N: self.A @ N, (0.0, t_end), N0, method="Radau",
                        jac=lambda t, N: self.A, rtol=rtol, atol=1e-14, t_eval=t_eval)
        if sol.status != 0:
            raise RuntimeError(sol.message)
        return sol

    def moment_rates(self, N, mu):
        """d/dt sum x^mu N for a state N."""
        return np.sum(self.x ** mu * (self.A @ N))


def breakage_grid(q=1, s=None, x_lo=1e-8, zero=True):
    """Pivots s**k from 1 down to at most ``x_lo``, with the zero pivot (CHOSEN)."""
    x = grid_for(x_lo, 1.0, q=q, s=s)
    return np.concatenate([[0.0], x]) if zero else x


# --------------------------------------------------------------------------------------
# Studies: every claim of the page as a function of one configuration
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Config:
    """Page settings (CHOSEN) and the defect arguments of the break table.

    Every field has the page's value as its default; a break-table row changes one.
    """

    # printed (t, N/N0) pairs of Figs. 5-7 (N3-N15): kernel -> ((t1, r1), (t2, r2))
    printed: tuple = (("constant", ((10.0, "0.074"), (1e3, "8e-4"))),
                      ("sum", ((20.0, "0.37"), (65.0, "0.039"))),
                      ("product", ((15.0, "0.925"), (50.0, "0.75"))))
    id_weights: str = ""          # defect: weights of another pair in the identity study
    swap_ab: bool = False         # defect: a and b exchanged in the event-excess study
    event_v: float = 5.0          # the one event printed, v in [4, 8] (defect: 6)
    eq15_test_from: str = "i"     # the corrected reading of Eq. 15 (defect: "1")
    eq15_printed_from: str = "1"  # Eq. 15 as printed (defect: "i")
    c38: float = 3.0 / 8.0        # Eq. 14's 3/8 (defect: 1/2)
    half: bool = True             # (1 - delta_jk / 2) in the rate study (defect: False)
    q0: float = 1.0               # kernel prefactor in Eq. 42 only (defect: 1.01; closed forms keep 1)
    s_fig8: float = 2.0           # grid of the Fig. 8 comparison (defect: 1.5)
    s_sum: float = 2.0            # grid of the sum-kernel s = 2 study (defect: 1.5)
    xm_sum: int = 44              # largest pivot 2^xm_sum of the sum kernel (defect: 30)
    xm_scan: tuple = (23, 24, 25, 26, 27, 30, 36)
    lower_only: bool = False      # defect in the ladders: whole aggregate to the lower pivot
    ladder_q: tuple = (1, 2, 4, 8, 16)   # nested sum-kernel ladder s = 2^(1/q) of the claims
    s_fine: tuple = (1.5, 1.25, 1.1, 1.05)
    k11_band: float = 0.05        # CHOSEN band of K11
    s_prod: float = 2.0           # grid of the product study (defect: 1.15)
    xm_prod: tuple = (1e6, 1e10)  # largest pivots of the product mass-loss comparison (defect: 1e4)
    brk_coarse: float = 3.0       # the coarse breakage grid of Fig. 3(a) (defect: 3.5)
    atol_ladder: float = 1.0      # scale of atol in the sum ladder (defect: 1e6, for its companion)
    zero_pivot: bool = True       # breakage zero pivot (defect: False)
    rtol: float = 1e-10           # Radau rtol of the production solves (defect in the test solve)
    rtol_ladder: float = 1e-10    # Radau rtol of the sum ladder (defect for its companion)
    jac_defect: bool = False      # Jacobian without the -N_i Q_ik term
    x1_exp: int = -10             # smallest pivot 2^x1_exp of the IC truncation study
    anchor: float = 1.0           # pivots anchored at v0 in the test solve (defect: 2^0.5)
    cf_pow: float = 2.0           # (1 + T)^cf_pow in the constant-kernel closed form (defect: 3)
    brk_factor: float = 2.0       # 2 l t in the breakage closed form (defect: 1)
    brk_quad_hi: float = 1.0      # upper limit of the number quadrature of that density (defect: 0.5)
    k8_level: float = 10.0        # ratio level of the crossing (the paper's "order of magnitude")
    fig9_c: float = 0.05          # time scale of the Fig. 9 columns, tau = c t (CHOSEN: tau = 4.5 at t = 90)
    fig9_t_end: float = 90.0      # end time read from the last column of Fig. 9 (a reading)


_SUM_LABELS = ("N0.37", "N0.039", "tau4.5")
_CONST_LABELS = ("N0.074", "N8e-4")


def states_sum(cfg):
    """Sum-kernel states (label, tau = -ln N/N0) from the printed pairs, and the Fig. 9 end tau = c t = 4.5."""
    (_, r1), (_, r2) = dict(cfg.printed)["sum"]
    return tuple(zip(_SUM_LABELS, (-np.log(float(r1)), -np.log(float(r2)), cfg.fig9_c * cfg.fig9_t_end)))


def states_const(cfg):
    """Constant-kernel states (label, T = 1/(N/N0) - 1) from the printed pairs."""
    return tuple((lab, 1.0 / float(r) - 1.0) for lab, (_, r) in zip(_CONST_LABELS, dict(cfg.printed)["constant"]))


STATES_SUM = states_sum(Config())
STATES_CONST = states_const(Config())
G_FIG8 = (51.6, 101.2, 248.9)
_CACHE = {}
_BRK_CACHE = {}


# codehealth: allow params -- the solve arguments are also the cache key
def _agg_solve(x, kname, pair, N0, times, cfg, rtol=None, dense=False, lower_only=False, atol_scale=1.0):
    """Solve Eq. 42 at ``times`` (cached within a run by its arguments)."""
    key = (x.size, float(x[0]), float(x[-1]), kname, pair, N0.tobytes(), tuple(times), cfg.q0,
           rtol or cfg.rtol, dense, lower_only, atol_scale)
    if key not in _CACHE:
        agg = FixedPivotAggregation(x, kname, pair, lower_only=lower_only, q0=cfg.q0)
        sol = agg.solve(N0, max(times), rtol=rtol or cfg.rtol, dense=dense, t_eval=list(times),
                        atol_scale=atol_scale)
        _CACHE[key] = (agg, sol)
    return _CACHE[key]


def clear_cache():
    """Start a new page run: forget every cached solve."""
    _CACHE.clear()
    _BRK_CACHE.clear()


def _brk_solve(x):
    """Breakage system and its solution at t = 10 and 3e4 (cached within a run by the pivots)."""
    key = x.tobytes()
    if key not in _BRK_CACHE:
        brk = FixedPivotBreakage(x)
        _BRK_CACHE[key] = (brk, brk.solve(3e4, t_eval=[10.0, 3e4]))
    return _BRK_CACHE[key]


def study_closed(cfg, B, CV):
    """A1, A2: closed forms against the moments and the PBE (the page's derivations)."""
    import warnings
    from scipy.integrate import IntegrationWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        _study_closed(cfg, B, CV)


def _study_closed(cfg, B, CV):
    T = 12.5
    p = cfg.cf_pow
    dens = lambda x, TT: const_density(x, TT) * (1 + TT) ** (2 - p)
    CV["A1_const_n_x0.5_T12.5"] = float(dens(0.5, T))
    CV["A1_const_n_x20_T12.5"] = float(dens(20.0, T))
    m = const_moments(T)
    CV["A1_const_M3_T12.5"], CV["A1_const_M4_T12.5"] = m[3], m[4]
    CV["A1_const_M3_T1249"] = const_moments(1249.0)[3]
    from scipy.integrate import quad
    worst = 0.0
    for TT in (12.5, 1249.0):
        L = 1.0 / (1.0 - np.sqrt(TT / (1.0 + TT)))     # decay length of the tail
        mq = [L * quad(lambda u: (L * u) ** k * dens(L * u, TT), 0, 200, epsabs=0, epsrel=1e-12,
                       limit=400, points=(1, 10, 50))[0] for k in range(5)]
        me = const_moments(TT)
        worst = max(worst, max(abs(mq[k] / me[k] - 1) for k in range(5)))
    B["a1_moment_gap"] = worst
    res = []
    for x_, TT in ((0.5, 12.5), (20.0, 12.5), (3.0, 1249.0)):
        res.append(const_pbe_residual(x_, TT) if p == 2.0 else
                   _residual_scaled(x_, TT, p))
    B["a1_pde_residual"] = max(res)
    CV["A2_brk_N_t10"] = float(breakage_number(10.0))
    CV["A2_brk_N_t3e4"] = float(breakage_number(3e4))
    f, hi = cfg.brk_factor, cfg.brk_quad_hi
    gaps = []
    for t in (10.0, 3e4):
        nq = quad(lambda y: f * t * np.exp(-y ** 2 * t), 0, hi, epsabs=0, epsrel=1e-12, limit=200,
                  points=(1 / np.sqrt(t),))[0]
        mq = quad(lambda y: y * f * t * np.exp(-y ** 2 * t), 0, hi, epsabs=0, epsrel=1e-12, limit=200,
                  points=(1 / np.sqrt(t),))[0]
        gaps += [abs((nq + np.exp(-t)) / breakage_number(t, factor=f) - 1),
                 abs((mq + np.exp(-t)) / (1 + (f / 2 - 1) * (1 - np.exp(-t))) - 1)]
    B["a2_quadrature_gap"] = max(gaps)
    B["a2_pde_residual"] = max(breakage_residual(v, t, factor=f) for v, t in ((0.3, 10.0), (0.9, 10.0),
                                                                             (0.01, 3e4)))
    B["a2_N_t10"], B["a2_N_t3e4"] = (float(breakage_number(t, factor=f)) for t in (10.0, 3e4))


def _residual_scaled(x, T, p, h=1e-4):
    """PBE residual of the closed form with (1 + T)^p (a defect when p != 2)."""
    from scipy.integrate import quad
    n = lambda y, TT: const_density(y, TT) * (1 + TT) ** (2 - p)
    dndT = (n(x, T + h) - n(x, T - h)) / (2 * h)
    birth = quad(lambda y: n(x - y, T) * n(y, T), 0, x, epsabs=0, epsrel=1e-13, limit=200)[0]
    M0 = quad(lambda y: n(y, T), 0, np.inf, epsabs=0, epsrel=1e-13, limit=200)[0]
    terms = np.array([dndT, birth, 2 * n(x, T) * M0])
    return abs(dndT - birth + 2 * n(x, T) * M0) / np.max(np.abs(terms))


def _c_of(kname, t, r):
    """Time scale c from one printed (t, N/N0): constant 1/(1 + c t/2), sum e^(-c t), product 1 - c t."""
    if kname == "constant":
        return 2.0 * (1.0 / r - 1.0) / t
    if kname == "sum":
        return -np.log(r) / t
    return (1.0 - r) / (2.0 * t)


def _half_unit(s):
    """Half a unit in the last printed digit of the literal ``s``."""
    from decimal import Decimal
    return 0.5 * 10.0 ** Decimal(s).as_tuple().exponent


def study_scales(cfg, B, CV):
    """A3, K1: one time scale per kernel from the two printed (t, N/N0) pairs."""
    tag = {"constant": "const", "sum": "sum", "product": "prod"}
    widths = []
    for kname, pairs in cfg.printed:
        lo, hi = [], []
        for n, (t, rs) in enumerate(pairs, 1):
            r = float(rs)
            h = _half_unit(rs)
            CV[f"A3_{tag[kname]}_c_p{n}"] = _c_of(kname, t, r)
            ends = sorted([_c_of(kname, t, r - h), _c_of(kname, t, r + h)])
            lo.append(ends[0])
            hi.append(ends[1])
        CV[f"A3_{tag[kname]}_c_overlap_lo"] = max(lo)
        CV[f"A3_{tag[kname]}_c_overlap_hi"] = min(hi)
        w = (min(hi) - max(lo)) / (0.5 * (min(hi) + max(lo)))
        B[f"k1_{tag[kname]}_lo"], B[f"k1_{tag[kname]}_hi"] = max(lo), min(hi)
        B[f"k1_{tag[kname]}_width"] = w
        widths.append(w)
    B["k1_widths"] = np.array(widths)


def study_events(cfg, B, CV):
    """B1, K3: the per-event excess of the third property, closed form against the weights."""
    for pair, name in (("01", "B1_event_p01_M2_excess"), ("02", "B1_event_p02_mass_excess"),
                       ("12", "B1_event_p12_number_excess")):
        CV[name] = float(event_excess_direct(cfg.event_v, 4.0, 8.0, pair, swap=cfg.swap_ab))
    B["k3_e01"] = CV["B1_event_p01_M2_excess"]
    B["k3_e02"] = CV["B1_event_p02_mass_excess"]
    B["k3_e12"] = CV["B1_event_p12_number_excess"]
    rng = np.random.default_rng(24)
    worst, n_sign = 0.0, 0
    n_ev = 0
    for s in (2.0, 1.5, 2.0 ** 0.25):
        x = pivots(s=s, k_lo=-12, k_hi=12)
        i = rng.integers(0, x.size - 1, 400)
        v = x[i] + rng.random(400) * (x[i + 1] - x[i])
        for pair, third in (("01", 2), ("02", 1), ("12", 0)):
            d = event_excess_direct(v, x[i], x[i + 1], pair, swap=cfg.swap_ab)
            e = event_excess(v, x[i], x[i + 1], pair)
            worst = max(worst, float(np.max(np.abs(d - e) / v ** third)))
            sign = 1.0 if pair != "02" else -1.0
            n_sign += int(np.sum(sign * d >= 0))
            n_ev += v.size
    B["k3_formula_gap"] = worst
    B["k3_n_sign"], B["k3_n_events"] = n_sign, n_ev


def _b2_state(q=1):
    """x = 2^(i/q), i = 0..16q - 1, N = 2^-i/q with no aggregate beyond the last pivot."""
    m = 16 * q
    x = 2.0 ** (np.arange(m) / q)
    N = np.where(np.arange(m) < 12 * q, 2.0 ** (-np.arange(m) / q), 0.0)
    return x, N


def study_rates(cfg, B, CV):
    """B2, K2 (every pair of ``PAIRS``), K4, K5: Eq. 42 against Eq. 12, Eq. 15 (both readings) and Eq. 14."""
    tag = {"constant": "const", "sum": "sum", "product": "prod"}
    worst_id = 0.0
    for q in (1, 2):
        x, N = _b2_state(q)
        for kname in KERNELS:
            for pair, mus in PAIRS.items():
                agg = FixedPivotAggregation(x, kname, cfg.id_weights or pair, half=cfg.half)
                d = agg.rhs(N)
                for mu in mus:
                    r12, sc = eq12_rate(x, N, kname, mu)
                    worst_id = max(worst_id, abs(np.sum(x ** mu * d) - r12) / sc)
    B["k2_identity"] = worst_id
    x, N = _b2_state(1)
    gi, gp, d1, g14, m14 = [], [], [], [], []
    for kname in KERNELS:
        t = tag[kname]
        agg = FixedPivotAggregation(x, kname, "01", half=cfg.half)
        d42 = agg.rhs(N)
        dtest = eq15_rhs(x, N, kname, cfg.eq15_test_from)
        dpr = eq15_rhs(x, N, kname, cfg.eq15_printed_from)
        d14 = eq14_rhs(x, N, kname, cfg.c38)
        r0, _ = eq12_rate(x, N, kname, 0)
        r2, _ = eq12_rate(x, N, kname, 2)
        CV[f"B2_{t}_eq12_dM0"], CV[f"B2_{t}_eq12_dM2"] = r0, r2
        CV[f"B2_{t}_fp_dM2"] = float(np.sum(x ** 2 * d42))
        CV[f"B2_{t}_eq15printed_dM0"] = float(dpr.sum())
        CV[f"B2_{t}_eq15printed_dM1"] = float(np.sum(x * dpr))
        CV[f"B2_{t}_eq14_dM0"] = float(d14.sum())
        sc = np.max(np.abs(d42))
        CV[f"B2_{t}_eq15printed_maxrel_gap"] = float(np.max(np.abs(dpr - d42)) / sc)
        gi.append(np.max(np.abs(dtest - d42)) / sc)
        gp.append(CV[f"B2_{t}_eq15printed_maxrel_gap"])
        d1.append(abs(CV[f"B2_{t}_eq15printed_dM1"]))
        _, sc1 = eq12_rate(x, N, kname, 1)
        m14.append(abs(np.sum(x * d14)) / sc1)
        g14.append(abs(d14.sum() / r0 - 1.0))
        B[f"k4_gap_{t}"] = gp[-1]
        B[f"k4_dM1_{t}"] = CV[f"B2_{t}_eq15printed_dM1"]
        B[f"k5_dM0_gap_{t}"] = g14[-1]
        B[f"b2_eq12_dM2_{t}"], B[f"b2_fp_dM2_{t}"] = r2, CV[f"B2_{t}_fp_dM2"]
        B[f"b2_eq12_dM0_{t}"] = r0
    B["k4_eq15i_gap"] = max(gi)
    B["k4_printed_gap_min"] = min(gp)
    B["k4_printed_dM1_min"] = min(d1)
    B["k5_eq14_dM1"] = max(m14)
    B["k5_dM0_gap_min"] = min(g14)


def study_const(cfg, B, CV):
    """C1, C4 (s = 1.5, 1.25), K6: constant kernel, Eq. 44 start, at the Fig. 5 states."""
    sc = states_const(cfg)
    T = [Tv for _, Tv in sc]
    times = [2 * Tv for Tv in T]
    for s in (2.0, 1.5, 1.25):
        x = grid_for(1e-3, 1e7, s=s, top="ceil")
        for pair in (("01", "12", "02") if s == 2.0 else ("01",)):
            agg, sol = _agg_solve(x, "constant", pair, project_eq44(x, pair), times, cfg)
            for c, (lab, Tv) in enumerate(sc):
                ex = const_moments(Tv)
                n = sol.y[:, c]
                r = {k: agg.moment(n, k) / ex[k] for k in range(5)}
                if s == 2.0:
                    CV[f"C1_const_s2_p{pair}_M0r_{lab}"] = r[0]
                    CV[f"C1_const_s2_p{pair}_M1_{lab}"] = r[1]
                    CV[f"C1_const_s2_p{pair}_M2r_{lab}"] = r[2]
                    for k in range(3):
                        B[f"k6_p{pair}_M{k}_{lab}"] = r[k]
                if pair == "01":
                    sl = "s2" if s == 2.0 else f"s{s:g}"
                    CV[f"C4_const_{sl}_p01_M3r_{lab}"] = r[3]
                    CV[f"C4_const_{sl}_p01_M4r_{lab}"] = r[4]
                    B[f"c4_{sl}_M3r_{lab}"], B[f"c4_{sl}_M4r_{lab}"] = r[3], r[4]
    B["k6_p12_M2_dev"] = max(abs(B[f"k6_p12_M2_{lab}"] - 1) for lab, _ in sc)
    # moments exact in time: (0,1) M0 and M1, (1,2) M1 and M2, (0,2) M0 (constant kernel closure)
    B["k6_exact_dev"] = max(abs(B[f"k6_p{p}_M{k}_{lab}"] - 1) for p, ks in (("01", (0, 1)), ("12", (1, 2)),
                                                                              ("02", (0,)))
                            for k in ks for lab, _ in sc)


def study_fig8(cfg, B, CV, data=None):
    """K7: the last Fig. 8 columns under three readings of the initial condition.

    ``eq44``: each pair's own projection of Eq. 44 (CHOSEN), M2 against the exact M2; ``mono``:
    a monodisperse start; ``h``: one array for every pair (the (0,1) projection), M2 against that
    array's own M2(0). The columns are matched on the analytic M2/M2(0) of the line.
    """
    G = np.array(G_FIG8)
    x = grid_for(1e-3, 1e7, s=cfg.s_fig8, top="ceil")
    for pair in ("01", "02"):
        agg, sol = _agg_solve(x, "constant", pair, project_eq44(x, pair), tuple(2.0 * 0.75 * (G - 1)), cfg)
        for k, g in enumerate(G):
            CV[f"C1_const_s2_p{pair}_M2r_eq44_G{g:g}"] = agg.moment(sol.y[:, k], 2) / (6.0 * g)
        agg, sol = _agg_solve(x, "constant", pair, monodisperse(x), tuple(G - 1.0), cfg)
        for k, g in enumerate(G):
            CV[f"C1_const_s2_p{pair}_M2r_mono_G{g:g}"] = agg.moment(sol.y[:, k], 2) / g
    for ic in ("eq44", "mono"):
        for pair in ("01", "02"):
            B[f"k7_{ic}_p{pair}"] = np.array([CV[f"C1_const_s2_p{pair}_M2r_{ic}_G{g:g}"] for g in G])
    N01 = project_eq44(x, "01")
    m20 = float(x ** 2 @ N01)
    for pair in ("01", "02"):   # M2 = M2(0) + M1^2 t with M1 = 2, so the line reaches G at t = (G - 1) M2(0) / 4
        agg, sol = _agg_solve(x, "constant", pair, N01, tuple((G - 1.0) * m20 / 4.0), cfg)
        B[f"k7_h_p{pair}"] = np.array([agg.moment(sol.y[:, k], 2) / (m20 * g) for k, g in enumerate(G)])
    if data is not None:
        d, sq = data["fig8_diamond"], data["fig8_square"]
        for ic in ("eq44", "mono", "h"):
            dev = B[f"k7_{ic}_p01"] / d - 1
            B[f"k7_{ic}_diamond_dev_lo"], B[f"k7_{ic}_diamond_dev_hi"] = float(dev.min()), float(dev.max())
            if ic != "h":
                B[f"k7_{ic}_diamond_dev"] = float(np.max(np.abs(dev)))
            dev = B[f"k7_{ic}_p02"] / sq - 1
            B[f"k7_{ic}_square_dev_lo"], B[f"k7_{ic}_square_dev_hi"] = float(dev.min()), float(dev.max())
            B[f"k7_{ic}_square_absdev_min"] = float(np.min(np.abs(dev)))


def study_const_ladder(cfg, B, CV):
    """C4 ladder, K10 (constant): nested grids s = 2^(1/q), q = 1..8, at N/N0 = 0.074."""
    sc = states_const(cfg)
    lab, Tv = sc[0]
    ex = const_moments(Tv)
    e2, e3 = [], []
    for q in (1, 2, 4, 8):
        x = grid_for(1e-3, 1e5, q=q, top="ceil")
        agg, sol = _agg_solve(x, "constant", "01", project_eq44(x, "01"), (2 * Tv,), cfg,
                              lower_only=cfg.lower_only)
        n = sol.y[:, -1]
        e2.append(agg.moment(n, 2) / ex[2] - 1)
        e3.append(agg.moment(n, 3) / ex[3] - 1)
        CV[f"C4_const_q{q}_p01_M2err_{lab}"], CV[f"C4_const_q{q}_p01_M3err_{lab}"] = e2[-1], e3[-1]
    for j in range(3):
        a, b = 2 ** j, 2 ** (j + 1)
        CV[f"C4_const_order_M2_q{a}_{b}"] = np.log2(e2[j] / e2[j + 1])
        CV[f"C4_const_order_M3_q{a}_{b}"] = np.log2(e3[j] / e3[j + 1])
    B["k10_const_order"] = CV["C4_const_order_M2_q4_8"]
    B["k10_const_err_q8"] = e2[-1]
    B["k10_const_errs"] = np.array(e2)


def study_sum(cfg, B, CV):
    """C2, K8, K9, the Fig. 9 comparison, IC truncation, integration error and the Jacobian."""
    ss = states_sum(cfg)
    from pymrm import checks
    taus = [t for _, t in ss]
    times = tuple(t / 2.0 for t in taus)
    s = cfg.s_sum
    x = grid_for(1e-3, 2.0 ** cfg.xm_sum, s=s, top="ceil")
    res = {}
    for pair in ("01", "12", "02"):
        agg, sol = _agg_solve(x, "sum", pair, project_eq44(x, pair), times, cfg, dense=(pair == "01"))
        for c, (lab, tau) in enumerate(ss):
            ex = sum_moments(tau)
            n = sol.y[:, c]
            CV[f"C2_sum_s2_p{pair}_M2r_{lab}"] = agg.moment(n, 2) / ex[2]
            CV[f"C2_sum_s2_p{pair}_M1_{lab}"] = agg.moment(n, 1) / 2.0
            CV[f"C2_sum_s2_p{pair}_M0r_{lab}"] = agg.moment(n, 0) / ex[0]
        res[pair] = (agg, sol)
    for k in ("01", "12", "02"):
        for lab, _ in ss:
            for m in ("M2r", "M1", "M0r"):
                B[f"c2_p{k}_{m}_{lab}"] = CV[f"C2_sum_s2_p{k}_{m}_{lab}"]
    agg, sol = res["01"]
    f = lambda tau: agg.moment(sol.sol(tau / 2.0), 2) / sum_moments(tau)[2] - cfg.k8_level
    r = checks.find_roots(f, taus[0], taus[2], n_scan=32)
    B["k8_n_roots"] = len(r["roots"])
    root = r["roots"][0] if len(r["roots"]) == 1 else np.nan   # no single crossing: nan, counted above
    CV["C2_sum_s2_p01_tau_at_ratio10"] = root
    CV["C2_sum_s2_p01_NoverN0_at_ratio10"] = float(np.exp(-root))
    B["k8_tau_cross"] = CV["C2_sum_s2_p01_tau_at_ratio10"]
    B["k8_N_cross"] = CV["C2_sum_s2_p01_NoverN0_at_ratio10"]
    B["k8_ratio_0039"] = CV["C2_sum_s2_p01_M2r_N0.039"]
    B["k8_factor_end"] = 1.0 / CV["C2_sum_s2_p02_M2r_tau4.5"]
    B["k8_p12_dev"] = max(abs(CV[f"C2_sum_s2_p12_M2r_{lab}"] - 1) for lab, _ in ss)
    # the t = 0 excess of the CHOSEN projection (Eq. 44: M0 = 1, M1 = 2, M2 = 6): the moment the pair does not keep
    B["ic_m2_ratio_01"] = res["01"][0].moment(project_eq44(x, "01"), 2) / 6.0
    B["ic_m0_ratio_12"] = res["12"][0].moment(project_eq44(x, "12"), 0)
    B["ic_m1_ratio_02"] = res["02"][0].moment(project_eq44(x, "02"), 1) / 2.0
    B["k8_ratio_vs_proj"] = B["k8_ratio_0039"] / B["ic_m2_ratio_01"]   # against the projected M2(0)


def study_sum_xm(cfg, B, CV):
    """C2 largest-pivot scan, K9: the (0,1) value at the Fig. 9 end against x_M = 2^e."""
    s = cfg.s_sum
    tau_end = states_sum(cfg)[2][1]
    scan, hscan = [], []
    for e in tuple(cfg.xm_scan) + (cfg.xm_sum,):
        xe = grid_for(1e-3, 2.0 ** e, s=s, top="ceil")
        a_, s_ = _agg_solve(xe, "sum", "01", project_eq44(xe, "01"), (tau_end / 2.0,), cfg)
        n = s_.y[:, -1]
        scan.append((e, a_.moment(n, 2) / sum_moments(tau_end)[2], a_.moment(n, 1) / 2.0))
        # reading H: M2 against the projected array's own M2(0) (the line is exp(2 tau) M2(0))
        hscan.append((e, a_.moment(n, 2) / (float(xe ** 2 @ project_eq44(xe, "01")) * np.exp(2.0 * tau_end))))
        if e in cfg.xm_scan:
            CV[f"C2_sum_s2_p01_M2r_tau4.5_xM2^{e}"] = scan[-1][1]
            CV[f"C2_sum_s2_p01_M1_tau4.5_xM2^{e}"] = scan[-1][2]
        if e in (26, 36):
            a_, s_ = _agg_solve(xe, "sum", "02", project_eq44(xe, "02"), (tau_end / 2.0,), cfg)
            CV[f"C2_sum_s2_p02_M2r_tau4.5_xM2^{e}"] = a_.moment(s_.y[:, -1], 2) / sum_moments(tau_end)[2]
            B[f"k9_p02_M2r_{e}"] = CV[f"C2_sum_s2_p02_M2r_tau4.5_xM2^{e}"]
    B["k9_scan"] = scan
    B["k9_H_scan"] = hscan
    for e, h in hscan:
        B[f"k9_H_{e}"] = h
    B["k9_H_top"] = hscan[-1][1]
    for e, m2, m1 in scan:
        B[f"k9_M2r_{e}"], B[f"k9_leak_{e}"] = m2, 1.0 - m1
    B["k9_M2r_top"], B["k9_leak_top"] = scan[-1][1], 1.0 - scan[-1][2]
    B["k9_change"] = abs(scan[-1][1] / scan[-2][1] - 1.0)


def study_sum_mono(cfg, B, CV):
    """Fig. 9 under a monodisperse start (M1 = 1, tau = t): the other reading of its initial condition."""
    s = cfg.s_sum
    for e in (cfg.xm_sum, 26):
        xe = grid_for(1e-3, 2.0 ** e, s=s, top="ceil")
        for pair in ("01", "02"):
            a_, s_ = _agg_solve(xe, "sum", pair, monodisperse(xe), (4.5,), cfg)
            B[f"fig9_mono_p{pair}_{e}"] = a_.moment(s_.y[:, -1], 2) / np.exp(9.0)


def study_ic(cfg, B, CV):
    """IC truncation: number and mass of Eq. 44 below the smallest pivot, which the projection drops."""
    B["ic_number_lost"], B["ic_mass_lost"] = ic_truncation(2.0 ** cfg.x1_exp)


def study_sum_tol(cfg, B, CV):
    """The integration error of the test value (rtol 1e-10 against 1e-12 with atol/100)."""
    ss = states_sum(cfg)
    taus = [t for _, t in ss]
    times = tuple(t / 2.0 for t in taus)
    xt = cfg.anchor * pivots(1, cfg.x1_exp, 44)
    a1, s1 = _agg_solve(xt, "sum", "01", project_eq44(xt, "01"), times, cfg, dense=True)
    a2, s2 = _agg_solve(xt, "sum", "01", project_eq44(xt, "01"), times, cfg, rtol=1e-12, atol_scale=0.01)
    v1 = a1.moment(s1.y[:, 1], 2) / sum_moments(taus[1])[2]
    v2 = a2.moment(s2.y[:, 1], 2) / sum_moments(taus[1])[2]
    B["int_err_test"] = abs(v1 / v2 - 1.0)
    B["test_value"], B["test_value_tight"] = v1, v2


def study_sum_jac(cfg, B, CV):
    """Jacobian against central differences (pymrm.checks.check_jacobian) at an Eq. 44 state."""
    from pymrm import checks
    xt = grid_for(1e-3, 2.0 ** 44, top="ceil")
    aj = FixedPivotAggregation(xt[:40], "sum", "01")
    N0 = project_eq44(xt[:40], "01") + 1e-3
    chk = checks.check_jacobian(lambda N: (aj.rhs(N), aj.jac(N, defect=cfg.jac_defect)), N0)
    B["jac_rel_err"] = chk["max_rel_error"]


def study_sum_ladder(cfg, B, CV):
    """C3 ladder, K10 (sum): nested grids s = 2^(1/q), q = 1..16, at the three states."""
    ss = states_sum(cfg)
    from pymrm import checks
    times = tuple(t / 2.0 for _, t in ss)
    qs = tuple(cfg.ladder_q)
    errs = {lab: [] for lab, _ in ss}
    M2 = {lab: [] for lab, _ in ss}
    tol = {}
    for q in qs:
        x = grid_for(1e-3, 1e13 if q <= 4 else 1e8, q=q, top="ceil")
        agg, sol = _agg_solve(x, "sum", "01", project_eq44(x, "01"), times, cfg, rtol=cfg.rtol_ladder,
                              lower_only=cfg.lower_only, atol_scale=cfg.atol_ladder)
        for c, (lab, tau) in enumerate(ss):
            r = agg.moment(sol.y[:, c], 2) / sum_moments(tau)[2]
            M2[lab].append(r)
            errs[lab].append(r - 1.0)
            CV[f"C3_sum_q{q}_p01_M2err_{lab}"] = r - 1.0
        if q == 8:   # integration error at this level: rtol 1e-12, atol / 100
            a2, s2 = _agg_solve(x, "sum", "01", project_eq44(x, "01"), times, cfg, rtol=1e-12,
                                atol_scale=0.01, lower_only=cfg.lower_only)
            for c, (lab, tau) in enumerate(ss):
                tol[lab] = abs(a2.moment(s2.y[:, c], 2) / sum_moments(tau)[2] - M2[lab][-1])
    for lab, _ in ss:
        es = errs[lab]
        for j in range(len(qs) - 1):
            CV[f"C3_sum_order_{lab}_q{qs[j]}_{qs[j + 1]}"] = np.log2(es[j] / es[j + 1])
        oo = checks.observed_orders(lambda n: M2[lab][qs.index(n)], qs, ratio=2.0)
        for j in range(len(qs) - 2):
            CV[f"C3_sum_selfconv_{lab}_q{qs[j]}_{qs[j + 1]}_{qs[j + 2]}"] = oo["orders"][j]
        a, b, c = qs[-3:]
        B[f"k10_sum_order4_8_{lab}"] = CV[f"C3_sum_order_{lab}_q{a}_{b}"]
        B[f"k10_sum_order8_16_{lab}"] = CV[f"C3_sum_order_{lab}_q{b}_{c}"]
        B[f"k10_sum_self_{lab}"] = CV[f"C3_sum_selfconv_{lab}_q{a}_{b}_{c}"]
        B[f"k10_sum_order_{lab}"] = B[f"k10_sum_order8_16_{lab}"]   # the K10 verdict
        B[f"k10_sum_err_finest_{lab}"] = es[-1]
        B[f"k10_sum_errs_{lab}"] = np.array(es)
        B[f"k10_companion_{lab}"] = abs(es[-1]) / max(tol[lab], 1e-300)
    B["k10_companion_min"] = min(B[f"k10_companion_{lab}"] for lab, _ in ss)


def _err_fine(s, cfg):
    x = grid_for(1e-3, 1e13 if s > 1.11 else 1e8, s=s, top="ceil")
    agg, sol = _agg_solve(x, "sum", "01", project_eq44(x, "01"), (2.25,), cfg)
    return agg.moment(sol.y[:, -1], 2) / sum_moments(4.5)[2] - 1.0


def study_sum_fine(cfg, B, CV):
    """C3 s ladder, K11: s = 1.5, 1.25, 1.1, 1.05 at the Fig. 9 end; where the band flips."""
    from pymrm import checks
    for s in cfg.s_fine:
        CV[f"C3_sum_s{s:g}_p01_M2err_tau4.5"] = _err_fine(s, cfg)
    B["k11_err"] = np.array([CV[f"C3_sum_s{s:g}_p01_M2err_tau4.5"] for s in cfg.s_fine])
    B["k11_err_last"] = B["k11_err"][-1]


def study_sum_flip(cfg, B, CV):
    """K11: the grid ratio at which the (0,1) error at the Fig. 9 end crosses the CHOSEN band."""
    from pymrm import checks
    r = checks.find_roots(lambda s: _err_fine(s, cfg) - cfg.k11_band, 1.05, 1.1, n_scan=2, xtol=1e-4)
    B["k11_n_roots"] = len(r["roots"])
    B["k11_flip_s"] = r["roots"][0] if len(r["roots"]) == 1 else np.nan


def study_prod(cfg, B, CV):
    """C6, K12: product kernel, Eq. 44 start, at N/N0 = 0.925, 0.8 and 0.75."""
    s = cfg.s_prod
    x = grid_for(1e-3, 1e8, s=s, top="ceil")
    t1 = (1 - 0.925) / 2
    for pair in ("01", "12", "02"):
        agg, sol = _agg_solve(x, "product", pair, project_eq44(x, pair), (t1,), cfg)
        ex = prod_moments(t1)
        n = sol.y[:, -1]
        for k in (0, 2, 3):
            CV[f"C6_prod_s2_p{pair}_M{k}r_N0.925"] = agg.moment(n, k) / ex[k]
            B[f"k12_p{pair}_M{k}r"] = CV[f"C6_prod_s2_p{pair}_M{k}r_N0.925"]
    B["k12_M2_dev"] = max(abs(B["k12_p12_M2r"] - 1), abs(B["k12_p02_M2r"] - 1))
    loss = []
    for xm in cfg.xm_prod:
        xx = grid_for(1e-3, xm, s=s, top="ceil")
        agg, sol = _agg_solve(xx, "product", "01", project_eq44(xx, "01"), (0.1, 0.125), cfg)
        tag = f"xM1e{round(np.log10(xm))}"
        CV[f"C6_prod_s2_p01_M2r_N0.8_{tag}"] = agg.moment(sol.y[:, 0], 2) / prod_moments(0.1)[2]
        CV[f"C6_prod_s2_p01_massloss_N0.75_{tag}"] = 1.0 - agg.moment(sol.y[:, 1], 1) / 2.0
        B[f"k12_M2r_08_{tag}"] = CV[f"C6_prod_s2_p01_M2r_N0.8_{tag}"]
        loss.append(CV[f"C6_prod_s2_p01_massloss_N0.75_{tag}"])
    B["k12_loss_1e6"], B["k12_loss_1e10"] = loss
    B["k12_loss_min"] = min(loss)
    B["k12_loss_change"] = abs(loss[1] / loss[0] - 1.0)


def study_brk(cfg, B, CV):
    """C5, K13: binary breakage on fixed pivots with the zero pivot."""
    errs = []
    id_n, id_m = 0.0, 0.0
    for s, tag in ((1.5, "s1.5"), (2.0, "s2"), (cfg.brk_coarse, "s3"), (2.0 ** 0.5, "q2"), (2.0 ** 0.25, "q4"),
                   (2.0 ** 0.125, "q8")):
        x = breakage_grid(s=s, x_lo=1e-5, zero=cfg.zero_pivot)
        brk, sol = _brk_solve(x)
        G = x ** 2
        for c, t in enumerate((10.0, 3e4)):
            N = sol.y[:, c]
            CV[f"C5_brk_{tag}_Nr_t{t:g}"] = N.sum() / breakage_number(t)
            B[f"k13_{tag}_Nr_t{t:g}"] = CV[f"C5_brk_{tag}_Nr_t{t:g}"]
            # numbers: each break adds one particle (gamma = 2); mass: no change (Eq. 33 with x_1 = 0)
            id_n = max(id_n, abs(brk.moment_rates(N, 0) - np.sum(G * N)) / np.sum(G * N))
            id_m = max(id_m, abs(brk.moment_rates(N, 1)) / np.sum(G * x * N))
        if tag in ("s2", "q2", "q4", "q8"):
            errs.append(CV[f"C5_brk_{tag}_Nr_t30000"] - 1.0)
    with np.errstate(invalid="ignore"):   # errors of opposite sign (a defect row): no order, nan
        for j in range(3):
            CV[f"C5_brk_order_q{2 ** j}_{2 ** (j + 1)}"] = np.log2(errs[j] / errs[j + 1])
    B["k13_number_identity"], B["k13_mass_identity"] = id_n, id_m
    B["k13_s3_ratio_max"] = max(B["k13_s3_Nr_t10"], B["k13_s3_Nr_t30000"])
    B["k13_order"] = CV["C5_brk_order_q4_8"]


def study_corners(cfg, B, CV):
    """K8 and K12 at the half-unit corners of the printed states N/N0 = 0.039 (sum) and 0.75 (product)."""
    (_, _), (_, r) = dict(cfg.printed)["sum"]
    corner = (float(r) + _half_unit(r), float(r) - _half_unit(r))     # N/N0 high, low
    taus = [-np.log(c) for c in corner]
    B["k8_corner_N_hi"], B["k8_corner_N_lo"] = corner
    x = grid_for(1e-3, 2.0 ** cfg.xm_sum, s=cfg.s_sum, top="ceil")
    agg, sol = _agg_solve(x, "sum", "01", project_eq44(x, "01"), tuple(t / 2.0 for t in taus), cfg)
    for c, (tag, tau) in enumerate(zip(("hiN", "loN"), taus)):
        B[f"k8_corner_ratio_{tag}"] = agg.moment(sol.y[:, c], 2) / sum_moments(tau)[2]
    B["k8_corner_ratio_min"] = min(B["k8_corner_ratio_hiN"], B["k8_corner_ratio_loN"])
    (_, _), (_, r) = dict(cfg.printed)["product"]
    corner = (float(r) + _half_unit(r), float(r) - _half_unit(r))
    times = tuple((1.0 - c) / 2.0 for c in corner)
    B["k12_corner_N_hi"], B["k12_corner_N_lo"] = corner
    loss = {}
    for xm in cfg.xm_prod:
        xx = grid_for(1e-3, xm, s=cfg.s_prod, top="ceil")
        agg, sol = _agg_solve(xx, "product", "01", project_eq44(xx, "01"), times, cfg)
        loss[xm] = [1.0 - agg.moment(sol.y[:, c], 1) / 2.0 for c in range(2)]
    lo_x, hi_x = cfg.xm_prod[0], cfg.xm_prod[-1]
    for c, tag in enumerate(("hiN", "loN")):
        B[f"k12_corner_loss_{tag}"] = loss[lo_x][c]
    B["k12_corner_loss_min"] = min(min(v) for v in loss.values())
    B["k12_corner_change_max"] = max(abs(loss[hi_x][c] / loss[lo_x][c] - 1.0) for c in range(2))


def _fig9_reads(t, m2, plus, c):
    """Read ratios of Fig. 9: each column against exp(2 c t), the last against the + marker."""
    r = np.asarray(m2, dtype=float) / np.exp(2.0 * c * np.asarray(t, dtype=float))
    r[-1] = m2[-1] / plus
    return r


def study_fig9(cfg, B, CV, data=None):
    """K7, K9: Fig. 9 under three readings of the initial condition, and the end value at the other end time.

    Readings (see ``study_fig8``): ``eq44`` CHOSEN, ``mono``, ``h``. The columns of the digitised
    diamonds (numbers and mass, pair (0,1)) and squares (numbers and v^2, pair (0,2)) sit at
    tau = c t; the last column is read against the + marker. Deviations are page / read - 1.
    """
    (t1, r1) = dict(cfg.printed)["sum"][0]
    tau_alt = cfg.fig9_t_end * (-np.log(float(r1))) / t1    # the end time on the time scale of the first printed state
    x = grid_for(1e-3, 2.0 ** cfg.xm_sum, s=cfg.s_sum, top="ceil")
    agg, sol = _agg_solve(x, "sum", "01", project_eq44(x, "01"), (tau_alt / 2.0,), cfg)
    B["k9_tau_alt"] = tau_alt
    B["k9_M2r_tau_alt"] = agg.moment(sol.y[:, -1], 2) / sum_moments(tau_alt)[2]
    if data is None:
        return
    c = cfg.fig9_c
    td, ts = np.asarray(data["fig9_t_diamond"]), np.asarray(data["fig9_t_square"])
    rd = _fig9_reads(td, data["fig9_m2_diamond"], data["fig9_plus"], c)
    rs = _fig9_reads(ts, data["fig9_m2_square"], data["fig9_plus"], c)

    def record(tag, ser, page, read):
        dev = page / read - 1.0
        B[f"fig9_{tag}_{ser}_dev_lo"], B[f"fig9_{tag}_{ser}_dev_hi"] = float(dev[:-1].min()), float(dev[:-1].max())
        B[f"fig9_{tag}_{ser}_dev_last"] = float(dev[-1])

    for e, sfx in ((cfg.xm_sum, "xM"), (26, "x26")):
        xe = grid_for(1e-3, 2.0 ** e, s=cfg.s_sum, top="ceil")
        N01 = project_eq44(xe, "01")
        m20 = float(xe ** 2 @ N01)
        for ser, t, rd_, pair in (("diamond", td, rd, "01"), ("square", ts, rs, "02")):
            if ser == "square" and sfx == "x26":
                continue
            tau = c * t
            ex = np.array([sum_moments(v)[2] for v in tau])
            agg, sol = _agg_solve(xe, "sum", pair, project_eq44(xe, pair), tuple(tau / 2.0), cfg)
            m2 = np.array([agg.moment(sol.y[:, k], 2) for k in range(tau.size)])
            record("eq44" + sfx, ser, m2 / ex, rd_)
            agg, sol = _agg_solve(xe, "sum", pair, monodisperse(xe), tuple(tau), cfg)
            m2 = np.array([agg.moment(sol.y[:, k], 2) for k in range(tau.size)])
            record("mono" + sfx, ser, m2 / np.exp(2.0 * tau), rd_)
            agg, sol = _agg_solve(xe, "sum", pair, N01, tuple(tau / 2.0), cfg)
            m2 = np.array([agg.moment(sol.y[:, k], 2) for k in range(tau.size)])
            record("h" + sfx, ser, m2 / (m20 * np.exp(2.0 * tau)), rd_)


STUDIES = {"closed": study_closed, "scales": study_scales, "events": study_events,
           "rates": study_rates, "const": study_const, "const_ladder": study_const_ladder,
           "sum": study_sum, "sum_xm": study_sum_xm, "sum_mono": study_sum_mono,
           "sum_tol": study_sum_tol, "sum_jac": study_sum_jac, "sum_flip": study_sum_flip, "sum_ladder": study_sum_ladder, "sum_fine": study_sum_fine,
           "prod": study_prod, "brk": study_brk, "ic": study_ic, "fig8": study_fig8, "fig9": study_fig9,
           "corners": study_corners}


def run(cfg=Config(), only=tuple(STUDIES), data=None, times=None):
    """Run the named studies with one configuration.

    Parameters
    ----------
    cfg : Config
    only : tuple of str
        Studies to run (keys of ``STUDIES``).
    data : dict, optional
        Digitised Fig. 8 ratios (``fig8_diamond``, ``fig8_square``) for K7.
    times : dict, optional
        Filled with the wall time of each study.

    Returns
    -------
    B, CV : dict
        Claim inputs and the check-value rows computed.

    Notes
    -----
    Solves are cached by their arguments within one page run (``clear_cache`` starts a new
    one), so a break-table row re-solves only what its defect changes.
    """
    import time as _time
    B, CV = {}, {}
    for name in only:
        t0 = _time.time()
        if name in ("fig8", "fig9"):
            STUDIES[name](cfg, B, CV, data)
        else:
            STUDIES[name](cfg, B, CV)
        if times is not None:
            times[name] = times.get(name, 0.0) + _time.time() - t0
    return B, CV

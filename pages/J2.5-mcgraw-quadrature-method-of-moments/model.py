"""McGraw (1997) quadrature method of moments for pure growth, with its direct form.

The functions rebuild, for droplets growing as dr/dt = phi(r) from the Khrgian-Mazin start
f0(r) = a r^2 exp(-b r) (McGraw Eq. 11), the exact moments along the characteristics
(McGraw Eqs. B1-B3), the product-difference (PD) algorithm of Gordon (1968) as McGraw prints it
(Eqs. A1-A10, Eq. A5 with P(1, n-1) in its denominator), the quadrature closure as a moment ODE (McGraw Eqs. 5-6), its
closed form for pure growth, the direct form DQMOM (Marchisio and Fox 2005, Eqs. 11, 18-26),
the Laguerre closure (McGraw Eq. 10), Marchisio and Fox's power-law test (Section 4.1) and a
first-order upwind sectional solution built on pymrm operators.

The class covered: pure growth in one internal coordinate (no aggregation, breakage or
nucleation). Functions that hold only for the diffusion law phi = k2/r raise for other laws.

No plotting and no data loading here; ``run`` returns every number the page uses.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
import math
import time
import warnings

import numpy as np
from scipy.integrate import quad_vec, solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import expm_multiply
from scipy.special import gammainc, roots_genlaguerre

from pymrm import construct_convflux_upwind, construct_div
from pymrm.checks import find_roots, observed_orders

# Table 1 of McGraw (1997), entries in the order the page scores them (strings: half units)
TABLE1_KEYS = ("a1", "a2", "a3", "b1", "b2", "r1", "r2", "r3", "w1", "w2", "w3")
PANEL_PX = {  # pixels per plotted unit, from the digitising calibration of each sidecar
    "fig3_mu5": 401.5 / 0.015,   # McGraw Fig. 3, mu5 panel, px per percent
    "fig3_mu1": 486.5 / 0.20,    # McGraw Fig. 3, mu1 panel, px per percent
    "fig2_mu5": 268.0 / 30e3,    # McGraw Fig. 2, px per um^5
    "fig2_mu4": 213.0 / 2000.0,  # px per um^4
    "fig2_mu3": 222.0 / 200.0,   # px per um^3
    "mf_fig1": 29.15,            # Marchisio and Fox Fig. 1, px per unit d32
}


@dataclass(frozen=True)
class Config:
    """Every published parameter and every defect argument of the page.

    Defaults are the baseline. Each break row of the page changes one field.
    """
    k2: float = 0.78            # um^2/s, McGraw p. 259
    b: float = 0.6              # 1/um, McGraw Eq. 11 and p. 259 (a = b^3/2 normalises f0)
    t_end: float = 20.0         # s, McGraw Figs. 1-3
    n_out: int = 41             # CHOSEN output times on [0, t_end]
    rtol: float = 1e-12         # DOP853 relative tolerance (CHOSEN)
    a5: str = "corrected"       # "corrected" P(1,n-1) or "printed" P(1,n-2) in Eq. A5
    pd_scale: bool = True       # CHOSEN mean scaling of the moments before PD
    a10_square: bool = True     # Eq. A10 w = mu0 v1^2; False drops the square (defect)
    c2_exact_input: str = "exact"     # input of the "exact moments" reading of Table 1
    c2_f32_input: str = "exact"      # moments rounded to float32 for the float reading
    c3_digits: int = 0          # 0: printed moments; else exact moments to this many digits
    c3_exact: tuple = ()        # indices of printed moments replaced by exact values
    mf_nodes_N: int = 3         # N of the PD nodes compared with MF p. 54
    even_law: tuple = ("diff",)  # growth law of the even-moment identity study
    lin_c2: float = 0.0         # quadratic term added to the CHOSEN linear law
    N: int = 3                  # nodes of the main QMOM run
    tab_start: str = "table"    # start of the run scored as "Table 1 start" (C10)
    exact_start: str = "exact"  # start of the run scored as "exact start" (C10)
    lag_reading_a: str = "gamma"   # Laguerre higher moments scored as reading A
    lag_reading_b: str = "ode"     # and as reading B
    lag_frozen_mu2: bool = False   # mu2 frozen at mu2(0) inside Eq. 10 (defect)
    dq_g_at_wxi: bool = False   # DQMOM only: G evaluated at w xi for xi (defect)
    dq_src_kplus1: bool = False  # DQMOM only: source rows with (k + 1) for k (defect)
    mf_cmp: tuple = (2, 3)      # node numbers compared in MF Section 4.1
    mf_reading_a: str = "d32"   # MF Fig. 1 ordinate scored as reading A
    mf_reading_b: str = "normalised"
    ladder: tuple = (1, 2, 3, 4, 5, 6, 7, 8)   # CHOSEN N ladder
    pd_N_max: int = 12          # PD conditioning scan to this N
    pd_scale_by: float = 1.0    # PD scaling length in units of the mean (CHOSEN 1; sensitivity)
    a5_reading: str = "printed"  # Eq. A5 of the reading scored as "as printed" (A7)
    fv_rmax: float = 64.0       # um, CHOSEN sectional domain
    fv_ns: tuple = (100, 200, 400, 800, 1600, 3200, 6400)   # CHOSEN sectional ladder
    fv_k2_factor: float = 1.0   # growth constant in the sectional operator only (defect)
    fv_self_levels: tuple = ()  # levels of the sectional self-convergence order; () = finest three
    gl_n: int = 40              # Gauss-Legendre points per panel in the reference check
    c3_shift_on: str = "nodes"  # "nodes": shift of nodes and weights; "moments": round trip


C0 = Config()


# ---------------------------------------------------------------- growth laws and exact moments
def phi(law, r, k2):
    """Growth rate dr/dt of ``law`` at radius ``r``.

    ``("diff",)``: k2/r (McGraw Eq. 8). ``("lin", c0, c1[, c2])``: c0 + c1 r (+ c2 r^2).
    ``("cube", kp)``: kp/r^2. For another law add a branch here, and one to ``characteristic``
    for the closed form.
    """
    if law[0] == "diff":
        return k2 / r
    if law[0] == "lin":
        c2 = law[3] if len(law) > 3 else 0.0
        return law[1] + law[2] * r + c2 * r * r
    if law[0] == "cube":
        return law[1] / r ** 2
    raise ValueError(f"unknown growth law {law!r}")


def characteristic(law, r0, t, k2):
    """Radius at time ``t`` of a droplet that had radius ``r0`` at t = 0 (closed forms)."""
    r0 = np.asarray(r0, dtype=float)
    if law[0] == "diff":
        return np.sqrt(r0 ** 2 + 2.0 * k2 * t)
    if law[0] == "cube":
        return np.cbrt(r0 ** 3 + 3.0 * law[1] * t)
    if law[0] == "lin":
        c0, c1 = law[1], law[2]
        c2 = law[3] if len(law) > 3 else 0.0
        if c1 == 0.0 and c2 == 0.0:   # constant rate (free-molecular growth)
            return r0 + c0 * t
        if c2 == 0.0:
            return (r0 + c0 / c1) * np.exp(c1 * t) - c0 / c1
        if c2 > 0.0:
            raise ValueError("the quadratic law needs c2 < 0 (bounded growth)")
        disc = math.sqrt(c1 * c1 - 4.0 * c0 * c2)
        p, q = (-c1 - disc) / (2.0 * c2), (-c1 + disc) / (2.0 * c2)   # p > 0 > q
        lam = -c2 * (p - q)
        g = (r0 - p) / (r0 - q) * np.exp(-lam * t)
        return (p - g * q) / (1.0 - g)
    raise ValueError(f"unknown growth law {law!r}")


def f0(r, b):
    """Normalised Khrgian-Mazin density (McGraw Eq. 11 with a = b^3/2)."""
    return 0.5 * b ** 3 * r ** 2 * np.exp(-b * r)


def f0_moments(kmax, b):
    """Moments mu_k(0) = (k + 2)!/(2 b^k), k = 0..kmax."""
    return np.array([math.factorial(k + 2) / (2.0 * b ** k) for k in range(kmax + 1)])


_PANELS = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.0, 6.0, 10.0, 16.0, 25.0, 40.0, 70.0, 110.0)


def _gl_rule(n=40):
    """Composite Gauss-Legendre rule on graded panels of [0, 110] um (f0 below 1e-25 beyond)."""
    x, w = np.polynomial.legendre.leggauss(n)
    xs, ws = [], []
    for lo, hi in zip(_PANELS[:-1], _PANELS[1:]):
        xs.append(0.5 * (hi - lo) * x + 0.5 * (hi + lo))
        ws.append(0.5 * (hi - lo) * w)
    return np.concatenate(xs), np.concatenate(ws)


_R0, _W0 = _gl_rule()


def exact_moments(ks, ts, cfg=C0, law=("diff",), n_gl=40):
    """Exact moments mu_k(t) = int (R(t; r0))^k f0(r0) dr0 along the characteristics.

    Composite Gauss-Legendre (graded panels, ``n_gl`` points each); the page checks it against
    adaptive quadrature. Returns an array of shape (len(ts), len(ks)).
    """
    ks = np.atleast_1d(np.asarray(ks, dtype=float))
    ts = np.atleast_1d(np.asarray(ts, dtype=float))
    r0, w0 = (_R0, _W0) if n_gl == 40 else _gl_rule(n_gl)
    R = characteristic(law, r0[None, :], ts[:, None], cfg.k2)
    wf = w0 * f0(r0, cfg.b)
    return np.einsum("j,tjk->tk", wf, R[:, :, None] ** ks[None, None, :])


def exact_moments_quad(ks, ts, cfg=C0, law=("diff",)):
    """The same moments by adaptive vector quadrature (scipy quad_vec, epsrel 1e-14)."""
    ks = np.atleast_1d(np.asarray(ks, dtype=float))
    ts = np.atleast_1d(np.asarray(ts, dtype=float))

    def integrand(r0):
        R = characteristic(law, r0, ts, cfg.k2)
        return f0(r0, cfg.b) * R[:, None] ** ks[None, :]

    out = np.zeros((ts.size, ks.size))
    for lo, hi in zip(_PANELS[:-1], _PANELS[1:]):
        out += quad_vec(integrand, lo, hi, epsabs=0.0, epsrel=1e-14, limit=400)[0]
    return out


def exact_density(r, t, cfg=C0):
    """Exact density at time t for phi = k2/r (McGraw Eq. B3)."""
    c = 2.0 * cfg.k2 * t
    r = np.asarray(r, dtype=float)
    out = np.zeros_like(r)
    m = r > math.sqrt(c)
    s = np.sqrt(r[m] ** 2 - c)
    out[m] = r[m] / s * f0(s, cfg.b)
    return out


# ---------------------------------------------------------------- PD algorithm (App. A)
def pd(m, N, a5="corrected", scale=True, square=True, p10=1.0, scale_by=1.0):
    """Gauss quadrature of N nodes from the moments m[0..2N-1] by the PD algorithm.

    Eqs. A1-A3 build P, Eq. A5 the vector alpha (``a5="corrected"``: denominator
    P(1,n) P(1,n-1); ``"printed"``: P(1,n) P(1,n-2), with P(1,0) = ``p10``, which A1-A3 do not
    define), Eq. A7 the Jacobi matrix, Eqs. A9-A10 the nodes and weights. ``scale`` divides the
    moments by mu_0 and by ``scale_by`` times the mean to the power k first (CHOSEN, undone
    afterwards).

    Returns
    -------
    dict
        ``r`` (ascending), ``w``, ``a``, ``b``, ``alpha``, ``p1`` (|P(1,j)|, j = 1..2N+1) and
        ``ok``: False when an alpha(n), n >= 2, is not finite and positive; then ``r`` and ``w``
        are None. This happens when the products in P underflow or overflow. It also happens when
        round-off exceeds a difference in P, for example for a very narrow start or for one with
        fewer than N distinct sizes; then take a smaller N. In the last case round-off can also
        leave ``ok`` True, with an extra node of nearly zero weight and a meaningless radius.
    """
    m = np.asarray(m, dtype=float)[: 2 * N]
    m0 = m[0]
    mean = scale_by * m[1] / m[0] if scale else 1.0
    mm = m / m0 / mean ** np.arange(2 * N)
    n2 = 2 * N + 1
    P = np.zeros((n2 + 2, n2 + 2))   # 1-based indices; P[1, 0] = p10 stands for P(1,0)
    P[1, 0] = p10
    P[1, 1] = 1.0
    for i in range(1, 2 * N + 1):
        P[i, 2] = (-1) ** (i - 1) * mm[i - 1]
    with np.errstate(all="ignore"):
        for j in range(3, n2 + 1):
            for i in range(1, n2 + 2 - j):
                P[i, j] = P[1, j - 1] * P[i + 1, j - 2] - P[1, j - 2] * P[i + 1, j - 1]
        alpha = np.zeros(2 * N + 1)
        for n in range(2, 2 * N + 1):
            low = n - 1 if a5 == "corrected" else n - 2
            alpha[n] = P[1, n + 1] / (P[1, n] * P[1, low])
        ok = bool(np.all(np.isfinite(alpha[2:])) and np.all(alpha[2:] > 0.0))
        a = np.array([alpha[2 * n] + alpha[2 * n - 1] for n in range(1, N + 1)])
        bb = np.array([alpha[2 * n + 1] * alpha[2 * n] for n in range(1, N)])
    out = {"a": a * mean, "b": np.sqrt(np.abs(bb)) * mean, "alpha": alpha, "ok": ok,
           "p1": np.abs(P[1, 1:n2 + 1]), "P": P, "r": None, "w": None}
    if not ok and a5 == "corrected":
        return out
    if np.any(bb <= 0) or not np.all(np.isfinite(bb)):
        out["ok"] = False
        return out
    lam, vec = eigh_tridiagonal(a, np.sqrt(bb))
    w = vec[0] ** 2 if square else np.abs(vec[0])
    out.update(r=lam * mean, w=m0 * w)
    return out


def gauss_f0(N, b):
    """Exact Gauss nodes of f0: generalised Laguerre, alpha = 2, scaled by 1/b."""
    x, w = roots_genlaguerre(N, 2.0)
    return x / b, w / w.sum()


def table1_score(got, printed):
    """Hits of the 11 Table 1 entries at half a unit of the printed last digit, and margins."""
    hits, margins = 0, {}
    for key in TABLE1_KEYS:
        txt = printed[key]
        half = 5.0 * 10.0 ** (-len(txt.split(".")[1]) - 1)
        margins[key] = half - abs(got[key] - float(txt))
        hits += margins[key] >= 0
    return int(hits), margins


def table1_entries(res):
    """Map a PD result to Table 1's keys (r_n and w_n listed largest node first)."""
    order = np.argsort(res["r"])[::-1]
    got = {f"a{i + 1}": v for i, v in enumerate(res["a"])}
    got.update({f"b{i + 1}": v for i, v in enumerate(res["b"])})
    got.update({f"r{i + 1}": res["r"][j] for i, j in enumerate(order)})
    got.update({f"w{i + 1}": res["w"][j] for i, j in enumerate(order)})
    return got


# ---------------------------------------------------------------- QMOM: closed form and moment ODE
def qmom_closed(r0, w0, ts, ks, cfg=C0, law=("diff",)):
    """Closed form of N-node QMOM for pure growth: fixed weights, nodes on the characteristics."""
    ts = np.atleast_1d(np.asarray(ts, dtype=float))
    R = characteristic(law, np.asarray(r0)[None, :], ts[:, None], cfg.k2)
    return np.einsum("i,tik->tk", w0, R[:, :, None] ** np.asarray(ks, float)[None, None, :])


def qmom_ode(m_start, N, ts, cfg=C0, law=("diff",)):
    """QMOM moment ODE (McGraw Eqs. 5-6) with the PD algorithm at every call (DOP853)."""
    ks = np.arange(2 * N)

    def rhs(_, m):
        q = pd(m, N, cfg.a5, cfg.pd_scale, cfg.a10_square)
        if not q["ok"]:
            raise FloatingPointError("PD failed inside the QMOM ODE")
        r, w = q["r"], q["w"]
        return ks * np.array([np.sum(w * r ** (k - 1.0) * phi(law, r, cfg.k2)) for k in ks])

    m_start = np.asarray(m_start, float)[: 2 * N]
    sol = solve_ivp(rhs, (0.0, ts[-1]), m_start, method="DOP853", t_eval=ts, rtol=cfg.rtol,
                    atol=cfg.rtol * np.abs(m_start))
    if sol.status != 0:
        raise RuntimeError(f"QMOM ODE failed: {sol.message}")
    return sol.y.T


def dqmom_ode(r0, w0, ts, cfg=C0, law=("diff",)):
    """DQMOM (Marchisio and Fox Eqs. 11, 32, 67): transport w and w xi by the 2N linear system.

    Returns the moments k = 0..2N-1 and the weights at ``ts``.
    """
    N = len(r0)
    ks = np.arange(2 * N, dtype=float)

    def rhs(_, y):
        w, z = y[:N], y[N:]
        xi = z / w
        A1 = (1.0 - ks[:, None]) * xi[None, :] ** ks[:, None]
        A2 = ks[:, None] * xi[None, :] ** (ks[:, None] - 1.0)
        g = phi(law, z if cfg.dq_g_at_wxi else xi, cfg.k2)
        fac = ks + 1.0 if cfg.dq_src_kplus1 else ks
        S = fac * np.sum(w[None, :] * xi[None, :] ** (ks[:, None] - 1.0) * g[None, :], axis=1)
        return np.linalg.solve(np.hstack([A1, A2]), S)

    y0 = np.concatenate([w0, w0 * r0])
    sol = solve_ivp(rhs, (0.0, ts[-1]), y0, method="DOP853", t_eval=ts, rtol=cfg.rtol,
                    atol=cfg.rtol * np.abs(y0))
    if sol.status != 0:
        raise RuntimeError(f"DQMOM failed: {sol.message}")
    w, z = sol.y[:N].T, sol.y[N:].T
    xi = z / w
    mom = np.einsum("ti,tik->tk", w, xi[:, :, None] ** ks[None, None, :])
    return mom, w


# ---------------------------------------------------------------- Laguerre closure (Eq. 10)
def laguerre(cfg=C0, law=("diff",), with_b=False):
    """Laguerre closure: Eqs. 9 with mu_-1 from Eq. 10, mu_0 = 1, mu_2 from Eq. 13a.

    Valid only for phi = k2/r (Eqs. 9) and only from McGraw's start (Eq. 11 with ``cfg.b``).
    Returns the dense solution of mu_1 (and of mu_3, mu_5 for reading B:
    dmu_k/dt = k k2 mu_(k-2)).
    """
    if law[0] != "diff":
        raise ValueError("the Laguerre closure of Eqs. 9-10 holds only for phi = k2/r")
    m = f0_moments(5, cfg.b)

    def mu2(t):
        return m[2] + 2.0 * cfg.k2 * t

    def rhs(t, y):
        m2 = m[2] if cfg.lag_frozen_mu2 else mu2(t)
        mum1 = y[0] / (2.0 * y[0] ** 2 - m2)              # Eq. 10 with mu_0 = 1
        out = [cfg.k2 * mum1]
        if with_b:   # reading B: dmu_k/dt = k k2 mu_(k-2), k = 3, 5
            out += [3.0 * cfg.k2 * y[0], 5.0 * cfg.k2 * y[1]]
        return out

    y0 = [m[1], m[3], m[5]] if with_b else [m[1]]
    sol = solve_ivp(rhs, (0.0, cfg.t_end), y0, method="DOP853", rtol=cfg.rtol,
                    atol=cfg.rtol * np.abs(y0), dense_output=True)
    if sol.status != 0:
        raise RuntimeError(f"Laguerre ODE failed: {sol.message}")
    return sol, mu2


def gamma_moments(mu1, mu2, ks):
    """Moments of the gamma density with mu_0 = 1 and the given mu_1, mu_2 (reading A)."""
    lam = mu1 ** 2 / (mu2 - mu1 ** 2)
    th = (mu2 - mu1 ** 2) / mu1
    out = []
    for k in ks:
        p = np.ones_like(np.asarray(lam, float))
        for j in range(k):
            p = p * (lam + j)
        out.append(th ** k * p)
    return np.array(out), lam, th


# ---------------------------------------------------------------- searches
def bounded_extreme(f, lo, hi, n_scan=400, sense="max", unique=True, log=False):
    """Extreme of a scalar function on [lo, hi]: scan the whole window, refine the best point.

    With ``unique`` it raises when the scan's differences change sign more than once (more
    than one extreme); without, it refines the global scan extreme. Returns (t, f(t), at_end).
    """
    s = 1.0 if sense == "max" else -1.0
    t = np.geomspace(lo, hi, n_scan) if log else np.linspace(lo, hi, n_scan)
    y = s * np.array([f(x) for x in t])
    d = np.sign(np.diff(y))
    d = d[d != 0]
    changes = int(np.sum(d[1:] != d[:-1]))
    if changes > 1 and unique:
        raise RuntimeError(f"{changes} sign changes of the differences: more than one extreme")
    i = int(np.argmax(y))   # the scan maximum, refined below unless it sits on an end
    if i in (0, n_scan - 1):
        return float(t[i]), float(s * y[i]), True
    res = minimize_scalar(lambda x: -s * f(x), bounds=(t[i - 1], t[i + 1]), method="bounded",
                          options={"xatol": 1e-11 * max(1.0, abs(t[i]))})
    return float(res.x), float(f(res.x)), False


def one_root(f, lo, hi, n_scan=400):
    """The single sign change of ``f`` on [lo, hi] (pymrm.checks.find_roots); raises otherwise."""
    res = find_roots(f, lo, hi, n_scan=n_scan, xtol=1e-13)
    if len(res["roots"]) != 1 or res["failed"]:
        raise RuntimeError(f"expected one root on [{lo}, {hi}], got {res['roots']}")
    return float(res["roots"][0])


# ---------------------------------------------------------------- moment errors of the closed form
class Errors:
    """Relative moment errors of a fixed-weight quadrature (or Laguerre) against the exact ones.

    Exact moments are cached by time inside one run.
    """

    def __init__(self, cfg, r0, w0):
        self.cfg, self.r0, self.w0 = cfg, np.asarray(r0, float), np.asarray(w0, float)
        self._ex = {}

    def ex(self, t):
        if t not in self._ex:
            self._ex[t] = exact_moments([-1, 0, 1, 2, 3, 4, 5], [t], self.cfg)[0]
        return self._ex[t]   # index k + 1

    def q(self, t, k):
        return float(qmom_closed(self.r0, self.w0, [t], [k], self.cfg)[0, 0])

    def e(self, t, k):
        return self.q(t, k) / self.ex(t)[k + 1] - 1.0

    def de(self, t, k):
        """Time derivative of e_k: dmu_k/dt = k k2 mu_(k-2) for both moments (phi = k2/r)."""
        ex = self.ex(t)
        qk, qkm2 = self.q(t, k), self.q(t, k - 2)
        return k * self.cfg.k2 * (qkm2 * ex[k + 1] - qk * ex[k - 1]) / ex[k + 1] ** 2


# ---------------------------------------------------------------- sectional route (pymrm)
def fv_operator(n, rmax, k2):
    """Constant upwind operator of df/dt + d(phi f)/dr = 0 on n uniform cells of [0, rmax].

    Face velocity phi = k2/r_face, zero at r = 0 (no flux there); outflow at rmax.
    """
    x_f = np.linspace(0.0, rmax, n + 1)
    v = np.zeros(n + 1)
    v[1:] = k2 / x_f[1:]
    # left: v = 0 there, closed end (a Dirichlet zero value of f, carried with zero velocity);
    # right: material leaves, first-order outflow (face value = adjacent cell value)
    bc = ({"a": 0.0, "b": 1.0, "d": 0.0}, {"outflow": True})
    conv, conv_bc = construct_convflux_upwind((n, 1), x_f, bc=bc, v=v[:, None])
    div = construct_div((n, 1), x_f, nu=0)   # nu = 0: the radius is a Cartesian coordinate
    return -(div @ conv), x_f


def fv_run(n, rmax, cfg, ts, t_fine=17.0, n_fine=61):
    """Sectional solution: exact cell averages of f0, exact in time (expm_multiply).

    Returns the moments 0..5 at ``ts`` by the midpoint sum, and a function evaluating them
    at any time in [t_fine, ts[-1]] from the nearest preceding point of a fine output grid.
    """
    A, x_f = fv_operator(n, rmax, cfg.k2 * cfg.fv_k2_factor)
    h = x_f[1] - x_f[0]
    rc = 0.5 * (x_f[1:] + x_f[:-1])
    u0 = (gammainc(3.0, cfg.b * x_f[1:]) - gammainc(3.0, cfg.b * x_f[:-1])) / h
    U = expm_multiply(A, u0, start=ts[0], stop=ts[-1], num=len(ts), endpoint=True)
    tf = np.linspace(t_fine, ts[-1], n_fine)
    i0 = int(np.searchsorted(ts, t_fine))
    Uf = expm_multiply(A, U[i0], start=0.0, stop=ts[-1] - ts[i0], num=n_fine, endpoint=True) \
        if ts[i0] == t_fine else None
    if Uf is None:
        raise ValueError("t_fine must be one of the output times")
    pw = h * rc[None, :] ** np.arange(6)[:, None]

    def at(t):
        i = min(max(int(np.searchsorted(tf, t, side="right") - 1), 0), n_fine - 1)
        u = Uf[i] if t == tf[i] else expm_multiply(A * (t - tf[i]), Uf[i])
        return pw @ u

    return U @ pw.T, at


# ---------------------------------------------------------------- Marchisio and Fox Section 4.1
def mf_char(r_exp, xi0, t):
    """Characteristics of G = xi^r (MF Eq. 23), r = 1, 0, -1."""
    if r_exp == 1:
        return xi0 * np.exp(t)
    if r_exp == 0:
        return xi0 + t
    if r_exp == -1:
        return np.sqrt(xi0 ** 2 + 2.0 * t)
    raise ValueError("MF Section 4.1 uses r = 1, 0, -1")


@lru_cache(maxsize=None)
def mf_nodes(N, cfg=C0):
    """PD nodes of the uniform start on [0, 1] (m_k = 1/(k + 1), MF Eq. 24)."""
    m = 1.0 / (np.arange(2 * N) + 1.0)
    q = pd(m, N, cfg.a5, cfg.pd_scale, cfg.a10_square)
    return q["r"], q["w"]


def mf_d32_q(r_exp, t, N, cfg=C0):
    x, w = mf_nodes(N, cfg)
    X = mf_char(r_exp, x, t)
    return float(np.sum(w * X ** 3) / np.sum(w * X ** 2))


_LEG200 = np.polynomial.legendre.leggauss(200)   # smooth integrands on [0, 1]


def mf_d32_exact(r_exp, t):
    s, ws = 0.5 * (_LEG200[0] + 1.0), 0.5 * _LEG200[1]
    X = mf_char(r_exp, s, t)
    return float(np.sum(ws * X ** 3) / np.sum(ws * X ** 2))


# ---------------------------------------------------------------- studies
def _times(cfg):
    return np.linspace(0.0, cfg.t_end, cfg.n_out)


def _half_unit(txt):
    """Half a unit of the last printed digit of ``txt``."""
    return 5.0 * 10.0 ** (-len(txt.split(".")[1]) - 1)


def _table1_inputs(cfg, mom_printed, exact):
    """Moments fed to the Table 1 reading B: printed, or the defect variants of the break rows."""
    if cfg.c3_digits:
        mom_in = np.array([float(f"{v:.{cfg.c3_digits}g}") for v in exact])
    else:
        mom_in = np.array(mom_printed, dtype=float)
    for k in cfg.c3_exact:   # printed moments replaced by their exact values (defect)
        mom_in[k] = exact[k]
    return mom_in


def _score_reading(m, cfg, printed, a5=None, scale=False, p10=1.0):
    """PD as McGraw prints it (no mean scaling unless ``scale``) on the moments ``m``, scored against Table 1.

    Returns (hits, margins, entries); when PD gives no nodes only a_n and b_n are scored.
    """
    res = pd(m, 3, a5 or cfg.a5, scale, cfg.a10_square, p10)
    if res["r"] is not None:
        got = table1_entries(res)
        hits, marg = table1_score(got, printed)
        return hits, marg, got
    got = {f"a{i + 1}": v for i, v in enumerate(res["a"])}
    got.update({f"b{i + 1}": v for i, v in enumerate(res["b"])})
    hits = sum(abs(got[k] - float(printed[k])) <= _half_unit(printed[k]) for k in got)
    return int(hits), {k: -np.inf for k in TABLE1_KEYS}, got


def _table1_conditioning(cfg, got, mom_in, exact, rg, wg):
    """Largest rounding of the input moments and largest shift of the output (R8, C3)."""
    rounding = float(np.max(np.abs(mom_in[1:] / exact[1:] - 1.0)))
    if "r1" not in got:
        return rounding, np.nan
    rB = np.array([got["r3"], got["r2"], got["r1"]])
    wB = np.array([got["w3"], got["w2"], got["w1"]])
    if cfg.c3_shift_on == "moments":   # round trip: moments of the PD nodes (defect)
        mom = np.array([np.sum(wB * rB ** k) for k in range(1, 6)])
        return rounding, float(np.max(np.abs(mom / exact[1:] - 1.0)))
    return rounding, float(np.max(np.abs(np.concatenate([rB / rg, wB / wg]) - 1.0)))


def _mf_nodes_check(cfg, data, B, CV):
    """Marchisio and Fox p. 54: PD nodes of the uniform start against the printed ones."""
    xs, ws = mf_nodes(cfg.mf_nodes_N, cfg)
    CV["mf_uniform_xi1"], CV["mf_uniform_xi3"], CV["mf_uniform_w1"] = xs[0], xs[-1], ws[0]
    B["mf_nodes"] = xs
    B["mf_node_hits"] = int(sum(any(abs(x - float(p)) <= 5e-5 for x in xs)
                                for p in data["mf_nodes_printed"]))
    exact_nodes = 0.5 + np.array([-1, 0, 1]) * math.sqrt(15) / 10
    B["mf_node_gap"] = float(np.max(np.abs(xs - exact_nodes))) if len(xs) == 3 else np.nan


def study_tables(cfg, data, B, CV):
    """R1, R8 (part): Table 1 from three readings of its inputs, A5 as printed, MF p. 54 nodes."""
    printed, mom_printed = data["table1_printed"], data["table1_moments"]
    exact = f0_moments(5, cfg.b)
    CV.update({f"km_mu{k}_t0": exact[k] for k in range(1, 6)})
    mom_in = _table1_inputs(cfg, mom_printed, exact)
    hitsB, margB, gotB = _score_reading(mom_in, cfg, printed)
    hitsA = _score_reading(mom_printed if cfg.c2_exact_input == "printed" else exact, cfg, printed)[0]
    inC = mom_printed if cfg.c2_f32_input == "printed" else exact
    hitsC = _score_reading(np.asarray(inC, dtype=np.float32).astype(float), cfg, printed)[0]
    B.update(t1_hits=hitsB, t1_hits_exact=hitsA, t1_hits_f32=hitsC, t1_gotB=gotB,
             t1_w1_margin=margB["w1"],
             t1_min_margin_rel=min(margB[k] / _half_unit(printed[k]) for k in TABLE1_KEYS))
    CV.update(t1_hits_printed_moments=hitsB, t1_hits_exact_moments=hitsA,
              t1_hits_float32_moments=hitsC, t1_B_w1_margin=margB["w1"],
              t1_B_min_margin_rel=B["t1_min_margin_rel"])
    CV.update({f"t1_B_{k}": gotB[k] for k in TABLE1_KEYS if k in gotB})
    rg, wg = gauss_f0(3, cfg.b)
    for i in range(3):
        CV[f"gauss3_r{i + 1}"], CV[f"gauss3_w{i + 1}"] = rg[i], wg[i]
    CV["t1_r3_printed_rel_shift"] = float(printed["r3"]) / rg[0] - 1.0
    CV["t1_w1_printed_rel_shift"] = float(printed["w1"]) / wg[2] - 1.0
    rounding, shift = _table1_conditioning(cfg, gotB, mom_in, exact, rg, wg)
    CV["t1_moment_rounding_max_rel"], CV["t1_output_shift_max_rel"] = rounding, shift
    B.update(t1_rounding=rounding, t1_shift=shift, t1_ratio=shift / rounding)
    rp = np.array([float(printed[k]) for k in ("r3", "r2", "r1")])
    wp = np.array([float(printed[k]) for k in ("w3", "w2", "w1")])
    for k in (1, 3, 5):
        CV[f"t1_start_e{k}_t0"] = np.sum(wp * rp ** k) / exact[k] - 1.0
    B["t1_start_e"] = {k: CV[f"t1_start_e{k}_t0"] for k in (1, 3, 5)}
    B["table_nodes"] = (rp, wp)
    a5r = cfg.a5_reading   # reading A7: Eq. A5 as printed
    hitsP, _, gotP = _score_reading(mom_printed, cfg, printed, a5=a5r)
    B.update(t1_hits_a5_printed=hitsP, t1_a2_a5_printed=gotP["a2"], t1_b2_a5_printed=gotP["b2"])
    B["t1_hits_a5_printed_scaled"] = _score_reading(mom_printed, cfg, printed, a5=a5r, scale=True)[0]
    B["t1_hits_a5_corrected_scaled"] = _score_reading(mom_printed, cfg, printed, a5="corrected",
                                                      scale=True)[0]
    # P(1,0) is undefined in A1-A3 and enters alpha(2) only: score every choice on a wide grid
    choices = [s * 10.0 ** k for s in (1.0, -1.0) for k in range(-8, 9)]
    B["t1_a5_p10_best"] = max(_score_reading(mom_printed, cfg, printed, a5=a5r, p10=p)[0]
                              for p in choices)
    _mf_nodes_check(cfg, data, B, CV)


def study_even(cfg, B, CV):
    """R2: mu0, mu2, mu4 of 3-node QMOM exact (ODE route) for phi = k2/r; Eqs. 13a and 14."""
    ts = _times(cfg)
    law = cfg.even_law
    m0 = exact_moments(range(6), [0.0], cfg, law)[0]
    mq = qmom_ode(m0, 3, ts, cfg, law)
    ex = exact_moments(range(6), ts, cfg, law)
    e = mq / ex - 1.0
    B["even_max"] = float(np.max(np.abs(e[:, [2, 4]])))
    B["mu0_max"] = float(np.max(np.abs(e[:, 0])))
    B["even_mu2_t20"], B["even_mu4_t20"] = mq[-1, 2], mq[-1, 4]
    if law == ("diff",):
        m = f0_moments(5, cfg.b)
        T = cfg.t_end
        CV["id_mu2_t20_eq13a"] = m[2] + 2 * cfg.k2 * T
        CV["id_mu4_t20_eq14"] = 4 * cfg.k2 ** 2 * T ** 2 + 4 * cfg.k2 * m[2] * T + m[4]
        CV["b3_rmin_t20"] = math.sqrt(2 * cfg.k2 * T)
        CV["b3_f_r6_t20"] = exact_density(np.array([6.0]), T, cfg)[0]
        rpk, fpk, _ = bounded_extreme(lambda r: exact_density(np.array([r]), T, cfg)[0],
                                      CV["b3_rmin_t20"] + 1e-9, 12.0)
        CV["b3_peak_r_t20"], CV["b3_peak_f_t20"] = rpk, fpk
        s = CV["b3_rmin_t20"]
        mass = 0.0
        for lo, hi in ((s, s + 1.0), (s + 1.0, 20.0), (20.0, 120.0)):
            mass += quad_vec(lambda r: exact_density(np.array([r]), T, cfg)[0], lo, hi,
                             epsabs=0.0, epsrel=1e-13)[0]
        CV["b3_mass_t20"] = mass
        B["b3"] = dict(rmin=s, peak_r=rpk, peak_f=fpk, mass=mass)
        exT = exact_moments(range(6), [T], cfg)[0]
        for k in range(6):
            CV[f"ex_mu{k}_t20"] = exT[k]
        for tt, lab in ((18.5, "t18p5"), (5.0, "t5")):
            v = exact_moments([1, 3, 5], [tt], cfg)[0]
            CV[f"ex_mu1_{lab}"], CV[f"ex_mu3_{lab}"], CV[f"ex_mu5_{lab}"] = v
        B["ex_t20"] = exT


def study_linear(cfg, B, CV):
    """R2: the CHOSEN linear law c0 + c1 r makes QMOM the exact (MOM) closure."""
    law = ("lin", 0.1, 0.05, cfg.lin_c2)
    T = cfg.t_end
    m0 = exact_moments(range(6), [0.0], cfg, law)[0]
    mq = qmom_ode(m0, 3, np.array([0.0, T / 2, T]), cfg, law)[-1]
    ex = exact_moments(range(6), [T], cfg, law)[0]
    B["lin_max"] = float(np.max(np.abs(mq[1:] / ex[1:] - 1.0)))
    B["lin_e"] = mq / ex - 1.0
    if cfg.lin_c2 == 0.0:
        CV["lin_mu1_t20"], CV["lin_mu3_t20"], CV["lin_mu5_t20"] = ex[1], ex[3], ex[5]


def _start(cfg, B, which):
    if which == "table":
        return B["table_nodes"]
    return gauss_f0(cfg.N, cfg.b)


def _compare_reading_b(cfg, E, solB, B):
    """R4: QMOM against the Laguerre closure with mu3 and mu5 integrated from dmu_k/dt = k k2 mu_(k-2) (reading B)."""
    T = cfg.t_end

    def eB(t, k):   # solB holds mu1, mu3, mu5
        return float(solB.sol(t)[(k - 1) // 2]) / E.ex(t)[k + 1] - 1.0

    for k in (3, 5):
        B[f"cmpB_e{k}_min_ratio_t"], B[f"cmpB_e{k}_min_ratio"], _ = bounded_extreme(
            lambda t: abs(eB(t, k)) / abs(E.e(t, k)), 0.05, T, sense="min", unique=False)
        cr = find_roots(lambda t: abs(eB(t, k)) - abs(E.e(t, k)), 0.05, T, n_scan=400,
                        xtol=1e-13)["roots"]
        B[f"cmpB_e{k}_n_cross"] = len(cr)
        B[f"cmpB_e{k}_cross_t"] = float(cr[0]) if cr else None
        B[f"cmpB_e{k}_ratio_t20"] = abs(eB(T, k)) / abs(E.e(T, k))
    B["lag_B_obj"] = eB


def study_qmom(cfg, B, CV):
    """R3, R4: QMOM (exact start) against the exact moments; Laguerre closure; comparison."""
    T = cfg.t_end
    r0, w0 = gauss_f0(cfg.N, cfg.b)
    E = Errors(cfg, r0, w0)
    roots = find_roots(lambda t: E.de(t, 1), 0.02, T, n_scan=400, xtol=1e-13)["roots"]
    B["q_e1_nextreme"] = len(roots)   # interior extremes of e1; the page asserts one at N = 3
    tmin = max((abs(E.e(t, 1)), float(t)) for t in list(roots) + [T])[1]
    emin = E.e(tmin, 1)
    B.update(q_e1_min=emin, q_e1_tmin=tmin)
    # sign changes of e1 on (0, T]: scan of 400 points, each refined
    sc = find_roots(lambda t: E.e(t, 1), 0.05, T, n_scan=400, xtol=1e-13)
    B["q_e1_nzero"] = len(sc["roots"])
    B["q_e1_zero_t"] = float(sc["roots"][0]) if sc["roots"] else np.nan
    B["q_e1_t20"], B["q_e1_t5"] = E.e(T, 1), E.e(5.0, 1)
    r3 = find_roots(lambda t: E.de(t, 3), 0.5, T, n_scan=400, xtol=1e-13)["roots"]
    t3 = max((abs(E.e(t, 3)), float(t)) for t in list(r3) + [T])[1]
    t5, v5, _ = bounded_extreme(lambda t: abs(E.e(t, 5)), 0.05, T)
    B.update(q_e5_absmax=v5, q_e5_tabsmax=t5)
    B.update(q_e3_min=E.e(t3, 3), q_e3_tmin=t3, q_e3_t20=E.e(T, 3), q_e5_t20=E.e(T, 5))
    if cfg.N == 3:
        CV.update(q3_e1_min=emin, q3_e1_tmin=tmin, q3_e1_zero_t=B["q_e1_zero_t"],
                  q3_e1_t20=B["q_e1_t20"], q3_e3_min=B["q_e3_min"], q3_e3_tmin=t3,
                  q3_e3_t20=B["q_e3_t20"], q3_e5_t20=B["q_e5_t20"], q3_e1_t5=B["q_e1_t5"])
        R20 = characteristic(("diff",), r0, T, cfg.k2)
        for i in range(3):
            CV[f"dq_r{i + 1}_t20"] = R20[i]
        B["nodes_t20"] = R20
        if "table_nodes" in B:
            rp, wp = B["table_nodes"]
            Et = Errors(cfg, rp, wp)
            Et._ex = E._ex
            CV["q3tab_e5_t0"], CV["q3tab_e5_t20"] = Et.e(0.0, 5), Et.e(T, 5)
            tt = one_root(lambda t: Et.de(t, 1), 0.05, T)
            CV["q3tab_e1_min"] = Et.e(tt, 1)
            CV["q3tab_e1_zero_t"] = one_root(lambda t: Et.e(t, 1), 15.0, T)
            B.update(tab_e1_min=CV["q3tab_e1_min"], tab_e1_tmin=tt,
                     tab_e1_zero_t=CV["q3tab_e1_zero_t"])
    # Laguerre closure, reading A (gamma moments) and B (moment ODEs)
    sol, mu2 = laguerre(cfg)
    solB, _ = laguerre(cfg, with_b=True)

    def lag(t):
        m1 = float(sol.sol(t)[0])
        g, lam, th = gamma_moments(m1, mu2(t), (1, 3, 4, 5))
        return m1, g, lam, th

    def eL(t, k):
        m1, g, _, _ = lag(t)
        return dict(zip((1, 3, 4, 5), g))[k] / E.ex(t)[k + 1] - 1.0

    def deL1(t):   # derivative of e1 of the Laguerre closure, from Eq. 10 and dmu1/dt = k2 mu_-1
        m1 = float(sol.sol(t)[0])
        ex = E.ex(t)
        m2 = f0_moments(2, cfg.b)[2] if cfg.lag_frozen_mu2 else mu2(t)
        dm1 = cfg.k2 * m1 / (2 * m1 ** 2 - m2)
        return (dm1 * ex[2] - m1 * cfg.k2 * ex[0]) / ex[2] ** 2

    m1T, gT, lamT, thT = lag(T)
    exT = E.ex(T)
    B.update(lag_mu1_t20=m1T, lag_shape_t20=lamT, lag_theta_t20=thT)
    for k in (1, 3, 4, 5):
        B[f"lag_e{k}_t20"] = eL(T, k)
    yB = solB.sol(T)
    B["lag_B_e3_t20"], B["lag_B_e5_t20"] = yB[1] / exT[4] - 1.0, yB[2] / exT[6] - 1.0
    B["lag_peak_r"] = (lamT - 1) * thT
    B["lag_peak_f"] = (B["lag_peak_r"] ** (lamT - 1) * math.exp(-(lamT - 1))
                       / (math.gamma(lamT) * thT ** lamT))
    t5, m5, _ = bounded_extreme(lambda t: lag(t)[1][3], 0.05, T, sense="min")
    B.update(lag_mu5_min=m5, lag_mu5_tmin=t5)
    tl = one_root(deL1, 0.5, T)
    B.update(lag_e1_absmax=abs(eL(tl, 1)), lag_e1_tmax=tl)
    cr = find_roots(lambda t: abs(E.e(t, 1)) - abs(eL(t, 1)), 0.05, T, n_scan=400, xtol=1e-13)
    r10 = find_roots(lambda t: abs(eL(t, 1)) - 10.0 * abs(E.e(t, 1)), 0.05, T, n_scan=400,
                     xtol=1e-13)["roots"]   # |e1 Laguerre| = 10 |e1 QMOM|
    B["cmp_e1_ratio10_t"] = float(r10[0]) if len(r10) == 1 else np.nan
    B["cmp_n_cross"] = len(cr["roots"])
    tc = float(cr["roots"][0]) if cr["roots"] else np.nan
    B.update(cmp_cross_t=tc, cmp_ratio_at_qmin=abs(eL(tmin, 1)) / abs(emin),
             cmp_ratio_maxima=B["lag_e1_absmax"] / abs(emin))
    for k in (3, 5):
        tr, rr, at_end = bounded_extreme(lambda t: abs(eL(t, k)) / abs(E.e(t, k)), 0.05, T,
                                         sense="min")
        B[f"cmp_e{k}_min_ratio"], B[f"cmp_e{k}_min_ratio_t"] = rr, tr
        B[f"cmp_e{k}_at_end"] = at_end
    _compare_reading_b(cfg, E, solB, B)
    B["lag_obj"], B["E_obj"] = (lag, eL), E
    if cfg.N == 3 and not cfg.lag_frozen_mu2:
        CV.update(lag_gamma_peak_r_t20=B["lag_peak_r"], lag_gamma_peak_f_t20=B["lag_peak_f"],
                  lag_mu1_t20=m1T, lag_shape_t20=lamT, lag_A_e1_t20=B["lag_e1_t20"],
                  lag_A_e3_t20=B["lag_e3_t20"], lag_A_e4_t20=B["lag_e4_t20"],
                  lag_A_e5_t20=B["lag_e5_t20"], lag_B_e3_t20=B["lag_B_e3_t20"],
                  lag_B_e5_t20=B["lag_B_e5_t20"], lag_A_mu5_min=m5, lag_A_mu5_tmin=t5,
                  cmp_e1_cross_t=tc, cmp_e1_ratio_at_qmom_tmin=B["cmp_ratio_at_qmin"],
                  cmp_lag_e1_absmax=B["lag_e1_absmax"], cmp_lag_e1_tmax=tl,
                  cmp_e1_ratio_of_maxima=B["cmp_ratio_maxima"],
                  cmp_e3_min_ratio=B["cmp_e3_min_ratio"], cmp_e3_min_ratio_t=B["cmp_e3_min_ratio_t"],
                  cmp_e5_min_ratio=B["cmp_e5_min_ratio"], cmp_e5_min_ratio_t=B["cmp_e5_min_ratio_t"])


def study_figures(cfg, data, B):
    """Reading scores on digitised points: A2 (Fig. 3 mu5), A3 (Fig. 2), A4 (MF Fig. 1)."""
    f3 = data["fig3"]
    f3 = f3[f3["moment"] == "mu5"]
    ts = f3["t_s"].to_numpy(float)
    read = f3["percent_error"].to_numpy(float)
    ex = exact_moments([5], ts, cfg)[:, 0]
    rms = {}
    for lab, which in (("tab", cfg.tab_start), ("exact", cfg.exact_start)):
        r0, w0 = B["table_nodes"] if which == "table" else gauss_f0(3, cfg.b)
        e = 100.0 * (qmom_closed(r0, w0, ts, [5], cfg)[:, 0] / ex - 1.0)
        px = (e - read) * PANEL_PX["fig3_mu5"]
        rms[lab] = float(np.sqrt(np.mean(px ** 2)))
    B.update(fig3_rms_tab=rms["tab"], fig3_rms_exact=rms["exact"], fig3_n=len(ts))
    f2 = data["fig2"]
    sol, mu2 = laguerre(cfg)
    solB, _ = laguerre(cfg, with_b=True)
    devs = {"a": [], "b": []}
    for _, row in f2.iterrows():
        t, k = float(row["t_s"]), int(row["moment"][2])
        m1 = float(sol.sol(t)[0])
        g = dict(zip((3, 4, 5), gamma_moments(m1, mu2(t), (3, 4, 5))[0]))
        yb = solB.sol(t)
        ode = {3: yb[1], 4: 4 * cfg.k2 ** 2 * t ** 2 + 4 * cfg.k2 * f0_moments(2, cfg.b)[2] * t
               + f0_moments(4, cfg.b)[4], 5: yb[2]}
        for lab, how in (("a", cfg.lag_reading_a), ("b", cfg.lag_reading_b)):
            val = g[k] if how == "gamma" else ode[k]
            devs[lab].append(abs(val - float(row["value_um_k"])) * PANEL_PX[f"fig2_mu{k}"])
    for lab in ("a", "b"):
        d = np.array(devs[lab])
        B[f"fig2_{lab}_hits"] = int(np.sum(d <= 3.0))
        B[f"fig2_{lab}_maxpx"], B[f"fig2_{lab}_minpx"] = float(d.max()), float(d.min())
        B[f"fig2_{lab}_margin"] = float(np.min(np.abs(d - 3.0)))
    B["fig2_n"] = len(f2)
    mf = data["mf_fig1"]
    devs = {"a": [], "b": []}
    for _, row in mf.iterrows():
        d32 = mf_d32_q(int(row["r_exponent"]), float(row["t"]), 2, cfg)
        for lab, how in (("a", cfg.mf_reading_a), ("b", cfg.mf_reading_b)):
            val = d32 if how == "d32" else d32 / 0.75   # d32(0) = m3/m2 of the uniform start
            devs[lab].append(abs(val - float(row["d32_plotted"])) * PANEL_PX["mf_fig1"])
    for lab in ("a", "b"):
        d = np.array(devs[lab])
        B[f"mf1_{lab}_hits"] = int(np.sum(d <= 1.5))
        B[f"mf1_{lab}_maxpx"], B[f"mf1_{lab}_minpx"] = float(d.max()), float(d.min())
        B[f"mf1_{lab}_margin"] = float(np.min(np.abs(d - 1.5)))
    B["mf1_n"] = len(mf)


def study_dqmom(cfg, B):
    """R5: QMOM moment ODE (PD at every call), DQMOM and the closed form, N = 3, exact start."""
    ts = _times(cfg)
    r0, w0 = gauss_f0(3, cfg.b)
    m0 = qmom_closed(r0, w0, [0.0], range(6), cfg)[0]
    mq = qmom_ode(m0, 3, ts, cfg)
    md, wd = dqmom_ode(r0, w0, ts, cfg)
    mc = qmom_closed(r0, w0, ts, range(6), cfg)
    B["dq_gap"] = float(np.max(np.abs(md[:, 1:] / mq[:, 1:] - 1.0)))
    B["dq_w_drift"] = float(np.max(np.abs(wd - w0[None, :])))
    B["cf_gap"] = float(max(np.max(np.abs(mq / mc - 1.0)), np.max(np.abs(md / mc - 1.0))))
    B["cf_gap_qmom"] = float(np.max(np.abs(mq / mc - 1.0)))
    B["dq_gap_t20"] = md[-1] / mq[-1] - 1.0
    # tolerance companion: the same three routes at rtol 1e-10 (100 times looser)
    c2 = replace(cfg, rtol=1e-10)
    mq2 = qmom_ode(m0, 3, ts, c2)
    md2, _ = dqmom_ode(r0, w0, ts, c2)
    B["cf_gap_loose"] = float(max(np.max(np.abs(mq2 / mc - 1.0)), np.max(np.abs(md2 / mc - 1.0))))


def study_ref(cfg, B):
    """Reference check: Gauss-Legendre exact moments against adaptive quadrature."""
    ts = np.array([0.0, 0.02, 0.05, 0.5, 1.9, 5.0, 19.5, 20.0])
    ks = [-1, 0, 1, 2, 3, 4, 5]
    a = exact_moments(ks, ts, cfg, n_gl=cfg.gl_n)
    b = exact_moments_quad(ks, ts, cfg)
    B["ref_gap"] = float(np.max(np.abs(a / b - 1.0)))


def study_mf(cfg, B, CV):
    """R6: MF Section 4.1, d32 of N-node QMOM against the exact d32 for G = xi^r."""
    na, nb = cfg.mf_cmp

    def ext(fun, lo, hi):   # |d32 error| vanishes where the error changes sign: global maximum
        return bounded_extreme(fun, max(lo, 1e-5), hi, n_scan=300, unique=False, log=True)

    for N in (2, 3):
        t, v, _ = ext(lambda t: abs(mf_d32_q(-1, t, N, cfg) / mf_d32_exact(-1, t) - 1.0), 1e-4, 4.0)
        B[f"mf_N{N}_err"], B[f"mf_N{N}_tmax"] = v, t
    t, v, end = ext(lambda t: abs(mf_d32_q(-1, t, na, cfg) / mf_d32_q(-1, t, nb, cfg) - 1.0), 0.0, 4.0)
    ta, va, _ = ext(lambda t: abs(mf_d32_q(-1, t, na, cfg) - mf_d32_q(-1, t, nb, cfg)), 0.0, 4.0)
    B.update(mf_cmp_rel=v, mf_cmp_t=t, mf_cmp_abs=va, mf_cmp_abs_t=ta)
    B["mf_lin_gap"] = max(abs(mf_d32_q(r, t, 2, cfg) / mf_d32_exact(r, t) - 1.0)
                          for r in (1, 0) for t in np.linspace(0.0, 4.0, 41))
    if cfg.mf_cmp == (2, 3):
        CV.update(mf41_N2_d32_err_absmax=B["mf_N2_err"], mf41_N2_d32_err_tmax=B["mf_N2_tmax"],
                  mf41_N3_d32_err_absmax=B["mf_N3_err"], mf41_N3_d32_err_tmax=B["mf_N3_tmax"],
                  mf41_N2_vs_N3_absmax=v, mf41_N2_vs_N3_tmax=t,
                  mf41_d32_exact_t4=mf_d32_exact(-1, 4.0), mf41_d32_N2_t4=mf_d32_q(-1, 4.0, 2, cfg),
                  mf41_r1_d32_t3=mf_d32_q(1, 3.0, 2, cfg), mf41_r0_d32_t4=mf_d32_exact(0, 4.0))


def ladder_errors(N, cfg):
    """N-node QMOM from the PD nodes of the exact start: extreme of |e1| on (0, t_end]."""
    m = f0_moments(2 * N - 1, cfg.b)
    q = pd(m, N, cfg.a5, cfg.pd_scale, cfg.a10_square)
    if not q["ok"]:
        raise FloatingPointError(f"PD failed at N = {N}")
    E = Errors(cfg, q["r"], q["w"])
    T = cfg.t_end
    roots = find_roots(lambda t: E.de(t, 1), 0.02, T, n_scan=400, xtol=1e-13)["roots"]
    cands = [(abs(E.e(t, 1)), float(t)) for t in roots] + [(abs(E.e(T, 1)), T)]
    v, t = max(cands)
    return v, t, len(roots), E


def study_ladder(cfg, B, CV):
    """R7: the N ladder; orders against the exact reference and self-convergence orders."""
    T = cfg.t_end
    vals, tmaxs, nroots = {}, {}, {}
    for N in cfg.ladder:
        v, t, nr, E = ladder_errors(N, cfg)
        vals[N], tmaxs[N], nroots[N] = v, t, nr
        if N in (2, 3, 4):
            B[f"lad_N{N}_e3_t20"], B[f"lad_N{N}_e5_t20"] = E.e(T, 3), E.e(T, 5)
    B.update(lad_vals=vals, lad_tmax=tmaxs, lad_nroots=nroots)
    Ns = list(cfg.ladder)
    orders = {N: math.log(vals[N - 1] / vals[N]) / math.log(N / (N - 1)) for N in Ns[1:]}
    B["lad_orders"] = orders
    B["lad_n_decreasing"] = int(sum(vals[N] < vals[N - 1] for N in Ns[1:]))
    B["lad_order_78"] = orders[Ns[-1]]
    B["lad_ln_ratio"] = {N: math.log(vals[N - 1] / vals[N]) for N in Ns[1:]}   # constant if geometric
    B["lad_ln_falling"] = int(sum(B["lad_ln_ratio"][N] < B["lad_ln_ratio"][N - 1] for N in Ns[2:]))
    so = observed_orders(lambda n: vals[n], (2, 4, 8))
    B["lad_self_order"] = float(so["orders"][-1])
    B["lad_exact_order_248"] = math.log(vals[4] / vals[8]) / math.log(2.0)
    if cfg.ladder == C0.ladder and cfg.a10_square:
        for N in Ns:
            CV[f"lad_N{N}_e1_absmax"], CV[f"lad_N{N}_e1_tmax"] = vals[N], tmaxs[N]
            if N > 1:
                CV[f"lad_order_N{N - 1}_N{N}"] = orders[N]
        for N in (2, 3, 4):
            CV[f"lad_N{N}_e3_t20"], CV[f"lad_N{N}_e5_t20"] = B[f"lad_N{N}_e3_t20"], B[f"lad_N{N}_e5_t20"]


def study_pd(cfg, B):
    """R8: node error of double-precision PD against roots_genlaguerre, N = 1..pd_N_max."""
    errs, first_fail, p1min, zero_j, p_before = {}, None, {}, None, None
    prod_log10 = None
    for N in range(1, cfg.pd_N_max + 1):
        q = pd(f0_moments(2 * N - 1, cfg.b), N, cfg.a5, cfg.pd_scale, cfg.a10_square,
               scale_by=cfg.pd_scale_by)
        p1min[N] = float(np.min(q["p1"]))
        if not q["ok"]:
            if first_fail is None:
                first_fail = N
                zeros = np.flatnonzero(q["p1"] == 0.0)
                if len(zeros):   # P(1,j) = 0 at the first j (1-based j = index + 1)
                    zero_j = int(zeros[0]) + 1
                    p_before = float(q["p1"][zeros[0] - 1])
                    # the two products whose difference gives P(1,j): P(1,j-1) P(2,j-2) and P(1,j-2) P(2,j-1)
                    Pm = q["P"]
                    prod_log10 = tuple(float(math.log10(abs(Pm[a, j1]) ) + math.log10(abs(Pm[b, j2])))
                                       for (a, j1, b, j2) in ((1, zero_j - 1, 2, zero_j - 2),
                                                              (1, zero_j - 2, 2, zero_j - 1)))
            errs[N] = np.nan
            continue
        rg, _ = gauss_f0(N, cfg.b)
        errs[N] = float(np.max(np.abs(np.sort(q["r"]) / rg - 1.0)))
        if not errs[N] < 1e-2 and first_fail is None:
            first_fail = N
    B.update(pd_errs=errs, pd_first_fail=first_fail, pd_err_N3=errs[3], pd_p1min=p1min,
             pd_zero_j=zero_j, pd_p_before_zero=p_before, pd_prod_log10=prod_log10)


def study_fv(cfg, B, cache):
    """R9: sectional route on pymrm operators: mu0, order, cells to match N-node QMOM."""
    ts = _times(cfg)
    key = (cfg.fv_rmax, cfg.fv_ns, cfg.k2, cfg.b, cfg.fv_k2_factor)
    if key not in cache:
        ex = exact_moments([1, 3, 5], ts, cfg)
        res = {}
        for n in cfg.fv_ns:
            t0 = time.time()
            mom, at = fv_run(n, cfg.fv_rmax, cfg, ts)
            e = {k: mom[:, k] / ex[:, i] - 1.0 for i, k in enumerate((1, 3, 5))}
            mu0 = float(np.max(np.abs(mom[:, 0] - 1.0)))
            exf = lambda t: exact_moments([1], [t], cfg)[0, 0]   # noqa: E731
            t1, v1, _ = bounded_extreme(lambda t: abs(at(t)[1] / exf(t) - 1.0), 17.0, cfg.t_end,
                                        n_scan=61)
            i3 = int(np.argmax(np.abs(e[3])))   # sampled; the scan below decides its location
            res[n] = dict(e1max=v1, e1tmax=t1, e3max=float(np.max(np.abs(e[3]))),
                          e3tmax=float(ts[i3]), e5max=float(np.max(np.abs(e[5]))),
                          e3_monotone=bool(np.all(np.diff(np.abs(e[3])) > 0)),
                          mu0=mu0, e1_t20=e[1][-1], secs=time.time() - t0)
        cache[key] = res
    res = cache[key]
    ns = list(cfg.fv_ns)
    B["fv"] = res
    B["fv_mu0_max"] = max(r["mu0"] for r in res.values())
    B["fv_order"] = math.log(res[ns[-2]]["e1max"] / res[ns[-1]]["e1max"]) / math.log(ns[-1] / ns[-2])
    levels = cfg.fv_self_levels or tuple(ns[-3:])
    if len(ns) >= 3:
        so = observed_orders(lambda n: res[n]["e1max"], levels)
        B["fv_self_order"] = float(so["orders"][-1])
    B["fv_e5_extrap_cells"] = ns[-1] * res[ns[-1]]["e5max"] / B.get("q_e5_absmax", np.nan) \
        if "q_e5_absmax" in B else np.nan


def run(cfg=C0, only=None, data=None, cache=None, times=None):
    """Run the studies named in ``only`` (all when None).

    Returns ``(B, CV)``: every result the page uses, and the page's value for each check row.
    """
    B, CV = {}, {}
    cache = {} if cache is None else cache
    times = {} if times is None else times
    todo = only or ("tables", "ref", "even", "lin", "qmom", "fig", "dq", "mf", "lad", "pd", "fv")

    def timed(name, fn, *a):
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            fn(*a)
        times[name] = times.get(name, 0.0) + time.time() - t0

    if any(s in todo for s in ("tables", "qmom", "fig")):
        timed("tables", study_tables, cfg, data, B, CV)
    if "ref" in todo:
        timed("reference", study_ref, cfg, B)
    if "even" in todo:
        timed("identities", study_even, cfg, B, CV)
    if "lin" in todo:
        timed("identities", study_linear, cfg, B, CV)
    if "qmom" in todo:
        timed("QMOM and Laguerre", study_qmom, cfg, B, CV)
    if "fig" in todo:
        timed("figure readings", study_figures, cfg, data, B)
    if "dq" in todo:
        timed("DQMOM", study_dqmom, cfg, B)
    if "mf" in todo:
        timed("MF 4.1", study_mf, cfg, B, CV)
    if "lad" in todo:
        timed("N ladder", study_ladder, cfg, B, CV)
    if "pd" in todo:
        timed("PD conditioning", study_pd, cfg, B)
    if "fv" in todo:
        timed("sectional", study_fv, cfg, B, cache)
    return B, CV

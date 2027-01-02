"""Closed forms, closures and second routes for page J2.1 (Hulburt and Katz, 1964).

Everything here is NumPy and SciPy except the root finder: pymrm enters in ``model.py`` (the finite-volume
balance), in ``limit_l3`` and ``tau_cross`` (``find_roots``) and in the page (``observed_orders``). The equations are the
paper's; symbols follow it (``mu_n`` moments, ``lam`` and ``a`` of the Gamma form of
Eqs A.1 to A.9). The page works in the dimensionless groups of its two cases:

case D (Eq 3.9, ``phi = beta/r``): ``rho = r/r0``, ``tau = g beta t/r0^2``,
``m_n = mu_n g beta/(b r0^(n+2))``, moment equations ``dm_n/dtau = n m_(n-2) + 1``;
case L (Eqs 3.5, 3.8, ``phi = beta0 + beta1 r``): ``kappa = beta1 r0/beta0``,
``tau = g beta0 t/r0``, ``m_n = mu_n g beta0/(b r0^(n+1))``,
``dm_n/dtau = n (m_(n-1) + kappa m_n) + 1``.

Every published constant sits in ``PAR``; each function that needs one takes ``par``.
"""

import math

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm
from scipy.special import comb, poch, rgamma

PAR = {
    "kappa": 1.0,                       # CHOSEN: beta1 r0 / beta0 of case L
    "tau_D": 12.0,                      # CHOSEN: test condition of case D, R = sqrt(1 + 2 tau) = 5
    "tau_L": math.log(3.0),             # CHOSEN: test condition of case L at kappa = 1, R_L = 5
    "tau0": 1e-6,                       # CHOSEN: start of the closed systems (exact moments there)
    "tau0_second": 1e-4,                # CHOSEN: start of the second route
    "rtol": 1e-12,                      # integrator tolerance of the closed systems
    "rtol_second": 1e-10,               # second tolerance (checklist rule 17)
    "k_grid": tuple(range(17)),         # CHOSEN: grid tau = 10^(k/2)
    "tau_limit": (1e6, 1e7, 1e8),       # extrapolation ladder for the limits
    "gamma_test": (1.3, 2.2, 3.7),      # CHOSEN: mu0, mean a, shape lambda of the Gamma test density
    "laguerre_test": (1.0, 2.0, 6.5, 0.05),   # CHOSEN: mu0, mean a, shape lambda, k3 of the Gamma + k3 L3 density
}


def grid_taus(par=PAR):
    """The fixed grid tau = 10^(k/2) of the page."""
    return np.array([10.0 ** (k / 2.0) for k in par["k_grid"]])


# ----------------------------------------------------------------------------- exact solutions

def R_D(tau):
    """Largest size of case D: r^2 = r_birth^2 + 2 g beta (t - t_birth) gives R = sqrt(1 + 2 tau)."""
    return np.sqrt(1.0 + 2.0 * np.asarray(tau, dtype=float))


def m_D(n, tau):
    """Exact moment of case D, ``f* = rho`` on ``[1, R]``: ``(R^(n+2) - 1)/(n + 2)``, ``n != -2``."""
    R = R_D(tau)
    return (R ** (n + 2) - 1.0) / (n + 2)


def R_L(tau, par=PAR):
    """Largest size of case L: ``(1 + 1/kappa) exp(kappa tau) - 1/kappa``."""
    k = par["kappa"]
    return (1.0 + 1.0 / k) * np.exp(k * tau) - 1.0 / k


def m_L_quad(n, tau, par=PAR):
    """Moment of case L by quadrature of ``f* = 1/(1 + kappa rho)`` on ``[1, R_L]``."""
    k = par["kappa"]
    val, _ = quad(lambda r: r ** n / (1.0 + k * r), 1.0, float(R_L(tau, par)), epsabs=0.0, epsrel=1e-13, limit=200)
    return val


def m_L_ode(tau, par=PAR, route="expm", no_n=False, nmax=3):
    """Moments ``m_0 .. m_nmax`` of case L from the closed moment equations of Eq 3.8 in batch form.

    ``dm_n/dtau = n (m_(n-1) + kappa m_n) + 1``, ``m_n(0) = 0``. The system is linear and closed at
    every ``n``. ``route`` is ``"expm"`` (matrix exponential of the augmented matrix) or ``"ivp"``
    (DOP853). ``no_n=True`` is the defect that drops the factor ``n`` of ``n beta1 mu_n`` in every
    equation from ``n = 1`` on.
    """
    k = par["kappa"]
    N = nmax + 1
    B = np.zeros((N + 1, N + 1))
    for n in range(N):
        if n >= 1:
            B[n, n - 1] = n
            B[n, n] = k if no_n else n * k
        B[n, N] = 1.0                                   # the nucleation source
    y0 = np.zeros(N + 1)
    y0[N] = 1.0
    if route == "expm":
        return (expm(B * tau) @ y0)[:N]
    sol = solve_ivp(lambda t, y: B @ y, (0.0, tau), y0, method="DOP853", rtol=1e-13, atol=1e-15)
    if sol.status != 0:
        raise RuntimeError(f"solve_ivp status {sol.status}: {sol.message}")
    return sol.y[:N, -1]


# ----------------------------------------------------------------------------- Laguerre closures

def gamma_params(m0, m1, m2):
    """Eq A.9: ``a = mu1/mu0``, ``lambda = a^2/(mu2/mu0 - a^2)``."""
    a = m1 / m0
    return a, a * a / (m2 / m0 - a * a)


def mm1_l2(m0, m1, m2):
    """Eq 3.12: ``mu_(-1) = mu0^2 mu1/(2 mu1^2 - mu0 mu2)`` (needs ``mu2 < 2 mu1^2/mu0``)."""
    return m0 * m0 * m1 / (2.0 * m1 * m1 - m0 * m2)


def mm1_mono(m0, m1):
    """Defect closure: all particles of one size, ``mu_(-1) = mu0^2/mu1``."""
    return m0 * m0 / m1


def mu3_l2(m0, m1, m2):
    """Eq 3.14: ``mu3 = (mu2/(mu0 mu1)) (2 mu0 mu2 - mu1^2)``."""
    return m2 / (m0 * m1) * (2.0 * m0 * m2 - m1 * m1)


def k_n(n, mus, a, lam):
    """Eq A.7 for ``k_n`` from ``mus = [mu_0 .. mu_n]``, factorials of non-integer lambda as Gamma functions.

    ``(lam - 1)!/(n + lam - 1 - j)! = 1/poch(lam, n - j)`` is used, which does not overflow at large lambda.
    """
    s = 0.0
    for j in range(n + 1):
        s += ((-1) ** j / (math.factorial(j) * math.factorial(n - j)) * (lam / a) ** (n - j)
              * mus[n - j] / poch(lam, n - j))
    return s


def a13(n, m0, ks, a, lam, printed=False):
    """Eq A.13: ``mu_n`` of the truncated series (A.12) with ``ks = {m: k_m}`` for ``m = 3 .. l``.

    The corrected form carries the factorial that the printed A.13 lacks on ``(m + n + lambda - 1 - j)``
    (misprint M2): ``C(m, j) poch(lam, m) poch(m + lam - j, n)``. ``printed=True`` is the form as printed,
    with ``(m + n + lambda - 1 - j)`` as a plain factor. ``n = -1`` is the extension of A.6 (``n >= 0``)
    that the derivation allows for ``n > -lambda``.
    """
    out = poch(lam, n) * m0 * (a / lam) ** n
    for m, km in ks.items():
        s = 0.0
        for j in range(m + 1):
            if printed:
                last = (m + n + lam - 1 - j) * rgamma(m + lam - j)
            else:
                last = poch(m + lam - j, n)
            s += (-1) ** j * comb(m, j) * poch(lam, m) * last
        out += km * (a / lam) ** n * s
    return out


def k3_l3(m0, m1, m2, m3):
    """``k_3`` of Eq A.7 at ``n = 3`` for the Gamma form of Eq A.9, in closed form."""
    a, lam = gamma_params(m0, m1, m2)
    return (lam * lam * m3 / (6.0 * a ** 3 * (lam + 1.0) * (lam + 2.0))
            - lam * m2 / (2.0 * a * a * (lam + 1.0)) + m1 / (2.0 * a) - m0 / 6.0)


def mm1_l3(m0, m1, m2, m3, k3_scale=1.0):
    """Derived: Eq A.13 at ``n = -1`` and ``l = 3``: ``mu_(-1) = lam/(a (lam - 1)) (mu0 - 6 k3)``.

    ``k3_scale`` is a defect argument that scales ``k3``.
    """
    a, lam = gamma_params(m0, m1, m2)
    return lam / (a * (lam - 1.0)) * (m0 - 6.0 * k3_scale * k3_l3(m0, m1, m2, m3))


# ----------------------------------------------------------------------------- the closed systems

def closed_rhs(tau, y, level=2, closure="laguerre", k3_scale=1.0, printed=False):
    """Right-hand side of the closed system of case D in ``(m1, m3)``; ``m0 = tau``, ``m2 = tau + tau^2`` exact.

    ``dm1/dtau = m_(-1) + 1`` with ``m_(-1)`` from the closure, ``dm3/dtau = 3 m1 + 1``. ``level`` 2 is Eq 3.12,
    level 3 is the derived closed form of A.13 at ``n = -1``. ``closure="mono"`` replaces the closure by the
    one-size form; ``printed=True`` evaluates the level-3 closure through A.13 as printed. Another ``level`` or
    ``closure`` raises ``ValueError``.
    """
    if level not in (2, 3) or closure not in ("laguerre", "mono"):
        raise ValueError(f"no closure for level={level!r}, closure={closure!r}")
    m0, m2 = tau, tau + tau * tau
    m1, m3 = y
    if 2.0 * m1 * m1 - m0 * m2 <= 0.0:
        raise ValueError("lambda <= 1: Eq 3.12 is not valid (mu2 < 2 mu1^2/mu0 fails)")
    if closure == "mono":
        mm1 = mm1_mono(m0, m1)
    elif level == 2:
        mm1 = mm1_l2(m0, m1, m2)
    elif printed:
        a, lam = gamma_params(m0, m1, m2)
        mm1 = a13(-1, m0, {3: k_n(3, [m0, m1, m2, m3], a, lam)}, a, lam, printed=True)
    else:
        mm1 = mm1_l3(m0, m1, m2, m3, k3_scale)
    return np.array([mm1 + 1.0, 3.0 * m1 + 1.0])


def solve_closed(taus, level=2, method="dop853", tau0=None, rtol=None, par=PAR, **defect):
    """Solve a closed system of case D to the times ``taus``; returns ``(m1, m3)`` arrays in the order of ``taus``.

    ``method="dop853"`` integrates in ``ln tau`` from ``tau0``; ``"radau"`` integrates in ``tau``. Both start
    on the exact moments at ``tau0`` (the closure is 0/0 at ``tau = 0``). A failed status raises.
    """
    taus_in = np.asarray(taus, dtype=float)
    taus, back = np.unique(taus_in, return_inverse=True)          # ascending, no repeats (t_eval needs that)
    tau0 = par["tau0"] if tau0 is None else tau0
    rtol = par["rtol"] if rtol is None else rtol
    y0 = np.array([m_D(1, tau0), m_D(3, tau0)])
    if method == "dop853":
        sol = solve_ivp(lambda s, y: np.exp(s) * closed_rhs(np.exp(s), y, level, **defect),
                        (math.log(tau0), math.log(taus[-1])), y0, method="DOP853", t_eval=np.log(taus),
                        rtol=rtol, atol=1e-30)
    else:
        sol = solve_ivp(lambda t, y: closed_rhs(t, y, level, **defect), (tau0, taus[-1]), y0, method="Radau",
                        t_eval=taus, rtol=rtol, atol=1e-30)
    if sol.status != 0:
        raise RuntimeError(f"solve_ivp status {sol.status}: {sol.message}")
    return sol.y[0][back], sol.y[1][back]


def static_l3(m0, m1, m2, m3, printed=False):
    """Static ``mu_(-1)`` and ``mu4`` of the level-3 series on given moments, both through A.13 (``printed`` as printed)."""
    a, lam = gamma_params(m0, m1, m2)
    ks = {3: k_n(3, [m0, m1, m2, m3], a, lam)}
    return a13(-1, m0, ks, a, lam, printed=printed), a13(4, m0, ks, a, lam, printed=printed)


def guides(taus, m1_2, m3_2, m1_3, m3_3, printed=False, chk_on="closed"):
    """Errors and adequacy guides (E21) from the two closed systems at ``taus``.

    ``e1_l`` is ``m1(l)/m1_exact - 1``; ``chk2`` compares Eq 3.14 on the level-2 moments with their ``m3``;
    ``chk3`` compares ``mu4`` of the level-3 series (A.13 at ``n = 4``) with the exact ``m4``;
    ``stab = m1(3)/m1(2) - 1``. ``printed=True`` evaluates ``chk3`` with A.13 as printed. ``chk_on="exact"`` is the
    defect that feeds the consistency checks the exact moments instead of the closed-system moments.
    """
    taus = np.asarray(taus, dtype=float)
    ex1, ex4 = m_D(1, taus), m_D(4, taus)
    m0, m2 = taus, taus + taus ** 2
    chk3 = np.empty(len(taus))
    for i in range(len(taus)):
        a, lam = gamma_params(m0[i], m1_3[i], m2[i])
        k3 = k_n(3, [m0[i], m1_3[i], m2[i], m3_3[i]], a, lam)
        chk3[i] = a13(4, m0[i], {3: k3}, a, lam, printed=printed) / ex4[i] - 1.0
    chk2 = mu3_l2(m0, m1_2, m2) / m3_2 - 1.0
    if chk_on == "exact":
        chk2 = mu3_l2(m0, ex1, m2) / m_D(3, taus) - 1.0
        chk3 = np.array([a13(4, m0[i], {3: k_n(3, [m0[i], ex1[i], m2[i], m_D(3, taus[i])], *gamma_params(m0[i], ex1[i], m2[i]))},
                             *gamma_params(m0[i], ex1[i], m2[i]), printed=printed) / ex4[i] - 1.0 for i in range(len(taus))])
    return {"e1_l2": m1_2 / ex1 - 1.0, "e1_l3": m1_3 / ex1 - 1.0, "chk2": chk2, "chk3": chk3, "stab": m1_3 / m1_2 - 1.0}


# ----------------------------------------------------------------------------- limits tau -> infinity

def limit_l2(closure="laguerre"):
    """Closed forms of the self-similar limit (R = 1) of the level-2 system.

    Eq 3.12 gives ``3c (2c^2 - 1/8) = c/4``, so ``c = sqrt(5/48)``; ``closure="mono"`` (defect) gives
    ``c^2 = 1/12``. Returns ``c``, ``e1``, ``chk2`` and ``lam`` (A.9 of the closed moments).
    """
    c = math.sqrt(5.0 / 48.0) if closure == "laguerre" else math.sqrt(1.0 / 12.0)
    a, lam = gamma_params(0.5, c, 0.25)
    return {"c": c, "e1": 3.0 * c - 1.0, "chk2": mu3_l2(0.5, c, 0.25) / (3.0 * c / 5.0) - 1.0, "lam": lam}


def _limit_l3_root(c, scale=1.0):
    return 3.0 * c - mm1_l3(0.5, c, 0.25, 3.0 * c / 5.0, scale)


def limit_l3(k3_scale=1.0):
    """Self-similar limit of the level-3 system: the root ``c`` of ``3c = E16(1/2, c, 1/4, 3c/5)`` in (1/4, sqrt(1/8)).

    Returns the root, ``e1``, ``chk3`` and ``stab`` in the limit. The root is located by
    ``pymrm.checks.find_roots`` (raising unless exactly one root lies in the interval), as in ``tau_cross``.
    """
    from pymrm.checks import find_roots

    lo, hi = 0.25 + 1e-9, math.sqrt(0.125) - 1e-9
    r = find_roots(lambda x: _limit_l3_root(x, k3_scale), lo, hi, n_scan=400, xtol=1e-15)
    if len(r["roots"]) != 1:
        raise ValueError(f"{len(r['roots'])} roots of the level-3 limit equation on ({lo}, {hi}): {r['message']}")
    c = float(r["roots"][0])
    m3 = 3.0 * c / 5.0
    a, lam = gamma_params(0.5, c, 0.25)
    k3 = k_n(3, [0.5, c, 0.25, m3], a, lam)
    chk3 = a13(4, 0.5, {3: k3}, a, lam) / (1.0 / 6.0) - 1.0
    l2 = limit_l2()
    return {"c": c, "e1": 3.0 * c - 1.0, "chk3": chk3, "stab": c / l2["c"] - 1.0}


def static_limits(closure="laguerre"):
    """Static closure ratios on the exact moments at ``R = 1`` (``m0 = 1/2``, ``m_n = 1/(n + 2)``).

    ``closure="mono"`` is the defect that replaces ``mu_(-1)`` of Eq 3.12 by the one-size form.
    """
    m = {n: 1.0 / (n + 2) for n in (0, 1, 2, 3)}
    m[0] = 0.5
    mm1_exact = 1.0
    a, lam = gamma_params(m[0], m[1], m[2])
    mm1_3, mu4_3 = static_l3(m[0], m[1], m[2], m[3])
    mm1_2 = mm1_mono(m[0], m[1]) if closure == "mono" else mm1_l2(m[0], m[1], m[2])
    return {"mm1_l2": mm1_2 / mm1_exact, "mu3_l2": mu3_l2(m[0], m[1], m[2]) / m[3],
            "mm1_l3": mm1_3 / mm1_exact, "mu4_l3": mu4_3 / (1.0 / 6.0), "lam_exact": lam}


# ----------------------------------------------------------------------------- check values

def moments_of_density(dens, ns):
    """Moments ``int r^n dens(r) dr`` by quadrature (tolerances set, all knobs fixed)."""
    return {n: quad(lambda r: r ** n * dens(r), 0.0, np.inf, epsabs=0.0, epsrel=1e-13, limit=400)[0] for n in ns}


def laguerre_test_density(par=PAR):
    """The Gamma + k3 L3 density of Eq A.5 truncated at ``n = 3`` and its quadrature moments ``mu_(-1) .. mu_4``."""
    m0, a, lam, k3 = par["laguerre_test"]
    p = lambda z: z ** (lam - 1) * math.exp(-z) / math.gamma(lam)
    L3 = lambda z: z ** 3 - 3 * (lam + 2) * z ** 2 + 3 * (lam + 1) * (lam + 2) * z - lam * (lam + 1) * (lam + 2)
    dens = lambda r: (lam / a) * p(lam * r / a) * (m0 + k3 * L3(lam * r / a))
    return moments_of_density(dens, (-1, 0, 1, 2, 3, 4))


def check_rows(fv_rows, par=PAR):
    """The page's value for every row of ``data/check_values.csv``.

    ``fv_rows`` holds the finite-volume rows (``R1_FV_...``) computed in ``model.py``.
    """
    rows = {}
    tD, tL = par["tau_D"], par["tau_L"]
    for n in (-1, 0, 1, 2, 3, 4):
        rows[f"R1_D_m{n}_exact_tau12"] = float(m_D(n, tD))
    rows["R1_D_R_tau12"] = float(R_D(tD))
    ode_e, ode_i = m_L_ode(tL, par, "expm"), m_L_ode(tL, par, "ivp")
    for n in range(4):
        rows[f"R2_L_m{n}_exact_kappa1"] = m_L_quad(n, tL, par)
        rows[f"R2_L_m{n}_ode38_expm_kappa1"] = float(ode_e[n])
        rows[f"R2_L_m{n}_ode38_ivp_kappa1"] = float(ode_i[n])
    rows["R2_L_m-1_exact_kappa1"] = m_L_quad(-1, tL, par)
    rows["R2_L_R_kappa1"] = float(R_L(tL, par))
    # closure formulas on a Gamma density
    g0, ga, gl = par["gamma_test"]
    gm = {n: g0 * poch(gl, n) * (ga / gl) ** n for n in (0, 1, 2)}
    rows["V_gamma_mm1_eq312"] = mm1_l2(gm[0], gm[1], gm[2])
    rows["V_gamma_mu3_eq314"] = mu3_l2(gm[0], gm[1], gm[2])
    rows["V_gamma_lambda_A9"] = gamma_params(gm[0], gm[1], gm[2])[1]
    # Gamma + k3 L3 density
    tmu = laguerre_test_density(par)
    a_, l_ = gamma_params(tmu[0], tmu[1], tmu[2])
    k3t = k_n(3, [tmu[0], tmu[1], tmu[2], tmu[3]], a_, l_)
    rows["V_testdens_lambda_A9"] = l_
    rows["V_testdens_k3_A7"] = k3t
    rows["V_testdens_mu4_A13"] = a13(4, tmu[0], {3: k3t}, a_, l_)
    rows["V_testdens_mum1_A13"] = a13(-1, tmu[0], {3: k3t}, a_, l_)
    rows["V_testdens_mum1_E12"] = mm1_l3(tmu[0], tmu[1], tmu[2], tmu[3])
    rows["V_testdens_mu0_A13"] = a13(0, tmu[0], {3: k3t}, a_, l_)
    pr0 = a13(0, tmu[0], {3: k3t}, a_, l_, printed=True)
    rows["M2_testdens_mu0_A13_as_printed"] = pr0
    rows["M2_testdens_mu0_A13_as_printed_rel_gap"] = pr0 / tmu[0] - 1.0
    rows["M2_testdens_mu4_A13_as_printed"] = a13(4, tmu[0], {3: k3t}, a_, l_, printed=True)
    # static closures at TC_D
    ex = {n: float(m_D(n, tD)) for n in (-1, 0, 1, 2, 3, 4)}
    a_, l_ = gamma_params(ex[0], ex[1], ex[2])
    rows["R3_lambda_exact_moments_tau12"] = l_
    rows["R3_static_mm1_l2_tau12"] = mm1_l2(ex[0], ex[1], ex[2])
    rows["R3_static_mu3_l2_tau12"] = mu3_l2(ex[0], ex[1], ex[2])
    rows["R3_static_k3_tau12"] = k_n(3, [ex[0], ex[1], ex[2], ex[3]], a_, l_)
    mm1_3, mu4_3 = static_l3(ex[0], ex[1], ex[2], ex[3])
    rows["R3_static_mm1_l3_tau12"] = mm1_3
    rows["R3_static_mu4_l3_tau12"] = mu4_3
    # closed systems at TC_D and on the grid
    taus = np.concatenate([[tD], grid_taus(par), par["tau_limit"]])
    m12, m32 = solve_closed(taus, 2, par=par)
    m13, m33 = solve_closed(taus, 3, par=par)
    g = guides(taus, m12, m32, m13, m33)
    rows["R3_l2_m1_tau12"], rows["R3_l2_m3_tau12"] = m12[0], m32[0]
    rows["R3_l3_m1_tau12"], rows["R3_l3_m3_tau12"] = m13[0], m33[0]
    rows["R3_e1_l2_tau12"], rows["R3_e1_l3_tau12"] = g["e1_l2"][0], g["e1_l3"][0]
    rows["R3_em1_l2_tau12"] = mm1_l2(tD, m12[0], tD + tD ** 2) / ex[-1] - 1.0
    rows["R3_e3_l2_tau12"] = m32[0] / ex[3] - 1.0
    rows["R3_lambda_l2_tau12"] = gamma_params(tD, m12[0], tD + tD ** 2)[1]
    rows["R4_chk2_tau12"], rows["R4_chk3_tau12"], rows["R4_stab_tau12"] = g["chk2"][0], g["chk3"][0], g["stab"][0]
    rows["R4_chk2_on_exact_tau12"] = mu3_l2(ex[0], ex[1], ex[2]) / ex[3] - 1.0
    for j, k in enumerate(par["k_grid"]):
        rows[f"R4_grid_k{k:02d}_e1_l2"] = g["e1_l2"][1 + j]
        rows[f"R4_grid_k{k:02d}_ratio_chk2"] = g["chk2"][1 + j] / abs(g["e1_l2"][1 + j])
        rows[f"R4_grid_k{k:02d}_ratio_stab"] = g["stab"][1 + j] / abs(g["e1_l2"][1 + j])
    l2, l3, st = limit_l2(), limit_l3(), static_limits()
    rows["R3_inf_e1_l2"], rows["R3_inf_e1_l3"] = l2["e1"], l3["e1"]
    rows["R3_inf_chk2"], rows["R3_inf_chk3"], rows["R3_inf_stab"] = l2["chk2"], l3["chk3"], l3["stab"]
    rows["R3_inf_c1_l2_sqrt5_48"], rows["R3_inf_c1_l3"] = l2["c"], l3["c"]
    rows["R4_inf_ratio_chk2"] = l2["chk2"] / abs(l2["e1"])
    rows["R4_inf_ratio_stab"] = l3["stab"] / abs(l2["e1"])
    rows["R3_inf_lambda_l2_closed"], rows["R3_inf_lambda_exact"] = l2["lam"], st["lam_exact"]
    rows["R3_inf_static_mm1_l2_ratio"], rows["R3_inf_static_mm1_l3_ratio"] = st["mm1_l2"], st["mm1_l3"]
    rows["R3_inf_static_mu3_l2_ratio"], rows["R3_inf_static_mu4_l3_ratio"] = st["mu3_l2"], st["mu4_l3"]
    rows["R4_tau_cross_chk3_chk2"] = tau_cross(par)
    rows.update(fv_rows)
    return rows


def tau_cross(par=PAR, printed=False, k3_scale=1.0, lo=100.0, hi=1000.0, n_scan=64):
    """The time at which ``|chk3| = |chk2|``, a root in ``ln tau`` located by ``pymrm.checks.find_roots``.

    Raises unless exactly one root is found on ``[lo, hi]``. ``printed`` and ``k3_scale`` are defect arguments
    (``chk3`` through A.13 as printed; ``k3`` scaled in the level-3 closure).
    """
    from pymrm.checks import find_roots

    def f(s):
        t = np.array([math.exp(s)])
        a2 = solve_closed(t, 2, par=par)
        a3 = solve_closed(t, 3, par=par, k3_scale=k3_scale)
        g = guides(t, a2[0], a2[1], a3[0], a3[1], printed=printed)
        return abs(g["chk3"][0]) - abs(g["chk2"][0])

    r = find_roots(f, math.log(lo), math.log(hi), n_scan=n_scan, xtol=1e-13)
    if len(r["roots"]) != 1:
        raise ValueError(f"{len(r['roots'])} crossings of |chk3| and |chk2| on [{lo}, {hi}]: {r['message']}")
    return math.exp(r["roots"][0])

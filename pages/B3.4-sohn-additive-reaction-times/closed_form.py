"""Second routes for page B3.4 (Sohn 1978): closed forms, shooting and a Chebyshev march.

Nothing here imports model.py or uses a pymrm operator; numpy and scipy only (and
``pymrm.checks.find_roots`` for the crossings). The page asserts these functions
against ``data/check_values.csv`` before its first claim, then compares its pymrm
model with them.

Contents
--------
g_F, p_F, f_kin, W, ...
    Sohn's functions [3], [4], [36], the grain law f = g_Fg, their inverses and
    derivatives.
t_law, X_law, rate_law
    The law of additive reaction times [37] and its differential form [39], [42].
shoot, u_of_t, X_exact, gap_extreme, peak_sigma, rel_time_error, departures
    Route A: the exposure BVP D1, ``lap(z) = 2 F s^2 W(z)``, ``z'(0) = 0``,
    integrated from the centre exposure ``z0 = exp(u)`` (DOP853); one shot gives
    the pair (t, X). Extremes over time are taken in ``u``.
march_B
    Route B: the time march of [24]-[25] in the exposure ``z`` on Chebyshev
    points (even extension, no node at the centre), with the law [42] as one
    more state (DOP853).
check_rows
    Every row of ``data/check_values.csv`` by these routes.

Constants live in ``CONST``; every number of the paper that enters is there.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

from pymrm.checks import find_roots

# Printed in the paper: F_p = 3 and sigma = 1 for Figs. 1-2 (pp. 92-93); the criteria 0.3
# and 3 (pp. 92-93); Fig. 7 Z = exp(30 t/(1 + 1.5 t)), Fig. 8 Z = 1 + 500 t, sigma_i = 0.3,
# n = 1, F_p = 3 (p. 94). CHOSEN by the page: ramp factors 50, 5000 and 1e5 (Fig. 8's 500 times
# 1/10, 10 and 200); R1 at sigma_s = 1, Sh* = 10 and five X; grain F_g = 3; Y = 1/(1 + t) to tau = 2.
CONST = dict(F_p=3, s_fig=1.0, crit_kin=0.3, crit_diff=3.0, fig7_E=30.0, fig7_b=1.5, fig8_a=500.0,
             s_i=0.3, ramp_slow=50.0, ramp_fast=5000.0, ramp_fastest=1e5, F_g=3, Sh_R1=10.0, s_R1=1.0,
             X_R1=(0.1, 0.3, 0.5, 0.7, 0.9), g_R1=0.5, tau_Y=2.0)
SIGMAS = (0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)   # CHOSEN scan of the modulus
Z_MAX = {"n1": 25.0, "n3": 3.5, "grain": 1.0}            # centre exposure with X = 1 to 1e-10


# ------------------------------------------------------------------ Sohn's functions
def g_F(X, F):
    """Shrinking-core kinetic time [3], ``1 - (1 - X)^(1/F)``."""
    return 1.0 - (1.0 - np.asarray(X, float)) ** (1.0 / F)


def dg_F(X, F):
    """Derivative of [3]."""
    return (1.0 - np.asarray(X, float)) ** (1.0 / F - 1.0) / F


def p_F(X, F):
    """Diffusion time [4] for slab (1), cylinder (2) and sphere (3)."""
    X = np.asarray(X, float)
    if F == 1:
        return X**2
    if F == 2:
        return X + (1.0 - X) * np.log1p(-np.minimum(X, 1.0 - 1e-16))      # finite at X = 1
    return 1.0 - 3.0 * (1.0 - X) ** (2.0 / 3.0) + 2.0 * (1.0 - X)


def dp_F(X, F):
    """Derivative of [4]; zero at X = 0 for every F."""
    X = np.asarray(X, float)
    if F == 1:
        return 2.0 * X
    if F == 2:
        return -np.log1p(-X)
    return 2.0 * ((1.0 - X) ** (-1.0 / 3.0) - 1.0)


def unknown_kinetics(kin):
    """The error for a kinetics name that a function does not hold."""
    return ValueError(f"unknown solid kinetics {kin!r}: add it to f_kin, df_kin, W and dW in closed_form.py "
                      "and to d2W in model.py")


def _erofeev_n(kin):
    """Erofeev's n from the name "n<integer>"; any other name raises, so a missing kinetics is never read as Erofeev."""
    if kin[:1] == "n" and kin[1:].isdecimal() and int(kin[1:]) > 0:
        return int(kin[1:])
    raise unknown_kinetics(kin)


def f_kin(X, kin):
    """Local kinetic time f: Erofeev [36] ``(-ln(1 - X))^(1/n)`` ("n1", "n3"), or ``g_3`` ("grain"); else ValueError."""
    if kin == "grain":
        return g_F(X, 3)
    return (-np.log1p(-np.asarray(X, float))) ** (1.0 / _erofeev_n(kin))


def df_kin(X, kin):
    """Derivative of f."""
    X = np.asarray(X, float)
    if kin == "grain":
        return dg_F(X, 3)
    n = _erofeev_n(kin)
    L = -np.log1p(-X)
    return L ** (1.0 / n - 1.0) / (n * (1.0 - X))


def W(z, kin):
    """Inverse of f: local conversion at exposure z (D1)."""
    z = np.asarray(z, float)
    if kin == "grain":
        zc = np.minimum(z, 1.0)
        return zc * (3.0 - 3.0 * zc + zc**2)       # 1 - (1 - z)^3 without cancellation
    return -np.expm1(-z ** _erofeev_n(kin))


def dW(z, kin):
    """Derivative of W (``1/f'``)."""
    z = np.asarray(z, float)
    if kin == "grain":
        return 3.0 * (1.0 - np.minimum(z, 1.0)) ** 2
    n = _erofeev_n(kin)
    return n * z ** (n - 1) * np.exp(-z**n)


# ------------------------------------------------------------------ the law
def t_law(X, kin, s, F=3, shape=None):
    """Law [37] (Sh* = inf): ``f(X) + s^2 p_F(X)``; ``shape`` picks another p (a defect)."""
    return f_kin(X, kin) + s**2 * p_F(X, shape or F)


def rate_law(X, kin, s, F=3, Y=1.0, Z=1.0):
    """Law [42] (Sh* = inf): ``dX/dt = Y / (f'(X)/Z + s^2 p_F'(X))``; [39] for Y = Z = 1."""
    return Y / (df_kin(X, kin) / Z + s**2 * dp_F(X, F))


def X_law(t, kin, s, F=3, shape=None):
    """Inverse of [37] at the times ``t`` (one root each, t_law is increasing in X)."""
    hi = 1.0 - 1e-15
    t_hi = float(t_law(hi, kin, s, F, shape))
    out = []
    for ti in np.atleast_1d(np.asarray(t, float)):
        if ti <= 0.0:
            out.append(0.0)
        elif ti >= t_hi:
            out.append(hi)
        else:   # monotone inverse: one sign change on [0, hi] by construction
            out.append(brentq(lambda x: float(t_law(x, kin, s, F, shape)) - ti, 0.0, hi,
                              xtol=1e-16, rtol=1e-15))
    return np.array(out) if np.ndim(t) else out[0]


# ------------------------------------------------------------------ route A: shooting on D1
def shoot(u, kin, s, F=3, eta0=1e-4, rtol=1e-12):
    """Integrate D1 from the centre exposure ``z0 = exp(u)``.

    Returns
    -------
    t, X : float
        The surface exposure ``z(1)`` (the time t*_N) and the conversion
        ``F z'(1)/(2 F s^2)`` (divergence theorem on [32]).
    """
    c = 2.0 * F * s**2
    z0 = math.exp(u)
    W0, dW0 = float(W(z0, kin)), float(dW(z0, kin))
    a = c * W0 / (2.0 * F)                 # z = z0 + a eta^2 + b eta^4 near the centre
    b = c * dW0 * a / (4.0 * (F + 2.0))
    y0 = [z0 + a * eta0**2 + b * eta0**4, eta0 ** (F - 1) * (2 * a * eta0 + 4 * b * eta0**3)]

    def rhs(eta, y):                       # y = (z, eta^(F-1) z')
        return [y[1] / eta ** (F - 1), c * eta ** (F - 1) * float(W(y[0], kin))]

    sol = solve_ivp(rhs, (eta0, 1.0), y0, method="DOP853", rtol=rtol, atol=[1e-15 * z0, 1e-200])
    if sol.status != 0:
        raise RuntimeError(f"shooting failed: {sol.message}")
    return float(sol.y[0, -1]), float(F * sol.y[1, -1] / c)


def u_of_t(t, kin, s, F=3):
    """Centre exposure (log) whose surface exposure is t (one root: z(1) increases with z0)."""
    lt = math.log(t)
    return brentq(lambda u: math.log(shoot(u, kin, s, F)[0]) - lt, lt - 120.0, lt, xtol=1e-13)


def X_exact(t, kin, s, F=3):
    """Exact pellet conversion at time t (route A)."""
    return shoot(u_of_t(t, kin, s, F), kin, s, F)[1]


def _gap_u(u, kin, s, F=3):
    t, X = shoot(u, kin, s, F)
    return float(X_law(t, kin, s, F)) - X, t


def gap_extreme(kin, s, sign=1, F=3, n_scan=48, t_lo=1e-3):
    """Signed extreme of the law's gap ``X_law - X_exact`` over t in (0, inf) (metric M1).

    A scan in ``u = ln z0`` from ``t = t_lo`` to complete conversion, refined by a bounded
    maximisation of ``sign * gap`` between the neighbours of the scan's best point.

    Returns
    -------
    gap, t : float
    """
    us = np.linspace(u_of_t(t_lo, kin, s, F), math.log(Z_MAX[kin]), n_scan)
    h = np.array([sign * _gap_u(u, kin, s, F)[0] for u in us])
    i = int(np.argmax(h))                  # scan of the whole window, refined below
    if i in (0, n_scan - 1):
        raise RuntimeError(f"gap extreme at the end of the scan ({kin}, s = {s})")
    r = minimize_scalar(lambda u: -sign * _gap_u(u, kin, s, F)[0], bounds=(us[i - 1], us[i + 1]),
                        method="bounded", options={"xatol": 1e-10})
    g, t = _gap_u(r.x, kin, s, F)
    return g, t


def peak_sigma(kin, sign=1, sigmas=SIGMAS):
    """Modulus of the largest gap: scan on ``sigmas``, bounded maximisation in ln s."""
    vals = np.array([gap_extreme(kin, s, sign)[0] for s in sigmas])
    i = int(np.argmax(sign * vals))
    if i in (0, len(sigmas) - 1):
        raise RuntimeError(f"peak on a grid end ({kin})")
    r = minimize_scalar(lambda ls: -sign * gap_extreme(kin, math.exp(ls), sign)[0],
                        bounds=(math.log(sigmas[i - 1]), math.log(sigmas[i + 1])), method="bounded",
                        options={"xatol": 1e-8})
    return math.exp(r.x), gap_extreme(kin, math.exp(r.x), sign)[0], vals


def rel_time_error(X, kin, s, F=3):
    """Metric M2: ``(t_law(X) - t_exact(X)) / t_exact(X)``."""
    u = brentq(lambda u: shoot(u, kin, s, F)[1] - X, -200.0, math.log(Z_MAX[kin]), xtol=1e-13)
    t_ex = shoot(u, kin, s, F)[0]
    return (float(t_law(X, kin, s, F)) - t_ex) / t_ex


def X_diff(t, s, F=3):
    """Diffusion-control asymptote [35]: ``s^2 p_F(X) = t``."""
    if t >= s**2:
        return 1.0
    return brentq(lambda x: s**2 * float(p_F(x, F)) - t, 0.0, 1.0, xtol=1e-16)


def departures(kin, s, which):
    """R4: largest ``|X_exact - asymptote|`` over time, kinetic ([33]) or diffusion ([35]).

    ``kin = "shrinkcore"`` takes the nonporous closed form [2] (Sh* = inf) as exact.
    """
    if kin == "shrinkcore":
        def pair(x):                       # parametrised by X: t from [2]
            return float(t_law(x, "grain", s)), x
        lo, hi = 1e-6, 1.0 - 1e-9
    else:
        def pair(u):
            return shoot(u, kin, s)
        lo, hi = u_of_t(1e-4, kin, s), math.log(Z_MAX[kin])

    def dev(v):
        t, X = pair(v)
        ref = float(W(t, "grain" if kin == "shrinkcore" else kin)) if which == "kin" else X_diff(t, s)
        return abs(X - ref)

    vs = np.linspace(lo, hi, 64)
    d = np.array([dev(v) for v in vs])
    i = int(np.argmax(d))                  # scan of the whole window, refined below
    if i in (0, len(vs) - 1):
        raise RuntimeError("departure maximum at the end of the scan")
    r = minimize_scalar(lambda v: -dev(v), bounds=(vs[i - 1], vs[i + 1]), method="bounded",
                        options={"xatol": 1e-11})
    return dev(r.x)


# ------------------------------------------------------------------ route B: Chebyshev march
def _cheb(N):
    """Chebyshev points ``cos(pi j/N)`` and the differentiation matrix (Trefethen)."""
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2.0, np.ones(N - 1), 2.0]) * (-1.0) ** np.arange(N + 1)
    dX = x[:, None] - x[None, :]
    D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    D -= np.diag(D.sum(axis=1))
    return x, D


def _clencurt(N):
    """Clenshaw-Curtis weights on [-1, 1] for the points of ``_cheb(N)``."""
    theta = np.pi * np.arange(N + 1) / N
    w = np.zeros(N + 1)
    v = np.ones(N - 1)
    ii = np.arange(1, N)
    if N % 2 == 0:
        w[0] = w[N] = 1.0 / (N**2 - 1)
        for k in range(1, N // 2):
            v -= 2.0 * np.cos(2 * k * theta[ii]) / (4 * k**2 - 1)
        v -= np.cos(N * theta[ii]) / (N**2 - 1)
    else:
        w[0] = w[N] = 1.0 / N**2
        for k in range(1, (N - 1) // 2 + 1):
            v -= 2.0 * np.cos(2 * k * theta[ii]) / (4 * k**2 - 1)
    w[ii] = 2.0 * v / N
    return w


def Z_case(case):
    """Rate-constant history Z(t) = k/k_i: "fig7", "fig8", "ramp<a>" or "const"."""
    C = CONST
    if case == "fig7":
        return lambda t: math.exp(C["fig7_E"] * t / (1.0 + C["fig7_b"] * t))
    if case == "fig8":
        return lambda t: 1.0 + C["fig8_a"] * t
    if case.startswith("ramp"):
        a = float(case[4:])
        return lambda t: 1.0 + a * t
    return lambda t: 1.0


def march_B(Z, s, kin="n1", Y=lambda t: 1.0, t_end=50.0, x_stop=None, N=63, F=3, rtol=1e-12):
    """Route B: [24]-[25] in the exposure z on N + 1 Chebyshev points, with the law [42].

    ``dz/dt = Z psi`` with ``lap(psi) = 2 F s^2 Z W'(z) psi``, ``psi(1) = Y`` (D3, D2).
    N odd puts no node at the centre. Returns the ``solve_ivp`` solution (dense) and
    a function ``X(y)`` of the state; the last state component is the law's X.
    """
    x, D = _cheb(N)
    w = _clencurt(N)
    lap = D @ D + np.diag((F - 1) / x) @ D
    ii = np.arange(1, N)
    A0, Ab = lap[np.ix_(ii, ii)], lap[np.ix_(ii, [0, N])].sum(axis=1)
    wq = 0.5 * F * w * np.abs(x) ** (F - 1)
    c = 2.0 * F * s**2

    def Xof(y):
        return float(wq @ W(y[:N + 1], kin))

    def rhs(t, y):
        z, Xl = y[:N + 1], min(y[N + 1], 1.0 - 1e-14)
        Zt, Yt = Z(t), Y(t)
        psi = np.full(N + 1, Yt)
        psi[ii] = np.linalg.solve(A0 - np.diag(c * Zt * dW(z[ii], kin)), -Ab * Yt)
        return np.append(Zt * psi, rate_law(Xl, kin, s, F, Yt, Zt))

    events = None
    if x_stop is not None:
        def ev(t, y):
            return Xof(y) - x_stop
        ev.terminal, ev.direction = True, 1
        events = ev
    sol = solve_ivp(rhs, (0.0, t_end), np.zeros(N + 2), method="DOP853", rtol=rtol, atol=1e-14,
                    dense_output=True, events=events)
    if sol.status not in (0, 1):
        raise RuntimeError(f"route B failed: {sol.message}")
    return sol, Xof


def ramp_gap(case, s=None, kin="n1", x_stop=0.999, N=63):
    """R5: the signed largest gap ``X_law - X_exact`` over (0, t_0.999] by route B.

    Returns
    -------
    dict
        ``gap``, ``t_gap``, ``t999`` and the solution.
    """
    s = CONST["s_i"] if s is None else s
    sol, Xof = march_B(Z_case(case), s, kin, x_stop=x_stop, N=N)
    t999 = float(sol.t_events[0][0])

    def gap(t):
        y = sol.sol(t)
        return y[-1] - Xof(y)

    ts = np.linspace(0.0, t999, 401)[1:]
    g = np.array([gap(t) for t in ts])
    i = int(np.argmax(np.abs(g)))          # scan of the whole window, refined below
    lo, hi = ts[max(i - 1, 0)], ts[min(i + 1, len(ts) - 1)]
    sg = np.sign(g[i])
    r = minimize_scalar(lambda t: -sg * gap(t), bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
    return dict(gap=float(gap(r.x)), t_gap=float(r.x), t999=t999, sol=sol, Xof=Xof)


def t_sigma3(case, s_target=3.0):
    """Time at which sigma-hat = s_i sqrt(Z) reaches 3 (Z = 100), closed form."""
    Zt = (s_target / CONST["s_i"]) ** 2
    if case == "fig8":
        return (Zt - 1.0) / CONST["fig8_a"]
    L = math.log(Zt)
    return L / (CONST["fig7_E"] - CONST["fig7_b"] * L)


# ------------------------------------------------------------------ every check row
def _lab(x):
    return f"{x:g}".replace(".", "p")


def check_rows():
    """Every row of ``data/check_values.csv``, by the routes of this module."""
    C, r = CONST, {}
    for n in (1, 3):
        r[f"E_gN_n{n}_X0p5"] = float(f_kin(0.5, f"n{n}"))
    for F in (1, 2, 3):
        r[f"E_g_F{F}_X0p5"], r[f"E_p_F{F}_X0p5"] = float(g_F(0.5, F)), float(p_F(0.5, F))
        r[f"R1_dtdX_F{F}_X0p5_sig1_Sh10"] = float(dg_F(0.5, F) + C["s_R1"] ** 2 * (dp_F(0.5, F) + 2 / C["Sh_R1"]))
        r[f"R1_tstar_F{F}_X0p5_sig1_Sh10"] = float(g_F(0.5, F) + C["s_R1"] ** 2 * (p_F(0.5, F) + 2 * 0.5 / C["Sh_R1"]))
    r["R1_grain_eq17_x0p5_g0p5"] = float(g_F(0.5, 3) + C["g_R1"] / 6 * p_F(0.5, 3))
    for n in (1, 3):
        k = f"n{n}"
        for t in (0.5, 1.0, 2.0):
            r[f"R2_Xexact_{k}_s1_t{_lab(t)}"] = X_exact(t, k, 1.0)
            r[f"R2_Xlaw_{k}_s1_t{_lab(t)}"] = float(X_law(t, k, 1.0))
        u0, u1 = u_of_t(0.2, k, 1.0), u_of_t(5.0, k, 1.0)
        roots = find_roots(lambda u: _gap_u(u, k, 1.0)[0], u0, u1, n_scan=24, xtol=1e-13)["roots"]
        if len(roots) != 1:
            raise RuntimeError(f"{len(roots)} crossings ({k})")
        r[f"R2_tcross_{k}_s1"] = shoot(roots[0], k, 1.0)[0]
    r["R2_Xexact_n1_F1_s1_t1"] = X_exact(1.0, "n1", 1.0, F=1)
    phi = math.sqrt(6.0)
    r["R2_initial_rate_n1_s1"] = 3.0 * (phi / math.tanh(phi) - 1.0) / phi**2
    for k in ("n1", "n3"):
        for s in SIGMAS:
            g, t = gap_extreme(k, s)
            r[f"R3_dXmax_{k}_s{_lab(s)}"] = g
            if s in (1.0, 3.0):
                r[f"R3_t_at_dXmax_{k}_s{_lab(s)}"] = t
        s_pk, g_pk, _ = peak_sigma(k)
        r[f"R3_peak_sigma_{k}"], r[f"R3_peak_dXmax_{k}"] = s_pk, g_pk
        r[f"R3_ratio_peak_to_s1_{k}"] = g_pk / r[f"R3_dXmax_{k}_s1"]
        r[f"R3_margin_s1p5_minus_s1_{k}"] = r[f"R3_dXmax_{k}_s1p5"] - r[f"R3_dXmax_{k}_s1"]
        for s in (1.0, 1.5, 2.0, 3.0):
            for X in (0.5, 0.9):
                r[f"R3_relt_X{_lab(X)}_{k}_s{_lab(s)}"] = rel_time_error(X, k, s)
    for s in (0.7, 1.0, 1.5):
        r[f"R3_dXmin_n3_s{_lab(s)}"] = gap_extreme("n3", s, sign=-1)[0]
    s_mn, g_mn, _ = peak_sigma("n3", sign=-1, sigmas=(0.7, 1.0, 1.5))
    r["R3_dXmin_peak_sigma_n3"], r["R3_dXmin_peak_value_n3"] = s_mn, g_mn
    for s in (1.0, 2.0, 3.0):
        r[f"R3_dXmax_grainFg3_s{_lab(s)}"] = gap_extreme("grain", s)[0]
    kin_lab = {"n1": "n1", "n3": "n3", "grain": "grainFg3", "shrinkcore": "shrinkcore"}
    dk, dd = [], []
    for k, lab in kin_lab.items():
        r[f"R4_devkin_s0p3_{lab}"] = departures(k, C["crit_kin"], "kin")
        r[f"R4_devdiff_s3_{lab}"] = departures(k, C["crit_diff"], "diff")
        dk.append(r[f"R4_devkin_s0p3_{lab}"])
        dd.append(r[f"R4_devdiff_s3_{lab}"])
    r["R4_spread_kin_s0p3"], r["R4_spread_diff_s3"] = max(dk) / min(dk), max(dd) / min(dd)
    t_Y = math.exp(C["tau_Y"]) - 1.0
    sol, Xof = march_B(Z_case("const"), 1.0, Y=lambda t: 1.0 / (1.0 + t), t_end=t_Y)
    r["R5_Yvar_Xexact_at_tau2_n1_s1"], r["R5_Yvar_Xlaw_at_tau2_n1_s1"] = Xof(sol.y[:, -1]), float(sol.y[-1, -1])
    for case in ("fig7", "fig8", "ramp50", "ramp5000"):
        g = ramp_gap(case)
        r[f"R5_dXmax_{case}"], r[f"R5_t_at_dXmax_{case}"], r[f"R5_t_X0p999_{case}"] = g["gap"], g["t_gap"], g["t999"]
        if case in ("fig7", "fig8"):
            ts = t_sigma3(case)
            r[f"R5_t_sigma3_{case}"] = ts
            r[f"R5_Xexact_at_sigma3_{case}"] = g["Xof"](g["sol"].sol(ts))
        r[f"_gap_{case}"] = g["gap"]
    r["R5_margin_fast_ramp5000_minus_500"] = abs(r.pop("_gap_ramp5000")) - abs(r["_gap_fig8"])
    r["R5_margin_slow_ramp500_minus_50"] = abs(r.pop("_gap_fig8")) - abs(r.pop("_gap_ramp50"))
    r.pop("_gap_fig7")
    return r

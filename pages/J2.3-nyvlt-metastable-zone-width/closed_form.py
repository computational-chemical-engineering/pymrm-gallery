"""Second routes for page J2.3: closed forms, quadratures and scipy integrations (no model.py).

Everything here is reached from the equations of the page, not from model.py: Nyvlt's closed form and
the curved-solubility variant (R1), the count rule without depletion and the gam = 0 quadrature (R2),
the bound Pi_m (E13), the growth limit (E15), the three-rate statistics and a Monte Carlo (R4), and
two time-marching routes that share nothing with model.py: scipy's Radau with the event refined by
switching the independent variable, and a plain numpy Crank-Nicolson march. ``check_rows`` computes all
rows of ``data/check_values.csv`` by these routes.

Constants live in ``CONST``; the functions that take ``C`` (the closed form, the scaling with ``b``, ``peak_events``,
``reduced_peak`` and the statistics) read ``m`` and ``g`` from it. The others take ``m`` and ``g`` as arguments with the
page's values as defaults; ``cn_numpy_event`` and the elementary count integral hold for m = 4 (and g = 1) only.
"""

from __future__ import annotations

import math

import numpy as np
from pymrm.checks import find_roots
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.stats import norm

CONST = dict(m=4.0, g=1.0, b_rates=(2.0, 5.0, 20.0), b_ref=5.0, c_prime=3.0, eps=1.25, k=0.01, kappa0=0.05,
             sigma_rel=0.02, seed=20261207, n_draw=400_000, mc_sigma_factor=1.0, mc_z=None)
N_REF = (1e-6, 1e-4, 1e-2, 1e-1, 1.0)
GAM_REF = (1e-6, 1e-4, 1e-2, 1.0, 1e2, 1e4, 1e6)
N_COUNT = (1e-4, 1e-2, 1e-1, 1.0)


def fmt(x):
    """1e-4, 1e6, 1 for powers of ten; %g otherwise (row names)."""
    e = math.log10(x)
    if abs(e - round(e)) < 1e-12:
        return "1" if round(e) == 0 else f"1e{int(round(e))}"
    return f"{x:g}"


def ols_slope(x, y):
    """Least-squares slope of ``y`` on ``x`` with equal weights."""
    xm = np.asarray(x, float) - np.mean(x)
    return float(xm @ (np.asarray(y, float) - np.mean(y)) / (xm @ xm))


def m_app(deltas, C=CONST, observable_exponent=None):
    """Apparent order: 1 / OLS slope of ln Dt on ln b, with ``Dt = delta Dt_N`` and ``Dt_N ~ b^(1/m)`` (E16)."""
    lb = np.log(C["b_rates"])
    return 1.0 / ols_slope(lb, lb / C["m"] + np.log(deltas))


# ------------------------------------------------------------------ R1: Nyvlt's closed form
def dt_nyvlt(b, C=CONST, eps_in_13=True):
    """Nyvlt's Dt_max: ``(eps b / (k c'^(m-1)))^(1/m)`` from (11)-(15); ``eps_in_13=False`` drops eps of (14)."""
    eps = C["eps"] if eps_in_13 else 1.0
    return (eps * b / (C["k"] * C["c_prime"] ** (C["m"] - 1.0))) ** (1.0 / C["m"])


def r1_closure(C=CONST, eps_in_13=True):
    """Dt_N at the three rates, the slope and the intercept of log10 b on log10 Dt (Eq. 16), by a log-log fit."""
    dts = np.array([dt_nyvlt(b, C, eps_in_13) for b in C["b_rates"]])
    lb, ld = np.log10(C["b_rates"]), np.log10(dts)
    slope = ols_slope(ld, lb)
    intercept = float(np.mean(lb - slope * ld))
    return dts, slope, intercept


def eq16_intercept(C=CONST):
    """The intercept of Eq. (16) read off its printed terms: (m-1) log c' - log eps + log k."""
    return (C["m"] - 1.0) * math.log10(C["c_prime"]) - math.log10(C["eps"]) + math.log10(C["k"])


def curved_dt(b, C=CONST, kappa0=None):
    """Dt for ``b`` when ``c_s(T_sat - Dt) = c_s0 - c' Dt + c'' Dt^2/2`` (root of Eq. 16 with curvature).

    ``kappa0 = c'' Dt_N(b_ref) / c'``; the root needs ``c' - c'' Dt > 0``.
    """
    kap0 = C["kappa0"] if kappa0 is None else kappa0
    cp = C["c_prime"]
    cpp = kap0 * cp / dt_nyvlt(C["b_ref"], C)
    f = lambda x: C["k"] * (cp * x - 0.5 * cpp * x * x) ** C["m"] / (C["eps"] * (cp - cpp * x)) - b
    x_n = dt_nyvlt(b, C)
    hi = min(1.5 * x_n, 0.999 * cp / cpp) if cpp > 0 else 1.5 * x_n
    out = find_roots(f, 0.5 * x_n, hi, n_scan=200, xtol=1e-15)
    if len(out["roots"]) != 1:
        raise ValueError(f"curved Dt at b = {b:g}: {out['message']}")
    return out["roots"][0], cpp


def r1_curved(C=CONST, kappa0=None):
    """Dt at b_ref, the closed-form local slope there, and m_app of the three-rate line, for curved solubility."""
    xs = [curved_dt(b, C, kappa0)[0] for b in C["b_rates"]]
    cpp = curved_dt(C["b_ref"], C, kappa0)[1]
    i = list(C["b_rates"]).index(C["b_ref"])
    kap = cpp * xs[i] / C["c_prime"]
    m = C["m"]
    local = m - m * kap / (2.0 - kap) + kap / (1.0 - kap)
    lb = np.log(C["b_rates"])
    return xs[i], local, 1.0 / ols_slope(lb, np.log(xs))


def curved_local_slope_fd(C=CONST, h=1e-4):
    """Central difference of ln b against ln Dt at b_ref for the curved solubility (second route of the local slope)."""
    kap0 = C["kappa0"]
    cp = C["c_prime"]
    cpp = kap0 * cp / dt_nyvlt(C["b_ref"], C)
    x0 = curved_dt(C["b_ref"], C)[0]
    b_of = lambda x: C["k"] * (cp * x - 0.5 * cpp * x * x) ** C["m"] / (C["eps"] * (cp - cpp * x))
    return (math.log(b_of(x0 * math.exp(h))) - math.log(b_of(x0 * math.exp(-h)))) / (2 * h)


# ------------------------------------------------------------------ R2: Nyvlt's balance with depletion (gam = 0)
def count_integral(u, m=4.0, nm=1.0, route="quad"):
    """``y0`` at supersaturation ``u`` for gam = 0: ``int_0^u v^m/(1 - nm v^m) dv`` (E14).

    ``route="elementary"`` is the closed form for m = 4, nm = 1: ``-u + (atanh u + atan u)/2``; it raises for other values.
    """
    if route == "elementary":
        if m != 4.0 or nm != 1.0:
            raise ValueError(f"the elementary count integral holds for m = 4, nm = 1 only, not m = {m:g}, nm = {nm:g}")
        return -u + 0.5 * (math.atanh(u) + math.atan(u))
    return quad(lambda v: v ** m / (1.0 - nm * v ** m), 0.0, u, epsabs=1e-17, epsrel=1e-13, limit=400)[0]


def count_delta(n, m=4.0, nm=1.0, route="quad"):
    """Event time ``delta`` and supersaturation ``u_d`` of the count rule at gam = 0: ``F(u_d) = n``, ``delta = u_d + nm n``.

    The root is found with ``find_roots`` on ``(0, nm^(-1/m))`` and must be unique.
    """
    umax = nm ** (-1.0 / m)
    out = find_roots(lambda u: count_integral(u, m, nm, route) - n, 1e-9, umax * 0.9999, n_scan=48, xtol=1e-16)
    if len(out["roots"]) != 1:
        raise ValueError(f"count event at n = {n:g}: {out['message']}")
    ud = out["roots"][0]
    return ud + nm * n, ud


def count_nodepl(n, m=4.0):
    """Count event without consumption: ``delta = ((m+1) n)^(1/(m+1))`` (slope m + 1 exactly)."""
    return ((m + 1.0) * n) ** (1.0 / (m + 1.0))


def count_local_slope(n, m=4.0):
    """Local slope of ln b on ln Dt for the count rule: ``m / (1 - n / (delta u_d^m))`` (E14)."""
    d, ud = count_delta(n, m)
    return m / (1.0 - n / (d * ud ** m))


def s0_integral(u, m, nm=1.0):
    """``s0(u) = int_0^u dv/(1 - nm v^m)``: the least time at which supersaturation ``u`` is reached (E13)."""
    return quad(lambda v: 1.0 / (1.0 - nm * v ** m), 0.0, u, epsabs=1e-17, epsrel=1e-13, limit=400)[0]


def bound_pi(m, nm=1.0):
    """The bound ``Pi_m = max_u min(u^m, u/s0(u))``, its ``u*`` and the count ``n*`` where it is attained.

    ``u*`` is the root of ``u^(m-1) s0(u) = 1`` found with ``find_roots``; ``n* = (s0(u*) - u*)/nm``.
    """
    umax = nm ** (-1.0 / m)
    out = find_roots(lambda u: u ** (m - 1.0) * s0_integral(u, m, nm) - 1.0, 0.2, umax * 0.9999,
                     n_scan=64, xtol=1e-15)
    if len(out["roots"]) != 1:
        raise ValueError(f"bound u* for m = {m:g}: {out['message']}")
    us = out["roots"][0]
    return us ** m, us, (s0_integral(us, m, nm) - us) / nm


def bound_us_elementary():
    """``u*`` for m = 4 from the elementary ``s0 = (atanh u + atan u)/2`` (second route of ``bound_pi``)."""
    s0 = lambda u: 0.5 * (math.atanh(u) + math.atan(u))
    return brentq(lambda u: u ** 3 * s0(u) - 1.0, 0.3, 1.0 - 1e-12, xtol=1e-15, rtol=1e-15)


# ------------------------------------------------------------------ marching second routes (scipy, numpy)
def rhs(s, Y, gam, m=4.0, g=1.0):
    """Dimensionless model, baseline (no defect switches)."""
    u, y0, y1, y2, _ = Y
    um, ug = u ** m, u ** g
    return np.array([1.0 - um - 3.0 * gam * ug * y2, um, gam * ug * y0 + um,
                     2.0 * gam * ug * y1 + um, 3.0 * gam * ug * y2 + um])


def grad_fu(Y, gam, m=4.0, g=1.0):
    """Gradient of ``du/ds`` with respect to the state."""
    u, _, _, y2 = Y[0], Y[1], Y[2], Y[3]
    dug = g * u ** (g - 1.0) if (u > 0 or g == 1.0) else 0.0
    return np.array([-m * u ** (m - 1.0) - 3.0 * gam * dug * y2, 0.0, 0.0, -3.0 * gam * u ** g, 0.0])


def rhs_reduced(s, X, g=1.0, m=4.0):
    """Growth-only limit (r_z -> 0) in the scaled variables of E15; parameter free."""
    x, z0, z1, z2 = X
    xg = x ** g
    return np.array([1.0 - xg * z2, x ** m, xg * z0, xg * z1])


def grad_fu_reduced(X, g=1.0):
    """Gradient of ``dx/dtheta`` of the reduced system."""
    x, z2 = X[0], X[3]
    return np.array([-(g * x ** (g - 1.0) if (x > 0 or g == 1.0) else 0.0) * z2, 0.0, 0.0, -x ** g])


def refined_event(f, grad, n_y, rule, level=None, rtol=1e-12, method="Radau", smax=60.0):
    """Event time and state of ``dY/ds = f(Y)`` from ``Y(0) = 0`` by scipy, refined by switching the independent variable.

    ``count``: ``y0 = level``; ``peak``: ``f_0(Y) = 0``. The pilot event from ``solve_ivp`` locates the bracket;
    the event itself is the end of an integration with the event function (``y0`` or ``f_0``) as time.
    """
    if rule not in ("count", "peak"):
        raise ValueError(f"unknown detection rule {rule!r}; known: count, peak")
    Y0 = np.zeros(n_y)
    if rule == "count":
        ev = lambda s, Y: Y[1] - level
        ev.direction = 1
    else:
        ev = lambda s, Y: f(s, Y)[0]
        ev.direction = -1
    ev.terminal = True
    kw = dict(method=method, rtol=rtol, atol=1e-30, first_step=1e-10)
    pil = solve_ivp(f, (0.0, smax), Y0, events=ev, **kw)
    if pil.status != 1 or len(pil.t_events[0]) != 1:
        raise RuntimeError(f"{rule} event: {pil.message}")
    sa = 0.7 * pil.t_events[0][0]
    pre = solve_ivp(f, (0.0, sa), Y0, **kw)
    Ya = pre.y[:, -1]
    if rule == "count":
        q0, q1 = Ya[1], level

        def sw(q, Z):
            fy = f(0.0, Z[:-1])
            return np.append(fy / fy[1], 1.0 / fy[1])
    else:
        q0, q1 = f(0.0, Ya)[0], 0.0

        def sw(q, Z):
            fy = f(0.0, Z[:-1])
            d = float(grad(Z[:-1]) @ fy)
            return np.append(fy / d, 1.0 / d)
    out = solve_ivp(sw, (q0, q1), np.append(Ya, sa), method=method, rtol=rtol, atol=1e-30)
    if out.status != 0:
        raise RuntimeError(f"{rule} event refinement: {out.message}")
    Ze = out.y[:, -1]
    return Ze[-1], Ze[:-1]


def ode_event(gam, rule, level=None, rtol=None, m=4.0, g=1.0, **kw):
    """Event of the full model at the orders ``m`` and ``g`` by ``refined_event`` (Radau, ``rtol`` 1e-10 below ``gam = 1e-4`` where the peak is flat, else 1e-9)."""
    rtol = (1e-10 if gam < 1e-4 else 1e-9) if rtol is None else rtol
    return refined_event(lambda s, Y: rhs(s, Y, gam, m, g), lambda Y: grad_fu(Y, gam, m, g), 5, rule, level, rtol=rtol, **kw)


def lam_scale(gam, m=4.0, g=1.0):
    """Growth-limit scale ``lam = (6 gam^3)^(-1/(m+3g+3))`` (E15)."""
    return (6.0 * gam ** 3) ** (-1.0 / (m + 3.0 * g + 3.0))


def reduced_peak(C=CONST):
    """Peak of the parameter-free growth-only system: ``(theta_p, X_p)`` (Radau, ``rtol`` 1e-10)."""
    m, g = C["m"], C["g"]
    r1 = refined_event(lambda s, X: rhs_reduced(s, X, g, m), lambda X: grad_fu_reduced(X, g), 4, "peak", rtol=1e-10)
    return r1[0], r1[1][0]


def cn_numpy_event(gam, h, rule, level=None):
    """Plain numpy Crank-Nicolson march with a numpy Newton and the cubic Hermite event (independent of model.py; m = 4, g = 1 only)."""
    def jac(Y):
        u, y0, y1, y2, _ = Y
        dum, dug, ug = 4.0 * u ** 3, 1.0, u
        J = np.zeros((5, 5))
        J[0, 0], J[0, 3] = -dum - 3.0 * gam * dug * y2, -3.0 * gam * ug
        J[1, 0] = dum
        J[2, 0], J[2, 1] = gam * dug * y0 + dum, gam * ug
        J[3, 0], J[3, 2] = 2.0 * gam * dug * y1 + dum, 2.0 * gam * ug
        J[4, 0], J[4, 3] = 3.0 * gam * dug * y2 + dum, 3.0 * gam * ug
        return J

    def step(Y):
        f0 = rhs(0.0, Y, gam)
        Z = Y + h * f0
        for _ in range(60):
            R = Z - Y - 0.5 * h * (f0 + rhs(0.0, Z, gam))
            dZ = np.linalg.solve(np.eye(5) - 0.5 * h * jac(Z), -R)
            Z = Z + dZ
            if np.max(np.abs(dZ) / (np.abs(Z) + 1e-300)) < 1e-15:
                break
        return Z

    def hermite_root(s0, a0, a1, d0, d1):
        def p(t):
            return ((2 * t ** 3 - 3 * t ** 2 + 1) * a0 + (t ** 3 - 2 * t ** 2 + t) * h * d0
                    + (-2 * t ** 3 + 3 * t ** 2) * a1 + (t ** 3 - t ** 2) * h * d1)
        return s0 + h * brentq(p, 0.0, 1.0, xtol=1e-16, rtol=1e-15)

    Y, s = np.zeros(5), 0.0
    while s < 100.0:
        Z = step(Y)
        fY, fZ = rhs(0.0, Y, gam), rhs(0.0, Z, gam)
        if rule == "count" and Z[1] >= level:
            return hermite_root(s, Y[1] - level, Z[1] - level, fY[1], fZ[1])
        if rule == "peak" and fZ[0] <= 0.0:
            return hermite_root(s, fY[0], fZ[0], jac(Y)[0] @ fY, jac(Z)[0] @ fZ)
        Y, s = Z, s + h
    raise RuntimeError("no event")


# ------------------------------------------------------------------ R4: what three rates resolve
def three_rate_stats(C=CONST, sigma_rel=None):
    """``Sxx``, ``sigma_s``, ``z``, the 95 % interval for m at ``m = C['m']``, the order ``m*`` and the order ``m95``.

    At ``m*`` the upper interval limit at the expected slope equals ``m + 1``, so half of the experiments leave ``m + 1``
    out; at ``m95`` 95 % of them do: ``1/m - 1/(m + 1) = (z + z95) sigma_s`` with the one-sided normal quantile ``z95``.
    """
    sig = C["sigma_rel"] if sigma_rel is None else sigma_rel
    lb = np.log(C["b_rates"])
    sxx = float(np.sum((lb - lb.mean()) ** 2))
    sig_s = sig / math.sqrt(sxx)
    z = float(norm.ppf(0.975))
    m = C["m"]
    lo, hi = 1.0 / (1.0 / m + z * sig_s), 1.0 / (1.0 / m - z * sig_s)
    out = find_roots(lambda mm: 1.0 / mm - 1.0 / (mm + 1.0) - z * sig_s, 1.0, 50.0, n_scan=64, xtol=1e-15)
    if len(out["roots"]) != 1:
        raise ValueError(f"m*: {out['message']}")
    return dict(sxx=sxx, sigma_s=sig_s, z=z, lo=lo, hi=hi, mstar=out["roots"][0],
                mstar_closed=0.5 * (-1.0 + math.sqrt(1.0 + 4.0 / (z * sig_s))),
                m95=0.5 * (-1.0 + math.sqrt(1.0 + 4.0 / ((z + float(norm.ppf(0.95))) * sig_s))))


def monte_carlo(C=CONST, seed=None, n_draw=None, sigma_rel=None):
    """Three-rate experiments at ``m = m*``: sample sd of the slope and the fraction whose interval excludes ``1/(m*+1)``.

    ``mc_sigma_factor`` scales the error of the draws; ``mc_z`` replaces the 95 % quantile in the exclusion test.
    """
    st = three_rate_stats(C, sigma_rel)
    sig = C["sigma_rel"] if sigma_rel is None else sigma_rel
    lb = np.log(C["b_rates"])
    xm = lb - lb.mean()
    rng = np.random.default_rng(C["seed"] if seed is None else seed)
    n = C["n_draw"] if n_draw is None else n_draw
    y = lb / st["mstar"] + C["mc_sigma_factor"] * sig * rng.standard_normal((n, 3))
    sh = (y - y.mean(axis=1, keepdims=True)) @ xm / st["sxx"]
    z = st["z"] if C["mc_z"] is None else C["mc_z"]
    return float(np.std(sh, ddof=1)), float(np.mean(sh - z * st["sigma_s"] > 1.0 / (st["mstar"] + 1.0)))


def mc_seed_spread(C=CONST, n_seeds=12):
    """Spread over ``n_seeds`` seeds of the two Monte Carlo outputs, relative to their exact values (0.5 and sigma_s)."""
    st = three_rate_stats(C)
    res = np.array([monte_carlo(C, seed=C["seed"] + i) for i in range(n_seeds)])
    return float(np.std(res[:, 0], ddof=1) / st["sigma_s"]), float(np.std(res[:, 1], ddof=1) / 0.5)


# ------------------------------------------------------------------ the check rows
def peak_events(gref, C=CONST):
    """Radau events of the peak rule at the three rates for one ``gam_ref``: lists of ``delta`` and ``u_P``."""
    dl, up = [], []
    for b in C["b_rates"]:
        gam = gref * (b / C["b_ref"]) ** ((C["g"] + 1.0) / C["m"] - 1.0)
        se, Ye = ode_event(gam, "peak", m=C["m"], g=C["g"])
        dl.append(se)
        up.append(Ye[0])
    return dl, up


def check_rows(C=CONST):
    """Every row of ``data/check_values.csv`` by the second routes of this file (name -> value)."""
    m, g = C["m"], C["g"]
    bs, bref = C["b_rates"], C["b_ref"]
    rows = {}
    dts, slope, icpt = r1_closure(C)
    for b, d in zip(bs, dts):
        rows[f"R1_DtN_b{b:g}_K"] = d
    rows["R1_slope_logb_logDt"] = slope
    rows["R1_intercept_log10"] = icpt
    rows["R1_ratio_p382_kf_over_k0_2"] = (dt_nyvlt(bref, dict(C, k=C["k"] / 2.0)) / dt_nyvlt(bref, C))
    xb, local, mapp = r1_curved(C)
    rows["R1_curv_Dt_bref_K"], rows["R1_curv_local_slope_bref"], rows["R1_curv_m_app"] = xb, local, mapp
    rows["R2_delta_nodepl_n1e-4"] = count_nodepl(1e-4, m)
    rows["R2_m_app_nodepl"] = m_app([count_nodepl(1e-4 * (b / bref) ** (-1.0 / m), m) for b in bs], C)
    for n in N_COUNT:
        d, ud = count_delta(n, m, route="elementary")
        rows[f"R2_delta_n{fmt(n)}"], rows[f"R2_ud_n{fmt(n)}"] = d, ud
        rows[f"R2_local_slope_n{fmt(n)}"] = count_local_slope(n, m)
    for nr in N_REF:
        ds = [count_delta(nr * (b / bref) ** (-1.0 / m), m, route="elementary")[0] for b in bs]
        rows[f"R2_m_app_nref{fmt(nr)}"] = m_app(ds, C)
    for mm in (2.0, 10.0):
        rows[f"R2_bound_Pi_m{mm:g}"] = bound_pi(mm)[0]
    pi4, us, ns = bound_pi(4.0)
    rows["R2_bound_ustar_m4"], rows["R2_bound_Pi_m4"], rows["R2_bound_nstar_m4"] = us, pi4, ns
    for n in (1e-4, 1e-1):
        d, ud = count_delta(n, m, route="elementary")
        rows[f"R2_R11_n{fmt(n)}"], rows[f"R2_R15_n{fmt(n)}"] = ud ** m, ud / d
    th_p, x_p = reduced_peak(C)
    rows["R3_reduced_theta_p"], rows["R3_reduced_X_p"] = th_p, x_p
    rows["R3_exponent_growth_limit"] = (m + 3.0 * g + 3.0) / 4.0
    rows["R3_exponent_mass_moment1"] = (m + 2.0 * g + 2.0) / 3.0
    for gr in GAM_REF:
        dl, up = peak_events(gr, C)
        i = list(bs).index(bref)
        rows[f"R3_delta_p_gref{fmt(gr)}"], rows[f"R3_uP_gref{fmt(gr)}"] = dl[i], up[i]
        rows[f"R3_fN_gref{fmt(gr)}"], rows[f"R3_R15_gref{fmt(gr)}"] = up[i] ** m, up[i] / dl[i]
        if gr >= 1e4:
            rows[f"R3_lim_delta_gref{fmt(gr)}"] = lam_scale(gr, m, g) * th_p
        rows[f"R3_m_app_gref{fmt(gr)}"] = m_app(dl, C)
        if gr == 1e-6:
            rows["R3_m_app_obs15_gref1e-6"] = m_app(up, C)
    gaps = [ode_event(gr, "peak", m=m, g=g)[0] / (lam_scale(gr, m, g) * th_p) - 1.0 for gr in (1e6, 1e8)]
    rows["R3_lim_gap_rate_1e6_1e8"] = math.log(gaps[0] / gaps[1]) / math.log(100.0)
    st = three_rate_stats(C)
    rows["R4_Sxx_lnb"], rows["R4_sigma_s"], rows["R4_z975"] = st["sxx"], st["sigma_s"], st["z"]
    rows["R4_mstar"], rows["R4_CI_m_lo_m4"], rows["R4_CI_m_hi_m4"] = st["mstar"], st["lo"], st["hi"]
    sd, fr = monte_carlo(C)
    rows["R4_mc_sigma_s_exact"], rows["R4_mc_exclusion_fraction_at_mstar"] = sd, fr
    rows["V_cn_count_n1e-2_h0.02"] = cn_numpy_event(0.0, 0.02, "count", 1e-2)
    rows["V_cn_peak_g1_h0.04"] = cn_numpy_event(1.0, 0.04, "peak")
    return rows


def eq16_identity_gap(n=200, seed=0):
    """Largest gap between ``log10 b`` from (11)-(15) and the right side of Eq. (16), over ``n`` random parameter sets.

    ``P = c' Dt``, ``A = k P^m`` and ``b = A / (eps c')``; Eq. (16) is the logarithm of that chain, so the gap is round-off.
    """
    rng = np.random.default_rng(seed)
    m = rng.uniform(1.0, 12.0, n)
    k = 10.0 ** rng.uniform(-4, 0, n)
    cp = rng.uniform(0.5, 6.0, n)
    eps = rng.uniform(1.0, 2.0, n)
    dt = rng.uniform(0.2, 8.0, n)
    b = k * (cp * dt) ** m / (eps * cp)
    rhs16 = (m - 1.0) * np.log10(cp) - np.log10(eps) + np.log10(k) + m * np.log10(dt)
    return float(np.max(np.abs(np.log10(b) - rhs16)))

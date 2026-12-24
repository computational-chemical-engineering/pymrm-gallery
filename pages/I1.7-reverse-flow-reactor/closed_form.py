"""Closed forms and quadratures of the relaxed (fast-switching) reverse-flow bed, Matros and Bunimovich (1996).

Everything here is the page's own function of one parameter dictionary ``p`` (keys: ``dTad`` K, ``lam`` s, ``k0``
1/s, ``E`` J/mol, ``Em`` J/mol, ``k0m`` 1/s, ``R`` J/(mol K), ``Tinp`` K, ``tauc`` s, ``eps_over_gamma``), in the
coordinates ``tau = l/u`` (s) and ``s = t/gamma`` (s). The relaxed equations are the cycle average of the switched
bed (eqs 17 to 21, sign of the reaction term corrected, eq. 22 with ``u**2``)::

    lam T'' + (dTad/2) [w(x_f, T) + w(x_b, T)] = 0,   x_f' = w(x_f, T),   x_b' = -w(x_b, T),
    lam T'(0) = (T(0) - Tinp)/2,   lam T'(tauc) = -(T(tauc) - Tinp)/2,   x_f(0) = 0,   x_b(tauc) = 0,
    w = k(T)(1 - x) - k_(T) x,   k = k0 exp(-E/(R T)),   k_ = k0m exp(-Em/(R T)).

For the irreversible reaction (``k0m = 0``) ``(1 - x_f)(1 - x_b)`` is constant, which parametrises the S-curve by
the outlet conversion; the reversible case is marched from the bed end to the temperature maximum. No pymrm.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import exp1, zeta

RTOL_ODE = 1e-13


def params(strings, tinp_c=200.0, tauc=2.5, zero_c=273.15, R=8.314462618, eps_over_gamma=1e-3):
    """Parameter dictionary from the six printed caption strings (``dtype=str`` column of the data file).

    The caption prints ``dT_ad`` in C, ``lambda_ef/(u^2 rho c_p)`` in s, ``k_0`` and ``k_0-`` in 1/s and the two
    activation energies in kJ/mole; ``Tinp``, ``tauc``, ``R`` and the zero of the Celsius scale are the page's
    chosen values, ``k0m = 0`` is the page's irreversible case (see ``irreversible``).
    """
    s = {k: float(v) for k, v in strings.items()}
    return dict(dTad=s["dTad"], lam=s["lam"], k0=s["k0"], E=s["E"] * 1e3, Em=s["Em"] * 1e3, k0m=s["k0m"], R=R,
                Tinp=tinp_c + zero_c, tauc=tauc, eps_over_gamma=eps_over_gamma, zero_c=zero_c)


def irreversible(p):
    """The case of eq. 22: the printed caption with the reverse rate removed."""
    return {**p, "k0m": 0.0}


def rate_k(T, p):
    """Forward rate constant ``k0 exp(-E/(R T))`` (1/s)."""
    return p["k0"] * np.exp(-p["E"] / (p["R"] * T))


def rate_km(T, p):
    """Reverse rate constant ``k0m exp(-Em/(R T))`` (1/s)."""
    return p["k0m"] * np.exp(-p["Em"] / (p["R"] * T))


# -------------------------------------------------------------------------------- irreversible branch (eq. 22)
def branch(P, p, rtol=RTOL_ODE):
    """``(Tmax, tauc)`` of the relaxed irreversible state with unconverted outlet fraction ``P`` (may be complex).

    ``y = 1 - s (1 - sqrt(P))`` with ``dT/dy = -(dTad/(2 lam k)) (1 - P/y^2)`` and ``dtau/dy = -1/(k y)``.
    """
    a = 1.0 - np.sqrt(P)

    def f(s, z):
        T = z[0]
        y = 1.0 - s * a
        k = p["k0"] * np.exp(-p["E"] / (p["R"] * T))
        return [a * p["dTad"] / (2.0 * p["lam"] * k) * (1.0 - P / y**2), a / (k * y)]

    T0 = p["Tinp"] + p["dTad"] * (1.0 - P)
    z0 = [complex(T0), 0j] if isinstance(P, complex) else [float(T0), 0.0]
    sol = solve_ivp(f, [0.0, 1.0], z0, method="DOP853", rtol=rtol, atol=1e-14)
    if not sol.success:
        raise RuntimeError(f"branch: {sol.message}")
    return sol.y[0, -1], 2.0 * sol.y[1, -1]


def int_k(T1, T2, p):
    """``int_{T1}^{T2} k0 exp(-E/(R T)) dT`` in closed form, ``k0 [T exp(-a/T) - a E1(a/T)]``, ``a = E/R``."""
    a = p["E"] / p["R"]

    def F(T):
        return T * math.exp(-a / T) - a * exp1(a / T)

    return p["k0"] * (F(T2) - F(T1))


def tmax_eq22(xout, p, lam_in_eq22=None):
    """Root ``Tmax`` of eq. 22 (``u**2`` form): ``int k dT = (1 - sqrt(1 - x_out))^2 dTad/(2 lam)``.

    ``lam_in_eq22`` replaces ``lam`` on the right side only (the defect of a lost averaging factor).
    """
    lam = p["lam"] if lam_in_eq22 is None else lam_in_eq22
    T0 = p["Tinp"] + p["dTad"] * xout
    rhs = (1.0 - math.sqrt(1.0 - xout)) ** 2 * p["dTad"] / (2.0 * lam)
    return brentq(lambda T: int_k(T0, T, p) - rhs, T0 + 1e-9, 3000.0, xtol=1e-13, rtol=1e-15)


def eq22_rhs(xout, p, lam_in_eq22=None):
    """Right side of eq. 22 in K/s, ``(1 - sqrt(1 - x_out))^2 dTad/(2 lam)``."""
    lam = p["lam"] if lam_in_eq22 is None else lam_in_eq22
    return (1.0 - math.sqrt(1.0 - xout)) ** 2 * p["dTad"] / (2.0 * lam)


def eq22_residual(xout, Tmax, p, lam_in_eq22=None):
    """Left side minus right side of eq. 22 for a given ``(x_out, Tmax)`` (K/s)."""
    T0 = p["Tinp"] + p["dTad"] * xout
    return int_k(T0, Tmax, p) - eq22_rhs(xout, p, lam_in_eq22)


def upper_P(p):
    """Unconverted outlet fraction ``P`` of the upper relaxed state at ``p['tauc']`` (scan from the fold down)."""
    g = lambda lp: branch(10.0**lp, p)[1] - p["tauc"]
    lps = np.linspace(-9.0, -0.5, 69)
    vals = [g(v) for v in lps]
    for i in range(len(lps) - 1, 0, -1):
        if vals[i] * vals[i - 1] < 0:
            return 10.0 ** brentq(g, lps[i - 1], lps[i], xtol=1e-14)
    raise RuntimeError("no upper relaxed state")


def three_states(p):
    """The three roots ``P`` of ``tauc(P) = p['tauc']`` (upper, middle, lower) on the irreversible branch."""
    g = lambda lp: branch(10.0**lp, p)[1] - p["tauc"]
    lps = np.linspace(-9.0, -1e-6, 400)
    vals = np.array([g(v) for v in lps])
    out = [10.0 ** brentq(g, lps[i], lps[i + 1], xtol=1e-14) for i in range(len(lps) - 1) if vals[i] * vals[i + 1] < 0]
    return sorted(out)


def TR_limit(p):
    """Long-bed limit ``Tmax`` of eq. 22 with ``x_out = 1`` (exact closed form)."""
    T0 = p["Tinp"] + p["dTad"]
    return brentq(lambda T: int_k(T0, T, p) - p["dTad"] / (2.0 * p["lam"]), T0 + 1e-9, 3000.0, xtol=1e-13, rtol=1e-15)


def eq31_TR(p, m=2.0):
    """Eq. 31 (irreversible, ``x_e = x_out = 1``): the root of the Frank-Kamenetskii estimate of the long-bed ``Tmax``."""

    def f(T):
        Ze = (T - p["Tinp"] - p["dTad"]) * p["E"] / (p["R"] * T**2)
        return math.sqrt(p["E"] / (m * p["R"]) * p["dTad"] / (rate_k(T, p) * (1.0 - math.exp(-Ze))) / p["lam"]) - T

    return brentq(f, p["Tinp"] + p["dTad"] + 1.0, 2000.0, xtol=1e-13, rtol=1e-15)


def fold(p):
    """The relaxed extinction fold: ``(tauc*, x_out*, Tmax*)``, the root of ``d tauc/dP`` by complex step."""

    def dtau(P, h=1e-30):
        return branch(complex(P, h), p)[1].imag / h

    lp = np.linspace(-4.0, -0.2, 60)
    d = [dtau(10.0**v) for v in lp]
    idx = [i for i in range(len(d) - 1) if d[i] < 0 < d[i + 1]]
    if len(idx) != 1:
        raise RuntimeError(f"fold: {len(idx)} sign changes")
    i = idx[0]
    Pst = 10.0 ** brentq(lambda v: dtau(10.0**v), lp[i], lp[i + 1], xtol=1e-14)
    Tm, tc = branch(Pst, p)
    return tc, 1.0 - Pst, Tm


def eq36_tauc(TR, p, xout=1.0):
    """Eq. 36: ``tauc* > 4 lam ((T_R^lim - Tinp)/(dTad x_out) - 1)``, as an equality (s)."""
    return 4.0 * p["lam"] * ((TR - p["Tinp"]) / (p["dTad"] * xout) - 1.0)


def gamma_omega(Tmax, p):
    """Eq. 28 with ``x_e = 1``: the creeping-front speed ``gamma omega`` in tau-units per s-unit."""
    A = p["dTad"] / (Tmax - p["Tinp"])
    return (1.0 - A) / (1.0 - p["eps_over_gamma"] * A)


def eq37_H(Tmax, p, fold_from="exact", tau_fold=None, tau_eq36=None):
    """Eq. 37 in half-cycles ``H = t_c/(2 gamma)``: ``(tauc - tau_R*)/(gamma omega)``.

    ``fold_from`` is ``"exact"`` (the relaxed fold, ``tau_fold``) or ``"eq36"`` (the review's eq. 36, ``tau_eq36``).
    """
    tau_R = tau_fold if fold_from == "exact" else tau_eq36
    return (p["tauc"] - tau_R) / gamma_omega(Tmax, p)


def tf_eq30(p):
    """Front temperature of eq. 30 for the irreversible case (``x_e = 1``, ``eps_g omega`` dropped).

    The root of ``int_{Tinp}^{T_F} lam k(T)/dTad dT = 1`` (K). Eq. 30 reads ``x_e = int lam_ef k /(u^2 (1 - eps_g omega)^2
    c_g rho_g dTad x_e) dT``; ``lam`` is ``lam_ef/(u^2 c_g rho_g)`` and ``eps_g omega`` is below 1e-3 here.
    """
    return brentq(lambda T: int_k(p["Tinp"], T, p) * p["lam"] / p["dTad"] - 1.0, p["Tinp"] + 1.0, 2000.0, xtol=1e-12)


def tf_eq33(p):
    """Front temperature of eq. 33 for the irreversible case (``x_e = 1``, effectiveness factor 1): the root of
    ``T_F = sqrt(E dTad/(R k(T_F) lam))`` (K)."""
    return brentq(lambda T: math.sqrt(p["E"] * p["dTad"] / (p["R"] * rate_k(T, p) * p["lam"])) - T,
                  p["Tinp"] + 1.0, 2000.0, xtol=1e-12)


def band_moves(p):
    """``Tmax`` moves of the upper state when one printed caption value is raised by half a unit of its last digit.

    The steps are those of the printed caption of Fig. 6 (E 84 kJ/mol: 0.5 kJ/mol, dTad 100 C: 0.5 C, lam 0.166 s:
    0.0005 s, k0 3.13e6 1/s: 0.005e6 1/s), added to the values in ``p``. For other values of the four constants the
    result is the move for those same steps, not the precision of a printed value.
    Returns ``{"E": ..., "dTad": ..., "lam": ..., "k0": ...}`` in K.
    """
    base = branch(upper_P(p), p)[0]
    out = {}
    for name, key, step in (("E", "E", 0.5e3), ("dTad", "dTad", 0.5), ("lam", "lam", 0.0005), ("k0", "k0", 0.005e6)):
        q = {**p, key: p[key] + step}
        out[name] = branch(upper_P(q), q)[0] - base
    return out


def bl_K():
    """Boundary-layer constant ``K = (4 sqrt(2)/pi^(5/2)) (1 - 2^(-5/2)) zeta(5/2)`` (page derivation, G20)."""
    return 4.0 * math.sqrt(2.0) / math.pi**2.5 * (1.0 - 2.0**-2.5) * zeta(2.5)


# -------------------------------------------------------------------------------- reversible caption (marched)
def peak(xout, p, rtol=RTOL_ODE):
    """March from ``tau = 0`` (``T(0) = Tinp + dTad x_out``, ``lam T'(0) = dTad x_out/2``) to the temperature peak.

    Returns ``(2 tau_peak, Tpeak, x_f - x_b)`` or ``None`` if the temperature runs away first. By the integral
    ``lam T' = (dTad/2)(x_b - x_f)`` the peak is where ``x_f = x_b``, the symmetric state of a bed of length
    ``2 tau_peak``, so ``2 tau_peak = tauc`` fixes ``x_out``.
    """

    def f(t, z):
        T, dT, xf, xb = z
        kf, kb = rate_k(T, p), rate_km(T, p)
        wf, wb = kf * (1 - xf) - kb * xf, kf * (1 - xb) - kb * xb
        return [dT, -(p["dTad"] / 2.0) * (wf + wb) / p["lam"], wf, -wb]

    pk = lambda t, z: z[1]
    pk.terminal, pk.direction = True, -1
    run = lambda t, z: z[0] - 1500.0
    run.terminal = True
    z0 = [p["Tinp"] + p["dTad"] * xout, p["dTad"] * xout / (2.0 * p["lam"]), 0.0, xout]
    sol = solve_ivp(f, [0.0, 20.0], z0, method="DOP853", rtol=rtol, atol=1e-14, events=[pk, run])
    if len(sol.t_events[0]) == 0:
        return None
    z = sol.y_events[0][0]
    return 2.0 * sol.t_events[0][0], z[0], z[2] - z[3]


def rev_states(p):
    """The three reversible relaxed states ``[(x_out, Tmax), ...]``, lower to upper, by scanning ``x_out``."""

    def g(x):
        r = peak(x, p)
        return np.nan if r is None else r[0] - p["tauc"]

    xs = np.concatenate([np.linspace(1e-4, 0.02, 30), np.linspace(0.02, 0.85, 120)[1:], np.linspace(0.85, 0.93, 400)[1:]])
    gv = np.array([g(v) for v in xs])
    roots = [brentq(g, xs[i], xs[i + 1], xtol=1e-15, rtol=1e-15) for i in range(len(xs) - 1)
             if np.isfinite(gv[i]) and np.isfinite(gv[i + 1]) and gv[i] * gv[i + 1] < 0]
    if len(roots) != 3:
        raise RuntimeError(f"rev_states: {len(roots)} roots")
    return [(x, peak(x, p)[1]) for x in roots]


def all_rows(p_caption, rev=True):
    """Every check-value row of ``data/check_values.csv`` computed by this module (a dict ``name -> value``).

    ``p_caption`` is the reversible printed caption; the irreversible case of eq. 22 is derived from it. ``rev=False``
    leaves out the three marched reversible states (the 9 rows ``rev_*``).
    """
    pi = irreversible(p_caption)
    out = {}
    P_up = upper_P(pi)
    Tm, _ = branch(P_up, pi)
    x_up = 1.0 - P_up
    out["irr_upper_xout"] = x_up
    out["irr_upper_unconverted"] = P_up
    out["irr_upper_Tmax_K"] = Tm
    out["irr_upper_Tmax_minus_Tinp_K"] = Tm - pi["Tinp"]
    out["irr_upper_trapping_ratio"] = (Tm - pi["Tinp"]) / pi["dTad"]
    out["irr_upper_Tend_K"] = pi["Tinp"] + pi["dTad"] * x_up
    out["irr_eq22_rhs_K_per_s"] = eq22_rhs(x_up, pi)
    Ps = three_states(pi)
    for name, Pv in (("irr_middle", Ps[1]), ("irr_lower", Ps[2])):
        out[f"{name}_xout"] = 1.0 - Pv
        out[f"{name}_Tmax_K"] = branch(Pv, pi)[0]
    Tlim = TR_limit(pi)
    out["irr_TRlim_exact_K"] = Tlim
    T31 = eq31_TR(pi)
    out["eq31_TRlim_K"] = T31
    out["eq31_minus_exact_K"] = T31 - Tlim
    out["eq31_m1_TRlim_K"] = eq31_TR(pi, m=1.0)
    tc_f, x_f, Tm_f = fold(pi)
    out["irr_fold_tauc_s"] = tc_f
    out["irr_fold_xout"] = x_f
    out["irr_fold_Tmax_K"] = Tm_f
    out["eq36_tauc_exactTR_s"] = eq36_tauc(Tlim, pi)
    out["eq36_tauc_eq31TR_s"] = eq36_tauc(T31, pi)
    out["eq36_tauc_foldxout_s"] = eq36_tauc(Tm_f, pi, xout=x_f)
    mv = band_moves(pi)
    for name, v in mv.items():
        out[f"band_dTmax_{name}_K"] = v
    out["band_K"] = max(abs(v) for v in mv.values())
    out["eq28_gamma_omega"] = gamma_omega(Tm, pi)
    out["eq37_H_ext_s"] = eq37_H(Tm, pi, tau_fold=tc_f)
    out["p19_H_ext_s"] = pi["tauc"] / gamma_omega(Tm, pi)
    out["p24_rule_H_upper_s"] = pi["tauc"]
    out["eq40_tau_s_over_gamma_s"] = pi["tauc"] ** 2 / pi["lam"]
    K = bl_K()
    out["bl_K"] = K
    out["bl_end_deficit_coeff_K_per_sqrt_s"] = pi["dTad"] * x_up * 0.5 * K / math.sqrt(pi["lam"])
    if rev:
        for name, (xv, Tv) in zip(("rev_lower", "rev_middle", "rev_upper"), rev_states(p_caption)):
            out[f"{name}_xout"] = xv
            out[f"{name}_Tmax_K"] = Tv
    return out

"""Second routes for page D3.2 (numpy and scipy; pymrm only for ``find_roots`` through ``model.py``).

Routes that share nothing with ``model.py``'s algebra where it matters: Eqs 2 and 6 to 8 transcribed again with
complex-capable arithmetic (complex-step derivatives of ln Ka, ln gamma_i and V3 instead of the analytic D3, D4,
D11), the equilibrium on the logarithmic form (brentq), the cold shot by explicit species flows, the bed integral
by ``scipy.integrate.quad`` and by a ``solve_ivp`` march in bed volume, the Figure 2 noses by a bounded
maximisation along each contour, and the pellet by shooting from the centre (DOP853, series start, brentq on the
centre value). They share the printed constants (the dictionary ``const`` of page C2.3), the rate-law structure
of Eq 1 and Eq 29 of the pellet (through the setup object that page C2.3 builds); the solvers are different.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar

import model as D

__all__ = ["ka", "gammas", "v3", "dlnka_cs", "dh0_half_cs", "dlngamma_cs", "dh_real_cs", "dtad_cs", "eta_eq_log_form",
           "tm_general", "tm_ideal_gas_ratio", "nose_by_contour", "mix_explicit", "quench_s_explicit", "bed_exit_log",
           "converter_log", "bed_integral_quad", "bed_integral_march", "xi_shooting", "bed_integral_shooting",
           "halfunit_bound_I39", "half_unit", "pmap", "lean_rate", "xi_first_order_sphere", "thiele_sphere", "check_rows"]

LBMOL_FT3_PER_KMOL_M3 = 0.028316846592 / 0.45359237      # exact definitions of ft and lb


# ------------------------------------------------------------------ a second transcription of Eqs 1, 2, 6 to 8, 18
def ka(T, c):
    """Eq 2 (complex-capable)."""
    return 10.0 ** (c["eq2_c_logT"] * np.log10(T) + c["eq2_c_T"] * T + c["eq2_c_T2"] * T**2 + c["eq2_c_invT"] / T
                    + c["eq2_c_0"])


def gammas(T, P, c):
    """Eqs 6 to 8 (complex-capable in T)."""
    g1 = c["eq7_c0"] + c["eq7_cT"] * T + c["eq7_cP"] * P + c["eq7_cT2"] * T**2 + c["eq7_cP2"] * P**2
    g3 = c["eq8_c0"] + c["eq8_cT"] * T + c["eq8_cP"] * P + c["eq8_cT2"] * T**2 + c["eq8_cP2"] * P**2
    ln2 = (np.exp(c["eq6_a1"] * T ** c["eq6_a2"] + c["eq6_a3"]) * P
           - np.exp(c["eq6_b1"] * T ** c["eq6_b2"] - c["eq6_b3"]) * P**2
           + c["eq6_c0"] * np.exp(c["eq6_c1"] * T - c["eq6_c2"]) * (math.exp(-P / c["eq6_c0"]) - 1.0))
    if c.get("ideal_gas", False):
        return 1.0 + 0.0 * T, 1.0 + 0.0 * T, 1.0 + 0.0 * T
    return g1, np.exp(ln2), g3


def v3(T, P, x, c):
    """Eq 1 (alpha from ``c``), kmol NH3/(m3 bed h), complex-capable in T; ``x = (X_N2, X_H2, X_NH3)``."""
    g1, g2, g3 = gammas(T, P, c)
    a1, a2, a3 = x[0] * g1 * P, x[1] * g2 * P, x[2] * g3 * P
    al = c["alpha"]
    k = c["eq18_H"] * np.exp(-c["eq18_E"] / (c["eq18_R"] * T))
    return 2.0 * k * (ka(T, c) ** 2 * a1 * (a2**3 / a3**2) ** al - (a3**2 / a2**3) ** (1.0 - al))


def _cs(f, T, h=1e-30):
    return float(np.imag(f(T + 1j * h)) / h)


# ------------------------------------------------------------------ heats by complex step (route 2 of D3, D4)
def dlnka_cs(T, c):
    return _cs(lambda t: np.log(ka(t, c)), T)


def dh0_half_cs(T, c):
    return c["eq18_R"] * T**2 * dlnka_cs(T, c)


def dlngamma_cs(T, P, c):
    return tuple(_cs(lambda t, i=i: np.log(gammas(t, P, c)[i]), T) for i in range(3))


def dh_real_cs(T, P, c):
    g1, g2, g3 = dlngamma_cs(T, P, c)
    return 2.0 * dh0_half_cs(T, c) - c["eq18_R"] * T**2 * (-g1 - 3.0 * g2 + 2.0 * g3)


def dtad_cs(P, c, design=None):
    d = D.DESIGN if design is None else design
    return d["x1_ref"] * (-dh_real_cs(d["T_ref"], P, c)) / d["cp"]


# ------------------------------------------------------------------ equilibrium and the maximum-rate locus
def eta_eq_log_form(T, P, c, x_of_eta):
    """Equilibrium conversion from ``2 ln a3 - ln a1 - 3 ln a2 - 2 ln Ka = 0`` (brentq), not from the rate."""
    g1, g2, g3 = (float(g) for g in gammas(T, P, c))
    K = float(ka(T, c))

    def h(e):
        x1, x2, x3 = x_of_eta(e)
        return (2 * math.log(x3 * g3 * P) - math.log(x1 * g1 * P) - 3 * math.log(x2 * g2 * P) - 2 * math.log(K))
    return brentq(h, 1e-9, 1 - 1e-9, xtol=1e-15, rtol=1e-15)


def tm_general(P, eta, x_of_eta, c, lo=450.0):
    """Temperature of the maximum of V3 at fixed composition: sign change of the complex-step ``dV3/dT`` (brentq).

    The scan covers ``[lo, T_eq]``; exactly one sign change or ``RuntimeError``."""
    x = x_of_eta(eta)
    hi = eta_eq_log_form_for(x_of_eta, eta, P, c)
    Ts = np.linspace(lo, hi, 400)
    d = np.array([_cs(lambda t: v3(t, P, x, c), T) for T in Ts])
    k = np.nonzero(np.sign(d[:-1]) != np.sign(d[1:]))[0]
    if len(k) != 1:
        raise RuntimeError(f"tm_general: {len(k)} sign changes")
    return brentq(lambda T: _cs(lambda t: v3(t, P, x, c), T), Ts[k[0]], Ts[k[0] + 1], xtol=1e-12, rtol=1e-15)


def eta_eq_log_form_for(x_of_eta, eta, P, c):
    """The temperature at which this composition (conversion ``eta``) is at equilibrium: V3 = 0 (brentq)."""
    x = x_of_eta(eta)
    return brentq(lambda T: float(np.real(v3(T, P, x, c))), 500.0, 1200.0, xtol=1e-12, rtol=1e-15)


def tm_ideal_gas_ratio(c):
    """Ideal-gas limit of D11 as a function of T: ``E/(E + 2 dH0_half)`` (dH0 by complex step)."""
    return lambda T: c["eq19_E"] / (c["eq19_E"] + 2.0 * dh0_half_cs(T, c))


def nose_by_contour(level_kmol, P, x_of_eta, c, T_lo=560.0, T_hi=800.0):
    """Maximum conversion on the contour ``V3(T, eta) = level`` (kmol/(m3 h)): the contour ``eta(T)`` by brentq,
    its maximum over T by a bounded maximisation refined from a scan of the whole window."""
    def eta_of_T(T):
        return brentq(lambda e: float(np.real(v3(T, P, x_of_eta(e), c))) - level, 1e-6, 0.9, xtol=1e-15, rtol=1e-15)

    Ts = np.linspace(T_lo, T_hi, 121)
    ys = []
    for T in Ts:
        try:
            ys.append(eta_of_T(T))
        except ValueError:
            ys.append(-np.inf)
    ys = np.array(ys)
    i = int(np.nanargmax(ys))
    if i in (0, len(Ts) - 1):
        raise RuntimeError("nose_by_contour: the maximum lies at the window end")
    r = minimize_scalar(lambda T: -eta_of_T(T), bounds=(Ts[i - 1], Ts[i + 1]), method="bounded",
                        options={"xatol": 1e-8})
    return float(-r.fun), float(r.x)


# ------------------------------------------------------------------ the cold shot by explicit species flows (D7)
def mix_explicit(streams, feed_ref, cp):
    """Mix reference-line streams ``(basis, T, eta)`` by species flows (N2, H2, NH3, inerts per reference-basis mole).

    ``feed_ref = (x1, x2, x4)`` of the reference mixture. Returns ``(eta, T, eta_from_H2, eta_from_NH3)`` of the
    mixture: eta from the N2 flow, checked against the H2 and NH3 flows; T from the enthalpy flow with the
    constant ``cp`` per basis mole."""
    x1, x2, x4 = feed_ref
    n_n2 = sum(b * x1 * (1.0 - e) for b, _, e in streams)
    n_h2 = sum(b * (x2 - 3.0 * x1 * e) for b, _, e in streams)
    n_nh3 = sum(b * 2.0 * x1 * e for b, _, e in streams)
    basis = sum(b for b, _, _ in streams)
    T = sum(b * T_ for b, T_, _ in streams) / basis
    return 1.0 - n_n2 / (x1 * basis), T, (x2 - n_h2 / basis) / (3.0 * x1), n_nh3 / (2.0 * x1 * basis)


def quench_s_explicit(T_out, eta_out, T_in, T_q, eta_q, feed_ref, cp):
    """The cold-shot fraction that returns the mixture to ``T_in``, by brentq on the species-flow mix; also the
    mixture's eta from N2, H2 and NH3."""
    def Tmix(s):
        return mix_explicit([(1.0 - s, T_out, eta_out), (s, T_q, eta_q)], feed_ref, cp)[1] - T_in
    s = brentq(Tmix, 0.0, 1.0, xtol=1e-15, rtol=1e-15)
    eta, T, e_h2, e_nh3 = mix_explicit([(1.0 - s, T_out, eta_out), (s, T_q, eta_q)], feed_ref, cp)
    return s, eta, T, e_h2, e_nh3


# ------------------------------------------------------------------ bed exits and bed integrals
def bed_exit_log(eta_in, T_in, dtad, P, c, x_of_eta, frac, T_cap):
    """The bed exit on the logarithmic equilibrium (brentq): eta_out and T_out."""
    eta_T = eta_in + (T_cap - T_in) / dtad

    def g(e):
        return e - frac * eta_eq_log_form(T_in + dtad * (e - eta_in), P, c, x_of_eta)
    if g(eta_T) <= 0.0:
        return eta_T, T_cap
    e = brentq(g, eta_in, eta_T, xtol=1e-15, rtol=1e-15)
    return e, T_in + dtad * (e - eta_in)


def converter_log(kind, eta_feed, P, c, x_of_eta, design=None):
    """The converter with this module's thermodynamics (complex-step heats, log-form equilibrium, species-flow mix):
    list of ``(eta_in, eta_out, T_out, s)``."""
    d = D.DESIGN if design is None else design
    dtad = dtad_cs(P, c, d)
    feed_ref = (d["x1_ref"], 3.0 * d["x1_ref"], 1.0 - 4.0 * d["x1_ref"])
    out, eta_in = [], eta_feed
    for k in range(d["n_beds"]):
        e_out, T_out = bed_exit_log(eta_in, d["T_in"], dtad, P, c, x_of_eta, d["exit_frac"], d["T_cap"])
        s = float("nan")
        eta_next = e_out
        if k < d["n_beds"] - 1 and kind == "quench":
            s, eta_next, _, _, _ = quench_s_explicit(T_out, e_out, d["T_in"], d["T_q"], eta_feed, feed_ref, d["cp"])
        out.append((eta_in, e_out, T_out, s))
        eta_in = eta_next
    return out


def bed_integral_quad(v3_fn, xi_fn, eta_in, T_in, dtad, eta_out):
    """``int 2 d eta/(V3 xi)`` by ``scipy.integrate.quad`` (adaptive, tight tolerances)."""
    f = lambda e: 2.0 / (v3_fn(T_in + dtad * (e - eta_in), e) * xi_fn(T_in + dtad * (e - eta_in), e))
    val, err = quad(f, eta_in, eta_out, epsabs=0.0, epsrel=1e-13, limit=200)
    return val


def bed_integral_march(v3_fn, xi_fn, eta_in, T_in, dtad, eta_out):
    """The bed volume per unit N2 flow by a ``solve_ivp`` march in volume W: ``d eta/dW = V3 xi / 2`` (Eqs 14, 15 with
    Eq 40) until ``eta = eta_out`` (terminal event); W at the event is ``I``."""
    def rhs(W, y):
        T = T_in + dtad * (y[0] - eta_in)
        return [0.5 * v3_fn(T, y[0]) * xi_fn(T, y[0])]

    def ev(W, y):
        return y[0] - eta_out
    ev.terminal, ev.direction = True, 1
    sol = solve_ivp(rhs, (0.0, 1.0), [eta_in], method="DOP853", rtol=1e-13, atol=1e-15, events=ev)
    if sol.status != 1 or len(sol.t_events[0]) != 1:
        raise RuntimeError(f"march did not reach eta_out: {sol.message}")
    return float(sol.t_events[0][0])


# ------------------------------------------------------------------ the pellet by shooting (second route of C2.3's FV solve)
def lean_rate(setup, c):
    """The setup's rate ``f(u)`` (mol/(m3 pellet s)) with the temperature-only factors (Ka^2, k, gamma_i P) computed once
    (this module's Eq 1 transcription on the setup's composition ``X_i(u)`` of Eq 29); the mapping factor is taken from the
    setup at the surface state and the two are checked equal there. Complex ``u`` is allowed."""
    T, P = setup.T_K, setup.P_atm
    g1, g2, g3 = (float(g) for g in gammas(T, P, c))
    k2 = 2.0 * c["eq18_H"] * math.exp(-c["eq18_E"] / (c["eq18_R"] * T))
    K2, al = float(ka(T, c)) ** 2, c["alpha"]
    gp = (g1 * P, g2 * P, g3 * P)

    def raw(u):
        x1, x2, x3 = setup.composition(u)
        a1, a2, a3 = x1 * gp[0], x2 * gp[1], x3 * gp[2]
        return k2 * (K2 * a1 * (a2**3 / a3**2) ** al - (a3**2 / a2**3) ** (1.0 - al))
    conv = float(setup.rate_u(setup.u_s)) / float(raw(setup.u_s))
    um = 0.5 * (setup.u_s + setup.u_eq) if np.isfinite(setup.u_eq) else setup.u_s
    if abs(float(setup.rate_u(um)) / (conv * float(raw(um))) - 1.0) > 1e-9:
        raise RuntimeError("lean_rate disagrees with the setup's rate")
    return lambda u: conv * raw(u)


def _dF(rate, u, h=1e-30):
    return (rate(u + 1j * h)).imag / h


def _shoot(setup, rate, w0, rtol, rho0):
    u0 = setup.u_s + w0
    a = -setup.Lam * float(rate(u0)) / 6.0
    b = -setup.Lam * float(_dF(rate, u0)) * a / 20.0
    y0 = [w0 + a * rho0**2 + b * rho0**4, 2 * a * rho0 + 4 * b * rho0**3]

    def rhs(rho, y):
        return [y[1], -setup.Lam * float(rate(setup.u_s + y[0])) - 2.0 * y[1] / rho]

    def low(rho, y):
        return y[0] + 0.5 * setup.u_s
    low.terminal, low.direction = True, -1
    sol = solve_ivp(rhs, (rho0, 1.0), y0, method="DOP853", rtol=rtol, atol=max(abs(w0), 1e-300) * rtol * 1e-2,
                    events=low)
    if sol.status == 1:
        return -0.5 * setup.u_s * (2.0 - sol.t[-1]), float("nan")
    if sol.status != 0:
        raise RuntimeError(f"shooting integration failed: {sol.message}")
    return sol.y[0, -1], sol.y[1, -1]


def xi_shooting(setup, c, rtol=1e-13, rho0=1e-4, w0_guess=None, bracket=1e-5, xtol_rel=1e-15):
    """Effectiveness factor of the mapped pellet by shooting from the centre; brentq on the centre value
    (a narrow bracket around ``w0_guess`` when given and when it encloses the root)."""
    rate = lean_rate(setup, c)
    wmax = setup.u_eq - setup.u_s
    lo, hi = 1e-14 * wmax, wmax * (1 - 1e-14)
    f = lambda w: _shoot(setup, rate, w, rtol, rho0)[0]
    if w0_guess is not None:
        a, b = w0_guess * (1 - bracket), w0_guess * (1 + bracket)
        try:
            fa, fb = f(a), f(b)
            if np.isfinite(fa) and np.isfinite(fb) and fa * fb < 0:
                lo, hi = a, b
        except RuntimeError:
            pass
    w0 = brentq(f, lo, hi, xtol=xtol_rel * 1e-2 * wmax, rtol=max(xtol_rel, 4.5e-16))
    dwdrho = _shoot(setup, rate, w0, rtol, rho0)[1]
    return 3.0 * (-dwdrho) / (setup.Lam * setup.f_s), w0


def bed_integral_shooting(setup_fn, c, v3_fn, eta_in, T_in, dtad, eta_out, n_panels=3, n_gl=16, rtol=1e-10, factor=2.0,
                          xtol_rel=1e-11, bracket=1e-2):
    """``I`` with the pellet at every Gauss-Legendre node by shooting. ``setup_fn(T, eta)`` returns the mapped pellet."""
    eta, w = D.bed_nodes(eta_in, eta_out, n_panels, n_gl)
    T = D.adiabatic_line(eta, eta_in, T_in, dtad)
    total, w0 = 0.0, None
    for e, t, wt in zip(eta, T, w):
        xi, w0 = xi_shooting(setup_fn(t, e), c, rtol=rtol, w0_guess=w0, bracket=bracket, xtol_rel=xtol_rel)
        total += wt * factor / (v3_fn(t, e) * xi)
    return float(total)


# ------------------------------------------------------------------ printed precision of Table I (D14)
def half_unit(text):
    """Half a unit of the last printed digit of a Table I string."""
    s = text.strip().replace(" ", "")
    exp = 0
    if "e" in s.lower():
        s, e = s.lower().split("e")
        exp = int(e)
    dec = len(s.split(".")[1]) if "." in s else 0
    return 0.5 * 10.0 ** (exp - dec)


def halfunit_bound_I39(v3_fn, eta_in, T_in, dtad, eta_out, table_str, P, n_panels=3, n_gl=16):
    """``int 2 h/(V3 xi39^2) d eta`` with ``h`` the Table I half-unit bound of Eq 39 at each node (cal. as D14)."""
    row = table_str[table_str["pressure_atm"].astype(int) == int(P)].iloc[0]
    b = [float(row[f"b{k}"]) for k in range(7)]
    hu = [half_unit(row[f"b{k}"]) for k in range(7)]
    eta, w = D.bed_nodes(eta_in, eta_out, n_panels, n_gl)
    T = D.adiabatic_line(eta, eta_in, T_in, dtad)
    xi39 = b[0] + b[1] * T + b[2] * eta + b[3] * T**2 + b[4] * eta**2 + b[5] * T**3 + b[6] * eta**3
    h = hu[0] + hu[1] * T + hu[2] * eta + hu[3] * T**2 + hu[4] * eta**2 + hu[5] * T**3 + hu[6] * eta**3
    return float(np.sum(w * 2.0 * h / (v3_fn(T, eta) * xi39**2)))


# ------------------------------------------------------------------ first-order sphere (V4)
def thiele_sphere(phi):
    """First-order sphere ``3 (phi coth phi - 1)/phi^2``."""
    return 3.0 * (phi / math.tanh(phi) - 1.0) / phi**2


def xi_first_order_sphere(phi):
    return thiele_sphere(phi)


# ------------------------------------------------------------------ a fork pool for independent jobs
_JOBS = []


def _run_job(i):
    return _JOBS[i]()


def pmap(thunks, processes=None):
    """Run zero-argument callables, in forked worker processes when several cores exist (results in order, identical
    to a serial run: every job is independent and deterministic), otherwise serially."""
    import multiprocessing as mp
    import os
    n = min(len(thunks), processes or (os.cpu_count() or 1), 12)
    if n < 2 or "fork" not in mp.get_all_start_methods():
        return [t() for t in thunks]
    _JOBS[:] = list(thunks)
    try:
        with mp.get_context("fork").Pool(n) as pool:
            return pool.map(_run_job, range(len(thunks)), chunksize=1)
    finally:
        _JOBS.clear()


# ------------------------------------------------------------------ the page's functions at the check conditions
def check_rows(C, c, table, table_str, setup_fn, eq39, readings):
    """Every row of ``data/check_values.csv``, by the page's functions (model.py and page C2.3's callables) and, for
    the pellet, by this module's shooting route.

    Parameters
    ----------
    C : module
        Page C2.3's ``model``.
    c : dict
        ``C.CONSTANTS``.
    setup_fn : callable
        ``setup_fn(T, P, eta, reading)`` the mapped pellet of reading ``reading``.
    eq39 : callable
        ``eq39(T, eta, P)``.
    readings : dict
        ``{"A2aA3a": reading, ...}``.
    """
    rows = {}
    d = D.DESIGN
    T0, P0 = 723.15, 150.0
    rows["R1_dlnKa_dT_T723"] = float(D.dlnka_dT(T0, c))
    rows["R1_dH0_half_T723_cal_mol"] = float(D.dh0_half_cal(T0, c))
    g = D.dlngamma_dT(T0, P0, c)
    for nm, v in zip(("N2", "H2", "NH3"), g):
        rows[f"R1_dlngamma_dT_{nm}_TC"] = float(v)
    dh = float(D.dh_real_full_cal(T0, P0, c))
    rows["R1_dH_real_full_TC_cal_molN2"] = dh
    rows["R1_dH_LR_correction_full_TC_cal_molN2"] = dh - 2.0 * float(D.dh0_half_cal(T0, c))
    for P in (150, 225, 300):
        rows[f"R1_DTad_P{P}_K_per_unit_eta"] = float(D.adiabatic_rise(float(P), c))
    rows["R1_eta_in_x3_0p025"] = float(D.eta_from_x3(d["x_nh3_in"]))
    # R2
    ka_fn = lambda T: float(C.ka_gillespie_beattie(T, c))
    fug = lambda T, P: tuple(float(v) for v in C.fugacity_coefficients(T, P, c))
    mf = lambda e: tuple(float(v) for v in C.mole_fractions(e))
    eq_fn = lambda T, P: float(C.equilibrium_conversion(T, P))
    rows["R2_Teq_eta0p2_P150_K"] = eta_eq_log_form_for(lambda e: mf(e), 0.2, 150.0, c)
    Tm = D.max_rate_temperature(0.2, 150.0, mf, ka_fn, lambda T, P: fug(T, 150.0), c)
    rows["R2_Tm_eta0p2_P150_K"] = Tm
    rows["R2_Ka2_over_Q_at_Tm_eta0p2_P150"] = D.max_rate_ratio(Tm, 150.0, mf(0.2), ka_fn, lambda T, P: fug(T, 150.0), c)
    rows["R2_Ebstar_at_Tm_eta0p2_P150_cal_mol"] = D.locus_target(Tm, 150.0, c)[1]
    rows["R2_approach_Teq_minus_Tm_eta0p2_P150_K"] = rows["R2_Teq_eta0p2_P150_K"] - Tm
    for P in (150, 225, 300):
        for e, tag in ((0.25, "0p25"), (0.3, "0p3")):
            rows[f"R2_Tm_eta{tag}_P{P}_K"] = D.max_rate_temperature(e, float(P), mf, ka_fn,
                                                                      lambda T, PP, P=P: fug(T, float(P)), c)
    ideal = dict(c, ideal_gas=True)
    ig_fug = lambda T, P: (1.0, 1.0, 1.0)
    Tm_ig = D.max_rate_temperature(0.2, 150.0, mf, ka_fn, ig_fug, ideal)
    rows["R2_Tm_ideal_gas_eta0p2_P150_K"] = Tm_ig
    rows["R2_Ka2_over_Q_ideal_at_Tm"] = D.max_rate_ratio(Tm_ig, 150.0, mf(0.2), ka_fn, ig_fug, ideal)
    sf = lambda e: tuple(float(v) for v in C.mole_fractions(e, C.STOICH_FEED))
    for lvl, tag in ((0.1, "0p1"), (0.5, "0p5"), (1.0, "1p0"), (3.0, "3p0"), (10.0, "10p0")):
        en, Tn = D.locus_nose(lvl / LBMOL_FT3_PER_KMOL_M3, 150.0, sf, ka_fn, lambda T, P: fug(T, 150.0),
                              lambda T, e: float(C.rate_nh3(T, 150.0, *C.mole_fractions(e, C.STOICH_FEED), const=c)), c)
        rows[f"R2_nose_eta_V3_{tag}_lbmol"] = en
        rows[f"R2_nose_T_V3_{tag}_K"] = Tn
    # R3 converters
    for kind, K in (("quench", "Q"), ("intercooled", "I")):
        for P in (150, 225, 300):
            beds = D.converter(kind, rows["R1_eta_in_x3_0p025"], float(P), lambda T, P=P: eq_fn(T, float(P)), c)
            for b in beds:
                tag = f"{K}{P}_b{b['bed']}"
                rows[f"R3_eta_out_{tag}"] = b["eta_out"]
                rows[f"R3_T_out_{tag}_K"] = b["T_out"]
                if K == "Q" and b["bed"] < 4:
                    rows[f"R3_quench_s_{tag}"] = b["s"]
                    rows[f"R3_flow_frac_{tag}"] = b["flow"]
                if K == "I" and b["bed"] == 1:
                    continue
                v3_fn = lambda T, e, P=P: np.real(C.rate_nh3(T, float(P), *C.mole_fractions(e), const=c))
                one = lambda T, e: 1.0 + 0.0 * e
                e39 = lambda T, e, P=P: eq39(T, e, P)
                dtad = b["dtad"]
                rows[f"R3_I_fine_{tag}_m3h_per_kmolN2"] = D.bed_integral(v3_fn, one, b["eta_in"], b["T_in"], dtad, b["eta_out"], 6, 16)
                rows[f"R3_I_eq39_{tag}_m3h_per_kmolN2"] = D.bed_integral(v3_fn, e39, b["eta_in"], b["T_in"], dtad, b["eta_out"], 6, 16)
    # R4: Eq 39 along the I150 b4 line, its printed-precision bound, and the pellet rows by shooting
    tasks = []
    for kind, K in (("quench", "Q"), ("intercooled", "I")):
        for P in (150, 225):
            beds = D.converter(kind, rows["R1_eta_in_x3_0p025"], float(P), lambda T, P=P: eq_fn(T, float(P)), c)
            for b in beds:
                tag = f"{K}{P}_b{b['bed']}"
                v3_fn = lambda T, e, P=P: np.real(C.rate_nh3(T, float(P), *C.mole_fractions(e), const=c))
                if tag == "I150_b4":
                    row = D.table_row(table, P)
                    rows["R4_xi39_exit_I150_b4"] = float(D.xi39_along_line(b["eta_out"], b["eta_in"], b["T_in"], b["dtad"], row))
                    I39 = rows[f"R3_I_eq39_{tag}_m3h_per_kmolN2"]
                    rows["R4_I_eq39_halfunit_rel_bound_I150_b4"] = halfunit_bound_I39(
                        v3_fn, b["eta_in"], b["T_in"], b["dtad"], b["eta_out"], table_str, P) / I39
                if tag not in PELLET_BEDS:
                    continue
                tasks.append((tag, P, b, v3_fn))
    thunks = [(lambda P=P, b=b, v3_fn=v3_fn, rd=rd: bed_integral_shooting(
        lambda T, e: setup_fn(T, float(P), e, rd), c, v3_fn, b["eta_in"], b["T_in"], b["dtad"], b["eta_out"]))
        for (tag, P, b, v3_fn) in tasks for rd in readings.values()]
    vals = iter(pmap(thunks))
    for (tag, P, b, v3_fn) in tasks:
        Ish = {rname: next(vals) for rname in readings}
        for rname in readings:
            rows[f"R3_I_pellet_{rname}_{tag}_m3h_per_kmolN2"] = Ish[rname]
        if tag in DIST_BEDS:
            I39 = D.bed_integral(v3_fn, lambda T, e, P=P: eq39(T, e, P), b["eta_in"], b["T_in"], b["dtad"], b["eta_out"])
            rows[f"R4_dist_eq39_band_{tag}"] = D.band_distance(I39, list(Ish.values()))
    return rows


PELLET_BEDS = ("Q150_b1", "Q150_b2", "Q150_b3", "Q150_b4", "I150_b2", "I150_b3", "I150_b4", "I225_b3", "I225_b4")
DIST_BEDS = ("Q150_b1", "I150_b3", "I150_b4", "I225_b3", "I225_b4")

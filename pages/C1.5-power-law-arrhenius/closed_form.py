"""Closed forms, fits and statistics for page C1.5 (power-law + Arrhenius, a baseline empirical fit).

numpy and scipy only. Every function is a port of the equations of Levenspiel (1999, Ch. 2 and 3) and
Rawlings and Ekerdt (2025, Ch. 5 and 9) as listed on the page; the check values of ``data/check_values.csv``
come from a separate script and catch transcription errors.

Units: C in mol/L, t in s, k for order n in L^(n-1) mol^(1-n) s^-1, E in J/mol (Rawlings and Ekerdt's E is
E/R in K), R = 8.314462618 J/(mol K) unless a function says 8.314 (the value Levenspiel's own arithmetic
uses) and T(K) = theta(C) + 273.15.

Every reading the page could get wrong is a field of :class:`Cfg`, so that each row of the break table is the
same study with one field changed.
"""
import itertools
import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, fsolve, least_squares, minimize_scalar

R_GAS = 8.314462618
R_BOOK = 8.314
T0C = 273.15
LN2 = math.log(2.0)
Z95 = float(stats.norm.ppf(0.975))
SIG_ROUND = 0.5 / math.sqrt(3.0)       # uniform rounding to integers, mol/L (Example 3.1)
LEVELS = tuple(15 * 2 ** i for i in range(6))      # residence-time cells of the FV ladder
T_PRINT = (20.0, 40.0, 60.0, 120.0, 180.0, 300.0)  # printed times of Example 3.1, s


@dataclass(frozen=True)
class Cfg:
    """One reading of every convention; the defaults are the page's."""

    t_off_tab: float = T0C          # Celsius offset in the Table 2.1 and Example 2.3 rows
    t_off_arr: float = T0C          # Celsius offset in the Arrhenius fits of Problems 2.11 and 2.13
    rule: str = "geo"               # doubling rule of the Table 2.1 cells: "geo" or "arith"
    hu_scale: float = 1.0           # half-unit scale (1: half of the last printed digit)
    factor: float = 2.0             # rate ratio of "doubling"
    ex23_t1_s: float = 1800.0       # Example 2.3, t1 = 30 min in s
    c0: float = 10.0                # C_A0 of the batch, mol/L
    t0_counted: bool = False        # t = 0 counted as a reading with C_A0 fixed
    dof_n: bool = False             # s^2 = RSS/n instead of RSS/(n - p)
    centre: str = "decorrelating"   # "decorrelating" or "mean" (centre at the mean abscissa)
    box_marginal: bool = False      # 1.96 sigma instead of the box of the joint ellipse
    diff_log10_as_ln: bool = False  # intercept of the log10 line read as a natural log
    sig_round: float = SIG_ROUND    # printed-precision standard deviation of C, mol/L
    box_xatol: float = 1e-13        # bounded search tolerance in ln k of the C_A0-reading box
    free_fixed: bool = False        # the C_A0 "reading" case treated as exact
    idx: str = "face"               # "face" or "coarse" (printed times read by the coarsest grid's index)
    fv_shift: int = 0               # outlet read this many faces upstream
    comp_shift: int = 0             # same, in the round-off companion only
    maxfev: int = 40                # newton iterations of the page's solves
    v1_variant: bool = False        # second routes fed a different convention
    r_gas: float = R_GAS            # gas constant, J/(mol K)
    re_n: int = 10                  # number of temperatures of the Rawlings and Ekerdt design
    ex34_order: float = 2.0         # power of (R T) in k_c = k_p (R T)^n (Example 3.4)
    slope_sign: float = -1.0        # n = 1 + slope_sign * slope of the fractional-life line
    diff_x_ln: bool = False         # abscissa of the differential line read in natural logs
    r_book: float = R_BOOK          # the gas constant of Levenspiel's own arithmetic (Examples 2.3 and 3.4)
    fig22_start: float = 376.0      # Figure 2.2: temperature from which the rate doubles, K
    c0free_drop_t0: bool = False    # the t = 0 reading dropped from the C_A0-free fit
    befit_levels: tuple = (60, 120, 240)   # cells of the fit-through-the-discrete-model ladder
    c_scale: float = 1.0            # concentration unit of the log-log lines, in mol/L per unit (1: mol/L)


def rel(a, b):
    return abs(a / b - 1.0)


def half_unit(printed):
    """Half of the unit of the last printed digit of a plain decimal string ('2.7' -> 0.05, '233' -> 0.5)."""
    s = printed.strip().lstrip("-")
    return 0.5 * 10.0 ** (-len(s.split(".")[1])) if "." in s else 0.5


# =============================================================== R1: temperature sensitivity (L Ch. 2)
def dT_double(theta_c, e_j, rule="geo", r=R_GAS, t0=T0C, lnf=LN2):
    """Temperature rise that doubles k at mean temperature ``theta_c`` (C), activation energy ``e_j`` (J/mol).

    ``geo``: lnf R Tbar^2/E, exact when Tbar is the geometric mean of the two temperatures (E3).
    ``arith``: the same centred on the arithmetic mean, root of (a/4) dT^2 + dT - a Tm^2 = 0, a = R lnf/E.
    """
    a, tm = lnf * r / e_j, theta_c + t0
    if rule == "geo":
        return a * tm ** 2
    return 2.0 / a * (math.sqrt(1.0 + (a * tm) ** 2) - 1.0)


def dT_double_root(theta_c, e_j, k0, r=R_GAS, t0=T0C, lnf=LN2):
    """Second route of the geometric rule: k(T2)/k(T1) = factor with T1 T2 = Tbar^2, solved by brentq, any k0."""
    tb = theta_c + t0
    lnk = lambda tt: math.log(k0) - e_j / (r * tt)
    t1 = lambda d: 0.5 * (-d + math.sqrt(d * d + 4 * tb * tb))
    f = lambda d: lnk(t1(d) + d) - lnk(t1(d)) - lnf
    return brentq(f, 1e-6, 10 * tb, xtol=1e-14, rtol=1e-15)


def r1(tab, printed, cfg, M):
    """Table 2.1, Figure 2.2 and Example 2.3 (rows R1_ of the check values)."""
    lnf = math.log(cfg.factor)
    n_in = {"codata": [], "book": [], "arith": []}
    gap_root = gap_k0 = 0.0
    hmax = (0.0, "")
    for c in tab:
        th, ekj, pr = float(c["avg_temperature_C"]), float(c["E_kJ_per_mol"]), c["dT_double_printed"]
        e = 1e3 * ekj
        d = dT_double(th, e, cfg.rule, r=cfg.r_gas, t0=cfg.t_off_tab, lnf=lnf)
        d1 = dT_double_root(th, e, 1.0, r=R_BOOK if cfg.v1_variant else cfg.r_gas, t0=cfg.t_off_tab, lnf=lnf)
        d2 = dT_double_root(th, e, 1e12, r=R_BOOK if cfg.v1_variant else cfg.r_gas, t0=cfg.t_off_tab, lnf=lnf)
        gap_root = max(gap_root, rel(d1, d), rel(d2, d))
        gap_k0 = max(gap_k0, rel(d1, d2))
        M[f"R1_t21_dT_{int(th)}C_{int(ekj)}kJ"] = d
        hu = half_unit(pr) * cfg.hu_scale
        h_codata = abs(d - float(pr)) / hu
        h_book = abs(dT_double(th, e, cfg.rule, cfg.r_book, cfg.t_off_tab - 0.15, lnf) - float(pr)) / hu
        h_arith = abs(dT_double(th, e, "arith", cfg.r_gas, cfg.t_off_tab, lnf) - float(pr)) / hu
        for key, h in (("codata", h_codata), ("book", h_book), ("arith", h_arith)):
            n_in[key].append(h)
        if h_codata > hmax[0]:
            hmax = (h_codata, f"{int(th)}C_{int(ekj)}kJ")
        if (th, ekj) == (1000.0, 40.0):
            M["R1_t21_halfunits_1000C_40kJ"] = abs(d - float(pr)) / hu
            M["R1_t21_halfunits_1000C_40kJ_book"] = h_book
        if (th, ekj) == (2000.0, 40.0):
            M["R1_t21_arith_2000C_40kJ"] = dT_double(th, e, "arith", cfg.r_gas, cfg.t_off_tab, lnf)
        if (th, ekj) == (2000.0, 160.0):
            M["R1_t21_halfunits_2000C_160kJ"] = h_codata
    for key, name in (("codata", "codata_27315"), ("book", "book_8314_273"), ("arith", "arith_mean")):
        v = np.array(n_in[key])
        M[f"R1_t21_n_within_1hu_{name}"] = int(np.sum(v <= 1.0))
        M[f"R1_t21_n_within_1hu_{name}__margin"] = float(np.min(np.abs(v - 1.0)))
    M["R1_t21_n_cells"] = len(tab)
    M["_hmax_cell"] = hmax[1]
    M["v1_doubling_gap"] = gap_root
    M["R1_k0_free_gap"] = gap_k0
    M["R1_t21_ratio_2000C_over_0C"] = ((2000 + cfg.t_off_tab) / cfg.t_off_tab) ** 2
    M["R1_sens_0C_40kJ_per_K"] = 4e4 / (cfg.r_gas * cfg.t_off_tab ** 2)
    M["R1_sens_2000C_40kJ_per_K"] = 4e4 / (cfg.r_gas * (2000 + cfg.t_off_tab) ** 2)
    # Figure 2.2: one straight line through (1/1000 K, 1/2000 K) doubling; where does it double from 376 K?
    e_over_r = lnf / (1 / 1000 - 1 / 2000)
    M["R1_fig22_E_over_R_K"] = e_over_r
    t_end = 1.0 / (1.0 / cfg.fig22_start - lnf / e_over_r)
    M["R1_fig22_T_end_from_376K"] = t_end
    M["R1_fig22_dT_from_376K"] = t_end - cfg.fig22_start
    M["R1_fig22_dT_halfunits_vs_87"] = abs(t_end - cfg.fig22_start - float(printed["fig22_dT_low"])) / 0.5
    # Example 2.3: two-point E from the reaction times (rate ~ 1/time), Levenspiel's R = 8.314 and 336, 347 K
    t1, t2 = cfg.ex23_t1_s, 15.0
    e23 = cfg.r_book * math.log(t1 / t2) / (1 / 336 - 1 / 347)
    M["R1_ex23_E_J_mol_R8314"] = e23
    M["R1_ex23_E_J_mol_codata_27315"] = (cfg.r_gas * math.log(t1 / t2)
                                         / (1 / (63 + cfg.t_off_tab) - 1 / (74 + cfg.t_off_tab)))
    M["R1_ex23_halfunits_vs_422000"] = abs(e23 - float(printed["ex23_E"].replace(" ", ""))) / 500.0
    return M


# =============================================================== R2: power-law order (L Examples 3.1, 3.2)
def c_closed(t, lk, n, c0=10.0):
    """E4: C(t) = [C0^(1-n) + (n-1) k t]^(1/(1-n)); the n = 1 limit is C0 exp(-k t)."""
    k = math.exp(lk)
    t = np.asarray(t, float)
    if abs(n - 1.0) < 1e-13:
        return c0 * np.exp(-k * t)
    a = 1.0 - n
    return (c0 ** a - a * k * t) ** (1.0 / a)


def jac_closed(t, lk, n, c0=10.0, free_c0=False):
    """Analytic dC/d(ln k), dC/dn (and dC/dC0) of E4, shape (len(t), 2 or 3)."""
    k, a = math.exp(lk), 1.0 - n
    t = np.asarray(t, float)
    u = c0 ** a - a * k * t
    c = u ** (1.0 / a)
    dl_dlk = -k * t / u
    dl_dn = np.log(u) / a ** 2 - (c0 ** a * math.log(c0) - k * t) / (a * u)
    cols = [c * dl_dlk, c * dl_dn]
    if free_c0:
        cols.append(c * c0 ** (a - 1.0) / u)
    return np.column_stack(cols)


def fit_power(t, c, c0=10.0, free_c0=False, x0=(math.log(0.005), 1.4, 10.0), log_objective=False):
    """Nonlinear least squares of E4 on C(t) in (ln k, n) (and C0), Levenberg-Marquardt with the analytic
    Jacobian; ``log_objective`` fits ln C instead (the relative-error variant). Returns (p, f, j)."""
    p0 = list(x0[:3] if free_c0 else x0[:2])
    cc = (lambda p: p[2]) if free_c0 else (lambda p: c0)
    mdl = lambda p: c_closed(t, p[0], p[1], cc(p))
    jc = lambda p: jac_closed(t, p[0], p[1], cc(p), free_c0)
    if log_objective:
        f = lambda p: np.log(mdl(p)) - np.log(c)
        j = lambda p: jc(p) / mdl(p)[:, None]
    else:
        f = lambda p: mdl(p) - c
        j = jc
    s = least_squares(f, p0, jac=j, xtol=1e-15, ftol=1e-15, gtol=1e-15, method="lm")
    return gauss_newton(f, j, s.x), f, j


def gauss_newton(f, j, p, it=200):
    """Polish a least-squares optimum with Gauss-Newton steps from ``p``."""
    p = np.array(p, float)
    for _ in range(it):
        jj, rr = j(p), f(p)
        step = np.linalg.solve(jj.T @ jj, -jj.T @ rr)
        p = p + step
        if np.max(np.abs(step)) < 1e-15:
            break
    return p


def fd_jac(t, lk, n, c0=10.0, h=1e-6):
    """Central-difference dC/d(ln k), dC/dn of E4: no line shared with ``jac_closed``."""
    d = lambda a, b: c_closed(t, a, b, c0)
    return np.column_stack([(d(lk + h, n) - d(lk - h, n)) / (2 * h), (d(lk, n + h) - d(lk, n - h)) / (2 * h)])


def profile_fit(t, c, c0=10.0):
    """Second route of the NLS optimum: for each n solve dRSS/dlnk = 0 by brentq, then dRSS/dn = 0 along that
    curve (by the envelope theorem the profile derivative is 2 sum r dC/dn). The sensitivities are central
    differences of E4, so the route shares no derivative with the analytic Jacobian of the fit."""
    def lk_of(n):
        g = lambda lk: float(np.sum((c_closed(t, lk, n, c0) - c) * fd_jac(t, lk, n, c0)[:, 0]))
        return brentq(g, math.log(1e-4), math.log(0.1), xtol=1e-15, rtol=1e-15)

    def dn(n):
        lk = lk_of(n)
        return float(np.sum((c_closed(t, lk, n, c0) - c) * fd_jac(t, lk, n, c0)[:, 1]))
    n = brentq(dn, 1.2, 1.7, xtol=1e-15, rtol=1e-15)
    return np.array([lk_of(n), n])


def fit_k_only(t, c, n, c0=10.0):
    """Best ln k at a fixed order n; returns (ln k, RSS)."""
    f = lambda p: c_closed(t, p[0], n, c0) - c
    s = least_squares(f, [math.log(0.01)], xtol=1e-15, ftol=1e-15, gtol=1e-15, method="lm")
    return s.x[0], float(np.sum(f(s.x) ** 2))


def minimax_c0fixed(t, c, n, c0=10.0):
    """E9: min over k of max_i |C(t_i) - C_i| with C_A0 exact (equioscillation root in ln k)."""
    h = lambda lk: np.max(c_closed(t, lk, n, c0) - c) + np.min(c_closed(t, lk, n, c0) - c)
    lk = brentq(h, math.log(1e-6), math.log(1.0), xtol=1e-15, rtol=1e-15)
    return float(np.max(np.abs(c_closed(t, lk, n, c0) - c))), lk


def minimax_c0free(t_all, c_all, n, c0=10.0, xatol=1e-13):
    """Same with C_A0 a rounded reading too (the t = 0 row is a reading): the inner equioscillation in C_A0,
    the outer bounded search in ln k."""
    def inner(lk):
        h = lambda x: np.max(c_closed(t_all, lk, n, x) - c_all) + np.min(c_closed(t_all, lk, n, x) - c_all)
        x0 = brentq(h, 5.0, 15.0, xtol=1e-15, rtol=1e-15)
        return float(np.max(np.abs(c_closed(t_all, lk, n, x0) - c_all))), x0
    lk0 = minimax_c0fixed(t_all[1:], c_all[1:], n, c0)[1]
    s = minimize_scalar(lambda x: inner(x)[0], bounds=(lk0 - 0.5, lk0 + 0.5), method="bounded",
                        options={"xatol": xatol})
    return s.fun, inner(s.x)[1]


def minimax_activeset(t_all, c_all, n, c0=10.0):
    """Second route of the C_A0-reading box: with two parameters (ln k, C_A0) the minimax residual equioscillates on
    three points. Every triple of readings and sign pattern is solved for (ln k, C_A0, h) with ``fsolve``; the
    smallest h whose residuals all lie inside [-h, h] is the box value. Returns (h, C_A0, the active indices, ln k)."""
    lk0 = minimax_c0fixed(t_all[1:], c_all[1:], n, c0)[1]
    best = None
    for sub in itertools.combinations(range(len(t_all)), 3):
        for sg in itertools.product((1.0, -1.0), repeat=3):
            for dl in (0.0,):
                res = lambda q: c_closed(t_all, q[0], n, q[1]) - c_all
                eq = lambda x: res(x[:2])[list(sub)] - np.array(sg) * x[2]
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sol = fsolve(eq, [lk0 + dl, c0, 0.4], xtol=1e-15)   # accepted by the equation residual below
                    if not sol[2] > 0:
                        continue
                    rr = res(sol[:2])
                if (np.all(np.isfinite(rr)) and np.max(np.abs(rr)) <= sol[2] * (1 + 1e-12)
                        and np.max(np.abs(eq(sol))) < 1e-9 and (best is None or sol[2] < best[0])):
                    best = (float(sol[2]), float(sol[1]), sub, float(sol[0]))
    if best is None:
        raise RuntimeError("no feasible active set for the C_A0-reading box")
    return best


def nls_stats(p, f, j, nobs, dof_n=False):
    """RSS, s, covariance and standard errors of a fitted (ln k, n) at ``p`` (dof = nobs - 2 unless ``dof_n``)."""
    rss = float(np.sum(f(p) ** 2))
    dof = nobs if dof_n else nobs - 2
    s2 = rss / dof
    jj = j(p)
    cov = s2 * np.linalg.inv(jj.T @ jj)
    se = np.sqrt(np.diag(cov))
    return dict(p=p, rss=rss, dof=nobs - 2, s2=s2, jj=jj, cov=cov, se=se, rho=cov[0, 1] / (se[0] * se[1]))


def line_se_ratio(x):
    """Standard error of the intercept of a straight line at x = 0 over that of the intercept at the
    decorrelating abscissa, for abscissae ``x`` (the factor is 1/sqrt(1 - rho^2); returns (rho, ratio))."""
    x = np.asarray(x, dtype=float)
    n, xm = len(x), x.mean()
    rho = -xm / math.sqrt(xm ** 2 + np.sum((x - xm) ** 2) / n)
    return rho, 1.0 / math.sqrt(1.0 - rho ** 2)


def eq59_fit(t, c, c0=10.0, x0=(0.01, 0.3)):
    """Least squares of the integrated rate k C^2/(1 + K C) (Levenspiel Eq. 59 with m = 2, n = 1):
    k t = (1/C - 1/C0) + K ln(C0/C), solved for C at each time. Returns (k, K, rss, local order at 10 mol/L,
    local order at 1 mol/L), the local order being d ln r / d ln C = 2 - K C/(1 + K C)."""
    def conc(q):
        k, kk = q
        return np.array([brentq(lambda cc: (1 / cc - 1 / c0) + kk * math.log(c0 / cc) - k * ti, 1e-9, c0,
                                xtol=1e-14, rtol=1e-14) for ti in t])
    s = least_squares(lambda q: conc(q) - c, x0, bounds=([1e-6, 0.0], [10.0, 50.0]), x_scale=[0.01, 0.1],
                      xtol=1e-14, ftol=1e-14, gtol=1e-14)
    kk = s.x[1]
    return s.x[0], kk, float(np.sum(s.fun ** 2)), 2 - kk * 10 / (1 + kk * 10), 2 - kk / (1 + kk)


def r2(b, fl, dtab, cfg, M):
    """Example 3.1 batch fit, order tests, leave-one-out and the book's own routes (rows R2_ of the check values)."""
    t_all = np.array([float(x["t_s"]) for x in b])
    c_all = np.array([float(x["C_A_mol_per_L"]) for x in b])
    t, c = (t_all, c_all) if cfg.t0_counted else (t_all[1:], c_all[1:])   # C_A0 is the charge: six readings fit
    nd, c0 = len(t), cfg.c0
    sig_r = cfg.sig_round
    M["R2_sigma_round_mol_L"] = sig_r
    # NLS, C_A0 exact, dof = readings - 2
    p, f, j = fit_power(t, c, c0)
    S = nls_stats(p, f, j, nd, cfg.dof_n)
    dof, se, cov, jj, s2, rss = S["dof"], S["se"], S["cov"], S["jj"], S["s2"], S["rss"]
    rho = S["rho"]
    tq = stats.t.ppf(0.975, dof)
    nhat, khat = p[1], math.exp(p[0])
    c0_v1 = 0.99 * c0 if cfg.v1_variant else c0
    p2 = profile_fit(t, c, c0_v1)                  # second route: nested 1-D roots
    M["v1_profile_gap_n"] = rel(nhat, p2[1])
    M["v1_profile_gap_k"] = rel(khat, math.exp(p2[0]))
    # correlation of ln k with n from the second route's optimum and a central-difference Jacobian
    S_fd = nls_stats(p2, lambda q: c_closed(t, q[0], q[1], c0_v1) - c,
                     lambda q: fd_jac(t, q[0], q[1], c0_v1), nd)
    M["v1_rho_fd_gap"] = abs(S_fd["rho"] - rho) / abs(rho)
    M["R2_rho_fd"] = S_fd["rho"]
    M["R2_nls_n"], M["R2_nls_k_book_units"], M["R2_nls_rss"] = nhat, khat, rss
    M["R2_nls_s_mol_L"], M["R2_nls_dof"], M["R2_t975_dof4"] = math.sqrt(s2), dof, tq
    M["R2_nls_se_n"], M["R2_nls_se_lnk"] = se[1], se[0]
    M["R2_nls_ci95_n_lo"], M["R2_nls_ci95_n_hi"] = nhat - tq * se[1], nhat + tq * se[1]
    M["R2_nls_rho_lnk_n_molL"] = rho
    # reference concentration at which ln k_ref is uncorrelated with n (mol/L); the "mean" centring is the defect
    lncref = -cov[0, 1] / cov[1, 1] if cfg.centre == "decorrelating" else math.log(float(np.mean(c)))
    tr_ref = np.array([[1.0, lncref], [0.0, 1.0]])
    cov_ref = tr_ref @ cov @ tr_ref.T
    corr_ref = cov_ref[0, 1] / math.sqrt(cov_ref[0, 0] * cov_ref[1, 1])
    M["R2_nls_Cref_decorrelating_mol_L"] = math.exp(-cov[0, 1] / cov[1, 1])
    M["R2_nls_Cref_used_mol_L"] = math.exp(lncref)
    M["R2_nls_se_ratio_lnk_over_lnkref"] = math.sqrt(cov[0, 0] / cov_ref[0, 0])
    M["R2_nls_se_lnkref"] = math.sqrt(cov_ref[0, 0])
    M["corr_centred_ex31"] = abs(corr_ref)
    # the same in SI (C in mol/m3): ln k_SI = ln k + (1 - n) ln 1000; the order is unchanged (Levenspiel p. 17)
    tr = np.array([[1.0, -math.log(1000.0)], [0.0, 1.0]])
    cov_si = tr @ cov @ tr.T
    rho_si = cov_si[0, 1] / math.sqrt(cov_si[0, 0] * cov_si[1, 1])
    M["R2_nls_rho_lnk_n_SI"] = rho_si
    M["R2_nls_se_ratio_SI"] = 1.0 / math.sqrt(1.0 - rho_si ** 2)
    M["R2_nls_k_SI"] = khat * 1000.0 ** (1.0 - nhat)
    M["R2_book_k_SI_n14"] = 0.005 * 1000.0 ** (-0.4)
    M["_p"], M["_cov"], M["_jj"], M["_s2"], M["_t"], M["_c"] = p, cov, jj, s2, t, c
    # model cross-check at the fitted law: closed form against DOP853
    nv = nhat * (1.0 + 1e-3) if cfg.v1_variant else nhat
    sol = solve_ivp(lambda tt, y: -khat * y ** nv, (0, 300), [c0], t_eval=t_all[1:], method="DOP853",
                    rtol=1e-13, atol=1e-14)
    if sol.status != 0:
        raise RuntimeError(f"DOP853 stopped: {sol.message}")
    M["v1_dop853_gap"] = float(np.max(np.abs(sol.y[0] / c_closed(t_all[1:], p[0], nhat, c0) - 1)))
    # orders 1 and 2 against the fit and against the printed precision
    for nn, tag in ((1.0, "n1"), (2.0, "n2")):
        lk1, rss1 = fit_k_only(t, c, nn, c0)
        M[f"R2_{tag}_k"] = math.exp(lk1)
        M[f"R2_{tag}_rms_mol_L"] = math.sqrt(rss1 / nd)
        M[f"R2_{tag}_wald_se_units"] = abs(nhat - nn) / se[1]
        M[f"R2_{tag}_wald_se_units_rounding"] = abs(nhat - nn) / (se[1] * sig_r / math.sqrt(s2))
        dchi = (rss1 - rss) / sig_r ** 2
        M[f"R2_{tag}_profile_dchi2_rounding"] = dchi
        M[f"R2_{tag}_profile_sigma_rounding"] = math.sqrt(dchi)
        M[f"R2_{tag}_minimax_C0exact_mol_L"] = minimax_c0fixed(t, c, nn, c0)[0]
        if cfg.free_fixed:
            (mf, lkf), c0f = minimax_c0fixed(t_all[1:], c_all[1:], nn, c0), c0
        else:
            mf, c0f = minimax_c0free(t_all, c_all, nn, c0, cfg.box_xatol)
        M[f"R2_{tag}_minimax_C0free_mol_L"], M[f"R2_{tag}_minimax_C0free_C0"] = mf, c0f
        if cfg.free_fixed:
            ha, ca, lka = mf, c0f, lkf
        else:
            ha, ca, _, lka = minimax_activeset(t_all, c_all, nn, c0)
        res_e = c_closed(t_all, lka, nn, ca) - c_all
        edge = np.abs(res_e) > 0.5 - 1e-9          # readings at the half-width of the printed integers
        M[f"R2_{tag}_free_edge_readings"] = int(np.sum(edge))
        M[f"_{tag}_free_edge_law"], M[f"_{tag}_free_edge_printed"] = c_closed(t_all, lka, nn, ca)[edge], c_all[edge]
        M[f"R2_{tag}_minimax_C0free_activeset_mol_L"] = ha
        M[f"R2_{tag}_minimax_C0free_activeset_C0"] = ca
        M[f"R2_{tag}_C0free_box_excess_mol_L"] = ha - 0.5
        M[f"v1_box_c0free_{tag}_gap"] = abs(mf - ha) / ha
    M["R2_n14_minimax_C0exact_mol_L"] = minimax_c0fixed(t, c, 1.4, c0)[0]
    g = lambda nn: minimax_c0fixed(t, c, nn, c0)[0] - 0.5
    for key, lo, hi in (("lo", 1.0, nhat), ("hi", nhat, 2.0)):
        try:
            M[f"R2_box_n_{key}_C0exact"] = brentq(g, lo, hi, xtol=1e-13)
        except ValueError:              # the box does not cross 0.5 mol/L in the bracket: no value
            M[f"R2_box_n_{key}_C0exact"] = float("nan")
    # the book's two laws inside the joint 95 % region? Q = d^T J^T J d / (2 s^2) against F(2, dof, 0.95)
    M["R2_F95_2_4"] = float(stats.f.ppf(0.95, 2, dof))
    for nn, tag in ((1.4, "n14"), (1.43, "n143")):
        d = np.array([math.log(0.005) - p[0], nn - p[1]])
        M[f"R2_book_{tag}_k0005_Q"] = float(d @ (jj.T @ jj) @ d) / (2 * s2)
        M[f"R2_book_{tag}_k0005_rms_mol_L"] = math.sqrt(np.mean((c_closed(t, math.log(0.005), nn, c0) - c) ** 2))
    # C_A0 free (a reading, rounded like the others): 7 points, 3 parameters, dof 4
    tf, cf_ = (t_all[1:], c_all[1:]) if cfg.c0free_drop_t0 else (t_all, c_all)
    pf, ff, jf = fit_power(tf, cf_, free_c0=True)
    rssf = float(np.sum(ff(pf) ** 2))
    covf = rssf / (len(tf) - 3) * np.linalg.inv(jf(pf).T @ jf(pf))
    M["R2_c0free_n"], M["R2_c0free_C0"], M["R2_c0free_se_n"] = pf[1], pf[2], math.sqrt(covf[1, 1])
    # the profile of the C_A0-reading case: n fixed, ln k and C_A0 refit, against its own free optimum
    for nn, tag in ((1.0, "n1"), (2.0, "n2")):
        if cfg.free_fixed:
            M[f"R2_{tag}_profile_dchi2_reading"] = M[f"R2_{tag}_profile_dchi2_rounding"]
            continue
        fn = lambda q: c_closed(tf, q[0], nn, q[1]) - cf_
        sn = least_squares(fn, [math.log(0.005 if nn < 1.5 else 0.002), c0], xtol=1e-15, ftol=1e-15, gtol=1e-15,
                           method="lm")
        M[f"R2_{tag}_profile_dchi2_reading"] = (float(np.sum(fn(sn.x) ** 2)) - rssf) / sig_r ** 2
    # the correlation of ln k with n over the 95 % interval of n (k refit at each end)
    rho_ends = []
    for nn in (nhat - tq * se[1], nhat + tq * se[1]):
        lkn = fit_k_only(t, c, nn, c0)[0]
        jn = jac_closed(t, lkn, nn, c0)
        cn = np.linalg.inv(jn.T @ jn)
        rho_ends.append(cn[0, 1] / math.sqrt(cn[0, 0] * cn[1, 1]))
    M["R2_rho_n_ci_min"], M["R2_rho_n_ci_max"] = min(rho_ends), max(rho_ends)
    # relative-error variant: least squares on ln C (same model E4)
    pl, fl_, jl_ = fit_power(t, c, c0, x0=(p[0], p[1]), log_objective=True)
    covl = float(np.sum(fl_(pl) ** 2)) / dof * np.linalg.inv(jl_(pl).T @ jl_(pl))
    M["R2_nlslog_n"], M["R2_nlslog_se_n"] = pl[1], math.sqrt(covl[1, 1])
    M["R2_nlslog_n_minus_nls_in_se"] = (pl[1] - nhat) / se[1]
    # the same ratio for the ln C fit, with C in units of cfg.c_scale mol/L: ln k moves by -n ln(c_scale) per unit
    lrl = -covl[0, 1] / covl[1, 1] + math.log(cfg.c_scale)
    trl = np.array([[1.0, lrl], [0.0, 1.0]])
    M["R2_nlslog_se_ratio_lnk_over_lnkref"] = math.sqrt(covl[0, 0] / (trl @ covl @ trl.T)[0, 0])
    # F test of order 1 against the free order with the charge a fitted reading (same data as the C_A0-free fit)
    fn1 = lambda q: c_closed(tf, q[0], 1.0, q[1]) - cf_
    s1 = least_squares(fn1, [math.log(0.005), c0], xtol=1e-15, ftol=1e-15, gtol=1e-15, method="lm")
    dof_f = len(tf) - 3
    f_stat = (float(np.sum(s1.fun ** 2)) - rssf) / (rssf / dof_f)
    M["R2_c0free_F_n1"], M["R2_c0free_p_n1"] = f_stat, float(stats.f.sf(f_stat, 1, dof_f))
    # a rival law with two constants on the same readings: k C^2/(1 + K C)
    _, _, M["R2_eq59_rss_mol_L2"], M["R2_eq59_order_10"], M["R2_eq59_order_1"] = eq59_fit(t, c, c0)
    # fit vs test: leave-one-out over the six readings (free order, and orders 1 and 2)
    tt6, cc6 = t_all[1:], c_all[1:]
    loo = {"free": [], "n1": [], "n2": []}
    for i in range(len(tt6)):
        keep = np.arange(len(tt6)) != i
        pi = fit_power(tt6[keep], cc6[keep], c0)[0]
        loo["free"].append(float(c_closed(tt6[i:i + 1], pi[0], pi[1], c0)[0] - cc6[i]))
        for nn, tag in ((1.0, "n1"), (2.0, "n2")):
            lki, _ = fit_k_only(tt6[keep], cc6[keep], nn, c0)
            loo[tag].append(float(c_closed(tt6[i:i + 1], lki, nn, c0)[0] - cc6[i]))
    for tag, v in loo.items():
        M[f"R2_loo_rms_{tag}_mol_L"] = math.sqrt(np.mean(np.square(v)))
    # the book's own routes recomputed from its printed tables
    x = np.array([float(r["log_CA0_printed"]) for r in fl])
    y = np.array([float(r["log_tF_printed"]) for r in fl])
    xm, ym = x.mean(), y.mean()
    slope = np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2)
    M["R2_fraclife_n_from_printed_logs"] = 1.0 + cfg.slope_sign * slope
    M["v1_lstsq_gap_fraclife"] = rel(1.0 - np.polyfit(x, y, 1)[0], 1.0 - slope)
    M["R2_fraclife_log10_18p5"] = math.log10(18.5)
    kf = ((0.8 ** (1 - 1.4) - 1) / (1.4 - 1)) * c0 ** (1 - 1.4) / 18.5
    M["R2_fraclife_k_from_eq_i"] = kf
    M["R2_fraclife_k_halfunits_vs_0005"] = abs(kf - 0.005) / 0.0005
    xd = np.array([float(r["log10_CA_printed"]) for r in dtab]) * (math.log(10.0) if cfg.diff_x_ln else 1.0)
    yd = np.array([float(r["log10_rate_printed"]) for r in dtab])
    a_ = np.vstack([np.ones_like(xd), xd]).T
    bd = np.linalg.lstsq(a_, yd, rcond=None)[0]
    xdm, ydm = xd.mean(), yd.mean()
    sld = np.sum((xd - xdm) * (yd - ydm)) / np.sum((xd - xdm) ** 2)
    M["v1_lstsq_gap_diff"] = rel(bd[1], sld)
    back = math.exp if cfg.diff_log10_as_ln else (lambda v: 10.0 ** v)
    M["R2_diff_lsq_n_printed_cols"] = bd[1]
    M["R2_diff_lsq_k_printed_cols"] = back(bd[0])
    M["R2_diff_n_halfunits_vs_143"] = abs(bd[1] - 1.43) / 0.005
    ls = math.log10(cfg.c_scale)                 # the abscissa is log10 C with C in units of cfg.c_scale mol/L
    M["R2_ex32_loglog_rho"], M["R2_ex32_loglog_se_ratio"] = line_se_ratio(xd + ls)
    M["R2_fraclife_loglog_rho"], M["R2_fraclife_loglog_se_ratio"] = line_se_ratio(x + ls)
    # arithmetic inside the printed column-3 expressions (rows t = 120 s and 180 s)
    s120, s180 = 6.0 / (10.0 + 252.0), 3.0 / (255.0 - 24.0)
    M["R2_ex32_slope_t120_from_expression"], M["R2_ex32_slope_t180_from_expression"] = s120, s180
    yc = yd.copy()
    yc[4], yc[5] = math.log10(s120), math.log10(s180)
    bc = np.linalg.lstsq(a_, yc, rcond=None)[0]
    M["R2_diff_lsq_n_expressions"], M["R2_diff_lsq_k_expressions"] = bc[1], back(bc[0])
    # every other printed column-3 value and log agrees with its own arithmetic to half a unit
    bad = 0
    for r_ in dtab:
        bad += abs(math.log10(abs(float(r_["slope_printed"]))) - float(r_["log10_rate_printed"])) > 0.0005 + 1e-12
        bad += abs(math.log10(float(r_["C_A_mol_per_L"])) - float(r_["log10_CA_printed"])) > 0.0005 + 1e-12
    for r_ in b[1:]:
        bad += abs(math.log(10 / float(r_["C_A_mol_per_L"])) - float(r_["ln_CA0_over_CA_printed"])) \
            > half_unit(r_["ln_CA0_over_CA_printed"]) + 1e-12
    M["R2_printed_columns_disagree"] = int(bad)
    return M


# =============================================================== R3: Arrhenius fits and the reference T
def arrhenius(tk, k, r=R_GAS, dof_n=False, centre="decorrelating", v1=False):
    """E10: ln k = ln k0 - (E/R)/T by linear least squares; dof n - 2 (n if ``dof_n``).

    The centred intercept ln k_c is the fit at 1/T_c with T_c = 1/mean(1/T) (``decorrelating``) or at the
    mean temperature (``mean``); ``rho_c`` is its correlation with the slope from the inverse normal matrix.
    """
    x, y, n = 1.0 / tk, np.log(k), len(tk)
    xm, ym = x.mean(), y.mean()
    sxx = np.sum((x - xm) ** 2)
    slope = np.sum((x - xm) * (y - ym)) / sxx
    lnk0 = ym - slope * xm
    res = y - (lnk0 + slope * x)
    dof = n - 2
    s2 = np.sum(res ** 2) / (n if dof_n else dof)
    se_sl, se_0, se_c = math.sqrt(s2 / sxx), math.sqrt(s2 * (1 / n + xm ** 2 / sxx)), math.sqrt(s2 / n)
    rho = -xm / math.sqrt(xm ** 2 + sxx / n)
    xc = xm if centre == "decorrelating" else 1.0 / tk.mean()
    xmat = np.vstack([np.ones(n), x - xc]).T
    pc = np.linalg.inv(xmat.T @ xmat)
    x2 = 1.0 / (tk + (0.15 if v1 else 0.0))        # second route: numpy lstsq (QR/SVD) on the same abscissae
    b2 = np.linalg.lstsq(np.vstack([np.ones(n), x2]).T, y, rcond=None)[0]
    return dict(E=-slope * r, seE=se_sl * r, lnk0=lnk0, se0=se_0, sec=se_c, rho=rho, dof=dof,
                s=math.sqrt(s2), Tc=1 / xm, lnkc=ym, t=abs(slope) / se_sl, x=x, y=y, slope=slope,
                rho_c=abs(pc[0, 1] / math.sqrt(pc[0, 0] * pc[1, 1])),
                lstsq_gap=abs(b2[1] / slope - 1) + abs(b2[0] - lnk0) / abs(lnk0))


def re91_design(n=10):
    """Rawlings and Ekerdt Example 9.1: ``n`` (ten) evenly spaced temperatures in [300, 500] K, variance 0.001 in ln k."""
    return np.linspace(300.0, 500.0, n), 0.001


def r3(ants, melon, printed_re, cfg, M):
    """R&E Example 9.1 box and correlation, Figure 9.19, Problems 2.11 and 2.13 (rows R3_ of the check values)."""
    tk, s2 = re91_design(cfg.re_n)
    x, n = 1 / tk, len(tk)
    xm = x.mean()
    sxx = np.sum((x - xm) ** 2)
    chi = stats.chi2.ppf(0.95, 2)
    mult = Z95 ** 2 if cfg.box_marginal else chi          # the defect: marginal 1.96 sigma
    sv2 = 0.0011 if cfg.v1_variant else s2
    xx = np.vstack([np.ones(n), -x]).T                    # parameters (ln k0, E) with E in K (R&E Eq 9.11)
    p_ = sv2 * np.linalg.inv(xx.T @ xx)
    box = lambda v: math.sqrt(mult * v)
    box_f = lambda v: math.sqrt(chi * v)
    M["R3_chi2_2_95"] = chi
    M["R3_re91_box_E_K"] = box(s2 / sxx)
    M["R3_re91_box_lnk0"] = box(s2 * (1 / n + xm ** 2 / sxx))
    M["v1_box_matrix_gap"] = max(rel(box_f(s2 / sxx), box_f(p_[1, 1])),
                                 rel(box_f(s2 * (1 / n + xm ** 2 / sxx)), box_f(p_[0, 0])))
    lnkm_var = s2 * (1 / n + (xm - 1 / 400) ** 2 / sxx)
    M["R3_re91_box_lnkm_Tm400"] = box(lnkm_var)
    M["R3_re91_z95_E_K"] = Z95 * math.sqrt(s2 / sxx)
    M["R3_re91_z95_lnk0"] = Z95 * math.sqrt(s2 * (1 / n + xm ** 2 / sxx))
    M["R3_re91_z95_lnkm_Tm400"] = Z95 * math.sqrt(lnkm_var)
    rho0 = -xm / math.sqrt(xm ** 2 + sxx / n)
    M["R3_re91_rho_lnk0_E"] = -rho0
    M["v1_rho_matrix_gap"] = rel(-rho0, p_[0, 1] / math.sqrt(p_[0, 0] * p_[1, 1]))
    M["R3_re91_rho_lnkm400_E"] = (xm - 1 / 400) / math.sqrt((xm - 1 / 400) ** 2 + sxx / n)
    M["R3_re91_Tc_mean_invT_K"] = 1 / xm
    M["R3_re91_se_ratio_lnk0_over_lnkc"] = math.sqrt(1 + n * xm ** 2 / sxx)
    M["R3_re91_lnkm_from_lnk0"] = 1 - 100 / 400
    for key, v_box, v_z, hu, name in (("ex91_pm_E", M["R3_re91_box_E_K"], M["R3_re91_z95_E_K"], 5.0, "E"),
                                      ("ex91_pm_lnk0", M["R3_re91_box_lnk0"], M["R3_re91_z95_lnk0"], 0.005, "lnk0"),
                                      ("ex91_pm_lnkm", M["R3_re91_box_lnkm_Tm400"], M["R3_re91_z95_lnkm_Tm400"],
                                       0.0005, "lnkm")):
        M[f"R3_re91_halfunits_box_{name}"] = abs(v_box - float(printed_re[key])) / hu
        M[f"R3_re91_halfunits_z95_{name}"] = abs(v_z - float(printed_re[key])) / hu
    # centred correlation on the design, from the inverse normal matrix: the decorrelating centre is 1/T_c, the
    # mean-temperature centre (R&E's 400 K) is not
    xc = xm if cfg.centre == "decorrelating" else 1 / 400
    xc_mat = np.vstack([np.ones(n), -(x - xc)]).T
    pc = np.linalg.inv(xc_mat.T @ xc_mat)
    M["corr_centred_re91"] = abs(pc[0, 1] / math.sqrt(pc[0, 0] * pc[1, 1]))
    # Section 9.2.6 / Figure 9.19: the two base points 300 and 500 K plus one more; box of the 95 % ellipse
    for tn in (300.0, 375.0, 500.0):
        xs = 1 / np.array([300.0, 500.0, tn])
        xsm, ss = xs.mean(), np.sum((xs - xs.mean()) ** 2)
        M[f"R3_fig919_box_E_next{int(tn)}K"] = box(s2 / ss)
        M[f"R3_fig919_box_lnkm375_next{int(tn)}K"] = box(s2 * (1 / 3 + (xsm - 1 / 375) ** 2 / ss))
    xs = 1 / np.array([300.0, 500.0, 300.0])
    M["R3_fig919_halfunits_72_vs_box"] = abs(72 - box(s2 / np.sum((xs - xs.mean()) ** 2))) / 0.5
    M["R3_harmonic_mean_300_500_K"] = 2 / (1 / 300 + 1 / 500)
    # Levenspiel Problems 2.11 (ants) and 2.13 (watermelon): printed problem tables, not reaction data
    to = cfg.t_off_arr
    ta = np.array([float(r["temperature_C"]) for r in ants]) + to
    va = np.array([float(r["running_speed_m_per_hr"]) for r in ants])
    tw = np.array([float(r["mean_temp_C"]) for r in melon]) + to
    dw = np.array([float(r["growing_days"]) for r in melon])
    gap = 0.0
    corr_c = [M["corr_centred_re91"], M["corr_centred_ex31"]]
    for tag, tt, kk in (("ants", ta, va), ("melon", tw, 1.0 / dw)):
        q = arrhenius(tt, kk, r=cfg.r_gas, dof_n=cfg.dof_n, centre=cfg.centre, v1=cfg.v1_variant)
        tq = stats.t.ppf(0.975, q["dof"])
        M[f"R3_{tag}_E_J_mol"], M[f"R3_{tag}_se_E_J_mol"] = q["E"], q["seE"]
        M[f"R3_{tag}_ci95_E_lo_J_mol"], M[f"R3_{tag}_ci95_E_hi_J_mol"] = q["E"] - tq * q["seE"], q["E"] + tq * q["seE"]
        M[f"R3_{tag}_t_slope"] = q["t"]
        M[f"R3_{tag}_p_two_sided"] = 2 * stats.t.sf(q["t"], q["dof"])
        M[f"R3_{tag}_rho_lnk0_E"] = -q["rho"]
        M[f"R3_{tag}_se_lnk0"], M[f"R3_{tag}_se_lnkc"] = q["se0"], q["sec"]
        M[f"R3_{tag}_se_ratio"] = q["se0"] / q["sec"]
        M[f"R3_{tag}_Tc_K"], M[f"R3_{tag}_s_lnk"] = q["Tc"], q["s"]
        M[f"_{tag}_fit"] = q
        M[f"corr_centred_{tag}"] = q["rho_c"]
        gap = max(gap, q["lstsq_gap"])
        corr_c.append(q["rho_c"])
    M["v1_lstsq_gap_arrhenius"] = gap
    M["corr_centred_max"] = max(corr_c)
    M["R3_t975_dof3"], M["R3_t975_dof4"] = stats.t.ppf(0.975, 3), stats.t.ppf(0.975, 4)
    # what the printed precision alone could produce in ln k (uniform rounding of the last digit)
    qw, qa = M["_melon_fit"], M["_ants_fit"]
    sr_w = cfg.hu_scale * 0.5 / math.sqrt(3) / np.sqrt(np.mean(dw ** 2))
    M["R3_melon_round_sigma_lnk"], M["R3_melon_s_over_round"] = sr_w, qw["s"] / sr_w
    # ants: speeds to 5 m/hr (+-2.5) and temperatures to 1 C (+-0.5 K), propagated through ln k and E/R
    sr_a = cfg.hu_scale * math.sqrt((2.5 / math.sqrt(3) / np.sqrt(np.mean(va ** 2))) ** 2
                                     + (qa["E"] / cfg.r_gas * 0.5 / math.sqrt(3) / np.mean(ta) ** 2) ** 2)
    M["R3_ants_round_sigma_lnk"], M["R3_ants_s_over_round"] = sr_a, qa["s"] / sr_a
    return M


# =============================================================== R4: T-dependent prefactors (T^m, T^B, (RT)^n)
def r4(tab, printed, cfg, M):
    """Example 3.4, the apparent E of a T^m prefactor and the identifiability of B (rows R4_ of the check values)."""
    rg = 82.06e-6
    k1, k2 = 2.3 * (rg * 400) ** cfg.ex34_order, 2.3 * (rg * 500) ** cfg.ex34_order
    M["R4_ex34_k1_m3_mol_s"], M["R4_ex34_k2_m3_mol_s"] = k1, k2
    e_exact = cfg.r_book * 400 * 500 / (500 - 400) * math.log(k2 / k1)
    M["R4_ex34_E_unrounded_R8314"] = e_exact
    M["v1_ex34_gap"] = rel(e_exact, 2 * cfg.r_book * 400 * 500 / (100 if not cfg.v1_variant else 101) * math.log(500 / 400))
    e_round = cfg.r_book * 400 * 500 / (500 - 400) * math.log(float(printed["ex34_k2"]) / float(printed["ex34_k1"]))
    M["R4_ex34_E_from_printed_k_R8314"] = e_round
    M["R4_ex34_halfunits_7394_vs_unrounded"] = abs(float(printed["ex34_E"]) - e_exact) / 0.5
    M["R4_ex34_halfunits_7394_vs_printed_k"] = abs(float(printed["ex34_E"]) - e_round) / 0.5
    M["R4_Teff_400_500_K"] = 400 * 500 * math.log(500 / 400) / (500 - 400)
    # local apparent activation energy of k = A T^m exp(-E/RT): E + m R T, finite-difference check
    ea, m, tt = 1e5, 1.0, 400.0
    lnk = lambda T: m * math.log(T) - ea / (cfg.r_gas * T)
    h = 1e-3
    eapp = -cfg.r_gas * (lnk(1 / (1 / tt + h * 1e-6)) - lnk(1 / (1 / tt - h * 1e-6))) / (2 * h * 1e-6)
    M["R4_Eapp_m1_100kJ_400K"] = ea + m * cfg.r_gas * tt
    M["v1_fd_gap_Eapp"] = rel(M["R4_Eapp_m1_100kJ_400K"], eapp * (1.01 if cfg.v1_variant else 1.0))
    # Table 2.1 with Eq 36, m = 1, at fixed E: dT = ln2 R Tbar^2/(E + R Tbar); cells moved beyond a half-unit
    moved = []
    for c in tab:
        th, e = float(c["avg_temperature_C"]), 1e3 * float(c["E_kJ_per_mol"])
        tm = th + cfg.t_off_tab
        d0 = dT_double(th, e, "geo", r=cfg.r_gas, t0=cfg.t_off_tab)
        d1 = LN2 * cfg.r_gas * tm ** 2 / (e + cfg.r_gas * tm)
        moved.append(abs(d1 - d0) / (half_unit(c["dT_double_printed"]) * cfg.hu_scale))
    moved = np.array(moved)
    M["R4_t21_m1_cells_moved_beyond_1hu"] = int(np.sum(moved > 1.0))
    M["R4_t21_m1_cells_moved_beyond_1hu__margin"] = float(np.min(np.abs(moved - 1.0)))
    M["R4_RT_over_E_2000C_40kJ"] = cfg.r_gas * (2000 + cfg.t_off_tab) / 4e4
    M["R4_RT_over_E_0C_400kJ"] = cfg.r_gas * cfg.t_off_tab / 4e5
    # R&E design: is B in k0 = A T^B identifiable? ln k = ln A + B ln T - E/T on the ten temperatures
    tk, s2 = re91_design(cfg.re_n)
    xx = np.vstack([np.ones(len(tk)), np.log(tk), -1 / tk]).T
    p_ = s2 * np.linalg.inv(xx.T @ xx)
    se_b = math.sqrt(p_[1, 1])
    M["R4_re91_se_B"] = se_b
    M["R4_re91_z95_halfwidth_B"] = Z95 * se_b
    M["R4_re91_rho_B_E"] = p_[1, 2] / math.sqrt(p_[1, 1] * p_[2, 2])
    M["R4_re91_se_E_3par_K"] = math.sqrt(p_[2, 2])
    a2 = np.vstack([np.ones(len(tk)), 1 / tk]).T
    rr = np.log(tk) - a2 @ np.linalg.lstsq(a2, np.log(tk), rcond=None)[0]
    sv2 = 0.0011 if cfg.v1_variant else s2
    M["v1_seB_gap"] = rel(se_b, math.sqrt(sv2 / np.sum(rr ** 2)))
    M["R4_re91_lnT_curvature_rms"] = math.sqrt(np.mean(rr ** 2))
    return M


# =============================================================== P: the discrete model (backward Euler) and its fit
def be_run(n_cells, lk=math.log(0.005), n=1.4, c0=10.0, t_end=300.0, sens=False):
    """E14: backward Euler in tau, the recursion that the upwind FV plug-flow model reduces to.

    Returns C at every face (tau = i dtau), the inlet face first. With ``sens=True`` also dC/d(ln k) and dC/dn
    from differentiating each implicit step exactly. Each implicit step is solved by brentq.
    """
    k, dt = math.exp(lk), t_end / n_cells
    out, s_lk, s_n = [c0], [0.0], [0.0]
    for _ in range(n_cells):
        co = out[-1]
        x = brentq(lambda x: x + dt * k * x ** n - co, 0.0, co, xtol=1e-16, rtol=8.9e-16)
        if sens:
            den = 1.0 + dt * k * n * x ** (n - 1.0)
            s_lk.append((s_lk[-1] - dt * k * x ** n) / den)
            s_n.append((s_n[-1] - dt * k * x ** n * math.log(x)) / den)
        out.append(x)
    if sens:
        return np.array(out), np.column_stack([s_lk, s_n])
    return np.array(out)


def face_index(t, n_cells, cfg, coarsest=LEVELS[0]):
    """Index of the face at time ``t`` on an ``n_cells`` grid; ``coarse`` reads it with the coarsest grid's index."""
    nc = coarsest if cfg.idx == "coarse" else n_cells
    return int(np.rint(np.asarray(t) / 300.0 * nc))


def rp_closed(cfg, M):
    """The closed form at the book's printed law (condition P) and its DOP853 second route."""
    cc = c_closed(T_PRINT, math.log(0.005), 1.4, cfg.c0)
    sol = solve_ivp(lambda t, y: -0.005 * y ** 1.4, (0, 300), [cfg.c0], t_eval=T_PRINT, method="DOP853",
                    rtol=1e-13, atol=1e-14)
    for ti, ci in zip(T_PRINT, cc):
        M[f"P_closed_C_t{int(ti)}_mol_L"] = ci
    if sol.status != 0:
        raise RuntimeError(f"DOP853 stopped: {sol.message}")
    M["v1_dop853_gap_P"] = float(np.max(np.abs(sol.y[0] / cc - 1)))
    M["P_closed_rms_vs_data_mol_L"] = math.sqrt(np.mean((cc - np.array([8, 6, 5, 3, 2, 1.0])) ** 2))
    return cc


def rp_befit(t, c, cfg, M):
    """V3: the Example 3.1 fit through the discrete model at 60, 120 and 240 cells with exact step sensitivities."""
    nfit = []
    for nc in cfg.befit_levels:
        ii = np.array([face_index(ti, nc, cfg, coarsest=60) for ti in t])
        f = lambda p: be_run(nc, p[0], p[1], cfg.c0)[ii] - c
        jf = lambda p: be_run(nc, p[0], p[1], cfg.c0, sens=True)[1][ii]
        if nc == cfg.befit_levels[0]:      # the exact step sensitivities against central differences, once
            p0, e = np.array([math.log(0.0047), 1.455]), (1e-2 if cfg.v1_variant else 1e-6)
            gap = 0.0
            for q in range(2):
                dp = np.zeros(2)
                dp[q] = e
                fd = (f(p0 + dp) - f(p0 - dp)) / (2 * e)
                gap = max(gap, float(np.max(np.abs(fd - jf(p0)[:, q])) / np.max(np.abs(fd))))
            M["v3_sens_fd_gap"] = gap
        try:
            s = least_squares(f, [math.log(0.0047), 1.455], jac=jf, xtol=1e-15, ftol=1e-15, gtol=1e-15, method="lm")
        except ValueError:              # the shifted reading leaves the model's range: no fit
            return nfit
        nfit.append(s.x[1])
        M[f"P_befit_n_n{nc}"] = s.x[1]
        M[f"_befit_p{nc}"] = s.x
    M["P_befit_order_n"] = math.log2((nfit[0] - nfit[1]) / (nfit[1] - nfit[2]))
    rich = 2 * nfit[-1] - nfit[-2]
    M["v3_richardson_n"] = rich
    M["v3_richardson_est"] = abs(nfit[-1] - nfit[-2])
    M["v3_n_shift_60_in_se"] = (nfit[0] - M["R2_nls_n"]) / M["R2_nls_se_n"]
    M["v3_n_shift_240_in_se"] = (nfit[2] - M["R2_nls_n"]) / M["R2_nls_se_n"]
    M["v3_gap_to_closed_form"] = abs(rich - M["R2_nls_n"])
    return nfit


def rp_orders(cend, cfg, cc, M, tag="t300"):
    """Orders from successive differences of the outlet values on the 15 x 2^k ladder, and the Richardson value."""
    for i in range(2, len(LEVELS)):
        M[f"P_be_order_{tag}_{LEVELS[i - 2]}_{LEVELS[i - 1]}_{LEVELS[i]}"] = math.log2(
            (cend[i - 2] - cend[i - 1]) / (cend[i - 1] - cend[i]))
    rich = 2 * cend[-1] - cend[-2]
    err = [abs(ce - cc[-1]) for ce in cend]
    M["P_be_richardson_t300_n480"] = rich
    M["P_be_richardson_err_rel_n480"] = abs(rich / cc[-1] - 1)
    M["P_be_err_rel_t300_n240"], M["P_be_err_rel_t300_n480"] = err[4] / cc[-1], err[5] / cc[-1]

"""Wen and Chen (1982) freeboard entrainment and elutriation: the correlation, the TDH rules and the batch.

Equations of C. Y. Wen and L. H. Chen, AIChE J. 28(1) (1982) 117-128: the elutriation rate constant from
eqs 10, 12 and 14-17 (pp. 119-120) with U_si = U0 - U_ts, the surface-flux coefficient of eq 6 (p. 119), the
freeboard profile of eq 18 (p. 120), the TDH rules of p. 121, Geldart et al.'s form as printed in Appendix 2
(p. 127) and the batch balance whose dilute form is eq 2 (p. 119). The terminal velocity of a sphere is Grace,
Can. J. Chem. Eng. 64 (1986) 353-363, Table 2 (p. 355): `vt_star` is copied from the E2.3 page (its
``vt_row1``, ``vt_log`` and ``vt``, the same printed coefficients), not imported. Every constant sits in one
parameter dictionary (``st``) that every function takes, so a defect is one changed entry.

The batch is solved two ways: in closed form through the substitution d tau = A dt / W (``batch_exact``), and by
backward-Euler steps solved with ``pymrm.newton`` and a ``pymrm.NumJac`` Jacobian (``BatchElutriation``), the
S1 template. Roots use ``pymrm.checks.find_roots``. Nothing here loads data or plots.
"""

import math
import re

import numpy as np
from pymrm import NumJac, newton
from pymrm.checks import find_roots


# ---------------------------------------------------------------- printed strings
def half_unit(s):
    """Half a unit of the last printed digit of the string ``s`` ('6.72' -> 0.005, '1.34e4' -> 50)."""
    mant, _, exp = s.lower().replace(" x 10^", "e").partition("e")
    exp = int(exp) if exp else 0
    dec = len(mant.split(".")[1]) if "." in mant else 0
    return 0.5 * 10.0 ** (exp - dec)


def num(s):
    """The value of a printed string ('1.64 x 10^-1' -> 0.164)."""
    return float(s.lower().replace(" x 10^", "e"))


def interval(s):
    """Rounding interval [v - h, v + h] of a printed string."""
    v, h = num(s), half_unit(s)
    return v - h, v + h


def overlap(a, b):
    """Length of the overlap of two intervals (negative: the gap between them)."""
    return min(a[1], b[1]) - max(a[0], b[0])


def printed_strings(wc, gr):
    """Collect the printed strings of the two data files into one dictionary.

    Parameters
    ----------
    wc : pandas.DataFrame
        ``wen-chen-1982-printed-tables.csv`` read with ``dtype=str``.
    gr : pandas.DataFrame
        ``grace-1986-table2.csv`` read with ``dtype=str``.

    Returns
    -------
    dict
        ``T1`` {investigator: (runs, average)}, ``T2`` {(U0, row): (dp, exp, cal)}, ``RANGE`` {(lo|hi, q): s},
        ``CONST`` {quantity: s}, ``Dc`` and ``Dc_eq`` (strings), ``GR`` the Grace coefficients as floats.
    """
    t1 = {}
    for inv, g in wc[(wc.table == "T1") & (wc.quantity == "a")].groupby("investigator_or_block", sort=False):
        avg = wc[(wc.table == "T1") & (wc.investigator_or_block == inv) & (wc.quantity == "a_average")]
        t1[inv] = (list(g.printed), avg.printed.iloc[0])
    t2 = {}
    sub = wc[(wc.table == "T2") & (wc.investigator_or_block != "title")]
    for (blk, rw), g in sub.groupby(["investigator_or_block", "row"], sort=False):
        u = blk.split("=")[1].split()[0]
        d = dict(zip(g.quantity, g.printed))
        t2[(u, int(rw) - 1)] = (d["dpi"], d["E_exp"], d["E_cal"])
    title = wc[(wc.table == "T2") & (wc.investigator_or_block == "title")]
    td = dict(zip(title.quantity, title.printed))
    rng = {(r.row, r.quantity): r.printed for r in wc[wc.table == "RANGE"].itertuples()}
    const = dict(zip(wc[wc.table == "CONST"].quantity, wc[wc.table == "CONST"].printed))
    return {"T1": t1, "T2": t2, "RANGE": rng, "CONST": const, "Dc": td["Dc"], "Dc_eq": td["Dc_equivalent_assumed"],
            "GR": grace_coefficients(gr)}


def grace_coefficients(gr):
    """Grace (1986) Table 2 coefficients parsed from the printed equation strings (signs as printed)."""
    eq = {r.row: r.printed for r in gr[gr.quantity == "equation"].itertuples()}
    rng = {r.row: r.printed for r in gr[gr.quantity == "dstar_range"].itertuples()}
    r1 = eq["1"]
    div = float(re.search(r"\(d\*\)\^2/(\d+)", r1).group(1))
    terms = re.findall(r"([+-])\s*(\d+\.\d+) x 10\^(-?\d+) \(d\*\)\^(\d+)", r1)
    poly = {int(p): (1.0 if s == "+" else -1.0) * float(m) * 10.0 ** int(e) for s, m, e, p in terms}
    out = {"div": div, "a5": poly[5], "a8": poly[8], "a11": poly[11]}
    for k in ("2", "3", "4"):
        rhs = eq[k].split("=")[1].replace(" ", "")
        c = {}
        for s, m, w, p in re.findall(r"([+-]?)(\d+\.\d+)(w(?:\^(\d))?)?", rhs):
            power = 0 if not w else (int(p) if p else 1)
            c[power] = (-1.0 if s == "-" else 1.0) * float(m)
        out[f"r{k}"] = tuple(c[i] for i in range(len(c)))
    out["d1"] = float(rng["1"].replace("<=", ""))
    out["d2"] = float(rng["2"].split("to")[1])
    out["d3"] = float(rng["3"].split("to")[1])
    return out


# ---------------------------------------------------------------- terminal velocity (Grace 1986, Table 2)
def vt_row1(gt, d):
    return d ** 2 / gt["div"] + gt["a5"] * d ** 5 + gt["a8"] * d ** 8 + gt["a11"] * d ** 11


def vt_log(gt, d, row):
    w = math.log10(d)
    return 10.0 ** sum(c * w ** i for i, c in enumerate(gt[f"r{row}"]))


def vt_star(gt, d):
    """Grace (1986) Table 2: v* of a sphere at d*, piece by piece (copied from E2.3)."""
    if d <= gt["d1"]:
        return vt_row1(gt, d)
    if d <= gt["d2"]:
        return vt_log(gt, d, 2)
    if d <= gt["d3"]:
        return vt_log(gt, d, 3)
    return vt_log(gt, d, 4)


def dlnvt_dlnd(gt, d):
    """d ln v*/d ln d* of the same piece (analytic)."""
    if d <= gt["d1"]:
        dv = 2 * d / gt["div"] + 5 * gt["a5"] * d ** 4 + 8 * gt["a8"] * d ** 7 + 11 * gt["a11"] * d ** 10
        return d * dv / vt_row1(gt, d)
    row = 2 if d <= gt["d2"] else (3 if d <= gt["d3"] else 4)
    w = math.log10(d)
    return sum(i * c * w ** (i - 1) for i, c in enumerate(gt[f"r{row}"]) if i > 0)


def dstar(dp, st):
    """Dimensionless diameter d* = d_p [rho_g g (rho_s - rho_g)/mu^2]^(1/3)."""
    return dp * (st["rho_g"] * st["g"] * (st["rho_s"] - st["rho_g"]) / st["mu"] ** 2) ** (1.0 / 3.0)


def terminal_velocity(dp, st):
    """U_ts (m/s) of a sphere by Grace's Table 2, times ``st['ut_scale']`` (1 by default)."""
    drho = st["rho_s"] - st["rho_g"]
    vs = vt_star(st["GR"], dstar(dp, st))
    return st.get("ut_scale", 1.0) * vs / (st["rho_g"] ** 2 / (st["mu"] * st["g"] * drho)) ** (1.0 / 3.0)


# ---------------------------------------------------------------- the elutriation rate constant (eqs 10-17)
# codehealth: allow params -- size, velocity, the state and two switches of one evaluation
def correlation(dp, U0, st, ut=None, dilute=False):
    """Eqs 10, 12, 14-17 with U_si = U0 - U_ts.

    Parameters
    ----------
    dp, U0 : float
        Particle size (m) and superficial gas velocity (m/s).
    st : dict
        State and constants: Dc, rho_s, rho_g, mu, g, c14, c15, c16, p14, p15, n12, GR.
    ut : float, optional
        Terminal velocity; Grace's Table 2 when omitted.
    dilute : bool
        Replace 1 - eps by its small-x form x/n12 (an upper bound of the exact form).

    Returns
    -------
    dict
        E (kg/(m2 s)), eps, one_m_eps, rep, repc, Z, lam, x, ut, du, branch (14 or 15). E = 0 when
        U0 <= U_ts (no carry-over; no negative power is taken).
    """
    ut = terminal_velocity(dp, st) if ut is None else ut
    du = U0 - ut
    repc = st["c16"] / st["Dc"]                                            # eq 16
    if du <= 0.0:
        return {"E": 0.0, "eps": 1.0, "one_m_eps": 0.0, "rep": 0.0, "repc": repc, "Z": math.nan,
                "lam": math.nan, "x": 0.0, "ut": ut, "du": du, "branch": 0}
    rep = st["rho_g"] * du * dp / st["mu"]                                 # eq 17
    branch = 14 if rep <= repc else 15
    if branch == 14:
        Z = st["c14"] * rep ** st["p14"] * st["Dc"] ** 2                   # eq 14
    else:
        Z = st["c15"] * rep ** st["p15"] * st["Dc"]                        # eq 15
    lam = Z * dp ** 2 / st["rho_s"] * (st["rho_g"] / st["mu"]) ** 2.5      # Z = lambda rho_s/dp^2 (mu/rho_g)^2.5
    x = lam * du ** 2 / (2.0 * st["g"] * st["Dc"])
    # eq 12; 1 - eps ~ 3e-3, so it is formed without the cancellation of 1 - (1 + x)^(-1/4.7)
    ome = x / st["n12"] if dilute else -math.expm1(-math.log1p(x) / st["n12"])
    E = st.get("E_scale", 1.0) * st["rho_s"] * ome * du                    # eq 10
    return {"E": E, "eps": 1.0 - ome, "one_m_eps": ome, "rep": rep, "repc": repc, "Z": Z, "lam": lam, "x": x,
            "ut": ut, "du": du, "branch": branch}


# codehealth: allow params -- size, velocity and the state of one evaluation
def E_of(dp, U0, st, **kw):
    """The elutriation rate constant E (kg/(m2 s)) alone."""
    return correlation(dp, U0, st, **kw)["E"]


def elasticity_x(x, n):
    """e = d ln(1 - eps)/d ln x of eq 12, in (0, 1]; 1 in the dilute limit."""
    if x == 0.0:
        return 1.0
    ome = -math.expm1(-math.log1p(x) / n)
    return (x / n) * math.exp(-(1.0 / n + 1.0) * math.log1p(x)) / ome


def _pbranch(r, st):
    return st["p14"] if r["branch"] == 14 else st["p15"]


def slope_dp(dp, U0, st):
    """d ln E/d ln d_p (analytic), with U_ts following Grace's Table 2.

    ln x = const + (p + 2)(ln d_p + ln(U0 - U_ts)) with p the branch exponent, so
    d ln E/d ln d_p = e (p + 2)(1 - s) - s with s = -d ln(U0 - U_ts)/d ln d_p.
    """
    r = correlation(dp, U0, st)
    s = r["ut"] * dlnvt_dlnd(st["GR"], dstar(dp, st)) / r["du"]
    q = _pbranch(r, st) + 2.0
    return elasticity_x(r["x"], st["n12"]) * q * (1.0 - s) - s


def velocity_exponent(dp, U0, st, ut=None):
    """n = d ln E/d ln U0 at fixed U_ts (analytic): (U0/(U0 - U_ts))(1 + (p + 2) e)."""
    r = correlation(dp, U0, st, ut=ut)
    return U0 / r["du"] * (1.0 + (_pbranch(r, st) + 2.0) * elasticity_x(r["x"], st["n12"]))


def log_slope_fd(fun, x, h=1e-5):
    """Central difference of ln fun in ln x (a second route for the analytic slopes)."""
    return (math.log(fun(x * (1 + h))) - math.log(fun(x * (1 - h)))) / (math.log(1 + h) - math.log(1 - h))


def geldart(dp, U0, st):
    """Geldart et al. (1979) as printed in Appendix 2 with rho_e = rho_g: E = 23.7 rho_g U0 exp(-5.4 U_ts/U0)."""
    return st["geld_c"] * st["rho_g"] * U0 * math.exp(-st["geld_k"] * terminal_velocity(dp, st) / U0)


def eq6_coefficient(st):
    """3.07e-9 rho_g^3.5 g^0.5/mu^2.5: the coefficient of Fig. 2's line F0/(A D_B) = C (U0 - Umf)^2.5."""
    return st["c6"] * st["rho_g"] ** 3.5 * st["g"] ** 0.5 / st["mu"] ** 2.5


def d_area(a, b):
    """Area-equivalent diameter of an a x b rectangle."""
    return math.sqrt(4.0 * a * b / math.pi)


def d_hydraulic(a, b):
    """Hydraulic diameter 2ab/(a + b) of an a x b rectangle."""
    return 2.0 * a * b / (a + b)


# ---------------------------------------------------------------- freeboard profile and TDH (eq 18, p. 121)
def tdh_wen_chen(r, a, f=0.01):
    """Height where F - F_inf = f F_inf by eq 18, r = F0/F_inf."""
    return math.log((r - 1.0) / f) / a


def tdh_tanaka(r, a, f=0.01):
    """Height where F = f F0 by eq 18 (Tanaka and Shinohara as quoted on p. 121); nan when f r <= 1."""
    return math.log((r - 1.0) / (f * r - 1.0)) / a if f * r > 1.0 else math.nan


def eq18_over_finf(h, r, a):
    """F/F_inf = 1 + (r - 1) exp(-a h) (eq 18)."""
    return 1.0 + (r - 1.0) * math.exp(-a * h)


# codehealth: allow params -- the find_roots arguments passed through
def unique_root(f, lo, hi, n_scan=64, log=False, xtol=1e-15):
    """The single root of ``f`` on [lo, hi] by ``find_roots``; raises unless exactly one exists."""
    res = find_roots(f, lo, hi, n_scan=n_scan, log=log, xtol=xtol)
    if len(res["roots"]) != 1:
        raise ValueError(f"expected one root on [{lo:g}, {hi:g}], found {res['roots']} ({res['message']})")
    return res["roots"][0]


# ---------------------------------------------------------------- batch elutriation, exact (page's balance)
def theta_of_tau(tau, E, w0):
    """theta = A t/W0 at transformed time tau: sum_i w_i0 (1 - exp(-E_i tau))/E_i (+ w_i0 tau for E_i = 0)."""
    return sum(w * tau if e == 0.0 else w * (-math.expm1(-e * tau)) / e for e, w in zip(E, w0))


def fines_left(tau, E, w0, nf=4):
    """Fraction of the initial fines (the first ``nf`` cuts) left at tau."""
    return sum(w0[i] * math.exp(-E[i] * tau) for i in range(nf)) / sum(w0[:nf])


def batch_exact(E, w0, theta):
    """Exact state of dw_i/dtheta = -E_i w_i/W at theta: tau by one root of theta(tau) = theta."""
    tau = unique_root(lambda t: theta_of_tau(t, E, w0) - theta, 0.0, 50.0 * theta / min(w0))
    return tau, np.asarray(w0) * np.exp(-np.asarray(E) * tau)


def fines90(E, w0, nf=4):
    """tau at which 90 % of the fines are gone, and theta there (exact); eq 2 with W fixed gives theta = tau."""
    tau = unique_root(lambda t: fines_left(t, E, w0, nf) - 0.1, 0.0, 50.0)
    return tau, theta_of_tau(tau, E, w0)


def radau_route(E, w0, theta, rtol=1e-12):
    """The same balance by scipy's Radau (a general solver, the second route)."""
    from scipy.integrate import solve_ivp
    E = np.asarray(E, float)
    sol = solve_ivp(lambda t, w: -E * w / w.sum(), (0.0, theta), np.asarray(w0, float), method="Radau",
                    rtol=rtol, atol=1e-15)
    if sol.status != 0:
        raise RuntimeError(f"Radau: {sol.message}")
    return sol.y[:, -1]


# ---------------------------------------------------------------- batch elutriation in pymrm (S1 template)
class BatchElutriation:
    """dw_i/dtheta = -E_i w_i/W, W = sum_i w_i, by implicit steps solved with ``pymrm.newton``.

    One point, ``n`` fields: the state has shape ``(1, n)`` and ``NumJac((1, n))`` couples the field axis in
    full (W couples every cut). ``theta_s`` = 1 is backward Euler, 0.5 Crank-Nicolson. The elutriated mass
    M_out is accumulated from the same implicit fluxes, so sum(w) + M_out = 1 holds to the newton residual
    (the round-off companion); ``outflow_explicit`` takes M_out from the old state instead (a defect).
    """

    # codehealth: allow params -- rates, initial state, scheme and two solver switches
    def __init__(self, E, w0, theta_s=1.0, outflow_explicit=False, tol=1e-15):
        self.E = np.asarray(E, float).reshape(1, -1)
        self.w0 = np.asarray(w0, float).reshape(1, -1)
        self.n = self.E.shape[1]
        self.theta_s, self.outflow_explicit, self.tol = theta_s, outflow_explicit, tol
        self.numjac = NumJac((1, self.n))          # one point, all fields coupled through W

    def rate(self, w):
        return -self.E * w / w.sum()

    def step(self, w, dt):
        """One implicit step from ``w`` over ``dt``; returns the new state and the newton result."""
        f_old = self.rate(w)

        def residual(y):
            return y - w - dt * (self.theta_s * self.rate(y) + (1.0 - self.theta_s) * f_old)

        def fun(z):
            g, jac = self.numjac(residual, z.reshape(1, self.n))
            return g.ravel(), jac

        sol = newton(fun, w.ravel().copy(), tol=self.tol, maxfev=50, stagnation=True)
        if not sol.success:
            raise RuntimeError(f"newton failed: {sol.message}")
        return sol.x.reshape(1, self.n), sol

    def march(self, dt, nsteps):
        """``nsteps`` steps of ``dt`` from w0: theta, the states, M_out and the largest companion."""
        w = self.w0.copy()
        th, ws, mout, comp, nit = [0.0], [w.ravel().copy()], [0.0], 0.0, 0
        for k in range(nsteps):
            y, sol = self.step(w, dt)
            nit = max(nit, sol.nit)
            if self.outflow_explicit:
                out = -dt * self.rate(w).sum()
            else:
                out = -dt * (self.theta_s * self.rate(y) + (1.0 - self.theta_s) * self.rate(w)).sum()
            mout.append(mout[-1] + out)
            w = y
            ws.append(w.ravel().copy())
            th.append((k + 1) * dt)
            comp = max(comp, abs(w.sum() + mout[-1] - 1.0))
        return {"theta": np.array(th), "w": np.array(ws), "mout": np.array(mout), "companion": comp, "nit": nit}

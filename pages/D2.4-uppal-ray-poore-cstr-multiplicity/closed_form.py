"""The closed forms printed by Uppal, Ray and Poore (1974) and the page's second routes for them.

Equation numbers are the paper's (journal pages 969 to 973). Routes:

* route 1, the paper's closed forms: Eqs 8 to 14 (folds), 19, 20, 23 to 29 (Hopf points and region lines), 31 to 33
  (direction of the periodic branch, gamma -> infinity only);
* route 2, without those forms except as stated below: the complex-step Jacobian of ``model.rhs`` on the steady-state branch, whose roots
  of det J and tr J (``pymrm.checks.find_roots``) are the folds and Hopf points, and the first Lyapunov coefficient
  (Kuznetsov, *Elements of Applied Bifurcation Theory*, Eq. 3.20) for the direction of the periodic branch.

Eqs 3 and 4 and Eq 7 (the linear identity B f1 - f2 = 0 at a steady state) are shared by both routes, and
with them the relation for Da at a given conversion (Eq 8). The Lyapunov coefficient is evaluated at the Hopf conversions
of route 1 (``s_eq23``).
"""
import math
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

import numpy as np
from pymrm.checks import find_roots

import model as M

INF = math.inf
TOL = 1e-9  # the agreement gate of the page: relative gap per point


def rel(a, b):
    return abs(a - b) / abs(b)


def _ig(par):
    return 0.0 if np.isinf(par["gamma"]) else 1.0 / par["gamma"]


def _K(par):
    """K = 1 + beta + beta x2c/gamma, the bracket that recurs in Eqs 9 to 12."""
    return 1.0 + par["beta"] + par["beta"] * par["x2c"] * _ig(par)


# ---------------------------------------------------------------- route 1: folds (Eqs 8 to 14)
def Da_eq8(x, par):
    """Eq 8: the steady-state curve Da(x1s)."""
    ig, b, c, B = _ig(par), par["beta"], par["x2c"], par["B"]
    num = B * x + b * c
    return x / (1.0 - x) * math.exp(-num / ((1.0 + b) + ig * num))


def fold_quadratic(par, printed_constant=False):
    """Coefficients (a, b, c) of the quadratic in the numerator of Eq 9.

    ``printed_constant=True`` keeps the constant term as printed, 1 + beta + beta x2c^2/gamma; the corrected one is K^2
    (it is the constant of Eq 19, p. 971, and the one for which Eq 11 equals b^2 - 4ac).
    """
    ig, b, B = _ig(par), par["beta"], par["B"]
    K = _K(par)
    a = B ** 2 * ig ** 2 + B * (1.0 + b)
    bq = 2.0 * K * B * ig - B * (1.0 + b)
    cq = (1.0 + b + b * par["x2c"] ** 2 * ig) if printed_constant else K ** 2
    return a, bq, cq


def m_eq9(par, printed_constant=False):
    """Roots of the Eq 9 quadratic: the folds m1 < m2 (empty when they are not real)."""
    a, bq, cq = fold_quadratic(par, printed_constant)
    d = bq * bq - 4.0 * a * cq
    if d < 0:
        return []
    return [(-bq - math.sqrt(d)) / (2 * a), (-bq + math.sqrt(d)) / (2 * a)]


def m_eq10(par, printed_factor_2=False):
    """Eqs 10 and 11. ``printed_factor_2=True`` keeps the leading 2 of the numerator of Eq 10 as printed (the corrected
    numerator is -B[...]). Returns ``[m1, m2]`` or ``[]`` when D_m < 0."""
    ig, b, c, B = _ig(par), par["beta"], par["x2c"], par["B"]
    K = _K(par)
    Dm = B * (B * (2 * b * c * ig ** 2 + (2 * ig - 1) * (1 + b)) ** 2 - 4 * K ** 2 * (B * ig ** 2 + (1 + b)))  # Eq 11
    if Dm < 0:
        return []
    lead = 2.0 if printed_factor_2 else 1.0
    num = -lead * B * (2 * ig * K - (1 + b))
    den = 2 * (B ** 2 * ig ** 2 + B * (1 + b))
    return [(num - math.sqrt(Dm)) / den, (num + math.sqrt(Dm)) / den]


def B_M_eq12(par):
    """Eq 12 (line M at finite gamma; Eqs 13 and 14 are its x2c = 0 and gamma -> infinity cases)."""
    ig, b = _ig(par), par["beta"]
    K = _K(par)
    return 4.0 * K ** 2 / ((1.0 + b) - 4.0 * K * ig)


def B_M_eq9_printed(par, lo=1.0, hi=16.0):
    """B at which the discriminant of the Eq 9 quadratic with its printed constant vanishes (one root in [lo, hi])."""
    def disc(B):
        a, bq, cq = fold_quadratic({**par, "B": B}, printed_constant=True)
        return bq * bq - 4 * a * cq
    return one_root(disc, lo, hi)


# ---------------------------------------------------------------- route 1: stability (Eqs 19, 20, 23 to 29)
def _Q(x, par):
    x2 = (par["B"] * x + par["beta"] * par["x2c"]) / (1.0 + par["beta"])
    return (1.0 - x) * (1.0 + _ig(par) * x2) ** 2


def det_eq19(x, par):
    """Eq 19: det A on the branch, as a function of x1s."""
    ig, b, B = _ig(par), par["beta"], par["B"]
    K = _K(par)
    return ((B ** 2 * ig ** 2 + B * (1 + b)) * x ** 2 + (2 * B * ig * K - B * (1 + b)) * x + K ** 2) / (_Q(x, par) * (1 + b))


def tr_eq20(x, par):
    """Eq 20: tr A on the branch, as a function of x1s."""
    ig, b, c, B = _ig(par), par["beta"], par["x2c"], par["B"]
    num = (B ** 2 * ig ** 2 / (1 + b) * x ** 3
           - (B + (2 + b) * B ** 2 * ig ** 2 / (1 + b) ** 2 - 2 * B * ig - 2 * b * c * B * ig ** 2 / (1 + b)) * x ** 2
           + (B + (1 + b) - 2 * (2 + b) * B * ig / (1 + b) - 2 * b * c * B * (2 + b) * ig ** 2 / (1 + b) ** 2
              + 2 * b * c * ig + (b * c) ** 2 * ig ** 2 / (1 + b)) * x
           - ((2 + b) + 2 * (2 + b) * b * c * ig / (1 + b) + (2 + b) * (b * c * ig / (1 + b)) ** 2))
    return num / _Q(x, par)


def cubic_coeffs(par):
    """a2, a1, a0 of Eq 23, from Eqs 27, 26 and 25 (finite gamma)."""
    g, b, c, B = par["gamma"], par["beta"], par["x2c"], par["B"]
    a0 = -((2 + b) * (1 + b) * g ** 2 / B ** 2 + 2 * (2 + b) * b * c * g / B ** 2 + (2 + b) / (1 + b) * (b * c / B) ** 2)
    a1 = (g ** 2 * (1 + b) / B + (1 + b) ** 2 * g ** 2 / B ** 2 - 2 * (2 + b) * g / B
          - 2 * b * c * (2 + b) / (B * (1 + b)) + 2 * b * c * (1 + b) * g / B ** 2 + (b * c / B) ** 2)
    a2 = -(g ** 2 * (1 + b) / B + (2 + b) / (1 + b) - 2 * (1 + b) * g / B - 2 * b * c / B)
    return a2, a1, a0


def s_eq23(par):
    """Roots s1 < s2 of Eq 23 in (0, 1). At gamma -> infinity the cubic reduces to
    B x^2 - (B + 1 + beta) x + (2 + beta) = 0 for every x2c, because each x2c term of Eq 20 carries 1/gamma
    (derived from Eq 20, not printed)."""
    b, B = par["beta"], par["B"]
    if np.isinf(par["gamma"]):
        d = (B + 1 + b) ** 2 - 4 * B * (2 + b)
        if d < 0:
            return []
        return [((B + 1 + b) - math.sqrt(d)) / (2 * B), ((B + 1 + b) + math.sqrt(d)) / (2 * B)]
    r = np.roots([1.0, *cubic_coeffs(par)])
    return sorted(float(z.real) for z in r if abs(z.imag) < 1e-12 and 0.0 < z.real < 1.0)


def eq24(par):
    """Eq 24: vanishes when the cubic of Eq 23 has a double root (line S)."""
    a2, a1, a0 = cubic_coeffs(par)
    return (2 * a2 ** 3 - 9 * a2 * a1 + 27 * a0) ** 2 / 4 + (3 * a1 - a2 ** 2) ** 3


def B_S_eq28(beta):
    """Eq 28 (gamma -> infinity)."""
    return 3 + beta + 2 * math.sqrt(2 + beta)


def B_SM_eq29(beta):
    """Eq 29 (gamma -> infinity)."""
    return (1 + beta) ** 3 / beta


def delta_bracket(x, beta, B, b_shift=-1.0):
    """Braces of Eqs 31 and 32 at a Hopf point ``x`` (gamma -> infinity, x2c = 0) and omega^2 of Eq 33.
    delta1 is the braces at s1, delta2 minus the braces at s2. ``b_shift`` is the constant added to b_i in the first
    term (the printed -1)."""
    bi = B * x - (1 + beta)
    w2 = (B * x * x - bi) * bi
    return w2 * (bi + b_shift) + (2 * bi - B * x) - (2 * bi - B * x) ** 2, w2


# ---------------------------------------------------------------- route 2
def one_root(f, lo, hi, n_scan=64, xtol=1e-13):
    """The single root of ``f`` on [lo, hi]; raises unless ``find_roots`` returns exactly one."""
    r = find_roots(f, lo, hi, n_scan=n_scan, xtol=xtol)["roots"]
    if len(r) != 1:
        raise RuntimeError(f"expected one root in [{lo}, {hi}], found {len(r)}: {r}")
    return float(r[0])


def jac_cs(x1, par, Da=None, h=1e-30):
    """Complex-step Jacobian of ``model.rhs`` at the branch point with conversion ``x1`` (Eq 7 and f1 = 0 for the state)."""
    y, Dab = M.branch_point(x1, par)
    Da = Dab if Da is None else Da
    J = np.empty((2, 2))
    for j in range(2):
        yc = y.astype(complex)
        yc[j] += 1j * h
        J[:, j] = M.rhs(yc, Da, par).imag / h
    return J


def detJ(x1, par):
    return float(np.linalg.det(jac_cs(x1, par)))


def trJ(x1, par):
    return float(np.trace(jac_cs(x1, par)))


def roots_on_branch(fun, par, n_scan=2000, lo=1e-6, hi=1.0 - 1e-6):
    return [float(r) for r in find_roots(lambda x: fun(x, par), lo, hi, n_scan=n_scan, xtol=1e-14)["roots"]]


def folds_route2(par, n_scan=2000):
    return roots_on_branch(detJ, par, n_scan)


def hopf_route2(par, n_scan=2000):
    return roots_on_branch(trJ, par, n_scan)


def _extreme(fun, par, sign, n=481, lo=0.02, hi=0.98):
    """Largest ``sign * fun`` over the branch: a scan of the whole window, refined by bounded maximisation."""
    from scipy.optimize import minimize_scalar
    xs = np.linspace(lo, hi, n)
    v = [sign * fun(x, par) for x in xs]
    k = int(np.argmax(v))
    r = minimize_scalar(lambda x: -sign * fun(x, par), bounds=(xs[max(k - 1, 0)], xs[min(k + 1, n - 1)]),
                        method="bounded", options={"xatol": 1e-13})
    return -r.fun


def B_M_route2(par, lo, hi):
    """B where min over the branch of det J reaches zero (the cusp where the folds merge)."""
    return one_root(lambda B: -_extreme(detJ, {**par, "B": B}, -1.0), lo, hi)


def B_S_route2(par, lo, hi):
    """B where max over the branch of tr J reaches zero (the trace roots merge)."""
    return one_root(lambda B: _extreme(trJ, {**par, "B": B}, 1.0), lo, hi)


def B_SM_route2(par, lo, hi):
    """B where tr J vanishes at the lower fold (s1 = m1), the folds taken from route 2."""
    return one_root(lambda B: trJ(folds_route2({**par, "B": B}, 300)[0], {**par, "B": B}), lo, hi, n_scan=32)


def l1_kuznetsov(x, beta, B):
    """First Lyapunov coefficient at the Hopf point with conversion ``x`` (gamma -> infinity, x2c = 0); nan on a saddle."""
    par = {"gamma": INF, "x2c": 0.0, "beta": beta, "B": B}
    xv, Da = M.branch_point(x, par)
    E = Da * math.exp(xv[1])          # Da e^{x2}
    gq = x                            # r = Da (1 - x1) e^{x2} equals x1 at a steady state
    A = np.array([[-1 - E, gq], [-B * E, -(1 + beta) + B * gq]])
    w2 = np.linalg.det(A)
    if w2 <= 0:
        return math.nan
    w = math.sqrt(w2)
    ev, V = np.linalg.eig(A)
    q = V[:, int(np.argmax(ev.imag))]
    q = q / math.sqrt(np.vdot(q, q).real)
    evT, W = np.linalg.eig(A.T)
    p = W[:, int(np.argmin(evT.imag))]
    p = p / np.conj(np.vdot(p, q))
    H = np.array([[0.0, -E], [-E, gq]])           # second derivatives of r
    T = np.zeros((2, 2, 2))
    T[0, 1, 1] = T[1, 0, 1] = T[1, 1, 0] = -E     # third derivatives of r
    T[1, 1, 1] = gq

    def Bf(u, v):
        s = u @ H @ v
        return np.array([s, B * s])

    def Cf(u, v, z):
        s = np.einsum("ijk,i,j,k", T, u, v, z)
        return np.array([s, B * s])

    qb = np.conj(q)
    h11 = np.linalg.solve(A, Bf(q, qb))
    h20 = np.linalg.solve(2j * w * np.eye(2) - A, Bf(q, q))
    val = np.vdot(p, Cf(q, q, qb)) - 2 * np.vdot(p, Bf(q, h11)) + np.vdot(p, Bf(qb, h20))
    return float(val.real / (2 * w))


# ---------------------------------------------------------------- regions (Fig. 2 ordering rule) and printed digits
def region(m, s):
    """Region of Figs. 2 and 4 from the ordering of the folds m and the Hopf points s."""
    if not m and not s:
        return "I"
    if m and not s:
        return "IIa"
    if not m and s:
        return "V"
    m1, m2 = m
    s1, s2 = s
    if m1 < s1 < s2 < m2:
        return "IIb"
    if m1 < s1 < m2 < s2:
        return "III"
    if s1 < m1 < m2 < s2:
        return "IV"
    if m1 < m2 < s1 < s2:
        return "VI"
    return "?"


def region_at(par):
    return region(m_eq10(par), s_eq23(par))


def cell_test(computed, printed):
    """Half-units of the last printed digit, rounding and truncation tests, margin to the nearest decision boundary.

    ``printed`` is the string as printed. The half-unit count is (computed - printed)/(half a unit of its last digit);
    rounding holds when |count| <= 1, truncation when 0 <= count < 2; the margin is the distance of the count
    to the nearest boundary (|count| = 1, 0, 2).
    """
    Pd = Decimal(printed)
    q = Decimal(1).scaleb(Pd.as_tuple().exponent)
    C = Decimal(repr(float(computed)))
    hu = float((C - Pd) / (q / 2))
    rnd = C.quantize(q, ROUND_HALF_UP) == Pd
    trc = C.quantize(q, ROUND_DOWN) == Pd
    margin = min(abs(abs(hu) - 1.0), abs(hu), abs(hu - 2.0))
    return hu, bool(rnd), bool(trc), margin


def printed_equal(value, printed):
    """True when ``value`` rounds to the printed string (half-unit rule)."""
    return cell_test(value, printed)[1]


# ---------------------------------------------------------------- Table 1
PT = ("m1", "m2", "s1", "s2")
DA_NAME = {"m1": "Da1", "m2": "Da2", "s1": "Da3", "s2": "Da4"}


def table1_study(table_str, par_of=None, fold_fn=None):
    """Compute every Table 1 cell from the closed forms and judge it against the printed string.

    Parameters
    ----------
    table_str : DataFrame of Table 1 read with ``dtype=str``.
    par_of : callable ``case -> par`` (default: ``model.case_par``).
    fold_fn : callable ``par -> [m1, m2]`` (default Eq 10); a break row passes a printed form.

    Returns
    -------
    dict with ``cells`` (list of dicts), counts, ``points`` (per case the computed m, s), ``regions`` matches.
    """
    par_of = par_of or M.case_par
    fold_fn = fold_fn or m_eq10
    cells, points, n_region = [], {}, 0
    for r in table_str.itertuples():
        k = int(r.case)
        par = par_of(k)
        m, s = fold_fn(par), s_eq23(par)
        points[k] = {"m": m, "s": s, "par": par}
        n_region += int(region(m, s) == r.region)
        pts = {"m1": m[0] if m else None, "m2": m[1] if m else None, "s1": s[0] if s else None, "s2": s[1] if s else None}
        for pt in PT:
            printed_x, printed_da = getattr(r, pt), getattr(r, DA_NAME[pt])
            x = pts[pt]
            if isinstance(printed_x, float) or printed_x == "" or printed_x != printed_x:
                continue
            if x is None:
                cells.append({"case": k, "point": pt, "quantity": pt, "printed": printed_x, "computed": math.nan,
                              "halfunits": math.nan, "round": False, "trunc": False, "cut_off": False, "margin": math.nan})
                cells.append({"case": k, "point": pt, "quantity": DA_NAME[pt], "printed": printed_da, "computed": math.nan,
                              "halfunits": math.nan, "round": False, "trunc": False, "cut_off": False, "margin": math.nan})
                continue
            for qty, comp, ps in ((pt, x, printed_x), (DA_NAME[pt], Da_eq8(x, par), printed_da)):
                hu, rnd, trc, mg = cell_test(comp, ps)
                cells.append({"case": k, "point": pt, "quantity": qty, "printed": ps, "computed": comp,
                              "halfunits": hu, "round": rnd, "trunc": trc and not rnd, "cut_off": trc, "margin": mg})
    n_round = sum(c["round"] for c in cells)
    n_trunc = sum(c["trunc"] for c in cells)
    n_cut = sum(c["cut_off"] for c in cells)          # equal to the computed value cut off after the last printed digit
    n_neither = sum((not c["round"]) and (not c["trunc"]) for c in cells)
    fin = [c["margin"] for c in cells if math.isfinite(c["margin"])]
    return {"cells": cells, "n_cells": len(cells), "round": n_round, "trunc_only": n_trunc, "cut_off": n_cut, "neither": n_neither,
            "min_margin": min(fin) if fin else math.nan, "points": points, "regions_match": n_region}


def hopf_points(table_study, signs, b_shift=-1.0):
    """Direction of the periodic branch at every Hopf point of Table 1: Eqs 31 and 32, the Lyapunov coefficient and
    the printed sign. ``signs`` maps (case, 1 or 2) to the printed sign (+1 or -1) or None."""
    out = []
    for k, p in table_study["points"].items():
        beta, B = p["par"]["beta"], p["par"]["B"]
        for i, x in enumerate(p["s"], start=1):
            br, w2 = delta_bracket(x, beta, B, b_shift)
            if w2 <= 0:  # a saddle: s lies between the folds and no Hopf bifurcation
                continue
            delta = br if i == 1 else -br
            l1 = l1_kuznetsov(x, beta, B)
            out.append({"case": k, "i": i, "x": x, "delta": delta, "l1": l1, "omega2": w2,
                        "sign_printed": signs.get((k, i)), "sign_agree": bool(np.sign(br) == -np.sign(l1))})
    return out


def parse_signs(table_str):
    """Printed signs of delta1, delta2 from the ``delta_signs`` column (``delta2>0`` or ``delta1<0;delta2<0``)."""
    out = {}
    for r in table_str.itertuples():
        for part in r.delta_signs.split(";"):
            part = part.strip()
            i = int(part[5])
            out[(int(r.case), i)] = 1 if part[6] == ">" else -1
    return out


# ---------------------------------------------------------------- gamma = 40 against infinity (a page choice)
def gamma_critical(k, region_printed, g_lo=40.0, g_hi=1e7, x2c=0.0):
    """Smallest gamma above which Table 1 case ``k`` has its printed region at x2c = 0, as a root of a +-1 label."""
    def lab(g):
        return 1.0 if region_at(M.case_par(k, g, x2c)) == region_printed else -1.0
    r = find_roots(lab, g_lo, g_hi, n_scan=400, log=True, xtol=1e-9)["roots"]
    if len(r) != 1:
        raise RuntimeError(f"case {k}: {len(r)} region changes between gamma {g_lo} and {g_hi}")
    return float(r[0])


# ---------------------------------------------------------------- limit-cycle reference (check rows only)
def cycle_reference(par, Da, y0, t_end=400.0, rtol=1e-12):
    """Period, amplitude of x1 (max x1 minus x1s) and of x2 on the stable cycle reached from ``y0``: DOP853 events."""
    res = M.march_ode(y0, Da, par, t_end, rtol=rtol)
    if res["status"] != 0 or res["escaped"]:
        raise RuntimeError("reference march did not finish")
    T = np.diff(res["t_max"])
    if abs(T[-1] - T[-10]) > 1e-9 * T[-1]:
        raise RuntimeError("cycle not converged")
    xs = steady_x1(par, Da)
    x2s = (par["B"] * xs + par["beta"] * par["x2c"]) / (1 + par["beta"])
    return T[-1], res["y_max"][-1, 0] - xs, res["y_max2"][-1, 1] - x2s, xs


def steady_x1(par, Da):
    return one_root(lambda x: math.log(M.branch_point(x, par)[1] / Da), 1e-9, 1 - 1e-9, n_scan=64, xtol=1e-16)


# ---------------------------------------------------------------- the check-value rows
def check_rows(table_str, printed_str):
    """Every row of data/check_values.csv, computed by the page's own closed forms (route 1) and Table 1 judgement.

    ``table_str`` is Table 1 and ``printed_str`` the printed caption values, both read with ``dtype=str``.
    """
    R = {}
    P = M.TEST_PAR
    m = m_eq10(P)
    s = s_eq23(P)
    for i in (0, 1):
        R[f"P_m{i + 1}"] = m[i]
        R[f"P_Da{i + 1}"] = Da_eq8(m[i], P)
        R[f"P_s{i + 1}"] = s[i]
        R[f"P_Da{i + 3}"] = Da_eq8(s[i], P)
        R[f"P_omega{i + 1}"] = math.sqrt(det_eq19(s[i], P))
    pm = m_eq10(P, printed_factor_2=True)
    R["P_m1_eq10_as_printed"], R["P_m2_eq10_as_printed"] = pm
    pq = m_eq9(P, printed_constant=True)
    R["P_m1_eq9_as_printed"], R["P_m2_eq9_as_printed"] = pq
    R["P_B_M_eq9_as_printed"] = B_M_eq9_printed(P)
    R["P_detA_x0p45_eq19"] = det_eq19(0.45, P)
    R["P_trA_x0p45_eq20"] = tr_eq20(0.45, P)
    R["P_B_M_eq12"] = B_M_eq12(P)
    R["P_B_S_eq24"] = one_root(lambda B: eq24({**P, "B": B}), 8.0, 14.0)

    def sm_closed(B):
        q = {**P, "B": B}
        a2, a1, a0 = cubic_coeffs(q)
        x = m_eq10(q)[0]
        return x ** 3 + a2 * x ** 2 + a1 * x + a0
    R["P_B_SM_s1_eq_m1"] = one_root(sm_closed, P["B"], 40.0, n_scan=32)

    inf3 = {"gamma": INF, "x2c": 0.0, "beta": 3.0, "B": 0.0}
    R["INF_B_M_beta3_eq14"] = 4 * (1 + 3.0)
    R["INF_B_S_beta3_eq28"] = B_S_eq28(3.0)
    R["INF_B_SM_beta3_eq29"] = B_SM_eq29(3.0)

    def zero_line(beta, i, lo, hi):
        """B where the braces of Eq 31/32 vanish at s_i (gamma -> infinity, x2c = 0)."""
        return one_root(lambda B: delta_bracket(s_eq23({"gamma": INF, "x2c": 0.0, "beta": beta, "B": B})[i], beta, B)[0], lo, hi, n_scan=200)
    R["INF_B_delta1_zero_beta3"] = zero_line(3.0, 0, 10.6, 13.0)
    R["INF_B_delta2_zero_beta0p8"] = zero_line(0.8, 1, 7.4, 30.0)

    study = table1_study(table_str)
    for c in study["cells"]:
        x_or_da = f"T1_c{c['case']}_{c['quantity']}"
        R[x_or_da] = c["computed"]
        if not c["round"] and not c["trunc"]:
            R[x_or_da + "_halfunits"] = c["halfunits"]
    signs = parse_signs(table_str)
    hop = hopf_points(study, signs)
    for h in hop:
        pt = f"s{h['i']}"
        R[f"T1_c{h['case']}_delta{h['i']}_eq31_32"] = h["delta"]
        R[f"T1_c{h['case']}_{pt}_l1"] = h["l1"]
        R[f"T1_c{h['case']}_{pt}_omega"] = math.sqrt(h["omega2"])
    for k in (1, 2):
        p = study["points"][k]
        R[f"T1_c{k}_s1_omega2_saddle"] = delta_bracket(p["s"][0], p["par"]["beta"], p["par"]["B"])[1]
    R["T1_cells_round"], R["T1_cells_trunc_only"], R["T1_cells_neither"] = study["round"], study["trunc_only"], study["neither"]
    R["T1_min_margin_halfunits"] = study["min_margin"]
    R["T1_hopf_points"] = len(hop)
    R["T1_hopf_sign_agree_l1"] = sum(h["sign_agree"] for h in hop)
    R["T1_regions_match"] = study["regions_match"]
    pr = printed_str.set_index("name")["value_printed"]
    Da3 = [c["computed"] for c in study["cells"] if c["case"] == 3 and c["quantity"] == "Da3"][0]
    R["T1_c3_Da3_minus_0p10282"] = Da3 - float(pr["fig12_case3_Da3"])
    R["T1_c3_0p103_minus_Da3"] = float(pr["fig12_case3_Da2"]) - Da3
    R["T1_c6_B_margin_to_delta1_zero"] = R["INF_B_delta1_zero_beta3"] - M.CASES[6][1]

    same, gcrit = 0, []
    for r in table_str.itertuples():
        k = int(r.case)
        if region_at(M.case_par(k, 40.0)) == r.region:
            same += 1
        else:
            g = gamma_critical(k, r.region)
            R[f"G40_c{k}_gamma_crit"] = g
            gcrit.append(g)
    R["G40_cases_same_region"] = same
    R["G40_gamma_all_same"] = max(gcrit)

    par6 = M.case_par(6)
    Da = float(pr["fig24_case6_Da1"])
    xs = steady_x1(par6, Da)
    y_s, _ = M.branch_point(xs, par6)
    T, a1, a2, _ = cycle_reference(par6, Da, [xs + 0.01, y_s[1]])
    R["LC_c6_Da0p320_x1s"] = xs
    R["LC_c6_Da0p320_period"], R["LC_c6_Da0p320_amp_x1"], R["LC_c6_Da0p320_amp_x2"] = T, a1, a2
    s6 = study["points"][6]["s"]
    for i in (0, 1):
        R[f"LC_c6_s{i + 1}_hopf_period"] = 2 * math.pi / math.sqrt(delta_bracket(s6[i], par6["beta"], par6["B"])[1])
    return R


def delta_zero_B(beta, i, lo, hi, b_shift=-1.0):
    """B where the braces of Eq 31 (i = 0) or Eq 32 (i = 1) vanish at s_i (gamma -> infinity, x2c = 0)."""
    def f(B):
        s = s_eq23({"gamma": INF, "x2c": 0.0, "beta": beta, "B": B})
        return delta_bracket(s[i], beta, B, b_shift)[0]
    return one_root(f, lo, hi, n_scan=200)


def l1_zero_B(beta, i, lo, hi):
    """B where the first Lyapunov coefficient vanishes at s_i (gamma -> infinity, x2c = 0): the second route for the zero lines."""
    def f(B):
        s = s_eq23({"gamma": INF, "x2c": 0.0, "beta": beta, "B": B})
        return l1_kuznetsov(s[i], beta, B)
    return one_root(f, lo, hi, n_scan=200, xtol=1e-14)


def table_route2_gap(study, par_model_of):
    """Largest relative gap between the closed-form Table 1 points (x and Da) and route 2 (roots of det J and tr J of the
    model with ``par_model_of(case)``), over every fold and Hopf point of the seven cases; and the number of cases
    whose route 2 finds as many roots as the closed form."""
    gx = gd = 0.0
    n_same = 0
    for k, p in study["points"].items():
        pm = par_model_of(k)
        for closed, route in ((p["m"], folds_route2(pm)), (p["s"], hopf_route2(pm))):
            if len(closed) != len(route):
                gx = gd = math.inf
                continue
            for xc, xr in zip(closed, route):
                gx = max(gx, rel(xc, xr) if xr else math.inf)
                gd = max(gd, rel(Da_eq8(xc, p["par"]), M.branch_point(xr, pm)[1]))
        n_same += int(len(p["m"]) == len(folds_route2(pm)) and len(p["s"]) == len(hopf_route2(pm)))
    return gx, gd, n_same

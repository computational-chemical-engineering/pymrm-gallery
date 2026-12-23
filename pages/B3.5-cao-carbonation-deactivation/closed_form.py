"""Closed forms and second routes for page B3.5 (Criado, Arias & Abanades 2018, eqs 1 to 6).

Every printed constant sits in one dictionary, ``CONST``, that every function takes, so a break row
per constant is one call (refresh checklist rule 34). The table printed inside the note's Figure 2 is
passed as a ``table`` dictionary built by :func:`table_from_frame` from the CSV read as strings, so the
rounding half-unit of every cell is the one its printed digits imply. numpy and scipy only; no pymrm and
no import of ``model.py``.
"""

import itertools
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, linprog
from scipy.stats import f as f_dist

CONST = dict(
    # eq 6 constants, text p. 12598 (below Fig. 3)
    alpha_k=2.55e-2, beta_r=1.04, E_h=29.3e3,
    # half a unit of the last printed digit of each eq 6 constant (CHOSEN rounding model)
    d_alpha_k=0.005e-2, d_beta_r=0.005, d_E_h=0.05e3,
    # CHOSEN: R is not printed (nomenclature "universal gas constant, J/mol K"); T[K] = T[degC] + 273.15
    R=8.314462618, T0=273.15,
    # 650 degC X_N (5 min) fits, text p. 12597: this note, and Grasa & Abanades (2006), Table 1, p. 8850 (quoted by the note)
    k_2018=0.55, xr_2018=0.075, k_2006=0.52, xr_2006=0.075,
    # eq 2 factors, text p. 12597 (M_CaO is printed as "molecular volume" with units kg/kmol: the molar mass)
    V_CaCO3=3.69e-2, rho_CaO=3350.0, M_CaO=56.0, kappa_printed="2.21",
    # CHOSEN post-processing: window N = 1..10 (the note's ten cycles), thresholds of verdicts (d) and (e)
    n_window=10, nstar_threshold=10.0, ratio_threshold=3.0, n_plot=60,
    # CHOSEN: the cycle number of the comparisons, the ladder h = h0 / 2^k, k = 0..5
    n_end=10, h0=0.125, levels=6,
    # CHOSEN: the scatter test of R5 (relative scatter of the points, number of trials, seed)
    scatter=0.05, n_trials=100, seed=1,
)
T_EVAL = (725, 650, 550, 500, 450)          # degC, the five temperatures of the Figure 2 table
T_MARCH = (650, 450, 725)                   # degC, the three cases of the march (verdict (a), V2)


def half_unit(s):
    """Half a unit of the last printed digit of the string ``s``."""
    dec = len(s.split(".")[1]) if "." in s else 0
    return 0.5 * 10.0 ** (-dec)


def table_from_frame(df):
    """The Figure 2 table as a dictionary keyed by temperature, from the CSV read with ``dtype=str``."""
    out = {}
    for r in df.itertuples():
        out[int(r.T_degC)] = dict(k=float(r.k), xr=float(r.X_r), dk=half_unit(r.k), dxr=half_unit(r.X_r),
                                  k_str=r.k, xr_str=r.X_r)
    return out


def eq6_rounded_table(C, like):
    """Eq 6's own k(T), X_r(T), rounded to the printed digits of ``like`` (the break table's consistent table)."""
    out = {}
    for T, row in like.items():
        nk, nx = len(row["k_str"].split(".")[1]), len(row["xr_str"].split(".")[1])
        ks, xs = f"{k6(C, T):.{nk}f}", f"{xr6(C, T):.{nx}f}"
        out[T] = dict(k=float(ks), xr=float(xs), dk=half_unit(ks), dxr=half_unit(xs), k_str=ks, xr_str=xs)
    return out


def t_kelvin(C, T):
    return T + C["T0"]


def k6(C, T, alpha_k=None, E_h=None):
    """k(T) = alpha_k exp(E_h/RT) (p. 12598)."""
    a = C["alpha_k"] if alpha_k is None else alpha_k
    e = C["E_h"] if E_h is None else E_h
    return a * math.exp(e / (C["R"] * t_kelvin(C, T)))


def xr6(C, T, beta_r=None, E_h=None):
    """X_r(T) = beta_r exp(-E_h/RT) (p. 12598)."""
    b = C["beta_r"] if beta_r is None else beta_r
    e = C["E_h"] if E_h is None else E_h
    return b * math.exp(-e / (C["R"] * t_kelvin(C, T)))


def e1(N, k, xr):
    """Eq 1: X_N = 1/(1/(1 - X_r) + k N) + X_r."""
    return 1.0 / (1.0 / (1.0 - xr) + k * np.asarray(N, dtype=float)) + xr


def e6(C, T, N):
    """Eq 6: eq 1 with k(T) and X_r(T) of the Arrhenius pair."""
    return e1(N, k6(C, T), xr6(C, T))


def n_pole(k, xr, x0=1.0):
    """Pole of eq 5 with its printed (plus) sign from X(0) = x0: 1/(K (x0 - X_r)) (D2)."""
    return 1.0 / (k * (x0 - xr))


def n_star(k, xr):
    """Cycle at which the decaying part of eq 1 equals X_r: (1/X_r - 1/(1 - X_r))/k (D5)."""
    return (1.0 / xr - 1.0 / (1.0 - xr)) / k


def kappa(C):
    """kappa_CaO = V_CaCO3 rho_CaO / M_CaO (eq 2)."""
    return C["V_CaCO3"] * C["rho_CaO"] / C["M_CaO"]


def pole_event(C, T, x0=1.0):
    """Second route for the pole: DOP853 on dX/dN = +K (X - X_r)^2 from X(0) = x0, stopped at X - X_r = 1e10."""
    K, xr = k6(C, T), xr6(C, T)

    def ev(N, y):
        return y[0] - 1e10
    ev.terminal, ev.direction = True, 1
    sol = solve_ivp(lambda N, y: [K * y[0] ** 2], (0.0, 10.0 * n_pole(K, xr, x0)), [x0 - xr], method="DOP853",
                    rtol=1e-13, atol=1e-14, events=ev)
    if sol.status != 1 or len(sol.t_events[0]) != 1:
        raise RuntimeError(f"pole event not found at {T} degC: status {sol.status}")
    return float(sol.t_events[0][0])


def theta_march_numpy(K, xr, h, n_end, theta=0.5, x0=1.0):
    """Theta march of dX/dN = -K (X - X_r)^2 with each step's quadratic root in closed form (y = X - X_r)."""
    y = x0 - xr
    for _ in range(int(round(n_end / h))):
        r = y - (1.0 - theta) * h * K * y * y
        y = 2.0 * r / (1.0 + math.sqrt(1.0 + 4.0 * theta * h * K * r))
    return y + xr


# -- R2: the Figure 2 table against eq 6's structure -------------------------------------------------

def kxr_table(table):
    return {T: r["k"] * r["xr"] for T, r in table.items()}


def rho_product(table):
    """Largest lower end over smallest upper end of the rounding intervals of k X_r (> 1: no common product)."""
    lo = {T: (r["k"] - r["dk"]) * (r["xr"] - r["dxr"]) for T, r in table.items()}
    hi = {T: (r["k"] + r["dk"]) * (r["xr"] + r["dxr"]) for T, r in table.items()}
    return max(lo.values()) / min(hi.values())


def _log_rows(C, table, drop=(), side="larger"):
    """Rows of the minimax problem: (x = 1/T, ln y, log half-width, column). The half-width is the larger side
    ln(y/(y - d)) (CHOSEN rounding model); ``side="smaller"`` takes ln((y + d)/y) (a break-table defect)."""
    def w(y, d):
        return math.log(y / (y - d)) if side == "larger" else math.log((y + d) / y)
    rows = []
    for T, r in table.items():
        if T in drop:
            continue
        x = 1.0 / t_kelvin(C, T)
        rows.append((x, math.log(r["k"]), w(r["k"], r["dk"]), "k"))
        rows.append((x, math.log(r["xr"]), w(r["xr"], r["dxr"]), "xr"))
    return rows


def lambda_lp(C, table, drop=(), side="larger"):
    """lambda*: the smallest lambda such that some (alpha_k, beta_r, E_h) puts every ln cell within lambda
    log half-widths of eq 6 (HiGHS linprog on the variables ln alpha_k, ln beta_r, E_h/R, lambda)."""
    A, b = [], []
    for x, ly, w, col in _log_rows(C, table, drop, side):
        sgn = 1.0 if col == "k" else -1.0
        e = [1.0, 0.0] if col == "k" else [0.0, 1.0]
        A.append(e + [sgn * x, -w]); b.append(ly)
        A.append([-e[0], -e[1], -sgn * x, -w]); b.append(-ly)
    res = linprog([0, 0, 0, 1], A_ub=A, b_ub=b, bounds=[(None, None)] * 3 + [(0, None)], method="highs")
    if res.status != 0:
        raise RuntimeError(f"linprog: {res.message}")
    a, bb, c, lam = res.x
    return float(lam), dict(alpha_k=math.exp(a), beta_r=math.exp(bb), E_h=c * C["R"])


def _lp_one_column(rows):
    """Smallest lambda with ln y_i within lambda w_i of a + c x over the rows (x, ln y, w): two free parameters."""
    A, b = [], []
    for x, ly, w, _ in rows:
        A.append([1.0, x, -w]); b.append(ly)
        A.append([-1.0, -x, -w]); b.append(-ly)
    res = linprog([0, 0, 1], A_ub=A, b_ub=b, bounds=[(None, None)] * 2 + [(0, None)], method="highs")
    if res.status != 0:
        raise RuntimeError(f"linprog: {res.message}")
    return float(res.x[2])


def lambda_parts(C, table, side="larger"):
    """Where lambda* comes from: the k column alone (alpha_k exp(E_h/RT)), the X_r column alone (own energy), the two
    columns with separate energies and no tie (the larger of the two), and the tie alone (one common product, no
    Arrhenius form: the largest ln(P_i/P_j) over the summed log half-widths of the four cells of the pair)."""
    rows = _log_rows(C, table, side=side)
    lk = _lp_one_column([r for r in rows if r[3] == "k"])
    lx = _lp_one_column([r for r in rows if r[3] == "xr"])
    P = {}
    for (x, ly, w, col) in rows:
        p_ = P.setdefault(x, [0.0, 0.0])
        p_[0] += ly; p_[1] += w
    pairs = [(a, b) for a in P for b in P if a != b]
    lt = max((P[a][0] - P[b][0]) / (P[a][1] + P[b][1]) for a, b in pairs)
    return dict(k_only=lk, xr_only=lx, two_energies=max(lk, lx), tie=float(lt))


def lambda_enum(C, table, drop=()):
    """Second route for lambda*: for fixed c = E_h/R the best ln alpha_k and ln beta_r are weighted Chebyshev
    centres, so lambda(c) is the maximum of lines (r_i - r_j)/(w_i + w_j); its minimum is at a vertex."""
    lines = [(0.0, 0.0)]
    rows = _log_rows(C, table, drop)
    for col in ("k", "xr"):
        sgn = 1.0 if col == "k" else -1.0
        R_ = [(ly, -sgn * x, w) for x, ly, w, cc in rows if cc == col]   # r_i(c) = ln y_i - sgn c x_i
        for (l1, s1, w1), (l2, s2, w2) in itertools.permutations(R_, 2):
            lines.append(((l1 - l2) / (w1 + w2), (s1 - s2) / (w1 + w2)))
    best = math.inf
    for (p1, q1), (p2, q2) in itertools.combinations(lines, 2):
        if q1 == q2:
            continue
        c = (p2 - p1) / (q1 - q2)
        best = min(best, max(p + q * c for p, q in lines))
    return best


def count_consistent(C, table):
    """Cells whose printed rounding interval overlaps eq 6's value over the rounding box of its three constants."""
    n = 0
    for T, r in table.items():
        ks = [k6(C, T, a, e) for a in (C["alpha_k"] - C["d_alpha_k"], C["alpha_k"] + C["d_alpha_k"])
              for e in (C["E_h"] - C["d_E_h"], C["E_h"] + C["d_E_h"])]
        xs = [xr6(C, T, b, e) for b in (C["beta_r"] - C["d_beta_r"], C["beta_r"] + C["d_beta_r"])
              for e in (C["E_h"] - C["d_E_h"], C["E_h"] + C["d_E_h"])]
        n += int(min(ks) <= r["k"] + r["dk"] and max(ks) >= r["k"] - r["dk"])
        n += int(min(xs) <= r["xr"] + r["dxr"] and max(xs) >= r["xr"] - r["dxr"])
    return n


def arrhenius_slopes(C, table):
    """Unweighted OLS of ln k and ln X_r on 1/T over the table's rows (CHOSEN), as energies E = +-R slope, with
    the envelope over the rounding box of the cells (each cell at the end its OLS weight favours)."""
    Ts = list(table)
    x = np.array([1.0 / t_kelvin(C, T) for T in Ts])
    wt = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
    out = {}
    for col, d, sgn in (("k", "dk", 1.0), ("xr", "dxr", -1.0)):
        y = np.array([table[T][col] for T in Ts]); dy = np.array([table[T][d] for T in Ts])
        e = sgn * C["R"] * float(wt @ np.log(y))
        hi_y = np.where(sgn * wt > 0, y + dy, y - dy); lo_y = np.where(sgn * wt > 0, y - dy, y + dy)
        out[col] = (e, sgn * C["R"] * float(wt @ np.log(lo_y)), sgn * C["R"] * float(wt @ np.log(hi_y)))
    return out


# -- R3, R4 -------------------------------------------------------------------------------------------

def window_gaps(C, table, T, n_window=None):
    """Largest relative gap of eq 6 to the table's eq 1 on N = 1..n_window, the gap of the asymptotes, N* of both."""
    nw = C["n_window"] if n_window is None else n_window
    N = np.arange(1, nw + 1)
    r = table[T]
    xt = e1(N, r["k"], r["xr"])
    gapwin = float(np.max(np.abs(e6(C, T, N) / xt - 1.0)))
    gapinf = abs(xr6(C, T) / r["xr"] - 1.0)
    # one ingredient at a time: eq 6's k with the table's X_r, and the table's k with eq 6's X_r
    gapwin_k = float(np.max(np.abs(e1(N, k6(C, T), r["xr"]) / xt - 1.0)))
    gapwin_xr = float(np.max(np.abs(e1(N, r["k"], xr6(C, T)) / xt - 1.0)))
    return dict(xtab10=float(e1(C["n_end"], r["k"], r["xr"])), gapwin=gapwin, gapinf=gapinf, gapwin_k=gapwin_k, gapwin_xr=gapwin_xr,
                nstar_tab=n_star(r["k"], r["xr"]), nstar_eq6=n_star(k6(C, T), xr6(C, T)))


def r4_rows(C, table):
    N = np.arange(1, C["n_end"] + 1)
    x18, x06 = e1(N, C["k_2018"], C["xr_2018"]), e1(N, C["k_2006"], C["xr_2006"])
    g = np.abs(x06 / x18 - 1.0)
    return dict(gap=float(g.max()), n_gap=int(N[np.argmax(g)]), x18_1=float(x18[0]), x18_10=float(x18[-1]),
                x06_1=float(x06[0]), x06_10=float(x06[-1]), ratio_tab=C["xr_2018"] / table[650]["xr"],
                ratio_eq6=C["xr_2018"] / xr6(C, 650))


def d3_proportional_gap(T1=450, T2=725, d3_x0=None):
    """D3 identity at arbitrary (CHOSEN, not printed) k', S0, S_r, h0: eq 5 (minus sign) from eq 2's X_0 = S0 h/kappa
    gives X_N(T1)/X_N(T2) = h(T1)/h(T2) at every N. Returns the largest relative departure over N = 0..60.
    ``d3_x0`` replaces eq 2's X_0 at both temperatures (eq 6 assumes X(0) = 1)."""
    C = CONST
    kp, S0, Sr, kap = 0.4, 1.0, 0.08, 2.21
    h0 = kap / S0 / math.exp(-C["E_h"] / (C["R"] * t_kelvin(C, 650)))
    N = np.arange(0, 61)
    X, hs = [], []
    for T in (T1, T2):
        h = h0 * math.exp(-C["E_h"] / (C["R"] * t_kelvin(C, T)))
        K, xr, x0 = kp * kap / (S0 * h), Sr * h / kap, S0 * h / kap
        x0 = x0 if d3_x0 is None else d3_x0
        X.append(xr + 1.0 / (1.0 / (x0 - xr) + K * N)); hs.append(h)
    return float(np.max(np.abs(X[0] / X[1] / (hs[0] / hs[1]) - 1.0)))


# -- R5: the measured points of Figure 2 ---------------------------------------------------------------

def points_from_frame(df):
    """Measured points as ``{T: (N, X)}`` from a frame with the columns T_degC, N, X_KD."""
    return {int(T): (g["N"].to_numpy(float), g["X_KD"].to_numpy(float)) for T, g in df.groupby("T_degC", sort=False)}


def sum_squares(points, model, relative=False):
    """Sum over the points of (X_model - X)^2, or of (X_model/X - 1)^2; ``model`` maps T to (k, X_r) of eq 1."""
    return float(sum(np.sum(((e1(N, *model[T]) - X) / (X if relative else 1.0)) ** 2) for T, (N, X) in points.items()))


def fit_each(points, relative=False):
    """Eq 1 fitted to each temperature by itself (two constants per temperature): ``{T: (k, X_r)}``."""
    out = {}
    for T, (N, X) in points.items():
        w = 1.0 / X if relative else np.ones_like(X)
        res = least_squares(lambda p: (e1(N, *p) - X) * w, (1.0 / X[0] - 1.0, 0.3 * X[-1]), bounds=([1e-6, 0.0], [np.inf, 0.99]),
                            x_scale=(1.0, 0.01), xtol=1e-12, ftol=1e-12, gtol=1e-12)
        out[T] = (float(res.x[0]), float(res.x[1]))
    return out


def fit_law(C, points, relative=False):
    """One law of eq 6's form fitted to all points: the dictionary C with new alpha_k, beta_r and E_h. The fit runs in ln k and
    ln X_r at the mean 1/T and in E_h/R, which are far less correlated than the three constants."""
    x = {T: 1.0 / t_kelvin(C, T) for T in points}
    xm = float(np.mean(list(x.values())))
    start = fit_each(points, relative)

    def pair(p, T):
        return math.exp(p[0] + 1e3 * p[2] * (x[T] - xm)), math.exp(p[1] - 1e3 * p[2] * (x[T] - xm))

    def residual(p):
        r = [(e1(N, *pair(p, T)) - X) / (X if relative else 1.0) for T, (N, X) in points.items()]
        return np.concatenate(r)
    p0 = (np.mean([math.log(v[0]) for v in start.values()]), math.log(np.mean([v[1] for v in start.values()])), 3.0)
    res = least_squares(residual, p0, xtol=1e-12, ftol=1e-12, gtol=1e-12)
    lk, lx, e = res.x
    return dict(C, alpha_k=math.exp(lk - 1e3 * e * xm), beta_r=math.exp(lx + 1e3 * e * xm), E_h=1e3 * e * C["R"])


def law_pairs(C, temperatures):
    """(k, X_r) of eq 6 at each temperature."""
    return {T: (k6(C, T), xr6(C, T)) for T in temperatures}


def f_test(ss_law, ss_each, n_law, n_each, n_points):
    """F and its p value for the extra constants of the separate fits (independent, equally weighted errors assumed)."""
    d1, d2 = n_each - n_law, n_points - n_each
    F = (ss_law - ss_each) / d1 / (ss_each / d2)
    return float(F), float(f_dist.sf(F, d1, d2))


def scatter_trials(C, table, scatter=None):
    """Points exactly on eq 6 (N = 1 to 10, the temperatures of ``table``) with random relative scatter, refitted per temperature
    (relative weights) and rounded to the digits of ``table``. Returns rho and lambda* of every trial's table."""
    sc = C["scatter"] if scatter is None else scatter
    rng = np.random.default_rng(C["seed"])
    N = np.arange(1, C["n_window"] + 1, dtype=float)
    rho, lam = [], []
    for _ in range(C["n_trials"]):
        pts = {T: (N, e6(C, T, N) * (1.0 + sc * rng.standard_normal(N.size))) for T in table}
        tab = {}
        for T, (k, xr) in fit_each(pts, relative=True).items():
            nk, nx = len(table[T]["k_str"].split(".")[1]), len(table[T]["xr_str"].split(".")[1])
            ks, xs = f"{k:.{nk}f}", f"{max(xr, 10.0 ** -nx):.{nx}f}"        # at least one unit of the last digit
            tab[T] = dict(k=float(ks), xr=float(xs), dk=half_unit(ks), dxr=half_unit(xs), k_str=ks, xr_str=xs)
        rho.append(rho_product(tab))
        lam.append(lambda_lp(C, tab)[0])
    return np.array(rho), np.array(lam)


def coarse_k_table(table, step=0.05):
    """The table with a k that is a multiple of ``step`` taken as rounded to that step (four of the note's five k are)."""
    out = {}
    for T, r in table.items():
        coarse = abs(r["k"] / step - round(r["k"] / step)) < 1e-9
        out[T] = dict(r, dk=0.5 * step if coarse else r["dk"])
    return out


def temperature_ratios(C, T1=450, T2=725):
    """X(T1)/X(T2): h(T1)/h(T2) of eq 3, the ratio that eqs 2 and 3 give at every N, and eq 6's at N = 1 and 10."""
    h = math.exp(-C["E_h"] / C["R"] * (1.0 / t_kelvin(C, T1) - 1.0 / t_kelvin(C, T2)))
    return dict(h=h, n1=float(e6(C, T1, 1) / e6(C, T2, 1)), n10=float(e6(C, T1, 10) / e6(C, T2, 10)))


# -- the check rows -----------------------------------------------------------------------------------

def check_rows(C, table):
    """Every row of data/check_values.csv, computed by the functions above (the page's contract)."""
    out = {"E_kappa_CaO": kappa(C), "R1_ak_br": C["alpha_k"] * C["beta_r"]}
    for T in T_EVAL:
        out[f"R1_k6_T{T}"], out[f"R1_xr6_T{T}"] = k6(C, T), xr6(C, T)
    out["R1_X6_T650_N1"] = float(e6(C, 650, 1))
    for T in (650, 450, 725):
        out[f"R1_X6_T{T}_N10"] = float(e6(C, T, 10))
    nps = {T: n_pole(k6(C, T), xr6(C, T)) for T in T_EVAL}
    for T in T_EVAL:
        out[f"R1_Npole_printed_sign_T{T}"] = nps[T]
    out["R1_count_Npole_below_2"] = sum(v < 2.0 for v in nps.values())
    for T in (650, 450):
        out[f"V_cn_X10_T{T}_h0.125"] = theta_march_numpy(k6(C, T), xr6(C, T), C["h0"], C["n_end"])
    for T, v in kxr_table(table).items():
        out[f"R2_kxr_table_T{T}"] = v
    out["R2_rho_product_intervals"] = rho_product(table)
    out["R2_lambda_all"] = lambda_enum(C, table)
    out["R2_lambda_no725"] = lambda_enum(C, table, drop=(725,))
    out["R2_lambda_eq6_rounded_table"] = lambda_enum(C, eq6_rounded_table(C, table))
    out["R2_count_cells_consistent_of_10"] = count_consistent(C, table)
    s = arrhenius_slopes(C, table)
    out["R2_E_k_J_per_mol"], out["R2_E_k_lo_J_per_mol"], out["R2_E_k_hi_J_per_mol"] = s["k"]
    out["R2_E_xr_J_per_mol"], out["R2_E_xr_lo_J_per_mol"], out["R2_E_xr_hi_J_per_mol"] = s["xr"]
    for T in T_EVAL:
        g = window_gaps(C, table, T)
        out[f"R3_Xtab_T{T}_N10"], out[f"R3_gapwin_T{T}"], out[f"R3_gapinf_T{T}"] = g["xtab10"], g["gapwin"], g["gapinf"]
        if T in (725, 650):
            out[f"R3_ratio_gapinf_gapwin_T{T}"] = g["gapinf"] / g["gapwin"]
        out[f"R3_Nstar_tab_T{T}"], out[f"R3_Nstar_eq6_T{T}"] = g["nstar_tab"], g["nstar_eq6"]
    out["R3_gapwin_max"] = max(out[f"R3_gapwin_T{T}"] for T in T_EVAL)
    out["R3_inv_akbr"] = 1.0 / (C["alpha_k"] * C["beta_r"])
    r4 = r4_rows(C, table)
    out.update({"R4_gap_XN_2006_vs_2018_max": r4["gap"], "R4_XN_2018_N1": r4["x18_1"], "R4_XN_2006_N1": r4["x06_1"],
                "R4_XN_2018_N10": r4["x18_10"], "R4_XN_2006_N10": r4["x06_10"],
                "R4_xr_XN_over_xr_table_650": r4["ratio_tab"], "R4_xr_XN_over_xr_eq6_650": r4["ratio_eq6"]})
    return out

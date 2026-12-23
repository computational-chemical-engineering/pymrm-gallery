"""Second routes of page B3.9: closed forms and quadratures for competing first-order paths.

Every function takes the constants dictionary ``P`` built by :func:`constants` from the two table CSVs
(Di Blasi 2008, Table 1 p. 52 and Table 2 p. 58), so a break row that changes one constant is one call.
The routes here use numpy and scipy only (no pymrm operator, no import of ``model.py``):

* isothermal selectivity ``s_i = k_i / sum k`` (M2) and the [97] reading normalised by its printed global k;
* the exact ramp integral ``I(T) = int_T0^T k dT'`` through the exponential integral E1 (M3), and the heat-up
  yields ``Y_i = int_T0^TF (k_i/beta) exp(-I/beta) dT + s_i(TF) exp(-I(TF)/beta)`` by ``scipy.integrate.quad``;
* the Table 2 chain (M5): isothermal char ``nu k3/(k2 + k3)``, the k1 -> inf limit by the same quadrature, and
  the finite-k1 heat-up by scipy's Radau in temperature with the isothermal completion at TF added exactly;
* half-unit corners of the printed constants (M7) and the consistency ratio of Table 1 (M8).

Roots (T15, the [92] char maximum, beta*, the k1 = k2 + k3 crossings) use ``pymrm.checks.find_roots`` and raise
unless it returns exactly one root; this is the only pymrm function the module calls.
"""

from __future__ import annotations

import copy
import itertools
import math

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import exp1
from pymrm.checks import find_roots

#: CHOSEN page constants (the review prints no R; "about 770 K" is made sharp; 300 K start; the beta grid)
PAGE = dict(R=8.314462618, T0=300.0, TF=770.0, hold_efolds=30.0, threshold=0.15,
            beta_grid=tuple(10.0 ** (k / 4.0) for k in range(-8, 17)), beta_named=(0.01, 1.0, 100.0, 1e4),
            T_state=(550.0, 725.0), T_scan=(450.0, 3000.0), T_order=(450.0, 1000.0), T_cross=(300.0, 2000.0))
SETS = ("92", "14", "95", "97", "99")         # the five Table 1 sets with three product paths
COMPONENTS = ("cel", "hem", "lig")


def half_unit(text):
    """Half a unit of the last printed digit of a number string ("7.4e5" -> 0.05e5, "121" -> 0.5)."""
    mant, _, ex = text.strip().lower().partition("e")
    dec = len(mant.split(".")[1]) if "." in mant else 0
    return 0.5 * 10.0 ** (-dec) * 10.0 ** (int(ex) if ex else 0)


def constants(table1, table2):
    """Build the constants dictionary from the two CSVs (read with ``dtype=str``).

    Returns ``P`` with ``P["sets"][s]["paths"]`` = {"C", "L", "G": [A, E]} ([14]'s tar path kT is "L"),
    ``P["sets"][s]["glob"]`` (the printed global k: [92], [95], [97] and [99] fit (b); None for [14]),
    ``P["sets"][s]["range"]`` (the ends of the printed temperature ranges, empty for [14]),
    the half units ``P["sets"][s]["half"]`` of every constant, ``P["kW_14"]`` (the [14] water constant) and
    ``P["chain"][c]`` = {"k1", "k2", "k3": [A, E], "nu": nu_C} with half units for Table 2.
    """
    P = copy.deepcopy(PAGE)
    P["sets"] = {}
    t1 = table1.astype(str)
    for s in SETS:
        rows = t1[t1["ref"] == s]
        get = {r.constant: (r.A_per_s, r.E_kJ_per_mol) for r in rows.itertuples()}
        name = {"C": "kC", "L": "kT" if s == "14" else "kL", "G": "kG"}
        gk = {"92": "k", "95": "k", "97": "k", "99": "k (b)"}.get(s)
        d = {"paths": {p: [float(get[n][0]), float(get[n][1])] for p, n in name.items()},
             "half": {p: [half_unit(get[n][0]), half_unit(get[n][1])] for p, n in name.items()},
             "glob": [float(get[gk][0]), float(get[gk][1])] if gk else None}
        if gk:
            d["half"]["glob"] = [half_unit(get[gk][0]), half_unit(get[gk][1])]
        rng = rows.iloc[0].T_range_K                      # "573-673", "553-673; 773-873" or "-" ([14])
        d["range"] = [float(x) for part in rng.split(";") if "-" in part.strip()[1:] for x in part.strip().split("-")]
        P["sets"][s] = d
    w = t1[(t1["ref"] == "14") & (t1["constant"] == "kW")].iloc[0]
    P["kW_14"] = [float(w.A_per_s), float(w.E_kJ_per_mol)]
    t2 = table2.astype(str)
    P["chain"] = {}
    for c, full in zip(COMPONENTS, ("cellulose", "hemicellulose", "lignin")):
        rows = t2[t2["component"] == full]
        d = {r.step: [float(r.A_per_s), float(r.E_kJ_per_mol)] for r in rows.itertuples()}
        d["half"] = {r.step: [half_unit(r.A_per_s), half_unit(r.E_kJ_per_mol)] for r in rows.itertuples()}
        d["nu"] = float(rows[rows["step"] == "k3"].iloc[0].nu_C)
        P["chain"][c] = d
    return P


def perturb(P, **defect):
    """A copy of ``P`` with one or more break-table defects applied (names as in the page's break table)."""
    Q = copy.deepcopy(P)
    for key, v in defect.items():
        if key == "R_gas":
            Q["R"] = float(v)
        elif key in ("TF", "hold_efolds", "T0"):
            Q[key] = float(v)
        elif key == "E_global_97":
            Q["sets"]["97"]["glob"][1] = float(v)
        elif key == "kW_A_14":
            Q["kW_14"][0] = float(v)
        elif key == "E_G_92":
            Q["sets"]["92"]["paths"]["G"][1] = float(v)
        elif key == "E_C_97":
            Q["sets"]["97"]["paths"]["C"][1] = float(v)
        elif key == "A_C_92":
            Q["sets"]["92"]["paths"]["C"][0] = float(v)
        elif key == "nu_C_cel":
            Q["chain"]["cel"]["nu"] = float(v)
        elif key == "nu_swap_cel_lig" and v:
            Q["chain"]["cel"]["nu"], Q["chain"]["lig"]["nu"] = P["chain"]["lig"]["nu"], P["chain"]["cel"]["nu"]
        elif key == "E3_cel":
            Q["chain"]["cel"]["k3"][1] = float(v)
        elif key in ("A1_lig", "A1_cel", "A1_hem"):
            Q["chain"][key[3:]]["k1"][0] = float(v)
        elif key in ("overshoot_K", "halfunit_factor", "threshold"):
            Q[key] = float(v)
        else:
            raise KeyError(f"unknown defect {key!r}")
    return Q


# -- rate constants and isothermal selectivity --------------------------------------------------------

def rate(AE, T, R):
    """Arrhenius ``A exp(-E/(R T))`` with E in kJ/mol, R in J/(mol K)."""
    return AE[0] * np.exp(-AE[1] * 1e3 / (R * np.asarray(T, dtype=float)))


def rate_cal(AE, T, R):
    """The same rate in the second unit system: E in cal/mol, R in cal/(mol K) (V3)."""
    return AE[0] * np.exp(-(AE[1] * 1e3 / 4.184) / ((R / 4.184) * np.asarray(T, dtype=float)))


def paths(P, s):
    return P["sets"][s]["paths"]


def selectivity(P, s, T, norm="sum", with_kW=False):
    """Isothermal yields ``k_i/k`` (M2): ``norm="sum"`` divides by kC + kL + kG (+ kW), ``"global"`` by the printed k."""
    k = {p: rate(AE, T, P["R"]) for p, AE in paths(P, s).items()}
    den = sum(k.values()) + (rate(P["kW_14"], T, P["R"]) if with_kW else 0.0)
    if norm == "global":
        den = rate(P["sets"][s]["glob"], T, P["R"])
    return {p: v / den for p, v in k.items()}


def ratio_sum_global(P, s, T):
    """(kC + kL + kG)/k_global at T (M8)."""
    return sum(rate(AE, T, P["R"]) for AE in paths(P, s).values()) / rate(P["sets"][s]["glob"], T, P["R"])


def sC_limit(P, s):
    """``lim_{T -> inf} s_C = A_C / sum A`` (closed form)."""
    A = [AE[0] for AE in paths(P, s).values()]
    return paths(P, s)["C"][0] / sum(A)


def one_root(f, lo, hi, what, log=False, n_scan=64):
    """``find_roots`` that raises unless exactly one root lies on [lo, hi]."""
    r = find_roots(f, lo, hi, n_scan=n_scan, log=log, xtol=1e-14 * max(1.0, abs(lo)))
    if len(r["roots"]) != 1 or r["failed"]:
        raise ValueError(f"{what}: {len(r['roots'])} roots on [{lo:g}, {hi:g}] ({r['message']})")
    return r["roots"][0]


def T15(P, s):
    """Temperature where the isothermal char yield equals the threshold, on the scan window."""
    return one_root(lambda T: selectivity(P, s, T)["C"] - P["threshold"], *P["T_scan"], f"T15 [{s}]")


def Ebar(P, s, T):
    sel = selectivity(P, s, T)
    return sum(sel[p] * paths(P, s)[p][1] for p in sel)


def T_peak(P, s="92"):
    """Maximum of s_C: the root of ds_C/dT ~ E_C - Ebar(T) (analytic derivative, M2)."""
    return one_root(lambda T: paths(P, s)["C"][1] - Ebar(P, s, T), *P["T_scan"], f"T_peak [{s}]")


# -- heat-up: exact ramp integral and quadrature -------------------------------------------------------

def _F(a, T):
    """int_0^T exp(-a/T') dT' = a exp(-x) [1/x - exp(x) E1(x)], x = a/T (exact)."""
    x = a / T
    return a * np.exp(-x) * (1.0 / x - np.exp(x) * exp1(x))


def ramp_integral(AE, T, T0, R):
    """I(T) = int_T0^T A exp(-E/(R T')) dT' (K/s), exact through E1."""
    a = AE[1] * 1e3 / R
    return AE[0] * (_F(a, np.asarray(T, dtype=float)) - _F(a, T0))


def ramp_integral_quad(AE, T, T0, R):
    """The same integral by scipy quad of the rate (the route check of the E1 form)."""
    return quad(lambda x: float(rate(AE, x, R)), T0, T, epsabs=0.0, epsrel=1e-13, limit=200)[0]


def heatup_paths(paths_, beta, P, TF=None, T0=None, only=None):
    """Yields of competing first-order paths under ``T = T0 + beta t`` up to TF and a hold at TF until complete.

    ``paths_`` maps a product to [A, E]; ``only`` restricts the quadrature to one product. Returns ``(yields, rest)``, ``rest`` = exp(-I(TF)/beta), the
    unconverted fraction at the end of the ramp.
    """
    R, T0 = P["R"], P["T0"] if T0 is None else T0
    TF = P["TF"] + P.get("overshoot_K", 0.0) if TF is None else TF
    keys = list(paths_)
    Itot = lambda T: sum(ramp_integral(paths_[p], T, T0, R) for p in keys)
    UF = Itot(TF) / beta
    Tg = np.linspace(T0, TF, 801)
    ug = Itot(Tg) / beta
    pts = sorted({float(Tg[min(np.searchsorted(ug, u), len(Tg) - 1)]) for u in (1e-6, 1e-3, 0.1, 1.0, 3.0, 10.0, 30.0)
                  if u < UF} - {T0, TF})
    rest = math.exp(-UF)
    kF = {p: float(rate(paths_[p], TF, R)) for p in keys}
    out = {}
    for p in ([only] if only else keys):
        f = lambda T, p=p: float(rate(paths_[p], T, R) / beta * np.exp(-Itot(T) / beta))
        val = quad(f, T0, TF, points=pts or None, epsabs=1e-15, epsrel=1e-13, limit=400)[0]
        out[p] = val + kF[p] / sum(kF.values()) * rest
    return out, rest


def YC(P, s, beta, **kw):
    return heatup_paths(paths(P, s), beta, P, only="C", **kw)[0]["C"]


def YC_glob(P, s, beta, TF=None):
    """Heat-up char yield when the solid is consumed at the printed global ``k`` and char forms at the printed ``k_C``.

    ``Y_C = int k_C/beta exp(-I_glob/beta) dT`` on the ramp plus ``k_C(TF)/k_glob(TF) exp(-I_glob(TF)/beta)`` in the hold.
    """
    R, T0 = P["R"], P["T0"]
    TF = P["TF"] if TF is None else TF
    kg, kc = P["sets"][s]["glob"], paths(P, s)["C"]
    UF = ramp_integral(kg, TF, T0, R) / beta
    f = lambda T: float(rate(kc, T, R) / beta * np.exp(-ramp_integral(kg, T, T0, R) / beta))
    val = quad(f, T0, TF, epsabs=1e-15, epsrel=1e-13, limit=400)[0]
    return val + float(rate(kc, TF, R) / rate(kg, TF, R)) * math.exp(-UF)


def beta_star_glob(P, s, lo=1e-2, hi=1e4, n_scan=16):
    """beta* of the global-k reading of ``YC_glob`` (exactly one root on [lo, hi])."""
    return one_root(lambda b: YC_glob(P, s, b) - P["threshold"], lo, hi, f"beta* (global k) [{s}]", log=True, n_scan=n_scan)


def beta_star(P, s, lo=1e-2, hi=1e4, n_scan=16):
    """Heating rate where the heat-up char yield equals the threshold (exactly one root on [lo, hi])."""
    return one_root(lambda b: YC(P, s, b) - P["threshold"], lo, hi, f"beta* [{s}]", log=True, n_scan=n_scan)


# -- Table 2 chain --------------------------------------------------------------------------------------

def chain_iso(P, c, T):
    """Isothermal char of the chain, nu k3/(k2 + k3), independent of k1 (M5)."""
    d = P["chain"][c]
    k2, k3 = rate(d["k2"], T, P["R"]), rate(d["k3"], T, P["R"])
    return d["nu"] * k3 / (k2 + k3)


def chain_k1inf(P, c, beta):
    """Heat-up char with k1 -> inf (A(0) = 1): the two-path quadrature times nu."""
    d = P["chain"][c]
    y, _ = heatup_paths({"T": d["k2"], "X": d["k3"]}, beta, P, only="X")
    return d["nu"] * y["X"]


def chain_heatup(P, c, beta):
    """Heat-up char with finite k1: Radau in T on the ramp, then the isothermal completion at TF (exact)."""
    d, R = P["chain"][c], P["R"]
    T0, TF = P["T0"], P["TF"] + P.get("overshoot_K", 0.0)

    A_ = np.array([d[k][0] for k in ("k1", "k2", "k3")])
    a_ = np.array([d[k][1] * 1e3 / R for k in ("k1", "k2", "k3")])
    nu = d["nu"]

    def f(T, y):
        k1, k2, k3 = A_ * np.exp(-a_ / T) / beta
        return np.array([-k1 * y[0], k1 * y[0] - (k2 + k3) * y[1], nu * k3 * y[1]])

    def jac(T, y):
        k1, k2, k3 = A_ * np.exp(-a_ / T) / beta
        return np.array([[-k1, 0.0, 0.0], [k1, -(k2 + k3), 0.0], [0.0, nu * k3, 0.0]])

    sol = solve_ivp(f, (T0, TF), [1.0, 0.0, 0.0], method="Radau", jac=jac, rtol=1e-10, atol=1e-13)
    if sol.status != 0:
        raise RuntimeError(f"Radau failed for {c} at beta {beta:g}: {sol.message}")
    C, A, ch = sol.y[:, -1]
    return ch + chain_iso(P, c, TF) * (C + A)


def ln_k1_over_k23(P, c, T):
    d = P["chain"][c]
    return np.log(rate(d["k1"], T, P["R"]) / (rate(d["k2"], T, P["R"]) + rate(d["k3"], T, P["R"])))


def T_cross(P, c):
    """Temperature where k1 = k2 + k3 (exactly one root on the window)."""
    return one_root(lambda T: ln_k1_over_k23(P, c, T), *P["T_cross"], f"k1 = k2 + k3 [{c}]")


def roots_count(f, lo, hi, n_scan=256):
    r = find_roots(f, lo, hi, n_scan=n_scan)
    if r["failed"]:
        raise ValueError(f"root scan failed at {len(r['failed'])} points")
    return len(r["roots"])


# -- half-unit corners ----------------------------------------------------------------------------------

def corners(P, s, with_glob=False, factor=None):
    """Yield copies of ``P`` at every sign corner of the half units of set ``s`` (2^6, or 2^8 with the global k)."""
    factor = P.get("halfunit_factor", 1.0) if factor is None else factor
    keys = ["C", "L", "G"] + (["glob"] if with_glob else [])
    for signs in itertools.product((-1.0, 1.0), repeat=2 * len(keys)):
        Q = copy.deepcopy(P)
        for j, key in enumerate(keys):
            tgt = Q["sets"][s]["glob"] if key == "glob" else Q["sets"][s]["paths"][key]
            h = P["sets"][s]["half"][key]
            tgt[0] += signs[2 * j] * factor * h[0]
            tgt[1] += signs[2 * j + 1] * factor * h[1]
        yield Q


# -- the check rows --------------------------------------------------------------------------------------

def fmt(x):
    return f"{x:g}"


def check_rows(P, model_rows, beta_star_corners=None):
    """Every check-value row from the second routes, plus the model rows (the V_cn rows of the page grid) passed in.

    ``beta_star_corners`` ({set: list of the 64 corner beta*}) may be passed when the page has computed them with
    :func:`beta_star` already; otherwise they are computed here.
    """
    R, TF, T0 = P["R"], P["TF"], P["T0"]
    out = {}
    p99 = paths(P, "99")
    for p in "CLG":
        out[f"T_k{p}_99_770_per_s"] = float(rate(p99[p], TF, R))
    out["T_I_99_TF_K_per_s"] = sum(float(ramp_integral(p99[p], TF, T0, R)) for p in "CLG")
    out["T_I_99_TF_sp_route"] = sum(ramp_integral_quad(p99[p], TF, T0, R) for p in "CLG")
    y, rest = heatup_paths(p99, 10.0, P)
    out["T_Yremain_99_b10_at_TF"] = rest
    for p in "CLG":
        out[f"T_Y{p}_99_b10"] = y[p]
    out["T_sum_yields_99_b10"] = sum(y.values())
    for s in SETS:
        for T in P["sets"][s]["range"]:
            out[f"R1_sum_over_global_{s}_{T:.0f}K"] = float(ratio_sum_global(P, s, T))
    band = [float(ratio_sum_global(Q, "97", P["sets"]["97"]["range"][0])) for Q in corners(P, "97", with_glob=True, factor=1.0)]
    out["R1_sum_over_global_97_553K_band_lo"], out["R1_sum_over_global_97_553K_band_hi"] = min(band), max(band)
    for T in P["T_state"]:
        out[f"R1_sC_14_with_kW_{T:.0f}K"] = float(selectivity(P, "14", T, with_kW=True)["C"])
    for s in SETS:
        for T in P["T_state"]:
            for p, v in selectivity(P, s, T).items():
                out[f"R2_s{p}_{s}_{T:.0f}K"] = float(v)
    for T in P["T_state"]:
        g = selectivity(P, "97", T, norm="global")
        for p, v in g.items():
            out[f"R2_s{p}_97_globalnorm_{T:.0f}K"] = float(v)
        out[f"R2_sum_97_globalnorm_{T:.0f}K"] = float(sum(g.values()))
    out["R2_Tpeak_sC_92_K"] = Tp = T_peak(P)
    out["R2_sC_92_at_Tpeak"] = float(selectivity(P, "92", Tp)["C"])
    for s in SETS:
        out[f"R3_sC_{s}_TF"] = float(selectivity(P, s, TF)["C"])
    for s in ("14", "95", "97", "99"):
        out[f"R3_T15_{s}_K"] = T15(P, s)
    out["R3_sC_92_Tinf"] = sC_limit(P, "92")
    out["R3_sC_92_450K"] = float(selectivity(P, "92", 450.0)["C"])
    out["R3_X450_92_b0.01"] = -math.expm1(-sum(float(ramp_integral(AE, 450.0, T0, R)) for AE in paths(P, "92").values()) / 0.01)
    for s in SETS:
        for b in P["beta_named"]:
            out[f"R3_YC_{s}_b{fmt(b)}"] = YC(P, s, b)
    for s in ("97", "99"):
        out[f"R3_betastar_{s}_K_per_s"] = beta_star(P, s)
    for s in SETS:
        v = [float(selectivity(Q, s, TF)["C"]) for Q in corners(P, s, factor=1.0)]
        out[f"R3_sC_{s}_TF_band_lo"], out[f"R3_sC_{s}_TF_band_hi"] = min(v), max(v)
    bc = beta_star_corners or {s: [beta_star(Q, s, n_scan=8) for Q in corners(P, s, factor=1.0)] for s in ("97", "99")}
    for s in ("97", "99"):
        out[f"R3_betastar_{s}_band_lo"], out[f"R3_betastar_{s}_band_hi"] = min(bc[s]), max(bc[s])
    out["R3_sC_92_Tinf_band_lo"] = min(sC_limit(Q, "92") for Q in corners(P, "92", factor=1.0))
    for c in COMPONENTS:
        out[f"R4_char_iso_{c}_TF"] = float(chain_iso(P, c, TF))
        if c != "lig":
            out[f"R4_Tx_k1_eq_k23_{c}_K"] = T_cross(P, c)
        for b in (0.01, 1.0, 100.0):
            out[f"R4_char_k1inf_{c}_b{fmt(b)}"] = chain_k1inf(P, c, b)
            out[f"R4_char_{c}_b{fmt(b)}"] = chain_heatup(P, c, b)
    out.update(model_rows)
    return out

"""Studies R1-R7 and the validations of page E2.4 as functions of one configuration, for the break table.

Every study takes the printed tables ``PR`` (from ``printed``) and a configuration ``Cfg``; a defect enters through
a configuration field, everywhere that field enters. ``check_rows`` evaluates the page's functions at every row of
the independent check table (data/check_values.csv). Conversions are fractions inside, percentage points where a
name ends in ``_pts``.
"""

import itertools
import math
from dataclasses import dataclass, fields, replace

import numpy as np
from scipy.sparse.linalg import splu
from scipy.optimize import minimize, minimize_scalar
from pymrm.checks import find_roots, observed_orders

import model as M

EPS_WIN = (0.40, 0.60)       # CHOSEN eps_mf window
EPS_TEST = 0.50              # CHOSEN test-condition eps_mf
EPS_FIG = 0.48               # eps_mf reading from Figs 3 and 5 (reading E2)
OOS = (2, 3)                 # runs used in no fit: U = 0.50 and 0.75 m/s (row indices)
LADDER = (250, 500, 1000, 2000, 4000, 8000)
N_TABLE = 2000               # cells for the 36 Table 1 values (V4)
N_R7 = (500, 1000)           # cells for the second-order Richardson pair
C1_MIN, C2_HELD, C2_PRINTED, C6_T = 0.5, 0.5, 1.0, 2.0     # thresholds fixed before the run (CHOSEN)
C5_MIN = 0.01
DB_ALT = 0.0755              # bubble size inside Table 2's half unit (0.08 +- 0.005 m) at which eq 34 meets the drawn voidage


@dataclass(frozen=True)
class Cfg:
    """Configuration; the defaults are the page. Each other value is one break-table defect."""
    pe_mult: float = 1.0          # eq 37 Pe multiplied, everywhere
    dp: float = 0.0               # d_p override [m] everywhere (0: printed)
    pt_form: str = "gamma"        # CHOSEN P_T form of the GBT ("logistic" is a defect row)
    pt_mean: float = 0.0          # mean U_c of the CHOSEN P_T [m/s] (0: Fig. 2 caption's printed value)
    blend: str = "param"          # "pred": GBT by averaging predictions, not parameters
    gbt_pt0: bool = False         # the GBT column scored with P_T = 0
    sc_flip_refit: bool = False   # Sc exponent sign flipped in eq 37 during the f_Pe refit
    g2pb_shift: bool = False      # printed G2PB column misaligned by one row
    adpfr_shift: bool = False     # printed ADPFR column misaligned by one row
    data_shift: float = 0.0       # printed data column shifted [points]
    fv_exch_sqrt: float = 0.0     # pymrm route only: K x (1 + a / sqrt(n))
    fv_inlet: str = "danckwerts"  # pymrm route only
    fv_rate2: float = 1.0         # pymrm route only: second-order rate factor
    fv_single: bool = False       # pymrm route only: the linear solve in single precision
    eig_kh: float = 1.0           # eigen route only: K_H factor
    fv_ladder_offset: int = 0     # pymrm route only: ladder cells n + offset while the study assumes ratio 2
    db: float = 0.0               # bubble size [m] of the d_b study (0: DB_ALT, inside the half unit of Table 2's 0.08 m)


C0 = Cfg()
READS = {  # study: configuration fields it reads
    "r1": {"dp", "pt_form", "pt_mean"},
    "ident": {"pe_mult", "dp", "pt_form", "pt_mean", "eig_kh"},
    "r2": {"pe_mult", "dp", "adpfr_shift"},
    "r3": {"pe_mult", "dp", "sc_flip_refit", "data_shift"},
    "dbs": {"db", "pe_mult", "dp", "adpfr_shift", "g2pb_shift", "data_shift", "pt_form", "pt_mean", "eig_kh"},
    "split": {"pe_mult", "dp", "adpfr_shift", "g2pb_shift", "pt_form", "pt_mean", "gbt_pt0", "eig_kh"},
    "r4": {"pe_mult", "dp", "adpfr_shift", "pt_form", "pt_mean", "gbt_pt0", "g2pb_shift", "data_shift", "eig_kh"},
    "r5": {"pe_mult", "dp", "adpfr_shift", "pt_form", "pt_mean", "blend", "g2pb_shift", "eig_kh"},
    "r6": {"pe_mult", "dp", "adpfr_shift", "pt_form", "pt_mean", "g2pb_shift", "data_shift", "eig_kh"},
    "rd": {"pe_mult", "dp", "pt_form", "g2pb_shift", "adpfr_shift", "eig_kh"},
    "fv": {"pe_mult", "dp", "pt_form", "pt_mean", "g2pb_shift", "fv_exch_sqrt", "fv_inlet", "fv_rate2", "fv_single",
           "eig_kh", "fv_ladder_offset", "adpfr_shift"},
}


FIT_FIELDS = {"pe_mult", "dp", "g2pb_shift", "adpfr_shift", "eig_kh"}     # fields the joint fit reads


def changed(cfg, study):
    """True when ``cfg`` differs from the page in a field the study reads."""
    return any(getattr(cfg, f.name) != getattr(C0, f.name) for f in fields(Cfg) if f.name in READS[study])


# ------------------------------------------------------------------ printed tables
_KEYS = {"f_kq": "fkq", "f_Pe": "fPe", "phi_L0": "phiL0", "f_c": "fc", "D_m": "Dm", "D_t": "Dt", "d_b": "db",
         "d_p": "dp", "M_s0": "Ms0", "mu_G": "mu", "rho_S": "rhos", "rho_G": "rhog", "g": "g"}


def _num(s):
    """Value and half a unit of the last printed digit of a printed string ("4.4 x 10^-5", "3.55%", "1580")."""
    s = s.strip()
    scale = 0.01 if s.endswith("%") else 1.0
    s = s.rstrip("%").strip()
    if " x 10^" in s:
        s, ex = s.split(" x 10^")
        scale *= 10.0 ** int(ex)
    dec = len(s.split(".")[1]) if "." in s else 0
    return float(s) * scale, 0.5 * 10.0 ** (-dec) * scale


def printed(df):
    """Parse the printed-tables CSV (read with dtype=str) into constants, half units and Table 1."""
    p, half = {}, {}
    for _, r in df[df.table != "T1"].iterrows():
        if r.quantity in _KEYS:
            p[_KEYS[r.quantity]], half[_KEYS[r.quantity]] = _num(r.printed)
    text = {r.quantity: _num(r.printed)[0] for _, r in df[df.table == "TEXT"].iterrows()}
    p["Ht"] = text["column height (text)"]
    t1 = df[df.table == "T1"]
    KR = sorted({float(k) for k in t1.k_r_per_s})
    US = sorted({float(u) for u in t1.U_m_per_s})
    T1 = {kr: {q: [int(t1[(t1.k_r_per_s.astype(float) == kr) & (t1.U_m_per_s.astype(float) == u)
                         & (t1.quantity == q)].printed.iloc[0]) for u in US]
               for q in ("data", "GBT", "G2PB", "ADPFR")} for kr in KR}
    kr_half = {kr: _num(s)[1] for kr, s in zip(KR, sorted(set(t1.k_r_per_s), key=float))}
    uh = {_num(s)[1] for s in t1.U_m_per_s}
    if len(uh) != 1:
        raise RuntimeError("U is not printed to one number of decimals in Table 1")
    return dict(p=p, half=half, T1=T1, KR=KR, US=US, kr_half=kr_half, U_half=uh.pop(), uc_mean=text["mean U_c (Fig. 2 caption)"],
                uc_text=text["U_c (text, Fig. 2 assumption)"], sigma=text["sigma (text and Fig. 2 caption)"],
                Dt_text=text["column diameter (text)"] / 1000.0)


def params(PR, cfg):
    """Constants under the configuration (d_p override, Pe multiplier)."""
    p = dict(PR["p"])
    if cfg.dp:
        p["dp"] = cfg.dp
    if cfg.pe_mult != 1.0:
        p["pe_mult"] = cfg.pe_mult
    return p


def table(PR, cfg):
    """Table 1 columns under the configuration (data shift, G2PB misalignment)."""
    T = {kr: {q: list(v) for q, v in d.items()} for kr, d in PR["T1"].items()}
    for kr in T:
        T[kr]["data"] = [x + cfg.data_shift for x in T[kr]["data"]]
        for col, on in (("G2PB", cfg.g2pb_shift), ("ADPFR", cfg.adpfr_shift)):
            if on:
                T[kr][col] = [T[kr][col][0]] + T[kr][col][:-1]
    return T


def pt_readings(PR, cfg):
    """P_T readings: the CHOSEN gamma (mean 0.485), gamma mean 0.49, gamma at eq 31's U_c, logistic 0.485."""
    mu, sd = (cfg.pt_mean or PR["uc_mean"]), PR["sigma"]
    uc31 = float(M.closures(params(PR, cfg), 0.5, 0.5)["Uc"])
    chosen = (lambda U: M.pt_gamma(U, mu, sd)) if cfg.pt_form == "gamma" else (lambda U: M.pt_logistic(U, mu, sd))
    return {"gamma485": chosen, "gamma49": lambda U: M.pt_gamma(U, PR["uc_text"], sd),
            "gammaUc31": lambda U: M.pt_gamma(U, uc31, sd), "logistic485": lambda U: M.pt_logistic(U, PR["uc_mean"], sd)}


def x2(p, kr, U, e, PT, m=1.0, rate="A", kh=1.0, split="eq34"):
    """Exact two-phase conversion (eigen route)."""
    return float(M.two_phase_exact(M.phases(p, kr, U, e, float(PT), m, rate, split), kh)["X"])


def xad(p, kr, U, e, m=1.0):
    return float(M.x_adpfr(p, kr, U, e, m))


def xgbt(p, kr, U, e, m, ptf, cfg):
    """GBT conversion: parameters averaged (the model) or, as a defect, predictions averaged."""
    pt = float(ptf(U))
    if cfg.blend == "pred":
        return pt * xad(p, kr, U, e, m) + (1.0 - pt) * x2(p, kr, U, e, 0.0, m, kh=cfg.eig_kh)
    return x2(p, kr, U, e, pt, m, kh=cfg.eig_kh)


def _hit(x, pv):
    """Within the printed half unit: |100 X - printed| <= 0.5, and "100" read as >= 99.5."""
    return (x >= 99.5) if pv == 100 else (abs(x - pv) <= 0.5)


# ------------------------------------------------------------------ R1: closures and the transition (C4)
def r1(PR, cfg=C0):
    p = params(PR, cfg)
    c = M.closures(p, 0.5, EPS_TEST)
    out = dict(Ar=float(c["Ar"]), Umf_mm_s=1e3 * float(c["Umf"]), Uc_eq31=float(c["Uc"]))
    ucs = []
    for s in itertools.product((-1.0, 1.0), repeat=5):
        q = dict(p)
        for k, sg in zip(("dp", "mu", "rhog", "rhos", "g"), s):
            q[k] = p[k] + sg * PR["half"][k]
        ucs.append(float(M.closures(q, 0.5, 0.5)["Uc"]))
    out.update(Uc_corner_min=min(ucs), Uc_corner_max=max(ucs), c4_margin=PR["uc_mean"] - max(ucs))
    ptf = pt_readings(PR, cfg)["gamma485"]
    mu, sd = (cfg.pt_mean or PR["uc_mean"]), PR["sigma"]
    out.update(gamma_k=(mu / sd) ** 2, gamma_theta=(sd ** 2 / mu), PT_at_mean=float(ptf(PR["uc_mean"])),
               PT_test=float(ptf(0.5)), gamma_mode=((mu / sd) ** 2 - 1.0) * sd ** 2 / mu)
    for k in ("eps", "H", "Pe", "Dz", "Ub", "kq"):
        out[f"tc_{k}"] = float(c[k])
    return out


# ------------------------------------------------------------------ identities and second routes at the test condition
def ident(PR, cfg=C0):
    """Eigen route against solve_bvp (GBT, G2PB), P_T = 1 against the Danckwerts closed form (identity), psi_L at
    P_T = 0 against P_T = 1 (identity of eq 30), and the stiffness of the G2PB system, at the test condition."""
    p = params(PR, cfg)
    pt = float(pt_readings(PR, cfg)["gamma485"](0.5))
    out, gaps = {}, []
    for lab, PT in (("GBT", pt), ("G2PB", 0.0)):
        ph = M.phases(p, 2.41, 0.5, EPS_TEST, PT)
        ex = M.two_phase_exact(ph, cfg.eig_kh)
        out[f"tc_X_{lab}"] = float(ex["X"])
        gaps.append(abs(float(ex["X"]) - M.two_phase_bvp(ph)))
        if lab == "G2PB":
            out["stiff_lamH"] = float(np.max(np.abs(ex["lam"])) * ph["H"])
            out["tc_uH_G2PB"] = float(ph["uH"])
    out["eig_bvp_gap_max"] = max(gaps)
    out["tc_X_ADPFR"] = xad(p, 2.41, 0.5, EPS_TEST)
    out["pt1_minus_adpfr"] = abs(x2(p, 2.41, 0.5, EPS_TEST, 1.0, kh=cfg.eig_kh) - out["tc_X_ADPFR"])
    out["psiL_identity"] = abs(M.phases(p, 2.41, 0.5, EPS_TEST, 0.0)["psiL"]
                               - M.phases(p, 2.41, 0.5, EPS_TEST, 1.0)["psiL"])
    return out


# ------------------------------------------------------------------ R2: the ADPFR column (C1)
def _corner_params(PR, p):
    """All rounding corners: the 11 shared constants, each k_r on its own sign, and U (one sign for every row)."""
    ck = ["fPe", "Dm", "dp", "mu", "rhog", "rhos", "Dt", "Ms0", "db", "fc", "g"]
    nk = len(PR["KR"])
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=len(ck) + nk + 1)))
    q = dict(p)
    for j, k in enumerate(ck):
        q[k] = p[k] + signs[:, j] * PR["half"][k]
    return q, signs[:, len(ck):len(ck) + nk], signs[:, -1]


def c1_scan(PR, p, h_pe="bed", eps_grid=None, T1=None, u_corners=True):
    """Minimum over the rounding corners (the 11 shared printed inputs, each k_r and U, all on their half units) and
    eps_mf of the mean excess of the closed form over the 11 printed ADPFR entries below 100; the printed ADPFR column
    is taken as exact (its own half unit is the 0.5 threshold). Each row's X depends on its own U only and decreases
    with U (asserted at every scanned corner and eps_mf), so one sign of U for all six values gives the exact minimum
    over independent signs of the six. Also the row-wise smallest excess, the largest count within 0.5, the corner
    count (the length of the scanned array) and the largest dX/dU over rows, corners and eps_mf [per m/s].
    ``u_corners=False`` keeps U at its printed values (the other 13 inputs still on their corners): the scan that the
    independent check values were computed for."""
    q, skr, sU = _corner_params(PR, p)
    T1 = PR["T1"] if T1 is None else T1
    eps_grid = np.linspace(*EPS_WIN, 21) if eps_grid is None else np.atleast_1d(eps_grid)
    uh = PR["U_half"] if u_corners else 0.0
    best_n, worst, per_eps, dxdu = 0, np.inf, [], -np.inf
    for e in eps_grid:
        cnt = np.zeros(len(sU))
        sexc = np.zeros(len(sU))
        for kr in PR["KR"]:
            krv = kr + skr[:, PR["KR"].index(kr)] * PR["kr_half"][kr]
            for i, U in enumerate(PR["US"]):
                pv = T1[kr]["ADPFR"][i]
                x = 100.0 * M.x_adpfr(q, krv, U + sU * uh, e, h_pe=h_pe)
                if u_corners:
                    xo = 100.0 * M.x_adpfr(q, krv, U - sU * uh, e, h_pe=h_pe)   # the other end of the same U interval
                    xc = 100.0 * M.x_adpfr(q, krv, U, e, h_pe=h_pe)
                    if not (np.all(sU * (x - xc) < 0) and np.all(sU * (xc - xo) < 0)):
                        raise RuntimeError("C1 scan: X does not decrease with U at every corner")
                    dxdu = max(dxdu, float(((x - xo) / (2.0 * uh * sU)).max()))
                cnt += (x >= 99.5) if pv == 100 else (np.abs(x - pv) <= 0.5)
                if pv < 100:
                    worst = min(worst, float((x - pv).min()))
                    sexc += x - pv
        best_n = max(best_n, int(cnt.max()))
        per_eps.append(float((sexc / 11.0).min()))
    return dict(min_mean=min(per_eps), per_eps=np.array(per_eps), rowwise_min=worst, count_max=best_n,
                n_corners=len(sU), dxdu_max=dxdu)


def m_window(PR, p, e, T1):
    """Range of the Pe multiplier m for which all 12 closed-form values lie within the printed half unit."""
    lo, hi = [], []
    for kr in PR["KR"]:
        for i, U in enumerate(PR["US"]):
            pv = T1[kr]["ADPFR"][i]
            for target, store in (((pv - 0.5) if pv < 100 else 99.5, lo), (pv + 0.5, hi)):
                if pv == 100 and store is hi:
                    continue
                r = find_roots(lambda m_: 100.0 * xad(p, kr, U, e, m_) - target, 0.05, 5.0, n_scan=48, log=True)
                if len(r["roots"]) > 1:
                    raise RuntimeError(f"m window: {len(r['roots'])} roots at k_r {kr}, U {U}")
                if not r["roots"]:
                    return np.nan, np.nan        # this entry cannot be reached for m in [0.05, 5]: no window
                store.append(r["roots"][0])
    return max(lo), min(hi)


def sc10_eps(PR, p, T1):
    """The eps_mf at which the Schmidt-number factor 10^-0.2317 enters (lower edge) and leaves (upper edge) the window
    of the Pe multiplier m that reproduces all twelve ADPFR entries. Both window edges fall with eps_mf, so where the
    factor lies outside the window over the whole eps_mf range the crossing is at or beyond the range end, and that
    end is returned."""
    m10 = 10.0 ** -0.2317
    out = []
    for idx in (0, 1):
        def f(e_):
            return m_window(PR, p, e_, T1)[idx] - m10
        r = find_roots(f, *EPS_WIN, n_scan=5)
        if len(r["roots"]) > 1:
            raise RuntimeError(f"sc10 window edge {idx}: {len(r['roots'])} roots")
        out.append(r["roots"][0] if r["roots"] else (EPS_WIN[1] if f(EPS_WIN[0]) > 0 else EPS_WIN[0]))
    return tuple(out)


def m_window_box(PR, p, T1, levels=(0.0, 0.25, 0.5, 1.0)):
    """Range of the Pe multiplier m that reproduces all twelve ADPFR entries over C1's rounding corners: every sign
    combination of its 13 constants, with U shifted by each fraction in ``levels`` of its half unit (one sign for all).

    X depends on eps_mf only through (1 - eps_mf)^-0.2854 in Pe, a factor common to all rows, so the window is found at
    one eps_mf and scaled to the ends of EPS_WIN. X rises with Pe, hence bisection in log m. Returns (lowest m at
    the upper end, highest m at the lower end of EPS_WIN); nan where no input set admits a common m."""
    lo_all, hi_all = [], []
    e = EPS_TEST
    q, skr, sU = _corner_params(PR, p)
    n = len(sU)
    for lv in levels:
        lo, hi = np.full(n, -np.inf), np.full(n, np.inf)
        for j, kr in enumerate(PR["KR"]):
            krv = kr + skr[:, j] * PR["kr_half"][kr]
            for i, U in enumerate(PR["US"]):
                Uv = U + lv * sU * PR["U_half"]
                c = M.closures(q, Uv, e)
                pv = T1[kr]["ADPFR"][i]
                for target, upper in (((pv - 0.5) / 100.0, False), ((pv + 0.5) / 100.0, True)):
                    if upper and pv == 100:
                        continue
                    a, b = np.full(n, math.log(0.05)), np.full(n, math.log(5.0))
                    for _ in range(36):
                        mid = 0.5 * (a + b)
                        below = M.x_danckwerts(krv * c["phiH"] / Uv, np.exp(mid) * c["Pe"]) < target
                        a, b = np.where(below, mid, a), np.where(below, b, mid)
                    edge = np.exp(0.5 * (a + b))
                    lo, hi = (lo, np.minimum(hi, edge)) if upper else (np.maximum(lo, edge), hi)
        ok = lo <= hi
        if ok.any():
            lo_all.append(lo[ok].min())
            hi_all.append(hi[ok].max())
    if not lo_all:
        return np.nan, np.nan
    s = [((1.0 - x) / (1.0 - e)) ** 0.2854 for x in EPS_WIN]
    return min(lo_all) * s[1], max(hi_all) * s[0]


def sc10_fraction(PR, p, T1, e, upper=False):
    """Smallest fraction t (largest with ``upper``: the shifts reproduce the entries only between the two) of their half units by which M_s0 falls and f_c and D_t rise until the factor 10^-0.2317
    reproduces all twelve ADPFR entries at eps_mf = e (nan when it does not for t up to 1)."""
    def worst(t):
        q = dict(p, Ms0=p["Ms0"] - t * PR["half"]["Ms0"], fc=p["fc"] + t * PR["half"]["fc"],
                 Dt=p["Dt"] + t * PR["half"]["Dt"])
        d = []
        for kr in PR["KR"]:
            for i, U in enumerate(PR["US"]):
                x, pv = 100.0 * xad(q, kr, U, e, 10.0 ** -0.2317), T1[kr]["ADPFR"][i]
                d.append(99.5 - x if pv == 100 else abs(x - pv) - 0.5)
        return max(d)
    if worst(0.0) <= 0.0:
        return 0.0
    r = find_roots(worst, 0.0, 1.0, n_scan=41)
    return r["roots"][-1 if upper else 0] if r["roots"] else np.nan


def r2(PR, cfg=C0):
    p = params(PR, cfg)
    T1 = table(PR, cfg)
    out = {}
    for e in EPS_WIN:
        exc, n, mg = [], 0, np.inf
        for kr in PR["KR"]:
            for i, U in enumerate(PR["US"]):
                pv = T1[kr]["ADPFR"][i]
                x = 100.0 * xad(p, kr, U, e)
                n += _hit(x, pv)
                mg = min(mg, abs(x - 99.5) if pv == 100 else abs(abs(x - pv) - 0.5))
                if pv < 100:
                    exc.append(x - pv)
        tag = f"{e:.2f}"
        out[f"a_count_m1_eps{tag}"], out[f"a_margin_m1_eps{tag}"] = n, mg
        out[f"a_min_excess_eps{tag}"] = min(exc)
        out[f"a_mean_excess_eps{tag}"] = float(np.mean(exc))
    for h in ("bed", "Ht", "Hmf"):
        s = c1_scan(PR, p, h, T1=T1)
        out[f"c1_min_mean_{h}"] = s["min_mean"]
        out[f"c1_margin_{h}"] = s["min_mean"] - C1_MIN
        out[f"c1_rowwise_min_{h}"] = s["rowwise_min"]
        out[f"c1_count_max_{h}"] = s["count_max"]
        if h == "bed":
            out["c1_n_corners"], out["c1_dxdu_max"] = s["n_corners"], s["dxdu_max"]
        out[f"_per_eps_{h}"] = s["per_eps"]
        # where an alternative reading flips the verdict: the eps_mf at which the corner minimum crosses 0.5
        if s["min_mean"] < C1_MIN:
            r = find_roots(lambda e_: c1_scan(PR, p, h, e_, T1)["min_mean"] - C1_MIN, *EPS_WIN, n_scan=21)
            if len(r["roots"]) > 1:
                raise RuntimeError(f"C1 flip under H reading {h}: {len(r['roots'])} roots")
            out[f"c1_flip_eps_{h}"] = r["roots"][0] if r["roots"] else np.nan   # nan: fails over the whole window
    for e in (0.40, 0.50, 0.60):
        lo, hi = m_window(PR, p, e, T1)
        out[f"w_lo_eps{e:.2f}"], out[f"w_hi_eps{e:.2f}"] = lo, hi
    out["w_union_lo"] = min(out[f"w_lo_eps{e:.2f}"] for e in (0.40, 0.50, 0.60))
    out["w_union_hi"] = max(out[f"w_hi_eps{e:.2f}"] for e in (0.40, 0.50, 0.60))
    out["m_sc10"] = 10.0 ** -0.2317
    out["sc10_eps_lo"], out["sc10_eps_hi"] = sc10_eps(PR, p, T1)
    out["m_sc10_in_window"] = min(out["m_sc10"] - out["w_union_lo"], out["w_union_hi"] - out["m_sc10"])
    out["w_box_lo"], out["w_box_hi"] = m_window_box(PR, p, T1)
    out["sc10_frac_eps048"], out["sc10_frac_eps0513"] = (sc10_fraction(PR, p, T1, e) for e in (EPS_FIG, 0.513))
    out["sc10_frac_hi_eps048"], out["sc10_frac_hi_eps0513"] = (sc10_fraction(PR, p, T1, e, True) for e in (EPS_FIG, 0.513))
    # break-plan value: mean excess at m = 0.58, eps_mf 0.50
    exc, n = [], 0
    for kr in PR["KR"]:
        for i, U in enumerate(PR["US"]):
            pv = T1[kr]["ADPFR"][i]
            x = 100.0 * xad(p, kr, U, 0.50, 0.58)
            n += _hit(x, pv)
            if pv < 100:
                exc.append(x - pv)
    out["_k_c1_count"], out["_k_c1_mean"] = n, float(np.mean(exc))
    s0 = c1_scan(PR, p, "bed", T1=T1, u_corners=False)         # U at its printed values: what the check values cover
    out["_c1u_min_mean"], out["_c1u_rowwise"], out["_c1u_count"] = s0["min_mean"], s0["rowwise_min"], s0["count_max"]
    return out


# ------------------------------------------------------------------ R3: the paper's f_Pe step repeated (C3)
def r3(PR, cfg=C0):
    p = params(PR, cfg)
    T1 = table(PR, cfg)
    rows = [(kr, U) for kr in PR["KR"] for U in (0.95, 1.15)]
    dv = [T1[kr]["data"][PR["US"].index(U)] for kr, U in rows]
    msc = float(M.closures(p, 0.5, 0.5)["Sc"]) ** (2 * 0.2317) if cfg.sc_flip_refit else 1.0

    def fit(d, e, p=p):
        def sse(f):
            q = dict(p, fPe=f)
            return sum((100.0 * xad(q, kr, U, e, msc) - di) ** 2 for (kr, U), di in zip(rows, d))
        return minimize_scalar(sse, bounds=(0.01, 1.0), method="bounded", options=dict(xatol=1e-12)).x

    out = {"f_ls_eps0.50": fit(dv, 0.50)}
    ls = [fit([d + s for d, s in zip(dv, sg)], e) for e in EPS_WIN
          for sg in itertools.product((-0.5, 0.5), repeat=4)]
    out.update(f_ls_lo=min(ls), f_ls_hi=max(ls), c3_margin=p["fPe"] - max(ls))
    ck = ("Ms0", "fc", "Dt")            # the inputs of the Damkoehler number, on their corners with the data at +0.5
    out["f_ls_hi_inputs"] = max(
        fit([d + 0.5 for d in dv], e, dict(p, **{k: p[k] + s * PR["half"][k] for k, s in zip(ck, sg)}))
        for e in EPS_WIN for sg in itertools.product((-1.0, 1.0), repeat=3))
    single = []
    for e in EPS_WIN:
        for (kr, U), d in zip(rows, dv):
            for t in (d - 0.5, d + 0.5):
                r = find_roots(lambda f: 100.0 * xad(dict(p, fPe=f), kr, U, e, msc) - t, 1e-3, 5.0, n_scan=48,
                               log=True)
                if len(r["roots"]) != 1:
                    raise RuntimeError("single-point f_Pe: not one root")
                single.append(r["roots"][0])
    out.update(f_single_lo=min(single), f_single_hi=max(single))
    return out


# ------------------------------------------------------------------ R4: joint fit and the held-out GBT column (C2)
def fit(PR, cfg=C0):
    """Joint least-squares (m, eps_mf) on the 11 ADPFR entries below 100 and the 12 G2PB entries (CHOSEN rule)."""
    p = params(PR, cfg)
    T1 = table(PR, cfg)

    def resid(m, e):
        r = []
        for kr in PR["KR"]:
            for i, U in enumerate(PR["US"]):
                if T1[kr]["ADPFR"][i] < 100:
                    r.append(100.0 * xad(p, kr, U, e, m) - T1[kr]["ADPFR"][i])
                r.append(100.0 * x2(p, kr, U, e, 0.0, m, kh=cfg.eig_kh) - T1[kr]["G2PB"][i])
        return np.array(r)

    f = minimize(lambda x: np.sum(resid(*x) ** 2), [0.6, 0.5], method="Nelder-Mead",
                 options=dict(xatol=1e-10, fatol=1e-11, maxiter=1000))
    f1 = minimize_scalar(lambda e: np.sum(resid(1.0, e) ** 2), bounds=EPS_WIN, method="bounded",
                         options=dict(xatol=1e-11))
    f48 = minimize_scalar(lambda m: np.sum(resid(m, EPS_FIG) ** 2), bounds=(0.3, 1.5), method="bounded",
                          options=dict(xatol=1e-11))
    return dict(m_star=f.x[0], eps_star=f.x[1], rms_fit=math.sqrt(f.fun / 23), eps_m1=f1.x,
                rms_m1=math.sqrt(f1.fun / 23), m_eps048=f48.x, rms_eps048=math.sqrt(f48.fun / 23))


# codehealth: allow params -- the scored column, the fit point, P_T and two documented reading switches
def col_score(PR, cfg, col, m, e, ptf=None, rate="A", split="eq34", p=None):
    """Count within the printed half unit, rms [points] and the count's margin (smallest distance of an entry's
    |deviation| from the half unit, points) of one Table 1 model column. ``p`` replaces the constants of the
    configuration."""
    p = params(PR, cfg) if p is None else p
    T1 = table(PR, cfg)
    d, n, mg = [], 0, np.inf
    for kr in PR["KR"]:
        for i, U in enumerate(PR["US"]):
            if col == "ADPFR":
                x = 100.0 * (xad(p, kr, U, e, m) if rate == "A" else x2(p, kr, U, e, 1.0, m, rate))
            elif col == "G2PB":
                x = 100.0 * x2(p, kr, U, e, 0.0, m, rate, cfg.eig_kh, split)
            elif split != "eq34":
                x = 100.0 * x2(p, kr, U, e, ptf(U), m, rate, cfg.eig_kh, split)
            else:
                x = 100.0 * xgbt(p, kr, U, e, m, ptf, cfg)
            v = T1[kr][col][i]
            n += _hit(x, v)
            d.append(min(0.0, x - 99.5) if v == 100 else x - v)
            mg = min(mg, abs(x - 99.5) if v == 100 else abs(abs(x - v) - 0.5))
    return n, math.sqrt(np.mean(np.square(d))), mg


def r4(PR, cfg=C0, F=None):
    F = fit(PR, cfg) if F is None else F
    out = {k: float(v) for k, v in F.items()}
    out["m_star_over_sc10"] = F["m_star"] / 10.0 ** -0.2317
    sets = {"mstar": (F["m_star"], F["eps_star"]), "m1": (1.0, F["eps_m1"]), "eps048": (F["m_eps048"], EPS_FIG)}
    for col in ("ADPFR", "G2PB"):
        for lab, (m, e) in sets.items():
            out[f"{col}_{lab}_count"], out[f"{col}_{lab}_rms"], out[f"{col}_{lab}_margin"] = col_score(
                PR, cfg, col, m, e)
    PTR = pt_readings(PR, cfg)
    for lab, (m, e) in sets.items():
        for name, f in PTR.items():
            fsc = (lambda U: 0.0) if cfg.gbt_pt0 else f
            (out[f"GBT_{lab}_{name}_count"], out[f"GBT_{lab}_{name}_rms"],
             out[f"GBT_{lab}_{name}_margin"]) = col_score(PR, cfg, "GBT", m, e, fsc)
    # bias of the GBT against the printed data at U >= 0.75 m/s: the printed Pe and m*
    p, T1 = params(PR, cfg), table(PR, cfg)
    for lab in ("m1", "mstar"):
        m, e = sets[lab]
        out[f"bias_{lab}_highU"] = float(np.mean([100.0 * xgbt(p, kr, U, e, m, PTR["gamma485"], cfg) - T1[kr]["data"][i]
                                                  for kr in PR["KR"] for i, U in enumerate(PR["US"]) if U >= 0.75]))
    out["c2_held_margin"] = C2_HELD - out["GBT_mstar_gamma485_rms"]
    out["c2_printed_margin"] = out["GBT_m1_gamma485_rms"] - C2_PRINTED
    return out


# ------------------------------------------------------------------ the gas split in the bubbling limit of eq 27
SPLITS = ("eq34", "Umf")
FIG4_U = (0.10, 0.30, 0.50, 0.70)       # velocities at which Fig. 4's gas split is scored


def split_fit(PR, cfg, split, p=None):
    """The joint fit of ``fit`` for one gas split: free (m, eps_mf), and m alone at eps_mf = EPS_FIG. ``p`` replaces
    the constants of the configuration."""
    p, T1 = (params(PR, cfg) if p is None else p), table(PR, cfg)

    def sse(m, e):
        s = 0.0
        for kr in PR["KR"]:
            for i, U in enumerate(PR["US"]):
                if T1[kr]["ADPFR"][i] < 100:
                    s += (100.0 * xad(p, kr, U, e, m) - T1[kr]["ADPFR"][i]) ** 2
                s += (100.0 * x2(p, kr, U, e, 0.0, m, kh=cfg.eig_kh, split=split) - T1[kr]["G2PB"][i]) ** 2
        return s

    f = minimize(lambda v: sse(*v), [0.6, 0.5], method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-11, maxiter=1000))
    g = minimize_scalar(lambda m: sse(m, EPS_FIG), bounds=(0.3, 1.5), method="bounded", options=dict(xatol=1e-11))
    return dict(m_free=f.x[0], eps_free=f.x[1], rms_free=math.sqrt(f.fun / 23), m_joint048=g.x,
                rms_joint048=math.sqrt(g.fun / 23))


def split_study(PR, cfg=C0):
    """The two readings of the bubbling limit of u_L in eq 27 side by side: eq 34 and the dense phase at U_mf.

    Both get the same freedom: eps_mf = EPS_FIG with m from the ADPFR column alone (the middle of the window that
    reproduces its twelve entries, the same for both splits), and the free joint fit. Scores: Table 1's columns and
    the H-phase gas flow of Fig. 4 (``PR["fig4"]``, per cent) under the logistic P_T."""
    p, T1 = params(PR, cfg), table(PR, cfg)
    PTR = pt_readings(PR, cfg)
    fg, fl, fa, fc = ((lambda U: 0.0,) * 4) if cfg.gbt_pt0 else (
        PTR["gamma485"], PTR["logistic485"], PTR["gamma49"], PTR["gammaUc31"])
    cols = (("G2PB", "G2PB", None), ("GBTg", "GBT", fg), ("GBTl", "GBT", fl), ("GBTa", "GBT", fa), ("GBTc", "GBT", fc))
    out = {}
    lo, hi = m_window(PR, p, EPS_FIG, T1)
    mw = 0.5 * (lo + hi) if lo <= hi else np.nan
    out["sp_m048"] = mw
    if np.isfinite(mw):
        out["sp_ADPFR_count"], out["sp_ADPFR_rms"], _ = col_score(PR, cfg, "ADPFR", mw, EPS_FIG)
    for sp in SPLITS:
        out.update({f"sp_{sp}_{k}": float(v) for k, v in split_fit(PR, cfg, sp).items()})
        settings = (("free", out[f"sp_{sp}_m_free"], out[f"sp_{sp}_eps_free"]),) + (
            (("048", mw, EPS_FIG),) if np.isfinite(mw) else ())
        for st, m, e in settings:
            for lab, col, f in cols:
                (out[f"sp_{sp}_{st}_{lab}_count"], out[f"sp_{sp}_{st}_{lab}_rms"],
                 out[f"sp_{sp}_{st}_{lab}_margin"]) = col_score(PR, cfg, col, m, e, f, split=sp)
        for U in PR["fig4"]:
            q = M.phases(p, 2.41, U, EPS_FIG, float(PTR["logistic485"](U)), split=sp)["qH"]
            out[f"sp_{sp}_qH_U{U:.3f}"] = 100.0 * float(q)
        out[f"sp_{sp}_fig4_dev"] = max(abs(out[f"sp_{sp}_qH_U{U:.3f}"] - PR["fig4"][U]) for U in FIG4_U)
    return out


def db_study(PR, cfg=C0):
    """Eq 34 with the bubble size changed inside the half unit of Table 2's 0.08 m (``cfg.db``, default DB_ALT).

    Everything else is as printed: the joint fit of (m, eps_mf) to the ADPFR and G2PB columns, and, at the drawn
    voidage EPS_FIG with m refitted, the entries of the G2PB and GBT (gamma P_T) columns within their half unit."""
    p = dict(params(PR, cfg), db=cfg.db or DB_ALT)
    f = split_fit(PR, cfg, "eq34", p)
    ptf = pt_readings(PR, cfg)["gamma485"]
    out = dict(db_m=f["m_free"], db_eps_free=f["eps_free"], db_rms_free=f["rms_free"], db_m048=f["m_joint048"],
               db_rms048=f["rms_joint048"], db_used=p["db"])
    pl = pt_readings(PR, cfg)["logistic485"]
    out["db_fig4_dev"] = max(abs(100.0 * float(M.phases(p, 2.41, U, EPS_FIG, float(pl(U)), split="eq34")["qH"])
                                 - PR["fig4"][U]) for U in FIG4_U)
    for lab, col, g in (("G2PB", "G2PB", None), ("GBT", "GBT", ptf)):
        out[f"db_{lab}_count"], out[f"db_{lab}_rms"], out[f"db_{lab}_margin"] = col_score(
            PR, cfg, col, f["m_joint048"], EPS_FIG, g, p=p)
    return out


# ------------------------------------------------------------------ R5: what the blending does (C5) and the gas split
def _scan_max(fun, lo=0.05, hi=1.2, n=116):
    """Bounded maximisation refined from a scan of the whole window (the scan only brackets the maximum)."""
    ug = np.linspace(lo, hi, n)
    v = np.array([fun(u) for u in ug])
    j = int(np.argmax(v))          # bracket only; the maximum is refined below
    if j in (0, n - 1):            # at or beyond the end of the window: the end value, not refined
        return float(v[j]), float(ug[j])
    r = minimize_scalar(lambda u: -fun(u), bounds=(ug[j - 1], ug[j + 1]), method="bounded",
                        options=dict(xatol=1e-10))
    return -r.fun, r.x


def r5(PR, cfg=C0, F=None):
    F = fit(PR, cfg) if F is None else F
    p = params(PR, cfg)
    PTR = pt_readings(PR, cfg)
    ms, es = F["m_star"], F["eps_star"]
    out = {}
    sets = [("mstar_gamma485", ms, es, "gamma485"), ("mstar_logistic485", ms, es, "logistic485"),
            ("m1_gamma485", 1.0, F["eps_m1"], "gamma485"), ("eps048_gamma485", F["m_eps048"], EPS_FIG, "gamma485")]
    for kr in PR["KR"]:
        for lab, m, e, ptn in sets:
            f = PTR[ptn]
            v, u = _scan_max(lambda U: 100.0 * (xgbt(p, kr, U, e, m, f, cfg)
                                                - max(x2(p, kr, U, e, 0.0, m, kh=cfg.eig_kh), xad(p, kr, U, e, m))))
            out[f"band_{kr}_{lab}"], out[f"band_U_{kr}_{lab}"] = v, u
        f = PTR["gamma485"]
        v, u = _scan_max(lambda U: 100.0 * (xgbt(p, kr, U, es, ms, f, cfg) - (
            float(f(U)) * xad(p, kr, U, es, ms) + (1.0 - float(f(U))) * x2(p, kr, U, es, 0.0, ms, kh=cfg.eig_kh))))
        out[f"pmp_{kr}"], out[f"pmp_U_{kr}"] = v, u
    out["c5_margin"] = min(out[f"band_{kr}_mstar_gamma485"] for kr in PR["KR"]) - C5_MIN
    out["c5_margin_all_readings"] = min(out[f"band_{kr}_{lab}"] for kr in PR["KR"] for lab, *_ in sets) - C5_MIN
    spread = 0.0
    for kr in PR["KR"]:
        for U in PR["US"]:
            v = [100.0 * xgbt(p, kr, U, es, ms, f, cfg) for f in PTR.values()]
            spread = max(spread, max(v) - min(v))
    out["pt_spread_table1"] = spread
    out.update(r5_split(PR, cfg, ms, es))
    return out


def r5_split(PR, cfg, ms, es):
    """Gas split (eqs 27, 30, 32, 34) at (m, eps_mf): q_H at three velocities, its P_T = 0 limit and zero."""
    p = params(PR, cfg)
    ptf = pt_readings(PR, cfg)["gamma485"]
    out = {"qH_limit": 1.0 - (1.0 - es) / (1.0 - p["phiL0"] - es)}
    for U in (0.10, 0.30, 1.15):
        out[f"qH_G2PB_U{U:.2f}"] = float(M.phases(p, 2.41, U, es, 0.0, ms)["qH"])
        out[f"qH_GBT_U{U:.2f}"] = float(M.phases(p, 2.41, U, es, float(ptf(U)), ms)["qH"])
    r = find_roots(lambda U: float(M.phases(p, 2.41, U, es, 0.0, ms)["qH"]), 0.01, 1.2, n_scan=120)
    if len(r["roots"]) != 1:
        raise RuntimeError("q_H = 0: not one root")
    out["qH_zero_U"] = r["roots"][0]
    return out


# ------------------------------------------------------------------ R6: Table 1's data (C6)
def r6(PR, cfg=C0, F=None):
    F = fit(PR, cfg) if F is None else F
    p = params(PR, cfg)
    T1 = table(PR, cfg)
    KR, ALL = PR["KR"], range(6)
    out = {}

    def mae(col, idx):
        return float(np.mean([abs(T1[kr]["data"][i] - T1[kr][col][i]) for kr in KR for i in idx]))

    def dmae(idx):
        lo = hi = 0.0
        for kr in KR:
            for i in idx:
                d, a, b = T1[kr]["data"][i], T1[kr]["GBT"][i], T1[kr]["G2PB"][i]
                v = [abs(d + x - a - y) - abs(d + x - b - z) for x in (-.5, 0, .5) for y in (-.5, .5)
                     for z in (-.5, .5)]
                lo, hi = lo + min(v), hi + max(v)
        return lo / (len(KR) * len(idx)), hi / (len(KR) * len(idx))

    for lab, idx in (("oos", OOS), ("all", ALL)):
        for col in ("GBT", "G2PB", "ADPFR"):
            out[f"mae_{col}_{lab}"] = mae(col, idx)
        out[f"dmae_lo_{lab}"], out[f"dmae_hi_{lab}"] = dmae(idx)
        dd = np.array([abs(T1[kr]["data"][i] - T1[kr]["GBT"][i]) - abs(T1[kr]["data"][i] - T1[kr]["G2PB"][i])
                       for kr in KR for i in idx])
        se = dd.std(ddof=1) / math.sqrt(len(dd))
        out[f"paired_mean_{lab}"], out[f"paired_se_{lab}"], out[f"paired_t_{lab}"] = dd.mean(), se, dd.mean() / se
    loo = []
    for kr0 in KR:
        for i0 in ALL:
            loo.append(np.mean([abs(T1[kr]["data"][i] - T1[kr]["GBT"][i]) - abs(T1[kr]["data"][i] - T1[kr]["G2PB"][i])
                                for kr in KR for i in ALL if (kr, i) != (kr0, i0)]))
    out["loo_min"], out["loo_max"] = min(loo), max(loo)
    # the printed end columns blended with P_T, no model: how close that comes to the printed GBT column
    for name in ("gamma485", "logistic485"):
        w = pt_readings(PR, cfg)[name]
        d = np.array([w(U) * T1[kr]["ADPFR"][i] + (1.0 - w(U)) * T1[kr]["G2PB"][i] - T1[kr]["GBT"][i]
                      for kr in KR for i, U in enumerate(PR["US"])], float)
        out[f"blend_{name}_rms"], out[f"blend_{name}_count"] = math.sqrt(np.mean(d ** 2)), int(np.sum(abs(d) <= 0.5))
        out[f"blend_{name}_margin"] = float(np.min(abs(abs(d) - 0.5)))
    ptf = pt_readings(PR, cfg)["gamma485"]
    ms, es = F["m_star"], F["eps_star"]
    for col in ("GBT", "G2PB", "ADPFR"):
        out[f"mae_recomputed_{col}_oos"] = float(np.mean([abs(T1[kr]["data"][i] - 100.0 * (
            xgbt(p, kr, PR["US"][i], es, ms, ptf, cfg) if col == "GBT" else
            x2(p, kr, PR["US"][i], es, 0.0, ms, kh=cfg.eig_kh) if col == "G2PB" else xad(p, kr, PR["US"][i], es, ms)))
            for kr in KR for i in OOS]))
    out["c6_t_margin"] = C6_T - abs(out["paired_t_oos"])
    out["c6_corner_contains_0"] = min(-out["dmae_lo_oos"], out["dmae_hi_oos"])
    return out


# ------------------------------------------------------------------ readings scored against Table 1 and the figures
def rd(PR, cfg=C0, F=None):
    F = fit(PR, cfg) if F is None else F
    p = params(PR, cfg)
    T1 = table(PR, cfg)
    es, out = F["eps_star"], {}
    for rate in ("B", "D"):
        for col in ("ADPFR", "G2PB"):
            (out[f"rate{rate}_{col}_count"], out[f"rate{rate}_{col}_rms"],
             out[f"rate{rate}_{col}_margin"]) = col_score(PR, cfg, col, 1.0, es, rate=rate)

    def rms_da(f):
        r = [100.0 * xad(p, kr * f, U, es) - T1[kr]["ADPFR"][i]
             for kr in PR["KR"] for i, U in enumerate(PR["US"]) if T1[kr]["ADPFR"][i] < 100]
        return math.sqrt(np.mean(np.square(r)))

    fd = minimize_scalar(rms_da, bounds=(0.5, 1.2), method="bounded", options=dict(xatol=1e-11))
    out["da_fit"], out["da_rms"] = fd.x, fd.fun
    for lab, q, f in (("da", p, fd.x), ("dt010", dict(p, Dt=PR["Dt_text"]), 1.0)):
        xs = [(100.0 * xad(q, kr * f, U, es), T1[kr]["ADPFR"][i]) for kr in PR["KR"] for i, U in enumerate(PR["US"])]
        out[f"{lab}_count"] = sum(_hit(x, v) for x, v in xs)
        out[f"{lab}_margin"] = min(abs(x - 99.5) if v == 100 else abs(abs(x - v) - 0.5) for x, v in xs)
    out.update(_densities(PR, p, es))
    return out


def _densities(PR, p, es):
    """Phase densities at U = 0.008 and q_H under the logistic P_T, bed density at 1.18 m/s (scored on Figs 4, 5)."""
    out, mu, sd = {}, PR["uc_mean"], PR["sigma"]
    for lab, e in (("epsstar", es), ("eps048", EPS_FIG)):
        ph = M.phases(p, 2.41, 0.008, e, float(M.pt_logistic(0.008, mu, sd)))
        out[f"rhoH_{lab}"], out[f"rhoL_{lab}"] = p["rhos"] * ph["phiH"], p["rhos"] * ph["phiL"]
        out[f"rho_bed_{lab}"] = p["rhos"] * float(M.closures(p, 1.18, e)["phi"])
        for U in (0.10, 0.30):
            out[f"qH_log_{lab}_U{U:.2f}"] = float(M.phases(p, 2.41, U, e, float(M.pt_logistic(U, mu, sd)))["qH"])
    return out


# ------------------------------------------------------------------ pymrm: ladder, Table 1 values, second order
def _fv(ph, n, cfg):
    return M.TwoPhaseFV(ph, n, inlet=cfg.fv_inlet, exch_sqrt=cfg.fv_exch_sqrt, rate2_scale=cfg.fv_rate2,
                       single=cfg.fv_single)


def _x2nd(ph, n, cfg):
    fv = _fv(ph, n, cfg)
    s1 = fv.solve()
    s2 = fv.solve2(s1.C)
    return s2.X, s2.nit, s2.companion()


def _refine_change(sol):
    """Relative change of the balance gap under one step of iterative refinement (double-precision residual, the
    solve's own LU)."""
    fv = sol.fv
    C = sol.C.ravel()
    C1 = C + splu(fv.lin).solve(-fv.t - fv.lin @ C)
    return abs(M.FVSolution(fv, C1.reshape(fv.n, 2), 1, 0).companion() / sol.companion() - 1.0)


def fv_study(PR, cfg=C0, F=None, figure=False):
    F = fit(PR, cfg) if F is None else F
    p = params(PR, cfg)
    ptf = pt_readings(PR, cfg)["gamma485"]
    out, comp = {}, []
    models = {"G2PB": 0.0, "GBT": float(ptf(0.5)), "PT1": 1.0}
    kr, U, e = 2.41, 0.5, EPS_TEST
    v2 = []
    for lab, PT in models.items():
        ph = M.phases(p, kr, U, e, PT)
        exact = float(M.two_phase_exact(ph, cfg.eig_kh)["X"])
        sols = {}

        def solve(n):
            s = _fv(ph, n, cfg).solve()
            sols[n] = s
            comp.append(s.companion())
            return s.X

        o = observed_orders(lambda n_: solve(n_ + cfg.fv_ladder_offset), LADDER)
        xs = np.asarray(o["values"], float)
        orders = np.asarray(o["orders"], float)
        rich = 2.0 * xs[1:] - xs[:-1]                     # first-order Richardson value of each pair
        gap = abs(rich[-1] - exact)
        allow = max(3.0 * abs(rich[-1] - rich[-2]), 1e-8)
        out[f"v1_orders_{lab}"] = orders
        out[f"v1_err_finest_{lab}"] = xs[-1] - exact
        out[f"v2_ratio_{lab}"] = gap / allow
        out[f"v2_gap_{lab}"] = gap
        out[f"_xs_{lab}"] = xs
        ns_ = np.array(sorted(sols))
        gaps_ = np.array([sols[n_].companion() for n_ in ns_])
        out[f"_v3_ns_{lab}"], out[f"_v3_gaps_{lab}"] = ns_, gaps_
        out[f"_v3_exp_{lab}"] = float(np.log(gaps_[-1] / gaps_[0]) / np.log(ns_[-1] / ns_[0]))
        out[f"_v3_refine_{lab}"] = _refine_change(sols[ns_[-1]])
        out[f"v1_diff_over_roundoff_{lab}"] = abs(xs[-1] - xs[-2]) / max(sols[max(sols)].companion(), 1e-16)
        v2.append(gap / allow)
        if figure and lab in ("G2PB", "GBT"):
            out[f"_profile_{lab}"] = (sols[1000].fv.x_c, sols[1000].C, M.two_phase_exact(ph)["profile"])
    allo = np.concatenate([out[f"v1_orders_{lab}"] for lab in models])
    out["v1_order_min"], out["v1_order_max"] = float(allo.min()), float(allo.max())
    gall = np.concatenate([out[f"_v3_gaps_{lab}"] for lab in models])
    out["v3_n_missed"], out["v3_n_pairs"] = int(np.sum(gall > 1e-12)), len(gall)      # the planned round-off bound
    ex_ = [out[f"_v3_exp_{lab}"] for lab in models]
    out["v3_exp_min"], out["v3_exp_max"] = min(ex_), max(ex_)
    out["v3_refine_change_max"] = max(out[f"_v3_refine_{lab}"] for lab in models)
    out["v2_ratio_max"] = max(v2)
    out["v1_diff_over_roundoff_min"] = min(out[f"v1_diff_over_roundoff_{lab}"] for lab in models)
    # V4: the 36 Table 1 values at n = 2000 against the eigen route at (m*, eps*)
    ms, es = F["m_star"], F["eps_star"]
    g4, xs36 = 0.0, {}
    for kr_ in PR["KR"]:
        for U_ in PR["US"]:
            for lab, PT in (("G2PB", 0.0), ("GBT", float(ptf(U_))), ("ADPFR", 1.0)):
                ph = M.phases(p, kr_, U_, es, PT, ms)
                s = _fv(ph, N_TABLE, cfg).solve()
                comp.append(s.companion())
                ref = xad(p, kr_, U_, es, ms) if lab == "ADPFR" else float(M.two_phase_exact(ph, cfg.eig_kh)["X"])
                g4 = max(g4, abs(s.X - ref))
                xs36[(kr_, U_, lab)] = s.X
    out["v4_gap_max"] = g4
    out["_xs36"] = xs36
    out["v3_companion_max"] = max(comp)
    # R7: second order at the test condition with (m*, eps*); Richardson of the pair N_R7; solve_bvp second route
    nits, v6 = [], []
    for lab, PT in (("ADPFR", 1.0), ("GBT", float(ptf(0.5))), ("G2PB", 0.0)):
        ph = M.phases(p, kr, U, es, PT, ms)
        xa, na, ca = _x2nd(ph, N_R7[0], cfg)
        xb, nb, cb = _x2nd(ph, N_R7[1], cfg)
        nits += [na, nb]
        comp.append(max(ca, cb))
        rich = 2.0 * xb - xa
        ref = M.adpfr_bvp2(p, kr, U, es, ms) if lab == "ADPFR" else M.two_phase_bvp(ph, order=2)
        out[f"r7_X_{lab}"] = rich
        v6.append(abs(rich - ref))
    out["v6_gap_max"] = max(v6)

    def band2(U_):
        pt = float(ptf(U_))
        xr = {}
        for lab, PT in (("ADPFR", 1.0), ("GBT", pt), ("G2PB", 0.0)):
            ph = M.phases(p, kr, U_, es, PT, ms)
            xa, na, _ = _x2nd(ph, N_R7[0], cfg)
            xb, nb, _ = _x2nd(ph, N_R7[1], cfg)
            nits.extend([na, nb])
            xr[lab] = 2.0 * xb - xa
        return 100.0 * (xr["GBT"] - max(xr["ADPFR"], xr["G2PB"]))

    v, u = _scan_max(band2, 0.40, 0.95, 12)
    out["r7_band_max"], out["r7_band_U"] = v, u
    out["r7_newton_iter_max"] = max(nits)
    out["v3_companion_max"] = max(comp)
    return out


# ------------------------------------------------------------------ the independent check table
def check_rows(PR, base, fit_ref):
    """The page's functions at every row of data/check_values.csv; ``base`` holds the studies' results.

    ``fit_ref`` = (m*, eps*) of the check table. The joint fit determines eps* only to about 1e-9 (the objective
    changes by 1e-12 over that range), so the rows evaluated at the fit point with an rtol finer than the fit's own
    (q_H, the densities, the prediction-averaging maximum) are evaluated at the check table's fit point; the page's
    own fit point is checked against it by F_m_star and F_eps_star.
    """
    p, F = PR["p"], base["_fit"]
    mr, er = fit_ref
    R1, R2, R3, R4, R5, R6, RD = (base[k] for k in ("r1", "r2", "r3", "r4", "r5", "r6", "rd"))
    mu, sd = PR["uc_mean"], PR["sigma"]
    cv = {}
    c = M.closures(p, 0.5, 0.5)
    cv.update(C_Ar=c["Ar"], C_Umf=c["Umf"], C_Ub_inf_0_711sqrt_gdb=c["ubinf"], C_Sc=c["Sc"], C_aI=c["aI"],
              C_Ac=c["Ac"], C_phiH_product_m=c["phiH"], C_gamma_shape_k=R1["gamma_k"],
              C_gamma_scale_theta=R1["gamma_theta"], C_logistic_scale=sd * math.sqrt(3) / math.pi,
              C_M_SC10=R2["m_sc10"])
    cv = {k.replace("0_711", "0.711"): v for k, v in cv.items()}
    for k in ("eps", "phi", "H", "Pe", "Dz", "Ub", "kq"):
        cv[f"TC_{k}"] = c[k]
    ptT = float(M.pt_gamma(0.5, mu, sd))
    cv.update(TC_PT_gamma=ptT, TC_PT_logistic=float(M.pt_logistic(0.5, mu, sd)), TC_Da_adpfr=2.41 * c["phiH"] / 0.5)
    for lab, PT in (("G2PB", 0.0), ("GBT", ptT), ("PT1", 1.0)):
        ph = M.phases(p, 2.41, 0.5, 0.5, PT)
        for k in ("uL", "DL", "phiL", "psiL", "phiH", "uH", "qL", "KL", "KH"):
            cv[f"TC_{lab}_{k}"] = ph[k]
        cv[f"TC_{lab}_X"] = M.two_phase_exact(ph)["X"]
    cv["TC_ADPFR_X_closed"] = xad(p, 2.41, 0.5, 0.5)
    cv["TC_GBT_X_logistic"] = x2(p, 2.41, 0.5, 0.5, float(M.pt_logistic(0.5, mu, sd)))
    cv["X_PT1_minus_ADPFR_abs_plus_1"] = 1.0 + abs(cv["TC_PT1_X"] - cv["TC_ADPFR_X_closed"])
    for lab, PT in (("GBT", ptT), ("G2PB", 0.0)):
        ph = M.phases(p, 2.41, 0.5, 0.5, PT)
        xb = M.two_phase_bvp(ph)
        cv[f"X_{lab}_X_solve_bvp"] = xb
        cv[f"X_{lab}_eig_minus_bvp_abs_plus_1"] = 1.0 + abs(xb - cv[f"TC_{lab}_X"])
    lam = M.two_phase_exact(M.phases(p, 2.41, 0.5, 0.5, 0.0))["lam"]
    cv["X_G2PB_max_abs_eigenvalue_times_H"] = np.max(np.abs(lam)) * c["H"]
    k_, th_ = R1["gamma_k"], R1["gamma_theta"]
    cv.update(U_Uc_eq31=R1["Uc_eq31"], U_Uc_eq31_corner_min=R1["Uc_corner_min"],
              U_Uc_eq31_corner_max=R1["Uc_corner_max"], U_margin_Fig2_minus_cornermax=R1["c4_margin"],
              U_PT_gamma_at_mean=R1["PT_at_mean"], U_gamma_mode=R1["gamma_mode"],
              U_gamma_pdf_at_mode=float(M.gamma_pdf(R1["gamma_mode"], mu, sd)))
    for kr in PR["KR"]:
        for U in PR["US"]:
            cv[f"A_ADPFR_m1_eps0.50_kr{kr}_U{U}"] = xad(p, kr, U, 0.50)
    for e in EPS_WIN:
        cv[f"A_count_m1_eps{e}_plus1"] = R2[f"a_count_m1_eps{e:.2f}"] + 1
        cv[f"A_min_excess_pts_m1_eps{e}"] = R2[f"a_min_excess_eps{e:.2f}"]
        cv[f"A_mean_excess_pts_m1_eps{e}"] = R2[f"a_mean_excess_eps{e:.2f}"]
    cv["A_count_m1_max_over_corners_and_eps_plus1"] = R2["_c1u_count"] + 1
    cv["A_min_excess_pts_over_corners_and_eps_rowwise"] = R2["_c1u_rowwise"]
    cv["A_C1_mean_excess_pts_min_over_corners_and_eps"] = R2["_c1u_min_mean"]
    for e in (0.4, 0.5, 0.6):
        cv[f"W_all12_m_lo_eps{e}"], cv[f"W_all12_m_hi_eps{e}"] = R2[f"w_lo_eps{e:.2f}"], R2[f"w_hi_eps{e:.2f}"]
    cv["W_union_hi_minus_1"] = 1.0 - R2["w_union_hi"]
    cv.update(F_m_star=F["m_star"], F_eps_star=F["eps_star"], F_rms_pts=F["rms_fit"], F_m1_eps_fit=F["eps_m1"],
              F_m1_rms_pts=F["rms_m1"], F_m_star_over_M_SC10=R4["m_star_over_sc10"], F_eps0_48_m_fit=F["m_eps048"],
              F_eps0_48_rms_pts=F["rms_eps048"])
    cv = {k.replace("eps0_48", "eps0.48"): v for k, v in cv.items()}
    ptf = lambda U: M.pt_gamma(U, mu, sd)
    for kr in PR["KR"]:
        for U in PR["US"]:
            cv[f"F_ADPFR_kr{kr}_U{U}"] = xad(p, kr, U, F["eps_star"], F["m_star"])
            cv[f"F_G2PB_kr{kr}_U{U}"] = x2(p, kr, U, F["eps_star"], 0.0, F["m_star"])
            cv[f"F_GBT_kr{kr}_U{U}"] = x2(p, kr, U, F["eps_star"], float(ptf(U)), F["m_star"])
    for col in ("ADPFR", "G2PB"):
        for lab in ("mstar", "m1", "eps048"):
            cv[f"F_{col}_{lab}_count_plus1"] = R4[f"{col}_{lab}_count"] + 1
            cv[f"F_{col}_{lab}_rms"] = R4[f"{col}_{lab}_rms"]
    for lab in ("mstar", "m1", "eps048"):
        for name in ("gamma485", "gamma49", "gammaUc31", "logistic485"):
            cv[f"G_{lab}_{name}_count_plus1"] = R4[f"GBT_{lab}_{name}_count"] + 1
            cv[f"G_{lab}_{name}_rms"] = R4[f"GBT_{lab}_{name}_rms"]
    cv.update(L_fPe_LS_printed_eps0_50=R3["f_ls_eps0.50"], L_fPe_LS_window_lo=R3["f_ls_lo"],
              L_fPe_LS_window_hi=R3["f_ls_hi"], L_margin_0_247_minus_hi=R3["c3_margin"],
              L_fPe_singlepoint_window_lo=R3["f_single_lo"], L_fPe_singlepoint_window_hi=R3["f_single_hi"])
    cv = {k.replace("eps0_50", "eps0.50").replace("0_247", "0.247"): v for k, v in cv.items()}
    for kr in PR["KR"]:
        for lab in ("mstar_gamma485", "mstar_logistic485", "m1_gamma485", "eps048_gamma485"):
            cv[f"B_band_exc_max_pts_kr{kr}_{lab}"] = R5[f"band_{kr}_{lab}"]
            cv[f"B_band_exc_argmax_U_kr{kr}_{lab}"] = R5[f"band_U_{kr}_{lab}"]
        cv[f"B_param_minus_pred_avg_max_pts_kr{kr}"] = R5[f"pmp_{kr}"]
        cv[f"B_param_minus_pred_avg_argmax_U_kr{kr}"] = R5[f"pmp_U_{kr}"]
    cv["B_PT_reading_spread_max_pts_Table1_rows"] = R5["pt_spread_table1"]
    Rq = r5_split(PR, C0, mr, er)
    cv["Q_qH_limit_1_minus_kappa"] = Rq["qH_limit"]
    for U in (0.1, 0.3, 1.15):
        cv[f"Q_qH_G2PB_U{U}"] = Rq[f"qH_G2PB_U{U:.2f}"]
        cv[f"Q_qH_GBT_gamma485_U{U}"] = Rq[f"qH_GBT_U{U:.2f}"]
    cv["Q_G2PB_qH_zero_U"] = Rq["qH_zero_U"]
    cv["Q_psiL_identity_PT0_minus_PT1_abs_plus_1"] = 1.0 + abs(
        M.phases(p, 2.41, 0.5, F["eps_star"], 0.0)["psiL"] - M.phases(p, 2.41, 0.5, F["eps_star"], 1.0)["psiL"])
    for lab, l2 in (("outofsample", "oos"), ("all12", "all")):
        for col in ("GBT", "G2PB", "ADPFR"):
            cv[f"D_MAE_pts_{col}_{lab}"] = R6[f"mae_{col}_{l2}"]
        cv[f"D_dMAE_GBT_minus_G2PB_corner_lo_{lab}"] = R6[f"dmae_lo_{l2}"]
        cv[f"D_dMAE_GBT_minus_G2PB_corner_hi_{lab}"] = R6[f"dmae_hi_{l2}"]
        cv[f"D_paired_mean_dAbsErr_GBT_minus_G2PB_{lab}_plus1"] = 1.0 + R6[f"paired_mean_{l2}"]
        cv[f"D_paired_SE_{lab}"] = R6[f"paired_se_{l2}"]
        cv[f"D_paired_t_{lab}_plus1"] = 1.0 + R6[f"paired_t_{l2}"]
    cv["D_dMAE_all12_leave1out_min_plus1"] = 1.0 + R6["loo_min"]
    cv["D_dMAE_all12_leave1out_max_plus1"] = 1.0 + R6["loo_max"]
    for col in ("GBT", "G2PB", "ADPFR"):
        cv[f"D_MAE_pts_recomputed_{col}_outofsample"] = R6[f"mae_recomputed_{col}_oos"]
    for rate in ("B", "D"):
        for col in ("ADPFR", "G2PB"):
            cv[f"R_rate{rate}_{col}_m1_count_plus1"] = RD[f"rate{rate}_{col}_count"] + 1
            cv[f"R_rate{rate}_{col}_m1_rms"] = RD[f"rate{rate}_{col}_rms"]
    cv.update(R_Da_mult_fit=RD["da_fit"], R_Da_mult_rms_pts=RD["da_rms"], R_Da_mult_count_plus1=RD["da_count"] + 1,
              R_Pe_mult_rms_pts=R4["ADPFR_mstar_rms"])
    cv["R_Dt0.10_ADPFR_m1_count_plus1"] = RD["dt010_count"] + 1
    RD = dict(RD, **_densities(PR, params(PR, C0), er))
    for lab in ("epsstar", "eps048"):
        cv[f"R_{lab}_rhoH_U0.008_logistic"] = RD[f"rhoH_{lab}"]
        cv[f"R_{lab}_rhoL_U0.008_logistic"] = RD[f"rhoL_{lab}"]
        cv[f"R_{lab}_rho_bed_U1.18"] = RD[f"rho_bed_{lab}"]
        cv[f"R_{lab}_qH_U0.10_logistic"] = RD[f"qH_log_{lab}_U0.10"]
        cv[f"R_{lab}_qH_U0.30_logistic"] = RD[f"qH_log_{lab}_U0.30"]
    # second order by solve_bvp (the check route's own method; the page's pymrm values are compared in V6)
    ms, es = F["m_star"], F["eps_star"]
    cv["N_ADPFR2_X_TC_mstar"] = M.adpfr_bvp2(p, 2.41, 0.5, es, ms)
    cv["N_GBT2_X_TC_mstar"] = M.two_phase_bvp(M.phases(p, 2.41, 0.5, es, ptT, ms), order=2)
    cv["N_G2PB2_X_TC_mstar"] = M.two_phase_bvp(M.phases(p, 2.41, 0.5, es, 0.0, ms), order=2)
    u2 = np.linspace(0.40, 0.95, 12)
    ex2 = [100.0 * (M.two_phase_bvp(M.phases(p, 2.41, U, es, float(ptf(U)), ms), order=2)
                    - max(M.two_phase_bvp(M.phases(p, 2.41, U, es, 0.0, ms), order=2),
                          M.adpfr_bvp2(p, 2.41, U, es, ms))) for U in u2]
    j = int(np.argmax(ex2))        # the check table's 12-point grid maximum (reported; the page refines it)
    cv["N_band_exc_order2_gridmax_pts_kr2.41"], cv["N_band_exc_order2_grid_argmax_U"] = ex2[j], u2[j]
    cv["K_C1_break_m0.58_count_plus1"] = R2["_k_c1_count"] + 1
    cv["K_C1_break_m0.58_mean_excess_pts_eps0.50"] = R2["_k_c1_mean"]
    n0, r0, _ = col_score(PR, C0, "GBT", ms, es, lambda U: 0.0)
    cv["K_C2_break_GBT_with_PT0_count_plus1"], cv["K_C2_break_GBT_with_PT0_rms"] = n0 + 1, r0
    cv["K_C4_break_Uc_dp75um"] = float(M.closures(dict(p, dp=7.5e-5), 0.5, 0.5)["Uc"])
    v, _ = _scan_max(lambda U: 100.0 * (x2(p, 2.41, U, es, float(ptf(U)), ms)
                                        - max(x2(p, 2.41, U, es, 0.0, ms), x2(p, 2.41, U, es, 1.0, ms))))
    cv["X_C5_band_exc_upper_edge_by_PT1_twophase_kr2.41"] = v
    vb, _ = _scan_max(lambda U: 100.0 * (float(ptf(U)) * xad(p, 2.41, U, er, mr) + (1.0 - float(ptf(U)))
                                         * x2(p, 2.41, U, er, 0.0, mr)
                                         - max(x2(p, 2.41, U, er, 0.0, mr), xad(p, 2.41, U, er, mr))))
    cv["K_C5_break_prediction_average_band_exc_kr2.41_plus1"] = 1.0 + vb
    cv["K_C3_break_Sc_sign_LS_window_hi"] = r3(PR, replace(C0, sc_flip_refit=True))["f_ls_hi"]
    cv["K_C6_break_rowshift_dMAE_corner_hi_outofsample"] = r6(PR, replace(C0, g2pb_shift=True), F)["dmae_hi_oos"]
    return {k: float(v) for k, v in cv.items()}

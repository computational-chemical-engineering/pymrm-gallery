"""Studies of page E2.2 (R1-R6 and the validations) as functions of one configuration, for the break table.

Every study takes the printed strings (``printed``) and a ``Cfg``; a defect enters through a ``Cfg`` field,
everywhere that field is used. ``FIELDS`` names the fields each study reads, so that the break table reruns
only the studies a row can change. ``check_rows`` evaluates the page's functions at the points of the
independent check table (data/check_values.csv).
"""

import itertools
import math
from dataclasses import dataclass, fields

import numpy as np
from pymrm.checks import observed_orders

import model as M

LADDER = (100, 200, 400, 800, 1600, 3200)      # cells of the pymrm continuum model (V1)
GRID_N, GRID_CORNER_N, GRID_CONT_N = 201, 41, 21   # Delta h_1 grids on Fig. 3's axis (CHOSEN)
S_LIST = (1, 2, 4, 8, 16, 32, 64, 128, 256)    # staging family (page construction)
UE_FIG = np.linspace(-1.0, 1.0, 9)             # u_e/u_mf of the R5 figure
SPREAD_MIN = 0.05                              # K4, K5 threshold on the Delta h_1 spread (CHOSEN)
TEST = ("lewis", 12.8)                         # test condition (CHOSEN)


@dataclass(frozen=True)
class Cfg:
    """One configuration; the defaults are the page's (printed values and CHOSEN choices)."""
    eps: float = M.EPS_MF          # eps_mf (CHOSEN)
    g: float = M.G                 # cm/s^2 (CHOSEN)
    c11_scale: float = 1.0         # multiplies eq 14's printed 11
    c_db_scale: float = 1.0        # multiplies eq 7's printed 1.4
    eq12_div: float = 2.0          # the 2 of eq 12
    t4_cal: tuple = ()             # ((row, D_B cal), ...) misreads of Table 4
    t4_obs_shift: float = 0.0      # added to every Table 4 D_B obs [cm]
    n0: float = None               # eq 7 n_0 (None: printed)
    d0_expo: float = 0.4           # eq 7 exponent of 6G/pi
    exchange_on: str = "bubble"    # "bubble_phase": F_on on bubble plus cloud
    stage_s: float = 1.0           # compartments per bubble diameter (1: Kato and Wen)
    plug: bool = False             # plug-flow compartments
    cloud_exp: float = 1.0 / 3.0   # Appendix cloud-diameter exponent
    ue_range: float = 1.0          # u_e range in units of u_mf (CHOSEN)
    exchange_scale: float = 1.0    # K' multiplier in the pymrm route only
    exchange_asym: float = 1.0     # K' multiplier in the pymrm emulsion rows only
    tvd: bool = False              # linear-upwind (second-order) bubble fluxes in the pymrm route
    freeze_first: bool = False     # first cell kept at its 100-cell width on every level (pymrm route)
    lp_half_scale: float = 1.0     # half unit of D_B cal in the LP route only
    fig5_umf: float = None         # Fig. 5's u_mf [cm/s] (None: Fig. 3's lower panel; not printed with Fig. 5)
    prof_dh1: float = None         # first compartment of the Figs 4 and 5 profiles [cm] (None: printed 1.0)
    dr_scale: float = 1.0          # multiplies the column diameter of the cap in the Fig. 4 cap rows (defect injection)
    f3_shift: float = 0.0          # added to every digitised Fig. 3 level in the nearer-reading count (defect injection)
    f3_shift3: float = 0.0         # added to every digitised Fig. 3 level at 3.0 cm in the change count (defect injection)
    d0_tied: bool = False          # fixed-size study: D_0 tied to the first compartment, as in reading A (defect injection)
    f7_shift: float = 0.0          # added to every digitised Fig. 7 point in the nearer-reading count (defect injection)
    t4_u_half: float = 0.5         # uncertainty of the Table 4 velocities [cm/s] in the slope-window overlap


C0 = Cfg()
_MODEL = ("eps", "g", "c11_scale", "c_db_scale", "eq12_div", "exchange_on", "stage_s", "plug")
FIELDS = {
    "r1_table4": ("t4_cal", "t4_obs_shift", "n0", "d0_expo", "g", "lp_half_scale", "t4_u_half"),
    "r2_identities": _MODEL,
    "r3_first_compartment": _MODEL + ("cloud_exp", "d0_tied"),
    "r4_staging": _MODEL,
    "r5_emulsion": _MODEL + ("ue_range", "exchange_scale", "exchange_asym", "tvd", "freeze_first"),
    "r6_profiles": _MODEL + ("fig5_umf", "prof_dh1", "f7_shift", "dr_scale"),
}


def changed(cfg, study):
    """True when ``cfg`` differs from the defaults in a field the study reads."""
    return any(getattr(cfg, f) != getattr(C0, f) for f in FIELDS[study])


# --- printed inputs ---------------------------------------------------------------------------------------------
def _half(s):
    """Half a unit of the last printed digit of a numeric string."""
    s = s.strip()
    return 0.5 * 10.0 ** (-(len(s.split(".")[1]) if "." in s else 0))


def printed(df):
    """Printed values from the CSV (strings, read_as column) as numbers and half units.

    Returns
    -------
    dict
        ``const`` (1.4, 0.711, 11, Delta h_1 used, Fig. 3 axis, Appendix per cent), ``cond`` (Lewis et al.
        and Kobayashi et al. inputs with half units), ``fig3`` (the nine (name, u/u_mf, half) labels),
        ``t4`` (Table 4 rows), ``t4c`` (Table 4 conditions).
    """
    def get(t, b, q, row=None):
        sel = df[(df.table == t) & (df.block == b) & (df.quantity == q)]
        if row is not None:
            sel = sel[sel.row.astype(int) == row]
        if len(sel) != 1:
            raise KeyError((t, b, q, row))
        return sel.read_as.iloc[0]
    const = dict(c_db=float(get("TEXT", "eqs 6-7", "DB_coefficient")),
                 c_ub=float(get("TEXT", "eqs 8-9 17", "ub_coefficient")),
                 c11=float(get("TEXT", "eq 14", "F0_coefficient")),
                 dh1=float(get("TEXT", "results", "dh1_used")),
                 dh1_min=float(get("FIG3", "axis", "dh1_min")), dh1_max=float(get("FIG3", "axis", "dh1_max")),
                 appendix_pct=float(get("TEXT", "appendix", "max_difference_bubble_vs_cloud_height")))
    cond, fig3 = {}, []
    for name, panel, f8 in (("lewis", "upper", "Lewis et al [26]"), ("koba", "lower", "Kobayashi et al [20]")):
        s = dict(dp=get("FIG8T", f8, "d_p"), rho=get("FIG8T", f8, "rho_p"), umf=get("FIG3", panel, "u_mf"),
                 Lmf=get("FIG3", panel, "L_mf"), k=get("FIG3", panel, "k"), DR=get("FIG3", panel, "D_R"))
        cond[name] = dict(val={k_: float(v) for k_, v in s.items()}, half={k_: _half(v) for k_, v in s.items()})
        rows = df[(df.table == "FIG3") & (df.block == panel) & (df.quantity == "u_over_umf")]
        fig3 += [(name, float(v), _half(v)) for v in rows.read_as]
    t4 = []
    for _, r in df[(df.table == "T4") & (df.block != "conditions")].groupby("row", sort=False):
        q = dict(zip(r.quantity, r.read_as))
        t4.append(dict(row=int(r.row.iloc[0]), u=float(q["u"]), r=float(q["u_over_umf"]), h=float(q["h"]),
                       obs=float(q["DB_obs"]), cal=float(q["DB_cal"]), cal_half=_half(q["DB_cal"]),
                       r_half=_half(q["u_over_umf"])))
    t4c = dict(umf=float(get("T4", "conditions", "u_mf")), rho=float(get("T4", "conditions", "rho_P")),
               n0=float(get("T4", "conditions", "n_0")))
    return dict(const=const, cond=cond, fig3=fig3, t4=t4, t4c=t4c)


def tag(name, r):
    """Name of a Fig. 3 condition, as in the check table (``lewis_47p0``)."""
    s = f"{r:.2f}".rstrip("0")
    return f"{name}_{s}0".replace(".", "p") if s.endswith(".") else f"{name}_{s}".replace(".", "p")


def state(PR, cfg, name, r, dh1=None, cap=None, c=None, eps=None, g=None, c11=None, first_only=False):
    """``model.bed_state`` at a Fig. 3 condition under ``cfg`` (keyword overrides for readings and limits)."""
    k = PR["const"]
    c = PR["cond"][name]["val"] if c is None else c
    return M.bed_state(c, r, dh1=k["dh1"] if dh1 is None else dh1, eps=cfg.eps if eps is None else eps,
                       g=cfg.g if g is None else g, c11=k["c11"] * cfg.c11_scale if c11 is None else c11,
                       cap=cap, eq12_div=cfg.eq12_div, c_db=k["c_db"] * cfg.c_db_scale, c_ub=k["c_ub"], first_only=first_only)


def casc(p, cfg, **kw):
    """``model.cascade`` with the configuration's staging, plug and exchange options."""
    kw.setdefault("s", cfg.stage_s)
    return M.cascade(p, plug=cfg.plug, exchange_on=cfg.exchange_on, cloud_exp=kw.pop("cloud_exp", cfg.cloud_exp),
                     **kw)


def grid(PR, n):
    k = PR["const"]
    return np.linspace(k["dh1_min"], k["dh1_max"], n)


def spread(PR, cfg, name, r, n=GRID_N, **kw):
    """Reading-A cascade (or another reading) over the Delta h_1 grid: spread = max - min, and the values."""
    cap = kw.pop("cap", None)
    st = {k_: kw.pop(k_) for k_ in ("eps", "g", "c") if k_ in kw}
    xs = casc(state(PR, cfg, name, r, dh1=grid(PR, n), cap=cap, first_only=kw.get("reading") == "E", **st),
              cfg, **kw)["x"]
    return float(xs.max() - xs.min()), xs


FIXED_D0 = (0.0, 1.0, 2.0, 3.0)   # initial bubble sizes held fixed in the reading-E cascade [cm] (CHOSEN)


def fixed_d0_spread(PR, cfg, name, r, d0, n=GRID_N):
    """Spread (largest minus smallest conversion) of reading E's cascade over the first compartment, with D_0 held at ``d0``.

    Above the first compartment the bubble is D_B = m h + D_0 with D_0 = ``d0`` [cm] whatever the first compartment
    is (``bed_state(dh1=d0/(1 - m/2))`` sets D_0, then ``p["dh1"]`` is the first compartment). With
    ``cfg.d0_tied`` D_0 follows the compartment, D_0 = Delta h_1 (1 - m/2), which is reading A.
    """
    dh = grid(PR, n)
    m = state(PR, cfg, name, r)["m"]
    p = state(PR, cfg, name, r, dh1=dh if cfg.d0_tied else np.full(n, d0 / (1.0 - m / 2.0)))
    p["dh1"] = dh
    xs = casc(p, cfg, reading="E")["x"]
    return float(xs.max() - xs.min())


# --- R1 Table 4 --------------------------------------------------------------------------------------------------
def t4_rows(PR, cfg):
    cal = dict(cfg.t4_cal)
    return [dict(t, cal=cal.get(t["row"], t["cal"]), obs=t["obs"] + cfg.t4_obs_shift) for t in PR["t4"]]


def r1_table4(PR, cfg=C0):
    """Table 4 against eq 7: A-windows (closed form and LP), gaps, intercepts, n_0 window, deviations."""
    T = t4_rows(PR, cfg)
    c = PR["t4c"]
    by = {}
    for t in T:
        by.setdefault(t["u"], []).append(t)
    us = sorted(by, reverse=True)                     # 36, 24, 18
    hu = T[0]["cal_half"]
    out = {}

    def pair(u, rh=0.0):
        (a, b) = by[u][:2]
        S_lo = (b["cal"] - a["cal"] - 2 * hu) / (b["h"] - a["h"])
        S_hi = (b["cal"] - a["cal"] + 2 * hu) / (b["h"] - a["h"])
        return S_lo / (a["r"] + rh), S_hi / (a["r"] - rh)

    def lp(us_, obj, ratio=None):
        groups = [((by[u][0]["r"] if ratio is None else ratio[u]), [(t["h"], t["cal"]) for t in by[u]]) for u in us_]
        return M.t4_lp(groups, obj, hu * cfg.lp_half_scale)

    def lp_window(us_, nan=False):
        w = lp(us_, ("A", 0, -1)), lp(us_, ("A", 0, 1))
        return tuple(math.nan if v is None else v for v in w) if nan else w

    w36, w24 = pair(36.0), pair(24.0)
    w18 = lp_window([18.0], nan=True)
    out.update(t4_A_lo_36=w36[0], t4_A_hi_36=w36[1], t4_A_lo_24=w24[0], t4_A_hi_24=w24[1],
               t4_A_lo_18_lp=w18[0], t4_A_hi_18_lp=w18[1],
               t4_A_lo_24_lp=lp_window([24.0])[0], t4_A_hi_36_lp=lp_window([36.0])[1])
    out["v5_lp_closed_gap"] = max(abs(out["t4_A_lo_24_lp"] - w24[0]), abs(out["t4_A_hi_36_lp"] - w36[1]))
    out["t4_gap_24_above_others"] = w24[0] - max(w36[1], w18[1])
    out["t4_gap_rel"] = out["t4_gap_24_above_others"] / w36[1]
    out["t4_all8_feasible_flag"] = 1 if lp_window(us)[0] is None else 2
    d = lp_window([36.0, 18.0], nan=True)                 # nan when a misread makes the six rows infeasible
    A_to_dp = 1.0 / (PR["const"]["c_db"] * c["rho"])
    out.update(t4_A_lo_drop24=d[0], t4_A_hi_drop24=d[1], t4_dp_lo_drop24_cm=d[0] * A_to_dp,
               t4_dp_hi_drop24_cm=d[1] * A_to_dp)
    rh = T[0]["r_half"]
    w36c, w24c = pair(36.0, rh), pair(24.0, rh)
    out["t4_gap_24_36_ratio_corners"] = w24c[0] - w36c[1]
    aw = {}
    for u in us:
        S = (lp([u], ("A", 0, -1), {u: 1.0}), lp([u], ("A", 0, 1), {u: 1.0}))   # slope window (A at r = 1)
        r_ = by[u][0]["r"]
        aw[u] = (S[0] / (r_ + rh), S[1] / (r_ - rh))
        out[f"t4_S_lo_{u:g}"], out[f"t4_S_hi_{u:g}"] = S
    out["t4_gap_all_ratio_corners"] = max(w[0] for w in aw.values()) - min(w[1] for w in aw.values())
    out["t4_gap_24_18_ratio_corners"] = aw[24.0][0] - aw[18.0][1]
    rhu = cfg.t4_u_half / c["umf"]                  # u itself uncertain by t4_u_half (0.5 cm/s)
    awu = {u: (out[f"t4_S_lo_{u:g}"] / (by[u][0]["r"] + rhu), out[f"t4_S_hi_{u:g}"] / (by[u][0]["r"] - rhu))
           for u in us}
    out["t4_gap_all_u_half_cm_s"] = max(w[0] for w in awu.values()) - min(w[1] for w in awu.values())
    n0 = c["n0"] if cfg.n0 is None else cfg.n0
    I = {}
    for u in us:
        I[u] = (lp([u], ("I", 0, -1)), lp([u], ("I", 0, 1)))
        D0 = M.eq7_D0(u, c["umf"], n0, cfg.g, cfg.d0_expo)
        out[f"t4_I_lo_{u:g}"], out[f"t4_I_hi_{u:g}"] = I[u]
        out[f"t4_D0_eq7_n0p1_{u:g}"] = D0
        out[f"t4_I_margin_{u:g}"] = I[u][0] - D0
        out[f"t4_D0_eq7_n0p1_g981_{u:g}"] = M.eq7_D0(u, c["umf"], n0, 981.0, cfg.d0_expo)
    out["t4_I_margin_min"] = min(out[f"t4_I_margin_{u:g}"] for u in us)
    # n_0 window the 36 and 18 cm/s intercepts need: D_0 = beta (u - u_mf)^expo with beta = (6/(pi n0))^expo/g^(expo/2)
    e = cfg.d0_expo
    b36 = (I[36.0][0] / (36.0 - c["umf"]) ** e, I[36.0][1] / (36.0 - c["umf"]) ** e)
    b18 = (I[18.0][0] / (18.0 - c["umf"]) ** e, I[18.0][1] / (18.0 - c["umf"]) ** e)
    blo, bhi = max(b36[0], b18[0]), min(b36[1], b18[1])
    n0_of = lambda b: 6.0 / math.pi * (b * cfg.g ** (e / 2.0)) ** (-1.0 / e)
    out["t4_n0_window_lo"], out["t4_n0_window_hi"] = n0_of(bhi), n0_of(blo)
    # n_0- and g-free: ratios of intercepts against the (u - u_mf)^expo law
    out["t4_I24_over_I18_eq7"] = ((24.0 - c["umf"]) / (18.0 - c["umf"])) ** e
    out["t4_I24_over_I18_hi"] = I[24.0][1] / I[18.0][0]
    out["t4_I36_over_I24_eq7"] = ((36.0 - c["umf"]) / (24.0 - c["umf"])) ** e
    out["t4_I36_over_I24_lo"] = I[36.0][0] / I[24.0][1]
    out["t4_ratio_margin_24_18"] = out["t4_I24_over_I18_eq7"] - out["t4_I24_over_I18_hi"]
    out["t4_ratio_margin_36_24"] = out["t4_I36_over_I24_lo"] - out["t4_I36_over_I24_eq7"]
    for i, t in enumerate(T):
        out[f"t4_dev_row{i + 1}"] = (t["cal"] - t["obs"]) / t["obs"]
    return out


# --- R2 identities at the test condition -------------------------------------------------------------------------
def r2_identities(PR, cfg=C0):
    """Compartments at the test condition; eq 15, h_n, interchange per compartment, solids, piston limit."""
    name, r = TEST
    p = state(PR, cfg, name, r)
    cs = casc(p, cfg, keep=True)
    tr = cs["rows"]
    m, D0, q = p["m"], p["D0"], p["q"]
    out = {k_: p[k_] for k_ in ()}
    out.update(tc_u=p["u"], tc_m=m, tc_D0=D0, tc_DBbar=p["Dbar"], tc_L=p["L"], tc_delta0=p["d0"],
               tc_Ltop=p["Ltop"], tc_q=q)
    gaps = []
    for j in range(3):
        closed = 2 * D0 * (2 + m) ** j / (2 - m) ** (j + 1)
        out[f"tc_dh{j + 1}_recursion"], out[f"tc_dh{j + 1}_eq15"] = tr[j]["dh"], closed
        gaps.append(abs(tr[j]["dh"] / closed - 1.0))
    nd = cs["n_dense"]
    out["tc_h_n_dense_recursion"] = sum(t["dh"] for t in tr[:nd])
    out["tc_h_n_dense_closed"] = D0 * (q ** nd - 1.0) / m
    gaps.append(abs(out["tc_h_n_dense_recursion"] / out["tc_h_n_dense_closed"] - 1.0))
    out["v_eq15_gap"] = max(gaps)
    out["tc_n_dense"] = nd
    out["tc_n_dense_continuous"] = math.log(m * p["Lmf"] / D0 + 1.0) / math.log(q)
    c11 = PR["const"]["c11"]
    ratios = [t["K_over_u"] * p["u"] / (c11 * t["delta"]) for t in tr[:-1]]
    out["tc_K_over_11delta_max"], out["tc_K_over_11delta_min"] = max(ratios), min(ratios)
    out["tc_K1_cm_s"] = tr[0]["K_over_u"] * p["u"]
    out.update(tc_n_total=cs["n"], tc_ntu_ex=cs["ntu"], tc_x_cascade=cs["x"])
    ubp = p["u"] - p["umf"] + p["c_ub"] * math.sqrt(p["g"] * p["Dbar"])
    out["tc_delta_from_eq8"] = (p["u"] - p["umf"]) / ubp
    out["tc_solids_integral"] = M.integral(p, lambda h: 1.0 - M.delta(p, h))
    out["v_solids_rel"] = abs(out["tc_solids_integral"] / p["Lmf"] - 1.0)
    pinf = state(PR, cfg, name, r, c11=math.inf)
    out["tc_ln_unconv_inf_exchange_quad"] = M.x_continuum(pinf)[1]
    out["tc_ln_unconv_piston_closed"] = -p["k"] * p["Lmf"] / p["u"]
    out["v_piston_rel"] = abs(out["tc_ln_unconv_inf_exchange_quad"] / out["tc_ln_unconv_piston_closed"] - 1.0)
    pk = state(PR, cfg, "koba", 5.9, c11=math.inf)
    out["tc_koba5p9_x_inf_exchange_quad"] = M.x_continuum(pk)[0]
    out["tc_koba5p9_x_piston_closed"] = -math.expm1(-pk["k"] * pk["Lmf"] / pk["u"])
    kl = p["k"] * p["Lmf"] / p["u"]
    out["tc_x_mixed_closed"] = kl / (1.0 + kl)
    out["tc_h_cloudcap"] = M.cloud_cap_height(p)
    xc, lnc = M.x_continuum(p)
    out.update(tc_x_continuum=xc, tc_ln_unconv_continuum=lnc)
    out["tc_ntu_ex_continuum"] = M.integral(p, lambda h: p["c11"] * M.delta(p, h) / M.bubble_size(p, h)) / p["u"]
    out["tc_ntu_ex_dense_closed"] = p["c11"] * p["d0"] / (m * p["u"]) * math.log(M.bubble_size(p, p["Lmf"]) / D0)
    from scipy.integrate import quad
    out["tc_ntu_ex_dense_quad"] = quad(lambda h: p["c11"] * p["d0"] / float(M.bubble_size(p, h)), 0.0, p["Lmf"],
                                       epsabs=0.0, epsrel=1e-13)[0] / p["u"]
    out["v_ntu_dense_gap"] = abs(out["tc_ntu_ex_dense_quad"] / out["tc_ntu_ex_dense_closed"] - 1.0)
    out["tc_m_over_lnq"] = m / math.log(q)
    p3 = state(PR, cfg, name, r, dh1=3.0)
    c3 = casc(p3, cfg)
    out.update(tc_x_cascade_dh3=c3["x"], tc_n_total_dh3=c3["n"], tc_ntu_ex_dh3=c3["ntu"],
               tc_x_continuum_dh3=M.x_continuum(p3)[0])
    # K3 over the nine conditions: K_n/(11 delta_n) for every untruncated compartment
    dev = 0.0
    for nm, rr, _ in PR["fig3"]:
        cc = casc(state(PR, cfg, nm, rr), cfg)
        dev = max(dev, abs(cc["k_ratio_max"] * 11.0 / c11 - 1.0), abs(cc["k_ratio_min"] * 11.0 / c11 - 1.0))
    out["k3_K_over_11delta_dev"] = dev
    out["_rows"] = tr
    return out


# --- R3 the first compartment ------------------------------------------------------------------------------------
def r3_first_compartment(PR, cfg=C0):
    """Spreads over Delta h_1 at the nine Fig. 3 conditions, readings A-F, g = 981, the 64 corners."""
    out, xsA, xsC, xsE = {}, {}, {}, {}
    sA, sQ, stg, corner, mins = {}, {}, {}, {}, {}
    diffF, relF = [], []
    for name, r, rhalf in PR["fig3"]:
        t = tag(name, r)
        sA[t], xs = spread(PR, cfg, name, r)
        xsA[t] = xs
        out[f"a_x_dh1_{t}"], out[f"a_x_dh3_{t}"], out[f"a_spread_{t}"] = xs[0], xs[-1], sA[t]
        c1 = casc(state(PR, cfg, name, r), cfg)
        out[f"a_n_dh1_{t}"] = c1["n"]
        out[f"a_ntu_dh1_{t}"] = c1["ntu"]
        out[f"a_ntu_dh3_{t}"] = casc(state(PR, cfg, name, r, dh1=PR["const"]["dh1_max"]), cfg)["ntu"]
        qs = [M.x_continuum(state(PR, cfg, name, r, dh1=d))[0] for d in grid(PR, GRID_CONT_N)]
        sQ[t] = max(qs) - min(qs)
        out[f"q_x_dh1_{t}"], out[f"q_x_dh3_{t}"], out[f"q_spread21_{t}"] = qs[0], qs[-1], sQ[t]
        stg[t] = qs[0] - xs[0]
        out[f"a_staging_effect_{t}"], out[f"a_staging_over_spread_{t}"] = stg[t], stg[t] / sA[t]
        # 64 rounding corners of the printed inputs (dp, rho, u_mf, L_mf, k, u/u_mf), 41-point grid
        cv, ch = PR["cond"][name]["val"], PR["cond"][name]["half"]
        best = math.inf
        for sg in itertools.product((-1, 1), repeat=6):
            cc = dict(cv)
            for key, s_ in zip(("dp", "rho", "umf", "Lmf", "k"), sg[:5]):
                cc[key] = cv[key] + s_ * ch[key]
            best = min(best, spread(PR, cfg, name, r + sg[5] * rhalf, n=GRID_CORNER_N, c=cc)[0])
        corner[t] = out[f"a_spread41_corner_min_{t}"] = best
        for key, kw in (("B", dict(reading="B")), ("C", dict(cap=cv["DR"])), ("D04", dict(eps=0.4)),
                        ("D06", dict(eps=0.6)), ("F", dict(reading="F")), ("E", dict(reading="E"))):
            s_, xr = spread(PR, cfg, name, r, **kw)
            out[f"r{key}_spread_{t}"] = s_
            mins[key] = min(mins.get(key, math.inf), s_)
            if key == "F":
                out[f"rF_x_dh1_{t}"] = xr[0]
                diffF.append(abs(xr[0] - xs[0]))
            if key == "E":
                xsE[t] = xr
                out[f"rE_x_dh1_{t}"], out[f"rE_x_dh3_{t}"] = xr[0], xr[-1]
                for end, d_ in (("1", "dh1_min"), ("3", "dh1_max")):
                    out[f"rE_n_dh{end}_{t}"] = casc(state(PR, cfg, name, r, dh1=PR["const"][d_], first_only=True),
                                                    cfg, reading="E")["n"]
            if key == "C":
                xsC[t] = xr
                out[f"rC_x_dh1_{t}"] = xr[0]
        for eps in (0.4, 0.5, 0.6):
            pe = state(PR, cfg, name, r, eps=eps)
            xa, xf = casc(pe, cfg)["x"], casc(pe, cfg, reading="F")["x"]
            if eps != 0.5:
                diffF.append(abs(xf - xa))
            relF.append(abs(xf - xa) / xa)
        pc = state(PR, cfg, name, r, cap=cv["DR"])
        out[f"rC_hwall_over_Lmf_{t}"] = (cv["DR"] - pc["D0"]) / pc["m"] / pc["Lmf"]
        out[f"g981_spread_{t}"] = spread(PR, cfg, name, r, g=981.0)[0]
    out["a_spread_min"] = min(sA.values())
    out["q_spread21_min"] = min(sQ.values())
    out["a_staging_over_spread_max"] = max(stg[t] / sA[t] for t in stg)
    out["a_staging_effect_min"], out["a_staging_effect_max"] = min(stg.values()), max(stg.values())
    out["a_spread41_corner_min"] = min(corner.values())
    for key, v in mins.items():
        out[f"r{key}_spread_min"] = v
    out["rF_abs_diff_max"], out["rF_rel_diff_max"] = max(diffF), max(relF)
    out["a_n_dh1_count_above_10"] = sum(1 for name, r, _ in PR["fig3"] if out[f"a_n_dh1_{tag(name, r)}"] > 10)
    out["_n_margins"] = [out[f"a_n_dh1_{tag(n_, r_)}"] - 10.5 for n_, r_, _ in PR["fig3"]]
    out["a_spread_min_g981"] = min(out[f"g981_spread_{tag(n_, r_)}"] for n_, r_, _ in PR["fig3"])
    out["_rC_values"] = [out[f"rC_spread_{tag(n_, r_)}"] for n_, r_, _ in PR["fig3"]]
    out["rC_n_below"] = sum(1 for v in out["_rC_values"] if v < SPREAD_MIN)
    out["_rE_values"] = [out[f"rE_spread_{tag(n_, r_)}"] for n_, r_, _ in PR["fig3"]]
    out["rE_spread_max"] = max(out["_rE_values"])
    out["rE_n_below_005"] = sum(1 for v in out["_rE_values"] if v < SPREAD_MIN)
    out["rE_margin"] = min(abs(v - SPREAD_MIN) for v in out["_rE_values"])
    out["rC_margin"] = min(abs(v - SPREAD_MIN) for v in out["_rC_values"])
    fixed = {d0: max(fixed_d0_spread(PR, cfg, n_, r_, d0) for n_, r_, _ in PR["fig3"]) for d0 in FIXED_D0}
    for d0, v in fixed.items():
        out[f"fixed_d0_{d0:g}_change_max"] = v
    out["fixed_d0_change_max"] = max(fixed.values())
    out["_xsA"], out["_xsC"], out["_xsE"], out["_sQ"] = xsA, xsC, xsE, sQ
    return out


CAP_CURVE = 35.3         # the Fig. 4 curve whose bubble outgrows the column in reading E
UMF_TOL = 0.05           # agreement of Fig. 7's implied u_mf with the assumed one (CHOSEN)
READ_ERR_F3 = 0.003      # reading error of Fig. 3's digitised levels (sidecar)
READ_ERR_F3_CHANGE = 0.008   # reading error of the change between two levels, with the scan tilt (sidecar)


def f3_nearer(cfg, levels, x_a, x_e):
    """Conditions at which reading A is nearer to Fig. 3's drawn level than reading E by more than the reading error.

    ``levels``, ``x_a`` and ``x_e`` are sequences over the nine conditions; ``cfg.f3_shift`` moves every level.
    Returns the count and the smallest distance of any gain |E - level| - |A - level| from the reading error.
    """
    lv = np.asarray(levels, dtype=float) + cfg.f3_shift
    gain = np.abs(np.asarray(x_e) - lv) - np.abs(np.asarray(x_a) - lv)
    return int(np.sum(gain > READ_ERR_F3)), float(np.min(np.abs(gain - READ_ERR_F3)))


def f3_change_nearer(cfg, lev1, lev3, x_a, x_e):
    """Conditions at which reading E's change over Delta h_1 = 1.0 to 3.0 cm is nearer to the drawn change than reading A's.

    ``lev1``, ``lev3`` are Fig. 3's digitised levels at 1.0 and 3.0 cm; ``x_a`` and ``x_e`` are pairs (x at 1.0 cm,
    x at 3.0 cm) of the two readings over the nine conditions; ``cfg.f3_shift3`` moves every level at 3.0 cm. The
    drawn change is uncertain by ``READ_ERR_F3_CHANGE``; a condition counts when E is nearer at both ends of that
    interval. Returns the count and the smallest of the nine gains |A - drawn| - |E - drawn| at the worse end.
    """
    drawn = np.asarray(lev3, dtype=float) + cfg.f3_shift3 - np.asarray(lev1, dtype=float)
    chg_a = np.asarray(x_a[1]) - np.asarray(x_a[0])
    chg_e = np.asarray(x_e[1]) - np.asarray(x_e[0])
    ends = (drawn - READ_ERR_F3_CHANGE, drawn + READ_ERR_F3_CHANGE)
    worst = np.minimum(*[np.abs(chg_a - d) - np.abs(chg_e - d) for d in ends])
    return int(np.sum(worst > 0.0)), float(np.min(np.abs(worst)))


# --- Figs 4 and 5: the drawn bubble-phase profiles ------------------------------------------------------------------
def profile(p, cfg, reading, middle=False):
    """Heights over L_mf and bubble-phase concentrations of one cascade, from the feed (0, 1) to the bed top.

    Each compartment's concentration is placed at its upper end, or at its middle when ``middle`` is set.
    """
    rows = casc(p, cfg, reading=reading, keep=True)["rows"]
    dh = np.array([t["dh"] for t in rows])
    h = np.cumsum(dh) - (dh / 2.0 if middle else 0.0)
    R = np.array([t["R"] for t in rows])
    c = np.cumprod(np.exp(-R) if cfg.plug else 1.0 / (1.0 + R))
    return np.concatenate([[0.0], h / p["Lmf"]]), np.concatenate([[1.0], c])


def r6_profiles(PR, cfg=C0, middle=False):
    """Rms distance of readings A and E from the bubble-phase curves of Figs 4 and 5 (``PR["fig45"]``)."""
    out, curves, rms = {}, {}, []
    for (fig, r), g in PR["fig45"].groupby(["figure", "u_over_umf"], sort=False):
        name = "lewis" if fig == "Fig 4" else "koba"
        c = dict(PR["cond"][name]["val"], Lmf=float(g.L_mf_cm.iloc[0]), k=float(g.k_per_s.iloc[0]))
        if fig == "Fig 5" and cfg.fig5_umf is not None:
            c["umf"] = cfg.fig5_umf
        t = f"{fig.replace(' ', '').lower()}_{r:.1f}".replace(".", "p")
        e = {}
        for rd in ("A", "E"):
            h, cb = profile(state(PR, cfg, name, r, c=c, dh1=cfg.prof_dh1, first_only=rd == "E"), cfg, rd, middle)
            e[rd] = float(np.sqrt(np.mean((np.interp(g.h_over_Lmf, h, cb) - g.Cb_over_C0) ** 2)))
            out[f"prof_rms_{rd}_{t}"] = e[rd]
            curves[(fig, r, rd)] = (h, cb)
        rms.append(e["A"] - e["E"])
        if fig == "Fig 4" and abs(r - CAP_CURVE) < 1e-9:
            for rd in ("A", "E"):
                h, cb = profile(state(PR, cfg, name, r, c=c, dh1=cfg.prof_dh1, first_only=rd == "E",
                                      cap=cfg.dr_scale * PR["cond"][name]["val"]["DR"]), cfg, rd, middle)
                out[f"prof_rms_cap{rd}_{t}"] = float(np.sqrt(np.mean((np.interp(g.h_over_Lmf, h, cb) - g.Cb_over_C0) ** 2)))
    out["prof_n_nearer_E"] = sum(1 for d in rms if d > 0.0)
    out["prof_margin"] = min(abs(d) for d in rms)
    f7 = PR["fig7"].dropna(subset=["x_level"])
    g5 = PR["fig45"][PR["fig45"].figure == "Fig 5"].iloc[0]
    c7 = dict(PR["cond"]["koba"]["val"], Lmf=float(g5.L_mf_cm), k=float(g5.k_per_s))
    if cfg.fig5_umf is not None:
        c7["umf"] = cfg.fig5_umf
    gains, xs7 = [], []
    for r, y in zip(f7.u_over_umf, f7.x_level + cfg.f7_shift):
        xa = casc(state(PR, cfg, "koba", r, c=c7, dh1=cfg.prof_dh1), cfg)["x"]
        xe = casc(state(PR, cfg, "koba", r, c=c7, dh1=cfg.prof_dh1, first_only=True), cfg, reading="E")["x"]
        gains.append(abs(xe - y) - abs(xa - y))
        xs7.append((xa, xe))
    umf_i = c7["Lmf"] * c7["k"] / (PR["fig7"].meas_kLmf_over_u * PR["fig7"].u_over_umf)    # u_mf implied by each circle
    dev = np.abs(umf_i / c7["umf"] - 1.0)
    out["fig7_umf_implied"] = [float(v) for v in umf_i]
    out["fig7_n_umf_agree"] = int(np.sum(dev < UMF_TOL))
    out["fig7_umf_margin"] = float(np.min(np.abs(dev - UMF_TOL)))
    out["fig7_x_A"], out["fig7_x_E"] = [float(v[0]) for v in xs7], [float(v[1]) for v in xs7]
    out["fig7_n_nearer_A"] = sum(1 for d in gains if d > 0.0)
    out["fig7_margin"] = min(abs(d) for d in gains)
    out["_n_fig5"] = sum(1 for d, k_ in zip(rms, list(curves)[::2]) if k_[0] == "Fig 5" and d > 0.0)
    out["_curves"] = curves
    return out


def eq13_ue(PR, name, r, alpha, cfg=C0):
    """Eq 13 (p. 1358): u_e/u_mf for the wake fraction ``alpha``, bed state of reading A, u_b at the mean bubble size."""
    p = state(PR, cfg, name, r)
    ub = M.rise_velocity(p["Dbar"], p["c_ub"], p["g"])
    return 1.0 - cfg.eps * alpha * p["d0"] * ub / (p["umf"] * (1.0 - p["d0"] - alpha * p["d0"]))


# --- R4 staging --------------------------------------------------------------------------------------------------
def r4_staging(PR, cfg=C0):
    """Staging family at the test condition: s (ln C_s - ln C_cont) -> J, orders, Richardson."""
    name, r = TEST
    p = state(PR, cfg, name, r)
    xc, lnc = M.x_continuum(p)
    out = {"s_J_leading": M.integral(p, lambda h: M.rate(p, h) ** 2 * M.bubble_size(p, h)) / (2.0 * p["u"] ** 2)}
    err = []
    for s in S_LIST:
        cs = casc(p, cfg, s=s * cfg.stage_s)
        err.append(cs["ln_c"] - lnc)
        out[f"s_x_s{s}"], out[f"s_s_times_dlnC_s{s}"] = cs["x"], s * err[-1]
    for i in range(1, len(S_LIST) - 1):
        out[f"s_order_s{S_LIST[i]}"] = math.log(abs(err[i] / err[i + 1])) / math.log(2.0)
    out["s_J_richardson"] = 2.0 * S_LIST[-1] * err[-1] - S_LIST[-2] * err[-2]
    out["s_J_rel_gap"] = out["s_J_richardson"] / out["s_J_leading"] - 1.0
    out["s_J_abs_rel_gap"] = abs(out["s_J_rel_gap"])
    out["s_order_min"] = min(out[f"s_order_s{s}"] for s in (32, 64, 128))
    out["s_order_max"] = max(out[f"s_order_s{s}"] for s in (32, 64, 128))
    out["_err"], out["_p"] = err, p
    return out


# --- R5 emulsion velocity ----------------------------------------------------------------------------------------
def pymrm_x(p, cfg, n, ue_rel):
    sol = M.ContinuumBed(p, n, ue_rel, cfg.exchange_scale, cfg.exchange_asym, cfg.tvd, cfg.freeze_first).solve()
    return sol.x, sol.companion()


def rich(p, cfg, ue_rel, ns=(1600, 3200)):
    """Richardson value of the first-order pymrm route from two nested levels, and the larger companion."""
    (x1, c1), (x2, c2) = pymrm_x(p, cfg, ns[0], ue_rel), pymrm_x(p, cfg, ns[1], ue_rel)
    return 2.0 * x2 - x1, max(c1, c2)


def r5_emulsion(PR, cfg=C0, figure=False):
    """u_e = +-u_mf: pymrm ladder (V1), Richardson against quadrature and solve_bvp (V2), balance (V3), K9."""
    out, comp = {}, []
    orders = []
    gap_q, gap_b = [], []
    for name, r in (TEST, ("koba", 4.4)):
        p = state(PR, cfg, name, r)
        t = tag(name, r)
        for ue, lab in ((0.0, "0"), (1.0, "plus"), (-1.0, "minus")):
            cache = {}

            def solve(n):
                cache[n] = pymrm_x(p, cfg, n, ue)
                return cache[n][0]
            st = observed_orders(solve, LADDER)
            comp += [c_ for _, c_ in cache.values()]
            o = st["orders"][-3:]
            orders.append(o)
            v = st["values"]
            r_last, r_prev = 2 * v[-1] - v[-2], 2 * v[-2] - v[-3]
            out[f"v1_orders_{t}_{lab}"] = o
            out[f"v2_rich_{t}_{lab}"] = r_last
            if ue == 0.0:
                ref = M.x_continuum(p)[0]
                gap_q.append(abs(r_last - ref) / max(3.0 * abs(r_last - r_prev), 1e-9))
                out[f"v2_quad_gap_{t}"] = r_last - ref
            else:
                ref = M.x_ue_bvp(p, ue)
                gap_b.append(abs(r_last - ref))
                out[f"v2_bvp_gap_{t}_{lab}"] = r_last - ref
    out["v1_order_min"] = min(min(o) for o in orders)
    out["v1_order_max"] = max(max(o) for o in orders)
    out["v1_n_quantities"] = len(orders)
    out["v2_quad_ratio_max"] = max(gap_q)
    out["v2_bvp_gap_max"] = max(gap_b)
    out["v3_companion_max"] = max(comp)
    # K9 at the nine conditions: Richardson pymrm values, the spread of the continuum from R3's definition
    rat = []
    for name, r, _ in PR["fig3"]:
        t = tag(name, r)
        p = state(PR, cfg, name, r)
        x0 = rich(p, cfg, 0.0)[0]
        dp_, dm_ = rich(p, cfg, cfg.ue_range)[0] - x0, rich(p, cfg, -cfg.ue_range)[0] - x0
        qs = [M.x_continuum(state(PR, cfg, name, r, dh1=d))[0] for d in grid(PR, GRID_CONT_N)]
        out[f"u_dx_plus_{t}"], out[f"u_dx_minus_{t}"] = dp_, dm_
        out[f"u_over_qspread_{t}"] = max(abs(dp_), abs(dm_)) / (max(qs) - min(qs))
        rat.append(out[f"u_over_qspread_{t}"])
        if figure:
            out[f"_fig_{t}"] = [rich(p, cfg, ue, (800, 1600))[0] for ue in UE_FIG]
    out["u_over_qspread_max"] = max(rat)
    p = state(PR, cfg, *TEST)
    out["u_slope_dx_dUe_rich"] = (rich(p, cfg, 0.05)[0] - rich(p, cfg, -0.05)[0]) / 0.1
    out["u_x_ue_plus_tc_rich"] = rich(p, cfg, cfg.ue_range)[0]
    out["u_x_ue_minus_tc_rich"] = rich(p, cfg, -cfg.ue_range)[0]
    if figure:
        out["_profiles"] = {ue: M.ContinuumBed(p, 1600, ue).solve() for ue in (-1.0, 0.0, 1.0)}
    return out


# --- check table -------------------------------------------------------------------------------------------------
def check_rows(PR):
    """The page's functions at the points of data/check_values.csv (names as there)."""
    cfg = C0
    out = {}
    R1, R2, R3, R4 = r1_table4(PR), r2_identities(PR), r3_first_compartment(PR), r4_staging(PR)
    for d_ in (R1, R2, R3, R4):
        out.update({k_: v for k_, v in d_.items() if not k_.startswith("_")})
    p = state(PR, cfg, *TEST)
    xc = R2["tc_x_continuum"]
    out["u_x_ue_plus_tc"] = M.x_ue_bvp(p, 1.0)
    out["u_x_ue_minus_tc"] = M.x_ue_bvp(p, -1.0)
    out["u_x_ue_minus_half_tc"] = M.x_ue_bvp(p, -0.5)
    sQ = R3["_sQ"]

    def ratio_ue(rng, exch=1.0):
        best = 0.0
        for name, r, _ in PR["fig3"]:
            t = tag(name, r)
            pp = state(PR, cfg, name, r)
            x0 = M.x_continuum(pp)[0]
            dp_, dm_ = M.x_ue_bvp(pp, rng) - x0, M.x_ue_bvp(pp, -rng) - x0
            if rng == 1.0:
                out[f"u_dx_plus_{t}"], out[f"u_dx_minus_{t}"] = dp_, dm_
                out[f"u_over_qspread_{t}"] = max(abs(dp_), abs(dm_)) / sQ[t]
            best = max(best, max(abs(dp_), abs(dm_)) / sQ[t])
        return best
    out["u_over_qspread_max"] = ratio_ue(1.0)
    out["u_x_ue_minus_tc_tol1e-11"] = M.x_ue_bvp(p, -1.0, tol=1e-11)
    out["u_slope_dx_dUe_tc"] = (M.x_ue_bvp(p, 0.05) - M.x_ue_bvp(p, -0.05)) / 0.1
    out["u_gap_ue_plus_1em3_vs_quad_tc"] = M.x_ue_bvp(p, 1e-3) - xc
    out["u_gap_ue_minus_1em3_vs_quad_tc"] = M.x_ue_bvp(p, -1e-3) - xc
    # break-row planning values
    out["k_t4_gap_cal24_11p6_19p1"] = r1_table4(PR, Cfg(t4_cal=((3, 11.6), (4, 19.1))))["t4_gap_24_above_others"]
    k2 = r1_table4(PR, Cfg(n0=0.035))
    out["k_t4_I_margin_36_n0_0p035"] = k2["t4_I_margin_36"]
    cb = casc(p, Cfg(exchange_on="bubble_phase"), keep=True)["rows"]
    rb = [t_["K_over_u"] * p["u"] / (PR["const"]["c11"] * t_["delta"]) for t_ in cb[:-1]]
    out["k_K_over_11delta_spread_Fon"] = max(rb) - min(rb)
    c10 = Cfg(c11_scale=10.0)
    out["k_spread_min_c11_110"] = min(spread(PR, c10, n_, r_)[0] for n_, r_, _ in PR["fig3"])
    k5 = math.inf
    for n_, r_, _ in PR["fig3"]:
        qs = [M.x_continuum(state(PR, c10, n_, r_, dh1=d))[0] for d in grid(PR, GRID_CONT_N)]
        k5 = min(k5, max(qs) - min(qs))
    out["k_q_spread21_min_c11_110"] = k5
    pb = state(PR, Cfg(eq12_div=1.0), *TEST)
    out["k_solids_integral_eq12_div1"] = M.integral(pb, lambda h: 1.0 - M.delta(pb, h))
    for key, kw in (("cloud_exp1", dict(cloud_exp=1.0)), ("no_replace", dict(cloud_replace=False))):
        out[f"k_rF_abs_diff_max_{key}"] = max(
            abs(casc(state(PR, cfg, n_, r_), cfg, reading="F", **kw)["x"] - casc(state(PR, cfg, n_, r_), cfg)["x"])
            for n_, r_, _ in PR["fig3"])
    out["k_rF_abs_diff_max_eps0p15"] = max(
        abs(casc(state(PR, cfg, n_, r_, eps=0.15), cfg, reading="F")["x"]
            - casc(state(PR, cfg, n_, r_, eps=0.15), cfg)["x"]) for n_, r_, _ in PR["fig3"])
    out["k_u_over_qspread_max_ue3"] = ratio_ue(3.0)
    out["k_u_gap_exch1p01_minus_tc"] = M.x_ue_bvp(p, -1.0, exchange_scale=1.01) - out["u_x_ue_minus_tc"]
    out["k_q_gap_exch1p01_tc"] = M.x_continuum(state(PR, Cfg(c11_scale=1.01), *TEST))[0] - xc
    eS = R4["_err"]
    pK = R4["_p"]
    errp = [casc(pK, Cfg(plug=True), s=s_)["ln_c"] - M.x_continuum(pK)[1] for s_ in (32, 64, 128)]
    out["k_plug_order_s64"] = math.log(abs(errp[1] / errp[2])) / math.log(2.0)
    out["k_plug_staging_effect_s1_tc"] = xc - casc(pK, Cfg(plug=True))["x"]
    out["k_staging_over_spread_max_s0p5"] = max(
        (M.x_continuum(state(PR, cfg, n_, r_))[0] - casc(state(PR, cfg, n_, r_), cfg, s=0.5)["x"])
        / R3[f"a_spread_{tag(n_, r_)}"] for n_, r_, _ in PR["fig3"])
    del eS
    return out

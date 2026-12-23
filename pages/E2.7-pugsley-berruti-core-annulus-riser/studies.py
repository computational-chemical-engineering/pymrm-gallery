"""Studies of the E2.7 page: each takes the printed inputs and one configuration, and returns a flat dict of the
numbers the page states. A break-table row is a configuration with one defect; it enters through a field, everywhere
that field is read (or, when the field name says so, in one route only)."""
import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad

import model as M
from pymrm.checks import observed_orders

READINGS = [(eq, b, u) for eq in ("1b", "1a") for b in ("literal", "consistent") for u in ("div", "mul", "none", "x")]
TOLS = (1e-2, 1e-3, 1e-4)
LADDER = (250, 500, 1000, 2000, 4000, 8000)
BETA = 4.0                       # CHOSEN grid clustering at the inlet (see model.AccelZone.fv_operators)
EPS_MF = np.linspace(0.40, 0.50, 11)   # CHOSEN window for the 1989 annulus voidage; B89 prints no number for eps_mf


@dataclass(frozen=True)
class Config:
    """The page's choices and the defect fields of the break table (defaults: no defect)."""
    eq: str = "1b"                    # slip correlation
    ugc: str = "div"                  # reading of eq 6 (as printed)
    Vt_shift: float = 0.0             # added to the printed V_t
    swap_basis: bool = False          # the two G_c bases exchanged everywhere
    cons_fed_literal: bool = False    # consistent acceleration zone given the literal V_pa, eps_a, V_pc
    x11_exp: float = 0.083            # exponent factor of eq 11
    b89_from_p96: bool = False        # 1989 annulus at P96's eps_a and V_pa instead of eps_mf and U_t
    vsd_at_vt: bool = False           # eq 30's K calibrated at V_t instead of the developed slip
    drag: str = "eq30"                # eq28: C_d = 18.5/Re_p^0.6 in place of eqs 29-30
    fv_rho_g: float = M.RHO_G         # gas density in the buoyancy, pymrm route only
    fv_src_sqrt: float = 0.0          # pymrm route only: source x (1 + c/sqrt(n))
    tele_eps_b: float = M.EPS_B       # base voidage of V(0) in the telescoping sum only
    quad_m: float = M.M_EXP           # exponent m in the quadrature route only
    area_power: float = 2.0           # core area percent as 100 x^p
    area_x: float = 0.0               # added to the printed r_c/R in the core-area check only
    fv_ladder_offset: int = 0         # pymrm route only: cells added to every ladder level, ratio 2 assumed
    s92_swap: bool = False            # Studsvik and UBC R_f exchanged
    beta: float = BETA                # grid clustering of the pymrm route


C0 = Config()


def half_unit(s):
    """Half a unit of the last digit of the printed string s."""
    s = str(s).strip()
    return 0.5 * 10.0 ** (-(len(s.split(".")[1]) if "." in s else 0))


def cell(PR, case, col):
    """Centre and half unit of one printed entry, read from its string."""
    s = str(PR.set_index("case").loc[case, col]).strip()
    return float(s), half_unit(s)


def win_vpa(PR):
    """The printed annulus particle velocity with its half unit, as the interval (lo, hi)."""
    c, h = cell(PR, "fig7", "V_pa_printed_m_s")
    return c - h, c + h


def printed(PR, case):
    """Centres and half units of a printed case, from the strings of the printed-cases table."""
    row = PR.set_index("case").loc[case]
    cols = dict(U="U_o_m_s", Gs="G_s_kg_m2s", rhos="rho_s_kg_m3", Dt="D_t_m", x="rc_over_R_printed")
    c, h = {}, {}
    for k, col in cols.items():
        s = str(row[col]).strip()
        c[k], h[k] = float(s), half_unit(s)
    return c, h


def fig7(PR, cfg):
    """The test condition (Fig. 7 caption and p. 65 text): centres and half units of the six cornered inputs."""
    c, h = printed(PR, "fig7")
    c["Vt"], h["Vt"] = cell(PR, "fig7", "V_t_m_s")          # "terminal velocity", p. 65
    c["Vt"] += cfg.Vt_shift
    return {k: c[k] for k in ("U", "Gs", "rhos", "Dt", "Vt", "x")}, {k: h[k] for k in ("U", "Gs", "rhos", "Dt", "Vt", "x")}


def basis_of(cfg, b):
    return {"literal": "consistent", "consistent": "literal"}[b] if cfg.swap_basis else b


def dev(P, cfg, b, eq=None, ugc=None):
    return M.developed(**P, eq=eq or cfg.eq, basis=basis_of(cfg, b), ugc=ugc or cfg.ugc)


# ------------------------------------------------------------------------------ R1: developed zone, C1, readings
def r1(PR, cfg=C0):
    P, H = fig7(PR, cfg)
    o = {}
    for b in ("literal", "consistent"):
        d = dev(P, cfg, b)
        for k in ("Vpa", "Vpc", "Ga", "Gc"):
            o[f"tc_{k}_{b}"] = d[k]
        o[f"tc_Vpa_1a_{b}"] = dev(P, cfg, b, eq="1a")["Vpa"]
    d = dev(P, cfg, "literal")
    for k in ("eps", "psi", "Ugc", "V0", "epsc", "epsa", "Gcr"):
        o[f"tc_{k}"] = d[k]
    o["tc_downflow_ratio"] = o["tc_Ga_literal"] / o["tc_Ga_consistent"]
    o["_dev"] = {b: dev(P, cfg, b) for b in ("literal", "consistent")}
    # corners: every reading over the 64 corners
    cs = list(M.corners(P, H))
    o["n_corners"] = len(cs)
    rng = {}
    for eq, b, u in READINGS:
        v = [M.developed(**c, eq=eq, basis=basis_of(cfg, b), ugc=u)["Vpa"] for c in cs]
        rng[(eq, b, u)] = (min(v), max(v))
    lo, hi = rng[(cfg.eq, "literal", cfg.ugc)]
    o["c1b_min"], o["c1b_max"] = lo, hi
    W = win_vpa(PR)
    o["c1b_margin_lo"], o["c1b_margin_hi"] = W[0] - lo, hi - W[1]
    o["c1a_max"] = max(r[1] for k, r in rng.items() if k[1] == "consistent")
    o["c1a_margin"] = W[0] - o["c1a_max"]
    for u in ("div", "mul", "none", "x"):
        o[f"rd_lit_1b_{u}_min"], o[f"rd_lit_1b_{u}_max"] = rng[("1b", "literal", u)]
        o[f"rd_lit_1a_{u}_min"], o[f"rd_lit_1a_{u}_max"] = rng[("1a", "literal", u)]
        o[f"rd_cons_1b_{u}_max"] = rng[("1b", "consistent", u)][1]
        v0 = [M.developed(**c, ugc=u)["V0"] for c in cs]
        o[f"rd_V0_{u}"] = M.developed(**P, ugc=u)["V0"]
        o[f"rd_V0_{u}_min"], o[f"rd_V0_{u}_max"] = min(v0), max(v0)
    o["_rng"] = rng
    # interior check: the extremes over a 3^6 grid of the cornered box lie at the corners (C1 readings)
    inner = []
    for b in ("literal", "consistent"):
        vals = [M.developed(**{k: P[k] + s * H[k] for k, s in zip(P, sg)}, basis=basis_of(cfg, b))["Vpa"]
                for sg in itertools.product((-1, 0, 1), repeat=6)]
        lo_, hi_ = rng[("1b", b, "div")]
        inner.append(max(lo_ - min(vals), max(vals) - hi_))
    o["c1_interior_excess"] = max(inner)
    # V_t sensitivity (not a corner)
    for vt in (0.3, 0.9):
        for b in ("literal", "consistent"):
            o[f"vt{vt}_{b}"] = dev({**P, "Vt": vt}, cfg, b)["Vpa"]
    # V5: the printed 91.4 % against 100 x^2 over the rounding interval of x = 0.956
    xa = P["x"] + cfg.area_x
    a_lo = 100 * (xa - H["x"]) ** cfg.area_power
    a_hi = 100 * (xa + H["x"]) ** cfg.area_power
    o["core_pct"] = 100 * xa ** cfg.area_power
    pc, ph = cell(PR, "fig7", "core_percent_printed")
    o["v5_margin_lo"], o["v5_margin_hi"] = (pc - ph) - a_lo, a_hi - (pc + ph)
    return o


# ------------------------------------------------------------------------------ V4: closed forms against quadrature
def v4(PR, cfg=C0):
    P, _ = fig7(PR, cfg)
    d = M.developed(**P)
    q = M.developed_quadrature(**P, m=cfg.quad_m)
    jq = M.j_quad(cfg.quad_m)
    gaps = {"Gcr": q["Gcr"] / d["Gcr"] - 1, "epsc": q["epsc"] / d["epsc"] - 1, "V0": q["V0"] / d["V0"] - 1,
            "J": jq / M.j_closed() - 1}
    return {"v4_max_rel": max(abs(v) for v in gaps.values()), "eq8_full_rel": abs(q["Gfull"] / P["Gs"] - 1),
            "_q": q, "_jq": jq}


# ------------------------------------------------------------------------------ R2: the 1989 model (C2)
def r2(PR, cfg=C0):
    P, H = fig7(PR, cfg)
    o = {}
    for rd in ("A", "B"):
        bs = [M.b89(P["Gs"], P["U"], P["rhos"], P["Vt"], dev(P, cfg, "literal")["eps"], e, rd) for e in (0.40, 0.50)]
        o[f"b89_{rd}_epsc"] = bs[0]["epsc"]
        o[f"b89_{rd}_x_lo"], o[f"b89_{rd}_x_hi"] = bs[1]["x"], bs[0]["x"]
        o[f"b89_{rd}_W_lo"], o[f"b89_{rd}_W_hi"] = bs[0]["W"], bs[1]["W"]
    res, n, xs = {}, 0, []
    for c in M.corners(P, H):
        for b in ("literal", "consistent"):
            d = M.developed(**c, eq=cfg.eq, basis=basis_of(cfg, b), ugc=cfg.ugc)
            for e in EPS_MF:
                for rd in ("A", "B"):
                    for frac in (1.0, 0.5):
                        if cfg.b89_from_p96:
                            bb = M.b89(c["Gs"], c["U"], c["rhos"], d["Vpa"], d["eps"], d["epsa"], rd, frac)
                        else:
                            bb = M.b89(c["Gs"], c["U"], c["rhos"], c["Vt"], d["eps"], e, rd, frac)
                        r_, ar = bb["W"] / d["Ga"], (1 - d["phi"]) / bb["ann"]
                        xs.append(bb["x"])
                        old = res.get(b, (np.inf, np.inf, 0.0))
                        res[b] = (min(old[0], r_), min(old[1], ar), max(old[2], abs(bb["epsc"] - d["epsc"])))
                        n += 1
    o["c2_n_cases"] = n
    o["c2_x_min"], o["c2_x_max"] = min(xs), max(xs)
    for b in ("literal", "consistent"):
        o[f"c2_WGa_min_{b}"], o[f"c2_area_min_{b}"], o[f"c2_depsc_max_{b}"] = res[b]
    o["c2_area_min"] = min(res[b][1] for b in res)
    o["c2_area_margin"] = o["c2_area_min"] - 3.0
    o["c2_WGa_margin_literal"] = o["c2_WGa_min_literal"] - 1.5
    o["c2_WGa_margin_consistent"] = o["c2_WGa_min_consistent"] - 10.0
    return o


# ------------------------------------------------------------------------------ R3: eq 11 against the printed r_c/R (C3)
CASES3 = ("fig5", "fig6", "fig7", "fig9")


def r3(PR, cfg=C0, dt_half=None):
    o, gaps = {}, []
    for case in CASES3:
        c, h = printed(PR, case)
        if dt_half and case in dt_half:
            h["Dt"] = dt_half[case]
        inp = {k: c[k] for k in ("U", "Gs", "rhos", "Dt")}
        hh = {k: h[k] for k in inp}
        o[f"x11_{case}"] = M.x11(**inp, expf=cfg.x11_exp)
        o[f"x11_{case}_cmax"] = max(M.x11(**cc, expf=cfg.x11_exp) for cc in M.corners(inp, hh))
        o[f"gap_{case}"] = (c["x"] - h["x"]) - o[f"x11_{case}_cmax"]
        o[f"xprinted_{case}"] = c["x"]
        gaps.append(o[f"gap_{case}"])
    o["c3_gap_min"] = min(gaps)
    o["c3_margin"] = o["c3_gap_min"] - 0.10
    return o


# ------------------------------------------------------------------------------ R4, R5: the acceleration zone
def zone(d, cfg, route="A", **kw):
    """AccelZone for a developed state under cfg; route 'B' (pymrm) takes the fv_* defect fields."""
    args = dict(drag=cfg.drag, vsd=d["Vt"] if cfg.vsd_at_vt else None)
    if route == "B":
        args["rho_buoy"] = cfg.fv_rho_g
    args.update(kw)
    return M.AccelZone(d, **args)


def acc_states(PR, cfg):
    P, _ = fig7(PR, cfg)
    ds = {b: dev(P, cfg, b) for b in ("literal", "consistent")}
    if cfg.cons_fed_literal:
        ds["consistent"] = {**ds["consistent"], **{k: ds["literal"][k] for k in ("Vpa", "epsa", "Vpc", "Ga", "Gc")}}
    return ds


def fv_ladder(Z, tol2, cfg):
    """The pymrm route on the ladder, grid-sequenced (each cell value repeated on its two halves)."""
    state = {}

    def solve(n_nominal):
        n = n_nominal + cfg.fv_ladder_offset           # the defect: cells solved differ from the ladder's n
        prev = state.get("prev")
        # each new cell takes the value of the coarser cell it starts in (a repeat when the ladder doubles)
        guess = None if prev is None else (prev["V"][(np.arange(n) * len(prev["V"])) // n], prev["L"])
        r = Z.fv_solve(n, tol2, guess=guess, beta=cfg.beta,
                       src_factor=1.0 + cfg.fv_src_sqrt / math.sqrt(n))
        state["prev"] = r
        state["restarts"] = state.get("restarts", 0) + r["restarts"]
        return r["L"]

    oo = observed_orders(solve, LADDER)
    return oo, state["prev"], state["restarts"]


def acc(PR, cfg=C0, extra=False):
    """R4, R5 and V1-V3 (and, with extra=True, the overshoot, slope, eps_b and identity studies of route A)."""
    o = {}
    ds = acc_states(PR, cfg)
    for b, d in ds.items():
        ZA, ZB = zone(d, cfg, "A"), zone(d, cfg, "B")
        o[f"V00_{b}"] = ZA.V00
        for tol in TOLS:
            oo, fin, nr = fv_ladder(ZB, tol, cfg)
            o["_restarts"] = o.get("_restarts", 0) + nr
            Ls = np.asarray(oo["values"])
            LR = 2 * Ls[-1] - Ls[-2]                                  # Richardson, p = 1, n 4000/8000
            LA = ZA.length(tol, guess=LR)
            o[f"LR_{b}_{tol:g}"], o[f"LA_{b}_{tol:g}"] = LR, LA
            o[f"Lfin_{b}_{tol:g}"] = Ls[-1]
            if tol == 1e-3:
                o[f"orders_{b}"] = np.asarray(oo["orders"])
                o[f"v1_min_{b}"], o[f"v1_max_{b}"] = float(np.min(oo["orders"])), float(np.max(oo["orders"]))
                o[f"v2_gap_{b}"] = abs(LR - LA)
                o[f"_Ls_{b}"] = Ls
                v0 = ZA.gcp(0.0) / (ZA.rhos * (1.0 - cfg.tele_eps_b))
                tele = abs(float(np.sum(fin["dx"] * fin["S"])) - (fin["V_out"] - v0))
                o[f"v3_{b}"] = tele / float(np.max(np.abs(fin["V"])))
                o[f"_fin_{b}"] = fin
        o[f"c4_ratio_{b}"] = o[f"LR_{b}_0.001"] / o[f"LR_{b}_0.01"]
        o[f"root_{b}"] = ZA.length(0.0, guess=o[f"LA_{b}_0.0001"] * 1.02)
        for tol in TOLS:                  # share of the exact-continuity length at which a tolerance stops the search [%]
            o[f"frac_{b}_{tol:g}"] = 100.0 * o[f"LA_{b}_{tol:g}"] / o[f"root_{b}"]
        if extra:
            o[f"over_{b}"], o[f"Lover_{b}"] = ZA.overshoot(o[f"root_{b}"])
            h = 1e-4
            o[f"slope_{b}"] = (ZA.shoot(o[f"root_{b}"] + h) - ZA.shoot(o[f"root_{b}"] - h)) / (2 * h)
            for eb in (0.80, 0.90):
                Ze = zone(d, cfg, "A", eps_b=eb)
                o[f"epsb{eb:.2f}_{b}"] = Ze.length(1e-3, guess=o[f"LA_{b}_0.001"])
                o[f"epsb{eb:.2f}_root_{b}"] = Ze.length(0.0, guess=o[f"root_{b}"])
            o[f"rhog0_{b}"] = zone(d, cfg, "A", rho_buoy=0.0).length(1e-3, guess=o[f"LA_{b}_0.001"])
            o[f"lg_{b}"] = abs(2 * zone(d, cfg, "A", g=2 * M.G).length(1e-3, guess=o[f"LA_{b}_0.001"] / 2)
                               / o[f"LA_{b}_0.001"] - 1)           # identity: L g' invariant under eqs 27, 29, 30
            if cfg == C0:                                           # the check table's form of the same identity
                o[f"_g10_{b}"] = 10 * zone(d, cfg, "A", g=10 * M.G).length(1e-3, guess=o[f"LA_{b}_0.001"] / 10)
            gaps = []
            for kw_ in ({"d_p": 300e-6}, {"mu_g": 4.1e-5}):       # each alone; a defect can leave one with no length
                try:
                    gaps.append(abs(zone(d, cfg, "A", **kw_).length(1e-3, guess=o[f"LA_{b}_0.001"])
                                    / o[f"LA_{b}_0.001"] - 1))
                except RuntimeError:
                    o["_v6_raised"] = o.get("_v6_raised", 0) + 1
            o[f"v6_{b}"] = max(gaps) if gaps else float("nan")
            o[f"_ZA_{b}"] = ZA
    o["c4_margin"] = min(o["c4_ratio_literal"], o["c4_ratio_consistent"]) - 1.25
    o["c5_diff"] = o["LR_consistent_0.001"] - o["LR_literal_0.001"]
    o["c5_margin"] = o["c5_diff"] - 0.10
    o["v1_min"] = min(o["v1_min_literal"], o["v1_min_consistent"])
    o["v1_max"] = max(o["v1_max_literal"], o["v1_max_consistent"])
    return o


def uniform_grid(PR, cfg=C0):
    """The same ladder on the uniform grid of the plan, for the record (V1 and V2 measured there too)."""
    o = {}
    for b, d in acc_states(PR, cfg).items():
        oo, _, nr = fv_ladder(zone(d, cfg, "B"), 1e-3, Config(**{**cfg.__dict__, "beta": 0.0}))
        o["_restarts"] = o.get("_restarts", 0) + nr
        Ls = np.asarray(oo["values"])
        o[f"uni_gap_{b}"] = abs(2 * Ls[-1] - Ls[-2] - zone(d, cfg, "A").length(1e-3, guess=Ls[-1]))
        o[f"uni_omin_{b}"], o[f"uni_omax_{b}"] = float(np.min(oo["orders"])), float(np.max(oo["orders"]))
    return o


# ------------------------------------------------------------------------------ R6: Senior and Brereton identities
def r6(SB, cfg=C0):
    rf = {u: float(SB.set_index("quantity").loc["R_f", u]) for u in ("Studsvik", "UBC")}
    if cfg.s92_swap:
        rf = {"Studsvik": rf["UBC"], "UBC": rf["Studsvik"]}
    o = {}
    for u, r in rf.items():
        o[f"s92_dilute_{u}"] = 1.0 / (1.0 - r)          # eqs 5, 6: v_c A_c alpha/(G_s A_t) at the exit
        o[f"s92_streamer_{u}"] = r / (1.0 - r)          # |v_a| A_a beta/(G_s A_t)
    return o


# ------------------------------------------------------------------------------ the check-table rows
def check_rows(PR, R):
    """Every row of data/check_values.csv from the page's functions; R holds the clean study results."""
    cfg = C0
    P, H = fig7(PR, cfg)
    cv = {}
    cl, cc = R["r1"]["_dev"]["literal"], R["r1"]["_dev"]["consistent"]
    for k in ("phi", "Fr", "Frt", "psi", "eps", "Vp", "a", "Ugc", "V0", "epsc", "eps_rc", "Gcr", "epsa"):
        cv[f"TC_{k}"] = cl[k]
    d1a = M.developed(**P, eq="1a")
    cv.update(TC_psi_1a=d1a["psi"], TC_eps_1a=d1a["eps"], TC_Gc_literal=cl["Gc"], TC_Ga_literal=cl["Ga"],
              TC_Ga_consistent=cc["Ga"], TC_Vpc_literal=cl["Vpc"], TC_Vpc_consistent=cc["Vpc"],
              TC_Vpa_literal=cl["Vpa"], TC_Vpa_consistent=cc["Vpa"], TC_Vpa_literal_1a=d1a["Vpa"],
              TC_Vpa_consistent_1a=M.developed(**P, eq="1a", basis="consistent")["Vpa"],
              TC_annulus_downflow_ratio_literal_over_profile=cl["Ga"] / cc["Ga"],
              TC_core_upflow_ratio_literal_over_profile=cl["Gc"] / cc["Gc"], TC_one_over_phi=1 / cl["phi"],
              TC_annulus_area_percent=100 * (1 - cl["phi"]), TC_core_area_percent=100 * cl["phi"],
              TC_Vpa_literal_over_Vt=cl["Vpa"] / P["Vt"])
    q = R["v4"]["_q"]
    cv.update(X_Gr_integral_full_section_equals_Gs=q["Gfull"], X_Gcr_quad=q["Gcr"],
              X_annulus_integral_downflow=P["Gs"] - q["Gcr"], X_epsc_quad_fixed_point=q["epsc"],
              X_V0_quad_fixed_point=q["V0"], X_J_constant=M.j_closed(), X_J_quad=R["v4"]["_jq"])
    rng = R["r1"]["_rng"]
    lo, hi = rng[("1b", "literal", "div")]
    cv.update(K_n_corners=R["r1"]["n_corners"], K_Vpa_literal_1b_div_min=lo, K_Vpa_literal_1b_div_max=hi,
              K_Vpa_printed_lo=win_vpa(PR)[0], K_Vpa_printed_hi=win_vpa(PR)[1],
              K_C1b_contains_margin_lo=win_vpa(PR)[0] - lo, K_C1b_contains_margin_hi=hi - win_vpa(PR)[1], K_Vpa_consistent_max_all_readings=R["r1"]["c1a_max"],
              K_C1a_margin=R["r1"]["c1a_margin"], K_Vpa_literal_1a_div_max=rng[("1a", "literal", "div")][1],
              K_Vpa_literal_1a_div_min=rng[("1a", "literal", "div")][0])
    for u in ("mul", "none", "x"):
        cv[f"K_Vpa_literal_1b_{u}_min"], cv[f"K_Vpa_literal_1b_{u}_max"] = rng[("1b", "literal", u)]
    for vt in (0.3, 0.9):
        cv[f"K_Vpa_literal_Vt{vt}"] = R["r1"][f"vt{vt}_literal"]
        cv[f"K_Vpa_consistent_Vt{vt}"] = R["r1"][f"vt{vt}_consistent"]
    for eq, b, u in READINGS:
        cv[f"R_Vpa_{eq}_{b}_{u}"] = M.developed(**P, eq=eq, basis=b, ugc=u)["Vpa"]
    for u in ("div", "mul", "none", "x"):
        v0 = M.developed(**P, ugc=u)["V0"]
        cv[f"R_V0_{u}"], cv[f"R_Vwall_{u}"] = v0, v0 * (1 - 1 / P["x"] ** 2)     # eq 5 at r = R
    w = r3(PR, cfg, dt_half={"fig9": 0.005})        # the check table took the Fig. 9 diameter as 0.40
    for case in CASES3:
        cv[f"W_x11_{case}"], cv[f"W_x11_{case}_corner_max"] = w[f"x11_{case}"], w[f"x11_{case}_cmax"]
        cv[f"W_gap_{case}"], cv[f"W_phi_g_{case}"] = w[f"gap_{case}"], w[f"x11_{case}"] ** 2
    cv["W_gap_min"], cv["W_n_corners_each"] = w["c3_gap_min"], 16
    for rd in ("A", "B"):
        for e in (0.4, 0.45, 0.5):
            b = M.b89(P["Gs"], P["U"], P["rhos"], P["Vt"], cl["eps"], e, rd)
            cv[f"B_{rd}_epsmf{e}_epsc"], cv[f"B_{rd}_epsmf{e}_rcR"], cv[f"B_{rd}_epsmf{e}_W"] = b["epsc"], b["x"], b["W"]
    bres = {}
    for c in M.corners(P, H):
        for b in ("literal", "consistent"):
            d = M.developed(**c, basis=b)
            for e in (0.40, 0.45, 0.50):
                for rd in ("A", "B"):
                    for frac in (1.0, 0.5):
                        bb = M.b89(c["Gs"], c["U"], c["rhos"], c["Vt"], d["eps"], e, rd, frac)
                        v = (bb["W"] / d["Ga"], abs(bb["epsc"] - d["epsc"]), (1 - d["phi"]) / bb["ann"])
                        old = bres.get((b, frac), (np.inf, 0.0, np.inf))
                        bres[(b, frac)] = (min(old[0], v[0]), max(old[1], v[1]), min(old[2], v[2]))
    for (b, frac), (r_, de, ar) in bres.items():
        cv[f"B_W_over_Ga_min_{b}_frac{frac}"], cv[f"B_depsc_max_{b}_frac{frac}"] = r_, de
        cv[f"B_area_ratio_min_{b}_frac{frac}"] = ar
    cv["B_C2_W_ratio_min_all"] = min(v[0] for v in bres.values())
    cv["B_C2_depsc_max_all"] = max(v[1] for v in bres.values())
    cv["B_C2_area_ratio_min_all"] = min(v[2] for v in bres.values())
    cv["B_n_cases"] = 64 * 3 * 2 * 2 * 2
    A = R["acc"]
    for b, d in (("literal", cl), ("consistent", cc)):
        ZA = A[f"_ZA_{b}"]
        cv[f"A_{b}_V00"], cv[f"A_{b}_Vsl_dev"], cv[f"A_{b}_Gcp0"] = ZA.V00, ZA.vsd, ZA.gcp(0.0)
        cv[f"A_{b}_L_root"], cv[f"A_{b}_overshoot_max"] = A[f"root_{b}"], A[f"over_{b}"]
        cv[f"A_{b}_L_at_overshoot_max"], cv[f"A_{b}_slope_at_root"] = A[f"Lover_{b}"], A[f"slope_{b}"]
        for tol in TOLS:
            cv[f"A_{b}_L_tol{tol:g}"] = A[f"LA_{b}_{tol:g}"]
        cv[f"A_{b}_L_ratio_tol1e-3_over_1e-2"] = A[f"LA_{b}_0.001"] / A[f"LA_{b}_0.01"]
        L = A[f"LA_{b}_0.001"]
        s = ZA.solve_ivp(L)

        def epsp(xi):
            V = s.sol(xi)[0]
            epa = ZA.eps_b + (d["epsa"] - ZA.eps_b) * xi
            return (1 - d["phi"]) * epa + d["phi"] * (1 - ZA.gcp(xi) / (d["rhos"] * V))      # eq 34

        hold = L * quad(lambda xi: 1 - epsp(xi), 0, 1, epsabs=0, epsrel=1e-11, limit=400)[0]
        cv[f"A_{b}_holdup_acc_zone_m"] = hold
        cv[f"A_{b}_dp_solids_Ht8.4_Pa"] = d["rhos"] * M.G * (hold + (8.4 - L) * (1 - d["eps"]))
        cv[f"A_{b}_rho_real_xi0.25"] = d["rhos"] * (1 - epsp(0.25))
        V = s.sol(0.25)[0]
        dV = s.sol(0.25 + 1e-6)[0] - s.sol(0.25 - 1e-6)[0]
        cv[f"A_{b}_dPdL_acc_xi0.25_Pa_per_m"] = d["rhos"] * ZA.gcp(0.25) / (d["rhos"] * V) * V * dV / 2e-6 / L
        cv[f"A_{b}_identity_10L_at_10g"] = A[f"_g10_{b}"]
        for eb in (0.80, 0.90):
            cv[f"A_{b}_epsb{eb:g}_L_root"] = A[f"epsb{eb:.2f}_root_{b}"]
            cv[f"A_{b}_epsb{eb:g}_L_tol0.001"] = A[f"epsb{eb:.2f}_{b}"]
        cv[f"A_{b}_rhog0_L_tol0.001"] = A[f"rhog0_{b}"]
    cv["A_L_tol1e-3_consistent_minus_literal"] = A["LA_consistent_0.001"] - A["LA_literal_0.001"]
    cv["A_L_root_consistent_minus_literal"] = A["root_consistent"] - A["root_literal"]
    for u in ("UBC", "Studsvik"):
        cv[f"S_{u}_exit_dilute_flow_dimless"] = R["r6"][f"s92_dilute_{u}"]
        cv[f"S_{u}_exit_streamer_flow_dimless"] = R["r6"][f"s92_streamer_{u}"]
    cv["S_UBC_height_exit_above_secondary_air"] = 7.315 - 0.914          # S92 Table 1
    cv["S_Studsvik_height_exit_above_secondary_air"] = 6.050 - 1.000
    Re_t = 4.0 * 0.305 * M.RHO_G / M.MU_G                                # Fig. 5 riser, CHOSEN air
    cv["M_eq12_as_printed_delta_over_R_fig5_z0"] = 0.55 * Re_t ** -0.22 * 6.6 / (0.305 / 2)
    cv["M_fig5_annulus_mm_from_rcR"] = 1000 * 0.1525 * (1 - 0.948)
    cv["M_fig5_annulus_mm_from_rc"] = 1000 * (0.1525 - 0.145)
    cv["M_fig5_phi_from_rcR"] = 0.948 ** 2
    cv["M_B89_eq7_readings_epsc_diff"] = (M.b89(P["Gs"], P["U"], P["rhos"], P["Vt"], cl["eps"], 0.45, "B")["epsc"]
                                          - M.b89(P["Gs"], P["U"], P["rhos"], P["Vt"], cl["eps"], 0.45, "A")["epsc"])
    cv["Z_C1_break_1a_literal_max"] = rng[("1a", "literal", "div")][1]
    cv["Z_C1_break_consistent_route_divides_by_phi"] = cl["Vpa"]
    cv["Z_C3_break_exponent_0.83_fig9"] = M.x11(5.0, 75.0, 2500.0, 0.40, expf=0.83)
    cv["Z_C3_break_exponent_0.83_fig6"] = M.x11(5.4, 43.3, 2650.0, 0.144, expf=0.83)
    for b, d in (("literal", cl), ("consistent", cc)):
        bb = M.b89(P["Gs"], P["U"], P["rhos"], d["Vpa"], d["eps"], d["epsa"], "A", 1.0)
        cv[f"Z_C2_break_{b}_W_over_Ga"], cv[f"Z_C2_break_{b}_area_ratio"] = bb["W"] / d["Ga"], (1 - d["phi"]) / bb["ann"]
        Zb = M.AccelZone(d, vsd=P["Vt"])
        Lr = Zb.length(0.0)
        cv[f"Z_C4_break_{b}_L_root"] = Lr
        cv[f"Z_C4_break_{b}_L_ratio_tol1e-3_over_1e-2"] = Zb.length(1e-3, guess=Lr) / Zb.length(1e-2, guess=Lr)
    return cv

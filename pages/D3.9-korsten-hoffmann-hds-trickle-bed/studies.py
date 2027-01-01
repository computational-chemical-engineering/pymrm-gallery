"""The page's studies R1-R6 and validations as functions of one configuration, for the break table.

Each study returns a flat dict ``{claim name: value}``; a break row reruns the studies it reaches with
one defect in ``Cfg`` and the page compares every claim the rerun returns. ``check_rows`` computes
the values of the independent check table at its test condition.
"""

import math
import time
from dataclasses import dataclass, replace

import numpy as np
from pymrm.checks import find_roots

import model as M

LADDER = (200, 400, 800, 1600)    # the base ladder (CHOSEN, beta_map = 4)
SHORT = (400, 800, 1600)          # every variant of R3-R5 (the base ladder's last three levels)
SHORT_BREAK = (200, 400, 800)     # the short ladder of the order break row
REMOVALS = ("gl2", "gl4", "ls1", "ls2", "ls4")
L_FIG4 = 68.2                     # cm, where Fig. 4a's curves end on its axis (a hand read by eye; 66.5 is the printed section)
PHI = (665.0, 1135.0, 2309.0)     # Nl/kg, the legends of Figs 6 and 8 (Fig. 6: 2309, Fig. 8: 2305)


@dataclass(frozen=True)
class Cfg:
    """One configuration of the studies; every field away from its default is a defect."""
    # R1 audit
    ls_re_exponent: float = 0.5
    ls_sc_exponent: float = 1.0 / 3.0
    alpha1: float = M.ALPHA1
    pressure_term: bool = True
    vN_ref_C: float = 0.0
    M1: float | None = None
    d_p: float = M.D_P
    r_gas_text: float = M.R_GAS
    cat_g: float = M.CAT_G
    misread: tuple = ()                 # ((key, printed string), ...) replacing printed strings
    # model (every route)
    K4_scale: float = 1.0
    kapp_scale: float = 1.0
    kLa4_scale: float = 1.0
    kLa2_scale: float = 1.0
    kSa2_scale: float = 1.0
    lambda4_unit: str = "C"             # unit of T in eq 29 (a defect when "K": the reading the page does not choose)
    K4_zero: bool = False               # R4 elasticities with K4 = 0
    nu4_compensate: bool = True         # K7: K4 nu4 held when nu4 = 13.10
    # one route or one study only
    kLa4_scale_fv: float = 1.0          # the pymrm route of the base run only
    rbz_scale_fv: float = 1.0           # the pymrm route of the limits only
    kLa4_scale_r5_printed: float = 1.0  # R5, the printed-coefficient route only
    K4_r5_zero_route: float = 0.0       # R5, the value of K4 in its "K4 = 0" route
    H4_scale_eq: float = 1.0            # V5, the equilibrium-limit variant only
    H4_scale_fv_var: float = 1.0        # the pymrm route of the R3 and R5 variants only (H4 in the finite volumes)
    variant_radau: bool = False         # the Radau value and the V2 gap of the R3 and R5 variants (0.8 s each)
    quadrature: str = "implicit"
    beta_step: float = 0.0              # grid stretching changed per level (grids not nested)
    ladder: tuple = LADDER


def printed(pr, cfg):
    """The printed strings with the configuration's misreadings."""
    p = dict(pr)
    p.update(dict(cfg.misread))
    return p


def params(pr, cfg, **over):
    """Model parameters of the standard run under ``cfg`` (route-independent defects only)."""
    q = M.model_params(printed(pr, cfg), lambda4_unit=cfg.lambda4_unit)
    q.update(K4=q["K4"] * cfg.K4_scale, kapp=q["kapp"] * cfg.kapp_scale, kLa4=q["kLa4"] * cfg.kLa4_scale, kLa2=q["kLa2"] * cfg.kLa2_scale,
             kSa2=q["kSa2"] * cfg.kSa2_scale)
    q.update(over)
    return q


def richardson(vals):
    """First-order Richardson from the last two levels, and its change from the extrapolant of the pair before."""
    v = np.asarray(vals, dtype=float)
    r1 = v[-1] + (v[-1] - v[-2])
    r0 = v[-2] + (v[-2] - v[-3]) if len(v) >= 3 else np.nan
    return r1, abs(r1 - r0)


def orders(vals):
    """Observed orders log2(|d_k/d_k+1|) from successive differences (refinement ratio 2)."""
    d = np.diff(np.asarray(vals, dtype=float))
    return np.log2(np.abs(d[:-1] / d[1:]))


def ladder(q, ns=SHORT, quadrature="implicit", extrema=False, beta_step=0.0):
    """Finite-volume solves on the nested ladder ``ns``; returns the summaries and the solved models.

    ``beta_step`` adds to the grid stretching at every level (a defect: the grids are then not nested).
    """
    out, fvs, prev = [], [], None
    for k, n in enumerate(ns):
        fv = M.s_fv(q, n, quadrature=quadrature, guess_from=prev, beta_map=4.0 + beta_step * k)
        out.append(fv.summary(extrema=extrema))
        fvs.append(fv)
        prev = fv
    return out, fvs


def s_rich(q, ns=SHORT, quadrature="implicit"):
    """Richardson-extrapolated outlet sulfur (ppm) on the ladder ``ns``."""
    return richardson([s["S_out"] for s in ladder(q, ns, quadrature)[0]])[0]


def s_rich_change(q, ns=SHORT, h4_scale=1.0):
    """Richardson outlet sulfur on ``ns`` and its change from the extrapolant of the pair before.

    ``h4_scale`` multiplies H4 in the finite-volume route only (a defect for the two-route gap).
    """
    v = [s["S_out"] for s in ladder(dict(q, H4=q["H4"] * h4_scale), ns)[0]]
    return richardson(v)


def s_radau(q):
    """Outlet sulfur (ppm) by the Radau route."""
    return M.s_ppm(q, M.ivp(q, method="Radau")[0][-1][2])


def gap_over_tol(r, ch, ref):
    """V2 rule: the two-route gap over max(3 x Richardson change, 1e-7 relative)."""
    return abs(r - ref) / max(3 * ch, 1e-7 * abs(ref))


def kread_params(pr, cfg, q):
    """``q`` with H4 of eq 29 read with T in K (the reading the page does not choose)."""
    return dict(q, H4=M.henry(M.lambda_h2s(unit="K"), M.rho_standing_katz(float(printed(pr, cfg)["d156"]))))


def profile_orders(fvs, c10):
    """Orders of the whole-axis c1L profile difference (coarse cell against the mean of its two fine cells)."""
    diffs = []
    for a, b in zip(fvs[:-1], fvs[1:]):
        ca, cb = a.cells()[:, 2], b.cells()[:, 2]
        diffs.append(np.max(np.abs(ca - 0.5 * (cb[0::2] + cb[1::2]))) / c10)
    d = np.asarray(diffs)
    return np.log2(d[:-1] / d[1:])


# ---------------------------------------------------------------- R1 and R6: printed numbers
def r1_audit(pr, cfg=Cfg()):
    """Claims of the Table 2 audit (K1-K6, M8) and the printed text numbers (R6)."""
    p = printed(pr, cfg)
    a = M.audit(p, ls_re_exponent=cfg.ls_re_exponent, ls_sc_exponent=cfg.ls_sc_exponent, alpha1=cfg.alpha1,
                pressure_term=cfg.pressure_term, vN_ref_C=cfg.vN_ref_C, M1=cfg.M1, d_p=cfg.d_p,
                r_gas=cfg.r_gas_text, cat_g=cfg.cat_g)
    P = {k: float(v) for k, v in p.items()}
    m = {}
    m["k1_GLi_gap"] = a["A_GLi_common_gap_negative_means_overlap"]
    m["k1_GLi_lo"], m["k1_GLi_hi"] = a["A_GLi_common_lo"], a["A_GLi_common_hi"]
    m["k2_sp_count"] = a["A_sp_count_overlap"]
    m["k2_sp_margin_min"] = min(a["_sp_margins"])
    m["k3_mu_gap"] = a["A_mu_common_noD1_gap_negative_means_overlap"]
    m["k3_mu_lo"], m["k3_mu_hi"] = a["A_mu_common_noD1_lo_mPas"], a["A_mu_common_noD1_hi_mPas"]
    m["k3_mu_glaso"] = a["A_mu_glaso_lowpressure_mPas"]
    m["k3_lo_over_glaso"], m["k3_hi_over_glaso"] = a["A_mu_common_noD1_lo_over_glaso"], a["A_mu_common_noD1_hi_over_glaso"]
    m["m8_mu_D1"] = a["A_mu_D1_tyn_calus_mPas"]
    m["m8_D1_hi_below_lo"] = -a["A_mu_D1_hi_minus_common_noD1_lo"]
    m["k3_aS_pilot"], m["k3_eps"] = a["A_aS_pilot_per_cm"], a["A_eps_implied_eq37_pilot"]
    m["k4_rhoL"] = a["A_rhoL_eq24_26_gcc"]
    m["k4_rho_overlap"] = min(a["A_rhoL_eq_hi"], a["A_rhoL_GLuL_hi"]) - max(a["A_rhoL_eq_lo"], a["A_rhoL_GLuL_lo"])
    m["k5_c2star"], m["k5_c2L_eq38"] = a["A_c2star_10MPa_mol_per_cm3"], a["A_c2L_from_eq38_lhs_mol_per_cm3"]
    m["k5_inside_margin"] = min(a["A_c2star_lo"] - a["A_c2L_eq38_lo"], a["A_c2L_eq38_hi"] - a["A_c2star_hi"])
    m["k6_nu4_balance"] = a["A_nu4_sulfur_balance"]
    m["k6_nu4_over_balance"] = a["A_nu4_fitted_over_balance"]
    m["r3_eq38_pilot"], m["r3_eq38_industrial"] = a["A_eq38_lhs_over_k2S_pilot"], a["A_eq38_lhs_over_k2S_industrial"]
    m["r6_Lb_over_dp"] = a["A_Lb_over_dp"]
    m["r6_GL_ratio"] = a["A_GL_ratio_industrial_over_pilot"]
    for k in ("0p85", "0p90", "4p58"):
        m[f"r6_fw_{k}"] = a[f"A_fw_eq41_WHSV_{k}"]
    m["r6_fw_industrial"] = a["A_fw_eq41_industrial_GL4"]
    m["r6_K4_drop_rel370_pct"], m["r6_K4_drop_rel390_pct"] = a["A_K4_drop_pct_rel_370"], a["A_K4_drop_pct_rel_390"]
    m["r6_k_ratio"] = a["A_k_390_over_370_eq43"]
    m["r6_k_eq43_370"] = a["A_k_eq43_at_370C"]
    m["r6_rbz_GL"] = P["GL_p"] / (M.WHSV * M.L_BED)
    m["r6_rbz_160g"] = a["rbz_160g"]
    m["r6_area_cm2"] = a["A_area_implied_by_GL_WHSV_160g_cm2"]
    q = M.model_params(p)
    r0 = M.surface(q, q["c10"], q["p20"] / q["H2"], 0.0)[0]
    m["r6_rate_over_inlet"] = P["rate"] / (-q["nu2"] * r0)
    m["_audit"] = a
    return m


# ---------------------------------------------------------------- R2: the standard run, V1-V3
def r2_base(pr, cfg=Cfg()):
    """The standard run: the pymrm ladder (orders, Richardson, invariants) and the Radau route."""
    q = params(pr, cfg)
    qf = dict(q, kLa4=q["kLa4"] * cfg.kLa4_scale_fv)
    t0 = time.time()
    sums, fvs = ladder(qf, cfg.ladder, cfg.quadrature, extrema=True, beta_step=cfg.beta_step)
    t_lad = time.time() - t0
    (ym, yo), ev = M.ivp(q, zs=[q["L"] / 2, q["L"]], method="Radau", events=True)
    if len(ev) > 1:
        raise RuntimeError(f"{len(ev)} maxima of c4L on the Radau route")
    m = {"_t_ladder": t_lad, "_sums": sums, "_fvs": fvs, "_ivp": (ym, yo, ev)}
    keys = ("S_out", "c4max_z", "c4max", "p4_out")
    for k in keys:
        v = [s[k] for s in sums]
        o = orders(v)
        m[f"v1_order_{k}_min"], m[f"v1_order_{k}_max"] = o.min(), o.max()
        m[f"_rich_{k}"], m[f"_rich_change_{k}"] = richardson(v)
        m[f"_levels_{k}"] = v
    po = profile_orders(fvs, q["c10"])
    m["v1_order_profile_min"], m["v1_order_profile_max"] = po.min(), po.max()
    ref = {"S_out": M.s_ppm(q, yo[2])}
    if ev:                       # no interior maximum (a monotone c4L) leaves the two gaps unrecorded
        ref.update(c4max_z=ev[0][0], c4max=ev[0][1][4])
    for k, r in ref.items():
        tol = max(3 * m[f"_rich_change_{k}"], 1e-7 * abs(r))
        m[f"_gap_{k}"], m[f"_tol_{k}"] = m[f"_rich_{k}"] - r, tol
        m[f"v2_{k}_gap_over_tol"] = abs(m[f"_rich_{k}"] - r) / tol
    inv = [fv.invariants() for fv in fvs]
    m["v3_inv_H2S_max"] = max(np.abs(i[0]).max() for i in inv)
    m["v3_inv_H2_max"] = max(np.abs(i[1]).max() for i in inv)
    # the quoted values (Richardson on the base ladder)
    m["r2_S_out"] = m["_rich_S_out"]
    m["r2_p4_out"] = m["_rich_p4_out"]
    m["r2_c4max"], m["r2_c4max_z"] = m["_rich_c4max"], m["_rich_c4max_z"]
    for k in ("c4max_over_eq", "sat4_mid", "sat4_out", "sat2_mid"):
        m[f"r2_{k}"] = richardson([s[k] for s in sums])[0]
    m["r2_S_radau"] = ref["S_out"]
    m["r2_c4L_out_mol_m3"] = 1e6 * yo[4]            # mol/m3
    if ev:                       # c4L is flat at its top: its value 5 cm from the inlet against the maximum
        m["r2_c4L5_over_max"] = M.ivp(q, zs=[5.0], method="Radau")[0][0][4] / ev[0][1][4]
    r0, c1s, c2s, c4s = M.surface(q, q["c10"], q["p20"] / q["H2"], 0.0)
    m["r2_inlet_c1S_over_c1L"] = c1s / q["c10"]
    m["r2_inlet_inhibition"] = (1 + q["K4"] * c4s) ** 2
    return m


# ---------------------------------------------------------------- R3: which resistance matters
def r3_resistances(pr, cfg=Cfg(), base=None):
    """Outlet sulfur with each film resistance removed as an exact limit, all five, and K4 = 0.

    ``base`` is the Richardson outlet sulfur of the standard run on the short ladder (computed here
    when not given). Also the lambda4 reading with T in K (second route, LSODA: no grid).
    """
    q = params(pr, cfg)
    s0 = s_rich(q) if base is None else base
    m = {"_S_short": s0}
    logs, gaps = {}, []
    for t in REMOVALS:
        qt = dict(q, inf=(t,))
        s, ch = s_rich_change(qt, h4_scale=cfg.H4_scale_fv_var)
        if cfg.variant_radau:
            sr = s_radau(qt)
            gaps.append(gap_over_tol(s, ch, sr))
            if t == "gl4":
                m["r3_S_gl4_radau"] = sr
        m[f"r3_S_{t}"] = s
        m[f"r3_ratio_{t}"] = s / s0
        logs[t] = math.log(s / s0)
    qa = dict(q, inf=REMOVALS)
    s_all, ch_all = s_rich_change(qa, h4_scale=cfg.H4_scale_fv_var)
    if cfg.variant_radau:
        gaps.append(gap_over_tol(s_all, ch_all, s_radau(qa)))
        m["v2_r3_variants_gap_over_tol"] = max(gaps)
    m["r3_S_all"] = s_all
    m["r3_S_K4zero"] = s_rich(dict(q, K4=0.0))
    nxt = max(abs(v) for k, v in logs.items() if k != "gl4")
    m["k9_ratio_gl4"] = m["r3_ratio_gl4"]
    m["k9_log_gl4_over_next"] = abs(logs["gl4"]) / nxt
    m["k9_share_of_five"] = logs["gl4"] / math.log(s_all / s0)
    m["k9_share_of_inhibition"] = logs["gl4"] / math.log(m["r3_S_K4zero"] / s0)
    m["k10_log_gl2"], m["k10_log_ls2"] = abs(logs["gl2"]), abs(logs["ls2"])
    # lambda4 with T in K (the reading the page does not choose), by the second route
    qk = kread_params(pr, cfg, q)
    sk = M.s_ivp(qk)
    (yk,), evk = M.ivp(qk, method="LSODA", events=True)
    m["kread_S_out"] = sk
    if len(evk) != 1:
        raise RuntimeError(f"{len(evk)} maxima of c4L under the K reading")
    m["kread_sat_max"] = evk[0][1][4] / (evk[0][1][1] / qk["H4"])
    m["kread_sat_max_z"] = evk[0][0]
    m["kread_sat_out"] = yk[4] / (yk[1] / qk["H4"])
    m["kread_c4L_out_mol_m3"] = 1e6 * yk[4]       # mol/m3
    lk = {t: math.log(M.s_ivp(dict(qk, inf=(t,))) / sk) for t in REMOVALS}
    m["kread_gl4_factor"] = math.exp(-lk["gl4"])
    m["kread_log_gl4_over_next"] = abs(lk["gl4"]) / max(abs(v) for k, v in lk.items() if k != "gl4")
    m["_kread_logs"] = lk
    m["_logs"] = logs
    return m


# ---------------------------------------------------------------- R4: stoichiometry
def r4_stoichiometry(pr, cfg=Cfg(), base=None):
    """The K4 nu4 symmetry (K7), nu4 from the sulfur balance with K4 printed, the elasticities (K8)."""
    q = params(pr, cfg)
    if cfg.K4_zero:
        q["K4"] = 0.0
    nb = float(printed(pr, cfg)["M"]) / M.M_S
    m = {}
    n_sym = 400
    fa = M.s_fv(q, n_sym)
    fb = M.s_fv(dict(q, nu4=nb, K4=q["K4"] * q["nu4"] / nb if cfg.nu4_compensate else q["K4"]), n_sym)
    sa, sb = fa.summary(extrema=False), fb.summary(extrema=False)
    m["k7_S_ratio_dev"] = abs(sb["S_out"] / sa["S_out"] - 1)
    if sa["p4_out"] > 0:
        m["k7_p4_ratio_dev"] = abs(sb["p4_out"] / sa["p4_out"] / (nb / q["nu4"]) - 1)
    s0 = s_rich(q) if base is None else base
    m["r4_nu4_balanced_over_base"] = s_rich(dict(q, nu4=nb)) / s0
    el = {}
    for key in ("nu2", "nu4"):
        el[key] = math.log(s_rich(dict(q, **{key: 2 * q[key]})) / s_rich(dict(q, **{key: 0.5 * q[key]}))) / math.log(4.0)
        m[f"r4_e_{key}"] = el[key]
    m["k8_e4_over_e2"] = abs(el["nu4"]) / abs(el["nu2"])
    return m


# ---------------------------------------------------------------- R5: gas/oil ratio
def r5_gas_oil(pr, cfg=Cfg(), fig8=None, curve=None):
    """Outlet sulfur at the three gas/oil ratios with the printed coefficients, with H2S at gas-liquid
    equilibrium and with K4 = 0 (u_G of pure H2 as an ideal gas, CHOSEN).

    ``fig8`` maps the gas/oil ratio (Nl/kg) of the measured points of Fig. 8 to their outlet sulfur (ppm);
    given, the result also holds the printed-coefficient outlet sulfur at those ratios and its relative
    deviation from the measurement. Their gas velocity is the printed one of the standard run times the
    ratio over PHI[1] (only printed numbers). ``curve`` is a pair (u_G in cm/s, ppm) of the points of the
    authors' curve in Fig. 8; given, the result holds the smallest and the largest deviation of the
    printed-coefficient solution from the curve at the curve's own gas velocities, and the fall of the curve.
    """
    q = params(pr, cfg)
    gl = float(printed(pr, cfg)["GL_p"])
    m, S, gaps, radau = {}, {}, [], {}
    routes = (("printed", dict(kLa4=q["kLa4"] * cfg.kLa4_scale_r5_printed)), ("eq", dict(inf=("gl4",))),
              ("K4zero", dict(K4=cfg.K4_r5_zero_route)))
    for lab, over in routes:
        for phi in PHI:
            qp = dict(q, uG=M.u_gas_ideal(phi, gl), **over)
            if lab == "eq":      # the equilibrium-limit variant: its second-route value and the V2 gap
                S[(lab, phi)], ch = s_rich_change(qp, h4_scale=cfg.H4_scale_fv_var)
                if cfg.variant_radau:
                    radau[phi] = s_radau(qp)
                    gaps.append(gap_over_tol(S[(lab, phi)], ch, radau[phi]))
            else:
                S[(lab, phi)] = s_rich(qp)
            m[f"r5_S_{lab}_{phi:.0f}"] = S[(lab, phi)]
        m[f"r5_ratio_{lab}"] = S[(lab, PHI[0])] / S[(lab, PHI[2])]
    u_print = q["uG"]                      # the printed gas velocity of the standard run (Fig. 4 legend, p. 1353)
    for phi, ppm in (fig8 or {}).items():
        qp = dict(q, uG=u_print * phi / PHI[1], kLa4=q["kLa4"] * cfg.kLa4_scale_r5_printed)
        m[f"r5_fig8_S_{phi:.0f}"] = s_rich(qp)
        m[f"r5_fig8_dev_{phi:.0f}"] = 100.0 * (m[f"r5_fig8_S_{phi:.0f}"] / ppm - 1.0)
    if fig8:
        qk = kread_params(pr, cfg, q)
        ks = {phi: M.s_ivp(dict(qk, uG=u_print * phi / PHI[1])) for phi in fig8}
        lo, hi = min(fig8), max(fig8)
        m["fig8_fall_kread"] = ks[lo] / ks[hi]
        m["fig8_fall_printed"] = m[f"r5_fig8_S_{lo:.0f}"] / m[f"r5_fig8_S_{hi:.0f}"]
        m["_fig8_kread_S"] = ks
    if curve is not None:
        uc, pc = np.asarray(curve[0], float), np.asarray(curve[1], float)
        sc = np.array([M.s_ivp(dict(q, uG=u_, kLa4=q["kLa4"] * cfg.kLa4_scale_r5_printed)) for u_ in uc])
        dev = 100.0 * (sc / pc - 1.0)
        m["r5_curve_dev_min"], m["r5_curve_dev_max"] = float(dev.min()), float(dev.max())
        m["_curve_S"], m["_curve_dev"] = sc, dev
    m["k12_damping"] = m["r5_ratio_eq"] / m["r5_ratio_printed"]
    m["k12_K4zero_ratio"] = m["r5_ratio_K4zero"]
    if cfg.variant_radau:
        m["r5_ratio_eq_radau"] = radau[PHI[0]] / radau[PHI[2]]
        m["v2_r5_eq_gap_over_tol"] = max(gaps)
    # the same two ratios under the K reading of eq 29 (second route, LSODA)
    qk = kread_params(pr, cfg, q)
    kr = {}
    for lab, over in (("printed", {}), ("eq", dict(inf=("gl4",)))):
        kr[lab] = [M.s_ivp(dict(qk, uG=M.u_gas_ideal(phi, gl), **over)) for phi in (PHI[0], PHI[2])]
        m[f"kread_r5_ratio_{lab}"] = kr[lab][0] / kr[lab][1]
    m["kread_damping"] = m["kread_r5_ratio_eq"] / m["kread_r5_ratio_printed"]
    return m


# ---------------------------------------------------------------- R7: the other readings of the bed
def r7_bed(pr, cfg=Cfg()):
    """The wetting factor that equals the H2S-film limit, and the outlet sulfur and the factor by which removing the H2S gas-liquid resistance lowers it, under the
    catalyst loading of 160 g over the tube and under the bed length read from Fig. 4a (second route)."""
    q = params(pr, cfg)
    gl_p = float(printed(pr, cfg)["GL_p"])
    m = {}
    for lab, qq in (("rbz160", dict(q, rbz=cfg.cat_g / (math.pi * M.TUBE_R ** 2 * M.L_BED))),
                    ("L682", dict(q, L=L_FIG4)),
                    ("L682rb", dict(q, L=L_FIG4, rbz=gl_p / (M.WHSV * L_FIG4)))):
        s0 = M.s_ivp(qq)
        m[f"chosen_{lab}_S_out"] = s0
        m[f"chosen_{lab}_gl4_factor"] = s0 / M.s_ivp(dict(qq, inf=("gl4",)))
    # the wetting factor at which the outlet equals the outlet with the H2S gas-liquid resistance removed
    s_target = M.s_ivp(dict(q, inf=("gl4",)))
    fw0 = q["kapp"] / M.K_IN
    roots = find_roots(lambda fw: M.s_ivp(dict(q, kapp=M.K_IN * fw)) - s_target, fw0, 1.0, n_scan=16, xtol=1e-10)["roots"]
    if len(roots) != 1:
        raise RuntimeError(f"{len(roots)} wetting factors give the outlet of the H2S-film limit")
    m["k3_fw_equal_gl4"] = float(roots[0])
    return m


# ---------------------------------------------------------------- limits L1, L2 and V5
def limits(pr, cfg=Cfg()):
    """L1 and L2 on the pymrm ladder against their closed forms (V4), and V5 on the second route."""
    q = params(pr, cfg)
    m = {}
    l1 = dict(q, K4=0.0, nu2=0.0, inf=("ls1", "ls2", "ls4"))
    l2 = dict(q, nu2=0.0, inf=("gl4", "ls1", "ls2", "ls4"))
    for lab, ql, closed in (("L1", l1, M.limit_l1(l1)[1]), ("L2", l2, M.limit_l2(l2))):
        qf = dict(ql, rbz=ql["rbz"] * cfg.rbz_scale_fv)
        v = [s["S_out"] for s in ladder(qf, cfg.ladder, cfg.quadrature, beta_step=cfg.beta_step)[0]]
        r, ch = richardson(v)
        tol = max(3 * ch, 1e-7 * closed)
        m[f"k13_{lab}_gap_over_tol"] = abs(r - closed) / tol
        m[f"_{lab}_gap"], m[f"_{lab}_tol"], m[f"_{lab}_closed"], m[f"_{lab}_levels"] = r - closed, tol, closed, v
        o = orders(v)
        m[f"v4_{lab}_order_min"], m[f"v4_{lab}_order_max"] = o.min(), o.max()
        m[f"r2_{lab}_closed"] = closed
    # V5: the equilibrium-limit variant against the ODE with kLa4 x 10 and x 100 (second route)
    s_eq = M.s_ivp(dict(q, inf=("gl4",), H4=q["H4"] * cfg.H4_scale_eq))
    g = {f: M.s_ivp(dict(q, kLa4=q["kLa4"] * f)) - s_eq for f in (10.0, 100.0)}
    m["v5_gap10"], m["v5_gap100"] = g[10.0], g[100.0]
    m["v5_gap_ratio"] = g[10.0] / g[100.0]
    return m


# ---------------------------------------------------------------- the check table
def check_rows(pr):
    """Every quantity of data/check_values.csv by the page's functions, at the table's test condition.

    Model rows of the second route use LSODA (and Radau for the route gap) at rtol 1e-11, atol 1e-22;
    rows ``F_`` use the pymrm finite-volume solver on the table's ladder.
    """
    cv = {k: v for k, v in M.audit(pr).items() if not k.startswith("_")}
    cv["B_rhoL_no_pressure_term_gcc"] = M.audit(pr, pressure_term=False)["A_rhoL_eq24_26_gcc"]
    cv["B_c2star_vN20C_mol_per_cm3"] = M.audit(pr, vN_ref_C=20.0)["A_c2star_10MPa_mol_per_cm3"]
    # Both ends of every interval under the liquid-solid exponent 0.4 (the page's own break row K1).
    a04 = M.audit(pr, ls_re_exponent=0.4)
    lo04 = [a04[f"A_GLi_from_{k}_lo"] for k in ("kLa2", "kLa4", "kSa1", "kSa2", "kSa4")]
    hi04 = [a04[f"A_GLi_from_{k}_hi"] for k in ("kLa2", "kLa4", "kSa1", "kSa2", "kSa4")]
    cv["B_GLi_common_gap_ls_exponent_0p4"] = max(lo04) - min(hi04)
    cv["B_sp_count_overlap_sc_half"] = M.audit(pr, ls_sc_exponent=0.5)["A_sp_count_overlap"]
    cv["B_mu_common_gap_alpha1_7p5"] = M.audit(pr, alpha1=7.5)["A_mu_common_noD1_gap_negative_means_overlap"]
    cv["B_nu4_fitted_over_balance_M300"] = M.audit(pr, M1=300.0)["A_nu4_fitted_over_balance"]
    q = M.model_params(pr)
    P = {k: float(v) for k, v in pr.items()}
    cv["M_kapp"], cv["M_rho_b_zeta_gcc"], cv["M_c10_mol_per_cm3"] = q["kapp"], q["rbz"], q["c10"]
    cv["M_rho_b_zeta_160g_over_tube_gcc"] = M.CAT_G / (math.pi * M.TUBE_R ** 2 * M.L_BED)
    cv["M_beta_mol_per_cm2_s_MPa"] = M.beta(q)
    (ym, yo), ev = M.ivp(q, zs=[q["L"] / 2, q["L"]], method="LSODA", events=True)
    sa = M.s_ppm(q, yo[2])
    cv["M_S_out_ppm"], cv["M_c1_out_over_c10"] = sa, yo[2] / q["c10"]
    for i, nm in enumerate(["p2_out_MPa", "p4_out_MPa", "c1_out", "c2L_out", "c4L_out"]):
        cv[f"M_{nm}"] = yo[i]
    cv["M_c4L_over_eq_mid"], cv["M_c4L_over_eq_out"] = ym[4] / (ym[1] / q["H4"]), yo[4] / (yo[1] / q["H4"])
    cv["M_c2L_over_eq_mid"], cv["M_c2L_over_eq_out"] = ym[3] / (ym[0] / q["H2"]), yo[3] / (yo[0] / q["H2"])
    cv["M_c4L_max_z_cm"], cv["M_c4L_max_mol_per_cm3"] = ev[0][0], ev[0][1][4]
    cv["M_c4L_max_over_eq_at_max"] = ev[0][1][4] / (ev[0][1][1] / q["H4"])
    r0, c1s, c2s, c4s = M.surface(q, q["c10"], q["p20"] / q["H2"], 0.0)
    cv["M_inlet_rate_mol_per_cm3_s"], cv["M_inlet_c4S_mol_per_cm3"] = r0, c4s
    cv["M_inlet_c1S_over_c1L"], cv["M_inlet_c2S_over_c2L"] = c1s / q["c10"], c2s / (q["p20"] / q["H2"])
    cv["M_inlet_inhibition_factor"] = (1 + q["K4"] * c4s) ** 2
    cv["M_rate_table2_over_inlet_nu2r"] = P["rate"] / (-q["nu2"] * r0)
    b, uL, c10, c20 = M.beta(q), q["uL"], q["c10"], q["p20"] / q["H2"]
    cv["M_invariant_H2S_rel_residual_route"] = max(abs(b * yo[1] + uL * yo[4] + q["nu4"] * uL * (yo[2] - c10))
                                                   / (q["nu4"] * uL * c10), 1e-16)
    cv["M_invariant_H2_rel_residual_route"] = max(abs(b * (yo[0] - q["p20"]) + uL * (yo[3] - c20)
                                                      + q["nu2"] * uL * (yo[2] - c10)) / (b * q["p20"]), 1e-16)
    cv["M_uG_ideal_phi1135_cm_per_s"] = M.u_gas_ideal(1135.0, P["GL_p"])
    cv["M_phi_implied_by_uG_ideal"] = P["uG"] / M.u_gas_ideal(1.0, P["GL_p"])
    qk = dict(q, H4=M.henry(M.lambda_h2s(unit="K"), M.rho_standing_katz(P["d156"])))
    cv["M_S_out_lambda4_TinK_ppm"] = M.s_ivp(qk)
    eff = {}
    for t in REMOVALS:
        s = M.s_ivp(dict(q, inf=(t,)))
        cv[f"D_S_inf_{t}_ppm"], cv[f"D_S_inf_{t}_over_base"] = s, s / sa
        eff[t] = math.log(s / sa)
    s_all = M.s_ivp(dict(q, inf=REMOVALS))
    cv["D_S_all_inf_ppm"] = s_all
    cv["D_logshare_gl4_of_all_five"] = eff["gl4"] / math.log(s_all / sa)
    cv["D_S_K4_zero_ppm"] = M.s_ivp(dict(q, K4=0.0))
    cv["D_logeffect_gl4_over_next"] = abs(eff["gl4"]) / max(abs(v) for k, v in eff.items() if k != "gl4")
    cv["D_logeffect_gl4"] = eff["gl4"]
    for fac in (10.0, 100.0):
        qf = dict(q, kLa4=q["kLa4"] * fac)
        (om, oo), _ = M.ivp(qf, zs=[q["L"] / 2, q["L"]], method="LSODA")
        sb = M.s_ppm(qf, oo[2])
        cv[f"B_S_kLa4_x{fac:g}_ppm"] = sb
        cv[f"B_S_inf_gl4_over_S_kLa4_x{fac:g}"] = M.s_ivp(dict(qf, inf=("gl4",))) / sb
        cv[f"B_c4L_over_eq_mid_kLa4_x{fac:g}"] = om[4] / (om[1] / q["H4"])
        cv[f"B_c4L_over_eq_out_kLa4_x{fac:g}"] = oo[4] / (oo[1] / q["H4"])
    qs = dict(q, kSa2=q["kSa2"] * 0.01)
    cv["B_S_kSa2_x0p01_ppm"] = M.s_ivp(qs)
    cv["B_S_inf_ls2_over_S_kSa2_x0p01"] = M.s_ivp(dict(qs, inf=("ls2",))) / cv["B_S_kSa2_x0p01_ppm"]
    nb = P["M"] / M.M_S
    qi = dict(q, nu4=nb, K4=q["K4"] * q["nu4"] / nb)
    yi = M.ivp(qi, method="LSODA")[0][-1]
    cv["S_invariance_S_ratio_minus1_abs"] = max(abs(M.s_ppm(qi, yi[2]) / sa - 1), 1e-15)
    cv["S_invariance_p4_ratio"], cv["S_invariance_p4_ratio_expected"] = yi[1] / yo[1], nb / q["nu4"]
    sn = M.s_ivp(dict(q, nu4=nb))
    cv["S_nu4_balanced_K4_printed_S_over_base"], cv["S_nu4_balanced_K4_printed_S_ppm"] = sn / sa, sn
    el = {}
    for key in ("nu2", "nu4"):
        el[key] = math.log(M.s_ivp(dict(q, **{key: 2 * q[key]})) / M.s_ivp(dict(q, **{key: 0.5 * q[key]}))) / math.log(4)
        cv[f"S_elasticity_{key}"] = el[key]
    cv["S_elasticity_ratio_nu4_over_nu2"] = el["nu4"] / el["nu2"]
    Sg = {}
    for lab, over in (("printed", {}), ("inf_gl4", dict(inf=("gl4",))), ("K4_zero", dict(K4=0.0))):
        for phi in PHI:
            Sg[(lab, phi)] = M.s_ivp(dict(q, uG=M.u_gas_ideal(phi, P["GL_p"]), **over))
            cv[f"G_S_{lab}_phi{phi:.0f}_ppm"] = Sg[(lab, phi)]
        cv[f"G_ratio_665_over_2309_{lab}"] = Sg[(lab, 665.0)] / Sg[(lab, 2309.0)]
    cv["G_ratio_eq_over_printed"] = cv["G_ratio_665_over_2309_inf_gl4"] / cv["G_ratio_665_over_2309_printed"]
    rb = (M.s_ivp(dict(q, uG=M.u_gas_ideal(665.0, P["GL_p"]), kLa4=100 * q["kLa4"]))
          / M.s_ivp(dict(q, uG=M.u_gas_ideal(2309.0, P["GL_p"]), kLa4=100 * q["kLa4"])))
    cv["B_G_ratio_printed_kLa4_x100"] = rb
    cv["B_G_ratio_eq_over_printed_kLa4_x100"] = cv["G_ratio_665_over_2309_inf_gl4"] / rb
    l1 = dict(q, K4=0.0, nu2=0.0, inf=("ls1", "ls2", "ls4"))
    da, s_l1 = M.limit_l1(l1)
    cv["L1_Da"], cv["L1_S_closed_ppm"] = da, s_l1
    cv["L1_S_solver_ppm"] = M.s_ivp(l1)
    cv["L1_solver_over_closed_minus1_abs"] = max(abs(cv["L1_S_solver_ppm"] / s_l1 - 1), 1e-15)
    l2 = dict(q, nu2=0.0, inf=("gl4", "ls1", "ls2", "ls4"))
    cv["L2_S_closed_ppm"] = M.limit_l2(l2)
    cv["L2_S_solver_ppm"] = M.s_ivp(l2)
    cv["L2_solver_over_closed_minus1_abs"] = max(abs(cv["L2_S_solver_ppm"] / cv["L2_S_closed_ppm"] - 1), 1e-15)
    # F: the pymrm finite-volume ladder
    def frows(tag, qq, extra=False):
        t0 = time.time()
        sums, fvs = ladder(qq, LADDER, extrema=extra)
        dt = time.time() - t0
        out = {}
        for N, s in zip(LADDER, sums):
            cv[f"F_{tag}_S_out_N{N}_ppm"] = s["S_out"]
        for nm in (("S_out", "c4max_z", "c4max", "p4_out") if extra else ("S_out",)):
            v = [s[nm] for s in sums]
            o = orders(v)
            r1, ch = richardson(v)
            cv[f"F_{tag}_order_{nm}_min"], cv[f"F_{tag}_order_{nm}_max"] = o.min(), o.max()
            cv[f"F_{tag}_{nm}_richardson"], cv[f"F_{tag}_{nm}_richardson_change"] = r1, ch
            cv[f"F_{tag}_{nm}_finest_diff"] = v[-1] - v[-2]
            out[nm] = r1
        if extra:
            po = profile_orders(fvs, qq["c10"])
            cv[f"F_{tag}_order_profile_min"], cv[f"F_{tag}_order_profile_max"] = po.min(), po.max()
        return out, dt
    rb_, dt = frows("base", q, extra=True)
    cv["F_seconds_numpy_ladder_base"] = dt
    cv["F_base_S_out_richardson_minus_scipy_ppm"] = rb_["S_out"] - sa
    cv["F_base_c4max_z_richardson_minus_scipy_cm"] = rb_["c4max_z"] - ev[0][0]
    cv["F_base_c4max_richardson_minus_scipy"] = rb_["c4max"] - ev[0][1][4]
    rk, _ = frows("brk_kLa4_x1p01", dict(q, kLa4=q["kLa4"] * 1.01))
    cv["B_F_S_out_richardson_kLa4_x1p01_minus_scipy_ppm"] = rk["S_out"] - sa
    r1_, _ = frows("L1", l1)
    cv["F_L1_richardson_minus_closed_ppm"] = r1_["S_out"] - s_l1
    r1b, _ = frows("L1_brk_rbz_x1p01", dict(l1, rbz=l1["rbz"] * 1.01))
    cv["B_F_L1_richardson_rbz_x1p01_minus_closed_ppm"] = r1b["S_out"] - s_l1
    vt = [s["S_out"] for s in ladder(q, SHORT_BREAK, quadrature="trapezoid")[0]]
    cv["B_F_order_trapezoid"] = orders(vt)[0]
    q10 = dict(q, kLa4=q["kLa4"] * 10)
    s10 = M.s_ivp(q10)
    e10 = {t: abs(math.log(M.s_ivp(dict(q10, inf=(t,))) / s10)) for t in REMOVALS}
    cv["B_logeffect_gl4_over_next_kLa4_x10"] = e10["gl4"] / max(v for k, v in e10.items() if k != "gl4")
    q2 = dict(q, kLa2=q["kLa2"] * 0.05)
    cv["B_S_kLa2_x0p05_ppm"] = M.s_ivp(q2)
    cv["B_logeffect_gl2_kLa2_x0p05"] = abs(math.log(M.s_ivp(dict(q2, inf=("gl2",))) / cv["B_S_kLa2_x0p05_ppm"]))
    q0 = dict(q, K4=0.0)
    cv["B_elasticity_ratio_K4_zero_e2"] = abs(math.log(M.s_ivp(dict(q0, nu2=2 * q["nu2"]))
                                                       / M.s_ivp(dict(q0, nu2=0.5 * q["nu2"]))) / math.log(4))
    return cv

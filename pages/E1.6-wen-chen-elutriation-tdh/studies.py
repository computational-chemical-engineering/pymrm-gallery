"""Studies R1-R5 and the validations of page E1.6, each a function of the printed strings and one ``Cfg``.

The baseline is ``Cfg()``; a break-table row is the same study under a ``Cfg`` with one defect. Every number the
page states comes out of these functions, so a defect reaches every place its parameter enters.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import CubicSpline
from pymrm.checks import observed_orders

import model as M

LADDER = (50, 100, 200, 400)
THETA_END = 0.25        # dimensionless time A t/W0 (m2 s/kg) of the named state (CHOSEN)
R_SET = (100.5, 101.5, 150.0, 1e3, 1e4, 1e6)     # F0/F_inf values of the K11 test (CHOSEN)
R_NONE = (50.0, 100.0)                           # where the Tanaka-Shinohara height should not exist


@dataclass(frozen=True)
class Cfg:
    """Page choices (CHOSEN) and the defects of the break table (defaults = none)."""
    g: float = 9.81                 # m/s2, not printed
    rho_s: float = 2650.0           # kg/m3, silica sand; not printed
    rho_g: float = 1.18             # kg/m3, the range-limit value printed on p. 124
    mu: float = 1.75e-5             # kg/(m s), the range-limit value printed on p. 124
    rho_g_alt: float = 1.177        # alternative reading: air near 300 K (not printed)
    mu_alt: float = 1.846e-5
    row2_um: str = "45.5"           # reading of Table 2's second size (printed 65.5)
    r_illus: float = 1000.0         # F0/F_inf of the TDH illustration (no printed value exists)
    w0a: float = 500.0              # W0/A (kg/m2), only for a seconds axis
    fines_fraction: float = 0.5     # George and Grace, Appendix 1 (printed 50 %)
    fines_fraction_low: float = 0.05    # second bed of the batch comparison (CHOSEN)
    window_misfit: float = 0.011    # misfit of the 45.5 um window of Table 2's second row (CHOSEN)
    # defects
    misread: tuple = ()             # ((key, string), ...) replaces a printed string
    p14: float = -1.5               # eq 14 exponent of Re_p (printed)
    p15: float = -2.5               # eq 15 exponent of Re_p (printed)
    eq15_from_eq14: bool = False    # eq 15 replaced by eq 14 written in its form (c15 = 5.17 D_c, p15 = -1.5)
    mean_divisor_offset: int = 0    # Table 1 averages divided by n - offset
    equivalent: str = "area"        # reading of the equivalent diameter: area or hydraulic
    dc_sup: float = 0.0             # D_c of the K7 supremum (0: the printed 0.374)
    swap_exp_rows: tuple = ()       # Table 2 rows whose exp entries are exchanged between the blocks
    f_wc: float = 0.01              # the 1 % of p. 121 (Wen and Chen)
    f_ts: float = 0.01              # the 1 % of p. 121 (Tanaka and Shinohara as quoted)
    a_root_scale: float = 1.0       # decay constant in the root route of the TDH only
    theta_s: float = 1.0            # 1 backward Euler, 0.5 Crank-Nicolson (pymrm route)
    outflow_explicit: bool = False  # M_out from the old state (pymrm route)
    e_scale_pymrm: float = 1.0      # E in the pymrm route only
    e_scale_radau: float = 1.0      # E in the Radau route only
    fd_h: float = 1e-5              # relative step of the finite-difference second route of the slopes
    ladder: tuple = LADDER


C0 = Cfg()


# ---------------------------------------------------------------- printed strings and the state
def printed(PR, cfg):
    """The printed strings with the configuration's misreadings applied (keys 'CONST:...', 'T2:u:i:col',
    'T1:investigator:i', 'T1avg:investigator', 'RANGE:lo|hi:quantity', 'Dc')."""
    pr = {"T1": {k: (list(v[0]), v[1]) for k, v in PR["T1"].items()}, "T2": dict(PR["T2"]),
          "CONST": dict(PR["CONST"]), "RANGE": dict(PR["RANGE"]), "Dc": PR["Dc"], "Dc_eq": PR["Dc_eq"], "GR": PR["GR"]}
    for key, s in cfg.misread:
        part = key.split(":")
        if part[0] == "CONST":
            pr["CONST"][part[1]] = s
        elif part[0] == "T2":
            u, i, col = part[1], int(part[2]), {"dp": 0, "exp": 1, "cal": 2}[part[3]]
            row = list(pr["T2"][(u, i)])
            row[col] = s
            pr["T2"][(u, i)] = tuple(row)
        elif part[0] == "T1":
            pr["T1"][part[1]][0][int(part[2])] = s
        elif part[0] == "T1avg":
            pr["T1"][part[1]] = (pr["T1"][part[1]][0], s)
        elif part[0] == "RANGE":
            pr["RANGE"][(part[1], part[2])] = s
        elif part[0] == "Dc":
            pr["Dc"] = s
        else:
            raise KeyError(key)
    return pr


def state(pr, cfg, gas="chosen"):
    """The parameter dictionary every model function takes."""
    c = pr["CONST"]
    rho_g, mu = (cfg.rho_g, cfg.mu) if gas == "chosen" else (cfg.rho_g_alt, cfg.mu_alt)
    c15, p15 = M.num(c["eq15_coefficient"]), cfg.p15
    if cfg.eq15_from_eq14:
        c15, p15 = M.num(c["eq14_coefficient"]) * M.num(pr["Dc_eq"]), cfg.p14
    return {"Dc": M.num(pr["Dc_eq"]), "rho_s": cfg.rho_s, "rho_g": rho_g, "mu": mu, "g": cfg.g,
            "c14": M.num(c["eq14_coefficient"]), "c15": c15, "c16": M.num(c["eq16_coefficient"]),
            "p14": cfg.p14, "p15": p15, "n12": M.num(c["eq12_exponent"]), "c6": M.num(c["eq6_coefficient"]),
            "geld_c": M.num(c["geldart_coefficient"]), "geld_k": M.num(c["geldart_exponent"]), "GR": pr["GR"]}


def box(pr):
    """The range of applicability (p. 124) as floats."""
    r = pr["RANGE"]
    return {f"{q}_{lh}": M.num(r[(lh, q)]) for lh in ("lo", "hi") for q in ("Uo", "rho_s", "dp", "rho_g", "mu", "Dc")}


def corners(f, strings):
    """min, max and nominal of f over the rounding corners of the printed strings (a dict name -> string)."""
    import itertools
    base = {k: M.num(v) for k, v in strings.items()}
    vals = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(strings)):
        d = {k: base[k] + s * M.half_unit(strings[k]) for s, k in zip(signs, strings)}
        vals.append(f(d))
    return min(vals), max(vals), f(base)


def t2_sizes(pr, cfg):
    """The four Table 2 sizes in m, with the second read as ``cfg.row2_um``."""
    d = [M.num(pr["T2"][("0.99", i)][0]) for i in range(4)]
    d[1] = M.num(cfg.row2_um)
    return [x * 1e-6 for x in d]


# ---------------------------------------------------------------- R1 printed-number audit
SHORT = {"Bachovchin et al. (1979)": "bachovchin", "Jolley and Stantan (1952)": "jolley",
         "Large et al. (1976)": "large", "Nazemi et al. (1974)": "nazemi", "Tweddle et al. (1970)": "tweddle",
         "Zenz & Weil (1958)": "zenz"}


def r1_audit(PR, cfg=C0):
    """Table 1 averages, eqs 14-16 and the Fig. 3 locus, the equivalent diameter and the eq 6 fingerprint."""
    pr = printed(PR, cfg)
    out, margins = {}, []
    runs_all, avgs = [], []
    for inv, (runs, avg) in pr["T1"].items():
        v = [M.num(s) for s in runs]
        m = sum(v) / max(len(v) - cfg.mean_divisor_offset, 1)
        mg = M.overlap((m - 0.05, m + 0.05), M.interval(avg))   # every run printed to 0.1: the mean moves <= 0.05
        out[f"t1_mean_{SHORT[inv]}"], out[f"t1_margin_{SHORT[inv]}"] = m, mg
        margins.append(mg)
        runs_all += v
        avgs.append(M.num(avg))
    out["_t1_margins"] = margins
    out["k1_t1_overlap"] = sum(x > 0 for x in margins)
    out["k1_margin_min"] = min(margins)
    out["t1_n_runs"] = len(runs_all)
    out["t1_median_runs"] = float(np.median(runs_all))
    out["t1_mean_runs"] = float(np.mean(runs_all))
    out["t1_mean_of_averages"] = float(np.mean(avgs))
    out["t1_a_ratio_averages"] = max(avgs) / min(avgs)
    out["t1_a_ratio_runs"] = max(runs_all) / min(runs_all)
    out["_a_avg_min"], out["_a_avg_max"], out["_a_run_min"], out["_a_run_max"] = min(avgs), max(avgs), min(runs_all), max(runs_all)
    c = pr["CONST"]
    s14 = {"c14": c["eq14_coefficient"], "c15": c["eq15_coefficient"]}
    lo, hi, nom = corners(lambda d: d["c15"] / d["c14"], s14)
    out["repc_coeff_from_14_15"], out["repc_coeff_lo"], out["repc_coeff_hi"] = nom, lo, hi
    out["repc_margin"] = M.overlap((lo, hi), M.interval(c["eq16_coefficient"]))
    s16 = {"c14": c["eq14_coefficient"], "c16": c["eq16_coefficient"]}
    lo, hi, nom = corners(lambda d: d["c14"] * d["c16"] ** 2, s16)
    out["locus_coeff_14"], out["locus_coeff_14_lo"], out["locus_coeff_14_hi"] = nom, lo, hi
    out["locus_coeff_15"] = M.num(c["eq15_coefficient"]) * M.num(c["eq16_coefficient"])
    # Fig. 3 prints the locus as 2.93 x 10: half a unit of the mantissa's last digit is 0.05
    out["locus_margin"] = M.overlap((lo, hi), (29.25, 29.35)) if c["fig3_locus_coefficient"] == "2.93 x 10" \
        else M.overlap((lo, hi), M.interval(c["fig3_locus_coefficient"]))
    out["z14_over_z15_at_repc"] = M.num(c["eq14_coefficient"]) * M.num(c["eq16_coefficient"]) / M.num(c["eq15_coefficient"])
    a_s, b_s = [s.strip() for s in pr["Dc"].split("x")]
    deq = M.interval(pr["Dc_eq"])
    fread = M.d_area if cfg.equivalent == "area" else M.d_hydraulic
    lo, hi, nom = corners(lambda d: fread(d["a"], d["b"]), {"a": a_s, "b": b_s})
    out["dc_eq_area"], out["dc_eq_area_lo"], out["dc_eq_area_hi"] = nom, lo, hi
    out["dc_eq_area_margin"] = M.overlap((lo, hi), deq)
    out["dc_eq_hydraulic"] = M.d_hydraulic(M.num(a_s), M.num(b_s))
    out["dc_eq_area_0632"] = M.d_area(M.num(a_s), 0.632)
    lo_h, hi_h, _ = corners(lambda d: M.d_hydraulic(d["a"], d["b"]), {"a": a_s, "b": b_s})
    lo_6, hi_6, _ = corners(lambda d: M.d_area(d["a"], d["b"]), {"a": a_s, "b": "0.632"})
    out["_dc_overlaps"] = [out["dc_eq_area_margin"], M.overlap((lo_h, hi_h), deq), M.overlap((lo_6, hi_6), deq)]
    out["k3_n_overlap"] = sum(x > 0 for x in out["_dc_overlaps"])
    st = state(pr, cfg)
    cf = M.eq6_coefficient(st)
    f2 = M.interval(c["fig2_coefficient"])
    out["eq6_coeff_box"] = cf
    out["eq6_box_margin_lo"], out["eq6_box_margin_hi"] = cf - f2[0], f2[1] - cf
    out["k5_margin"] = min(cf - f2[0], f2[1] - cf)
    out["eq6_coeff_ambient_1p2_1p8"] = M.eq6_coefficient(dict(st, rho_g=1.2, mu=1.8e-5))
    out["eq6_coeff_alt"] = M.eq6_coefficient(state(pr, cfg, "alt"))
    out["eq6_coeff_box_g980665"] = M.eq6_coefficient(dict(st, g=9.80665))
    out["eq6_group_implied"] = M.num(c["fig2_coefficient"]) / M.num(c["eq6_coefficient"])
    out["a_rec"] = M.num(c["a_recommended"])
    return out


# ---------------------------------------------------------------- R2 Table 2 audit
def t2_seven_dev_at_air(PR, cfg, T_K):
    """Largest |E/printed - 1| in % over the seven Table 2 entries other than the 14.0, at the printed sizes, for air
    at T_K and 101325 Pa (ideal gas, M = 28.97 g/mol; Sutherland viscosity 1.458e-6 T^1.5/(T + 110.4))."""
    pr = printed(PR, cfg)
    st = dict(state(pr, cfg), rho_g=101325.0 * 0.02897 / (8.314462 * T_K),
              mu=1.458e-6 * T_K ** 1.5 / (T_K + 110.4))
    return 100.0 * max(abs(M.E_of(M.num(v[0]) * 1e-6, float(u), st) / M.num(v[2]) - 1.0)
                       for (u, i), v in pr["T2"].items() if (u, i) != ("1.22", 0))


def r2_table2(PR, cfg=C0):
    """Bounds on Table 2 over the range of applicability, the paper's deviation measure, CHOSEN-closure levels."""
    pr = printed(PR, cfg)
    T2, out = pr["T2"], {}
    st = state(pr, cfg)
    B = box(pr)
    cal = {k: M.num(v[2]) for k, v in T2.items()}
    exp_ = {k: M.num(v[1]) for k, v in T2.items()}
    d1, d2 = T2[("0.99", 1)][0], T2[("0.99", 2)][0]
    lndp_lo = math.log((M.num(d1) + M.half_unit(d1)) / (M.num(d2) - M.half_unit(d2)))
    for u in ("0.99", "1.22"):
        tag = u.replace(".", "p")
        c1, c2 = T2[(u, 1)][2], T2[(u, 2)][2]
        out[f"t2_elast_655_635_{tag}"] = math.log(cal[(u, 1)] / cal[(u, 2)]) / math.log(M.num(d1) / M.num(d2))
        out[f"t2_elast_655_635_lo_{tag}"] = math.log((M.num(c1) - M.half_unit(c1)) / (M.num(c2) + M.half_unit(c2))) / lndp_lo
    out["k4_elast_lo_min"] = min(out["t2_elast_655_635_lo_0p99"], out["t2_elast_655_635_lo_1p22"])
    # V5: the model's elasticity between the two printed sizes over the box (analytic sup 0.5)
    emax = -1.0
    for rs in np.geomspace(B["rho_s_lo"], B["rho_s_hi"], 9):
        for rg in np.geomspace(B["rho_g_lo"], B["rho_g_hi"], 7):
            for mu in np.geomspace(B["mu_lo"], B["mu_hi"], 7):
                s_ = dict(st, rho_s=rs, rho_g=rg, mu=mu)
                for U0 in (0.99, 1.22):
                    e1, e2 = M.E_of(M.num(d1) * 1e-6, U0, s_), M.E_of(M.num(d2) * 1e-6, U0, s_)
                    emax = max(emax, math.log(e1 / e2) / math.log(M.num(d1) / M.num(d2)))
    out["t2_model_elast_max_scan"] = emax
    for i in range(4):
        out[f"t2_R_row{i}"] = cal[("1.22", i)] / cal[("0.99", i)]
    s30a, s30b, s89a, s89b = T2[("1.22", 0)][2], T2[("0.99", 0)][2], T2[("1.22", 3)][2], T2[("0.99", 3)][2]
    out["t2_R30_lo"] = (M.num(s30a) - M.half_unit(s30a)) / (M.num(s30b) + M.half_unit(s30b))
    out["t2_R895_hi"] = (M.num(s89a) + M.half_unit(s89a)) / (M.num(s89b) - M.half_unit(s89b))
    out["t2_R30_over_R895_lo"] = out["t2_R30_lo"] / out["t2_R895_hi"]
    dp30, dp89 = M.num(T2[("0.99", 0)][0]) * 1e-6, M.num(T2[("0.99", 3)][0]) * 1e-6
    rmax, nstraddle, nskip = 0.0, 0, 0
    for rs in np.geomspace(B["rho_s_lo"], B["rho_s_hi"], 15):
        for rg in np.geomspace(B["rho_g_lo"], B["rho_g_hi"], 11):
            for mu in np.geomspace(B["mu_lo"], B["mu_hi"], 11):
                s_ = dict(st, rho_s=rs, rho_g=rg, mu=mu)
                if M.terminal_velocity(dp89, s_) >= 0.99 * 0.999:
                    nskip += 1
                    continue
                r = [M.correlation(d, U0, s_) for d in (dp30, dp89) for U0 in (1.22, 0.99)]
                nstraddle += r[2]["branch"] != r[3]["branch"]
                rmax = max(rmax, (r[0]["E"] / r[1]["E"]) / (r[2]["E"] / r[3]["E"]))
    out["t2_model_R30_over_R895_max_scan"] = rmax
    out["_k6_straddle"], out["_k6_skipped"] = nstraddle, nskip
    out["k6_margin"] = out["t2_R30_over_R895_lo"] - (rmax + 0.05)
    out["t2_model_R30_test"] = M.E_of(dp30, 1.22, st) / M.E_of(dp30, 0.99, st)
    out["t2_model_R895_test"] = M.E_of(dp89, 1.22, st) / M.E_of(dp89, 0.99, st)
    # K7: E(30 um, 1.22 m/s) over the box is largest at U_ts = 0 and the largest rho_g/mu; the dilute form bounds
    # the exact one, and rho_s cancels in it
    dcs = cfg.dc_sup or st["Dc"]
    ssup = dict(st, Dc=dcs, rho_s=B["rho_s_hi"], rho_g=B["rho_g_hi"], mu=B["mu_lo"])
    sup = M.correlation(dp30, 1.22, ssup, ut=0.0, dilute=True)
    out["t2_sup_E30_122"], out["t2_sup_rep"] = sup["E"], sup["rep"]
    lo14 = M.num(s30a) - M.half_unit(s30a)
    out["t2_sup_margin"] = lo14 - sup["E"]
    out["k7_ratio"] = lo14 / sup["E"]
    out["t2_dc_needed_for_14"] = dcs * lo14 / sup["E"]
    out["_sup_branch"] = sup["branch"]
    out["t2_sup_E30_099"] = M.correlation(dp30, 0.99, ssup, ut=0.0, dilute=True)["E"]
    out["K_sup_exact_eps_E30_122"] = M.correlation(dp30, 1.22, ssup, ut=0.0)["E"]
    out["v5_sup_dilute_minus_exact"] = out["t2_sup_E30_122"] - out["K_sup_exact_eps_E30_122"]
    # the same bound with the printed size and velocity at their upper rounding corners
    d30s, u122 = T2[("0.99", 0)][0], "1.22"
    sup_c = M.correlation((M.num(d30s) + M.half_unit(d30s)) * 1e-6, M.num(u122) + M.half_unit(u122), ssup, ut=0.0,
                          dilute=True)["E"]
    out["t2_sup_E30_122_corners"] = sup_c
    out["k7_ratio_corners"] = lo14 / sup_c
    # the paper's mean deviation (p. 124), both readings; exp entries optionally exchanged between the blocks
    ex = dict(exp_)
    for i in cfg.swap_exp_rows:
        ex[("0.99", i)], ex[("1.22", i)] = exp_[("1.22", i)], exp_[("0.99", i)]

    def devs(e):
        res = {}
        for u in ("0.99", "1.22"):
            s = sum(((cal[(u, i)] - e[(u, i)]) / e[(u, i)]) ** 2 for i in range(4))
            res[u] = (math.sqrt(s / 4.0), math.sqrt(s) / 4.0)
        return res

    dv = devs(ex)
    for u in ("0.99", "1.22"):
        out[f"t2_dev_rms_{u.replace('.', 'p')}"], out[f"t2_dev_literal_{u.replace('.', 'p')}"] = dv[u]
    out["t2_dev_ratio_122_099"] = dv["1.22"][0] / dv["0.99"][0]
    out["t2_dev_ratio_literal"] = dv["1.22"][1] / dv["0.99"][1]
    # one row carries the order: the 1.22 m/s block without its 89.5 um row (N = 3), against the 0.99 m/s block;
    # the root mean square of ln(cal/exp) is a symmetric measure of the same blocks
    s3 = sum(((cal[("1.22", i)] - ex[("1.22", i)]) / ex[("1.22", i)]) ** 2 for i in range(3))
    out["t2_dev_ratio_drop_895"] = math.sqrt(s3 / 3.0) / dv["0.99"][0]
    lg = {u: math.sqrt(sum(math.log(cal[(u, i)] / ex[(u, i)]) ** 2 for i in range(4)) / 4.0) for u in ("0.99", "1.22")}
    out["t2_devlog_ratio_122_099"] = lg["1.22"] / lg["0.99"]
    sw = dict(exp_)
    for i in (2, 3):
        sw[("0.99", i)], sw[("1.22", i)] = exp_[("1.22", i)], exp_[("0.99", i)]
    dsw = devs(sw)
    out["t2_dev_rms_0p99_swap"], out["t2_dev_rms_1p22_swap"] = dsw["0.99"][0], dsw["1.22"][0]
    out["t2_dev_ratio_swap"] = dsw["1.22"][0] / dsw["0.99"][0]
    out["t2_exp_R_row2"] = exp_[("1.22", 2)] / exp_[("0.99", 2)]
    out["t2_exp_R_row3"] = exp_[("1.22", 3)] / exp_[("0.99", 3)]
    dps = t2_sizes(pr, cfg)
    eps = []
    for u in ("0.99", "1.22"):
        for i, dp in enumerate(dps):
            r = M.correlation(dp, float(u), st)
            tag = f"{u.replace('.', 'p')}_row{i}"
            out[f"t2_Ecal_{tag}"] = r["E"]
            out[f"t2_Ecal_over_printed_{tag}"] = r["E"] / cal[(u, i)]
            out[f"t2_eps_{tag}"], out[f"t2_rep_{tag}"] = r["eps"], r["rep"]
            eps.append(r["eps"])
    out["t2_eps_min"], out["t2_eps_max"] = min(eps), max(eps)
    # the seven entries other than the 14.0 at 30 um and 1.22 m/s, at the printed sizes, for both gases
    dev7 = []
    for g_ in ("chosen", "alt"):
        sg = state(pr, cfg, g_)
        for (u, i), v in T2.items():
            if (u, i) != ("1.22", 0):
                dev7.append(abs(M.E_of(M.num(v[0]) * 1e-6, float(u), sg) / cal[(u, i)] - 1.0))
    out["t2_seven_max_dev_pct"] = 100.0 * max(dev7)
    out["t2_E655_literal_0p99"] = M.E_of(M.num(d1) * 1e-6, 0.99, st)
    out["t2_ratio_455_30_model_0p99"] = M.E_of(dps[1], 0.99, st) / M.E_of(dps[0], 0.99, st)
    out["t2_ratio_455_30_printed_0p99"] = cal[("0.99", 1)] / cal[("0.99", 0)]
    sa = state(pr, cfg, "alt")
    out["t2_ratio_455_30_model_0p99_alt"] = M.E_of(dps[1], 0.99, sa) / M.E_of(dps[0], 0.99, sa)
    out["t2_dc_eq_over_repc"] = st["c16"] / st["Dc"]
    # the sizes whose CHOSEN-closure levels both printed entries of the second row match within cfg.window_misfit
    d_read = M.num(cfg.row2_um)

    def misfit(d_um):
        return max(abs(M.E_of(d_um * 1e-6, 0.99, st) / cal[("0.99", 1)] - 1.0),
                   abs(M.E_of(d_um * 1e-6, 1.22, st) / cal[("1.22", 1)] - 1.0))

    out["t2_misfit_455_pct"] = 100.0 * misfit(d_read)
    out["t2_window_misfit_pct"] = 100.0 * cfg.window_misfit
    try:
        out["t2_window_lo_um"] = M.unique_root(lambda d: misfit(d) - cfg.window_misfit, 30.0, d_read, n_scan=300)
        out["t2_window_hi_um"] = M.unique_root(lambda d: misfit(d) - cfg.window_misfit, d_read, 90.0, n_scan=300)
    except ValueError:
        out["t2_window_lo_um"] = out["t2_window_hi_um"] = math.nan
    return out


# ---------------------------------------------------------------- R3 shape of the correlation
def r3_shape(PR, cfg=C0):
    """The small-size limit, the maximum in d_p, the velocity exponent and Geldart's form for contrast."""
    pr = printed(PR, cfg)
    st = state(pr, cfg)
    out = {}
    out["C_slope_dp_1um"] = M.slope_dp(1e-6, 0.99, st)
    out["v_slope_fd_gap"] = abs(out["C_slope_dp_1um"] - M.log_slope_fd(lambda d: M.E_of(d, 0.99, st), 1e-6, cfg.fd_h))
    out["C_E_1um"], out["C_E_10um"] = M.E_of(1e-6, 0.99, st), M.E_of(10e-6, 0.99, st)
    for U0 in (0.99, 1.22):
        tag = str(U0).replace(".", "p")
        # whole window: from 1 um to the size whose U_ts reaches 0.999 U0 (log scan, exactly one root)
        dcut = M.unique_root(lambda d: M.terminal_velocity(d, st) - 0.999 * U0, 1e-6, 3.4e-3, log=True)
        try:
            dmax = M.unique_root(lambda d: M.slope_dp(d, U0, st), 1e-6, dcut, n_scan=400, log=True)
        except ValueError:          # no maximum on the whole window (shown by the root scan): nothing to report
            for k in ("C_dpmax_um", "C_Emax", "C_dstar_at_dpmax", "C_ut_over_U0_at_dpmax"):
                out[f"{k}_{tag}"] = math.nan
            out[f"_branch_at_dpmax_{tag}"] = 0
            continue
        out[f"C_dpmax_um_{tag}"] = dmax * 1e6
        out[f"C_Emax_{tag}"] = M.E_of(dmax, U0, st)
        out[f"C_dstar_at_dpmax_{tag}"] = M.dstar(dmax, st)
        out[f"C_ut_over_U0_at_dpmax_{tag}"] = M.terminal_velocity(dmax, st) / U0
        out[f"_branch_at_dpmax_{tag}"] = M.correlation(dmax, U0, st)["branch"]
    dp30 = 30e-6
    ut30 = M.terminal_velocity(dp30, st)
    u_repc = ut30 + st["c16"] / st["Dc"] * st["mu"] / (st["rho_g"] * dp30)
    nfun = lambda U0: M.velocity_exponent(dp30, U0, st, ut=ut30)
    for target in (6.0, 4.0):
        U = M.unique_root(lambda u: nfun(u) - target, ut30 * 1.001, u_repc * (1 - 1e-4), n_scan=200, log=True)
        out[f"C_U0_n{int(target)}_30um"] = U
        out[f"C_U0_over_ut_n{int(target)}_30um"] = U / ut30
    out["k10_n6_dev"] = abs(out["C_U0_over_ut_n6_30um"] - 4.0 / 3.0)
    out["C_U0_at_repc_30um"] = u_repc
    out["C_n_below_repc_30um"] = nfun(u_repc * (1 - 1e-4))
    out["C_n_above_repc_30um"] = nfun(u_repc * (1 + 1e-4))
    out["C_n_jump_ratio_30um"] = out["C_n_below_repc_30um"] / out["C_n_above_repc_30um"]
    out["C_n_at_10_m_s_30um"] = nfun(10.0)
    grid = np.linspace(ut30 * 1.5, u_repc * (1 - 1e-4), 400)
    nv = np.array([nfun(u) for u in grid])
    out["_n_decreasing"] = int(np.sum(np.diff(nv) < 0))
    out["C_n_min_branch14_30um"] = float(nv.min())
    # n above Re_pc stays below one up to the range's 10 m/s (largest value on a scan)
    g15 = np.geomspace(u_repc * (1 + 1e-4), 10.0, 200)
    out["C_n_max_branch15_30um"] = max(nfun(u) for u in g15)
    dps = t2_sizes(pr, cfg)
    out["C_geldart_T"] = M.geldart(dp30, 0.99, st)
    out["C_geldart_limit_dp0_0p99"] = st["geld_c"] * st["rho_g"] * 0.99
    for u in ("0.99", "1.22"):
        for i, dp in enumerate(dps):
            out[f"C_geldart_{u.replace('.', 'p')}_row{i}"] = M.geldart(dp, float(u), st)
    out["C_geldart_ratio_rho_e_singular_fines"] = 1.0 / st["geld_c"]
    # the alternative gas: every gas-dependent verdict of this study, rerun
    sa = state(pr, cfg, "alt")
    ut30a = M.terminal_velocity(dp30, sa)
    u_repc_a = ut30a + sa["c16"] / sa["Dc"] * sa["mu"] / (sa["rho_g"] * dp30)
    nfa = lambda U0: M.velocity_exponent(dp30, U0, sa, ut=ut30a)
    out["C_n_jump_ratio_30um_alt"] = nfa(u_repc_a * (1 - 1e-4)) / nfa(u_repc_a * (1 + 1e-4))
    out["C_n_min_branch14_30um_alt"] = min(nfa(u) for u in np.linspace(ut30a * 1.5, u_repc_a * (1 - 1e-4), 400))
    out["C_n_max_branch15_30um_alt"] = max(nfa(u) for u in np.geomspace(u_repc_a * (1 + 1e-4), 10.0, 200))
    try:
        dcut_a = M.unique_root(lambda d: M.terminal_velocity(d, sa) - 0.999 * 0.99, 1e-6, 3.4e-3, log=True)
        out["C_dpmax_um_0p99_alt"] = M.unique_root(lambda d: M.slope_dp(d, 0.99, sa), 1e-6, dcut_a, n_scan=400,
                                                   log=True) * 1e6
    except ValueError:
        out["C_dpmax_um_0p99_alt"] = math.nan
    out["_nfun"], out["_ut30"] = nfun, ut30
    return out


# ---------------------------------------------------------------- R4 freeboard profile and TDH
def r4_tdh(PR, cfg=C0):
    """TDH rules as identities of eq 18, at the printed decay constants and the CHOSEN illustration r."""
    pr = printed(PR, cfg)
    a4 = M.num(pr["CONST"]["a_recommended"])
    r1 = r1_audit(PR, cfg)
    out = {"H_per_decade_a4": math.log(10.0) / a4}
    r = cfg.r_illus
    for name, a in (("2p2", r1["_a_run_min"]), ("3p5", r1["_a_avg_min"]), ("4p0", a4), ("6p4", r1["_a_avg_max"]),
                    ("6p6", r1["_a_run_max"])):
        out[f"H_tdh_wc_r1e3_a{name}"] = M.tdh_wen_chen(r, a, cfg.f_wc)
    out["H_tdh_ts_r1e3_a4"] = M.tdh_tanaka(r, a4, cfg.f_ts)
    out["H_tdh_diff_r1e3_a4"] = out["H_tdh_wc_r1e3_a4p0"] - out["H_tdh_ts_r1e3_a4"]
    out["v4_diff_closed_gap"] = abs(out["H_tdh_diff_r1e3_a4"] - math.log((cfg.f_ts * r - 1.0) / cfg.f_wc) / a4)
    out["H_ts_exists_above_ratio"] = 1.0 / cfg.f_ts
    out["H_ts_shorter_above_ratio"] = (1.0 + cfg.f_wc) / cfg.f_ts
    out["H_tdh_wc_r1e2_a4"] = M.tdh_wen_chen(100.0, a4, cfg.f_wc)
    out["H_tdh_ts_r100p5_a4"] = M.tdh_tanaka(100.5, a4, cfg.f_ts)
    out["H_tdh_wc_r100p5_a4"] = M.tdh_wen_chen(100.5, a4, cfg.f_wc)
    out["H_tdh_wc_f1e-3_r1e3_a4"] = M.tdh_wen_chen(r, a4, 1e-3)
    out["H_tdh_wc_f1e-1_r1e3_a4"] = M.tdh_wen_chen(r, a4, 1e-1)
    # K11 on the CHOSEN set of r: WC - TS > 0 means the Tanaka-Shinohara height is the shorter
    out["_k11_diffs"] = [M.tdh_wen_chen(x, a4, cfg.f_wc) - M.tdh_tanaka(x, a4, cfg.f_ts) for x in R_SET]
    out["k11_n_ts_shorter"] = sum(d > 0 for d in out["_k11_diffs"])
    out["k11_n_no_ts"] = sum(math.isnan(M.tdh_tanaka(x, a4, cfg.f_ts)) for x in R_NONE)
    # second route: roots of eq 18 itself
    ar = a4 * cfg.a_root_scale
    h_wc = M.unique_root(lambda h: M.eq18_over_finf(h, r, ar) - (1.0 + cfg.f_wc), 0.0, 200.0, n_scan=400)
    h_ts = M.unique_root(lambda h: M.eq18_over_finf(h, r, ar) - cfg.f_ts * r, 0.0, 200.0, n_scan=400)
    out["H_tdh_wc_r1e3_a4_root"], out["H_tdh_ts_r1e3_a4_root"] = h_wc, h_ts
    out["v4_root_gap"] = max(abs(h_wc - out["H_tdh_wc_r1e3_a4p0"]), abs(h_ts - out["H_tdh_ts_r1e3_a4"]))
    out["_a4"] = a4
    return out


# ---------------------------------------------------------------- R5 batch elutriation
def batch_setup(PR, cfg=C0, gas="chosen"):
    """E of the four fines cuts (0.99 m/s, coarse cut E = 0) and the initial weight fractions."""
    pr = printed(PR, cfg)
    st = state(pr, cfg, gas)
    E = np.array([M.E_of(d, 0.99, st) for d in t2_sizes(pr, cfg)] + [0.0])
    f = cfg.fines_fraction
    return E, np.array([f / 4] * 4 + [1.0 - f])


def ladder_level(E, w0, n, cfg):
    """One level of the pymrm ladder: dt = THETA_END/n, marched past theta90 of the fines (to 1.1 times eq 2's
    value, an upper bound since W <= W0); values at THETA_END and theta90."""
    model = M.BatchElutriation(E * cfg.e_scale_pymrm, w0, theta_s=cfg.theta_s, outflow_explicit=cfg.outflow_explicit)
    theta_run = max(1.1 * M.fines90(E, w0)[0], 1.1 * THETA_END)
    run = model.march(THETA_END / n, math.ceil(n * theta_run / THETA_END))
    w = run["w"][n]
    q = {f"w{i}": w[i] for i in range(5)}
    q["W"], q["mout"] = w.sum(), run["mout"][n]
    frac = run["w"][:, :4].sum(axis=1) / w0[:4].sum()
    spl = CubicSpline(run["theta"], frac)
    q["theta90"] = M.unique_root(lambda t: float(spl(t)) - 0.1, run["theta"][1], run["theta"][-1], n_scan=200)
    return q, run


def r5_batch(PR, cfg=C0):
    """Exact batch (tau substitution), eq 2, Radau, and the pymrm backward-Euler ladder with its rules."""
    out = {}
    E, w0 = batch_setup(PR, cfg)
    for i in range(4):
        out[f"B_E_cut{i}"] = E[i]
    tau90, th90 = M.fines90(E, w0)
    out["B_tau_fines90"], out["B_theta_fines90_exact"], out["B_theta_fines90_eq2"] = tau90, th90, tau90
    out["B_ratio_fines90_eq2_over_exact"] = tau90 / th90
    out["B_t_fines90_s_W0A500"] = th90 * cfg.w0a
    th = []
    for i in range(4):
        t = math.log(10.0) / E[i]
        out[f"B_theta90_cut{i}_exact"], out[f"B_theta90_cut{i}_eq2"] = M.theta_of_tau(t, E, w0), t
        th.append(out[f"B_theta90_cut{i}_exact"])
    out["_theta90_order"] = list(np.argsort(th))
    out["k13_margin"] = E[1] / E[0] - 1.0
    out["k13_first_cut"] = int(np.argmin(th))
    tau_e, w_e = M.batch_exact(E, w0, THETA_END)
    out["B_tau_at_theta025"] = tau_e
    for i in range(5):
        out[f"B_w_cut{i}_theta025"] = w_e[i]
    out["B_wtot_theta025"] = w_e.sum()
    out["B_fines_left_theta025_eq2"] = M.fines_left(THETA_END, E, w0)
    out["B_fines_left_theta025_exact"] = M.fines_left(tau_e, E, w0)
    wr = M.radau_route(E * cfg.e_scale_radau, w0, THETA_END)
    out["B_radau_wtot_theta025"], out["B_radau_w_cut0_theta025"] = wr.sum(), wr[0]
    out["v4_radau_gap"] = float(np.max(np.abs(wr / w_e - 1.0)[:4]))
    Ea, _ = batch_setup(PR, cfg, "alt")
    ta, tha = M.fines90(Ea, w0)
    out["B_alt_tau_fines90"], out["B_alt_theta_fines90_exact"], out["B_alt_theta_fines90_eq2"] = ta, tha, ta
    out["B_alt_ratio_fines90_eq2_over_exact"] = ta / tha
    out["B_alt_ratio_E1_over_E0"], out["B_ratio_E1_over_E0"] = Ea[1] / Ea[0], E[1] / E[0]
    # the same ratio with the second size as printed (65.5 um) and with a second bed of few fines
    pr_ = printed(PR, cfg)
    E6, w6 = batch_setup(PR, replace(cfg, row2_um=pr_["T2"][("0.99", 1)][0]))
    t6, th6 = M.fines90(E6, w6)
    out["B_ratio_fines90_eq2_over_exact_655"] = t6 / th6
    El, wl = batch_setup(PR, replace(cfg, fines_fraction=cfg.fines_fraction_low))
    tl, thl = M.fines90(El, wl)
    out["B_ratio_fines90_eq2_over_exact_low_fines"] = tl / thl
    out["B_fines_fraction_low"] = cfg.fines_fraction_low
    out["k13_margin_alt"] = Ea[1] / Ea[0] - 1.0
    # pymrm ladder (V1-V3)
    levels, comps, nit = [], [], 0
    for n in cfg.ladder:
        q, run = ladder_level(E, w0, n, cfg)
        levels.append(q)
        comps.append(run["companion"])
        nit = max(nit, run["nit"])
    exact = {f"w{i}": w_e[i] for i in range(5)}
    exact.update(W=w_e.sum(), mout=1.0 - w_e.sum(), theta90=th90)
    orders, gaps, rich = [], [], {}
    for k in ("w0", "w1", "w2", "w3", "W", "mout", "theta90"):
        oo = observed_orders(lambda n, k=k: levels[cfg.ladder.index(n)][k], cfg.ladder)
        o = np.asarray(oo["orders"], float)
        orders.append((k, float(o.min()), float(o.max())))
        v = [lv[k] for lv in levels]
        r_a, r_b = 2 * v[-2] - v[-3], 2 * v[-1] - v[-2]       # first-order Richardson on the last two pairs
        tol = max(3.0 * abs(r_b - r_a), 1e-9 * abs(exact[k]))
        rich[k] = r_b
        gaps.append((k, abs(r_b - exact[k]), tol))
    out["v1_order_min"] = min(o[1] for o in orders)
    out["v1_order_max"] = max(o[2] for o in orders)
    out["v2_gap_over_tol"] = max(g / t for _, g, t in gaps)
    out["v3_companion"] = max(comps)
    out["B_be_err_cut0"] = [lv["w0"] - w_e[0] for lv in levels]
    out["r5_W_rich"], out["r5_theta90_rich"] = rich["W"], rich["theta90"]
    out["r5_theta90_ratio_rich"] = tau90 / rich["theta90"]
    out["_orders"], out["_gaps"], out["_levels"], out["_nit"] = orders, gaps, levels, nit
    out["_E"], out["_w0"], out["_w_e"] = E, w0, w_e
    return out


# ---------------------------------------------------------------- the check table
def check_rows(PR):
    """Every row of data/check_values.csv from the page's functions."""
    cv = {}
    r1, r2, r3, r4, r5 = r1_audit(PR), r2_table2(PR), r3_shape(PR), r4_tdh(PR), r5_batch(PR)
    for d in (r1, r2, r3, r4, r5):
        cv.update({k: v for k, v in d.items() if not k.startswith("_") and isinstance(v, (int, float))})
    pr = printed(PR, C0)
    st = state(pr, C0)
    t = M.correlation(30e-6, 0.99, st)
    cv["T_dstar"] = M.dstar(30e-6, st)
    cv["T_vt_star"] = M.vt_star(st["GR"], cv["T_dstar"])
    for k in ("ut", "du", "rep", "repc", "Z", "lam", "x", "one_m_eps", "eps", "E"):
        cv[f"T_{k}"] = t[k]
    cv["T_E_dilute"] = M.E_of(30e-6, 0.99, st, dilute=True)
    cv["C_slope_dp_1um_dilute_limit"] = 0.5
    cv["C_U0_over_ut_n6_dilute"], cv["C_U0_over_ut_n4_dilute"] = 4.0 / 3.0, 1.6
    cv["H_tdh_diff_closed_r1e3_a4"] = math.log((C0.f_ts * C0.r_illus - 1.0) / C0.f_wc) / r4["_a4"]
    for n, e in zip(LADDER, r5["B_be_err_cut0"]):
        cv[f"B_be_err_cut0_N{n}"] = e
    e = r5["B_be_err_cut0"]
    for k in range(3):
        cv[f"B_be_order_cut0_{k}"] = math.log(e[k] / e[k + 1]) / math.log(2.0)
    # break-row planning values, from the same functions under the defect
    cv["K_t1_mean_bachovchin_divisor_nm1"] = r1_audit(PR, replace(C0, mean_divisor_offset=1))["t1_mean_bachovchin"]
    cv["K_repc_coeff_c15_13p3"] = r1_audit(PR, replace(C0, misread=(("CONST:eq15_coefficient", "13.3"),)))["repc_coeff_from_14_15"]
    cv["K_elast_cal_row1_6p05_0p99"] = r2_table2(PR, replace(C0, misread=(("T2:0.99:1:cal", "6.05"),)))["t2_elast_655_635_0p99"]
    cv["K_elast_cal_row1_9p40_1p22"] = r2_table2(PR, replace(C0, misread=(("T2:1.22:1:cal", "9.40"),)))["t2_elast_655_635_1p22"]
    cv["K_R30_with_9p40"] = 9.40 / M.num(pr["T2"][("0.99", 0)][2])
    cv["K_sup_E30_122_Dc0p52"] = r2_table2(PR, replace(C0, dc_sup=0.52))["t2_sup_E30_122"]
    cv["K_eq6_coeff_rhog_1p20"] = r1_audit(PR, replace(C0, rho_g=1.20))["eq6_coeff_box"]
    cv["K_slope_dp_1um_p14_m2"] = M.slope_dp(1e-6, 0.99, dict(st, p14=-2.0))
    sb = state(pr, replace(C0, eq15_from_eq14=True))
    cv["K_n_jump_p15_m1p5"] = r3["C_n_below_repc_30um"] / M.velocity_exponent(30e-6, r3["C_U0_at_repc_30um"] * (1 + 1e-4), sb, ut=r3["_ut30"])
    cv["K_ts_vs_wc_threshold_wc_f1"] = r4_tdh(PR, replace(C0, f_wc=1.0))["H_ts_shorter_above_ratio"]
    E5, w5 = batch_setup(PR, replace(C0, fines_fraction=0.05))
    t5, th5 = M.fines90(E5, w5)
    cv["K_ratio_fines90_5pct_fines"] = t5 / th5
    cv["K_E455_over_E30_p14_m2p5"] = r5_batch_E_ratio(PR, replace(C0, p14=-2.5))
    E, w0, w_e = r5["_E"], r5["_w0"], r5["_w_e"]
    ecn = [ladder_level(E, w0, n, replace(C0, theta_s=0.5))[0]["w0"] - w_e[0] for n in (50, 100, 200)]
    cv["K_cn_order_cut0"] = math.log(ecn[1] / ecn[2]) / math.log(2.0)
    cv["K_be_E1p01_gap_cut0_N400"] = ladder_level(E, w0, 400, replace(C0, e_scale_pymrm=1.01))[0]["w0"] - w_e[0]
    return cv


def r5_batch_E_ratio(PR, cfg):
    """E(45.5 um)/E(30 um) at 0.99 m/s under ``cfg``."""
    E, _ = batch_setup(PR, cfg)
    return E[1] / E[0]

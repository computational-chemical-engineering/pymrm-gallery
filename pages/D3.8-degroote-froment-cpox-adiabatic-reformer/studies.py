"""The page's studies R1-R5 for D3.8, each a function of a configuration.

Every number the page states comes out of one of these functions, so a break
row is one call with one field of ``Cfg`` changed (refresh checklist rules 9,
10, 34). The functions return two dicts: ``cv`` holds the quantities that have
an independent check value (``data/check_values.csv``, same names) and ``M``
the page's claim values. No data loading and no plotting: the page hands in
the thermochemistry (``model.Thermo``), the printed tables (``model.Printed``)
and C2.1's Xu-Froment parameters.
"""

from dataclasses import dataclass, replace

import numpy as np

from pymrm.checks import find_roots, observed_orders

from model import (CAPS, K_xf, PlugFlow, Printed, adiabatic_equilibrium, carbon_activity, corners, half,
                   march, one_root, operator_residual, outlet, R, q_ratio, quotients, radau, repairs,
                   spline_peak, surplus, T_ad_eq_nested, T_H, NM3)

VERDICT = ("VDR_f1", "VDR_f2", "VDR_f4", "BV_f1", "BV_f2", "BV_f3", "BV_f4", "VDR_f5")   # VDR f3 left out (M1)


@dataclass(frozen=True)
class Cfg:
    """Every choice a break row can change (defaults: the page's baseline)."""
    T0: float = 808.0                    # K, Table 5 feed temperature
    cbal_feed_co2: bool = True           # R1: the CO2 fed counts as carbon in
    F_CH4_basis: float = None            # R1: Nm3/h methane basis for x_CO from F_CO (None: F_t0 y0_CH4)
    T_out_shift: float = 0.0             # R2: K added to every printed outlet temperature
    wgs_b2: float = -4.036               # R2: intercept of C2.1's WGS correlation
    include_printed_VDR_f3: bool = False  # R2: VDR f3 as printed in the common b2 interval
    outlets: str = "printed"             # R3: "printed" or "synthetic_phi" (E6 outlets, sensible enthalpies x 1.40)
    cp_factor_newton: float = 1.0        # R4: sensible-enthalpy factor in the newton route only
    K_scale: float = 1.0                 # R4: factor on both JANAF constants (the authors' set kept)
    energy_form: str = "H"               # R5: "H" (algebraic enthalpy row) or "T" (printed T-form)
    n_red_vdr: int = 12                  # R5: reduction exponent of the VDR runs
    scales: tuple = (0.066, 0.3, 0.66, 1.0, 6.6)   # R5: combustion-rate factors of the sweep
    quadrature: str = "upwind"           # R5: "upwind" (first order) or "trapezoid"
    eta1_fv: float = 0.05                # R5: eta1 in the finite-volume route only
    ladder: tuple = (1600, 3200, 6400, 12800)   # R5 FV ladder, CHOSEN: coarser levels carry large first-order errors at the inlet front
    cases: tuple = ("VDR", "BV")          # R5: base cases the FV ladder runs (a break row may run one)
    check_ladder: tuple = (1600, 3200, 6400)    # R5: FV cross-check ladder at the fastest sweep scale
    coarse_levels: tuple = (200, 800)    # R5: coarse FV levels of the BV hottest cell (first-order truncation)
    probe_scale: float = 0.3             # R5: scale of the BV no-peak statement
    disclose_scale: float = 13.2         # R5: scale beyond the sweep where the VDR over BV margin is reported
    E1_probe: float = 60.0e3             # R5: activation energy of the no-peak probe at scale 1 (rate matched at T0)
    slow_scale: float = 0.0066           # R5: scale that puts the VDR peak near the printed position
    outlet_scale: float = 0.03           # R5: scale that puts the BV outlet near the printed temperature
    flip_lo: float = 0.3                 # R5: bracket of the scale where the BV excess reaches flip_excess
    flip_hi: float = 0.66
    flip_excess: float = 10.0            # K, the plan's threshold of a BV peak above its outlet
    E1: float = 90.0e3                   # R5: combustion activation energy (J/mol), CHOSEN
    beta: float = 10.0                   # R5: grid stretching
    beta_step: float = 0.0               # R5: beta added per ladder level (a non-nested ladder, break-row knob)
    coarse_scale: float = 1.0            # R5: combustion-rate factor of the coarse-level runs
    peak_rule: str = "spline"            # R5: "spline" (rule N4) or "argmax" (the hottest cell, a read-off)
    h2co_F_rounding: bool = True         # R1: the H2/CO allowance includes the rounding of F_H2 and F_CO
    T2_basis: str = "wet"                # R1: Table 2 mole fractions on the wet basis ("dry" drops H2O)
    air_nitrogen: bool = True            # R2, R3: the air columns of Table 7 carry the nitrogen of the air
    override: tuple = ()                 # ((table, column, quantity), string) read in place of the print


def apply(pr, cfg):
    """The printed tables with ``cfg.override`` read in place of the printed strings (a misread)."""
    if not cfg.override:
        return pr
    new = object.__new__(Printed)
    new.v = dict(pr.v)
    for key, val in cfg.override:
        new.v[key] = val
    return new


def air_O2_fraction(pr, pB):
    """O2 fraction of the air of Table 7's feed B: the partial pressures of feed 2 at the total ``pB`` (bar)."""
    pt2 = pr.f("T6", "2", "p_t0")
    y2 = {k: pr.f("T5", "2", "y_" + k) for k in ("CH4", "O2", "H2")}
    return y2["O2"] * pt2 / pB / (1 - y2["CH4"] * pt2 / pB - y2["H2"] * pt2 / pB)


# ----------------------------------------------------------------- R1: audit of the printed tables
def r1_audit(pr, cfg=Cfg()):
    cv, M = {}, {}
    pr = apply(pr, cfg)
    T2basis = pr.f("T2", "VDR", "F_CH4_0")
    cv["A_25atm_in_bar"] = 25 * 1.01325
    FCH4 = {f: pr.F_CH4(f) for f in "12345"}
    for f in "12345":
        cv[f"A_F_CH4_0_feed{f}_Nm3h"] = FCH4[f]
        cv[f"A_F_CH4_0_feed{f}_over_3483"] = FCH4[f] / T2basis
    basis = {f: (FCH4[f] if cfg.F_CH4_basis is None else cfg.F_CH4_basis) for f in "12345"}
    # feed B: the partial pressures of feed 2 at 61.423 bar give the O2 fraction of the air
    sB = pr.s("T7", "B", "p_t0")

    def air(pB):
        return air_O2_fraction(pr, pB)
    cv["A_feedB_air_O2_fraction"] = air(float(sB))
    cv["A_feedB_air_O2_fraction_corner_lo"], cv["A_feedB_air_O2_fraction_corner_hi"] = corners(
        air, [float(sB)], [half(sB)])
    cnt = {"cbal": [], "xco": [], "h2co": []}
    for t, c, lab in pr.COLS:
        v, _, _ = pr.column(t, c)
        r = pr.feed_ratios(c)
        n, coke, dO = outlet(r, *v[:5])
        rc = r["CO2"] if cfg.cbal_feed_co2 else 0.0
        cbal = (n["CH4"] + n["CO"] + n["CO2"] - (r["CO2"] - rc)) / (1 + rc) * 100
        sc = pr.s(t, c, "C_bal")
        cv[f"A_{lab}_Cbal_recomputed"] = cbal
        allow_cb = sum(half(pr.s(t, c, q)) for q in ("x_CH4", "x_CO", "x_CO2")) / (1 + rc) + half(sc)
        cnt["cbal"].append(allow_cb - abs(cbal - float(sc)))       # >= 0: within the allowance
        cv[f"A_{lab}_coke_per_CH4"] = coke
        if abs(dO) > 1e-12:
            cv[f"A_{lab}_O_balance_residual_per_CH4"] = dO
        xco_F = pr.f(t, c, "F_CO") / basis[c] * 100
        cv[f"A_{lab}_xCO_from_FCO_pct"] = xco_F if cfg.F_CH4_basis is None else pr.f(t, c, "F_CO") / FCH4[c] * 100
        allow = half(pr.s(t, c, "x_CO")) + 0.5 / basis[c] * 100
        cnt["xco"].append(allow - abs(v[2] - xco_F))
        rf = pr.f(t, c, "F_H2") / pr.f(t, c, "F_CO")
        allow2 = half(pr.s(t, c, "H2_CO")) + (rf * (0.5 / pr.f(t, c, "F_H2") + 0.5 / pr.f(t, c, "F_CO"))
                                              if cfg.h2co_F_rounding else 0.0)
        cnt["h2co"].append(allow2 - abs(v[4] - rf))
        if lab == "VDR_f3":
            cv["A_VDR_f3_Cbal_minus_printed_halfunits"] = (cbal - float(sc)) / half(sc)
            cv["A_VDR_f3_xCO_minus_FCO_over_allowance"] = (v[2] - xco_F) / allow
            M["r1_VDR_f3_cbal_halfunits"] = abs(cv["A_VDR_f3_Cbal_minus_printed_halfunits"])
            M["r1_VDR_f3_xco_allowances"] = abs(cv["A_VDR_f3_xCO_minus_FCO_over_allowance"])
    for k, gaps in cnt.items():
        cv[f"A_count_{k}_within_halfunits_of_9"] = int(sum(g >= -1e-12 for g in gaps))
        M[f"r1_n_{k}"] = cv[f"A_count_{k}_within_halfunits_of_9"]
        M[f"r1_n_{k}__margin"] = float(min(abs(g) for g in gaps))
    # VDR feed 3 with x_CO from its own F_CO (the second printed copy)
    v3, _, _ = pr.column("T3", "3")
    r3 = pr.feed_ratios("3")
    xco3F = pr.f("T3", "3", "F_CO") / FCH4["3"] * 100
    n3, _, dO3 = outlet(r3, v3[0], v3[1], xco3F, v3[3], v3[4])
    cv["A_VDR_f3_FCOreading_Cbal"] = (n3["CH4"] + n3["CO"] + n3["CO2"]) / (1 + r3["CO2"]) * 100
    cv["A_VDR_f3_FCOreading_O_balance_residual"] = dO3
    # Table 2 industrial column: H/C of the printed gas at its rounding corners
    ind = [pr.s("T2", "industrial", "y_" + k) for k in ("CH4", "H2", "H2O", "CO", "CO2")]

    def hc(a, b, c, d, e):
        return (4 * a + 2 * b + 2 * c) / (a + d + e)
    cv["A_T2_industrial_H_over_C"] = hc(*[float(x) for x in ind])
    cv["A_T2_industrial_H_over_C_corner_hi"] = corners(hc, [float(x) for x in ind], [half(x) for x in ind])[1]
    cv["A_feed_H_over_C"] = 4 + 2 * pr.f("T2", "industrial", "H2O_CH4")
    # Table 2 model columns from Tables 3/4 feed 1
    hit, cells, gaps = 0, 0, []
    for col, (t, c) in (("VDR", ("T3", "1")), ("BV", ("T4", "1"))):
        v, _, _ = pr.column(t, c)
        n, _, _ = outlet(pr.feed_ratios(c), *v[:5])
        if cfg.T2_basis == "dry":
            Nd = sum(x for k, x in n.items() if k != "H2O")
            y = {k: x / Nd for k, x in n.items()}
        else:
            _, _, y = quotients(n, 1.0)
        for sp in ("CH4", "H2", "CO", "CO2", "H2O"):
            s_ = pr.s("T2", col, "y_" + sp)
            cv[f"A_T2_{col}_y{sp}_from_T34"] = y[sp]
            gaps.append(half(s_) - abs(y[sp] - float(s_)))
            hit += gaps[-1] >= -1e-12
            cells += 1
    cv["A_T2_model_y_within_halfunit_count"], cv["A_T2_model_y_cells"] = hit, cells
    M["r1_n_T2_cells"] = hit
    M["r1_n_T2_cells__margin"] = float(min(abs(g) for g in gaps))
    M["r1_F_CH4_over_3483"] = cv["A_F_CH4_0_feed1_over_3483"]
    M["r1_air_O2_pct"] = 100 * cv["A_feedB_air_O2_fraction"]
    M["r1_industrial_HC_corner_hi"] = cv["A_T2_industrial_H_over_C_corner_hi"]
    return cv, M


# ----------------------------------------------------------------- equilibrium constants
def k_constants(th, pr):
    cv = {}
    TN = sorted({int(pr.s(t, c, "T_out")) for t, c, _ in pr.COLS} | {808, int(pr.s("T2", "industrial", "T_out"))})
    for T in TN:
        ks, kw = th.K_janaf(T)
        cv[f"K_SMR_janafA_{T}K_bar2"], cv[f"K_WGS_janafA_{T}K"] = ks, kw
        cv[f"K_SMR_janafB_over_A_{T}K"] = np.exp(th.lnK_B("SMR", T) - th.lnK_A("SMR", T))
        cv[f"K_WGS_janafB_over_A_{T}K"] = np.exp(th.lnK_B("WGS", T) - th.lnK_A("WGS", T))
        x1, x2 = K_xf(T)
        cv[f"K_SMR_xf_over_janaf_{T}K"], cv[f"K_WGS_xf_over_janaf_{T}K"] = x1 / ks, x2 / kw
    cv["K_dH_SMR_298_kJ"] = th.dH298("SMR")
    cv["K_dH_WGS_298_kJ"] = th.dH298("WGS")
    cv["K_dH_COMB_298_kJ"] = th.dH298("COMB")
    cv["K_dH_COMB_298_kJ_routeB"] = th.dH298("COMB", route="B")
    cv["K_dHvap_298_kJ_janaf"] = th.jt["H2O"][0][2] - th.jt["H2O_liquid"][0][2]
    return cv


# ----------------------------------------------------------------- R2: equilibrium fingerprint
def r2_fingerprint(th, pr, cfg=Cfg()):
    cv, M = {}, {}
    pr = apply(pr, cfg)
    b2c, lo_c, hi_c = {}, {}, {}
    for t, c, lab in pr.COLS:
        cen, hal, _ = pr.column(t, c)
        r = pr.feed_ratios(c)
        for which in ("smr_janaf", "wgs_janaf", "smr_xf", "wgs_xf", "b2"):
            def f(*a, w=which):
                return q_ratio(th, r, w, *a, T_shift=cfg.T_out_shift, b2=cfg.wgs_b2)
            cv[f"Q_{lab}_{which}"] = f(*cen)
            cv[f"Q_{lab}_{which}_lo"], cv[f"Q_{lab}_{which}_hi"] = corners(f, cen, hal, CAPS)
        b2c[lab], lo_c[lab], hi_c[lab] = cv[f"Q_{lab}_b2"], cv[f"Q_{lab}_b2_lo"], cv[f"Q_{lab}_b2_hi"]
        if lab == "VDR_f3":
            cen2 = list(cen)
            cen2[2] = pr.f(t, c, "F_CO") / pr.F_CH4(c) * 100
            for which in ("smr_xf", "wgs_xf", "smr_janaf"):
                cv[f"Q_{lab}_FCOreading_{which}"] = q_ratio(th, r, which, *cen2, T_shift=cfg.T_out_shift,
                                                            b2=cfg.wgs_b2)
    labs = VERDICT + (("VDR_f3",) if cfg.include_printed_VDR_f3 else ())
    b2v = [b2c[k] for k in VERDICT]
    cv["Q_b2_mean_8cols"] = float(np.mean(b2v))
    cv["Q_b2_common_interval_lo"] = max(lo_c[k] for k in labs)
    cv["Q_b2_common_interval_hi"] = min(hi_c[k] for k in labs)
    cv["Q_b2_spread_8cols"] = float(np.max(b2v) - np.min(b2v))
    cv["Q_wgs_factor_b2_mean_vs_c21"] = float(np.exp(np.mean(b2v) + 4.036))
    # K2: SMR quotient over C2.1's K1, corner intervals within 0.005 of 1; over JANAF, upper ends <= 0.985
    M["r2_smr_xf_dist_max"] = max(min(abs(cv[f"Q_{k}_smr_xf_lo"] - 1), abs(cv[f"Q_{k}_smr_xf_hi"] - 1))
                              if not (cv[f"Q_{k}_smr_xf_lo"] <= 1 <= cv[f"Q_{k}_smr_xf_hi"]) else 0.0
                              for k in VERDICT)
    M["r2_n_smr_corner_has_1"] = int(sum(cv[f"Q_{k}_smr_xf_lo"] <= 1 <= cv[f"Q_{k}_smr_xf_hi"] for k in VERDICT))
    M["r2_smr_janaf_hi_max"] = max(cv[f"Q_{k}_smr_janaf_hi"] for k in VERDICT)
    M["r2_smr_janaf_min"] = min(cv[f"Q_{k}_smr_janaf"] for k in VERDICT)
    M["r2_smr_janaf_max"] = max(cv[f"Q_{k}_smr_janaf"] for k in VERDICT)
    # K3: WGS quotient over C2.1's K2 inside [0.960, 0.985]; one b2 fits all
    M["r2_wgs_xf_lo_min"] = min(cv[f"Q_{k}_wgs_xf_lo"] for k in VERDICT)
    M["r2_wgs_xf_hi_max"] = max(cv[f"Q_{k}_wgs_xf_hi"] for k in VERDICT)
    M["r2_wgs_xf_min"] = min(cv[f"Q_{k}_wgs_xf"] for k in VERDICT)
    M["r2_wgs_xf_max"] = max(cv[f"Q_{k}_wgs_xf"] for k in VERDICT)
    M["r2_b2_interval_width"] = cv["Q_b2_common_interval_hi"] - cv["Q_b2_common_interval_lo"]
    M["r2_b2_interval_lo"] = cv["Q_b2_common_interval_lo"]
    M["r2_b2_interval_hi"] = cv["Q_b2_common_interval_hi"]
    M["r2_b2_gap_to_c21"] = -4.036 - cv["Q_b2_common_interval_hi"]
    M["r2_b2_mean"] = cv["Q_b2_mean_8cols"]
    Tv = [pr.f(t, c, "T_out") + cfg.T_out_shift for t, c, lab in pr.COLS if lab in VERDICT]
    for tag, T in (("Tlo", min(Tv)), ("Thi", max(Tv))):
        kx, kj = K_xf(T), th.K_janaf(T)
        M[f"r2_K1_ratio_{tag}"], M[f"r2_K2_ratio_{tag}"] = kx[0] / kj[0], kx[1] / kj[1]
    M["r2_VDR_f3_FCO_smr_xf"] = cv["Q_VDR_f3_FCOreading_smr_xf"]
    M["r2_VDR_f3_FCO_wgs_xf"] = cv["Q_VDR_f3_FCOreading_wgs_xf"]
    return cv, M


def air_columns(th, pr, b2_interval, cfg=Cfg()):
    """R2 and R3 on the two methane/air columns of Table 7: feed 2 plus the nitrogen of the air.

    The air is that of feed B (``air_O2_fraction``), the feed temperature ``cfg.T0``: Table 7 states neither.
    ``b2_interval`` is the WGS intercept interval common to the eight consistent columns of R2.
    """
    M = {}
    pr = apply(pr, cfg)
    x = air_O2_fraction(pr, pr.f("T7", "B", "p_t0"))
    r, n0 = pr.feed_ratios("2"), pr.feed_moles("2")
    N2 = r["O2"] * (1 - x) / x if cfg.air_nitrogen else 0.0
    smr_gap, b2_gap = [], []
    for c in ("A", "B"):
        cen, hal, _ = pr.column("T7", c)

        def f(*a):
            n = {**outlet(r, *a[:5])[0], "N2": N2}
            T = a[5] + cfg.T_out_shift
            qs, qw, _ = quotients(n, a[6])
            return qs / K_xf(T)[0], np.log(qw) - 4400.0 / T
        M[f"r2_air_{c}_smr_xf"] = f(*cen)[0]
        lo, hi = corners(lambda *a: f(*a)[0], cen, hal, CAPS)
        smr_gap.append(min(1 - lo, hi - 1))                                  # >= 0: the box contains 1
        lo, hi = corners(lambda *a: f(*a)[1], cen, hal, CAPS)
        b2_gap.append(min(b2_interval[0] - lo, hi - b2_interval[1]))         # >= 0: contains the common interval
        out = {**outlet(r, *cen[:5])[0], "N2": N2}
        M[f"r3_air_{c}_surplus"] = (th.H({**n0, "N2": N2}, cfg.T0) - th.H(out, cen[5])) / 1e3
        coke = outlet(r, *cen[:5])[1]          # carbon missing from the gas, per mol CH4 fed (no claim: leading "_")
        M[f"_r3_air_{c}_coke_pct"] = 100 * coke / (1 + r["CO2"])
        M[f"_r3_air_{c}_coke_bound_kJ"] = coke * th.graphite_dH(cen[5])
    for name, gap in (("r2_air_n_smr_corner_has_1", smr_gap), ("r2_air_n_b2_common", b2_gap)):
        M[name] = int(sum(g >= 0 for g in gap))
        M[name + "__margin"] = float(min(abs(g) for g in gap))
    return M


# ----------------------------------------------------------------- R3: energy balance of the printed outlets
def synthetic_columns(th, pr, phi=1.40, f1=None):
    """Outlets made by E6 (break-row inputs): every sensible enthalpy times ``phi``, or, with ``f1``,
    the feed enthalpy short by the fraction 1 - f1 of the standard combustion heat of all its O2."""
    th_s = th.scaled(phi) if f1 is None else th
    out = {}
    for t, c, lab in pr.COLS:
        n0 = pr.feed_moles(c)
        r = pr.feed_ratios(c)
        p = pr.f(t, c, "p_t_out")
        dH = 0.0 if f1 is None else -(1 - f1) * r["O2"] / 2 * -th.dH298("COMB") * 1e3
        T, n, _ = adiabatic_equilibrium(th_s, n0, p, th.K_janaf, T0=pr.f("T5", c, "T0"), dH=dH)
        out[lab] = [100 * (1 - n["CH4"]), 100.0, 100 * n["CO"], 100 * (n["CO2"] - r["CO2"]), n["H2"] / n["CO"], T, p]
    return out


def r3_energy(th, pr, cfg=Cfg()):
    cv, M = {}, {}
    pr = apply(pr, cfg)
    synth = (synthetic_columns(th, pr) if cfg.outlets == "synthetic_phi"
             else synthetic_columns(th, pr, f1=0.87) if cfg.outlets == "synthetic_f1" else {})
    rep = {"T0s": [], "phi": [], "f1": [], "phi_hw": [], "f1_hw": []}
    n_below = 0
    smin = []
    for t, c, lab in pr.COLS:
        cen, hal, _ = pr.column(t, c)
        if lab in synth:
            cen = synth[lab]
        r, n0 = pr.feed_ratios(c), pr.feed_moles(c)
        T0 = cfg.T0

        def fs(*a, route="A"):
            return surplus(th, n0, r, *a[:6], a[7], route=route)
        S = fs(*cen, T0)
        cv[f"H_{lab}_surplus_kJ_per_molCH4"] = S
        lo, hi = corners(fs, cen + [T0], hal + [0.5], CAPS + (None,))
        cv[f"H_{lab}_surplus_lo"], cv[f"H_{lab}_surplus_hi"] = lo, hi
        dsv = fs(*cen, T0, route="SVNA") - S
        cv[f"H_{lab}_surplus_svna_minus_janaf"] = dsv
        cv[f"H_{lab}_surplus_routeB_minus_A"] = fs(*cen, T0, route="B") - S
        a5 = cen[:5]
        cv[f"H_{lab}_T_H_K"] = T_H(th, n0, r, *a5, T0)
        cv[f"H_{lab}_T_H_K_routeB"] = T_H(th, n0, r, *a5, T0, route="B")
        cv[f"H_{lab}_T_H_K_svna"] = T_H(th, n0, r, *a5, T0, route="SVNA")
        _, coke, _ = outlet(r, *a5)
        bound = coke * th.graphite_dH(pr.f(t, c, "T_max"))
        cv[f"H_{lab}_coke_enthalpy_bound_kJ"] = bound
        if lab == "VDR_f3":
            continue
        # K4: corner minimum minus the coke bound minus the SVNA band (when positive)
        smin.append(lo - bound - abs(dsv))
        T0s, phi, f1, sh = repairs(th, n0, r, *cen, T0)
        if np.isfinite(T0s):
            cv[f"H_{lab}_repair_T0star_K"] = T0s
            rep["T0s"].append(T0s)
        else:
            cv[f"H_{lab}_repair_T0star_below_298K_shortfall_kJ"] = sh
            n_below += 1
        cv[f"H_{lab}_repair_phi"], cv[f"H_{lab}_repair_f1"] = phi, f1
        rep["phi"].append(phi)
        rep["f1"].append(f1)
        for k, idx in (("phi", 1), ("f1", 2)):
            lo_, hi_ = corners(lambda *aa, i=idx: repairs(th, n0, r, *aa, T0)[i], cen, hal, CAPS)
            cv[f"H_{lab}_repair_{k}_halfwidth"] = 0.5 * (hi_ - lo_)
            rep[k + "_hw"].append(0.5 * (hi_ - lo_))
    for k in ("T0s", "phi", "f1"):
        if rep[k]:
            cv[f"H_repair_{k}_min"], cv[f"H_repair_{k}_max"] = min(rep[k]), max(rep[k])
    cv["H_repair_n_T0s_below_298_of_8"] = n_below
    v3, _, _ = pr.column("T3", "3")
    v3[2] = pr.f("T3", "3", "F_CO") / pr.F_CH4("3") * 100
    cv["H_VDR_f3_FCOreading_surplus_kJ"] = surplus(th, pr.feed_moles("3"), pr.feed_ratios("3"), *v3[:6], cfg.T0)
    S8 = [cv[f"H_{k}_surplus_kJ_per_molCH4"] for k in VERDICT]
    M["r3_surplus_min"], M["r3_surplus_max"] = min(S8), max(S8)
    xi = {}
    for t, c, lab in pr.COLS:
        if lab in VERDICT:
            xi[lab] = pr.feed_ratios(c)["O2"] * pr.f(t, c, "x_O2") / 100 / 2
    fr = [cv[f"H_{k}_surplus_kJ_per_molCH4"] / (xi[k] * -th.dH298("COMB")) for k in VERDICT]
    M["r3_surplus_pct_comb_min"], M["r3_surplus_pct_comb_max"] = 100 * min(fr), 100 * max(fr)
    M["r3_surplus_margin_min"] = min(smin)
    M["r3_svna_band_max"] = max(cv[f"H_{k}_surplus_svna_minus_janaf"] for k in VERDICT)
    M["r3_coke_bound_max"] = max(cv[f"H_{k}_coke_enthalpy_bound_kJ"] for k in VERDICT)
    M["r3_phi_spread_over_hw"] = (max(rep["phi"]) - min(rep["phi"])) / max(rep["phi_hw"])
    M["r3_f1_spread_over_hw"] = (max(rep["f1"]) - min(rep["f1"])) / max(rep["f1_hw"])
    M["r3_phi_min"], M["r3_phi_max"] = min(rep["phi"]), max(rep["phi"])
    M["r3_f1_min"], M["r3_f1_max"] = min(rep["f1"]), max(rep["f1"])
    if rep["T0s"]:
        M["r3_T0s_min"], M["r3_T0s_max"] = min(rep["T0s"]), max(rep["T0s"])
    M["r3_n_T0s_below_298"] = n_below
    M["r3_VDR_f1_T_H"] = cv["H_VDR_f1_T_H_K"]
    M["r3_BV_f1_T_H"] = cv["H_BV_f1_T_H_K"]
    return cv, M


# ----------------------------------------------------------------- R4: adiabatic equilibrium of the printed feeds
def r4_equilibrium(th, pr, b2_mean, cfg=Cfg()):
    cv, M = {}, {}
    pr = apply(pr, cfg)
    thn = th.scaled(cfg.cp_factor_newton) if cfg.cp_factor_newton != 1.0 else th

    def KA(T):
        k1, k2 = th.K_janaf(T)
        return cfg.K_scale * k1, cfg.K_scale * k2

    def KAUTH(T):
        return K_xf(T, b2=b2_mean)
    n01 = pr.feed_moles("1")
    p1 = pr.f("T4", "1", "p_t_out")
    T0 = cfg.T0
    Tad1, ne, res = adiabatic_equilibrium(thn, n01, p1, KA, T0=T0)
    cv["E_feed1_Tad_eq_K"] = Tad1
    cv["E_feed1_Tad_eq_K_routeB"] = adiabatic_equilibrium(th, n01, p1, th.K_routeB, T0=T0, route="B")[0]
    cv["E_feed1_Tad_eq_K_p25331"] = adiabatic_equilibrium(thn, n01, 25.331, KA, T0=T0)[0]
    cv["E_feed1_Tad_eq_K_authorsK"] = Tad_auth = adiabatic_equilibrium(thn, n01, p1, KAUTH, T0=T0)[0]
    cv["E_feed1_Tad_eq_K_c21K"] = Tad_c21 = adiabatic_equilibrium(thn, n01, p1, K_xf, T0=T0)[0]
    lo, hi = corners(lambda T0f: adiabatic_equilibrium(thn, n01, p1, KA, T0=T0f)[0], [T0], [0.5])
    cv["E_feed1_Tad_eq_K_corner_lo"], cv["E_feed1_Tad_eq_K_corner_hi"] = lo, hi
    T_BV, T_VDR = pr.f("T4", "1", "T_out"), pr.f("T3", "1", "T_out")
    cv["E_feed1_Tad_eq_minus_BV_Tout_K"] = Tad1 - T_BV
    cv["E_feed1_Tad_eq_minus_VDR_Tout_K"] = Tad1 - T_VDR
    cv["E_feed1_Tad_eq_minus_industrial_Tout_K"] = Tad1 - pr.f("T2", "industrial", "T_out")
    Ne = sum(ne.values())
    for sp in ("CH4", "H2", "CO", "CO2", "H2O"):
        cv[f"E_feed1_eq_y{sp}"] = ne[sp] / Ne
    cv["E_feed1_eq_H2_CO"] = ne["H2"] / ne["CO"]
    cv["E_feed1_eq_xCH4_pct"] = (1 - ne["CH4"]) * 100
    cv["E_feed1_eq_xCO_pct"] = ne["CO"] * 100
    cv["E_feed1_eq_xCO2_pct"] = ne["CO2"] * 100
    y = {k: v / Ne for k, v in ne.items()}
    R_ = 8.314462618
    cv["E_feed1_eq_carbon_activity_cracking"] = (np.exp(1e3 * float(th.spl["CH4"][2](Tad1)) / (R_ * Tad1))
                                                 * y["CH4"] * p1 / (y["H2"] * p1) ** 2)
    cv["E_feed1_eq_carbon_activity_boudouard"] = (np.exp(-(1e3 * float(th.spl["CO2"][2](Tad1))
                                                           - 2e3 * float(th.spl["CO"][2](Tad1))) / (R_ * Tad1))
                                                  * (y["CO"] * p1) ** 2 / (y["CO2"] * p1))
    Tad3 = adiabatic_equilibrium(thn, pr.feed_moles("3"), pr.f("T4", "3", "p_t_out"), KA, T0=T0)[0]
    cv["E_feed3_Tad_eq_K"] = Tad3
    cv["E_feed3_Tad_eq_minus_BV_Tout_K"] = Tad3 - pr.f("T4", "3", "T_out")
    cv["E_feed3_Tad_eq_minus_VDR_Tout_K"] = Tad3 - pr.f("T3", "3", "T_out")
    for t, c, lab in pr.COLS:
        v, _, _ = pr.column(t, c)
        _, coke, _ = outlet(pr.feed_ratios(c), *v[:5])
        Tc = adiabatic_equilibrium(thn, pr.feed_moles(c), v[6], KA, T0=T0, coke=coke)[0]
        cv[f"E_{lab}_Tad_eq_printed_coke_K"] = Tc
        cv[f"E_{lab}_Tad_eq_printed_coke_minus_Tout_K"] = Tc - v[5]
    r1 = pr.feed_ratios("1")
    ncomb = {"CH4": 1 - r1["O2"] / 2, "CO2": r1["O2"] / 2, "H2O": r1["H2O"] + r1["O2"], "H2": r1["H2"]}
    H01 = th.H(n01, T0)
    Tcomb = one_root(lambda T: th.H(ncomb, T) - H01, 900.0, 4000.0)
    cv["E_feed1_T_comb_K"], cv["E_feed1_dT_comb_K"] = Tcomb, Tcomb - T0
    cv["E_break_feed1_Tad_eq_T0_650"] = adiabatic_equilibrium(thn, n01, p1, KA, T0=650.0)[0]
    cv["E_break_feed1_Tad_eq_K_half"] = adiabatic_equilibrium(
        thn, n01, p1, lambda T: tuple(0.5 * k for k in KA(T)), T0=T0)[0]
    cv["E_break_feed1_surplus_T0_550"] = surplus(th, n01, r1, *pr.column("T4", "1")[0][:6], 550.0)
    # K6: gap to the printed outlets at both T0 corners
    gaps = []
    for lab_, Tl in (("feed1_BV", T_BV), ("feed1_VDR", T_VDR)):
        gaps.append(min(lo, hi) - Tl)
    lo3, hi3 = corners(lambda T0f: adiabatic_equilibrium(thn, pr.feed_moles("3"), pr.f("T4", "3", "p_t_out"),
                                                         KA, T0=T0f)[0], [T0], [0.5])
    gaps += [lo3 - pr.f("T4", "3", "T_out"), lo3 - pr.f("T3", "3", "T_out")]
    M["r4_Tad1"] = Tad1
    M["r4_Tad1_p25331"] = cv["E_feed1_Tad_eq_K_p25331"]
    M["r4_Tad3"] = Tad3
    M["r4_gap_BV1"], M["r4_gap_VDR1"] = Tad1 - T_BV, Tad1 - T_VDR
    M["r4_gap_BV3"], M["r4_gap_VDR3"] = cv["E_feed3_Tad_eq_minus_BV_Tout_K"], cv["E_feed3_Tad_eq_minus_VDR_Tout_K"]
    M["r4_gap_min_corner"] = min(gaps)
    M["r4_K_auth_shift"] = abs(Tad_auth - Tad1)
    M["r4_K_c21_shift"] = abs(Tad_c21 - Tad1)
    M["r4_Tcomb"] = Tcomb
    M["r4_eq_H2_CO"] = cv["E_feed1_eq_H2_CO"]
    M["r4_aC_crack"] = cv["E_feed1_eq_carbon_activity_cracking"]
    # O2 pressure left at equilibrium: H2 + 1/2 O2 = H2O
    lnKw = -sum(v * (th.hA(sp, Tad1) - Tad1 * th.sA(sp, Tad1))
                for sp, v in (("H2O", 1.0), ("H2", -1.0), ("O2", -0.5))) / (R_ * Tad1)
    M["r4_pO2_bar"] = float((y["H2O"] / y["H2"] / np.exp(lnKw)) ** 2)
    # reuse: dry methane/oxygen feeds, with less oxygen atoms than carbon at O2/CH4 = 0.40
    for tag, x in (("040", 0.40), ("050", 0.50)):
        Td, nd, _ = adiabatic_equilibrium(thn, {"CH4": 1.0, "O2": x}, 25.0, KA, T0=T0)
        M[f"r4_dry{tag}_T"], M[f"r4_dry{tag}_aC"] = Td, carbon_activity(th, nd, Td, 25.0)
    M["r4_backward_error"] = float(np.max(np.abs(res.fun_value)))
    # V4: the newton route against the nested bracketed route (route A, the page's thermo)
    Tn = T_ad_eq_nested(th, n01, p1, lambda T: th.K_janaf(T), T0=T0)
    M["v4_newton_minus_nested_K"] = abs(Tad1 - Tn)
    return cv, M


# ----------------------------------------------------------------- R5: the paper's model structure
def plugflow(th, pr, xf_table, **changes):
    """Feed 1 as E8's ``PlugFlow``; ``xf_table`` is page C2.1's Xu-Froment parameter file."""
    xf = {s: (float(a), float(e)) for s, a, e in zip(xf_table["symbol"], xf_table["A"],
                                                      xf_table["E_or_dH_kJ_per_mol"])}
    F_CH4 = pr.f("T5", "1", "F_t0") / NM3 / 3600.0 * pr.f("T5", "1", "y_CH4")
    m = PlugFlow(th=th, xf=xf, r=pr.feed_ratios("1"), n0=pr.feed_moles("1"), F_CH4=F_CH4,
                 T0=pr.f("T5", "1", "T0"), p=pr.f("T5", "1", "p_t0"), d_r=pr.f("T5", "1", "d_r"),
                 eta=(0.05, 0.07, 0.06, 0.70))
    return replace(m, **changes)


SWEEP_CV = (0.0066, 0.066, 0.66, 6.6)
N_RED_CV = (4, 8, 16)          # reduction exponents run beside the printed 12


def r5_radau(m0, Tcomb):
    """The Radau route (N5) at the test condition and the sweeps: the rows with check values."""
    cv, runs = {}, {}
    cv["P_A1"] = m0.A1
    for lab, nr, L in (("VDR", 12, 3.0), ("BV", 0, 6.0)):
        rr = radau_run(replace(m0, n_red=nr, L=L))
        runs[lab] = rr
        pk = rr.peak()
        if pk:
            cv[f"P_{lab}_zmax_m"], cv[f"P_{lab}_Tmax_K"] = pk
        cv[f"P_{lab}_Tout_K"] = rr.T(L)
        cv[f"P_{lab}_ln_1_minus_xO2_out"] = rr.sol.y[0, -1]
        cv[f"P_{lab}_xCO_out"], cv[f"P_{lab}_xCO2_out"] = rr.sol.y[1, -1], rr.sol.y[2, -1]
        for zq in (0.005, 0.02, 0.1):
            cv[f"P_{lab}_T_at_{zq:g}m_K"] = rr.T(zq)
            cv[f"P_{lab}_xCO_at_{zq:g}m"] = rr.sol.sol(zq)[1]
    cv["P_VDR_Tmax_minus_BV_Tmax_K"] = cv["P_VDR_Tmax_K"] - cv["P_BV_Tmax_K"]
    rT = radau_run(replace(m0, n_red=12, L=3.0), form="T")
    runs["VDR_T"] = rT
    cv["P_VDR_Tout_K_Tform"] = rT.T(3.0)
    cv["P_VDR_Tout_Tform_minus_Hform_K"] = rT.T(3.0) - cv["P_VDR_Tout_K"]
    cv["P_T_comb_minus_VDR_Tmax_K"] = Tcomb - cv["P_VDR_Tmax_K"]
    for nr in N_RED_CV:
        rr = radau_run(replace(m0, n_red=nr, L=3.0))
        runs[f"VDR_n{nr}"] = rr
        pk = rr.peak()
        if pk:
            cv[f"P_VDR_n{nr}_zmax_m"], cv[f"P_VDR_n{nr}_Tmax_K"] = pk
        cv[f"P_VDR_n{nr}_Tout_K"] = rr.T(3.0)
        cv[f"P_VDR_n{nr}_ln_1_minus_xO2_out"] = rr.sol.y[0, -1]
    for fac in SWEEP_CV:
        for lab, nr in (("VDR", 12), ("BV", 0)):
            rr = radau_run(replace(m0, n_red=nr, L=6.0, scale=fac))
            runs[f"A{fac:g}_{lab}"] = rr
            pk = rr.peak()
            tag = f"P_sweep_A{fac:g}_{lab}"
            if pk:
                cv[f"{tag}_zmax_m"], cv[f"{tag}_Tmax_K"] = pk
            cv[f"{tag}_Tout_K"] = rr.T(6.0)
            cv[f"{tag}_ln_1_minus_xO2_out"] = rr.sol.y[0, -1]
    return cv, runs


_RADAU = {}
_MARCH = {}


def _key(m):
    """Every number of a ``PlugFlow`` (its data dicts, the kinetics and the feed, are the same all over the page)."""
    return (m.n_red, m.L, m.scale, m.E1, m.A1, m.eta, m.T0, m.p, m.rho_b, m.d_r, m.F_CH4)


def march_run(m, N, **kw):
    """``model.march`` remembered by its inputs (same inputs, same solution)."""
    key = (_key(m), N, tuple(sorted(kw.items())))
    if key not in _MARCH:
        _MARCH[key] = march(m, N, **kw)
    return _MARCH[key]


def radau_run(m, form="H"):
    """``model.radau`` remembered by its inputs (same inputs, same run)."""
    key = (_key(m), form)
    if key not in _RADAU:
        _RADAU[key] = radau(m, form)
    return _RADAU[key]


def r5_radau_claims(m0, Tad, Tcomb, cfg=Cfg(), sweep=True):
    """K9-K11 and the base peaks on the Radau route (the sweeps use it: cost, see the page).

    ``sweep=False`` returns the base peaks only.
    """
    M, R_ = {}, {}
    m0 = replace(m0, E1=cfg.E1)
    vdr = replace(m0, n_red=cfg.n_red_vdr, L=3.0)
    bv = replace(m0, n_red=0, L=6.0)
    for lab, m in (("VDR", vdr), ("BV", bv)):
        rr = radau_run(m)
        pk = rr.peak()
        M[f"r5_{lab}_Tmax"], M[f"r5_{lab}_zmax_mm"] = pk[1], 1e3 * pk[0]
        R_[lab] = (pk[0], pk[1])
    if not sweep:
        return M, R_, []
    # the sweep: T_max of both schemes at each combustion scale (scale 1: the base beds)
    rows, swept = [], []
    for fac in cfg.scales:
        if fac == 1.0:
            rv, rb, L = radau_run(vdr), radau_run(bv), None
        else:
            rv = radau_run(replace(vdr, L=6.0, scale=fac))
            rb = radau_run(replace(bv, scale=fac))
            swept += [rv, rb]
        pv, pb = rv.peak(), rb.peak()
        Tv = pv[1] if pv else rv.T(rv.model.L)
        Tout_b = rb.T(rb.model.L)
        Tb = max(pb[1], Tout_b) if pb else Tout_b
        rows.append((fac, Tv, Tb, Tb - Tout_b, pv[0] if pv else np.nan))
    M["k10_vdr_minus_tad_min"] = min(r[1] for r in rows) - Tad
    M["k10_tcomb_minus_vdr_min"] = Tcomb - max(r[1] for r in rows)
    M["k10_vdr_minus_bv_min"] = min(r[1] - r[2] for r in rows)
    peaks = [r[3] for r in rows]
    M["k11_n_bv_peaks"] = int(sum(p > cfg.flip_excess for p in peaks))
    M["k11_n_bv_peaks__margin"] = float(min(abs(p - cfg.flip_excess) for p in peaks))     # K
    M["k11_bv_peak_excess_max"] = max(peaks)
    # K9 (identity of the conservative form): of the two base beds, the VDR bed with n = 4, 8, 16 and
    # both beds at the other sweep scales, the runs that burn their oxygen end at T_ad,eq
    if cfg.energy_form == "T":
        runs = [radau_run(vdr, form="T")]
    else:
        runs = [radau_run(vdr), radau_run(bv), *(radau_run(replace(vdr, n_red=n)) for n in N_RED_CV), *swept]
    burned = [r for r in runs if r.sol.y[0, -1] < -18.0]
    M["k9_n_runs"], M["_k9_n_listed"] = len(burned), len(runs)
    M["k9_n_runs__margin"] = float(min(abs(r.sol.y[0, -1] + 18.0) for r in runs))
    M["k9_max_gap_K"] = max(abs(r.T(r.model.L) - Tad) for r in burned)
    return M, R_, rows


def _profile_diff(coarse, fine):
    """max over coarse cells of |T_N,i - mean(T_2N,2i, T_2N,2i+1)| (whole axis, front included)."""
    return float(np.max(np.abs(coarse.T - 0.5 * (fine.T[0::2] + fine.T[1::2]))))


def r5_fv(m0, radau_peaks, cfg=Cfg()):
    """The pymrm route: the FV ladder of both base cases (V1-V3), each against the Radau route."""
    M, lad = {}, {}
    m0 = replace(m0, E1=cfg.E1, eta=(cfg.eta1_fv,) + tuple(m0.eta[1:]))
    hres, ores, shifts = [], [], []
    for lab, m in (("VDR", replace(m0, n_red=cfg.n_red_vdr, L=3.0)), ("BV", replace(m0, n_red=0, L=6.0))):
        if lab not in cfg.cases:
            continue
        runs = {N: march_run(m, N, beta=cfg.beta + i * cfg.beta_step, form=cfg.energy_form,
                             quadrature=cfg.quadrature) for i, N in enumerate(cfg.ladder)}
        lad[lab] = runs
        hres += [r.H_residual() for r in runs.values()]
        ores += [operator_residual(r) for r in runs.values()]
        M[f"k9_fv_{lab}_out_gap_K"] = max(abs(1000 * r.outlet()[3] - radau_run(m).T(m.L)) for r in runs.values())
        if len(cfg.ladder) < 3:
            continue
        if cfg.peak_rule == "argmax":
            pk = {N: (r.z_c[int(np.argmax(r.T))], float(np.max(r.T))) for N, r in runs.items()}   # break row only
        else:
            pk = {N: spline_peak(r.z_c, r.T, m.L) for N, r in runs.items()}
        for q, idx, unit, floor in (("Tmax", 1, 1.0, 1e-3), ("zmax", 0, 1e3, 1e-6)):
            vals = {N: pk[N][idx] for N in cfg.ladder}
            oo = observed_orders(lambda N: vals[N], list(cfg.ladder))
            M[f"v1_{lab}_{q}_order_min"], M[f"v1_{lab}_{q}_order_max"] = min(oo["orders"]), max(oo["orders"])
            shifts.append(_roundoff_shift(vals, cfg.ladder, oo["orders"]))
            ext = float(oo["extrapolated"])
            fin = abs(vals[cfg.ladder[-1]] - vals[cfg.ladder[-2]])
            tol = max(3 * fin, floor)
            M[f"v2_{lab}_{q}_ext"] = unit * ext
            M[f"v2_{lab}_{q}_minus_radau"] = unit * (ext - radau_peaks[lab][idx])
            M[f"v2_{lab}_{q}_gap_over_tol"] = abs(ext - radau_peaks[lab][idx]) / tol
            M[f"_v2_{lab}_{q}_levels"] = [unit * vals[N] for N in cfg.ladder]
            M[f"_v2_{lab}_{q}_tol"] = unit * tol
        d = [_profile_diff(runs[a], runs[b]) for a, b in zip(cfg.ladder[:-1], cfg.ladder[1:])]
        o = [np.log2(d[i] / d[i + 1]) for i in range(len(d) - 1)]
        M[f"v1_{lab}_profile_order_min"], M[f"v1_{lab}_profile_order_max"] = min(o), max(o)
        M[f"_v1_{lab}_profile_diffs"] = d
    M["v3_H_residual_max"] = max(hres)
    if shifts:
        M["v1_roundoff_order_shift_max"] = max(shifts)
    if ores:
        M["v3_operator_residual_max"] = max(ores)
    return M, lad


def r5_coarse(m0, cfg=Cfg()):
    """BV hottest cell at the coarse levels against the Radau peak of the same case (first-order truncation)."""
    m = replace(m0, n_red=0, L=6.0, E1=cfg.E1, scale=cfg.coarse_scale)
    ref = radau_run(m).peak()[1]
    hot = {N: float(np.max(march_run(m, N, beta=cfg.beta).T)) for N in cfg.coarse_levels}
    M = {f"f_BV{N}_hottest_cell_K": v for N, v in hot.items()}
    lo, hi = cfg.coarse_levels[0], cfg.coarse_levels[-1]
    M[f"f_BV_{lo}_{hi}_error_ratio"] = (hot[lo] - ref) / (hot[hi] - ref)
    return M


def _roundoff_shift(levels, ladder, orders):
    """Largest change of the observed orders when every level is rounded to single precision."""
    o32 = observed_orders(lambda N: float(np.float32(levels[N])), list(ladder))["orders"]
    return max(abs(a - b) for a, b in zip(o32, orders))


def r5_check(m0, cfg=Cfg()):
    """FV ladder of the Radau sweep's fastest scale (BV): orders, Richardson peak against Radau."""
    fac = max(cfg.scales)
    m = replace(m0, n_red=0, L=6.0, scale=fac, E1=cfg.E1, eta=(cfg.eta1_fv,) + tuple(m0.eta[1:]))
    pk = {N: spline_peak(r.z_c, r.T, m.L)
          for N, r in ((N, march_run(m, N, beta=cfg.beta, quadrature=cfg.quadrature)) for N in cfg.check_ladder)}
    rp = radau_run(replace(m, eta=m0.eta)).peak()
    T = {N: pk[N][1] for N in cfg.check_ladder}
    oo = observed_orders(lambda N: T[N], list(cfg.check_ladder))
    return {"x_sweep_fv_order_min": min(oo["orders"]), "x_sweep_fv_order_max": max(oo["orders"]),
            "x_sweep_fv_ext_minus_radau_K": abs(float(oo["extrapolated"]) - rp[1]),
            "_x_sweep_fv_gaps_K": [T[N] - rp[1] for N in cfg.check_ladder],
            "_x_sweep_fv_roundoff_shift": _roundoff_shift(T, cfg.check_ladder, oo["orders"])}


def _bv_excess(rb):
    """Interior BV maximum above the outlet (0 when there is none or it lies below the outlet)."""
    pk, Tout = rb.peak(), rb.T(rb.model.L)
    return (max(pk[1], Tout) - Tout) if pk else 0.0


def r5_probe(m0, cfg=Cfg()):
    """BV statements outside the sweep points: no peak at the slow scale, VDR over BV margin beyond the sweep,
    no peak at scale 1 for the probe activation energy (rate matched at T0)."""
    m0 = replace(m0, E1=cfg.E1)
    bv, vdr = replace(m0, n_red=0, L=6.0), replace(m0, n_red=cfg.n_red_vdr, L=6.0)
    rb = radau_run(replace(bv, scale=cfg.probe_scale))
    M = {"k11_bv_excess_probe_K": _bv_excess(rb),
         "k11_bv_o2_burned_probe_pct": 100.0 * (1.0 - float(np.exp(rb.sol.y[0, -1])))}
    s = cfg.disclose_scale
    Tv = radau_run(replace(vdr, scale=s)).peak()
    Tb = radau_run(replace(bv, scale=s)).peak()
    M["k10_vdr_minus_bv_disclosed_K"] = Tv[1] - Tb[1]
    a1 = m0.A1 * np.exp((cfg.E1_probe - cfg.E1) / (R * m0.T0))
    M["k11_bv_excess_E1probe_K"] = _bv_excess(radau_run(replace(bv, E1=cfg.E1_probe, A1=a1)))
    return M


def r5_slow(m0, cfg=Cfg()):
    """Both beds at the two slow combustion scales, for comparison with the printed feed-1 peak and outlet.

    The VDR runs use the 6 m bed of the sweep and are read at 3 m, the printed VDR length.
    """
    m0 = replace(m0, E1=cfg.E1)
    M = {}
    for tag, s in (("slow", cfg.slow_scale), ("outlet", cfg.outlet_scale)):
        rv = radau_run(replace(m0, n_red=cfg.n_red_vdr, L=6.0, scale=s))
        rb = radau_run(replace(m0, n_red=0, L=6.0, scale=s))
        pk = rv.peak()
        M[f"r5_{tag}_VDR_zmax_m"], M[f"r5_{tag}_VDR_Tmax"] = pk if pk else (np.nan, np.nan)
        M[f"r5_{tag}_VDR_T_3m"] = rv.T(3.0)
        M[f"r5_{tag}_VDR_o2_3m_pct"] = -100.0 * float(np.expm1(rv.sol.sol(3.0)[0]))
        M[f"r5_{tag}_BV_Tout"] = rb.T(6.0)
        M[f"r5_{tag}_BV_o2_pct"] = -100.0 * float(np.expm1(rb.sol.y[0, -1]))
        M[f"k11_{tag}_bv_excess_K"] = _bv_excess(rb)
    return M


def r5_flip(m0, cfg=Cfg()):
    """The scale where the BV interior maximum first exceeds its outlet by ``flip_excess`` (a root of the
    sweep's Radau runs between ``flip_lo`` and ``flip_hi``; exactly one)."""
    bv = replace(m0, n_red=0, L=6.0, E1=cfg.E1)

    def f(s):
        return _bv_excess(radau(replace(bv, scale=s), rtol=1e-7, atol=1e-10)) - cfg.flip_excess

    out = find_roots(f, cfg.flip_lo, cfg.flip_hi, n_scan=2, xtol=5e-4)
    if len(out["roots"]) != 1:
        raise RuntimeError(f"expected one flip scale, got {out['roots']} ({out['message']})")
    return {"k11_bv_flip_scale": out["roots"][0]}

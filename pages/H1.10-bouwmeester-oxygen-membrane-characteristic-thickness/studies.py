"""Studies of page H1.10 as functions of one configuration, so that every break row reruns the same code.

``run_all(data, cfg)`` returns every quantity the page states, by name. ``Config`` holds the page's CHOSEN
values and every defect a break row injects (each through one field, everywhere that field enters).
``check_rows`` maps the results onto the names of ``data/check_values.csv``.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq, least_squares

from pymrm.checks import find_roots, observed_orders

import model as M

LADDER = (20, 40, 80, 160, 320, 640, 1280)
P2_SCAN = np.geomspace(5.0, 20.0, 13)          # permeate pressure range of the scan (Pa), ends included
L_CONV = 1.0                                     # convergence point thickness (cm, CHOSEN)
L_TEST = 0.16                                    # test condition of the check table (cm)


@dataclass(frozen=True)
class Config:
    """CHOSEN values and injected defects (defaults: the page's baseline)."""

    f2: float = 8.0                 # Eq. (6) denominator 8 F^2
    kelvin: float = 273.15          # degC to K
    m: float = 0.625                # BE25 j0 exponent, Eq. (9)
    a: float = 0.25                 # BE25 sigma_el exponent, Eq. (9)
    m_A: float = None               # exponent used in reading A only (None: m)
    m_B: float = None               # exponent used in reading B only (None: m)
    P2: float = 10.0                # permeate pressure (Pa), "approximately 10 Pa" (p. 189)
    eq8_half: bool = False          # carry Eq. (4)'s 1/2 into Eq. (8)
    slope_reading: str = "A"        # reading of the small-gradient slope
    bound_reading: str = "A"        # reading of the surface-only bound
    jtop_faces: int = 2             # faces in the surface-only reference flux
    jw_mean: str = "kirchhoff"      # mean of sigma in the Wagner flux of the thick limit
    fv_face: str = "arithmetic"     # pymrm route only: face conductivity
    fv_sigma: float = 1.0           # pymrm route only: sigma factor
    bvp_j0: float = 1.0             # solve_bvp route only: j0 factor in the boundary rows
    T_swap: bool = False            # measured thickness compared with L_c of the other temperature
    fig_over_L: bool = True         # Eq. (13) with beta / L
    fv: bool = True                 # run the pymrm ladder (the row loop skips it where no field of it changed)


C0 = Config()


def _f(x):
    return float(x)


def printed(t1, t2, t3, tv):
    """The printed tables as given (strings) plus the BE25 anchors and the measured thicknesses."""
    be = t1[t1.material == "BE25"]
    anchors = {}
    for T in ("650", "800"):
        r = be[(be.T_C == T) & (be.P_Pa == "1e5")].iloc[0]
        r1 = be[(be.T_C == T) & (be.P_Pa == "1e1")].iloc[0]
        anchors[int(T)] = {"sigma": r.sigma_el_S_cm, "j0": r.j0_mol_cm2_s, "j0_1e1": r1.j0_mol_cm2_s,
                           "Lc_1e1": r1.Lc_cm}
    meas = {650: tv.set_index("name").loc["Lhalf_meas_650", "value"],
            800: tv.set_index("name").loc["Lhalf_meas_800", "value"]}
    return {"t1": t1, "t2": t2, "t3": t3, "tv": tv.set_index("name"), "anchors": anchors, "meas": meas}


def case(P, cfg, T, reading="A", P2=None, **kw):
    """The BE25 case at temperature T (650 or 800) under a reading and a configuration."""
    an = P["anchors"][T]
    m = cfg.m
    if reading == "A" and cfg.m_A is not None:
        m = cfg.m_A
    if reading == "B" and cfg.m_B is not None:
        m = cfg.m_B
    base = dict(T_C=float(T), sigma_r=float(an["sigma"]), j_r=float(an["j0"]), a=cfg.a, m=m,
                P2=cfg.P2 if P2 is None else P2, reading=reading, kelvin=cfg.kelvin)
    base.update(kw)
    return M.Case(**base)


# --- R1, R2: Tables 1 and 2 --------------------------------------------------------------------------------

def table1(P, cfg):
    """Table 1 by Eq. (6) over rounding corners; the row pairs by Eqs (9)-(10)."""
    t1 = P["t1"]
    out, over, rnd = {}, [], []
    for r in t1.itertuples():
        texts = [r.T_C, r.t_ion, r.sigma_el_S_cm, r.j0_mol_cm2_s]
        exact = (1,) if r.t_ion == "1" else ()

        def eq6(T, t, s, j):
            return M.lc_eq6(T, t, s, j, f2=cfg.f2, kelvin=cfg.kelvin)

        lo, hi, _ = M.corner_range(eq6, texts, exact=exact)
        nom = eq6(*[float(x) for x in texts])
        tag = f"t1_Lc_{r.material}_{r.T_C}_{r.P_Pa}"
        out[tag] = nom
        over.append(M.overlap_half_units(lo, hi, r.Lc_cm))
        rnd.append(M.rounds_to(nom, r.Lc_cm))
    out["t1_n_rows"] = len(t1)
    out["t1_overlaps"] = np.array(over)
    out["t1_n_within_corners"] = int(np.sum(np.array(over) > 0))
    out["t1_n_round_to_print"] = int(np.sum(rnd))
    out["t1_min_overlap_halfunits"] = float(np.min(over))
    out["t1_max_overlap_halfunits"] = float(np.max(over))
    # row pairs: 1e1 cells from the 1e5 cells by (1e1 / 1e5)^m; CSZ m = 1/2 (Eq. 10), BE25 m (Eq. 9)
    pair_over, sig_ratio = [], []
    for mat, T, m_, a_ in (("CSZ", "1230", 0.5, 0.25), ("BE25", "650", cfg.m, cfg.a), ("BE25", "800", cfg.m, cfg.a)):
        hi_row = t1[(t1.material == mat) & (t1.T_C == T) & (t1.P_Pa == "1e5")].iloc[0]
        lo_row = t1[(t1.material == mat) & (t1.T_C == T) & (t1.P_Pa == "1e1")].iloc[0]
        fac = 1e-4 ** m_
        j = float(hi_row.j0_mol_cm2_s)
        h = M.half_unit(hi_row.j0_mol_cm2_s)
        out[f"t1_pair_j0_1e1_pred_{mat}_{T}"] = j * fac
        pair_over.append(M.overlap_half_units((j - h) * fac, (j + h) * fac, lo_row.j0_mol_cm2_s))
        sig_ratio.append(float(lo_row.sigma_el_S_cm) / float(hi_row.sigma_el_S_cm) / 1e-4 ** a_ - 1.0)
    out["t1_pair_overlaps"] = np.array(pair_over)
    out["t1_pair_n_within"] = int(np.sum(np.array(pair_over) > 0))
    out["t1_pair_BE25_800_overlap_halfunits"] = pair_over[2]
    out["t1_sigma_pair_dev"] = np.abs(np.array(sig_ratio))
    out["t1_sigma_pair_n_exact"] = int(np.sum(np.abs(sig_ratio) < 1e-12))
    return out


def table2(P, cfg):
    """Table 2 by Eq. (8), L_c = D*/k (with the 1/2 of Eq. (4) carried in under the break row)."""
    t2 = P["t2"]
    fac = 0.5 if cfg.eq8_half else 1.0

    def eq8(D, k):
        return fac * D / k

    over, rnd, nom, labels = [], [], [], []
    for r in t2.itertuples():
        lo, hi, _ = M.corner_range(eq8, [r.Dstar_cm2_s, r.k_cm_s])
        over.append(M.overlap_half_units(lo, hi, r.Lc_cm))
        v = eq8(float(r.Dstar_cm2_s), float(r.k_cm_s))
        nom.append(v)
        rnd.append(M.rounds_to(v, r.Lc_cm))
        labels.append(f"{r.material} {r.T_C} C")
    over = np.array(over)
    out = {"t2_n_rows": len(t2), "t2_overlaps": over, "t2_n_within_corners": int(np.sum(over > 0)),
           "t2_n_round_to_print": int(np.sum(rnd))}
    outside = [lab for lab, o in zip(labels, over) if o <= 0]
    out["t2_outside_rows"] = "; ".join(outside)
    i = labels.index("LaCoO3-d 700 C")
    out["t2_LaCoO3_700_Dk"] = nom[i]
    out["t2_LaCoO3_700_overlap_halfunits"] = over[i]
    out["t2_within_margin"] = float(np.min(np.abs(over)))
    sel = (t2.T_C == "900") & (t2.single_crystal == "no") & (t2.material != "La0.5Sr0.5MnO3-d")
    v900 = np.array(nom)[sel.to_numpy()] * 1e4
    out["t2_900_n_oxides"] = int(sel.sum())
    out["t2_900_min_um"] = float(np.round(v900.min(), 6))
    out["t2_900_max_um"] = float(np.round(v900.max(), 6))
    return out


# --- R3-R5: the finite-gradient model -----------------------------------------------------------------------

def lc_T(P, cfg, T):
    return M.lc_eq6(float(T), 1.0, float(P["anchors"][T]["sigma"]), float(P["anchors"][T]["j0"]),
                    f2=cfg.f2, kelvin=cfg.kelvin)


ORDER_P1 = np.geomspace(5.0e3, 1.0e5, 8)     # feed pressures of the order fit (Pa); permeate at cfg.P2
ORDER_L = (1000.0, 30.0, 4.0, 1.0)           # thickness over L_c of the order table


def flux_order(P, cfg, reading, l_over_lc):
    """Order n of J in the feed pressure, J = beta (P1^n - P2^n), at L = l_over_lc * L_c(1e5 Pa).

    A least-squares fit of the relative error over ``ORDER_P1`` (n and beta free); nan where reading B has no
    solution on its kept branch at some feed pressure.
    """
    L = l_over_lc * lc_T(P, cfg, 650)
    try:
        y = np.array([M.kirchhoff(case(P, cfg, 650, reading, P1=p1), L)["J"] for p1 in ORDER_P1])
    except ValueError:
        return np.nan
    p2 = cfg.P2 / M.P_REF
    pp = ORDER_P1 / M.P_REF

    def resid(n):
        x = (pp ** n - p2 ** n) / n if abs(n) > 1e-9 else np.log(pp / p2)
        beta = np.sum(x * y / y ** 2) / np.sum((x / y) ** 2)
        return beta * x / y - 1.0

    return float(least_squares(lambda z: resid(z[0]), [0.3], xtol=1e-14, ftol=1e-14).x[0])


def model_rows(P, cfg):
    """Test point, J(L) curve, limits, half-flux thicknesses, window, bound, small-gradient slope, identities."""
    out = {}
    c650 = case(P, cfg, 650)
    out["K_650"] = c650.K
    out["Lc_650"], out["Lc_800"] = lc_T(P, cfg, 650), lc_T(P, cfg, 800)
    # test point (reading A, L = 0.16 cm)
    s = M.kirchhoff(c650, L_TEST)
    jw = M.j_wagner(c650, L_TEST)
    out.update(test_JW=jw, test_J_A=s["J"], test_J_over_JW_A=s["J"] / jw,
               test_P_s1_Pa=M.P_REF * np.exp(s["s1"]), test_P_s2_Pa=M.P_REF * np.exp(s["s2"]),
               test_bulk_share_dmu=(s["s1"] - s["s2"]) / (c650.sg1 - c650.sg2))
    out["test_J_A_solve_bvp"] = M.bvp_flux(c650, L_TEST, j0_factor=cfg.bvp_j0)
    out["bvp_gap"] = abs(out["test_J_A_solve_bvp"] / s["J"] - 1.0)
    for L in (0.01, 0.1, 1, 10):
        out[f"curve_J_over_JW_A_L{L}"] = M.kirchhoff(c650, L)["J"] / M.j_wagner(c650, L)
    out["conv_point_J_A_L1"] = M.kirchhoff(c650, L_CONV)["J"]
    # limits
    out["limit_thin_J_over_Jtop_L1e-4"] = M.kirchhoff(c650, 1e-4)["J"] / M.j_top(c650, faces=cfg.jtop_faces)
    out["limit_thick_J_over_JW_L1e3"] = M.kirchhoff(c650, 1e3)["J"] / M.j_wagner(c650, 1e3, mean=cfg.jw_mean)
    out["limit_dlnJ_dlnL_L0.0001"] = M.dlnJ_dlnL(c650, 1e-4)
    out["limit_dlnJ_dlnL_L1000"] = M.dlnJ_dlnL(c650, 1e3)
    # half-flux thicknesses, four readings, both temperatures
    for T in (650, 800):
        lc = out[f"Lc_{T}"]
        for r in M.ALL_READINGS:
            lh = M.l_half(case(P, cfg, T, r))
            out[f"Lhalf_{r}_{T}"] = lh
            out[f"Lhalf_over_Lc_{r}_{T}"] = lh / lc
    out["T_identity_gap"] = max(abs(out[f"Lhalf_over_Lc_{r}_650"] / out[f"Lhalf_over_Lc_{r}_800"] - 1.0)
                                for r in M.ALL_READINGS)
    out["readings_spread_D_over_C"] = out["Lhalf_over_Lc_D_650"] / out["Lhalf_over_Lc_C_650"]
    out["readings_spread_A_over_B"] = out["Lhalf_over_Lc_A_650"] / out["Lhalf_over_Lc_B_650"]
    cC = case(P, cfg, 650, "C")
    out["spread_identity_gap"] = abs(out["readings_spread_D_over_C"] / (cC.P1 / cC.P2) ** cC.m - 1.0)
    out["LhalfA_650_over_Lc_1e1_printed"] = out["Lhalf_A_650"] / float(P["anchors"][650]["Lc_1e1"])
    out["LhalfA_800_over_Lc_1e1_printed"] = out["Lhalf_A_800"] / float(P["anchors"][800]["Lc_1e1"])
    # reading A anchored on both printed j0 cells: j0'' from the 1e1 Pa cell
    for T in (650, 800):
        cA = case(P, cfg, T, "A")
        j2 = float(P["anchors"][T]["j0_1e1"])
        cc = M.Case(T_C=cA.T_C, sigma_r=cA.sigma_r, j_r=cA.j_r, a=cA.a, m=np.log(j2 / cA.j_r) / np.log(1e-4),
                    P2=cA.P2, reading="A", kelvin=cA.kelvin)
        out[f"Lhalf_over_Lc_A_cells_{T}"] = M.l_half(cc) / out[f"Lc_{T}"]
    # measured window from rounding corners of the thickness and the Table 1 inputs of L_c
    win = {}
    for T in (650, 800):
        Tl = (1450 - T) if cfg.T_swap else T          # break row: L_c of the other temperature
        lt = P["meas"][T]
        an = P["anchors"][Tl]

        def eq6(Tc, sg, j):
            return M.lc_eq6(Tc, 1.0, sg, j, f2=cfg.f2, kelvin=cfg.kelvin)

        lo_c, hi_c, _ = M.corner_range(eq6, [str(Tl), an["sigma"], an["j0"]])
        Lm, hL = float(lt), M.half_unit(lt)
        out[f"meas_ratio_{T}"] = Lm / lc_T(P, cfg, Tl)
        out[f"meas_ratio_{T}_lo"], out[f"meas_ratio_{T}_hi"] = (Lm - hL) / hi_c, (Lm + hL) / lo_c
        win[T] = (out[f"meas_ratio_{T}_lo"], out[f"meas_ratio_{T}_hi"])
    out["win_lo"] = max(win[650][0], win[800][0])
    out["win_hi"] = min(win[650][1], win[800][1])
    out["meas_ratio_overlap"] = out["win_hi"] - out["win_lo"]
    # readings over the P'' scan (650 C; the ratio does not depend on T)
    scan = {r: np.array([M.l_half(case(P, cfg, 650, r, P2=p2)) for p2 in P2_SCAN]) / out["Lc_650"]
            for r in M.ALL_READINGS}
    for p2 in (5.0, 20.0):
        for r in M.ALL_READINGS:
            out[f"Lhalf_over_Lc_{r}_650_P2_{p2:g}"] = M.l_half(case(P, cfg, 650, r, P2=p2)) / out["Lc_650"]
    out["factor_A_above_window"] = out["Lhalf_over_Lc_A_650"] / out["win_hi"]
    out["factor_B_below_window"] = out["win_lo"] / out["Lhalf_over_Lc_B_650"]
    out["factor_A_above_worst"] = float(np.min(scan["A"])) / out["win_hi"]
    out["factor_B_below_worst"] = out["win_lo"] / float(np.max(scan["B"]))
    out["readings_ordered"] = bool(np.all(scan["C"] < scan["B"]) and np.all(scan["B"] < scan["E"])
                                   and np.all(scan["E"] < scan["A"]) and np.all(scan["A"] < scan["D"]))
    # the averaged rate E against the measured thicknesses (nominal, P'' = 10 Pa) and against the window
    for T in (650, 800):
        out[f"Lhalf_E_{T}_cm"] = out[f"Lhalf_E_{T}"]
        out[f"E_below_meas_{T}"] = 100.0 * (1.0 - out[f"Lhalf_E_{T}"] / float(P["meas"][T]))
    out["factor_E_below_window"] = out["win_lo"] / float(np.max(scan["E"]))
    out["pressure_ratio"] = cC.P1 / cC.P2
    out["order_A_thick"], out["order_A_thin"] = (flux_order(P, cfg, "A", x) for x in (ORDER_L[0], ORDER_L[-1]))
    out["order_E_thick"], out["order_E_thin"] = (flux_order(P, cfg, "E", x) for x in (ORDER_L[0], ORDER_L[-1]))
    out["scan"] = scan
    # factors against each temperature's own corner interval (the union of the two intervals)
    lo_T = min(out[f"meas_ratio_{T}_lo"] for T in (650, 800))
    hi_T = max(out[f"meas_ratio_{T}_hi"] for T in (650, 800))
    out["own_lo"], out["own_hi"] = lo_T, hi_T
    out["factor_B_below_own"] = lo_T / float(np.max(scan["B"]))
    out["factor_A_above_own"] = float(np.min(scan["A"])) / hi_T
    # one j0 at one pressure P* at both faces: L_1/2 / L_c = (reading C) * (P'/P*)^m, from C (P* = P') to D (P* = P'')
    def pstar_ratio(Ps):
        cs = replace(case(P, cfg, 650, "C"), j_r=case(P, cfg, 650, "C").j0(np.log(Ps / M.P_REF)))
        return M.l_half(cs) / out["Lc_650"]

    Pgrid = np.geomspace(cfg.P2, M.P_REF, 25)
    rat = np.array([pstar_ratio(p) for p in Pgrid])
    assert np.all(np.diff(rat) < 0.0), "L_1/2 not monotone in P*"
    for nm, tgt in (("pstar_lo_Pa", out["win_hi"]), ("pstar_hi_Pa", out["win_lo"])):
        if (rat[-1] - tgt) * (rat[0] - tgt) < 0.0:
            out[nm] = brentq(lambda p, t=tgt: pstar_ratio(p) - t, cfg.P2, M.P_REF, xtol=1e-9, rtol=1e-14)
        else:
            out[nm] = np.nan
    # reading B: end of the kept branch (smallest thickness with a solution) and the flux there
    cB = case(P, cfg, 650, "B")
    Jm = M.j_max_feed(cB)
    out["B_Lmin_650_cm"] = M.l_min_B(cB)
    out["B_Lmin_over_Lc"] = out["B_Lmin_650_cm"] / out["Lc_650"]
    out["B_J_over_JW_at_Lmin"] = Jm / M.j_wagner(cB, out["B_Lmin_650_cm"])
    # bracket of p. 189: [L_c(1e5 Pa), L_c(1e1 Pa)] by Eq. (6) with the power laws (1e1/1e5)^(a - m)
    lab = []
    for T in (650, 800):
        lc5 = out[f"Lc_{T}"]
        lc1 = lc5 * 1e-4 ** (cfg.a - cfg.m)
        for r in M.ALL_READINGS + ("meas",):
            v = out[f"Lhalf_{r}_{T}"] if r != "meas" else float(P["meas"][T])
            lab.append(f"{r}{T}:" + ("below" if v < lc5 else "above" if v > lc1 else "inside"))
    out["bracket_labels"] = " ".join(lab)
    # surface-only bound (zero bulk resistance) at the measured thickness
    for T in (650, 800):
        cb = case(P, cfg, T, cfg.bound_reading)
        Lm = float(P["meas"][T])
        out[f"bound_ratio_{T}"] = M.j_top(cb) / (0.5 * M.j_wagner(cb, Lm))
        cc = replace(cb, m=np.log(float(P["anchors"][T]["j0_1e1"]) / cb.j_r) / np.log(1e-4))
        out[f"bound_ratio_{T}_cell"] = M.j_top(cc) / (0.5 * M.j_wagner(cc, Lm))
    worst, worst_T = 0.0, 0.0
    for T in (650, 800):
        an, lt = P["anchors"][T], P["meas"][T]
        for Tc in (T, T - 0.5, T + 0.5):
            for sg in (float(an["sigma"]) + d * M.half_unit(an["sigma"]) for d in (-1, 1)):
                for j in (float(an["j0"]) + d * M.half_unit(an["j0"]) for d in (-1, 1)):
                    for Lm in (float(lt) + d * M.half_unit(lt) for d in (-1, 1)):
                        for p2 in P2_SCAN:
                            cb = M.Case(T_C=Tc, sigma_r=sg, j_r=j, a=cfg.a, m=cfg.m, P2=p2,
                                        reading=cfg.bound_reading, kelvin=cfg.kelvin)
                            r_ = M.j_top(cb) / (0.5 * M.j_wagner(cb, Lm))
                            worst_T = max(worst_T, r_)
                            if Tc == T:
                                worst = max(worst, r_)
    out["bound_ratio_worst_corners_P2_5_20"] = worst       # T as printed
    out["bound_ratio_worst_with_T_corners"] = worst_T     # T half units included
    def bound_minus_one(p2):
        cb = case(P, cfg, 650, cfg.bound_reading, P2=p2)
        return M.j_top(cb) / (0.5 * M.j_wagner(cb, float(P["meas"][650]))) - 1.0

    rr = find_roots(bound_minus_one, 10.0, 9.9e4, n_scan=64, log=True, xtol=1e-9)
    out["bound_P2_root_650_Pa"] = rr["roots"][0] if len(rr["roots"]) == 1 else np.nan
    out["bound_P2_n_roots"] = len(rr["roots"])
    # small-gradient limit of L_1/2 / L_c (P2 = P1 e^-Delta)
    def ratio(delta, reading=cfg.slope_reading):
        cs = case(P, cfg, 650, reading, P2=M.P_REF * np.exp(-delta))
        return M.l_half(cs) / out["Lc_650"]

    f = [(ratio(d) - 1.0) / d for d in (0.04, 0.02, 0.01)]
    out["small_slope_secants"] = f
    out["small_slope_richardson"] = 2.0 * f[2] - f[1]      # first-order Richardson on the two smallest steps
    out["small_slope_analytic"] = (cfg.m - cfg.a) / 2.0
    out["small_limit_gap"] = abs(ratio(1e-7, "A") - 1.0)
    out["small_limit_gap_E"] = abs(ratio(1e-7, "E") - 1.0)
    rr = find_roots(lambda d: ratio(d, "A") - 1.1, 1e-3, 3.0, n_scan=48, xtol=1e-13)
    out["small_Delta10"] = rr["roots"][0] if len(rr["roots"]) == 1 else np.nan
    out["small_P2_over_P1_at_10pct"] = np.exp(-out["small_Delta10"])
    return out


# --- R4: the pymrm route ------------------------------------------------------------------------------------

def fv_rows(P, cfg):
    """The ladder at the convergence point: orders, Richardson gap, profile orders, face-flux spread, Newton."""
    c = case(P, cfg, 650)
    exact = M.kirchhoff(c, L_CONV)
    sols = {n: M.MembraneFV(c, L_CONV, n, face=cfg.fv_face, sigma_factor=cfg.fv_sigma).solve()
            for n in LADDER}
    J_orders = list(observed_orders(lambda n: sols[n]["J"], LADDER[1:])["orders"])   # triples from (40, 80, 160)
    errs = {}
    for n in LADDER[1:]:
        fv = M.MembraneFV(c, L_CONV, n)
        errs[n] = float(np.max(np.abs(sols[n]["s"] - M.kirchhoff_profile(c, L_CONV, fv.x_c, exact))))
    ns = LADDER[1:]
    prof_orders = [np.log2(errs[a] / errs[b]) for a, b in zip(ns[:-1], ns[1:])]
    rich = (4.0 * sols[640]["J"] - sols[320]["J"]) / 3.0
    out = {"fv_J_orders": np.array(J_orders), "fv_prof_orders": np.array(prof_orders),
           "fv_J_orders_min": float(np.min(J_orders)), "fv_J_orders_max": float(np.max(J_orders)),
           "fv_prof_orders_min": float(np.min(prof_orders)), "fv_prof_orders_max": float(np.max(prof_orders)),
           "fv_richardson_gap": abs(rich / exact["J"] - 1.0),
           "fv_richardson_gap_1280": abs((4.0 * sols[1280]["J"] - sols[640]["J"]) / 3.0 / exact["J"] - 1.0),
           "fv_spread_max": max(s["spread"] for s in sols.values()),
           "fv_nits": {n: sols[n]["nit"] for n in LADDER}, "fv_restarts": sum(s["restarts"] for s in sols.values()),
           "fv_J": {n: sols[n]["J"] for n in LADDER}, "fv_errs": errs, "fv_exact_J": exact["J"]}
    # round-off companion: a = 0 (constant sigma) makes the exact profile linear, which the scheme holds exactly
    c0 = replace(c, a=0.0)
    e0 = M.kirchhoff(c0, L_CONV)
    out["fv_a0_gap"] = max(abs(M.MembraneFV(c0, L_CONV, n, face=cfg.fv_face, sigma_factor=cfg.fv_sigma).solve()["J"]
                               / e0["J"] - 1.0) for n in (40, 1280))
    out["fv_finest_over_a0"] = (abs(sols[1280]["J"] - sols[640]["J"]) / abs(exact["J"])) / max(out["fv_a0_gap"], 1e-300)
    # reading E (averaged rate) at the test thickness: Richardson (320, 640) of J against the closed form
    # (run where the pymrm route itself differs from the baseline; a break row that leaves it alone records nan)
    out["fvE_richardson_gap"] = np.nan
    if (cfg.fv_face, cfg.fv_sigma) != (C0.fv_face, C0.fv_sigma) or cfg == C0:
        cE = case(P, cfg, 650, "E")
        jE = {n: M.MembraneFV(cE, L_TEST, n, face=cfg.fv_face, sigma_factor=cfg.fv_sigma).solve()["J"]
              for n in (320, 640)}
        out["fvE_richardson_gap"] = abs((4.0 * jE[640] - jE[320]) / 3.0 / M.kirchhoff(cE, L_TEST)["J"] - 1.0)
    # test point by pymrm (reading A, L = 0.16 cm), for the profile figure and the check
    out["fv_test_sol"] = M.MembraneFV(c, L_TEST, 640, face=cfg.fv_face, sigma_factor=cfg.fv_sigma).solve()
    out["fv_test_nit"] = out["fv_test_sol"]["nit"]
    return out


# --- R6: Figs. 3-4 and Table 3 ------------------------------------------------------------------------------

def figures(P, cfg, fig3, fig4):
    """LS slope through the origin of the digitised points against beta / L of Table 3."""
    t3 = P["t3"]
    out = {}
    for name, pts, rowsel in (("fig3", fig3, (t3.figure == "Fig. 3")), ("fig4", fig4, (t3.figure == "Fig. 4"))):
        r = t3[rowsel].iloc[0]
        x, y = pts.x_atm_n.to_numpy(float), pts.j_1e7_mol_cm2_s.to_numpy(float)
        Lr = float(r.L_cm) if cfg.fig_over_L else 1.0
        beta = float(r.beta_1e10) * 1e-10 / Lr * 1e7      # in the plot's units, 1e-7 mol cm-2 s-1 atm^-n
        pm = float(r.beta_pm_1e10) * 1e-10 / float(r.L_cm) * 1e7
        ls = float(x @ y / (x @ x))
        out[f"{name}_n_points"] = len(x)
        out[f"{name}_ls_slope_origin"] = ls
        out[f"{name}_table3_slope"] = beta
        out[f"{name}_gap_over_printed_pm"] = (ls - beta) / pm
    if not cfg.fig_over_L:
        out["fig3_break_no_1overL_slope"] = out["fig3_table3_slope"]
    a = t3[(t3.L_cm == "0.05")]
    b1, b2 = (float(a[a.T_C == T].iloc[0].beta_1e10) for T in ("750", "1000"))
    T1, T2 = 750.0 + cfg.kelvin, 1000.0 + cfg.kelvin
    out["t3_Ea_apparent_kJ_mol_0.05cm"] = M.R_GAS * np.log(b2 / b1) / (1.0 / T1 - 1.0 / T2) / 1e3
    return out


def run_all(P, cfg, fig3, fig4, only=None):
    """Every study; ``only`` restricts to a set of {"tables", "model", "fv", "figures"}."""
    only = only or {"tables", "model", "fv", "figures"}
    out = {}
    if "tables" in only:
        out.update(table1(P, cfg))
        out.update(table2(P, cfg))
    if "model" in only:
        out.update(model_rows(P, cfg))
    if "fv" in only:
        out.update(fv_rows(P, cfg))
    if "figures" in only:
        out.update(figures(P, cfg, fig3, fig4))
    return out


def check_rows(P, base, fig3, fig4):
    """The page's value for every row of data/check_values.csv (break rows rerun their configuration)."""
    cv = {k: v for k, v in base.items() if np.isscalar(v) and not isinstance(v, (str, bool))}
    cv["t1_break_16F2_max_overlap_halfunits"] = table1(P, replace(C0, f2=16.0))["t1_max_overlap_halfunits"]
    cv["t1_break_celsius_max_overlap_halfunits"] = table1(P, replace(C0, kelvin=0.0))["t1_max_overlap_halfunits"]
    cv["t1_pair_break_m_half_n_within"] = table1(P, replace(C0, m=0.5))["t1_pair_n_within"]
    cv["t2_break_half_n_within_corners"] = table2(P, replace(C0, eq8_half=True))["t2_n_within_corners"]
    cv["small_slope_break_readingC"] = model_rows(P, replace(C0, slope_reading="C"))["small_slope_richardson"]
    cB = case(P, C0, 650, "C")
    cv["bound_break_readingC_650"] = M.j_top(cB) / (0.5 * M.j_wagner(cB, float(P["meas"][650])))
    cv["readings_spread_P2_5e4_break"] = (M.l_half(case(P, C0, 650, "D", P2=5e4))
                                          / M.l_half(case(P, C0, 650, "C", P2=5e4)))
    cv["break_m_eq_a_Lhalf_over_Lc_A"] = M.l_half(case(P, replace(C0, m_A=C0.a), 650, "A")) / base["Lc_650"]
    cv["break_m_1_Lhalf_over_Lc_B"] = M.l_half(case(P, replace(C0, m_B=1.0), 650, "B")) / base["Lc_650"]
    sw = model_rows(P, replace(C0, T_swap=True))
    cv["break_T_swapped_ratio_650"], cv["break_T_swapped_ratio_800"] = sw["meas_ratio_650"], sw["meas_ratio_800"]
    c650 = case(P, C0, 650)
    cv["break_thick_JW_arith_J_over_JW"] = M.kirchhoff(c650, 1e3)["J"] / M.j_wagner(c650, 1e3, mean="arithmetic")
    cv["break_thin_one_face_J_over_Jtop"] = M.kirchhoff(c650, 1e-4)["J"] / M.j_top(c650, faces=1)
    cv["fig3_break_no_1overL_slope"] = figures(P, replace(C0, fig_over_L=False), fig3, fig4)["fig3_table3_slope"]
    return cv

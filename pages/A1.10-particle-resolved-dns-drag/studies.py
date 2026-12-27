"""Studies for page A1.10: data recovery, pair verdicts and bed-expansion roots.

Every number the page's claims and its break rows use comes from :func:`compute`, called with the baseline or with one
defect as a keyword (the defects and their defaults are in :data:`DEFAULTS`). The roots use ``pymrm.checks.find_roots`` on the
bracket ``[1e-8, 2000]`` of the particle Reynolds number and raise unless the scan finds exactly one.
"""
from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
from pymrm.checks import find_roots

import closed_form as cf

BRACKET_INERTIAL_HI = 1.0e7        # CHOSEN: upper end of the bracket of the inertial-limit checks (Ar/18 = 1e5)
RE_LAW_MAX = 1000.0               # upper Re of Tang's eq. 21, the law the page advises for Re above 100 (re_bed warns above it)
BRACKET = (1.0e-8, 2000.0)        # CHOSEN: bracket of every bed-balance root (Re of the bed)
SIG_B = 0.025                     # Beetstra p. 494: the data error "on average 2.5%" (an average error estimated from scatter over configurations)
K_SIGMA = 3.0                     # CHOSEN
RZ_K = 33                         # CHOSEN: Richardson-Zaki is UNDECIDED when fewer than this many of the 66 cells have one position
SINGLES = {"SN": cf.f_sn, "White": cf.f_white, "TL": cf.f_tl, "Dalla": cf.f_dallavalle, "eq17phi0": lambda R: cf.f17(0.0, R)}
RZ_SETS = {"rule": ("SN", "White", "TL"), "SN_TL": ("SN", "TL"), "table1": ("SN", "White", "TL", "Dalla"),
           "eq17phi0": ("SN", "eq17phi0", "White")}      # the first set is the one the rule is applied to (CHOSEN)
PAIRS = {105.0: "100", 210.0: "200", 1049.4: "1000"}      # Table 2 Re -> Tang Table 3 Re (CHOSEN near-matching pairs)
KS_TABLE3 = ((0.05, 1.99, 0.005), (0.15, 4.04, 0.005), (0.25, 7.3, 0.05), (0.35, 13.6, 0.05), (0.45, 28.2, 0.05))   # Koch and Sangani (1999) Table 3, column "Eq. (26)": phi, value, half unit
T_CELL = (105.0, 0.4)             # CHOSEN test condition: a Table 2 cell next to Tang's (0.4, 100)

DEFAULTS = dict(ergun_a=150.0, ergun_b=1.75, phi0_coef_exact=True, hkl_dF=True, hkl_conversion=True,
                count_rows="top", deviation_sign="sim_minus_F", middle_compare="eq6", wenyu_beta=3.7,
                sigma_beetstra=SIG_B, tang_as_total=False, rescale="eq21", tenneti_conversion=True,
                beetstra_re="superficial", stokes_closed_drop_voidage=False, alpha_inf_coef=0.413,
                wy_beta_sign=-1.0, rz_index_reading="n", stokes_coef=10.0, alpha_term3=3.0, rz_step=0.005, hill_carman=10.0, ks_printed=17.14, ks_read=16.14, ks_den=0.681, tl_c=16300.0, third_law="TL")

ROOTS_PER_SOLVE: list[int] = []   # every solve of the page records its root count here (V4)
_TERMINAL: dict = {}              # {(single-sphere law, Ar/18, tl_c, third_law): terminal Re}: a break row that leaves both as they are needs no new solve


def one_root(f, lo, hi, what, n_scan=64):
    """The single root of ``f`` on ``[lo, hi]`` (log scan); raises unless the scan finds exactly one and nothing failed."""
    res = find_roots(f, lo, hi, n_scan=n_scan, log=True, xtol=1e-12)
    ROOTS_PER_SOLVE.append(len(res["roots"]))
    if len(res["roots"]) != 1 or res["failed"]:
        raise RuntimeError(f"{what}: {len(res['roots'])} roots, failed {res['failed']}: {res['message']}")
    return float(res["roots"][0])


def re_bed(F, phi, A18, hi=BRACKET[1], what="bed", re_max=RE_LAW_MAX):
    """Root of ``F(phi, Re) Re = (1 - phi) Ar/18`` (derived balance G4); ``A18 = Ar/18``.

    Warns when the root lies above ``re_max``, the upper Reynolds number of the law ``F`` (default: 1000, the limit of
    Tang's eq. 21); pass the limit of another law, or ``None`` to switch the check off. The bracket ``hi`` is not the
    range of the law.
    """
    root = one_root(lambda R: float(F(phi, R)) * R - (1 - phi) * A18, BRACKET[0], hi, what)
    if re_max is not None and root > re_max * (1 + 1e-9):
        warnings.warn(f"{what}: root Re = {root:.6g} lies above the range of the law (Re up to {re_max:g})", stacklevel=2)
    return root


def re_terminal(single, A18, what="terminal"):
    """Terminal Reynolds number of one sphere: root of ``F(0, Re) Re = Ar/18``."""
    return one_root(lambda R: float(single(R)) * R - A18, 1e-8, 1e7, what)


def table2_cells(df):
    """``{(Re, phi): (Re_str, phi_str, top, middle, bottom)}`` from the Table 2 strings, in printed order."""
    cells = {}
    for (re_s, phi_s), g in df.groupby(["Re", "phi"], sort=False):
        v = dict(zip(g["row"], g["deviation"]))
        cells[(float(re_s), float(phi_s))] = (re_s, phi_s, float(v["top"]), float(v["middle"]), float(v["bottom"]))
    return cells


T3_HALF: dict = {}    # {(Re, phi): (half unit of F_d, half unit of DeltaF)}, set by table3_cells from the printed strings


def _half_unit(s):
    """Half a unit of the last printed digit of the string ``s``."""
    return 0.5 * 10.0 ** -len(s.split(".")[1]) if "." in s else 0.5


def table3_cells(df):
    """``{(Re, phi): (F_d, DeltaF)}`` as floats from the Table 3 strings; the half units of the printed digits go to ``T3_HALF``."""
    T3_HALF.clear()
    for r in df.itertuples():
        T3_HALF[(float(r.Re), float(r.phi))] = (_half_unit(r.F_d), _half_unit(r.DeltaF))
    return {(float(r.Re), float(r.phi)): (float(r.F_d), float(r.DeltaF)) for r in df.itertuples()}


def _z_corners(F17, d, ft, sd, half, sigma_b, sign, law_ratio):
    """Range of ``z = |ln r|/sigma`` over the half-unit corners of the printed entries: the Table 2 deviation ``d`` (half unit 0.0005),
    Tang's ``F_d`` and ``DeltaF`` (half units in ``half``); ``law_ratio`` is the rescaling factor law(Re_B)/law(Re_T)."""
    zs = []
    for e1, e2, e3 in itertools.product((-1, 0, 1), repeat=3):
        Fs = _f_sim(F17, d + e1 * 0.0005, sign)
        f, s = ft + e2 * half[0], sd + e3 * half[1]
        zs.append(abs(math.log(Fs / (f * law_ratio))) / math.hypot(sigma_b, s / f))
    return min(zs), max(zs)


def _f_sim(F17, d, sign):
    return F17 / (1 - d) if sign == "sim_minus_F" else F17 * (1 + d)


def compute(t2, t3, **defect):
    """All the page's numbers, for the baseline or with the defects given as keywords.

    Parameters
    ----------
    t2, t3 : dict
        The output of :func:`table2_cells` and :func:`table3_cells`.
    **defect
        Overrides of :data:`DEFAULTS`.
    """
    D = {**DEFAULTS, **defect}
    ROOTS_PER_SOLVE.clear()
    unknown = set(defect) - set(DEFAULTS)
    if unknown:
        raise KeyError(f"unknown defect {unknown}")
    M, raw = {}, {}
    # ------------------------------------------------------------------ R1 printed arithmetic
    ergun_alpha = D["ergun_b"] / (18 * 0.25)
    items = [(ergun_alpha, 0.389), (24 * cf.alpha7(0.0), 1.09), (17.3 / 18, 0.96), (24 * 0.336 / 18, 0.448),
             (0.413 * 8.4 / 24, 0.145), (4.65 - 1, 3.65), (2 * 2.4 - 1, 3.8)]
    half = [0.5 * 10.0 ** -(len(s.split(".")[1])) for s in ("0.389", "1.09", "0.96", "0.448", "0.145", "3.65", "3.8")]
    dist = [abs(v - p) / h for (v, p), h in zip(items, half)]
    M["r1_half_unit_dist"] = dist
    M["r1_items_within_half_unit"] = sum(x <= 1.0 for x in dist)
    M["r1_items_total"] = len(dist)
    M["r1_ergun_alpha_phi05"] = ergun_alpha
    alpha_c = (cf.alpha7(0.5) if D["hkl_conversion"] else cf.hkl_from_hill(0.5, converted=False))
    M["r1_fig2_const_phi05"] = alpha_c
    M["r1_fig2_const_miss"] = 0.2375 - alpha_c
    M["r1_fig2_dF_phi05"] = float(cf.df8(0.5)) if D["hkl_dF"] else 0.0
    gap0 = float(cf.f17_phi0_printed(105.0, exact=D["phi0_coef_exact"]) / cf.f17(0.0, 105.0) - 1)
    M["r1_B9_identity_gap"] = abs(gap0)
    pp = np.array([0.1, 0.3, 0.5, 0.6])
    M["r1_hkl_conversion_gap"] = float(np.max(np.abs(cf.hkl_from_hill(pp, converted=D["hkl_conversion"]) - cf.alpha7(pp))))
    # ------------------------------------------------------------------ R2 recovered data
    keys = list(t2)
    Re_c = np.array([k[0] for k in keys]); phi_c = np.array([k[1] for k in keys])
    d1 = np.array([t2[k][2] for k in keys]); d2 = np.array([t2[k][3] for k in keys]); d3 = np.array([t2[k][4] for k in keys])
    F17c = cf.f17(phi_c, Re_c)
    Fsim = _f_sim(F17c, d1, D["deviation_sign"])
    FS = dict(zip(keys, Fsim))
    raw.update(keys=keys, Fsim=FS, d1=d1, d2=d2, d3=d3)
    M["r2_cells"] = len(keys)
    dc = d1 if D["count_rows"] == "top" else d2
    M["r2_max_abs"] = float(np.max(np.abs(dc))); M["r2_mean_abs"] = float(np.mean(np.abs(dc)))
    M["r2_Fsim_T"] = FS[T_CELL]; M["r2_Fsim_phi06_Re1049"] = FS[(1049.4, 0.6)]
    M["r2_top_reproduced"] = float(np.max(np.abs((Fsim - F17c) / Fsim - d1)))
    band = 0.0005 / (1 - d1)
    M["r2_band_max"] = float(band.max())
    # middle row
    s2 = (cf.f_stokes(phi_c) + np.array([cf.alpha7(p, R, with_df=D["hkl_dF"]) for p, R in zip(phi_c, Re_c)]) * Re_c) / (1 - d2)
    if D["middle_compare"] == "top":
        s2 = F17c / (1 - d1); d2c = d1
    else:
        d2c = d2
    r2 = np.abs(s2 / Fsim - 1)
    M["r2_middle_max_gap"] = float(r2.max())
    M["r2_middle_outside"] = int(np.sum(r2 > band + 0.0005 / (1 - d2c)))
    # middle row turned around: the Stokes-flow drag each entry implies, as the interval the rounding of its two printed entries allows
    alpha_mid = np.array([cf.alpha7(p, R, with_df=D["hkl_dF"]) for p, R in zip(phi_c, Re_c)]) * Re_c
    ends = np.array([_f_sim(F17c, d1 + e1 * 0.0005, D["deviation_sign"]) * (1 - d2 - e2 * 0.0005) - alpha_mid for e1 in (-1, 1) for e2 in (-1, 1)])
    s_lo, s_hi = ends.min(axis=0), ends.max(axis=0)
    common, edge, implied = 0, np.inf, {}
    for p in np.unique(phi_c):
        lo, hi = s_lo[phi_c == p], s_hi[phi_c == p]
        n_in = [int(np.sum((lo <= c) & (c <= hi))) for c in lo]        # the largest overlap starts at a lower end
        c = lo[int(np.argmax(n_in))]; held = (lo <= c) & (c <= hi)
        common += max(n_in); implied[float(p)] = 0.5 * (lo[held].max() + hi[held].min())
        edge = min(edge, (hi[held].min() - lo[held].max()) / implied[float(p)])
    M["r2_middle_one_stokes_cells"] = common; M["r2_middle_one_stokes_edge"] = float(edge)
    for p in (0.1, 0.2, 0.3):
        M[f"r2_middle_stokes_phi{p}"] = implied[p]
    dense = phi_c >= 0.4
    carman = D["hill_carman"] * phi_c / (1 - phi_c) ** 2               # Hill, Koch and Ladd (2001a) eq. 11 times 1 - phi
    M["r2_middle_carman_total"] = int(dense.sum())
    M["r2_middle_carman_within"] = int(np.sum(((s_lo <= carman) & (carman <= s_hi))[dense]))
    M["r2_middle_carman_below"] = int(np.sum(((s_lo <= carman) & (carman <= s_hi))[~dense]))
    # Koch and Sangani (1999) eq. 26 below phi = 0.4: with the printed 17.14, with 16.14, and the coefficients every entry allows
    thin = ~dense
    p_, lo_, hi_ = phi_c[thin], s_lo[thin], s_hi[thin]
    for tag, c in (("printed", D["ks_printed"]), ("1614", D["ks_read"])):
        ks = cf.f_koch_sangani(p_, c, D["ks_den"])
        M[f"r2_ks_{tag}_within"] = int(np.sum((lo_ <= ks) & (ks <= hi_)))
    zero, slope = cf.f_koch_sangani(p_, 0.0, D["ks_den"]), cf.f_koch_sangani(p_, 1.0, D["ks_den"]) - cf.f_koch_sangani(p_, 0.0, D["ks_den"])
    M["r2_ks_total"] = int(thin.sum())
    M["r2_ks_coef_lo"], M["r2_ks_coef_hi"] = float(np.max((lo_ - zero) / slope)), float(np.min((hi_ - zero) / slope))
    M["r2_ks_table3_within"] = int(sum(abs(cf.f_koch_sangani(p, D["ks_printed"], D["ks_den"]) / (1 - p) - v) <= h for p, v, h in KS_TABLE3))
    # bottom row
    f3 = np.where(phi_c <= 0.2, cf.f_wenyu(phi_c, Re_c, D["wenyu_beta"]), cf.f_ergun(phi_c, Re_c, D["ergun_a"], D["ergun_b"]))
    r3 = np.abs(f3 / (1 - d3) / Fsim - 1)
    M["r2_bottom_max_gap"] = float(r3.max())
    m21 = (Re_c == 21.0) & (phi_c >= 0.3)
    M["r2_bottom_re21_within"] = int(np.sum(r3[m21] <= band[m21] + 0.0005 / (1 - d3[m21])))
    M["r2_bottom_re21_total"] = int(m21.sum())
    for Re in (21.0, 105.0, 210.0):
        f3i = FS[(Re, 0.2)] * (1 - t2[(Re, 0.2)][4])
        M[f"r2_phi02_Re{int(Re)}_beta_minus_assumed"] = float(-math.log(f3i / float(cf.f_sn(Re))) / math.log(0.8)) - D["wenyu_beta"]
        M[f"r2_phi02_Re{int(Re)}_implied_ergun_b"] = (f3i - D["ergun_a"] * 0.2 / (18 * 0.64)) * 18 * 0.64 / Re
    # ------------------------------------------------------------------ R3 between DNS
    scale = lambda p: {False: 1.0, True: 1 - p, "divide": 1 / (1 - p)}[D["tang_as_total"]]
    TF = {k: (v[0] * scale(k[1]), v[1] * scale(k[1])) for k, v in t3.items()}
    dev = np.array([abs(f - float(cf.f21_tang(p, Re))) / f for (Re, p), (f, s) in TF.items()])
    M["r3_eq21_mean_dev"] = float(dev.mean()); M["r3_eq21_max_dev"] = float(dev.max())
    L = {"eq21": cf.f21_tang, "eq17": cf.f17, None: lambda p, R: 1.0}
    cnt = {}; ratios = {}; zcorner = {}; agree_cells = []; zmargin = np.inf; dis_up = {}
    for ReB, ReT_s in PAIRS.items():
        ReT = float(ReT_s); agr = dis = und = up = 0
        for (Re_k, p_k) in keys:
            if Re_k != ReB:
                continue
            tk = next((k for k in TF if k[0] == ReT and abs(k[1] - p_k) < 1e-9), None)
            if tk is None:
                continue
            ft, sd = TF[tk]
            sig = math.hypot(D["sigma_beetstra"], sd / ft)
            out = []; zc = []
            sc = scale(p_k); half = (T3_HALF[tk][0] * sc, T3_HALF[tk][1] * sc)
            for name in ("eq21", "eq17"):
                law = L[D["rescale"]] if D["rescale"] is None else L[name]
                lr = float(law(p_k, ReB)) / float(law(p_k, ReT))
                r = FS[(ReB, p_k)] / (ft * lr)
                out += [r, abs(math.log(r)) / sig]
                zc.append(_z_corners(float(cf.f17(p_k, ReB)), t2[(ReB, p_k)][2], ft, sd, half, D["sigma_beetstra"], D["deviation_sign"], lr))
            ratios[(ReB, p_k)] = out                       # r21, z21, r17, z17
            zcorner[(ReB, p_k)] = zc                       # [(lo, hi) under eq. 21, (lo, hi) under eq. 17]
            z21, z17 = out[1], out[3]
            zmargin = min(zmargin, abs(z21 - K_SIGMA), abs(z17 - K_SIGMA))
            if z21 > K_SIGMA and z17 > K_SIGMA:
                dis += 1
                up += int(out[0] > 1 and out[2] > 1)      # Beetstra above Tang under both rescalings
            elif z21 <= K_SIGMA and z17 <= K_SIGMA:
                agr += 1; agree_cells.append((ReB, p_k))
            else:
                und += 1
        cnt[ReT_s] = (agr, dis, und); dis_up[ReT_s] = up
    raw["ratios"] = ratios
    for k, (a, dd, u) in cnt.items():
        M[f"r3_pairs{k}_agree"] = a; M[f"r3_pairs{k}_disagree"] = dd; M[f"r3_pairs{k}_undecided"] = u
        M[f"r3_pairs{k}_total"] = a + dd + u
    M["r3_z_margin"] = float(zmargin)
    M["r3_pairs_above200_up"] = dis_up["200"] + dis_up["1000"]
    M["r3_pairs_all_total"] = sum(sum(v) for v in cnt.values()); M["r3_pairs_all_undecided"] = sum(v[2] for v in cnt.values())
    M["r3_spread_holds"] = int(cnt["200"][1] == 6 and cnt["1000"][1] == 8 and cnt["200"][0] + cnt["200"][2] + cnt["200"][1] == 6
                               and cnt["1000"][0] + cnt["1000"][1] + cnt["1000"][2] == 8 and cnt["100"][0] >= 3)
    r1000 = [(v[0], v[2]) for (R, p), v in ratios.items() if R == 1049.4]
    M["r3_ratio1000_min_eq21"] = min(a for a, b in r1000); M["r3_ratio1000_max_eq21"] = max(a for a, b in r1000)
    M["r3_ratio1000_min_eq17"] = min(b for a, b in r1000); M["r3_ratio1000_max_eq17"] = max(b for a, b in r1000)
    M["r3_factor_holds"] = int(min(M["r3_ratio1000_min_eq21"], M["r3_ratio1000_min_eq17"]) >= 1.5
                               and min(M["r3_ratio1000_max_eq21"], M["r3_ratio1000_max_eq17"]) >= 2.0)
    M["r3_ratio_T"] = ratios[(105.0, 0.4)][0]; M["r3_ratio_phi01_Re105"] = ratios[(105.0, 0.1)][0]
    M["r3_z_phi03_Re105_eq21"] = ratios[(105.0, 0.3)][1]; M["r3_z_phi03_Re105_eq17"] = ratios[(105.0, 0.3)][3]
    # the edge cell under the rounding of the printed entries, the Beetstra SD at which z17 = 3, and the AGREE cells' largest z
    M["r3_z_edge_lo"], M["r3_z_edge_hi"] = zcorner[(105.0, 0.3)][1]
    ft_e, sd_e = TF[(100.0, 0.3)]
    sb2 = (abs(math.log(ratios[(105.0, 0.3)][2])) / K_SIGMA) ** 2 - (sd_e / ft_e) ** 2      # z17 = 3: hypot(sigma_B, DeltaF/F) = |ln r|/3
    M["r3_sd_at_z3"] = math.sqrt(sb2) if sb2 > 0 else float("nan")
    # smallest z at Re ~ 200 (either rescaling) and the Beetstra fractional uncertainty at which that cell's z reaches 3
    r200 = [(v[1], v[0], (R, p_)) for (R, p_), v in ratios.items() if R == 210.0] + [(v[3], v[2], (R, p_)) for (R, p_), v in ratios.items() if R == 210.0]
    z_lo, r_lo, c_lo = min(r200)
    M["r3_z_min_pairs200"] = float(z_lo)
    ft_l, sd_l = TF[next(k for k in TF if k[0] == 200.0 and abs(k[1] - c_lo[1]) < 1e-9)]
    sf2 = (abs(math.log(r_lo)) / K_SIGMA) ** 2 - (sd_l / ft_l) ** 2
    M["r3_sd_spread_flip"] = math.sqrt(sf2) if sf2 > 0 else float("nan")
    M["r3_z_agree_max"] = max(zcorner[c][j][1] for c in agree_cells for j in (0, 1))
    # Tenneti against Tang at Re = 100 (phi <= 0.5) and against Beetstra's recovered data at Re = 105
    conv = D["tenneti_conversion"]
    tt = [(p, TF[(100.0, p)]) for (Re, p) in TF if Re == 100.0 and p <= 0.5 + 1e-12]
    rat = np.array([float(cf.f43_tenneti(p, 100.0, conv)) / f for p, (f, s) in tt])
    zt = np.array([abs(math.log(r)) / math.hypot(D["sigma_beetstra"], s / f) for r, (p, (f, s)) in zip(rat, tt)])
    M["r3_ten_over_tang_min"] = float(rat.min()); M["r3_ten_over_tang_max"] = float(rat.max())
    M["r3_ten_below_count"] = int(np.sum((rat < 1) & (zt > K_SIGMA))); M["r3_ten_total"] = len(tt)
    M["r3_ten_z_margin"] = float(np.min(np.abs(zt - K_SIGMA)))
    M["r3_ten_below_holds"] = int(M["r3_ten_below_count"] >= 7)
    zt_tang = np.array([abs(math.log(r)) / (s / f) for r, (p, (f, s)) in zip(rat, tt)])      # Tang's DeltaF alone, no Beetstra term
    M["r3_ten_below_count_tang_sd"] = int(np.sum((rat < 1) & (zt_tang > K_SIGMA)))
    M["r3_ten_z_margin_tang_sd"] = float(np.min(np.abs(zt_tang - K_SIGMA)))
    M["r3_sigma_beetstra"] = D["sigma_beetstra"]
    tb = [float(cf.f43_tenneti(p, 105.0, conv)) / FS[(105.0, p)] for p in (0.1, 0.2, 0.3, 0.4, 0.5)]
    M["r3_ten_over_beetstra_max"] = max(tb)
    M["r3_ten_over_eq17_phi02_Re300"] = float(cf.f43_tenneti(0.2, 300.0, conv) / cf.f17(0.2, 300.0))
    # Tenneti's law and eq. 17 against Tang's data at Re = 200 (phi <= 0.5), and the three laws against each other
    t200 = [(p, TF[(200.0, p)]) for (Re, p) in TF if Re == 200.0 and p <= 0.5 + 1e-12]
    rrs = {}
    for nm, law in (("ten", lambda p, R: cf.f43_tenneti(p, R, conv)), ("eq17", cf.f17)):
        rr = rrs[nm] = np.array([float(law(p, 200.0)) / f for p, (f, s) in t200])
        zz = np.array([abs(math.log(x)) / math.hypot(D["sigma_beetstra"], s / f) for x, (p, (f, s)) in zip(rr, t200)])
        M[f"r3_{nm}_over_tang200_min"] = float(rr.min()); M[f"r3_{nm}_over_tang200_max"] = float(rr.max())
        M[f"r3_{nm}_tang200_within"] = int(np.sum(zz <= K_SIGMA)); M[f"r3_{nm}_tang200_z_margin"] = float(np.min(np.abs(zz - K_SIGMA)))
    M["r3_tang200_total"] = len(t200)
    closer = np.abs(np.log(rrs["ten"])) < np.abs(np.log(rrs["eq17"]))       # Tenneti's law nearer to Tang's data than eq. 17
    M["r3_ten_closer_tang200"] = int(closer.sum())
    M["r3_ten_closer_phi02"] = int(closer[[abs(p - 0.2) < 1e-9 for p, _ in t200].index(True)])
    M["r3_ten_closer_margin"] = float(np.min(np.abs(np.abs(np.log(rrs["ten"])) - np.abs(np.log(rrs["eq17"])))))
    law17 = (lambda p, R: cf.f17(p, R / (1 - p))) if D["beetstra_re"] == "interstitial" else cf.f17
    grid = np.linspace(0.1, 0.6, 11)
    low = np.array([law17(grid, R) / cf.f21_tang(grid, R) for R in (50.0, 100.0)])
    ten = np.array([cf.f43_tenneti(grid[:9], R, conv) / cf.f21_tang(grid[:9], R) for R in (200.0, 300.0)])
    M["r3_eq17_over_eq21_low_min"] = float(low.min()); M["r3_eq17_over_eq21_low_max"] = float(low.max())
    M["r3_ten_over_eq21_min"] = float(ten.min()); M["r3_ten_over_eq21_max"] = float(ten.max())
    fine = np.linspace(0.1, 0.6, 251)
    mid = np.array([law17(fine, R) / cf.f21_tang(fine, R) for R in np.linspace(100.0, 200.0, 101)])    # Re between 100 and 200 on a scan
    M["r3_eq17_over_eq21_mid_min"] = float(mid.min()); M["r3_eq17_over_eq21_mid_max"] = float(mid.max())
    # the cell that carries the smallest z near Re = 200: Tang's entry against their own eq. 21, and z with eq. 21 in its place
    f_s, sd_s = TF[(200.0, 0.2)]
    M["r3_tang_phi02_Re200_excess"] = f_s / float(cf.f21_tang(0.2, 200.0)) - 1
    M["r3_tang_neighbours_excess"] = [TF[(200.0, p)][0] / float(cf.f21_tang(p, 200.0)) - 1 for p in (0.15, 0.25)]
    M["r3_z_phi02_Re200_smooth"] = abs(math.log(FS[(210.0, 0.2)] / float(cf.f21_tang(0.2, 200.0)) / float(cf.f17(0.2, 210.0) / cf.f17(0.2, 200.0)))) \
        / math.hypot(D["sigma_beetstra"], sd_s / f_s)
    # ------------------------------------------------------------------ R4 bed expansion
    pT, ReT0 = 0.4, 105.0
    A18_T = FS[T_CELL] * ReT0 / (1 - pT)
    M["r4_A18_T"] = A18_T
    M["r4_rebed_T"] = re_bed(law17, pT, A18_T, what="T")
    stokes_only = lambda p, R: cf.f_stokes(p)
    M["r4_stokes_general_T"] = re_bed(stokes_only, pT, 50.0, what="stokes T")
    M["r4_stokes_closed_T"] = float(cf.re_stokes_closed(pT, 50.0, D["stokes_closed_drop_voidage"]))
    inertial_only = lambda p, R: cf.alpha_inf(p) * R
    M["r4_inertial_general_T"] = re_bed(inertial_only, pT, 1.0e5, hi=BRACKET_INERTIAL_HI, what="inertial T", re_max=None)
    M["r4_inertial_closed_T"] = float(cf.re_inertial_closed(pT, 1.0e5, D["alpha_inf_coef"]))
    for p in (0.1, 0.4, 0.6):
        M[f"r4_n0_phi{p}"] = float(cf.n0_stokes(p, D["stokes_coef"]))
    M["r4_n_inf_T"] = float(cf.n_inf(pT, D["alpha_term3"]))
    M["r4_stokes_velocity_ratio_RZ"] = float((1 - pT) ** (1 - 4.65) / cf.f_stokes(pT, D["stokes_coef"]))
    sg = D["wy_beta_sign"]
    wy_v = lambda p, R: (1 - p) ** (-sg * 3.7 * -1)           # F = (1 - phi)^(sg * beta) with sg = -1 for eq. 4
    wy_v = lambda p, R: (1 - p) ** (sg * 3.7)
    wy_i = lambda p, R: 0.1 * R * (1 - p) ** (sg * 3.7)
    n_v = math.log(re_bed(wy_v, pT, 50.0, what="wy v") / re_bed(wy_v, 0.0, 50.0, what="wy v0")) / math.log(1 - pT)
    n_i = math.log(re_bed(wy_i, pT, 1e5, BRACKET_INERTIAL_HI, "wy i", None) / re_bed(wy_i, 0.0, 1e5, BRACKET_INERTIAL_HI, "wy i0", None)) / math.log(1 - pT)
    M["r4_wy_index_viscous"] = n_v; M["r4_wy_index_inertial"] = n_i
    M["r4_wy_closed_viscous"] = float(cf.wy_index(3.7, 0.0)); M["r4_wy_closed_inertial"] = float(cf.wy_index(3.7, 1.0))
    # velocity gap and Richardson-Zaki at Tang's cells
    singles = {**SINGLES, "TL": (lambda R: cf.f_tl(R, D["tl_c"])) if D["third_law"] == "TL" else SINGLES[D["third_law"]]}
    gap = {}; pos = {nm: {"in": 0, "above": 0, "below": 0} for nm in SINGLES}; margin = np.inf
    rzv = {}; bed = {}; where = {}
    variants = [cf.RZ_CONSTS] + [{**cf.RZ_CONSTS, k: cf.RZ_CONSTS[k] + sg * D["rz_step"]} for k in cf.RZ_CONSTS for sg in (-1, 1)]
    same_var = {st: [0] * len(variants) for st in RZ_SETS}
    for (Re, p), (f, s) in TF.items():
        A18 = f * Re / (1 - p)
        rb = bed[(Re, p)] = re_bed(law17, p, A18, what=f"tang {Re} {p}")
        gap[(Re, p)] = Re / rb
        lo, hi = min(Re, rb), max(Re, rb); flags = {}
        for nm, sfun in singles.items():
            key = (nm, A18, D["tl_c"], D["third_law"])
            if key not in _TERMINAL:
                _TERMINAL[key] = re_terminal(sfun, A18, what=f"{nm} {Re} {p}")
            Rt = _TERMINAL[key]
            rzx = [Rt * (1 - p) ** cf.n_rz(Rt, D["rz_index_reading"], cv) for cv in variants]
            flags[nm] = ["in" if lo <= x <= hi else ("above" if x > hi else "below") for x in rzx]
            rz = rzv[(Re, p, nm)] = rzx[0]
            pos[nm][flags[nm][0]] += 1
            margin = min(margin, abs(rz - lo) / lo, abs(rz - hi) / hi)
        where[(Re, p)] = flags
        for st, names in RZ_SETS.items():
            for iv in range(len(variants)):
                same_var[st][iv] += len({flags[nm][iv] for nm in names}) == 1
    above_all = {st: sum(all(w[nm][0] == "above" for nm in names) for w in where.values()) for st, names in RZ_SETS.items()}
    # Richardson-Zaki against both bed velocities: Re up to 100 under all four correlations of Table 1, and the factor for two of them
    slow = [c for c in TF if c[0] <= 100.0]; fast = [c for c in TF if c[0] >= 500.0]
    M["r4_rz_slow_total"] = len(slow)
    for st in ("table1", "SN_TL"):
        up = [sum(all(where[c][nm][iv] == "above" for nm in RZ_SETS[st]) for c in slow) for iv in range(len(variants))]
        M[f"r4_rz_slow_above_{st}"] = up[0]; M[f"r4_rz_slow_above_{st}_lo"] = min(up)
    M["r4_rz_slow_margin"] = min(abs(rzv[c + (nm,)] / max(c[0], bed[c]) - 1) for c in slow for nm in RZ_SETS["table1"])
    two = [rzv[c + (nm,)] / b for c in slow for nm in RZ_SETS["SN_TL"] for b in (c[0], bed[c])]
    M["r4_rz_slow_factor_min"], M["r4_rz_slow_factor_max"] = min(two), max(two)
    wd = [(rzv[c + (nm,)] / b, c) for c in slow for nm in ("White", "Dalla") for b in (c[0], bed[c])]
    wd_vals = sorted(v for v, c in wd)
    M["r4_rz_slow_wd_min"], M["r4_rz_slow_wd_max"] = wd_vals[0] - 1, wd_vals[-1] - 1     # fraction above each of the two bed velocities, White and Dallavalle
    fT = [rzv[c + (nm,)] / c[0] for c in fast for nm in RZ_SETS["SN_TL"]]
    M["r4_rz_fast_factor_min"], M["r4_rz_fast_factor_max"] = min(fT), max(fT)
    for nm in SINGLES:
        M[f"r4_single_{nm}_over_TL"] = float(singles[nm](1000.0) / singles["TL"](1000.0))
    raw["gap"] = gap; raw["rz"] = rzv
    M["r4_gap_phi06_Re1000"] = gap[(1000.0, 0.6)]; M["r4_gap_phi04_Re100"] = gap[(100.0, 0.4)]
    M["r4_gap_max"] = max(gap.values())
    ge200 = [v for (R, p), v in gap.items() if R >= 200.0]
    M["r4_gap_lower_ge200"] = sum(v > 1.0 for v in ge200); M["r4_gap_total_ge200"] = len(ge200)     # gap > 1: eq. 17 gives the lower bed velocity
    M["r4_gap_lower_margin"] = min(abs(math.log(v)) for v in ge200)
    M["r4_gap_maxabslog_le100"] = max(abs(math.log(v)) for (R, p), v in gap.items() if R <= 100)
    M["r4_gap_minabslog_ge500"] = min(abs(math.log(v)) for (R, p), v in gap.items() if R >= 500)
    M["r4_together_holds"] = int(M["r4_gap_maxabslog_le100"] < 0.10); M["r4_apart_holds"] = int(M["r4_gap_minabslog_ge500"] > 0.10)
    for nm in SINGLES:
        for w in ("in", "above", "below"):
            M[f"r4_rz_{nm}_{w}"] = pos[nm][w]
    M["r4_rz_total"] = len(TF)
    for st in RZ_SETS:
        M[f"r4_rz_same_{st}"] = same_var[st][0]; M[f"r4_rz_above_{st}"] = above_all[st]
        M[f"r4_rz_same_{st}_lo"] = min(same_var[st]); M[f"r4_rz_same_{st}_hi"] = max(same_var[st])
    M["r4_rz_step"] = D["rz_step"]; M["r4_rz_threshold"] = RZ_K
    M["r4_rz_margin"] = float(margin); M["r4_rz_undecided_holds"] = int(M["r4_rz_same_rule"] < RZ_K)
    for nm in SINGLES:
        M[f"r4_rz_phi06_Re1000_{nm}"] = rzv[(1000.0, 0.6, nm)]
    M["r4_rebed_phi06_Re1000"] = 1000.0 / gap[(1000.0, 0.6)]
    M["r4_roots_max"] = max(ROOTS_PER_SOLVE); M["r4_roots_min"] = min(ROOTS_PER_SOLVE); M["r4_solves"] = len(ROOTS_PER_SOLVE)
    M["r4_gap_pct_le100"] = (math.exp(M["r4_gap_maxabslog_le100"]) - 1) * 100
    # verdicts (rules fixed before the run) and their margins
    M["r1_margin"] = 1.0 - max(dist)
    M["r2_v8"] = int(0.075 <= M["r2_max_abs"] < 0.085); M["r2_v8_margin"] = min(M["r2_max_abs"] - 0.075, 0.085 - M["r2_max_abs"])
    M["r2_v3"] = int(0.025 <= M["r2_mean_abs"] < 0.035); M["r2_v3_margin"] = min(M["r2_mean_abs"] - 0.025, 0.035 - M["r2_mean_abs"])
    M["r3_v3"] = int(0.035 <= M["r3_eq21_mean_dev"] < 0.045)
    M["r3_v3_margin"] = min(M["r3_eq21_mean_dev"] - 0.035, 0.045 - M["r3_eq21_mean_dev"])
    M["r3_factor_margin"] = min(M["r3_ratio1000_min_eq21"] - 1.5, M["r3_ratio1000_min_eq17"] - 1.5,
                                M["r3_ratio1000_max_eq21"] - 2.0, M["r3_ratio1000_max_eq17"] - 2.0)
    M["r4_apart_margin"] = M["r4_gap_minabslog_ge500"] - 0.10; M["r4_together_margin"] = 0.10 - M["r4_gap_maxabslog_le100"]
    M["r4_stokes_gap"] = abs(M["r4_stokes_closed_T"] / M["r4_stokes_general_T"] - 1)
    M["r4_inertial_gap"] = abs(M["r4_inertial_closed_T"] / M["r4_inertial_general_T"] - 1)
    M["r4_wy_gap"] = max(abs(M["r4_wy_index_viscous"] - M["r4_wy_closed_viscous"]), abs(M["r4_wy_index_inertial"] - M["r4_wy_closed_inertial"]))
    return M, raw


def check_computed(M, raw):
    """The page's values for every row of ``data/check_values.csv`` (names as in the file), from :func:`compute`."""
    C = {
        "F6_T": cf.f_stokes(0.4), "alpha16_T": cf.alpha16(0.4, 105.0), "F17_T": cf.f17(0.4, 105.0),
        "F17_phi06_Re1049p4": cf.f17(0.6, 1049.4), "F17_phi01_Re105": cf.f17(0.1, 105.0), "F17_phi05_Re21": cf.f17(0.5, 21.0),
        "F17_phi0_Re105": cf.f17(0.0, 105.0), "F17_phi0_printed_form_Re105": cf.f17_phi0_printed(105.0),
        "alpha_inf_T": cf.alpha_inf(0.4), "alpha16_T_Re1e12_over_alpha_inf": cf.alpha16(0.4, 1e12) / cf.alpha_inf(0.4),
        "F21_tang_T": cf.f21_tang(0.4, 105.0), "F43_tenneti_beetstra_norm_T": cf.f43_tenneti(0.4, 105.0),
        "F_ergun_T": cf.f_ergun(0.4, 105.0), "ergun_alpha_phi05": M["r1_ergun_alpha_phi05"],
        "hkl_alpha7_const_phi05": M["r1_fig2_const_phi05"], "hkl_dF8_phi05": M["r1_fig2_dF_phi05"],
        "hkl_Cd_dilute_inertial": 24 * cf.alpha7(0.0), "gibilaro_F00": 17.3 / 18, "gibilaro_Cd_inf": 24 * 0.336 / 18,
        "phi0_limit_coefficient": 0.413 * 8.4 / 24, "rz_beta_viscous": 4.65 - 1, "rz_beta_inertial": 2 * 2.4 - 1,
        "table2_cells": M["r2_cells"], "table2_top_max_abs": M["r2_max_abs"], "table2_top_mean_abs": M["r2_mean_abs"],
        "Fsim_T": M["r2_Fsim_T"], "Fsim_phi06_Re1049p4": M["r2_Fsim_phi06_Re1049"], "Fsim_phi01_Re105": raw["Fsim"][(105.0, 0.1)],
        "Fsim_rounding_band_max": M["r2_band_max"], "middle_row_eq6_max_abs_gap": M["r2_middle_max_gap"],
        "middle_row_eq6_cells_outside_rounding": M["r2_middle_outside"], "bottom_row_max_abs_gap": M["r2_bottom_max_gap"],
        "bottom_row_re21_ergun_cells_within_rounding": M["r2_bottom_re21_within"],
        "tang_eq21_vs_table3_mean_abs": M["r3_eq21_mean_dev"], "tang_eq21_vs_table3_max_abs": M["r3_eq21_max_dev"],
        "pairs_Re100_agree": M["r3_pairs100_agree"], "pairs_Re100_disagree": M["r3_pairs100_disagree"],
        "pairs_Re100_undecided": M["r3_pairs100_undecided"], "pairs_Re200_disagree": M["r3_pairs200_disagree"],
        "pairs_Re1000_disagree": M["r3_pairs1000_disagree"],
        "ratio_B_over_T_phi06_Re1049p4_eq21shift": raw["ratios"][(1049.4, 0.6)][0],
        "ratio_B_over_T_phi06_Re1049p4_eq17shift": raw["ratios"][(1049.4, 0.6)][2],
        "ratio_B_over_T_phi01_Re105_eq21shift": M["r3_ratio_phi01_Re105"], "ratio_B_over_T_T_eq21shift": M["r3_ratio_T"],
        "zscore_phi03_Re105_eq21shift": M["r3_z_phi03_Re105_eq21"], "zscore_phi03_Re105_eq17shift": M["r3_z_phi03_Re105_eq17"],
        "ratio_B_over_T_min_Re1049p4": M["r3_ratio1000_min_eq21"],
        "tenneti_over_tang_Re100_max": M["r3_ten_over_tang_max"], "tenneti_vs_tang_Re100_points_beyond_3sigma": M["r3_ten_below_count"],
        "tenneti_vs_tang_Re100_points": M["r3_ten_total"], "tenneti_over_tang_Re100_min": M["r3_ten_over_tang_min"],
        "tenneti_over_beetstra_data_Re105_max": M["r3_ten_over_beetstra_max"],
        "tenneti_over_beetstra_eq17_phi02_Re300": M["r3_ten_over_eq17_phi02_Re300"],
        "A18_T": M["r4_A18_T"], "rebed_F17_at_A18_T": M["r4_rebed_T"], "rebed_stokes_general_T": M["r4_stokes_general_T"],
        "rebed_stokes_closed_T": M["r4_stokes_closed_T"], "rebed_inertial_general_T": M["r4_inertial_general_T"],
        "rebed_inertial_closed_T": M["r4_inertial_closed_T"], "n0_stokes_phi0.1": M["r4_n0_phi0.1"],
        "n0_stokes_phi0.4": M["r4_n0_phi0.4"], "n0_stokes_phi0.6": M["r4_n0_phi0.6"], "n_inf_eq17_T": M["r4_n_inf_T"],
        "stokes_velocity_ratio_vs_rz465_T": M["r4_stokes_velocity_ratio_RZ"], "wy_type_index_viscous": M["r4_wy_index_viscous"],
        "wy_type_index_inertial": M["r4_wy_index_inertial"], "velocity_gap_phi06_Re1000": M["r4_gap_phi06_Re1000"],
        "velocity_gap_max": M["r4_gap_max"], "velocity_gap_max_abs_log_Re_le_100": M["r4_gap_maxabslog_le100"],
        "velocity_gap_min_abs_log_Re_ge_500": M["r4_gap_minabslog_ge500"], "rebed_F17_at_tang_phi06_Re1000": M["r4_rebed_phi06_Re1000"],
        "re_rz_tang_phi06_Re1000_SN": M["r4_rz_phi06_Re1000_SN"], "re_rz_tang_phi06_Re1000_eq17phi0": M["r4_rz_phi06_Re1000_eq17phi0"],
        "re_rz_tang_phi06_Re1000_White": M["r4_rz_phi06_Re1000_White"], "velocity_gap_phi04_Re100": M["r4_gap_phi04_Re100"],
        "rz_above_under_all_three_single_sphere_laws": M["r4_rz_above_eq17phi0"],
        "rz_same_position_under_all_three_single_sphere_laws": M["r4_rz_same_eq17phi0"],
    }
    for nm in ("SN", "eq17phi0", "White"):
        for w in ("in", "above", "below"):
            C[f"rz_position_{nm}_{w}"] = M[f"r4_rz_{nm}_{w}"]
    for Re in (21, 105, 210):
        C[f"phi02_Re{Re}_implied_wenyu_beta"] = M[f"r2_phi02_Re{Re}_beta_minus_assumed"] + 3.7
        C[f"phi02_Re{Re}_implied_ergun_b"] = M[f"r2_phi02_Re{Re}_implied_ergun_b"]
    return {k: float(v) for k, v in C.items()}

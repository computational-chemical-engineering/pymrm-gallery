"""Closed forms on the printed numbers of Chen et al. (2020): parameter sets, capacities,
electrode balance, the OCV path and its rounding bands, Table VI and eqs. 5-7, 18, 20, 22.

Every function takes the printed tables as string data frames (read with ``dtype=str``)
or the dictionaries built from them; nothing here loads files. Printed strings carry
their own half unit (:func:`half_unit`), which is how the rounding corners are formed.
"""

from __future__ import annotations

import numpy as np
from pymrm.checks import find_roots
from scipy.interpolate import PchipInterpolator

from model import F_CONST, R_GAS, d_e, ocp_n, ocp_p, sigma_e


def half_unit(s):
    """Half a unit of the last printed digit of the string ``s`` ("85.2e-6" -> 5e-8)."""
    s = s.strip()
    mant, _, exp = s.lower().partition("e")
    dec = len(mant.split(".")[1]) if "." in mant else 0
    return 0.5 * 10.0 ** (int(exp or 0) - dec)


def _num(s):
    return float(s)


def printed(t7, t9, txt, t6):
    """The printed numbers as strings, keyed by the page's names.

    Parameters
    ----------
    t7, t9, txt, t6 : pandas.DataFrame
        Tables VII, IX, the text numbers and Table VI, read with ``dtype=str``.
    """
    r7 = t7.set_index("key")
    r9 = t9.set_index("key")
    rt = txt.set_index("key")["value"]
    s = {}
    for key, cols in [("L", ("n", "s", "p")), ("R", ("n", "p")), ("eps", ("n", "s", "p")),
                      ("act", ("n", "p")), ("b", ("n", "s", "p")), ("Ds", ("n", "p")),
                      ("sigma_s", ("n", "p")), ("cmax", ("n", "p")), ("x0", ("n", "p")),
                      ("x100", ("n", "p")), ("m", ("n", "p"))]:
        for c in cols:
            s[f"{key}_{c}"] = r7.loc[key, {"n": "negative", "s": "separator", "p": "positive"}[c]]
    s["tplus"], s["ce0"] = r7.loc["tplus", "separator"], r7.loc["ce0", "separator"]
    s["length"], s["width"] = r7.loc["length", "positive"], r7.loc["width", "positive"]
    for key in ("Dsp", "Dsn", "cmax_p", "cmax_n", "xp100"):
        s[f"tuned_{key}"] = r9.loc[key, "simulations"]
        s[f"var_{key}"] = r9.loc[key, "variation_pct"]
    s["tuned_b"] = r9.loc["b", "simulations"]
    s["var_b"] = r9.loc["b", "variation_pct"]
    s["Dsn_C2"], s["Dsn_1p5C"] = r9.loc["Dsn_C2", "simulations"], r9.loc["Dsn_1p5C", "simulations"]
    for key in rt.index:
        s[key] = rt[key]
    s["table6"] = t6
    return s


def coefficients(s, key):
    """A printed coefficient list (semicolon-separated strings) as floats."""
    return [float(v) for v in s[key].split(";")]


def tabulated_de(c_dm3, d, scale=1.0, tail="end", floor_frac=0.1):
    """A diffusivity ``d_e(c, P)`` through measured points (``c_dm3`` in mol/dm3, ``d`` in m2/s).

    Monotone cubic (PCHIP) between the points; ``scale`` multiplies the readings (a
    sensitivity to their reading error). Outside the range of the points (the measurements
    cover only that range) ``tail="end"`` holds the end value and ``tail="linear"`` continues
    the line through the last two points on each side, bounded below by ``floor_frac`` times
    the smallest reading so that the diffusivity never becomes negative (the line through
    the last two readings reaches zero within the concentrations of the page's depletion
    runs). ``c`` is in mol/m3, as for :func:`model.d_e`.
    """
    if tail not in ("end", "linear"):
        raise ValueError(f"tail must be 'end' or 'linear', not {tail!r}")
    x, v = np.asarray(c_dm3, float), scale * np.asarray(d, float)
    f = PchipInterpolator(x, v, extrapolate=False)
    s_lo, s_hi = (v[1] - v[0]) / (x[1] - x[0]), (v[-1] - v[-2]) / (x[-1] - x[-2])
    floor = floor_frac * v.min()

    def d_e_tab(c, P):
        u = np.asarray(c, float) / 1000.0
        y = f(np.clip(u, x[0], x[-1]))
        if tail == "linear":
            y = np.where(u < x[0], v[0] + s_lo * (u - x[0]), np.where(u > x[-1], v[-1] + s_hi * (u - x[-1]), y))
            y = np.maximum(y, floor)
        return y
    return d_e_tab


def parameters(s, which="tuned", **change):
    """The model's parameter dictionary.

    Parameters
    ----------
    s : dict
        Printed strings (:func:`printed`).
    which : {"tuned", "measured"}
        "measured": Table VII as printed. "tuned": Table VII with the Table IX
        simulation values (D_s,n of 1C; c_max, x_p at 100 % SOC, b = 1.5).
    **change
        Any key replaced after the set is built (break rows and variants), for
        example ``b_n=2.91`` or ``Dsn=1.3e-14``. The material functions are keys too:
        ``ocp_n(x, Un_coef)``, ``ocp_p(x, Up_coef)``, ``d_e(c, P)``, ``sigma_e(c, P)``
        (default eqs. 9, 8, 23, 24 in ``model.py``; ``c`` in mol/m3). ``I1C`` is a current
        density and does not follow a changed ``area``.
    """
    f = lambda k: float(s[k])
    area = f("length") * f("width")
    P = dict(Ln=f("L_n"), Ls=f("L_s"), Lp=f("L_p"), Rn=f("R_n"), Rp=f("R_p"),
             eps_n=f("eps_n") / 100, eps_s=f("eps_s") / 100, eps_p=f("eps_p") / 100,
             act_n=f("act_n") / 100, act_p=f("act_p") / 100,
             b_n=f("b_n"), b_s=f("b_s"), b_p=f("b_p"), Dsn=f("Ds_n"), Dsp=f("Ds_p"),
             sig_n=f("sigma_s_n"), sig_p=f("sigma_s_p"), cmax_n=f("cmax_n"), cmax_p=f("cmax_p"),
             xn100=f("x100_n"), xp100=f("x100_p"), xn0=f("x0_n"), xp0=f("x0_p"),
             m_n=f("m_n"), m_p=f("m_p"), tplus=f("tplus"), ce0=f("ce0"), T=f("T"),
             area=area, I1C=f("I1C") / area, bv_factor=2.0,
             Up_coef=coefficients(s, "Up_coef"), Un_coef=coefficients(s, "Un_coef"),
             ocp_n=ocp_n, ocp_p=ocp_p, d_e=d_e, sigma_e=sigma_e,
             De_coef=coefficients(s, "De_coef")[:3], sigma_e_coef=coefficients(s, "sigma_e_coef"))
    if which == "tuned":
        b = f("tuned_b")
        P.update(Dsn=f("tuned_Dsn"), Dsp=f("tuned_Dsp"), cmax_n=f("tuned_cmax_n"),
                 cmax_p=f("tuned_cmax_p"), xp100=f("tuned_xp100"), b_n=b, b_s=b, b_p=b)
    if set(change) - set(P):
        raise ValueError(f"unknown parameter(s) {sorted(set(change) - set(P))}; the keys are {sorted(P)}")
    P.update(change)
    for k in ("eps_n", "eps_s", "eps_p", "act_n", "act_p"):
        if not 0 < P[k] < 1:
            raise ValueError(f"{k} = {P[k]:g}: volume fractions lie between 0 and 1")
    return P


# -- capacities and balance (C1) ----------------------------------------------------
def window(cmax, act, L, area, dx):
    """Charge (Ah) of one electrode between two stoichiometries ``dx`` apart."""
    return F_CONST * cmax * act * L * area * dx / 3600.0


def capacities(P):
    """Window capacities (Ah) between the printed 0 % and 100 % stoichiometries,
    the full capacities (dx = 1) and the balance quantities of a parameter set."""
    Qn = window(P["cmax_n"], P["act_n"], P["Ln"], P["area"], P["xn100"] - P["xn0"])
    Qp = window(P["cmax_p"], P["act_p"], P["Lp"], P["area"], P["xp0"] - P["xp100"])
    Qn_full = window(P["cmax_n"], P["act_n"], P["Ln"], P["area"], 1.0)
    Qp_full = window(P["cmax_p"], P["act_p"], P["Lp"], P["area"], 1.0)
    return dict(Qn=Qn, Qp=Qp, Qn_full=Qn_full, Qp_full=Qp_full, cell=min(Qn, Qp), NP=Qn / Qp,
                xp_at_xn0=P["xp100"] + Qn / Qp_full)


def capacity_corner(s, which, side, electrode, area_printed=False):
    """Window capacity (Ah) of one electrode with every printed input moved by half a
    unit in one direction: ``side=+1`` the largest, ``-1`` the smallest window. The plate
    area is length times width, or with ``area_printed`` the printed area itself."""
    def v(key):
        return float(s[key]) + side * half_unit(s[key])
    area = v("area") if area_printed else v("length") * v("width")
    pre = "tuned_" if which == "tuned" else ""
    if electrode == "n":
        cm = s[f"{pre}cmax_n"] if which == "tuned" else s["cmax_n"]
        dx = (float(s["x100_n"]) + side * half_unit(s["x100_n"])) - (float(s["x0_n"]) - side * half_unit(s["x0_n"]))
        return window(float(cm) + side * half_unit(cm), v("act_n") / 100, v("L_n"), area, dx)
    cm = s["tuned_cmax_p"] if which == "tuned" else s["cmax_p"]
    x100 = s["tuned_xp100"] if which == "tuned" else s["x100_p"]
    dx = (float(s["x0_p"]) + side * half_unit(s["x0_p"])) - (float(x100) - side * half_unit(x100))
    return window(float(cm) + side * half_unit(cm), v("act_p") / 100, v("L_p"), area, dx)


# -- OCV path and bands (C2, C3) ------------------------------------------------------
def ocv_path(P, Q):
    """Open-circuit voltage after ``Q`` Ah discharged from 100 % SOC (uniform particles)."""
    c = capacities(P)
    return (P["ocp_p"](P["xp100"] + Q / c["Qp_full"], P["Up_coef"])
            - P["ocp_n"](P["xn100"] - Q / c["Qn_full"], P["Un_coef"]))


def ocv_slope(P, Q):
    """dV_ocv/dQ (V/Ah) by complex step (exact to round-off)."""
    h = 1e-20
    return float(np.imag(ocv_path(P, Q + 1j * h)) / h)


def _cs(fun, x, c, i=None, wrt_x=False):
    """Complex-step derivative of ``fun(x, c)`` with respect to coefficient ``i`` or ``x``."""
    h = 1e-30
    if wrt_x:
        return float(np.imag(fun(x + 1j * h, c)) / h)
    cc = np.array(c, dtype=complex)
    cc[i] += 1j * h
    return float(np.imag(fun(x, cc)) / h)


def ocp_band(s, electrode, x, hx):
    """Linearised rounding band of U_k(x): sum over the printed coefficients of
    |dU/dc_i| times its half unit, plus |dU/dx| times ``hx``."""
    key, fun = ("Up_coef", ocp_p) if electrode == "p" else ("Un_coef", ocp_n)
    strs = s[key].split(";")
    c = [float(v) for v in strs]
    band = sum(abs(_cs(fun, x, c, i)) * half_unit(strs[i]) for i in range(len(c)))
    return band + abs(_cs(fun, x, c, wrt_x=True)) * hx


def ocp_slope(s, electrode, x):
    """dU_k/dx at ``x`` (complex step)."""
    key, fun = ("Up_coef", ocp_p) if electrode == "p" else ("Un_coef", ocp_n)
    return _cs(fun, x, coefficients(s, key), wrt_x=True)


def centre_band(s, x):
    """Band of U_+(x) from the half units of the two centres 0.3117 and 0.3120 alone."""
    strs = s["Up_coef"].split(";")
    c = [float(v) for v in strs]
    return sum(abs(_cs(ocp_p, x, c, i)) * half_unit(strs[i]) for i in (7, 10))


# -- Table VI and eqs. 5-7, 18, 20, 22, 3, 26 ----------------------------------------------
def table6(s):
    """Eq. 18 on every Table VI column: j0 = RT / (F S R_ct) in mA/cm2, the largest
    relative deviation from the printed j0, the smallest slack to the rounding bound
    (half units of R_ct, j0 and S, relative) and the Arrhenius energies (kJ/mol, a
    least-squares line of ln j0 on 1/T through the five printed j0)."""
    t6 = s["table6"]
    temps = [c for c in t6.columns if c.startswith("T")]
    TC = np.array([float(c[1:]) for c in temps])
    out = {"worst": 0.0, "slack": np.inf, "deviations": {}}
    for name, k in (("NMC", "p"), ("Graphite-SiOx", "n")):
        rows = t6[t6["electrode"] == name].set_index("quantity")
        Rs, js = [rows.loc["Rct", c] for c in temps], [rows.loc["j0", c] for c in temps]
        S = rows.loc["Rct", "area_cm2"]
        j = R_GAS * (TC + 273.15) / (F_CONST * float(S) * np.array([float(r) for r in Rs])) * 1e3
        jp = np.array([float(v) for v in js])
        rel = np.abs(j / jp - 1)
        bound = (np.array([half_unit(r) / float(r) for r in Rs]) + np.array([half_unit(v) / float(v) for v in js])
                 + half_unit(S) / float(S))
        out["worst"] = max(out["worst"], rel.max())
        out["slack"] = min(out["slack"], (bound - rel).min())
        out[f"j0_{k}_25C"] = j[0]
        out["deviations"][k] = rel
        slope = np.polyfit(1.0 / (TC + 273.15), np.log(jp), 1)[0]
        out[f"Ea_{k}"] = -slope * R_GAS / 1e3
        out[f"j0_{k}_printed_25C_A_m2"] = jp[0] * 10.0
    return out


def mu1_sphere():
    """First positive root of tan(mu) = mu (slowest mode of a sphere with no-flux surface)."""
    res = find_roots(lambda m: np.sin(m) - m * np.cos(m), 4.0, 5.0, n_scan=8, xtol=1e-15)
    if len(res["roots"]) != 1:
        raise RuntimeError(res["message"])
    return float(res["roots"][0])


def check_rows_closed(s):
    """Every A row of the check table from the printed strings."""
    f = lambda k: float(s[k])
    Pm, Pt = parameters(s, "measured"), parameters(s, "tuned")
    cm, ct = capacities(Pm), capacities(Pt)
    rows = {}
    area = Pt["area"]
    rows["A_area_m2"] = area
    rows["A_i1C_A_m2"] = Pt["I1C"]
    rows["A_areal_rated_mAh_cm2"] = f("rated_Ah") * 1000 / f("plating_area_p_cm2")
    rows["A_a_p_per_m"] = 3 * Pt["act_p"] / Pt["Rp"]
    rows["A_a_n_per_m"] = 3 * Pt["act_n"] / Pt["Rn"]
    De, sg, tp = coefficients(s, "De_coef"), coefficients(s, "sigma_e_coef"), coefficients(s, "tplus_coef")
    rows["A_De_1M_m2_s"] = sum(De)
    rows["A_kappa_1M_S_m"] = sum(sg)
    rows["A_tplus_1M"] = sum(tp)
    rows["A_Qn_window_meas_Ah"], rows["A_Qp_window_meas_Ah"] = cm["Qn"], cm["Qp"]
    rows["A_Qn_window_tuned_Ah"], rows["A_Qp_window_tuned_Ah"] = ct["Qn"], ct["Qp"]
    rows["A_Qn_full_tuned_Ah"], rows["A_Qp_full_tuned_Ah"] = ct["Qn_full"], ct["Qp_full"]
    rows["A_Qmeas_over_rated"] = cm["cell"] / f("rated_Ah")
    rows["A_Qtuned_over_rated"] = ct["cell"] / f("rated_Ah")
    rows["A_NP_window_meas"], rows["A_NP_window_tuned"] = cm["NP"], ct["NP"]
    rows["A_xp_at_xn0_tuned"], rows["A_xp_at_xn0_meas"] = ct["xp_at_xn0"], cm["xp_at_xn0"]
    rows["A_areal_neg_window_meas_mAh_cm2"] = cm["Qn"] / f("plating_area_p_cm2") * 1000
    rows["A_areal_pos_window_meas_mAh_cm2"] = cm["Qp"] / f("plating_area_p_cm2") * 1000
    rows["A_Qlim_meas_hi_corner_Ah"] = min(capacity_corner(s, "measured", +1, "n"),
                                           capacity_corner(s, "measured", +1, "p"))
    rows["A_Qn_window_tuned_lo_corner_Ah"] = capacity_corner(s, "tuned", -1, "n")
    rows["A_Qn_window_tuned_hi_corner_Ah"] = capacity_corner(s, "tuned", +1, "n")
    Up, Un = Pm["Up_coef"], Pm["Un_coef"]
    rows["A_ocv100_printed_V"] = ocp_p(Pm["xp100"], Up) - ocp_n(Pm["xn100"], Un)
    rows["A_ocv100_tuned_xp_V"] = ocp_p(Pt["xp100"], Up) - ocp_n(Pt["xn100"], Un)
    rows["A_ocv0_printed_V"] = ocp_p(Pm["xp0"], Up) - ocp_n(Pm["xn0"], Un)
    hx = lambda k: half_unit(s[k])
    rows["A_ocv100_band_V"] = ocp_band(s, "p", Pm["xp100"], hx("x100_p")) + ocp_band(s, "n", Pm["xn100"], hx("x100_n"))
    rows["A_ocv0_band_V"] = ocp_band(s, "p", Pm["xp0"], hx("x0_p")) + ocp_band(s, "n", Pm["xn0"], hx("x0_n"))
    rows["A_ocv100_centre_only_band_V"] = centre_band(s, Pm["xp100"])
    rows["A_Up_slope_at_0p2661_V"] = ocp_slope(s, "p", Pm["xp100"])
    rows["A_Un_slope_at_0p0279_V"] = ocp_slope(s, "n", Pm["xn0"])
    t6 = table6(s)
    rows["A_j0_p_25C_from_Rct_mA_cm2"], rows["A_j0_n_25C_from_Rct_mA_cm2"] = t6["j0_p_25C"], t6["j0_n_25C"]
    rows["A_TableVI_max_rel_dev"], rows["A_TableVI_min_slack_to_rounding"] = t6["worst"], t6["slack"]
    rows["A_Ea_p_kJ_mol_5pt"], rows["A_Ea_n_kJ_mol_5pt"] = t6["Ea_p"], t6["Ea_n"]
    ce_ref = Pm["ce0"]
    kp = 2 * t6["j0_p_printed_25C_A_m2"] / (Pm["cmax_p"] * np.sqrt(ce_ref))          # eq. 20
    kn = 2 * t6["j0_n_printed_25C_A_m2"] / (Pm["cmax_n"] * np.sqrt(ce_ref))
    rows["A_k_p_eq20"], rows["A_k_n_eq20"] = kp, kn
    rows["A_k_n_printed_over_eq20"], rows["A_k_p_printed_over_eq20"] = Pm["m_n"] / kn, Pm["m_p"] / kp
    rows["A_khat_p_from_printed_m"] = Pm["m_p"] * np.sqrt(ce_ref) / F_CONST                # eq. 22
    rows["A_khat_n_from_printed_m"] = Pm["m_n"] * np.sqrt(ce_ref) / F_CONST
    j0p = Pt["m_p"] * np.sqrt(ce_ref) * Pt["cmax_p"] * 0.5                                  # eq. 19 at x = 0.5
    j0n = Pt["m_n"] * np.sqrt(ce_ref) * Pt["cmax_n"] * 0.5
    rows["A_j0_p_model_half_A_m2"], rows["A_j0_n_model_half_A_m2"] = j0p, j0n
    rows["A_j0_p_model_over_TableVI"] = j0p / t6["j0_p_printed_25C_A_m2"]
    rows["A_j0_n_model_over_TableVI"] = j0n / t6["j0_n_printed_25C_A_m2"]
    rows["A_cmax_p_eq5"] = f("Mcoat_mg_cm2") * 10 / f("ma_g_mol") / (Pm["Lp"] * Pm["act_p"])   # g/m2 / (g/mol) / m
    rows["A_cmax_p_eq6"] = f("rho_g_cm3") * 1e6 / f("ma_g_mol")
    q7 = lambda Q: Q * 1e-3 * 3600 * 1e4 / (F_CONST * Pm["Ln"] * Pm["act_n"])                # mAh/cm2 -> C/m2
    rows["A_cmax_n_eq7"] = q7(f("Q_n_mAh_cm2"))
    rows["A_cmax_n_eq7_lo"] = q7(f("Q_n_mAh_cm2") - hx("Q_n_mAh_cm2"))
    rows["A_cmax_n_eq7_hi"] = q7(f("Q_n_mAh_cm2") + hx("Q_n_mAh_cm2"))
    mol_e = f("deli_mAh_cm2") * 1e-3 * 3600 / F_CONST
    rows["A_mol_e_4p7mAh_mol_cm2"] = mol_e
    rows["A_z_after_delithiation"] = 1 - mol_e / (f("loading_p_mg_cm2") * 1e-3 / f("ma_g_mol"))
    rows["A_mol_Li_ICP_mol_cm2"] = f("loading_p_mg_cm2") * 1e-3 / f("M_ICP_g_mol") * f("Li_ICP")
    for key in ("Dsp", "Dsn", "cmax_p", "cmax_n", "xp100"):
        e = {"Dsp": "Ds_p", "Dsn": "Ds_n", "cmax_p": "cmax_p", "cmax_n": "cmax_n", "xp100": "x100_p"}[key]
        rows[f"A_TableIX_var_{key}_pct"] = abs(f(f"tuned_{key}") - f(e)) / f(e) * 100
    for k in ("p", "s", "n"):
        rows[f"A_TableIX_var_b_{k}_pct"] = abs(f("tuned_b") - f(f"b_{k}")) / f(f"b_{k}") * 100
    for name, tau, eps in (("p", "tau_p", Pm["eps_p"]), ("n1", "tau_n1", Pm["eps_n"]),
                           ("n2", "tau_n2", Pm["eps_n"]), ("s", "tau_s", Pm["eps_s"])):
        rows[f"A_b_from_tau_{name}"] = 1 - np.log(f(tau)) / np.log(eps)                        # eq. 3
    for tag, P in (("meas", Pm), ("tuned", Pt)):
        for k in ("n", "s", "p"):
            rows[f"A_eps_b_{k}_{tag}"] = P[f"eps_{k}"] ** P[f"b_{k}"]
    mu = mu1_sphere()
    rows["A_mu1_sphere"] = mu
    rows["A_tau_relax_p_s"] = Pt["Rp"] ** 2 / (mu ** 2 * Pt["Dsp"])
    rows["A_tau_relax_n_1C_s"] = Pt["Rn"] ** 2 / (mu ** 2 * Pt["Dsn"])
    return rows

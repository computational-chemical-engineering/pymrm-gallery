"""Korsten and Hoffmann (1996): property correlations, the Table 2 audit and the three-phase model.

H. Korsten and U. Hoffmann, AIChE J. 42(5) (1996) 1350-1360, doi 10.1002/aic.690420515.
Units are the paper's: cm, s, g, mol, pressure in MPa, Henry coefficients in MPa cm3/mol.

Contents
--------
- printed constants and the correlations of eqs 24-37 (density, solubility, viscosity, molar volume,
  the mass-transfer correlations solved for the viscosity);
- ``audit``: the Table 2 fingerprints with rounding corners;
- ``model_params``: the parameter set of the standard run (eqs 23, 39, 41);
- ``surface``: the three algebraic surface balances (eqs 13-15) as one scalar root in the rate;
- ``ivp``: the model as an initial-value problem in z (scipy solve_ivp; the second route);
- ``TrickleBedFV``: the same model as first-order upwind finite volumes, solved for all cells at once
  by ``pymrm.newton`` with ``NumJac``;
- closed forms of the two limits L1 and L2.
No plotting and no data loading.
"""

import itertools
import math

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from pymrm import NumJac, compute_boundary_values, construct_convflux_upwind, construct_div, newton
from pymrm.checks import find_roots

# ---------------------------------------------------------------- constants
LBFT3 = 453.59237 / 30.48 ** 3     # g/cm3 per lb/ft3 (exact)
PSI = 6894.757293168               # Pa per psi (exact)
R_GAS = 8.314                      # MPa cm3/(mol K) (CHOSEN; not printed)
V_N = 22414.0                      # cm3/mol at 0 C and 101.325 kPa (CHOSEN; "Nl")
M_S = 32.06                        # g/mol, sulfur (CHOSEN; sulfur balance only)
T_C = 370.0                        # C, Table 2 set point (exact)
P_TOT = 10.0                       # MPa, Table 2 set point (exact)
T_K = T_C + 273.15
WHSV = 0.85 / 3600.0               # 1/s, Table 2
D_P = 0.172                        # cm, pellet diameter 1.72 mm (p. 1351)
L_BED = 66.5                       # cm, catalyst section (p. 1351)
CAT_G, TUBE_R = 160.0, 1.5         # g catalyst, cm tube radius (3 cm ID, p. 1351)
A_EQ28 = (-0.559729, -0.42947e-3, 3.07539e-3, 1.94593e-6, 0.835783)   # eq 28 (p. 1355)
B_EQ29 = (3.3670, 0.008470)        # eq 29 (p. 1355)
ALPHA1, ALPHA2 = 7.0, 0.4          # eq 30 (p. 1355), cm^-1.6
K_IN, A41, B41 = 0.67, 0.21, 1.40  # eq 41 (p. 1358); G_L in kg/(m2 s)
K4, M1_ORD, M2_ORD = 70000.0, 1.0, 0.45    # cm3/mol and orders (p. 1357)
NU1, NU2, NU4 = -1.0, -15.0, 9.0   # p. 1357
DH_ADS, E_A, K0_43 = 2761.0, 72500.0, 0.545e6   # J/mol, J/mol, eq 43 (p. 1359)

#: Keys of the printed strings: (table, quantity, column) of the printed-table CSV.
PRINTED_KEYS = {
    "d156": ("T1", "Density at 15.6 C", "value"), "d50": ("T1", "Density at 50 C", "value"),
    "M": ("T1", "Molecular weight (VPO)", "value"), "TMeABP_C": ("T1", "Mean average boiling point", "value"),
    "wS_pct": ("T1", "Ultimate analysis S", "value"),
    "GL_p": ("T2", "Mass flow G_L", "pilot"), "GL_i": ("T2", "Mass flow G_L", "industrial"),
    "D1": ("T2", "Diffusivity org. sulfur comp. D_1^L", "both"),
    "D2": ("T2", "Diffusivity hydrogen D_2^L", "both"),
    "D4": ("T2", "Diffusivity hydrogen sulfide D_4^L", "both"),
    "kLa2_p": ("T2", "Gas-liquid mass transfer hydrogen k_2^L a_L", "pilot"),
    "kLa2_i": ("T2", "Gas-liquid mass transfer hydrogen k_2^L a_L", "industrial"),
    "kLa4_p": ("T2", "Gas-liquid mass transfer hydrogen sulfide k_4^L a_L", "pilot"),
    "kLa4_i": ("T2", "Gas-liquid mass transfer hydrogen sulfide k_4^L a_L", "industrial"),
    "kSa1_p": ("T2", "Liquid-solid mass transfer org. sulfur comp. k_1^S a_S", "pilot"),
    "kSa1_i": ("T2", "Liquid-solid mass transfer org. sulfur comp. k_1^S a_S", "industrial"),
    "kSa2_p": ("T2", "Liquid-solid mass transfer hydrogen k_2^S a_S", "pilot"),
    "kSa2_i": ("T2", "Liquid-solid mass transfer hydrogen k_2^S a_S", "industrial"),
    "kSa4_p": ("T2", "Liquid-solid mass transfer hydrogen sulfide k_4^S a_S", "pilot"),
    "kSa4_i": ("T2", "Liquid-solid mass transfer hydrogen sulfide k_4^S a_S", "industrial"),
    "rate": ("T2", "Reaction rate nu_2 r", "both"),
    "k2S_p": ("T2", "H2 mass transfer k_2^S", "pilot"), "k2S_i": ("T2", "H2 mass transfer k_2^S", "industrial"),
    "lhs38": ("T2", "Left side of Eq. 38", "both"),
    "uL": ("F4", "Fig. 4 legend u_L", "both"), "uG": ("F4", "Fig. 4 legend u_G", "both"),
}


def printed_strings(table):
    """The printed strings by key, from the printed-table DataFrame (read with ``dtype=str``)."""
    idx = {(r.table, r.quantity, r.column): r.printed for r in table.itertuples()}
    return {k: idx[v] for k, v in PRINTED_KEYS.items()}


def half_unit(s):
    """Half a unit of the last printed digit of the string ``s`` ('7.05e-3' gives 5e-6)."""
    mant, _, exp = s.lower().partition("e")
    dec = len(mant.split(".")[1]) if "." in mant else 0
    return 0.5 * 10.0 ** (-dec + (int(exp) if exp else 0))


def corners(f, pr, names):
    """Minimum, maximum and nominal value of ``f(d)`` over every corner of the named printed inputs.

    Each named entry of the printed strings ``pr`` moves by plus or minus half a unit of its last
    digit (the corner rule, CHOSEN); the others keep their printed value.
    """
    base = {k: float(v) for k, v in pr.items()}
    vals = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(names)):
        d = dict(base)
        for s, n in zip(signs, names):
            d[n] = base[n] + s * half_unit(pr[n])
        vals.append(f(d))
    return min(vals), max(vals), f(base)


# ---------------------------------------------------------------- correlations (eqs 24-37)
def rho_standing_katz(rho0, p=P_TOT, t_c=T_C, pressure_term=True):
    """Liquid density, eqs 24-26 (Standing and Katz as the paper prints it), g/cm3.

    ``rho0`` is the density at 15.6 C in g/cm3 (converted to lb/ft3), p in MPa (to psia), T in C (to R).
    """
    r0 = rho0 / LBFT3
    pp = p * 1e6 / PSI
    dpp = ((0.167 + 16.181 * 10 ** (-0.0425 * r0)) * (pp / 1000)
           - 0.01 * (0.299 + 263 * 10 ** (-0.0603 * r0)) * (pp / 1000) ** 2) if pressure_term else 0.0
    t_r = (t_c + 273.15) * 1.8
    rp = r0 + dpp
    dpt = ((0.0133 + 152.4 * rp ** (-2.45)) * (t_r - 520)
           - (8.1e-6 - 0.0622 * 10 ** (-0.764 * rp)) * (t_r - 520) ** 2)
    return (rp - dpt) * LBFT3


def rho20(d156, d50):
    """Density at 20 C, linear between the printed 15.6 C and 50 C densities (CHOSEN)."""
    return d156 + (d50 - d156) * (20 - 15.6) / (50 - 15.6)


def lambda_h2(rho_20, t_c=T_C):
    """Hydrogen solubility, eq 28, Nl/(kg MPa); T in C, rho20 in g/cm3."""
    a0, a1, a2, a3, a4 = A_EQ28
    return a0 + a1 * t_c + a2 * t_c / rho_20 + a3 * t_c ** 2 + a4 / rho_20 ** 2


def lambda_h2s(t_c=T_C, unit="C"):
    """H2S solubility, eq 29, Nl/(kg MPa); the unit of T is not printed (CHOSEN: C)."""
    t = t_c if unit == "C" else t_c + 273.15
    return math.exp(B_EQ29[0] - B_EQ29[1] * t)


def henry(lam, rho, v_n=V_N):
    """Henry coefficient, eq 27, MPa cm3/mol (lambda Nl/(kg MPa), rho g/cm3: the factors 1000 cancel)."""
    return v_n / (lam * rho)


def mu_glaso(d156, t_c=T_C):
    """Glaso's dead-oil viscosity, eqs 31-32, mPa s, with the printed density as specific gravity (CHOSEN)."""
    t_r = (t_c + 273.15) * 1.8
    api = 141.5 / d156 - 131.5
    a = 10.313 * math.log10(t_r - 460) - 36.447
    return 3.141e10 * (t_r - 460) ** (-3.444) * math.log10(api) ** a


def molar_volume_oil(d156, tmeabp_c, m):
    """Molar volume at the normal boiling point, eqs 34-35 (Riazi-Daubert critical volume), cm3/mol."""
    vcm = 7.5214e-3 * ((tmeabp_c + 273.15) * 1.8) ** 0.2896 * d156 ** (-0.7666)   # ft3/lb
    return 0.285 * (vcm * m / LBFT3) ** 1.048


def mu_from_kla(kla, d, gl, rho, alpha1=ALPHA1, alpha2=ALPHA2):
    """Eq 30, kLa = alpha1 D (G_L/mu)^alpha2 (mu/(rho D))^(1/2), solved for mu (mPa s)."""
    return (kla * (rho * d) ** 0.5 / (alpha1 * d * gl ** alpha2)) ** (1.0 / (0.5 - alpha2)) * 100.0


def mu_from_ksa(ksa, d, a_s, gl, rho, re=0.5, sc=1.0 / 3.0):
    """Eq 36, kSa = 1.8 D a_S^2 (G_L/(a_S mu))^re (mu/(rho D))^sc, solved for mu (mPa s)."""
    if sc == re:                    # kSa does not depend on mu: no viscosity is implied
        return float("nan")
    x = ksa / (1.8 * d * a_s ** (2.0 - re) * gl ** re * (rho * d) ** (-sc))
    return x ** (1.0 / (sc - re)) * 100.0


def f_wetting(gl_kg):
    """Eq 41: k_app/k_in with 1/k_app = 1/k_in + A/G_L^B, G_L in kg/(m2 s)."""
    return 1.0 / (1.0 / K_IN + A41 / gl_kg ** B41) / K_IN


# ---------------------------------------------------------------- R1: the Table 2 audit
def audit(pr, ls_re_exponent=0.5, ls_sc_exponent=1.0 / 3.0, alpha1=ALPHA1, pressure_term=True,
          vN_ref_C=0.0, M1=None, d_p=D_P, r_gas=R_GAS, cat_g=CAT_G):
    """Every audit quantity of R1 and the text numbers of R6, from the printed strings ``pr``.

    The keyword arguments are the defects of the break table: the Reynolds and Schmidt exponents of
    eq 36, alpha1 of eq 30, the pressure term of eqs 24-26, the reference temperature of the normal
    volume v_N (C), the molar mass in the sulfur balance, the pellet diameter, R in the text numbers
    and the catalyst mass. Names follow the check-value table.
    """
    P = {k: float(v) for k, v in pr.items()}
    out = {}
    v_n = V_N * (273.15 + vN_ref_C) / 273.15
    rho_f = lambda d: rho_standing_katz(d["d156"], pressure_term=pressure_term)
    rho = rho_f(P)
    out["A_rhoL_eq24_26_gcc"] = rho
    out["A_rhoL_from_GL_over_uL_gcc"] = P["GL_p"] / P["uL"]
    out["A_rhoL_GLuL_lo"], out["A_rhoL_GLuL_hi"], _ = corners(lambda d: d["GL_p"] / d["uL"], pr, ["GL_p", "uL"])
    out["A_rhoL_eq_lo"], out["A_rhoL_eq_hi"], _ = corners(rho_f, pr, ["d156"])
    out["A_rhoL_eq_over_GLuL"] = rho / (P["GL_p"] / P["uL"])
    r20 = rho20(P["d156"], P["d50"])
    lam2, lam4 = lambda_h2(r20), lambda_h2s()
    out["A_rho20_gcc"] = r20
    out["A_lambda2_NL_per_kg_MPa"] = lam2
    out["A_lambda4_NL_per_kg_MPa"] = lam4
    out["A_lambda4_TinK_NL_per_kg_MPa"] = lambda_h2s(unit="K")
    out["A_H2_MPa_cm3_per_mol"] = henry(lam2, rho, v_n)
    out["A_H4_MPa_cm3_per_mol"] = henry(lam4, rho, v_n)
    c2s = P_TOT / henry(lam2, rho, v_n)
    out["A_c2star_10MPa_mol_per_cm3"] = c2s
    c2_38 = lambda d: 10 * d_p * d["rate"] / (3 * d["lhs38"])    # eq 38 solved for c2L
    out["A_c2L_from_eq38_lhs_mol_per_cm3"] = c2_38(P)
    out["A_c2L_eq38_lo"], out["A_c2L_eq38_hi"], _ = corners(c2_38, pr, ["rate", "lhs38"])
    out["A_c2star_lo"], out["A_c2star_hi"], _ = corners(
        lambda d: P_TOT / henry(lambda_h2(rho20(d["d156"], d["d50"])), rho_f(d), v_n), pr, ["d156", "d50"])
    out["A_c2star_over_c2L_eq38"] = c2s / c2_38(P)
    out["A_c2star_rho20_as_d156"] = P_TOT / henry(lambda_h2(P["d156"]), rho, v_n)
    # exponent fingerprint: G_L,ind from each pilot/industrial pair
    glo, ghi = [], []
    for k, ex in (("kLa2", ALPHA2), ("kLa4", ALPHA2), ("kSa1", ls_re_exponent), ("kSa2", ls_re_exponent),
                  ("kSa4", ls_re_exponent)):
        lo, hi, nom = corners(lambda d, k=k, ex=ex: d["GL_p"] * (d[k + "_i"] / d[k + "_p"]) ** (1 / ex),
                              pr, ["GL_p", k + "_i", k + "_p"])
        out[f"A_GLi_from_{k}"], out[f"A_GLi_from_{k}_lo"], out[f"A_GLi_from_{k}_hi"] = nom, lo, hi
        glo.append(lo)
        ghi.append(hi)
    out["A_GLi_common_lo"], out["A_GLi_common_hi"] = max(glo), min(ghi)
    out["A_GLi_common_gap_negative_means_overlap"] = max(glo) - min(ghi)
    out["A_GL_ratio_industrial_over_pilot"] = P["GL_i"] / P["GL_p"]
    # species fingerprint: ratios against powers of the diffusivity ratios
    dex = 1.0 - ls_sc_exponent                     # kSa ~ D^(1 - sc) at fixed mu, rho, a_S
    sp_rows = []
    for col in ("p", "i"):
        sp_rows += [
            (f"kLa2_over_kLa4_{col}", lambda d, c=col: d[f"kLa2_{c}"] / d[f"kLa4_{c}"], [f"kLa2_{col}", f"kLa4_{col}"],
             lambda d: (d["D2"] / d["D4"]) ** 0.5, ["D2", "D4"]),
            (f"kSa2_over_kSa1_{col}", lambda d, c=col: d[f"kSa2_{c}"] / d[f"kSa1_{c}"], [f"kSa2_{col}", f"kSa1_{col}"],
             lambda d: (d["D2"] / d["D1"]) ** dex, ["D2", "D1"]),
            (f"kSa4_over_kSa1_{col}", lambda d, c=col: d[f"kSa4_{c}"] / d[f"kSa1_{c}"], [f"kSa4_{col}", f"kSa1_{col}"],
             lambda d: (d["D4"] / d["D1"]) ** dex, ["D4", "D1"])]
    sp_rows.append(("aS_p_vs_aS_i", lambda d: d["kSa2_p"] / d["k2S_p"], ["kSa2_p", "k2S_p"],
                    lambda d: d["kSa2_i"] / d["k2S_i"], ["kSa2_i", "k2S_i"]))
    margins = []
    for name, fa, na, fb, nb in sp_rows:
        la, ha, va = corners(fa, pr, na)
        lb, hb, vb = corners(fb, pr, nb)
        out[f"A_sp_{name}_printed"], out[f"A_sp_{name}_predicted"] = va, vb
        out[f"A_sp_{name}_overlap_margin"] = min(ha, hb) - max(la, lb)    # >= 0: the intervals overlap
        margins.append(out[f"A_sp_{name}_overlap_margin"])
    out["A_sp_count_overlap"] = int(sum(m >= 0 for m in margins))
    out["A_sp_count_total"] = len(margins)
    out["_sp_margins"] = margins
    a_s_p, a_s_i = P["kSa2_p"] / P["k2S_p"], P["kSa2_i"] / P["k2S_i"]
    out["A_aS_pilot_per_cm"], out["A_aS_industrial_per_cm"] = a_s_p, a_s_i
    out["A_eps_implied_eq37_pilot"] = 1 - a_s_p * d_p / 6          # eq 37: a_S = 6 (1 - eps)/d_P
    # one viscosity: mu from every coefficient, with corners
    mu = {}
    for k, dn in (("kLa2", "D2"), ("kLa4", "D4")):
        for col in ("p", "i"):
            names = [f"{k}_{col}", dn, "d156"] + (["GL_p"] if col == "p" else [])
            mu[f"{k}_{col}"] = corners(lambda d, k=k, dn=dn, col=col: mu_from_kla(
                d[f"{k}_{col}"], d[dn], d[f"GL_{col}"], rho_f(d), alpha1=alpha1), pr, names)
    for s, dn in (("1", "D1"), ("2", "D2"), ("4", "D4")):
        for col in ("p", "i"):
            names = list(dict.fromkeys([f"kSa{s}_{col}", dn, f"kSa2_{col}", f"k2S_{col}", "d156"]
                                       + (["GL_p"] if col == "p" else [])))
            mu[f"kSa{s}_{col}"] = corners(lambda d, s=s, dn=dn, col=col: mu_from_ksa(
                d[f"kSa{s}_{col}"], d[dn], d[f"kSa2_{col}"] / d[f"k2S_{col}"], d[f"GL_{col}"], rho_f(d),
                re=ls_re_exponent, sc=ls_sc_exponent), pr, names)
    mu["D1_tyn_calus"] = corners(lambda d: 8.93e-8 * molar_volume_oil(d["d156"], d["TMeABP_C"], d["M"])
                                 ** (0.267 - 0.433) * T_K / d["D1"], pr, ["D1", "d156", "TMeABP_C", "M"])
    order = ["kLa2_p", "kLa4_p", "kLa2_i", "kLa4_i", "kSa1_p", "kSa1_i", "kSa2_p", "kSa2_i", "kSa4_p",
             "kSa4_i", "D1_tyn_calus"]
    for k in order:
        lo, hi, nom = mu[k]
        out[f"A_mu_{k}_mPas"], out[f"A_mu_{k}_lo"], out[f"A_mu_{k}_hi"] = nom, lo, hi
    out["A_mu_common_lo_mPas"] = max(v[0] for v in mu.values())
    out["A_mu_common_hi_mPas"] = min(v[1] for v in mu.values())
    out["A_mu_common_gap_negative_means_overlap"] = out["A_mu_common_lo_mPas"] - out["A_mu_common_hi_mPas"]
    ten = [k for k in order if k != "D1_tyn_calus"]
    lo10, hi10 = max(mu[k][0] for k in ten), min(mu[k][1] for k in ten)
    mug = mu_glaso(P["d156"])
    out["A_mu_common_noD1_lo_mPas"], out["A_mu_common_noD1_hi_mPas"] = lo10, hi10
    out["A_mu_glaso_lowpressure_mPas"] = mug
    out["A_mu_common_noD1_gap_negative_means_overlap"] = lo10 - hi10
    out["A_mu_common_noD1_lo_over_glaso"], out["A_mu_common_noD1_hi_over_glaso"] = lo10 / mug, hi10 / mug
    out["A_mu_D1_hi_minus_common_noD1_lo"] = mu["D1_tyn_calus"][1] - lo10
    out["A_mu_D1_over_glaso"] = mu["D1_tyn_calus"][2] / mug
    out["_mu_intervals"] = {k: mu[k] for k in order}
    v_l = molar_volume_oil(P["d156"], P["TMeABP_C"], P["M"])
    out["A_vL_eq34_35_cm3_per_mol"] = v_l
    for j, dn in (("2", "D2"), ("4", "D4")):
        v_j = v_l * (P["D1"] / P[dn]) ** (1 / 0.433)          # eq 33: D ~ v^-0.433 at fixed mu, T
        out[f"A_v{j}_implied_by_D1_D{j}_cm3_per_mol"] = v_j
        out[f"A_vc{j}_implied_cm3_per_mol"] = (v_j / 0.285) ** (1 / 1.048)
    lo, hi, nom = corners(lambda d: (d["D2"] / d["D4"]) ** (1 / 0.433), pr, ["D2", "D4"])
    out["A_v4_over_v2_implied"], out["A_v4_over_v2_implied_lo"], out["A_v4_over_v2_implied_hi"] = nom, lo, hi
    out["A_eq38_lhs_over_k2S_pilot"] = P["lhs38"] / P["k2S_p"]
    out["A_eq38_lhs_over_k2S_industrial"] = P["lhs38"] / P["k2S_i"]
    # text numbers (R6)
    kr = math.exp(DH_ADS / r_gas * (1 / (T_K + 20) - 1 / T_K))
    out["A_K4_390_over_370"] = kr
    out["A_K4_drop_pct_rel_370"] = 100 * (1 - kr)
    out["A_K4_drop_pct_rel_390"] = 100 * (1 / kr - 1)
    kk = math.exp(E_A / r_gas * (1 / T_K - 1 / (T_K + 20)))
    out["A_k_390_over_370_eq43"] = kk
    out["A_k_rise_over_K4_drop"] = (kk - 1) / (1 - kr)
    out["A_k_eq43_at_370C"] = K0_43 * math.exp(-E_A / (r_gas * T_K))
    out["A_K0_if_K4_at_370C"] = K4 / math.exp(DH_ADS / (r_gas * T_K))
    out["A_Lb_over_dp"] = L_BED / d_p
    m1 = P["M"] if M1 is None else M1
    out["A_nu4_sulfur_balance"] = m1 / M_S
    out["A_nu4_fitted_over_balance"] = NU4 / (m1 / M_S)
    for wh in (0.85, 0.90, 4.58):
        out[f"A_fw_eq41_WHSV_{wh:.2f}".replace(".", "p")] = f_wetting(P["GL_p"] * 10 * wh / 0.85)
    out["A_fw_eq41_industrial_GL4"] = f_wetting(P["GL_i"] * 10)
    out["A_GLp_from_WHSV_160g_3cm"] = 0.85 * cat_g / 3600 / (math.pi * TUBE_R ** 2)
    out["A_area_implied_by_GL_WHSV_160g_cm2"] = 0.85 * cat_g / 3600 / P["GL_p"]
    out["rbz_160g"] = cat_g / (math.pi * TUBE_R ** 2 * L_BED)
    return out


# ---------------------------------------------------------------- the model's parameters
def _require_kapp_with_T(over):
    """Refuse a changed temperature without the rate constant at that temperature."""
    if over.get("T", T_K) == T_K:
        return
    if "kapp" not in over:
        raise ValueError("model_params holds the values of 370 C: for another T give kapp at that temperature "
                         "(and uL, uG, H2, H4, c10 and the film coefficients) with it")


def model_params(pr, lambda4_unit="C", **over):
    """The parameter set of the standard run (cgs; p in MPa) from the printed strings.

    Table 2 pilot coefficients, the Fig. 4 legend's u_L and u_G, eq 41's k_app at the pilot G_L,
    rho_b zeta = G_L/(WHSV L) (CHOSEN), Henry coefficients of eqs 27-29, c10 of eq 23 with M1 = M.
    ``over`` replaces entries (``kLa4=...``, ``K4=...``, ``inf=("gl4",)``). The values are those of 370 C,
    10 MPa and the pilot liquid flow: a changed ``T`` is refused without ``kapp``, because ``T`` alone
    changes only the gas term of the model.
    """
    _require_kapp_with_T(over)
    P = {k: float(v) for k, v in pr.items()}
    rho = rho_standing_katz(P["d156"])
    q = dict(uL=P["uL"], uG=P["uG"], L=L_BED, rbz=P["GL_p"] / (WHSV * L_BED),
             kapp=K_IN * f_wetting(P["GL_p"] * 10.0), K4=K4, m1=M1_ORD, m2=M2_ORD,
             nu1=NU1, nu2=NU2, nu4=NU4, kLa2=P["kLa2_p"], kLa4=P["kLa4_p"], kSa1=P["kSa1_p"],
             kSa2=P["kSa2_p"], kSa4=P["kSa4_p"],
             H2=henry(lambda_h2(rho20(P["d156"], P["d50"])), rho),
             H4=henry(lambda_h2s(unit=lambda4_unit), rho),
             c10=rho * P["wS_pct"] / 100 / P["M"], p20=P_TOT, T=T_K, inf=())
    q.update(over)
    return q


def u_gas_ideal(phi, gl):
    """Superficial gas velocity (cm/s) of pure H2 at gas/oil ratio ``phi`` (Nl/kg), ideal gas (CHOSEN)."""
    return phi * gl * 1e-3 / (V_N / 1000.0) * R_GAS * T_K / P_TOT


def rate(q, c1s, c2s, c4s):
    """Eq 39 per bed volume, mol/(cm3 s): rho_b zeta k_app c1S^m1 c2S^m2 / (1 + K4 c4S)^2.

    The fractional power is taken of max(c2S, 0): only a rejected trial state of an iteration can have
    c2S < 0; a converged state has c2S near 6e-4 mol/cm3 and the guard is inactive.
    """
    return q["rbz"] * q["kapp"] * c1s ** q["m1"] * np.maximum(c2s, 0.0) ** q["m2"] / (1 + q["K4"] * c4s) ** 2


def surface(q, c1, c2, c4):
    """Eqs 13-15 at one point: the rate and the three surface concentrations (scalar root in r)."""
    inf = set(q["inf"])
    if c1 <= 0.0:
        return 0.0, c1, c2, c4

    def conc(r):
        return (c1 if "ls1" in inf else c1 + q["nu1"] * r / q["kSa1"],
                c2 if "ls2" in inf else c2 + q["nu2"] * r / q["kSa2"],
                c4 if "ls4" in inf else c4 + q["nu4"] * r / q["kSa4"])
    hi = float(rate(q, c1, c2, max(c4, 0.0)))
    if "ls1" not in inf:
        hi = min(hi, q["kSa1"] * c1 / -q["nu1"])
    if "ls2" not in inf and q["nu2"] < 0:
        hi = min(hi, q["kSa2"] * c2 / -q["nu2"])
    g = lambda r: r - float(rate(q, *conc(r)))
    r = hi if g(hi) <= 0.0 else brentq(g, 0.0, hi, xtol=1e-300, rtol=8.9e-16, maxiter=500)
    return (r,) + conc(r)


# ---------------------------------------------------------------- second route: solve_ivp
def beta(q):
    """u_G/(R T), mol/(cm2 s MPa)."""
    return q["uG"] / (R_GAS * q["T"])


def _rhs(q):
    b, uL, inf = beta(q), q["uL"], set(q["inf"])

    def f(z, y):
        t2, t4, c1, c2, c4 = y
        if "gl2" in inf:
            c2 = t2 / (b * q["H2"] + uL)
        if "gl4" in inf:
            c4 = t4 / (b * q["H4"] + uL)
        r = surface(q, c1, c2, c4)[0]
        out = np.empty(5)
        out[2] = q["nu1"] * r / uL
        for j, (i_g, i_l, H, k) in enumerate(((0, 3, "H2", "kLa2"), (1, 4, "H4", "kLa4"))):
            nu = q["nu2"] if j == 0 else q["nu4"]
            if ("gl2", "gl4")[j] in inf:
                out[i_g], out[i_l] = nu * r, 0.0
            else:
                J = q[k] * (y[i_g] / q[H] - (c2 if j == 0 else c4))
                out[i_g], out[i_l] = -J / b, (J + nu * r) / uL
        return out
    return f


def ivp_inlet(q):
    """Inlet state of the second route: p2 = p20 (pure H2), p4 = 0, c1 = c10, c2L = p20/H2, c4L = 0."""
    c20 = q["p20"] / q["H2"]
    y = np.array([q["p20"], 0.0, q["c10"], c20, 0.0])
    if "gl2" in q["inf"]:
        y[0] = beta(q) * q["p20"] + q["uL"] * c20       # the transported total of E12
    return y


def ivp_physical(q, y):
    """(p2, p4, c1L, c2L, c4L) from a second-route state (undoes the totals of E12)."""
    b = beta(q)
    p2, p4, c1, c2, c4 = y
    if "gl2" in q["inf"]:
        c2 = p2 / (b * q["H2"] + q["uL"]); p2 = q["H2"] * c2
    if "gl4" in q["inf"]:
        c4 = p4 / (b * q["H4"] + q["uL"]); p4 = q["H4"] * c4
    return np.array([p2, p4, c1, c2, c4])


def ivp(q, zs=None, method="Radau", events=False, rtol=1e-11, atol=1e-22):
    """The model as an initial-value problem (scipy solve_ivp), states at the positions ``zs``.

    With ``events`` the maximum of c4L is located as the downward zero of dc4L/dz. Returns the
    physical states at ``zs`` and the event list [(z, state)].

    Raises
    ------
    RuntimeError
        When the integrator does not succeed.
    """
    f = _rhs(q)
    zs = [q["L"]] if zs is None else list(zs)
    ev = None
    if events:
        ev = lambda z, y: f(z, y)[4]
        ev.direction = -1.0
    y, z0, out, evs = ivp_inlet(q), 0.0, [], []
    for z1 in zs:
        s = solve_ivp(f, [z0, z1], y, method=method, rtol=rtol, atol=atol, events=ev)
        if s.status != 0:
            raise RuntimeError(f"solve_ivp {method}: {s.message}")
        if events:
            evs += [(zt, ivp_physical(q, yt)) for zt, yt in zip(s.t_events[0], s.y_events[0])]
        y, z0 = s.y[:, -1], z1
        out.append(ivp_physical(q, y))
    return out, evs


def s_ppm(q, c1):
    """Outlet sulfur in wt ppm: 20000 c1/c10 (constant liquid density, as the figures' axes)."""
    return 20000.0 * c1 / q["c10"]


def s_ivp(q, method="LSODA"):
    """Outlet sulfur (ppm) by the second route."""
    return s_ppm(q, ivp(q, method=method)[0][-1][2])


# ---------------------------------------------------------------- the pymrm route
class TrickleBedFV:
    """The three-phase model as first-order upwind finite volumes, solved for all cells by ``newton``.

    Layout ``(N, 8)``: fields p2, p4 (gas, MPa), c1L, c2L, c4L (liquid), c1S, c2S, c4S (surface).
    Concentrations are unknowns in mol/m3 (1e6 times mol/cm3) so that NumJac's absolute step of 1e-6
    is a small secant (the unknowns lie between about 1e-2 and 600). An infinite gas-liquid coefficient
    (``"gl2"``, ``"gl4"`` in ``q["inf"]``) replaces the gas field by the total T_j = beta p_j + u_L c_jL
    (unknown T_j/beta) and the liquid row by the algebraic c_jL = T_j/(beta H_j + u_L); an infinite
    liquid-solid coefficient (``"ls1"``...) sets c_iS = c_iL. The surface rows are algebraic in every
    cell (S10).

    Parameters
    ----------
    q : dict
        Model parameters (``model_params``).
    n : int
        Number of cells; the grid is z_f = L (exp(beta_map xi) - 1)/(exp(beta_map) - 1) on uniform xi.
    beta_map : float
        Grid stretching (CHOSEN 4: 81 of 200 cells in the first 5 cm).
    quadrature : {"implicit", "trapezoid", "lagged"}
        Source rule of the transported rows: the cell value (the page's scheme), the mean of the cell
        and its upstream neighbour (second order; a break row of the order window), or the liquid H2
        and H2S sources nu_j r taken from the upstream cell while c1L keeps its own (a break row of
        the discrete invariants).
    """

    NF = 8

    def __init__(self, q, n, beta_map=4.0, quadrature="implicit"):
        self.q, self.n, self.quadrature = q, n, quadrature
        xi = np.linspace(0.0, 1.0, n + 1)
        self.z_f = q["L"] * (np.exp(beta_map * xi) - 1) / (np.exp(beta_map) - 1)
        self.z_c = 0.5 * (self.z_f[1:] + self.z_f[:-1])
        self.shape = (n, self.NF)
        inf = set(q["inf"])
        self.inf = inf
        b = beta(q)
        self.b = b
        # cgs value per unknown unit: MPa, or T/beta for a total; mol/m3 = 1e-6 mol/cm3
        self.sc = np.array([1.0, 1.0] + [1e-6] * 6)
        # convective velocity per field in the scaled unknowns; algebraic rows carry none
        v = np.array([b, b, q["uL"], q["uL"], q["uL"], 0.0, 0.0, 0.0])
        for j, (tag, il) in enumerate((("gl2", 3), ("gl4", 4))):
            if tag in inf:
                v[j], v[il] = b, 0.0          # d(T_j/beta)/dz times beta = nu_j r; c_jL algebraic
        self.v = v
        self.u_in = self._inlet()
        one, zero = np.ones(self.NF), np.zeros(self.NF)
        # z = 0: inlet values, b c = d (Dirichlet); z = L: pure outflow, the face carries the last cell.
        self.bc = ({"a": zero, "b": one, "d": self.u_in}, {"outflow": True})
        conv, g = construct_convflux_upwind(self.shape, self.z_f, self.z_c, self.bc, v=v, axis=0)
        div = construct_div(self.shape, self.z_f, nu=0, axis=0)        # Cartesian (plug flow in z)
        self.A = div @ conv
        g = div @ g
        self.g = np.asarray(g.todense()).ravel() if hasattr(g, "todense") else np.asarray(g).ravel()
        self.jac = NumJac(self.shape)          # last axis in full: the source is pointwise
        tr = (v > 0).astype(float)
        self.tr_mask = tr                       # transported rows
        self.Dtr = sp.diags_array(np.tile(tr, n), format="csc")
        if quadrature != "implicit":
            self.Sh = sp.kron(sp.diags_array(np.ones(n - 1), offsets=-1, shape=(n, n), format="csc"),
                              sp.eye_array(self.NF, format="csc"), format="csc")
            self.u_in_full = self._inlet(full=True)
        self.u = None

    # -- state conversions -------------------------------------------------------------
    def _inlet(self, full=False):
        q = self.q
        c20 = q["p20"] / q["H2"]
        u = np.array([q["p20"], 0.0, q["c10"] * 1e6, c20 * 1e6, 0.0, q["c10"] * 1e6, c20 * 1e6, 0.0])
        if "gl2" in self.inf:
            u[0] = (self.b * q["p20"] + q["uL"] * c20) / self.b
        if full:                                # inlet surface values by the scalar root (upstream of cell 0)
            _, c1s, c2s, c4s = surface(q, q["c10"], c20, 0.0)
            u[5:] = np.array([c1s, c2s, c4s]) * 1e6
        return u

    def physical(self, u):
        """(p2, p4, c1L, c2L, c4L, c1S, c2S, c4S) in MPa and mol/cm3 from scaled unknowns (..., 8)."""
        q, b = self.q, self.b
        y = np.array(u, dtype=float) * self.sc
        if "gl2" in self.inf:
            y[..., 3] = b * u[..., 0] / (b * q["H2"] + q["uL"]); y[..., 0] = q["H2"] * y[..., 3]
        if "gl4" in self.inf:
            y[..., 4] = b * u[..., 1] / (b * q["H4"] + q["uL"]); y[..., 1] = q["H4"] * y[..., 4]
        return y

    # -- residual ------------------------------------------------------------------------
    def _terms(self, u):
        """Pointwise source of every row, split into the part taken at the cell and the part that a
        non-implicit quadrature shifts to the upstream cell. Both are scaled like the unknowns."""
        q, b, inf = self.q, self.b, self.inf
        y = np.asarray(u, dtype=float) * self.sc
        p2, p4, c1, c2, c4, c1s, c2s, c4s = (y[..., i] for i in range(8))
        if "gl2" in inf:
            c2 = b * u[..., 0] / (b * q["H2"] + q["uL"])
        if "gl4" in inf:
            c4 = b * u[..., 1] / (b * q["H4"] + q["uL"])
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            r = rate(q, c1s, c2s, c4s)
        s = np.zeros_like(y)
        s[..., 2] = q["nu1"] * r / 1e-6
        for j, (tag, il, H, k, nu) in enumerate((("gl2", 3, "H2", "kLa2", q["nu2"]),
                                                  ("gl4", 4, "H4", "kLa4", q["nu4"]))):
            cl = c2 if j == 0 else c4
            if tag in inf:
                s[..., j] = nu * r                # beta d(T/beta)/dz = dT/dz = nu r
                s[..., il] = -(y[..., il] - cl) / 1e-6 * q["uL"]     # algebraic: c_jL = T_j/(beta H_j + u_L)
            else:
                J = q[k] * ((p2 if j == 0 else p4) / q[H] - cl)
                s[..., j] = -J                    # beta dp/dz = -J (MPa unknown)
                s[..., il] = (J + nu * r) / 1e-6
        for i, (tag, k, nu, cl) in enumerate((("ls1", "kSa1", q["nu1"], c1), ("ls2", "kSa2", q["nu2"], c2),
                                               ("ls4", "kSa4", q["nu4"], c4))):
            cs = y[..., 5 + i]
            if tag in inf:
                s[..., 5 + i] = -(cs - cl) / 1e-6 * q[k]
            else:
                s[..., 5 + i] = -(q[k] * (cl - cs) + nu * r) / 1e-6
        shifted = np.zeros_like(y)
        if self.quadrature == "trapezoid":
            shifted = 0.5 * s * self.tr_mask
            s = s - shifted
        elif self.quadrature == "lagged":
            for tag, ig, il, nu in (("gl2", 0, 3, q["nu2"]), ("gl4", 1, 4, q["nu4"])):
                i_ = ig if tag in inf else il
                rr = nu * r / (1.0 if tag in inf else 1e-6)
                shifted[..., i_] = rr
                s[..., i_] -= rr
        return s, shifted

    def residual(self, x):
        u = x.reshape(self.shape)
        s, J = self.jac(lambda w: self._terms(w)[0], u)
        res = self.A @ x + self.g - s.ravel()
        jac = self.A - J
        if self.quadrature != "implicit":
            sh, Jsh = self.jac(lambda w: self._terms(w)[1], u)
            up = np.vstack([self._terms(self.u_in_full[None, :])[1], sh[:-1]])
            res = res - up.ravel()
            jac = jac - self.Sh @ Jsh
        return res, jac

    def initial_guess(self):
        """Flat inlet state, surface values equal to the liquid values."""
        u = np.broadcast_to(self.u_in, self.shape).copy()
        u[:, 5:] = u[:, 2:5]
        return u

    def solve(self, guess=None, tol=1e-11, maxfev=80):
        """All cells at once by ``newton`` (``NumJac`` Jacobian, sparse LU).

        Raises
        ------
        RuntimeError
            When newton raises or does not succeed, or the state is not finite.
        """
        x0 = (self.initial_guess() if guess is None else np.asarray(guess, dtype=float)).ravel()
        try:
            sol = newton(self.residual, x0, tol=tol, maxfev=maxfev, stagnation=True,
                         lin_solver_kwargs={"permc_spec": "NATURAL"})
        except Exception as e:                       # NewtonBreakdown and friends
            raise RuntimeError(f"newton raised (N = {self.n}): {e}") from e
        if not sol.success or not np.all(np.isfinite(sol.x)):
            raise RuntimeError(f"newton failed (N = {self.n}): {sol.message}")
        self.u, self.nit = sol.x.reshape(self.shape), sol.nit if hasattr(sol, "nit") else None
        return self.u

    # -- read-outs -----------------------------------------------------------------------
    def cells(self):
        """Physical cell values (N, 8) at the cell centres ``z_c``."""
        return self.physical(self.u)

    def outlet(self):
        """Physical outlet face values (8,) under the z boundary conditions."""
        out = compute_boundary_values(self.u, self.z_f, self.z_c, self.bc, axis=0)
        return self.physical(np.asarray(out[2]).reshape(self.NF))

    def invariants(self):
        """Relative residuals per cell of the two linear invariants E13 (H2S, H2)."""
        q, b = self.q, self.b
        y = self.cells()
        c20 = q["p20"] / q["H2"]
        inv4 = (b * y[:, 1] + q["uL"] * y[:, 4] + q["nu4"] * q["uL"] * (y[:, 2] - q["c10"])) / (q["nu4"] * q["uL"] * q["c10"])
        inv2 = (b * (y[:, 0] - q["p20"]) + q["uL"] * (y[:, 3] - c20) + q["nu2"] * q["uL"] * (y[:, 2] - q["c10"])) / (b * q["p20"])
        return inv4, inv2

    def summary(self, extrema=True):
        """Outlet sulfur, outlet p4, the c4L maximum (z, value), and c4L/c4* at L/2 and at the outlet.

        The maximum is the root of the derivative of the not-a-knot cubic spline through the cell values,
        by ``find_roots`` in the bracket of the discrete argmax plus or minus three cells (raises unless
        exactly one root); values at L/2 from the same splines.
        """
        q = self.q
        y, yo = self.cells(), self.outlet()
        if not extrema:
            return dict(S_out=s_ppm(q, yo[2]), p4_out=yo[1])
        c4 = y[:, 4] / 1e-6
        cs = CubicSpline(self.z_c, c4)
        i = int(np.argmax(c4))
        if i == 0 or i == self.n - 1:          # at or beyond a domain end: no interior maximum
            nan = float("nan")
            return dict(S_out=s_ppm(q, yo[2]), p4_out=yo[1], c4max_z=nan, c4max=nan, c4max_over_eq=nan,
                        sat4_mid=float(CubicSpline(self.z_c, y[:, 4])(0.5 * q["L"]))
                        / (float(CubicSpline(self.z_c, y[:, 1])(0.5 * q["L"])) / q["H4"]),
                        sat4_out=yo[4] / (yo[1] / q["H4"]), sat2_mid=nan)
        a, bb = self.z_c[max(i - 3, 0)], self.z_c[min(i + 3, self.n - 1)]
        roots = find_roots(lambda z: float(cs(z, 1)), a, bb, n_scan=16, xtol=1e-14)["roots"]
        if len(roots) != 1:
            raise RuntimeError(f"{len(roots)} roots of dc4L/dz near the discrete maximum")
        zm = roots[0]
        sp4 = CubicSpline(self.z_c, y[:, 1])
        mid = 0.5 * q["L"]
        return dict(S_out=s_ppm(q, yo[2]), p4_out=yo[1], c4max_z=zm, c4max=float(cs(zm)) * 1e-6,
                    c4max_over_eq=float(cs(zm)) * 1e-6 / (float(sp4(zm)) / q["H4"]),
                    sat4_mid=float(cs(mid)) * 1e-6 / (float(sp4(mid)) / q["H4"]),
                    sat4_out=yo[4] / (yo[1] / q["H4"]),
                    sat2_mid=float(CubicSpline(self.z_c, y[:, 3])(mid)) / (float(CubicSpline(self.z_c, y[:, 0])(mid)) / q["H2"]))


def regrid(fv_coarse, fv_fine):
    """Initial guess on a finer grid: the coarse cell values interpolated in z."""
    u = fv_coarse.u
    return np.column_stack([np.interp(fv_fine.z_c, fv_coarse.z_c, u[:, k]) for k in range(u.shape[1])])


def s_fv(q, n, quadrature="implicit", guess_from=None, beta_map=4.0):
    """One finite-volume solve; returns the solved model."""
    fv = TrickleBedFV(q, n, beta_map=beta_map, quadrature=quadrature)
    fv.solve(None if guess_from is None else regrid(guess_from, fv))
    return fv


# ---------------------------------------------------------------- closed forms of the limits
def limit_l1(q):
    """L1: K4 = 0, nu2 = 0, every liquid-solid resistance removed: S = 20000 exp(-Da) (ppm)."""
    da = q["rbz"] * q["kapp"] * (q["p20"] / q["H2"]) ** q["m2"] * q["L"] / q["uL"]
    return da, 20000.0 * math.exp(-da)


def limit_l2(q):
    """L2: H2S at gas-liquid equilibrium, every liquid-solid resistance removed, nu2 = 0 (ppm).

    K4 c4 = b (c10 - c1) with b = K4 nu4/(1 + beta H4/u_L); the quadrature of dc1/dz gives
    a^2 ln(c10/c1) - 2 a b (c10 - c1) + b^2 (c10^2 - c1^2)/2 = Da with a = 1 + b c10.
    """
    da, _ = limit_l1(q)
    c10 = q["c10"]
    bb = q["K4"] * q["nu4"] / (1 + beta(q) * q["H4"] / q["uL"])
    aa = 1 + bb * c10
    F = lambda c: aa ** 2 * math.log(c10 / c) - 2 * aa * bb * (c10 - c) + bb ** 2 * (c10 ** 2 - c ** 2) / 2 - da
    roots = find_roots(lambda lc: F(math.exp(lc)), math.log(1e-30 * c10), math.log(c10) - 1e-12, n_scan=64,
                       xtol=1e-15)["roots"]
    if len(roots) != 1:
        raise RuntimeError(f"L2: {len(roots)} roots")
    return 20000.0 * math.exp(roots[0]) / c10

"""Studies of page E2.9 as functions of one configuration, for the page and its break table.

Each study takes the printed constants (strings, from the printed-numbers file) and a ``Cfg``; a defect enters only
through a ``Cfg`` field, everywhere that field is read. Quadratures are cached inside the run (never on disk).
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

import model as M
from pymrm.checks import observed_orders

PI = np.pi
SQ3 = np.sqrt(3.0)
R_SCAN = np.logspace(-2, 2, 161)          # CHOSEN scan of R for the fit deviations
R_NAMED = (1.0, 3.0, 10.0)
R_V1 = (0.5, 2.73, 4.22, 7.08, 20.0)
E_FIG = (0.95, 0.9, 0.8, 0.6)             # the e of Figs 13, 14, 16, 17
NU_ID = np.linspace(0.05, 0.6, 12)        # identity grid of section 4
E_ID = (0.0, 0.6, 0.8, 0.9, 0.95)
LADDER = (25, 50, 100, 200, 400, 800, 1600)
H_GAP = 10.0                              # CHOSEN gap, in particle diameters
THETA = 0.9                               # CHOSEN wall temperature over T_h
THETA_LIN = 0.99
FIT_THRESHOLD = 5e-3                      # CHOSEN reading of "3 significant figures"


@dataclass(frozen=True)
class Cfg:
    """The clean configuration and every defect of the break table."""
    const: tuple = ()           # printed constants read otherwise: ((name, "string"), ...)
    scan: str = "full"          # "tails": scan only R <= 0.5 and R >= 40
    root3: float = SQ3          # root of 3 in eq 3.11 (printed 3^(1/3))
    first_terms: bool = False   # e(R) from the first small-R terms (3.47)-(3.49) in both routes
    d4_large: bool = False      # the other root of the d4 condition, everywhere
    printed_abs: bool = False   # C7 evaluated with |p_xy*|
    c8_reading: str = "RA"      # reading of (3.13) for the R^2 coefficient
    ogawa_psi: str = "psi3"
    g0_one: bool = False        # g0 = 1 in sections 3.3 and 4 and in the Couette problem
    c64: float = 64 / (25 * PI)
    drop768_source: bool = False
    nu_h: float = 0.5
    wall_flux: float = 0.0      # energy flux through each wall in the tacit-wall solve
    fv_src_h: float = 0.0       # pymrm route only
    fv_drop_kv: bool = False    # pymrm route only
    fv_repeat_finest: bool = False   # pymrm route only: finest ladder level solved at half its n
    fv_n_offset: int = 0        # pymrm route only: ladder levels n + offset, ratio 2 assumed
    tau_sum_e: float = None     # companion sum only: tau of this e
    lin_cosh: bool = False      # linear closed form with the profile of S' < 0
    v1_nf: int = 600            # V1 comparison only: azimuthal nodes of the first route


C0 = Cfg()
FIELDS = {
    "s3": ("const", "scan", "root3", "first_terms", "d4_large", "printed_abs", "c8_reading", "v1_nf"),
    "s33": ("const", "root3", "ogawa_psi", "g0_one"),
    "s4": ("const", "g0_one", "c64", "drop768_source"),
    "s6": ("const", "g0_one", "c64", "drop768_source", "nu_h", "wall_flux", "fv_src_h", "fv_drop_kv",
           "fv_repeat_finest", "fv_n_offset", "tau_sum_e", "lin_cosh"),
}


def changed(cfg, study):
    return any(getattr(cfg, f) != getattr(C0, f) for f in FIELDS[study])


def half_unit(s):
    """Half a unit of the last printed digit of a decimal string."""
    return 0.5 * 10.0**-(len(s.split(".")[1]) if "." in s else 0)


def consts(PR, cfg):
    """Floats of the printed strings with the configuration's overrides, and the strings themselves."""
    s = dict(PR, **dict(cfg.const))
    return M.constants(s), s


# ------------------------------------------------------------------------------------------- section 3
_EX = {}


def exact(R, cfg=C0, nm=None, nf=None):
    """Eqs 3.10-3.11 (cached per R and grid); the eq 3.11 prefactor scales with sqrt(3)/root3."""
    key = (float(R), nm, nf)
    if key not in _EX:
        _EX[key] = M.collision_integrals(R, nm, nf)
    v = _EX[key].copy()
    v[3] *= SQ3 / cfg.root3
    return v


def routes(R, C, cfg, d4):
    """(p_xy*, gamma*) of the integrals and of the fits at R."""
    if cfg.first_terms:            # (3.47)-(3.49) in both routes
        a = np.array([-12 / (5 * np.sqrt(3 * PI) * R), 4 / (np.sqrt(3 * PI) * R**3)])
        return a, a
    ex = exact(R, cfg)
    return ex[2:], np.array([M.fit_pxy(R, C), M.fit_gam(R, C, d4)])


_MAX = {}


def max_dev(kind, C, cfg, reading=None, d4=None):
    """Largest |fit/integral - 1| on the scan and where it lies: the scan maximum refined by a bounded maximisation
    between its neighbours (log R). ``cfg.scan == 'tails'`` keeps only R <= 0.5 and R >= 40."""
    rel = {"pxy": ("d3", "pxy"), "gam": ("d4", "gam"), "pyy": ("d1", "d2"), "pzz": ("d1", "d2")}[kind]
    key = (kind, reading, d4, cfg.scan, cfg.root3,
           tuple(sorted((k, v) for k, v in C.items() if k.startswith(rel))))
    if key in _MAX:
        return _MAX[key]

    def f(R):
        ex = exact(R, cfg)
        if kind == "pxy":
            return abs(M.fit_pxy(R, C) / ex[2] - 1)
        if kind == "gam":
            return abs(M.fit_gam(R, C, d4) / ex[3] - 1)
        pyy, pzz = M.fit_normal(R, C, reading)
        return abs((pyy if kind == "pyy" else pzz) / ex[0 if kind == "pyy" else 1] - 1)

    keep = np.ones(R_SCAN.size, bool) if cfg.scan == "full" else (R_SCAN <= 0.5) | (R_SCAN >= 40)
    v = np.array([f(R) if k else -1.0 for R, k in zip(R_SCAN, keep)])
    i = int(np.argmax(v))
    if 0 < i < R_SCAN.size - 1 and keep[i - 1] and keep[i + 1]:
        r = minimize_scalar(lambda lr: -f(10**lr), bounds=(np.log10(R_SCAN[i - 1]), np.log10(R_SCAN[i + 1])),
                            method="bounded", options={"xatol": 1e-10})
        out = (-r.fun, 10**r.x)
    else:
        out = (v[i], R_SCAN[i])
    _MAX[key] = out
    return out


def max_dev_below(kind, C, cfg, r_end, d4=None):
    """Largest |fit/integral - 1| for 0.01 <= R <= ``r_end`` (the scan below ``r_end``, the end point, and a bounded
    refinement between the neighbours of an interior maximum), with the R where it lies."""
    def f(R):
        ex = exact(R, cfg)
        return abs((M.fit_pxy(R, C) / ex[2] if kind == "pxy" else M.fit_gam(R, C, d4) / ex[3]) - 1)

    grid = np.append(R_SCAN[R_SCAN < r_end], r_end)
    v = np.array([f(R) for R in grid])
    i = int(np.argmax(v))
    if 0 < i < grid.size - 1:
        r = minimize_scalar(lambda lr: -f(10**lr), bounds=(np.log10(grid[i - 1]), np.log10(grid[i + 1])),
                            method="bounded", options={"xatol": 1e-10})
        return -r.fun, 10**r.x
    return v[i], grid[i]


def s3(PR, cfg=C0):
    """Section 3: fits against the integrals, d3 and d4, series, R at given e, readings of (3.13)-(3.14), V1-V3."""
    C, S = consts(PR, cfg)
    o = {}
    # d3 and d4 from the printed R -> infinity conditions
    o["d3_root"] = M.one_root(lambda d: M.pxy_inf(d, C) + 32 / (35 * PI), 1.0, 100.0, n_scan=200)
    r4 = M.find_roots(lambda d: M.gam_inf(d, C) - 8 / (35 * PI), 0.1, 100.0, n_scan=400, log=True, xtol=1e-14)
    if len(r4["roots"]) != 2:
        raise ValueError(f"d4 condition: expected two roots, found {r4['roots']}")
    o["d4_root_small"], o["d4_root_large"] = r4["roots"]
    o["c3_d3_margin"] = half_unit(S["d3"]) - abs(o["d3_root"] - C["d3"])
    o["c3_d4_margin"] = half_unit(S["d4"]) - abs(o["d4_root_small"] - C["d4"])
    d4 = o["d4_root_large"] if cfg.d4_large else C["d4"]
    # C4: the fits' small-R series against the exact series (identity for any d)
    fs = {k: M.fit_series(k, C) for k in ("pxy", "gam")}
    o["c4_series_gap"] = max(abs(fs[k][p] / M.SERIES[k][p] - 1) for k in fs for p in M.SERIES[k])
    # C8: the R^2 term of (3.13) and the R^4 terms of reading RC
    o["c8_c2"] = M.normal_fit_coefficient(C, cfg.c8_reading, "yy", 2)
    o["c8_margin"] = abs(o["c8_c2"]) - 1e-4
    o["c8_rc_gap"] = max(abs(M.normal_fit_coefficient(C, "RC", w, 4) / M.SERIES["p" + w][4] - 1)
                         for w in ("yy", "zz"))
    # R1: largest deviations
    o["maxrel_gam"], o["maxrel_gam_atR"] = max_dev("gam", C, cfg, d4=d4)
    o["maxrel_pxy"], o["maxrel_pxy_atR"] = max_dev("pxy", C, cfg)
    o["maxrel_gam_d4large"], o["maxrel_gam_d4large_atR"] = max_dev("gam", C, cfg, d4=o["d4_root_large"])
    for rd in M.READINGS:
        for kind in ("pyy", "pzz"):
            o[f"maxrel_{kind}_{rd}"], o[f"_maxrel_{kind}_{rd}_atR"] = max_dev(kind, C, cfg, reading=rd)
    o["c1_gam_margin"] = o["maxrel_gam"] - FIT_THRESHOLD
    o["c2_pxy_margin"] = o["maxrel_pxy"] - FIT_THRESHOLD
    o["c1b_gam_unit_margin"] = o["maxrel_gam"] - 2 * FIT_THRESHOLD      # one full unit of the third digit: 1 %
    o["c2b_pxy_unit_margin"] = o["maxrel_pxy"] - 2 * FIT_THRESHOLD
    # R3: R at given e from both routes
    def e_route(R, which, e):
        a = routes(R, C, cfg, d4)[which]
        return M.e_of_R(a[0], a[1]) - e
    for e, tag, lo, hi in ((0.0, "e0", 1.0, 5.0), (0.9, "e09", 0.1, 2.0), (-0.5, "em05", 2.0, 20.0),
                           (-0.8, "em08", 2.0, 20.0)):
        for which, rt in ((0, "exact"), (1, "fit")):
            try:
                o[f"R_{tag}_{rt}"] = M.one_root(lambda R: e_route(R, which, e), lo, hi, n_scan=12)
            except ValueError:            # no root in the range: the claim records nothing under this defect
                o[f"R_{tag}_{rt}"] = np.nan
    o["R_e0_fit_d4large"] = M.one_root(
        lambda R: M.e_of_R(M.fit_pxy(R, C), M.fit_gam(R, C, o["d4_root_large"])), 1.0, 5.0, n_scan=12)
    ex_s = np.array([exact(R, cfg) for R in R_SCAN])
    fit_e = [M.e_of_R(M.fit_pxy(R, C), M.fit_gam(R, C, d4)) for R in R_SCAN]
    # R1b: the same deviations where eq 3.17 (integrals) gives 0 <= e <= 1, i.e. R <= R(e = 0), and the e at which
    # the dissipation fit leaves the CHOSEN threshold
    if np.isfinite(o["R_e0_exact"]):
        o["maxrel_gam_e01"], o["maxrel_gam_e01_atR"] = max_dev_below("gam", C, cfg, o["R_e0_exact"], d4)
        o["maxrel_pxy_e01"], o["maxrel_pxy_e01_atR"] = max_dev_below("pxy", C, cfg, o["R_e0_exact"])
        r_ = M.find_roots(lambda R: abs(M.fit_gam(R, C, d4) / exact(R, cfg)[3] - 1) - FIT_THRESHOLD,
                          R_SCAN[0], o["R_e0_exact"], n_scan=60, log=True, xtol=1e-12)
        if len(r_["roots"]) > 1:
            raise ValueError(f"dissipation fit threshold: expected one crossing, found {r_['roots']}")
        # no crossing: the fit is beyond the threshold from the smallest R on (a defect), the claim records nothing
        o["R_half_gam"] = r_["roots"][0] if r_["roots"] else np.nan
        a_ = exact(o["R_half_gam"], cfg) if r_["roots"] else np.full(4, np.nan)
        o["e_half_gam"] = M.e_of_R(a_[2], a_[3])
        o["e_half_gam_up"] = float(np.ceil(100 * o["e_half_gam"]) / 100)   # the e quoted to two decimals, rounded up
        for k_ in ("gam", "pxy"):
            a_ = exact(o[f"maxrel_{k_}_atR"], cfg)
            o[f"e_at_max_{k_}"] = M.e_of_R(a_[2], a_[3])
    o["e_monotone_count"] = int(np.sum(np.diff(M.e_of_R(ex_s[:, 2], ex_s[:, 3])) < 0) + np.sum(np.diff(fit_e) < 0))
    edge = float(S["R_e0"]) + half_unit(S["R_e0"])
    o["c5_fit_excess"] = o["R_e0_fit"] - edge
    o["c5_exact_excess"] = o["R_e0_exact"] - edge
    o["c6_gap"] = o["R_e0_exact"] - o["R_e0_fit"]
    o["e_printed_273"] = M.e_of_R(M.fit_pxy(2.73, C), M.fit_gam(2.73, C, d4), printed_sign=not cfg.printed_abs)
    # V1: two quadrature routes and grid doubling
    gaps = []
    for R in R_V1:
        a = M.collision_integrals(R, 300, cfg.v1_nf)
        gaps.append(np.max(np.abs(_polar(R) / a - 1)))
        gaps.append(np.max(np.abs(exact(R, C0, 600, 1600) / exact(R, C0, 300, 600) - 1)))
    o["v1_gap"] = max(gaps)
    # V2: R = 1e3 against the printed limits
    o["v2_gap"] = float(np.max(np.abs(exact(1e3, cfg) / M.LIMITS - 1)))
    # V3: exact series against the quadrature, Richardson in R^2 from R = 0.4 and 0.2
    def lead(R):
        ex = exact(R, cfg, 300, 600)
        out = []
        for i, k, p in ((0, "pyy", 4), (1, "pzz", 4), (2, "pxy", 3), (3, "gam", 3)):
            rest = sum(c * R**q for q, c in M.SERIES[k].items() if q < p)
            out.append((ex[i] - rest) / R**p)
        return np.array(out)
    rich = (4 * lead(0.2) - lead(0.4)) / 3
    o["v3_gap"] = float(np.max(np.abs(rich / np.array([M.SERIES["pyy"][4], M.SERIES["pzz"][4],
                                                       M.SERIES["pxy"][3], M.SERIES["gam"][3]]) - 1)))
    o["_cv"] = _cv_s3(C, o, cfg)
    return o


_POL = {}


def _polar(R):
    if R not in _POL:
        _POL[R] = M.collision_integrals_polar(R)
    return _POL[R]


def _cv_s3(C, o, cfg):
    cv = {}
    for R in R_NAMED:
        ex = exact(R, cfg)
        t = f"R{R:g}"
        for nm, v in zip(("pyy", "pzz", "pxy", "gam"), ex):
            cv[f"S3_exact_{nm}_{t}"] = v
        pyy, pzz = M.fit_normal(R, C, "RA")
        cv[f"S3_fit_pyy_RA_{t}"], cv[f"S3_fit_pzz_RA_{t}"] = pyy, pzz
        cv[f"S3_fit_pxy_{t}"], cv[f"S3_fit_gam_{t}"] = M.fit_pxy(R, C), M.fit_gam(R, C)
    cv["S3_limit_pyy_12_35"], _, cv["S3_limit_pxy_m32_35pi"], cv["S3_limit_gam_8_35pi"] = M.LIMITS
    cv["S3_series_pyy_R4"], cv["S3_series_pzz_R4"] = M.SERIES["pyy"][4], M.SERIES["pzz"][4]
    cv["S3_series_pxy_R3"], cv["S3_series_gam_R3"] = M.SERIES["pxy"][3], M.SERIES["gam"][3]
    cv["S3_fitRA_pyy_R2coef"] = M.normal_fit_coefficient(C, "RA", "yy", 2)
    cv["S3_fitRC_pyy_R4coef"] = M.normal_fit_coefficient(C, "RC", "yy", 4)
    cv["S3_fitRB_pyy_R4coef"] = M.normal_fit_coefficient(C, "RB", "yy", 4)
    cv["S3_d3_root"], cv["S3_d4_root_small"], cv["S3_d4_root_large"] = (o["d3_root"], o["d4_root_small"],
                                                                         o["d4_root_large"])
    for k in ("pxy", "gam", "gam_d4large"):
        cv[f"S3_maxrel_{k}"], cv[f"S3_maxrel_{k}_atR"] = o[f"maxrel_{k}"], o[f"maxrel_{k}_atR"]
    for rd in M.READINGS:
        for kind in ("pyy", "pzz"):
            cv[f"S3_maxrel_{kind}_{rd}"] = o[f"maxrel_{kind}_{rd}"]
            cv[f"S3_maxrel_{kind}_{rd}_atR"] = o[f"_maxrel_{kind}_{rd}_atR"]
    cv["S3_R0_exact"], cv["S3_R0_fit"], cv["S3_R0_fit_d4large"] = (o["R_e0_exact"], o["R_e0_fit"],
                                                                   o["R_e0_fit_d4large"])
    cv["S3_Re09_exact"], cv["S3_Re09_fit"] = o["R_e09_exact"], o["R_e09_fit"]
    cv["S3_Rem05_exact"], cv["S3_Rem05_fit"] = o["R_em05_exact"], o["R_em05_fit"]
    cv["S3_e_printed_sign_R2.73"] = o["e_printed_273"]
    return cv


# ------------------------------------------------------------------------------------------- section 3.3
def g0_pair(cfg):
    return (M.g0_one, M.dg0_one) if cfg.g0_one else (M.g0_cs, M.dg0_cs)


def s33(PR, cfg=C0):
    """Section 3.3 as restated: 1.303, Ogawa et al., Shen, Jenkins and Savage, Chapman-Enskog with g0."""
    C, S = consts(PR, cfg)
    g0 = g0_pair(cfg)[0]
    nu = C["nu_cmp"]
    o = {"gam_small_R": 4 / np.sqrt(3 * PI) * SQ3 / cfg.root3}
    o["c9_margin_1303"] = half_unit(S["gam_small_R"]) - abs(o["gam_small_R"] - C["gam_small_R"])
    for vs, tag in ((C["nustar_random"], "064"), (C["nustar_close"], "074")):
        coef, Ro = M.ogawa(C, nu, vs, cfg.ogawa_psi, g0)
        o[f"ogawa_coef_{tag}"], o[f"ogawa_ratio_{tag}"], o[f"ogawa_R0_{tag}"] = coef, coef / o["gam_small_R"], Ro
        o[f"shen_R0_{tag}"] = M.shen_R0(C, nu, vs)
        o[f"shen_R0_{tag}_derived"] = M.shen_R0(C, nu, vs, 1.25)
        o[f"c9_margin_ogawa_{tag}"] = half_unit(S[f"ogawa_gam_{tag}"]) - abs(coef - C[f"ogawa_gam_{tag}"])
    o["js_R0"] = np.sqrt(C["js_c"])
    o["c9_margin_js"] = half_unit(S["js_R0"]) - abs(o["js_R0"] - C["js_R0"])
    for v in (C["ce_nu"], 0.3, 0.5):
        o[f"ce_ratio_nu{v:g}"] = M.ce_shear_ratio(C, v, g0)
    o["g0_over_chi0_nu0.6"] = g0(0.6) / M.chi0(C, 0.6)
    o["_cv"] = {"CMP_gam_small_R_coef": o["gam_small_R"], "CMP_JS_R0": o["js_R0"], "CMP_g0_05": g0(0.5),
                "CMP_g0_over_chi0_nu0.6": o["g0_over_chi0_nu0.6"]}
    for tag in ("064", "074"):
        o["_cv"].update({f"CMP_ogawa_gam_coef_{tag}": o[f"ogawa_coef_{tag}"],
                         f"CMP_ogawa_over_present_{tag}": o[f"ogawa_ratio_{tag}"],
                         f"CMP_ogawa_R0_{tag}": o[f"ogawa_R0_{tag}"], f"CMP_shen_R0_{tag}": o[f"shen_R0_{tag}"],
                         f"CMP_shen_R0_{tag}_derived": o[f"shen_R0_{tag}_derived"]})
    for v in (0.2, 0.3, 0.5):
        o["_cv"][f"CMP_CE_g0_shear_ratio_nu{v:g}"] = o[f"ce_ratio_nu{v:g}"]
    return o


# ------------------------------------------------------------------------------------------- section 4
def closures(C, cfg, e=None):
    g0, dg0 = g0_pair(cfg)
    return M.Closures(C["e_central"] if e is None else e, g0, dg0, cfg.c64, drop768_source=cfg.drop768_source)


def s4(PR, cfg=C0):
    """Section 4: identities, simple-shear values, minima, the rise of tan phi_D, the instability onset, Fig. 18."""
    C, _ = consts(PR, cfg)
    o = {}
    o["c10_identity_gap"] = max(float(np.max(M.identity_gaps(closures(C, cfg, e), NU_ID))) for e in E_ID)
    cl = closures(C, cfg)
    v = C["nu_cmp"]
    o.update(F_05=cl.F(v), R_05=cl.R(v), tanphi_05=cl.tanphi(v), pxy_05=cl.pxy_group(v), pyy_05=cl.pyy_group(v),
             R_05_e0=closures(C, cfg, 0.0).R(v))
    cv = {"S4_F_nu05_e09": o["F_05"], "S4_R_nu05_e09": o["R_05"], "S4_tanphi_nu05_e09": o["tanphi_05"],
          "S4_pxy_nu05_e09": o["pxy_05"], "S4_pyy_nu05_e09": o["pyy_05"], "S4_R_nu05_e0": o["R_05_e0"]}
    mins = []
    for e in E_FIG:
        ce = closures(C, cfg, e)
        for nm, fun in (("tanphi", ce.tanphi), ("pyy", ce.pyy_group), ("pxy", ce.pxy_group)):
            try:
                x = M.one_root(lambda s: M.complex_step(fun, s), 0.02, 0.6, n_scan=24, xtol=1e-13)
                o[f"argmin_{nm}_e{e:g}"], o[f"min_{nm}_e{e:g}"] = x, float(fun(x))
            except ValueError:
                o[f"argmin_{nm}_e{e:g}"] = o[f"min_{nm}_e{e:g}"] = np.nan
            cv[f"S4_argmin_{nm}_e{e:g}"], cv[f"S4_min_{nm}_e{e:g}"] = o[f"argmin_{nm}_e{e:g}"], o[f"min_{nm}_e{e:g}"]
        mins.append(float(np.min(M.complex_step(ce.tanphi, np.linspace(C["tanphi_nu"], 0.6, 301)))))
    o["c11_min_slope"] = min(mins)
    o["nu_c"] = o["argmin_pyy_e0.9"]
    c8 = closures(C, cfg, C["e_fig18"])
    o["peak18_05"], o["peak18_03"] = c8.peak18(0.5), c8.peak18(0.3)
    o["peak18_js"] = 1 + 0.5 * (1 + 2 / PI) * np.sqrt(3 * PI) / 2 * np.sqrt(C["js_c"] * (1 - C["e_fig18"]))
    cv.update({"S4_fig18_peak_nu05_e08": o["peak18_05"], "S4_fig18_peak_nu03_e08": o["peak18_03"],
               "S4_fig18_peak_JS_e08": o["peak18_js"]})
    o["_cv"] = cv
    return o


# ------------------------------------------------------------------------------------------- R6
def s6(PR, cfg=C0):
    """The CHOSEN Couette problem: tacit walls, the pymrm ladder, solve_bvp, the linearisation, the companion."""
    C, _ = consts(PR, cfg)
    cl = closures(C, cfg)
    prob = M.Couette(cl, cfg.nu_h, H_GAP)
    o, nits = {}, {}
    L = prob.linear()
    o.update(Sp=L["Sp"], keff=L["keff"], dvdT=L["dvdT"], ell=np.sqrt(L["keff"] / L["Sp"]),
             U_h=H_GAP * prob.tau / L["mus"], Th=prob.Th, tau=prob.tau)
    o["pi_ell"] = PI * o["ell"]
    dtan = M.complex_step(cl.tanphi, prob.nu_h)
    o["c15_identity_gap"] = abs(L["Sp"] / ((2 * prob.tau / cl.mus(prob.nu_h, prob.Th)) * dtan * abs(L["dvdT"])) - 1)
    try:
        _s6_solves(o, nits, C, cfg, cl, prob, L)
    except (ValueError, RuntimeError) as err:    # no solution under this defect: the solve claims record nothing
        o["_failed"] = f"{type(err).__name__}: {str(err)[:80]}"
    return o


def _s6_solves(o, nits, C, cfg, cl, prob, L):
    """The solves of ``s6``; fills ``o``."""
    # C13: tacit walls (zero flux of fluctuation energy) from a 2 % perturbed start
    fv = M.CouetteFV(prob, 400, wall_flux=cfg.wall_flux)
    T0 = prob.Th * (1 + 0.02 * np.cos(PI * fv.x_c / H_GAP))
    fv.solve(np.column_stack((T0 / prob.Th, prob.nu_of_T(T0))))
    o["c13_maxdev"], nits["tacit n=400"] = fv.results()["maxdev"], fv.nit
    # the pymrm ladder at theta = 0.9
    tau_sum = None if cfg.tau_sum_e is None else closures(C, cfg, cfg.tau_sum_e).tanphi(prob.nu_h)
    res, sols = {}, {}

    def solve(n):
        m = n // 2 if (cfg.fv_repeat_finest and n == LADDER[-1]) else n + cfg.fv_n_offset
        s = M.CouetteFV(prob, m, THETA, src_h=cfg.fv_src_h, drop_kv=cfg.fv_drop_kv).solve()
        res[n], sols[n] = s.results(tau_sum), s
        nits[f"theta 0.9 n={n}"] = s.nit
        r = res[n]
        return np.array([r["nubar"], r["U"], r["Tc"]])

    cache = {}

    def solve_cached(n):
        if n not in cache:
            cache[n] = solve(n)
        return cache[n]

    st = {k: observed_orders(lambda n, j=j: solve_cached(n)[j], LADDER)
          for j, k in enumerate(("nubar", "U", "Tc"))}
    orders = np.array([st[k]["orders"] for k in ("nubar", "U", "Tc")]).T    # (5, 3): one row per triple
    for j, k in enumerate(("nubar", "U", "Tc")):
        o[f"order_min_{k}"] = float(np.min(orders[-4:, j]))
        o[f"order_max_{k}"] = float(np.max(orders[-4:, j]))
    vals = np.array([cache[n] for n in LADDER])
    rich = vals[-1] + (vals[-1] - vals[-2]) / 3
    o["companion_max"] = max(r["companion"] for r in res.values())
    fin = res[LADDER[-1]]
    o.update(nubar=fin["nubar"], U=fin["U"], Tc=fin["Tc"], q0=fin["q0"])
    o["c14_ratio"] = (prob.Th - fin["Tc"]) / (prob.Th - THETA * prob.Th)
    o["U_over_Uh"] = fin["U"] / o["U_h"]
    o["tanphi_mean_minus_tau"] = cl.tanphi(fin["nubar"]) - prob.tau
    # solver floor: restart Newton at the finest level from the converged state perturbed by 1e-9
    s = sols[LADDER[-1]]
    xs = s.x * (1 + 1e-9 * np.cos(np.arange(s.x.size)).reshape(s.x.shape))
    r2 = M.CouetteFV(prob, s.n, THETA, src_h=cfg.fv_src_h, drop_kv=cfg.fv_drop_kv).solve(xs).results()
    floor = max(max(abs(r2[k] - fin[k]) for k in ("nubar", "U", "Tc")), 1e-16)
    o["finest_diff_over_floor"] = float(np.min(np.abs(vals[-1] - vals[-2])) / floor)
    # second route and the linearisation
    bvp = {th: prob.solve_bvp(th) for th in (THETA, THETA_LIN)}
    for j, k in enumerate(("nubar", "U", "Tc")):
        o[f"rich_{k}"] = float(rich[j])
        o[f"c17_gap_{k}"] = abs(rich[j] - bvp[THETA][k])
    # theta = 0.99 on the two finest levels, for the linearisation check
    r99 = {n: M.CouetteFV(prob, n, THETA_LIN, src_h=cfg.fv_src_h, drop_kv=cfg.fv_drop_kv).solve().results()
           for n in LADDER[-2:]}
    nub99 = r99[1600]["nubar"] + (r99[1600]["nubar"] - r99[800]["nubar"]) / 3
    lin = {th: prob.linear_solution(th, cosh=cfg.lin_cosh) for th in (THETA, THETA_LIN)}
    g09 = (o["rich_nubar"] - lin[THETA]["nubar"]) / (o["rich_nubar"] - prob.nu_h)
    g099 = (nub99 - lin[THETA_LIN]["nubar"]) / (nub99 - prob.nu_h)
    o.update(lin_gap09=g09, lin_gap099=g099, c19_ratio=g09 / g099, lin_Tc=lin[THETA]["Tc"],
             lin_nubar=lin[THETA]["nubar"])
    o["max_nit"] = max(nits.values())
    o["_nits"] = nits
    cv = {"BVP_Th": prob.Th, "BVP_tau_over_P": prob.tau, "BVP_Sprime": L["Sp"], "BVP_keff": L["keff"],
          "BVP_dnu_dT": L["dvdT"], "BVP_ell": o["ell"], "BVP_resonance_gap_pi_ell": o["pi_ell"],
          "BVP_U_homog_H10": o["U_h"]}
    for th, tag in ((THETA, "th09"), (THETA_LIN, "th099")):
        b, li = bvp[th], prob.linear_solution(th)
        for k in ("Tc", "nuc", "nubar", "U", "q0"):
            cv[f"BVP_{tag}_{k}"] = b[k]
        for k in ("Tc", "nubar", "U", "q0"):
            cv[f"BVP_{tag}_lin_{k}"] = li[k]
        cv[f"BVP_{tag}_gap_over_dev_nubar"] = (b["nubar"] - li["nubar"]) / (b["nubar"] - prob.nu_h)
        cv[f"BVP_{tag}_apparent_tanphi_minus_tau"] = cl.tanphi(b["nubar"]) - prob.tau
    o["_cv"] = cv
    o["_ladder"] = (LADDER, vals, orders, res, sols, bvp)


STUDIES = {"s3": s3, "s33": s33, "s4": s4, "s6": s6}

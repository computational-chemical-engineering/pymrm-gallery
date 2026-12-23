"""Studies of page H1.2 as functions of one configuration, so that every break row reruns the same code.

``run(cfg, data, only)`` returns every quantity the page states, by name. ``Config`` holds the page's CHOSEN values
and every defect a break row injects (each through one field, everywhere that field enters the studies run).
``check_rows`` maps the results onto the names of ``data/check_values.csv``.
"""

import itertools
import math
from dataclasses import dataclass, field, replace

import numpy as np

from pymrm.checks import find_roots

import model as M

P2_FIG8 = (math.sqrt(10.0) - 1.0) ** 2       # atm: the Fig. 8 low-side pressure, (10^0.5 - 1)^2 (caption 4.67544)
POINTS_B = ((573.0, 1e-4), (373.0, 1e-4), (973.0, 1e-2), (473.0, 1e-3), (673.0, 1e-3))   # (T K, L cm)
LADDER = (2, 4, 8, 16, 32, 64)
N_ROUNDOFF = 256
N_BASE = 16
THICK = ((1e-4, "1um"), (1e-3, "10um"), (1e-2, "100um"))
FRAME_FIG7 = 1.5e-4                          # mol H cm-2 s-1: Fig. 7 frame height
NCC_MIN = 0.4                                # digitised points below are excluded
H_FILM = 5.0                                 # cm/s, p. 213
STUDIES = ("constants", "regime", "thalf", "routes", "testpoint", "figures", "text", "exponents", "langmuir")


@dataclass(frozen=True)
class Config:
    """CHOSEN values and injected defects (defaults: the page's baseline)."""

    p: M.Params = M.P0                 # printed parameters (Ed, C31 exponent, 2 pi, Gamma factor, Ns ...)
    reading: str = "L"                 # Eq. (31) reading of the coupled model (CHOSEN on the figure scores)
    readings: tuple = M.READINGS       # readings scored on the figures
    alpha_den: float = 12.0            # Eq. (21): Gamma_j0 = (1/alpha) D0 / a^2, alpha = 1/12
    KsT_interval: float = 1007.0       # the Eq. (30) exponent whose R interval C2 forms
    Ks0_interval: float = 351.6        # the Eq. (30) prefactor whose R interval C2 forms
    ed_alt: float = 12000.0            # second Ed of the regime map (cal/mol)
    fig11_reading: str = "U"           # reading of Fig. 11's surface-to-bulk curve
    p1_hi: float = 10.0                # atm: the high-pressure case of Figs. 9-10 and p. 224
    films_swapped: bool = False        # Fig. 7: film of h1 on the low side and of h2 on the high side
    exp_film_h2: float = None          # cm/s: a low-side film in the exponent map (None: none, as the paper)
    lang_S0: float = 1.0               # S0 in the Langmuir route only
    fv_wall: float = 1.0               # route B only: factor on the wall-face gradient
    fv_reading: str = None             # route B only: reading of Eq. (31) (None: the model's)
    eq35_J_per_H2: bool = False        # Eq. (35) example with J counted in mol H2


C0 = Config()


def case(cfg, T, reading=None, **kw):
    """Case at T under the configuration (reading: the model's unless given)."""
    return M.Case(float(T), cfg.p, reading or cfg.reading, **kw)


# ---------------------------------------------------------------- R1: printed constants and derived values
def constants(cfg, data):
    p = cfg.p
    out = {}
    gj0 = cfg.alpha_den * p.D0 / (0.389e-7) ** 2
    out["Gamma_j0_per_s_Eq21"] = gj0
    out["beta0_from_Eq22"] = gj0 / (3.0 * p.Nb)
    out["Ns_from_Nb_formula"] = p.Nb ** (2.0 / 3.0) / M.N_AV ** (1.0 / 3.0)
    out["EA_kcal_Ed10"] = (10000.0 + p.EB + p.dEA) / 1000.0
    out["EA_kcal_Ed12"] = (12000.0 + p.EB + p.dEA) / 1000.0
    out["Ks_prefactor_exp_11p65_over_R"] = math.exp(11.65 / M.R_CAL)
    out["Ks_T_2000_over_R"] = 2000.0 / M.R_CAL
    tp = 2.0 * math.pi if p.two_pi else 1.0
    out["C31_recomputed_Eq23_Eq30"] = p.Ks0 * math.sqrt(M.ATM) / (math.sqrt(p.k0) * p.Ns * (tp * p.M * M.R_ERG) ** 0.25)
    out["C31_with_M2_R1p987"] = (math.exp(11.65 / 1.987) * math.sqrt(M.ATM)
                                 / (math.sqrt(p.k0) * p.Ns * (tp * 2.0 * M.R_ERG) ** 0.25))
    out["C31_with_M2_R1p987_Ns_formula"] = out["C31_with_M2_R1p987"] * p.Ns / out["Ns_from_Nb_formula"]
    out["P2_fig8_atm"] = P2_FIG8
    jx = 1e-3 / (2.0 if cfg.eq35_J_per_H2 else 1.0)      # the example flux, mol H cm-2 s-1
    out["h1_Eq35_cm_s"] = jx * M.R_ATM * 673.0 / (4.0 * 1.0 * 1.0)
    out["h2_Eq35_cm_s"] = jx * M.R_ATM * 673.0 / (4.0 * math.sqrt(0.1) * 1.0)
    out["h_support_molH2_cm_s"] = 2.0 * jx * M.R_ATM * 673.0 / (2.0 * 0.4)   # Eq. (1): h = J R T / (2 dp)
    out["h_support_molH_cm_s"] = jx * M.R_ATM * 673.0 / (2.0 * 0.4)
    out["C2_tolerance_atm_at_973K"] = 1e-10 * M.R_ATM * 973.0
    for T in (373.0, 673.0, 973.0):
        out[f"Gamma_1atm_{T:.0f}K_molH2"] = case(cfg, T).gamma
    out["Gamma_673K_no2pi"] = M.with_params(case(cfg, 673.0), two_pi=False).gamma
    # C1: printed 2.3e13 and 6.8e13 in half units of their last digit
    out["c1_gj0_halfunits"] = abs(gj0 - 2.3e13) / 0.05e13
    out["c1_beta0_halfunits"] = abs(out["beta0_from_Eq22"] - 6.8e13) / 0.05e13
    # C2: the R intervals of Eq. (30)'s two printed numbers (half a unit of the last digit each)
    kt = cfg.KsT_interval
    r1 = (2000.0 / (kt + 0.5), 2000.0 / (kt - 0.5))
    k0 = cfg.Ks0_interval
    r2 = (11.65 / math.log(k0 + 0.05), 11.65 / math.log(k0 - 0.05))
    out.update(c2_R_1007_lo=r1[0], c2_R_1007_hi=r1[1], c2_R_3516_lo=r2[0], c2_R_3516_hi=r2[1],
               c2_gap=r2[0] - r1[1])
    # coverage at gas equilibrium (reading-free) and the Ns decision on Fig. 9b at 973 K
    for T, P in ((973.0, 1.0), (673.0, 1.0), (973.0, 10.0)):
        out[f"theta1_eq_{T:.0f}K_{P:g}atm"] = M.theta_eq(case(cfg, T), P)
    out["theta1_eq_973K_1atm_Ns_formula"] = M.theta_eq(M.with_params(case(cfg, 973.0), Ns=out["Ns_from_Nb_formula"]), 1.0)
    out["theta1_eq_973K_1atm_Langmuir"] = M.theta_eq(case(cfg, 973.0, langmuir=True), 1.0)
    out["theta1_eq_973K_1atm_no2pi"] = M.theta_eq(M.with_params(case(cfg, 973.0), two_pi=False), 1.0)
    f9 = data["fig9b"]
    d973 = float(f9[(f9["series"] == "1atm") & (f9["T_nominal_K"] == 973)]["theta1_digitised"].iloc[0])
    out["fig9b_973_digitised"] = d973
    out["ns_gap_printed"] = abs(out["theta1_eq_973K_1atm"] - d973)
    out["ns_gap_formula"] = abs(out["theta1_eq_973K_1atm_Ns_formula"] - d973)
    out["ns_margin"] = out["ns_gap_formula"] - out["ns_gap_printed"]
    return out


# ---------------------------------------------------------------- R2: the rate-limit map
def regime(cfg, data):
    p = cfg.p
    out = {}
    for T in (373.0, 973.0):
        lim = M.limits(case(cfg, T))
        for k in ("bulk_to_surface", "adsorption", "diffusion_1um", "desorption"):
            out[f"F11_{k}_{T:.0f}K"] = lim[k]
        for r, tag in (("U", "U"), ("Z", "Z"), ("L", "Ltheta1")):
            out[f"F11_surface_to_bulk_{tag}_{T:.0f}K"] = lim[f"surface_to_bulk_{r}"]
    c973, c373 = case(cfg, 973.0), case(cfg, 373.0)
    out["ratio_theta0_973K"] = p.C31 / 973.0 ** p.c31_texp / math.sqrt(c973.e)
    out["ratio_theta1_373K"] = p.C31 / 373.0 ** p.c31_texp * math.sqrt(c373.e / p.K)
    pa = replace(p, Ed=cfg.ed_alt)
    for L, tag in THICK:
        out[f"Tstar_{tag}_Ed10"] = M.t_star(L, p)
        out[f"Tstar_{tag}_Ed12"] = M.t_star(L, pa)
        out[f"dTstar_{tag}"] = out[f"Tstar_{tag}_Ed12"] - out[f"Tstar_{tag}_Ed10"]
    out["c4_band_margin"] = min(min(out[f"dTstar_{t}"] - 70.0, 130.0 - out[f"dTstar_{t}"]) for _, t in THICK)
    # rounding corners of the seven printed inputs of T* (Ed exact): half a unit of each last printed digit
    half = {"k0": 0.05e21, "Ns": 0.05e-9, "D0": 0.05e-3, "Nb": 0.0005, "Ks0": 0.05, "KsT": 0.5, "Ediff": 50.0}
    def corner_temperatures(R):
        return [M.t_star(1e-4, replace(p, **{k: getattr(p, k) + s * h for (k, h), s in zip(half.items(), signs)}), R=R)
                for signs in itertools.product((-1.0, 1.0), repeat=len(half))]
    corners = corner_temperatures(M.R_CAL)
    out["n_corners"] = len(corners)
    out["Tstar_1um_corner_min"], out["Tstar_1um_corner_max"] = min(corners), max(corners)
    out["c3_margin"] = min(525.0 - min(corners), max(corners) - 525.0)
    # the window moves with the CHOSEN R: at the low end of the R interval that "1007" needs, and the R where it leaves 525 K
    r_lo = 2000.0 / (cfg.KsT_interval + 0.5)
    low = corner_temperatures(r_lo)
    out["Tstar_1um_corner_min_R_low"] = min(low)
    out["c3_margin_R_low"] = min(525.0 - min(low), max(low) - 525.0)
    flip = find_roots(lambda R: min(corner_temperatures(R)) - 525.0, r_lo, M.R_CAL, n_scan=9, xtol=1e-12)
    if len(flip["roots"]) > 1 or flip["failed"]:
        raise RuntimeError(f"R flip of the T* window: {flip['message']}")
    out["R_flip_Tstar_window"] = flip["roots"][0] if flip["roots"] else float("nan")    # nan: 525 K never leaves the window
    out["Tstar_minus_525"] = out["Tstar_1um_Ed10"] - 525.0
    for T in (573.0, 673.0):
        c = case(cfg, T)
        out[f"dzstar_cm_{T:.0f}K"] = c.D * p.Nb / (c.Ks * 2.0 * c.kd * p.Ns ** 2)
    # C5: the Fig. 11 points against the closed forms (nominal T, ncc >= 0.4)
    f11 = data["fig11"]
    f11 = f11[f11["ncc"] >= NCC_MIN]
    dev = {r: [] for r in M.READINGS}
    other = []
    for _, row in f11.iterrows():
        lim = M.limits(case(cfg, row["T_nominal_K"]))
        y = math.log10(row["rate_digitised_molH_cm2_s"])
        if row["series"] == "surface_to_bulk":
            for r in M.READINGS:
                dev[r].append(abs(y - math.log10(lim[f"surface_to_bulk_{r}"])))
        else:
            other.append(abs(y - math.log10(lim[row["series"]])))
    out["fig11_n_points"] = len(f11)
    out["fig11_s2b_U"], out["fig11_s2b_Z"], out["fig11_s2b_L"] = (max(dev[r]) for r in ("U", "Z", "L"))
    out["fig11_others"] = max(other)
    out["fig11_score"] = max(max(other), max(dev[cfg.fig11_reading]))
    ts = out["Tstar_1um_Ed10"]
    cs = case(cfg, ts)
    out["J_over_JS_at_Tstar_1um"] = M.solve_chain(cs, 1e-4, 1.0)["J"] / M.j_sieverts(cs, 1e-4, 1.0)
    return out


def _t_half(cfg, L, ed):
    """Temperature where the full model's J / J_S = 1/2 (one root on 373-973 K required)."""
    pc = replace(cfg.p, Ed=ed)

    def f(T):
        c = M.Case(float(T), pc, cfg.reading)
        return M.solve_chain(c, L, 1.0)["J"] / M.j_sieverts(c, L, 1.0) - 0.5
    r = find_roots(f, 373.0, 973.0, n_scan=13, xtol=1e-10)
    if len(r["roots"]) != 1 or r["failed"]:
        raise RuntimeError(f"T_half: {r['message']}")
    return r["roots"][0]


def thalf(cfg, data):
    out = {}
    for L, tag in THICK:
        out[f"T_half_{tag}_Ed10"] = _t_half(cfg, L, cfg.p.Ed)
        out[f"T_half_{tag}_Ed12"] = _t_half(cfg, L, cfg.ed_alt)
        out[f"dT_half_{tag}"] = out[f"T_half_{tag}_Ed12"] - out[f"T_half_{tag}_Ed10"]
    return out


# ---------------------------------------------------------------- R3: the two routes
def routes(cfg, data):
    """Route B (pymrm) against route A at five points on the ladder, with the round-off scale n^2 eps X1/(X1 - X2)."""
    out, gaps, nits, restarts, ratio_rb = {}, [], [], 0, []
    rows = []
    for T, L in POINTS_B:
        ja = M.solve_chain(case(cfg, T), L, 1.0)["J"]
        cb = case(cfg, T, cfg.fv_reading)
        for n in LADDER + (N_ROUNDOFF,):
            sol = M.MembraneFV(cb, L, n, wall=cfg.fv_wall).solve()
            gap = abs(sol["J"] / ja - 1.0)
            bound = n * n * np.finfo(float).eps * sol["X1"] / (sol["X1"] - sol["X2"])
            rows.append((T, L, n, gap, bound, sol["nit"], sol["restarts"]))
            restarts += sol["restarts"]
            nits.append(sol["nit"])
            if n in LADDER:
                gaps.append(gap)
            ratio_rb.append(gap / bound)
    out["routes_rows"] = rows
    out["route_gap_max"] = max(gaps)
    out["route_gap_256_max"] = max(r[3] for r in rows if r[2] == N_ROUNDOFF)
    out["route_gap_over_roundoff_max"] = max(ratio_rb)
    # the gap at 373 K and 1 um on 64 and 256 cells for the Newton tolerance 1e-12 (used) and 1e-13: round-off, not tolerance
    c373, ja = case(cfg, 373.0, cfg.fv_reading), M.solve_chain(case(cfg, 373.0), 1e-4, 1.0)["J"]
    chg = []
    for n in (64, N_ROUNDOFF):
        g12, g13 = (abs(M.MembraneFV(c373, 1e-4, n, wall=cfg.fv_wall).solve(tol=t)["J"] / ja - 1.0) for t in (1e-12, 1e-13))
        chg.append(abs(g13 / g12 - 1.0))
    out["route_gap_tol_change"] = max(chg)
    out["newton_restarts"] = restarts
    out["newton_its_max"] = max(nits)
    out["newton_its_min"] = min(nits)
    return out


def testpoint(cfg, data):
    """The test condition: 573 K, 1 um, P1 = 1 atm, P2 = 0, no films."""
    c = case(cfg, 573.0)
    st = M.solve_chain(c, 1e-4, 1.0)
    js = M.j_sieverts(c, 1e-4, 1.0)
    pa = replace(cfg.p, Ed=cfg.ed_alt)
    return {"test_J": st["J"], "test_theta1": st["theta1"], "test_one_minus_theta1": st["q1"], "test_X1": st["X1"],
            "test_X2": st["X2"], "test_theta2": st["theta2"], "test_ratio1": st["ratio1"], "test_ratio2": st["ratio2"],
            "test_J_sieverts": js, "test_J_over_JS": st["J"] / js,
            "test_n_local": M.n_local(lambda P: M.solve_chain(c, 1e-4, P)["J"], 1.0),
            "test_J_Langmuir": M.solve_chain(case(cfg, 573.0, langmuir=True), 1e-4, 1.0)["J"],
            "test_J_Ed12": M.solve_chain(M.Case(573.0, pa, cfg.reading), 1e-4, 1.0)["J"]}


# ---------------------------------------------------------------- R4: the paper's plotted model
def _figure_model(cfg, reading, data, ncc_min=NCC_MIN, abscissa="T_nominal_K", figs=None):
    """Model values at every digitised point under one reading; points with ncc below ``ncc_min`` are excluded.

    ``abscissa`` names the temperature column compared at (nominal by default); ``figs`` limits the figures solved.
    """
    figs = figs or FIGS
    res, ratios = {}, []

    def solve(T, L, P1, P2=0.0, **kw):
        st = M.solve_chain(case(cfg, T, reading), L, P1, P2, **kw)
        ratios.extend((st["ratio1"], st["ratio2"]))
        return st
    films = {"none": {}, "h1": {"h1": H_FILM}, "h2": {"h2": H_FILM}}

    def kept(name):
        return data[name][data[name]["ncc"] >= ncc_min]
    if "fig5a" in figs:
        res["fig5a"] = [abs(math.log10(r.J_digitised_molH_cm2_s)
                            - math.log10(solve(getattr(r, abscissa), r.thickness_um * 1e-4, 1.0)["J"]))
                        for r in kept("fig5a").itertuples()]
    if "fig5b" in figs:
        res["fig5b"] = [abs(math.log10(r.J_digitised_molH_cm2_s)
                            - math.log10(solve(getattr(r, abscissa), r.thickness_um * 1e-4, 1.0, h2=H_FILM)["J"]))
                        for r in kept("fig5b").itertuples()]
    if "fig7" in figs:
        res["fig7"] = [abs(r.J_digitised_molH_cm2_s - solve(673.0, 1e-3, r.P1_nominal_atm, **films[r.series])["J"])
                       / FRAME_FIG7 for r in data["fig7"].itertuples()]
    if "fig9b" in figs:
        res["fig9b"] = [abs(r.theta1_digitised
                            - (solve(getattr(r, abscissa), 1e-4, 1.0)["theta1"] if r.series == "1atm" else
                               solve(getattr(r, abscissa), 1e-4, cfg.p1_hi, P2_FIG8)["theta1"]))
                        for r in kept("fig9b").itertuples()]
    if "fig10b" in figs:
        d = kept("fig10b")
        res["fig10b_reads"] = list(d["theta2_digitised"])
        res["fig10b"] = [abs(r.theta2_digitised - solve(getattr(r, abscissa), r.thickness_um * 1e-4,
                                                         1.0 if r.P1_atm == 1 else cfg.p1_hi,
                                                         0.0 if r.P1_atm == 1 else P2_FIG8)["theta2"])
                         for r in d.itertuples()]
    return res, ratios


FIGS = ("fig5a", "fig5b", "fig7", "fig9b", "fig10b")
THRESH = {"fig5a": 0.02, "fig5b": 0.02, "fig7": 0.005, "fig9b": 0.01, "fig10b": 0.01}   # C8, CHOSEN
FLUX_FIGS = ("fig5a", "fig5b", "fig7")                                                    # the figures that plot fluxes
MISS10B = ((10, 473, "10um_473"), (100, 420, "100um_420"), (100, 450, "100um_450"), (100, 473, "100um_473"))


def _fig10b_misses(cfg, d, dev):
    """The Fig. 10b symbols one by one: the four that reading L misses, the rest, and the P2 that would give the four.

    ``d`` holds the rows compared and ``dev`` their absolute deviations. The P2 values are nan where no P2 between 0
    and the paper's 8e-6 atm criterion (p. 218) gives the four plotted coverages.
    """
    out, rest, p2s, dj = {}, np.ones(len(d), bool), [], []
    for L_um, T, tag in MISS10B:
        at = np.flatnonzero((d["P1_atm"] == 1) & (d["thickness_um"] == L_um) & (d["T_nominal_K"] == T))[0]
        rest[at] = False
        out[f"fig10b_dev_{tag}"] = float(dev[at])
        c, L, read = case(cfg, T), L_um * 1e-4, float(d["theta2_digitised"].iloc[at])
        r = find_roots(lambda q: M.solve_chain(c, L, 1.0, float(q))["theta2"] - read, 0.0, 8e-6, n_scan=3, xtol=1e-13)
        p2s.append(r["roots"][0] if r["roots"] else float("nan"))
        dj.append(abs(M.solve_chain(c, L, 1.0, float(p2s[-1]))["J"] / M.solve_chain(c, L, 1.0)["J"] - 1.0)
                  if r["roots"] else float("nan"))
    out["fig10b_rest_max"] = float(dev[rest].max())
    out["fig10b_n_within"] = int((dev <= THRESH["fig10b"]).sum())
    out["fig10b_n_miss"] = len(dev) - out["fig10b_n_within"]
    out["fig10b_P2_min"], out["fig10b_P2_max"] = float(np.min(p2s)), float(np.max(p2s))
    out["fig10b_P2_dJ"] = float(np.max(dj))
    return out


def figures(cfg, data):
    out = {}
    for r in cfg.readings:
        res, ratios = _figure_model(cfg, r, data)
        for f in FIGS:
            out[f"{f}_score_{r}"] = max(res[f])
            out[f"{f}_n"] = len(res[f])
        out[f"ratio_min_{r}"], out[f"ratio_max_{r}"] = min(ratios), max(ratios)
    if set(cfg.readings) == set(M.READINGS):     # which of the three readings tested pass the thresholds of the flux figures
        out["readings_passing"] = "".join(r for r in M.READINGS
                                          if all(out[f"{f}_score_{r}"] <= THRESH[f] for f in FLUX_FIGS))
        out["rejected_min_factor"] = min(out[f"{f}_score_{r}"] / THRESH[f] for r in ("U", "Z")
                                         for f in FLUX_FIGS)
    ch = cfg.reading
    d10 = data["fig10b"][data["fig10b"]["ncc"] >= NCC_MIN]
    out.update(_fig10b_misses(cfg, d10, np.array(_figure_model(cfg, ch, data, figs=("fig10b",))[0]["fig10b"])))
    resT, _ = _figure_model(cfg, ch, data, abscissa="T_digitised_K", figs=("fig5a", "fig5b"))
    out["fig5a_score_Tdig"], out["fig5b_score_Tdig"] = max(resT["fig5a"]), max(resT["fig5b"])
    # the p. 215 formula value of Ns in place of Table 1's, under the CHOSEN reading
    ns_formula = cfg.p.Nb ** (2.0 / 3.0) / M.N_AV ** (1.0 / 3.0)
    resN, _ = _figure_model(replace(cfg, p=replace(cfg.p, Ns=ns_formula)), ch, data, figs=("fig5a", "fig7"))
    out["fig7_score_Ns_formula"], out["fig5a_score_Ns_formula"] = max(resN["fig7"]), max(resN["fig5a"])
    if set(cfg.readings) == set(M.READINGS):     # the separation of U and Z from L under each of the two CHOSEN inputs
        cfgN = replace(cfg, p=replace(cfg.p, Ns=ns_formula))
        for tag, cf, kw in (("Ns_formula", cfgN, {}), ("Tdig", cfg, {"abscissa": "T_digitised_K"})):
            out[f"rejected_min_factor_{tag}"] = min(
                max(_figure_model(cf, r, data, figs=(f,), **kw)[0][f]) / THRESH[f]
                for r in ("U", "Z") for f in FLUX_FIGS)
    for f in FIGS:
        out[f"{f}_score"] = out[f"{f}_score_{ch}"]
        out[f"{f}_margin"] = THRESH[f] - out[f"{f}_score"]
    out["ratio_min"], out["ratio_max"] = out[f"ratio_min_{ch}"], out[f"ratio_max_{ch}"]
    out["ratio_lo_band"] = abs(out["ratio_min"] / 2.0 - 1.0)
    out["ratio_hi_band"] = abs(out["ratio_max"] / 7.5 - 1.0)
    return out


def text(cfg, data):
    """The text statements of p. 224 on the page's scan (373 to 973 K by 25 K)."""
    out = {}
    Ts = np.arange(373.0, 974.0, 25.0)
    x1 = [M.solve_chain(case(cfg, T), 1e-4, 1.0)["X1"] for T in Ts]
    out["X1_max_1um_1atm_373_973K"] = max(x1)
    for L, tag in THICK:
        out[f"X1_373K_1atm_{tag}"] = M.solve_chain(case(cfg, 373.0), L, 1.0)["X1"]
    out["X1_max_all"] = max(out["X1_max_1um_1atm_373_973K"], out["X1_373K_1atm_10um"], out["X1_373K_1atm_100um"])
    out["X1_sieverts_373K_1atm"] = 1.0 / case(cfg, 373.0).Ks
    out["X1_373K_10atm_P2_4p67544_10um"] = M.solve_chain(case(cfg, 373.0), 1e-3, cfg.p1_hi, P2_FIG8)["X1"]
    out["X1_400K_10atm_P2_4p67544_10um"] = M.solve_chain(case(cfg, 400.0), 1e-3, cfg.p1_hi, P2_FIG8)["X1"]
    th = [M.solve_chain(case(cfg, T), 1e-3, cfg.p1_hi, P2_FIG8)["theta1"] for T in Ts]
    out["theta1_973K_10atm_P2_4p67544_10um"] = th[-1]
    out["theta1_10atm_min"] = min(th + [M.solve_chain(case(cfg, 973.0), L, cfg.p1_hi, P2_FIG8)["theta1"]
                                        for L in (1e-4, 1e-2)])
    return out


# ---------------------------------------------------------------- R5: the pressure exponent
def exponents(cfg, data):
    out = {}
    c7 = case(cfg, 673.0)
    sides = {"none": {}, "h1": {"h2" if cfg.films_swapped else "h1": H_FILM},
             "h2": {"h1" if cfg.films_swapped else "h2": H_FILM}}
    f7 = data["fig7"]
    for s, kw in sides.items():
        Ps = [float(v) for v in f7[f7["series"] == s]["P1_nominal_atm"]]
        Js = [M.solve_chain(c7, 1e-3, P, **kw)["J"] for P in Ps]
        out[f"F7_J_1atm_{s}"] = M.solve_chain(c7, 1e-3, 1.0, **kw)["J"]
        out[f"F7_n_local_1atm_{s}"] = M.n_local(lambda P: M.solve_chain(c7, 1e-3, P, **kw)["J"], 1.0)
        out[f"F7_n_nls_{s}"] = M.fit_nls(Ps, Js)
        out[f"F7_n_loglog_{s}"] = M.fit_loglog(Ps, Js)
    for r in ("U", "Z"):
        out[f"F7_J_1atm_none_reading_{r}"] = M.solve_chain(case(cfg, 673.0, r), 1e-3, 1.0)["J"]
    margins = []
    for rule in ("local_1atm", "nls", "loglog"):
        n0, n1, n2 = (out[f"F7_n_{rule}_{s}"] for s in ("none", "h1", "h2"))
        margins.append(min(0.5 - n0, n1 - 0.5, n2 - n1))
    out["c11_order_margin"] = min(margins)
    tv = data["text"]
    for s, key in (("none", "n_none"), ("h1", "n_h1"), ("h2", "n_h2")):
        printed = float(tv.loc[key, "value"])
        for rule in ("local_1atm", "nls", "loglog"):
            out[f"F7_dn_{rule}_{s}"] = out[f"F7_n_{rule}_{s}"] - printed
    kw = {} if cfg.exp_film_h2 is None else {"h2": cfg.exp_film_h2}
    ts = M.t_star(1e-4, cfg.p)
    for T, tag in ((473.0, "473K"), (ts, "Tstar"), (973.0, "973K")):
        c = case(cfg, T)
        out[f"n_local_1um_{tag}"] = M.n_local(lambda P: M.solve_chain(c, 1e-4, P, **kw)["J"], 1.0)
    out["c10_Tstar_margin"] = min(out["n_local_1um_Tstar"], 0.5 - out["n_local_1um_Tstar"])
    c6 = case(cfg, 673.0)
    for P in (1e-6, 1e-8):
        out[f"n_local_1um_673K_P1_{P:g}"] = M.n_local(lambda q: M.solve_chain(c6, 1e-4, q)["J"], P)
    # what takes over at 1e-8 atm: the flux against the bare-surface adsorption rate, and the coverages against equilibrium
    st = M.solve_chain(c6, 1e-4, 1e-8)
    out["lowP_J_over_ads"] = st["J"] / (M.limits(c6)["adsorption"] * 1e-8)
    out["lowP_theta1_over_eq"] = st["theta1"] / M.theta_eq(c6, 1e-8)
    out["lowP_theta2_over_theta1"] = st["theta2"] / st["theta1"]
    return out


def langmuir(cfg, data):
    """Largest relative flux change, Langmuir (Eqs. 4, 7) against quasi-chemical sticking, 373-973 K by 100 K."""
    out = {}
    for L, tag in THICK:
        dev = []
        for T in (373.0, 473.0, 573.0, 673.0, 773.0, 873.0, 973.0):
            cl = M.with_params(case(cfg, T, langmuir=True), S0=cfg.lang_S0)
            dev.append(abs(M.solve_chain(cl, L, 1.0)["J"] / M.solve_chain(case(cfg, T), L, 1.0)["J"] - 1.0))
        out[f"Langmuir_max_rel_dJ_{tag}"] = max(dev)
    return out


def run(cfg, data, only=STUDIES):
    """Every study named in ``only``; returns one dict."""
    out = {}
    for s in only:
        out.update(globals()[s](cfg, data))
    return out


def check_rows(base):
    """The page's value for every row of data/check_values.csv."""
    return {k: v for k, v in base.items() if np.isscalar(v) and not isinstance(v, (str, bool))}

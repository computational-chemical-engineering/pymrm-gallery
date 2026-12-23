"""Studies of page F2.4 as functions of one configuration, for the results, the claims and the break table.

Each study takes the printed parameters ``p`` (floats), a :class:`model.Config` and a :class:`Solver` (a
per-run cache of solves) and returns a flat dictionary of metrics. Every defect of the break table enters
through the configuration.
"""

from dataclasses import replace

import numpy as np
import pandas as pd

import model as M
from pymrm.checks import find_roots, observed_orders

C0 = M.Config()
N_FINE = (1600, 3200)                          # Richardson pair (first order)
LADDER = (50, 100, 200, 400, 800, 1600, 3200)
U_SWEEP = (0.20, 0.25, 0.30, 0.40)
VARIANTS = {   # alternatives of C10 (both readings)
    "phi_stoich": dict(phi="stoich"), "phi_zero": dict(phi=0.0), "pore_liquid": dict(pore=True),
    "kla_half": dict(kla_fac=0.5), "kla_double": dict(kla_fac=2.0), "equalE": dict(e_equal=True)}
FIG18_U = (0.12, 0.20, 0.30, 0.35, 0.398)      # scoring set: the first column of each curve, then these
PILOT_DT = 0.38
DESIGN = dict(U=0.30, eps_s=0.35)              # KS p. 101: the design case, 0.3 m/s and 35 vol.% solids
FIG18_CURVES = {0.20: (0.16, 0.40), 0.25: (0.12, 0.40), 0.30: (0.12, 0.40), 0.35: (0.12, 0.40)}  # eps_s: U range
FIG15_SK = {0.25: 1.36, 0.35: 1.64}            # U: plateau V_b [m/s] of SK's Fig. 15 (eps_s 0.36), read to 0.01 at 600 dpi
MK_PHI = -0.648                                # contraction factor of Maretto and Krishna (1999, p. 285)
MK_DOUBLE = dict(U=0.40, eps_s=0.25)           # their sensitivity case (p. 287): a doubled
N_MAP = (800, 1600)                            # Richardson pair of the Fig. 18 map (runtime; V-checked at one point)


def printed(df):
    """Printed numbers as floats (the CSV is read with dtype=str)."""
    return {k: float(v) for k, v in df.set_index("name")["value"].items()}


def phi_stoich(p, water_liquid=False):
    """Stoichiometric contraction for 100 % conversion: water as vapour, hydrocarbons liquid."""
    inert = p["inerts"] / 100
    return (inert + (0.0 if water_liquid else (1 - inert) / 3)) - 1


class Solver:
    """Cache of solves within one run (never across runs), with Newton iteration and restart counts."""

    def __init__(self, p):
        self.p = p
        self.cases, self.wm, self.fv = {}, {}, {}
        self.its, self.restarts = [], 0
        self.wm_retries = 0            # well-mixed starts rejected (non-physical root), summed over cases
        self.max_balance = 0.0

    def case(self, cfg):
        if cfg not in self.cases:
            self.cases[cfg] = M.Case(self.p, cfg)
        return self.cases[cfg]

    def well_mixed(self, cfg):
        if cfg not in self.wm:
            self.wm[cfg] = M.well_mixed(self.case(cfg))
            self.wm_retries += self.wm[cfg]["retries"]
        return self.wm[cfg]

    def plug(self, cfg):
        if ("plug", cfg) not in self.wm:
            self.wm[("plug", cfg)] = M.plug_ivp(self.case(cfg))["chi"]
        return self.wm[("plug", cfg)]

    def fv_solve(self, cfg, n, dax):
        """One pymrm solve, warm-started from the nearest solved D_ax of the same configuration and n."""
        key = (cfg, n, dax)
        if key in self.fv:
            return self.fv[key]
        c = self.case(cfg)
        fv = M.DispersedFV(c, n, dax)
        near = [k for k in self.fv if k[0] == cfg and k[1] == n]
        wm_guess = fv.guess_well_mixed(self.well_mixed(cfg))
        guess = wm_guess
        if near:
            kb = min(near, key=lambda k: abs(np.log(max(k[2], 1e-3)) - np.log(max(dax, 1e-3))))
            guess = self.fv[kb]["u"]
        try:
            fv.solve(guess)
        except (RuntimeError, ValueError):
            if guess is wm_guess:
                raise
            self.restarts += 1
            fv.solve(wm_guess)
        r = fv.results()
        r["u"] = fv.u
        r["fv"] = fv
        self.its.append(r["its"])
        self.max_balance = max(self.max_balance, abs(r["balance"]))
        self.fv[key] = r
        return r

    def bvp(self, cfg, dax):
        """solve_bvp (tol 1e-9) warm-started from the pymrm profile at n = 400 of the same point."""
        key = ("bvp", cfg, dax)
        if key not in self.fv:
            c = self.case(cfg)
            fv = self.fv_solve(cfg, 400, dax)["fv"]
            z, y, x = fv.profile()
            zz = np.r_[0.0, z, c.H]
            yy = np.vstack([np.ones(2), y, y[-1]])
            xx = np.vstack([x[0], x, x[-1]])
            gg = c.udf * xx - c.E(dax, no_m=cfg.e_no_m == "all") * np.gradient(xx, zz, axis=0)
            self.fv[key] = M.bvp(c, zz, np.vstack([yy.T, xx.T, gg.T]), dax=dax)
        return self.fv[key]

    def rich(self, cfg, dax, field="chi", pair=N_FINE):
        """Richardson (first order) of a result from a pair of grids (default N_FINE)."""
        a, b = (self.fv_solve(cfg, n, dax)[field] for n in pair)
        return 2.0 * b - a

    def psi(self, cfg, pair=N_FINE):
        """psi at the configuration's own eq. 16 value."""
        return psi_of(self.plug(cfg), self.rich(cfg, self.case(cfg).dax, pair=pair), self.well_mixed(cfg)["chi"])


def psi_of(xp, xd, xw):
    """Mixing measure (CHOSEN): 0 at the plug-flow conversion, 1 at the well-mixed one."""
    return (xp - xd) / (xp - xw)


# ------------------------------------------------------------------ R1: algebra (numpy)
def r1(p, cfg, S):
    """Printed numbers recomputed: eq. 16, DF, SK's 4 m2/s; hydrodynamics at the test condition."""
    out = {}
    nu = p["mu_L"] / p["rho_L"] if cfg.nu_table else None
    rho = M.rho_gas(p, cfg)
    out["dax_7m"] = M.dax_eq16(p, p["U_test"], p["D_T"], nu=nu, dt_pow=cfg.dax_dt_pow)
    out["dax_10m"] = M.dax_eq16(p, p["SK_U"], p["SK_DT"], nu=nu, dt_pow=cfg.dax_dt_pow)
    out["dax_038"] = M.dax_eq16(p, p["U_test"], p["D_T"] if cfg.pilot_dax_7m else PILOT_DT, nu=nu,
                                dt_pow=cfg.dax_dt_pow)
    out["dax_3p2m"] = M.dax_eq16(p, p["SK_U"], 3.2, nu=nu, dt_pow=cfg.dax_dt_pow)
    out["sk_fig15_vb"] = float(np.mean(list(FIG15_SK.values())))     # halfway between 0.25 and 0.35 m/s
    out["sk_fig15_dax"] = M.dax_sk(p, out["sk_fig15_vb"], p["SK_DT"], cfg.dax_dt_pow)
    out["DF"] = M.density_factor(p, rho)
    h_sk = M.hydrodynamics(p, p["SK_U"], p["SK_eps_s"], p["SK_DT"], "B", p["rho_G_ref"])
    vb_sk = h_sk["vb"] * (M.density_factor(p, rho) if cfg.sk_df else 1.0)
    out["sk_vb_10m"] = vb_sk
    out["sk_dax_10m"] = M.dax_sk(p, vb_sk, p["SK_DT"], cfg.dax_dt_pow)
    out["recipe_ratio_10m"] = out["dax_10m"] / out["sk_dax_10m"]
    for rd in ("A", "B"):
        c = S.case(replace(cfg, reading=rd))
        out[f"vb_{rd}"], out[f"eb_{rd}"], out[f"e_{rd}"] = c.h["vb"], c.h["eb"], c.h["e"]
        out[f"K_CO_{rd}"], out[f"cat_{rd}"] = c.K[0], c.cat
        E = c.E()
        out[f"Efac_CO_{rd}"] = E[0] / c.dax
        out[f"Pe_CO_{rd}"] = c.ub0 * c.H / E[0]
        out[f"sk_dax_{rd}"] = M.dax_sk(p, c.h["vb"], cfg.D_T, cfg.dax_dt_pow)
    c = S.case(cfg)
    out["udf"], out["edf"], out["db"], out["af"] = c.udf, c.h["edf"], c.h["db"], c.h["af"]
    out["vs"] = c.h["vs"]
    out["rate_feed"] = c.r0
    out["order_feed"] = 2 / (1 + c.b * c.c_in[0] * c.pfac)
    out["a"], out["b"] = c.a, c.b
    out["c_in_CO"], out["c_in_H2"] = c.c_in
    out["rho_p_from_Vo"] = 1 / (p["V_o"] + 1 / p["rho_SK"])
    out["eps_p"] = p["V_o"] * p["rho_p"]
    # cooling tubes (p. 101) and the ASF mass fraction (p. 101): evidence for the README findings
    n_t = p["N_tubes_text"] if cfg.tubes_N is None else cfg.tubes_N
    out["pitch_N6000"] = np.sqrt(np.pi / 4 * p["D_T"] ** 2 / n_t)
    out["pitch_N2700"] = np.sqrt(np.pi / 4 * p["D_T"] ** 2 / 2700)
    out["pitch_N5900"] = np.sqrt(np.pi / 4 * p["D_T"] ** 2 / 5900)
    out["tube_frac_N6000"] = n_t * (p["d_t"] * 1e-3) ** 2 / p["D_T"] ** 2
    al = p["alpha_ASF"] if cfg.asf_alpha is None else cfg.asf_alpha
    wk = lambda k: al ** (k - 1) * (k - (k - 1) * al)    # noqa: E731  mass fraction of C_k+ with x_n ~ alpha^(n-1)
    out["asf_c10_c5"] = wk(10) / wk(5)
    out["phi_stoich"] = phi_stoich(p, cfg.phi_water_liquid)
    out["p_text_over_table"] = p["P_text"] / p["P"]
    return out


# ------------------------------------------------------------------ R2: readings scored against Fig. 18 (scipy)
def r2(p, cfg, S, fig18):
    """Well-mixed conversion against the 20 scoring points of Fig. 18, both readings."""
    out = {}
    pts = scoring_points(fig18)
    for rd in ("A", "B"):
        rd_used = cfg.score_as or rd
        dev = np.array([S.well_mixed(replace(cfg, reading=rd_used, U=U, eps_s=es))["chi"] - chi
                        for es, U, chi in pts])
        out[f"rms_{rd}"] = float(np.sqrt(np.mean(dev ** 2)))
        out[f"maxabs_{rd}"] = float(np.max(np.abs(dev)))
        for U in (0.12, 0.40):
            out[f"wm_es030_U{int(round(U * 100)):03d}_{rd}"] = S.well_mixed(
                replace(cfg, reading=rd_used, U=U, eps_s=0.30))["chi"]
    out["rms_gap"] = out["rms_A"] - out["rms_B"]
    out["n_points"] = len(pts)
    return out


def r2_mk(p, cfg, S, fig18):
    """The rms of reading MK on the same 20 points, and what doubling a does (B), with both bases of the rate."""
    dev = np.array([S.well_mixed(replace(cfg, reading="MK", U=U, eps_s=es))["chi"] - chi
                    for es, U, chi in scoring_points(fig18)])
    out = dict(rms_MK=float(np.sqrt(np.mean(dev ** 2))))
    for tag, fac in (("", cfg.a_fac), ("_meas", cfg.meas_fac)):     # productivity goes as U chi, at fixed U as chi
        x1, x2 = (S.well_mixed(replace(cfg, reading="B", a_fac=k * fac, **MK_DOUBLE))["chi"] for k in (1.0, 2.0))
        out[f"double_a_gain{tag}"] = 100.0 * (x2 / x1 - 1.0)        # per cent
    return out


def scoring_points(fig18):
    """(eps_s, U, chi) of the scoring set: U 0.12 (0.16 for eps_s 0.20, whose curve starts there), 0.20, 0.30,
    0.35 and 0.398."""
    pts = []
    for es, grp in fig18.groupby("eps_s", sort=False):
        first = grp["U_m_per_s"].min()
        for row in grp.itertuples():
            if row.U_m_per_s == first or row.U_m_per_s in FIG18_U[1:]:
                pts.append((float(es), float(row.U_m_per_s), float(row.chi_read)))
    return pts


# ------------------------------------------------------------------ R3: headline (pymrm)
def r3(p, cfg, S):
    """Well-mixed, dispersed (eq. 16 and SK) and plug-flow conversions at the test condition, both readings."""
    out = {}
    for rd in ("A", "B"):
        cf = replace(cfg, reading=rd)
        c = S.case(cf)
        xw = S.well_mixed(cf)
        xp = S.plug(cf)
        xd = S.rich(cf, c.dax)
        out[f"X_wm_{rd}"], out[f"X_plug_{rd}"], out[f"X_D_{rd}"] = xw["chi"], xp, xd
        out[f"psi_{rd}"] = psi_of(xp, xd, xw["chi"])
        cfn = replace(cf, e_no_m="all")             # E_i without 1/m_i, every route (the solubility cause removed)
        out[f"psi_noM_{rd}"] = psi_of(xp, S.rich(cfn, S.case(cfn).dax), xw["chi"])
        out[f"deficit_{rd}"] = xd - xw["chi"]
        out[f"cost_points_{rd}"] = 100.0 * out[f"deficit_{rd}"]     # points of conversion
        out[f"wratio_{rd}"] = S.rich(cf, c.dax, "xco_ratio")
        lo = [S.fv_solve(cf, n, c.dax)["fv"].faces()[0][2] for n in N_FINE]
        out[f"wbottom_{rd}"] = 2 * lo[1] - lo[0]
        out[f"wwm_{rd}"] = xw["x"][0]
        out[f"dax_{rd}"] = c.dax
        out[f"X_1e4_{rd}"] = S.rich(cf, 1e4)
        out[f"wm_gap_{rd}"] = abs(out[f"X_1e4_{rd}"] - xw["chi"])
        # SK recipe at the reactor
        csk = replace(cf, dax="sk")
        dsk = S.case(csk).dax
        out[f"X_SK_{rd}"] = S.rich(cf, dsk)
        out[f"psi_SK_{rd}"] = psi_of(xp, out[f"X_SK_{rd}"], xw["chi"])
        out[f"daxSK_{rd}"] = dsk
        # plug flow through pymrm (E = 0) against the IVP (V4)
        out[f"X_plugfv_{rd}"] = S.rich(cf, 0.0)
        out[f"plug_gap_{rd}"] = abs(out[f"X_plugfv_{rd}"] - xp)
    out["psi_max_AB"] = max(out["psi_A"], out["psi_B"])
    out["deficit_min_AB"] = min(out["deficit_A"], out["deficit_B"])
    out["wratio_max_AB"] = max(out["wratio_A"], out["wratio_B"])
    out["psi_SK_max_AB"] = max(out["psi_SK_A"], out["psi_SK_B"])
    out["plug_gap_max"] = max(out["plug_gap_A"], out["plug_gap_B"])
    return out


# ------------------------------------------------------------------ R4: root, U sweep, CHOSEN alternatives
def r4_root(p, cfg, S):
    """D_ax at which psi = 0.5, by find_roots on log10 D_ax in [0, 3], both readings.

    The baseline raises unless there is exactly one root; a break row without one records nan for the root
    metrics only (the row's other claims are still recorded).
    """
    out = {}
    for rd in ("A", "B"):
        cf = replace(cfg, reading=rd)
        xw = S.well_mixed(cf)["chi"]
        xp = S.plug(cf)
        f = lambda lg: psi_of(xp, S.rich(cf, 10.0 ** lg), xw) - 0.5    # noqa: E731
        res = find_roots(f, 0.0, 3.0, n_scan=7, xtol=1e-7)
        if len(res["roots"]) != 1:
            if cfg == C0:
                raise RuntimeError(f"psi = 0.5: {len(res['roots'])} roots on D_ax in [1, 1000] ({rd})")
            out[f"dax_half_{rd}"] = out[f"dax_half_ratio_{rd}"] = np.nan
            continue
        out[f"dax_half_{rd}"] = 10.0 ** res["roots"][0]
        out[f"dax_half_ratio_{rd}"] = out[f"dax_half_{rd}"] / S.case(cf).dax
    out["dax_half_ratio_min"] = min(out["dax_half_ratio_A"], out["dax_half_ratio_B"])
    return out


def r4_sweep(p, cfg, S):
    """psi over U at eps_s 0.30, both readings (U 0.35 from the headline)."""
    out = {}
    for rd in ("A", "B"):
        for U in U_SWEEP:
            cf = replace(cfg, reading=rd, U=U)
            c = S.case(cf)
            xw = S.well_mixed(cf)["chi"]
            xp = S.plug(cf)
            xd = S.rich(cf, c.dax)
            tag = f"{rd}_U{int(round(U * 100)):03d}"
            out[f"Xwm_{tag}"], out[f"Xp_{tag}"], out[f"XD_{tag}"] = xw, xp, xd
            out[f"psi_{tag}"] = psi_of(xp, xd, xw)
    out["psi_sweep_max"] = max(v for k, v in out.items() if k.startswith("psi_"))
    return out


def r4_variants(p, cfg, S):
    """The alternatives of C10 at the test condition, both readings (reading A with the suffix _A)."""
    out = {}
    for rd, suf in (("B", ""), ("A", "_A")):
        for name, kw in VARIANTS.items():
            kw = dict(kw)
            if kw.get("phi") == "stoich":
                kw["phi"] = phi_stoich(p, cfg.phi_water_liquid)
            cf = replace(cfg, reading=rd, **kw)
            c = S.case(cf)
            xw = S.well_mixed(cf)["chi"]
            xp = S.plug(cf)
            xd = S.rich(cf, c.dax)
            out[f"var_X_{name}{suf}"], out[f"var_psi_{name}{suf}"] = xd, psi_of(xp, xd, xw)
        out[f"var_psi_max{suf}"] = max(out[f"var_psi_{name}{suf}"] for name in VARIANTS)
    return out


def r4_points(p, cfg, S):
    """psi at the design case and at U = 0.35 m/s on every solids fraction of Fig. 18, both readings (N_MAP)."""
    out = {}
    for rd in ("B", "A"):
        out[f"psi_design_{rd}"] = S.psi(replace(cfg, reading=rd, **DESIGN), pair=N_MAP)
        for es in FIG18_CURVES:
            out[f"psi_U035_es{int(round(es * 100)):03d}_{rd}"] = S.psi(replace(cfg, reading=rd, U=0.35, eps_s=es),
                                                                       pair=N_MAP)
        out[f"psi_U035_max_{rd}"] = max(out[f"psi_U035_es{int(round(es * 100)):03d}_{rd}"] for es in FIG18_CURVES)
    out["psi_U035_max_AB"] = max(out["psi_U035_max_A"], out["psi_U035_max_B"])
    return out


def r4_range(p, cfg, S):
    """psi over the velocities of each Fig. 18 curve, both readings (N_MAP).

    Per curve: a 7-point scan of psi(U) over the curve's U range, every crossing of psi = 0.5 by find_roots, and
    the largest psi from a bounded maximisation around the largest scan value.
    """
    from scipy.optimize import minimize_scalar
    out = {}
    for rd in ("B", "A"):
        for es, (lo, hi) in FIG18_CURVES.items():
            tag = f"es{int(round(es * 100)):03d}_{rd}"
            f = lambda U: S.psi(replace(cfg, reading=rd, U=U, eps_s=es), pair=N_MAP)    # noqa: E731
            us = np.linspace(lo, hi, 7)
            vals = np.array([f(u) for u in us])
            res = find_roots(lambda U: f(U) - 0.5, lo, hi, n_scan=7, xtol=1e-6)
            if res["failed"] or (len(res["roots"]) > 1 and cfg == C0):
                raise RuntimeError(f"psi = 0.5 on eps_s {es} ({rd}): {res['message']}")
            out[f"n_half_{tag}"] = len(res["roots"])
            out[f"U_half_{tag}"] = res["roots"][0] if len(res["roots"]) == 1 else np.nan   # nan: none, or several
            i = int(np.argmax(vals))
            if 0 < i < len(us) - 1:
                m = minimize_scalar(lambda U: -f(U), bounds=(us[i - 1], us[i + 1]), method="bounded",
                                    options={"xatol": 1e-5})
                out[f"psi_Umax_{tag}"], out[f"U_psimax_{tag}"] = max(-m.fun, vals[i]), m.x
            else:                                   # at the end of the curve's range: at or beyond it
                out[f"psi_Umax_{tag}"], out[f"U_psimax_{tag}"] = vals[i], us[i]
        out[f"n_curves_flip_{rd}"] = sum(out[f"psi_Umax_es{int(round(es * 100)):03d}_{rd}"] > 0.5
                                         for es in FIG18_CURVES)
    return out


# ------------------------------------------------------------------ R5: pilot column (CHOSEN hypothetical)
def r5(p, cfg, S):
    """The same H, U and eps_s at D_T = 0.38 m with eq. 16 at that diameter, both readings (A with suffix _A)."""
    out = {}
    for rd, suf in (("B", ""), ("A", "_A")):
        cf = replace(cfg, reading=rd, D_T=PILOT_DT)
        c = S.case(cf)
        c7 = S.case(replace(cfg, reading=rd))
        xd = S.rich(cf, c.dax)
        x7 = S.rich(replace(cfg, reading=rd), c7.dax)
        out.update({f"pilot_sf{suf}": c.h["sf"], f"pilot_sf7{suf}": c7.h["sf"], f"pilot_dax{suf}": c.dax,
                    f"pilot_X{suf}": xd, f"pilot_shift{suf}": xd - x7,
                    f"pilot_eb_diff{suf}": abs(c.h["eb"] - c7.h["eb"]),
                    f"pilot_gap{suf}": S.plug(cf) - x7})    # the whole plug-to-dispersed gap of the 7 m column
    return out


# ------------------------------------------------------------------ the rate as measured; the holdup of [44]
def r_meas(p, cfg, S):
    """The headline quantities with the rate as measured (a times ``cfg.meas_fac``), both readings (N_MAP)."""
    out = {}
    for rd in ("B", "A"):
        cf = replace(cfg, reading=rd, a_fac=cfg.meas_fac)
        c = S.case(cf)
        xw, xp, xd = S.well_mixed(cf)["chi"], S.plug(cf), S.rich(cf, c.dax, pair=N_MAP)
        out[f"X_wm_meas_{rd}"], out[f"X_plug_meas_{rd}"], out[f"X_D_meas_{rd}"] = xw, xp, xd
        out[f"psi_meas_{rd}"] = psi_of(xp, xd, xw)
        out[f"cost_points_meas_{rd}"] = 100.0 * (xd - xw)
        out[f"wratio_meas_{rd}"] = S.rich(cf, c.dax, "xco_ratio", pair=N_MAP)
        out[f"psi_noM_meas_{rd}"] = psi_of(xp, S.rich(replace(cf, e_no_m="all"), c.dax, pair=N_MAP), xw)
        cp = replace(cf, D_T=PILOT_DT)
        out[f"pilot_shift_meas_{rd}"] = S.rich(cp, S.case(cp).dax, pair=N_MAP) - xd
        out[f"psi_design_meas_{rd}"] = S.psi(replace(cf, **DESIGN), pair=N_MAP)
        out[f"psi_U035_max_meas_{rd}"] = max(S.psi(replace(cf, U=0.35, eps_s=es), pair=N_MAP) for es in FIG18_CURVES)
    out["psi_U035_max_meas_AB"] = max(out["psi_U035_max_meas_A"], out["psi_U035_max_meas_B"])
    return out


def r_meas_range(p, cfg, S):
    """:func:`r4_range` with the rate as measured: the same metrics with ``meas_`` before the curve's tag."""
    out = r4_range(p, replace(cfg, a_fac=cfg.meas_fac), S)
    return {k.replace("_es", "_meas_es").replace("flip_", "flip_meas_"): v for k, v in out.items()}


def r_mk(p, cfg, S):
    """psi with the large-bubble holdup of Maretto and Krishna (reading MK), and with their contraction (B)."""
    cf = replace(cfg, reading="MK")
    c, cp = S.case(cf), replace(cf, D_T=PILOT_DT)
    out = dict(psi_MK=S.psi(cf, pair=N_MAP), X_D_MK=S.rich(cf, c.dax, pair=N_MAP), eb_MK=c.h["eb"],
               eb_pilot_MK=S.case(cp).h["eb"])
    out["psi_U035_max_MK"] = max(S.psi(replace(cf, U=0.35, eps_s=es), pair=N_MAP) for es in FIG18_CURVES)
    out["pilot_shift_MK"] = S.rich(cp, S.case(cp).dax, pair=N_MAP) - out["X_D_MK"]
    out["psi_phi_MK"] = S.psi(replace(cfg, reading="B", phi=MK_PHI), pair=N_MAP)
    return out


# ------------------------------------------------------------------ validations
def v_identities(p, cfg, S):
    """C13 zero order at three D_ax and every n; C17 syngas balance of every solve of the ladder."""
    cz = replace(cfg, rate="zero")
    c = S.case(cz)   # closed form with 3 mol syngas per mol CO, whatever the residual uses
    closed = 3 * c.cat * c.r0 * c.H / (c.U * c.c_in.sum())
    dev = 0.0
    for dax in (1e4, c.dax, 1.0):
        for n in LADDER:
            dev = max(dev, abs(S.fv_solve(cz, n, dax)["chi"] - closed) / closed)
    zb = S.fv_solve(cz, 400, c.dax)["chi"]
    return dict(zero_closed=closed, zero_dev=dev, zero_chi_n400=zb)


def v_linear(p, cfg, S):
    """C14 linear surrogate: pymrm Richardson of the CO conversion against the matrix-exponential form."""
    cl = replace(cfg, rate="linear", phi=0.0)
    c = S.case(cl)
    out = {}
    for tag, dax in (("ks", c.dax), ("d1", 1.0)):
        a, b = (S.fv_solve(cl, n, dax) for n in N_FINE)
        chico = [1 - (c.ub0 * r["fv"].faces()[1][0] + c.udf * r["fv"].faces()[1][2]) / c.U for r in (a, b)]
        out[f"lin_rich_{tag}"] = 2 * chico[1] - chico[0]
        out[f"lin_exact_{tag}"] = M.linear_exact(c, dax)
    out["lin_gap"] = abs(out["lin_rich_ks"] - out["lin_exact_ks"])
    out["klin"] = c.klin
    return out


def v_bvp(p, cfg, S):
    """C15 pymrm Richardson against scipy solve_bvp (tol 1e-9) warm-started from the pymrm profile."""
    out = {}
    for rd in ("A", "B"):
        cf = replace(cfg, reading=rd)
        c = S.case(cf)
        b = S.bvp(cf, c.dax)
        out[f"X_bvp_{rd}"] = b["chi"]
        out[f"bvp_gap_{rd}"] = abs(S.rich(cf, c.dax) - b["chi"])
        out[f"wratio_bvp_{rd}"] = b["xco_ratio"]
    out["bvp_gap_max"] = max(out["bvp_gap_A"], out["bvp_gap_B"])
    return out


def v_orders(p, cfg, S):
    """C16 observed orders on the ladder 50..3200 for three quantities; the balance of every solve (C17)."""
    out = {}
    cB = replace(cfg, reading="B")
    cl = replace(cfg, rate="linear", phi=0.0)
    q = {"chi_ks": lambda n: S.fv_solve(cB, n, S.case(cB).dax)["chi"],
         "chi_d1": lambda n: S.fv_solve(cB, n, 1.0)["chi"],
         "chico_lin": lambda n: (lambda r, c: 1 - (c.ub0 * r["fv"].faces()[1][0]
                                                  + c.udf * r["fv"].faces()[1][2]) / c.U)(
             S.fv_solve(cl, n, S.case(cl).dax), S.case(cl))}
    omin, omax = np.inf, -np.inf
    for k, fn in q.items():
        st = observed_orders(fn, LADDER)
        o = np.asarray(st["orders"])[-4:]
        out[f"orders_{k}_min"], out[f"orders_{k}_max"] = float(o.min()), float(o.max())
        omin, omax = min(omin, o.min()), max(omax, o.max())
        v = np.asarray(st["values"])
        out[f"finest_diff_{k}"] = abs(v[-1] - v[-2])
    out["orders_min"], out["orders_max"] = float(omin), float(omax)
    out["finest_diff_min"] = min(out[f"finest_diff_{k}"] for k in q)
    bal = [abs(S.fv_solve(cB, n, S.case(cB).dax)["balance"]) for n in LADDER]
    out["balance_max"] = max(bal)
    out["_balance_by_n"] = dict(zip(LADDER, bal))
    out["order_companion"] = out["finest_diff_min"] / max(out["balance_max"], 1e-16)
    return out


def v_wm(p, cfg, S):
    """C18 pymrm at D_ax = 1e4 against the well-mixed route (reading B)."""
    cf = replace(cfg, reading="B")
    return dict(wm_route_gap=abs(S.rich(cf, 1e4) - S.well_mixed(cf)["chi"]))


# ------------------------------------------------------------------ check table rows
def check_rows(p, R, S, route="bvp"):
    """The page's value for every row of data/check_values.csv.

    Rows of the dispersed model come from the page's solve_bvp route (``route="bvp"``, the route the check script
    used) or from the pymrm Richardson values (``route="fv"``); the pymrm values are compared with the solve_bvp
    route in C15 and over every dispersed point here (``fv_vs_bvp``).
    """
    v, gaps = {}, []

    def solve(cfg, dax):
        if route == "bvp":
            return S.bvp(cfg, dax)
        lo = [S.fv_solve(cfg, n, dax)["fv"].faces()[0][2] for n in N_FINE]
        return dict(chi=S.rich(cfg, dax), xco_ratio=S.rich(cfg, dax, "xco_ratio"), xco_0=2 * lo[1] - lo[0])

    def disp(cfg, dax):
        b = solve(cfg, dax)
        gaps.append(abs(S.rich(cfg, dax) - S.bvp(cfg, dax)["chi"]))
        return b

    def psi_b(cfg, xd):
        c = S.case(cfg)
        return psi_of(S.plug(cfg), xd, S.well_mixed(cfg)["chi"])

    v["alg_a_T513"], v["alg_b_T513"] = R["a"], R["b"]
    v["alg_c_in_CO"], v["alg_c_in_H2"] = R["c_in_CO"], R["c_in_H2"]
    v["alg_rate_feed"], v["alg_order_feed"] = R["rate_feed"], R["order_feed"]
    v["alg_DF"], v["alg_rho_p_from_Vo_rhoSK"], v["alg_eps_p"] = R["DF"], R["rho_p_from_Vo"], R["eps_p"]
    for k in ("edf", "vs", "udf", "db", "af"):
        v[f"alg_A_U035_es030_{k}"] = R[k]
    for rd in ("A", "B"):
        v[f"alg_{rd}_U035_es030_vb"], v[f"alg_{rd}_U035_es030_eb"] = R[f"vb_{rd}"], R[f"eb_{rd}"]
        v[f"alg_{rd}_U035_es030_e"] = R[f"e_{rd}"]
        v[f"alg_Pe_CO_U035_{rd}"], v[f"alg_K_CO_U035_{rd}"] = R[f"Pe_CO_{rd}"], R[f"K_CO_{rd}"]
        v[f"alg_cat_U035_{rd}"] = R[f"cat_{rd}"]
        v[f"alg_SK_Dax_reactor_U035_{rd}"] = R[f"sk_dax_{rd}"]
    v["alg_Dax_KS_7m_U035"], v["alg_Dax_KS_10m_U030"] = R["dax_7m"], R["dax_10m"]
    v["alg_Dax_KS_0p38m_U035"] = R["dax_038"]
    v["alg_SK_Vb_10m_U030_es036"], v["alg_SK_Dax_10m_U030_es036"] = R["sk_vb_10m"], R["sk_dax_10m"]
    v["alg_ASF_C10_over_C5"], v["alg_phi_stoich_vapour"] = R["asf_c10_c5"], R["phi_stoich"]
    for N in (2700, 5900, 6000):
        v[f"alg_pitch_square_N{N}"] = R[f"pitch_N{N}"]
    v["alg_tube_area_fraction_N6000"] = R["tube_frac_N6000"]
    for rd in ("A", "B"):
        cf = replace(C0, reading=rd)
        c = S.case(cf)
        v[f"m_{rd}_X_wellmixed"], v[f"m_{rd}_X_plug"] = R[f"X_wm_{rd}"], R[f"X_plug_{rd}"]
        b = disp(cf, c.dax)
        v[f"m_{rd}_X_DaxKS"], v[f"m_{rd}_psi_DaxKS"] = b["chi"], psi_b(cf, b["chi"])
        v[f"m_{rd}_wCO_top_over_bottom_DaxKS"], v[f"m_{rd}_wCO_bottom_over_feed_DaxKS"] = b["xco_ratio"], b["xco_0"]
        bs = disp(cf, S.case(replace(cf, dax="sk")).dax)
        v[f"m_{rd}_X_DaxSK"], v[f"m_{rd}_psi_DaxSK"] = bs["chi"], psi_b(cf, bs["chi"])
        v[f"m_{rd}_X_Dax1e4"] = disp(cf, 1e4)["chi"]
        v[f"m_{rd}_wCO_wellmixed_over_feed"] = R[f"wwm_{rd}"]
        f = lambda lg: psi_b(cf, solve(cf, 10.0 ** lg)["chi"]) - 0.5    # noqa: E731
        rr = find_roots(f, 0.0, 3.0, n_scan=7, xtol=1e-9)["roots"]
        if len(rr) != 1:
            raise RuntimeError(f"{route} route: psi = 0.5 root not unique")
        v[f"m_{rd}_Dax_at_psi_half"] = 10.0 ** rr[0]
        for U in U_SWEEP:
            tag, t2 = f"{rd}_U{int(round(U * 100)):03d}", f"m_{rd}_U{int(round(U * 100)):03d}"
            cu = replace(cf, U=U)
            bu = disp(cu, S.case(cu).dax)
            v[f"{t2}_X_wellmixed"], v[f"{t2}_X_DaxKS"] = R[f"Xwm_{tag}"], bu["chi"]
            v[f"{t2}_X_plug"], v[f"{t2}_psi_DaxKS"] = R[f"Xp_{tag}"], psi_b(cu, bu["chi"])
    for name, kw in VARIANTS.items():
        if name == "equalE":                    # a diagnostic of the page; the check table has no row for it
            continue
        kw = dict(kw)
        if kw.get("phi") == "stoich":
            kw["phi"] = phi_stoich(p)
        cf = replace(C0, reading="B", **kw)
        bv = disp(cf, S.case(cf).dax)
        v[f"m_rob_{name}_X_DaxKS"], v[f"m_rob_{name}_psi_DaxKS"] = bv["chi"], psi_b(cf, bv["chi"])
    cp, c7 = replace(C0, D_T=PILOT_DT), C0
    xp_ = disp(cp, S.case(cp).dax)["chi"]
    v["m_pilot038_B_sf"], v["m_pilot038_B_X_DaxKS"] = R["pilot_sf"], xp_
    v["m_pilot038_B_X_minus_7m"] = xp_ - solve(c7, S.case(c7).dax)["chi"]
    v["id_zero_order_X_exact"] = R["zero_closed"]
    cz = replace(C0, rate="zero")
    for tag, dax in (("1e+04", 1e4), ("10.26", S.case(cz).dax), ("1", 1.0)):
        v[f"id_zero_order_X_bvp_Dax{tag}"] = disp(cz, dax)["chi"]
    v["lin_klin"] = R["klin"]
    v["lin_XCO_exact_Dax10.26"], v["lin_XCO_exact_Dax1"] = R["lin_exact_ks"], R["lin_exact_d1"]
    for rd in ("A", "B"):
        v[f"score_{rd}_wm_rms_fig18"], v[f"score_{rd}_wm_maxabs_fig18"] = R[f"rms_{rd}"], R[f"maxabs_{rd}"]
        v[f"score_{rd}_wm_es030_U012"] = R[f"wm_es030_U012_{rd}"]
        v[f"score_{rd}_wm_es030_U040"] = R[f"wm_es030_U040_{rd}"]
    return v, dict(fv_vs_bvp_max=max(gaps), fv_vs_bvp_n=len(gaps))


def run_all(p, cfg, fig18, S=None, only=None):
    """Run every study (or those named in ``only``) for one configuration; returns (metrics, solver)."""
    S = Solver(p) if S is None else S
    studies = {"r1": lambda: r1(p, cfg, S), "r2": lambda: r2(p, cfg, S, fig18), "r2_mk": lambda: r2_mk(p, cfg, S, fig18),
               "r3": lambda: r3(p, cfg, S),
               "root": lambda: r4_root(p, cfg, S), "sweep": lambda: r4_sweep(p, cfg, S),
               "variants": lambda: r4_variants(p, cfg, S), "r5": lambda: r5(p, cfg, S),
               "ident": lambda: v_identities(p, cfg, S), "linear": lambda: v_linear(p, cfg, S),
               "bvp": lambda: v_bvp(p, cfg, S), "orders": lambda: v_orders(p, cfg, S),
               "wm": lambda: v_wm(p, cfg, S), "points": lambda: r4_points(p, cfg, S),
               "range": lambda: r4_range(p, cfg, S), "meas": lambda: r_meas(p, cfg, S),
               "meas_range": lambda: r_meas_range(p, cfg, S), "mk": lambda: r_mk(p, cfg, S)}
    out = {}
    for k, f in studies.items():
        if only is None or k in only:
            n0 = S.wm_retries
            out.update(f())
            out[f"wm_retries_{k}"] = S.wm_retries - n0     # well-mixed starts rejected in this study
    return out, S


def load_fig18(load_data, page):
    """Fig. 18 reads (digitised), as floats."""
    return load_data("krishna-sie-2000-fig18-reads.csv", page=page).astype(float)


__all__ = ["C0", "Solver", "run_all", "check_rows", "printed", "load_fig18", "pd"]


def derived(out):
    """Metrics combining several studies (computed after them, also in each break row)."""
    if "psi_sweep_max" in out and "psi_max_AB" in out:
        out["psi_U_max"] = max(out["psi_sweep_max"], out["psi_max_AB"])
    return out


STUDY_SETS = {
    "algebra": ("r1",),
    "score": ("r2",),
    "pymrm": ("r3", "root", "sweep", "variants", "r5", "ident", "linear", "bvp", "orders", "wm"),
}
STUDY_SETS["dispersion"] = ("r1",) + STUDY_SETS["pymrm"] + ("points",)     # the map's points at 0.35 m/s and design
STUDY_SETS["dispersion_meas"] = STUDY_SETS["dispersion"] + ("meas", "mk")  # and the alternatives of the rate and holdup
STUDY_SETS["dispersion_map"] = STUDY_SETS["dispersion"] + ("range",)       # the scan of the Fig. 18 curves
STUDY_SETS["all"] = ("r1", "r2", "r2_mk") + STUDY_SETS["pymrm"]
STUDY_SETS["well_mixed"] = ("r2", "r3", "root", "sweep", "variants", "wm")
STUDY_SETS["plug"] = ("r3", "root", "sweep", "variants")
STUDY_SETS["sk_recipe"] = ("r1", "r3")           # the SK recipe enters only R1 and the SK point of R3
STUDY_SETS["measured"] = ("meas", "meas_range")  # only the rate as measured
STUDY_SETS["pilot"] = ("r1", "r5")               # only a diameter other than 7 m
STUDY_SETS["stoich_phi"] = ("r1", "variants")    # only the stoichiometric alternative

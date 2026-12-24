"""Studies of the G1.4 page as functions of one configuration, for the results and the break table.

Each study takes the digitised data (a dict of DataFrames), the W91c property table and a :class:`Config`,
and returns a flat dict of numbers (claim inputs) plus entries starting with ``_`` (arrays for figures and
diagnostics). A :class:`Config` field is a defect of the break table; ``C0`` is the clean configuration.
No plotting here and no file access.
"""
from dataclasses import dataclass, replace

import numpy as np
from pymrm.checks import observed_orders

import model as M

P6, P03, P01 = 6e6, 3e5, 1e5          # Pa, the legends of Figs 3-5 (MPa)
H_BED = 2.5                            # m, CHOSEN bed height for the axial profile
RE_LOW = {"eg40_0.3MPa": 6.0, "ethanol_0.1MPa": 20.0, "water_pair": 20.0}   # low-Re windows (plan)
RE_MIN = 0.13
GG_MIN = 0.10                          # kg/m2 s, Fig. 9 window (CHOSEN in the plan)
LADDER = (25, 50, 100, 200, 400, 800)
SPLIT_RE_MARGIN = 3.0                  # C7 rule: fold of reading d at least 3 below the curve end


@dataclass(frozen=True)
class Config:
    """Configuration: every field other than its default is a break-table defect.

    Attributes
    ----------
    fgl : bool
        Gas-liquid drag on in every study (``False``: removed everywhere).
    eps_wammes : float
        Porosity of the Wammes bed of Figs 3-5 (printed 0.39).
    mug_liquid : bool
        Gas viscosity set to the liquid viscosity everywhere.
    fric_hydro_drop : bool
        The frictional reading of Fig. 4 computed without its hydrostatic term.
    reading_a_fgl : bool
        ``f_GL`` switched on inside reading a.
    eg_mu_water : bool
        40 % ethylene glycol given the water viscosity.
    d_square : bool
        Reading d computed with ``j_r**2``.
    rho_fgl_1bar : bool
        Gas density at 1 bar inside ``f_GL`` only.
    gamma_L, gamma_G : float
        Shape factors of the liquid and gas inertia terms (relaxation length); A99 p. 790: 4/3 and 1.
    fv_frozen : bool
        pymrm axial route only: gas density frozen at the inlet.
    fv_src_c, fv_src_pow : float
        pymrm axial route only: source times ``1 + fv_src_c / n**fv_src_pow``.
    eps_fig9 : float
        Porosity of Larachi's bed of Fig. 9 (printed 0.38).
    T : float
        Temperature (K) everywhere.
    frozen_rho : bool
        Gas density frozen at the inlet in both axial routes.
    tele_offset : float
        Telescoping sum only: inlet value ``1 + tele_offset``.
    brentq_shift : float
        ``brentq`` route of the sweeps only: ``j_L`` relatively higher by this amount.
    radau_H : float
        Radau reference only: bed height times this factor.
    id_ergun_scale : float
        Identity checks only: Eq. 10's ``A`` and ``B`` (the closed form of reading a and the limit of Eq. 12c)
        times ``1 + id_ergun_scale``.
    probe_jG : float
        Gas flux (m/s) of the small-gas-flow probe of the fold (Reuse).
    mu_probe : float
        Fig. 3 only: the water viscosity (Pa s) of the probe that rescores the split of reading c with N2 (Table 2
        prints 1.0 mPa s, so 1.01 mPa s lies within its last printed digit).
    """
    fgl: bool = True
    eps_wammes: float = 0.39
    mug_liquid: bool = False
    fric_hydro_drop: bool = False
    reading_a_fgl: bool = False
    eg_mu_water: bool = False
    d_square: bool = False
    rho_fgl_1bar: bool = False
    gamma_L: float = 4.0 / 3.0
    gamma_G: float = 1.0
    fv_frozen: bool = False
    fv_src_c: float = 0.0
    fv_src_pow: float = 0.5
    eps_fig9: float = 0.38
    T: float = M.T_REF
    frozen_rho: bool = False
    tele_offset: float = 0.0
    brentq_shift: float = 0.0
    radau_H: float = 1.0
    id_ergun_scale: float = 0.0
    mu_probe: float = 1.01e-3
    probe_jG: float = 1e-4


C0 = Config()


def fluids(tab):
    """Gases and liquids from the W91c Table 2 strings (CHOSEN molar masses)."""
    v = {q: float(s) for q, s in zip(tab["quantity"], tab["printed"])}
    gases = {"N2": M.Gas("N2", 0.0280134, v["n2_viscosity_1bar_x1e3"] * 1e-3, v["n2_viscosity_100bar_x1e3"] * 1e-3),
             "He": M.Gas("He", 0.0040026, v["he_viscosity_1bar_x1e3"] * 1e-3, v["he_viscosity_100bar_x1e3"] * 1e-3)}
    liquids = {"water": M.Liquid("water", v["water_density"], v["water_viscosity_x1e3"] * 1e-3),
               "eg40": M.Liquid("eg40", v["eg40_density"], v["eg40_viscosity_x1e3"] * 1e-3),
               "ethanol": M.Liquid("ethanol", v["ethanol_density"], v["ethanol_viscosity_x1e3"] * 1e-3)}
    return gases, liquids, v


def closure(cfg, base=M.Closure(), p_rho=None):
    """The closure options of a configuration (``rho_fgl`` set when the 1 bar defect is on)."""
    cl = replace(base, fgl=base.fgl and cfg.fgl)
    if cfg.rho_fgl_1bar:
        cl = replace(cl, rho_fgl=float(p_rho))
    return cl


def cond(cfg, jG, jL, p, gas, liq, bed, rhoG=None):
    """Points of one condition under a configuration (temperature, gas viscosity defects)."""
    c = M.Cond.make(jG, jL, p, gas, liq, bed, cfg.T, rhoG=rhoG)
    if cfg.mug_liquid:
        c = replace(c, muG=c.muL.copy())
    return c


def wammes_bed(cfg):
    return M.Bed(cfg.eps_wammes, 3e-3)


def _curve_name(name):
    """Fig. 4/5 curve label -> (gas, j_G)."""
    g, j = name.split("_jG")
    return g, float(j)


# ---- R1: Fig. 4 -------------------------------------------------------------------------------------------
def fig4(data, tab, cfg):
    """Fig. 4: the total pressure gradient at every curve point, the readings, the markers (C1, C2, C14)."""
    gases, liq, v = fluids(tab)
    bed = wammes_bed(cfg)
    cur, pts = data["fig4-curves"], data["fig4-points"]
    out, arr = {}, {}

    def model_at(df, col, rho_mode="ideal"):
        cs, ys, labels = None, [], []
        for name, grp in df.groupby(col, sort=False):
            gname, jG = _curve_name(name)
            gas = gases[gname]
            if rho_mode == "ideal":
                rhoG, T = None, cfg.T
            elif rho_mode == "w91c":
                rhoG, T = v[f"{gname.lower()}_density_per_bar"] * P6 / 1e5, cfg.T
            else:
                rhoG, T = None, 298.15
            c = cond(replace(cfg, T=T), jG, grp["jL_m_s"].to_numpy(), P6, gas, liq["water"], bed, rhoG=rhoG)
            cs = c if cs is None else cs.concat(c)
            ys.append(grp["value"].to_numpy())
            labels += [name] * len(grp)
        return cs, np.concatenate(ys), np.array(labels)

    c, y, lab = model_at(cur, "curve")
    cl = closure(cfg, p_rho=M.gas_density(1e5, gases["N2"], cfg.T))
    sw = M.solve_sweep(c, cl, brentq_shift=cfg.brentq_shift)
    if np.any(sw["n_roots"] != 1):
        raise ValueError("a Fig. 4 point has more than one closure root")
    a = sw["alpha"]
    tot = M.gradient_star(a, c, cl)
    f = M.forces(a, c, cl)
    hyd = (a * c.rhoG + (1 - a) * c.rhoL) / c.rhoL
    fric = tot + (0.0 if cfg.fric_hydro_drop else hyd)
    out["mixture_identity"] = float(np.max(np.abs(fric - (f["f_i"] + f["f_LS"]) / (c.rhoL * M.G)) / fric)) \
        if not cfg.fric_hydro_drop else float(np.max(np.abs(tot - (f["f_i"] + f["f_LS"]) / (c.rhoL * M.G)) / tot))
    rel = tot / y - 1
    out["c1_rms"] = float(np.sqrt(np.mean(rel ** 2)))
    for name in dict.fromkeys(lab):
        out[f"c1_mean_{name}"] = float(np.mean(rel[lab == name]))
    out["c1_absmean_max"] = max(abs(out[f"c1_mean_{n}"]) for n in dict.fromkeys(lab))
    out["c2_rms"] = float(np.sqrt(np.mean((fric / y - 1) ** 2)))
    out["fig4_sweep_gap"] = sw["gap"]
    out["fig4_n"] = int(c.n)
    out["_nit"] = sw["nit"]
    for mode in ("w91c", "T298"):
        cm, ym, lm = model_at(cur, "curve", mode)
        am = M.solve_sweep(cm, cl, second_route=False)["alpha"]
        rm = M.gradient_star(am, cm, cl) / ym - 1
        out[f"rd_{mode}_rms"] = float(np.sqrt(np.mean(rm ** 2)))
        for name in dict.fromkeys(lm):
            out[f"rd_{mode}_mean_{name}"] = float(np.mean(rm[lm == name]))
    # markers (DIGITISED; data of Wammes et al. 1991b as drawn by A99): a scale for "less than 40 and 15%"
    cp, yp, lp = model_at(pts, "series")
    ap = M.solve_sweep(cp, cl, second_route=False)["alpha"]
    rp = M.gradient_star(ap, cp, cl) / yp - 1
    out["c14_n"] = int(rp.size)
    out["c14_mean_abs"] = float(np.mean(np.abs(rp)))
    out["c14_bias"] = float(np.mean(rp))
    out["c14_se"] = float(np.std(rp, ddof=1) / np.sqrt(rp.size))
    out["c14_max_abs"] = float(np.max(np.abs(rp)))
    arr.update(_jL=c.jL, _y=y, _tot=tot, _fric=fric, _lab=lab, _rp=rp, _pj=cp.jL, _py=yp, _plab=lp)
    out.update(arr)
    out["_c14_rel"] = rp
    return out


# ---- R2: Fig. 5 -------------------------------------------------------------------------------------------
def fig5(data, tab, cfg):
    """Fig. 5: the static saturation each curve point implies, pooled (C3, C4), and the markers."""
    gases, liq, v = fluids(tab)
    bed = wammes_bed(cfg)
    cl = closure(cfg, p_rho=M.gas_density(1e5, gases["N2"], cfg.T))
    out = {}
    bs, labs, cs, ys = [], [], None, []
    for name, grp in data["fig5-curves"].groupby("curve", sort=False):
        gname, jG = _curve_name(name)
        c = cond(cfg, jG, grp["jL_m_s"].to_numpy(), P6, gases[gname], liq["water"], bed)
        cs = c if cs is None else cs.concat(c)
        ys.append(grp["value"].to_numpy())
        labs += [name] * len(grp)
    y, lab = np.concatenate(ys), np.array(labs)
    sw = M.solve_sweep(cs, cl, brentq_shift=cfg.brentq_shift)
    bstat = (1 - sw["alpha"]) - y
    means = {}
    for name in dict.fromkeys(lab):
        b = bstat[lab == name]
        means[name] = float(np.mean(b))
        out[f"c3_mean_{name}"] = means[name]
        out[f"c3_sd_{name}"] = float(np.std(b, ddof=1))
    out["c3_sd_max"] = max(out[f"c3_sd_{n}"] for n in means)
    out["c3_spread"] = max(means.values()) - min(means.values())
    out["beta_stat"] = float(np.mean(bstat))
    out["beta_r_w91c"] = v["eps_beta_r"] / cfg.eps_wammes
    out["c4_margin"] = out["beta_r_w91c"] - 0.03 - out["beta_stat"]
    out["fig5_sweep_gap"] = sw["gap"]
    out["fig5_n"] = int(cs.n)
    # markers with the pooled beta_stat (DIGITISED, reported, not judged)
    cp, yp = None, []
    for name, grp in data["fig5-points"].groupby("series", sort=False):
        gname, jG = _curve_name(name)
        c = cond(cfg, jG, grp["jL_m_s"].to_numpy(), P6, gases[gname], liq["water"], bed)
        cp = c if cp is None else cp.concat(c)
        yp.append(grp["value"].to_numpy())
    yp = np.concatenate(yp)
    ap = M.solve_sweep(cp, cl, second_route=False)["alpha"]
    rp = (1 - ap - out["beta_stat"]) / yp - 1
    out["fig5m_mean_abs"] = float(np.mean(np.abs(rp)))
    out["fig5m_max_abs"] = float(np.max(np.abs(rp)))
    out.update(_jL=cs.jL, _y=y, _bt=1 - sw["alpha"], _lab=lab, _pj=cp.jL, _py=yp)
    return out


# ---- R3: Fig. 9 -------------------------------------------------------------------------------------------
def fig9(data, tab, cfg):
    """Fig. 9: beta_tot for ethanol-N2 at four pressures, window G_G >= 0.10 (C9)."""
    gases, liq, v = fluids(tab)
    bed = M.Bed(cfg.eps_fig9, 2e-3)            # printed on Fig. 9 (p. 795): 0.38, 2 mm
    eth = liq["ethanol"]
    jL = 13.2 / eth.rho                        # G_L = 13.2 kg/m2 s printed
    cl = closure(cfg, p_rho=M.gas_density(1e5, gases["N2"], cfg.T))
    out, cs, ys, labs = {}, None, [], []
    for name, grp in data["fig9-curves"].groupby("curve", sort=False):
        p = float(name[1:-3]) * 1e6
        GG = grp["GG_kg_m2_s"].to_numpy()
        rho = M.gas_density(p, gases["N2"], cfg.T)
        c = cond(cfg, GG / rho, jL, p, gases["N2"], eth, bed)
        cs = c if cs is None else cs.concat(c)
        ys.append(grp["value"].to_numpy())
        labs += [name] * len(grp)
    y, lab = np.concatenate(ys), np.array(labs)
    GG = cs.jG * cs.rhoG
    sw = M.solve_sweep(cs, cl, brentq_shift=cfg.brentq_shift)
    dev = (1 - sw["alpha"]) - y
    win = GG >= GG_MIN
    for name in dict.fromkeys(lab):
        m = (lab == name) & win
        out[f"c9_maxdev_{name}"] = float(np.max(np.abs(dev[m])))
    out["c9_maxdev"] = max(out[f"c9_maxdev_{n}"] for n in dict.fromkeys(lab))
    out["c9_rms"] = float(np.sqrt(np.mean(dev[win] ** 2)))
    low = (lab == "P2.1MPa") & ~win
    out["c9_low21_maxdev"] = float(np.max(np.abs(dev[low])))
    out["c9_low21_n"] = int(low.sum())
    out["c9_low21_ymin"], out["c9_low21_ymax"] = float(y[low].min()), float(y[low].max())
    out["fig9_sweep_gap"] = sw["gap"]
    # j_G = 0 under reading a at the Fig. 9 liquid load: (1 - alpha)^4 = (A mu j + B rho j^2) / (rho g)
    A, B = M.ergun_coefficients(bed)
    out["c9_jG0_beta4"] = (A * eth.mu * jL + B * eth.rho * jL ** 2) / (eth.rho * M.G)
    out.update(_GG=GG, _y=y, _bt=1 - sw["alpha"], _lab=lab)
    return out


# ---- R4: Fig. 3 -------------------------------------------------------------------------------------------
FIG3 = {"eg40_0.3MPa": ("eg40", [P03]), "ethanol_0.1MPa": ("ethanol", [P01]), "water_pair": ("water", [P6, P03]),
        "water_6MPa_split": ("water", [P6]), "water_0.3MPa_split": ("water", [P03])}


def fig3(data, tab, cfg, beta_stat):
    """Fig. 3 (j_G = 0): readings a-d, implied beta_stat at low Re, the high-Re split, the folds (C5-C8)."""
    gases, liq, v = fluids(tab)
    if cfg.eg_mu_water:
        liq["eg40"] = replace(liq["eg40"], mu=liq["water"].mu)
    bed = wammes_bed(cfg)
    N2 = gases["N2"]
    rd = {"a": replace(M.READINGS["a"], fgl=cfg.reading_a_fgl), "b": M.READINGS["b"],
          "c": closure(cfg, M.READINGS["c"], p_rho=M.gas_density(1e5, N2, cfg.T)),
          "d": closure(cfg, replace(M.READINGS["d"], jr_square=cfg.d_square), p_rho=M.gas_density(1e5, N2, cfg.T))}
    cur = data["fig3-curves"]
    out, arr = {}, {}

    def bt(name, r, gas=N2, mask=None, only=None, liqs=None):
        """beta_tot of reading r at every point of a curve (nan where there is no trickle root).

        ``only``: score against the model at this pressure alone (a curve that holds two pressures).
        """
        grp = cur[cur["curve"] == name]
        Re = grp["Re_L"].to_numpy()
        y = grp["beta_dyn"].to_numpy()
        if mask is not None:
            Re, y = Re[mask(Re)], y[mask(Re)]
        lq, ps = FIG3[name]
        ps = ps if only is None else [only]
        l_ = (liqs or liq)[lq]
        res = []
        for p in ps:
            c = cond(cfg, 0.0, Re * l_.mu / (l_.rho * bed.d_p), p, gas, l_, bed)
            if r == "a":
                c = replace(c, rhoG=0.0 * c.rhoG)
            res.append(1 - M.solve_sweep(c, rd[r], second_route=False)["alpha"])
        return Re, y, np.mean(res, axis=0)

    for name, hi in RE_LOW.items():
        for r in ("a", "b", "c"):
            Re, y, b = bt(name, r, mask=lambda R, hi=hi: (R >= RE_MIN) & (R <= hi))
            out[f"c6_bstat_{r}_{name}"] = float(np.mean(b - y))
            if r == "c":
                out[f"c6_dev_{name}"] = abs(out[f"c6_bstat_c_{name}"] - beta_stat)
                arr[f"_{name}"] = (Re, y, b)
    # the undivided water track against each single model; C6 is judged on the worst of all
    for p, tag in ((P03, "03"), (P6, "6")):
        Re, y, b = bt("water_pair", "c", only=p,
                      mask=lambda R: (R >= RE_MIN) & (R <= RE_LOW["water_pair"]))
        out[f"c6_bstat_c_water_pair_{tag}"] = float(np.mean(b - y))
        out[f"c6_dev_water_pair_{tag}"] = abs(out[f"c6_bstat_c_water_pair_{tag}"] - beta_stat)
    out["c6_dev_max"] = max(out[f"c6_dev_{n}"] for n in (*RE_LOW, "water_pair_03", "water_pair_6"))
    for name, tag in (("water_6MPa_split", "6"), ("water_0.3MPa_split", "03")):
        for r in ("a", "b", "c", "d"):
            Re, y, b = bt(name, r)
            ok = np.isfinite(b)
            out[f"c5_nosol_{r}_{tag}"] = int((~ok).sum())
            out[f"c5_n_{tag}"] = int(b.size)
            if ok.any():
                out[f"c5_rms_{r}_{tag}"] = float(np.sqrt(np.mean((y[ok] - (b[ok] - beta_stat)) ** 2)))
            arr[f"_split_{r}_{tag}"] = (Re, y, b)
        out[f"c5_last_Re_{tag}"] = float(Re.max())
    probe = dict(liq, water=replace(liq["water"], mu=cfg.mu_probe))      # same beta_stat, only the water viscosity moves
    for name, tag in (("water_6MPa_split", "6"), ("water_0.3MPa_split", "03")):
        Re, y, b = bt(name, "c", liqs=probe)
        ok = np.isfinite(b)
        out[f"c5_rms_c_{tag}_mu101"] = float(np.sqrt(np.mean((y[ok] - (b[ok] - beta_stat)) ** 2)))
        out[f"c5_nosol_c_{tag}_mu101"] = int((~ok).sum())
    Re, y, b = bt("water_0.3MPa_split", "c", gas=gases["He"])
    ok = np.isfinite(b)
    out["c5_rms_c_03He"] = float(np.sqrt(np.mean((y[ok] - (b[ok] - beta_stat)) ** 2)))
    out["c5_nosol_c_03He"] = int((~ok).sum())
    Re, y, b = bt("water_6MPa_split", "c", gas=gases["He"])
    ok = np.isfinite(b)
    out["c5_rms_c_6He"] = float(np.sqrt(np.mean((y[ok] - (b[ok] - beta_stat)) ** 2)))
    out["c5_nosol_c_6He"] = int((~ok).sum())

    # folds of the trickle branch (reading c, N2; reading d at 6 MPa)
    def fold_of(lq, p, r):
        l_ = liq[lq]
        mk = lambda Re: cond(cfg, 0.0, Re * l_.mu / (l_.rho * bed.d_p), p, N2, l_, bed)   # noqa: E731
        fo = M.fold(mk, rd[r])
        for fac, want in ((0.99, True), (1.01, False)):
            has = M.solve_sweep(mk(fac * fo["Re"]), rd[r], second_route=False)["n_roots"][0] > 0
            if has != want:
                raise ValueError(f"fold bracket check failed at {fac} Re_f ({lq}, {p:g}, {r})")
        return fo
    for key, (lq, p, r) in {"water_03": ("water", P03, "c"), "water_6": ("water", P6, "c"),
                            "eg40_03": ("eg40", P03, "c"), "ethanol_01": ("ethanol", P01, "c"),
                            "d_water_6": ("water", P6, "d")}.items():
        try:
            fo = fold_of(lq, p, r)
        except ValueError:                    # no fold (a defect row): this fold records nan, the rest stands
            fo = {"Re": np.nan, "beta_tot": np.nan}
        out[f"c8_Re_{key}"] = fo["Re"]
        out[f"c8_bt_{key}"] = fo["beta_tot"]
    out["c7_margin"] = out["c5_last_Re_6"] - SPLIT_RE_MARGIN - out["c8_Re_d_water_6"]
    out["c8_end_gap_6"] = out["c8_Re_water_6"] - out["c5_last_Re_6"]
    out["c8_end_gap_03"] = out["c8_Re_water_03"] - out["c5_last_Re_03"]
    out.update(arr)
    return out


# ---- R5: what f_GL carries; inertia -----------------------------------------------------------------------
FIG4_CURVES = (("N2", 0.11), ("He", 0.09), ("He", 0.36))


def fgl_share(tab, cfg, n=131):
    """Relative drop of the 6 MPa gradient with f_GL removed, over j_L 0.0005-0.013 per Fig. 4 curve (C10)."""
    gases, liq, v = fluids(tab)
    bed = wammes_bed(cfg)
    jL = np.linspace(0.0005, 0.013, n)
    cl = closure(cfg, p_rho=M.gas_density(1e5, gases["N2"], cfg.T))
    off = replace(cl, fgl=False)
    out = {}
    for g, jG in FIG4_CURVES:
        c = cond(cfg, jG, jL, P6, gases[g], liq["water"], bed)
        on_ = M.gradient_star(M.solve_sweep(c, cl, second_route=False)["alpha"], c, cl)
        of_ = M.gradient_star(M.solve_sweep(c, off, second_route=False)["alpha"], c, off)
        drop = 1 - of_ / on_
        k = int(np.argmin(drop))
        out[f"c10_min_{g}_{jG:g}"] = float(drop[k])
        out[f"c10_max_{g}_{jG:g}"] = float(drop.max())
        out[f"_c10_argmin_end_{g}_{jG:g}"] = k in (0, n - 1)
        out[f"_c10_{g}_{jG:g}"] = (jL, drop)
    out["c10_min"] = min(out[f"c10_min_{g}_{j:g}"] for g, j in FIG4_CURVES)
    out["c10_max"] = max(out[f"c10_max_{g}_{j:g}"] for g, j in FIG4_CURVES)
    return out


def inertia(tab, cfg):
    """Relaxation length of the dropped inertia terms at j_L 0.0005, 0.005, 0.013 on the Fig. 4 curves (C11)."""
    gases, liq, v = fluids(tab)
    bed = wammes_bed(cfg)
    cl = closure(cfg, p_rho=M.gas_density(1e5, gases["N2"], cfg.T))
    L = []
    for g, jG in FIG4_CURVES:
        c = cond(cfg, jG, np.array([0.0005, 0.005, 0.013]), P6, gases[g], liq["water"], bed)
        a = M.solve_sweep(c, cl, second_route=False)["alpha"]
        L.append(M.relaxation_length(a, c, cl, gamma_L=cfg.gamma_L, gamma_G=cfg.gamma_G, p=P6)[0])
    L = np.concatenate(L)
    return {"c11_Lmin": float(L.min()), "c11_Lmax": float(L.max()), "c11_ratio": float(L.max() / bed.d_p)}


# ---- Reuse: a small gas flow and the fold ---------------------------------------------------------------------
def small_gas(tab, cfg):
    """Roots of the stagnant-gas closure with a small gas flow (water and N2, 0.3 and 6 MPa).

    Returns the number of roots at ``Re_L`` 40 and 45 (below the fold of ``j_G`` = 0 at both pressures) and the
    saturation ``1 - alpha`` that ``solve_sweep`` returns at ``Re_L`` 55 (past it), with ``j_G = cfg.probe_jG``.
    """
    gases, liq, v = fluids(tab)
    bed, W = wammes_bed(cfg), liq["water"]
    cl = closure(cfg, p_rho=M.gas_density(1e5, gases["N2"], cfg.T))
    out = {}
    for tag, p in (("6", P6), ("03", P03)):
        Re = np.array([40.0, 45.0, 55.0])
        c = cond(cfg, cfg.probe_jG, Re * W.mu / (W.rho * bed.d_p), p, gases["N2"], W, bed)
        sw = M.solve_sweep(c, cl, second_route=False)
        out[f"sg_roots_{tag}"] = sw["n_roots"][:2].astype(int)
        out[f"sg_flood_{tag}"] = float(1 - sw["alpha"][2])
    return {"c15_roots_min": int(min(out["sg_roots_6"].min(), out["sg_roots_03"].min())),
            "c15_flood_min": min(out["sg_flood_6"], out["sg_flood_03"]),
            "_detail": out}


# ---- R6: axial profile ------------------------------------------------------------------------------------
AX = {"T0": (0.11, 0.005, P6), "LP": (0.11, 0.012, P03)}


def axial(tab, cfg, reading=True):
    """The axial DAE by pymrm (cell ladder) and by solve_ivp (C12, C13); the inlet-point reading of Fig. 4."""
    gases, liq, v = fluids(tab)
    bed = wammes_bed(cfg)
    if cfg.mug_liquid:
        gases = {k: replace(g, mu_1bar=liq["water"].mu, mu_100bar=liq["water"].mu) for k, g in gases.items()}
    out, arr = {}, {}
    nit = []
    for tag, (jG, jL, p) in AX.items():
        ax = M.AxialBed(jG, jL, p, gases["N2"], liq["water"], bed, H=H_BED, T=cfg.T, frozen_rho=cfg.frozen_rho,
                        closure=closure(cfg, p_rho=M.gas_density(1e5, gases["N2"], cfg.T)))
        q = {}
        for n in LADDER:
            r = ax.fv_solve(n, fv_frozen=cfg.fv_frozen, src_factor_c=cfg.fv_src_c, src_power=cfg.fv_src_pow)
            q[n] = r
            nit.append(r["nit"])
        iv = ax.ivp_solve("DOP853")
        ra = ax.ivp_solve("Radau", H_scale=cfg.radau_H)
        inlet = ax.inlet_gradient()
        out[f"ax_inlet_{tag}"] = inlet
        out[f"ax_Pout_{tag}"] = iv["P_out"]
        out[f"ax_bedmean_{tag}"] = iv["bedmean"]
        out[f"c13_{tag}"] = iv["bedmean"] / inlet - 1
        out[f"c12_radau_{tag}"] = max(abs(ra["P_out"] - iv["P_out"]) / iv["P_out"],
                                      abs(ra["bedmean"] - iv["bedmean"]) / iv["bedmean"])
        for qty in ("P_out", "bedmean"):
            oo = observed_orders(lambda n, qty=qty: q[n][qty], (50, 100, 200, 400))   # two triples
            out[f"c12_o_{qty}_{tag}"] = np.asarray(oo["orders"], float)
            rich = 2 * q[400][qty] - q[200][qty]
            out[f"c12_gap_{qty}_{tag}"] = abs(rich - iv[qty]) / abs(iv[qty])
            for (n1, n2), lab in (((100, 200), "c12_gap100"), ((400, 800), "c12_gap800")):   # the other pairs
                out[f"{lab}_{qty}_{tag}"] = abs(2 * q[n2][qty] - q[n1][qty] - iv[qty]) / abs(iv[qty])
            g3 = np.array([out[f"c12_gap100_{qty}_{tag}"], out[f"c12_gap_{qty}_{tag}"], out[f"c12_gap800_{qty}_{tag}"]])
            with np.errstate(divide="ignore", invalid="ignore"):   # a row that removes the gap gives nan here
                out[f"_c12_ratio_{qty}_{tag}"] = g3[:-1] / g3[1:]
            out[f"ax_fv800_{qty}_{tag}"] = q[800][qty]
            out[f"_d800_{qty}_{tag}"] = abs(q[400][qty] - q[800][qty]) / abs(q[800][qty])
        tele = abs(q[800]["tele"] - cfg.tele_offset) if cfg.tele_offset else q[800]["tele"]
        out[f"c12_tele_{tag}"] = tele
        out[f"c12_roundoff_ratio_{tag}"] = out[f"_d800_P_out_{tag}"] / max(tele, np.finfo(float).eps)
        arr[f"_prof_{tag}"] = (q[200]["ops"]["x_c"], q[200]["alpha"])
    o = np.concatenate([np.ravel(out[k]) for k in list(out) if k.startswith("c12_o_")])
    out["c12_omin"], out["c12_omax"] = float(o.min()), float(o.max())
    r = np.concatenate([out[k] for k in out if k.startswith("_c12_ratio_")])
    out["c12_gapratio_min"], out["c12_gapratio_max"] = float(r.min()), float(r.max())   # per doubling of n
    for k in [k for k in out if k.startswith("c12_o_")]:
        out[f"_{k}"] = out.pop(k)
    out["_nit"] = nit
    out.update(arr)
    return out


def inlet_reading(data, tab, cfg, every=10):
    """Fig. 4 at every tenth curve point read at the inlet and as the bed-mean over H (Richardson 200/400)."""
    gases, liq, v = fluids(tab)
    bed = wammes_bed(cfg)
    if cfg.mug_liquid:
        gases = {k: replace(g, mu_1bar=liq["water"].mu, mu_100bar=liq["water"].mu) for k, g in gases.items()}
    rel_in, rel_bm = [], []
    for name, grp in data["fig4-curves"].groupby("curve", sort=False):
        g, jG = _curve_name(name)
        for jL, y in zip(grp["jL_m_s"].to_numpy()[::every], grp["value"].to_numpy()[::every]):
            ax = M.AxialBed(jG, jL, P6, gases[g], liq["water"], bed, H=H_BED, T=cfg.T,
                            closure=closure(cfg, p_rho=M.gas_density(1e5, gases["N2"], cfg.T)))
            bm = 2 * ax.fv_solve(400)["bedmean"] - ax.fv_solve(200)["bedmean"]
            rel_in.append(ax.inlet_gradient() / y - 1)
            rel_bm.append(bm / y - 1)
    return {"rd_inlet_rms": float(np.sqrt(np.mean(np.square(rel_in)))),
            "rd_bedmean_rms": float(np.sqrt(np.mean(np.square(rel_bm)))), "rd_inlet_n": len(rel_in)}


# ---- the check-table rows ---------------------------------------------------------------------------------
def check_rows(tab, res):
    """Every row of ``data/check_values.csv`` from the page's functions."""
    gases, liq, v = fluids(tab)
    N2, He, W = gases["N2"], gases["He"], liq["water"]
    bed = M.Bed(0.39, 3e-3)
    cv = {"A_rhoG_N2_6MPa_ideal_293K": float(M.gas_density(P6, N2)),
          "A_rhoG_N2_6MPa_W91c_table2": v["n2_density_per_bar"] * 60,
          "A_rhoG_He_6MPa_ideal_over_table2": float(M.gas_density(P6, He)) / (v["he_density_per_bar"] * 60),
          "A_muG_N2_6MPa_linear": float(M.gas_viscosity(P6, N2))}
    cv["A_ergun_A_Eq10"], cv["A_ergun_B_Eq10"] = M.ergun_coefficients(bed)
    c = M.Cond.make(0.11, 0.005, P6, N2, W, bed)
    a = M.solve_sweep(c)["alpha"]
    f = M.forces(a, c)
    tot = M.gradient_star(a, c)[0]
    cv.update({"B_T0_alpha": a[0], "B_T0_beta_tot": 1 - a[0], "B_T0_dpstar_total": tot,
               "B_T0_dpstar_frictional": float((f["f_i"] + f["f_LS"])[0] / (W.rho * M.G)),
               "B_T0_fGL_Pa_m": float(f["f_GL"][0]), "B_T0_fi_Pa_m": float(f["f_i"][0]),
               "B_T0_fLS_Pa_m": float(f["f_LS"][0]), "B_T0_jr": float(f["j_r"][0])})
    for Re in (1, 10, 40):
        cr = M.Cond.make(0.0, Re * W.mu / (W.rho * bed.d_p), P6, N2, W, bed)
        cr = replace(cr, rhoG=0.0 * cr.rhoG)
        cv[f"C_jG0_readingA_water_Re{Re}_beta_dyn_plus_stat"] = 1 - M.solve_sweep(cr, M.READINGS["a"])["alpha"][0]
    cv["C_Ga_water"] = W.rho ** 2 * M.G * bed.d_p ** 3 / W.mu ** 2
    A, B = M.ergun_coefficients(bed)
    cv["C_K1"], cv["C_K2"] = A * bed.d_p ** 2, B * bed.d_p

    def bt0(Re, p, gas):
        cr = M.Cond.make(0.0, Re * W.mu / (W.rho * bed.d_p), p, gas, W, bed)
        return 1 - M.solve_sweep(cr)["alpha"][0]
    cv["D_readingC_water_N2_6MPa_Re44_beta_tot"] = bt0(44, P6, N2)
    cv["D_readingC_water_N2_0.3MPa_Re44_beta_tot"] = bt0(44, P03, N2)
    cv["D_readingC_water_He_0.3MPa_Re44_beta_tot"] = bt0(44, P03, He)
    cv["D_readingC_split_6MPaN2_minus_0.3MPaHe_Re44"] = bt0(44, P6, N2) - bt0(44, P03, He)
    cv["D_readingC_split_6MPaN2_minus_0.3MPaN2_Re10"] = bt0(10, P6, N2) - bt0(10, P03, N2)
    r3 = res["fig3"]
    for key, nm in (("water_03", "readingC_water_N2_0.3MPa"), ("water_6", "readingC_water_N2_6MPa"),
                    ("d_water_6", "readingD_water_N2_6MPa"), ("eg40_03", "readingC_eg40_N2_0.3MPa"),
                    ("ethanol_01", "readingC_ethanol_N2_0.1MPa")):
        cv[f"D_fold_{nm}_Re"] = r3[f"c8_Re_{key}"]
        cv[f"D_fold_{nm}_beta_tot"] = r3[f"c8_bt_{key}"]
    off = M.Closure(fgl=False)
    a0 = M.solve_sweep(c, off)["alpha"]
    g0 = M.gradient_star(a0, c, off)[0]
    cv.update({"E_T0_noFGL_beta_tot": 1 - a0[0], "E_T0_noFGL_dpstar_total": g0,
               "E_T0_noFGL_dpstar_rel_change": g0 / tot - 1})
    L, lam = M.relaxation_length(a, c, gamma_L=1.0, p=P6)  # the check row is stored at gamma_L = gamma_G = 1
    cv["F_T0_relaxation_eigenvalue_1_per_m"], cv["F_T0_relaxation_length_m"] = float(lam[0]), float(L[0])
    ax = res["axial"]
    for tag, nm in (("T0", "N2_6MPa_jG0.11_jL0.005"), ("LP", "N2_0.3MPa_jG0.11_jL0.012")):
        cv[f"G_{nm}_pout_over_pin"] = ax[f"ax_Pout_{tag}"]
        cv[f"G_{nm}_dpstar_inlet"] = ax[f"ax_inlet_{tag}"]
        cv[f"G_{nm}_dpstar_bedmean"] = ax[f"ax_bedmean_{tag}"]
        cv[f"G_{nm}_bedmean_over_inlet_minus_1"] = ax[f"c13_{tag}"]
    eth, b9 = liq["ethanol"], M.Bed(0.38, 2e-3)
    for p, GG, nm in ((1.1e6, 0.5, "H_fig9_N2_1.1MPa_GG0.5_beta_tot"), (5.1e6, 1.0, "H_fig9_N2_5.1MPa_GG1_beta_tot")):
        c9 = M.Cond.make(GG / M.gas_density(p, N2), 13.2 / eth.rho, p, N2, eth, b9)
        cv[nm] = 1 - M.solve_sweep(c9)["alpha"][0]
    cv["H_fig9_jG0_closed_form_one_minus_alpha_pow4"] = res["fig9"]["c9_jG0_beta4"]
    return cv


# ---- identities (no break row can move them) --------------------------------------------------------------
def identities(tab, cfg=C0):
    """Reading a against its closed form; Eq. 12c at alpha -> 1 against Eq. 10.

    Reading a (no gas force, gas weight dropped) at j_G = 0 reduces the liquid balance to
    ``(1 - alpha)^4 = K1 Re/Ga + K2 Re^2/Ga``; the general residual with ``rho_G = 0`` and ``f_GL`` off must
    return the same root. At ``alpha = 1 - delta`` the gas-liquid coefficients of Eq. 12c tend to Eq. 10's
    ``A`` and ``B`` with a relative gap of order ``delta``.
    """
    gases, liq, v = fluids(tab)
    bed = M.Bed(0.39, 3e-3)
    W = liq["water"]
    A, B = (x * (1 + cfg.id_ergun_scale) for x in M.ergun_coefficients(bed))
    Re = np.array([0.13, 1.0, 10.0, 40.0, 80.0])
    jL = Re * W.mu / (W.rho * bed.d_p)
    closed = ((A * W.mu * jL + B * W.rho * jL ** 2) / (W.rho * M.G)) ** 0.25
    c = M.Cond.make(0.0, jL, P6, gases["N2"], W, bed)
    c = replace(c, rhoG=0.0 * c.rhoG)
    gen = 1 - M.solve_sweep(c, M.READINGS["a"])["alpha"]
    gap_a = float(np.max(np.abs(gen - closed)))
    gaps = []
    for d in (1e-8, 1e-9):
        a = 1 - d
        ae = a * bed.eps
        AGL = 180 * (1 - ae) ** 2 / (a ** 3 * bed.eps ** 3 * bed.d_p ** 2) * ((1 - bed.eps) / (1 - ae)) ** (2 / 3)
        BGL = 1.8 * (1 - ae) / (a ** 3 * bed.eps ** 3 * bed.d_p) * ((1 - bed.eps) / (1 - ae)) ** (1 / 3)
        gaps.append(max(abs(AGL / A - 1), abs(BGL / B - 1)) / d)
    return {"id_reading_a_closed_form": gap_a, "id_eq10_limit_rate": float(max(gaps))}

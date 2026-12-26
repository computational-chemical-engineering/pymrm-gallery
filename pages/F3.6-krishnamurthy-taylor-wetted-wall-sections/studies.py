"""Studies R1-R5 of page F3.6 as functions of the printed constants and of the defect switches.

Every break-table row of the page calls the same function as the claim it targets, with the
defect as an argument. Nothing here plots or loads files: the notebook reads the CSVs and passes
the parsed values in.
"""
import itertools

import numpy as np

import model as M

RULES = ("A", "B", "L")
NS_SEC = (6, 12, 24, 48, 96)          # sections on the 0.6 m segment: h = 0.1 m / 2^k
NS_FV = (8, 16, 32, 64, 128)          # film cells; 640 is the round-off companion
OUTPUTS = ("D11", "D12m", "D21m", "D22", "Dhat1", "Dhat2", "Re", "Sc1", "Sc2", "Sh1", "Sh2",
           "khat1", "khat2", "k11", "k12", "k21", "k22", "N1", "N2", "N3")


def half_unit(s, scale):
    """Half a unit of the last printed digit of string ``s``, times ``scale``."""
    dec = len(s.split(".")[1]) if "." in s else 0
    return 0.5 * 10.0 ** (-dec) * scale


def parse_printed(table):
    """Printed numbers from ``printed-numbers.csv`` (read with ``dtype=str``).

    Returns
    -------
    p : dict
        The 14 inputs of Example 8.8.1 and the Gilliland-Sherwood constants, SI floats.
    half : dict
        Half units of the 14 inputs.
    out : dict
        ``{output: (printed value, half unit)}`` for the 20 printed outputs.
    misc : dict
        The other printed numbers (``d_kt``, ``top_avg_bte``, ``all_avg_bte``, ...), floats.
    """
    p, half, out, misc = {}, {}, {}, {}
    for r in table.itertuples():
        val, sc = float(r.value) * float(r.scale), float(r.scale)
        if r.name in M.KEYS_IN:
            p[r.name], half[r.name] = val, half_unit(r.value, sc)
        elif r.name.startswith("out_"):
            out[r.name[4:]] = (val, half_unit(r.value, sc))
        elif r.name.startswith("gs_"):
            p[r.name] = val
        else:
            misc[r.name] = val
    return p, half, out, misc


# ----------------------------------------------------------------- R1: Example 8.8.1
def example_881(p, half, out, d=None, corners=True):
    """Recompute Example 8.8.1 and score the 20 printed outputs.

    Parameters
    ----------
    d : float, optional
        Diameter used in place of the printed 0.0221 m (its half unit kept).
    corners : bool
        Scan the ``2^14`` rounding corners of the inputs; ``False`` scores the nominal values only.

    Returns
    -------
    dict
        ``nom`` (outputs at nominal inputs), ``round_margin`` and ``corner_margin`` per output in
        half units of the printed value (positive: rounds to it / lies inside the corner interval
        widened by that half unit), ``n_round``, ``n_within``, ``n_corners``.
    """
    pn = dict(p, d=p["d"] if d is None else d)
    nom = M.tsp_route(pn)
    keys = list(M.KEYS_IN)
    sg = np.array(list(itertools.product((-1.0, 1.0), repeat=len(keys)))) if corners \
        else np.zeros((1, len(keys)))
    cp = dict(pn, **{k: pn[k] + sg[:, i] * half[k] for i, k in enumerate(keys)})
    cor = M.tsp_route(cp)
    rm, cm = {}, {}
    for k in OUTPUTS:
        pv, hu = out[k]
        rm[k] = (hu - abs(nom[k] - pv)) / hu
        lo, hi = cor[k].min() - hu, cor[k].max() + hu
        cm[k] = min(pv - lo, hi - pv) / hu
    return {"nom": nom, "round_margin": rm, "corner_margin": cm,
            "n_round": sum(v >= 0 for v in rm.values()),
            "n_within": sum(v >= 0 for v in cm.values()), "n_corners": len(sg)}


# ----------------------------------------------------------------- R2, R3: the point
def point_fluxes(p, ks_kw=None, K_ks=None):
    """Fluxes at the printed point by KS (with defect switches), linearized and TSP routes.

    The binary coefficients come from the Gilliland-Sherwood correlation with the tube diameter
    ``d``, which Part II (p. 459) uses for its wetted-wall columns and replaces by another
    correlation for trays. ``K_ks`` replaces them in the KS flux only; the linearized and TSP
    fluxes keep the correlation. For another apparatus call ``M.flux_ks`` and ``M.flux_lin``
    with your own matrix.
    """
    yb, yi = M.y_bulk(p), M.y_interface(p)
    K = M.kappa_matrix(p)
    n_ks, it = M.flux_ks(yb, yi, K if K_ks is None else K_ks, **(ks_kw or {}))
    n_lin = M.flux_lin(yb, yi, K)
    t = M.tsp_route(p)
    n_tsp = np.array([t["N1"], t["N2"], t["N3"]])
    return n_ks, n_lin, n_tsp, it


def relgap_routes(n_ks, n_lin, n_tsp, ref):
    """Largest relative gap over the three pairs of routes, over the reference ``|N|``."""
    pairs = ((n_ks, n_lin), (n_ks, n_tsp), (n_lin, n_tsp))
    return max(float(np.max(np.abs(a - b) / np.abs(ref))) for a, b in pairs)


def coefficient_spread(N, yb, yi):
    """Component coefficients ``N_i/(yb_i - yi_i)`` and their spread ``max/min - 1``."""
    k = N / (yb - yi)
    return k, float(k.max() / k.min() - 1.0)


def dbar(p, mean="arithmetic"):
    """Single diffusivity of the equal-diffusivity model (CHOSEN: arithmetic mean).

    ``mean`` is the name of an average, ``"D23"`` for the smallest pair, or the diffusivity itself
    [m2/s] as a number.
    """
    if not isinstance(mean, str):
        return float(mean)
    d = np.array([p["D12"], p["D13"], p["D23"]])
    return {"arithmetic": d.mean(), "geometric": float(np.exp(np.log(d).mean())),
            "harmonic": 3.0 / np.sum(1.0 / d), "D23": p["D23"]}[mean]


def pair_spread(p, dpair=None):
    """Largest over smallest pair diffusivity, minus 1; ``dpair`` replaces the three of ``p``."""
    d = (p["D12"], p["D13"], p["D23"]) if dpair is None else dpair
    return max(d) / min(d) - 1.0


def k_equal(p, mean="arithmetic"):
    """Binary coefficients with one diffusivity for all pairs."""
    db = dbar(p, mean)
    return M.kappa_matrix(p, (db, db, db))


def fv_ladder(p, ns=NS_FV, face="mean", swap=False):
    """FV film fluxes on each grid; ``swap`` exchanges kappa13 and kappa23 in the FV route only."""
    K = M.kappa_matrix(p)
    K = M.swap_13_23(K) if swap else K
    vals, nits = [], []
    for n in ns:
        N, nit = M.FilmFV(M.y_bulk(p), M.y_interface(p), K, n, face=face).solve()
        vals.append(N)
        nits.append(nit)
    return np.array(vals), nits


def orders_of(vals, ratio=2.0):
    """Observed orders from successive differences, one per consecutive triple (rows: grids)."""
    dd = vals[:-1] - vals[1:]
    return np.log(np.abs(dd[:-1] / dd[1:])) / np.log(ratio)


def fv_study(p, n_ks, face="mean", swap=False):
    """C3: orders of N1, N2 on the three triples and Richardson(32, 64) against KS."""
    vals, nits = fv_ladder(p, face=face, swap=swap)
    o = orders_of(vals[:, :2])
    rich = vals[3] + (vals[3] - vals[2]) / 3.0
    gap = float(np.max(np.abs(rich[:2] - n_ks[:2]) / np.abs(n_ks[:2])))
    return {"vals": vals, "nits": nits, "orders": o, "order_min": float(o.min()),
            "order_max": float(o.max()), "rich_gap": gap}


def fv_companion(p, n_ks, fv_vals, face="mean"):
    """Round-off companion: the 128-cell and 640-cell errors against KS and their ratio."""
    N640, _ = M.FilmFV(M.y_bulk(p), M.y_interface(p), M.kappa_matrix(p), 640, face=face).solve()
    err640 = float(np.max(np.abs(N640 - n_ks)[:2] / np.abs(n_ks[:2])))
    err128 = float(np.max(np.abs(fv_vals[-1] - n_ks)[:2] / np.abs(n_ks[:2])))
    return {"N640": N640, "err640": err640, "err128": err128, "ratio": err128 / err640}


# ----------------------------------------------------------------- R4: the column
def column(p, **kw):
    """:class:`model.Column` of the printed constants."""
    return M.Column(p, **kw)


def section_ladder(p, rule, ns=NS_SEC, area_per_metre=False, perim_factor=1.0, K=None):
    """Tops of the pymrm section systems on each ``n``; returns tops (len(ns), 3) and iterations."""
    col = column(p, perim_factor=perim_factor, K=K)
    tops, nits = [], []
    for n in ns:
        y, nit = col.sections_pymrm(n, rule, area_per_metre=area_per_metre)
        tops.append(y[-1])
        nits.append(nit)
    return np.array(tops), nits


def ladder_metrics(tops, first):
    """Orders of y1 and y3 on the triples from grid index ``first``; change 6 -> 12 (10 -> 20 /m)."""
    o = orders_of(tops[first:][:, [0, 2]])
    return {"orders": o, "order_min": float(o.min()), "order_max": float(o.max()),
            "change10to20": float(np.max(np.abs(tops[0] - tops[1]))),
            "finest_diff": float(np.min(np.max(np.abs(tops[-2] - tops[-1])[[0, 2]])))}


def richardson_a(tops):
    """Second-order Richardson limit of the two finest A ladders."""
    return tops[-1] + (tops[-1] - tops[-2]) / 3.0


def efficiencies(y_in, y_out, alpha):
    """Murphree vapour point efficiencies ``(y_out - y_in)/(y_eq(y_in) - y_in)`` at total reflux."""
    return (y_out - y_in) / (M.y_eq(y_in, alpha) - y_in)


def start_at(p, ystart, z0):
    """Vapour at ``z0`` of the Maxwell-Stefan column through ``ystart`` at ``M.Z0`` (marched down)."""
    y = M.y_bulk(p) if ystart is None else np.asarray(ystart, float)
    if z0 is None or z0 == M.Z0:
        return y
    return column(p, ystart=y).ode(z_end=z0)(z0)


def eqd_gap(p, mean="arithmetic", ystart=None, d=None, zz=None, z0=None):
    """C11: largest |y_eqD - y_KS| over components and heights, and whether it grows to the top.

    With ``z0`` both models start together at that height, from the Maxwell-Stefan column
    through ``ystart`` at ``M.Z0`` marched down to it (:func:`start_at`).
    """
    pp = dict(p, d=p["d"] if d is None else d)
    zb = M.Z0 if z0 is None else z0
    ys = start_at(pp, ystart, z0)
    zz = np.linspace(zb, M.ZT, 601) if zz is None else zz
    ks = column(pp, ystart=ys, z0=zb).ode()(zz)
    eq = column(pp, K=k_equal(pp, mean), ystart=ys, z0=zb).ode()(zz)
    g = np.max(np.abs(eq - ks), axis=0)
    return {"maxabs": float(g.max()), "top": float(g[-1]), "monotone": bool(np.all(np.diff(g) > 0)),
            "y1_top": float(eq[0, -1] - ks[0, -1])}


def ks_vs_lin_top(p, ks_kw=None, K_ks=None):
    """C10: largest relative difference of the KS and linearized continuum tops."""
    K = M.kappa_matrix(p)
    top_ks = column(p, K=K if K_ks is None else K_ks, ks_kw=ks_kw).ode()(M.ZT)
    top_lin = column(p, flux="lin").ode()(M.ZT)
    return float(np.max(np.abs(top_ks - top_lin) / top_lin)), top_ks, top_lin


# ----------------------------------------------------------------- R5: Fig. 3
def fig3_reads(table, swap_components=False):
    """``{(run, component, series, height_cm): (mole fraction, read error)}``.

    ``swap_components`` reads toluene where benzene is meant (an injected extraction defect).
    """
    sw = {"benzene": "toluene", "toluene": "benzene"}
    out = {}
    for r in table.itertuples():
        comp = sw[r.component] if swap_components else r.component
        out[(r.run, comp, r.series, int(r.height_cm))] = (float(r.mole_fraction), float(r.u_read))
    return out


def fig3_increments(reads, series):
    """R1 increments 30 -> 90 cm of benzene and toluene for one series."""
    return np.array([reads[("R1", c, series, 90)][0] - reads[("R1", c, series, 30)][0]
                     for c in ("benzene", "toluene")])


def fig3_gaps(top, y0, reads, series):
    """Model increment minus the digitised increment (benzene, toluene)."""
    return (top[:2] - y0[:2]) - fig3_increments(reads, series)


def run_distances(reads, y10):
    """|printed y10 - run read at 30 cm| for R1, R4, R9."""
    return {run: abs(reads[(run, "benzene", "measured", 30)][0] - y10) for run in ("R1", "R4", "R9")}


def run_start(reads, run):
    """Composition read at 30 cm for a run, closed by ethylbenzene."""
    b, t = reads[(run, "benzene", "measured", 30)][0], reads[(run, "toluene", "measured", 30)][0]
    return np.array([b, t, 1.0 - b - t])


# ----------------------------------------------------------------- the check table
def check_rows(p, half, out, reads):
    """Every row of ``data/check_values.csv``, computed by the page's functions."""
    c = {}
    ex = example_881(p, half, out)
    for k in OUTPUTS:
        c[f"ex_{k}"] = ex["nom"][k]
    ex20 = example_881(p, half, out, d=0.0220)
    c.update(ex_n_printed_outputs=len(OUTPUTS), ex_n_corner_scan_corners=ex["n_corners"],
             ex_n_round_to_printed=ex["n_round"], ex_n_within_corners=ex["n_within"],
             ex_n_within_corners_d0220_break=ex20["n_within"], ex_N1_d0220=ex20["nom"]["N1"])
    yb, yi = M.y_bulk(p), M.y_interface(p)
    K = M.kappa_matrix(p)
    for (i, k) in M.PAIRS:
        c[f"pt_kappa{i + 1}{k + 1}"] = K[i, k]
    n_ks, n_lin, n_tsp, it = point_fluxes(p)
    for i in range(3):
        c[f"pt_N{i + 1}_KS"] = n_ks[i]
    c["pt_KS_fixed_point_iterations"] = it
    c["pt_relgap_KS_lin"] = float(np.max(np.abs(n_ks - n_lin) / np.abs(n_ks)))
    c["pt_relgap_KS_TSP"] = float(np.max(np.abs(n_ks - n_tsp) / np.abs(n_ks)))
    c["pt_relgap_KS_TSP_lin_max"] = relgap_routes(n_ks, n_lin, n_tsp, n_ks)
    for name, kw in (("without_Xi", {"xi_on": False}), ("B_at_interface", {"b_at": "interface"})):
        nb = point_fluxes(p, ks_kw=kw)[0]
        c[f"pt_break_KS_{name}_relgap_lin"] = float(np.max(np.abs(nb - n_lin) / np.abs(n_ks)))
    phi = M.m_matrix(n_ks, K)
    c["pt_Phi_trace"] = float(np.trace(phi))
    keff, spread = coefficient_spread(n_ks, yb, yi)
    for i in range(3):
        c[f"pt_keff{i + 1}_KS"] = keff[i]
    c["pt_keff_spread_KS"] = spread
    n_eq = M.flux_ks(yb, yi, k_equal(p))[0]
    c["pt_N1_eqD"], c["pt_N1_eqD_over_KS"] = n_eq[0], n_eq[0] / n_ks[0]
    c["pt_N1_bvp"] = M.flux_bvp(yb, yi, K)[0]
    c["pt_N1_KS_d0220"] = M.flux_ks(yb, yi, M.kappa_matrix(dict(p, d=0.0220)))[0][0]
    col = column(p)
    c["col_alpha13"], c["col_alpha23"] = col.alpha[0], col.alpha[1]
    c["col_V_mol_s"], c["col_perimeter_m"] = col.V, col.perim
    ode = col.ode()
    for z in (0.45, 0.60, 0.75, 0.90):
        for i in range(3):
            c[f"col_ode_y{i + 1}_z{int(round(z * 100)):03d}"] = ode(z)[i]
    ytop = ode(M.ZT)
    top_lin = column(p, flux="lin").ode()(M.ZT)
    c["col_ode_lin_minus_ks_y2_z090"] = top_lin[1] - ytop[1]
    c["col_ode_lin_minus_ks_relmax_z090"] = float(np.max(np.abs(top_lin - ytop) / ytop))
    for name, kw, Kk in (("col_info_ks_noxi", {"xi_on": False}, None),
                         ("col_break_ks_bint", {"b_at": "interface"}, None),
                         ("col_break_ks_k13k23swap", None, M.swap_13_23(K))):
        tb = column(p, ks_kw=kw, K=Kk).ode()(M.ZT)
        c[f"{name}_vs_lin_relmax_z090"] = float(np.max(np.abs(tb - top_lin) / ytop))
    g = eqd_gap(p)
    c["col_eqD_minus_ks_y1_z090"], c["col_eqD_maxabs_z090"] = g["y1_top"], g["maxabs"]
    for name, mean in (("geo", "geometric"), ("harm", "harmonic"), ("D23_break", "D23")):
        c[f"col_eqD_{name}_maxabs_z090"] = eqd_gap(p, mean)["maxabs"]
    for lab, Kk in (("KS", None), ("eqD", k_equal(p))):
        cc = column(p, K=Kk)
        y1 = cc.sections_pymrm(6, "B")[0][1]
        E = efficiencies(cc.y0, y1, cc.alpha)
        if lab == "KS":
            for i in range(3):
                c[f"sec1_E{i + 1}_KS"] = E[i]
            c["sec1_E_spread_KS"] = float(E.max() / E.min() - 1)
        else:
            c["sec1_E_eqD"] = E[0]
    lad = {r: section_ladder(p, r)[0] for r in RULES}
    for r in RULES:
        for k, n in enumerate(NS_SEC):
            c[f"col_sec{r}_y1_n{n:03d}"] = lad[r][k][0]
        o = orders_of(lad[r][:, [0, 2]])
        for k in range(3):
            c[f"col_sec{r}_order_y1_n{NS_SEC[k]:03d}"] = o[k, 0]
            c[f"col_sec{r}_order_y3_n{NS_SEC[k]:03d}"] = o[k, 1]
        c[f"col_sec{r}_change10to20_maxabs"] = float(np.max(np.abs(lad[r][0] - lad[r][1])))
        c[f"col_sec{r}_err_n006_vs_ode_y1"] = lad[r][0][0] - ytop[0]
    c["col_secA_richardson_y1"] = richardson_a(lad["A"])[0]
    for r in ("A", "B"):
        b = section_ladder(p, r, ns=(6, 12), area_per_metre=True)[0]
        c[f"col_break_area_per_metre_sec{r}_change10to20"] = float(np.max(np.abs(b[0] - b[1])))
    for k, n in ((0, 6), (4, 96)):
        yb_ = column(p).sections_march(n, "B", area_per_metre=True)[-1]
        c[f"col_break_area_per_metre_secB_gap_n{n:03d}"] = float(np.max(np.abs(yb_ - lad["B"][k])))
    bpi = section_ladder(p, "A", ns=(48, 96), perim_factor=1 / np.pi)[0]
    c["col_break_pi_dropped_secA_richardson_vs_ode"] = float(np.max(np.abs(richardson_a(bpi) - ytop)))
    p20 = dict(p, d=0.0220)
    c["col_ode_y1_z090_d0220"] = column(p20).ode()(M.ZT)[0]
    b20 = section_ladder(p20, "B", ns=(6, 12))[0]
    c["col_secB_change10to20_d0220"] = float(np.max(np.abs(b20[0] - b20[1])))
    c["col_eqD_maxabs_z090_d0220"] = eqd_gap(p, d=0.0220)["top"]
    cor = corner_increments(p)
    c["col_corner_n"] = cor.shape[0]
    c["col_inc_y1_corner_min"], c["col_inc_y1_corner_max"] = cor[:, 0].min(), cor[:, 0].max()
    u_diff = np.sqrt(2.0) * reads[("R1", "benzene", "measured", 30)][1]
    c["fig3_u_diff"] = u_diff
    top_pi = column(p, perim_factor=1 / np.pi).ode()(M.ZT)
    for ser in ("predicted", "measured"):
        inc = fig3_increments(reads, ser)
        gp = fig3_gaps(ytop, yb, reads, ser)
        for i, comp in enumerate(("benzene", "toluene")):
            c[f"fig3_{comp}_{ser}_inc30to90"] = inc[i]
            c[f"fig3_{comp}_model_minus_{ser}_inc"] = gp[i]
        n_in = int(np.sum(np.abs(gp) <= u_diff))
        if ser == "predicted":
            c["fig3_n_within_predicted"] = n_in
        else:
            c["fig3_n_outside_measured"] = 2 - n_in
        c[f"fig3_maxabs_model_minus_{ser}_inc"] = float(np.max(np.abs(gp)))
        c[f"fig3_break_pi_dropped_maxabs_model_minus_{ser}_inc"] = float(
            np.max(np.abs(fig3_gaps(top_pi, yb, reads, ser))))
    c["fig3_n_compared_per_series"] = 2
    for r in ("B", "A", "L"):
        gp = fig3_gaps(lad[r][0], yb, reads, "predicted")
        for i, comp in enumerate(("benzene", "toluene")):
            c[f"fig3_sec{r}_n006_{comp}_model_minus_predicted_inc"] = gp[i]
    for run, dist in run_distances(reads, p["y10"]).items():
        c[f"fig3_dist_printed_y1_to_{run}_30cm"] = dist
    for run in ("R4", "R9"):
        c[f"scan_eqD_maxabs_z090_start_{run}"] = eqd_gap(p, ystart=run_start(reads, run),
                                                         zz=np.array([M.ZT]))["top"]
    return c


def corner_increments(p):
    """Continuum increments ``y(0.9) - y(0.3)`` over the 64 rounding corners of the six point
    compositions (start and volatilities move together)."""
    yb, yi = M.y_bulk(p), M.y_interface(p)
    sg = np.array(list(itertools.product((-1.0, 1.0), repeat=6)))
    y0s = yb + sg[:, :3] * 5e-5
    yds = yi + sg[:, 3:] * 5e-5
    al = M.alpha_from_point(y0s, yds)
    top = column(p, alpha=al, ystart=y0s).ode()(M.ZT)
    return top - y0s

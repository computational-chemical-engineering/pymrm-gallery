"""Studies of page C2.26: the marches, ladders and CISTR scans behind the claims (every defect enters through an argument).

``model.py`` supplies the pymrm march and the CISTR; ``closed_form.py`` the parameter sets (``modify``) and the second
routes. Each function here takes a parameter set ``P`` (from ``closed_form.constants``), the reference concentration ``C0`` and
the defects of the break table as keywords, so that a claim and its break row call one function.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import minimize_scalar
from pymrm.checks import find_roots, observed_orders

import closed_form as cf
import model as M

C0_DEFAULT = 0.110                                   # CHOSEN: 1.7 wt % cellulose as glucose units, M
LADDER = tuple(200 * 2 ** j for j in range(6))       # time-step ladder at tau = 100 min (V3)
SHORT = LADDER[:3]                                   # shortened ladder of the break rows
X_GRID = np.array([round(0.05 * i, 10) for i in range(1, 20)] + [0.99, 0.995, 0.999])      # 22 conversions (CHOSEN)
_s = np.logspace(np.log10(0.05), -6, 49)[1:]
MONO_GRID = np.concatenate([np.round(np.arange(0.05, 0.9501, 0.01), 10), 1.0 - _s])         # 139 conversions (CHOSEN)


def network(P, TC, CH, C0, *, heat=None, jac="numjac", **defects):
    """Network and rate constants at ``TC`` (C), acid ``CH`` (M); ``defects`` go to ``closed_form.modify``. ``heat = (T_oven, T_i, h)`` adds eq 5."""
    Q = cf.modify(P, C0, **defects)
    K = cf.kvec(Q, TC, CH)
    if heat is None:
        return M.Network(K["a"], K["b"], lambda t: (K["k1"], K["k2"]), C0, jac=jac), K
    Tt = cf.heatup(heat[0], heat[1], heat[2])
    return M.Network(K["a"], K["b"], lambda t: cf.kpair(Q, Tt(t), CH), C0, isothermal=False, jac=jac), K


def rich(values: dict, levels):
    """Orders, extrapolated value and its estimated error from successive levels (``pymrm.checks.observed_orders``)."""
    st = observed_orders(lambda n: values[n], levels)
    return dict(orders=np.ravel(st["orders"]), value=float(st["extrapolated"]), err=float(st["error_estimate"]),
                finest=float(values[levels[-1]]), by_level={n: float(values[n]) for n in levels})


def rich_sub(res: dict, levels):
    """The same Richardson study on a subset of the levels (a shortened ladder, without marching again)."""
    return rich(res["by_level"], tuple(levels))


def sub_study(study: dict, levels):
    """``rich_sub`` of every Richardson entry of a study dict."""
    return {k: rich_sub(v, levels) for k, v in study.items() if isinstance(v, dict) and "by_level" in v}


def test_condition(P, C0=C0_DEFAULT, levels=LADDER, T=100.0, scheme="BDF2", drop_lump_D=False, **defects):
    """Ladder at 150 C, 1 M, to ``T`` = 100 min: the four concentrations, the glucose and HMF maxima, the round-off companion."""
    net, K = network(P, 150.0, 1.0, C0, **defects)
    trs = {N: net.march(M.uniform_grid(T, N), scheme=scheme, drop_lump_D=drop_lump_D) for N in levels}
    out = dict(levels=levels, companion={N: trs[N].companion for N in levels}, nit=net.n_newton)
    for i, nm in enumerate(("CEL", "GLC", "HMF", "LA")):
        out[nm] = rich({N: trs[N].final(i) / C0 for N in levels}, levels)
        out[nm]["by_level"] = {N: trs[N].final(i) / C0 for N in levels}
    if scheme == "BDF2" and not drop_lump_D:
        for i, nm in ((1, "GLC"), (2, "HMF")):
            ext = {N: trs[N].extremum(i, 1.0, 90.0) for N in levels}
            out[f"max_{nm}_t"] = rich({N: ext[N][0] for N in levels}, levels)
            out[f"max_{nm}_Y"] = rich({N: ext[N][1] / C0 for N in levels}, levels)
    return out


def fig4_variant(P, variant, levels=(400, 800, 1600, 3200), C0=0.50, Ti=298.15, **defects):
    """Fig. 4 batch (200 C, 0.05 M, C0 = 0.50 M): glucose maximum (time, yield) and HMF maximum yield; ``variant`` is None
    (isothermal) or the heat-up rate h. Richardson over ``levels``."""
    heat = None if variant is None else (200.0 + cf.K0, Ti, variant)           # T_i = 298.15 K (CHOSEN)
    T = {None: 8.0, 0.596: 16.0, 0.359: 22.0}.get(variant) or 8.0 + 12.0 / variant
    net, _ = network(P, 200.0, 0.05, C0, heat=heat, **defects)
    trs = {N: net.march(M.uniform_grid(T, N)) for N in levels}
    g = {N: trs[N].extremum(1, 0.5, T - 1.0) for N in levels}
    out = dict(t=rich({N: g[N][0] for N in levels}, levels), Y=rich({N: g[N][1] / C0 for N in levels}, levels))
    if variant is None:
        h = {N: trs[N].extremum(2, 0.5, T - 1.0) for N in levels}
        out["HMF"] = rich({N: h[N][1] / C0 for N in levels}, levels)
    return out


def glucose_max_single(P, C0, variant, N=800, Ti=298.15, **defects):
    """Glucose maximum yield at one level (the model-above-printed margin is 1e-2, far above the discretisation error)."""
    heat = None if variant is None else (200.0 + cf.K0, Ti, variant)
    T = {None: 8.0, 0.596: 16.0, 0.359: 22.0}.get(variant) or 8.0 + 12.0 / variant
    net, _ = network(P, 200.0, 0.05, C0, heat=heat, **defects)
    return net.march(M.uniform_grid(T, N)).extremum(1, 0.5, T - 1.0)[1] / C0


def at_X(P, Xs, C0=C0_DEFAULT, levels=LADDER, T=160.0, TC=150.0, CH=1.0, lo=20.0, **defects):
    """Residence time and LA yield at each conversion of ``Xs`` from the march ladder to ``T`` (roots of X(t) - X, one each)."""
    net, _ = network(P, TC, CH, C0, **defects)
    trs = {N: net.march(M.uniform_grid(T, N)) for N in levels}
    res = {X: {N: trs[N].time_at_X(X, lo, T - 1.0) for N in levels} for X in Xs}
    return {X: dict(tau=rich({N: res[X][N][0] for N in levels}, levels),
                    Y=rich({N: res[X][N][1][3] / C0 for N in levels}, levels)) for X in Xs}


def sup_march(P, C0=C0_DEFAULT, TC=150.0, CH=1.0, T=2e4, lam=8.0, levels=(1600, 3200, 6400), **defects):
    """Y_LA after ``T`` min on the stretched grid ladder (exact Jacobian: the cellulose and the HMF reach finite extinction)."""
    net, K = network(P, TC, CH, C0, jac="exact", **defects)
    trs = {N: net.march(M.stretched_grid(T, N, lam)) for N in levels}
    fin = trs[levels[-1]]
    left = float((fin.final(1) + fin.final(2) + max(fin.final(0), 0.0)) / C0)
    if left > 1e-6:
        warnings.warn(f"sup_march: {left:.2e} of C_CEL,0 is still cellulose, glucose or HMF at T = {T:g} min, "
                      "so the value is not the supremum; raise T", stacklevel=2)
    out = rich({N: trs[N].final(3) / C0 for N in levels}, levels)
    out.update(left=left, traj=fin, companion=max(t.companion for t in trs.values()), K=K)
    return out


def hmf_only(P, levels=(200, 400, 800, 1600), T=6.0, **defects):
    """The 2006 network (HMF only, 140 C, 1 M, C_HMF,0 = 0.1 M) by the full-network march: t90 and Y_LA(X = 0.9)."""
    net, K = network(P, 140.0, 1.0, 0.1, **defects)
    y0 = [0, 0, 0.1, 0, 0, 0, 0]
    trs = {N: net.march(M.uniform_grid(T, N), y0=y0) for N in levels}
    out = {}
    for N in levels:
        r = find_roots(lambda t, tr=trs[N]: 1.0 - float(tr.spline(t)[2]) / 0.1 - 0.9, 0.5, T - 0.1, n_scan=64, xtol=1e-13)["roots"]
        if len(r) != 1:
            raise RuntimeError(f"HMF t90: {len(r)} roots")
        out[N] = (r[0], float(trs[N].spline(r[0])[3]) / 0.1)
    return dict(t90=rich({N: out[N][0] for N in levels}, levels), Y90=rich({N: out[N][1] for N in levels}, levels),
                companion=max(t.companion for t in trs.values()))


def u_of_X(u):
    """Conversion from u = ln(1 - X): the root variable that resolves X close to 1."""
    return 1.0 - np.exp(u)


def cistr_curve(P, Xs, C0=C0_DEFAULT, TC=150.0, CH=1.0, **defects):
    """CISTR (``model.Cistr``, newton in ln C) at the conversions ``Xs``: dict of arrays tau, psi, glc, hmf."""
    Q = cf.modify(P, C0, **defects)
    K = cf.kvec(Q, TC, CH)
    cs = M.Cistr(K["a"], K["b"], lambda t: (K["k1"], K["k2"]), C0)
    r = [cs.solve(float(X)) for X in Xs]
    return {k: np.array([x[k] for x in r]) for k in ("tau", "psi", "glc", "hmf")}


def cistr_psi(P, C0, TC, CH, **defects):
    """A function X -> Psi_CISTR (newton) for root finding."""
    Q = cf.modify(P, C0, **defects)
    K = cf.kvec(Q, TC, CH)
    cs = M.Cistr(K["a"], K["b"], lambda t: (K["k1"], K["k2"]), C0)
    return (lambda X: cs.solve(float(X))["psi"]), (lambda X: cs.solve(float(X))["tau"]), K


def roots_in_X(psi, target, lo=0.05, hi=1.0 - 1e-6):
    """All X in [lo, hi] with ``psi(X) = target``, by ``find_roots`` on u = ln(1 - X); returns the list of X."""
    r = find_roots(lambda u: psi(u_of_X(u)) - target, np.log(1.0 - hi), np.log(1.0 - lo), n_scan=64, xtol=1e-15)
    return [float(u_of_X(u)) for u in r["roots"]]


def cistr_roots(P, C0=C0_DEFAULT, TC=150.0, CH=1.0, sup=None, **defects):
    """X and tau at Psi_CISTR = 0.755, 0.76, 0.765 and at the crossover with ``sup`` (None: skipped); root counts."""
    psi, tau, K = cistr_psi(P, C0, TC, CH, **defects)
    out = {}
    for tgt in (0.755, 0.76, 0.765):
        r = roots_in_X(psi, tgt, 0.5)
        out[tgt] = (r[0], tau(r[0])) if len(r) == 1 else (np.nan, np.nan)
    if sup is not None:
        r = roots_in_X(psi, sup)
        out["n_cross"] = len(r)
        out["cross"] = (r[0], tau(r[0])) if len(r) == 1 else (np.nan, np.nan)
    return out


def pfr_psi_at_X(P, Xs, C0=C0_DEFAULT, TC=150.0, CH=1.0, N=None, T=None, **defects):
    """Psi_PFR(X) from one march (``N`` steps to ``T`` min) and a root of X(t) - X for each conversion."""
    T = T or (400.0 if TC < 175 else 6.0)
    N = N or (3200 if TC < 175 else 1600)
    net, _ = network(P, TC, CH, C0, jac="exact", **defects)       # the horizon passes the extinction of the cellulose
    tr = net.march(M.uniform_grid(T, N))
    return np.array([tr.time_at_X(X, 1e-3 * T, T - 1e-3 * T)[1][3] / C0 for X in Xs]), tr


def ranking(P, C0=C0_DEFAULT, **defects):
    """Psi at the 22 conversions for both reactors at 150 and 200 C: dict (T, reactor) -> array."""
    out = {}
    for TC in (150.0, 200.0):
        out[(TC, "PFR")] = pfr_psi_at_X(P, X_GRID, C0, TC, **defects)[0]
        out[(TC, "CISTR")] = cistr_curve(P, X_GRID, C0, TC, **defects)["psi"]
    return out


def ranking_counts(r):
    """(CISTR above PFR at equal X: count of 44; 150 C above 200 C: count of 44; the CISTR - PFR differences)."""
    diff = np.concatenate([r[(TC, "CISTR")] - r[(TC, "PFR")] for TC in (150.0, 200.0)])
    tdiff = np.concatenate([r[(150.0, k)] - r[(200.0, k)] for k in ("PFR", "CISTR")])
    return int(np.sum(diff > 0)), int(np.sum(tdiff > 0)), diff, tdiff


def equal_tau_window(P, C0=C0_DEFAULT, TC=150.0, CH=1.0, T=2000.0, N=3200, lam=8.0, **defects):
    """Residence times at which the PFR yield equals the CISTR yield, and the largest PFR lead between them.

    Both yields are read at equal residence time: the PFR from one march (``N`` stretched steps to ``T`` min, held at its
    end value beyond it), the CISTR as the parametric curve (tau(X), Psi(X)) in u = ln(1 - X). Returns the two crossing
    times (roots of the difference in u, raising unless there are two), the largest PFR lead (bounded maximisation refined
    from a scan of the whole window) and the time of that lead.
    """
    net, _ = network(P, TC, CH, C0, jac="exact", **defects)
    tr = net.march(M.stretched_grid(T, N, lam))
    Q = cf.modify(P, C0, **defects)
    K = cf.kvec(Q, TC, CH)
    cs = M.Cistr(K["a"], K["b"], lambda t: (K["k1"], K["k2"]), C0)

    def at(u):
        r = cs.solve(float(u_of_X(u)))
        return r["tau"], r["psi"]

    def gap(u):
        t, psi = at(u)
        return tr.at(np.array([min(t, T)]))[0][3] / C0 - psi

    lo, hi = np.log(1e-4), np.log(1.0 - 0.02)
    r = find_roots(gap, lo, hi, n_scan=128, xtol=1e-13)
    if len(r["roots"]) != 2:
        raise RuntimeError(f"{len(r['roots'])} crossings of the equal-residence-time yields")
    grid = np.linspace(r["roots"][0], r["roots"][1], 129)
    k = int(np.argmax([gap(x) for x in grid]))
    m = minimize_scalar(lambda x: -gap(x), bounds=(grid[max(k - 1, 0)], grid[min(k + 1, 128)]), method="bounded", options=dict(xatol=1e-12))
    ts = sorted(at(u)[0] for u in r["roots"])
    return dict(t_lo=float(ts[0]), t_hi=float(ts[1]), gap_max=float(-m.fun), t_gap=float(at(m.x)[0]))


def lead_at_X(P, Xs, C0=C0_DEFAULT, TC=150.0, CH=1.0, **defects):
    """CISTR minus PFR yield at equal conversion, with both residence times and the glucose left (fractions of C0)."""
    T = 400.0 if TC < 175 else 6.0
    N = 3200 if TC < 175 else 1600
    net, _ = network(P, TC, CH, C0, jac="exact", **defects)
    tr = net.march(M.uniform_grid(T, N))
    pf = [tr.time_at_X(float(X), 1e-3 * T, T - 1e-3 * T) for X in Xs]
    cs = cistr_curve(P, Xs, C0, TC, CH, **defects)
    pfr_psi = np.array([p[1][3] / C0 for p in pf])
    return dict(lead=cs["psi"] - pfr_psi, tau_pfr=np.array([p[0] for p in pf]), tau_cistr=cs["tau"],
                glc_pfr=np.array([p[1][1] / C0 for p in pf]), glc_cistr=cs["glc"] / C0)


def lead_summary(P, C0=C0_DEFAULT, temps=(150.0, 200.0), **defects):
    """The stirred tank's lead over the PFR at equal conversion on the 22-point grid at 150 and 200 C (defects applied to both).

    Returns the number of the (temperature, conversion) pairs with a positive lead, the largest lead at 150 C and the
    leads at X = 0.80 at 150 C (``temps`` must contain 150 C). Used with ``equal_orders=True`` and with the printed orders.
    """
    out = {}
    cnt = 0
    for TC in temps:
        d = lead_at_X(P, X_GRID, C0, TC, **defects)
        cnt += int(np.sum(d["lead"] > 0))
        out[TC] = d
    i80 = int(np.argmin(np.abs(X_GRID - 0.80)))
    d = out[150.0]
    return dict(count=cnt, max150=float(d["lead"].max()), imax150=int(np.argmax(d["lead"])), lead80=float(d["lead"][i80]),
                tau_pfr80=float(d["tau_pfr"][i80]), tau_cistr80=float(d["tau_cistr"][i80]),
                glc_pfr80=float(d["glc_pfr"][i80]), glc_cistr80=float(d["glc_cistr"][i80]), by_T=out)


def mono_decreases(P, C0=C0_DEFAULT, **defects):
    """Number of decreases of Psi_CISTR along the 139-point grid to 1 - 1e-6, at 150 and 200 C, and the smallest step."""
    n, steps = 0, []
    for TC in (150.0, 200.0):
        d = np.diff(cistr_curve(P, MONO_GRID, C0, TC, **defects)["psi"])
        n += int(np.sum(d < 0))
        steps.append(d)
    return n, np.concatenate(steps)


# ---- helpers of the claims and the break table -------------------------------------------------------------------------

def rel(a, b):
    """Relative deviation ``|a / b - 1|``."""
    return abs(float(a) / float(b) - 1.0)


def k_values(P, C0=C0_DEFAULT, **defects):
    """The twelve rate constants of the check table (150 and 200 C, 1 M)."""
    Q = cf.modify(P, C0, **defects)
    out = {}
    for TC in (150, 200):
        K = cf.kvec(Q, float(TC), 1.0)
        for i, s in enumerate(cf.STEPS):
            out[f"k1{s}_{TC}C_1M"], out[f"k2{s}_{TC}C_1M"] = K["k1"][i], K["k2"][i]
    return out


def g06_values(P, **defects):
    """The nine HMF-only check rows (four t90, the extinction time, four yields at full conversion): 2006 network, E2H = 111."""
    Q = cf.modify(P, E2H=P["E2H_G06"], **{k: v for k, v in defects.items() if k != "E2H"})
    Q3 = cf.modify(P, **defects)
    out = {"hmf_t90_min_140C_1M_0p1M": cf.hmf_closed(cf.kvec(Q, 140.0, 1.0), 0.1, 0.9)[1],
           "hmf_t_extinction_min_140C_1M_0p1M": cf.hmf_closed(cf.kvec(Q, 140.0, 1.0), 0.1, 1.0)[1]}
    for H in (0.05, 0.1, 0.5):
        out[f"hmf_t90_min_140C_{H:g}M_0p1M"] = cf.hmf_closed(cf.kvec(Q, 140.0, H), 0.1, 0.9)[1]
    for TC in (98, 181):
        out[f"hmf_YLA_inf_{TC}C_1M_0p1M_E2H111"] = cf.hmf_closed(cf.kvec(Q, float(TC), 1.0), 0.1, 1.0)[0]
        out[f"hmf_YLA_inf_{TC}C_1M_0p1M_E2H111p3"] = cf.hmf_closed(cf.kvec(Q3, float(TC), 1.0), 0.1, 1.0)[0]
    return out


def temperature_independence(P, E2H=None):
    """Largest ``|Y_inf(181 C) - Y_inf(98 C)|`` of the HMF-only network (1 M, 0.1 M) at the printed values and at the four
    half-unit corners of (E1H, E2H), for both printed readings of E2H (111.3 in 2007 Table 3, 111 in the 2006 Table 2)."""
    best = 0.0
    for e2, h2 in ((P["H"]["E2"], P["half"]["H"]["E2"]), (P["E2H_G06"], P["E2H_G06_half"])):
        e2 = E2H if E2H is not None else e2
        for d1, d2 in ((0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            Q = cf.modify(P, E2H=e2 + d2 * h2)
            Q["H"]["E1"] = P["H"]["E1"] + d1 * P["half"]["H"]["E1"]
            y = [cf.hmf_closed(cf.kvec(Q, TC, 1.0), 0.1, 1.0)[0] for TC in (98.0, 181.0)]
            best = max(best, abs(y[1] - y[0]))
    return best


def fig14_deviations(P, fig14, **defects):
    """Relative deviation of the model t90 (2006 network, 0.1 M) from the digitised Fig. 14: (solid and dotted curves read as
    0.05 and 1 M, dashed read as 0.5 M, dashed read as 0.1 M), each the largest over the four temperatures."""
    Q = cf.modify(P, E2H=P["E2H_G06"], **defects)
    out = {"sd": 0.0, "d05": 0.0, "d01": 0.0}
    for r in fig14.itertuples():
        lab = r.curve_as_labelled
        for key, H in (("sd", 0.05 if "solid" in lab else (1.0 if "dotted" in lab else None)),
                       ("d05", 0.5 if "dashed" in lab else None), ("d01", 0.1 if "dashed" in lab else None)):
            if H is None:
                continue
            t = cf.hmf_closed(cf.kvec(Q, float(r.T_C), H), 0.1, 0.9)[1]
            out[key] = max(out[key], rel(t, r.batch_time_min))
    return out


def fig16_deviation(P, fig16, C0=C0_DEFAULT, **defects):
    """Largest ``|Psi_model - Psi_digitised|`` in mol % over the digitised points of Fig. 16 (both reactors and temperatures)."""
    worst = 0.0
    for TC, g in fig16.groupby("T_C"):
        Xs = (g.X_CEL_percent.values / 100.0)
        pfr = pfr_psi_at_X(P, Xs, C0, float(TC), **defects)[0]
        cs = cistr_curve(P, Xs, C0, float(TC), **defects)["psi"]
        worst = max(worst, float(np.abs(100 * pfr - g.Psi_LA_PFR_percent.values).max()),
                    float(np.abs(100 * cs - g.Psi_LA_CISTR_percent.values).max()))
    return worst


def message_set(P, C0=C0_DEFAULT, sup150=None, sup200=None, temps=(150.0, 200.0), **defects):
    """Supremum of the PFR, the CISTR roots and the crossover at 150 and 200 C (the supremum by scipy LSODA unless given)."""
    Q = cf.modify(P, C0, **defects)
    out = {}
    for TC, T, sup in ((150.0, 2e4, sup150), (200.0, 2e3, sup200)):
        if TC not in temps:
            continue
        s = sup if sup is not None else cf.pfr_sup(cf.kvec(Q, TC, 1.0), C0, T)
        r = cistr_roots(P, C0, TC, 1.0, sup=s, **defects)
        out[TC] = dict(sup=s, n_cross=r["n_cross"], Xx=r["cross"][0], taux=r["cross"][1],
                       X76=r[0.76][0], tau76=r[0.76][1], X755=r[0.755][0], tau755=r[0.755][1],
                       X765=r[0.765][0], tau765=r[0.765][1])
    return out


def pfr_at_X_scipy(P, X, C0=C0_DEFAULT, TC=150.0, CH=1.0, **defects):
    """(tau, Y_LA) at conversion ``X`` by the scipy event route (the PFR side of the rows that move X(76 %))."""
    t, y = cf.pfr_at_X(cf.kvec(cf.modify(P, C0, **defects), TC, CH), C0, X)
    return t, y[3] / C0

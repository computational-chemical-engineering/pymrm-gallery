"""Studies of page J3.8: each returns a flat dictionary of claim values.

A study takes the shared :class:`Context` and the configuration it runs. Break rows call the
same study with a defect as an argument.
"""

from dataclasses import dataclass, replace

import numpy as np

from pymrm import checks

import model as M

FIG = {"cross": "3a", "co": "3c", "counter": "3b"}      # isotherm panels
COMPARED = ("co", "counter")                            # rows whose numbers are not used as input
TEMPS = ("Tsmax", "Tsmin", "Taout")
WINDOW = {"U": 5.0, "T": 5.0, "dj": 10.0}               # mV, degC, %
SCAN = [("base", {})] + [
    (f"ld {v:g}", dict(ld=v)) for v in (0.004, 0.009, 0.0125)] + [
    (f"f_r {v:g}", dict(f_r=v)) for v in (0.4, 1.0)] + [
    (f"a_f {v:g}", dict(a_f=v)) for v in (300.0, 1200.0)] + [
    (f"a_a {v:g}", dict(a_a=v)) for v in (100.0, 400.0)] + [
    (f"a_a {a:g}, ld {v:g}", dict(a_a=a, ld=v)) for v in (0.004, 0.0125) for a in (100.0, 400.0)]
FREEZE_AT = (900.0, 941.0, 964.0, 983.0, 1000.0, 1061.0)  # degC, CHOSEN; the last is the highest of Table 2
CHORDS_MM = (1.0, 5.0, 10.0)                            # lengths over which a gradient is taken, CHOSEN
AIR_RATIO = 7.0                                         # of the reference cell (p. 337)
RESET = [(f"aa{v:g}", dict(a_a=v)) for v in (100.0, 146.0, 251.0, 400.0)] + [
    ("fr0p4", dict(f_r=0.4)), ("fr1", dict(f_r=1.0))]


@dataclass
class Context:
    """Thermodynamics, digitised maps, printed tables, the solver with its solutions, check rows."""

    th: M.Thermo
    maps: M.Maps
    t1: dict
    t2: dict
    run: M.Runner
    ref: dict


def printed_tables(frame):
    """Tables 1 and 2 as ``{(column, quantity): float}`` from the string columns."""
    out = [{}, {}]
    for r in frame.itertuples():
        out[int(r.table) - 1][r.column, r.quantity] = float(r.value)
    return out


# --------------------------------------------------------------------------- R1
def tables(ctx, cfg=M.BASE, extent=None, I=30.0, dU=0.0):
    """Claims C1 to C4 from Tables 1 and 2 and Eq. 9."""
    t1, th, x = ctx.t1, ctx.th, cfg.x_in[1]
    extent = (1 - 3.5 * x) / (1 + 2 * x) if extent is None else extent
    comp = M.prereformed(th, extent, cfg.T_in)
    fuel = t1["inlet", "n_fuel"] * (4 * x + cfg.x_in[0] + cfg.x_in[3])           # H2 equivalents, mol/h
    air, out = t1["inlet", "n_air"], t1["outlet", "n_air"]
    faraday, burnt = air - I / (4 * M.F) * 3600, air - fuel / 2
    # oxygen atoms carried by the printed fuel stream, outlet minus inlet, as O2, mol/h
    atoms = [t1[c, "n_fuel"] * (t1[c, "H2O"] + t1[c, "CO"] + 2 * t1[c, "CO2"]) / 100 for c in ("inlet", "outlet")]
    uptake, o2 = (atoms[1] - atoms[0]) / 2, I / (4 * M.F) * 3600
    d = {"extent": extent, "comp": comp, "fuel": fuel, "air_faraday": faraday, "air_burnt": burnt,
         "utilisation": I / (2 * M.F) * 3600 / fuel,
         "c1_max_dev": max(abs(comp[k] - t1["inlet", k]) for k in comp),
         "c2_faraday_gap": abs(faraday - out), "c2_oxidation_gap": abs(burnt - out),
         "fuel_uptake": uptake, "o2_faraday": o2, "c2_fuel_gap": abs(uptake - o2),
         "c4_Rc": 1e4 * float(M.R_cathode(cfg, 1273.15, 0.21)), "closure": {}}
    for f in M.FLOWS:
        mid, lo, hi = M.closure_range(th, cfg, f, ctx.t2[f, "U"] + dU)
        p = ctx.t2[f, "Taout"]
        d["closure"][f] = (mid, lo, hi)
        d[f"c3_{f}_gap"] = max(lo - (p + 0.5), (p - 0.5) - hi)      # negative: the ranges overlap
    d["c3_cross_closing"] = d["closure"]["cross"][0]
    return d


# --------------------------------------------------------------------------- R2, R3
def law(ctx, cfg=M.BASE, U=0.682, xs=M.X_POINTS):
    """Claim C5: the ohmic law read off the cross-flow maps."""
    s = M.read_law(ctx.th, cfg, ctx.maps, xs, U)
    dev = np.abs(s["loo"] - [s["R_o"], s["E_o"]]).max(axis=0)
    p = np.vstack(list(s["points"].values()))
    low = p[:, 0] < np.median(p[:, 0])
    three, rms3 = M.fit_law_with_constant(p)
    return {"c5_rms_const": p[:, 1].std(), "c5_E_low": M.fit_law(p[low])[0][1], "c5_E_high": M.fit_law(p[~low])[0][1],
            "c5_rms3": rms3, "c5_E3": three[2], "law": s, "c5_Ro": s["R_o"], "c5_Eo": s["E_o"], "c5_rms": s["rms"], "c5_max": s["max_dev"],
            "c5_points": s["n"], "c5_loo_Ro": dev[0], "c5_loo_Eo": dev[1]}


def area(ctx, cfg=M.BASE, f_r=None, x_left=3.0, drops=(0.0, 10.0)):
    """Claims C6 and C7 (map): the area factor of Eq. 12 from Fig. 2(a) along Fig. 3(a)."""
    ys = (8.6, 9.6)
    s = {y: M.read_area_factor(cfg, ctx.maps, y, f_r, x_left) for y in ys}
    full = {y: M.read_area_factor(cfg, ctx.maps, y, 1.0, x_left) for y in ys}
    edge = [abs(M.read_area_factor(cfg, ctx.maps, y, None, x_left, e)["f_r"] - s[y]["f_r"]) for y in ys for e in drops]
    return {"area": s, "area_full": full, "c6_fr_y86": s[8.6]["f_r"], "c6_fr_y96": s[9.6]["f_r"],
            "c6_rms": max(v["rms"] for v in s.values()), "c6_edge": max(edge),
            "c6_rms_full_ratio": min(full[y]["rms"] / s[y]["rms"] for y in ys),
            "c7_left_map": min(v["left"] for v in s.values())}


# --------------------------------------------------------------------------- R4
def deviations(ctx, cfg, flow, fine):
    """Cell minus Table 2: voltage in mV, temperatures in degC, current spread in %."""
    r = ctx.run.limit(cfg, flow, fine)
    d = {"U": 1e3 * (r["U"] - ctx.t2[flow, "U"]), "dj": 100 * (r["dj"] / ctx.t2[flow, "dj"] - 1)}
    d.update({k: r[k] - ctx.t2[flow, k] for k in TEMPS})
    return d


def inside(d):
    """Largest deviation in units of its window (below 1: all inside)."""
    return max(abs(d["U"]) / WINDOW["U"], abs(d["dj"]) / WINDOW["dj"], *(abs(d[k]) / WINDOW["T"] for k in TEMPS))


def isotherm_rms(ctx, cfg, flow, fine):
    """rms of cell minus contour value over all digitised crossings of a panel of Fig. 3."""
    return float(np.sqrt(np.mean(ctx.run.isotherm_error(cfg, flow, ctx.maps.isotherms(FIG[flow]), fine)**2)))


def gradient_order(g):
    """Label of the order of three numbers (gradients, voltages) and the smallest relative step between neighbours."""
    rank = sorted(g, key=g.get, reverse=True)
    return " > ".join(rank), min(g[a] / g[b] - 1 for a, b in zip(rank[:-1], rank[1:]))


def lead(U):
    """Lead of counter-flow over the better of the two others, mV, from the three voltages."""
    return 1e3 * (U["counter"] - max(U["co"], U["cross"]))


def route_gap(ctx, r):
    """Largest differences of the cells ``r`` from the collocation rows: mV, degC and, in co-flow, mA/cm2."""
    gap = lambda f, k: abs(r[f][k] - ctx.ref[f"{f}_{k}"])
    return {"rt_U": 1e3 * max(gap(f, "U") for f in M.FLOWS), "rt_T": max(gap(f, k) for f in M.FLOWS for k in TEMPS),
            "rt_co_dj": gap("co", "dj")}


def cells(ctx, cfg=M.BASE, fine=2):
    """Claims C7 (cell), C8 to C10, C12 and C14, and the numbers of the three cells."""
    r = {f: ctx.run.limit(cfg, f, fine) for f in M.FLOWS}
    out = {"cells": r, "dev": {f: deviations(ctx, cfg, f, fine) for f in M.FLOWS}, "v_lead": lead({f: r[f]["U"] for f in M.FLOWS})}
    for f in M.FLOWS:
        out.update({f"v_{f}_{k}": r[f][k] for k in ("U", *TEMPS, "grad", "dj")})
        out[f"c12_{f}"] = isotherm_rms(ctx, cfg, f, fine)
    for f in COMPARED:
        d = out["dev"][f]
        out[f"c8_{f}"], out[f"c10_{f}"] = d["U"], d["dj"]
        out.update({f"c9_{f}_{k}": d[k] for k in TEMPS})
    out["c7_left_cell"] = r["cross"]["CH4_15mm"]
    out.update(route_gap(ctx, r))
    out["c14_order"], out["c14_margin"] = gradient_order({f: r[f]["grad"] for f in M.FLOWS})
    out["n_iso"] = {f: len(ctx.maps.isotherms(FIG[f])) for f in M.FLOWS}
    return out


def map_gradient(ctx, width_cm=13.0):
    """Claim C11 (map): steepest spacing of the isotherms of Fig. 3(c) on two lines.

    ``counter_map`` is the closest pair of isotherms at the fuel inlet of Fig. 3(b), with its range over the
    reading error, and ``g_counter_map30`` the gradient over the 30 degC from 1010 to 1040 degC there.
    """
    v = [ctx.maps.steepest("3c", y, width_cm) for y in (7.8, 5.2)]
    raw = ctx.maps.raw["3b", 7.8]
    x, step = raw[:, 0] * width_cm / 13.0, np.abs(np.diff(raw[:, 1]))
    i = int(np.argmax(step / np.diff(x)))
    d = x[i + 1] - x[i]                                  # cm; each crossing is read to 0.02 cm
    if list(raw[i:i + 4, 1]) != [1010, 1020, 1030, 1040]:
        raise RuntimeError("the closest isotherms of Fig. 3(b) are not the ones at the fuel inlet")
    return {"map_gradients": v, "c11_map": max(v), "g_counter_map30": 30 / (10 * (x[i + 3] - x[i])),
            "counter_steps": step[i:i + 3] / (10 * np.diff(x)[i:i + 3]),
            "counter_map": tuple(step[i] / (10 * s) for s in (d, d + 0.04, d - 0.04))}


def chords(ctx, cfg=M.BASE, scale=1.0, fine=2):
    """Largest temperature difference over a length, divided by it (degC/mm), of the three cells.

    ``scale`` multiplies the lengths of ``CHORDS_MM``. A pair of points lies along or across the fuel.
    ``gl_counter_map30`` is the counter-flow cell read as ``g_counter_map30`` is read on the map: from
    1010 to 1040 degC on the line y = 7.8 cm.
    """
    n, side = 1000, 1e3 * cfg.side
    s = np.linspace(0, 1, n + 1)
    line = np.linspace(0, 1, 41)
    out = {}
    for f in M.FLOWS:
        a, b = (ctx.run.solution(cfg, f, k) for k in (fine - 1, fine))
        along, across = (2 * b.Ts(*g) - a.Ts(*g) for g in ((s, line), (line, s)))
        for L in CHORDS_MM:
            k = round(n * scale * L / side)
            d = max(np.abs(along[k:] - along[:-k]).max(), np.abs(across[:, k:] - across[:, :-k]).max())
            out[f"gl_{f}_{L:g}"] = d / (k * side / n)
        if f == "counter":
            t = (2 * b.Ts(s, [0.63]) - a.Ts(s, [0.63]))[:, 0]              # active area from 1.5 cm on the map
            top = int(np.argmax(t))
            x = np.interp([1010.0, 1040.0], t[:top + 1], s[:top + 1] * side)
            out["gl_counter_map30"] = 30 / (x[1] - x[0])
    return out


@np.errstate(invalid="ignore")          # trial states of newton with a negative pressure, not the solutions
def high_load(ctx, cfg=M.BASE, j=1e4, rise=100.0, fine=1):
    """Voltages of ``cfg`` at ``j`` (A/m2) with the fuel utilisation of the base case and a mean air temperature rise ``rise`` (K).

    The air flow is solved for in each arrangement (conditions of Fig. 7, p. 344). ``rise=None`` keeps the air ratio of the base case.
    """
    out, up = {"hl_air": {}}, j / cfg.j_mean
    for f in M.FLOWS:
        at = lambda r: replace(cfg, j_mean=j, n_fuel=up * cfg.n_fuel, n_air=up * cfg.n_air * r / AIR_RATIO)
        ratio = AIR_RATIO
        if rise is not None:
            gap = lambda r: ctx.run.limit(at(r), f, fine)["Taout"] - (cfg.T_in - M.T0C) - rise
            s = checks.find_roots(gap, 11.0, 17.0, n_scan=2, xtol=1e-3)
            if len(s["roots"]) != 1 or s["failed"]:
                raise RuntimeError(f"{f}: {s['message']}")
            ratio = s["roots"][0]
        out["hl_air"][f] = ratio
        out[f"hl_{f}_U"] = ctx.run.limit(at(ratio), f, fine)["U"]
    U = {f: out[f"hl_{f}_U"] for f in M.FLOWS}
    out["hl_order"], out["hl_margin"] = gradient_order(U)
    return out


def energy(ctx, printed_inlet=False):
    """Claim C19: enthalpy in minus enthalpy out minus power, all grids of the three ladders."""
    return {"c19_energy": max(abs(ctx.run.solution(M.BASE, f, k).energy_gap(printed_inlet))
                              for f in M.FLOWS for k in range(3))}


# --------------------------------------------------------------------------- R5
def frozen(ctx, which="all", T_C=1000.0):
    """Claim C15: spread of the three voltages with temperature-independent rate constants, mV."""
    U = {f: ctx.run.limit(M.frozen(M.BASE, which, T_C), f)["U"] for f in M.FLOWS}
    return {"frozen": U, "c15_spread": 1e3 * (max(U.values()) - min(U.values()))}


def freeze_range(ctx, which="all", partial="ohmic", temps=FREEZE_AT):
    """All resistances frozen at each temperature of ``temps``, and only the ohmic one at 1000 degC.

    ``fz_lead`` is the largest lead of counter-flow over ``temps``, ``fz_lead_1000`` that up to 1000 degC
    and ``fz_lead_ohmic`` the one with only the ohmic resistance frozen.
    """
    rows = {T: frozen(ctx, which, T) for T in temps}
    leads = {T: lead(r["frozen"]) for T, r in rows.items()}
    part = frozen(ctx, partial)
    return {"freeze": rows, "freeze_ohmic": part["frozen"], "fz_ohmic": part["c15_spread"],
            "fz_lead": max(leads.values()), "fz_lead_1000": max(v for T, v in leads.items() if T <= 1000),
            "fz_lead_ohmic": lead(part["frozen"]),
            **{f"fz_{T:.0f}": rows[T]["c15_spread"] for T in (900.0, 941.0)}}


def mean_temperature(ctx, key="Tsmean"):
    """Claim C16: gain of counter- over co-flow in isothermal cells at each cell's own temperature."""
    r = {f: ctx.run.limit(M.BASE, f, 2) for f in COMPARED}
    U = {f: M.isothermal_voltage(ctx.th, M.BASE, r[f][key], f) for f in COMPARED}
    gain = r["counter"]["U"] - r["co"]["U"]
    return {"iso_U": U, "gain": gain, "c16_share": (U["counter"] - U["co"]) / gain}


# --------------------------------------------------------------------------- R6
def scan(ctx, extra=(), fine=1):
    """Claims C11 (cell) and C13 over the scanned cases, the reach of the windows and the range of the gradients."""
    rows = []
    for name, change in [*SCAN, *extra]:
        cfg = change if isinstance(change, M.Config) else replace(M.BASE, **change)
        r = {f: ctx.run.limit(cfg, f, fine) for f in M.FLOWS}
        rows.append({"name": name, **{f: r[f] for f in M.FLOWS},
                     "dev": {f: deviations(ctx, cfg, f, fine) for f in M.FLOWS}})
    a = np.array([[q[f]["U"] for f in M.FLOWS] for q in rows]) * 1e3
    dj = np.array([[q[f]["dj"] for f in M.FLOWS] for q in rows])
    size = [max(inside(q["dev"][f]) for f in COMPARED) for q in rows]
    out = {"scan": rows, "c11_cell": max(q["co"]["grad"] for q in rows),
           "s_co_grad_min": min(q["co"]["grad"] for q in rows),
           **{f"s_counter_grad_{e.__name__}": e(q["counter"]["grad"] for q in rows) for e in (min, max)},
           "c13_counter_cross": (a[:, 2] - a[:, 0]).min(), "c13_cross_co": (a[:, 0] - a[:, 1]).min(),
           "c13_exceptions": int(np.sum(~((a[:, 2] > a[:, 0]) & (a[:, 0] > a[:, 1])))),
           "c13_dj_exceptions": int(np.sum(dj[:, 1] >= dj[:, [0, 2]].min(axis=1))),
           "size": size, "s_inside": int(np.sum(np.array(size) < 1)), "s_margin": min(abs(v - 1) for v in size)}
    for f in COMPARED:
        u, t = [q["dev"][f]["U"] for q in rows], [max(abs(q["dev"][f][k]) for k in TEMPS) for q in rows]
        j = [q["dev"][f]["dj"] for q in rows]
        out.update({f"s_{f}_U_min": min(u), f"s_{f}_U_max": max(u), f"s_{f}_T_worst": max(t),
                    f"s_{f}_dj_min": min(j), f"s_{f}_dj_max": max(j)})
    return out


def printed_conductivity(ctx, lam=2.0, pitch=6.3e-3):
    """Cross-flow cell with a conductivity (p. 341, W/(m K)) times the cell pitch (Fig. 4, m) as conduction number."""
    cfg = replace(M.BASE, ld=lam * pitch)
    return {"lam_ld": cfg.ld, "lam_Tsmin": ctx.run.limit(cfg, "cross")["Tsmin"], "lam_iso": isotherm_rms(ctx, cfg, "cross", 1)}


def reset_scan(ctx, reset=True, T_min=823.0):
    """Largest miss of the two compared rows, in units of the window, with the conduction number reset.

    ``l`` is set in each case on the printed cross-flow minimum ``T_min``; ``reset=False`` keeps the base value.
    """
    out = {"reset": {}}
    for name, change in RESET:
        ld = M.BASE.ld
        if reset:
            f = lambda v: ctx.run.limit(replace(M.BASE, ld=v, **change), "cross")["Tsmin"] - T_min
            s = checks.find_roots(f, 0.005, 0.0075, n_scan=2, xtol=2e-6)
            if len(s["roots"]) != 1 or s["failed"]:
                raise RuntimeError(f"{name}: {s['message']}")
            ld = s["roots"][0]
        d = {f: deviations(ctx, replace(M.BASE, ld=ld, **change), f, 1) for f in COMPARED}
        out["reset"][name] = {"ld": ld, "dev": d}
        out[f"rs_{name}"] = max(inside(v) for v in d.values())
    return out


def flips(ctx):
    """Values of the conduction number and the air-side coefficient at which a window is left."""
    def root(key, flow, quantity, limit, lo, hi, xtol):
        f = lambda v: deviations(ctx, replace(M.BASE, **{key: v}), flow, 1)[quantity] - limit
        s = checks.find_roots(f, lo, hi, n_scan=3, xtol=xtol)
        if len(s["roots"]) != 1 or s["failed"]:
            raise RuntimeError(f"{key} {flow} {quantity}: {s['message']}")
        return s["roots"][0]
    return {"f_ld_co_U": root("ld", "co", "U", 5.0, 0.006, 0.0125, 1e-6),
            "f_ld_co_dj": root("ld", "co", "dj", -10.0, 0.004, 0.006, 1e-6),
            "f_ld_counter_Tsmin": root("ld", "counter", "Tsmin", 5.0, 0.006, 0.0125, 1e-6),
            "f_aa_co_Tsmin": root("a_a", "co", "Tsmin", -5.0, 100.0, 200.0, 1e-2),
            "f_aa_co_dj": root("a_a", "co", "dj", -10.0, 200.0, 400.0, 1e-2)}


def other_law(ctx, E_o=0.0):
    """Scores of an ohmic law with a set activation energy, R_o set on the cross-flow voltage."""
    R_o = ctx.run.calibrate_R(E_o)
    cfg = replace(M.BASE, R_o=R_o, E_o=E_o)
    d = {f: deviations(ctx, cfg, f, 1) for f in M.FLOWS}
    return {"law_cfg": cfg, "law_dev": d, "k_Ro": R_o, "k_counter_U": d["counter"]["U"], "k_co_U": d["co"]["U"],
            "k_counter_dj": d["counter"]["dj"], "k_co_dj": d["co"]["dj"], "k_iso_cross": isotherm_rms(ctx, cfg, "cross", 1),
            "k_iso_co": isotherm_rms(ctx, cfg, "co", 1),
            "k_iso_counter": isotherm_rms(ctx, cfg, "counter", 1)}


def near_tie(ctx, f_r=1.0):
    """Counter- over cross-flow gradient, minus 1, on the two finest grids."""
    g = {f: ctx.run.limit(replace(M.BASE, f_r=f_r), f, 2)["grad"] for f in M.FLOWS}
    return {"tie": g, "t_ratio": g["counter"] / g["cross"] - 1}


# --------------------------------------------------------------------------- validation
def one_d(ctx, cfg_page=M.BASE, last_stretch=None):
    """Claims C17 and C18 (1-D): finite volumes on 100, 200, 400 cells against ``solve_bvp``."""
    out = {"one_d": {}}
    for f in COMPARED:
        s = [ctx.run.solution(cfg_page, f, k, dims=1) for k in (2, 3)]
        s.append(ctx.run.solution(cfg_page, f, 4, dims=1, stretch=last_stretch))
        v = [q.summary() for q in s]
        lim = M.richardson(v[1], v[2])
        key = ("bvp", f)
        if key not in ctx.run.store:
            ctx.run.store[key] = M.bvp_cell(ctx.th, M.BASE, ctx.run.solution(M.BASE, f, 4, dims=1), tol=1e-5)
        b = ctx.run.store[key]
        U = dict(zip((100, 200, 400), (q["U"] for q in v)))
        o = checks.observed_orders(U.get, (100, 200, 400))["orders"][0]
        err = [abs(q["U"] - b["U"]) for q in v]
        out["one_d"][f] = {"U": list(U.values()), "limit": lim, "bvp": b, "self": o,
                           "exact": [np.log2(err[0] / err[1]), np.log2(err[1] / err[2])]}
        out[f"c17_U_{f}"] = abs(lim["U"] / b["U"] - 1)
        out[f"c17_T_{f}"] = max(abs(lim[k] - b[k]) for k in ("Tsmax", "Tsmin"))
        out[f"c18_1d_{f}"] = o
    return out


def framed_orders(ctx, first_stretch=None):
    """Claim C18 (framed cells): self-convergence order of the voltage over the three grids."""
    out = {}
    for f in M.FLOWS:
        U = {24: ctx.run.solution(M.BASE, f, 0, stretch=first_stretch).U, 48: ctx.run.solution(M.BASE, f, 1).U,
             96: ctx.run.solution(M.BASE, f, 2).U}
        out[f"c18_{f}"] = checks.observed_orders(U.get, (24, 48, 96))["orders"][0]
    return out


def jacobian(ctx, eps=M.BASE.eps_jac):
    """Largest relative mismatch of the Jacobian with central differences, three arrangements.

    The state is away from the solution: at the solution the methane flux near the outlet is
    1e-10 of its inlet value and whole rows cancel, so a relative test there measures round-off.
    """
    worst = 0.0
    for f in M.FLOWS:
        c = M.Cell(ctx.th, replace(M.BASE, eps_jac=eps), f, 10, 6, 1)
        x = c.guess()
        u, xi = x[:-1].reshape(c.shape), np.clip(c.x_c, 0, 1)[:, None]
        u[..., 0], u[..., 1] = M.BASE.x_in[1] * (1 - 0.7 * xi), 0.03 + 0.3 * xi
        worst = max(worst, checks.check_jacobian(c.residual, x)["max_rel_error"])
    return {"j_jacobian": worst}


def check_rows(ctx, B):
    """Every row of data/check_values.csv from the page's own functions."""
    th, t1, lim, cfg = ctx.th, ctx.t1, ctx.run.limit, M.BASE
    comp = {c: {k: t1[c, k] for k in M.SPECIES} for c in ("inlet", "outlet")}
    hv = {"H2": -th.hf["H2O"], "CO": th.hf["CO"] - th.hf["CO2"], "CH4": th.hf["CH4"] - th.hf["CO2"] - 2 * th.hf["H2O"]}
    q_in = cfg.n_fuel * sum(cfg.x_in[M.SPECIES.index(k)] * v for k, v in hv.items())
    V = {"K_shift_1173": float(th.K_shift(1173.15)), "prereforming_from_CH4": B["extent"],
         "fuel_equivalents_mol_h": B["fuel"], "utilisation_faraday": B["utilisation"],
         "utilisation_outlet_row": 1 - (t1["outlet", "H2"] + t1["outlet", "CO"]) / 100 * t1["outlet", "n_fuel"] / B["fuel"],
         "air_in_lambda7_mol_h": 7 * B["fuel"] / 2 / 0.21, "air_out_faraday_mol_h": B["air_faraday"],
         "air_out_full_oxidation_mol_h": B["air_burnt"], "Rc_1000C_pO2_021": B["c4_Rc"],
         "U_standard_1273K": float(th.U_std(1273.15))}
    for c in comp:
        V[f"K_{c}_printed"] = M.quotient(comp[c])
        V[f"T_eq_{c}_K"] = M.T_equilibrium(th, V[f"K_{c}_printed"])
    V.update({f"inlet_{k}_pct": v for k, v in B["comp"].items()})
    loo, s = B["law"]["loo"], B["law"]
    V.update(law_Ro=s["R_o"], law_E_kJ_mol=s["E_o"], law_rms=s["rms"], law_max_dev=s["max_dev"], law_points=s["n"],
             law_loo_Ro_min=loo[:, 0].min(), law_loo_Ro_max=loo[:, 0].max(),
             law_loo_E_min=loo[:, 1].min(), law_loo_E_max=loo[:, 1].max())
    for y, t in ((8.6, "y8p6"), (9.6, "y9p6")):
        a = B["area"][y]
        V.update({f"ch4_fr_{t}": a["f_r"], f"ch4_label_scale_{t}": a["scale"], f"ch4_rms_{t}": a["rms"],
                  f"ch4_left_at_15mm_map_{t}": a["left"], f"ch4_rms_full_area_{t}": B["area_full"][y]["rms"]})
    V["map_max_grad_co_y7p8"], V["map_max_grad_co_y5p2"] = B["map_gradients"]
    names = {k: k for k in ("U", *TEMPS, "grad", "dj", "Tfout_K", "Tsmean")}
    free = replace(cfg, frame=False)
    for f in M.FLOWS:
        P, mid = ctx.t2[f, "P"], B["closure"][f]
        V.update({f"eff_lhv_{f}": P / q_in, f"U_from_P_{f}": P / 30.0, f"Ta_out_closing_{f}": mid[0],
                  f"Ta_out_closing_{f}_min": mid[1], f"Ta_out_closing_{f}_max": mid[2],
                  f"frozen_R_U_{f}": B["frozen"][f], f"iso_rms_{f}": B[f"c12_{f}"], f"iso_points_{f}": B["n_iso"][f]})
        V.update({f"{f}_{n}": B["cells"][f][k] for k, n in names.items()})
        for tag, change in (("fr1", dict(f_r=1.0)), ("ld0p0125", dict(ld=0.0125)), ("ld0p004", dict(ld=0.004)),
                            ("aa100_ld0p0125", dict(a_a=100.0, ld=0.0125))):
            r = lim(replace(cfg, **change), f, 2 if tag == "fr1" else 1)
            V[f"scan_{tag}_{f}_U"], V[f"scan_{tag}_{f}_Tsmin"] = r["U"], r["Tsmin"]
            if tag == "fr1":
                V[f"scan_fr1_{f}_grad"] = r["grad"]
        r, keys = ((lim(free, f), ("U", "Tsmax", "Tsmin", "grad")) if f == "cross"
                   else (B["one_d"][f]["limit"], ("U", *TEMPS, "grad", "dj")))
        V.update({f"nofr_{f}_{k}": r[k] for k in keys})
    x = B["cells"]["cross"]
    V["cross_CH4_left_15mm"] = x["CH4_15mm"]
    V.update({f"cross_outlet_{k}_pct": x[f"out_{k}"] for k in ("H2", "H2O", "CO", "CO2")})
    iso = lambda T, f: M.isothermal_voltage(th, cfg, T, f)
    V["iso_U_co_9411"], V["iso_U_counter_9830"], V["iso_U_co_9830"] = iso(941.1, "co"), iso(983.0, "counter"), iso(983.0, "co")
    V["gain_counter_minus_co_V"] = B["gain"]
    V["share_of_gain_from_mean_T"] = (V["iso_U_counter_9830"] - V["iso_U_co_9411"]) / B["gain"]
    V["const_law_R"] = B["k_Ro"]
    V.update({f"const_law_U_{f}": ctx.t2[f, "U"] + 1e-3 * B["law_dev"][f]["U"] for f in COMPARED})
    return V

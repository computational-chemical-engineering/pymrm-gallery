"""The studies of page J1.9: each takes the defect of its break-table row as an argument, so that a claim and its row call one function.

Closed-form studies (R1, R2, R3) call ``closed_form``; the finite-volume studies (R2, R3, V4) march ``model.Chromatogram`` and
compare with the exact solutions of ``closed_form``. No plotting and no data loading here.
"""
import math
import time
import warnings

import numpy as np
from scipy.interpolate import CubicSpline

import closed_form as cf
import model as M
from pymrm.checks import observed_orders

FEED = 0.05                        # c^e of Examples 2, 3 and 5 (mol/L of each solute)
FEEDV = np.full(3, FEED)
ZERO = np.zeros(3)
CE_TAU0 = FEED * cf.TAU0           # c^e tau0, the scale of the inventory residuals
SNAPS_R2 = np.linspace(2.0, 3.0, 9)          # nine snapshots of the time-averaged L1 (CHOSEN)
SMOOTH = 0.1                                 # distance from every wave edge of the "smooth" window (a break row)
SEP_TIMES = np.arange(27.0, 30.0 + 0.25, 0.5)   # the seven times of the separation root (CHOSEN)
SLOTS = {"up": "upwind", "mm": "minmod"}
HALF_MARGIN = 1.0                            # half-unit threshold of every printed-label count


def cin_const(vec):
    return lambda t, side: vec


def cin_pulse(tau0=cf.TAU0):
    """Feed for 0 < tau < tau0, pure solvent after: the step that ends at tau0 sees the feed, the next one the solvent."""
    return lambda t, side: FEEDV if (t < tau0 - 1e-12 or (side < 0 and t <= tau0 + 1e-12)) else ZERO


def restrict(c):
    """Mean of cell pairs: a fine solution on the next coarser grid."""
    return 0.5 * (c[0::2] + c[1::2])


def _margin(hu, thr=HALF_MARGIN):
    return float(np.min(np.abs(np.asarray(hu) - thr)))


# ------------------------------------------------------------------------------------------------------------------
# R1, R2, R3 closed forms
# ------------------------------------------------------------------------------------------------------------------
def f_r1(ex, printed, N=cf.NCAP, entropy="normal", recurrence_swap=False, transmission_omega="upper"):
    """R1: the map onto omega against the printed tables and figure labels (counts and second-route gaps)."""
    o = cf.r1_omega(ex, N)
    b = cf.r1_back_map(ex, N)
    s = cf.r1_states(ex, N, swap=recurrence_swap)
    g = cf.r1_fig16(printed, N, lower=transmission_omega == "lower")
    w = cf.r1_wave_types(ex, N, reverse=entropy == "reversed")
    hu16 = np.array(g["half_units"])
    return {
        "r1_omega_within": o["within"], "r1_omega_within__margin": _margin(o["hu"]), "r1_omega_total": o["nontrivial"],
        "r1_omega_distinct_within": o["distinct_within"], "r1_omega_distinct_within__margin": _margin(o["distinct_hu"]), "r1_omega_distinct_total": o["distinct_total"],
        "r1_omega_root_gap": o["root_gap"],
        "r1_back_rounds": b["rounds"], "r1_back_rounds__margin": _margin(b["hu"]), "r1_back_total": b["total"],
        "r1_states_gap": s["gap"],
        "r1_fig68_c": int(s["rows"]["R1_count_fig6_fig8_labels_printed_c"]), "r1_fig68_c__margin": _margin(s["hu_c"]),
        "r1_fig68_omega": int(s["rows"]["R1_count_fig6_fig8_labels_printed_omega"]), "r1_fig68_omega__margin": _margin(s["hu_w"]),
        "r1_fig16_within": g["within"], "r1_fig16_within__margin": _margin(hu16), "r1_fig16_total": g["total"],
        "r1_fig16_within_25": int(np.sum(hu16 <= 2.5)), "r1_fig16_within_25__margin": _margin(hu16, 2.5),
        "r1_fig16_max_half_units": g["max_half_units"], "r1_fig16_gap": g["gap"],
        "r1_wave_types": w["agree"], "r1_wave_total": w["total"],
        "_misses": o["misses"], "_hu_omega": o["hu"], "_hu16": g["half_units"], "_hu_c": s["hu_c"], "_hu_w": s["hu_w"],
    }


def f_r2x(jump="hugoniot", fan_sign=+1, ruthven_voidage=True):
    """R2 closed forms: (7.8) against (5.2), (3.19) against (7.7), Ruthven (8.15) against (3.19)."""
    r = cf.r2_exact(jump, fan_sign, ruthven_voidage)
    return {"r2_shock_gap": r["gap_shock"], "r2_fan_gap": r["gap_fan"], "r2_ruthven_gap": r["gap_ruthven"]}


def f_r3c(tau0=cf.TAU0, transmission_omega="upper", printed_length="4.7"):
    """R3 closed forms: the S(3) and S(2) paths of Example 5 and the verdicts (a) and (c)."""
    E, ode, st = cf.ex5_study(tau0, lower=transmission_omega == "lower")
    L = float(printed_length)
    half = 0.05                                       # rounding half-width of "4.7" (one unit of its last digit is 0.1)
    margin_a = abs(st["x_gamma"] - L) - half
    margin_c = min(10.0 - st["tau_alpha"], 10.0 - st["tau_beta"])
    return {
        "r3_x_gamma": st["x_gamma"], "r3_tau_gamma": st["tau_gamma"], "r3_x_alpha": st["x_alpha"], "r3_tau_alpha": st["tau_alpha"],
        "r3_x_beta": st["x_beta"], "r3_tau_beta": st["tau_beta"],
        "r3_gap_gamma": st["gap_gamma"], "r3_gap_alpha": st["gap_alpha"], "r3_gap_beta": st["gap_beta"],
        "r3_a3_inventory_gap": st["inventory_gap"],
        "r3_verdict_a": int(margin_a > 0), "r3_verdict_a__margin": abs(margin_a), "r3_verdict_a_margin": margin_a,
        "r3_verdict_c": int(margin_c > 0), "r3_verdict_c__margin": abs(margin_c), "r3_verdict_c_margin": margin_c,
        "r3_x_gamma_per_tau0": st["x_gamma"] / tau0, "r3_sample_to_bed": tau0 / st["x_gamma"],
        "r3_x_gamma_minus_x_beta": st["x_gamma"] - st["x_beta"],
        "r3_x_gamma_minus_printed": st["x_gamma"] - L,
        "r3_x_gamma_rounded_up": math.ceil(10.0 * st["x_gamma"]) / 10.0,      # a length that "is needed", rounded up to the next tenth
    }


# ------------------------------------------------------------------------------------------------------------------
# finite-volume ladders
# ------------------------------------------------------------------------------------------------------------------
def _orders(d):
    return [math.log2(a / b) if a > 0 and b > 0 else float("nan") for a, b in zip(d[:-1], d[1:])]


def riemann_ladder(kind, scheme, levels=6, n0=100, length=3.0, ncap=cf.NCAP, conservative=True, extra_diffusion=0.0, window=None):
    """Examples 2 (``kind="ex2"``) and 3 (``"ex3"``): L1 against the exact solution and successive differences.

    Time-averaged over the nine snapshots of [2, 3] (CHOSEN); the L1 is h sum_cells sum_species |c - cbar|, successive
    differences use the fine solution restricted by cell pairs. ``window="smooth"`` drops cells within 0.1 of any wave edge.
    """
    R = cf.Riemann(kind)
    cin, c0 = (FEEDV, ZERO) if kind == "ex2" else (ZERO, FEEDV)
    outs, l1, cons, resid, ns = [], [], [], [], []
    for k in range(levels):
        n = n0 * 2 ** k
        ch = M.Chromatogram(n, length, scheme=scheme, conservative=conservative, ncap=ncap, extra_diffusion=extra_diffusion)
        out = ch.run(cin_const(cin), c0, SNAPS_R2)
        edges, h = ch.x_f, ch.h
        e_tot = 0.0
        for tau in SNAPS_R2:
            mask = _mask(ch.x_c, R, tau, window)
            e_tot += h * np.sum(np.abs(out[tau] - R.cell_average(edges, tau))[mask])
        l1.append(e_tot / len(SNAPS_R2))
        outs.append(out)
        cons.append(max(float(np.max(np.abs(v))) for v in ch.balance.values()) / CE_TAU0)
        resid.append(ch.last["resid"])
        ns.append(n)
    diffs = []
    for k in range(levels - 1):
        h = length / ns[k]
        xc = 0.5 * (np.linspace(0, length, ns[k] + 1)[:-1] + np.linspace(0, length, ns[k] + 1)[1:])
        d = 0.0
        for tau in SNAPS_R2:
            mask = _mask(xc, R, tau, window)
            d += h * np.sum(np.abs(outs[k][tau] - restrict(outs[k + 1][tau]))[mask])
        diffs.append(d / len(SNAPS_R2))
    return {"ns": ns, "l1": l1, "diffs": diffs, "orders": _orders(diffs), "cons": max(cons), "resid": max(resid),
            "profile": (ch.x_c.copy(), outs[-1][3.0].copy())}


def _mask(xc, R, tau, window):
    if window != "smooth":
        return np.ones(len(xc), bool)
    xe = np.array([tau / s for s in R.edges_s])
    return np.all(np.abs(xc[:, None] - xe[None, :]) >= SMOOTH, axis=1)


def call_safe(fn, kwargs):
    """Run a study; a crash comes back as text so that one break row cannot stop the batch."""
    t0 = time.time()
    try:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ("ok", fn(**kwargs), time.time() - t0)
    except (ValueError, RuntimeError, np.linalg.LinAlgError, IndexError, KeyError, ZeroDivisionError, OverflowError, FloatingPointError) as e:
        return ("error", f"{fn.__name__}: {type(e).__name__}: {str(e)[:80]}", time.time() - t0)


def f_r2(slots=("up", "mm"), levels=6, scheme_ex3=None, schemes=None, **defects):
    """R2: both wave types, each scheme slot. ``scheme_ex3`` runs Example 3 with another scheme (a defect of the upwind slot)."""
    res, out = {}, {}
    gap_bad, gap_pairs, cons, diffmin, resid = 0, 0, 0.0, np.inf, 0.0
    for slot in slots:
        sch = (schemes or SLOTS)[slot]
        for wt, kind in (("shock", "ex2"), ("fan", "ex3")):
            use = scheme_ex3 if (kind == "ex3" and scheme_ex3 and slot == "up") else sch
            r = riemann_ladder(kind, use, levels=levels, **defects)
            res[(slot, wt)] = r
            out[f"r2_{slot}_{wt}_order"] = r["orders"][-1]
            out[f"r2_{slot}_{wt}_gap_ratio"] = r["l1"][-1] / r["diffs"][-1]
            gap_bad += sum(b >= a for a, b in zip(r["l1"][:-1], r["l1"][1:]))
            gap_pairs += len(r["l1"]) - 1
            cons, diffmin, resid = max(cons, r["cons"]), min(diffmin, r["diffs"][-1]), max(resid, r["resid"])
    out["r2_gap_nondecreasing"] = int(gap_bad)
    out["r2_conservation"] = cons
    out["r2_resolution_over_roundoff"] = diffmin / max(cons, 1e-300)
    out["r2_inversion_residual"] = resid
    if "up" in slots:
        sh, fa = res[("up", "shock")]["orders"], res[("up", "fan")]["orders"]
        out["r2_up_fan_not_below_shock"] = int(sum(f >= s for f, s in zip(fa, sh)))
        out["_up_pairs"] = len(sh)
        hs = [3.0 / n for n in res[("up", "fan")]["ns"]]
        e_h = [h * math.log(1.0 / h) for h in hs]                  # the error an h log(1/h) law would give, on the page's own ladder
        d_h = [a - b for a, b in zip(e_h[:-1], e_h[1:])]           # its successive differences, as the page forms them
        hl = _orders(d_h)
        out["_hlog_orders"] = hl
        out["r2_up_fan_below_hlog"] = int(sum(f < o for f, o in zip(fa, hl)))
    out["_ladders"] = res
    return out


def f_v5(check, ghost=True):
    """V5: the cell values of Example 2 at n = 100 on L = 3 to tau = 3 against the check values, worst relative deviation, both schemes.

    ``check`` is ``{name: value}`` of the V_ rows of the check table; ``ghost=False`` limits the first interior face without the inlet ghost cell.
    """
    worst = 0.0
    for sch in ("upwind", "minmod"):
        ch = M.Chromatogram(100, 3.0, scheme=sch, ghost=ghost)
        c = ch.run(cin_const(FEEDV), ZERO, [3.0])[3.0]
        for j in (24, 30, 41):
            for m in range(3):
                name = f"V_ex2_{sch}_n100_tau3_cell{j}_c{m + 1}"
                if name in check:
                    worst = max(worst, abs(c[j, m] / check[name] - 1.0))
        worst = max(worst, abs(ch.inventory().sum() / check[f"V_ex2_{sch}_n100_tau3_f_total"] - 1.0))
    return {"v5_check_gap": worst}


def front_half(c3, xc, h, half):
    """Last downward crossing of ``half`` by c_3, linear between cell centres (the plan's half-height locator)."""
    idx = np.nonzero((c3[:-1] >= half) & (c3[1:] < half))[0]
    if len(idx) == 0:
        raise RuntimeError("no downward crossing of the half height: the front is outside the domain")
    j = idx[-1]
    return float(xc[j] + h * (c3[j] - half) / (c3[j] - c3[j + 1]))


def ex5_ladder(scheme, levels=4, n0=200, length=6.0, ncap=cf.NCAP, conservative=True, extra_diffusion=0.0):
    """Example 5: the A3 front at tau = 10 and 27 to 30, the separation point, the A3 L1 at tau = 10, per level."""
    E = cf.Example5()
    snaps = [3.0, 10.0] + list(SEP_TIMES)
    sig_tail = E.sig_c2_tail
    halves = {t: 0.5 * E.c3_left(t) for t in [10.0] + list(SEP_TIMES)}
    fronts, seps, tseps, l1, c3s, cons, resid, ns, pts = [], [], [], [], [], [], [], [], None
    for k in range(levels):
        n = n0 * 2 ** k
        ch = M.Chromatogram(n, length, scheme=scheme, conservative=conservative, ncap=ncap, extra_diffusion=extra_diffusion)
        out = ch.run(cin_pulse(), ZERO, snaps)
        h = ch.h
        fr = {t: front_half(out[t][:, 2], ch.x_c, h, halves[t]) for t in halves}
        spl = CubicSpline(SEP_TIMES, [fr[t] for t in SEP_TIMES])
        t_sep = cf.one_root(lambda t: float(spl(t)) - (t - cf.TAU0) / sig_tail, SEP_TIMES[0], SEP_TIMES[-1], "separation point")
        fronts.append(fr[10.0])
        seps.append(float(spl(t_sep)))                # the separation position x; its time is t_sep
        tseps.append(t_sep)
        pts = fr
        l1.append(h * float(np.sum(np.abs(out[10.0][:, 2] - E.c3_cell_average(ch.x_f, 10.0)))))
        c3s.append(out[10.0][:, 2])
        cons.append(max(float(np.max(np.abs(v))) for v in ch.balance.values()) / CE_TAU0)
        resid.append(ch.last["resid"])
        ns.append(n)
    diffs = [length / ns[k] * float(np.sum(np.abs(c3s[k] - restrict(c3s[k + 1])))) for k in range(levels - 1)]
    o_sep = observed_orders(lambda n: seps[ns.index(n)], ns)
    return {"ns": ns, "seps": seps, "tseps": tseps, "front_pts": pts, "sep_orders": o_sep["orders"], "sep_richardson": 2.0 * seps[-1] - seps[-2],
            "fronts10": fronts, "l1": l1, "diffs": diffs, "l1_orders": _orders(diffs), "cons": max(cons), "resid": max(resid)}


def f_r3(slots=("up", "mm"), levels=4, schemes=None, **defects):
    """R3: separation point by the finite-volume march, verdict (b), order of the A3 L1 at tau = 10, round-off companion."""
    xg = cf.Example5().xg
    out, res = {}, {}
    cons, diffmin, resid = 0.0, np.inf, 0.0
    for slot in slots:
        r = ex5_ladder((schemes or SLOTS)[slot], levels=levels, **defects)
        res[slot] = r
        out[f"r3_{slot}_sep_gap"] = abs(r["sep_richardson"] - xg)
        out[f"r3_{slot}_sep_dist47"] = abs(r["sep_richardson"] - float(cf.PRINTED_LENGTH))
        out[f"r3_{slot}_a3_order"] = r["l1_orders"][-1]
        if slot == "up":
            out["r3_up_sep_order_min"], out["r3_up_sep_order_max"] = min(r["sep_orders"]), max(r["sep_orders"])
        cons, diffmin, resid = max(cons, r["cons"]), min(diffmin, r["diffs"][-1]), max(resid, r["resid"])
    out["r3_conservation"] = cons
    out["r3_resolution_over_roundoff"] = diffmin / max(cons, 1e-300)
    out["r3_inversion_residual"] = resid
    out["_ladders"] = res
    return out


def absorption_ladder(scheme, ns=(400, 800, 1600), length=16.0, tau=90.0, ncap=cf.NCAP, conservative=True, extra_diffusion=0.0):
    """V4: the front of the absorbed shock at tau = 90 on L = 16."""
    E = cf.Example5()
    half = 0.5 * E.c3_left(tau)
    fr = []
    for n in ns:
        ch = M.Chromatogram(n, length, scheme=scheme, conservative=conservative, ncap=ncap, extra_diffusion=extra_diffusion)
        out = ch.run(cin_pulse(), ZERO, [3.0, tau])
        fr.append(front_half(out[tau][:, 2], ch.x_c, ch.h, half))
    return {"fronts": fr, "richardson": 2.0 * fr[-1] - fr[-2], "exact": E.front(tau)}


def f_v4(slots=("up", "mm"), **defects):
    out, res = {}, {}
    for slot in slots:
        r = absorption_ladder(SLOTS[slot], **defects)
        res[slot] = r
        out[f"v4_{slot}_front_gap"] = abs(r["richardson"] - r["exact"])
    out["_ladders"] = res
    return out

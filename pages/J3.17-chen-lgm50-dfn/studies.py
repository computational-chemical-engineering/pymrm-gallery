"""The marches, ladders and scans of page J3.17 that the claims and the break table share.

Each study takes the parameter dictionary (``closed_form.parameters``) and the defect as
arguments, so a break row is one call of the same function with one argument changed.
"""

from __future__ import annotations

import time

import numpy as np
from pymrm.checks import observed_orders

import closed_form as cf
import model as M

NODES = (600.0, 1800.0, 3000.0)
GRID_NODES = tuple(300.0 * k for k in range(1, 12))      # 300, 600, ..., 3300 s
V_CUT = 2.5          # V, the experiments' lower limit (p. 4)
T_REST = 7200.0      # s, the two-hour rest (p. 4)
DT_REST = 120.0      # s, CHOSEN


def rich(coarse, fine):
    """Richardson value of a second-order quantity from two grids, h and h/2."""
    return fine + (fine - coarse) / 3.0


def shifted(claim, defect, base):
    """A claim's value moved by the effect of a defect measured on one grid."""
    return claim + (defect - base)


def discharge(P, f, crate, dt, nodes=(), ce_floor=None, t_end=None, model_kw=None, fresh=False):
    """One galvanostatic discharge at ``crate`` (1C = P["I1C"]) to 2.5 V (or ``t_end``,
    or the depletion level ``ce_floor``); returns the march dict with ``model``,
    ``I`` and ``Q`` (Ah passed, from the event or end time)."""
    m = M.DFN(P, f, **(model_kw or {}))
    I = crate * P["I1C"]
    r = m.march(I, dt, nodes=nodes, v_cut=V_CUT, ce_floor=ce_floor, t_end=t_end, fresh=fresh)
    r["model"], r["I"] = m, I
    r["Q"] = I * P["area"] * r["t_end"] / 3600.0
    return r


def rest(r, duration=T_REST, dt=DT_REST):
    """Rest at zero current from the end state of discharge ``r``; the voltage at the end."""
    m = r["model"]
    rr = m.march(0.0, dt, y0=r["y"], t_end=duration)
    return m.voltage(rr["y"], 0.0)


def companions(r):
    """Round-off companions of a discharge: salt, and lithium per electrode against the
    charge passed, as relative deviations."""
    m, y = r["model"], r["y"]
    y0 = m.initial()
    q = r["I"] * r["t_end"] / M.F_CONST
    return {"salt": m.salt(y) / m.salt(y0) - 1.0,
            "li_n": (m.lithium(y0, "n") - m.lithium(y, "n")) / q - 1.0,
            "li_p": (m.lithium(y, "p") - m.lithium(y0, "p")) / q - 1.0}


def ladder_1c(P, fs=(1, 2, 4), dt=2.5, model_kw=None, rest_f=None):
    """The 1C discharge on the grid ladder ``fs`` at time step ``dt``.

    Returns per f the voltages at :data:`NODES` and :data:`GRID_NODES`, t_cut, the
    smallest c_e at 1800 s and at the cut-off (both at the positive collector cell,
    checked), the smallest c_e over all step ends, the companions and the run time;
    the Richardson values of the two finest levels and the observed orders.
    """
    out = {"by_f": {}, "fs": fs}
    for f in fs:
        t0 = time.perf_counter()
        r = discharge(P, f, 1.0, dt, nodes=tuple(sorted(set(NODES + GRID_NODES))), model_kw=model_kw)
        m = r["model"]
        ce_cut = m.fields(r["y"])[0]
        d = {"V": np.array([m.voltage(r["nodes"][t], r["I"]) for t in NODES]),
             "Vgrid": np.array([m.voltage(r["nodes"][t], r["I"]) for t in GRID_NODES]),
             "t_cut": r["t_event"], "Q": r["Q"], "ce1800": m.ce_min(r["nodes"][1800.0]),
             "ce_cut": float(ce_cut.min()), "at_collector": bool(np.argmin(ce_cut) == m.nx - 1),
             "ce_trace_min": float(r["ce_min"].min()), "comp": companions(r), "steps": r["steps"],
             "n_fact": m.n_fact, "seconds": time.perf_counter() - t0}
        if f == rest_f:
            d["run"] = r
        out["by_f"][f] = d
    b = out["by_f"]
    vec = lambda f: np.concatenate([b[f]["V"], [b[f]["t_cut"], b[f]["ce1800"], b[f]["ce_cut"]]])
    if len(fs) >= 2:
        out["rich"] = rich(vec(fs[-2]), vec(fs[-1]))
        out["rich_grid"] = rich(b[fs[-2]]["Vgrid"], b[fs[-1]]["Vgrid"])
    out["names"] = ["V600", "V1800", "V3000", "t_cut", "ce1800", "ce_cut"]
    if len(fs) >= 3:      # observed orders per quantity, from successive differences
        out["orders"] = {nm: np.asarray(observed_orders(lambda f, i=i: vec(f)[i], fs)["orders"])
                         for i, nm in enumerate(out["names"])}
    return out


def event_ladder(P, crate, fs=(1, 2, 4), dt=None, ce_floor=None, keep_f=None):
    """Event time (2.5 V cut-off or depletion at ``ce_floor``) on the grid ladder; the
    Richardson value of the two finest levels. ``keep_f`` keeps that level's run."""
    dt = 10.0 / crate if dt is None else dt
    out = {"t": {}, "event": {}, "ce_end": {}}
    for f in fs:
        r = discharge(P, f, crate, dt, ce_floor=ce_floor)
        out["t"][f], out["event"][f] = r["t_end"], r["event"]
        out["ce_end"][f] = r["model"].ce_min(r["y"])
        if f == keep_f:
            out["run"] = r
    if len(fs) >= 2:
        out["rich"] = rich(out["t"][fs[-2]], out["t"][fs[-1]])
        out["rich_ce"] = rich(out["ce_end"][fs[-2]], out["ce_end"][fs[-1]])
    return out


def time_ladder(P, dts=(40.0, 20.0, 10.0, 5.0), f=2, t_end=3000.0, scheme="BDF2"):
    """V(600) and V(3000) at f on the time-step ladder ``dts``; observed orders."""
    vals = {}
    for dt in dts:
        r = discharge(P, f, 1.0, dt, nodes=(600.0, 3000.0), t_end=t_end, model_kw={"scheme": scheme})
        m = r["model"]
        vals[dt] = np.array([m.voltage(r["nodes"][600.0], r["I"]), m.voltage(r["nodes"][3000.0], r["I"])])
    ns = [int(round(t_end / dt)) for dt in dts]
    lookup = dict(zip(ns, dts))
    orders = np.array([observed_orders(lambda n, i=i: vals[lookup[n]][i], ns)["orders"] for i in range(2)])
    return {"values": vals, "orders": orders}      # rows: V(600), V(3000); columns: successive triples


def step_end_edges(runs, coarse=2, dt=10.0, t_lo=300.0, t_hi=3300.0):
    """Largest |V(coarse) - V_Richardson| (V) at the step ends before ``t_lo`` and after ``t_hi``.

    ``runs`` maps f to a discharge on the step ``dt``; the Richardson value is formed from
    f = 2 and 4 at every step end below the earliest cut-off of the grids involved. Returns (start, end)."""
    t_end = min(runs[f]["t_end"] for f in {coarse, 2, 4})
    ts = [dt * k for k in range(1, int(np.floor((t_end - 1e-9) / dt)) + 1)]

    def at(f, t):
        i = int(np.argmin(np.abs(np.asarray(runs[f]["t"]) - t)))
        assert abs(runs[f]["t"][i] - t) < 1e-6, (f, t)
        return runs[f]["V"][i]

    err = {t: abs(at(coarse, t) - (at(4, t) + (at(4, t) - at(2, t)) / 3.0)) for t in ts}
    return max(e for t, e in err.items() if t < t_lo), max(e for t, e in err.items() if t > t_hi)


def step_pair(P, crate, key, f=2, dt=None, step=0.1):
    """The two discharges to 2.5 V with +``step`` and -``step`` in ln p, every other
    parameter fixed and the coupled model re-solved; ``key="b"`` scales all three
    Bruggeman exponents together."""
    dt = 20.0 / crate if dt is None else dt
    runs = []
    for sgn in (1.0, -1.0):
        fct = np.exp(step * sgn)
        Q = dict(P)
        if key == "b":
            Q.update(b_n=P["b_n"] * fct, b_s=P["b_s"] * fct, b_p=P["b_p"] * fct)
        else:
            Q[key] = P[key] * fct
        runs.append(discharge(Q, f, crate, dt))
    return runs


def capacity_response(runs, step=0.1):
    """S = dln Q_cut / dln p by central differences from the runs of :func:`step_pair`."""
    return (np.log(runs[0]["Q"]) - np.log(runs[1]["Q"])) / (2 * step)


def voltage_response(runs, crate, step=0.1):
    """Root mean square of dV/dln p (V) at equal times, by central differences from the
    runs of :func:`step_pair`, over 60 to 3300 s at 1C and the same share of the charge
    at other rates."""
    t = np.arange(60.0, 3301.0, 20.0) / crate
    v = [np.interp(t, r["t"], r["V"]) for r in runs]
    return float(np.sqrt(np.mean(((v[0] - v[1]) / (2 * step)) ** 2)))


def sensitivity(P, crate, key, f=2, dt=None, step=0.1):
    """:func:`capacity_response` of the discharges of :func:`step_pair`."""
    return capacity_response(step_pair(P, crate, key, f, dt, step), step)


def lowrate(P, crates=(0.05, 0.025, 0.0125), f=2, ocv_offset=0.0, run_as=None):
    """Mean of V_ocv(Q) - V(Q) over Q = 1, 1.25, ..., 4 Ah at low rates (nodes every
    0.25 Ah, four steps between nodes); ``ocv_offset`` (V) is added to the OCV path
    only (defect injection of the closed-form route); ``run_as`` maps a nominal rate
    to the rate actually run (defect injection: a wrong current in one run)."""
    qs = np.arange(1.0, 4.0001, 0.25)
    gaps, qcut = {}, {}
    for c in crates:
        c_run = (run_as or {}).get(c, c)
        I_A = c_run * P["I1C"] * P["area"]
        tq = tuple(q * 3600.0 / I_A for q in qs)
        r = discharge(P, f, c_run, (tq[1] - tq[0]) / 4, nodes=tq)
        m = r["model"]
        g = [cf.ocv_path(P, q) + ocv_offset - m.voltage(r["nodes"][t], r["I"]) for q, t in zip(qs, tq)]
        gaps[c], qcut[c] = float(np.mean(g)), r["Q"]
    ns = [int(round(1.0 / c)) for c in crates]
    look = dict(zip(ns, crates))
    # the gap is O(I): with n = 1/C the "resolution" doubles and the gap halves (order 1)
    orders = observed_orders(lambda n: gaps[look[n]], ns)["orders"]
    g_lim = 2.0 * gaps[crates[-1]] - gaps[crates[-2]]      # first-order Richardson to I = 0
    return {"gaps": gaps, "orders": orders, "limit": g_lim, "Q_cut": qcut}


def with_electrolyte(P, c_dm3, d, scale=1.0, tplus=None, tail="end"):
    """``P`` with ``d_e`` through the measured points (``c_dm3`` in mol/dm3, ``d`` in m2/s,
    readings times ``scale``, continued outside their range as ``tail``) and, when given,
    the transport number ``tplus``."""
    Q = dict(P, d_e=cf.tabulated_de(c_dm3, d, scale, tail))
    if tplus is not None:
        Q["tplus"] = tplus
    return Q


def apparent_depletion(P, c_dm3, d, scale=1.0, tplus=None, fs=(2, 4), dt=10.0, ce_floor=10.0, keep_f=None, tail="end"):
    """Depletion time at 1C of ``P`` with the electrolyte diffusivity taken through the
    points ``d`` (and the transport number ``tplus``, when given): the event ladder
    on the grids ``fs`` and its Richardson value, at the step ``dt``."""
    return event_ladder(with_electrolyte(P, c_dm3, d, scale, tplus, tail), 1.0, fs=fs, dt=dt, ce_floor=ce_floor, keep_f=keep_f)


def apparent_ratio(P, c_dm3, d, scale=1.0, c=1000.0):
    """The tabulated diffusivity over the polynomial ``P["d_e"]`` at ``c`` (mol/m3)."""
    return float(cf.tabulated_de(c_dm3, d, scale)(c, P) / P["d_e"](c, P))


def ranking_1c(P, c_dm3, d, Dsn, scale=1.0):
    """S(D_s,n) / S(D_s,p) at 1C (:func:`sensitivity`) with the electrolyte diffusivity
    taken through the points ``d`` and the negative diffusivity ``Dsn``."""
    Q = with_electrolyte(dict(P, Dsn=Dsn), c_dm3, d, scale)
    return sensitivity(Q, 1.0, "Dsn") / sensitivity(Q, 1.0, "Dsp")

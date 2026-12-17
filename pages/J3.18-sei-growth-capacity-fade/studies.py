"""Ladders and Richardson values of the moving-boundary solves that the claims and the break rows share.

A study is one call with the defect as an argument, so a check and its break row run the same code.
Richardson (N4): every quoted value is extrapolated in the cell width and in the time step (both
order 2) from the base run N = 40, m = 16 (m steps per tenth of a decade of t^):
    q* = q(40, 16) - (4/3) [q(40, 16) - q(80, 16)] - (4/3) [q(40, 16) - q(40, 32)],
and its spread is the difference from the same formula on the coarser pairs (20, 16) and (40, 8).
"""

from __future__ import annotations

import math

import numpy as np
from pymrm.checks import observed_orders

import closed_form as cf
from model import SEILayer, SimilarityBVP

NS = (10, 20, 40, 80)      # grid ladder at m = 16 (V1)
MS = (4, 8, 16, 32)        # time ladder at N = 40 (V2)
PLANAR_TARGETS = tuple(float(t) for t in cf.T_GRID) + (1e6, 4e6)
YEAR_HAT = cf.YEAR / (2 * 3600.0)       # t^ of one year at t_c = 1 h (t^ = t / (2 t_c))
G_YEARS = (1, 3, 10)


def runs(eps, targets, levels, **kw):
    """One march per (n, m) level; returns {(n, m): march result}."""
    return {(n, m): SEILayer(eps, n=n, **kw).march(targets, m=m) for n, m in levels}


def richardson(R, key="s", base=(40, 16)):
    """Richardson value of R[...][key] at every target and its spread (see the module docstring)."""
    n, m = base
    q0 = R[(n, m)][key]
    fine = q0 - 4 / 3 * (q0 - R[(2 * n, m)][key]) - 4 / 3 * (q0 - R[(n, 2 * m)][key])
    coarse = q0 - 1 / 3 * (R[(n // 2, m)][key] - q0) - 1 / 3 * (R[(n, m // 2)][key] - q0)
    return fine, np.abs(fine - coarse)


def levels(full=True, ns=NS, ms=MS):
    """The (n, m) runs of a full study (both ladders) or of a short one (the four Richardson runs plus the base's
    two coarser partners)."""
    if full:
        return sorted(set([(n, 16) for n in ns] + [(40, m) for m in ms]))
    return [(20, 16), (40, 8), (40, 16), (80, 16), (40, 32)]


def orders(R, idx, key="s"):
    """Observed orders of the values at the target indices ``idx`` (largest difference over them, as
    observed_orders takes it): grid ladder (m = 16) and time ladder (N = 40); nan where a ladder is absent."""
    out = []
    for lad in ([(n, 16) for n in NS if (n, 16) in R], [(40, m) for m in MS if (40, m) in R]):
        if len(lad) < 3:
            out.append(np.full(2, np.nan))
            continue
        res = {k[0] if lad[0][1] == lad[-1][1] else k[1]: R[k][key][idx] for k in lad}
        out.append(np.asarray(observed_orders(lambda v: res[v], sorted(res))["orders"]))
    return out[0], out[1]


def planar(eps, full=True, extra_targets=(), lv=None, **kw):
    """The planar transient at eps on PLANAR_TARGETS (plus ``extra_targets``); keyword arguments are the
    SEILayer options (defects). Returns the Richardson s^ and vol, the gap to eq. [3] on T_GRID, its maximum
    over T_GRID, the gap to the C4 perturbation, the large-t slope against eq. 23, orders and companions."""
    targets = tuple(sorted(set(PLANAR_TARGETS) | set(float(t) for t in extra_targets)))
    R = runs(eps, targets, levels(full) if lv is None else lv, **kw)
    t = next(iter(R.values()))["t"]
    idx = [int(np.where(t == tt)[0][0]) for tt in (1.0, 10.0, 1000.0)]
    if lv is not None:                                        # a ladder only (break rows of the orders)
        og, ot = orders(R, idx)
        return {"orders_grid": og, "orders_time": ot, "runs": R}
    s, spread = richardson(R)
    vol, _ = richardson(R, "vol")
    grid = np.isin(t, cf.T_GRID)
    gap = s / cf.s_eq3(t) - 1
    sp = cf.s_pert(eps, t[grid])                              # C4 with the filling term, whatever the defect
    gpert = sp / cf.s_eq3(t[grid]) - 1
    i = int(np.argmax(np.abs(gap[grid])))
    i6, i4 = int(np.where(t == 1e6)[0][0]), int(np.where(t == 4e6)[0][0])
    slope = (s[i4] - s[i6]) / (math.sqrt(4e6) - math.sqrt(1e6))
    out = {"t": t, "s": s, "spread": spread, "vol": vol, "gap": gap, "grid": grid, "gap_pert": gpert,
           "maxgap": float(np.abs(gap[grid])[i]), "maxgap_t": float(t[grid][i]),
           "route_gap": float(np.max(np.abs(gap[grid] - gpert))), "slope": slope,
           "slope_over_eq23": slope / (2 * cf.lam_eq23(eps) / math.sqrt(eps)) - 1,
           "balance": max(r["balance"] for r in R.values()), "quadrature": max(r["quadrature"] for r in R.values()),
           "runs": R, "steps": sum(r["steps"] for r in R.values())}
    if full:
        out["orders_grid"], out["orders_time"] = orders(R, idx)
        out["finest_diff"] = min(float(np.min(np.abs(R[(40, 16)]["s"][idx] - R[(80, 16)]["s"][idx]) / R[(80, 16)]["s"][idx])),
                                 float(np.min(np.abs(R[(40, 16)]["s"][idx] - R[(40, 32)]["s"][idx]) / R[(40, 32)]["s"][idx])))
    return out


def excess_over_planar(vol, targets, planar_ref, Rhat):
    """Lithium-loss excess vol / vol_planar - 1 at the G points (both Richardson values) and u = s_eq3 / R^."""
    tp = planar_ref["t"]
    jp = [int(np.argmin(np.abs(tp - tt))) for tt in targets]
    if not np.allclose(tp[jp], targets, rtol=1e-14, atol=0):
        raise ValueError("planar reference lacks the G points")
    return vol / planar_ref["vol"][jp] - 1, cf.s_eq3(np.array(targets)) / Rhat


def sphere(eps, Rhat, full=True, planar_ref=None, years=G_YEARS, **kw):
    """The spherical shell (nu = 2 unless ``nu`` is passed) at radius R^ on the G points. The lithium-loss
    excess is vol(sphere) / vol(planar) - 1, both Richardson values; ``planar_ref`` is the planar study at
    the same eps whose targets include the G points."""
    kw = {"nu": 2, **kw}
    targets = tuple(y * YEAR_HAT for y in years)
    R = runs(eps, targets, levels(full), Rhat=Rhat, **kw)
    s, spread = richardson(R)
    vol, vspread = richardson(R, "vol")
    excess, u = excess_over_planar(vol, targets, planar_ref, Rhat)
    out = {"t": np.array(targets), "s": s, "spread": spread, "vol": vol, "excess": excess, "u": u,
           "excess_over_2u3": excess / (2 * u / 3),
           "balance": max(r["balance"] for r in R.values()), "quadrature": max(r["quadrature"] for r in R.values()),
           "runs": R, "steps": sum(r["steps"] for r in R.values())}
    if full:
        out["orders_grid"], out["orders_time"] = orders(R, [len(targets) - 1])
    return out


def bvp_lambda(eps, ns=(20, 40, 80, 160), **kw):
    """lambda from the similarity BVP on a grid ladder: values, orders and the Richardson value
    (observed_orders' extrapolation from the finest triple)."""
    r = observed_orders(lambda n: SimilarityBVP(n, **kw).growth_constant(eps), list(ns))
    return {"values": np.asarray(r["values"]), "orders": np.asarray(r["orders"]), "rich": float(r["extrapolated"]),
            "rel_to_eq23": float(r["extrapolated"]) / cf.lam_eq23(eps) - 1}

"""Studies of the I1.7 page: each function takes the parameter dictionary and the defect arguments of its break rows.

The defects enter through call arguments (never by editing a result): ``bc_average``, ``half_reaction``,
``x_scheme``, ``h_defect``, ``convection``, ``end_bc``, ``outlet_face``, ``dt_defect``, ``css_tol``,
``bisection_tol``, ``tauc``/``dTad`` inside ``p`` and ``fold_from``/``lam_in_eq22`` in the closed forms. No plotting.
"""
from __future__ import annotations

import numpy as np
from pymrm import NewtonBreakdown
from pymrm.checks import find_roots, observed_orders

import closed_form as cf
from model import Relaxed, StepFailed, SwitchedBed, fold_point, profile_max, scurve

INIT = {"upper": 760.0, "middle": 640.0, "lower": 473.15}   # constant initial temperatures (K), CHOSEN, for the three states


def relaxed_state(p, n, which="upper", tol=1e-9, **dk):
    """Relaxed state from a constant initial profile: dict ``T, Xf, Xb, xc, Tmax, xout, rel`` (``Tmax`` by spline root)."""
    rel = Relaxed(p, n, tol=tol, **dk)
    T, Xf, Xb, xc = rel.solve(np.full(n, INIT[which]))
    return dict(T=T, Xf=Xf, Xb=Xb, xc=xc, Tmax=profile_max(xc, T)[1], xout=float(Xf[-1]), rel=rel, residual=float(np.max(np.abs(rel.residual(rel.z, p["tauc"])[0]))))


def relaxed_ladder(p, which, quantity, ns=(50, 100, 200, 400), **dk):
    """``observed_orders`` of ``Tmax`` or ``xout`` of one relaxed state over the grids ``ns``."""
    return observed_orders(lambda n: relaxed_state(p, n, which, **dk)[quantity], ns)


def interior_identity(p, n, seed=0):
    """V2: interior rows of the cycle average of the switched heat residual against the relaxed residual.

    The switched residual of the forward half and the mirror image of the backward half (each with its own
    conversion) are averaged; rows ``1..n-2`` do not see the end closures. Returns the largest relative difference.
    """
    rng = np.random.default_rng(seed)
    rel = Relaxed(p, n)
    sw = SwitchedBed(p, n)
    T = 600.0 + 100.0 * rng.random(n)
    Xf = np.sort(rng.random(n + 1))
    Xb = np.sort(rng.random(n + 1))[::-1].copy()
    z = np.r_[T, Xf, Xb]
    gT = rel.residual(z, p["tauc"])[0][:n]

    def fwd(Tv, Xv):     # the steady forward heat residual of the switched bed: A T + b - dTad Dx X
        return sw.A @ Tv + sw.b - p["dTad"] * (sw.Dx @ Xv)

    avg = 0.5 * (fwd(T, Xf) + fwd(T[::-1], Xb[::-1])[::-1])
    i = slice(1, n - 1)
    return float(np.max(np.abs(gT[i] - avg[i])) / np.max(np.abs(gT[i])))


# ------------------------------------------------------------------------------------------------- the switched bed
def lit(c, p):
    """Lit: the profile at the reversal reaches ``Tinp + dTad`` and the Floquet multiplier is inside the unit circle."""
    return c["Tmax"] - p["Tinp"] >= p["dTad"] and abs(c["mu"]) < 1.0


class Sweep:
    """Cyclic steady states on one grid by continuation in ``H``: the nearest stored ``H`` starts each solve."""

    def __init__(self, p, n, T_start, css_tol=1e-9, maxfev=14, N=None, **bedkw):
        self.p, self.n, self.css_tol, self.maxfev, self.N = p, n, css_tol, maxfev, N
        self.bed = SwitchedBed(p, n, **bedkw)
        self.cache = {}
        self.start = {0.0: np.asarray(T_start, float)}
        self.xc = self.bed.xc

    def at(self, H):
        """CSS at ``H`` (dict with ``Tmax``, ``mu``, ...) or ``None`` when Newton shooting finds none."""
        key = round(float(H), 9)
        if key not in self.cache:
            H0 = min(self.start, key=lambda h: abs(h - H))
            try:
                c = self.bed.css(H, self.start[H0], N=self.N, tol=self.css_tol, maxfev=self.maxfev)
                c["Tmax"] = profile_max(self.xc, c["T0"])[1]
                self.start[key] = c["T0"]
                self.cache[key] = c
            except (StepFailed, RuntimeError, NewtonBreakdown):
                self.cache[key] = None
        return self.cache[key]

    def is_lit(self, H):
        c = self.at(H)
        return c is not None and lit(c, self.p)

    def tmax(self, H):
        c = self.at(H)
        if c is None or not lit(c, self.p):
            raise RuntimeError(f"no lit cyclic steady state at H = {H:g}")
        return c["Tmax"]


def h_x(sw, Tmax_R, band, lo=0.4, hi=1.1):
    """``H_x``: the root of ``Tmax_R - Tmax_CSS(H) - band`` by ``find_roots``; raises unless exactly one root."""
    res = find_roots(lambda H: Tmax_R - sw.tmax(H) - band, lo, hi, n_scan=8, xtol=1e-6)
    if len(res["roots"]) != 1 or res["failed"]:
        raise RuntimeError(f"h_x: roots {res['roots']}, failed {res['failed']}")
    return res["roots"][0]


def h_ext(sw, H_lit=1.1, step=0.1, tol=1e-3, floquet_offsets=(0.06, 0.04, 0.02), cap=4.0):
    """``H_ext`` two ways: the bracket of a bisection (lit / out) and the root of ``(1 - mu)^2`` linear in ``H``.

    Returns ``dict(lo, hi, bisect, floquet, mus)``; ``bisect`` is the bracket midpoint (half-width ``<= tol/2``).
    """
    lo, hi = H_lit, H_lit + step
    if not sw.is_lit(lo):
        raise RuntimeError("h_ext: the starting H is not lit")
    while sw.is_lit(hi):
        lo, hi = hi, hi + step
        if hi > cap:
            raise RuntimeError("h_ext: still lit at the cap")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if sw.is_lit(mid) else (lo, mid)
    Hs = np.array([lo - o for o in floquet_offsets])
    mus = np.array([sw.at(H)["mu"].real for H in Hs])
    a, b = np.polyfit(Hs, (1.0 - mus) ** 2, 1)
    return dict(lo=lo, hi=hi, bisect=0.5 * (lo + hi), floquet=-b / a, mus=mus, Hs=Hs)


def deficit(c, p):
    """Cycle-mean bed-end temperature minus ``Tinp + dTad x_out`` (K): the bed end temperature the balance fixes."""
    return 0.5 * (c["Tleft"] + c["Tright"]) - (p["Tinp"] + p["dTad"] * c["xout"])


def balance_resid(c, p):
    """Cycle balance (6) from face values: ``Tbar_out - Tinp - dTad xbar`` (K)."""
    return c["Tout"] - p["Tinp"] - p["dTad"] * c["xout"]


def css_at(p, n, H, T_init, N=None, tol=1e-9, **bedkw):
    """One CSS from ``T_init``; adds ``Tmax`` (spline root at the reversal) to the dict."""
    bed = SwitchedBed(p, n, **bedkw)
    c = bed.css(H, T_init, N=N, tol=tol)
    c["Tmax"] = profile_max(bed.xc, c["T0"])[1]
    c["bed"] = bed
    return c

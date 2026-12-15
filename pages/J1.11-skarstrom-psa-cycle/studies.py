"""Studies of page J1.11 that claims and break rows both call (the defect is a call argument).

Each function takes the dictionary ``P`` of the page's constants. No plotting, no data loading.
"""
from __future__ import annotations

import math

import numpy as np
from pymrm.checks import find_roots, observed_orders

from closed_form import gcrit_vol, phi_eq
from model import Bed, exact_drift_fn

__all__ = ["one_root", "root_exact", "root_be", "ladder", "phi_css", "target", "nt_of", "slope_identity", "balance",
           "TARGET"]

TARGET = 1.0 / 4000.0      # Skarstrom's drier: 4000 ppm in, about one mol part per million out (cols. 8, 9)


def nt_of(n):
    """Backward-Euler steps in the feed step on ``n`` cells: ``544 n / 100`` (a multiple of 4)."""
    return 544 * n // 100


def one_root(f, lo, hi, what, n_scan=8, xtol=1e-12):
    """The single root of ``f`` on ``[lo, hi]``; raises unless the scan finds exactly one."""
    res = find_roots(f, lo, hi, n_scan=n_scan, xtol=xtol)
    if len(res["roots"]) != 1 or res["failed"]:
        raise RuntimeError(f"{what}: {len(res['roots'])} roots, failed {res['failed']}: {res['message']}")
    return res["roots"][0]


def root_exact(P, n, with_leak=False, **bed_kw):
    """Root of the drift ``d(gamma)`` of the equilibrium bed, exact in time, on ``n`` cells (G4, G11)."""
    f = exact_drift_fn(P, n, **bed_kw)
    root = one_root(lambda g: f(g)[0], 0.5, 2.5, f"drift root, n = {n}", n_scan=6)
    return (root, f(root)[1]) if with_leak else root


def root_be(P, n, Nt, **bed_kw):
    """Root of the drift with backward Euler in time (``Nt`` steps in the feed step)."""
    bed = Bed(P, n, Nt, 1.0, equilibrium=True, **bed_kw)

    def d(g):
        bed.set_gamma(g)
        return bed.drift()[0]
    return one_root(d, 0.5, 2.5, f"BE drift root, n = {n}, Nt = {Nt}", n_scan=6)


def ladder(solve, ns):
    """Observed orders and the order-1 Richardson value of ``solve(n)`` on the levels ``ns``.

    Returns
    -------
    dict
        ``values``, ``orders`` (from :func:`pymrm.checks.observed_orders`) and ``rich1``, the first-order
        extrapolation ``2 q_n - q_{n/2}`` of the two finest levels.
    """
    out = observed_orders(solve, ns)
    v = out["values"]
    return {"values": np.asarray(v, dtype=float), "orders": np.asarray(out["orders"], dtype=float),
            "rich1": 2.0 * float(v[-1]) - float(v[-2]), "extrapolated": out["extrapolated"]}


def phi_css(P, gamma, n, *, equilibrium=True, coupled=False, P_bed=None, krylov=1e-12, **bed_kw):
    """Product purity at the cyclic steady state on ``n`` cells (GMRES; ``Nt = 544 n / 100``).

    ``P_bed`` is a different set of constants for the bed than for the caller's ``gamma`` (a misread constant).
    """
    bed = Bed(P if P_bed is None else P_bed, n, nt_of(n), gamma, equilibrium=equilibrium, coupled=coupled, **bed_kw)
    return bed.css(tol_krylov=krylov, tol_state=1e-10 if krylov <= 1e-10 else 1e-2)[1]


_CACHE = {}


def target(P, n, coupled, lo=1.15, hi=1.5, n_scan=5, **bed_kw):
    """Purge ratio at which the finite-rate cyclic steady state gives ``phi = 1/4000`` (G13), a root of ``log(4000 phi)``."""
    key = (tuple(sorted(P.items())), n, coupled, lo, hi, n_scan, tuple(sorted(bed_kw.items())))
    if key not in _CACHE:
        bed = Bed(P, n, nt_of(n), 1.3, coupled=coupled, **bed_kw)

        def f(g):
            bed.set_gamma(g)
            return math.log(bed.css()[1] / TARGET)
        _CACHE[key] = one_root(f, lo, hi, f"purge target, n = {n}, coupled = {coupled}", n_scan=n_scan, xtol=1e-9)
    return _CACHE[key]


def slope_identity(P, n=400, **bed_kw):
    """Relative residual of ``d(gamma_c) - d(0) = -beta' theta_F gamma_c`` for the backward-Euler equilibrium bed (G11)."""
    bed = Bed(P, n, nt_of(n), 0.0, equilibrium=True, **bed_kw)
    d0 = bed.drift()[0]
    gc = gcrit_vol(P)
    bed.set_gamma(gc)
    d1 = bed.drift()[0]
    slope = -bed.thetaF / (1.0 + bed.kap)
    return abs((d1 - d0 - slope * gc) / (slope * gc))


def balance(P, n, gamma, *, equilibrium, **bed_kw):
    """Relative closure of the trace balance over one cyclic-steady-state cycle (clean purge).

    Fed (pressurisation plus feed) minus out (product, blowdown, purge exhaust), over fed; every flux from the face
    values of the step's own boundary dictionaries, the inventory change at the cyclic steady state being zero.
    """
    bed = Bed(P, n, nt_of(n), gamma, equilibrium=equilibrium, **bed_kw)
    info = bed.css(record=True)[2]
    fed = info["in_press"] + info["in_feed"]
    out = info["out_prod"] + info["out_blow"] + info["out_purge"]
    return abs(fed - out) / fed

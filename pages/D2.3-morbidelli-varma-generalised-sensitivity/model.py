"""Morbidelli and Varma (1982, 1988): generalised parametric sensitivity and runaway.

Model code of gallery page D2.3. The cooled plug-flow tube (equivalently the
Semenov batch with reactant consumption) in the dimensionless groups of the
1988 paper: heat of reaction ``B``, Semenov number ``psi``, ``eps = R T_a/E``,
order ``n`` and inlet excess temperature ``thi``. Everything is dimensionless.

Contents
--------
Rate
    The model's rate law and the readings the page's break table varies.
hot_spot
    Hot spot of the tube and its five theta-form sensitivities, marched in
    conversion with an event at the hot spot (``solve_ivp`` DOP853).
t_sens
    The 1988 objective sensitivities s* = dT*/dphi and S* = d ln T*/d ln phi
    for phi in (psi0, B0, T^i, eps, n), by the chain rule (eps > 0) or its
    eps -> 0 limit.
tform_forward, tform_adjoint
    The paper's own routes in T-form: the forward sensitivity equations
    (eq. 16 with Table 1) and the adjoint (eqs. 30 to 33).
objectives, crit_row, band
    The ten objectives, the critical psi (maximum over psi) or B (maximum over
    B) of a table row as roots of a Richardson central difference, and the band
    of a flat maximum.
ae_closed, ae_alpha_c, ae_psi_c, ae_direct, quartic_theta_bar
    The Adler-Enig criterion: the 1982 single back-integration and the direct
    route through the second derivative of the profile.
GeneralTube, tube_hot_spot
    The tube as a pymrm model (upwind convection, ``construct_div``, source by
    ``NumJac``, ``pymrm.newton``) with the discrete forward and adjoint
    sensitivities of the hot spot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import splu
from scipy.special import ai_zeros

from pymrm import NumJac, construct_convflux_upwind, construct_div, newton

__all__ = ["Rate", "RATE", "PHI", "hot_spot", "t_sens", "to_t", "tform_forward", "tform_adjoint",
           "objectives", "crit_row", "t4_row", "band", "ae_closed", "ae_alpha_c", "ae_psi_c", "ae_direct",
           "quartic_theta_bar", "theta_pm", "eq10_theta_m", "h_of", "eq11_psi_c",
           "airy_constant", "GeneralTube", "tube_hot_spot"]

#: The five perturbed inputs, in the order of the 1988 tables.
PHI = ("psi0", "B0", "Ti", "eps", "n")


@dataclass(frozen=True)
class Rate:
    """Rate law and readings of the 1988 paper; the defaults are the model.

    Parameters
    ----------
    exp_only : bool
        ``h = exp(theta)`` whatever ``eps`` (a defect).
    norm_theta : bool
        Normalise S* by theta* instead of T* (misprint reading M2, a defect).
    eps_fixed_bpsi : bool
        Differentiate in eps at fixed B and psi instead of fixed B0, psi0, T^i
        (reading M4, a defect).
    signed : bool
        Maximise the signed S*, not its magnitude (reading M5, a defect).
    eq4_cool : float
        Factor on the cooling term of the T-form routes: ``1`` is eq. 4 read with
        ``1/psi``; ``1/eps`` is eq. 4 as printed, ``1/psi0`` (misprint M1).
    fb_drop_one : bool
        Drop the 1 of ``F_B = 1 - q/psi`` and double ``F_psi`` in the march's
        sensitivity equations (a defect of that route only).
    """
    exp_only: bool = False
    norm_theta: bool = False
    eps_fixed_bpsi: bool = False
    signed: bool = False
    eq4_cool: float = 1.0
    fb_drop_one: bool = False


RATE = Rate()


def h_of(theta, eps, rate=RATE):
    """Arrhenius factor ``h = exp[theta/(1 + eps theta)]``."""
    if rate.exp_only:
        return np.exp(theta)
    return np.exp(theta / (1.0 + eps * theta))


def hot_spot(B, psi, eps, n=1.0, thi=0.0, rtol=1e-12, rate=RATE, dense=False):
    """Hot spot of the tube and its theta-form sensitivities.

    ``dtheta/dz = F = B - (B/psi) theta exp(-theta/a)/(1 - z)^n``, ``a = 1 + eps
    theta``, ``theta(0) = thi``, with ``z`` the conversion; ``s_p = dtheta/dp``
    obeys ``ds_p/dz = F_theta s_p + F_p`` for ``p`` in (B, psi, eps, n, thi).
    The hot spot is the event ``F = 0`` (F decreasing). Since ``F = 0`` there,
    ``dtheta*/dp = s_p(z*)``.

    Returns
    -------
    dict
        ``z``, ``theta``, ``s`` (array of five: B, psi, eps, n, thi) and, with
        ``dense``, the ``solve_ivp`` solution.

    Raises
    ------
    RuntimeError
        When the march fails or ends without a hot spot.
    """
    Bp = B / psi
    ex = rate.exp_only
    one, fp = (0.0, 2.0) if rate.fb_drop_one else (1.0, 1.0)

    def rhs(z, w):
        th = w[0]
        a = 1.0 if ex else 1.0 + eps * th
        om = 1.0 - z
        e = math.exp(min(-th / a, 700.0)) / om ** n   # a wild trial step is rejected
        q = th * e
        F = B - Bp * q
        Fth = -Bp * e * (1.0 - th / (a * a))
        Fe = 0.0 if ex else -Bp * q * th * th / (a * a)
        Fn = Bp * q * math.log(om)
        return [F, Fth * w[1] + one - q / psi, Fth * w[2] + fp * B * q / (psi * psi),
                Fth * w[3] + Fe, Fth * w[4] + Fn, Fth * w[5]]

    def flat(z, w):
        th = w[0]
        a = 1.0 if ex else 1.0 + eps * th
        return B - Bp * th * math.exp(min(-th / a, 700.0)) / (1.0 - z) ** n

    flat.terminal, flat.direction = True, -1.0
    sol = solve_ivp(rhs, (0.0, 1.0 - 1e-14), [thi, 0.0, 0.0, 0.0, 0.0, 1.0], method="DOP853",
                    rtol=rtol, atol=rtol * 1e-3, events=flat, dense_output=dense)
    if sol.status < 0 or not sol.t_events[0].size:
        raise RuntimeError(f"hot_spot at B = {B:g}, psi = {psi:g}, eps = {eps:g}: "
                           f"no hot spot ({sol.message})")
    y = sol.y_events[0][0]
    out = {"z": float(sol.t_events[0][0]), "theta": float(y[0]), "s": np.array(y[1:])}
    if dense:
        out["sol"] = sol
    return out


def to_t(th, ts, B, psi, eps, n=1.0, thi=0.0, rate=RATE):
    """``(s*, S*)`` in ``PHI`` order from theta* and its sensitivities (B, psi, eps, n, thi).

    The chain rule of :func:`t_sens`; shared by the march and the pymrm tube.
    """
    tB, tp, te, tn, tt = ts
    if rate.eps_fixed_bpsi:
        s_eps = th + eps * te
    else:
        s_eps = th + eps * te - B * tB - psi * tp - thi * tt
    Ti = 1.0 + eps * thi
    if eps > 0.0:
        s = np.array([tp, tB, tt, s_eps, eps * tn])
        phi = np.array([psi * eps, B * eps, Ti, eps, n])
        norm = eps * th if rate.norm_theta else 1.0 + eps * th
        return s, phi / norm * s
    s = np.array([tp, tB, tt, s_eps, tn])
    norm = th if rate.norm_theta else 1.0
    return s, np.array([psi * tp, B * tB, Ti * tt, s_eps, n * tn]) / norm


def t_sens(B, psi, eps, n=1.0, thi=0.0, rtol=1e-12, rate=RATE):
    """The 1988 objective sensitivities s* and S* for phi in ``PHI``.

    For ``eps > 0``: ``s*_psi0 = theta*_psi``, ``s*_B0 = theta*_B``, ``s*_Ti =
    theta*_thi``, ``s*_eps = theta* + eps theta*_eps - B theta*_B - psi theta*_psi -
    thi theta*_thi`` (B0, psi0, T^i fixed), ``s*_n = eps theta*_n``, and ``S* =
    (phi/T*) s*`` with ``T* = 1 + eps theta*``. For ``eps = 0`` the T-form is
    degenerate; the limits divided by ``eps`` (the factor is constant along psi
    and B, so the maxima are unchanged) are returned instead.

    Returns
    -------
    (numpy.ndarray, numpy.ndarray, dict)
        ``s*`` and ``S*`` (five each, in ``PHI`` order) and the hot spot.
    """
    hs = hot_spot(B, psi, eps, n, thi, rtol=rtol, rate=rate)
    s, S = to_t(hs["theta"], hs["s"], B, psi, eps, n, thi, rate)
    return s, S, hs


def _tform(B, psi, eps, n, thi, rtol, rate, adjoint):
    """T-form march in conversion: eq. 12 with eq. 16 (forward) or eqs. 30 to 33."""
    B0, p0 = B * eps, psi * eps
    c4 = rate.eq4_cool

    def parts(z, T):
        om = 1.0 - z
        f = math.exp((T - 1.0) / (eps * T))
        c = (T - 1.0) / (om ** n * f)
        F = B0 - c4 * (B0 / p0) * c
        H = c4 * B0 / (p0 * om ** n * f) * (1.0 - (T - 1.0) / (eps * T * T))
        sig = np.array([c4 * B0 / p0 ** 2 * c, 1.0 - c4 * c / p0, 0.0,
                        -c4 * (B0 / p0) * c * (T - 1.0) / (eps * eps * T),
                        c4 * (B0 / p0) * c * math.log(om)])
        return F, H, sig

    def rhs(z, w):
        F, H, sig = parts(z, w[0])
        if adjoint:                       # w = [T, rho, I_1..I_5], I' = sigma rho
            return np.concatenate(([F, H * w[1]], sig * w[1]))
        return np.concatenate(([F], sig - H * w[1:]))

    def flat(z, w):
        return parts(z, w[0])[0]

    flat.terminal, flat.direction = True, -1.0
    s0 = np.array([0.0, 0.0, 1.0, 0.0, 0.0])           # s(0) = dT^i/dphi (eq. 16a)
    w0 = np.concatenate(([1.0 + eps * thi, 1.0], np.zeros(5))) if adjoint else \
        np.concatenate(([1.0 + eps * thi], s0))
    sol = solve_ivp(rhs, (0.0, 1.0 - 1e-14), w0, method="DOP853", rtol=rtol,
                    atol=rtol * 1e-3, events=flat)
    if sol.status < 0 or not sol.t_events[0].size:
        raise RuntimeError(f"T-form march at B = {B:g}, psi = {psi:g}: {sol.message}")
    y = sol.y_events[0][0]
    if adjoint:
        return y[0], (s0 + y[2:]) / y[1]                 # eqs. 32, 33
    return y[0], y[1:]


def tform_forward(B, psi, eps, n=1.0, thi=0.0, rtol=1e-12, rate=RATE):
    """``(T*, s*)`` by the paper's forward sensitivity equations (eq. 16, Table 1)."""
    return _tform(B, psi, eps, n, thi, rtol, rate, adjoint=False)


def tform_adjoint(B, psi, eps, n=1.0, thi=0.0, rtol=1e-12, rate=RATE):
    """``(T*, s*)`` by the paper's adjoint route (eqs. 30 to 33): one march, five s*."""
    return _tform(B, psi, eps, n, thi, rtol, rate, adjoint=True)


def objectives(x, by, other, eps, n=1.0, thi=0.0, rtol=1e-12, rate=RATE):
    """The ten objectives |S*| (criterion 1) and |s*| (criterion 2) at one state.

    ``by = "psi"``: ``x`` is psi at fixed ``B = other``; ``by = "B"``: ``x`` is B at
    fixed ``psi = other``. Signed values with ``rate.signed``. ``nan`` where the
    march fails.
    """
    B, psi = (other, x) if by == "psi" else (x, other)
    try:
        s, S, _ = t_sens(B, psi, eps, n, thi, rtol=rtol, rate=rate)
    except (RuntimeError, OverflowError, ZeroDivisionError):
        return np.full(10, np.nan)
    v = np.concatenate((S, s))
    return v if rate.signed else np.abs(v)


def _width(x, v):
    """Curvature width ``sqrt(v / |v''|)`` of a parabola through three points."""
    (x0, x1, x2), (v0, v1, v2) = x, v
    d2 = 2.0 * ((v2 - v1) / (x2 - x1) - (v1 - v0) / (x1 - x0)) / (x2 - x0)
    return math.sqrt(abs(v1 / d2)) if d2 != 0.0 else float("inf")


def crit_row(other, eps, by="psi", window=(0.05, 1e4), cols=range(10), n=1.0, thi=0.0,
             rate=RATE, find_roots=None, n_scan=40, rtol=1e-12, rtol_scan=1e-9,
             rel_h=3e-4, h_width=0.0125, xtol_rel=1e-13):
    """Critical psi (``by="psi"``) or B (``by="B"``) of every column of one table row.

    A scan of the whole window (log grid, ``n_scan`` points, all ten objectives
    from the same marches) gives each column's highest node. Each column is refined
    in the bracket of every column's highest interior node (the ten peak together,
    and a narrow peak can fall between scan nodes); the highest refined maximum is
    kept, and ``nan`` when a window end is higher (a lower interior maximum may exist) or when no
    bracket is accepted (a very narrow peak, e.g. eps = 0, B >= 50). The bracket around it is zoomed (7
    points per level) until it is narrower than ``min(0.02 x, 2 w)``, ``w`` the
    curvature width; the maximum is then the single root of a Richardson central
    difference of the objective (steps ``h``, ``h/2``, ``h = min(rel_h x, h_width
    w)``, marches at ``rtol``) found by ``find_roots`` on that bracket.

    Returns
    -------
    dict
        ``crit`` (array of ten), ``width`` (curvature widths), ``vmax``,
        ``n_local`` (interior local maxima on the scan), ``grid`` and ``scan``.
    """
    memo = {}

    def vals(x, tol):                              # one march gives all ten columns
        key = (float(x), tol)
        if key not in memo:
            memo[key] = objectives(x, by, other, eps, n, thi, tol, rate)
        return memo[key]

    grid = np.geomspace(window[0], window[1], n_scan)
    scan = np.array([vals(x, rtol_scan) for x in grid])
    out = {"crit": np.full(10, np.nan), "width": np.full(10, np.nan),
           "vmax": np.full(10, np.nan), "grid": grid, "scan": scan,
           "n_local": np.zeros(10, dtype=int)}
    seeds = sorted({int(np.nanargmax(scan[:, c])) for c in range(scan.shape[1])
                    if np.any(np.isfinite(scan[:, c]))} - {0, len(grid) - 1})
    for c in cols:
        v = scan[:, c]
        out["n_local"][c] = int(np.sum((v[1:-1] > v[:-2]) & (v[1:-1] > v[2:])))
        # the ten objectives come from the same marches and peak together: each column's
        # maximum is sought in the bracket of every column's highest interior node
        best = None
        for i in seeds:
            xs, vs = list(grid[i - 1:i + 2]), list(v[i - 1:i + 2])
            if not np.all(np.isfinite(vs)) or not (vs[1] >= vs[0] and vs[1] >= vs[2]):
                xn = np.linspace(xs[0], xs[2], 7)
                vn = [vals(x, rtol_scan)[c] for x in xn]
                j = int(np.clip(np.nanargmax(vn), 1, 5))
                xs, vs = list(xn[j - 1:j + 2]), list(vn[j - 1:j + 2])
            for _ in range(60):
                w = _width(xs, vs)
                if xs[2] - xs[0] < min(0.02 * xs[1], 2.0 * w):
                    break
                xn = np.linspace(xs[0], xs[2], 7)
                vn = [vals(x, rtol_scan)[c] for x in xn]
                j = int(np.clip(np.nanargmax(vn), 1, 5))
                xs, vs = list(xn[j - 1:j + 2]), list(vn[j - 1:j + 2])
            if not (vs[1] >= vs[0] and vs[1] >= vs[2]):
                continue                           # no maximum inside this bracket
            if best is None or vs[1] > best[1][1]:
                best = (xs, vs)
        if best is None or best[1][1] < np.nanmax(v[[0, -1]]):
            continue                               # the window end is higher: no interior maximum
        xs, vs = best
        w = _width(xs, vs)

        def obj(x):
            return vals(x, rtol)[c]

        def dobj(x, h=min(rel_h * xs[1], h_width * w)):
            d1 = (obj(x + h) - obj(x - h)) / (2 * h)
            d2 = (obj(x + h / 2) - obj(x - h / 2)) / h
            return (4 * d2 - d1) / 3

        r = find_roots(dobj, xs[0], xs[2], n_scan=3, xtol=xtol_rel * xs[1])
        if len(r["roots"]) != 1:
            raise RuntimeError(f"crit_row column {c} at {by} other = {other:g}: {r['message']}")
        out["crit"][c] = r["roots"][0]
        out["width"][c] = w
        out["vmax"][c] = obj(r["roots"][0])
    return out


def t4_row(B, eps, cols=range(5), window=(0.05, 1e4), n=1.0, thi=0.0, rate=RATE,
           find_roots=None, n_scan=40, rtol=1e-12, rel_h=1e-3, over="B"):
    """Table 4: the psi at which S* (criterion 1) has its maximum over B at ``B``.

    The root in psi of ``dS*/dB`` (Richardson central difference in B, steps
    ``rel_h B`` and half of it) with ``d2S*/dB2 < 0``, found by ``find_roots`` on
    the whole psi window; ``nan`` for no such root ("no solution"; a narrow peak needs a dense scan and a small ``rel_h``). ``over="psi"``
    differentiates in psi instead (a defect for the break table).

    Returns
    -------
    numpy.ndarray
        Five psi values (``nan`` where none; the one with the largest S* where there
        are several), and the number of maxima per column.
    """
    memo = {}

    def S(b, p):
        key = (float(b), float(p))
        if key not in memo:
            memo[key] = objectives(p, "psi", b, eps, n, thi, rtol, rate)[:5]
        return memo[key]

    def d(p, c, second=False):
        if over == "psi":
            hh = rel_h * p
            f = lambda x: S(B, x)[c]
            x0 = p
        else:
            hh = rel_h * B
            f = lambda x: S(x, p)[c]
            x0 = B
        if second:
            return f(x0 + hh) - 2 * f(x0) + f(x0 - hh)
        d1 = (f(x0 + hh) - f(x0 - hh)) / (2 * hh)
        d2 = (f(x0 + hh / 2) - f(x0 - hh / 2)) / hh
        return (4 * d2 - d1) / 3

    out, nmax = np.full(5, np.nan), np.zeros(5, dtype=int)
    for c in cols:
        r = find_roots(lambda p: d(p, c), window[0], window[1], n_scan=n_scan, log=True,
                       xtol=1e-13)
        mx = [p for p in r["roots"] if d(p, c, second=True) < 0.0]
        nmax[c] = len(mx)
        if mx:                                     # several: the crest, where S* is largest
            out[c] = max(mx, key=lambda p: S(B, p)[c])
    return out, nmax


def band(f, x0, vmax, window, level=1e-3, find_roots=None, n_scan=24):
    """Interval around ``x0`` where ``f >= (1 - level) vmax`` (log scans each side).

    Returns ``(lo, hi)``; a side that does not drop below the level inside the
    window returns the window end.
    """
    g = lambda x: f(x) - (1.0 - level) * vmax
    r1 = find_roots(g, window[0], x0 * (1 - 1e-9), n_scan=n_scan, log=True, xtol=1e-12 * x0)
    r2 = find_roots(g, x0 * (1 + 1e-9), window[1], n_scan=n_scan, log=True, xtol=1e-12 * x0)
    lo = r1["roots"][-1] if r1["roots"] else window[0]
    hi = r2["roots"][0] if r2["roots"] else window[1]
    return lo, hi


# --- Adler-Enig, the 1982 construction ---------------------------------------------

def theta_pm(gamma):
    """Roots ``theta_-+`` of the 1982 eq. 6 (no runaway for ``gamma <= 4``)."""
    d = math.sqrt(gamma * (gamma - 4.0))
    return gamma * ((gamma - 2.0) - d) / 2.0, gamma * ((gamma - 2.0) + d) / 2.0


def ae_closed(beta, eps, e2=2.0, theta_bar_inf=False):
    """``(theta_bar, z_bar, Q)`` of the 1982 eqs. 12 and 15 (n = 1).

    ``eps = 1/gamma``; ``eps = 0`` is the ``gamma -> inf`` limit (theta_bar = 2,
    z_bar = 2 (beta e^-2 + 1)). ``e2`` is the exponent of ``e^-2`` in eq. 15 and
    ``theta_bar_inf`` uses theta_bar = 2 at finite gamma; both are defects for the
    break table only.
    """
    if eps == 0.0:
        tb = 2.0
        return tb, 2.0 * (beta * math.exp(-e2) + 1.0), -2.0
    g = 1.0 / eps
    tb = 2.0 if theta_bar_inf else 2.0 * g / (g - 2.0)
    a = 1.0 + tb / g
    Q = tb * a * a / (a * a - tb)
    zb = beta * tb * math.exp(-tb / a) - Q if theta_bar_inf else \
        2.0 * g / ((4.0 - g) * (g - 2.0)) * (beta * (4.0 - g) * math.exp(-e2) - g)
    return tb, zb, Q


def ae_alpha_c(beta, eps, thi=0.0, rtol=1e-12, e2=2.0, theta_bar_inf=False):
    """Critical ``alpha`` (= B) of the 1982 construction for given ``beta`` (n = 1).

    Eq. 14, ``dtheta/dz = beta theta g(theta)/z - 1``, is integrated from
    ``(z_bar, theta_bar)`` for increasing ``z`` until ``theta = thi``; ``z`` there
    is ``alpha_c`` (p. 708).
    """
    tb, zb, _ = ae_closed(beta, eps, e2=e2, theta_bar_inf=theta_bar_inf)

    def rhs(z, w):
        th = w[0]
        return [beta * th * math.exp(-th / (1.0 + eps * th)) / z - 1.0]

    def hit(z, w):
        return w[0] - thi

    hit.terminal = True
    sol = solve_ivp(rhs, (zb, zb + 1e4), [tb], method="DOP853", rtol=rtol, atol=rtol * 1e-3,
                    events=hit)
    if sol.status < 0 or not sol.t_events[0].size:
        raise RuntimeError(f"ae_alpha_c at beta = {beta:g}: theta^i not reached")
    return float(sol.t_events[0][0])


def ae_psi_c(B, eps, thi=0.0, find_roots=None, rtol=1e-12, e2=2.0, theta_bar_inf=False,
             psi_lo=0.2, psi_hi=50.0):
    """Adler-Enig critical psi at given B: ``B/beta_c`` with ``alpha_c(beta_c) = B``.

    Returns ``nan`` when ``[B/psi_hi, B/psi_lo]`` holds no critical ``beta`` or more
    than one. ``nan`` does not mean that runaway is impossible: psi_c can exceed
    ``psi_hi``, and for a cold feed (``thi`` well below 0) two critical psi can
    bound the runaway range (1982 paper, p. 710).
    """
    r = find_roots(lambda b: ae_alpha_c(b, eps, thi, rtol, e2, theta_bar_inf) - B,
                   B / psi_hi, B / psi_lo, n_scan=16, log=True, xtol=1e-13 * B)
    if len(r["roots"]) != 1:
        return float("nan")
    return B / r["roots"][0]


def ae_direct(B, eps, n=1.0, thi=0.0, find_roots=None, bracket=(0.2, 50.0), rtol=1e-12,
              wrt_time=False, n_scan=16):
    """Adler-Enig psi_c by the direct criterion (1988 Table 2 footnote (3)).

    The largest value before the hot spot of ``theta'' = F_z + F_theta F`` (in
    conversion) is zero at criticality. ``wrt_time`` takes the inflexion in the
    temperature-time plane instead (a defect for the break table).

    Returns
    -------
    (float, float)
        ``psi_c`` and the inflexion temperature at criticality (``nan`` pair when
        no root).
    """
    def m(psi, ret_theta=False):
        hs = hot_spot(B, psi, eps, n, thi, rtol=rtol, dense=True)
        sol, zs = hs["sol"], hs["z"]
        Bp = B / psi
        zz = np.linspace(0.0, zs, 801)[:-1]
        th = sol.sol(zz)[0]

        def d2(z, t):
            a = 1.0 + eps * t
            om = 1.0 - z
            e = np.exp(-t / a) / om ** n
            q = t * e
            F = B - Bp * q
            Fth = -Bp * e * (1.0 - t / (a * a))
            Fz = -Bp * q * n / om
            if wrt_time:                  # d2theta/dtau2 = theta'' r^2 + F dr/dtau, r = dz/dtau
                h = np.exp(t / a)
                r = (psi / B) * om ** n * h
                dr = (psi / B) * (-n * om ** (n - 1) * h + om ** n * h / (a * a) * F) * r
                return (Fz + Fth * F) * r ** 2 + F * dr
            return Fz + Fth * F

        v = d2(zz, th)
        i = int(np.argmax(v))                     # scan node, refined below
        lo, hi = zz[max(i - 1, 0)], zz[min(i + 1, len(zz) - 1)]
        from scipy.optimize import minimize_scalar
        res = minimize_scalar(lambda z: -d2(z, sol.sol(z)[0]), bounds=(lo, hi), method="bounded",
                              options={"xatol": 1e-12})
        val = -res.fun
        if ret_theta:
            return val, float(sol.sol(res.x)[0])
        return val

    r = find_roots(m, bracket[0], bracket[1], n_scan=n_scan, log=True, xtol=1e-14)
    if len(r["roots"]) != 1:
        return float("nan"), float("nan")
    pc = r["roots"][0]
    return pc, m(pc, ret_theta=True)[1]


def quartic_theta_bar(n, gamma):
    """Root of the 1982 quartic (eqs. 17, 18) in ``(theta_-, theta_+)``."""
    a = [(n - 1) * gamma ** 4, 2 * (2 * (n - 1) + gamma) * gamma ** 3,
         (2 * (n - 1) * (3 - gamma) - gamma * (gamma - 2)) * gamma ** 2,
         2 * gamma * (n - 1) * (2 - gamma), n - 1]
    lo, hi = theta_pm(gamma)
    r = np.roots(a[::-1])
    r = [x.real for x in r if abs(x.imag) < 1e-9 and lo < x.real < hi]
    if len(r) != 1:
        raise ValueError(f"quartic at n = {n}, gamma = {gamma}: {len(r)} roots in range")
    return r[0]


def eq10_theta_m(eps):
    """``theta_M`` of the 1988 eq. 10 (Semenov, n = 0)."""
    return (1.0 - 2.0 * eps - math.sqrt(1.0 - 4.0 * eps)) / (2.0 * eps * eps)


def airy_constant():
    """``2^(1/3) |a1|``, ``a1`` the first zero of Ai (identified with eq. 7's 2.946)."""
    return 2.0 ** (1.0 / 3.0) * abs(float(ai_zeros(1)[0][0]))


def eq11_psi_c(B, eps, n=1.0, const=None):
    """The 1988 eq. 11 (eq. 7 at eps = 0) with ``theta_M`` of eq. 10."""
    c = airy_constant() if const is None else const
    tm = 1.0 if eps == 0.0 else eq10_theta_m(eps)
    a = 1.0 + eps * tm
    h0 = math.exp(tm / a)
    hthth = h0 * (1.0 - 2.0 * eps * a) / a ** 4
    return tm / h0 * (1.0 + c * (h0 / hthth) ** (1.0 / 3.0) * (n / B) ** (2.0 / 3.0))


# --- the pymrm tube -----------------------------------------------------------------

class GeneralTube:
    """The tube on a ``zeta`` grid, state ``(n_z, 2) = [y, theta]``, ``y = 1 - z``.

    ``dy/dzeta = -y^n h(theta)``, ``dtheta/dzeta = B y^n h(theta) - (B/psi) theta``,
    ``y(0) = 1``, ``theta(0) = thi``, ``zeta = (psi/B) tau``. Steady convection with
    unit velocity: first-order upwind fluxes, ``construct_div``, the source by
    ``NumJac`` per cell, ``pymrm.newton``. At ``eps = 0, n = 1, thi = 0`` it is
    page D2.1's ``BarkelewTube`` with ``S = B`` and ``N = B/psi``.

    Parameters
    ----------
    B, psi, eps, n, thi : float
        The model groups.
    zeta_end : float
        Length of the domain.
    n_z : int
        Number of cells.
    """

    def __init__(self, B, psi, eps, n, thi, zeta_end, n_z):
        self.B, self.psi, self.eps, self.n, self.thi = map(float, (B, psi, eps, n, thi))
        self.shape = (int(n_z), 2)
        self.z_f = np.linspace(0.0, zeta_end, self.shape[0] + 1)
        self.z_c = 0.5 * (self.z_f[:-1] + self.z_f[1:])
        self._build_operators()
        self.u = np.tile(np.array([1.0, self.thi]), (self.shape[0], 1))

    def _bc(self, d):
        # zeta = 0, outward normal -zeta: y = d[0], theta = d[1]  -> a = 0, b = 1
        # zeta = end, outward normal +zeta: first-order outflow (nothing imposed)
        return ({"a": 0.0, "b": 1.0, "d": np.array(d, dtype=float)}, {"outflow": True})

    def _build_operators(self):
        conv, conv_bc = construct_convflux_upwind(self.shape, self.z_f, self.z_c,
                                                  self._bc([1.0, self.thi]), v=1.0, axis=0)
        _, conv_thi = construct_convflux_upwind(self.shape, self.z_f, self.z_c,
                                                self._bc([0.0, 1.0]), v=1.0, axis=0)
        # v = 1: zeta is a scaled residence time; nu = 0: Cartesian (no curvature)
        div = construct_div(self.shape, self.z_f, nu=0, axis=0)
        self.jac_const = div @ conv
        self.g_const = div @ conv_bc
        self.g_thi = (div @ conv_thi).toarray().ravel() if hasattr(div @ conv_thi, "toarray") \
            else np.asarray(div @ conv_thi).ravel()        # dG/dthi: the inlet value only
        self.numjac = NumJac(self.shape)                   # pointwise source: last axis in full

    def source(self, u, B=None, psi=None, eps=None, n=None):
        """Source ``(-r, B r - (B/psi) theta)``, ``r = y^n h(theta)``."""
        B = self.B if B is None else B
        psi = self.psi if psi is None else psi
        eps = self.eps if eps is None else eps
        n = self.n if n is None else n
        y, t = np.maximum(u[..., 0], 1e-300), u[..., 1]
        with np.errstate(over="ignore"):
            r = y ** n * np.exp(t / (1.0 + eps * t))
        return np.stack([-r, B * r - (B / psi) * t], axis=-1)

    def residual(self, u):
        """Steady residual and Jacobian: convection minus source."""
        g_rxn, jac_rxn = self.numjac(self.source, u)
        g = self.g_const + self.jac_const @ u.reshape((-1, 1)) - g_rxn.reshape((-1, 1))
        return g, self.jac_const - jac_rxn

    def solve(self, u0=None, tol=1e-11, maxfev=60):
        """Newton from ``u0`` (default the inlet state everywhere).

        Raises
        ------
        RuntimeError
            When Newton stops without converging.
        """
        res = newton(self.residual, self.u if u0 is None else u0, tol=tol, maxfev=maxfev,
                     stagnation=True)
        if not res.success:
            raise RuntimeError(f"GeneralTube at B = {self.B:g}, psi = {self.psi:g}: {res.message}")
        self.u, self.result = res.x.reshape(self.shape), res
        return self

    def hot_spot(self, largest_cell=False):
        """Hot spot: vertex of the parabola through the three cells at the peak.

        Returns ``(theta*, w)`` with ``w`` the weights ``d theta*/d theta_i`` on the
        three cells (``largest_cell``: the largest cell value, a defect).
        """
        t = self.u[:, 1]
        i = int(np.clip(np.argmax(t), 1, len(t) - 2))      # peak cell, refined below
        if largest_cell:
            i = int(np.argmax(t))
            return float(t[i]), {i: 1.0}
        a, b, c = t[i - 1], t[i], t[i + 1]
        den = a - 2 * b + c
        v = b - (c - a) ** 2 / (8 * den)
        # derivatives of the vertex value with respect to a, b, c
        da = (c - a) / (4 * den) + (c - a) ** 2 / (8 * den ** 2)
        db = -(c - a) ** 2 / (4 * den ** 2)
        dc = -(c - a) / (4 * den) + (c - a) ** 2 / (8 * den ** 2)
        return float(v), {i - 1: da, i: 1.0 + db, i + 1: dc}

    def dG_dp(self, h=1e-7):
        """Columns ``dG/dp`` for p in (B, psi, eps, n, thi) (central differences of the
        source in its parameters; ``thi`` enters through the inlet value only)."""
        cols = []
        base = dict(B=self.B, psi=self.psi, eps=self.eps, n=self.n)
        for k in ("B", "psi", "eps", "n"):
            d = h * max(abs(base[k]), 1.0)
            up, dn = dict(base), dict(base)
            up[k] += d
            dn[k] -= d
            dsrc = (self.source(self.u, **up) - self.source(self.u, **dn)) / (2 * d)
            cols.append(-dsrc.ravel())
        cols.append(self.g_thi)
        return np.column_stack(cols)

    def sensitivities(self, largest_cell=False, permc_spec="COLAMD"):
        """theta* and its five sensitivities, by the discrete forward route (one
        ``splu`` of the converged Jacobian, five right-hand sides) and by the
        discrete adjoint (one transposed solve with the same factors).

        Returns
        -------
        (float, numpy.ndarray, numpy.ndarray)
            ``theta*``, forward and adjoint sensitivities (B, psi, eps, n, thi).
        """
        _, jac = self.residual(self.u)
        lu = splu(jac.tocsc() if not jac.format == "csc" else jac, permc_spec=permc_spec)
        th, w = self.hot_spot(largest_cell)
        P = self.dG_dp()
        du = -lu.solve(P)                                   # forward: five solves
        idx = {i: 2 * i + 1 for i in w}                     # theta of cell i in the flat state
        fwd = sum(wi * du[idx[i]] for i, wi in w.items())
        g = np.zeros(jac.shape[0])
        for i, wi in w.items():
            g[idx[i]] = wi
        lam = lu.solve(g, trans="T")                        # adjoint: one transposed solve
        adj = -lam @ P
        return th, fwd, adj


def tube_hot_spot(B, psi, eps, n=1.0, thi=0.0, n_z=2000, zeta_end=None, u0=None,
                  largest_cell=False, rate=RATE, permc_spec="COLAMD"):
    """Hot spot, s* and S* of the pymrm tube.

    Without ``zeta_end`` a 200-cell solve locates the peak (the domain doubles
    while the peak sits in its last tenth) and the domain is three times the peak
    position. Returns a dict with ``theta``, ``s``, ``S``, ``fwd``, ``adj``,
    ``zeta_end`` and the tube.
    """
    if zeta_end is None:
        ze = 1.0
        for _ in range(12):
            c = GeneralTube(B, psi, eps, n, thi, ze, 200).solve()
            i = int(np.argmax(c.u[:, 1]))                   # coarse peak cell: the domain only
            if i < 180:
                break
            ze *= 2.0
        zeta_end = 3.0 * c.z_c[i]
    tube = GeneralTube(B, psi, eps, n, thi, zeta_end, n_z).solve(u0=u0)
    th, fwd, adj = tube.sensitivities(largest_cell, permc_spec)
    s, S = to_t(th, adj, B, psi, eps, n, thi, rate)
    return {"theta": th, "s": s, "S": S, "fwd": fwd, "adj": adj, "zeta_end": zeta_end,
            "tube": tube}

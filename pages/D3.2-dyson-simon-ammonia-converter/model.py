"""Multi-bed ammonia converter on the printed kinetics of Dyson and Simon (1968): bed integrals and the converter.

Units: T in K, P in atm, heats in cal/mol (R = 1.987 cal/(mol K), the R of Eq 18, so that E and the heats share
units), rates in kmol NH3/(m3 bed h), bed integrals ``I`` in m3 bed per (kmol N2/h) of reference-basis nitrogen
through the bed. ``eta`` is the conversion of nitrogen measured from the reference mixture (page C2.3); every
stream of the converters lies on the reference line, so Eq 39 applies along the whole converter.

This module does not import page C2.3: the rate law, the equilibrium conversion, the mole fractions, the
fugacity coefficients, ``Ka`` and the effectiveness factor are passed in as callables, the printed constants as the
dictionary ``const`` (C2.3's ``CONSTANTS``; every function takes it so that a break row is one call; the optional keys ``ln10``, ``lr_sign`` and ``dlngamma_h2_term`` exist only so
that a break row can move D3 and D4). The generic
part (``adiabatic_line``, ``bed_exit``, ``bed_nodes``, ``bed_integral``, ``quench_step``, ``intercool_step``,
``flow_fractions``) knows nothing of ammonia, except for the default ``factor=2.0`` of ``bed_integral`` (Eq 15, two NH3 per N2; pass your own), and can be reused by another converter page; ``converter`` is for
ammonia only, because it takes the temperature rise from ``adiabatic_rise``, the ammonia heat of Eqs 2 and 6 to 8
(for another reaction, compute your own ``dtad`` and loop over the beds with the generic functions). The
ammonia-specific part (``dlnka_dT``, ``dh0_half_cal``, ``dlngamma_dT``, ``dh_real_full_cal``, ``adiabatic_rise``,
``converter``, ``max_rate_ratio``, ``max_rate_temperature``, ``eta_from_x3``) reads the printed constants.

The values the page CHOOSES (the paper prints none of them) sit in the dictionary ``DESIGN``.
"""
from __future__ import annotations

import numpy as np

from pymrm.checks import find_roots

__all__ = ["DESIGN", "R_CAL", "eta_from_x3", "dlnka_dT", "dh0_half_cal", "dlngamma_dT", "dh_real_full_cal",
           "adiabatic_rise", "adiabatic_line", "bed_exit", "bed_nodes", "bed_integral", "quench_step",
           "intercool_step", "converter", "flow_fractions", "max_rate_ratio", "max_rate_temperature", "locus_nose", "locus_target",
           "table_row", "band_distance", "xi39_along_line", "xi39_line_min", "xi39_line_max", "xi39_line_roots"]

R_CAL = 1.987                                   # cal/(mol K): the R of Eq 18 (const["eq18_R"] is used where a const is given)

# CHOSEN by the page (none is printed): see the notebook for the reason of each.
DESIGN = {
    "cp": 7.0,                                  # cal/(mol K) per reference-basis mole of gas, constant
    "T_ref": 723.15,                            # K, where the heat of reaction of the adiabatic line is evaluated
    "x_nh3_in": 0.025,                          # NH3 mole fraction of the converter feed and of the cold shot
    "T_in": 673.15,                             # K, every bed inlet
    "T_cap": 793.15,                            # K, a bed ends at this temperature at the latest
    "T_q": 423.15,                              # K, cold shot
    "exit_frac": 0.9,                           # a bed ends where eta reaches this fraction of eta_eq
    "n_beds": 4,
    "x1_ref": 0.21825,                          # N2 mole fraction of the reference mixture ((1 - 0.127)/4)
}


def _c(const):
    if const is None:
        raise ValueError("const (the printed constants of page C2.3) is required")
    return const


# ------------------------------------------------------------------ thermodynamics (D3, D4, D6)
def eta_from_x3(x3, x1_ref=DESIGN["x1_ref"]):
    """D6: conversion on the reference line that carries the NH3 mole fraction ``x3`` (Eq 13 with F3 = 0 inverted)."""
    return x3 / (2.0 * x1_ref * (1.0 + x3))


def dlnka_dT(T_K, const):
    """d ln Ka / dT (1/K) from Eq 2 (analytic)."""
    c = _c(const)
    T = np.asarray(T_K, dtype=float) if not np.iscomplexobj(T_K) else T_K
    return c["eq2_c_logT"] / T + c.get("ln10", np.log(10.0)) * (c["eq2_c_T"] + 2.0 * c["eq2_c_T2"] * T - c["eq2_c_invT"] / T**2)


def dh0_half_cal(T_K, const):
    """D3: ideal-gas heat of 1/2 N2 + 3/2 H2 = NH3 (cal/mol NH3), ``R T^2 d ln Ka/dT`` (van 't Hoff on Eq 2)."""
    c = _c(const)
    return c["eq18_R"] * T_K**2 * dlnka_dT(T_K, c)


def dlngamma_dT(T_K, P_atm, const):
    """D4: ``(d ln gamma_i / dT)_P`` (1/K) for N2, H2, NH3 from Eqs 6 to 8, analytic."""
    c = _c(const)
    T, P = T_K, P_atm
    g1 = c["eq7_c0"] + c["eq7_cT"] * T + c["eq7_cP"] * P + c["eq7_cT2"] * T**2 + c["eq7_cP2"] * P**2
    g3 = c["eq8_c0"] + c["eq8_cT"] * T + c["eq8_cP"] * P + c["eq8_cT2"] * T**2 + c["eq8_cP2"] * P**2
    d1 = (c["eq7_cT"] + 2.0 * c["eq7_cT2"] * T) / g1
    d3 = (c["eq8_cT"] + 2.0 * c["eq8_cT2"] * T) / g3
    ea = np.exp(c["eq6_a1"] * T ** c["eq6_a2"] + c["eq6_a3"])
    eb = np.exp(c["eq6_b1"] * T ** c["eq6_b2"] - c["eq6_b3"])
    ec = np.exp(c["eq6_c1"] * T - c["eq6_c2"])
    d2 = (ea * c["eq6_a1"] * c["eq6_a2"] * T ** (c["eq6_a2"] - 1.0) * P
          - eb * c["eq6_b1"] * c["eq6_b2"] * T ** (c["eq6_b2"] - 1.0) * P**2
          + c["eq6_c0"] * c["eq6_c1"] * ec * (np.exp(-P / c["eq6_c0"]) - 1.0))
    d2 = d2 * c.get("dlngamma_h2_term", 1.0)       # break table only: 0 drops the H2 term
    if c.get("ideal_gas", False):
        return 0.0 * d1, 0.0 * d2, 0.0 * d3
    return d1, d2, d3


def dh_real_full_cal(T_K, P_atm, const):
    """D4: heat of N2 + 3 H2 = 2 NH3 (cal/mol N2) with the Lewis-Randall correction of the fugacity coefficients."""
    c = _c(const)
    g1, g2, g3 = dlngamma_dT(T_K, P_atm, c)
    return 2.0 * dh0_half_cal(T_K, c) - c.get("lr_sign", 1.0) * c["eq18_R"] * T_K**2 * (-g1 - 3.0 * g2 + 2.0 * g3)


# ------------------------------------------------------------------ the adiabatic bed (D5, D9, D1)
def adiabatic_rise(P_atm, const, design=None):
    """D5: temperature rise per unit conversion, ``x1_ref (-dH_real(T_ref, P)) / cp`` (K)."""
    d = DESIGN if design is None else design
    return d["x1_ref"] * (-dh_real_full_cal(d["T_ref"], P_atm, const)) / d["cp"]


def adiabatic_line(eta, eta_in, T_in, dtad):
    """D5: temperature along an adiabatic bed that enters at ``(eta_in, T_in)``."""
    return T_in + dtad * (np.asarray(eta, dtype=float) - eta_in)


def bed_exit(eta_in, T_in, dtad, eta_eq, exit_frac, T_cap):
    """D9: the bed ends where ``eta = exit_frac eta_eq(T)`` or at ``T_cap``, whichever comes first.

    ``eta_eq(T)`` is the equilibrium conversion (callable). The crossing is a root of
    ``eta - exit_frac eta_eq(T(eta))`` found with ``find_roots``; exactly one root, else ``RuntimeError``.

    Returns
    -------
    eta_out, T_out, reason : float, float, str
        ``reason`` is ``"equilibrium"`` or ``"T_cap"``.
    """
    eta_T = eta_in + (T_cap - T_in) / dtad

    def g(eta):
        return eta - exit_frac * float(eta_eq(adiabatic_line(eta, eta_in, T_in, dtad)))

    if g(eta_T) <= 0.0:                          # still below the fraction of equilibrium at the temperature cap
        return float(eta_T), float(T_cap), "T_cap"
    out = find_roots(g, eta_in, eta_T, n_scan=64, xtol=1e-14)
    if len(out["roots"]) != 1:
        raise RuntimeError(f"bed_exit: {len(out['roots'])} roots ({out['message']})")
    eta_out = out["roots"][0]
    return float(eta_out), float(adiabatic_line(eta_out, eta_in, T_in, dtad)), "equilibrium"


def bed_nodes(eta_in, eta_out, n_panels=3, n_gl=16):
    """Gauss-Legendre nodes and weights of ``n_panels`` equal panels of ``n_gl`` points on ``[eta_in, eta_out]``."""
    x, w = np.polynomial.legendre.leggauss(n_gl)
    edges = np.linspace(eta_in, eta_out, n_panels + 1)
    eta, wt = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        eta.append(0.5 * (b - a) * x + 0.5 * (a + b))
        wt.append(0.5 * (b - a) * w)
    return np.concatenate(eta), np.concatenate(wt)


def bed_integral(v3, xi, eta_in, T_in, dtad, eta_out, n_panels=3, n_gl=16, factor=2.0):
    """D1: ``I = int 2 d eta / (V3 xi)`` over the bed, m3 bed per (kmol N2/h), by Gauss-Legendre in conversion.

    Parameters
    ----------
    v3 : callable
        ``v3(T, eta)``, fine-catalyst rate in kmol/(m3 bed h) (arrays).
    xi : callable
        ``xi(T, eta)``, effectiveness factor (arrays); ``lambda T, eta: 1.0`` for fine catalyst.
    factor : float
        The 2 of Eq 15 (``V1 = -V3/2``); the break table moves it.
    """
    eta, w = bed_nodes(eta_in, eta_out, n_panels, n_gl)
    T = adiabatic_line(eta, eta_in, T_in, dtad)
    f = factor / (np.asarray(v3(T, eta), dtype=float) * np.asarray(xi(T, eta), dtype=float))
    return float(np.sum(w * f))


# ------------------------------------------------------------------ mixing and the converter (D7, D8, D10)
def quench_step(T_out, eta_out, T_in, T_q, eta_q):
    """D7: cold shot that brings the mixed stream back to ``T_in``.

    Returns
    -------
    s, eta_mix : float, float
        ``s = (T_out - T_in)/(T_out - T_q)`` is the reference-basis fraction of cold gas in the mixture and
        ``eta_mix = (1 - s) eta_out + s eta_q`` the conversion of the mixture (N2 balance).
    """
    s = (T_out - T_in) / (T_out - T_q)
    return float(s), float((1.0 - s) * eta_out + s * eta_q)


def intercool_step(T_out, eta_out, T_in):
    """D8: intercooler to ``T_in`` at constant conversion (returns ``(0.0, eta_out)``, no cold gas)."""
    return 0.0, float(eta_out)


def flow_fractions(s_list, n_beds):
    """D10: flow through each bed as a fraction of the total reference-basis flow (bed ``n_beds`` carries 1).

    ``s_list`` holds the cold-shot fractions after beds 1 to ``n_beds - 1`` (zeros for an intercooled converter).
    """
    flows = [1.0] * n_beds
    for k in range(n_beds - 2, -1, -1):
        flows[k] = flows[k + 1] * (1.0 - s_list[k])
    return flows


def converter(kind, eta_feed, P_atm, eta_eq, const, design=None):
    """D5 to D10: the converter bed by bed.

    Parameters
    ----------
    kind : {"quench", "intercooled"}
    eta_feed : float
        Conversion of the feed and of the cold shot on the reference line (D6).
    eta_eq : callable
        ``eta_eq(T)`` at this pressure.

    Returns
    -------
    list of dict
        One per bed: ``bed, eta_in, eta_out, T_in, T_out, reason, s`` (cold-shot fraction after the bed, nan after
        the last bed or for an intercooled converter), ``flow`` (fraction of the total flow) and ``dtad``.
    """
    d = DESIGN if design is None else design
    dtad = adiabatic_rise(P_atm, const, d)
    beds, eta_in = [], eta_feed
    for k in range(d["n_beds"]):
        T_b = d["T_in"] if k == 0 else d.get("T_in_later", d["T_in"])      # beds 2 to n may enter at another temperature
        eta_out, T_out, reason = bed_exit(eta_in, T_b, dtad, eta_eq, d["exit_frac"], d["T_cap"])
        rec = dict(bed=k + 1, eta_in=eta_in, eta_out=eta_out, T_in=T_b, T_out=T_out, reason=reason,
                   s=float("nan"), dtad=dtad)
        if k < d["n_beds"] - 1:
            if kind == "quench":
                s, eta_next = quench_step(T_out, eta_out, d["T_in"], d["T_q"], d.get("eta_q", eta_feed))
                rec["s"] = s
            elif kind == "intercooled":
                _, eta_next = intercool_step(T_out, eta_out, d["T_in"])
            else:
                raise ValueError(f"kind must be 'quench' or 'intercooled', not {kind!r}")
            eta_in = eta_next
        beds.append(rec)
    s_list = [b["s"] if kind == "quench" else 0.0 for b in beds[:-1]]
    for b, fl in zip(beds, flow_fractions(s_list, d["n_beds"])):
        b["flow"] = fl
    return beds


# ------------------------------------------------------------------ the maximum-rate locus (D11)
def max_rate_ratio(T_K, P_atm, x, ka, fug, const):
    """``Ka^2/Q`` at ``T_K`` for the composition ``x = (X_N2, X_H2, X_NH3)`` and the fugacity coefficients ``fug``."""
    g1, g2, g3 = fug(T_K, P_atm)
    a1, a2, a3 = x[0] * g1 * P_atm, x[1] * g2 * P_atm, x[2] * g3 * P_atm
    return float(ka(T_K) ** 2 * a1 * a2**3 / a3**2)


def locus_target(T_K, P_atm, const):
    """D11 right-hand side ``E_b*/(E_b* + dH_real)`` at ``T_K`` (E_b* = E + R T^2 (1 - alpha)(2 g3 - 3 g2))."""
    c = _c(const)
    g1, g2, g3 = dlngamma_dT(T_K, P_atm, c)
    eb = c["eq19_E"] + c["eq18_R"] * T_K**2 * (1.0 - c["alpha"]) * (2.0 * g3 - 3.0 * g2)
    return float(eb / (eb + dh_real_full_cal(T_K, P_atm, c))), float(eb)


def max_rate_temperature(eta, P_atm, mole_fractions, ka, fug, const, lo=450.0, hi=1000.0):
    """D11: temperature of the maximum rate at fixed composition and pressure (K).

    The root of ``Ka^2/Q - E_b*/(E_b* + dH_real)`` found with ``find_roots``; exactly one root, else ``RuntimeError``.
    ``mole_fractions(eta)`` returns ``(X_N2, X_H2, X_NH3)``.
    """
    x = mole_fractions(eta)

    def f(T):
        return max_rate_ratio(T, P_atm, x, ka, fug, const) - locus_target(T, P_atm, const)[0]

    out = find_roots(f, lo, hi, n_scan=200, xtol=1e-11)
    if len(out["roots"]) != 1:
        raise RuntimeError(f"max_rate_temperature: {len(out['roots'])} roots at eta = {eta} ({out['message']})")
    return out["roots"][0]


def locus_nose(level_kmol, P_atm, mole_fractions, ka, fug, rate, const, lo=0.02, hi=0.7):
    """D12: the maximum of the contour ``V3 = level`` (kmol/(m3 bed h)) lies on the locus: the root in ``eta`` of
    ``V3(T_m(eta), eta) = level`` (``find_roots``; exactly one root, else ``RuntimeError``).

    ``rate(T, eta)`` is the fine-catalyst rate of the contour mixture; ``mole_fractions(eta)`` its composition.

    Returns
    -------
    eta_nose, T_nose : float, float
    """
    def Tm_of(e):
        return max_rate_temperature(e, P_atm, mole_fractions, ka, fug, const)

    out = find_roots(lambda e: float(rate(Tm_of(e), e)) - level_kmol, lo, hi, n_scan=60, xtol=1e-13)
    if len(out["roots"]) != 1:
        raise RuntimeError(f"locus_nose: {len(out['roots'])} roots at level {level_kmol}")
    return out["roots"][0], Tm_of(out["roots"][0])


# ------------------------------------------------------------------ Eq 39 along an adiabatic line
def table_row(table, P_atm):
    """Coefficients ``(b0, ..., b6)`` of Eq 39 for the pressure ``P_atm`` from the loaded Table I (a DataFrame)."""
    r = table[table["pressure_atm"].astype(int) == int(P_atm)]
    if len(r) != 1:
        raise ValueError(f"Table I has no unique row for {P_atm} atm")
    r = r.iloc[0]
    return tuple(float(r[f"b{k}"]) for k in range(7))


def band_distance(I39, I_readings):
    """D13: ``(I39 - I_min)/I_min`` below the band of the readings, ``(I39 - I_max)/I_max`` above, 0 inside."""
    lo, hi = min(I_readings), max(I_readings)
    if I39 < lo:
        return float((I39 - lo) / lo)
    if I39 > hi:
        return float((I39 - hi) / hi)
    return 0.0


def xi39_along_line(eta, eta_in, T_in, dtad, b):
    """Eq 39 (coefficients ``b0..b6`` of one Table I row) along the line, a cubic in ``eta``."""
    eta = np.asarray(eta, dtype=float)
    T = adiabatic_line(eta, eta_in, T_in, dtad)
    return b[0] + b[1] * T + b[2] * eta + b[3] * T**2 + b[4] * eta**2 + b[5] * T**3 + b[6] * eta**3


def _dxi39_deta(eta, eta_in, T_in, dtad, b):
    T = adiabatic_line(eta, eta_in, T_in, dtad)
    return b[1] * dtad + b[2] + 2 * b[3] * T * dtad + 2 * b[4] * eta + 3 * b[5] * T**2 * dtad + 3 * b[6] * eta**2


def xi39_line_roots(eta_in, eta_out, T_in, dtad, b, level=1.0):
    """Roots of ``xi39 - level`` along the bed (``find_roots``, any number, possibly none)."""
    out = find_roots(lambda e: float(xi39_along_line(e, eta_in, T_in, dtad, b)) - level, eta_in, eta_out, n_scan=200,
                     xtol=1e-14)
    return out["roots"]


def xi39_line_min(eta_in, eta_out, T_in, dtad, b):
    """Smallest ``xi39`` over the bed: the bed ends and the roots of the analytic derivative (``find_roots``)."""
    out = find_roots(lambda e: float(_dxi39_deta(e, eta_in, T_in, dtad, b)), eta_in, eta_out, n_scan=200, xtol=1e-14)
    cand = [eta_in, eta_out] + list(out["roots"])
    return float(np.min(xi39_along_line(np.array(cand), eta_in, T_in, dtad, b)))


def xi39_line_max(eta_in, eta_out, T_in, dtad, b):
    """Largest ``xi39`` over the bed: the bed ends and the roots of the analytic derivative (``find_roots``)."""
    out = find_roots(lambda e: float(_dxi39_deta(e, eta_in, T_in, dtad, b)), eta_in, eta_out, n_scan=200, xtol=1e-14)
    cand = [eta_in, eta_out] + list(out["roots"])
    return float(np.max(xi39_along_line(np.array(cand), eta_in, T_in, dtad, b)))

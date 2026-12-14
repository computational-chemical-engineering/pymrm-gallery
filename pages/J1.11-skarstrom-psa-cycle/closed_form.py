"""Closed forms for page J1.11: the patent's arithmetic and the equilibrium theory of the four-step cycle.

numpy only; no pymrm, no finite-volume bed, no plotting, no data loading. The groups follow Ruthven's eqs. 11.5 to 11.9
with a non-adsorbed carrier (K_2 = 0); the critical purge ratio, the cyclic-steady-state front positions and the
product purity are derived by the page from them (j111 equations G1 to G9). Every function takes the dictionary ``P``
of the page's constants (the keys are listed in :func:`groups`), so a break row changes one constant and calls the
same function.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["groups", "beta_prime", "gcrit_vol", "gcrit_mol", "fronts", "phi_eq", "drift_eq", "rule_R",
           "psig_ratio", "fig3_chain", "bed_volumes", "n2_product", "centroid_shift_exact", "gcrit_excess",
           "linear_combination"]


def beta_prime(eps, K1, K2=0.0):
    """Ruthven eq. 11.9: ``[1 + (1 - eps)/eps K2] / [1 + (1 - eps)/eps K1]``.

    Parameters
    ----------
    eps : float
        Bed voidage.
    K1, K2 : float
        Linear-isotherm constants of the key (K1) and carrier (K2) components.
    """
    a = (1.0 - eps) / eps
    return (1.0 + a * K2) / (1.0 + a * K1)


def groups(P):
    """Dimensionless groups of the test condition.

    Parameters
    ----------
    P : dict
        ``eps``, ``K``, ``PH``, ``PL`` (any pressure unit), ``thetaF`` (``t* v_H / L``, steps 1 and 3),
        ``pfrac`` (steps 2 and 4 as a fraction of ``t*``), ``alpha`` (``v_L / v_H``), ``kH`` (1/s at ``P_H``),
        ``tstar`` (s), ``Pe``.

    Returns
    -------
    dict
        ``kap = (1 - eps) K / eps``, ``beta = 1 / (1 + kap)``, ``r = P_H / P_L``, ``thetap`` (pressure-step
        duration), ``kk = k L / v_H``.
    """
    kap = (1.0 - P["eps"]) / P["eps"] * P["K"]
    return {"kap": kap, "beta": 1.0 / (1.0 + kap), "r": P["PH"] / P["PL"],
            "thetap": P["pfrac"] * P["thetaF"], "kk": P["kH"] * P["tstar"] / P["thetaF"]}


def gcrit_vol(P, beta_prime_override=None):
    """Critical purge/feed by actual volume, ``r ** beta'`` (G5).

    Parameters
    ----------
    P : dict
        The page's constants.
    beta_prime_override : float, optional
        Replaces ``beta'`` (``0`` is Skarstrom's assumption that the bed holds all of the key component).
    """
    g = groups(P)
    b = g["beta"] if beta_prime_override is None else beta_prime_override
    return g["r"] ** b


def gcrit_mol(P, beta_prime_override=None):
    """Critical purge/feed in moles, ``(P_L/P_H) ** (1 - beta')`` (G5)."""
    g = groups(P)
    b = g["beta"] if beta_prime_override is None else beta_prime_override
    return g["r"] ** (b - 1.0)


def fronts(P, gamma):
    """Front positions of the equilibrium cyclic steady state (G7, G8), ``x = z/L`` from the feed end.

    Returns
    -------
    dict
        ``advance`` (per feed step), ``z1`` (end of pressurisation), ``z2`` (end of feed, below 1 for a pure
        product), ``z3`` (end of blowdown), ``z4`` (end of purge, below 0 for a clean bed), ``lmin`` (minimum bed
        length over L for a pure product), ``inventory`` (end of feed, per ``eps A L c_F``).
    """
    g = groups(P)
    b, r, th = g["beta"], g["r"], P["thetaF"]
    adv = b * th
    z1 = -math.expm1(-b * math.log(r))
    z2 = z1 + adv
    z3 = 1.0 - (1.0 - z2) * r ** b
    z4 = z3 - b * gamma * th
    return {"advance": adv, "z1": z1, "z2": z2, "z3": z3, "z4": z4, "lmin": adv * r ** b,
            "inventory": th + 1.0 - 1.0 / r}


def drift_eq(P, gamma):
    """Displacement per cycle of an interior characteristic, in bed lengths toward the product end (G4)."""
    g = groups(P)
    return g["beta"] * P["thetaF"] * (g["r"] ** g["beta"] - gamma)


def phi_eq(P, gamma):
    """Cyclic-steady-state product purity of the equilibrium bed with a clean purge (G9).

    The mean over the feed step of the product-end concentration relative to the feed; zero for ``gamma`` at or
    above the critical ratio (with the bed long enough, G7).
    """
    g = groups(P)
    b, r, th = g["beta"], g["r"], P["thetaF"]
    xs = (1.0 - b * gamma * th) * r ** (-b)
    feed = max(0.0, xs - (1.0 - b * th)) / b
    up = min(xs + b * th, 1.0)
    press = max(0.0, up ** (1.0 / b) - 1.0 / r) if xs >= r ** (-b) - b * th else 0.0
    return (feed + press) / th


def centroid_shift_exact(P, gamma):
    """Slope of the drift in the purge ratio, ``-beta' theta_F`` per unit ``gamma`` (G4, G11)."""
    return -groups(P)["beta"] * P["thetaF"]


def rule_R(D, P1P0):
    """Skarstrom's purge rule ``R = (R + D)/(P1/P0)`` solved for ``R`` (patent col. 9).

    Parameters
    ----------
    D : float
        Recovered dry product, s.c.f.m.
    P1P0 : float
        Adsorption over desorption pressure, absolute.
    """
    return D / (P1P0 - 1.0)


def psig_ratio(psig, p_atm=14.696, gauge=True):
    """``P1/P0`` of a feed at ``psig`` over the atmosphere (``gauge=False`` reads the number as absolute)."""
    return (psig + p_atm) / p_atm if gauge else psig / p_atm


def fig3_chain(p0, ratio, steps):
    """Partial pressure after ``steps`` reductions by ``ratio`` (patent Fig. 3 argument, cols. 10 and 11)."""
    return p0 / ratio ** steps


def bed_volumes(vessel_length_in, vessel_diam_in, flow_scfm, on_min, psig, p_atm=14.696):
    """Gas passed per on cycle in gross adsorbent volumes at adsorption pressure (patent col. 10 claim)."""
    v_bed = math.pi / 4.0 * vessel_diam_in ** 2 * vessel_length_in / 1728.0
    v_feed = flow_scfm * on_min * p_atm / (psig + p_atm)
    return v_bed, v_feed / v_bed


def n2_product(total, o2, ar):
    """Nitrogen flow of the product from its printed oxygen and argon fractions (patent col. 14)."""
    return (1.0 - o2 - ar) * total


def gcrit_excess(P, beta_prime_override=None):
    """``r ** beta' - 1`` without the cancellation of subtracting 1 from a number near 1."""
    g = groups(P)
    b = g["beta"] if beta_prime_override is None else beta_prime_override
    return math.expm1(b * math.log(g["r"]))


def linear_combination(P, Pe, k):
    """Ruthven's combination ``1/Pe + eps v_H / ((1 - eps) k K L)`` (p. 367); ``k = None`` drops the rate term."""
    a = (1.0 - P["eps"]) / P["eps"]
    return (1.0 / Pe if Pe else 0.0) + (P["thetaF"] / (a * k * P["K"] * P["tstar"]) if k else 0.0)

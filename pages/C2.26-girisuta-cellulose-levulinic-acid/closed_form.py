"""Closed forms, quadratures and scipy routes of page C2.26 (second routes; no import of ``model.py``).

Everything is computed from the printed tables (strings, ``dtype=str``) of Girisuta, Janssen and Heeres (2007)
Tables 2-4 and Girisuta, Janssen and Heeres (2006) Table 2. A parameter set is a dict ``P``; every defect of the
page's break table enters through ``modify(P, ...)`` (a new set) or through the call arguments of a route.

* ``kvec`` and ``kpair``: the rate constants of eqs 10, 12, 14, 16, 18, 20 (k1 and k2 of the three steps).
* ``batch``: the batch (= PFR) network of eqs 21-24 with the three lumps by scipy (LSODA or Radau), with events for
  the maxima and for a conversion; ``pfr_x_domain``: eqs 29-32 with the conversion as the independent variable.
* ``cistr``: eqs 34-38, the three scalar balances in sequence by bracketed root finding (``brentq``).
* ``hmf_closed``: the HMF-only network of the 2006 paper in closed form (Gauss hypergeometric function) and by
  quadrature; ``equal_order_sup``: the supremum of the equal-order variant, ``sigma_C sigma_G sigma_H``.
* ``half_unit`` and ``adverse``: the printed-precision study (one-at-a-time half units and the linearised adverse corner).
"""

from __future__ import annotations

import copy
import re

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import hyp2f1

K0 = 273.15           # CHOSEN: T[K] = T[C] + 273.15
STEPS = "CGH"
_NAMES = {"a": "a", "b": "b", "alpha": "al", "beta": "be", "E1": "E1", "E2": "E2", "k1R": "k1", "k2R": "k2"}


def half_unit(s: str) -> float:
    """Half a unit of the last printed digit of the string ``s``."""
    s = str(s).strip()
    dec = len(s.split(".")[1]) if "." in s else 0
    return 0.5 * 10.0 ** (-dec)


def constants(t7, t6) -> dict:
    """Parameter set from the two printed tables, read as strings.

    Returns ``{"C"|"G"|"H": {a, b, al, be, E1, E2, k1, k2, TR (K)}, "R": ..., "E2H_G06": ..., "half": {...},
    "flags": {...}}``. ``R`` is the printed gas constant 8.3144e-3 kJ/(mol K) (G07 nomenclature, p. 1707).
    """
    P = {s: {} for s in STEPS}
    half = {s: {} for s in STEPS}
    for r in t7.itertuples():
        m = re.fullmatch(r"(a|b|alpha|beta|E1|E2|k1R|k2R)([CGH])", r.parameter)
        key, s = _NAMES[m.group(1)], m.group(2)
        P[s][key] = float(r.estimate)
        P[s]["TR"] = float(r.T_R_C) + K0
        half[s][key] = half_unit(r.estimate)
    P["R"] = 8.3144e-3
    e2h = t6.loc[t6.parameter == "E2H", "estimate"].iloc[0]
    P["E2H_G06"] = float(e2h)
    P["E2H_G06_half"] = half_unit(e2h)
    P["G06"] = {_NAMES[re.fullmatch(r"(a|b|alpha|beta|E1|E2|k1R|k2R)H", r.parameter).group(1)]: float(r.estimate)
                for r in t6.itertuples()}
    P["G06"]["TR"] = float(t6.T_R_C.iloc[0]) + K0
    P["half"] = half
    P["flags"] = dict(eq16=False, H_factor=1.0)
    return P


def modify(P: dict, C0: float | None = None, *, eq16_as_printed=False, H_factor=1.0, E2H=None, k2RG=None,
           swap_orders_GH=False, swap_E_CG=False, equal_orders=False, equal_orders_C_only=False,
           aH=None, bH_variant=None, aG=None, k1RC=None) -> dict:
    """A copy of ``P`` with defects or variants applied (all enter here, so a break row is one call).

    ``eq16_as_printed``: k2G uses E2C (the misprint of eq 16). ``H_factor``: C_H+ = H_factor C_H2SO4. ``equal_orders`` (CHOSEN
    variant): b := a in every step and k2R multiplied by C0^(b - a), so that R2 is unchanged at the feed ``C0``;
    ``equal_orders_C_only`` does that for cellulose only. ``aH``, ``bH_variant``, ``aG``, ``k1RC``, ``E2H``, ``k2RG``
    override one constant after the variants are applied.
    """
    Q = copy.deepcopy(P)
    Q["flags"] = dict(eq16=bool(eq16_as_printed), H_factor=float(H_factor))
    if swap_orders_GH:
        for s in "GH":
            Q[s]["a"], Q[s]["b"] = P[s]["b"], P[s]["a"]
    if swap_E_CG:
        for s in "CG":
            Q[s]["E1"], Q[s]["E2"] = P[s]["E2"], P[s]["E1"]
    if equal_orders or equal_orders_C_only:
        if C0 is None:
            raise ValueError("equal orders need the reference concentration C0")
        for s in (STEPS if equal_orders else "C"):
            Q[s]["k2"] = Q[s]["k2"] * C0 ** (Q[s]["b"] - Q[s]["a"])
            Q[s]["b"] = Q[s]["a"]
    for key, s, v in (("a", "H", aH), ("b", "H", bH_variant), ("a", "G", aG), ("k1", "C", k1RC), ("E2", "H", E2H),
                      ("k2", "G", k2RG)):
        if v is not None:
            Q[s][key] = float(v)
    return Q


def kpair(P: dict, T: float, CH: float):
    """(k1, k2) of (C, G, H) at temperature ``T`` (K) and sulfuric acid concentration ``CH`` (M); eqs 10, 12, 14, 16, 18, 20."""
    R, H = P["R"], P["flags"]["H_factor"] * CH
    k1, k2 = np.empty(3), np.empty(3)
    for i, s in enumerate(STEPS):
        p = P[s]
        e2 = P["C"]["E2"] if (s == "G" and P["flags"]["eq16"]) else p["E2"]
        k1[i] = p["k1"] * np.exp(-p["E1"] / R * (1.0 / T - 1.0 / p["TR"])) * H ** p["al"]
        k2[i] = p["k2"] * np.exp(-e2 / R * (1.0 / T - 1.0 / p["TR"])) * H ** p["be"]
    return k1, k2


def kvec(P: dict, TC: float, CH: float) -> dict:
    """Orders and rate constants at ``TC`` degrees C: ``{a, b, k1, k2}`` as arrays over (C, G, H)."""
    k1, k2 = kpair(P, TC + K0, CH)
    return dict(a=np.array([P[s]["a"] for s in STEPS]), b=np.array([P[s]["b"] for s in STEPS]), k1=k1, k2=k2)


def heatup(T_oven: float, T_i: float, h: float):
    """Eq 5: ``T(t) = T_oven - (T_oven - T_i) exp(-h t)`` (kelvin, minutes)."""
    return lambda t: T_oven - (T_oven - T_i) * np.exp(-h * t)


def rates(K: dict, c3):
    """(R1, R2) of the three steps at the concentrations ``c3`` of (CEL, GLC, HMF), with ``max(c, 0)``."""
    c = np.maximum(np.asarray(c3, float), 0.0)
    with np.errstate(all="ignore"):
        return K["k1"] * c ** K["a"], K["k2"] * c ** K["b"]


def _rhs(K, kfun):
    def f(t, y):
        kk = K if kfun is None else dict(K, k1=kfun(t)[0], k2=kfun(t)[1])
        r1, r2 = rates(kk, y[:3])
        return [-r1[0] - r2[0], r1[0] - r1[1] - r2[1], r1[1] - r1[2] - r2[2], r1[2], r2[0], r2[1], r2[2]]
    return f


def batch(K: dict, C0: float, t_end: float, kfun=None, method="LSODA", events=None, rtol=1e-13, atol=1e-22, **kw):
    """Batch (PFR in residence time) network of eqs 21-24 with the lumps, from the pure-cellulose state."""
    y0 = [C0, 0, 0, 0, 0, 0, 0]
    return solve_ivp(_rhs(K, kfun), (0.0, t_end), y0, method=method, rtol=rtol, atol=atol, events=events, **kw)


def maximum(K: dict, C0: float, idx: int, t_end: float, kfun=None):
    """Time and value of the maximum of species ``idx`` (1 glucose, 2 HMF): event on dy/dt = 0 (+ to -)."""
    f = _rhs(K, kfun)
    ev = lambda t, y: f(t, y)[idx]
    ev.direction = -1
    s = batch(K, C0, t_end, kfun, events=ev)
    return float(s.t_events[0][0]), float(s.y_events[0][0][idx])


def pfr_at_X(K: dict, C0: float, X: float):
    """Time and state at which the cellulose conversion reaches ``X`` (time-domain event)."""
    ev = lambda t, y: y[0] - (1.0 - X) * C0
    ev.terminal = True
    s = batch(K, C0, 1e6, events=ev)
    return float(s.t_events[0][0]), s.y_events[0][0]


def pfr_x_domain(K: dict, C0: float, X: float):
    """Residence time and LA concentration at conversion ``X`` from eqs 29-32 (X independent; dt/dX = C0/(R1C + R2C))."""
    def f(x, z):
        r1, r2 = rates(K, [(1.0 - x) * C0, z[0], z[1]])
        den = r1[0] + r2[0]
        return [C0 * (r1[0] - r1[1] - r2[1]) / den, C0 * (r1[1] - r1[2] - r2[2]) / den, C0 * r1[2] / den, C0 / den]
    s = solve_ivp(f, (0.0, X), [0.0, 0.0, 0.0, 0.0], method="Radau", rtol=1e-13, atol=1e-22)
    return float(s.y[3, -1]), float(s.y[2, -1])        # (tau, C_LA)


def pfr_sup(K: dict, C0: float, t_end: float, rtol: float = 1e-12, atol: float = 1e-17) -> float:
    """Y_LA after ``t_end`` (the supremum once the intermediates are used up; asserted below 1e-13 C0).

    ``atol`` 1e-17 M: below it the finite extinction of the cellulose and the HMF is invisible, and the stiff solver does not stall on it.
    """
    s = batch(K, C0, t_end, rtol=rtol, atol=atol)
    left = (s.y[1, -1] + s.y[2, -1] + max(s.y[0, -1], 0.0)) / C0
    assert left < 1e-13, f"intermediates left {left:.1e} C0 at t = {t_end}"
    return float(s.y[3, -1] / C0)


def cistr(K: dict, C0: float, X: float) -> dict:
    """CISTR at conversion ``X`` (eqs 34-38): tau, outlet concentrations and Psi_LA, each balance by ``brentq`` on [0, C0]."""
    cc = (1.0 - X) * C0
    r1, r2 = rates(K, [cc, 0.0, 0.0])
    tau = X * C0 / (r1[0] + r2[0])

    def root(i, feed):
        def g(c):
            q1, q2 = K["k1"][i] * max(c, 0.0) ** K["a"][i], K["k2"][i] * max(c, 0.0) ** K["b"][i]
            return c - tau * (feed - q1 - q2)
        return brentq(g, 0.0, C0, xtol=1e-300, rtol=1e-15)

    cg = root(1, r1[0])
    ch = root(2, K["k1"][1] * cg ** K["a"][1])
    la = tau * K["k1"][2] * ch ** K["a"][2]
    return dict(tau=tau, glc=cg, hmf=ch, la=la, psi=la / C0)


def x_at_psi(K: dict, C0: float, target: float, lo=0.5, hi=0.99999) -> float:
    """Conversion at which Psi_CISTR equals ``target`` (bracketed root, exact route)."""
    return brentq(lambda X: cistr(K, C0, X)["psi"] - target, lo, hi, xtol=1e-16, rtol=1e-15)


def hmf_closed(K: dict, C0h: float, X: float):
    """HMF-only network of the 2006 paper (eqs 6-11) at constant T and acid: ``(Y_LA, t)`` at conversion ``X``.

    With n = b - a, m = 1 - a, k = k2/k1: ``Y = [G(C0) - G(C)]/C0``, ``G(c) = c 2F1(1, 1/n; 1 + 1/n; -k c^n)``;
    ``t = [H(C0) - H(C)]/k1``, ``H(c) = c^m/m 2F1(1, m/n; 1 + m/n; -k c^n)``; ``X = 1`` gives the finite extinction time
    and the yield at full conversion. The third and fourth values are the same quantities by quadrature.
    """
    k1, k2, a, b = K["k1"][2], K["k2"][2], K["a"][2], K["b"][2]
    n, m, kk = b - a, 1.0 - a, k2 / k1
    G = lambda c: c * hyp2f1(1.0, 1.0 / n, 1.0 + 1.0 / n, -kk * c ** n)
    Hh = lambda c: c ** m / m * hyp2f1(1.0, m / n, 1.0 + m / n, -kk * c ** n)
    C = (1.0 - X) * C0h
    Y, t = (G(C0h) - G(C)) / C0h, (Hh(C0h) - Hh(C)) / k1
    # quadrature after the smoothing substitutions c = C0 s^(1/n) (yield) and c = C0 s^(1/m) (time)
    q, pp = 1.0 / n, 1.0 / m
    Yq = quad(lambda s: q * s ** (q - 1.0) / (1.0 + kk * C0h ** n * s), (C / C0h) ** n, 1.0, epsabs=0, epsrel=1e-13, limit=200)[0]
    tq = quad(lambda s: C0h ** m * pp / (k1 * (1.0 + kk * C0h ** n * s ** (pp * n))), (C / C0h) ** m, 1.0,
              epsabs=0, epsrel=1e-13, limit=200)[0]
    return float(Y), float(t), float(Yq), float(tq)


def hmf_selectivity(K: dict, c: float) -> float:
    """Rate selectivity S = R1/R2 of the HMF step (2006 eq 13) at HMF concentration ``c``."""
    return float(K["k1"][2] * c ** K["a"][2] / (K["k2"][2] * c ** K["b"][2]))


def equal_order_sup(K: dict) -> float:
    """Supremum of the equal-order variant: the product of the step selectivities ``k1/(k1 + k2)``."""
    return float(np.prod(K["k1"] / (K["k1"] + K["k2"])))


def sigma(K: dict, c, step: int) -> float:
    """Selectivity of one step, ``1/(1 + (k2/k1) c^(b - a))``, at concentration ``c`` (M)."""
    return float(1.0 / (1.0 + K["k2"][step] / K["k1"][step] * c ** (K["b"][step] - K["a"][step])))


def adverse(P: dict, C0: float, TC: float, CH: float, tend: float = 2e4, dX: float = 0.0):
    """Printed-precision study at 150 C (or ``TC``): one-at-a-time half units, and the linearised adverse corners.

    Each of the 24 printed constants moves by plus and minus half a unit of its last printed digit; the one-at-a-time
    effect is half the difference. The adverse corner moves all 24 together, each in the direction that lowers (or raises)
    the quantity. The quantities are ``[X(Psi = 0.76), tau(Psi = 0.76), tau_x, sup]``, ``tau_x`` being the CISTR residence
    time at which Psi_CISTR equals the PFR supremum.
    """
    def quantities(Q):
        K = kvec(Q, TC, CH)
        sp = pfr_sup(K, C0, tend)
        Xs = x_at_psi(K, C0, 0.76, 0.5, 0.99999)
        Xc = x_at_psi(K, C0, sp, 0.5, 0.9999)
        return np.array([Xs, cistr(K, C0, Xs)["tau"], cistr(K, C0, Xc)["tau"], sp])

    half = P["half"]
    base = quantities(P)
    sens = {}
    for s in STEPS:
        for key, h in half[s].items():
            vals = []
            for sg in (1, -1):
                Q = copy.deepcopy(P)
                Q[s][key] += sg * h
                vals.append(quantities(Q))
            sens[(s, key)] = (vals[0] - vals[1]) / 2.0
    corners = {}
    for j, lab in ((0, "X76_low"), (1, "tau76_low"), (0, "X76_high"), (1, "tau76_high"), (2, "taux_low"), (2, "taux_high")):
        Q = copy.deepcopy(P)
        for (s, key), v in sens.items():
            sgn = -np.sign(v[j]) if lab.endswith("low") else np.sign(v[j])
            Q[s][key] += sgn * half[s][key]
        corners[lab] = quantities(Q)[j]
    return dict(base=base, sens=sens, corners=corners)


def check_rows(P: dict, C0: float = 0.110, adv: dict | None = None) -> dict:
    """The page's own value of every row of ``data/check_values.csv``, by the routes of this module.

    Test condition: 150 C, C_H+ = C_H2SO4 = 1 M, ``C0`` = 0.110 M, isothermal. The HMF-only rows use the 2006 paper's E2H.
    ``adv`` is the ``corners`` dict of ``adverse`` when the caller has it (it costs 49 supremum runs).
    """
    out = {}
    K150, K200 = kvec(P, 150.0, 1.0), kvec(P, 200.0, 1.0)
    for TC, K in ((150, K150), (200, K200)):
        for i, s in enumerate(STEPS):
            out[f"k1{s}_{TC}C_1M"], out[f"k2{s}_{TC}C_1M"] = K["k1"][i], K["k2"][i]
    P06 = modify(P, E2H=P["E2H_G06"])
    Kh = kvec(P06, 140.0, 1.0)
    Y90, t90, _, _ = hmf_closed(Kh, 0.1, 0.9)
    Yi, ti, _, _ = hmf_closed(Kh, 0.1, 1.0)
    out.update({"hmf_t90_min_140C_1M_0p1M": t90, "hmf_YLA_X90_140C_1M_0p1M": Y90,
                "hmf_t_extinction_min_140C_1M_0p1M": ti, "hmf_YLA_inf_140C_1M_0p1M": Yi})
    for H in (0.05, 0.1, 0.5):
        out[f"hmf_t90_min_140C_{H:g}M_0p1M"] = hmf_closed(kvec(P06, 140.0, H), 0.1, 0.9)[1]
    out["hmf_S_eq13_140C_1M_0p1M"] = hmf_selectivity(Kh, 0.1)
    for TC in (98, 181):
        out[f"hmf_YLA_inf_{TC}C_1M_0p1M_E2H111"] = hmf_closed(kvec(P06, TC, 1.0), 0.1, 1.0)[0]
        out[f"hmf_YLA_inf_{TC}C_1M_0p1M_E2H111p3"] = hmf_closed(kvec(P, TC, 1.0), 0.1, 1.0)[0]
    s100 = batch(K150, C0, 100.0).y[:, -1] / C0
    for i, nm in enumerate(("CEL", "GLC", "HMF", "LA")):
        out[f"pfr_{nm}_over_C0_tau100"] = s100[i]
    for idx, nm in ((1, "GLC"), (2, "HMF")):
        t, y = maximum(K150, C0, idx, 300.0)
        out[f"pfr_{nm}_max_t_min"], out[f"pfr_{nm}_max_over_C0"] = t, y / C0
    for X, lab in ((0.99, "X99"), (0.999, "X999")):
        t, y = pfr_at_X(K150, C0, X)
        out[f"pfr_tau_min_{lab}"], out[f"pfr_YLA_{lab}"] = t, y[3] / C0
    out["pfr_YLA_sup_150C"] = sup150 = pfr_sup(K150, C0, 2e4)
    t, y = pfr_at_X(K200, C0, 0.99)
    out["pfr_tau_min_X99_200C"], out["pfr_YLA_X99_200C"] = t, y[3] / C0
    out["pfr_YLA_sup_200C"] = sup200 = pfr_sup(K200, C0, 2e3)
    for TC in (150, 200):
        t, y = pfr_at_X(kvec(P, TC, 0.1), C0, 0.99)
        out[f"pfr_tau_min_X99_{TC}C_0p1M"], out[f"pfr_YLA_X99_{TC}C_0p1M"] = t, y[3] / C0
    C4, K4 = 0.50, kvec(P, 200.0, 0.05)
    t, y = maximum(K4, C4, 1, 120.0)
    out["fig4_GLC_max_t_min_isothermal"], out["fig4_GLC_max_over_C0_isothermal"] = t, y / C4
    out["fig4_HMF_max_over_C0_isothermal"] = maximum(K4, C4, 2, 120.0)[1] / C4
    for h in (0.596, 0.359):
        Tt = heatup(200.0 + K0, 298.15, h)
        t, y = maximum(K4, C4, 1, 120.0, kfun=lambda tt: kpair(P, Tt(tt), 0.05))
        out[f"fig4_GLC_max_t_min_h{h:g}"], out[f"fig4_GLC_max_over_C0_h{h:g}"] = t, y / C4
    for X, lab in ((0.9, "X90"), (0.99, "X99"), (0.999, "X999")):
        c = cistr(K150, C0, X)
        out[f"cistr_psiLA_{lab}"], out[f"cistr_tau_min_{lab}"] = c["psi"], c["tau"]
        if lab == "X99":
            out["cistr_GLC_over_C0_X99"], out["cistr_HMF_over_C0_X99"] = c["glc"] / C0, c["hmf"] / C0
    for target, lab in ((0.755, "75p5"), (0.76, "76"), (0.765, "76p5")):
        Xs = x_at_psi(K150, C0, target, 0.99, 0.9999)
        out[f"cistr_X_at_psi{lab}"], out[f"cistr_tau_min_at_psi{lab}"] = Xs, cistr(K150, C0, Xs)["tau"]
        if lab == "76":
            t, y = pfr_at_X(K150, C0, Xs)
            out["pfr_YLA_at_X_psi76"], out["pfr_tau_min_at_X_psi76"] = y[3] / C0, t
    Xx = x_at_psi(K150, C0, sup150)
    out["cross_X_150C"], out["cross_tau_min_150C"] = Xx, cistr(K150, C0, Xx)["tau"]
    out["cistr_psiLA_X99_200C"] = cistr(K200, C0, 0.99)["psi"]
    Xx2 = x_at_psi(K200, C0, sup200)
    out["cross_X_200C"], out["cross_tau_min_200C"] = Xx2, cistr(K200, C0, Xx2)["tau"]
    Ke = kvec(modify(P, C0, equal_orders=True), 150.0, 1.0)
    out["equal_orders_pfr_sup_150C"] = equal_order_sup(Ke)
    out["equal_orders_cistr_psiLA_X999"] = cistr(Ke, C0, 0.999)["psi"]
    Ks = kvec(modify(P, swap_orders_GH=True), 150.0, 1.0)
    out["swapped_orders_cistr_psiLA_X99"] = cistr(Ks, C0, 0.99)["psi"]
    out["swapped_orders_pfr_YLA_X99"] = pfr_at_X(Ks, C0, 0.99)[1][3] / C0
    adv = adv if adv is not None else adverse(P, C0, 150.0, 1.0)["corners"]
    out["adverse_low_X_psi76_150C"], out["adverse_low_tau_psi76_150C"] = adv["X76_low"], adv["tau76_low"]
    out["adverse_low_tau_cross_150C"], out["adverse_high_tau_cross_150C"] = adv["taux_low"], adv["taux_high"]
    return out

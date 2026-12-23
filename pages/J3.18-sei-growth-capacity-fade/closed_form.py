"""Closed forms and printed arithmetic for the SEI growth page (Pinson & Bazant 2013, Ploehn et al. 2004).

Everything here is a formula or arithmetic on printed numbers: Pinson's eqs. [3]-[4], [9] and the
unnumbered forms of pp. A248-A249; Ploehn's eqs. 23-26; the page's O(eps) perturbation of the
moving-boundary model (EQUATIONS C4) and its quasi-steady sphere (C5). The printed numbers enter as
strings (``printed``), so their half units follow from the digits. Every function takes the
parameter dictionary it needs, so a break row is one call with one value changed. No plotting,
no data loading.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import erf
from pymrm.checks import find_roots

# Constants (CHOSEN: neither paper prints them)
F_CONST = 96485.33212        # C/mol, CODATA 2018
R_GAS = 8.314462618          # J/(mol K), CODATA 2018
CAL = 4184.0                 # J per kcal (1 cal = 4.184 J)
K_B = 8.617333262e-5         # eV/K, CODATA 2018
T_ZERO = 273.15              # K at 0 C
Q_GRAPHITE = 372.0           # mAh/g, LiC6 (handbook value)
RHO_GRAPHITE = 2.26e6        # g/m3 (handbook value)
M_LI2CO3 = 2 * 6.94 + 12.011 + 3 * 15.999   # g/mol, 73.888 (Li2CO3; Ploehn prints c_P in g/cm3)
YEAR = 365.25 * 86400.0      # s
T_GRID = 10.0 ** (np.arange(-30, 41) / 10.0)   # CHOSEN output grid of t^, 10 per decade, 1e-3 to 1e4
T_NAMED = (0.1, 1.0, 10.0, 100.0, 1000.0)


# ---------------------------------------------------------------- printed strings
def half_unit(text):
    """Half a unit in the last printed digit of a number string ('2.636e-3' gives 5e-7)."""
    mant, _, expo = text.lower().partition("e")
    dec = len(mant.split(".")[1]) if "." in mant else 0
    return 0.5 * 10.0 ** (-dec) * 10.0 ** (int(expo) if expo else 0)


def printed(pinson, table1, table3):
    """Collect the printed strings of the three data files into one dictionary of (value, half unit)
    pairs in SI units (m, s, mol, m3, J), keyed by short names."""
    P = {}
    pin = pinson.set_index("key")["value"]
    unit = {"m_LiF": 1e-3, "rho_LiF": 1e3, "c_bulk": 1e3, "R_particle": 1e-6, "D_15C": 1e-4, "D_60C": 1e-4,
            "E_act": 1.0, "fade_slow": 1.0, "fade_fast": 1.0, "T_cold": 1.0, "T_hot": 1.0}
    for k, f in unit.items():
        P[k] = (float(pin[k]) * f, half_unit(pin[k]) * f)
    for k in ("crate_slow", "crate_fast"):
        num, den = pin[k].split("/")
        P[k] = (float(num) / float(den), 0.0)
    P["days_fit"], P["days_predict"] = (float(pin["accel_fit_days"]), 0.0), (float(pin["accel_predict_days"]), 0.0)
    t1 = table1.set_index("key")
    for cell in ("HE", "MP"):
        P[f"c_eq_{cell}"] = (float(t1.loc["c_eq", cell]) * 1e6, half_unit(t1.loc["c_eq", cell]) * 1e6)   # mol/cm3 -> mol/m3
        P[f"lam_{cell}"] = (float(t1.loc["lambda", cell]), half_unit(t1.loc["lambda", cell]))
        P[f"A_anode_{cell}"] = (float(t1.loc["A_anode", cell]), 0.0)
        P[f"cP_mass_{cell}"] = (float(t1.loc["c_P", cell]) * 1e6, half_unit(t1.loc["c_P", cell]) * 1e6)  # g/cm3 -> g/m3
        P[f"Z_P_{cell}"] = (float(t1.loc["Z_P", cell]), 0.0)
        for T in (15, 30, 40, 60):
            v = t1.loc[f"Q0_{T}C", cell]
            if isinstance(v, str) and v.strip():
                P[f"Q0_{cell}_{T}"] = (float(v), half_unit(v))
    for r in table3.itertuples():
        if r.quantity == "D_S":
            P[f"D_{r.cell}_{int(float(r.T_C))}"] = (float(r.value) * 1e-23, half_unit(r.value) * 1e-23)
        elif r.quantity in ("D_S0", "E_a"):
            P[f"{r.quantity}_{r.cell}"] = (float(r.value), half_unit(r.value))
        else:
            P[f"R2_{r.cell}_{int(float(r.T_C))}"] = (float(r.value), half_unit(r.value))
    return P


def val(P, key):
    """The printed value of ``key`` (SI)."""
    return P[key][0]


def corner_range(fun, centres, halves):
    """Smallest and largest ``fun`` over every corner centre +/- half unit of the inputs."""
    out = [fun(*(c + s * h for c, s, h in zip(centres, signs, halves)))
           for signs in itertools.product((-1.0, 1.0), repeat=len(centres))]
    return min(out), max(out)


# ---------------------------------------------------------------- Pinson eqs. [3], [4], [9]
def molar_volume(P):
    """V = m / rho, the SEI molar volume of Pinson's LiF (m3/mol)."""
    return val(P, "m_LiF") / val(P, "rho_LiF")


def s_eq3(t_hat):
    """Pinson eq. [3] in the page's scales (s^ = s k / D, t^ = t eps k^2 / D): sqrt(1 + 2 t^) - 1."""
    t = np.asarray(t_hat, dtype=float)
    return 2.0 * t / (np.sqrt(1.0 + 2.0 * t) + 1.0)       # the same value without cancellation at small t^


def s_eq4_leading(P, D, t):
    """Leading term of Pinson eq. [4], sqrt(2 c m D t / rho), in m."""
    return math.sqrt(2.0 * val(P, "c_bulk") * molar_volume(P) * D * t)


def two_point_E_eV(D_cold, D_hot, T_cold_C, T_hot_C):
    """Activation energy (eV) of eq. [9] through two (T, D) points."""
    return K_B * math.log(D_hot / D_cold) / (1.0 / (T_cold_C + T_ZERO) - 1.0 / (T_hot_C + T_ZERO))


def liu_pair_E(P, T_hot=None):
    """E from Pinson's two printed D (p. A244) and its corner range over the half units of both D.
    ``T_hot`` replaces the printed 60 C (break row)."""
    Th = val(P, "T_hot") if T_hot is None else T_hot
    Tc = val(P, "T_cold")
    f = lambda d1, d2: two_point_E_eV(d1, d2, Tc, Th)                      # noqa: E731
    lo, hi = corner_range(f, (val(P, "D_15C"), val(P, "D_60C")), (P["D_15C"][1], P["D_60C"][1]))
    return f(val(P, "D_15C"), val(P, "D_60C")), lo, hi


# ---------------------------------------------------------------- Ploehn eqs. 23-25
def c_P_molar(P, cell="MP", M_P=M_LI2CO3, mass=None):
    """c_P in mol/m3 from the printed 2.11 g/cm3 and the CHOSEN molar mass."""
    return (val(P, f"cP_mass_{cell}") if mass is None else mass) / M_P


def eps_cell(P, cell, M_P=M_LI2CO3):
    """eps = c_eq / c_P for one of Ploehn's cells."""
    return val(P, f"c_eq_{cell}") / c_P_molar(P, cell, M_P)


def lam_eq23(eps, route="eq23", stefan_factor=2.0):
    """Ploehn's growth constant: the root of lambda exp(lambda^2) erf(lambda) = eps / sqrt(pi) (eq. 23),
    found with find_roots on [0.5, 2] sqrt(eps/2). ``route='quasi_steady'`` returns Pinson's sqrt(eps/2)
    (break row of K1). ``stefan_factor`` is the 2 of the Stefan row 2 lambda^2 + eps c'(1) = 0."""
    if route == "quasi_steady":
        return math.sqrt(eps / 2.0)
    q = math.sqrt(eps / 2.0)
    g = lambda lam: (stefan_factor / 2.0) * math.sqrt(math.pi) * lam * math.exp(lam * lam) * erf(lam) - eps   # noqa: E731
    roots = find_roots(g, 0.5 * q, 2.0 * q, xtol=1e-15)["roots"]
    if len(roots) != 1:
        raise ValueError(f"eq. 23: {len(roots)} roots on [0.5, 2] sqrt(eps/2)")
    return float(roots[0])


def lam_limit_over_eps(eps, stefan_factor=2.0):
    """K7: the large-time limit of (s / s_eq3 - 1) / eps from eq. 23, (lambda / sqrt(eps / 2) - 1) / eps
    (-1/6 to first order in eps). ``stefan_factor=1`` is the break row."""
    return (lam_eq23(eps, stefan_factor=stefan_factor) / math.sqrt(eps / 2.0) - 1.0) / eps


def lam_check(P, cell, route="eq23", M_P=M_LI2CO3):
    """K1: eq. 23 lambda at the printed c_eq, c_P, its corner range, and the distance of the
    quasi-steady value from the range in half-widths (the range widened by the printed lambda's half unit)."""
    ceq, hce = P[f"c_eq_{cell}"]
    cpm, hcp = P[f"cP_mass_{cell}"]
    lam = lambda a, b: lam_eq23(a / (b / M_P), route)                       # noqa: E731
    lo, hi = corner_range(lam, (ceq, cpm), (hce, hcp))
    h = P[f"lam_{cell}"][1]
    lam_c, lam_p = lam(ceq, cpm), val(P, f"lam_{cell}")
    qs = math.sqrt(eps_cell(P, cell, M_P) / 2.0)
    return {"lam": lam_c, "lo": lo, "hi": hi, "printed": lam_p, "qs": qs,
            "inside": bool(lo - h <= lam_p <= hi + h),
            "inside_margin": min(lam_p - (lo - h), (hi + h) - lam_p) / ((hi - lo) / 2 + h),
            "qs_distance": (qs - (hi + h)) / ((hi - lo) / 2 + h)}


def similarity_profile(lam, eta):
    """Ploehn eq. 22 in eta = z / L: c / c_eq = 1 - erf(lam eta) / erf(lam)."""
    return 1.0 - erf(lam * np.asarray(eta)) / erf(lam)


def capacity_loss_eq25(P, cell, D, t, lam=None, M_P=M_LI2CO3, T_Q0=15):
    """Ploehn eq. 25: x = 2 Z_P c_P A_anode lambda sqrt(D t) / N0, N0 = Q0 3600 / F (moles of Li)."""
    lam = lam_eq23(eps_cell(P, cell, M_P)) if lam is None else lam
    N0 = val(P, f"Q0_{cell}_{T_Q0}") * 3600.0 / F_CONST
    return 2.0 * val(P, f"Z_P_{cell}") * c_P_molar(P, cell, M_P) * val(P, f"A_anode_{cell}") * lam * math.sqrt(D * t) / N0


# ---------------------------------------------------------------- Ploehn eq. 26 (Arrhenius)
def arrhenius_fit(T_C, D, T0=T_ZERO, log=np.log):
    """Unweighted least squares of ln D on 1/T (CHOSEN; two points give the line through them).
    Returns (E_a in kcal/mol, D0 in m2/s). ``log=np.log10`` is the break row of K3 (the slope is then
    read as if it were natural)."""
    x = 1.0 / (np.asarray(T_C, dtype=float) + T0)
    b, a = np.polyfit(x, log(np.asarray(D, dtype=float)), 1)
    return -b * R_GAS / CAL, float(np.exp(a))


def arrhenius_D(Ea_kcal, D0, T_C, T0=T_ZERO):
    """D_S = D0 exp(-E_a / (R T)), eq. 26."""
    return D0 * np.exp(-Ea_kcal * CAL / (R_GAS * (np.asarray(T_C, dtype=float) + T0)))


def table3_fit(P, cell, temps=None, T0=T_ZERO, log=np.log):
    """K3: E_a and D0 from Table III's D_S of one cell, with the corner ranges over the half units."""
    temps = {"HE": (30, 60), "MP": (15, 30, 40, 60)}[cell] if temps is None else tuple(temps)
    D = [val(P, f"D_{cell}_{T}") for T in temps]
    H = [P[f"D_{cell}_{T}"][1] for T in temps]
    Ea, D0 = arrhenius_fit(temps, D, T0, log)
    cor = [arrhenius_fit(temps, [d + s * h for d, s, h in zip(D, sg, H)], T0, log)
           for sg in itertools.product((-1.0, 1.0), repeat=len(D))]
    return {"Ea": Ea, "D0": D0, "Ea_lo": min(c[0] for c in cor), "Ea_hi": max(c[0] for c in cor),
            "D0_lo": min(c[1] for c in cor), "D0_hi": max(c[1] for c in cor), "temps": temps,
            "resid": {T: float(arrhenius_D(Ea, D0, T, T0) / d - 1) for T, d in zip(temps, D)}}


def overlap(lo, hi, centre, half):
    """Overlap (>= 0) or gap (< 0) of [lo, hi] with [centre - half, centre + half], in units of half."""
    return (min(hi, centre + half) - max(lo, centre - half)) / half


def area_factor(P, T, area_power=2):
    """K2: the carbon-area factor that equalises the HE and MP diffusivities at T. Under eq. 25 the fitted
    D scales as A^-2, so the factor is (D_HE / D_MP)^(1/2); ``area_power=1`` is the break row."""
    f = lambda a, b: (a / b) ** (1.0 / area_power)                          # noqa: E731
    c = (val(P, f"D_HE_{T}"), val(P, f"D_MP_{T}"))
    lo, hi = corner_range(f, c, (P[f"D_HE_{T}"][1], P[f"D_MP_{T}"][1]))
    return f(*c), lo, hi


def extrapolate_15C(P, T_target=15, fit_temps=(30, 40, 60), cell="MP"):
    """K4: the Arrhenius line of the 30-60 C diffusivities evaluated at ``T_target`` against the printed
    15 C value, with its corner range over the half units of all four printed D."""
    temps = tuple(fit_temps)

    def ratio(*D):
        Ea, D0 = arrhenius_fit(temps, D[:-1])
        return float(arrhenius_D(Ea, D0, T_target) / D[-1])

    keys = [f"D_{cell}_{T}" for T in temps] + [f"D_{cell}_15"]
    c, h = [val(P, k) for k in keys], [P[k][1] for k in keys]
    lo, hi = corner_range(ratio, c, h)
    Ea, D0 = arrhenius_fit(temps, c[:-1])
    return {"ratio": ratio(*c), "lo": lo, "hi": hi, "Ea": Ea, "D_pred": float(arrhenius_D(Ea, D0, T_target))}


def arrhenius_miss_over_se(P, fit_temps=(30, 40, 60), T_target=15, cell="MP"):
    """K4: ln of the printed D at 15 C minus the line's prediction at ``T_target``, over the prediction standard
    error s sqrt(1 + 1/n + (x0 - xbar)^2 / Sxx) of the unweighted line of ln D on 1/T (s from the n - 2 residual
    degrees of freedom). Only the printed strings enter."""
    x = 1.0 / (np.asarray(fit_temps, dtype=float) + T_ZERO)
    y = np.log([val(P, f"D_{cell}_{T}") for T in fit_temps])
    b, a = np.polyfit(x, y, 1)
    n = len(x)
    s = math.sqrt(float(np.sum((y - (a + b * x)) ** 2)) / (n - 2))
    x0 = 1.0 / (T_target + T_ZERO)
    se = s * math.sqrt(1.0 + 1.0 / n + (x0 - x.mean()) ** 2 / float(np.sum((x - x.mean()) ** 2)))
    return float((math.log(val(P, f"D_{cell}_15")) - (a + b * x0)) / se)


def fig8_loss_pct(capacity, Q0):
    """Capacity loss (%) of a capacity read from Pinson's Fig. 8 against the initial capacity Q0 (same unit)."""
    return 100.0 * (1.0 - capacity / Q0)


# ---------------------------------------------------------------- Pinson p. A248 (fresh surface)
def per_cycle_exponent(P, tau_ratio=None):
    """K5: per-cycle fade proportional to tau^n with tau proportional to 1 / C-rate (CHOSEN reading of
    'total charge and discharge time'); n from the two printed fade rates and its corner range.
    ``tau_ratio`` replaces tau_slow / tau_fast = (1/15) / (1/4) inverted (break row: 4/15)."""
    r = val(P, "crate_fast") / val(P, "crate_slow") if tau_ratio is None else tau_ratio
    f = lambda a, b: math.log(a / b) / math.log(r)                          # noqa: E731
    c, h = (val(P, "fade_slow"), val(P, "fade_fast")), (P["fade_slow"][1], P["fade_fast"][1])
    lo, hi = corner_range(f, c, h)
    return f(*c), lo, hi


def offset_for_ratio(P):
    """The offset D/k, as a fraction of the diffusion term at the fast rate, with which Pinson's per-cycle rule
    sqrt(2 c m D tau / rho) - D/k gives the printed ratio of the fade rates (tau proportional to 1 / C-rate)."""
    q = math.sqrt(val(P, "crate_fast") / val(P, "crate_slow"))
    ratio = val(P, "fade_slow") / val(P, "fade_fast")
    return (ratio - q) / (ratio - 1.0)                    # (q - x) / (1 - x) = ratio


# ---------------------------------------------------------------- Pinson p. A249 (unstable SEI)
def unstable_q(theta, ln_sign=1.0):
    """The printed Q(t) in q = (Q0 - Q) / (A sqrt(rho c D t0 / m)), theta = t / t0:
    q = theta + ln(1 + sqrt(1 - exp(-2 theta))). ``ln_sign=-1`` flips the sign inside the log (break row)."""
    th = np.asarray(theta, dtype=float)
    return th + np.log(1.0 + ln_sign * np.sqrt(-np.expm1(-2.0 * th)))


def unstable_q_ode(thetas):
    """The same q from eqs. [10]-[11] with f = s / t0 and k -> infinity, integrated by scipy:
    with sigma = s / sqrt(eps D t0) as the variable, d theta / d sigma = sigma / (1 - sigma^2) and
    dq / d sigma = 1 / (1 - sigma^2), regular at sigma = 0. theta(sigma) is found with find_roots."""
    sig_max = math.sqrt(-math.expm1(-2.0 * max(thetas))) * (1 + 1e-12)
    sig_max = min(sig_max, 1 - 1e-15)
    sol = solve_ivp(lambda s, y: [s / (1 - s * s), 1 / (1 - s * s)], (0.0, sig_max), [0.0, 0.0],
                    method="DOP853", rtol=1e-13, atol=1e-15, dense_output=True)
    if sol.status != 0:
        raise RuntimeError(sol.message)
    out = []
    for th in thetas:
        r = find_roots(lambda s: sol.sol(s)[0] - th, 0.0, sig_max, xtol=1e-15)["roots"]
        if len(r) != 1:
            raise ValueError(f"theta = {th}: {len(r)} roots")
        out.append(float(sol.sol(r[0])[1]))
    return np.array(out)


def unstable_long_rate(dk_over_s):
    """Long-term fade rate of eqs. [10]-[11] with f = s / t0 at a finite k, over its value for k -> infinity.
    The steady thickness solves s^2 + (D/k) s = eps D t0; ``dk_over_s`` is D/k over the k -> infinity thickness."""
    x = 0.5 * dk_over_s
    return math.sqrt(1.0 + x * x) - x


# ---------------------------------------------------------------- the page's model, closed forms
def pert_rate(s, eps, fill=1.0):
    """C4: d s^ / d t^ = 1/(1 + s) + eps (G/6 + b) + O(eps^2), planar, with G = (s/(1+s))^3 and
    b = -[G (3 + s)/6 + fill s/(1+s)^2] / (1 + s)."""
    G = (s / (1 + s)) ** 3
    b = -(G * (3 + s) / 6 + fill * s / (1 + s) ** 2) / (1 + s)
    return 1 / (1 + s) + eps * (G / 6 + b), G, b


def pert_profile(s, eps, xi):
    """C4 profile c^(xi) = 1 - s zeta/(1+s) + eps (G zeta^3/6 + b zeta), zeta = 1 - xi."""
    _, G, b = pert_rate(s, eps)
    z = 1.0 - np.asarray(xi)
    return 1 - s * z / (1 + s) + eps * (G * z ** 3 / 6 + b * z)


def pert_cell_means(s, eps, xf):
    """Cell means of the C4 profile on faces ``xf`` (exact: the profile is a cubic in zeta)."""
    _, G, b = pert_rate(s, eps)
    za, zb = 1.0 - xf[:-1], 1.0 - xf[1:]
    m1 = 0.5 * (za + zb)
    m3 = 0.25 * (za ** 2 + zb ** 2) * (za + zb)
    return 1 - s * m1 / (1 + s) + eps * (G * m3 / 6 + b * m1)


def s_pert(eps, t_out, fill=1.0):
    """C4 integrated by DOP853 from s^(0) = 0 (scipy route; the page's second route for the gap)."""
    t_out = np.atleast_1d(np.asarray(t_out, dtype=float))
    sol = solve_ivp(lambda t, y: [pert_rate(y[0], eps, fill)[0]], (0.0, float(t_out[-1])), [0.0],
                    t_eval=t_out, method="DOP853", rtol=1e-13, atol=1e-16)
    if sol.status != 0:
        raise RuntimeError(sol.message)
    return sol.y[0]


def sphere_qs_time(s, Rh, growth="outward"):
    """C5: t^ at which the quasi-steady sphere (eps -> 0) reaches s^, outward or inward growth."""
    if growth == "outward":
        return s + s * s * (0.5 + 1.0 / Rh) + s ** 3 * (1.0 / (3 * Rh) + 1.0 / (3 * Rh * Rh))
    return s + 0.5 * s * s - s ** 3 / (3 * Rh)


def shell_volume(s, Rh, growth="outward"):
    """SEI volume per unit graphite area, in units of D/k: ((R+s)^3 - R^3)/(3 R^2) outward, (R^3 - (R-s)^3)/(3 R^2) inward."""
    u = s / Rh
    return s * (1 + u + u * u / 3) if growth == "outward" else s * (1 - u + u * u / 3)


def sphere_qs(t_hat, Rh, growth="outward"):
    """C5 inverted: s^ and the lithium-loss excess over Pinson's planar eq. [3] at t^ (find_roots)."""
    hi = 2.0 * math.sqrt(2.0 * t_hat) + 2.0
    r = find_roots(lambda s: sphere_qs_time(s, Rh, growth) - t_hat, 0.0, hi, xtol=1e-13)["roots"]
    if len(r) != 1:
        raise ValueError(f"C5: {len(r)} roots at t^ = {t_hat}")
    s = float(r[0])
    return s, shell_volume(s, Rh, growth) / float(s_eq3(t_hat)) - 1.0


def c5_excess_pct(P, D, years=10.0, t_c=3600.0):
    """C5: the lithium-loss excess (%) of an outward-growing sphere over the planar eq. [3] after ``years``, for a
    diffusivity ``D`` (m2/s) and the time scale ``t_c`` (s)."""
    return 100.0 * sphere_qs(years * YEAR / (2.0 * t_c), sphere_scales(P, D, t_c)[1])[1]


def plain_law_excess_pct(years, t_c):
    """The square root of time without the term D/k over eq. [3], minus 1 (%), after ``years`` at the time scale t_c (s)."""
    t = years * YEAR / (2.0 * t_c)
    return 100.0 * (math.sqrt(2.0 * t) / float(s_eq3(t)) - 1.0)


def graphite_layer_equivalent(P, q=Q_GRAPHITE):
    """SEI volume per unit graphite area (m) that holds all the lithium a graphite sphere of Pinson's radius can store
    (one Li per LiF): V (R / 3) rho_graphite q / F."""
    return molar_volume(P) * val(P, "R_particle") / 3.0 * RHO_GRAPHITE * q * 3.6 / F_CONST


def excess_at_lithium_fraction(P, fraction, q=Q_GRAPHITE):
    """C5 for diffusion-limited growth (k -> infinity): the lithium-loss excess (%) of the outward-growing sphere over
    the plane at the moment when the SEI holds ``fraction`` of the lithium the graphite can store. With u = s / R the
    volume per area over R is u + u^2 + u^3/3 and the plane has reached sqrt(u^2 + 2 u^3 / 3) in the same time, so D,
    k and time drop out, and R too because the graphite volume per area scales with it."""
    v = fraction * graphite_layer_equivalent(P, q) / val(P, "R_particle")
    u = (1.0 + 3.0 * v) ** (1.0 / 3.0) - 1.0
    return 100.0 * (v / math.sqrt(u * u + 2.0 * u ** 3 / 3.0) - 1.0)


def sphere_scales(P, D, t_c=3600.0):
    """D/k = sqrt(2 eps t_c D) (from t_c = rho D / (2 c m k^2)) and R^ = R k / D."""
    eps = val(P, "c_bulk") * molar_volume(P)
    dk = math.sqrt(2.0 * eps * t_c * D)
    return dk, val(P, "R_particle") / dk


def check_rows_closed(P):
    """Every closed-form and printed-arithmetic row of data/check_values.csv (the P, L, A, S, U, G-closed rows)."""
    rows = {}
    V = molar_volume(P)
    eps = val(P, "c_bulk") * V
    rows["P_V_m3_per_mol"], rows["P_eps"] = V, eps
    for T, key in ((15, "D_15C"), (60, "D_60C")):
        for yr in (1, 10):
            rows[f"P_s_sqrt_{T}C_{yr}yr_nm"] = 1e9 * s_eq4_leading(P, val(P, key), yr * YEAR)
    E, lo, hi = liu_pair_E(P)
    rows["P_E_liu_pair_eV"], rows["P_E_liu_pair_eV_lo"], rows["P_E_liu_pair_eV_hi"] = E, lo, hi
    Tc, Th = val(P, "T_cold") + T_ZERO, val(P, "T_hot") + T_ZERO
    rows["P_D_ratio_60_15_at_0p52eV"] = math.exp(val(P, "E_act") / K_B * (1 / Tc - 1 / Th))
    rows["P_D_ratio_60_15_printed"] = val(P, "D_60C") / val(P, "D_15C")
    Eb, lob, _ = liu_pair_E(P, T_hot=50.0)
    rows["P_E_liu_pair_break_T50C_eV"], rows["P_E_liu_pair_break_T50C_eV_lo"] = Eb, lob
    rows["L_M_Li2CO3_g_per_mol"] = M_LI2CO3
    rows["L_cP_mol_per_m3"] = c_P_molar(P)
    for cell in ("HE", "MP"):
        k = lam_check(P, cell)
        e = eps_cell(P, cell)
        rows[f"L_eps_{cell}"] = e
        rows[f"L_lam_{cell}_eq23"], rows[f"L_lam_{cell}_eq23_lo"], rows[f"L_lam_{cell}_eq23_hi"] = k["lam"], k["lo"], k["hi"]
        rows[f"L_lam_{cell}_printed"] = k["printed"]
        rows[f"L_lam_{cell}_rel_to_printed"] = k["lam"] / k["printed"] - 1
        rows[f"L_lam_{cell}_quasi_steady"] = k["qs"]
        rows[f"L_lam_{cell}_qs_rel_to_printed"] = k["qs"] / k["printed"] - 1
        rows[f"L_lam_{cell}_qs_distance_over_halfwidth"] = k["qs_distance"]
        rows[f"L_D_qs_over_exact_{cell}"] = 2 * k["lam"] ** 2 / e
        rows[f"L_lam_{cell}_break_MEC"] = lam_eq23(eps_cell(P, cell, M_P=88.062))
    lp = lam_eq23(eps)
    rows["L_lam_P_eq23"], rows["L_lam_P_over_qs"] = lp, lp / math.sqrt(eps / 2)
    rows["L_cprofile_P_eta_half"] = float(similarity_profile(lp, 0.5))
    rows["L_cgrad_P_eta_1"] = -2 * lp * math.exp(-lp * lp) / (math.sqrt(math.pi) * erf(lp))
    rows["L_slope_P_exact"], rows["L_slope_P_quasi_steady"] = 2 * lp / math.sqrt(eps), math.sqrt(2.0)
    for cell in ("HE", "MP"):
        f = table3_fit(P, cell)
        for k in ("Ea", "D0"):
            rows[f"A_{cell}_{k}_kcal" if k == "Ea" else f"A_{cell}_D0"] = f[k]
            rows[f"A_{cell}_{k}_kcal_lo" if k == "Ea" else f"A_{cell}_D0_lo"] = f[k + "_lo"]
            rows[f"A_{cell}_{k}_kcal_hi" if k == "Ea" else f"A_{cell}_D0_hi"] = f[k + "_hi"]
        rows[f"A_{cell}_Ea_kcal_T273"] = table3_fit(P, cell, T0=273.0)["Ea"]
    rows["A_HE_Ea_kcal_break_log10"] = table3_fit(P, "HE", log=np.log10)["Ea"]
    for T, r in table3_fit(P, "MP")["resid"].items():
        rows[f"A_MP_resid_{T}C"] = r
    rows["A_MP_Ea_kcal_break_drop15"] = table3_fit(P, "MP", temps=(30, 40, 60))["Ea"]
    for T in (30, 60):
        a, _, ahi = area_factor(P, T)
        rows[f"A_ratio_HE_MP_{T}C"] = val(P, f"D_HE_{T}") / val(P, f"D_MP_{T}")
        rows[f"A_area_factor_{T}C"], rows[f"A_area_factor_{T}C_hi"] = a, ahi
        rows[f"A_area_factor_{T}C_break_DpropAinv"] = area_factor(P, T, area_power=1)[0]
    x = extrapolate_15C(P)
    rows["A_MP_3pt_Ea_kcal"], rows["A_MP_3pt_D15_pred"] = x["Ea"], x["D_pred"]
    rows["A_MP_D15_pred_over_printed"], rows["A_MP_D15_pred_over_printed_lo"] = x["ratio"], x["lo"]
    rows["A_MP_D15_pred_over_printed_hi"] = x["hi"]
    rows["A_MP_x15_pred_over_printed"], rows["A_MP_x15_pred_over_printed_hi"] = math.sqrt(x["ratio"]), math.sqrt(x["hi"])
    rows["A_MP_break_Ttarget30_ratio"] = extrapolate_15C(P, T_target=30)["ratio"]
    rows["A_MP_N0_15C_mol"] = val(P, "Q0_MP_15") * 3600 / F_CONST
    t400 = val(P, "days_predict") * 86400.0
    rows["A_MP_x_400d_15C_printedD"] = capacity_loss_eq25(P, "MP", val(P, "D_MP_15"), t400)
    rows["A_MP_x_400d_15C_extrapD"] = capacity_loss_eq25(P, "MP", x["D_pred"], t400)
    rows["A_MP_L_400d_15C_nm"] = 1e9 * 2 * lam_eq23(eps_cell(P, "MP")) * math.sqrt(val(P, "D_MP_15") * t400)
    n, nlo, nhi = per_cycle_exponent(P)
    rows["S_n_printed"], rows["S_n_lo"], rows["S_n_hi"] = n, nlo, nhi
    rows["S_ratio_sqrt_tau"] = math.sqrt(val(P, "crate_fast") / val(P, "crate_slow"))
    rows["S_n_break_inverted_tau_hi"] = per_cycle_exponent(P, tau_ratio=val(P, "crate_slow") / val(P, "crate_fast"))[2]
    qode = unstable_q_ode([0.5, 1.0, 5.0])
    for th, qo in zip((0.5, 1.0, 5.0), qode):
        lab = f"{th:g}"
        rows[f"U_q_closed_theta{lab}"] = float(unstable_q(th))
        rows[f"U_q_ode_theta{lab}"] = qo
    rows["U_q_break_lnminus_theta1"] = float(unstable_q(1.0, ln_sign=-1.0))
    rows["U_long_slope_over_stable_prefactor_t0_1"] = 1 / math.sqrt(2 * 1.0)
    rows["U_printed_reading_1_over_2sqrt_t0_t0_1"] = 1 / (2 * math.sqrt(1.0))
    rows["T_s_eq3_t10"] = float(s_eq3(10.0))
    for T, key in ((15, "D_15C"), (60, "D_60C")):
        dk, Rh = sphere_scales(P, val(P, key))
        rows[f"G_{T}C_D_over_k_nm"], rows[f"G_{T}C_Rhat"] = 1e9 * dk, Rh
        for yr in (1, 3, 10):
            th = yr * YEAR / (2 * 3600.0)
            s, ex = sphere_qs(th, Rh)
            rows[f"G_{T}C_{yr}yr_excess_quasi_steady"], rows[f"G_{T}C_{yr}yr_s_sphere_quasi_steady"] = ex, s
            rows[f"G_{T}C_{yr}yr_u"] = float(s_eq3(th)) / Rh
        dk1, Rh1 = sphere_scales(P, val(P, key), t_c=86400.0)
        rows[f"G_{T}C_10yr_excess_quasi_steady_tc1d"] = sphere_qs(10 * YEAR / (2 * 86400.0), Rh1)[1]
        th = 10 * YEAR / (2 * 3600.0)
        rows[f"G_{T}C_break_inward_10yr_excess_over_2u3"] = sphere_qs(th, Rh, "inward")[1] / (2 * float(s_eq3(th)) / Rh / 3)
    return rows

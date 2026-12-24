"""Ammonia cracking in an isothermal plug-flow reactor whose gas expands (page C2.30).

NH3 -> 0.5 N2 + 1.5 H2. Three parts:

* the first-order plug-flow equation with a constant expansion ``eps``, in closed form both ways
  (``eps = 1``: pure ammonia, one mole gives two; ``eps = 0``: the expansion left out), and its fits;
* the Temkin-Pyzhev law with reverse reaction, by quadrature over the conversion;
* ``Bed``: the same reactor as finite volumes for the three molar flows, solved with pymrm.

Units: Chellappa et al. (2002) g catalyst, h, mol, bar, cal; Di Carlo et al. (2014) mol/(m3 s), bar, J.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, least_squares, linprog
from scipy.special import lambertw

from pymrm import NumJac, construct_convflux_upwind, construct_div, newton
from pymrm.checks import find_roots, observed_orders

R_CAL = 1.98720426      # cal/(mol K), CHOSEN: the 2002 paper prints no value
R_SI = 8.314462618      # J/(mol K)
T_ZERO = 273.15         # K at 0 C
V_M = 0.022414          # m3/mol of gas at 0 C and 101325 Pa, CHOSEN
BASE_C = 620.0          # C, temperature at which fitted rate constants are quoted (CHOSEN)


@dataclass(frozen=True)
class Config:
    """Every constant and choice a break row can change (defaults: the page's values)."""

    eq13: tuple = (3.639e11, 46897.0)    # k0 mol/(g h bar), E cal/mol: Eqs. 13 and 15 of the 2002 paper
    eq16: tuple = (1.309e12, 49229.0)    # the same, Eq. 16
    eps: float = 1.0                     # expansion of the model that counts it
    eps_plain: float = 0.0               # expansion of the model that leaves it out
    e_fixed_exp: float | None = None     # kcal/mol, holds E in the fit with expansion
    swap_constants: bool = False         # sizing: each fitted constant put in the other equation
    pressures: tuple = (1.0, 1.2, 1.43)  # bar, common pressures scored
    p_range: tuple = (0.96, 2.0)         # bar, printed range of the inlet pressure
    k_factor: float = 1.0                # multiplies the printed constant in the run-by-run pressure test
    order_plain: float = 1.5             # order in ammonia of the rival without expansion
    beta_plain: float = 0.27             # exponent of the Temkin-Pyzhev rival without expansion
    march_eps: float | None = None       # expansion of the marched reactor, None: the same as in the closed form
    limit: float = 0.05                  # relative deviation called "off", the paper's 5 %
    wf_err: float | None = None          # reading error of W/F, None: the sidecar's
    k0_ru: float = 1.5e9                 # Eq. 16 of the 2014 paper with the sign of the exponent reversed
    e_ru: float = 117e3                  # J/mol, Table 2 of the 2014 paper
    beta: float = 0.27                   # Table 2 of the 2014 paper
    rate_factor: float = 1.0             # 2.0: rate read per two NH3
    pa_per_bar: float = 1e5              # pressure unit of the kmol and Pa reading
    keq_power: float = 1.0               # 2.0: K of 2 NH3 = N2 + 3 H2 taken as that of one NH3
    fig5: tuple = (0.867, 0.920)         # model points of Fig. 5 of the 2014 paper off equilibrium, DIGITISED
    grid_power: float = 2.0              # bed faces at (j/n)**grid_power
    nu_h2: float = 1.5                   # H2 made per NH3 in the finite volumes
    feed: float = 1.0                    # inlet NH3 flow of the finite volumes
    p_example: float = 1.3               # bar, an example pressure of the runs (not an estimate), CHOSEN
    band: float = 0.005                  # added to the 0.05 of the absolute reading of "within 5 %"
    p_true: tuple = (1.0, 1.5, 2.0)      # bar, pressures of the synthetic data of the circular test
    p_order: float = 1.0                 # order of the synthetic rate in the pressure
    reuse_exponent: float = 1.0          # exponent of (runs pressure)/(new pressure) in the sizing advice
    reuse_conversion: float = 0.95       # conversion of the sizing case


C0 = Config()


# ---------------------------------------------------------------- first order, closed form
def _checked(x, low, high, name):
    """Array of ``x``; raises outside ``[low, high)`` or for nan."""
    x = np.asarray(x, dtype=float)
    if not np.all((x >= low) & (x < high)):
        raise ValueError(f"{name} must be in [{low:g}, {high:g}), got {x}")
    return x


def group(conversion, eps=1.0):
    """k P W/F that gives ``conversion``: ``-(1 + eps) ln(1 - X) - eps X`` (Levenspiel, Eq. 21, p. 103)."""
    x = _checked(conversion, 0.0, 1.0, "conversion")
    _checked(eps, 0.0, np.inf, "eps")
    return -(1 + eps) * np.log1p(-x) - eps * x


def conversion(k, w_f, pressure=1.0, y_feed=1.0):
    """Conversion of a first-order cracker that counts the expansion.

    Parameters
    ----------
    k : float or array
        Rate constant per bar of ammonia, mol/(g h bar), fitted with the expansion counted.
    w_f : float or array
        Catalyst mass over ammonia fed, g h/mol.
    pressure : float
        Total pressure, bar, constant along the bed.
    y_feed : float
        Mole fraction of ammonia in the feed; the rest is inert.
    """
    if not 0 < y_feed <= 1:
        raise ValueError(f"y_feed must be in (0, 1], got {y_feed}")
    u = _checked(k, 0, np.inf, "k") * _checked(w_f, 0, np.inf, "W/F") * _checked(pressure, 0, np.inf, "pressure")
    return conversion_of_group(u * y_feed, eps=y_feed)


def conversion_of_group(u, eps=1.0):
    """Inverse of :func:`group`, by the Lambert W function; ``eps = 0`` gives ``1 - exp(-u)``."""
    u = _checked(u, 0.0, np.inf, "k P W/F")
    if eps == 0:
        return -np.expm1(-u)
    a = eps / (1 + eps)
    return 1 + np.real(lambertw(-a * np.exp(-(u + eps) / (1 + eps)))) / a


def catalyst(k, conversion, pressure=1.0, y_feed=1.0):
    """W/F, g h/mol, for ``conversion`` with the expansion counted; arguments as in :func:`conversion`."""
    if not 0 < y_feed <= 1:
        raise ValueError(f"y_feed must be in (0, 1], got {y_feed}")
    if not (np.all(np.asarray(k) > 0) and np.all(np.asarray(pressure) > 0)):
        raise ValueError("k and pressure must be positive")
    return group(conversion, eps=y_feed) / (np.asarray(k) * np.asarray(pressure) * y_feed)


def equation_factor(conversion, y_feed=1.0):
    """Factor between the two equations at one conversion (pure or diluted ammonia feed).

    It is the catalyst mass with the expansion over the mass without it at equal rate constant, and
    also (rate constant with the expansion, per bar) * pressure * ``y_feed`` over the rate constant without it,
    both from one run at that conversion.
    """
    x = _checked(conversion, 0.0, 1.0, "conversion")
    if np.any(x == 0):
        raise ValueError("the factor needs a conversion above 0")
    return group(x, y_feed) / group(x, 0.0)


def arrhenius(constant, t_c, r=R_CAL, t_zero=T_ZERO):
    """``k0 exp(-E/(R T))`` for ``constant = (k0, E)`` in the units of ``r``."""
    return constant[0] * np.exp(-constant[1] / r / (np.asarray(t_c, dtype=float) + t_zero))


def rms(x):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(x))))


# ---------------------------------------------------------------- fits
def fit(runs, inverse, e_fixed=None):
    """Least squares in the conversion for k at 620 C and E.

    ``runs = (T in C, W/F, X)``; ``inverse`` maps k W/F (at 1 bar) to the conversion.
    Returns a dict with ``k620``, ``E`` (kcal/mol), ``rms``, ``calc`` and ``k(t_c)``.
    """
    t, w, x = (np.asarray(v, dtype=float) for v in runs)
    slope = lambda tc: 1e3 / R_CAL * (1 / (np.asarray(tc) + T_ZERO) - 1 / (BASE_C + T_ZERO))   # noqa: E731
    k = lambda q, tc: np.exp(q[0] - (q[1] if e_fixed is None else e_fixed) * slope(tc))   # noqa: E731
    s = least_squares(lambda q: inverse(k(q, t) * w) - x, [0.0, 48.0] if e_fixed is None else [0.0],
                      xtol=1e-15, ftol=1e-15, gtol=1e-15)
    if not s.success:
        raise RuntimeError(s.message)
    return {"k620": float(np.exp(s.x[0])), "E": float(s.x[1] if e_fixed is None else e_fixed), "rms": rms(s.fun),
            "calc": x + s.fun, "k": lambda tc: k(s.x, tc)}


def first_order(eps):
    """Inverse for :func:`fit`: first order at 1 bar with expansion ``eps``."""
    return lambda u: conversion_of_group(u, eps)


def fit_isotherms(runs, inverse):
    """One free rate constant for each temperature; returns the residuals of all runs."""
    t, w, x = (np.asarray(v, dtype=float) for v in runs)
    res = np.empty_like(x)
    for tc in np.unique(t):
        i = t == tc
        start = np.log(np.median(-np.log1p(-x[i]) / w[i]))
        s = least_squares(lambda q: inverse(np.exp(q[0]) * w[i]) - x[i], [start], xtol=1e-14, ftol=1e-14)   # noqa: B023
        res[i] = s.fun
    return res


def fit_lnk(runs, eps):
    """Arrhenius line through ln k of each run, k = group(X, eps)/(W/F): returns k at 620 C and the rms of ln k."""
    t, w, x = (np.asarray(v, dtype=float) for v in runs)
    inv = 1 / (t + T_ZERO)
    line = np.polyfit(inv, np.log(group(x, eps) / w), 1)
    return float(np.exp(np.polyval(line, 1 / (BASE_C + T_ZERO)))), rms(np.log(group(x, eps) / w) - np.polyval(line, inv))


def fit_weighted(runs, eps):
    """Least squares in X weighted by 1/(1 - X), which counts the ammonia left: k at 620 C and the weighted rms."""
    t, w, x = (np.asarray(v, dtype=float) for v in runs)
    slope = 1e3 / R_CAL * (1 / (t + T_ZERO) - 1 / (BASE_C + T_ZERO))
    s = least_squares(lambda q: (conversion_of_group(np.exp(q[0] - q[1] * slope) * w, eps) - x) / (1 - x), [0.0, 48.0],
                      xtol=1e-15, ftol=1e-15, gtol=1e-15)
    if not s.success:
        raise RuntimeError(s.message)
    return float(np.exp(s.x[0])), rms(s.fun)


def arrhenius_spread(runs, eps):
    """Smallest factor between the largest and smallest k/k_Arrhenius over a free Arrhenius line (Chebyshev fit of ln k).

    ``k = group(X, eps)/(W/F)`` of each run. With a pressure of its own for each run, a first-order equation meets every
    run when this factor does not exceed the ratio of the highest to the lowest pressure allowed.
    """
    t, w, x = (np.asarray(v, dtype=float) for v in runs)
    lk, iv = np.log(group(x, eps) / w), 1e3 / (t + T_ZERO)
    a_ub = np.vstack([np.column_stack([np.ones_like(iv), iv, np.ones_like(iv), np.zeros_like(iv)]),
                      np.column_stack([-np.ones_like(iv), -iv, np.zeros_like(iv), -np.ones_like(iv)])])
    s = linprog([0, 0, -1, 1], A_ub=a_ub, b_ub=np.concatenate([lk, -lk]), bounds=[(None, None)] * 4, method="highs")
    if not s.success:
        raise RuntimeError(s.message)
    return float(np.exp(s.fun))


def isotherm_scores(runs, cfg):
    """rms of one constant per temperature, for each temperature: ``{T: (plain, with expansion)}``."""
    out = {}
    for tc in np.unique(runs[0]):
        sel = tuple(v[runs[0] == tc] for v in runs)
        out[float(tc)] = (rms(fit_isotherms(sel, first_order(cfg.eps_plain))), rms(fit_isotherms(sel, first_order(cfg.eps))))
    return out


def circular_pressure(runs, constant, p_true, cfg):
    """Best common pressure for a plain-equation fit scored with the expansion, on data made with the expansion.

    The data are ``X = conversion_of_group(p_true**p_order * k * W/F, eps)`` with ``k`` the printed constant; the plain
    equation is fitted to them and then scored in the equation with expansion at one pressure for all points.
    """
    t, w, _ = runs
    x = conversion_of_group(p_true ** cfg.p_order * arrhenius(constant, t) * w, cfg.eps)
    f = fit((t, w, x), first_order(cfg.eps_plain))
    e_cal = f["E"] * 1e3
    return best_pressure((t, w, x), (f["k620"] * np.exp(e_cal / R_CAL / (BASE_C + T_ZERO)), e_cal), cfg.eps)


def reuse_case(cfg):
    """Sizing advice for another pressure, tried on synthetic runs (first order with expansion, pressure of the runs ``p_example``).

    The constants are fitted to 16 conversions from 0.82 to 0.995, then the catalyst for ``reuse_conversion`` at another
    pressure is the fitted-equation mass times ``(p_example/p_new)**reuse_exponent``. Returns the sizes over the true
    size for each equation and pressure, and the same without the pressure factor.
    """
    x = np.linspace(0.82, 0.995, 16)
    w = group(x, cfg.eps) / cfg.p_example                  # k = 1 mol/(g h bar)
    k_plain = least_squares(lambda q: conversion_of_group(np.exp(q[0]) * w, cfg.eps_plain) - x, [0.0], xtol=1e-15, ftol=1e-15).x
    k_full = least_squares(lambda q: conversion_of_group(np.exp(q[0]) * w, cfg.eps) - x, [0.0], xtol=1e-15, ftol=1e-15).x
    fitted = {"plain": (cfg.eps_plain, float(np.exp(k_plain[0]))), "with expansion": (cfg.eps, float(np.exp(k_full[0])))}
    out = {}
    for p_new in (5.0, 0.5):
        true = group(cfg.reuse_conversion, cfg.eps) / p_new
        for name, (e, k) in fitted.items():
            mass = group(cfg.reuse_conversion, e) / k
            out[(name, p_new)] = (mass * (cfg.p_example / p_new) ** cfg.reuse_exponent / true, mass / true)
    return out


@lru_cache(maxsize=None)
def tabulated(rate_kind, exponent, eps):
    """Inverse of ``u = int dX / r`` at 1 bar for an irreversible law without a closed form.

    ``rate_kind``: ``"power"``, r = p_NH3**exponent; ``"temkin"``, r = (p_NH3**2 / p_H2**3)**exponent.
    The variable y (X = 1 - exp(-y**3)) makes the integrand smooth at the inlet; X stops at 1 - 1e-7.
    """
    y = np.linspace(0, 16.1 ** (1 / 3), 401)
    gl, wl = np.polynomial.legendre.leggauss(8)
    mid, half = (y[1:] + y[:-1])[:, None] / 2, np.diff(y)[:, None] / 2
    z = mid + half * gl
    x, dx = -np.expm1(-z ** 3), 3 * z ** 2 * np.exp(-z ** 3)
    a, h = (1 - x) / (1 + eps * x), 1.5 * x / (1 + eps * x)
    r = a ** exponent if rate_kind == "power" else (a ** 2 / h ** 3) ** exponent
    u = np.concatenate([[0], np.cumsum(np.sum(dx / r * wl * half, axis=1))])
    line = CubicSpline(np.log(u[1:]), np.log(y[1:]))
    return lambda v: -np.expm1(-np.exp(3 * line(np.log(np.clip(v, u[1], u[-1])))))


# ---------------------------------------------------------------- the 2002 paper: Table 3 and Figs. 1 to 4
def printed_entries(table, cfg=C0, eps=None):
    """Entries of columns b and c of Table 3 that an equation returns within the printed rounding.

    Each entry has its own rounding interval (W/F +-0.005, k0 and E half a printed unit, R 1.987 to
    1.98721, 0 C = 273 to 273.15 K). Returns (number of matches, smallest gap of a column between its
    lowest-lying printed entry and the interval of the equation).
    """
    eps = cfg.eps_plain if eps is None else eps
    t, w = table.T_C.to_numpy(float), table.W_F.to_numpy(float)
    n, gaps = 0, []
    for (k0, e), half, xp in ((cfg.eq13, 5e7, table.X_b.to_numpy()), (cfg.eq16, 5e8, table.X_c.to_numpy())):
        lo = conversion_of_group(arrhenius((k0 - half, e + 0.5), t, 1.987, 273.0) * (w - 0.005), eps)
        hi = conversion_of_group(arrhenius((k0 + half, e - 0.5), t, 1.98721, 273.15) * (w + 0.005), eps)
        n += int(np.sum((lo <= xp + 0.0005) & (hi >= xp - 0.0005)))
        gaps.append(float(np.min(xp - 0.0005 - hi)))
    return n, gaps


def fixed_reading(table, r, t_zero, cfg=C0):
    """Entries of columns b and c returned by Eq. 14 with one R and one zero of the Celsius scale."""
    t, w, n = table.T_C.to_numpy(float), table.W_F.to_numpy(float), []
    for (k0, e), half, xp in ((cfg.eq13, 5e7, table.X_b.to_numpy()), (cfg.eq16, 5e8, table.X_c.to_numpy())):
        lo = -np.expm1(-arrhenius((k0 - half, e + 0.5), t, r, t_zero) * (w - 0.005))
        hi = -np.expm1(-arrhenius((k0 + half, e - 0.5), t, r, t_zero) * (w + 0.005))
        n.append(int(np.sum((lo <= xp + 0.0005) & (hi >= xp - 0.0005))))
    return n


def best_pressure(runs, constant, eps, low=0.1, high=4.0):
    """Common pressure, bar, that a printed constant needs for the least squares in X (one minimum on the range)."""
    t, w, x = runs
    u = arrhenius(constant, t) * w

    def slope(p):
        y = conversion_of_group(p * u, eps)
        return float(np.sum((y - x) * u * (1 - y) / (1 + eps * y)))

    found = find_roots(slope, low, high, n_scan=60)
    if len(found["roots"]) != 1:
        raise RuntimeError(f"expected one stationary pressure, found {found['roots']}")
    return found["roots"][0]


def study_table3(cfg, data):
    """Table 3: the printed columns, the printed constants with expansion, the two refits, the sizing ratios."""
    table = data["table3"]
    runs = tuple(table[c].to_numpy(float) for c in ("T_C", "W_F", "X"))
    t, w, x = runs
    out = {}
    out["entries_matched"] = printed_entries(table, cfg)[0]
    out["expansion_entries"], gaps = printed_entries(table, cfg, cfg.eps)
    out["expansion_min_miss"] = min(gaps)
    off = lambda y: int(np.sum(np.abs(y / x - 1) > cfg.limit))   # noqa: E731
    near = lambda y: float(np.min(np.abs(np.abs(y / x - 1) - cfg.limit)))   # noqa: E731
    k = arrhenius(cfg.eq16, t)
    own = conversion_of_group(k * w, cfg.eps_plain)
    out["off_own"], out["off_own_margin"], out["rms_own"] = off(own), near(own), rms(own - x)
    own_x = own
    for p, tag in zip(cfg.pressures, ("p1", "p2", "p3")):
        y = conversion_of_group(p * k * w, cfg.eps)
        out[f"off_{tag}"], out[f"off_{tag}_margin"], out[f"rms_{tag}"] = off(y), near(y), rms(y - x)
    lo, hi = (conversion_of_group(p * cfg.k_factor * k * w, cfg.eps) for p in cfg.p_range)
    gap = np.minimum(1.05 - lo / x, hi / x - 0.95)
    out["some_pressure"], out["some_pressure_margin"] = int(np.sum(gap >= 0)), float(np.min(np.abs(gap)))
    out["best_pressure"] = best_pressure(runs, cfg.eq16, cfg.eps)
    plain, full = fit(runs, first_order(cfg.eps_plain)), fit(runs, first_order(cfg.eps), cfg.e_fixed_exp)
    out |= {"k_plain": plain["k620"], "k_exp": full["k620"], "E_plain": plain["E"], "E_exp": full["E"],
            "rms_plain": plain["rms"], "rms_exp": full["rms"], "k_ratio": full["k620"] / plain["k620"],
            "rms_ratio": full["rms"] / plain["rms"], "fits": (plain, full)}
    k1, k2 = (full["k"], plain["k"]) if cfg.swap_constants else (plain["k"], full["k"])
    xx, tt = np.linspace(0.8, 0.995, 196)[:, None], np.linspace(540, 690, 31)
    mixed = group(xx, cfg.eps) / group(xx, cfg.eps_plain)
    if not np.all(np.diff(mixed[:, 0]) > 0) and cfg.eps != cfg.eps_plain:
        raise RuntimeError("the factor between the equations is not monotone in the conversion")
    own = mixed * k1(tt) / k2(tt)          # monotone in both variables: the extremes are at the corners
    out |= {"mass_mixed_80": float(mixed[0, 0]), "mass_mixed_995": float(mixed[-1, 0]),
            "mass_own_min": float(own.min()), "mass_own_max": float(own.max())}
    more = data["figures"].query("T_C == 600 and X > 0.8")
    plus = tuple(np.concatenate([v, more[c].to_numpy(float)]) for v, c in zip(runs, ("T_C", "W_F", "X")))
    out["k_ratio_19"] = fit(plus, first_order(cfg.eps))["k620"] / fit(plus, first_order(cfg.eps_plain))["k620"]
    out["k_ratio_13"] = out["k_ratio"] / cfg.p_example
    out["reach_995_pct"] = float(100 * conversion_of_group(group(0.995, cfg.eps_plain), cfg.eps))
    k650 = arrhenius(cfg.eq13, 650.0)
    out["eq13_mass_exp"], out["eq13_mass_plain"] = float(group(0.995, cfg.eps) / k650), float(group(0.995, cfg.eps_plain) / k650)
    dev = np.abs(own_x - x)
    out["off_abs"], out["off_abs_margin"] = int(np.sum(dev > cfg.limit + cfg.band)), float(np.min(np.abs(dev - cfg.limit - cfg.band)))
    lnk_plain, lnk_exp = fit_lnk(runs, cfg.eps_plain), fit_lnk(runs, cfg.eps)
    out |= {"lnk_k_ratio": lnk_exp[0] / lnk_plain[0], "lnk_rms_plain": lnk_plain[1], "lnk_rms_exp": lnk_exp[1], "lnk_rms_ratio": lnk_exp[1] / lnk_plain[1]}
    w_plain, w_exp = fit_weighted(runs, cfg.eps_plain), fit_weighted(runs, cfg.eps)
    out |= {"w_k_ratio": w_exp[0] / w_plain[0], "w_rms_plain": w_plain[1], "w_rms_exp": w_exp[1]}
    reuse = reuse_case(cfg)
    out["reuse"] = reuse
    out["reuse_gap_5"] = max(abs(reuse[(n, 5.0)][0] - 1) for n in ("plain", "with expansion"))
    out["reuse_gap_05"] = max(abs(reuse[(n, 0.5)][0] - 1) for n in ("plain", "with expansion"))
    out["reuse_unscaled_5"] = reuse[("plain", 5.0)][1]
    return out


def study_figures(cfg, data):
    """Figs. 1 to 4 (digitised): the same two fits over all conversions, and per isotherm."""
    f, t3 = data["figures"], data["table3"]
    runs = tuple(f[c].to_numpy(float) for c in ("T_C", "W_F", "X"))
    both = tuple(np.concatenate([a, t3[c].to_numpy(float)]) for a, c in zip(runs, ("T_C", "W_F", "X")))
    out = {}
    rest = tuple(np.concatenate([a, data["rest"][c].to_numpy(float)]) for a, c in zip(runs, ("T_C", "W_F", "X")))
    for tag, r in (("68", runs), ("84", both), ("85", rest)):
        a, b = fit(r, first_order(cfg.eps_plain)), fit(r, first_order(cfg.eps))
        out |= {f"rms_plain_{tag}": a["rms"], f"rms_exp_{tag}": b["rms"], f"rms_ratio_{tag}": b["rms"] / a["rms"],
                f"k_plain_{tag}": a["k620"], f"k_exp_{tag}": b["k620"], f"k_ratio_{tag}": b["k620"] / a["k620"],
                f"E_plain_{tag}": a["E"], f"E_exp_{tag}": b["E"]}
    hot = tuple(v[runs[0] >= 560] for v in runs)
    out["iso_plain"] = rms(fit_isotherms(hot, first_order(cfg.eps_plain)))
    out["iso_exp"] = rms(fit_isotherms(hot, first_order(cfg.eps)))
    out["iso_ratio"] = out["iso_exp"] / out["iso_plain"]
    out["iso_temkin"] = rms(fit_isotherms(hot, tabulated("temkin", cfg.beta_plain, cfg.eps)))
    out["iso_temkin_ratio"] = out["iso_temkin"] / out["iso_exp"]
    out["n_hot"] = int(hot[0].size)
    top = int(np.argmax(hot[2]))                            # the point near 99 % that sets the spread with expansion
    lower = (hot[0], hot[1], np.where(np.arange(hot[2].size) == top, hot[2] - 0.003, hot[2]))
    out["spread_exp"], out["spread_exp_lower"] = arrhenius_spread(hot, cfg.eps), arrhenius_spread(lower, cfg.eps)
    out["pressure_room"] = (cfg.p_range[1] / cfg.p_range[0]) / arrhenius_spread(hot, cfg.eps_plain)
    per_t = isotherm_scores(runs, cfg)
    out["iso_each"] = per_t
    out["iso_exp_better"] = int(sum(e < p for p, e in per_t.values()))
    out["iso_exp_better_margin"] = float(min(abs(e - p) for p, e in per_t.values()))
    out["iso_660_ratio"] = per_t[660.0][1] / per_t[660.0][0]
    circ = [circular_pressure(runs, cfg.eq16, p, cfg) for p in cfg.p_true]
    out["circ_all"] = circ
    out["circ_min"], out["circ_max"] = min(circ), max(circ)
    out["rms_order"] = fit(runs, tabulated("power", cfg.order_plain, 0.0))["rms"]
    out["order_rival"] = out["rms_order"] / out["rms_exp_68"]
    out["rms_temkin_exp"] = fit(runs, tabulated("temkin", 0.27, 1.0))["rms"]
    out["rms_temkin_plain"] = fit(runs, tabulated("temkin", cfg.beta_plain, 0.0))["rms"]
    out["temkin_ratio"] = out["rms_temkin_exp"] / out["rms_temkin_plain"]
    return out


def study_520(cfg, data):
    """Fall of the first-order constant with expansion along each 520 C series, least value over the reading error."""
    f = data["figures"]
    out = {}
    for tc in (520, 540, 560, 580, 600, 620, 660):
        falls = []
        for _, s in f[f.T_C == tc].groupby("series"):
            w, x = s.W_F.to_numpy(), s.X.to_numpy()
            dw = s.W_F_err.to_numpy() if cfg.wf_err is None else np.full(len(s), cfg.wf_err)
            v = group(x, cfg.eps) / w
            i, j = int(v.argmax()), int(v.argmin())
            low = (group(x[i] - s.X_err.iloc[i], cfg.eps) / (w[i] + dw[i])
                   / (group(x[j] + s.X_err.iloc[j], cfg.eps) / (w[j] - dw[j])))
            falls.append((float(v[i] / v[j]), float(low)))
        out[tc] = falls
    return {"falls": out, "fall_520_low": min(q[1] for q in out[520]), "fall_520": min(q[0] for q in out[520])}


# ---------------------------------------------------------------- equilibrium
SHOMATE = {   # NIST Shomate coefficients A..G (298 to 1000 K or above), CHOSEN: the 2014 paper prints no K
    "NH3": (19.99563, 49.77119, -15.37599, 1.921168, 0.189174, -53.30667, 203.8591),
    "N2": (19.50583, 19.88705, -8.598535, 1.369784, 0.527601, -4.935202, 212.3900),
    "H2": (33.066178, -11.363417, 11.432816, -2.772874, -0.158558, -9.980797, 172.707974)}
GRI = {       # NASA polynomials below 1000 K of GRI-Mech 3.0, a second source; standard state 1 atm
    "NH3": (4.2860274, -4.660523e-3, 2.1718513e-5, -2.2808887e-8, 8.2638046e-12, -6.7417285e3, -0.62537277),
    "N2": (3.298677, 1.4082404e-3, -3.963222e-6, 5.641515e-9, -2.444854e-12, -1020.8999, 3.950372),
    "H2": (2.34433112, 7.98052075e-3, -1.9478151e-5, 2.01572094e-8, -7.37611761e-12, -917.935173, 0.683010238)}


def _g_over_rt(species, t, source):
    """Gibbs energy over R T of one species."""
    if source == "gri":
        a = GRI[species]
        h = a[0] + a[1] * t / 2 + a[2] * t ** 2 / 3 + a[3] * t ** 3 / 4 + a[4] * t ** 4 / 5 + a[5] / t
        return h - (a[0] * np.log(t) + a[1] * t + a[2] * t ** 2 / 2 + a[3] * t ** 3 / 3 + a[4] * t ** 4 / 4 + a[6])
    a, b, c, d, e, f, g = SHOMATE[species]
    s = t / 1000
    h = a * s + b * s ** 2 / 2 + c * s ** 3 / 3 + d * s ** 4 / 4 - e / s + f
    return (1000 * h - t * (a * np.log(s) + b * s + c * s ** 2 / 2 + d * s ** 3 / 3 - e / (2 * s * s) + g)) / R_SI / t


def equilibrium_constant(t_c, source="shomate"):
    """K = p_N2**0.5 p_H2**1.5 / p_NH3 in bar (one NH3)."""
    if source not in ("shomate", "gri"):
        raise ValueError(f"source must be 'shomate' or 'gri', not {source!r}")
    t = t_c + T_ZERO
    g = 0.5 * _g_over_rt("N2", t, source) + 1.5 * _g_over_rt("H2", t, source) - _g_over_rt("NH3", t, source)
    return float(np.exp(-g)) * (1.01325 if source == "gri" else 1.0)


def equilibrium_conversion(pressure, k_eq):
    """Closed form for a pure ammonia feed: ``(1 + 1.5**1.5 0.5**0.5 P/K)**(-1/2)``."""
    return (1 + 1.5 ** 1.5 * 0.5 ** 0.5 * pressure / k_eq) ** -0.5


# ---------------------------------------------------------------- Temkin-Pyzhev plug flow by quadrature
@dataclass(frozen=True)
class TemkinPyzhev:
    """Eq. 15 of Di Carlo et al. in an isothermal, isobaric plug-flow reactor (pure ammonia feed).

    ``load`` is the ammonia feed per bed volume, mol/(m3 s); ``k`` the apparent constant for pressures in bar.
    """

    t_c: float = 400.0
    pressure: float = 10.0
    beta: float = 0.27
    reverse: bool = True
    source: str = "shomate"
    keq_power: float = 1.0

    @property
    def k_eq(self):
        """Equilibrium constant of one NH3, bar."""
        return equilibrium_constant(self.t_c, self.source) ** self.keq_power

    @property
    def x_eq(self):
        """Equilibrium conversion."""
        return equilibrium_conversion(self.pressure, self.k_eq)

    def rate(self, x):
        """Rate over k at conversion ``x``."""
        a, n, h = (self.pressure * v / (1 + x) for v in (1 - x, 0.5 * x, 1.5 * x))
        back = n / self.k_eq ** 2 * (h ** 3 / a ** 2) ** (1 - self.beta) if self.reverse else 0.0
        return (a ** 2 / h ** 3) ** self.beta - back

    def needed(self, x):
        """k / load that gives conversion ``x``: the integral of dX / rate, in s = X**(1/3)."""
        top = self.x_eq if self.reverse else 1.0
        if not 0 < x < top:
            raise ValueError(f"conversion must be in (0, {top:.4f}), got {x}")
        return quad(lambda s: 3 * s * s / self.rate(s ** 3), 0, x ** (1 / 3), limit=400, epsabs=1e-14, epsrel=1e-12)[0]

    def conversion(self, k_over_load):
        """Outlet conversion; the equilibrium value where k / load exceeds the need at X_eq (1 - 1e-7)."""
        if not k_over_load > 0:
            raise ValueError("k / load must be positive")
        xe = self.x_eq
        f = lambda y: self.needed(-xe * np.expm1(-y)) - k_over_load   # noqa: E731
        return float(xe if f(16.0) < 0 else -xe * np.expm1(-brentq(f, 1e-10, 16.0, xtol=1e-14, rtol=1e-13)))


def ammonia_load(ghsv, v_m=V_M):
    """Ammonia fed per bed volume, mol/(m3 s), from the space velocity in normal m3/(m3 h)."""
    return ghsv / 3600 / v_m


def study_ruthenium(cfg, _data=None):
    """Di Carlo et al. at 400 C and 2400 1/h: readings of the printed pre-exponential factor."""
    law = {p: TemkinPyzhev(400.0, p, cfg.beta, keq_power=cfg.keq_power) for p in (1.0, 5.0, 10.0)}
    load = ammonia_load(2400.0)
    k = arrhenius((cfg.k0_ru, cfg.e_ru), 400.0, R_SI) * cfg.rate_factor
    unit = 1e3 * cfg.pa_per_bar ** -cfg.beta
    out = {"x_bar": law[10.0].conversion(k / load), "unit_factor": unit, "k_over_load": k / load}
    for p, tag in ((1.0, "1"), (5.0, "5"), (10.0, "10")):
        out[f"x_pa_{tag}"] = law[p].conversion(unit * k / load)
    out["xeq_500_1"] = TemkinPyzhev(500.0, 1.0, keq_power=cfg.keq_power).x_eq
    out["xeq_400_10"] = law[10.0].x_eq
    out["factor_10"] = law[10.0].needed(cfg.fig5[0]) * load / k
    out["factor_5"] = law[5.0].needed(cfg.fig5[1]) * load / k
    out["gap_10_pts"] = 100 * (out["x_pa_10"] - cfg.fig5[0])
    out["x_pa_5_600"] = law[5.0].conversion(unit * k / load * 2400.0 / 600.0)
    for p in (1, 5, 10):                                     # equilibrium at the sizing example of the opening
        out[f"xeq_620_{p}"] = TemkinPyzhev(620.0, float(p), keq_power=cfg.keq_power).x_eq
    out["pa_gap"] = max(abs(out["x_pa_10"] - cfg.fig5[0]), abs(out["x_pa_5"] - cfg.fig5[1]))
    mole, basis, second = (1, 1e3, 2, 2e3), (1, 980, 0.6, 9.8e5), (1, 1 / 60, 1 / 3600)
    bars = (1, 1 / 1.01325, 1e2, cfg.pa_per_bar, 0.1, 750.06)
    all_units = np.array([m * b * s * p ** -cfg.beta for m in mole for b in basis for s in second for p in bars])
    out["unit_readings"], out["unit_hits"] = len(all_units), int(np.sum((all_units > 25) & (all_units < 70)))
    out["unit_margin"] = float(np.min(np.abs(np.log(all_units[:, None] / np.array([25.0, 70.0])))))
    return out


# ---------------------------------------------------------------- the reactor in pymrm
class Bed:
    """Steady isothermal plug flow for the molar flows (NH3, N2, H2) over the ammonia feed.

    First-order upwind finite volumes on ``n`` cells with faces at ``(j/n)**power`` of the bed, all cells in one
    Newton system: ``A f + b - kappa nu r(f) = 0``. The gas expansion enters through ``p_i = P f_i / sum(f)``.

    Parameters
    ----------
    rate : callable
        ``rate(p_nh3, p_n2, p_h2)``, over the rate constant, pressures in bar.
    kappa : float
        Rate constant times catalyst over ammonia fed (k W/F, or k / load).
    pressure : float
        Total pressure, bar.
    start : callable
        ``start(v)``, estimate of the conversion at bed fraction ``v``.
    """

    def __init__(self, rate, kappa, pressure, start, n=200, power=2.0, nu_h2=1.5, feed=1.0):
        self.rate, self.kappa, self.pressure, self.start = rate, kappa, pressure, start
        self.shape = (n, 3)
        self.nu = np.array([-1.0, 0.5, nu_h2])
        self.feed = feed
        self.v_f = (np.arange(n + 1) / n) ** power
        # inlet: f = (feed, 0, 0); outlet: the last cell's flow leaves (convection only)
        self.bc = ({"a": 0, "b": 1, "d": np.array([[feed, 0.0, 0.0]])}, {"outflow": True})
        conv, conv_bc = construct_convflux_upwind(self.shape, self.v_f, bc=self.bc, v=1.0)
        div = construct_div(self.shape, self.v_f, nu=0)     # nu = 0: Cartesian, along the bed
        self.a = div @ conv
        self.b = np.asarray((div @ conv_bc).todense()).reshape(-1, 1)
        self.jac = NumJac(self.shape)

    def source(self, f):
        """Production of the three species per bed fraction and per ammonia fed."""
        p = self.pressure * f / f.sum(axis=-1, keepdims=True)
        return self.kappa * self.nu * self.rate(p[..., 0:1], p[..., 1:2], p[..., 2:3])

    def residual(self, f):
        """Residual and Jacobian of the steady balances."""
        s, js = self.jac(self.source, f.reshape(self.shape))
        return self.a @ f.reshape(-1, 1) + self.b - s.reshape(-1, 1), self.a - js

    def solve(self):
        """Solve; returns the flows ``f`` of shape (n, 3). The outlet face carries the last cell's flow."""
        x = self.start(0.5 * (self.v_f[1:] + self.v_f[:-1]))
        f0 = np.stack([1 - x, 0.5 * x, 1.5 * x], axis=-1).reshape(-1, 1)
        sol = newton(self.residual, f0, tol=1e-12, stagnation=True, bounds=(0, np.inf))
        if not sol.success:
            raise RuntimeError(f"bed solve failed: {sol.message}")
        self.nit = sol.nit
        return sol.x.reshape(self.shape)


def ruthenium_bed(law, k_over_load, n, power=2.0, **kw):
    """:class:`Bed` with Eq. 15; the start is the inlet power law blended with equilibrium."""
    b, k2 = law.beta, law.k_eq ** 2

    def rate(a, m, h):
        q = h ** 3 / a ** 2
        return q ** -b - m / k2 * q ** (1 - b)

    def start(v):
        e = 1 + 3 * b
        x0 = (e * k_over_load * v * (1.5 ** 3 * law.pressure) ** -b) ** (1 / e)
        return 0.98 * law.x_eq * x0 / np.sqrt(law.x_eq ** 2 + x0 ** 2)

    return Bed(rate, k_over_load, law.pressure, start, n, power, **kw)


def first_order_bed(u, n, power=1.0, **kw):
    """:class:`Bed` with r = k p_NH3; ``u = k P W/F``."""
    return Bed(lambda a, m, h: a, u, 1.0, lambda v: conversion_of_group(u * v), n, power, **kw)


LADDER = (100, 200, 400, 800)


def study_bed(cfg, data):
    """Refinement of three beds against the closed form or the quadrature; element balances."""
    law = TemkinPyzhev(400.0, 10.0, cfg.beta)
    k = arrhenius((C0.k0_ru, C0.e_ru), 400.0, R_SI) / ammonia_load(2400.0)
    u16 = float(arrhenius(cfg.eq16, 640.0) * 1.39)
    kw = dict(nu_h2=cfg.nu_h2, feed=cfg.feed)
    unit = 1e3 * 1e5 ** -cfg.beta
    cases = {
        "first order, 640 C, W/F 1.39": (lambda n: first_order_bed(u16, n, cfg.grid_power, **kw), float(conversion_of_group(u16))),
        "Temkin-Pyzhev, 1.5e9 in bar": (lambda n: ruthenium_bed(law, k, n, cfg.grid_power, **kw), law.conversion(k)),
        "Temkin-Pyzhev, kmol and Pa": (lambda n: ruthenium_bed(law, unit * k, n, cfg.grid_power, **kw), law.conversion(unit * k)),
    }
    out, table = {}, []
    exact, own, gaps, elements = [], [], [], []
    for name, (make, ref) in cases.items():
        its = []

        def outlet(n, make=make, its=its):
            bed = make(n)
            f = bed.solve()
            its.append(bed.nit)
            elements.append(abs(f[-1, 0] + 2 * f[-1, 1] - bed.feed))
            elements.append(abs(f[-1, 0] + 2 * f[-1, 2] / 3 - bed.feed))
            return 1 - f[-1, 0]

        ob = observed_orders(outlet, LADDER)
        x = np.asarray(ob["values"], dtype=float)
        err = np.abs(x - ref)
        o_exact = np.log2(err[:-1] / err[1:])
        gap = 2 * x[-1] - x[-2] - ref
        exact += list(o_exact)
        own += list(ob["orders"])
        gaps.append(abs(gap))
        table.append({"case": name, "x": x, "ref": ref, "exact": o_exact, "own": np.asarray(ob["orders"]), "gap": gap, "nit": its})
    farthest = lambda o: float(max(o, key=lambda q: abs(q - 1)))   # noqa: E731
    out |= {"order_exact": farthest(exact), "order_self": farthest(own), "order_exact_range": (min(exact), max(exact)),
            "order_self_range": (min(own), max(own)),
            "richardson_gap": max(gaps), "element_gap": max(elements), "bed_table": table}
    return out


def study_march(cfg, _data=None):
    """Closed form against a march of dX/du = y (1 - X)/(1 + y X), pure and diluted feed (solve_ivp)."""
    gap = 0.0
    for y in (1.0, 0.3):
        for u in (0.02, 1.0, 5.0, 12.0):
            e = y if cfg.march_eps is None else cfg.march_eps
            s = solve_ivp(lambda _, x: y * (1 - x) / (1 + e * x), (0, u), [0.0], method="DOP853", rtol=1e-12, atol=1e-14)   # noqa: B023
            if s.status != 0:
                raise RuntimeError(s.message)
            gap = max(gap, abs(float(s.y[0, -1]) - float(conversion(1.0, u, 1.0, y))))
    return {"march_gap": gap}


STUDIES = {"table3": study_table3, "figures": study_figures, "520": study_520, "ruthenium": study_ruthenium, "bed": study_bed, "march": study_march}


def run(cfg, only, data):
    """Results of the named studies in one dictionary."""
    out = {}
    for name in only:
        out |= STUDIES[name](cfg, data)
    return out


# ---------------------------------------------------------------- independent check values
def _check_first_order(data):
    """Rows of data/check_values.csv on the 2002 paper."""
    table = data["table3"]
    runs = tuple(table[c].to_numpy(float) for c in ("T_C", "W_F", "X"))
    t, w, x = runs
    off = lambda y: int(np.sum(np.abs(y / x - 1) > 0.05))   # noqa: E731
    c = {}
    _, gap = printed_entries(table, eps=1.0)
    for i, col in enumerate("bc"):
        c[f"t3_{col}_min_gap_with_expansion"] = gap[i]
        only = table.assign(**{f"X_{'cb'[i]}": 9.0})      # the other column can match nothing
        c[f"t3_{col}_entries_matched_eq14"] = printed_entries(only)[0]
    for nm, const in (("13", C0.eq13), ("16", C0.eq16)):
        k = arrhenius(const, t)
        c[f"kf{nm}_640C"] = k[11]
        plain, full = conversion_of_group(k * w, 0.0), conversion_of_group(k * w)
        p = best_pressure(runs, const, 1.0)
        best = conversion_of_group(p * k * w)
        need = group(x) / (k * w)
        c |= {f"nout_eq{nm}_const": off(plain), f"rms_eq{nm}_const": rms(plain - x), f"nout_eq{nm}_exp_1bar": off(full),
              f"rms_eq{nm}_exp_1bar": rms(full - x), f"P_common_eq{nm}": p, f"rms_eq{nm}_exp_Pcommon": rms(best - x),
              f"nout_eq{nm}_exp_Pcommon": off(best), f"rows_P_in_0.96_2.0_eq{nm}": int(np.sum((need >= 0.96) & (need <= 2.0))),
              f"P_needed_min_eq{nm}": need.min(), f"P_needed_max_eq{nm}": need.max(),
              f"x{nm}_const_600C_3.4": conversion_of_group(arrhenius(const, 600.0) * 3.4, 0.0),
              f"x{nm}_exp_600C_3.4": conversion_of_group(arrhenius(const, 600.0) * 3.4)}
        if nm == "16":
            c |= {"x16_const_640C_1.39": plain[11], "x16_exp_640C_1.39": full[11]}
    s = study_table3(C0, data)
    for a, b in (("const", "plain"), ("exp", "exp")):
        c |= {f"refit_k620_{a}": s[f"k_{b}"], f"refit_E_{a}_kcal": s[f"E_{b}"], f"refit_rms_{a}": s[f"rms_{b}"]}
    for a, b in (("cv", "plain"), ("exp", "exp")):
        c |= {f"k620_t3_{a}": s[f"k_{b}"], f"E_t3_{a}": s[f"E_{b}"], f"rms_t3_{a}": s[f"rms_{b}"]}
    c |= {"refit_k_ratio_exp_const": s["k_ratio"], "ratio_t3": s["k_ratio"], "rmsratio_t3": s["rms_ratio"],
          "runs_within_5pct_for_some_P_0.96_2.0": s["some_pressure"]}
    for xx in (0.8, 0.9, 0.95, 0.995):
        c[f"mix_factor_{xx}"] = c[f"mass_factor_X{xx}"] = equation_factor(xx)
        c[f"consistent_pairs_ratio_{xx}"] = equation_factor(xx) / s["k_ratio"]
    k16 = arrhenius(C0.eq16, t)
    for p in (1.0, 1.2, 1.3, 1.43):
        c[f"nout_eq16_exp_{p}bar"] = off(conversion_of_group(p * k16 * w))
    f = study_figures(C0, data)
    for a, b in (("cv", "plain"), ("exp", "exp")):
        c |= {f"k620_all84_{a}": f[f"k_{b}_84"], f"E_all84_{a}": f[f"E_{b}_84"], f"rms_all84_{a}": f[f"rms_{b}_84"]}
    c |= {"ratio_all84": f["k_ratio_84"], "rmsratio_all84": f["rms_ratio_84"]}
    ta, wa, xa = (np.concatenate([data["figures"][v].to_numpy(float), table[v].to_numpy(float)]) for v in ("T_C", "W_F", "X"))
    ka = arrhenius(C0.eq16, ta)
    c["rms84_eq16_own"] = rms(conversion_of_group(ka * wa, 0.0) - xa)
    for p in (1.0, 1.2, 1.3):
        c[f"rms84_eq16_exp_{p}bar"] = rms(conversion_of_group(p * ka * wa) - xa)
    return c


def _check_ruthenium():
    """Rows on the 2014 paper. The ``dvd_`` rows were made with GRI-Mech K and the molar volume R 273.15 K / 1 atm."""
    c = {}
    law = {p: TemkinPyzhev(400.0, p) for p in (1.0, 5.0, 10.0)}
    ten, load = law[10.0], ammonia_load(2400.0)
    k = arrhenius((C0.k0_ru, C0.e_ru), 400.0, R_SI)
    for tc, p in ((500, 1), (400, 1), (400, 5), (400, 10), (450, 10), (500, 10)):
        c[f"xeq_{tc}C_{p}bar"] = TemkinPyzhev(float(tc), float(p)).x_eq
    c |= {"TC_kapp": k, "TC_molar_load": load, "TC_Keq": ten.k_eq, "TC_X": ten.conversion(k / load)}
    need = ten.needed(0.808) * load
    c |= {"k_needed_0.808": need, "factor_0.808": need / k, "factor_0.867_fig5": ten.needed(0.867) * load / k,
          "factor_0.808_no_reverse": TemkinPyzhev(reverse=False).needed(0.808) * load / k, "k0_refit_0.808": C0.k0_ru * need / k,
          "X_1bar_400C_2400_k0refit": law[1.0].conversion(need / load),
          "X_5bar_400C_2400_k0refit": law[5.0].conversion(need / load), "X_reading_kmol": ten.conversion(1e3 * k / load)}
    for tag, unit in (("MPa", 0.1), ("kPa", 1e2), ("Pa", 1e5)):
        c[f"X_reading_{tag}"] = ten.conversion(k * unit ** -0.27 / load)
    c["X_reading_MPa_x2"] = ten.conversion(2 * k * 0.1 ** -0.27 / load)
    c["X_plus30C"] = TemkinPyzhev(430.0).conversion(arrhenius((C0.k0_ru, C0.e_ru), 430.0, R_SI) / load)
    k99 = law[1.0].needed(0.99) * load
    c |= {"factor_0.99_1bar": k99 / k, "factor_0.955_5bar": law[5.0].needed(0.955) * load / k,
          "X_10bar_if_0.99_at_1bar": ten.conversion(k99 / load)}
    gri = {p: TemkinPyzhev(400.0, p, source="gri") for p in (1.0, 5.0, 10.0)}
    load2 = ammonia_load(2400.0, R_SI * T_ZERO / 101325.0)
    unit = 1e3 * 1e5 ** -0.27
    c |= {"dvd_factor_fig5_10bar": gri[10.0].needed(0.8665) * load2 / k, "dvd_factor_fig5_5bar": gri[5.0].needed(0.919) * load2 / k,
          "dvd_factor_kmol_Pa": unit}
    for p, tag in ((1.0, "1"), (5.0, "5"), (10.0, "10")):
        c[f"dvd_X_kmol_Pa_{tag}bar"] = gri[p].conversion(unit * k / load2)
    return c


def check_table(data):
    """The page's value for every row of data/check_values.csv."""
    return _check_first_order(data) | _check_ruthenium()

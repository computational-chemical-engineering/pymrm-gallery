"""Zone models of a computed tank flow: table tests, section scores, and a tracer on a flow chosen by the page.

Source of the printed equations: Bezzo and Macchietto (2004), Computers and Chemical
Engineering 28, 513-525 (criteria p. 517, zoning algorithm p. 515, zone balances
Eqs. 5-7 p. 519, flows between zones Eq. 19 p. 525).  The tests of the printed
tables use NumPy only.  The stream function, the dispersion coefficient and the
reaction are the page's own choices.

Every study takes one :class:`Config`; a break row is the same study with one field
of the configuration changed.  Units: m, s, mass fractions.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.integrate import solve_ivp

from pymrm import (construct_coefficient_matrix, construct_convflux_upwind,
                   construct_div, construct_grad, newton)
from pymrm.checks import check_jacobian, observed_orders

LENGTH = 10.0                       # side of the section (m), as the tank (p. 518)
PORT = 1.0                          # height of the inlet and outlet (m), p. 518
TAU = 400.0                         # residence time (s): 200 m3 x 1000 kg/m3 / 500 kg/s
Q = LENGTH**2 / TAU                 # flow per metre of depth (m2/s) = 0.25
M = 50                              # cells of 0.2 m per side, the paper's cell size
TIMES = (100.0, 200.0, 300.0)       # times of Table 1 (s)
ZONING_TIMES = (100.0, 200.0, 400.0, 600.0)            # Case 3, p. 519
ZONING_TOL = np.array([0.30, 0.30, 0.15, 0.075])       # Case 3, p. 519
GAMMA = 1 - 1 / np.sqrt(2)          # two-stage L-stable SDIRK of order 2
T1_CASES = ("1", "2", "3")
T2_NEW = ("2'", "2''", "3'", "3''")
PANELS = ("Case 1", "Case 2", "Case 3")


@dataclass(frozen=True)
class Config:
    """All inputs of the page; the defaults are the page's, other values are break rows.

    Parameters
    ----------
    spread : {'std', 'var'}
        Quantity compared in the floor of the error.
    eps_factor : float
        Factor on the printed errors of Tables 1 and 2.
    half : float
        Half a unit of the last printed digit of mean, sigma and eps.
    eps_2b : float
        Error of Case 2'' (printed 0.335, read as 0.0335).
    rate_sigma : bool
        Keep the variance in the rate ``m (1 - m) - sigma^2``.
    tau_outlet : float
        Residence time in the tank balance of the outlet (s).
    outlet_as_mean : bool
        Compare the tank mean itself in place of the outlet.
    cfd_mean : float
        Factor on the mean of the CFD column.
    scale, border, blur, measure : float, int, bool, {'rms', 'mabs'}
        Colour scale, dropped border cells, reference map and measure of the sections.
    strength, dispersion : float
        CHOSEN circulation strength C (-) and dispersion coefficient (m2/s).
    antidiffusion : bool
        Turn the upwind convection into central differences.
    tol_factor, strain_tol, start : float, float, {'min', 'max'}
        Zoning: factor on the printed tolerances, tolerance on the strain property
        (1/s2), and the first cell (minimum or maximum of Eq. 2).
    split_weights : bool
        Weight the zones by volume in the zone-average error.
    net_flows : bool
        Keep only the net flow between two zones (in the aggregated matrix only).
    cells_dispersion, cells_exchange : float, float
        Dispersion between cells of the 2500-zone models, in units of ``dispersion``:
        the model "without" and the model "with" exchange.
    floor_zones : {'blocks', 'one'}
        Zoning on which the floor is compared with the error.
    floor_sum : bool
        Take the sum in place of the difference of the standard deviations in the floor
        of the second flow.
    volume_factor : float
        Factor on the volume of the single zone in the closed-form check.
    k_zone, k_newton : float
        Factor on the rate constant in the zone models only and in the newton route only.
    k_fine : float
        Factor on the rate constant on the finer grid only.
    k_slow_zone : float
        Extra factor on the rate constant of the zone models at the slowest rate only.
    jac_rate : float
        Factor on the reaction term of the Jacobian.
    companion : float
        Relative change of the dispersion in the round-off companion.
    outlet_column : int
        Column of cells from which the outlet is read in the tank balance.
    other_strength : float
        Circulation strength of the second flow (reuse check).
    small_dispersion : float
        The smaller CHOSEN dispersion coefficient (m2/s) of the study of dispersion between zones.
    excess_zone : {'one', 'blocks'}
        Zoning of the "one zone" row of the reaction table.
    """

    spread: str = "std"
    eps_factor: float = 1.0
    half: float = 5e-5
    eps_2b: float = 0.0335
    rate_sigma: bool = True
    tau_outlet: float = TAU
    outlet_as_mean: bool = False
    cfd_mean: float = 1.0
    scale: float = 1.0
    border: int = 2
    blur: bool = False
    measure: str = "rms"
    strength: float = 2.4
    dispersion: float = 0.02
    antidiffusion: bool = True
    tol_factor: float = 1.0
    strain_tol: float = 0.1
    start: str = "min"
    split_weights: bool = True
    net_flows: bool = False
    cells_dispersion: float = 0.0
    cells_exchange: float = 1.0
    floor_zones: str = "blocks"
    floor_sum: bool = False
    volume_factor: float = 1.0
    k_zone: float = 1.0
    k_newton: float = 1.0
    k_fine: float = 1.0
    k_slow_zone: float = 1.0
    jac_rate: float = 1.0
    companion: float = 0.0
    outlet_column: int = -1
    other_strength: float = -2.4
    small_dispersion: float = 0.004
    excess_zone: str = "one"


C0 = Config()


# ---------------------------------------------------------------- the printed tables
def rms(d):
    """Root mean square of ``d`` (cells of equal volume)."""
    return float(np.sqrt(np.mean(np.asarray(d)**2)))


def error_floor(mean_h, sigma_h, mean_c, sigma_c, half=0.0):
    """Smallest rms difference that two fields with these moments can have.

    ``eps^2 = (difference of means)^2 + sigma_h^2 + sigma_c^2 - 2 cov`` and
    ``|cov| <= sigma_h sigma_c`` give ``eps >= hypot(dmean, dsigma)`` for any two
    fields on the same cells with the same weights.

    Parameters
    ----------
    mean_h, sigma_h, mean_c, sigma_c : float
        Mean and standard deviation of the zone model and of the field.
    half : float, optional
        Half a unit of the last printed digit; the least floor over all rounding
        corners is returned.
    """
    return float(np.hypot(max(abs(mean_h - mean_c) - 2 * half, 0),
                          max(abs(sigma_h - sigma_c) - 2 * half, 0)))


def slow_rate(mean, sigma):
    """Mean of ``x_A x_B`` with ``x_A = 1 - x_B``: an elementary identity."""
    return mean * (1 - mean) - sigma**2


def read_tables(frame, cfg=C0):
    """Tables 1 and 2 as ``{(time, case): dict}``; keys of Table 2 only for the new cases."""
    out = {}
    for r in frame.itertuples():
        new = str(r.case) in T2_NEW
        if int(r.table) == 2 and not new:
            continue
        num = lambda s: float(s) if isinstance(s, str) else np.nan   # noqa: E731
        eps = num(r.eps)
        if str(r.case) == "2''":
            eps = cfg.eps_2b
        out[int(r.time_s), str(r.case)] = dict(
            mean=num(r.mean) * (cfg.cfd_mean if str(r.case) == "CFD" else 1.0), sigma=num(r.sigma), eps=eps * cfg.eps_factor,
            eps_r=num(r.eps_r_percent), zones=int(r.zones))
    return out


def _tag(t, c):
    return f"t{t}_case{c}".replace("''", "b").replace("'", "a")


def _other_times(T, D, spread):
    """Floor of the error from the standard deviation of another printed time."""
    for c in ("1", "2"):
        D[f"other_time_case{c}"] = min(
            error_floor(T[u, c]["mean"], spread(T[u, c]["sigma"]), T[u, "CFD"]["mean"],
                        spread(T[u, "CFD"]["sigma"])) / T[t, c]["eps"]
            for t in (100, 200, 300) for u in (100, 200, 300))


def _fits(v, mean, h):
    """Does the printed error over ``mean`` round to the printed relative error (half unit ``h``)?"""
    lo, hi = 100 * (v["eps"] - h) / (mean + h), 100 * (v["eps"] + h) / (mean - h)
    return lo <= v["eps_r"] + 0.005 and hi >= v["eps_r"] - 0.005


def _relative_errors(T, D, cfg, main, new):
    """Which mean the printed relative errors are over: the CFD mean, the zone model's own, or neither."""
    h, own, neither, cfd = cfg.half, 0, 0, 0
    for t, c in main:
        v, m = T[t, c], T[t, "CFD"]["mean"]
        cfd += _fits(v, m, h)
        own += _fits(v, v["mean"], h) and not _fits(v, m, h)
        neither += not (_fits(v, m, h) or _fits(v, v["mean"], h))
    D["eps_r_as_defined"], D["eps_r_own_t1"], D["eps_r_neither"] = int(cfd), int(own), int(neither)
    D["eps_r_own_t2"] = sum(_fits(T[k], T[k]["mean"], h) and not _fits(T[k], T[k[0], "CFD"]["mean"], h)
                            for k in new)
    D["eps_r_2b"] = 100 * cfg.eps_2b / T[200, "2''"]["mean"]
    D["eps_2b_used"] = cfg.eps_2b
    D["eps_2b_cfd"] = T[200, "2''"]["eps_r"] / 100 * T[200, "CFD"]["mean"]


def _outlets(T, D, cfg):
    """Tank mean and outlet from the balance of the tank at constant flow."""
    dev = {}
    for c in ("CFD", "1", "2", "3"):
        x = [0.0] + [T[t, c]["mean"] for t in (100, 200, 300)]
        for i, t in enumerate((100, 200, 300)):
            y = 1 - (x[i + 1] - x[i]) * cfg.tau_outlet / 100
            D[f"outlet_{c}_{t}"] = y
            q = x[i + 1] if cfg.outlet_as_mean else y
            dev[c, t] = q if c == "CFD" else abs(q - dev["CFD", t])
            if c != "CFD":
                D[f"outlet_dev_{c}_{t}"] = dev[c, t]
                D[f"mean_dev_{c}_{t}"] = abs(x[i + 1] - T[t, "CFD"]["mean"])
    D["outlet_worst_200"] = int(max(T1_CASES, key=lambda c: dev[c, 200]))
    D["outlet_worst_dev"] = max(dev[c, 200] for c in T1_CASES)
    D["mean_closest"] = sum(min(T1_CASES, key=lambda c: D[f"mean_dev_{c}_{t}"]) == "1"   # noqa: B023
                            for t in (200, 300))


def tables(cfg, data):
    """Tests of Tables 1 and 2 against their own definitions (NumPy only)."""
    T = read_tables(data["tables"], cfg)
    h, D = cfg.half, {}
    spread = (lambda s: s**2) if cfg.spread == "var" else (lambda s: s)
    rate = (lambda m, s: slow_rate(m, s if cfg.rate_sigma else 0.0))
    main = [k for k in T if k[1] in T1_CASES]
    new = [k for k in T if k[1] in T2_NEW]
    corner, factor_low, factor_high, bands = {}, [], [], []
    for k in main + new:
        t, c = k
        v, f = T[k], T[t, "CFD"]
        g = _tag(t, c)
        args = v["mean"], spread(v["sigma"]), f["mean"], spread(f["sigma"])
        low = error_floor(*args)
        corner[k] = error_floor(*args, half=h) / (v["eps"] + h)
        D[f"floor_{g}"], D[f"ratio_{g}"] = low, low / v["eps"]
        D[f"corner_{g}"] = corner[k]
        D[f"floor_percent_{g}"] = 100 * low / f["mean"]
        D[f"sigma_ratio_{g}"] = abs(args[1] - args[3]) / v["eps"]
        factor_low.append(low / v["eps"])
        factor_high.append(np.hypot(args[0] - args[2], args[1] + args[3]) / v["eps"])
        D[f"rate_{g}"] = 100 * (rate(v["mean"], v["sigma"]) / rate(f["mean"], f["sigma"]) - 1)
        r = [100 * (rate(v["mean"] + a * h, v["sigma"] + b * h)
                    / rate(f["mean"] + p * h, f["sigma"] + q * h) - 1)
             for a, b, p, q in product((-1, 1), repeat=4)]
        D[f"rate_low_{g}"], D[f"rate_high_{g}"] = min(r), max(r)
        if c in T1_CASES:
            bands.append(max(max(r) - D[f"rate_{g}"], D[f"rate_{g}"] - min(r)))
        D[f"product_{g}"] = rate(v["mean"], v["sigma"])
        # other readings of eps
        d2 = low**2
        D[f"mabs_least_max_{g}"] = d2 / v["eps"]
        zone_sigma = min(f["sigma"], v["sigma"]
                         + np.sqrt(max(v["eps"]**2 - (v["mean"] - f["mean"])**2, 0)))
        D[f"hidden_{g}"] = 100 * (1 - (zone_sigma / f["sigma"])**2)
    hidden = [D[f"hidden_{_tag(t, c)}"] for t, c in main if c != "3"]
    D["hidden_min"], D["hidden_max"] = min(hidden), max(hidden)
    viol = [corner[k] for k in main]
    D["t1_count"] = sum(x > 1 for x in viol)
    D["t1_margin"] = min(abs(x - 1) for x in viol)
    D["t1_weakest"] = corner[100, "3"]
    D["t2_count"] = sum(corner[k] > 1 for k in new)
    D["t2_margin"] = min(abs(corner[k] - 1) for k in new)
    D["t2_weakest"] = corner[200, "3''"]
    seven = [D[f"sigma_ratio_{_tag(*k)}"] for k in main if D[f"sigma_ratio_{_tag(*k)}"] > 1]
    D["sigma_only_count"] = len(seven)
    D["sigma_factor_min"], D["sigma_factor_max"] = min(seven, default=0.), max(seven, default=0.)
    D["rate_band"] = max(bands)
    D["common_low"], D["common_high"] = max(factor_low), min(factor_high)
    simple = (np.sqrt(25000), np.sqrt(200), np.sqrt(10), np.sqrt(100), 1 / np.sqrt(200 / 25000))
    D["common_outside"] = sum(not D["common_low"] <= s <= D["common_high"] for s in simple)
    # order of the cases: 2 > 1 > 3 in |difference of sigma| and in |rate excess|
    n = 0
    for t in (100, 200, 300):
        ds = [abs(T[t, c]["sigma"] - T[t, "CFD"]["sigma"]) for c in ("2", "1", "3")]
        dr = [abs(D[f"rate_{_tag(t, c)}"]) for c in ("2", "1", "3")]
        n += int(ds[0] > ds[1] > ds[2]) + int(dr[0] > dr[1] > dr[2])
    D["order_count"] = n
    _other_times(T, D, spread)
    _relative_errors(T, D, cfg, main, new)
    _outlets(T, D, cfg)
    for t in (100, 200, 300):
        pm = 1 - np.exp(-t / TAU)
        D[f"mixed_{t}"] = pm
        f = T[t, "CFD"]
        D[f"rate_mixed_{t}"] = 100 * (rate(pm, 0.0) / rate(f["mean"], f["sigma"]) - 1)
        D[f"product_{t}_CFD"] = rate(f["mean"], f["sigma"])
    D["mixed_rounds"] = sum(round(1 - np.exp(-t / cfg.tau_outlet), 4) == T[t, "mixed"]["mean"]
                            for t in (100, 200, 300))
    return D


# ---------------------------------------------------------------- the drawn sections
def read_sections(frame):
    """Digitised maps as ``{(figure, panel): 50 x 50 array}``, row 0 at the bottom."""
    out = {}
    for key, g in frame.groupby(["figure", "panel"]):
        a = np.full((M, M), np.nan)
        a[g.row_from_bottom - 1, g.column_from_left - 1] = g.x_B
        out[key] = a
    return out


def block_average(a, k):
    """Averages of a square array over blocks of ``k`` x ``k`` cells."""
    n = a.shape[0] // k
    return a.reshape(n, k, n, k).mean((1, 3))


def sections(cfg, data):
    """Scores of the two digitised sections at 200 s (Figs. 5 and 6)."""
    T = read_tables(data["tables"], cfg)
    F = {k: v * cfg.scale for k, v in read_sections(data["maps"]).items()}
    D, ratios, order = {}, [], 0
    score = (lambda d: float(np.mean(abs(d)))) if cfg.measure == "mabs" else rms
    for b in (0, 1, 2, 3):
        s = slice(b, M - b)
        for fig in ("fig5", "fig6"):
            v = []
            for i, p in enumerate(PANELS):
                h = F[fig, p]
                ref = np.kron(block_average(h, 5), np.ones((5, 5))) if cfg.blur else F[fig, "CFD"]
                v.append(score(h[s, s] - ref[s, s]))
                ratios.append(v[-1] / T[200, str(i + 1)]["eps"])
            order += int(v[2] < v[0] < v[1])
    D["sec_ratio_min"], D["sec_ratio_max"], D["sec_order"] = min(ratios), max(ratios), order
    s = slice(cfg.border, M - cfg.border)
    w = ((M - 2 * cfg.border) / M)**2
    dev = []
    for p in ("CFD",) + PANELS:
        for fig in ("fig5", "fig6"):
            c = p.split()[-1]
            D[f"sec_sigma_{fig}_{c}"] = float(F[fig, p][s, s].std())
            dev.append(abs(D[f"sec_sigma_{fig}_{c}"] - T[200, c]["sigma"]))
    D["sec_sigma_dev"] = max(dev)
    exceed = exceed_worst = 0
    factors = []
    for c in T1_CASES:
        eps = T[200, c]["eps"]
        low = error_floor(T[200, c]["mean"], T[200, c]["sigma"],
                          T[200, "CFD"]["mean"], T[200, "CFD"]["sigma"])
        pair, worst, mabs, group = [], [], [], []
        for fig in ("fig5", "fig6"):
            h, f = F[fig, f"Case {c}"][s, s].ravel(), F[fig, "CFD"][s, s].ravel()
            d = h - f
            D[f"sec_rms_{fig}_{c}"] = rms(d)
            pair.append(score(d)**2)
            worst.append(score(np.maximum(abs(d) - 1 / 30, 0))**2)
            mabs.append(np.mean(abs(d)))
            band = np.unique(np.round(h * 30, 3), return_inverse=True)[1]
            mean_of = lambda q: (np.bincount(band, q) / np.bincount(band))[band]   # noqa: E731,B023
            group.append(rms(mean_of(h) - mean_of(f))**2)
            factors.append(rms(d) / eps)
        # a section taken as one of the ten layers of cells, no difference in the other eight
        D[f"two_layers_{c}"] = float(np.sqrt(w * sum(pair) / 10))
        D[f"two_layers_worst_{c}"] = float(np.sqrt(w * sum(worst) / 10))
        exceed += D[f"two_layers_{c}"] > eps
        exceed_worst += D[f"two_layers_worst_{c}"] > eps
        # what each other reading then needs in the eight layers that are not drawn
        square = w * sum(D[f"sec_rms_{g}_{c}"]**2 for g in ("fig5", "fig6"))
        D[f"ms_other_layers_{c}"] = float(np.sqrt(max(10 * eps - square, 0) / 8))
        left = 10 * eps - w * sum(mabs)
        D[f"mabs_cell_{c}"] = float((10 * low**2 - square) / left)
        D[f"zone_average_layers_{c}"] = float(np.sqrt(w * sum(group) / 10))
    D["two_layers_count"], D["two_layers_worst_count"] = exceed, exceed_worst
    D["sec_factor_min"], D["sec_factor_max"] = min(factors), max(factors)
    for k in (5, 10):
        D[f"smooth_{k}"] = 100 * min(
            block_average(F[f, "CFD"] if not cfg.blur else block_twice(F[f, "CFD"]), k).std()
            / F[f, "CFD"].std() for f in ("fig5", "fig6"))
    f = T[200, "CFD"]
    D["smooth_needed"] = 100 * (T[200, "2"]["sigma"] + T[200, "2"]["eps"]) / f["sigma"]
    D.update(_section_extras(F, T, cfg.border))
    return D


def _layer_terms(F, T, c, b):
    """Case ``c`` with ``b`` border cells dropped: mean-absolute-difference cell, worst two layers, largest |d|."""
    s = slice(b, M - b)
    w = ((M - 2 * b) / M)**2
    eps = T[200, c]["eps"]
    low = error_floor(T[200, c]["mean"], T[200, c]["sigma"], T[200, "CFD"]["mean"],
                      T[200, "CFD"]["sigma"])
    d = [F[f, f"Case {c}"][s, s] - F[f, "CFD"][s, s] for f in ("fig5", "fig6")]
    square = w * sum(rms(x)**2 for x in d)
    mabs = w * sum(np.mean(abs(x)) for x in d)
    worst = float(np.sqrt(w * sum(rms(np.maximum(abs(x) - 1 / 30, 0))**2 for x in d) / 10))
    return float((10 * low**2 - square) / (10 * eps - mabs)), worst, float(max(abs(x).max() for x in d))


def _section_extras(F, T, border):
    """Deficit of the standard deviations of the panels, and the readings with 1 to 3 border cells."""
    D, s = {}, slice(border, M - border)
    low = {}
    for p in ("CFD",) + PANELS:
        c = p.split()[-1]
        for fig in ("fig5", "fig6"):
            low[p, fig] = 100 * (1 - F[fig, p][s, s].std() / T[200, c]["sigma"])
    D["sec_low_count"] = sum(v > 0 for v in low.values())
    D["sec_low_cfd_max"] = max(v for (p, _), v in low.items() if p == "CFD")
    D["sec_low_case_max"] = max(v for (p, _), v in low.items() if p != "CFD")
    gap = [F[fig, "CFD"][s, s].std() - F[fig, f"Case {c}"][s, s].std()
           for fig in ("fig5", "fig6") for c in ("1", "2")]
    D["sec_dsigma_min"], D["sec_dsigma_max"] = min(gap), max(gap)
    terms = {b: _layer_terms(F, T, "2", b) for b in (1, 2, 3)}
    D["mabs_cell_2_min"] = min(v[0] for v in terms.values())
    D["mabs_cell_2_max"] = max(v[0] for v in terms.values())
    D["mabs_drawn_2_max"] = max(v[2] for v in terms.values())
    D["mabs_unreached"] = sum(v[0] > v[2] for v in terms.values())
    worst = {b: [_layer_terms(F, T, c, b)[1] for c in T1_CASES] for b in (2, 3)}
    D["two_layers_worst_3_b3"] = worst[3][2]
    D["two_layers_worst_count_b3"] = sum(w > T[200, c]["eps"] for w, c in zip(worst[3], T1_CASES))
    return D


def block_twice(a):
    """Defect of the smoothing score: a map already averaged over 5 m blocks."""
    return np.kron(block_average(a, 25), np.ones((25, 25)))


# ---------------------------------------------------------------- the flow chosen by the page
def inlet_profile(y):
    """Integral of the sin^2-shaped inlet velocity, divided by the flow (0 to 1)."""
    y = np.asarray(y, float)
    return np.where(y < PORT, y / PORT - np.sin(2 * np.pi * np.minimum(y, PORT) / PORT)
                    / (2 * np.pi), 1.0)


def stream(x, y, strength):
    """Stream function (m2/s), CHOSEN: inlet low on the left, outlet high on the right, one cell."""
    xi = np.asarray(x, float) / LENGTH
    y = np.asarray(y, float)
    return Q * ((1 - xi) * inlet_profile(y) + xi * (1 - inlet_profile(LENGTH - y))
                + strength * np.sin(np.pi * xi) * np.sin(np.pi * y / LENGTH))


def velocity_x(x, y, strength):
    """Horizontal velocity (m/s), the derivative of :func:`stream` in ``y``."""
    d = lambda s: np.where(s < PORT, 1 - np.cos(2 * np.pi * s / PORT), 0.0) / PORT   # noqa: E731
    xi = np.asarray(x, float) / LENGTH
    y = np.asarray(y, float)
    return Q * ((1 - xi) * d(y) + xi * d(LENGTH - y) + strength * np.pi / LENGTH
                * np.sin(np.pi * xi) * np.cos(np.pi * y / LENGTH))


def strain_property(x, y, strength, d):
    """``2 (u_x^2 + v_y^2) + (u_y + v_x)^2`` (1/s2) from differences of the stream function over ``d``.

    The page's stand-in for the dissipation rate (constant eddy viscosity).
    """
    f = lambda a, b: stream(a, b, strength)   # noqa: E731
    xy = (f(x + d, y + d) - f(x + d, y - d) - f(x - d, y + d) + f(x - d, y - d)) / (4 * d * d)
    yy = (f(x, y + d) - 2 * f(x, y) + f(x, y - d)) / d**2
    xx = (f(x + d, y) - 2 * f(x, y) + f(x - d, y)) / d**2
    return 4 * xy**2 + (yy - xx)**2


def face_velocities(n, strength):
    """Mean velocities on the faces of an n x n grid (m/s), divergence free by construction.

    Raises
    ------
    ValueError
        If the flow enters through the right wall or leaves through the left one.
    """
    g = np.linspace(0, LENGTH, n + 1)
    p = stream(g[:, None], g[None, :], strength)
    u, v = np.diff(p, axis=1), -np.diff(p, axis=0)
    u[abs(u) < 1e-15] = 0
    v[abs(v) < 1e-15] = 0
    if u[0].min() < 0 or u[-1].min() < 0:
        raise ValueError("the stream function must give inflow through the left wall and outflow "
                         "through the right wall (u >= 0 on both); the tracer feed is c = 1 on the left wall")
    return u * n / LENGTH, v * n / LENGTH


@lru_cache(maxsize=None)
def tracer_operator(n, strength, dispersion, antidiffusion=True):
    """``dx/dt = A x + b`` for the tracer on n x n cells, assembled with pymrm.

    Axis 0 is x (from the inlet wall), axis 1 is y (up).  Convection is upwind; with
    ``antidiffusion`` the face dispersion of interior faces is lowered by
    ``|v| dx / 2``, which gives central differences.

    Returns
    -------
    A : scipy.sparse.csc_array
        1/s, shape (n^2, n^2).
    b : numpy.ndarray
        1/s, the feed of tracer.
    """
    shape, xf, dx = (n, n), np.linspace(0, LENGTH, n + 1), LENGTH / n
    u, v = face_velocities(n, strength)
    # left wall, outward normal -x: D dc/dn + u c = u c_in with c_in = 1 (total flux at
    # the inlet; u = 0 on the wall part, so no flux there).  Without dispersion: c = 1.
    left = ({"a": dispersion, "b": u[:1], "d": u[:1]} if dispersion > 0
            else {"a": 0.0, "b": 1.0, "d": 1.0})
    wall = {"a": 1.0, "b": 0.0, "d": 0.0}          # dc/dn = 0; the velocity is 0 too
    A, b = 0, 0
    for axis, vel, bc in ((0, u, (left, {"outflow": True})), (1, v, (wall, wall))):
        conv, conv_bc = construct_convflux_upwind(shape, xf, bc=bc, v=vel, axis=axis)
        grad, grad_bc = construct_grad(shape, xf, bc=bc, axis=axis)
        div = construct_div(shape, xf, nu=0, axis=axis)      # nu = 0: Cartesian
        d_face = np.full(vel.shape, float(dispersion))
        if antidiffusion:
            inner = tuple(slice(1, -1) if a == axis else slice(None) for a in (0, 1))
            d_face[inner] -= abs(vel[inner]) * dx / 2
        coef = construct_coefficient_matrix(d_face, shape=shape, axis=axis)
        A = A - div @ (conv - coef @ grad)
        b = b - div @ (conv_bc - coef @ grad_bc)
    return A, np.asarray(b.todense()).ravel()


def march(A, b, dt, times, outlet=None, permc_spec=None):
    """Two-stage L-stable SDIRK of order 2 from a tank without tracer.

    Parameters
    ----------
    outlet : numpy.ndarray, optional
        Weights of the outlet composition; its integral is accumulated.

    Returns
    -------
    dict
        ``{time: field}`` and, with ``outlet``, ``'outlet': {time: integral}``.
    """
    lu = sla.splu(sp.eye_array(len(b), format="csc") - GAMMA * dt * A, permc_spec=permc_spec)
    x, out, total, acc = np.zeros(len(b)), {}, {}, 0.0
    want = {round(t / dt): t for t in times}
    for i in range(1, round(max(times) / dt) + 1):
        k1 = lu.solve(A @ x + b)
        s1 = x + GAMMA * dt * k1
        k2 = lu.solve(A @ (x + (1 - GAMMA) * dt * k1) + b)
        if outlet is not None:
            s2 = x + dt * ((1 - GAMMA) * k1 + GAMMA * k2)
            acc += dt * ((1 - GAMMA) * (outlet @ s1) + GAMMA * (outlet @ s2))
        x = x + dt * ((1 - GAMMA) * k1 + GAMMA * k2)
        if i in want:
            out[want[i]], total[want[i]] = x, acc
    if outlet is not None:
        out["outlet"] = total
    return out


@lru_cache(maxsize=None)
def field(n, strength, dispersion, antidiffusion, times=TIMES):
    """Tracer field at ``times`` on n x n cells with dt = 100/n s."""
    A, b = tracer_operator(n, strength, dispersion, antidiffusion)
    return march(A, b, 100.0 / n, times)


def to_cells(x, n):
    """Averages of an n x n field over the 0.2 m cells, flattened."""
    return block_average(x.reshape(n, n), n // M).ravel()


def moments(x):
    """Mean, standard deviation and third moment (p. 517, cells of equal volume)."""
    m = x.mean()
    return np.array([m, x.std(), np.mean((x - m)**3)])


def _levels(cfg, ns):
    return {n: field(n, cfg.strength, cfg.dispersion, cfg.antidiffusion) for n in ns}


def ladder(cfg, data):
    """Grid ladder 50, 100, 200: observed orders and the limit against finite elements."""
    ns, D = (50, 100, 200), {}
    F = _levels(cfg, ns)
    ref = data["check"]
    gap_mean, gap_sigma = [], []
    for t in TIMES:
        mom = {n: moments(F[n][t]) for n in ns}
        for i, q in enumerate(("mean", "sigma", "third")):
            exact = ref[f"X_{dict(mean='mean', sigma='std', third='third')[q]}_t{t:.0f}"]
            r = observed_orders(lambda n: float(mom[n][i]), ns)   # noqa: B023
            D[f"order_{q}_{t:.0f}"] = float(r["orders"][-1])
            e = [abs(mom[n][i] - exact) for n in ns]
            D[f"order_ref_{q}_{t:.0f}"] = float(np.log2(e[1] / e[2]))
        a, c = F[100][t], F[200][t]
        m = (4 * c.mean() - a.mean()) / 3
        s = np.sqrt((4 * c.var() - a.var()) / 3)
        D[f"limit_mean_{t:.0f}"], D[f"limit_sigma_{t:.0f}"] = m, s
        D[f"limit_third_{t:.0f}"] = (4 * mom[200][2] - mom[100][2]) / 3
        g = lambda x: np.mean(x * (1 - x))   # noqa: E731
        D[f"limit_product_{t:.0f}"] = (4 * g(c) - g(a)) / 3
        gap_mean.append(abs(m - ref[f"X_mean_t{t:.0f}"]))
        gap_sigma.append(abs(s - ref[f"X_std_t{t:.0f}"]))
    o = [D[f"order_{q}_{t:.0f}"] for q in ("sigma", "third") for t in TIMES]
    D["order_min"], D["order_max"] = min(o), max(o)
    D["order_ref_min"] = min(D[f"order_ref_{q}_{t:.0f}"] for q in ("sigma", "third") for t in TIMES)
    D["order_ref_max"] = max(D[f"order_ref_{q}_{t:.0f}"] for q in ("sigma", "third") for t in TIMES)
    T = read_tables(data["tables"])
    D["fit_rms"] = rms([D[f"limit_{q}_{t:.0f}"] - T[int(t), "CFD"][q]
                        for q in ("mean", "sigma") for t in TIMES])
    D["limit_gap_mean"], D["limit_gap_sigma"] = max(gap_mean), max(gap_sigma)
    return D


def limit_cells(cfg):
    """Cell averages (0.2 m) of the field, extrapolated from the grids 100 and 200."""
    F = _levels(cfg, (100, 200))
    return {t: (4 * to_cells(F[200][t], 200) - to_cells(F[100][t], 100)) / 3 for t in TIMES}


def companion(cfg, data):
    """Round-off companion of the orders, and the tank balance of the tracer (n = 100)."""
    n, D = 100, {}
    F = field(n, cfg.strength, cfg.dispersion, cfg.antidiffusion)
    A, b = tracer_operator(n, cfg.strength, cfg.dispersion * (1 + cfg.companion), cfg.antidiffusion)
    w = np.zeros((n, n))
    w[cfg.outlet_column] = face_velocities(n, cfg.strength)[0][-1] / face_velocities(
        n, cfg.strength)[0][-1].sum()
    G = march(A, b, 1.0, TIMES, outlet=w.ravel(), permc_spec="MMD_AT_PLUS_A")
    finest = min(abs(moments(field(50, cfg.strength, cfg.dispersion, cfg.antidiffusion)[t])
                     - moments(F[t]))[1:].min() / 4 for t in TIMES)
    D["roundoff_share"] = max(abs(moments(F[t]) - moments(G[t]))[1:].max() for t in TIMES) / finest
    # tank: mean(t) tau = t - integral of the outlet composition
    D["balance_gap"] = max(abs(F[t].mean() * TAU - (t - G["outlet"][t])) / TAU for t in TIMES)
    return D


# ---------------------------------------------------------------- zones
def delta_zones(P, tol, start="min"):
    """The printed zoning algorithm (p. 515) on a square grid.

    Parameters
    ----------
    P : numpy.ndarray
        Properties, shape (number of properties, m, m).
    tol : array_like
        Tolerance of each property.
    start : {'min', 'max'}
        First cell of a zone: least or largest value of Eq. 2.

    Returns
    -------
    numpy.ndarray
        Zone number of each cell (from 0), flattened.

    Notes
    -----
    Not printed, chosen here: the selected cell leaves the list; the neighbours are
    taken in the order -x, +x, -y, +y; of equal distances the first in the list counts.
    """
    P, tol = np.asarray(P, float), np.asarray(tol, float)
    m = P.shape[1]
    p = P.reshape(len(P), -1)
    u = (p / p.sum(1, keepdims=True)).sum(0)
    zone, nz = np.full(m * m, -1), 0
    for first in np.argsort(u if start == "min" else -u, kind="stable"):
        if zone[first] >= 0:
            continue
        zone[first] = nz
        lo = p[:, first].copy()
        hi, cells = lo.copy(), [int(first)]
        while cells:
            rng = hi - lo
            if np.all(rng > 0):                                          # Eq. 3
                q = p[:, cells]
                dist = (np.minimum(q - lo[:, None], hi[:, None] - q) / (rng[:, None] / 2)).min(0)
                c = cells.pop(int(np.argmax(dist)))
            else:
                c = cells.pop(0)
            i, j = divmod(c, m)
            for ok, e in ((i > 0, c - m), (i < m - 1, c + m), (j > 0, c - 1), (j < m - 1, c + 1)):
                if ok and zone[e] < 0:
                    a, b = np.minimum(lo, p[:, e]), np.maximum(hi, p[:, e])
                    if np.all(b - a <= tol):
                        zone[e], lo, hi = nz, a, b
                        cells.append(e)
        nz += 1
    return zone


def blocks(k):
    """Zones of k x k equal square blocks."""
    i = np.arange(M * M)
    return ((i // M) // (M // k)) * k + (i % M) // (M // k)


def zone_matrix(zone, strength, net_flows=False):
    """Eqs. 5-7 as ``dx/dt = A x + b``: the upwind matrix of the cells, summed over the zones.

    The flow between two zones is the sum of the positive cell-face flows in each
    direction (Eq. 19).  ``net_flows`` keeps only their difference (a defect).
    """
    A, b = tracer_operator(M, strength, 0.0, False)
    size = np.bincount(zone)
    R = sp.csc_array((zone == np.arange(len(size))[:, None]).astype(float))   # cell in zone: 1
    G, f = (R @ A @ R.T).toarray(), R @ b
    if net_flows:
        W = G - np.diag(np.diag(G))
        out = -np.diag(G) - W.sum(0)
        N = np.maximum(W - W.T, 0)
        G = N - np.diag(N.sum(0) + out)
    return G / size[:, None], f / size


def zone_exchange(zone, dispersion):
    """Dispersion ``D`` between neighbouring zones as a matrix of rates (1/s).

    The exchange of two zones is ``D L / d``: ``L`` the length of their common boundary and
    ``d`` the distance between their centroids (m2/s per metre of depth), divided by the
    area of the receiving zone.
    """
    n, dx = M, LENGTH / M
    z, size = zone.reshape(n, n), np.bincount(zone)
    c = (np.arange(n) + 0.5) * dx
    cx = np.bincount(zone, np.repeat(c, n)) / size
    cy = np.bincount(zone, np.tile(c, n)) / size
    L = np.zeros((len(size), len(size)))
    for a, b in ((z[:-1], z[1:]), (z[:, :-1], z[:, 1:])):
        m = a != b
        np.add.at(L, (a[m], b[m]), dx)
        np.add.at(L, (b[m], a[m]), dx)
    i, j = np.nonzero(L)
    W = np.zeros_like(L)
    W[i, j] = dispersion * L[i, j] / np.hypot(cx[i] - cx[j], cy[i] - cy[j])
    return (W - np.diag(W.sum(0))) / (size[:, None] * dx**2)


def solve_zones(zone, strength, times=TIMES, net_flows=False, dispersion=0.0):
    """Zone compositions at ``times``, exact in time (matrix exponential)."""
    A, b = zone_matrix(zone, strength, net_flows)
    if dispersion > 0:
        A = A + zone_exchange(zone, dispersion)
    n = len(b)
    aug = np.zeros((n + 1, n + 1))
    aug[:n, :n], aug[:n, n] = A, b
    return {t: la.expm(aug * t)[:n, n] for t in times}


def explicit_network(k, strength):
    """The k x k block model as an explicit network (no matrix aggregation, no pymrm).

    Returns the flows ``W[to, from]``, the feed and the outflow of each zone (m2/s).
    """
    w, per = LENGTH / k, M // k
    W, feed, out = np.zeros((k * k, k * k)), np.zeros(k * k), np.zeros(k * k)

    def split(f, j):
        d = np.diff(f(np.linspace(j * w, (j + 1) * w, per + 1)))
        return d[d > 0].sum(), -d[d < 0].sum()

    for j in range(k):
        for i in range(1, k):
            p, q = split(lambda y: stream(i * w, y, strength), j)     # noqa: B023  +x and -x
            W[i * k + j, (i - 1) * k + j], W[(i - 1) * k + j, i * k + j] = p, q
            p, q = split(lambda x: -stream(x, i * w, strength), j)    # noqa: B023  +y and -y
            W[j * k + i, j * k + i - 1], W[j * k + i - 1, j * k + i] = p, q
        feed[j] = split(lambda y: stream(0.0, y, strength), j)[0]
        out[(k - 1) * k + j] = split(lambda y: stream(LENGTH, y, strength), j)[0]
    return W, feed, out


def score(xz, xc, zone, weights=True, floor_sum=False, rate_sigma=True):
    """Error of a zone model on the cells: rms, floor, zone-average part, spread in the zones, rate.

    ``rate`` is the direct average of ``x (1 - x)``; ``rate_moments`` is the same ratio from
    the means and standard deviations, with the standard deviation set to 0 on both sides when
    ``rate_sigma`` is False (a defect).
    """
    h = xz[zone]
    size = np.bincount(zone)
    avg = np.bincount(zone, xc) / size
    part = np.average((xz - avg)**2, weights=size if weights else None)
    f = error_floor(h.mean(), h.std(), xc.mean(), -xc.std() if floor_sum else xc.std())
    e = rms(h - xc)
    g = lambda x: np.mean(x * (1 - x))   # noqa: E731
    return dict(rms=e, floor=f, share=f / e, between=float(np.sqrt(part)),
                within=rms(xc - avg[zone]), rate=100 * (g(h) / g(xc) - 1),
                rate_moments=100 * (slow_rate(h.mean(), h.std() * rate_sigma)
                                    / slow_rate(xc.mean(), xc.std() * rate_sigma) - 1),
                split_gap=abs(e**2 - part - np.mean((xc - avg[zone])**2)))


@lru_cache(maxsize=None)
def zonings(cfg):
    """Cell field (n = 100) and the zone maps of the page."""
    F = field(100, cfg.strength, cfg.dispersion, cfg.antidiffusion, ZONING_TIMES[:2] + (300.,)
              + ZONING_TIMES[2:])
    x = {t: to_cells(v, 100) for t, v in F.items()}
    c = (np.arange(M) + 0.5) * LENGTH / M
    S = strain_property(c[:, None], c[None, :], cfg.strength, LENGTH / M / 2)
    P = np.array([x[t].reshape(M, M) for t in ZONING_TIMES])
    maps = {"one": blocks(1), "blocks": blocks(10),
            "tracer": delta_zones(P, ZONING_TOL * cfg.tol_factor, cfg.start),
            "strain": delta_zones(S[None], [cfg.strain_tol], cfg.start),
            "strain_max": delta_zones(S[None], [cfg.strain_tol], "max")}
    return x, maps


def zones(cfg, data):
    """Table of the zone models of the chosen flow, and the 2500-zone models."""
    x, maps = zonings(cfg)
    D, split = {}, []
    for name, z in maps.items():
        D[f"count_{name}"] = int(z.max() + 1)
        sol = solve_zones(z, cfg.strength)
        for t in TIMES:
            s = score(sol[t], x[t], z, cfg.split_weights)
            split.append(s["split_gap"])
            for q in ("rms", "share", "rate"):
                D[f"{q}_{name}_{t:.0f}"] = s[q]
    D["split_gap"] = max(split)
    P50 = np.array([to_cells(field(50, cfg.strength, cfg.dispersion, cfg.antidiffusion,
                                    ZONING_TIMES[:2] + (300.,) + ZONING_TIMES[2:])[t], 50)
                    .reshape(M, M) for t in ZONING_TIMES])
    D["count_tracer_n50"] = int(delta_zones(P50, ZONING_TOL * cfg.tol_factor, cfg.start).max() + 1)
    lead = "blocks" if cfg.floor_zones == "blocks" else "one"
    D["share_worst"] = max(D[f"share_{lead}_{t:.0f}"] for t in TIMES)
    D.update(refined(cfg, x, "", D))
    D["cells_worse"] = sum(D[f"cells_without_{t:.0f}"] > D[f"rms_blocks_{t:.0f}"] for t in TIMES)
    D["cells_worse_margin"] = min(abs(D[f"cells_without_{t:.0f}"] / D[f"rms_blocks_{t:.0f}"] - 1)
                                  for t in TIMES)
    u, v = face_velocities(M, cfg.strength)
    D["scheme_dispersion"] = max(abs(u).mean(), abs(v).mean()) * LENGTH / M / 2
    return D


def refined(cfg, x, tag, D):
    """One zone per cell, without and with dispersion between the cells (upwind flows)."""
    out = {}
    for name, f in (("without", cfg.cells_dispersion), ("with", cfg.cells_exchange)):
        A, b = tracer_operator(M, cfg.strength, f * cfg.dispersion, False)
        y = march(A, b, 1.0, TIMES)
        for t in TIMES:
            out[f"cells_{name}{tag}_{t:.0f}"] = rms(y[t] - x[t])
    return out


def reuse(cfg, data):
    """The four pieces of reuse advice on a second flow (circulation reversed)."""
    c = replace(cfg, strength=cfg.other_strength)
    F = field(100, c.strength, c.dispersion, c.antidiffusion)
    x, D = {t: to_cells(F[t], 100) for t in TIMES}, {}
    z = blocks(10)
    sol = solve_zones(z, c.strength)
    s = {t: score(sol[t], x[t], z, floor_sum=cfg.floor_sum, rate_sigma=cfg.rate_sigma)
         for t in TIMES}
    D["reuse_share_max"] = max(v["share"] for v in s.values())
    D["reuse_share_min"] = min(v["share"] for v in s.values())
    D["reuse_rate_gap"] = max(abs(v["rate"] - v["rate_moments"]) for v in s.values())
    D["reuse_rate_100"] = s[100.]["rate"]
    D.update(refined(c, x, "_reuse", D))
    D["reuse_gain"] = min(D[f"cells_without_reuse_{t:.0f}"] / D[f"cells_with_reuse_{t:.0f}"]
                          for t in TIMES)
    return D


def finer_zones(cfg, s, d):
    """Eq. 5 with one zone per cell on 50 x 50 and 100 x 100 cells, against a field on 200 x 200.

    All errors are on the 0.2 m cells and against the same field, so the two zone sizes are
    comparable.  ``without`` has ``cells_dispersion * d`` between the zones, ``with`` has
    ``cells_exchange * d``.  The count ``refine_rises_small`` is the number of times of 3 at
    which the 10 000 zones are further from the field than the 2500 zones, both without ``D``.
    """
    F = field(200, s, d, cfg.antidiffusion)
    x = {t: to_cells(F[t], 200) for t in TIMES}
    D = {}
    for name, f in (("without", cfg.cells_dispersion), ("with", cfg.cells_exchange)):
        for n in (M, 2 * M):
            A, b = tracer_operator(n, s, f * d, False)
            y = march(A, b, 50.0 / n, TIMES)
            for t in TIMES:
                D[f"fine_{n * n}_{name}_{t:.0f}"] = rms(to_cells(y[t], n) - x[t])
    D["refine_rises_small"] = sum(D[f"fine_10000_without_{t:.0f}"] > D[f"fine_2500_without_{t:.0f}"]
                                  for t in TIMES)
    D["refine_rises_margin"] = min(abs(D[f"fine_10000_without_{t:.0f}"] / D[f"fine_2500_without_{t:.0f}"] - 1)
                                   for t in TIMES)
    return D


def criterion(D, cfg):
    """Cases of the dispersion table with ``D`` above or below ``|u| w / 2`` for zones of width ``w``.

    ``|u| w / 2`` is the numerical dispersion of the flows between well-mixed zones (the mean
    speed of the larger component times half the zone width).  Of the 24 cases (two flows, two
    coefficients, zones of 1 m and 0.2 m, three times) the count above, the count of those where
    dispersion between the zones lowers the error, the count below and the count of those where
    it raises it.
    """
    out = dict(crit_above=0, crit_above_lowered=0, crit_below=0, crit_below_raised=0)
    margin = np.inf
    for flow, strength in (("chosen", cfg.strength), ("other", cfg.other_strength)):
        u, v = face_velocities(M, strength)
        half = max(abs(u).mean(), abs(v).mean()) * LENGTH / M / 2
        for dk, d in (("big", cfg.dispersion), ("small", cfg.small_dispersion)):
            for zs, width in (("m1", 5), ("m02", 1)):
                for t in TIMES:
                    w_, wo_ = (D[f"zd_{flow}_{dk}_{zs}_{k}_{t:.0f}"] for k in ("with", "without"))
                    margin = min(margin, abs(w_ / wo_ - 1))
                    if d > half * width:
                        out["crit_above"] += 1
                        out["crit_above_lowered"] += int(w_ < wo_)
                    else:
                        out["crit_below"] += 1
                        out["crit_below_raised"] += int(w_ > wo_)
    out["crit_margin"] = margin
    return out


def dispersion(cfg, data):
    """Dispersion between zones on two flows and two coefficients, and the refinement of zones.

    The field and the zone models share the dispersion coefficient ``D`` (the zone model
    "with" has ``D`` between its zones, the model "without" is Eq. 5).  Zones of 1 m are the
    100 blocks, zones of 0.2 m are one per cell.
    """
    D, small = {}, cfg.small_dispersion
    for flow, s in (("chosen", cfg.strength), ("other", cfg.other_strength)):
        for dk, d in (("big", cfg.dispersion), ("small", small)):
            F = field(100, s, d, cfg.antidiffusion)
            x = {t: to_cells(F[t], 100) for t in TIMES}
            z = blocks(10)
            for name, f in (("without", cfg.cells_dispersion), ("with", cfg.cells_exchange)):
                sol = solve_zones(z, s, dispersion=f * d)
                A, b = tracer_operator(M, s, f * d, False)
                y = march(A, b, 1.0, TIMES)
                for t in TIMES:
                    D[f"zd_{flow}_{dk}_m1_{name}_{t:.0f}"] = rms(sol[t][z] - x[t])
                    D[f"zd_{flow}_{dk}_m02_{name}_{t:.0f}"] = rms(y[t] - x[t])
            if flow == "chosen":
                for k in (5, 10, 25):
                    zk = blocks(k)
                    sol = solve_zones(zk, s)
                    for t in TIMES:
                        D[f"refine_{dk}_{k * k}_{t:.0f}"] = rms(sol[t][zk] - x[t])
                for t in TIMES:       # one zone per cell: the march above, Eq. 5 without dispersion
                    D[f"refine_{dk}_2500_{t:.0f}"] = D[f"zd_chosen_{dk}_m02_without_{t:.0f}"]
            if flow == "chosen" and dk == "small":
                D.update(finer_zones(cfg, s, d))
    pairs = [(f, t) for f in ("chosen", "other") for t in TIMES]
    cmp = lambda dk, zs, op: [op(D[f"zd_{f}_{dk}_{zs}_with_{t:.0f}"],   # noqa: E731
                                 D[f"zd_{f}_{dk}_{zs}_without_{t:.0f}"]) for f, t in pairs]
    D["disp_lowers_big_02"] = sum(cmp("big", "m02", lambda a, b: a < b))
    D["disp_raises_small_02_chosen"] = sum(cmp("small", "m02", lambda a, b: a > b)[:3])
    D["disp_raises_small_02_other"] = sum(cmp("small", "m02", lambda a, b: a > b)[3:])
    D["disp_raises_big_m1_chosen"] = sum(cmp("big", "m1", lambda a, b: a > b)[:3])
    D["disp_raises_big_m1_other"] = sum(cmp("big", "m1", lambda a, b: a > b)[3:])
    D.update(criterion(D, cfg))
    D["disp_margin"] = min(abs(r) for r in (cmp("big", "m02", lambda a, b: a / b - 1)
                                            + cmp("small", "m02", lambda a, b: a / b - 1)
                                            + cmp("big", "m1", lambda a, b: a / b - 1)))
    for dk in ("big", "small"):
        D[f"refine_falls_{dk}"] = sum(
            all(D[f"refine_{dk}_{a}_{t:.0f}"] > D[f"refine_{dk}_{b}_{t:.0f}"]
                for a, b in ((25, 100), (100, 625), (625, 2500))) for t in TIMES)
    return D


def network(cfg, data):
    """Second routes of the zone model: an explicit 5 x 5 network and one zone in closed form."""
    z, D = blocks(5), {}
    W, feed, out = explicit_network(5, cfg.strength)
    vol = (LENGTH / 5)**2
    s = solve_ivp(lambda t, x: (W @ x + feed - (W.sum(0) + out) * x) / vol, (0, 300),
                  np.zeros(25), method="DOP853", rtol=1e-12, atol=1e-14, t_eval=TIMES)
    if s.status != 0:
        raise RuntimeError(s.message)
    a = solve_zones(z, cfg.strength, net_flows=cfg.net_flows)
    D["network_gap"] = max(abs(a[t] - s.y[:, i]).max() for i, t in enumerate(TIMES))
    one = solve_zones(blocks(1), cfg.strength)
    D["one_zone_gap"] = max(abs(one[t][0] + np.expm1(-t / (TAU * cfg.volume_factor)))
                            for t in TIMES)
    return D


# ---------------------------------------------------------------- reaction A + B -> P
def zone_production(zone, strength, k, t_end=300.0):
    """Production per tank volume to ``t_end`` and mean P of a zone model (adaptive, no pymrm.newton)."""
    A, b = zone_matrix(zone, strength)
    n, w = len(b), np.bincount(zone) / len(zone)

    def rhs(t, y):
        x, p = y[:n], y[n:-1]
        r = k * (1 - x - p) * (x - p)
        return np.concatenate((A @ x + b, A @ p + r, [w @ r]))

    s = solve_ivp(rhs, (0, t_end), np.zeros(2 * n + 1), method="DOP853", rtol=1e-11, atol=1e-13)
    if s.status != 0:
        raise RuntimeError(s.message)
    return float(s.y[-1, -1]), float(w @ s.y[n:-1, -1])


def reaction_stage(p, p0, x, A, k, h, jac_rate=1.0):
    """Residual and exact Jacobian of one implicit stage for P: ``p - p0 - h (A p + r)``.

    ``r = k x_A x_B`` with ``x_A = 1 - x - p`` and ``x_B = x - p``; P enters with no feed.
    """
    r = k * (1 - x - p) * (x - p)
    dr = -k * (1 - 2 * p) * jac_rate
    g = p - p0 - h * (A @ p + r)
    return g, sp.eye_array(len(p), format="csc") - h * (A + sp.diags_array(dr, format="csc"))


def production_newton(cfg, k, n=50, dt=2.0, t_end=300.0):
    """Production in the full field: SDIRK stages solved by :func:`pymrm.newton`."""
    A, b = tracer_operator(n, cfg.strength, cfg.dispersion, cfg.antidiffusion)
    h = GAMMA * dt
    lu = sla.splu(sp.eye_array(n * n, format="csc") - h * A)
    x, p, total = np.zeros(n * n), np.zeros(n * n), 0.0
    r = lambda x, p: k * np.mean((1 - x - p) * (x - p))   # noqa: E731

    def stage(x1, p0):
        s = newton(lambda q: reaction_stage(q, p0, x1, A, k, h), p0, tol=1e-10)
        if not s.success:
            raise RuntimeError(s.message)
        return s.x

    for _ in range(round(t_end / dt)):
        x1 = lu.solve(x + h * b)
        p1 = stage(x1, p)
        x2 = lu.solve(x + (1 - GAMMA) / GAMMA * (x1 - x) + h * b)
        p2 = stage(x2, p + (1 - GAMMA) / GAMMA * (p1 - p))
        total += dt * ((1 - GAMMA) * r(x1, p1) + GAMMA * r(x2, p2))
        x, p = x2, p2
    return total


def production_splitting(cfg, k, n=50, dt=2.0, t_end=300.0):
    """The same production by Strang splitting with the exact solution of the reaction step."""
    A, b = tracer_operator(n, cfg.strength, cfg.dispersion, cfg.antidiffusion)
    lu = sla.splu(sp.eye_array(n * n, format="csc") - GAMMA * dt * A)
    x, p, total = np.zeros(n * n), np.zeros(n * n), 0.0

    def transport(v, s):
        k1 = lu.solve(A @ v + s)
        k2 = lu.solve(A @ (v + (1 - GAMMA) * dt * k1) + s)
        return v + dt * ((1 - GAMMA) * k1 + GAMMA * k2)

    def react(p, x, h):
        a, c = 1 - x - p, x - p
        lo, hi = np.minimum(a, c), np.maximum(a, c)
        d = hi - lo
        near = d < 1e-9
        e = -np.expm1(-k * h * d)
        dp = np.where(near, k * h * lo * hi / (1 + k * h * hi),
                      lo * hi * e / np.where(near, 1.0, hi - lo * (1 - e)))
        return p + dp, dp.mean()

    for _ in range(round(t_end / dt)):
        p, y = react(p, x, dt / 2)
        total += y
        p, x = transport(p, 0 * b), transport(x, b)
        p, y = react(p, x, dt / 2)
        total += y
    return total


def reaction(cfg, data):
    """Production to 300 s at two rate constants: field (newton), splitting, zone models."""
    D = {}
    for name, da in (("slow", 0.1), ("fast", 10.0)):
        k = da / TAU
        full = field_production(cfg.strength, cfg.dispersion, cfg.antidiffusion, k)
        D[f"production_{name}"] = full
        f = cfg.k_zone * (cfg.k_slow_zone if name == "slow" else 1.0)
        one = blocks(1) if cfg.excess_zone == "one" else blocks(10)
        for zname, z in (("one", one), ("blocks", blocks(10))):
            D[f"excess_{zname}_{name}"] = 100 * (zone_production(z, cfg.strength, k * f)[0]
                                                 / full - 1)
    D["excess_fall"] = min(D["excess_one_slow"] - D["excess_one_fast"], D["excess_one_fast"])
    k = 10.0 / TAU
    flow = cfg.strength, cfg.dispersion, cfg.antidiffusion
    split = field_splitting(*flow, k, 50)
    D["newton_gap"] = abs(field_production(*flow, k * cfg.k_newton) / split - 1)
    D["production_grid"] = abs(field_splitting(*flow, k * cfg.k_fine, 100) / split - 1)
    return D


@lru_cache(maxsize=None)
def field_production(strength, dispersion, antidiffusion, k):
    """Cached :func:`production_newton` on the page's grid (n = 50, dt = 2 s)."""
    return production_newton(Config(strength=strength, dispersion=dispersion,
                                    antidiffusion=antidiffusion), k)


@lru_cache(maxsize=None)
def field_splitting(strength, dispersion, antidiffusion, k, n):
    """Cached :func:`production_splitting` on n x n cells with dt = 100/n s."""
    return production_splitting(Config(strength=strength, dispersion=dispersion,
                                       antidiffusion=antidiffusion), k, n, 100.0 / n)


def jacobian(cfg, data):
    """Exact Jacobian of the reaction stage against central differences (n = 10)."""
    n, k = 10, 10.0 / TAU
    A, _ = tracer_operator(n, cfg.strength, cfg.dispersion, cfg.antidiffusion)
    rng = np.random.default_rng(1)
    x, p = rng.uniform(0.2, 0.8, n * n), rng.uniform(0.0, 0.1, n * n)
    r = check_jacobian(lambda q: reaction_stage(q, 0 * p, x, A, k, 2.0, cfg.jac_rate), p)
    return {"jacobian_error": float(r["max_rel_error"])}


STUDIES = {"tables": tables, "sections": sections, "ladder": ladder, "companion": companion,
           "zones": zones, "dispersion": dispersion, "network": network, "reuse": reuse,
           "reaction": reaction,
           "jacobian": jacobian}


def run(cfg, names, data):
    """Results of the named studies under one configuration."""
    out = {}
    for n in names:
        out.update(STUDIES[n](cfg, data))
    return out


# ---------------------------------------------------------------- check values
def check_rows(data, B):
    """Every row of ``data/check_values.csv`` from the page's functions.

    Parameters
    ----------
    data : dict
        The page's data sets.
    B : dict
        Results of the studies ``tables`` and ``ladder`` at the page's configuration.
    """
    C, s = {}, C0.strength
    for t, c in [(t, c) for t in (100, 200, 300) for c in T1_CASES] + [(200, c) for c in T2_NEW]:
        g = _tag(t, c)
        for row, key in (("lower_bound", "floor"), ("ratio_min_corner", "corner"),
                         ("ratio_nominal", "ratio"), ("lower_bound_rel_percent", "floor_percent"),
                         ("product", "product"), ("rate_excess_percent", "rate"),
                         ("rate_excess_low", "rate_low"), ("rate_excess_high", "rate_high")):
            C[f"T_{row}_{g}"] = B[f"{key}_{g}"]
    C["T_violations_table1_of_9"], C["T_violations_table2_new_of_4"] = B["t1_count"], B["t2_count"]
    for t in (100, 200, 300):
        C[f"T_product_t{t}_CFD"] = B[f"product_{t}_CFD"]
        C[f"T_perfect_mixing_t{t}"] = B[f"mixed_{t}"]
        C[f"T_rate_excess_percent_t{t}_perfect"] = B[f"rate_mixed_{t}"]
        for c in ("CFD",) + T1_CASES:
            C[f"T_mean_outlet_{c}_{t - 100}_{t}"] = B[f"outlet_{c}_{t}"]
    for a, b in ((5., 5.), (2., .5), (8., 9.5)):
        C[f"F_psi_{a:g}_{b:g}"] = float(stream(a, b, s))
    C["F_u_max_inlet"] = float(velocity_x(0., .5, s))
    C["F_u_5_0"] = float(velocity_x(5., 0., s))
    C["F_strain2_2_3"] = float(strain_property(2., 3., s, 1e-3))
    cells = limit_cells(C0)
    var = {t: (4 * to_cells(field(200, s, C0.dispersion, True)[t], 200).var()
               - to_cells(field(100, s, C0.dispersion, True)[t], 100).var()) / 3 for t in TIMES}
    z5, z1 = blocks(5), blocks(1)
    a5, a1 = solve_zones(z5, s), solve_zones(z1, s)
    C["Z_exchange_total_5x5"] = float(explicit_network(5, s)[0].sum())
    for t in TIMES:
        g = f"t{t:.0f}"
        for row, key in (("mean", "mean"), ("std", "sigma"), ("third", "third"),
                         ("product", "product")):
            C[f"X_{row}_{g}"] = B[f"limit_{key}_{t:.0f}"]
        C[f"X_std_cells_0p2m_{g}"] = float(np.sqrt(var[t]))
        e = score(a5[t], cells[t], z5)
        C[f"Z_mean_5x5_{g}"], C[f"Z_std_5x5_{g}"] = float(a5[t].mean()), float(a5[t].std())
        C[f"Z_rms_5x5_{g}"], C[f"Z_between_5x5_{g}"] = e["rms"], e["between"]
        C[f"Z_within_5x5_{g}"] = e["within"]
        C[f"Z_one_zone_rms_{g}"] = score(a1[t], cells[t], z1)["rms"]
    for da in (1, 10, 100):
        for name, z in (("one", z1), ("5x5", z5)):
            y, p = zone_production(z, s, da / TAU)
            C[f"R_production_{name}_Da{da}"], C[f"R_mean_P_{name}_Da{da}"] = y, p
    i, j = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
    test = np.exp(-i / 3) * np.cos(j / 4)
    for tol in (0.3, 0.1):
        z = delta_zones(test[None], [tol])
        C[f"D_zones_test_field_tol{tol}"] = int(z.max() + 1)
        C[f"D_largest_zone_tol{tol}"] = int(np.bincount(z).max())
    return C

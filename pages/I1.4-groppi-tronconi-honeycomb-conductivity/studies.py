"""Studies of page I1.4 as functions of one configuration, so that every break row reruns the same code.

``run(cfg, data, only)`` returns every quantity the page states, by name. ``Config`` holds the page's CHOSEN values
and every defect a break row injects (each through one field, everywhere that field enters the studies run).
``check_rows`` maps the results onto the names of ``data/check_values.csv``. Cell and continuum solves are cached
for the length of one run (one process), keyed by everything that enters them.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from pymrm import compute_boundary_values
from pymrm.checks import find_roots, observed_orders

import model as M

NU_CHOSEN = 3.0                                    # CHOSEN (not printed by the paper)
NU_SCAN = tuple(np.geomspace(0.3, 30.0, 7))        # Table 1's Nu range, 7 geometric points (CHOSEN)
EPS_RANGE = (0.1, 0.9)                             # Table 1
KS_NODES = tuple(np.geomspace(M.KS_F4, 1000.0, 13))
POINTS = ((0.3, 5.4), (0.3, 1000.0), (0.5, 5.4), (0.5, 1000.0), (0.7, 5.4), (0.7, 50.0), (0.7, 1000.0),
          (0.9, 5.4), (0.9, 1000.0))               # the 9 cell points of C2
C3_POINTS = ((0.7, 5.4), (0.7, 1000.0), (0.5, 1000.0), (0.9, 1000.0))
CELL_LADDER = (2, 4, 8, 16)
CONT_LEVELS = (1, 2, 4, 8)
RING_NZ = (400, 800, 1600)
FIG3_KS = (50.0, 100.0, 200.0, 500.0, 650.0)
FIG2_READ_ERROR = 3 / 430.5 * np.log(10.0)         # 2 px per read and 1 px for the frame corners (sidecar), relative
FIG3_READ_ERROR = 0.1                              # 1 px per read and 1 px for the corners (sidecar), points
FIG2_LINE_WIDTH = 6 / 430.5 * np.log(10.0)         # the drawn line, about 6 px at 430.5 px per decade (sidecar), relative
LAYER = 0.01                                       # 1 % of T*_ext - 1 (CHOSEN level for Q24)
STUDIES = ("eq12", "cell", "cell_ladder", "sup", "continuum", "ring", "scan", "crossover", "layer", "collocation",
           "truncation")


@dataclass(frozen=True)
class Config:
    """CHOSEN values and injected defects (defaults: the page's baseline)."""

    r2_div: float = 2.0             # Eq. 11: R2/2 in parallel with R3
    fig_level: bool = False         # Figs. 2-3 read with a horizontal axis, the tilt of the scan ignored (a defect)
    kg_term: float = 1.0            # Eq. 11: the gas resistance R3 present
    cell_p: float = 3.0             # cell grading power toward the interface
    cell_wall: str = "sqrt"         # half wall (1 - sqrt(eps))/2 (Fig. 1a)
    cell_swap: bool = False         # frame and core materials swapped (a defect)
    duality: str = "cell"           # C4 product from the cell ("eq12": Eq. 12 put in the product)
    limiter: str = "linear"         # gas limiter (linear upwind; "upwind": limiter zero)
    pymrm_kz_factor: float = None   # pymrm continuum only: k_as / k_s (None: 1 - eps)
    pymrm_nu_r: int = 1             # pymrm continuum only: radial geometry
    outlet_read: str = "face"       # Q from the transported outlet face ("extrapolated": a reading defect)
    cont_ks: tuple = (5.4, 1000.0)  # k_s* of the continuum ladders
    cont_levels: tuple = CONT_LEVELS
    n_rings: int = 20               # ring surrogate: D*/2 rings
    ring_nu_r: int = 1              # ring surrogate geometry (0: slab rings, a defect)
    ring_pymrm_kz_factor: float = None   # pymrm ring route only: k_as / k_s
    kz_factor: float = None         # every modal and semi-discrete route: k_as / k_s (None: 1 - eps)
    kr_factor: float = 4.0          # the factor 4 of Eq. 2 (layer study)
    laplacian: str = "cylinder"     # collocation Laplacian in x = r^2
    cross_nus: tuple = NU_SCAN      # Nu values of the crossover study
    sup_ks: tuple = (5.4, 1000.0)   # k_s* of the sup over eps
    n_modes: int = 4000             # Bessel modes of every modal route
    spline: str = "cubic"           # interpolant of log(f12 / f_cell) between the 13 nodes ("linear": a defect)


C0 = Config()
_CELL = {}


def f12(cfg, eps, ks):
    return M.eq12(eps, ks, cfg.r2_div, cfg.kg_term)


def cell_value(cfg, eps, ks, m, swap=None, mean="harmonic", p=None, wall=None):
    """f_cell on level m (cached within the run)."""
    swap = cfg.cell_swap if swap is None else swap
    key = (round(eps, 12), round(ks, 12), m, cfg.cell_p if p is None else p, cfg.cell_wall if wall is None else wall,
           swap, mean)
    if key not in _CELL:
        _CELL[key] = M.cell_conductivity(eps, ks, m, swap=swap, p=key[3], wall=key[4], mean=mean)
    return _CELL[key]


def cell_rich(cfg, eps, ks, swap=None, mean="harmonic", p=None):
    """Richardson value of levels 8 and 16 at order 2."""
    f8 = cell_value(cfg, eps, ks, 8, swap, mean, p)["f"]
    f16 = cell_value(cfg, eps, ks, 16, swap, mean, p)["f"]
    return f16 + (f16 - f8) / 3.0


def one_root(cfg, roots):
    """The single root of a scan; the baseline raises otherwise, a break row records nan (no root to report)."""
    if len(roots) == 1:
        return roots[0]
    if cfg == C0:
        raise ValueError(f"expected one root, found {len(roots)}")
    return np.nan


# ---------------------------------------------------------------------------------------------- Figs. 2 and 3
def through_frame(x, y, corners, level=False):
    """Pixels to fractions (u from the left, v from the top) of a tilted plot frame, bilinear in its four corners.

    Parameters
    ----------
    x, y : ndarray
        Pixel columns and rows in the crop.
    corners : dict
        ``top_left``, ``top_right``, ``bottom_left`` and ``bottom_right`` as [x, y] in the same crop.
    level : bool
        Put the right corners at the height of the left ones (the tilt ignored, a defect).

    Returns
    -------
    u, v : ndarray
        Fractions of the frame width and height.
    """
    tl, tr, bl, br = (np.array(corners[k], float) for k in ("top_left", "top_right", "bottom_left", "bottom_right"))
    if level:
        tr[1], br[1] = tl[1], bl[1]
    u, v = np.full(len(x), 0.5), np.full(len(x), 0.5)
    for _ in range(20):    # Newton on the bilinear map; the frame is nearly a rectangle
        ub, vb = u[:, None], v[:, None]
        r = (1 - ub) * (1 - vb) * tl + ub * (1 - vb) * tr + (1 - ub) * vb * bl + ub * vb * br - np.column_stack([x, y])
        J = np.stack([(1 - vb) * (tr - tl) + vb * (br - bl), (1 - ub) * (bl - tl) + ub * (br - tr)], axis=-1)
        d = np.linalg.solve(J, r[..., None])[..., 0]
        u, v = u - d[:, 0], v - d[:, 1]
    return u, v


def fig2_reads(data, level=False):
    """Fig. 2, eps = 0.9: the stored pixels through the frame (log axes, k_s* 1 to 1000, f 1 to 0.03)."""
    d = data["fig2"]
    u, v = through_frame(d["x_px"].to_numpy(), d["y_px"].to_numpy(), data["fig2_corners"], level)
    return pd.DataFrame({"ks_star": 1000.0 ** u, "f": 0.03 ** v})


def fig3_reads(data):
    """Fig. 3: the stored pixels through the frame (linear axes, k_s* 0 to 1000, gap 30 to 0 %).

    Only the columns left of the first one whose ink run touches the last row of the stored window are kept:
    right of it the window cuts the drawn line, which runs into the lower frame line.
    """
    d = data["fig3"]
    u, v = through_frame(d["x_px"].to_numpy(), d["y_px"].to_numpy(), data["fig3_corners"])
    cut = d["y_px"].to_numpy() + 0.5 * (d["run_px"].to_numpy() - 1) >= data["fig3_last_row"]
    n = int(np.argmax(cut)) if cut.any() else len(d)
    return pd.DataFrame({"ks_star": 1000.0 * u, "gap_percent": 30.0 * (1.0 - v)}).iloc[:n]


# ---------------------------------------------------------------------------------------------- R1: Eq. 12
def eq12_study(cfg, data):
    out = {}
    for eps in (0.5, 0.6, 0.7, 0.8, 0.9):
        out[f"f12_eps{eps}_ks50"] = f12(cfg, eps, 50.0)
        out[f"f12_eps{eps}_ks1000"] = f12(cfg, eps, 1000.0)
        out[f"f12_eps{eps}_ksinf"] = f12(cfg, eps, np.inf)
        out[f"f12_ks50_over_ksinf_minus1_eps{eps}"] = f12(cfg, eps, 50.0) / f12(cfg, eps, np.inf) - 1.0
    out["f12_fig4_point"] = f12(cfg, 0.7, 5.4)
    out["f12_eps1e-12_ks5.4"] = f12(cfg, 1e-12, 5.4)
    out["f12_eps1-1e-12_ks5.4_times_ks"] = f12(cfg, 1.0 - 1e-12, 5.4) * 5.4
    out["c1_dev"] = max(abs(out["f12_eps1e-12_ks5.4"] - 1.0), abs(out["f12_eps1-1e-12_ks5.4_times_ks"] - 1.0))
    out["isothermal_bound_over_f12_eps0.7_ks1000"] = M.f_up(0.7, 1.0, 1e-3) / f12(cfg, 0.7, 1000.0)
    out["c2_identity_dev"] = abs(out["isothermal_bound_over_f12_eps0.7_ks1000"] - 1.0)
    for ks in (5.4, 50.0, 1000.0):
        out[f"keller_bounds_product_times_ks_ks{ks}"] = M.f_up(0.7, 1.0, 1.0 / ks) * M.f_low(0.7, 1.0 / ks, 1.0) * ks
    for ks in (5.4, 1000.0):
        out[f"duality_product_of_eq12_times_ks_ks{ks}"] = f12(cfg, 0.7, ks) * M.f_up(0.7, 1.0 / ks, 1.0) * ks
    out["f_low_fig4_point"] = M.f_low(0.7, 1.0, 1.0 / 5.4)
    out["f_low_eps0.7_ks1000"] = M.f_low(0.7, 1.0, 1e-3)
    # M1: "0.35 to 0.035" (p. 2384) against Eq. 12; upper rounding corners over the infimum k_s* -> inf
    out["printed_0.35_upper_corner_over_f12_eps0.5_ksinf"] = 0.355 / f12(cfg, 0.5, np.inf)
    out["printed_0.035_upper_corner_over_f12_eps0.9_ksinf"] = 0.0355 / f12(cfg, 0.9, np.inf)
    out["printed_0.035_over_f12_eps0.9_ks1000"] = 0.035 / f12(cfg, 0.9, 1000.0)
    out["c6_margin"] = 1.0 - max(out["printed_0.35_upper_corner_over_f12_eps0.5_ksinf"],
                                 out["printed_0.035_upper_corner_over_f12_eps0.9_ksinf"])

    def root(fun, lo, hi, log=False):
        return one_root(cfg, find_roots(fun, lo, hi, log=log, xtol=1e-14)["roots"])

    lk = lambda eps, level: root(lambda x: f12(cfg, eps, 10.0 ** x) - level, 0.0, 6.0)
    out["ks_where_f12_eps0.9_equals_0.055_hi"] = 10.0 ** lk(0.9, 0.0555)
    out["ks_where_f12_eps0.9_equals_0.055_lo"] = 10.0 ** lk(0.9, 0.0545)
    out["ks_where_f12_eps0.5_equals_0.37_hi"] = 10.0 ** lk(0.5, 0.375)
    out["eps_where_f12_inf_equals_0.035"] = root(lambda e: f12(cfg, e, np.inf) - 0.035, 0.5, 0.999)
    out["eps_where_f12_inf_equals_0.055"] = root(lambda e: f12(cfg, e, np.inf) - 0.055, 0.5, 0.999)
    # DIGITISED Fig. 2, eps = 0.9 (supporting count beside the closed-form verdict)
    d = fig2_reads(data, cfg.fig_level)
    fr = d["f"].to_numpy()
    inside = (fr >= 0.03) & (fr <= 1.0) & (d["ks_star"].to_numpy() >= 1.0) & (d["ks_star"].to_numpy() <= 1000.0)
    out["fig2_n"] = int(len(d))
    out["fig2_n_outside_frame"] = int(np.sum(~inside))
    out["fig2_n_above_0.0355"] = int(np.sum(fr > 0.0355))
    out["fig2_min_read"] = float(fr.min())
    out["fig2_ks_range"] = (float(d["ks_star"].min()), float(d["ks_star"].max()))
    out["fig2_n_within_read_error"] = int(np.sum(np.abs(fr / f12(cfg, 0.9, d["ks_star"].to_numpy()) - 1.0)
                                                 <= FIG2_READ_ERROR))
    out["fig2_n_within_line_width"] = int(np.sum(np.abs(fr / f12(cfg, 0.9, d["ks_star"].to_numpy()) - 1.0)
                                                 <= FIG2_LINE_WIDTH))
    out["fig2_line_width"] = float(FIG2_LINE_WIDTH)
    out["fig2_over_eq12_min"] = float(np.min(fr / f12(cfg, 0.9, d["ks_star"].to_numpy())) - 1.0)
    out["fig2_over_eq12_max"] = float(np.max(fr / f12(cfg, 0.9, d["ks_star"].to_numpy())) - 1.0)
    return out


# ---------------------------------------------------------------------------------------------- R2: the unit cell
def cell_study(cfg, data):
    out = {}
    lo_m, up_m = [], []
    for eps, ks in POINTS:
        fc = cell_rich(cfg, eps, ks)
        out[f"fcell_eps{eps}_ks{ks}"] = fc
        out[f"bias_f12_over_fcell_minus1_eps{eps}_ks{ks}"] = f12(cfg, eps, ks) / fc - 1.0
        lo_m.append(fc / M.f_low(eps, 1.0, 1.0 / ks) - 1.0)
        up_m.append(f12(cfg, eps, ks) / fc - 1.0)
    out["c2_low_margin"] = min(lo_m)
    out["c2_up_margin"] = min(up_m)
    out["c2_up_margin_at"] = POINTS[int(np.argmin(up_m))]
    if cfg.duality == "cell":
        prod = cell_rich(cfg, 0.7, 5.4) * cell_rich(cfg, 0.7, 5.4, swap=not cfg.cell_swap) * 5.4
    else:
        prod = f12(cfg, 0.7, 5.4) * M.f_up(0.7, 1.0 / 5.4, 1.0) * 5.4
    out["bias_f_up_over_cell_swapped_fig4_point"] = \
        M.f_up(0.7, 1.0 / 5.4, 1.0) / cell_rich(cfg, 0.7, 5.4, swap=not cfg.cell_swap) - 1.0
    out["keller_cell_product_times_ks_fig4_point"] = prod
    out["c4_dev"] = abs(prod - 1.0)
    return out


def cell_ladder_study(cfg, data, rows):
    """C3: orders on m = 2, 4, 8, 16, the Richardson gap to the FEM rows, flux balance, arithmetic-mean shift."""
    out = {}
    orders, gaps, bal = [], [], []
    for eps, ks in C3_POINTS:
        st = observed_orders(lambda m: cell_value(cfg, eps, ks, m)["f"], CELL_LADDER)
        orders += list(st["orders"])
        out[f"c3_orders_eps{eps}_ks{ks}"] = tuple(st["orders"])
        rich = cell_rich(cfg, eps, ks)
        gaps.append(abs(rich / rows[f"fcell_eps{eps}_ks{ks}"] - 1.0))
        for m in CELL_LADDER:
            r = cell_value(cfg, eps, ks, m)
            bal.append((m, abs(r["f_out"] / r["f"] - 1.0), r["roundoff"]))
    out["c3_order_min"], out["c3_order_max"] = min(orders), max(orders)
    out["c3_rich_gap_max"] = max(gaps)
    out["c3_balance_m8"] = max(b for m, b, _ in bal if m <= 8)
    out["c3_balance_m16"] = max(b for m, b, _ in bal if m == 16)
    out["c3_balance_over_roundoff"] = max(b / ro for _, b, ro in bal)
    ar = cell_rich(cfg, 0.7, 5.4, mean="arithmetic")
    out["arith_mean_shift"] = abs(ar / cell_rich(cfg, 0.7, 5.4) - 1.0)
    return out


def sup_study(cfg, data):
    """C5: bias over the 13 spline nodes (monotone in k_s*) and its sup over Table 1's eps."""
    out = {}
    b = np.array([f12(cfg, 0.7, k) / cell_rich(cfg, 0.7, k) - 1.0 for k in KS_NODES])
    out["c5_n_increasing"] = int(np.sum(np.diff(b) > 0))
    out["c5_min_rel_increment"] = float(np.min(np.diff(b) / np.abs(b[1:])))
    for ks in cfg.sup_ks:
        neg = lambda e: -(f12(cfg, e, ks) / cell_rich(cfg, e, ks) - 1.0)
        grid = np.linspace(EPS_RANGE[0], EPS_RANGE[1], 9)
        vals = np.array([neg(e) for e in grid])
        k = int(np.argmin(vals))
        if k in (0, len(grid) - 1):     # at or beyond an end of the range: the end value (baseline asserts not)
            out[f"bias_max_over_table1_eps_ks{ks}"] = -float(vals[k])
            out[f"eps_at_bias_max_ks{ks}"] = float(grid[k])
            continue
        res = minimize_scalar(neg, bounds=(grid[k - 1], grid[k + 1]), method="bounded",
                              options={"xatol": 1e-4})
        out[f"bias_max_over_table1_eps_ks{ks}"] = -float(res.fun)
        out[f"eps_at_bias_max_ks{ks}"] = float(res.x)
    return out


# ---------------------------------------------------------------------------------------------- R3: continuum
def continuum_study(cfg, data):
    out = {}
    lim = M.linear_upwind if cfg.limiter == "linear" else M.first_order_upwind
    orders, gaps, wmax, worders, cons, nonmono, nits = [], [], [], [], [], 0, []
    for ks in cfg.cont_ks:
        qe = M.modal_q(0.7, ks, NU_CHOSEN, n_modes=cfg.n_modes)
        err, werr = [], []
        for m in cfg.cont_levels:
            c = M.Continuum(0.7, ks, NU_CHOSEN, 50 * m, 40 * m, limiter=lim, kz_factor=cfg.pymrm_kz_factor,
                            nu_r=cfg.pymrm_nu_r)
            r = c.solve(cfg.outlet_read)
            err.append(r["Q"] / qe - 1.0)
            cons.append(abs(r["Q_wall"] / r["Q"] - 1.0))
            nonmono += r["n_nonmono"]
            nits.append(r["nit"])
            _, _, w1, _ = compute_boundary_values(r["W"], c.zf, c.zc,
                                                  ({"a": 1, "b": 0, "d": 0.0}, {"a": 1, "b": 0, "d": 0.0}), axis=0)
            wm, _ = M.modal_profiles(0.7, ks, NU_CHOSEN, c.rc, n_modes=cfg.n_modes)
            werr.append(float(np.max(np.abs(np.ravel(w1) - wm))))
            out[f"cont_Q_ks{ks}_m{m}"] = r["Q"]
        out[f"cont_err_ks{ks}"] = tuple(err)
        e = np.abs(np.array(err))
        if len(e) >= 2:
            orders += list(np.log2(e[:-1] / e[1:]))
            we = np.array(werr)
            worders += list(np.log2(we[:-1] / we[1:]))
        if len(err) >= 2:
            q4, q8 = out[f"cont_Q_ks{ks}_m{cfg.cont_levels[-2]}"], out[f"cont_Q_ks{ks}_m{cfg.cont_levels[-1]}"]
            gaps.append(abs((q8 + (q8 - q4) / 3.0) / qe - 1.0))
        wmax.append(werr[-1])
        out[f"cont_wmax_ks{ks}"] = werr[-1]
    if orders:
        out["c8_order_min"], out["c8_order_max"] = float(min(orders)), float(max(orders))
        out["c8_worder_min"], out["c8_worder_max"] = float(min(worders)), float(max(worders))
    if gaps:
        out["c8_rich_gap_max"] = max(gaps)
    out["c8_wmax"] = max(wmax)
    out["c8_nonmono"] = nonmono
    out["c9_cons_max"] = max(cons)
    out["newton_its_max"], out["newton_its_min"] = max(nits), min(nits)
    return out


def ring_study(cfg, data):
    """C10 part: the pymrm ring solve (20 uniform radial cells, nz 400/800/1600, Richardson in z) against the
    semi-discrete route, exact in z."""
    out = {}
    gaps, zord = [], []
    for ks in (5.4, 1000.0):
        q_semi = M.ring_q(0.7, ks, NU_CHOSEN, cfg.n_rings, kz_factor=cfg.kz_factor)
        st = observed_orders(lambda nz: M.Continuum(0.7, ks, NU_CHOSEN, nz, cfg.n_rings, uniform_r=True,
                                                    kz_factor=cfg.ring_pymrm_kz_factor).solve()["Q"], RING_NZ)
        gaps.append(abs(st["extrapolated"] / q_semi - 1.0))
        zord += list(st["orders"])
        out[f"ring_pymrm_Q_ks{ks}"] = float(st["extrapolated"])
    out["c10_route_gap_max"] = max(gaps)
    out["c10_z_orders"] = tuple(zord)
    return out


# ---------------------------------------------------------------------------------------------- R4: effect vs gap
def effect_and_gaps(cfg, ks, nu, fcell, **gk):
    """Q with Eq. 12 and its relative excess over Q with the cell value and over the two ring grids; ``gk`` goes to
    ``model.groups`` (for example ``lstar``)."""
    gk = dict(kz_factor=cfg.kz_factor, **gk)
    f = f12(cfg, 0.7, ks)
    q12 = M.modal_q(0.7, ks, nu, f=f, n_modes=cfg.n_modes, **gk)
    qc = M.modal_q(0.7, ks, nu, f=fcell, n_modes=cfg.n_modes, **gk)
    qq = M.ring_q(0.7, ks, nu, cfg.n_rings, "pymrm", f=f, nu_r=cfg.ring_nu_r, **gk)
    q2 = M.ring_q(0.7, ks, nu, cfg.n_rings, "two_point", f=f, nu_r=cfg.ring_nu_r, **gk)
    return q12, q12 / qc - 1.0, q12 / qq - 1.0, q12 / q2 - 1.0


LSTAR_LONG = 200.0           # CHOSEN, five times the L* of the paper's Figs. 3 and 4
SCAN_SERIES = ("eq12_effect_on_Q", "ring_gap_quadratic", "ring_gap_two_point")


def searched_extreme(fun, grid, vals, sign, xatol=1e-5):
    """Extreme of ``fun(ln x)`` over ``[grid[0], grid[-1]]`` (``sign`` +1 maximum, -1 minimum): the scan extreme
    ``vals`` refined by a bounded search between its two neighbours; an extreme at an end of the scan is the end
    value. Returns ``(value, ln x)``."""
    v = sign * np.asarray(vals)
    k = int(np.argmax(v))
    if k in (0, len(v) - 1):
        return float(vals[k]), float(grid[k])
    res = minimize_scalar(lambda ln: -sign * fun(ln), bounds=(grid[k - 1], grid[k + 1]), method="bounded",
                          options={"xatol": xatol})
    if -res.fun < v[k]:      # the scan point is the better of the two
        return float(vals[k]), float(grid[k])
    return float(-sign * res.fun), float(res.x)


def scan_study(cfg, data):
    out = {}
    n_inf_interior = 0
    for ks in (5.4, 50.0, 1000.0):
        fc = cell_rich(cfg, 0.7, ks)
        rows = np.array([effect_and_gaps(cfg, ks, nu, fc)[1:] for nu in NU_SCAN])
        lnu = np.log(NU_SCAN)
        sup, inf = {}, {}
        for j, name in enumerate(SCAN_SERIES):
            fj = lambda ln, j=j: effect_and_gaps(cfg, ks, float(np.exp(ln)), fc)[1 + j]
            sup[name], nsup = searched_extreme(fj, lnu, rows[:, j], +1)
            inf[name], ninf = searched_extreme(fj, lnu, rows[:, j], -1)
            out[f"{name}_sup_over_Nu_ks{ks}"] = sup[name]
            out[f"Nu_at_{name}_sup_ks{ks}"] = float(np.exp(nsup))
            n_inf_interior += int(inf[name] < rows[:, j].min())
        out[f"nu_spread_quadratic_sup_ks{ks}"] = sup["ring_gap_quadratic"] / inf["ring_gap_quadratic"]
        out[f"nu_spread_two_point_sup_ks{ks}"] = sup["ring_gap_two_point"] / inf["ring_gap_two_point"]
        out[f"effect_inf_ks{ks}"], out[f"effect_sup_ks{ks}"] = inf["eq12_effect_on_Q"], sup["eq12_effect_on_Q"]
        out[f"gap_q_inf_ks{ks}"], out[f"gap_q_sup_ks{ks}"] = inf["ring_gap_quadratic"], sup["ring_gap_quadratic"]
        out[f"gap_2_inf_ks{ks}"], out[f"gap_2_sup_ks{ks}"] = inf["ring_gap_two_point"], sup["ring_gap_two_point"]
        for j, name in enumerate(("eq12_effect_on_Q", "ring_gap_quadratic", "ring_gap_two_point")):
            out[f"{name}_min_over_Nu_ks{ks}"] = float(rows[:, j].min())
            out[f"{name}_max_over_Nu_ks{ks}"] = float(rows[:, j].max())
        q12, eff, gq, g2 = effect_and_gaps(cfg, ks, NU_CHOSEN, fc)
        out[f"Q_Nu3_eq12_ks{ks}"] = q12
        out[f"eq12_effect_on_Q_Nu3_ks{ks}"] = eff
        out[f"ring_gap_quadratic_Nu3_ks{ks}"] = gq
        out[f"ring_gap_two_point_Nu3_ks{ks}"] = g2
        if ks == 5.4:       # the same case in a longer honeycomb
            _, out["long_effect"], out["long_gap_quadratic"], out["long_gap_two_point"] = \
                effect_and_gaps(cfg, ks, NU_CHOSEN, fc, lstar=LSTAR_LONG)
        out[f"nu_spread_quadratic_ks{ks}"] = float(rows[:, 1].max() / rows[:, 1].min())
        out[f"nu_spread_two_point_ks{ks}"] = float(rows[:, 2].max() / rows[:, 2].min())
    for ks in (100.0, 200.0, 500.0):
        _, _, out[f"ring_gap_quadratic_Nu3_ks{ks}"], out[f"ring_gap_two_point_Nu3_ks{ks}"] = \
            effect_and_gaps(cfg, ks, NU_CHOSEN, f12(cfg, 0.7, ks))
    # C10 orderings, margins as ratios (> 0 means the ordering holds)
    e_lo, e_hi = out["eq12_effect_on_Q_min_over_Nu_ks5.4"], out["eq12_effect_on_Q_max_over_Nu_ks5.4"]
    out["c10_margin_ks5.4_quadratic"] = out["ring_gap_quadratic_min_over_Nu_ks5.4"] / e_hi - 1.0
    out["c10_margin_ks5.4_two_point"] = out["ring_gap_two_point_min_over_Nu_ks5.4"] / e_hi - 1.0
    e_lo = out["eq12_effect_on_Q_min_over_Nu_ks1000.0"]
    out["c10_margin_ks1000_quadratic"] = e_lo / out["ring_gap_quadratic_max_over_Nu_ks1000.0"] - 1.0
    out["c10_margin_ks1000_two_point"] = e_lo / out["ring_gap_two_point_max_over_Nu_ks1000.0"] - 1.0
    out["c10_margin_min"] = min(out[k] for k in out if k.startswith("c10_margin_ks"))
    # the same margins from the searched extremes (a ratio of the smallest of one over the largest of the other, minus 1)
    out["c10_margin_searched_ks5.4_quadratic"] = out["gap_q_inf_ks5.4"] / out["effect_sup_ks5.4"] - 1.0
    out["c10_margin_searched_ks5.4_two_point"] = out["gap_2_inf_ks5.4"] / out["effect_sup_ks5.4"] - 1.0
    out["c10_margin_searched_ks1000_quadratic"] = out["effect_inf_ks1000.0"] / out["gap_q_sup_ks1000.0"] - 1.0
    out["c10_margin_searched_ks1000_two_point"] = out["effect_inf_ks1000.0"] / out["gap_2_sup_ks1000.0"] - 1.0
    out["c10_margin_searched_min"] = min(out[k] for k in out if k.startswith("c10_margin_searched_ks"))
    out["n_scan_min_interior"] = n_inf_interior
    # pointwise flip in Nu over the whole interval [0.3, 30], both closures, k_s* 5.4 and 1000
    n_flip = 0
    for ks in (5.4, 1000.0):
        fc = cell_rich(cfg, 0.7, ks)
        for j in (2, 3):
            g = lambda lnu, j=j: (lambda v: v[j] - v[1])(effect_and_gaps(cfg, ks, float(np.exp(lnu)), fc))
            n_flip += len(find_roots(g, np.log(0.3), np.log(30.0), n_scan=24)["roots"])
    out["c10_n_nu_flips"] = n_flip
    # Fig. 3, DIGITISED, scale only: printed ratios, not claimed
    d = fig3_reads(data)
    out["fig3_ks_last"] = float(d["ks_star"].iloc[-1])
    rat = []
    for ks in FIG3_KS:
        g_dig = float(np.interp(ks, d["ks_star"], d["gap_percent"])) / 100.0
        _, _, gq, g2 = effect_and_gaps(cfg, ks, NU_CHOSEN, f12(cfg, 0.7, ks))
        rat.append((ks, g_dig, g_dig / gq, g_dig / g2))
    out["fig3_ratios"] = tuple(rat)
    return out


def fcell_spline(cfg):
    """f_cell(k_s*) at eps 0.7 between the 13 nodes: cubic spline of log(f12 / f_cell) in log k_s*
    (``cfg.spline = "linear"``: piecewise linear, a defect)."""
    nodes = np.log(KS_NODES)
    lr = np.log([f12(cfg, 0.7, k) / cell_rich(cfg, 0.7, k) for k in KS_NODES])
    if cfg.spline == "cubic":
        spl = CubicSpline(nodes, lr)
    else:
        spl = lambda x: np.interp(x, nodes, lr)
    return lambda ks: f12(cfg, 0.7, ks) / np.exp(spl(np.log(ks)))


def crossover_study(cfg, data):
    """C11: k_s* where the Eq. 12 effect equals the ring gap, f_cell(k_s*) from a spline of log(bias) in log k_s*
    through the 13 nodes."""
    out = {}
    nodes = np.array(KS_NODES)
    fcell = fcell_spline(cfg)
    chk = []
    for k in range(len(nodes) - 1):  # the midpoint of every node interval
        km = float(np.sqrt(nodes[k] * nodes[k + 1]))
        chk.append(abs(fcell(km) / cell_rich(cfg, 0.7, km) - 1.0))
    out["c11_spline_check_first"] = chk[0]
    out["c11_spline_check"] = max(chk[1:])
    out["c11_spline_checks"] = tuple(chk)
    out["c11_intervals"] = {}       # (closure, Nu) -> index of the node interval holding the crossover
    for j, closure in ((2, "quadratic"), (3, "two_point")):
        xs = []
        for nu in cfg.cross_nus:
            g = lambda lk: (lambda v: v[1] - v[j])(effect_and_gaps(cfg, float(np.exp(lk)), nu,
                                                                     fcell(float(np.exp(lk)))))
            r = one_root(cfg, find_roots(g, np.log(M.KS_F4), np.log(1000.0), n_scan=16, xtol=1e-10)["roots"])
            xs.append(float(np.exp(r)))
            if not np.isfinite(r):
                continue
            out["c11_intervals"][(closure, nu)] = int(np.searchsorted(nodes, xs[-1]) - 1)
            if abs(nu - NU_CHOSEN) < 1e-12:
                out[f"ks_crossover_eq12_effect_equals_ring_gap_{closure}_Nu3"] = xs[-1]
                out[f"effect_at_crossover_{closure}_Nu3"] = effect_and_gaps(cfg, xs[-1], nu, fcell(xs[-1]))[1]
        if len(xs) > 1:
            xs = np.array(xs)
            out[f"ks_crossover_{closure}_min_over_Nu_scan"] = float(np.min(xs))     # nan if any Nu has none
            out[f"ks_crossover_{closure}_max_over_Nu_scan"] = float(np.max(xs))
            if np.all(np.isfinite(xs)):
                out[f"Nu_at_ks_crossover_{closure}_min_over_Nu_scan"] = cfg.cross_nus[int(np.argmin(xs))]
                out[f"Nu_at_ks_crossover_{closure}_max_over_Nu_scan"] = cfg.cross_nus[int(np.argmax(xs))]
                # the extremes over the whole Nu interval: the scan extreme refined by a bounded search in ln Nu
                lnu = np.log(cfg.cross_nus)

                def x_of(ln, j=j):
                    lk = one_root(cfg, find_roots(
                        lambda q: (lambda v: v[1] - v[j])(effect_and_gaps(cfg, float(np.exp(q)), float(np.exp(ln)),
                                                                           fcell(float(np.exp(q))))),
                        np.log(M.KS_F4), np.log(1000.0), n_scan=8, xtol=1e-10)["roots"])
                    return float(np.exp(lk))

                sup, nsup = searched_extreme(x_of, lnu, xs, +1, xatol=1e-3)
                out[f"ks_crossover_{closure}_sup_over_Nu"] = sup
                out[f"Nu_at_ks_crossover_{closure}_sup"] = float(np.exp(nsup))
                inf, _ = searched_extreme(x_of, lnu, xs, -1, xatol=1e-3)
                out[f"ks_crossover_{closure}_inf_over_Nu"] = inf
        if closure == "quadratic" and len(xs) > 1 and np.isfinite(np.min(xs)):
            out.update(_crossover_with_cell(cfg, cfg.cross_nus[int(np.argmin(xs))], float(np.min(xs)), fcell))
    return out


def _crossover_with_cell(cfg, nu, x0, fcell):
    """The crossover at ``nu`` with the cell solved at the root (secant steps from the spline root ``x0``)."""
    def h(ks):
        v = effect_and_gaps(cfg, ks, nu, cell_rich(cfg, 0.7, ks))
        return v[1] - v[2]
    a, b = x0, 1.001 * x0
    ha, hb = h(a), h(b)
    for _ in range(3):
        a, b, ha = b, b - hb * (b - a) / (hb - ha), hb
        hb = h(b)
    # the shift is a difference of two roots: its fifth digit moves with the BLAS kernel, so it is kept to three
    return {"ks_crossover_quadratic_min_cell": b, "ks_crossover_quadratic_min_cell_shift": float(f"{b / x0 - 1.0:.3g}"),
            "Nu_at_ks_crossover_quadratic_min_cell": nu}


# ---------------------------------------------------------------------------------------------- R3: outlet layer
def layer_study(cfg, data):
    out = {}
    W, T = M.modal_profiles(0.7, 5.4, NU_CHOSEN, np.array([0.8, 0.9, 0.95, 0.98, 1.0]), kr_factor=cfg.kr_factor,
                            n_modes=cfg.n_modes)
    for i, r in enumerate((0.8, 0.9, 0.95, 0.98)):
        out[f"W_outlet_r{r}_fig4_Nu3"] = float(W[i])
        out[f"T_outlet_r{r}_fig4_Nu3"] = float(T[i])
    out["T_gas_outlet_at_wall_fig4_Nu3"] = float(T[-1])
    for k, name in ((0, "W"), (1, "T")):
        g = lambda r: (M.modal_profiles(0.7, 5.4, NU_CHOSEN, np.array([r]), kr_factor=cfg.kr_factor,
                                 n_modes=cfg.n_modes)[k][0] - 1.0) \
            / (M.TEXT - 1.0) - LAYER
        rr = one_root(cfg, find_roots(g, 0.3, 0.995, n_scan=48, xtol=1e-12)["roots"])
        out[f"layer_1pct_{name}_outlet_in_pitches_fig4_Nu3"] = (1.0 - rr) * M.DSTAR / 2.0
    # DIGITISED Fig. 4 W*, scale only: mean and max deviation of the outlet W at the CHOSEN Nu (printed)
    d = data["fig4"]
    dev = {}
    for nu in (0.3, 1.0, 3.0, 10.0, 30.0):
        wm, _ = M.modal_profiles(0.7, 5.4, nu, d["r_star"].to_numpy(), n_modes=cfg.n_modes)
        dd = d["W_star"].to_numpy() - wm
        dev[nu] = (float(np.mean(dd)), float(np.max(np.abs(dd))))
    out["fig4_dev"] = dev
    return out


# ---------------------------------------------------------------------------------------------- R5: collocation
def collocation_study(cfg, data):
    out = {}
    q = M.modal_q(0.7, 5.4, NU_CHOSEN, n_modes=cfg.n_modes)
    for n in (3, 6, 9):
        out[f"collocation_rel_err_Q_N{n}_jacobi10_fig4_Nu3"] = \
            M.collocation_q(n, 0.7, 5.4, NU_CHOSEN, laplacian=cfg.laplacian) / q - 1.0
    out["collocation_rel_err_Q_N9_jacobi00_fig4_Nu3"] = \
        M.collocation_q(9, 0.7, 5.4, NU_CHOSEN, alpha=0.0, laplacian=cfg.laplacian) / q - 1.0
    for n in (6, 9):
        e = [abs(M.collocation_q(n, 0.7, 5.4, nu, laplacian=cfg.laplacian) / M.modal_q(0.7, 5.4, nu, n_modes=cfg.n_modes) - 1.0)
             for nu in NU_SCAN]
        out[f"collocation_max_abs_rel_err_Q_N{n}_over_Nu_fig4"] = max(e)
        out[f"collocation_Nu_at_max_err_N{n}_fig4"] = NU_SCAN[int(np.argmax(e))]
    return out


def truncation_study(cfg, data):
    """The Bessel-mode truncation: Q and the outlet profiles with ``cfg.n_modes`` against four times as many modes."""
    out = {}
    n = cfg.n_modes
    out["modal_truncation_Q"] = max(
        abs(M.modal_q(0.7, ks, nu, n_modes=n) / M.modal_q(0.7, ks, nu, n_modes=4 * n) - 1.0)
        for ks in (5.4, 50.0, 1000.0) for nu in (0.3, 3.0, 30.0))
    rr = np.linspace(0.7, 1.0, 61)
    dev = []
    for ks in (5.4, 1000.0):
        w1, t1 = M.modal_profiles(0.7, ks, NU_CHOSEN, rr, n_modes=n)
        w4, t4 = M.modal_profiles(0.7, ks, NU_CHOSEN, rr, n_modes=4 * n)
        dev += [float(np.max(np.abs(w1 - w4))), float(np.max(np.abs(t1 - t4)))]
    out["modal_truncation_profiles"] = max(dev)
    return out


def run(cfg, data, rows, only=STUDIES):
    """Every study named in ``only``; returns one dict."""
    out = {}
    for s in only:
        if s == "eq12":
            out.update(eq12_study(cfg, data))
        elif s == "cell":
            out.update(cell_study(cfg, data))
        elif s == "cell_ladder":
            out.update(cell_ladder_study(cfg, data, rows))
        elif s == "sup":
            out.update(sup_study(cfg, data))
        elif s == "continuum":
            out.update(continuum_study(cfg, data))
        elif s == "ring":
            out.update(ring_study(cfg, data))
        elif s == "scan":
            out.update(scan_study(cfg, data))
        elif s == "crossover":
            out.update(crossover_study(cfg, data))
        elif s == "layer":
            out.update(layer_study(cfg, data))
        elif s == "collocation":
            out.update(collocation_study(cfg, data))
        elif s == "truncation":
            out.update(truncation_study(cfg, data))
    return out


def check_rows(base, names):
    """The results under the names of data/check_values.csv (every row)."""
    alias = {"Q_fig4_point_Nu3_eq12": "Q_Nu3_eq12_ks5.4"}
    comp = {}
    for n in names:
        if n in base:
            comp[n] = base[n]
        elif n in alias:
            comp[n] = base[alias[n]]
    comp["Q_fig4_point_Nu3_cell"] = M.modal_q(0.7, 5.4, NU_CHOSEN, f=base["fcell_eps0.7_ks5.4"])
    return comp

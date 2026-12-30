"""CO2 over aqueous MEA: two equilibrium curves and an isothermal countercurrent absorber.

The printed formula is Eqs. 11 and 14 of Gabrielsen, Michelsen, Stenby and Kontogeorgis
(2005), Ind. Eng. Chem. Res. 44, 3348-3354. The version with bicarbonate adds the return of
carbamate to bicarbonate (Eq. 5 of the paper) with one more equilibrium constant, fitted on
this page. Internally pressures are in kPa, temperatures in K, loadings in mol CO2 per mol MEA.

For use elsewhere: :func:`pressure` and :func:`loading`, which check their inputs.
"""

import warnings
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares

from pymrm import (checks, compute_boundary_values, construct_coefficient_matrix,
                   construct_convflux_upwind, construct_div, construct_grad, newton)

M_MEA, M_WATER = 61.08, 18.015  # g/mol, CHOSEN
KH_FIT = (1.436923708, 2870.396559)  # K_h = exp(a - b/T), the fit of this page (fit_reversion)
FIT_MAX = 0.5939                     # largest measured loading in that fit
FIT_SETS = ("Shen and Li", "in-house")


@dataclass(frozen=True)
class Config:
    """Constants and choices; a break row is this object with one field changed."""

    A: float = 30.96            # Table 1, p. 3350
    B: float = -10584.0         # K
    C: float = -7.187
    bound_in_total: bool = False  # True: X_CO2 counts the CO2 in the moles of solution
    kh: tuple = KH_FIT
    kh_factor: float = 1.0
    kh_isothermal: bool = False   # True: K_h keeps its value at 40 C
    kh_per_amine: bool = False    # True: K_h/a0 keeps its value at 30 wt%
    gamma: bool = True            # Hoff (2003), Eq. A1.14
    k6_factor: float = 1.0
    cutoff: float = 0.40          # lowest loading in the fit of K_h, CHOSEN
    border: float = 0.48          # upper end of the range stated in the paper
    ceiling: float = 0.50         # loading that the printed formula cannot reach
    swap_parity: bool = False     # True: the axes of Fig. 3 exchanged
    total: float = 101.325        # kPa
    lean: float = 0.20
    capture: float = 0.90
    units: float = 3.0
    p_gas: float = 12.0           # kPa
    T_design: tuple = (313.15, 333.15, 353.15)
    T_hot: float = 373.15         # K, the temperature of the one set measured above 80 C that the rule meets
    refit_sets: tuple = ("Shen and Li", "in-house", "Dugas")  # sets for the refit of five constants
    refit_law: str = "printed"    # form whose A, B and C are refitted among the rivals
    over_least: float = 1.05      # solvent rate over the formula's least rate, for the heights
    wet_gas: bool = True          # pilot runs: entering gas saturated with water at its inlet temperature
    lean_ode: float = None        # lean loading in the solve_ivp route only
    lean_column: float = None     # lean loading in the pymrm route only
    column_cases: tuple = ()      # subset of the grid cases; empty: all
    column: tuple = ()            # keyword arguments of Column, as pairs


CONFIG = Config()


# -- equilibrium ---------------------------------------------------------------

def amine_fraction(w):
    """Mole fraction of MEA in the CO2-free solution from its weight fraction."""
    return (w / M_MEA) / (w / M_MEA + (1 - w) / M_WATER)


def reversion_constant(T, cfg=CONFIG):
    """K_h(T) = x_MEA x_HCO3 / x_carbamate, the constant fitted on this page."""
    a, b = cfg.kh
    return cfg.kh_factor * np.exp(a - b / (313.15 if cfg.kh_isothermal else np.asarray(T, float)))


def published_constant(T, cfg=CONFIG):
    """The same constant from Hoff (2003), Eqs. A1.13 and A1.14, after Austgen et al. (1989)."""
    T = np.asarray(T, float)
    g = 4.162e-6 * T**2 + 5.781e-4 * T - 0.3561 if cfg.gamma else 1.0
    return cfg.k6_factor * np.exp(2.8898 - 3635.09 / T) / g


def species(theta, a0, K):
    """Bicarbonate and free amine per mole of MEA; ``K = 0`` gives the printed formula."""
    k = np.asarray(K) / a0
    q = 1 - 2 * theta + k
    root = np.sqrt(q * q + 4 * k * theta)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(q > 0, 2 * k * theta / (q + root), 0.5 * (root - q))
    return b, 1 - 2 * theta + b


def ln_pressure(theta, T, a0, K=0.0, cfg=CONFIG):
    """ln of the CO2 pressure in kPa; Eqs. 11 and 14, with bicarbonate when ``K > 0``."""
    theta = np.asarray(theta, float)
    b, free = species(theta, a0, K)
    x = np.log1p(a0 * theta) if cfg.bound_in_total else 0.0
    return (cfg.A + cfg.B / T + cfg.C * a0 * theta - x
            + np.log(theta) + np.log(theta - b) - 2 * np.log(free))


def dln_pressure(theta, a0, K=0.0, cfg=CONFIG):
    """Derivative of :func:`ln_pressure` with respect to the loading."""
    k = K / a0
    b, free = species(theta, a0, K)
    # b f = k (theta - b), f = 1 - 2 theta + b
    db = (k + 2 * b) / (free + b + k)
    df = -2 + db
    return cfg.C * a0 + 1 / theta + (1 - db) / (theta - b) - 2 * df / free


def solve_loading(p, T, a0, K=0.0, cfg=CONFIG, steps=60):
    """Loading at a CO2 pressure (kPa) by bisection on the whole range of the formula."""
    lp, T, a0, K = np.broadcast_arrays(np.log(np.asarray(p, float)), T, a0, K)
    lo = np.full(lp.shape, 1e-12)
    hi = np.where(K > 0, 1.0 - 1e-12, 0.5 - 1e-16)
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        with np.errstate(divide="ignore"):
            low = ln_pressure(mid, T, a0, K, cfg) < lp
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return 0.5 * (lo + hi)


def _check_inputs(T, w):
    T, w = np.asarray(T, float), np.asarray(w, float)
    if np.any((T < 298.0) | (T > 393.3)) or not np.all(np.isfinite(T)):
        raise ValueError("T must lie between 298.15 and 393.15 K (25 to 120 C)")
    if np.any((w < 0.1499) | (w > 0.3001)) or not np.all(np.isfinite(w)):
        raise ValueError("w is the weight fraction of MEA, 0.15 to 0.30")
    return T, w


def _warn_range(theta, bicarbonate):
    top = FIT_MAX if bicarbonate else 0.48
    if np.any((theta < 0.02) | (theta > top)):
        warnings.warn(f"loading outside 0.02 to {top:.3g}: " + (
            "above the largest loading in the fit, or below the range of the paper" if bicarbonate
            else "outside the range the paper states"), stacklevel=3)


def pressure(theta, T, w, bicarbonate=True):
    """CO2 pressure in kPa over an MEA solution, in one step from the loading.

    Parameters
    ----------
    theta : float or array
        Loading, mol CO2 per mol MEA.
    T : float or array
        Temperature, K, 298.15 to 393.15.
    w : float
        Weight fraction of MEA in the CO2-free solution, 0.15 to 0.30.
    bicarbonate : bool
        True: the version with bicarbonate. False: the printed formula, for loadings below 0.5.

    Raises
    ------
    ValueError
        Outside the ranges of ``T`` and ``w``, or at a loading at which the form has no value.
    """
    T, w = _check_inputs(T, w)
    theta = np.asarray(theta, float)
    top = 1.0 if bicarbonate else 0.5
    if not np.all((theta > 0) & (theta < top)):
        raise ValueError(f"the loading must lie between 0 and {top}")
    _warn_range(theta, bicarbonate)
    return np.exp(ln_pressure(theta, T, amine_fraction(w), reversion_constant(T) if bicarbonate else 0.0))


def loading(p, T, w, bicarbonate=True):
    """Loading at a CO2 pressure ``p`` in kPa: a root, in both forms.

    The formula is explicit from the loading to the pressure only. ``T``, ``w`` and
    ``bicarbonate`` as for :func:`pressure`. Raises ``ValueError`` for ``p <= 0`` and
    outside the ranges of ``T`` and ``w``. Warns when the result lies outside 0.02 to 0.48
    (printed formula) or outside 0.02 to ``FIT_MAX``, the largest loading in the fit of the
    constant (version with bicarbonate). The unit of ``p`` is not checked: a pressure in bar
    or mbar raises nothing and returns the loading for that number of kPa.
    """
    T, w = _check_inputs(T, w)
    p = np.asarray(p, float)
    if not np.all((p > 0) & np.isfinite(p)):
        raise ValueError("p is the CO2 pressure in kPa and must be positive")
    theta = solve_loading(p, T, amine_fraction(w), reversion_constant(T) if bicarbonate else 0.0)
    _warn_range(theta, bicarbonate)
    return theta


# -- measurements --------------------------------------------------------------

def collect_points(hoff, inhouse, dugas):
    """One table (lab, w, T, theta, p, a0) of the five sets of measurements.

    The solution of Dugas and Rochelle, 7 mol MEA per kg water, is 29.95 wt% and is taken as 30.
    """
    names = {"lee-1976": "Lee", "jou-1995": "Jou", "shen-li-1992": "Shen and Li"}
    h = pd.DataFrame({"lab": hoff.source.map(names), "w": hoff.MEA_wt_percent / 100,
                      "T": hoff.T_C + 273.15, "theta": hoff.loading, "p": hoff.p_CO2_kPa})
    s = pd.DataFrame({"lab": "in-house", "w": 0.30, "T": inhouse.T_C + 273.15,
                      "theta": inhouse.loading, "p": inhouse.p_CO2_kPa})
    d = pd.DataFrame({"lab": "Dugas", "w": 0.30, "T": dugas.T_K,
                      "theta": dugas.m_CO2_mol_per_kg / dugas.m_MEA_mol_per_kg, "p": dugas.p_CO2_kPa})
    out = pd.concat([h, s, d], ignore_index=True)
    if out.lab.isna().any():
        raise ValueError("unknown source name in the solubility table")
    out["a0"] = amine_fraction(out.w)
    return out


def sixth_points(aronu):
    """The points of Aronu et al. (2011, 2012) in the columns of :func:`collect_points`; in no fit of this page."""
    return pd.DataFrame({"lab": "Aronu", "w": aronu.MEA_wt_percent / 100, "T": aronu.T_C + 273.15, "theta": aronu.loading,
                         "p": aronu.p_CO2_kPa, "a0": amine_fraction(aronu.MEA_wt_percent / 100)})


def constant_for(points, law, cfg=CONFIG):
    """K for each point: ``law`` is 'printed', 'bicarbonate' or 'published'."""
    if law == "printed":
        return np.zeros(len(points))
    K = (reversion_constant if law == "bicarbonate" else published_constant)(points["T"].to_numpy(), cfg)
    K = np.broadcast_to(K, len(points))
    if law == "bicarbonate" and cfg.kh_per_amine:
        K = K * points.a0.to_numpy() / amine_fraction(0.30)
    return K


def loading_error(points, law, cfg=CONFIG):
    """Calculated minus measured loading at the measured pressure."""
    return (solve_loading(points.p.to_numpy(), points["T"].to_numpy(), points.a0.to_numpy(),
                          constant_for(points, law, cfg), cfg) - points.theta.to_numpy())


def rms(x):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(x))))


def fit_reversion(points, cfg=CONFIG, sets=FIT_SETS):
    """Fit ``K_h = exp(a - b/T)`` by least squares in the loading; returns ``(a, b)``."""
    q = points[points.lab.isin(sets) & (points.theta > cfg.cutoff)]

    def res(x):
        return loading_error(q, "bicarbonate", replace(cfg, kh=(x[0] + 10 * x[1], 3331.5 * x[1])))

    s = least_squares(res, [-7.2, 0.9], jac="3-point", xtol=1e-14, ftol=1e-14, gtol=1e-14)
    return float(s.x[0] + 10 * s.x[1]), float(3331.5 * s.x[1])


def refit_printed(points, cfg=CONFIG, law="printed", keep_heat=False):
    """Refit A, B and C by least squares in the loading; ``law`` as in :func:`constant_for`.

    ``keep_heat`` leaves B, and with it the heat of absorption, at its value in ``cfg``."""
    def conf(x):
        b = cfg.B / 1000 if keep_heat else x[2]
        return replace(cfg, A=x[0] - 1000 * b / 333.15, B=1000 * b, C=10 * x[1])

    x0 = [cfg.A + cfg.B / 333.15, cfg.C / 10, cfg.B / 1000][:2 if keep_heat else 3]
    s = least_squares(lambda x: loading_error(points, law, conf(x)), x0, jac="3-point",
                      xtol=1e-12, ftol=1e-12, gtol=1e-12)
    return conf(s.x)


def falling_range(cfg, w=0.30):
    """Smallest slope of ln p of the printed form, and the loadings between which it is negative (nan if nowhere).

    ``d ln p / d theta = 2/theta + 4/(1 - 2 theta) + C a0`` for Eqs. 11 and 14, for loadings of 0.02 to 0.48."""
    t = np.linspace(0.02, 0.48, 461)
    slope = 2 / t + 4 / (1 - 2 * t) + cfg.C * amine_fraction(w)
    down = t[slope < 0]
    return (float(slope.min()), *((float(down[0]), float(down[-1])) if down.size else (np.nan, np.nan)))


def dissolved_error(points, cfg=CONFIG):
    """Loading error of the printed formula with physically dissolved CO2 added.

    Solubility in water ``H = 2.82e6 exp(-2044/T)`` Pa m3/mol; 1000 kg/m3 for the solution.
    """
    H = 2.82e6 * np.exp(-2044 / points["T"].to_numpy())
    extra = points.p.to_numpy() * 1000 / H / (points.w.to_numpy() * 1e6 / M_MEA)
    return loading_error(points, "printed", cfg) + extra, extra


def interpolated_loading(points, lab, T, p):
    """Measured loading at ``p``, linear in ln p between the two neighbouring points."""
    q = points[(points.lab == lab) & np.isclose(points["T"], T)].sort_values("p")
    if len(q) < 2 or not q.p.iloc[0] <= p <= q.p.iloc[-1]:
        return np.nan
    return float(np.interp(np.log(p), np.log(q.p), q.theta))


# -- absorber ------------------------------------------------------------------

@dataclass(frozen=True)
class Case:
    """One absorber: temperature (K), CO2 pressure of the entering gas (kPa), curve, 30 wt% MEA."""

    T: float = 313.15
    p: float = 12.0
    law: str = "printed"
    cfg: Config = CONFIG
    a0: float = amine_fraction(0.30)

    @property
    def K(self):
        """Constant of the bicarbonate reaction for this curve."""
        return float(reversion_constant(self.T, self.cfg)) if self.law == "bicarbonate" else 0.0

    @property
    def Y_in(self):
        """Mol CO2 per mol inert gas at the gas inlet."""
        return self.p / (self.cfg.total - self.p)

    def gas_pressure(self, y):
        """CO2 pressure (kPa) at ``y`` = Y/Y_in."""
        Y = y * self.Y_in
        return self.cfg.total * Y / (1 + Y)

    def p_star(self, theta):
        """Equilibrium pressure, kPa."""
        return np.exp(ln_pressure(theta, self.T, self.a0, self.K, self.cfg))

    def rich(self):
        """Loading in equilibrium with the entering gas."""
        return float(solve_loading(self.p, self.T, self.a0, self.K, self.cfg))

    def least_rate(self, capture=None):
        """Least mol MEA per mol CO2 fed: the solvent leaves in equilibrium with the gas."""
        return (capture or self.cfg.capture) / (self.rich() - self.cfg.lean)


_X, _W = np.polynomial.legendre.leggauss(8)


def _log_nodes(length, panels=48):
    """Gauss nodes and weights on (0, length), clustered at 0 through s = exp(v)."""
    edges = np.linspace(np.log(length) - 39.0, np.log(length), panels + 1)
    h = np.diff(edges)[:, None] / 2
    v = (edges[:-1, None] + h + h * _X).ravel()
    s = np.exp(v)
    return s, (h * _W).ravel() * s


def transfer_units(case, capture, r, free_power=0.0):
    """Transfer units for a capture at ``r`` mol MEA per mol CO2 fed, by quadrature.

    ``free_power`` lets the coefficient fall as a power of the free amine relative to that
    of the lean solution.
    """
    cfg, y_out = case.cfg, 1.0 - capture
    s, w = _log_nodes(capture / 2)

    def integrand(up):
        theta = cfg.lean + up / r
        c = 1.0
        if free_power:
            f0 = species(cfg.lean, case.a0, case.K)[1]
            c = (species(theta, case.a0, case.K)[1] / f0) ** free_power
        return cfg.total * case.Y_in / (c * (case.gas_pressure(y_out + up) - case.p_star(theta)))

    return float(np.sum(w * integrand(s)) + np.sum(w * integrand(capture - s)))


def capture_limit(case, r):
    """Largest capture at ``r``: equilibrium at the gas inlet or at the solvent inlet."""
    p0 = float(case.p_star(case.cfg.lean))
    top = 1 - p0 / (case.cfg.total - p0) / case.Y_in
    return min(top, r * (case.rich() - case.cfg.lean))


def capture_at(case, r, units=None):
    """Capture of a column with ``units`` transfer units, by a root of the quadrature."""
    units, c_max = units or case.cfg.units, capture_limit(case, r)

    def f(x):
        return transfer_units(case, c_max - np.exp(x), r) - units

    lo, hi = np.log(1e-12), np.log(c_max * 0.999)
    if f(lo) < 0:   # equilibrium within 1e-12 of the limit
        return c_max
    return float(c_max - np.exp(brentq(f, lo, hi, xtol=1e-11)))


def rate_for_capture(case, capture=None, units=None):
    """Mol MEA per mol CO2 fed at which the column reaches ``capture``."""
    capture, units = capture or case.cfg.capture, units or case.cfg.units
    r0 = case.least_rate(capture)
    if transfer_units(case, capture, r0 * (1 + 1e-9)) < units:
        return r0   # the column needs the least rate, to within 1e-9
    s = checks.find_roots(lambda x: transfer_units(case, capture, r0 * (1 + np.exp(x))) - units,
                          np.log(1e-9), np.log(1.0), n_scan=24)
    if len(s["roots"]) != 1:
        raise RuntimeError(f"expected one solvent rate: {s['message']}")
    return r0 * (1 + np.exp(s["roots"][0]))


def transfer_units_ode(case, capture, r):
    """The same number of transfer units by ``solve_ivp`` along the operating line."""
    cfg = case.cfg

    def rhs(y, _):
        gap = case.gas_pressure(y) - case.p_star(cfg.lean + (y - 1 + capture) / r)
        return [cfg.total * case.Y_in / gap]

    s = solve_ivp(rhs, (1 - capture, 1.0), [0.0], method="DOP853", rtol=1e-11, atol=1e-11)
    if s.status != 0:
        raise RuntimeError(s.message)
    return float(s.y[0, -1])


class Column:
    """Countercurrent absorber on ``n`` equal cells, both inlets given, in one Newton solve.

    Fields ``(n, 2)``: y = Y/Y_in, moving up from the gas inlet at z = 0, and the loading,
    moving down from the solvent inlet at z = 1. Each field has its own upwind operator.

    Parameters
    ----------
    second_order : bool
        Replace the upwind face values by averages of the two cells (a break row).
    liquid_factor : float
        Factor on the CO2 taken up by the liquid (a break row; 1 conserves CO2).
    """

    def __init__(self, case, r, n, second_order=False, liquid_factor=1.0):
        self.case, self.r, self.n = case, r, n
        self.shape = shape = (n, 2)
        self.z_f = z = np.linspace(0, 1, n + 1)
        lean = case.cfg.lean
        leave = {"outflow": True}
        # gas: y = 1 at z = 0, leaves at z = 1
        self.bc_gas = ({"a": 0, "b": 1, "d": 1.0}, leave)
        # liquid: theta = lean at z = 1, leaves at z = 0
        self.bc_liquid = (leave, {"a": 0, "b": 1, "d": lean})
        self.div = construct_div(shape, z)
        self.A, self.b = 0, 0
        for v, bc in ((np.array([[1.0, 0.0]]), self.bc_gas), (np.array([[0.0, -r]]), self.bc_liquid)):
            C, c0 = construct_convflux_upwind(shape, z, bc=bc, v=np.broadcast_to(v, (n + 1, 2)))
            self.A, self.b = self.A + self.div @ C, self.b + self.div @ c0
            if second_order:
                G, _ = construct_grad(shape, z)
                half = np.broadcast_to(np.abs(v) * 0.5 / n, (n + 1, 2)).copy()
                half[[0, -1]] = 0.0
                self.A = self.A + self.div @ (construct_coefficient_matrix(half, shape, axis=0) @ G)
        self.sign = np.array([-1.0, liquid_factor])  # leaves the gas, enters the liquid
        self.limit = 0.5 if case.K == 0 else 1.0

    def residual(self, u):
        """Balances of both streams per unit of height, and their Jacobian."""
        case, N = self.case, self.case.cfg.units
        y, theta = u[:, 0], u[:, 1]
        scale = N / (case.cfg.total * case.Y_in)
        Y, p_eq = y * case.Y_in, case.p_star(theta)
        rate = scale * (case.gas_pressure(y) - p_eq)
        g = self.A @ u.reshape(-1, 1) + self.b.reshape(-1, 1) - (rate[:, None] * self.sign).reshape(-1, 1)
        d = np.empty((self.n, 2, 2))
        d[:, :, 0] = (scale * case.cfg.total * case.Y_in / (1 + Y) ** 2)[:, None] * self.sign
        d[:, :, 1] = (-scale * p_eq * dln_pressure(theta, case.a0, case.K, case.cfg))[:, None] * self.sign
        J = self.A - construct_coefficient_matrix(d, ((self.n, 2, 1), (self.n, 1, 2)))
        return g, J

    def solve(self):
        """Profiles, outlet values and the CO2 balance; raises when Newton does not converge."""
        lean = self.case.cfg.lean
        up = 0.5 * (self.z_f[1:] + self.z_f[:-1])
        u0 = np.column_stack([1 - 0.9 * up, lean + 0.5 * (0.5 - lean) * (1 - up)])
        upper = np.array([2.0, self.limit * (1 - 1e-12)])
        s = newton(self.residual, u0, tol=1e-11, maxfev=100, stagnation=True,
                   bounds=(np.array([1e-12, 1e-12]), upper))
        if not s.success:
            raise RuntimeError(f"column did not converge: {s.message}")
        _, _, y_top, _ = compute_boundary_values(s.x[:, :1], self.z_f, bc=self.bc_gas)
        rich, _, _, _ = compute_boundary_values(s.x[:, 1:], self.z_f, bc=self.bc_liquid)
        y_out, rich = float(np.ravel(y_top)[0]), float(np.ravel(rich)[0])
        return {"u": s.x, "capture": 1 - y_out, "rich": rich, "nit": s.nit,
                "balance": (1 - y_out) - self.r * (rich - lean)}


def _orders(e, floor=1e-12):
    """log2 of the ratio of successive errors; nan where either is at the round-off level."""
    e = np.abs(e)
    good = (e[:-1] > floor) & (e[1:] > floor)
    return np.where(good, np.log2(np.maximum(e[:-1], floor) / np.maximum(e[1:], floor)), np.nan)


def grid_study(case, r, ns=(100, 200, 400, 800), **defect):
    """Capture on each grid, both kinds of order, and the Richardson value."""
    runs = [Column(case, r, n, **defect).solve() for n in ns]
    q = np.array([s["capture"] for s in runs])
    exact = capture_at(case, r)
    return {"captures": q, "exact": exact, "nit": max(s["nit"] for s in runs),
            "balance": max(abs(s["balance"]) for s in runs),
            "self_orders": _orders(np.diff(q)),
            "exact_orders": _orders(q - exact),
            "limit": 2 * q[-1] - q[-2], "gap": 2 * q[-1] - q[-2] - exact}


# -- pilot runs ----------------------------------------------------------------

def water_vapour(T_C):
    """Vapour pressure of water in kPa, Buck equation."""
    return 0.61121 * np.exp((18.678 - T_C / 234.5) * T_C / (257.14 + T_C))


def pilot_ratios(runs, law, cfg=CONFIG, shift=0.0):
    """Equilibrium pressure at the rich end over the CO2 pressure of the entering gas."""
    gas = runs.CO2_in_dry_vol_percent / 100 * (runs.P_in_kPa - (water_vapour(runs.T_gas_in_C) if cfg.wet_gas else 0.0))
    T = runs.T_rich_C.to_numpy() + 273.15
    K = reversion_constant(T, cfg) if law == "bicarbonate" else 0.0
    return np.exp(ln_pressure(runs.rich_loading.to_numpy() - shift, T, amine_fraction(0.30), K, cfg)) / gas.to_numpy()


# -- studies: every number the page states, as a function of one Config ---------

LABS = ("Shen and Li", "in-house", "Dugas", "Jou", "Lee")
TAG = {"Shen and Li": "shen", "in-house": "inhouse", "Dugas": "dugas", "Jou": "jou", "Lee": "lee"}
# error of each set: loading, and pressure as a fraction (sidecars; Dugas: 95 % uncertainty)
READING = {"Shen and Li": (0.0005, 0.025), "in-house": (0.002, 0.03), "Dugas": (0.0, 0.10), "Jou": (0.0005, 0.01)}
CASES = [(T, law, r) for T in (313.15, 333.15) for law in ("printed", "bicarbonate") for r in (2.5, 3.0, 3.5)]


def _lab_keys(tag):
    return {f"ratio_{TAG[lab]}_{tag}" for lab in LABS}


def celsius(T):
    """Label of a temperature in whole degrees Celsius."""
    return int(round(T - 273.15))


def study_paper(cfg, D):
    """The drawn curves of Figs. 1 and 2, the hot points above 0.40, and the sides of Fig. 3."""
    c, q, f = D["curves"], D["own"], D["parity"]
    dev = np.log(c.p_CO2_kPa) - ln_pressure(c.loading, c.T_K, amine_fraction(c.MEA_wt_percent / 100), 0.0, cfg)
    q = q[(q.T_K > 372) & (q.loading > 0.40)]
    hot = pd.DataFrame({"theta": q.loading, "T": q.T_K, "p": q.p_CO2_kPa,
                        "a0": amine_fraction(q.MEA_wt_percent / 100)})
    e, k = f.p_exp_kPa.to_numpy(), f.p_calc_kPa.to_numpy()
    if cfg.swap_parity:
        e, k = k, e
    m = D["own"]
    me = m.p_CO2_kPa.to_numpy()
    mk = np.exp(ln_pressure(m.loading.to_numpy(), m.T_K.to_numpy(), amine_fraction(m.MEA_wt_percent.to_numpy() / 100), 0.0, cfg))
    P = D["points"]
    P = P[(P.theta >= 0.02) & (P.theta <= cfg.border) & P.lab.isin(("Jou", "Lee"))]
    pc = np.exp(ln_pressure(P.theta.to_numpy(), P["T"].to_numpy(), P.a0.to_numpy(), 0.0, cfg))
    near = np.array([np.hypot(np.log(P.p.to_numpy()[i] / e), np.log(pc[i] / k)).min() for i in range(len(P))])
    F3 = {"fig3_cross_tol": 0.05}
    for lab, tag in (("Jou", "jou"), ("Lee", "lee")):
        sel = (P.lab == lab).to_numpy()
        F3[f"fig3_{tag}_n"], F3[f"fig3_{tag}_matched"] = int(sel.sum()), int((near[sel] < 0.05).sum())
        F3[f"fig3_{tag}_margin"] = float(np.abs(near[sel] - 0.05).min())
    F3["_fig3_distances"] = {lab: np.sort(near[(P.lab == lab).to_numpy()]) for lab in ("Jou", "Lee")}
    F3.update(fig12_high_n=int((me > 100).sum()), fig12_high_above=int(((me > 100) & (mk > me)).sum()),
              fig12_low_n=int((me < 0.1).sum()), fig12_low_below=int(((me < 0.1) & (mk < me)).sum()))
    return {**F3, "curve_max": float(np.abs(dev).max()), "curve_n": len(c),
            "hot_n": len(q), "hot_rms_printed": rms(loading_error(hot, "printed", cfg)),
            "hot_rms_bicarbonate": rms(loading_error(hot, "bicarbonate", cfg)),
            "fig3_high_n": int((e > 100).sum()), "fig3_high_above": int(((e > 100) & (k > e)).sum()),
            "fig3_margin_high": float(np.abs(np.log(k / e))[e > 100].min()),
            "fig3_margin_low": float(np.abs(np.log(k / e))[e < 0.1].min()), "fig3_low_n": int((e < 0.1).sum()), "fig3_low_below": int(((e < 0.1) & (k < e)).sum())}


def study_ratios(cfg, D):
    """Loadings at the design pressure and the least solvent rate of the formula over each other one."""
    R, lowest, shifted, read = {}, {}, {}, {}
    for T, tag in zip(cfg.T_design, (40, 60, 80)):
        t1 = Case(T, cfg.p_gas, "printed", cfg).rich()
        t2 = Case(T, cfg.p_gas, "bicarbonate", cfg).rich()
        R[f"theta_printed_{tag}"], R[f"theta_bicarbonate_{tag}"] = t1, t2
        R[f"ratio_bicarbonate_{tag}"] = (t2 - cfg.lean) / (t1 - cfg.lean)
        R[f"ratio_per_001_{tag}"] = 0.01 / (t1 - cfg.lean)
        for lab in LABS[:4]:
            m = interpolated_loading(D["points"], lab, T, cfg.p_gas)
            if np.isfinite(m):
                R[f"theta_{TAG[lab]}_{tag}"] = m
                R[f"ratio_{TAG[lab]}_{tag}"] = (m - cfg.lean) / (t1 - cfg.lean)
        r = [R[k] for k in R if k.startswith("ratio_") and k.endswith(f"_{tag}")
             and "001" not in k and "bicarbonate" not in k]
        read[tag] = min(
            (interpolated_loading(D["points"], lab, T, cfg.p_gas / (1 + fp)) - dt - cfg.lean) / (t1 - cfg.lean)
            for lab, (dt, fp) in READING.items() if f"ratio_{TAG[lab]}_{tag}" in R)
        lowest[tag], shifted[tag] = min(r), min(r) - R[f"ratio_per_001_{tag}"]
        R[f"ratio_min_{tag}_4pc"] = min((0.96 * R[f"theta_{TAG[lab]}_{tag}"] - cfg.lean) / (t1 - cfg.lean)
                                        for lab in LABS[:4] if f"theta_{TAG[lab]}_{tag}" in R)
        th = {lab: R[f"theta_{TAG[lab]}_{tag}"] for lab in LABS[:4] if f"theta_{TAG[lab]}_{tag}" in R}
        others = [v for k, v in th.items() if k != "Jou"]
        if th:
            R[f"meas_min_{tag}"], R[f"meas_max_{tag}"] = min(th.values()), max(th.values())
        if "Jou" in th and others:
            R[f"jou_above_{tag}"] = th["Jou"] - max(others)
        if len(others) > 1:
            R[f"spread_{tag}"] = max(others) - min(others)
    R.update(ratio_min_40=lowest[40], ratio_min_60=lowest[60],
             ratio_min_40_shifted=shifted[40], ratio_min_60_shifted=shifted[60],
             ratio_min_40_reading=read[40], ratio_min_60_reading=read[60],
             ratio_max_40=max(R[k] for k in R if k in _lab_keys(40)),
             ratio_max_60=max(R[k] for k in R if k in _lab_keys(60)))
    for t in (40, 60):
        for side in ("min", "max"):
            R[f"excess_{side}_{t}"] = 100 * (R[f"ratio_{side}_{t}"] - 1)  # per cent
    return R


def study_scores(cfg, D):
    """Root mean square loading error per laboratory, on both sides of the stated range."""
    P, R = D["points"], {}
    P = P[P.theta > 0.40]
    for lab in LABS + ("all",):
        q = P if lab == "all" else P[P.lab == lab]
        t = TAG.get(lab, lab)
        for side, z in (("in", q[q.theta <= cfg.border]), ("above", q[q.theta > cfg.border])):
            R[f"n_{side}_{t}"] = len(z)
            for law in ("printed", "bicarbonate"):
                R[f"rms_{side}_{law}_{t}"] = rms(loading_error(z, law, cfg))
    tests = ("dugas", "jou", "lee")
    R["tests_better_above"] = sum(R[f"rms_above_bicarbonate_{t}"] < R[f"rms_above_printed_{t}"] for t in tests)
    R["tests_worse_in"] = sum(R[f"rms_in_bicarbonate_{t}"] > R[f"rms_in_printed_{t}"] for t in tests)
    R["tests_margin_above"] = min(abs(R[f"rms_above_bicarbonate_{t}"] / R[f"rms_above_printed_{t}"] - 1) for t in tests)
    R["tests_margin_in"] = min(abs(R[f"rms_in_bicarbonate_{t}"] / R[f"rms_in_printed_{t}"] - 1) for t in tests)

    def better(points, border):
        """Number of sets that the version with bicarbonate meets better above and below the border."""
        up = down = 0
        for lab in LABS:
            q = points[points.lab == lab]
            a, b = (np.square(loading_error(q, law, cfg)) for law in ("printed", "bicarbonate"))
            hi = (q.theta > border).to_numpy()
            up, down = up + (b[hi].mean() < a[hi].mean()), down + (b[~hi].mean() < a[~hi].mean())
        return int(up), int(down)

    R["_borders"] = {c: better(P, c) for c in (0.45, 0.46, 0.47, 0.48, 0.49)}
    R["_shifts"] = {d: better(P.assign(theta=P.theta + d), cfg.border) for d in (-0.01, 0.01)}
    R["better_above_least"] = min(v[0] for v in list(R["_borders"].values()) + list(R["_shifts"].values()))
    groups = {}
    for (w, T), q in P[P.theta > cfg.border].groupby(["w", "T"]):
        groups[w, celsius(T)] = (len(q),) + tuple(rms(loading_error(q, a, cfg)) for a in ("printed", "bicarbonate"))
    R["_groups"] = groups
    R["groups_n"], R["groups_better"] = len(groups), sum(b < a for _, a, b in groups.values())
    R["n_points"], R["n_above_half"] = len(P), int((P.theta > cfg.ceiling).sum())
    tr = P[P.lab.isin(FIT_SETS)]
    R["rms_fit_printed"], R["rms_fit"] = (rms(loading_error(tr, a, cfg)) for a in ("printed", "bicarbonate"))
    R["rms_all_printed"] = rms(loading_error(P, "printed", cfg))
    R["rms_all_bicarbonate"] = rms(loading_error(P, "bicarbonate", cfg))
    low = D["points"]
    low = low[(low.theta >= 0.02) & (low.theta <= 0.45)]
    cost = {}
    for w, tag in ((0.30, "30"), (0.15, "15")):
        cost[tag] = {}
        for T in (313.15, 333.15, 353.15, 373.15):
            q = low[np.isclose(low.w, w) & np.isclose(low["T"], T, atol=0.1)]
            if len(q) > 2:
                cost[tag][celsius(T)] = tuple(rms(loading_error(q, a, cfg)) for a in ("printed", "bicarbonate"))
        R[f"cost_low_{tag}"] = max(b - a for a, b in cost[tag].values())
    R["_cost"] = cost
    return R


def study_fit(cfg, D):
    """The constant: refitted here, on other cut-offs, on shifted readings and per laboratory."""
    P = D["points"]
    a, b = fit_reversion(P, replace(cfg, kh_factor=1.0))
    k40, k60 = np.exp(a - b / 313.15), np.exp(a - b / 333.15)
    R = {"kh_40": float(k40), "kh_60": float(k60), "kh_slope": b}
    R["kh_stored_gap"] = float(abs(cfg.kh_factor * np.exp(cfg.kh[0] - cfg.kh[1] / 313.15) / k40 - 1))

    def moved(kh):
        return Case(313.15, 12.0, "bicarbonate", replace(cfg, kh=kh)).rich()

    base = moved((a, b))
    cuts = {c: moved(fit_reversion(P, replace(cfg, cutoff=c))) for c in (0.35, 0.45, 0.48)}
    R["cutoff_move"] = max(abs(v - base) for v in cuts.values())
    reads = []
    for lab, dt, fp in (("in-house", 0.002, 1.03), ("Shen and Li", 0.0005, 1.01)):
        for s in (1, -1):
            q = P.copy()
            m = q.lab == lab
            q.loc[m, "theta"] += s * dt
            q.loc[m, "p"] *= fp ** s
            reads.append(moved(fit_reversion(q, cfg)))
    R["reading_move"] = max(abs(v - base) for v in reads)
    kj = fit_reversion(P, cfg, sets=("Jou",))
    R["kh_40_jou"] = float(np.exp(kj[0] - kj[1] / 313.15))
    R["kh_jou_over_fit"] = R["kh_40_jou"] / float(k40)
    return R


def study_rivals(cfg, D):
    """Other ways to come closer to the same points."""
    P = D["points"]
    three = P[P.lab.isin(FIT_SETS + ("Dugas",))]
    in_w = (three.p >= 3) & (three.p <= 16) & (three["T"] < 334)
    window, rest, low = three[in_w], three[~in_w], three[three.p <= 20]
    P75 = P[P.theta > 0.40]
    R = {"window_n": len(window), "refit_n": len(low), "rest_n": len(rest),
         "window_printed": rms(loading_error(window, "printed", cfg)),
         "window_bicarbonate": rms(loading_error(window, "bicarbonate", cfg))}
    R["window_ratio"] = R["window_bicarbonate"] / R["window_printed"]
    law = cfg.refit_law
    c1, c2 = refit_printed(low, cfg, law), refit_printed(window, cfg, law)
    R["refit_wide"], R["refit_window"] = (rms(loading_error(window, law, c)) for c in (c1, c2))
    R["refit_wide_bicarbonate"], R["refit_window_bicarbonate"] = (
        rms(loading_error(window, "bicarbonate", refit_printed(q, cfg, "bicarbonate"))) for q in (low, window))
    R["refit_window_rest"] = rms(loading_error(rest, "printed", c2))
    R["rest_printed"] = rms(loading_error(rest, "printed", cfg))
    kept = refit_printed(window, cfg, law, keep_heat=True)
    R["refit_window_kept"] = rms(loading_error(window, law, kept))
    R["refit_window_kept_rest"] = rms(loading_error(rest, "printed", kept))
    (free, *R["_fall"]), (held, *R["_fall_kept"]) = falling_range(c2), falling_range(kept)
    R["fall_slope"] = max(free, held)   # the less negative of the two refits
    R["printed_heat"] = cfg.B * 8.314462618e-3
    err, extra = dissolved_error(P75, cfg)
    R["dissolved_rms"] = rms(err)
    R["published_rms"] = rms(loading_error(P75, "published", cfg))
    R["published_window"] = rms(loading_error(window, "published", cfg))
    R["measured_rms"] = rms(loading_error(P75, "published", replace(cfg, k6_factor=2 * cfg.k6_factor)))
    R["published_over_fit"] = float(published_constant(313.15, cfg) / reversion_constant(313.15, cfg))
    R["measured_over_fit"] = 2 * R["published_over_fit"]
    return R


def study_joint(cfg, D):
    """All five constants refitted to the three 30 wt% sets that the paper did not use."""
    P = D["points"]
    P = P[P.lab.isin(cfg.refit_sets)]

    def conf(x):
        return replace(cfg, A=x[0] - 1000 * x[1] / 333.15, B=1000 * x[1], C=10 * x[2],
                       kh=(x[3] + 10 * x[4], 3331.5 * x[4]))

    x0 = [cfg.A + cfg.B / 333.15, cfg.B / 1000, cfg.C / 10, -7.2, 0.9]
    s = least_squares(lambda x: loading_error(P, "bicarbonate", conf(x)), x0, jac="3-point",
                      xtol=1e-11, ftol=1e-11, gtol=1e-11)
    c, low = conf(s.x), P[P.theta <= cfg.border]
    return {"joint_theta_40": Case(313.15, 12.0, "bicarbonate", c).rich(),
            "joint_low": rms(loading_error(low, "bicarbonate", c)),
            "kept_low": rms(loading_error(low, "bicarbonate", cfg))}


def study_switch(cfg, D):
    """Ratio of the two pressures at a loading of 0.45: what a change of formula there does."""
    R = {}
    for w in (0.30, 0.15):
        for T in (313.15, 333.15, 353.15):
            a0 = amine_fraction(w)
            K = float(reversion_constant(T, cfg))
            R[f"drop_{int(100 * w)}_{celsius(T)}"] = float(
                1 - np.exp(ln_pressure(0.45, T, a0, K, cfg) - ln_pressure(0.45, T, a0, 0.0, cfg)))
    return R


FLUE_T, FLUE_P, FLUE_LEAN = (313.15, 323.15, 333.15), (3.0, 4.0, 8.0, 12.0, 16.0), (0.15, 0.20, 0.25)  # K, kPa, mol/mol


def study_flue(cfg, D):
    """Flue-gas pressures, temperatures and lean loadings, varied together."""
    ratio, labs, height, where = [], [], [], None
    for T in FLUE_T:
        for p in FLUE_P:
            t1, t2 = Case(T, p, "printed", cfg).rich(), Case(T, p, "bicarbonate", cfg).rich()
            m = [interpolated_loading(D["points"], a, T, p) for a in LABS[:4]]
            for lean in FLUE_LEAN:
                c = replace(cfg, lean=lean)
                ratio.append((t2 - lean) / (t1 - lean))
                labs += [((v - lean) / (t1 - lean), a, T, p, lean) for v, a in zip(m, LABS) if np.isfinite(v)]
                for capture in (0.85, 0.90, 0.95):
                    one, two = Case(T, p, "printed", c), Case(T, p, "bicarbonate", c)
                    r = cfg.over_least * one.least_rate(capture)
                    h = transfer_units(one, capture, r) / transfer_units(two, capture, r)
                    if not height or h > max(height):
                        where = (celsius(T), p, lean, capture)
                    height.append(h)
    v = np.array([x[0] for x in labs])
    # the lean loading cannot change the side of a ratio: count the pairs (set, T, p) once
    pairs = {}
    for r_, a, T, p, lean in labs:
        pairs.setdefault((a, T, p), []).append((r_ > 1, lean, r_))
    mid = {}
    for (a, T, p), v_ in pairs.items():
        m_ = interpolated_loading(D["points"], a, T, p)
        mid[a, T, p] = m_
    base = [(k, [x for x in v_ if np.isclose(x[1], cfg.lean)]) for k, v_ in pairs.items()]
    S = {}
    for tag, test in (("low", lambda m_: m_ <= cfg.border), ("high", lambda m_: m_ > cfg.border)):
        r_ = np.array([x[0][2] for k, x in base if x and test(mid[k])])
        S[f"split_{tag}_n"], S[f"split_{tag}_above"] = len(r_), int((r_ > 1).sum())
        S[f"split_{tag}_min"], S[f"split_{tag}_max"] = (float(r_.min()), float(r_.max())) if len(r_) else (np.nan, np.nan)
    S["flue_pairs_n"] = len(pairs)
    S["flue_pairs_above"] = sum(all(x[0] for x in v_) for v_ in pairs.values())
    S["flue_pairs_side_changes"] = sum(len({x[0] for x in v_}) > 1 for v_ in pairs.values())
    return {**S, "flue_ratio_min": min(ratio), "flue_ratio_max": max(ratio), "flue_n": len(ratio),
            "flue_lab_n": len(v), "flue_lab_above": int((v > 1).sum()), "flue_lab_margin": float(np.abs(v - 1).min()), "flue_lab_min": float(v.min()),
            "flue_lab_max": float(v.max()),
            "height_n": len(height), "height_max": max(height), "_height_where": where,
            "_lab_below": [x for x in labs if x[0] <= 1]}


def study_column(cfg, D):
    """The column with 3 transfer units at 40 C by quadrature."""
    one, two = (Case(313.15, cfg.p_gas, a, cfg) for a in ("printed", "bicarbonate"))
    R = {"capture_printed_3": capture_at(one, 3.0), "capture_bicarbonate_3": capture_at(two, 3.0),
         "rate90_printed": rate_for_capture(one), "rate90_bicarbonate": rate_for_capture(two),
         "least_printed": one.least_rate(), "least_bicarbonate": two.least_rate()}
    gap = []
    for case in (one, two):
        other = replace(case, cfg=replace(cfg, lean=cfg.lean if cfg.lean_ode is None else cfg.lean_ode))
        r = 1.05 * one.least_rate()
        gap.append(abs(transfer_units_ode(other, cfg.capture, r) / transfer_units(case, cfg.capture, r) - 1))
    R["ode_gap"] = max(gap)
    return R


def study_grid(cfg, D):
    """The pymrm column on four grids: orders, limit against the quadrature, CO2 balance."""
    G = {}
    for T, law, r in cfg.column_cases or CASES:
        c = replace(cfg, lean=cfg.lean if cfg.lean_column is None else cfg.lean_column)
        g = grid_study(Case(T, 12.0, law, c), r, **dict(cfg.column))
        exact = capture_at(Case(T, 12.0, law, cfg), r)
        G[celsius(T), law, r] = {**g, "gap": g["limit"] - exact, "exact": exact}
    window = [all(0.93 <= o <= 1.10 for o in g["self_orders"]) for g in G.values()]
    fine = {k: abs(g["captures"][-1] - g["exact"]) for k, g in G.items()}
    # solvent leaves in equilibrium with the entering gas: the CO2 balance alone fixes the capture
    pinched = {k: k[2] * (Case(k[0] + 273.15, 12.0, k[1], cfg).rich() - cfg.lean) - g["exact"] < 1e-4
               for k, g in G.items()}
    slow = [G[k] for k in G if not pinched[k]]
    LD = {}
    for k, g in G.items():
        if pinched[k]:
            lim = capture_limit(Case(k[0] + 273.15, 12.0, k[1], cfg), k[2])
            LD[k] = (lim - g["exact"], lim - g["captures"], g["self_orders"])
    seen = [v for v in LD.values() if v[0] > 1e-11]
    with np.errstate(invalid="ignore", divide="ignore"):   # a defect row can leave a negative gap: its orders are nan
        lo = [_orders(np.log(v[1] / v[0])) for v in seen]
    return {"ld_roundoff_cases": len(LD) - len(seen), "ld_cases": len(seen), "_ld": LD,
            "ld_order_min": min((_nan_extreme(o, np.min) for o in lo), default=np.nan),
            "ld_order_max": max((_nan_extreme(o, np.max) for o in lo), default=np.nan),
            "ld_finest_min": min((float(v[2][-1]) for v in seen), default=np.nan),
            "ld_finest_max": max((float(v[2][-1]) for v in seen), default=np.nan),
            "grid_cases_n": len(G), "grid_cases_in_window": int(sum(window)), "grid_cases_slow": len(slow),
            "order_min": min((g["self_orders"].min() for g in slow), default=np.nan),
            "order_max": max((g["self_orders"].max() for g in slow), default=np.nan),
            "order_exact_min": min((g["exact_orders"].min() for g in slow), default=np.nan),
            "order_exact_max": max((g["exact_orders"].max() for g in slow), default=np.nan),
            "error_800_slow": max((v for k, v in fine.items() if not pinched[k]), default=np.nan),
            "error_800_fast": max([v for k, v in fine.items() if pinched[k]], default=0.0),
            "limit_gap": max(abs(g["gap"]) for g in G.values()),
            "balance": max(g["balance"] for g in G.values()), "newton_max": max(g["nit"] for g in G.values()),
            "_grid": G}


def study_pilot(cfg, D):
    """Equilibrium at the rich end of the 20 pilot runs against the entering gas."""
    a, b = (pilot_ratios(D["pilot"], law, cfg) for law in ("printed", "bicarbonate"))
    more = pilot_ratios(D["pilot"], "printed", cfg, -0.01)
    less = pilot_ratios(D["pilot"], "printed", cfg, 0.01)
    dry = pilot_ratios(D["pilot"], "printed", replace(cfg, wet_gas=False))
    fa, fb = 1 - a, 1 - b            # driving force at the rich end, over the CO2 pressure of the entering gas
    rel = np.abs(fb - fa) / np.abs(fa)
    diff, same = rel > 0.1, np.sign(fa) == np.sign(fb)
    return {"pilot_n": len(a), "pilot_above": int((a > 1).sum()), "pilot_above_bicarbonate": int((b > 1).sum()),
            "pilot_max": float(a.max()), "pilot_max_bicarbonate": float(b.max()),
            "pilot_margin": float(np.abs(a - 1).min()),
            "pilot_max_shifted": float(pilot_ratios(D["pilot"], "printed", cfg, 0.01).max()),
            "pilot_above_less": int((less > 1).sum()), "pilot_margin_less": float(np.abs(less - 1).min()),
            "pilot_margin_more": float(np.abs(more - 1).min()), "pilot_margin_dry": float(np.abs(dry - 1).min()),
            "pilot_above_dry": int((dry > 1).sum()), "pilot_max_dry": float(dry.max()),
            "pilot_above_more": int((more > 1).sum()), "pilot_max_more": float(more.max()),
            "pilot_force_diff_n": int(diff.sum()), "pilot_force_diff_margin": float(np.abs(rel - 0.1).min()),
            "pilot_force_flip_n": int((~same).sum()), "pilot_force_ratio_min": float((fa / fb)[same].min()),
            "_force_runs": [int(i) for i in D["pilot"].run[diff]],
            "pilot_rich_max": float(D["pilot"].rich_loading.max())}


ADVICE_P = (3.0, 4.0, 6.0, 8.0, 12.0, 16.0)   # kPa
RULE_LIMIT = 0.45                            # loading above which the rule takes the version with bicarbonate
ADV_TABLE_P = (2.5, 20.0)                    # kPa, measured points at 80 and 100 C that the rule is tried on
ADV_NEAR_P = (3.0, 5.0)                      # kPa, the points of that table that carry the claims


def advice_rows(cfg, D):
    """Every (set, temperature, pressure) that a measured set brackets: both loadings, and the ratios of the
    least solvent rate of each form to that with the measured loading (linear in ln p between neighbours)."""
    out = []
    for lab in LABS:
        a0 = amine_fraction(0.15 if lab == "Lee" else 0.30)
        for T in cfg.T_design[:2]:
            for p in ADVICE_P:
                m = interpolated_loading(D["points"], lab, T, p)
                if np.isfinite(m):
                    a, b = (float(solve_loading(p, T, a0, k, cfg)) for k in (0.0, float(reversion_constant(T, cfg))))
                    out.append(dict(lab=lab, w=0.15 if lab == "Lee" else 0.30, T=T, p=p, m=m, a=a, b=b,
                                    rP=(m - cfg.lean) / (a - cfg.lean), rB=(m - cfg.lean) / (b - cfg.lean)))
    f = pd.DataFrame(out)
    f["rR"] = np.where(np.maximum(f.a, f.b) <= RULE_LIMIT, f.rP, f.rB)
    return f


def rule_at_points(cfg, D, T, p_range):
    """The rule at the measured points of one temperature, without interpolation.

    Returns (set, kPa, measured loading, form the rule takes, ratio of the least solvent rate of the rule
    to that with the measured loading), sorted by set and pressure."""
    P = D["points"]
    z = P[np.isclose(P["T"], T, atol=0.5) & (P.p >= p_range[0]) & (P.p <= p_range[1])].sort_values(["lab", "p"])
    return [(x.lab, float(x.p), float(x.theta), *rule_ratio(x.p, x.T, 0.15 if x.lab == "Lee" else 0.30, x.theta, cfg))
            for x in z.itertuples()]


def rule_ratio(p, T, w, measured, cfg=CONFIG):
    """Form that the rule takes, and its least solvent rate over that with the measured loading."""
    a, b = (float(solve_loading(p, T, amine_fraction(w), k, cfg)) for k in (0.0, float(reversion_constant(T, cfg))))
    form, t = ("printed", a) if max(a, b) <= RULE_LIMIT else ("bicarbonate", b)
    return form, float((measured - cfg.lean) / (t - cfg.lean))


def _nan_extreme(o, f):
    """Minimum or maximum of the numbers in an array, nan when it holds none."""
    o = np.asarray(o, float)
    o = o[~np.isnan(o)]
    return float(f(o)) if o.size else np.nan


def _range(x):
    x = np.asarray(x, float)
    return (float(x.min()), float(x.max())) if len(x) else (np.nan, np.nan)


def study_advice(cfg, D):
    """The advice tested against the measured sets, and the checks on the interpolation."""
    f, R = advice_rows(cfg, D), {}
    for tag, g in (("30", f[f.w > 0.2]), ("15", f[f.w < 0.2])):
        for form, col in (("printed", "rP"), ("bic", "rB"), ("rule", "rR")):
            R[f"adv{tag}_{form}_min"], R[f"adv{tag}_{form}_max"] = _range(g[col])
        R[f"adv{tag}_n"] = len(g)
    for form, col in (("printed", "rP"), ("bic", "rB"), ("rule", "rR")):
        R[f"adv30nj_{form}_min"], R[f"adv30nj_{form}_max"] = _range(f[(f.w > 0.2) & (f.lab != "Jou")][col])
    R["_border"], move = {}, 0.0
    for lim in (0.44, 0.46):
        rr = np.where(np.maximum(f.a, f.b) <= lim, f.rP, f.rB)
        for tag, sel in (("30", (f.w > 0.2).to_numpy()), ("15", (f.w < 0.2).to_numpy())):
            R["_border"][lim, tag] = _range(rr[sel])
            move = max(move, abs(R["_border"][lim, tag][0] - R[f"adv{tag}_rule_min"]),
                       abs(R["_border"][lim, tag][1] - R[f"adv{tag}_rule_max"]))
    R["rule_border_move"] = move
    R["_adv80"], R["_adv100"] = (rule_at_points(cfg, D, T, ADV_TABLE_P) for T in (cfg.T_design[2], cfg.T_hot))
    near = [x[4] for x in R["_adv80"] if ADV_NEAR_P[0] <= x[1] <= ADV_NEAR_P[1]]
    R["adv80_min"], R["adv80_max"] = _range(near)
    R["adv80_n"] = len(near)
    R["adv100_min"], R["adv100_max"] = _range([x[4] for x in R["_adv100"]])
    R["adv100_sets"] = len({x[0] for x in R["_adv100"]})
    q = D["own"]
    q = q[(q.figure == 2) & np.isclose(q.T_K, cfg.T_hot) & q.p_CO2_kPa.between(*ADV_TABLE_P)]
    R["_fig2_hot"] = [(x.p_CO2_kPa, x.loading, *rule_ratio(x.p_CO2_kPa, x.T_K, 0.15, x.loading, cfg)) for x in q.itertuples()]
    R["fig2_hot_min"], R["fig2_hot_max"] = _range([x[3] for x in R["_fig2_hot"]])
    # dilute gas at the second temperature of the design, 3 and 4 kPa
    d = f[np.isclose(f["T"], cfg.T_design[1]) & f.p.isin((3.0, 4.0)) & (f.w > 0.2)]
    R["dilute_min"], R["dilute_max"] = _range(d.rP)

    def pick(lab, T, p):
        z = f[(f.lab == lab) & np.isclose(f["T"], T) & (f.p == p)]
        return z.iloc[0] if len(z) else None

    z = pick("Shen and Li", cfg.T_design[1], 3.0)
    R["quick_60_3"] = (z.b - cfg.lean) / (z.a - cfg.lean) if z is not None else np.nan
    for lab, tag in (("Shen and Li", "shen"), ("Dugas", "dugas")):
        z = pick(lab, cfg.T_design[1], 3.0)
        R[f"{tag}_60_3"] = z.rP if z is not None else np.nan
    for T, tag in zip(cfg.T_design[:2], (40, 60)):
        z = pick("Lee", T, 12.0)
        R[f"lee_ratio_{tag}"] = z.rP if z is not None else np.nan
    # the version with bicarbonate between 0.40 and 0.48: sign of its error
    P = D["points"]
    q = P[(P.theta > 0.40) & (P.theta <= cfg.border)]
    eb, ep = loading_error(q, "bicarbonate", cfg), loading_error(q, "printed", cfg)
    other, w30 = (q.lab != "Jou").to_numpy(), (q.w > 0.2).to_numpy()
    jou = (q.lab == "Jou").to_numpy()
    per = [float(eb[(q.lab == lab).to_numpy()].mean()) for lab in LABS if (q.lab == lab).any()]
    R["sets_high_n"], R["sets_high"] = len(per), sum(v > 0 for v in per)
    R["high_n"], R["high_count"] = int(other.sum()), int((eb[other] > 0).sum())
    R["jou_low_n"], R["jou_low_count"] = int(jou.sum()), int((eb[jou] < 0).sum())
    for tag, sel in (("30", other & w30), ("15", other & ~w30)):
        R[f"mean_bic_{tag}"], R[f"mean_printed_{tag}"] = float(eb[sel].mean()), float(ep[sel].mean())
    # the interpolation at the design pressure, at the second temperature
    T, p, a0 = cfg.T_design[1], cfg.p_gas, amine_fraction(0.30)
    t1 = Case(T, p, "printed", cfg).rich()
    dist, lin, first, nb = [], [], [], {}
    for lab in LABS[:4]:
        z = P[(P.lab == lab) & np.isclose(P["T"], T)].sort_values("p")
        if len(z) < 2 or not z.p.iloc[0] <= p <= z.p.iloc[-1]:
            continue
        hi = int(np.searchsorted(z.p.to_numpy(), p))
        lo = hi - 1
        (pl, tl), (ph, th) = (z.p.iloc[lo], z.theta.iloc[lo]), (z.p.iloc[hi], z.theta.iloc[hi])
        nb[lab] = (float(pl), float(ph))
        s = (np.log(p) - np.log(pl)) / (np.log(ph) - np.log(pl))
        for K in (0.0, float(reversion_constant(T, cfg))):
            g = lambda x: float(solve_loading(x, T, a0, K, cfg))
            dist.append((g(p) + (1 - s) * (tl - g(pl)) + s * (th - g(ph)) - cfg.lean) / (t1 - cfg.lean))
        lin.append((tl + (th - tl) * (p - pl) / (ph - pl) - cfg.lean) / (t1 - cfg.lean))
        first.append((th - cfg.lean) / (float(solve_loading(ph, T, a0, 0.0, cfg)) - cfg.lean))
    for name, v in (("interp_dist", dist), ("interp_lin", lin), ("first_above", first)):
        lo_, hi_ = _range(v)
        R[f"{name}_min"], R[f"{name}_max"] = 100 * (lo_ - 1), 100 * (hi_ - 1)
    R["_neighbours"] = nb
    return R


def study_sixth(cfg, D):
    """Both forms and the rule on the set of Aronu et al., constants as they are; the rule from 3 to 16 kPa at the measured points."""
    P, R = D["sixth"], {}
    e = {law: loading_error(P, law, cfg) for law in ("printed", "bicarbonate")}
    th = P.theta.to_numpy()
    R["_sixth"] = {}
    for tag, sel in (("low", (th >= 0.02) & (th < 0.40)), ("in", (th >= 0.40) & (th <= 0.48)), ("above", th > 0.48)):
        R["_sixth"][tag] = (int(sel.sum()), *(f(e[law][sel]) for law in e for f in (rms, np.mean)))
        if tag == "in":
            R["sixth_high_n"], R["sixth_high"] = int(sel.sum()), int((e["bicarbonate"][sel] > 0).sum())
            R["sixth_margin"] = float(np.abs(e["bicarbonate"][sel]).min())
    R["sixth_rms_printed"], R["sixth_rms_bicarbonate"] = R["_sixth"]["above"][1], R["_sixth"]["above"][3]
    z = P[(P.p >= 3) & (P.p.round(1) <= 16)]
    R["_sixth_rule"] = [(x.w, celsius(x.T), x.p, x.theta, *rule_ratio(x.p, x.T, x.w, x.theta, cfg)) for x in z.itertuples()]
    R["sixth_rule_min"], R["sixth_rule_max"] = _range([x[5] for x in R["_sixth_rule"] if x[1] < 80])
    return R


STUDIES = {k[6:]: f for k, f in list(globals().items()) if k.startswith("study_")}


def run(cfg, only, D):
    """Results of the named studies for one configuration."""
    R = {}
    for name in only:
        R.update(STUDIES[name](cfg, D))
    return R


def check_table(D, cfg=CONFIG):
    """The page's value for every row of ``data/check_values.csv``."""
    P = D["points"]
    kh = fit_reversion(P, cfg)
    cfg = replace(cfg, kh=kh)
    C = {"a0_30wt": amine_fraction(0.30), "a0_15wt": amine_fraction(0.15), "Kh_a": kh[0], "Kh_slope_K": -kh[1]}
    for th, T, w in ((0.4, 313.15, 30), (0.48, 313.15, 30), (0.48, 393.15, 30), (0.48, 373.15, 15), (0.2, 353.15, 30)):
        C[f"p11_{th}_{T}K_{w}wt"] = np.exp(ln_pressure(th, T, amine_fraction(w / 100)))
    for T, t in ((313.15, "40C"), (333.15, "60C")):
        C[f"Kh_{t}"], C[f"K6_{t}"] = reversion_constant(T, cfg), published_constant(T)
    C["Kh_ln_at_60C"] = np.log(C["Kh_60C"])
    C["K6_over_Kh_40C"] = C["K6_40C"] / C["Kh_40C"]
    P75 = P[P.theta > 0.40]
    tr = P75[P75.lab.isin(FIT_SETS)]
    C["n_train"], C["n_all"] = len(tr), len(P75)
    C["rms11_train"], C["rms2_train"] = (rms(loading_error(tr, a, cfg)) for a in ("printed", "bicarbonate"))
    C["rms11_all"], C["rmsK6_all"] = (rms(loading_error(P75, a, cfg)) for a in ("printed", "published"))
    short = {"Dugas": "Dugas", "Lee": "Lee", "Jou": "Jou", "Shen": "Shen and Li", "NTNU": "in-house"}
    for s, lab in short.items():
        q = P75[P75.lab == lab]
        C[f"n_{s}"] = len(q)
        C[f"mean11_{s}"] = loading_error(q, "printed").mean()
        for tag, law in (("11", "printed"), ("2", "bicarbonate"), ("K6", "published")):
            C[f"rms{tag}_{s}"] = rms(loading_error(q, law, cfg))
    kj = fit_reversion(P, cfg, sets=("Jou",))
    C["Kh_40C_Jou"] = np.exp(kj[0] - kj[1] / 313.15)
    for a, b in (("Shen", "NTNU"), ("NTNU", "Shen")):
        k = replace(cfg, kh=fit_reversion(P, cfg, sets=(short[a],)))
        C[f"rms2_{b}_from_{a}"] = rms(loading_error(P75[P75.lab == short[b]], "bicarbonate", k))
    for T, t in ((313.15, "40C"), (333.15, "60C")):
        one, two = Case(T, 12.0, "printed", cfg), Case(T, 12.0, "bicarbonate", cfg)
        t1, t2 = one.rich(), two.rich()
        C[f"th11_12kPa_{t}"], C[f"th2_12kPa_{t}"] = t1, t2
        C[f"thK6_12kPa_{t}"] = float(solve_loading(12.0, T, one.a0, published_constant(T)))
        C[f"solvent_ratio2_{t}"] = (t2 - 0.2) / (t1 - 0.2)
        for s, lab in short.items():
            m = interpolated_loading(P, lab, T, 12.0) if s != "Lee" else np.nan
            C[f"th_{s}_12kPa_{t}"], C[f"solvent_ratio_{s}_{t}"] = m, (m - 0.2) / (t1 - 0.2)
        r1 = one.least_rate()
        C[f"least_mol_MEA_per_mol_feed_CO2_{t}"] = r1
        C[f"least2_mol_MEA_per_mol_feed_CO2_{t}"] = two.least_rate()
        for tag, c in (("11", one), ("2", two)):
            for f in (1.02, 1.05, 1.2):
                C[f"N{tag}_{f}_{t}"] = transfer_units(c, 0.9, f * r1)
            C[f"N{tag}_sqrtfree_1.05_{t}"] = transfer_units(c, 0.9, 1.05 * r1, free_power=0.5)
            for r in (2.5, 3, 3.5):
                C[f"capture{tag}_{r}_{t}"] = capture_at(c, r)
    c = Case(313.15, 12.0, "bicarbonate", cfg)
    C["bicarbonate_share_12kPa_40C"] = float(species(c.rich(), c.a0, c.K)[0] / c.rich())
    a = pilot_ratios(D["pilot"], "printed", cfg)
    C["pilot_max_ratio11"], C["pilot_n_ratio11_below_half"] = a.max(), int((a < 0.5).sum())
    C["pilot_max_ratio2"] = pilot_ratios(D["pilot"], "bicarbonate", cfg).max()
    s = study_paper(cfg, D)
    C["n_curve_readings"], C["curve_max_abs_ln_X_a0theta"] = s["curve_n"], s["curve_max"]
    C["curve_max_abs_ln_X_with_CO2"] = study_paper(replace(cfg, bound_in_total=True), D)["curve_max"]
    v = study_rivals(cfg, D)
    q = P[P.lab.isin(FIT_SETS + ("Dugas",)) & (P.p >= 3) & (P.p <= 16) & (P["T"] < 334)]
    C["n_window"], C["n_refit"], C["rms_refit_window"] = v["window_n"], v["refit_n"], v["refit_wide"]
    C["rms11_window"], C["rms2_window"] = v["window_printed"], v["window_bicarbonate"]
    C["mean11_window"] = loading_error(q, "printed").mean()
    C["rmsK6_window"] = rms(loading_error(q, "published"))
    C["n_own_hot"], C["rms11_own_hot"], C["rms2_own_hot"] = s["hot_n"], s["hot_rms_printed"], s["hot_rms_bicarbonate"]
    C["fig3_n_above_100kPa"], C["fig3_calc_larger_above_100kPa"] = s["fig3_high_n"], s["fig3_high_above"]
    C["fig3_n_below_0.1kPa"], C["fig3_calc_smaller_below_0.1kPa"] = s["fig3_low_n"], s["fig3_low_below"]
    f = study_flue(cfg, D)
    C["n_height_cases"], C["height_ratio_max_1.05"] = f["height_n"], f["height_max"]
    for p, T, t in ((3, 333.15, "3kPa_60C"), (16, 313.15, "16kPa_40C")):
        t1, t2 = (Case(T, float(p), a, cfg).rich() for a in ("printed", "bicarbonate"))
        C[f"solvent_ratio2_{t}"] = (t2 - 0.2) / (t1 - 0.2)
    return C

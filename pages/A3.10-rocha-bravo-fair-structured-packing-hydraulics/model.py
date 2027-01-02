"""Rocha, Bravo and Fair (1993), part 1: holdup and pressure drop of corrugated structured packings.

Eqs. 20 to 30 of Ind. Eng. Chem. Res. 32 (1993) 641-651 in reduced form, the fold of eq. 30
(derived for the page), the direct substitution the paper recommends, a ``pymrm.newton`` solve
of the pair (holdup, pressure drop), and the studies of the page as functions of one
configuration, so that every break row is a call with one changed field.

Reduced variables: ``X`` is the pressure drop over its flooding value, ``h0`` the holdup of
eq. 24 at ``X = 0`` and ``c = K2 h0``. Eq. 30 is then

    phi(X) = X [1 - c (1 - X)^(-1/3)]^m = dry(U) / PF,    m = 5,  0 < X < 1 - c^3.

SI units throughout. No plotting and no data loading.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from pymrm import checks, continuation, newton
from scipy.optimize import minimize_scalar

G = 9.8  # m/s2, printed with eq. 13 (p. 643)


@dataclass(frozen=True)
class Fluid:
    """Densities (kg/m3), viscosities (Pa s) and surface tension (N/m) of a gas-liquid pair."""

    rg: float
    rl: float
    mg: float
    ml: float
    sig: float


# CHOSEN: the paper prints no air or water property. Standard values, keyed by temperature in C.
WATER = {
    15: Fluid(1.225, 999.1, 1.80e-5, 1.138e-3, 0.0735),
    20: Fluid(1.204, 998.2, 1.82e-5, 1.002e-3, 0.0728),
    25: Fluid(1.184, 997.0, 1.85e-5, 0.890e-3, 0.0720),
    30: Fluid(1.165, 995.6, 1.87e-5, 0.7975e-3, 0.0712),
}


@dataclass(frozen=True)
class Config:
    """Every constant of the model and every choice of the page.

    The first block is printed in the paper, the second is CHOSEN by the page, the third holds
    switches that only break rows change.
    """

    fric: float = 0.177          # eq. 22
    fric_lam: float = 88.774     # eq. 22
    k0: float = 0.614            # eq. 29
    k1: float = 71.35            # eq. 29, 1/m
    cf: float = 29.12            # eq. 25, dimensional (S in m)
    s_exp: float = 0.359         # eq. 25
    m: float = 5.0               # exponent of eq. 20
    PF: float = 1025.0           # flooding pressure drop, Pa/m (p. 643)
    cos_pref: float = 5.211      # eq. 28
    sigma_switch: float = 0.055  # eqs. 27 and 28, N/m
    fs_static: float = 0.014     # F_s' (p. 643)

    theta: float = 45.0          # corrugation angle from the horizontal (p. 651), degrees
    water: int = 20              # key of WATER
    load_scale: float = 1.0      # 0.0068/0.007 for the loads of Table II
    fig9_load: float = 0.014     # m/s, Gempak 4A series with the legend 0.035 m/s
    level_limit: float = 0.8     # fraction of the fold load up to which levels are compared
    within: float = 0.10         # "within" band for measured flood loads

    mu_gas_scale: float = 1.0
    m_numeric: float | None = None     # exponent in the numerical fold route only
    m_closed_slope: float | None = None  # exponent in the closed-form slope only
    pair_buoyancy: bool = True         # eq. 26's density factor in the newton pair only
    ratio_factor: bool = True          # the factor 1/(1 - c y) of the contraction ratio
    elasticity_viscous: bool = True    # the viscous term B in the closed-form elasticity only
    other_theta: float = 60.0          # the alternative angle that is scored
    geff_floor: float | None = None    # lower limit on 1 - X in the slope study
    fold_m: float | None = None        # exponent of the reference fold in the continuation study
    flag_pressure: float = 1000.0      # Pa/m, lower of the two flagged pressure drops
    root_scale: float = 1.0            # factor on the load at which the root counts are made


C0 = Config()
LOADS = (0.007, 0.021, 0.035)  # m/s, figure legends


def one_root(f, lo, hi, n_scan=8, xtol=1e-15):
    """The only sign change of ``f`` on ``[lo, hi]``; raises when there is none or more than one."""
    r = checks.find_roots(f, lo, hi, n_scan=n_scan, xtol=xtol)
    if len(r["roots"]) != 1:
        raise ValueError(f"expected one root on [{lo}, {hi}]: {r['message']}")
    return r["roots"][0]


def cos_gamma(sigma, cfg=C0):
    """Contact angle term, eqs. 27 and 28."""
    return 0.9 if sigma < cfg.sigma_switch else cfg.cos_pref * 10 ** (-16.835 * sigma)


class Bed:
    """One packing with one fluid pair at one liquid load.

    Parameters
    ----------
    geom : tuple of float
        Corrugation side ``S`` (m) and void fraction.
    fluid : Fluid
    UL : float
        Superficial liquid velocity, m/s.
    cfg : Config
    """

    def __init__(self, geom, fluid, UL, cfg=C0):
        S, eps = geom
        self.S, self.eps, self.f, self.UL, self.cfg = S, eps, fluid, UL, cfg
        self.sin = math.sin(math.radians(cfg.theta))
        self.Ft = self.area_factor(cfg.cf, cfg.s_exp)                                    # eq. 25
        self.h0 = self.holdup(0.0)
        self.K2 = cfg.k0 + cfg.k1 * S                                                    # eq. 29
        self.c = self.K2 * self.h0
        self.A = cfg.fric * fluid.rg / (S * eps**2 * self.sin**2)                        # eq. 23a
        self.B = cfg.fric_lam * cfg.mu_gas_scale * fluid.mg / (S**2 * eps * self.sin)    # eq. 23b
        self.m, self.PF = cfg.m, cfg.PF
        self.sg = math.sqrt(fluid.rg)
        self._X = None

    def area_factor(self, const, s_exp):
        """Correction factor of eqs. 15 and 25: ``const (We Fr)^0.15 S^s_exp / [...]``."""
        f, S, UL = self.f, self.S, self.UL
        we, fr, re = UL**2 * f.rl * S / f.sig, UL**2 / (S * G), UL * S * f.rl / f.ml
        return const * (we * fr) ** 0.15 * S**s_exp / (
            re**0.2 * self.eps**0.6 * (1 - 0.93 * cos_gamma(f.sig, self.cfg)) * self.sin**0.3)

    def g_eff(self, dP):
        """Effective gravity, eq. 26, m/s2."""
        return G * (self.f.rl - self.f.rg) / self.f.rl * (1 - dP / self.cfg.PF)

    def holdup(self, dP):
        """Total holdup, eq. 24."""
        f = self.f
        return (4 * self.Ft / self.S) ** (2 / 3) * (
            3 * f.ml * self.UL / (f.rl * self.sin * self.eps * self.g_eff(dP))) ** (1 / 3)

    def dry(self, F):
        """Dry pressure drop, eq. 23, Pa/m, at the gas load ``F`` = U_gS sqrt(rho_g)."""
        U = F / self.sg
        return self.A * U * U + self.B * U

    def load(self, dry):
        """Gas load at which eq. 23 gives ``dry``."""
        A, B = self.A, self.B
        return 2 * dry / (B + math.sqrt(B * B + 4 * A * dry)) * self.sg

    def required_dry(self, dP, m=None):
        """Dry pressure drop for which ``dP`` solves eq. 30 (eqs. 20 and 24, dimensional)."""
        return dP * (1 - self.K2 * self.holdup(dP)) ** (self.m if m is None else m)

    def phi(self, X):
        """Reduced eq. 30: ``X [1 - c (1 - X)^(-1/3)]^m``."""
        return X * (1 - self.c * (1 - X) ** (-1 / 3)) ** self.m

    # -- the fold -------------------------------------------------------------

    def fold_X(self):
        """Root of the closed-form fold condition ``c = (1-X)^(4/3) / (1 + (m-3) X/3)`` (stored)."""
        if self._X is not None:
            return self._X
        c, m = self.c, self.m
        if not 0 < c < 1:
            raise ValueError(f"c = {c} is outside (0, 1): eq. 30 has no solution at any gas load")
        self._X = one_root(lambda X: (1 - X) ** (4 / 3) - c * (1 + (m - 3) * X / 3), 0.0, 1.0)
        return self._X

    def fold(self):
        """Fold as ``(gas load, pressure drop in Pa/m)`` from the closed form."""
        X = self.fold_X()
        return self.load(self.PF * self.phi(X)), self.PF * X

    def fold_numerical(self):
        """Fold from the dimensional equations: the zero of d(required dry pressure drop)/d(dP).

        The derivative is a complex step, so it carries no truncation or cancellation error.
        """
        m = self.cfg.m_numeric
        top = self.PF * (1 - self.c**3)
        d = lambda P: self.required_dry(complex(P, 1e-30), m).imag / 1e-30
        P = one_root(d, 1e-3, top * (1 - 1e-9), n_scan=200, xtol=1e-12)
        return self.load(self.required_dry(P, m)), P

    # -- the roots ------------------------------------------------------------

    def roots(self, F, n_scan=2000):
        """All pressure drops (Pa/m) that solve eq. 30 at the gas load ``F``, by a full scan."""
        d = self.dry(F) / self.PF
        r = checks.find_roots(lambda X: self.phi(X) - d, 0.0, 1 - self.c**3, n_scan=n_scan, xtol=1e-12)
        return [self.PF * X for X in r["roots"]]

    def lower(self, F):
        """Lower root (Pa/m) between zero and the fold; nan beyond the fold."""
        X, d = self.fold_X(), self.dry(F) / self.PF
        if d > self.phi(X):
            return math.nan
        return self.PF * one_root(lambda x: self.phi(x) - d, 0.0, X)

    def contraction(self, X):
        """Contraction ratio of the direct substitution at a root ``X`` (derived for the page)."""
        cy = self.c * (1 - X) ** (-1 / 3)
        r = self.m * X * cy / (3 * (1 - X))
        return r / (1 - cy) if self.cfg.ratio_factor else r

    def substitution(self, F, x0=None, tol=1e-6, nmax=500):
        """Direct substitution (p. 647, 648) in ``X`` from the dry value, or from ``x0``.

        Returns a dict with ``ends`` ("root" or "leaves"), the iterates and ``margin``, the
        distance of the last two step sizes from the tolerance.
        """
        d, top = self.dry(F) / self.PF, 1 - self.c**3
        x, xs, steps = (d if x0 is None else x0), [], []
        xs.append(x)
        for _ in range(nmax):
            y = d / (1 - self.c * (1 - x) ** (-1 / 3)) ** self.m
            xs.append(y)
            if not 0 < y < top:
                return {"ends": "leaves", "n": len(xs) - 1, "xs": xs, "margin": abs(y / top - 1)}
            steps.append(abs(y - x) / y)
            if steps[-1] < tol:
                return {"ends": "root", "n": len(xs) - 1, "xs": xs,
                        "margin": min(abs(s / tol - 1) for s in steps[-2:])}
            x = y
        return {"ends": "limit", "n": nmax, "xs": xs, "margin": 0.0}

    # -- pymrm: the pair (holdup, pressure drop) ------------------------------

    def pair(self, x, F):
        """Residual and exact Jacobian of eqs. 24 and 20 in ``x = (h_t/h0, X)``."""
        h, X = x
        b = 1.0 if self.cfg.pair_buoyancy else ((self.f.rl - self.f.rg) / self.f.rl) ** (1 / 3)
        d, z, m = self.dry(F) / self.PF, 1 - self.c * h, self.m
        res = np.array([h - b * (1 - X) ** (-1 / 3), X - d * z ** (-m)])
        jac = np.array([[1.0, -b / 3 * (1 - X) ** (-4 / 3)], [-m * d * self.c * z ** (-m - 1), 1.0]])
        return res, jac

    def pair_options(self):
        """newton options: both unknowns stay where eqs. 20 and 24 have a value."""
        return dict(tol=1e-12, bounds=([0.0, 0.0], [(1 - 1e-9) / self.c, 1 - 1e-9]))

    def solve_pair(self, F):
        """Solve the pair with ``pymrm.newton`` from the dry state; returns the result object."""
        r = newton(self.pair, np.array([1.0, self.dry(F) / self.PF]), args=(F,), **self.pair_options())
        if not r.success:
            raise RuntimeError(f"newton: {r.message}")
        return r

    def march(self, step=0.2, stop=9.0):
        """``pymrm.continuation`` of the pair in the gas load, from ``step`` towards ``stop``."""
        F = np.arange(step, stop, step)
        x0 = np.array([1.0, self.dry(F[0]) / self.PF])
        return continuation(self.pair, x0, F, max_halvings=10, newton_kwargs=self.pair_options())


def reflux_bed(geom, fluid, F, cfg=C0):
    """Bed at total reflux: U_LS = U_gS rho_g / rho_L."""
    return Bed(geom, fluid, F * math.sqrt(fluid.rg) / fluid.rl, cfg)


def reflux_fold(geom, fluid, cfg=C0):
    """Fold at total reflux as ``(gas load, pressure drop)``."""
    def res(F):
        b = reflux_bed(geom, fluid, F, cfg)
        return b.dry(F) - b.PF * b.phi(b.fold_X())
    F = one_root(res, 0.5, 12.0, n_scan=24, xtol=1e-14)
    return F, reflux_bed(geom, fluid, F, cfg).fold()[1]


def holdup_eq16(geom, fluid, UL, cfg=C0):
    """Eq. 16 at zero gas load: total holdup, its static part and the static film thickness."""
    b, f = Bed(geom, fluid, UL, cfg), fluid
    w = (f.rl - f.rg) * G * b.sin
    d_stat = math.sqrt(2 * f.sig * (1 - cos_gamma(f.sig, cfg)) / w)                      # eq. 10
    static = 4 * cfg.fs_static * d_stat / b.S
    op = 4 * b.area_factor(7.2453 * 0.76 * 5.64, 0.397) / b.S * math.sqrt(3 * f.ml * UL / (w * b.eps))
    h = one_root(lambda h: h - static - op / math.sqrt(h), 1e-4, 1.0, n_scan=50)         # eqs. 11, 15
    return h, static, d_stat


# ---- studies: each returns {claim or table entry: value} for one configuration ----------------

def _water(cfg):
    return WATER[cfg.water]


def _aw(D, name, UL, cfg):
    return Bed(D["packings"][name], _water(cfg), UL * cfg.load_scale, cfg)


def _ln_level(D, cfg):
    """ln(read/model) for the regular calculated points of Figs. 7 and 8; nan beyond the fold."""
    beds, out = {}, []
    for r in D["fig78"]:
        if r["kind"] != "regular":
            continue
        k = (r["packing"], r["U_LS_legend_m_s"])
        b = beds.setdefault(k, _aw(D, *k, cfg))
        out.append(math.log(r["dPdZ_read_Pa_m"] / b.lower(r["F_s_grid"])))
    return np.array(out)


def rms(v):
    """Root mean square of the finite entries."""
    v = np.asarray(v)[np.isfinite(v)]
    return float(np.sqrt(np.mean(v * v)))


def study_test(D, cfg):
    """R1: the test condition, by scan and by newton, and the second named point."""
    b = _aw(D, "Flexipac 2", 0.007, replace(cfg, load_scale=1.0))
    lo, up = b.roots(3.0)
    q = D["distillation"][1.63]
    b2 = reflux_bed(D["packings"]["Gempak 2A"], q, 2.0, cfg)
    n1, n2 = b.solve_pair(3.0), b2.solve_pair(2.0)
    lo2 = b2.lower(2.0)
    return {"test_lower": lo, "test_upper": up, "test_lower_holdup": b.holdup(lo),
            "test_upper_holdup": b.holdup(up),
            "c8_gap_aw": abs(n1.x[1] * b.PF / lo - 1), "c8_gap_distillation": abs(n2.x[1] * b2.PF / lo2 - 1),
            "_c8_nit": (n1.nit, n2.nit), "_c8_h": (n1.x[0] * b.h0, n2.x[0] * b2.h0)}


def study_folds(D, cfg):
    """R2: closed-form folds of the 24 air/water and 12 distillation cases, and the bound."""
    aw = {(k, u): _aw(D, k, u, cfg).fold() for k in D["table2"] for u in LOADS}
    di = {(k, p): reflux_fold(D["packings"][k], q, cfg)
          for k in D["measured_at_reflux"] for p, q in D["distillation"].items()}
    cb = replace(cfg, theta=90.0)
    top = max(Bed(D["packings"][k], WATER[30], 0.0068 * cfg.load_scale, cb).fold()[1] for k in D["table2"])
    pa, pd = [v[1] for v in aw.values()], [v[1] for v in di.values()]
    di90 = max(reflux_fold(D["packings"][k], q, cb)[1] for k in D["measured_at_reflux"] for q in D["distillation"].values())
    return {"_aw": aw, "_di": di, "c4_aw_min": min(pa), "c4_aw_max": max(pa), "c4_di_min": min(pd),
            "c4_di_max": max(pd), "c4_di_max_90": di90, "c4_bound": top, "c4_worst": max(pa + pd + [top]),
            "c4_flip_input": 900.0 / max(pa) * cfg.PF}


def study_flip_load(D, cfg):
    """Largest liquid load at which a fold pressure drop of a Table II packing reaches 900 Pa/m."""
    u = [one_root(lambda u: Bed(D["packings"][k], _water(cfg), u, cfg).fold()[1] - 900.0, 1e-5, 0.02, 40)
         for k in D["table2"]]
    return {"c4_flip_load": max(u)}


def study_two_routes(D, cfg):
    """R2, C3: closed-form fold against the zero of the derivative of the dimensional equation."""
    g = []
    for k in D["distinct"]:
        for u in LOADS:
            b = _aw(D, k, u, cfg)
            (F, P), (Fn, Pn) = b.fold(), b.fold_numerical()
            g.append((abs(Pn / P - 1), abs(Fn / F - 1)))
    g = np.array(g)
    return {"c3_gap_dP": g[:, 0].max(), "c3_gap_Fs": g[:, 1].max()}


def study_level(D, cfg):
    """R3, C1: level of the regular calculated points of Figs. 7 and 8."""
    v = _ln_level(D, cfg)
    near, beds = [], {}
    for r in D["fig78"]:
        if r["kind"] == "regular":
            b = beds.setdefault((r["packing"], r["U_LS_legend_m_s"]), _aw(D, r["packing"], r["U_LS_legend_m_s"], cfg))
            if cfg.level_limit * b.fold()[0] <= r["F_s_grid"] < b.fold()[0]:
                near.append(math.log(r["dPdZ_read_Pa_m"] / b.lower(r["F_s_grid"])))
    return {"c1_rms": rms(v), "c1_mean": float(np.nanmean(v)), "c1_no_root": int(np.isnan(v).sum()),
            "_c1_n": len(v), "_c1_v": v, "_aw_near_n": len(near), "_aw_near_below": sum(q < 0 for q in near),
            "_aw_near_mean": float(np.mean(near)) if near else math.nan}


def _flag_ratios(D, cfg):
    """Dry pressure drop at the plotted gas load over the one eq. 30 allows, for the flagged markers.

    Returns the ratios at the nominal flagged pressure drop, at the lowest digitised read and at 3 %
    below the nominal one, the number of series that lie outside the physical range and the lowest read.
    """
    nom, low, m3, outside, n = [], [], [], 0, 0
    read = min(r["dPdZ_read_Pa_m"] for r in D["fig78"] if r["kind"] == "flagged")
    for r in D["cells"]:
        if r["figure"] == 9:
            continue
        n += 1
        b = _aw(D, r["packing"], r["U_LS_used_m_s"], cfg)
        X = cfg.flag_pressure / b.PF
        if X >= 1 - b.c**3:
            outside += 1
            continue
        dry = b.dry(r["F_s_first_flagged"])
        nom.append(dry / (b.PF * b.phi(X)))
        low.append(dry / (b.PF * b.phi(read * cfg.flag_pressure / 1000 / b.PF)))
        m3.append(dry / (b.PF * b.phi(0.97 * X)))
    return nom, low, m3, outside, n, read


def study_flagged(D, cfg):
    """R3: the points drawn at 1000 and 2000 Pa/m in Figs. 7 and 8 put into eq. 30.

    ``flag_excess_min`` is the smallest ratio of the dry pressure drop at the plotted gas load to
    the one for which eq. 30 gives the lower flagged pressure drop, over the series that reach it.
    ``flag_excess_lowest_read`` is the same at the lowest digitised read of those markers.
    ``flag_excess_least`` is the smallest ratio over water at 15, 20 and 25 C and over the nominal
    pressure drop, the lowest read and 3 % below the nominal one (the reading errors).
    """
    nom, low, m3, outside, n, read = _flag_ratios(D, cfg)
    least = []
    for T in (15, 20, 25):
        r = _flag_ratios(D, replace(cfg, water=T))
        for lab, v in zip(("the nominal pressure drop", "the lowest read", "3 % below the nominal"), r[:3]):
            if v:
                least.append((min(v), T, lab))
    best = min(least) if least else (math.inf, 0, "")
    return {"flag_excess_min": min(nom) if nom else math.inf, "flag_excess_lowest_read": min(low) if low else math.inf,
            "flag_excess_least": best[0], "_flag_least_where": best[1:], "_flag_n": n, "_flag_outside": outside,
            "_flag_read": read}


def study_cells(D, cfg):
    """R3, C5: roots of eq. 30 at the last regular and the first flagged gas load of 16 series."""
    hit, lo, hi, miss = 0, [], [], []
    for r in D["cells"]:
        legend = r["figure"] == 9 and r["packing"] == "Gempak 4A" and cfg.fig9_load
        b = _aw(D, r["packing"], legend or r["U_LS_used_m_s"], cfg)
        Fa, Fb, F = r["F_s_last_regular"], r["F_s_first_flagged"], b.fold()[0]
        hit += len(b.roots(Fa * cfg.root_scale)) == 2 and len(b.roots(Fb * cfg.root_scale)) == 0
        lo.append(Fa / F)
        hi.append(Fb / F)
        miss.append(max(Fa / F - 1, F / Fb - 1, 0.0))
    return {"c5_hits": hit, "c5_worst_miss": max(miss), "c5_scale_lo": max(lo), "c5_scale_hi": min(hi),
            "_c5_margin": min(min(abs(np.array(lo) - 1)), min(abs(np.array(hi) - 1)))}


def study_fig9(D, cfg):
    """R3, C6 and C7: level of the Fig. 9 holdups and the multiple of the flagged ones."""
    v, flag, own = [], [], []
    for r in D["fig9"]:
        u = r["U_LS_legend_m_s"]
        if r["packing"] == "Gempak 4A" and u == 0.035:
            u = cfg.fig9_load
        b = _aw(D, r["packing"], u, cfg)
        if r["kind"] == "regular":
            v.append(math.log(r["h_t_read"] / b.holdup(b.lower(r["F_s_read"]))))
        else:
            flag.append(r["h_t_read"] / b.h0)
            own.append((1 - b.fold_X()) ** (-1 / 3))
    mean = float(np.mean(flag))
    return {"c7_rms": rms(v), "c6_spread": (max(flag) - min(flag)) / mean, "c6_min": min(flag),
            "c6_max": max(flag), "c6_implied_dP": cfg.PF * (1 - mean**-3), "c6_fold_multiple_min": min(own),
            "c6_fold_multiple_max": max(own)}


def fit_angle(ln_ratio, lo=36.0, hi=80.0, step=2.0):
    """Least-squares corrugation angle of ``ln_ratio(theta)``, scanned first, then refined.

    Angles at which a point has no root are outside the scan, whose lower end is then the first
    angle with a root at every point. Raises unless the sum of squares
    has one minimum inside the scan.
    """
    def sse(t):
        v = ln_ratio(t)
        return float(np.sum(v * v)) if np.all(np.isfinite(v)) else math.nan
    t = np.arange(lo, hi + step / 2, step)
    s = np.array([sse(a) for a in t])
    ok = np.isfinite(s)
    t, s = t[ok], s[ok]
    if t[0] > lo:  # first angle at which every point has a root, by bisection
        a, b = t[0] - step, t[0]
        for _ in range(20):
            mid = 0.5 * (a + b)
            a, b = (a, mid) if math.isfinite(sse(mid)) else (mid, b)
        if b < t[0]:
            fine = np.linspace(b, t[0], 8, endpoint=False)
            t, s = np.append(fine, t), np.append([sse(a) for a in fine], s)
    turns = np.flatnonzero(np.diff(np.sign(np.diff(s))) != 0)
    if len(turns) != 1:
        raise ValueError(f"{len(turns)} turning points in the angle scan")
    i = turns[0] + 1
    r = minimize_scalar(sse, bounds=(t[i - 1], t[i + 1]), method="bounded", options={"xatol": 1e-8})
    if not r.success:
        raise RuntimeError(r.message)
    return float(r.x)


def study_angle(D, cfg):
    """R3, C2: one-parameter angle fits to the calculated points of Figs. 7, 8 and 10 to 13."""
    fits = {"Figs. 7 and 8": fit_angle(lambda t: _ln_level(D, replace(cfg, theta=t)))}
    for k in D["measured_at_reflux"]:
        pts = [r for r in D["srp2"] if r["packing"] == k and r["kind"] == "regular" and r["F_s_read"]
               < cfg.level_limit * D["fold0"][k, r["pressure_bar"]]]

        def ln(t, pts=pts, k=k):
            c = replace(cfg, theta=t)
            return np.array([math.log(r["dPdZ_read_Pa_m"] / reflux_bed(
                D["packings"][k], D["distillation"][r["pressure_bar"]], r["F_s_read"], c).lower(r["F_s_read"]))
                for r in pts])
        fits[k] = fit_angle(ln)
    return {"_fits": fits, "c2_min": min(fits.values()), "c2_max": max(fits.values()),
            "c2_figs78": fits["Figs. 7 and 8"], "c2_bx": fits["Sulzer BX"]}


def study_distillation(D, cfg):
    """R3: the paper's own calculated distillation points against eq. 30 at Table III conditions."""
    hit, beyond, v, over, near, vn = 0, 0, [], [], [], []
    for k in D["measured_at_reflux"]:
        for p, q in D["distillation"].items():
            F = reflux_fold(D["packings"][k], q, cfg)[0]
            rows = [r for r in D["srp2"] if r["packing"] == k and r["pressure_bar"] == p]
            reg = [r for r in rows if r["kind"] == "regular"]
            last = max(r["F_s_read"] for r in reg)
            first = min(r["F_s_read"] for r in rows if r["kind"] == "flagged")
            hit += last <= F < first
            near += [abs(F / last - 1), abs(F / first - 1)]
            for r in reg:
                x = r["F_s_read"]
                near.append(abs(x / F - 1))
                if x > F:
                    beyond += 1
                    over.append((x / F, k, p, x, F))
                if x < F:
                    lv = math.log(r["dPdZ_read_Pa_m"] / reflux_bed(D["packings"][k], q, x, cfg).lower(x))
                    (v if x < cfg.level_limit * F else vn).append(lv)
    worst = max(over) if over else (1.0, "", 0.0, 0.0, 0.0)
    return {"dist_cells": hit, "dist_beyond": beyond, "dist_beyond_1pct": sum(o[0] > 1.01 for o in over),
            "dist_worst": worst[0], "dist_rms": rms(v), "_dist_worst": worst, "_dist_n": len(v),
            "dist_near_below": sum(q < 0 for q in vn), "dist_near_mean": float(np.mean(vn)), "dist_rms_all": rms(v + vn),
            "_dist_near_n": len(vn), "_dist_all_n": len(v) + len(vn), "_dist_near_margin": min(abs(q) for q in vn),
            "_dist_margin": min(near), "_dist_margin_1pct": min([abs(o[0] - 1.01) for o in over] or [1.0])}


def study_visible(D, cfg):
    """Fully visible measured distillation points below the level limit (a selection, no verdict)."""
    q = []
    for r in D["visible"]:
        k, p, F = r["packing"], r["pressure_bar"], r["F_s_read"]
        if F < cfg.level_limit * D["fold0"][k, p]:
            q.append(reflux_bed(D["packings"][k], D["distillation"][p], F, cfg).lower(F) / r["dPdZ_read_Pa_m"])
    return {"_vis_n": len(q), "vis_min": min(q), "vis_max": max(q)}


def study_substitution(D, cfg):
    """R4, C10: direct substitution below and above the fold, and its contraction ratio."""
    b = _aw(D, "Flexipac 2", 0.007, cfg)
    F, _ = b.fold()
    out = {}
    for tag, fr in (("050", 0.5), ("090", 0.9), ("099", 0.99), ("0999", 0.999)):
        s = b.substitution(fr * F)
        out[f"c10_count_{tag}"], out[f"_c10_margin_{tag}"] = s["n"] if s["ends"] == "root" else -1, s["margin"]
    X = b.lower(0.9 * F) / b.PF
    e = X - np.array(b.substitution(0.9 * F, tol=0.0, nmax=9)["xs"])
    out["c10_ratio"], out["_c10_ratios"] = float(e[9] / e[8]), e[1:] / e[:-1]
    out["c10_gprime"] = b.contraction(X)
    out["c10_gap"] = abs(out["c10_gprime"] / out["c10_ratio"] - 1)
    ends, wrong = [], 0
    for k, u in (("Flexipac 2", 0.007), ("Flexipac 4", 0.035)):
        a = _aw(D, k, u, cfg)
        Fa, top = a.fold()[0], 1 - a.c**3
        for fr in (1.001, 1.01, 1.05):
            for x0 in (None, 0.0, 0.25 * top, 0.5 * top, 0.75 * top, 0.95 * top):
                s = a.substitution(fr * cfg.root_scale * Fa, x0)
                ends.append((k, u, fr, x0, s["ends"], s["n"]))
        lo, up = a.roots(0.9 * Fa)
        for x0 in (0.5 * (lo + up) / a.PF, (up - 0.02 * (up - lo)) / a.PF):
            s = a.substitution(0.9 * Fa, x0)
            wrong += not (s["ends"] == "root" and abs(s["xs"][-1] * a.PF / lo - 1) < 1e-5)
        wrong += a.substitution(0.9 * Fa, 0.5 * (up / a.PF + top))["ends"] != "leaves"
    out.update(_ends=ends, c10_leaves=sum(e_[4] == "leaves" for e_ in ends), _c10_basin_wrong=wrong)
    return out


def study_slope(D, cfg):
    """R4, C11: the slope d ln dP / d ln U along the lower branch, by differences and in closed form."""
    step, gap, d = [], [], 1e-6
    for k in D["table2"]:
        for u in LOADS:
            b = _aw(D, k, u, cfg)
            X = np.linspace(0.002, b.fold_X() * (1 - 1e-3), 400)
            fl = cfg.geff_floor or 0.0
            lnU = lambda x: np.log([b.load(b.PF * v * (1 - b.c * max(1 - v, fl) ** (-1 / 3)) ** b.m) for v in x])
            s = 2 * d / (lnU(X * math.exp(d)) - lnU(X * math.exp(-d)))
            step.append(np.diff(s).min())
            cy, m = b.c * (1 - X) ** (-1 / 3), cfg.m_closed_slope or b.m
            U = np.array([b.load(b.PF * b.phi(v)) / b.sg for v in X])
            closed = (2 * b.A * U + b.B) / (b.A * U + b.B) / (1 - m * X * cy / (3 * (1 - X) * (1 - cy)))
            gap.append(np.max(abs(s / closed - 1)))
    out = {"c11_min_step": min(step), "c11_slope_gap": max(gap)}
    out.update(_semilog_and_linear(D, cfg))
    return out


def _semilog_and_linear(D, cfg):
    """Where log(pressure drop) against a linear gas load has its inflection, and the curvature on linear axes.

    On the lower branch the semilog slope ``s / F`` falls and then rises: its minimum, found by a bounded search
    after a scan that must show one sign change of the differences, is the inflection. On linear axes
    ``d2P/dU2`` has the sign of ``-U'' U'`` along the curve ``U(X)``, so sign changes of ``U''`` count the
    inflections of each branch.
    """
    frac, ok, lower, upper, up_F2 = [], True, [], [], math.nan
    for k in D["table2"]:
        for u in LOADS:
            b = _aw(D, k, u, cfg)
            Ff, Xf, m = b.fold()[0], b.fold_X(), cfg.m_closed_slope or b.m

            def sF(x):
                cy = b.c * (1 - x) ** (-1 / 3)
                F = b.load(b.PF * b.phi(x))
                U = F / b.sg
                return (2 * b.A * U + b.B) / (b.A * U + b.B) / (1 - m * x * cy / (3 * (1 - x) * (1 - cy))) / F, F

            X = np.linspace(0.002, Xf * (1 - 1e-3), 400)
            g = np.array([sF(x)[0] for x in X])
            d = np.diff(g)
            if np.sum(np.diff(np.sign(d)) != 0) != 1 or d[0] >= 0 or d[-1] <= 0:
                ok = False
                continue
            i = int(np.argmin(g))
            r = minimize_scalar(lambda x: sF(x)[0], bounds=(X[i - 1], X[i + 1]), method="bounded", options={"xatol": 1e-13})
            frac.append(sF(r.x)[1] / Ff)
            Xs = [np.linspace(0.002, Xf * (1 - 1e-2), 1500), np.linspace(Xf * (1 + 1e-2), (1 - b.c**3) * (1 - 1e-4), 1500)]
            for br, store in zip(Xs, (lower, upper)):
                U = np.array([b.load(b.PF * b.phi(x)) for x in br])
                u2 = np.gradient(np.gradient(U, br), br)
                store.append(int(np.sum(np.diff(np.sign(u2)) != 0)))
                if store is upper and k == "Flexipac 2" and u == 0.007 and store[-1] == 1:
                    j = int(np.nonzero(np.diff(np.sign(u2)))[0][0])
                    f2 = lambda x: b.load(b.PF * b.phi(x + 1e-4)) - 2 * b.load(b.PF * b.phi(x)) + b.load(b.PF * b.phi(x - 1e-4))
                    try:
                        up_F2 = b.load(b.PF * b.phi(one_root(f2, br[j], br[j + 1], n_scan=4)))
                    except ValueError:
                        up_F2 = math.nan
    nan = math.nan
    return {"c11_semilog_min": min(frac) if ok else nan, "c11_semilog_max": max(frac) if ok else nan, "_semilog_ok": ok,
            "_lin_lower": lower, "_lin_upper": upper, "_lin_upper_F2": up_F2}


def study_march(D, cfg):
    """R4, C9: where pymrm.continuation in the gas load stops."""
    out, res = {}, []
    for tag, k, u in (("f2", "Flexipac 2", 0.007), ("f4", "Flexipac 4", 0.021)):
        b = _aw(D, k, u, cfg)
        F = _aw(D, k, u, replace(cfg, m=cfg.fold_m or cfg.m)).fold()[0]
        r = b.march()
        out[f"c9_short_{tag}"] = 1 - r.last_param / F
        res.append((k, u, r.last_param, F, bool(r.success), r.message, np.array(r.params), np.array(r.xs)))
    out.update(_march=res, c9_success=sum(x[4] for x in res))
    return out


def study_sensitivity(D, cfg):
    """R5, C12: elasticity of the fold load to the flooding input, and its shift at 900 and 1200 Pa/m."""
    el, gap, lo, hi, h = [], [], [], [], 1e-4
    for k in D["table2"]:
        for u in LOADS:
            f = lambda PF: _aw(D, k, u, replace(cfg, PF=PF)).fold()[0]
            b = _aw(D, k, u, cfg)
            F = b.fold()[0]
            U = F / b.sg
            B = b.B if cfg.elasticity_viscous else 0.0
            e = (b.A * U + B) / (2 * b.A * U + B)
            num = (math.log(f(cfg.PF * math.exp(h))) - math.log(f(cfg.PF * math.exp(-h)))) / (2 * h)
            el.append(e)
            gap.append(abs(num / e - 1))
            lo.append(f(900.0) / F - 1)
            hi.append(f(1200.0) / F - 1)
    er = []
    try:   # a defect that moves the fold out of the scanned load range leaves no elasticity: nan
        for k in D["measured_at_reflux"]:
            for q in D["distillation"].values():
                f = lambda PF: reflux_fold(D["packings"][k], q, replace(cfg, PF=PF))[0]
                er.append((math.log(f(cfg.PF * math.exp(h))) - math.log(f(cfg.PF * math.exp(-h)))) / (2 * h))
    except ValueError:
        er = [math.nan]
    return {"c12_reflux_min": min(er), "c12_reflux_max": max(er), "_c12_reflux_n": len(er),
            "c12_min": min(el), "c12_max": max(el), "c12_gap": max(gap), "c12_900_min": min(lo),
            "c12_900_max": max(lo), "c12_1200_min": min(hi), "c12_1200_max": max(hi)}


def study_floods(D, cfg):
    """R5, C13: fold load over measured gas load at 1025 Pa/m (log-log between two markers)."""
    q, both, both_up, bm, out, rows = [], 0, 0, [], 0, []
    for r in D["brackets"]:
        k, a, pa, b, pb = (r[n] for n in ("packing", "F_s_below", "dPdZ_below_Pa_m", "F_s_above", "dPdZ_above_Pa_m"))
        Fm = a * (b / a) ** (math.log(1025 / pa) / math.log(pb / pa))
        if r["pressure_bar"] == "atmospheric":
            F = _aw(D, k, float(r["U_LS_m_s"]), cfg).fold()[0]
        else:
            F = reflux_fold(D["packings"][k], D["distillation"][float(r["pressure_bar"])], cfg)[0]
        q.append(F / Fm)
        lo, hi = F / b, F / a
        both += lo >= 1 - cfg.within and hi <= 1 + cfg.within
        both_up += 1.01 * lo >= 1 - cfg.within and 1.01 * hi <= 1 + cfg.within
        bm.append(min(abs(lo - (1 - cfg.within)), abs(hi - (1 + cfg.within))))
        out += lo > 1 + cfg.within or hi < 1 - cfg.within
        rows.append((k, r["U_LS_m_s"], r["pressure_bar"], a, b, Fm, F))
    q, air = np.array(q), np.array([row[2] == "atmospheric" for row in rows])
    used = sum(r["dPdZ_below_Pa_m"] < cfg.PF <= r["dPdZ_above_Pa_m"] for r in D["brackets"])
    short, g4a, g4a_max, g4a_bound, bx = [], math.nan, math.nan, math.nan, math.nan
    for r in D["highest"]:
        if r["dPdZ_highest_Pa_m"] >= cfg.PF:
            continue
        if r["pressure_bar"] == "atmospheric":
            F = _aw(D, r["packing"], float(r["U_LS_m_s"]), cfg).fold()[0]
        else:
            F = reflux_fold(D["packings"][r["packing"]], D["distillation"][float(r["pressure_bar"])], cfg)[0]
        short.append((r["figure"], r["packing"], r["U_LS_m_s"], r["pressure_bar"], r["F_s_highest"], r["dPdZ_highest_Pa_m"], F,
                      r["F_s_highest"] / F, r["note"]))
        if r["packing"] == "Sulzer BX" and str(r["pressure_bar"]) == "0.33":
            bx = r["F_s_highest"] / F
        if r["packing"] == "Gempak 4A" and str(r["U_LS_m_s"]) == "0.021":
            g4a = r["F_s_highest"] / F
            # a pressure drop that rises at least with the square of the load: the load at PF is at most this
            g4a_max = r["F_s_highest"] * (cfg.PF / r["dPdZ_highest_Pa_m"]) ** 0.5
            g4a_bound = F / g4a_max
    return {"series_used": int(used), "g4a_021_ratio": g4a, "g4a_021_load_max": g4a_max, "g4a_021_bound": g4a_bound, "bx_033_ratio": bx, "bx_033_bound": 1 / bx, "_series_all": len(D["highest"]), "_not_reached": short,
            "c13_within": int(np.sum(abs(q - 1) <= cfg.within)), "c13_within_air": int(np.sum(abs(q[air] - 1) <= cfg.within)),
            "c13_within_dist": int(np.sum(abs(q[~air] - 1) <= cfg.within)), "c13_both": both, "c13_neither": out,
            "c13_min": q.min(), "c13_max": q.max(), "c13_mean": q.mean(), "_flood": rows,
            "_c13_margin": float(np.min(abs(abs(q - 1) - cfg.within))), "_c13_both_margin": min(bm), "_c13_both_up": both_up}


def study_static(D, cfg):
    """R6, C14: static share of eq. 16 at zero gas load and the three liquid loads, and eq. 24 over eq. 16 at the three loads."""
    out = {}
    for u, tag in zip(LOADS, ("", "_021", "_035")):
        hs = [holdup_eq16(D["packings"][k], _water(cfg), u, cfg) for k in D["table2"]]
        sh = [h[1] / h[0] for h in hs]
        out.update({f"c14{tag}_min": min(sh), f"c14{tag}_max": max(sh)})
    ra = [_aw(D, k, 0.007, cfg).h0 / holdup_eq16(D["packings"][k], _water(cfg), 0.007, cfg)[0] for k in D["table2"]]
    rh = [_aw(D, k, u, cfg).h0 / holdup_eq16(D["packings"][k], _water(cfg), u, cfg)[0] for k in D["table2"] for u in LOADS[1:]]
    out.update(c14_ratio_min=min(ra), c14_ratio_max=max(ra), c14_ratio_hi_min=min(rh), c14_ratio_hi_max=max(rh))
    return out


def study_contact(D, cfg):
    """R6, C15: where the branches of eqs. 27 and 28 meet and the holdup jump at 0.055 N/m."""
    s = one_root(lambda s: cfg.cos_pref * 10 ** (-16.835 * s) - 0.9, 0.01, 0.1)
    cg = lambda sig: min(1.0, cfg.cos_pref * 10 ** (-16.835 * sig))  # a cosine
    jump = lambda sig: ((1 - 0.93 * cg(sig)) / (1 - 0.93 * 0.9)) ** (2 / 3)
    return {"c15_meet": s, "c15_cos": cg(cfg.sigma_switch), "c15_jump": jump(cfg.sigma_switch), "c15_jump_045": jump(0.045)}


def study_alternatives(D, cfg):
    """The counts and ranges of R2, R3 and R5 with the unprinted inputs, and the flooding input, changed."""
    out = {}
    for tag, ch in (("15C", {"water": 15}), ("25C", {"water": 25}), ("60deg", {"theta": cfg.other_theta}),
                    ("table2_loads", {"load_scale": 0.0068 / 0.007 * cfg.load_scale})):
        r = run(replace(cfg, **ch), ("cells", "flagged", "folds", "floods", "level"), D)
        for k in ("c5_hits", "c5_worst_miss", "flag_excess_min", "c4_aw_min", "c4_aw_max", "c13_within", "c13_both",
                  "c13_neither", "c1_rms", "c1_no_root"):
            out[f"alt_{tag}_{k}"] = r[k]
        out[f"_alt_{tag}_margins"] = (r["_c5_margin"], r["_c13_margin"])
    for PF in (900, 1100, 1200):
        r = run(replace(cfg, PF=PF / 1025 * cfg.PF), ("cells", "distillation", "folds"), D)
        for k in ("c5_hits", "dist_cells", "dist_beyond", "dist_rms", "c4_aw_min", "c4_aw_max"):
            out[f"alt_{PF}_{k}"] = r[k]
        out[f"_alt_{PF}_margins"] = (r["_c5_margin"], r["_dist_margin"])
    return out


def study_readings(D, cfg):
    """R3: single readings of the unprinted or CHOSEN inputs that could place the distillation folds.

    One flooding input for all packings, or one angle for all packings, each scanned on a grid; the best of
    each (most folds between the last regular and the first flagged point, then fewest points beyond) with
    the air/water level it gives, and the angle of 50 degrees.
    """
    def row(label, c):
        d = study_distillation(D, c)
        v = _ln_level(D, c)
        return (label, d["dist_cells"], d["dist_beyond"], d["dist_rms"], rms(v), float(np.nanmean(v)))

    base = row("page reading", cfg)
    pf = [row(f"{x:.0f} Pa/m", replace(cfg, PF=float(x))) for x in np.arange(800.0, 1801.0, 10.0)]
    th = [row(f"{x:.1f} deg", replace(cfg, theta=float(x))) for x in np.arange(40.0, 56.01, 0.5)]
    pick = lambda rows: min(rows, key=lambda r: (-r[1], r[2]))
    return {"_readings": [base, pick(pf), pick(th), row("50.0 deg", replace(cfg, theta=50.0))]}


def study_alt_angle(D, cfg):
    """The angle recovered from Figs. 7 and 8 with water at 15 and 25 C."""
    return {f"alt_{T}C_angle": fit_angle(lambda t: _ln_level(D, replace(cfg, theta=t, water=T))) for T in (15, 25)}


STUDIES = {
    "test": study_test, "folds": study_folds, "flip_load": study_flip_load, "two_routes": study_two_routes,
    "level": study_level, "flagged": study_flagged, "cells": study_cells, "fig9": study_fig9,
    "angle": study_angle, "distillation": study_distillation, "visible": study_visible,
    "substitution": study_substitution, "slope": study_slope, "march": study_march,
    "sensitivity": study_sensitivity, "floods": study_floods, "static": study_static, "contact": study_contact,
    "alternatives": study_alternatives, "alt_angle": study_alt_angle, "readings": study_readings,
}


def run(cfg, names, D):
    """Run the named studies for one configuration and merge their results."""
    out = {}
    for n in names:
        out.update(STUDIES[n](D, cfg))
    return out


def assemble(tables):
    """Study input from the page's tables (``{name: DataFrame}``)."""
    rec = {k: v.to_dict("records") for k, v in tables.items()}
    geom = {r["packing"]: (float(r["S_m"]), float(r["void_fraction"])) for r in rec["table4"] + rec["table2"]}
    fluids = {float(r["pressure_bar"]): Fluid(float(r["rho_g_kg_m3"]), float(r["rho_L_kg_m3"]), r["mu_g_mPa_s"] * 1e-3,
                                              r["mu_L_mPa_s"] * 1e-3, r["sigma_N_m"]) for r in rec["table3"]}
    D = {k: rec[k] for k in ("fig78", "fig9", "cells", "srp2", "visible", "brackets", "highest")}
    D.update(packings=geom, distillation=fluids, table2=[r["packing"] for r in rec["table2"]],
             distinct=["Flexipac 1", "Flexipac 2", "Flexipac 3", "Flexipac 4", "Gempak 3A"],
             measured_at_reflux=["Gempak 2A", "Intalox 2T", "Jaeger Maxpak", "Sulzer BX"])
    D["fold0"] = {(k, p): reflux_fold(geom[k], q)[0] for k in D["measured_at_reflux"] for p, q in fluids.items()}
    return D


def check_rows(D, B):
    """The page's value for every row of ``data/check_values.csv`` (``B``: baseline results)."""
    pk, aw, di = D["packings"], WATER[20], D["distillation"]
    b = Bed(pk["Flexipac 2"], aw, 0.007)
    lo, up = b.roots(3.0)
    xs = b.substitution(3.0)["xs"]
    v = {"test_U_gS_m_s": 3.0 / b.sg, "test_cos_gamma": cos_gamma(aw.sig), "test_F_t": b.Ft, "test_K2": b.K2,
         "test_A_kg_m4": b.A, "test_B_kg_m3_s": b.B, "test_dP_dry_Pa_m": b.dry(3.0), "test_h_t0": b.h0,
         "test_c_K2_h0": b.c, "test_dP_lower_Pa_m": lo, "test_h_t_lower": b.holdup(lo),
         "test_g_eff_lower_m_s2": b.g_eff(lo), "test_dP_upper_Pa_m": up, "test_h_t_upper": b.holdup(up),
         "test_K1": G * (aw.rl - aw.rg) / C0.PF, "test_contraction_rate": b.contraction(lo / b.PF)}
    for i in (1, 2, 3):
        v[f"test_substitution_iterate_{i}_Pa_m"] = xs[i] * b.PF
    short = {"F1": "Flexipac 1", "F2": "Flexipac 2", "F3": "Flexipac 3", "F4": "Flexipac 4", "G3": "Gempak 3A"}
    for s, k in short.items():
        for u in LOADS:
            a = Bed(pk[k], aw, u)
            F, P = a.fold()
            v[f"fold_Fs_{s}_{u:g}"], v[f"fold_dP_{s}_{u:g}_Pa_m"] = F, P
            v[f"fold_holdup_{s}_{u:g}"] = a.holdup(P)
    v["fold_Fs_G4_0.014"] = Bed(pk["Gempak 4A"], aw, 0.014).fold()[0]
    for s, k in (("G2", "Gempak 2A"), ("I2T", "Intalox 2T"), ("MX", "Jaeger Maxpak"), ("BX", "Sulzer BX")):
        for p in di:
            v[f"fold_Fs_{s}_{p:g}bar"], v[f"fold_dP_{s}_{p:g}bar_Pa_m"] = reflux_fold(pk[k], di[p])
    r = reflux_bed(pk["Gempak 2A"], di[1.63], 2.0)
    P = r.lower(2.0)
    v.update({"G2_1.63bar_Fs2_U_LS_m_s": r.UL, "G2_1.63bar_Fs2_dP_lower_Pa_m": P, "G2_1.63bar_Fs2_h_t": r.holdup(P)})
    F = b.fold()[0]
    f = lambda PF: Bed(pk["Flexipac 2"], aw, 0.007, replace(C0, PF=PF)).fold()[0]
    U = F / b.sg
    v.update({"F2_0.007_Fs_fold_ratio_PF900": f(900.0) / F, "F2_0.007_Fs_fold_ratio_PF1200": f(1200.0) / F,
              "F2_0.007_elasticity_Fs_fold_to_PF": (b.A * U + b.B) / (2 * b.A * U + b.B),
              "fold_dP_max_theta90_30C_Pa_m": B["c4_bound"]})
    for s in ("F1", "F2", "F3", "F4"):
        h, st, d = holdup_eq16(pk[short[s]], aw, 0.007)
        v[f"eq16_h_{s}_0.007"], v[f"eq16_static_share_{s}_0.007"] = h, st / h
        v[f"eq24_over_eq16_{s}_0.007"] = Bed(pk[short[s]], aw, 0.007).h0 / h
        v["delta_stat_m"] = d
    v.update({"sigma_where_eqs_27_28_meet_N_m": B["c15_meet"], "cos_gamma_eq28_at_0.055": B["c15_cos"],
              "holdup_jump_at_0.055": B["c15_jump"], "DIG_figs7_8_n": B["_c1_n"], "DIG_figs7_8_mean_ln": B["c1_mean"],
              "DIG_figs7_8_rms_ln": B["c1_rms"], "DIG_flood_cells_hit": B["c5_hits"], "DIG_fig9_rms_ln": B["c7_rms"],
              "DIG_fig9_flag_multiple_min": B["c6_min"], "DIG_fig9_flag_multiple_max": B["c6_max"],
              "DIG_flood_ratio_min": B["c13_min"], "DIG_flood_ratio_max": B["c13_max"],
              "DIG_flood_ratio_mean": B["c13_mean"], "DIG_flood_n": len(B["_flood"]),
              "DIG_flood_within_10pct": B["c13_within"], "DIG_flood_within_10pct_at_both_markers": B["c13_both"],
              "DIG_flood_outside_10pct_at_both_markers": B["c13_neither"]})
    return v

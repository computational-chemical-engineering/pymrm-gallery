"""Actinometry in a round channel: light models, fits of the photon flux, and the resolved cross-section.

Page J6.9 (Roibu et al., Sci. Rep. 8, 5421, 2018). Units: cm, s, mol/L (M), Einstein/s; fluxes named ``I`` are in
1e-8 Einstein/s. Absorption coefficients are decadic, ``LN`` converts them.

The light models, fits and statistics are NumPy and SciPy. pymrm supplies the operators and the Newton solver
of :class:`Channel` and the checks. Every study takes a :class:`Config`, so that a break-table row is a study rerun
with one field changed.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product

import numpy as np
import scipy.sparse as sp
from numpy.polynomial import Chebyshev
from numpy.polynomial.legendre import leggauss
from scipy import integrate, optimize, special, stats
from scipy.interpolate import CubicSpline

from pymrm import construct_div, construct_grad, newton
from pymrm.checks import check_jacobian, find_roots, observed_orders

LN = np.log(10.0)
X16, W16 = leggauss(16)
X60, W60 = leggauss(60)
X200, W200 = leggauss(200)
DOF_S = 9  # degrees of freedom of the pooled scatter: three rows of four replicates


@dataclass(frozen=True)
class Config:
    """One set of inputs and readings; the defaults are the page's baseline."""

    d: float = 0.1  # cm, channel diameter (p. 9)
    length: float = 69.95  # cm, channel length (p. 9)
    eps: float = 8765.0  # 1/(M cm), eps_avg, CHOSEN: middle of the window of the printed products
    phi: float = 0.0209  # mol/Einstein, phi_avg from the DIGITISED spectrum and Eq. 7
    table_path: float = 0.0785  # cm, the path at which Table 2 was evaluated
    table3_path: float = 0.0882  # cm, analytical column of Table 3
    table3_path_num: float = 0.0889  # cm, numerical column of Table 3
    flow_rates: tuple = (10, 8, 5, 4, 3, 1.5, 1)  # ml/min, read from the markers of Fig. 2d
    flow_rates_long: tuple = (1, 0.5, 0.3, 0.16, 0.1)  # ml/min, read from the markers of Fig. 4c
    chord_law: str = "chords"  # "chords", "angle" (chords uniform in angle), "half" (half the light on one path)
    normal_law: str = "chords"  # law of the normal beam with no fitted path; "single" is one path
    held_path: float = 0.0  # cm; above 0 no light model gets a free path
    scatter: float = 1.0  # factor on the pooled standard deviation
    slope: str = "origin"  # slope of the integrated rate against time: "origin" or "intercept"
    return_share: float = 0.04  # share of the transmitted light sent back in the test of C6
    gap_level: float = 0.02  # level of the one-run gap in the design rule
    added_mM: float = 3.22  # added seventh concentration
    added_reps: float = 4.0  # replicates of the added concentration
    weights: str = "energy"  # weights of the spectrum: "energy" (Eq. 9) or "photon"
    eps_spread: float = 0.0  # half width of the eps_avg scan as a fraction; 0 takes the window of the printed products
    s2_slope: float = 2049.3  # 1/M, line printed in SI Fig. S2
    s3_skip: int = 0  # points of SI Fig. S3 left out from the start
    gap_range: tuple = (3.04e-4, 11.74e-4)  # M, range of the largest gap between the two fitted models
    trend_path: float | None = None  # cm, path of the trend test; None takes the path the table was evaluated at
    first_marker: int = 0  # 1: SI Figs. S7c and S8 read from the second flow rate on
    scaled: str = "eps"  # what is 10 % off in the scaling identity: "eps" or "c"
    outlet_mean: str = "flow"  # outlet mean of the grid study: weighted with the "flow" or the "area"
    eps_factor_fit: float = 1.0  # factor on eps_avg inside the fit only (scaling identity)
    c_8mA: float = 3.0e-4  # M, concentration of the 8.1 mA run
    n_hexane: float = 1.375  # index of hexane, CHOSEN: a handbook value, not from the paper
    noise: float = 1e-3  # error of a sample as a fraction of c(0), in the cost of the design rule
    # resolved channel, TEST CONDITION of the check table
    path0: float = 0.0847  # cm, mean path
    flux0: float = 8.23  # 1e-8 Einstein/s
    D: float = 1e-5  # cm2/s, printed as an assumption on SI p. 12
    D_all: tuple = (5e-6, 1e-5, 1.5e-5, 5e-5)
    D_low: float = 1e-6
    flow: str = "laminar"
    flow_alt: str = "plug"
    refit_path: bool = True  # False: the path is held at path0 when the channel runs are evaluated
    own_cell: float = 0.5  # share of the own cell that shades its centre: "0.5" is the exact ray to the centre
    transposed: bool = False  # Jacobian of the light term with the ray matrix transposed
    flow_absorbances: tuple = (1.03, 2.8, 10.0)  # absorbances over the diameter of the runs of study_designflow
    flux_8mA: float = 22.7  # 1e-8 Einstein/s, TEST CONDITION of the 8.1 mA run
    D_8mA: float = 1e-5
    straight: str = "S"  # ordinate whose straightness is tested: "S" or "X" (conversion)
    grids: tuple = (12, 24)
    ladder: tuple = (8, 16, 32)

    @property
    def volume(self):
        """Irradiated volume in L."""
        return np.pi / 4 * self.d**2 * self.length * 1e-3

    @property
    def mu0(self):
        """Mean chord pi d / 4 of a circle, Eq. 8, in cm."""
        return np.pi / 4 * self.d

    @property
    def kap(self):
        """Napierian absorption coefficient, 1/(M cm)."""
        return LN * self.eps

    @property
    def times(self):
        """Residence times of the on-line runs, s."""
        return self.volume * 6e4 / np.array(self.flow_rates, dtype=float)

    @property
    def times_long(self):
        """Residence times of the off-line run, s."""
        return self.volume * 6e4 / np.array(self.flow_rates_long, dtype=float)


# --------------------------------------------------------------------------- light models


def f_single(a):
    """Absorbed fraction on one path; ``a`` is the Napierian absorbance of that path."""
    return -np.expm1(-np.asarray(a, dtype=float))


def f_chords_quad(a):
    """Absorbed fraction over the chords of a circle by quadrature; ``a`` is on the diameter."""
    q = (X200 + 1) * np.pi / 4
    return f_single(np.multiply.outer(a, np.cos(q))) @ (W200 * np.pi / 4 * np.cos(q))


def f_chords(a):
    """Absorbed fraction over the chords of a circle.

    A parallel beam, uniform over the width, gives ``(pi/2) [I1(a) - L1(a)]`` with the modified Bessel and Struve
    functions. The two terms cancel for large ``a``, so quadrature takes over above 18.
    """
    a = np.asarray(a, dtype=float)
    low = np.minimum(a, 18.0)
    out = np.pi / 2 * (special.iv(1, low) - special.modstruve(1, low))
    return np.where(a <= 18.0, out, f_chords_quad(a)) if np.any(a > 18.0) else out


_NODES = np.linspace(0.0, 18.0, 3601)
_SPLINE = CubicSpline(_NODES, f_chords(_NODES))  # used in the fits; the notebook prints its error


def f_chords_fast(a):
    """:func:`f_chords` with the closed form replaced by a cubic spline through 3601 of its values."""
    a = np.asarray(a, dtype=float)
    out = _SPLINE(np.minimum(a, 18.0))
    return np.where(a <= 18.0, out, f_chords_quad(a)) if np.any(a > 18.0) else out


def f_chords_series(a):
    """:func:`f_chords_fast` with the asymptotic series above 18, for rays nearly along the axis."""
    a = np.asarray(a, dtype=float)
    low, i2 = np.minimum(a, 18.0), 1 / np.maximum(a, 18.0) ** 2
    return np.where(a <= 18.0, _SPLINE(low), 1 - i2 * (1 + i2 * (3 + i2 * (45 + 1575 * i2))))


def f_angle(a):
    """Absorbed fraction with the chords weighted uniformly in angle (a wrong weighting, for the break table)."""
    q = (X60 + 1) * np.pi / 4
    return f_single(np.multiply.outer(a, np.cos(q))) @ (W60 / 2)


def law(cfg, name, path):
    """Absorbed fraction as a function of concentration for the light model ``name`` with mean path ``path``.

    ``"single"``: one path. ``"chords"``, ``"angle"``, ``"half"``: see :class:`Config`.
    """
    k = cfg.kap * cfg.eps_factor_fit * path
    if name == "single":
        return lambda c: f_single(k * c)
    if name == "chords":
        return lambda c: f_chords_fast(k * c * 4 / np.pi)
    if name == "angle":
        return lambda c: f_angle(k * c * np.pi / 2)
    if name == "half":
        return lambda c: 0.5 * (f_single(k * c) + f_chords_fast(k * c * 4 / np.pi))
    raise ValueError(name)


def law_gamma(cfg, path, cv2):
    """Gamma distributed paths with mean ``path`` and variance over squared mean ``cv2``."""
    return lambda c: 1 - (1 + cfg.kap * c * path * cv2) ** (-1 / cv2)


def law_return(cfg, path, share):
    """Chords with ``share`` of the transmitted light sent back once through the same chord."""
    q = (X60 + 1) * np.pi / 4
    w = W60 * np.pi / 4 * np.cos(q)

    def f(c):
        e = np.exp(-np.multiply.outer(cfg.kap * c * path * 4 / np.pi, np.cos(q)))
        return ((1 - e) * (1 + share * e)) @ w

    return f


@lru_cache(maxsize=64)
def _directions(m):
    """Directions of light with radiance ~ cos^m(theta): cosine to the cross-section and weight (projected area)."""
    mu = ((X60 + 1) / 2) ** (1 / (m + 1))
    psi = (X60 + 1) * np.pi / 4
    mm, pp = np.meshgrid(mu, psi, indexing="ij")
    cb = np.sqrt(1 - (1 - mm**2) * np.cos(pp) ** 2)
    w = np.outer(W60, W60) * cb
    return cb.ravel(), (w / w.sum()).ravel()


def cosm_fraction(a, m):
    """Absorbed fraction for cos^m light; ``a`` is on the diameter."""
    cb, w = _directions(float(m))
    return f_chords_series(np.divide.outer(np.atleast_1d(a), cb)) @ w


def cosm_mean_path(cfg, m):
    """Mean path of cos^m light, cm."""
    cb, w = _directions(float(m))
    return cfg.mu0 * float(np.sum(w / cb))


def law_cosm(cfg, m):
    """cos^m light as a Chebyshev interpolant over the concentrations of the runs."""
    return Chebyshev.interpolate(lambda c: cosm_fraction(cfg.kap * c * cfg.d, m), 18, domain=[2.4e-4, 1.2e-3])


# --------------------------------------------------------------------------- from outlets to fluxes and back


# codehealth: allow params -- one run: concentrations, fluxes, path and times
def outlets_eq11(cfg, c0, I, path=None, times=None):
    """Outlet concentrations from Eq. 11 (S30) for the flux ``I``; one row per run."""
    k = cfg.kap * (cfg.table_path if path is None else path)
    t = cfg.times if times is None else times
    return np.array([np.log1p(np.expm1(k * c) * np.exp(-k * cfg.phi * i * 1e-8 / cfg.volume * t)) / k
                     for c, i in zip(np.atleast_1d(c0), np.atleast_1d(I))])


# codehealth: allow params -- one run: light model, start, flux and times
def march(cfg, f, c0, I, times=None):
    """Outlet concentrations of a mixed plug-flow channel, Eq. 4 with the absorbed fraction ``f(c)``."""
    t = cfg.times if times is None else times
    out = []
    for c, i in zip(np.atleast_1d(c0), np.atleast_1d(I)):
        k = cfg.phi * i * 1e-8 / cfg.volume / c
        so = integrate.solve_ivp(lambda _, y: -k * np.ravel(f(c * y)), (0, t[-1]), [1.0], t_eval=t,
                                 method="DOP853", rtol=1e-12, atol=1e-14)
        assert so.success, so.message
        out.append(c * so.y[0])
    return np.array(out)


def slope(cfg, t, y):
    """Slope of ``y`` against ``t``, through the origin or with an intercept."""
    if cfg.slope == "origin":
        return y @ t / (t @ t)
    return (y - y.mean(axis=-1, keepdims=True)) @ (t - t.mean()) / ((t - t.mean()) @ (t - t.mean()))


def exposures(cfg, f, c0, y):
    """Integral of dc/f(c) from the outlet to the inlet concentration: ``phi I t / V`` for the right ``f``."""
    c0 = np.atleast_1d(c0)[:, None]
    h = (c0 - y) / 2
    x = y[..., None] + h[..., None] * (1 + X16)
    return h * ((1 / f(x.ravel())).reshape(x.shape) @ W16)


# codehealth: allow params -- a light model and the runs it reads
def fluxes(cfg, f, c0, y, times=None):
    """Photon flux of each run (1e-8 Einstein/s) from its outlets, read with the absorbed fraction ``f``."""
    t = cfg.times if times is None else times
    return slope(cfg, t, exposures(cfg, f, c0, y)) * cfg.volume / cfg.phi * 1e8


def pooled_variance(data):
    """Pooled relative variance of the replicated rows of Table 2 (analytical column)."""
    return float(np.mean((data["sd"] / data["I2"][data["rep"]]) ** 2))


def score(I, n, s2):
    """Weighted squared scatter ``Q`` of ln(flux) about its mean, and the mean flux."""
    u = np.log(I)
    m = n @ u / n.sum()
    return float(n @ (u - m) ** 2 / s2), float(np.exp(m))


def minimise(g, lo, hi, n_scan=41):
    """Minimum of ``g`` inside ``[lo, hi]``: a scan that must show one minimum, then a root of the slope."""
    x = np.linspace(lo, hi, n_scan)
    v = np.array([g(p) for p in x])
    turn = np.flatnonzero((np.diff(v)[:-1] < 0) & (np.diff(v)[1:] > 0))
    if len(turn) != 1 or np.count_nonzero(np.diff(np.sign(np.diff(v)))) != 1:
        raise RuntimeError(f"not exactly one interior minimum on [{lo}, {hi}]")
    j = turn[0] + 1
    p = optimize.minimize_scalar(g, bounds=(x[j - 1], x[j + 1]), method="bounded", options={"xatol": 1e-9}).x
    h = 1e-3 * abs(p)
    return optimize.brentq(lambda q: g(q + h) - g(q - h), p - 5 * h, p + 5 * h, xtol=1e-14)


@dataclass
class Fit:
    """Result of a fit: parameter, scatter Q, flux, and the number of parameters fitted besides the flux."""

    p: float
    Q: float
    I: float
    free: int = 1

    @property
    def dof(self):
        """Degrees of freedom left by six runs."""
        return 5 - self.free


# codehealth: allow params -- a light model family, the runs and their weights
def fit(cfg, family, c0, y, n, s2, lo=0.05, hi=0.15, times=None):
    """Fit the one parameter of ``family(p) -> f`` that makes the runs agree on a flux."""
    g = lambda p: score(fluxes(cfg, family(p), c0, y, times), n, s2)[0]
    p = minimise(g, lo, hi)
    return Fit(p, *score(fluxes(cfg, family(p), c0, y, times), n, s2))


# codehealth: allow params -- a light model family, the runs and their weights
def fit_or_hold(cfg, family, c0, y, n, s2):
    """:func:`fit`, or the held path of the configuration with nothing fitted."""
    if cfg.held_path > 0:
        return Fit(cfg.held_path, *score(fluxes(cfg, family(cfg.held_path), c0, y), n, s2), free=0)
    return fit(cfg, family, c0, y, n, s2)


def limit(dof):
    """95 % limit of Q/dof: F(0.95; dof, 9)."""
    return float(stats.f.ppf(0.95, dof, DOF_S))


# codehealth: allow params -- a function, its interval and scan switches
def one_root(g, lo, hi, **kw):
    """The only root of ``g`` on ``[lo, hi]``; raises when there is another number of roots."""
    r = find_roots(g, lo, hi, **kw)
    if len(r["roots"]) != 1:
        raise RuntimeError(f"{len(r['roots'])} roots on [{lo}, {hi}]: {r['message']}")
    return r["roots"][0]


# --------------------------------------------------------------------------- studies on the printed table


def base_runs(cfg, data):
    """What the fits share: concentrations, outlets rebuilt from Table 2, weights and variance."""
    s2 = pooled_variance(data) * cfg.scatter**2
    return data["c0"], outlets_eq11(cfg, data["c0"], data["I2"]), data["n"], s2


def study_table(cfg, data):
    """Table 3 from Table 2, and the window of eps_avg that the printed products allow."""
    c0, y, _, _ = base_runs(cfg, data)
    t3 = fluxes(cfg, law(cfg, "single", cfg.table3_path), c0, y)
    gap = np.abs(t3 - data["I3"])
    half = 0.005 + 0.005 * data["I3"] / data["I2"]
    A = data["A2"]
    return {"t3": t3, "c1_gap": float(gap.max()), "c1_inside": int(np.sum(gap <= half)),
            "c1_margin": float((half - gap).min()),
            "eps_lo": float(((A - 0.005) / c0 / cfg.table_path).max()),
            "eps_hi": float(((A + 0.005) / c0 / cfg.table_path).min()),
            "m1_first": float(A[0] * cfg.table3_path / cfg.table_path),
            "m1_last": float(A[-1] * cfg.table3_path / cfg.table_path)}


NORMS = {  # readings of "minimum difference between photon fluxes" (p. 8)
    "least squares, 15 runs, relative": lambda I, n, r: n @ (np.log(I) - n @ np.log(I) / n.sum()) ** 2,
    "least squares, 15 runs, absolute": lambda I, n, r: n @ (I - n @ I / n.sum()) ** 2,
    "least squares, six rows, relative": lambda I, n, r: np.var(np.log(I)),
    "least squares, six rows, absolute": lambda I, n, r: np.var(I),
    "range of the six rows": lambda I, n, r: np.ptp(I),
    "range of the replicated rows": lambda I, n, r: np.ptp(I[r]),
    "first row equals last row": lambda I, n, r: abs(I[0] - I[-1]),
    "least squares, replicated rows": lambda I, n, r: np.var(I[r]),
}


# codehealth: allow params -- the runs and their weights
def norm_readings(cfg, family, c0, y, data):
    """Path chosen by each norm on the paper's own grid, 0.07 to 0.1 cm in steps of 0.0001 cm (p. 8)."""
    grid = np.round(np.arange(700, 1001) * 1e-4, 4)
    tab = np.array([fluxes(cfg, family(p), c0, y) for p in grid])
    return {k: float(grid[np.argmin([o(I, data["n"], data["rep"]) for I in tab])]) for k, o in NORMS.items()}


def study_fits(cfg, data):
    """The light models on the analytical column of Table 2 (R2, R3, R4)."""
    c0, y, n, s2 = base_runs(cfg, data)
    ones = np.ones(6)
    single = lambda p: law(cfg, "single", p)
    chords = lambda p: law(cfg, cfg.chord_law, p)
    s = fit_or_hold(cfg, single, c0, y, n, s2)
    t = fit_or_hold(cfg, chords, c0, y, n, s2)
    sc = lambda f, w=n: score(fluxes(cfg, f, c0, y), w, s2)
    out = {"single": s, "chords": t, "c3_ratio": t.I / s.I, "path_ratio": t.p / s.p, "s_rel": np.sqrt(s2)}
    out["norms"] = norm_readings(cfg, single, c0, y, data)
    out["c2_worst"] = max(abs(v - 0.0882) for v in out["norms"].values())
    # each replicate count and each row in turn
    alt = [ones] + [n * (np.arange(6) != i) for i in range(6)]
    pair = []
    for w in alt:
        a, b = (fit_or_hold(cfg, F, c0, y, w, s2) for F in (single, chords))
        pair.append(b.I / a.I)
    out.update(c3_unweighted=pair[0], c3_drop=np.array(pair[1:]), c3_min=min(pair + [out["c3_ratio"]]),
               c3_max=max(pair + [out["c3_ratio"]]))
    # 95 % intervals of the path
    F1 = limit(1)
    out["F1"] = F1
    for name, F, r in (("single", single, s), ("chords", chords, t)):
        if r.free == 0:
            continue
        rt = find_roots(lambda p: sc(F(p))[0] - r.Q - F1, 0.05, 0.15, n_scan=60)["roots"]
        if len(rt) != 2:
            raise RuntimeError(f"{name}: {len(rt)} ends of the interval of the path")
        out[f"{name}_interval"] = np.array(rt)
        out[f"{name}_flux_ends"] = np.array([sc(F(p))[1] for p in rt])
    if "single_interval" in out:
        lo, hi = out["single_interval"]
        out["c5_half"] = (hi - lo) / 2 / s.p
        out["c5_holds"] = int(lo < 0.0889 < hi)
        out["c5_holds_margin"] = min(0.0889 - lo, hi - 0.0889)
        out["c5_excluded"] = int(not lo < 0.0785 < hi) + int(not lo < 0.1 < hi)
        out["c5_excluded_margin"] = min(abs(0.0785 - lo), abs(0.1 - hi))
        out["width_flux_single"] = (out["single_flux_ends"][0] - out["single_flux_ends"][1]) / 2 / s.I
    # fixed paths
    pF = lambda Q, r: float(stats.f.sf(Q - r.Q, 1, DOF_S))
    out["fixed"] = {p: sc(single(p)) + (pF(sc(single(p))[0], s),) for p in (cfg.table_path, 0.1)}
    nb = (law(cfg, "chords", cfg.mu0) if cfg.normal_law == "chords" else single(cfg.table_path))
    Qn, In = sc(nb)
    out.update(normal=Fit(cfg.mu0, Qn, In, 0), c6_p=pF(Qn, t), normal_p5=float(stats.f.sf(Qn / 5, 5, DOF_S)),
               normal_flux_gain=In / s.I - 1)
    back = law_return(cfg, cfg.mu0, cfg.return_share)
    Qb, Ib = sc(back)
    out.update(c6_p_return=pF(Qb, t), return_4=(Qb, Ib))
    rb = fit(cfg, lambda p: law_return(cfg, p, cfg.return_share), c0, y, n, s2)
    out["c6_p_return_nested"] = float(stats.f.sf(Qb - rb.Q, 1, DOF_S))
    Q_r = lambda r: sc(law_return(cfg, cfg.mu0, r))[0] - t.Q - F1  # noqa: E731
    if t.free and Q_r(0.0) > 0 > Q_r(0.06):  # the normal beam is rejected without return and allowed with 6 %
        out["c6_flip_return"] = one_root(Q_r, 0.0, 0.06, n_scan=13)
        out["c6_flip_scatter"] = np.sqrt((Qn - t.Q) / F1)
    if cfg.eps_spread > 0:
        window = [cfg.eps * (1 - cfg.eps_spread), cfg.eps * (1 + cfg.eps_spread)]
    else:
        window = [study_table(cfg, data)[q] for q in ("eps_lo", "eps_hi")]
    rr = []
    for e in window:
        ce = replace(cfg, eps=e)
        ye = outlets_eq11(ce, c0, data["I2"])
        rr.append(fit(ce, lambda p: law(ce, cfg.chord_law, p), c0, ye, n, s2).I
                  / fit(ce, lambda p: law(ce, "single", p), c0, ye, n, s2).I)
    out["c3_eps_move"] = max(rr) - min(rr)
    I1, I2 = fluxes(cfg, single(cfg.trend_path or cfg.table_path), c0, y), fluxes(cfg, chords(cfg.mu0), c0, y)
    out.update(c6_drop_single=I1[0] / I1[-1] - 1, c6_drop_chords=I2[0] / I2[-1] - 1, I_path0=I1, I_chords0=I2)
    # share of the excess path that the spread of the chords explains
    out["excess_single"], out["excess_chords"] = s.p / cfg.mu0 - 1, t.p / cfg.mu0 - 1
    out["tilt"] = float(np.degrees(np.arccos(min(1.0, cfg.mu0 / t.p))))
    # the same tilt in air: n sin(angle to the channel axis) is kept at the walls
    out["tilt_air"] = float(np.degrees(np.arcsin(cfg.n_hexane * np.sin(np.radians(out["tilt"])))))
    out["A_d_lo"], out["A_d_hi"] = cfg.eps * cfg.d * c0[0], cfg.eps * cfg.d * c0[-1]
    # largest gap between the two fitted curves of the absorbed flux inside the measured range
    rat = lambda c: t.I * chords(t.p)(c) / (s.I * single(s.p)(c)) - 1
    grid = np.linspace(*cfg.gap_range, 241)
    v = np.abs(rat(grid))
    j = int(np.argmax(v))
    ends = grid[max(j - 1, 0)], grid[min(j + 1, 240)]
    o = optimize.minimize_scalar(lambda c: -abs(rat(np.array([c]))[0]), bounds=ends, method="bounded",
                                 options={"xatol": 1e-12})
    out["c4_gap"] = 100 * max(v[j], -o.fun)
    out["rat"] = rat
    out["q_single"], out["q_chords"] = s.Q / s.dof, t.Q / t.dof
    out["q_normal"] = Qn / 5
    out["lim4"], out["lim5"] = limit(4), limit(5)
    return out


def study_cosm(cfg, data):
    """cos^m light: fitted exponent, and diffuse light (m = 0)."""
    c0, y, n, s2 = base_runs(cfg, data)
    out = {"iso": score(fluxes(cfg, law_cosm(cfg, 0.0), c0, y), n, s2)}
    if cfg.held_path > 0:
        # no free path: the exponent whose mean path is the held one; the diffuse limit is the longest path, d
        r = Fit(0.0, *out["iso"], free=0)
        out.update(cosm=r, cosm_path=cosm_mean_path(cfg, 0.0))
    else:
        r = fit(cfg, lambda q: law_cosm(cfg, np.exp(q)), c0, y, n, s2, lo=-1.0, hi=4.0)
        out.update(cosm=Fit(float(np.exp(r.p)), r.Q, r.I), cosm_path=cosm_mean_path(cfg, np.exp(r.p)))
    out["q_cosm"] = r.Q / r.dof
    return out


def study_rivals(cfg, data):
    """Light models and instrument errors that the table cannot tell apart (R3, R4)."""
    c0, y, n, s2 = base_runs(cfg, data)
    mu = cfg.mu0
    sc = lambda f, c=c0, yy=y: score(fluxes(cfg, f, c, yy), n, s2)
    cv = 32 / (3 * np.pi**2) - 1
    out = {"cv2_chord": cv}
    out["gamma_same"] = fit(cfg, lambda p: law_gamma(cfg, p, cv), c0, y, n, s2)
    out["gamma_mu"] = fit(cfg, lambda v: law_gamma(cfg, mu, v), c0, y, n, s2, lo=0.02, hi=1.5)
    out["exponential"] = fit(cfg, lambda p: law_gamma(cfg, p, 1.0), c0, y, n, s2, lo=0.03, hi=0.15)
    out["return_036"] = Fit(mu, *sc(law_return(cfg, mu, 0.036)), 0)
    top = c0[-1]

    def curved(f):  # the flow cell reads c (1 - k c/top): undo it at inlet and outlet
        g = lambda k: sc(f, c0 * (1 + k * c0 / top), y * (1 + k * y / top))
        k = minimise(lambda k: g(k)[0], -0.02, 0.15)
        return Fit(k, *g(k))

    out["cell_chords"] = curved(law(cfg, "chords", mu))
    out["cell_single"] = curved(law(cfg, "single", cfg.table_path))
    # half angle 15 degrees, half the printed viewing angle: one tilt along the axis
    p15 = mu / np.cos(np.radians(15.0))
    out["tilt15"] = (p15, *sc(law(cfg, "chords", p15)))
    # curvature of the calibration line of SI Fig. S3 (DIGITISED): A = b c (1 - k c/top), with and without a zero
    out["cal"] = {}
    x, A = data["s3"][cfg.s3_skip:, 0] * 1e-3, data["s3"][cfg.s3_skip:, 1]
    for zero, drop in product((False, True), (False, True)):
        xx, AA = (x[:-1], A[:-1]) if drop else (x, A)
        M = np.column_stack([xx, xx**2] + ([np.ones_like(xx)] if zero else []))
        b, res = np.linalg.lstsq(M, AA, rcond=None)[:2]
        cov = np.linalg.inv(M.T @ M) * res[0] / (len(xx) - M.shape[1])
        g = np.array([b[1] / b[0] ** 2, -1 / b[0]]) * top
        out["cal"][zero, drop] = (-b[1] / b[0] * top, float(np.sqrt(g @ cov[:2, :2] @ g)))
    out["s2_low"] = 1 - data["s2"][-2:, 1] / (cfg.s2_slope * 1e-3 * data["s2"][-2:, 0])
    return out


def study_corners(cfg, data):
    """Path and flux ratio over the 64 rounding corners of the analytical column of Table 2."""
    P, R = [], []
    for sg in product((-1, 1), repeat=6):
        D = dict(data, I2=data["I2"] + 0.005 * np.array(sg))
        c0, y, n, s2 = base_runs(cfg, D)
        a, b = (fit(cfg, lambda p, k=k: law(cfg, k, p), c0, y, n, s2, lo=0.07, hi=0.11) for k in ("single", cfg.chord_law))
        P.append(a.p)
        R.append(b.I / a.I)
    return {"corner_path": (min(P), max(P)), "corner_ratio": (min(R), max(R))}


def study_patterns(cfg, data):
    """The refit with the real change of the flux over the residence times (SI Figs. S7c and S8) put in."""
    c0, _, n, s2 = base_runs(cfg, data)
    t, k = cfg.times, cfg.kap * cfg.table_path
    pat = {}
    for name in ("S7c", "S8"):
        q = data[name][np.argsort(data[name][:, 0])]
        p = q[:, 1]
        if len(p) == 6:  # S8 shows no marker at 10 ml/min: extended linearly from the next two
            p = np.r_[p[0] + (p[0] - p[1]) / (q[0, 0] - q[1, 0]) * (t[0] - q[0, 0]), p]
        pat[name] = p
    out = {"rise_s7c": pat["S7c"][cfg.first_marker] / pat["S7c"][-1] - 1, "fall_s8": pat["S8"][1 + cfg.first_marker] / pat["S8"][-1] - 1, "rows": []}
    for name, slope_kind in product(("S7c", "S8"), ("origin", "intercept")):
        cc = replace(cfg, slope=slope_kind)
        rel = pat[name] / slope(cc, t, pat[name] * t)
        y = np.array([np.log1p(np.expm1(k * c) * np.exp(-k * cfg.phi * i * 1e-8 / cfg.volume * rel * t)) / k
                      for c, i in zip(c0, data["I2"])])
        a, b = (fit(cc, lambda p, q=q: law(cfg, q, p), c0, y, n, s2) for q in ("single", cfg.chord_law))
        out["rows"].append((name, slope_kind, a, b, slope(cc, t, pat[name] * t)))
    out["pattern_ratios"] = np.array([b.I / a.I for _, _, a, b, _ in out["rows"]])
    out["pattern_far"] = float(np.abs(out["pattern_ratios"] - 1.0498).max())
    return out


def spectrum_law(cfg, data, name, path):
    """Absorbed fraction with the DIGITISED spectrum, Eq. 10: scaled so that ``phi`` times it is the sum."""
    lam, eps, g = data["spectrum"].T
    g = g * lam if cfg.weights == "photon" else g
    w = g / g.sum() * 10 ** (-2.67 + 526 / lam) / cfg.phi
    k = LN * eps * path

    def f(c):
        a = np.multiply.outer(np.atleast_1d(c), k)
        if name == "half":
            return 0.5 * (f_single(a) + f_chords_fast(a * 4 / np.pi)) @ w
        return (f_single(a) if name == "single" else f_chords_fast(a * 4 / np.pi)) @ w

    return f


def study_spectrum(cfg, data):
    """The numerical column of Table 2 with the DIGITISED spectrum (R3), Fig. 5, and SI pp. 11 and 13."""
    c0, _, n, s2 = base_runs(cfg, data)
    lam, eps, g = data["spectrum"].T
    g = g * lam if cfg.weights == "photon" else g
    g = g / g.sum()
    ph = 10 ** (-2.67 + 526 / lam)
    F = lambda name: (lambda p: spectrum_law(cfg, data, name, p))
    y = np.array([march(cfg, F("single")(cfg.table_path), c, i)[0] for c, i in zip(c0, data["I2n"])])
    t3 = fluxes(cfg, F("single")(cfg.table3_path_num), c0, y)
    s = fit(cfg, F("single"), c0, y, n, s2, 0.07, 0.13)
    t = fit(cfg, F(cfg.chord_law), c0, y, n, s2, 0.07, 0.13)
    fig5 = data["fig5"][data["fig5"][:, 0] == 0.1]
    I5 = fluxes(cfg, F("single")(0.1), c0, y)
    da = lambda c, I: 0.01 / 1e-5 * (I * 1e-8 / cfg.volume * (ph * g) @ (1 - 10 ** (-eps * c * 0.0889 / 2))) / c
    Qn, In = score(fluxes(cfg, F("chords")(cfg.mu0), c0, y), n, s2)
    pn = float(stats.f.sf(Qn - t.Q, 1, DOF_S)), float(stats.f.sf(Qn / 5, 5, DOF_S))
    return {"n_normal": (Qn, In, *pn), "n_single": s, "n_chords": t, "c7_ratio": t.I / s.I, "c7_path": abs(s.p - 0.0889),
            "t3n_gap": float(np.abs(t3 - data["I3n"]).max()), "eps_dig": float(g @ eps), "phi_dig": float(g @ ph),
            "cv2_eps": float(g @ eps**2 / (g @ eps) ** 2 - 1),
            "norms_n": norm_readings(cfg, F("single"), c0, y, data), "I5": I5,
            "fig5_gap": float(np.abs(I5 - fig5[:, 2]).max()),
            "alpha": float((ph * g) @ (eps / (g @ eps) - 1) / (ph @ g)),
            "DaII": (da(11.7e-4, 7.9), da(3e-4, 7.9), da(3e-4, 23.7))}


# codehealth: allow params -- the fits, the run and the size of the error
def noise_cost(cfg, fits, A, times, err=1e-3):
    """Change of the flux of one run for an error in its concentrations, data made with the fitted chords.

    Parameters
    ----------
    cfg : Config
    fits : tuple of Fit
        One path and chords, as fitted to Table 2.
    A : float
        Decadic absorbance over the diameter.
    times : array_like
        Residence times of the run, s.
    err : float
        Error as a fraction of the inlet concentration.

    Returns
    -------
    rand : float
        Percent; root of the summed squares of the flux changes from ``err`` at one outlet at a time
        (random, independent errors of the outlets).
    syst : float
        Percent; flux change from ``err`` in the inlet sample alone, which enters every difference c(0) - c(t).
    x_first, x_last : float
        Conversion at the first and the last residence time.
    """
    f, c = law(cfg, "chords", fits[1].p), A / (cfg.eps * cfg.d)
    y = march(cfg, f, c, fits[1].I, times)

    def read(c_, y_):
        return fluxes(cfg, f, c_, y_, times)[0]

    I0 = read(c, y)
    g = [read(c, y + err * c * (np.arange(len(times)) == j)) / I0 - 1 for j in range(len(times))]
    return (100 * float(np.linalg.norm(g)), float(100 * (read(c * (1 + err), y) / I0 - 1)),
            float(1 - np.ravel(y)[0] / c), float(1 - np.ravel(y)[-1] / c))


def normal_levels(cfg, data, fits):
    """Absorbance (over the diameter) at which the normal beam and one path differ by ``cfg.gap_level``.

    The run is made with chords of mean ``cfg.mu0`` and the flux fitted to Table 2, and read with the one
    path fitted to Table 2; one root each for the short and the long residence times.
    """
    c0, y, n, s2 = base_runs(cfg, data)
    s = fits[0]
    fs, fn = law(cfg, "single", s.p), law(cfg, "chords", cfg.mu0)
    In = score(fluxes(cfg, fn, c0, y), n, s2)[1]

    def gap(A, times):
        c = np.array([A / (cfg.eps * cfg.d)])
        return In / fluxes(cfg, fs, c, march(cfg, fn, c, In, times), times)[0] - 1

    return [one_root(lambda A: gap(A, t) - cfg.gap_level, 1.1, 15.0, n_scan=24, xtol=1e-9)
            for t in (cfg.times, cfg.times_long)]


def study_design(cfg, data):
    """Where one run, or the trend over the runs, tells the two fitted light models apart (R5).

    Only for the channel diameter of the paper: the fitted paths belong to Table 2, so another ``cfg.d``
    would keep a path of the 0.1 cm channel.

    Raises
    ------
    ValueError
        If ``cfg.d`` is not the diameter of the paper.
    """
    if cfg.d != Config.d:
        raise ValueError("study_design keeps the paths fitted to Table 2; it holds for d = 0.1 cm only")
    c0, y, n, s2 = base_runs(cfg, data)
    s = fit(cfg, lambda p: law(cfg, "single", p), c0, y, n, s2)
    t = fit(cfg, lambda p: law(cfg, cfg.chord_law, p), c0, y, n, s2)
    fs, ft = law(cfg, "single", s.p), law(cfg, cfg.chord_law, t.p)

    def gap(A, times=None):  # one run made with chords and read with one path; A: decadic absorbance on the diameter
        c = np.array([A / (cfg.eps * cfg.d)])
        return t.I / fluxes(cfg, fs, c, march(cfg, ft, c, t.I, times), times)[0] - 1

    hi = 15.0 if cfg.chord_law == "chords" else 40.0
    out = {"gap": gap, "A_level": one_root(lambda A: gap(A) - cfg.gap_level, 1.1, hi, n_scan=24, xtol=1e-9)}
    out["A_long"] = one_root(lambda A: gap(A, cfg.times_long) - cfg.gap_level, 1.1, hi, n_scan=24, xtol=1e-9)
    out["A_run"] = float(np.ceil(out["A_long"] * 10) / 10)  # the recommended run, for the long residence times
    out["c8_mM"] = out["A_run"] / (cfg.eps * cfg.d) * 1e3
    out["c8_cell"] = 0.7889 * out["c8_mM"]  # absorbance in the 0.0730 cm flow cell, 788.9 per M (SI Fig. S3)
    short = float(np.ceil(out["A_level"] * 10) / 10)
    for key, A, times in (("short", short, cfg.times), ("long", out["A_run"], cfg.times_long)):
        rand, syst, x0, x1 = noise_cost(cfg, (s, t), A, times, cfg.noise)
        out.update({f"noise_{key}_out": rand, f"noise_{key}_in": abs(syst), f"X_{key}_first": x0, f"X_{key}_last": x1})
    ratio = lambda c: float(np.ravel(fs(np.array([c])) / ft(np.array([c])))[0])
    small = lambda A: ratio(A / (cfg.eps * cfg.d)) - 1  # the same gap in the limit of small conversion
    out["A_small"] = one_root(lambda A: small(A) - cfg.gap_level, 1.1, hi, n_scan=40, xtol=1e-9)

    def added(mM, reps=cfg.added_reps):  # seventh concentration, noise-free data made with chords, one path refitted
        cc, nn = np.r_[c0, mM * 1e-3], np.r_[n, reps]
        yy = np.vstack([ycl, march(cfg, ft, mM * 1e-3, t.I)])
        r = fit(cfg, lambda p: law(cfg, "single", p), cc, yy, nn, s2, 0.06, 0.12)
        I = fluxes(cfg, law(cfg, "single", r.p), cc, yy)
        return {"dQ": r.Q, "path": r.p, "miss": abs(I[-1] / r.I - 1), "held": t.I / s.I / ratio(mM * 1e-3) - 1,
                "alone": fluxes(cfg, fs, cc[-1:], yy[-1:])[0]}

    ycl = np.array([march(cfg, ft, c, t.I)[0] for c in c0])
    out.update(added=added, dQ=added(cfg.added_mM)["dQ"], fits=(s, t))
    return out


def study_power(cfg, data):
    """Power of the trend test with an added concentration, and other levels of the one-run gap."""
    D = study_design(cfg, data)
    F1 = limit(1)
    nc80 = one_root(lambda q: stats.ncf.sf(F1, 1, DOF_S, q) - 0.8, 1.0, 40.0)
    root = lambda q: one_root(lambda m: D["added"](m)["dQ"] - q, 1.3, 20.0, n_scan=9, log=True, xtol=1e-6)
    lev = {p: one_root(lambda A: D["gap"](A) - p, 1.1, 15.0, n_scan=24, xtol=1e-9) for p in (0.03, 0.01)}
    return {"nc80": nc80, "power_even": float(stats.ncf.sf(F1, 1, DOF_S, F1)), "mM_even": root(F1), "mM_80": root(nc80),
            "A_levels": lev}


def study_printed(cfg, data):
    """Single printed runs: the 330 s run, the exponent of the 8.1 mA flux, and the digitised figures."""
    X = lambda c, I, t: 1 - outlets_eq11(cfg, c, I, times=np.array([t]))[0, 0] / c
    t33, t330 = cfg.times[-1], cfg.times_long[-1]
    k = cfg.eps * cfg.table_path * cfg.phi / cfg.volume * 1e-8
    s4c, s4d = data["fig4c"], data["fig4d"]
    top = data["c0"][-1]
    icpt = replace(cfg, slope="intercept")
    c_end = np.log10(1 + (10 ** (cfg.eps * cfg.table_path * top) - 1) * 10 ** (-s4c[-1, 1])) / (cfg.eps * cfg.table_path)
    y = outlets_eq11(cfg, data["c0"], data["I2"])
    f2 = data["fig2d"]
    tn = {33: cfg.times[6], 22: cfg.times[5], 11: cfg.times[4]}
    j = [int(np.argmin(abs(data["c0"] * 1e4 - q))) for q in f2[:, 0]]
    m = [int(np.argmin(abs(cfg.times - tn[int(q)]))) for q in f2[:, 1]]
    X2 = 100 * (1 - y[j, m] / data["c0"][j])
    return {"X330": X(top, 8.31, t330), "c13_hi": 100 * X(cfg.c_8mA, 23.7, t33), "c13_lo": 100 * X(cfg.c_8mA, 2.37, t33),
            "X_caption": 100 * X(11.7e-4, 23.7, t33), "I_4c": slope(cfg, *s4c.T) / k, "I_4c_icpt": slope(icpt, *s4c.T) / k,
            "I_4d": slope(cfg, *s4d.T) / k, "X_4c": 1 - c_end / top, "fig2d_gap": float(np.abs(X2 - f2[:, 2]).max()),
            "phi_527": 10 ** (-2.67 + 526 / 527)}


# --------------------------------------------------------------------------- the resolved cross-section


def ray_matrix(n, own=0.5):
    """Length (in radii) of the ray through each cell centre inside every cell upstream of it.

    Half disk, ``n`` by ``n`` cells in r and theta, theta from the direction of the light. The length inside the own
    cell runs to the centre; ``own=1`` adds half a radial cell size to it (a first-order defect for the break table).
    """
    rf, tf = np.linspace(0, 1, n + 1), np.linspace(0, np.pi, n + 1)
    rc, tc = (rf[1:] + rf[:-1]) / 2, (tf[1:] + tf[:-1]) / 2
    cot = np.cos(tf[1:-1]) / np.sin(tf[1:-1])
    rows, cols, val = [], [], []
    for i in range(n * n):
        x, y = rc[i // n] * np.sin(tc[i % n]), rc[i // n] * np.cos(tc[i % n])
        h = np.sqrt(rf[rf > x] ** 2 - x * x)
        cut = np.concatenate([[y], h, -h, x * cot])
        cut = np.unique(cut[(cut <= y) & (cut >= -h[-1])])  # from the entry, y = -sqrt(1 - x^2), to the centre
        mid, dl = (cut[1:] + cut[:-1]) / 2, np.diff(cut)
        ir = np.minimum((np.hypot(x, mid) * n).astype(int), n - 1)
        it = np.minimum((np.arctan2(x, mid) / np.pi * n).astype(int), n - 1)
        rows += [i] * len(mid)
        cols += list(ir * n + it)
        val += list(dl)
    P = np.zeros((n * n, n * n))
    np.add.at(P, (rows, cols), val)
    P[np.diag_indices_from(P)] += (own - 0.5) / n
    return P


class Channel:
    """Cross-section of a straight round channel, marched along its axis.

    ``u dC/dt = (D/R^2) lap C - K q`` with ``C = c/c0``, ``t = z/U`` and ``u = 2 (1 - r^2)`` or 1; the local absorption
    is ``q = (pi/2) al C exp(-al s)``, ``s`` the integral of C along the ray from its entry. The mean of ``q`` over the
    disk at C = 1 is ``f_chords(2 al)``.

    Parameters
    ----------
    n : int
        Cells in r and in theta (half disk, symmetric about the direction of the light).
    flow : str
        ``"laminar"`` or ``"plug"``.
    own : float
        See :func:`ray_matrix`.
    transposed : bool
        Use the transposed ray matrix in the Jacobian (break table).
    mean : str
        Weight of the outlet mean: ``"flow"``, or ``"area"`` (break table).
    """

    def __init__(self, n, flow="laminar", own=0.5, transposed=False, mean="flow"):
        rf, tf = np.linspace(0, 1, n + 1), np.linspace(0, np.pi, n + 1)
        rc = (rf[1:] + rf[:-1]) / 2
        wall = ({"a": 1, "b": 0, "d": 0}, {"a": 1, "b": 0, "d": 0})  # dC/dn = 0: axis and wall; symmetry in theta
        shape = (n, n)
        grad_r, _ = construct_grad(shape, rf, bc=wall, axis=0)
        grad_t, _ = construct_grad(shape, tf, bc=wall, axis=1)
        lap = construct_div(shape, rf, nu=1, axis=0) @ grad_r  # nu = 1: (1/r) d/dr (r .)
        over_r2 = sp.diags_array(np.repeat(rc**-2.0, n), format="csc")
        lap = lap + over_r2 @ (construct_div(shape, tf, nu=0, axis=1) @ grad_t)
        self.L = lap.toarray()  # dense: the light couples every cell of a ray
        self.P = ray_matrix(n, own)
        self.PJ = self.P.T if transposed else self.P
        area = np.repeat(rf[1:] ** 2 - rf[:-1] ** 2, n)
        self.w = area / area.sum()
        self.u = np.repeat(2 - rf[1:] ** 2 - rf[:-1] ** 2, n) if flow == "laminar" else np.ones(n * n)  # exact cell means
        self.out = self.w * self.u / (self.w @ self.u) if mean == "flow" else self.w
        self.closure = 0.0

    def absorbed(self, C, al):
        """Local absorption ``q`` and its dense Jacobian."""
        T = np.pi / 2 * al * np.exp(-al * (self.P @ C))
        q = C * T
        J = -(al * q)[:, None] * self.PJ
        J[np.diag_indices_from(J)] += T
        return q, J

    # codehealth: allow params -- one Runge-Kutta stage in the groups of the channel
    def stage(self, G, B, al, K, Fo, gh):
        """Residual and Jacobian of one implicit stage ``u (G - B) = gh (Fo L G - K q(G))``."""
        q, J = self.absorbed(G, al)
        J *= gh * K
        J -= gh * Fo * self.L
        J[np.diag_indices_from(J)] += self.u
        return self.u * (G - B) - gh * (Fo * (self.L @ G) - K * q), J

    # codehealth: allow params -- absorbance, rate constant, diffusion rate and outlet times
    def march(self, al, K, Fo, times, steps=2):
        """Mixing-cup outlet C at ``times`` by SDIRK2 (gamma = 1 - 1/sqrt 2), ``steps`` steps between outlets.

        ``Fo`` is D/R^2 in 1/s and ``K`` is phi I/(V c0) in 1/s. Sets ``closure``, the gap of the mole balance.
        """
        g = 1 - 1 / np.sqrt(2)
        C, t, out, used = np.ones(self.w.size), 0.0, [], 0.0
        for te in times:
            h = (te - t) / steps
            for _ in range(steps):
                s1 = newton(self.stage, C, args=(C, al, K, Fo, g * h), tol=1e-11)
                k1 = (s1.x - C) / (g * h)
                s2 = newton(self.stage, s1.x, args=(C + (1 - g) * h * k1, al, K, Fo, g * h), tol=1e-11)
                assert s1.success and s2.success
                rate = (1 - g) * self.absorbed(s1.x, al)[0] + g * self.absorbed(s2.x, al)[0]
                used += h * K * (self.w @ rate) / (self.w @ self.u)
                C = s2.x
            t = te
            out.append(self.out @ C)
        self.closure = abs(1 - out[-1] - used)
        self.C = C
        return np.array(out)


@lru_cache(maxsize=None)
def channel(n, flow, own, mean="flow"):
    """Operators of one grid, assembled once per run of the page."""
    return Channel(n, flow, own, mean=mean)


@lru_cache(maxsize=None)
# codehealth: allow params -- one run: concentration, flux, diffusivity, flow and grid
def channel_outlets(n, flow, own, path, d, kap, K, c, D, times, steps=2, mean="flow"):
    """Outlet C and balance closure of one march; cached inside the run."""
    ch = channel(n, flow, own, mean)
    al = kap * c * path / (np.pi / 2)  # Napierian absorbance on the radius, R path/(pi d/4) = path/(pi/2)
    y = ch.march(al, K, D / (d / 2) ** 2, times, steps)
    return y, ch.closure


# codehealth: allow params -- one run: concentration, diffusivity, flow and times
def resolved(cfg, c, D, flow, times, I=None, grids=None, steps=2):
    """Outlet concentrations of the resolved channel, extrapolated from two grids (second order)."""
    I = cfg.flux0 if I is None else I
    K = cfg.phi * I * 1e-8 / cfg.volume / c
    a, b = (channel_outlets(n, flow, cfg.own_cell, cfg.path0, cfg.d, cfg.kap, K, float(c), D, tuple(times), steps)[0]
            for n in (grids or cfg.grids))
    return c * (4 * b - a) / 3


def mixed(cfg, c, times, I=None):
    """Outlet concentrations of the same channel at infinite diffusivity."""
    return march(cfg, lambda x: f_chords(cfg.kap * x * cfg.path0 * 4 / np.pi), c, cfg.flux0 if I is None else I, times)[0]


def read_paper(cfg, c, y, times=None):
    """Flux as the paper reads a run: Eq. 11 with 0.0785 cm."""
    return fluxes(cfg, law(cfg, "single", cfg.table_path), c, np.atleast_2d(y), times)[0]


# codehealth: allow params -- one diffusivity and flow, with the runs
def channel_case(cfg, data, D, flow, long=True):
    """All six runs of the resolved channel at one diffusivity, read as the paper reads them and refitted."""
    c0, n = data["c0"], data["n"]
    s2 = pooled_variance(data)
    y = np.array([resolved(cfg, c, D, flow, cfg.times) for c in c0])
    ym = np.array([mixed(cfg, c, cfg.times) for c in c0])
    app = np.array([read_paper(cfg, c, a) / read_paper(cfg, c, b) for c, a, b in zip(c0, y, ym)])
    chords = lambda p: law(cfg, "chords", p)
    if cfg.refit_path:
        r = fit(cfg, chords, c0, y, n, s2, 0.07, 0.11)
    else:
        r = Fit(cfg.path0, *score(fluxes(cfg, chords(cfg.path0), c0, y), n, s2), 0)
    out = {"y": y, "app": app, "path": r.p / cfg.path0, "flux": r.I / cfg.flux0}
    if long:
        out["long"] = long_short(cfg, c0[-1], D, flow)
    return out


def long_short(cfg, c, D, flow):
    """Flux of the 33 to 330 s run over that of the 3 to 33 s runs, both read with Eq. 11 at 0.0785 cm."""
    if np.isinf(D):
        a, b = mixed(cfg, c, cfg.times_long), mixed(cfg, c, cfg.times)
    else:
        a, b = resolved(cfg, c, D, flow, cfg.times_long), resolved(cfg, c, D, flow, cfg.times)
    return read_paper(cfg, c, a, cfg.times_long) / read_paper(cfg, c, b)


def straightness(cfg, c, y):
    """S of Eq. 11 at the path of Table 2 (or the conversion) at the seven residence times, and R2 of its line."""
    k = cfg.kap * cfg.table_path
    S = (np.log(np.expm1(k * c)) - np.log(np.expm1(k * y))) / LN if cfg.straight == "S" else 1 - y / c
    return S, float(np.corrcoef(cfg.times, S)[0, 1] ** 2)


def study_channel(cfg, data):
    """C9 and C10: refitted flux and path at each diffusivity, laminar and plug."""
    cases = {D: channel_case(cfg, data, D, cfg.flow, long=False) for D in cfg.D_all}
    alt = channel_case(cfg, data, cfg.D, cfg.flow_alt, long=False)
    b = cases[cfg.D]
    r2 = min(straightness(cfg, c, y)[1] for q in cases.values() for c, y in zip(data["c0"], q["y"]))
    return {"cases": cases, "r2_runs": r2, "alt": alt, "c9_flux": 100 * max(abs(q["flux"] - 1) for q in cases.values()),
            "c10_laminar": 100 * (b["path"] - 1), "c10_plug": 100 * abs(alt["path"] - 1),
            "app_first": 100 * (b["app"][0] - 1), "app_last": 100 * (b["app"][-1] - 1), "flux_base": 100 * (b["flux"] - 1)}


def study_long(cfg, data):
    """C12: the 330 s run at two diffusivities, against the printed ratio of the fluxes."""
    c = data["c0"][-1]
    pr = 8.31 / 8.18
    lo, base = (long_short(cfg, c, D, cfg.flow) for D in (cfg.D_low, cfg.D))
    tol = 2 * cfg.scatter * np.sqrt(pooled_variance(data)) * np.sqrt(1.25)
    return {"printed": pr, "long_low": lo, "long_base": base, "long_tol": tol, "c12_low": pr - lo, "c12_base": pr - base}


def long_models(cfg, data, single_fit, chord_fit):
    """The same ratio in a mixed channel for the two fitted light models."""
    c, out = data["c0"][-1], []
    for name, q in (("single", single_fit), ("chords", chord_fit)):
        a, b = (march(cfg, law(cfg, name, q.p), c, q.I, t)[0] for t in (cfg.times_long, cfg.times))
        out.append(read_paper(cfg, c, a, cfg.times_long) / read_paper(cfg, c, b))
    return out


def study_edge(cfg, data):
    """Diffusivity (1e-6 cm2/s) at which the 330 s run falls short by the tolerance of C12."""
    c, q = data["c0"][-1], study_long(cfg, data)
    g = lambda D: q["printed"] - long_short(cfg, c, D, cfg.flow) - q["long_tol"]
    return {"c12_edge": 1e6 * one_root(g, 1e-6, 1e-5, n_scan=4, log=True, xtol=2e-9)}


def study_strong(cfg, data):
    """C15: the 8.1 mA run in the resolved channel, its flux and the straightness of S against time."""
    c, t = cfg.c_8mA, cfg.times
    y, ym = resolved(cfg, c, cfg.D_8mA, cfg.flow, t, cfg.flux_8mA), mixed(cfg, c, t, cfg.flux_8mA)
    (S, r2), (Sm, r2m) = straightness(cfg, c, y), straightness(cfg, c, ym)
    change = lambda S: 100 * (S[0] / t[0] / (S[-1] / t[-1]) - 1)
    return {"c15_low": 100 * (read_paper(cfg, c, y) / read_paper(cfg, c, ym) - 1), "c15_r2": r2, "c15_r2_mixed": r2m,
            "c15_X": 1 - y[-1] / c, "c15_Xm": 1 - ym[-1] / c, "c15_rise": change(S), "c15_rise_mixed": change(Sm)}


def rise(cfg, c, D):
    """Change of the flux read from one residence time, 10 against 1 ml/min, in percent: resolved minus mixed."""
    k, t = cfg.kap * cfg.table_path, cfg.times
    S = lambda y: (np.log(np.expm1(k * c)) - np.log(np.expm1(k * y))) / t  # noqa: E731
    a, b = S(resolved(cfg, c, D, cfg.flow, t)), S(mixed(cfg, c, t))
    return 100 * (a[0] / a[-1] - b[0] / b[-1])


# codehealth: allow params -- absorbance, diffusivity, times and grids
def design_flow(cfg, A, D, times, grids=None):
    """Effect of flow and slow mixing on the flux of one run at the absorbance ``A`` over the diameter.

    The run is read with chords at the path of the channel. The reference is the same march on the same grids at
    D = 0.1 cm2/s, so that the grid error, which grows with ``A``, largely cancels. Returns percent and the conversion.
    """
    c = A / (cfg.eps * cfg.d)
    f = law(cfg, "chords", cfg.path0)
    y, ref = (resolved(cfg, c, q, cfg.flow, times, grids=grids) for q in (D, 0.1))
    I, Ir = (fluxes(cfg, f, c, np.atleast_2d(q), times)[0] for q in (y, ref))
    return 100 * (I / Ir - 1), 1 - y[-1] / c


def study_designflow(cfg, data):
    """Flow effect at the absorbances of the design rule, and on the flux read from single residence times."""
    out = {"rise_304": rise(cfg, data["c0"][0], cfg.D), "rise_834": rise(cfg, data["c0"][3], cfg.D), "flow_rows": []}
    for A in cfg.flow_absorbances:
        (a, X), (b, Xl) = (design_flow(cfg, A, cfg.D, t) for t in (cfg.times, cfg.times_long))
        out["flow_rows"].append((A, a, X, b, Xl))
        out[f"flow_short_{A:g}"], out[f"flow_long_{A:g}"] = a, b
    return out


def study_ladder(cfg, data):
    """C11: conversion at 33 s on three grids at the TEST CONDITION of the check table."""
    c, D = float(data["c0"][-1]), 1.5e-5
    K = cfg.phi * cfg.flux0 * 1e-8 / cfg.volume / c
    run = lambda n, steps=2: channel_outlets(n, cfg.flow, cfg.own_cell, cfg.path0, cfg.d, cfg.kap, K, c, D,
                                             tuple(cfg.times), steps, cfg.outlet_mean)
    q = observed_orders(lambda n: 1 - run(n)[0][-1], cfg.ladder)
    X = np.array(q["values"], dtype=float)
    ref = data["check"]["X33_laminar_11.74"]
    lim = X[2] + (X[2] - X[1]) / 3
    err = np.abs(X - ref)
    return {"X": X, "c11_order": float(np.ravel(q["orders"])[0]), "c11_limit": abs(lim / ref - 1), "lim": lim,
            "c11_exact": np.log2(err[:-1] / err[1:]), "closure": max(run(n)[1] for n in cfg.ladder),
            "halving": abs(run(16, 4)[0][-1] - run(16)[0][-1])}


def study_jacobian(cfg, data):
    """C14: the dense Jacobian of a stage against central differences, away from the solution."""
    ch = Channel(8, cfg.flow, cfg.own_cell, cfg.transposed)
    r, th = (np.arange(8) + 0.5) / 8, (np.arange(8) + 0.5) * np.pi / 8
    G = (0.8 + 0.1 * np.outer(r**2, np.cos(th))).ravel()
    q = check_jacobian(lambda G: ch.stage(G, np.ones(64), 1.2, 0.02, 4e-3, 3.0), G)
    return {"c14_jac": float(q["max_rel_error"])}


def study_scaling(cfg, data):
    """Identity: eps_avg times 1.1 inside the fit only shortens the path by 1.1 and leaves the flux."""
    c0, y, n, s2 = base_runs(cfg, data)
    F = lambda cc: (lambda p: law(cc, "single", p))
    a = fit(cfg, F(cfg), c0, y, n, s2)
    if cfg.scaled == "eps":
        b = fit(cfg, F(replace(cfg, eps_factor_fit=1.1)), c0, y, n, s2)
    else:
        b = fit(cfg, F(cfg), c0 / 1.1, y / 1.1, n, s2)
    return {"id_scaling": max(abs(1.1 * b.p / a.p - 1), abs(b.I / a.I - 1))}


STUDIES = {"table": study_table, "fits": study_fits, "cosm": study_cosm, "rivals": study_rivals, "corners": study_corners,
           "patterns": study_patterns, "spectrum": study_spectrum, "design": study_design, "power": study_power, "printed": study_printed,
           "scaling": study_scaling, "jacobian": study_jacobian, "ladder": study_ladder, "channel": study_channel,
           "long": study_long, "edge": study_edge, "strong": study_strong, "designflow": study_designflow}


def run(cfg, data, names):
    """Run the named studies and merge their results."""
    out = {}
    for name in names:
        out.update(STUDIES[name](cfg, data))
    return out


def claim_values(R):
    """Claim values of the page from a result dictionary; names whose study did not run are left out."""
    pct = lambda f: (lambda q: 100 * (f(q) - 1))  # noqa: E731
    I1 = lambda q: q["single"].I  # noqa: E731
    table = {
        "c2_path": lambda q: q["single"].p, "c2_flux": I1, "c3_path": lambda q: q["chords"].p, "c3_flux": lambda q: q["chords"].I,
        "c3_gain_pct": pct(lambda q: q["c3_ratio"]), "c3_corner_lo": lambda q: q["corner_ratio"][0],
        "c3_corner_hi": lambda q: q["corner_ratio"][1], "c4_q_single": lambda q: q["q_single"],
        "c4_q_chords": lambda q: q["q_chords"], "c4_q_cosm": lambda q: q["q_cosm"], "c4_q_normal": lambda q: q["q_normal"],
        "c5_lo": lambda q: q["single_interval"][0], "c5_hi": lambda q: q["single_interval"][1],
        "c5_chords_lo": lambda q: q["chords_interval"][0], "c5_chords_hi": lambda q: q["chords_interval"][1],
        "c6_p_value": lambda q: q["c6_p"], "c6_p_return_value": lambda q: q["c6_p_return"],
        "normal_gain_pct": lambda q: 100 * q["normal_flux_gain"], "normal_p": lambda q: q["normal_p5"],
        "excess_single_pct": lambda q: 100 * q["excess_single"], "excess_chords_pct": lambda q: 100 * q["excess_chords"],
        "c7_spread_pct": lambda q: 100 * (q["n_chords"].I / q["n_single"].I - 1), "c8_A": lambda q: q["A_level"],
        "c8_A_value": lambda q: q["A_level"], "c8_A_run": lambda q: q["A_run"], "x_run_pct": lambda q: 100 * q["X_long_last"], "A_d_low": lambda q: q["A_d_lo"], "A_d_high": lambda q: q["A_d_hi"],
        "tilt_air_deg": lambda q: q["tilt_air"], "c8_A_long": lambda q: q["A_long"], "c8_dQ": lambda q: q["dQ"],
        "c9_base_pct": lambda q: q["flux_base"], "c10_laminar_value": lambda q: q["c10_laminar"],
        "c13_hi": lambda q: q["c13_hi"], "c15_low_value": lambda q: q["c15_low"],
        "gamma_mu_flux": lambda q: q["gamma_mu"].I, "exponential_flux": lambda q: q["exponential"].I,
        "gamma_same_flux": lambda q: q["gamma_same"].I, "return_flux": lambda q: q["return_036"].I,
        "cell_chords_pct": lambda q: 100 * q["cell_chords"].p, "cell_single_pct": lambda q: 100 * q["cell_single"].p,
        "cell_chords_flux": lambda q: q["cell_chords"].I, "cal_pct": lambda q: 100 * q["cal"][False, False][0],
        "cal_se_pct": lambda q: 100 * q["cal"][False, False][1], "s2_low_1": lambda q: 100 * q["s2_low"][0],
        "s2_low_2": lambda q: 100 * q["s2_low"][1], "da_low": lambda q: q["DaII"][0], "da_high": lambda q: q["DaII"][2],
        "rise_s7c_pct": lambda q: 100 * q["rise_s7c"], "fall_s8_pct": lambda q: 100 * q["fall_s8"],
    }
    out = {k: v for k, v in R.items() if np.isscalar(v)}
    for name, f in table.items():
        try:
            out[name] = f(R)
        except KeyError:
            pass
    return out


def check_rows(cfg, data, B):
    """The page's value for every row of the check table; ``B`` holds the baseline studies."""
    s, t = B["single"], B["chords"]
    aT = cfg.kap * data["c0"][-1] * cfg.d
    q = {"V_mL": cfg.volume * 1e3, "tau_33_s": cfg.times[-1], "mu_collimated_cm": cfg.mu0, "eps_window_lo": B["eps_lo"],
         "eps_window_hi": B["eps_hi"], "phi_527": B["phi_527"], "cv2_chord": B["cv2_chord"],
         "f_chord_test": float(f_chords(aT)), "f_single_mean_path_test": float(f_single(cfg.kap * data["c0"][-1] * cfg.mu0)),
         "f_iso_test": cosm_fraction(aT, 0.0)[0], "mean_path_iso_cm": cosm_mean_path(cfg, 0.0)}
    q.update({f"table3_analytic_{c * 1e4:.2f}": v for c, v in zip(data["c0"], B["t3"])})
    q["table3_max_abs_gap"] = B["c1_gap"]
    for nm, key, r in (("single", "single", s), ("tilted", "chords", t)):
        q.update({f"{nm}_path_cm": r.p, f"{nm}_flux": r.I, f"{nm}_Q": r.Q})
        for e, p, v in zip(("lo", "hi"), B[f"{key}_interval"], B[f"{key}_flux_ends"]):
            q.update({f"{nm}_path_{e}": p, f"{nm}_flux_at_{e}": v})
    q.update(flux_ratio=B["c3_ratio"], path_ratio=B["path_ratio"], flux_ratio_unweighted=B["c3_unweighted"],
             flux_ratio_drop_min=B["c3_drop"].min(), flux_ratio_drop_max=B["c3_drop"].max(), F95_1_9=B["F1"],
             cosm_exponent=B["cosm"].p, cosm_mean_path_cm=B["cosm_path"], cosm_flux=B["cosm"].I, cosm_Q=B["cosm"].Q,
             Q_iso=B["iso"][0], Q_collimated_chords=B["normal"].Q, p_collimated_chords=B["c6_p"], tilt_deg=B["tilt"],
             path_at_15deg_cm=B["tilt15"][0], max_gap_two_models_percent=B["c4_gap"])
    for p, name in ((cfg.table_path, "0.0785"), (0.1, "0.1")):
        q[f"Q_single_{name}"], _, q[f"p_single_{name}"] = B["fixed"][p]
    rat = B["rat"]
    q["c_gap_3_percent_mM"] = one_root(lambda m: float(np.ravel(rat(m * 1e-3))[0]) - 0.03, 1.2, 5.0)
    q.update({"X330_print_flux": B["X330"], "X33_8mA_e-7": B["c13_hi"] / 100, "X33_8mA_e-8": B["c13_lo"] / 100,
              "X33_8mA_11.7e-4": B["X_caption"] / 100, "DIG_eps_avg": B["eps_dig"], "DIG_phi_avg": B["phi_dig"],
              "DIG_cv2_eps": B["cv2_eps"], "DIG_table3_numerical_max_abs_gap": B["t3n_gap"],
              "DIG_single_path_cm": B["n_single"].p, "DIG_single_flux": B["n_single"].I, "DIG_tilted_path_cm": B["n_chords"].p,
              "DIG_tilted_flux": B["n_chords"].I, "DIG_flux_ratio": B["c7_ratio"]})
    for i in (0, -1):
        c = data["c0"][i]
        nm = f"{c * 1e4:.2f}"
        y, z = (resolved(cfg, c, 1.5e-5, fl, cfg.times) for fl in ("laminar", "plug"))
        q.update({f"X33_mixed_{nm}": 1 - mixed(cfg, c, cfg.times)[-1] / c, f"X33_laminar_{nm}": 1 - y[-1] / c,
                  f"X3_laminar_{nm}": 1 - y[0] / c, f"X33_plug_{nm}": 1 - z[-1] / c})
    q["long_short_mixed"] = long_short(cfg, data["c0"][-1], np.inf, "laminar")
    for D in (1e-6, 5e-6, 1.5e-5, 5e-5):
        r = channel_case(cfg, data, D, "laminar")
        q.update({f"apparent_flux_ratio_low_D{D:g}": r["app"][0], f"apparent_flux_ratio_high_D{D:g}": r["app"][-1],
                  f"refit_path_ratio_D{D:g}": r["path"], f"refit_flux_ratio_D{D:g}": r["flux"], f"long_short_D{D:g}": r["long"]})
    r = channel_case(cfg, data, 1.5e-5, "plug", long=False)
    q.update(refit_path_ratio_plug=r["path"], refit_flux_ratio_plug=r["flux"])
    return q

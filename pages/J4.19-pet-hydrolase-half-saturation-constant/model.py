"""Enzyme on a solid: the balance of the bound enzyme, the rate laws and the fits of page J4.19.

Units: enzyme, sites and binding constants in uM, PET load in g/L, site density in nmol/g
(sites in uM = density * load / 1000), CTAB in uM, inverse rates in nmol/(g s), conventional rates in 1/s.
"""

from dataclasses import dataclass, replace  # noqa: F401  (replace is used by index.py)
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import f as f_dist
from pymrm import NumJac, newton
from pymrm.checks import check_jacobian, find_roots

#: Doses of the inverse series (uM), the abscissae of Fig. 2B and D.
DOSES = np.array([0.03125, 0.0625, 0.125, 0.25, 0.375, 0.5, 0.75])
#: CTAB levels of TfC (uM) and the levels up to the largest maximal rate.
LEVELS = (0, 1, 3, 6, 10, 20, 40, 60)
RISING = (0, 1, 3, 6, 10, 20)
#: Printed constants: saturation coverage (nmol/g), dissociation constant (uM), and the
#: half-saturation constant of TfC without CTAB with its printed error (uM), global fit and local fit.
PRINTED = {"TfC": (15.0, 0.022), "LCC": (40.0, 0.260),
           "KM": (0.077, 0.015), "KM_local": (0.065, 0.018), "KM_LCC": (0.086, 0.025)}


@dataclass(frozen=True)
class Config:
    """One set of inputs; the break table changes one field at a time.

    Attributes
    ----------
    gamma, kd : float
        Site density (nmol/g) and dissociation constant (uM) of TfC.
    k_tight : float
        Binding constant (uM) of the tight-binding prediction.
    relative : bool
        Fit relative instead of absolute errors.
    subtract : bool
        Keep the bound enzyme in the balance; False uses the total dose as free enzyme.
    dose_factor : float
        Factor on the doses of the inverse series.
    reverse : bool
        Attach the CTAB labels to the curves in reverse order.
    conv_dose : float
        Enzyme in the conventional series (uM).
    lcc : str
        Enzyme whose printed isotherm is used for the LCC prediction.
    lcc_pair : tuple of float
        The two doses (uM) between which the LCC rates are compared.
    load : float
        PET load (g/L) of the dose for 90 % coverage.
    newton_k : float
        Factor on the binding constant in the Newton route only.
    jac_factor : float
        Factor on the Jacobian handed to the Jacobian check.
    floor : float
        Binding constant (uM) used where the law gives zero.
    enzyme_pair : tuple of float
        The two doses (uM) at which the rate per enzyme molecule is compared.
    negative_free : bool
        Keep the isotherm points with a negative free concentration (and the blank) in the refit.
    noise : float
        Standard deviation (nmol/(g s)) of the random reading error added to every rate.
    """

    gamma: float = 15.0
    kd: float = 0.022
    k_tight: float = 0.0
    relative: bool = False
    subtract: bool = True
    dose_factor: float = 1.0
    reverse: bool = False
    conv_dose: float = 0.1
    lcc: str = "LCC"
    lcc_pair: tuple = (0.375, 0.75)
    load: float = 200.0
    newton_k: float = 1.0
    jac_factor: float = 1.0
    floor: float = 1e-6
    enzyme_pair: tuple = (0.03125, 0.125)
    negative_free: bool = False
    noise: float = 0.02


# ---------------------------------------------------------------- balance
def bound(dose, sites, k, subtract=True):
    """Bound enzyme (uM) from (dose - b)(sites - b) = k b, in the form without cancellation.

    With ``subtract=False`` the total dose is taken as free enzyme, b = sites dose/(dose + sites + k):
    the hyperbola of Eq. 3 with the half-saturation constant sites + k.
    """
    total = dose + sites + k
    if not subtract:
        return dose * sites / total
    return 2 * dose * sites / (total + np.sqrt((dose - sites) ** 2 + k * k + 2 * k * (dose + sites)))


def balance_function(dose, sites, k):
    """Residual and Jacobian of the two balances per dose, unknowns (free, bound)/sites.

    The enzyme balance is free + bound = dose, the binding equilibrium free (sites - bound) = k bound.
    """
    e, kappa = np.broadcast_arrays(np.asarray(dose, float) / sites, np.asarray(k, float) / sites)

    def rows(u):
        free, b = u[..., 0], u[..., 1]
        return np.stack([free + b - e, free * (1 - b) - kappa * b], axis=-1)

    jac = NumJac((e.size, 2))
    return lambda u: jac(rows, u)


def solve_balance(dose, sites, k):
    """Bound enzyme (uM) by ``pymrm.newton`` on the two balances of every dose."""
    dose = np.asarray(dose, float)
    start = np.stack([dose / sites, np.full(dose.size, 0.0)], axis=-1)
    sol = newton(balance_function(dose, sites, k), start, bounds=(0.0, np.inf), tol=1e-10)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sites * sol.x[:, 1]


def dose_for_coverage(share, sites, k):
    """Total dose (uM) that covers a share of the sites: share sites + k share/(1 - share)."""
    return share * sites + k * share / (1 - share)


# ---------------------------------------------------------------- fits
def _residual(shape, y, relative):
    """Residual of the best amplitude times ``shape`` (linear least squares), and the amplitude."""
    a, t = (shape / y, np.ones_like(y)) if relative else (shape, y)
    v = (a @ t) / (a @ a)
    return v * a - t, v


def _linear_k(p, c):
    return p[0] + p[1] * c


#: Laws: shape(p, c, dose, cfg) with positive constants p, and the starts of the fit.
LAWS = {
    "authors": (lambda p, c, x, q: x / (_linear_k(p, c) + x),
                [(0.08, s) for s in (1e-3, 5e-3, 2e-2)]),
    "site, K = s c": (lambda p, c, x, q: bound(x, p[0], max(p[1] * c, q.floor), q.subtract) / p[0],
                      [(n, s) for n in (0.12, 0.17, 0.3) for s in (1e-5, 3e-4, 1e-3, 4e-3)]),
    "site, one K": (lambda p, c, x, q: bound(x, p[0], p[1], q.subtract) / p[0],
                    [(n, k) for n in (0.12, 0.17, 0.3) for k in (1e-4, 5e-3, 3e-2)]),
    "site, K = 0, sites rise": (lambda p, c, x, q: np.minimum(x / _linear_k(p, c), 1),
                                [(n, s) for n in (0.12, 0.14, 0.15, 0.17) for s in (5e-4, 2e-3, 4e-3)]),
    "tanh": (lambda p, c, x, q: np.tanh(x / _linear_k(p, c)),
             [(n, s) for n in (0.1, 0.15) for s in (5e-4, 2e-3, 5e-3)]),
    "1 - exp": (lambda p, c, x, q: -np.expm1(-x / _linear_k(p, c)),
                [(n, s) for n in (0.08, 0.12) for s in (5e-4, 2e-3, 5e-3)]),
    "one constant": (lambda p, c, x, q: x / (p[0] + x), [(0.05,), (0.15,)]),
    "site, K = 0": (lambda p, c, x, q: np.minimum(x / p[0], 1), [(0.13,), (0.15,), (0.17,), (0.2,)]),
}


@dataclass
class Fit:
    """Result of :func:`fit`: constants ``p``, sum of squares, amplitudes, number of rates, standard errors."""

    p: np.ndarray
    sse: float
    amplitude: list
    n: int
    se: np.ndarray


def fit(law, curves, cfg=Config()):
    """Least-squares fit of one law to several curves, each with its own maximal rate.

    Parameters
    ----------
    law : str or tuple
        Key of :data:`LAWS`, or a pair (shape function, starts).
    curves : list of (CTAB, dose, rate)
        The curves; the maximal rate of each is linear and eliminated.
    cfg : Config

    Returns
    -------
    Fit
        The best of all starts. Constants are fitted as logarithms.
    """
    shape, starts = LAWS[law] if isinstance(law, str) else law

    def res(lp):
        p = np.exp(np.clip(lp, -40, 40))
        return np.concatenate([_residual(shape(p, c, x, cfg), y, cfg.relative)[0] for c, x, y in curves])

    runs = [least_squares(res, np.log(s), xtol=1e-13, ftol=1e-13, gtol=1e-13, x_scale=1.0) for s in starts]
    best = min(runs, key=lambda r: r.cost)
    p = np.exp(best.x)
    n = best.fun.size
    cov = np.linalg.pinv(best.jac.T @ best.jac) * 2 * best.cost / (n - p.size - len(curves))
    amp = [_residual(shape(p, c, x, cfg), y, cfg.relative)[1] for c, x, y in curves]
    return Fit(p, 2 * best.cost, amp, n, p * np.sqrt(np.maximum(np.diag(cov), 0.0)))  # round-off can leave a negative zero-variance


@lru_cache(maxsize=None)
def _returned(sites, k, doses, relative, subtract):
    x = np.array(doses)
    y = bound(x, sites, k, subtract) / sites
    law = (LAWS["one constant"][0], [(k + sites * f,) for f in (0.3, 0.6, 1.0)])
    return fit(law, [(0, x, y)], Config(relative=relative)).p[0]


#: Law with a binding constant that does not vanish without surfactant: sites, K = K0 + s c.
#: Replace the starts (sites, K0, s) when yours are far from these.
K0_LAW = (lambda p, c, x, q: bound(x, p[0], max(p[1] + p[2] * c, q.floor), q.subtract) / p[0],
          [(n, k, s) for n in (0.1, 0.3) for k in (3e-3, 0.1) for s in (1e-3, 1e-2)])


def returned_constant(gamma, k, load=10.0, doses=DOSES, relative=False, subtract=True):
    """Half-saturation constant (uM) that Eq. 3 returns when it is fitted to exact rates of the balance."""
    return _returned(gamma * load / 1000, k, tuple(np.asarray(doses, float)), relative, subtract)


# ---------------------------------------------------------------- data
def curves(table, enzyme="TfC", analysis="inv", levels=LEVELS, share=0.5, top=None, scaled=False,
           cfg=Config()):
    """Curves (CTAB, dose or load, rate) from the digitised rates of Fig. 2.

    ``share`` is the smallest visible share of a marker, ``top`` drops doses from that value up,
    ``scaled`` divides each curve by its largest rate.
    """
    out = []
    t = table[(table.enzyme == enzyme) & (table.analysis == analysis) & (table.disc_share >= share)]
    for c in levels:
        q = t[t.CTAB_uM == c].sort_values("load")
        if top is not None:
            q = q[q.load < top]
        x, y = q.load.to_numpy(float), q.rate.to_numpy(float)
        if analysis == "inv":
            x = x * cfg.dose_factor
        out.append((c, x, y / y.max() if scaled else y))
    if cfg.reverse:
        out = [(levels[-1 - i], x, y) for i, (_, x, y) in enumerate(out)]
    return out


#: Rules for the data of the comparison: label and the arguments of :func:`curves`.
RULES = {"base rule": {}, "visible share 0.25": {"share": 0.25}, "visible share 0.75": {"share": 0.75},
         "without the 0.75 uM dose": {"top": 0.7}, "curves scaled by their maximum": {"scaled": True}, "0 to 20 uM CTAB": {"levels": RISING}}
RULES.update({f"without {c} uM CTAB": {"levels": tuple(v for v in LEVELS if v != c)} for c in LEVELS})


# ---------------------------------------------------------------- studies of the page
def constant_study(cfg=Config()):
    """Result A: the constant that Eq. 3 returns at the printed site density, against the printed one."""
    d8 = np.append(DOSES, 1.0)
    cases = {"seven doses, 10 g/L, printed density": {}, "with a 1 uM dose": {"doses": d8},
             "PET load 9 g/L": {"load": 9.0}, "PET load 11 g/L": {"load": 11.0},
             "density 0.6 nmol/g lower": {"dg": -0.6}, "density 0.9 nmol/g higher": {"dg": 0.9}}
    km, err = PRINTED["KM"]
    kl, el = PRINTED["KM_local"]
    tight, weak = {}, {}
    for name, kw in cases.items():
        kw = dict(kw)
        g = cfg.gamma + kw.pop("dg", 0.0)
        opt = {**kw, "relative": cfg.relative, "subtract": cfg.subtract}
        tight[name] = returned_constant(g, cfg.k_tight, **opt)
        weak[name] = returned_constant(g, cfg.kd, **opt)
    base = next(iter(cases))
    sites = cfg.gamma * 0.01
    half = cfg.kd + sites / 2
    away = {n: abs(v - km) / err for n, v in tight.items()}
    # the site density at which tight binding returns the printed constant plus two printed errors
    r = find_roots(lambda g: returned_constant(g, cfg.k_tight, relative=cfg.relative, subtract=cfg.subtract)
                   - km - 2 * err, 3.0, 40.0, n_scan=12, xtol=1e-9)
    if len(r["roots"]) != 1:
        raise RuntimeError(r["message"])
    flip = r["roots"][0]
    return {"tight": tight, "weak": weak, "away": away,
            "sites_nM": 1e3 * sites, "tight_nM": 1e3 * tight[base], "weak_nM": 1e3 * weak[base],
            "c1_max_errors": max(away.values()),
            "c2_errors": abs(weak[base] - km) / err,
            "local_tight": abs(tight[base] - kl) / el, "local_weak": abs(weak[base] - kl) / el,
            "flip_density": flip, "flip_above": flip / cfg.gamma - 1, "half_sites_nM": 500 * sites,
            "half_gap": abs(bound(half, sites, cfg.kd, cfg.subtract) / sites - 0.5),
            "bound_share_low": bound(DOSES[0], sites, cfg.kd, cfg.subtract) / DOSES[0]}


def printed_fit_study(rates, vmax, cfg=Config()):
    """Eq. S1 fitted to the digitised rates, all readable markers (share 0.25), against the printed constants."""
    f = fit("authors", curves(rates, share=0.25, cfg=cfg), cfg)
    v = vmax[(vmax.enzyme == "TfC") & (vmax.analysis == "inv")].set_index("CTAB_uM").Vmax_specific
    return {"fit": f, "c3_K0_nM": 1e3 * f.p[0], "c3_K0_errors": abs(f.p[0] - PRINTED["KM"][0]) / PRINTED["KM"][1],
            "c3_vmax_gap": max(abs(a / v[c] - 1) for a, c in zip(f.amplitude, LEVELS))}


def _profile(data, cfg):
    """Sum of squares of the law with sites N and K = K0 + s c, any of the three held fixed."""
    free = {"N": (0.15, 0.07, 0.3), "s": (1e-3, 2e-4, 5e-3), "K0": (3e-3, 3e-4, 2e-2)}

    def sse(**fixed):
        names = [k for k in free if k not in fixed]

        def shape(p, c, x, q):
            v = {**fixed, **dict(zip(names, p))}
            return bound(x, v["N"], max(v["K0"] + v["s"] * c, q.floor), q.subtract) / v["N"]
        starts = [tuple(free[k][i] for k in names) for i in range(3)]
        return fit((shape, starts), data, cfg).sse
    return sse


def law_study(rates, cfg=Config(), edges=True):
    """Result B: the balance with K = s c against the authors' law and the rivals, TfC inverse rates."""
    data = curves(rates, cfg=cfg)
    fits = {n: fit(n, data, cfg) for n in ("authors", "site, K = s c", "site, one K")}
    own, au = fits["site, K = s c"], fits["authors"]
    slope = 1e3 * own.p[1]
    out = {"fits": fits, "c4_ratio": au.sse / own.sse, "share_left": own.sse / au.sse,
           "density": 100 * own.p[0], "c5_gap": abs(100 * own.p[0] / PRINTED["TfC"][0] - 1),
           "slope": slope, "K20_nM": 20 * slope, "K60_nM": 60 * slope,
           "c6_ratio": fits["site, one K"].sse / own.sse}
    ratios, dens, slopes = {}, {}, {}
    for name, kw in RULES.items():
        d = curves(rates, cfg=cfg, **kw)
        a, b = fit("authors", d, cfg), fit("site, K = s c", d, cfg)
        ratios[name], dens[name], slopes[name] = a.sse / b.sse, 100 * b.p[0], 1e3 * b.p[1]
    with60 = [v for k, v in slopes.items() if k not in ("0 to 20 uM CTAB", "without 60 uM CTAB")]
    out.update(rule_ratio=ratios, rule_density=dens, rule_slope=slopes, c4_min_ratio=min(ratios.values()),
               K20_lo=20 * min(slopes.values()), K20_hi=20 * max(slopes.values()),
               K60_lo=60 * min(with60), K60_hi=60 * max(with60),
               share_left_scaled=1 / ratios["curves scaled by their maximum"])
    n, dof = own.n, own.n - len(data) - 3
    sse = _profile(data, cfg)
    crit = f_dist.ppf(0.95, 1, dof)
    ref = min(own.sse, sse(K0=0.0))

    def rise(**fixed):
        return (sse(**fixed) / ref - 1) * dof

    def edge(key, lo, hi):
        r = find_roots(lambda v: rise(**{key: v}) - crit, lo, hi, n_scan=14, xtol=1e-9)
        if len(r["roots"]) != 1 or r["failed"]:
            raise RuntimeError(f"{key}: {r['message']}")
        return r["roots"][0]
    N, s = own.p
    exact = replace(cfg, floor=1e-12)
    out.update(n=n, crit=crit, F_no_effect=rise(s=0.0), F_isotherm=rise(K0=cfg.kd),
               floor_effect=abs(own.sse / fit("site, K = s c", data, exact).sse - 1))
    # what Eq. S1 returns when the rates are exactly those of the fitted balance, at the seven doses
    made = [(c, DOSES * cfg.dose_factor, v * bound(DOSES * cfg.dose_factor, N, max(s * c, cfg.floor)) / N)
            for c, v in zip(LEVELS, own.amplitude)]
    echo = fit("authors", made, cfg)
    out.update(echo_K0=1e3 * echo.p[0], echo_slope=1e3 * echo.p[1], echo_K60=1e3 * (echo.p[0] + 60 * echo.p[1]))
    # joint 95 % region of the two constants of Eq. S1, fitted to all readable markers
    read = curves(rates, share=0.25, cfg=cfg)
    full = fit("authors", read, cfg)
    at = sum(np.sum(_residual(x / (echo.p[0] + echo.p[1] * c + x), y, cfg.relative)[0] ** 2) for c, x, y in read)
    free_dof = full.n - 2 - len(read)
    out.update(joint_F=(at / full.sse - 1) * free_dof / 2, joint_limit=f_dist.ppf(0.95, 2, free_dof))
    if not edges:
        return out
    out.update(K0_upper_nM=1e3 * edge("K0", 0.0, 0.02),
               density_lo=100 * edge("N", 0.7 * N, N), density_hi=100 * edge("N", N, 1.3 * N),
               slope_lo=1e3 * edge("s", 0.05 * s, s), slope_hi=1e3 * edge("s", s, 3 * s))
    return out


def rival_study(rates, cfg=Config()):
    """Sums of squares and constants of every law on all levels and on 0 to 20 uM CTAB."""
    sets = {"all": curves(rates, cfg=cfg), "rising": curves(rates, levels=RISING, cfg=cfg)}
    f = {k: {n: fit(n, d, cfg) for n in LAWS} for k, d in sets.items()}
    site, up = f["all"]["site, K = s c"].sse, f["rising"]["site, K = s c"].sse
    return {"fits": f, "tanh_ratio_all": f["all"]["tanh"].sse / site,
            "rising_ratio": f["rising"]["authors"].sse / up,
            "more_sites_rising": f["rising"]["site, K = 0, sites rise"].sse / up,
            "more_sites_all": f["all"]["site, K = 0, sites rise"].sse / site}


def buffer_study(rates, isotherm, cfg=Config()):
    """TfC without CTAB: misses of the rates with fixed constants, the isotherm refit, rate per enzyme."""
    (_, x, y), = curves(rates, levels=(0,), cfg=cfg)
    sites = cfg.gamma * 0.01

    def miss(shape):
        return float(np.sqrt(np.mean(_residual(shape, y, False)[0] ** 2)) / y.max())
    local = fit("one constant", [(0, x, y)], cfg)
    # the largest binding constant this curve alone allows (95 %), sites and maximal rate free
    alone = (lambda p, c, d, q: bound(d, p[0], p[1], cfg.subtract) / p[0],
             [(n, k) for n in (0.1, 0.15, 0.2) for k in (1e-3, 1e-2, 5e-2)])
    crit = f_dist.ppf(0.95, 1, x.size - 3) / (x.size - 3)
    best = fit(alone, [(0, x, y)], cfg).sse

    def over(k):
        fixed = (lambda p, c, d, q: bound(d, p[0], k, cfg.subtract) / p[0], [(0.05,), (0.1,), (0.15,)])
        return fit(fixed, [(0, x, y)], cfg).sse / best - 1 - crit
    top = find_roots(over, 1e-3, 0.3, n_scan=20, log=True, xtol=1e-9)["roots"]
    if len(top) != 1:
        raise RuntimeError(f"upper limit of K without CTAB: {len(top)} roots")
    t = isotherm[isotherm.enzyme == "TfC"]
    if not cfg.negative_free:
        t = t[t.E_free_uM > 1e-3]
    law = (lambda p, c, f, q: f / (p[0] + f), [(0.01,), (0.03,), (0.2,)])
    free, gam = t.E_free_uM.to_numpy(float), t.bound_nmol_per_g.to_numpy(float)
    iso = fit(law, [(0, free, gam)], cfg)
    r = _residual(free / (iso.p[0] + free), gam, False)[0]
    h = free / (iso.p[0] + free)
    jac = np.stack([h, -iso.amplitude[0] * free / (iso.p[0] + free) ** 2], axis=1)
    se = np.sqrt(np.diag(np.linalg.inv(jac.T @ jac)) * (r @ r) / (free.size - 2))
    lo, hi = cfg.enzyme_pair
    per = {}
    for c, a, b in curves(rates):
        q = dict(zip(a, b / a))
        if lo in q and hi in q:
            per[c] = q[hi] / q[lo]
    return {"miss_isotherm": miss(bound(x, sites, max(cfg.kd, cfg.floor)) / sites),
            "miss_tight": miss(bound(x, sites, cfg.floor) / sites),
            "miss_hyperbola": miss(x / (local.p[0] + x)), "K_alone_nM": 1e3 * top[0], "n_buffer": x.size,
            "iso_density": iso.amplitude[0], "iso_density_se": se[0], "iso_K_nM": 1e3 * iso.p[0],
            "iso_K_se": 1e3 * se[1], "per_enzyme": per, "per_enzyme_20": per[20], "per_enzyme_60": per[60]}


def _both_shape(cfg):
    """Shapes of the two series with one density (nmol/g), one K0 and one slope: tags inv and conv."""
    def shape(p, c, x, q):
        kind, ctab = c
        k = max(p[2] + p[1] * ctab, q.floor)
        dose, sites = (x, p[0] * 0.01) if kind == "inv" else (cfg.conv_dose, p[0] * x / 1000)
        return bound(dose, sites, k, q.subtract) / (sites if kind == "inv" else cfg.conv_dose)
    return shape


def both_study(rates, cfg=Config(), enzyme="TfC", levels=LEVELS):
    """Both series with three constants against the authors' Eqs. 3 and 5 with four; each curve scaled."""
    def series(kind, share):
        return [((kind, c), x, y) for c, x, y in curves(rates, enzyme, kind, levels, share=share, scaled=True, cfg=cfg)]
    inv, con = series("inv", 0.5), series("conv", 0.5)

    def hyper(p, c, x, q):
        i = 0 if c[0] == "inv" else 2
        return x / (p[i] + p[i + 1] * c[1] + x)
    def three_constants(p, c, x, q):
        # the paper's relation invKM = convKM Gmax: p = K0 and slope of invKM (uM), density (nmol/g)
        k = p[0] + p[1] * c[1]
        return x / ((k if c[0] == "inv" else 1000 * k / p[2]) + x)

    def both(data):
        one = fit((_both_shape(cfg), [(g, s, k) for g in (12, 18) for s in (5e-4, 2e-3) for k in (1e-3, 2e-2)]),
                  data, cfg)
        two = fit((hyper, [(0.07, s, q, r) for s in (2e-3, 6e-3) for q in (1.0, 4.0) for r in (0.1, 1.0)]),
                  data, cfg)
        return one, two

    def K_at(f, c):
        return 1e3 * (f.p[2] + c * f.p[1])
    one, two = both(inv + con)
    three = fit((three_constants, [(0.07, s, g) for s in (2e-3, 6e-3) for g in (5, 15, 30)]), inv + con, cfg)
    other = {tag: both(series("inv", share) + series("conv", share)) for tag, share in (("25", 0.25), ("75", 0.75))}

    def split(shape, f, part):
        return sum(np.sum(_residual(shape(f.p, c, x, cfg), y, cfg.relative)[0] ** 2) for c, x, y in part)
    return {"one": one, "two": two, "c7_ratio": one.sse / two.sse, "density_both": one.p[0],
            "c7_25": other["25"][0].sse / other["25"][1].sse, "c7_75": other["75"][0].sse / other["75"][1].sse,
            "c7_three": one.sse / three.sse, "K20_both_nM": K_at(one, 20), "K60_both_nM": K_at(one, 60),
            "K20_both_25": K_at(other["25"][0], 20), "K20_both_75": K_at(other["75"][0], 20),
            "conv_ratio": split(_both_shape(cfg), one, con) / split(hyper, two, con)}


def lcc_study(rates, cfg=Config()):
    """LCC: the constant of tight binding against the printed one, the fitted density, and the isotherm's rise.

    The fits of the site density use 0 to 10 uM CTAB (``lcc_density16``: 1 to 6 uM, the levels of the rise).
    """
    g, k = PRINTED[cfg.lcc]
    lo, hi = cfg.lcc_pair
    rise, miss = {}, {}
    for c, x, y in curves(rates, "LCC", "inv", (1, 2, 3, 6)):
        q = dict(zip(x, y))
        rise[c] = q[hi] / q[lo]
        r, _ = _residual(bound(x, g * 0.01, k) / (g * 0.01), y, False)
        miss[c] = np.sqrt(np.mean(r ** 2)) / y.max()
    km, err = PRINTED["KM_LCC"]
    tight = returned_constant(g, 0.0, relative=cfg.relative, subtract=cfg.subtract)
    wide = curves(rates, "LCC", "inv", (0, 1, 2, 3, 6, 10), cfg=cfg)
    own = fit("site, K = s c", wide, cfg)
    narrow = fit("site, K = s c", curves(rates, "LCC", "inv", (1, 2, 3, 6), cfg=cfg), cfg)
    return {"rise": rise, "miss": miss, "c8_isotherm_rise": bound(hi, g * 0.01, k) / bound(lo, g * 0.01, k),
            "c8_measured_rise": max(rise.values()), "miss_min": min(miss.values()), "miss_max": max(miss.values()),
            "lcc_tight_nM": 1e3 * tight, "lcc_errors": abs(tight - km) / err, "lcc_sites_nM": 10 * g,
            "lcc_density": 100 * own.p[0], "lcc_density16": 100 * narrow.p[0],
            "lcc_ratio": fit("authors", wide, cfg).sse / own.sse}


def conflict_study(rates, cfg=Config()):
    """Where the isotherm's K_D of TfC and the rates disagree: the straight line against a free K per level."""
    def per_level(data, fixed=None):
        free = [c for c, _, _ in data if fixed is None or c != 0]

        def shape(p, c, x, q):
            k = fixed if c not in free else p[1 + free.index(c)]
            return bound(x, p[0], max(k, q.floor), q.subtract) / p[0]
        starts = [(n,) + tuple(k * (1 + 0.2 * i) for i in range(len(free))) for n in (0.12, 0.17) for k in (2e-3, 3e-2)]
        return fit((shape, starts), data, cfg)

    data = curves(rates, cfg=cfg)
    any_k, at_kd = per_level(data), per_level(data, cfg.kd)
    dof = any_k.n - len(data) - any_k.p.size
    rest = curves(rates, levels=(0, 20, 40, 60), cfg=cfg)
    line, profile = fit("site, K = s c", rest, cfg), _profile(rest, cfg)
    rest_dof = line.n - len(rest) - 3
    return {"F_free": (at_kd.sse / any_k.sse - 1) * dof, "F_free_limit": f_dist.ppf(0.95, 1, dof),
            "free_K_low_max": 1e3 * max(any_k.p[1 + i] for i, (c, _, _) in enumerate(data) if 1 <= c <= 10),
            "F_without_low": (profile(K0=cfg.kd) / min(line.sse, profile(K0=0.0)) - 1) * rest_dof,
            "F_without_low_limit": f_dist.ppf(0.95, 1, rest_dof)}


def noise_study(rates, cfg=Config(), draws=40, seed=1):
    """Reading error of the digitised TfC rates: ranges over ``draws`` with ``cfg.noise`` added to every rate."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        t = rates.assign(rate=rates.rate + rng.normal(0.0, cfg.noise, len(rates)))
        d = curves(t, cfg=cfg)
        a, b = fit("authors", d, cfg), fit("site, K = s c", d, cfg)
        out.append((a.sse / b.sse, 100 * b.p[0], 2e4 * b.p[1]))
    lo, hi = np.min(out, axis=0), np.max(out, axis=0)
    return {"noise_ratio_lo": lo[0], "noise_ratio_hi": hi[0], "noise_density_lo": lo[1], "noise_density_hi": hi[1],
            "noise_K20_lo": lo[2], "noise_K20_hi": hi[2]}


def opening_range(law, both):
    """Lowest and highest binding constant at 20 uM CTAB (nM) over the data rules and the fits to both series."""
    k = [law["K20_lo"], law["K20_hi"], law["K20_nM"]] + [both[n] for n in ("K20_both_nM", "K20_both_25", "K20_both_75")]
    return {"K20_min": min(k), "K20_max": max(k)}


def load_study(cfg=Config()):
    """Result C: enzyme for 90 % coverage from the balance, against nine times the printed constant."""
    sites = cfg.gamma * cfg.load / 1000
    nine = 9 * PRINTED["KM"][0]
    d, d0 = dose_for_coverage(0.9, sites, cfg.kd), dose_for_coverage(0.9, sites, 0.0)
    return {"c9_ratio": d / nine, "c9_ratio_tight": d0 / nine, "dose90": d, "dose90_tight": d0, "nine": nine,
            "cover_gap": abs(bound(d, sites, cfg.kd, cfg.subtract) / sites - 0.9)}


def limit_study(cfg=Config(), tops=(1.0, 3.0, 6.0, 12.0, 24.0), excess=0.2):
    """Sites over affinity constant at which the fitted constant exceeds the affinity by ``excess``.

    The affinity constant is 1; the doses keep the spacing of the inverse series, with the highest at ``tops``.
    """
    out = {}
    for top in tops:
        x = DOSES / DOSES[-1] * top
        r = find_roots(lambda n: returned_constant(1000 * n, 1.0, load=1.0, doses=x, subtract=cfg.subtract)
                       - 1 - excess, 0.02, 3.0, n_scan=24, xtol=1e-9)
        if len(r["roots"]) != 1:
            raise RuntimeError(r["message"])
        out[top] = r["roots"][0]
    need = {t: (1 + excess) / n for t, n in out.items()}
    dose = {t: t / n for t, n in out.items()}
    return {"sites_over_K": out, "constant_over_sites": need, "dose_over_sites": dose,
            "limit_need": max(need.values()), "limit_dose_lo": min(dose.values()), "limit_dose_hi": max(dose.values())}


def newton_study(rates, own, cfg=Config()):
    """The two balances by newton against the closed form: printed constants, tight limit, fitted law."""
    cases = [(DOSES, cfg.gamma * 0.01, k) for k in (cfg.floor, 0.022, 0.26)]
    cases += [(x, own.p[0], max(own.p[1] * c, cfg.floor)) for c, x, _ in curves(rates)]
    gap = max(np.abs(solve_balance(x, n, k * cfg.newton_k) - bound(x, n, k)).max() / n for x, n, k in cases)
    f = balance_function(DOSES, 0.15, 0.022)

    def fun(u):
        g, j = f(u)
        return g, cfg.jac_factor * j
    state = np.stack([0.3 + DOSES / 0.15, 0.2 + 0.5 * DOSES], axis=-1)
    return {"newton_gap": gap, "jac_error": check_jacobian(fun, state)["max_rel_error"],
            "solves": sum(len(x) for x, _, _ in cases)}

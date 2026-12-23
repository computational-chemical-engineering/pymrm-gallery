"""Methanol to olefins in staged fluidised beds: kinetics and reactors of Bos, Tromp and Akse (1995).

Two routes to the same beds. The dose route averages the rate constants over the ages of the catalyst by
quadrature and solves the gas by collocation (NumPy only). The population balance solves the coke
distribution of every stage and the gas profiles in one Newton system on finite volumes (pymrm).

Units: time in h (``tc_min`` in min), pressure in bar, coke in wt% (kg per 100 kg catalyst). Gas fractions
``w`` are on the CH2 basis (kg CH2 per kg CH2 fed) in the order of ``SPECIES``, coke included.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import exp1
from pymrm import BlockLayout, ConvFluxTVD, NumJac, construct_div, newton, upwind, vanleer
from pymrm.checks import check_jacobian, find_roots, observed_orders

SPECIES = ("MeOH", "CH4", "C2=", "C3=", "C3", "C4", "C5", "coke")
# Table 2 (p. 3812): k0 in 1/(h bar), reactions 8 and 12 in 1/(h bar2); alpha in 1/wt%
K0 = (12.4, 149.5, 297.2, 33.3, 103.8, 34.2, 30.0, 31.8, 0.26, 0.04, 0.31, 260.0)
ALPHA = (0.21, 0.17, 0.227, 0.292, 0.23, 0.35, 0.3, 0.12, 0.3, 0.3, 0.35, 0.12)
TIMES = (1.0, 5.0, 15.0, 30.0, 60.0)   # min, the markers of Fig. 6
FEED = np.array([1.0, 0, 0, 0, 0, 0, 0, 0])

# species by reaction: 1-7 from methanol, 8-11 from propene, 12 from the C4 lump (Fig. 2)
STOICH = np.zeros((8, 12))
for _i, (_a, _b) in enumerate([(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7),
                               (3, 2), (3, 4), (3, 7), (3, 5), (5, 2)]):
    STOICH[_a, _i], STOICH[_b, _i] = -1.0, 1.0


@dataclass(frozen=True)
class Kinetics:
    """Rate constants, deactivation constants and the coke law.

    Parameters
    ----------
    k0, alpha : tuple of float
        Table 2 of the paper. The closed forms need ``alpha[9] == alpha[6]``.
    f : float
        kg CH2 per kg methanol, 14/32, in the coke balance of a particle.
    cap : float or None
        Coke ceiling, wt%: a particle at the ceiling makes no more coke, neither from
        methanol nor from propene, and keeps its other rates.
    """

    k0: tuple = K0
    alpha: tuple = ALPHA
    f: float = 14 / 32
    cap: float | None = None

    def __post_init__(self):
        if self.alpha[9] != self.alpha[6]:
            raise ValueError("the closed forms need alpha_10 = alpha_7")
        object.__setattr__(self, "k", np.array(self.k0, float))
        object.__setattr__(self, "a", np.array(self.alpha, float))

    def changed(self, k=None, alpha=None, **kw):
        """Copy with constants replaced by reaction number, e.g. ``changed(k={7: 46.3})``.

        A new alpha_7 is given to reaction 10 as well.
        """
        k0, a0 = list(self.k0), list(self.alpha)
        for i, v in (k or {}).items():
            k0[i - 1] = v
        for i, v in (alpha or {}).items():
            a0[i - 1] = v
            if i == 7:
                a0[9] = v
        return replace(self, k0=tuple(k0), alpha=tuple(a0), **kw)


def rates(w, k, p_in):
    """Rates of the 12 reactions, 1/h (Eqs. 1, 9 and 17-21 with partial pressures ``w * p_in``).

    Parameters
    ----------
    w : ndarray, shape (..., 8)
    k : ndarray, shape (..., 12)
        Rate constants at the local coke content.
    p_in : float
        Methanol partial pressure at the inlet, P* of Eq. 10, bar.
    """
    m, p, b = w[..., 0:1] * p_in, w[..., 3:4] * p_in, w[..., 5:6] * p_in
    return np.concatenate([k[..., :7] * m, k[..., 7:8] * p * m, k[..., 8:11] * p, k[..., 11:12] * b * m], axis=-1)


# ---------------------------------------------------------------- gas in plug flow, constant k

def _collocation(n):
    """Gauss-Legendre points on [0, 1], weights, and the matrix of integrals from 0 to each point."""
    x, w = np.polynomial.legendre.leggauss(n)
    leg = np.polynomial.legendre.legvander(x, n)
    integral = np.empty((n, n))                      # int_-1^x P_j = (P_{j+1} - P_{j-1}) / (2 j + 1)
    integral[:, 0] = x + 1
    for j in range(1, n):
        integral[:, j] = (leg[:, j + 1] - leg[:, j - 1]) / (2 * j + 1)
    return (x + 1) / 2, w / 2, integral @ np.linalg.inv(leg[:, :n]) / 2


_X, _W, _A = _collocation(24)
_EYE = np.eye(24)


def plug_flow(w0, k, p_in, tau):
    """Gas through catalyst with constant ``k`` over the contact time ``tau`` (h, kg cat h/kg MeOH).

    Methanol is an exponential; propene and the C4 lump solve linear equations by collocation at
    24 Gauss points; the rest are integrals.

    Returns
    -------
    w1, m_mean, p_mean : ndarray, float, float
        Outlet fractions and the contact-time means of methanol and propene.
    """
    q = k[:7].sum() * p_in * tau
    m = w0[0] * np.exp(-q * _X)
    t, mp = tau * p_in, m * p_in
    loss = k[7] * mp + k[8] + k[9] + k[10]
    p = np.linalg.solve(_EYE + t * _A * loss, w0[3] + t * (_A @ (k[2] * m)))
    b = np.linalg.solve(_EYE + t * _A * (k[11] * mp), w0[5] + t * (_A @ (k[4] * m + k[10] * p)))
    m_mean, p_mean = w0[0] * -np.expm1(-q) / q, _W @ p
    r = np.concatenate([k[:7] * m_mean, [k[7] * (_W @ (p * mp))], k[8:11] * p_mean, [k[11] * (_W @ (b * mp))]]) * t
    w1 = w0 + STOICH @ r
    w1[0] = w0[0] * np.exp(-q)
    return w1, m_mean, p_mean


# ---------------------------------------------------------------- averages over the catalyst

_XG, _WG = np.polynomial.legendre.leggauss(72)
_XT, _WT = np.polynomial.legendre.leggauss(10)


def _age_average(kin, x, order=0):
    """Averages over ages s = t/tau with density exp(-s) (order 0) or s exp(-s) (order 1).

    ``x = 100 f alpha_7 P* (k7 <m> + k10 <p>) tau`` is the mean dose, so c = ln(1 + x s)/alpha_7 (Eq. 34).
    Integrated in v = ln(1 + x s), that is in the coke content itself.

    Returns
    -------
    ndarray, shape (13,)
        <exp(-alpha_i c)> for the 12 reactions and the mean coke content.
    """
    a7 = kin.a[6]
    top = np.log1p(48.0 * x)
    capped = kin.cap is not None and a7 * kin.cap < top
    if capped:
        top = a7 * kin.cap
    v = top * (_XG + 1) / 2
    s = np.expm1(v) / x
    g = _WG * top / 2 * np.exp(v - s) / x
    if order:
        g = g * s
    out = np.empty(13)
    out[:12] = np.exp(-np.outer(kin.a / a7, v)) @ g
    out[12] = v @ g / a7
    if capped:                                       # share of the catalyst at the ceiling
        s = np.expm1(top) / x
        share = np.exp(-s) * (1 + s if order else 1.0)
        rest = np.exp(-kin.a * kin.cap)
        rest[[6, 9]] = 0.0
        out[:12] += share * rest
        out[12] += share * kin.cap
    return out


def _two_doses(kin, x1, x2):
    """Averages over the sum of two exponential doses with means ``x1`` and ``x2``.

    The density is hypoexponential, so the average is (x1 M(x1) - x2 M(x2))/(x1 - x2) with M the
    one-stage average; close to x1 = x2 the same quotient is integrated from its derivative.
    """
    if abs(x1 / x2 - 1) > 0.2:
        return (x1 * _age_average(kin, x1) - x2 * _age_average(kin, x2)) / (x1 - x2)
    if x1 == x2:
        return _age_average(kin, x1, 1)
    return sum(w / 2 * _age_average(kin, x2 + (z + 1) / 2 * (x1 - x2), 1) for z, w in zip(_XT, _WT))


# ---------------------------------------------------------------- beds, dose route

def _result(kin, w, tau, coke_bed, coke_out, tc, **kw):
    z = 1 - w[0]
    return dict(E=100 * w[2] / z, Pr=100 * w[3] / z, C4=100 * w[5] / z, ratio=w[2] / w[3], tau=tau, cbed=coke_bed,
                cex=coke_out, balance=(tau / tc * coke_out / 100) / (kin.f * w[7]), w=w, **kw)


def paper_bed(kin, mode, tc_min, p_in=1.7, conv=0.99, weight2=0.5):
    """Beds with one set of averaged constants and the log-mean methanol pressure (Eqs. 32-38).

    Parameters
    ----------
    mode : {'eq37', 'eq38', 'avg'}
        One stage; two equal stages with the ages of the catalyst that leaves stage 2 (Eq. 38);
        both stages counted with their own ages.
    tc_min : float
        TOTAL solids residence time, min; Eq. 38 is used with half of it per stage.
    weight2 : float
        Share of stage 2 in the average of ``mode='avg'``.
    """
    tc, nl = tc_min / 60, -np.log(1 - conv)
    x = 100 * kin.f * kin.a[6] * kin.k[6] * conv / nl * p_in * tc
    if mode == "eq37":
        bed = out = _age_average(kin, x)
    else:
        bed = out = _age_average(kin, x / 2, 1)
        if mode == "avg":
            bed = (1 - weight2) * _age_average(kin, x / 2) + weight2 * out
        elif mode != "eq38":
            raise ValueError(mode)
    k = kin.k * bed[:12]
    tau = nl / (k[:7].sum() * p_in)
    return _result(kin, plug_flow(FEED, k, p_in, tau)[0], tau, bed[12], out[12], tc)


def _split_contact_time(s, share, conv):
    """tau with sum(share exp(-s tau)) = 1 - conv; Newton from the left on a convex function."""
    tau = -np.log(1 - conv) / s.max()
    for _ in range(60):
        e = share * np.exp(-s * tau)
        step = np.log(e.sum() / (1 - conv)) * e.sum() / (s @ e)
        tau += step
        if abs(step) < 1e-15 * tau:
            return tau
    raise RuntimeError("contact time of the split bed not found")


def closed_bed(kin, path, tc_min, p_in=1.7, conv=0.99, phi=0.5, split=0.5):
    """Beds whose coke balance closes: each stage cokes at its own mean gas composition.

    Parameters
    ----------
    path : {'one', 'counter', 'co', 'split'}
        One stage; gas to stage 2 first (older catalyst); gas to stage 1 first (fresh catalyst);
        gas divided over the two stages.
    phi : float
        Share of the catalyst in stage 1.
    split : float
        Share of the gas to stage 1, for ``path='split'``.
    """
    tc, nl = tc_min / 60, -np.log(1 - conv)
    part = np.array([1.0]) if path == "one" else np.array([phi, 1 - phi])
    gas_share = np.array([split, 1 - split])
    dose = 100 * kin.f * kin.a[6] * p_in * tc * part
    order = [1, 0] if path == "counter" else range(len(part))

    def pas(lg):
        """One pass: stage dose rates -> constants -> gas -> new stage dose rates."""
        x = np.exp(lg) * dose
        avg = [_age_average(kin, x[0])]
        if len(part) == 2:
            avg.append(_two_doses(kin, x[0], x[1]))
        k = [kin.k * q[:12] for q in avg]
        s = np.array([q[:7].sum() for q in k]) * p_in * part
        g = np.empty(len(part))
        if path == "split":
            tau = _split_contact_time(s / gas_share, gas_share, conv)
            w = np.zeros(8)
            for j in (0, 1):
                wj, m, p = plug_flow(FEED, k[j], p_in, tau * part[j] / gas_share[j])
                w, g[j] = w + gas_share[j] * wj, kin.k[6] * m + kin.k[9] * p
            between = np.nan
        else:
            tau, w, between = nl / s.sum(), FEED, np.nan
            for i, j in enumerate(order):
                w, m, p = plug_flow(w, k[j], p_in, tau * part[j])
                g[j] = kin.k[6] * m + kin.k[9] * p
                between = w[0] if i == 0 else between
        return np.log(g), w, tau, avg, between, x

    lm = np.log(kin.k[6] * conv / nl)
    offsets = {"one": (0.0,), "counter": (-1.5, 0.5), "co": (0.5, -1.5), "split": (0.0, 0.2)}[path]
    lg = lm + np.array(offsets)
    for _ in range(60):
        r = pas(lg)[0] - lg
        if np.abs(r).max() < 3e-13:
            break
        h = 1e-5
        jac = np.array([(pas(lg + h * e)[0] - pas(lg - h * e)[0]) / (2 * h) - e for e in np.eye(len(lg))]).T
        step = np.linalg.solve(jac, -r)
        lg = lg + step * min(1.0, 1.0 / np.abs(step).max())
    else:
        if np.abs(r).max() > 1e-10:
            raise RuntimeError(f"closed bed {path}, {tc_min} min: residual {np.abs(r).max():.1e}")
    _, w, tau, avg, between, x = pas(lg)
    coke = np.array([q[12] for q in avg])
    return _result(kin, w, tau, float(part @ coke), coke[-1], tc, stage_coke=coke, between=between, dose=x,
                   growth=100 * kin.f * p_in * np.exp(lg))


def one_rate_bed(kin, tc_min, p_in=1.7, conv=0.99):
    """Two equal stages that coke at one rate, the gas meeting the older catalyst first.

    Stage 1 has the ages of Eq. 37 and stage 2 those of Eq. 38 (half of the total time per stage), both
    cokes at the log-mean methanol pressure of the bed, and each stage has its own averaged constants.
    """
    tc, nl = tc_min / 60, -np.log(1 - conv)
    x = 100 * kin.f * kin.a[6] * kin.k[6] * conv / nl * p_in * tc / 2
    avg = [_age_average(kin, x), _age_average(kin, x, 1)]
    k = [kin.k * q[:12] for q in avg]
    tau = nl / (sum(q[:7].sum() for q in k) * p_in / 2)
    w = FEED
    for j in (1, 0):
        w = plug_flow(w, k[j], p_in, tau / 2)[0]
    return _result(kin, w, tau, (avg[0][12] + avg[1][12]) / 2, avg[1][12], tc)


def bed(kin, mode, tc_min, **kw):
    """``paper_bed`` for 'eq37', 'eq38', 'avg'; ``closed_bed`` for 'one', 'counter', 'co', 'split'.

    'one_rate' is ``one_rate_bed``; 'eq38_mean' is Eq. 38 with the coke content averaged over both stages.
    """
    if mode == "one_rate":
        return one_rate_bed(kin, tc_min, **kw)
    if mode == "eq38_mean":
        d = paper_bed(kin, "eq38", tc_min, **kw)
        d["cbed"] = paper_bed(kin, "avg", tc_min, **kw)["cbed"]
        return d
    return (paper_bed if mode in ("eq37", "eq38", "avg") else closed_bed)(kin, mode, tc_min, **kw)


def reference_mode(mode):
    """One-stage bed that a two-stage bed is compared with: Eq. 37, or the closed single stage."""
    return "eq37" if mode in ("eq38", "avg") else "one"


def single_root(f, lo, hi, n_scan=24, log=True, xtol=1e-12):
    """The one root of ``f`` on [lo, hi]; raises unless the scan finds exactly one."""
    r = find_roots(f, lo, hi, n_scan=n_scan, log=log, xtol=xtol)
    if len(r["roots"]) != 1 or r["failed"]:
        raise RuntimeError(r["message"])
    return r["roots"][0]


@lru_cache(maxsize=None)
def bed_at(kin, mode, key, value, lo=0.03, hi=3000.0, **kw):
    """The bed of ``mode`` whose ``key`` ('cbed', 'cex', 'tau') equals ``value``; adds ``tc_min``."""
    x = single_root(lambda u: bed(kin, mode, np.exp(u), **kw)[key] / value - 1, np.log(lo), np.log(hi), 16, False, 1e-13)
    return dict(bed(kin, mode, np.exp(x), **kw), tc_min=float(np.exp(x)))


def gain_equal_time(kin, mode, tc_min, **kw):
    """Ethene selectivity over one stage at equal total solids residence time, points."""
    return bed(kin, mode, tc_min, **kw)["E"] - bed(kin, reference_mode(mode), tc_min, **kw)["E"]


def gain_equal(kin, mode, tc_min, key, **kw):
    """Ethene gain over the one-stage bed with equal ``key``, and that bed's residence time, min."""
    d = bed(kin, mode, tc_min, **kw)
    r = bed_at(kin, reference_mode(mode), key, d[key], **kw)
    return d["E"] - r["E"], r["tc_min"]


def gain_at_coke(kin, mode, coke, reference=None, **kw):
    """Ethene gain and contact-time ratio at a given mean coke content of the bed.

    For Eq. 38 the bed has one coke distribution, so its mean coke is that of the leaving catalyst.
    """
    d = bed_at(kin, mode, "cbed", coke, **kw)
    r = bed_at(kin, reference or reference_mode(mode), "cbed", coke, **kw)
    return d["E"] - r["E"], d["tau"] / r["tau"]


def maximum(f, lo, hi, n_scan=17, xtol=1e-7, interior=True):
    """Interior maximum of ``f`` in ln(x): scan, one sign change of the differences, bounded search.

    Raises when the scan shows anything but one interior maximum; ``interior=False`` then returns the
    largest scanned value (for the break table, where a defect can remove the maximum).
    """
    u = np.linspace(np.log(lo), np.log(hi), n_scan)
    v = np.array([f(np.exp(q)) for q in u])
    turns = np.flatnonzero(np.diff(np.sign(np.diff(v))))
    if not interior and (len(turns) != 1 or v[turns[0] + 1] < v[turns[0]]):
        return float(v.max()), float(np.exp(u[v.argmax()]))
    if len(turns) != 1 or v[turns[0] + 1] < v[turns[0]]:
        raise RuntimeError(f"{len(turns)} turning points in the scan")
    i = turns[0] + 1
    o = minimize_scalar(lambda q: -f(np.exp(q)), bounds=(u[i - 1], u[i + 1]), method="bounded", options={"xatol": xtol})
    return float(-o.fun), float(np.exp(o.x))


def share_below(kin, d, coke):
    """Share of the catalyst below ``coke`` (wt%) in each stage of a bed of ``closed_bed``."""
    y, x = np.expm1(kin.a[6] * coke), d["dose"]
    one = -np.expm1(-y / x[0])
    if len(x) == 1:
        return np.array([one])
    return np.array([one, 1 - (x[0] * np.exp(-y / x[0]) - x[1] * np.exp(-y / x[1])) / (x[0] - x[1])])


def coke_density(kin, d, c):
    """Density over the coke content, 1/wt%, in each stage of a bed of ``closed_bed``."""
    y, x = np.expm1(kin.a[6] * c), d["dose"]
    dy = kin.a[6] * np.exp(kin.a[6] * c)
    one = np.exp(-y / x[0]) / x[0] * dy
    if len(x) == 1:
        return np.array([one])
    return np.array([one, (np.exp(-y / x[0]) - np.exp(-y / x[1])) / (x[0] - x[1]) * dy])


def mean_deactivation(kin, tc_min, p_in=1.7, conv=0.99, stage_time_factor=0.5):
    """<exp(-alpha_7 c)> of stage 1 and of stage 2 of two equal stages, by the exponential integral.

    Uses the log-mean methanol pressure and coke from methanol only. ``stage_time_factor`` is the
    residence time per stage over the total.
    """
    x = 100 * kin.f * kin.a[6] * kin.k[6] * p_in * conv / -np.log(1 - conv) * tc_min / 60 * stage_time_factor
    e1 = np.exp(1 / x) * exp1(1 / x) / x
    return e1, (1 - e1) / x


def coke_ratio_closed(kin, tc_min, **kw):
    """Coke leaving over coke made in Eq. 38, coke from methanol only: (e1 + e2)/(2 e2)."""
    e1, e2 = mean_deactivation(kin, tc_min, **kw)
    return (e1 + e2) / (2 * e2)


def coke_ratio_quadrature(kin, tc_min, p_in=1.7, conv=0.99):
    """The same ratio from the coke contents: mean coke leaving over the rate of coking times time."""
    x = 100 * kin.f * kin.a[6] * kin.k[6] * p_in * conv / -np.log(1 - conv) * tc_min / 60
    q = _age_average(kin, x / 2, 1)
    return q[12] * kin.a[6] / (x * q[6])


def primary_ethene(kin, d):
    """Ethene selectivity from the exit coke distribution alone, reactions 1 to 7 only (an identity)."""
    x, a7 = d["dose"], kin.a[6]
    c, wg = _XG, _WG
    top = np.log1p(60 * x.sum()) / a7
    c, wg = top * (c + 1) / 2, wg * top / 2
    n = coke_density(kin, d, c)[-1] * wg
    made = [kin.k[i] / kin.k[6] * n @ (c if i == 6 else np.expm1((a7 - kin.a[i]) * c) / (a7 - kin.a[i])) for i in range(7)]
    return 100 * made[1] / sum(made)


# ---------------------------------------------------------------- pulse reactor, riser, limits

def pulse_selectivities(kin, coke, taus, p_in):
    """Table 1: selectivities without coke (percent, CH4 to C5) and conversion at constant coke."""
    k = kin.k * np.exp(-kin.a * coke)
    s = solve_ivp(lambda t, w: STOICH @ rates(w, k, p_in), (0, max(taus)), FEED, method="LSODA",
                  t_eval=sorted(taus), rtol=1e-10, atol=1e-13)
    if not s.success:
        raise RuntimeError(s.message)
    w = s.y.T
    return 100 * w[:, 1:7] / (1 - w[:, :1] - w[:, 7:]), 100 * (1 - w[:, 0])


def riser(kin, coke_in, p_in=1.7, catoil=30.0, conv=0.99):
    """Riser of Fig. 5: gas and catalyst in co-current plug flow (Eqs. 9 and 23)."""
    def rhs(_, y):
        r = rates(y[:8], kin.k * np.exp(-kin.a * y[8]), p_in)
        return np.append(STOICH @ r, 100 * kin.f / catoil * (r[6] + r[9]))

    def done(_, y):
        return y[0] - (1 - conv)
    done.terminal = True
    s = solve_ivp(rhs, (0, 20), np.append(FEED, coke_in), method="DOP853", rtol=1e-11, atol=1e-13, events=done)
    if s.status != 1:
        raise RuntimeError("riser: conversion not reached")
    w, z = s.y_events[0][0], 1 - s.y_events[0][0][0]
    return dict(E=100 * w[2] / z, Pr=100 * w[3] / z, C4=100 * w[5] / z, tau=s.t_events[0][0], cex=w[8], coke_made=w[7])


def countercurrent_limit(kin, tc_min, p_in=1.7, conv=0.99):
    """Infinitely many countercurrent stages: solids in plug flow against the gas.

    Integrated in x = ln(methanol) from the gas outlet (fresh catalyst) to the gas inlet; the coke
    made from propene is taken from the last sweep until the profile repeats.
    """
    x0, tc, opt = np.log(1 - conv), tc_min / 60, dict(method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)

    def propene(x):
        return 0.0

    def solids(log_tau, prop):
        tau = np.exp(log_tau)

        def rhs(x, y):                               # y = coke, share of the catalyst passed
            k = kin.k * np.exp(-kin.a * y[0])
            dz = 1 / (tau * p_in * k[:7].sum())
            return [100 * kin.f * p_in * tc * dz * (k[6] * np.exp(x) + k[9] * prop(x)), dz]
        return solve_ivp(rhs, (x0, 0.0), [0.0, 0.0], **opt)

    old = None
    for _ in range(30):
        lt = single_root(lambda q: solids(q, propene).y[1, -1] - 1, np.log(3e-3), np.log(0.5), 6, False, 1e-14)
        c = solids(lt, propene).sol

        def gas(x, w):
            k = kin.k * np.exp(-kin.a * c(x)[0])
            y = w.copy()
            y[0] = np.exp(x)
            return -(STOICH @ rates(y, k, p_in)) / (p_in * k[:7].sum())
        g = solve_ivp(gas, (0.0, x0), FEED, **opt)
        sol, w = g.sol, g.y[:, -1]
        if old is not None and np.abs(w - old).max() < 1e-12:
            break
        old = w

        def propene(x, sol=sol):
            return sol(x)[3]
    else:
        raise RuntimeError("countercurrent limit: sweeps do not converge")
    w[0] = 1 - conv
    return _result(kin, w, float(np.exp(lt)), np.nan, c(0.0)[0], tc)


def fixed_bed_front(kin, factor, level=10.0, p_in=0.6, t_end=2.0, n_tau=1600, panels=8, n_t=12):
    """Fixed bed of contact time 1 h after ``t_end``: place of the ``level`` wt% front and outlet ethene.

    Gauss points in time (panels graded towards t = 0), Runge-Kutta 4 along the bed; the dose at each
    point and time is the integral of the coking rate per unit activity. ``factor`` replaces 14/32.
    """
    x, wt, a = _collocation(n_t)
    edges = t_end * np.linspace(0, 1, panels + 1) ** 2
    h = np.diff(edges)
    q = np.zeros((panels * n_t, panels * n_t))
    for i in range(panels):
        for j in range(i + 1):
            q[i * n_t:(i + 1) * n_t, j * n_t:(j + 1) * n_t] = h[i] * a if i == j else h[j] * wt
    end = (h[:, None] * wt).ravel()
    a7, scale = kin.a[6], 100 * factor * kin.a[6] * p_in

    def coking(w):
        return kin.k[6] * w[:, 0] + kin.k[9] * w[:, 3]

    def rhs(w):
        c = np.log1p(scale * (q @ coking(w))) / a7
        return rates(w, kin.k * np.exp(-np.outer(c, kin.a)), p_in) @ STOICH.T
    w, dz, coke = np.tile(FEED, (len(end), 1)), 1 / n_tau, []
    for _ in range(n_tau):
        coke.append(np.log1p(scale * (end @ coking(w))) / a7)
        k1 = rhs(w)
        k2 = rhs(w + dz / 2 * k1)
        k3 = rhs(w + dz / 2 * k2)
        w = w + dz / 6 * (k1 + 2 * k2 + 2 * k3 + rhs(w + dz * k3))
    spline = CubicSpline(np.arange(n_tau) * dz, coke)
    front = single_root(lambda z: float(spline(z)) - level, 0.0, 1 - dz, 64, False, 1e-14)
    last = np.arange(len(end) - n_t, len(end))        # extrapolate the last panel to t_end
    leg = np.polynomial.legendre.legvander(2 * x - 1, n_t - 1)
    return front, float(np.linalg.solve(leg, w[last, 2]).sum())


# ---------------------------------------------------------------- beds, population balance (pymrm)

class StagedBed:
    """Population balance over the coke content in every stage, coupled to the gas profiles.

    Catalyst of stage j has the density n_j(c), 1/wt%:

        d(v_j n_j)/dc = (n_{j-1} - n_j)/t_j,   v_j = 100 f g_j exp(-alpha_7 c),

    with fresh catalyst entering stage 1 at c = 0. The gas passes the stages in plug flow,
    dw/dz = tau* S r(w; <k>_j), with z the share of the catalyst passed. Unknowns: n, w, the averages
    <exp(-alpha_i c)> per stage, the dose rates g_j and ln(tau*). The average that drives coking is taken
    from the face fluxes, so that coke leaving = coke made on every grid.

    Parameters
    ----------
    kin : Kinetics
        Without a coke ceiling.
    tc_min : float
        Total solids residence time, min.
    parts : tuple of float
        Share of the catalyst per stage, stage 1 receiving the fresh catalyst.
    order : {'counter', 'co'}
        Gas to the last stage first, or to the first.
    n_coke : int
        Cells on 0 to ``c_max``; the gas has half as many per stage.
    limiter : callable
        TVD limiter of both convection operators.
    flux_average : bool
        False takes the coking average from cell sums, which opens the discrete coke balance.
    """

    def __init__(self, kin, tc_min, parts=(0.5, 0.5), order="counter", p_in=1.7, conv=0.99, n_coke=400, c_max=30.0,
                 limiter=vanleer, flux_average=True):
        if kin.cap is not None:
            raise ValueError("the population balance has no coke ceiling; use closed_bed")
        self.kin, self.p_in, self.conv, self.flux_average = kin, p_in, conv, flux_average
        self.limiter = limiter
        self.args = dict(tc_min=tc_min, parts=parts, order=order, p_in=p_in, conv=conv, n_coke=n_coke, c_max=c_max,
                         flux_average=flux_average)
        self.parts, self.tc = np.array(parts), tc_min / 60
        self.n_st, self.nc = len(parts), n_coke
        self.t = self.tc * self.parts
        nz = n_coke // 2
        met = np.arange(self.n_st)[::-1] if order == "counter" else np.arange(self.n_st)
        self.stage = np.repeat(met, nz)                        # stage of each gas cell
        self.dz = self.parts[self.stage] / nz
        self.nw = self.n_st * nz
        c_f = np.linspace(0, c_max, n_coke + 1)
        self.c, self.dc = (c_f[1:] + c_f[:-1]) / 2, c_max / n_coke
        z_f = np.append(0, np.cumsum(self.dz))
        self.z = (z_f[1:] + z_f[:-1]) / 2
        self.lay = BlockLayout({"n": (n_coke, self.n_st), "w": (self.nw, 8), "k": (self.n_st, 12), "g": (self.n_st, 1),
                                "T": (1, 1)}, axis=None)
        # n = 0 on the face c = 0 (the feed is a source in the first cell); outflow at c_max, where n vanishes
        zero = {"a": 0, "b": 1, "d": 0}
        self.flux_n = ConvFluxTVD((n_coke, self.n_st), c_f, bc=(zero, {"outflow": True}), tvd_limiter=limiter, axis=0)
        # w = feed at the gas inlet, outflow at the outlet
        inlet = {"a": 0, "b": 1, "d": FEED[None, :]}
        self.flux_w = ConvFluxTVD((self.nw, 8), z_f, bc=(inlet, {"outflow": True}), tvd_limiter=limiter, axis=0)
        self.div_n = construct_div((n_coke, self.n_st), c_f, nu=0, axis=0)      # nu = 0: Cartesian
        self.div_w = construct_div((self.nw, 8), z_f, nu=0, axis=0)
        self.numjac = NumJac((self.nw, 8))
        self.speed = 100 * kin.f * np.exp(-kin.a[6] * c_f)     # v_j / g_j on the faces
        self.speed[0] = 0.0
        self.cell_avg = np.exp(-np.outer(kin.a, self.c)) * self.dc
        self.feed = np.zeros((n_coke, self.n_st))
        self.feed[0, 0] = 1 / (self.t[0] * self.dc)
        st = np.arange(self.n_st)
        flow = np.diag(1 / self.t)
        flow[st[1:], st[:-1]] = -1 / self.t[1:]
        self.jac_flow = sp.kron(sp.eye_array(n_coke, format="csc"), sp.csc_array(flow), format="csc")
        dose = np.zeros((self.n_st, self.nw, 8))                # g_j = sum(dose_j * w)
        for j in st:
            here = self.stage == j
            dose[j, here, 0] = p_in * kin.k[6] * self.dz[here] / self.parts[j]
            dose[j, here, 3] = p_in * kin.k[9] * self.dz[here] / self.parts[j]
        self.dose = dose.reshape(self.n_st, -1)
        # constant maps for the Jacobian: stage -> coke faces, stage -> gas cells, rates -> species, outlet methanol
        self.stage_to_faces = sp.kron(np.ones((n_coke + 1, 1)), sp.eye_array(self.n_st), format="csc")
        self.stage_to_cells = sp.kron((self.stage[:, None] == st).astype(float), sp.eye_array(12), format="csc")
        self.stoich_cells = sp.kron(sp.eye_array(self.nw), STOICH, format="csc")
        outlet = np.zeros((1, 8 * (self.nw + 1)))
        outlet[0, -8] = 1.0
        self.pick_outlet = sp.csc_array(outlet)

    def _solids(self, n, g):
        """Residual of the population balance, averages per stage, and their Jacobian blocks."""
        nc, ns, st = self.nc, self.n_st, np.arange(self.n_st)
        flux, jac = self.flux_n(n, self.speed[:, None] * g)
        flux = flux.reshape(nc + 1, ns)
        res = (self.div_n @ flux.ravel()).reshape(nc, ns) + (self.jac_flow @ n.ravel()).reshape(nc, ns) - self.feed
        per_g = sp.diags_array((flux / g).ravel()) @ self.stage_to_faces
        avg = (self.cell_avg @ n).T
        d_n, d_g = np.zeros((ns, 12, nc, ns)), np.zeros((ns, 12, ns))
        d_n[st, :, :, st] = self.cell_avg
        if self.flux_average:
            # a particle crosses each cell in dc; one that enters at c = 0 has half a cell to the first centre
            cross = np.append(0.0, np.full(nc, self.dc))
            start = np.zeros(ns)
            start[0] = self.dc / 2 / self.t[0]
            scale = 100 * self.kin.f * g
            value = (cross @ flux + start) / scale
            d_flux = (sp.csc_array(np.kron(cross, np.eye(ns))) @ jac).toarray().reshape(ns, nc, ns)
            for i in (6, 9):
                avg[:, i] = value
                d_n[:, i] = d_flux / scale[:, None, None]
                d_g[st, i, st] = -start / (scale * g)
        blocks = [(self.div_n @ jac + self.jac_flow, "n", "n"), (self.div_n @ per_g, "n", "g"),
                  (sp.csc_array(-d_n.reshape(12 * ns, -1)), "k", "n"), (sp.csc_array(-d_g.reshape(-1, ns)), "k", "g"),
                  (sp.eye_array(12 * ns, format="csc"), "k", "k")]
        return res, avg, blocks

    def _gas(self, w, avg, tau):
        """Residual of the gas balances, face values, and their Jacobian blocks."""
        k = self.kin.k * avg[self.stage]
        src, jac_src = self.numjac(lambda y: rates(y, k, self.p_in) @ STOICH.T, w)
        flux, jac = self.flux_w(w, 1.0)
        res = (self.div_w @ flux.ravel()).reshape(-1, 8) - tau * src
        unit = rates(w, np.broadcast_to(self.kin.k, (self.nw, 12)), self.p_in)     # rate per unit average
        by_avg = self.stoich_cells @ sp.diags_array(-tau * unit.ravel()) @ self.stage_to_cells
        blocks = [(self.div_w @ jac - tau * jac_src, "w", "w"), (by_avg, "w", "k"),
                  (sp.csc_array(-tau * src.reshape(-1, 1)), "w", "T")]
        return res, flux.reshape(-1, 8), jac, blocks

    def residual(self, u):
        """Residual and Jacobian of the whole bed."""
        lay = self.lay
        n, w, avg, g, log_tau = (lay.view(u, x) for x in ("n", "w", "k", "g", "T"))
        g, tau = g[:, 0], np.exp(log_tau[0, 0])
        res_n, new_avg, blocks = self._solids(n, g)
        res_w, face, jac_face, more = self._gas(w, avg, tau)
        blocks += more + [(sp.eye_array(self.n_st, format="csc"), "g", "g"), (sp.csc_array(-self.dose), "g", "w"),
                          (self.pick_outlet @ jac_face / face[-1, 0], "T", "w")]
        res = np.zeros(lay.size)
        for name, value in (("n", res_n), ("w", res_w), ("k", avg - new_avg), ("g", (g - self.dose @ w.ravel())[:, None]),
                            ("T", np.array([[np.log(face[-1, 0] / (1 - self.conv))]]))):
            lay.put(res, name, value)
        self.outlet = face[-1]
        return res, lay.assemble(blocks)

    def guess(self):
        """Gamma-distributed ages at the log-mean methanol pressure."""
        nl, a7 = -np.log(1 - self.conv), self.kin.a[6]
        g = np.full((self.n_st, 1), self.p_in * self.kin.k[6] * self.conv / nl)
        v = 100 * self.kin.f * g[0, 0]
        age = np.expm1(a7 * self.c) / (a7 * v)
        n, fact = np.zeros((self.nc, self.n_st)), 1.0
        for j in range(self.n_st):
            fact *= max(j, 1)
            t = self.t[:j + 1].mean()
            n[:, j] = (age / t) ** j / fact * np.exp(a7 * self.c - age / t) / (t * v)
        avg = (self.cell_avg @ n).T
        k = self.kin.k[:7] * (self.parts @ avg[:, :7])
        w = np.zeros((self.nw, 8))
        w[:, 0] = np.exp(-nl * self.z)
        w[:, 1:] = (1 - w[:, :1]) * k / k.sum()
        u = np.zeros(self.lay.size)
        for name, value in (("n", n), ("w", w), ("k", avg), ("g", g), ("T", np.array([[np.log(nl / (self.p_in * k.sum()))]]))):
            self.lay.put(u, name, value)
        return u

    def solve(self, u0=None):
        """Newton solve; raises when it does not converge.

        Without ``u0`` a bed with a limiter is solved with first-order upwind first, on the same grid, and
        the limiter starts from that solution.
        """
        if u0 is None and self.limiter is not upwind:
            u0 = StagedBed(self.kin, limiter=upwind, **self.args).solve()["x"]
        s = newton(self.residual, self.guess() if u0 is None else u0, tol=1e-9, maxfev=60, damping="monotone")
        if not s.success:
            raise RuntimeError(s.message)
        self.residual(s.x)
        n, w = self.lay.view(s.x, "n").copy(), self.outlet
        tau, coke = float(np.exp(self.lay.view(s.x, "T")[0, 0])), self.c @ n * self.dc
        return _result(self.kin, w, tau, float(self.parts @ coke), coke[-1], self.tc, x=s.x, n=n, nit=s.nit,
                       ch2=float(w.sum() - 1), catalyst=float(np.abs(n.sum(0) * self.dc - 1).max()))


@lru_cache(maxsize=None)
def staged_bed(kin, path, tc_min, n_coke, limiter=vanleer, **kw):
    """Solve one stage or two equal stages with ``StagedBed``; ``path`` sets the stages and the gas order.

    Other stage sizes or numbers of stages go to ``StagedBed`` itself: ``parts`` and ``order`` raise TypeError.
    """
    if {"parts", "order"} & kw.keys():
        raise TypeError("staged_bed takes its stages from `path`; use StagedBed(kin, tc_min, parts=..., order=...)")
    kw.update(parts=(1.0,) if path == "one" else (0.5, 0.5), order="co" if path == "co" else "counter", n_coke=n_coke)
    return StagedBed(kin, tc_min, limiter=limiter, **kw).solve()


def jacobian_gap(kin):
    """Largest relative mismatch of the Jacobian on a smooth state away from the limiter's kinks."""
    b = StagedBed(kin, 30.0, n_coke=40)
    u = b.guess()
    n, w = np.exp(-b.c / 6)[:, None] / 6 * np.ones((1, 2)), np.empty((b.nw, 8))
    w[:, 0] = np.exp(-4 * b.z)
    w[:, 1:] = (1 - np.exp(-b.z[:, None] * np.arange(1, 8) / 2)) / 8
    b.lay.put(u, "n", n)
    b.lay.put(u, "w", w)
    return check_jacobian(b.residual, u)["max_rel_error"]


# ---------------------------------------------------------------- Fig. 8 with the constants freed

READINGS = {  # label: (bed, coke on the axis, total residence time over the time of the marker)
    "Eq. 38 for the whole bed, leaving coke": ("eq38", "cex", 1.0),
    "Eq. 38 for the whole bed, coke averaged over both stages": ("eq38_mean", "cbed", 1.0),
    "Eq. 37 in stage 1, Eq. 38 in stage 2, one methanol pressure, older first, bed coke, time per stage": ("one_rate", "cbed", 2.0),
    "closed, older catalyst first, bed coke": ("counter", "cbed", 1.0),
    "closed, gas split, bed coke": ("split", "cbed", 1.0),
    "closed, older catalyst first, bed coke, time per stage": ("counter", "cbed", 2.0),
    "closed, gas split, bed coke, time per stage": ("split", "cbed", 2.0),
}
REFIT_START = {  # best of 5 to 7 starts spread over the bounds, made outside the page: alpha_7, k7, P*, ceiling
    "Eq. 38 for the whole bed, leaving coke": ((0.237, 30.7, 1.69, 17.95), (0.245, 3.50, 1.318, 17.94)),
    "Eq. 38 for the whole bed, coke averaged over both stages": ((0.245, 43.1, 1.575, 18.42), (0.368, 9.24, 0.878, 19.36)),
    "Eq. 37 in stage 1, Eq. 38 in stage 2, one methanol pressure, older first, bed coke, time per stage": (
        (0.213, 24.5, 1.69, 17.87), (0.267, 4.85, 1.229, 17.94)),
    "closed, older catalyst first, bed coke": ((0.2895, 80.6, 1.69, 18.62), (0.2834, 10.38, 1.284, 18.16)),
    "closed, gas split, bed coke": ((0.3986, 234.0, 1.69, 15.25), (0.2183, 16.91, 1.69, 17.84)),
    "closed, older catalyst first, bed coke, time per stage": ((0.2472, 38.0, 1.69, 18.71), None),
    "closed, gas split, bed coke, time per stage": ((0.2577, 61.6, 1.69, 16.18), None),
}
LOCUS_TIMES = np.array([0.4, 1.2, 3, 6, 12, 25, 50, 100, 220, 500, 1200, 3000])


def fig8_residual(kin, p_in, reading, one, two, locus=False):
    """Model minus the drawn markers of Fig. 8, for one reading of the two-stage curve.

    Parameters
    ----------
    reading : tuple
        A value of ``READINGS``.
    one, two : ndarray, shape (5, 2)
        Drawn coke content (wt%) and ethene selectivity of the one-stage and two-stage markers.
    locus : bool
        False: ethene and coke at 1, 5, 15, 30 and 60 min (20 values; the times are not printed for
        two stages). True: ethene at the drawn coke contents, no times used (10 values); a marker
        that the model curve does not reach is moved to its end and charged 5 points more, plus 5
        per wt% of the distance.
    """
    mode, axis, factor = reading
    t = LOCUS_TIMES if locus else TIMES
    a = [paper_bed(kin, "eq37", x, p_in) for x in t]
    b = [bed(kin, mode, factor * x, p_in=p_in) for x in t]
    a, b = np.array([[q["cex"], q["E"]] for q in a]), np.array([[q[axis], q["E"]] for q in b])
    if not locus:
        return np.concatenate([(a - one).ravel(), (b - two).ravel()])
    out = []
    for curve, drawn in ((a, one), (b, two)):
        c, e = curve[np.concatenate([[True], np.diff(np.maximum.accumulate(curve[:, 0])) > 1e-6])].T
        beyond = np.maximum(drawn[:, 0] - c[-1], 0) + np.maximum(c[0] - drawn[:, 0], 0)
        out.append(PchipInterpolator(c, e)(np.clip(drawn[:, 0], c[0], c[-1])) - drawn[:, 1] + np.sign(beyond) * (5 + 5 * beyond))
    return np.concatenate(out)


def refit(reading, one, two, start, locus=False, max_nfev=40):
    """Free alpha_7, k7, P* (at most the total pressure, 1.7 bar) and the coke ceiling for one reading.

    Parameters
    ----------
    start : tuple
        alpha_7, k7, P*, ceiling.

    Returns
    -------
    dict
        rms and largest absolute residual, and the four constants.
    """
    scale = np.array([1.0, 30.0, 1.0, 18.0])

    def res(y):
        a7, k7, p_in, cap = y * scale
        try:
            return fig8_residual(Kinetics().changed(k={7: k7}, alpha={7: a7}, cap=cap), p_in, reading, one, two, locus)
        except (RuntimeError, np.linalg.LinAlgError):
            return np.full(10 if locus else 20, 20.0)
    lo, hi = np.array([0.1, 0.1, 0.6, 0.75]), np.array([0.6, 8.0, 1.7, 3.0])
    y0 = np.clip(np.array(start) / scale, lo + 1e-3, hi - 1e-3)
    o = least_squares(res, y0, bounds=(lo, hi), diff_step=1e-4, max_nfev=max_nfev, x_scale=[0.05, 0.5, 0.2, 0.1])
    return dict(rms=float(np.sqrt(np.mean(o.fun ** 2))), worst=float(np.abs(o.fun).max()), x=tuple(o.x * scale), nfev=o.nfev)


# ---------------------------------------------------------------- the page's studies, one configuration

COKE_POINTS = (4.1, 6.0, 8.2, 9.1, 11.0, 13.5, 15.8)      # wt%, the range the two drawn curves of Fig. 8 share
SELECTIVITIES = ["S_CH4", "S_C2H4", "S_C3H6", "S_C3H8", "S_C4", "S_C5"]


@dataclass(frozen=True)
class Config:
    """Everything the studies use; the break table changes one field at a time.

    ``formula`` is the bed called Eq. 38 and ``counted`` the averaged bed; ``counter``, ``co`` and
    ``split`` name the gas path used under that label; ``fv_f`` multiplies 14/32 in the population
    balance only.
    """

    kin: Kinetics = Kinetics()
    p_in: float = 1.7
    conv: float = 0.99
    p_pulse: tuple = (0.6, 0.625)
    coke_in_basis: bool = True
    formula: str = "eq38"
    counted: str = "avg"
    counter: str = "counter"
    co: str = "co"
    split: str = "split"
    stage_time_factor: float = 0.5
    small_first: tuple = (0.005, 0.01)
    leaving_stage: int = 1
    fv_f: float = 1.0
    limiter: object = vanleer
    flux_average: bool = True
    fv_grids: tuple = (100, 200, 400, 800)
    fv_times: tuple = TIMES
    fv_paths: tuple = ("one", "counter", "co")
    interior: bool = True
    refit_first: str = "Eq. 38 for the whole bed, leaving coke"
    refit_rivals: tuple = tuple(READINGS)[1:]


def constant_sets(kin):
    """The printed constants and three sets that redraw Figs. 6 and 8 more closely."""
    return {"Table 2": kin, "alpha_7 0.246": kin.changed(alpha={7: 0.246}), "k7 46.3": kin.changed(k={7: 46.3}),
            "alpha_7 0.226, ceiling 18 wt%": kin.changed(alpha={7: 0.226}, cap=18.0)}


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def study_pulse(c, data):
    """Table 2 against the measured Table 1, and the loss of activity at 10 wt% coke."""
    t1, k = data["table1"], c.kin.k[:7]
    out = dict(k1_activity=float(k.sum() / (k @ np.exp(-10 * c.kin.a[:7]))))
    for p, tag in zip(c.p_pulse, ("060", "0625")):
        gap, conv_gap = [], []
        for coke, rows in t1.groupby("coke_wt_pct"):
            s, x = pulse_selectivities(c.kin, coke, rows.tau_star_h.to_numpy(), p)
            gap.append(s - rows[SELECTIVITIES].to_numpy())
            conv_gap.append(x - rows.conversion_pct.to_numpy())
        flat = np.concatenate(gap)
        out[f"c1_rms_{tag}"] = float(np.sqrt(np.nanmean(flat ** 2)))
        out[f"c1_conv_rms_{tag}"] = _rms(np.concatenate(conv_gap))
        out["n_table1"] = int(np.isfinite(flat).sum())
        out[f"ethene_error_{tag}"] = [float(g[:, 1].mean()) for g in gap]
    return out


def study_riser(c, data):
    """Fig. 5 (DIGITISED)."""
    f, gap = data["fig5"], []
    for r in f.itertuples():
        d = riser(c.kin, r.coke_inlet_wt_pct, c.p_in, conv=c.conv)
        q = 1.0 if c.coke_in_basis else c.conv / (c.conv - d["coke_made"])
        gap += [q * d["E"] - r.S_C2H4, q * d["Pr"] - r.S_C3H6, q * d["C4"] - r.S_C4]
    gap = np.array(gap)
    return dict(c2_rms=_rms(gap[np.isfinite(gap)]), n_fig5=int(np.isfinite(gap).sum()))


def study_sentence(c, data):
    """The printed sentence of p. 3815: ethene/propene = 1 in one stage."""
    kw = dict(p_in=c.p_in, conv=c.conv)
    t = single_root(lambda x: paper_bed(c.kin, "eq37", x, **kw)["ratio"] - 1, 0.5, 60.0, xtol=1e-12)
    return dict(c3_minutes=t, c3_coke=float(paper_bed(c.kin, "eq37", t, **kw)["cex"]))


def study_balance(c, data):
    """Coke leaving over coke made, with Eq. 38 and with both stages counted."""
    kw = dict(p_in=c.p_in, conv=c.conv)
    r = [paper_bed(c.kin, c.formula, t, **kw)["balance"] for t in TIMES]
    a = [paper_bed(c.kin, c.counted, t, **kw)["balance"] for t in TIMES]
    no10 = c.kin.changed(k={10: 0.0})
    a0 = [paper_bed(no10, c.counted, t, **kw)["balance"] for t in TIMES]
    closed = [coke_ratio_closed(c.kin, t, stage_time_factor=c.stage_time_factor, **kw) for t in TIMES]
    quad = [coke_ratio_quadrature(c.kin, t, **kw) for t in TIMES]
    return dict(ratios=r, averaged=a, c4_ratio_min=min(r), c4_ratio_max=max(r), c4_ratio_30=r[3], c5_gap_max=max(abs(x - 1) for x in a),
                c5_no10=max(abs(x - 1) for x in a0), c6_gap_max=max(abs(x / y - 1) for x, y in zip(closed, quad)), c6_ratio_30=closed[3])


def drawn_gains(data):
    """Drawn two-stage ethene minus the one-stage curve at the same coke, first four markers of Fig. 8.

    Returns the gains over a shape-preserving cubic through the one-stage markers and over the
    straight lines that the figure draws between them.
    """
    one, two = (data["fig8"][data["fig8"].stages == s] for s in (1, 2))
    x, y, c, e = one.coke_wt_pct.to_numpy(), one.S_C2H4.to_numpy(), two.coke_wt_pct.to_numpy()[:4], two.S_C2H4.to_numpy()[:4]
    return c, e - PchipInterpolator(x, y)(c), e - np.interp(c, x, y)


def study_fig8(c, data):
    """Gains at the drawn coke contents against Fig. 8 (DIGITISED), printed constants."""
    coke, drawn, straight = drawn_gains(data)
    g = {m: np.array([gain_at_coke(c.kin, m, x, "eq37", p_in=c.p_in, conv=c.conv)[0] for x in coke])
         for m in dict.fromkeys((c.formula, c.counted, c.counter, c.co, c.split))}
    return dict(fig8_gains=g, fig8_drawn=drawn, c7_rms=_rms(g[c.formula] - drawn), c7_rms_straight=_rms(g[c.formula] - straight),
                fig8_rms={m: _rms(v - drawn) for m, v in g.items()})


def study_time(c, data):
    """Gains at equal total solids residence time, 1 to 60 min."""
    kw = dict(p_in=c.p_in, conv=c.conv)
    one = [closed_bed(c.kin, "one", t, **kw) for t in TIMES]
    bed3 = {q: [bed(c.kin, getattr(c, q), t, **kw) for t in TIMES] for q in ("counter", "co", "split")}
    g = {q: [d["E"] - o["E"] for d, o in zip(v, one)] for q, v in bed3.items()}
    for q in ("formula", "counted"):
        g[q] = [gain_equal_time(c.kin, getattr(c, q), t, **kw) for t in TIMES]
    saved = [1 - d["tau"] / o["tau"] for d, o in zip(bed3["counter"], one)]
    return dict(gains=g, saved=saved, one=one, beds=bed3, c9_min=min(g["counter"]), c9_max=max(g["counter"]), c9_gain_30=g["counter"][3],
                c9_formula_30=g["formula"][3], c10_co_max=max(g["co"]), c10_split_max=max(g["split"]), c10_averaged_max=max(g["counted"]),
                c10_averaged_30=g["counted"][3], c11_min=min(saved), c11_max=max(saved), c11_saved_30=saved[3],
                closed_balance=max(abs(d["balance"] - 1) for v in bed3.values() for d in v))


def study_peaks(c, data):
    """Largest counter gain and saving on 1 to 60 min, by scan and bounded search."""
    kw = dict(p_in=c.p_in, conv=c.conv)

    def saved(t):
        return 1 - bed(c.kin, c.counter, t, **kw)["tau"] / closed_bed(c.kin, "one", t, **kw)["tau"]
    g, tg = maximum(lambda t: gain_equal_time(c.kin, c.counter, t, **kw), 1.0, 60.0, interior=c.interior)
    s, ts = maximum(saved, 1.0, 60.0, interior=c.interior)
    grid = np.geomspace(1, 60, 25)
    return dict(c9_peak=g, c9_peak_min=tg, c11_peak=s, c11_peak_min=ts,
                scan_loss=max(gain_equal_time(c.kin, m, t, **kw) for m in (c.co, c.split, c.counted) for t in grid))


def study_bases(c, data):
    """Four bases of comparison at 30 min."""
    kw = dict(p_in=c.p_in, conv=c.conv)
    r = {k: gain_equal(c.kin, c.counter, 30.0, k, **kw) for k in ("tau", "cbed", "cex")}
    return dict(bases=r, c12_size=r["tau"][0], c12_bed_coke=r["cbed"][0], c12_leaving_coke=r["cex"][0])


def study_coke(c, data):
    """Gains at equal mean coke over the range of Fig. 8, and where Eq. 38 and the counter bed agree."""
    kw = dict(p_in=c.p_in, conv=c.conv)
    paths = (c.formula, c.counter, c.split, c.co)
    tab = {m: [gain_at_coke(c.kin, m, x, **kw) for x in COKE_POINTS] for m in dict.fromkeys(paths)}
    g = {m: [x[0] for x in v] for m, v in tab.items()}
    top, at = maximum(lambda x: gain_at_coke(c.kin, c.counter, x, **kw)[0], COKE_POINTS[0], COKE_POINTS[-1], 9, 1e-5, c.interior)
    cross = find_roots(lambda x: gain_at_coke(c.kin, c.formula, x, **kw)[0] - gain_at_coke(c.kin, c.counter, x, **kw)[0],
                       COKE_POINTS[0], COKE_POINTS[-1], n_scan=8)["roots"]
    return dict(coke_table=tab, c12_counter_low=min(g[c.counter]), c12_counter_top=top, c12_counter_top_at=at,
                c12_formula_low=min(g[c.formula]), c12_formula_high=max(g[c.formula]), c12_split_low=min(g[c.split]),
                c12_co_high=max(g[c.co]), c12_cross=cross[0] if len(cross) == 1 else np.nan, n_cross=len(cross))


def study_conversion(c, data):
    """Conversion at which the counter gain at equal time vanishes, 0.5 to 0.9999, for each time."""
    def roots(t, n):
        r = find_roots(lambda z: gain_equal_time(c.kin, c.counter, t, p_in=c.p_in, conv=1 - z), 1e-4, 0.5, n_scan=n, log=True, xtol=1e-13)
        if r["failed"]:
            raise RuntimeError(r["message"])
        return [1 - z for z in r["roots"]]
    r = {t: roots(t, 40 if t == 30.0 else 16) for t in TIMES}
    return dict(zero_conversion=r, c19_roots=len(r[30.0]), c19_conversion=r[30.0][0] if r[30.0] else np.nan,
                c19_highest=max(q for v in r.values() for q in v) if any(r.values()) else np.nan,
                c19_all_single=int(all(len(v) == 1 for v in r.values())))


def study_young(c, data, coke=5.0):
    """Share of the catalyst below 5 wt% at 30 min."""
    kw = dict(p_in=c.p_in, conv=c.conv)
    d = closed_bed(c.kin, c.counter, 30.0, **kw)
    one = closed_bed(c.kin, "one", 30.0, **kw)
    same = bed_at(c.kin, "one", "cbed", d["cbed"], **kw)
    s = share_below(c.kin, d, coke)
    a, b = float(share_below(c.kin, one, coke)[0]), float(share_below(c.kin, same, coke)[0])
    return dict(young=dict(stage=s, one=a, same_coke=b), c21_bed=float(s.mean()), c21_leaving=float(s[c.leaving_stage]), c21_one=a, c21_one_coke=b,
                c21_leaving_ratio=float(s[c.leaving_stage]) / a, c21_bed_ratio=float(s.mean()) / max(a, b))


def study_sets(c, data):
    """The verdicts with constants that redraw Figs. 6 and 8 more closely."""
    kw, tab, gap = dict(p_in=c.p_in, conv=c.conv), {}, []
    for name, kin in constant_sets(c.kin).items():
        for t in (5.0, 30.0, 60.0):
            d = bed(kin, c.counter, t, **kw)
            gap.append(abs(d["balance"] - 1))
            tab[name, t] = dict(time_formula=gain_equal_time(kin, c.formula, t, **kw), time_counter=gain_equal_time(kin, c.counter, t, **kw),
                                coke_formula=gain_equal(kin, c.formula, t, "cbed", **kw)[0], coke_counter=gain_equal(kin, c.counter, t, "cbed", **kw)[0])
    g = [r["time_counter"] for r in tab.values()]
    cap = [tab["alpha_7 0.226, ceiling 18 wt%", t]["coke_counter"] for t in (30.0, 60.0)]
    high = c.kin.changed(k={7: 30.0 + 42.0})           # Table 2: k7 plus its printed standard deviation
    return dict(c22_cap_low=min(cap), c22_cap_high=max(cap), c22_k7_high=gain_equal_time(high, c.counter, 30.0, **kw), sets=tab, c22_min=min(g), c22_max=max(g), c22_ratio=max(r["time_counter"] / r["time_formula"] for r in tab.values()),
                c22_balance=max(gap))


def study_fv(c, data):
    """Orders of the population balance at 30 min, and its limit against the dose route."""
    kin = replace(c.kin, f=c.kin.f * c.fv_f)
    kw = dict(p_in=c.p_in, conv=c.conv)
    key, orders, exact, ladder, gaps, bal, ch2 = ("E", "tau", "cex"), {}, {}, {}, {}, [], []

    def fv(path, t, n):
        d = staged_bed(kin, path, t, n, c.limiter, flux_average=c.flux_average, **kw)
        bal.append(abs(d["balance"] - 1))
        ch2.append(abs(d["ch2"]))
        return d
    for path in c.fv_paths:
        q = np.array([[fv(path, 30.0, n)[k] for k in key] for n in c.fv_grids])
        ref = closed_bed(c.kin, path, 30.0, **kw)
        e = np.abs(q - [ref[k] for k in key])
        ladder[path] = q
        orders[path] = np.array([observed_orders(lambda n, p=path, k=k: fv(p, 30.0, n)[k], c.fv_grids)["orders"] for k in key]).T
        exact[path] = np.log2(e[:-1] / e[1:])
    limit = {}
    for t in c.fv_times:
        for path in c.fv_paths:
            a, b, ref = fv(path, t, 200), fv(path, t, 400), closed_bed(c.kin, path, t, **kw)
            limit[path, t] = x = {k: (4 * b[k] - a[k]) / 3 for k in ("E", "Pr", "tau", "cex", "cbed")}
            gaps[path, t] = {k: abs(x[k] / ref[k] - 1) for k in x}
    o, x = np.concatenate([v.ravel() for v in orders.values()]), np.concatenate([v.ravel() for v in exact.values()])
    return dict(fv_orders=orders, fv_exact=exact, fv_ladder=ladder, fv_limit=limit, fv_gaps=gaps,
                c14_low=float(o.min()), c14_high=float(o.max()), c14_exact_low=float(x.min()), c14_exact_high=float(x.max()),
                c15_ethene=max(g["E"] for g in gaps.values()), c15_tau=max(g["tau"] for g in gaps.values()),
                c15_coke=max(max(g["cex"], g["cbed"]) for g in gaps.values()), c16_coke=max(bal), c16_ch2=max(ch2))


_REFITS = {}      # the fits of one run; a break row only regroups them


def study_refit(c, data):
    """Fig. 8 with four constants freed, separately for each reading of the two-stage curve."""
    one, two = (data["fig8"].query("stages == @s")[["coke_wt_pct", "S_C2H4"]].to_numpy() for s in (1, 2))
    if not _REFITS:
        for name, (start, start_locus) in REFIT_START.items():
            _REFITS[name] = (refit(READINGS[name], one, two, start),
                             refit(READINGS[name], one, two, start_locus, locus=True) if start_locus else None)
    names = dict.fromkeys((c.refit_first, *c.refit_rivals))
    r, loc = {n: _REFITS[n][0] for n in names}, {n: _REFITS[n][1] for n in names if _REFITS[n][1]}
    rival, rival_l = ({n: q["rms"] for n, q in z.items() if n in c.refit_rivals} for z in (r, loc))
    if c.refit_first not in loc:
        loc[c.refit_first] = dict(rms=np.nan)
    return dict(refits=r, refits_locus=loc, c23_formula=r[c.refit_first]["rms"], c23_rival=min(rival.values()),
                c23_formula_locus=loc[c.refit_first]["rms"], c23_rival_locus=min(rival_l.values()))


KEYS = ("E", "Pr", "tau", "cex")


def check_rows(kin=Kinetics()):
    """Every row of data/check_values.csv from the page's functions."""
    return _guard_rows(kin) | _bed_rows(kin) | _basis_rows(kin) | _limit_rows(kin)


def _guard_rows(kin):
    """Rates and plug flow at named states, closed forms, catalyst below 5 wt%."""
    r = {}
    w = np.array([0.4, 0.02, 0.2, 0.25, 0.02, 0.07, 0.02, 0.02])
    v = rates(w, kin.k * np.exp(-kin.a * 5.0), 1.7)
    r.update({f"guard_rate_{i + 1}_1_h": x for i, x in enumerate(v)}, guard_coke_growth_wtpct_h=100 * kin.f * (v[6] + v[9]))
    for tau in (0.002, 0.01):
        q = plug_flow(FEED, kin.k * np.exp(-kin.a * 3.7), 0.6, tau)[0]
        r.update({f"guard_pfr_c3.7_P0.6_tau{tau:g}_{SPECIES[j]}": q[j] for j in (0, 2, 3, 5, 7)})
    for t in (5.0, 30.0):
        r[f"closed_mean1_tc{t:g}"], r[f"closed_mean2_tc{t:g}"] = mean_deactivation(kin, t)
        r[f"closed_coke_leaving_over_made_by_methanol_tc{t:g}"] = coke_ratio_closed(kin, t)
    x = 100 * kin.f * kin.a[6] * kin.k[6] * 1.7 * 0.99 / np.log(100) * 0.5
    one, two = share_below(kin, dict(dose=np.array([x])), 5.0)[0], np.expm1(5 * kin.a[6]) / (x / 2)
    r["fraction_below_5wtpct_one_tc30"] = one
    r["fraction_below_5wtpct_leaving_two_tc30"] = leaving = 1 - np.exp(-two) * (1 + two)
    r["fraction_below_5wtpct_bed_avg_tc30"] = (1 - np.exp(-two) + leaving) / 2
    return r


def _bed_rows(kin):
    """The beds at five times. The one-stage, older-first and fresh-first beds come from the
    population balance, extrapolated from 200 and 400 cells; the others from the dose route."""
    r = {}
    for t in TIMES:
        b = {m: bed(kin, m, t) for m in ("eq37", "eq38", "avg", "split")}
        for path in ("one", "counter", "co"):
            lo, hi = (staged_bed(kin, path, t, n, vanleer, flux_average=True, p_in=1.7, conv=0.99) for n in (200, 400))
            b[path] = {k: (4 * hi[k] - lo[k]) / 3 for k in (*KEYS, "cbed")}
        for m, d in b.items():
            name = "par" if m == "split" else m
            r.update({f"bed_{name}_tc{t:g}_{k}": d[k] for k in KEYS})
            r[f"bed_{name}_tc{t:g}_coke_leaving_over_made"] = d.get("balance")
            r[f"bed_{name}_tc{t:g}_cbed"] = d["cbed"]
            if reference_mode(m) != m:
                r[f"gain_{name}_tc{t:g}"] = d["E"] - (closed_bed(kin, "one", t) if m == "split" else b[reference_mode(m)])["E"]
        r[f"catalyst_saved_counter_tc{t:g}"] = 1 - b["counter"]["tau"] / b["one"]["tau"]
    d = closed_bed(kin, "counter", 30.0)
    r["bed_counter_tc30_coke_leaving_stage1"], r["bed_counter_tc30_methanol_between_stages"] = d["stage_coke"][0], d["between"]
    return r


def _basis_rows(kin):
    """Bases of comparison, gains at the coke contents of Fig. 8, extremes and crossings."""
    r = {}
    for m, name in (("eq38", "eq38"), ("avg", "avg"), ("counter", "counter"), ("co", "co"), ("split", "par")):
        for key in ("tau", "cex", "cbed"):
            stem = f"basis_{name}_tc30_equal_{key}"
            r[stem], r[stem + "_one_stage_min"] = gain_equal(kin, m, 30.0, key)
        if m != "co":
            r.update({f"fig8_gain_{name}_at_coke_{c:g}": gain_at_coke(kin, m, c, "eq37")[0] for c in (4.098, 9.069, 13.475, 15.797)})
    r["max_gain_counter"], r["max_gain_counter_at_min"] = maximum(lambda t: gain_equal_time(kin, "counter", t), 1.0, 60.0)
    best, r["best_split_tc30_share_stage1"] = maximum(lambda p: closed_bed(kin, "counter", 30.0, phi=p)["E"], 0.05, 0.5)
    r["best_split_tc30_gain"] = best - closed_bed(kin, "one", 30.0)["E"]
    for label, kw in (("P0.6", dict(p_in=0.6)), ("conv0.9", dict(conv=0.9))):
        r.update({f"gain_{m}_tc30_{label}": gain_equal_time(kin, m, 30.0, **kw) for m in ("eq38", "counter")})
    t = single_root(lambda x: paper_bed(kin, "eq37", x)["ratio"] - 1, 0.5, 60.0)
    r["unity_ratio_eq37_min"], r["unity_ratio_eq37_coke"] = t, paper_bed(kin, "eq37", t)["cex"]
    r["conversion_of_zero_counter_gain_tc30"] = single_root(lambda z: gain_equal_time(kin, "counter", 30.0, conv=z), 0.9, 0.99, 8, False)
    return r


def _limit_rows(kin):
    """Many countercurrent stages, the identity of the primary products, riser and fixed bed."""
    r = {}
    for t in (5.0, 30.0):
        d = countercurrent_limit(kin, t)
        r.update({f"limit_countercurrent_tc{t:g}_{k}": d[k] for k in ("E", "tau", "cex")})
    primary = kin.changed(k={i: 0.0 for i in range(8, 13)})
    for m in ("one", "counter"):
        r[f"identity_primary_ethene_{m}_tc30"] = primary_ethene(primary, closed_bed(primary, m, 30.0))
    for c in (0.0, 5.0):
        d = riser(kin, c)
        r.update({f"riser_c{c:g}_{k}": d[k] for k in KEYS})
    for name, factor in (("ch2", 14 / 32), ("eq22", 1.0)):
        r[f"front_10wtpct_2h_{name}"], r[f"front_2h_{name}_outlet_ethene"] = fixed_bed_front(kin, factor)
    return r


def study_drawn(c, data):
    """The one-stage bed with the printed constants against Fig. 6 and the one-stage markers of Fig. 8 (DIGITISED)."""
    kw = dict(p_in=c.p_in, conv=c.conv)
    q = [paper_bed(c.kin, "eq37", t, **kw) for t in TIMES]
    gap6 = np.array([[d["E"], d["Pr"], d["C4"]] for d in q]) - data["fig6"][["S_C2H4", "S_C3H6", "S_C4"]].to_numpy()
    gap8 = np.array([[d["cex"], d["E"]] for d in q]) - data["fig8"].query("stages == 1")[["coke_wt_pct", "S_C2H4"]].to_numpy()
    two = data["fig8"].query("stages == 2").coke_wt_pct.to_numpy()
    shift = two - data["fig8"].query("stages == 1").coke_wt_pct.to_numpy()
    counted = [bed(c.kin, m, t, **kw)["cbed"] - d["cbed"] for m in dict.fromkeys((c.counted, c.counter, c.co, c.split))
               for t, d in zip(TIMES, q)]
    volume = data["fig6"].bed_volume_m3.to_numpy()
    per_ethene = [d["tau"] / d["E"] for d in q]
    return dict(volume_factor=volume[-1] / volume[0], contact_factor=per_ethene[-1] / per_ethene[0],
                d1_fig6_rms=_rms(gap6), d1_fig8_rms=_rms(gap8), d1_fig6_gap=gap6, d2_shift_low=float(shift.min()),
                d2_shift_high=float(shift.max()), d2_counted_high=max(counted))


def study_reach(c, data):
    """Other conversions and pressure, and three stages."""
    r = {}
    for z in (0.9, 0.95, 0.96, 0.999):
        kw = dict(p_in=c.p_in, conv=z)
        r[z] = gain_equal_time(c.kin, c.counter, 30.0, **kw), gain_equal(c.kin, c.counter, 30.0, "cbed", **kw)[0]
    one = {t: closed_bed(c.kin, "one", t, p_in=c.p_in, conv=c.conv)["E"] for t in (1.0, 30.0)}
    three = {}
    for t in (1.0, 30.0):
        e = []
        for n in (200, 400):
            kw = dict(parts=(1 / 3,) * 3, order=c.counter, p_in=c.p_in, conv=c.conv, n_coke=n)
            e.append(StagedBed(c.kin, t, **kw).solve()["E"])
        three[t] = (4 * e[1] - e[0]) / 3 - one[t]
    return dict(reach=r, three_stages=three, r1_conv90=r[0.9][0], r1_conv90_coke=r[0.9][1], r1_conv999=r[0.999][0],
                r1_conv999_coke=r[0.999][1], r2_pressure=gain_equal_time(c.kin, c.counter, 30.0, p_in=0.6, conv=c.conv),
                r4_three_30=three[30.0], r4_three_1=three[1.0])


def study_phi(c, data):
    """The division of the catalyst with the largest ethene selectivity, 30 min, 5 to 50 % in stage 1."""
    kw = dict(p_in=c.p_in, conv=c.conv)
    best, share = maximum(lambda p: closed_bed(c.kin, c.counter, 30.0, phi=p, **kw)["E"], 0.05, 0.5, interior=c.interior)
    return dict(c24_split_share=share, c24_split_gain=best - closed_bed(c.kin, "one", 30.0, **kw)["E"])


def study_small(c, data):
    """A small first stage with the gas meeting the fresh catalyst first, equal time."""
    kw = dict(p_in=c.p_in, conv=c.conv)
    g = {(t, phi): closed_bed(c.kin, c.co, t, phi=phi, **kw)["E"] - closed_bed(c.kin, "one", t, **kw)["E"]
         for t in (30.0, 60.0) for phi in c.small_first}
    return dict(small_first=g, r3_small_first=min(g.values()))


STUDIES = {"pulse": study_pulse, "riser": study_riser, "sentence": study_sentence, "balance": study_balance, "fig8": study_fig8,
           "time": study_time, "peaks": study_peaks, "bases": study_bases, "coke": study_coke, "conversion": study_conversion,
           "young": study_young, "drawn": study_drawn, "reach": study_reach, "small": study_small,
           "sets": study_sets, "fv": study_fv, "refit": study_refit, "phi": study_phi}


def run(c, names, data):
    """Run the named studies with one configuration and merge their results."""
    out = {}
    for n in names:
        out.update(STUDIES[n](c, data))
    return out

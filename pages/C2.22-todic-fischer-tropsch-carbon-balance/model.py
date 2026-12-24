"""Todic et al. (2013): Fischer-Tropsch kinetics resolved by carbon number.

The carbide-mechanism model FTS-I (Ind. Eng. Chem. Res. 52(2), 669-679, Eqs. 13 to 20, 31 and 32)
as a chain balance over the carbon number, with every sum taken either to a given carbon number or
over all chains, a stirred tank that contains the rate, a second route for the chain balance in
pymrm, and the page's studies as functions of one :class:`Config` for the break table.

Units: rates mol/(g_cat h), pressures MPa, temperatures K, energies kJ/mol. ``ALL`` means that a sum
runs over all chains: a recursion to :data:`NMAX` carbon atoms and a closed geometric tail.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace

import numpy as np
from pymrm import construct_convflux_upwind, construct_div, newton
from pymrm.checks import find_roots
from scipy import sparse
from scipy.optimize import least_squares, linear_sum_assignment

R_GAS = 8.314462618e-3   # kJ/(mol K)
ALL = "all"
NMAX = 200               # beyond it exp(c n) < 1e-23: the olefin loss is gone and the tail is geometric
FIG6 = {"478K": "478_253", "493K": "493_367", "503K": "503_222"}   # case of Fig. 6: temperature_time on stream


@dataclass(frozen=True)
class Config:
    """One reading of the paper, or one injected defect.

    ``sum_limit`` is the upper limit of Eqs. 31 and 32 (printed: 15), ``fig_site`` the site limit of the
    comparison with the measured rates, ``k1_low`` the factor on k1 that follows the drawn slope.
    """

    k1_factor: float = 1.0
    k1_low: float = 0.786
    sum_limit: object = 15
    fig_site: object = 15
    exponential: bool = True
    eq10_ph2: bool = False
    litre: float = 22.414          # L/mol, normal litre at 0 C and 1 atm
    water: float = 1.0             # mol H2O in the gas per mol CO converted
    count_start: bool = True
    tail_alpha: str = "inf"        # "N": growth probability at C15 in the tail formula
    loss_shift: int = 0            # pymrm route only
    high_share_feed: float = 1.4
    heat_per_co: str = "enthalpies"
    line: float = 0.3              # half width of the lines of the paper's parity plots
    deviation_basis: str = "measured"   # Eq. 23 divides by the measured rate
    tail_from: int = 10            # first carbon number of the measured slope that is continued
    law_terms: tuple = ("T", "pco", "ph2")
    usage: float = 2.13            # mol H2 per mol CO converted (tank balance)
    gas_product: float = 0.17      # mol hydrocarbon gas per mol CO converted (tank balance)
    closure: float = 0.05          # converted CO too low by this fraction of the CO fed (ceiling with closure)
    ys_inhibition: bool = True     # CO inhibition term in the refit of the form of C2.7


# --------------------------------------------------------------------------- the model
def parameters(table):
    """``{name: (A, E)}`` from the rows of Table S4 (a DataFrame); ``dE`` has no pre-exponential factor."""
    return {r.parameter: (0.0 if r.parameter == "dE" else float(r.value), float(r.energy_kJ_mol))
            for r in table.itertuples()}


def _limit(limit):
    """Check an upper limit: ``ALL`` or a carbon number from 1 to NMAX."""
    if isinstance(limit, str) and limit == ALL:
        return NMAX, True
    if isinstance(limit, (int, np.integer)) and not isinstance(limit, bool) and 1 <= limit <= NMAX:
        return int(limit), False
    raise ValueError(f"upper limit must be {ALL!r} or a carbon number from 1 to {NMAX}, not {limit!r}")


@dataclass
class Chain:
    """Chain populations relative to adsorbed hydrogen, ``x_n = alpha_1 ... alpha_n``, for m states.

    ``growth`` is k1 P_CO, ``par`` and ``ole`` the losses to paraffin and 1-olefin (m, NMAX), all in
    mol/(g_cat h) per unit surface fraction; ``tail0`` and ``tail1`` are the sums of x_n and n x_n above NMAX.
    """

    growth: np.ndarray
    par: np.ndarray
    ole: np.ndarray
    alpha: np.ndarray
    x: np.ndarray
    tail0: np.ndarray
    tail1: np.ndarray

    @property
    def n(self):
        """Carbon numbers 1 to NMAX."""
        return np.arange(1, NMAX + 1)

    @property
    def b(self):
        """Paraffin loss over growth, k5 P_H2/(k1 P_CO); the limit of alpha_n is 1/(1 + b)."""
        return self.par[:, -1] / self.growth

    def _total(self, terms, tail, limit):
        m, whole = _limit(limit)
        s = terms[:, :m].sum(axis=1)
        return s + tail if whole else s

    def population(self, limit):
        """Sum of x_n."""
        return self._total(self.x, self.tail0, limit)

    def carbon(self, limit):
        """Sum of n (paraffin + olefin), Eq. 31 per unit [H-S]."""
        last = self.par[:, -1] + self.ole[:, -1]
        return self._total(self.n * (self.par + self.ole) * self.x, last * self.tail1, limit)

    def hydrogen(self, limit):
        """Sum of (2n + 1) paraffin + 2n olefin, Eq. 32 per unit [H-S]."""
        tail = self.par[:, -1] * (2 * self.tail1 + self.tail0) + 2 * self.ole[:, -1] * self.tail1
        return self._total(((2 * self.n + 1) * self.par + 2 * self.n * self.ole) * self.x, tail, limit)

    def heat(self, enthalpy, limit):
        """Heat released per unit [H-S], kJ/(g_cat h); ``enthalpy`` from :func:`reaction_heats`."""
        (hp, p0, p1), (ho, o0, o1) = enthalpy
        tail = (self.par[:, -1] * (p0 * self.tail0 + p1 * self.tail1)
                + self.ole[:, -1] * (o0 * self.tail0 + o1 * self.tail1))
        return self._total((hp * self.par + ho * self.ole) * self.x, tail, limit)

    def events(self, start=True):
        """CO adsorption events per unit [H-S]: one per chain start and one per growth step."""
        return self.growth * ((1.0 if start else 0.0) + self.population(ALL))

    def share_above(self, limit):
        """Share of the product carbon in chains longer than ``limit``; no site balance in it."""
        return 1.0 - self.carbon(limit) / self.carbon(ALL)


class Kinetics:
    """Eqs. 13 to 20 with the constants of Table S4.

    Parameters
    ----------
    table : dict
        ``{name: (A, E)}`` from :func:`parameters`.
    k1_factor : float
        Factor on the growth constant k1.
    exponential : bool
        ``False`` drops exp(c n) everywhere; the constant of the 1-olefins then keeps its value for n = 3.
    eq10_ph2 : bool
        ``True`` multiplies the olefin desorption by P_H2, as Eq. 10 prints it.
    """

    def __init__(self, table, k1_factor=1.0, exponential=True, eq10_ph2=False):
        self.table, self.k1_factor = table, k1_factor
        self.exponential, self.eq10_ph2 = exponential, eq10_ph2

    def constant(self, name, T):
        """Eqs. 28 and 29: A exp(-E/(R T))."""
        A, E = self.table[name]
        return A * np.exp(-E / (R_GAS * T)) * (self.k1_factor if name == "k1" else 1.0)

    def chain(self, T, p_co, p_h2):
        """Growth probabilities and chain populations (Eqs. 13 to 15) at temperatures and pressures."""
        T, p_co, p_h2 = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (T, p_co, p_h2))
        if not (np.all(p_co > 0) and np.all(p_h2 > 0) and np.all(T > 0)):
            raise ValueError("the chain balance needs positive T, P_CO and P_H2")
        n = np.arange(1, NMAX + 1)
        c = -self.table["dE"][1] / (R_GAS * T)
        slope = c if self.exponential else 0.0 * c
        g = self.constant("k1", T) * p_co
        par = np.repeat((self.constant("k5", T) * p_h2)[:, None], NMAX, axis=1)
        par[:, 0] = self.constant("k5M", T) * p_h2
        k6 = self.constant("k6", T) * (1.0 if self.exponential else np.exp(3 * c))
        ole = k6[:, None] * np.exp(np.outer(slope, n))
        ole[:, 0] = 0.0
        ole[:, 1] = self.constant("k6E", T) * np.exp(2 * slope)
        if self.eq10_ph2:
            ole = ole * p_h2[:, None]
        alpha = g[:, None] / (g[:, None] + par + ole)
        x = np.cumprod(alpha, axis=1)
        a = g / (g + par[:, -1] + ole[:, -1])
        tail0 = x[:, -1] * a / (1 - a)
        tail1 = NMAX * tail0 + x[:, -1] * a / (1 - a) ** 2
        return Chain(g, par, ole, alpha, x, tail0, tail1)

    def vacant(self, chain, T, p_h2, p_h2o, site_limit):
        """Vacant sites [S], adsorbed hydrogen [H-S] and CO-containing species (Eq. 16).

        ``site_limit`` is the upper limit n of the sum in Eq. 16, which the paper does not state.
        """
        if np.any(np.asarray(p_h2o) < 0):
            raise ValueError("P_H2O must not be negative")
        k3, k4 = self.constant("K3", T), self.constant("K4", T)
        w = p_h2o / (self.constant("K2", T) * k3 * k4 * p_h2**2)
        q = np.sqrt(self.constant("K7", T) * p_h2)
        pop = chain.population(site_limit)
        s = 1.0 / (1.0 + q + q * (1 + 1 / k4 + 1 / (k3 * k4 * p_h2) + w) * pop)
        return s, q * s, q * s * w * pop

    def rates(self, T, p_co, p_h2, p_h2o, *, site_limit):
        """All rates at the given states; ``site_limit`` has no default because it sets the level."""
        ch = self.chain(T, p_co, p_h2)
        T, p_h2, p_h2o = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (T, p_h2, p_h2o))
        s, h, co = self.vacant(ch, T, p_h2, p_h2o, site_limit)
        return Rates(ch, s, h, co)


@dataclass
class Rates:
    """Rates in mol/(g_cat h): a :class:`Chain` times the surface fraction of adsorbed hydrogen."""

    chain: Chain
    vacant: np.ndarray
    hydrogen_coverage: np.ndarray
    co_coverage: np.ndarray

    def co(self, limit):
        """CO consumption, Eq. 31 up to ``limit`` or over all chains."""
        return self.hydrogen_coverage * self.chain.carbon(limit)

    def h2(self, limit):
        """H2 consumption, Eq. 32 up to ``limit`` or over all chains."""
        return self.hydrogen_coverage * self.chain.hydrogen(limit)

    @property
    def paraffin(self):
        """n-paraffin rates for n = 1 to NMAX."""
        return self.hydrogen_coverage[:, None] * self.chain.par * self.chain.x

    @property
    def olefin(self):
        """1-olefin rates for n = 1 to NMAX (zero for n = 1)."""
        return self.hydrogen_coverage[:, None] * self.chain.ole * self.chain.x

    @property
    def product(self):
        """Paraffin plus olefin for n = 1 to 15, the quantity of Fig. 6b, e, h."""
        return (self.paraffin + self.olefin)[:, :15]


def kinetics(printed, cfg, factor=None):
    """The model for one configuration; ``factor`` replaces the factor on k1."""
    return Kinetics(printed["table"], cfg.k1_factor if factor is None else factor, cfg.exponential, cfg.eq10_ph2)


def reaction_heats(species):
    """Heat of n CO + (2n + 1 or 2n) H2 -> product + n H2O, kJ per mol product, ideal gas at 298 K.

    Tabulated to n = 6, then the increment per CH2 between hexane and decane. Returns, for paraffin and
    olefin, the values for n = 1 to NMAX and the intercept and slope of the linear part.
    """
    f = {(r.kind, int(r.n)): float(r.dHf_kJ_mol) for r in species.itertuples()}
    step = (f["paraffin", 10] - f["paraffin", 6]) / 4
    n = np.arange(1, NMAX + 1)
    out = []
    for kind, first in (("paraffin", 1), ("olefin", 2)):
        hf = np.array([f[kind, k] if first <= k <= 6 else f[kind, 6] + step * (k - 6) for k in n])
        per_c = f["H2O", 0] - f["CO", 1]
        heat = -(hf + n * per_c)
        out.append((heat, -(f[kind, 6] - 6 * step), -(step + per_c)))
    return tuple(out)


# --------------------------------------------------------------------------- the stirred tank
def outlet(cond, i, X, cfg):
    """Outlet pressures of CO, H2 and H2O at conversion ``X`` for condition ``i``."""
    P, h = cond["P"][i], cond["h"][i]
    t = 1 + h - X * (cfg.usage - cfg.gas_product)
    return P * (1 - X) / t, P * (h - cfg.usage * X) / t, cfg.water * P * X / t


def tank_roots(kin, cond, i, limit, site_limit, cfg):
    """Roots of the tank balance for condition ``i`` (the CO consumption is the sum up to ``limit``), and the scan result."""
    T, scale = cond["T"][i], cfg.litre * (1 + cond["h"][i]) / cond["W"][i]

    def balance(X):
        pc, ph, pw = outlet(cond, i, X, cfg)
        return float(kin.rates(T, pc, ph, pw, site_limit=site_limit).co(limit)[0] * scale - X)

    top = min(1.0, cond["h"][i] / cfg.usage) * (1 - 1e-9)     # CO or H2 used up
    return find_roots(balance, 1e-4, top, n_scan=24, xtol=1e-14)


def tank_conversion(kin, cond, i, limit, site_limit, cfg):
    """CO conversion of a stirred tank whose CO consumption is the sum up to ``limit``; one root or an error."""
    found = tank_roots(kin, cond, i, limit, site_limit, cfg)
    if len(found["roots"]) != 1 or found["failed"]:
        raise RuntimeError(f"tank {cond['id'][i]}: {found}")
    return found["roots"][0]


# --------------------------------------------------------------------------- second route: growth in carbon number
def chain_by_pymrm(chain, i, cells=3000, loss_shift=0):
    """Growth flux T_n/T_0 out of chain n as steady convection along the carbon number.

    d T/dn + (1/alpha_n - 1) T = 0 with T_0 = 1 at the lower face and an outflow end; one cell per carbon
    number, so first-order upwind is the chain balance itself. ``loss_shift`` moves the loss by whole carbon
    numbers in this route only (a defect for the break table).
    """
    faces = np.arange(cells + 1) + 0.5
    loss = np.empty(cells)
    loss[:NMAX] = 1 / chain.alpha[i] - 1
    loss[NMAX:] = loss[NMAX - 1]
    if loss_shift:
        loss = np.append(loss[loss_shift:], np.full(loss_shift, loss[-1]))
    # inflow face: T = 1 (a = 0, b = 1, d = 1); outflow face: the last cell value is carried out
    bc = ({"a": 0, "b": 1, "d": 1.0}, {"outflow": True})
    conv, conv_bc = construct_convflux_upwind((cells, 1), faces, bc=bc, v=1.0, axis=0)
    div = construct_div((cells, 1), faces, nu=0, axis=0)       # nu = 0: Cartesian, constant area
    jac = div @ conv + sparse.diags_array(loss, format="csc")
    rhs = div @ conv_bc
    res = newton(lambda y: ((jac @ y.reshape(-1, 1) + rhs).reshape(y.shape), jac), np.zeros((cells, 1)))
    if not res.success:
        raise RuntimeError(res.message)
    return res.x.ravel(), loss


# --------------------------------------------------------------------------- printed data
def conditions(table):
    """Arrays from Table S1 with an identifier ``temperature_time`` per row."""
    f = {k: table[c].to_numpy(dtype=float) for k, c in (
        ("T", "T_K"), ("tos", "TOS_h"), ("P", "P_MPa"), ("h", "H2_CO_feed"), ("W", "WHSV_NL_gcat_h"),
        ("X", "X_CO_percent"), ("pco", "P_CO_MPa"), ("ph2", "P_H2_MPa"))}
    f["X_percent"] = f["X"]
    f["X"] = f["X"] / 100
    f["id"] = [f"{t:.0f}_{s:.0f}" for t, s in zip(f["T"], f["tos"])]
    return f


def converted(cond, cfg):
    """CO converted in the experiments, W X/(V (1 + H2/CO)), mol/(g_cat h)."""
    return cond["W"] * cond["X"] / (cfg.litre * (1 + cond["h"]))


def at_conditions(printed, cfg, site_limit, factor=None, water=None):
    """Rates at the 24 printed conditions; water from the printed conversion."""
    c = printed["cond"]
    pw = (cfg.water if water is None else water) * c["pco"] * c["X"] / (1 - c["X"])
    return kinetics(printed, cfg, factor).rates(c["T"], c["pco"], c["ph2"], pw, site_limit=site_limit)


CORNER = {"k1": (5e7, -0.05), "k5": (-500.0, 0.05), "k5M": (-500.0, 0.05), "k6": (-5e5, 0.05),
          "k6E": (-5e5, 0.05), "dE": (0.0, 0.005)}


def corner_chain(printed, cfg, side):
    """Chains with every printed constant and pressure moved by half a unit, all towards less (-1) or more (+1) growth."""
    tab = dict(printed["table"])
    for k, (da, de) in CORNER.items():
        tab[k] = (tab[k][0] + side * da, tab[k][1] + side * de)
    c = printed["cond"]
    kin = Kinetics(tab, cfg.k1_factor, cfg.exponential, cfg.eq10_ph2)
    return kin.chain(c["T"], c["pco"] + 0.005 * side, c["ph2"] - 0.005 * side)


# --------------------------------------------------------------------------- figures of the paper (digitised)
def figure6(printed, case):
    """Drawn and measured rates and ratios of one case of Fig. 6, n = 1 to 15, and its row in Table S1."""
    f = printed["fig6"]
    f = f[f["case"] == case]
    out = {k: f[c].to_numpy(dtype=float) for k, c in (
        ("drawn", "rate_calc_mol_gcat_h"), ("measured", "rate_exp_mol_gcat_h"),
        ("opr_drawn", "opr_calc"), ("opr_measured", "opr_exp"))}
    out["row"] = printed["cond"]["id"].index(FIG6[case])
    return out


def _rates_of(kin, cond, i, site_limit, water=1.0):
    pw = water * cond["pco"][i] * cond["X"][i] / (1 - cond["X"][i])
    return kin.rates(cond["T"][i], cond["pco"][i], cond["ph2"][i], pw, site_limit=site_limit)


def slope_factor(printed, cfg, drawn, i):
    """Factor on k1 P_CO that gives the slope of a drawn curve (n = 3 to 15, level free), and its rms ln."""
    cond = printed["cond"]

    def misfit(lf):
        kin = kinetics(printed, cfg, cfg.k1_factor * float(np.exp(lf[0])))
        d = np.log(drawn / _rates_of(kin, cond, i, ALL).product[0])[2:]
        return d - d.mean()

    fit = least_squares(misfit, [-0.2], xtol=1e-12, ftol=1e-14, gtol=1e-14)
    return float(np.exp(fit.x[0])), float(np.std(fit.fun)), float(np.std(misfit([0.0])))


def drawn_carbon(printed, cfg, case, limit):
    """C1 to C15 carbon of a drawn curve; for a higher ``limit`` the curve continued with its own slope factor."""
    f = figure6(printed, case)
    n = np.arange(1, 16)
    inside = float((n * f["drawn"]).sum())
    if limit == 15:
        return inside
    fac, _, _ = slope_factor(printed, cfg, f["drawn"], f["row"])
    r = _rates_of(kinetics(printed, cfg, cfg.k1_factor * fac), printed["cond"], f["row"], ALL)
    level = np.exp(np.log(f["drawn"] / r.product[0])[2:].mean())
    return float(level * r.co(limit)[0])


def fig5b(printed, reading, species="CO"):
    """Markers of Fig. 5b, columns calculated and experimental, from the ``first`` or ``second`` reading."""
    t = printed["fig5b"][reading]
    t = t[t["species"] == species]
    return t[["calculated_mol_gcat_h", "experimental_mol_gcat_h"]].to_numpy(dtype=float)


def candidates(printed, cfg, case, reading):
    """Fig. 5b markers that share the converted CO of a case within the rounding of Table S1 and one pixel."""
    c, i = printed["cond"], printed["cond"]["id"].index(FIG6[case])
    e = converted(c, cfg)[i]
    window = e * (0.05 / c["W"][i] + 0.05 / c["X_percent"][i]) + 3.4e-4
    p = fig5b(printed, reading)
    p = p[np.argsort(np.abs(p[:, 1] - e))]
    return p[:max(1, int((np.abs(p[:, 1] - e) < window).sum()))]       # at least the nearest marker


def match_fig5b(printed, cfg, calc, window=7e-4):
    """Pair the 24 CO markers with the 24 conditions by the experimental coordinate; ln(drawn/calculated).

    Within the window the pairing that is kindest to ``calc`` is taken.
    """
    p, ex = fig5b(printed, "second"), converted(printed["cond"], cfg)
    near = np.abs(p[:, 1][None] - ex[:, None]) < window
    cost = np.where(near, np.log(p[:, 0][None] / calc[:, None]) ** 2, 1e3)
    a, b = linear_sum_assignment(cost)
    if cost[a, b].max() >= 1e3:
        raise RuntimeError("a marker of Fig. 5b has no condition within the window")
    return np.log(p[b, 0] / calc[a])


def pairing_min(printed, cfg, calc, window=7e-4):
    """Smallest ratio drawn/calculated over every pairing of the 24 markers with the 24 conditions that the window allows.

    For each allowed pair the pair is forced and the rest must still pair up completely.
    """
    p, ex = fig5b(printed, "second"), converted(printed["cond"], cfg)
    near = np.abs(p[:, 1][None] - ex[:, None]) < window
    ratio = p[:, 0][None] / calc[:, None]
    best = np.inf
    for i, j in zip(*np.nonzero(near)):
        rest = np.delete(np.delete(near, i, axis=0), j, axis=1)
        a, b = linear_sum_assignment(np.where(rest, 0.0, 1.0))
        if rest[a, b].all():
            best = min(best, ratio[i, j])
    return float(best)


def axis_gap(printed, cfg):
    """Largest distance between the 24 converted CO rates and the experimental axis of Fig. 5b."""
    y, e = fig5b(printed, "second")[:, 1], converted(printed["cond"], cfg)
    a, b = linear_sum_assignment((y[None] - e[:, None]) ** 2)
    return float(np.abs(y[b] - e[a]).max())


def inside_lines(calculated, experimental, half=0.3):
    """Points between the lines y = (1 -/+ half) x of a parity plot, and the smallest distance to a line."""
    r = np.asarray(experimental) / np.asarray(calculated)
    return int((np.abs(r - 1) < half).sum()), float(np.abs(np.abs(r - 1) - half).min())


# --------------------------------------------------------------------------- studies (claims of the page)
def study_share(printed, cfg):
    """Share of the carbon above the limit of the printed sums; no site balance and no water in it."""
    c = printed["cond"]
    lim = cfg.sum_limit
    ch = kinetics(printed, cfg).chain(c["T"], c["pco"], c["ph2"])
    low = kinetics(printed, cfg, cfg.k1_low).chain(c["T"], c["pco"], c["ph2"])
    s, sl = ch.share_above(lim), low.share_above(lim)
    corners = [corner_chain(printed, cfg, k) for k in (-1, 1)]
    i478 = c["id"].index("478_253")
    rich = c["h"] < 2
    rows = [c["id"].index(FIG6[k]) for k in FIG6]
    a6, a6low = ch.alpha[rows, 2:15], low.alpha[rows, 2:15]      # C3 to C15 at the three conditions of Fig. 6
    return {"share": s, "share_low": sl, "chain": ch,
            "share_fig6_493": s[next(i for i in rows if c["T"][i] == 493)],
            "share_fig6_min": s[rows].min(), "share_fig6_max": s[rows].max(),
            "alpha_fig6_min": a6.min(), "alpha_fig6_max": a6.max(),
            "alpha_fig6_low_min": a6low.min(), "alpha_fig6_low_max": a6low.max(),
            "share_min": s.min(), "share_max": s.max(),
            "share_corner_min": min(k.share_above(lim).min() for k in corners),
            "share_corner_max": max(k.share_above(lim).max() for k in corners),
            "share_low_min": sl.min(), "share_low_max": sl.max(),
            "share_low_over_half": int((sl > 0.5).sum()), "share_low_margin": np.abs(sl / 0.5 - 1).min(),
            "share_feed21_max": s[~rich].max(), "share_feed14_min": s[rich].min(),
            "alpha3": ch.alpha[i478, 2], "alpha15": ch.alpha[i478, 14],
            "alpha15_corner_min": min(k.alpha[i478, 14] for k in corners),
            "alpha15_corner_max": max(k.alpha[i478, 14] for k in corners)}


def tail_carbon(chain, N, alpha="inf"):
    """Carbon above C_N per unit [H-S] in closed form, T_N [N + (1 + b)/b] with T_N the growth out of chain N.

    It takes the growth probability above N at its limit 1/(1 + b), so it leaves out the olefins above N;
    ``alpha="N"`` takes the value at N instead (a defect for the break table).
    """
    b = chain.b if alpha == "inf" else 1 / chain.alpha[:, N - 1] - 1
    return chain.growth * chain.x[:, N - 1] * (N + (1 + b) / b)


def study_routes(printed, cfg):
    """Identities and the tail formula at the 24 conditions."""
    c = printed["cond"]
    ch = kinetics(printed, cfg).chain(c["T"], c["pco"], c["ph2"])
    full = ch.carbon(ALL)
    ratio = tail_carbon(ch, 15, cfg.tail_alpha) / (full - ch.carbon(15))
    events = ch.events(cfg.count_start)
    paraffins = (ch.par * ch.x).sum(axis=1) + ch.par[:, -1] * ch.tail0
    gap, gap_share = [], []
    for i in range(len(full)):
        T, loss = chain_by_pymrm(ch, i, loss_shift=cfg.loss_shift)
        gap.append(np.abs(T[:NMAX] / ch.x[i] - 1).max())
        q = np.arange(1, len(T) + 1) * loss * T
        gap_share.append(abs((1 - q[:15].sum() / q.sum()) / ch.share_above(15)[i] - 1))
    return {"route_gap": max(gap), "route_share_gap": max(gap_share),
            "events_gap": max(np.abs(events / full - 1).max(), np.abs((2 * events + paraffins) / ch.hydrogen(ALL) - 1).max()),
            "tail_ratio": ratio, "tail_dev": np.abs(ratio - 1).max()}


def study_absolute(printed, cfg):
    """Both sums against the converted CO of Table S1, for both site limits, with and without water."""
    c = printed["cond"]
    e = converted(c, cfg)
    group = np.isclose(c["h"], cfg.high_share_feed)
    out = {"readings": {}, "converted": e}
    for site in (ALL, 15):
        for lab, water in (("wet", cfg.water), ("dry", 0.0)):
            r = at_conditions(printed, cfg, site, water=water)
            short, full = r.co(cfg.sum_limit) / e, r.co(ALL) / e
            out["readings"][site, lab] = dict(
                short=short, full=full, inside_short=inside_lines(short, 1.0)[0], inside_full=inside_lines(full, 1.0)[0],
                h_cov=r.hydrogen_coverage, co_cov=r.co_coverage)
        a = out["readings"][site, "wet"]
        tag = "all" if site == ALL else "15"
        out |= {f"full_min_{tag}": a["full"].min(), f"full_max_{tag}": a["full"].max(),
                f"short_min_{tag}": a["short"].min(), f"short_max_{tag}": a["short"].max(),
                f"full14_min_{tag}": a["full"][group].min(), f"full14_max_{tag}": a["full"][group].max(),
                f"dry_full_min_{tag}": out["readings"][site, "dry"]["full"].min(),
                f"dry_full_max_{tag}": out["readings"][site, "dry"]["full"].max()}
    out["inside_short_max"] = max(v["inside_short"] for v in out["readings"].values())
    out["full14_min"] = min(out["full14_min_all"], out["full14_min_15"])
    rest = 1 - out["readings"][15, "wet"]["short"]      # converted CO not in the sum to C15, site limit 15
    out["lump_min"], out["lump_max"] = rest.min(), rest.max()
    return out


def study_tank(printed, cfg, sites=(ALL, 15), waters=None):
    """Conversion and heat release of the stirred tank with the short sum over those with all chains."""
    c = printed["cond"]
    heats = reaction_heats(printed["heats"])
    m = len(c["T"])
    out = {"cases": {}}
    for water in (cfg.water,) if waters is None else waters:
        for site in sites:
            for fac in (cfg.k1_factor, cfg.k1_factor * cfg.k1_low):
                cw = replace(cfg, water=water)
                kin = kinetics(printed, cfg, fac)
                X = np.array([[tank_conversion(kin, c, i, lim, site, cw) for i in range(m)]
                              for lim in (cfg.sum_limit, ALL)])
                q = np.ones_like(X)
                if cfg.heat_per_co == "enthalpies":
                    for k, lim in enumerate((cfg.sum_limit, ALL)):
                        for i in range(m):
                            pc, ph, _ = outlet(c, i, X[k, i], cw)
                            ch = kin.chain(c["T"][i], pc, ph)
                            q[k, i] = (ch.heat(heats, lim) / ch.carbon(lim))[0]
                out["cases"][site, fac, water] = dict(short=X[0], full=X[1], ratio=X[0] / X[1], heat_per_co=q,
                                                      heat=(X[0] * q[0]) / (X[1] * q[1]), excess=q[0] / q[1] - 1)
    v = list(out["cases"].values())
    q_all = [q for k in v for q in k["heat_per_co"]]
    if waters is None and cfg.heat_per_co == "enthalpies":       # the gas without water, all chains in the site balance, is a tank case of the page too
        q_all += [q for k in study_tank(printed, cfg, sites=(ALL,), waters=(0.0,))["cases"].values() for q in k["heat_per_co"]]
    return out | {"heat_co_min": min(q.min() for q in q_all), "heat_co_max": max(q.max() for q in q_all),
                  "tank_ratio_max": max(k["ratio"].max() for k in v), "tank_ratio_min": min(k["ratio"].min() for k in v),
                  "tank_heat_max": max(k["heat"].max() for k in v),
                  "heat_excess_min": min(k["excess"].min() for k in v), "heat_excess_max": max(k["excess"].max() for k in v)}


def study_figures(printed, cfg):
    """The paper's figures (digitised) against each other and against Table S4."""
    out = {"cases": {}, "axis_gap": axis_gap(printed, cfg)}
    c, e = printed["cond"], converted(printed["cond"], cfg)
    n = np.arange(1, 16)
    kin = kinetics(printed, cfg)
    for case in FIG6:
        f = figure6(printed, case)
        i = f["row"]
        base = drawn_carbon(printed, cfg, case, cfg.sum_limit)
        ratio = {rd: candidates(printed, cfg, case, rd)[:, 0] / base for rd in ("first", "second")}
        fac, rms, rms1 = slope_factor(printed, cfg, f["drawn"], i)
        r = {s: _rates_of(kin, c, i, s) for s in (ALL, 15, 17)}
        tail = data_slope_tail(f["measured"], cfg.tail_from)
        basis = f["drawn"] if cfg.deviation_basis == "drawn" else f["measured"]
        spread = {k: carbon_distribution(v) for k, v in (
            ("measured", f["measured"]), ("drawn", f["drawn"]), ("printed", r[15].product[0]))}
        out["cases"][case] = dict(
            f, sum15=base, ratio=ratio, factor=fac, factor_rms=rms, factor1_rms=rms1,
            measured=f["measured"], measured_share=float((n * f["measured"]).sum() / e[i]),
            opr=(f["opr_drawn"] / (r[ALL].olefin / r[ALL].paraffin)[0, :15])[2:10],
            dev_drawn=(np.abs(f["drawn"] - f["measured"]) / basis).mean(),
            dist={k: (np.abs(spread[k] - spread["measured"]) / spread[cfg.deviation_basis]).mean() for k in ("drawn", "printed")},
            dev={s: np.abs(1 - v.product[0] / f["measured"]).mean() for s, v in r.items()},
            carbon={s: float((n * v.product[0]).sum() / (n * f["measured"]).sum()) for s, v in r.items()},
            tail_share=tail, model=r)
    k = list(out["cases"].values())
    dev = np.mean([v["dev_drawn"] for v in k])
    fig_dev = np.mean([np.abs(1 - _rates_of(kin, c, v["row"], cfg.fig_site).product[0] / v["measured"]).mean() for v in k])
    X = np.array([c["X"][v["row"]] for v in k])
    ms = np.array([v["measured_share"] for v in k])
    share = kin.chain(c["T"], c["pco"], c["ph2"]).share_above(cfg.sum_limit)[[v["row"] for v in k]]
    ceiling, ceiling_c = 1 - ms, 1 - ms / (1 + cfg.closure / X)     # all the rest above C15; converted CO low by closure x fed CO
    hot = np.array([name != "478K" for name in out["cases"]])
    return out | {
        "ceiling": ceiling, "ceiling_closure": ceiling_c, "model_share_fig6": share,
        "ceiling_min": ceiling.min(), "ceiling_max": ceiling.max(),
        "ceiling_excess_min": (share - ceiling)[hot].min(), "ceiling_excess_closure_min": (share - ceiling_c)[hot].min(),
        "fig5b_ratio_min": min(v["ratio"][rd].min() for v in k for rd in ("first", "second")),
        "measured_share_min": min(v["measured_share"] for v in k), "measured_share_max": max(v["measured_share"] for v in k),
        "tail_data_min": min(v["tail_share"] for v in k), "tail_data_max": max(v["tail_share"] for v in k),
        "dist_printed_max": max(v["dist"]["printed"] for v in k), "dist_drawn_max": max(v["dist"]["drawn"] for v in k),
        "slope_factor_478": out["cases"]["478K"]["factor"],
        "opr_dev": max(np.abs(v["opr"] - 1).max() for v in k),
        "dev_drawn": dev, "dev_s4": fig_dev, "dev_gap": abs(fig_dev - dev)}


def carbon_distribution(rates):
    """Share of each carbon number in the C1 to C15 carbon; the site balance cancels in it."""
    q = np.arange(1, 16) * rates
    return q / q.sum()


def data_slope_tail(measured, first):
    """Share of the carbon above C15 when the measured slope from ``first`` to C15 is continued."""
    n = np.arange(1, 16)
    a = np.exp(np.polyfit(n[first - 1:], np.log(measured[first - 1:]), 1)[0])
    tail = measured[14] * a * (15 / (1 - a) + 1 / (1 - a) ** 2)
    return float(tail / ((n * measured).sum() + tail))


def worst_factor(printed, cfg, site_limit):
    """Largest factor between the 45 drawn rates of Fig. 6 and Table S4 for one site limit."""
    kin = kinetics(printed, cfg)
    f = [figure6(printed, case) for case in FIG6]
    d = [np.log(v["drawn"] / _rates_of(kin, printed["cond"], v["row"], site_limit).product[0]) for v in f]
    return float(np.exp(np.abs(np.concatenate(d)).max()))


def study_site_limit(printed, cfg, limits=(*range(3, NMAX + 1), ALL)):
    """The site limit that brings Table S4 closest to the drawn curves of Fig. 6."""
    w = {s: worst_factor(printed, cfg, s) for s in limits}
    best = min(w, key=w.get)
    return {"worst": w, "best_limit": best, "best_worst_factor": w[best]}


def study_fig5b(printed, cfg):
    """Fig. 5b against both sums of Table S4 for the four readings (site limit, water)."""
    out = {"fig5b": {}, "fig5b_any": {}}
    for site in (ALL, 15):
        for water in (1.0, 0.0):
            r = at_conditions(printed, cfg, site, water=water)
            out["fig5b_any"][site, water] = pairing_min(printed, cfg, r.co(cfg.sum_limit))
            out["fig5b"][site, water] = (np.exp(match_fig5b(printed, cfg, r.co(cfg.sum_limit))),
                                         np.exp(match_fig5b(printed, cfg, r.co(ALL))))
    out["fig5b_short_min"] = min(v[0].min() for v in out["fig5b"].values())
    out["fig5b_any_min"] = min(out["fig5b_any"].values())
    for sp in ("CO", "H2"):
        p = fig5b(printed, "second", sp)
        out[f"fig5b_inside_{sp}"], out[f"fig5b_margin_{sp}"] = inside_lines(p[:, 0], p[:, 1], cfg.line)
    return out


def study_law(printed, cfg):
    """The advice "a rate fitted to the measured consumption": a power law, each point predicted without itself.

    ln(converted CO) = a0 - E/(R T) + m ln P_CO + k ln P_H2 at the 24 conditions of Table S1.
    """
    c = printed["cond"]
    y = np.log(converted(c, cfg))
    col = {"T": 1e3 / c["T"] - 1e3 / 493.0, "pco": np.log(c["pco"]), "ph2": np.log(c["ph2"])}
    A = np.column_stack([np.ones_like(y)] + [col[k] for k in cfg.law_terms])
    coef = np.linalg.lstsq(A, y, rcond=None)[0]

    def without(out):
        """Predicted over measured rate at the points ``out`` from a fit to the others."""
        return np.exp(A[out] @ np.linalg.lstsq(A[~out], y[~out], rcond=None)[0] - y[out])

    ratio = np.concatenate([without(np.arange(len(y)) == i) for i in range(len(y))])
    groups = {f"{T:.0f} K": without(c["T"] == T) for T in (478.0, 493.0, 503.0)}
    groups |= {f"H2/CO {h}": without(c["h"] == h) for h in (1.4, 2.1)}
    return {"law_coef": coef, "law_ratio": ratio, "law_groups": groups, "law_min": ratio.min(), "law_max": ratio.max(),
            "law_group_min": min(v.min() for v in groups.values()), "law_group_max": max(v.max() for v in groups.values())}


def tank_unsolved(printed, cfg, site=15, water=0.0):
    """Stirred tank with the full sum, no water: conditions without a root, and short over full elsewhere.

    One entry per factor on k1 (printed, lowered); ``none`` counts the conditions where the balance has no root
    (the sum uses up a reactant), ``ratio`` is the conversion with the short sum over that with the full sum
    where both exist.
    """
    c, cw = printed["cond"], replace(cfg, water=water)
    out = {}
    for fac in (cfg.k1_factor, cfg.k1_factor * cfg.k1_low):
        kin, none, ratio = kinetics(printed, cfg, fac), [], []
        for i in range(len(c["T"])):
            roots = tank_roots(kin, c, i, ALL, site, cw)["roots"]
            if len(roots) == 0:
                none.append(c["id"][i])
            else:
                ratio.append(tank_conversion(kin, c, i, cfg.sum_limit, site, cw) / tank_conversion(kin, c, i, ALL, site, cw))
        out[fac] = dict(none=none, ratio=np.array(ratio))
    return out


# Constants of the lumped rate -R(H2+CO) = a P_H2 P_CO / (1 + b P_CO)^2 of page C2.7 (Yates and Satterfield 1991,
# another cobalt catalyst): a in mmol/(min g MPa^2), b in 1/MPa, at 220 and 240 C; ln a and ln b linear in 1/T.
YS = dict(T1=493.15, T2=513.15, a1=53.11, a2=75.76, b1=22.26, b2=11.61)


def study_substitute(printed, cfg):
    """Two stand-ins for a measured CO consumption, against the converted CO at the 24 conditions.

    The constants of C2.7 as published, and the form of that rate refitted to the Todic conditions with feed ratio 1.4
    left out and used there. ``ys_spread`` is the spread of the predicted ratio among fits from different starts
    that end within 1e-6 of the best sum of squares.
    """
    c = printed["cond"]
    e = converted(c, cfg)
    x = 1 / YS["T1"] - 1 / c["T"]
    d = 1 / YS["T1"] - 1 / YS["T2"]
    a, b = (YS[k + "1"] * np.exp(np.log(YS[k + "2"] / YS[k + "1"]) / d * x) for k in ("a", "b"))
    co = a * c["pco"] * c["ph2"] / (1 + b * c["pco"]) ** 2 * 60 / 1000 / (1 + cfg.usage)     # mol CO/(g h)
    r27 = co / e
    t493 = c["T"] == 493.0
    u, lny = 1e3 * (1 / 493.0 - 1 / c["T"]), np.log(e)

    def form(p, m):
        s = p[0] + p[1] * u[m] + np.log(c["pco"][m] * c["ph2"][m])
        return s - 2 * np.log1p(np.exp(p[2] + p[3] * u[m]) * c["pco"][m]) if cfg.ys_inhibition else s

    starts = list(itertools.product((-3.0, 0.0, 3.0), (0.0, 10.0, 20.0), (-1.0, 1.0, 2.5), (-5.0, 0.0, 5.0)))

    def refit(out):
        """Form refitted to the conditions not in ``out``, predicted over measured at ``out``, from many starts."""
        fits = []
        for s0 in starts:
            f = least_squares(lambda p: np.r_[form(p, ~out) - lny[~out], 1e-3 * p[3]], s0, max_nfev=400)
            fits.append((f.cost, np.exp(form(f.x, out) - lny[out])))
        best = min(f[0] for f in fits)
        near = np.array([q for cost, q in fits if cost < best + 1e-6])
        return near[np.argmin([cost for cost, q in fits if cost < best + 1e-6])], near

    ratio, near = refit(c["h"] < 2)
    groups = [c["h"] > 2] + [c["T"] == T for T in (478.0, 493.0, 503.0)]       # the other splits of study_law
    others = np.concatenate([refit(g)[0] for g in groups])
    allsplits = np.concatenate([ratio, others])
    return {"c27_ratio": r27, "c27_min": r27.min(), "c27_max": r27.max(),
            "c27_493_min": r27[t493].min(), "c27_493_max": r27[t493].max(),
            "ys_ratio": ratio, "ys_min": ratio.min(), "ys_max": ratio.max(), "ys_starts": len(near), "ys_total": len(starts),
            "ys_all_min": allsplits.min(), "ys_all_max": allsplits.max(),
            "ys_spread": max(np.ptp(near.min(axis=1)), np.ptp(near.max(axis=1)))}


REFIT = ("k1", "k5", "k5M", "k6", "k6E", "dE")


def study_refit(printed, cfg):
    """How far the measured C1 to C15 rates fix the share: refit of the constants behind the growth probability.

    Factors on k1, k5, k5M, k6, k6E and dE, fitted to the 45 measured total rates and the olefin/paraffin
    ratios for n = 2 to 11 of Fig. 6, relative residuals, one fit per site limit.
    """
    c = printed["cond"]
    cases = [figure6(printed, case) for case in FIG6]
    out = {}
    for site in (15, ALL):
        def model(x):
            t = dict(printed["table"])
            for name, lf in zip(REFIT, x):
                A, E = t[name]
                t[name] = (A, E * np.exp(lf)) if name == "dE" else (A * np.exp(lf), E)
            return Kinetics(t, cfg.k1_factor, cfg.exponential, cfg.eq10_ph2)

        def misfit(x, site=site):
            res = []
            for f in cases:
                r = _rates_of(model(x), c, f["row"], site)
                res.append((r.product[0] / f["measured"] - 1) / 7)
                res.append(((r.olefin / r.paraffin)[0, 1:11] / f["opr_measured"][1:11] - 1) / 6)
            res = np.concatenate(res)
            return res[np.isfinite(res)]

        fit = least_squares(misfit, np.zeros(len(REFIT)), x_scale=0.1, xtol=1e-12, ftol=1e-13, gtol=1e-13)
        kin = model(fit.x)
        s = kin.chain(c["T"], c["pco"], c["ph2"]).share_above(cfg.sum_limit)
        dev = np.mean([np.abs(1 - _rates_of(kin, c, f["row"], site).product[0] / f["measured"]).mean() for f in cases])
        out[site] = dict(success=fit.success, factors=np.exp(fit.x), share=s, dev=dev)
    return {"refit": out, "refit_share_min": min(v["share"].min() for v in out.values()),
            "refit_share_max": max(v["share"].max() for v in out.values()),
            "refit_dev_max": max(v["dev"] for v in out.values())}


STUDIES = {"share": study_share, "routes": study_routes, "absolute": study_absolute, "tank": study_tank,
           "figures": study_figures, "site": study_site_limit, "fig5b": study_fig5b, "refit": study_refit,
           "law": study_law, "substitute": study_substitute}


def run(printed, cfg, names=tuple(STUDIES)):
    """Run the named studies with one configuration."""
    return {k: STUDIES[k](printed, cfg) for k in names}


# --------------------------------------------------------------------------- the check table
def check_rows(printed):
    """Every row of data/check_values.csv from the functions above."""
    cfg = Config()
    return {**_check_printed(printed, cfg), **_check_absolute(printed, cfg), **_check_figures(printed, cfg),
            **_check_tank(printed, cfg)}


def _check_printed(printed, cfg):
    ids, v = printed["cond"]["id"], {}
    r = at_conditions(printed, cfg, ALL)
    ch = r.chain
    cols = {"rco_meas": converted(printed["cond"], cfg), "alpha_inf": 1 / (1 + ch.b), "rco15": r.co(15), "rco": r.co(ALL),
            "share15": ch.share_above(15), "rh2": r.h2(ALL), "rh2_15": r.h2(15)}
    for name, col in cols.items():
        v |= {f"{name}_{i}": x for i, x in zip(ids, col)}
    k = ids.index("478_253")
    T = printed["cond"]["T"][k]
    one = {"b": ch.b[k], "o3": ch.ole[k, 2] / ch.par[k, 2], "c": -printed["table"]["dE"][1] / (R_GAS * T), "S": r.vacant[k],
           "thH": r.hydrogen_coverage[k], "thCO": r.co_coverage[k], "x15": ch.x[k, 14], "X_all": ch.population(ALL)[k]}
    for n in (1, 2, 3, 15):
        one |= {f"alpha{n}": ch.alpha[k, n - 1], f"rpar{n}": r.paraffin[k, n - 1], f"role{n}": r.olefin[k, n - 1]}
    v |= {f"{name}_478_253": x for name, x in one.items() if name != "role1"}
    for side, s, t in ((-1, "M", "lo"), (1, "P", "hi")):
        a = corner_chain(printed, cfg, side)
        v |= {f"share15_min_corner{s}": a.share_above(15).min(), f"alpha15_478_{t}": a.alpha[k, 14],
              f"alpha3_478_{t}": a.alpha[k, 2]}
    v["share15_min_noexp"] = study_share(printed, replace(cfg, exponential=False))["share_min"]
    v["tail_ratio_max"] = max(tail_carbon(ch, 15) / (ch.carbon(ALL) - ch.carbon(15)))
    return v


def _check_absolute(printed, cfg):
    v, e = {}, converted(printed["cond"], cfg)
    for site in (ALL, 15):
        for water in (1, 0):
            r, tag = at_conditions(printed, cfg, site, water=water), f"{site}_{water}"
            v[f"r15_meas_max_{tag}"], v[f"full_meas_max_{tag}"] = (r.co(15) / e).max(), (r.co(ALL) / e).max()
            v[f"fig5b_over_r15_min_{tag}_dig"] = np.exp(match_fig5b(printed, cfg, r.co(15))).min()
            v[f"fig5b_over_full_rms_{tag}_dig"] = np.sqrt((match_fig5b(printed, cfg, r.co(ALL)) ** 2).mean())
    return v


def _check_figures(printed, cfg):
    v, c = {}, printed["cond"]
    for case, k in study_figures(printed, cfg)["cases"].items():
        q = k["drawn"] / k["model"][ALL].product[0]
        kin = kinetics(printed, cfg, k["factor"])
        i = k["row"]
        v |= {f"drawn_over_printed_min_{case}_dig": q.min(), f"drawn_over_printed_max_{case}_dig": q.max(),
              f"k1factor_{case}_dig": k["factor"], f"measured15_{case}_dig": k["measured_share"],
              f"share15_curves_{case}_dig": kin.chain(c["T"][i], c["pco"][i], c["ph2"][i]).share_above(15)[0]}
        for rd in ("first", "second"):
            v |= {f"fig5b_over_fig6_{case}_{rd}_dig": k["ratio"][rd][0], f"fig5b_over_fig6_min_{case}_{rd}_dig": k["ratio"][rd].min()}
    top = printed["fig5a"].groupby("group")["calculated_mol_gcat_h"].max()
    v["ceiling_fig5a_dig"] = top["CH4"] + 4 * top["C2-4"] + 15 * top["C5-15"]
    return v


def _check_tank(printed, cfg):
    v, ids = {}, printed["cond"]["id"]
    t = study_tank(printed, replace(cfg, k1_low=0.79))["cases"]
    for lab, key in (("printed", (ALL, 1.0, 1.0)), ("site_limit_15", (15, 1.0, 1.0)), ("k1_x_0.79", (ALL, 0.79, 1.0))):
        v |= {f"tank_ratio_max_{lab}": t[key]["ratio"].max(), f"tank_ratio_min_{lab}": t[key]["ratio"].min()}
    a = t[ALL, 1.0, 1.0]
    v |= {f"tank_x15_{i}": x for i, x in zip(ids, a["short"])} | {f"tank_x_{i}": x for i, x in zip(ids, a["full"])}
    kin = kinetics(printed, cfg)
    long = np.array([tank_conversion(kin, printed["cond"], i, 55, ALL, cfg) for i in range(len(ids))])
    v["tank_ratio_min_C55"] = (long / a["full"]).min()
    return v

"""Printed rate laws of methanol synthesis in the isothermal tubes of Slotboom et al. (2020).

Contents: the rate laws with their printed constants (`LAWS`), the measured runs (`runs_from_table`),
all tubes of a law solved together with pymrm (`TubeBank`) or by LSODA (`tubes_lsoda`), the equilibrium,
a mixed tank, the scores, and two functions for reuse: `predict` and `calibrate`.

Units: temperature K, pressure and fugacity bar, rates mol/(s kg catalyst), flows mol/s, catalyst kg.
Species order: CO2, CO, H2, CH3OH, H2O, N2. Reactions: CO2 + 3 H2 = CH3OH + H2O ("methanol"),
CO2 + H2 = CO + H2O ("shift"), CO + 2 H2 = CH3OH ("CO route").
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from pymrm import NumJac, construct_convflux_upwind, construct_div, newton

R = 8.314  # J/(mol K), as in Graaf et al. (1988), p. 3194
SPECIES = ("CO2", "CO", "H2", "CH3OH", "H2O", "N2")
CO2, CO, H2, M, W, N2 = range(6)
#: stoichiometry, one row per reaction: methanol from CO2, reverse shift, methanol from CO
NU = np.array([[-1, 0, -3, 1, 1, 0], [-1, 1, -1, 0, 1, 0], [0, -1, -2, 1, 0, 0]], float)
TRACE = 5e-5  # mole fraction given to a product that is absent from the feed (Slotboom et al., p. 8: 50 ppm)
T_FLOW, P_FLOW = 293.0, 1e5  # K, Pa: reference state of the printed flows (Slotboom et al., p. 2)
BED = {"Ljubljana": np.pi / 4 * 6.35e-3**2 * 3.16e-2, "Twente": np.pi / 4 * 3e-3**2 * 0.28}  # m3 (p. 7)


# --------------------------------------------------------------------------- equilibrium constants
def keq_graaf(T):
    """Kp of methanol from CO2 (bar^-2) and of the reverse shift (-): Vanden Bussche and Froment (1996), p. 5."""
    return 10 ** (3066 / T - 10.592), 10 ** (-2073 / T + 2.029)


def keq_corrigendum(T):
    """The same two constants as printed in the corrigendum of Seidel et al. (2020), Eqs. 2 and 3."""
    lg = np.log10(T)
    return (10 ** (15.0921 + 1581.7 / T - 8.7639 * lg + 2.1105e-3 * T - 1.9303e-7 * T**2),
            10 ** (1.2777 - 2167 / T + 0.5194 * lg - 1.037e-3 * T + 2.331e-7 * T**2))


# --------------------------------------------------------------------------- fugacity coefficients
def srk(y, T, p, crit):
    """Soave-Redlich-Kwong fugacity coefficients without binary interaction.

    Parameters
    ----------
    y : ndarray, shape (..., 6)
        Mole fractions.
    T, p : ndarray, shape (...)
        Temperature (K) and pressure (bar).
    crit : ndarray, shape (3, 6)
        Critical temperature (K), critical pressure (bar) and acentric factor.
    """
    tc, pc, om = crit
    T, p = np.asarray(T)[..., None], np.asarray(p)[..., None]
    m = 0.480 + 1.574 * om - 0.176 * om**2
    sa = np.sqrt(0.42748 * p / pc) * (tc / T) * (1 + m * (1 - np.sqrt(T / tc)))  # sqrt(A_i)
    b = 0.08664 * (p / pc) * (tc / T)  # B_i
    sm, bm = (y * sa).sum(-1, keepdims=True), (y * b).sum(-1, keepdims=True)
    am, z = sm**2, np.ones_like(sm)
    for _ in range(12):  # Newton from the ideal gas: the vapour root
        z = z - (z**3 - z**2 + (am - bm - bm**2) * z - am * bm) / (3 * z**2 - 2 * z + am - bm - bm**2)
    return np.exp(b / bm * (z - 1) - np.log(z - bm) - am / bm * (2 * sa / sm - b / bm) * np.log(1 + bm / z))


# --------------------------------------------------------------------------- the rate laws
@dataclass(frozen=True)
class Law:
    """A printed rate law and what its authors state about it.

    Attributes
    ----------
    form : callable
        ``form(constants, f, T, Kc, Kr) -> (r_methanol, r_shift, r_COroute)`` with ``f`` a sequence of fugacities.
    c : dict
        The printed constants.
    T_range, p_range : tuple or None
        Range of the data behind the constants (K, bar), None where it was not read.
    co2_share_max : float
        Largest CO2/(CO + CO2) in those data.
    """

    key: str
    label: str
    form: Callable
    c: dict
    catalyst: str
    source: str
    T_range: tuple | None = None
    p_range: tuple | None = None
    co2_share_max: float = 1.0
    fitted_here: bool = False

    def rates(self, f, T, keq=keq_graaf, factors=(1.0, 1.0)):
        """Rates, stacked on the last axis; ``factors`` multiply both methanol routes and the shift."""
        rc, rb, ra = self.form(self.c, f, T, *keq(T))
        return np.stack(np.broadcast_arrays(factors[0] * rc, factors[1] * rb, factors[0] * ra), -1)

    def edited(self, **c):
        """The same law with some constants replaced."""
        return replace(self, c={**self.c, **c})

    def at(self, T):
        """The same law with its Arrhenius constants evaluated at `T`, for many calls at one temperature."""
        if self.form is form_seidel:
            return self
        return self.edited(**{n: _arr(v, T) for n, v in self.c.items() if isinstance(v, tuple)})

    def outside(self, T, p, feed):
        """Reasons why a condition lies outside the data behind the constants (list of strings)."""
        out = []
        if self.T_range is None:
            out.append("the range of its data was not read")
        else:
            (tl, th), (pl, ph) = self.T_range, self.p_range
            if np.min(T) < tl - 0.5 or np.max(T) > th + 0.5:
                out.append(f"temperature outside {tl:.0f} to {th:.0f} K")
            if np.min(p) < pl or np.max(p) > ph:
                out.append(f"pressure outside {pl:g} to {ph:g} bar")
        feed = np.atleast_2d(feed)
        share = np.max(feed[:, CO2] / (feed[:, CO2] + feed[:, CO]))
        if share > self.co2_share_max + 1e-3:
            out.append(f"CO2/(CO + CO2) above {self.co2_share_max:g}")
        return out


def _arr(c, T):
    """Arrhenius constant a exp(e/RT) from the pair (a, e); an array is a constant that was evaluated before."""
    if isinstance(c, np.ndarray):
        return c
    a, e = c
    return a * np.exp(e / (R * T))


def form_graaf(c, f, T, kc, kr):
    """Graaf et al. (1988), Eqs. 43 to 45; without the CO route also Nestler et al. (2020), Eqs. 8 and 9."""
    s = c["unit"]  # Pa per bar or 1
    a, b, h, m, w = (s * f[i] for i in (CO2, CO, H2, M, W))
    kcs = kc / s**2
    k1, k2, K1, K2, K3 = (_arr(c[n], T) for n in ("k1", "k2", "K1", "K2", "K3"))
    den = (1 + K1 * b + K2 * a) * (np.sqrt(h) + K3 * w)
    ra = _arr(c["k3"], T) * K1 * (b * h**1.5 - m * kr / (np.sqrt(h) * kcs)) / den if "k3" in c else 0.0
    return k1 * K2 * (a * h**1.5 - m * w / (h**1.5 * kcs)) / den, k2 * K2 * (a * h - w * b / kr) / den, ra


def form_bussche(c, f, T, kc, kr):
    """Vanden Bussche and Froment (1996), Eq. 3 with Table 2."""
    a, b, h, m, w = (f[i] for i in (CO2, CO, H2, M, W))
    beta = 1 / (1 + c["K_wh"] * w / h + _arr(c["K_h"], T) * np.sqrt(h) + _arr(c["K_w"], T) * w)
    return (_arr(c["k5"], T) * (a * h - w * m / (h**2 * kc)) * beta**3,
            _arr(c["k1"], T) * (a - w * b / (h * kr)) * beta, 0.0)


def reduced_share(c, f, T):
    """phi of Seidel et al.: share of reduced sites at steady state (corrigendum, Eq. 22 with its -0.1)."""
    q = np.sqrt(np.exp(-c["dG"] / (R * T)) * f[H2] * f[CO] / (f[W] * f[CO2]))
    return q / (1 + q) - c["offset"]


def form_seidel(c, f, T, kc, kr):
    """Simplified law of Seidel et al. (2018) in the form of their corrigendum (2020), Eqs. 11 to 16."""
    a, b, h, m, w = (f[i] for i in (CO2, CO, H2, M, W))
    k = {n: np.exp(c[n][0] - c[n][1] * (523.15 / T - 1)) for n in ("k1", "k2", "k3")}
    phi = reduced_share(c, f, T)
    ox = 1 / (1 + c["K_co"] * b)
    hy = 1 / (1 + c["K_h"] * np.sqrt(h))
    red = 1 / (1 + c["K_wh"] * w / h + c["K_co2"] * a + c["K_w"] * w)
    site = phi / (1 - phi) if c["shift_site"] == "phi/(1-phi)" else phi * (1 - phi)
    return (phi**2 * k["k2"] * (a * h**2 - m * w / (h * kc)) * red**2 * hy**4,
            site * k["k3"] * (a - b * w / (h * kr)) * red * ox,
            (1 - phi) * k["k1"] * (b * h**2 - m * kr / kc) * ox * hy**4)


def form_slotboom(c, f, T, kc, kr):
    """Six-parameter law of Slotboom et al. (2020), Table 9."""
    a, b, h, m, w = (f[i] for i in (CO2, CO, H2, M, W))
    th = 1 / (c["k_h"] * np.sqrt(h) + c["k_w"] * w + m)
    return (_arr(c["k1"], T) * (a * h**2 - m * w / (h * kc)) * th**2,
            _arr(c["k2"], T) * (a * np.sqrt(h) - b * w / (np.sqrt(h) * kr)) * th, 0.0)


_BAR, _PA = 1.0, 1e5
_SEIDEL = dict(k1=(-4.7636, 26.1883), k2=(-3.4112, 3.4470), k3=(-5.7239, 23.4744), K_h=1.1665, K_w=0.0297,
               K_wh=0.0297 * 1.60e3 / 1.1665**2, K_co=0.1470, K_co2=0.04712)
_NESTLER = "Nestler et al. (2020)"
LAWS = {q.key: q for q in (
    Law("seidel", "Seidel 2018, corrigendum 2020", form_seidel,
        dict(_SEIDEL, dG=11348.0 - 7693.0, offset=0.1, shift_site="phi/(1-phi)"),
        "BASF S3-86", "Table 5 (p. 136); corrigendum Eqs. 11-16, 31, 32", (503.15, 533.15), (30, 60)),
    Law("henkel_berty", "Henkel 2011, Berty reactor", form_graaf,
        dict(unit=_PA, k1=(4.629e-4, -47472.0), k2=(12.975, -60609.0), K1=(2.743e-17, 108082.0),
             K2=(1.935e-4, 0.0), K3=(5.797e-14, 112322.0)),
        "Suedchemie (Clariant)", f"{_NESTLER}, Table 2 (p. 4)", (463.15, 563.15), (50, 75), 0.57),
    Law("henkel_fixed", "Henkel 2011, fixed bed", form_graaf,
        dict(unit=_PA, k1=(3.172e-4, -45893.0), k2=(2.021e6, -112322.0), K1=(2.420e-14, 81976.0),
             K2=(1.000e-4, 0.0), K3=(1.040e-8, 61856.0)),
        "Suedchemie (Clariant)", f"{_NESTLER}, Table 2 (p. 4)", (483.15, 523.15), (30, 60), 0.93),
    Law("graaf1988", "Graaf 1988", form_graaf,
        dict(unit=_BAR, k1=(4.36e2, -65200.0), k2=(7.31e8, -123400.0), k3=(2.69e7, -109900.0),
             K1=(7.99e-7, 58100.0), K2=(1.02e-7, 67400.0), K3=(4.13e-11, 104500.0)),
        "Haldor Topsoe MK-101", "Eqs. 43-51 (p. 3192)", (483.5, 516.7), (15, 50), 0.80),
    Law("graaf1990", "Graaf 1990", form_graaf,
        dict(unit=_BAR, k1=(1.09e5, -87500.0), k2=(9.64e11, -152900.0), k3=(4.89e7, -113000.0),
             K1=(2.16e-5, 46800.0), K2=(7.05e-7, 61700.0), K3=(6.37e-9, 84000.0)),
        "not read", f"{_NESTLER}, Table 6 (p. 10)"),
    Law("nestler", "Nestler 2020", form_graaf,
        dict(unit=_PA, k1=(5.411e-4, -45458.0), k2=(24.701, -54970.0), K1=(3.321e-18, 109959.0),
             K2=(8.262e-6, 0.0), K3=(6.430e-14, 119570.0)),
        "Clariant (data of Park et al.)", "Table 4 (p. 6)", (493.15, 613.15), (50, 90)),
    Law("bussche", "Vanden Bussche 1996", form_bussche,
        dict(k5=(1.07, 36696.0), k1=(1.22e10, -94765.0), K_wh=3453.38, K_h=(0.499, 17197.0), K_w=(6.62e-11, 124119.0)),
        "ICI 51-2", "Eq. 3, Table 2 (p. 6)", (453.15, 553.15), (15, 51)),
    Law("slotboom", "Slotboom 2020 (fitted to these runs)", form_slotboom,
        dict(k1=(7.414e14, -166000.0), k2=(1.111e19, -203700.0), k_h=1.099, k_w=126.4),
        "Johnson Matthey CP-488 and BASF S3-86", "Table 9 (p. 14)", (451.0, 533.15), (20, 60), fitted_here=True),
)}
#: the seven laws that were not fitted to the 94 runs, and the six of them other than Seidel's
FREE = tuple(k for k, q in LAWS.items() if not q.fitted_here)
SIX = tuple(k for k in FREE if k != "seidel")

#: Other prints of the Seidel law, and the sets that Slotboom et al. refitted to 234 runs that include these 94
SEIDEL_2018 = replace(LAWS["seidel"].edited(dG=1134.8 - 769.3, offset=0.0, shift_site="phi*(1-phi)"),
                      key="seidel_2018print", label="Seidel, print of 2018")
SEIDEL_SI = replace(LAWS["seidel"].edited(dG=1134.8 - 769.3), key="seidel_SI",
                    label="Seidel, sites of 2020, energies of 2018 (SI Table B.4)")
_POOL = dict(T_range=(451.0, 533.15), p_range=(20, 60), catalyst="Johnson Matthey CP-488 and BASF S3-86", fitted_here=True, co2_share_max=1.0)
REFITTED = {
    "bussche_refit": replace(LAWS["bussche"], key="bussche_refit", label="Bussche form, refitted (SI Table B.3)", source="SI Table B.3", **_POOL,
                             c=dict(k5=(0.1749, 44450.0), k1=(1.446e12, -122600.0), K_wh=3322.0, K_h=(0.7089, 8526.0), K_w=(1.587e-7, 93410.0))),
    "seidel_refit": replace(LAWS["seidel"], key="seidel_refit", label="Seidel form, refitted (SI Table B.4)", source="SI Table B.4", **_POOL,
                            c=dict(k1=(-6.746, 35.50), k2=(-4.613, 22.26), k3=(-5.277, 37.02), K_h=0.6433, K_w=0.7283, K_wh=50.99,
                                   K_co=0.2075, K_co2=0.0, dG=85.34, offset=0.1, shift_site="phi/(1-phi)")),
    "graaf_refit": replace(LAWS["graaf1988"], key="graaf_refit", label="Graaf form, refitted (SI Table B.2, b of the shift)", source="SI Table B.2", **_POOL,
                           c=dict(unit=_BAR, k1=(604.5, -52130.0), k2=(3.590e10, -14380.0 * R), k3=(5.970e12, -122000.0),
                                  K1=(2.916e-7, 3694.0), K2=(3.493e-8, 66310.0), K3=(1.438e-9, 106200.0))),
}
#: The 1996 constants with the two energies of Mignard and Pritchard (2008), Appendix A, and the prefactors of 1996: a reading of
#: this page. It does not redraw their Fig. A2, so it is not a law that they are known to have used.
ADJUSTED = replace(LAWS["bussche"].edited(k5=(1.07, 40000.0), k1=(1.22e10, -98084.0)), key="bussche_adjusted",
                   label="Vanden Bussche 1996, energies of Mignard and Pritchard 2008, prefactors of 1996 (a reading of this page)",
                   catalyst="ICI 51-2; energies changed to match data of Klier et al. (1982)",
                   source="energies: Mignard and Pritchard (2008), Appendix A (p. 485)", p_range=(15, 75))
#: Graaf form refitted by Bisotti et al.; the data behind it were not read
BISOTTI = replace(LAWS["graaf1988"], key="bisotti", label="Graaf form, refitted by Bisotti et al. (2022, Table 7)", catalyst="not read",
                  source="Bisotti et al. (2022), Table 7 (p. H)", T_range=None, p_range=None, co2_share_max=1.0,
                  c=dict(unit=_BAR, k1=(9.205e1, -45889.0), k2=(4.241e13, -149856.0), k3=(2.240e7, -106729.0),
                         K1=(1.540e-3, 14936.0), K2=(8.206e-9, 76594.0), K3=(3.818e-9, 97350.0)))


# --------------------------------------------------------------------------- runs
@dataclass(frozen=True)
class Runs:
    """Tubes to solve: temperature (K), pressure (bar), feed (mole fractions, (n, 6)), W/F0 (kg s/mol)."""

    T: np.ndarray
    p: np.ndarray
    feed: np.ndarray
    wf: np.ndarray

    def __len__(self):
        return len(self.T)

    def take(self, k):
        """A subset of the runs."""
        return Runs(self.T[k], self.p[k], self.feed[k], self.wf[k])

    def varied(self, dT=0.0, wf=1.0, trace_co=None, T_flow=None):
        """The runs with a temperature shift, a factor on W/F0, another CO trace or another flow reference."""
        feed = self.feed.copy()
        if trace_co is not None:
            feed[:, CO] = trace_co
        return Runs(self.T + dT, self.p, feed, self.wf * wf * (1.0 if T_flow is None else T_flow / T_FLOW))


def molar_flow(ml_per_min, T_flow=T_FLOW):
    """Molar flow (mol/s) of a volume flow given at `T_flow` and 1e5 Pa."""
    return P_FLOW * np.asarray(ml_per_min, float) * 1e-6 / 60 / (R * T_flow)


def make_feed(co2, co, h2, n2=0.0):
    """Feed mole fractions (n, 6), scaled to sum 1, with 50 ppm of each product on top where the feed has none."""
    co2, co, h2, n2 = np.broadcast_arrays(*np.atleast_1d(co2, co, h2, n2))
    z = np.stack([co2, co, h2, 0 * co2, 0 * co2, n2], -1).astype(float)
    if np.any(z < 0) or np.any(z[:, CO2] <= 0) or np.any(z[:, H2] <= 0):
        raise ValueError("the feed needs CO2 and H2 and no negative entry")
    z = z / z.sum(-1, keepdims=True)
    for i in (CO, M, W):
        z[:, i] = np.where(z[:, i] > 0, z[:, i], TRACE)
    return z


def runs_from_table(t):
    """The 94 runs of Table E.10 as `Runs`; catalyst mass = printed apparent density times bed volume."""
    feed = np.stack([t[c].to_numpy(float) / 100 for c in ("CO2_in", "CO_in", "H2_in")]
                    + [np.full(len(t), TRACE)] * 2 + [t["N2_in"].to_numpy(float) / 100], -1)
    vol = np.where(t["N"].to_numpy() >= 224, BED["Twente"], BED["Ljubljana"])
    return Runs(t["T_C"].to_numpy(float) + 273.15, t["p_bar"].to_numpy(float), feed,
                t["rho_app"].to_numpy(float) * vol / molar_flow(t["flow_mL_min"]))


def measured(t, gamma="base"):
    """Measured X and S of Table E.10 by Eqs. 53 and 54 of the paper; the CO of the feed is subtracted.

    `gamma`, the flow contraction: "stoichiometric" 1/(1 + 2 y_CH3OH), "printed" (two digits), "carbon" (closes the
    carbon balance), or "base": stoichiometric for runs 141 to 223, printed for the eleven runs 224 to 234, where it
    returns the conversions and selectivities that the paper draws in its Figs. 5 and 6.
    """
    y = {c: t[c].to_numpy(float) for c in ("CO2_in", "CO_in", "CO2", "CO", "CH3OH", "gamma")}
    g = {"stoichiometric": 1 / (1 + 2 * y["CH3OH"] / 100), "printed": y["gamma"],
         "carbon": (y["CO2_in"] + y["CO_in"]) / (y["CO2"] + y["CO"] + y["CH3OH"])}
    g["base"] = np.where(t["N"].to_numpy() >= 224, g["printed"], g["stoichiometric"])
    g = g[gamma]
    used = y["CO2_in"] - y["CO2"] * g
    return np.stack([used / y["CO2_in"], 1 - (y["CO"] * g - y["CO_in"]) / used], -1)


def xs(n, feed):
    """Conversion of CO2 and the share of the converted CO2 that became methanol, from exit moles per mole of feed."""
    used = feed[..., CO2] - n[..., CO2]
    return np.stack([used / feed[..., CO2], 1 - (n[..., CO] - feed[..., CO]) / used], -1)


# --------------------------------------------------------------------------- the tube, two routes
def _fugacity(n, T, p, crit=None, floor=1e-12):
    y = n / n.sum(-1, keepdims=True)
    f = np.maximum(y * np.asarray(p)[..., None], floor)
    return f if crit is None else f * srk(np.maximum(y, 0.0), T, p, crit)


def tubes_lsoda(law, runs, *, crit=None, keq=keq_graaf, factors=(1.0, 1.0), rtol=1e-8, atol=1e-11):
    """Exit moles per mole of feed (n_runs, 6): all tubes in one LSODA call, banded because runs do not couple.

    `factors` is a pair, or an array (n_runs, 2). The unknowns are the extents of the three reactions.
    """
    fac = np.broadcast_to(np.asarray(factors, float), (len(runs), 2)).T
    fixed, constants = law.at(runs.T), keq(runs.T)

    def rhs(_, x):
        n = runs.feed + x.reshape(-1, 3) @ NU
        f = np.moveaxis(_fugacity(n, runs.T, runs.p, crit), -1, 0)
        return (runs.wf[:, None] * fixed.rates(f, runs.T, lambda _: constants, fac)).ravel()

    s = solve_ivp(rhs, (0, 1), np.zeros(3 * len(runs)), method="LSODA", rtol=rtol, atol=atol, lband=2, uband=2)
    if s.status != 0:
        raise RuntimeError(f"{law.key}: {s.message}")
    return runs.feed + s.y[:, -1].reshape(-1, 3) @ NU


def at_conversion(law, runs, X, *, tol=1e-9, maxiter=60, **kw):
    """Exit moles (n_runs, 6) of tubes that are just long enough to reach the conversions `X` of CO2; `runs.wf` is not used.

    Secant steps on ln X against ln(W/F0), all runs together. Raises where a conversion is not reached.
    """
    goal = np.log(np.asarray(X, float))

    def trial(q):
        n = tubes_lsoda(law, replace(runs, wf=np.exp(q)), **kw)
        return n, np.log(np.maximum(xs(n, runs.feed)[:, 0], 1e-12)) - goal

    a, b = np.zeros(len(runs)), np.full(len(runs), 0.5)  # ln of 1 and 1.6 kg s/mol
    ga, (n, gb) = trial(a)[1], trial(b)
    for _ in range(maxiter):
        if np.abs(gb).max() < tol:
            return n
        step = np.where(gb == ga, 0.0, -gb * (b - a) / np.where(gb == ga, 1.0, gb - ga))
        a, ga, b = b, gb, b + np.clip(step, -1.5, 1.5)
        n, gb = trial(b)
    raise RuntimeError(f"{law.key}: a conversion was not reached")


class TubeBank:
    """All tubes of a set of runs as one pymrm system: d n_i / d(W/F0) = sum_j nu_ji r_j.

    First-order upwind convection in the coordinate w = W/W_total with faces at (i/n)^grade; the unknowns are the moles
    of CO2, CO, H2, CH3OH and H2O per 1000 moles of feed, shape (n, n_runs, 5). N2 is in the total only.
    """

    SCALE = 1000.0

    def __init__(self, runs, n=200, grade=4.0):
        self.runs, self.n = runs, n
        self.shape = (n, len(runs), 5)
        faces = np.linspace(0, 1, n + 1) ** grade
        centres = 0.5 * (faces[1:] + faces[:-1])
        self.inlet = self.SCALE * runs.feed[:, :5]
        # inlet: n = feed (a = 0, b = 1, d = feed); outlet: convection only
        bc = ({"a": 0.0, "b": 1.0, "d": self.inlet[None]}, {"outflow": True})
        self.flux, flux_bc = construct_convflux_upwind(self.shape, faces, centres, bc, v=1.0, axis=0)
        self.flux_bc = np.asarray(flux_bc.todense()).ravel()
        div = construct_div(self.shape, faces, nu=0, axis=0)  # nu = 0: Cartesian in w
        self.A, self.b = div @ self.flux, div @ self.flux_bc
        self.numjac = NumJac(self.shape)  # couples the five species of one cell

    def source(self, u, law, keq=keq_graaf, factors=(1.0, 1.0)):
        """Production per unit w (moles per 1000 moles of feed)."""
        n = np.concatenate([u, np.broadcast_to(self.SCALE * self.runs.feed[None, :, 5:], u.shape[:-1] + (1,))], -1)
        f = np.moveaxis(_fugacity(n, self.runs.T[None], self.runs.p[None], floor=1e-9), -1, 0)
        return self.SCALE * self.runs.wf[None, :, None] * (law.rates(f, self.runs.T[None], keq, factors) @ NU[:, :5])

    def residual(self, u, law, **kw):
        """Residual and Jacobian (CSC) of the steady balances."""
        s, jac = self.numjac(lambda v: self.source(v, law, **kw), u.reshape(self.shape))
        return self.A @ u.ravel() + self.b - s.ravel(), self.A - jac

    def solve(self, law, start=None, **kw):
        """Exit moles per mole of feed (n_runs, 6), read from the convective flux through the last face.

        `start` is a profile on a grid with fewer cells (a divisor of `n`), used as the first guess.
        """
        if start is None:
            u = np.broadcast_to(self.inlet, self.shape) + np.array([-2.0, 1.0, -4.0, 1.0, 2.0])
        else:
            u = np.repeat(start, self.n // len(start), axis=0)
        sol = newton(lambda v: self.residual(v, law, **kw), u.copy())
        if not sol.success:
            raise RuntimeError(f"{law.key}: newton stopped: {sol.message}")
        self.profile = sol.x.reshape(self.shape)
        if self.profile.min() * self.runs.p.min() / self.SCALE < 1e-8:
            raise RuntimeError(f"{law.key}: a fugacity reached the floor of the trial states")
        out = (self.flux @ sol.x.ravel() + self.flux_bc).reshape(self.n + 1, len(self.runs), 5)[-1]
        return np.concatenate([out / self.SCALE, self.runs.feed[:, 5:]], -1)


def equilibrium(T, p, feed, keq=keq_graaf):
    """Equilibrium moles per mole of feed (one run) from the two mass-action laws, ideal gas; no kinetics."""
    kc, kr = keq(T)

    def gaps(a, b):
        n = feed + a * NU[0] + b * NU[1]
        f = p * n / n.sum()
        return f[M] * f[W] - kc * f[CO2] * f[H2] ** 3, f[CO] * f[W] - kr * f[CO2] * f[H2]

    def shift(a):
        return brentq(lambda b: gaps(a, b)[1], -feed[CO], min(feed[CO2] - a, feed[H2] - 3 * a), xtol=1e-16, rtol=1e-14)

    a = brentq(lambda a: gaps(a, shift(a))[0], 0.0, min(feed[CO2], feed[H2] / 3) * (1 - 1e-6), xtol=1e-16, rtol=1e-14)
    return feed + a * NU[0] + shift(a) * NU[1]


def tank(law, runs, **kw):
    """The same catalyst in perfectly mixed tanks: the steady state of x' = (W/F0) r(x) - x."""
    fac = kw.pop("factors", (1.0, 1.0))

    def rhs(_, x):
        n = runs.feed + x.reshape(-1, 3) @ NU
        f = np.moveaxis(_fugacity(n, runs.T, runs.p), -1, 0)
        return (runs.wf[:, None] * law.rates(f, runs.T, keq_graaf, fac)).ravel() - x

    s = solve_ivp(rhs, (0, 60), np.zeros(3 * len(runs)), method="LSODA", rtol=1e-9, atol=1e-12, lband=2, uband=2)
    if s.status != 0 or np.abs(rhs(0, s.y[:, -1])).max() > 1e-7:
        raise RuntimeError(f"{law.key}: the tank did not reach a steady state")
    return runs.feed + s.y[:, -1].reshape(-1, 3) @ NU


# --------------------------------------------------------------------------- scores
def rms(d):
    """Root mean square in points (percent)."""
    return 100 * np.sqrt(np.mean(np.square(d), axis=0))


def yields(q):
    """Methanol and CO formed per CO2 fed, from an array of (X, S)."""
    return np.stack([q[..., 0] * q[..., 1], q[..., 0] * (1 - q[..., 1])], -1)


def score(calc, meas, k=slice(None)):
    """Rms deviation in points of X, S, methanol yield and CO yield."""
    return np.r_[rms(calc[k] - meas[k]), rms(yields(calc[k]) - yields(meas[k]))]


def yield_error(calc, meas):
    """Rms deviation in points over both yields together."""
    return float(rms((yields(calc) - yields(meas)).ravel()))


# --------------------------------------------------------------------------- reuse
def predict(law, T, p, co2, h2, flow_mol_s, catalyst_kg, co=0.0, n2=0.0, factors=(1.0, 1.0), quiet=False):
    """Conversion of CO2, share of the converted CO2 that becomes methanol, and methanol yield of an isothermal tube.

    Parameters
    ----------
    law : str or Law
        A key of `LAWS` or `REFITTED`, or a `Law`.
    T, p : float or array_like
        Temperature (K) and pressure (bar).
    co2, h2, co, n2 : float or array_like
        Feed in any unit that is proportional to moles.
    flow_mol_s, catalyst_kg : float or array_like
        Feed flow and catalyst mass.
    factors : pair of float
        Factors on the methanol rate and on the shift rate, for example from `calibrate`.
    quiet : bool
        Suppress the warning for a condition outside the range of the data behind the law, or with CO in the feed.

    Returns
    -------
    dict with arrays ``X``, ``S``, ``Y`` (fractions) and ``outside`` (list of reasons). S counts only the CO formed (the CO of
    the feed is subtracted); a ValueError is raised where the CO of the feed reacts to methanol, so that S is not a share.
    """
    law = law if isinstance(law, Law) else {**LAWS, **REFITTED}[law]
    T, p, F, m = np.atleast_1d(T), np.atleast_1d(p), np.atleast_1d(flow_mol_s), np.atleast_1d(catalyst_kg)
    if T.min() < 373:
        raise ValueError("T is in K")
    if min(p.min(), F.min(), m.min()) <= 0:
        raise ValueError("pressure, flow and catalyst mass must be positive")
    feed = make_feed(co2, co, h2, n2)
    with_co = feed[:, CO] > 0.01 * (feed[:, CO] + feed[:, CO2])
    size = max(map(len, (T, p, F, m, feed)))
    runs = Runs(*(np.broadcast_to(v, (size,)).astype(float) for v in (T, p)), np.broadcast_to(feed, (size, 6)),
                np.broadcast_to(m / F, (size,)).astype(float))
    out = law.outside(runs.T, runs.p, runs.feed)
    if with_co.any():
        out.append("the feed has CO, which none of the 94 runs of this page had")
    if out and not quiet:
        warnings.warn(f"{law.label}: " + "; ".join(out), stacklevel=2)
    q = xs(tubes_lsoda(law, runs, factors=factors), runs.feed)
    if np.any(q[:, 0] <= 0):
        raise ValueError("the feed forms CO2 at this condition: X and S are defined for a feed that consumes CO2")
    if np.any((q[:, 1] < -1e-9) | (q[:, 1] > 1 + 1e-9)):
        raise ValueError("the share S leaves 0 to 1: it is not defined when CO of the feed reacts too")
    return dict(X=q[:, 0], S=q[:, 1], Y=q[:, 0] * q[:, 1], outside=out)


def calibrate_groups(law, runs, meas, groups, one=False, start=(0.0, 0.0), again=(-2.0, -2.0), rtol=1e-7, limit=6.0, maxiter=80):
    """Factors on the methanol and the shift rate for several groups of runs, each group fitted on its own.

    Least squares on the two yields (points), Levenberg-Marquardt in the logarithm of the factors. All trial tubes of
    one iteration (three per run: base point and two perturbations) are solved in one LSODA call.

    Parameters
    ----------
    groups : sequence of index arrays
        The runs of each fit.
    one : bool
        One factor for both reactions instead of two.
    start, again : pair of float
        Logarithms of the factors at the start, and for a second attempt where the first one runs away (None: no second
        attempt). At large factors the tubes are at equilibrium and hold no slope, so a fit can run away from the
        printed constants although lower factors fit.

    Returns
    -------
    ndarray, shape (n_groups, 2)
        The factors; nan where a factor runs to the limit exp(+-6) or the fit keeps drifting in both attempts, that is where
        the runs do not determine it. There can be more than one minimum; this is the one reached from the start.
    """
    idx = np.concatenate([np.asarray(g) for g in groups])
    own = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    target = 100 * yields(meas[idx])
    dirs = np.array([[1.0, 1.0], [0.0, 0.0]]) if one else np.eye(2)
    h = 1e-3

    def evaluate(q, live):
        """Cost, J'J and J'r of the groups in `live` (zero for the others, whose tubes are not solved)."""
        k = np.flatnonzero(live[own])
        g, sub = own[k], runs.take(np.tile(idx[k], 3))
        trial = np.concatenate([q[g], q[g] + h * dirs[0], q[g] + h * dirs[1]])
        y = 100 * yields(xs(tubes_lsoda(law, sub, factors=np.exp(trial), rtol=rtol), sub.feed)).reshape(3, len(k), 2)
        res, jac = y[0] - target[k], np.stack([y[1] - y[0], y[2] - y[0]], -1) / h
        cost = np.bincount(g, (res**2).sum(1), len(groups))
        jtj, jtr = np.zeros((len(groups), 2, 2)), np.zeros((len(groups), 2))
        np.add.at(jtj, g, np.einsum("rya,ryb->rab", jac, jac))
        np.add.at(jtr, g, np.einsum("rya,ry->ra", jac, res))
        return cost, jtj, jtr

    q, lam = np.tile(np.asarray(start, float), (len(groups), 1)), np.full(len(groups), 1e-2)
    done = np.zeros(len(groups), bool)
    cost, jtj, jtr = evaluate(q, ~done)
    for _ in range(maxiter):
        damp = lam[:, None, None] * (np.eye(2) * np.einsum("gaa->ga", jtj)[:, None, :] + 1e-9 * np.eye(2)) + 1e-12 * np.eye(2)
        step = np.clip(-np.linalg.solve(jtj + damp, jtr[..., None])[..., 0], -1.0, 1.0) @ dirs
        step[done] = 0.0
        new = np.clip(q + step, -limit, limit)
        c2, j2, r2 = evaluate(new, ~done)
        ok = (c2 <= cost) & ~done
        actual = new - q
        model = -2 * (actual * jtr).sum(1) - np.einsum("ga,gab,gb->g", actual, jtj, actual)
        gain = (cost - c2) / np.maximum(model, 1e-30)
        settled = np.where(ok, cost - c2 <= 1e-9 * cost + 1e-12, (np.abs(actual).max(1) < 1e-5) | (lam > 1e6))  # a refused step this small is noise
        q[ok], cost[ok], jtj[ok], jtr[ok] = new[ok], c2[ok], j2[ok], r2[ok]
        lam = np.where(ok & (gain > 0.75), np.maximum(lam / 5, 1e-9), np.where(ok & (gain > 0.25), lam, lam * 4))
        done |= settled | (np.abs(q) >= limit).any(1)
        if done.all():
            break
    lost = (np.abs(q) > limit - 0.1).any(1) | ~done
    out = np.where(lost[:, None], np.nan, np.exp(q))
    if again is not None and lost.any():
        out[lost] = calibrate_groups(law, runs, meas, [groups[i] for i in np.flatnonzero(lost)], one, again, None, rtol, limit, maxiter)
    return out


def calibrate(law, runs, meas, one=False, window=(0.05, 20.0), near=0.9, **kw):
    """Factors on the methanol and the shift rate from the measured (X, S) of `runs`, for `predict(factors=...)`.

    At least two runs are needed for two factors, and at least one of them well below equilibrium: a run at
    equilibrium holds no rate. Raises when the runs do not determine the factors. Warns when a measured conversion exceeds
    `near` times that of `equilibrium`, and when a factor leaves `window`. Test the factors at the far end of your range.
    """
    if len(runs) < (1 if one else 2):
        raise ValueError("two factors need at least two runs")
    meas = np.asarray(meas)
    part = [meas[i, 0] / xs(equilibrium(runs.T[i], runs.p[i], runs.feed[i]), runs.feed[i])[0] for i in range(len(runs))]
    if max(part) > near:
        warnings.warn(f"{law.label}: a measured conversion is {max(part):.2f} times that of equilibrium; such a run holds "
                      "little about the rates", stacklevel=2)
    q = calibrate_groups(law, runs, meas, [np.arange(len(runs))], one=one, **kw)[0]
    if np.isnan(q).any():
        raise ValueError(f"{law.label}: these runs do not determine the factors")
    if q.min() < window[0] or q.max() > window[1]:
        warnings.warn(f"{law.label}: a factor lies outside {window[0]:g} to {window[1]:g} ({q[0]:.3g}, {q[1]:.3g}); "
                      "test it at the far end of your range in pressure and flow", stacklevel=2)
    return q

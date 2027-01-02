# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# ---
# title: "Springer, Zawodzinski and Gottesfeld (1991): water balance and resistance of a PEM fuel cell membrane"
# description: "The printed membrane model of Springer, Zawodzinski and Gottesfeld, with the drag counted once and the unprinted dry density over equivalent weight fitted to the water flux of the base case. It gives the printed membrane resistance with a deviation of -2.2 % and the water flux that the printed gas humidities of the paper's second operating case imply to about 2 % (about 4 % with the rounding of the printed inputs)."
# categories: [sec:J, struct:S3, struct:S10, tier:T1, data:tier0, phase:gas-solid]
# date: 2026-11-27
# ---
#
# # Springer, Zawodzinski and Gottesfeld (1991): water balance and resistance of a PEM fuel cell membrane
#
# **Catalog ID:** `J3.6` · **Structures:** `S3` (steady diffusion with a nonlinear
# coefficient), `S10` (a flux closure fixed by an algebraic condition) · **Tier:** T1
#
# **With the electro-osmotic drag counted once, and one constant that the paper does not print
# fitted to the water flux of its base case, the membrane equations of Springer, Zawodzinski
# and Gottesfeld (1991) give the water flux that the printed gas humidities of the paper's
# second operating case imply to about 2 % (about 4 % with the rounding of the printed inputs), and
# the membrane resistance of the base case with a deviation of -2.2 %.**
# Their model describes the water balance of a complete polymer electrolyte fuel cell, in which
# the protons drag water from anode to cathode and part of it diffuses back. In their laboratory
# they measured the water sorption, the water diffusion coefficient and the conductivity of the
# membrane over a range of water contents; for the drag they measured two water contents and
# assumed proportionality. At the base case (0.5 A/cm², 80 °C) the printed net flux of 0.4 H₂O
# per H₂ fixes the constant, the dry density over the equivalent weight, at 0.00169 mol/cm³; the
# resistance is then 0.279 Ω cm² against the printed 0.285, and the cause of this gap is not
# established. The flux of the second case is not printed and follows from the two printed gas
# humidities by the paper's flow balances; the membrane value differs from that of the anode humidity
# by +0.4 % with the paper's formula for the anode gas as printed (Eq. 14) and by -1.7 % with the
# integral of the differential equation of that gas (Eq. 11), and the test of the constant is mild,
# because the drag dominates there.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.02.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.6-springer-zawodzinski-gottesfeld"  # equals the page directory

import os, sys, urllib.request
from pathlib import Path
_shared = next((p / "shared" for p in (Path.cwd(), *Path.cwd().parents)
                if (p / "shared" / "gallery_bootstrap.py").is_file()), None)
if _shared is None:
    _shared = (Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
               / "pymrm-gallery" / GALLERY_REF)
    _shared.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/computational-chemical-engineering/"
        f"pymrm-gallery/{GALLERY_REF}/shared/gallery_bootstrap.py",
        _shared / "gallery_bootstrap.py")
sys.path.insert(0, str(_shared))
sys.modules.pop("gallery_bootstrap", None)
from gallery_bootstrap import setup
setup(PAGE, PYMRM, GALLERY_REF);  # the semicolon stops the cell echoing the path

# %%
# Imports. pymrm contributes the membrane solve (construct_grad, construct_div, NumJac,
# newton, compute_boundary_values, in model.py) and the checks (find_roots,
# observed_orders); the correlations and the gas side are closed forms.
import contextlib
import io
import itertools
import math
import re
from dataclasses import dataclass, field, replace
from decimal import Decimal

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import find_roots, observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
from model import (C_REF, Membrane, Scheme, alpha_eq7_xO4, alpha_eq7_xw4, alpha_eq8,
                   closed_const_d, constants, d_kirchhoff, d_lambda, d_poly, d_ratio, drag,
                   lam_eq16, lam_iso, ndrag, psat, sigma, vcell_eq27, xw1_eq8, xw4_eq7)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


# %% [markdown]
# ## Background
#
# In a PEM fuel cell the proton-conducting membrane must stay wet: its conductivity
# falls steeply as it dries. Protons drag water from anode to cathode, the cathode
# produces water, and the resulting gradient drives water back by diffusion. Springer,
# Zawodzinski and Gottesfeld (1991) combined membrane properties, most of them measured in
# their laboratory, into a one-dimensional, isothermal, steady model of the whole cell: gas diffusion through
# both electrodes (Eqs. 9 to 14), the membrane water balance (Eqs. 23 and 24), the
# membrane resistance (Eq. 26) and a Tafel cathode (Eq. 27). The abstract states the
# headline: "The model predicts a net-water-per-proton flux ratio of 0.2 H<sub>2</sub>O/H<sup>+</sup>
# under typical operating conditions, which is much less than the measured
# electro-osmotic drag coefficient for a fully hydrated membrane" (p. 2334).
#
# The paper prints one numeric table, Table I, the base case at 0.5 A/cm², with the
# computed interface compositions, $\alpha$ = 0.4, $\beta$ = 0.2 and $R_{mem}$ = 0.285 Ω cm²
# (p. 2338). The text adds a few numbers, among them a second operating case (p. 2338:
# relative humidities 0.914 and 0.930, $x_{liq,3}$ = 0.0035), which R8 uses; the rest is
# figures. The electrodes are not rebuilt here: Eq. 10 needs their porosity, which is not
# printed. The membrane can be, from the printed interface water fractions $x_{w2}$ and $x_{w3}$, except for one
# constant: the dry density over the equivalent weight, $\rho_{dry}/M_m$, appears in
# Eqs. 23 and 24 but has no printed value (list of symbols, p. 2341; Table I; Eqs. 19 to 26; the 1155 of p. 2337 is Yeo and Eisenberg's Nafion). This page treats it as the one free
# constant and finds the value that gives the printed $\alpha$. At Table I alone $\alpha$ is
# then an input and only $R_{mem}$ is tested; the second case tests the constant itself (R8).
#
# The page complements `J3.4` (Doyle, Fuller and Newman, the lithium-ion P2D model):
# both are 1-D electrochemical transport problems with a state-dependent coefficient,
# here with the closing flux as an unknown. Out of scope, not judged: the electrodes
# (Eqs. 9 to 14), the polarisation curves of Figs. 5 to 9, the drying of the anode at
# high current (it needs $D_\lambda$ below $\lambda$ = 4: the paper's table is not printed, and
# Fig. 3 gives it as a curve down to $\lambda$ = 2),
# Fig. 10 and the measured 0.2 H<sub>2</sub>O/H<sup>+</sup> of p. 2340.

# %% [markdown]
# ## The published model
#
# Membrane properties (pp. 2336 and 2337), with $a = x_w P / P_{sat}$ the water activity
# at a membrane face ("The activity in the vapor phase is $x_wP/P_{sat}$", p. 2336):
#
# | Eq. | As printed | Code |
# |---|---|---|
# | 15 | $\log_{10} P_{sat} = -2.1794 + 0.02953 T - 9.1837\cdot10^{-5} T^2 + 1.4454\cdot10^{-7} T^3$ (atm, °C) | `psat` |
# | 16 | $\lambda_{30C} = 0.043 + 17.81 a - 39.85 a^2 + 36.0 a^3$, $0 < a \le 1$ | `lam_eq16` |
# | 17 | $\lambda = 14 + 1.4 (a - 1)$ for $1 \le a \le 3$ | `lam_iso` |
# | 18 | $n_{drag} = 2.5\lambda/22$ and $N_{w,drag} = n_{drag}\cdot(2I)$ | `ndrag`, `drag` |
# | 21 | $D_{\lambda,30C} = \frac{1}{(1+s\lambda)^2}\frac{\lambda}{a(17.81 - 79.70a + 108a^2)} D'$, $s$ = 0.0126 | `d_ratio` |
# | 22 | $D_{\lambda>4} = 10^{-6}\exp[2416(\frac{1}{303} - \frac{1}{273+T_{cell}})](2.563 - 0.33\lambda + 0.0264\lambda^2 - 0.000671\lambda^3)$ | `d_lambda` |
# | 25 | $\sigma_{30} = 0.005139\lambda - 0.00326$, $\sigma(T_{cell}) = \exp[1268(\frac{1}{303} - \frac{1}{273+T_{cell}})]\sigma_{30}$ | `sigma` |
# | 26 | $R_m = \int_0^{t_m} dz/\sigma(\lambda)$ | `Membrane.resistance` |
#
# Eq. 18 is an assumption, not a measured function: the paper measured 2.5 ± 0.2 for the fully
# hydrated membrane and only about 0.9 at $\lambda$ = 11, and "Based on work of LaConti *et al.*
# (13), we assume that the water drag coefficient is linearly proportional to water content"
# (p. 2336).
#
# The membrane water balance on $z$, "a new coordinate, z, fixed to the dry membrane"
# (p. 2337), with $I = J/2F$ the H<sub>2</sub> flux (Eq. 1) and $\alpha$ the net water
# flux over $I$:
#
# $$N_w = \alpha I = n_{drag}\cdot(2I)\cdot\frac{\lambda}{22} - \frac{\rho_{dry}}{M_m}D_\lambda\frac{d\lambda}{dz} \quad [23],
# \qquad \frac{d\lambda}{dz} = \left[2n_{drag}\cdot\frac{\lambda}{22} - \alpha\right]\frac{IM_m}{\rho_{dry}D_\lambda(\lambda)} \quad [24].$$
#
# Eq. 18 has already put $\lambda/22$ into $n_{drag}$, and p. 2340 confirms it: "(The value
# of $n_{drag}$ is 1.59 at $\lambda$ = 14.)" ($2.5 \cdot 14/22$). Read literally, Eqs. 23 and
# 24 multiply by $\lambda/22$ a second time, so the drag per H<sub>2</sub> is
# $5\lambda^2/484$ instead of $5\lambda/22$. The page solves the corrected balance
#
# $$\frac{d}{dz}\left[\tfrac{5}{22}\lambda I - c_f D_\lambda(\lambda)\frac{d\lambda}{dz}\right] = 0,
# \qquad \lambda(0) = \lambda_2,\ \lambda(t_{mem}) = \lambda_3,\qquad c_f = \rho_{dry}/M_m,$$
#
# with $\lambda_2$ from Eq. 16 at $x_{w2}$ and $\lambda_3$ from Eq. 17 at $x_{w3}$ (the
# cathode face is above saturation), and shows separately that the literal reading
# cannot carry $\alpha$ = 0.4. Gas side: Eq. 8 for
# $x_{w1}$, Eq. 7 for $x_{w4}$ and $x_{O4}$, both solved for $\alpha$ at the printed
# fractions (coupled to the membrane only for the low-current check of R7), and Eq. 27 for $V_{cell}$:
#
# $$x_{w1} = \frac{\nu_H x^I_{wA} - \alpha(1 - x^I_{wA})}{x^I_{wA} - \alpha(1 - x^I_{wA}) + \nu_H - 1}\ [8],\qquad
# J = j_oP_C\frac{x_{O3}}{1 - x_{liq}}\exp\left[\frac{0.5F}{RT}\eta\right],\ \eta = V_{oc} - V_{cell} - J\cdot R_{mem}\ [27].$$

# %% [markdown]
# ## Parameters and assumptions
#
# Every printed constant is read from two files of printed numbers into one
# dictionary that every function takes, so a mistyped constant is one changed entry.
# The page adds four things the paper does not print, each named where it is used:
#
# - $c_f = \rho_{dry}/M_m$: the reference value 1.8e-3 mol/cm³ is a page assumption for
#   the R3 profile; the result R4 replaces it by the root $c_f^{\ast}$ that gives $\alpha$ = 0.4.
#   Neither is the authors' value.
# - $R$ = 8.314 J/(mol K) in Eq. 27 ("R molar gas constant" is listed without a value),
#   with $T = 273 + T_{cell}$, the conversion Eqs. 22 and 25 print.
# - An equivalent weight of 1100 g/mol only to express $c_f^{\ast}$ as a dry density.
# - $t_{mem}$ = 0.0175 cm is taken as the dry thickness in Eq. 26 (the paper does not say
#   which); R6 computes two other readings.
#
# The 30 °C isotherm is used at 80 °C as the paper does ("we are assuming that the 30°C
# data applies to membrane equilibrium with water vapor at 80°C", p. 2336). $P_{sat}$ comes
# from Eq. 15; Table I's inlet fraction 0.1558 does not equal Eq. 15's $P_{sat}/P$ (R1),
# and R4 carries the printed value as a sensitivity.

# %%
PN = {}
for f_ in ("springer-1991-printed-numbers.csv", "springer-1991-text-conditions.csv"):
    PN.update(load_data(f_, page=PAGE, dtype=str).set_index("item")["printed"].to_dict())
CF_REF = 1.8e-3        # mol/cm3, page assumption (rho_dry/M_m not printed)
RGAS = 8.314           # J/(mol K), page assumption (not printed)
EW = 1100.0            # g/mol, page assumption, only to express c_f* as a density
ROUND = 5e-5           # half a unit of the 4th decimal of x_w2, x_w3 (sensitivity)
ALPHA_BAND = (0.35, 0.45)            # half-unit band of the printed alpha = 0.4
CF_RANGE = (1e-4, 1e-2)              # mol/cm3, physical range scanned for c_f
CF_STOP = (1.2e-3, 2.4e-3)           # the plan's bracket for c_f* (stop rule)
LADDER = (200, 400, 800, 1600, 3200)    # production ladder, extrapolated (rule 36)
V4_LADDER = (24, 48, 96, 192, 384)      # refinement study (V4), even n: lambda(1/2) on a face
N_SCAN = 400                            # grid of the root scans (find_roots)
LADDER_S = (100, 200, 400)              # short ladder, extrapolated: the rounding band of R8
NU_H_FIG6 = (1.0, 4.0)                  # Fig. 6: the lowest and the highest nu_H (at 2 A/cm2)


@dataclass
class Cfg:
    """One configuration of the study; a break row changes one field."""
    pn: dict = field(default_factory=lambda: dict(PN))
    reading: str = "corrected"      # drag in Eqs. 23-24: corrected or literal
    arrh: bool = True               # Arrhenius factor of Eq. 22
    eq20: bool = False              # Eq. 20's extra lambda in the correction factor
    swollen: bool = False           # Eq. 26 with the stretched path (1 + s lambda)
    t_scale: float = 1.0            # membrane thickness multiplier
    tafel_T_K: float = None         # temperature in Eq. 27 (None: 273 + T_cell)
    scheme: Scheme = Scheme()
    target_scale: float = 1.0       # bordered row alpha - scale * alpha_printed = 0
    comp_dl2: float = 0.0           # relative change of lambda_2 in the round-off companion
    band_desc: bool = False         # scan the alpha band from high to low (a measurement defect)
    eq14_factor: bool = True        # exponent of the integral of Eq. 11 with the factor 1 + alpha


C0 = Cfg()

# %% [markdown]
# ## The data
#
# Three files, each with a `.meta.yaml` sidecar. `springer-1991-printed-numbers.csv` holds
# Table I, the correlation constants and the numbers the text states, kept as the printed
# strings (read with `dtype=str`) from 300 ppi page images; the scan's text layer is not
# used. `springer-1991-text-conditions.csv` holds the second operating case and the low-current
# condition of Fig. 6, as the text states them. `fig-reads.csv` holds two figure reads, marked as such: the peak of the
# correction factor $D_\lambda/D'$ in Fig. 3 and the midpoint of the 0.5 A/cm² profile in
# Fig. 4, with their reading errors. No dataset is borrowed from another page. A fourth
# file, `check_values.csv`, holds values of the page's quantities computed by a second
# route (see below); it is not data about the world.
#
# Agreement with a printed number is a count in half-units of its last printed digit:
# under 1 means the computed value rounds to the printed entry.

# %%
FIG = load_data("fig-reads.csv", page=PAGE, dtype=str).set_index("item")
for f_ in ("springer-1991-printed-numbers.csv", "springer-1991-text-conditions.csv", "fig-reads.csv"):
    print(cite_data(load_meta(f_, page=PAGE)))


def hu(x, printed):
    """Signed distance of x from a printed string in half-units of its last digit."""
    unit = float(Decimal(10) ** Decimal(printed).as_tuple().exponent)
    return (x - float(printed)) / (0.5 * unit)


# %% [markdown]
# ## PyMRM implementation
#
# `model.Membrane` solves the conservative balance on $\zeta = z/t_{mem} \in [0, 1]$ with
# cell-centred finite volumes. The face flux is
# $N = I\,\mathrm{drag}(\lambda_f) - c_f D_\lambda(\lambda_f)\,\partial_\zeta\lambda/t_{mem}$, with
# the face gradient from `construct_grad`, the face value $\lambda_f$ from
# `interp_cntr_to_stagg` (the arithmetic mean of the two cells; $D_\lambda$ is a smooth
# cubic with no jump, so its value at the mean face $\lambda$ is second order) and the
# divergence from `construct_div` ($\nu$ = 0, a slab). Both faces carry Dirichlet values,
# $\lambda(0) = \lambda_2$ and $\lambda(1) = \lambda_3$, as bc dicts with $a$ = 0, $b$ = 1.
# Operators are assembled once per grid. The Jacobian of the flux divergence is
# `NumJac((n, 1), axes_diagonals=[0])` (the flux couples neighbouring cells); `pymrm.newton`
# solves, and every solve's `success` is checked. $\alpha$ is read from the anode face with
# `compute_boundary_values` under the same bc, never from a cell.
#
# The S10 part: with $c_f$ as an extra unknown and the algebraic row $\alpha - 0.4 = 0$,
# one bordered Newton system (the tridiagonal block from `NumJac`, the exact $c_f$ column,
# the exact $\alpha$ row) gives $c_f^{\ast}$ directly; `pymrm.checks.find_roots` on
# $\alpha(c_f) - 0.4$ over the whole range 1e-4 to 1e-2 mol/cm³ is the cross-check, and
# must find exactly one root. Every membrane value is computed on five grids (200 to 3200
# cells) and extrapolated with `pymrm.checks.observed_orders`.
#
# ### Check values
#
# Before any claim, the page's values are checked against values computed by a second
# route written apart from this page (quadrature of $z(\lambda)$ with a bracketing root,
# no pymrm) at the Table I condition.

# %%
def one_root(f, lo, hi, what, log=False, n_scan=24, xtol=1e-15):
    """The single root of f on [lo, hi], or raise."""
    r = find_roots(f, lo, hi, n_scan=n_scan, log=log, xtol=xtol)
    if len(r["roots"]) != 1:
        raise ValueError(f"{what}: {r['message']} on [{lo:g}, {hi:g}]")
    return r["roots"][0]


def band_edge(f, lo, hi, outer):
    """The single root of f on [lo, hi]; when f has no sign change there the band
    reaches ``outer``, the end of the range ("at or beyond the end")."""
    r = find_roots(f, lo, hi, n_scan=24, xtol=1e-14)
    if len(r["roots"]) == 1:
        return r["roots"][0]
    if not r["roots"] and max(f(lo), f(hi)) < 0:
        return outer
    raise ValueError(f"band edge: {r['message']} on [{lo:g}, {hi:g}]")


def base(cfg):
    """Constants and the Table I condition of a configuration."""
    C = constants(cfg.pn)
    T, P = C["T_cell"], C["P_A"]
    ps = psat(T, C)
    return dict(C=C, T=T, P=P, ps=ps, J=C["J"], t=C["t_mem"] * cfg.t_scale,
                l2=lam_iso(C["x_w2"] * P / ps, C), l3=lam_iso(C["x_w3"] * P / ps, C))


def mem(cfg, b, n, l2=None, l3=None, J=None, d_const=None):
    """A Membrane for this configuration (boundary values and current overridable)."""
    return Membrane(n, b["l2"] if l2 is None else l2, b["l3"] if l3 is None else l3,
                    b["J"] if J is None else J, b["T"], b["t"], b["C"], reading=cfg.reading,
                    arrh=cfg.arrh, d_const=d_const, scheme=cfg.scheme)


def ladder(fun, ns=LADDER, n_err=None):
    """Values of fun(n) extrapolated on the ladder, with the relative size of the
    extrapolation step at the finest grid (the grid error left there) over the first
    ``n_err`` values (all of them when None)."""
    o = observed_orders(lambda n: np.asarray(fun(n), dtype=float), ns)
    ext, fin = np.atleast_1d(o["extrapolated"]), np.atleast_1d(o["values"][-1])
    return ext, float(np.max((np.abs(fin - ext) / np.abs(ext))[:n_err])), o["orders"]


def r_of(m, cfg):
    """Eq. 26 as configured (dry coordinate, or the stretched path in a break row)."""
    return m.resistance(swollen=cfg.swollen)


def alpha_of_cf(cfg, b, n=N_SCAN):
    """alpha(c_f) on one grid, for root scans."""
    m = mem(cfg, b, n)
    return lambda cf: m.solve(cf / C_REF).alpha()


def bordered(cfg, b, alpha, n, u0, **kw):
    """c_f, R and lambda(1/2) with alpha fixed (bordered Newton)."""
    m = mem(cfg, b, n, **kw).solve(u0)
    m.solve_alpha(alpha, u0)
    return m


# %% [markdown]
# ### The study
#
# `study(cfg)` computes every number the page reports; the break table reruns it with one
# defect at a time.

# %%
def part_props(cfg, b, M):
    """R1: correlations, against the paper's own statements and Fig. 3."""
    C, pn = b["C"], cfg.pn
    M["r1_psat_80C"] = b["ps"]
    M["r1_xsat_80C"] = b["ps"] / b["P"]
    M["r1_xsat_hu"] = hu(M["r1_xsat_80C"], pn["x_I_w"])
    # largest shift of P_sat/P over the 16 sign combinations of half-unit changes in the
    # four printed coefficients of Eq. 15, in half-units of the last digit of x^I_w
    halves = [0.5 * float(Decimal(10) ** Decimal(pn[k]).as_tuple().exponent)
              for k in ("eq15_c0", "eq15_c1", "eq15_c2", "eq15_c3")]
    shifts = [abs(psat(b["T"], dict(C, **{f"eq15_c{i}": C[f"eq15_c{i}"] + s_ * h_
                                          for i, (s_, h_) in enumerate(zip(sg, halves))}))
                  / b["P"] - M["r1_xsat_80C"])
              for sg in itertools.product((-1, 1), repeat=4)]
    M["r1_xsat_allow_hu"] = max(shifts) / (0.5 * float(Decimal(10) ** Decimal(pn["x_I_w"]).as_tuple().exponent))
    M["r1_lambda_a1"] = lam_eq16(1.0, C)
    M["r1_lambda_a1_hu"] = hu(M["r1_lambda_a1"], pn["lambda_sat_30C"])
    M["r1_ndrag14"] = ndrag(14.0, C)
    M["r1_ndrag14_hu"] = hu(M["r1_ndrag14"], pn["ndrag_lambda14"])
    M["r1_lambda2"], M["r1_lambda3"] = b["l2"], b["l3"]
    # Eq. 22 at 30 C over lambda 6 to 14 against "1.2 . 10^-6": the extremes (roots of
    # the derivative or the ends) and the lambda range that rounds to 1.2
    p = d_poly(C)
    crit = [r_.real for r_ in p.deriv().roots() if abs(r_.imag) < 1e-12 and 6 < r_.real < 14]
    vals = [p(x) for x in [6.0, 14.0, *crit]]
    M["r1_D30_min"], M["r1_D30_max"] = min(vals), max(vals)
    lvl = float(pn["D_level_30C"]) / 1e-6
    unit = float(Decimal(10) ** Decimal(pn["D_level_30C"]).as_tuple().exponent) / 1e-6
    lam_min = crit[0] if crit else 10.0
    edge = lambda x: p(x) - (lvl + 0.5 * unit)
    M["r1_D30_round_lo"] = band_edge(edge, 6.0, lam_min, 6.0)
    M["r1_D30_round_hi"] = band_edge(edge, lam_min, 14.0, 14.0)
    M["r1_D30_lambda10"] = d_lambda(10.0, 30.0, C, cfg.arrh)
    M["r1_D80_lambda10"] = d_lambda(10.0, b["T"], C, cfg.arrh)
    M["r1_sigma80_lambda14"] = sigma(14.0, b["T"], C)
    # Fig. 3: Eq. 21 (or the Eq. 20 reading) against the read peak at lambda = 3
    r3, r14 = d_ratio(3.0, C, cfg.eq20), d_ratio(14.0, C, cfg.eq20)
    M["r1_Dratio3"], M["r1_Dratio14"] = r3, r14
    fr = FIG.loc["fig3_ratio_peak"]
    M["r1_fig3_dev"] = (r3 - float(fr["value"])) / float(fr["read_error"])
    M["r1_fig3_dev_eq20"] = (d_ratio(3.0, C, True) - float(fr["value"])) / float(fr["read_error"])


def part_gas(cfg, b, M):
    """R2 and R7: alpha from the gas side, relative humidity, V_cell, side claims."""
    C, pn = b["C"], cfg.pn
    xI = C["x_I_w"]
    M["r2_alpha_xw1"] = alpha_eq8(C["x_w1"], xI, C["nu_H"])
    M["r2_alpha_xw4"] = alpha_eq7_xw4(C["x_w4"], xI, C["nu_O"], C["x_ON"])
    M["r2_alpha_xO4"] = alpha_eq7_xO4(C["x_O4"], xI, C["nu_O"], C["x_ON"])
    a3 = [M[f"r2_alpha_{k}"] for k in ("xw1", "xw4", "xO4")]
    M["_r2_inside"] = [1.0 - abs(hu(a, pn["alpha"])) for a in a3]   # > 0: rounds to 0.4
    M["r2_relhum1"], M["r2_relhum4"] = C["x_w1"] / xI, C["x_w4"] / xI
    M["r2_relhum1_hu"] = hu(M["r2_relhum1"], pn["RelHum1"])
    M["r2_relhum4_hu"] = hu(M["r2_relhum4"], pn["RelHum4"])
    # largest shift of x_w4/x^I when x_w4 and x^I move by half a unit of their last digits
    hw, hI = (0.5 * float(Decimal(10) ** Decimal(pn[k]).as_tuple().exponent) for k in ("x_w4", "x_I_w"))
    M["r2_relhum4_allow_hu"] = (((C["x_w4"] + hw) / (xI - hI) - M["r2_relhum4"])
                                / (0.5 * float(Decimal(10) ** Decimal(pn["RelHum4"]).as_tuple().exponent)))
    M["r2_alpha_max_nuH2"] = 0.5 * C["nu_H"] * xI / (1.0 - xI)
    M["r2_alpha_xw1_nuH2"] = alpha_eq8(C["x_w1"], xI, 0.5 * C["nu_H"])
    M["r2_xliq_at3"], M["r2_xliq_at4"] = C["x_w3"] - xI, C["x_w4"] - xI
    TK = cfg.tafel_T_K or 273.0 + b["T"]
    for tag, xl in (("xliq077", C["x_liq4"]), ("xliq0", 0.0)):
        M[f"r7_vcell_{tag}"] = vcell_eq27(C["J"], C["R_mem"], C["x_O3"], xl, C, TK, RGAS)
    M["r7_vcell_hu"] = hu(M["r7_vcell_xliq077"], pn["V_cell"])
    M["r7_vcell_xliq0_hu"] = hu(M["r7_vcell_xliq0"], pn["V_cell"])
    T, t = b["T"], b["t"]
    M["r7_R_uniform14"] = t / sigma(14.0, T, C)
    M["r7_R_uniform15"] = t / sigma(15.0, T, C)
    M["r7_R_uniform14_hu"] = hu(M["r7_R_uniform14"], pn["R_full_hydration"])
    M["r7_R_uniform15_hu"] = hu(M["r7_R_uniform15"], pn["R_full_hydration"])
    M["r7_R_50um"] = 0.005 * cfg.t_scale / sigma(14.0, T, C)
    M["r7_R_50um_margin"] = float(pn["R_50um_bound"]) - M["r7_R_50um"]
    M["r7_jlim"] = C["J"] * C["x_O4"] / (C["x_O4"] - C["x_O3"])
    M["r7_jlim_hu"] = hu(M["r7_jlim"], pn["Jlim_O2"])
    M["r7_o2_drop_pct"] = 100.0 * (C["x_O4"] - C["x_O3"]) / C["x_O4"]
    M["r7_o2_drop_hu"] = hu(M["r7_o2_drop_pct"], pn["O2_drop_pct"])


# %%
def part_r3(cfg, b, M):
    """R3: the profile at the assumed c_f, extrapolated; and V3, V4 on it."""
    fun = lambda n: (lambda m: [m.alpha(), r_of(m, cfg), m.lam_mid()])(
        mem(cfg, b, n).solve(CF_REF / C_REF))
    ext, err, _ = ladder(fun)
    M["r3_alpha"], M["r3_R"], M["r3_lam_mid"] = ext
    M["r3_ext_err"] = err
    m = mem(cfg, b, LADDER[-1]).solve(CF_REF / C_REF)
    f = m.face_flux(m.lam, m.u) * m.q
    M["v3_flux_spread"] = float(np.ptp(f) / abs(f[0]))
    fb0, fb1 = m.boundary_flux()
    M["v3_face_vs_cbv"] = max(abs(fb0 / f[0] - 1), abs(fb1 / f[-1] - 1))
    cache = {n: fun(n) for n in V4_LADDER}
    for j, k in enumerate(("alpha", "R", "lam_mid")):
        oo = observed_orders(lambda n: cache[n][j], V4_LADDER)["orders"]
        M[f"v4_{k}_order_min"], M[f"v4_{k}_order_max"] = min(oo), max(oo)
    vals = np.array([cache[n] for n in V4_LADDER])
    nf = V4_LADDER[-1]
    mc = mem(cfg, b, nf, l2=b["l2"] * (1 + cfg.comp_dl2))
    mc.lam = np.full((nf, 1), b["l3"])                 # another starting state
    d = abs(mc.solve(CF_REF / C_REF).alpha() - vals[-1, 0])
    M["v4_finest_over_roundoff"] = abs(vals[-1, 0] - vals[-2, 0]) / max(d, 1e-16)


def cf_root(cfg, b, alpha):
    """The single c_f in the physical range with alpha(c_f) = alpha (find_roots), or
    None when there is none (then the scan of the whole range shows it)."""
    r = find_roots(lambda cf: alpha_of_cf(cfg, b)(cf) - alpha, *CF_RANGE, n_scan=24,
                   log=True, xtol=1e-16)
    if len(r["roots"]) > 1:
        raise ValueError(f"alpha(c_f) = {alpha}: {r['message']}")
    return r["roots"][0] if r["roots"] else None


def star(cfg, b, alpha, u0, **kw):
    """c_f*, R, lambda(1/2), R on the stretched path and the wet over the dry thickness at a
    fixed alpha, extrapolated on the ladder."""
    fun = lambda n: (lambda m: [m.c_f, r_of(m, cfg), m.lam_mid(), m.resistance(swollen=True),
                                m.swelling()])(bordered(cfg, b, alpha, n, u0, **kw))
    return ladder(fun, n_err=4)


# %%
def part_r4(cfg, b, M):
    """R4 and R6: c_f* for the printed alpha, R there, sensitivities, the bracket."""
    a_p = float(cfg.pn["alpha"])
    cf_s = cf_root(cfg, b, a_p)
    if cf_s is None:
        M["_noroot"] = True
        for k in ("r4_cf_star", "r4_rhodry_star", "r4_R_star", "r4_R_hu", "r4_R_gap_pct",
                  "r4_lam_mid_star", "r4_fig4_dev", "r6_R_swollen_star", "r6_bracket_pos",
                  "r6_dry_extent_wet", "r6_cf_wet", "r6_R_wet", "r4_cf_band_lo", "r4_cf_band_hi"):
            M[k] = float("nan")
        return
    u0 = cf_s / C_REF
    ext, err, _ = star(cfg, b, a_p * cfg.target_scale, u0)
    M["r4_cf_star"], M["r4_R_star"], M["r4_lam_mid_star"], M["r6_R_swollen_star"] = ext[:4]
    # t_mem read as the wet thickness: the dry extent t_dry is smaller. At a fixed alpha the
    # balance contains c_f/t_dry only, so lambda(zeta) is unchanged and c_f scales with t_dry
    M["r6_dry_extent_wet"] = b["t"] / ext[4]
    M["r6_cf_wet"] = M["r4_cf_star"] / ext[4]
    M["r6_R_wet"] = M["r6_R_swollen_star"] / ext[4]
    M["r4_star_ext_err"] = err
    M["r4_rhodry_star"] = M["r4_cf_star"] * EW
    M["r4_bordered_vs_roots"] = abs(bordered(cfg, b, a_p * cfg.target_scale, N_SCAN, u0).c_f / cf_s - 1)
    R_p = float(cfg.pn["R_mem"])
    M["r4_R_hu"] = hu(M["r4_R_star"], cfg.pn["R_mem"])
    M["r4_R_gap_pct"] = 100.0 * (M["r4_R_star"] / R_p - 1.0)
    f4 = FIG.loc["fig4_J0p5_midpoint"]
    M["r4_fig4_dev"] = (M["r4_lam_mid_star"] - float(f4["value"])) / float(f4["read_error"])
    M["r6_bracket_pos"] = (R_p - M["r4_R_star"]) / (M["r6_R_swollen_star"] - M["r4_R_star"])
    # alpha band: R at the two ends (extrapolated), monotone over an 11-point scan
    for tag, a in zip(("lo", "hi"), ALPHA_BAND):
        M[f"r4_cf_band_{tag}"], M[f"r4_R_band_{tag}"] = star(cfg, b, a, u0)[0][:2]
    band = np.linspace(*ALPHA_BAND, 11)
    scan = [bordered(cfg, b, a, N_SCAN, u0) for a in (band[::-1] if cfg.band_desc else band)]
    M["_r4_band_steps"] = np.diff([r_of(m, cfg) for m in scan])
    # rounding of x_w2, x_w3 and the printed x^I in place of Eq. 15 (all re-rooted)
    C, P, ps = b["C"], b["P"], b["ps"]
    sens = [M["r4_R_band_lo"], M["r4_R_band_hi"]]
    for s2 in (-1, 1):
        for s3 in (-1, 1):
            kw = dict(l2=lam_iso((C["x_w2"] + s2 * ROUND) * P / ps, C),
                      l3=lam_iso((C["x_w3"] + s3 * ROUND) * P / ps, C))
            sens.append(star(cfg, b, a_p, u0, **kw)[0][1])
    kw = dict(l2=lam_iso(C["x_w2"] / C["x_I_w"], C), l3=lam_iso(C["x_w3"] / C["x_I_w"], C))
    M["r4_R_printed_xI"] = star(cfg, b, a_p, u0, **kw)[0][1]
    sens.append(M["r4_R_printed_xI"])
    M["r4_sens_max_R"] = max(sens)
    M["_r4_sens_below"] = [R_p - r_ for r_ in sens]
    # diagnostic: lambda_2 that gives the printed R at the printed alpha (rule 16: no
    # cause is named; it is the size of the change that would be needed)
    def l2_root(n):
        f = lambda l2: r_of(bordered(cfg, b, a_p, n, u0, l2=l2), cfg) - R_p
        return one_root(f, 4.05, 0.5 * (b["l2"] + b["l3"]), "lambda_2 for the printed R",
                        n_scan=8, xtol=1e-13)
    try:      # lambda_2 above 4 (Eq. 22) and up to midway to lambda_3; none: nan
        M["r6_lambda2_for_R"] = ladder(l2_root)[0][0]
    except ValueError:
        M["r6_lambda2_for_R"] = float("nan")


def part_r5(cfg, b, M):
    """R5: the literal drag of Eqs. 23-24, scanned over the whole c_f range."""
    lit = replace(cfg, reading="literal")
    C = b["C"]
    M["r5_literal_bound"] = drag(b["l2"], C, "literal")
    f = alpha_of_cf(lit, b)
    cfs = np.geomspace(*CF_RANGE, 25)
    a_lit = np.array([f(cf) for cf in cfs])
    M["r5_literal_alpha_max"] = float(a_lit.max())
    M["r5_literal_excess"] = M["r5_literal_alpha_max"] - M["r5_literal_bound"]
    a_p = float(cfg.pn["alpha"])
    r = find_roots(lambda cf: f(cf) - a_p, *CF_RANGE, n_scan=25, log=True, xtol=1e-16)
    M["r5_literal_n_roots"] = len(r["roots"])
    M["_r5_margin"] = float(np.min(np.abs(a_lit - a_p)))


# %%
def second_case(cfg, b, alpha, rh=0, x1=0, x2=0, xl=0, integral=False):
    """Faces of the membrane in the second operating case (p. 2338): the pair lambda_2,
    lambda_3. The arguments ``rh`` to ``xl`` (-1, 0 or 1) shift RelHum1, Table I's x_w1 and
    x_w2, and x_liq3 by half a unit of their last printed digit. With ``integral`` the exponent
    is that of the integral of Eq. 11, (1 + alpha) R T I t_A/(P_A D_wH), not Eq. 14 as printed."""
    C, pn = b["C"], cfg.pn
    half = lambda k: 0.5 * float(Decimal(10) ** Decimal(pn[k]).as_tuple().exponent)
    p = 1.0 / C["x_I_w"]    # activity = relative humidity: x_w over the same saturated fraction
    # Eq. 14: x_w2 - w = (x_w1 - w) e with w = alpha/(1 + alpha). The factor e =
    # exp(R T I t_A/(P_A D_wH)) is the same in both cases; it is taken from Table I
    w = C["alpha"] / (1.0 + C["alpha"])
    e = (C["x_w2"] + x2 * half("x_w2") - w) / (C["x_w1"] + x1 * half("x_w1") - w)
    if integral and cfg.eq14_factor:
        e = e ** ((1.0 + alpha) / (1.0 + C["alpha"]))
    w = alpha / (1.0 + alpha)
    xw2 = w + ((C["RelHum1_2"] + rh * half("RelHum1_2")) * C["x_I_w"] - w) * e
    # the liquid fraction as Table I uses it: x_liq = x_w3 - x^I_w at 80 C (R7)
    xw3 = C["x_I_w"] + C["x_liq3_2"] + xl * half("x_liq3_2")
    return dict(l2=lam_iso(xw2 * p, C), l3=lam_iso(xw3 * p, C)), C["RelHum1_2"] * C["x_I_w"] - xw2


def part_r8(cfg, b, M):
    """R8: the second operating case, with the c_f fitted to Table I."""
    C = b["C"]
    xA, xC = psat(C["T_satA_2"], C) / C["P_A"], psat(C["T_satC_2"], C) / C["P_C"]   # Eq. 2
    M["r8_xI_anode"], M["r8_xI_cathode"] = xA, xC
    a1 = M["r8_alpha_xw1"] = alpha_eq8(C["RelHum1_2"] * C["x_I_w"], xA, C["nu_H"])
    a4 = M["r8_alpha_xw4"] = alpha_eq7_xw4(C["RelHum4_2"] * C["x_I_w"], xC, C["nu_O_2"], C["x_ON"])
    kw, M["r8_anode_drop"] = second_case(cfg, b, a1)
    M["r8_lambda2"], M["r8_lambda3"] = kw["l2"], kw["l3"]
    u = M["r4_cf_star"] / C_REF
    if not np.isfinite(u):
        for k in ("r8_alpha_mem", "r8_gap_xw1_pct", "r8_gap_xw4_pct", "r8_alpha_lo", "r8_alpha_hi",
                  "r8_alpha_nodrop", "r8_cf_xw1", "r8_cf_xw4", "r8_alpha_mem_int",
                  "r8_gap_xw1_int_pct", "r8_gap_xw4_int_pct", "r8_cf_xw1_int", "r8_cf_xw4_int",
                  "r8_gap_max_pct", "r8_alpha_int_lo", "r8_alpha_int_hi", "r8_gap_round_max_pct"):
            M[k] = float("nan")
        return
    at = lambda ns=LADDER_S, **f: ladder(lambda n: [mem(cfg, b, n, **f).solve(u).alpha()], ns)[0][0]
    M["r8_alpha_mem"] = at(LADDER, **kw)
    M["r8_gap_xw1_pct"] = 100.0 * (M["r8_alpha_mem"] / a1 - 1.0)
    M["r8_gap_xw4_pct"] = 100.0 * (M["r8_alpha_mem"] / a4 - 1.0)
    # rounding of RelHum1, x_w1, x_w2 and x_liq3: the two corners that move alpha most
    M["r8_alpha_lo"] = at(**second_case(cfg, b, a1, -1, 1, -1, 1)[0])
    M["r8_alpha_hi"] = at(**second_case(cfg, b, a1, 1, -1, 1, -1)[0])
    M["_r8_inside"] = [min(a - M["r8_alpha_lo"], M["r8_alpha_hi"] - a) for a in (a1, a4)]
    # without the anode drop: x_w2 = x_w1
    M["r8_alpha_nodrop"] = at(l2=lam_iso(C["RelHum1_2"], C), l3=kw["l3"])
    # the c_f that the second case alone would give; none when alpha is above the drag at
    # lambda_2, because lambda rises towards the cathode
    for tag, a in (("xw1", a1), ("xw4", a4)):
        M[f"r8_cf_{tag}"] = (ladder(lambda n: [bordered(cfg, b, a, n, u, **kw).c_f], LADDER_S)[0][0]
                             if a < drag(kw["l2"], C, cfg.reading) else float("nan"))
    # the same with the exponent of the integral of Eq. 11 (factor 1 + alpha)
    kwi, M["_r8_anode_drop_int"] = second_case(cfg, b, a1, integral=True)
    M["r8_alpha_mem_int"] = at(LADDER, **kwi)
    M["r8_gap_xw1_int_pct"] = 100.0 * (M["r8_alpha_mem_int"] / a1 - 1.0)
    M["r8_gap_xw4_int_pct"] = 100.0 * (M["r8_alpha_mem_int"] / a4 - 1.0)
    M["r8_gap_max_pct"] = max(abs(M[k]) for k in ("r8_gap_xw1_pct", "r8_gap_xw4_pct",
                                                  "r8_gap_xw1_int_pct", "r8_gap_xw4_int_pct"))
    # the same corners of the rounding, and the largest deviation over both forms and all corners
    M["r8_alpha_int_lo"] = at(**second_case(cfg, b, a1, -1, 1, -1, 1, integral=True)[0])
    M["r8_alpha_int_hi"] = at(**second_case(cfg, b, a1, 1, -1, 1, -1, integral=True)[0])
    M["r8_gap_round_max_pct"] = max(abs(100.0 * (M[k] / a - 1.0)) for a in (a1, a4) for k in
                                    ("r8_alpha_lo", "r8_alpha_hi", "r8_alpha_int_lo", "r8_alpha_int_hi"))
    for tag, a in (("xw1", a1), ("xw4", a4)):
        M[f"r8_cf_{tag}_int"] = (ladder(lambda n: [bordered(cfg, b, a, n, u, **kwi).c_f], LADDER_S)[0][0]
                                 if a < drag(kwi["l2"], C, cfg.reading) else float("nan"))


def low_current(cfg, b, u, nu_max, n=N_SCAN):
    """Fig. 6 at its lowest current: the membrane coupled to Eqs. 7 and 8 through alpha,
    x_w2 = x_w1 and x_w3 = x_w4 (no electrode drops). nu_max is nu_H at J_max; the flows are held."""
    C, J, p = b["C"], b["C"]["J_low"], b["C"]["P_A"] / b["ps"]
    nuH, nuO = nu_max * C["J_max"] / J, C["nu_O"] * C["J"] / J
    xA, xC = psat(C["T_satA_fig6"], C) / C["P_A"], psat(C["T_sat"], C) / C["P_C"]
    def at(a):
        return mem(cfg, b, n, l2=lam_iso(xw1_eq8(a, xA, nuH) * p, C),
                   l3=lam_iso(xw4_eq7(a, xC, nuO, C["x_ON"]) * p, C), J=J).solve(u)
    a = one_root(lambda a: at(a).alpha() - a, 3.0, 6.0, "alpha at low current", n_scan=4, xtol=1e-12)
    return a, at(a)


def part_full(cfg, b, M):
    """R7: the resistance at full hydration on the readings of R6."""
    u, R = M["r4_cf_star"] / C_REF, {}
    for nu in NU_H_FIG6:
        a, m = low_current(cfg, b, u, nu) if np.isfinite(u) else (float("nan"), None)
        r = ([m.resistance(), m.resistance(swollen=True), m.resistance(swollen=True) / m.swelling()]
             if m else [float("nan")] * 3)
        for k, v in zip(("beta", "R_dry", "R_stretched", "R_wet"), (0.5 * a, *r)):
            R[k] = R.get(k, []) + [v]
            M[f"r7_full_{k}_nu{nu:.0f}"] = v
    if np.isfinite(u):
        p = cfg.pn["R_full_hydration"]
        M["_r7_full_dry"] = [1.0 - abs(hu(x, p)) for x in R["R_dry"]]
        M["_r7_full_stretched"] = [1.0 - abs(hu(x, p)) for x in R["R_stretched"]]


# %%
def part_v12(cfg, b, M):
    """V1 (constant D, closed form) and V2 (zero current, Kirchhoff)."""
    C, T, t = b["C"], b["T"], b["t"]
    D10 = d_lambda(10.0, T, C, cfg.arrh)
    I = b["J"] / (2.0 * C["F"])
    kd = 2.0 * C["eq18_ndrag_sat"] / C["eq18_lambda_ref"]
    M["v1_pe"] = kd * I * t / (CF_REF * D10)
    a_cc, lam_cc = closed_const_d(b["l2"], b["l3"], kd, M["v1_pe"])
    M["v1_alpha_cc"], M["v1_lam_mid_cc"] = a_cc, float(lam_cc(0.5))
    fun = lambda n: (lambda m: [m.alpha(), m.lam_mid()])(
        mem(cfg, b, n, d_const=D10).solve(CF_REF / C_REF))
    ext, _, _ = ladder(fun)
    M["v1_gap_alpha"] = abs(ext[0] / a_cc - 1)
    M["v1_gap_lam_mid"] = abs(ext[1] / M["v1_lam_mid_cc"] - 1)
    # exact by construction: constant D and no current give a linear profile, which the
    # scheme reproduces on any grid (rule 10)
    m = mem(cfg, b, 8, J=0.0, d_const=D10).solve(CF_REF / C_REF)
    lin = b["l2"] + (b["l3"] - b["l2"]) * m.x_c
    M["v1_exact_case_gap"] = float(np.max(np.abs(m.lam.ravel() - lin)))
    # V2: zero current, the flux is -(c_f/t) int D dlambda (Kirchhoff, closed form)
    M["v2_N0_closed"] = -(CF_REF / t) * d_kirchhoff(b["l2"], b["l3"], T, C, cfg.arrh)
    fun0 = lambda n: [mem(cfg, b, n, J=0.0).solve(CF_REF / C_REF).boundary_flux()[0]]
    M["v2_N0_gap"] = abs(ladder(fun0)[0][0] / M["v2_N0_closed"] - 1)
    mu = mem(cfg, b, 64, l2=10.0, l3=10.0, J=0.0).solve(CF_REF / C_REF)
    M["v2_uniform_flux"] = float(np.max(np.abs(mu.face_flux(mu.lam, mu.u))))


def study(cfg):
    """Every number the page reports, for one configuration."""
    M = {}
    b = base(cfg)
    part_props(cfg, b, M)
    part_gas(cfg, b, M)
    part_r3(cfg, b, M)
    part_r4(cfg, b, M)
    part_r5(cfg, b, M)
    part_v12(cfg, b, M)
    part_r8(cfg, b, M)
    part_full(cfg, b, M)
    return M


# %%
M = study(C0)
b0 = base(C0)
I0 = b0["J"] / (2.0 * b0["C"]["F"])
CV = {
    "psat_80C_atm": M["r1_psat_80C"], "xsat_80C_3atm": M["r1_xsat_80C"],
    "lambda_eq16_a1": M["r1_lambda_a1"], "ndrag_lambda14": M["r1_ndrag14"],
    "lambda2_anode": M["r1_lambda2"], "lambda3_cathode": M["r1_lambda3"],
    "Dlam_80C_lambda10_cm2s": M["r1_D80_lambda10"], "Dlam_30C_lambda10_cm2s": M["r1_D30_lambda10"],
    "sigma_80C_lambda14_Scm": M["r1_sigma80_lambda14"], "Rmem_uniform_lambda14": M["r7_R_uniform14"],
    "Rmem_uniform_lambda15": M["r7_R_uniform15"], "Rmem_uniform_lambda14_50um": M["r7_R_50um"],
    "drag_literal_max_alpha": M["r5_literal_bound"], "Dratio_eq21_lambda3": M["r1_Dratio3"],
    "Dratio_eq21_lambda14": M["r1_Dratio14"], "alpha_from_xw1_eq8": M["r2_alpha_xw1"],
    "alpha_from_xw4_eq7": M["r2_alpha_xw4"], "alpha_from_xO4_eq7": M["r2_alpha_xO4"],
    "relhum1_printed_xsat": M["r2_relhum1"], "relhum4_printed_xsat": M["r2_relhum4"],
    "Vcell_eq27_xliq0": M["r7_vcell_xliq0"], "Vcell_eq27_xliq0.077": M["r7_vcell_xliq077"],
    "Jlim_O2_linear_extrap": M["r7_jlim"], "alpha_cfref": M["r3_alpha"],
    "beta_cfref": 0.5 * M["r3_alpha"], "Rmem_cfref_ohmcm2": M["r3_R"],
    "lambda_mid_cfref": M["r3_lam_mid"], "cf_star_alpha0p4_molcm3": M["r4_cf_star"],
    "rhodry_star_at_EW1100_gcm3": M["r4_rhodry_star"], "Rmem_cfstar_ohmcm2": M["r4_R_star"],
    "Pe_constD": M["v1_pe"], "alpha_constD_closed": M["v1_alpha_cc"],
    "lambda_mid_constD_closed": M["v1_lam_mid_cc"], "N0_zero_current_molcm2s": M["v2_N0_closed"],
    "lambda2_for_R0p285": M["r6_lambda2_for_R"]}
with contextlib.redirect_stdout(io.StringIO()):
    DEV = assert_check_values(CV, page=PAGE)
say("Check values: <<n:d>> of <<t:d>> rows agree, each inside its own tolerance "
    "(rtol 1e-11 to 1e-8); worst relative deviation <<w:.1e>>.",
    n=len(DEV), t=len(CV), w=max(abs(v) for v in DEV.values()))

# %% [markdown]
# ## Results
#
# ### R1: the property correlations against the paper's own statements

# %%
say("Eq. 16 at $a$ = 1 gives $\\lambda$ = <<la:.3f>> (text: 14, <<lah:.3f>> half-units); "
    "Eq. 18 gives $n_{drag}(14)$ = <<nd:.4f>> (p. 2340: 1.59, <<ndh:.2f>> half-units), and <<nd11:.2f>> at "
    "$\\lambda$ = 11, where the paper measured about 0.9 (p. 2336). At 80 °C "
    "Eq. 15 gives $P_{sat}$ = <<ps:.6f>> atm, so $P_{sat}/P$ = <<xs:.6f>>, <<xsh:.2f>> half-units of the last digit "
    "of Table I's 0.1558, inside the <<xsa:.2f>> that rounding of Eq. 15's four coefficients allows. The interface "
    "values are $\\lambda_2$ = <<l2:.4f>> (Eq. 16 at $x_{w2}$) and $\\lambda_3$ = <<l3:.4f>> (Eq. 17 "
    "at $x_{w3}$, above saturation).",
    la=M["r1_lambda_a1"], lah=M["r1_lambda_a1_hu"], nd=M["r1_ndrag14"], ndh=M["r1_ndrag14_hu"],
    nd11=ndrag(11.0, b0["C"]),
    ps=M["r1_psat_80C"], xs=M["r1_xsat_80C"], xsh=M["r1_xsat_hu"], xsa=M["r1_xsat_allow_hu"], l2=M["r1_lambda2"], l3=M["r1_lambda3"])
say("p. 2340: \"the effect D becomes almost independent of water content (Fig. 3), at a level of "
    "1.2 · 10<sup>-6</sup> cm<sup>2</sup>/s\". Eq. 22 at 30 °C runs from <<mn:.4f>>e-6 to <<mx:.4f>>e-6 "
    "cm²/s over $\\lambda$ = 6 to 14 and rounds to 1.2e-6 only for $\\lambda$ between <<lo:.3f>> "
    "and <<hi:.3f>> (roots of the band edge 1.25e-6).",
    mn=M["r1_D30_min"], mx=M["r1_D30_max"], lo=M["r1_D30_round_lo"], hi=M["r1_D30_round_hi"])
say("**Fig. 3 decides between Eqs. 20 and 21.** Eq. 21 gives $D_\\lambda/D'$ = <<r3:.4f>> at "
    "$\\lambda$ = 3, <<d:.2f>> reading errors from the read peak of the dotted curve; Eq. 20, with "
    "its extra factor $\\lambda$, would be <<d20:.0f>> reading errors away (off the 0 to 6 axis). "
    "The page uses Eq. 21, which is also what re-deriving Eq. 20 gives.",
    r3=M["r1_Dratio3"], d=M["r1_fig3_dev"], d20=M["r1_fig3_dev_eq20"])

# %% [markdown]
# ### R2: the gas side of Table I closes on alpha

# %%
_n_r2 = int(sum(v > 0 for v in M["_r2_inside"]))
say("Solved for $\\alpha$ with the printed $x^I_w$ = 0.1558, Eq. 8 at $x_{w1}$ gives <<a1:.4f>>, "
    "Eq. 7 at $x_{w4}$ <<a4:.4f>> and at $x_{O4}$ <<ao:.4f>>: <<n:d>> of <<t:d>> round to Table I's "
    "$\\alpha$ = 0.4. The relative humidities are $x_{w1}/x^I$ = <<h1:.6f>> (<<h1h:.2f>> half-units "
    "from Rel Hum<sub>1</sub> = 0.6515) and $x_{w4}/x^I$ = <<h4:.6f>> (<<h4h:.2f>> half-units from "
    "Rel Hum<sub>4</sub> = 1.4535): the second is <<h4h:.2f>> half-units off, inside the <<h4a:.2f>> that half-unit rounding of $x_{w4}$ and $x^I_w$ allows.",
    a1=M["r2_alpha_xw1"], a4=M["r2_alpha_xw4"], ao=M["r2_alpha_xO4"], n=_n_r2, t=len(M["_r2_inside"]),
    h1=M["r2_relhum1"], h1h=M["r2_relhum1_hu"], h4=M["r2_relhum4"], h4h=M["r2_relhum4_hu"], h4a=M["r2_relhum4_allow_hu"])

# %% [markdown]
# ### R3: the membrane profile, solved with pymrm
#
# At the assumed $c_f$ = 1.8e-3 mol/cm³ (not the authors' value), extrapolated on the
# ladder. The plot shows the profile and the split of the constant net flux into drag and
# back-diffusion along the membrane; the Fig. 4 read at 0.5 A/cm² is overlaid (the caption's
# $\nu_H$ = 1 at 1 A/cm² contradicts the text of p. 2338, which sides with Table I; see R4).

# %%
say("At $c_f$ = 1.8e-3 mol/cm³: $\\alpha$ = <<a:.5f>> ($\\beta$ = <<be:.5f>>), $R_{mem}$ = <<R:.5f>> "
    "Ω cm², $\\lambda(t_{mem}/2)$ = <<lm:.4f>>.",
    a=M["r3_alpha"], be=0.5 * M["r3_alpha"], R=M["r3_R"], lm=M["r3_lam_mid"])
_m_ref = mem(C0, b0, 400).solve(CF_REF / C_REF)
_m_star = bordered(C0, b0, float(PN["alpha"]), 400, M["r4_cf_star"] / C_REF)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for m_, lab in ((_m_ref, "$c_f$ = 1.8e-3 (assumed)"), (_m_star, "$c_f^{\\ast}$ ($\\alpha$ = 0.4)")):
    ax[0].plot(m_.x_c, m_.lam.ravel(), label=lab)
_f4 = FIG.loc["fig4_J0p5_midpoint"]
ax[0].errorbar([0.5], [float(_f4["value"])], yerr=[float(_f4["read_error"])], fmt="ks", ms=4,
               label="Fig. 4 read, 0.5 A/cm² (figure read)")
ax[0].set(xlabel="$z/t_{mem}$ (0: anode, 1: cathode)", ylabel="$\\lambda$", title="water content")
ax[0].legend(fontsize=8)
lf = _m_star.face_lambda(_m_star.lam)
dr = drag(lf, b0["C"]) * np.ones_like(lf)
net = _m_star.face_flux(_m_star.lam, _m_star.u) * _m_star.q / _m_star.I
ax[1].plot(_m_star.x_f, dr, label="drag, $5\\lambda/22$")
ax[1].plot(_m_star.x_f, dr - net, label="back-diffusion")
ax[1].plot(_m_star.x_f, net, label="net, $\\alpha$")
ax[1].set(xlabel="$z/t_{mem}$", ylabel="water flux / $I$", title="flux split at $c_f^{\\ast}$")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R4: the fixed-charge concentration for the printed alpha, and the resistance there

# %%
_n_sens = int(sum(v > 0 for v in M["_r4_sens_below"]))
say("The bordered Newton solve with the row $\\alpha$ - 0.4 = 0 gives $c_f^{\\ast}$ = <<cf:.5e>> mol/cm³ "
    "(a dry density of <<rho:.4f>> g/cm³ at an equivalent weight of 1100, a page assumption); "
    "`find_roots` finds the same single root on 1e-4 to 1e-2 mol/cm³ to <<g:.0e>> on the same "
    "grid. There $R_{mem}$ = <<R:.5f>> Ω cm², <<pct:.2f>> % against the printed 0.285, which is "
    "<<h:.1f>> half-units of its last digit. Over the half-unit band of the printed $\\alpha$ "
    "(0.35 to 0.45) $R_{mem}$ rises from <<lo:.5f>> to <<hi:.5f>> (<<nm:d>> of <<nt:d>> steps of an "
    "11-point scan rise); rounding $x_{w2}$ "
    "and $x_{w3}$ by half a unit and using the printed $x^I_w$ = 0.1558 for $P_{sat}/P$ (which "
    "gives <<px:.5f>>) keep it below 0.285: <<n:d>> of <<t:d>> cases, largest <<mx:.5f>>. At "
    "$c_f^{\\ast}$, $\\lambda(t_{mem}/2)$ = <<lm:.3f>>, <<f4:.2f>> reading errors from the Fig. 4 read. "
    "The caption of Fig. 4 ($\\nu_H$ = 1 at 1 A/cm²) contradicts the text of p. 2338, \"The J = 0.5 A/cm² "
    "curve, corresponding to the values of Table I\". Eq. 8 sides with the text: at $\\nu_H$ = 2 "
    "Table I's $x_{w1}$ gives $\\alpha$ = <<a2:.3f>>, not 0.4 (and all the water in the feed would give <<amax:.4f>>).",
    a2=M["r2_alpha_xw1_nuH2"],
    cf=M["r4_cf_star"], rho=M["r4_rhodry_star"], g=max(M["r4_bordered_vs_roots"], 1e-16),
    R=M["r4_R_star"], pct=M["r4_R_gap_pct"], h=M["r4_R_hu"], lo=M["r4_R_band_lo"],
    hi=M["r4_R_band_hi"], px=M["r4_R_printed_xI"], n=_n_sens, t=len(M["_r4_sens_below"]),
    mx=M["r4_sens_max_R"], lm=M["r4_lam_mid_star"], f4=M["r4_fig4_dev"], amax=M["r2_alpha_max_nuH2"],
    nm=int(sum(v > 0 for v in M["_r4_band_steps"])), nt=len(M["_r4_band_steps"]))

# %% [markdown]
# ### R5: the literal Eq. 24 cannot carry the printed alpha
#
# Read literally, the drag per H<sub>2</sub> is $5\lambda^2/484$. The balance then has a
# fixed point where drag equals $\alpha$: a profile that rises from $\lambda_2$ to
# $\lambda_3$ needs $d\lambda/dz > 0$ at $\lambda_2$, so $\alpha < 5\lambda_2^2/484$ for any
# $\rho_{dry}/M_m$ and any $D_\lambda > 0$ (a structural bound, no break row can move it).

# %%
say("With $\\lambda_2$ = <<l2:.4f>> the bound is $\\alpha$ < <<bd:.4f>>. The scan of the literal "
    "reading over $c_f$ = 1e-4 to 1e-2 mol/cm³ (25 points, pymrm solves) reaches at most "
    "$\\alpha$ = <<am:.4f>>, the bound itself as $c_f$ goes to zero, and has <<nr:d>> roots of $\\alpha$ = 0.4: the literal Eqs. 23 and 24 "
    "cannot give Table I for any value of the unprinted constant.",
    l2=M["r1_lambda2"], bd=M["r5_literal_bound"], am=M["r5_literal_alpha_max"],
    nr=M["r5_literal_n_roots"])

# %% [markdown]
# ### R6: the thickness convention and the printed resistance
#
# Eq. 26 integrates $dz/\sigma$, and $z$ is "fixed to the dry membrane" (p. 2337), where "dry
# membrane thickness dimensions are expanded by the factor $(1 + s\lambda)$". The paper does not
# say whether $t_{mem}$ = 0.0175 cm is dry or wet. Three readings:
#
# 1. **Dry coordinate**, Eq. 26 as printed: 0.0175 cm is the dry thickness and
#    $R = \int dz/\sigma$.
# 2. **Stretched path**: 0.0175 cm is the dry thickness and the current path is stretched by the
#    swelling, $R = \int (1 + s\lambda)\,dz/\sigma$ over 0.0175 cm.
# 3. **Wet thickness**: 0.0175 cm is the thickness of the swollen membrane at this condition. The
#    integral of reading 2 then runs over a smaller dry extent, 0.0175 cm divided by the mean of
#    $1 + s\lambda$. The balance contains $c_f$ and the dry extent only as their ratio, so the
#    profile at $\alpha$ = 0.4 is the same and $c_f$ is smaller by the same factor.

# %%
say("At $\\alpha$ = 0.4 the dry coordinate gives <<rd:.5f>>, the stretched path <<rs:.5f>> and the wet "
    "thickness <<rw:.4f>> Ω cm² (dry extent <<te:.5f>> cm, $c_f$ = <<cw:.3e>> mol/cm³). None gives the "
    "printed 0.285. It lies <<pos:.3f>> of the way from the dry coordinate to the stretched path, but the "
    "paper's own resistance at full hydration speaks against the stretched path (R7), so the cause of the "
    "gap is not established. For comparison, keeping "
    "$\\alpha$ = 0.4 and re-rooting $c_f$, the printed 0.285 would need $\\lambda_2$ = <<l2r:.4f>> "
    "instead of <<l2:.4f>>.",
    rd=M["r4_R_star"], rs=M["r6_R_swollen_star"], pos=M["r6_bracket_pos"], rw=M["r6_R_wet"],
    te=M["r6_dry_extent_wet"], cw=M["r6_cf_wet"],
    l2r=M["r6_lambda2_for_R"], l2=M["r1_lambda2"])

# %% [markdown]
# ### R7: the printed side claims

# %%
say("**Cell voltage.** Eq. 27 with Table I's $R_{mem}$ and $x_{O3}$ and $x_{liq}$ = 0.077 (the "
    "liquid fraction that Table I gives for interface 4; it equals $x_{w3} - x^I_w$ = <<x3:.4f>>, "
    "not $x_{w4} - x^I_w$ = <<x4:.4f>>) gives $V_{cell}$ = <<v:.5f>> V, <<vh:.2f>> "
    "half-units from 0.668; with $x_{liq}$ = 0 it gives <<v0:.5f>> V (<<v0h:.1f>> half-units).",
    v=M["r7_vcell_xliq077"], vh=M["r7_vcell_hu"], v0=M["r7_vcell_xliq0"], v0h=M["r7_vcell_xliq0_hu"],
    x3=M["r2_xliq_at3"], x4=M["r2_xliq_at4"])
say("**Full hydration.** p. 2339: \"near 14 water molecules per membrane charge site throughout "
    "its thickness, and the resistance approaches 0.13 Ω-cm<sup>2</sup>\". A uniform $\\lambda$ = 14 "
    "gives <<r14:.4f>> Ω cm² (<<r14h:.1f>> half-units), $\\lambda$ = 15 gives <<r15:.4f>> "
    "(<<r15h:.1f>>). The statement belongs to Fig. 6 at low current (anode humidifier at 105 °C). "
    "At its lowest current, 0.1 A/cm², the membrane with $c_f^{\\ast}$, coupled to Eqs. 7 and 8 without "
    "electrode drops, gives on the dry coordinate <<d1:.4f>> at $\\nu_H$ = 1 and <<d4:.4f>> at $\\nu_H$ = 4 "
    "(<<nd:d>> of 2 round to 0.13), and on the stretched path <<s1:.4f>> and <<s4:.4f>> (<<ns:d>> of 2). "
    "The printed 0.13 therefore agrees with the dry coordinate and not with the stretched path. It does not "
    "test the wet thickness: in a nearly uniform profile the two swelling factors cancel (<<w1:.4f>> and "
    "<<w4:.4f>>). The flux ratio there is $\\beta$ = <<b1:.3f>> and <<b4:.3f>>; the text says \"about 2.3 at "
    "0.1 A/cm<sup>2</sup>\". **Thin membrane.** p. 2340: \"With the thin 50 µm membrane, not only is the "
    "resistance less than 0.05 Ω-cm<sup>2</sup>\": uniform $\\lambda$ = 14 gives <<r50:.4f>>, "
    "<<m50:.4f>> below 0.05. **Oxygen.** p. 2338: the O<sub>2</sub> pressure \"has dropped (at 0.5 "
    "A/cm<sup>2</sup>) only by about 5% across the cathode\" (<<o2:.2f>> % from $x_{O3}$ and "
    "$x_{O4}$) and \"the limiting current set by oxygen diffusion through the cathode is about 10 "
    "A/cm<sup>2</sup>\": a linear extrapolation gives <<jl:.3f>> A/cm².",
    r14=M["r7_R_uniform14"], r14h=M["r7_R_uniform14_hu"], r15=M["r7_R_uniform15"],
    r15h=M["r7_R_uniform15_hu"], r50=M["r7_R_50um"], m50=M["r7_R_50um_margin"],
    o2=M["r7_o2_drop_pct"], jl=M["r7_jlim"],
    d1=M["r7_full_R_dry_nu1"], d4=M["r7_full_R_dry_nu4"], s1=M["r7_full_R_stretched_nu1"],
    s4=M["r7_full_R_stretched_nu4"], w1=M["r7_full_R_wet_nu1"], w4=M["r7_full_R_wet_nu4"],
    b1=M["r7_full_beta_nu1"], b4=M["r7_full_beta_nu4"],
    nd=int(sum(v > 0 for v in M["_r7_full_dry"])), ns=int(sum(v > 0 for v in M["_r7_full_stretched"])))

# %% [markdown]
# ### R8: the fitted constant at the second operating case
#
# "Under different operating conditions" (p. 2338) the paper gives a second case, "referring to
# the previous base case": the anode humidifier at 105 °C, the cathode humidifier at 20 °C and
# $\nu_O$ = 8.4. It prints the relative humidities of the two flow channels, 0.914 and 0.930, and
# $x_{liq,3}$ = 0.0035, but not $\alpha$ or $R_{mem}$. What enters, and what is tested:
#
# - **From Table I:** $J$, $\nu_H$, the pressures, the cell temperature and $t_{mem}$, unchanged; the
#   saturated fraction 0.1558 that its relative humidities refer to, also in the activity
#   $x_wP/P_{sat}$ of Eqs. 16 and 17, which is the relative humidity (p. 2336); and the factor
#   $\exp[RTIt_A/(P_AD_{wH})]$ of Eq. 14 as printed, which is then the same in both cases, from
#   $x_{w1}$, $x_{w2}$ and $\alpha$.
# - **From the second case:** $x_{w1}$ from the anode humidity, then $x_{w2}$ by Eq. 14 and
#   $\lambda_2$ by Eq. 16; $x_{w3} = 0.1558 + x_{liq,3}$ (the definition that Table I's 0.077 follows,
#   R7) and $\lambda_3$ by Eq. 17.
# - **Tested:** the membrane with $c_f^{\ast}$ from Table I, nothing refitted, gives $\alpha$. The two
#   printed humidities give $\alpha$ without the membrane, through Eq. 8 (anode) and Eq. 7 (cathode).
#
# Eq. 14 is printed without the factor $1+\alpha$ that the integral of Eq. 11 has:
# $x_{w2} = (x_{w1} - \frac{\alpha}{1+\alpha}) \exp[(1+\alpha) RTIt_A/(P_AD_{wH})] + \frac{\alpha}{1+\alpha}$
# (Eqs. 11 and 14 read on the page image). Both forms are computed. For the integral the factor
# of Table I is raised to the power $(1+\alpha)/(1+\alpha_{\mathrm{Table\,I}})$.

# %%
say("Eq. 8 gives $\\alpha$ = <<a1:.4f>> and Eq. 7 gives <<a4:.4f>> (inlet water fractions <<xa:.4f>> and <<xc:.5f>> "
    "from Eqs. 2 and 15). The membrane, from $\\lambda_2$ = <<l2:.3f>> to $\\lambda_3$ = <<l3:.3f>>, gives "
    "$\\alpha$ = <<am:.4f>>: <<g1:+.2f>> % and <<g4:+.2f>> %. Rounding of the anode humidity, $x_{w1}$, $x_{w2}$ "
    "and $x_{liq,3}$ moves it between <<lo:.4f>> and <<hi:.4f>>, and <<n:d>> of 2 gas-side values lie inside. The "
    "anode drop $x_{w1} - x_{w2}$ = <<dx:.5f>> matters: without it the membrane gives <<a0:.4f>>.",
    a1=M["r8_alpha_xw1"], a4=M["r8_alpha_xw4"], xa=M["r8_xI_anode"], xc=M["r8_xI_cathode"],
    l2=M["r8_lambda2"], l3=M["r8_lambda3"], am=M["r8_alpha_mem"], g1=M["r8_gap_xw1_pct"],
    g4=M["r8_gap_xw4_pct"], lo=M["r8_alpha_lo"], hi=M["r8_alpha_hi"], dx=M["r8_anode_drop"],
    a0=M["r8_alpha_nodrop"], n=int(sum(v > 0 for v in M["_r8_inside"])))
say("The integral of Eq. 11 has a factor $1+\\alpha$ in the exponent, which the printed Eq. 14 lacks. With "
    "it the anode drop is <<dx:.5f>> and the membrane gives $\\alpha$ = <<am:.4f>>: <<g1:+.2f>> % against "
    "Eq. 8 and <<g4:+.2f>> % against Eq. 7. The largest of the four deviations, with either form, is "
    "<<mx:.2f>> %. Over the same rounding this form gives <<il:.4f>> to <<ih:.4f>>. With either form the range "
    "contains both gas-side values, so this case does not decide between the two forms; over both ranges the "
    "largest deviation is <<rm:.1f>> %.", il=M["r8_alpha_int_lo"], ih=M["r8_alpha_int_hi"],
    rm=M["r8_gap_round_max_pct"], dx=M["_r8_anode_drop_int"], am=M["r8_alpha_mem_int"], g1=M["r8_gap_xw1_int_pct"],
    g4=M["r8_gap_xw4_int_pct"], mx=M["r8_gap_max_pct"])
say("How sharp is the test? The drag at $\\lambda_2$ alone would be <<d2:.3f>>, so back-diffusion, the term "
    "with $c_f$, offsets only <<bd:.0f>> % of it at the anode face: the test is mild. Fitted to the second case alone, $c_f$ is <<c1:.3e>> (Eq. 8) or "
    "<<c4:.3e>> mol/cm³ (Eq. 7) with Eq. 14 as printed, <<p1:+.1f>> % and <<p4:+.1f>> % from $c_f^{\\ast}$; "
    "with the integral of Eq. 11 it is <<i1:.3e>> and <<i4:.3e>> mol/cm³, <<q1:+.1f>> % and <<q4:+.1f>> %. The rounding of "
    "Table I's $\\alpha$ (0.35 to 0.45) alone allows <<clo:.3e>> down to <<chi:.3e>>.",
    i1=M["r8_cf_xw1_int"], i4=M["r8_cf_xw4_int"], q1=100 * (M["r8_cf_xw1_int"] / M["r4_cf_star"] - 1),
    q4=100 * (M["r8_cf_xw4_int"] / M["r4_cf_star"] - 1),
    d2=drag(M["r8_lambda2"], b0["C"]),
    bd=100 * (1 - M["r8_alpha_mem"] / drag(M["r8_lambda2"], b0["C"])),
    c1=M["r8_cf_xw1"], c4=M["r8_cf_xw4"], p1=100 * (M["r8_cf_xw1"] / M["r4_cf_star"] - 1),
    p4=100 * (M["r8_cf_xw4"] / M["r4_cf_star"] - 1), clo=M["r4_cf_band_lo"], chi=M["r4_cf_band_hi"])

# %% [markdown]
# ## Validation
#
# None of these uses the paper's numbers.

# %%
say("**V1 constant $D$, linear drag.** With $D = D_\\lambda(10)$ at 80 °C the balance has the "
    "closed form $\\lambda = \\alpha/k + K e^{Pe\\,\\zeta}$ with $k$ = 5/22 (Pe = <<pe:.4f>>): $\\alpha$ = <<a:.6f>>, "
    "$\\lambda(1/2)$ = <<lm:.5f>>. The extrapolated pymrm solve meets them to <<ga:.0e>> and "
    "<<gm:.0e>> (relative). With no current the exact profile is linear and the scheme "
    "reproduces it to <<ex:.0e>> on 8 cells (exact by construction).",
    pe=M["v1_pe"], a=M["v1_alpha_cc"], lm=M["v1_lam_mid_cc"], ga=max(M["v1_gap_alpha"], 1e-16),
    gm=max(M["v1_gap_lam_mid"], 1e-16), ex=max(M["v1_exact_case_gap"], 1e-16))
say("**V2 zero current.** The flux is then $-(c_f/t)\\int_{\\lambda_2}^{\\lambda_3} D_\\lambda d\\lambda$ "
    "= <<n0:.5e>> mol/(cm² s) (Kirchhoff, closed form); the extrapolated pymrm face flux meets it "
    "to <<g0:.0e>>. A uniform $\\lambda$ carries no flux: zero on every face to the Newton tolerance "
    "(here <<u:.0e>> in units of $c_{ref}D_{unit}/t_{mem}$, with $c_{ref}$ = 1 mmol/cm³ and "
    "$D_{unit}$ = 1e-6 cm²/s).",
    n0=M["v2_N0_closed"], g0=max(M["v2_N0_gap"], 1e-16), u=max(M["v2_uniform_flux"], 1e-17))
say("**V3 discrete water balance.** On 3200 cells the face flux is constant across all faces to "
    "<<sp:.0e>> relative (Newton tolerance 1e-11 on $\\lambda$), and the anode and cathode fluxes "
    "from `compute_boundary_values` equal the operator's face fluxes to <<cb:.0e>>.",
    sp=max(M["v3_flux_spread"], 1e-16), cb=max(M["v3_face_vs_cbv"], 1e-16))
say("**V4 refinement.** On 24 to 384 cells the observed orders of $\\alpha$, $R_{mem}$ and "
    "$\\lambda(1/2)$ lie between <<omin:.4f>> and <<omax:.4f>> (theory 2); the finest difference "
    "is <<rf:.1e>> times its round-off companion (the same solve from another starting state). "
    "On the production ladder the extrapolation changes the 3200-cell values by at most "
    "<<e3:.1e>> (R3) and <<e4:.1e>> (R4) relative.",
    omin=min(M[f"v4_{k}_order_min"] for k in ("alpha", "R", "lam_mid")),
    omax=max(M[f"v4_{k}_order_max"] for k in ("alpha", "R", "lam_mid")),
    rf=M["v4_finest_over_roundoff"], e3=M["r3_ext_err"], e4=M["r4_star_ext_err"])
say("**V5 second route.** <<n:d>> values from a route that shares no code with this page "
    "(quadrature of $z(\\lambda)$, no pymrm) agree, each inside its own tolerance.", n=len(DEV))

# %% [markdown]
# ### The claims

# %%
RTOL = 1e-6
STRUCTURAL = {
    "r5_literal_excess": "fixed-point bound: alpha below the drag at lambda_2 for any c_f and D",
    "v1_exact_case_gap": "the scheme is exact for a linear profile",
    "v2_uniform_flux": "a uniform lambda has zero gradient on every face",
    "v3_flux_spread": "the discrete divergence telescopes: one flux on every face",
    "v3_face_vs_cbv": "compute_boundary_values and construct_grad share the boundary stencil",
}
BOUNDS = {
    "r5_literal_excess": (None, 0.0, "theory", STRUCTURAL["r5_literal_excess"]),
    "v1_exact_case_gap": (None, 1e-12, "identity", STRUCTURAL["v1_exact_case_gap"]),
    "v2_uniform_flux": (None, 1e-10, "tolerance", STRUCTURAL["v2_uniform_flux"] + ", to the newton tolerance"),
    "v3_flux_spread": (None, 1e-9, "tolerance", "newton tol 1e-11 on lambda, 3200 cells"),
    "v3_face_vs_cbv": (None, 1e-12, "identity", STRUCTURAL["v3_face_vs_cbv"]),
    "v1_gap_alpha": (None, 1e-9, "chosen", "extrapolated O(h^4) remainder on 200 to 3200 cells"),
    "v1_gap_lam_mid": (None, 1e-9, "chosen", "extrapolated O(h^4) remainder on 200 to 3200 cells"),
    "v2_N0_gap": (None, 1e-9, "chosen", "extrapolated O(h^4) remainder on 200 to 3200 cells"),
    "r4_bordered_vs_roots": (None, 1e-10, "tolerance", "brentq xtol 1e-16 on c_f ~ 1.7e-3, newton tol"),
    "r3_ext_err": (None, 1e-6, "chosen", "grid error left at 3200 cells, second order"),
    "r4_star_ext_err": (None, 1e-6, "chosen", "grid error left at 3200 cells, second order"),
    "v4_finest_over_roundoff": (1e3, None, "chosen", "finest difference 1e3 times round-off"),
    "r7_R_50um_margin": (0.0, None, "chosen", "p. 2340: less than 0.05 Ohm cm2"),
}
for k in ("alpha", "R", "lam_mid"):
    for e in ("min", "max"):
        BOUNDS[f"v4_{k}_order_{e}"] = (1.9, 2.1, "theory", "central fluxes, second order: 2")
EXACT = {"r5_literal_n_roots"}


def register(M):
    """Register every reported number with its kind."""
    for name, v in M.items():
        if name.startswith("_"):
            continue
        if name in BOUNDS:
            lo, hi, basis, note = BOUNDS[name]
            claims.bound(name, v, min=lo, max=hi, basis=basis, structural=name in STRUCTURAL,
                         note=note)
        elif name in EXACT:
            claims.exact(name, v, margin=M["_r5_margin"], min_margin=0.05,
                         note="roots of alpha = 0.4 under the literal drag; margin: closest alpha")
        else:
            claims.value(name, v, rtol=RTOL)
    claims.count("r2_n_round", M["_r2_inside"], 0.0, min_margin=0.1,
                 note="alpha from x_w1, x_w4, x_O4 inside half a unit of the printed 0.4")
    claims.count("r4_sens_n_below", M["_r4_sens_below"], 0.0, min_margin=1e-3,
                 note="alpha band ends, x_w rounding, printed x^I: R below the printed 0.285")
    claims.count("r4_band_monotone", M["_r4_band_steps"], 0.0, min_margin=1e-6,
                 note="R increasing along 11 alpha values in the band")
    claims.count("r7_full_n_dry", M["_r7_full_dry"], 0.0, min_margin=0.1,
                 note="R at full hydration, dry coordinate, inside half a unit of the printed 0.13")
    claims.count("r7_full_n_stretched", M["_r7_full_stretched"], 0.0, min_margin=0.1,
                 note="the same on the stretched path")
    claims.count("r8_n_inside", M["_r8_inside"], 0.0, min_margin=1e-3,
                 note="alpha from Eqs. 8 and 7 inside the rounding band of the membrane's alpha")


def derived(M):
    """The counts a break row records, from its own study."""
    n_pos = lambda k: int(sum(v > 0 for v in M[k])) if k in M else float("nan")
    return {"r7_full_n_dry": n_pos("_r7_full_dry"),
            "r7_full_n_stretched": n_pos("_r7_full_stretched"), "r8_n_inside": n_pos("_r8_inside"),
            "r2_n_round": int(sum(v > 0 for v in M["_r2_inside"])),
            "r4_sens_n_below": (int(sum(v > 0 for v in M["_r4_sens_below"]))
                                if "_r4_sens_below" in M else float("nan")),
            "r4_band_monotone": (int(sum(v > 0 for v in M["_r4_band_steps"]))
                                 if "_r4_band_steps" in M else float("nan"))}


register(M)

# %% [markdown]
# ### The break table
#
# Every non-structural number registered above has a row that moves it. Each row injects
# one defect through `Cfg` (a reading of the paper, a printed entry, a solver or grid
# setting, the direction of the alpha-band scan) and reruns the study; the claims it fails are counted. Only finite values are
# recorded, and a row under which the study raises is listed as a crash. One exception
# (rule 11): under the literal drag no $c_f$ gives $\alpha$ = 0.4 (R5 shows it on the whole
# range), so the claims at $c_f^{\ast}$ record nan. The structural claims, which no row moves,
# are the five named in `STRUCTURAL`: the literal-drag bound, the exact linear case of V1,
# the zero flux of a uniform profile, and the two face-flux identities of V3. The control
# fails nothing.

# %%
def printed_row(item, new):
    """A break row that mistypes one printed entry."""
    pn = dict(PN)
    old, pn[item] = pn[item], new
    return f"printed {item} {old} -> {new}", replace(C0, pn=pn)


_s = float(PN["eq21_s"])
DEFECTS = [
    ("literal drag of Eqs. 23-24 (lambda/22 twice)", replace(C0, reading="literal")),
    ("Arrhenius factor omitted in Eq. 22", replace(C0, arrh=False)),
    ("Eq. 20 read with its extra lambda", replace(C0, eq20=True)),
    ("Eq. 26 with the swollen factor (1 + s lambda)", replace(C0, swollen=True)),
    (f"thickness divided by the wet-to-dry ratio 1 + 14 s ({1 + 14 * _s:.4f})",
     replace(C0, t_scale=1.0 / (1.0 + 14.0 * _s))),
    ("T = 303 K in the Tafel slope of Eq. 27", replace(C0, tafel_T_K=303.0)),
    ("face lambda from the left cell (one-sided)", replace(C0, scheme=Scheme(face="left"))),
    ("bordered row alpha 1e-6 high", replace(C0, target_scale=1.0 + 1e-6)),
    ("round-off companion with lambda_2 1e-6 high", replace(C0, comp_dl2=1e-6)),
    ("alpha band scanned from high to low", replace(C0, band_desc=True)),
    printed_row("nu_H", "3"),
    printed_row("x_w1", "0.1016"),
    printed_row("x_w2", "0.1014"),
    printed_row("x_w4", "0.2265"),
    printed_row("x_O3", "0.1339"),
    printed_row("x_O4", "0.1404"),
    printed_row("x_liq4", "0.087"),
    printed_row("x_I_w", "0.1556"),
    printed_row("R_mem", "0.280"),
    printed_row("alpha", "0.2"),
    printed_row("V_cell", "0.665"),
    printed_row("eq15_c0", "-2.1784"),
    printed_row("eq16_c1", "17.91"),
    printed_row("eq18_ndrag_sat", "2.0"),
    printed_row("eq21_s", "0.0136"),
    printed_row("eq22_c0", "2.573"),
    printed_row("eq25_c1", "0.005239"),
    printed_row("lambda_sat_30C", "15"),
    printed_row("ndrag_lambda14", "1.60"),
    printed_row("D_level_30C", "1.3e-6"),
    printed_row("R_full_hydration", "0.14"),
    printed_row("R_50um_bound", "0.04"),
    printed_row("Jlim_O2", "9"),
    printed_row("O2_drop_pct", "6"),
    printed_row("RelHum1_2", "0.904"),
    printed_row("RelHum4_2", "0.920"),
    ("exponent of the integral of Eq. 11 without the factor 1 + alpha", replace(C0, eq14_factor=False)),
]
CONTROLS = [("control: clean rerun", C0)]
claims.define_rows([r_ for r_, _ in CONTROLS + DEFECTS])
BREAK, CRASH = [], {}
for row, c_ in CONTROLS + DEFECTS:
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            Mb = study(c_)
        Mb.update(derived(Mb))
    except (ValueError, RuntimeError, ZeroDivisionError) as e:
        CRASH[row] = f"{type(e).__name__}: {e}"
        Mb = {}
    noroot = bool(Mb.get("_noroot", False))
    for name in claims.metrics:
        if claims.metrics[name].get("structural") or name not in Mb:
            continue
        x_ = Mb[name]
        if isinstance(x_, (float, np.floating)) and not np.isfinite(x_) and not noroot:
            continue                  # only finite values, except a shown non-existence (rule 11)
        BREAK.append((row, name, claims.breaks(row, name, x_)))

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
_bad = [r_ for r_ in by_row if r_.startswith("control") and any(by_row[r_])]
assert not _bad, f"a control row failed a claim: {_bad}"
print(f"{'injected defect':<60} {'claims failed':>13}")
for r_, cs in by_row.items():
    print(f"{r_[:60]:<60} {sum(cs):13d}")
for r_, e in CRASH.items():
    print(f"crash: {r_}: {e}")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught
               and not claims.metrics[k_].get("structural"))
_nstruct = sum(1 for k_ in claims.metrics if claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows recorded, {len(CRASH)} crashed; {len(_caught)} of "
      f"{len(claims.metrics)} claims are failed by at least one row, {_nstruct} are "
      f"structural; open: {', '.join(_open) or 'none'}")

# %% [markdown]
# ## What pymrm adds
#
# Not the model: the correlations, the gas side and Eq. 27 are closed forms, and the
# membrane balance is the paper's. pymrm contributes the membrane solve and the checks. The
# conservative finite-volume balance (`construct_grad`, `construct_div`, the face
# $\lambda$ from `interp_cntr_to_stagg`, `NumJac((n, 1), axes_diagonals=[0])`,
# `pymrm.newton`) carries the closing flux as a face quantity, read with
# `compute_boundary_values`, and holds one flux on every face (V3). The unprinted
# $\rho_{dry}/M_m$ becomes an explicit unknown with the algebraic row $\alpha$ - 0.4 = 0 in
# one bordered Newton system, cross-checked by `pymrm.checks.find_roots` over the whole
# physical range; the same scan shows that the literal Eq. 24 has no root.
# `pymrm.checks.observed_orders` gives the orders and the extrapolated values that are
# compared with the paper. The comparison with the second operating case (R8) uses the paper's
# own numbers.

# %% [markdown]
# ## Reuse
#
# - `model.Membrane(n, lam2, lam3, J, T, t, C)` solves the membrane water balance for interface
#   water contents above 4; `solve(u)` takes $c_f$ in mmol/cm³, and `solve_alpha(alpha)` fixes the
#   net flux instead, after which the property `c_f` holds $\rho_{dry}/M_m$ in mol/cm³. The net
#   flux must lie on the side of the anode drag $5\lambda_2/22$ that a positive constant can reach:
#   below it for $\lambda_2 < \lambda_3$, above it for $\lambda_2 > \lambda_3$. Outside this range
#   `solve_alpha` raises an error.
# - To couple it to the gas channels, make $\lambda_2$ and $\lambda_3$ functions of $\alpha$ with
#   Eqs. 8 and 7 and solve for $\alpha$, as `low_current` in this notebook does. That function searches
#   $\alpha$ from 3 to 6, for the low-current case of Fig. 6. For another condition set
#   `C["J_low"]` and `C["T_satA_fig6"]` to its current density and anode humidifier temperature, give
#   `nu_max` as $\nu_H$ at 2 A/cm², and choose your own interval and a fine scan (`n_scan=24`), because trial values that bring $\lambda_2$ to 4 or below
#   are skipped. For the anode integrate Eq. 11:
#   $x_{w2} = (x_{w1} - \frac{\alpha}{1+\alpha}) \exp[(1+\alpha) RTIt_A/(P_AD_{wH})] + \frac{\alpha}{1+\alpha}$.
#   Eq. 14 is printed without the factor $1+\alpha$ in the exponent that this integral has. Eq. 10 gives $P D$ in atm cm²/s, so use
#   $R$ = 82.06 atm cm³/(mol K) there. Derive the cathode rows from Eq. 9. Both electrodes need a
#   porosity of your own. As printed, the nitrogen term of
#   Eq. 12 lacks a factor 0.5 and the last term of Eq. 13 has $D_{ON}$ where Eq. 9 gives $D_{wO}$. With
#   both repaired the three gradients of the cathode gas sum to zero; as printed they do not.
#   The printed signs of Eqs. 12 and 13 hold from interface 3 to 4; from 4 to 3 they reverse. Do not
#   test these rows on Table I: its $x_{w2}$, $x_{O3}$ and $x_{w3}$ do not follow from them.
# - Below $\lambda$ = 4 Eq. 22 does not hold, and `solve` and `solve_alpha` raise a `ValueError` when an
#   interface value or the profile falls to 4 or below. Fig. 3 draws $D_\lambda$ at 30 °C down to
#   $\lambda$ = 2. To go lower, give your own function, `model.d_lambda = my_d`, called as
#   `my_d(lam, T, C, arrh)` and returning cm²/s, and set `C["eq22_lambda_min"]` to its lower limit.
# - Another membrane: replace `d_lambda` in this way, and `sigma` and `ndrag` likewise (the dictionary
#   `C` holds every printed constant). `Membrane` does not use the isotherm: compute `lam2` and `lam3`
#   with your own, and for `low_current` assign the name in this notebook, `lam_iso = my_iso`.
# - Read Eqs. 23 and 24 with the drag counted once, and state $\rho_{dry}/M_m$ and the
#   thickness convention: they move $R_{mem}$ by more than the printed precision.
# - Related pages: `J3.4` (Doyle-Fuller-Newman), `J3.5` (single particle models), `J3.7`
#   (Bernardi-Verbrugge), `B1.1` (diffusion with a nonlinear reaction in a catalyst pellet).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

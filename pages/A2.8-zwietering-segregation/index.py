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
# title: "Zwietering's micromixing bounds: what a residence-time distribution cannot tell you"
# description: "For a power-law rate of order other than one Zwietering gives two limits on the conversion for a given RTD, complete segregation and maximum mixedness. For second order and two equal tanks the gap is at most 5.4 points of conversion, near kc0*tau = 10; the ratio of the exit concentrations keeps growing, to 2.1 at kc0*tau = 50."
# categories: [sec:A, struct:S1, struct:S3, struct:S5, tier:T0, data:tier6, phase:liquid]
# date: 2026-08-05
# ---
#
# # Zwietering's micromixing bounds: what a residence-time distribution cannot tell you
#
# **Catalog ID:** `A2.8` · **Structures:** `S1` (batch element), `S3` (1-D steady
# BVP), `S5` (convection-dominated, TVD) · **Tier:** T0
#
# **A residence-time distribution (RTD) does not fix the conversion of a reaction
# that is not first order. For a power-law rate Zwietering gives two limits for one
# RTD: mixing as late as possible (complete segregation) and mixing as early as
# possible (maximum mixedness). For a second-order reaction with the RTD of two equal
# stirred tanks the gap between them is largest, 5.4 points of conversion, near
# $kc_0\tau = 10$ (rate constant times feed concentration times mean residence time).
# At $kc_0\tau = 50$ it is only 4.0 points, but the unconverted fraction differs by a
# factor 2.1. For a rate law whose curvature changes sign, such as one with strong
# inhibition by the reactant, the two need not be bounds: in one computed case two
# well-mixed tanks with the same RTD convert more than both.**
#
# Four gallery pages treat axial dispersion, one way to describe the spread in residence times.
# [`A2.1`](../A2.1-danckwerts-boundary-conditions/) asks what boundary conditions
# the axial-dispersion model needs, [`A2.3`](../A2.3-taylor-aris-dispersion/)
# derives a dispersion coefficient from first principles,
# [`A2.5`](../A2.5-edwards-richardson-dispersion/) measures one and
# [`A2.6`](../A2.6-gunn-dispersion-correlations/) correlates it. None of them
# asks how the fluid is mixed on the molecular scale.
#
# This page is about what you still do not know once you have the RTD. Zwietering's
# answer is a **pair of bounds**: for a given RTD and a power-law rate of order other
# than one, he states that the exit concentration lies between the completely
# segregated value and the maximum-mixedness value. This page uses the pair as bounds only for a rate whose
# curvature $R''(c)$ keeps one sign over the concentrations that occur; that is a
# condition of use, not a theorem of the paper, and validation section 7 shows a rate
# that violates it and a reactor outside the pair. The useful question is then
# **how far apart the bounds are**, because that gap is the part of a reactor's
# performance that an RTD measurement cannot reach.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.3.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "A2.8-zwietering-segregation"  # equals the page directory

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
import time
from fractions import Fraction

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from scipy.integrate import quad, solve_ivp
from scipy.optimize import minimize_scalar
from scipy.special import exp1, expi
from pymrm import NewtonBreakdown, vanleer
from gallery_utils import load_data, load_meta, cite_data, Claims
from model import (E_rtd, W_rtd, batch, rate_states, gamma_seg, gamma_real_seg, gamma_real_mixed,  # this page's model.py
                   gamma_far, MaxMixedness, gamma_mm, mm_ode, var_alpha, J_real_mixed,
                   J_real_seg, J_mm, var_within_mm)

plt.rcParams.update({"figure.dpi": 110, "font.size": 9.5})
claims = Claims(PAGE.split("-")[0])

# %% [markdown]
# ## Background
#
# Danckwerts pointed out in 1953 (the paper behind
# [`A2.1`](../A2.1-danckwerts-boundary-conditions/)) that for a reaction of order
# other than one the RTD is not enough. In *The effect of incomplete mixing on
# homogeneous reactions* (Amsterdam 1957, Zwietering's reference 1, cited here from
# Zwietering) he defined the *degree of segregation* $J$ and compared two limiting
# cases of a stirred tank with the **same** RTD: they convert differently, because
# the RTD says when molecules leave but not who they were mixed with on the way.
# For a first-order reaction that does not matter: the rate is linear, so the
# average of the rate is the rate of the average. For any other order it matters a
# great deal.
#
# Zwietering's contribution is to close the problem. Danckwerts had one extreme:
# **complete segregation**, in which a fluid element entering the vessel keeps its
# identity until the exit, so the reactor is a batch reactor whose contents are
# mixed only in the outlet pipe. That is mixing *as late as possible*. Zwietering
# constructs the opposite extreme, mixing *as early as possible* compatible with
# the same RTD, and calls it **maximum mixedness**. He proves that this state has
# the smallest $J$ (his Appendix II), and states without proof that the two states
# limit the conversion for an order above or below one. For a power-law rate, every
# reactor with that RTD is taken to lie between them. For a rate whose curvature
# changes sign, such as $kc/(1 + Ac)^2$, it need not.
#
# The two constructions are the same pipe run in opposite directions
# (his Figs. 2 and 3):
#
# - **Complete segregation**: a plug-flow tube with many *side exits*, tapped so
#   that the total residence-time distribution is the given $f(t)$. Nothing mixes
#   inside; all the mixing happens at the collecting header.
# - **Maximum mixedness**: the same tube with the flow reversed, so the side taps
#   become *side entrances*. Fresh feed is injected all along the tube, and every
#   molecule is mixed on arrival with all the molecules that will leave at the same
#   instant. Zwietering's own phrase: the second system "is simply constructed by
#   reversal of the flow".
#
# The natural coordinate for the second reactor is not the age of the fluid but its
# **life expectation** $\lambda$, the time still to be spent in the vessel. It runs
# from $\infty$ at the entrance to $0$ at the exit, so the governing equation is
# integrated *backwards*. That is the numerically interesting part of this page.

# %% [markdown]
# ## The published model
#
# Write $F(t)$ for the residence-time distribution function, $f(t) = dF/dt$ for its
# frequency function, $\tau = V/Q$ for the mean residence time, and
# $w(t) = 1 - F(t)$ for the fraction of the feed still inside. Zwietering's eq. (8)
# gives the internal age frequency function $\phi(\alpha) = w(\alpha)/\tau$, and his
# eq. (12) the life-expectation frequency function $\psi(\lambda) = w(\lambda)/\tau$:
# **the same function**, which is the formal statement that the two reactors are
# one reactor read in two directions.
#
# **Complete segregation.** Each element is a batch reactor. For $r = R(c)$ the
# element leaving at time $t$ carries $c(t)$ from $dc/d\theta = -R(c)$, and the exit
# is the flow-weighted mixture (his eq. 37)
#
# $$ c_e = \int_0^\infty f(t)\, c(t)\, dt .$$
#
# For $R = kc^2$ the element solution is his eq. (36), $c(t) = c_0/(1 + Kt/\tau)$
# with $K = kc_0\tau$ (his eq. 35).
#
# **Maximum mixedness.** A balance on the slice between $\lambda$ and
# $\lambda + \Delta\lambda$ of the reversed tube gives his **eq. (31)**
#
# $$ \frac{dc}{d\lambda} \;=\; R(c) \;+\; \frac{f(\lambda)}{1 - F(\lambda)}\,(c - c_0), $$
#
# with $c_e = c(0)$. It has two terms: the reaction, and the dilution by the fresh
# feed that enters through the side tubes. $f/(1-F)$ is the relative growth of the
# flow along the tube, per unit of $\lambda$, that this feed causes. Nothing leaves
# through the side tubes. The boundary condition at $\lambda \to \infty$ is $dc/d\lambda = 0$, which
# turns the differential equation into an algebraic one there: since
# $f/(1-F) \to n/\tau$ for $n$ equal tanks in series,
#
# $$ K\gamma_\infty^{\,p} + n\,(\gamma_\infty - 1) = 0, \qquad \gamma = c/c_0 .$$
#
# Zwietering prints exactly this for two tanks ("$0 = K\gamma_\infty^2 + 2(\gamma_\infty - 1)$").
#
# **The conservative form is the one to discretise.** It is Zwietering's own balance
# over a slice (his p. 9), from which he derives eq. (31): the flow in, the flow out,
# the side feed and the reaction. Multiplying eq. (31) through by $w$ gives it back,
#
# $$ \frac{d}{d\lambda}\big[\,w(\lambda)\, c\,\big] \;=\; R(c)\,w(\lambda) \;-\; f(\lambda)\,c_0 ,$$
#
# which is a plug-flow reactor with a **varying volumetric flow** $Qw(\lambda)$ and a
# distributed side feed. In dimensionless form, with $x = \lambda/\tau$ and
# $\gamma = c/c_0$,
#
# $$ \operatorname{div}\big(v\,\gamma\big) \;=\; E(x) \;-\; K\,w(x)\,\gamma^{\,p},
# \qquad v = -\,w(x), $$
#
# where $E(x) = \tau f(\tau x)$. The negative velocity is the physics: the flow runs
# toward **decreasing** $x$, entering where the life expectancy is large and leaving
# at $x = 0$. Discretising the divergence of the flux rather than $v\,d\gamma/dx$
# matters here for the same reason it mattered on
# [`F2.3`](../F2.3-slurry-bubble-column-ft/): the "velocity" $w$ falls from 1 to 0
# across the domain, and writing the convection non-conservatively loses that.
#
# **The two RTDs Zwietering works out.** His eqs. (32) and (33),
#
# $$ f_1(t) = \frac{4t}{\tau^2}e^{-2t/\tau}, \qquad
#    f_2(t) = \frac{27}{2}\frac{t^2}{\tau^3}e^{-3t/\tau}, $$
#
# are two and three equal well-mixed vessels in series. He evaluates **four**
# states of mixing for each: complete segregation, $n$ real vessels each internally
# segregated (mixing at every junction), $n$ real vessels each ideally mixed, and
# maximum mixedness. The middle two are genuine intermediate reactors, and they are
# what make the bounds testable rather than decorative.

# %% [markdown]
# ## Parameters and assumptions
#
# There is **one** parameter, $K = kc_0\tau$, and it is dimensionless. Nothing on
# this page is fitted; there is no constant to adjust and no property to look up.
# That fixes what the comparison against Zwietering's tables is: every printed value
# is a **held-out test** of a zero-parameter prediction, not a calibration.
#
# Assumptions, all Zwietering's:
#
# - Steady flow and constant density, so $\tau = V/Q$ (his eq. 7).
# - The RTD is known exactly. Here it is the Erlang distribution of $n$ equal
#   stirred tanks, which is analytic, so no measurement error enters.
# - Isothermal, single reactant, rate a function of $c$ alone (his eq. 29).
# - The reaction order is $p = 2$ throughout the tables; the page also sweeps
#   $p$ to locate where the bounds close.
#
# **Numerical parameters.** The maximum-mixedness domain is truncated at
# $x = \lambda/\tau = X$ and the far-field root is imposed there; the grid is
# graded as $x = X t^2$ so that cells pack toward the exit at $x = 0$, where the
# solution turns fastest. Both $X$ and the cell count are refined below, and so is
# the tolerance of the independent solver.

# %%
XDOM = 6.0      # truncated life-expectation domain, in units of tau
NCELL = 800     # cells, graded as x = XDOM t^2
NEWTON_TOL = 1e-11   # absolute Newton step tolerance on gamma = c/c0, of order one
REF_TOL = dict(rtol=1e-13, atol=1e-15)   # DOP853 reference tolerances
print(f"production: X = {XDOM:g}, {NCELL} cells graded as x = X t^2, "
      f"Newton step tolerance {NEWTON_TOL:g}; reference DOP853 rtol {REF_TOL['rtol']:g}")

# %% [markdown]
# ## The data
#
# There is **no experimental measurement anywhere in this paper.** It is a theory
# paper: the three figures are schematics of pipe-and-tank arrangements with no data
# on them, and nothing is digitised here. The data are Zwietering's own tabulated
# numbers, read off 300 dpi page renders, and the page is **tier 6** by necessity.
#
# Two files:
#
# - `zwietering-1959-conversions.csv`: the printed values of $c_e/c_0$ in
#   Tables 1 and 2 (every mixing state, value of $K$ and RTD, less the dashes
#   where Zwietering did not integrate eq. 31).
# - `zwietering-1959-segregation-degree.csv`: the values of the degree of
#   segregation $J$ in the same tables' last column.
#
# The cell below counts them.
#
# **Resolution and the trap in this scan.** `pdfimages -list` reports CCITT-G4
# bilevel images at 300 x 300 ppi native, so 300 dpi is the render resolution and
# 600 dpi would be interpolation. The text layer is worse than useless: Acrobat 3.0
# Capture reads the Greek $\tau$ as the **digit 7** throughout, so eq. (II, 12)'s
# $\xi(\lambda) = \tau$ comes back as "4th) = 7". Every equation and every number
# here was read from an image, and each numeric cell was cropped and re-read at 2x,
# with the four-decimal $J$ column re-read at 4x, because the 1959 typesetting sets
# decimals as a raised mid dot and 3 and 8 are the confusable pair in this face.
#
# **No other page's dataset is loaded.** `A2.1` publishes no CSV at all
# (`datasets: []` in its `meta.yaml`); `A2.3`, `A2.5` and `A2.6` publish dispersion
# data that this page never uses, because the RTDs here are analytic Erlang
# distributions rather than measured ones. Nothing in this page's numbers therefore
# needs reconciling against a row in a sibling page's file. `A2.4` (tanks in series)
# publishes no dataset this page could consume and loads none of this page's. The
# one finding from a sibling page that does bear on this one is `A2.6`'s: a quantity
# read at the last **cell centre** instead of at the outlet **face** was low while
# looking perfectly converged. That trap is live here too and is measured below.
#
# **And one thing about the tables themselves is wrong.** It is established from
# Zwietering's own printed closed forms, in the first result cell.

# %%
conv = load_data("zwietering-1959-conversions.csv", page=PAGE)
Jdat = load_data("zwietering-1959-segregation-degree.csv", page=PAGE)
meta = load_meta("zwietering-1959-conversions.csv", page=PAGE)
KS = sorted(conv["K"].unique())
ROWS = ["complete_segregation", "real_segregated", "real_ideally_mixed",
        "maximum_mixedness"]
N_CONV, N_J = len(conv), len(Jdat)
MM_KS = sorted(conv[conv.mixing_state == "maximum_mixedness"]["K"].unique())
DASH_KS = [K for K in KS if K not in MM_KS]


def printed(table, row, data=None):
    """Zwietering's printed c_e/c0 for one table and mixing state, as {K: value}."""
    d = conv if data is None else data
    d = d[(d.table == table) & (d.mixing_state == row)]
    return dict(zip(d.K, d.ce_over_c0))


print(f"{N_CONV} printed conversions over K = {', '.join(f'{k:g}' for k in KS)}; "
      f"{N_J} printed degrees of segregation")
print(f"maximum mixedness printed only for K = {', '.join(f'{k:g}' for k in MM_KS)}; "
      f"dashes at K = {', '.join(f'{k:g}' for k in DASH_KS)} in both tables")
print(cite_data(meta))

# %% [markdown]
# ## PyMRM implementation
#
# Three of the four mixing states need no PDE at all and are written out in closed
# form or as a one-dimensional quadrature in `model.py` (`gamma_seg`,
# `gamma_real_seg`, `gamma_real_mixed`). Only maximum mixedness needs a solver.
#
# The RTD is the Erlang distribution of $n$ equal tanks. It is evaluated through
# `scipy.special.gammaincc` rather than by summing $\sum (nx)^j/j!$, because that
# sum overflows by $n \approx 170$ and the plug-flow limit below goes to
# $n = 300$.
#
# `MaxMixedness` is Zwietering's Fig. 3 written as a pymrm convection-reaction
# problem, one field on the grid, shape `(n_cells, 1)`. Everything constant is
# assembled once in its constructor: the first-order upwind operator
# (`construct_convflux_upwind`), the divergence (`construct_div`, `nu = 0`,
# Cartesian) and a `ConvFluxTVD` object for the van Leer face fluxes.
#
# - **The face velocity is $v = -w(x)$**, not a constant. It is negative because the
#   flow runs from large life expectancy to the exit, and it *decays to zero* at
#   large $x$ because almost nothing is still in the vessel that far from leaving.
# - **Boundary conditions, outward normal.** At $x = X$ the flow enters with the
#   far-field root, $\gamma = \gamma_\infty$ (`{"a": 0, "b": 1, "d": gamma_inf}`).
#   At the exit $x = 0$ the flow leaves; a pure convection outflow takes no
#   condition, and `{"a": 1, "b": 0, "d": 0}` only tells the operators to
#   extrapolate the face value from the cells.
# - **Newton with the exact Jacobian.** The residual is
#   $\operatorname{div}(\text{flux}) - S$ with the limited flux and its Jacobian
#   from `ConvFluxTVD`, and the source derivative $-pKw|\gamma|^{p-1}$ written out
#   as a diagonal (`construct_coefficient_matrix`). Nothing is differenced, and the
#   solve is `newton(..., damping="monotone", stagnation=True)`, which raises when it
#   does not succeed.
# - **The exit value is read on the face $x = 0$** with `compute_boundary_values`,
#   not at the first cell centre. On a uniform grid the difference is first order in
#   $h$, measured on a grid ladder in validation section 6.
#
# The cell solves one case by Newton and by van Leer deferred correction (the
# limiter correction lagged, one Newton solve of the upwind equations per sweep),
# the second route `MaxMixedness.solve_deferred` provides.

# %%
_t = time.perf_counter()
m10 = MaxMixedness(10, 2, X=XDOM, n_cells=NCELL).solve(tol=NEWTON_TOL)
t_newton = time.perf_counter() - _t
_t = time.perf_counter()
d10 = MaxMixedness(10, 2, X=XDOM, n_cells=NCELL).solve_deferred()
t_deferred = time.perf_counter() - _t
_ref10 = mm_ode(10, 2, X=XDOM, **REF_TOL)
T_ODE = {}
for _rt in (1e-12, 1e-6):
    _t = time.perf_counter()
    _v = mm_ode(10, 2, X=XDOM, rtol=_rt, atol=_rt * 1e-2)
    T_ODE[_rt] = (time.perf_counter() - _t, abs(_v - _ref10))
print(f"first cell {m10.x_f[1]:.2e} wide, last {np.diff(m10.x_f)[-1]:.3f}")
print(f"K = 10, n = 2: gamma_inf = {m10.g_inf:.8f}, gamma(0) = {m10.exit_value():.9f}")
print(f"Newton against deferred correction (here {m10.nit} iterations, {t_newton:.3f} s; "
      f"{d10.nit} sweeps, {t_deferred:.3f} s; largest cell gap {np.max(np.abs(m10.g - d10.g)):.1e})")
print(f"Newton, {NCELL} cells (here {t_newton:.3f} s, error {abs(m10.exit_value() - _ref10):.1e} "
      f"against the reference)")
for _rt, (_dt, _e) in T_ODE.items():
    print(f"gridless DOP853 at rtol {_rt:g} (here {_dt:.3f} s, error {_e:.1e})")

# %% [markdown]
# ## Results
#
# ### First, the tables are not what their captions say
#
# Before any comparison can be scored, one thing has to be settled. Zwietering's
# Table 1 is captioned *two* well-mixed vessels in series and Table 2 *three*. The
# conversion bodies are the other way round, and this is established **from his own
# printed closed forms**, with no model of ours entering:
#
# - **Eq. (42)**, $c_e/c_0 = \left[-1 + \sqrt{-1 + 2\sqrt{1+2K}}\right]/K$, is derived
#   three inches above the tables from eq. (41), whose $2/\tau$ makes it
#   unambiguously the **two**-vessel ideally-mixed chain.
# - **Eq. (38)** is derived by substituting eq. (32), the **two**-vessel frequency
#   function, into the segregation average.
# - **Eqs. (39) and (40)** are the **two**-vessel segregated chain, with $2/K$ in the
#   exponential integral.
#
# All three are arithmetic on printed formulae. The next cell evaluates them and
# asks which table's row they land on.

# %%
# Zwietering's own printed closed forms, all for TWO vessels
def eq38(K):  return 2 / K + (4 / K ** 2) * np.exp(2 / K) * expi(-2 / K)
def eq42(K):  return (-1 + np.sqrt(-1 + 2 * np.sqrt(1 + 2 * K))) / K
def eq3940(K):
    c1 = -np.exp(2 / K) / (K / 2) * expi(-2 / K)
    a = 2 / (K * c1)
    return c1 * (-a * np.exp(a) * expi(-a))


CLOSED = {"complete_segregation": ("eq. (38)", eq38),
          "real_segregated":      ("eq. (39)+(40)", eq3940),
          "real_ideally_mixed":   ("eq. (42)", eq42)}


def closed_dev(row, table):
    """Largest |closed form - printed| over one table's row."""
    fn = CLOSED[row][1]
    return max(abs(fn(K) - v) for K, v in printed(table, row).items())


CLOSED_DEV = {(row, t): closed_dev(row, t) for row in CLOSED for t in (1, 2)}
print(f"{'printed formula (2 vessels)':<28} {'row':<22} {'vs Table 1':>10} {'vs Table 2':>10}  lands on")
for row, (name, _) in CLOSED.items():
    d1, d2 = CLOSED_DEV[(row, 1)], CLOSED_DEV[(row, 2)]
    print(f"{name:<28} {row:<22} {d1:10.4f} {d2:10.4f}  Table {1 if d1 < d2 else 2}")
# how decisively each lands: log of the ratio of the two deviations
LAND_LOG = [np.log(CLOSED_DEV[(r, 1)] / CLOSED_DEV[(r, 2)]) for r in CLOSED]
display(Markdown(
    f"All three two-vessel closed forms land on **Table 2**, which is captioned "
    f"three vessels. Eq. (42) reproduces Table 2's ideally-mixed row to "
    f"**{CLOSED_DEV[('real_ideally_mixed', 2)]:.4f}** and Table 1's only to "
    f"{CLOSED_DEV[('real_ideally_mixed', 1)]:.4f}; eq. (38) gives "
    f"{CLOSED_DEV[('complete_segregation', 2)]:.4f} against "
    f"{CLOSED_DEV[('complete_segregation', 1)]:.4f}; eqs. (39)+(40) give "
    f"{CLOSED_DEV[('real_segregated', 2)]:.4f} against "
    f"{CLOSED_DEV[('real_segregated', 1)]:.4f}. The reading is therefore that **the "
    f"conversion bodies of the two tables are interchanged with respect to their "
    f"captions**. Everything below scores against the interchanged assignment and "
    f"reports the caption assignment beside it."))

BODY_N = {1: 3, 2: 2}      # the RTD the conversion body actually belongs to
CAP_N = {1: 2, 2: 3}       # what the caption says

# %% [markdown]
# The third piece of evidence needs no formula at all. Three tanks are a
# *narrower* residence-time distribution than two, and for a second-order reaction
# a narrower distribution converts more, so the smaller $c_e/c_0$ belongs to the
# three-tank table. The cell below compares the two tables cell by cell.
#
# The fourth is that the $J$ column does **not** move with the body: Table 1's $J$
# values are the two-vessel ones and Table 2's the three-vessel ones, matching their
# captions (validation section 4). That is why the finding is stated as *the
# conversion bodies are interchanged* rather than *the two tables are swapped*:
# swapping two whole tables is not an observable event, but a table whose numeric
# body disagrees with both its own caption and its own last column is.
#
# A fifth pins caption and $J$ column together from the paper's own prose. Journal
# page 12 says: *"The results … are given in Table 1 … The value $J = 0{\cdot}0275$
# is the minimum value for this residence time distribution"*, said of the
# **two-vessel** frequency function, and the two-vessel maximum-mixedness value has
# the closed form $(2e\,E_1(1)-1)/7$, evaluated in validation section 4. So the
# caption and the $J$ column belong together, and only the conversion bodies can be
# the interchanged part.

# %%
def ordering(t_small, t_large):
    """Printed (Table t_large - Table t_small) for every K and state both tables print."""
    out = []
    for row in ROWS:
        a, b = printed(t_small, row), printed(t_large, row)
        out += [b[K] - a[K] for K in a if K in b]
    return np.array(out)


ORDER_GAPS = ordering(1, 2)
print(f"Table 1 below Table 2 in {int((ORDER_GAPS > 0).sum())} of {ORDER_GAPS.size} "
      f"paired cells; smallest gap {ORDER_GAPS.min():.3f}")

# %% [markdown]
# ### All printed conversions, both readings

# %%
MM = {(n, K): MaxMixedness(K, n, X=XDOM, n_cells=NCELL).solve(tol=NEWTON_TOL)
      for n in (2, 3) for K in KS}
MODEL = {"complete_segregation": gamma_seg,
         "real_segregated":      gamma_real_seg,
         "real_ideally_mixed":   gamma_real_mixed,
         "maximum_mixedness":    lambda K, n: MM[(n, K)].exit_value()}


def score(assign, mm=None):
    """Deviations from the printed values with the tables assigned to RTDs by ``assign``.

    ``mm`` replaces the maximum-mixedness exit values {(n, K): value}.
    """
    devs, per_row, cells, model_vals = [], {}, [], []
    for t in (1, 2):
        n = assign[t]
        for row in ROWS:
            d = []
            for K, val in printed(t, row).items():
                mv = (mm[(n, K)] if (mm is not None and row == "maximum_mixedness")
                      else MODEL[row](K, n))
                d.append(abs(mv - val))
                cells.append((t, n, row, K))
                model_vals.append((mv, val))
            per_row[(t, row)] = max(d)
            devs += d
    return np.array(devs), per_row, cells, model_vals


def summary(assign, mm=None):
    """Every number the tables section reports, for one assignment."""
    dev, per, cells, mv = score(assign, mm)
    out_cells = [c for c, d in zip(cells, dev) if d > 0.001]
    t_mm2 = [t for t in (1, 2) if assign[t] == 2][0]
    t_mm3 = [t for t in (1, 2) if assign[t] == 3][0]
    bias = {}
    for n, t in ((2, t_mm2), (3, t_mm3)):
        b = [(val - m) / m for (m, val), c in zip(mv, cells)
             if c[0] == t and c[2] == "maximum_mixedness"]
        bias[n] = np.array(b)
    # three-decimal rounding: the model value's distance to the nearest
    # rounding boundary decides whether the count is robust
    rounds = [round(m, 3) == round(v, 3) for m, v in mv]
    rmargin = min(abs(m * 1000 - np.floor(m * 1000) - 0.5) / 1000 for m, _ in mv)
    # algebraic cells (not maximum mixedness) outside half a printed unit
    alg_dev = np.array([d for c, d in zip(cells, dev) if c[2] != "maximum_mixedness"])
    return {"dev": dev, "per": per, "max": float(dev.max()),
            "rms": float(np.sqrt(np.mean(dev ** 2))),
            "alg": max(per[(t, r)] for t in (1, 2) for r in ROWS[:3]),
            "mmrow": max(per[(t, "maximum_mixedness")] for t in (1, 2)),
            "outside_only_mm2": bool(out_cells) and all(
                c[1] == 2 and c[2] == "maximum_mixedness" for c in out_cells),
            "n_outside": len(out_cells), "bias": bias,
            "rounds": int(sum(rounds)), "round_margin": float(rmargin),
            "alg_dev": alg_dev, "alg_half": int((alg_dev > 5e-4).sum())}


FIX, CAP = summary(BODY_N), summary(CAP_N)
print(f"{'reading':<34} {'N':>3} {'max |dev|':>10} {'rms |dev|':>10} {'within 0.001':>13}")
for name, s in (("conversion bodies interchanged", FIX), ("as captioned", CAP)):
    print(f"{name:<34} {s['dev'].size:>3} {s['max']:10.4f} {s['rms']:10.5f} "
          f"{int((s['dev'] <= 0.001).sum()):>13}")
print()
print(f"{'table':>5} {'caption':>8} {'row':<22} {'interchanged':>13} {'as captioned':>13}")
for t in (1, 2):
    for r in ROWS:
        print(f"{t:>5} {CAP_N[t]:>3} tanks {r:<22} {FIX['per'][(t, r)]:13.4f} {CAP['per'][(t, r)]:13.4f}")

display(Markdown(
    f"Under the interchanged reading the worst of the {FIX['dev'].size} is "
    f"**{FIX['max']:.4f}** and {int((FIX['dev'] <= 0.001).sum())} of {FIX['dev'].size} land "
    f"inside 0.001. Under the caption reading the worst is {CAP['max']:.4f} and "
    f"{int((CAP['dev'] <= 0.001).sum())} of {CAP['dev'].size} land inside 0.001: the two "
    f"readings differ by a factor of {CAP['max'] / FIX['max']:.1f} in the worst cell and "
    f"{CAP['rms'] / FIX['rms']:.0f} in rms.\n\n"
    f"The residual structure is informative. The three rows that are algebra (the "
    f"two closed-form chains and the segregation quadrature) agree to "
    f"**{FIX['alg']:.4f}**, inside one unit in his last printed decimal (0.001), though "
    f"not all inside his rounding: {FIX['alg_half']} of their {FIX['alg_dev'].size} cells "
    f"miss by more than half a unit. The "
    f"maximum-mixedness row, the only one he had to integrate step by step, is the "
    f"outlier at {FIX['mmrow']:.4f}, and all of that sits in the two-tank case: his "
    f"three-tank maximum-mixedness values agree to "
    f"{FIX['per'][(1, 'maximum_mixedness')]:.4f}, which is rounding, while his two-tank "
    f"ones are off by up to {FIX['per'][(2, 'maximum_mixedness')]:.4f}. "
    + ("Every cell outside 0.001 is in that two-tank row. " if FIX["outside_only_mm2"]
       else "Not every cell outside 0.001 is in that row. ")
    + f"The two-tank deviations are "
    f"{'all positive' if (FIX['bias'][2] > 0).all() else 'mixed in sign'} and "
    f"average **{FIX['bias'][2].mean() * 100:+.2f} %** against "
    f"{FIX['bias'][3].mean() * 100:+.3f} % for the three-tank row: a systematic positive "
    f"bias, whose cause the paper does not show, and "
    f"the only row in either table outside one unit of his last decimal. "
    f"Taken cell by cell, **{FIX['rounds']} of the {FIX['dev'].size}** round at three "
    f"decimals to exactly the digits he printed; no computed value lies closer than "
    f"{FIX['round_margin']:.1e} to a rounding boundary, so the count does not depend "
    f"on the grid error of the maximum-mixedness solve."))

# %% [markdown]
# ### The bracket
#
# The two bounds and the two intermediate reactors, against $K = kc_0\tau$. The
# shaded band is the region in which Zwietering states the conversion must lie (he
# proves that $J$ is smallest at maximum mixedness, not that the conversion is
# bounded); the markers are his printed numbers under the interchanged reading;
# the dotted lines are the two ideal reactors, which are *not* bounds on this
# problem: they belong to different RTDs entirely. The maximum-mixedness curve here
# is the gridless DOP853 route; the printed cases use the pymrm solve.

# %%
Kgrid = np.logspace(np.log10(0.3), np.log10(300), 26)
fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
for ax, n in zip(axes, (2, 3)):
    lo = np.array([gamma_seg(K, n) for K in Kgrid])
    hi = np.array([mm_ode(K, n, X=XDOM) for K in Kgrid])
    ax.fill_between(Kgrid, lo, hi, color="tab:blue", alpha=0.18,
                    label="between the bounds")
    ax.plot(Kgrid, lo, color="tab:blue", lw=2.0, label="complete segregation")
    ax.plot(Kgrid, hi, color="tab:red", lw=2.0, label="maximum mixedness")
    ax.plot(Kgrid, [gamma_real_seg(K, n) for K in Kgrid], color="tab:green", lw=1.3,
            ls="--", label=f"{n} real segregated vessels")
    ax.plot(Kgrid, [gamma_real_mixed(K, n) for K in Kgrid], color="tab:purple", lw=1.3,
            ls="-.", label=f"{n} real ideally mixed vessels")
    ax.plot(Kgrid, 1 / (1 + Kgrid), color="k", lw=1.0, ls=":",
            label="plug flow (a different RTD)")
    ax.plot(Kgrid, (-1 + np.sqrt(1 + 4 * Kgrid)) / (2 * Kgrid), color="grey",
            lw=1.0, ls=":", label="one stirred tank (a different RTD)")
    t = 1 if BODY_N[1] == n else 2
    for row, mk in zip(ROWS, ("o", "s", "^", "D")):
        p = printed(t, row)
        ax.plot(list(p.keys()), list(p.values()), mk, ms=4.5, mfc="none",
                color="k", lw=0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$K = k c_0 \tau$ (-)"); ax.set_ylabel(r"$c_e/c_0$ (-)")
    ax.set_title(f"{n} equal tanks in series  (printed in Zwietering's Table {t})",
                 fontsize=9.5)
    ax.grid(alpha=0.25, which="both")
axes[0].legend(fontsize=7.2, loc="lower left")
fig.suptitle("Zwietering's bounds. Open markers are the printed values; "
             "the band is what the RTD cannot resolve.", fontsize=10)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## Validation
#
# The paper contains no measurement, so every check below is either against a
# printed number, against an analytical limit, or against a second computation.
#
# ### 1. Two routes to the maximum-mixedness value
#
# The break table further down tests *sensitivity*: whether the answer moves when
# something is broken. It cannot test *correctness*: a defect present in both the
# model and its own perturbation is invisible to it. What can is a second
# computation by another method.
#
# `MaxMixedness` discretises the **conservative** form on a graded finite-volume
# grid with van Leer face fluxes and solves the whole profile at once by Newton.
# `mm_ode` integrates the **non-conservative** form (eq. 31 as Zwietering writes
# it) as an initial-value problem with an adaptive explicit Runge-Kutta method
# (Dormand-Prince 8(5,3)), forming no grid and no flux. The equation is contracting
# in the backward direction, so it is not stiff there and an explicit method is
# legitimate. They share the two RTD functions and the far-field root, and nothing
# else. The deferred-correction route solves the same discrete equations as the
# Newton route by another iteration; its agreement says only that both iterations
# reach the same discrete solution.

# %%
REF = {(n, K): mm_ode(K, n, X=XDOM, **REF_TOL) for n in (2, 3) for K in KS}
DEF_GAP = {}
print(f"{'n':>2} {'K':>4} {'pymrm (finite volume)':>22} {'DOP853 (IVP)':>14} {'difference':>11}")
for n in (2, 3):
    for K in KS:
        a, b = MM[(n, K)].exit_value(), REF[(n, K)]
        DEF_GAP[(n, K)] = float(np.max(np.abs(
            MaxMixedness(K, n, X=XDOM, n_cells=NCELL).solve_deferred().g - MM[(n, K)].g)))
        print(f"{n:>2} {K:>4g} {a:22.9f} {b:14.9f} {a - b:+11.2e}")
TWO_ROUTES = max(abs(MM[c].exit_value() - REF[c]) for c in MM)
DEF_GAP_MAX = max(DEF_GAP.values())
BALANCE = max(abs(MM[c].balance_gap()) for c in MM)


def fv_richardson(K, n, cells=(1600, 3200), order=2.0):
    """Richardson limit of the face exit value from two grids, cells doubling."""
    a, b = (gamma_mm(K, n, X=XDOM, n_cells=c, tol=NEWTON_TOL) for c in cells)
    return b + (b - a) / (2 ** order - 1)


RICH = {(K, n): fv_richardson(K, n) for K, n in ((10, 2), (30, 3))}
RICH_GAP = max(abs(RICH[(K, n)] - REF[(n, K)]) for K, n in RICH)
display(Markdown(
    f"Worst disagreement over the {len(MM)} cases: **{TWO_ROUTES:.1e}**, the "
    f"discretisation error of the {NCELL}-cell grid and not a modelling difference: it "
    f"falls at second order under refinement (section 2), and the Richardson limit of "
    f"the 1600- and 3200-cell solves lies within 1e-8 of the reference (here "
    f"{RICH_GAP:.1e}). The worst disagreement is "
    f"{TWO_ROUTES / FIX['mmrow'] * 100:.2f} % of the deviation being measured against "
    f"Zwietering's own maximum-mixedness numbers, so the comparison is limited by "
    f"his arithmetic and not by ours.\n\n"
    f"The deferred-correction route lands on the Newton solution to below 1e-11 in "
    f"every cell of every case (here {DEF_GAP_MAX:.1e}), and the discrete balance, "
    f"outflow at the exit face minus inflow at $x = X$ minus the integrated source, "
    f"closes to below 1e-12 (here {BALANCE:.1e})."))

# %% [markdown]
# ### 2. Both refinement axes, not one
#
# The maximum-mixedness problem has **two** discretisation knobs, and refining only
# one measures the wrong thing, the failure recorded on `H1.9` and `J3.1`, where in
# both cases the unmeasured axis carried the larger error. Here they are the cell
# count $h$ and the domain truncation $X$ at which the far-field root is imposed.
# The independent solver adds a third, its tolerance. The full grid ladder is
# printed: every rung, both cases, signed errors.

# %%
LADDER = (100, 200, 400, 800, 1600, 3200)
CASES = ((10, 2), (30, 3))


def grid_ladder(K, n, limiter=vanleer, ref=None):
    """Signed error of the face exit value on each rung of LADDER."""
    r = REF[(n, K)] if ref is None else ref
    return np.array([gamma_mm(K, n, X=XDOM, n_cells=c, limiter=limiter, tol=NEWTON_TOL) - r
                     for c in LADDER])


def orders(err):
    return np.log2(np.abs(err[:-1] / err[1:]))


GRID = {(K, n, lim): grid_ladder(K, n, limiter=None if lim == "upwind" else vanleer)
        for K, n in CASES for lim in ("van Leer", "upwind")}
print("signed error of gamma(0) against DOP853, and observed order per doubling")
for (K, n, lim), e in GRID.items():
    print(f"K = {K:>2}, n = {n}, {lim:<8}: " + "  ".join(f"{x:+.2e}" for x in e))
    print(f"{'':>24}orders " + "  ".join(f"{o:.3f}" for o in orders(e)))
I400, I800 = LADDER.index(400), LADDER.index(800)
ORD_VL = min(orders(GRID[(K, n, "van Leer")])[I400] for K, n in CASES)
ORD_UW = min(orders(GRID[(K, n, "upwind")])[I400] for K, n in CASES)
ORD_VL_ALL = np.concatenate([orders(GRID[(K, n, "van Leer")])[1:] for K, n in CASES])
SAME_SIGN = all(np.all(np.sign(e) == np.sign(e[0])) for e in GRID.values())

# --- axis 2: domain truncation, on the gridless route --------------------------
K0, N0 = 10, 2
REF_LONG = mm_ode(K0, N0, X=20.0, **REF_TOL)
Xs = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, XDOM])


def truncation(p=2.0):
    ref = mm_ode(K0, N0, X=20.0, p=p, **REF_TOL)
    return np.array([abs(mm_ode(K0, N0, X=X, p=p, **REF_TOL) - ref) for X in Xs])


def decay_rate(tr):
    sel = tr > 1e-13
    return float(-np.polyfit(Xs[sel], np.log(tr[sel]), 1)[0])


TRUNC = truncation()
TRUNC_RATE = decay_rate(TRUNC)
TRUNC_AT_PROD = float(TRUNC[-1])
for X, e in zip(Xs, TRUNC):
    print(f"X = {X:3.1f}: |error| in gamma(0) " + (f"{e:.2e}" if e > 1e-13 else f"(here {e:.1e})"))


def truncation_all(X):
    """Largest |gamma(0; X) - gamma(0; X = 20)| over the printed cases."""
    return max(abs(mm_ode(K, n, X=X, **REF_TOL) - mm_ode(K, n, X=20.0, **REF_TOL))
               for n in (2, 3) for K in KS)


TRUNC_ALL_X4, TRUNC_ALL_PROD = truncation_all(4.0), truncation_all(XDOM)
print(f"worst over the {len(MM)} printed cases: X = 4: {TRUNC_ALL_X4:.1e}; "
      f"X = {XDOM:g}: (here {TRUNC_ALL_PROD:.1e})")

# The decay is predicted, not only fitted. A perturbation imposed at X is damped on
# the way to the exit by exp(-int_0^X mu dx) with mu = d(rhs)/d(gamma) = 2 K gamma
# + E/w, and the far-field error being corrected itself falls like 1/X, because E/w
# approaches its limit n algebraically (E/w = 4x/(1+2x) = 2 - 1/x + ... for two
# tanks). So error(X1)/error(X2) ~ (X2/X1) * exp(int_{X1}^{X2} mu dx).
mu = 2 * K0 * m10.g.ravel() + E_rtd(m10.x_c, N0) / W_rtd(m10.x_c, N0)


def truncation_model(far_field_factor=True):
    rows = []
    for a, b in zip(Xs[1:5], Xs[2:6]):
        s = (m10.x_c >= a) & (m10.x_c <= b)
        damp = np.exp(np.trapezoid(mu[s], m10.x_c[s]))
        obs = TRUNC[list(Xs).index(a)] / TRUNC[list(Xs).index(b)]
        pred = damp * (b / a if far_field_factor else 1.0)
        rows.append((a, b, obs, damp, pred, obs / pred))
    return rows


TMODEL = truncation_model()
TRUNC_MODEL_MAX = max(abs(r[-1] - 1) for r in TMODEL)
print(f"{'X window':<12} {'observed':>9} {'exp(int mu)':>12} {'predicted':>10} {'obs/pred':>9}")
for a, b, obs, damp, pred, r in TMODEL:
    print(f"{a:.1f} -> {b:.1f}   {obs:9.2f} {damp:12.2f} {pred:10.2f} {r:9.3f}")

# --- axis 3: tolerance of the independent solver --------------------------------
REF_TOL_ERR = abs(mm_ode(K0, N0, X=XDOM, rtol=1e-12, atol=1e-14) - REF[(N0, K0)])
GRID_GUARD = min(abs(GRID[(K, n, "van Leer")][I800]) for K, n in CASES) / max(REF_TOL_ERR, 1e-300)
display(Markdown(
    f"**Grid.** With van Leer the error falls at observed order "
    f"{ORD_VL:.2f} from 400 to 800 cells (the smaller of the two cases) and the "
    f"successive orders from 200 cells up lie between {ORD_VL_ALL.min():.2f} and "
    f"{ORD_VL_ALL.max():.2f}; bare upwind gives {ORD_UW:.2f}. "
    + ("Every rung has the same sign, so the ladder is monotone and the 800-cell "
       "error is an error, not a spread. " if SAME_SIGN else
       "The rungs change sign, so the ladder is not monotone. ")
    + f"The 800-cell error is at least {GRID_GUARD:.1e} times the reference's own "
    f"tolerance error, so the orders are not fitted to noise.\n\n"
    f"**Truncation.** The error decays at **{TRUNC_RATE:.2f} per unit** of $X$ "
    f"(fitted where it is above 1e-13) at $K = 10$, two tanks, and reaches the floor set by "
    f"the DOP853 tolerance by $X = 4$ there. Slower cases decay more slowly: over all "
    f"the printed cases the difference is still {TRUNC_ALL_X4:.1e} at $X = 4$ (the "
    f"smallest $K$, two tanks), and at the production $X = {XDOM:g}$ it is below 1e-13 "
    f"in every case (here {TRUNC_ALL_PROD:.1e}), the tolerance floor. The decay is also "
    f"*predicted*: a perturbation imposed at $X$ is damped by "
    f"$\\exp(-\\int_0^X \\mu\\,dx)$ with $\\mu = 2K\\gamma + E/w$, and the far-field "
    f"error itself falls like $1/X$ because $E/w$ approaches $n$ algebraically. "
    f"Observed over predicted lands within **{TRUNC_MODEL_MAX * 100:.0f} %** across the "
    f"{len(TMODEL)} windows.\n\n"
    f"**Tolerance.** The reference at rtol 1e-13 and at 1e-12 agree to below 1e-12 "
    f"(here {REF_TOL_ERR:.1e}), so it is an exact reference at this resolution."))

# %% [markdown]
# ### 3. The analytical limits, each of which can fail
#
# The limits, in decreasing order of how much they test.
#
# **(a) The exponential RTD.** For a single stirred tank ($n = 1$) Zwietering's
# eq. (II, 12) states $\xi(\lambda) = \tau$: the function is constant, so the
# maximum-mixedness solution must be constant and equal to the ordinary stirred-tank
# root. This is a *degenerate* case: the solution is flat over the whole domain,
# and getting the coefficient $E/w$ wrong by any factor breaks it.
#
# **(b) First order.** Zwietering's section 9b: for $R = kc$ every state of mixing
# gives the same answer, $\int f(t)e^{-kt}dt$, which for $n$ tanks is
# $(1 + K/n)^{-n}$. The segregation quadrature and the backward ODE integration are
# different code paths that share only the RTD functions, so the anchor is the
# exact closed-form value, not the independence of the two routes.
#
# **(c) Plug flow.** As $n \to \infty$ the RTD narrows to a delta function, which
# leaves no freedom for a degree of segregation at all; Zwietering's own footnote:
# "the plug flow reactor is at the same time completely segregated and in the state
# of maximum mixedness". The bracket must close onto $1/(1+K)$.
#
# **(d) Reaction order.** The bracket must *reverse* through order one, maximum
# mixedness giving the least conversion above it and the most below it (his section
# 1, "the minimum conversion for a reaction of an order higher than one and equally
# the maximum conversion for an order of reaction smaller than one").

# %%
def lim_cstr(ratio_factor=1.0):
    """Largest |max mixedness, n = 1 - stirred-tank root| over K = 1 to 100."""
    rows = []
    for K in (1, 5, 20, 100):
        rr = None if ratio_factor == 1.0 else (lambda x, f=ratio_factor: f * 1.0)
        mmv, root = mm_ode(K, 1, X=25.0, ratio=rr), gamma_far(K, 1)
        rows.append((K, mmv, root, abs(mmv - root)))
    return rows


LIM_A = lim_cstr()
LIM_CSTR = max(r[-1] for r in LIM_A)
for K, mmv, root, d in LIM_A:
    print(f"n = 1, K = {K:>3}: max mixedness {mmv:.12f}, stirred-tank root {root:.12f}, "
          f"|difference| (here {d:.1e})")


def lim_first_order(ratio=None):
    """First order: (width of the bracket, largest distance to (1 + K/n)^-n)."""
    w, e = [], []
    for n in (2, 3):
        rr = None if ratio is None else ratio(n)
        for K in (5, 30):
            exact = (1 + K / n) ** (-n)
            s, mmv = gamma_seg(K, n, p=1.0), mm_ode(K, n, X=25.0, p=1.0, ratio=rr)
            w.append(abs(mmv - s)); e += [abs(s - exact), abs(mmv - exact)]
    return max(w), max(e)


FIRST_ORDER_WIDTH, FIRST_ORDER_VS_EXACT = lim_first_order()
print(f"first order, n = 2 and 3, K = 5 and 30: bracket width (here {FIRST_ORDER_WIDTH:.1e}), "
      f"distance to (1+K/n)^-n (here {FIRST_ORDER_VS_EXACT:.1e})")


def lim_plug(n_seg=None, X_mm=None, K=30.0):
    rows = []
    for n in (2, 3, 5, 10, 30, 100, 300):
        s = gamma_seg(K, n if n_seg is None else n_seg)
        mmv = mm_ode(K, n, X=max(3.0, 30.0 / n) if X_mm is None else X_mm)
        rows.append((n, s, mmv, (mmv - s) / s, s - 1 / (1 + K)))
    return rows


LIM_C = lim_plug()
PFR_WIDTH_300, PFR_GAP_300 = LIM_C[-1][3], LIM_C[-1][4]
print(f"{'tanks':>6} {'segregation':>12} {'max mixedness':>14} {'rel. width':>11} {'seg - plug':>11}")
for n, s, mmv, w, g in LIM_C:
    print(f"{n:>6} {s:12.6f} {mmv:14.6f} {w:11.4f} {g:11.2e}")


def order_sweep(ps, p_mm=None):
    """(p, segregation, max mixedness) at K = 10, n = 2."""
    return [(p, gamma_seg(10, 2, p=p), mm_ode(10, 2, X=XDOM, p=p if p_mm is None else p_mm))
            for p in ps]


LIM_D = order_sweep((0.5, 0.7, 0.9, 1.0, 1.1, 1.5, 2.0, 3.0))
for p, s, mmv in LIM_D:
    who = ("neither, to round-off" if abs(mmv - s) < 1e-12
           else "maximum mixedness" if mmv < s else "segregation")
    gap = f"(here {mmv - s:+.1e})" if abs(mmv - s) < 1e-12 else f"{mmv - s:+.3e}"
    mms = f"(here {mmv:+.1e})" if abs(mmv) < 1e-10 else f"{mmv:.7f}"
    print(f"p = {p:.1f}: segregation {s:.7f}, max mixedness {mms}, mm - seg {gap}; "
          f"converts more: {who}")
_d = {p: (s, mmv) for p, s, mmv in LIM_D}
ORDER_MARGIN_ABOVE = _d[1.1][1] - _d[1.1][0]
ORDER_MARGIN_BELOW = _d[0.9][1] - _d[0.9][0]
P05_MM, P05_SEG, P07_MM = abs(_d[0.5][1]), _d[0.5][0], _d[0.7][1]

display(Markdown(
    f"**(a)** The exponential-RTD collapse holds to below 1e-12 over two decades of "
    f"$K$ (here {LIM_CSTR:.1e}).\n\n"
    f"**(b)** For a first-order reaction the two bounds coincide to below 1e-12 and both "
    f"sit on $(1+K/n)^{{-n}}$ to below 1e-12 (here {FIRST_ORDER_WIDTH:.1e} and "
    f"{FIRST_ORDER_VS_EXACT:.1e}); the break table shows what corrupting $E/w$ does "
    f"to it.\n\n"
    f"**(c)** The bracket closes onto plug flow: at 300 tanks its relative width is "
    f"**{PFR_WIDTH_300 * 100:.1f} %**, down from {LIM_C[0][3] * 100:.0f} % at two, and the "
    f"segregated value sits {PFR_GAP_300:.1e} above $1/(1+K)$.\n\n"
    f"**(d)** The bracket reverses through order one: at $p = 1.1$ maximum mixedness "
    f"lies {ORDER_MARGIN_ABOVE:+.1e} above segregation and at $p = 0.9$ it lies "
    f"{ORDER_MARGIN_BELOW:+.1e} below it, so which bound is the upper one is decided by "
    f"the order and not by the code. At $p = 0.5$ and $K = 10$ maximum mixedness "
    f"brings the exit concentration to zero, to below 1e-10 (here {P05_MM:.0e}), while "
    f"complete segregation leaves {P05_SEG:.4f} of the feed concentration; at $p = 0.7$ "
    f"maximum mixedness leaves {P07_MM:.4f}."))

# %% [markdown]
# ### 4. The degree of segregation, a quantity the reactor solve never touches
#
# $J = \operatorname{var}\alpha_P/\operatorname{var}\alpha$ depends on the RTD and the
# state of mixing alone; no reaction enters it. Reproducing the printed values
# therefore exercises the age and life-expectation machinery of sections 3 to 7,
# which the conversion columns do not.
#
# Several of them have exact closed forms. For $n$ equal tanks, the mean age in
# tank $i$ is $i\tau/n$, so $n$ ideally mixed vessels give
# $\operatorname{var}\alpha_P = \tau^2(n^2-1)/12n^2$ and, against
# $\operatorname{var}\alpha = \tau^2(n+1)(n+5)/12n^2$ from his eq. (11),
#
# $$ J_{\text{ideally mixed}} = \frac{n-1}{n+5} . $$
#
# For $n$ internally segregated vessels a "point" carries a common sojourn in its
# current tank but ages accumulated independently over the $i-1$ earlier ones, so
# the variance *within* a point is $\tau^2(n-1)/2n^2$ and
# $J = 1 - 6(n-1)/\big((n+1)(n+5)\big)$. The maximum-mixedness entries are
# quadratures of his eq. (28), and Appendix I's identity, var alpha = var between +
# var within, checks those quadratures against a third one, of the ages within a
# point.

# %%
def J_table(assign, abar_n=None):
    """Computed against printed J, the tables assigned to RTDs by ``assign``."""
    rows = []
    for t in (1, 2):
        n = assign[t]
        ab = None if abar_n is None else (abar_n + 1) / (2 * abar_n)
        got = {"complete_segregation": 1.0, "real_segregated": J_real_seg(n),
               "real_ideally_mixed": J_real_mixed(n),
               "maximum_mixedness": J_mm(n, abar=ab)}
        for r in ROWS:
            p = float(Jdat[(Jdat.table == t) & (Jdat.mixing_state == r)]["J"].iloc[0])
            rows.append({"table": t, "n": n, "row": r, "computed": got[r], "printed": p})
    df = pd.DataFrame(rows)
    df["deviation"] = df["computed"] - df["printed"]
    return df


def J_metrics(df):
    odd = (df.table == 2) & (df.row == "maximum_mixedness")
    mm3 = float(df[odd]["computed"].iloc[0])
    return (float(df["deviation"].abs().max()), float(df[~odd]["deviation"].abs().max()),
            mm3, abs(mm3 / float(df[odd]["printed"].iloc[0]) - 1))


JTAB = J_table(CAP_N)                 # the J column DOES follow the caption
J_MAX, J_MAX_EX, J_MM3, J_MM3_REL = J_metrics(JTAB)
J_MM3_P = float(JTAB[(JTAB.table == 2) & (JTAB.row == "maximum_mixedness")]["printed"].iloc[0])
print(JTAB.to_string(index=False, formatters={"computed": "{:.6f}".format,
                                               "printed": "{:.4f}".format,
                                               "deviation": "{:+.5f}".format}))
RATIONAL = [(Fraction(n - 1, n + 5), "real_ideally_mixed", n) for n in (2, 3)] + \
           [(Fraction((n + 1) * (n + 5) - 6 * (n - 1), (n + 1) * (n + 5)), "real_segregated", n)
            for n in (2, 3)]
J_P = {(r, CAP_N[t]): float(Jdat[(Jdat.table == t) & (Jdat.mixing_state == r)]["J"].iloc[0])
       for t in (1, 2) for r in ROWS}
# the two-tank maximum-mixedness J in closed form, (2e E1(1) - 1)/7, beside
# the quadrature and the printed value (journal page 12 quotes the same 0.0275)
J2_CLOSED = (2 * np.e * exp1(1.0) - 1) / 7
J2_QUAD = float(JTAB[(JTAB.table == 1) & (JTAB.row == "maximum_mixedness")]["computed"].iloc[0])
J2_CLOSED_GAP = abs(J2_QUAD - J2_CLOSED)
print(f"two tanks, maximum mixedness: (2e E1(1) - 1)/7 = {J2_CLOSED:.6f}, quadrature of "
      f"eq. (28) {J2_QUAD:.6f}, printed {J_P[('maximum_mixedness', 2)]:.4f}")

VAR_RESID = max(abs(J_mm(n) * var_alpha(n) + var_within_mm(n) - var_alpha(n)) for n in (2, 3))
J_TOL = 1e-4               # reproduced: within one unit of the printed fourth decimal
J_REPRO = int((JTAB["deviation"].abs() < J_TOL).sum())
display(Markdown(
    f"{J_REPRO} of the {len(JTAB)} reproduce to within {J_TOL:g}: worst "
    f"**{J_MAX_EX:.1e}** among them. Two of these, complete segregation in each table, "
    f"are $J = 1$ by definition, and {len(RATIONAL)} are exact rationals: "
    + ", ".join(f"{fr.numerator}/{fr.denominator} lands on the printed {J_P[(r, n)]:.4f}"
                for fr, r, n in RATIONAL)
    + ". Each lands on the table whose **caption** matches, which is what makes the "
    f"interchange of the conversion bodies an interchange rather than a relabelling. "
    f"The two-tank maximum-mixedness quadrature equals its closed form "
    f"$(2e\\,E_1(1)-1)/7 = {J2_CLOSED:.6f}$ to below 1e-8 (here {J2_CLOSED_GAP:.0e}), and "
    f"that is the {J_P[('maximum_mixedness', 2)]:.4f} journal page 12 calls the "
    f"minimum for the two-vessel distribution.\n\n"
    f"The remaining one does not. The three-tank maximum-mixedness entry computes to "
    f"**{J_MM3:.6f}** against the printed **{J_MM3_P:.4f}**, a {J_MM3_REL * 100:.1f} % "
    f"discrepancy. We cannot explain it and do not repair it; it is reported as an "
    f"unresolved deviation. The quadrature itself is checked twice: its two-tank "
    f"companion meets the closed form above, and Zwietering's Appendix I identity, var "
    f"alpha = var between + var within, closes to below 1e-12 (here {VAR_RESID:.1e}) for "
    f"both RTDs. The identity has only partial power: the two sides share alpha_P, so "
    f"it tests that the age quadratures are consistent with each other and with the "
    f"RTD, not the shape of alpha_P. The break table shows a within-point age "
    f"distribution inconsistent with the RTD breaking it."))

# %% [markdown]
# ### 5. Where the bounds bind, and how tight they are
#
# Two questions decide what the bounds are worth for the second-order rate: how wide is the bracket, in points of
# conversion and as a ratio of the exit concentrations, and where do two ordinary
# reactors lie in it? The second is answerable because Zwietering supplies two *intermediate*
# reactors with exactly the same RTD, so their position inside the bracket can be
# measured rather than assumed. Define the micromixing position
#
# $$ \mu \;=\; \frac{c_e - c_e^{\text{seg}}}{c_e^{\text{mm}} - c_e^{\text{seg}}}
# \;\in\; [0,1] . $$
#
# The maximum-mixedness values are the pymrm solves of the printed cases.

# %%
def binding(mm=None):
    """The bracket over the printed cases; ``mm`` replaces {(n, K): max mixedness}."""
    rows = []
    for n in (2, 3):
        for K in KS:
            s = gamma_seg(K, n)
            hi = MM[(n, K)].exit_value() if mm is None else mm[(n, K)]
            rs, rm = gamma_real_seg(K, n), gamma_real_mixed(K, n)
            rows.append({"n": n, "K": K, "segregation": s, "max mixedness": hi,
                         "relative width": (hi - s) / s, "ratio hi/lo": hi / s,
                         "conversion gap (points)": 100 * (hi - s),
                         "mu (real segregated)": (rs - s) / (hi - s),
                         "mu (real ideally mixed)": (rm - s) / (hi - s)})
    b = pd.DataFrame(rows)
    mus = np.concatenate([b["mu (real segregated)"].values, b["mu (real ideally mixed)"].values])
    return b, {"ratio": float(b["ratio hi/lo"].max()),
               "width": float(b["relative width"].max()),
               "width_K30_n2": float(b[(b.n == 2) & (b.K == 30)]["relative width"].iloc[0]),
               "gap_K50_n2": float(b[(b.n == 2) & (b.K == 50)]["conversion gap (points)"].iloc[0]),
               "margin": float(min(mus.min(), 1 - mus.max())),
               "mu_min": float(mus.min()), "mu_max": float(mus.max()),
               "mu_span": float(mus.max() - mus.min())}


BIND, BK = binding()
print(BIND.to_string(index=False, formatters={
    "K": "{:g}".format, "segregation": "{:.5f}".format, "max mixedness": "{:.5f}".format,
    "relative width": "{:.3f}".format, "ratio hi/lo": "{:.2f}".format,
    "conversion gap (points)": "{:.2f}".format,
    "mu (real segregated)": "{:.3f}".format, "mu (real ideally mixed)": "{:.3f}".format}))


def conversion_gap(K, n):
    """Conversion under complete segregation minus maximum mixedness, in points."""
    return 100 * (mm_ode(K, n, X=max(3.0, 30.0 / n)) - gamma_seg(K, n))


def gap_peak(n, K_range=(1.0, 100.0)):
    """(K, gap in points) where the conversion gap of ``n`` tanks is largest."""
    lo, hi = np.log(K_range)
    scan = np.linspace(lo, hi, 13)
    i = int(np.argmax([conversion_gap(np.exp(u), n) for u in scan]))
    if i in (0, len(scan) - 1):
        raise RuntimeError("the largest gap lies on the end of the range")
    o = minimize_scalar(lambda u: -conversion_gap(np.exp(u), n), method="bounded",
                        bounds=(scan[i - 1], scan[i + 1]), options=dict(xatol=1e-6))
    if not o.success:
        raise RuntimeError(o.message)
    return float(np.exp(o.x)), float(-o.fun)


GAP_PEAK_K, GAP_PEAK = gap_peak(2)
print(f"two tanks: the largest conversion gap is {GAP_PEAK:.2f} points, at K = {GAP_PEAK_K:.2f}; "
      f"at K = 50 it is {BK['gap_K50_n2']:.2f} points")

fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9))
ax = axes[0]
Kw = np.logspace(np.log10(0.3), np.log10(300), 16)
for n, c in ((2, "tab:blue"), (3, "tab:red"), (5, "tab:green"), (10, "tab:purple")):
    gap = np.array([conversion_gap(K, n) for K in Kw])
    w = gap / 100 / np.array([gamma_seg(K, n) for K in Kw])
    ax.plot(Kw, w, color=c, lw=1.8, label=f"n = {n} tanks")
    axes[1].plot(Kw, gap, color=c, lw=1.8, label=f"n = {n} tanks")
ax.set_xscale("log"); ax.set_xlabel(r"$K = k c_0 \tau$ (-)")
ax.set_ylabel("bracket width / segregated value (-)")
ax.set_title("Relative to the unconverted fraction,\nthe bracket keeps widening", fontsize=9.5)
ax.grid(alpha=0.25); ax.legend(fontsize=8)

ax = axes[1]
ax.set_xscale("log"); ax.set_xlabel(r"$K = k c_0 \tau$ (-)")
ax.set_ylabel("gap in conversion (points)")
ax.set_title("In conversion it passes a maximum", fontsize=9.5)
ax.grid(alpha=0.25); ax.legend(fontsize=8)

ax = axes[2]
ps = np.array([0.6, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.3, 1.6, 2.0, 2.5, 3.0])
for n, c in ((2, "tab:blue"), (3, "tab:red")):
    d = [mm_ode(10, n, X=XDOM, p=pp) - gamma_seg(10, n, p=pp) for pp in ps]
    ax.plot(ps, d, "o-", color=c, ms=3.5, lw=1.6, label=f"n = {n} tanks")
ax.axhline(0.0, color="k", lw=0.8); ax.axvline(1.0, color="k", lw=0.8, ls=":")
ax.set_xlabel("reaction order p (-)"); ax.set_ylabel(r"$c_e^{\rm mm} - c_e^{\rm seg}$ (-)")
ax.set_title("Power-law rates: it vanishes\nonly at order one (K = 10)", fontsize=9.5)
ax.grid(alpha=0.25); ax.legend(fontsize=8)
fig.tight_layout(); plt.show()

_w50 = BIND[(BIND.n == 2) & (BIND.K == 50)].iloc[0]
display(Markdown(
    f"**In the unconverted fraction the bracket widens as the reaction gets faster; in "
    f"conversion it does not.** The largest ratio of exit concentrations of the "
    f"printed cases is that of the two-tank RTD at $K = 50$, where the "
    f"maximum-mixedness exit concentration is **{BK['ratio']:.2f} times** the "
    f"segregated one, a relative bracket of {BK['width'] * 100:.0f} %. At $K = 30$ "
    f"with two tanks it is {BK['width_K30_n2'] * 100:.0f} %. In conversion the two-tank "
    f"gap is largest at $K = {GAP_PEAK_K:.1f}$, **{GAP_PEAK:.1f} points**, and at "
    f"$K = 50$ it is {BK['gap_K50_n2']:.1f} points: at $K = 50$ one RTD allows "
    f"{100 * (1 - _w50['segregation']):.1f} % conversion (complete segregation) and "
    f"{100 * (1 - _w50['max mixedness']):.1f} % (maximum mixedness).\n\n"
    f"**Two ordinary reactors lie well inside the band; whether a real vessel "
    f"with one of these two RTDs can reach either edge is not tested.** Zwietering's two intermediate "
    f"states run from mu = {BK['mu_min']:.2f} to mu = {BK['mu_max']:.2f} across the "
    f"cases, spanning {BK['mu_span'] * 100:.0f} % of the band, and the closest either "
    f"comes to a bound is **{BK['margin']:.2f}** of the bracket width. That is the number that makes the "
    f"bracketing check able to fail: if the maximum-mixedness solve were wrong by "
    f"more than {BK['margin'] * 100:.0f} % of the bracket in the wrong direction, an "
    f"intermediate reactor would fall outside it."))

# %% [markdown]
# ### 6. Two traps, measured
#
# **The exit read at the first cell centre** (`A2.6`'s trap), against the face read
# the page uses, on a uniform grid and on the graded production grid, both at
# $K = 10$, two tanks. And **the far-field boundary value**: replacing the root of
# $K\gamma^p + n(\gamma - 1) = 0$ by $\gamma = 1$ at $x = X$, at the production
# domain length and at a short one. Both are differences between two pymrm solves
# on the same grid, so the grid error cancels from them.

# %%
UNI = MaxMixedness(K0, N0, X=XDOM, n_cells=NCELL, grade=1.0).solve(tol=NEWTON_TOL)
CELL_SHIFT_UNI = UNI.exit_cell() - UNI.exit_value()
CELL_SHIFT_GRADED = m10.exit_cell() - m10.exit_value()
print(f"uniform {NCELL} cells: face {UNI.exit_value():.9f}, first cell {UNI.exit_cell():.9f}, "
      f"face error {UNI.exit_value() - REF[(N0, K0)]:+.2e}")
print(f"graded  {NCELL} cells: face {m10.exit_value():.9f}, first cell {m10.exit_cell():.9f}, "
      f"face error {m10.exit_value() - REF[(N0, K0)]:+.2e}")
EXIT_LADDER = (200, 400, 800, 1600, 3200)


def exit_reads(grade=1.0, limiter=vanleer):
    """(cell minus face, face error) on EXIT_LADDER at K = 10, two tanks."""
    out = []
    for c in EXIT_LADDER:
        m = MaxMixedness(K0, N0, X=XDOM, n_cells=c, grade=grade,
                         limiter=limiter).solve(tol=NEWTON_TOL)
        out.append((m.exit_cell() - m.exit_value(), m.exit_value() - REF[(N0, K0)]))
    return np.array(out)


EXIT_UNI = exit_reads()
for c, (sh, fe) in zip(EXIT_LADDER, EXIT_UNI):
    print(f"uniform {c:>4} cells: first cell minus face {sh:+.3e}, face error {fe:+.3e}")
SHIFT_ORD = orders(EXIT_UNI[:, 0])
FACE_ORD = orders(EXIT_UNI[:, 1])
print("orders, cell minus face: " + "  ".join(f"{o:.3f}" for o in SHIFT_ORD))
print("orders, face error:      " + "  ".join(f"{o:.3f}" for o in FACE_ORD))


def farfield_shift(X):
    """gamma(0) with the far-field value 1 minus gamma(0) with the root, same grid."""
    one = gamma_mm(K0, N0, X=X, n_cells=NCELL, far_field="one", tol=NEWTON_TOL)
    return one - gamma_mm(K0, N0, X=X, n_cells=NCELL, tol=NEWTON_TOL)


FAR_X6, FAR_X05 = farfield_shift(XDOM), farfield_shift(0.5)
display(Markdown(
    f"**The cell-centre read.** On a uniform {NCELL}-cell grid, reading the exit at the "
    f"first cell centre instead of the face moves it by {CELL_SHIFT_UNI:+.1e}, "
    f"{abs(CELL_SHIFT_UNI / (UNI.exit_value() - REF[(N0, K0)])):.0f} times that grid's own "
    f"face error. On the uniform ladder the shift falls at observed order "
    f"{SHIFT_ORD.min():.2f} to {SHIFT_ORD.max():.2f} and the face error at "
    f"{FACE_ORD.min():.2f} to {FACE_ORD.max():.2f}: the cell read converges, but at first "
    f"order, so a refinement study of it looks clean while carrying the larger error. "
    f"On the graded grid the first cell is {m10.x_f[1]:.1e} wide and the same "
    f"read moves the exit by {CELL_SHIFT_GRADED:+.1e}, below the grid error. The page "
    f"reads the face anyway, and the discrete balance of validation section 1 closes "
    f"only with the face value.\n\n"
    f"**The far-field value.** At $X = {XDOM:g}$ the defect moves the answer by below "
    f"1e-12 (here {FAR_X6:+.0e}): nothing at all. The backward integration is "
    f"strongly contracting, so by $x = {XDOM:g}$ every trace of the starting value is "
    f"gone. This is Zwietering's own remark ('the solution is very nearly independent "
    f"of the starting point') turned into a measurement, and it means **no check on "
    f"this page has any power over the far-field condition** at the production domain "
    f"length. Shorten the domain to $X = 0.5$ and the same defect moves the answer by "
    f"{FAR_X05:.1e}, which is what shows the insensitivity is a property of the domain "
    f"length and not of the check."))

# %% [markdown]
# ### 7. A rate for which the two states are not bounds
#
# The two states are used as bounds on this page for a rate whose curvature $R''(c)$
# keeps one sign over the concentrations that occur, as every power law does. A
# reactant that inhibits its own conversion gives a rate that does not:
#
# $$ \frac{\tau R}{c_0} \;=\; \frac{K\gamma}{(1 + A\gamma)^2}, \qquad
#    R'' = 0 \;\text{ at }\; \gamma = 2/A . $$
#
# For $A \le 2$ the curvature is negative for every $\gamma < 1$; for a larger $A$ it
# changes sign inside the range. The cell computes the two states and two real ideally
# mixed tanks, all with the two-tank RTD, by integration without a grid
# (`rate_states` in `model.py`, which raises when a balance has more than one steady
# state). The same function with the second-order rate is compared with the routes used
# above.

# %%
K_INH, A_INH = 30.0, 7.5


def inhibited(A, K=K_INH, n=2):
    """Conversions (%) with R = K g/(1 + A g)^2, and the distance outside the pair."""
    x_seg, x_mm, x_tanks = (100 * (1 - g) for g in
                            rate_states(lambda g: K * g / (1 + A * g) ** 2, n))
    outside = max(x_tanks - max(x_seg, x_mm), min(x_seg, x_mm) - x_tanks)
    return {"seg": x_seg, "mm": x_mm, "tanks": x_tanks, "outside": outside}


def rate_states_gap(K=K0):
    """Largest distance of rate_states with R = K g^2 to the second-order routes at K0."""
    return float(np.max(np.abs(np.array(rate_states(lambda g: K * g * g, N0))
                               - [gamma_seg(K0, N0), REF[(N0, K0)], gamma_real_mixed(K0, N0)])))


INH, INH_MILD = inhibited(A_INH), inhibited(2.0)
RATE_GAP = rate_states_gap()
print(f"{'conversion (%), K = 30, two-tank RTD':<38} {'segregation':>12} {'max mixedness':>14} "
      f"{'two mixed tanks':>16} {'outside the pair':>17}")
for _a, _r in ((A_INH, INH), (2.0, INH_MILD)):
    print(f"{f'A = {_a:g}, curvature changes at {2 / _a:.3f}':<38} {_r['seg']:12.2f} "
          f"{_r['mm']:14.2f} {_r['tanks']:16.2f} {_r['outside']:+17.2f}")
print(f"rate_states with the second-order rate against sections 1 to 5: below 1e-8 "
      f"(here {RATE_GAP:.1e})")
display(Markdown(
    f"With $A = {A_INH:g}$ and $K = {K_INH:g}$ complete segregation converts "
    f"{INH['seg']:.1f} % and maximum mixedness {INH['mm']:.1f} %, while two real ideally "
    f"mixed tanks with the same RTD convert **{INH['tanks']:.1f} %**, "
    f"{INH['outside']:.1f} points outside the pair. The rate has a maximum at "
    f"$\\gamma = 1/A = {1 / A_INH:.2f}$, and its curvature changes sign at "
    f"$\\gamma = {2 / A_INH:.2f}$. With $A = 2$, where the curvature keeps one sign, "
    f"the same tanks lie {-INH_MILD['outside']:.2f} points inside the pair. One "
    f"counterexample shows that the condition cannot be dropped; it does not prove that "
    f"the pair bounds every reactor when the condition holds. The distance depends on "
    f"$K$: with $A = {A_INH:g}$ the same tanks lie {inhibited(A_INH, K=20.0)['outside']:.1f} points "
    f"outside the pair at $K = 20$ and {-inhibited(A_INH, K=40.0)['outside']:.1f} points inside at $K = 40$."))

# %% [markdown]
# ### 8. Another residence-time distribution
#
# `MaxMixedness` takes another RTD through `w`, the fraction still inside, and `g_in`,
# the value at the end of the domain. Two shapes test what the tanks do not: an RTD
# with a **jump** (laminar flow in a tube without diffusion, $w = 1$ up to
# $x = 1/2$ and $w = 1/4x^2$ after it) and an RTD that **ends** (a triangle from
# $x = 0$ to $2$), as a tracer record does. The reference is the backward integration
# of eq. (31) from the same inflow value.

# %%
def w_laminar(x):
    return 0.25 / np.maximum(x, 0.5) ** 2


def E_laminar(x):
    return np.where(np.asarray(x) > 0.5, 0.5 / np.maximum(x, 0.5) ** 3, 0.0)


def w_triangle(x):
    return np.where(np.asarray(x) < 1, 1 - np.asarray(x) ** 2 / 2,
                    0.5 * np.clip(2 - np.asarray(x), 0, None) ** 2)


X_LAM, K_LAM = 20.0, 1.0
G_LAM = gamma_far(K_LAM, 2 / X_LAM)      # K g^2 + (E/w)(g - 1) = 0 with E/w = 2/x at x = X
# E/w is 2/x after the jump at x = 1/2 and 0 before it: integrate the two parts apart
_g_half = solve_ivp(lambda x, y: K_LAM * y ** 2 + 2 / x * (y - 1), (X_LAM, 0.5), [G_LAM],
                    method="DOP853", rtol=1e-12, atol=1e-14)
if not _g_half.success:
    raise RuntimeError(_g_half.message)
REF_LAM = float(batch(0.5, K_LAM * _g_half.y[0, -1]) * _g_half.y[0, -1])


def laminar_error(E=None, n_cells=NCELL):
    """Exit error for the laminar tube; ``E`` puts the source at the cell centres."""
    return abs(gamma_mm(K_LAM, None, X=X_LAM, n_cells=n_cells, tol=NEWTON_TOL,
                        w=w_laminar, E=E, g_in=G_LAM) - REF_LAM)


LAM_CELLS = (400, 800, 1600, 3200)
LAM_CENTRE = {c: laminar_error(E_laminar, c) for c in LAM_CELLS}
LAM_FACE = {c: laminar_error(None, c) for c in LAM_CELLS}
for c in LAM_CELLS:
    print(f"laminar tube, {c:>4} cells: error {LAM_CENTRE[c]:.1e} with E at the cell centres, "
          f"{LAM_FACE[c]:.1e} with the source from the face values of w")

# the triangle: E/w = x/(1 - x^2/2) up to x = 1 and 2/(2 - x) after it
K_TRI = 10.0
REF_TRI = mm_ode(K_TRI, None, X=1.9, g_start=1.0, rtol=1e-12, atol=1e-14,
                 ratio=lambda x: x / (1 - x * x / 2) if x < 1 else 2 / (2 - x))


def triangle_error(n_cells=NCELL):
    """Exit error for the triangular RTD with the domain ending where the RTD ends."""
    return abs(gamma_mm(K_TRI, None, X=2.0, n_cells=n_cells, tol=NEWTON_TOL,
                        w=w_triangle, g_in=1.0) - REF_TRI)


TRI_ERR = triangle_error()
print(f"triangle, X = 2, the end of the record: error {TRI_ERR:.1e}")
try:
    gamma_mm(K_TRI, None, X=XDOM, n_cells=NCELL, w=w_triangle, g_in=1.0)
    raise AssertionError("the domain beyond the end of the record was solved")
except (NewtonBreakdown, RuntimeError) as err:
    print(f"triangle, X = {XDOM:g}, beyond it: {type(err).__name__}: {err}")

# %% [markdown]
# ### Claims: what each number is, and how it is checked
#
# Every number the page stands behind is registered once, in the cell below, with
# how it is checked (`docs/claims-design.md` in the gallery repository):
#
# - a **value** is a result whose size is set by physics, by Zwietering's numbers or
#   by a discretisation. CI holds it to a relative tolerance of the committed
#   baseline, 5 % unless the cell says otherwise;
# - a **bound** is a quantity whose size is not physics: a round-off gap between
#   two readings of one equation, a solver tolerance, a convergence order. It is
#   checked against its stated limits on every run, on every machine, and states
#   its basis;
# - an **exact** result is a count or a label, checked for equality, with its
#   distance to the threshold that decided it.

# %%
def value(name, x, rtol=0.05, **kw):
    claims.value(name, x, rtol=rtol, **kw)


def bound(name, x, *, max=None, min=None, basis, note=None, structural=False):
    claims.bound(name, x, max=max, min=min, basis=basis, note=note, structural=structural)


# --- the data -------------------------------------------------------------------
claims.exact("n_printed_conversions", N_CONV)
claims.exact("n_printed_J", N_J)
claims.count("printed_table1_below_table2", ORDER_GAPS, 0.0, min_margin=5e-4, relative=False,
             note="paired cells where Table 1 prints the smaller c_e/c0; margin in c_e/c0")
# --- the interchange, from Zwietering's own printed closed forms --------------------
for row, key in (("complete_segregation", "eq38"), ("real_segregated", "eq3940"),
                 ("real_ideally_mixed", "eq42")):
    for t in (1, 2):
        value(f"{key}_vs_table{t}_max_dev", CLOSED_DEV[(row, t)])
claims.count("closed_forms_landing_on_table2", LAND_LOG, 0.0, min_margin=1.0, relative=False,
             note="log of (deviation from Table 1)/(deviation from Table 2) per closed form")
# --- the printed conversions ----------------------------------------------------------
value("tables_max_dev_interchanged", FIX["max"])
value("tables_rms_dev_interchanged", FIX["rms"])
value("tables_max_dev_as_captioned", CAP["max"])
value("tables_algebraic_rows_max_dev", FIX["alg"])
value("tables_max_mixedness_row_max_dev", FIX["mmrow"])
value("tables_mm3_row_max_dev", FIX["per"][(1, "maximum_mixedness")])
value("tables_readings_max_ratio", CAP["max"] / FIX["max"])
value("tables_readings_rms_ratio", CAP["rms"] / FIX["rms"])
claims.count("tables_within_0p001_interchanged", FIX["dev"], 0.001, above=False,
             min_margin=0.05, note="relative distance of the nearest deviation to 0.001")
claims.count("tables_within_0p001_as_captioned", CAP["dev"], 0.001, above=False,
             min_margin=0.05, note="relative distance of the nearest deviation to 0.001")
claims.exact("tables_outside_0p001_only_mm_2tank", FIX["outside_only_mm2"])
claims.count("tables_algebraic_cells_outside_half_unit", FIX["alg_dev"], 5e-4,
             min_margin=1e-4, note="algebraic cells with |deviation| above 0.0005; relative "
             "distance of the nearest to 0.0005 (4e-6), against quadrature errors near 1e-12")
value("mm_2tank_mean_bias", FIX["bias"][2].mean(), note="printed over computed, minus 1")
value("mm_3tank_mean_bias", FIX["bias"][3].mean(), rtol=0.5,
      note="printed over computed, minus 1; rounding-sized, so a loose tolerance")
claims.count("mm_2tank_deviations_positive", FIX["bias"][2], 0.0, min_margin=1e-3,
             relative=False)
claims.exact("tables_round_to_printed_digits", FIX["rounds"], margin=FIX["round_margin"],
             min_margin=1e-6, note="distance of the nearest computed value to a rounding "
             "boundary, against a grid error below 1e-6")
# --- two routes -------------------------------------------------------------------------
value("mm_pymrm_vs_dop853_max", TWO_ROUTES, note=f"{NCELL} graded cells, {len(MM)} cases")
value("mm_pymrm_vs_dop853_K10_n2", abs(MM[(2, 10)].exit_value() - REF[(2, 10)]),
      note="the case the break rows inject into")
value("mm_route_gap_over_table_dev", TWO_ROUTES / FIX["mmrow"])
bound("mm_richardson_vs_dop853_max", RICH_GAP, max=1e-8, basis="theory",
      note="second-order Richardson on 1600 and 3200 cells, K = 10 n = 2 and K = 30 n = 3")
bound("mm_deferred_vs_newton_max", DEF_GAP_MAX, max=1e-11, basis="tolerance",
      note=f"largest cell gap, {len(MM)} cases; Newton tol 1e-11, sweeps to 1e-13")
bound("mm_balance_gap_face", BALANCE, max=1e-12, basis="identity",
      note="conservative fluxes telescope; exit read on the face")
# --- refinement ----------------------------------------------------------------------------
bound("mm_grid_order_vanleer", ORD_VL, min=1.9, max=2.1, basis="theory",
      note="400 to 800 cells, smaller of the two cases")
bound("mm_grid_order_vanleer_min", ORD_VL_ALL.min(), min=1.95, max=2.25, basis="theory",
      note="successive orders from 200 cells, both cases; pre-asymptotic above 2")
bound("mm_grid_order_vanleer_max", ORD_VL_ALL.max(), min=1.95, max=2.25, basis="theory",
      note="successive orders from 200 cells, both cases; pre-asymptotic above 2")
bound("mm_grid_order_upwind", ORD_UW, min=0.95, max=1.05, basis="theory",
      note="400 to 800 cells, first-order upwind")
claims.exact("mm_grid_ladder_same_sign", SAME_SIGN)
bound("mm_grid_finest_over_ref_tolerance", GRID_GUARD, min=1e3, basis="theory",
      note="800-cell error over the reference's tolerance error")
value("mm_truncation_decay_rate", TRUNC_RATE)
bound("mm_truncation_error_at_X6", TRUNC_AT_PROD, max=1e-13, basis="tolerance",
      note="K = 10, n = 2: DOP853 tolerance floor, X = 6 against X = 20")
bound("mm_truncation_error_at_X6_all_cases", TRUNC_ALL_PROD, max=1e-13, basis="tolerance",
      note="worst over the printed cases, X = 6 against X = 20")
value("mm_truncation_error_at_X4_all_cases", TRUNC_ALL_X4,
      note="worst over the printed cases, X = 4 against X = 20")
value("mm_truncation_model_max_rel_err", TRUNC_MODEL_MAX, rtol=0.1)
bound("mm_reference_tolerance_error", REF_TOL_ERR, max=1e-12, basis="tolerance",
      note="DOP853 at rtol 1e-12 against 1e-13")
# --- analytical limits ------------------------------------------------------------------------
bound("limit_exponential_rtd_max_dev", LIM_CSTR, max=1e-12, basis="tolerance")
bound("limit_first_order_bracket_width", FIRST_ORDER_WIDTH, max=1e-12, basis="tolerance")
bound("limit_first_order_vs_exact", FIRST_ORDER_VS_EXACT, max=1e-12, basis="tolerance")
value("limit_plugflow_rel_width_n300", PFR_WIDTH_300)
value("limit_plugflow_seg_gap_n300", PFR_GAP_300)
value("order_margin_p_1p1", ORDER_MARGIN_ABOVE)
value("order_margin_p_0p9", ORDER_MARGIN_BELOW)
bound("limit_order_half_mm_exit", P05_MM, max=1e-10, basis="tolerance",
      note="order 0.5, K = 10, two tanks; DOP853 atol 1e-14")
value("limit_order_0p7_mm_exit", P07_MM, note="order 0.7, K = 10, two tanks, c_e/c0")
value("limit_order_half_seg", P05_SEG)
# --- degree of segregation ------------------------------------------------------------------------
value("J_max_dev_seven_of_eight", J_MAX_EX)
claims.count("J_reproduced_within_1e-4", JTAB["deviation"].abs(), J_TOL, above=False,
             min_margin=0.05, note="relative distance of the nearest deviation to 1e-4")
value("J_max_dev_all_eight", J_MAX)
value("J_mm_3tank_computed", J_MM3, rtol=1e-4)
value("J_mm_3tank_rel_discrepancy", J_MM3_REL)
bound("J_mm_2tank_vs_closed_form", J2_CLOSED_GAP, max=1e-8, basis="tolerance",
      note="quadrature of eq. (28) against (2e E1(1) - 1)/7")
bound("J_variance_identity_residual", VAR_RESID, max=1e-12, basis="identity",
      note="Appendix I: var alpha = var between + var within, n = 2 and 3")
# --- the bracket ------------------------------------------------------------------------------------
value("bracket_max_ratio_hi_over_lo", BK["ratio"], rtol=0.01)
value("bracket_max_relative_width", BK["width"])
value("bracket_rel_width_K30_n2", BK["width_K30_n2"])
value("bracket_min_margin_of_interior", BK["margin"])
value("bracket_mu_min", BK["mu_min"])
value("bracket_mu_max", BK["mu_max"], rtol=0.01)
value("bracket_mu_span", BK["mu_span"])
value("bracket_gap_peak_points_n2", GAP_PEAK, rtol=0.01, note="conversion points, two tanks")
value("bracket_gap_peak_K_n2", GAP_PEAK_K, note="K at the largest conversion gap, two tanks")
value("bracket_gap_K50_points_n2", BK["gap_K50_n2"], rtol=0.01, note="conversion points")
# --- a rate whose curvature changes sign, K = 30, A = 7.5, two-tank RTD -------------------------------
value("inhibited_conversion_segregation", INH["seg"], rtol=1e-3, note="percent")
value("inhibited_conversion_max_mixedness", INH["mm"], rtol=1e-3, note="percent")
value("inhibited_conversion_two_tanks", INH["tanks"], rtol=1e-3, note="percent")
value("inhibited_points_outside_the_pair", INH["outside"], rtol=0.01,
      note="two ideally mixed tanks beyond the nearer state, conversion points")
bound("rate_states_vs_second_order_routes", RATE_GAP, max=1e-8, basis="tolerance",
      note="the integration for any rate law with R = K g^2, K = 10, two tanks")
# --- another RTD --------------------------------------------------------------------------------------
value("laminar_error_source_at_centres", LAM_CENTRE[NCELL], note="800 cells, X = 20, K = 1")
bound("laminar_error_source_from_faces", max(LAM_FACE.values()), max=1e-4, basis="theory",
      note="largest of 400 to 3200 cells; the discretisation error without the jump error")
bound("triangle_error_domain_at_record_end", TRI_ERR, max=1e-7, basis="theory",
      note="800 cells; second-order discretisation error")
# --- the traps --------------------------------------------------------------------------------------
value("break_exit_cell_uniform_grid", abs(CELL_SHIFT_UNI), note="first cell minus face, uniform")
value("exit_cell_shift_graded", abs(CELL_SHIFT_GRADED), note="first cell minus face, graded")
bound("exit_cell_shift_order_uniform_min", SHIFT_ORD.min(), min=0.85, max=1.1, basis="theory",
      note="first cell minus face, uniform grids 200 to 3200 cells; pre-asymptotic below 1")
bound("exit_cell_shift_order_uniform_max", SHIFT_ORD.max(), min=0.85, max=1.1, basis="theory",
      note="first cell minus face, uniform grids 200 to 3200 cells; pre-asymptotic below 1")
bound("exit_face_order_uniform_min", FACE_ORD.min(), min=1.9, max=2.1, basis="theory",
      note="face error, uniform grids 200 to 3200 cells")
bound("break_farfield_root_shift", abs(FAR_X6), max=1e-12, basis="chosen",
      note="far-field value 1 against the root at X = 6: the contraction leaves round-off")
value("break_farfield_root_shift_X0p5", abs(FAR_X05), note="the same at X = 0.5")
print(f"{len(claims.metrics)} claims so far: "
      + ", ".join(f"{sum(c['kind'] == k for c in claims.metrics.values())} {k}"
                  for k in ("value", "bound", "exact")))

# %% [markdown]
# ### Break table: what each reported number is sensitive to
#
# Each row breaks one thing on purpose, **re-runs** the computation behind one or
# more claims with the defect in place (a changed argument of the same function,
# never a typed number), and hands the result to `claims.breaks`, which records
# whether the claim's own check (its tolerance or its bound) catches it. Every
# claim must be failed by at least one row, and the last cell of the page raises
# otherwise. A defect that leaves the solver without a solution is recorded as
# `nan`, and the note says whether the discrete equations have one.
#
# The last column of the first table is the check Zwietering's bounds provide: for
# the defects injected into the maximum-mixedness solve at $K = 10$, two tanks,
# whether the intermediate reactor with the same RTD still lies inside the resulting
# bracket.

# %%
BREAK = []


def brk(name, metric, broken):
    """One injected defect: ``broken`` is what claim ``metric`` becomes with it."""
    caught = claims.breaks(name, metric, broken)
    BREAK.append((name, metric, claims[metric], float(broken), caught))


def fv(**kw):
    """gamma(0) at K = 10, two tanks, with a defect; nan when Newton fails."""
    args = dict(X=XDOM, n_cells=NCELL, tol=NEWTON_TOL)
    args.update(kw)
    try:
        return gamma_mm(K0, N0, **args)
    except RuntimeError:
        return np.nan


def kwlabel(kw):
    return ", ".join(f"{k}={getattr(v, '__name__', v)}" for k, v in kw.items())


LO, RM = gamma_seg(K0, N0), gamma_real_mixed(K0, N0)
REF0 = REF[(N0, K0)]
# --- the maximum-mixedness solve: physics and discretisation defects -----------------
PHYS = [dict(rxn_sign=-1.0), dict(feed=False), dict(v_const=True), dict(p=1.0)]
DISC = [dict(X=0.5), dict(X=1.0), dict(n_cells=25), dict(grade=1.0), dict(limiter=None),
        dict(n_cells=400)]
print(f"{'defect in MaxMixedness, K = 10, n = 2':<40} {'gamma(0)':>12} {'shift':>10}  interior inside")
for kw in PHYS + DISC:
    v = fv(**kw)
    inside = bool(np.isfinite(v) and LO <= RM <= v)
    shown = f"{v:12.6f}" if np.isfinite(v) else f"{'no solution':>12}"
    print(f"{kwlabel(kw):<40} {shown} {v - REF0:+10.2e}  {inside}")
    brk(kwlabel(kw), "mm_pymrm_vs_dop853_K10_n2", abs(v - REF0))
# The flipped sign has no steady solution at all. Eq. (31) is first order with one
# inflow condition, so the backward initial-value solution from x = X is the only
# candidate, and with the sign flipped it blows up: dgamma/d(-x) = K gamma^2 - r
# (gamma - 1) with r = E/w. Three ways to see it, none of them the Newton failure.
def flip_blowup_dop853(X):
    """x at which DOP853 stops on eq. (31) with the reaction sign flipped."""
    s = solve_ivp(lambda x, y: -K0 * y[0] ** 2 + E_rtd(np.atleast_1d(x), N0)[0]
                  / W_rtd(x, N0) * (y[0] - 1.0), (X, 0.0), [gamma_far(K0, N0)],
                  method="DOP853", rtol=1e-12, atol=1e-14)
    return float(s.t[-1]) if s.status == -1 else np.nan


def flip_blowup_riccati(X):
    """Blow-up position with r frozen at its value at X: X - int dg/(K g^2 - r g + r)."""
    r = float(E_rtd(np.array([X]), N0)[0] / W_rtd(X, N0))
    return X - quad(lambda g: 1.0 / (K0 * g * g - r * g + r), gamma_far(K0, N0), np.inf)[0]


def flip_far_discriminant(K):
    """Discriminant of the flipped far-field equation K g^2 - n g + n = 0."""
    return N0 * N0 - 4 * K * N0


FLIP_X, FLIP_RIC, FLIP_DISC = flip_blowup_dop853(XDOM), flip_blowup_riccati(XDOM), \
    flip_far_discriminant(K0)
print(f"rxn_sign=-1 in eq. (31) itself: DOP853 from x = {XDOM:g} stops at x = {FLIP_X:.2f}; "
      f"the frozen-coefficient Riccati equation blows up at x = {FLIP_RIC:.3f}; the flipped "
      f"far-field equation has discriminant {FLIP_DISC:g}, so no real far-field value")
_fwd = solve_ivp(lambda x, y: K0 * max(y[0], 0.0) ** 2 + E_rtd(np.atleast_1d(x), N0)[0]
                 / W_rtd(x, N0) * (y[0] - 1.0), (0.0, XDOM), [REF0], method="DOP853",
                 rtol=1e-12, atol=1e-14)
print(f"eq. (31) integrated forward from the exact gamma(0): stops at x = {_fwd.t[-1]:.2f} "
      f"with gamma {_fwd.y[0, -1]:.1e}")
value("flip_blowup_x_dop853", FLIP_X, rtol=0.01)
value("flip_blowup_x_riccati", FLIP_RIC, rtol=0.01)
claims.exact("flip_farfield_discriminant", int(FLIP_DISC))
brk("integration started at X=4", "flip_blowup_x_dop853", flip_blowup_dop853(4.0))
brk("integration started at X=4", "flip_blowup_x_riccati", flip_blowup_riccati(4.0))
brk("K=0.4", "flip_farfield_discriminant", flip_far_discriminant(0.4))
brk("reference: eq. (31) integrated forward from x = 0", "mm_pymrm_vs_dop853_K10_n2",
    abs(MM[(N0, K0)].exit_value() - mm_ode(K0, N0, X=XDOM, backward=False, g_start=REF0)))
_cst = mm_ode(K0, N0, X=XDOM, ratio=lambda x: float(N0))
brk("reference: E/w replaced by its far-field constant n", "mm_pymrm_vs_dop853_K10_n2",
    abs(MM[(N0, K0)].exit_value() - _cst))
_gap400 = max(abs(gamma_mm(K, n, X=XDOM, n_cells=400, tol=NEWTON_TOL) - REF[(n, K)])
              for n, K in MM)
brk("n_cells=400 in every case", "mm_pymrm_vs_dop853_max", _gap400)
brk("n_cells=400 in every case", "mm_route_gap_over_table_dev", _gap400 / FIX["mmrow"])
brk("Richardson with order 1", "mm_richardson_vs_dop853_max",
    max(abs(fv_richardson(K, n, order=1.0) - REF[(n, K)]) for K, n in CASES))
_dlo = max(float(np.max(np.abs(MaxMixedness(K, n, X=XDOM, n_cells=NCELL).solve_deferred(
    tol=1e-6).g - MM[(n, K)].g))) for n, K in ((2, 10), (3, 30)))
brk("deferred correction stopped at sweep change 1e-6", "mm_deferred_vs_newton_max", _dlo)
brk("exit read at the first cell centre", "mm_balance_gap_face",
    max(abs(MM[c].balance_gap(MM[c].exit_cell())) for c in MM))
# --- refinement ------------------------------------------------------------------------------
_uw = {c: GRID[(c[0], c[1], "upwind")] for c in CASES}
brk("limiter=None in the van Leer ladder", "mm_grid_order_vanleer",
    min(orders(_uw[c])[I400] for c in CASES))
brk("limiter=None in the van Leer ladder", "mm_grid_order_vanleer_min",
    np.concatenate([orders(_uw[c])[1:] for c in CASES]).min())
brk("limiter=None in the van Leer ladder", "mm_grid_order_vanleer_max",
    np.concatenate([orders(_uw[c])[1:] for c in CASES]).max())
brk("limiter=vanleer in the upwind ladder", "mm_grid_order_upwind", ORD_VL)
_shift = {c: grid_ladder(*c, ref=REF[(c[1], c[0])] + 1e-6) for c in CASES}
brk("reference shifted by 1e-6", "mm_grid_ladder_same_sign",
    all(np.all(np.sign(e) == np.sign(e[0])) for e in _shift.values()))
_loose = abs(mm_ode(K0, N0, X=XDOM, rtol=1e-6, atol=1e-8) - REF[(N0, K0)])
brk("reference at rtol 1e-6", "mm_grid_finest_over_ref_tolerance",
    min(abs(GRID[(K, n, "van Leer")][I800]) for K, n in CASES) / _loose)
brk("reference at rtol 1e-6", "mm_reference_tolerance_error", _loose)
brk("p=1 in the truncation sweep", "mm_truncation_decay_rate", decay_rate(truncation(p=1.0)))
brk("production X=1.0", "mm_truncation_error_at_X6",
    abs(mm_ode(K0, N0, X=1.0, **REF_TOL) - REF_LONG))
brk("production X=4.0", "mm_truncation_error_at_X6_all_cases", TRUNC_ALL_X4)
brk("X=3.0 instead of 4", "mm_truncation_error_at_X4_all_cases", truncation_all(3.0))
brk("prediction without the 1/X far-field factor", "mm_truncation_model_max_rel_err",
    max(abs(r[-1] - 1) for r in truncation_model(far_field_factor=False)))
# --- analytical limits -------------------------------------------------------------------------
brk("E/w doubled for one tank", "limit_exponential_rtd_max_dev",
    max(r[-1] for r in lim_cstr(ratio_factor=2.0)))
_fo_const = lim_first_order(ratio=lambda n: (lambda x: float(n)))
_fo_three = lim_first_order(ratio=lambda n: (lambda x: float(E_rtd(np.atleast_1d(x), n + 1)[0]
                                                            / W_rtd(x, n + 1))))
brk("E/w replaced by its far-field constant n", "limit_first_order_bracket_width", _fo_const[0])
brk("E/w of n + 1 tanks with the n-tank RTD", "limit_first_order_bracket_width", _fo_three[0])
brk("E/w replaced by its far-field constant n", "limit_first_order_vs_exact", _fo_const[1])
brk("max mixedness from X=1.0 at every n", "limit_plugflow_rel_width_n300",
    lim_plug(X_mm=1.0)[-1][3])
brk("segregation with the 100-tank RTD at every n", "limit_plugflow_seg_gap_n300",
    lim_plug(n_seg=100)[-1][4])
_sw = order_sweep((0.9, 1.1), p_mm=1.0)
brk("max mixedness at order 1 in the order sweep", "order_margin_p_1p1",
    [m - s for p, s, m in _sw if p == 1.1][0])
brk("max mixedness at order 1 in the order sweep", "order_margin_p_0p9",
    [m - s for p, s, m in _sw if p == 0.9][0])
_p07 = order_sweep((0.7,))[0]
brk("order 0.7 instead of 0.5", "limit_order_half_mm_exit", abs(_p07[2]))
brk("order 0.7 instead of 0.5", "limit_order_half_seg", _p07[1])
brk("order 0.9 instead of 0.7", "limit_order_0p7_mm_exit", order_sweep((0.9,))[0][2])
# --- the interchange and the printed tables -------------------------------------------------------
for row, key in (("complete_segregation", "eq38"), ("real_segregated", "eq3940"),
                 ("real_ideally_mixed", "eq42")):
    for t in (1, 2):
        brk(f"closed form compared with Table {3 - t}", f"{key}_vs_table{t}_max_dev",
            closed_dev(row, 3 - t))
brk("closed forms compared with the other table", "closed_forms_landing_on_table2",
    int(sum(np.log(CLOSED_DEV[(r, 2)] / CLOSED_DEV[(r, 1)]) > 0 for r in CLOSED)))
_drop = conv[conv.mixing_state != "maximum_mixedness"]
brk("maximum-mixedness rows dropped on loading", "n_printed_conversions", len(_drop))
brk("maximum-mixedness rows dropped on loading", "n_printed_J",
    len(Jdat[Jdat.mixing_state != "maximum_mixedness"]))
brk("ordering taken within Table 1", "printed_table1_below_table2",
    int((ordering(1, 1) > 0).sum()))
for metric, key in (("tables_max_dev_interchanged", "max"), ("tables_rms_dev_interchanged", "rms"),
                    ("tables_algebraic_rows_max_dev", "alg"),
                    ("tables_max_mixedness_row_max_dev", "mmrow")):
    brk("tables assigned as captioned", metric, CAP[key])
brk("tables assigned as captioned", "tables_mm3_row_max_dev", CAP["per"][(2, "maximum_mixedness")])
brk("tables assigned as interchanged", "tables_max_dev_as_captioned", FIX["max"])
_both = summary(BODY_N)
brk("both readings assigned as interchanged", "tables_readings_max_ratio",
    _both["max"] / FIX["max"])
brk("both readings assigned as interchanged", "tables_readings_rms_ratio",
    _both["rms"] / FIX["rms"])
brk("tables assigned as captioned", "tables_within_0p001_interchanged",
    int((CAP["dev"] <= 0.001).sum()))
brk("tables assigned as interchanged", "tables_within_0p001_as_captioned",
    int((FIX["dev"] <= 0.001).sum()))
brk("tables assigned as captioned", "tables_outside_0p001_only_mm_2tank", CAP["outside_only_mm2"])
brk("tables assigned as captioned", "tables_algebraic_cells_outside_half_unit", CAP["alg_half"])
brk("tables assigned as captioned", "mm_2tank_mean_bias", CAP["bias"][2].mean())
brk("tables assigned as captioned", "mm_3tank_mean_bias", CAP["bias"][3].mean())
brk("tables assigned as captioned", "mm_2tank_deviations_positive", int((CAP["bias"][2] > 0).sum()))
brk("tables assigned as captioned", "tables_round_to_printed_digits", CAP["rounds"])
# --- degree of segregation --------------------------------------------------------------------------
_jb = J_metrics(J_table(BODY_N))
brk("J column assigned as the conversion bodies", "J_max_dev_all_eight", _jb[0])
brk("J column assigned as the conversion bodies", "J_max_dev_seven_of_eight", _jb[1])
_jbt = J_table(BODY_N)
brk("J column assigned as the conversion bodies", "J_reproduced_within_1e-4",
    int((_jbt["deviation"].abs() < J_TOL).sum()))
_ja = J_metrics(J_table(CAP_N, abar_n=2))
brk("mean age of two tanks in eq. (28)", "J_mm_3tank_computed", _ja[2])
brk("mean age of two tanks in eq. (28)", "J_mm_3tank_rel_discrepancy", _ja[3])
brk("mean age of three tanks in eq. (28) for two tanks", "J_mm_2tank_vs_closed_form",
    abs(J_mm(2, abar=4 / 6) - J2_CLOSED))
_f3 = lambda y: E_rtd(np.array([y]), 3)[0]
brk("within-point ages from the 3-tank density, n = 2", "J_variance_identity_residual",
    abs(J_mm(2) * var_alpha(2) + var_within_mm(2, density=_f3) - var_alpha(2)))
# --- the bracket ----------------------------------------------------------------------------------------
_bv = binding(mm={(n, K): gamma_mm(K, n, X=XDOM, n_cells=NCELL, v_const=True, tol=NEWTON_TOL)
                  for n, K in MM})[1]
for metric, key in (("bracket_max_ratio_hi_over_lo", "ratio"),
                    ("bracket_max_relative_width", "width"),
                    ("bracket_rel_width_K30_n2", "width_K30_n2"),
                    ("bracket_min_margin_of_interior", "margin"), ("bracket_mu_min", "mu_min"),
                    ("bracket_mu_max", "mu_max"), ("bracket_mu_span", "mu_span")):
    brk("v_const=True in every case", metric, _bv[key])
brk("v_const=True in every case", "bracket_gap_K50_points_n2", _bv["gap_K50_n2"])
_pk3 = gap_peak(3)
brk("three tanks instead of two", "bracket_gap_peak_K_n2", _pk3[0])
brk("three tanks instead of two", "bracket_gap_peak_points_n2", _pk3[1])
for metric, key in (("inhibited_conversion_segregation", "seg"),
                    ("inhibited_conversion_max_mixedness", "mm"),
                    ("inhibited_conversion_two_tanks", "tanks"),
                    ("inhibited_points_outside_the_pair", "outside")):
    brk("A = 2 (curvature of one sign) instead of 7.5", metric, inhibited(2.0)[key])
brk("rate K g^2 with K = 10.1 instead of 10", "rate_states_vs_second_order_routes",
    rate_states_gap(K=10.1))
# --- another RTD ----------------------------------------------------------------------------------------
brk("source from the faces instead of the centres", "laminar_error_source_at_centres",
    laminar_error(None))
brk("E at the cell centres", "laminar_error_source_from_faces", laminar_error(E_laminar))
brk("n_cells=50", "triangle_error_domain_at_record_end", triangle_error(n_cells=50))
# --- the traps ----------------------------------------------------------------------------------------
brk("graded grid instead of uniform", "break_exit_cell_uniform_grid", abs(CELL_SHIFT_GRADED))
brk("uniform grid instead of graded", "exit_cell_shift_graded", abs(CELL_SHIFT_UNI))
_exg = exit_reads(grade=2.0)
brk("grade=2.0 ladder instead of uniform", "exit_cell_shift_order_uniform_min",
    orders(_exg[:, 0]).min())
brk("grade=2.0 ladder instead of uniform", "exit_cell_shift_order_uniform_max",
    orders(_exg[:, 0]).max())
brk("limiter=None on the uniform ladder", "exit_face_order_uniform_min",
    orders(exit_reads(limiter=None)[:, 1]).min())
brk("domain X=0.5 instead of 6", "break_farfield_root_shift", abs(FAR_X05))
brk("domain X=1.0 instead of 0.5", "break_farfield_root_shift_X0p5", abs(farfield_shift(1.0)))

print(f"\n{'injected defect':<54} {'claim':<36} {'clean':>16} {'broken':>16}  caught")
for name, metric, clean, broken, caught in BREAK:
    is_bound = claims.metrics[metric]["kind"] == "bound"
    shown = f"(here {clean:.1e})" if is_bound else f"{clean:10.4g}"
    broke = f"{broken:10.4g}"
    print(f"{name[:54]:<54} {metric[:36]:<36} {shown:>16} {broke:>16}  "
          f"{'yes' if caught else 'NO'}")
_caught = {m for _, m, _, _, c in BREAK if c}
_structural = sorted(k for k, c in claims.metrics.items() if c.get("structural"))
_open = sorted(k for k in claims.metrics if k not in _caught and k not in _structural)
print(f"\n{len(BREAK)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at "
      f"least one row; structural: {', '.join(_structural) or 'none'}; "
      f"open: {', '.join(_open) or 'none'}")
_uncaught = [(n, m) for n, m, _, _, c in BREAK if not c]
print("rows that do not fail their claim: " + (", ".join(f"{n} -> {m}" for n, m in _uncaught)
                                               or "none"))

# %% [markdown]
# **Reading the first table.** Deleting the side feed or dropping to first order
# pushes the answer below the interior reactor, so the bracketing check catches
# both on its own. The face velocity $-1$ instead of $-(1-F)$ moves the answer up,
# and the bracket cannot see it. With the reaction sign flipped there is no
# steady solution to find. Eq. (31) is first order with one inflow condition, so
# the backward initial-value solution from $x = X$ is the only candidate, and with
# the sign flipped it blows up: DOP853 stops a short distance below $X$, the
# Riccati equation with $E/w$ frozen at its value at $X$ blows up at the same
# place, and the flipped far-field equation has no real root at all (the printed
# line gives all three). Newton's failure only agrees with this. That row is
# caught by the absence of a solution, not by a comparison; an upper bound that is
# too high cannot be caught by something it bounds, so the bracket would not see a
# milder version of it either. What catches upward defects is the comparison
# with the gridless route and with the printed tables. Integrating eq. (31) forward
# instead of backward does not give a wrong answer, it gives none: the equation is
# unstable in that direction, which is the reason Zwietering's construction starts
# at large $\lambda$.

# %% [markdown]
# ## What pymrm adds
#
# **To the physics, nothing.** Zwietering's four mixing states
# are correctly formulated. Of his 44 printed conversions 40 are reproduced within
# 0.001, and of his 8 degrees of segregation 7 within 1e-4, two of which are 1 by
# definition. This page adds no term to
# eq. (31) and no state of mixing he did not define.
#
# What it adds is arithmetic, and three things that follow from
# being able to do it cheaply.
#
# 1. **The dashes in each maximum-mixedness row are filled in.** Zwietering
#    integrated eq. (31) only for the values of $K$ the data cell lists; at the
#    others the tables carry a dash. Those values are computed below. They are an
#    extension, not agreement, and are labelled as such.
# 2. **The deviation of his stepwise integration is measurable.** Only one row in
#    either table sits outside one unit of his last decimal (0.001): maximum mixedness
#    for two tanks. The same integration for three tanks agrees. The bias is computed
#    above; its cause is not established.
# 3. **The interchange of the two tables' conversion bodies** is visible only once
#    every value can be recomputed in a second.
#
# The page also shows with one computed case that the two states are not bounds for
# every rate law (validation section 7); the paper states them as limits for an order
# above or below one.
#
# **The discretisation is the pymrm part.** The conservative form is Zwietering's own
# slice balance (his p. 9), from which he derives eq. (31); he then integrates eq. (31)
# as an initial-value problem. Written as
# $\operatorname{div}(v\gamma) = E - Kw\gamma^p$ with $v = -w$ it is an ordinary
# convection-reaction boundary-value problem with a decaying velocity field and a
# distributed feed: the same operator stack as a plug-flow reactor with side
# injection, `construct_convflux_upwind` and `construct_div`, van Leer face fluxes
# with their exact Jacobian from `ConvFluxTVD`, and `newton`. Solving the balance itself makes
# the life-expectation coordinate behave like any other spatial axis: the van Leer
# solve converges at second order on the graded grid, conserves the side feed to
# round-off when the exit is read on the face, and needs a handful of Newton
# iterations (the implementation cell prints them beside the deferred-correction
# sweeps).
#
# It is not the faster or the more accurate route for this scalar equation: the
# gridless DOP853 integration at a loose tolerance is as fast and more accurate
# than the 800-cell solve (the implementation cell prints times and errors of
# both), and every number on this page could have been computed without a grid.
# What the conservative finite-volume form adds is a discrete balance that closes
# to round-off, the whole profile as one Newton system, and an operator stack that
# extends to problems an initial-value march cannot do, such as axial dispersion or a
# countercurrent second phase. Side feeds and a measured RTD do not need it:
# Zwietering recommends the backward march for a tracer curve (his p. 9).

# %%
fill = []
for t in (1, 2):
    n = BODY_N[t]
    for K in DASH_KS:
        s, hi = gamma_seg(K, n), MM[(n, K)].exit_value()
        fill.append({"Zwietering's table": t, "caption says": f"{CAP_N[t]} tanks",
                     "RTD the body is": f"{n} tanks", "K": K,
                     "segregation (printed)": printed(t, "complete_segregation")[K],
                     "segregation (computed)": s, "maximum mixedness (NOT printed)": hi,
                     "bracket width / segregated": (hi - s) / s})
fdf = pd.DataFrame(fill)
print(fdf.to_string(index=False, formatters={
    "K": "{:g}".format, "segregation (printed)": "{:.3f}".format,
    "segregation (computed)": "{:.5f}".format,
    "maximum mixedness (NOT printed)": "{:.4f}".format,
    "bracket width / segregated": "{:.3f}".format}))
for _, r in fdf.iterrows():
    tag = f"K{r['K']:g}_{r['RTD the body is'][0]}tank"
    value(f"filled_dash_mm_{tag}", r["maximum mixedness (NOT printed)"], rtol=1e-4)
    value(f"filled_dash_width_{tag}", r["bracket width / segregated"], rtol=1e-4,
          note="computed segregation, same basis as the maximum-mixedness value")
    n = int(r["RTD the body is"][0])
    _up = gamma_mm(r["K"], n, X=XDOM, n_cells=NCELL, limiter=None, tol=NEWTON_TOL)
    brk("limiter=None", f"filled_dash_mm_{tag}", _up)
    _sp = r["segregation (printed)"]
    brk("segregation from the printed table", f"filled_dash_width_{tag}",
        (r["maximum mixedness (NOT printed)"] - _sp) / _sp)
FILLED_K50_N2 = float(fdf[(fdf["RTD the body is"] == "2 tanks") & (fdf.K == 50)]
                      ["maximum mixedness (NOT printed)"].iloc[0])
_s50 = float(fdf[(fdf["RTD the body is"] == "2 tanks") & (fdf.K == 50)]
             ["segregation (computed)"].iloc[0])
display(Markdown(
    f"The dash at $K = 50$ for the two-tank RTD is **{FILLED_K50_N2:.4f}**, against "
    f"{_s50:.4f} for complete segregation in the same column (printed "
    f"{printed(2, 'complete_segregation')[50]:.3f}): the largest ratio of the two exit concentrations in either "
    f"table, and the one Zwietering stopped short of. The bracket widths in the table "
    f"divide by the computed segregated value, the same basis as the "
    f"maximum-mixedness value."))
_uc = [(n, m) for n, m, _, _, c in BREAK if not c]
_cc = {m for _, m, _, _, c in BREAK if c}
print(f"{len(BREAK)} break rows in all; {len(_cc)} of {len(claims.metrics)} claims are failed "
      f"by at least one row; rows that do not fail their claim: "
      + (", ".join(f"{n} -> {m}" for n, m in _uc) or "none"))

# %% [markdown]
# ## Reuse
#
# **When this page's result matters.** Whenever a conversion is predicted from a
# measured RTD for one premixed feed at constant temperature and density, with a power-law
# rate of order other than one. The bracket is the range that the unknown state of mixing
# leaves open. Errors in the RTD and in the rate constant come on top of it. For second order and two tanks it is
# largest in conversion near $K = 10$ (5.4 points) and falls to 4.0 points at
# $K = 50$. In the unconverted fraction it keeps growing: a factor 2.12 at $K = 50$.
# So it matters most when the residual reactant has a specification.
#
# For a rate whose curvature changes sign (strong inhibition by the
# reactant; an exothermic reaction in an adiabatic reactor can do the same), compute the two
# states (`rate_states` does it for any rate law, but only for the RTD of $n$ equal tanks;
# above 60 tanks give it `X=4`), but do not call them bounds: with $\tau R/c_0 = 30\gamma/(1 + 7.5\gamma)^2$ two ideally mixed tanks convert
# 66.6 % while the two states give 49.5 % and 62.3 %.
#
# **How to reuse the solver.** The Erlang pair here is only the example Zwietering
# worked. For another RTD give `MaxMixedness` (or `gamma_mm`) the fraction still inside,
# `w(x)` with $x = \lambda/\tau$, and the inflow value `g_in` (validation section 8);
# the operators and the solver do not change. Complete segregation is the integral of
# $E(x)$ times `batch(x, K, p)`. The conditions and habits to carry over:
#
# - **End the domain where $w$ first reaches zero**, at the latest where the record
#   ends: cut off a tail of zeros. Beyond that point the Jacobian is singular;
#   validation section 8 shows Newton stopping on it.
# - **Interpolate a sampled $w$ with a monotone cubic**
#   (`scipy.interpolate.PchipInterpolator`), not linearly, and check the answer on
#   every second sample: refining the cells does not show the error of the sampling.
#   For an RTD with a jump the difference between the two answers can be smaller than the error.
# - **Take the cell source from the face values of $w$**, the default when `w` is given:
#   `-np.diff(w_f)/np.diff(x_f)`. With $E$ at the cell centres an RTD with a jump costs
#   8.0e-3 in $c_e/c_0$ (laminar tube, $K = 1$, 800 cells to $X = 20$);
#   the error depends on where the jump falls in its cell, so it does not fall steadily
#   with the grid.
# - **Integrate backwards.** Forward integration of eq. (31) blows up; the break
#   table shows the adaptive solver stopping. In the conservative formulation this
#   is automatic: it is just the sign of the face velocity.
# - **Read the exit at the face** with `compute_boundary_values`. On a uniform grid
#   the first cell centre converges at first order where the face read converges at
#   second (validation section 6), which is `A2.6`'s finding in a different reactor.
# - **Do not bother tuning the far-field boundary value, and do not claim it as a
#   check.** Measured here, it makes no difference at the production domain length;
#   what *does* matter is that the domain is long enough, and that is the knob to
#   refine, up to the end of the record.
#
# **What this page cannot conclude.**
#
# - **Nothing here is validated against experiment.** There is no measurement in
#   Zwietering 1959. Every number is a comparison against his arithmetic or against
#   an analytical limit; the page is tier 6 and calling it anything else would be
#   wrong.
# - **For the two RTDs of the tables no reactor is shown at an edge of the band.** There
#   the two states are imaginary reactors, and the two ordinary reactors lie well inside. For
#   the RTD of one stirred tank the edge is an ordinary reactor: a tank that is ideally mixed on
#   the molecular scale has the conversion of maximum mixedness (Zwietering, p. 10; validation
#   section 3). How close a real vessel comes to an edge is not measured here or in the paper.
# - **The three-tank degree of segregation under maximum mixedness is unresolved.**
#   The computed and printed values are in validation section 4 and they disagree by
#   more than 3 % of the printed value. The two-tank companion reproduces its closed form and
#   Appendix I's variance identity closes, so the quadrature is probably right and
#   the printed value probably a slip, but "probably" is as far as the evidence
#   goes, and the page does not adjust either number to make them agree.
# - **The interchange is an inference about typesetting, not about physics.** The
#   evidence is that three printed two-vessel closed forms land on the table
#   captioned three vessels, that the physical ordering agrees, and that the $J$
#   column does not move. What actually happened in 1959 is not recoverable.
# - **The far-field boundary condition is untested.** Not weakly tested: untested.
#   See validation section 6.
#
# **Related pages.** [`A2.4`](../A2.4-tanks-in-series/) (the tanks-in-series RTD,
# here analytic and verified in place), [`A2.1`](../A2.1-danckwerts-boundary-conditions/),
# [`A2.3`](../A2.3-taylor-aris-dispersion/), [`A2.5`](../A2.5-edwards-richardson-dispersion/),
# [`A2.6`](../A2.6-gunn-dispersion-correlations/).
#
# **Cite the source, not this page:** Zwietering, Th. N., *The degree of mixing in
# continuous flow systems*, Chem. Eng. Sci. **11**(1) 1-15 (1959),
# [doi:10.1016/0009-2509(59)80068-3](https://doi.org/10.1016/0009-2509(59)80068-3).

# %%
# Claims: every registered number printed, agreement.json written for CI, and an
# exception raised when a claim fails its own check or has no break row.
claims.says("2.1", "bracket_max_ratio_hi_over_lo")             # description, opening
claims.says("40", "tables_within_0p001_interchanged")          # What pymrm adds
claims.says("44", "n_printed_conversions")
claims.says("7", "J_reproduced_within_1e-4")
claims.says("8", "n_printed_J")
for _lit, _name in (("5.4", "bracket_gap_peak_points_n2"), ("10", "bracket_gap_peak_K_n2"),
                    ("4.0", "bracket_gap_K50_points_n2"),        # opening, Reuse
                    ("2.12", "bracket_max_ratio_hi_over_lo"),    # Reuse
                    ("66.6", "inhibited_conversion_two_tanks"),
                    ("49.5", "inhibited_conversion_segregation"),
                    ("62.3", "inhibited_conversion_max_mixedness"),
                    ("8.0e-3", "laminar_error_source_at_centres")):
    claims.says(_lit, _name)
claims.says("more than 3 %", "J_mm_3tank_rel_discrepancy")       # Reuse
# the bound phrases written into the generated sentences, tied to their claims
for _lit, _name in (("below 1e-8", "mm_richardson_vs_dop853_max"),
                    ("below 1e-11", "mm_deferred_vs_newton_max"),
                    ("below 1e-12", "mm_balance_gap_face"),
                    ("below 1e-13", "mm_truncation_error_at_X6"),
                    ("below 1e-13", "mm_truncation_error_at_X6_all_cases"),
                    ("below 1e-12", "mm_reference_tolerance_error"),
                    ("below 1e-12", "limit_exponential_rtd_max_dev"),
                    ("below 1e-12", "limit_first_order_bracket_width"),
                    ("below 1e-12", "limit_first_order_vs_exact"),
                    ("below 1e-10", "limit_order_half_mm_exit"),
                    ("below 1e-8", "J_mm_2tank_vs_closed_form"),
                    ("below 1e-12", "J_variance_identity_residual"),
                    ("below 1e-8", "rate_states_vs_second_order_routes"),
                    ("below 1e-12", "break_farfield_root_shift")):
    claims.says(_lit, _name)
claims.report();   # the semicolon keeps the notebook from echoing the payload

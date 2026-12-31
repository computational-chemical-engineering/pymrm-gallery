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
# title: "Kumar and Ramkrishna (1996): the fixed pivot and the two moments it keeps"
# description: "The fixed pivot technique for aggregation and breakage keeps two moments in each split of a new particle; the remaining one of M0, M1 and M2 gets an error per split with a sign fixed by the pair. On the paper's grid of ratio 2, keeping numbers and mass over-predicts M2; keeping mass and v^2 gives it exactly for the constant, sum and pre-gel product kernels when the starting moments match and no aggregate outgrows the grid."
# categories: [sec:J, struct:S11, tier:T1, data:tier6]
# date: 2026-12-21
# ---
#
# # The fixed pivot and the two moments it keeps
#
# **Catalog ID:** `J2.4` · **Structures:** `S11` · **Tier:** T1
#
# **Keeping two moments is an identity, not an accuracy. The fixed pivot technique of Kumar and Ramkrishna
# (1996) splits each aggregate that falls between two sizes of the grid so that the split keeps two chosen
# moments of the size distribution: of the number $M_0$, the mass $M_1$ and the sum of squared volumes $M_2$,
# the one left out gets an error in each split, with a sign fixed by the chosen pair, and through it a kept
# moment can drift too ($M_2$, when number and $M_2$ are kept). On the paper's coarse grid, each size twice the
# one before, here carried so far that practically no mass leaves it, and from a start $n \propto v\,e^{-v/v_0}$, keeping number and mass over-predicts $M_2$
# 1.25 <!-- claim: k6_p01_M2_N0.074 -->-fold for a constant aggregation rate when 7.4 % of the particles are left, and
# 14.7 <!-- claim: k8_ratio_0039 -->-fold for a rate proportional to the summed volume when 3.9 % are left.
# Keeping mass and $M_2$ gives $M_2$ exactly for these two rates, and before gelation for a rate proportional to
# the product of the volumes, because the exact equation for $M_2$ then contains no other moment, provided that
# the starting moments match and no aggregate outgrows the grid. That the moments outside the pair suffer is the
# paper's own expectation (pp. 1314, 1316), and it reports two of the signs (p. 1325); the closed form of the
# error and the closure argument are derived here.**
#
# The paper argues from Figs. 8 and 9 that the choice of the two preserved properties decides the quality of
# the result, and calls its mass-and-$v^2$ results there "extremely accurate" (p. 1325). This page rebuilds
# the technique from the paper alone and measures what the choice buys. It also compares Eq. 42 at a grid
# ratio of 2 with the paper's reprint of Hounslow et al. (Eq. 15, R3) and measures the order of the
# numbers-and-mass error under refinement (R8).
#
# The class covered: pure aggregation and pure breakage on a geometric grid of pivots, with no growth
# and no nucleation term.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.31.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J2.4-kumar-ramkrishna-fixed-pivot"  # equals the page directory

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
# Imports. pymrm: checks.check_jacobian, checks.observed_orders and checks.find_roots (in model.py).
# numpy and scipy: the fixed-pivot equations (sparse assembly), solve_ivp (Radau), quad, special functions.
import contextlib
import io
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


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
# A population balance for aggregation and breakage tracks the number density $n(v,t)$ of particles of
# volume $v$. Its integral birth and death terms couple every size with every other, and a discretisation
# has to decide where a new particle that falls between two representative sizes goes. Kumar and
# Ramkrishna (1996) answer with the fixed pivot technique: the particle is split between the two
# neighbouring pivots in the proportions that keep two chosen properties of the distribution exact. For
# numbers and mass on a grid of ratio 2 the result is the equation set of Hounslow et al. (1988), which
# the paper reprints as its Eq. 15; the paper lets the reader choose two properties for the split via
# Eq. 21 and shows that the choice matters (pp. 1317, 1319, 1325).
#
# That the moments outside the pair suffer is the paper's own expectation. Of Eq. 15 it writes: "Since these
# equations cannot result in the correct discrete equation for other moments, it is to be expected that those
# moments and corresponding densities will not be predicted well" (p. 1314), and of discretization in general
# that "stressing accuracy on some properties [...] must necessarily relax on others" (p. 1316). The paper also
# reports two of the signs: $M_2$ over-predicted with numbers and mass, mass lost with numbers and $v^2$ (p. 1325).
# The closed form of the excess, which fixes its sign in every split (R2), and the closure argument (R7) are
# derived on this page; they were not found in the paper.
#
# The question here is what the exact preservation of two moments buys and what it gives up, measured
# against the paper's own claims at the states it prints. The page derives where the error goes per
# event, checks the reduction to Eq. 15, checks that the reprint of Batterham et al. (Eq. 14) keeps mass but not numbers, and solves the
# paper's constant, sum and product aggregation problems from its Eq. 44 start with all three pairs at
# selected states, and binary breakage with numbers and mass. The analytical references use the page's own
# closed forms. The analytical papers the paper cites (Scott 1968, Ziff and McGrady 1985, Ziff 1991) were
# outside this reproduction.
#
# Related pages: `J2.6` (Smoluchowski coagulation in closed form), `J2.7` (the numbers-and-mass fixed
# pivot on a steady drop-size balance), `J2.1` (Hulburt and Katz, moments of a population balance).

# %% [markdown]
# ## The published model
#
# **Continuous balance** (Eq. 1, p. 1311), pure aggregation with kernel $Q$ and pure breakage with
# frequency $\Gamma$ and daughter density $\beta$:
#
# $$\frac{\partial n}{\partial t} = \frac12\int_0^v n(v-v')n(v')Q(v-v',v')\,dv' - n(v)\int_0^\infty n(v')Q(v,v')\,dv'
#  - \Gamma(v)n(v) + \int_v^\infty \beta(v,v')\Gamma(v')n(v')\,dv'.$$
#
# **Two-pivot split** (Eq. 21, p. 1317). A new particle of volume $v \in [x_i, x_{i+1}]$ gives $a$ particles
# to $x_i$ and $b$ to $x_{i+1}$ with
# $a\,x_i^{\zeta} + b\,x_{i+1}^{\zeta} = v^{\zeta}$ and $a\,x_i^{\nu} + b\,x_{i+1}^{\nu} = v^{\nu}$.
# The page writes the pair $(\zeta,\nu)$ as (0,1) numbers and mass (Eq. 39), (1,2) mass and $v^2$, (0,2) numbers
# and $v^2$; the closed forms of $a$ and $b$ for the three pairs are in `model.weights`.
#
# **Aggregation** (Eq. 42, p. 1319), with $\eta$ the share of Eq. 21 that the aggregate $x_j + x_k$ gives to pivot $i$:
#
# $$\frac{dN_i}{dt} = \sum_{\substack{j\ge k\\ x_{i-1}\le x_j+x_k\le x_{i+1}}}\left(1-\tfrac12\delta_{jk}\right)\eta\,Q_{jk}N_jN_k
#   - N_i\sum_{k=1}^{M} Q_{ik}N_k .$$
#
# **Breakage** with numbers and mass kept (Eqs. 29 and 32, p. 1318):
# $dN_i/dt = \sum_{k\ge i} n_{ik}\Gamma_k N_k - \Gamma_i N_i$, with $n_{ik}$ the hat-function integrals of
# $\beta(v, x_k)$, and the paper notes that a pivot at $x_1 = 0$ gives the exact daughter count and daughter mass per breakage event (Eq. 33).
#
# **Moments of the discrete density** (Eq. 12, p. 1313):
# $dM_\mu/dt = -\tfrac12\sum_i\sum_j\left[x_i^\mu + x_j^\mu - (x_i+x_j)^\mu\right]Q_{ij}N_iN_j$; a scheme is
# "internally consistent" for $\mu$ when its own $\sum_i x_i^\mu\,dN_i/dt$ equals this.
#
# **Schemes the paper reprints** (p. 1314): Eq. 14 (Batterham et al. 1981) and Eq. 15 (Hounslow et
# al. 1988), both on a grid of ratio 2. Eq. 15 as printed ends with $-N_i\sum_{j=1}^{M}Q_{ij}N_j$.
#
# **Initial condition** for the aggregation tests (Eq. 44, p. 1320):
# $n(v,0) = (N_0/v_0)(v/v_0)\exp(-v/v_0)$, where $v_0$ is half the initial mean volume (Notation, p. 1332).
#
# | symbol | meaning | code |
# |---|---|---|
# | $x_i$, $s$ | pivots, grid ratio $x_{i+1}/x_i$ | `x`, `M.pivots`, `M.grid_for` |
# | $(\zeta,\nu)$ | preserved pair | `pair` = "01", "12", "02" |
# | $a$, $b$ | shares of Eq. 21 | `M.weights` |
# | $N_i$ | particles at pivot $i$ | `N` |
# | $Q_{jk}$ | kernel at the pivots | `M.kernel` |
# | $M_\mu$ | moment $\sum_i x_i^\mu N_i$ | `FixedPivotAggregation.moment` |
# | $\tau$, $T$ | dimensionless times of the sum and constant kernels | `STATES_SUM`, `STATES_CONST` |

# %% [markdown]
# ## Parameters and assumptions
#
# For the aggregation comparisons in Figs. 5-9 the paper writes the sum and product kernels without a
# prefactor (p. 1323), and the page found no value of $N_0$, $v_0$, the largest pivot,
# the time integrator or its tolerance in its text and captions. The plotted initial condition of Fig. 12(a) (sum kernel,
# p. 1330) could be read for $v_0$ (the volume at its maximum, by Eq. 44) and for $N_0$ (its height); the page
# did not read it and does not need it. Figs. 5-7 print times and the corresponding
# degrees of aggregation $N(t)/N(0)$. The page works in dimensionless form and places the
# printed states of Figs. 5-7 by their $N(t)/N(0)$ through the closed form of $M_0$:
#
# - CHOSEN: $v_0 = N_0 = Q_0 = 1$. Constant kernel $Q = 1$, $M_0 = 1/(1+T)$ with $T = Q_0N_0t/2$; sum kernel
#   $Q = v + v'$, $M_0 = e^{-\tau}$ with $\tau = Q_0M_1t$; product kernel $Q = vv'$, $M_0 = 1 - 2t$ (gel point
#   $t = 1/6$). Binary breakage $\beta = 2/v'$, $\Gamma = v^2$ from one particle of volume $l = 1$.
# - CHOSEN: geometric pivots $x = s^k$ anchored at $v_0$, the smallest at or below $10^{-3}v_0$ (the paper's
#   smallest particle is "2000 times smaller than the initial average particle size", p. 1320, and the
#   initial mean volume is $2v_0$). The largest pivot is $2^{44}$ for the main sum-kernel grid at $s = 2$ (the scan of
#   Result R6 shows why). Other aggregation cutoffs are rounded up to a pivot from their targets. The targets
#   are $10^8$ for the finer sum-kernel grids and the main product-kernel grid, $10^{13}$ for the coarser
#   sum-kernel ladder levels, $10^7$ for the main constant-kernel grids and $10^5$ for the constant-kernel
#   ladder. Breakage: a zero pivot (Eq. 33) and pivots down to $10^{-5}$.
# - CHOSEN edge rule: an aggregate beyond the largest pivot has a loss term and no birth term, which is Eq. 42
#   as printed (the paper gives no rule); the mass that leaves is printed wherever it matters.
# - CHOSEN initial condition: Eq. 44 put onto the pivots with the pair's own weights; the part below the
#   smallest pivot is dropped (its size is printed in the Validation).
# - CHOSEN time integration: scipy `solve_ivp` with Radau, rtol $10^{-10}$, atol$_i = \min(10^{-12}, 10^{-4}/x_i^2)$,
#   and the analytic Jacobian of Eq. 42.
# - CHOSEN verdict bands, fixed before the run: K8 "nearly an order of magnitude" as a factor in $[5, 10)$; K11
#   "accurate" as an error below 5 %; K7 agreement with a digitised symbol within 2 %; K13 "within 6 %".

# %%
C0 = M.Config()
print("printed states (kernel: (t, N/N0) pairs):", {k: p for k, p in C0.printed})
print(f"Fig. 9 end: tau = {M.STATES_SUM[2][1]} (t = 90 at Q0 M1 = 0.05); "
      f"Fig. 8 matched M2/M2(0) columns: {M.G_FIG8}")
print(f"Radau rtol {C0.rtol:g}; largest sum-kernel pivot 2^{C0.xm_sum}; fine grids s = {C0.s_fine}")

# %% [markdown]
# ## The data
#
# The paper has no tables; its results are figures. The page uses three datasets, each with a provenance
# sidecar: the printed $(t, N(t)/N(0))$ states of Figs. 3(b), 5, 6 and 7 (transcribed as printed, tier 2);
# three late symbol columns of Fig. 8 (the final one, on the right frame of the figure, is not digitised) and the symbol columns of Fig. 9, DIGITISED (tier 4, readings of
# model output, never data); and the independent check values of a second route. No experimental data
# enter the page. The Fig. 9 + marker (the legend of Fig. 9, p. 1326, assigns it to preservation of mass and $v^2$) at the last column was converted
# from the pixel position the digitiser recorded, with the same calibration.

# %%
STATES = load_data("kumar-1996-printed-states.csv", page=PAGE, dtype=str)
F8 = load_data("kumar-1996-fig8-late.csv", page=PAGE)
F9 = load_data("kumar-1996-fig9.csv", page=PAGE)
for f in ("kumar-1996-printed-states.csv", "kumar-1996-fig8-late.csv", "kumar-1996-fig9.csv",
          "check_values.csv"):
    print(cite_data(load_meta(f, page=PAGE)))
print(STATES.to_string(index=False))
# the printed states drive the configuration; the table and the Config must agree
_cfg_states = {(k, float(t), r) for k, p in C0.printed for t, r in p}
_csv_states = {(k, float(t), r) for k, t, r in zip(STATES.kernel, STATES.t, STATES.N_over_N0)
               if k != "binary breakage"}
assert _cfg_states == _csv_states, (_cfg_states ^ _csv_states)


def fig8_ratios(df):
    """Diamond/line and square/line at each Fig. 8 column (calibration-free in time)."""
    out = {}
    for ser in ("diamond", "square"):
        out[ser] = np.array([df[(df.series == ser) & (df.x_px == x)].M2.iloc[0]
                             / df[(df.series == "analytic_line") & (df.x_px == x)].M2.iloc[0]
                             for x in sorted(set(df.x_px))])
    return out


R8 = fig8_ratios(F8)
DATA = {"fig8_diamond": R8["diamond"], "fig8_square": R8["square"]}
_last = F9[np.isclose(F9.x_px, F9.x_px.max(), atol=3)]
plus = float(_last[_last.series == "plus_marker"].M2.iloc[0])
F9R = {"diamond": float(_last[_last.series == "diamond"].M2.iloc[0]) / plus,
       "square": float(_last[_last.series == "square"].M2.iloc[0]) / plus,
       "tau_plus": 0.5 * np.log(plus)}
_d9 = F9[F9.series == "diamond"].sort_values("t")
_s9 = F9[F9.series == "square"].sort_values("t")
DATA.update(fig9_t_diamond=np.round(_d9.t.values / 5) * 5, fig9_m2_diamond=_d9.M2.values,   # CHOSEN: nominal t, the
            fig9_t_square=np.round(_s9.t.values / 5) * 5, fig9_m2_square=_s9.M2.values,    # nearest multiple of 5
            fig9_plus=plus)
print("Fig. 8 read ratios, diamond/line:", np.round(R8["diamond"], 3), " square/line:", np.round(R8["square"], 3))
print(f"Fig. 9 last column, read: diamond/+ {F9R['diamond']:.3g}, square/+ {F9R['square']:.3g}, "
      f"+ marker M2/M2(0) {plus:.4g}, tau = ln(M2/M2(0))/2 = {F9R['tau_plus']:.3g}")

# %% [markdown]
# ## PyMRM implementation
#
# pymrm has no population-balance operator and no time integrator, so its role on this page is small and
# stated plainly. The discretisation is numpy: `model.FixedPivotAggregation` lists every pair $j \ge k$ once,
# finds the two pivots around $x_j + x_k$, and assembles a sparse matrix that maps the pair rates
# $(1-\delta_{jk}/2)Q_{jk}N_jN_k$ onto the pivots with the Eq. 21 weights of the chosen pair; the death term
# is a dense product. Its analytic Jacobian is the same matrix differentiated pair by pair. Time integration
# is scipy's `solve_ivp` (Radau) with that Jacobian; `model.FixedPivotBreakage` is the linear system of
# Eqs. 29 and 32 with the closed-form hat integrals of $\beta = 2/x_k$. pymrm supplies three checks:
# `checks.check_jacobian` (the analytic Jacobian against central differences), `checks.observed_orders`
# (self-convergence orders of the nested ladders) and `checks.find_roots` (the ratio-10 crossing on the
# dense output and the grid ratio at which the K11 verdict flips).
#
# Every study is a function of one `Config`, so a break-table row is one call with one changed argument.
# The cell below runs all of them once and asserts the page's functions against the independent check
# table before any claim is registered.

# %%
_t = time.time()
M.clear_cache()
B, CV = M.run(C0, data=DATA, times=TIMES)
with contextlib.redirect_stdout(io.StringIO()):   # its worst deviation differs across BLAS kernels
    CHECK = assert_check_values(CV, page=PAGE)
print(f"{len(CHECK)} check values reproduced, each within its rtol (here study times "
      + ", ".join(f"{k} {v:.1f} s" for k, v in TIMES.items()) + ")")

# %% [markdown]
# ## Results
#
# ### R0. One time scale per kernel fits the printed states
#
# Each of Figs. 5-7 prints two $(t, N(t)/N(0))$ pairs. With half a unit of the last printed digit on each
# $N(t)/N(0)$ (and the times as printed), each pair gives an interval for the kernel's time scale $c$; the
# two intervals of a kernel must overlap if one time scale is to fit both.

# %%
K1 = {k: (B[f"k1_{k}_lo"], B[f"k1_{k}_hi"], B[f"k1_{k}_width"]) for k in ("const", "sum", "prod")}
for k, (lo, hi, w) in K1.items():
    print(f"{k:6s} overlap [{lo:.5g}, {hi:.5g}]  relative width {w:.3g}")
say("The two printed pairs of each kernel admit one time scale: the overlaps are non-empty for "
    "<<n:d>> of 3 kernels (smallest relative width <<w:.2g>>). The round values 2.5 (constant, $Q_0N_0$), "
    "0.05 (sum, $Q_0M_1$) and 0.0025 (product, $Q_0N_0v_0^2$) lie inside. The page places the printed "
    "aggregation states by their $N(t)/N(0)$ and uses the round sum-kernel scale for the chosen Fig. 9 end.", n=int(np.sum(B["k1_widths"] > 0)), w=B["k1_widths"].min())

# %% [markdown]
# ### R1, R2. An in-range split keeps two of $M_0$, $M_1$ and $M_2$ by construction, with a fixed error sign for the remaining moment
#
# Eq. 21 makes $a\,x_i^\mu + b\,x_{i+1}^\mu = v^\mu$ for the two preserved exponents, so by Eq. 21 the
# discrete rates of the two preserved moments agree event by event with Eq. 12 whenever the aggregate lands
# within the pivot range. For the remaining moment the page derives the excess per event ($v \in [x_i, x_{i+1}]$):
#
# - (0,1): $a x_i^2 + b x_{i+1}^2 - v^2 = (v - x_i)(x_{i+1} - v) \ge 0$: the $v^2$ excess is nonnegative;
# - (0,2): $a x_i + b x_{i+1} - v = -(v - x_i)(x_{i+1} - v)/(x_i + x_{i+1}) \le 0$: the mass excess is nonpositive;
# - (1,2): $a + b - 1 = (v - x_i)(x_{i+1} - v)/(x_i x_{i+1}) \ge 0$: the number excess is nonnegative.
#
# Each is of order $(\ln s)^2$ relative to $v^2$, $v$ and 1. Relative to what the event adds to $M_2$, $2x_jx_k$, the
# (0,1) excess is larger when the partners are unequal: for $x_k < (s-1)x_j$ on a geometric grid it is
# $\tfrac12\left[(s-1) - x_k/x_j\right]$, first order in $s - 1$. These are the page's derivations, checked below
# against the weights themselves.

# %%
say("Identity check of Eq. 21 against Eq. 12 (three kernels, all <<np:d>> pairs of `model.PAIRS`, two grids, a state with no "
    "aggregate past the last pivot): worst relative defect below 1e-13 (here <<d:.1e>>). The closed forms of "
    "the excess against the weights over <<n:d>> sampled events: worst gap below 1e-13 (here <<g:.1e>>) "
    "relative to $v^\\mu$; the sign "
    "holds for <<ns:d>> of <<n:d>>. One event, $v = 5$ in $[4, 8]$: excess <<e1:g>> ($v^2$, pair (0,1)), "
    "<<e2:g>> (mass, (0,2)), <<e3:g>> (numbers, (1,2)).",
    d=B["k2_identity"], np=len(M.PAIRS), n=B["k3_n_events"], g=B["k3_formula_gap"], ns=B["k3_n_sign"],
    e1=B["k3_e01"], e2=B["k3_e02"], e3=B["k3_e12"])

# %% [markdown]
# ### R3. For numbers and mass, Eq. 42 on a grid of ratio 2 is Eq. 15 once its last sum is corrected
#
# The paper says that for $x_{i+1} = 2x_i$ and numbers and mass "the set of equations (42) reduces exactly
# to that given by Hounslow et al. (1988)" (p. 1319), and of Eq. 15 that it "is now internally consistent
# with regard to mass and total numbers" (p. 1314). Eq. 15 as printed ends with a sum from $j = 1$ to $M$.
# The page compares both readings with Eq. 42 on the state $x_i = 2^i$, $i = 0..15$, $N_i = 2^{-i}$ ($N_i = 0$
# for $i \ge 12$, so that no aggregate passes the last pivot), and evaluates Eq. 14 on the same state. The
# paper says of Eq. 14: "These equations conserve total mass (internal consistency with regard to first
# moment), but fail to yield the correct discrete equation for total numbers or any other moment [eq. (12)]."
# (p. 1314).

# %%
rows = []
for k, lab in (("const", "constant"), ("sum", "sum"), ("prod", "product")):
    rows.append((lab, B[f"k4_gap_{k}"], B[f"k4_dM1_{k}"], B[f"k5_dM0_gap_{k}"],
                 B[f"b2_fp_dM2_{k}"] / B[f"b2_eq12_dM2_{k}"]))
print(f"{'kernel':9s} {'Eq.15 printed: max gap':>22s} {'dM1/dt':>12s} {'Eq.14 dM0 gap':>14s} {'Eq.42 dM2 / Eq.12':>18s}")
for r in rows:
    print(f"{r[0]:9s} {r[1]:22.4g} {r[2]:12.6g} {r[3]:14.3g} {r[4]:18.4g}")
say("With numbers and mass kept and the last sum of Eq. 15 starting at $j = i$, Eq. 15 equals Eq. 42 at $s = 2$ for all three "
    "kernels (largest gap below 1e-13 of the largest rate, here <<gi:.1e>>). As printed ($j = 1$) it departs by at least "
    "<<gp:.3f>> of the largest rate and loses mass for all three tested kernels (the smallest $|dM_1/dt|$ is "
    "<<d1:.4g>>), against the paper's own statement that the set is consistent for mass "
    "and numbers. The page reads this as a misprint of the summation limit. Eq. 14 conserves mass (worst "
    "relative rate below 1e-13, here <<m14:.1e>>) and misses Eq. 12 for numbers by <<g14:.3g>> to <<g14b:.3g>>, as the paper "
    "says. The last column shows the per-event excess of R2 at work. The (0,1) rate of $M_2$ exceeds Eq. 12 for "
    "all three kernels on this test state.",
    gi=B["k4_eq15i_gap"], gp=B["k4_printed_gap_min"], d1=B["k4_printed_dM1_min"], m14=B["k5_eq14_dM1"],
    g14=B["k5_dM0_gap_min"], g14b=max(B[f"k5_dM0_gap_{k}"] for k in ("const", "sum", "prod")))

# %% [markdown]
# ### R4. Constant kernel on the coarse grid, at the Fig. 5 states
#
# Ratios to the closed form (the page's derivation) at $N/N_0 = 0.074$ and $8\times10^{-4}$. The paper's words
# for Fig. 8 are that the pairs with $v^2$ and numbers "result in loss of mass from the system" and that the
# results for mass and $v^2$ "are the best among the three combinations considered here, and are extremely
# accurate" (p. 1325).

# %%
print(f"{'pair':5s} {'state':7s} {'M0/M0,ex':>10s} {'M1/M1,ex':>10s} {'M2/M2,ex':>10s}")
for pair in ("01", "12", "02"):
    for lab, _ in M.STATES_CONST:
        print(f"({pair[0]},{pair[1]}) {lab:7s} " + " ".join(f"{B[f'k6_p{pair}_M{k}_{lab}']:10.6g}" for k in range(3)))
say("Numbers and mass over-predict $M_2$ by the factors <<a:.4f>> and <<b:.4f>>; numbers and $v^2$ keep "
    "<<c:.3f>> and <<d:.3f>> of the mass and <<e:.3f>> and <<f:.3f>> of $M_2$; mass and $v^2$ give $M_2$ to "
    "below 1e-8 (here <<g:.1e>>), which is the closure identity of R7 (its $M_0$ is <<h:.4f>> and <<i:.4f>> of the exact). The "
    "moments identified in R7 for their exact evolution in the absence of cutoff losses and with matching "
    "initial moments deviate by less than 1e-6 (here <<x:.1e>>).",
    a=B["k6_p01_M2_N0.074"], b=B["k6_p01_M2_N8e-4"], c=B["k6_p02_M1_N0.074"], d=B["k6_p02_M1_N8e-4"],
    e=B["k6_p02_M2_N0.074"], f=B["k6_p02_M2_N8e-4"], g=B["k6_p12_M2_dev"], h=B["k6_p12_M0_N0.074"],
    i=B["k6_p12_M0_N8e-4"], x=B["k6_exact_dev"])

# %% [markdown]
# **Fig. 8.** The figure's initial condition and time scale are not printed. The page compares, at
# three late symbol columns ($M_2/M_2(0)$ of the line as in the table below; the fourth and final one, on the right
# frame of the figure, is not used), the ratio symbol/line read from the figure with its own ratio at the same
# $M_2/M_2(0)$ of the line, under three readings of the initial condition, none of them called the paper's:
# Eq. 44 with each pair's own projection and $M_2$ against the exact $M_2$ (CHOSEN, as in R5); a
# monodisperse start; and H, one initial array for every pair (the (0,1) projection of Eq. 44) with each
# pair's $M_2$ against that array's own $M_2(0)$, which the line then reaches at $t = (G-1)M_2(0)/M_1^2$.

# %%
print(f"{'column M2/M2(0)':>16s} {'read diamond':>13s} {'Eq.44 (0,1)':>12s} {'mono (0,1)':>11s} {'H (0,1)':>9s} "
      f"{'read square':>12s} {'Eq.44 (0,2)':>12s} {'mono (0,2)':>11s} {'H (0,2)':>9s}")
for n, g in enumerate(M.G_FIG8):
    print(f"{g:16g} {R8['diamond'][n]:13.4f} {B['k7_eq44_p01'][n]:12.4f} {B['k7_mono_p01'][n]:11.4f} "
          f"{B['k7_h_p01'][n]:9.4f} {R8['square'][n]:12.4f} {B['k7_eq44_p02'][n]:12.4f} "
          f"{B['k7_mono_p02'][n]:11.4f} {B['k7_h_p02'][n]:9.4f}")
say("Signed deviation of the page from the reads, page / read - 1, over the three columns (CHOSEN 2 % for the "
    "diamonds, about two pixels).\n\n"
    "| reading | diamonds (numbers and mass) | squares (numbers and $v^2$) |\n|---|---|---|\n"
    "| Eq. 44, own projection (CHOSEN) | <<a0:+.2%>> to <<a1:+.2%>> | <<b0:+.2%>> to <<b1:+.2%>> |\n"
    "| monodisperse | <<c0:+.2%>> to <<c1:+.2%>> | <<d0:+.2%>> to <<d1:+.2%>> |\n"
    "| H, one (0,1) array | <<e0:+.2%>> to <<e1:+.2%>> | <<f0:+.2%>> to <<f1:+.2%>> |\n\n"
    "The largest absolute diamond deviation is <<g1:.2%>> (Eq. 44), <<g2:.2%>> (monodisperse) and <<g3:.2%>> "
    "(H), against the CHOSEN 2 %. The smallest absolute deviation of the squares is <<s1:.2%>> (Eq. 44), "
    "<<s2:.2%>> (monodisperse) and <<s3:.2%>> (H). The page names no cause and calls no reading the "
    "paper's.",
    a0=B["k7_eq44_diamond_dev_lo"], a1=B["k7_eq44_diamond_dev_hi"], b0=B["k7_eq44_square_dev_lo"],
    b1=B["k7_eq44_square_dev_hi"], c0=B["k7_mono_diamond_dev_lo"], c1=B["k7_mono_diamond_dev_hi"],
    d0=B["k7_mono_square_dev_lo"], d1=B["k7_mono_square_dev_hi"], e0=B["k7_h_diamond_dev_lo"],
    e1=B["k7_h_diamond_dev_hi"], f0=B["k7_h_square_dev_lo"], f1=B["k7_h_square_dev_hi"],
    g1=B["k7_eq44_diamond_dev"], g2=B["k7_mono_diamond_dev"],
    g3=max(abs(B["k7_h_diamond_dev_lo"]), abs(B["k7_h_diamond_dev_hi"])),
    s1=B["k7_eq44_square_absdev_min"], s2=B["k7_mono_square_absdev_min"], s3=B["k7_h_square_absdev_min"])

# %% [markdown]
# ### R5. Sum kernel on the coarse grid, at the Fig. 6 states and the end of Fig. 9
#
# The paper on Fig. 9: "the preservation of numbers and mass results in more than an order of magnitude
# overprediction for the second moment", "the preservation of numbers and property $v^2$ results in nearly
# an order of magnitude underprediction", and the results for mass and $v^2$ "with the same coarse grid,
# $s = 2$, are once again extremely accurate" (p. 1325). The paper gives no state for these statements; its
# phrase "at $N(t)/N(0) = 0.039$ itself" (p. 1323) is about the number density at large sizes in Fig. 6. The end
# of Fig. 9 is read as $t = 90$, $\tau = 4.5$ (R0 and The
# data).

# %%
print(f"{'pair':5s} {'state':7s} {'M0/M0,ex':>10s} {'M1/M1,ex':>10s} {'M2/M2,ex':>10s}")
for pair in ("01", "12", "02"):
    for lab, _ in M.STATES_SUM:
        print(f"({pair[0]},{pair[1]}) {lab:7s} {B[f'c2_p{pair}_M0r_{lab}']:10.6g} "
              f"{B[f'c2_p{pair}_M1_{lab}']:10.6g} {B[f'c2_p{pair}_M2r_{lab}']:10.6g}")
say("At $N/N_0 = 0.039$ (CHOSEN as the state for the statement, which names none) numbers and mass "
    "over-predict $M_2$ <<r:.2f>>-fold (CHOSEN threshold 10 for "
    "\"more than an order of magnitude\", margin <<rm:.2f>>). The dense-output search from the first Fig. 6 "
    "state to the chosen end finds a ratio-10 crossing at "
    "$\\tau$ = <<tc:.4f>> ($N/N_0$ = <<nc:.4f>>). At the end of Fig. 9 numbers "
    "and mass give <<e:.2f>>-fold, and numbers and $v^2$ under-predict by a factor <<f:.3f>>, inside the "
    "CHOSEN band $[5, 10)$ for \"nearly an order of magnitude\" (margins <<f5:.2f>> and <<f10:.2f>>). Mass "
    "and $v^2$ give $M_2$ to below 1e-8 (here <<p:.1e>>) at all three states: the closure identity of R7, not a measured "
    "accuracy.",
    r=B["k8_ratio_0039"], rm=B["k8_ratio_0039"] - 10, tc=B["k8_tau_cross"], nc=B["k8_N_cross"],
    e=B["c2_p01_M2r_tau4.5"], f=B["k8_factor_end"], f5=B["k8_factor_end"] - 5, f10=10 - B["k8_factor_end"],
    p=B["k8_p12_dev"])

# %%
say("**The initial excess and the state's rounding.** The CHOSEN projection of Eq. 44 (for each pair its own "
    "weights) is itself not exact in the moment the pair does not keep: at $t = 0$ it carries $M_2$ at "
    "<<a:.4f>> of Eq. 44 for the (0,1) pair, $M_0$ at <<b:.4f>> for (1,2) and the mass at <<c:.4f>> for (0,2). "
    "The (0,1) ratio of <<r:.2f>> at $N/N_0 = 0.039$ is against the exact $M_2$. Against the exact growth "
    "curve normalised to the projected $M_2(0)$ it is <<rp:.2f>>, so <<r:.2f>> is approximately <<a:.4f>> "
    "times <<rp:.2f>>. $N/N_0 = 0.039$ is printed to two "
    "significant digits: at its half-unit corners $N/N_0 = <<n1:.4f>>$ and <<n2:.4f>> the (0,1) ratio is <<h1:.2f>> and "
    "<<h2:.2f>> (margin above the CHOSEN 10: <<hm:.2f>>). The product kernel at the corners <<m1:.3f>> and <<m2:.3f>> of the "
    "printed 0.75 loses <<l1:.3%>> and <<l2:.3%>> of the mass (cutoff target $10^6$; smallest over both "
    "targets $10^6$ and $10^{10}$ <<lm:.3%>> against the CHOSEN threshold 0.1 %, which is met). The mass "
    "losses at the two pivots differ by up to <<lc:.2%>> at the corners, which exceeds the CHOSEN 1 % bound "
    "met at the printed 0.75 (<<lp:.2%>>).",
    a=B["ic_m2_ratio_01"], b=B["ic_m0_ratio_12"], c=B["ic_m1_ratio_02"], r=B["k8_ratio_0039"],
    rp=B["k8_ratio_vs_proj"], h1=B["k8_corner_ratio_hiN"], h2=B["k8_corner_ratio_loN"],
    hm=B["k8_corner_ratio_min"] - 10, n1=B["k8_corner_N_hi"], n2=B["k8_corner_N_lo"],
    m1=B["k12_corner_N_hi"], m2=B["k12_corner_N_lo"], l1=B["k12_corner_loss_hiN"], l2=B["k12_corner_loss_loN"],
    lm=B["k12_corner_loss_min"], lc=B["k12_corner_change_max"],
    lp=B["k12_loss_change"])

# %%
tt = tuple(np.linspace(0.0, 2.25, 91)[1:])
xs = M.grid_for(1e-3, 2.0 ** 44, top="ceil")
fig, ax = plt.subplots(figsize=(6.4, 4))
for pair, sty in (("01", "-"), ("12", "--"), ("02", ":")):
    agg, sol = M._agg_solve(xs, "sum", pair, M.project_eq44(xs, pair), tt, C0)
    tau = 2 * np.array(tt)
    ax.semilogy(tau, agg.moment(sol.y, 2) / (6 * np.exp(2 * tau)), sty, label=f"({pair[0]},{pair[1]})")
r9 = F9[F9.series.isin(["diamond", "square"])]
tau9 = 0.05 * r9.t
ax.semilogy(tau9, r9.M2 / np.exp(2 * tau9), "kd", ms=4, mfc="none",
            label="Fig. 9 read, against $e^{2\\tau}$ at $c = 0.05$")
ax.axhline(10, color="grey", lw=0.8)
ax.set_xlabel(r"$\tau = Q_0 M_1 t$")
ax.set_ylabel(r"$M_2 / M_{2,\mathrm{exact}}$")
ax.set_title("Sum kernel, s = 2, Eq. 44 start")
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# The digitised Fig. 9 symbols give orientation in this plot (their time and normalisation are readings).
# R6 uses their read values for the symbol comparisons.
#
# ### R6. The end of Fig. 9 depends on the largest pivot
#
# The (0,1) sum-kernel tail reaches far: an aggregate beyond the largest pivot leaves the system (the
# CHOSEN edge rule), and with it part of the over-assigned $M_2$.

# %%
print(f"{'x_M':>6s} {'M2/M2,ex (0,1)':>15s} {'mass lost':>10s}")
for e, m2, m1 in B["k9_scan"]:
    print(f"{'2^' + str(e):>6s} {m2:15.5g} {1 - m1:10.3g}")
say("From $2^{36}$ to $2^{44}$ the value changes by <<c:.2%>> (CHOSEN convergence threshold 0.5 %); at "
    "$2^{23}$ it is <<a:.4g>> with <<l:.1%>> of the mass gone. At the same state, the $M_2$ ratio for numbers and $v^2$ is nearly unchanged between the two tested "
    "cutoffs (<<q26:.4f>> at $2^{26}$, <<q36:.4f>> at $2^{36}$). The paper does not "
    "print its largest pivot.",
    c=B["k9_change"], a=B["k9_M2r_23"], l=B["k9_leak_23"], q26=B["k9_p02_M2r_26"], q36=B["k9_p02_M2r_36"])

# %% [markdown]
# **Fig. 9 under three readings of the initial condition, and the end time.** The last symbol column is read
# as $t = 90$ (CHOSEN: $\tau = 4.5$ at the time scale 0.05 of Fig. 6; the symbols and the + marker give
# $\tau = 4.48$, so the end time is itself a reading). The other columns, $t = 10$ to 80 (the digitised $t$
# rounded to the nearest 5, CHOSEN), are read against the line $e^{2\tau}$ at $\tau = 0.05\,t$; the last
# column is read against the + marker. The three readings are those of Fig. 8: Eq. 44 with each pair's own
# projection (CHOSEN), a monodisperse start, and H (the (0,1) projection for every pair, $M_2$ against its own
# $M_2(0)$). None is called the paper's.

# %%
def devs(tag, ser):
    """Signed deviations page / read - 1 of the columns before the last, and of the last (Fig. 9)."""
    k = f"fig9_{tag}_{ser}_dev_"
    return f"{B[k + 'lo']:+.1%} to {B[k + 'hi']:+.1%}", f"{B[k + 'last']:+.1%}"


_tab = ["| reading | diamonds t = 10 to 80, $x_M = 2^{44}$ | last | diamonds t = 10 to 80, $x_M = 2^{26}$ | last "
        "| squares t = 30 to 80, $x_M = 2^{44}$ | last |", "|---|---|---|---|---|---|---|"]
for _lab, _tag in (("Eq. 44, own projection (CHOSEN)", "eq44"), ("monodisperse", "mono"), ("H, one (0,1) array", "h")):
    _tab.append(f"| {_lab} | " + " | ".join(devs(_tag + "xM", "diamond") + devs(_tag + "x26", "diamond")
                                             + devs(_tag + "xM", "square")) + " |")
display(Markdown("Signed deviation of the page from the reads, page / read - 1 (the last column against "
                 f"the + marker: read diamond {F9R['diamond']:.3g}, read square {F9R['square']:.3g}).\n\n"
                 + "\n".join(_tab)))
_nb = sum(1 for e, h in B["k9_H_scan"][:-1] if h < F9R["diamond"])
say("Under the CHOSEN reading the (0,1) diamonds lie <<a0:+.1%>> to <<a1:+.1%>> from the reads at $t = 10$ to 80 "
    "($x_M = 2^{26}$) and <<b0:+.1%>> to <<b1:+.1%>> ($2^{44}$), so the page states no bracket of the largest pivot "
    "for that reading. Under H the diamonds at $t = 10$ to 80 lie <<h0:+.1%>> to <<h1:+.1%>> from the reads "
    "($x_M = 2^{26}$), and the last column is <<g25:.2f>> ($2^{25}$), <<g26:.2f>> ($2^{26}$) and <<g27:.2f>> "
    "($2^{27}$) against the read <<rd:.3g>>: under H the read lies between $2^{<<lo:d>>}$ and $2^{<<hi:d>>}$, a "
    "reading of the page's scan and not the paper's grid. Under the monodisperse start the last column is "
    "<<m44:.3g>> ($2^{44}$) and <<m26:.3g>> ($2^{26}$) for numbers and mass and <<q:.3g>> for numbers and $v^2$, "
    "against the read square <<rs:.3g>> (Eq. 44 start: <<qe:.4f>>).",
    a0=B["fig9_eq44x26_diamond_dev_lo"], a1=B["fig9_eq44x26_diamond_dev_hi"], b0=B["fig9_eq44xM_diamond_dev_lo"],
    b1=B["fig9_eq44xM_diamond_dev_hi"], h0=B["fig9_hx26_diamond_dev_lo"], h1=B["fig9_hx26_diamond_dev_hi"],
    g25=B["k9_H_25"], g26=B["k9_H_26"], g27=B["k9_H_27"], rd=F9R["diamond"], lo=B["k9_H_scan"][_nb - 1][0],
    hi=B["k9_H_scan"][_nb][0], m44=B["fig9_mono_p01_44"], m26=B["fig9_mono_p01_26"], q=B["fig9_mono_p02_44"],
    rs=F9R["square"], qe=B["c2_p02_M2r_tau4.5"])
say("**The end time.** The (0,1) over-prediction at the end of Fig. 9 is <<e:.2f>>-fold at $\\tau = 4.5$ (CHOSEN, "
    "$t = 90$ at 0.05). On the time scale of the first printed Fig. 6 state the same end time $t = <<t:g>>$ is "
    "$\\tau$ = <<ta:.3f>>, where it is <<ea:.2f>>-fold (<<d:+.1%>>): the end time is a reading, and the digits "
    "printed for the CHOSEN value are not more certain than that spread.",
    e=B["k9_M2r_top"], t=C0.fig9_t_end, ta=B["k9_tau_alt"], ea=B["k9_M2r_tau_alt"],
    d=B["k9_M2r_tau_alt"] / B["k9_M2r_top"] - 1)

# %% [markdown]
# ### R7. The closure that makes (1,2) exact
#
# For $Q = 1$, $v + v'$ and $vv'$ the exact rate of $M_2$ is $Q_0M_1^2$, $2Q_0M_1M_2$ and $Q_0M_2^2$: it closes in
# $M_1$ and $M_2$. When all aggregation births are represented and the starting moments match, a pair that keeps the
# rates of $M_1$ and $M_2$ exact per event (Eq. 12 for $\mu = 1, 2$) reproduces $M_2(t)$ for all three kernels
# while their moments are finite, and for the product kernel it suffices to keep the $M_2$ rate and match its
# starting value. Closure accounts for the page's (1,2) agreement, with the numerical deviations reported in
# R4 and R5. The paper calls its (1,2) results in Figs. 8 and 9 "extremely accurate" (p. 1325).
#
# ### R8. Refinement on nested grids
#
# The grids are $s = 2^{1/q}$.
#
# The order is measured two ways: against the exact (closed-form) reference, $p = \log_2(e_q/e_{2q})$, and as
# a self-convergence order from three levels (`checks.observed_orders`), which needs no reference. The bands
# of K10 apply to the first, between $q = 8$ and $q = 16$ (CHOSEN; the plan's stop rule for a run over three
# minutes: the bands apply to the order between $q = 8$ and 16). The orders between $q = 4$ and 8 and the
# self-convergence orders from $(4, 8, 16)$ are reported without a verdict. The error table lists $q = 1$ to 16;
# the companion bound below refers to the same ladder.

# %%
print(f"{'q':>3s} " + " ".join(f"{lab:>12s}" for lab, _ in M.STATES_SUM) + f" {'const N0.074':>13s}")
for n, q in enumerate(C0.ladder_q):
    c = f"{B['k10_const_errs'][n]:13.4g}" if n < 4 else ""
    print(f"{q:3d} " + " ".join(f"{B[f'k10_sum_errs_{lab}'][n]:12.4g}" for lab, _ in M.STATES_SUM) + " " + c)
_L = [lab for lab, _ in M.STATES_SUM]
say("Order against the exact reference, $q = 8 \\to 16$: <<a:.3f>> ($N/N_0 = 0.37$, band [1.9, 2.1]), "
    "<<b:.3f>> (0.039, band [1.70, 1.82]), <<c:.3f>> ($\\tau = 4.5$, band [1.62, 1.75]); constant kernel "
    "$q = 4 \\to 8$: <<d:.3f>> (band [1.9, 2.1]). Orders against the exact reference "
    "at the three sum-kernel states are $q = 4 \\to 8$ <<o48a:.3f>>, <<o48b:.3f>>, <<o48c:.3f>> and $q = 8 \\to 16$ "
    "<<o816a:.3f>>, <<o816b:.3f>>, <<o816c:.3f>>. The $q = 4 \\to 8$ orders and the self-convergence orders "
    "from $(4, 8, 16)$ are reported without a verdict; the latter are <<e:.3f>>, <<f:.3f>>, <<g:.3f>>. At "
    "$\\tau = 4.5$ the order against the exact reference falls over $q = 4 \\to 8 \\to 16$ (<<o48c:.3f>>, "
    "<<o816c:.3f>>). For the sum kernel with numbers and mass, the measured $q = 8 \\to 16$ order against the "
    "exact reference is near two at the first sampled state and lower at the later sampled states; the page does not say "
    "why. The errors at $q = 16$ exceed the change in the $q = 8$ error on tightening the integration "
    "tolerances (rtol $10^{-12}$, atol/100) at least <<h:.1e>>-fold.",
    a=B["k10_sum_order_N0.37"], b=B["k10_sum_order_N0.039"], c=B["k10_sum_order_tau4.5"],
    d=B["k10_const_order"], e=B["k10_sum_self_N0.37"], f=B["k10_sum_self_N0.039"],
    g=B["k10_sum_self_tau4.5"], h=B["k10_companion_min"],
    **{f"o48{k}": B[f"k10_sum_order4_8_{l}"] for k, l in zip("abc", _L)},
    **{f"o816{k}": B[f"k10_sum_order8_16_{l}"] for k, l in zip("abc", _L)})

# %%
fig, ax = plt.subplots(figsize=(6.4, 4))
qs = np.array(C0.ladder_q)
for lab, _ in M.STATES_SUM:
    ax.loglog(np.log(2) / qs, B[f"k10_sum_errs_{lab}"], "o-", label=f"sum, {lab}")
ax.loglog(np.log(2) / qs[:4], B["k10_const_errs"], "s--", label="constant, N0.074")
h = np.log(2) / qs
ax.loglog(h, 0.5 * h ** 2, "k:", lw=0.8, label="slope 2")
ax.set_xlabel(r"$\ln s$")
ax.set_ylabel(r"$M_2/M_{2,\mathrm{exact}} - 1$, numbers and mass")
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# ### R9. How fine a grid numbers and mass need at the end of Fig. 9
#
# The paper: a numbers-and-mass technique "can possibly predict such accurate results, but only with an
# extremely fine grid (s = 1.05), if allowed" (p. 1325).

# %%
for s_, e_ in zip(C0.s_fine, B["k11_err"]):
    print(f"s = {s_:<5g} M2 error {e_:8.4g}")
say("At $s = 1.05$ the numbers-and-mass error of $M_2$ at the end of Fig. 9 is <<e:.2%>>, inside the CHOSEN "
    "5 % (margin <<m:.2%>>); a bracketed search with `find_roots` on [1.05, 1.1] returns <<nr:d>> "
    "crossing at $s$ = <<f:.4f>>. In this run, the paper's suggested ratio $s = 1.05$ meets the CHOSEN 5 % "
    "band at the chosen Fig. 9 end.",
    e=B["k11_err_last"], m=0.05 - B["k11_err_last"], f=B["k11_flip_s"], nr=B["k11_n_roots"])

# %% [markdown]
# **The paper's own explanation and cures.** A uniformly fine grid is not the paper's only remedy. Section 4.4
# (pp. 1327-1328) locates the over-prediction where the number density falls steeply across a section: there
# "the front moves to larger sizes at a faster rate than its actual rate", and the more strongly the
# kernel depends on size, the larger the over-prediction. It proposes two strategies. Section 5 (p. 1328, Fig. 12)
# refines the grid at large sizes and coarsens it at small ones: for the sum kernel at $N/N_0 = 0.61$ and the same
# 40 size ranges this "has improved the accuracy substantially without changing the computation time". For the
# second, a technique sensitive to the variation of the density within a section, the paper refers to its Part II
# (the moving pivot), which was not read for this page. The page tests neither.

# %%
say("How this page relates to that account. With numbers and mass kept at $s = 2$, $M_2$ is over-predicted "
    "<<a:.2f>>-fold for the constant kernel at $N/N_0 = 0.074$, <<b:.2f>>-fold for the sum kernel at 0.37 and "
    "<<c:.2f>>-fold for the product kernel at 0.8 (cutoff target $10^6$): the kernels that depend more strongly on size are further "
    "off after less aggregation, in the order the paper gives for the densities. The page's own account is for "
    "$M_2$ only. For these three kernels the $M_2$ rate of Eq. 12 closes in $M_1$ and $M_2$ (R7), so the "
    "(0,1) over-prediction of $M_2$ enters only through the excess of R2 and the projected start, less what passes "
    "the largest pivot. The page compares no density with the paper and does not test how the front moves.",
    a=B["k6_p01_M2_N0.074"], b=B["c2_p01_M2r_N0.37"], c=B["k12_M2r_08_xM1e6"])

# %% [markdown]
# ### R10. Product kernel at the Fig. 7 states
#
# The exact solution keeps all mass until the gel point $t = 1/6$ ($N/N_0 = 2/3$); the last printed state
# $N/N_0 = 0.75$ lies before it.

# %%
for pair in ("01", "12", "02"):
    print(f"({pair[0]},{pair[1]}) at N/N0 = 0.925: M0 {B[f'k12_p{pair}_M0r']:.6g}, M2 {B[f'k12_p{pair}_M2r']:.10g}, "
          f"M3 {B[f'k12_p{pair}_M3r']:.6g}")
say("At $N/N_0 = 0.925$, pairs with $v^2$ give $M_2$ to below 1e-8 (here <<d:.1e>>, see the closure in R7). "
    "Numbers and mass over-predict $M_2$ by "
    "<<a:.4f>> at 0.925 and <<b:.4f>> at 0.8 (CHOSEN, between the printed Fig. 7 states 0.925 and 0.75). At "
    "0.75 the mass losses past the largest pivot are <<l6:.3%>> and <<l10:.3%>> for cutoff targets $10^6$ and "
    "$10^{10}$, respectively, a relative difference of <<c:.2%>>. The similar losses at the two tested "
    "cutoffs occur before the exact gel time $t = 1/6$.",
    d=B["k12_M2_dev"], a=B["k12_p01_M2r"], b=B["k12_M2r_08_xM1e6"], l6=B["k12_loss_1e6"],
    l10=B["k12_loss_1e10"], c=B["k12_loss_change"])

# %% [markdown]
# ### R11. Binary breakage
#
# The case of Fig. 3: $\beta = 2/v'$, $\Gamma = v^2$.
#
# With the zero pivot, each breakage event has the correct daughter count and conserves mass (Eq. 33). The closed form (the page's derivation)
# gives $N(t)/N_0 = e^{-l^2t} + l\sqrt{\pi t}\,\mathrm{erf}(l\sqrt t)$; Fig. 3(b) prints "~6" at $t = 10$ and
# "300" at $t = 3\times10^4$.

# %%
for tag in ("s1.5", "s2", "s3", "q2", "q4", "q8"):
    print(f"{tag:5s} N/N_exact at t = 10: {B[f'k13_{tag}_Nr_t10']:.6f}   at t = 3e4: {B[f'k13_{tag}_Nr_t30000']:.6f}")
say("Closed form: $N/N_0$ = <<a:.4f>> at $t = 10$ and <<b:.2f>> at $3\\times10^4$. The relative residuals of the "
    "number-rate and mass-rate identities are below 1e-13 (here <<i:.1e>>). At $s = 3$ the number is high by at most <<s3:.2%>> (CHOSEN 6 %, margin "
    "<<m:.2%>>); the order against the exact value, $q = 4 \\to 8$ at $t = 3\\times10^4$, is <<o:.3f>> (band "
    "[1.9, 2.1]).",
    a=B["a2_N_t10"], b=B["a2_N_t3e4"], i=max(B["k13_number_identity"], B["k13_mass_identity"]),
    s3=B["k13_s3_ratio_max"] - 1, m=1.06 - B["k13_s3_ratio_max"], o=B["k13_order"])

# %% [markdown]
# **Not compared.** The page draws none of the number densities of Figs. 3(b) and 5 to 7 and digitised none of
# them; it uses only the printed pairs $(t, N(t)/N(0))$ of these figures.
#
# **Not reproduced.** Fig. 4 (33 fragments per breakage from particles of volume 1, the line marked "I.C." in
# Fig. 4(b), with $\Gamma = v^{1.5}$): the page found no daughter distribution in the paper, whose caption refers to Ziff
# (1991) for the analytical solution; that paper was not read. Fig. 10 (simultaneous breakage and aggregation): the page
# found no values of $k_f$ and $k_b$. Figs. 11 and 12: Fig. 11 illustrates one aggregation step, and Fig. 12 shows its
# two grids by the plotted points, as its caption says (p. 1330); the page did not read them.

# %% [markdown]
# ## Validation
#
# - **Second route.** The check table comes from a separate script with its own weights (a 2 x 2
#   solve of Eq. 21), Gauss-Legendre projection of Eq. 44 and, for breakage, a matrix exponential. The
#   page's functions reproduce all its rows (the assertion before the Results).
# - **Closed forms.** Substitution into Eq. 1 by quadrature and moment quadrature (constant kernel); the
#   breakage density substituted into Eq. 1 and integrated for number and mass.
# - **Identities** (two moments per pair, the per-event excess, Eq. 15 with $j = i$, mass in Eq. 14, breakage
#   numbers and mass) with their round-off floor.
# - **Integration.** The test value is solved again with rtol $10^{-12}$ and atol/100; the Jacobian is checked
#   with `checks.check_jacobian`; the dropped tail of the initial condition is printed.
# - **Refinement.** Nested ladders with both order definitions and a tighter-tolerance integration check (R8).
#
# The Results summary lists the registered claims. Each non-structural claim has a break-table row that
# fails it.

# %%
nb_, mb_ = B["ic_number_lost"], B["ic_mass_lost"]
say("Closed forms: constant-kernel density residual in Eq. 1 below 1e-8 of its largest term (central "
    "difference in time; here <<r:.1e>>), moments by quadrature below 1e-9 (here <<g:.1e>>); breakage "
    "density residual below 1e-7 (here <<br:.1e>>), its number and mass by quadrature below 1e-10 (here "
    "<<bg:.1e>>). Tightening the integration tolerances changes the test value <<t:.10g>> by less than 1e-8 relative (here <<e:.1e>>). "
    "Jacobian against central differences: below 1e-6 (here <<j:.1e>>). Dropped below the smallest pivot "
    "$2^{-10}$: <<nb:.2e>> of the number and <<mb:.3g>> of the mass of Eq. 44.",
    r=B["a1_pde_residual"], g=B["a1_moment_gap"], br=B["a2_pde_residual"], bg=B["a2_quadrature_gap"],
    t=B["test_value"], e=B["int_err_test"], j=B["jac_rel_err"], nb=nb_, mb=mb_)

# %%
def derive(R):
    """Scalar claim inputs from a study result (missing studies leave their names out)."""
    D = {k: float(v) for k, v in R.items() if np.ndim(v) == 0 and not isinstance(v, str)}
    for k, v in R.items():   # printed arrays, element by element
        if k.startswith(("k7_eq44_p", "k7_mono_p", "k7_h_p", "k10_sum_errs_", "k10_const_errs", "k11_err")) and np.ndim(v) == 1:
            D.update({f"{k}_{i}": float(e) for i, e in enumerate(v)})
    for k in ("const", "sum", "prod"):
        if f"b2_fp_dM2_{k}" in R:
            D[f"b2_ratio_{k}"] = R[f"b2_fp_dM2_{k}"] / R[f"b2_eq12_dM2_{k}"]
    if all(f"c2_p{p}_M{m}_{lab}" in R for p, m in (("01", "0r"), ("12", "1"), ("01", "1"), ("12", "2r"))
           for lab, _ in M.STATES_SUM):
        D["c2_exact_dev"] = max(abs(R[f"c2_p{p}_M{m}_{lab}"] - 1) for p, m in (("01", "0r"), ("01", "1"),
                                                                                 ("12", "1"), ("12", "2r"))
                                for lab, _ in M.STATES_SUM)
    if "k9_H_scan" in R:   # the largest pivot below the one whose H value passes the read diamond (a reading)
        D["k9_H_bracket_lo"] = [e for e, h in R["k9_H_scan"][:-1] if h < F9R["diamond"]][-1]
    if "k1_widths" in R:
        D["k1_n_overlap"] = int(np.sum(R["k1_widths"] > 0))
        D["k1_n_overlap_margin"] = float(np.min(np.abs(R["k1_widths"])))
    return D


D0 = derive(B)
V6 = dict(rtol=1e-6)
SPEC = [  # (name, kind, options)
    ("a1_moment_gap", "bound", dict(max=1e-9, basis="tolerance", note="quad epsrel 1e-12, five moments, two T")),
    ("a1_pde_residual", "bound", dict(max=1e-8, basis="tolerance", note="central difference in T, h = 1e-4")),
    ("a2_pde_residual", "bound", dict(max=1e-7, basis="tolerance", note="central difference in t, h = 1e-5")),
    ("a2_quadrature_gap", "bound", dict(max=1e-10, basis="tolerance", note="quad epsrel 1e-12")),
    ("a2_N_t10", "value", V6), ("a2_N_t3e4", "value", V6),
    ("k1_n_overlap", "count", dict(min_margin=1e-3)),
    ("k2_identity", "bound", dict(max=1e-13, basis="identity", note="Eq. 21 makes the two rates Eq. 12")),
    ("k3_formula_gap", "bound", dict(max=1e-13, basis="identity", note="page derivation against the weights")),
    ("k3_n_sign", "exactn", {}), ("k3_e01", "value", V6), ("k3_e02", "value", V6), ("k3_e12", "value", V6),
    ("k4_eq15i_gap", "bound", dict(max=1e-13, basis="identity", note="Eq. 15 with j = i against Eq. 42, s = 2")),
    ("k4_printed_gap_min", "bound", dict(min=0.1, basis="chosen", note="Eq. 15 as printed departs")),
    ("k4_printed_dM1_min", "value", V6),
    ("k5_eq14_dM1", "bound", dict(max=1e-13, basis="identity", note="Eq. 14 keeps mass")),
    ("k5_dM0_gap_min", "value", V6),
    ("k6_exact_dev", "bound", dict(max=1e-6, basis="tolerance",
                                   note="moments exact in time per pair: IC tail 4.8e-7 of N0 and Radau rtol")),
    ("k6_p12_M2_dev", "bound", dict(max=1e-8, basis="identity", note="closure R7; floor IC tail and rtol")),
    ("k7_eq44_diamond_dev", "bound", dict(max=0.02, basis="chosen", note="2 % about two pixels")),
    ("k7_mono_diamond_dev", "bound", dict(max=0.02, basis="chosen", note="2 % about two pixels")),
    ("k8_ratio_0039", "bound", dict(min=10.0, basis="chosen", note="more than an order of magnitude")),
    ("k8_factor_end", "bound", dict(min=5.0, max=10.0, basis="chosen", note="nearly an order of magnitude")),
    ("k8_p12_dev", "bound", dict(max=1e-8, basis="identity", note="closure R7; floor IC tail and rtol")),
    ("k8_n_roots", "exactn", {}), ("k8_tau_cross", "value", V6), ("k8_N_cross", "value", V6),
    ("k9_change", "bound", dict(max=0.005, basis="chosen", note="2^36 to the production 2^44")),
    ("k9_M2r_23", "value", V6), ("k9_leak_23", "value", V6), ("k9_p02_M2r_26", "value", V6),
    ("k9_p02_M2r_36", "value", V6),
    ("fig9_mono_p01_44", "value", V6), ("fig9_mono_p01_26", "value", V6), ("fig9_mono_p02_44", "value", V6),
    ("k10_const_order", "bound", dict(min=1.9, max=2.1, basis="theory", note="q 4 -> 8, exact reference")),
    ("k10_sum_order_N0.37", "bound", dict(min=1.9, max=2.1, basis="theory", note="q 8 -> 16, exact reference")),
    ("k10_sum_order_N0.039", "bound", dict(min=1.70, max=1.82, basis="chosen",
                                            note="q 8 -> 16, exact reference; band fixed before the run")),
    ("k10_sum_order_tau4.5", "bound", dict(min=1.62, max=1.75, basis="chosen",
                                            note="q 8 -> 16, exact reference; band fixed before the run")),
    ("k10_sum_self_N0.37", "value", dict(rtol=1e-4)), ("k10_sum_self_N0.039", "value", dict(rtol=1e-4)),
    ("k10_sum_self_tau4.5", "value", dict(rtol=1e-4)),
    ("k10_companion_min", "bound", dict(min=1e3, basis="tolerance",
                                         note="finest error over the integration error estimate at q = 8")),
    ("k11_err_last", "bound", dict(max=0.05, basis="chosen", note="s = 1.05, 5 % band")),
    ("k11_flip_s", "value", dict(rtol=1e-4)), ("k11_n_roots", "exactn", {}),
    ("k12_M2_dev", "bound", dict(max=1e-8, basis="identity", note="closure R7, pairs with v^2")),
    ("k12_p01_M2r", "value", V6), ("k12_M2r_08_xM1e6", "value", V6),
    ("k12_loss_min", "bound", dict(min=1e-3, basis="chosen", note="mass lost before t = 1/6")),
    ("k12_loss_change", "bound", dict(max=0.01, basis="chosen", note="x_M 1e6 against 1e10")),
    ("k12_loss_1e6", "value", V6), ("k12_loss_1e10", "value", V6),
    ("k13_number_identity", "bound", dict(max=1e-13, basis="identity", note="zero pivot, Eq. 33")),
    ("k13_mass_identity", "bound", dict(max=1e-13, basis="identity", note="zero pivot, Eq. 33")),
    ("k13_s3_ratio_max", "bound", dict(max=1.06, basis="chosen", note="within 6 %")),
    ("k13_order", "bound", dict(min=1.9, max=2.1, basis="theory", note="q 4 -> 8 at t = 3e4")),
    ("ic_number_lost", "value", V6), ("ic_mass_lost", "value", V6),
    ("int_err_test", "bound", dict(max=1e-8, basis="tolerance", note="rtol 1e-10 against 1e-12, atol/100")),
    ("test_value", "value", V6),
    ("jac_rel_err", "bound", dict(max=1e-6, basis="tolerance", note="central differences, eps^(1/3)")),
]
for k in ("const", "sum", "prod"):
    SPEC += [(f"k1_{k}_lo", "value", dict(rtol=1e-9)), (f"k1_{k}_hi", "value", dict(rtol=1e-9)),
             (f"k4_gap_{k}", "value", V6), (f"k4_dM1_{k}", "value", V6), (f"k5_dM0_gap_{k}", "value", V6)]
for pair, ks in (("01", (2,)), ("12", (0,)), ("02", (1, 2))):   # the pair's moments that are not exact
    SPEC += [(f"k6_p{pair}_M{k}_{lab}", "value", V6) for k in ks for lab, _ in M.STATES_CONST]
for ic in ("eq44", "mono", "h"):
    SPEC += [(f"k7_{ic}_square_dev_lo", "value", V6), (f"k7_{ic}_square_dev_hi", "value", V6),
             (f"k7_{ic}_diamond_dev_lo", "value", V6), (f"k7_{ic}_diamond_dev_hi", "value", V6)]
SPEC += [(f"c2_p{p}_M2r_{lab}", "value", V6) for p in ("01", "02") for lab, _ in M.STATES_SUM
         if not (p == "01" and lab == "N0.039")]
SPEC += [(f"c2_p{p}_{m}_{lab}", "value", V6) for p, m in (("12", "M0r"), ("02", "M0r"), ("02", "M1"))
         for lab, _ in M.STATES_SUM]
SPEC += [("c2_exact_dev", "bound", dict(max=1e-6, basis="tolerance",
                                        note="sum kernel: (0,1) M0, M1 and (1,2) M1, M2 exact in time; IC tail, rtol"))]
SPEC += [(f"b2_ratio_{k}", "value", V6) for k in ("const", "sum", "prod")]
SPEC += [(f"k7_{ic}_p{p}_{i}", "value", V6) for ic in ("eq44", "mono", "h") for p in ("01", "02") for i in range(3)]
SPEC += [(f"k9_M2r_{e}", "value", V6) for e in C0.xm_scan[1:]] + [("k9_M2r_top", "value", V6)]
SPEC += [(f"k9_leak_{e}", "value", V6) for e in C0.xm_scan[1:]]
SPEC += [(f"k10_sum_errs_{lab}_{i}", "value", V6) for lab, _ in M.STATES_SUM for i in range(len(C0.ladder_q))]
SPEC += [(f"k10_const_errs_{i}", "value", V6) for i in range(4)]
SPEC += [(f"k10_sum_{n}_{lab}", "value", V6) for n in ("order4_8", "order8_16") for lab, _ in M.STATES_SUM]
SPEC += [(f"ic_{n}", "value", V6) for n in ("m2_ratio_01", "m0_ratio_12", "m1_ratio_02")]
SPEC += [("k8_ratio_vs_proj", "value", V6), ("k8_corner_ratio_hiN", "value", V6), ("k8_corner_ratio_loN", "value", V6),
         ("k8_corner_ratio_min", "bound", dict(min=10.0, basis="chosen", note="the K8 threshold at the half-unit corners")),
         ("k12_corner_loss_hiN", "value", V6), ("k12_corner_loss_loN", "value", V6),
         ("k12_corner_loss_min", "bound", dict(min=1e-3, basis="chosen", note="the K12 threshold at the corners, both x_M")),
         ("k12_corner_change_max", "value", V6),
         ("k9_M2r_tau_alt", "value", V6), ("k9_tau_alt", "value", V6)]
SPEC += [(f"k9_H_{e}", "value", V6) for e in (25, 26, 27, "top")] + [("k9_H_bracket_lo", "exactn", {})]
SPEC += [(f"fig9_{ic}{x}_{ser}_dev_{w}", "value", V6) for ic in ("eq44", "mono", "h") for x, ser in
         (("xM", "diamond"), ("x26", "diamond"), ("xM", "square")) for w in ("lo", "hi", "last")]
SPEC += [(f"k12_p01_M{k}r", "value", V6) for k in (0, 3)]
SPEC += [(f"k11_err_{i}", "value", V6) for i in range(3)]
SPEC += [(f"k12_p{p}_M{k}r", "value", V6) for p in ("12", "02") for k in (0, 3)]
SPEC += [(f"k13_{t}_Nr_t{x}", "value", dict(rtol=1e-8)) for t in ("s1.5", "s2", "s3", "q2", "q4", "q8")
         for x in ("10", "30000")]

READS = [("fig9_read_diamond", F9R["diamond"]), ("fig9_read_square", F9R["square"]),
         ("fig9_read_tau", F9R["tau_plus"])]


def register(name, kind, opt):
    """Register one claim from the baseline results."""
    if kind == "value":
        claims.value(name, D0[name], **opt)
    elif kind == "bound":
        claims.bound(name, D0[name], **opt)
    elif kind == "count":
        claims.exact(name, int(D0[name]), margin=D0[f"{name}_margin"], **opt)
    else:
        claims.exact(name, int(D0[name]), **opt)


for spec in SPEC:
    register(*spec)
for name, v in READS:   # arithmetic on digitised reads, at the precision of the read
    claims.exact(name, round(float(v), 3), structural=True, note="figure reading")
claims.exact("k3_n_events", int(B["k3_n_events"]), structural=True, note="number of sampled events")

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("Fig. 5 N/N0 = 0.074 read as 0.075",
     replace(C0, printed=(("constant", ((10.0, "0.075"), (1e3, "8e-4"))),) + C0.printed[1:]),
     ("scales", "const", "const_ladder")),
    ("Fig. 6 N/N0 = 0.039 read as 0.037",
     replace(C0, printed=(C0.printed[0], ("sum", ((20.0, "0.37"), (65.0, "0.037"))), C0.printed[2])),
     ("scales", "sum", "sum_xm", "corners")),
    ("Fig. 7 N/N0 = 0.925 read as 0.926",
     replace(C0, printed=C0.printed[:2] + (("product", ((15.0, "0.926"), (50.0, "0.75"))),)), ("scales",)),
    ("closed form with (1 + T)^3 for (1 + T)^2", replace(C0, cf_pow=3.0), ("closed",)),
    ("breakage density l t for 2 l t", replace(C0, brk_factor=1.0), ("closed",)),
    ("breakage number quadrature stopped at v = l/2", replace(C0, brk_quad_hi=0.5), ("closed",)),
    ("a and b exchanged in Eq. 21", replace(C0, swap_ab=True), ("events",)),
    ("Eq. 39 weights in every pair's identity run", replace(C0, id_weights="01"), ("rates",)),
    ("Eq. 15 read with j = 1 in the j = i route", replace(C0, eq15_test_from="1"), ("rates",)),
    ("Eq. 15 as printed read with j = i", replace(C0, eq15_printed_from="i"), ("rates",)),
    ("Eq. 14 with 1/2 for its 3/8", replace(C0, c38=0.5), ("rates",)),
    ("(1 - delta_jk/2) dropped in Eq. 42 (rate study)", replace(C0, half=False), ("rates",)),
    ("kernel 1 % high in Eq. 42 only (closed forms keep Q0 = 1)", replace(C0, q0=1.01),
     ("const", "fig8", "sum", "sum_xm", "sum_mono", "sum_fine", "prod", "fig9")),
    ("Fig. 8 compared on s = 1.5", replace(C0, s_fig8=1.5), ("fig8",)),
    ("sum kernel on s = 1.5", replace(C0, s_sum=1.5), ("sum", "corners", "fig9")),
    ("largest sum-kernel pivot 2^30", replace(C0, xm_sum=30), ("sum_xm", "fig9")),
    ("whole aggregate to the lower pivot (ladders)", replace(C0, lower_only=True),
     ("const_ladder", "sum_ladder")),
    ("atol 1e6 times larger in the sum ladder", replace(C0, atol_ladder=1e6), ("sum_ladder",)),
    ("s = 1.1 in place of 1.05", replace(C0, s_fine=(1.5, 1.25, 1.1, 1.1)), ("sum_fine",)),
    ("K11 band 4 % in place of 5 %", replace(C0, k11_band=0.04), ("sum_flip",)),
    ("K11 band 15 % (no flip between s = 1.05 and 1.1)", replace(C0, k11_band=0.15), ("sum_flip",)),
    ("largest product pivots 1e4 and 1e10", replace(C0, xm_prod=(1e4, 1e10)), ("prod", "corners")),
    ("breakage coarse grid s = 3.5 for 3", replace(C0, brk_coarse=3.5), ("brk",)),
    ("event read at v = 6 for 5", replace(C0, event_v=6.0), ("events",)),
    ("product kernel on s = 1.15", replace(C0, s_prod=1.15), ("prod", "corners")),
    ("breakage without the zero pivot", replace(C0, zero_pivot=False), ("brk",)),
    ("Radau rtol 1e-4 in the test solve", replace(C0, rtol=1e-4), ("sum_tol",)),
    ("Jacobian without the -N_i Q_ik term", replace(C0, jac_defect=True), ("sum_jac",)),
    ("smallest pivot 2^-9", replace(C0, x1_exp=-9), ("sum_tol", "ic")),
    ("test grid anchored at 2^0.5 v0 instead of v0", replace(C0, anchor=2.0 ** 0.5), ("sum_tol",)),
    ("sensitivity: Fig. 9 time scale 0.0498 from the + marker for 0.05", replace(C0, fig9_c=F9R["tau_plus"] / 90.0),
     ("fig9", "sum_xm")),
    ("sensitivity: Fig. 9 end time read as t = 80 for 90", replace(C0, fig9_t_end=80.0), ("fig9", "sum_xm")),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_t = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = derive(M.run(cfg, only, data=DATA)[0])
    for name, kind, opt in SPEC:
        if name in Db:
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _t

# %%
by_row = {}
for r_, m_, x_, c_ in BREAK:
    by_row.setdefault(r_, []).append((m_, x_, c_))
print(f"{'injected defect':<62} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for m_, x_, c_ in by_row.get(r_, []) if c_]
    ex = "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:2])
    print(f"{r_[:62]:<62} {len(hit):6d}  {ex}")
_caught = {m_ for r_, m_, x_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}")
print("structural (no row can move them): the Fig. 9 reads and the count of sampled events")
print(f"\nrun time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items())
      + ")")

# %% [markdown]
# **What the page does not claim.** That the (1,2) results are a measured accuracy: they are the closure
# identity of R7. Anything about the cell average technique or the moving pivot (Part II), which are not
# consulted. Any comparison of cost or speed with the paper. The paper's grid or largest pivot: the bracket under H in
# R6 is a reading, and no bracket is stated under the CHOSEN reading. The reason the sum-kernel order against the exact reference decreases across the three sampled states on the $q = 8 \to 16$ comparison. Agreement with Figs. 3(b), 4 to 7 or 10 to 12, with
# the final symbol column of Fig. 8, which the page did not digitise, or with the squares of Figs. 8 and 9. What Hounslow et al. (1988) printed: only the reprint in this paper was
# read.

# %% [markdown]
# ## What pymrm adds
#
# Little, and the page says so. The page implements the population-balance operators with NumPy and SciPy: the fixed pivot
# discretisation, its Jacobian and the breakage matrix are NumPy; time integration is SciPy's Radau. pymrm contributes three checks that carry claims: `check_jacobian`
# compares the analytic Jacobian of Eq. 42 against central differences, `observed_orders` gives the
# self-convergence orders of the nested ladders without a reference, and `find_roots` locates the ratio-10
# crossing on the dense output and a crossing of the 5 % band on a bracketed search over the grid ratio, each refusing to return a
# root it has not bracketed.

# %% [markdown]
# ## Reuse
#
# - Another kernel: add it to `model.kernel`; Eq. 42 takes any symmetric $Q(x_j, x_k)$. The (1,2) pair gives $M_2$ exactly only
#   if $dM_2/dt$ closes in $M_1$ and $M_2$, as it does for the constant, sum and product kernels, only when the start has the right $M_1$ and $M_2$ (put it on
#   the pivots with the weights of the pair itself, as `project_eq44` does), and only before gelation and while practically nothing leaves the grid (judge
#   that by $M_2$ with a larger largest pivot, not by the mass); past the gel time the solver returns numbers without a warning. $M_0$ stays too high (R4, R5).
#   If the rate does not close, compare $M_2$ on two grid ratios $s$.
# - Another preserved pair: list its two exponents in `model.PAIRS` and add its weights to `model.weights`
#   (or solve Eq. 21 there) and to `project_eq44` (for $v^3$ extend its integrals `I` to m = 3). The identity check (R1) loops over `PAIRS`, and `weights` refuses a
#   pair that is not listed. The excess formulas of R2 hold for the three pairs of this page only, and `event_excess`
#   refuses any other: derive the excess again for every moment outside the new pair (for numbers and $v^3$ both
#   mass and $v^2$ are under-assigned).
# - Another grid: `FixedPivotAggregation` takes any increasing positive pivots (a pivot at zero works with (0,1) and (0,2), not with (1,2), whose weights
#   divide by it); R2's excess is then of order
#   $(\ln s)^2$ relative to $v^2$, cell by cell. Relative to what the event adds to $M_2$, $2x_jx_k$, it is first order
#   when the smaller partner is smaller than the local cell width, so do not count on second order in $M_2$
#   where much of its growth comes from small particles joining much larger ones. R8 measures a lower order at its later sum-kernel states; whether this is the reason was
#   not tested. The sum-kernel (0,1) tail needs a large largest pivot (R6). Raise it until
#   $M_2$ itself stops changing. The mass that leaves is no measure of that: at the end of Fig. 9 a largest pivot of $2^{27}$ loses 0.07 % of the mass
#   and gives an $M_2$ 22 % lower than $2^{44}$ does. This removes the effect of the cut-off only: at $s = 2$ the value it settles at there is 46.5 times
#   the exact one, and only a finer grid or the pair (1,2) helps against that. For the product kernel with (0,1) $M_2$ need not settle, also before
#   the gel time.
# - Growth or nucleation terms are outside this page.
# - Related: `J2.6` (Smoluchowski, constant kernel in closed form), `J2.7` (the (0,1) fixed pivot on a
#   steady drop-size balance), `J2.1` (Hulburt and Katz).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

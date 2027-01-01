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
# title: "McGraw (1997): the quadrature method of moments on diffusion-controlled droplet growth, and its direct form (Marchisio and Fox 2005)"
# description: "For droplets that only grow, the quadrature method of moments follows a few representative droplets with fixed weights. Three give McGraw's mean radius to two parts per thousand. On the third and fifth moments the gain over the Laguerre closure is more than a hundredfold when that closure reads them from its gamma density; when it integrates their own equations, its error is the smaller one in the first seconds and six to ten times the QMOM error at 20 s. Also: Table 1 from its printed moments, the direct form, the node ladder and an upwind comparison."
# categories: [sec:J, struct:S1, struct:S11, tier:T1, data:tier6]
# date: 2026-12-22
# ---
#
# # The quadrature method of moments on diffusion-controlled droplet growth
#
# **Catalog ID:** `J2.5` · **Structures:** `S1`, `S11` · **Tier:** T1
#
# The moments $\mu_k$ of a droplet size distribution (the integrals of $r^k$ over it) give the number,
# the mean radius, the surface and the volume of the droplets, but the equation for one moment usually
# contains another that is not tracked. McGraw (1997) closes the moment equations by an $N$-point Gauss
# quadrature built from the moments themselves with the product-difference (PD) algorithm of Gordon
# (1968): the quadrature method of moments (QMOM). He tests it on water droplets growing by diffusion,
# $dr/dt = k_2/r$, from a gamma-shaped start, with three nodes, against the exact solution and against
# the Laguerre closure of Hulburt and Katz, which assumes a gamma density. Marchisio and Fox (2005)
# transport the weights and weighted abscissas directly (DQMOM).
#
# **When droplets only grow, QMOM amounts to following a few representative droplets, each with a
# fixed share of the droplet number, that grow as real droplets of their size do; McGraw uses this for his
# growth law (p. 260), Marchisio and Fox print it for the direct form (their Eqs. 25 and 26), and the page
# confirms it numerically. For McGraw's water droplets, three such representative droplets give the mean radius
# within 0.2 % <!-- claim: c8_e1_absmax --> of the exact one over the 20 s he computes, as he states.
# How much better QMOM is than the Laguerre closure on the higher odd moments $\mu_3$ and $\mu_5$
# depends on how that closure is used. If the two moments are read from the fitted gamma density, as in
# McGraw's Fig. 2, the Laguerre error is at least 112 <!-- claim: c13_e3_min_ratio --> times
# the QMOM error from 0.05 s to 20 s. If they are integrated from their own moment equations, the
# Laguerre error is the smaller one for the first seconds, and at 20 s it is
# 10 <!-- claim: c13b_e3_ratio_t20 --> ($\mu_3$) and 6 <!-- claim: c13b_e5_ratio_t20 --> ($\mu_5$) times the QMOM error.**

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.5"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J2.5-mcgraw-quadrature-method-of-moments"  # equals the page directory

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
# Imports. pymrm: construct_convflux_upwind and construct_div (the sectional route of R9),
# checks.find_roots and checks.observed_orders (in model.py). numpy and scipy: the PD algorithm,
# QMOM, DQMOM and the Laguerre closure (solve_ivp DOP853, eigh_tridiagonal, roots_genlaguerre,
# quad_vec, expm_multiply).
import contextlib
import io
import math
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
# A population balance tracks a size distribution $f(r, t)$. Its moments
# $\mu_k = \int_0^\infty r^k f\,dr$ are what a reactor or atmospheric model usually needs (number,
# surface, volume), and transporting a handful of moments is far cheaper than transporting the whole
# distribution. The catch is closure: for most growth laws the equation for one moment contains a
# moment outside the set. For diffusion-controlled droplet growth, $dr/dt = k_2/r$, the equation for
# $\mu_1$ needs $\mu_{-1}$, "which depends on the entire particle size distribution" (McGraw, p. 258).
#
# The classic fix assumes a shape for the distribution: Hulburt and Katz (1964) take the leading term
# of a Laguerre series (a gamma density) parameterised by $\mu_0$, $\mu_1$, $\mu_2$ (`J2.1` tests that
# closure with nucleation). McGraw's QMOM assumes no parametric shape for $f$. It approximates the growth integrals in the
# transported moment equations by an $N$-point Gauss quadrature whose nodes and weights are computed from
# the first $2N$ moments at each instant. Marchisio and Fox's DQMOM transports the weights and weighted
# abscissas directly and needs no PD algorithm after the start; for one internal coordinate they show it
# equivalent to QMOM.
#
# The class covered here: pure growth in one internal coordinate (the droplet radius), with no
# aggregation, breakage or nucleation term.

# %% [markdown]
# ## The published model
#
# **Population balance and moments (McGraw Eqs. 1, 2, 8, 9).** In the box model with growth only,
# $\partial f/\partial t + \partial(\phi f)/\partial r = 0$ with $\phi = k_2/r$ and no flux at $r = 0$,
# so $d\mu_k/dt = k \int r^{k-1}\phi f\,dr = k\,k_2\,\mu_{k-2}$. For $k = 0, 2, 4$ the chain closes;
# for odd $k$ it ends in $\mu_{-1}$.
#
# **Initial distribution (Eq. 11).** $f_0(r) = a r^2 e^{-br}$ with $a = 0.108\ \mu\text{m}^{-3}\,
# \text{cm}^{-3}$ and $b = 0.6\ \mu\text{m}^{-1}$ ("a normalized distribution with an initial mean
# particle radius of 5 $\mu$m", p. 259). Normalised, $a = b^3/2$ and $\mu_k(0) = (k+2)!/(2 b^k)$.
#
# **Exact solution (Eqs. B1-B3).** Each droplet follows $r^2 = r_0^2 + 2k_2 t$, so
# $\mu_k(t) = \int_0^\infty (r_0^2 + 2 k_2 t)^{k/2} f_0(r_0)\,dr_0$ (the page's substitution form of B3).
# Even moments are polynomials in $t$: $\mu_2 = \mu_2(0) + 2k_2 t$ (Eq. 13a integrated) and
# $\mu_4 = 4k_2^2t^2 + 4k_2\mu_2(0)t + \mu_4(0)$ (Eq. 14).
#
# **QMOM (Eqs. 5, 6, A1-A10).** $d\mu_k/dt = k \sum_i w_i r_i^{k-1}\phi(r_i)$, $k = 0, \dots, 2N-1$,
# where $(r_i, w_i)$ is the $N$-point Gauss quadrature of the current moments. The PD algorithm builds
# a matrix $P$ from the moments (A1-A4), a vector $\alpha$ from its first row (A5), the Jacobi matrix
# $a_n = \alpha(2n) + \alpha(2n-1)$, $b_n^2 = \alpha(2n+1)\alpha(2n)$ (A7, A9), and takes the nodes as
# its eigenvalues and the weights as $w_j = \mu_0 v_{j1}^2$ (A10). **Eq. A5 is misprinted** (p. 264): it
# reads $\alpha(n) = P(1,n+1)/[P(1,n)P(1,n-2)]$; the page uses $P(1,n-1)$ in the denominator, which is
# what Eq. A6 and Table 1 require (R1).
#
# **Laguerre closure (Eq. 10).** $\mu_{-1} = \mu_0^2\mu_1/(2\mu_1^2 - \mu_0\mu_2)$, which is
# $\mu_{-1}$ of the gamma density with the same $\mu_0$, $\mu_1$, $\mu_2$ (the class for which
# McGraw states Eq. 10, p. 259).
# McGraw integrates Eqs. 9 with it from the moments of Eq. 11 (p. 259).
#
# **DQMOM (Marchisio and Fox Eqs. 11, 18-26).** With $\zeta_\alpha = w_\alpha \xi_\alpha$, the $2N$
# equations $(1-k)\sum_\alpha \xi_\alpha^k a_\alpha + k \sum_\alpha \xi_\alpha^{k-1} b_\alpha = S_k$,
# $S_k = k \sum_\alpha w_\alpha \xi_\alpha^{k-1} G(\xi_\alpha)$, give $dw_\alpha/dt = a_\alpha$ and
# $d\zeta_\alpha/dt = b_\alpha$. For pure growth $S = A_2 P g$ (Eq. 18). With distinct nodes the system gives $a = 0$ and
# $b = P g$, hence $dw_\alpha/dt = 0$ and $d\xi_\alpha/dt = G(\xi_\alpha)$ (Eqs. 25, 26). McGraw states the same for
# his case: "the weights are unchanged because no particle loss mechanisms or sources of new
# particles are present in the model" (p. 260).
#
# **Closed form (Eqs. 25 and 26 integrated, verified below).** Because the weights stay fixed and each
# node follows its characteristic, $N$-node QMOM for pure growth is
# $\mu_k^{Q}(t) = \sum_i w_i(0)\,R(t; r_i(0))^k$ with $R = \sqrt{r_0^2 + 2k_2t}$. With three nodes the
# quadrature integrates $r_0^0$, $r_0^2$ and $r_0^4$ of $f_0$ exactly. Since $R^2$ is linear in $r_0^2$,
# $\mu_0$, $\mu_2$ and $\mu_4$ are exact in exact arithmetic, and the transported odd moments can have
# quadrature error. McGraw shows this for $\mu_2$ and $\mu_4$ (Eqs. 12-14, p. 260).
#
# | symbol | meaning | code |
# |---|---|---|
# | $k_2$ | growth constant, $\mu$m$^2$/s | `Config.k2` |
# | $b$ | exponential decay coefficient in Eq. 11, 1/$\mu$m | `Config.b` |
# | $N$ | number of quadrature nodes | `Config.N` |
# | $r_i, w_i$ | nodes and weights | `pd(...)["r"]`, `["w"]` |
# | $e_k$ | relative error $\mu_k/\mu_k^{\text{exact}} - 1$ | `Errors.e(t, k)` |

# %% [markdown]
# ## Parameters and assumptions
#
# Printed by McGraw: $k_2 = 0.78\ \mu$m$^2$/s (air at 278 K, 101 % saturation, p. 259), $b = 0.6\
# \mu$m$^{-1}$, three nodes, 0 to 20 s. Not printed: the integrator and its tolerance, and
# whether the QMOM run of Figs. 2-3 starts from rounded or exact moments (R3). The page scores the Table 1 inputs against the table, the two QMOM starts against Fig. 3 and the
# higher-moment Laguerre readings against Fig. 2.
#
# CHOSEN by the page: the exact Gauss start for R3-R5 and R7 (which moments the paper's run used is a reading, R3); the
# linear law $\phi = c_0 + c_1 r$ with $c_0 = 0.1\ \mu$m/s, $c_1 = 0.05$ 1/s for the reduction to the
# conventional method of moments; the break laws $\phi = k'/r^2$ with $k' = 3.9\ \mu$m$^3$/s ($k_2$
# times the 5 $\mu$m mean) and $c_2 = -10^{-3}$ 1/($\mu$m s) added to the linear law; the node ladder
# $N = 1$ to 8; the mean scaling of the moments before PD; the sectional grid on [0, 64] $\mu$m with
# first-order upwind fluxes and exact time integration; DOP853 at rtol $10^{-12}$; and every window and
# threshold below.

# %%
C0 = M.C0
print(f"k2 = {C0.k2} um^2/s, b = {C0.b} 1/um, t_end = {C0.t_end} s, N = {C0.N}, "
      f"output times {C0.n_out}, DOP853 rtol {C0.rtol:g}")
print(f"CHOSEN: ladder N = {C0.ladder}, PD mean scaling {C0.pd_scale}, sectional [0, {C0.fv_rmax}] um, "
      f"n = {C0.fv_ns}")

# %% [markdown]
# ## The data
#
# Table 1 of McGraw (p. 264) is transcribed as printed (tier 6: the paper's own numbers, read from the
# page image). Three figures are DIGITISED (tier 4, figure reads, not data) and used only to score
# readings of what the paper leaves open: Fig. 3 (percent error of $\mu_1$, $\mu_3$, $\mu_5$),
# the thin Laguerre curves of Fig. 2, and Marchisio and Fox Fig. 1 ($d_{32}$ for $G = \xi^r$). The
# check values are an independent second route (numpy, scipy and mpmath, not the page's code). Each
# file has a provenance sidecar.

# %%
T1 = load_data("mcgraw-1997-table1.csv", page=PAGE, dtype=str)
F3 = load_data("mcgraw-1997-fig3.csv", page=PAGE)
F2 = load_data("mcgraw-1997-fig2-laguerre.csv", page=PAGE)
MF1 = load_data("marchisio-fox-2005-fig1.csv", page=PAGE)
for f in ("mcgraw-1997-table1.csv", "mcgraw-1997-fig3.csv", "mcgraw-1997-fig2-laguerre.csv",
          "marchisio-fox-2005-fig1.csv", "check_values.csv"):
    print(cite_data(load_meta(f, page=PAGE)))
print(T1.fillna("").to_string(index=False))
PRINTED = {f"{lab}{n}": v for col, lab in (("a_n", "a"), ("b_n", "b"), ("r_n", "r"), ("w_n", "w"))
           for n, v in zip(T1["n"], T1[col]) if isinstance(v, str) and v and n != "0"}
DATA = dict(table1_printed=PRINTED, table1_moments=T1["mu_n_t0"].astype(float).to_numpy(),
            mf_nodes_printed=("0.1127", "0.5000", "0.8873"),   # Marchisio and Fox p. 54
            fig3=F3, fig2=F2, mf_fig1=MF1)
assert sorted(PRINTED) == sorted(M.TABLE1_KEYS)

# %% [markdown]
# ## PyMRM implementation
#
# pymrm's role on this page is small, and the page says so. pymrm has no moment-method operator and no
# ODE integrator: QMOM, DQMOM, the PD algorithm and the Laguerre closure are NumPy and SciPy
# (`solve_ivp` DOP853 at rtol $10^{-12}$ with atol scaled by the starting moments, `eigh_tridiagonal`,
# `roots_genlaguerre`, `expm_multiply`). pymrm supplies three things:
#
# - **the sectional route of R9**: the same population balance as convection in $r$ on $n$ uniform cells,
#   `construct_convflux_upwind` (face velocity $k_2/r_f$, zero at $r = 0$; outflow at the right end,
#   where material leaves) and `construct_div` (`nu = 0`: the balance is for density per unit particle radius),
#   assembled once into one constant operator and integrated exactly in time by `expm_multiply`;
# - **`checks.find_roots`** for every crossing and every extreme found as a root of an analytic
#   derivative ($de_k/dt$ follows from $d\mu_k/dt = k k_2 \mu_{k-2}$ for both moments);
# - **`checks.observed_orders`** for the self-convergence orders of the node ladder and the sectional
#   ladder.
#
# The exact moments use a composite 40-point Gauss-Legendre rule on graded panels of [0, 110] $\mu$m,
# checked against adaptive quadrature below. Every row of the independent check table must agree within
# its rtol before the first result.

# %%
_t = time.time()
CACHE = {}
B, CV = M.run(C0, data=DATA, cache=CACHE, times=TIMES)
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(CV, page=PAGE)
print(f"{len(CHECK)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[k]) / r for k, r in zip(load_data('check_values.csv', page=PAGE).name, load_data('check_values.csv', page=PAGE).rtol)):.2f})")
assert B["q_e1_nextreme"] == 1, "stop rule: more than one extreme of e1 at N = 3"
assert B["cf_gap_qmom"] < 1e-9, "stop rule: QMOM ODE and closed form differ by more than 1e-9"
assert B["t1_hits"] == 11, "stop rule: Table 1 not reproduced"
say("Reference check: the Gauss-Legendre exact moments ($k = -1$ to 5, eight times from 0 to 20 s) "
    "agree with adaptive quadrature (scipy `quad_vec`, epsrel $10^{-14}$) to below $10^{-13}$ relative "
    "(here <<g:.1e>>).", g=B["ref_gap"])

# %% [markdown]
# ## Results
#
# ### R1. Table 1 follows from its printed moments, with Eq. A5 corrected
#
# Table 1 lists the moments of the start (column 2, six digits) and the PD output: $a_n$, $b_n$, the
# nodes $r_n$ (largest first) and the weights $w_n$. The page runs the PD algorithm as McGraw prints
# it (Eqs. A1-A10; he takes it from Gordon, 1968; normalised moments, no further scaling) on three readings of the input and scores the 11 printed outputs at half
# a unit of their last printed digit.

# %%
g = B["t1_gotB"]
print(f"{'entry':6s} {'printed':>11s} {'PD on printed moments':>22s}")
for k in M.TABLE1_KEYS:
    print(f"{k:6s} {PRINTED[k]:>11s} {g[k]:22.9f}")
say("PD on the printed six-digit moments reproduces <<h:d>> of 11 entries (smallest margin <<m:.4f>> "
    "of a half unit, at $w_1$: <<w:.2e>> of 5e-8). The exact moments (5, 100/3, 2500/9, ...) reproduce "
    "<<ha:d>> of 11, and the exact moments rounded to float32 <<hc:d>> of 11. Read as printed, Eq. A5 "
    "gives $a_2$ = <<a2:.6g>> and $b_2$ = <<b2:.5g>> against the printed 8.33343 and 4.7139 "
    "(with $P(1,0)$ taken as 1, only $a_1$ and $b_1$ agree, which do not depend on the misprinted index: "
    "<<hp:d>> of 11 entries; the best score on the unscaled scan over $P(1,0) = \\pm 10^j$ for "
    "$j = -8, \\ldots, 8$ is <<hb:d>> of 11). Under the mean scaling of R8 the same reading scores <<hps:d>> of 11, and "
    "the corrected index <<hcs:d>> of 11. Eq. A6, printed on the same page, gives "
    "$\\alpha(4) = (\\mu_1\\mu_3 - \\mu_2^2)/(\\mu_1\\mu_2 - \\mu_1^3)$, which is $P(1,5)/[P(1,4)P(1,3)]$: "
    "the denominator index is $n - 1$. The page reads Eq. A5 as a misprint of the index.",
    h=B["t1_hits"], m=B["t1_min_margin_rel"], w=B["t1_w1_margin"], ha=B["t1_hits_exact"],
    hc=B["t1_hits_f32"], a2=B["t1_a2_a5_printed"], b2=B["t1_b2_a5_printed"], hp=B["t1_hits_a5_printed"],
    hb=B["t1_a5_p10_best"], hps=B["t1_hits_a5_printed_scaled"], hcs=B["t1_hits_a5_corrected_scaled"])

# %% [markdown]
# ### R8 (first part). Table 1 is ill-conditioned
#
# The printed moments differ from the exact ones only by six-digit rounding, yet the nodes and weights
# they give differ from the exact Gauss quadrature of $f_0$ in the fourth digit.

# %%
say("Largest relative rounding of a printed moment: <<d:.2e>>. Largest relative shift of a node or "
    "weight of PD on the printed moments from the exact Gauss quadrature (generalised Laguerre, "
    "`roots_genlaguerre(3, 2)`/b): <<s:.4e>>, <<r:.1f>> times the input rounding (the page's "
    "threshold for calling it ill-conditioned: more than 10, CHOSEN). The printed $w_1$ = 0.0283736 sits "
    "<<w1:.3e>> from the exact weight of the largest node and the printed $r_3$ = 2.52914 <<r3:.3e>> from "
    "the smallest exact node, relative.",
    d=B["t1_rounding"], s=B["t1_shift"], r=B["t1_ratio"], w1=CV["t1_w1_printed_rel_shift"],
    r3=CV["t1_r3_printed_rel_shift"])

# %% [markdown]
# ### R2. Identities: the even moments exact, and the reduction to the conventional method
#
# These hold by construction; the page prints them with their round-off floor (DOP853 at rtol
# $10^{-12}$), and each has a break row that shows the check can fail.

# %%
say("QMOM moment ODE (PD at every call, $N = 3$, exact start), largest $|e_2|$ and $|e_4|$ over the "
    "<<n:d>> output times: below $10^{-10}$ (here <<e:.1e>>, the integrator floor). $\\mu_0$: below "
    "$10^{-13}$ (here <<z:.1e>>; structural, the weights never change). At 20 s the ODE gives "
    "$\\mu_2$ = <<m2:.10f>> and $\\mu_4$ = <<m4:.8f>>, Eqs. 13a and 14 give <<i2:.10f>> and "
    "<<i4:.8f>>. For the CHOSEN linear law ($c_0 = 0.1$, $c_1 = 0.05$), which has the "
    "form $a + br$ that Hulburt and Katz (1964) showed to give exact closure (McGraw, Eq. 3 and p. 256), three-node QMOM is exact for its transported moments in exact arithmetic. At 20 s the largest "
    "$|e_k(20)|$ for $k = 1..5$ is below $10^{-10}$ (here <<l:.1e>>).",
    n=C0.n_out, e=B["even_max"], z=B["mu0_max"], m2=B["even_mu2_t20"], m4=B["even_mu4_t20"],
    i2=CV["id_mu2_t20_eq13a"], i4=CV["id_mu4_t20_eq14"], l=B["lin_max"])

# %% [markdown]
# ### R3. Three-node QMOM against the exact moments, and McGraw's two statements
#
# McGraw (p. 260): "For example, in the case of $\mu_1$ a maximum error of just two parts per thousand
# is reached within the first 5 s of growth, followed by decreasing error with time for the remainder
# of the calculation period", which he calls "a possible result of quadrature accuracy being favored by
# the narrowing of the particle size distribution with time" (pp. 260, 262). The extreme of $e_1$ is the root of $de_1/dt$ (`find_roots`, 400-point
# scan on [0.02, 20] s, exactly one root asserted); the sign changes of $e_1$ are located and refined
# by a separate 400-point scan on [0.05, 20] s.

# %%
E = B["E_obj"]
ts = np.linspace(1e-3, 20.0, 401)
rt, wt = B["table_nodes"]
Et = M.Errors(C0, rt, wt)
fig, ax = plt.subplots(3, 1, figsize=(7, 7.5), sharex=True)
for a_, k in zip(ax, (5, 3, 1)):
    a_.plot(ts, [100 * E.e(t, k) for t in ts], "k-", label="QMOM, exact start")
    a_.plot(ts, [100 * Et.e(t, k) for t in ts], "C1--", label="QMOM, Table 1 start")
    d = F3[F3.moment == f"mu{k}"]
    a_.plot(d.t_s, d.percent_error, "o", ms=3, mfc="none", color="C0", label="McGraw Fig. 3 (DIGITISED)")
    a_.set_ylabel(f"% error of mu{k}")
ax[0].legend(fontsize=8)
ax[-1].set_xlabel("t (s)")
fig.tight_layout()
plt.show()
say("At the largest magnitude found, the signed error is $e_1$ = <<e:.6e>> at t = <<t:.4f>> s, the one "
    "interior root of $de_1/dt$ found by the scan on [0.02, 20] s. The scan on [0.05, 20] s finds "
    "<<nz:d>> sign change at t = <<z:.4f>> s, and $e_1(20)$ = <<e20:+.4e>>. So the maximum rounds to two parts per thousand at one significant "
    "digit (window [1.5e-3, 2.5e-3), CHOSEN reading; margins <<m1:.2e>> to the lower and <<m2:.2e>> to "
    "the upper end), it is reached within the first 5 s (margin <<mt:.3f>> s), and $|e_1|$ decreases "
    "from <<t:.2f>> s until <<z:.2f>> s, then grows again to 20 s. At 5 s, $e_1$ = <<e5:.4e>>. Fig. 3's "
    "$\\mu_1$ panel (calibration of the digitised panel) <<px:.2f>> px stand for $10^{-5}$ relative error, "
    "so $e_1(20)$ lies close to the zero line; the page does not read the sign change from the figure and "
    "does not call the statement contradicted. The last part of the fall is a passage through zero: past "
    "the paper's window the same run gives $e_1$ = <<e30:+.2e>> at 30 s and <<e100:+.1e>> at 100 s. The "
    "page does not test McGraw's reason.",
    e30=E.e(30.0, 1), e100=E.e(100.0, 1), e=B["q_e1_min"], t=B["q_e1_tmin"], nz=B["q_e1_nzero"], z=B["q_e1_zero_t"], e20=B["q_e1_t20"],
    m1=abs(B["q_e1_min"]) - 1.5e-3, m2=2.5e-3 - abs(B["q_e1_min"]), mt=5.0 - B["q_e1_tmin"], e5=B["q_e1_t5"],
    px=1e-5 * 100 * M.PANEL_PX["fig3_mu1"])
say("Start of the paper's run (reading A2). McGraw's run starts from Eq. 11, whose six-digit "
    "moments he lists in Table 1; he does not say whether the run used these rounded moments or exact ones. "
    "Against the <<n:d>> DIGITISED points of Fig. 3's $\\mu_5$ panel, the run from the printed Table 1 nodes "
    "fits at rms <<a:.2f>> px, the run from the exact Gauss nodes at <<b:.1f>> px (threshold 2 px and 5 px, "
    "CHOSEN; this rests on digitised points). What the start contributes at t = 0: the printed nodes and "
    "weights carry $\\mu_1$, $\\mu_3$, $\\mu_5$ at <<s1:.3e>>, <<s3:.3e>>, <<s5:.3e>> relative to the "
    "exact moments. From that start the largest $|e_1|$ is <<te:.6e>> at <<tt:.3f>> s and the sign change "
    "is at <<tz:.4f>> s, beside <<e:.6e>> and <<z:.4f>> s from the exact start; the page measures on the "
    "exact start.",
    n=B["fig3_n"], a=B["fig3_rms_tab"], b=B["fig3_rms_exact"], s1=B["t1_start_e"][1],
    s3=B["t1_start_e"][3], s5=B["t1_start_e"][5], te=abs(B["tab_e1_min"]), tt=B["tab_e1_tmin"],
    tz=B["tab_e1_zero_t"], e=abs(B["q_e1_min"]), z=B["q_e1_zero_t"])

# %% [markdown]
# ### R4. The Laguerre closure, and where QMOM beats it
#
# Eq. 10 with $\mu_0 = 1$ and Eq. 13a for $\mu_2$ closes the $\mu_1$ equation. Eqs. 9 as printed (p. 258)
# stop at $\mu_2$. For $\mu_3$-$\mu_5$ McGraw says that the first three moments fix the function, "in terms
# of which all of the other moments can be expressed" (p. 259); **reading A** takes the moments of the gamma
# density with the current $\mu_0$-$\mu_2$. **Reading B** is not McGraw's: it integrates $d\mu_k/dt = k k_2
# \mu_{k-2}$ (Eq. 2c with Eq. 8) for $k = 3, 4, 5$ with the Laguerre $\mu_1$ ($\mu_4$ is then exact).
# Hulburt and Katz (1964, Eqs. 3.14 and 3.15) compare the two for $\mu_3$ as a check of the closure.

# %%
lag, eL = B["lag_obj"]
r = np.linspace(0.01, 20, 800)
lam0 = 3.0
th0 = 1 / C0.b
from math import gamma as _G
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(r, M.f0(r, C0.b), "k:", label="t = 0 (Eq. 11)")
ax[0].plot(r, M.exact_density(r, 20.0, C0), "k-", label="exact, 20 s (Eq. B3)")
lamT, thT = B["lag_shape_t20"], B["lag_theta_t20"]
ax[0].plot(r, r ** (lamT - 1) * np.exp(-r / thT) / (_G(lamT) * thT ** lamT), "C3-.", label="Laguerre, 20 s")
ax[0].vlines(B["nodes_t20"], 0, 0.4 * E.w0 / E.w0.max(), color="C0", label="QMOM nodes, 20 s (height ~ weight)")
ax[0].set_xlabel("r (um)"); ax[0].set_ylabel("normalised density"); ax[0].legend(fontsize=7)
for k, c in ((1, "C0"), (3, "C1"), (5, "C2")):
    ax[1].semilogy(ts, [abs(eL(t, k)) for t in ts], "-", color=c, label=f"Laguerre (A), mu{k}")
    ax[1].semilogy(ts, [abs(E.e(t, k)) + 1e-16 for t in ts], "--", color=c, label=f"QMOM, mu{k}")
    if k > 1:   # mu1 is the same in both readings
        ax[1].semilogy(ts, [abs(B["lag_B_obj"](t, k)) for t in ts], ":", color=c, label=f"Laguerre (B), mu{k}")
ax[1].set_xlabel("t (s)"); ax[1].set_ylabel("|relative error|"); ax[1].set_ylim(1e-7, 1); ax[1].legend(fontsize=7, ncol=2)
fig.tight_layout()
plt.show()
say("At 20 s the Laguerre closure (reading A) gives $e_1$ = <<e1:+.4%>>, $e_3$ = <<e3:+.3%>>, $e_4$ = "
    "<<e4:+.2%>>, $e_5$ = <<e5:+.2%>> (shape <<lam:.4f>>; peak of the gamma density at <<pr:.4f>> um, "
    "of the exact density at <<er:.4f>> um). Reading B gives $e_3$ = <<b3:+.3%>> and $e_5$ = <<b5:+.3%>>. "
    "Against the <<n:d>> DIGITISED thin-curve points of Fig. 2, reading A lies within 3 px at <<ha:d>> "
    "(worst <<ma:.1f>> px, margin <<mga:.2f>> px), reading B at <<hb:d>> (nearest <<mb:.1f>> px). "
    "Reading B also leaves $\\mu_4$ exact, while the drawn $\\mu_4$ departs from the exact curve. So the drawn "
    "curves follow reading A, which is what the paper describes.",
    e1=B["lag_e1_t20"], e3=B["lag_e3_t20"], e4=B["lag_e4_t20"], e5=B["lag_e5_t20"],
    lam=B["lag_shape_t20"], pr=B["lag_peak_r"], er=CV["b3_peak_r_t20"], b3=B["lag_B_e3_t20"],
    b5=B["lag_B_e5_t20"], n=B["fig2_n"], ha=B["fig2_a_hits"], ma=B["fig2_a_maxpx"],
    mga=B["fig2_a_margin"], hb=B["fig2_b_hits"], mb=B["fig2_b_minpx"])
say("QMOM against Laguerre (reading A), both against the exact moments, from 0.05 s to 20 s: the "
    "smallest ratio $|e_3^L|/|e_3^Q|$ found is <<r3:.1f>> (at <<t3:.2f>> s) and the smallest "
    "$|e_5^L|/|e_5^Q|$ found is <<r5:.1f>> (at the window endpoint, 20 s). On $\\mu_1$ "
    "the Laguerre error is the smaller one until $|e_1^Q| = |e_1^L|$ at t = <<tc:.4f>> s "
    "(`find_roots`, <<nc:d>> crossing on [0.05, 20] s); at the QMOM extreme the ratio is <<rq:.3f>>, "
    "and the largest Laguerre $|e_1|$ (<<lm:.4e>> at <<lt:.2f>> s) is <<rm:.3f>> times the largest QMOM "
    "$|e_1|$. McGraw's \"much smaller than the errors encountered with the Laguerre closure method\" "
    "(p. 260) is supported for $\\mu_3$ and $\\mu_5$ of Fig. 2 by these smallest ratios on the window; on $\\mu_1$ "
    "the QMOM error is the smaller one after the crossing and 10 times smaller (the CHOSEN reading of "
    "\"much smaller\") from t = <<t10:.2f>> s.",
    r3=B["cmp_e3_min_ratio"], t3=B["cmp_e3_min_ratio_t"], r5=B["cmp_e5_min_ratio"], tc=B["cmp_cross_t"],
    nc=B["cmp_n_cross"], rq=B["cmp_ratio_at_qmin"], lm=B["lag_e1_absmax"], lt=B["lag_e1_tmax"],
    rm=B["cmp_ratio_maxima"], t10=B["cmp_e1_ratio10_t"])
say("**The same comparison with reading B.** QMOM transports $\\mu_3$ and $\\mu_5$, and reading A does not, so "
    "the ratios above change two things: the closure, and whether the moment is transported. With both "
    "transported (reading B) only the closure differs. The Laguerre error is then the smaller one until "
    "<<c3:.3f>> s on $\\mu_3$ and <<c5:.3f>> s on $\\mu_5$ (one crossing each on [0.05, 20] s). The smallest "
    "$|e_k^L|/|e_k^Q|$ on that window is <<m3:.3f>> on $\\mu_3$ (at <<t3:.2f>> s) and <<m5:.3f>> on $\\mu_5$ (at <<t5:.2f>> s), and at 20 s the "
    "ratio is <<r3:.2f>> and <<r5:.2f>>. A user who closes Eqs. 9 with Eq. 10 and integrates "
    "$\\mu_3$ and $\\mu_5$ gains these factors from QMOM at 20 s, not those of reading A.",
    c3=B["cmpB_e3_cross_t"], c5=B["cmpB_e5_cross_t"], m3=B["cmpB_e3_min_ratio"],
    m5=B["cmpB_e5_min_ratio"], r3=B["cmpB_e3_ratio_t20"], r5=B["cmpB_e5_ratio_t20"],
    t3=B["cmpB_e3_min_ratio_t"], t5=B["cmpB_e5_min_ratio_t"])

# %% [markdown]
# ### R5. DQMOM, QMOM and the closed form are one solution
#
# Three routes from the exact three-node start: the QMOM moment ODE with PD at every right-hand-side
# call, DQMOM by the $2N \times 2N$ solve of Marchisio and Fox's Eq. 11 at every call, and the closed
# form. Their gaps are at the integrator's tolerance: the gap from the closed form increases when the
# ODE tolerance is loosened.

# %%
say("Largest relative gap of DQMOM from QMOM over <<n:d>> times and $k = 1..5$: below $10^{-9}$ (here "
    "<<g:.1e>>); largest drift of a DQMOM weight: below $10^{-10}$ (here <<w:.1e>>). Largest gap of either "
    "ODE route from the closed form: below $10^{-10}$ (here <<c:.1e>>); at rtol $10^{-10}$ it is below "
    "$10^{-8}$ (here <<cl:.1e>>), so the gap follows the tolerance. Nodes at 20 s: <<r1:.6f>>, <<r2:.6f>>, "
    "<<r3:.6f>> um. For one internal coordinate and pure growth the three routes are one solution, "
    "as Marchisio and Fox's Eqs. 21-26 imply.",
    n=C0.n_out, g=B["dq_gap"], w=B["dq_w_drift"], c=B["cf_gap"], cl=B["cf_gap_loose"],
    r1=B["nodes_t20"][0], r2=B["nodes_t20"][1], r3=B["nodes_t20"][2])

# %% [markdown]
# ### R6. Marchisio and Fox, Section 4.1: power-law growth from a uniform start
#
# $G(\xi) = \xi^r$ with $r = 1, 0, -1$ (MF Eq. 23), $f(\xi; 0) = 1$ on [0, 1] (Eq. 24), $d_{32} =
# m_3/m_2$. For $r = 1$ and $r = 0$ the law is linear and QMOM is exact; for $r = -1$ it is the
# diffusion law. Section 4.1 presents the $d_{32}$ results in Fig. 1 (two nodes) without tabulating their values
# or the differences. The authors write, "The results for $d_{32}$ with $N = 3$ are identical to those
# shown in Fig. 1." (p. 51). In the nucleation discussion (Section 4.3,
# p. 54) they print the three-node abscissas of a uniform distribution on $0 \le \xi \le \varepsilon$ as
# $0.1127\varepsilon$, $0.5000\varepsilon$ and $0.8873\varepsilon$ (a nucleation-rate distribution, not the
# start of Section 4.1); the page compares them, at $\varepsilon = 1$, with the nodes of the uniform
# start of Eq. 24.

# %%
say("PD on $m_k = 1/(k+1)$ gives the nodes <<x:s>>, which round to the printed values at <<h:d>> of 3 "
    "(they are the Gauss-Legendre nodes $1/2 \\mp \\sqrt{15}/10$ and $1/2$ to <<gap:.1e>>: an identity). "
    "For $r = -1$ the largest relative $d_{32}$ error found on [$10^{-4}$, 4] is <<e2:.4e>> with two nodes (at "
    "t = <<t2:.4f>>) and <<e3:.4e>> with three (at t = <<t3:.4f>>). The largest gap between the two-node "
    "and three-node $d_{32}$ is <<ga:.3e>> in absolute terms, below 0.017 (half a pixel of Fig. 1; margin "
    "<<gm:.4f>>), and <<gr:.4e>> relative. For $r = 1$ and $r = 0$ two nodes give the exact $d_{32}$ "
    "to below $10^{-13}$ (here <<lg:.1e>>). So the two curves are identical at plot scale.",
    x=", ".join(f"{v:.6f}" for v in B["mf_nodes"]), h=B["mf_node_hits"], gap=B["mf_node_gap"],
    e2=B["mf_N2_err"], t2=B["mf_N2_tmax"], e3=B["mf_N3_err"], t3=B["mf_N3_tmax"], ga=B["mf_cmp_abs"],
    gm=0.017 - B["mf_cmp_abs"], gr=B["mf_cmp_rel"], lg=B["mf_lin_gap"])
say("Fig. 1's ordinate is labelled $d_{32}(t)/d_{32}(0)$, but its curves start near 0.75, which is "
    "$d_{32}(0)$ itself. Against the <<n:d>> DIGITISED curve points, $d_{32}(t)$ lies within 1.5 px at "
    "<<ha:d>> (worst <<ma:.2f>> px, margin <<mga:.2f>> px) and $d_{32}(t)/d_{32}(0)$ at <<hb:d>> (nearest "
    "<<mb:.1f>> px). This is a reading on digitised points: the curves match $d_{32}(t)$, and the label "
    "is read as a misprint.",
    n=B["mf1_n"], ha=B["mf1_a_hits"], ma=B["mf1_a_maxpx"], mga=B["mf1_a_margin"], hb=B["mf1_b_hits"],
    mb=B["mf1_b_minpx"])

# %% [markdown]
# ### R7. More nodes: the largest error falls over the tested ladder
#
# Marchisio and Fox: "the accuracy of the N-point quadrature representation ... will increase with
# increasing N" (p. 49). McGraw studies no other $N$. The ladder $N = 1$ to 8 (CHOSEN) starts from the PD
# nodes of the exact moments; for each $N$ the largest $|e_1|$ found is the maximum of $|e_1|$ at the
# derivative roots found on [0.02, 20] s and at 20 s. Two orders are printed. **Order against the exact reference**:
# $p_N = \ln(E_{N-1}/E_N)/\ln(N/(N-1))$ with $E_N$ the largest $|e_1|$ found for each tested $N$. **Self-convergence
# order** from three levels $N = 2, 4, 8$ (`observed_orders`, no reference); reported without a verdict.

# %%
Ns = list(C0.ladder)
vals = [B["lad_vals"][N] for N in Ns]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].loglog(Ns, vals, "ko-")
ax[0].set_xlabel("N"); ax[0].set_ylabel("max |e1| on (0, 20] s")
errs = B["pd_errs"]
okN = [N for N in errs if np.isfinite(errs[N]) and errs[N] > 0]
ax[1].semilogy(okN, [errs[N] for N in okN], "ks-")
ax[1].axvline(B["pd_first_fail"], color="C3", ls=":", label=f"first failure, N = {B['pd_first_fail']}")
ax[1].set_xlabel("N"); ax[1].set_ylabel("PD node error vs roots_genlaguerre"); ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()
for N in Ns:
    print(f"N = {N}: max |e1| = {B['lad_vals'][N]:.5e} at t = {B['lad_tmax'][N]:.4f} s"
          + (f", order against the exact reference {B['lad_orders'][N]:.4f}, "
             f"ln(E_(N-1)/E_N) = {B['lad_ln_ratio'][N]:.4f}" if N > 1 else ""))
say("The largest $|e_1|$ decreases strictly at <<nd:d>> of <<nt:d>> steps of the ladder. The order "
    "against the exact reference grows from <<o12:.3f>> ($N$ = 1 to 2) to <<o78:.4f>> ($N$ = 7 to 8; window "
    "[3.50, 3.68], CHOSEN; margins <<ml:.4f>> and <<mu:.4f>>) and is still rising at $N$ = 8 "
    "(no statement is made about its limit). The successive log ratios "
    "$\\ln(E_{N-1}/E_N)$ fall at <<lf:d>> of <<lfs:d>> steps, "
    "from <<l2:.3f>> ($N$ = 2) to <<l8:.3f>> ($N$ = 8). The self-convergence order from "
    "$N$ = 2, 4, 8 is <<so:.4f>> (the order against the exact reference on the same three levels: "
    "<<eo:.4f>>).",
    nd=B["lad_n_decreasing"], nt=len(Ns) - 1, o12=B["lad_orders"][2], o78=B["lad_order_78"],
    ml=B["lad_order_78"] - 3.50, mu=3.68 - B["lad_order_78"], so=B["lad_self_order"],
    eo=B["lad_exact_order_248"], lf=B["lad_ln_falling"], lfs=len(Ns) - 2,
    l2=B["lad_ln_ratio"][2], l8=B["lad_ln_ratio"][8])

# %% [markdown]
# ### R8. The PD algorithm in double precision
#
# Marchisio and Fox: "The numerical problem of finding roots of high-order polynomials is notoriously
# ill-conditioned" and "for most applications the value of N needed for accurate solutions is small enough to avoid
# ill conditioning" (p. 45). The page runs PD in double precision on the exact moments of $f_0$, with the
# CHOSEN mean scaling, for $N = 1$ to 12, and compares the nodes with `roots_genlaguerre`. PD fails at
# the first $N$ where an $\alpha(n)$ comes out non-positive or not finite (the products in $P$ underflow or
# overflow) or the node error exceeds $10^{-2}$.

# %%
print("N: largest relative node error (here, this machine)")
print("  ".join(f"{N}: {errs[N]:.1e}" for N in errs))
print("N: smallest |P(1,j)| in the PD recursion (mean scaling)")
print("  ".join(f"{N}: {B['pd_p1min'][N]:.1e}" for N in errs))
assert max(B["pd_prod_log10"]) < math.log10(5e-324)   # both products underflow, or the sentence below is not printed
say("Node error at $N = 3$: below $10^{-13}$ (here <<e3:.1e>>); the largest error for $N \\le 8$ is "
    "below $10^{-9}$ (here <<e8:.1e>>, over the $N$ where PD succeeds). With mean scaling, the first "
    "failure of double-precision PD for this distribution is at $N$ = <<ff:d>> under the page's criterion, "
    "where $|P(1,<<j1:d>>)|$ = <<p:.1e>> and $P(1,<<j:d>>) = 0$. That entry is the difference "
    "$P(1,<<j1:d>>)\\,P(2,<<j2:d>>) - P(1,<<j2:d>>)\\,P(2,<<j1:d>>)$; the $\\log_{10}$ of the two "
    "products, computed as $\\log_{10}|a| + \\log_{10}|b|$ from the finite double factors, are "
    "<<pa:.2f>> and <<pb:.2f>>, both below $\\log_{10}$ of the smallest positive double (<<lmin:.1f>>), so "
    "each product is 0 in double and $P(1,<<j:d>>) = 0$. This happens before any loss of accuracy shows "
    "in the nodes (error <<e8:.1e>> at $N$ = 8, where the smallest $|P(1,j)|$ is <<p8:.1e>>). Marchisio and "
    "Fox's remark concerns conditioning; the page did not measure the conditioning of PD. Without the mean "
    "scaling it fails at a smaller $N$.",
    e3=B["pd_err_N3"], e8=np.nanmax([errs[N] for N in range(1, 9)]), ff=B["pd_first_fail"],
    j=B["pd_zero_j"], j1=B["pd_zero_j"] - 1, j2=B["pd_zero_j"] - 2, p=B["pd_p_before_zero"],
    p8=B["pd_p1min"][8], pa=B["pd_prod_log10"][0], pb=B["pd_prod_log10"][1], lmin=math.log10(5e-324))

# %% [markdown]
# ### R9. How many first-order upwind cells match three nodes
#
# The same population balance solved on $n$ uniform cells of [0, 64] $\mu$m (CHOSEN), exact cell
# averages of $f_0$ at t = 0, exact in time. The
# largest $|e_1|$ on [17, 20] s for each grid is estimated from a 61-point scan that allows at most one
# sampled reversal, with bounded refinement for an interior scan maximum; the largest $|e_3|$ is taken over the output times, and
# where $|e_3|$ grows at every output time it sits at 20 s.

# %%
fv = B["fv"]
ns = list(C0.fv_ns)
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.loglog(ns, [fv[n]["e1max"] for n in ns], "o-", label="sectional, max |e1|")
ax.loglog(ns, [fv[n]["e3max"] for n in ns], "s-", label="sectional, max |e3|")
ax.loglog(ns, [fv[n]["e5max"] for n in ns], "^-", label="sectional, max |e5|")
for v, c, lab in ((abs(B["q_e1_min"]), "C0", "QMOM N = 3, mu1"), (abs(B["q_e3_min"]), "C1", "mu3"),
                  (B["q_e5_absmax"], "C2", "mu5")):
    ax.axhline(v, color=c, ls=":", label=lab)
ax.set_xlabel("cells n"); ax.set_ylabel("largest |relative error| on [0, 20] s"); ax.legend(fontsize=7)
fig.tight_layout()
plt.show()
for n in ns:
    print(f"n = {n:5d}: max|e1| {fv[n]['e1max']:.6e} at {fv[n]['e1tmax']:.3f} s, max|e3| {fv[n]['e3max']:.6e}, "
          f"max|e5| {fv[n]['e5max']:.6e}, max|mu0 - 1| {fv[n]['mu0']:.1e}")
qe1, qe3 = abs(B["q_e1_min"]), abs(B["q_e3_min"])
say("Mass of $f_0$ beyond 64 um at t = 0: <<tail:.1e>> of the total. $|e_3|$ grows at every output time "
    "on <<nm:d>> of <<ng:d>> grids.", tail=1 - M.gammainc(3.0, C0.b * C0.fv_rmax),
    nm=sum(fv[n]["e3_monotone"] for n in ns), ng=len(ns))
say("On every tested grid, the largest $|\\mu_0 - 1|$ at the output times is below $10^{-12}$ (here <<m0:.1e>>). The "
    "order of the largest $|e_1|$ against the exact reference from 3200 to 6400 cells is <<o:.5f>> "
    "(window [0.97, 1.03], CHOSEN; first order is what upwind gives); the self-convergence order from "
    "1600, 3200, 6400 is <<so:.5f>>. On $\\mu_1$, 400 cells give <<a:.4e>> and 800 give <<b:.4e>> "
    "against QMOM's <<q:.4e>>: the tested grids bracket the three-node error between 400 and 800 cells "
    "(relative margins <<ma:.3f>> and <<mb:.3f>>). On $\\mu_3$, 3200 cells give <<c:.4e>> and 6400 give <<d:.4e>> against QMOM's "
    "<<q3:.4e>>: bracketed between 3200 and 6400 cells (margins <<mc:.3f>> and <<md:.3f>>). On $\\mu_5$, 6400 cells "
    "leave <<r5:.2f>> times QMOM's largest $|e_5|$, so the ladder does not reach it; a first-order "
    "extrapolation would need about that factor more cells (extrapolated, not a claim). This compares "
    "with first-order upwind on this case only, not with sectional methods in general.",
    m0=B["fv_mu0_max"], o=B["fv_order"], so=B["fv_self_order"], a=fv[400]["e1max"], b=fv[800]["e1max"],
    q=qe1, ma=fv[400]["e1max"] / qe1 - 1, mb=1 - fv[800]["e1max"] / qe1, c=fv[3200]["e3max"],
    d=fv[6400]["e3max"], q3=qe3, mc=fv[3200]["e3max"] / qe3 - 1, md=1 - fv[6400]["e3max"] / qe3,
    r5=fv[6400]["e5max"] / B["q_e5_absmax"])

# %% [markdown]
# ## Validation
#
# - Every row of the independent check table (exact moments, Gauss nodes, Table 1 by PD, the QMOM and
#   Laguerre errors, the extremes, the Marchisio-Fox numbers, the ladder) agrees within its rtol before
#   the first result; the table includes the mass of Eq. B3 at 20 s against the substitution form.
# - The exact moments by Gauss-Legendre against adaptive quadrature (Implementation).
# - The identities of R2 and R5 with their integrator floor and a looser-tolerance companion.
# - The sectional route keeps sampled $\mu_0$ within the stated tolerance and gives near-first-order
#   convergence of the peak $|e_1|$ on the finest grids (R9).
# - Each non-structural claim has a break row that moves it (below).

# %%
def derive(R):
    """Scalar claim inputs from a study result (studies not run leave their names out)."""
    D = {}

    def put(name, key, f=float):
        if key in R and R[key] is not None:
            D[name] = f(R[key])

    put("c1_table1_hits", "t1_hits", int)
    put("c1_w1_margin", "t1_w1_margin")
    put("c2_hits_exact", "t1_hits_exact", int)
    put("c1_a5_printed_hits", "t1_hits_a5_printed", int)
    put("c1_a5_printed_hits_scaled", "t1_hits_a5_printed_scaled", int)
    put("c1_a5_p10_best", "t1_a5_p10_best", int)
    put("c2_hits_float32", "t1_hits_f32", int)
    put("c3_shift", "t1_shift")
    put("c3_ratio", "t1_ratio")
    put("c4_mf_node_hits", "mf_node_hits", int)
    put("ref_gap", "ref_gap")
    put("c5_even_max", "even_max")
    put("c5_mu0_max", "mu0_max")
    put("c6_mu2_t20", "even_mu2_t20")
    put("c6_mu4_t20", "even_mu4_t20")
    put("c7_lin_max", "lin_max")
    if "q_e1_min" in R:
        D["c8_e1_absmax"] = abs(float(R["q_e1_min"]))
        D["c8_e1_absmax_window"] = D["c8_e1_absmax"]
        D["c8_tmax"] = float(R["q_e1_tmin"])
        D["c8_tmax_window"] = D["c8_tmax"]
        D["c8_n_extreme"] = int(R["q_e1_nextreme"])
        D["c9_n_sign"] = int(R["q_e1_nzero"])
        D["c9_zero_t"] = float(R["q_e1_zero_t"])
        D["c9_zero_window"] = D["c9_zero_t"]
        D["c9_e1_t20"] = float(R["q_e1_t20"])
        D["c8_e1_t5"] = float(R["q_e1_t5"])
        for k in (1, 3, 4, 5):
            D[f"c12_lag_e{k}_t20"] = float(R[f"lag_e{k}_t20"])
        D["c13_e3_min_ratio"] = float(R["cmp_e3_min_ratio"])
        D["c13_e3_min_ratio_window"] = D["c13_e3_min_ratio"]
        D["c13_e5_min_ratio"] = float(R["cmp_e5_min_ratio"])
        D["c13_e5_min_ratio_window"] = D["c13_e5_min_ratio"]
        D["c13_e1_ratio10_t"] = float(R["cmp_e1_ratio10_t"])
        D["c13_n_cross"] = int(R["cmp_n_cross"])
        D["c13_cross_t"] = float(R["cmp_cross_t"])
        D["c13_cross_window"] = D["c13_cross_t"]
        D["c13_ratio_maxima"] = float(R["cmp_ratio_maxima"])
        D["c22_q_e1"] = abs(float(R["q_e1_min"]))
        D["c22_q_e3"] = abs(float(R["q_e3_min"]))
        D["r9_q_e5"] = float(R["q_e5_absmax"])
    for k in (3, 5):
        put(f"c13b_e{k}_min_ratio", f"cmpB_e{k}_min_ratio")
        put(f"c13b_e{k}_n_cross", f"cmpB_e{k}_n_cross", int)
        put(f"c13b_e{k}_cross_t", f"cmpB_e{k}_cross_t")
        put(f"c13b_e{k}_ratio_t20", f"cmpB_e{k}_ratio_t20")
    if "fig3_rms_tab" in R:
        D["c10_rms_table_start"] = R["fig3_rms_tab"]
        D["c10_rms_exact_start"] = R["fig3_rms_exact"]
        D["c11_reading_a_hits"] = int(R["fig2_a_hits"])
        D["c11_reading_b_hits"] = int(R["fig2_b_hits"])
        D["c17_d32_hits"] = int(R["mf1_a_hits"])
        D["c17_normalised_hits"] = int(R["mf1_b_hits"])
    put("c14_dq_gap", "dq_gap")
    put("c14_w_drift", "dq_w_drift")
    put("c15_cf_gap", "cf_gap")
    put("c15_cf_gap_loose", "cf_gap_loose")
    put("c16_n2_vs_n3_abs", "mf_cmp_abs")
    put("c16_n2_vs_n3_rel", "mf_cmp_rel")
    if "lad_vals" in R:
        D["c18_n_decreasing"] = int(R["lad_n_decreasing"])
        D["c18_order_78"] = float(R["lad_order_78"])
        D["c18_order_78_window"] = D["c18_order_78"]
        D["c18_self_order"] = float(R["lad_self_order"])
        D["c18_e1max_n8"] = float(R["lad_vals"][8])
        D["c18_ln_ratio_n2"] = float(R["lad_ln_ratio"][2])
        D["c18_ln_ratio_n8"] = float(R["lad_ln_ratio"][8])
        D["c18_ln_falling"] = int(R["lad_ln_falling"])
    if "pd_errs" in R:
        D["c19_err_n3"] = float(R["pd_err_N3"])
        D["c19_err_le8"] = float(np.nanmax([R["pd_errs"][N] for N in range(1, 9)]))   # PD runs that succeed
        D["c19_first_fail"] = int(R["pd_first_fail"])
        # log10 keeps the tiny products above the regression floor; 5e-324 is the smallest double
        D["c19_p1min_n8_log10"] = math.log10(max(R["pd_p1min"][8], 5e-324))
        if R["pd_zero_j"] is not None:
            D["c19_p1_zero_j"] = int(R["pd_zero_j"])
            D["c19_p_before_zero_log10"] = math.log10(max(R["pd_p_before_zero"], 5e-324))
            D["c19_prod_a_log10"], D["c19_prod_b_log10"] = R["pd_prod_log10"]
    if "fv" in R:
        f = R["fv"]
        D["c20_mu0_max"] = float(R["fv_mu0_max"])
        D["c21_order"] = float(R["fv_order"])
        D["c21_order_window"] = D["c21_order"]
        if "fv_self_order" in R:
            D["c21_self_order"] = float(R["fv_self_order"])
        for n, k in ((400, 1), (800, 1), (3200, 3), (6400, 3), (6400, 5)):
            if n in f:
                D[f"c22_fv_e{k}_{n}"] = float(f[n][f"e{k}max"])
    if "c22_q_e1" in D and "c22_fv_e1_400" in D:
        D["c22_e1_bracket"] = int(D["c22_fv_e1_400"] > D["c22_q_e1"] > D["c22_fv_e1_800"])
        D["c22_e3_bracket"] = int(D["c22_fv_e3_3200"] > D["c22_q_e3"] > D["c22_fv_e3_6400"])
    return D


D0 = derive(B)
V = lambda r: dict(rtol=r)   # noqa: E731
SPEC = [  # (name, kind, options); kinds: value, bound, exact, structural
    ("c1_table1_hits", "exact", dict(margin=B["t1_min_margin_rel"],
                                    min_margin=1e-3, note="of 11 entries, at half a unit; margin in half units")),
    ("c1_w1_margin", "value", V(1e-3)),
    ("c2_hits_exact", "exact", dict(note="exact moments, of 11")),
    ("c1_a5_printed_hits", "exact", dict(note="Eq. A5 as printed, P(1,0) = 1, no scaling, of 11")),
    ("c1_a5_printed_hits_scaled", "exact", dict(note="Eq. A5 as printed under the mean scaling, of 11")),
    ("c1_a5_p10_best", "exact", dict(note="best of 34 choices of P(1,0), Eq. A5 as printed, of 11")),
    ("c2_hits_float32", "exact", dict(note="exact moments rounded to float32, of 11")),
    ("c3_shift", "value", V(1e-6)),
    ("c3_ratio", "bound", dict(min=10.0, basis="chosen", note="ill-conditioned when a node or weight moves more than 10 times the moment rounding")),
    ("c4_mf_node_hits", "exact", dict(note="of the 3 printed MF p. 54 nodes")),
    ("ref_gap", "bound", dict(max=1e-13, basis="tolerance", note="Gauss-Legendre against quad_vec, epsrel 1e-14")),
    ("c5_even_max", "bound", dict(max=1e-10, basis="identity", note="mu2, mu4 exact; floor DOP853 rtol 1e-12")),
    ("c5_mu0_max", "structural", dict(max=1e-13, basis="identity", note="weights fixed: mu0 exact by construction")),
    ("c6_mu2_t20", "value", V(1e-11)),
    ("c6_mu4_t20", "value", V(1e-11)),
    ("c7_lin_max", "bound", dict(max=1e-10, basis="identity", note="linear law: QMOM is the conventional method of moments")),
    ("c8_e1_absmax", "value", V(1e-7)),
    ("c8_e1_absmax_window", "bound", dict(min=1.5e-3, max=2.5e-3, basis="chosen", note="'two parts per thousand' at one significant digit")),
    ("c8_tmax", "value", V(1e-4)),
    ("c8_tmax_window", "bound", dict(max=5.0, basis="chosen", note="'within the first 5 s'")),
    ("c8_n_extreme", "exact", dict(note="interior extremes of e1 on (0, 20] s")),
    ("c9_n_sign", "exact", dict(note="sign changes of e1 on (0, 20] s")),
    ("c9_zero_t", "value", V(1e-6)),
    ("c9_zero_window", "bound", dict(min=19.0, max=20.0, basis="chosen", note="the sign change shortly before 20 s")),
    ("c9_e1_t20", "value", V(1e-5)),
    ("c8_e1_t5", "value", V(1e-6)),
    ("c10_rms_table_start", "bound", dict(max=2.0, basis="chosen", note="reading A2 on DIGITISED Fig. 3 mu5, px")),
    ("c10_rms_exact_start", "bound", dict(min=5.0, basis="chosen", note="reading A2 on DIGITISED Fig. 3 mu5, px")),
    ("c11_reading_a_hits", "exact", dict(margin=B["fig2_a_margin"], min_margin=0.1, note="of 12 DIGITISED Fig. 2 points within 3 px")),
    ("c11_reading_b_hits", "exact", dict(margin=B["fig2_b_margin"], min_margin=0.1, note="of 12 DIGITISED Fig. 2 points within 3 px")),
    ("c12_lag_e1_t20", "value", V(1e-8)),
    ("c12_lag_e3_t20", "value", V(1e-8)),
    ("c12_lag_e4_t20", "value", V(1e-8)),
    ("c12_lag_e5_t20", "value", V(1e-8)),
    ("c13_e3_min_ratio", "value", V(1e-5)),
    ("c13_e3_min_ratio_window", "bound", dict(min=10.0, basis="chosen", note="'much smaller'")),
    ("c13_e5_min_ratio", "value", V(1e-5)),
    ("c13_e5_min_ratio_window", "bound", dict(min=10.0, basis="chosen", note="'much smaller'")),
    ("c13_e1_ratio10_t", "value", V(1e-6)),
    ("c13_n_cross", "exact", dict(note="crossings of |e1 QMOM| and |e1 Laguerre| on [0.05, 20] s")),
    ("c13_cross_t", "value", V(1e-6)),
    ("c13_cross_window", "bound", dict(min=0.95, max=1.02, basis="chosen", note="crossing near 1 s")),
    ("c13_ratio_maxima", "value", V(1e-6)),
    ("c13b_e3_min_ratio", "value", V(1e-5)),
    ("c13b_e3_n_cross", "exact", dict(note="crossings of |e3 QMOM| and |e3 Laguerre|, mu3 integrated (reading B), on [0.05, 20] s")),
    ("c13b_e3_cross_t", "value", V(1e-6)),
    ("c13b_e3_ratio_t20", "value", V(1e-6)),
    ("c13b_e5_min_ratio", "value", V(1e-5)),
    ("c13b_e5_n_cross", "exact", dict(note="crossings of |e5 QMOM| and |e5 Laguerre|, mu5 integrated (reading B), on [0.05, 20] s")),
    ("c13b_e5_cross_t", "value", V(1e-6)),
    ("c13b_e5_ratio_t20", "value", V(1e-6)),
    ("c14_dq_gap", "bound", dict(max=1e-9, basis="tolerance", note="DOP853 rtol 1e-12")),
    ("c14_w_drift", "bound", dict(max=1e-10, basis="tolerance", note="DOP853 rtol 1e-12")),
    ("c15_cf_gap", "bound", dict(max=1e-10, basis="tolerance", note="DOP853 rtol 1e-12")),
    ("c15_cf_gap_loose", "bound", dict(max=1e-8, basis="tolerance", note="DOP853 rtol 1e-10")),
    ("c16_n2_vs_n3_abs", "bound", dict(max=0.017, basis="chosen", note="half a pixel of MF Fig. 1")),
    ("c16_n2_vs_n3_rel", "value", V(1e-6)),
    ("c17_d32_hits", "exact", dict(margin=B["mf1_a_margin"], min_margin=0.1, note="of 10 DIGITISED MF Fig. 1 points within 1.5 px")),
    ("c17_normalised_hits", "exact", dict(margin=B["mf1_b_margin"], min_margin=0.1, note="of 10 DIGITISED MF Fig. 1 points within 1.5 px")),
    ("c18_n_decreasing", "exact", dict(note="of 7 ladder steps")),
    ("c18_order_78", "value", V(1e-4)),
    ("c18_order_78_window", "bound", dict(min=3.50, max=3.68, basis="chosen", note="order against the exact reference, pre-asymptotic")),
    ("c18_self_order", "value", V(1e-3)),
    ("c18_e1max_n8", "value", V(1e-5)),
    ("c18_ln_ratio_n2", "value", V(1e-4)),
    ("c18_ln_ratio_n8", "value", V(1e-3)),
    ("c18_ln_falling", "exact", dict(note="steps N = 3..8 at which ln(E_(N-1)/E_N) falls, of 6")),
    ("c19_err_n3", "bound", dict(max=1e-13, basis="tolerance", note="double-precision PD")),
    ("c19_err_le8", "bound", dict(max=1e-9, basis="tolerance", note="double-precision PD, N <= 8")),
    ("c19_first_fail", "exact", dict(note="first failing N, mean scaling")),
    ("c19_p1_zero_j", "exact", dict(note="first j with P(1,j) = 0 at the first failing N")),
    ("c19_p1min_n8_log10", "value", V(1e-6)),
    ("c19_p_before_zero_log10", "value", V(1e-6)),
    ("c19_prod_a_log10", "value", V(1e-6)),
    ("c19_prod_b_log10", "value", V(1e-6)),
    ("c20_mu0_max", "bound", dict(max=1e-12, basis="identity", note="conservative upwind, no outflow loss on [0, 64] um")),
    ("c21_order", "value", V(1e-3)),
    ("c21_order_window", "bound", dict(min=0.97, max=1.03, basis="theory", note="first-order upwind")),
    ("c21_self_order", "value", V(1e-3)),
    ("c22_fv_e1_400", "value", V(1e-6)),
    ("c22_fv_e1_800", "value", V(1e-6)),
    ("c22_fv_e3_3200", "value", V(1e-6)),
    ("c22_fv_e3_6400", "value", V(1e-6)),
    ("c22_fv_e5_6400", "value", V(1e-6)),
    ("c22_q_e3", "value", V(1e-6)),
    ("r9_q_e5", "value", V(1e-6)),
    ("c22_e1_bracket", "exact", dict(margin=min(D0["c22_fv_e1_400"] / D0["c22_q_e1"] - 1, 1 - D0["c22_fv_e1_800"] / D0["c22_q_e1"]),
                                    min_margin=0.05, note="1 when 400 cells are worse and 800 better than QMOM on mu1")),
    ("c22_e3_bracket", "exact", dict(margin=min(D0["c22_fv_e3_3200"] / D0["c22_q_e3"] - 1, 1 - D0["c22_fv_e3_6400"] / D0["c22_q_e3"]),
                                    min_margin=0.05, note="1 when 3200 cells are worse and 6400 better than QMOM on mu3")),
]


def register(name, kind, opt):
    """Register one claim from the baseline results."""
    x = D0[name]
    if kind == "value":
        claims.value(name, x, **opt)
    elif kind == "bound":
        claims.bound(name, x, **opt)
    elif kind == "structural":
        claims.bound(name, x, structural=True, **opt)
    else:
        claims.exact(name, int(x), **opt)


for spec in SPEC:
    register(*spec)

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("Eq. A5 as printed (P(1,n-2)) in Table 1 and the PD scan", replace(C0, a5="printed"), ("tables", "pd")),
    ("Table 1 readings fed the printed moments", replace(C0, c2_exact_input="printed", c2_f32_input="printed"), ("tables",)),
    ("exact moments rounded to 9 digits in place of the printed ones", replace(C0, c3_digits=9), ("tables",)),
    ("conditioning measured on the round-trip moments, not the nodes", replace(C0, c3_shift_on="moments"), ("tables",)),
    ("MF p. 54 nodes from N = 2", replace(C0, mf_nodes_N=2), ("tables",)),
    ("reference rule with 6 Gauss points per panel", replace(C0, gl_n=6), ("ref",)),
    ("growth law k'/r^2 (k' = 3.9) in the identity study", replace(C0, even_law=("cube", 3.9)), ("even",)),
    ("c2 = -1e-3 added to the linear law", replace(C0, lin_c2=-1e-3), ("lin",)),
    ("N = 2 in the main run", replace(C0, N=2), ("tables", "qmom", "fv")),
    ("N = 1 in the main run", replace(C0, N=1), ("tables", "qmom")),
    ("N = 4 in the main run", replace(C0, N=4), ("tables", "qmom")),
    ("Fig. 3 'Table 1 start' scored with the exact start", replace(C0, tab_start="exact"), ("fig",)),
    ("Fig. 3 'exact start' scored with the Table 1 start", replace(C0, exact_start="table"), ("fig",)),
    ("Fig. 2 reading A scored with the moment ODEs", replace(C0, lag_reading_a="ode"), ("fig",)),
    ("Fig. 2 reading B scored with the gamma moments", replace(C0, lag_reading_b="gamma"), ("fig",)),
    ("MF Fig. 1 'd32' scored as d32/d32(0)", replace(C0, mf_reading_a="normalised"), ("fig",)),
    ("MF Fig. 1 'normalised' scored as d32", replace(C0, mf_reading_b="d32"), ("fig",)),
    ("mu2 frozen at mu2(0) inside Eq. 10", replace(C0, lag_frozen_mu2=True), ("tables", "qmom")),
    ("DQMOM route only: G evaluated at w xi", replace(C0, dq_g_at_wxi=True), ("dq",)),
    ("DQMOM route only: source rows with (k + 1) for k", replace(C0, dq_src_kplus1=True), ("dq",)),
    ("MF comparison of N = 1 with N = 3", replace(C0, mf_cmp=(1, 3)), ("mf",)),
    ("Eq. A5 of the as-printed reading replaced by the corrected index", replace(C0, a5_reading="corrected"), ("tables",)),
    ("Eq. A10 without the square (ladder, PD scan and the QMOM ODE of R5)", replace(C0, a10_square=False), ("lad", "pd", "dq")),
    ("PD without the mean scaling", replace(C0, pd_scale=False), ("pd",)),
    ("sensitivity: PD scaling length 3 times the mean", replace(C0, pd_scale_by=3.0), ("pd",)),
    ("sectional domain [0, 20] um, n = 500, 1000", replace(C0, fv_rmax=20.0, fv_ns=(500, 1000)), ("fv",)),
    ("sectional route only: growth constant 1 % low", replace(C0, fv_k2_factor=0.99), ("fv",)),
    ("sectional self-convergence order on the coarse levels 100, 200, 400", replace(C0, fv_self_levels=(100, 200, 400)), ("fv",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_t = time.time()
BREAK = []
for row, cfg, only in ROWS:
    try:
        Rb = M.run(cfg, only, data=DATA, cache=CACHE)[0]
    except (RuntimeError, FloatingPointError) as exc:   # reported, never silent
        print(f"{row}: study raised {type(exc).__name__}: {exc}")
        Rb = {}
    Db = derive(Rb)
    for name, kind, opt in SPEC:
        if name in Db:
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _t

# %%
by_row = {}
for r_, m_, x_, c_ in BREAK:
    by_row.setdefault(r_, []).append((m_, x_, c_))
print(f"{'injected defect':<64} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for m_, x_, c_ in by_row.get(r_, []) if c_]
    ex = "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:2])
    print(f"{r_[:64]:<64} {len(hit):6d}  {ex}")
_caught = {m_ for r_, m_, x_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}")
print("structural (no row can move it): c5_mu0_max, mu0 of fixed-weight QMOM")
print(f"\nrun time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items())
      + ")")

# %% [markdown]
# ### Results summary

# %%
say("**Summary.** Table 1: <<h:d>> of 11 entries from the printed moments with Eq. A5 corrected "
    "(<<hp:d>> of 11 as printed). Identities: $\\mu_0$, $\\mu_2$, $\\mu_4$ exact to the integrator floor "
    "(below $10^{-10}$); QMOM, DQMOM and the closed form agree to below $10^{-10}$. With the exact Gauss start, "
    "the scan finds a maximum absolute $\\mu_1$ relative error of <<e:.4e>> at <<t:.3f>> s and a sign change "
    "at <<z:.3f>> s. QMOM against Laguerre: with the Laguerre $\\mu_3$ and $\\mu_5$ taken from the gamma "
    "density, the smallest Laguerre-to-QMOM error ratios from 0.05 to 20 s are "
    "<<r3:.1f>> on $\\mu_3$ and <<r5:.1f>> on $\\mu_5$; with them integrated from their own moment equations, "
    "the Laguerre error is the smaller one until <<b3:.2f>> s and <<b5:.2f>> s, and at 20 s it is <<s3:.1f>> and "
    "<<s5:.1f>> times the QMOM error; on $\\mu_1$ the scan finds a crossover at about "
    "<<tc:.3f>> s, after which QMOM has the smaller error in the comparison. "
    "Node ladder: order against the exact reference <<o:.3f>> at $N$ = 7 to 8, still rising; PD fails at "
    "$N$ = <<ff:d>>. The tested first-order upwind grids bracket the three-node error between 400 and 800 cells on "
    "$\\mu_1$ and between 3200 and 6400 cells on $\\mu_3$.",
    h=B["t1_hits"], hp=B["t1_hits_a5_printed"],
    e=abs(B["q_e1_min"]), t=B["q_e1_tmin"], z=B["q_e1_zero_t"], r3=B["cmp_e3_min_ratio"],
    r5=B["cmp_e5_min_ratio"], b3=B["cmpB_e3_cross_t"], b5=B["cmpB_e5_cross_t"],
    s3=B["cmpB_e3_ratio_t20"], s5=B["cmpB_e5_ratio_t20"], tc=B["cmp_cross_t"], o=B["lad_order_78"], ff=B["pd_first_fail"])

# %% [markdown]
# **What the page does not claim.** That the QMOM error decreases monotonically to 20 s, or that it is
# below the Laguerre error at every time (on $\mu_1$, and on $\mu_3$ and $\mu_5$ with reading B, it is not). That QMOM beats sectional methods in general: only
# first-order upwind on this case is compared. Exponential convergence in $N$. That QMOM and DQMOM
# differ for this case. Any Marchisio-Fox Fig. 1 value as normalised. Any value for McGraw's integrator,
# for $k_1$ or for a diffusion coefficient. That Figs. 2-3 were computed from the exact moments:
# whether the paper used rounded or exact ones is a reading on digitised points (R3). Anything about aggregation, breakage or
# nucleation.

# %% [markdown]
# ## What pymrm adds
#
# Little, and the page says so. The moment methods (QMOM, DQMOM, the PD algorithm, the Laguerre
# closure) are NumPy and SciPy; pymrm has no moment-method operator. pymrm supplies the sectional route
# of R9 (`construct_convflux_upwind` and `construct_div`, one constant operator assembled once and
# integrated exactly in time), which gives the comparison of sectional grid sizes against three-node QMOM accuracy, and the checks:
# `find_roots` for the crossings and selected error extrema, and `observed_orders` for the
# self-convergence orders of the node ladder and the sectional ladder. Beyond that the page reproduces McGraw's case and tests his statements.

# %% [markdown]
# ## Reuse
#
# - **Another growth law:** `M.qmom_ode`, `M.dqmom_ode` and the closed form `M.qmom_closed` know the laws
#   `("diff",)` ($k_2/r$), `("lin", c0, c1)` ($c_0 + c_1 r$; $c_1 = 0$ is a constant rate, the
#   free-molecular case) and `("cube", kp)` ($k'/r^2$). For your own law add a branch to `phi` in
#   `model.py`, and one to `characteristic` for the closed form, which holds for pure growth. Evaporation
#   is covered only until the first droplet of the start reaches zero radius: QMOM does not remove that droplet from the
#   count, and the code gives no warning at that point. A start that reaches down to zero radius, like McGraw's, loses
#   droplets as soon as evaporation begins, except when the rate is proportional to $r$. `M.laguerre` implements the Laguerre closure for $\phi = k_2/r$ and McGraw's start
#   only; it raises for other laws. For a law $c_0 + c_1 r$ QMOM is the exact method of moments (R2).
# - **Another start:** give its moments $\mu_0$ to $\mu_{2N-1}$ to `M.pd` (mean scaling on) and check `ok`
#   in the result. The largest usable $N$ depends on the distribution, and R8 tested one start only. `ok`
#   is False when PD breaks down; then take a smaller $N$. For a start with fewer than $N$ distinct sizes it is usually False, but
#   round-off can leave it True: the extra node then has a weight near zero and a radius without meaning. `ok` does not warn of digits lost in the nodes, which comes first for
#   narrow distributions.
# - **Nucleation, aggregation or breakage:** these can change the weights and require source terms. Marchisio and
#   Fox's Eq. 11 (Eq. 67 in matrix form) is the linear system for the DQMOM source coefficients. It can be solved only
#   while the nodes are defined and distinct. For repeated nodes they find that small perturbations in the matrix often
#   suffice (p. 49). For nucleation into a system without particles they are not at the start;
#   Marchisio and Fox (p. 54) describe two ways to begin. This page does not test that.
# - **Related pages:** `J2.1` (the Laguerre closure of Hulburt and Katz with nucleation), `J2.6`
#   (Smoluchowski coagulation) and `J2.7` (drop breakage and coalescence), both solved size by size and not with
#   quadrature nodes.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

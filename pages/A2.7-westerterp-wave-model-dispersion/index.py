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
# title: "Westerterp, Dil'man and Kronberg (1995): the wave model for longitudinal dispersion, tested term by term on the laminar tube reactor"
# description: "Two first-order equations replace the axial dispersion equation. Judged against the resolved laminar tube, the reaction rate in the flux equation carries most of the gain in the mixing-cup outlet of a fast first-order reaction; the flux derivatives pay at slow reaction and high conversion."
# categories: [sec:A, struct:S5, struct:S6, tier:T2, data:tier6]
# date: 2026-12-23
# ---
#
# # Westerterp, Dil'man and Kronberg (1995): the wave model for longitudinal dispersion, tested term by term on the laminar tube reactor
#
# **Catalog ID:** `A2.7` · **Structures:** `S5`, `S6` · **Tier:** T2
#
# The paper replaces the axial dispersion equation by two first-order equations, one for the mean
# concentration and one for the dispersion flux, with conditions at the inlet only. It prints the three
# constants for laminar flow in a tube, and no solution, table or figure. This page solves the model for an
# isothermal tube reactor and judges it, one term at a time, against the paper's own starting point, the
# resolved tube of Eq. 3.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.11"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "A2.7-westerterp-wave-model-dispersion"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, ConvFluxTVD, construct_coefficient_matrix,
# compute_boundary_values, newton, checks.find_roots, checks.observed_orders.
import contextlib
import io
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_claims, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}
COLOR = {"tube": "black", "disp": "#0072B2", "rateonly": "#009E73", "norate": "#CC79A7", "wave": "#D55E00", "plug": "0.55"}
LABEL = {"tube": "tube, Eq. 3", "disp": "Taylor-Aris, Eqs. 1-2", "rateonly": "rate in the coefficient",
         "norate": "wave model, rate term off", "wave": "wave model, Eqs. 21-22", "plug": "plug flow"}


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


def up(x, digits=1):
    """Round upward, for bounds in prose."""
    return np.ceil(x * 10 ** digits) / 10 ** digits


def down(x, digits=1):
    """Round downward, for bounds in prose."""
    return np.floor(x * 10 ** digits) / 10 ** digits


# %% [markdown]
# ## Background
#
# Fluid near the axis of a tube runs ahead of fluid near the wall, and radial diffusion exchanges the two.
# Taylor (1953) showed that at long times this spreads a tracer as if by diffusion, with a coefficient that
# follows from the velocity profile (`A2.3`). Engineers put that coefficient in the axial dispersion
# equation with Danckwerts' boundary conditions (`A2.1`), the "SDM" of the paper, and use it for reactors.
#
# The paper lists what is wrong with that. The dispersion equation lets a signal travel at infinite speed and
# upstream, needs a condition at the outlet, and "may provide a fair description in one situation, but may be completely
# inadequate in another" (p. 2014). Its coefficient
# comes to depend on the problem, "chemical reaction rates" included (p. 2014, with earlier work by
# Carbonell and McCoy and by Nigam and Vasudeva). **That Taylor-Aris dispersion fails in a reactor with a fast
# reaction was therefore known before 1995**: the paper's reference list also has Wissler (1969), "On the
# Applicability of the Taylor-Aris Axial Diffusion Model to Tubular Reactor Calculations", and Kulkarni and
# Vasudeva (1976), "On the Models for Laminar Flow Tubular Reactor". For a source term that does not depend on
# the concentration the wave equations are not new either: Smith (1981) derived them "with the same
# coefficients" (p. 2022).
#
# The paper states that its model "is more exact than the commonly used dispersion model" (p. 2022), that its
# parameters are "universal for a given system" (p. 2023), and that the treatment "does not specify the region
# of validity" (p. 2023). It expects the simplest form to serve where dispersion "is dominated by one spatial
# scale of flow nonuniformities" (pp. 2023-2024), as in the tube of this page. It leaves the demonstration to later articles.
# The sequel of the same year (Westerterp, Dil'man, Kronberg and Benneker, AIChE J. 41, 2029, 1995) prints the closed
# solution of the wave model for a first-order reaction (Eqs. 11 and 12), plots it for the laminar tube beside the
# dispersion model (Fig. 1), and shows that for a fast reaction it becomes a combination of two plug flows with the two
# wave speeds (p. 2032). It does not compare them with the resolved tube. Kronberg, Benneker and
# Westerterp (AIChE J. 42, 3133, 1996) made it for the laminar tubular reactor. They compare the wave model
# with the resolved tube for first- and second-order reactions, and state that for arbitrary rate constants and
# a conversion of 99 % the error in the bulk concentration "does not exceed 8.7%" for the first order and
# "16.7% for a second-order reaction" (p. 3134), and that the dispersion model "gives adequate results only if
# $\alpha_{1,2} \le 15$", with $\alpha = ka^2/D$ (p. 3137). This page recomputes that comparison from Eq. 3 of the 1995 paper. It adds
# which term of the flux equation brings the gain, the comparison with a dispersion model that has the reaction
# rate in its coefficient, the error as a fraction of the feed and the constant of the refined equation. It
# claims no more for these than that they are not in the three papers read.

# %% [markdown]
# ## The published model
#
# | eq. | page | equation | here |
# |---|---|---|---|
# | 3, 4 | 2016 | $c_t + u\,c_x = D\,(c_{rr} + c_r/r)$, $u = 2\bar u(1 - r^2/a^2)$, $c_r = 0$ at $r = 0, a$ | the tube, taken as truth; $q$ is added as in Eq. 19 |
# | 1 | 2013 | $\bar c_t + \bar u\,\bar c_x + q(\bar c) = D_e\,\bar c_{xx}$ | Taylor-Aris dispersion |
# | 2 | 2013 | $\bar u\bar c_0 = \bar u\bar c - D_e\bar c_x$ at $x = 0$; $\bar c_x = 0$ at $x = L$ | its boundary conditions |
# | 21 | 2018 | $\bar c_t + \bar u\,\bar c_x + j_x + q(\bar c) = 0$ | wave model, mass |
# | 22 | 2018 | $(1 + \tau q'(\bar c))\,j + \tau j_t + \tau(\bar u + u_a)\,j_x = -D_e\,\bar c_x$ | wave model, flux |
# | 23 | 2018 | $D_e = -\overline{(u-\bar u)g_1}$, $\tau = \overline{g_1^2}/D_e$, $u_a = \overline{(u-\bar u)g_1^2}/(D_e\tau)$ | R3 |
# | 24, 25 | 2018 | $\nabla(D\nabla g_1) = u - \bar u$, $\overline{g_1} = 0$, no flux at the wall | R3 |
# | none | 2018 | $u_{1,2} = \bar u + u_a/2 \pm \sqrt{u_a^2/4 + D_e/\tau}$ | the two wave speeds |
# | 27 | 2019 | at $x = 0$: $\bar c$ and $j$ given; $j = 0$ for a uniform feed | inlet; no outlet condition |
# | 41, 42 | 2024 | Eqs. 21-22 with the second-order Taylor term of $q$ and a fourth constant $v_1$ | R3 |
#
# An overbar is the mean over the cross-section and $j = \overline{(u - \bar u)c}$ the dispersion flux.
# For laminar flow in a tube the paper prints $D_e = a^2\bar u^2/(48D)$, $\tau = a^2/(15D)$ and
# $u_a = \bar u/4$ (p. 2018).
#
# **Eq. 22 has two parts that Eq. 1 lacks**, and the page switches them separately: the *rate term*
# $\tau q' j$, and the *flux derivatives* $\tau j_t + \tau(\bar u + u_a)j_x$. Keeping the first and dropping
# the second leaves
#
# $$ j = -\frac{D_e}{1 + \tau q'(\bar c)}\,\bar c_x , $$
#
# which is an ordinary dispersion model with the reaction rate in its coefficient. The page solves it with
# Eq. 2. The coefficient is not fitted: it follows from Eq. 22. We did not find this form in the two 1995 papers or the
# 1996 paper. The 1996 paper says that agreement of a Fickian equation with the exact model "can be reached only
# with an empirical reaction-dependent dispersion coefficient (Kulkarni and Vasudeva, 1976) or through empirical
# manipulation with the boundary conditions" (p. 3137). The 1976 paper was not read, so a similar form may be in it.

# %% [markdown]
# ## Parameters and assumptions
#
# **Units (CHOSEN).** Length $\bar u a^2/D$, time $a^2/D$, velocity $\bar u$, concentration = feed. The tube
# of Eq. 3 then has no parameter left. A rate $q = k c^n$ brings one number, $K = k c_0^{n-1}a^2/D$, the radial
# diffusion time over the reaction time, and $Da = Kx = k c_0^{n-1}L/\bar u$ is the length.
#
# **From the paper:** the three constants, no axial molecular diffusion (p. 2016), a uniform feed, $j = 0$ at
# the inlet.
#
# **CHOSEN by the page:** the outlet is the mixing cup $\overline{uc}/\bar u = \bar c + j$ (the 1995 paper names no
# outlet quantity, the 1996 paper shows the area mean in Fig. 1 and the mixing cup in Figs. 2 and 3; the area mean
# is scored too); the ranges $K$ = 0.1 to 1e5 and $Da$; the second-order rate;
# the largest error over all lengths, in % of the feed, as the measure; the times of the fronts; every
# threshold. The thresholds were set with the values of a planning calculation known, so passing them is
# a regression check, not a prediction.

# %%
P = M.PRINTED
print(f"De = {P.De:.6f} ubar^2 a^2/D (1/48), tau = {P.tau:.6f} a^2/D (1/15), ua = {P.ua} ubar")
print("orientation (CHOSEN): a = 1 mm, D = 1e-9 m2/s give a^2/D = "
      f"{1e-6 / 1e-9:.0f} s, so k = 0.05 1/s is K = {0.05 * 1e-6 / 1e-9:.0f}")
print(f"first-order scan: {len(M.KS)} values of K from {M.KS[0]:g} to {M.KS[-1]:g}, and the closed limit K -> infinity")
print(f"lengths scanned for a largest error: Da from {M.LENGTHS[0]:g} to {M.LENGTHS[-1]:g}, then a bounded search")

# %% [markdown]
# ## The data
#
# The 1995 paper has no table, figure or measured value, and nothing is digitised. Fig. 3 of the 1996 paper is
# read by eye (R3). The reference is Eq. 3 itself, solved by the page. One file is loaded: check values computed by a separate script (NumPy, SciPy and
# SymPy, no pymrm). One set of numbers comes from `A2.3` through its stored claims: the times at which the growth
# of the variance settles, for a slug with $u_0a/D$ = 50. `A2.3` includes axial molecular diffusion; the
# comparison in R4 corrects for it.

# %%
print(cite_data(load_meta("check_values.csv", page=PAGE)))
A23 = load_claims("A2.3-taylor-aris-dispersion")
SETTLE = {b: A23[f"tau_settle_{b}pct_modal"] for b in M.BANDS}
print("A2.3 settling times, a^2/D:", {f"{b} %": round(t, 5) for b, t in SETTLE.items()})

# %% [markdown]
# ## PyMRM implementation
#
# For a first-order reaction every model here has a closed or spectral solution, and those give the scans
# below. pymrm supplies the tube and the one-dimensional models for a rate law without a closed form.
#
# - **`ResolvedTube`**, field $(n_x, n_r)$: van Leer convection along the tube with `ConvFluxTVD`, radial
#   diffusion with `construct_grad` and `construct_div` (`nu=1`, a cylinder), `newton` with the exact Jacobian.
# - **`WaveStreams`**, field $(n_x, 2)$: Eqs. 21-22 written as the two particle streams of Eqs. 36-37,
#   $\bar c = a_1 + a_2$ and $j = v_+a_1 - v_-a_2$. Both run downstream. Each has an inlet value and
#   `{"outflow": True}` at the end.
# - **`Dispersed`**, field $(n_x, 1)$: Eqs. 1-2. With the rate in the coefficient, $D$ depends on $\bar c$; the
#   flux is written as $-\partial\Phi/\partial x$ with $\Phi' = D(\bar c)$, so one constant gradient operator serves and
#   $dD/d\bar c$ is in the Jacobian. The inlet condition of Eq. 2 is a total flux of one feed.
# - **`closure`**: Eqs. 23-25 for a velocity profile, one radial solve.
# - `checks.find_roots` locates every crossing, `checks.observed_orders` gives the convergence orders.
#
# Tube and streams use faces $x = Ls^2$, so $Da$ = 0.25, 1, 2.25 and 4 fall on faces. The three grids are 40 x 16,
# 80 x 32 and 160 x 64 for the tube, 100 to 400 cells for the streams and 50 to 200 for Eqs. 1-2; values
# are Richardson extrapolated from the two finest. The step response without reaction is NumPy
# and SciPy: a Fourier series for the tube, Bessel functions for the wave model.

# %%
B = {}
for name in M.STUDIES:
    _s = time.time()
    B.update(M.run(M.C0, (name,)))
    TIMES[name] = time.time() - _s
B.update(M.study_settling(M.C0, SETTLE))
_s = time.time()
CV = M.check_rows(B)
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(CV, page=PAGE)
TIMES["check values"] = time.time() - _s
_tab = load_data("check_values.csv", page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")
assert B["c3_gap"] < 5e-6 and B["c4_gap"] < 2e-6, "stop rule: a finite-volume route misses its reference"
assert B["c5_rising"] == len(M.KS) - 1 and (B["c8_count"], B["c12_count"], B["c19_count"]) == (1, 1, 2), "stop rule"

# %% [markdown]
# ## Results
#
# ### The message

# %%
say("**In a laminar tube reactor with a fast first-order reaction, the wave model gives the mixing-cup outlet to within <<w:.1f>> % of the "
    "feed, where Taylor-Aris dispersion is off by up to <<d:.0f>> %. Most of that gain comes from one term, the reaction rate in the flux "
    "equation: Taylor-Aris dispersion with the rate put into its coefficient, $D_e/(1 + ka^2/15D)$, stays within <<r:.1f>> %, and none of the "
    "three has a fitted number. For an error below 1 % of the feed, Taylor-Aris dispersion is good enough up to $K = ka^2/D$ = <<k1:.0f>>, "
    "with the rate in its coefficient up to <<k3:.0f>>, and the wave model up to <<k4:.0f>>. For a first-order reaction the two flux "
    "derivatives are needed at high conversion or when the area mean is read at the outlet; for the mixing cup of a second-order reaction with "
    "$K = kc_0a^2/D$ above about <<k5:.0f>> the rate in the coefficient alone has the smaller largest error. The price of two velocities is "
    "a tracer front that arrives as two jumps.**",
    w=up(100 * B["t_wave_limit"]), d=100 * B["t_disp_limit"], r=up(100 * B["t_rateonly_limit"]), k1=down(B["K_1pct_disp"], 0),
    k3=down(B["K_1pct_rateonly"], 0), k4=down(B["K_1pct_wave"], 0), k5=B["c22_K"])
say("**Where it holds.** These are largest errors over all lengths, for <<n:d>> rate constants from $K$ = 0.1 to 1e5 and the closed limit of a fast "
    "reaction, with a uniform feed. They are a statement about Eq. 3, which has no axial molecular diffusion. A real tube needs more: it must be many radii "
    "long, $K \\ll Da\\,Pe$, and axial diffusion must be slow against the reaction, $K \\ll Pe^2$, with $Pe = \\bar u a/D$. At $Pe$ = 1000 and "
    "$Da$ = 1 a tube is <<l1:.0f>> radii long at $K$ = 50 and <<l2:.2f>> radii at $K$ = 1e5, so the fast limit is a bound of the equations, not a "
    "design case.\n\n"
    "**One printed constant does not help here.** With $u_a$ = 0 instead of the printed 1/4 the wave model's worst error is <<u0:.2f>> %, not "
    "<<u4:.2f>> %. The 1996 paper has $u_a$ = 0 as well: two-point radial collocation gives Eqs. 21-22 with $\\tau = a^2/16D$ and $u_a = 0$ (its Eq. 35, "
    "p. 3144). It calls the difference from the printed set \"not very important\" for many calculations. For $K \\to \\infty$ every fluid layer reacts on its own, and the exact outlet is a velocity-weighted average over the velocity distribution. For "
    "the parabola that distribution is uniform between 0 and $2\\bar u$, so it is symmetric; $u_a$ = 1/4 gives the two velocities a "
    "skewness of <<sk:.3f>> that it does not have. This explains the direction only: the best $u_a$ in this limit is not 0 but negative (R2). "
    "The printed value gives the smaller error at slow reaction (R2).",
    n=len(M.KS), l1=1.0 * 1000 / 50, l2=1.0 * 1000 / 1e5, u0=100 * B["c7_ua0"], u4=100 * B["c7_wave"], sk=B["c16_wave_t0"])
assert M.max_error("wave", np.inf, replace(P, ua=-0.1))[0] < B["c7_ua0"]  # the best ua of the fast limit is negative

# %% [markdown]
# ### R1. The outlet, term by term (first order)

# %%
_name = {"disp": "off | off | Taylor-Aris, Eqs. 1-2", "rateonly": "**on** | off | $D_e/(1+\\tau k)$ with Eq. 2",
         "norate": "off | **on** | wave model, rate term off", "wave": "**on** | **on** | wave model"}
_head = "| rate term | flux derivatives | model | " + " | ".join(
    "limit" if np.isinf(K) else f"$K$ = {K:g}".replace("100000", "1e5") for K in M.K_TABLE) + " |\n|---|---|---|" + "---|" * len(M.K_TABLE) + "\n"
_body = "".join(f"| {_name[m]} | " + " | ".join(f"{100 * B[f't_{m}_{M.tag(K)}']:.3g}" for K in M.K_TABLE) + " |\n"
                for m in ("disp", "rateonly", "norate", "wave"))
display(Markdown("Largest outlet error over all lengths, % of the feed:\n\n" + _head + _body))
say("- **Fast reaction.** Switched on alone, the rate term takes the limit from <<a:.2f>> to <<b:.2f>> %. The flux derivatives alone make it worse, "
    "<<c:.0f>> %. Both together give <<d:.2f>> %.\n"
    "- **Slow reaction.** At $K$ = 1 each term alone changes the error by less than a third, and both together make it <<e:.0f>> times smaller.\n"
    "- The gain of one term depends on what is already switched on. For the mixing cup the rate term gives more than half of it in either order "
    "above $K$ = <<kh:.2f>>; at $K$ = 1 it gives <<s1:.0f>> % when switched on first and <<s2:.0f>> % when switched on last.\n"
    "- Without the rate term the wave model leaves a quarter of the feed unreacted in the fast limit, however long the tube: "
    "$D_e/(\\tau(1+u_a))$ = <<q:.4f>>; at $K$ = 1e5 and $Da$ = 40 the outlet is <<q5:.5f>>. At every scanned $K$ above <<kn:.2f>> "
    "it is worse than Taylor-Aris dispersion.",
    a=100 * B["t_disp_limit"], b=100 * B["t_rateonly_limit"], c=100 * B["t_norate_limit"], d=100 * B["t_wave_limit"],
    e=down(B["t_disp_K1"] / B["t_wave_K1"], 0), q=B["c9_unreacted"], q5=B["c9_K1e5_Da40"], kn=B["K_norate_disp"],
    kh=B["K_share_half"], s1=100 * B["share_first_K1"], s2=100 * B["share_last_K1"])
_gain = B["_scan"]["disp"] - B["_scan"]["wave"]
assert all(min(B["_scan"]["disp"][i] - B["_scan"]["rateonly"][i], B["_scan"]["norate"][i] - B["_scan"]["wave"][i]) > 0.5 * _gain[i]
           for i, K in enumerate(M.KS) if K > B["K_share_half"])
assert all((a > b) == (K > B["K_norate_disp"]) for K, a, b in zip(M.KS, B["_scan"]["norate"], B["_scan"]["disp"]))
assert max(B["_scan"]["ua0"]) < B["c7_ua0"] and abs(B["_c9_limit"] - B["c9_unreacted"]) < 1e-12
assert max(1 - B["t_rateonly_K1"] / B["t_disp_K1"], 1 - B["t_norate_K1"] / B["t_disp_K1"]) < 1 / 3

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
_x = np.linspace(0, 5, 201)
for a, K in zip(ax[:2], (5.0, 500.0)):
    a.plot(_x, M.tube(K).cup(_x), color=COLOR["tube"], lw=3, alpha=0.35, label=LABEL["tube"])
    for m in ("disp", "rateonly", "norate", "wave"):
        _y = np.concatenate([[1.0], M.outlet(m, K, M._of(M.C0, m))(_x[1:])])
        a.plot(_x, _y, color=COLOR[m], ls="--" if m == "norate" else "-", label=LABEL[m])
    a.set(xlabel="length, $Da = kL/\\bar{u}$", ylabel="mixing-cup outlet / feed", title=f"first order, $K = ka^2/D$ = {K:g}", ylim=(0, 1))
ax[0].legend(fontsize=8)
for m in ("disp", "plug", "norate", "rateonly", "wave"):
    ax[2].loglog(M.KS, 100 * B["_scan"][m], color=COLOR[m], ls="--" if m == "norate" else "-", label=LABEL[m])
ax[2].set(xlabel="$K = ka^2/D$", ylabel="largest error over all lengths, % of feed", title="error against rate constant", ylim=(1e-3, 50))
ax[2].legend(fontsize=8)
fig.tight_layout()
plt.show()
say("**Reading the right panel.** An error of 1 % is passed at $K$ = <<a:.2f>> by Taylor-Aris dispersion, at <<b:.1f>> with the rate in the coefficient and "
    "at <<c:.1f>> by the wave model. The first is a reaction time of <<rt:.3f>> $a^2/D$, close to the time that `A2.3` finds for the growth of the variance to come "
    "within 10 % of Taylor's value (<<s:.3f>>). The 1996 paper gives a looser limit, for Eq. 1 in an endless tube (p. 3135), and does not say which error counts as \"adequate\": "
    "\"The SDM gives adequate results only if $\\alpha_{1,2} \\le 15$, as is well known\" (p. 3137; $\\alpha = ka^2/D$). The 1995 paper states a limit in words: Eq. 11 \"is applicable only for slow spatial variations in and "
    "slow temporal evolutions of the concentration\" (p. 2017). Above $K$ = <<kp:.1f>>, far outside that range, the largest error of Eqs. 1-2 exceeds that of plug "
    "flow, because $D_ek/\\bar u^2$ grows without bound. The 1996 paper says the same of high reaction rates (p. 3137). With Eq. 2 the model then turns into a stirred tank, $1/(1+Da)$; in an endless tube it does "
    "worse still (R2). The wave model's error rises with $K$ at every step of the scan, and over the scan "
    "Eqs. 1-2 have at least <<r:.1f>> times its error.",
    a=B["K_1pct_disp"], b=B["K_1pct_rateonly"], c=B["K_1pct_wave"], rt=1 / B["K_1pct_disp"], s=SETTLE[10], kp=B["c8_K_plug"], r=down(B["c6_ratio_min"]))

# %% [markdown]
# ### R2. Limits of the result
#
# **High conversion.** The errors above are in % of the feed. Relative to the outlet itself they are larger.

# %%
say("| largest relative error while the outlet is above 1 % of the feed | |\n|---|---|\n| wave model | <<w:.1f>> % |\n"
    "| rate in the coefficient | <<r:.0f>> % |\n| Taylor-Aris, Eqs. 1-2 | <<d:.1f>> times the outlet |\n\n"
    "Here the flux derivatives matter most. The maxima are over the <<n:d>> rate constants; all three lie at $K$ = 1e5.\n\n"
    "Relative to the outlet, for outlets above 1 % of the feed, the rate in the coefficient is worse than plain Eqs. 1-2 below $K$ = <<kr:.1f>>: "
    "at $K$ = 5 it is off by <<rr:.1f>> %, Eqs. 1-2 by <<rd:.1f>> % and the wave model by <<rw:.2f>> %. The crossing depends on which outlets are "
    "counted: it lies at $K$ = <<k10:.0f>> for outlets above 10 % of the feed and at <<kr:.1f>> for outlets above 1 %. For a decaying outlet, "
    "$j \\propto e^{-kx/\\bar u}$, the rate term $\\tau kj$ and the flux derivative $-\\frac54\\tau kj$ nearly cancel, so one without the other "
    "overshoots.",
    w=100 * B["c23_wave"], r=100 * B["c23_rival"], d=B["c23_disp"], n=len(M.KS), kr=B["K_rel_1pct"], k10=B["K_rel_10pct"],
    rr=100 * B["rel_rival_K5"], rd=100 * B["rel_disp_K5"], rw=100 * B["rel_wave_K5"])
for _m in ("wave", "rateonly", "disp"):
    _v = [M.relative_error(_m, K, M._of(M.C0, _m)) for K in M.KS]
    assert max(_v) == _v[-1]

# %%
say("**Against the authors' own limit.** Kronberg et al. (1996, p. 3134) state, for \"arbitrary values of the reaction constants and a "
    "conversion of 99%\", that the maximum error in the bulk concentration \"does not exceed 8.7% in the case of a steady-state reactor "
    "with a first-order chemical reaction and 16.7% for a second-order reaction.\" The page reads these as percentages of the exact value, although p. 3137 calls the 16.7 % a \"maximum absolute error\": in % of the feed its own errors are far below "
    "them. In the limit $K \\to \\infty$ the largest error relative to the exact outlet, for outlets above 1 % of the feed, is <<a:.2f>> % for the first order and <<b:.2f>> % for the second. The first "
    "belongs to the same first-order solution whose largest error is <<f:.2f>> % of the feed over all rate constants and lengths (R1): one "
    "result in two measures.",
    a=100 * B["c24_first"], b=100 * B["c24_second"], f=100 * B["t_wave_limit"])
assert B["c5_max"] <= B["t_wave_limit"] + 1e-12

# %% [markdown]
# **A second-order rate**, $q = kc^2$. Eq. 22 takes any rate through $q'$. There is no closed form; the twelve
# outlets below are pymrm finite volumes for all four models.

# %%
_e, _t = B["_c13"], B["_c13_tube"]
_rows = "".join(f"| {K:g} | {Da:g} | {_t[i]:.5f} | {100 * _e['wave'][i]:+.2f} | {100 * _e['rival'][i]:+.2f} | {100 * _e['disp'][i]:+.2f} |\n"
                for i, (K, Da) in enumerate((K, Da) for K in M.K_FV for Da in M.DAS))
display(Markdown("| $K$ | $Da$ | tube outlet | wave model, % of feed | rate in the coefficient | Eqs. 1-2 |\n|---|---|---|---|---|---|\n" + _rows))
_o = "".join(f"| {K:g} | " + " | ".join(f"{100 * B[f'o2_{m}_K{K:g}']:.3f}" for m in ("wave", "rival", "disp")) + " |\n" for K in (1.0, 5.0, 50.0, 500.0))
display(Markdown("Largest error for $Da$ from 0.02 to 12, % of the feed:\n\n| $K$ | wave model | rate in the coefficient | Eqs. 1-2 |\n|---|---|---|---|\n" + _o))
say("The wave model is closer than Eqs. 1-2 at <<n:d>> of the 12 outlets, and closer than the model with the rate in its coefficient at <<m:d>> of 12. Over all "
    "lengths the simpler model overtakes the wave model at $K$ = <<k:.2f>> (one crossing between 1 and 500). So for the mixing cup the flux derivatives help a slow "
    "second-order reaction and not a fast one. The wave model's largest error at $K$ = 500 lies at $Da$ = <<da:.1f>>, beyond the twelve outlets.",
    n=B["c13_wave_closer"], m=B["c13_wave_closer_than_rival"], k=B["c22_K"], da=B["_o2_Da_K500"][0])

# %%
_K = np.geomspace(1, 500, 9)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
for m, kind, k in (("wave", "wave", P), ("rateonly", "rateonly", P), ("disp", "disp", M.TAYLOR)):
    ax[0].loglog(_K, [100 * M.second_max(float(np.exp(z)), kind, k)[0] for z in np.linspace(0, np.log(500), 9)], "o-", ms=4, color=COLOR[m], label=LABEL[m])
ax[0].axvline(B["c22_K"], color="0.6", lw=1)
ax[0].set(xlabel="$K = kc_0a^2/D$", ylabel="largest error, % of feed", title="second order")
ax[0].legend(fontsize=8)
_f = np.geomspace(0.01, 2, 60)
for K, c in ((5.0, "#56B4E9"), (50.0, "#0072B2"), (500.0, "#003a5c")):
    ax[1].loglog(_f, [100 * M.max_error("disp", K, replace(M.TAYLOR, De=P.De * f))[0] for f in _f], color=c, label=f"Eqs. 1-2, $K$ = {K:g}")
    ax[1].axhline(100 * B[f"t_wave_K{K:g}"], color=c, ls=":", lw=1.5)
ax[1].set(xlabel="fitted $D_e$ / printed $D_e$", ylabel="largest error, % of feed", title="first order, $D_e$ refitted (dotted: wave model)")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# **A fitted dispersion coefficient.** A user of Eqs. 1-2 would fit $D_e$ to the reactor. That can beat the wave
# model.

# %%
_r = "".join(f"| {K} | {B[f'c10_needed_K{K}']:.3f} | {1 / (1 + K / 15):.3f} | {B[f'_c10_best_De_K{K}']:.3f} | {100 * B[f'c10_best_K{K}']:.2f} | "
             f"{100 * B[f't_wave_K{K}']:.2f} | {100 * B[f't_rateonly_K{K}']:.2f} |\n" for K in (5, 50, 500))
display(Markdown("| $K$ | $D_e$ that gives the outlet at $Da$ = 1, over the printed one | $1/(1+\\tau k)$ | $D_e$ with the smallest largest error | "
                 "its error, % of feed | wave model, not fitted | rate in the coefficient, not fitted |\n|---|---|---|---|---|---|---|\n" + _r))
say("Refitted for each $K$, Eqs. 1-2 are better than the wave model at $K$ = 500 and about equal at $K$ = 50. The price is a coefficient that changes with the "
    "rate constant, which is the paper's own objection (p. 2015). The same objection applies to $D_e/(1+\\tau k)$, whose coefficient changes with the "
    "rate constant too. Eq. 22 predicts most of that change: the fitted ratio follows $1/(1+\\tau k)$. In an endless tube, "
    "without the outlet condition, the ratios at $Da$ = 1 are <<a:.3f>>, <<b:.3f>> and <<c:.3f>>. One $D_e$ for all rates from $K$ = 0.5 to 50 (a CHOSEN range) is <<f:.3f>> "
    "times the printed value and leaves <<e:.2f>> %, <<x:.2f>> times the wave model's <<w:.2f>> % there. The rate in the coefficient, with nothing fitted, gives <<r:.2f>> %.",
    a=B["_c10_endless_K5"], b=B["_c10_endless_K50"], c=B["_c10_endless_K500"], f=B["c11_De"], e=100 * B["c11_best"], x=B["c11_ratio"],
    w=100 * B["_c11_wave"], r=100 * B["_c11_rival"])

# %% [markdown]
# **Readings the paper leaves open, and the constant $u_a$.**

# %%
_m = "".join(f"| {'limit' if np.isinf(K) else f'{K:g}'} | " + " | ".join(f"{100 * B[f'mean_{m}_{M.tag(K)}']:.2f}" for m in ("wave", "rateonly", "disp")) + " |\n"
             for K in (5.0, 50.0, 500.0, np.inf))
display(Markdown("Largest error when the outlet is read as the **area mean** $\\bar c$, % of the feed:\n\n"
                 "| $K$ | wave model | rate in the coefficient | Eqs. 1-2 |\n|---|---|---|---|\n" + _m))
say("- **Outlet quantity.** Read as the area mean, the wave model's bound becomes <<a:.1f>> % (near the inlet, $Da$ = <<ad:.2f>>). The order of the three models at "
    "these rates stays the same, but the headline does not hold for this reading: at $K$ = 1e5 the rate term alone takes the error from <<m0:.1f>> "
    "to <<m1:.1f>> %, the flux derivatives alone to <<m2:.1f>> %, and both together to <<m3:.1f>> %. The 1995 paper does not say which quantity is read "
    "at the outlet; the 1996 paper shows both.\n"
    "- **Outlet condition of Eq. 1.** In an endless tube instead of Eq. 2, Taylor-Aris dispersion is worse, <<s:.0f>> % at $K$ = 1e5. The model with the rate in "
    "its coefficient has <<r:.2f>> % at worst, so its result does not hang on Eq. 2.\n"
    "- **$u_a$.** The printed 1/4 gives a smaller error than $u_a$ = 0 below $K$ = <<k:.2f>> and a larger one above. With $D_e$ and $\\tau$ kept, the $u_a$ with "
    "the smallest worst error over the scan is <<u:.2f>>, with <<ue:.2f>> %. That is a fit to this reactor, not a constant of the flow.",
    a=up(100 * B["mean_wave_limit"]), ad=B["mean_wave_limit_Da"], s=100 * B["endless_disp_K1e5"], r=100 * B["endless_rateonly_max"],
    k=B["c12_K_ua0"], u=B["ua_best"], ue=100 * B["ua_best_error"],
    m0=100 * B["mean_disp_K100000"], m1=100 * B["mean_rateonly_K100000"], m2=100 * B["mean_norate_K100000"], m3=100 * B["mean_wave_K100000"])

# %% [markdown]
# ### R3. The constants, and one sign in Eqs. 41-42

# %%
_k = B["_closure"]
say("| constant | one pymrm radial solve, 200 cells | printed (p. 2018) |\n|---|---|---|\n"
    "| $D_e$ | <<a:.7f>> | 1/48 = <<a0:.7f>> |\n| $\\tau$ | <<b:.7f>> | 1/15 = <<b0:.7f>> |\n| $u_a$ | <<c:.7f>> | 1/4 |\n\n"
    "The two waves move at <<f:.4f>> and <<s:.4f>> $\\bar u$. Both run downstream, as the paper shows for any unidirectional flow (p. 2019), and the fluid itself "
    "moves at 0 to 2 $\\bar u$.",
    a=_k.De, a0=1 / 48, b=_k.tau, b0=1 / 15, c=_k.ua, f=B["c2_u_fast"], s=B["c2_u_slow"])
say("**The pair Eq. 42 and $v_1$ is inconsistent (p. 2024).** For a curved rate law the paper adds the next Taylor term of $q$. In Eq. 42 it becomes "
    "$+\\frac12 (\\tau/v_1)\\,q''j^2$ on the left-hand side, with $v_1 = \\overline{g_1^2}D_e/\\overline{g_1^3}$. Insert Eq. 12, $c - \\bar c = -g_1j/D_e$, in "
    "the term $\\frac12q''(c-\\bar c)^2$ of Eq. 40 and project it on $g_1$: the coefficient of $\\frac12q''j^2$ is $-\\overline{g_1^3}/D_e^2 = -\\tau/v_1$. For the tube "
    "$v_1 = -\\frac78\\bar u$, so the consistent coefficient is +8/105 = <<d:.5f>> and the printed pair gives <<p:.5f>>. A separate radial solve for the concentration "
    "that this term drives gives <<n:.5f>>. A minus sign in Eq. 42, or in the definition of $v_1$, repairs it. Eq. 41 is right as printed.",
    d=8 / 105, p=B["c14_coeff_printed"], n=B["c14_coeff_direct"])
_o, _q = B["_c14_o"], B["_c14_e"]
display(Markdown("Outlet error of Eqs. 41-42 for $q = kc^2$ at $Da$ = 4, fraction of the feed:\n\n| $K$ | sign as printed | minus sign |\n|---|---|---|\n"
                 + "".join(f"| {K:g} | {a:.2e} | {b:.2e} |\n" for K, a, b in zip((0.25, 0.5, 1, 2), _q[1], _q[-1]))
                 + "| orders in $K$ | " + ", ".join(f"{v:.2f}" for v in _o[1]) + " | " + ", ".join(f"{v:.2f}" for v in _o[-1]) + " |\n"))
say("With the minus sign the error falls about one order faster as the reaction gets slower. The algebra decides, not a score of points: over $K$ = 1, 2, 5, 50, 500 and the four "
    "outlets the minus sign is closer at <<n:d>> of 20. The printed sign is closer at $Da$ = 0.25 for each of these $K$, and at all four outlets "
    "for $K$ = 500.", n=B["c14_minus_closer"])
assert (B["_c14_lead"][:, 0] < 0).all() and (B["_c14_lead"][-1] < 0).all()

# %%
_t = B["_c25_table"]
say("**The authors' own figure.** The 1996 paper prints the refined flux equation again (Eq. 14, p. 3136), with the same + sign and "
    "$v = 7\\bar u/1{,}558$. Its Fig. 3 (second order, $k_2c_0a^2/D$ = 100) has the refined model on 1 from $X_2 = k_2c_0x/\\bar u$ = 10 to 20 "
    "(read by eye, about 1.00, to about 0.01). Outlet of the refined model over the tube's, computed, for three coefficients of $\\frac12q''j^2$:")
display(Markdown("| $X_2$ | +8/105 | -8/105 (1995, as printed) | +1558/105 (1996, as printed) | Fig. 3, by eye |\n|---|---|---|---|---|\n"
                 + "".join(f"| {x} | {_t[0][i]:.4f} | {_t[1][i]:.4f} | {_t[2][i]:.3f} | 1.00 |\n" for i, x in enumerate((10, 15, 20)))))
say("With +8/105 the ratio stays within <<m:.2f>> % of 1 from $X_2$ = 10 to 20. The printed constants of both papers do not give the authors' "
    "own curve; +8/105 does.", m=up(100 * B["c25_fig3_dev"], 2))

# %% [markdown]
# ### R4. The price: a tracer front
#
# Without reaction, a step in the feed (or a step released at $t = 0$: in the tube and in the wave model
# nothing moves upstream, so the two are one problem). For Eq. 1 the page uses the solution on an **open line**,
# not Eq. 2, so R4 does not test the reactor model of R1.
#
# The 1996 paper shows both jumps itself, for a step in the feed of a reactor, beside measured outlets (Fig. 5,
# p. 3141). For a sharp pulse at an early stage the wave model "predicts unrealistic concentration peaks that,
# however, correspond to the double-peaked behavior of the experimental breakthrough curves", and for a smoother
# initial distribution its results "are not unrealistic anymore at any stage of dispersion" (p. 3141). The paper
# also compares the variance and the third moment after a uniform release with the exact tube (Table 1 and
# Fig. 4, p. 3138); the variance and skewness below recompute that comparison.

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
for a, t in zip(ax[:2], (0.1, 0.5)):
    F, W, G = M.tube_front(t), M.WaveFront(t), M.TaylorFront(t)
    y = np.linspace(-1.15 * t, 1.15 * t, 801)
    a.plot(1 + y / t, 1 - F(y), color=COLOR["tube"], lw=3, alpha=0.35, label=LABEL["tube"])
    a.plot(1 + y / t, 1 - G(y), color=COLOR["disp"], label="Eq. 1, open line")
    a.plot(1 + y / t, 1 - W(y), color=COLOR["wave"], label=LABEL["wave"])
    a.set(xlabel="$x/(\\bar{u}t)$", ylabel="area-mean concentration", title=f"step at $t$ = {t:g} $a^2/D$")
ax[0].legend(fontsize=8)
_ts = np.array(M.TIMES12)
_s = np.array([M.front_scores(t) for t in M.TIMES12])
ax[2].loglog(_ts, _s[:, 0], "o-", ms=4, color=COLOR["wave"], label="wave model, worst point")
ax[2].loglog(_ts, _s[:, 2], "o-", ms=4, color=COLOR["disp"], label="Eq. 1, worst point")
ax[2].loglog(_ts, _s[:, 1], "s--", ms=4, color=COLOR["wave"], label="wave model, area")
ax[2].loglog(_ts, _s[:, 3], "s--", ms=4, color=COLOR["disp"], label="Eq. 1, area")
ax[2].set(xlabel="$t$, $a^2/D$", ylabel="distance to the tube", title="worst point and area between curves")
ax[2].legend(fontsize=8)
fig.tight_layout()
plt.show()
say("- **Worst point.** The wave model is the worse of the two from $t$ = <<a:.4f>> to <<b:.3f>> $a^2/D$ (two crossings between 0.0151 and 3). From <<s:.2f>> on, that includes times at which Taylor's "
    "result already holds within 10 %. The paper says of its two derivations that they \"may not appear particularly realistic since real particles "
    "will obviously have a continuous distribution of their longitudinal velocity\" (p. 2023); it does not say that a front suffers from it.\n"
    "- **Area.** At all 12 times tested, from 0.03 to 3, the area between the wave curve and the tube curve is smaller, at most <<c:.3f>> times that of Eq. 1.\n"
    "- **Variance.** The wave model's variance is <<v0:.4f>> of the tube's at $t \\to 0$ (15/16), at least <<v:.3f>> of it at the 40 times scanned from 0.002 to 0.8, and below it at each. "
    "At $t$ = 0.1 Eq. 1 has <<vd:.2f>> times the tube's variance and puts <<u:.1f>> % of the step upstream of the feed point.\n"
    "- **Skewness.** A uniform release starts symmetric. The wave model starts at <<k0:.3f>>, and its skewness is above the tube's at all 60 times scanned from 0.002 to 20; the tube's "
    "largest value is <<k1:.4f>> at $t$ = <<kt:.4f>>.\n"
    "- **Settling.** The growth of the wave model's variance settles as $\\exp(-t/\\tau)$. The five settling times of `A2.3` follow from $\\tau$ and the axial diffusion of that page's slug to within 2 %, "
    "<<l:.1f>> to <<h:.1f>> %, all early (from $\\tau$ alone the 10 % time is <<ta:.1f>> % late).",
    a=B["c19_from"], b=B["c19_to"], s=SETTLE[10], c=up(B["c18_ratio_max"], 3), v0=15 / 16, v=down(B["c15_min"], 3), vd=CV["var_disp_over_tube_t0.1"], u=100 * B["upstream"],
    k0=B["c16_wave_t0"], k1=B["c16_tube_max"], kt=B["c16_tube_max_t"], l=100 * B["c17_low"], h=100 * B["c17_high"], ta=100 * B["c17_tau_alone"])

# %% [markdown]
# ### R5. Why a poor front can give a good reactor
#
# With a first-order reaction the unsteady solution is the inert one times $e^{-kt}$. The tube has this
# property, and Eqs. 21-22 keep it because of the rate term. The steady area mean is then an integral over
# the step response,
# $$ \bar c(x) = K\int_0^\infty e^{-Kt}\,\bar c_{step}(x, t)\,dt , $$
# so the outlet depends on the front through a weighted average, not on its worst point.

# %%
say("At $K$ = 5 and $Da$ = 1 the integral of the tube's front reproduces the steady tube to below $3\\times10^{-4}$ relative (here <<a:.1e>>), and the integral of the wave model's "
    "front reproduces its steady solution (here <<b:.1e>>). With the rate term off the second equality is lost: the steady wave model is then <<c:.1f>> % away from its own front.",
    a=B["c20_tube_gap"], b=B["c20_wave_gap"], c=100 * M.study_link(replace(M.C0, wave=replace(P, rate=0.0)))["c20_wave_gap"])

# %% [markdown]
# ## Validation
#
# **Two routes for every reactor.** The finite-volume models (pymrm) are compared with solutions that share neither
# grid nor scheme: Legendre modes in $r^2$ for the tube, two exponentials or an implicit march for the wave
# model, Danckwerts' closed form or an upstream march for the dispersion models. They share the constants and
# the rate law.

# %%
say("| route | cases | largest gap after extrapolation, of the feed | bound |\n|---|---|---|---|\n"
    "| tube, finite volumes against Legendre modes | 24 outlets | <<a:.1e>> | 5e-6 |\n| wave model, streams against exponentials or march | 24 | <<b:.1e>> | 2e-6 |\n"
    "| wave model with Eqs. 41-42, both signs | 8 | <<c:.1e>> | 2e-6 |\n| Eqs. 1-2, without and with the rate in the coefficient | 48 | <<d:.1e>> | 5e-6 |\n\n"
    "The cases are first and second order, $K$ = 5, 50, 500 and $Da$ = 0.25, 1, 2.25, 4. On the finest grid alone the tube is within <<f:.1e>>. The smallest contrast "
    "read from finite volumes is <<m:.1e>> (the count of 12 in R2) and <<mr:.1e>> (the count of 3), both far above these gaps.",
    a=B["c3_gap"], b=B["c4_gap"], c=B["c14_fv_gap"], d=B["c4_disp_gap"], f=up(B["_c3_finest"] * 1e5, 1) / 1e5, m=B["_c13_margin"], mr=B["_c13_margin_r"])
say("**Orders.** *Self-convergence* from three grids, one order per outlet: tube <<a:.2f>> to <<b:.2f>> (window 1.7 to 2.5), wave model <<c:.2f>> to <<d:.2f>> "
    "(window 1.9 to 2.05), $\\tau$ of the closure <<t:.3f>> (window 1.9 to 2.1). *Against the second route*, between the two finest grids: tube <<e:.2f>> to <<f:.2f>>, wave model "
    "<<g:.2f>> to <<h:.2f>>. No order is claimed for Eqs. 1-2, only the gap. The change between the two finest grids is more than 1000 times the effect of another first guess of `newton`, "
    "so the orders are not fitted to round-off.",
    a=B["c3_order_min"], b=B["c3_order_max"], c=B["c4_order_min"], d=B["c4_order_max"], t=B["c1_tau_order"], e=B["c3_ref_order_min"], f=B["c3_ref_order_max"],
    g=B["c4_ref_order_min"], h=B["c4_ref_order_max"])
say("**Truncation of the spectral solutions.** More modes change the first-order outlets by at most <<a:.1e>> (40 against 56 modes, all <<n:d>> rate constants), the second-order ones at $K$ = 500 "
    "by <<b:.1e>> (28 against 40), and the tube front at $t$ = 0.06 by less than $10^{-9}$ (here <<c:.1e>>).\n\n"
    "**What the check values test.** All <<m:d>> rows agree within their tolerance. The rows for the tube (Legendre modes), its fronts and moments, the closed forms and the second-order march of the wave model come from the same kind of scheme "
    "as the page's functions, so they guard the transcription only. Independent of the page's route are the Kummer-function row (`graetz_kummer_K50_Da1`), the closed constants, "
    "and the second-order rows of the dispersion models, where the page uses pymrm. For the tube the independent route is the finite-volume "
    "comparison above.\n\n"
    "**Identities, not tests.** The wave model has the exact long-time variance, offset included, because $\\tau D_e = \\overline{g_1^2}$ by Eq. 23 (gap below $10^{-10}$, here <<i:.1e>>), and the exact "
    "long-time growth of the third moment, $6D_e\\tau u_a$ (gap below $10^{-9}$, here <<j:.1e>>). The 1995 sequel (AIChE J. 41, 2029) states that for Taylor dispersion the first "
    "three spatial moments (mean, variance, skewness) have exact large-time forms.",
    a=B["modes_first"], n=len(M.KS), b=B["modes_second"], c=B["modes_front"], m=len(CHECK), i=B["id_variance"], j=B["id_third"])

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. The thresholds were set with planning values known. The break
# table injects one defect or one competing reading at a time and shows which claims fail. A row named "only"
# applies its defect in one of two compared routes.

# %%
CH = "chosen"
V = lambda r=1e-4: dict(rtol=r)   # noqa: E731


def lim(note, basis=CH, **o):
    """A bound with its note."""
    return dict(basis=basis, note=note, **o)


SPEC = [  # (name, kind, options)
    ("c1_De_gap", "bound", lim("closure, 200 cells, relative to 1/48", max=1e-4)),
    ("c1_tau_gap", "bound", lim("relative to 1/15", max=1e-4)),
    ("c1_ua_gap", "bound", lim("relative to 1/4", max=1e-4)),
    ("c1_tau_order", "bound", lim("self-convergence, 50, 100, 200 cells", "theory", min=1.9, max=2.1)),
    ("c2_u_fast", "bound", lim("faster than the mean, slower than the axis", "theory", min=1.0, max=2.0)),
    ("c2_u_slow", "bound", lim("downstream, slower than the mean", "theory", min=0.01, max=1.0)),
    ("c3_gap", "bound", lim("tube, finite volumes against Legendre modes, 24 outlets", max=5e-6)),
    ("c3_order_min", "bound", lim("self-convergence per outlet", "theory", min=1.7, max=2.5)),
    ("c3_order_max", "bound", lim("self-convergence per outlet", "theory", min=1.7, max=2.5)),
    ("c3_ref_order_min", "value", V(1e-3)), ("c3_ref_order_max", "value", V(1e-3)),
    ("c3_floor_ratio", "bound", lim("finest grid change over the effect of another first guess", "tolerance", min=1e3)),
    ("c4_gap", "bound", lim("wave streams against closed form or march, 24 outlets", max=2e-6)),
    ("c4_order_min", "bound", lim("self-convergence per outlet", "theory", min=1.9, max=2.05)),
    ("c4_order_max", "bound", lim("self-convergence per outlet", "theory", min=1.9, max=2.05)),
    ("c4_ref_order_min", "value", V(1e-3)), ("c4_ref_order_max", "value", V(1e-3)),
    ("c4_floor_ratio", "bound", lim("finest grid change over the effect of another first guess", "tolerance", min=1e3)),
    ("c4_disp_gap", "bound", lim("both dispersion models against closed form or march, 48 outlets", max=5e-6)),
    *[(f"t_{m}_{M.tag(K)}", "value", V(1e-5)) for m in ("disp", "rateonly", "norate", "wave") for K in M.K_TABLE],
    ("c5_max", "bound", lim("wave model, largest error at 25 K, of the feed", max=0.025)),
    ("c5_rising", "exact", dict(margin=B["_c5_margin"], min_margin=1e-7, note="rises of the error between successive K, of 24")),
    ("c6_ratio_min", "bound", lim("Eqs. 1-2 over wave model, 25 K", min=3.0)),
    ("c6_disp_K500", "bound", lim("Eqs. 1-2 at K = 500", min=0.10)),
    *[(f"c7_{m}", "value", V(1e-8)) for m in ("wave", "disp", "plug", "ua0", "rateonly")],
    ("c8_count", "exact", dict(note="crossings of Eqs. 1-2 and plug flow, K from 20 to 1000")),
    ("c8_K_plug", "value", V()),
    ("c9_unreacted", "value", V(1e-9)),
    ("c9_K1e5_Da40", "bound", lim("outlet without the rate term", min=0.24, max=0.25)),
    *[(f"c10_needed_K{K}", "value", V()) for K in (5, 50, 500)],
    ("c10_falls", "exact", dict(note="falls of the needed De by more than 0.05, of 2")),
    ("c10_small_K50", "bound", lim("needed De over printed De at K = 50", max=0.3)),
    *[(f"c10_best_K{K}", "value", V(1e-3)) for K in (5, 50, 500)],
    ("c11_ratio", "bound", lim("one refitted De against the wave model, K from 0.5 to 50", min=1.5)),
    ("c11_best", "value", V(1e-3)), ("c11_De", "value", V(1e-2)),
    ("c12_count", "exact", dict(note="crossings of ua = 1/4 and ua = 0, K from 5 to 5000")),
    ("c12_K_ua0", "value", V()),
    ("ua_best_error", "value", V(1e-3)), ("ua_best", "value", V(1e-2)),
    ("K_1pct_disp", "value", V()), ("K_1pct_rateonly", "value", V()), ("K_1pct_wave", "value", V()), ("K_norate_disp", "value", V()),
    ("c13_wave_closer", "exact", dict(margin=B["_c13_margin"], min_margin=1e-4, note="of 12 second-order outlets, against Eqs. 1-2; margin of the feed")),
    ("c13_wave_max", "bound", lim("second order, 12 outlets", max=0.02)),
    ("c13_disp_max", "value", V(1e-3)),
    ("c13_wave_closer_than_rival", "exact", dict(margin=B["_c13_margin_r"], min_margin=2e-5, note="of 12, against the rate in the coefficient")),
    ("c14_coeff_direct", "value", V(1e-6)), ("c14_coeff_printed", "value", V(1e-9)),
    ("c14_sign", "bound", lim("direct over printed coefficient of Eq. 42", "theory", min=-1.001, max=-0.999)),
    ("c14_fv_gap", "bound", lim("Eqs. 41-42, streams against march, K = 5, both signs", max=2e-6)),
    ("c14_minus_order_min", "bound", lim("order in K at Da = 4, three pairs", min=3.3)),
    ("c14_plus_order_max", "bound", lim("order in K at Da = 4, three pairs", max=3.1)),
    ("c14_minus_closer", "exact", dict(margin=B["_c14_margin"], min_margin=1e-3, note="of 20 points; relative margin")),
    ("c15_min", "bound", lim("variance, wave over tube, 40 times from 0.002 to 0.8", "theory", min=15 / 16)),
    ("c15_deficit", "bound", lim("1 minus that ratio, smallest", "theory", min=0.0)),
    ("c16_lead_min", "bound", lim("skewness, wave over tube minus 1, 60 times from 0.002 to 20", min=0.0)),
    ("c16_tube_max", "bound", lim("largest skewness in the tube", max=0.35)),
    ("c16_tube_max_t", "value", V(1e-3)), ("c16_wave_t0", "value", V(1e-9)), ("upstream", "value", V(1e-9)),
    ("c17_low", "bound", lim("settling times against A2.3, smallest deviation", min=-0.02, max=0.02)),
    ("c17_high", "bound", lim("the same, largest", min=-0.02, max=0.02)),
    ("c18_ratio_max", "bound", lim("area to the tube front, wave over Eq. 1, 12 times", max=1.0)),
    ("c19_count", "exact", dict(note="crossings of the worst-point distances, t from 0.0151 to 3")),
    ("c19_from", "value", V(1e-3)), ("c19_to", "value", V()),
    ("c20_tube_gap", "bound", lim("Laplace integral of the front against the steady tube", "tolerance", max=3e-4)),
    ("c20_wave_gap", "bound", lim("the same for the wave model", "tolerance", max=3e-4)),
    ("c21_max", "bound", lim("rate in the coefficient, largest error at 25 K", max=0.03)),
    *[(f"o2_{m}_K{K}", "value", V(1e-3)) for m in ("wave", "rival", "disp") for K in (1, 5, 50, 500)],
    ("c22_count", "exact", dict(note="crossings of wave model and rate in the coefficient, second order, K from 1 to 500")),
    ("c22_K", "value", V(1e-3)),
    ("c22_slow", "bound", lim("second order, K = 5: rate in the coefficient over wave model", min=1.0)),
    ("c22_fast", "bound", lim("the same at K = 50 and 500, larger of the two", max=1.0)),
    ("c23_wave", "bound", lim("largest relative error, outlet above 1 % of the feed, 25 K", max=0.10)),
    ("c23_rival", "bound", lim("the same, rate in the coefficient", min=0.5)),
    ("c23_disp", "value", V(1e-3)),
    *[(f"mean_{m}_{M.tag(K)}", "value", V(1e-4)) for m in ("wave", "rateonly", "disp") for K in (5.0, 50.0, 500.0, np.inf)],
    ("mean_wave_limit_Da", "value", V(1e-3)),
    ("endless_disp_K1e5", "value", V()), ("endless_rateonly_max", "value", V()),
    ("modes_first", "bound", lim("40 against 56 Legendre modes, first order", "tolerance", max=1e-7)),
    ("modes_second", "bound", lim("28 against 40, second order, K = 500", "tolerance", max=1e-8)),
    ("modes_front", "bound", lim("32 against 44, front at t = 0.06", "tolerance", max=1e-9)),
    ("reuse_b1", "value", V(1e-3)),
    *[(f"mean_{m}_K100000", "value", V(1e-4)) for m in ("disp", "rateonly", "norate", "wave")],
    ("K_share_half", "value", V()), ("share_first_K1", "value", V(1e-4)), ("share_last_K1", "value", V(1e-4)),
    ("K_rel_1pct", "value", dict(rtol=1e-3, note="rate in the coefficient passes Eqs. 1-2, outlets above 1 % of the feed")),
    ("K_rel_10pct", "value", dict(rtol=1e-3, note="the same for outlets above 10 % of the feed")),
    *[(f"rel_{m}_K5", "value", dict(rtol=1e-3, note="relative error at K = 5, outlets above 1 % of the feed"))
      for m in ("disp", "rival", "wave")],
    ("c17_tau_alone", "value", V(1e-3)),
    ("c24_first", "value", V(1e-4)), ("c24_second", "value", V(1e-4)),
    ("c25_fig3_dev", "bound", lim("Eqs. 41-42 with +8/105 over the tube, K = 100, Da 10 to 20, distance from 1", max=0.005)),
    ("id_variance", "bound", dict(max=1e-10, basis="identity", structural=True, note="tau De = mean g1^2 by Eq. 23")),
    ("id_third", "bound", dict(max=1e-9, basis="identity", structural=True, note="6 De tau ua by Eq. 23")),
]


def derive(R):
    """Two claims on one number: the value and its verdict."""
    D = dict(R)
    if "c10_needed_K50" in R:
        D["c10_small_K50"] = R["c10_needed_K50"]
    return D


D0 = derive(B)
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(D0[name]), **opt)
    else:
        getattr(claims, kind)(name, float(D0[name]), **opt)

# %%
C0, EV = M.C0, M.everywhere


def wave(**k):
    """The page's configuration with constants of the wave model changed."""
    return replace(C0, wave=replace(P, **k))


ROWS = [  # (label, configuration, studies rerun)
    ("plane channel instead of the tube in the closure", replace(C0, closure_nu=0), ("closure",)),
    ("closure velocity read on the outer face of each ring", replace(C0, closure_velocity="outer"), ("closure",)),
    ("wave model: De = 5/48", wave(De=5 / 48), ("closure",)),
    ("finite-volume tube only: radial divergence with nu = 0", replace(C0, tube_nu=0), ("fv_tube",)),
    ("finite-volume tube only: first-order upwind", replace(C0, tube_limiter=M.upwind), ("fv_tube",)),
    ("finite-volume wave model only: first-order upwind", replace(C0, wave_limiter=M.upwind), ("fv_wave",)),
    ("finest grid not refined (middle grid twice)", replace(C0, levels=(0, 1, 1)), ("fv_tube", "fv_wave")),
    ("finite-volume wave model only: rate term off", replace(C0, wave_fv=replace(P, rate=0.0)), ("fv_wave",)),
    ("finite-volume Eqs. 1-2 only: De 1 % high", replace(C0, disp_fv_De=1.01), ("fv_second",)),
    ("finite-volume Eqs. 41-42 only: sign reversed", replace(C0, fv_refined_sign=-1), ("eq42",)),
    ("wave model: rate term off", wave(rate=0.0), ("fv_second", "errors", "limits", "refit", "link", "reuse")),
    ("wave model: half of the rate term", wave(rate=0.5), ("errors", "second")),
    ("rate in the coefficient switched off", replace(C0, rival=M.TAYLOR), ("fv_second", "errors", "limits", "second", "readings")),
    ("rate in the coefficient: tau halved", replace(C0, rival=replace(P, tau=1 / 30)), ("errors", "roots", "relative")),
    ("rate put into the coefficient of Eqs. 1-2", replace(C0, taylor=P), ("errors", "limits", "roots", "readings", "second", "relative")),
    ("De/4 in every model (centreline velocity read as the mean)", EV(C0, De=1 / 192), ("errors", "limits", "roots", "refit", "readings", "second", "moments", "relative")),
    ("wave model: De/4", wave(De=1 / 192), ("reuse",)),
    ("wave model: De 20 % high", wave(De=1.2 / 48), ("ua",)),
    ("wave model: ua = -1/4", wave(ua=-0.25), ("errors", "front")),
    ("wave model: ua = 1/2", wave(ua=0.5), ("roots",)),
    ("wave model: ua = 1/8", wave(ua=0.125), ("roots", "second", "front", "relative", "authors")),
    ("wave model: ua = 0", wave(ua=0.0), ("moments",)),
    ("fast limits judged on the area mean", replace(C0, area_mean=True), ("limits",)),
    ("De fitted to Eqs. 1-2 instead of the tube", replace(C0, refit_truth="disp"), ("refit",)),
    ("De fitted to the wave model instead of the tube", replace(C0, refit_truth="wave"), ("refit",)),
    ("v1 with its sign reversed", wave(v1=7 / 8), ("closure", "eq42", "authors")),
    ("wave model: tau doubled", wave(tau=2 / 15), ("eq42", "moments", "authors")),
    ("wave model: tau halved", wave(tau=1 / 30), ("moments",)),
    ("tube with the peaked profile 3(1 - r^2)^2 in the moments", replace(C0, profile="peaked"), ("moments",)),
    ("Laplace integral compared with the mixing cup", replace(C0, steady_read="cup"), ("link",)),
    ("too few Legendre modes (8, 6, 10)", replace(C0, modes=(8, 6, 10)), ("modes",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = M.run(cfg, only)
    if row == "wave model: tau doubled":
        Db.update(M.study_settling(cfg, SETTLE))
    Db = derive(Db)
    for name, kind, opt in SPEC:
        if name in Db and not opt.get("structural"):
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect or competing reading':<62} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    hit.sort(key=lambda h: not h[0].startswith("c"))
    print(f"{r_:<62} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"structural, no row: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That the comparison is new. That the finite signal speed, the missing
# back-mixing or the inlet-only conditions explain the gain in conversion: a model with back-mixing and an outlet
# condition does nearly as well for a fast first-order reaction. That the wave model is accurate for packed
# beds or turbulent flow, which were not tested. That Eqs. 1-2 cannot follow a fast reaction: with a coefficient
# refitted for each rate they can.

# %% [markdown]
# ## What pymrm adds
#
# For a first-order reaction, nothing that a closed form or a spectral solution does not give; the scans on this
# page use those. pymrm supplies the resolved tube, the two streams and the dispersion model for a rate law
# without a closed form (the second-order outlets of R2, the example below), the independent route of the
# Validation section, and the three constants for a given velocity profile. The step response is NumPy
# and SciPy. The build source prints no solution; its sequel prints the closed solution for a first-order
# reaction. The comparison with the resolved tube is also in the 1996 paper; the term-by-term split and the
# check of Eq. 42 are computed here and are not in the three papers read.

# %% [markdown]
# ## Reuse

# %%
_c, _ = M.closure(200, nu=0)
say("- **Which model for a laminar tube, first order, outlet as mixing cup.** For an error below 1 % of the feed: Eqs. 1-2 with the printed $D_e$ up to $K$ = <<a:.0f>>; "
    "$D_e/(1+\\tau k)$ up to <<b:.0f>>, a one-line change to an existing dispersion model (not for a relative error: below $K$ = <<kr:.1f>> it is worse "
    "there than Eqs. 1-2, for outlets above 1 % of the feed); the wave model up to <<c:.0f>>. Beyond that, or for a relative error at high conversion, "
    "solve the tube: `ResolvedTube` on its finest grid took under a second per case in the runs above.\n"
    "- **Another rate law.** Pass an object that returns $q, q', q''$ to `ResolvedTube(L).solve(rate)` and `WaveStreams(L).solve(rate)`. `Dispersed` with the rate in the coefficient takes "
    "`PowerRate` of order 1 or 2 only. Example, run here: $q = kc/(1 + bc)$ (`SaturatingRate`), $K$ = 5, 50, 500, four outlets up to $Kx$ = 4. The wave model's largest error is <<r1:.2f>> % of "
    "the feed for $b$ = 1, above the bound for first order, so the bounds of this page do not carry over to another rate law: solve the tube "
    "once before relying on the wave model.\n"
    "- **Another flow.** `closure(nr, nu=0)` gives the constants between parallel planes, $D_e$ = <<d:.6f>>, $\\tau$ = <<t:.5f>>, $u_a$ = <<u:.4f>> (half-width as length; exact 2/105, 1/10, -4/33). "
    "Another profile needs its cell means in `closure`. The comparison with a resolved channel was not made.\n"
    "- **A tracer front before about $a^2/2D$:** neither one-dimensional curve gives its shape. At $t$ = 0.1 the wave curve is off by <<fw:.2f>> of the step at its worst point and Eq. 1 by <<fd:.2f>>.\n"
    "- **Related pages:** `A2.1` (the boundary conditions of Eq. 2), `A2.3` (Taylor-Aris dispersion and when it starts to hold), `A2.5` and `A2.6` (dispersion in packed beds).",
    a=down(B["K_1pct_disp"], 0), b=down(B["K_1pct_rateonly"], 0), c=down(B["K_1pct_wave"], 0), r1=100 * B["reuse_b1"], kr=B["K_rel_1pct"], d=_c.De, t=_c.tau, u=_c.ua,
    fw=CV["front_sup_wave_t0.1"], fd=CV["front_sup_disp_t0.1"])
assert max(abs(_c.De * 105 / 2 - 1), abs(_c.tau * 10 - 1), abs(_c.ua * 33 / 4 + 1)) < 1e-4

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

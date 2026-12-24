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
# title: "Weekman and Nace (1970): the gasoline a fixed bed collects depends on the activity left late in the run"
# description: "Three-lump cracking of gas oil over a decaying catalyst: moving, fluid and fixed beds give the same gasoline yield at equal conversion, in a fixed bed at each instant; what a fixed bed collects over a run depends also on how much activity the catalyst keeps late in the run."
# categories: [sec:E, struct:S2, tier:T0, data:tier4]
# date: 2026-12-24
# ---
#
# # Weekman and Nace (1970): the gasoline a fixed bed collects depends on the activity left late in the run
#
# **Catalog ID:** `E2.13` · **Structures:** `S2` · **Tier:** T0
#
# Weekman and Nace crack gas oil to gasoline, and gasoline on to gas and coke, over a catalyst that loses its
# activity within minutes. They give the yields of moving, fluid and fixed beds for two decay laws. Weekman (1969)
# had already calculated, with exponential decay, the gasoline that a fixed bed collects over a whole run, and compared it with fixed-bed measurements. This page
# rebuilds the model, computes the collected gasoline for both decay laws, and compares the laws on the points of the 1970 paper's figures (digitised).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.5"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "E2.13-weekman-nace-cracking-selectivity"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_convflux_upwind, construct_div, NumJac, newton,
# checks.observed_orders and checks.find_roots. numpy and scipy: closed forms, quadratures, refits.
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


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v`` or the results ``B``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        x = v[name] if name in v else B[name]
        if fmt.endswith("%"):                       # a weight fraction as wt%
            return format(100 * x, fmt[:-1] + "f")
        return format(x, fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# Gasoline is an intermediate: it forms from gas oil and cracks further. Its yield therefore passes through a
# maximum as the conversion rises. The catalyst cokes within minutes, so the reactor type decides which
# catalyst ages the oil meets: all ages along a moving bed, a mixture in a fluid bed, and one age at a time in
# a fixed bed.
#
# The paper's central result is that a plot of gasoline against conversion does not show any of this. If both
# reactions lose activity at the same rate, one curve "holds for moving beds (or riser crackers) and fluid beds
# as well as for the instantaneous selectivity of fixed bed reactors (that is, prior to any time averaging)"
# (p. 402). The summary of the paper (p. 404) says that the selectivity of the three beds "will be identical" and
# does not repeat that limit. It gives the time-averaged *conversion* of a fixed bed (Table 2), because products of
# screening tests "are allowed to accumulate over the course of reaction" (p. 399). For the time-averaged *gasoline yield* of a fixed bed it refers to an earlier paper (p. 399), Weekman (1969).
#
# That paper (*Ind. Eng. Chem. Process Des. Dev.* 8, 385) defines the collected yield as the time mean (Eq. 7b) and computes it for exponential decay, with the
# same four constants. It shows that the collected yield falls below the common curve as the run becomes longer (Fig. 3) or the decay faster (Fig. 6, with other rate ratios), and
# compares the model with fixed-bed runs of 5 to 40 min over another catalyst, with four constants fitted to those runs (Fig. 7). Citing Weekman and Nace, then in press, it says that
# "other functional forms" of the decay "are also adequate" (p. 386); it computes no collected yield for them.
#
# So the question here is: does the gasoline that a fixed bed collects depend on which of the two decay laws is used, and what do the
# points in the figures of the 1970 paper say about the choice?

# %% [markdown]
# ## The published model
#
# **Balances (Eqs. 8, p. 398).** With $y_1$ gas oil and $y_2$ gasoline (weight fractions of the charge),
# $x = z/z_0$ and the liquid hourly space velocity $S$,
#
# $$\frac{dy_1}{dx} = -\frac{K_0}{S}\Phi_1 y_1^2,\qquad
#   \frac{dy_2}{dx} = \frac{K_1}{S}\Phi_1 y_1^2 - \frac{K_2}{S}\Phi_2 y_2,\qquad y_1(0)=1,\; y_2(0)=0.$$
#
# **Decay (Eqs. 9 and 10).** $\Phi = e^{-\alpha t}$ or $\Phi = t^{-n}$, with $t$ the time the catalyst has been in use, and
# $\Phi_1 = \Phi_2$ as "the simplifying assumption" (p. 398).
#
# **Beds (Tables 1 and 2).** Dividing the balances by each other removes $\Phi$ and $S$. What is left of the reactor is the
# conversion $\epsilon = A/(1+A)$ with
#
# | bed | $A$, exponential decay ($\lambda = \alpha t_c$) | $A$, power-law decay |
# |---|---|---|
# | moving, residence time $t_c$ | $(K_0/S)(1-e^{-\lambda})/\lambda$ | $(K_0/S)\,t_c^{-n}/(1-n)$ |
# | fluid, mixed catalyst, gas in plug flow | $(K_0/S)/(1+\lambda)$ | $(K_0/S)\,t_c^{-n}\,\Gamma(1-n)$ |
# | fixed, at time $\theta t_c$ of a run $t_c$ | $(K_0/S)e^{-\lambda\theta}$ | $(K_0/S)(\theta t_c)^{-n}$ |
#
# **The common curve (Eq. 17, corrected).** With $r_1 = K_1/K_0$, $r_2 = K_2/K_0$ and the exponential integral Ei,
#
# $$y_2 = r_1 r_2\, e^{-r_2/y_1}\left[\frac{e^{r_2}}{r_2} - \frac{y_1}{r_2}e^{r_2/y_1} - \mathrm{Ei}(r_2)
#   + \mathrm{Ei}\!\left(\frac{r_2}{y_1}\right)\right].$$
#
# The paper prints $y_1/r_1$ in the second term (p. 399). Only $y_1/r_2$ gives $y_2 = 0$ at $y_1 = 1$ (R1);
# Weekman's published correction (1970) of the same equation in the 1969 paper has this factor.
# The maximum follows from Eq. 21, $r_2 y_2^* = r_1(1-\epsilon^*)^2$.
#
# **Collected product of a fixed bed.** At constant feed rate the product collected over a run is the time mean,
#
# $$\bar\epsilon = \int_0^1 \epsilon\,d\theta \;\;(\text{Table 2}),\qquad \bar y_2 = \int_0^1 y_2(\theta)\,d\theta
#   \;\;(\text{Weekman 1969, Eq. 7b}).$$
#
# | symbol | meaning | code |
# |---|---|---|
# | $K_0\Phi(t)$ | rate constant at catalyst age $t$ | `Decay.rate` |
# | $\int_0^t K_0\Phi\,dt$ | what a moving bed works with | `Decay.integral` |
# | $y_2(y_1)$ | common curve | `gasoline` |
# | $\epsilon^*, y_2^*$ | its maximum | `optimum` |
# | $\bar\epsilon, \bar y_2$ | collected product | `collected`, `at_conversion`, `best` |
# | Eqs. 8 | the beds solved with pymrm | `Bed`, `solve_beds` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed, at 900 °F:** exponential decay $K_0 = 22.9$, $K_1 = 18.1$, $K_2 = 1.7$ and $\alpha = 42.7$ 1/h (p. 401);
# power law $n = 0.72$, $K_0 = 0.266$, $K_1 = 0.214$, $K_2 = 0.0188$ (p. 402). The paper prints no unit for the
# power-law constants; time in hours, as in its notation, fits the points (R5).
#
# **Assumed by the paper:** plug flow of the vapour, isothermal bed, equal decay of both reactions, an activity that
# depends on time alone and is the same function in all three beds, and a vapour transit time that is negligible against the run
# length (p. 398). The change of vapour volume is taken to be absorbed in the second order (p. 398). The page keeps
# all of these. A textbook restricts the last use of $\Phi(t)$: it is "strictly limited to the conditions prevailing during its
# determination" (Froment, De Wilde and Bischoff 2011, p. 293). Here the constants come from a moving bed and are used in a fixed bed.
#
# **CHOSEN by the page:** $S$ constant during a run; run lengths of 1.25, 2.5, 5 and 10 min (the curves in the
# paper's figures); 50 wt% collected conversion for the main comparison; standard deviations with $n-p$ degrees of freedom ($p$ fitted
# constants); the list of other decay laws in R5; an error of 4 % in each residence time where its effect is
# shown; and all thresholds. The thresholds were set with the values of a planning calculation known, so passing them is no blind test.

# %%
C0 = M.Config()
print(f"exponential: K0 {C0.K0}, K1 {C0.K1}, K2 {C0.K2}, alpha {C0.alpha} 1/h; r1 = {C0.re[0]:.4f}, r2 = {C0.re[1]:.4f} (Table 3: 0.79, 0.074)")
print(f"power law:   K0 {C0.P0}, K1 {C0.P1}, K2 {C0.P2}, n {C0.n}; r1 = {C0.rp[0]:.4f}, r2 = {C0.rp[1]:.4f} (Table 3: 0.80, 0.071)")

# %% [markdown]
# ## The data
#
# The paper has no table of runs. Its measured points, all from a moving bed, are only in Figs. 2 to 6. Four sets of points are digitised (tier 4):
#
# - **Fig. 4**, conversion against $S$: 19 runs at 1.3, 2.4, 5 and 10 min. This is the main set.
# - **Fig. 2**, the same runs in reciprocal coordinates; **Fig. 3**, the apparent rate constant, nine readings at residence times from 0.93 to 5.1 min, with one
#   run at 0.93 min that Figs. 2 and 4 lack. Both serve as a repeat reading, not as new evidence.
# - **Fig. 5**, gasoline yield against $S$, 16 readings.
#
# Fig. 6 plots the gasoline yields against conversion. It carries no space velocity, so it cannot test a decay law, and it is not
# digitised; one of its symbols (7.6 min) is not in the other figures. **Figs. 7 and 10 are curves of the paper's model, not measurements;** they test only
# the reading of Eq. 17. The check values come from independent scripts, not from the page.

# %%
FIGS = (2, 3, 4, 5, 7, 10)
DATA = {f"fig{i}": load_data(f"weekman-nace-1970-fig{i}.csv", page=PAGE) for i in FIGS}
for f in [f"weekman-nace-1970-fig{i}.csv" for i in FIGS] + ["check_values.csv"]:
    print(cite_data(load_meta(f, page=PAGE)))
print({k: len(v) for k, v in DATA.items()}, "rows per figure")

# %% [markdown]
# ## PyMRM implementation
#
# Every headline number on this page has a closed form or is one quadrature: $A$ gives $y_1$, Eq. 17 gives $y_2$, and a
# Gauss rule in the run time gives the collected product. pymrm solves the balances themselves, as a second route, and
# handles unequal decay, which has no closed form here.
#
# - The unknowns have the shape (run times, cells, 2). The balances at different run times are independent, so one `newton` call solves
#   the 32 instants of a run together.
# - Convection: `construct_convflux_upwind` along the bed. The inlet is a Dirichlet value, the outlet `{"outflow": True}`, read with `compute_boundary_values`.
# - The reaction term goes through `NumJac`, which couples the two fields in each cell.
# - The activity enters as its exact integral over each cell. In a moving bed with the power law it is infinite at the inlet but
#   integrable; the faces $(i/n)^4$ resolve that corner, a uniform grid does not (break table).
# - Crossings and optima are roots found with `checks.find_roots`, which must return exactly one.
#
# The check table must be met before the first result.

# %%
B, TIMES = {}, {}
for name in M.STUDIES:
    _t = time.time()
    B.update(M.run(C0, (name,), DATA))
    TIMES[name] = time.time() - _t
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(C0, B, DATA), page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")

# %% [markdown]
# The check scripts integrate Eq. 16 by quadrature where the page uses the exponential integral, so the yields have two routes. The rows for refitted constants and scores
# use the same digitised points and the same least-squares definition: they guard the transcription only. All rows share the paper's assumptions.
#
# ## Results
#
# ### The message

# %%
say("**In the cracking model of Weekman and Nace (1970), moving, fluid and fixed beds give the same gasoline yield at equal conversion of gas oil, "
    "in a fixed bed at each instant; what a fixed bed collects over a run depends also on how much activity the catalyst keeps late in the run.** "
    "For a run of 10 min that converts half of the gas oil, this page computes <<h_exp:.0%>> % gasoline by weight if the activity falls exponentially and "
    "<<h_powr:.0%>> % if it falls as a power of time (same ratios of the rate constants, space velocity set for this conversion), against <<curve_exp:.0%>> % at an instant with this conversion. "
    "The value for exponential decay was already in Weekman (1969, Fig. 3); the comparison of the two laws is this page's. "
    "The moving-bed conversions of the 1970 paper favour a catalyst that keeps some activity after 5 min, as with the power law; the 1969 paper fits exponential decay, with other constants, "
    "to fixed-bed runs over another catalyst. "
    "The model assumes plug flow of the vapour and one loss of activity, with time alone, for both cracking steps in every bed. "
    "The <<h_exp:.0%>> % needs a space velocity lower than any run plotted in the 1970 paper, and both yields need, early in the run, conversions higher than any plotted there.")

# %% [markdown]
# ### R1. The equations as used

# %%
say("**Eq. 17.** With $y_1/r_2$ the curve redraws the four curves of Fig. 7 within <<c1_fig7:.4f>> up to a conversion of 0.7 (at 0.9, where they are steep, "
    "within <<fig7_all:.3f>>) and Fig. 10 within <<c1_fig10:.4f>>. With $y_1/r_1$, as printed, the yield at zero conversion would be "
    "$r_1 - r_2$ = <<z:.3f>> instead of zero.\n\n"
    "**The maximum of the curve:** <<c2_y2_exp:.2%>> wt% at a conversion of <<c2_eps_exp:.2%>> wt% with the exponential fit, <<c2_y2_pow:.2%>> wt% at "
    "<<c2_eps_pow:.2%>> wt% with the power-law fit. The runs stop short of it, as the paper says (pp. 402 and 403).\n\n"
    "**One more misprint and one shorthand.** Table 4, fluid bed, has $K_0$ under the root where Eq. 21 with Table 2 (d) gives $K_1$, as in "
    "the other two rows. Table 1, fixed bed with power-law decay, has $t_c^n$ without $\\theta$, as Table 2 (e) has: the value at the end of the run. "
    "The average in Table 2 (f), which the page follows, has $\\theta$.",
    z=float(M.gasoline(1.0, C0.re, True)))

# %% [markdown]
# ### R2. One curve for three beds, at an instant
#
# This is the paper's result (p. 402), and an identity: with equal decay, activity and space velocity cancel from Eq. 16. The balances solved with pymrm must land on Eq. 17 whatever the bed.

# %%
say("At 5 min and 5 1/h the moving, the fluid and the fixed bed (last instant), each with both laws, lie on Eq. 17 within $2\\times10^{-5}$ "
    "after extrapolation in the grid (here <<c3_curve:.1e>>). Give gasoline cracking half the decay constant and the identity ends: the moving bed then yields "
    "<<unequal_slow:.4f>> instead of <<y:.4f>>.", y=float(M.gasoline(1 - B["beds"][0][2], C0.re)))

# %% [markdown]
# ### R3. The collected product at equal conversion
#
# The mean of points on a curved line in general does not lie on that line. The comparison below changes only the decay law: both laws use
# the rate ratios of the exponential fit, the collected conversion is 50 wt%, and each needs its own $S$ for that.

# %%
rows = "\n".join(f"| {m:g} | {100 * B[f'half_exp_{m:g}'][0]:.2f} | {B[f'half_exp_{m:g}'][1]:.2f} | {100 * B[f'half_powr_{m:g}'][0]:.2f} | "
                 f"{B[f'half_powr_{m:g}'][1]:.2f} | {100 * B[f'half_pow_{m:g}'][0]:.2f} |" for m in M.RUNS)
say("| run, min | exponential, wt% | its $S$, 1/h | power law, wt% | its $S$, 1/h | power law with its own $r_1, r_2$, wt% |\n|---|---|---|---|---|---|\n" + rows
    + "\n\nOn the curve itself 50 wt% conversion gives <<curve_exp:.2%>> wt% (<<curve_pow:.2%>> with the ratios of the power-law fit).")
say("**At the printed constants and 50 wt% conversion the two laws part clearly only in the longest of these four runs.** At 1.25 and 2.5 min the exponential law gives more, at 5 min the two are within one point, and at 10 min the "
    "power law gives <<c6_gap:.1%>> points more. With each law's own ratios, the gap at 10 min is at least <<c6_corners:.1%>> points over all 256 combinations of the "
    "half-unit rounding corners of the eight printed constants (exponential <<a:.1%>> to <<b:.1%>>, power law <<p:.1%>> to <<q:.1%>> wt%). "
    "With $K_2/K_0$ = 0.05 or 0.10 instead of the fitted 0.074 the two laws collect <<r2low_exp:.1%>> and <<r2low_pow:.1%>> wt%, or <<r2high_exp:.1%>> and <<r2high_pow:.1%>> wt%.\n\n"
    "**The collected product does not lie below the curve at every conversion.** It does so from 50 wt% up to a collected conversion of <<above_min:.1%>> to <<above_max:.1%>> wt% for the two printed laws in the four runs (ratios of the exponential fit); "
    "nearer to full conversion it lies above. Weekman (1969, p. 388) writes that it \"is always less than or equal to\" the yield of a steady reactor; at equal conversion this holds in the model up to the values just given.",
    a=B["corner_exp"][0], b=B["corner_exp"][1], p=B["corner_pow"][0], q=B["corner_pow"][1])
say("At <<e:.0%>> wt% conversion, with the ratios of the exponential fit, the power law collects <<gap85_5:.1%>> points more than the exponential law "
    "in a run of 5 min and <<g:.1%>> points less in a run of 1.25 min.", e=C0.eps_high, g=-B["gap85_1.25"])
say("**Inside the paper's space velocities** (1.5 to 10 1/h, Fig. 6). At <<S:g>> 1/h, the lowest of them, the exponential law converts <<s15_eps:.1%>> wt% "
    "of the gas oil in a run of 10 min. At that conversion it collects <<s15_exp:.1%>> wt% gasoline and the power law <<s15_pow:.1%>> wt% (ratios of the exponential fit; the power law reaches this conversion at a higher space velocity).",
    S=C0.S_low)
say("**The low yield of the exponential law uses the curve beyond the conversions plotted in the paper.** In the 10 min run at 50 wt% collected conversion the bed starts "
    "at <<start_eps:.0%>> wt% conversion and stays above <<e:.0%>> wt% for <<t_above:.1f>> min; <<e:.0%>> wt% is about the highest measured (Fig. 6, read from "
    "the figure; the highest in Fig. 4 is <<eps_meas_max:.0%>> wt%). The power law does the same for a shorter time. Fixed-bed runs beyond the maximum of the curve are plotted in Weekman (1969, Fig. 7), for another catalyst.", e=C0.eps_ref)
say("**The power law gives the same yield for every run length by construction.** It has no time scale: $t_c$ and $S$ enter only as $t_c^{-n}/S$. "
    "This rests on its infinite rate at zero age, which no point resolves: the shortest measured residence times are 0.93 min (Fig. 3) and 1.3 min (Fig. 4). "
    "The first minute can be replaced, below, and the 10 min result changes little.")
say("**A small residual activity closes much of the gap.** The exponential law with an activity that falls to 1, 2 or 4 % instead of zero collects <<res1_half:.1%>>, <<res2_half:.1%>> "
    "and <<res4_half:.1%>> wt% at 50 wt% conversion in 10 min, against <<h_exp:.1%>>. The 2 % case raises the mean activity that a moving bed sees at 10 min by only "
    "<<m:.0%>> %.", m=B["res2_mean"] - 1)
say("**Exchanging the activity after <<s:g>> min** moves the yield by several points (10 min run, 50 wt% conversion, ratios of the exponential fit, each case with its own $S$). "
    "The exponential law up to <<s:g>> min and the power law after it collect <<swap_exp_pow:.1%>> wt%, against <<h_exp:.1%>> for the exponential law throughout. "
    "The power law up to <<s:g>> min and the exponential law after it collect <<swap_pow_exp:.1%>> wt%, against <<h_powr:.1%>> for the power law throughout. In both exchanges the rate constant jumps at <<s:g>> min, up in the first and down in the second, and part of the effect comes from that jump.",
    s=60 * C0.swap_age)

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
e = np.linspace(0, 0.97, 200)
ax[0].plot(100 * e, 100 * M.gasoline(1 - e, C0.re), "k", label="Eq. 17: any bed, at an instant")
S = np.geomspace(0.02, 60, 60)
for law, col, lab in ((C0.exp, "C0", "exponential"), (C0.pow, "C1", "power law")):
    q = np.array([M.collected(law, C0.re, s, 1 / 6) for s in S])
    ax[0].plot(100 * q[:, 0], 100 * q[:, 1], color=col, label=f"collected in 10 min, {lab}")
ax[0].axvline(50, color="0.6", ls=":")
ax[0].set(xlabel="conversion, wt%", ylabel="gasoline yield, wt%", xlim=(0, 100), ylim=(0, 60), title="Same rate ratios, $S$ varied")
ax[0].legend(fontsize=8)
m = np.linspace(0.5, 12, 24)
ax[1].axhline(100 * B["curve_exp"], color="k", label="Eq. 17")
for law, col, lab in ((C0.exp, "C0", "exponential"), (M.residual(C0.K0, C0.alpha, 0.02), "C2", "exponential to 2 % residual activity"), (C0.pow, "C1", "power law")):
    ax[1].plot(m, [100 * M.at_conversion(law, C0.re, x / 60)[0] for x in m], color=col, label=lab)
ax[1].set(xlabel="run length, min", ylabel="collected gasoline yield, wt%", ylim=(20, 40), title="At 50 wt% collected conversion")
ax[1].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ### R4. The largest collected yield
#
# Here $S$ is chosen for the largest collected gasoline yield of each run. Each law has its own printed ratios unless stated.

# %%
rows = "\n".join(f"| {m:g} | {100 * B[f'best_exp_{m:g}'][2]:.1f} | {B[f'best_exp_{m:g}'][0]:.2f} | {100 * B[f'best_exp_{m:g}'][1]:.0f} | "
                 f"{100 * B[f'best_pow_{m:g}'][2]:.1f} | {B[f'best_pow_{m:g}'][0]:.2f} | {100 * B[f'best_pow_{m:g}'][1]:.0f} | {100 * B[f'at_table4_{m:g}'][1]:.1f} |" for m in M.RUNS)
say("| run, min | exponential, wt% | at $S$, 1/h | conversion, wt% | power law (equal by construction), wt% | at $S$, 1/h | conversion, wt% | exponential, at the fixed-bed $S^*$ of Table 4, wt% |\n"
    "|---|---|---|---|---|---|---|---|\n" + rows)
say("- With the exponential law the best yield falls from <<c4_1.25:.1%>> wt% for a run of 1.25 min to <<c4_10:.1%>> wt% for 10 min; Weekman (1969, Fig. 3) already shows this fall for runs of 2.5 to 20 min. The loss against the curve's maximum passes 1.5 wt%, the paper's "
    "standard deviation for gasoline, at a run of <<loss15_min:.2f>> min. With the power law it is <<c5_pow:.1%>> wt%, or <<best_same_r_10:.1%>> wt% with the ratios of the exponential fit. "
    "The two printed fits cross at <<cross_min:.2f>> min.\n"
    "- **Several of these space velocities lie below the 1.5 to 10 1/h of the paper's runs:** for the exponential law those at 5 and 10 min, for the power law those from 2.5 min on.\n"
    "- Table 4 gives a space velocity for the maximum gasoline yield. Its fixed-bed row combines Eq. 21 with the *instantaneous* conversion at the end of the run. Table 4 does not say so; the caption of Fig. 9, the chart of $y_2^*$, says \"Maximum instantaneous gasoline yield\". It does not give the best collected product: "
    "there the exponential law collects <<c8_fixed_5:.2f>> and <<c8_fixed_10:.2f>> of its best yield at 5 and 10 min.\n"
    "- The moving-bed row uses the mean activity over the run. Used for the collected product, each law with its own mean activity, it reaches between <<c8_moving_min:.3f>> and 1 of the best yield over the four run lengths. "
    "With the exponential formula in a bed that follows the power law it is between <<c8_other_min:.3f>> and <<c8_other_max:.3f>>.")
rows = "\n".join(f"| {S:g} | {m:g} | {100 * a:.0f} | {100 * b:.1f} | {100 * p:.0f} | {100 * q:.1f} |" for S, m, a, b, p, q in B["equal_S"])
say("**At equal space velocity** the comparison mixes two effects, because the collected conversions differ too. With the ratios of the exponential fit in both laws, the power law gives more gasoline in <<equal_S_more:d>> of these 9 cases, "
    "all three at 10 min among them:\n\n"
    "| $S$, 1/h | run, min | exponential: conversion | gasoline, wt% | power law: conversion | gasoline, wt% |\n|---|---|---|---|---|---|\n" + rows)
rows = "\n".join(f"| {t0:g} | {kind} | " + " | ".join(f"{100 * x:.1f}" for x in q) + " |" for t0, kind, *q in B["early"])
say("**The first minute of the power law.** Its first $t_0$ minutes are replaced by a constant: the value at $t_0$ (capped), or the mean over the first $t_0$ minutes (same integral, which leaves the "
    "moving bed unchanged from $t_0$ on). Own ratios; best $S$, last column at 50 wt% conversion.\n\n| $t_0$, min | replaced by | 1.25 min | 2.5 min | 5 min | 10 min | 10 min, 50 wt% |\n|---|---|---|---|---|---|---|\n" + rows
    + "\n\nAt 10 min the best yield stays between <<early10_min:.1%>> and <<early10_max:.1%>> wt%, far above the exponential law. At 1.25 min it moves between <<early1_min:.1%>> and <<early1_max:.1%>> wt%: "
    "there the power-law number rests on the extrapolation to zero age.")

# %% [markdown]
# ### R5. What the points say about the activity (DIGITISED)
#
# **Without a decay law.** For any law that depends on age alone, a moving bed gives $t_c S\epsilon/(1-\epsilon) = \int_0^{t_c} K\,dt$. The difference between two residence
# times is the integral of $K$ over the ages between them.

# %%
b4, b2 = B["between4"], B["between2"]
km = lambda L, a, b: (float(L.integral(b)) - (float(L.integral(a)) if a else 0.0)) / (b - a)   # noqa: E731
rows = "\n".join(f"| {60 * p[0]:.1f} to {60 * p[1]:.1f} | {p[2]:.2f} ± {p[3]:.2f} | {p[4]:.2f} | {q[2]:.2f} ± {q[3]:.2f} | {km(C0.exp, p[0], p[1]):.2f} | {km(C0.pow, p[0], p[1]):.2f} |"
                 for p, q in zip(b4, b2))
say("| age, min | mean $K$ from Fig. 4 ± scatter, 1/h | effect of 4 % in each $t_c$ (assumed) | from Fig. 2 ± scatter | exponential law | power law |\n|---|---|---|---|---|---|\n" + rows)
say("Between 5 and 10 min the points give <<c16_fig4:.2f>> (Fig. 4) and <<c16_fig2:.2f>> 1/h (Fig. 2, the same runs), close to the power law and well above the <<c16_exp:.2f>> 1/h of the exponential law. The distance to the exponential law is "
    "<<c16_dist4:.1f>> and <<c16_dist2:.1f>> times the combined scatter and assumed error of $t_c$. The number is a small difference of two readings, and the paper prints no error for $t_c$.")

# %%
f4, f2 = B["fit4"], B["fit2"]
say("**Scores of the two printed laws** (standard deviation of the conversion in points; $n = $ <<n_runs:d>>):\n\n| points | exponential | power law | ratio | ratio after a refit of both |\n|---|---|---|---|---|\n"
    "| Fig. 4 | <<sd4_exp:.2%>> | <<sd4_pow:.2%>> | <<c9_printed4:.2f>> | <<c9_refit4:.2f>> |\n| Fig. 2 | <<sd2_exp:.2%>> | <<sd2_pow:.2%>> | <<c9_printed2:.2f>> | <<c9_refit2:.2f>> |\n\n"
    "The paper reports ±2.2 % conversion for the exponential law (p. 401), and the two readings give values between 2.0 and 2.4 %. It says that the power-law fit was \"even slightly better\" (p. 402). "
    "In the readings used here its standard deviation in conversion is about half. The ratio stays above 1 with any one of the four residence times left out (lowest <<c9_left:.2f>>, over both figures). "
    "On the nine readings of Fig. 3 the relative rms deviations are <<fig3_exp:.1%>> % and <<fig3_pow:.1%>> %.")
say("**At the printed constants the gasoline points do not separate the laws.** On Fig. 5 the printed constants give <<sd5_exp:.2%>> and <<sd5_pow:.2%>> wt%, a ratio of <<c17:.2f>> (the paper: ±1.5 wt% for the exponential law, p. 402). "
    "With all four constants of each law refitted to Figs. 4 and 5 together, the rms ratio in gasoline is <<joint_ratio:.2f>>, again in favour of the power law.")
rows = "\n".join(f"| {q} | {100 * a[2]:.2f} | {100 * a[3]:.1f} | {100 * b[2]:.2f} | {100 * b[3]:.1f} | {a[4]:.2f}, {b[4]:.2f} |"
                 for q, a, b in zip(C0.rivals, B["rivals"][:len(C0.rivals)], B["rivals"][len(C0.rivals):]))
xr = [M.at_conversion(f["exponential"]["law"], C0.re, 1 / 6)[0] for f in (f4, f2)]
say("**Other laws fit about as well as the power law, so the points do not single it out.** Each law is refitted to the conversions; the yield is that collected at 50 wt% conversion in 10 min, with the ratios of the exponential fit:\n\n"
    "| law | sd Fig. 4, points | yield, wt% | sd Fig. 2, points | yield, wt% | mean $K$ from 5 to 10 min, 1/h (Fig. 4, Fig. 2) |\n|---|---|---|---|---|---|\n| exponential | <<s4:.2%>> | <<x4:.1%>> | <<s2:.2%>> | <<x2:.1%>> | <<k4:.2f>>, <<k2:.2f>> |\n" + rows
    + "\n\nThe six laws below the first row give <<c11_min:.1%>> to <<c11_max:.1%>> wt%. The last two come out next to the power law, which is a limit of both, so they are no separate evidence; the other four are different shapes. "
    "All six keep a mean rate constant between <<rival_K_min:.2f>> and <<rival_K_max:.2f>> 1/h from 5 to 10 min.", k4=km(f4["exponential"]["law"], 1 / 12, 1 / 6), k2=km(f2["exponential"]["law"], 1 / 12, 1 / 6), s4=f4["exponential"]["sd"], s2=f2["exponential"]["sd"], x4=xr[0], x2=xr[1])
say("**Order in gas oil.** With first-order instead of second-order cracking the refitted standard deviations on Fig. 4 are <<c12_exp4:.1f>> times (exponential decay) and <<c12_pow4:.1f>> times (power law) as large, and on Fig. 2 "
    "<<c12_exp2:.1f>> and <<c12_pow2:.1f>> times. Only these two orders were tried.")
say("**The two laws in a moving bed.** At the 19 conditions of Fig. 4 the printed fits differ by at most <<e:.1f>> points in conversion and <<y:.1f>> wt% in gasoline, each with its own ratios. The paper calls the curves "
    "\"almost identical\" (p. 402).", e=np.ceil(1e3 * B["c7_eps"]) / 10, y=np.ceil(1e3 * B["c7_y2"]) / 10)
say("**What remains open.** The paper reports that \"the first-order decay solutions matched very well with fixed bed experimental data from zeolite catalysts\" (p. 399), citing earlier work. In Weekman (1969, Fig. 7) the law is fitted to fixed-bed runs of 5 to 40 min over a rare earth zeolite X, with $\\alpha$ = 18.2 1/h instead of 42.7. "
    "The moving-bed points of the 1970 paper and those runs concern different beds and different catalysts. This page does not digitise the fixed-bed points, tries no other law on them, and does not test the assumption that one $\\Phi(t)$ serves both beds.")

# %%
P4 = M.points(C0, DATA)["4"]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
s = np.linspace(1, 11, 100)
for t, mk, col in zip(np.unique(P4[:, 0]), "vs^o", ("C3", "C2", "C4", "C5")):
    q = P4[P4[:, 0] == t]
    ax[0].plot(q[:, 1], 100 * q[:, 2], mk, color=col, mfc="none", label=f"{60 * t:.1f} min")
    X = np.c_[np.full_like(s, t), s]
    ax[0].plot(s, 100 * M.conversion(C0.exp, X), "-", color=col, lw=1)
    ax[0].plot(s, 100 * M.conversion(C0.pow, X), "--", color=col, lw=1)
ax[0].set(xlabel="space velocity, 1/h", ylabel="conversion, wt%", title="Moving bed, Fig. 4 (digitised)\nsolid: exponential, dashed: power law")
ax[0].legend(fontsize=8)
t = np.linspace(0.05, 10, 300)
ax[1].semilogy(t, C0.exp.rate(t / 60), "C0", label="exponential")
ax[1].semilogy(t, C0.pow.rate(t / 60), "C1", label="power law")
for k, (tab, col) in enumerate(((b4, "k"), (b2, "0.55"))):
    ax[1].hlines(tab[:, 2], 60 * tab[:, 0], 60 * tab[:, 1], color=col, label=f"mean from the points of Fig. {(4, 2)[k]}")
    ax[1].errorbar(30 * (tab[:, 0] + tab[:, 1]) + 0.12 * k, tab[:, 2], np.hypot(tab[:, 3], tab[:, 4]), fmt="none", color=col, capsize=3)
ax[1].set(xlabel="catalyst age, min", ylabel="rate constant $K_0\\Phi$, 1/h", ylim=(0.01, 60), title="Activity without a decay law\n(bars: scatter and 4 % in $t_c$)")
ax[1].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Validation
#
# Checks that use no data: the pymrm solution against the closed forms, its order of convergence, unequal decay against an ODE solver, and the printed Table 2 (b).

# %%
rows = "\n".join(f"| {a} | {b} | {x:.6f} | {err:.1e} | {o1:.3f}, {o2:.3f} | {s:.3f} | {r:.1e} |" for a, b, x, _, err, o1, o2, s, r in B["beds"])
say("| case | quantity | closed form or quadrature | pymrm, 400 cells, minus it | orders against it | order from three grids | extrapolated, minus it |\n|---|---|---|---|---|---|---|\n" + rows)
say("- **Orders** on 100, 200 and 400 cells: <<c13_min:.3f>> to <<c13_max:.3f>> against the exact values, inside the window 0.97 to 1.03 set for first-order upwind. From three grids alone, without a reference: <<self_min:.3f>> to <<self_max:.3f>>.\n"
    "- **Extrapolated from 200 and 400 cells** the collected yields and conversions agree with the quadrature within $10^{-5}$ (here <<c14_gap:.1e>>).\n"
    "- **Residual** of the cell balances after `newton`: below $10^{-10}$ (here <<newton_residual:.1e>>), more than a thousand times smaller than the smallest discretisation error.\n"
    "- **Unequal decay.** Moving bed, 5 min, 5 1/h, gasoline cracking decaying at half or twice $\\alpha$: <<unequal_slow:.5f>> and <<unequal_fast:.5f>>, within $2\\times10^{-5}$ of DOP853 (here <<c15_gap:.1e>>). The ODE solver shares the rate functions with pymrm, not the discretisation.\n"
    "- **Table 2 (b)**, the printed formula for the collected conversion, against the page's quadrature: within $10^{-9}$ (here <<table2b_gap:.1e>>).\n"
    "- **Weekman (1969), Fig. 2**, same constants, 2 1/h, run of 7.5 min: the page collects <<w69_y2:.1%>> wt% gasoline; the drawn curve ends at about 0.31 (read by eye). For runs of 5 and 10 min the largest yields are <<c4_5:.1%>> and <<c4_10:.1%>> wt%; the maxima drawn in Fig. 3 are about 0.42 and 0.27.\n"
    "- **Identities, true by construction:** the collected yield of the power law at its best $S$ does not depend on the run length (spread below $10^{-9}$; here <<c5_spread:.1e>>), and a mean over time cannot exceed the maximum of the curve.")

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. The break table injects one defect or one competing reading at a time and shows which claims fail.

# %%
CH = "chosen"
V = lambda r=1e-5, **k: ("value", dict(rtol=r, **k))                                    # noqa: E731
BD = lambda basis=CH, note=None, **k: ("bound", dict(basis=basis, note=note, **k))      # noqa: E731
KNOWN = "threshold set with the planning value known"
SPEC = {
    "c1_fig7": BD(max=0.01, note="DIGITISED model curves of Fig. 7, conversion up to 0.7; " + KNOWN),
    "c1_fig10": BD(max=0.005, note="DIGITISED model curve of Fig. 10; " + KNOWN),
    "fig7_all": V(1e-3),
    **{f"c2_{a}_{b}": V(1e-6) for a in ("eps", "y2") for b in ("exp", "pow")},
    "c3_curve": BD("identity", max=2e-5, note="extrapolated pymrm yields of three beds against Eq. 17"),
    **{f"c4_{m:g}": V(1e-6) for m in M.RUNS},
    **{f"best_S_exp_{m:g}": V() for m in M.RUNS}, **{f"best_S_pow_{m:g}": V() for m in M.RUNS},
    "c5_pow": V(1e-6), "best_same_r_10": V(1e-6),
    "c5_spread": BD("identity", max=1e-9, structural=True, note="the power law has no time scale; cannot fail"),
    "mean_below_max": BD("identity", max=0.0, structural=True, note="a mean cannot exceed the maximum"),
    "cross_min": V(), "loss15_min": V(),
    "curve_exp": V(1e-6), "curve_pow": V(1e-6), "h_exp": V(1e-6), "h_exp_S": V(), "h_powr": V(1e-6), "h_powr_S": V(),
    **{f"y_half_exp_{m:g}": V(1e-6) for m in (1.25, 2.5, 5)}, "y_half_pow": V(1e-6), "below_curve_min": V(1e-4), "above_min": V(), "above_max": V(),
    **{f"r2{a}_{b}": V() for a in ("low", "high") for b in ("exp", "pow")}, "rival_K_min": V(1e-2), "rival_K_max": V(1e-2),
    "w69_y2": V(1e-6),
    "c6_gap": BD(min=0.05, note="over three times the printed 1.5 wt%; " + KNOWN),
    "c6_corners": BD(min=0.05, note="smallest of 256 rounding corners, own ratios; " + KNOWN),
    "corner_exp_min": V(), "corner_exp_max": V(), "corner_pow_min": V(), "corner_pow_max": V(),
    **{f"res{p}_{q}": V() for p in (1, 2, 4) for q in ("half", "best")}, "res2_mean": V(),
    **{f"{k}_{q}": V() for k in ("early10", "early1", "early_half") for q in ("min", "max")},
    "equal_S_more": ("exact", dict(margin=B["equal_S_margin"], min_margin=0.005, note="of 9 cases at equal S and equal ratios; margin in yield")),
    "c7_eps": BD(max=0.04, note="19 conditions of Fig. 4; " + KNOWN), "c7_y2": BD(max=0.025, note="the same; " + KNOWN),
    "c8_fixed_worst": BD(max=0.6, note="collected at the fixed-bed S* of Table 4 over the best, 5 and 10 min; " + KNOWN),
    "c8_fixed_5": V(), "c8_fixed_10": V(), "c8_moving_min": V(), "c8_other_min": V(), "c8_other_max": V(),
    **{f"c9_{a}{k}": BD(min=1.5, note=f"sd ratio exponential over power law, DIGITISED Fig. {k}; " + KNOWN) for a in ("printed", "refit") for k in (4, 2)},
    "c9_left": BD(min=1.0, note="lowest refit ratio with one residence time left out, Figs. 4 and 2"),
    "fig3_exp": V(1e-4), "fig3_pow": V(1e-4),
    "sd4_exp": BD(min=0.020, max=0.024, note="C10: the paper prints 2.2 %; DIGITISED Fig. 4"),
    "sd2_exp": BD(min=0.020, max=0.024, note="C10: the same, Fig. 2"),
    "sd4_pow": V(1e-4), "sd2_pow": V(1e-4),
    "c11_min": BD(min=0.33, max=0.37, note="six refitted laws, Figs. 4 and 2; " + KNOWN),
    "c11_max": BD(min=0.33, max=0.37, note="the same, largest; " + KNOWN),
    **{f"c12_{a}{k}": BD(min=2.0, note="sd first over second order in gas oil; " + KNOWN) for a in ("exp", "pow") for k in (4, 2)},
    "c13_min": BD(min=0.97, max=1.03, note="first-order upwind, against the exact values, 20 quantities"),
    "c13_max": BD(min=0.97, max=1.03, note="the same, largest"),
    "self_min": V(1e-2), "self_max": V(1e-2),
    "newton_residual": BD("tolerance", max=1e-10, note="cell balances after newton, tol 1e-11"),
    "err_over_res": BD("tolerance", min=1e3, note="smallest discretisation error on 400 cells over the residual"),
    "c14_gap": BD(max=1e-5, note="extrapolated pymrm against quadrature, collected product; " + KNOWN),
    "c15_gap": BD(max=2e-5, note="extrapolated pymrm against DOP853, unequal decay; " + KNOWN),
    "unequal_slow": V(), "unequal_fast": V(),
    "c16_fig4": BD(min=0.8, max=1.6, note="mean K between 5 and 10 min, 1/h, DIGITISED Fig. 4; " + KNOWN),
    "c16_fig2": BD(min=0.8, max=1.6, note="the same, Fig. 2; " + KNOWN),
    "c16_dist4": V(1e-3), "c16_dist2": V(1e-3), "c16_exp": V(1e-6), "c16_pow": V(1e-6),
    "c17": BD(min=0.8, max=1.25, note="sd ratio on the DIGITISED gasoline points of Fig. 5; " + KNOWN),
    "sd5_exp": V(1e-4), "sd5_pow": V(1e-4), "joint_ratio": V(1e-3),
    **{k: V(1e-6) for k in ("s15_eps", "s15_exp", "s15_pow", "swap_exp_pow", "swap_pow_exp", "y_half_powr_5")},
    "gap85_1.25": V(1e-4), "gap85_5": V(1e-4), "start_eps": V(), "t_above": V(), "eps_meas_max": V(1e-4),
    "table2b_gap": BD("theory", max=1e-9, note="quadrature against the printed closed form"),
}


def derive(R):
    """Claim values from a result dictionary."""
    D = dict(R)
    for m in M.RUNS:
        for k in ("exp", "pow"):
            if f"best_{k}_{m:g}" in R:
                D[f"best_S_{k}_{m:g}"] = R[f"best_{k}_{m:g}"][0]
        if f"half_exp_{m:g}" in R:
            D[f"y_half_exp_{m:g}"] = R[f"half_exp_{m:g}"][0]
    if "half_powr_5" in R:
        D["y_half_powr_5"] = R["half_powr_5"][0]
    if "half_pow_10" in R:
        D["y_half_pow"] = R["half_pow_10"][0]
        for k in ("exp", "pow"):
            D[f"corner_{k}_min"], D[f"corner_{k}_max"] = R[f"corner_{k}"]
    return D


D0 = derive(B)
for name, (kind, opt) in SPEC.items():
    getattr(claims, kind)(name, D0[name] if kind == "exact" else float(D0[name]), **opt)

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("Eq. 17 with y1/r1, as printed", replace(C0, printed17=True), ("curve",)),
    ("K2 = 2.0 and 0.0221 instead of 1.7 and 0.0188", replace(C0, K2=2.0, P2=0.0221), ("curve", "best", "cross", "half", "above", "residual", "early", "points")),
    ("alpha = 40 1/h", replace(C0, alpha=40.0), ("best", "cross", "half", "residual", "equal_S", "points")),
    ("alpha = 60 1/h", replace(C0, alpha=60.0), ("points", "equal_S")),
    ("n = 0.6", replace(C0, n=0.6), ("best", "half", "early", "moving", "points")),
    ("power law of the fixed bed kept at its end-of-run value (Table 1 as printed)", replace(C0, theta=False), ("best", "half")),
    ("K2/K0 varied to 0.06 and 0.09 instead of 0.05 and 0.10", replace(C0, r2_other=(0.06, 0.09)), ("half",)),
    ("exponential law in both fixed beds", replace(C0, second_law="exp"), ("half", "equal_S")),
    ("Table 4: moving-bed row used for the fixed bed", replace(C0, rule="moving"), ("best",)),
    ("Table 4: fixed-bed row tried as the rule for the collected product", replace(C0, moving_rule="fixed"), ("best",)),
    ("points replaced by the exponential law", replace(C0, points="exp"), ("points",)),
    ("points replaced by first-order cracking in gas oil (competing reading)", replace(C0, points="first"), ("points",)),
    ("second-order laws scored with t_c in minutes", replace(C0, minutes=True), ("points",)),
    ("only the exponential law refitted as a rival", replace(C0, rivals=("exponential",)), ("rivals",)),
    ("uniform pymrm grid", replace(C0, stretch=1), ("beds",)),
    ("K1 1 % high in pymrm only", replace(C0, pymrm_K1=1.01), ("beds",)),
    ("gasoline cracking decays at alpha/2 in the test of the common curve", replace(C0, curve_decay=0.5), ("beds",)),
    ("newton stopped at a step of 0.1", replace(C0, newton_tol=0.1), ("beds",)),
    ("unequal decay: equal decay in pymrm only", replace(C0, slow=1.0, fast=1.0), ("unequal",)),
    ("alpha 1 % high in the quadrature of Table 2 (b) only", replace(C0, alpha_quad=1.01), ("table2b",)),
    ("no residual activity", replace(C0, residuals=(0.0, 0.0, 0.0)), ("residual",)),
    ("first 3 and 4 min of the power law replaced", replace(C0, early=(3.0, 4.0)), ("early",)),
]
claims.define_rows([q[0] for q in ROWS])
_t = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = derive(M.run(cfg, only, DATA))
    for name, (kind, opt) in SPEC.items():
        if name in Db and not opt.get("structural"):
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _t

# %%
print(f"{'injected defect or competing reading':<70} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<70} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_struct = [m_ for m_, (_, o_) in SPEC.items() if o_.get("structural")]
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(SPEC)} claims are failed by at least one row; structural: {', '.join(_struct)}; "
      f"open: {', '.join(sorted(set(SPEC) - _caught - set(_struct))) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# ## What pymrm adds
#
# Little that is needed: every headline number here is a closed form or one quadrature. pymrm solves the plug-flow balances as a second route,
# with all instants of a run in one `newton` call, and it covers unequal decay of the two reactions, for which the page has no closed form (an ODE solver does the same job for one bed).
# `checks.observed_orders` and `checks.find_roots` do the bookkeeping. Eq. 17, the beds and the limit "prior to any time averaging" are the 1970 paper's; the collected gasoline yield for
# exponential decay is Weekman's (1969). The scores, the collected yield for the power law and
# the comparison of the decay laws are worked out on this page. No search was made for later work that computes them.

# %% [markdown]
# ## Reuse
#
# - **Another decay law:** `Decay(rate)` takes any $K(t)$ in 1/h with $t$ in hours; `collected(law, (r1, r2), S, tc)`, `at_conversion(law, (r1, r2), tc, eps)` and `best(law, (r1, r2), tc)` then give the collected product.
#   You supply $K(t)$, the two ratios and the run length. For a law with a jump or a kink, pass its age in `kinks`.
# - **Before you use a fitted decay law for a run,** look at the activity it leaves late in the run, not only at its fit to mean conversions. `activity_between` takes it from moving-bed runs at several residence times.
#   Its rows are residence time in h, $S$ and conversion, for second-order cracking of gas oil; give the runs of one group exactly the same residence time, at least two per group.
# - **Unequal decay:** `solve_beds(law, r, S, tc, n, "collected", law2)` with `law2` the law of gasoline cracking, scaled so that `law2` equals `law` at equal decay. Solve on two grids and extrapolate; the scheme is first order.
# - **The space velocity of the largest collected yield** comes from `best`, which searches 0.01 to 100 1/h and raises an error when the optimum lies outside (the printed exponential law in a run of 60 min, for example). The moving-bed formula of Table 4 is only
#   a first guess, tested for the cases shown in R4 alone.
# - **Related pages:** `B2.3` (what one run hides about the class of deactivation), `B2.2` (coke profiles along a fixed bed), `C2.14` (catalyst of mixed ages in a fluidised bed), `C2.8` (thermal cracking in plug flow), `E2.1` and `E2.7` (hydrodynamic models of
#   fluidised beds and risers, which this page leaves out).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

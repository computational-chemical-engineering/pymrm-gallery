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
# title: "Rocha, Bravo and Fair (1993): structured-packing hydraulics and its flooding fold"
# description: "Holdup and pressure drop of corrugated structured packings as one implicit equation: two roots up to a fold, none beyond; for the paper's input of 1025 Pa/m the fold lies at 542 to 822 Pa/m for air and water at liquid loads of 0.007 to 0.035 m/s (angle of 45° and water at 20 °C, chosen by the page), below the 900 to 1200 Pa/m the paper reports for incipient flooding in most cases."
# categories: [sec:A, tier:T1, data:tier4]
# date: 2026-12-22
# ---
#
# # Rocha, Bravo and Fair (1993): structured-packing hydraulics and its flooding fold
#
# **Catalog ID:** `A3.10` · **Structures:** none (algebraic model) · **Tier:** T1
#
# A corrugated structured packing floods when the gas holds up so much liquid that the pressure drop runs away.
# Rocha, Bravo and Fair (1993) compute this from two coupled equations: liquid holdup raises the pressure drop, and
# pressure drop raises the holdup, up to a flooding pressure drop that the user puts in, 1025 Pa/m in the paper.
# **As the gas load rises, the solution ends at a fold, where two solutions meet, before the pressure drop reaches
# that input: at 542 to 822 Pa/m for the paper's eight packings with air and water (liquid loads 0.007 to 0.035 m/s)
# and at 627 to 745 Pa/m for its twelve distillation cases. The paper also draws calculated points near 1000 and
# 2000 Pa/m. They do not solve the equations, which reach 1000 Pa/m only on the second solution, at a lower gas load.**
# In 5 of the twelve distillation cases the last calculated point before them also lies at a gas load where the
# equations have no solution, by more than the 1 % reading error in gas load; the page did not find the cause.
# The gas load at the fold is still a fair estimate of the measured load at 1025 Pa/m: within 10 % in 9 of the 11
# measured series in which the page digitised a marker on either side of 1025 Pa/m (all 7 in distillation, 2 of the 4 in air and
# water; liquid loads up to 0.021 m/s), if a straight line on logarithmic axes joins the two markers, and 1.24 times
# the measured load in the worst. At least two series outside this count miss the 10 %: Sulzer BX at 0.33 bar (fold load
# too low), and Gempak 4A at 0.021 m/s (too high) if its pressure drop rises at least with the square of the gas load. The corrugation angle (45° for every packing) and the water temperature (20 °C) are
# the page's choices, because the paper prints neither.
#
# The page covers hydraulics only: part 2 of the work (mass transfer) is not used.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "A3.10-rocha-bravo-fair-structured-packing-hydraulics"  # equals the page directory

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
# Imports. pymrm (here and in model.py): newton, continuation, checks.find_roots, checks.check_jacobian.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm import checks
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
BLUE, ORANGE, GREEN, RED, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#666666"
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
# Sheets of corrugated metal, stacked with alternating inclination, give a distillation or absorption column much
# area at little pressure drop. Capacity is limited by flooding: at a high gas load the liquid no longer drains.
#
# The paper sets flooding by a force balance on the film: "In the limit, flooding occurs at" $g_{eff} = 0$
# (p. 642). The pressure drop at which that happens is an input. In the data the authors used, incipient flooding
# "in most cases" was present "at pressure drops in the 900-1200 Pa/m range" (p. 643). They chose 1025 Pa/m "for
# the sake of simplicity and to maintain positive values of" $g_{eff}$ "at all times", called the choice "not
# rigorously correct", and found that it "provided an adequate fit of the holdup data" (p. 643).
#
# To solve the equations, "a trial-and-error approach or a direct substitution algorithm is satisfactory for both
# analytical and computer purposes" (p. 647), with "the dry pressure drop as a good value for the first
# iteration" (p. 648). For the flooding gas rate the designer plots the pressure drop against gas rate at a fixed
# liquid rate: "The inflection in this curve will provide a value of the flooding gas velocity" (p. 649).
#
# The page asks: does the model reach its own flooding pressure drop, what does the recommended algorithm do near
# it, and what are the calculated points that the paper's figures show at 1000 and 2000 Pa/m?

# %% [markdown]
# ## The published model
#
# **Dry bed (eqs. 21 to 23, pp. 646, 647).** With the effective gas velocity $U_{ge} = U_{gS}/(\epsilon\sin\theta)$
# and $f = 0.177 + 88.774/Re_g$,
#
# $$\frac{\Delta P_d}{\Delta Z} = A U_{gS}^2 + B U_{gS}, \qquad
#   A = \frac{0.177\,\rho_g}{S\epsilon^2(\sin\theta)^2}, \qquad B = \frac{88.774\,\mu_g}{S^2\epsilon\sin\theta}.$$
#
# **Irrigated bed (eqs. 20, 29, pp. 646, 647).**
#
# $$\frac{\Delta P}{\Delta Z} = \frac{\Delta P_d}{\Delta Z}\left[\frac{1}{1 - K_2 h_t}\right]^5, \qquad
#   K_2 = 0.614 + 71.35\,S \quad (S \text{ in m}).$$
#
# **Holdup (eqs. 24 to 28, p. 647).**
#
# $$h_t = \left(\frac{4F_t}{S}\right)^{2/3}\left(\frac{3\mu_L U_{LS}}{\rho_L\sin\theta\,\epsilon\,g_{eff}}\right)^{1/3},
#   \qquad F_t = \frac{29.12\,(We\,Fr)_L^{0.15}\,S^{0.359}}{Re_L^{0.2}\,\epsilon^{0.6}(1 - 0.93\cos\gamma)(\sin\theta)^{0.3}},$$
#
# $$g_{eff} = g\,\frac{\rho_L-\rho_g}{\rho_L}\left[1 - \frac{\Delta P/\Delta Z}{(\Delta P/\Delta Z)_{flood}}\right],
#   \qquad \cos\gamma = \begin{cases} 0.9 & \sigma < 0.055 \text{ N/m} \\
#   5.211\times 10^{-16.835\sigma} & \sigma > 0.055 \text{ N/m.}\end{cases}$$
#
# Eqs. 23 to 29 put into eq. 20 give eq. 30 (p. 648), one equation in $\Delta P/\Delta Z$. The groups are
# $We_L = U_L^2\rho_L S/(\sigma g_c)$, $Fr_L = U_L^2/(Sg)$ and $Re_L = U_L S\rho_L/\mu_L$ (p. 651), with $U_L$ read
# as $U_{LS}$. The paper compares at the gas load $F_s = U_{gS}\sqrt{\rho_g}$ in (m/s)(kg/m³)$^{0.5}$.
#
# **The fold (derived by the page, not in the paper).** Let $X$ be the pressure drop over its flooding value, $h_0$
# the holdup at $X = 0$ and $c = K_2 h_0$. Eq. 24 gives $h_t = h_0(1-X)^{-1/3}$, so eq. 30 reads
#
# $$\Phi(X) \equiv X\left[1 - c\,(1-X)^{-1/3}\right]^5 = \frac{A U_{gS}^2 + B U_{gS}}{(\Delta P/\Delta Z)_{flood}},
#   \qquad 0 < X < 1 - c^3.$$
#
# $\Phi$ is zero at both ends and has one maximum in between, at the $X_f$ that solves
#
# $$c = \frac{(1-X_f)^{4/3}}{1 + \frac23 X_f}.$$
#
# The right side falls from 1 to 0, so $X_f$ is unique for $0 < c < 1$. Below the dry pressure drop $\Phi(X_f)$ there
# are two roots, above it none. For every $0 < c < 1$, $X_f < 1$ (at $c \geq 1$ eq. 30 has no solution at any gas load): **that the fold lies below the flooding input is an
# identity of this model class, not a result. How far below is the result.** At a fixed liquid load $X_f$ does not depend on
# the flooding input, so the fold pressure drop is proportional to it.
#
# Two more relations follow. The direct substitution $X \leftarrow d\,[1 - c\,y]^{-5}$, with $y = (1-X)^{-1/3}$ and $d$ the
# right side of eq. 30, has at a root the contraction ratio
# $G' = 5Xcy/[3(1-X)(1-cy)]$, which is 1 at the fold. And the fold load moves with the flooding input with elasticity
# $(AU + B)/(2AU + B)$, between 0.5 (inertial) and 1 (viscous) at a fixed liquid load; at total reflux the liquid load rises with the gas load and the elasticity is smaller (printed in R5). Each is checked against a second route below.
#
# | symbol | meaning | code |
# |---|---|---|
# | $S$, $\epsilon$ | corrugation side, void fraction | `geom` |
# | $h_t$, $h_0$ | total holdup, holdup at zero pressure drop | `Bed.holdup`, `Bed.h0` |
# | $\Delta P/\Delta Z$, $X$ | pressure drop, Pa/m, and its ratio to the flooding input | `dP`, `X` |
# | $c$ | $K_2 h_0$ | `Bed.c` |
# | $\Phi$ | reduced eq. 30 | `Bed.phi` |
# | $F_s$ | gas load | `F` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed:** every constant above; $g$ = 9.8 m/s² and the flooding value 1025 Pa/m (p. 643); $S$ and $\epsilon$ of
# eight packings (Table II, p. 643; they make five different pairs of corrugation side and void fraction) and five (Table IV, p. 648); the properties of cyclohexane/n-heptane at 0.33,
# 1.63 and 4.14 bar (Table III, p. 648).
#
# **Not printed:** the corrugation angle $\theta$ of any packing; the properties of air and water; a definition of
# $Re_g$; a measure of fit; what the calculation does when the substitution finds no root.
#
# **CHOSEN by the page**, each with its reason:
#
# - $\theta$ = 45° for every packing, recovered from the paper's calculated points in R3. It is not a printed or a
#   manufacturer's value. The paper says that the only packing characteristics its model needs are the packing size and the void fraction
#   (p. 649), although the abstract (p. 641) names the corrugation angle among the
#   variables of the model; the two agree if one angle was used for all packings.
# - Air and water at 20 °C, standard rounded values typed in by the page. This set was picked after its score against the figures was
#   seen, so the scores at 15 and 25 °C stand beside it wherever a count depends on it.
# - The liquid loads of the figure legends (0.007, 0.021, 0.035 m/s), not the lower bound 0.0068 m/s of Table II, and
#   0.014 m/s for one series of Fig. 9 (R3).
# - $Re_g = U_{ge}S\rho_g/\mu_g$, which is what eq. 23 requires; $h_L$ of eq. 20 equal to $h_t$, as eq. 30 has it.
# - Exact total reflux in distillation, $U_{LS} = U_{gS}\rho_g/\rho_L$.
# - Levels are compared up to 0.8 of the fold load in Figs. 10 to 13. A measured flood load is where a straight line
#   in log-log coordinates between two visible markers crosses 1025 Pa/m.
# - The thresholds of the verdicts: rms 0.05, angles from 43° to 47°, spread 3 %, "within 10 %", and
#   900 Pa/m, the lower end of the printed range.
#
# **Assumptions of the paper:** liquid flows as a film; one friction law and one flooding pressure drop for all packings.

# %%
TABLES = {k: load_data(f"rocha-1993-{f}.csv", page=PAGE) for k, f in {
    "table2": "table2-packings", "table3": "table3-conditions", "table4": "table4-packings",
    "fig78": "figs7-8-calculated", "fig9": "fig9-calculated", "cells": "flood-cells", "srp2": "figs10-13-srp2",
    "visible": "figs10-13-measured-visible", "brackets": "measured-flood-brackets", "highest": "highest-measured"}.items()}
D, C0 = M.assemble(TABLES), M.C0
for k, g in D["packings"].items():
    print(f"{k:<14} S = {g[0]:<7} m  void fraction {g[1]}")
for p, q in D["distillation"].items():
    print(f"{p} bar: {q}")
print(f"air/water, 20 C (CHOSEN): {M.WATER[20]}")

# %% [markdown]
# ## The data
#
# Tables II, III and IV are typed from the page images. Apart from the relative static holdups of Table I, every holdup and pressure drop of the paper is in a figure, so
# the rest is **DIGITISED** (tier 4), with a provenance sidecar per file:
#
# - the paper's own **calculated** points of Figs. 7 and 8 (air/water pressure drop), Fig. 9 (air/water holdup) and Figs. 10
#   to 13 (distillation, "SRP II"). These are model output, not measurements: they show what the authors' calculation gave;
# - **measured** points: the pairs of visible markers that bracket 1025 Pa/m, and the fully visible measured
#   markers of Figs. 10 to 13. The second set is a biased selection, because a measured marker that agrees with a
#   calculated one is hidden under it.
#
# Reading errors are about 3 % in pressure drop and holdup and 1 % in $F_s$. The calculated points of Figs. 7 and 8 sit on a
# regular grid of $F_s$, which makes those abscissae exact.

# %%
for f in ("table2-packings", "table3-conditions", "table4-packings", "figs7-8-calculated", "fig9-calculated", "flood-cells",
          "figs10-13-srp2", "figs10-13-measured-visible", "measured-flood-brackets", "highest-measured"):
    print(cite_data(load_meta(f"rocha-1993-{f}.csv", page=PAGE)))
print("check values:", cite_data(load_meta("check_values.csv", page=PAGE)))
print({k: len(v) for k, v in TABLES.items()}, "rows")

# %% [markdown]
# ## PyMRM implementation
#
# The model is algebraic: no operator, no grid, no boundary condition, no order of convergence. pymrm supplies
#
# - **`checks.find_roots`**: a scan of $\Phi(X) = d$ over the whole physical range $0 < X < 1 - c^3$ with 2000 points, then a
#   refinement of each sign change. It returns two roots, or none. A solver that returns one number cannot show that
#   there is no solution;
# - **`newton`** on the pair of eqs. 24 and 20 in $(h_t/h_0, X)$, both of order one, with an exact Jacobian and the
#   bounds $h_t/h_0 < 1/c$ and $X < 1$, outside which the equations have no value;
# - **`continuation`** of that pair in the gas load, which stops at a fold and reports it.
#
# The fold itself comes from the closed form above. Its check is the zero of the derivative of the dimensional eq. 30.
#
# Every row of the check table must agree with the page before the first result. Its roots and folds come from an independent route:
# the dimensional equations at 30 digits, by bisection and a numerical derivative, without the reduced variable or the
# closed form. The rows for the coefficients and for eqs. 16, 27 and 28 evaluate the same formulas a second time and guard the
# transcription only. The rows named `DIG_` repeat the statistics of the digitised files and guard
# their handling, not the readings.

# %%
B = {}
for name in M.STUDIES:
    _s = time.time()
    B.update(M.run(C0, (name,), D))
    TIMES[name] = time.time() - _s
CHECK = assert_check_values(M.check_rows(D, B), page=PAGE)
bed = M.Bed(D["packings"]["Flexipac 2"], M.WATER[20], 0.007)
JAC = checks.check_jacobian(lambda x: bed.pair(x, 3.0), np.array([1.1, 0.4]))
assert JAC["ok"], "exact Jacobian of the pair"
assert B["_c10_basin_wrong"] == 0 and B["c9_success"] == 0
assert B["c1_rms"] <= 0.05 and B["c5_hits"] == 16 and B["_semilog_ok"] and B["c4_worst"] < 900 and 43 <= B["c2_min"] <= B["c2_max"] <= 47, "stop rule"

# %% [markdown]
# ## Results
#
# ### The message

# %%
say("**For the paper's input of 1025 Pa/m, eq. 30 has two roots up to a fold and none beyond, and the fold lies at <<a:.0f>> to <<b:.0f>> Pa/m "
    "for the eight air/water packings of Table II at 0.007 to 0.035 m/s and at <<e:.0f>> to <<f:.0f>> Pa/m for the twelve distillation cases, "
    "below the 900 to 1200 Pa/m that the paper reports for incipient flooding in most of its data. That the fold lies below the input itself holds "
    "for every packing of this model class (an identity); how far below is the result. "
    "The points that Figs. 7 and 8 show at 1000 and 2000 Pa/m (called flagged here; the paper does not say how they were made) do not solve eq. 30: at 2000 Pa/m the effective gravity is "
    "negative, and at 1000 Pa/m the plotted gas load gives a dry pressure drop at least <<k:.2f>> times the one eq. 30 "
    "allows, the smallest over water at 15, 20 and 25 °C with the reading error included. Direct substitution from the dry pressure drop finds the "
    "lower root up to the fold and leaves the domain beyond it. This reading does not "
    "reproduce every point of the paper: in distillation, <<n:d>> of its own regular calculated points (those that follow the curve of a series, "
    "unlike the flagged ones) lie beyond the "
    "fold at the printed conditions, <<n1:d>> of them by more than the 1 % reading error in gas load, the farthest by <<w2:.0f>> %. The page names no cause.**",
    a=B["c4_aw_min"], b=B["c4_aw_max"], e=B["c4_di_min"], f=B["c4_di_max"],
    k=B["flag_excess_least"],
    n=B["dist_beyond"], n1=B["dist_beyond_1pct"], w2=100 * (B["dist_worst"] - 1))
say("The angle (45°) and the water properties (20 °C) are CHOSEN. At 15 °C, 25 °C and 60° the largest air/water fold pressure drop is "
    "<<a:.0f>>, <<b:.0f>> and <<c:.0f>> Pa/m. The size scales with the input: with 1200 Pa/m instead of 1025 the air/water folds lie "
    "at <<d:.0f>> to <<e:.0f>> Pa/m, below that input again but no longer all below 900 Pa/m.",
    a=B["alt_15C_c4_aw_max"], b=B["alt_25C_c4_aw_max"], c=B["alt_60deg_c4_aw_max"], d=B["alt_1200_c4_aw_min"],
    e=B["alt_1200_c4_aw_max"])

# %% [markdown]
# ### R1. One equation, two roots

# %%
say("Test condition: Flexipac 2, air/water at 20 °C, 45°, $U_{LS}$ = 0.007 m/s, $F_s$ = 3.0. Eq. 30 has two roots, "
    "<<lo:.3f>> Pa/m with a holdup of <<hl:.5f>> and <<up:.3f>> Pa/m with a holdup of <<hu:.5f>>. "
    "The substitution finds the lower one. `newton` on the pair $(h_t/h_0, X)$, started from the dry "
    "state, gives the same root as the scan (relative gap below $10^{-9}$, here <<g:.0e>>; and here <<g2:.0e>> for Gempak 2A at "
    "1.63 bar and $F_s$ = 2).", lo=B["test_lower"], up=B["test_upper"], hl=B["test_lower_holdup"],
    hu=B["test_upper_holdup"], g=B["c8_gap_aw"], g2=B["c8_gap_distillation"])

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
for u, col in zip(M.LOADS, (BLUE, ORANGE, GREEN)):
    b = M.Bed(D["packings"]["Flexipac 2"], M.WATER[20], u)
    Xf = b.fold_X()
    lo_, up_ = np.linspace(1e-3, Xf, 300), np.linspace(Xf, (1 - b.c**3) * (1 - 1e-9), 300)
    F, P = b.fold()
    for X, ls in ((lo_, "-"), (up_, "--")):
        Fx = [b.load(b.PF * b.phi(x)) for x in X]
        ax[0].plot(Fx, b.PF * X, ls, color=col, label=f"$U_{{LS}}$ = {u} m/s" if ls == "-" else None)
        ax[1].plot(Fx, [b.holdup(b.PF * x) for x in X], ls, color=col)
    ax[0].plot(F, P, "o", color=col, ms=6)
    ax[1].plot(F, b.holdup(P), "o", color=col, ms=6)
    if u != 0.035:
        s_ = [r for r in D["fig78"] if r["packing"] == "Flexipac 2" and r["U_LS_legend_m_s"] == u]
        for kind, mk in (("regular", "."), ("flagged", "x")):
            ax[0].plot([r["F_s_grid"] for r in s_ if r["kind"] == kind], [r["dPdZ_read_Pa_m"] for r in s_ if r["kind"] == kind],
                       mk, color="k" if kind == "regular" else col, ms=5 if kind == "regular" else 8, mew=2, zorder=3)
ax[0].axhspan(900, 1200, color=GREY, alpha=0.2, lw=0)
ax[0].axhline(1025, color=GREY, lw=1)
ax[0].text(1.9, 1230, "printed 900 to 1200 Pa/m, input 1025", fontsize=8, color=GREY)
ax[0].plot([], [], "k.", label="paper, calculated (Fig. 7)")
ax[0].plot([], [], "x", color=GREY, mew=2, label="paper, at 1000 and 2000 Pa/m")
ax[0].set(xlabel="$F_s$, (m/s)(kg/m³)$^{0.5}$", ylabel="pressure drop, Pa/m", ylim=(0, 2100), xlim=(0, 4.6),
          title="Flexipac 2: lower (solid) and upper (dashed) root")
ax[1].set(xlabel="$F_s$, (m/s)(kg/m³)$^{0.5}$", ylabel="total holdup", ylim=(0, 0.4), xlim=(0, 4.6),
          title="Holdup on the same branches")
ax[0].legend(fontsize=8, loc="upper left")
plt.tight_layout()
plt.show()

# %% [markdown]
# A cross belongs to the curve of its own colour. The orange one at $F_s$ = 3.0 and 1000 Pa/m (0.021 m/s) lies on the blue
# curve by coincidence: it is no solution at its own liquid load.

# %% [markdown]
# ### R2. Where the fold lies

# %%
print("fold: gas load F_s and pressure drop (Pa/m), 45 deg, input 1025 Pa/m")
print(f"{'air/water, 20 C':<16}" + "".join(f"{u:>9} m/s      " for u in M.LOADS))
for k in D["table2"]:
    print(f"{k:<16}" + "".join("{:8.3f} {:6.1f}    ".format(*B["_aw"][k, u]) for u in M.LOADS))
print(f"{'total reflux':<16}" + "".join(f"{p:>9} bar      " for p in D["distillation"]))
for k in D["measured_at_reflux"]:
    print(f"{k:<16}" + "".join("{:8.3f} {:6.1f}    ".format(*B["_di"][k, p]) for p in D["distillation"]))
XC = max(M.Bed(D["packings"][k], M.WATER[20], u).fold_X() for k in D["table2"] for u in np.geomspace(1e-9, 0.035, 60))
say("The closed form and the zero of the derivative of the dimensional equation agree to better than $10^{-8}$ in pressure drop and "
    "gas load over 15 air/water cases (here <<g:.0e>> and <<h:.0e>>). The largest of the 36 tabulated fold pressure drops is <<m:.0f>> Pa/m. "
    "The unprinted angle cannot lift it to 900: $c \\propto (\\sin\\theta)^{-8/15}$, so at a fixed liquid load 90° gives the highest fold, and "
    "with 30 °C water at 0.0068 m/s, the lowest liquid load of Table II, it is <<b:.1f>> Pa/m, <<p:.1f>> % under 900. At total reflux 90° does not "
    "give the highest fold: the largest of the twelve distillation folds is <<d90:.1f>> Pa/m at 90° and <<d45:.1f>> Pa/m at 45°.",
    g=B["c3_gap_dP"], h=B["c3_gap_Fs"], m=max(B["c4_aw_max"], B["c4_di_max"]), b=B["c4_bound"], p=100 * (1 - B["c4_bound"] / 900),
    d90=B["c4_di_max_90"], d45=B["c4_di_max"])
say("**When the verdict changes.** The fold approaches the input as $c \\to 0$. At 45° and 20 °C every Table II packing "
    "folds below 900 Pa/m at liquid loads above <<u:.5f>> m/s; below that load at least one folds higher. "
    "At the page's loads the largest air/water fold reaches 900 Pa/m when the flooding input is raised to <<i:.0f>> Pa/m. The "
    "verdict is about the paper's input of 1025 Pa/m. The identity $X_f < 1$ was also evaluated for liquid loads from "
    "$10^{-9}$ to 0.035 m/s (largest $X_f$ here <<x:.6f>>). The authors, citing Fair and Bravo (1990), remark that \"flooding does not necessarily occur at the same pressure drop for all liquid loadings\" "
    "(p. 643); the fold pressure drop of this model does not either, as the figure below shows.", u=B["c4_flip_load"], i=B["c4_flip_input"], x=XC)

# %%
fig, ax = plt.subplots(figsize=(7.2, 4.3))
us = np.geomspace(3e-4, 0.05, 60)
for k, col in zip(D["distinct"], (BLUE, ORANGE, GREEN, RED, "#CC79A7")):
    ax.plot(us, [M.Bed(D["packings"][k], M.WATER[20], u).fold()[1] for u in us], color=col, label=f"{k}, S = {D['packings'][k][0] * 1e3:g} mm")
ax.axhspan(900, 1200, color=GREY, alpha=0.2, lw=0)
ax.axhline(1025, color=GREY, lw=1)
ax.axvspan(0.007, 0.035, color=BLUE, alpha=0.06, lw=0)
ax.text(0.0072, 480, "loads of the figures", fontsize=8, color=GREY)
ax.text(3.2e-4, 1150, "printed range of incipient flooding", fontsize=8, color=GREY)
ax.set(xscale="log", xlabel="$U_{LS}$, m/s", ylabel="fold pressure drop, Pa/m", ylim=(450, 1220),
       title="The fold lies below the input (line), air/water, 45°")
ax.legend(fontsize=8, loc="lower left")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### R3. The paper's own calculated points (DIGITISED)

# %%
say("**Level and angle.** Over the <<n:d>> regular calculated points of Figs. 7 and 8, the rms of ln(read/eq. 30) is <<r:.4f>> (mean "
    "<<m:+.4f>>), about the reading error; points without a root: <<z:d>>. A one-parameter fit of the angle to these points gives "
    "<<t:.1f>>°; the four packings of Figs. 10 to 13, below 0.8 of the fold load, give <<lo:.1f>>° to <<hi:.1f>>°, Sulzer BX "
    "included (<<bx:.1f>>°). So these figures were computed close to 45°, in this page's reading of the equations. With water at 15 and 25 °C the "
    "fit to Figs. 7 and 8 moves to <<t15:.1f>>° and <<t25:.1f>>°.",
    n=B["_c1_n"], r=B["c1_rms"], m=B["c1_mean"], z=B["c1_no_root"], t=B["c2_figs78"],
    lo=min(v for k, v in B["_fits"].items() if k != "Figs. 7 and 8"), hi=B["c2_max"], bx=B["c2_bx"], t15=B["alt_15C_angle"], t25=B["alt_25C_angle"])
say("**The points at 1000 and 2000 Pa/m.** Each of the <<n:d>> series of Figs. 7 and 8 ends in two markers at one gas load, near 1000 and 2000 Pa/m. "
    "2000 Pa/m exceeds the input, so eq. 26 gives a negative effective gravity and eq. 24 no holdup. Eq. 30 does reach 1000 Pa/m on its upper branch, but at a "
    "much lower gas load: at the plotted load the dry pressure drop is at least <<e:.2f>> times the one that eq. 30 allows at 1000 Pa/m "
    "(<<e15:.2f>> at 15 °C, <<e25:.2f>> at 25 °C). At the lowest read of these markers, <<q:.0f>> Pa/m, the factor is still <<el:.2f>>.",
    n=B["_flag_n"], e=B["flag_excess_min"], e15=B["alt_15C_flag_excess_min"], e25=B["alt_25C_flag_excess_min"],
    q=B["_flag_read"], el=B["flag_excess_lowest_read"])
say("**Where the regular points stop.** For 16 calculated series (14 of Figs. 7 and 8, two of Fig. 9; 10 distinct model curves) `find_roots` gives two roots at the last regular "
    "gas load and none at the first flagged one in <<h:d>> of 16 at 20 °C, but in only <<h15:d>> at 15 °C, <<h25:d>> at 25 °C (misses up to "
    "<<m15:.1f>> and <<m25:.1f>> %) and <<ht:d>> with the liquid loads of Table II. The count is that sensitive because the cells are "
    "narrow: a common factor on all fold loads keeps 16 of 16 only between <<s0:.4f>> and <<s1:.4f>>. "
    "It says that one property set near 20 °C places all folds, not that the paper used it.",
    h=B["c5_hits"], h15=B["alt_15C_c5_hits"], h25=B["alt_25C_c5_hits"], m15=100 * B["alt_15C_c5_worst_miss"],
    m25=100 * B["alt_25C_c5_worst_miss"], ht=B["alt_table2_loads_c5_hits"], s0=B["c5_scale_lo"], s1=B["c5_scale_hi"])
say("**Fig. 9.** Eq. 24 at the lower root gives the calculated holdups with an rms of <<r:.4f>>, provided the Gempak 4A series with the legend "
    "0.035 m/s is taken at 0.014 m/s: it lies below the 0.021 m/s series, although eq. 24 gives $h_t \\propto U_{LS}^{0.6}$. "
    "The six flagged holdups are <<a:.2f>> to <<b:.2f>> times $h_0$, a spread of <<s:.1f>> %, although the folds of these curves have multiples "
    "from <<c:.2f>> to <<d:.2f>>. One multiple of $h_0$ means one pressure drop in eq. 24, <<p:.0f>> Pa/m, for all six. They share a value; they are not roots of eq. 30.",
    r=B["c7_rms"], a=B["c6_min"], b=B["c6_max"], s=100 * B["c6_spread"], c=B["c6_fold_multiple_min"], d=B["c6_fold_multiple_max"], p=B["c6_implied_dP"])

# %%
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
v_, reg = B["_c1_v"], [r for r in D["fig78"] if r["kind"] == "regular"]
for fg, col in ((7, BLUE), (8, ORANGE)):
    i = [j for j, r in enumerate(reg) if r["figure"] == fg]
    ax[0].plot([reg[j]["F_s_grid"] / M.Bed(D["packings"][reg[j]["packing"]], M.WATER[20], reg[j]["U_LS_legend_m_s"]).fold()[0] for j in i],
               np.exp(v_[i]), ".", color=col, label=f"Fig. {fg}, calculated (DIGITISED)")
ax[0].axhline(1, color=GREY, lw=1)
ax[0].set(xlabel="$F_s$ / fold load", ylabel="read / eq. 30", ylim=(0.8, 1.2), title="Level of the regular points, Figs. 7 and 8")
ax[0].legend(fontsize=8)
for j, r in enumerate(D["cells"]):
    F = {T: M.Bed(D["packings"][r["packing"]], M.WATER[T], r["U_LS_used_m_s"]).fold()[0] for T in (15, 20, 25)}
    ax[1].plot([r["F_s_last_regular"] / F[20], r["F_s_first_flagged"] / F[20]], [j, j], color=GREY, lw=5, alpha=0.4, solid_capstyle="butt")
    ax[1].plot([F[15] / F[20], F[25] / F[20]], [j, j], "|", color=RED, ms=7)
ax[1].axvline(1, color=BLUE, lw=1.5)
ax[1].set_yticks(range(len(D["cells"])), [f"{r['packing']}, {r['U_LS_used_m_s']}" for r in D["cells"]], fontsize=7)
ax[1].set(xlabel="$F_s$ / fold load at 20 °C", title="Last regular to first flagged point (grey);\nfold at 20 °C (blue), at 15 and 25 °C (red)")
plt.tight_layout()
plt.show()

# %%
_w = B["_dist_worst"]
say("**Distillation, unresolved.** At the printed conditions of Table III the level of the paper's calculated points agrees below 0.8 of the "
    "fold load (rms <<r:.3f>>, <<n:d>> points; the limit 0.8 is CHOSEN). Above it the gap has one sign: <<nb:d>> of the <<nn:d>> regular points between 0.8 of the fold load and the fold "
    "lie below eq. 30 (mean of ln(read/eq. 30): <<nm:+.1f>> %), and over all <<na:d>> points that have a root the rms is <<ra:.3f>>. For comparison, <<ab:d>> of the <<an:d>> air/water points "
    "of Figs. 7 and 8 in that range lie below (mean of ln(read/eq. 30): <<am:+.1f>> %). Near flooding the reading fails: only <<c:d>> of 12 folds lie between the last regular and the first "
    "flagged point, and <<b:d>> regular points lie beyond the fold, where eq. 30 has no root; <<b1:d>> of them by more than the 1 % reading "
    "error. The farthest is <<k>> at <<p>> bar, read at $F_s$ = <<x:.2f>> against a fold at <<f:.2f>>. A flooding input of 1100 or 1200 Pa/m "
    "would place <<c11:d>> or <<c12:d>> of 12, with <<b11:d>> or <<b12:d>> points beyond, but the paper states that \"All calculations are based currently on a value of "
    "flooding pressure drop of 1025 Pa/m\" (p. 649), although p. 643 says of the expressions that carry that value (the effective gravity) \"These expressions are only valid for the air/water system and for the packings studied\" "
    "and asks for a value between 900 and 1200 Pa/m for other systems; and on the air/water series 1200 Pa/m places <<a12:d>> of 16. So the page's reading of "
    "the calculation does not reproduce all plotted points.",
    nb=B["dist_near_below"], nn=B["_dist_near_n"], nm=100 * B["dist_near_mean"], na=B["_dist_all_n"], ra=B["dist_rms_all"],
    ab=B["_aw_near_below"], an=B["_aw_near_n"], am=100 * B["_aw_near_mean"],
    r=B["dist_rms"], n=B["_dist_n"], c=B["dist_cells"], b=B["dist_beyond"], b1=B["dist_beyond_1pct"], k=_w[1], p=_w[2], x=_w[3], f=_w[4],
    c11=B["alt_1100_dist_cells"], c12=B["alt_1200_dist_cells"], b11=B["alt_1100_dist_beyond"], b12=B["alt_1200_dist_beyond"],
    a12=B["alt_1200_c5_hits"])
fig, ax = plt.subplots(1, 4, figsize=(13, 3.9), sharey=True)
for a, k in zip(ax, D["measured_at_reflux"]):
    for p, col in zip(D["distillation"], (BLUE, ORANGE, GREEN)):
        Ff = B["_di"][k, p][0]
        F = np.linspace(1.0, Ff * (1 - 1e-9), 120)
        a.plot(F, [M.reflux_bed(D["packings"][k], D["distillation"][p], x).lower(x) for x in F], color=col, lw=1.2)
        a.plot(*B["_di"][k, p], "o", color=col, ms=5)
        for kind, mk in (("regular", "+"), ("flagged", "x")):
            s_ = [r for r in D["srp2"] if r["packing"] == k and r["pressure_bar"] == p and r["kind"] == kind]
            a.plot([r["F_s_read"] for r in s_], [r["dPdZ_read_Pa_m"] for r in s_], mk, color=col, ms=6, label=f"{p} bar" if kind == "regular" else None)
    a.set(xscale="log", yscale="log", title=k, xlabel="$F_s$", ylim=(30, 2500), xlim=(0.95, 4.5))
    a.set_xticks([1, 2, 3, 4], ["1", "2", "3", "4"])
    a.minorticks_off()
ax[0].set_ylabel("pressure drop, Pa/m")
ax[0].legend(fontsize=8)
fig.suptitle("Figs. 10 to 13: the paper's calculated points (+ regular, x flagged; DIGITISED), eq. 30 (lines) and its fold (o)", fontsize=10)
plt.tight_layout()
plt.show()

# %%
print("readings scored: Figs. 7, 8 level (points without a root); flood cells of 16; distillation cells of 12, points beyond")
print(f"  {'page (45 deg, 20 C, 1025 Pa/m)':<34} {B['c1_rms']:.3f} ({B['c1_no_root']})   {B['c5_hits']:>2}   {B['dist_cells']}, {B['dist_beyond']}")
for t, lab in (("15C", "water at 15 C"), ("25C", "water at 25 C"), ("table2_loads", "0.0068 m/s per 0.007 (Table II)"), ("60deg", "60 deg for all")):
    print(f"  {lab:<34} {B[f'alt_{t}_c1_rms']:.3f} ({B[f'alt_{t}_c1_no_root']})   {B[f'alt_{t}_c5_hits']:>2}")
for p in (900, 1100, 1200):
    print(f"  {f'flooding input {p} Pa/m':<34} {'':9}   {B[f'alt_{p}_c5_hits']:>2}   {B[f'alt_{p}_dist_cells']}, {B[f'alt_{p}_dist_beyond']}")

# %%
print("single readings tried against the distillation mismatch (best of a grid, most folds placed first, then fewest points beyond)")
print(f"  {'reading':<14} {'folds placed':>12} {'beyond':>7} {'distillation rms':>17} {'air/water rms':>14} {'air/water mean':>15}")
for lab, c_, b_, dr_, ar_, am_ in B["_readings"]:
    print(f"  {lab:<14} {c_:>9} /12 {b_:>7} {dr_:>17.3f} {ar_:>14.3f} {am_:>+15.3f}")
say("One flooding input for all packings (grid step 10 Pa/m) places at most <<c1:d>> of 12 folds; one angle for all packings (step 0.5°) at most <<c2:d>>, and then the air/water "
    "level has a mean of <<m2:+.0f>> %. At 50° <<b3:d>> point lies beyond, and the rms of the distillation level rises from <<r0:.3f>> to <<r3:.3f>>. Neither a single flooding input nor a single corrugation angle, the two that were tried, removes the mismatch.",
    c1=B["_readings"][1][1], c2=B["_readings"][2][1], m2=100 * B["_readings"][2][5], b3=B["_readings"][3][2], r0=B["_readings"][0][3], r3=B["_readings"][3][3])

# %% [markdown]
# ### R4. The recommended algorithm near the fold

# %%
say("**Below the fold** the direct substitution from the dry pressure drop climbs to the lower root. For Flexipac 2 at 0.007 m/s it needs "
    "<<a:d>>, <<b:d>>, <<c:d>> and <<d:d>> iterations at 0.5, 0.9, 0.99 and 0.999 of the fold load (relative step below $10^{-6}$, CHOSEN). At 0.9 the ratio of successive "
    "errors is <<r:.5f>> and the closed form gives $G'$ = <<g:.5f>>.",
    a=B["c10_count_050"], b=B["c10_count_090"], c=B["c10_count_099"], d=B["c10_count_0999"], r=B["c10_ratio"], g=B["c10_gprime"])
say("**Beyond the fold** the iterate rises until $1 - K_2 h_t$ or the effective gravity is negative. The starting values "
    "tested are the dry value and 0, 25, 50, 75 and 95 % of the physical range, at 1.001, 1.01 and 1.05 of the fold load of two curves: "
    "<<n:d>> of <<m:d>> runs leave the domain. The reason is general: the map rises with $X$ and lies above the "
    "diagonal everywhere when there is no root. Below the fold a start between the roots goes to the lower one and a start "
    "above the upper root leaves the domain (tested at 0.9 of the fold load on the same two curves).", n=B["c10_leaves"], m=len(B["_ends"]))
for k, u, last, F, ok, msg, _, _ in B["_march"]:
    print(f"continuation, {k}, {u} m/s: reached every load: {ok}; last load {last:.5f}, fold {F:.5f} (short by {1 - last / F:.1e}); {str(msg)[:80]}")
say("`continuation` with steps of 0.2 in $F_s$ stops within $10^{-3}$ of the closed-form fold load on both series and names a turning point as a possible cause. "
    "It cannot tell a fold from a failing corrector; the empty root scan beyond the fold does.")
say("**No inflection on the axes of the paper's figures.** At a fixed liquid load the slope of the log-log curve is "
    "$s = \\frac{2AU+B}{AU+B}\\cdot\\frac{1}{1-G'}$. Both factors are at least 1 and rise with $U$ along the lower branch, so $s$ rises from "
    "1 at low load to infinity at the fold. On linear axes $dP/dU = sP/U$ (with $P$ the pressure drop) rises too. So, at a fixed liquid load, on logarithmic axes, those of the paper's pressure-drop figures (Figs. 7, 8 and 10 to 13), "
    "and on linear axes the lower branch of eq. 30 has no inflection in the mathematical sense: <<ll:d>> of 24 curves change curvature on it on linear axes, and <<lu:d>> of 24 do on the upper "
    "branch (Flexipac 2 at 0.007 m/s at $F_s$ = <<f2:.2f>>). A plot of log pressure drop against a linear gas load does have an inflection "
    "on the lower branch, because its slope $s/U$ is large at both ends: at <<a:.3f>> to <<b:.3f>> of the fold load on the 24 curves, so it does not mark the flooding gas rate either. "
    "If the paper means the sharp rise (p. 643), that rise ends at the fold. Finite differences on 24 curves of 400 points agree with the "
    "closed form to better than $10^{-5}$ (here <<g:.0e>>), and the smallest increase of the slope between points is <<m:.5f>>.",
    g=B["c11_slope_gap"], m=B["c11_min_step"], a=B["c11_semilog_min"], b=B["c11_semilog_max"], ll=sum(c > 0 for c in B["_lin_lower"]),
    lu=sum(c > 0 for c in B["_lin_upper"]), f2=B["_lin_upper_F2"])

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
Ff, Pf = bed.fold()
for fr, col in ((0.9, BLUE), (0.99, ORANGE), (0.999, GREEN), (1.001, RED), (1.01, "#CC79A7")):
    xs = np.array(bed.substitution(fr * Ff)["xs"])
    xs = xs[(xs > 0) & (xs < 1)]
    ax[0].plot(range(len(xs)), xs * bed.PF, ".-", ms=4, lw=1, color=col, label=f"{fr} of the fold load")
ax[0].axhline(Pf, color=GREY, lw=1, ls="--")
ax[0].text(47, Pf + 8, "fold", color=GREY, fontsize=8)
ax[0].set(xlabel="iteration", ylabel="pressure drop, Pa/m", title="Direct substitution from the dry value\nFlexipac 2, 0.007 m/s")
ax[0].legend(fontsize=8)
X = np.linspace(0.01, bed.fold_X() * 0.995, 300)
U = np.array([bed.load(bed.PF * bed.phi(x)) for x in X])
Uv = U / bed.sg
ax[1].plot(U / Ff, (2 * bed.A * Uv + bed.B) / (bed.A * Uv + bed.B) / (1 - np.array([bed.contraction(x) for x in X])), color=BLUE)
ax[1].set(yscale="log", xlabel="$F_s$ / fold load", ylabel="d ln(pressure drop) / d ln $U_{gS}$", title="The slope rises all the way to the fold")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### R5. The fold load against measured flood loads (DIGITISED)

# %%
print(f"{'packing':<14} {'U_LS (m/s)':>13} {'P (bar)':>12}  {'markers F_s':>14}  measured at 1025   fold   fold/measured")
for k, u, p, a, b, Fm, F in B["_flood"]:
    print(f"{k:<14} {u:>13} {p:>12}  {a:6.3f} {b:6.3f}  {Fm:12.3f} {F:12.3f} {F / Fm:10.3f}")
say("The authors read a flood point off these curves themselves: \"Figures 7-9 indicate that the predictions of the flood point by this model in the air/water system appear reasonable\", "
    "and for distillation \"An accurate indication of the flood point is also achieved\" (p. 649). Of their holdup model, with measured pressure drops put in (Fig. 5), they say \"the model predicts a sharp increase in holdup at the experimentally-obtained flood point\" (p. 645); the page does not test that. The numbers below measure the two statements of p. 649. "
    "<<u:d>> of <<a:d>> measured series have two digitised markers, one on either side of 1025 Pa/m, and are used (the highest marker below it and the lowest above it); "
    "<<r:d>> of the <<a:d>> reach 1025 Pa/m at all. Of those, <<x:d>> are not used (Flexipac 1 at 0.007 m/s and Gempak 2A at 1.63 bar): their markers next below it are partly covered by other symbols and were not digitised; <<o:d>> do not reach it.", u=B["series_used"], a=B["_series_all"],
    r=sum(r_["dPdZ_highest_Pa_m"] >= 1025 for r_ in D["highest"]), x=sum(r_["dPdZ_highest_Pa_m"] >= 1025 for r_ in D["highest"]) - B["series_used"],
    o=B["_series_all"] - sum(r_["dPdZ_highest_Pa_m"] >= 1025 for r_ in D["highest"]))
print(f"series whose highest visible measured marker is below 1025 Pa/m: highest load against the fold load")
print(f"  {'figure':<6} {'packing':<14} {'U_LS / bar':<22} {'F_s':>6} {'Pa/m':>6} {'fold F_s':>9} {'ratio':>6}  note")
for fg_, pk_, ul_, pb_, Fh_, dh_, Ff_, rt_, nt_ in B["_not_reached"]:
    print(f"  {fg_:<6} {pk_:<14} {str(ul_) if pb_ == 'atmospheric' else str(pb_) + ' bar':<22} {Fh_:6.3f} {dh_:6.0f} {Ff_:9.3f} {rt_:6.3f}  {nt_[:60]}")
G4A = [r_ for r_ in B["_not_reached"] if r_[1] == "Gempak 4A" and str(r_[2]) == "0.021"][0]
BX = [r_ for r_ in B["_not_reached"] if r_[1] == "Sulzer BX" and str(r_[3]) == "0.33"][0]
G2A = [r_ for r_ in B["_not_reached"] if r_[1] == "Gempak 2A" and str(r_[3]) == "0.33"][0]
say("The Gempak 4A series at 0.021 m/s (Fig. 8) is one of them: its highest visible marker is at $F_s$ = <<f:.2f>>, <<p:.0f>> Pa/m, a ratio of <<g:.2f>> to a fold at <<ff:.2f>>. "
    "So the count of agreement below (<<w:d>> of <<n:d>> within 10 %) describes the <<u:d>> series of <<a:d>> that pass the rule, and not all measured series. "
    "A highest marker below 1025 Pa/m still gives a lower bound of the measured load at 1025 Pa/m. If the pressure drop of this Gempak 4A series rises at least with the square of "
    "the gas load above its highest marker, the measured load at 1025 Pa/m is at most <<m:.2f>> and its fold load is at least <<e:.0f>> % above it (<<e2:.0f>> % with the second reading of that marker, 820 Pa/m "
    "at $F_s$ = 1.42), so it would not pass the 10 % test. Sulzer BX at 0.33 bar (Fig. 13) misses it on the other side: its highest marker, partly covered by a calculated one, is at "
    "$F_s$ = <<bf:.2f>>, <<bp:.0f>> Pa/m, which is <<br:.2f>> times the fold load, so its fold load is at most <<bb:.2f>> times the measured load at 1025 Pa/m.",
    bf=BX[4], bp=BX[5], br=B["bx_033_ratio"], bb=np.ceil(100 * B["bx_033_bound"]) / 100,
    f=G4A[4], p=G4A[5], g=B["g4a_021_ratio"], ff=G4A[6], u=B["series_used"], a=B["_series_all"], w=B["c13_within"], n=len(B["_flood"]),
    m=B["g4a_021_load_max"], e=np.floor(100 * (B["g4a_021_bound"] - 1)), e2=np.floor(100 * (G4A[6] / (1.42 * (1025 / 820) ** 0.5) - 1)))
say("Although the fold lies below the printed range of flooding pressure drops, its gas load is close to the measured one at 1025 Pa/m in most of the series that pass the rule. Outside the count, at least two series miss the 10 %: Gempak 4A at 0.021 m/s and Sulzer BX at 0.33 bar, as shown above. Gempak 2A at 0.33 bar is close to that limit: its highest marker, at <<gp:.0f>> Pa/m, lies at <<gr:.2f>> times the fold load, so its fold load is at most <<gb:.2f>> times the measured one. Whether it lies within 10 % cannot be decided without a marker above 1025 Pa/m. In <<w:d>> of <<n:d>> series the two agree "
    "within 10 % after interpolation between two markers. Without interpolation the statement is weaker: in <<b:d>> series the fold is within 10 % "
    "of both markers (with the fold loads 1 % higher it would be <<bu:d>>, the margin of the count being <<bm:.2f>> % of a ratio), in <<o:d>> it is within 10 % of neither. The ratio runs from <<lo:.3f>> to <<hi:.3f>>, mean <<m:.3f>>. At 15 and 25 °C the count is <<w15:d>> and "
    "<<w25:d>>. The constants of the model were fitted to the air/water data, so the four air/water series are no independent test; the "
    "seven distillation series were not used in the fit.",
    gp=G2A[5], gr=G2A[7], gb=np.ceil(100 / G2A[7]) / 100,
    w=B["c13_within"], n=len(B["_flood"]), b=B["c13_both"], bu=B["_c13_both_up"], bm=100 * B["_c13_both_margin"], o=B["c13_neither"], lo=B["c13_min"], hi=B["c13_max"], m=B["c13_mean"],
    w15=B["alt_15C_c13_within"], w25=B["alt_25C_c13_within"])
say("**Why the load is insensitive.** The curve is steep near the fold, and the fold load follows the flooding input with an elasticity of <<a:.3f>> to <<b:.3f>> "
    "at a fixed liquid load (24 air/water cases; closed form and numerical derivative agree to better than $10^{-6}$, here <<g:.0e>>); at total reflux, where the liquid load rises with the gas load, "
    "it is <<ra:.3f>> to <<rb:.3f>> over the 12 distillation cases. For the 24 air/water cases an input of 900 Pa/m lowers the fold load by <<c:.1f>> to <<d:.1f>> %, "
    "1200 Pa/m raises it by <<e:.1f>> to <<f:.1f>> %.",
    a=B["c12_min"], b=B["c12_max"], ra=B["c12_reflux_min"], rb=B["c12_reflux_max"], g=B["c12_gap"], c=-100 * B["c12_900_max"], d=-100 * B["c12_900_min"], e=100 * B["c12_1200_min"], f=100 * B["c12_1200_max"])
say("**No verdict on the measured distillation pressure drops.** The <<n:d>> fully visible measured points of Figs. 10 to 13 below 0.8 of the fold load have a ratio of eq. 30 to "
    "measurement from <<lo:.2f>> to <<hi:.2f>>. These are the points that a calculated marker does not cover, so they over-represent disagreement, and "
    "no average is given.", n=B["_vis_n"], lo=B["vis_min"], hi=B["vis_max"])

# %%
fig, ax = plt.subplots(figsize=(7.2, 4))
for j, (k, u, p, a, b, Fm, F) in enumerate(B["_flood"]):
    col = BLUE if p == "atmospheric" else ORANGE
    ax.plot([F / b, F / a], [j, j], color=col, lw=4, alpha=0.35, solid_capstyle="butt")
    ax.plot(F / Fm, j, "o", color=col, ms=5)
ax.axvspan(0.9, 1.1, color=GREY, alpha=0.15, lw=0)
ax.axvline(1, color=GREY, lw=1)
ax.set_yticks(range(len(B["_flood"])), [f"{k}, " + (f"{u} m/s" if p == "atmospheric" else f"{p} bar") for k, u, p, *_ in B["_flood"]], fontsize=8)
ax.set(xlabel="fold load / measured gas load", title="Bar: at the two markers; dot: interpolated to 1025 Pa/m\nblue air/water, orange distillation")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### R6. Two statements about the holdup equations

# %%
say("**Static holdup.** The paper drops the static term of eq. 16 because it \"is usually very small and its calculation adds a certain complexity\" (p. 644). At zero gas load, where the share is largest, and with the paper's "
    "$F_s'$ = 0.014 taken as 0.014 for all packings of Table II (CHOSEN; p. 643 calls it independent of packing size but dependent on the surface, and Table I lists other values for other surfaces), the static part of eq. 16 is <<a:.0f>> to <<b:.0f>> % of the total at 0.007 m/s, the lowest load of Figs. 7 to 9, "
    "<<a2:.0f>> to <<b2:.0f>> % at 0.021 m/s and <<a3:.0f>> to <<b3:.0f>> % at 0.035 m/s. "
    "Eq. 24, which replaces it with refitted constants, gives <<c:.0f>> to <<d:.0f>> % less holdup than eq. 16 at 0.007 m/s, and <<c2:.0f>> to <<d2:.0f>> % less at the two higher loads.",
    a=100 * B["c14_min"], b=100 * B["c14_max"], a2=100 * B["c14_021_min"], b2=100 * B["c14_021_max"], a3=100 * B["c14_035_min"], b3=100 * B["c14_035_max"], c=100 * (1 - B["c14_ratio_max"]), d=100 * (1 - B["c14_ratio_min"]),
    c2=100 * (1 - B["c14_ratio_hi_max"]), d2=100 * (1 - B["c14_ratio_hi_min"]))
say("**Contact angle.** The two branches of eqs. 27 and 28 meet at $\\sigma$ = <<m:.4f>> N/m, not at the printed 0.055 N/m. At 0.055 $\\cos\\gamma$ drops from 0.9 to "
    "<<c:.3f>> and the holdup of eq. 24 jumps by a factor <<j:.3f>>. With a switch at 0.045 N/m the factor would be <<j45:.3f>>; whether 0.055 is meant or a misprint the page cannot tell. No "
    "fluid of the paper lies between the two values, so no result here depends on it.", m=B["c15_meet"], c=B["c15_cos"], j=B["c15_jump"], j45=B["c15_jump_045"])

# %% [markdown]
# ## Validation
#
# The checks that do not use the figures:
#
# | check | second route | independent of |
# |---|---|---|
# | fold pressure drop and load (C3) | zero of the derivative of the dimensional eq. 30 | the reduced variable and the closed form |
# | roots and folds of the check table | 30-digit bisection on the dimensional equations | the page's code |
# | newton on the pair (C8) | `find_roots` on eq. 30 | the elimination of the holdup; the coefficients are shared |
# | contraction ratio (C10), slope (C11), elasticity (C12) | iterates, finite differences | the page's derivations |
# | end of the continuation (C9) | closed-form fold | the closed form |
#
# There is no grid, so there is no order of convergence to report.

# %%
print(f"{'fold case':<20} {'closed form (Pa/m)':>20} {'derivative (Pa/m)':>20}")
for k in D["distinct"]:
    b = M.Bed(D["packings"][k], M.WATER[20], 0.021)
    print(f"{k + ', 0.021':<20} {b.fold()[1]:20.9f} {b.fold_numerical()[1]:20.9f}")
f_ = [len(bed.roots(x * Ff)) for x in (0.98, 1.02)]
print(f"roots of eq. 30 at 0.98 and 1.02 of the fold load: {f_[0]} and {f_[1]}")
print(f"exact Jacobian of the pair against central differences: ok = {JAC['ok']}")

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. The break table injects one defect or one competing reading at a time and shows
# which claims fail. Each row reruns only the studies named in the code, so the number of failed claims is a lower limit.

# %%
V = lambda r=1e-6: dict(rtol=r)   # noqa: E731
CH = "chosen"
E_ = lambda m, note, least=1e-4: dict(margin=float(m), min_margin=least, note=note)   # noqa: E731
B["id_largest_X"] = max(XC, max(v[1] for v in {**B["_aw"], **B["_di"]}.values()) / 1025)
SPEC = [  # (name, kind, options)
    ("test_lower", "value", V()), ("test_upper", "value", V()), ("test_lower_holdup", "value", V()), ("test_upper_holdup", "value", V()),
    ("c1_rms", "bound", dict(max=0.05, basis=CH, note="rms ln(read/eq. 30), 161 DIGITISED points of Figs. 7 and 8")),
    ("c1_mean", "value", V(1e-4)),
    ("c1_no_root", "exact", dict(note="regular points of Figs. 7 and 8 beyond the fold")),
    ("c2_min", "bound", dict(min=43.0, max=47.0, basis=CH, note="smallest of five fitted angles, DIGITISED")),
    ("c2_max", "bound", dict(min=43.0, max=47.0, basis=CH, note="largest of five fitted angles, DIGITISED")),
    ("c2_figs78", "value", V(1e-4)), ("c2_bx", "value", V(1e-4)),
    ("c3_gap_dP", "bound", dict(max=1e-8, basis="tolerance", note="closed form against the derivative route, 15 cases")),
    ("c3_gap_Fs", "bound", dict(max=1e-8, basis="tolerance", note="the same for the gas load")),
    ("c4_worst", "bound", dict(max=900.0, basis=CH, note="largest fold pressure drop, Pa/m, 36 cases and the bound; 900 is printed (p. 643)")),
    ("c4_aw_min", "value", V()), ("c4_aw_max", "value", V()), ("c4_di_min", "value", V()), ("c4_di_max", "value", V()),
    ("c4_bound", "value", V()), ("c4_flip_input", "value", V()), ("c4_flip_load", "value", V()),
    ("id_largest_X", "bound", dict(max=1.0, basis="identity", structural=True, note="X_f < 1 for every c > 0: no defect of a constant can move it")),
    ("c5_hits", "exact", E_(B["_c5_margin"], "of 16 series, water at 20 C; DIGITISED on the F_s grid")),
    ("c5_scale_lo", "value", V()), ("c5_scale_hi", "value", V()),
    ("flag_excess_min", "bound", dict(min=1.0, basis="theory", note="1 would be a solution of eq. 30 at 1000 Pa/m")),
    ("flag_excess_lowest_read", "bound", dict(min=1.0, basis="theory", note="the same at the lowest DIGITISED read")),
    ("flag_excess_least", "value", V()), ("flag_excess_value", "value", V()), ("flag_excess_lowest_read_value", "value", V()),
    ("c6_spread", "bound", dict(max=0.03, basis=CH, note="spread of six flagged holdups over h0, DIGITISED Fig. 9")),
    ("c6_min", "value", V()), ("c6_max", "value", V()), ("c6_implied_dP", "value", V()),
    ("c6_fold_multiple_min", "value", V()), ("c6_fold_multiple_max", "value", V()),
    ("c7_rms", "bound", dict(max=0.05, basis=CH, note="rms ln(read/eq. 24), DIGITISED Fig. 9")),
    ("c8_gap_aw", "bound", dict(max=1e-9, basis="tolerance", note="newton on the pair against the scan")),
    ("c8_gap_distillation", "bound", dict(max=1e-9, basis="tolerance", note="the same, Gempak 2A, 1.63 bar, F_s = 2")),
    ("c9_short_f2", "bound", dict(min=0.0, max=1e-3, basis="tolerance", note="continuation stop below the fold, Flexipac 2, 0.007 m/s")),
    ("c9_short_f4", "bound", dict(min=0.0, max=1e-3, basis="tolerance", note="the same, Flexipac 4, 0.021 m/s")),
    ("c10_gap", "bound", dict(max=0.01, basis=CH, note="contraction ratio, closed form against iterates")),
    ("c10_ratio", "value", V(1e-4)), ("c10_gprime", "value", V()),
    *[(f"c10_count_{t}", "exact", E_(B[f"_c10_margin_{t}"], "iterations to a relative step of 1e-6")) for t in ("050", "090", "099", "0999")],
    ("c10_leaves", "exact", dict(note="of 36 runs beyond the fold")),
    ("c11_min_step", "bound", dict(min=0.0, basis="theory", note="smallest increase of the log-log slope, 24 curves")),
    ("c11_min_step_value", "value", V(1e-3)),
    ("c11_semilog_min", "value", V(1e-4)), ("c11_semilog_max", "value", V(1e-4)),
    ("c11_slope_gap", "bound", dict(max=1e-5, basis="tolerance", note="finite differences against the closed form")),
    ("c12_min", "bound", dict(min=0.5, max=0.6, basis=CH, note="0.5 is the inertial limit, an identity")),
    ("c12_max", "bound", dict(min=0.5, max=0.6, basis=CH, note="largest of 24 cases")),
    ("c12_reflux_min", "value", V()), ("c12_reflux_max", "value", V()), ("c4_di_max_90", "value", V()),
    ("c12_min_value", "value", V()), ("c12_max_value", "value", V()),
    ("c12_gap", "bound", dict(max=1e-6, basis="tolerance", note="closed form against a central difference")),
    ("c12_900_min", "value", V()), ("c12_900_max", "value", V()), ("c12_1200_min", "value", V()), ("c12_1200_max", "value", V()),
    ("c13_within", "exact", E_(B["_c13_margin"], "of 11 DIGITISED measured series, 20 C")),
    ("c13_within_dist", "exact", E_(B["_c13_margin"], "of 7 DIGITISED distillation series")),
    ("c13_within_air", "exact", E_(B["_c13_margin"], "of 4 DIGITISED air/water series, 20 C")),
    ("series_used", "exact", dict(note="of 26 measured series, DIGITISED: a digitised marker below and one above 1025 Pa/m")),
    ("g4a_021_ratio", "value", V(1e-3)), ("g4a_021_bound", "value", V(1e-3)), ("g4a_021_load_max", "value", V(1e-3)),
    ("bx_033_ratio", "value", V(1e-3)), ("bx_033_bound", "value", V(1e-3)),
    ("c13_both", "exact", E_(B["_c13_both_margin"], "of 11, within 10 % of both markers")), ("c13_neither", "exact", dict(note="of 11, within 10 % of neither marker")),
    ("c13_min", "value", V()), ("c13_max", "value", V()), ("c13_mean", "value", V()),
    ("c14_min", "bound", dict(min=0.10, basis=CH, note="smallest static share of eq. 16, eight packings, 0.007 m/s")),
    ("c14_min_value", "value", V()), ("c14_max", "value", V()),
    ("c14_021_min", "value", V()), ("c14_021_max", "value", V()), ("c14_035_min", "value", V()), ("c14_035_max", "value", V()), ("c14_ratio_min", "value", V()), ("c14_ratio_max", "value", V()), ("c14_ratio_hi_min", "value", V()), ("c14_ratio_hi_max", "value", V()),
    ("c15_meet", "value", V()), ("c15_cos", "value", V()), ("c15_jump", "value", V()), ("c15_jump_045", "value", V()),
    ("dist_rms", "value", V(1e-4)), ("dist_worst", "value", V()),
    ("dist_near_below", "exact", E_(B["_dist_near_margin"], "regular points between 0.8 of the fold load and the fold below eq. 30, DIGITISED")),
    ("dist_near_mean", "value", V(1e-4)), ("dist_rms_all", "value", V(1e-4)),
    ("dist_cells", "exact", E_(B["_dist_margin"], "of 12, DIGITISED")), ("dist_beyond", "exact", E_(B["_dist_margin"], "DIGITISED regular points beyond the fold")),
    ("dist_beyond_1pct", "exact", E_(B["_dist_margin_1pct"], "the same by more than 1 % in F_s")),
    ("vis_min", "value", V()), ("vis_max", "value", V()),
    *[(f"alt_{t}_c5_hits", "exact", E_(B[f"_alt_{t}_margins"][0], "of 16")) for t in ("15C", "25C", "60deg", "table2_loads", 900, 1100, 1200)],
    *[(f"alt_{t}_c13_within", "exact", E_(B[f"_alt_{t}_margins"][1], "of 11")) for t in ("15C", "25C")],
    *[(f"alt_{t}_{q}", "exact", E_(B[f"_alt_{t}_margins"][1], "DIGITISED")) for t in (900, 1100, 1200) for q in ("dist_cells", "dist_beyond")],
    *[(f"alt_{t}_flag_excess_min", "value", V()) for t in ("15C", "25C")],
    *[(f"alt_{t}_c5_worst_miss", "value", V()) for t in ("15C", "25C")],
    *[(f"alt_{t}_c4_aw_max", "value", V()) for t in ("15C", "25C", "60deg", 1200)], ("alt_1200_c4_aw_min", "value", V()),
    *[(f"alt_{t}_c1_rms", "value", V(1e-4)) for t in ("15C", "25C", "60deg", "table2_loads")], ("alt_15C_c1_no_root", "exact", dict(note="of 161")),
    ("alt_15C_angle", "value", V(1e-4)), ("alt_25C_angle", "value", V(1e-4)),
]
COPIES = {"flag_excess_value": "flag_excess_min", "flag_excess_lowest_read_value": "flag_excess_lowest_read", "c11_min_step_value": "c11_min_step",
          "c12_min_value": "c12_min", "c12_max_value": "c12_max", "c14_min_value": "c14_min"}


def derive(R):
    """Claim values from a result dictionary (a verdict and its printed value share a source)."""
    return {**R, **{a: R[b] for a, b in COPIES.items() if b in R}}


D0 = derive(B)
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, int(D0[name]) if kind == "exact" else float(D0[name]), **opt)
for lit_, name_ in (("542", "c4_aw_min"), ("822", "c4_aw_max"), ("627", "c4_di_min"), ("745", "c4_di_max"), ("9", "c13_within"), ("7", "c13_within_dist"), ("2", "c13_within_air"),
                    ("11", "series_used"), ("1.24", "c13_max")):
    assert claims.says(lit_, name_), name_            # the numbers of the opening

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("exponent 4 for 5 in eq. 20", replace(C0, m=4.0), ("test", "level", "folds", "flip_load", "cells", "fig9", "floods", "distillation", "sensitivity",
                                                      "alternatives", "alt_angle", "visible")),
    ("K2 without its size term", replace(C0, k1=0.0), ("level", "cells", "floods", "fig9")),
    ("water at 15 C", replace(C0, water=15), ("level", "cells", "floods", "flagged", "fig9")),
    ("60 deg for every packing", replace(C0, theta=60.0), ("level", "cells", "floods", "flagged", "distillation", "visible", "substitution")),
    ("friction constant 0.177 x 1.5", replace(C0, fric=0.177 * 1.5), ("level", "angle", "flagged")),
    ("alternative angle 45 deg instead of 60 deg", replace(C0, other_theta=45.0), ("alternatives",)),
    ("exponent 4 in the derivative route only", replace(C0, m_numeric=4.0), ("two_routes",)),
    ("liquid loads divided by 10", replace(C0, load_scale=0.1), ("folds", "slope", "substitution")),
    ("flooding input 1200 Pa/m", replace(C0, PF=1200.0), ("test", "folds", "flagged", "distillation", "floods")),
    ("Fig. 9 series at its legend load 0.035 m/s", replace(C0, fig9_load=0.035), ("cells", "fig9")),
    ("density factor dropped in the newton pair only", replace(C0, pair_buoyancy=False), ("test",)),
    ("reference fold with exponent 4 in the continuation check only", replace(C0, fold_m=4.0), ("march",)),
    ("contraction ratio without its factor 1/(1 - cy)", replace(C0, ratio_factor=False), ("substitution",)),
    ("root counts and starts at 0.95 of the stated loads", replace(C0, root_scale=0.95), ("cells", "substitution")),
    ("effective gravity floored at half its value", replace(C0, geff_floor=0.5), ("slope",)),
    ("exponent 4 in the closed-form slope only", replace(C0, m_closed_slope=4.0), ("slope",)),
    ("gas viscosity x 100", replace(C0, mu_gas_scale=100.0), ("sensitivity",)),
    ("viscous term dropped in the closed-form elasticity only", replace(C0, elasticity_viscous=False), ("sensitivity",)),
    ("band of 5 % instead of 10 % for flood loads", replace(C0, within=0.05), ("floods",)),
    ("F_s' divided by 10", replace(C0, fs_static=0.0014), ("static",)),
    ("prefactor 7.589 in eq. 28 (branches meet at 0.055)", replace(C0, cos_pref=7.589), ("contact",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = derive(M.run(cfg, only, D))
    for name, kind, opt in SPEC:
        if name in Db:
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect or competing reading':<62} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<62} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items() if v > 0.2) + ")")

# %% [markdown]
# The one open claim is the identity $X_f < 1$: it holds for every value of every constant, so no defect can move it.
#
# **What the page does not claim.** That the paper is wrong about flooding, or that 1025 Pa/m is a wrong input: the authors call it
# a simplification. What their program did beyond the fold: only that no root exists there and that six holdups share one
# multiple. That the model is accurate or inaccurate in pressure drop. That 45° is a printed or a
# manufacturer's angle. That the fold is the physical mechanism of flooding.

# %% [markdown]
# ## What pymrm adds
#
# Little. The model is a pair of algebraic equations, and SciPy would do. pymrm supplies `checks.find_roots`, which returns both roots or
# reports that there is none, `newton` for the pair with an exact Jacobian and bounds, `continuation`, which stops at the
# fold and names a turning point as one possible cause, and `checks.check_jacobian`. No operator, grid or order of convergence is involved. The fold condition, the
# contraction ratio, the slope and the elasticity are the page's own derivations; the comparison with the figures is NumPy.

# %% [markdown]
# ## Reuse
#
# - **Compute the flooding load as the fold.** `Bed(geom, fluid, UL).fold()` returns the gas load and the pressure drop; at total reflux
#   use `reflux_fold`. Do not look for an inflection, at a fixed liquid load, on logarithmic or linear axes and do not wait for the pressure drop to reach the flooding input.
# - **Treat a failed substitution as information.** Close to the fold it converges slowly; beyond the fold there is no root.
#   Compare the gas load with the fold load before iterating.
# - **Take the lower root.** The upper one also solves the equations, at a higher holdup, and direct substitution does not converge to it.
# - **Keep $S$ in metres.** The constants 29.12 and 71.35 are dimensional.
# - **In a column model** solve `Bed.pair` per cell and check each cell against its own fold load.
# %%
_aw_rows = [(F / Fm) for k, u, p, a, b, Fm, F in B["_flood"] if p == "atmospheric"]
_gw = M.WATER[20]
_k2 = [M.Bed(D["packings"]["Gempak 2A"], M.Fluid(_gw.rg, 1010.0, _gw.mg, 1.5e-3, sg), 0.014).fold()[0] for sg in (0.0549, 0.0551)]
_th = [M.reflux_fold(D["packings"]["Gempak 2A"], D["distillation"][1.63], replace(M.C0, theta=t))[0] for t in (60.0, 30.0)]
_f60 = M.study_floods(D, replace(M.C0, theta=60.0))
_bx45, _bx60 = ([F / Fm for k, u, p, a, b, Fm, F in t["_flood"] if k == "Sulzer BX"] for t in (B, _f60))   # 1.63 and 4.14 bar
_pf = {p: M.study_folds(D, replace(M.C0, PF=p)) for p in (900.0, 1025.0, 1200.0)}
_dF = {p: [100 * abs(_pf[p][q][k][0] / _pf[1025.0][q][k][0] - 1) for q in ("_aw", "_di") for k in _pf[p][q]] for p in (900.0, 1200.0)}
say("- **State the corrugation angle and the flooding input.** They go in as the last argument of `Bed` and `reflux_fold`, for example "
    "`replace(M.C0, theta=45.0, PF=1025.0)`; without it they are 45° and 1025 Pa/m. Keep 45° for the packings of the paper: its calculated points fit "
    "<<l0:.1f>>° to <<l1:.1f>>°, Sulzer BX included (R3). For a packing with another angle the model is uncertain, as Sulzer BX shows. "
    "Taylor and Krishna (1993, p. 362, citing Bravo et al., 1985) give 60° for it, but the calculated points of this paper fit <<lb:.1f>>°. With 60° its fold load is "
    "<<b60a:.2f>> and <<b60b:.2f>> times the measured load at 1.63 and 4.14 bar, with 45° <<b45a:.2f>> and <<b45b:.2f>> times. So compute the fold load with 45° and with the packing's own angle, "
    "and take the lower one as the cautious value; this is tested for Sulzer BX only. The angle is counted from the horizontal as in the paper (p. 651): 30° to the vertical is `theta=60.0`. With 60° for the packings of R5 the fold load is <<s0:.2f>> to <<s1:.2f>> times the measured load, and within 10 % in "
    "<<s2:d>> of the <<n:d>> series. The angle moves the fold load strongly (Gempak 2A at 1.63 bar and total reflux: $F_s$ = <<t30:.2f>> at 30°, <<t60:.2f>> at 60°) and the fold "
    "pressure drop weakly. For other systems and packings the paper asks for an input between 900 and 1200 Pa/m (p. 643); in the <<nc:d>> air/water and distillation "
    "cases of this page 900 Pa/m lowers the fold load by <<d0:.1f>> to <<d1:.1f>> % and 1200 Pa/m raises it by <<d2:.1f>> to <<d3:.1f>> %.\n"
    "- **The fold is an estimate and no safe limit.** In the <<n:d>> measured series of R5 the fold load is <<lo:.2f>> to <<hi:.2f>> times the measured gas load at 1025 Pa/m, "
    "and it is above the measured load in <<k:d>> of the <<m:d>> air/water series used.\n"
    "- **Check the surface tension.** Between 0.045 and 0.055 N/m the two branches of the contact angle (R6) give different answers: for Gempak 2A with a liquid of 1010 kg/m³ "
    "and 1.5 mPa s at 0.014 m/s the fold load is <<a:.2f>> at 0.0549 N/m and <<b:.2f>> at 0.0551 N/m. No fluid of the paper lies in this range, so the paper cannot decide. "
    "Eq. 27 gives the lower fold load; take it as the cautious value, also just above 0.055 N/m (`replace(M.C0, sigma_switch=1.0)`).\n"
    "- **Other methods.** The paper cites Stichlmair et al. (1989) for another calculation of pressure drop and flooding point (p. 646); it was not consulted.",
    n=len(B["_flood"]), lo=B["c13_min"], hi=B["c13_max"], k=sum(r_ > 1 for r_ in _aw_rows), m=len(_aw_rows), a=_k2[0], b=_k2[1],
    t60=_th[0], t30=_th[1], nc=len(_dF[900.0]), d0=min(_dF[900.0]), d1=max(_dF[900.0]), d2=min(_dF[1200.0]), d3=max(_dF[1200.0]),
    lb=B["c2_bx"], b45a=_bx45[0], b45b=_bx45[1], b60a=_bx60[0], b60b=_bx60[1],
    l0=B["c2_min"], l1=B["c2_max"], s0=_f60["c13_min"], s1=_f60["c13_max"], s2=_f60["c13_within"])

# %% [markdown]
# - **Related pages:** `A3.8` (random packings: wetted area and mass-transfer coefficients), `A1.1` (pressure drop of a
#   single-phase packed bed), `G1.3` (holdup and pressure drop in trickle flow), `D2.4` (folds in a stirred reactor).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

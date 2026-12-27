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
# title: "Kumar et al. (2012): a three-way converter with an oxygen store, and the time until the first reductant passes"
# description: "A three-way catalytic converter holds unburned fuel back for some seconds with oxygen stored in ceria. The page rebuilds the one-cell model of Kumar et al. and compares the time until 2 % of the fuel passes: seconds in the gas measured behind a car, less than one second in the calculated curves, whose main rise comes within a few seconds of the measured one."
# categories: [sec:I, struct:S4, struct:S5, struct:S7, tier:T2, data:tier4]
# date: 2026-12-26
# ---
#
# # Kumar et al. (2012): a three-way converter with an oxygen store, and the time until the first reductant passes
#
# **Catalog ID:** `I1.24` · **Structures:** `S4`, `S5`, `S7` · **Tier:** T2
#
# A three-way catalytic converter burns the unburned fuel and carbon monoxide of a petrol engine (together: the reductant) partly with
# oxygen that it stores in ceria, so it can hold the reductant back for some seconds when the mixture turns rich, that is, short of
# air. **Kumar et al. (2012) measured the gas behind such a converter in three warm runs of one car and calculated it with a model of
# one mixed cell, in which the main rise of the reductant comes within a few seconds of the measured one. The first 2 % of the
# reductant (a limit chosen here) passes 21, 6 and 5 s after the step to rich gas in the measurements (fresh catalyst and aged
# catalyst at 30 mph, aged catalyst at idle) and within the first second in the calculated curves. Ten such cells in series, a
# refinement that the paper proposes (its own rule gives many more cells), give 14, 3 and 5 s with the same constants and at nearly
# the same fitness, the paper's measure of overall agreement (one minus the root-mean-square deviation of the conversion). So, for the
# rich side, a model that has to tell when the first reductant passes should be compared with the measured time to the slip limit in
# more than one run, as well as by its fitness.**
#
# The calculated times of the cells use a gas velocity that the page reads from the paper's calculated curves, because it was not found
# in print; with 10 % less or more of it ten cells pass 2 % after 16 and 13 s in the fresh-catalyst run (Results, 1). "Passes 2 %" means that
# the gas behind the converter carries 2 % of the reductant in the feed. After the step to lean gas, 5 % of the oxidant passes later in all
# variants with the printed oxygen store than in the measurements.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.27.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "I1.24-kumar-three-way-converter-oxygen-store"  # equals the page directory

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
# Imports. pymrm (in model.py): ConvFluxTVD, construct_div, NumJac, newton, clip_approach.
# scipy (in model.py): Radau for the second route, bounded searches, the fit of the analyser lag.
import functools
import re
import time
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
from pymrm import minmod, upwind
from pymrm.checks import check_jacobian, observed_orders
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def lap(name):
    """Note the time since the last call."""
    TIMES[name] = time.time() - T_START - sum(TIMES.values())


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


def table(head, rows):
    """A Markdown table from a header and rows of strings."""
    display(Markdown("\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head)] + rows)))


# %% [markdown]
# **Where the opening comes from.** The three records stand in the first table of the Results, with every variant and with limits of 1, 2,
# 3 and 5 %. The fitness of the variants there is lower than that of the printed cell by at most 0.02. The limit matters: at 5 % the
# paper's curve for the fresh catalyst also needs 13 to 15 s, against 21 to 22 s in the measurements; for the aged catalyst it
# passes 5 % within the first second too. The cell with "faster ceria" (a ten times faster reduction of the ceria and no diffusion
# resistance in the washcoat, defined with the variants below) loses its advantage at 1 % for the aged catalyst. Short spikes in the
# signal of the aged catalyst at 30 mph are not counted; the first of them would give 4 s instead of 6 (Results, 1). The measured times
# need no gas velocity. The calculated ones do; the paper does not print it, and the page reads it from the paper's own calculated curves.
#
# **What is the paper's.** One cell with one averaged oxidation state is a choice that Kumar et al. make and discuss: the state "will
# be a function of axial coordinates" in an actual system, and one averaged value is "more meaningful for decision making" (pp.
# 380-381). They write that the main error of the model "is due to axial averaging or neglecting of temperature gradient in the solid
# along the channel length", show it for the cold start, and propose "a series of short
# monoliths" with a rule for their number (p. 385). This page adds the time to a slip limit, read from their curves, and runs their
# series of cells on their three warm records.

# %% [markdown]
# ## Background
#
# **Rich and lean.** An engine controller keeps the ratio of air to fuel close to the exact need. When there is too little air (rich
# gas), fuel, CO and hydrogen are left over; when there is too much (lean gas), oxygen and nitrogen oxides are. The converter bridges short
# deviations with ceria in its washcoat: Ce$_2$O$_4$ (as the paper writes it) gives off oxygen in rich gas and takes it up again in lean gas. How
# much oxygen is left cannot be read directly from a sensor behind the converter until gas breaks through.
#
# **What the paper wants.** Kumar et al. look for a model small enough for "real-time on-board fueling control" (p. 374). It has to
# estimate the share of the ceria that is oxidised, which they call the fractional oxidation state (FOS), so that a controller can
# keep it between two bounds and avoid that pollutants pass (p. 383). Their model has seven ordinary differential equations.
#
# **How the paper judges the model.** By its fitness (Eqs. 24 to 28, p. 378): one minus the root-mean-square deviation of the
# conversion, averaged over reductant and oxidant. They print 0.88 for the fresh ("green") catalyst at 30 mph, 0.89 for the aged one at the same
# speed and 0.92 for the aged one at idle. The delay in the breakthrough is for them the "difference in transition" between the
# feed and the measured outlet curve (p. 379); the page reads it at the main rise. Of the breakthrough they write that the model "predicts breakthrough accurately" (p. 379) and "correctly predicts the breakthrough delays as well as
# emissions" (p. 382); the delay "increases as the gas flow rate decreases and the model predicts it accurately", and at idle the model "even captures the small
# breakthrough" of the short pulses (p. 382; the pulse table of the page shows the slip of those pulses for both curves). At the main rise, the outlet reaches 35 % of the feed after 21.5, 7.5 and 13.1 s in the calculated curves of Figs. 6, 8 and 9 and
# after 25.0, 8.7 and 11.3 s in the measurements. For a driving cycle they add that after the cold start the model "is conservative and
# predicts slightly higher emissions as compared to actual" (p. 383). They also say what the measure weighs: "we define the error based on instantaneous emissions, which is more stringent compared to error computed based
# on the cumulative emissions since most of the error occurs during the transient delay" (p. 379). The paper minimises the total error
# of Eq. 24, the mean of the deviations of reductant and oxidant, to find its rate constants (p. 378).
#
# **What this page asks.** A controller that has to keep the reductant in needs to know when the first part of it passes. That is an
# early event with a small deviation of the conversion, so the page reads it separately: the *time to the slip limit*. *Slip* is the
# reductant that leaves as a share of the reductant fed.
#
# **Among its neighbours.** `I1.21` asks which part of an ammonia store a catalyst uses when it is heated, `I1.2` and `I1.3` treat
# light-off and a resolved monolith wall, `A2.4` treats tanks in series for linear kinetics, and `C2.13` the CO oxidation rate that the first
# reaction here resembles. This page judges converter models on the time to a slip limit against measured gas.

# %% [markdown]
# ## The published model
#
# One channel stands for the brick. Gas flows through it, and reductant and oxidant pass a film and the pores of the washcoat, where
# three reactions run (Table 3, p. 375), with A the reductant:
#
# | reaction | rate, mol per m³ of washcoat per s | heat, kJ/mol |
# |---|---|---|
# | 1: A + ½ O$_2$ → AO | $r_1 = a_c A_1 e^{-E_1/RT_s} w_O w_A / [T_s (1 + K_{a1} w_A)^2]$ | 283 |
# | 2: Ce$_2$O$_3$ + ½ O$_2$ → Ce$_2$O$_4$ | $r_2 = a_c A_2 e^{-E_2/RT_s} w_O (1-\theta)\,\mathrm{TOSC_{green}}$ | 100 |
# | 3: A + Ce$_2$O$_4$ → Ce$_2$O$_3$ + AO | $r_3 = a_c A_3 e^{-E_3/RT_s} w_A \theta\,\mathrm{TOSC_{green}}$ | 183 |
#
# For one mixed cell of length $L$ (Eqs. 1, 2, 4, 5 and 8, pp. 375-377), with $i$ = A, O:
#
# $$\frac{dX_i}{dt} = -\frac{u}{L}(X_i - X_i^{in}) - \frac{k_{mo,i}}{R_\Omega}(X_i - w_i), \qquad
#   \epsilon_w\frac{dw_i}{dt} = \frac{R_i}{C} + \frac{k_{mo,i}}{\delta_c}(X_i - w_i)$$
#
# $$\frac{d\theta}{dt} = \frac{r_2 - r_3}{2\,\mathrm{TOSC}}, \qquad \mathrm{TOSC} = a_c\,\mathrm{TOSC_{green}}, \qquad
#   R_A = -(r_1 + r_3), \quad R_O = -\tfrac12 (r_1 + r_2)$$
#
# $$\rho_f c_{p,f}\frac{dT_f}{dt} = -\frac{u \rho_f c_{p,f}}{L}(T_f - T^{in}) - \frac{h}{R_\Omega}(T_f - T_s), \qquad
#   \delta_w\rho_w c_{p,w}\frac{dT_s}{dt} = h(T_f - T_s) + \delta_c\sum_j r_j(-\Delta H_j)$$
#
# The outlet of a mixed cell is the cell itself. The transfer coefficients are $1/k_{mo} = 1/k_{me} + 1/k_{mi}$ with
# $k_{me} = D_f\,Sh/(4R_\Omega)$, $D_f = 1.4813\times10^{-9}\,T_f^{1.68}$ m²/s, $k_{mi} = D_s Sh_i/\delta_c$,
# $D_{s,i} = (\epsilon_w/\tau)\,97a\sqrt{T_s/M_i}$, and (Eqs. 13 and 17)
#
# $$Sh_i = Sh_{i,\infty} + \frac{\Lambda\Phi_i^2}{1+\Lambda\Phi_i}, \qquad
#   \Phi_i^2 = \frac{\delta_c^2}{D_{s,i}}\left(-\frac{R_i(\mathbf X)}{C\,X_i}\right)_{\text{at the gas composition}}$$
#
# $C = P/(RT^{in})$ is the total concentration at the inlet (Eq. 9), $h = Nu\,k_f/(4R_\Omega)$ (Eq. 18).
#
# **Cells in series and the channel.** The paper proposes to let "the effluent" of one short piece be "the input" of the next (p. 385).
# $M$ cells of length $L/M$ then have $7M$ equations. For many cells this becomes the channel: $-\frac{u}{L}(X_i - X_i^{in})$ turns into
# $-u\,\partial X_i/\partial z$, with the inlet values at $z = 0$ and no condition at the outlet.
#
# | in the paper | in the code | meaning |
# |---|---|---|
# | $X_A$, $X_{O_2}$ | `XA`, `XO` | mole fractions of reductant and oxidant in the gas |
# | $\langle X_{wc}\rangle$ | `WA`, `WO` | the same, averaged over the washcoat |
# | $\theta$, FOS | `TH`, `theta` | oxidation state: share of the ceria that is oxidised |
# | TOSC | `tosc * a_c * capacity` | oxygen store, mol O$_2$ per m³ of washcoat |
# | $a_c$ | `a_c` | activity: 1 for the fresh catalyst, 0.4 for the aged one |
# | $A_i$, $E_i$ | `A1 ... E3`, factors `f1`, `f2`, `f3` | rate constants |

# %% [markdown]
# ## Parameters and assumptions
#
# The constants of `model.Constants` are printed, except the molar mass of the gas (below): Table 2 (p. 374; its heat capacities are read in
# J/(kg K), as in the nomenclature), the molar masses of reductant and oxidant (p. 376), Table 3 (p. 375), Table 4 (p. 378), Table 5 (p. 379), and for the
# aged catalyst a store of 80 mol/m³ with $a_c = 0.4$ (p. 379). Tables 4 and 7 print the activation energies in kJ/mol K; the page uses kJ/mol,
# as the nomenclature does (J/mol, p. 386). The brick is 3.09 in long.
#
# **Not found in the paper (pp. 373 to 387, images and text layer), and what the page does.**
#
# - *Gas velocity of the three car runs.* The paper computed it from the measured air mass (p. 375) and prints no value. The page uses
#   one constant value per run, 1.2055, 1.2850 and 0.4240 m/s, fitted in the preparation of the page to the paper's own *calculated*
#   curves. An oxygen balance by hand on the curve of Fig. 6 checks the first (Results).
# - *Inlet temperature of Figs. 8 and 9.* 752.7 and 631.8 K, fitted in the same way. For Fig. 6 it is drawn in Fig. 5.
# - *Molar mass of the gas.* 28 g/mol, from the printed adiabatic temperature rise of 142 °C with Eq. 29 (p. 384).
# - *Start of the runs.* CHOSEN: 1500 s on the mean feed of the first 25 s.
#
# **CHOSEN for the channel and the cells in series:** plug flow, no dispersion along the axis and no heat conduction along the wall.
# None of the three is in the paper's equations either.
#
# **CHOSEN for the reading of times:**
#
# - the slip limit, 2 % of the reductant in the feed during the rich step, with 1, 3 and 5 % beside it;
# - "passes for good": the last crossing of the limit before the outlet first reaches 35 % of the feed;
# - the background, the mean signal of the analyser in lean gas when no reductant should pass, is subtracted from the measured curves.
#
# What the last two choices do is shown in the Results.

# %% [markdown]
# ## The data
#
# The curves of Figs. 3, 5 to 9 and 13 are vector graphics in the PDF, so the corner points of the drawn lines were read from the file and not
# from pixels. Within the drawn line this is exact to about 0.05 s and 8 ppm. The measured gas was taken behind the first of two bricks of a 2008 car with a 3.5 L engine (p. 379);
# CO, hydrocarbons, NOx and O$_2$ come from one set of analysers and hydrogen from separate mass spectrometers. *Reductant* is the paper's
# weighted sum of hydrocarbons, CO, hydrogen and ammonia (Eq. 20), *oxidant* is O$_2$ + ½ NO (Eq. 21).
#
# Not used: Figs. 10 and 11 (the first 300 s of a driving cycle and its oxidation state, with another catalyst; velocity and temperature
# vary and are not printed), Fig. 12 (light-off of the fresh and the aged catalyst at 1 m/s; Fig. 13a has the curve of the fresh one) and the
# air-to-fuel signal of Fig. 5, which is in `data/` but enters no number.

# %%
FIG = {k: load_data(f"kumar-2012-{k}.csv", page=PAGE) for k in
       ("fig3-carbon", "fig5-tin", "fig6a-oxidant", "fig6b-reductant", "fig7-fos", "fig8a-oxidant",
        "fig8b-reductant", "fig9a-oxidant", "fig9b-reductant", "fig13a-conversion", "fig13b-conversion")}
print(cite_data(load_meta("kumar-2012-fig6b-reductant.csv", page=PAGE)).replace("\u2014", "|"))


def build_record(name, oxidant, reductant, span, u, T_in, constants):
    """One run of the car on a step of 0.1 s; ppm become mole fractions."""
    t = np.arange(*span, 0.1)
    x = {(q, s): np.interp(t, *M.curve(FIG[f], s)) * 1e-6
         for q, f in (("O", oxidant), ("A", reductant)) for s in ("feed", "meas", "calc")}
    T = np.interp(t, *M.curve(FIG[T_in], "meas")) if isinstance(T_in, str) else T_in
    return M.Record(name, t, x["A", "feed"], x["O", "feed"], T, u, constants,
                    meas_A=x["A", "meas"], meas_O=x["O", "meas"], calc_A=x["A", "calc"], calc_O=x["O", "calc"])


REC = {
    "Fig. 6": build_record("Fig. 6", "fig6a-oxidant", "fig6b-reductant", (875.1, 1308.0), 1.2055, "fig5-tin", M.PRINTED),
    "Fig. 8": build_record("Fig. 8", "fig8a-oxidant", "fig8b-reductant", (1818.1, 2072.0), 1.2850, 752.7, M.AGED),
    "Fig. 9": build_record("Fig. 9", "fig9a-oxidant", "fig9b-reductant", (925.1, 1295.0), 0.4240, 631.8, M.AGED)}
WHAT = {"Fig. 6": "fresh, 30 mph", "Fig. 8": "aged, 30 mph", "Fig. 9": "aged, idle"}
RICH_STEP, LEAN_STEP = {}, {}
for key, r in REC.items():
    RICH_STEP[key], LEAN_STEP[key] = M.feed_steps(r.t, r.feed_A)
# stretches in which the converter should let nothing pass: lean gas for the reductant, rich gas for the oxidant
QUIET_A = {"Fig. 6": (1150, 1210), "Fig. 8": (1840, 1880), "Fig. 9": (1150, 1208)}
QUIET_O = {"Fig. 6": (950, 1050), "Fig. 8": (1910, 2000), "Fig. 9": (1000, 1085)}
BACK_A = {key: M.mean_in(r.t, r.meas_A, *QUIET_A[key]) for key, r in REC.items()}
BACK_O = {key: M.mean_in(r.t, r.meas_O, *QUIET_O[key]) for key, r in REC.items()}
table(["record", "run", "steps to rich gas at, s", "steps to lean gas at, s", "background of the reductant, ppm", "of the oxidant, ppm"],
      [[key, WHAT[key], ", ".join(f"{v:.0f}" for v in RICH_STEP[key]), ", ".join(f"{v:.0f}" for v in LEAN_STEP[key]),
        f"{BACK_A[key] * 1e6:.0f}", f"{BACK_O[key] * 1e6:.0f}"] for key in REC])

# %% [markdown]
# ## PyMRM implementation
#
# `model.Converter` holds many cases side by side: the state has the shape (cases, cells, 7). The flow terms are `ConvFluxTVD` with
# `construct_div`: the first-order `upwind` limiter makes $n$ grid cells into $n$ mixed cells in series, so one cell is the paper's model, and
# `minmod` makes them a second-order grid on the channel (40 cells). The outlet is `{"outflow": True}`. The seven local balances get
# their Jacobian from `NumJac`; mole fractions are scaled by 0.01 and temperatures by 1000 K. Time steps are implicit Euler with `newton`,
# 0.2 s for the cells and 0.4 s for the channel; `clip_approach` keeps the fractions positive and $\theta$ below 1. A step that does not
# converge is repeated as two half steps, and the page counts them.
#
# First, every function is compared with check values from a second program (NumPy, SciPy and Numba, no code in common), before any result:
# the groups and rates at a test point, the turning points of the light-off curves, one, two and five cells and the channel after a switch
# to rich gas, and the readings of the curves. The groups and rates in this list guard the transcription only. The rows for one, two and
# five cells share the integrator (SciPy's Radau) with the page but not the code. The channel rows have another scheme altogether: the second program
# follows the gas along its path instead of marching a fixed grid.

# %%
def light_off_rows(constants=M.PRINTED, names=("green_u1", "aged_u1", "nodiff_u1", "asym_u1", "green_u10", "nodiff_u10")):
    """Turning points and end conversion of the light-off curves, by the row names of the check table."""
    change = {"green": {}, "aged": {"a_c": 0.4}, "nodiff": {"resist": 0.0}, "asym": {"thiele": 0.0}}
    out = {}
    for name in names:
        kind, u = name.rsplit("_u", 1)
        light = M.LightOff(replace(constants, **change[kind]), float(u))
        T_end = 650 if u == "1" else 750
        out[f"Tin_ignition_{name}"], out[f"Tin_extinction_{name}"] = light.folds()
        out[f"oxidant_conversion_{name}_Tin{T_end}"] = light.conversion(T_end)
    return out


def closed_rows(k=M.PRINTED):
    """Groups, rates and transfer coefficients at the test points."""
    C = M.total_concentration(745.0)
    r = M.rates(0.01, 0.002, 0.5, 800.0, k)
    kmo = M.transfer_coefficients((0.01, 0.002, 750.0), 0.5, 800.0, C, k)
    ntu, film = M.transfer_units(800.0, 1.2, k), M.external_units(745.0, 1.2, k)
    out = {"RO_over_Df_700": k.R_om / M.gas_diffusivity(700.0), "dc_over_Ds_700_M28": k.d_c / M.washcoat_diffusivity(700.0, k.M_A, k),
           "M_gas_from_142K": k.H1 * 0.015 / (142.0 * k.cp_f), "dT_adiabatic_M28": k.H1 * 0.015 / (k.M_gas * k.cp_f),
           "PeT_700K_1mps": M.cells_by_paper_rule(700.0, 1.0, k)[1], "PeT_700K_10mps": M.cells_by_paper_rule(700.0, 10.0, k)[1],
           "store_green_mol_O2_per_m2_channel": k.store, "store_aged_mol_O2_per_m2_channel": replace(k, a_c=0.4).store,
           "full_delay_rich_745K_1p2": k.store / (1.2 * C * (0.0206 / 2 - 0.0034)),
           "NTU_external_745K_1p2": film, "one_cell_floor_745K_1p2": 1 / (1 + film),
           "kmo_A_point": kmo[0], "kmo_O_point": kmo[1], "NTU_linear_800K": ntu, "leak_linear_channel": np.exp(-ntu)}
    out |= {f"rate{i + 1}_800K_wA0.01_wO0.002_th0.5": r[i] for i in range(3)}
    return out | {f"leak_linear_{m}_cells": (1 + ntu / m) ** -m for m in (1, 2, 5)}


def radau_rows():
    """One, two and five cells at constant feeds by SciPy's Radau."""
    held, A_in, out = replace(M.PRINTED, thermal=0.0), M.RICH[0], {}
    for m in (1, 2, 5):
        s = M.cells_by_radau(held, 1.2, m, (*M.RICH, 800.0), [0, 0, 0, 0, 1.0, 800.0, 800.0], (0.0, 20.0))
        y = s.sol(5.0).reshape(m, 7)
        out[f"T_slip_5s_{m}_cells"], out[f"T_theta_5s_{m}_cells"] = y[-1, 0] / A_in, y[:, 4].mean()
        out[f"T_t10pct_{m}_cells"] = M.one_root(lambda t, s=s, m=m: s.sol(t)[7 * (m - 1)] / A_in - 0.1, 0.5, 20.0)
    lean = M.cells_by_radau(M.PRINTED, 1.2, 1, (*M.LEAN, 745.0), [0, 0, 0, 0, 1.0, 745.0, 745.0], (0.0, 1000.0))
    s = M.cells_by_radau(M.PRINTED, 1.2, 1, (*M.RICH, 745.0), lean.y[:, -1], (0.0, 26.0))
    out["S_one_cell_Ts_lean"], out["S_one_cell_slip_5s"] = lean.y[6, -1], s.sol(5.0)[0] / A_in
    for level in (0.9, 0.5):
        tq = M.one_root(lambda t, q=level: s.sol(t)[4] - q, 0.1, 25.0)
        out[f"S_one_cell_slip_at_theta_{level}"] = s.sol(tq)[0] / A_in
    out["S_one_cell_t10pct"] = M.one_root(lambda t: s.sol(t)[0] / A_in - 0.1, 0.5, 26.0)
    return out


held = replace(M.PRINTED, thermal=0.0)
STEP_CASES = [held, held, M.PRINTED, replace(held, M_A=32.0)]     # T from a full store, T from a half store, S, a break row
STEP = {(n, dt): M.step_response(STEP_CASES, n, dt, start=[1.0, 0.5, 1.0, 1.0])
        for n, dt in ((20, 0.1), (40, 0.1), (80, 0.1), (160, 0.1), (80, 0.2), (160, 0.2))}


def step_value(n, dt, case):
    """The check-table readings of one step response."""
    out = STEP[n, dt]
    return M.store_table(out.t, out.A[case] / M.RICH[0], out.theta[case]) | {"Tgas_out_lean": out.lean_T[case]}


def channel_limit(case):
    """Limit of zero time step (first order) and zero cell size (second order) from four runs."""
    v = {key: step_value(*key, case) for key in ((80, 0.1), (160, 0.1), (80, 0.2), (160, 0.2))}
    out = {}
    for q in v[80, 0.1]:
        in_dt = {n: 2 * v[n, 0.1][q] - v[n, 0.2][q] for n in (80, 160)}
        out[q] = in_dt[160] + (in_dt[160] - in_dt[80]) / 3
    return out


LIMIT = {name: channel_limit(i) for i, name in enumerate(("T_full", "T_half", "S", "M_A 32"))}


def hand_velocities(half=0.5):
    """Velocity of Fig. 6 from the oxygen balance of the paper's calculated curve, for its three long steps.

    ``half`` is the oxygen that one reductant needs.
    """
    r, k = REC["Fig. 6"], M.PRINTED
    net = half * (r.feed_A - r.calc_A) - (r.feed_O - r.calc_O)
    return [abs(k.store / (M.total_concentration(745.0) * M.amount(r.t, net, a, b)))
            for a, b in ((910.1, 956.1), (1060.5, 1106.5), (1214.6, 1243.8))]


def record_rows():
    """What the check table reads from the curves of the figures."""
    r = REC["Fig. 6"]
    out = {f"fitness_fig{key[-1]}_from_curves": M.fitness(q, q.calc_A, q.calc_O) for key, q in REC.items()}
    out |= {f"u_from_calc_balance_fig6_{n}": v for n, v in zip(("rich1", "lean", "rich2"), hand_velocities())}
    out["fig6_background_ppm"] = BACK_A["Fig. 6"] * 1e6
    for i, a, b in ((3, 1264.9, 1293.8), (4, 1294.3, 1307.9)):
        out[f"fig6_pulse{i}_measured_ppm_s_raw"] = M.amount(r.t, r.meas_A, a, b) * 1e6
        out[f"fig6_pulse{i}_paper_calc_ppm_s"] = M.amount(r.t, r.calc_A, a, b) * 1e6
    out["fig6_pulse3_feed_ppm_s"] = M.amount(r.t, r.feed_A, 1265.4, 1275.3) * 1e6
    out["fig6_early_measured_ppm"] = M.mean_in(r.t, r.meas_A, 913.1, 923.1) * 1e6
    out["fig6_early_paper_calc_ppm"] = M.mean_in(r.t, r.calc_A, 913.1, 923.1) * 1e6
    return out


CLOSED, FOLDS, HAND = closed_rows(), light_off_rows(), record_rows()
COMPUTED = CLOSED | FOLDS | radau_rows() | HAND
COMPUTED |= {f"{c}_channel_{q}": v for c in ("T_full", "T_half", "S") for q, v in LIMIT[c].items()}
CHECK = assert_check_values(COMPUTED, page=PAGE)
lap("check values and step responses")

# %% [markdown]
# The car runs. Every variant runs on all three records: one cell, 3, 5 and 10 cells in series, and the channel, each with the
# printed constants, and one cell with *faster ceria*: the rate constant of reaction 3 (reductant takes oxygen from the ceria) ten times larger and no
# diffusion resistance in the washcoat. This last variant is a rival to "more cells": it changes the kinetics instead of the flow. Its
# factor of ten is CHOSEN, not fitted.

# %%
COARSE = {key: r.every(2) for key, r in REC.items()}              # 0.2 s: one implicit Euler step per sample
SLOW = {key: r.every(4) for key, r in REC.items()}                # 0.4 s for the channel
FAST_CERIA = {"f3": 10.0, "resist": 0.0}
SEARCH = load_data("refit-on-fitness.csv", page=PAGE).set_index("constant").value


def searched_constants(q=SEARCH):
    """The offline search on the fitness, as changes of the printed constants (its k3 counts at 780 K)."""
    shift = np.exp((q.E3_kJ_mol - 75.0) * 1e3 / (M.R_GAS * 780.0))
    return {"f1": q.k1_factor, "f2": q.k2_factor, "f3": q.k3_factor * shift, "E3": q.E3_kJ_mol * 1e3,
            "tau": 8.0 / q.Ds_factor, "capacity": q.capacity_factor}


def run_variants(changes, n, limiter=upwind, records=COARSE):
    """Run every change of the constants on the records in one batch: {(label, record): run}."""
    pairs = [(label, key) for label in changes for key in records]
    runs, conv = M.run_records([records[key] for _, key in pairs],
                               [replace(records[key].constants, **changes[label]) for label, key in pairs], n, limiter)
    return dict(zip(pairs, runs)), conv


ONE_CELL = {"one cell": {}, "one cell, faster ceria": FAST_CERIA, "one cell, fitted on the fitness": searched_constants(),
            "Eq. 8 without its 2": {"per_o2": 1.0}, "0.7 of the store": {"capacity": 0.7}}
# the single changes of the faster ceria are read in the first 60 s after the first rich step only
ALONE_CHANGES = {"one cell, faster reduction only": {"f3": 10.0}, "one cell, no washcoat resistance only": {"resist": 0.0},
                 "one cell, reduction 100 times faster": {"f3": 100.0}}
FIRST_60 = {key: COARSE[key].until(RICH_STEP[key][0] + 60.0) for key in REC}
RUN, COUNT = {}, []
for n, limiter, records, changes in ((1, upwind, COARSE, ONE_CELL), (1, upwind, FIRST_60, ALONE_CHANGES), (3, upwind, COARSE, {"3 cells": {}}), (5, upwind, COARSE, {"5 cells": {}}),
                                     (10, upwind, COARSE, {"10 cells": {}}), (40, minmod, SLOW, {"channel": {}})):
    runs, conv = run_variants(changes, n, limiter, records)
    RUN |= runs
    COUNT.append((n, limiter.__name__, 3 * len(changes), records["Fig. 6"].t[1] - records["Fig. 6"].t[0], conv.steps, conv.repeated, conv.iterations))
for key, r in REC.items():
    RUN["paper's curve", key] = SimpleNamespace(t=r.t, A=r.calc_A, O=r.calc_O)
    RUN["measured gas", key] = SimpleNamespace(t=r.t, A=r.meas_A, O=r.meas_O)
table(["cells", "limiter", "runs side by side", "time step, s", "steps", "repeated", "Newton iterations"],
      [[str(a), b, str(c), f"{d:.1f}", str(e), str(f), str(g)] for a, b, c, d, e, f, g in COUNT])
lap("car runs")

# %% [markdown]
# ## Results
#
# ### 1. The time to the slip limit
#
# Seconds after the step to rich gas until the outlet passes 1, 2, 3 and 5 % of the reductant fed, and until it reaches 35 %, where the main
# rise is. The fresh catalyst has two rich steps long enough for this; the 2 % column is the one of the opening.

# %%
VARIANTS = ["one cell", "3 cells", "5 cells", "10 cells", "channel", "one cell, faster ceria"]
STEPS = {"Fig. 6": RICH_STEP["Fig. 6"][0], "Fig. 6, second step": RICH_STEP["Fig. 6"][1],
         "Fig. 8": RICH_STEP["Fig. 8"][0], "Fig. 9": RICH_STEP["Fig. 9"][0]}
LIMITS = (0.01, 0.02, 0.03, 0.05)
MAIN_RISE = 0.35 - 1e-9          # just below the level that ends the search


@functools.lru_cache(maxsize=None)     # the runs in ``RUN`` that it reads do not change after they are made
def time_to(label, key, limit=0.02, side="A", back=None, lag=None, hold=None):
    """Time to a slip limit of a curve in ``RUN``, after a rich step (side A) or the long lean step (side O).

    ``back`` is the share of the background that is subtracted (1 for the measured gas, else 0).
    """
    run, rec = RUN[label, key[:6]], REC[key[:6]]
    y, feed, level, step = ((run.A, rec.feed_A, BACK_A, STEPS) if side == "A" else (run.O, rec.feed_O, BACK_O, LEAN_STEP))
    share = (label == "measured gas") if back is None else back
    if lag:
        y = M.analyser(y, run.t[1] - run.t[0], lag)
    at = step[key] if side == "A" else step[key][0]
    return M.slip_time(run.t, y, np.interp(run.t, rec.t, feed), at, limit, share * level[key[:6]], hold=hold)


def fit_of(label, key, lag=None, basis="conversion"):
    """Fitness of a curve in ``RUN`` at its own sample times."""
    run = RUN[label, key]
    m = int(round((run.t[1] - run.t[0]) / 0.1))
    A, O = ((M.analyser(v, 0.1 * m, lag) for v in (run.A, run.O)) if lag else (run.A, run.O))
    return M.fitness(REC[key].every(m), A, O, basis)


CURVES = ["measured gas", "paper's curve"] + VARIANTS
TIME = {(c, key, q): time_to(c, key, q) for c in CURVES for key in STEPS for q in (*LIMITS, MAIN_RISE)}
FIT = {(c, key): fit_of(c, key) for c in CURVES[1:] for key in REC}
ALONE = ("one cell, faster reduction only", "one cell, no washcoat resistance only", "one cell, reduction 100 times faster")
TIME |= {(c, key, 0.02): time_to(c, key) for c in ALONE for key in REC}
rows = []
for key in STEPS:
    for c in CURVES:
        name = f"**{c}**" if c in CURVES[:2] else c
        rows.append([f"{key} ({WHAT[key[:6]]})" if c == CURVES[0] else "", name] + [f"{TIME[c, key, q]:.1f}" for q in (*LIMITS, MAIN_RISE)]
                    + [f"{FIT[c, key]:.3f}" if (c, key) in FIT else ""])
table(["record", "curve", "1 %", "2 %", "3 %", "5 %", "35 %", "fitness"], rows)

# %%
COLOUR = {"measured gas": "black", "paper's curve": "#D55E00", "one cell": "#E69F00", "10 cells": "#0072B2",
          "channel": "#56B4E9", "one cell, faster ceria": "#009E73"}
fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True)
for ax, key, right in zip(axes, REC, (30, 12, 18)):
    r, x = REC[key], STEPS[key]
    level = np.median(r.feed_A[(r.t > x + 1) & (r.t < x + 40)])
    for c in ("measured gas", "paper's curve", "10 cells", "one cell, faster ceria"):
        run = RUN[c, key]
        y = run.A - (BACK_A[key] if c == "measured gas" else 0)
        ax.plot(run.t - x, 100 * y / level, color=COLOUR[c], lw=2.2 if c == "measured gas" else 1.5, label=c)
    ax.axhline(2, color="grey", ls=":", lw=1)
    ax.set(title=f"{key}: {WHAT[key]}", xlabel="time after the step to rich gas, s", xlim=(-2, right), ylim=(-0.5, 12))
axes[0].set_ylabel("reductant that leaves, % of the feed")
axes[0].legend(fontsize=8, loc="upper left")
axes[0].annotate("limit of 2 %", (0.97, 2.15), xycoords=("axes fraction", "data"), ha="right", fontsize=8, color="grey")
fig.tight_layout()
plt.show()

# %%
loss = {key: FIT["one cell", key] - min(FIT[c, key] for c in VARIANTS) for key in REC}
say("**Reading the table.** After the first step of Fig. 6 the paper's curve passes 2 % after <<p6:.1f>> s and the measured gas after <<g6:.1f>> s; "
    "for the aged catalyst it is <<p8:.1f>> against <<g8:.1f>> s at 30 mph and <<p9:.1f>> against <<g9:.1f>> s at idle. At a limit of 5 % the paper's curve "
    "of the fresh catalyst needs <<q6:.1f>> and <<q6b:.1f>> s in its two steps (measured: <<h6:.1f>> and <<h6b:.1f>> s), so there the difference is much smaller; for the aged "
    "catalyst it stays below one second. The paper gives the delay of the reductant as approximately 25 s for the fresh catalyst and 10 s for the aged one (p. 382): "
    "that is the main rise, which the measured gas reaches (35 %) after <<m6:.1f>> s in Fig. 6 and <<m8:.1f>> s in Fig. 8. "
    "From 30 mph to idle (aged catalyst) the main rise of the measured gas comes later (<<m8:.1f>> and <<m9:.1f>> s), as the paper says of the delay; the first 2 % does not (<<g8:.1f>> and <<g9:.1f>> s).",
    p6=TIME["paper's curve", "Fig. 6", 0.02], g6=TIME["measured gas", "Fig. 6", 0.02], p8=TIME["paper's curve", "Fig. 8", 0.02], g8=TIME["measured gas", "Fig. 8", 0.02],
    p9=TIME["paper's curve", "Fig. 9", 0.02], g9=TIME["measured gas", "Fig. 9", 0.02], q6=TIME["paper's curve", "Fig. 6", 0.05], q6b=TIME["paper's curve", "Fig. 6, second step", 0.05],
    h6=TIME["measured gas", "Fig. 6", 0.05], h6b=TIME["measured gas", "Fig. 6, second step", 0.05], m6=TIME["measured gas", "Fig. 6", MAIN_RISE], m8=TIME["measured gas", "Fig. 8", MAIN_RISE], m9=TIME["measured gas", "Fig. 9", MAIN_RISE])
say("**More cells, or two changes in one cell.** With 3, 5 and 10 cells and the channel the time to 2 % grows step by step; one cell with faster ceria does as much or more "
    "at 2, 3 and 5 %. At 1 % it is different for the aged catalyst: that cell passes 1 % after <<f8:.1f>> and <<f9:.1f>> s, ten cells after <<t8:.1f>> and <<t9:.1f>> s, "
    "the measured gas after <<g8:.1f>> and <<g9:.1f>> s. At idle the channel and the cell with faster ceria pass the limits of 2, 3 and 5 % later than the measured gas, at 5 % after <<c5:.1f>> and <<r5:.1f>> against <<m5:.1f>> s. "
    "The paper's rule for the number of cells, (1 + Pe)/Pe with the transverse Peclet number (p. 385), gives <<n6>> for Fig. 6 (at 700 K) and <<n9>> for Fig. 9 (at 632 K); ten cells are far fewer. So the "
    "measurement does not single out the averaging along the axis as the cause: one cell with a faster reduction of the ceria and no diffusion resistance in the washcoat comes as close. "
    "At a factor of ten it needs both changes: with either one alone 2 % passes about 2 s or less after the first rich step of each record (<<s6:.1f>>, <<s8:.1f>> and <<s9:.1f>> s with the faster reduction alone, "
    "<<w6:.1f>>, <<w8:.1f>> and <<w9:.1f>> s without the resistance alone, in Figs. 6, 8 and 9); a reduction a hundred times faster also holds the reductant back without the other change, at idle longer than the measured gas "
    "(<<h6:.1f>>, <<h8:.1f>> and <<h9:.1f>> s, against <<ga6:.1f>>, <<ga8:.1f>> and <<ga9:.1f>> s measured). The fitness of the variants is "
    "lower than that of the printed cell by at most <<l6:.3f>>, <<l8:.3f>> and <<l9:.3f>> in Figs. 6, 8 and 9.",
    f8=TIME["one cell, faster ceria", "Fig. 8", 0.01], f9=TIME["one cell, faster ceria", "Fig. 9", 0.01], t8=TIME["10 cells", "Fig. 8", 0.01], t9=TIME["10 cells", "Fig. 9", 0.01],
    g8=TIME["measured gas", "Fig. 8", 0.01], g9=TIME["measured gas", "Fig. 9", 0.01], c5=TIME["channel", "Fig. 9", 0.05], r5=TIME["one cell, faster ceria", "Fig. 9", 0.05], m5=TIME["measured gas", "Fig. 9", 0.05],
    n6=M.cells_by_paper_rule(700.0, REC["Fig. 6"].u)[0], n9=M.cells_by_paper_rule(631.8, REC["Fig. 9"].u)[0], l6=loss["Fig. 6"], l8=loss["Fig. 8"], l9=loss["Fig. 9"],
    **{f"{n}{k[-1]}": TIME[c, k, 0.02] for n, c in (("s", ALONE[0]), ("w", ALONE[1]), ("h", ALONE[2]), ("ga", "measured gas")) for k in REC})

# %% [markdown]
# **What the choices of the page do to the measured times.** The background matters where the limit is close to it: at 1 % the aged
# catalyst at idle is above the limit from the start if nothing is subtracted. At 2 % the three records move by less than a second.

# %%
TREATMENT = {"as used": {}, "no background": {"back": 0.0}, "1.5 x background": {"back": 1.5},
             "first time above for 0.5 s": {"hold": 0.5}, "first time above for 2 s": {"hold": 2.0}}
TREATED = {(name, key, q): time_to("measured gas", key, q, **kw) for name, kw in TREATMENT.items() for key in STEPS for q in LIMITS}
table(["record", "limit"] + list(TREATMENT), [[key, f"{100 * q:.0f} %"] + [f"{TREATED[n, key, q]:.1f}" for n in TREATMENT] for key in STEPS for q in (0.01, 0.02, 0.05)])


def treatment_spread(limit):
    """Largest movement of a measured time by the background and the rule, s."""
    return max(np.ptp([TREATED[n, key, limit] for n in TREATMENT]) for key in STEPS)


def spikes(limit=0.02, hold=0.1, back=1.0):
    """Fig. 8: first sample above the limit after the step, and the short spikes above it in the lean gas before."""
    r, x = REC["Fig. 8"], STEPS["Fig. 8"]
    share = (r.meas_A - back * BACK_A["Fig. 8"]) / M.feed_level(r.t, r.feed_A, x)
    lean = share[r.t < x - 1] > limit
    return {"touch_8": time_to("measured gas", "Fig. 8", limit, hold=hold), "lean_spikes_8": int(np.sum(lean[1:] & ~lean[:-1])),
            "lean_peak_8": float(100 * share[r.t < x - 1].max()), "longest": 0.1 * max((len(run) for run in "".join("x" if v else " " for v in lean).split()), default=0)}


def raw_spikes(limit=0.02):
    """Fig. 8: highest point of the digitised curve in the lean gas before the step (% of the later feed) and the longest stretch above the limit, s."""
    r, x = REC["Fig. 8"], STEPS["Fig. 8"]
    t, y = M.curve(FIG["fig8b-reductant"], "meas")
    m = t < x - 1
    share = (1e-6 * y[m] - BACK_A["Fig. 8"]) / M.feed_level(r.t, r.feed_A, x)
    fine = np.arange(t[m][0], t[m][-1], 0.005)
    above = np.interp(fine, t[m], share) > limit
    return float(100 * share.max()), 0.005 * max(len(run) for run in "".join("x" if v else " " for v in above).split())


SPIKE, RAW_SPIKE = spikes(), raw_spikes()
say("**Spikes in Fig. 8.** The measured reductant of this run has short spikes. In the lean gas before the step, <<n>> of them pass 2 % of the later feed, up to <<p:.1f>> %, for <<w:.1f>> s or less, although no reductant should "
    "break through there. Two more lie on the rise after the step: the signal first touches 2 % after <<t:.1f>> s and falls back. The page takes them as disturbances of the signal and counts the last crossing, <<g:.1f>> s. "
    "Counted from the first touch, the time is shorter, but still far above that of the paper's curve (<<c:.1f>> s). "
    "The page works on a grid of 0.1 s, which clips the spikes; the points of the digitised curve itself reach <<rp:.2f>> % and none of the spikes lasts longer than <<rw:.2f>> s.",
    rp=RAW_SPIKE[0], rw=RAW_SPIKE[1], n=SPIKE["lean_spikes_8"], p=SPIKE["lean_peak_8"], w=SPIKE["longest"], t=SPIKE["touch_8"], g=TIME["measured gas", "Fig. 8", 0.02], c=TIME["paper's curve", "Fig. 8", 0.02])


# %% [markdown]
# **The short rich pulses.** Later in the records the engine switches to rich gas for about 10 s at a time. The outlet does not always reach 35 % there, so the time
# is the first from which it stays above 2 % for 0.5 s; a dash means that it does not do so before the next step. The store is not always full when these pulses start.

# %%
def pulse_time(label, key, x, limit=0.02):
    """First time in a short rich pulse from which a curve stays above the limit for 0.5 s; inf when it does not."""
    run, rec = RUN[label, key], REC[key]
    end = min([v for v in RICH_STEP[key] if v > x + 1] + [rec.t[-1]]) - 1
    m = run.t < end
    y = run.A[m] - (BACK_A[key] if label == "measured gas" else 0.0)
    try:
        return M.slip_time(run.t[m], y, np.interp(run.t[m], rec.t, rec.feed_A), x, limit, hold=0.5)
    except ValueError:
        return np.inf


SHORT_PULSES = [(key, x) for key in REC for i, x in enumerate(RICH_STEP[key]) if i and x not in STEPS.values() and any(v > x for v in LEAN_STEP[key])]
PULSE_TIME = {(c, p): pulse_time(c, *p) for c in CURVES for p in SHORT_PULSES}
table(["time to 2 %, s"] + [f"{key}, {x:.0f} s" for key, x in SHORT_PULSES], [[c] + [f"{PULSE_TIME[c, p]:.1f}" if np.isfinite(PULSE_TIME[c, p]) else "-" for p in SHORT_PULSES] for c in CURVES])


def pulse_time_numbers(put=None, pulses=SHORT_PULSES):
    """Shortest time in the measured gas and longest in the paper's curve and in one cell, over the short pulses."""
    g, c, o = ((put or {}).get(n, n) for n in ("measured gas", "paper's curve", "one cell"))
    return {"pulse_time_gas_min": min(pulse_time(g, *p) for p in pulses), "pulse_time_paper_max": max(pulse_time(c, *p) for p in pulses),
            "pulse_time_one_max": max(pulse_time(o, *p) for p in pulses)}


PT = pulse_time_numbers()
say("In all <<n>> pulses the paper's curve and the rebuilt cell pass 2 % within <<c:.1f>> s and the measured gas after <<g:.1f>> s at the earliest, or not at all. So the finding of the long steps also holds here.",
    n=len(SHORT_PULSES), c=np.ceil(10 * max(PT["pulse_time_paper_max"], PT["pulse_time_one_max"])) / 10, g=PT["pulse_time_gas_min"])

# %% [markdown]
# **The analysers.** Could a slow analyser produce the delay? Fig. 3 of the paper answers this for one signal. It shows the total carbon
# at the inlet and the exit of the brick. Carbon passes through, so the exit curve against the inlet curve is what the gas lines and
# analysers add. The paper does not say which run it is; its record starts and ends where that of Fig. 8 does and its steps fall at the times of
# Fig. 8, so the page takes it as that run (inferred). Total carbon is mostly CO$_2$, measured by the same set of analysers as CO and
# hydrocarbons (Fig. 4); hydrogen has a mass spectrometer, and its lag is not in Fig. 3.

# %%
def carbon_response(extra_lag=0.0):
    """Delay and lag of the exit signal of Fig. 3 against the inlet signal, and the shift of its steps."""
    t = np.arange(1819.0, 2071.5, 0.1)
    c_in, c_out = (np.interp(t, *M.curve(FIG["fig3-carbon"], s)) for s in ("inlet", "exit"))
    c_out = M.analyser(c_out, 0.1, extra_lag)
    _, _, delay, lag = M.analyser_fit(t, c_in, c_out)
    (up_in, down_in), (up_out, down_out) = M.feed_steps(t, c_in), M.feed_steps(t, c_out)
    return {"delay": delay, "lag": lag, "rise": np.subtract(up_out, up_in), "fall": np.subtract(down_out, down_in), "steps": up_in}


CARBON = carbon_response()
LAG = 0.7                      # s, the rounded lag of Fig. 3, applied to calculated curves
match3 = max(abs(a - b) for a, b in zip(CARBON["steps"], RICH_STEP["Fig. 8"]))
lag_time = {(c, key): time_to(c, key, lag=LAG) for c in CURVES[1:] for key in REC}
lag_fit = {(c, key): fit_of(c, key, LAG) for c in CURVES[1:] for key in REC}
say("The record of Fig. 3 runs from <<t0:.1f>> to <<t1:.1f>> s and that of Fig. 8 from <<r0:.1f>> to <<r1:.1f>> s, and the steps of Fig. 3 agree with those of Fig. 8 within <<m:.2f>> s. Its exit signal crosses the middle by <<b:.2f>> s or less after the inlet signal when the carbon rises and "
    "by <<d:.2f>> s or less when it falls; as one first-order response the lag is <<lag:.2f>> s with a delay of <<delay:.1f>> s. That is short against the measured times. "
    "The table gives the calculated curves as such an analyser would show them.",
    t0=FIG["fig3-carbon"].x.min(), t1=FIG["fig3-carbon"].x.max(), r0=REC["Fig. 8"].t[0], r1=REC["Fig. 8"].t[-1],
    m=np.ceil(100 * match3) / 100, b=np.ceil(100 * max(CARBON["rise"])) / 100, d=np.ceil(100 * max(CARBON["fall"])) / 100, lag=CARBON["lag"], delay=CARBON["delay"])
table(["curve"] + [f"{key}: 2 %, s" for key in REC] + [f"{key}: 2 % with a lag of {LAG} s, s" for key in REC] + [f"{key}: fitness with lag" for key in REC],
      [[c] + [f"{time_to(c, key):.1f}" for key in REC] + [f"{lag_time[c, key]:.1f}" for key in REC] + [f"{lag_fit[c, key]:.3f}" for key in REC] for c in CURVES[1:]])

say("With this lag the paper's curve of Fig. 6 passes 2 % after <<v:.1f>> s.", v=lag_time["paper's curve", "Fig. 6"])


# %% [markdown]
# **The gas velocity.** The velocity of each run is not printed, so the page reads it from the paper's calculated curves. The runs below change it by
# 10 % less and 10 % more for the two variants that hold the reductant back for seconds, until 30 s after the step.

# %%
def velocity_times(scale=0.10, labels=("10 cells", "one cell, faster ceria")):
    """Time to 2 % with the gas velocity of each run changed by ``scale`` less and more: {(variant, sign, record): s}."""
    out = {}
    for label in labels:
        n, change = (10, {}) if label == "10 cells" else (1, FAST_CERIA)
        recs = {(key, sign): replace(COARSE[key], u=COARSE[key].u * (1 + sign * scale)).until(STEPS[key] + 30) for key in REC for sign in (-1, 1)}
        runs, _ = run_variants({label: change}, n, upwind, recs)
        for (key, sign), rec in recs.items():
            run = runs[label, (key, sign)]
            out[label, sign, key] = M.slip_time(run.t, run.A, np.interp(run.t, rec.t, rec.feed_A), STEPS[key])
    return out


VELOCITY = velocity_times()
table(["time to 2 %, s", "measured gas", "paper's curve", "10 cells: 10 % less", "as read", "10 % more", "faster ceria: 10 % less", "as read", "10 % more"],
      [[key, f"{TIME['measured gas', key, 0.02]:.1f}", f"{TIME[CURVES[1], key, 0.02]:.1f}"]
       + [f"{v:.1f}" for label in ("10 cells", "one cell, faster ceria") for v in (VELOCITY[label, -1, key], TIME[label, key, 0.02], VELOCITY[label, 1, key])] for key in REC])
say("The velocity of the runs is not printed. With 10 % less or more of it ten cells pass 2 % after <<a6:.1f>> and <<b6:.1f>> s (Fig. 6), <<a8:.1f>> and <<b8:.1f>> s (Fig. 8) and <<a9:.1f>> and <<b9:.1f>> s (Fig. 9), "
    "and the cell with faster ceria after <<c6:.1f>> and <<d6:.1f>> s, <<c8:.1f>> and <<d8:.1f>> s, and <<c9:.1f>> and <<d9:.1f>> s. At idle the cell with faster ceria passes 2 % "
    "later than the measured gas by <<e:.2f>> s with the velocity as read from the paper's curves and by <<f:.2f>> s with 10 % less of it; with 10 % more of it the difference is <<g:+.2f>> s. The comparison at idle depends on this value.",
    **{f"{n}{k[-1]}": VELOCITY[c, sign, k] for n, c, sign in (("a", "10 cells", -1), ("b", "10 cells", 1), ("c", "one cell, faster ceria", -1), ("d", "one cell, faster ceria", 1)) for k in REC},
    e=TIME["one cell, faster ceria", "Fig. 9", 0.02] - TIME["measured gas", "Fig. 9", 0.02], f=VELOCITY["one cell, faster ceria", -1, "Fig. 9"] - TIME["measured gas", "Fig. 9", 0.02],
    g=VELOCITY["one cell, faster ceria", 1, "Fig. 9"] - TIME["measured gas", "Fig. 9", 0.02])


# %% [markdown]
# **How much the first seconds weigh in the fitness.** The stretch from the step to rich gas to the measured 2 % point is where the page finds the
# difference. The fitness weighs it as follows.

# %%
def early_share(at_rise=False):
    """Share (%) of the squared deviation of the reductant in the paper's curves that lies between the step and the measured 2 % point, and the gain of the fitness
    when the paper's curve is replaced by the measured gas there. ``at_rise`` puts the stretch of the same length at the main rise."""
    share, gain = {}, {}
    for key, r in REC.items():
        d = ((r.calc_A - r.meas_A) / r.feed_A) ** 2
        start = STEPS[key] + (TIME["measured gas", key, MAIN_RISE] if at_rise else 0.0)
        w = (r.t >= start) & (r.t < start + TIME["measured gas", key, 0.02])
        share[key] = 100 * d[w].sum() / d.sum()
        gain[key] = M.fitness(r, np.where(w, r.meas_A, r.calc_A), r.calc_O) - M.fitness(r, r.calc_A, r.calc_O)
    return share, gain


EARLY_SHARE, EARLY_GAIN = early_share()
say("The time from the step to rich gas to the measured 2 % point holds <<a:.1f>>, <<b:.1f>> and <<c:.1f>> % of the squared deviation of the reductant in the paper's curves of Figs. 6, 8 and 9. "
    "Without that deviation the fitness would be higher by <<d:.3f>> at most.",
    a=EARLY_SHARE["Fig. 6"], b=EARLY_SHARE["Fig. 8"], c=EARLY_SHARE["Fig. 9"], d=max(EARLY_GAIN.values()))


# %% [markdown]
# ### 2. The lean side
#
# After the long step to lean gas the converter fills its store and holds oxygen back. Here the variants go the other way: they hold the oxidant
# longer than the measurements show. Fig. 8 has no long lean step after its rich one.

# %%
OX = {(c, key, q): time_to(c, key, q, "O") for c in CURVES for key in ("Fig. 6", "Fig. 9") for q in (0.02, 0.05, 0.10)}
table(["curve"] + [f"{key}: {100 * q:.0f} %, s" for key in ("Fig. 6", "Fig. 9") for q in (0.02, 0.05, 0.10)],
      [[c] + [f"{OX[c, key, q]:.1f}" for key in ("Fig. 6", "Fig. 9") for q in (0.02, 0.05, 0.10)] for c in CURVES])


def pulses(label, key, side="A", back=None):
    """Slip of each later pulse, % of the amount fed in it."""
    run, rec = RUN[label, key], REC[key]
    share = (label == "measured gas") if back is None else back
    if side == "A":
        windows, y, feed, level = M.pulse_windows(RICH_STEP[key], LEAN_STEP[key], rec.t[-1]), run.A, rec.feed_A, BACK_A
    else:   # the record of Fig. 8 starts with a short lean pulse, the others with the long one
        windows = M.pulse_windows(LEAN_STEP[key], RICH_STEP[key], rec.t[-1], 0 if key == "Fig. 8" else 1)
        y, feed, level = run.O, rec.feed_O, BACK_O
    return 100 * M.pulse_slip(run.t, y, np.interp(run.t, rec.t, feed), windows, share * level[key])


PULSE = {(c, side): {key: pulses(c, key, side) for key in REC} for c in CURVES for side in "AO"}


def further(side, label="channel", other="one cell"):
    """How much further than ``other`` a variant is from the measured slip of each pulse, % of the feed."""
    gas = PULSE["measured gas", side]
    return np.concatenate([np.abs(pulses(label, key, side) - gas[key]) - np.abs(pulses(other, key, side) - gas[key]) for key in REC])


for side, what in (("A", "rich pulses: reductant that leaves"), ("O", "lean pulses: oxidant that leaves")):
    n = {key: len(PULSE["measured gas", side][key]) for key in REC}
    table([what + ", % of the feed"] + [f"{key}, no. {i + 1}" for key in REC for i in range(n[key])],
          [[c] + [f"{v:.1f}" for key in REC for v in PULSE[c, side][key]] for c in CURVES])
TIE = 0.75      # % of the feed (CHOSEN): differences below this count as no difference
lean_d, rich_d = further("O"), further("A")
ox_ratio = {(c, key): OX[c, key, 0.05] / OX["measured gas", key, 0.05] for c in VARIANTS for key in ("Fig. 6", "Fig. 9")}
say("5 % of the oxidant passes after <<a:.1f>> s (Fig. 6) and <<b:.1f>> s (Fig. 9) in the measurements and after <<lo:.1f>> to <<hi:.1f>> s in the variants, all of which keep the printed rate constant of "
    "reaction 2: at least <<r:.2f>> times as long. In the <<n>> lean pulses the channel is further from the measured slip than one cell in <<k>> and nearer in <<j>>, counting differences "
    "above <<tie>> % of the feed; in the <<m>> rich pulses it is nearer in <<p>> and further in <<q>>. In the slip of whole pulses more cells help on the rich side and not on the lean side. "
    "In the time to 2 % of the oxidant three cells come nearer to the measured gas than one cell, but still pass it later: <<x6:.1f>> s against <<y6:.1f>> s for one cell and <<z6:.1f>> s measured in Fig. 6, <<x9:.1f>> s against <<y9:.1f>> s and <<z9:.1f>> s in Fig. 9. "
    "The slip of the short rich pulses at idle is also not matched by the cell with faster ceria: it passes <<s:.1f>> % in the first of them, the measured gas <<t:.1f>> %.",
    a=OX["measured gas", "Fig. 6", 0.05], b=OX["measured gas", "Fig. 9", 0.05], lo=min(OX[c, k, 0.05] for c in VARIANTS for k in ("Fig. 6", "Fig. 9")),
    hi=max(OX[c, k, 0.05] for c in VARIANTS for k in ("Fig. 6", "Fig. 9")), r=np.floor(100 * min(ox_ratio.values())) / 100, n=len(lean_d), k=int(sum(lean_d > TIE)), j=int(sum(lean_d < -TIE)), tie=TIE,
    m=len(rich_d), p=int(sum(rich_d < -TIE)), q=int(sum(rich_d > TIE)),
    **{f"{n}{k[-1]}": OX[c, k, 0.02] for n, c in (("x", "3 cells"), ("y", "one cell"), ("z", "measured gas")) for k in ("Fig. 6", "Fig. 9")}, s=PULSE["one cell, faster ceria", "A"]["Fig. 9"][0], t=PULSE["measured gas", "A"]["Fig. 9"][0])

# %% [markdown]
# ### 3. Is the rebuilt cell the paper's?
#
# The light-off curves of Figs. 12 and 13 need no unprinted velocity: they are steady states at 1 and 10 m/s. The turning points of a curve
# are the inlet temperatures at which the converter ignites and goes out.

# %%
DRAWN = {"green_u1": ("fig13a-conversion", "eq13", "13a, washcoat resistance by Eq. 13"), "nodiff_u1": ("fig13a-conversion", "no-diffusion", "13a, no washcoat resistance"),
         "asym_u1": ("fig13a-conversion", "asymptotic", "13a, asymptotic value 2.65"), "nodiff_u10": ("fig13b-conversion", "no-diffusion", "13b, no washcoat resistance")}


def drawn_points(name):
    """Ignition, extinction (the turning points of the drawn line) and conversion at its hot end."""
    q = FIG[DRAWN[name][0]]
    q = q[q.series == DRAWN[name][1]]
    T, x = q.x.to_numpy(), q.y.to_numpy()
    return T[x < 0.5].max(), T[x > 0.5].min(), x[np.argmax(T)]


def fold_gaps(found):
    """Calculated minus drawn: ignition K, extinction K, end conversion, for the four curves with a fold."""
    out = []
    for name in DRAWN:
        d = drawn_points(name)
        end = next(v for k, v in found.items() if k.startswith(f"oxidant_conversion_{name}_"))
        out.append((found[f"Tin_ignition_{name}"] - d[0], found[f"Tin_extinction_{name}"] - d[1], end - d[2]))
    return np.array(out)


GAPS = fold_gaps(FOLDS)
table(["curve of Fig.", "ignition, K", "extinction, K", "end conversion", "calculated minus drawn: K", "K", "conversion"],
      [[DRAWN[n][2]] + [f"{v:.2f}" for v in drawn_points(n)[:2]] + [f"{drawn_points(n)[2]:.4f}"] + [f"{g[0]:+.2f}", f"{g[1]:+.2f}", f"{g[2]:+.4f}"] for n, g in zip(DRAWN, GAPS)])

# %%
def rebuild_rms(label="one cell"):
    """Root-mean-square difference between a one-cell run and the paper's curves: conversions, and the state of Fig. 7."""
    out = {}
    for key in REC:
        run, c = RUN[label, key], COARSE[key]
        for q, a, b, f in (("A", run.A, c.calc_A, c.feed_A), ("O", run.O, c.calc_O, c.feed_O)):
            out[key, q] = float(np.sqrt(np.mean(((a - b) / f) ** 2)))
    run = RUN[label, "Fig. 6"]
    out["FOS"] = float(np.sqrt(np.mean((run.theta - np.interp(run.t, *M.curve(FIG["fig7-fos"], "calc"))) ** 2)))
    return out


RMS = rebuild_rms()
over = 100 * (PULSE["one cell", "A"]["Fig. 9"] / PULSE["paper's curve", "A"]["Fig. 9"] - 1)
early_window = {"Fig. 6": (2, 12), "Fig. 8": (2, 4), "Fig. 9": (2, 5)}


def early_slip(label, key, back=None):
    """Mean slip in the first seconds after the long rich step, % of the feed."""
    run, rec = RUN[label, key], REC[key]
    share = (label == "measured gas") if back is None else back
    a, b = (STEPS[key] + v for v in early_window[key])
    return 100 * (M.mean_in(run.t, run.A, a, b) - share * BACK_A[key]) / M.mean_in(rec.t, rec.feed_A, a, b)


u_hand = hand_velocities()
say("**The car runs.** With one constant velocity per run the rebuilt cell follows the paper's calculated curves with rms differences of the conversion of <<a6:.3f>> and <<o6:.3f>> (reductant, oxidant) in Fig. 6, "
    "<<a8:.3f>> and <<o8:.3f>> in Fig. 8, <<a9:.3f>> and <<o9:.3f>> in Fig. 9, and the oxidation state of Fig. 7 with <<fos:.3f>>. The velocity of Fig. 6 can be checked by hand: the oxygen that the gas brings or lacks in a "
    "long step has to fill or empty the store of 200 mol/m³. The three long steps of the paper's curve give <<u0:.2f>>, <<u1:.2f>> and <<u2:.2f>> m/s, around the 1.2055 used.",
    a6=RMS["Fig. 6", "A"], o6=RMS["Fig. 6", "O"], a8=RMS["Fig. 8", "A"], o8=RMS["Fig. 8", "O"], a9=RMS["Fig. 9", "A"], o9=RMS["Fig. 9", "O"], fos=RMS["FOS"], u0=u_hand[0], u1=u_hand[1], u2=u_hand[2])
say("**Where it differs from the paper's curve.** In the first seconds of Fig. 6 the rebuilt cell passes <<e1:.1f>> % of the reductant and the paper's curve <<e0:.1f>> %; in the four pulses at idle it passes <<lo:.0f>> to <<hi:.0f>> % more "
    "than the paper's curve. The cause is not established. The time to 2 % is below one second in both.",
    e1=early_slip("one cell", "Fig. 6"), e0=early_slip("paper's curve", "Fig. 6"), lo=np.floor(min(over)), hi=np.ceil(max(over)))

# %%
fig, axes = plt.subplots(3, 1, figsize=(9.5, 7.6), sharex=True)
r = REC["Fig. 6"]
for ax, q, name in ((axes[0], "O", "oxidant"), (axes[1], "A", "reductant")):
    ax.plot(r.t, 1e2 * getattr(r, f"feed_{q}"), color="0.7", lw=1, label="feed")
    for c in ("measured gas", "paper's curve", "one cell", "10 cells"):
        ax.plot(RUN[c, "Fig. 6"].t, 1e2 * getattr(RUN[c, "Fig. 6"], q), color=COLOUR[c], lw=1.3, ls="--" if c == "one cell" else "-", label=c)
    ax.set_ylabel(f"{name}, mole %")
axes[0].legend(fontsize=8, ncol=5, loc="upper center")
axes[2].plot(*M.curve(FIG["fig7-fos"], "calc"), color=COLOUR["paper's curve"], lw=1.3)
for c in ("one cell", "10 cells"):
    axes[2].plot(RUN[c, "Fig. 6"].t, RUN[c, "Fig. 6"].theta, color=COLOUR[c], lw=1.3, ls="--" if c == "one cell" else "-")
axes[2].set(ylabel="mean oxidation state", xlabel="time in the record of Figs. 6 and 7, s", xlim=(875, 1308))
fig.tight_layout()
plt.show()

# %% [markdown]
# ### 4. Does the fitness choose the model with the right time?
#
# The advice of the opening is tried here. Each variant gets two scores: its fitness, and the deviation of its time to 2 % slip from the
# measured one. A model chosen on one record alone, once by each score, is then used for the two others. The text and the claims
# start from Fig. 6; the table repeats it from each record.

# %%
def deviation(label, key, limit=0.02):
    """Relative deviation of the time to a slip limit from the measured one."""
    return time_to(label, key, limit) / time_to("measured gas", key, limit) - 1


def chosen(limit=0.02, key="Fig. 6"):
    """The variant whose time to the limit is nearest to the measured one in a record."""
    return min(VARIANTS, key=lambda c: abs(deviation(c, key, limit)))


BY_FIT = max(VARIANTS, key=lambda c: FIT[c, "Fig. 6"])
BY_TIME = chosen()
table(["variant"] + [f"{key}: time to 2 %, deviation" for key in REC] + [f"{key}: fitness" for key in REC],
      [[c] + [f"{100 * deviation(c, key):+.0f} %" for key in REC] + [f"{FIT[c, key]:.3f}" for key in REC] for c in VARIANTS])
rise = {(c, key): abs(TIME[c, key, MAIN_RISE] - TIME["measured gas", key, MAIN_RISE]) for c in VARIANTS for key in REC}
worse35 = [key for key in REC if rise[BY_TIME, key] > rise[BY_FIT, key]]
say("On Fig. 6 the fitness chooses *<<bf>>* and the time to 2 % chooses *<<bt>>*. On the two records that were not used, the first is off by <<f8:.0f>> and <<f9:.0f>> % in the time to 2 % and the second by "
    "<<t8:.0f>> and <<t9:+.0f>> %. The choice depends on the limit: at 1 % it falls on *<<c1>>*, at 3 % on *<<c3>>*, at 5 % on *<<c5>>*. "
    "On the three records together the cell with faster ceria is nearest, off by <<x6:.0f>>, <<x8:.0f>> and <<x9:.0f>> %; at idle it passes 2 % later than the gas with the velocity as read (Results, 1), so a controller that follows it would act too late there.",
    **{f"x{k[-1]}": 100 * abs(deviation("one cell, faster ceria", k)) for k in REC},
    bf=BY_FIT, bt=BY_TIME, f8=100 * deviation(BY_FIT, "Fig. 8"), f9=100 * deviation(BY_FIT, "Fig. 9"), t8=100 * deviation(BY_TIME, "Fig. 8"), t9=100 * deviation(BY_TIME, "Fig. 9"),
    c1=chosen(0.01), c3=chosen(0.03), c5=chosen(0.05))
def by_fit(key):
    """The variant of the highest fitness in a record."""
    return max(VARIANTS, key=lambda c: FIT[c, key])


def error_in_others(pick, key):
    """Deviation (%) of a variant's time to 2 % from the measured one in the two records other than ``key``, as a dict."""
    return {k: 100 * abs(deviation(pick, k)) for k in REC if k != key}


PICKS = {key: (chosen(0.02, key), by_fit(key)) for key in REC}
table(["chosen on", "by the time: variant", "off in the other records, %", "by the fitness: variant", "off in the other records, %"],
      [[key, PICKS[key][0], ", ".join(f"{k[-1]}: {v:.0f}" for k, v in error_in_others(PICKS[key][0], key).items()),
        PICKS[key][1], ", ".join(f"{k[-1]}: {v:.0f}" for k, v in error_in_others(PICKS[key][1], key).items())] for key in REC])
say("The record matters too. Chosen on Fig. 8 the time picks *<<p8>>*; chosen on Fig. 9 it picks *<<p9>>*, which is off by <<a:.0f>> and <<b:.0f>> % in Figs. 6 and 8. "
    "The fitness picks *<<f>>* on each record, off by <<m:.0f>> % or more in the others.",
    p8=PICKS["Fig. 8"][0], p9=PICKS["Fig. 9"][0], a=error_in_others(PICKS["Fig. 9"][0], "Fig. 9")["Fig. 6"], b=error_in_others(PICKS["Fig. 9"][0], "Fig. 9")["Fig. 8"],
    f=" and ".join(dict.fromkeys(v[1] for v in PICKS.values())), m=np.floor(min(v for key in REC for v in error_in_others(PICKS[key][1], key).values())))
say("**What gets worse.** The fitness goes down by <<l6:.3f>>, <<l8:.3f>> and <<l9:.3f>>. The main rise (35 %) of the cell chosen on the time is further from the measured one than that of the printed cell in <<n>> of the 3 records "
    "(<<w>>): <<a:.1f>> s against <<b:.1f>> s off in Fig. 6. On the lean side it passes 5 % of the oxidant after <<o:.1f>> s in Fig. 6 and <<p:.1f>> s in Fig. 9, later than the printed cell (<<oo:.1f>> and <<pp:.1f>> s) and than the measured gas "
    "(<<g:.1f>> and <<h:.1f>> s). A controller that also has to hold back oxygen or NOx needs a limit for that side as well.",
    l6=FIT[BY_FIT, "Fig. 6"] - FIT[BY_TIME, "Fig. 6"], l8=FIT[BY_FIT, "Fig. 8"] - FIT[BY_TIME, "Fig. 8"], l9=FIT[BY_FIT, "Fig. 9"] - FIT[BY_TIME, "Fig. 9"], n=len(worse35), w=", ".join(worse35),
    a=rise[BY_TIME, "Fig. 6"], b=rise[BY_FIT, "Fig. 6"], o=OX[BY_TIME, "Fig. 6", 0.05], p=OX[BY_TIME, "Fig. 9", 0.05], oo=OX[BY_FIT, "Fig. 6", 0.05], pp=OX[BY_FIT, "Fig. 9", 0.05],
    g=OX["measured gas", "Fig. 6", 0.05], h=OX["measured gas", "Fig. 9", 0.05])


# %%
def search_scores(label):
    """Mean fitness of the three records and mean error of the slip before the main rise (% of the feed), both with the analyser lag.

    The error averages five numbers: the early slip of the three long steps and the slip of the last two pulses of Fig. 6.
    """
    fit = np.mean([fit_of(label, key, LAG) for key in REC])
    err = []
    for key in REC:
        run = RUN[label, key]
        RUN["seen", key] = SimpleNamespace(t=run.t, A=M.analyser(run.A, run.t[1] - run.t[0], LAG), O=run.O)
        err.append(early_slip("seen", key) - early_slip("measured gas", key))
        if key == "Fig. 6":
            err += list((pulses("seen", key) - PULSE["measured gas", "A"][key])[1:])
    return float(fit), float(np.mean(np.abs(err)))


PRINTED_SCORE, SEARCH_SCORE = search_scores("one cell"), search_scores("one cell, fitted on the fitness")
say("**A fit on the fitness alone.** In the preparation of this page six constants of the one cell (the three rate constants, one activation energy, the washcoat diffusivity and the store) were searched offline for the highest mean fitness of "
    "the three records, with the analyser lag of <<lag>> s; `refit-on-fitness.csv` holds the result. Run through the solver of this page, these constants raise the mean fitness from <<f0:.3f>> to <<f1:.3f>>, while the mean error of the slip before the main rise "
    "grows from <<e0:.1f>> to <<e1:.1f>> % of the feed. That error is the mean of five absolute differences from the measured gas: the mean slip in the first seconds after the long rich step of each of the three records, and the slip of the last two short pulses of Fig. 6. It was a local search from three starting points, so a better set may exist.",
    lag=LAG, f0=PRINTED_SCORE[0], f1=SEARCH_SCORE[0], e0=PRINTED_SCORE[1], e1=SEARCH_SCORE[1])
lap("tables and figures")

# %% [markdown]
# ### 5. How much of the store is spent when the limit is passed?
#
# The paper proposes to keep the oxidation state between two bounds. Which lower bound goes with 2 % slip? The *step case* (CHOSEN) has
# rounded mean values of Fig. 6: the fresh catalyst at 1.2 m/s, 1000 s of lean gas at 745 K, then rich gas with 2.06 % reductant and 0.34 % oxidant.

# %%
CELLS = {n: M.step_response([M.PRINTED], n, 0.1, upwind, t_end=26.0) for n in (1, 10)}
FASTER = M.step_response([replace(M.PRINTED, **FAST_CERIA)], 1, 0.1, upwind, t_end=26.0)
STEP_RUNS = {"one cell": (CELLS[1], 0), "10 cells": (CELLS[10], 0), "channel": (STEP[80, 0.1], 2), "one cell, faster ceria": (FASTER, 0)}
STATE = {c: M.state_at_slip(*run) for c, run in STEP_RUNS.items()}
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for c, (out, i) in STEP_RUNS.items():
    late = out.t > 0.3
    ax.plot(out.theta[i][late], 100 * out.A[i][late] / M.RICH[0], color=COLOUR[c], lw=1.6, label=c)
ax.axhline(2, color="grey", ls=":", lw=1)
ax.set(xlim=(1, 0), ylim=(0, 12), xlabel="mean oxidation state (the store empties to the right)", ylabel="reductant that leaves, % of the feed", title="Step case, fresh catalyst")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()


def spent(label, key, offset=False):
    """Oxygen given off before 2 % slip and in the first 60 s, mol O2 per m3 of washcoat.

    With ``offset`` the mean imbalance of the oxygen between 60 and 110 s is subtracted first.
    """
    run, rec, x = RUN[label, key], REC[key], STEPS[key]
    A = np.interp(rec.t, run.t, run.A) - (BACK_A[key] if label == "measured gas" else 0.0)
    O = np.interp(rec.t, run.t, run.O)
    steady = M.mean_in(rec.t, (rec.feed_A - A) / 2 - (rec.feed_O - O), x + 60, x + 110) if offset else 0.0
    return tuple(M.oxygen_given_off(rec, A, O, x, x + d, steady) for d in (time_to(label, key), 60.0))


SPENT = {(key, off): spent("measured gas", key, off) for key in REC for off in (False, True)}
FITTED = {key: REC[key].constants.a_c * M.PRINTED.tosc for key in REC}
imbalance = {key: 1e6 * M.mean_in(r.t, (r.feed_A - r.meas_A + BACK_A[key]) / 2 - (r.feed_O - r.meas_O), STEPS[key] + 60, STEPS[key] + 110) for key, r in REC.items()}
table(["step case: mean oxidation state when 2 % slips"] + list(STATE), [["with the printed constants, except the last"] + [f"{v[1]:.2f}" for v in STATE.values()]])
table(["measured gas", "given off before 2 % slip, mol O$_2$/m³", "in the first 60 s", "store fitted by the paper", "left at 2 % slip, of the fitted store", "of what 60 s give off"],
      [[f"{key} ({WHAT[key]})", f"{SPENT[key, True][0]:.0f} to {SPENT[key, False][0]:.0f}", f"{SPENT[key, True][1]:.0f} to {SPENT[key, False][1]:.0f}", f"{FITTED[key]:.0f}",
        " to ".join(f"{100 * (1 - v):.0f} %" for v in sorted((SPENT[key, o][0] / FITTED[key] for o in (False, True)), reverse=True)),
        " to ".join(f"{100 * (1 - v):.0f} %" for v in sorted((SPENT[key, o][0] / SPENT[key, o][1] for o in (False, True)), reverse=True))] for key in REC])
def state_at(label, key, when):
    """Mean oxidation state of a run at ``when`` s after the rich step of a record."""
    run = RUN[label, key[:6]]
    return float(np.interp(STEPS[key] + when, run.t, run.theta))


def fos_of_paper(key, when):
    """The oxidation state of the paper's curve in Fig. 7, ``when`` s after a rich step of Fig. 6."""
    return float(np.interp(STEPS[key] + when, *M.curve(FIG["fig7-fos"], "calc")))


GAS_AT = {key: TIME["measured gas", key, 0.02] for key in STEPS}
STATE_AT = {(c, key): state_at(c, key, GAS_AT[key]) for c in ("one cell", "10 cells", "one cell, faster ceria") for key in REC}
table(["mean oxidation state when the measured gas passes 2 %"] + [f"{key} ({WHAT[key]})" for key in REC],
      [[c] + [f"{STATE_AT[c, key]:.3f}" for key in REC] for c in ("one cell", "10 cells", "one cell, faster ceria")]
      + [["the paper's curve of Fig. 7", f"{fos_of_paper('Fig. 6', GAS_AT['Fig. 6']):.3f}, {fos_of_paper('Fig. 6, second step', GAS_AT['Fig. 6, second step']):.3f} (two steps)", "", ""]])
say("With the printed constants one cell passes 2 % while its store is still full (<<s1:.2f>>), ten cells at <<s10:.2f>>, the channel at <<sc:.2f>>, and the cell with faster ceria at <<sf:.2f>>. So a bound that is taken from the slip of a "
    "model changes with the model. The paper writes of a \"pre-defined upper and lower bound\" (p. 383); values for them were not found in it. From Figs. 6 and 7 it reads that \"breakthrough occurs when the catalyst is completely reduced or oxidized\" (p. 380), so the oxidation state can be the set point (p. 384). "
    "For the runs at 30 mph the state is low when the measured gas passes 2 %: <<f1:.2f>> and <<f2:.2f>> in the two long steps of Fig. 7, <<o6:.2f>> in the rebuilt cell in Fig. 6 and <<o8:.2f>> in Fig. 8, and <<t6:.2f>> and <<t8:.2f>> in ten cells. "
    "At idle (Fig. 9) it is <<o9:.2f>> in one cell and <<t9:.2f>> in ten cells, so a bound read at 30 mph would come too late there. "
    "In the measurements the answer also depends on what is called the store. Before 2 % slip the catalysts at 30 mph give off as much oxygen as the paper's fitted store holds, or more; "
    "against what they give off in 60 s, a good part is still there. These amounts need the gas velocity, unlike the times, and the velocity was fitted with that store. Each range of the table has two ends "
    "because of a steady imbalance, which one end subtracts and the other does not (a negative share left means that more came out than the fitted store holds): long after breakthrough the measured gases still show an imbalance of <<lo:.0f>> to <<hi:.0f>> ppm of oxygen (the reductant that is converted needs more oxygen than the oxidant that is converted supplies); its cause is not known. The model has neither this offset nor the slow release after breakthrough.",
    s1=STATE["one cell"][1], s10=STATE["10 cells"][1], sc=STATE["channel"][1], sf=STATE["one cell, faster ceria"][1], lo=min(imbalance.values()), hi=max(imbalance.values()),
    f1=fos_of_paper("Fig. 6", GAS_AT["Fig. 6"]), f2=fos_of_paper("Fig. 6, second step", GAS_AT["Fig. 6, second step"]), o6=STATE_AT["one cell", "Fig. 6"], o8=STATE_AT["one cell", "Fig. 8"],
    o9=STATE_AT["one cell", "Fig. 9"], t6=STATE_AT["10 cells", "Fig. 6"], t8=STATE_AT["10 cells", "Fig. 8"], t9=STATE_AT["10 cells", "Fig. 9"])

# %% [markdown]
# ### 6. What moves the result, with the printed constants
#
# The channel in the step case, one constant changed at a time by the same factor of 2 (the paper's constants otherwise).

# %%
SENS = {("printed constants", 1.0): ({}, 1.0)}
for name, change in (("gas velocity", None), ("rate constant of reaction 3", lambda f: {"f3": f}), ("washcoat diffusivity", lambda f: {"a": 10e-9 * f}),
                     ("oxygen store", lambda f: {"capacity": f}), ("Sherwood number of the film", lambda f: {"sh": 3.2 * f}),
                     ("rate constant of reaction 1", lambda f: {"f1": f}), ("rate constant of reaction 2", lambda f: {"f2": f})):
    for factor in (0.5, 2.0):
        SENS[name, factor] = ({} if change is None else change(factor), factor if change is None else 1.0)
SENS["gas velocity", 1.1] = ({}, 1.1)
S5 = M.step_response([replace(M.PRINTED, **c) for c, _ in SENS.values()], 40, 0.2, u=[1.2 * u for _, u in SENS.values()], t_end=40.0)
AT = {name: (M.state_at_slip(S5, i, 0.01)[1], *M.state_at_slip(S5, i, 0.02)) for i, name in enumerate(SENS)}
SENS_NAMES = list(dict.fromkeys(n for n, _ in SENS))[1:]


def reach(name, factors=(0.5, 2.0)):
    """Range of the mean oxidation state at 1 % slip for a constant halved and doubled."""
    return abs(AT[name, factors[0]][0] - AT[name, factors[1]][0])


table(["changed", "time to 2 %, s: halved", "doubled", "oxidation state at 2 %: halved", "doubled", "at 1 %: halved", "doubled"],
      [["nothing", f"{AT['printed constants', 1.0][1]:.1f}", "", f"{AT['printed constants', 1.0][2]:.2f}", "", f"{AT['printed constants', 1.0][0]:.2f}", ""]]
      + [[n, f"{AT[n, 0.5][1]:.1f}", f"{AT[n, 2.0][1]:.1f}", f"{AT[n, 0.5][2]:.2f}", f"{AT[n, 2.0][2]:.2f}", f"{AT[n, 0.5][0]:.2f}", f"{AT[n, 2.0][0]:.2f}"] for n in SENS_NAMES])
say("The time follows the velocity and the store. The oxidation state at the limit follows the velocity most, then the reduction rate of the ceria and the washcoat diffusivity; the size of the store hardly moves it. These are changes in the model, "
    "at one feed and one temperature.")
lap("step case and sensitivity")

# %% [markdown]
# ## Validation
#
# Four checks beside the table of check values: the order of the grid, the linear limit in closed form, the oxygen balance, and the headline times by a
# second integrator.

# %%
def ladder_t1(case=0, ns=(20, 40, 80, 160)):
    """Grid study of the time to 1 % slip at 800 K held (self-convergence: orders from three grids)."""
    return observed_orders(lambda n: step_value(n, 0.1, case)["t1pct"], ns)


GRID = ladder_t1()
LINEAR = observed_orders(M.linear_ratio, (20, 40, 80, 160))
CHECK_ROW = load_data("check_values.csv", page=PAGE).set_index("name").value
T1_PATH = CHECK_ROW["T_full_channel_t1pct"]
CLOSURE = max(abs(M.oxygen_closure(STEP[80, 0.1], STEP_CASES[i], 1.2, i)) for i in range(3))
table(["grid cells", "time to 1 % slip, s (800 K held, time step 0.1 s)", "-ln(slip) over the transfer units, linear limit (exact: 1)"],
      [[str(n), f"{a:.4f}", f"{b:.5f}"] for n, a, b in zip((20, 40, 80, 160), GRID["values"], LINEAR["values"])])
say("Orders from three successive grids: <<a:.2f>> and <<b:.2f>> for the time, <<c:.2f>> and <<d:.2f>> for the linear limit. The time extrapolated in the cell size and in the time step is <<t:.3f>> s; the second program, which follows the gas along its path, gives <<r:.3f>> s. "
    "The oxygen balance of the step responses closes to below 1e-8 of the oxygen released (here <<e:.0e>>), as it should by construction.",
    a=GRID["orders"][0], b=GRID["orders"][1], c=LINEAR["orders"][0], d=LINEAR["orders"][1], t=LIMIT["T_full"]["t1pct"], r=T1_PATH, e=CLOSURE)

# %%
def radau_time(key, cells, change, limit=0.02):
    """Time to a slip limit of cells in series by SciPy's Radau, on the measured feed of a record."""
    r, x = REC[key], STEPS[key]
    k = replace(r.constants, **change)
    lean = tuple(v[:250].mean() for v in (r.feed_A, r.feed_O, r.T_in))
    start = [lean[0], lean[1], lean[0] / 2, lean[1] / 2, 0.999, lean[2], lean[2]]
    warm = M.cells_by_radau(k, r.u, cells, lean, start, (0.0, 1500.0), (1e-7, 1e-12))
    end = x + {"Fig. 6": 24.0, "Fig. 8": 9.0, "Fig. 9": 15.0}[key]
    sol = M.cells_by_radau(k, r.u, cells, lambda t: tuple(np.interp(t, r.t, v) for v in (r.feed_A, r.feed_O, r.T_in)),
                           warm.y[:, -1], (x - 5, end), (1e-5, 1e-9), max_step=0.1)
    t = r.t[(r.t > x - 4.9) & (r.t < end)]
    return M.slip_time(t, sol.sol(t)[7 * (cells - 1)], np.interp(t, r.t, r.feed_A), x, limit)


RADAU = {(c, key): radau_time(key, n, change) for c, n, change in (("10 cells", 10, {}), ("one cell, faster ceria", 1, FAST_CERIA)) for key in REC}
table(["time to 2 %, s"] + list(REC), [[f"{c}, {how}"] + [f"{v:.2f}" for v in vals] for c in ("10 cells", "one cell, faster ceria")
                                      for how, vals in (("pymrm, implicit Euler, 0.2 s", [time_to(c, key) for key in REC]), ("SciPy, Radau", [RADAU[c, key] for key in REC]))])


def radau_gap(label=None):
    """Largest difference between the two integrators; ``label`` puts another run in the place of the ten cells."""
    return max(abs(time_to(label if label and c == "10 cells" else c, key) - v) for (c, key), v in RADAU.items())


conv = M.Converter([M.PRINTED], [1.2], 6, minmod)
state = np.tile([0.012, 0.002, 0.006, 0.0008, 0.6, 760.0, 790.0], (1, 6, 1)) * (1 + 0.05 * np.sin(np.arange(42)).reshape(1, 6, 7)) / M.SCALE
feed = np.array([[*M.RICH, 745.0]])


def jacobian_error(eps_jac=1e-8):
    """Largest relative mismatch of the Newton matrix with central differences."""
    c = M.Converter([M.PRINTED], [1.2], 6, minmod, eps_jac=eps_jac)
    return check_jacobian(lambda y: c.residual(y, state, 0.2, feed), state)["max_rel_error"]


REPEATED = max(f / e for _, _, _, _, e, f, _ in COUNT)
assert REPEATED < 0.25, "too many repeated time steps"
say("The two integrators agree within <<g:.2f>> s. Both call the same `local_rates` for the seven balances, so this checks the time integration and not the transcription of the equations. The Newton matrix agrees with central differences to below 1e-4 (here <<j:.0e>>). Of the time steps, at most <<r:.1f>> % were repeated as half steps (the channel; for the cells in series <<c>> of <<n>>).",
    g=np.ceil(100 * radau_gap()) / 100, j=jacobian_error(), r=np.ceil(1000 * REPEATED) / 10,
    c=sum(f for n, _, _, _, _, f, _ in COUNT if n <= 10), n=sum(e for n, _, _, _, e, _, _ in COUNT if n <= 10))
lap("validation")

# %% [markdown]
# **Every number has a test that can fail.** The numbers of the message come from one function that reads the runs. The break table calls the same functions
# with a defect: another curve in the place of the named one, a constant changed in the run, another limit or another background. The limits of the bounds were set before the
# page was built, with the values of a planning study known.

# %%
def message_numbers(put=None, limit=0.02, back=None):
    """Numbers about the rich side. ``put`` swaps curves by name, ``limit`` is the slip limit, ``back`` the share of the background."""
    L = (put or {}).get
    gas, paper, one, ten, chan, fast = (L(c, c) for c in ("measured gas", "paper's curve", "one cell", "10 cells", "channel", "one cell, faster ceria"))
    t = {(n, key): time_to(c, key, limit, back=back if n == "gas" else None) for n, c in
         (("gas", gas), ("paper", paper), ("one", one), ("ten", ten), ("fast", fast)) for key in STEPS}
    out = {f"t2_{n}_{key[-1]}": t[n, key] for n in ("gas", "ten", "fast") for key in REC}
    out["t2_gas_6_second"] = t["gas", "Fig. 6, second step"]
    out |= {f"window_t2_gas_{key[-1]}": t["gas", key] for key in REC}
    out["t2_paper_max"] = max(t["paper", key] for key in STEPS)
    out["t2_one_max"] = max(t["one", key] for key in REC)
    ratio = [t["ten", key] / t["gas", key] for key in REC]
    out["ten_over_gas_min"], out["ten_over_gas_max"] = min(ratio), max(ratio)
    drop = {key: fit_of(one, key) - min(fit_of(c, key) for c in (ten, fast)) for key in REC}
    out["fitness_loss"], out["window_fitness_loss"] = max(drop.values()), max(drop.values())
    out["channel_fitness_gap"] = max(abs(fit_of(one, key) - fit_of(chan, key)) for key in REC)
    out["rise_gap"] = max(abs(time_to(one, key, MAIN_RISE) - time_to(chan, key, MAIN_RISE)) for key in REC)
    out["state_gap_fig6"] = float(np.max(np.abs(np.interp(RUN[chan, "Fig. 6"].t, RUN[one, "Fig. 6"].t, RUN[one, "Fig. 6"].theta) - RUN[chan, "Fig. 6"].theta))) if hasattr(RUN[one, "Fig. 6"], "theta") else np.nan
    short = {n: pulses(c, "Fig. 6", back=back if n == "gas" else None)[1:] for n, c in (("gas", gas), ("paper", paper), ("one", one), ("chan", chan))}
    out |= {"pulse_gas_max": max(abs(short["gas"])), "pulse_paper_min": min(short["paper"]), "pulse_one_min": min(short["one"]), "pulse_channel_max": max(short["chan"])}
    out |= {"early_gas_max": max(early_slip(gas, key, back) for key in REC), "early_one_min": min(early_slip(one, key) for key in REC),
            "early_channel_max": max(early_slip(chan, key) for key in REC)}
    rich = further("A", chan, one)
    return out | {"rich_nearer": int(sum(rich < -TIE)), "rich_further": int(sum(rich > TIE))}


def five_percent(put=None, limit=0.05):
    """The paper's curve and the measured gas of the fresh catalyst at 5 %."""
    c, g = ((put or {}).get(n, n) for n in ("paper's curve", "measured gas"))
    v, w = ([time_to(n, key, limit) for key in ("Fig. 6", "Fig. 6, second step")] for n in (c, g))
    return {"t5_paper_6": v[0], "t5_paper_6_second": v[1], "t5_gas_6": w[0], "t5_gas_6_second": w[1]}


def extra_numbers(put=None, limit=0.02, back=None, rise_at=MAIN_RISE):
    """Times of the channel, the single changes of the faster ceria, the main rise, and the oxidation state when the measured gas passes the limit."""
    L = (put or {}).get
    gas, paper, one, ten, chan = (L(c, c) for c in ("measured gas", "paper's curve", "one cell", "10 cells", "channel"))
    t = {key: time_to(gas, key, limit, back=back) for key in STEPS}
    out = {f"t2_chan_{key[-1]}": time_to(chan, key, limit) for key in REC}
    out["single_change_max"] = max(time_to(L(c, c), key, limit) for c in ALONE[:2] for key in REC)
    out["hundredfold_ratio_min"] = min(time_to(L(ALONE[2], ALONE[2]), key, limit) / t[key] for key in REC)
    rise = {(n, key): time_to(c, key, rise_at, back=back if n == "gas" else None) for n, c in (("gas", gas), ("paper", paper)) for key in REC}
    out |= {f"rise_{n}_{key[-1]}": v for (n, key), v in rise.items()}
    out["rise_gap_paper_max"] = max(abs(rise["gas", key] - rise["paper", key]) for key in REC)
    out |= {f"state_{n}_{key[-1]}": float(np.interp(STEPS[key] + t[key], RUN[c, key].t, RUN[c, key].theta)) for n, c in (("one", one), ("ten", ten)) for key in REC}
    return out | {"state_fos_first": fos_of_paper("Fig. 6", t["Fig. 6"]), "state_fos_second": fos_of_paper("Fig. 6, second step", t["Fig. 6, second step"])}


def rule_numbers(u_scale=1.0):
    """Cells that the paper's rule asks for in Figs. 6 and 9."""
    return {"rule_cells_6": M.cells_by_paper_rule(700.0, REC["Fig. 6"].u * u_scale)[0], "rule_cells_9": M.cells_by_paper_rule(631.8, REC["Fig. 9"].u * u_scale)[0]}


def velocity_numbers(label="10 cells"):
    """Time to 2 % of a variant in Fig. 6 with 10 % less and more gas velocity (ten cells in the claims)."""
    return {"u_ten_minus_6": VELOCITY[label, -1, "Fig. 6"], "u_ten_plus_6": VELOCITY[label, 1, "Fig. 6"]}


def early_numbers(at_rise=False):
    """Share of the squared deviation of the reductant in the first seconds, and what it does to the fitness."""
    share, gain = early_share(at_rise)
    return {f"early_share_{key[-1]}": v for key, v in share.items()} | {"early_fitness_gain": max(gain.values())}


def lean_cells_numbers(put=None, limit=0.02):
    """Records in which three cells pass the oxidant later than the measured gas but nearer than one cell does."""
    L = (put or {}).get
    three, one = L("3 cells", "3 cells"), L("one cell", "one cell")
    g, a, b = ({key: time_to(c, key, limit, "O") for key in ("Fig. 6", "Fig. 9")} for c in (L("measured gas", "measured gas"), three, one))
    return {"three_nearer": sum(g[k] < a[k] and abs(a[k] - g[k]) < abs(b[k] - g[k]) for k in g)}


def lean_numbers(put=None, limit=0.05):
    """The lean side: the oxidant at 5 %."""
    L = (put or {}).get
    gas, names = L("measured gas", "measured gas"), [L(c, c) for c in VARIANTS]
    keys = ("Fig. 6", "Fig. 9")
    g = {key: time_to(gas, key, limit, "O") for key in keys}
    v = {(c, key): time_to(c, key, limit, "O") for c in names for key in keys}
    d = further("O", L("channel", "channel"))
    return {"t5_ox_gas_6": g["Fig. 6"], "t5_ox_gas_9": g["Fig. 9"], "t5_ox_min": min(v.values()), "t5_ox_max": max(v.values()),
            "ox_ratio_min": min(v[c, key] / g[key] for c, key in v), "lean_further": int(sum(d > TIE)), "lean_nearer": int(sum(d < -TIE))}


def fitness_numbers(basis="conversion", lag=LAG):
    """Fitness of the paper's curves, recomputed, against the printed values."""
    f = {key: fit_of("paper's curve", key, None, basis) for key in REC}
    return {f"fitness_paper_{key[-1]}": f[key] for key in REC} | {"fitness_print_gap": max(abs(f[key] - p) for key, p in zip(REC, (0.88, 0.89, 0.92))),
                                                                  "fitness_paper_8_lag": fit_of("paper's curve", "Fig. 8", lag, basis)}


def choice_numbers(limit=0.02, by=None, fit=None):
    """What a model chosen on one record does on the two others, for each record chosen on.

    The time to ``limit`` picks the variant of each record (``by`` forces one); the fitness picks another (``fit`` forces one).
    """
    err = {key: max(error_in_others(by or chosen(limit, key), key).values()) for key in REC}
    floor = min(v for key in REC for v in error_in_others(fit or by_fit(key), key).values())
    return {"chosen_by_time": by or chosen(limit), "transfer_time": err["Fig. 6"], "transfer_time_8": err["Fig. 8"], "transfer_worst": max(err.values()), "fitness_pick_min": floor}


def carbon_numbers(extra_lag=0.0):
    """The analyser lag from Fig. 3."""
    c = carbon_response(extra_lag)
    return {"carbon_lag": c["lag"], "carbon_rise": max(c["rise"]), "carbon_fall": max(c["fall"])}


def rebuild_numbers(label="one cell"):
    """Differences from the paper's curves against the limits of the planning study."""
    r = rebuild_rms(label)
    return {f"rms_{q}_{key[-1]}": r[key, q] for key in REC for q in "AO"} | {"rms_state": r["FOS"]}


def store_numbers(i=0):
    """Mean oxidation state at a slip limit in the step case."""
    return {"state_2pct_channel": AT[list(SENS)[i]][2], "state_1pct_channel": AT[list(SENS)[i]][0]}


SMALL = [n for n in SENS_NAMES if n not in ("gas velocity", "rate constant of reaction 3", "washcoat diffusivity")]
VALUES = (message_numbers() | extra_numbers() | rule_numbers() | velocity_numbers() | early_numbers() | lean_cells_numbers() | five_percent() | lean_numbers() | fitness_numbers() | choice_numbers() | carbon_numbers() | rebuild_numbers() | store_numbers()
          | {k: v for k, v in spikes().items() if k != "longest"} | pulse_time_numbers() | {"spread_2pct": treatment_spread(0.02), "transfer_fitness": 100 * max(abs(deviation(BY_FIT, key)) for key in ("Fig. 8", "Fig. 9")),
             "lag_effect": max(lag_time[c, key] - time_to(c, key) for c in ("paper's curve", "one cell", "10 cells", "one cell, faster ceria") for key in REC),
             "groups_gas": CLOSED["RO_over_Df_700"], "groups_washcoat": CLOSED["dc_over_Ds_700_M28"], "molar_mass": 1e3 * CLOSED["M_gas_from_142K"],
             "fold_gap": float(np.abs(GAPS[:, :2]).max()), "conversion_gap": float(np.abs(GAPS[:, 2]).max()), "u_hand_min": min(u_hand), "u_hand_max": max(u_hand), "u_hand_ratio": max(u_hand) / min(u_hand),
             "search_fitness_gain": SEARCH_SCORE[0] - PRINTED_SCORE[0], "search_slip_error": SEARCH_SCORE[1], "printed_slip_error": PRINTED_SCORE[1],
             "state_2pct_ten": STATE["10 cells"][1], "state_2pct_one": STATE["one cell"][1], "state_2pct_fast": STATE["one cell, faster ceria"][1], "state_1pct_limit": LIMIT["S"]["theta_at_1pct"], 
             "reach_velocity": reach("gas velocity"), "reach_k3": reach("rate constant of reaction 3"), "reach_washcoat": reach("washcoat diffusivity"), "reach_others": max(reach(n) for n in SMALL),
             "order_t1_min": min(GRID["orders"]), "order_t1_max": max(GRID["orders"]), "t1_gap": abs(LIMIT["T_full"]["t1pct"] / T1_PATH - 1),
             "order_linear_min": min(LINEAR["orders"]), "order_linear_max": max(LINEAR["orders"]), "linear_gap": abs(LINEAR["values"][-1] - 1), "oxygen_closure": CLOSURE,
             "radau_gap": radau_gap(), "jacobian": jacobian_error()})
SAY = "limit set in the planning study"
for name in ("t2_gas_6", "t2_gas_8", "t2_gas_9", "t2_gas_6_second", "t2_ten_6", "t2_ten_8", "t2_ten_9", "t2_fast_6", "t2_fast_8", "t2_fast_9", "t5_paper_6", "t5_paper_6_second",
             "t2_chan_6", "t2_chan_8", "t2_chan_9", "rise_gas_6", "rise_gas_8", "rise_gas_9", "rise_paper_6", "rise_paper_8", "rise_paper_9", "u_ten_minus_6", "u_ten_plus_6",
             "t5_gas_6", "t5_gas_6_second", "t5_ox_gas_6", "t5_ox_gas_9", "t5_ox_min", "t5_ox_max", "touch_8", "pulse_time_gas_min", "u_hand_min", "u_hand_max"):
    claims.value(name, VALUES[name], rtol=0.02, unit="m/s" if name.startswith("u_") else "s")
for name, rtol in (("lean_peak_8", 0.03), ("fitness_loss", 0.02), ("fitness_paper_6", 0.002), ("fitness_paper_8", 0.002), ("fitness_paper_9", 0.002), ("fitness_paper_8_lag", 0.002), ("transfer_time", 0.05), ("transfer_time_8", 0.05), ("transfer_worst", 0.05), ("transfer_fitness", 0.02),
                   ("state_one_6", 0.03), ("state_one_8", 0.03), ("state_one_9", 0.03), ("state_ten_6", 0.03), ("state_ten_8", 0.03), ("state_ten_9", 0.03), ("state_fos_first", 0.1), ("state_fos_second", 0.1),
                   ("early_share_6", 0.05), ("early_share_8", 0.05), ("early_share_9", 0.05),
                   ("carbon_lag", 0.05), ("carbon_rise", 0.05), ("carbon_fall", 0.05), ("search_fitness_gain", 0.1), ("search_slip_error", 0.03), ("printed_slip_error", 0.03),
                   ("state_2pct_channel", 0.02), ("state_2pct_ten", 0.02), ("state_2pct_fast", 0.05), ("reach_velocity", 0.03), ("reach_k3", 0.03), ("reach_washcoat", 0.03),
                   ("groups_gas", 1e-3), ("groups_washcoat", 1e-3), ("molar_mass", 1e-3)):
    claims.value(name, VALUES[name], rtol=rtol, unit="%" if name.startswith("transfer") else None)
for name in ("rich_nearer", "rich_further", "lean_further", "lean_nearer", "lean_spikes_8", "chosen_by_time", "rule_cells_6", "rule_cells_9", "three_nearer"):
    claims.exact(name, VALUES[name])
BOUND = {"window_t2_gas_6": (19, 22), "window_t2_gas_8": (5, 7), "window_t2_gas_9": (4, 6), "spread_2pct": (None, 1.0), "t2_paper_max": (None, 1.0), "t2_one_max": (None, 1.5), "pulse_time_paper_max": (None, 1.0), "pulse_time_one_max": (None, 1.5),
         "ten_over_gas_min": (0.45, None), "ten_over_gas_max": (None, 1.2), "window_fitness_loss": (None, 0.025), "channel_fitness_gap": (None, 0.02), "rise_gap": (None, 2.0), "state_gap_fig6": (None, 0.08),
         "pulse_gas_max": (None, 0.5), "pulse_paper_min": (3.0, None), "pulse_one_min": (3.0, None), "pulse_channel_max": (None, 0.05), "early_gas_max": (None, 1.0), "early_one_min": (3.0, None),
         "early_channel_max": (None, 1.2), "ox_ratio_min": (1.25, None), "fitness_print_gap": (None, 0.01), "lag_effect": (None, 1.0), "fold_gap": (None, 0.5), "conversion_gap": (None, 0.002),
         "u_hand_ratio": (None, 1.25), "rms_A_6": (None, 0.03), "rms_O_6": (None, 0.05), "rms_A_8": (None, 0.01), "rms_O_8": (None, 0.01), "rms_A_9": (None, 0.02), "rms_O_9": (None, 0.01), "rms_state": (None, 0.02),
         "state_1pct_limit": (0.26, 0.30), "state_1pct_channel": (0.26, 0.30), "state_2pct_one": (0.9, None), "reach_others": (None, 0.03), "order_t1_min": (1.4, 2.1), "order_t1_max": (1.4, 2.1), "t1_gap": (None, 1e-3), "order_linear_min": (1.7, 2.1),
         "order_linear_max": (1.7, 2.1), "rise_gap_paper_max": (None, 4.0), "single_change_max": (None, 2.5), "hundredfold_ratio_min": (0.5, None), "early_fitness_gain": (None, 0.0012),
         "fitness_pick_min": (95.0, None), "linear_gap": (None, 2e-3), "radau_gap": (None, 0.25), "jacobian": (None, 1e-4)}
for name, (lo, hi) in BOUND.items():
    basis = "theory" if name.startswith("order") else "tolerance" if name in ("t1_gap", "linear_gap", "radau_gap", "jacobian") else "chosen"
    claims.bound(name, VALUES[name], min=lo, max=hi, basis=basis, note=SAY)
claims.bound("oxygen_closure", CLOSURE, max=1e-8, basis="identity", note="implicit Euler conserves oxygen to the tolerance of Newton")

# %%
def slow_ceria():
    """The channel on the first long step of Fig. 6 with reaction 3 ten times slower."""
    runs, _ = run_variants({"defect": {"f3": 0.1}}, 40, minmod, {"Fig. 6": SLOW["Fig. 6"].until(STEPS["Fig. 6"] + 14)})
    RUN["defect", "Fig. 6"] = runs["defect", "Fig. 6"]
    return {"early_channel_max": early_slip("defect", "Fig. 6")}


def first_order_grid():
    up = {n: M.step_response([held], n, 0.1, upwind) for n in (20, 40, 80)}
    o = observed_orders(lambda n: M.store_table(up[n].t, up[n].A[0] / M.RICH[0], up[n].theta[0])["t1pct"], (20, 40, 80))
    lin = observed_orders(lambda n: M.linear_ratio(n, upwind), (20, 40, 80))
    return ({n: o["orders"][0] for n in ("order_t1_min", "order_t1_max")} | {n: lin["orders"][0] for n in ("order_linear_min", "order_linear_max")}
            | {"linear_gap": abs(lin["values"][-1] - 1)})


def wrong_constants(**change):
    """Light-off curves and groups with a changed constant."""
    k = replace(M.PRINTED, **change)
    g, c = fold_gaps(light_off_rows(k, tuple(DRAWN))), closed_rows(k)
    return {"fold_gap": float(np.abs(g[:, :2]).max()), "conversion_gap": float(np.abs(g[:, 2]).max()), "groups_washcoat": c["dc_over_Ds_700_M28"]}


def wrong_hand():
    u = hand_velocities(1.0)
    return {"u_hand_min": min(u), "u_hand_max": max(u), "u_hand_ratio": max(u) / min(u)}


def slower_step_case():
    """The step case with half the rate constant of reaction 3."""
    ten = M.step_response([replace(M.PRINTED, f3=0.5)], 10, 0.1, upwind, t_end=26.0)
    i = list(SENS).index(("rate constant of reaction 3", 0.5))
    return store_numbers(i) | {"state_1pct_limit": AT[list(SENS)[i]][0], "state_2pct_ten": M.state_at_slip(ten, 0)[1]}


SWAP_ONE = {"10 cells": "one cell", "one cell, faster ceria": "one cell"}
LOW = {c: "0.7 of the store" for c in VARIANTS}
ALL3 = {c: "3 cells" for c in ("one cell", "10 cells", "channel")}
ROWS = [
    ("the paper's curve in the place of the measured gas", lambda: message_numbers({"measured gas": "paper's curve"}) | extra_numbers({"measured gas": "paper's curve"}) | five_percent({"measured gas": "one cell"}) | lean_numbers({"measured gas": "paper's curve"})
     | {"pulse_time_gas_min": pulse_time_numbers({"measured gas": "paper's curve"})["pulse_time_gas_min"]}),
    ("one cell in the place of ten cells and of faster ceria", lambda: message_numbers(SWAP_ONE) | extra_numbers(SWAP_ONE)),
    ("three cells in the place of the paper's curve and of one cell, short pulses of Fig. 8",
     lambda: {k: v for k, v in pulse_time_numbers({"paper's curve": "3 cells", "one cell": "3 cells"}, [p for p in SHORT_PULSES if p[0] == "Fig. 8"]).items() if k != "pulse_time_gas_min"}),
    ("three cells in the place of one cell, ten cells and the channel", lambda: message_numbers(ALL3) | extra_numbers(ALL3)),
    ("faster ceria in the place of the printed cell", lambda: message_numbers({"one cell": "one cell, faster ceria"}) | extra_numbers({"one cell": "one cell, faster ceria"})),
    ("faster ceria in the place of ten cells", lambda: {"ten_over_gas_max": message_numbers({"10 cells": "one cell, faster ceria"})["ten_over_gas_max"]}),
    ("measured gas in the place of the paper's curve", lambda: message_numbers({"paper's curve": "measured gas"}) | extra_numbers({"paper's curve": "measured gas"})),
    ("limit of 5 % in the place of 2 %", lambda: message_numbers(limit=0.05) | extra_numbers(limit=0.05) | {"spread_2pct": treatment_spread(0.01)}),
    ("limit of 2 % in the place of 5 %", lambda: five_percent(limit=0.02) | lean_numbers(limit=0.10)),
    ("a spike has to last 0.5 s and pass 5 % to count", lambda: {k: v for k, v in spikes(0.05, hold=0.5).items() if k != "lean_peak_8"}),
    ("measured gas of Fig. 8 read without its background in the lean gas", lambda: {"lean_peak_8": spikes(back=0.0)["lean_peak_8"]}),
    ("background left in the measured gas", lambda: message_numbers(back=0.0) | extra_numbers(back=0.0)),
    ("Eq. 8 without its 2", lambda: message_numbers({c: "Eq. 8 without its 2" for c in ("10 cells", "one cell, faster ceria")}) | {k: v for k, v in message_numbers({"one cell": "Eq. 8 without its 2"}).items() if k in ("channel_fitness_gap", "rise_gap", "state_gap_fig6")}
     | rebuild_numbers("Eq. 8 without its 2") | {"oxygen_closure": max(abs(M.oxygen_closure(STEP[80, 0.1], replace(STEP_CASES[i], capacity=0.5), 1.2, i)) for i in range(3))}),
    ("both changes in the place of each single change", lambda: extra_numbers({ALONE[0]: "one cell, faster ceria", ALONE[1]: "one cell, faster ceria"})),
    ("sensitivity: the factor of ten in the place of the hundredfold reduction", lambda: extra_numbers({ALONE[2]: ALONE[0]})),
    ("the 2 % point in the place of the main rise", lambda: extra_numbers(rise_at=0.02)),
    ("faster ceria in the place of ten cells, velocity runs", lambda: velocity_numbers("one cell, faster ceria")),
    ("the rule of the paper at a gas velocity 20 % too high", lambda: rule_numbers(1.2)),
    ("the first seconds moved to the main rise", lambda: early_numbers(True)),
    ("one cell in the place of three cells on the lean side", lambda: lean_cells_numbers({"3 cells": "one cell"})),
    ("0.7 of the store in every variant", lambda: lean_numbers(LOW)),
    ("reaction 3 ten times slower in the channel", slow_ceria),
    ("fitness from mole fractions", lambda: fitness_numbers("mole fraction")),
    ("model chosen on the 35 % point", lambda: choice_numbers(MAIN_RISE)),
    ("faster ceria counted as the choice of the fitness", lambda: {"transfer_fitness": choice_numbers(by="one cell, faster ceria")["transfer_time"], "fitness_pick_min": choice_numbers(fit="one cell, faster ceria")["fitness_pick_min"]}),
    ("0.7 s more lag in the exit signal of Fig. 3", lambda: carbon_numbers(0.7)),
    ("analyser lag of 3 s", lambda: {"lag_effect": max(time_to(c, key, lag=3.0) - time_to(c, key) for c in ("paper's curve", "one cell", "10 cells") for key in REC)} | fitness_numbers(lag=3.0)),
    ("molar mass of the gas 28.8", lambda: wrong_constants(M_gas=0.0288)),
    ("washcoat without tortuosity", lambda: wrong_constants(tau=1.0)),
    ("molar mass of the oxidant for the reductant", lambda: {"t1_gap": abs(LIMIT["M_A 32"]["t1pct"] / T1_PATH - 1), "groups_washcoat": closed_rows(replace(M.PRINTED, M_A=32.0))["dc_over_Ds_700_M28"]}),
    ("adiabatic rise of 150 C, hydraulic radius 5 % larger", lambda: {"molar_mass": 1e3 * M.PRINTED.H1 * 0.015 / (150.0 * M.PRINTED.cp_f), "groups_gas": closed_rows(replace(M.PRINTED, R_om=1.05 * M.PRINTED.R_om))["RO_over_Df_700"]}),
    ("one oxygen molecule per reductant in the balance by hand", wrong_hand),
    ("printed constants in the place of the fitted ones", lambda: dict(zip(("search_fitness_gain", "search_slip_error"), np.subtract(search_scores("one cell"), (PRINTED_SCORE[0], 0.0))))),
    ("fitted constants in the place of the printed ones", lambda: {"printed_slip_error": SEARCH_SCORE[1]}),
    ("rate constant of reaction 3 halved in the step case", slower_step_case),
    ("another variant in the step case", lambda: {"state_2pct_one": STATE["10 cells"][1], "state_2pct_fast": STATE["channel"][1]}),
    ("constants doubled only, not halved", lambda: {f"reach_{short}": abs(AT[name, 2.0][0] - AT["printed constants", 1.0][0])
                                                    for short, name in (("velocity", "gas velocity"), ("k3", "rate constant of reaction 3"), ("washcoat", "washcoat diffusivity"))}),
    ("washcoat diffusivity counted with the small effects", lambda: {"reach_others": reach("washcoat diffusivity")}),
    ("first-order limiter on the grid", first_order_grid),
    ("five cells marched, ten integrated by Radau", lambda: {"radau_gap": radau_gap("5 cells")}),
    ("NumJac with a perturbation of 0.1", lambda: {"jacobian": jacobian_error(0.1)}),
]
claims.define_rows([label for label, _ in ROWS])
BROKEN = {}
for label, numbers in ROWS:
    BROKEN[label] = [(n, v) for n, v in numbers().items() if n in claims.metrics and claims.breaks(label, n, v)]
table(["defect", "claims that fail", "examples: claim, value with the defect"],
      [[label, str(len(hit)), "; ".join(f"`{n}` {v}" if isinstance(v, (str, int)) else f"`{n}` {v:.3g}" for n, v in hit[:3])] for label, hit in BROKEN.items()])
missed = sorted(n for n in claims.metrics if not any(n == m for hit in BROKEN.values() for m, _ in hit))
print("claims without a failing row:", ", ".join(missed) or "none")
for literal, name in (("21", "t2_gas_6"), ("6", "t2_gas_8"), ("5", "t2_gas_9"), ("5", "t2_ten_9"), ("16", "u_ten_minus_6"), ("13", "u_ten_plus_6"), ("21.5", "rise_paper_6"), ("7.5", "rise_paper_8"),
                      ("13.1", "rise_paper_9"), ("25.0", "rise_gas_6"), ("8.7", "rise_gas_8"), ("11.3", "rise_gas_9"), ("14", "t2_ten_6"), ("3", "t2_ten_8"), ("19", "t2_fast_6"), ("5", "t2_fast_8"), ("0.02", "fitness_loss"), ("0.88", "fitness_paper_6"), ("0.89", "fitness_paper_8"),
                      ("13", "t5_paper_6_second"), ("15", "t5_paper_6"), ("21", "t5_gas_6_second"), ("22", "t5_gas_6"), ("4", "touch_8")):
    claims.says(literal, name)
lap("claims and break rows")

# %% [markdown]
# ## What pymrm adds
#
# `ConvFluxTVD`, `construct_div`, `NumJac` and `newton` carry one cell, a few cells and the channel in one code, with many variants side by side; going from
# mixed cells to the channel changes the limiter and the number of cells. The message does not need it: the paper's one cell is seven
# ordinary differential equations, and SciPy's Radau gives the same times (Validation).
#
# What the page adds to the paper is the time to a slip limit, read from the paper's measured and calculated curves; the runs with 3, 5 and 10 cells and with
# the channel; the rival with faster ceria; and the comparison of both scores. The averaged state, the cells in series and the rule for their
# number are the paper's. The paper announces a companion publication with spatial variations (p. 386); the page has not seen it.

# %% [markdown]
# ## Reuse
#
# **In practice.** If a model has to tell when the first reductant passes, read the time to the slip limit from measured steps at more than one gas flow and
# temperature, put them beside the times of the model, and choose between models on all of them; then look at the fitness, the main rise and the lean side, which can
# get worse. One record is not enough: the variant that is best at idle is off by up to 49 % at 30 mph. The variant that is nearest on all
# three records is still off by the percentages printed in Results, 4, so keep a margin of that size. A controller that acts on the oxidation state, as the paper proposes,
# needs that state checked as well (Results, 5). This holds for a warm converter whose slip limit is well above the scatter and the background of the analyser.
#
# Two functions in `model.py` do this:
#
# - `predict(record, cells, constants, limit)` takes a feed record (`Record`: even time axis, mole fractions, K, m/s), the number of cells and the
#   constants, and returns the outlet, the mean oxidation state and the time to the slip limit;
# - `measured_time(t, outlet, feed, background_window, limit)` returns the time to the slip limit of a measured record (outlet and feed in the same unit), and its background. It stops
#   with "a negative mole fraction" when the signal has been shifted or has noise below zero, so give it the record with its background still in it.
#
# Both are run here on a feed that is not in the paper: activity 0.7, 700 K, 0.9 m/s, a step from lean to rich gas after 25 s. The "measured" record is made
# from a calculated one: five cells, seen through an analyser lag of 0.7 s, with a background of 100 ppm and noise of 10 ppm added.

# %%
t_new = np.arange(0.0, 60.01, 0.2)
rich = np.clip((t_new - 25.0) / 0.4, 0.0, 1.0)                      # the step takes 0.4 s
NEW = M.Record("new feed", t_new, 0.0070 + 0.0170 * rich, 0.0150 - 0.0120 * rich, 700.0, 0.9, M.Constants(a_c=0.7))
new_runs = {n: M.predict(NEW, n) for n in (1, 3, 5, 10)}
x_new = M.feed_steps(NEW.t, NEW.feed_A)[0][0]


def new_radau(cells=10):
    """The same record by SciPy's Radau."""
    def feed(t):
        return tuple(np.interp(t, NEW.t, v) for v in (NEW.feed_A, NEW.feed_O, NEW.T_in))
    start = [0.007, 0.015, 0.0035, 0.0075, 0.999, 700.0, 700.0]
    warm = M.cells_by_radau(NEW.constants, NEW.u, cells, (0.007, 0.015, 700.0), start, (0.0, 1500.0), (1e-7, 1e-12))
    sol = M.cells_by_radau(NEW.constants, NEW.u, cells, feed, warm.y[:, -1], (20.0, 60.0), (1e-6, 1e-10), max_step=0.2)
    t = np.arange(20.2, 59.9, 0.1)
    return M.slip_time(t, sol.sol(t)[7 * (cells - 1)], np.interp(t, NEW.t, NEW.feed_A), x_new)


def made_up_gas(background=1e-4, lag=LAG):
    """A calculated outlet as an analyser would show it."""
    noise = 1e-5 * np.random.default_rng(1).standard_normal(len(NEW.t))
    return np.maximum(M.analyser(new_runs[5].A, 0.2, lag) + background + noise, 0.0)


seen_time, seen_back = M.measured_time(NEW.t, made_up_gas(), NEW.feed_A, (5, 23))
NEW_RADAU = new_radau()
table(["cells", "time to 2 % slip, s", "mean oxidation state then"],
      [[str(n), f"{o.slip_time:.1f}", f"{np.interp(x_new + o.slip_time, o.t, o.theta):.2f}"] for n, o in new_runs.items()])
say("SciPy's Radau gives <<r:.2f>> s for ten cells (here above <<p:.2f>> s). `measured_time` returns <<s:.2f>> s and a background of <<b:.0f>> ppm for the made-up record; "
    "the five cells without lag, noise and background give <<v:.2f>> s, so the lag adds about half a second and is not removed by the function.",
    r=NEW_RADAU, p=new_runs[10].slip_time, s=seen_time, b=1e6 * seen_back, v=new_runs[5].slip_time)
claims.bound("reuse_radau_gap", abs(new_runs[10].slip_time - NEW_RADAU), max=0.15, basis="tolerance", note="two integrators on a feed record that is not in the paper")
claims.bound("reuse_background_ppm", 1e6 * seen_back, min=95.0, max=105.0, basis="tolerance", note="100 ppm put in, noise of 10 ppm")
claims.bound("reuse_measured_gap", abs(seen_time - new_runs[5].slip_time), max=0.8, basis="chosen", note="the analyser lag of 0.7 s stays in the measured time")
REUSE_ROWS = [("reuse: five cells marched, ten by Radau", lambda: {"reuse_radau_gap": abs(new_runs[5].slip_time - NEW_RADAU)}),
              ("reuse: background of 200 ppm", lambda: {"reuse_background_ppm": 1e6 * M.measured_time(NEW.t, made_up_gas(2e-4), NEW.feed_A, (5, 23))[1]}),
              ("reuse: analyser lag of 3 s", lambda: {"reuse_measured_gap": abs(M.measured_time(NEW.t, made_up_gas(lag=3.0), NEW.feed_A, (5, 23))[0] - new_runs[5].slip_time)})]
claims.define_rows([label for label, _ in REUSE_ROWS])
for label, numbers in REUSE_ROWS:
    for name, value in numbers().items():
        print(f"{label}: {name} = {value:.3g}, fails: {claims.breaks(label, name, value)}")

# %%
# wrong inputs stop, inputs outside the paper's runs warn
def answer(call):
    """What a call says: its error, or its warnings."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            call()
        except ValueError as err:
            return f"stops: {err}"
    return "warns: " + "; ".join(str(w.message) for w in seen) if seen else "runs"


def changed(**kw):
    """The new record with some fields changed."""
    return replace(NEW, **kw)


for what, call in (("negative gas velocity", lambda: changed(u=-0.9)), ("feed in ppm instead of mole fractions", lambda: changed(feed_A=1e6 * NEW.feed_A)),
                   ("temperature in °C", lambda: changed(T_in=20.0)), ("no rich step", lambda: M.predict(changed(feed_A=0.007))), ("slip limit of 2 instead of 0.02", lambda: M.predict(NEW, limit=2.0)),
                   ("no cells", lambda: M.predict(NEW, 0)), ("negative store", lambda: M.Constants(tosc=-200.0)), ("negative background", lambda: M.slip_time(NEW.t, new_runs[5].A, NEW.feed_A, x_new, background=-1e-4)),
                   ("5 m/s", lambda: M.predict(changed(u=5.0), 3)), ("a rich pulse of 4 s", lambda: M.predict(changed(feed_A=np.where(NEW.t < 29, NEW.feed_A, 0.007), feed_O=np.where(NEW.t < 29, NEW.feed_O, 0.015)), 3)),
                   ("limit of 0.05 %, below the noise", lambda: M.measured_time(NEW.t, made_up_gas(), NEW.feed_A, (5, 23), 0.0005))):
    print(f"{what}: {answer(call)}")
lap("reuse")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %%
say("**A smaller store.** With 0.7 of the printed store one cell passes 5 % of the oxidant after <<a6:.1f>> s in Fig. 6 and <<a9:.1f>> s in Fig. 9 (printed store <<b6:.1f>> and <<b9:.1f>> s, measured <<c6:.1f>> and <<c9:.1f>> s) "
    "and 2 % of the reductant after <<r6:.1f>>, <<r8:.1f>> and <<r9:.1f>> s in Figs. 6, 8 and 9 (printed store <<s6:.1f>>, <<s8:.1f>> and <<s9:.1f>> s). The main rise (35 %) then comes after "
    "<<m6:.1f>>, <<m8:.1f>> and <<m9:.1f>> s (measured <<k6:.1f>>, <<k8:.1f>> and <<k9:.1f>> s), so a smaller store brings the lean side nearer and the main rise further away.",
    **{f"m{k[-1]}": time_to("0.7 of the store", k, MAIN_RISE) for k in REC}, **{f"k{k[-1]}": TIME["measured gas", k, MAIN_RISE] for k in REC},
    **{f"{n}{k[-1]}": v for n, c, side, q in (("a", "0.7 of the store", "O", 0.05), ("b", "one cell", "O", 0.05), ("c", "measured gas", "O", 0.05)) for k in ("Fig. 6", "Fig. 9") for v in [time_to(c, k, q, side)]},
    **{f"{n}{k[-1]}": time_to(c, k) for n, c in (("r", "0.7 of the store"), ("s", "one cell")) for k in REC})


# %% [markdown]
# **What to change for another converter.** `Constants` holds the geometry, the washcoat and the rate constants; `a_c` scales the store and the three rates together, as in the paper, and `capacity`
# the store alone. The paper's rule for the number of cells is `cells_by_paper_rule`; on
# this page ten cells already hold the reductant back for seconds, and the number that fits best depends on the record. Time steps of 0.2 s were used. `predict` starts from
# 1500 s on the mean feed of the first seconds of the record, so with a full store when these are lean: let the record begin where the store is full (after a long lean stretch), and give a
# later step with `t_step`. A record that is cut a few seconds before the step, after a rich period, gives a time that is too long, without a warning.
#
# **What the page does not know.** Another catalyst, a cold converter or a driving cycle, where velocity and temperature change together; hydrocarbons, CO, hydrogen
# and NOx one by one (the paper shows their sums and says that CO, hydrocarbons and hydrogen have a similar delay, p. 377); the oxidation of the ceria by CO$_2$ and steam, which the paper
# neglects because the concentrations of both vary little in its runs; it writes that the reaction occurs only above 800 K, with a large change of these concentrations and
# in the absence of other reductants (p. 377); and why
# the oxidant comes early on the lean side: the cause is not established (the numbers for a smaller store are printed above). The constants are the paper's,
# tuned on data at idle with one cell (p. 379), so the comparison of the variants favours the one cell in the fitness. The gas velocity is one constant value per run.
#
# **Related pages:** `I1.21` (an ammonia store in a catalyst that heats up), `I1.2` (light-off of a converter), `I1.3` (when a one-dimensional monolith model is enough), `A2.4` (tanks in
# series), `C2.13` (CO and propylene oxidation rates).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

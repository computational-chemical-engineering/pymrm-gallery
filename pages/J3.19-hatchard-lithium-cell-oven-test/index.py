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
# title: "Hatchard et al. (2001): a lithium-ion cell in an oven, and what sets the temperature at which it runs away"
# description: "The oven test of an 18650 lithium-ion cell rebuilt from the paper: the page removes the reactions one at a time, compares the cell with a uniform one, and gives the size of each effect on the oven temperature at which the cell runs away."
# categories: [sec:J, struct:S4, struct:S1, tier:T1, data:tier6]
# date: 2026-12-24
# ---
#
# # A lithium-ion cell in an oven: what sets the temperature at which it runs away
#
# **Catalog ID:** `J3.19` · **Structures:** `S4`, `S1` · **Tier:** T1
#
# A lithium-ion cell in a hot oven either warms to a little above the oven temperature or, when its reactions release
# heat faster than its surface loses it, runs away to a much higher temperature. Hatchard and co-workers (2001) predict
# that a small cylindrical cell runs away from an oven temperature of about 150 °C, set off by the accelerating reaction
# of its cathode (the positive electrode) with the electrolyte; this page recomputes that limit and measures what moves
# it. **The limit is set mainly by the cathode reaction and by the heat loss at the surface: without the cathode
# reaction the model cell never runs away in ovens of 120 to 300 °C, and 10 % in the cathode rate or in the heat
# transfer coefficient moves the limit by 1.3 to 1.5 K.** Of the two other reactions, that of the lithium stored in the
# graphite counts (removing it raises the limit by 2.4 to 4.9 K, 10 % of its heat moves it by less than 0.5 K); the
# decomposition of the film on the graphite hardly does (removing it moves the limit by less than 0.05 K: the printed
# amount is small and its heat comes early). The limit belongs to this model, which leaves out later reactions and
# venting, and is no safe temperature for a real cell.
#
# The ovens tried run from 120 to 300 °C, in steps of 20 K. Without the cathode reaction the cell gets at most 11 K hotter than the oven in each of them.
#
# The radial temperature profile of this cell moves the limit by only 0.1 to 0.2 K (Biot number 0.03), so one uniform temperature is enough to find it.
# Hatchard and co-workers call the predictions of their two models "very close", but report that the uniform one "predicted a safe cell in
# an oven up to 3 K warmer than the full detail model", and advise to check cases close to runaway with the full model (p. A758). With the
# same contents in both cells we do not find such a difference from the profile. The paper does not say whether its two models had the
# same contents (its full model has a can in the outer ring), nor for which cell the 3 K holds. Cause not established.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.26.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.19-hatchard-lithium-cell-oven-test"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, compute_boundary_values, NumJac and the checks.
import contextlib
import io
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


def say(text):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(text))


def up(x, digits):
    """A bound, rounded outward (upward)."""
    return f"{np.ceil(x * 10**digits) / 10**digits:.{digits}f}"


# %% [markdown]
# ## Background
#
# An "18650" is the common cylindrical lithium-ion cell, 18 mm in diameter and 65 mm long. Wound inside its steel can lies the
# "jelly roll": a graphite sheet (the anode, which holds lithium between its carbon layers when charged, called *intercalated
# lithium*), a sheet of lithium cobalt oxide LiCoO₂ (the cathode), a separator, and an organic electrolyte. When the cell gets hot three
# reactions with the electrolyte give off heat. They start one after the other; in a runaway the last two run at the same time:
#
# 1. the **SEI**, the thin film that covers the graphite (solid electrolyte interphase), decomposes, at around 100 °C;
# 2. the **intercalated lithium** reacts with the electrolyte and builds up a new film, which slows the reaction down;
# 3. the charged **cathode** reacts with the electrolyte. This reaction is autocatalytic: its product speeds it up, so it starts slowly.
#
# In an oven exposure test the cell is put in a hot oven and must not run away. The authors wanted to predict the outcome from
# calorimetry on a few grams of electrode material, without building the cells.
#
# For a chemical engineer this is a batch reactor in a hot surrounding. No reactant moves and nothing flows. The question
# is that of parametric sensitivity (`D2.2`, `D2.3`): at which surrounding temperature does the peak temperature jump, and
# what sets it? The paper also gives two versions of the model, one with a radial temperature profile and one with a
# uniform temperature, so the page also asks what the profile is worth.
#
# **How the authors judge their model.** They find the qualitative behaviour predicted "very well", and the runaway or no-runaway outcome
# "predicted accurately" (p. A758). They also say that it "can only predict the onset of thermal runaway (at the lowest temperatures) well": the
# later cathode reactions and the decomposition of the electrolyte are left out, so the measured cell reached about 700 °C and the
# model about 250 °C (p. A758). The safety vent of the real cell, which opens and cools it (p. A758), is not in the model; R2 sets the
# measured and the computed oven test at 150 °C side by side.

# %% [markdown]
# ## The published model
#
# **Heat balance (Eqs. 1 to 3, pp. A755 and A756, in the limit of thin rings).** With $T(r,t)$ in the cell and $T_W$ in the oven,
#
# $$\rho C\,\frac{\partial T}{\partial t} = \frac1r\frac{\partial}{\partial r}\left(r k\frac{\partial T}{\partial r}\right) + q,
#   \qquad \left.\frac{\partial T}{\partial r}\right|_{0} = 0, \qquad
#   \left. k\frac{\partial T}{\partial r}\right|_{R} = h\,(T_W - T_R).$$
#
# **Heat transfer (unnumbered, p. A760).** $h = h_c + 4\varepsilon\sigma T_W^3$, with the oven temperature in K: radiation is linear in $T_W - T$.
#
# **Reactions (Eqs. 4 to 9, p. A756).** $x_f$ is the reactive part of the SEI, $x_i$ the intercalated lithium, $z$ a measure of the film
# thickness, $\alpha$ the converted fraction of the cathode ($m = n = 1$, $p = 0$ in Eq. 8):
#
# $$\frac{dx_f}{dt} = -A_1x_f e^{-E_1/k_BT}, \quad
#   \frac{dx_i}{dt} = -A_2x_i e^{-z/z_0}e^{-E_2/k_BT} = -\frac{dz}{dt}, \quad
#   \frac{d\alpha}{dt} = A_3\alpha(1-\alpha)e^{-E_3/k_BT}.$$
#
# **Heat source.** $qV = m_C\left(-H_1\,dx_f/dt - H_2\,dx_i/dt\right) + m_{LCO}H_3\,d\alpha/dt$. The rates contain no variable of another
# reaction: Eqs. 6 and 7 do not contain $x_f$. So in this model the reactions act on each other through the temperature only, and removing the heat
# of a reaction is the same as removing the reaction. A real electrode that loses its SEI could react faster; the model
# cannot show that.
#
# **Uniform cell.** One temperature, $\rho CV\,dT/dt = hA\,(T_W - T) + qV$. The paper names such a model (p. A758) but prints no equation for it.
#
# | symbol | code (`model.Cell`) | | symbol | code |
# |---|---|---|---|---|
# | $A_1, A_2, A_3$ | `A1, A2, A3` | | $h_c, \varepsilon$ | `hc, eps` |
# | $E_1, E_2, E_3$ | `E1, E2, E3` | | $R, L$ | `R, L` |
# | $H_1, H_2, H_3$ | `H1, H2, H3` | | $\rho, C, k$ | `rho, C, k` |
# | $x_f, x_i, z_0, \alpha$ at the start | `xf0, xi0, z0, a0` | | $m_C, m_{LCO}$ | `mc, mp` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed:** Table I (p. A757), Table II (p. A759, electrode masses for other radii), $h_c$ and the law for $h$ (p. A760), and the changes for
# other electrodes in the text (pp. A760 and A761).
#
# **We found no value for** (all seven pages read): the number of rings, the time step of the battery runs, the thickness of the can, a
# criterion for runaway, the content of the uniform model, the $h_c$ of the prismatic cells (the page uses that of the 18650 cell for Fig. 6), and the cell, chemistry or oven behind the 3 K.
#
# **CHOSEN by the page**
#
# - **Critical oven temperature.** Neither paper prints a criterion, so four are used side by side: the oven temperature where the peak rises
#   *fastest* with the oven temperature (a second difference of step 0.1 K; `D2.3` divides this sensitivity by the temperature rise itself, which gives a lower
#   value, see R3), and those where the peak exceeds the oven by 20, 30 and 50 K. Two cells are always compared by the same definition. Of the four definitions only the overshoot of 20 K gives the outcomes that the paper states
#   (the high-area carbon apart; R2 counts them). By the steepest rise three cells that the paper calls runaway (1.2 cm at 145 °C, emissivity 0.20 at 140 °C, the printed cell at 150 °C) are still just
#   below the limit. The main numbers of the page nevertheless use the steepest rise; R2 says why it is kept.
# - **No can.** The paper takes half of its outer ring as can (p. A756) but prints no ring number. The can is left out and its possible effect is computed.
#   This is not the best fit to the drawn curves; see R2.
# - Reactants spread evenly over the cylinder; $z$ starts at $z_0$ (Table I has one value for both); 600 min horizon for every run;
#   changes of $\pm$10 % in $h$, in the cathode rate and in the heat of the intercalated lithium.
# - All thresholds of the verdicts. They were fixed before this page ran, but with the values of a planning calculation known.
#
# **Assumptions of the paper:** no axial heat flow (p. A755), constant properties, no venting, no later cathode reaction and no electrolyte decomposition (p. A758).
#
# **Misprints read as follows.** The unit "(min)" of the frequency factors is 1/min (R1 tests it). The first term of Eq. 2 has the wrong sign: Eq. 1 for
# the neighbouring ring carries the same flux with the same sign, so heat would not be conserved. Table II is headed "for Fig. 5" and holds the radii of Fig. 4. In Table 1 of Kim et al. (p. 477)
# "13508E5" and "1396E5" J/mol lack the decimal point.

# %%
CELL = M.Cell()                                    # Table I and p. A760, SI
KIM = replace(CELL, **M.KIM)                       # cathode constants of Kim et al. (2007), Table 1
HIGH = replace(CELL, **M.HIGH_AREA)                # high surface area carbon, p. A761
for name, unit in (("A1", "1/s"), ("A2", "1/s"), ("A3", "1/s"), ("E1", "eV"), ("E2", "eV"), ("E3", "eV"), ("H1", "J/g"), ("H2", "J/g"),
                   ("H3", "J/g"), ("xf0", "-"), ("xi0", "-"), ("z0", "-"), ("a0", "-"), ("mc", "g"), ("mp", "g"), ("R", "m"), ("L", "m"),
                   ("rho", "kg/m3"), ("C", "J/(kg K)"), ("k", "W/(m K)"), ("hc", "W/(m2 K)"), ("eps", "-")):
    print(f"{name:4s} {getattr(CELL, name):<10.5g} {unit}")
print(f"oven at 150 degC: h = {CELL.h(150 + M.K0):.3f} W/(m2 K), Bi = h (V/A)/k = {CELL.biot(150):.4f}")

# %% [markdown]
# The Biot number compares the resistance inside the cell with that at its surface. The paper defines it as $h\,(V/A)/k$ and prints 0.0179 for the battery (p. A758).
# The printed $h$ law gives the larger value above; cause not established. For its steel cylinder the same definition reproduces the printed 0.00402.

# %% [markdown]
# ## The data
#
# **All drawn points used here are the paper's own computed curves, not measurements** (tier 4 readings, digitised from the page scans; the sidecars
# give the errors). They show which reading of the equations redraws the paper. Of the measured cells of Fig. 2 (bottom) only the outcomes (R7)
# and our reading of the 150 °C curve (R2) are used: runaway in the 155 °C oven, none in the 150 °C oven up to the end of its record at about 100 min. Their curves are not scored: the safety vent opened and cooled the cells (p. A758), which the model
# leaves out. Fig. 1 (a steel cylinder) is not used. The check values come from an independent script.

# %%
FIG2TO5 = load_data("hatchard2001-figs2to5-peaks.csv", page=PAGE).to_dict("records")
FIG6TO10 = load_data("hatchard2001-figs6to10-peaks.csv", page=PAGE).to_dict("records")
DSC = load_data("hatchard2001-fig9-dsc-peaks.csv", page=PAGE).to_dict("records")
for f in ("hatchard2001-figs2to5-peaks.csv", "hatchard2001-figs6to10-peaks.csv", "hatchard2001-fig9-dsc-peaks.csv", "check_values.csv"):
    print(cite_data(load_meta(f, page=PAGE)))
print(len(FIG2TO5), len(FIG6TO10), len(DSC), "peaks")
# Our reading of the measured cell of Fig. 2 (bottom) in the 150 degC oven (solid curve), from the page image at 600 ppi: its highest point
MEAS150 = dict(T=166.0, T_err=1.0, t=66.0, t_err=1.0, T_low=160.0, T_end=163.0, t_end=100.0)
print(f"measured cell, 150 degC oven (our reading of Fig. 2 bottom): highest point {MEAS150['T']:.0f} +- {MEAS150['T_err']:.0f} degC at "
      f"{MEAS150['t']:.0f} +- {MEAS150['t_err']:.0f} min, no runaway up to the end of the record at about {MEAS150['t_end']:.0f} min")

# %% [markdown]
# ## PyMRM implementation
#
# `model.Resolved` holds five fields $(T, x_f, x_i, z, \alpha)$ on `(n, 5)`. Only $T$ conducts:
#
# - `construct_grad` with the boundary conditions $dT/dr = 0$ at the axis and $k\,dT/dr + hT = hT_W$ at the surface (outward normal);
# - `construct_div` with `nu=1` (cylinder), or `nu=0` for the prismatic cells of Fig. 6;
# - `NumJac((n, 5))` for the pointwise reactions; the conduction matrix is constant and assembled once;
# - `compute_boundary_values` for the surface and axis temperatures.
#
# The time stepping is `scipy` BDF with this Jacobian, and the peak is found as an event. A second difference in the oven temperature needs three ovens close
# together; the class marches them as one system. `model.uniform` is a separate scalar code (`scipy` `odeint`, the LSODA solver). A third code,
# `model.collocation`, solves the resolved cell by collocation in $(r/R)^2$ and is the reference for the grid study.
#
# Grid: 10 equal volumes for the scans (40 where the conductivity is lowered for a 3 K shift). Before any result, every row of the check table must agree within its tolerance.

# %%
_t = time.time()
print("Jacobian check:", {k: v for k, v in M.Resolved(CELL, 150.0, 6).check().items() if k == "ok"})
CV = M.check_rows()
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(CV, page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")
TIMES["check values"] = time.time() - _t

# %% [markdown]
# ## Results
#
# ### R1. The reactions alone
#
# Fig. 9 of the paper shows computed calorimeter (DSC) traces: the heat signal of the cathode reaction while the temperature rises at 5 or 1 K/min, for LiCoO₂
# and for a cathode with ten times the frequency factor. They test the kinetics without any heat transfer.

# %%
_t = time.time()
MIS = {"Table I, frequency factor in 1/min": M.dsc_misfit(DSC, CELL.A3, CELL.E3),
       "Table I, frequency factor in 1/s": M.dsc_misfit(DSC, CELL.A3 * 60, CELL.E3),
       "cathode constants of Kim et al.": M.dsc_misfit(DSC, KIM.A3, KIM.E3)}
print("computed minus drawn peak (DIGITISED model curves)   K                               W/g")
for nm, d in MIS.items():
    print(f"  {nm:40s} {np.array2string(d[:, 0], precision=2, floatmode='fixed'):32s} {np.array2string(d[:, 1], precision=3, floatmode='fixed')}")
B = {"c1_dT": np.abs(MIS["Table I, frequency factor in 1/min"][:, 0]).max(), "c1_dW": np.abs(MIS["Table I, frequency factor in 1/min"][:, 1]).max()}
say(f"The printed constants redraw the four peaks within {up(B['c1_dT'], 2)} K and {up(B['c1_dW'], 3)} W/g when \"(min)\" is read as 1/min. Read as 1/s the "
    f"peaks move by {-MIS['Table I, frequency factor in 1/s'][:, 0].max():.0f} K or more. The cathode constants that Kim et al. print miss the height by up to "
    f"{np.abs(MIS['cathode constants of Kim et al.'][:, 1]).max():.2f} W/g; they are not the ones behind this figure.")

# %% [markdown]
# ### R2. The drawn oven tests
#
# How far is the page's resolved cell from the curves that the paper drew? The measure is the change of oven temperature with which the model meets
# a drawn peak, once by its height and once by its time. For a flat first maximum the time says little and is not scored.

# %%
OFF = M.offsets(FIG2TO5)                                                    # (12, 2): height, time
print("oven temperature change (K) that meets the drawn peak: by height, by time      drawn peak (reading error)")
for r, (a, b) in zip(FIG2TO5, OFF):
    print(f"  Fig. {r['figure']:2s} {r['curve']:18s} {a:6.2f} {b:6.2f}      {r['peak_degC']:6.1f} ({r['err_degC']}) degC at {r['peak_time_min']:5.1f} ({r['err_min']}) min")
OFF2 = [M.oven_offset(r, timed=r["maximum"] == "highest" and r["variant"] != "standard") for r in FIG6TO10]
for r, (a, b) in zip(FIG6TO10, OFF2):
    print(f"  Fig. {r['figure']:<2d} {r['curve']:22s}{a:5.2f} " + (f"{b:6.2f}" if b == b else "     -")
          + f"      {r['peak_degC']:6.1f} ({r['err_degC']}) degC at {r['peak_time_min']:5.1f} ({r['err_min']}) min")
_o2, _i140 = np.array(OFF2), [r["curve"] for r in FIG6TO10].index("low area 140 degC")
_big = int(np.argmax(np.abs(_o2[:, 0])))
B.update(c2_height_max=np.abs(OFF[:8, 0]).max(), c2_time_max=np.abs(OFF[:8, 1]).max(), c2_figs6to10_max=np.abs(_o2[:, 0]).max(),
         c3_mean=OFF[8:, 0].mean(), c3_spread=np.ptp(OFF[8:, 0]), c3_same_cell_140=_o2[_i140, 0],
         c2_figs6to10_err=FIG6TO10[_big]["err_degC"] / M.slope(M.peak_of(M.curve_cell(FIG6TO10[_big])), float(FIG6TO10[_big]["oven_label_degC"])))
_warm = int(np.sum(_o2[:, 0] > 0))
say(f"Eight drawn curves of Figs. 2 to 4 are met in height with the oven {OFF[:8, 0].min():.2f} to {B['c2_height_max']:.2f} K warmer and in time with "
    f"{OFF[:8, 1].min():.2f} to {B['c2_time_max']:.2f} K. The {len(OFF2)} maxima of Figs. 6 to 8 and 10 need between {_o2[:, 0].min():.2f} and {_o2[:, 0].max():.2f} K by "
    f"height (largest: Fig. {FIG6TO10[_big]['figure']}, {FIG6TO10[_big]['curve'].replace('degC', '°C')}; the reading error of its peak is {B['c2_figs6to10_err']:.1f} K); {_warm} of the {len(OFF2)} have the same sign as the first eight. So there is "
    f"a small bias of one sign, larger than the effect of the radial profile below. Its cause is not established.\n\n"
    f"**Fig. 5 stands apart.** Four of its five curves (the fifth, emissivity 0.05, is not scored) need {OFF[8:, 0].min():.2f} to {OFF[8:, 0].max():.2f} K by height, and after burn-out the curve of "
    f"emissivity 0.20 settles at 141.6 °C (read from the figure) in an oven labelled 140 °C. The same cell at 140 °C in Fig. 8 needs {B['c3_same_cell_140']:.2f} K. The curves of Fig. 5 behave like an oven at "
    f"{140 + B['c3_mean']:.1f} °C; the paper does not say so.")
_f2 = next(r for r in FIG2TO5 if r["figure"] == "2" and r["oven_label_degC"] == 150)
say(f"**The 150 °C oven of Fig. 2.** The drawn model curve peaks at {_f2['peak_degC']:.0f} °C, which the paper counts as runaway (p. A761). The measured cell, in our reading of Fig. 2 "
    f"(bottom), peaked at about {MEAS150['T']:.0f} °C after {MEAS150['t']:.0f} min (± {MEAS150['T_err']:.0f} °C, ± {MEAS150['t_err']:.0f} min), "
    f"fell by about {MEAS150['T'] - MEAS150['T_low']:.0f} K and was rising again, at about {MEAS150['T_end']:.0f} °C, where its drawn record stops after about {MEAS150['t_end']:.0f} min: no runaway up to then. The safety vent of the real cell, "
    "which cools it (p. A758), is not in the model, and we found no separate discussion of this case in the paper. So the page cannot say that a cell without a vent would have passed that test.")
TIMES["drawn curves"] = time.time() - _t

# %%
# The outcomes that the paper states, beside the computed overshoot (peak minus oven, resolved cell, 40 volumes)
_t = time.time()
_v = {k: M.Cell(**v) for k, v in M.VARIANTS.items()}
OUT = [  # (paper, cell, oven, runaway according to the paper)
    ("Fig. 4, radius 1.1 cm", M.of_radius(1.1), 145, False), ("Fig. 4, radius 1.2 cm", M.of_radius(1.2), 145, True),
    ("p. A761, low-area carbon", CELL, 145, False), ("p. A761, low-area carbon", CELL, 150, True),
    ("Fig. 5, emissivity 0.40", M.Cell(eps=0.4), 140, False), ("Fig. 5, emissivity 0.20", M.Cell(eps=0.2), 140, True),
    ("Fig. 7, less reactive cathode", _v["A3 divided by 5"], 165, False), ("Fig. 7, less reactive cathode", _v["A3 divided by 5"], 175, True),
    ("Fig. 6, prismatic 3.6 mm", _v["thin prismatic"], 160, False), ("Fig. 6, prismatic 15 mm", _v["thick prismatic"], 140, False),
    ("Fig. 6, prismatic 15 mm", _v["thick prismatic"], 160, True), ("Fig. 10, more reactive cathode", _v["A3 times 10"], 140, True),
    ("Fig. 8, high-area carbon", HIGH, 130, False), ("Fig. 8, high-area carbon", HIGH, 140, True)]
_ov = []
for nm, c, Tw, run in OUT:
    _ov.append(M.peak_of(c, "resolved", n=40)(Tw) - Tw)
    print(f"  {nm:32s} oven {Tw} degC   overshoot {_ov[-1]:6.1f} K   paper: {'runaway' if run else 'no runaway'}")
_safe = [o for o, q in zip(_ov, OUT) if not q[3] and q[1] != HIGH]
B.update(out_safe_max=max(_safe), out_run_min=min(o for o, q in zip(_ov, OUT) if q[3]), out_high130=_ov[-2])
say(f"The computed overshoot orders these outcomes as the paper does, with one exception. Apart from the high-area carbon, the cells without runaway overshoot by "
    f"at most {up(B['out_safe_max'], 1)} K and those with runaway by at least {np.floor(10 * B['out_run_min']) / 10:.1f} K. The high-area carbon at 130 °C overshoots by "
    f"{B['out_high130']:.1f} K, from its large SEI heat, and the paper places its runaway at 140 °C (p. A761). \"Runaway\" has no sharp edge in this "
    "model, which is why the next section uses four definitions.")
_thin = next(r for r in FIG6TO10 if r["curve"] == "3.6 mm 160 degC")
B.update(fig6_thin_overshoot=_ov[8])
say(f"The paper prints that the thin prismatic cell \"overshoots by about 10°\" at the higher oven (p. A760). Its own Fig. 6 shows {_thin['peak_degC'] - _thin['oven_label_degC']:.0f} K and the model gives "
    f"{B['fig6_thin_overshoot']:.1f} K.")
_cells = {}
for _nm, _c, _Tw, _run in OUT:
    if _c != HIGH:
        _cells.setdefault(_c, []).append((_Tw, _run))
_three = {M.of_radius(1.2), M.Cell(eps=0.2), CELL}          # cells that the paper calls runaway at a stated oven temperature, and that the steepest rise puts below the limit


def judge(fh=1.0, subset=None):
    """Outcomes (high-area carbon apart) that each definition of the critical temperature gets wrong, and the critical temperatures (uniform cell)."""
    wrong, tc = np.zeros(4, int), {}
    for c0, outs in _cells.items():
        if subset is not None and c0 not in subset:
            continue
        T = M.four(replace(c0, fh=c0.fh * fh), near=float(np.mean([o for o, _ in outs])))
        tc[c0] = T
        for o, run in outs:
            wrong += (o >= T) != run
    return wrong, tc


JW, JT = judge()
B.update(def_wrong_20=JW[1], def_wrong_other_min=min(JW[0], JW[2], JW[3]))
_j12, _j02, _jp = JT[M.of_radius(1.2)], JT[M.Cell(eps=0.2)], JT[CELL]
say(f"**Which definition?** Judged by the critical oven temperature of the uniform cell, the number of the {sum(len(o) for o in _cells.values())} outcomes (high-area carbon apart) that a definition gets wrong is "
    f"{JW[0]} for the steepest rise, {JW[1]} for an overshoot of 20 K, {JW[2]} for 30 K and {JW[3]} for 50 K. By the steepest rise three cells that the paper calls runaway (1.2 cm at 145 °C, emissivity 0.20 "
    f"at 140 °C, the printed cell at 150 °C) are still just below the limit, at {_j12[0]:.2f}, {_j02[0]:.2f} and {_jp[0]:.2f} °C. The page uses the steepest rise for its main numbers all the same: it needs no "
    "chosen overshoot, and every difference on the page is taken under one definition, with the other three beside it in R4 where they exist.")
TIMES["outcomes"] = time.time() - _t

# %% [markdown]
# ### R3. The critical oven temperature

# %%
_t = time.time()
F_U = M.peak_of(CELL)
TU = M.four(CELL)
TR = np.array([M.critical_resolved(CELL, d) for d in M.DEFS])
D23 = M.steepest_relative(CELL)
E_LO, E_HI = M.critical(replace(CELL, E3=1.265)), M.critical(replace(CELL, E3=1.275))
print("definition:            steepest  20 K     30 K     50 K")
print("uniform cell, degC   ", np.round(TU, 2)); print("resolved cell, degC  ", np.round(TR, 2)); print("difference, K        ", np.round(TU - TR, 3))
B.update(tc_uniform=TU[0], tc_resolved=TR[0], tc_low=min(TU.min(), TR.min()), tc_high=max(TU.max(), TR.max()), tc_slope=M.slope(F_U, TU[0]),
         c12_width=TU[3] - TU[1], tc_E_rounding=(E_HI - E_LO) / 2, d23_gap=round(TU[0] - D23, 3))
say(f"At the steepest point ({B['tc_uniform']:.2f} °C for the uniform cell, {B['tc_resolved']:.2f} °C for the resolved one) the peak rises by {B['tc_slope']:.1f} K per K of oven "
    f"temperature. Over the four definitions and the two cells the critical oven temperature runs from {B['tc_low']:.1f} to {B['tc_high']:.1f} °C: runaway takes "
    f"{B['c12_width']:.1f} K of oven temperature to grow from an overshoot of 20 K to one of 50 K. The printed constants add their own margin: half a unit in the "
    f"last digit of the cathode activation energy (1.27 ± 0.005 eV) moves the critical oven temperature by {B['tc_E_rounding']:.1f} K. So \"about 150 °C\" is all that the printed "
    "numbers can carry. The *differences* below are computed at fixed constants and are much sharper.\n\n"
    f"`D2.3` normalises its sensitivity by the temperature rise itself. Taking the relative change of the rise per K of oven temperature, the critical oven temperature of the uniform cell is {D23:.2f} °C instead of {TU[0]:.2f} °C, {B['d23_gap']:.2f} K lower, "
    "more than the effect of the SEI or of the profile below, so one definition is kept throughout.")
TIMES["critical oven temperature"] = time.time() - _t

# %% [markdown]
# ### R4. What moves it
#
# Each change is made alone in the uniform cell and compared under the same four definitions; the radial profile is the resolved cell against the uniform one.

# %%
_t = time.time()
CHANGES = {
    "SEI heat removed": replace(CELL, H1=0.0),
    "intercalated lithium removed": replace(CELL, H2=0.0),
    "heat transfer -10 %": replace(CELL, fh=0.9),
    "heat transfer +10 %": replace(CELL, fh=1.1),
    "cathode rate -10 %": replace(CELL, A3=0.9 * CELL.A3),
    "cathode rate +10 %": replace(CELL, A3=1.1 * CELL.A3),
    "lithium heat -10 %": replace(CELL, H2=0.9 * CELL.H2),
    "lithium heat +10 %": replace(CELL, H2=1.1 * CELL.H2),
    "cathode constants of Kim et al.": KIM,
}
TC = {nm: M.four(c) for nm, c in CHANGES.items()}
TC["radial profile resolved"] = TR
_h = M.critical(HIGH, "steepest", 138.0), M.critical(HIGH, 50, 138.0)
TC["SEI heat x 8.3 (high-area carbon)"] = np.array([_h[0], np.nan, np.nan, _h[1]])
DT = {k: v - TU for k, v in TC.items()}
print("change of the critical oven temperature, K (the last digit depends on the machine)   steepest   20 K    30 K    50 K")
for k, v in DT.items():
    print(f"  {k:42s}(here " + "".join(f"{x:9.3f}" for x in v) + ")")
NOCAT = replace(CELL, H3=0.0)
OV_MAX, OV_AT, OV_X, OV_V = M.largest_overshoot(NOCAT, 120, 300)
print("cathode reaction removed: overshoot (K) for ovens of", OV_X.astype(int), "degC:", np.round(OV_V, 1))
SPENT = M.spent_time(CELL, 150)


def li_peaks(c):
    """Peak above the oven (K) of the uniform cell in a 155 degC oven, with the lithium reaction and without it."""
    return M.peak_of(c)(155) - 155, M.peak_of(replace(c, H2=0.0))(155) - 155


def late_sei(slower=100):
    """Effect of the SEI heat on the critical oven temperature (steepest) when the SEI reaction is `slower` times slower, K."""
    c = replace(CELL, A1=CELL.A1 / slower)
    return M.critical(c) - M.critical(replace(c, H1=0.0))


LATE = {f: -late_sei(f) for f in (3, 10, 30, 100, 300, 1000, 3000, 10000)}
LATE_AT = max(LATE, key=LATE.get)
LI155 = li_peaks(CELL)
SEI_X = {f: M.critical(replace(CELL, H1=f * CELL.H1)) - TU[0] for f in (2, 3, 5)}
A5 = _v["A3 divided by 5"]
SEI_A5 = M.four(replace(A5, H1=0.0), 174.0) - M.four(A5, 174.0)
HIGH_LOW = [M.critical(HIGH, d_, 105.0) for d_ in (20, 30)]
HIGH_NEAR = [M.critical(HIGH, "steepest", n_) for n_ in (120.0, 130.0)]
HIGH_EST = 100 * (1 - M.KB * (HIGH_NEAR[1] + M.K0)**2 / HIGH.E3 * np.log1p(HIGH.biot(HIGH_NEAR[1]) / 2) / M.shift(HIGH, "steepest", 138.0))
_g = DT["heat transfer -10 %"], DT["heat transfer +10 %"]
_hh = np.abs(np.concatenate(_g))
_li, _kim = DT["intercalated lithium removed"], DT["cathode constants of Kim et al."]
_cat = np.abs(np.concatenate([DT["cathode rate -10 %"], DT["cathode rate +10 %"]]))
_lit = np.abs(np.concatenate([DT["lithium heat -10 %"], DT["lithium heat +10 %"]]))
_ten = {n: np.abs(np.concatenate([M.four(replace(CELL, **{n: f * getattr(CELL, n)})) - TU for f in (0.9, 1.1)])) for n in ("H3", "C")}
B.update(cath10_min=_ten["H3"].min(), cath10_max=_ten["H3"].max(), cp10_min=_ten["C"].min(), cp10_max=_ten["C"].max(),
         kim_delay_155=M.uniform(KIM, 155).t - M.uniform(CELL, 155).t)
B.update(c13_sei_max=np.abs(DT["SEI heat removed"]).max(), c13_high=-DT["SEI heat x 8.3 (high-area carbon)"][0], c13_a5=np.abs(SEI_A5).max(), c13_late=max(LATE.values()), cat10_min=_cat.min(), cat10_max=_cat.max(), li10_max=_lit.max(),
         li_peak_155=LI155[0], noli_peak_155=LI155[1],
         sei_spent=SPENT, c14_li=_li[0], c14_li_min=_li.min(), c14_li_max=_li.max(), c15_overshoot=OV_MAX, c15_overshoot_value=OV_MAX,
         c16_kim_min=_kim.min(), c16_kim_max=_kim.max(), c17_h_down=-_g[0][0], c17_h_up=_g[1][0], c17_h_min=_hh.min(), c17_h_max=_hh.max(),
         peak_150=CV["resolved_150_surface_degC"], peak_time_150=CV["uniform_150_time_min"])
TIMES["changes"] = time.time() - _t

# %%
fig, ax = plt.subplots(figsize=(8.6, 5.4))
MARK = dict(zip(M.DEFS, "Dosv"))
TENS = ["lithium heat -10 %", "lithium heat +10 %", "heat transfer -10 %", "heat transfer +10 %", "cathode rate -10 %", "cathode rate +10 %"]
GONE = ["radial profile resolved", "SEI heat removed", "SEI heat x 8.3 (high-area carbon)", "cathode constants of Kim et al.", "intercalated lithium removed"]
ROWY = {k: y for y, k in enumerate(TENS)} | {k: len(TENS) + 1 + y for y, k in enumerate(GONE)}
ax.axvspan(TU.min(), TU.max(), color="0.85", zorder=0, label="printed cell, spread by definition")
for k, y in ROWY.items():
    for d, x in zip(M.DEFS, TC[k]):
        if np.isfinite(x):
            ax.plot(x, y, MARK[d], color="C0", ms=6, mfc="none" if d != "steepest" else "C0")
    v = DT[k][np.isfinite(DT[k])]
    ax.text(157.0, y, f"{v.min():+.2f} to {v.max():+.2f} K" if np.abs(v).max() < 10 else f"{v.min():+.1f} to {v.max():+.1f} K", va="center", fontsize=9)
y = len(TENS) + 1 + len(GONE)
ax.annotate("", (156.6, y), (141, y), arrowprops=dict(arrowstyle="->", color="C3", lw=2))
ax.text(141, y + 0.18, f"no runaway: at most {np.ceil(OV_MAX):.0f} K above any oven of 120 to 300 °C", color="C3", fontsize=9)
ax.axhline(len(TENS), color="0.5", lw=0.8, ls="--")
ax.text(133.3, len(TENS) - 0.45, "one input changed by 10 %", fontsize=8, style="italic", va="center")
ax.text(133.3, len(TENS) + 0.45, "a reaction removed or an input replaced", fontsize=8, style="italic", va="center")
for d in M.DEFS:
    ax.plot([], [], MARK[d], color="C0", mfc="none" if d != "steepest" else "C0", label="steepest rise of the peak" if d == "steepest" else f"peak {d} K above the oven")
ax.set(yticks=[*ROWY.values(), y], yticklabels=[*ROWY, "cathode reaction removed"], ylim=(-0.6, y + 0.7), xlim=(133.0, 162.5), xlabel="critical oven temperature, °C")
ax.legend(fontsize=8, loc="lower left")
ax.set_title("Cathode, heat loss and lithium count; the profile and the printed SEI hardly do", fontsize=10)
fig.tight_layout()
plt.show()

# %%
say("The rows above the dashed line remove a reaction or replace an input, the rows below it change one input by 10 %: compare rows within a group, not between the groups.\n\n"
    f"**Cathode.** Without its reaction the cell gets at most {up(B['c15_overshoot'], 1)} K hotter than the oven for every oven from 120 to 300 °C (largest near {OV_AT:.0f} °C). There is no runaway left to locate. "
    f"A change of 10 % in its rate moves the critical oven temperature by {B['cat10_min']:.2f} to {B['cat10_max']:.2f} K over the four definitions; 10 % of its heat moves it by {B['cath10_min']:.1f} to {B['cath10_max']:.1f} K, and 10 % in the heat capacity of the cell by {B['cp10_min']:.1f} to {B['cp10_max']:.1f} K.\n\n"
    f"**Heat loss.** A change of 10 % in $h$ moves the critical oven temperature by {B['c17_h_min']:.2f} to {B['c17_h_max']:.2f} K over the four definitions "
    f"({-B['c17_h_down']:.2f} and +{B['c17_h_up']:.2f} K at the steepest point).\n\n"
    f"**SEI.** Its heat moves the critical temperature by at most {up(B['c13_sei_max'], 3)} K over the four definitions, and by at most {up(B['c13_a5'], 3)} K with the paper's less reactive "
    f"cathode ($A_3/5$). It is small and it comes early. Early: in a 150 °C oven 99 % of it is spent after {B['sei_spent']:.1f} min, while the cell is still colder than the oven, and the peak comes at {B['peak_time_150']:.1f} min. "
    f"So this heat only warms the cell sooner, and most of that lead is gone when the cathode reaction accelerates. Small: with 2, 3 and 5 times the SEI heat the critical temperature changes by {SEI_X[2]:.2f}, {SEI_X[3]:.2f} and {SEI_X[5]:.2f} K, and with the "
    f"paper's high-area carbon (heat per gram × 5 and $x_f$ × 0.25/0.15, so 8.3 times the heat, released as early) it is {B['c13_high']:.1f} K lower by the steepest rise (`nan` in the table: by 20 and 30 K the early film heat already lifts the cell that far, in ovens of {HIGH_LOW[0]:.1f} and {HIGH_LOW[1]:.1f} °C, far below the jump of the peak). When the printed heat comes late instead "
    f"(the SEI reaction 3 to 10000 times slower) the critical temperature is lowered by at most {B['c13_late']:.2f} K (steepest rise; at a factor of {LATE_AT}). "
    "So amount and timing both count, and the result holds for this amount of SEI released this early, not for the SEI in general. The paper calls its heat \"a small temperature boost\", \"enough to accelerate the reaction of the "
    "intercalated lithium\" (p. A759); the page adds that the critical oven temperature hardly notices. Kim et al. write of their own run that this heat \"was mostly used to heat the cell\" (p. 483).\n\n"
    f"**Intercalated lithium.** Without it the critical temperature is {B['c14_li_min']:.1f} to {B['c14_li_max']:.1f} K higher, depending on the definition; 10 % of its heat moves it by at most {B['li10_max']:.2f} K. "
    "The authors name this reaction as a cause beside the cathode: it \"provides enough heat to overshoot the oven temperature and start the reactions at the cathode\", and the two \"reacting at the same "
    "time are responsible for the extreme temperatures reached in thermal runaway\" (p. A759). "
    f"The model agrees on the height of the peak: in a 155 °C oven the uniform cell gets {B['li_peak_155']:.1f} K hotter than the oven with this reaction and {B['noli_peak_155']:.1f} K without it. "
    f"The runaway itself does not need it: without it the cell still runs away, in an oven {B['c14_li_min']:.1f} to {B['c14_li_max']:.1f} K warmer.\n\n"
    f"**Constants of a later paper.** Kim et al. (2007, Table 1, p. 477) credit their cathode frequency factor to Hatchard et al., but it is 100 times the printed one, and it goes with a higher "
    f"activation energy without a reference. In Hatchard's cell their pair raises the critical temperature by {B['c16_kim_min']:.1f} to {B['c16_kim_max']:.1f} K. The two rates are equal at "
    f"{CV['T_equal_cathode_rates_degC']:.1f} °C; at 150 °C theirs is {100 * (1 - CV['k_ratio_Kim_Hatchard_150']):.0f} % slower.")

# %% [markdown]
# ### R5. What the radial profile is worth

# %%
_t = time.time()
RADII = sorted(M.TABLE2)
_near = {0.9: 150.4, 1.0: 149.0, 1.1: 147.6, 1.2: 146.5, 1.25: 145.9, 1.3: 145.4}
S30 = {q: M.shift(M.of_radius(q), 30, _near[q]) for q in RADII}
S13 = M.shift(M.of_radius(1.3), "steepest", 145.4)
S09 = TU - TR
print("uniform minus resolved, K")
print("  overshoot 30 K, radii of Table II:", "  ".join(f"{q:.2f} cm {s:.3f}" for q, s in S30.items()))
print(f"  steepest point: 0.90 cm {S09[0]:.3f}  1.30 cm {S13:.3f}")
_low, _high, LAM = M.h_sensitivity(CELL)
BI = CELL.biot(TU[0])
LOW_K = {k: (replace(CELL, k=k).biot(TU[0]), M.shift(replace(CELL, k=k))) for k in (1.7, 0.85, 0.5)}
print("  k, W/(m K)   Bi      computed   closed estimate, K")
for k, (b, s) in [(CELL.k, (BI, S09[0])), *LOW_K.items()]:
    print(f"  {k:6.2f}     {b:.3f}    {s:.3f}      {M.closed_shift(replace(CELL, k=k), TU[0], LAM):.3f}")
K1 = M.conductivity_for(TU[0] - 1, (0.5, 0.7), n=20)
K3 = {"surface": CV["k_for_3K_W_mK"], "mean": M.conductivity_for(TU[0] - 3, (0.15, 0.20), "mean", 20), "axis": M.conductivity_for(TU[0] - 3, (0.14, 0.19), "axis", 20)}
_all = list(S30.values()) + [S09[0], S13]
THICKC = M.Cell(**M.THICK)                       # the prismatic cell of 15 mm
_Tt = M.critical(THICKC, near=148.0)
SLAB = (M.closed_shift(THICKC, _Tt, M.h_sensitivity(THICKC, _Tt)[2]), M.shift(THICKC, near=148.0))
B.update(c10_slab=abs(SLAB[0] / SLAB[1] - 1), bi_150=CELL.biot(150), c8_shift_max=max(_all), c8_shift_min=min(_all), c9_min=S09.min(), c9_max=S09.max(), lam=LAM,
         c10_law=abs(M.closed_shift(CELL, TU[0], LAM) / S09[0] - 1), c10_law_low_k=round(M.closed_shift(replace(CELL, k=0.5), TU[0], LAM) / LOW_K[0.5][1] - 1, 4),
         c11_ratio_min=min(CELL.k / k for k in K3.values()), k1_biot=replace(CELL, k=K1).biot(TU[0] - 1))
TIMES["profile"] = time.time() - _t
_t = time.time()
RINGS = {(n, can): M.shift(CELL, n=n, wall="cell", can=can) for n in (5, 6, 10, 20) for can in (None, "conserved", "whole")}
B.update(c20_min=min(RINGS.values()), c20_max=max(RINGS.values()))
print("rings of Eqs. 1 to 3 (outer ring temperature in the wall flux) against a uniform cell of the same content, steepest point, K")
print("  rings   no can   half can, heat conserved   half can, heat density on the whole ring")
for n in (5, 6, 10, 20):
    print(f"  {n:3d}    {RINGS[n, None]:.3f}          {RINGS[n, 'conserved']:.3f}                     {RINGS[n, 'whole']:.3f}")
TIMES["rings"] = time.time() - _t

# %%
def misfit(ring=None):
    """Rms oven offset (K) of heights and times, Figs. 2 to 4, for the printed set or a can in the outer of `ring` rings."""
    off = []
    for r in FIG2TO5[:8]:
        c = M.curve_cell(r) if ring is None else M.ring_content(M.curve_cell(r), ring, "whole")
        off.append(M.oven_offset(r, dict(C=c.C, mc=c.mc, mp=c.mp, inner=True), route="uniform", lo=-3.0 if ring is None or ring >= 20 else -8.0))
    return M.rms(off)


_e = {n: CV[f"resolved_{n}_axis_minus_surface_K"] for n in (145, 150, 155)}
CAN6 = TU[0] - M.critical_resolved(CELL, n=6, wall="cell", can="whole")
CAN6C = TU[0] - M.critical_resolved(CELL, n=6, wall="cell", can="conserved")
RMS0 = misfit()
ENDS = M.critical(replace(CELL, ends=True), near=152.3) - TR[0]
_e13 = replace(M.of_radius(1.3), ends=True)
ENDS13 = M.critical(_e13, near=147.9) - M.critical_resolved(M.of_radius(1.3), near=145.4)
B.update(can6=CAN6, ends_09=ENDS, ends_13=ENDS13, can6_conserved=round(CAN6C, 3), c2_rms_can6=misfit(6))
say(f"The uniform cell survives an oven that is {B['c9_min']:.2f} to {B['c9_max']:.2f} K warmer than the resolved cell does, for the four definitions at 0.9 cm, and {B['c8_shift_min']:.2f} to "
    f"{B['c8_shift_max']:.2f} K over the radii of Table II. With the paper's own rings, 5 to 20 of them and with or without a can, the difference is {B['c20_min']:.2f} to "
    f"{B['c20_max']:.2f} K. The size follows from the Biot number. A uniform heat source puts the mean temperature $qR^2/8k$ above the surface, so the resistances add up to "
    f"$1/h + R/4k$ and the shift is $\\Lambda\\ln(1 + \\mathrm{{Bi}}/2)$, where $\\Lambda = dT_c/d\\ln h$ = {B['lam']:.1f} K comes from two runs of the uniform cell. That gives "
    f"{M.closed_shift(CELL, TU[0], LAM):.3f} K against {S09[0]:.3f} K. The axis is only {_e[150]:.1f} K hotter than the surface at the peak in a 150 °C oven, {_e[155]:.1f} K in a 155 °C oven.\n\n"
    f"**Beside the paper's \"up to 3 K\".** For a shift of 3 K from the profile alone the conductivity would have to be more than {np.floor(B['c11_ratio_min']):.0f} times smaller than printed, "
    f"whichever temperature (surface, mean, axis) is followed. Two other differences between a uniform and a full model could give a number of that size, and the paper does not allow us to tell: "
    f"a can in the outer of six rings with the heat density of the jelly roll on the whole ring lowers the critical temperature of the resolved cell by {B['can6']:.1f} K against a uniform cell without a can "
    f"(with the electrode masses of Table I kept, the same can gives {B['can6_conserved']:+.1f} K, and the cell that gives {B['can6']:.1f} K misses the drawn peaks of Figs. 2 to 4 by {B['c2_rms_can6']:.1f} K, root mean square, "
    f"against {RMS0:.2f} K for the printed contents); and a uniform cell that also "
    f"exchanges heat through its two end faces survives an oven {B['ends_09']:.1f} (0.9 cm) to {B['ends_13']:.1f} K (1.3 cm) warmer than the resolved cell without ends. Cause not established.\n\n"
    f"The paper itself calls the Biot number \"sufficiently low\" for a uniform model and advises to check cases close to runaway with the full one (p. A758).")

# %%
_t = time.time()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.0), width_ratios=(1.25, 1))
tt = np.linspace(0, 150, 1201)
TIME_GAIN = {}
for Tw, col in ((145, "C0"), (150, "C1"), (155, "C3")):
    m = M.Resolved(CELL, Tw)
    q, u = m.run(dense=True), M.uniform(CELL, Tw)
    y = q.sol.sol(tt * 60)
    a1.plot(tt, [m.value(v) for v in y.T], color=col, label=f"oven {Tw} °C, resolved cell")
    _in = u.sol[0] <= 9000
    a1.plot(u.sol[0][_in] / 60, u.sol[1][0][_in] - M.K0, ":", color=col)
    TIME_GAIN[Tw] = (u.t - q.t, q.T - u.T)
for r in FIG2TO5[:3]:
    a1.plot(r["peak_time_min"], r["peak_degC"], "kx")
a1.plot([], [], "k:", label="uniform cell"); a1.plot([], [], "kx", label="peaks drawn in the paper (DIGITISED)")
a1.set(xlabel="time, min", ylabel="surface temperature, °C", ylim=(20, 265)); a1.legend(fontsize=8)
xx = np.arange(140, 160.1, 0.5)
a2.plot(xx, [F_U(x) for x in xx], label="uniform cell")
a2.plot(xx[::2], [q.T for q in M.Resolved(CELL, xx[::2]).run()], "--", label="resolved cell")
a2.plot(xx[::4], [M.peak_of(NOCAT)(x) for x in xx[::4]], color="C2", label="without the cathode reaction")
a2.plot(xx, xx, color="0.5", lw=1, label="oven"); a2.axvspan(B["tc_low"], B["tc_high"], color="0.88")
a2.set(xlabel="oven temperature, °C", ylabel="peak temperature, °C"); a2.legend(fontsize=8)
a1.set_title("Oven tests at 145, 150 and 155 °C", fontsize=10); a2.set_title("Peak against oven; band: critical range by definition", fontsize=10)
fig.tight_layout()
plt.show()
print("oven, uniform cell later by (min), resolved surface peak higher by (K):", {k: (round(v[0], 2), round(v[1], 2)) for k, v in TIME_GAIN.items()})
say("Kim et al. find that three-dimensional and lumped results \"generally matched\", with runaway several minutes earlier in the three-dimensional run of the 18650 cell and a few minutes later in that of "
    "a 50 mm cell (p. 486), both in a 155 °C oven. For the 18650 cell they give the same reason as above: with a profile the surface rejects less heat and the core reacts faster. Their lumped model gives no runaway at 150 °C and runaway at 155 °C (p. 483). "
    f"Our two cells differ by only {TIME_GAIN[155][0]:.2f} min at 155 °C and {TIME_GAIN[150][0]:.2f} min at 150 °C. Their cell has other contents and three dimensions; the cause is not established. "
    "They ascribe the small differences between their lumped curve and Hatchard's at 155 °C to \"the lumped versus one-dimensional treatment\" (p. 483). "
    f"In our cell the profile moves that peak by {TIME_GAIN[155][0]:.2f} min, and their cathode constants by {B['kim_delay_155']:.1f} min.")
TIMES["figure"] = time.time() - _t

# %% [markdown]
# ### R6. The same findings under other readings
#
# Steps that the paper leaves open, or that Kim et al. do differently, change the critical temperature itself. The table asks whether they change the message. The last column is
# the misfit of the drawn heights and times of Figs. 2 to 4 (root mean square oven offset, uniform cell with the conduction resistance added). Only the printed set and the
# can in 1 of 40 rings are scored; the others show `-`. The column "no Li" is the range, over the four definitions, of the rise of the critical oven temperature when the
# intercalated lithium reaction is removed.

# %%
_t = time.time()
_ring = lambda n, can: M.ring_content(CELL, n, can)      # noqa: E731
READ = {  # reading: (cell, change scored on the drawn curves)
    "printed set": (CELL, {}),
    "radiation as T^4 (Kim et al., Eq. 6)": (replace(CELL, t4=True), None),
    "end faces exchange heat too": (replace(CELL, ends=True), None),
    "can in 1 of 40 rings, whole-ring heat": (_ring(40, "whole"), 40),
    "cathode constants of Kim et al.": (KIM, None),
    "emissivity 0.20": (replace(CELL, eps=0.2), None),
    "radius 1.3 cm (Table II)": (M.of_radius(1.3), None)}


print(f"{'':40s}   Tc    no SEI  h-10 %  h+10 %  no cathode  profile   Bi      no Li        misfit")
print(f"{'':40s}  degC      K       K       K    at most, K     K                K             K")


def reading(c, step=0.10, lithium=True):
    """(Tc, effect of the SEI heat, of h -+ step, largest overshoot without cathode, closed estimate of the profile, Bi, least and largest rise without lithium, Lambda)."""
    T0 = M.critical(c)
    lo, hi, lam = M.h_sensitivity(c, T0, step)
    li = M.four(replace(c, H2=0.0), near=T0) - M.four(c, near=T0) if lithium else np.full(4, np.nan)
    return (T0, M.critical(replace(c, H1=0.0), near=T0) - T0, lo - T0, hi - T0, M.largest_overshoot(replace(c, H3=0.0), 120, 300, 30.0)[0],
            np.nan if c.t4 else M.closed_shift(c, T0, lam), c.biot(T0), li.min(), li.max(), lam)


RT = {}
for nm, (c, score) in READ.items():
    RT[nm] = q = (*reading(c), misfit() if score == {} else misfit(score) if score else np.nan)
    print(f"{nm:40s} {q[0]:6.2f}  {q[1]:6.3f}  {q[2]:6.2f}  {q[3]:6.2f}  {q[4]:7.1f}   " + (f"{q[5]:7.3f}" if q[5] == q[5] else "      -")
          + f"  {q[6]:.4f}  {q[7]:.1f} to {q[8]:.1f}   " + (f"{q[-1]:.2f}" if q[-1] == q[-1] else "-"))
_rt = np.array(list(RT.values()))
B.update(read_sei_max=np.abs(_rt[:, 1]).max(), read_top_max=_rt[:, 4].max(), read_h_min=np.abs(_rt[:, 2:4]).min(), read_h_max=np.abs(_rt[:, 2:4]).max(),
         read_profile_max=np.nanmax(_rt[:, 5]), read_li_min=_rt[:, 7].min(), read_li_max=_rt[:, 8].max(), c2_rms_printed=RT["printed set"][-1], c2_rms_can40=RT["can in 1 of 40 rings, whole-ring heat"][-1])
say(f"Over these readings the critical oven temperature itself runs from {_rt[:, 0].min():.1f} to {_rt[:, 0].max():.1f} °C, but the order of the effects at the steepest rise stays: the SEI at most {up(B['read_sei_max'], 3)} K, "
    f"the profile at most {up(B['read_profile_max'], 2)} K, 10 % in $h$ {B['read_h_min']:.1f} to {B['read_h_max']:.1f} K, and without the cathode an overshoot of at most {up(B['read_top_max'], 1)} K. "
    f"Without the intercalated lithium the critical temperature is {B['read_li_min']:.1f} to {B['read_li_max']:.1f} K higher in every reading, over the four definitions.\n\n"
    f"**One reading fits the drawn curves better than the page's cell.** A can in the outer of 40 rings with the heat density on the whole ring has a misfit of {B['c2_rms_can40']:.2f} K against "
    f"{B['c2_rms_printed']:.2f} K. The number 40 was found by trying, and that cell holds more electrode material than Table I. So the curves select neither the can nor its absence. The page keeps the printed contents, and the message does not depend on it. "
    "The profile column is the closed estimate; the $T^4$ law has none because its $h$ varies with the cell temperature.")
TIMES["readings"] = time.time() - _t

# %% [markdown]
# ### R7. How much an oven test tells
#
# In the measured tests of Fig. 2 (bottom, p. A757) the cell in the 155 °C oven ran away and the one in the 150 °C oven had not when its drawn record
# stops, after about 100 min.
# The vent cooled these cells, so the test at 150 °C does not show that a cell without a vent would have passed. If the vent is ignored, which cathodes would pass and fail like that in the uniform cell?

# %%
F_LO, F_HI = M.cathode_limits(150, 155)
TC20 = M.critical(replace(CELL, H1=0.0, H2=0.0), 20, 151.0)       # cathode alone, overshoot of 20 K
B.update(c18_low=F_LO, c18_high=F_HI, c18_ratio=F_HI / F_LO, c19_margin=CV["Tc_cathode_only_degC"] - M.semenov(CELL, 0.5),
         c19_routes=abs(M.semenov(CELL, 0.5) - M.semenov_by_search(CELL, 0.5)), semenov_half=M.semenov(CELL, 0.5),
         semenov_margin20=TC20 - M.semenov(CELL, 0.5))
say(f"With the critical oven temperature (steepest rise) between 150 and 155 °C, the cathode frequency factor may lie anywhere from {F_LO:.2f} to {F_HI:.2f} times the printed one, a factor of {B['c18_ratio']:.2f}, "
    "with everything else fixed. An oven test in steps of 5 K is a coarse measurement of the kinetics.\n\n"
    f"**A bound without any time integration.** At a given temperature the autocatalytic rate is largest at $\\alpha = 1/2$. Semenov's textbook tangency with that rate gives {B['semenov_half']:.1f} °C: in a "
    f"cooler oven the cathode reaction *alone* cannot carry the cell past a steady state just above the oven temperature. The computed critical temperature for the cathode alone is {CV['Tc_cathode_only_degC']:.1f} °C, so the "
    f"bound is {B['c19_margin']:.0f} K too careful. With $\\alpha$ kept at its start value 0.04 the tangency lies at {CV['Semenov_alpha0_degC']:.0f} °C, above the computed value, so that is no bound.")

# %% [markdown]
# ## Validation
#
# Three routes, typed separately: pymrm finite volumes with BDF, the collocation code and the scalar code of the uniform cell (the last two both use LSODA). All three
# contain the same rate laws, typed separately. Two exact limits are known as well: heating without reactions (a Bessel series) and infinite conductivity (the uniform cell).

# %%
_t = time.time()


def rows_by_collocation(names, stems=("resolved", "Tc_resolved", "peak_")):
    """Rows of the check table whose value for the resolved cell comes by collocation (a classification by name)."""
    also = {"shift_K", "shift_over20_K", "shift_over30_K", "shift_over50_K", "shift_R13_K", "k_for_3K_W_mK", "Bi_for_3K"}
    return sum(n.startswith(stems) or n in also for n in names)


N_COLL = rows_by_collocation(_tab.name)
say(f"In the check table, {N_COLL} of the {len(_tab)} rows (those of the resolved cell) come by another method, collocation; the other {len(_tab) - N_COLL} use the same integrator (`scipy` LSODA) or the same "
    "formula as the page, so they guard the transcription only. For the uniform cell the independent check is the limit of high conductivity.")
ERR, ORD, SELF = {}, [], []
for Tw in (150, 155):
    ref = M.collocation(CELL, Tw)
    ERR[Tw] = M.peak_errors(CELL, Tw, ref.T)
    o, so = M.ladder_orders(ERR[Tw])
    ORD.extend(o); SELF.extend(so)
    print(f"oven {Tw} degC: error of the peak on 5, 10, 20, 40 volumes against collocation, K: (here " + "  ".join(f"{e:.2e}" for e in ERR[Tw])
          + ")   orders (here " + " ".join(f"{q:.3f}" for q in o) + ")   from successive differences (here " + " ".join(f"{q:.3f}" for q in so) + ")")
_tol = abs(M.Resolved(CELL, 150, 40).run(rtol=1e-9).T - M.Resolved(CELL, 150, 40).run(rtol=1e-10).T)
print(f"companion: tenfold looser time tolerance moves the finest value by less than 1e-4 K (here {_tol:.0e})")
B.update(check_rows_collocation=N_COLL, c4_order_min=min(ORD), c4_order_max=max(ORD), c5_gap=abs(ERR[150][-1]), c6_gap=abs(M.heating_gap()),
         c7_gap=abs(M.peak_of(replace(CELL, k=CELL.k * 1e4), "resolved")(150) - F_U(150)))
say(f"**Order.** Against the collocation value the six orders run from {B['c4_order_min']:.3f} to {B['c4_order_max']:.3f} (window 1.9 to 2.1, set for this definition before the run); from successive differences "
    f"alone the four run from {min(SELF):.3f} to {max(SELF):.3f}. On 40 volumes the two routes differ by {B['c5_gap']:.1e} K in a 150 °C oven.\n\n"
    f"**Limits.** Without reactions the surface temperature after 10 min agrees with the Bessel series to {B['c6_gap']:.1e} K on 20 volumes. With the conductivity 10⁴ times larger the resolved cell gives the "
    f"peak of the uniform cell to {B['c7_gap']:.1e} K.\n\n"
    f"**Identity.** For every overshoot definition above about $k_BT^2/E$ = {M.KB * (B['semenov_half'] + M.K0)**2 / CELL.E3:.0f} K, the Semenov bound of R7 lies below the critical temperature of the cathode alone "
    f"because $\\alpha(1-\\alpha) \\le 1/4$ (for an overshoot of 20 K: {B['semenov_half'] + B['semenov_margin20']:.2f} °C against {B['semenov_half']:.2f} °C); that is a theorem, not a test. It does not cover the steepest "
    "rise, where R7 compares two computed numbers. The bound comes out the same from the closed formula and from a direct search for the oven at which the heat loss can just balance the largest generation.")
TIMES["validation"] = time.time() - _t

# %%
# The closed estimate away from the page's cell: a poorly radiating cell and a less reactive cathode with a low conductivity
_t = time.time()
REUSE = {"emissivity 0.05": (replace(CELL, eps=0.05), 138.0), "cathode A3/5, k = 0.6 W/(m K)": (replace(A5, k=0.6), 174.0)}
RU = {}
for nm, (c, near) in REUSE.items():
    T0 = M.critical(c, near=near)
    lam = M.h_sensitivity(c, T0)[2]
    RU[nm] = (c.biot(T0), M.shift(c, near=T0), M.closed_shift(c, T0, lam), M.KB * (T0 + M.K0)**2 / c.E3 * np.log1p(c.biot(T0) / 2), lam, T0)
    print(f"{nm:32s} Bi {RU[nm][0]:.4f}   computed {RU[nm][1]:.3f} K   closed estimate {RU[nm][2]:.3f} K   with kB T^2/E for Lambda {RU[nm][3]:.3f} K")
_r1, _r2 = RU.values()


def lam_range(E=None):
    """Least and largest of k_B T_W^2 / (E Lambda), which replaces Lambda in the closed estimate, over the readings of R6 (not T^4) and the two cells above, and their number."""
    r = [M.KB * (q[0] + M.K0)**2 / (E or READ[nm][0].E3) / q[9] for nm, q in RT.items() if not READ[nm][0].t4]
    r += [M.KB * (u[5] + M.K0)**2 / (E or c.E3) / u[4] for (c, _), u in zip(REUSE.values(), RU.values())]
    return min(r), max(r), len(r)


def s4(fh=1.0):
    """Critical oven temperature (uniform cell, steepest rise) of a 1.05 cm cell with the electrode masses of the 0.9 cm cell, and with them scaled with the volume."""
    c = replace(CELL, R=0.0105, fh=fh)
    f = (c.R / CELL.R)**2
    return M.critical(c), M.critical(replace(c, mc=c.mc * f, mp=c.mp * f))


LR = lam_range()
S4 = s4()
B.update(reuse_low=_r1[2] / _r1[1], reuse_high=_r2[2] / _r2[1], lam_est_min=LR[0], lam_est_max=LR[1], s4_unscaled=S4[0], s4_scaled=S4[1])
TIMES["reuse check"] = time.time() - _t

# %% [markdown]
# ### Claims and break table
#
# Each number that carries a verdict is registered with its check. The break table then injects one defect at a time and shows which claim fails. The windows were fixed before this page
# ran, with planning values known; none was changed afterwards.

# %%
V = lambda r, note=None: ("value", dict(rtol=r, note=note))      # noqa: E731
W = lambda note, **b: ("bound", dict(basis="chosen", note=note, **b))      # noqa: E731
SPEC = {
    "c1_dT": W("K, four DSC peaks of Fig. 9, DIGITISED model curves", max=2.0),
    "c1_dW": W("W/g, the same", max=0.04),
    "c2_height_max": W("K of oven temperature, eight DIGITISED curves of Figs. 2 to 4, by height", max=0.4),
    "c2_time_max": W("K, the same by time", max=0.7),
    "c2_figs6to10_max": V(1e-2, "K, twelve DIGITISED maxima of Figs. 6, 7, 8, 10, by height"),
    "c2_rms_printed": V(1e-2, "K, rms oven offset of heights and times, Figs. 2 to 4"),
    "c2_rms_can40": V(1e-2, "K, the same with a can in the outer of 40 rings"),
    "c3_mean": W("K, four DIGITISED curves of Fig. 5", min=1.0, max=1.7),
    "c3_spread": W("K, the same", max=0.5),
    "c3_same_cell_140": V(2e-2, "K, the 140 degC curve of Fig. 8"),
    "out_safe_max": V(1e-3, "K, largest overshoot of a cell without runaway in the paper, high-area carbon apart"),
    "out_run_min": V(1e-3, "K, smallest overshoot of a cell with runaway in the paper"),
    "out_high130": V(1e-3, "K, high-area carbon at 130 degC"),
    "tc_uniform": V(1e-5, "degC, steepest"), "tc_resolved": V(1e-5, "degC, steepest"),
    "tc_low": V(1e-5, "degC, lowest of four definitions and two cells"), "tc_high": V(1e-5, "degC, highest of these"),
    "tc_slope": V(1e-3, "K of peak per K of oven"), "tc_E_rounding": V(1e-3, "K, for 0.005 eV"),
    "c12_width": W("K, from 20 to 50 K overshoot", min=2.0, max=3.0),
    "c13_sei_max": W("K, four definitions", max=0.05),
    "c13_a5": W("K, four definitions, cathode A3/5", max=0.05),
    "c13_late": V(1e-2, "K, SEI reaction 100 times slower"), "c13_high": V(1e-3, "K, high-area carbon"),
    "sei_spent": V(1e-3, "min, 99 % of the SEI spent, 150 degC"), "peak_time_150": V(1e-3, "min, uniform cell"), "peak_150": V(1e-4, "degC, resolved cell"),
    "c14_li": W("K, steepest", min=2.0, max=4.0), "c14_li_min": V(1e-3, "K, over four definitions"), "c14_li_max": V(1e-3, "K, over four definitions"),
    "c15_overshoot": W("K, ovens 120 to 300 degC without cathode reaction", max=20.0), "c15_overshoot_value": V(1e-3, "K, the same as a value"),
    "c16_kim_min": W("K, least of four definitions", min=0.5, max=1.8), "c16_kim_max": W("K, largest of four definitions", min=0.5, max=1.8),
    "c17_h_down": W("K, h -10 %", min=1.0, max=2.0), "c17_h_up": W("K, h +10 %", min=1.0, max=2.0),
    "c17_h_min": V(1e-3, "K, least over both signs and four definitions"), "c17_h_max": V(1e-3, "K, largest of these"),
    "bi_150": V(1e-6, "h R/(2 k) at 150 degC"), "lam": V(1e-3, "K, d Tc/d ln h"),
    "c4_order_min": W("orders against collocation, 150 and 155 degC", min=1.9, max=2.1), "c4_order_max": W("the same", min=1.9, max=2.1),
    "c5_gap": W("K, 40 volumes against collocation, 150 degC", max=2e-3),
    "c6_gap": W("K, 20 volumes against the Bessel series, 10 min", max=1e-3),
    "c7_gap": W("K, k x 10^4 against the uniform cell", max=2e-3),
    "c8_shift_max": W("K, radii of Table II", max=1.0), "c8_shift_min": W("K, the same", min=0.05),
    "c9_min": W("K, four definitions at 0.9 cm", min=0.1, max=0.3), "c9_max": W("K, the same", min=0.1, max=0.3),
    "c10_law": W("closed estimate over computed shift, minus one", max=0.05),
    "c10_law_low_k": V(2e-2, "the same at k = 0.5 W/(m K), Bi 0.19"),
    "c11_ratio_min": W("printed k over the k for a shift of 3 K", min=10.0),
    "k1_biot": W("Biot number at a shift of 1 K", min=0.10, max=0.20),
    "c20_min": W("K, 12 ring schemes against a uniform cell of the same content", min=0.10, max=0.25),
    "c20_max": W("K, the same", min=0.10, max=0.25),
    "can6": V(1e-3, "K, can in the outer of six rings against the uniform cell without can"),
    "ends_09": V(1e-3, "K, end faces in the uniform cell only, 0.9 cm"), "ends_13": V(1e-3, "K, the same, 1.3 cm"),
    "read_sei_max": W("K, over the readings of R6", max=0.05), "read_top_max": W("K, over the readings of R6", max=20.0),
    "read_h_min": V(1e-3, "K, over the readings"), "read_h_max": V(1e-3, "K, over the readings"), "read_profile_max": V(1e-3, "K, over the readings"),
    "c18_low": V(1e-4, "cathode factor for 155 degC"), "c18_high": V(1e-4, "cathode factor for 150 degC"),
    "c18_ratio": W("ratio of the two", min=1.3, max=1.6),
    "c19_margin": ("bound", dict(min=0.0, basis="identity", note="K; holds because alpha (1 - alpha) is at most 1/4")),
    "c19_routes": ("bound", dict(max=1e-6, basis="tolerance", note="K, tangency by formula and by search")),
    "semenov_half": V(1e-6, "degC"),
    "reuse_low": W("closed estimate over computed shift, Bi 0.01", min=0.95, max=1.05), "reuse_high": V(1e-2, "the same, Bi 0.18"),
    "cat10_min": V(1e-3, "K, cathode rate -+10 %, least of four definitions"), "cat10_max": V(1e-3, "K, the same, largest"),
    "cath10_min": V(1e-3, "K, cathode heat -+10 %, least of four definitions"), "cath10_max": V(1e-3, "K, the same, largest"),
    "cp10_min": V(1e-3, "K, heat capacity of the cell -+10 %, least of four definitions"), "cp10_max": V(1e-3, "K, the same, largest"),
    "kim_delay_155": V(5e-3, "min, later peak in a 155 degC oven with the cathode constants of Kim et al."),
    "li10_max": V(1e-3, "K, lithium heat -+10 %, largest of four definitions"),
    "li_peak_155": V(1e-3, "K above the oven, uniform cell, 155 degC, with the lithium reaction"), "noli_peak_155": V(1e-3, "K, the same without it"),
    "d23_gap": V(1e-2, "K, steepest rise minus the relative rise of D2.3, uniform cell"),
    "def_wrong_20": ("exact", dict(note="outcomes of the paper (high-area carbon apart) that the 20 K definition gets wrong")),
    "def_wrong_other_min": ("exact", dict(note="fewest wrong outcomes of the steepest, 30 K and 50 K definitions")),
    "fig6_thin_overshoot": V(1e-2, "K, thin prismatic cell at 160 degC, resolved"),
    "can6_conserved": V(2e-2, "K, can in 1 of 6 rings, Table I masses kept, against the uniform cell"),
    "c2_rms_can6": V(1e-2, "K, rms oven offset of heights and times, Figs. 2 to 4, can in 1 of 6 rings"),
    "check_rows_collocation": ("exact", dict(note="rows of the check table that come by collocation")),
    "c2_figs6to10_err": V(2e-2, "K, reading error of the largest offset of Figs. 6 to 10"),
    "c10_slab": W("closed estimate over computed shift, minus one, 15 mm prismatic cell", max=0.05),
    "lam_est_min": V(1e-3, "k_B T^2 / E over Lambda, least over the cells tried"), "lam_est_max": V(1e-3, "the same, largest"),
    "s4_unscaled": V(1e-4, "degC, 1.05 cm cell with the masses of the 0.9 cm cell"), "s4_scaled": V(1e-4, "degC, masses scaled with the volume"),
    "read_li_min": V(1e-3, "K, no lithium reaction, least over the readings and four definitions"), "read_li_max": V(1e-3, "K, the same, largest"),
    "semenov_margin20": ("bound", dict(min=0.0, basis="identity", note="K; cathode alone, overshoot of 20 K, minus the Semenov temperature; holds for overshoots above k_B T^2/E")),
}
for name, (kind, opt) in SPEC.items():
    getattr(claims, kind)(name, float(B[name]), **{k: v for k, v in opt.items() if v is not None})
assert set(B) == set(SPEC), set(B) ^ set(SPEC)
# the numbers typed in the opening
claims.says("150", "tc_uniform"); claims.says("150", "tc_resolved"); claims.says("at most 11", "c15_overshoot_value")
claims.says("1.3", "c17_h_min"); claims.says("1.5", "c17_h_max"); claims.says("less than 0.05", "c13_sei_max")
claims.says("1.3", "cat10_min"); claims.says("1.5", "cat10_max"); claims.says("2.4", "c14_li_min"); claims.says("4.9", "c14_li_max"); claims.says("less than 0.5", "li10_max")
claims.says("0.1", "c9_min"); claims.says("0.2", "c9_max"); claims.says("0.2", "c20_max"); claims.says("0.03", "bi_150");

# %%
_t = time.time()
E5 = replace(CELL, E3=1.275)
HEAVY = replace(CELL, C=1.1 * CELL.C)
KIM_E = replace(KIM, A3=CELL.A3 * np.exp((KIM.E3 - CELL.E3) / (M.KB * (150 + M.K0))))
F14 = [FIG2TO5[3], FIG2TO5[7]]                                    # Fig. 4, 1.0 and 1.3 cm
K110 = replace(CELL, k=0.11)


def long_ends(c, near):
    """End faces of a cell of twice the length, against the resolved cell without ends."""
    return M.critical(replace(c, ends=True, L=2 * c.L, mc=2 * c.mc, mp=2 * c.mp), near=near) - M.critical_resolved(c, near=near - 1.5)


def _dsc(key):
    d = np.abs(MIS[key])
    return dict(c1_dT=d[:, 0].max(), c1_dW=d[:, 1].max())


def _biot_printed():
    o = np.abs(M.offsets(F14[1:], dict(hc=CV["h_from_printed_Bi"], eps=0.0), lo=-6.0, hi=1.0))
    return dict(c2_height_max=o[:, 0].max(), c2_time_max=o[:, 1].max())


def _ends_fig5():
    o = M.offsets([FIG2TO5[8], FIG2TO5[11]], dict(ends=True), timed=False, hi=5.0)[:, 0]
    return dict(c3_mean=o.mean(), c3_spread=np.ptp(o), c3_same_cell_140=M.oven_offset(FIG6TO10[_i140], dict(ends=True), timed=False)[0])


def _wall_cell():
    e = M.peak_errors(CELL, 150, M.collocation(CELL, 150).T, wall="cell")
    o = M.ladder_orders(e)[0]
    return dict(c4_order_min=o.min(), c4_order_max=o.max())


def _e_plus():
    u = M.four(E5)
    r = [M.critical_resolved(E5, d) for d in ("steepest", 20)]
    over = [M.peak_of(replace(c, E3=1.275), "resolved", n=40)(Tw) - Tw for _, c, Tw, _ in (OUT[0], OUT[5], OUT[12])]
    return dict(tc_uniform=u[0], tc_high=u.max(), tc_resolved=r[0], tc_low=r[1], out_safe_max=over[0], out_run_min=over[1], out_high130=over[2],
                semenov_half=M.semenov(E5, 0.5))


def _heavy():
    return dict(sei_spent=M.spent_time(HEAVY, 150), peak_time_150=M.uniform(HEAVY, 150).t, peak_150=M.peak_of(HEAVY, "resolved")(150))


def _li_tenth():
    d = M.four(replace(CELL, A2=CELL.A2 / 10)) - TU
    return dict(c14_li=d[0], c14_li_min=d.min(), c14_li_max=d.max(), read_li_min=d.min(), read_li_max=d.max())


def _cathode_kept():
    v = M.largest_overshoot(CELL, 120, 150, 10.0)[0]
    return dict(c15_overshoot=v, c15_overshoot_value=v)


def _h_one():
    lo, hi, _ = M.h_sensitivity(CELL, step=0.01)
    v = TU[0] - lo, hi - TU[0]
    return dict(c17_h_down=v[0], c17_h_up=v[1], c17_h_min=min(v), c17_h_max=max(v), read_h_min=min(v))


def _small_bi():
    s = M.shift(replace(CELL, k=10 * CELL.k))
    return dict(c7_gap=abs(M.peak_of(replace(CELL, k=10 * CELL.k), "resolved")(150) - F_U(150)), c8_shift_min=s, c9_min=s)


def _high_reading():
    q = reading(HIGH, lithium=False)
    return dict(read_sei_max=abs(q[1]), read_top_max=q[4])


def _bi_for_half():
    law = lambda c, T, l: M.closed_shift(c, T, l, share=1.0)      # noqa: E731
    c1, c2 = (q[0] for q in REUSE.values())
    return dict(c10_law=abs(law(CELL, TU[0], LAM) / S09[0] - 1), c10_law_low_k=law(replace(CELL, k=0.5), TU[0], LAM) / LOW_K[0.5][1] - 1,
                reuse_low=law(c1, _r1[5], _r1[4]) / _r1[1], reuse_high=law(c2, _r2[5], _r2[4]) / _r2[1])


def _small_steps():
    d = {k: M.four(replace(CELL, **kw)) - TU for k, kw in (("cat-", dict(A3=0.99 * CELL.A3)), ("cat+", dict(A3=1.01 * CELL.A3)),
                                                         ("li-", dict(H2=0.99 * CELL.H2)), ("li+", dict(H2=1.01 * CELL.H2)), ("h-", dict(H3=0.99 * CELL.H3)), ("h+", dict(H3=1.01 * CELL.H3)),
                                                         ("c-", dict(C=0.99 * CELL.C)), ("c+", dict(C=1.01 * CELL.C)))}
    h, cp = (np.abs(np.concatenate([d[n + "-"], d[n + "+"]])) for n in "hc")
    c, li = np.abs(np.concatenate([d["cat-"], d["cat+"]])), np.abs(np.concatenate([d["li-"], d["li+"]]))
    return dict(cat10_min=c.min(), cat10_max=c.max(), li10_max=li.max(), cath10_min=h.min(), cath10_max=h.max(), cp10_min=cp.min(), cp10_max=cp.max())


ROWS = {
    "frequency factor in 1/s instead of 1/min": lambda: _dsc("Table I, frequency factor in 1/s"),
    "cathode constants of Kim et al. in Figs. 4 and 9": lambda: dict(c1_dW=_dsc("cathode constants of Kim et al.")["c1_dW"],
        c2_height_max=M.offsets(F14[:1], M.KIM, timed=False, hi=5.0)[:, 0].max()),
    "h from the printed Biot number 0.0179 (one curve)": _biot_printed,
    "heat exchange through the end faces, Fig. 5 (two curves)": _ends_fig5,
    "h 10 % higher, Fig. 7 at 155 degC": lambda: dict(c2_figs6to10_max=abs(M.oven_offset(FIG6TO10[_big], dict(fh=1.1), timed=False)[0])),
    "printed set scored with a can in 1 of 40 rings": lambda: dict(c2_rms_printed=RT["can in 1 of 40 rings, whole-ring heat"][-1], c2_rms_can6=RT["can in 1 of 40 rings, whole-ring heat"][-1]),
    "40-ring reading scored without its can": lambda: dict(c2_rms_can40=RT["printed set"][-1]),
    "cathode activation energy 1.275 eV": _e_plus,
    "rounding margin for 0.004 eV instead of 0.005": lambda: dict(tc_E_rounding=(M.critical(replace(CELL, E3=1.274)) - M.critical(replace(CELL, E3=1.266))) / 2),
    "no intercalated lithium": lambda: dict(c12_width=TC["intercalated lithium removed"][3] - TC["intercalated lithium removed"][1],
        tc_slope=M.slope(M.peak_of(CHANGES["intercalated lithium removed"]), TC["intercalated lithium removed"][0])),
    "SEI heat of the high-area carbon": lambda: dict(c13_sei_max=abs(M.critical(replace(HIGH, H1=0.0)) - _h[0]),
        c13_a5=abs(M.critical(replace(A5, **M.HIGH_AREA), near=165.0) - M.critical(replace(A5, H1=0.0), near=174.0))),
    "SEI timing: only a factor of 30 tried, not 3 to 10000": lambda: dict(c13_late=LATE[30]),
    "high-area carbon with the printed start value of x_f": lambda: dict(c13_high=TU[0] - M.critical(replace(CELL, H1=5 * CELL.H1))),
    "heat capacity 10 % higher": _heavy,
    "lithium reaction ten times slower instead of removed": _li_tenth,
    "cathode rate and lithium heat -+1 % instead of 10 %": _small_steps,
    "cathode rate 10 % higher, uniform cell at 155 degC": lambda: dict(zip(("li_peak_155", "noli_peak_155"), li_peaks(replace(CELL, A3=1.1 * CELL.A3)))),
    "cathode reaction kept, ovens 120 to 150 degC": _cathode_kept,
    "Kim's activation energy, rate matched at 150 degC": lambda: dict(c16_kim_min=(M.four(KIM_E) - TU).min()),
    "Kim's constants with 0.005 eV more": lambda: dict(c16_kim_max=M.critical(replace(KIM, E3=KIM.E3 + 0.005), 20) - TU[1],
        kim_delay_155=M.uniform(replace(KIM, E3=KIM.E3 + 0.005), 155).t - M.uniform(CELL, 155).t),
    "h -+1 % instead of 10 %": _h_one,
    "h -+15 % instead of 10 %": lambda: dict(read_h_max=TU[0] - M.h_sensitivity(CELL, step=0.15)[0]),
    "half the conductivity": lambda: dict(bi_150=replace(CELL, k=1.7).biot(150), c9_max=LOW_K[1.7][1], read_profile_max=M.closed_shift(replace(CELL, k=1.7), TU[0], LAM)),
    "a quarter of the printed conductivity": lambda: dict(c11_ratio_min=min(0.25 * CELL.k / k for k in K3.values())),
    "Lambda of Kim's cathode constants": lambda: dict(lam=M.h_sensitivity(KIM, 151.2)[2]),
    "wall flux from the outer volume (Eq. 2)": _wall_cell,
    "conductivity 10 % higher in one route": lambda: dict(c5_gap=abs(M.Resolved(replace(CELL, k=3.74), 150, 40).run().T - CHECK_REF)),
    "series with twice the conductivity": lambda: dict(c6_gap=abs(M.heating_gap(k_series=2 * CELL.k))),
    "conductivity 10 times higher": _small_bi,
    "conductivity 0.11 W/(m K), overshoot 30 K": lambda: dict(c8_shift_max=M.shift(K110, 30)),
    "Bi for Bi/2 in the closed estimate": _bi_for_half,
    "Biot number for 3 K instead of 1 K": lambda: dict(k1_biot=CV["Bi_for_3K"]),
    "five rings, conductivity 10 times higher": lambda: dict(c20_min=M.shift(replace(CELL, k=34.0), n=5, wall="cell")),
    "five rings with a can against the uniform cell without can": lambda: dict(c20_max=TU[0] - M.critical_resolved(CELL, n=5, wall="cell", can="whole"),
        can6=TU[0] - M.critical_resolved(CELL, n=5, wall="cell", can="whole")),
    "end faces of a cell twice as long": lambda: dict(ends_09=long_ends(CELL, 151.4), ends_13=long_ends(M.of_radius(1.3), 146.6)),
    "high-area carbon as a reading": _high_reading,
    "ovens of 145 and 150 degC instead of 150 and 155": lambda: dict(zip(("c18_low", "c18_high"), M.cathode_limits(145, 150))),
    "ovens 10 K apart (145 and 155 degC)": lambda: dict(c18_ratio=float(np.divide(*M.cathode_limits(145, 155)[::-1]))),
    "conversion frozen at 0.1 instead of 1/2": lambda: dict(c19_margin=CV["Tc_cathode_only_degC"] - M.semenov(CELL, 0.1), semenov_margin20=TC20 - M.semenov(CELL, 0.1)),
    "heat transfer 10 % higher in the three cells judged by the outcomes": lambda: dict(zip(("def_wrong_20", "def_wrong_other_min"), (lambda w: (w[1], min(w[0], w[2], w[3])))(judge(1.1, _three)[0]))),
    "heat transfer 10 % higher for the thin prismatic cell": lambda: dict(fig6_thin_overshoot=M.peak_of(replace(_v["thin prismatic"], fh=1.1), "resolved", n=40)(160) - 160),
    "can in 1 of 5 rings with the electrode masses of Table I kept": lambda: dict(can6_conserved=round(TU[0] - M.critical_resolved(CELL, n=5, wall="cell", can="conserved"), 3)),
    "relative rise of D2.3 at heat transfer 10 % higher": lambda: dict(d23_gap=round(M.critical(replace(CELL, fh=1.1)) - M.steepest_relative(replace(CELL, fh=1.1)), 3)),
    "1.05 cm cell with heat transfer 10 % higher": lambda: dict(zip(("s4_unscaled", "s4_scaled"), s4(1.1))),
    "closed estimate with Bi/2 on the prismatic cell": lambda: dict(c10_slab=abs(M.closed_shift(THICKC, _Tt, M.h_sensitivity(THICKC, _Tt)[2], share=0.5) / SLAB[1] - 1)),
    "activation energy of the SEI (1.4 eV) in k_B T^2/E": lambda: dict(zip(("lam_est_min", "lam_est_max"), lam_range(1.4)[:2])),
    "check rows counted without the peak_ rows": lambda: dict(check_rows_collocation=rows_by_collocation(_tab.name, ("resolved", "Tc_resolved"))),
    "reading error from the slope on a cathode ten times more reactive": lambda: dict(c2_figs6to10_err=FIG6TO10[_big]["err_degC"] / M.slope(
        M.peak_of(M.curve_cell(FIG6TO10[_big], A3=10 * CELL.A3)), float(FIG6TO10[_big]["oven_label_degC"]))),
    "search with conversion 0.45, formula with 1/2": lambda: dict(c19_routes=abs(M.semenov(CELL, 0.5) - M.semenov_by_search(CELL, 0.45))),
}
CHECK_REF = M.collocation(CELL, 150).T
claims.define_rows(list(ROWS))
print(f"{'defect or competing reading':<60}claims it fails (value with the defect)")
for row, study in ROWS.items():
    out = study()
    hit = [f"{k} (here {v:.4g})" for k, v in out.items() if claims.breaks(row, k, float(v))]
    miss = [k for k in out if not any(h.startswith(k + " ") for h in hit)]
    print(f"{row:<60}{', '.join(hit)}" + (f"   (passes: {', '.join(miss)})" if miss else ""))
TIMES["break table"] = time.time() - _t
print(f"{len(ROWS)} rows, {len(SPEC)} claims; run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That the paper's 3 K is an error, or where it comes from. That real cells behave like this: the model leaves out the later cathode reactions and the
# electrolyte. That radial profiles can be ignored in general, or that the SEI is harmless. That the constants of Kim et al. are wrong: they are not the ones printed in the paper they credit.
# How many rings the authors used, or whether their drawn curves contain a can. Agreement with the measured curves.

# %% [markdown]
# ## What pymrm adds
#
# pymrm supplies the radial finite volumes, the surface condition, the Jacobian and the checks (`check_jacobian`, `find_roots`). The time stepping is `scipy`, and the uniform cell is `scipy` alone.
# For this cell the finding is that the profile, and with it the pymrm part of the model, is not needed to find the critical oven temperature. It is needed to know that, and at larger Biot numbers.
#
# The physics is the paper's: the model, the reactions and their order, the part of the cathode, the lithium and the heat loss in the runaway (pp. A759 to A761), the limit of about 150 °C for the printed cell, and the remark that the Biot number is low enough for a uniform model. The idea
# of a critical point as the point of largest sensitivity is older; `D2.3` gives its history and uses a normalised form, and Semenov's tangency is textbook. The page adds sizes: what each reaction, the heat loss, the profile and a later paper's constants do to the critical oven temperature.

# %%
_kbt_shift = M.KB * (TU[0] + M.K0)**2 / CELL.E3 * np.log1p(BI / 2)
say("## Reuse\n\n"
    f"- **Is a uniform temperature good enough?** Estimate the error with `closed_shift(cell, oven, lam)`: $\\Lambda\\ln(1+\\mathrm{{Bi}}/2)$ with $\\mathrm{{Bi}} = hR/2k$ for a cylinder, and "
    f"$\\Lambda\\ln(1+\\mathrm{{Bi}}/3)$ with $\\mathrm{{Bi}} = hR/k$ and $R$ half the thickness for a prismatic cell (15 mm cell: {SLAB[0]:.2f} K, against {SLAB[1]:.2f} K computed). "
    f"Take $\\Lambda$ from two runs of the uniform cell (`h_sensitivity`). For the printed cell the error reaches 1 K at Bi = {B['k1_biot']:.2f}. The estimate was {100 * (B['reuse_low'] - 1):+.1f} % off for a cell of "
    f"emissivity 0.05 (Bi = {_r1[0]:.3f}) and {100 * (B['reuse_high'] - 1):+.0f} % for a less reactive cathode with a low conductivity (Bi = {_r2[0]:.2f}, {_r2[1]:.2f} K). It stops with an error above Bi = {M.BI_MAX}.\n"
    f"- **Without any run:** $k_BT_W^2/E$ of the cathode reaction in place of $\\Lambda$ gives {_kbt_shift:.3f} K for the printed cell against {S09[0]:.3f} K computed. Over the {LR[2]} cells of R6 and of the check above "
    f"it is {100 * (1 - LR[1]):.0f} to {100 * (1 - LR[0]):.0f} % too low at small Bi, and {HIGH_EST:.0f} % too low for the high-area carbon: use the two runs there.\n"
    f"- **Another cell or chemistry:** change `Cell`, for example `Cell(eps=0.2)`. The electrode masses `mc` and `mp` are grams per cell and do not follow the size: scale them with the volume, or use `of_radius` for the radii of "
    f"Table II (it raises an error for another radius). With the masses of the 0.9 cm cell a cell of 1.05 cm gets a limit of {B['s4_unscaled']:.1f} °C instead of {B['s4_scaled']:.1f} °C, an error on the unsafe side. "
    f"A prismatic cell needs `W`, `L`, half its thickness as `R`, and its own density and masses (see `THIN` and `THICK` in `model.py`). Put in your own `hc` and `eps` too: the printed ones are for a labelled 18650 cell in still oven air (p. A760, Table I), and 10 % in $h$ moves the limit of the printed cell by {B['c17_h_min']:.1f} to {B['c17_h_max']:.1f} K. `critical(cell, d, near)` looks for the steepest rise near the guess `near`; start above the limit you expect. A cell with much film heat has a second, lower steep point: the high-area carbon gives {HIGH_NEAR[0]:.1f} °C from `near=120` and {HIGH_NEAR[1]:.1f} °C from `near=130`. A much larger cell needs a longer "
    "horizon `t_end`; a run that is still heating at the end stops with an error.\n"
    "- **Compare with one definition.** The four definitions differ by more than most effects on this page.\n"
    "- **Do not use these numbers for the safety of a real cell.** The model stops at the first cathode reaction.\n"
    "- **Related pages:** `D2.2`, `D2.3` and `D2.4` (runaway and sensitivity of reactors), `J3.17` and `J3.18` (lithium-ion cells in use, without a heat balance).")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

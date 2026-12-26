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
# title: "Udagawa et al. (2007): at constant current the voltage of an insulated steam electrolysis stack hides most of the ageing of its cells"
# description: "The one-dimensional solid oxide steam electrolysis cell of Udagawa, Aguiar and Brandon, rebuilt from the printed equations: at constant current the voltage of an insulated stack hides most of the ageing of its cells and the outlet becomes hotter instead; at constant voltage, with the steam flow following the current, its current falls as in a cell held at fixed temperature. A calculation; no stack was measured."
# categories: [sec:J, struct:S3, struct:S7, struct:S10, tier:T1, data:tier6]
# date: 2026-12-26
# ---
#
# # Udagawa et al. (2007): at constant current the voltage of an insulated steam electrolysis stack hides most of the ageing of its cells
#
# **Catalog ID:** `J3.26` · **Structures:** `S3`, `S7`, `S10` · **Tier:** T1
#
# A solid oxide electrolysis stack is a pile of thin ceramic cells that split hot steam into hydrogen and oxygen with
# electric current. As the cells age, their resistance grows: the same current then needs more voltage and makes more heat.
#
# **At constant current the voltage of an insulated steam electrolysis stack hides most of the ageing of its cells; the outlet
# temperature shows it.** In the cell of Udagawa et al. (5000 A/m², steam fed at 1023 K, 80 % of it converted), electrodes at
# half their activity in all cells raise the voltage by 15 to 18 mV per cell, against 110 mV when the same cell is held at the
# inlet temperature. The outlet becomes 46 to 47 K hotter instead, and a hotter cell conducts and reacts better. At constant
# voltage, with the steam flow following the current, the ageing does show: the current drops to about 60 % of its first value,
# about as in the held cell. This is a calculation, no stack was measured, and it needs a stack that loses little heat and gets
# little sweep air (air blown through to carry the oxygen away).
#
# **The two ends of each range belong to two heat balances.** The 18 mV and 46 K belong to the paper's, with one constant velocity
# and mean gas properties per stream, which redraws its figures; the 15 mV and 47 K belong to the page's, with the local gas flow
# and composition.
#
# **What was known.** Riegraf et al. (2025, a review; section "Compensating degradation", PDF pp. 32-33) say in words that at a
# fixed current the overvoltages of a degrading stack grow and that this "induces thermal gradients in the stack", and that under
# voltage control the current declines while the operation stays thermally balanced. Where an operator raises the temperature to
# compensate the ageing, degradation is, in their words, "reflected in the rate of temperature increase rather than in the ASR
# increase" (ASR: resistance times cell area). There the operator raises the temperature; here an insulated stack warms by itself.
# So the direction was known: at fixed current ageing acts on the temperature, at fixed voltage on the current. Their references
# 58, 181 and 182 for this section were not read. This page adds, for one published cell, the size of the effect, the conditions under
# which it ends, the comparison at constant voltage in numbers and a hand rule for the size.
#
# **Where it does not hold:** a stack that loses heat to a furnace or to cold surroundings, a stack swept with much air, a stack
# at constant voltage, a stack that electric heaters keep at temperature, a stack in which only some cells have aged (the
# calculation is one repeating cell, so all cells age alike; fresh neighbours cool an aged cell, and its own voltage then shows
# more of its ageing than the numbers above; this page does not compute that case), and the time just after a change (this page
# has steady states). Section R5 gives the numbers.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.26.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.26-udagawa-solid-oxide-electrolysis-cell"  # equals the page directory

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
# Imports. pymrm (in model.py): transport and conduction operators, NumJac, newton and the checks
# check_jacobian, observed_orders and find_roots.
import re
import time
import warnings
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


def up(x, digits):
    """Round away from zero: a bound in prose must hold for the unrounded value."""
    return np.sign(x) * np.ceil(abs(x) * 10**digits) / 10**digits


def table(head, rows):
    """A Markdown table from a header and rows of strings."""
    display(Markdown("\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head)] + rows)))


# %% [markdown]
# ## Background
#
# **The device.** Steam flows along one side of the cell. At the cathode it takes up electrons and becomes hydrogen; oxygen ions
# cross the ceramic electrolyte and leave at the anode as oxygen. In a stack, metal plates (interconnects) separate the cells and
# carry the current from one cell to the next. All cells carry the same current.
#
# **Voltage and heat.** The cell voltage is the reversible voltage, set by thermodynamics, plus the losses: the voltage spent on
# resistance and on driving the reactions. Such an extra voltage is called an overpotential. The reaction takes up heat and the losses make heat.
# At one voltage, the *thermoneutral voltage* $\Delta H/2F$, about 1.29 V here, the two are equal. Above it the cell warms the gas,
# below it the cell cools the gas. Buttler and Spliethoff (2018) call this voltage the standard operation mode of a high temperature
# electrolyser (p. 2441) and note that current cells are often run below it (p. 2444); Udagawa et al. prefer a current below the
# thermoneutral one (p. 134).
#
# **The paper.** Udagawa, Aguiar and Brandon wrote a model of one cell in the middle of a large stack, along the flow direction.
# They used it to show how voltage and temperature depend on the current. Their point is control: the temperature along the cell
# depends so much on the current that it "calls for a strict cell temperature control" (p. 134). They name air through the anode
# channel as a means and add that its effect "needs to be quantified" (p. 134). They do not treat ageing.
#
# Riegraf et al. (2025, PDF p. 11) write: "Most stack tests are carried out galvanostatically, with degradation typically expressed as
# relative voltage increase (%/kh) or area-specific resistance (ASR, in mΩ cm²/kh) increase." They add that "these values can depend
# strongly on current density, temperature, and gas composition". A voltage at constant current is what
# such a test reads.
#
# **The question of this page.** An operator who sees the stack's voltage at constant current wants to know the state of the cells.
# What does that voltage tell when nobody holds the temperature?
#
# **Related work.** Buttler and Spliethoff (p. 2450) carry the ageing rate of one cell over to a stack: the increasing consumption
# is there "compensated for by a reduced electrical heating demand to maintain the temperature of the stack". That stack is held at
# temperature by heaters, so its voltage does rise as in the cell; this page treats the other case. O'Brien, Stoots, Herring and
# Hawkes (2005, IMECE2005-81921, pp. 117-126, doi 10.1115/imece2005-81921) compute a stack under isothermal and under adiabatic
# operation, among other conditions (abstract read only).
# `J3.8` solves a fuel cell with the same structure and asks which flow arrangement gives the best voltage; `J3.9` is an
# electrolyser without a heat balance. Here the heat balance fixes the electrical signal, and the page says when it does.

# %% [markdown]
# ## The published model
#
# Equation numbers are the paper's (pp. 130-132). The model is steady here; $x$ runs from the steam inlet to the outlet.
#
# | paper | equation | meaning |
# |---|---|---|
# | 1 | $U = U^{rev} + \eta_{ohm} + \eta_{conc} + \eta_{act,c} + \eta_{act,a}$ | one voltage $U$ for the whole cell |
# | 2 | $U^{rev} = U^0(T_S) + \frac{RT_S}{2F}\ln\frac{C_{H_2}(P_{O_2}10^{-5})^{0.5}}{C_{H_2O}}$ | reversible voltage |
# | 3, 4 | $\eta_{ohm} = j\left(\frac{\tau_c}{\sigma_c}+\frac{\tau_e}{\sigma_e(T_S)}+\frac{\tau_a}{\sigma_a}\right)$ | resistance of the layers |
# | 7 to 9 | $\eta_{conc} = \frac{RT_S}{2F}\ln\frac{C^{*}_{H_2}C_{H_2O}}{C_{H_2}C^{*}_{H_2O}}$, $C^{*} = C \pm \frac{\tau_c j}{2FD}$ | diffusion through the cathode |
# | 10 | $j = j_{0,c}\left[\frac{C^{*}_{H_2}}{C_{H_2}}e^{F\eta/RT_S} - \frac{C^{*}_{H_2O}}{C_{H_2O}}e^{-F\eta/RT_S}\right]$ | cathode reaction, with the printed $\alpha = 0.5$ |
# | 11 | $j = 2 j_{0,a}\sinh(F\eta/RT_S)$ | anode reaction |
# | 12 | $j_0 = \frac{RT_S}{2F}\,k\,e^{-E/RT_S}$ | exchange current density |
# | 13 to 15 | $x_{H_2} = x_0 + q\,u\,(1-x_0)$, $\frac{dq}{dx} = \frac{j}{j_m L}$ | gas composition |
# | 16 to 19 | gas temperatures: flow, exchange with cell and interconnect; $T_A(0) = \frac{T_S(0)+T_I(0)}{2}$ | cathode and anode gas |
# | 20 to 23 | conduction, exchange, radiation, $-\Delta H\,\frac{j}{2F} + jU$; no flux at the ends | cell and interconnect |
# | 24, 25 | $k = Nu\,\lambda/d_h$, $d_h = 2Wh/(W+h)$ | heat transfer |
#
# $C^{*}$ is the concentration at the reaction zone. The **exchange current density** $j_0$ measures how active an electrode is: at
# half the $j_0$ the same current needs a larger overpotential. "Ageing" on this page is one factor on $j_0$, the same at all
# places and temperatures (CHOSEN). $q$ is the share of the current that has passed up to $x$, $j_m$ the mean current density, and
# $u$ the **steam use**: the share of the steam fed that is converted.
#
# | symbol | code | symbol | code |
# |---|---|---|---|
# | $T_C, T_A, T_S, T_I$ | fields `TC, TA, TS, TI` | $q$, $j/j_m$ | fields `Q, J` |
# | $k_c, E_c$; $k_a, E_a$ | `k_c, E_c, k_a, E_a` | $j_m$, $u$, $T_C(0)$ | `j_mean, use, T_in` |
# | $\tau, \sigma, D$ | `tau_*, sigma_*, D_eff` | $h_C, h_A, h_S, h_I$ | the same |
#
# **Two heat balances.** The paper says (p. 131) that the stream velocities are constant and "determined from the outlet flow
# rate", and that mean density and mean heat capacity are "spatial averages of all the values along the cell". The page calls this
# the *printed balance*. Its cathode stream has the heat capacity $T_C(L)\,\langle M/T_C\rangle\,\langle c/M\rangle$ per mole ($M$: molar mass, $c$: molar heat
# capacity, $\langle\,\rangle$: mean along the cell), and its oxygen stream has the outlet flow over the whole length. The
# *closed balance* is the page's own: local composition, oxygen that grows with the current, and every species that crosses between
# gas and cell carries its enthalpy. Then the heat carried out equals the heat made.
#
# **What it is compared with.** *The insulated stack* is the model above. *The held cell* is the same cell, with the same current
# and gas, at the inlet temperature everywhere. It is an ideal case: a cell in a furnace comes near it only when it gives off heat
# well (R5). The **masking factor** is the voltage rise of the held cell divided
# by the voltage rise of the insulated stack for the same ageing.

# %% [markdown]
# ## Parameters and assumptions
#
# All constants of Tables 2 and 3 (pp. 131, 132) are the defaults of `model.Config`, each with its unit.
#
# - **Not printed in the paper:** the standard potential $U^0(T)$, the reaction enthalpy, the gas heat capacities and the gas
#   conductivities. The paper says that $U^0$ follows from the Gibbs energy at standard pressure (p. 130), without values; its Fig. 1
#   draws $\Delta G$ and $\Delta H$ against temperature.
# - **From NIST:** enthalpy, entropy and heat capacities at 1023 K. The heat capacities are then constant (CHOSEN).
# - **One number read from a figure:** the reaction entropy is the NIST value plus 4.0 J/(mol K). It is read from the flat
#   reversible line of Fig. 3 and used for the baseline. The paper does not print the value it used; its Fig. 1, drawn from
#   thermodynamic tables (p. 127), follows NIST. The message is also given with the NIST entropy.
# - **CHOSEN:** gas conductivities 0.25 (cathode) and 0.07 W/(m K) (anode); the closed balance; the heat loss coefficient; sweep
#   air and its amount; ageing as one factor; the held cell at the inlet temperature; all thresholds of the claims.
# - **As printed:** Eq. 10 has the hydrogen ratio on the growing exponential, the form of the fuel cell anode of Aguiar et al. (2004,
#   Eq. 37, by two of the authors of the paper); R3 also gives the results with the two ratios exchanged. The drawn curves follow the equation as printed. Table 3 prints
#   the unit of the diffusivity as m$^{-2}$ s$^{-1}$, the nomenclature (p. 128) as m² s⁻¹; the page uses m² s⁻¹.
# - **Steady state.** The heat capacities and densities of the solids are not used.

# %% [markdown]
# ## The data
#
# The paper has no measurements. Figs. 1 and 3 to 9 are model curves, digitised for this page (Fig. 2 is not a result). They test whether the
# rebuilt equations are the paper's, not whether the model is right.
#
# - Below about 2500 A/m² the five lines of Fig. 3 merge; those points are not scored.
# - `nist-webbook-shomate.csv` comes from page `D3.8`. That page notes that the ranges of the NIST equation meet with small enthalpy
#   steps, at 1000 K for hydrogen and 700 K for oxygen. This page uses only the rows that hold at 1023 K, so no step is crossed.
# - `menon2014-table4.csv` holds two resistances that Jensen et al. (2007, not read) measured on another cell, as printed by Menon et
#   al. (2014, p. 88). They are the input of an estimate in R4 and test nothing.
# - `check_values.csv` comes from a second route: `scipy.integrate.solve_bvp` for the cells, closed forms for the rest. The
#   closed forms guard the transcription only.

# %%
SHOMATE = "D3.8-degroote-froment-cpox-adiabatic-reformer"
FIGS = {k: load_data(f"udagawa2007-fig{k}.csv", page=PAGE) for k in (1, 3, 4, 5, 6, 7, 8, 9)}
ASR = load_data("menon2014-table4.csv", page=PAGE)
TH = M.Thermo.from_shomate(load_data("nist-webbook-shomate.csv", page=SHOMATE))
CHECK = load_data("check_values.csv", page=PAGE).set_index("name").value.to_dict()
CTX = M.Context(M.Runner(TH), FIGS, CHECK)
B0 = M.BASE
OPT = M.Options(asr=tuple(float(ASR[ASR.T_C == t].asr_exp_electrolysis_ohm_cm2.iloc[0]) for t in (750, 850)))
for f in ("udagawa2007-fig3.csv", "menon2014-table4.csv"):
    print(cite_data(load_meta(f, page=PAGE)))
print(cite_data(load_meta("nist-webbook-shomate.csv", page=SHOMATE)))
print(f"\nAt 1023 K: heat capacities H2 {TH.c_H2:.3f}, H2O {TH.c_H2O:.3f}, O2 {TH.c_O2:.3f} J/(mol K); "
      f"reaction enthalpy {TH.dH / 1e3:.3f} kJ/mol, entropy {TH.dS:.3f} J/(mol K)")

# %% [markdown]
# ## PyMRM implementation
#
# `model.Cell` has six fields on the last axis, shape `(n, 6)`: four temperatures, the share $q$ of the current and the local
# current. Constant operators are assembled once per grid.
#
# - **Gases and composition:** first-order upwind fluxes (`construct_convflux_upwind`) with a given inlet value and an outflow
#   outlet. The anode gas enters at the mean of the two solid temperatures (Eq. 19), a boundary value that is itself unknown;
#   `shapes_d` keeps the matrix constant.
# - **Cell and interconnect:** `construct_grad` and `construct_div` with $dT/dn = 0$ at both ends.
# - **Voltage law, exchange, radiation, heat sources:** pointwise, differentiated by one `NumJac` over the fields and the voltage.
# - **Border:** the voltage is fixed by the mean current. The printed balance has two flow averages as further unknowns, so nothing is
#   frozen inside an iteration. `BorderedLU` keeps these dense rows out of the sparse factorisation (a 3 by 3 Schur complement, 1 by
#   1 for the closed balance). The derivatives of the averages are written by hand and checked below.
# - **Grid:** 100 and 200 cells, refined at the inlet, where the gas reaches the temperature of the cell within millimetres. Headline values are extrapolated to
#   the limit of a fine grid for first order (Richardson); scans use 100 cells.

# %%
_s = time.time()
CHECKED = M.check_rows(CTX)
assert_check_values(CHECKED, page=PAGE)
JAC = M.jacobian(CTX, B0, OPT)
TIMES["check values"] = time.time() - _s
print(f"{len(CHECKED)} check values reproduced within their tolerances")
print(f"Jacobian against central differences, five kinds of cell: below 1e-4 (here {JAC['jac_error']:.1e})")

# %% [markdown]
# ## Results
#
# The thresholds of all verdicts below were fixed before this page was run, but with the planning run's values known.
#
# ### R1. The published cell redrawn

# %%
def study(name):
    """Run one study at the baseline and add its results to ``RES``."""
    t = time.time()
    r = M.STUDIES[name](CTX, B0, OPT)
    RES.update(r)
    TIMES["studies"] = TIMES.get("studies", 0.0) + time.time() - t
    return r


RES = dict(JAC)
E1, P1 = study("electro"), study("published")
table(["at 8000 A/m², 1023 K, inlet gas (p. 133)", "printed", "computed"],
      [["cell voltage, V", "around 1.28", f"{E1['c2_total']:.4f}"], ["anode activation, V", "around 0.18", f"{E1['c2_anode']:.4f}"],
       ["resistance of the layers, V", "around 0.11", f"{E1['c2_ohmic']:.4f}"], ["cathode activation, V", "0.09", f"{E1['c2_cathode']:.4f}"],
       ["cathode concentration, V", "less than 0.02", f"{E1['c2_conc']:.4f}"],
       ["voltage at 973 K, 5000 A/m², V", "around 1.36", f"{E1['c2_973']:.4f}"], ["voltage at 1073 K, 5000 A/m², V", "1.03", f"{E1['c2_1073']:.4f}"],
       ["losses, 973 to 1073 K", "reduced by more than 60 %", f"{100 * E1['c2_cut']:.1f} %"]])
table(["full cell (p. 135)", "printed", "computed"],
      [["voltage at 5000 A/m², V", "1.28", f"{P1['c3_U5000']:.4f}"], ["voltage at 7000 A/m², V", "1.30", f"{P1['c3_U7000']:.4f}"],
       ["electricity at 7000 A/m², kJ/mol", "around 250.1", f"{P1['c3_energy']:.2f}"], ["the same, kWh per normal m³", "3.1", f"{P1['c3_kWh']:.3f}"]])
say("""The voltage law redraws the five lines of Fig. 3 with an RMS gap of at most <<f3:.2f>> mV and those of Fig. 4 with at most
<<f4:.2f>> mV; one pixel is 1.5 mV. All <<c2_count:d>> numbers of p. 133 are met. Of these figures one number was used, the flat line of
Fig. 3: with the NIST entropy the reversible voltage lies <<offset_mV:.1f>> mV higher. The full cell is a prediction. It meets Fig. 5 within
<<T:.2f>> K, the five lines of Figs. 7 and 8 within <<V:.1f>> mV and Fig. 9 within <<j:.2f>> % (RMS, the worse of the two currents). The voltage at 7000 A/m² rounds to the
printed 1.30 V with only <<edge:.1f>> mV to spare; the printed energy, 250.1 kJ/mol, is the sharper test: the page
gives <<c3_energy:.2f>>, which is <<short:.1f>> mV less. In Fig. 6 the two curves cross at
<<fig6_cross:.0f>> A/m² here and "at around 5500" in the text (p. 134).""", **(E1 | P1), f3=up(E1["c1_fig3"], 2), f4=up(E1["c1_fig4"], 2), T=up(max(P1["c4_T5000"], P1["c4_T7000"]), 2),
    V=up(max(P1["c4_V5000"], P1["c4_V7000"]), 1), j=up(max(P1["c4_j5000"], P1["c4_j7000"]), 2), edge=1e3 * (P1["c3_U7000"] - 1.295),
    short=1e6 * (250.1 - P1["c3_energy"]) / (2 * M.F))
say("""**The two heat balances.** Compare the net heat of the cell (current times voltage above or below the thermoneutral voltage) with the heat that the two gases carry out or
bring in. The paper uses one constant velocity and mean gas properties per stream (p. 131). Evaluated with the enthalpies of the species at the outlet, the gases then bring in
<<a:.0f>> % less heat than the fresh cell takes up at 5000 A/m², and carry out <<b:.0f>> % less than the aged cell makes; with the local flow and composition the two are equal.
From 5000 to 7000 A/m² the outlet warms by <<slope_drawn:.2f>> K per mV of voltage in the drawn curves, by
<<slope_model:.2f>> in the printed balance and by <<slope_closed:.2f>> in the closed one. So the paper's averages redraw its figures better.
The page gives the message with both.""",
    **P1, a=100 * P1["heat_left_out_fresh"], b=100 * P1["heat_left_out"])

# %%
blue, red, grey, green = "#1f5fa8", "#c0392b", "0.45", "#2e7d4f"
fig, ax = plt.subplots(2, 2, figsize=(10, 7.2))
jj = np.linspace(100, 9900, 200)
for k, y in enumerate(M.stacked(M.voltage_parts(TH, B0, jj, 1023.0, 0.1))):
    ax[0, 0].plot(jj, np.broadcast_to(y, jj.shape), color=blue, lw=1.4, label="this page" if k == 0 else None)
    d = M.line(FIGS[3], k)
    ax[0, 0].plot(d[0][::6], d[1][::6], ".", color=grey, ms=4, label="drawn in the paper" if k == 0 else None)
ax[0, 0].set(xlabel="current density, A/m²", ylabel="V", title="Fig. 3: voltage law at 1023 K, inlet gas", ylim=(0.84, 1.36))
for j, k, c in ((7000.0, 0, red), (5000.0, 1, blue)):
    s = CTX.run.stack(replace(B0, j_mean=j), 200)
    x_f, x_c = s.cell.op["x_f"], s.cell.op["x_c"]
    T1, T2 = (1023 + np.append(0, M.DT * q.u[:, M.TC]) for q in (CTX.run.stack(replace(B0, j_mean=j), 100), s))
    ax[0, 1].plot(x_f[::2], M.richardson(T1, T2[::2]), color=c, lw=1.4, label=f"{j:.0f} A/m²")
    ax[1, 1].plot(x_c, s.j, color=c, lw=1.4, label=f"{j:.0f} A/m²")
    for a, f in ((ax[0, 1], 5), (ax[1, 1], 9)):
        d = M.line(FIGS[f], k)
        a.plot(d[0][::6], d[1][::6], ".", color=grey, ms=4)
    if j == 7000.0:
        for q, y in enumerate(M.stacked(s.parts())):
            ax[1, 0].plot(x_c, y, color=c, lw=1.4)
            d = M.line(FIGS[8], q)
            ax[1, 0].plot(d[0][::6], d[1][::6], ".", color=grey, ms=4)
ax[0, 1].set(xlabel="position x/L", ylabel="K", title="Fig. 5: cathode gas temperature")
ax[1, 0].set(xlabel="position x/L", ylabel="V", title="Fig. 8: voltage and its parts, 7000 A/m²")
ax[1, 1].set(xlabel="position x/L", ylabel="A/m²", title="Fig. 9: local current density", ylim=(0, 9500))
for a in (ax[0, 0], ax[0, 1], ax[1, 1]):
    a.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# Lines: this page, 200 cells (Fig. 5: extrapolated from 100 and 200 cells). Points: digitised from the paper. In the two panels of voltages the lines are, from the top: the
# voltage, then without the anode activation, without the cathode activation, without the concentration loss, and the reversible
# voltage.
#
# ### R2. The paper's own curves already contain it
#
# Raising the current also raises the losses. The drawn curves show what this does to the voltage at fixed temperature (Fig. 3, inlet
# gas; Fig. 6, mean gas) and in the full cell (Figs. 7 and 8).

# %%
D2 = study("drawn")
say("""From 5000 to 7000 A/m² the drawn voltage of the full cell rises by <<c5_stack:.1f>> mV. The drawn voltage at 1023 K rises by
<<c5_fig3:.1f>> mV in Fig. 3 and by <<c5_fig6:.1f>> mV in Fig. 6: <<c5_ratio3:.1f>> and <<c5_ratio6:.1f>> times as much. The comparison is this page's.
With each of the four readings one pixel wrong in the unfavourable direction the ratio is still <<c5_worst:.1f>>. Current is not ageing, but both work through the losses.""", **D2)

# %% [markdown]
# Riegraf et al. (2025, Fig. 10, PDF p. 32) show the related behaviour of a real stack of 30 cells: current-voltage line and core temperature in
# steam electrolysis. In the upper part of the current range the core temperature rises with the current while the voltage line
# becomes flatter. That is an effect of the current, not of ageing, and no number is read from it here.
#
# ### R3. The message: an aged stack against an aged cell at fixed temperature

# %%
H, L3, C3, SC = study("headline"), study("layers"), study("corners"), study("scale")
E0 = study("corners_use")
row = lambda name, d: [name, f"{1e3 * d['stack']:.1f}", f"{d['outlet']:+.1f}", f"{1e3 * d['held']:.1f}", f"{1e3 * d['profile']:.1f}", f"{d['M']:.2f}"]
head = ["what ages (5000 A/m², 1023 K, steam use 80 % unless stated)", "insulated stack, mV per cell", "outlet, K", "held cell, mV",
        "cell held at the stack's first profile, mV", "masking factor"]
table(head, [row("**both electrodes halved, printed balance**", H["_paper"]), row("**both electrodes halved, closed balance**", H["_closed"])]
      + [row(k, d) for k, d in L3["_layers"].items()])
say("""The first two rows are the numbers of the opening: **<<c6_stack_closed:.1f>> to <<c6_stack:.1f>> mV per cell for the insulated stack against <<c6_held:.1f>> mV for the held
cell, with an outlet that is <<c6_outlet:.1f>> to <<c6_outlet_closed:.1f>> K hotter.** The masking factor is <<c6_M:.1f>> in the printed and <<c6_M_closed:.1f>>
in the closed balance. The other rows use the printed balance.

**Which cell is the fair comparison?** The held cell is at the inlet temperature. The last voltage column holds the cell at the temperature profile that
the stack had before it aged, so that one thing differs: whether the temperature may respond. At this condition it makes little
difference (<<c6_held_profile:.1f>> mV).

**It is not about the electrodes alone.** A contact resistance does not fall with temperature, yet its masking factor is <<c8_contact:.1f>>
(<<c8_contact_closed:.1f>> closed), because the rest of the cell warms up. In the <<c8_layers_n:d>> rows under the two bold ones, all with a steam use of 60 % or more, the factor is
<<c8_layers_min:.1f>> to <<c8_layers_max:.1f>>; an active area 30 % less (the exchange prefactors, the conductivities and the diffusivity times 0.7) gives
<<c8_area:.1f>> (<<c8_area_closed:.1f>> closed). At 40 % steam use it is <<c8_use04:.1f>>: more gas carries the heat away.

**<<c6_stack_closed:.0f>> to <<c6_stack:.0f>> mV per cell can be seen:** in the fresh stack <<pct:.0f>> % more current gives <<c21_cur_min:.1f>> to <<c21_cur_max:.1f>> mV per cell and an inlet <<dK:.0f>> K colder
<<c21_in_min:.1f>> to <<c21_in_max:.1f>> mV per cell (both balances). What is hidden is the size: read as in a held cell, the voltage of the stack stands for
<<sh_min:.2f>> to <<sh_max:.2f>> of the ageing.""", **(H | L3 | SC), pct=100 * (OPT.scale_current - 1), dK=-OPT.scale_inlet,
    sh_min=1 / H["c6_M_closed"], sh_max=1 / H["c6_M"])

# %%
table(["inlet, K", "current, A/m²", "stack, mV per cell (printed; closed)", "outlet, K", "held cell, mV", "masking factor (printed; closed)", "with the first profile"],
      [[f"{r['T']:.0f}", f"{r['j']:.0f}", f"{1e3 * r['p']['stack']:.1f}; {1e3 * r['c']['stack']:.1f}", f"{r['p']['outlet']:+.1f}; {r['c']['outlet']:+.1f}",
        f"{r['held']:.1f}", f"{r['p']['M']:.2f}; {r['c']['M']:.2f}", f"{r['p']['M_profile']:.2f}; {r['c']['M_profile']:.2f}"] for r in C3["_corners"]])
say("""**Other conditions.** The factor of six to seven belongs to the base condition. Over these 12 combinations of current and inlet temperature,
at 80 % steam use and with both activities halved, it runs from <<c8_min:.1f>> to <<c8_max:.1f>> in the printed and from <<c8_min_closed:.1f>> to
<<c8_max_closed:.1f>> in the closed balance (held cell at the inlet temperature). Against the cell held at the stack's first profile it is
<<c8_profile_min:.1f>> to <<c8_profile_max:.1f>>. The stack's voltage rises by at most <<top:.0f>> mV per cell and its outlet warms by at least <<low:.0f>> K.
At steam use <<ue0:.1f>> and <<ue1:.1f>> the same 12 conditions give <<c8_edge_min:.1f>> to <<c8_edge_max:.1f>> (both balances).""", **C3, **E0, ue0=M.USES_EDGE[0], ue1=M.USES_EDGE[1], top=up(C3["c8_stack_max"], 0),
    low=np.floor(C3["c8_least_outlet"]))

# %% [markdown]
# **The cause** is that the resistances fall with temperature. To test it, the page takes that dependence away. "Frozen
# exponentials" means that the exponentials of the exchange currents (Eq. 12) and of the electrolyte conductivity are evaluated
# at 1023 K everywhere, while the prefactor $RT_S/2F$ stays. "Frozen exchange currents" freezes that prefactor too.

# %%
say("""With frozen exponentials the stack's voltage rises by <<c7_frozen_stack:.0f>> mV per cell and the masking factor is <<c7_frozen:.2f>>; with frozen exchange
currents it is <<c7_frozen_all:.2f>>. The outlet then warms by <<c7_frozen_outlet:.0f>> K instead of <<c6_outlet:.0f>> K (printed balance). So the hotter cell loses
part of its added resistance again, and it warms until the extra voltage pays for the hotter gas.""", **H)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
s0, s1 = CTX.run.stack(M.closed(B0), 200), CTX.run.stack(M.closed(M.aged(B0, OPT)), 200)
ax[0].plot(s0.cell.op["x_c"], s0.T_S, color=blue, label="insulated stack, fresh")
ax[0].plot(s1.cell.op["x_c"], s1.T_S, color=red, label="insulated stack, electrodes at half activity")
ax[0].axhline(1023, color=grey, ls="--", label="held cell")
ax[0].set(xlabel="position x/L", ylabel="cell temperature, K", title="Closed balance, 5000 A/m²", ylim=(1012, 1088))
ax[0].legend(fontsize=8)
act = np.array([1.0, 0.9, 0.75, 0.5, 0.35, 0.25])
for bal, c, name in ((B0, blue, "insulated stack, printed balance"), (M.closed(B0), green, "insulated stack, closed balance")):
    ax[1].plot(act, [1e3 * (CTX.run.stack(replace(bal, f_c=a, f_a=a)).U - CTX.run.stack(bal).U) for a in act], "o-", ms=4, color=c, label=name)
ax[1].plot(act, [1e3 * (CTX.run.twin(replace(B0, f_c=a, f_a=a)).U - CTX.run.twin(B0).U) for a in act], "s--", ms=4, color=red, label="held cell")
ax[1].invert_xaxis()
ax[1].set(xlabel="activity of both electrodes, fresh = 1", ylabel="voltage rise per cell, mV", title="Constant current, 5000 A/m²")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# **Does it survive the open choices?** Each reading of what the paper leaves open is scored on the drawn figures, and the message is
# computed again. The last column belongs to R5: the aged stack's current at constant voltage, over its first value.

# %%
RD, RK = study("readings"), study("ranking")
table(["reading", "Figs. 3, 4, mV", "Fig. 5, K", "Figs. 7, 8, mV", "Fig. 9, %", "stack, mV per cell", "outlet, K", "held cell, mV", "masking factor", "current ratio"],
      [[k, f"{r['fig34']:.1f}", f"{r['T']:.2f}", f"{r['V']:.1f}", f"{r['j']:.2f}", f"{r['stack']:.1f}", f"{r['outlet']:+.1f}", f"{r['held']:.1f}", f"{r['M']:.2f}", f"{r['ratio']:.3f}"]
       for k, r in RD["_readings"].items()])
table(["input changed by 20 %", "masking factor at -20 %", "at +20 %"], [[k, f"{a:.2f}", f"{b:.2f}"] for k, (a, b) in RK["_ranking"].items()])
say("""The scores are RMS gaps, the worse of the two currents or figures. Over these ten readings the stack's voltage rises by
<<r_stack_min:.1f>> to <<r_stack_max:.1f>> mV per cell, its outlet by <<r_outlet_min:.0f>> to <<r_outlet_max:.0f>> K, and the masking factor is <<r_M_min:.1f>> to
<<r_M_max:.1f>>. With the NIST entropy instead of the number read from Fig. 3 (printed balance) it is <<r_nist_stack:.1f>> mV, <<r_nist_outlet:.1f>> K and a factor of <<r_nist_M:.2f>>. Changes of 20 % in one
group of inputs move the factor between <<c18_min:.1f>> and <<c18_max:.1f>> (printed balance, 100 cells); the heat capacity of the cathode gas and the
activation energies of the electrodes matter most. (* at unchanged exchange current or conductivity at 1023 K.)""", **(RD | RK))

# %% [markdown]
# ### R4. A hand rule for the size
#
# Four lines, for a balance that closes. Let the outlet become $\Delta T$ hotter and the cell, on average, $\theta\,\Delta T$.
#
# 1. *Voltage.* At fixed temperature the ageing costs $\Delta U_0$. The warmer cell gives back $\theta\,|\beta|\,\Delta T$, where $\beta$ is
#    the change of the held cell's voltage per kelvin at constant current: $\Delta U = \Delta U_0 - \theta|\beta|\Delta T$.
# 2. *Heat.* The current and the reaction are the same, so the extra electric power leaves with the gas:
#    $\Delta U = \kappa\,\Delta T$, with $\kappa = \frac{c_{gas}}{2F\,u(1-x_0)} + \frac{c_{O_2}}{4F}$, the heat capacity of both outlet gases per unit of charge.
# 3. *Divide:* masking factor $= \Delta U_0/\Delta U = 1 + \theta\,|\beta|/\kappa$.
# 4. *Guess* $\theta = 1/2$: the temperature change grows evenly from the inlet to the outlet. With heat loss, $\kappa$ becomes $\kappa + \theta h/j_m$.
#
# The slope $\beta$ can be read from two printed voltages: 1.36 V at 973 K and 1.03 V at 1073 K.

# %%
R4, RM = study("hand_rule"), study("measured")
say("""For the base case $\\beta$ = <<c9_beta:.2f>> mV/K and $\\kappa$ = <<c9_kappa:.3f>> mV/K, so the rule gives <<c9_rule:.1f>> (<<c9_printed:.1f>> with
the two printed voltages). The solved cell with the closed balance gives <<c6_M_closed:.1f>>: the rule is <<a:.0f>> % low. In the printed balance the
ratio of voltage to outlet temperature is <<c9_kappa_own:.3f>> mV/K, with which the rule gives <<c9_rule_own:.1f>> against <<c6_M:.1f>>, <<b:.0f>> % low. The
near equality of <<c9_rule:.2f>> and the printed balance's <<c6_M:.2f>> is a coincidence.""", **(R4 | H), a=-100 * R4["c9_closed_dev"], b=-100 * R4["c9_paper_dev"])
table(["balance", "inlet, K", "current, A/m²", "steam use", "θ, small ageing", "θ, halved", "solved cell, halved", "rule, θ = 1/2", "small ageing: solved*", "rule with the run's own κ, θ and mean temperature"],
      [[r["balance"], f"{r['T']:.0f}", f"{r['j']:.0f}", f"{r['use']:.1f}", f"{r['theta']:.2f}", f"{r['theta_half']:.2f}", f"{r['M']:.2f}", f"{r['rule']:.2f}", f"{r['M_small']:.2f}", f"{r['full']:.2f}"] for r in R4["_rule"]])
say("""**The rule gives the size, not the trend.** In this table it misses the solved cell by factors of <<c9_miss_min:.2f>> to <<c9_miss_max:.2f>>. Over the 12 conditions of R3 it runs from
<<c9_rule_min:.1f>> to <<c9_rule_max:.1f>>, <<c9_corner_min:.2f>> to <<c9_corner_max:.2f>> times the closed balance. Taking $\\beta$ at the stack's mean temperature makes it nearly constant
(<<c9_mean_min:.1f>> to <<c9_mean_max:.1f>>), which the solved cell is not. The guess $\\theta$ = 1/2 is one reason: for small ageing $\\theta$ is <<c9_theta_min:.2f>> to <<c9_theta_max:.2f>> in this
table. With the run's own values the derivation comes within <<w:.0f>> % for small ageing. (* 2 % less activity, against the cell held at the stack's first
profile, which is what the derivation compares.)""", **(R4 | C3), w=up(100 * R4["c9_full_worst"], 0))
say("""**An estimate with measured resistances.** Jensen et al. measured <<r1:.2f>> ohm cm² at 750 °C and <<r2:.2f>> ohm cm² at 850 °C on another cell (electrolysis, 50 % steam;
as printed by Menon et al. 2014, Table 4). Put into the rule with the gas of the experiment for the voltage (50 % steam; the page takes air at the anode) and the feed of Udagawa et al. for the heat capacity, at the
thermoneutral voltage and with NIST data, they give a masking factor of <<c13_M:.1f>> at 750 °C (<<c13_low:.1f>> to <<c13_high:.1f>> over the rounding of the two values). With the
gases of Udagawa et al. for the voltage (cathode gas at its inlet or at its mean composition, pure oxygen at the anode) the rule gives <<c13_gas_min:.1f>> to <<c13_gas_max:.1f>>.
The rule carries the errors shown above, so this is an estimate and no test of the model.""", **RM, r1=OPT.asr[0], r2=OPT.asr[1])

# %% [markdown]
# ### R5. Where it ends
#
# **Heat loss.** The interconnect loses heat to surroundings at the inlet temperature with a coefficient $h$ per cell area (printed balance). To give $h$ a physical size:
# a plate that faces a furnace wall exchanges heat by radiation with $h = 4\varepsilon\sigma T^3$, where $\varepsilon$ is its emissivity.
#
# **Sweep air.** Air enters at the inlet temperature with the oxygen that the cell makes (closed balance). The air ratio is the oxygen in the air over
# the oxygen made.

# %%
E5, I5, V5 = study("ends"), study("inlets"), study("constant_voltage")
def ended(rows, unit, change):
    out = []
    for v, d in rows:
        c = replace(M.closed(B0) if change == "air" else B0, **{change: v})
        r = M.rule(M.isothermal_voltage(TH, c, 1023.5) - M.isothermal_voltage(TH, c, 1022.5), M.kappa(TH, c), loss=c.h_loss / c.j_mean)
        out.append([f"{v:g}{unit}", f"{1e3 * d['stack']:.1f}", f"{d['outlet']:+.1f}", f"{1e3 * d['held']:.1f}", f"{d['M']:.2f}", f"{r:.2f}"])
    return out
cols = ["stack, mV per cell", "outlet, K", "held cell, mV", "masking factor", "hand rule"]
table(["heat loss h (printed balance)"] + cols, ended(E5["_h"], " W/(m² K)", "h_loss"))
table(["air ratio (closed balance)"] + cols, ended(E5["_air"], "", "air"))
say("""At 5000 A/m², 1023 K and 80 % steam use the factor falls to 2 at a heat loss of <<c11_h:.0f>> W/(m² K) (printed balance) or at an air ratio of <<c11_air:.1f>> (closed balance). Radiation from the plate to a furnace wall at 1023 K is
<<c11_h_low:.0f>> W/(m² K) with the printed emissivity of the interconnect, 0.1, and <<c11_h_high:.0f>> with 0.8 (printed balance, one radiating face); the factor is then <<c11_M_low:.2f>> and
<<c11_M_high:.2f>>. **So in this condition a single cell that faces a furnace wall shows <<s_lo:.0f>> to <<s_hi:.0f>> % of the held cell's rise.** Heat loss counts per unit of
current (the term $\\theta h/j_m$ of R4): at the same inlet temperature a higher current keeps more of the masking, a lower current less. The message is for cells inside a tall, insulated stack.""", **E5,
    s_lo=100 / E5["c11_M_low"], s_hi=100 / E5["c11_M_high"])
say("""**A colder inlet does not end it; it gives a hotter outlet.** At 5000 A/m² and 80 % steam use, steam fed at 973 K leaves at <<c12_cold:.0f>> K, steam fed at
1073 K at <<c12_hot:.0f>> K (printed balance, fresh cell). The colder cell has more resistance and makes more heat.""", **I5)

# %% [markdown]
# **Constant voltage.** Now each cell keeps the voltage that it had when fresh, and its current may fall. The steam use is kept, so the steam flow
# follows the current. The table gives the current of the aged cell over its first current (closed balance).

# %%
name = lambda r: f"{r['j']:.0f} A/m², {r['T']:.0f} K"
table(["condition", "voltage held, V", "insulated stack", "held cell, at its own first voltage", "outlet of the stack, change in K"],
      [[name(r), f"{r['U']:.4f}", f"{r['stack']:.3f}", f"{r['held']:.3f}", f"{round(r['shift'], 2) + 0.0:+.2f}"] for r in V5["_voltage"]]
      + [[f"{n}, 5000 A/m², 1023 K", f"{r['U']:.4f}", f"{r['stack']:.3f}", f"{r['held']:.3f}", f"{r['shift']:+.2f}"] for n, r in
         (("printed balance", V5["_voltage_paper"]), (f"air ratio {V5['air_ratio']:.2f}", V5["_voltage_air"]), ("steam *feed* kept", V5["_voltage_feed"]))])
assert abs(V5["air_ratio"] - E5["c11_air"]) < 0.005, "the air row of the constant-voltage table is the air ratio at which the factor is 2"
say("""At constant voltage the ageing shows. The aged stack carries <<c17_stack_closed:.3f>> of its first current (<<c17_stack:.3f>> in the printed balance, about <<c17_current:.0f>> A/m²), the held cell
<<c17_held:.3f>>. In the five conditions of the closed balance the two ratios differ by at most <<gap:.3f>>. The reason is the heat balance: at a fixed
voltage and steam use the heat per unit of charge is fixed, so the outlet temperature stays. If instead the steam *feed* is kept, the use falls with the current, and the stack keeps
<<c17_feed:.2f>> of it. Over the same five conditions the stack then keeps <<c22_feed_min:.2f>> to <<c22_feed_max:.2f>> of its current and the held cell <<c22_held_min:.2f>>
to <<c22_held_max:.2f>>: the two no longer agree, and the outlet of the stack changes (last column of the table, last row). Riegraf et al. describe the falling current in words,
without naming the steam feed; the numbers are this page's.""", **V5, gap=up(V5["c17_gap"], 3))

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
h_line, a_line = np.geomspace(0.5, 200, 14), np.geomspace(0.1, 10, 12)
ax[0].semilogx(h_line, [M.factor(CTX, replace(B0, h_loss=float(h)), OPT, limit=True) for h in h_line], color=blue, label="heat loss h, W/(m² K), printed balance")
ax[0].semilogx(a_line, [M.factor(CTX, replace(M.closed(B0), air=float(a)), OPT, limit=True) for a in a_line], color=green, label="sweep air ratio, closed balance")
ax[0].axhline(2, color=grey, ls=":", lw=1)
ax[0].plot([E5["c11_h"], E5["c11_air"]], [2, 2], "o", color=red, ms=5)
ax[0].axvspan(E5["c11_h_low"], E5["c11_h_high"], color=blue, alpha=0.08)
ax[0].set(xlabel="heat loss coefficient or air ratio", ylabel="masking factor", title="5000 A/m², 1023 K: what ends the masking", ylim=(0, 8))
ax[0].legend(fontsize=8)
lab, x = [name(r).replace(", ", "\n") for r in V5["_voltage"]], np.arange(5)
ax[1].bar(x - 0.19, [r["stack"] for r in V5["_voltage"]], 0.36, color=blue, label="insulated stack")
ax[1].bar(x + 0.19, [r["held"] for r in V5["_voltage"]], 0.36, color=red, label="held cell")
ax[1].set_xticks(x, lab, fontsize=8)
ax[1].set(ylabel="current over first current", title="Constant voltage, electrodes at half activity", ylim=(0, 1))
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# Shaded: the range of $h$ for radiation to a furnace wall with emissivities from 0.1 to 0.8 (it belongs to the blue line).
#
# ### R6. What it means in practice
#
# At constant current, look at the outlet temperature together with the voltage, or correct the voltage to a reference temperature. Riegraf et al. (2025, PDF p. 32)
# already ask for that: the increase in resistance "must be determined via temperature correction to the initial reference point". The page tries two
# corrections on the 12 conditions of R3, in both heat balances. Each adds the slope $|\beta|$ times a temperature rise to the stack's voltage rise and is divided by the rise of the
# cell held at the stack's first temperature profile; 1 is right.

# %%
say("""- **With the outlet temperature alone** (half its rise, slope at the inlet temperature): <<c19_min:.2f>> to <<c19_max:.2f>>.
- **With the mean temperature of the cell** (its rise, slope of the fresh cell at its first mean temperature): <<c20_min:.2f>> to <<c20_max:.2f>> for halved activities. For the added
  contact resistance of R3 it was run at 5000 A/m² and 1023 K only: at most <<c20_contact:.2f>> (both balances). The mean temperature needs sensors inside the stack, and both need the slope of the fresh cell at fixed temperature.

Of these two corrections the one with the mean temperature comes closer to 1, and it needs temperatures inside the stack. The other way that this page computes is to run the stack at
its first voltage, with the steam flow following the current, and to read the current (R5).""", **(C3 | L3))

# %% [markdown]
# ## Validation
#
# **Independent routes.** (1) `solve_bvp` for the insulated cells (rows of `check_values.csv`). (2) The held cell without a grid: at one temperature the mean of
# $1/j(U,q)$ over $q$ equals $1/j_m$, a quadrature. (3) The closed balance has an exact integral, $U - U_{tn} = \kappa\,(T_{out} - T_{in})$, corrected for the small difference of the two
# outlet temperatures; this holds by construction and tests the coding of the fluxes only. (4) The Jacobian against central differences.
#
# **Orders.** The upwind scheme is of first order. *Self-convergence* uses the differences between 50, 100 and 200 cells; the *error order* uses the distance to
# `solve_bvp` on 100 and 200 cells.

# %%
G, CL, RS = study("grids"), study("closure"), study("restarts")
table(["cell", "voltage: self-convergence; error order", "outlet temperature: self-convergence; error order"],
      [[k, f"{o[0]:.3f}; {e[0]:.3f}", f"{o[1]:.3f}; {e[1]:.3f}"] for k, o, e in
       zip(("printed balance, 5000 A/m²", "the same, electrodes halved", "printed balance, 7000 A/m²", "closed balance, 5000 A/m²"), G["_orders"], G["_err"])])
ALL_RESTARTS = len(CTX.run.restarts)
print(f"extrapolated voltage against solve_bvp, four cells: below 5e-6 V (here {G['c15_U']:.1e})")
print(f"extrapolated outlet temperature against solve_bvp:  below 0.005 K (here {G['c15_T']:.1e})")
print(f"held cell, extrapolated, against the quadrature:    below 1e-6 V (here {G['c15_held']:.1e})")
print(f"smallest change from 100 to 200 cells over the step tolerance of newton (1e-9): {G['c14_floor']:.3g}")
print(f"integral of the closed balance, 5000 and 7000 A/m²: below 1e-9 V (here {CL['c10_gap']:.1e})")
print(f"restarts of Newton's iteration: {RS['c16_restarts']} in the 8 baseline solves, {ALL_RESTARTS} in all {CTX.run.count} solves so far")

# %% [markdown]
# The two finite-volume grids and the `solve_bvp` route share the constant heat capacities, the chosen gas conductivities, the entropy read from Fig. 3 and the absence of a
# contact resistance. Their agreement does not test those; R3 shows how much the result moves with them.
#
# ### Reuse on a new case
#
# `stack_and_twin` and `hand_rule` (in `model.py`) on a condition that no result above uses: another current, another inlet temperature, another steam use.

# %%
U1 = study("reuse")
case = M.NEW_CASE
fresh = M.stack_and_twin(CTX.run, B0, **case)
old = M.stack_and_twin(CTX.run, M.aged(B0, OPT), **case)
print(f"{case['current']:.0f} A/m2, inlet {case['T_in']:.0f} K, steam use {case['use']}, closed balance, both electrodes halved")
for k in fresh:
    print(f"  {k:<10} {fresh[k]['voltage_V']:.4f} -> {old[k]['voltage_V']:.4f} V, outlet {fresh[k]['outlet_K']:.1f} -> {old[k]['outlet_K']:.1f} K")
print(f"  masking factor {U1['reuse_M']:.2f}, hand rule {U1['reuse_rule']:.2f}")
print(f"  aged stack at its first voltage: {U1['reuse_current']:.0f} A/m2")
print("\nwrong or unusual input:")
for kw in (dict(current=5000.0, use=1.2), dict(current=5000.0, voltage=1.3), dict(voltage=1.6), dict(current=10000.0, use=0.99),
           dict(current=5000.0, air=-1.0), dict(current=1000.0)):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            M.stack_and_twin(CTX.run, B0, **kw)
            msg = "warning: " + "; ".join(str(m_.message) for m_ in w)
        except (ValueError, RuntimeError) as e:
            msg = f"{type(e).__name__}: {e}"
    print(f"  {kw}: {msg}")

# %% [markdown]
# ### Claims and break table
#
# Every number that the page states is registered here with its check. The break table then injects a defect or a competing reading and records which claims fail.

# %%
CH = "chosen"
V = lambda rtol=1e-3, **k: dict(rtol=rtol, **k)
SPEC = [
    ("c1_fig3", "bound", dict(max=1.0, basis=CH, note="mV, largest RMS of five DIGITISED lines above 2500 A/m2; 1 px = 1.5 mV")),
    ("c1_fig4", "bound", dict(max=1.0, basis=CH, note="mV, largest RMS of five DIGITISED lines")),
    ("c1_fig6", "bound", dict(max=0.25, basis=CH, note="kJ/mol, one pixel of Fig. 6")),
    ("c2_count", "exact", dict(margin=RES["c2_margin"], min_margin=0.005, note="of 8 printed numbers of p. 133; margin in units of the last digit or of the limit")),
    *[(k, "value", V()) for k in ("c2_total", "c2_anode", "c2_ohmic", "c2_cathode", "c2_conc", "c2_973", "c2_1073", "c2_cut", "offset_mV", "fig6_cross")],
    ("fig1_dG", "bound", dict(min=-0.7, max=0.7, basis=CH, note="kJ/mol, Fig. 1 DIGITISED at 1023 K minus NIST; 1 px")),
    ("fig1_dH", "bound", dict(min=-0.7, max=0.7, basis=CH, note="kJ/mol, Fig. 1 DIGITISED at 1023 K minus NIST; 1 px")),
    ("c3_count", "exact", dict(margin=RES["c3_margin"], min_margin=0.02, note="of 2 printed voltages; margin in units of the last digit")),
    ("c3_energy_gap", "bound", dict(max=0.5, basis=CH, note="kJ/mol, against the printed 250.1")),
    *[(k, "value", V(1e-4)) for k in ("c3_U5000", "c3_U7000", "c3_energy", "c3_kWh")],
    *[(f"c4_T{j}", "bound", dict(max=0.5, basis=CH, note="K, RMS against DIGITISED Fig. 5")) for j in (5000, 7000)],
    *[(f"c4_V{j}", "bound", dict(max=2.0, basis=CH, note="mV, largest RMS of five DIGITISED lines, Figs. 7 and 8")) for j in (5000, 7000)],
    *[(f"c4_j{j}", "bound", dict(max=0.5, basis=CH, note="%, RMS against DIGITISED Fig. 9")) for j in (5000, 7000)],
    *[(k, "value", V()) for k in ("heat_left_out", "heat_left_out_fresh", "slope_model", "slope_drawn", "slope_closed")],
    ("c5_ratio3", "bound", dict(min=4.0, basis=CH, note="DIGITISED: rise at 1023 K in Fig. 3 over the rise between Figs. 7 and 8")),
    ("c5_ratio6", "bound", dict(min=4.0, basis=CH, note="DIGITISED: rise at 1023 K in Fig. 6 over the rise between Figs. 7 and 8")),
    *[(k, "value", V()) for k in ("c5_stack", "c5_fig3", "c5_fig6", "c5_worst")],
    ("c6_most_stack", "bound", dict(max=25.0, basis=CH, note="mV, the larger of the two heat balances")),
    ("c6_held", "bound", dict(min=100.0, basis=CH, note="mV")),
    ("c6_least_outlet", "bound", dict(min=40.0, basis=CH, note="K, the smaller of the two heat balances")),
    *[(k, "value", V()) for k in ("c6_stack", "c6_stack_closed", "c6_outlet", "c6_outlet_closed", "c6_M", "c6_M_closed", "c6_held_profile")],
    ("c7_M", "bound", dict(min=5.0, basis=CH, note="masking factor, the smaller of the two heat balances")),
    ("c7_frozen", "bound", dict(max=2.0, basis=CH, note="masking factor, exponentials at 1023 K")),
    ("c7_frozen_all", "bound", dict(max=2.0, basis=CH, note="masking factor, whole exchange currents at 1023 K")),
    *[(k, "value", V()) for k in ("c7_frozen_stack", "c7_frozen_outlet")],
    ("c8_count", "exact", dict(margin=RES["c8_margin"], min_margin=0.05, note="of 24 (12 conditions, two balances) with a factor above 3")),
    ("c8_layers_min", "bound", dict(min=4.5, basis=CH, note="nine cases, one thing changed")),
    ("c8_layers_max", "bound", dict(max=7.0, basis=CH, note="nine cases, one thing changed")),
    *[(k, "value", V()) for k in ("c8_min", "c8_max", "c8_min_closed", "c8_max_closed", "c8_profile_min", "c8_profile_max", "c8_least_outlet", "c8_stack_max",
                                  "c8_contact", "c8_contact_closed", "c8_use04", "c18_min", "c18_max")],
    *[(k, "value", V()) for k in ("r_nist_M", "r_nist_stack", "r_nist_outlet", "r_stack_min", "r_stack_max", "r_outlet_min", "r_outlet_max", "r_M_min", "r_M_max")],
    ("c9_closed_dev", "bound", dict(min=-0.2, max=0.2, basis=CH, note="rule over solved cell minus 1, closed balance")),
    ("c9_paper_dev", "bound", dict(min=-0.2, max=0.2, basis=CH, note="the same, printed balance with its own kappa")),
    *[(k, "value", V()) for k in ("c9_beta", "c9_kappa", "c9_kappa_own", "c9_rule", "c9_rule_own", "c9_printed", "c9_miss_min", "c9_miss_max", "c9_theta_min", "c9_theta_max",
                                  "c9_full_worst", "c9_rule_min", "c9_rule_max", "c9_mean_min", "c9_mean_max", "c9_corner_min", "c9_corner_max")],
    ("c10_gap", "bound", dict(max=1e-9, basis="identity", note="V, integral of the closed balance at 5000 and 7000 A/m2; zero by construction")),
    ("c11_h", "bound", dict(min=10.0, max=25.0, basis=CH, note="W/(m2 K), root of factor = 2")),
    ("c11_air", "bound", dict(min=3.0, max=6.0, basis=CH, note="air ratio, root of factor = 2")),
    ("c11_M_low", "bound", dict(max=2.0, basis=CH, note="factor with radiation to a furnace wall, emissivity 0.1")),
    *[(k, "value", V()) for k in ("c11_h_low", "c11_h_high", "c11_M_high", "c12_cold", "c12_hot")],
    ("c12_fall", "bound", dict(min=5.0, basis=CH, note="K, least fall of the outlet per 25 K of inlet, 973 to 1073 K")),
    ("c13_low", "bound", dict(min=4.5, basis=CH, note="rule with second-hand measured resistances, lowest rounding corner")),
    ("c13_high", "bound", dict(max=7.0, basis=CH, note="the same, highest rounding corner")),
    ("c13_M", "value", V()),
    ("c14_min", "bound", dict(min=0.9, max=1.1, basis="theory", note="self-convergence, 50-100-200 cells, four cells, voltage and outlet")),
    ("c14_max", "bound", dict(min=0.9, max=1.1, basis="theory", note="the same, largest")),
    ("c14_err_min", "bound", dict(min=0.9, max=1.1, basis="theory", note="error order against solve_bvp, 100-200 cells, smallest")),
    ("c14_err_max", "bound", dict(min=0.9, max=1.1, basis="theory", note="the same, largest")),
    ("c14_floor", "bound", dict(min=1e3, basis=CH, note="smallest grid difference over the step tolerance of newton")),
    ("c15_U", "bound", dict(max=5e-6, basis=CH, note="V, extrapolated against solve_bvp, four cells")),
    ("c15_T", "bound", dict(max=0.005, basis=CH, note="K, extrapolated against solve_bvp, four cells")),
    ("c15_held", "bound", dict(max=1e-6, basis=CH, note="V, held cell against quadrature")),
    ("jac_error", "bound", dict(max=1e-4, basis="tolerance", note="NumJac and hand-written derivatives against central differences")),
    ("c17_gap", "bound", dict(max=0.03, basis=CH, note="current ratios of stack and held cell, five conditions, closed balance")),
    *[(k, "value", V()) for k in ("c17_stack", "c17_stack_closed", "c17_held", "c17_current", "c17_feed", "c19_min", "c19_max", "c20_min", "c20_max",
                                  "c20_contact", "c22_feed_min", "c22_feed_max", "c22_held_min", "c22_held_max", "c21_cur_min", "c21_cur_max", "c21_in_min", "c21_in_max",
                                  "c8_area", "c8_area_closed", "c8_edge_min", "c8_edge_max", "c13_gas_min", "c13_gas_max")],
    *[(k, "value", V()) for k in ("reuse_M", "reuse_rule", "reuse_current")],
]
for k_, kind, o_ in SPEC:
    if kind == "exact":
        claims.exact(k_, int(RES[k_]), **o_)
    else:
        getattr(claims, kind)(k_, float(RES[k_]), **o_)
# the numbers of the opening
for lit, k_ in (("110", "c6_held"), ("18", "c6_stack"), ("15", "c6_stack_closed"), ("46", "c6_outlet"), ("47", "c6_outlet_closed"), ("60 %", "c17_stack"), ("60 %", "c17_stack_closed")):
    claims.says(lit, k_)

# %%
W = lambda **k: replace(B0, **k)
A = lambda **k: replace(OPT, **k)
ROWS = [  # (label, base configuration, options, studies rerun)
    ("ratios of Eq. 10 exchanged", W(ratios="exchanged"), OPT, ("electro", "published", "reuse")),
    ("entropy of NIST", W(dS_extra=0.0), OPT, ("electro", "published", "headline")),
    ("reaction enthalpy 1 kJ/mol higher", W(dH_extra=1000.0), OPT, ("electro", "published")),
    ("reaction enthalpy and entropy 1 kJ/mol and 1 J/(mol K) higher", W(dH_extra=1000.0, dS_extra=5.0), OPT, ("electro",)),
    ("closed balance used for the redraw", W(balance="closed"), OPT, ("published", "layers")),
    ("gas heat capacity 5 % higher", W(f_cp_C=1.05), OPT, ("published", "headline", "scale")),
    ("drawn line of Fig. 8 read 10 mV high", B0, A(fig8_shift=0.010), ("published", "drawn")),
    ("Figs. 3 and 6 read at 5100 instead of 5000 A/m2", B0, A(read_at=(5100.0, 7000.0)), ("drawn",)),
    ("anode activity, electrolyte resistance and diffusivity 10 % worse", W(f_a=0.9, f_e=1.1, D_eff=0.9 * B0.D_eff), OPT, ("electro",)),
    ("Figs. 3 and 4 read 2 mV high", B0, A(fig_shift=0.002), ("electro",)),
    ("heat loss of 100 W/(m2 K)", W(h_loss=100.0), OPT, ("headline",)),
    ("activity 0.9 instead of 0.5", B0, A(aged=(("f_c", 0.9), ("f_a", 0.9))), ("headline", "corners", "corners_use", "constant_voltage", "ends")),
    ("exponentials frozen in all cases", W(frozen="exp"), OPT, ("headline", "layers", "corners", "inlets")),
    ("the frozen runs freeze the electrolyte only", B0, A(freeze=("electrolyte", "electrolyte")), ("headline",)),
    ("steam use 0.6 instead of 0.8", W(use=0.6), OPT, ("readings", "ranking", "hand_rule", "inlets", "constant_voltage")),
    ("hand rule with theta = 1", B0, A(theta=1.0), ("hand_rule", "corners", "reuse")),
    ("kappa without the oxygen", B0, A(kappa_oxygen=False), ("closure", "hand_rule")),
    ("small ageing taken as 0.5 instead of 0.98", B0, A(small=0.5), ("hand_rule",)),
    ("heat lost on both faces of the interconnect", W(loss_faces=2.0), OPT, ("ends",)),
    ("heat capacity of the sweep air halved", W(f_cp_air=0.5), OPT, ("ends",)),
    ("furnace loss left out", B0, A(no_loss=True), ("ends",)),
    ("resistance constant in temperature", B0, A(constant_resistance=True), ("measured",)),
    ("resistance at 850 C taken from the fuel cell column", B0, A(asr=(0.55, 0.16)), ("measured",)),
    ("gas means instead of downstream values (second order)", W(box=True), OPT, ("grids",)),
    ("held cell solved 1 K warmer than its quadrature", B0, A(twin_T=1.0), ("grids",)),
    ("one molar mean heat capacity in the pymrm route only", B0, A(route=(("balance", "molar"),)), ("grids",)),
    ("Jacobian 0.1 % too large", B0, A(route=(("balance", "molar"),)), ("jacobian",)),
    ("aged stack compared at constant current", B0, A(hold_current=True), ("constant_voltage",)),
    ("steam feed kept instead of the steam use", B0, A(voltage_hold="feed"), ("constant_voltage",)),
    ("no temperature correction", B0, A(correct=False), ("corners", "layers")),
    ("steam use kept in the five conditions of the feed table", B0, A(feed_hold="use"), ("constant_voltage",)),
    ("sensitivity: current raised 20 % instead of 10 %", B0, A(scale_current=1.2), ("scale",)),
    ("sensitivity: inlet 20 K colder instead of 10 K", B0, A(scale_inlet=-20.0), ("scale",)),
]
claims.define_rows([r_[0] for r_ in ROWS])
_s = time.time()
BREAK = []
for label, cfg, opt, only in ROWS:
    got = M.compute(CTX, cfg, opt, only)
    for k_, kind, o_ in SPEC:
        if k_ in got:
            BREAK.append((label, k_, got[k_], claims.breaks(label, k_, got[k_])))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect or competing reading':<66} {'failed':>6}  examples (claim: value with the defect)")
for r_ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_[0] and c_]
    print(f"{r_[0]:<66} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + f"; {CTX.run.count} solves)")

# %% [markdown]
# **What the page does not claim.** That a stack was measured to behave so. That a real, controlled stack behaves so. That the voltage shows nothing: R3 gives the size of the rise and compares it with the effect of more current and of a colder inlet. How fast cells
# age. What happens just after a change. That the masking factor is a constant.

# %% [markdown]
# ## What pymrm adds
#
# The transport and conduction operators, `NumJac` for the pointwise laws and `newton` solve the coupled boundary-value problem with the voltage and the flow averages as
# unknowns, in a few iterations from a uniform guess. `check_jacobian`, `observed_orders` and `find_roots` supply the checks and the crossings. The paper's equations do not need better numerics than its authors had. What the page adds
# to the paper is the held cell, the closed heat balance, heat loss, sweep air, constant voltage and the hand rule.

# %% [markdown]
# ## Reuse
#
# - **Your cell:** change the constants in `model.Config` and set `dS_extra=0`: its default, 4.0 J/(mol K), was read from Fig. 3 of Udagawa et al. and lowers the
#   reversible voltage of a held cell by the offset printed in R1. Then call `stack_and_twin(run, cell, current=... or voltage=..., use=, T_in=, air=, h_loss=)` with
#   `run = Runner(Thermo.from_shomate(table))`; `use`, `T_in`, `air`, `h_loss` and the starting current of a voltage search are taken from `cell` unless given. It returns voltage, outlet
#   temperature and current of the insulated stack and of the held cell, by default with the closed balance (with `voltage=` both cells get that voltage; for the current ratios of R5 the held cell needs a call at its own first voltage), and no masking factor: call it for the fresh and for the aged cell; the
#   factor is the rise of the held cell over the rise of the stack.
#   Ageing goes into `f_c`, `f_a` (activity), `f_e` (electrolyte resistance) or `r_add` (contact resistance, ohm m²). The function raises when no solution is found, when the steam use
#   is outside (0, 1), when the local current changes sign or the steam runs out, and it warns outside the scanned window.
# - **Scanned window:** 2000 to 10,000 A/m², 973 to 1073 K at the inlet, steam use 0.4 to 0.9, air ratio up to 8.5, heat loss up to 200 W/(m² K); current, inlet temperature and steam use were varied together, sweep air and heat loss one at a time at the base condition. The other constants of a cell (gas feed, length, pressure) and the computed temperatures raise no warning. The masking factor differs from the base condition there: read it from `stack_and_twin`.
# - **The hand rule** (`hand_rule`) gives the size near the base condition. Do not use it for a trend with current or inlet temperature: R4 shows misses by a factor of about two,
#   and it does not warn inside the scanned window.
# - **Constant current:** read the outlet temperature together with the voltage. In an insulated stack the heat balance ties the two (R4), so the outlet is the larger signal, not an independent one. A correction of the voltage with the mean temperature of the cell needs temperatures inside the
#   stack, and both corrections need the slope of the fresh cell at fixed temperature (R6).
# - **Where the message does not hold:** heat loss, much sweep air, constant voltage, heaters that hold the temperature (the case of Buttler and Spliethoff 2018, p. 2450), a stack in which only some
#   cells have aged, and transients.
# - **Another gas balance:** use `balance="closed"` for a stack; `"paper"` is for redrawing the figures. Sweep air works with the closed balance and raises otherwise.
# - **Related pages:** `J3.8` (planar fuel cell, flow arrangements), `J3.9` (PEM electrolyser without a heat balance), `J3.27`, `J3.1`, `D3.8` (the NIST rows).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

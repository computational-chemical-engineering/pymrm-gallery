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
# title: "After Noorman et al. (2007): each of the two mixings of a chemical-looping bed saves a different part of the heat"
# description: "A packed bed of copper oxide burns methane without mixing it with air. A model of its cycle gives the share of the heat of the fuel that leaves as air above 1200 K with both mixings of the bed, with one and with none, and what the mixing costs in copper oxide and steam."
# categories: [sec:I, struct:S4, struct:S5, struct:S10, tier:T1, data:tier4, phase:gas-solid]
# date: 2026-12-26
# ---
#
# # After Noorman et al. (2007): each of the two mixings of a chemical-looping bed saves a different part of the heat
#
# **Catalog ID:** `I1.17` · **Structures:** `S4`, `S5`, `S10` · **Tier:** T1
#
# **Chemical-looping combustion burns a fuel with the oxygen of a metal oxide, so that the CO2 leaves without nitrogen; in a packed bed, air and fuel
# take turns. Noorman et al. (2007) propose to mix such a bed for a short time after each turn, by mild fluidisation, preferably with steam. In a
# calculation with complete and instant mixing for the copper bed of their example the two mixings together raise the share of the heat of the fuel that
# leaves as air above 1200 K by 4 to 9 points, to more than 92 %, and each saves a different part: mixing after the air keeps heat out of the CO2 and
# steam, mixing before the air lowers the loss with air that leaves too cool.** In the four sets of input data used here one mixing alone brings at most
# two thirds of the gain. The two papers give no amount of steam for the mixing; raising 10 to 18 kg from water, per m² of bed and cycle, would use up
# the whole gain.
#
# In the four sets, 92 to 94 % of the heat of the fuel leaves as air above 1200 K with both mixings and 85 to 89 % with none; mixing only before the air
# brings three to six tenths of that gain. Mixing only after the air brings up to half of it, but in two of the four sets it lowers the share by 0.3 to
# 0.4 points. The two mixings are the proposal of the paper. For the one before the air it also names the reuse of heat: "essentially the heat is reused by efficient back-mixing of the stored energy" (p. 4218); this
# page adds the size of the gain, its split over the two mixings and the price. The gain falls to 1 to 4 points when air down to 1100 K is useful; this
# is a calculation, the two papers measure no such cycle. Over the 88 cases of the scan below, each with at most one input changed, the gain is 1.6 to 19 points. With a reduction three times
# faster, or a feed 50 K hotter, mixing after the air alone brings up to nine tenths of the gain; with 25 % copper oxide, or with air down to 1100 K, it
# brings all of it in one of the four sets. After the fuel 8 to 12 % of the copper oxide is left unused with both mixings and 1 to 6 % with none. The
# steam counts all heat for it as lost hot air; when waste heat raises a part of it, the gain pays for more steam. All numbers hold for four sets of
# input data that the page explains below and for mixing that is complete and instant, those outside the scan also for one bed length and one flow of
# air and fuel; if each mixing levels only half of the differences in temperature and oxide, 62 to 72 % of the gain stays.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.27.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "I1.17-noorman-packed-bed-chemical-looping"  # equals the page directory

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
# Imports. model.py: the bed, the cycle and its heat budget in pymrm, and the front theory by hand.
# studies.py: the runs behind each result, every defect as an argument.
import re
import time
import warnings
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M
import studies as S

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:format>>`` is filled from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


def timed(label, function, *args, **kw):
    """Run a study and note its time."""
    t0 = time.time()
    out = function(*args, **kw)
    TIMES[label] = TIMES.get(label, 0.0) + time.time() - t0
    return out


# %% [markdown]
# ## Background
#
# A gas turbine needs hot air, and CO2 is easiest to store when it is not diluted with nitrogen. Chemical-looping combustion serves
# both: a metal oxide (the *carrier*) gives its oxygen to the fuel, which leaves as CO2 and steam, and is then oxidised again by air, which leaves
# hot. Usually the carrier travels between two fluidised beds. Noorman, van Sint Annaland and Kuipers (2007) keep it in a packed bed and
# switch the gas instead. One turn of fuel or of air is called a *half cycle* here, or fuel period and air period.
#
# During the air period two fronts travel through the bed. At the fast *reaction front* the oxygen is used up and the metal becomes oxide. The slow
# *heat front* follows, where cold air cools the bed. Between them lies hot bed, so the outlet gives air of one temperature, the *plateau*, until the
# heat front arrives. When the air stops, the end of the bed is still hot, and the fuel that follows carries that heat out with the CO2 and steam.
#
# The paper proposes to mix the bed for a short time after each half cycle, to level temperature and concentrations (pp. 4212 and 4219). For the mixing before the air it
# gives two more reasons: an even start of the air period, so that the outlet temperature varies less and the particles stay cooler (p. 4217), and the reuse of the stored heat
# (p. 4218). It names mild fluidisation, "preferably with steam and close to incipient fluidization conditions" (p. 4217). What does each of the two mixings bring?

# %% [markdown]
# ## The published model
#
# The reactions are 2 Cu + O2 → 2 CuO and 4 CuO + CH4 → 4 Cu + CO2 + 2 H2O. Table 3 of the paper (p. 4216) has balances for the gas, the solid and
# one temperature for gas and solid, and a rate $r_i = k_{eff}\,C_i^n\,C_j^m$. The page solves the same balances in this form, per m² of bed:
#
# $$\frac{\partial F_i}{\partial x} = -r_i,\qquad
#   a_0\frac{\partial X}{\partial t} = 2\,r_{ox}\ \text{(air)}\quad\text{or}\quad -4\,r_{red}\ \text{(fuel)},$$
#
# $$\frac{\partial}{\partial t}\Big[C_{bed}(X)\,(T-T_r)\Big] = -\frac{\partial}{\partial x}\Big[C_{gas}\,(T-T_r)\Big]
#   +\frac{\partial}{\partial x}\Big(\lambda\frac{\partial T}{\partial x}\Big) + r_i\,q_i .$$
#
# $F_i$ is the molar flow of oxygen or methane, $X$ the oxidised fraction of the copper, $a_0$ the copper per m³ of bed, $C_{gas} = \sum F_i c_i$ the heat
# capacity flow of the gas, and $q_i$ the heat released at $T_r$ = 1273 K. Because both enthalpies are counted from $T_r$, the heat of reaction at any other
# temperature follows by itself. The rates are
#
# $$r_{ox} = k_{ox}\,e^{-E_{ox}/RT}\,C_{O_2}\,\frac{1-X}{1-X+0.02},\qquad
#   r_{red} = k_{red}\,e^{-E_{red}/RT}\,C_0^{0.4}\,\frac{y}{(y^2+y_s^2)^{0.3}}\;g(X),$$
#
# with $y$ the mole fraction of methane, $C_0 = P/RT$, and $g = X/(X+0.02)$ (order 0 in the oxide, the paper's $m = 0$, p. 4217) or $g = X$ (order 1, fitted to a measurement
# below). The orders 1 and 0.4 and the activation energies 15 and 60 kJ/mol are those of Table 4.
#
# **Fronts by hand** (Eqs. 1 to 5 of the paper, p. 4213). The reaction front moves with $v_r = 2F_{O_2}/(a_0 X_r)$, where $X_r$ is the share of the oxide that takes part, the heat front with $v_h = C_{gas}/C_{bed}$. The air raises the bed by
#
# $$\Delta T_{ox} = \frac{F_{O_2}\,q_{ox}(T_0)}{v_r\,C_{bed} - C_{gas}} .$$
#
# The paper calls the heat front $w_1$ and the reaction front $w_2$; the 2010 paper has the names the other way round, so this page uses its own.
#
# | symbol | meaning | code |
# |---|---|---|
# | $F_i/F_{i,in}$, $T$, $X$ | the three unknowns per cell | `u[bed, cell, 0:3]` |
# | $a_0$, $C_{bed}$ | copper, mol/m³; heat capacity of the bed, J/(m³ K) | `Case.a0`, `Case.C_bed` |
# | $q_{ox}$, $q_{red}$ | heats of reaction at 1273 K, J/mol O2 and CH4 | `Case.q_ox`, `Case.q_red` |
# | $v_r$, $v_h$ | velocities of reaction front and heat front, m/s | `front_theory` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed (Table 4, p. 4217).** Air 1.0 kg/(m² s) with 23 % oxygen by mass, methane 0.1 kg/(m² s), both at 873 K; bed 1.0 m, 3 bar, solid volume fraction 0.6,
# solid density 3000 kg/m³, particles 2 mm, 20 % active material by mass; heats of reaction 296 kJ per mol O2 and 210 kJ per mol CH4. Rules of the cycle (section 4.4, p. 4219): the air
# stops when the outlet falls below 1200 K, the fuel when the methane at the outlet exceeds a mass fraction of 0.05, and both temperature and
# concentrations are levelled after each half cycle.
#
# **Heat data: two sets.** Fig. 8 draws a rise of 315 K for the oxidation of a fully reduced bed. The heat of reaction of Table 4 (296 kJ per mol O2) with tabulated heat capacities gives about 410 K. The paper does not print the heat capacities used for Fig. 8. The rise and the times of the two fronts in the figure fix the ratio of the heat of reaction to the heat capacity of air, not the two values: with the tabulated heat capacity of air the figure corresponds to 245 to 270 kJ per mol O2. The page therefore carries two sets: the printed heat with tabulated heat capacities, and a set fitted to Fig. 8 (249 kJ per mol O2, solid heat capacity 9 % above the tables), which gives the plateaus of Fig. 14 within 4 K, 1268 K at the end where the text gives 1270 K.
#
# The *fitted set* comes first in every table: it follows Fig. 8 and stays below the temperature at which copper oxide gives off oxygen. It was fitted with four numbers (heat of oxidation, heat
# capacity of the solid, conductivity 4.4 W/(m K), oxidation rate) to four readings of Figs. 7a and 8. The *printed set* has the conductivity from a correlation (Zehner-Schlünder with radiation, axial
# mixing, gas film) and only its oxidation rate read from Fig. 7a.
#
# **Rates.** Table 4 gives k0 in 1/s. The effective rate constant of Table 3 also contains the internal surface area, a factor for the transport inside the particle and the external mass transfer; their values are not printed. The page reads the rates per bed volume from Figs. 7 and 16 and from the breakthrough measured in 2010.
# The *rate of Fig. 16* has order 0 in the oxide; the *measured rate* has order 1. Two sets of heat data and two rates make the four sets of this page.
#
# **CHOSEN by the page.** Heat capacities from the NIST tables at 1100 K, constant; gas without hold-up and without axial dispersion; constant pressure; the rounding 0.02 where the oxide or the copper runs out, and an
# order in methane that goes to 1 below $y_s$ = 1 % of the feed; mixing that is complete, instant and takes no heat away; no heat loss to the surroundings; the test for the
# end of the air starts at half the time of the heat front; the *share*, defined as the heat above the feed temperature in the air that leaves above 1200 K, over the heat of combustion of the methane **fed**. All thresholds of the claims were set with known
# planning values, before the page was run.

# %%
F, P = M.make("F", "Fig. 16"), M.make("P", "Fig. 16")
print("tabulated heat capacities at 1100 K, J/(mol K): " + ", ".join(f"{k} {v:.2f}" for k, v in M.CP.items()))
print(f"{'':<34}{'fitted set (F)':>16}{'printed set (P)':>17}")
for lab, f in (("heat of oxidation, kJ/mol O2", lambda c: c.q_ox / 1e3), ("factor on the solid heat capacity", lambda c: c.cp_solid),
               ("conductivity in air, W/(m K)", lambda c: c.lam0 + c.lam1 * 1152 + c.lam2 * 1152**2), ("k_ox, 1/s", lambda c: c.k_ox),
               ("heat of the fuel at 873 K, kJ/mol", lambda c: c.q_fuel() / 1e3)):
    print(f"{lab:<34}{f(F):16.4g}{f(P):17.4g}")
print("k_red, (mol/m3)^0.6/s: " + ", ".join(f"{k} {v['k_red']:.0f} (order {v['m_oxide']:g} in the oxide)" for k, v in (("Fig. 16", M.RATE_FIG16), ("measured", M.RATE_MEASURED))))

# %% [markdown]
# ## The data
#
# All data are DIGITISED (tier 4); each file has a provenance sidecar.
#
# - **Noorman et al. (2007), Figs. 7a, 8, 10b, 14, 15, 16:** curves that the authors calculated, no measurements. Figs. 7a and 8 are fitted by the fitted set. The late peaks of Fig. 10b and the plateaus of
#   Fig. 14 are predicted. Figs. 15 and 16 give the reduction rate: the temperature at which the fuel starts and the length of the methane front. The times of the half cycles stand beside the model in the table at the end of R1. Figs. 9 and 11 to 13 (other
#   flows and rates, single half cycles) are not used; the scan in R4 covers other flows and rates.
# - **Noorman et al. (2010), Figs. 6 and 8: measured** in a tube of 30 mm with 12.5 % copper oxide on alumina: methane at the outlet during two reductions, and
#   the largest temperature rise along the bed. Single half cycles that start from an even temperature.
# - **`scan88.csv`:** 21 changes of the input and the base case, each for the four sets, calculated with this page's `model.py`; four of these cases are run again below.
# - **`check_values.csv`:** calculated by a separate script, not by this page.

# %%
FILES = ["noorman-2007-figs.csv", "noorman-2007-fig10b-peaks.csv", "noorman-2010-fig6.csv", "noorman-2010-fig8.csv", "scan88.csv", "check_values.csv"]
D07, PEAKS, D6, D8, SCAN88 = (load_data(f, page=PAGE) for f in FILES[:5])
for f in FILES:
    print(cite_data(load_meta(f, page=PAGE)))
fig = lambda s: D07[D07.series == s]     # noqa: E731
plateau_fig8 = float(fig("fig8_plateau").value.mean())
o2 = fig("fig7a_O2").query("t_s == 240").set_index("value").x_m
READ = (plateau_fig8, *fig("fig8_numerical").sort_values("t_s").t_s, float(o2[0.1] - o2[0.9]))
print(f"read for the fit: plateau {READ[0]:.1f} K, outlet at 1050 K after {READ[1]:g} s and at 1000 K after {READ[2]:g} s, O2 front {READ[3]:.4f} m long")

# %% [markdown]
# ## PyMRM implementation
#
# The unknowns are an array `(bed, cell, 3)`: 16 beds (four sets, four ways of mixing) lie side by side on the first axis. Each bed has its own time step, and a bed
# whose half cycle has ended waits with step 0. The parts from pymrm:
#
# - `construct_convflux_upwind` and `construct_div` for the gas, an algebraic row without a time derivative; the reaction sees the mean of the two faces of its cell;
# - `ConvFluxTVD` with the van Leer limiter for the temperature on the faces, with its Jacobian, and `construct_grad` for the conduction;
# - `NumJac` for the reaction and the stored heat, which need one cell only;
# - `newton` with a banded solver for the two stages of SDIRK2, a second-order implicit time step.
#
# Boundary conditions, in terms of $x$: at the inlet the gas enters at 873 K and $\partial T/\partial x = 0$ for the conduction; at the outlet the gas carries the temperature of the last cell out
# (`{"outflow": True}`) and $\partial T/\partial x = 0$. The heat flux is balanced as an enthalpy, so the heat budget of a cycle closes to the tolerance of `newton`.
#
# The end of a half cycle is the root of the stop rule in the length of the last time step, found for each bed on its own.

# %%
BASE = timed("16 beds, n = 100", S.cycles)
print(f"{'set':<17}{'mixing':<17}{'cycles':>6}{'steps halved':>14}")
for (h, r, s), q in BASE.items():
    print(f"{h + ', ' + r:<17}{s:<17}{q['cycle']:6d}{q['halved']:14d}")
assert max(q["cycle"] for q in BASE.values()) <= 12 and sum(q["halved"] for q in BASE.values()) == 0

# %% [markdown]
# **The Jacobian.** The next cell compares it entry by entry with central differences on a state 60 s after the start of a half cycle, from an even bed (100 cells). `checks.check_jacobian`, which probes random directions,
# reports a mismatch on some of these states, so the cell also looks where the difference sits: it repeats the comparison without the cells whose neighbours have almost the same temperature, where the limiter switches within
# the step of the difference, with the first-order upwind face, which has no limiter, and in the air period with a step of 1e-8 instead of the 1e-6 that `NumJac` takes.

# %%
JAC = {(air, lim): timed("Jacobian", S.jacobian_check, air, lim) for air in (False, True) for lim in ("vanleer", "upwind")}
JAC_FINE = timed("Jacobian", S.jacobian_check, True, "upwind", eps_jac=1e-8)
print("gas   face      step of NumJac   check_jacobian   largest difference: all entries   cells with a temperature step (number)")
for (air, lim, eps_jac), q in [((a, l, 1e-6), v) for (a, l), v in JAC.items()] + [((True, "upwind", 1e-8), JAC_FINE)]:
    print(f"{'air' if air else 'fuel':<6}{lim:<10}{eps_jac:<17g}{'passes' if q['ok'] else 'fails':<17}{q['all']:<33.1e}{q['steep']:.1e} ({q['cells']})")
assert JAC[True, "upwind"]["field"] == 2 and JAC[True, "upwind"]["X_cell"] > 0.999     # the largest difference sits in the oxide column of a fully oxidised cell
say("Two things show here, and neither is a missing term. With the van Leer face the largest difference (<<a:.2f>>) sits in cells without a temperature step, where the limiter switches within the step of the difference. "
    "With the upwind face the largest difference in the air period is <<b:.0e>>, in the oxide column of fully oxidised cells, where the entry is <<e:.1f>>: the rounded rate (1 - X)/(|1 - X| + <<x:g>>) bends within the step <<s:g>> that `NumJac` takes. "
    "With a step of <<t:g>> the difference is <<c:.0e>>. `check_jacobian` still fails with the upwind face in the air period, also with the smaller step; the page does not trace that further. "
    "The solution is fixed by the residual; the Jacobian sets only the number of Newton steps.",
    a=max(q["all"] for q in JAC.values()), b=JAC[True, "upwind"]["all"], e=JAC[True, "upwind"]["entry"], x=M.make("P", "measured").eps_X, s=1e-6, t=1e-8, c=JAC_FINE["all"])

# %% [markdown]
# **Check values.** Closed balances over the two fronts and the periodic cycle of the printed set with the measured rate, mixed twice and unmixed, from a separate script (method of lines, fourth-order differences, gas integrated exactly,
# scipy only). The rows for heat capacities, oxide content and front velocities guard the transcription of the equations. The cycle rows are an independent route in space, time and form of the heat balance; they share the rate law and the fitted constants
# with this page. The rows `lab_v_reaction` use the molar mass of CuO, not the mean of R2.

# %%
def computed_checks(B):
    """The page's value for every row of the check table."""
    c, f = M.make("P", "measured"), M.make("F", "measured")
    a, b, u = M.front_theory(c, T0=873.0), M.front_theory(c), M.front_theory(f)
    lab = {x: S.lab_fronts(M.M["CuO"], x) for x in (1.0, 0.79)}
    out = {f"cp_1100K_{k}": v for k, v in M.CP.items()}
    out.update(oxide_mol_per_m3=c.a0, v_reaction_front_ox=a["v_reaction"], v_reaction_front_red=a["v_reduction"], v_heat_front=a["v_heat"],
               combustion_heat_873K=c.q_fuel(), rise_ox_from_873K_printed_heat=a["rise_ox"],
               rise_ox_from_873K_reading_F=M.front_theory(f, T0=873.0)["rise_ox"], rise_red_from_873K_P=b["rise_red"], plateau_unmixed_P=b["plateau"],
               rise_red_from_873K_F=u["rise_red"], plateau_unmixed_F=u["plateau"], lab_v_heat=lab[1.0]["v_heat"])
    out["loss_percent_per_100K_products"], out["loss_percent_per_100K_nitrogen"] = M.loss_per_100K(c)
    out["lambda_static"], out["lambda_at_1_kg_m2_s"] = M.conductivity()
    for tag, x in (("1", 1.0), ("0.79", 0.79)):
        out[f"lab_rise_ox_X{tag}"], out[f"lab_v_reaction_X{tag}"] = lab[x]["rise"], lab[x]["v_reaction"]
    out["lab_rise_ox_X0.79_heat_of_reading_F"] = S.lab_fronts(M.M["CuO"], q_ox=f.q_ox)["rise"]
    for tag, s in (("mixed_twice", "both"), ("unmixed", "none")):
        q = B["P", "measured", s]
        out.update({f"{tag}_plateau_K": q["plateau"], f"{tag}_hot_share_of_fed": q["share"] / 100, f"{tag}_hot_share_of_burnt": q["share"] / (100 - q["slip"]),
                    f"{tag}_hot_time_s": q["hot"], f"{tag}_oxide_left": q["oxide"] / 100, f"{tag}_slip": q["slip"] / 100})
    out["gain_points_of_fed"] = 100 * (out["mixed_twice_hot_share_of_fed"] - out["unmixed_hot_share_of_fed"])
    return out


CHECK = computed_checks(BASE)
CHECK_DEV = assert_check_values(CHECK, page=PAGE)
MOL = load_data("check_values.csv", page=PAGE).set_index("name").value      # method of lines

# %% [markdown]
# ## Results
#
# ### R1. The curves of the 2007 paper with the fitted set

# %%
FIT = timed("Figs. 7, 8, 10", S.fit_check, READ)
RED = timed("cycle on 200 cells", S.redraw, BASE)
first, last = RED
drawn14 = [float(fig("fig14_outlet").query("t_s == @t").value.iloc[0]) for t in (1000, 3000, 4800, 12400)]
calc14 = [first[i]["plateau"] for i in range(3)] + [last["plateau"]]
peak = PEAKS.set_index("curve").T_K
R1 = dict(fig8=FIT["value"][0] - READ[0], b=FIT["runs"][2]["peak"] - peak["b"], c=FIT["runs"][3]["peak"] - peak["c"],
          fig14=max(abs(a - b) for a, b in zip(calc14, drawn14)))
print("fitted readings of Figs. 7a and 8           read    this page   last correction of the fit, %")
for lab, a, b, s in zip(("plateau, K", "outlet at 1050 K, s", "outlet at 1000 K, s", "O2 front at 4 min, m"), READ, FIT["value"], FIT["step"].values()):
    print(f"  {lab:<36}{a:10.5g}{b:12.5g}{100 * s:12.2f}")
print("predicted, K                                read    this page")
for lab, a, b in (("Fig. 10b, late peak of curve b", peak["b"], FIT["runs"][2]["peak"]), ("Fig. 10b, late peak of curve c", peak["c"], FIT["runs"][3]["peak"]),
                  *((f"Fig. 14, plateau of cycle {k}", x, y) for k, x, y in zip(("1", "2", "3", "7 (periodic)"), drawn14, calc14))):
    print(f"  {lab:<36}{a:10.1f}{b:12.1f}")

# %%
fg, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
for i, lab, col in ((0, "a: even bed", "C0"), (2, "b: inlet end 100 K warmer", "C1"), (3, "c: inlet end 150 K warmer", "C2")):
    r = FIT["runs"][i]
    ax[0].plot(r["t"], r["T"], color=col, label=lab)
ax[0].plot(FIT["runs"][1]["t"], FIT["runs"][1]["T"], color="0.6", ls="--", label="a with the printed set")
a = fig("fig8_plateau")
ax[0].plot(a.t_s, a.value, "ko", ms=4, label="Figs. 8 and 10b, read")
a = fig("fig8_numerical")
ax[0].plot(a.t_s, a.value, "ko", ms=4)
ax[0].plot(PEAKS.t_s, PEAKS.T_K, "ko", ms=4)
ax[0].set(xlabel="time, s", ylabel="outlet temperature, K", xlim=(500, 2200), title="One air period of a fully reduced bed")
ax[0].legend(fontsize=8)
ax[1].plot([1, 2, 3, 7], drawn14, "ko", label="Fig. 14, read")
ax[1].plot([1, 2, 3, 7], calc14, "C0x", ms=8, label="fitted set, rate of Fig. 16")
ax[1].set(xlabel="cycle", ylabel="plateau, K", ylim=(1200, 1300), title="Mixed after each half cycle, first cycle from 873 K")
ax[1].legend(fontsize=8)
fg.tight_layout()
plt.show()

# %%
say("The four constants of the fitted set sit at the root of their four equations: one more Newton step would change the heat of oxidation by <<dq:.2f>> % and none of the four by more than <<dm:.1f>> %. "
    "The two late peaks of Fig. 10b are predicted within <<p:.1f>> K. The plateaus of Fig. 14 are met within <<f:.2f>> K (reading error 0.6 K). "
    "With the printed set the plateau of Fig. 8 is <<pp:.0f>> K.",
    dq=100 * abs(FIT["step"]["q_ox"]), dm=np.ceil(1000 * max(abs(v) for v in FIT["step"].values())) / 10, p=np.ceil(10 * max(abs(R1["b"]), abs(R1["c"]))) / 10, f=R1["fig14"], pp=FIT["printed_heat"][0])
OX922 = timed("cycle on 200 cells", S.reduction_from, float(fig("fig15_begin_reduction").value.iloc[0]))
REDRAW = dict(redraw_start_air_K=last["T_before_air"], redraw_fuel_s=last["t_fuel"], redraw_air_s=last["t_air"], redraw_hot_s=last["hot"],
              redraw_oxide_cycle=last["oxide"], redraw_oxide_single=100 * OX922[0], redraw_slip=last["slip"])
print("claims redraw_*: " + ", ".join(f"{k[7:]} {v:.2f}" for k, v in REDRAW.items()))

# %% [markdown]
# **The redrawn cycle.** Fitted set, rate of Fig. 16, mixed after each half cycle, on 200 cells.
#
# | quantity | drawn or printed | model |
# |---|---|---|
# | start of the oxidation | 1015 K | 998 K |
# | fuel period | 179 to 185 s | 164 s |
# | air period | 1718 s | 1750 s |
# | time above 1200 K | text 1300 s, Fig. 14 about 1455 s (the text does not say which temperature it counts) | 1464 s |
# | methane that leaves unburned | text below 1.5 % | 2.0 % |
# | mean oxide of Fig. 16 | 0.10 | 0.10 for one reduction of a fully oxidised bed |

# %% [markdown]
# ### R2. Two fronts by hand, and the bed measured in 2010

# %%
HAND = {k: M.front_theory(M.make(k, "measured")) for k in "FP"}
HAND0 = {k: M.front_theory(M.make(k, "measured"), T0=873.0) for k in "FP"}
print("Bed of 2007, by hand                             fitted set  printed set")
for lab, f in (("reaction front, 1e-3 m/s", lambda k: 1e3 * HAND[k]["v_reaction"]), ("heat front, 1e-3 m/s", lambda k: 1e3 * HAND[k]["v_heat"]),
               ("rise, fully reduced bed at 873 K, K", lambda k: HAND0[k]["rise_ox"]), ("rise of the reduction, K", lambda k: HAND[k]["rise_red"]),
               ("plateau of the unmixed bed, K", lambda k: HAND[k]["plateau"]),
               ("  the same in pymrm, rate of Fig. 16", lambda k: BASE[k, "Fig. 16", "none"]["plateau"]), ("  the same in pymrm, measured rate", lambda k: BASE[k, "measured", "none"]["plateau"])):
    print(f"{lab:<48}{f('F'):10.4g}{f('P'):13.4g}")
CLOSED = {k: max(abs(BASE[k, r, "none"]["plateau"] - HAND[k]["plateau"]) for r in ("Fig. 16", "measured")) for k in "FP"}
M_MEAN = 0.5 * (M.M["CuO"] + M.M["Cu"])
LAB = S.lab_fronts(M_MEAN)
CARBON = 20.0 * LAB["C"] / 394e3                  # mol O2 per m3 that heats the bed by 20 K, 394 kJ per mol C burnt to CO2
LABC = S.lab_fronts(M_MEAN, carbon=CARBON)
inside = D8[(D8.half_cycle == "oxidation") & (D8.x_m > 0.41) & (D8.x_m < 0.80)]
MEAS = inside.groupby("experiment").rise_K.agg(["min", "max"])
RATE_START = [(0.0, 0.0), (1.0, 0.0), (1.5, 0.0), (0.0, 24.0), (1.0, 24.0), (1.5, 24.0), (0.5, 0.0), (0.5, 24.0)]
RUNS6 = [D6[(D6.gas == "CH4") & (D6.experiment == e) & (D6.t_s > -5)][["t_s", "volume_percent"]].to_numpy(float) for e in (1, 2)]
LFIT = {(q["order"], q["zero"]): q for q in timed("fit to the measured breakthrough", S.lab_fit, RUNS6, *zip(*RATE_START))}
share0 = LFIT[1.0, 0.0]["share"]
RISES = {(lab, x): [S.lab_fronts(mm, x, q_ox=c.q_ox, cp_solid=c.cp_solid)["rise"] for c in (P, F)]
         for lab, mm, x in (("CuO", M.M["CuO"], 0.79), ("mean of Cu and CuO", M_MEAN, 0.79), ("CuO", M.M["CuO"], share0))}
print("\nBed of 2010: how the 12.5 % and the conversion are read, and the rise by hand (before the 20 K for carbon)")
print("molar mass of the active material   conversion   reaction front, 1e-3 m/s   printed set   fitted set")
for (lab, x), (a, b) in RISES.items():
    v = S.lab_fronts(M.M["CuO"] if lab == "CuO" else M_MEAN, x)["v_reaction"]
    print(f"{lab:<36}{x:10.2f}{1e3 * v:20.1f}{a:14.0f} K{b:11.0f} K")
print("measured rise between 0.41 and 0.80 m: " + "; ".join(f"run {e}: {r['min']:.0f} to {r['max']:.0f} K" for e, r in MEAS.iterrows()))
RP, RF = ([v[i] for v in RISES.values()] for i in (0, 1))
PRINTED_GAIN = [v["both"] for p, v in S.gains(BASE).items() if p[0] == "P"]

# %%
say("**Front velocities of 2010.** With the mean molar mass of Cu and CuO, the choice that the 2007 paper recommends (p. 4213), and the conversion of 79 % that the authors give, the front theory gives <<v:.1f>> and <<h:.2f>> × 10⁻³ m/s; the paper prints 14 and "
    "1.3 (p. 97). With the oxygen for the carbon that the authors infer the reaction front comes to <<c:.1f>> × 10⁻³ m/s, against a measured 12 ± 10 %; for the heat front 1.2 ± 10 % was measured. With the molar mass of CuO, the basis of the check rows `lab_v_reaction`, the front would be <<u:.1f>> × 10⁻³ m/s.",
    v=1e3 * LAB["v_reaction"], h=1e3 * LAB["v_heat"], c=1e3 * LABC["v_reaction"], u=1e3 * S.lab_fronts(M.M["CuO"])["v_reaction"])
say("**The rises measured in 2010** (<<a:.0f>> to <<b:.0f>> K along the bed, two runs) lie closer to the printed set than to the fitted set: with the 20 K that the authors estimate for burning carbon (p. 96), the calculated rise is <<p0:.0f>> to <<p1:.0f>> K with the printed set and <<f0:.0f>> to <<f1:.0f>> K with the fitted set, "
    "depending on how the active content and the conversion are read. The authors compare the rises with their own front theory, carbon included, and find good agreement (Fig. 9, p. 96). "
    "With the printed set the two mixings together gain <<g0:.1f>> to <<g1:.1f>> points (R4), the lower part of the range of 4 to 9.",
    g0=min(PRINTED_GAIN), g1=max(PRINTED_GAIN), a=MEAS["min"].min(), b=MEAS["max"].max(), p0=min(RP) + 20, p1=max(RP) + 20, f0=min(RF) + 20, f1=max(RF) + 20)

# %% [markdown]
# ### R3. The reduction rate from the measured breakthrough
#
# Fig. 6 of the 2010 paper shows methane at the outlet during two reductions. The page fits the rate constant and the share of the oxide that takes part, for several orders in the oxide. The
# time zero of the figure is the first sample with CO2, and the gas was analysed every 24 s (p. 94), so each fit is made with zero and with 24 s, one sample, between the start of the fuel and that sample.

# %%
print("order in the oxide   time zero, s   k_red, bed of 2007   share that takes part   rms, volume %")
for (m, z), q in sorted(LFIT.items(), key=lambda a: (a[0][1], a[0][0])):
    print(f"{m:12g}{z:16g}{q['k'] * 1800 * 0.2 / (920 * 0.125):20.0f}{q['share']:20.2f}{q['rms']:20.3f}")
keys = [(0.0, 0.0), (1.0, 0.0), (1.5, 0.0)]
t, y = S.lab_curves([LFIT[k]["k"] for k in keys], [k[0] for k in keys], [LFIT[k]["share"] for k in keys])
fg, ax = plt.subplots(figsize=(6.4, 3.9))
for j, (k, col) in enumerate(zip(keys, ("C1", "C0", "C2"))):
    ax.plot(t, y[:, j], color=col, label=f"order {k[0]:g} in the oxide")
for r, mk, e in zip(RUNS6, ("ko", "k^"), (1, 2)):
    ax.plot(r[:, 0], r[:, 1], mk, ms=4, mfc="none" if e == 1 else "k", label=f"measured, run {e}")
ax.set(xlabel="time from the first CO2, s", ylabel="methane at the outlet, volume %", xlim=(0, 410), title="Reduction at 923 K, 4 % methane (2010, Fig. 6)")
ax.legend(fontsize=8)
fg.tight_layout()
plt.show()
ONE, ZERO = [LFIT[1.0, z] for z in (0.0, 24.0)], [LFIT[0.0, z] for z in (0.0, 24.0)]
say("Order 1 fits within <<a:.3f>> volume % (root mean square), order 0 only within <<b:.2f>> to <<c:.2f>>. Order 1.5 does nearly as well as order 1 (<<d:.3f>> to <<e:.3f>>), so in this fit, with the order 0.4 in methane kept, orders 1 and 1.5 follow the measurement of 2010 (650 °C, 4 % methane) more closely than 0 and 0.5. "
    "The fitted share depends on the time zero, which is known to one sample: <<s0:.2f>> to <<s1:.2f>>. The page uses order 1 with all oxide taking part and a rate constant that is <<kd:.1f>> % from the value of this fit at time zero 0.",
    a=np.ceil(1000 * max(q["rms"] for q in ONE)) / 1000, b=min(q["rms"] for q in ZERO), c=max(q["rms"] for q in ZERO), d=LFIT[1.5, 24.0]["rms"], e=LFIT[1.5, 0.0]["rms"], kd=100 * abs(M.RATE_MEASURED["k_red"] / (ONE[0]["k"] * 1800 * 0.2 / (920 * 0.125)) - 1), s0=ONE[0]["share"], s1=ONE[1]["share"])

# %% [markdown]
# ### R4. What each mixing brings
#
# Four ways of mixing, four sets. The heat of the methane fed leaves in four parts: air above 1200 K, the other gas of the air period (cooler gas: before the plateau and around the
# fronts), CO2 and steam, and methane that slips through unburnt.

# %%
GAIN = S.gains(BASE)
SETNAME = {"F": "fitted set", "P": "printed set"}
RATENAME = {"Fig. 16": "rate of Fig. 16", "measured": "measured rate"}
name = lambda p: f"{SETNAME[p[0]]}, {RATENAME[p[1]]}"     # noqa: E731
print("% of the heat of the methane fed          air above          other gas of   CO2 and   methane   oxide      plateau  time above  hottest")
print(f"{'set':<30}{'mixing':<16}1200 K   gain    the air period steam     slip      unused, %  K        1200 K, s   point, K")
for p in S.pairs(BASE):
    for s in M.SCHEMES:
        q = BASE[(*p, s)]
        g = f"{GAIN[p][s]:+5.1f}" if s != "none" else "     "
        print(f"{name(p) if s == 'both' else '':<30}{s:<16}{q['share']:5.1f}   {g}{q['cooler']:12.1f}{q['products']:12.1f}{q['slip']:10.1f}{q['oxide']:10.1f}{q['plateau']:12.0f}{q['hot']:9.0f}{round(q['T_max'], -1):13.0f}")

# %%
fg, ax = plt.subplots(1, 4, figsize=(11.5, 3.9), sharey=True)
PARTS = (("share", "air above 1200 K", "C3"), ("cooler", "other gas of the air period", "C1"), ("products", "CO2 and steam", "0.55"), ("slip", "unburnt methane", "k"))
for a, p in zip(ax, S.pairs(BASE)):
    low = np.zeros(4)
    for key, lab, col in PARTS:
        v = np.array([BASE[(*p, s)][key] for s in M.SCHEMES])
        a.bar(range(4), v, bottom=low, color=col, label=lab, width=0.7)
        low += v
    a.set_xticks(range(4), ["both", "before\nthe air", "after\nthe air", "none"], fontsize=8)
    a.set_title(name(p), fontsize=9)
    a.grid(axis="x", visible=False)
ax[0].set(ylim=(80, 100), ylabel="% of the heat of the fuel (axis starts at 80)")
fg.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=9)
fg.tight_layout(rect=(0, 0, 1, 0.92))
plt.show()

# %% [markdown]
# This share is not the oxidation cycle efficiency of the paper (a single pass from an even bed; Table 2 gives at most 0.77 for copper at a rise of 600 K).

# %%
SHOW = ("F", "measured")
SH = dict(zip(M.SCHEMES, timed("profiles", M.run_cycles, S.cases(keys=[(*SHOW, s) for s in M.SCHEMES]), 100, 2.0,
                               start=[BASE[(*SHOW, s)]["state"] for s in M.SCHEMES], cycles=1, keep=True)))
xc = (np.arange(100) + 0.5) / 100
fg, ax = plt.subplots(1, 3, figsize=(11.8, 3.8))
for s, col, ls in zip(M.SCHEMES, ("C0", "C2", "C1", "C3"), ("-", "-", "--", "--")):
    q = SH[s]
    ax[0].plot(q["record"][0], q["record"][1], color=col, ls=ls, label=s)
    ax[1].plot(xc, 873 + 100 * q["profiles"]["before_fuel"][:, 1], color=col, ls=ls)
    ax[2].plot(xc, q["profiles"]["before_air"][:, 2], color=col, ls=ls)
ax[0].axhline(1200, color="0.5", ls=":")
ax[0].set(xlabel="time from the start of the air, s", ylabel="outlet temperature, K", title="Air period")
ax[1].set(xlabel="distance from the inlet, m", ylabel="temperature, K", title="Bed when the fuel starts")
ax[2].set(xlabel="distance from the inlet, m", ylabel="oxidised fraction", title="Bed when the air starts")
ax[0].legend(title="mixing", fontsize=8)
fg.suptitle(name(SHOW), fontsize=10)
fg.tight_layout()
plt.show()

# %%
SC = S.read_scan(SCAN88)
ADD = S.additivity(GAIN)
SAVED = {p: BASE[(*p, "none")]["products"] - BASE[(*p, "after the air")]["products"] for p in S.pairs(BASE)}
LOST = {p: 100 * (BASE[(*p, "after the air")]["cooler"] - BASE[(*p, "none")]["cooler"]) / SAVED[p] for p in S.pairs(BASE)}
SLIPS = [BASE[(*p, "after the air")]["slip"] - BASE[(*p, "none")]["slip"] for p in S.pairs(BASE)]
by_rate = lambda D, rate: [v for p, v in D.items() if p[1] == rate]     # noqa: E731
say("**What each mixing does.** When the air stops, the outlet end of an unmixed bed is hot (middle panel), and the fuel carries that heat out with the CO2 and steam. Mixing after the air saves it: "
    "the heat in the CO2 and steam falls to <<pa:.0f>> to <<pb:.0f>> % of the unmixed value in all <<n:d>> cases of the scan below. But the fuel also leaves oxide at the outlet end (right panel, no mixing before the air). "
    "There the air finds less copper to burn, that end stays cooler, and the first gas behind the reaction front leaves colder, part of it below 1200 K (left panel). "
    "So in the four sets a bed that is mixed only after the air keeps heat out of the CO2 and steam but loses more with the cooler gas of the air period: <<f0:.0f>> to <<f1:.0f>> % of the heat saved with the rate of Fig. 16, <<m0:.0f>> to <<m1:.0f>> % with the measured rate. "
    "The methane that leaves unburnt also rises, by <<u0:.1f>> to <<u1:.1f>> points, so with the rate of Fig. 16 the saving is used up. "
    "Mixing before the air leaves the heat in the CO2 and steam as it is (<<qa:.2f>> to <<qb:.2f>> of the unmixed value) and lowers the heat in the cooler gas in <<nb:d>> of the <<n:d>> cases. "
    "In the four sets, with the measured rate the gains of the two mixings nearly add up (the two single gains make <<s0:.2f>> to <<s1:.2f>> of the gain of both); with the rate of Fig. 16 the two together bring clearly more than the sum (<<t0:.2f>> to <<t1:.2f>>). "
    "A test supports this for the bed mixed twice: with a mixing that levels the temperature but leaves the oxide where it is, most of the gain is gone. "
    "A bed mixed only before the air also gains by the even temperature alone (line under the next table); the paper names the even temperature (p. 4217) and the reuse of the stored heat (p. 4218) for this mixing. "
    "A second test is about the price: with a reduction rate that does not depend on temperature, the evenly mixed bed, whose outlet end is colder when the fuel comes, no longer leaves more oxide unused than the unmixed bed.",
    pa=100 * min(v["products_after"] for v in SC.values()), pb=100 * max(v["products_after"] for v in SC.values()), n=len(SC),
    u0=min(SLIPS), u1=max(SLIPS), f0=min(by_rate(LOST, "Fig. 16")), f1=max(by_rate(LOST, "Fig. 16")), m0=min(by_rate(LOST, "measured")), m1=max(by_rate(LOST, "measured")),
    qa=min(v["products_before"] for v in SC.values()), qb=max(v["products_before"] for v in SC.values()), nb=sum(v["cooler_before"] < 0 for v in SC.values()),
    s0=min(by_rate(ADD, "measured")), s1=max(by_rate(ADD, "measured")), t0=min(by_rate(ADD, "Fig. 16")), t1=max(by_rate(ADD, "Fig. 16")))

# %% [markdown]
# **An even start of the air period.** One reason that the paper gives for mixing before the air is the even temperature at the start of the air period (p. 4217). The next cell counts the wait for it, from the last cycle of
# each bed on 100 cells.

# %%
T_STOP, BAND = 1200.0, 10.0
REC = timed("outlet records", S.outlet_records, BASE)
WAIT = {k: S.plateau_wait(q["record"], T_STOP, BAND) for k, q in REC.items()}
wb, wn = ([WAIT[(*p, s)] for p in S.pairs(BASE)] for s in ("before the air", "none"))
say("The reaction front passes when the outlet temperature rises through <<T:.0f>> K. From then until the outlet comes within <<b:.0f>> K of the highest temperature of that hot period, the wait is <<a0:.0f>> to <<a1:.0f>> s "
    "with mixing before the air and <<c0:.0f>> to <<c1:.0f>> s in the unmixed bed, in the four sets. The calculation agrees with the reason of the paper.",
    T=T_STOP, b=BAND, a0=min(wb), a1=max(wb), c0=min(wn), c1=max(wn))

# %%
k4 = [("P", "measured", s) for s in M.SCHEMES]
same = S.times()
ITEMS = [("1100 K", S.SCAN["air stopped at 1100 K"], k) for k in S.KEYS]
both_none = [k for k in S.KEYS if k[2] in ("both", "none")]
ITEMS += [("1150 K", S.SCAN["air stopped at 1150 K"], k) for k in both_none] + [("base", same, k) for k in both_none]
ITEMS += [("rate without T", S.rate_without_T, k) for k in both_none]
ITEMS += [("oxide not mixed", S.put(mix_oxide=False), k) for k in S.KEYS if k[2] in ("both", "before the air")]
ITEMS += [(f"mix {m}", S.put(mix_share=m), (*p, "both")) for m, ps in ((0.5, S.pairs(BASE)), (0.9, S.pairs(BASE)[::3])) for p in ps]
LIVE = ("reduction rate x 3", "feed 923 K", "copper oxide 25 %")
ITEMS += [(c, S.SCAN[c], k) for c in LIVE for k in k4]
RUN = timed("other cases, n = 50", S.batch, ITEMS, 50, BASE)
G1100 = S.gains(RUN["1100 K"])
G1150 = {p: RUN["1150 K"][(*p, "both")]["share"] - RUN["1150 K"][(*p, "none")]["share"] for p in S.pairs(BASE)}
G50 = {p: RUN["base"][(*p, "both")]["share"] - RUN["base"][(*p, "none")]["share"] for p in S.pairs(BASE)}
GT = {p: RUN["oxide not mixed"][(*p, "both")]["share"] - RUN["base"][(*p, "none")]["share"] for p in S.pairs(BASE)}
ratio = lambda R, key: {p: R[(*p, "both")][key] / R[(*p, "none")][key] for p in S.pairs(R)}     # noqa: E731
OX, OXT = ratio(BASE, "oxide"), ratio(RUN["rate without T"], "oxide")
print("set                              oxide unused, mixed twice over unmixed     gain, points")
print("                                 with the rate law   rate without T         both mixed   only the temperature mixed")
for p in S.pairs(BASE):
    print(f"{name(p):<32}{OX[p]:12.2f}{OXT[p]:18.2f}{G50[p]:20.1f}{GT[p]:16.1f}")
GB = {p: RUN["oxide not mixed"][(*p, "before the air")]["share"] - RUN["base"][(*p, "none")]["share"] for p in S.pairs(BASE)}
say("Mixed only before the air, the bed gains " + ", ".join(f"{GAIN[p]['before the air']:.1f}" for p in S.pairs(BASE)) + " points in the four sets (100 cells) when temperature and oxide are levelled, and "
    + ", ".join(f"{GB[p]:.1f}" for p in S.pairs(BASE)) + " points when only the temperature is (50 cells, on which these gains differ by up to 0.5 points from those on 100 cells).")

# %% [markdown]
# **Where the gain is smaller, and where one mixing is enough.** The scan changes one input at a time: 21 changes and the base case, each in the four sets, 88 cases of four beds. It was run with this page's `model.py`
# and stored; the cases nearest to the limits of the message are run again here on 50 cells.

# %%
frac = np.array([v["fraction"] for v in SC.values()])
SCANQ = dict(n=len(SC), gain_min=min(v["gain"] for v in SC.values()), gain_max=max(v["gain"] for v in SC.values()),
             margin_min=min(v["margin"] for v in SC.values()), after_min=min(v["after"] for v in SC.values()),
             before_min=min(v["before"] for v in SC.values()), n_two_thirds=int((frac > 2 / 3).sum()), n_enough=int((frac >= 1).sum()),
             after_limit=max(SC[c, h, r]["after_fraction"] for c in LIVE[:2] for h, r in M.SETS),
             n_after_loss=sum(v["after"] < 0 for v in SC.values()), n_before_loss=sum(v["before"] < 0 for v in SC.values()))
print("points gained in the printed set with the measured rate     both   before the air only   after the air only   stored: both, before, after")
LIVEQ = {}
for c in (*LIVE, "1100 K"):
    g = S.gains({k: RUN[c][k] for k in k4})["P", "measured"]
    st = SC["air stopped at 1100 K" if c == "1100 K" else c, "P", "measured"]
    LIVEQ[c] = dict(**g, gap=max(abs(g["both"] - st["gain"]), abs(g["before the air"] - st["before"]), abs(g["after the air"] - st["after"])))
    print(f"  {c:<54}{g['both']:8.1f}{g['before the air']:14.1f}{g['after the air']:22.1f}{st['gain']:18.1f}{st['before']:8.1f}{st['after']:8.1f}")
say("Over all <<n:d>> cases the two mixings together gain <<a:.1f>> to <<b:.1f>> points. The better single mixing brings more than two thirds of the gain in <<k:d>> cases (the nearest case lies <<near:.3f>> from that border), and in <<e:d>> of these it is as good as both, "
    "within <<m:.1f>> points: <<which>>. Mixing only after the air makes the share lower than no mixing in <<al:d>> cases, by up to <<l:.1f>> points; mixing only before the air in <<bl:d>>.",
    n=SCANQ["n"], a=SCANQ["gain_min"], b=SCANQ["gain_max"], k=SCANQ["n_two_thirds"], near=np.abs(frac - 2 / 3).min(), e=SCANQ["n_enough"], m=np.ceil(-10 * SCANQ["margin_min"]) / 10,
    which="; ".join(f"{c} ({name((h, r))})" for (c, h, r), v in SC.items() if v["fraction"] >= 1), al=SCANQ["n_after_loss"], l=-SCANQ["after_min"], bl=SCANQ["n_before_loss"])

# %%
fg, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
for p, col in zip(S.pairs(BASE), ("C0", "C2", "C1", "C3")):
    ax[0].plot([1100, 1150, 1200], [G1100[p]["both"], G1150[p], G50[p]], "o-", color=col, label=name(p))
    v = [q for (c, h, r), q in SC.items() if (h, r) == p]
    ax[1].plot([q["before"] / q["gain"] for q in v], [q["after"] / q["gain"] for q in v], "o", ms=4, color=col)
ax[0].set(xlabel="temperature at which the air stops, K", ylabel="gain of both mixings, points", ylim=(0, None), title="The gain grows with the temperature that is useful")
ax[0].legend(fontsize=8)
ax[1].axvline(2 / 3, color="0.5", ls=":")
ax[1].axhline(2 / 3, color="0.5", ls=":")
ax[1].axhline(0, color="k", lw=0.8)
ax[1].set(xlabel="only before the air, part of the gain", ylabel="only after the air, part of the gain", title="88 cases; dotted: two thirds of the gain")
fg.tight_layout()
plt.show()

# %%
say("**Is the comparison fair?** The plateau of the bed mixed twice is <<a:.0f>> to <<b:.0f>> K lower, so it lies closer to the <<t:.0f>> K at which the air stops. Three other ways to count:",
    a=min(BASE[(*p, "none")]["plateau"] - BASE[(*p, "both")]["plateau"] for p in S.pairs(BASE)), b=max(BASE[(*p, "none")]["plateau"] - BASE[(*p, "both")]["plateau"] for p in S.pairs(BASE)),
    t=M.make("P", "measured").T_stop)
FAIR = timed("same distance", S.same_distance, BASE)
FAIRG = {p: BASE[(*p, "both")]["share"] - FAIR[(*p, "none")]["share"] for p in S.pairs(BASE)}
WORK = {p: BASE[(*p, "none")]["share"] * (BASE[(*p, "none")]["work"] / BASE[(*p, "both")]["work"] - 1) for p in S.pairs(BASE)}
burnt = lambda q: 100 * q["share"] / (100 - q["slip"])     # noqa: E731
BURNT = {p: burnt(BASE[(*p, "both")]) - burnt(BASE[(*p, "none")]) - GAIN[p]["both"] for p in S.pairs(BASE)}
print("gain, points                     as defined   unmixed bed stopped at the same distance below its plateau")
for p in S.pairs(BASE):
    print(f"{name(p):<32}{GAIN[p]['both']:9.1f}{FAIRG[p]:20.1f}")
say("- Stopped at the same distance below its own plateau as the mixed bed, the unmixed bed loses more, and the gain is larger (table).\n"
    "- Weighted with the work that an ideal engine at 298 K gets out of the heat, the gain is smaller by at most <<b:.1f>> points, because the unmixed bed gives hotter air.\n"
    "- Per methane burnt instead of fed, the gain is larger by <<c:.1f>> to <<d:.1f>> points.",
    b=np.ceil(10 * max(WORK.values())) / 10, c=min(BURNT.values()), d=max(BURNT.values()))
DEC = S.oxide_limit()
say("**A limit of the printed set.** With the printed heat the hottest point reaches <<l:.0f>> to <<h:.0f>> K, depending on the mixing. Copper oxide gives off oxygen in this air at <<t:.0f>> K (NIST data) and copper melts at 1358 K: the bed lies close to or above both. The 2007 paper uses copper oxide as a model carrier and names its low melting temperature (p. 4216); the 2010 paper names that of copper (p. 95). This set shows the heat balance only. "
    "The fitted set stays below <<m:.0f>> K.", t=DEC, l=round(min(q["T_max"] for k, q in BASE.items() if k[0] == "P"), -1), h=round(max(q["T_max"] for k, q in BASE.items() if k[0] == "P"), -1), m=10 * np.ceil(max(q["T_max"] for k, q in BASE.items() if k[0] == "F") / 10 + 0.5))

# %% [markdown]
# ### R5. What the mixing costs

# %%
say("**Oxide.** On average both beds are equally warm when the fuel comes (<<a:.0f>> K mixed twice, <<b:.0f>> K unmixed; fitted set, rate of Fig. 16), but the outlet end of the mixed bed is colder. "
    "There the last methane reacts more slowly, and more oxide is still there when methane breaks through (table in R4). The air period then stores less oxygen per cycle.",
    a=BASE["F", "Fig. 16", "both"]["T_before_fuel"], b=BASE["F", "Fig. 16", "none"]["T_before_fuel"])
kept = lambda label, ps=S.pairs(BASE): [100 * (RUN[label][(*p, "both")]["share"] - RUN["base"][(*p, "none")]["share"]) / G50[p] for p in ps]     # noqa: E731
say("**Incomplete mixing.** If each mixing levels only half of the differences in temperature and oxide, <<a:.0f>> to <<b:.0f>> % of the gain stays (50 cells).", a=min(kept("mix 0.5")), b=max(kept("mix 0.5")))

# %% [markdown]
# **Steam.** The mixing also costs steam, for which the paper gives no amount. Raised from water, 10 to 18 kg of steam per m2 of bed and cycle take as much heat as the two mixings bring; at incipient fluidisation that is 11 to 23 s of mixing in all. When waste heat raises a part of the steam, the gain pays for more.
#
# *Incipient fluidisation* is the flow that just lifts the particles. The table takes the gain of each set with the heat of the fuel of that set, and steam raised from water at 20 °C to 873 K. Mixing is taken as complete and instant; how many seconds it really takes is not known here.

# %%
STEAM = {p: S.steam_price(GAIN[p]["both"], BASE[(*p, "both")]["fuel_heat"]) for p in S.pairs(BASE)}
STEAM11 = {p: S.steam_price(G1100[p]["both"], RUN["1100 K"][(*p, "both")]["fuel_heat"]) for p in S.pairs(BASE)}
wy, er = zip(*(S.fluidisation_flow(T) for T in (905.0, 1005.0)))
print(f"raising 1 kg of steam: {S.STEAM_HEAT / 1e6:.2f} MJ; steam flow at incipient fluidisation, 2 mm, 3 bar, 905 to 1005 K: {min(wy + er):.2f} to {max(wy + er):.2f} kg/(m2 s) (Wen and Yu; Ergun)")
print("per m2 of bed and cycle           heat of the fuel, MJ   gain, points   steam worth the gain, kg   seconds, both mixings together   kg when 1100 K is useful")
for p in S.pairs(BASE):
    kg, s0, s1 = STEAM[p]
    print(f"{name(p):<32}{BASE[(*p, 'both')]['fuel_heat'] / 1e6:14.0f}{GAIN[p]['both']:20.1f}{kg:19.1f}{s0:26.0f} to {s1:.0f}{STEAM11[p][0]:28.1f}")

# %% [markdown]
# ## Validation

# %%
UP50 = timed("upwind faces", S.batch, [("up", S.put(limiter="upwind"), (*p, s)) for p in (("P", "Fig. 16"), ("P", "measured")) for s in ("both", "none")], 50, BASE)["up"]
diff = lambda R, p: R[(*p, "both")]["share"] - R[(*p, "none")]["share"]     # noqa: E731
PM = ("P", "measured")
MOLGAIN = float(MOL["gain_points_of_fed"])
SHARE_GAP = max(abs(BASE[(*PM, s)]["share"] / (100 * MOL[f"{t}_hot_share_of_fed"]) - 1) for s, t in (("both", "mixed_twice"), ("none", "unmixed")))
print(f"second route (method of lines), printed set, measured rate: gain {MOLGAIN:.2f} points, this page {GAIN[PM]['both']:.2f}; largest relative gap of the two shares {SHARE_GAP:.1e}")
print("gain on 50 and 100 cells: " + "; ".join(f"{name(p)} {G50[p]:.2f}, {GAIN[p]['both']:.2f}" for p in S.pairs(BASE)))
CLOSURE = {k: q["closure"] for k, q in BASE.items()}
print("heat budget of the repeated cycle, % of the heat burnt: " + f"{min(CLOSURE.values()):.3f} to {max(CLOSURE.values()):.3f}")
print("loss by hand, % of the heat of the fuel per 100 K above the feed: CO2 and steam {:.2f}, nitrogen of the air {:.2f}".format(*M.loss_per_100K(P)))
FRONT = [float(timed("front order", S.front_at, [F], n=n, fine=1.0)[0, 1]) for n in (50, 100, 200, 10)]
print("place of the oxygen front (half the feed) after 240 s of air, m: " + ", ".join(f"{v:.4f}" for v in FRONT[:3]) + " on 50, 100, 200 cells")
COND = {"F": F.lam0, "P": M.conductivity()[1]}

# %%
say("- **Second route.** The method of lines, for the printed set with the measured rate, gives the same gain within <<a:.2f>> points and the same shares within <<b:.2f>> %.\n"
    "- **By hand.** The plateau of the unmixed bed follows from the two fronts within <<c:.1f>> K.\n"
    "- **Grid.** From 50 to 100 cells the gain moves by at most <<g:.2f>> points. The times of the stop events do not converge with one order, so the page states this change and no order. The oxygen front moves by less than 2 mm between 50 and 200 cells.\n"
    "- **Identity.** The heat budget of a repeated cycle closes by construction; it tests the coding.\n"
    "- **Conductivity.** The correlation gives <<l:.2f>> W/(m K) in air, the fit to Fig. 8 <<m:.2f>>.",
    a=np.ceil(100 * abs(GAIN[PM]["both"] - MOLGAIN)) / 100, b=np.ceil(1e4 * SHARE_GAP) / 100, c=np.ceil(10 * max(CLOSED.values())) / 10,
    g=np.ceil(100 * max(abs(G50[p] - GAIN[p]["both"]) for p in G50)) / 100, l=COND["P"], m=COND["F"])

# %% [markdown]
# ### Claims and break table
#
# Each number below is registered with its check. Every row of the break table changes one input or puts in one defect, calls the same functions, and shows which claims fail. Rows marked *condition* are another case, not a defect.
# The rules were fixed before this run with planning values known. No claim rests on the hottest point of a bed or a peak of an outlet curve to better than 10 K, except the two late peaks of Fig. 10b, which change little with the grid.

# %%
CODE = {("F", "Fig. 16"): "f16", ("F", "measured"): "fm", ("P", "Fig. 16"): "p16", ("P", "measured"): "pm"}
SHORT = {"both": "both", "before the air": "before", "after the air": "after", "none": "none"}
sets = S.pairs(BASE)


def message(B, closure=False):
    """The claims that need the 16 beds of one run."""
    g = S.gains(B)
    q = lambda p, s, key: B[(*p, s)][key]     # noqa: E731
    out = {f"share_{CODE[p]}_{SHORT[s]}": q(p, s, "share") for p in sets for s in M.SCHEMES}
    out.update({f"gain_{CODE[p]}": g[p]["both"] for p in sets})
    best = {p: max(g[p]["before the air"], g[p]["after the air"]) for p in sets}
    before, after = ([g[p][s] / g[p]["both"] for p in sets] for s in ("before the air", "after the air"))
    out.update(share_both_min=min(q(p, "both", "share") for p in sets), share_both_max=max(q(p, "both", "share") for p in sets),
               share_none_min=min(q(p, "none", "share") for p in sets), share_none_max=max(q(p, "none", "share") for p in sets),
               before_part_min=min(before), before_part_max=max(before), after_part_min=min(after), after_part_max=max(after),
               after_drop_min=min(-g[p]["after the air"] for p in sets if p[1] == "Fig. 16"), after_drop_max=max(-g[p]["after the air"] for p in sets if p[1] == "Fig. 16"),
               c4_gain_min=min(g[p]["both"] for p in sets), c5_pair_margin=min(g[p]["both"] - best[p] for p in sets),
               c6_products_ratio=max(max(q(p, "both", "products") / q(p, "before the air", "products"), q(p, "after the air", "products") / q(p, "none", "products")) for p in sets))
    add, margin = S.additivity(g), [g[p]["both"] - best[p] for p in sets]
    out.update(gain_both_min=min(g[p]["both"] for p in sets), gain_both_max=max(g[p]["both"] for p in sets), pair_margin_min=min(margin), pair_margin_max=max(margin),
               best_part_max=max(best[p] / g[p]["both"] for p in sets),
               add_f16_min=min(add[p] for p in sets if p[1] == "Fig. 16"), add_f16_max=max(add[p] for p in sets if p[1] == "Fig. 16"),
               add_meas_min=min(add[p] for p in sets if p[1] == "measured"), add_meas_max=max(add[p] for p in sets if p[1] == "measured"))
    return out


def both_none_claims(B, only=sets):
    """Ratios of the unmixed bed and the bed mixed twice."""
    r = lambda key: [B[(*p, "none")][key] / B[(*p, "both")][key] for p in only]     # noqa: E731
    ox, slip = ({s: [B[(*p, s)][key] for p in only] for s in ("both", "none")} for key in ("oxide", "slip"))
    return dict(c7_oxide_ratio=1 / max(r("oxide")), slip_both_min=min(slip["both"]), slip_both_max=max(slip["both"]), slip_none_min=min(slip["none"]), slip_none_max=max(slip["none"]),
                oxide_both_min=min(ox["both"]), oxide_both_max=max(ox["both"]), oxide_none_min=min(ox["none"]), oxide_none_max=max(ox["none"]))


def gap_claims(gain, b, n):
    """Distance to the method of lines (printed set, measured rate): gain, shares."""
    return dict(c13_gain_gap=abs(gain - MOLGAIN),
                c13_share_gap=max(abs(v / (100 * MOL[f"{t}_hot_share_of_fed"]) - 1) for v, t in ((b, "mixed_twice"), (n, "unmixed"))))


def lab_claims(q, zero_late):
    """Claims on the fitted rate law: order 1 with time zero 0 and 24 s."""
    return dict(c11_rms_order1=max(q["rms"], zero_late["rms"]), lab_k=q["k"], lab_share_zero0=q["share"], lab_share_zero24=zero_late["share"])


def steam_claims(**kw):
    """Steam worth the gain; ``fuel_of`` takes the heat of the fuel of one set for all (a defect)."""
    fuel_of = kw.pop("fuel_of", None)
    v = {p: S.steam_price(GAIN[p]["both"], BASE[(*(fuel_of or p), "both")]["fuel_heat"], **kw) for p in sets}
    out = {f"steam_kg_{CODE[p]}": v[p][0] for p in sets}
    out.update(steam_kg_min=min(a[0] for a in v.values()), steam_kg_max=max(a[0] for a in v.values()),
               steam_s_min=min(a[1] for a in v.values()), steam_s_max=max(a[2] for a in v.values()))
    w = {p: S.steam_price(GAIN[p]["both"] - max(GAIN[p]["before the air"], GAIN[p]["after the air"]), BASE[(*(fuel_of or p), "both")]["fuel_heat"], **kw)[0] for p in sets}
    out.update(steam_margin_kg_min=min(w.values()), steam_margin_kg_max=max(w.values()))
    return out


def lab_front_claims(M_act, conversion=0.79, cp_solid=1.0, carbon=CARBON):
    """Front velocities of the bed of 2010, 1e-3 m/s."""
    a, b = S.lab_fronts(M_act, conversion, cp_solid=cp_solid), S.lab_fronts(M_act, conversion, cp_solid=cp_solid, carbon=carbon)
    return dict(c12_reaction_front=1e3 * a["v_reaction"], c12_heat_front=1e3 * a["v_heat"], lab_front_with_carbon=1e3 * b["v_reaction"])


def rise_claims(conversions):
    """Range of the calculated rises of 2010 for the readings of content and conversion."""
    v = [[S.lab_fronts(mm, x, q_ox=c.q_ox, cp_solid=c.cp_solid)["rise"] for mm, x in zip((M.M["CuO"], M_MEAN, M.M["CuO"]), conversions)] for c in (P, F)]
    return dict(rise_printed_min=min(v[0]), rise_printed_max=max(v[0]), rise_fitted_min=min(v[1]), rise_fitted_max=max(v[1]))


def scan_claims(level=2 / 3, skip=()):
    """Counts and extremes over the stored scan; ``skip`` leaves changes out (a defect)."""
    v = {k: q for k, q in SC.items() if k[0] not in skip}
    f = np.array([q["fraction"] for q in v.values()])
    return dict(scan_cases=len(v), scan_two_thirds=int((f > level).sum()), scan_one_is_enough=int((f >= 1.5 * level).sum()),
                scan_gain_min=min(q["gain"] for q in v.values()), scan_gain_max=max(q["gain"] for q in v.values()), scan_margin_min=min(q["margin"] for q in v.values()),
                scan_after_min=min(q["after"] for q in v.values()),
                scan_after_limit=max([SC[k]["after_fraction"] for k in v if k[0] in LIVE[:2]], default=0.0),
                scan_products_after_min=100 * min(q["products_after"] for q in v.values()), scan_products_after_max=100 * max(q["products_after"] for q in v.values()),
                scan_cooler_before_lower=int(sum(q["cooler_before"] < 0 for q in v.values())), scan_after_loss_n=int(sum(q["after"] < 0 for q in v.values())),
                scan_before_loss_n=int(sum(q["before"] < 0 for q in v.values())),
                scan_after_drop_max=-min(q["after"] for q in v.values()),
                scan_x3_after_better=int(sum(q["after"] > q["before"] for k, q in v.items() if k[0] == "reduction rate x 3")),
                scan_after_all_oxide=int(sum(q["after_fraction"] >= 1 for k, q in v.items() if k[0] == "copper oxide 25 %")),
                scan_after_all_1100=int(sum(q["after_fraction"] >= 1 for k, q in v.items() if k[0] == "air stopped at 1100 K")))


def wait_claims(records, band=BAND, T_stop=T_STOP):
    """Wait for an even outlet temperature after the reaction front, in s: mixing before the air, and none."""
    w = {k: S.plateau_wait(q["record"], T_stop, band) for k, q in records.items()}
    return dict(wait_before_max=max(w[(*p, "before the air")] for p in sets), wait_none_min=min(w[(*p, "none")] for p in sets), wait_none_max=max(w[(*p, "none")] for p in sets))


def add_scan_claims(change):
    """Sum of the two single gains over the gain of both, from the stored scan, for one change of the input."""
    a = {(h, r): (SC[change, h, r]["before"] + SC[change, h, r]["after"]) / SC[change, h, r]["gain"] for h, r in M.SETS}
    f16, meas = ([v for (h, r), v in a.items() if r == rate] for rate in ("Fig. 16", "measured"))
    return dict(add_f16_min=min(f16), add_f16_max=max(f16), add_meas_min=min(meas), add_meas_max=max(meas))


def mix_claims(label, ps=sets):
    """Share of the gain that stays when each mixing levels only part of the differences."""
    h = kept(label, ps)
    return dict(mix_half_min=min(h), mix_half_max=max(h))


def redraw_claims(q, single):
    """The periodic cycle on 200 cells."""
    return dict(redraw_start_air_K=q["T_before_air"], redraw_fuel_s=q["t_fuel"], redraw_air_s=q["t_air"], redraw_hot_s=q["hot"], redraw_oxide_cycle=q["oxide"], redraw_oxide_single=single, redraw_slip=q["slip"])


VALUES = {**message(BASE), **both_none_claims(BASE), **gap_claims(GAIN[PM]["both"], BASE[(*PM, "both")]["share"], BASE[(*PM, "none")]["share"]),
          **lab_claims(LFIT[1.0, 0.0], LFIT[1.0, 24.0]), **steam_claims(), **lab_front_claims(M_MEAN), **rise_claims((0.79, 0.79, share0)), **scan_claims(),
          **redraw_claims(last, REDRAW["redraw_oxide_single"]), **wait_claims(REC), **mix_claims("mix 0.5")}
VALUES.update(c1_fig8=abs(R1["fig8"]), c1_fig10b_b=abs(R1["b"]), c1_fig10b_c=abs(R1["c"]), c2_fig14=R1["fig14"], last_plateau=last["plateau"],
              fit_step=max(abs(v) for v in FIT["step"].values()), printed_rise=HAND0["P"]["rise_ox"], c3_closed_F=CLOSED["F"], c3_closed_P=CLOSED["P"],
              c10_closure=max(abs(v - 100) for v in CLOSURE.values()), c14_grid=max(abs(G50[p] - GAIN[p]["both"]) for p in sets),
              c15_conductivity=abs(COND["P"] / COND["F"] - 1), oxide_limit_K=DEC, loss_products=M.loss_per_100K(P)[0], loss_nitrogen=M.loss_per_100K(P)[1],
              jacobian=max(q["steep"] for q in JAC.values()), front_change=max(abs(FRONT[0] - FRONT[2]), abs(FRONT[1] - FRONT[2])), T_max_printed=max(q["T_max"] for k, q in BASE.items() if k[0] == "P"), scan_live_gap=max(q["gap"] for q in LIVEQ.values()),
              fair_gain_min=min(FAIRG[p] - GAIN[p]["both"] for p in sets), work_drop_max=max(WORK.values()),
              gain1100_min=min(SC["air stopped at 1100 K", h, r]["gain"] for h, r in M.SETS), gain1100_max=max(SC["air stopped at 1100 K", h, r]["gain"] for h, r in M.SETS),
              cause_rate_T=max(1 / v for v in OXT.values()), cause_oxide=max(GT[p] / G50[p] for p in sets),
              order0_rms=min(q["rms"] for q in ZERO), measured_rise_min=MEAS["min"].min(), measured_rise_max=MEAS["max"].max())

CH = "chosen"
SPEC = {   # bounds: rule and note; every other name is a value with the tolerance given below
    "c1_fig8": dict(max=2, note="K, FITTED reading of Fig. 8 (DIGITISED)"), "c1_fig10b_b": dict(max=2, note="K, predicted late peak, DIGITISED Fig. 10b"),
    "c1_fig10b_c": dict(max=2, note="K, predicted late peak, DIGITISED Fig. 10b"), "c2_fig14": dict(max=6, note="K, largest gap over four plateaus, DIGITISED Fig. 14"),
    "c3_closed_F": dict(max=3, note="K, unmixed plateau by hand against pymrm"), "c3_closed_P": dict(max=3, note="K, the same, printed set"),
    "c4_gain_min": dict(min=3, note="points, smallest gain of the four sets"), "c5_pair_margin": dict(min=2, note="points, both mixings over the better single one"),
    "c6_products_ratio": dict(max=0.25, note="heat in CO2 and steam, mixed after the air over not"), "c7_oxide_ratio": dict(min=1.4, note="oxide unused, mixed twice over none"),
    "best_part_max": dict(max=2 / 3, note="part of the gain that the better single mixing brings, largest of the four sets"), "c11_rms_order1": dict(max=0.1, note="volume %, measured breakthrough"),
    "c13_gain_gap": dict(max=0.15, note="points, against the method of lines"), "c13_share_gap": dict(max=3e-3, note="relative, against the method of lines"),
    "c14_grid": dict(max=0.7, note="points, gain on 50 against 100 cells"), "c15_conductivity": dict(max=0.15, note="correlation against the fit to Fig. 8"),
    "c12_reaction_front": dict(min=13.5, max=14.5, note="1e-3 m/s, rounds to the printed 14"), "c12_heat_front": dict(min=1.25, max=1.35, note="1e-3 m/s, rounds to the printed 1.3"),
    "fit_step": dict(max=0.01, note="relative, last Newton correction of the four fitted constants"), "jacobian": dict(max=1e-3, note="largest entry gap away from limiter switches"),
    "scan_live_gap": dict(max=0.7, note="points, 50 cells now against the stored 100 cells, limit of c14"), "fair_gain_min": dict(min=0.5, note="points, change of the gain when the unmixed bed stops at the same distance below its plateau"),
    "cause_rate_T": dict(max=1.4, min=0.7, note="oxide unused, none over twice, rate constant without T"), "cause_oxide": dict(max=0.33, note="part of the gain when only the temperature is mixed"),
    "order0_rms": dict(min=0.2, note="volume %, order 0"), "front_change": dict(max=2e-3, note="m, place of the oxygen front, 50 and 100 against 200 cells"),
    "T_max_printed": dict(min=1380, note="K, hottest point of the printed set, above the limit of the oxide by more than the 10 K to which it is known")}
RTOL = dict(share=1e-3, gain=0.02, before=0.03, after=0.05, oxide=0.02, lab=0.01, steam=0.02, rise=2e-3, scan=1e-6, redraw=1e-3, last=1e-3, printed=1e-3, loss=1e-6, work=0.05, measured=1e-6, gain1100=0.03, add=0.03, pair=0.03, wait=0.05, mix=0.03, slip=0.03)
for k, v in VALUES.items():
    if k in SPEC:
        claims.bound(k, v, basis=CH, **SPEC[k])
    elif k == "c10_closure":
        claims.bound(k, v, max=0.1, basis="identity", note="%, holds by construction for a repeated cycle")
    elif isinstance(v, int):
        claims.exact(k, v)
    else:
        claims.value(k, v, rtol=RTOL[k.split("_")[0]], atol=0.02 if k.startswith("after_part") else 0.0)

# %%
fr = lambda M_act, x=0.79, **kw: lab_front_claims(M_act, x, **kw)     # noqa: E731
pb = FIT["runs"]
hand_no_gas = {k: M.front_theory(M.make(k, "measured"), gas_heat=False)["plateau"] for k in "FP"}
wrong_closure = timed("break rows", S.batch, [("q", same, ("P", "measured", "none"))], 50, BASE, heat_at=1273.0)["q"]
order1 = timed("break rows", S.reduction_from, 922.7, None, "measured")
up_gain = {"P16": UP50["P", "Fig. 16", "both"]["share"] - UP50["P", "Fig. 16", "none"]["share"]}
T_only = {**{k: v for k, v in RUN["base"].items() if k[2] == "none"}, **RUN["oxide not mixed"]}
jac_bad = timed("break rows", S.jacobian_check, False, "upwind", scale=1.01)
ROWS = {
    "printed heat with tabulated heat capacities on Figs. 8 and 10b": dict(c1_fig8=abs(FIT["printed_heat"][0] - READ[0]), c1_fig10b_b=abs(pb[4]["peak"] - peak["b"]), c1_fig10b_c=abs(pb[5]["peak"] - peak["c"])),
    "condition: last cycle of the redrawn bed unmixed": dict(c2_fig14=abs(BASE["F", "Fig. 16", "none"]["plateau"] - drawn14[3]), last_plateau=BASE["F", "Fig. 16", "none"]["plateau"],
                                                             **{k: v for k, v in redraw_claims(BASE["F", "Fig. 16", "none"], 0.0).items() if k != "redraw_oxide_single"}),
    "one fuel period with the measured rate instead of the rate of Fig. 16": dict(redraw_oxide_single=100 * order1[0]),
    "heat front of Fig. 8 read 60 s later": dict(fit_step=max(abs(v) for v in FIT["correct"]((READ[0], READ[1] + 60, READ[2] + 60, READ[3])).values())),
    "by hand: heat brought to the front by the air left out": dict(c3_closed_F=abs(hand_no_gas["F"] - BASE["F", "measured", "none"]["plateau"]), c3_closed_P=abs(hand_no_gas["P"] - BASE["P", "measured", "none"]["plateau"]),
                                                                   printed_rise=M.front_theory(P, T0=873.0, gas_heat=False)["rise_ox"]),
    "condition: air down to 1100 K useful (50 cells)": message(RUN["1100 K"]),
    "condition: air down to 1150 K useful instead of 1100 K (50 cells)": dict(gain1100_min=min(G1150.values()), gain1100_max=max(G1150.values())),
    "compared with the bed mixed only before the air": dict(c6_products_ratio=max(BASE[(*p, "before the air")]["products"] / BASE[(*p, "none")]["products"] for p in sets)),
    "reduction rate constant without temperature effect (50 cells)": both_none_claims(RUN["rate without T"]),
    "heat of the fuel taken at 1273 K instead of 873 K": dict(c10_closure=abs(wrong_closure["P", "measured", "none"]["closure"] - 100)),
    "order 0 in the oxide instead of 1": lab_claims(LFIT[0.0, 0.0], LFIT[0.0, 24.0]),
    "time zero 0 s where 24 s is meant": dict(lab_share_zero24=LFIT[1.0, 0.0]["share"]),
    "order 1 in place of order 0": dict(order0_rms=LFIT[1.0, 0.0]["rms"]),
    "2010 bed: molar mass of CuO instead of the mean": fr(M.M["CuO"]),
    "2010 bed: solid heat capacity 10 % higher": dict(c12_heat_front=fr(M_MEAN, cp_solid=1.1)["c12_heat_front"]),
    "2010 bed: full conversion for every reading": rise_claims((1.0, 1.0, 1.0)),
    "mixing levels the temperature, not the oxide (50 cells)": {**gap_claims(GT[PM], T_only[(*PM, "both")]["share"], T_only[(*PM, "none")]["share"]),
        "gain_both_min": min(GT.values()), "gain_both_max": max(GT.values()),
        **{f"share_both_{k}": f(T_only[(*p, "both")]["share"] for p in sets) for k, f in (("min", min), ("max", max))}},
    "first-order upwind temperature faces (50 cells)": {**gap_claims(diff(UP50, PM), UP50[(*PM, "both")]["share"], UP50[(*PM, "none")]["share"]), "c14_grid": abs(up_gain["P16"] - GAIN["P", "Fig. 16"]["both"])},
    "conductivity without the gas film": dict(c15_conductivity=abs(M.conductivity(film=False)[1] / COND["F"] - 1)),
    "oxide limit at 1 bar instead of 3 bar": dict(oxide_limit_K=S.oxide_limit(P=1e5)),
    "loss by hand with the heat of the fuel of the fitted set": dict(zip(("loss_products", "loss_nitrogen"), M.loss_per_100K(F))),
    "Jacobian 1 % too large": dict(jacobian=jac_bad["steep"]),
    "oxygen front on 10 cells": dict(front_change=abs(FRONT[3] - FRONT[2])),
    "hottest point of the fitted set": dict(T_max_printed=max(q["T_max"] for k, q in BASE.items() if k[0] == "F")),
    "steam: heat of the fuel of the printed set for every set": steam_claims(fuel_of=("P", "measured")),
    "steam: evaporation left out": steam_claims(heat=S.STEAM_HEAT - 2257e3),
    "steam: particles of 1.1 mm instead of 2 mm": {k: v for k, v in steam_claims(dp=1.1e-3).items() if k.startswith("steam_s")},
    "scan: level 1/2 instead of 2/3, 3/4 instead of 1": {k: v for k, v in scan_claims(level=0.5).items() if k in ("scan_two_thirds", "scan_one_is_enough")},
    "scan: without the changes of rate, conductivity, feed and stop temperature": scan_claims(skip=("reduction rate / 1.5", "conductivity / 2", *LIVE, "air stopped at 1100 K")),
    "live cases compared with the stored base case": dict(scan_live_gap=max(abs(LIVEQ[c]["both"] - SC["base", *PM]["gain"]) for c in LIVEQ)),
    "work of the bed mixed only before the air instead of the unmixed bed": dict(work_drop_max=max(BASE[(*p, "before the air")]["share"] * (
        BASE[(*p, "before the air")]["work"] / BASE[(*p, "both")]["work"] - 1) for p in sets)),
    "unmixed bed stopped at 1200 K after all": dict(fair_gain_min=0.0),
    "cause tests on the unchanged model": dict(cause_rate_T=min(1 / v for v in OX.values()), cause_oxide=1.0),
    "measured rises with the inert ends of the bed": dict(zip(("measured_rise_min", "measured_rise_max"), D8[D8.half_cycle == "oxidation"].rise_K.agg(["min", "max"]))),
    "measured rises of the reduction": dict(measured_rise_max=D8[D8.half_cycle == "reduction"].rise_K.max()),
    "condition: reduction rate three times faster (stored scan, 100 cells)": add_scan_claims("reduction rate x 3"),
    "sensitivity: outlet within 2 K instead of 10 K of its highest temperature": wait_claims(REC, band=2.0),
    "sensitivity: each mixing levels 90 % of the differences instead of 50 % (two sets, 50 cells)": mix_claims("mix 0.9", S.pairs(BASE)[::3]),
    "condition: the stored scan of the base case only (4 of the 88 cases)": scan_claims(skip=tuple({k[0] for k in SC} - {"base"})),
}

# %%
claims.define_rows(list(ROWS))
BREAK = []
for row, values in ROWS.items():
    for k, v in values.items():
        BREAK.append((row, k, v, claims.breaks(row, k, v)))
print(f"{'injected defect, competing reading or condition':<78}{'claims failed':>14}   examples (claim: value in this row)")
for row in ROWS:
    hit = [(k, v) for r, k, v, c in BREAK if r == row and c]
    print(f"{row:<78}{len(hit):8d} of {len(ROWS[row]):<3d}   " + "; ".join(f"{k}: {v:.4g}" for k, v in hit[:3]))
caught = {k for _, k, _, c in BREAK if c}
print(f"\n{len(ROWS)} rows; {len(caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(sorted(set(claims.metrics) - caught)) or 'none'}")
SAYS = [("92", "share_both_min"), ("94", "share_both_max"), ("85", "share_none_min"), ("89", "share_none_max"), ("above 92", "share_both_min"), ("4", "gain_both_min"), ("9", "gain_both_max"),
        ("0.25", "add_f16_min"), ("0.56", "add_f16_max"), ("0.90", "add_meas_min"), ("0.93", "add_meas_max"), ("9", "scan_products_after_min"), ("16", "scan_products_after_max"), ("83", "scan_cooler_before_lower"),
        ("2.8", "pair_margin_min"), ("3.7", "pair_margin_max"), ("5.6", "steam_margin_kg_min"), ("7.5", "steam_margin_kg_max"), ("18", "scan_after_loss_n"), ("5", "scan_before_loss_n"), ("1.6", "scan_gain_min"), ("19", "scan_gain_max"), ("7.5", "scan_after_drop_max"),
        ("62", "mix_half_min"), ("72", "mix_half_max"),
        ("10", "steam_kg_min"), ("18", "steam_kg_max"), ("11", "steam_s_min"), ("23", "steam_s_max"), ("998", "redraw_start_air_K"), ("164", "redraw_fuel_s"),
        ("1750", "redraw_air_s"), ("1464", "redraw_hot_s"), ("2.0", "redraw_slip"), ("10", "redraw_oxide_single"), ("above 1", "gain1100_min"), ("below 4", "gain1100_max"), ("above 8", "oxide_both_min"), ("below 12", "oxide_both_max"),
        ("above 1", "oxide_none_min"), ("below 6", "oxide_none_max"), ("0.3", "before_part_min"), ("0.6", "before_part_max"), ("0.3", "after_drop_min"), ("0.4", "after_drop_max"), ("0.5", "after_part_max"),
        ("0.9", "scan_after_limit"), ("1268", "last_plateau"), ("409", "printed_rise")]
for literal, k in SAYS:
    claims.says(literal, k)
assert VALUES["c2_fig14"] < 4.0

# %% [markdown]
# **What the page does not claim.** That a cycle was measured; that a bed fails without mixing: all 88 cases reach a
# repeated cycle. Anything about other carriers or fuels, or about the efficiency of a turbine or a plant: the heat in the CO2 and steam leaves in another stream and can still be used (the paper names preheating of the air with the cooler gas, p. 4215). That the measured rate holds
# for the bed of 2007, or that the activation energy of the reduction was tested, since the measurement has one temperature.

# %% [markdown]
# ## What pymrm adds
#
# The numerics are standard finite volumes with an implicit time step. pymrm supplies the operators for gas, convection of heat and conduction, the van Leer face with its Jacobian, `NumJac` and `newton`, so that the sixteen beds,
# each with its own time step, are one array and one Newton solve. The heat budget in four parts, the fits, the mixing step, the stop events and the front theory are NumPy and SciPy in `model.py` and `studies.py`. The proposal to
# mix twice and the reasons for it are the paper's; the size of the gain, its split and the price are worked out on this page.

# %% [markdown]
# ## Reuse
#
# **In practice.** Weigh each mixing against its own steam. In the four sets the second mixing adds 2.8 to 3.7 points over the better single one, worth 5.6 to 7.5 kg of steam from water per m² and cycle; if one mixing takes more, mix
# once or not at all. The single mixing before the air brings three to six tenths of the gain here; the one after the air made the share lower in 18 of the 88 cases, by up to 7.5 points, but is the better single one when the reduction
# is three times faster. The one before the air made the share lower in 5 of the 88 cases. Check your own case first, because one mixing can be enough when air down to 1100 K is useful or when the carrier holds more oxide (R4). The scan changes one input at a time; two changes together can go further. Compare the gain with the steam of R5.
#
# - **Your own bed:** `model.heat_budget(case)` takes the bed (length, density, active content), the gases (feed temperature, pressure, flow, composition), the rate laws and the stop rules in one `Case` and returns the heat budget of the repeated cycle for
#   the four ways of mixing. Start from `model.make("P", "measured")` or `model.make("F", "Fig. 16")` and change fields with `dataclasses.replace`. It stops with an error for inputs that make no sense, for a plateau below the stop temperature and for a bed that does not repeat; it warns
#   when length, density, active content, pressure, feed temperature, flows, composition or a stop value lies outside the range run on this page, and when the cells are too coarse. It does not warn for other rate constants,
#   reaction orders, heats of reaction, conductivities or another factor on the solid heat capacity. The molar masses and heat capacities are those of copper, copper oxide and alumina, so it does not fit another carrier. The scan has beds of 0.75 to 2 m. A bed of 5 m was tried as well and takes about three minutes; the time steps are divided by the bed length above 1 m. At 20 bar and the flows of Table 4 the default number of cells is too small
#   and the solver stops ("singular matrix" or "Did not converge"); `heat_budget` then raises an error that asks for a larger `n`, and `n=200` worked there and takes 3 to 4 minutes.
# - **By hand first:** `model.front_theory(case)` gives the two front velocities and the plateau of the unmixed bed. For a carrier that does not react completely give `X_red`.
# - **The steam:** `studies.steam_price(gain, fuel_heat)` with the gain in points and the heat of the fuel per m² and cycle (`fuel_heat` in the budget).
#
# Both functions on a bed that is not in the papers: 1.5 m long, 18 % copper oxide, 5 bar, 1.5 kg/(m² s) of air, feeds at 900 K, printed heat, measured rate.

# %%
NEW = replace(M.make("P", "measured"), L=1.5, w_CuO=0.18, P=5.0e5, G_air=1.5, T_feed=900.0)
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    new = timed("new case", M.heat_budget, NEW, n=60, fine=2.0)
print("warning:", seen[0].message)
hand = new["by hand"]
print(f"by hand: reaction front {1e3 * hand['v_reaction']:.2f}e-3 m/s, heat front {1e3 * hand['v_heat']:.3f}e-3 m/s, plateau of the unmixed bed {hand['plateau']:.0f} K (budget: {new['none']['plateau']:.0f} K)")
for s in M.SCHEMES:
    print(f"  mixed {s:<16} air above 1200 K {new[s]['share']:.1f} %, oxide unused {new[s]['oxide']:.1f} %, plateau {new[s]['plateau']:.0f} K")
kg, s0, s1 = S.steam_price(new["both"]["share"] - new["none"]["share"], new["both"]["fuel_heat"], P=NEW.P)
print(f"  steam worth the gain: {kg:.0f} kg per m2 and cycle, {s0:.0f} to {s1:.0f} s at 5 bar")
for wrong in (dict(P=3.0), dict(T_feed=600.0), dict(G_air=-1.0), dict(w_CuO=20.0), dict(T_stop=800.0)):
    try:
        M.heat_budget(replace(NEW, **wrong))
    except ValueError as err:
        print(f"  {wrong}: stops with \"{err}\"")

# %% [markdown]
# **What the page does not know.** How long complete mixing takes, how much steam it really uses and what it does to the particles; heat losses; a difference between gas and particle temperature; Cu2O as an intermediate; other carriers, whose
# reduction can take up heat. The two rate laws are read from one figure and one measurement.
#
# **Related pages.** `I1.8` (how much carrier two stirred reactors need) and `B3.10` (the kinetics of the grains) treat the same chemistry without a bed; `I1.7` and `D3.10` trap heat in a catalyst bed by turning the flow; `J1.16` and
# `I1.22` have fronts in beds of a sorbent. New here is a bed whose solid takes part in the reaction and also stores the heat, run through its fuel and air periods, and what the two mixings do for that heat.

# %%
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# title: "The TSA shortcut model with step isotherms: what an isothermal adsorption step leaves out"
# description: "The equilibrium shortcut of Joss et al. for a temperature swing cycle, with the step isotherms of Hefti et al., against a non-isothermal column: at the shortcut's step times two materials take up less because the bed warms, while the uptake rate, a value the source assumes, costs little; for one of them a shorter adsorption step restores the recovery at a lower productivity, and less is lost when the heating and cooling times are changed too."
# categories: [sec:J, struct:S4, struct:S5, struct:S10, tier:T2, data:tier2]
# date: 2026-12-23
# ---
#
# # The TSA shortcut model with step isotherms: what an isothermal adsorption step leaves out
#
# **Catalog ID:** `J1.26` · **Structures:** `S4`, `S5`, `S10` · **Tier:** T2
#
# **The shortcut model of Joss et al. sizes a CO₂ capture bed as if it stayed at one temperature while it takes up
# CO₂; for MOF-Mn and MOF-Fe, two metal-organic frameworks that hold much less CO₂ above a certain temperature, a
# column model with a heat balance takes up, at one operating point for each, only 88 % and 50 % of what the shortcut
# counts on in the same time.** The heat of adsorption warms the bed; the uptake rate, a value the source assumes,
# costs less than 1 % on its own. In the full cycle, in which the bed takes up CO₂ cold and releases it hot, the share
# of the CO₂ recovered with MOF-Mn falls from 0.90 to 0.77 at the shortcut's step times. A shorter adsorption step
# restores it, at about half the shortcut's productivity when it is the only change and about 30 % below it when the
# heating and cooling times are changed too; none of these step times was optimised. These are results of one model
# column whose heat transfer coefficient is assumed too, not measurements.
#
# In temperature swing adsorption (TSA) a packed bed takes up CO₂ cold and releases it hot. Joss et al. (2015) replace the
# simulation of the column by balances over the whole bed: local equilibrium, uniform states, and an adsorption step
# at constant temperature. Hefti et al. (2016) use this shortcut for materials whose CO₂ isotherm jumps at a
# temperature-dependent step pressure. At the two operating points below, the heat of
# adsorption warms the bed to just below the step temperature. From there the bed takes up more CO₂ only as fast as the
# coolant removes the heat. This page rebuilds the shortcut, runs its adsorption step in a column with an energy balance,
# and changes one assumption at a time.
#
# The first two percentages hold for MOF-Mn with adsorption at 326 K and desorption at 387 K, and for MOF-Fe with 305 K
# and 351 K; over 18 readings of the inputs (heat transfer coefficient, gas heat capacity, pressure of the feed flux and
# of the bed, heat of adsorption) they are 80 to 96 % and 45 to 59 %. Over the nodes run, the uptake falls short up to
# an adsorption temperature of 334 K (MOF-Mn) and 309 K (MOF-Fe). Closer to the step the column passes the isothermal
# uptake, because the coolant at 300 K keeps cooling the bed. The missing uptake is late, not lost: with 1.3 times
# (MOF-Mn) and 2.7 times (MOF-Fe) the step time the column catches up, at the price of CO₂ that leaves with the off-gas.
#
# For 80 % of the isothermal uptake with adsorption at 305 K, the step temperature of MOF-Mn at the CO₂ pressure of the feed
# must lie about 45 K above the coolant.
# With four times the heat transfer coefficient the shortfall of MOF-Mn is gone. The changed step times (shorter
# adsorption, longer cooling, slightly shorter heating) cost productivity, 58 instead of the shortcut's 84 kg/(m³ h) (the column at the shortcut's step times gives 71.4, at the lower
# recovery), and heat, 3.5 instead of 2.8 MJ/kg. The 45 K hold for the printed column and flow (36 and 55 K at two
# other readings of the inputs). The column is a model too, not a measurement: it shares with the shortcut the printed isotherm, the
# constant heat of adsorption, no nitrogen uptake, uniform pressure and the lumped wall coefficient.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.29.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J1.26-tsa-step-isotherm-shortcut"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_convflux_upwind, construct_div, NumJac, newton, and the checks
# check_jacobian, observed_orders and find_roots.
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
TIMES, B = {}, {}
NAME = {"Mn": "MOF-Mn", "Fe": "MOF-Fe"}


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``, then from the results ``B``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name] if name in v else B[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


def study(*names):
    """Run studies of the baseline and keep their results and times."""
    for name in names:
        t0 = time.time()
        B.update(M.STUDIES[name](M.C0, DATA))
        TIMES[name] = time.time() - t0


# %% [markdown]
# ## Background
#
# **The cycle.** Four steps: heating with one open end (the product leaves), cooling with both ends closed,
# pressurisation with feed, adsorption with feed at constant pressure. Heat goes in and out through the column wall.
#
# **What the authors already say about the shortcut.** Joss et al. call it "representative of an upper performance
# bound, which is approached with a very efficient column and fast heat removal during the adsorption step" (p. 3032).
# Their detailed model for zeolite 13X at the same step times shows CO₂ at the outlet before the end of the step, "due to
# the dispersed front and to the temperature rise" (p. 3032). They add that comparing the two models at one step
# time is delicate, because the detailed model has a range of possible times: "this makes a meaningful comparison
# difficult" (p. 3035). And: "the temperature rise is neglected, the breakthrough time is overestimated and the width of
# the front is not accounted for" (p. 3036). Hefti et al. describe the isothermal step as "infinitely fast heat transfer
# during that step" (p. 162), ask for a "safety-margin" between the adsorption temperature and the step (p. 166),
# note for MOF-Fe and MOF-Zn that a temperature rise "in excess of 15 K results in a drastic drop" (p. 172), and rank
# their materials with the detailed model, not with the shortcut (p. 171).
#
# Of the lower performance of their detailed model Joss et al. write: "First and most importantly, heat effects and mass
# transfer resistance, which are accounted for in the detailed model, lead to an incomplete loading of the bed at the end
# of the adsorption step" (p. 3035). Hefti et al. say of MOF-Fe and MOF-Zn that "only a fraction of the nominal cyclic
# capacity is exploited", because of the adsorption heat, and of MOF-Mn that "most of the nominal capacity is used"
# (p. 172).
#
# So the direction of the effect is known, and both papers show a size. For zeolite 13X Joss et al. find "a lower CO₂
# loading in the column at the end of the adsorption step" than in the shortcut (p. 3032); with the step times of the
# detailed model varied, its largest productivity is about 6 % below the shortcut's (Fig. 7A, heating at 440 K, read by
# eye). In the detailed model of Hefti et al. the loading averaged over the column at the end of the adsorption step is
# 1.90 mol/kg for MOF-Mn and 2.19 mol/kg for material B, whose step lies at a higher temperature; they ascribe the
# difference to the temperature rise (p. 174), and the paper does not say at which step times. Both papers have a
# supplement that compares the two models further; neither was read for this page. **Against the two papers this page adds
# the uptake of one adsorption step as a fraction of its isothermal limit for step isotherms, and the split of the
# shortfall into heat and mass transfer.**

# %% [markdown]
# ## The published model
#
# **Step isotherm (Hefti Eqs. 1 to 7).** Loading $n$ switches from a lower to an upper branch at a step pressure that
# rises with temperature:
#
# $$ n = n_L(p,T)\,(1-w) + n_U(p,T)\,w,\qquad w = \left(\frac{1}{1+e^{-x}}\right)^{4},\qquad
# x = \frac{\ln p - \ln p_{step}(T)}{\sigma(T)}, $$
#
# with $n_L$ a Langmuir term, $n_U$ a Langmuir plus a Henry term, and $p_{step}$ and all constants of van 't Hoff type
# around $T_0$. At $x = 0$ the weight is $w = 1/16$: $p_{step}$ is the foot of the step, not its middle.
#
# **Shortcut (Joss Eqs. 4 to 25).** The bed is uniform and in equilibrium during heating and cooling; the energy balance
# gives the time of each step:
#
# $$ \left(C_b - \rho_b\,\Delta H\,\frac{dn}{dT}\right)\frac{dT}{dt} = U S\,(T_w - T), \qquad C_b=\rho_b c_p. $$
#
# Pressurisation adds feed at a flat composition. The adsorption step is isothermal, a front at equilibrium. For a shock
# from the state after pressurisation $(y_p, n_1)$ to the feed state $(y_F, n_0)$ its duration is
#
# $$ t_{ads} = \frac{L\,\varepsilon c}{F_0}\left[1 + \frac{\rho_b\,s}{\varepsilon c\,(1-y_F)}\right],\qquad
# s = \frac{n_0 - n_1}{Y_F - Y_p},\qquad Y=\frac{y}{1-y}. $$
#
# Joss et al. print the shock (Eq. 18). With a step isotherm the front can also be composite, and Hefti et al. name five
# structures (p. 159). The page takes $s$ as the slope at the feed state of the lower convex envelope of $n(Y)$, which
# gives Eq. 18 back for a shock. This is the last chord that Hefti et al. draw in their Fig. 3 (p. 160, against the partial
# pressure of CO₂); they print no formula for it. In Hefti et al. (p. 160, Fig. 3 caption) this time is "the time required for the column to
# be fully saturated". Purity, recovery, productivity (per bed volume, Hefti Eq. 14) and heat demand follow from the
# moles held at the ends of the steps.
#
# **Resolved column (the page's equations, with the assumptions of Hefti p. 159).** Neither paper prints the equations of its
# detailed model. Per bed volume, with $F$ the molar flux and $c=P/RT$:
#
# $$ \varepsilon\frac{\partial (cy)}{\partial t}+\frac{\partial (Fy)}{\partial z}+\rho_b\frac{\partial n}{\partial t}=0,\qquad
# \varepsilon\frac{\partial c}{\partial t}+\frac{\partial F}{\partial z}+\rho_b\frac{\partial n}{\partial t}=0,\qquad
# \frac{\partial n}{\partial t}=k\,(n_{eq}-n), $$
#
# $$ C_b\frac{\partial T}{\partial t}-\rho_b\,\Delta H\frac{\partial n}{\partial t}+c_{pg}F\frac{\partial T}{\partial z}=U S\,(T_w-T). $$
#
# The flux has no equation of its own in time: it is what the total balance needs. In the closed steps the
# pressure $P(t)$ is unknown too, and is fixed by zero flux at the closed end.

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed (Hefti Tables 1 to 5):** all isotherm constants; column 1.2 m long, radii 15 and 16 mm, wall 4 MJ/(m³ K);
# heating at 420 K, cooling at 300 K; feed 303 K, 1.1 bar, $3.5\times10^{-4}$ m³/s with 12 % CO₂; bed density 575 kg/m³;
# overall coefficient 16.8 W/(m² K); $k$ = 0.15 1/s; heat capacity 1600 J/(kg K) for MOF-Mn and 1500 for the others.
# The uptake rate and the heat transfer coefficients are not measured on these materials: Hefti et al. assumed them "to be
# similar as those reported for fixed beds packed with zeolite particles" (p. 176).
#
# **CHOSEN by the page:** bed pressure 1.0 bar, the atmospheric level both papers use (Joss Table 2; Hefti p. 166 and Fig. 5),
# although the feed is printed at 1.1 bar; the feed flux evaluated at 1.1 bar and 303 K, the feed state of Table 2 (the text
# has it "fed at ambient pressure and 303 K", p. 169; the page runs 1.0 bar as a reading); void
# fraction $\varepsilon = 1 - 575/3200$ from the printed bed and material densities; gas heat capacity 30 J/(mol K), which
# neither paper prints; no axial dispersion and no pressure drop; wall lumped with the coolant. **CHOSEN study
# settings:** two head points, MOF-Mn at 326 and 387 K (the best node that meets recovery 0.90 and purity 0.96) and MOF-Fe
# at 305 and 351 K (the printed optimum); the flat state of the shortcut as the start of the adsorption step; 305 and
# 419 K in the study of the step position; the changed step times of the cycle; every threshold in a verdict.
#
# **A simplification the authors state (Hefti p. 161).** Both papers put one constant heat of adsorption in the energy
# balance (Hefti p. 159). For MOF-Mn that is 58.1 kJ/mol, a mean that starts at zero loading. The same isotherm has a larger
# heat where the bed crosses the step. The page keeps the printed mean and runs the local value as a reading.
#
# **Left out:** the heat capacity of the adsorbed CO₂, water, and any second adsorbing gas.

# %%
C0 = M.C0
PR = C0.pr
print(f"F0 = {PR.F0:.3f} mol/(m2 s), eps = {PR.eps:.4f}, U S = {PR.US:.0f} W/(m3 K), wall {PR.Cw / 1e6:.3f} MJ/(m3 K)")
print(f"eps from the bed void of 35 % (Hefti p. 162) and the printed particle density: {0.35 + 0.65 * (1 - 860 / PR.rho_s):.4f}")
for key in M.HEAD:
    m = C0.mat(key)
    print(f"{NAME[key]}: C_b = {PR.rho * m.cp / 1e6:.4f} MJ/(m3 K), dH = {m.dH / 1e3} kJ/mol, step at y_F P: {m.T_step(0.12):.2f} K, "
          f"at 1 bar: {m.T_step(1.0):.2f} K, dT* = {PR.dT_star(m):.1f} K")

# %% [markdown]
# ## The data
#
# The parameters are typed from Tables 1 to 5 of Hefti et al. The figures give points for comparison only, and all
# of them are results of the authors' models, not measurements: recovery contours of Fig. 6 and Pareto points of Fig. 8
# (DIGITISED), and the optima of Fig. 7 (printed labels, DIGITISED positions). The page uses the panels of MOF-Mn and MOF-Fe;
# the panels of the other materials in Figs. 6 to 8 were not read. The check values come from an independent script.

# %%
DATA = {"fig6": load_data("hefti2016-fig6-recovery-contours.csv", page=PAGE),
        "fig7": load_data("hefti2016-fig7-optima.csv", page=PAGE),
        "fig8": load_data("hefti2016-fig8-mofmn-pareto.csv", page=PAGE),
        "cv": load_data("check_values.csv", page=PAGE).set_index("name")}
for f in ("hefti2016-fig6-recovery-contours.csv", "hefti2016-fig7-optima.csv", "hefti2016-fig8-mofmn-pareto.csv", "check_values.csv"):
    print(cite_data(load_meta(f, page=PAGE)))
print({k: len(v) for k, v in DATA.items()}, "rows")

# %% [markdown]
# ## PyMRM implementation
#
# `model.Column` solves $y/y_F$, $T/100\,$K, $n$ and $F/F_0$ in every cell, plus $P$ in a closed step, in one Newton system
# per time step (backward Euler).
#
# - All transport is $\partial\phi/\partial z$ with $\phi = (Fy,\ F,\ FT)$. `construct_convflux_upwind` with unit velocity and
#   `construct_div` make one constant matrix; the unknown flux sits inside $\phi$. The heat convection is written
#   $c_{pg}F\,\partial_z T = c_{pg}[\partial_z(FT) - T\,\partial_z F]$, with $\partial_z F$ from the total balance, so that every nonlinear term is local.
# - Feed end: $\phi$ is given (`{"a": 0, "b": 1, "d": phi}`), or zero when it is closed. Far end: `{"outflow": True}`.
# - `NumJac` with shape `(N, fields)` gives the local blocks. Only in the closed cooling step can the flow turn; there the
#   upwind value follows the sign of $F$ and `NumJac` also takes the neighbouring cells (`axes_diagonals=[0]`).
# - In a closed step the last rows read $P_i = P_{i+1}$ and $F_N = 0$. These rows and the total balance have no
#   time derivative of their unknown (structure `S10`).
# - `newton` starts from the extrapolated last two steps. Where full steps fail it is restarted with damping, and if that
#   fails too the time step is halved and counted.
# - Below $10^{-6}$ bar the isotherm goes on linearly, so that a Newton iterate cannot leave its range.
#
# The shortcut, the envelope, the slice estimate and the cycle loop are plain NumPy and SciPy in `model.py`.

# %%
study("heats", "isothermal", "heads", "cycles", "onechange")
CHECK = assert_check_values(M.check_rows(B), page=PAGE)
_r = DATA["cv"].rtol
_worst = max(CHECK, key=lambda k: abs(CHECK[k]) / _r[k])
print(f"{len(CHECK)} check rows agree within their rtol; closest to its limit: {_worst}, "
      f"deviation {CHECK[_worst]:.1e} of {_r[_worst]:.0e}")
_guard = [k for k in CHECK if k.startswith(("Tstep_", "n_", "dTstar_", "margin_", "H_"))]
print(f"{len(_guard)} rows (Tstep, n, dTstar, margin, H) repeat closed forms: they guard the transcription only")
print(f"the two uptake_f_iso rows are compared after extrapolation from {C0.N_iso // 2} and {C0.N_iso} cells; at {C0.N_iso} cells MOF-Fe "
      f"is {abs(B['f_iso_Fe'] / DATA['cv'].value['uptake_f_iso_Fe'] - 1):.1e} from its row, against an rtol of {_r['uptake_f_iso_Fe']:.0e}")
print("mean heats and shortcut: other quadratures and time integration. Column and cycle rows: scipy BDF instead of")
print("backward Euler and pymrm.newton, but the same upwind discretisation in space, extrapolated in the number of cells")

# %% [markdown]
# ## Results
#
# ### One assumption at a time
#
# $f$ is the uptake of the column during $t_{ads}$ over the isothermal uptake $n_0-n_1$, at the shortcut's own step time. That
# time just saturates an isothermal bed in equilibrium (Hefti p. 160), for which $f=1$. $f<1$ means that the column is
# late; where the coolant takes the bed below $T_{ads}$, $f$ can pass 1, even with an early breakthrough (MOF-Mn at 345
# and 387 K).

# %%
study("slowrate", "variants", "time")
print("uptake after t_ads over the isothermal uptake, f           MOF-Mn 326/387 K   MOF-Fe 305/351 K")
for lab, q in (("isothermal, local equilibrium (numerical front width only)", "f_iso_eq"), ("isothermal, k = 0.15 1/s", "f_iso"),
               ("with heat, local equilibrium", "f_heq"), ("with heat, k = 0.15 1/s", "f")):
    print(f"  {lab:<58} {B[q + '_Mn']:.4f}             {B[q + '_Fe']:.4f}")
print(f"  {'highest temperature with heat, k = 0.15 1/s, K':<58} {B['T_max_Mn']:.1f}              {B['T_max_Fe']:.1f}")
print(f"  {'step temperature at the feed pressure, K':<58} {B['TF_Mn']:.1f}              {B['TF_Fe']:.1f}")
print(f"  {'CO2 fed that leaves at the outlet':<58} {B['lost_Mn']:.3f}              {B['lost_Fe']:.3f}")
print("one more change each, 30 cells:")
for lab, q in (("reference", "base"), ("local isosteric heat of the isotherm", "local"), ("coolant at T_ads instead of 300 K", "wall"),
               ("separate heat balance of the wall", "wallstate"), ("4 times the heat transfer coefficient", "U4")):
    print(f"  {lab:<58} {B[f'var_{q}_Mn']:.4f}             {B[f'var_{q}_Fe']:.4f}")
say("**Heat takes the uptake, not mass transfer.** With the printed uptake rate alone the column reaches <<a:.1f>> and "
    "<<b:.1f>> % of the isothermal uptake. With heat it reaches <<c:.0f>> % (MOF-Mn) and <<d:.0f>> % (MOF-Fe), and local equilibrium changes that "
    "by less than <<e:.1f>> percentage points. Heat alone makes up <<c7_share_Mn:.2f>> and <<c7_share_Fe:.3f>> of the shortfall. That rate is an assumption of Hefti et al. "
    "(p. 176), but heat stays the larger loss at a rate ten times smaller: the isothermal column then reaches about <<g:.0f>> and <<h:.0f>> %, the column "
    "with heat <<i:.0f>> and <<j:.0f>> %. At $k$ = 0.005 1/s the isothermal column of MOF-Mn falls clearly short too (break table).",
    g=100 * B["f_iso_slow_Mn"], h=100 * B["f_iso_slow_Fe"], i=100 * B["f_slow_Mn"], j=100 * B["f_slow_Fe"],
    a=100 * B["f_iso_Mn"], b=100 * B["f_iso_Fe"], c=100 * B["f_Mn"], d=100 * B["f_Fe"],
    e=np.ceil(1000 * max(B["f_heq_Mn"] - B["f_Mn"], B["f_heq_Fe"] - B["f_Fe"])) / 10)
say("**The heat of adsorption used matters.** Between 25 and 75 % of the feed loading at $y_F P$ the isotherm of MOF-Mn has an isosteric heat of <<l1:.0f>> to "
    "<<h1:.0f>> kJ/mol, against the printed mean of 58.1; for MOF-Fe <<l2:.0f>> to <<h2:.0f>> against 54.6. With the local heat $f$ is "
    "<<var_local_Mn:.2f>> and <<var_local_Fe:.2f>>. The isothermal shortcut also assumes a wall that takes up all heat; a coolant at "
    "$T_{ads}$ gives $f$ = <<var_wall_Mn:.2f>> and <<var_wall_Fe:.2f>>, so the 300 K coolant helps the column.",
    l1=B["qst_Mn"][0], h1=B["qst_Mn"][1], l2=B["qst_Fe"][0], h2=B["qst_Fe"][1])

# %%
fig, ax = plt.subplots(2, 3, figsize=(12, 6.4))
for i, key in enumerate(M.HEAD):
    d = B[f"head_{key}"]
    z = (np.arange(C0.N_head) + 0.5) / C0.N_head * PR.L
    for (step, u), c in zip(d["hist"]["snap"].items(), plt.cm.viridis(np.linspace(0, 0.85, 4))):
        lab = f"{step / (4 * C0.N_head):.1f} $t_{{ads}}$"
        ax[i, 0].plot(z, u[:, 1], color=c, label=lab)
        ax[i, 1].plot(z, u[:, 2], color=c, label=lab)
    ax[i, 0].axhline(d["TF"], color="k", ls=":", lw=1)
    ax[i, 0].annotate("step at feed pressure", (0.02, d["TF"]), xytext=(0, 3), textcoords="offset points", fontsize=8)
    ax[i, 0].set(ylabel=f"{NAME[key]}\ntemperature (K)", ylim=(None, d["TF"] + 0.12 * (d["TF"] - 300)))
    ax[i, 1].axhline(d["sc"]["n0"], color="k", ls=":", lw=1)
    ax[i, 1].set_ylabel("loading (mol/kg)")
    q = B[f"time_{key}"]
    t = q["hist"]["t"] / q["sc"]["ta"]
    ax[i, 2].plot(t, q["gain"], "C0", label="uptake / isothermal uptake")
    ax[i, 2].plot(t, q["hist"]["y_out"] / PR.y_F, "C1", label="outlet CO$_2$ / feed CO$_2$")
    ax[i, 2].axvline(1, color="k", ls=":", lw=1)
    ax[i, 2].axhline(1, color="k", ls=":", lw=1)
    for a in ax[i, :2]:
        a.set_xlabel("position (m)")
    ax[i, 2].set_xlabel("time / $t_{ads}$")
ax[0, 0].legend(fontsize=8)
ax[0, 2].legend(fontsize=8)
fig.suptitle("Adsorption step with heat: the bed warms to just below the step and then loads slowly")
fig.tight_layout()
plt.show()

# %%
print("what more time does             5 % of the rise at the outlet      f = 1 reached at      CO2 lost by then")
for key in M.HEAD:
    print(f"  {NAME[key]}   {B['t5_' + key]:.2f} t_ads (f = {B['f5_' + key]:.2f})              {B['t1_' + key]:.2f} t_ads             {B['lost1_' + key]:.2f}")
say("**Late, not lost.** Behind the front the bed warms to <<c8_gap_Mn:.1f>> K (MOF-Mn) and <<c8_gap_Fe:.1f>> K (MOF-Fe) below the step temperature "
    "at the feed pressure; from there it loads further only as fast as the coolant removes the heat. With more time $f$ reaches 1, after <<t1_Mn:.2f>> and "
    "<<t1_Fe:.2f>> times $t_{ads}$, when <<a:.0f>> and <<b:.0f>> % of the CO₂ fed has left at the outlet. Part of that leaves without any warming: the isothermal shortcut recovers <<sa:.0f>> and <<sb:.0f>> % of what it is fed. Joss et al. name "
    "\"the extreme case of long adsorption times\", with \"low recovery\", as a possible basis for a comparison (p. 3035).",
    a=100 * B["lost1_Mn"], b=100 * B["lost1_Fe"], sa=100 * B["sc_Mn_r"], sb=100 * B["sc_Fe_r"])

# %% [markdown]
# ### Inputs the page chooses, and the materials left out

# %%
study("readings", "materials")
print("  U    cpg   flux at  bed P      f MOF-Mn  f MOF-Fe   isothermal MOF-Mn  MOF-Fe")
for r in B["readings"]:
    lab = "  ".join(f"{q:4.1f}" for q in r[0]) if isinstance(r[0], tuple) else r[0]
    print(f"  {lab:<26}  {r[1]:.3f}     {r[2]:.3f}      {r[3]:.3f}              {r[4]:.3f}")
print("other printed materials, adsorption at 305 K: f with heat / isothermal")
for key, b in (("Zn", 351), ("A", 385), ("B", 398), ("Mg", 419)):
    print(f"  {'MOF-' + key if len(key) == 2 else 'material ' + key:<11} desorption {b} K: {B['mat_f_' + key]:.3f} / {B['mat_iso_' + key]:.3f}")
say("Over the <<n:d>> readings run, $f$ is <<read_min_Mn:.3f>> to <<read_max_Mn:.3f>> for MOF-Mn and <<read_min_Fe:.3f>> to <<read_max_Fe:.3f>> for "
    "MOF-Fe. This is a list of readings, not an error bound. In each of them the isothermal column stays at least <<g:.3f>> above the column with heat. The coefficient of "
    "20 W/(m² K) is the one Hefti et al. call a \"conservative value\" (p. 162): with four times the 16.8 used here the shortfall of MOF-Mn is gone "
    "($f$ = <<var_U4_Mn:.2f>>). For MOF-Zn and materials A and B heat is again the larger loss; MOF-Mg desorbs incompletely at 419 K, since its step "
    "at 1 bar lies at <<Tdes_Mg:.0f>> K. MOF-Co is not run: its step at the feed pressure lies at <<TF_Co:.0f>> K, below the "
    "coolant at 300 K, so the cooled bed stays above its step.",
    n=len(B["readings"]), g=np.floor(1000 * B["c6_gap_min"]) / 1000)

# %% [markdown]
# ### An estimate from one slice of the bed
#
# Two short calculations explain the numbers without a column.
#
# *A ceiling.* If the whole bed sat at the step temperature $T_F$ for the whole step, the heat leaving would allow
#
# $$ H = \frac{C_b(T_F-T_{ads}) + [\,US\,(T_F-T_c) + c_{pg}F_0(T_F-T_{feed})/L\,]\,t_{ads}}{\rho_b\,\Delta H\,(n_0-n_1)}. $$
#
# As long as $T\le T_F$, $f\le H$. It limits only where $H<1$.
#
# *An estimate.* A slice that the front reaches jumps adiabatically to $T_0$, with $C_b(T_0-T_{ads})=\rho_b\Delta H\,[n(y_F,T_0)-n_1]$, and then
# cools along the feed isobar, $(C_b-\rho_b\Delta H\,dn/dT)\,dT/dt=-US\,(T-T_c)$. This gives its uptake $a(s)$ at age $s$. The front moves such that
# all slices together take up the CO₂ that is fed: $a(0)\,\dot x + \int a'(t-t')\,dx(t') = 1/t_{ads}$, until $x=1$. Nothing is fitted.

# %%
study("nodes")
print("material  T_ads  T_des     f       H     max T - T_F   slice estimate")
for (key, a, b), r in B["nodes"].items():
    print(f"  {NAME[key]}  {a:.0f}    {b:.0f}   {r['f']:.3f}   {r['H']:.2f}    {r['over']:6.2f}      {B['est_all'][key, a, b]:.3f}")
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
for key, mk in (("Mn", "o"), ("Fe", "s")):
    q = [k for k in B["est"] if k[0] == key]
    ax[0].plot([B["nodes"][k]["f"] for k in q], [B["est"][k] for k in q], mk, label=NAME[key])
    q = [r for k, r in B["nodes"].items() if k[0] == key]
    ax[1].plot([r["H"] for r in q], [r["f"] for r in q], mk, label=f"{NAME[key]}, nodes")
ax[0].plot([0.4, 1], [0.4, 1], "k:", lw=1)
ax[0].set(xlabel="f, resolved column", ylabel="f, slice estimate", title="Slice estimate against the column")
study("margin")
_m = [M.step_run(C0, float(x)) for x in B["margin_x"]]
ax[1].plot([d["H"] for d in _m], [d["f"] for d in _m], "k^-", ms=4, lw=0.8, label="MOF-Mn, step moved")
ax[1].plot([0.4, 1], [0.4, 1], "k:", lw=1, label="ceiling f = H")
ax[1].set(xlabel="heat ceiling H", ylabel="f, resolved column", title="Uptake and heat ceiling")
for a in ax:
    a.legend(fontsize=8)
fig.tight_layout()
plt.show()
_b = B["budget_Mn"], B["budget_Fe"]
say("At the six nodes of the left figure the slice estimate is within <<e:.2f>> of the column, which supports the picture behind it: slices that the front "
    "reaches late, or leaves hot, are still loading at $t_{ads}$. The ceiling alone does not predict $f$: for MOF-Mn it is above 1. At the <<c10_n:d>> nodes where $H<1$ and the bed stays below $T_F$, "
    "$f$ is at least <<low:.2f>> below $H$; MOF-Fe at 309 and 410 K overshoots $T_F$ by <<over:.1f>> K and is not judged. In the resolved column the "
    "wall takes <<w1:.2f>> (MOF-Mn) and <<w2:.2f>> (MOF-Fe) of the heat of the isothermal uptake, the gas <<g1:.2f>> and <<g2:.2f>>, and the bed keeps "
    "<<b1:.2f>> and <<b2:.2f>>; each set adds up to $f$. Up to 334 K for MOF-Mn $f$ is <<map_f_min_Mn:.3f>> to <<map_f_max_Mn:.3f>> at the nodes "
    "run, and up to 309 K for MOF-Fe <<map_f_min_Fe:.3f>> to <<map_f_max_Fe:.3f>>. **Closer to the step $f$ passes 1**: <<c15_f345:.2f>> at the printed energy "
    "optimum of MOF-Mn (345 and 387 K). There the isothermal uptake is small and the coolant cools the bed below $T_{ads}$.",
    e=np.ceil(100 * B["c11_max"]) / 100, low=np.floor(100 * B["c10_min"]) / 100, over=B["nodes"]["Fe", 309.0, 410.0]["over"], w1=_b[0][1], w2=_b[1][1], g1=_b[0][2], g2=_b[1][2], b1=_b[0][0], b2=_b[1][0])

# %% [markdown]
# ### How far above the coolant must the step lie?
#
# Only the step of MOF-Mn is moved, through its step pressure at $T_0$. Adsorption at 305 K and desorption at 419 K (CHOSEN, so that each
# case regenerates). The margin is the step temperature at the feed pressure minus the coolant temperature.

# %%
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.plot(B["margin_x"], B["margin_f"], "o-", label="with heat")
ax.plot(B["margin_x"][[0, 4, 8]], B["margin_iso"], "s--", color="C2", label="isothermal, printed uptake rate")
ax.axhline(0.8, color="k", ls=":", lw=1)
ax.plot(B["margin_base"], 0.8, "k*", ms=11, label="80 % of the isothermal uptake")
ax.axvspan(B["margin_combo"], B["margin_local"], color="0.9", zorder=0, label="readings run")
ax.set(xlabel="step temperature at feed pressure minus coolant (K)", ylabel="f after $t_{ads}$",
       title="A step tens of kelvin above the coolant")
ax.legend(fontsize=8)
plt.show()
_rule = {"base": 1.0, "U2": 0.5, "Uhalf": 2.0, "dH2": 0.5}
_dT = PR.dT_star(C0.mn)
print("margin for f = 0.80, K                              computed   45 (dT*/56)^0.6")
for lab, k in (("baseline", "base"), ("U doubled", "U2"), ("U halved", "Uhalf"), ("heat of adsorption halved", "dH2"),
               ("local isosteric heat", "local"), ("U = 20, no gas heat capacity, flux at 1.0 bar", "combo")):
    print(f"  {lab:<48} {B['margin_' + k]:6.1f}     " + (f"{45 * _rule[k]**0.6:.1f}  (dT* = {_dT * _rule[k]:.0f} K)" if k in _rule else ""))
say("**80 % of the isothermal uptake needs a margin of about <<margin_base:.0f>> K** (<<margin_combo:.0f>> to <<margin_local:.0f>> K over the readings run). "
    "Hefti et al. ask that the adsorption temperature be \"at least a few degrees lower\" than the step (p. 166) and show one example, "
    "about 34 K below it (Fig. 4, open circle, read by eye); "
    "the margin here is counted from the coolant, a different and larger distance. The curve has a flat top, $f$ = <<top_f:.2f>> near <<top_x:.0f>> K: "
    "a step further away gains nothing. There the bed no longer regenerates fully at 419 K: "
    "the loading left before adsorption is <<n1b:.2f>> mol/kg at 96 K, against <<n1a:.2f>> at 50 K.", n1a=_m[4]["sc"]["n1"], n1b=_m[8]["sc"]["n1"])
say("**It is not a material property.** For this material and feed it follows $\\Delta T^{\\ast} = F_0 y_F \\Delta H/(U S L)$, the superheat at which the wall removes the heat of all CO₂ fed "
    "(<<d:.0f>> K here). The fit $45\\,\\mathrm{K}\\,(\\Delta T^{\\ast}/56\\,\\mathrm{K})^{0.6}$ stays within <<e:.1f>> K for $\\Delta T^{\\ast}$ of 28, 56 and 112 K when $U$ "
    "changes. Halving the flow or doubling the length gives the same $f$ as doubling $U$, and halving the length the same as halving $U$. "
    "This follows from the equations: $U$, flow and length enter through one group, and only the uptake rate breaks it (within <<g:.3f>>). "
    "It does not cover a change of the heat of adsorption: with half of it the margin is <<m:.1f>> K lower than the fit.",
    d=_dT, e=np.ceil(10 * B["rule_err"]) / 10, g=np.ceil(1000 * B["rule_group"]) / 1000, m=-B["rule_err_dH2"])

# %% [markdown]
# ### The full cycle
#
# All four steps in the resolved column, repeated until recovery and loading change by less than $10^{-5}$ per cycle. First with
# the shortcut's step times; then for MOF-Mn with changed step times (heating 1300 s, cooling 900 s, adsorption 509 s,
# CHOSEN from a coarse scan; not an optimum), and with longer cooling and a shorter adsorption step (509 and 300 s) each alone.

# %%
print("                                       recovery  purity  kg/(m3 h)  MJ/kg   T end of cooling, K   cycles")
for key, (a, b) in M.HEAD.items():
    s = B[f"sc_{key}_r"], B[f"sc_{key}_Phi"], B[f"sc_{key}_Pr"], B[f"sc_{key}_e"]
    print(f"{NAME[key]} {a:.0f}/{b:.0f} K, shortcut               {s[0]:.3f}    {s[1]:.3f}   {s[2]:5.1f}     {s[3]:.2f}    {a:.0f}")
    for lab, d in (("resolved, isothermal uptake steps", B[f"iso_{key}"]), ("resolved", B[f"cyc_{key}"])):
        print(f"   {lab:<35} {d['r']:.3f}    {d['Phi']:.3f}   {d['Pr']:5.1f}     {d['e']:.2f}    {d['TL']:.1f}                {d['passes']}")
d = B["cyc_long"]
print(f"   {'MOF-Mn, resolved, changed step times':<35} {d['r']:.3f}    {d['Phi']:.3f}   {d['Pr']:5.1f}     {d['e']:.2f}    {d['TL']:.1f}                {d['passes']}")
_one = [("shortcut's own times", B["own_times"], B["cyc_Mn_r"], B["cyc_Mn_Pr"]),
        ("cooling only", B["cool_only_times"], B["cool_only_r"], B["cool_only_Pr"]),
        ("cooling only, longer", B["cool_long_times"], B["cool_long_r"], B["cool_long_Pr"]),
        ("adsorption only", B["ads_only_times"], B["ads_only_r"], B["ads_only_Pr"]),
        ("adsorption only, shorter", B["ads_short_times"], B["ads_short_r"], B["ads_short_Pr"]),
        ("both, heating unchanged", B["both_times"], B["both_r"], B["both_Pr"]),
        ("changed step times", B["long_times"], B["long_r"], B["long_Pr"])]
say("MOF-Mn at 326 and 387 K, resolved column:\n\n| step times | heating, s | cooling, s | adsorption, s | recovery | kg/(m³ h) |\n"
    "|---|---|---|---|---|---|\n" + "\n".join(f"| {n} | {t[0]:.0f} | {t[1]:.0f} | {t[2]:.0f} | {r:.3f} | {pr:.1f} |" for n, t, r, pr in _one))
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
for key, c in (("Mn", "C0"), ("Fe", "C1")):
    h = B[f"cyc_{key}"]["hist"]
    ax[0].plot(range(1, len(h) + 1), h, "o-", color=c, label=f"{NAME[key]}, resolved")
    ax[0].axhline(B[f"sc_{key}_r"], color=c, ls=":", label=f"{NAME[key]}, shortcut")
h = B["cyc_long"]["hist"]
ax[0].plot(range(1, len(h) + 1), h, "^-", color="C2", label="MOF-Mn, changed step times (started from the blue run)")
ax[0].set(xlabel="cycle", ylabel="CO$_2$ recovery", title="Approach to the cyclic steady state", ylim=(0, 1.55))
ax[0].legend(fontsize=8, loc="upper center")
for lab, r, p, c, mk in (("MOF-Mn, shortcut", B["sc_Mn_r"], B["sc_Mn_Pr"], "C0", "s"), ("MOF-Mn, resolved", B["cyc_Mn_r"], B["cyc_Mn_Pr"], "C0", "o"),
                         ("MOF-Mn, changed times", B["long_r"], B["long_Pr"], "C2", "^"), ("MOF-Fe, shortcut", B["sc_Fe_r"], B["sc_Fe_Pr"], "C1", "s"),
                         ("MOF-Fe, resolved", B["cyc_Fe_r"], B["cyc_Fe_Pr"], "C1", "o")):
    ax[1].plot(p, r, mk, color=c, ms=8)
    ax[1].annotate(lab, (p, r), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
ax[1].set(xlabel="productivity (kg CO$_2$/(m$^3$ h))", ylabel="CO$_2$ recovery", title="What the heat costs in the cycle", xlim=(20, 100), ylim=(0.1, 1.02))
fig.tight_layout()
plt.show()
say("At the shortcut's step times the recovery of MOF-Mn falls from <<sc_Mn_r:.2f>> to <<cyc_Mn_r:.2f>>. Longer cooling alone gives "
    "<<cool_only_r:.3f>> with <<c1:.0f>> s and <<cool_long_r:.3f>> with <<c2:.0f>> s, when the bed is cooled to <<cool_long_TL:.1f>> K; the "
    "adsorption step shortened to <<a1:.0f>> s alone gives <<ads_only_r:.3f>>, and both together <<both_r:.3f>>. Shortened to <<a2:.0f>> s it restores the "
    "recovery alone (<<ads_short_r:.3f>>), but at <<ads_short_Pr:.0f>> kg/(m³ h), with a heat demand of <<ads_short_e:.1f>> MJ/kg and a purity of <<ads_short_Phi:.3f>>, just below the 0.96 asked for at the choice of this operating point. The changed step times, with slightly shorter heating too, which by itself lowers the recovery, give <<long_r:.2f>> at "
    "a productivity of <<long_Pr:.0f>> instead of the shortcut's <<sc_Mn_Pr:.0f>> kg/(m³ h) and a heat demand of <<long_e:.2f>> instead of "
    "<<sc_Mn_e:.2f>> MJ/kg: **the recovery can be had back, but it costs productivity and heat.** For MOF-Fe the recovery at the shortcut's "
    "step times falls from <<sc_Fe_r:.2f>> to <<cyc_Fe_r:.2f>>; no other step times were tried. "
    "For context, the detailed model of Hefti et al. reaches a productivity of up to <<p8:.1f>> kg/(m³ h) with MOF-Mn in the DIGITISED points of Fig. 8, at step times "
    "that the paper does not print; the page does not reproduce that model.", p8=DATA["fig8"].productivity_kg_m3_h.max(),
    c1=B["cool_only_times"][1], c2=B["cool_long_times"][1],
    a1=B["ads_only_times"][2], a2=B["ads_short_times"][2])
say("**The one printed loading.** Hefti et al. give 1.90 mol/kg for MOF-Mn at the end of the adsorption step of their detailed model (p. 174), "
    "at step times the paper does not state. The shortcut's saturated bed at 326 K holds <<n0:.2f>> mol/kg, and the page's cycle with changed step "
    "times ends its adsorption step at <<long_n:.2f>>. The step times differ or are unknown, so this does not test the column.",
    n0=B["head_Mn"]["sc"]["n0"])

# %% [markdown]
# ### The shortcut against the printed figures
#
# The isotherms first: the mean heat of each material follows from its own isotherm (Hefti Eq. 11), and the paper prints both.

# %%
study("optima", "contours")
print("mean heat of adsorption, kJ/mol: printed, recomputed")
print("  " + "; ".join(f"{k} {M.MATERIALS[k].dH / 1e3:.1f}, {B['c1_heat_' + k]:.2f}" for k in M.MATERIALS))
print("optima of Fig. 7 on 1 K nodes      printed                computed")
for key in M.HEAD:
    for q, col, u in (("Pr", "max_productivity", "kg/(m3 h)"), ("e", "min_energy", "MJ/kg")):
        w = DATA["fig7"][(DATA["fig7"].material == NAME[key]) & (DATA["fig7"].quantity == col)].iloc[0]
        print(f"  {NAME[key]} {col:<17} {w.printed_label:5g} at ({w.T_ads_K:.0f}, {w.T_des_K:.0f})     {B[f'c3_{q}_{key}']:.3f} at "
              f"({B[f'c2_{q}_{key}_Tads']:.0f}, {B[f'c2_{q}_{key}_Tdes']:.0f})  {u}")
print("recovery contours of Fig. 6 (DIGITISED): T_ads read, computed, K")
for q in B["contours"]:
    print(f"  {q[0]} T_des {q[1]:.0f} K, recovery {q[2]:.2f}:  {q[3]:.2f}  {q[4]:.2f}  ({q[4] - q[3]:+.2f})")
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
T = np.linspace(300, 400, 300)
for key, c in (("Mn", "C0"), ("Fe", "C1")):
    m = C0.mat(key)
    ax[0].plot(T, m.n(0.12, T), c, label=f"{NAME[key]}, 0.12 bar")
    ax[0].plot(T, m.n(1.0, T), c + "--", label=f"{NAME[key]}, 1 bar")
ax[0].set(xlabel="temperature (K)", ylabel="loading (mol/kg)", title="Isobars of the printed isotherms")
ax[0].legend(fontsize=8)
for a, key in zip(ax[1:], M.HEAD):
    s = B["maps"][key]
    cs = a.contour(s["T_ads"], s["T_des"], s["r"], levels=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95], cmap="viridis")
    a.clabel(cs, fontsize=7)
    w = DATA["fig6"][DATA["fig6"].material == NAME[key]]
    a.plot(w.T_ads_K, w.T_des_K, "k.", label="Fig. 6 (DIGITISED)")
    w = DATA["fig7"][DATA["fig7"].material == NAME[key]]
    a.plot(w.T_ads_K, w.T_des_K, "r*", ms=9, label="Fig. 7, printed optima")
    a.set(xlabel="adsorption temperature (K)", ylabel="desorption temperature (K)", title=f"Shortcut recovery, {NAME[key]}")
    a.legend(fontsize=8, loc="lower right")
fig.tight_layout()
plt.show()
B["spec_nodes_Fe_070"] = int(np.sum((B["maps"]["Fe"]["Phi"] >= 0.96) & (B["maps"]["Fe"]["r"] >= 0.70)))
say("The four optima fall within <<c2_dev_max:.0f>> K of the printed nodes. **The productivity level is missed**: <<c3_Pr_Mn:.1f>> against the printed 91 (<<a:.0f>> %) and "
    "<<c3_Pr_Fe:.1f>> against 72 (<<b:.0f>> %); the smallest heat demand of MOF-Mn is <<c3_e_Mn:.2f>> against 2.4 MJ/kg, and of MOF-Fe <<c3_e_Fe:.2f>> against 2.6. None of these was "
    "tuned, and the cause is open. The two computed productivities stand in the ratio <<ratio:.2f>>, against 1.26 for the labels; the text "
    "(p. 169) calls that of MOF-Mn \"20% higher\". The contours of MOF-Mn at 410 K lie within <<m1:.2f>> K of the drawn ones, those of MOF-Fe at 410 K within "
    "<<m2:.2f>> K and at 390 K within <<m3:.2f>> K. On the 1 K nodes of the map the shortcut finds "
    "<<spec_nodes_Fe:d>> points of MOF-Fe with recovery 0.90 and purity 0.96 (highest recovery at that purity: <<spec_r_max_Fe:.2f>>).",
    a=100 * B["dPr"][0], b=100 * B["dPr"][1], ratio=B["c3_Pr_Mn"] / B["c3_Pr_Fe"],
    **{m: np.ceil(100 * B[q]) / 100 for m, q in (("m1", "c4_mn_max"), ("m2", "c4_fe_max"), ("m3", "c4_fe390_max"))})

# %% [markdown]
# ## Validation

# %%
study("ladder", "checks")
print("f with heat on N cells and 4 N time steps; reference: the BDF value extrapolated in N (check table)")
for key in M.HEAD:
    t = B["ladder"][key]
    print(f"  {NAME[key]}: " + ", ".join(f"{n}: {v:.5f}" for n, v in zip((15, 30, 60, 120), t["values"])) + f"; limit {t['limit']:.5f}; reference {t['ref']:.5f}")
    print("     order from three levels (self-convergence): " + ", ".join(f"{o:.2f}" for o in t["orders"])
          + "; order against the reference: " + ", ".join(f"{o:.2f}" for o in t["against"]))
_later, _all, _damp = (sum(q[i] for q in M.RUNS) for i in range(3))
assert _later == 0, "a time step was halved outside the first step of a pressurisation or adsorption step"
print(f"{len(M.RUNS)} column runs so far: {_later} halved time steps outside the first step of a pressurisation or adsorption step; "
      f"in those first steps (here {_all}); Newton restarts with damping (here {_damp})")
say("**Grid.** At 60 cells $f$ differs from the independent limit by <<c14_gap_Mn:.1e>> (MOF-Mn) and <<c14_gap_Fe:.1e>> (MOF-Fe). The two scheme parts are first order. For MOF-Mn both orders are close to 1; for MOF-Fe the changes between "
    "grids grow before they shrink, so its three-level order means nothing yet, and only the order against the reference approaches 1. No order is judged. The extrapolated limits lie "
    "<<c14_limit_gap_Mn:.1e>> and <<c14_limit_gap_Fe:.1e>> from the reference. The reference shares the upwind discretisation in space.")
say("**Isothermal limit.** With the bed held at $T_{ads}$ in the two feed steps, the resolved cycle returns the shortcut's recovery within <<c13_gap_max:.3f>> (MOF-Mn <<iso_Mn_r:.3f>> "
    "against <<sc_Mn_r:.3f>>, MOF-Fe <<iso_Fe_r:.3f>> against <<sc_Fe_r:.3f>>). **Front time.** The isothermal equilibrium front leaves the column within <<x:.1f>> % of the time of Joss Eq. 18.",
    x=np.ceil(1000 * B["front_max"]) / 10)
say("**Identity of the conservative form (tests the coding only).** At the cyclic state, recovery and 1 minus the outlet loss agree within $10^{-5}$ (here <<balance_max:.1e>>). "
    "**Jacobian.** `check_jacobian` finds a relative difference of at most <<jac_err:.1e>> over the three kinds of step.")

# %% [markdown]
# ### Claims and break table
#
# Each row injects one defect or one competing reading, or replaces a result by the one it is compared with ("reported for"). **All rules
# were set by a planning study with the values known**: they guard the statements against errors, they are not predictions.

# %%
V = dict(rtol=1e-4)
CH = "chosen"
for a, b in (("Mn", "326/387 K"), ("Fe", "305/351 K")):
    claims.bound(f"c4_{a.lower()}_max", B[f"c4_{a.lower()}_max"], max=0.2 if a == "Mn" else 0.7, basis=CH, note="K, DIGITISED contours at 410 K")
    claims.bound(f"c13_gap_{a}", B[f"c13_gap_{a}"], max=0.02, basis=CH, note="recovery, isothermal cycle against shortcut")
    claims.bound(f"c12_drop_{a}", B[f"c12_drop_{a}"], min=0.10, basis=CH, note="recovery lost at the shortcut's step times")
    claims.bound(f"c14_gap_{a}", B[f"c14_gap_{a}"], max=2e-3, basis=CH, note="f at 60 cells against the BDF limit")
    claims.bound(f"c7_share_{a}", B[f"c7_share_{a}"], min=0.9, basis=CH, note="share of heat in the shortfall")
    claims.bound(f"c8_gap_{a}", B[f"c8_gap_{a}"], min=0.0, max=6.0, basis=CH, note="K, step temperature minus highest temperature")
claims.bound("c1_max_dev", B["c1_max_dev"], max=1.5, basis=CH, note="kJ/mol, 7 mean heats against print")
claims.bound("c2_dev_max", B["c2_dev_max"], max=1.0, basis=CH, note="K, four optima, both coordinates, DIGITISED positions")
claims.bound("c3_Pr_dev", B["c3_Pr_dev"], max=0.10, basis=CH, note="two productivity labels")
claims.bound("c3_e_dev", B["c3_e_dev"], max=0.1, basis=CH, note="MJ/kg, two energy labels")
claims.bound("c5_f_iso_min", B["c5_f_iso_min"], min=0.99, basis=CH, note="isothermal f, printed uptake rate, 120 cells")
claims.bound("c6_gap_min", B["c6_gap_min"], min=0.03, basis=CH, note="isothermal f minus f, worst of 18 readings, both materials")
claims.bound("c6_order_min", B["c6_order_min"], min=0.2, basis=CH, note="f(MOF-Mn) minus f(MOF-Fe), worst reading")
claims.bound("c9_margin", B["margin_base"], min=35.0, max=60.0, basis=CH, note="K, for f = 0.80")
claims.bound("c10_min", B["c10_min"], min=0.0, basis="theory", note=f"H - f, the {B['c10_n']} nodes with H < 1 and T below T_F")
claims.bound("c11_max", B["c11_max"], max=0.05, basis=CH, note="slice estimate against column, six nodes")
claims.bound("c15_f334", B["c15_f334"], max=1.0, basis="theory", note="MOF-Mn 334/387 K, f = 1 is the shortcut")
claims.bound("c15_f345", B["c15_f345"], min=1.0, basis="theory", note="MOF-Mn 345/387 K, f = 1 is the shortcut")
claims.bound("rule_err", B["rule_err"], max=4.0, basis=CH, note="K, margin fit at dT* 28, 56, 112 K")
claims.bound("rule_group", B["rule_group"], max=5e-3, basis=CH, note="f, flow or length changed instead of U")
claims.bound("front_max", B["front_max"], max=0.01, basis=CH, note="front time against Eq. 18")
claims.bound("balance_max", B["balance_max"], max=1e-5, basis="identity", note="recovery + outlet loss = 1 at the cyclic state")
claims.bound("jac_err", B["jac_err"], max=1e-3, basis="tolerance", note="finite difference against assembled Jacobian")
claims.exact("spec_nodes_Fe", B["spec_nodes_Fe"], margin=0.90 - B["spec_r_max_Fe"], min_margin=0.01, note="nodes with recovery 0.90 at purity 0.96")
VALUES = ["f_Mn", "f_Fe", "f_iso_Mn", "f_iso_Fe", "f_iso_eq_Mn", "f_iso_eq_Fe", "f_heq_Mn", "f_heq_Fe", "T_max_Mn", "T_max_Fe", "lost_Mn", "lost_Fe",
          "var_local_Mn", "var_local_Fe", "var_wall_Mn", "var_wall_Fe", "var_U4_Mn", "var_U4_Fe", "read_min_Mn", "read_max_Mn", "read_min_Fe", "read_max_Fe",
          "t1_Mn", "t1_Fe", "lost1_Mn", "lost1_Fe", "t5_Mn", "t5_Fe", "map_f_min_Mn", "map_f_max_Mn", "map_f_min_Fe", "map_f_max_Fe",
          "margin_U2", "margin_Uhalf", "margin_dH2", "margin_local", "margin_combo", "top_f",
          "mat_f_Zn", "mat_f_A", "mat_f_B", "mat_f_Mg", "sc_Mn_r", "sc_Fe_r", "sc_Mn_Pr", "sc_Fe_Pr", "cyc_Mn_r", "cyc_Fe_r", "cyc_Mn_Pr", "cyc_Fe_Pr", "cyc_Mn_Phi",
          "long_r", "long_Pr", "long_Phi", "long_e", "sc_Mn_e", "long_Pr_drop", "cool_only_r", "cool_long_r", "ads_only_r", "ads_short_r", "ads_short_Pr", "ads_short_Phi", "ads_short_e",
          "f_iso_slow_Mn", "f_iso_slow_Fe", "f_slow_Mn", "f_slow_Fe", "both_r", "iso_loss", "c3_Pr_Mn", "c3_Pr_Fe", "c3_e_Mn", "c3_e_Fe", "spec_r_max_Fe"]
for name in VALUES:
    claims.value(name, float(B[name]), **V)
# the numbers written by hand in the opening paragraphs
for lit, name in (("88 %", "f_Mn"), ("50 %", "f_Fe"), ("less than 1 %", "iso_loss"), ("0.90", "sc_Mn_r"), ("0.77", "cyc_Mn_r"),
                  ("30 %", "long_Pr_drop"), ("80 %", "read_min_Mn"), ("96 %", "read_max_Mn"), ("45 %", "read_min_Fe"), ("59 %", "read_max_Fe"),
                  ("1.3", "t1_Mn"), ("2.7", "t1_Fe"), ("45", "c9_margin"), ("58", "long_Pr"), ("84", "sc_Mn_Pr"), ("71.4", "cyc_Mn_Pr"),
                  ("3.5", "long_e"), ("2.8", "sc_Mn_e"), ("36", "margin_combo"), ("55", "margin_local")):
    claims.says(lit if "." in lit or "%" in lit else lit + ".", name)

# %%
RE = lambda cfg, *only: (lambda: M.run(cfg, only, DATA))                      # noqa: E731
SW = lambda **kw: (lambda: {k: B[v] if isinstance(v, str) else v for k, v in kw.items()})   # noqa: E731
_P = lambda **kw: replace(C0, pr=replace(PR, **kw))                            # noqa: E731
ROWS = [
    ("mean heats with T0 = 300 K", RE(replace(C0, T0_heat=300.0), "heats")),
    ("bed at 1.1 bar", RE(_P(P=1.1), "optima", "contours")),
    ("shortcut with twice the heat transfer coefficient", RE(_P(U=2 * PR.U), "optima")),
    ("wall left out of the heat demand", lambda: M.run(_P(c_wall=0.0), ("optima",), DATA)
     | {"sc_Mn_e": M._sc(C0.mn, replace(PR, c_wall=0.0), *M.HEAD["Mn"])["e"]}),
    ("isotherm with T0 = 313.15 K", RE(replace(C0, mn=replace(M.MN, T0=313.15), fe=replace(M.FE, T0=313.15)), "contours")),
    ("MOF-Fe with b_L = 1.1e-8 instead of 1.0e-8 1/bar", RE(replace(C0, fe=replace(M.FE, bL=1.1e-8)), "contours")),
    ("isothermal rows with k = 0.005 1/s, 60 cells", RE(replace(C0, k_iso=0.005, N_iso=60), "isothermal")),
    ("slower rate 0.005 instead of 0.015 1/s", RE(replace(C0, k_slow=0.005), "slowrate")),
    ("4 times the heat transfer coefficient", RE(replace(_P(U=4 * PR.U), all_readings=False), "readings")),
    ("full run only: k = 0.002 (MOF-Mn), 0.0005 1/s (MOF-Fe)", RE(replace(C0, k_full=(0.002, 0.0005)), "heads")),
    ("heat of adsorption 1 % of the printed one", RE(replace(C0, mn=replace(M.MN, dH=581.0), fe=replace(M.FE, dH=546.0)), "heads")),
    ("gas heat convection left out", RE(replace(C0, gas_heat=False), "c14")),
    ("changed step times on 10 cells instead of 30", RE(replace(C0, N=10), "onechange")),
    ("U = 20 W/(m2 K)", RE(_P(U=20.0), "time")),
    ("coolant at T_ads in the adsorption step", RE(replace(C0, wall_at_ads=True), "nodes")),
    ("MOF-Mn at 334 K with 4 times the coefficient", lambda: {"c15_f334": M._ads(M.MN, replace(PR, U=4 * PR.U), 334.0, 387.0, C0.N)["f"]}),
    ("slice estimate without the CO2 supply", lambda: {"c11_max": M.study_nodes(replace(C0, supply=False), DATA)["c11_max"]}),
    ("wall term left out of the ceiling H", SW(c10_min="c10_min_nowall")),
    ("label swap: reference case reported for each changed input", SW(
        f_iso_eq_Mn="f_iso_Mn", f_iso_eq_Fe="f_iso_Fe", f_heq_Mn="f_Mn", f_heq_Fe="f_Fe",
        **{f"var_{q}_{k}": f"var_base_{k}" for q in ("local", "wall", "U4") for k in M.HEAD},
        **{f"mat_f_{k}": "f_Mn" for k in ("Zn", "A", "B", "Mg")},
        **{f"margin_{q}": "margin_base" for q in ("U2", "Uhalf", "dH2", "local", "combo")}, top_f="f_Mn")),
    ("margin with twice the heat transfer coefficient", SW(c9_margin="margin_U2")),
    ("margin proportional to dT*", SW(rule_err="rule_linear_err")),
    ("U left at its value when flow and length change", SW(rule_group="rule_group_one_side")),
    ("feed steps of the cycle held at T_ads", SW(c12_drop_Mn="c13_gap_Mn", c12_drop_Fe="c13_gap_Fe",
        **{f"cyc_{k}_{q}": f"iso_{k}_{q}" for k in M.HEAD for q in ("r", "Pr")}, cyc_Mn_Phi="iso_Mn_Phi")),
    ("real wall in the isothermal limit", SW(c13_gap_Mn="c12_drop_Mn", c13_gap_Fe="c12_drop_Fe")),
    ("label swap: the shortcut's step times reported for the changed ones", SW(long_r="cyc_Mn_r", long_Pr="cyc_Mn_Pr", long_Phi="cyc_Mn_Phi")),
    ("label swap: adsorption step of 509 s reported for that of 300 s", SW(
        ads_short_r="ads_only_r", ads_short_Pr="ads_only_Pr", ads_short_Phi="ads_only_Phi", ads_short_e="ads_only_e")),
    ("label swap: resolved and shortcut recovery exchanged", SW(sc_Mn_r="cyc_Mn_r", sc_Fe_r="cyc_Fe_r", sc_Mn_Pr="cyc_Mn_Pr", sc_Fe_Pr="cyc_Fe_Pr")),
    ("Eq. 18 without the factor 1/(1 - y_F)", lambda: {"front_max": max(abs(B["front_no_inert_Mn"]), abs(B["front_no_inert_Fe"]))}),
    ("feed of the pressurisation not counted", SW(balance_max="balance_no_press")),
    ("Jacobian with twice the time step", RE(replace(C0, jac_dt=2.0), "checks")),
    ("recovery specification 0.70 instead of 0.90", SW(spec_nodes_Fe="spec_nodes_Fe_070")),
]
claims.define_rows([r for r, _ in ROWS])
_t = time.time()
BREAK = []
for row, f in ROWS:
    R = f()
    R.setdefault("c9_margin", R.get("margin_base")) if "margin_base" in R else None
    for name in claims.metrics:
        if name in R:
            BREAK.append((row, name, float(R[name]), claims.breaks(row, name, float(R[name]))))
TIMES["break table"] = time.time() - _t

# %%
print(f"{'claim with a rule':<14} {'value':>10}   rule")
for name, c in claims.metrics.items():
    if c["kind"] == "bound":
        print(f"{name:<14} {c['value']:>10.4g}   " + " and ".join(f"{s} {c[k]:g}" for k, s in (("min", ">="), ("max", "<=")) if c.get(k) is not None)
              + f"   ({c.get('note')})")
print(f"\n{'defect or competing reading':<58} {'failed':>6}  examples (claim: value with the defect)")
for r_, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    hit.sort(key=lambda q: claims.metrics[q[0]]["kind"] != "bound")
    print(f"{r_:<58} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:4]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **A correction by the authors.** Joss et al. replaced the recovery map of their Fig. 4B, and one sentence on recovery, in a Correction
# (Ind. Eng. Chem. Res. 54, 12466, 2015): the denominator of Eq. 24 had been computed wrongly. The equation stands, and this
# page does not use that figure.
#
# **What the page does not claim.** That the shortcut is unusable: Joss et al. present it as an upper bound. That it overstates the uptake
# everywhere: close to the step $f$ is above 1. That the page reproduces the detailed model of either paper, or that anything
# here is tested by experiment. That mass transfer can be ignored at every uptake rate. That a margin of tens of kelvin is a property
# of a material. That MOF-Fe has no useful operating point. Anything about zeolite 13X. The confidence intervals of the isotherm
# constants (Hefti Table 4) are not propagated: the page tests the printed fit.

# %% [markdown]
# ## What pymrm adds
#
# The gain over the shortcut is a column in which composition, temperature, loading, **gas flow and pressure** are solved together. pymrm supplies
# the upwind flux and the divergence as one constant matrix, `NumJac` for the local blocks, `newton` with its
# damped restart, and the checks (`check_jacobian`, `observed_orders`, `find_roots`). The shortcut itself, the envelope for
# composite fronts, the slice estimate, the closure of the closed steps and the cycle loop are the page's own code. Both papers already used a detailed
# column model; the additions here are the separation of heat from mass transfer, the margin and the slice estimate.

# %% [markdown]
# ## Reuse

# %%
_below = [r for r in B["nodes"].values() if r["f"] < 1]
study("othersteps")
say("In this notebook the module `model` is imported as `M`.\n\n"
    "- **Screen with the shortcut, then estimate $f$ with `model.slice_estimate`** where the adsorption temperature is well below the step. It needs "
    "no column solve. At the printed inputs it lies within <<b:.2f>> of the column at the <<n:d>> nodes of the table above where $f$ is below 1. It "
    "does not follow $f$ above 1 (<<est_345:.2f>> against <<c15_f345:.2f>> for MOF-Mn at 345 K), and away from the printed inputs it can be too high: "
    "by 0.12 for MOF-Fe at 305 and 351 K with twice the heat transfer coefficient. It can also be too low: with half the coefficient the miss at the 16 nodes of the table ran from 0.10 too low (MOF-Fe at 311 and 351 K) to 0.06 too high (MOF-Mn at 302 and 410 K). These values were run outside the page. "
    "Before a decision run `model.adsorption`, which takes about a second.\n"
    "- **Size the step position**: for 80 % of the isothermal uptake the step temperature at the CO₂ pressure of the feed must lie about "
    "$45\\,\\mathrm{K}\\,(\\Delta T^{\\ast}/56\\,\\mathrm{K})^{0.6}$ above the coolant, for an isotherm like that of MOF-Mn and its printed mean heat. "
    "With the local heat of the isotherm MOF-Mn needs <<margin_local:.0f>> K, not <<margin_base:.0f>>; for that case solve `model.step_run(C0, margin, heat=\"isotherm\")[\"f\"]` for 0.80. Search between 15 and 80 K: below about 6 K $f$ also passes 0.80, because the isothermal uptake is small there. The formula was run at $\\Delta T^{\\ast}$ of 28, 56 and 112 K by changing $U$, flow and length, with adsorption at 305 K. "
    "With the isotherms of MOF-Fe and MOF-Zn moved in the same way, 80 % was not reached at the margins run, 10, 30, 40 and 75 K (highest <<fe_step_max:.2f>> and "
    "<<zn_step_max:.2f>>). For another feed composition `y` set `p = replace(C0.pr, y_F=y)` and "
    "solve `model.step_run(C0, margin, p)[\"f\"]` for 0.80; `p.dT_star(C0.mn)` gives $\\Delta T^{\\ast}$ for the fit. In that way the margin at 6 and 18 % CO₂ is "
    "<<m6:.0f>> and <<m18:.0f>> K, against <<r6:.0f>> and <<r18:.0f>> K from the fit. For another heat of adsorption `dH`, in J/mol, solve `model.step_run(C0, margin, mat=replace(C0.mn, dH=dH))[\"f\"]` for 0.80. `model.step_run` counts the margin from the coolant temperature to the step temperature at the CO₂ pressure of the feed; coolant and feed are those of the `Process` it is given. Adsorption stays at 305 K and desorption at 419 K.\n"
    "- **Do not take the shortcut's step times as an operating schedule** for a step isotherm: search the step times with `model.cycle` (raise `max_pass` when it reports that the cycle is not periodic), starting from the shortcut's, as Joss et al. propose (p. 3036). For MOF-Mn "
    "a shorter adsorption step raised the recovery more than longer cooling, and longer cooling alone did not restore it. A shorter adsorption step alone did (<<own:.0f>> to <<sht:.0f>> s), at <<ads_short_Pr:.0f>> kg/(m³ h) against the shortcut's <<sc_Mn_Pr:.0f>>, "
    "a purity of <<ads_short_Phi:.3f>> and a heat demand of <<ads_short_e:.1f>> MJ/kg; with all three step times changed the productivity was <<long_Pr:.0f>>.\n"
    "- **Another adsorbent:** make a `Material` with its constants (also its heat capacity `cp`; give any `dH` first and then `replace(mat, dH=mat.mean_heat())`) and a `Process` with its bed density `rho`, material density "
    "`rho_s` and uptake rate `k`, and call `shortcut`, `adsorption` and `cycle`. If its mean heat hides a large "
    "value at the step, run `adsorption` with `heat=\"isotherm\"`; `shortcut` and `cycle` take the constant `dH` of the `Material` only.\n"
    "- **Related pages:** `J1.5` (the linear driving force tested on one sphere, no column), `J1.21` (a column with heat balances held against measured temperatures), `J1.9` and `J1.13` (equilibrium theory of fronts), `J1.11` "
    "(isothermal pressure swing cycle).", b=np.ceil(100 * B["slice_below"]) / 100, n=len(_below), own=B["own_times"][2], sht=B["ads_short_times"][2],
    m6=B["feed"][0.06][0], r6=B["feed"][0.06][1], m18=B["feed"][0.18][0], r18=B["feed"][0.18][1])

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# title: "Pyrolysis of a dry wood chip (Park, Atreya and Baum 2010): the heat taken up by the escaping gas counts for the time, its pressure hardly for oil or time"
# description: "A model of a pyrolysing wood sphere solved with and without its pressure equation: what changes in oil yield and time, how the simple model checks this itself, and why the heat taken up by the escaping gas must stay when the time is wanted."
# categories: [sec:B, struct:S4, struct:S10, tier:T1, data:tier4]
# date: 2026-12-25
# ---
#
# # Pyrolysis of a dry wood chip (Park, Atreya and Baum 2010): the heat taken up by the escaping gas counts for the time, its pressure hardly for oil or time
#
# **Catalog ID:** `B3.14` · **Structures:** `S4`, `S10` · **Tier:** T1
#
# **To calculate the oil and the time of a dry wood chip that stays whole, you can leave out the pressure inside; for the time you cannot leave out the heat that the escaping gas takes up.** This holds in the model of Park, Atreya and Baum (2010) for a 25 mm sphere in a furnace of 688 to 879 K. If the gas simply leaves, the oil is at most 0.2 points (hundredths of the mass of the dry wood) higher than in the full model, and the time to 95 % of the final mass loss changes by less than 0.1 %. Without the heat of the gas, with the printed constants, that time is 5 to 15 % shorter and the oil at most 0.6 points higher. With much tighter char the pressure counts more, and the simple model can estimate this itself: at the end of the run it gave at most that estimate plus 0.1 point more oil than the full model, in every case tried with wood of 630 kg/m³ and cracking at the printed rate or faster. Moist wood and chips that split were not calculated.
#
# Pyrolysis is heating without oxygen: wood falls apart into *char* (the solid that stays), *gas*, and a vapour called *tar* that condenses to *oil* outside. On its way
# out through the hot char some tar breaks into gas and char, which is called *cracking*. The *permeability* says how easily gas flows through a porous solid. One *point* is one
# hundredth of the mass of the dry wood; the *conversion time*, or *time*, is that to 95 % of the final mass loss.
#
# **Known before.** Di Blasi's review (2008, pp. 72-74) already reports both halves. Constant pressure "does not affect significantly process predictions" for typical permeabilities, and
# the sensitivity to the biomass and char permeabilities is negligible. Convective transport does play "an important role on the conversion time": in shrinking-core models without
# convective heat transport across the char layer the process is faster, "up to maximum factors of about 20-40%". Park et al. write that "it is usually assumed that the gases that are generated simply leave the
# particle" (p. 483). Not in the pages read are the numbers in this model, the estimate that checks the shortcut, and which of the two permeabilities counts. The page agrees with the review at the printed permeabilities, and adds where that stops for the char: about ten times lower.
#
# **What the numbers stand on.** The changes of oil and time hold for furnaces of 638 to 879 K, the 5 to 15 % for the 25 mm sphere at 688 to 879 K. The estimate was tried for dry spheres of 10 to
# 100 mm at 688 to 879 K (25 mm also at 638 K), wood of 630 kg/m³ and 1 atm outside, with one to three times the printed cracking rates (ten and thirty times at 25 mm). It holds at the end of the run, not halfway.
# **Much tighter char** is where the pressure counts: with the second set of permeabilities (Corbetta et al., below; char 3.3 times tighter, wood 60 times looser) the simple model gives 0.43 points more oil than the full model at 879 K, with char ten times tighter than printed 1.05, against at most 0.2 with the printed values.
# Park et al. measured mass and temperature. **Oil, gas and pressure
# were not measured**, so every statement about them compares one model with another. Gas and solid have one temperature in this model; Di Blasi notes that structural failure and cracks may
# reduce the cooling by the gas because the two are then not in thermal equilibrium. That would make the heat effect smaller than the 5 to 15 %.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "B3.14-wood-chip-pyrolysis-pressure"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, NumJac, newton and the checks. numba (installed with
# pymrm) and scipy: the second route.
import contextlib
import io
import re
import time
import warnings

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}
TS = [f"{T:.0f}" for T in M.T_FURNACE]


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v``, else from the results ``R``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name] if name in v else R[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


def table(head, rows):
    """A Markdown table from a list of column heads and rows of strings."""
    lines = ["| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head)] + list(rows)]
    display(Markdown("\n".join(lines)))

# %% [markdown]
# ## Background
#
# Oil from wood is wanted as a fuel and a feedstock. A chip of a centimetre or more heats from the outside in, so heat conduction, the reactions, and the flow of tar and gas through the char act
# together. Park, Atreya and Baum pyrolysed dry spheres of 25.4 mm in a furnace at six temperatures, measured mass and temperatures, and built a model that explains the temperature peak
# in the centre by a wood-derived intermediate solid that turns into char and gives off heat.
#
# Their model also calculates the pressure inside. The abstract calls internal pressure generation "quite important because it controls the pyrolyzate mass transfer and thus affects both the heat transfer and the
# residence time of the pyrolysis gases for secondary decomposition" (p. 481); the paper shows no run without it. This page makes that run: with the printed permeabilities the oil changes by at most 0.2 points up to 879 K and by 0.51 at 1180 K, the hottest furnace they calculate (R2, R5). The authors have another use for the pressure, the splitting of the sphere, and
# their closing statement that pressure becomes more important in fast pyrolysis rests on it (p. 494). That use stays: the simple model still gives the pressure.

# %% [markdown]
# ## The published model
#
# A sphere without shrinkage; $r$ is the radius, $t$ time, $T$ the one temperature of solid and gas. Wood ($\rho_a$) reacts by three parallel first-order reactions to tar (t), gas (g) and an
# intermediate solid (is), which becomes char (c). Tar cracks to char (c2) and gas (g2). With $k_i = A_i e^{-E_i/RT}$ (Eqs. 2 to 6, p. 490):
#
# $$\frac{\partial\rho_a}{\partial t} = -(k_t+k_g+k_{is})\rho_a,\quad
# \frac{\partial\rho_{is}}{\partial t} = k_{is}\rho_a-k_c\rho_{is},\quad
# \frac{\partial\rho_c}{\partial t} = k_c\rho_{is}+k_{c2}\rho_t,$$
#
# $$\frac{\partial(\varepsilon\rho_t)}{\partial t}+\frac{1}{r^2}\frac{\partial(r^2V\rho_t)}{\partial r} = S_t = k_t\rho_a-(k_{c2}+k_{g2})\rho_t,\quad
# \frac{\partial(\varepsilon\rho_g)}{\partial t}+\frac{1}{r^2}\frac{\partial(r^2V\rho_g)}{\partial r} = S_g = k_g\rho_a+k_{g2}\rho_t.$$
#
# Porosity $\varepsilon = 1-0.6\,(\rho_a+\rho_{is}+\rho_c)/\rho_w$; conversion $\eta = 1-(\rho_a+\rho_{is})/\rho_w$; permeability $B=(1-\eta)B_w+\eta B_c$ (Eq. 8). Darcy's law
# $V=-(B/\mu)\,\partial P/\partial r$ and the ideal gas law $P = RT(\rho_t/M_t+\rho_g/M_g)$ give the **pressure equation** (Eq. 10, p. 491):
#
# $$\frac{\partial}{\partial t}\Big(\frac{\varepsilon P}{T}\Big)-\frac{1}{r^2}\frac{\partial}{\partial r}\Big(r^2\frac{BP}{\mu T}\frac{\partial P}{\partial r}\Big)
# = \frac{R}{M_t}S_t+\frac{R}{M_g}S_g.$$
#
# Heat (Eq. 11), with $Q$ the heat of the six reactions and the second term on the left **the heat taken up by the escaping gas**:
#
# $$\big(C_w(\rho_a+\rho_{is})+C_c\rho_c+\varepsilon C_{pt}\rho_t+\varepsilon C_{pg}\rho_g\big)\frac{\partial T}{\partial t}
# +(C_{pt}\rho_t+C_{pg}\rho_g)V\frac{\partial T}{\partial r}=\frac{1}{r^2}\frac{\partial}{\partial r}\Big(r^2\lambda\frac{\partial T}{\partial r}\Big)+Q.$$
#
# The conductivity adds wood, char, gas and radiation in the pores (Eq. 12). At the surface $\lambda\,\partial T/\partial r = h(T_g-T)+\sigma e_s(T_f^4-T^4)$ (Eq. 14).
#
# **The model without a pressure equation ("outflow model").** The assumption is the one that Park et al. call usual, the gas simply leaves. As equations: $P=P_0$, nothing is stored in the pores, and what is made flows out,
#
# $$\frac{1}{r^2}\frac{d(r^2N)}{dr}=\frac{S_t}{M_t}+\frac{S_g}{M_g},\qquad \frac{1}{r^2}\frac{d(r^2M_tNy)}{dr}=S_t,\qquad \rho_t = M_t\,y\,\frac{P_0}{RT},$$
#
# with $N$ the molar flow and $y$ the mole fraction of tar. Permeability and viscosity do not occur. The pressure follows **afterwards** from Darcy's law: $P(r)^2=P_0^2+2\mu R\int_r^{r_0}(TN/B)\,dr'$.
# Di Blasi (p. 74) writes that the quasi-steady assumption "is not applicable [165] for the gas-phase species owing to secondary reaction activity". The outflow model makes that assumption; R2 below prints what it costs here.
#
# | symbol | meaning | code (`model.py`) |
# |---|---|---|
# | $\rho_a,\rho_{is},\rho_c$ | wood, intermediate solid, char, kg/m³ of particle | state fields 1 to 3, over $\rho_w$ |
# | $y$, $P/P_0$ or $N$ | tar fraction; pressure (full) or flow (outflow) | state fields 4 and 5 |
# | $B_w$, $B_c$ | permeability of wood and char, m² | `B_w * perm_wood`, `B_c * perm_char` |
# | $\lambda, \varepsilon, \eta, B$ | Eqs. 12, 8 and below Eqs. 6 and 8 | `closures` |
# | $k_i$ | rate constants | `arrhenius` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed** (Tables 7, 8 and 10, pp. 487, 489, 490): every constant in the class `Wood`. **Fitted by the authors to these spheres:** $A_{is}$ (p. 490: "adjusted by experimental mass loss data from this work"), $A_c$ and $E_c$ (reaction 3 of their model-3, p. 490; p. 489 says of model-3 "Other kinetic parameters and $\Delta h$ are found by
# fitting with the experimental results"), the heats 80 and -300 kJ/kg ("determined by matching with the experiments", p. 491) and $h$ (p. 492). **Not fitted to these spheres, as far as the paper says:** the kinetic parameters of the primary and secondary tar decomposition reactions and $E_{is}$ (taken from their model-1, p. 490: "except for $A_{is}$"),
# and both permeabilities (Table 7).
#
# **Two places where the paper leaves a choice.**
#
# - *Conductivity.* The text says that the radial and tangential conductivities are equal (pp. 491-492, average 1.47 times the radial value). Table 7 lists the tangential value equal to that along the grain, which gives 1.96 times.
#   The lines that the authors draw follow the table (R1), so the page uses the table and repeats the message with the text's values.
# - *Cracking of tar* is printed with $\rho_t$, not $\varepsilon\rho_t$ (Eq. 5). The page uses it as printed; the other reading is in the table of readings.
#
# **Not printed, CHOSEN by the page:** the start at 310 K (every line of Fig. 13 that begins near time zero begins at 310 K); pores filled at the start with "gas" at $P_0$ (the paper names expanded air, p. 493); $P=P_0$ at the
# surface; every size other than 25.4 mm; every factor on a permeability or a rate; the definition of a point; and the thresholds of the verdicts. **The thresholds were set before this page was run, but after
# planning calculations had shown the values.**
#
# **Assumptions of the model:** one dimension, no shrinkage, no splitting, dry wood, no diffusion of the vapours, and reactions of the solid that do not depend on the pressure. "Hardly its pressure" is therefore a statement about transport:
# an effect of pressure on the reactions of the wood is outside this model. With constant heats of reaction Eq. 11 has no exact enthalpy balance; the page claims none.
#
# *Printing slips that do not change a result:* Eq. 11 prints $\partial T/\partial r$ where $\partial/\partial r$ is meant; Eq. 14 has no conductivity on the left; in Table 7 the second block of $\lambda_w$ (0.071, 0.105, 0.105) can only be the char.

# %%
W = M.Wood()
print(f"sphere {W.d * 1e3:g} mm, furnace {W.Tf:g} K, gas {W.Tg:g} K, start {W.T0:g} K (CHOSEN), h {W.h:g} W/(m2 K)")
print(f"conductivity wood, char: table {W.lam_w:.4f}, {W.lam_c:.4f}; text {M.LAMBDA_TEXT[0]:.4f}, {M.LAMBDA_TEXT[1]:.4f} W/(m K)")
print(f"permeability wood {W.B_w:g}, char {W.B_c:g} m2; viscosity {W.mu:g} Pa s; outside pressure {W.P0:g} Pa")

# %% [markdown]
# ## The data
#
# All from the vector drawings of the paper, digitised (tier 4), each with a provenance sidecar. **Measured:** mass (Fig. 2), centre and surface temperature (Fig. 3), and the times at which samples split (symbols of Fig. 16).
# **Lines of the authors' model, not measurements:** Figs. 11, 12, 13, 15, 16, 17 and 18. Not used: the middle temperatures of Figs. 4 and 14 (the second is a raster image). The two sets of check values were computed by two independent codes, not by the page.

# %%
FILES = dict(fig2="fig2-mass-measured", fig3="fig3-centre-measured", fig3s="fig3-surface-measured", splits="fig16-splits-observed",
             fig11="fig11-mass-model", fig12="fig12-products-model", fig13="fig13-centre-model", fig15="fig15-heat-centre-model",
             fig16="fig16-pressure-model", fig17Y="fig17-638K-mass-model", fig17P="fig17-638K-pressure-dashes",
             fig18Y="fig18-879K-mass-model", fig18P="fig18-879K-pressure-dashes")
D = {k: load_data(f"park2010-{v}.csv", page=PAGE) for k, v in FILES.items()}
print(cite_data(load_meta("park2010-fig2-mass-measured.csv", page=PAGE)))
print({f"{k}": len(v) for k, v in D.items()}, "points")

# %% [markdown]
# ## PyMRM implementation
#
# The first route, `Sphere`, is pymrm. Six fields on a sphere, several furnace temperatures side by side, shape `(n, cases, 6)`; one Newton system per implicit step.
#
# - `construct_div(..., nu=2)`: the divergence on a sphere. `construct_grad` with symmetry at $r=0$ ($\partial c/\partial r=0$) and a given surface value at $r=r_0$ (outward normal, $c = c_s$), passed as an external
#   vector through `shapes_d`, because the surface temperature solves the nonlinear Eq. 14 at every evaluation.
# - The Darcy flow is written with the gradient of $P^2$, $N=-B/(2\mu RT)\,\partial P^2/\partial r$, on **harmonic** face means of $B$; the same mean for $\lambda$. Tar is taken from the upstream shell (first order).
# - `NumJac` with `axes_blocks=[-1]` and `axes_diagonals=[0]`: the balances read the neighbouring shells through the flow. All unknowns are scaled to order one.
# - pymrm has no time stepper; the variable-step BDF2 is page code. Outflows are summed by the same BDF formula, so the mass closes to the Newton tolerance.
# - $n=60$ equal shells and a step tolerance of 0.001; 30, 60 and 120 shells with 0.0003 for the ladder.
#
# The second route, `march`, is a method of lines with second-order upwind gas in numba, integrated by LSODA of scipy. It shares the equations and the uniform shells with the first, not the time integration, the upwinding, the surface gradient
# or the Jacobian. It takes a fraction of a second per run and makes the scans and the break table; for scans in size the costs are extrapolated from 40 and 80 shells.

# %%
_t = time.time()
D["pymrm"] = M.base_runs(M.Setup(), "pymrm")
FULL, OUT, COUNTS = D["pymrm"]
TIMES["pymrm, two models at six furnace temperatures"] = time.time() - _t
print("steps, rejected steps, failed Newton solves (each repeated with a smaller step):", COUNTS)
R = {}
for name in M.STUDIES:
    _t = time.time()
    R.update(M.run(M.Setup(), (name,), D, D["pymrm"]))
    TIMES[name] = time.time() - _t
_t = time.time()
CHECKS = {}
with contextlib.redirect_stdout(io.StringIO()):
    CHECKS["check_values.csv"] = assert_check_values(M.check_rows(R, D["pymrm"]), page=PAGE)
    CHECKS["check_values_extra.csv"] = assert_check_values(M.check_rows_extra(R), "check_values_extra.csv", page=PAGE)
for f, dev in CHECKS.items():
    tab = load_data(f, page=PAGE)
    worst = max(abs(dev[n]) / r for n, r in zip(tab.name, tab.rtol))
    print(f"{f}: {len(dev)} of {len(tab)} rows reproduced within their rtol (here worst |deviation|/rtol {worst:.2f})")
assert R["line_Y_max"] < 0.01 and 0.9 <= R["order_oil"] <= 1.1 and R["route_cost_gap"] < 0.05, "stop rule"
assert R["refit2_dt95_688"] > 0 > R["refit2_dt95_879"] and min(R[f"no_gas_heat_doil_{t}"] for t in TS) > 0, "signs of the text of R3"
assert R["left_max"] < M.WOOD_LEFT, "wood left at the end of a case of the estimate"

# %% [markdown]
# **What the check rows can show.** The rows `full_*`, `simple_*`, `dtar_points_<K>` and `dt95_percent_<K>` at the six furnace temperatures come from the pymrm route and are met by an independent scheme (LSODA, second order, another
# code). The scans over permeability, size and left-out terms come from the page's second route; the scheme behind their check rows is of the same kind (shells, LSODA) in other code, so those rows mainly guard the transcription. The second table was made with a third, first-order code.

# %% [markdown]
# ## Results
#
# ### R1. The printed model redraws the authors' lines, with the conductivities of the table

# %%
_t = time.time()
READ = M.readings(D)
TIMES["readings"] = time.time() - _t
table(["reading", "mass, rms (Fig. 11)", "centre T, K (Fig. 13)", "centre P/P0 (Fig. 16)", "products (Fig. 12)", "oil without pressure, points", "time without pressure, %",
       "time without gas heat, %", "oil: change minus estimate, points"],
      [[k, f"{v['Y']:.4f}", f"{v['T']:.2f}", f"{v['P']:.4f}", f"{v['products']:.4f}", f"{v['oil']:.2f}", f"{v['t95']:.3f}",
        "left out" if k.startswith("no heat") else f"{v['heat'][0]:.1f} to {v['heat'][1]:.1f}", f"{v['excess']:.2f}"] for k, v in READ.items()])
say("**Model against model.** The first four columns give the largest distance to the authors' own lines over the six furnace temperatures. As printed and with Table 7 the mass agrees to <<line_Y_max:.4f>>, the centre "
    "temperature to <<line_T_max:.2f>> K and the pressure to <<line_P_max:.4f>>; Fig. 12 is met to <<line_products_max:.4f>>. (The table is made with the second route; these numbers are from pymrm.) The conductivities that the text describes give <<x:.1f>> K. With them conversion takes "
    "<<text_lambda_least:.1f>> to <<z:.1f>> % longer. Figs. 11, 13 and 16 do not separate the two readings of the cracking term; Fig. 12 does.\n\n"
    "The last four columns repeat the message for each reading: the largest change of oil and time without the pressure equation, the range of the time without the gas heat (688 to 879 K), and by how much the change of oil "
    "exceeds the estimate of R4 (largest over the six furnaces and a case with char ten times tighter at 831 K). None of these readings changes the message.",
    x=READ["conductivities of the text"]["T"], z=max(R[f"text_lambda_dt95_{t}"] for t in TS))
say("**The same runs in other figures.** Figs. 17 and 18 draw mass and pressure again at 638 and 879 K: rms distance <<repeat_Y_max:.4f>> in mass or less, and <<repeat_P_max:.4f>> P0 or less for the dashes of the centre and middle pressures, "
    "each taken to the nearer of the two lines. The peak of heat generation at the centre (Fig. 15) comes within <<heat_dt_max:.1f>> s of the drawn one at 688 to 879 K.")

# %% [markdown]
# **Against the measurements** (Figs. 2 and 3, the same runs):

# %%
table(["furnace, K", "mass, rms", "centre temperature, K", "surface temperature, K"],
      [[t, f"{R['measured_Y_' + t]:.3f}", f"{R['measured_T_' + t]:.1f}", f"{R['measured_Ts_' + t]:.1f}"] for t in TS])
say("From 688 K up the mass is within <<measured_Y_max:.3f>> (rms) of the measured curves; at 638 K it is <<measured_Y_638:.3f>>. The authors say the same: \"a good agreement is seen except for the 638 K case\" (p. 493). "
    "The temperature columns are distances in the plane of time (over 1200 s) and temperature (over 600 K). The page therefore takes 638 K as an example of the model, not of wood.")

# %% [markdown]
# ### R2. Leaving the pressure equation out

# %%
table(["furnace, K", "time, s", "oil, points", "highest P/P0 in the centre", "the same, calculated afterwards", "change of oil, points", "of which pressure", "of which gas in the pores", "estimate of R4", "change of time, %"],
      [[t, f"{FULL[T]['t95']:.1f}", f"{100 * FULL[T]['oil']:.2f}", f"{R['Pmax_' + t]:.3f}", f"{R['Pafter_' + t]:.3f}", f"{R['cost_oil_' + t]:+.3f}", f"{R['pressure_alone_' + t]:.3f}",
        f"{R['storage_alone_' + t]:.3f}", f"{R['estimate_' + t]:.3f}", f"{R['cost_t95_' + t]:+.3f}"] for T, t in zip(M.T_FURNACE, TS)])
say("In the full model the pressure in the centre reaches <<Pmax_638:.2f>> to <<Pmax_879:.2f>> times the outside pressure. Without the pressure equation the oil rises by <<cost_oil_638:.3f>> to <<cost_oil_879:.3f>> points, the time changes "
    "by at most <<cost_t95_max:.3f>> % and the highest centre temperature by at most <<cost_Tmax_max:.2f>> K. The highest pressure calculated afterwards is right to <<after_gap_max:.4f>> P0. Early in the run the calculated pressure is too low, by up to <<after_history_gap:.3f>> P0; a possible reason is the gas that the pores held at the start, which expands as the wood heats and which the outflow model does not have. Park et al. (p. 493) write that early on the particle develops a small internal pressure \"to push the gases out that are already available because the solid has lost very little mass at this time\".\n\n"
    "**Why.** All gas that is made must leave. The reactions set how much flows; a tighter solid raises the pressure, not the flow. In this model the pressure can act on the oil through the density of the vapour, and so through "
    "cracking (Park et al., p. 483, name that route: cracking \"would otherwise be promoted by high pressure\"). The page removes it: with cracking switched off, a hundred times smaller permeability moves the oil by at most "
    "<<no_crack_all:.4f>> points at 688, 831 and 879 K; with cracking on by <<a:.2f>>, <<b:.2f>> and <<c:.2f>> points.\n\n"
    "**The quasi-steady gas.** Di Blasi (p. 74) calls that assumption \"not applicable\" for the gas species because of secondary reactions. In this model it costs <<s0:.2f>> to <<s1:.2f>> points of oil, the column \"gas in the pores\". "
    "That is most of the change at 638 K and less than half at 879 K, and it stays near <<size_oil_688_1:.2f>> points for a sphere of 1 mm at 688 K, where the pressure reaches only <<size_P_688_1:.2f>> P0. "
    "A possible reason is the tar vapour left in the pores at the end, which this model, without diffusion, does not let out. With cracking switched off (688 K) the difference is <<slow_cost:.2f>> points, and the full model then still holds <<slow_pore:.2f>> points of tar vapour in its pores.",
    a=R["perm_both_0p01_688"] - R["cost_oil_688"], b=R["perm_both_0p01_831"] - R["cost_oil_831"], c=R["perm_both_0p01_879"] - R["cost_oil_879"],
    s0=min(R[f"storage_alone_{t}"] for t in TS), s1=max(R[f"storage_alone_{t}"] for t in TS))

# %%
fig, ax = plt.subplots(2, 2, figsize=(10.5, 7), sharex="col")
for j, T in enumerate((688.0, 831.0)):
    for i, (key, name, col, lab) in enumerate((("Tc", "fig3", "T_K", "centre temperature, K"), ("Y", "fig2", "Y", "solid left, fraction of the dry wood"))):
        q = D[name][D[name].series == T]
        ax[i, j].plot(q.t_s, q[col], ".", ms=3, color="0.55", label="measured (Park et al.), digitised")
        ax[i, j].plot(FULL[T]["t"], FULL[T][key], "-", lw=3, color="#7fb3d5", label="full model")
        ax[i, j].plot(OUT[T]["t"], OUT[T][key], "--", lw=1.3, color="#b03a2e", label="without the pressure equation")
        ax[i, j].set(ylabel=lab, xlim=(0, 1.9 * FULL[T]["t95"]))
    ax[0, j].set_title(f"furnace {T:g} K")
    ax[1, j].set_xlabel("time, s")
ax[0, 0].legend(fontsize=8, loc="lower right")
fig.suptitle("The two models draw the same line")
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R3. What does count
#
# One thing is left out of (or changed in) the full model at a time. The bars differ in kind: four are removals, the last is a change to the other printed conductivity, about a quarter lower for wood.

# %%
ITEMS = [("pressure equation and gas in the pores", "cost_t95_", "cost_oil_"), ("cracking of tar", "no_cracking_dt95_", "no_cracking_doil_"),
         ("heat taken up by the gas", "no_gas_heat_dt95_", "no_gas_heat_doil_"), ("heats of reaction", "no_reaction_heat_dt95_", "no_reaction_heat_doil_"),
         ("conductivity of the text for the table", "text_lambda_dt95_", "text_lambda_doil_")]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
for i, (T, c) in enumerate((("688", "#aed6f1"), ("831", "#3498db"), ("879", "#1b4f72"))):
    for a, k in zip(ax, (1, 2)):
        v = [R[it[k] + T] for it in ITEMS]
        b = a.barh(np.arange(5) + (i - 1) * 0.26, v, 0.25, color=c, label=f"furnace {T} K")
        a.bar_label(b, fmt="%.2f", fontsize=7, padding=2)
ax[0].set(xlabel="change of the time, %", yticks=np.arange(5), yticklabels=[it[0] for it in ITEMS], xlim=(-20, 20))
ax[1].set(xlabel="change of the oil, points", xlim=(-2.8, 7))
ax[0].invert_yaxis()
ax[1].legend(fontsize=8)
fig.suptitle("Left out or changed, one at a time (25.4 mm): the pressure equation hardly moves either, the heat of the gas moves the time")
fig.tight_layout()
plt.show()
table(["change of the time, %"] + [t + " K" for t in TS], [[it[0]] + [f"{R[it[1] + t]:+.2f}" for t in TS] for it in ITEMS])
say("Without the heat that the gas takes up on its way out, with the printed constants, the time is <<x:.1f>> % (688 K) to <<y:.1f>> % (879 K) shorter; at 638 K <<z:.1f>> %. The oil depends on this heat less than the time does: without it the oil rises by <<o1:.2f>> to <<o2:.2f>> points over the six furnaces, at 783 K "
    "by <<no_gas_heat_doil_783:.2f>> against <<cost_oil_783:.2f>> for the pressure. Di Blasi's review gives the direction and \"maximum factors of about 20-40%\" for simpler models.\n\n"
    "**Was this heat hidden in the fitted constants?** Park et al. fitted the two heats of reaction with the gas heat in the model. So the page refits both heats to the measured mass and centre temperature (Figs. 2 and 3, 688 to 879 K), "
    "with and without the gas heat. The score adds the squares of (rms mass/0.02) and (temperature distance/7 K), both CHOSEN. Without the gas heat the best score is <<refit2_without:.1f>>, with it <<refit2_with:.1f>>. "
    "With the heat transfer coefficient and the conductivity free as well: <<refit4_without:.1f>> against <<refit4_with:.1f>>. After the refit of the two heats the time is still <<refit2_dt95_688:+.1f>> % off at 688 K and <<refit2_dt95_879:+.1f>> % at 879 K, "
    "compared with the refit that keeps the gas heat. The refit uses the outflow model on 25 shells, and at 688 K the sign turns: the time is then longer without the gas heat. At 879 K the two heats take over part of it; at 688 K they do more than that, and the error changes sign. $A_{is}$, $A_c$ and $E_c$, which the authors fitted too, were not refitted here.",
    x=-R["no_gas_heat_dt95_688"], y=-R["no_gas_heat_dt95_879"], z=-R["no_gas_heat_dt95_638"],
    o1=min(R[f"no_gas_heat_doil_{t}"] for t in TS), o2=max(R[f"no_gas_heat_doil_{t}"] for t in TS))

# %% [markdown]
# ### R4. How the simple model checks itself
#
# The full model gives less oil than the simple one because tar at a higher pressure is denser and cracks faster. The outflow model has all that is needed to weigh this. It gives the flow $N$, the temperature, the tar density $\rho_t$ at $P_0$, and afterwards the pressure $P$. The estimate, over the
# volume $\mathcal V$ of the sphere and the time, with $m_0$ the mass of the dry wood:
#
# $$D = \frac{1}{m_0}\int\!\!\int\Big(\frac{P}{P_0}-1\Big)\,(k_{c2}+k_{g2})\,\rho_t\;S\;d\mathcal V\,dt .$$
#
# $S(r,t)$ is the share of the tar at $r$ that leaves the sphere uncracked in the outflow model: tar that would crack further out anyway is not taken away by the pressure.
#
# *Why this is an upper bound for the pressure.* At a given flow $N$ and temperature the share of the tar that cracks per unit length is $q=(k_{c2}+k_{g2})P/(RTN)$, so it is proportional to $P$. Tar made at $r$ reaches the surface with the probability $\exp(-\int_r^{r_0}q\,dr')$. Raising $P_0$ to $P$ lowers that by
# a factor $e^{-x}$ with $x=\int_r^{r_0}q_0\,(P/P_0-1)\,dr'$, and $1-e^{-x}\le x$. Summed over all the tar that is made, the terms $x$ give $D$. This holds at unchanged flow, temperature and quasi-steady gas. In the full model cracking also makes extra gas and a little heat; that $D$ stayed on the safe side there was seen in the cases tried, not proved.
#
# $D$ leaves out the tar vapour that is stored in the pores, part of which stays behind when the flow stops. That is what the 0.1 point on top is for.

# %%
CASES_ = {M.case_name(*c): c for c in M.ESTIMATE_CASES}
table(["size, mm", "furnace, K", "cracking x", "wood x", "char x", "centre P/P0", "the same, afterwards", "more oil than the full model, points", "estimate, points", "that minus the estimate"],
      [[f"{v:g}" for v in c] + [f"{R[f'{k}_{n}']:.2f}" for k in ("P", "after")] + [f"{R[f'{k}_{n}']:.2f}" for k in ("cost", "estimate")]
       + [f"{R['cost_' + n] - R['estimate_' + n]:+.2f}"] for n, c in CASES_.items()])
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3))
for x, m, c in ((1, "o", "#1b4f72"), (3, "s", "#3498db"), (10, "^", "#ca6f1e"), (30, "D", "#b03a2e")):
    q = [n for n, v in CASES_.items() if v[2] == x]
    ax[0].plot([R["estimate_" + n] for n in q], [R["cost_" + n] for n in q], m, color=c, ms=6, mfc="none", label=f"cracking x {x}")
    ax[1].plot([R["P_" + n] for n in q], [R["cost_" + n] for n in q], m, color=c, ms=6, mfc="none")
g = np.geomspace(0.008, 5, 100)
ax[0].plot(g, g + 0.1, "-", color="0.3", lw=1.3, label="estimate + 0.1 point")
ax[0].plot(g, g, ":", color="0.5", lw=1.2, label="estimate")
ax[0].set(xscale="log", yscale="log", xlabel="estimate from the outflow model, points", ylabel="more oil than in the full model, points", title="In the cases tried the extra oil stays below the estimate + 0.1 point")
ax[0].legend(fontsize=8, loc="lower right")
_pair = [M.case_name(50.8, 879.0, 3.0, a, b) for a, b in M.Setup().pair]
ax[1].plot([R["P_" + n] for n in _pair], [R["cost_" + n] for n in _pair], "o", ms=15, mfc="none", mec="k", ls="none", label="two chips of 50.8 mm at 879 K,\ncracking x 3")
ax[1].set(yscale="log", xlabel="highest centre pressure, P/P0", ylabel="more oil than in the full model, points", title="The pressure alone does not tell")
ax[1].legend(fontsize=8, loc="lower right")
fig.tight_layout()
plt.show()
say("**In the cases tried the extra oil of the simple model stays below the estimate plus 0.1 point.** Over these <<n:d>> cases the simple model gives at most the estimate plus <<excess_max:.3f>> points more oil than the full model, at the end of the run with all wood gone. The threshold of 0.1 point was CHOSEN after planning runs had shown such values. The estimate can be too large: where the simple model gives more than half a point more oil than the full model it is, in these cases, "
    "up to <<ratio_any:.2f>> times that extra oil (for pressures below 2.5 P0 the bound is 1.5, CHOSEN in the same way); for a large hot sphere with tight char it can be more (<<ratio_big:.1f>> times at 100 mm, 879 K, three times the cracking and char 0.03 times as permeable). "
    "Costs and estimates are extrapolated from 40 and 80 shells; the time integration leaves about 0.0003 points of noise in a cost. The estimate says nothing about the time; over these cases leaving the pressure out changed the time by at most <<estimate_dt_max:.2f>> %.\n\n"
    "**Wait for the end.** While more than 0.1 % of the wood is left, the simple model is ahead of the full model by up to <<excess_early:.2f>> points more than the estimate, and in the time after that still by up to <<excess_late:.2f>>: the vapour in the pores of the full model has yet to leave. So compare final yields only.\n\n"
    "**No limit on the pressure alone.** Two chips of 50.8 mm at 879 K with three times the printed cracking both reach <<P2:.2f>> P0. One has the printed wood and char 0.34 times as permeable and the simple model gives <<c1:.2f>> points more oil than the full model; the other has wood 60 times as permeable, char 0.18 times, and gives <<c2:.2f>>. "
    "The estimate sees the difference: <<e1:.2f>> and <<e2:.2f>> points.\n\n"
    "**Lighter wood** has less mass for the same pore volume, so the vapour that stays behind weighs more per kilogram of wood: at 400 kg/m³ (25.4 mm, 831 K, porosity 0.4 and all else as printed) the excess over the estimate is <<light_excess:.3f>> points, just over the 0.1.\n\n"
    "**Slower cracking** leaves more tar in the pores: with cracking switched off (25.4 mm, 688 K) the simple model gives <<slow_cost:.2f>> points more oil than the full model and the estimate is <<slow_estimate:.2f>>.\n\n"
    "**Other outside pressures.** At 3 atm (25.4 mm, 831 K) the simple model gives <<outside_excess:.2f>> points more oil than the full model plus the estimate: the 0.1 point does not hold there, and the function warns.",
    n=len(CASES_), P2=R["P_" + _pair[0]], c1=R["cost_" + _pair[0]], c2=R["cost_" + _pair[1]], e1=R["estimate_" + _pair[0]], e2=R["estimate_" + _pair[1]])

# %% [markdown]
# **Wood and char apart** (25.4 mm, printed cracking):

# %%
PERM = [("as printed", "cost_oil_", "Pmax_", "Pafter_"), ("wood x 0.1", "perm_wood_0p1_", "perm_wood_0p1_P_", "perm_wood_0p1_after_"), ("wood x 0.01", "perm_wood_", "perm_wood_P_", "perm_wood_after_"),
        ("char x 0.1", "perm_char_", "perm_char_P_", "perm_char_after_"), ("both x 0.1", "perm_both_0p1_", "perm_both_0p1_P_", "perm_both_0p1_after_"),
        ("char as tight as wood", "perm_char_as_wood_", "perm_char_as_wood_P_", "perm_char_as_wood_after_"), ("both 3e-14 m² (Corbetta et al.)", "perm_corbetta_", "perm_corbetta_P_", "perm_corbetta_after_")]
table(["permeability"] + [f"{h}, {T:.0f} K" for h in ("points of oil", "estimate", "P/P0", "P/P0 afterwards") for T in M.SHORT],
      [[p[0]] + [f"{R[k + f'{T:.0f}']:.3f}" for k in (p[1], "estimate_" if p[1] == "cost_oil_" else p[1] + "estimate_", p[2], p[3]) for T in M.SHORT] for p in PERM])
say("**It is the char.** Wood a hundred times tighter changes the excess oil by at most <<perm_wood_change_all:.4f>> points; char ten times tighter changes it by <<perm_char_change_all:.2f>> to <<m:.2f>> points. Di Blasi's review calls the sensitivity to the biomass and char "
    "permeabilities negligible; at the printed values the page finds the same, and for the char that stops at about ten times lower. The second set of permeabilities is that of one of the models in the Supporting Information of Corbetta et al. (2014).\n\n"
    "**The pressure afterwards needs one more condition.** It agrees with the full model to <<n:.2f>> % when both permeabilities or only that of the wood are ten times lower. With the wood a hundred times tighter it is too low (<<u:.2f>> against <<v:.2f>> P0 at 879 K); a possible reason is the "
    "expanding gas that the pores held at the start, which the outflow model does not have. The oil and the estimate are still right there; a possible reason is that this gas sits in wood too cold to crack tar. So trust it for wood down to a tenth of the printed value.",
    m=max(R[f"perm_char_change_{T:.0f}"] for T in M.SHORT), n=100 * R["after_tight_all"], u=R["perm_wood_after_879"], v=R["perm_wood_P_879"])

# %% [markdown]
# ### R5. Other sizes, and hotter furnaces

# %%
table(["size, mm"] + [f"{h}, {T} K" for h in ("points of oil", "time, %") for T in (688, 736, 831, 879)],
      [[f"{d:g}"] + [f"{R.get(f'size_{k}_{T}_{d:g}', np.nan):{f}}".replace("nan", "not run") for k, f in (("oil", ".2f"), ("t95", ".3f")) for T in (688, 736, 831, 879)] for d in M.SIZES])
say("With the printed permeabilities the change stays below <<size_oil_max:.2f>> points and <<size_t95_max:.2f>> % of the time from 1 to 100 mm. At 879 K it is smaller again at 200 mm than at 100 mm; no larger size was tried.\n\n"
    "**Above the measured range.** Fig. 16 also draws 980, 1080 and 1180 K, without the gas temperatures. With gas 60 K below the furnace (CHOSEN) the peak pressures are <<hot_P_980:.2f>>, <<hot_P_1080:.2f>> and <<hot_P_1180:.2f>> P0 (drawn: <<hot_drawn_980:.2f>>, <<hot_drawn_1080:.2f>>, "
    "<<hot_drawn_1180:.2f>>), and leaving the pressure out costs <<hot_oil_980:.2f>>, <<hot_oil_1080:.2f>> and <<hot_oil_1180:.2f>> points. That is more than the 0.2 points of the opening, which holds up to 879 K.")

# %% [markdown]
# ### R6. The pressure is still wanted for splitting

# %%
fig, ax = plt.subplots(figsize=(7, 4))
for T, c in zip(M.T_FURNACE, plt.cm.viridis(np.linspace(0, 0.85, 6))):
    q = D["fig16"][D["fig16"].series == T]
    ax.plot(OUT[T]["t"], OUT[T]["Pc"], "-", color=c, lw=1.4, label=f"{T:g} K")
    ax.plot(q.t_s[::4], q.P_over_P0[::4], ".", color=c, ms=4)
S = D["splits"]
ax.plot(S.t_s, S.P_over_P0, "kD", mfc="none", ms=7, label="split observed")
ax.set(xlabel="time, s", ylabel="centre pressure, P/P0", xlim=(0, 1000), title="Pressure afterwards from the outflow model (lines) and\nthe authors' lines of Fig. 16 (dots), 25.4 mm")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
say("Park et al. use the pressure to discuss why spheres split. In the measured curves the splits at 736, 783 and 831 K (first symbol) come when <<split_share_736:.3f>>, <<split_share_783:.3f>> and <<split_share_831:.3f>> of the final mass loss is over (at 783 and 831 K the drawn curves end near the split, so this is the share of the last drawn "
    "point); at 879 K the share is <<split_share_879:.3f>>. The authors conclude the same: in the middle range the split is governed by weakened structure, at 879 K it coincided with the pressure peak in a weakened structure (p. 494).\n\n"
    "This page does not model a split. It can say how large the effect on oil could be: at 879 K <<split_crack_after_879:.1f>> of the <<split_crack_all_879:.1f>> points of tar that crack inside do so after the observed split. That is the most that a split at that time can save from cracking, about <<k:.0f>> times the "
    "<<cost_oil_879:.2f>> points of the pressure equation. The pieces also heat faster, and hotter wood gives more tar and less char; that comes on top and is not calculated here. At 736 to 831 K at most <<w:.2f>> points can be saved from cracking.",
    k=R["split_crack_after_879"] / R["cost_oil_879"], w=max(R[f"split_crack_after_{T}"] for T in (736, 783, 831)))

# %% [markdown]
# ## Validation

# %%
say("- **Two routes.** pymrm and LSODA agree in the oil yield to <<go:.3f>> points, in the time to <<g:.3f>> %, in the cost of leaving the pressure out to <<route_cost_gap:.4f>> points and in the estimate to <<route_estimate_gap:.4f>> points, over both models and six furnace temperatures.\n"
    "- **Refinement at 831 K** (full model, 30, 60, 120 shells, step tolerance 0.0003). Self-convergence orders from the three levels: oil <<order_oil:.2f>> (window 0.9 to 1.1, first-order upwind), time <<order_t95:.2f>>. Orders against the limit of the second route: <<order_exact_oil:.2f>> and "
    "<<order_exact_t95:.2f>>. The time step disturbs the second pair of numbers for the time, so no verdict rests on it. The extrapolated oil is within <<limit_gap_oil:.1e>> of the limit of the second route.\n"
    "- **Small-particle limit.** A sphere of 0.05 mm at 688 K turns <<small_tar:.5f>> of the wood into tar; a particle at its final temperature throughout gives $k_t/(k_t+k_g+k_{is})$, a gap of <<small_gap:.1e>>.\n"
    "- **Mass** closes to below 1e-9 (here <<mass_open:.0e>>). This is an identity of the scheme, not a test of the physics.\n"
    "- **Jacobian** of an implicit step against central differences: <<jacobian_error:.4f>> relative.",
    g=100 * R["route_t95_gap"], go=100 * R["route_oil_gap"])

# %%
CH = "chosen"
V = lambda r=1e-2: dict(rtol=r)
B_ = lambda note, lo=None, hi=None, basis=CH: dict(min=lo, max=hi, basis=basis, note=note)
SPEC = [
    ("line_Y_max", "bound", B_("Fig. 11, DIGITISED model lines, rms, worst of six", hi=0.01)),
    ("line_T_max", "bound", B_("Fig. 13, K, worst of six", hi=1.0)),
    ("line_P_max", "bound", B_("Fig. 16, P/P0, worst of six", hi=0.005)),
    ("line_products_max", "bound", B_("Fig. 12, largest of 18 gaps", hi=0.005)),
    ("measured_Y_max", "bound", B_("Fig. 2, DIGITISED, 688 to 879 K, rms", hi=0.05)),
    ("measured_Y_638", "bound", B_("Fig. 2 at 638 K: outside the 0.05 of the others", lo=0.05)),
    ("cost_oil_max", "bound", B_("points, six furnace temperatures; the opening says 0.2, the planned rule was 0.5", hi=0.2)),
    ("cost_t95_max", "bound", B_("percent; the opening says 0.1, the planned rule was 1", hi=0.1)),
    ("gas_heat_oil_max", "bound", B_("points more oil without the gas heat, 688 to 879 K, printed constants: not beyond 0.6", hi=0.6)),
    ("cost_Tmax_max", "bound", B_("K, highest centre temperature", hi=2.0)),
    ("size_oil_max", "bound", B_("points, 1 to 100 mm, four furnace temperatures", hi=0.5)),
    ("size_t95_max", "bound", B_("percent, 1 to 100 mm", hi=1.0)),
    ("no_crack_all", "bound", B_("points moved by permeability x 0.01 without cracking", hi=0.02)),
    ("after_gap_max", "bound", B_("peak pressure afterwards against the full model, P/P0", hi=0.01)),
    ("after_history_gap", "bound", B_("largest full minus afterwards pressure over the run and the six furnaces, P/P0", hi=0.04)),
    ("after_tight_all", "bound", B_("relative, both or wood alone x 0.1", hi=0.01)),
    ("excess_max", "bound", B_("points, excess oil minus estimate, 30 cases, end of the run", hi=0.1)),
    ("ratio_max", "bound", B_("estimate over excess oil, where it is more than 0.5 points below 2.5 P0", hi=1.5)),
    ("pair_cost_gap", "bound", B_("points between two chips with the same centre pressure", lo=0.4)),
    ("pair_P_gap", "bound", B_("P/P0 between those two chips", hi=0.02)),
    ("ends_excess_max", "bound", B_("points, excess oil minus estimate, 10 and 100 mm, 688 and 879 K", hi=0.1)),
    ("perm_wood_change_all", "bound", B_("points, wood x 0.01 alone", hi=0.01)),
    ("perm_char_change_all", "bound", B_("points, char x 0.1 alone, smallest of three", lo=0.1)),
    ("gas_heat_shorter_min", "bound", B_("percent shorter without the gas heat, 688 to 879 K, printed constants: at least 4.5, rounds to 5", lo=4.5)),
    ("gas_heat_shorter_max", "bound", B_("percent shorter without the gas heat, 688 to 879 K: not beyond 15", hi=15.0)),
    ("estimate_dt_max", "bound", B_("percent, change of the time by leaving the pressure out, 30 cases of the estimate", hi=0.5)),
    ("text_lambda_least", "bound", B_("percent, six furnace temperatures", lo=5.0)),
    ("refit2_ratio", "bound", B_("score without over score with the gas heat, two heats refitted", lo=1.5)),
    ("refit4_ratio", "bound", B_("the same with h and the conductivity free", lo=1.5)),
    ("ends_oil_max", "bound", B_("points at the ends of the advice", hi=0.5)),
    ("order_oil", "bound", B_("self-convergence, first-order upwind", 0.9, 1.1, "theory")),
    ("limit_gap_oil", "bound", B_("extrapolated pymrm against extrapolated LSODA", hi=5e-5)),
    ("route_cost_gap", "bound", B_("points, pymrm against LSODA", hi=0.05)),
    ("route_estimate_gap", "bound", B_("points, estimate, pymrm against LSODA", hi=0.01)),
    ("small_gap", "bound", B_("0.05 mm sphere against the isothermal share", hi=1e-3)),
    ("split_share_min", "bound", B_("736, 783, 831 K, DIGITISED", lo=0.95)),
    ("split_share_879", "bound", B_("879 K, DIGITISED", hi=0.9)),
    ("jacobian_error", "bound", B_("forward differences of 1e-6 in scaled unknowns", hi=0.02)),
    ("mass_open", "bound", dict(max=1e-9, basis="identity", structural=True, note="outflows summed by the BDF formula of the balances")),
    ("small_tar", "value", V(1e-3)),
    ("refit2_with", "value", V(0.05)), ("refit2_without", "value", V(0.05)), ("refit4_with", "value", V(0.05)), ("refit4_without", "value", V(0.05)),
]
SPEC += [(f"{k}_{t}", "value", V(0.03)) for k in ("cost_oil", "estimate") for t in TS]
SPEC += [(n, "value", V(0.05)) for n in ("excess_early", "excess_late", "ratio_any", "ratio_big", "light_excess", "outside_excess")]
SPEC += [(f"{k}_50.8mm_879_crack_x3_{p}", "value", V(0.02)) for k in ("cost", "estimate") for p in ("wood_x1_char_x0.34", "wood_x60_char_x0.18")]
SPEC += [("P_50.8mm_879_crack_x3_wood_x1_char_x0.34", "value", V(0.02))]
SPEC += [(f"no_gas_heat_dt95_{t}", "value", V()) for t in TS] + [(f"text_lambda_dt95_{t}", "value", V()) for t in ("638", "879")]
SPEC += [(f"{k}_{T:.0f}", "value", V()) for k in ("perm_char", "perm_both_0p01") for T in M.SHORT]
SPEC += [(f"{k}_879", "value", V()) for k in ("perm_wood_after", "perm_wood_P", "perm_corbetta")]
SPEC += [(n, "value", V(0.02)) for n in ("split_crack_after_879", "split_crack_all_879", "hot_oil_980", "hot_oil_1080", "hot_oil_1180", "ends_heat_least", "ends_heat_most")]


NOISY = ("cost_50.8", "estimate_", "excess_", "ratio_any", "ratio_big", "estimate_dt_max", "light_excess", "outside_excess", "perm_", "hot_oil", "split_crack")


def register(R):
    """Register every claim of SPEC with its value."""
    for name, kind, opt in SPEC:
        x = float(R[name])
        # values to three digits: the time integration of LSODA leaves 0.0003 points of noise in a difference of two runs
        getattr(claims, kind)(name, float(f"{x:.3g}") if name.startswith(NOISY) else x, **opt)


register(R)
for lit, name in (("at most 0.2", "cost_oil_max"), ("less than 0.1", "cost_t95_max"), ("at most 0.1", "excess_max"), ("at most 0.1", "ends_excess_max"),
                  ("5", "gas_heat_shorter_min"), ("15", "gas_heat_shorter_max"), ("at most 0.6", "gas_heat_oil_max"), ("0.51", "hot_oil_1180"), ("0.43", "perm_corbetta_879"), ("1.05", "perm_char_879")):
    claims.says(lit, name)

# %% [markdown]
# **Break table.** Each row injects one defect or a competing choice and reruns the studies behind the claims, with the second route (the ladder and the Jacobian with pymrm). The first line is a control without a defect: it must fail nothing, so that a difference between the two routes is not mistaken for a caught defect.

# %%
TEXT = dict(lam_w=M.LAMBDA_TEXT[0], lam_c=M.LAMBDA_TEXT[1])
CASES = dict(sizes=(25.4, 100.0), size_T=(879.0,))
S_ = M.Setup
ROWS = [  # (label, setup, studies rerun)
    ("conductivities of the text", S_(both=TEXT), ("lines", "measured", "omitted")),
    ("tar sink times porosity", S_(both=dict(sink_porosity=1.0)), ("lines", "split_cost", "splits")),
    ("638 K compared with a run 20 K hotter", S_(fig2_shift_638=20.0), ("measured",)),
    ("both permeabilities x 0.01 in the full model", S_(full=dict(perm_wood=0.01, perm_char=0.01)), ("cost", "hot")),
    ("both permeabilities x 0.1 in the full model", S_(full=dict(perm_wood=0.1, perm_char=0.1), **CASES), ("size", "ends", "split_cost")),
    ("gas heat left out of the outflow model", S_(outflow=dict(gas_heat=0.0), cases=M.FEW_CASES, **CASES), ("cost", "size", "estimate")),
    ("cracking left on in the test without cracking", S_(no_crack=1.0), ("permeability",)),
    ("pressure afterwards with the permeability of char everywhere", S_(after_perm=(200.0, 1.0)), ("cost",)),
    ("pressure afterwards tested with wood x 0.01", S_(tight=((0.01, 1.0),)), ("permeability",)),
    ("char x 0.1 in the place of wood x 0.01", S_(wood_only=(1.0, 0.1)), ("permeability",)),
    ("wood x 0.01 in the place of char x 0.1", S_(char_only=(0.01, 1.0)), ("permeability",)),
    ("estimate: pressure with the printed char where the char is tighter", S_(estimate_char=1.0, cases=M.FEW_CASES), ("estimate",)),
    ("estimate: tar that cracks further out counted too", S_(survival=False, cases=M.FEW_CASES), ("estimate",)),
    ("two chips: both with the printed wood, same char", S_(pair=((1.0, 0.34), (1.0, 0.34))), ("pair",)),
    ("two chips: second one with the printed wood", S_(pair=((1.0, 0.34), (1.0, 0.18)), light=630.0), ("pair",)),
    ("cracking x 1.2 in the LSODA route only", S_(both=dict(crack=1.2)), ("routes", "cost")),
    ("char x 0.8 in the full model of the two chips", S_(full=dict(perm_char=0.8), cases=tuple((50.8, 879.0, 3.0, a, b) for a, b in M.Setup().pair)), ("estimate",)),
    ("estimate: pressure with the printed char, large hot sphere with tight char", S_(estimate_char=1.0), ("pair",)),
    ("second set of permeabilities with the printed char", S_(second=(60.0, 1.0)), ("permeability",)),
    ("outside pressure 1 atm in the place of 3 atm", S_(outside=1.0), ("outside_pressure",)),
    ("90 % of the gas heat kept in the run without it", S_(heat_left=0.9), ("leave_out",)),
    ("heat capacity of the gas 10 % higher", S_(both=dict(gas_heat=1.1)), ("leave_out",)),
    ("wood 0.1937 W/(m K) in the place of the text's value", S_(lam_other=(0.1937, M.LAMBDA_TABLE[1])), ("leave_out",)),
    ("sensitivity: cracking x 3", S_(both=dict(crack=3.0)), ("leave_out", "splits", "permeability")),
    ("gas heat x 0.1 where it should be whole", S_(both=dict(gas_heat=0.1)), ("ends",)),
    ("gas heat kept in the refit without it", S_(rival_heat=1.0), ("refit",)),
    ("refits: neither keeps the gas heat", S_(fit_heat=0.0), ("refit",)),
    ("surface temperature from the last cell centre (pymrm)", S_(ladder=2), ("ladder",)),
    ("tar sink times porosity in the pymrm route only", S_(ladder=1), ("ladder",)),
    ("both permeabilities x 0.1 in the LSODA route only", S_(full=dict(perm_wood=0.1, perm_char=0.1)), ("routes",)),
    ("Jacobian without the neighbouring shells", S_(stencil=()), ("jacobian",)),
    ("small particle: furnace temperature for the final one", S_(small_T=688.0), ("small",)),
    ("small particle: tar rate constant 5 % lower", S_(both=dict(A=(1.026e10,) + W.A[1:])), ("small",)),
    ("the split time of 879 K used at 736 K", S_(split_times={736.0: 170.0}), ("splits",)),
    ("879 K split at 300 s instead of 170 s", S_(split_times={879.0: 300.0}), ("splits",)),
]
CONTROL = ("lines", "measured", "cost", "routes")
RC = M.run(S_(), CONTROL, D)
_bad = [n for n, k, o in SPEC if n in RC and not (abs(RC[n] - R[n]) <= o["rtol"] * abs(R[n]) if k == "value"
                                                  else o.get("min") is None or RC[n] >= o["min"])]
print(f"control, no defect, second route for the runs of the first: {len(_bad)} of {sum(n in RC for n, _, _ in SPEC)} claims fail {_bad or ''}")
claims.define_rows([r for r, _, _ in ROWS])
_t = time.time()
BREAK = []
for row, cfg, only in ROWS:
    X = M.run(cfg, only, D)
    BREAK += [(row, n, X[n], claims.breaks(row, n, X[n])) for n, _, _ in SPEC if n in X]
TIMES["break table"] = time.time() - _t

# %%
print(f"{'injected defect or competing choice':<62} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(n, x) for q, n, x, c in BREAK if q == r_ and c]
    hit.sort(key=lambda h: next(k for n, k, _ in SPEC if n == h[0]))
    print(f"{r_:<62} {len(hit):6d}  (here " + "; ".join(f"{n}: {x:.4g}" for n, x in hit[:3]) + ")")
_caught = {n for _, n, _, c in BREAK if c}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items() if v > 0.5) + ")")

# %% [markdown]
# **What the page does not claim.** That the pressure does not matter for splitting, or that the paper's use of it there fails. That the oil yields are predicted well: they were not measured. That the finding is new: see the opening. Anything about
# moist wood, shrinking or split chips, or what happens to the vapour outside the chip.

# %% [markdown]
# ## What pymrm adds
#
# pymrm carries the headline: the full model and the outflow model are one class with the same operators, solved as one Newton system per step, so the comparison changes the gas balances and drops the heat content of the stored gas, nothing else. `construct_div` and `construct_grad` supply the sphere and the surface value, `NumJac` the
# block-tridiagonal Jacobian. The time stepper, the closures and the surface condition are page code, and the scans use the second route in numba and scipy because it is faster. Against the paper the page adds the run without the pressure equation, the estimate that checks it, the two permeabilities apart
# and the refit; against Di Blasi's review only the numbers, the estimate and the role of the char.

# %% [markdown]
# ## Reuse
#
# `without_pressure(Wood(...))` returns oil, char, time, the pressure calculated afterwards and the estimate of the excess oil that this pressure would take away (R4). It **warns** before any solve when the case lies outside what was tried, and after the solve when the estimate exceeds one point or when wood is left at the end of the run.
# The first cell prints, for the cases named there, the warnings that the inputs alone give, as the code words them. The same notes are in `.notes` of the result: with Python's standard filter a warning in a loop is shown once, so read `.notes` when you run many cases.
# The function raises `ValueError` for a diameter above 1 m (millimetres given for metres). The second cell has a case without and four cases with a warning, and the pymrm route for the first.

# %%
_ref = M.Wood()
_E_low = tuple(120e3 if i >= 4 else e for i, e in enumerate(_ref.E))                  # activation energy of both cracking reactions, J/mol
_own_k = (1.2 * _ref.A[0],) + tuple(_ref.A[1:])                                       # own rate constant of the tar reaction
for lab, w, n_ in (("wood of 400 kg/m3", M.Wood(831.0, rho_w=400.0), 60), ("wood 100 times tighter", M.Wood(831.0, perm_wood=0.01), 60),
                   ("cracking switched off, 688 K", M.Wood(688.0, crack=0.0), 60), ("activation energy 120 kJ/mol for cracking", M.Wood(688.0, E=_E_low), 60),
                   ("own rate constant of the tar reaction", M.Wood(831.0, A=_own_k), 60), ("3 atm outside", M.Wood(831.0, P0=3 * 101300.0), 60),
                   ("110 mm", M.Wood(831.0, d=0.11), M.N_SHELLS_LARGE), ("100 mm at 879 K with 60 shells", M.Wood(879.0, d=0.1), 60),
                   ("100 mm at 879 K with three times the cracking and 120 shells", M.Wood(879.0, d=0.1, crack=3.0), M.N_SHELLS_LARGE)):
    print(f"{lab}:" + "".join(f"\n    WARNING: {t}" for t in M._range_notes(w, n_)) + ("" if M._range_notes(w, n_) else "   (no warning)"))
_ex = {}
for n_ in (60, M.N_SHELLS_LARGE):
    _w = M.Wood(879.0, d=0.1, crack=3.0)
    _o, _f = M.march(_w, "outflow", n_), M.march(_w, n=n_)
    _ex[n_] = 100 * (_o["oil"] - _f["oil"]) - 100 * _o["lost"]
say("**Above 50 mm use `n=<<N:d>>`.** At 100 mm, 879 K and three times the cracking the simple model gives <<a:.3f>> points more oil than the full model plus the estimate with 60 shells, and <<b:.3f>> with <<N:d>> shells, "
    "where the 0.1 point of the opening holds. With 60 shells the difference between two runs of this size can come out 0.1 point too large.", N=M.N_SHELLS_LARGE, a=_ex[60], b=_ex[M.N_SHELLS_LARGE])

# %%
def show(label, w, **kw):
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        q = M.without_pressure(w, **kw)
    print(f"{label:<44} oil {100 * q.oil:6.2f} points, time {q.t95:7.1f} s, pressure {q.pressure:.2f} P0, estimate {q.estimate:.2f} points"
          + "".join(f"\n    WARNING: {m.message}" for m in got) + ("" if got else "   (no warning)"))
    return q


_a = show("50 mm at 831 K", M.Wood(831.0, d=0.05))
_p = show("the same, pymrm route", M.Wood(831.0, d=0.05), route="pymrm")
_b = show("50 mm at 831 K, char 20 times tighter", M.Wood(831.0, d=0.05, perm_char=0.05))
show("25.4 mm at 831 K, wood 100 times tighter", M.Wood(831.0, perm_wood=0.01))
show("25.4 mm at 831 K, wood of 400 kg/m3", M.Wood(831.0, rho_w=400.0))
show("25.4 mm at 688 K, cracking switched off", M.Wood(688.0, crack=0.0))
for lab, q, w in (("no warning", _a, M.Wood(831.0, d=0.05)), ("warning", _b, M.Wood(831.0, d=0.05, perm_char=0.05))):
    H = M.march(w)
    print(f"full model for the case with {lab}: oil {100 * H['oil']:.2f} points ({100 * (q.oil - H['oil']):+.2f}), pressure {H['Pmax']:.2f} P0")
    if lab == "no warning":
        _gap, _eff = 100 * abs(_a.oil - _p.oil), 100 * (_a.oil - H["oil"])
say("In the first case the two routes differ in the oil by <<gap:.2f>> points, beside the effect of the pressure of <<eff:.2f>> points: the pymrm route is first order on 60 shells, so compare models within one route.", gap=_gap, eff=_eff)
E = [(d, T, c) for d in (10, 100) for T in (688, 879) for c in (1, 3)]
table(["size, mm", "furnace, K", "cracking x", "oil without pressure, points", "estimate, points", "time, %", "P/P0 full", "P/P0 afterwards", "time without gas heat, %"],
      [[d, T, c] + [f"{R[f'ends_{k}_{d}_{T}_x{c}']:{f}}" for k, f in (("oil", "+.3f"), ("estimate", ".3f"), ("t95", "+.3f"), ("P", ".3f"), ("after", ".3f"), ("heat", "+.1f"))] for d, T, c in E])
say("**The advice at the ends of its range:** in these <<ne:d>> cases (table) the oil changes by at most <<ends_oil_max:.2f>> points (50.8 mm at 879 K with three times the cracking: <<c50:.2f>>, R4), and by at most <<ends_excess_max:.3f>> points more than the estimate. The gas heat is worth between <<ends_heat_least:.1f>> % (10 mm, 688 K) and <<ends_heat_most:.1f>> % (100 mm, 879 K) of the time: least for small spheres in a cool furnace. Di Blasi (p. 72) reports the opposite trend with size for the role of convective transport, without naming the time, in a passage on a two-dimensional model (her Ref. [171]) of a particle exposed to a high-temperature environment: \"The role played by convective heat transport becomes successively less important as the particle size is increased.\" The reason for the difference was not looked for.", ne=len(E), c50=R["cost_" + M.case_name(50.8, 879.0, 3.0, 1.0, 1.0)])

# %% [markdown]
# - **Dry chip, oil and time wanted:** leave the pressure equation out, keep the heat of the gas, look at the estimate. If it exceeds what you can accept (the function takes one point), solve the full model: `march(w)` or `Sphere([w]).solve()`.
# - **Know your char.** Its permeability matters more than that of the wood. The estimate was tried from one to three times the printed cracking rates, and up to thirty times for 25.4 mm only; with cracking slower than printed it misses the tar left in the pores, and the function warns. Outside 10 to 100 mm, 688 to 879 K and 1 atm: not tried; at 3 atm the 0.1 point does not hold (R4).
# - **Moist wood.** In moist wood the steam must pass the tight wood; that was not calculated here, so keep the pressure equation there (Di Blasi, p. 73, reports significant overpressures in the wet region).
# - **Splitting.** The pressure afterwards tells when it is highest. What a split does to the oil and the time is not in this model.
# - **The heat of the gas** is counted with gas and solid at one temperature. Di Blasi (2008, p. 74) notes that structural failure and cracks may reduce this cooling; for a cracked chip the 5 to 15 % would then be too much.
# - **Your own wood:** give `Wood(...)` your furnace and gas temperature, size, conductivities, permeabilities and kinetics. The six rate constants belong together; changing one set of heats without refitting is not advised.
# - **Related pages:** `B3.9` (char against heating rate in a particle at one temperature: slow heating adds char), `B3.7` (two competing rates of coal devolatilization, no conduction), `B3.1` (shrinking core), `C1.5` (Arrhenius forms). This page adds heat, solids and a gas flow resolved inside one particle, and which part of it may be left out.
#
# **References.** Park, W. C., Atreya, A. and Baum, H. R. (2010), Combustion and Flame 157, 481-494, doi 10.1016/j.combustflame.2009.10.006 (journal page = PDF page + 480; no correction was found at Crossref or in the journal on 25 December 2026). Di Blasi, C. (2008), Progress in Energy and Combustion Science 34, 47-90, doi
# 10.1016/j.pecs.2006.12.001 (pp. 72-74 read; her Refs. such as [165] were not). Corbetta, M. et al. (2014), Energy & Fuels 28, 3884-3898, doi 10.1021/ef500525v (Supporting Information, Appendix 2).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

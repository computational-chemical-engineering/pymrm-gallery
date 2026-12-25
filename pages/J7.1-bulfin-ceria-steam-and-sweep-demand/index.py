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
# title: "Bulfin et al. (2015): how much steam and sweep gas a ceria cycle needs"
# description: "The efficiency of a two-step ceria cycle from the equilibrium equations of Bulfin et al. The efficiency curves of the article follow with an rms deviation of 0.8 to 1.5 % if RT in the whole exponent of the hydrogen equilibrium is taken at the reduction temperature. At the oxidation temperature, as the equation is printed, the same batch needs 2.8 to 8.5 times as much steam (reduction at 1500 °C, swing 500 °C, 95 % of the oxidation, final oxygen pressure 1e-5 to 0.1 bar), and with the paper's costs and heat recovery and reduction at 1400 to 1600 °C the best cycle stops the oxidation earlier at the same swing, or has a larger swing at the same end of the oxidation, than the paper finds."
# categories: [sec:J, struct:S4, struct:S5, struct:S10, tier:T1, data:tier4]
# date: 2026-12-24
# ---
#
# # Bulfin et al. (2015): how much steam and sweep gas a ceria cycle needs
#
# **Catalog ID:** `J7.1` · **Structures:** `S4`, `S5`, `S10` · **Tier:** T1
#
# A two-step ceria cycle makes hydrogen from steam with high-temperature heat: hot ceria (cerium oxide) gives off oxygen
# to nitrogen or a vacuum pump until a final oxygen pressure is reached, and ceria that is colder by the temperature
# swing takes oxygen from steam, here 95 % of what pure steam can give it ("95 % of the oxidation").
# Bulfin et al. (2015) calculate its efficiency from equilibrium alone, for a batch that has one composition at any
# time.
# Its steam demand follows from the equilibrium ratio of hydrogen to steam, $\exp(-G/RT)$: G is the free energy of the
# reaction at the oxidation temperature, R the gas constant and T an absolute temperature.
# **Their efficiency curves follow from their equations if RT in the whole exponent of the hydrogen equilibrium is taken
# at the reduction temperature; taken at the oxidation temperature, as the equation is printed, the same batch needs 2.8
# to 8.5 times as much steam (reduction at 1500 °C, temperature swing 500 °C, 95 % of the oxidation, final oxygen
# pressure 1e-5 to 0.1 bar).**
# With the equation as printed and the paper's costs and heat recovery, the best cycle stops the oxidation earlier at
# the same swing, or has a larger swing at the same end of the oxidation, than the paper finds (reduction at 1400 to
# 1600 °C); under the conditions of the bold sentence, steam that passes without mixing would save more than two thirds
# of the steam.
#
# *Words.* Of 16 ways to put the two temperatures into the exponent, scored on the steam and CO$_2$ curves, this is the one that the curves follow (R3); why they follow it is not established. The other printed constants and signs that are
# used in another form are listed under The published model.
#
# *Credit.* That the pump beats the sweep, that the oxidation is best stopped before equilibrium and that there is a best
# temperature swing are results of the paper. The nitrogen demand of ideal counter-current flow was analysed by Brendelberger et al. (2015),
# and Bulfin (2019) gives the limit in general form. Lidor and Bulfin (2024, section 3) carry the uniform batch on to a reactor with heat losses.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J7.1-bulfin-ceria-steam-and-sweep-demand"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_convflux_upwind, construct_div and newton for the bed,
# checks.find_roots for crossings. numpy and scipy: the integrals and the one-line maxima.
import contextlib
import io
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm import checks
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#777777"


def say(text, **v):
    """Prose whose numbers are written by code: fills ``<<name:fmt>>`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# Ceria is CeO$_2$ that can miss some of its oxygen: CeO$_{2-\delta}$, with $\delta$ vacancies per cerium atom. Hot and at a
# low oxygen pressure it loses oxygen ($\delta$ rises, the reduction). At a lower temperature it takes oxygen from steam, or from CO$_2$, and hydrogen or CO is left
# ($\delta$ falls, the oxidation). One mole of vacancies filled gives one mole of hydrogen. The heat comes from
# concentrated sunlight in the paper.
#
# The question of the authors was which efficiency thermodynamics allows, and with which temperature swing, oxygen pressure and
# end of the oxidation. Two of the heat costs come from gases that only serve to move oxygen: the nitrogen or the pump work
# behind the reduction, and the steam that must be heated for the oxidation. This page asks how much of both gases equilibrium
# asks for, whether the drawn curves follow from the printed equations, and what a designer would change.
#
# What is absent, here and in the paper's calculation: rates of oxygen exchange, heat recovery between hot and cold ceria
# (A Fig. 11 returns part of the heat of the ceria and of the oxidation, to pump and steam only), pressure drop, leakage and capital cost.

# %% [markdown]
# ## The published model
#
# Article (A), pp. 1002 to 1006, and Supporting Information (S), pp. 3 to 11. Amounts are per mole of CeO$_2$, pressures in bar.
#
# | step | equation | source | code |
# |---|---|---|---|
# | ceria equilibrium | $\delta/(0.35-\delta) = 8700\,P_{O_2}^{-0.217}\,e^{-195600/RT}$ | A Eq. 5, S Eq. 8 | `Cycle.lnp`, `Cycle.delta` |
# | end of the oxidation | $\delta_{ox}(\alpha) = \delta_{ox} + (1-\alpha)(\delta_{rd}-\delta_{ox})$ | A Eq. 7 | `Cycle.state` |
# | splitting of steam | $K(T)$ from formation data and heat capacities; $K = 2x_{O_2}^{1.5}/(1-3x_{O_2})$ in pure steam | S Eqs. 2 to 6 | `lnk`, `xo2` |
# | nitrogen | $n_{N_2} = \int [1/(2(P_{O_2}-10^{-6})) - 1/2]\,d\delta$, $P_{O_2} \le 1$ bar | S Eqs. 9 to 14 | `nitrogen` |
# | hydrogen over steam | $R_H = \exp\left(\frac{-\Delta G_{ws}(T_{ox})}{RT_{ox}} - \frac12 \ln P_{O_2}(\delta,T_{ox})\right)$ | S Eq. 22 | `net_fuel` |
# | net hydrogen fraction | $y(\delta) = R_H/(1+R_H) - 2x_{O_2}(T_{ox})$ | S Eqs. 23, 24 | `net_fuel` |
# | steam | $n_{H_2O} = \int_{\delta_{ox}(\alpha)}^{\delta_{rd}} d\delta/y(\delta)$ | S Eqs. 25, 26 | `oxidiser` |
# | heat of reduction, of ceria | $\int \Delta H_{rd}\,d\delta$, $\int C_{p}\,dT$ | A Eqs. 6, 8, 9 | `heats` |
# | heat behind nitrogen and pump | $37500\,n_{N_2}$ plus heating; $-\frac12 R T_g\int \ln P/\eta_{pmp}\,d\delta$, $\eta_{pmp} = 0.4P^{0.544}$ | A Eqs. 11 to 15, 19, 20 | `nitrogen_heat`, `pump_heat` |
# | heat of the steam | $n_{H_2O}(1-\varepsilon_{gas})(\int C_p dT + L)$ | A Eq. 16 | `heats` |
# | efficiency | $\eta_{plant}\,\alpha\Delta\delta_{eq}HHV/\sum Q$, with recovery of ceria heat in A Fig. 11 | A Eqs. 17, 18, 21 to 23 | `efficiency` |
#
# **Two facts about the hydrogen equilibrium in print (S p. 9).** Eq. 21 writes $RT$ without a subscript under
# $\Delta G_{ws}(T_{ox})$; Eq. 22, which the text derives from it, writes $RT_{ox}$. Both have $P_{O_2}(\delta, T_{ox})$. Written as one free energy over $RT$, the
# exponent of Eq. 22 is
#
# $$-\frac{\Delta G_{ws}(T_{ox}) + \frac12 R T_{ox}\ln P_{O_2}(\delta,T_{ox})}{R\,T}, \qquad T = T_{ox}\ \text{as printed.}$$
#
# "**As drawn**" below is this expression with $T = T_{rd}$: the whole exponent of Eq. 22 times $T_{ox}/T_{rd}$. It is a form that the
# drawn curves follow (R3); R4 compares the two forms near complete oxidation.
#
# **Printed equations that are used in another form here.**
#
# - S Table 2, CeO$_2$: the last two exponents are printed as $10^{-6}$ and $10^{-10}$; used as $10^{-8}$ and $10^{-12}$ (R1 prints the heat capacity both ways).
# - A Eqs. 14, 15: used with a minus sign, because the logarithm of a pressure below 1 bar is negative and the heat is added in Eq. 18.
# - S Eq. 7 prints the exponent -1.5 where solving Eq. 6 gives 2/3; Eq. 6 itself is solved here.
# - S Eqs. 11 and 26 divide by $\alpha\Delta\delta_{eq}$; amounts per mole of ceria need the integral without this division.
# - S Eq. 19 prints $a_{H_2}$ in the denominator of $K_{ox}$; S Eq. 20 has $a_{H_2O}$ there, which is used.
# - S p. 11 takes $\delta_{ox}$ in CO$_2$; S Fig. 4 follows with $\delta_{ox}$ in steam (R3), and `Cycle.efficiency` with `gas="CO2"` takes it in steam too.
# - A Fig. 10: the curve at 1400 °C follows with an oxidation at 900 °C; the caption gives 1000 °C for all curves.
# - Bulfin (2019), Eq. 42 prints $\kappa = 2\delta$; its Fig. 9 follows with $\kappa = \delta/2$, as the text beside it says (one vacancy is half a mole of O$_2$).
#
# **Contacts that the paper does not treat** (this page; a search of the article and its Supporting Information found no statement on how the gas passes the ceria).
# With $X = P_{O_2}/(1-P_{O_2})$ moles of oxygen per mole of nitrogen, ideal counter-current flow needs
#
# $$n_{N_2} = \max_\delta \frac{\frac12(\delta_{rd}-\delta)}{X(\delta)-X_{in}}, \qquad n_{H_2O} = \max_\delta \frac{\delta-\delta_{ox}(\alpha)}{y(\delta)},$$
#
# and so does a fixed bed that starts uniform and is crossed in plug flow at local equilibrium (Hopf-Lax formula of the first-order equation; R7 tests it).
# For nitrogen that enters at the final oxygen pressure this is Eq. 8 of Brendelberger et al. (2015, section 2.2), who take the largest local demand between inlet and outlet.
# For purer nitrogen, as here, they simulate a moving bed (section 3.2) and find a lower demand; Eq. 8 does not apply. The form for any inlet is the general limit of Bulfin (2019), who also names Li et al. (2018) for both steps; Li et al. was not read here.
# This page uses the limit as a yardstick and claims nothing new about it.

# %% [markdown]
# ## Parameters and assumptions
#
# | quantity | value | source |
# |---|---|---|
# | gas heat recovery $\varepsilon_{gas}$, concentration $C$ | 0.75, 3000 | A Table 1 |
# | nitrogen: electricity, heat to electricity, oxygen in it | "approximately" 15 kJ/mol, 40 %, 1 ppm | A p. 1004 |
# | gas temperature in the pump | 70 °C | A p. 1004 |
# | completed fraction $\alpha$ | 0.95 for all results | A p. 1005 |
# | formation data, heat capacities | S Tables 1, 2 | S pp. 3, 4 |
#
# CHOSEN by the page, because the paper prints no value: higher heating value 285.83 kJ/mol, heat of evaporation 40.65 kJ/mol at 100 °C,
# surroundings at 25 °C, steam at 1 bar; final oxygen pressures of $10^{-2.1}$, $10^{-2.3}$ and $10^{-2.5}$ bar for A Fig. 7 (its caption says the peaks of Fig. 6);
# 1 to 5 as the range of $x = -\log_{10}(P_{fO_2}/\text{bar})$.
#
# Assumptions: equilibrium of each gas portion with the ceria it meets, one temperature per step, no gas hold-up. In R7
# stirred cells in series stand for the mixing in a bed (CHOSEN). The ceria relation is the authors' fit, printed without a range of validity.
# The thresholds of the claims were set with the planning values known, and are marked CHOSEN in the claims table.

# %% [markdown]
# ## The data
#
# All curves are **calculated curves of the papers, not measurements**. The five figures of the Supporting Information are read from the vector paths
# of the PDF (VECTOR); the article figures are DIGITISED from its bitmaps, before the efficiency was calculated.
# Not used: A Figs. 2 to 4 (yield and heating, without steam) and the dashed curve of S Fig. 2 (total pressure).

# %%
CHECK_TAB = load_data("check_values.csv", page=PAGE)
FILES = ("bulfin-2015-si-curves", "bulfin-2015-fig6-7-8-10-11", "bulfin-2015-fig9-pumps", "bulfin-2019-fig9")
SI, ART, PUMPS, B19 = (load_data(f + ".csv", page=PAGE) for f in FILES)
DATA = {"si": SI, "art": ART, "pumps": PUMPS, "b19": B19, "check": dict(zip(CHECK_TAB.name, CHECK_TAB.value))}
for f_, d_ in zip(FILES, (SI, ART, PUMPS, B19)):
    print(f"{len(d_):5d} rows  {cite_data(load_meta(f_ + '.csv', page=PAGE))}")

# %% [markdown]
# ## PyMRM implementation
#
# One part of this page is a differential equation: the bed. All other results are integrals over $\delta$, one fixed point and one-line maxima, written with NumPy and SciPy in `model.py`.
#
# **The bed.** Ceria stands in $N$ stirred cells in series. Gas in equilibrium with cell $i$ flows into cell $i+1$. With $n$ the gas fed per mole of ceria,
#
# $$\text{reduction: } \tfrac12\frac{d\delta_i}{dn} = N\,(X_i - X_{i-1}), \qquad \text{oxidation: } \frac{d\delta_i}{dn} = -N\,(y_i - y_{i-1}).$$
#
# - One cell is the batch of the paper; infinitely many cells are plug flow. $N$ is a measure of mixing, not a grid to be refined away.
# - `construct_convflux_upwind` carries the composition of the gas, a function of $\delta$, with unit velocity. The inlet face has the value of the fresh gas; the outlet face is
#   `{"outflow": True}`, because the last cell is a stirred volume and its own value leaves.
# - Both operators are assembled once. The Jacobian of a stage is $I - \gamma h\,A\,\mathrm{diag}(F')$, exact, with shape `(N, 1)`.
# - Time is $\ln n$, because the demand spans many decades, with the two-stage diagonally implicit scheme of second order; 100, 200 and 400 steps, extrapolated from the last two.
# - The demand is the $n$ at which the **mean** $\delta$ of the bed reaches the end value of the batch.

# %%
C0 = M.Config()
_t = time.time()
B = {}
for name in M.STUDIES:
    _s = time.time()
    B.update(M.run(C0, (name,), DATA))
    TIMES[name] = time.time() - _s
_s = time.time()
DIRTY = M.run(replace(C0, feed=1e-4, bed_cells=(80, 160, 320), bed_sides=("N2",)), ("bed",), DATA)
CV = M.check_rows(C0, B, DATA, DIRTY)
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(CV, page=PAGE)
TIMES["check table"] = time.time() - _s
print(f"{len(CHECK)} of {len(CHECK_TAB)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(CHECK_TAB.name, CHECK_TAB.rtol)):.2f})")
two = M.TwoSteps(M.Cycle(C0), M.T15, M.T10, 3)
for step in ("N2", "steam"):
    b = two.bed(step, 6)
    known = np.linspace(0.008, 0.02, 6)
    jac = checks.check_jacobian(b.residual(known, 1e-3), (known * 1.01).reshape(-1, 1))
    print(f"Jacobian of the {'nitrogen' if step == 'N2' else 'steam'} bed against differences: ok = {jac['ok']}, below 1e-6 (here {jac['max_rel_error']:.1e})")
    assert jac["ok"] and jac["max_rel_error"] < 1e-6
print(f"most newton iterations in one stage: {B['bed_iterations']['N2']} (nitrogen), {B['bed_iterations']['steam']} (steam)")

# %% [markdown]
# ## Results
#
# ### In numbers

# %%
pc = {k: 100 * v for k, v in B.items() if k.startswith(("c7_", "c8_eta"))}
say("Best efficiency at 1500 °C, %, over the final oxygen pressure. Oxygen is removed by nitrogen (sweep) or by a pump.\n\n"
    "| case | sweep | pump |\n|---|---|---|\n"
    "| form that the drawn curves follow, swing 500 °C, 95 % of the oxidation | <<a:.1f>> | <<b:.1f>> |\n"
    "| equation as printed, same swing and same 95 % | <<c:.1f>> | <<d:.1f>> |\n"
    "| as printed, 95 %, best swing: <<s1:.0f>> °C (sweep), <<s2:.0f>> °C (pump) | <<e:.1f>> | <<f:.1f>> |\n"
    "| as printed, swing 500 °C, oxidation stopped at <<a1:.0f>> % (sweep), <<a2:.0f>> % (pump) | <<g:.1f>> | <<h:.1f>> |\n"
    "| as printed, gases cross the ceria without mixing, best swing: <<s3:.0f>> °C (sweep), <<s4:.0f>> °C (pump) | <<i:.1f>> | <<j:.1f>> |",
    a=pc["c7_sweep_drawn_500"], b=pc["c7_pump_drawn_500"], c=pc["c7_sweep_printed_500"], d=pc["c7_pump_printed_500"],
    e=pc["c7_sweep_printed_best"], f=pc["c7_pump_printed_best"], g=pc["c8_eta_sweep"], h=pc["c8_eta_pump"],
    i=pc["c7_sweep_limit_best"], j=pc["c7_pump_limit_best"], s1=B["swing_sweep_printed"], s2=B["swing_pump_printed"],
    s3=B["swing_sweep_limit"], s4=B["swing_pump_limit"], a1=100 * B["c8_alpha_sweep"], a2=100 * B["c8_alpha_pump"])

# %%
rows = [("as in the opening", "c6_most", "c6_least", "saved_least"), ("exact oxygen balance instead of S Eq. 24", "r_exact_most", "r_exact_least", "saved_exact"),
        ("ceria equilibrium of Bulfin (2019), Eq. 44", "r_eq44_most", "r_eq44_least", "saved_eq44"),
        ("swing 400 °C", "r_s400_most", "r_s400_least", "saved_s400"),
        (f"swing {B['swing_sbest']} °C, the best one with nitrogen (R6)", "r_sbest_most", "r_sbest_least", "saved_sbest"),
        ("80 % of the oxidation", "r_a80_most", "r_a80_least", "saved_a80"), ("90 % of the oxidation", "r_a90_most", "r_a90_least", "saved_a90"),
        ("98 % of the oxidation", "r_a98_most", "r_a98_least", "saved_a98"), ("reduction at 1400 °C, swing 500 °C", "r_t1400_most", "r_t1400_least", "saved_t1400"),
        ("reduction at 1600 °C, swing 500 °C", "r_t1600_most", "r_t1600_least", "saved_t1600")]
say("**How the numbers of the opening move.** Steam of the batch, printed equation over drawn form, and the steam that plug flow saves against the batch (the smaller of the values at the two pressures).\n\n"
    "| reading or condition | 1e-5 bar | 0.1 bar | steam saved by plug flow, % |\n|---|---|---|---|\n"
    + "\n".join(f"| {t} | {B[lo]:.2f} | {B[hi]:.2f} | {100 * B[sv]:.1f} |" for t, hi, lo, sv in rows)
    + "\n\nThe factor depends strongly on where the oxidation stops and on the swing, so both belong to the statement. At 80 % the saving is just below two thirds; "
    "at a swing of <<s:.0f>> °C and 1e-5 bar it is <<v:.0f>> %. At the best cycles of the table in R6 (1400 to 1600 °C, each at its best final oxygen pressure) it is <<lo:.1f>> to <<hi:.1f>> %.",
    s=B["swing_sbest"], v=100 * B["saved_sbest"], lo=100 * B["best_saved_least"], hi=100 * B["best_saved_most"])

# %% [markdown]
# ### R1. The cycle in three numbers

# %%
say("At 1500 °C and a swing of 500 °C, A Eq. 5 with $\\delta_{ox}$ in steam gives <<a:.2f>>, <<b:.2f>> and <<c:.2f>> mol of ceria per mole of hydrogen at $10^{-4}$, $10^{-5}$ and "
    "$10^{-6}$ bar. The paper prints 29, 19 and 12 (p. 1003). Every mole of these is heated and cooled in each cycle, which is why the yield matters.\n\n"
    "The heat capacity of ceria at 1500 °C is <<cp:.1f>> J/(mol K) with the exponents used here, and <<cq:.0f>> J/(mol K) with the printed ones.",
    a=B["c1_ceria_x4"], b=B["c1_ceria_x5"], c=B["c1_ceria_x6"], cp=CV["cp_CeO2_1773K"], cq=CV["cp_CeO2_1773K_as_printed"])

# %% [markdown]
# ### R2. The contact behind the integrals

# %%
fig, ax = plt.subplots(1, 2, figsize=(7.6, 1.9))
for a, title in zip(ax, ("batch: one composition at any time", "bed without mixing: a front moves through")):
    a.set(xlim=(0, 10), ylim=(0, 3), title=title)
    a.axis("off")
    a.annotate("", (1.9, 1.5), (0.2, 1.5), arrowprops=dict(arrowstyle="->"))
    a.annotate("", (9.8, 1.5), (8.1, 1.5), arrowprops=dict(arrowstyle="->"))
    a.text(0.1, 1.85, "gas in")
    a.text(8.2, 1.85, "gas out")
ax[0].add_patch(plt.Rectangle((2, 0.6), 6, 1.8, fc="#cfe3f1", ec="k"))
ax[0].text(5, 1.5, "same $\\delta$ everywhere,\ngas leaves in equilibrium with it", ha="center", va="center")
ax[1].imshow(np.tanh(np.linspace(-3, 3, 200))[None, :], extent=(2, 8, 0.6, 2.4), cmap="Blues", aspect="auto", vmin=-2, vmax=3)
ax[1].text(5, 1.5, "gas leaves in equilibrium with\nthe ceria at the outlet", ha="center", va="center")
plt.tight_layout()
plt.show()
say("The integrals of S Eqs. 11 and 26 have one composition at a time: the gas of each moment is in equilibrium with all of the ceria. That is a batch of one composition, which changes in time. It is not one continuous stirred stage at the end state, which would need "
    "<<a:.1f>> (nitrogen) and <<b:.1f>> (steam) times the counter-current amount at $10^{-3}$ bar.\n\n"
    "Computed so, with 1 ppm of oxygen in the nitrogen, S Fig. 1 (<<n1>> points) and the solid curves of S Fig. 2 (<<n2>> points) are redrawn within <<d1:.4f>> and <<d2:.4f>> in $\\log_{10}$. So "
    "these figures follow from the printed ceria equilibrium, the splitting of steam and CO$_2$, and the nitrogen integral.",
    a=CV["one_stage_N2_over_ct_x3.0"], b=CV["one_stage_steam_over_ct_x3.0"], n1=B["n_s1"], n2=B["n_s2"], d1=B["c2_fig1"], d2=B["c2_fig2"])

# %% [markdown]
# ### R3. Which hydrogen equilibrium the drawn curves follow
#
# The exponent of S Eq. 22 has four places for a temperature: in $\Delta G_{ws}(T_1)$, in the $RT_2$ before the logarithm, in $P_{O_2}(\delta, T_3)$ and in the denominator $RT_4$.
# Each is given $T_{ox}$ or $T_{rd}$, which makes 16 forms, and each form is scored on the eight solid and dashed curves of S Figs. 3 and 4. No constant is fitted.

# %%
label = {M.AS_DRAWN: "whole exponent over RT_rd: **as drawn**", M.AS_PRINTED: "**as printed**", (0, 1, 0, 1): "RT_rd under the free energy only"}
nm = ("T_ox", "T_rd")
txt = []
for f_, w_ in sorted(B["worst"].items(), key=lambda q: q[1] if q[0] != M.AS_PRINTED else 0.01):
    shown = f"{w_:.4f}" if f_ != M.AS_PRINTED else f"{B['c3_printed_95_steam']:.2f} (steam), {B['c3_printed_95_co2']:.2f} (CO2), at 95 % only"
    txt.append(f"| {' | '.join(nm[i] for i in f_)} | {shown} | {label.get(f_, '')} |")
say("Largest deviation in $\\log_{10}$ over <<n>> points:\n\n| $T_1$ | $T_2$ | $T_3$ | $T_4$ | largest deviation | |\n|---|---|---|---|---|---|\n" + "\n".join(txt)
    + "\n\nThe other eight forms, with $P_{O_2}(\\delta, T_{rd})$, have no positive net hydrogen at the end of the oxidation in at least <<e>> of the <<n>> points. "
    "One form follows all curves, within <<d:.4f>>. Of the others that can be scored at every point the best misses by <<b:.2f>>; the printed form, scored at 95 % of the oxidation only, misses by <<p:.2f>> (steam). At complete oxidation it asks for steam without bound (R4), so a deviation there has no meaning.\n\n"
    "Changing the subscript under $\\Delta G_{ws}$ in Eq. 22 alone is another formula, and misses by up to <<r:.2f>>. A test needs a temperature swing: below 30 °C the forms differ little (break table).",
    n=B["n_forms"], e=B["c3_empty_least"], d=B["c3_drawn_all"], b=B["c3_next_best"], p=B["c3_printed_95_steam"], r=B["worst"][0, 1, 0, 1])

# %%
cyc = M.Cycle(C0)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
pts = SI[(SI.figure == "S3") & (SI.curve == "Pf1e-5 alpha0.95")]
sw = np.linspace(1, float(pts.x.max()), 120)
for form, col, ls, lab in ((M.AS_DRAWN, BLUE, "-", "RT at the reduction temperature,\nwhole exponent"), (M.AS_PRINTED, ORANGE, "--", "as printed, RT at the\noxidation temperature")):
    v = []
    for s in sw:
        _, end, rd = cyc.state(M.T15, M.T15 - s, 5)
        v.append(M.steam_batch(cyc.net_fuel(M.T15 - s, M.T15, form), rd, end) / (rd - end))
    ax[0].semilogy(sw, v, ls, color=col, label=lab)
ax[0].plot(pts.x[::3], 10 ** pts.y[::3], "ko", ms=3, label="drawn in the paper")
ax[0].set(xlabel="temperature swing, °C", ylabel="mol steam per mol hydrogen", title="Steam, $10^{-5}$ bar (S Fig. 3, VECTOR)", ylim=(0.25, 900))
ax[0].legend(fontsize=7.5)
xx = np.linspace(0.3, 5, 48)
for a, fig_, title, how in ((ax[1], "6", "Efficiency with nitrogen (A Fig. 6, DIGITISED)", "sweep"), (ax[2], "10", "Efficiency with a pump (A Fig. 10, DIGITISED)", "pump")):
    for cv_ in ("Trd1600", "Trd1500", "Trd1400"):
        q = ART[(ART.figure.astype(str) == fig_) & (ART.curve == cv_)]
        a.plot(q.x, 100 * q.eta, "ko", ms=3)
        for steam, col, ls in (("drawn", BLUE, "-"), ("printed", ORANGE, "--")):
            e = [100 * M.figure_value(cyc, fig_, cv_, x, steam) for x in xx]
            a.plot(xx, e, ls, color=col)
            if steam == "drawn":
                i = int(np.argmax(e))
                a.annotate(cv_[3:] + " °C", (xx[i], e[i]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)
    a.set(xlabel="$-\\log_{10}$ of the final oxygen pressure, bar", ylabel="efficiency, %", title=title, ylim=(0, None))
for a in ax:
    a.title.set_fontsize(8.5)
fig.suptitle("Figure 1. The drawn curves follow if RT in the whole exponent is taken at the reduction temperature (95 % of the oxidation)", fontsize=9.5)
plt.tight_layout()
plt.show()

# %%
fig, ax = plt.subplots(1, 4, figsize=(12, 3.1))
grids = {"7": np.linspace(95, 880, 40), "8": np.linspace(60, 690, 40), "11": np.linspace(0.3, 5.8, 45)}
for a, fig_, xl in ((ax[0], "7", "temperature swing, °C"), (ax[1], "8", "temperature swing, °C"), (ax[2], "11", "$-\\log_{10}$ P, bar")):
    for cv_ in ART[ART.figure.astype(str) == fig_].curve.unique():
        q = ART[(ART.figure.astype(str) == fig_) & (ART.curve == cv_)]
        a.plot(q.x, 100 * q.eta, "ko", ms=3)
        for steam, col, ls in (("drawn", BLUE, "-"), ("printed", ORANGE, "--")):
            a.plot(grids[fig_], [100 * M.figure_value(cyc, fig_, cv_, x, steam) for x in grids[fig_]], ls, color=col, lw=1)
    a.set(xlabel=xl, ylabel="efficiency, %", title=f"A Fig. {fig_} (DIGITISED)", ylim=(0, None))
for t_ in (1400, 1500, 1600):
    q = SI[(SI.figure == "S5") & (SI.curve == f"Trd{t_}") & (SI.x > 0.02)]
    ax[3].plot(q.x[::3], 100 * q.y[::3], "ko", ms=3)
    for steam, col, ls in (("drawn", BLUE, "-"), ("printed", ORANGE, "--")):
        ax[3].plot(q.x, [100 * cyc.efficiency(t_ + M.C2K, 500.0, x, "sweep", steam=steam, gas="CO2") for x in q.x], ls, color=col, lw=1)
ax[3].set(xlabel="$-\\log_{10}$ of the final oxygen pressure", ylabel="efficiency, %", title="S Fig. 5, CO$_2$ (VECTOR)", ylim=(0, None))
fig.suptitle("Figure 2. The other efficiency figures (three curves each: 1400 to 1600 °C, in A Fig. 8 $10^{-3}$ to $10^{-5}$ bar): points as drawn, blue RT at the reduction temperature, orange dashed as printed", fontsize=9.5)
plt.tight_layout()
plt.show()
say("With this form, and nothing fitted, the efficiency curves follow as well:\n\n"
    "| figure | points | with RT at the reduction temperature | as printed |\n|---|---|---|---|\n"
    + "\n".join(f"| A Fig. {f} (rms) | {int((ART.figure.astype(str) == f).sum())} | {100 * B[f'c4_fig{f}_drawn']:.1f} % | {100 * B[f'c4_fig{f}_printed']:.0f} % |" for f in M.FIG_SETUP)
    + "\n| S Fig. 5, CO$_2$ (largest) | <<n>> | <<a:.2f>> % | <<b:.0f>> % |\n\n"
    "The deviations are relative to the drawn efficiency; the points of the article figures are read to about 2e-5 to 5e-5 in the efficiency, and the drawn curves are chords between nodes. "
    "The calculated efficiencies of the article figures lie <<lo:.1f>> to <<hi:.1f>> % above the drawn ones on average, more than the reading error; those of S Fig. 5 (CO$_2$) lie <<s5:.2f>> % above. "
    "The heating value of hydrogen and the heat of evaporation are not printed. With 44 instead of 40.65 kJ/mol for the second the rms deviations are <<w0:.1f>> to <<w1:.2f>> %, "
    "and the printed form still misses by <<w2:.0f>> to <<w3:.0f>> %. Why the curves follow this form is not established.\n\n"
    "**Statements in the text of the paper.** With 95 % instead of 75 % of the gas heat recovered, the best efficiency with nitrogen goes \"from approximately 4.5 to 5.5%\" and the best swing \"from around 500 to 400 °C\" (p. 1005): "
    "the drawn form gives <<e0:.1f>> to <<e1:.1f>> % and <<t0:.0f>> to <<t1:.0f>> °C, the printed equation <<e2:.1f>> to <<e3:.1f>> % and <<t2:.0f>> to <<t3:.0f>> °C. "
    "With a pump the paper prints three best efficiencies at 1500 °C: \"around 7.5%\" (p. 1006), 11 % with 60 % of the heat of the ceria and the oxidation recovered (p. 1007), and \"approximately 16%\" if the exponent of the pump line is also lowered from 0.54 to 0.27 (p. 1007). "
    "With swing and pressure free the drawn form gives <<m0:.1f>>, <<m1:.1f>> and <<m2:.1f>> %, the printed equation <<n0:.1f>>, <<n1:.1f>> and <<n2:.1f>> %. "
    "The isothermal comparison with a measurement (S p. 11) has no temperature swing, where the two forms are the same; its calculated CO fraction, printed as $7.3\\times10^{-3}$, is not reproduced here "
    "(<<d:.1e>> or <<e:.1e>> with $\\delta_{ox}$ in CO$_2$ or in steam). The oxygen fraction of the same comparison for the reduction, $2.0\\times10^{-4}$ (S p. 8), is reproduced: $2.1\\times10^{-4}$ with $\\delta_{ox}$ in CO$_2$.",
    n=B["n_s5"], a=100 * B["c4_s5_drawn"], b=100 * B["c4_s5_printed"], lo=100 * min(B["bias_drawn"]), hi=100 * max(B["bias_drawn"]), s5=100 * B["bias_s5_drawn"],
    w0=100 * B["rms44_drawn"][0], w1=100 * B["rms44_drawn"][1], w2=100 * B["rms44_printed"][0], w3=100 * B["rms44_printed"][1],
    e0=pc["c7_sweep_drawn_best"], e1=100 * B["eps95_drawn"][0], t0=B["swing_sweep_drawn"], t1=B["eps95_drawn"][1],
    e2=pc["c7_sweep_printed_best"], e3=100 * B["eps95_printed"][0], t2=B["swing_sweep_printed"], t3=B["eps95_printed"][1],
    **{f"{k}{i}": 100 * B[f"{n}_{how}"] for k, how in (("m", "drawn"), ("n", "printed")) for i, n in enumerate(("pump75", "pump11", "pump16"))},
    d=M.isothermal_co(cyc, "CO2"), e=M.isothermal_co(cyc, "H2O"))

# %% [markdown]
# ### R4. The two forms near complete oxidation, and a yardstick for the steam

# %%
say("Near complete oxidation the two forms differ most. At $\\delta_{ox}$ the net hydrogen fraction is <<a:.2e>> in the drawn form (swing 500 °C) and <<b:.1e>> in the printed form; "
    "the latter is $2x_{O_2}^2$, the remainder of an approximation in S Eq. 23.\n\n"
    "This decides the approach to complete oxidation. With the printed equation and the exact oxygen balance, a batch at $10^{-3}$ bar needs <<s2:.1f>>, <<s3:.1f>> and <<s4:.1f>> mol of steam at 99, 99.9 and 99.99 % of the oxidation: <<g:.2f>> mol more for every factor "
    "$e$ by which the rest shrinks, without bound. The drawn form reaches complete oxidation with <<c:.2f>> mol, <<q:.1f>> times its steam at 95 %. In both forms the last 5 % is expensive, as the paper notes: complete oxidation \"will require excessive amounts of oxidizer\" (p. 1003).\n\n"
    "**A yardstick for the steam.** For ceria that starts uniform at its reduction equilibrium, and gas from which no hydrogen or oxygen is separated, the printed equation sets a least amount of steam for any contact at 1000 °C and one pressure of 1 bar (proof below). "
    "With the printed equation the batch takes <<r1:.2f>> to <<r2:.2f>> times this amount (1500 °C, swing 500 °C, 95 % of the oxidation, 0.1 to $10^{-5}$ bar; R8).",
    a=B["c5_drawn"], b=B["c5_printed"], s2=B["steam_alpha0.99"], s3=B["steam_alpha0.999"], s4=B["steam_alpha0.9999"], g=B["steam_per_e"],
    c=B["steam_drawn_complete"], q=B["steam_drawn_complete"] / M.demands(cyc, 3.0)["drawn"], r1=B["c10_steam_least"], r2=B["c10_steam_most"])

# %% [markdown]
# *The proof in short.* Let $u$ be the oxygen that a portion of gas has given to ceria, per mole of steam fed, and $Y(\delta)$ its value in equilibrium with ceria of composition $\delta$; $Y$ rises with $\delta$. Take any
# $\delta^*$ between the end value $l$ and the start value $b$, and add up over all portions of gas (amounts $n_k$) and ceria (fractions $w_i$)
#
# $$S = \sum_k n_k \min(u_k, Y(\delta^*)) + \sum_i w_i \min(\delta_i, \delta^*).$$
#
# Mixing gas or ceria does not lower $S$, because $\min$ is concave. Oxygen goes from gas to ceria where $u < Y(\delta)$ and back where $u > Y(\delta)$, and neither lowers $S$. At the start $S = \delta^*$; at the end $S \le n\,Y(\delta^*) + l$.
# So $n \ge (\delta^* - l)/Y(\delta^*)$ for every $\delta^*$, and the largest value is the counter-current amount. It is a limit: any amount above it works with a finite contact.
#
# Each condition is needed. *One temperature and one pressure*: $Y$ depends on both, and ceria that is brought to another temperature or pressure can give oxygen back. *Uniform start*: if part of the ceria starts below $\delta^*$, $S$ starts lower.
# *No separation*: taking hydrogen or oxygen out of a gas that touches ceria afterwards renews it. *Each gas portion in internal equilibrium*: otherwise one number $u$ does not describe it. And the end must lie above $\delta_{ox}$: below it no amount of steam is enough.

# %% [markdown]
# ### R5. What it costs

# %%
xs, dem = B["xs"], B["demand"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].semilogy(xs, [q["printed"] for q in dem], "--", color=ORANGE, label="batch, as printed")
ax[0].semilogy(xs, [q["drawn"] for q in dem], "-", color=BLUE, label="batch, form that the drawn curves follow")
ax[0].semilogy(xs, [q["limit"] for q in dem], ":", color=GREEN, lw=2, label="no mixing, as printed")
ax[0].set(xlabel="$-\\log_{10}$ of the final oxygen pressure, bar", ylabel="mol steam per mol ceria", title="Steam at 1500 °C, swing 500 °C, 95 %")
ax[0].legend(fontsize=8)
parts = np.array([B["heat_drawn"], B["heat_printed"], B["heat_limit"]])
left = np.zeros(3)
for j, (lab, col) in enumerate((("reduction", "#56B4E9"), ("heating ceria", GREY), ("nitrogen", GREEN), ("steam", ORANGE))):
    ax[1].barh(range(3), parts[:, j], left=left, color=col, label=lab)
    left += parts[:, j]
ax[1].set(yticks=range(3), yticklabels=["as drawn", "as printed", "as printed,\nno mixing"], xlabel="heat, kJ per mol ceria", title="Heat of one cycle at $10^{-2.3}$ bar, with nitrogen")
ax[1].invert_yaxis()
ax[1].legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.18))
fig.suptitle("Figure 3. The printed equation asks for more steam; at $10^{-2.3}$ bar with nitrogen it is the largest heat of the cycle", fontsize=9.5)
plt.tight_layout()
plt.show()
say("The factor between the two forms falls steadily, at each of the <<k>> steps between 41 pressures, from <<a:.2f>> at 0.1 bar to <<b:.2f>> at $10^{-5}$ bar. "
    "At $10^{-2.3}$ bar with nitrogen (the best pressure is $10^{-<<x0:.2f>>}$ bar in the drawn form, $10^{-<<x1:.2f>>}$ bar as printed) the steam takes <<c:.1f>> of <<d:.1f>> kJ per mole of ceria as printed, and <<e:.1f>> of <<f:.1f>> kJ in the drawn form. "
    "The fuel is the same in both.",
    k=B["c6_falls"], a=B["c6_most"], b=B["c6_least"], c=B["steam_heat_printed"], d=B["total_heat_printed"], e=B["steam_heat_drawn"], f=B["total_heat_drawn"],
    x0=B["x_sweep_drawn"], x1=B["x_sweep_printed"])

# %% [markdown]
# ### R6. What to do with a batch

# %%
_jo = [M.maximise(lambda s: cyc.best_alpha(M.T15, s, h)[0], 560.0, 720.0, n=5, vectorised=False, xatol=1.0)[1] for h in ("sweep", "pump")]
_jo = [(s, cyc.best_alpha(M.T15, s, h)[1]) for s, h in zip(_jo, ("sweep", "pump"))]          # swing and end of the oxidation, both free
_to = [cyc.best_pressure(M.T15, B["advice_swing"][1500, h], h, alpha=B["advice_alpha"][1500, h])[0] for h in ("sweep", "pump")]
adv = "\n".join(f"| {t} °C | {h} | {100 * B['advice_alpha'][t, h]:.0f} % | {B['advice_swing'][t, h]:.0f} °C |" for t in (1400, 1500, 1600) for h in ("sweep", "pump"))
say("The paper sets the end of the oxidation at 95 % \"as this was approximately the optimal value\" and says that stopping sooner \"only reduced the yield without increasing the efficiency\"; it starts from a swing of 500 °C, \"close to the optimal value\" (p. 1005), and finds the best swing of the "
    "nitrogen cycle at \"around 500\" °C (the curves of A Fig. 7 peak at about 500, 550 and 600 °C for 1400, 1500 and 1600 °C). In the drawn form the best swings at 1500 °C are <<d1:.0f>> °C (sweep) and <<d2:.0f>> °C (pump), the best ends of the oxidation <<a1:.0f>> and <<a2:.0f>> %. With the printed equation:\n\n"
    "| reduction | oxygen removal | best end of the oxidation at a swing of 500 °C | best swing at 95 % |\n|---|---|---|---|\n" + adv
    + "\n\nAt 1500 °C stopping earlier gains <<g1:.2f>> (sweep) and <<g2:.2f>> (pump) percentage points over 95 %, at less hydrogen per cycle. The larger swing gains a little more, and with both free the best values are <<b1:.2f>> and <<b2:.2f>> %, "
    "hardly above it, with the oxidation ended at <<j1:.0f>> and <<j2:.0f>> % and swings of <<j3:.0f>> °C (sweep) and <<j4:.0f>> °C (pump). The two columns are alternatives: used together they give <<j5:.1f>> and <<j6:.1f>> %, less than the larger swing alone. Both save steam: stopping earlier leaves out the most diluted hydrogen, and colder ceria is in equilibrium with a gas that is richer in hydrogen. That stopping before equilibrium lowers the gas demand strongly is also found by Brendelberger et al. (2015, pp. 1017, 1018) for the nitrogen of the reduction. "
    "With the ceria equilibrium of Bulfin (2019), Eq. 44, the changes have the same direction: best ends of <<q1:.0f>> and <<q2:.0f>> %, best swings of <<q3:.0f>> and <<q4:.0f>> °C (sweep and pump, printed equation, 1500 °C).\n\n"
    "**Pump or sweep.** The paper concludes that pumps, \"with some improvements\", beat the sweep gas (p. 1006). At its prices this stands with either form and with unmixed gas: over 1400, 1500 and 1600 °C, three cases and two choices of the swing, the best efficiency with a pump is at least "
    "<<p:.2f>> times that with nitrogen in all <<m>> pairs.",
    j1=100 * _jo[0][1], j2=100 * _jo[1][1], j3=_jo[0][0], j4=_jo[1][0], j5=100 * _to[0], j6=100 * _to[1],
    a1=100 * CV["alpha_1500_sweep_drawn_dT500_best"], a2=100 * CV["alpha_1500_pump_drawn_dT500_best"],
    q1=100 * B["eq44_sweep"][0], q2=100 * B["eq44_pump"][0], q3=B["eq44_sweep"][1], q4=B["eq44_pump"][1],
    d1=B["swing_sweep_drawn"], d2=B["swing_pump_drawn"], g1=B["c8_gain_sweep"], g2=B["c8_gain_pump"], b1=100 * CV["eta_1500_sweep_printed_best_dT_and_alpha"],
    b2=100 * CV["eta_1500_pump_printed_best_dT_and_alpha"], p=np.floor(100 * B["c9_peak_ratio"]) / 100, m=B["n_pairs"])

# %% [markdown]
# ### R7. A bed with some mixing, both steps
#
# A fixed bed swept by gas is also the base case of Brendelberger et al. (2015, section 3.1), for the reduction with nitrogen and a front that moves along the bed. Here both steps are solved, and the mixing is varied.
# Test state: 1500 °C, swing 500 °C, $10^{-3}$ bar, 95 % of the oxidation. Each step starts from an even bed.

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for a, step, title in ((ax[0], "N2", "end of the reduction (nitrogen enters at 0)"), (ax[1], "steam", "end of the oxidation (steam enters at 0)")):
    for n, col in ((1, ORANGE), (10, GREY), (320, BLUE)):
        d = B["bed_state"][step, n]
        a.stairs(d, np.linspace(0, 1, n + 1), color=col, baseline=None, lw=1.8, label=f"{n} cell{'s' if n > 1 else ''}")
    a.set(xlabel="position in the bed", ylabel="$\\delta$", title=title)
    a.legend(fontsize=8)
fig.suptitle("Figure 4. Composition along the bed when its mean reaches the end value of the batch", fontsize=9.5)
plt.tight_layout()
plt.show()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for a, step, title in ((ax[0], "N2", "nitrogen"), (ax[1], "steam", "steam")):
    v = B[f"cells_{step}"]
    a.semilogx(list(v), list(v.values()), "o-", color=BLUE, label="N stirred cells in series (pymrm)")
    a.axhline(CV[("N2_batch" if step == "N2" else "steam_printed") + "_x3.0"], ls="--", color=ORANGE, label="batch (integral)")
    a.axhline(B[f"limit_{step}"], ls=":", lw=2, color=GREEN, label="ideal counter-current flow")
    a.set(xlabel="number of cells N", ylabel="mol per mol ceria", title=title, ylim=(0, None))
    a.legend(fontsize=8)
fig.suptitle("Figure 5. Ten cells already bring most of the saving", fontsize=9.5)
plt.tight_layout()
plt.show()
say("| cells | nitrogen, mol/mol ceria | times less than the batch | steam, mol/mol ceria | times less than the batch |\n|---|---|---|---|---|\n"
    + "\n".join(f"| {n} | {B['cells_N2'][n]:.4f} | {B['cells_N2'][1] / B['cells_N2'][n]:.2f} | {B['cells_steam'][n]:.4f} | {B['cells_steam'][1] / B['cells_steam'][n]:.2f} |" for n in C0.bed_cells)
    + "\n\n320 stirred cells in series still need <<a:.1f>> % more nitrogen and <<b:.1f>> % more steam than the limit; extrapolated to infinitely many cells with $1 + (A + B\\ln N)/N$ through $N$ = 80, 160 and 320, the bed needs the counter-current amount within <<c:.2f>> %.\n\n"
    "In a cycle the steam meets the uneven bed that the nitrogen leaves. With 40 cells this changes the steam by <<d:+.2f>> % when the steam enters on the nitrogen side, and by <<e:+.2f>> % from the other side. "
    "This is one half cycle after an even start, not a cyclic steady state.\n\n"
    "**The number of time steps.** At 1500 °C, a swing of 640 °C and $10^{-5}$ bar the steam step needs, in units of the limit: "
    + "; ".join(f"{n} cells with {k} steps {'no result, the function raises' if v is None else format(v, '.3f')}" for (n, k), v in B["steps"].items()) + ".",
    a=100 * B["excess320_N2"], b=100 * B["excess320_steam"], c=np.ceil(1e4 * max(abs(B["c11_N2"]), abs(B["c11_steam"]))) / 100, d=100 * B["uneven_same"], e=100 * B["uneven_other"])

# %% [markdown]
# ### R8. Both gases without mixing

# %%
fl = lambda k: f"{min(B[k]):.2f} to {max(B[k]):.2f}"   # noqa: E731
say("At 1500 °C, a swing of 500 °C and 95 % of the oxidation, plug flow needs <<a:.2f>> to <<b:.2f>> times less steam (final oxygen pressure 0.1 to $10^{-5}$ bar) and <<c:.2f>> to <<d:.2f>> times less nitrogen ($10^{-2}$ to $10^{-5}$ bar; <<c1:.2f>> at 0.1 bar) than the batch. "
    "With the best swing the efficiencies become <<e:.2f>> % (sweep, both gases unmixed) and <<f:.2f>> % (pump, steam unmixed). Under the conditions of R4 no scheme needs less steam; the same proof with $X(\\delta) - X_{in}$ for $Y(\\delta)$ holds for the nitrogen at 1500 °C.\n\n"
    "**What would make the unmixed sweep as cheap as the pump.** At equal state it takes at least <<g:.1f>> times the heat of the pump line of the paper (least value over 0.1 < x < 5, three temperatures).\n\n"
    "| change | sweep heat over pump heat, least value at 1400 to 1600 °C |\n|---|---|\n"
    "| none | " + f"{min(B['heat_ratio'].values()):.2f} to {max(B['heat_ratio'].values()):.2f}" + " |\n"
    "| nitrogen for 5 instead of 15 kJ electric per mol | " + fl("flip_5kj") + " |\n"
    "| pump efficiency 0.15 at every pressure (\"not realistic\", p. 1005) | " + fl("flip_eta15") + " |\n"
    "| pump efficiency from the pump points of A Fig. 9 (DIGITISED) | " + fl("flip_points") + " |\n"
    "| nitrogen free, but heated | " + fl("flip_free") + " |\n\n"
    "At $10^{-3}$ bar and 1500 °C the two cost the same when a mole of nitrogen costs <<p:.1f>> kJ of heat, its heating included, instead of <<q:.1f>> kJ. "
    "Heating it alone takes <<w:.1f>> kJ with 75 % recovery, so cheaper nitrogen is not enough at this pressure. The ratios below 1 for free nitrogen are least values over the pressure, near <<p0:.2f>> bar; with sweep and pump each at its best pressure the pump still gives "
    "<<z1:.1f>> % against <<z0:.1f>> % (1500 °C, swing 500 °C, gases unmixed).\n\n"
    "At $10^{-5}$ bar the pump line of the paper is \"almost an order of magnitude higher than the actual efficiency of the pumps investigated\" (p. 1006).",
    a=B["c10_steam_least"], b=B["c10_steam_most"], c=B["c10_n2_least"], d=B["c10_n2_most"], c1=B["n2_ratio_x1"], e=pc["c7_sweep_limit_best"], f=pc["c7_pump_limit_best"],
    g=B["c9_heat_ratio"], p=B["flip_price"] / 1e3, q=cyc.nitrogen_heat(M.T15) / 1e3, w=B["heating_n2"] / 1e3,
    p0=np.mean(B["free_p"]), z1=pc["c7_pump_limit_500"], z0=100 * B["free_sweep"])

# %% [markdown]
# ## Validation
#
# - **Check table.** Every row was reproduced before the first result. The bed rows are a second route (Radau in $\ln n$ against the pymrm bed); they share the equations and the cell balance. Inside the check script the integrals and $\ln K$ have two routes each.
#   Rows for vacancies, heat capacities, scores against curves and the ceria equilibrium of Bulfin (2019), Eq. 44, have one route and guard the transcription.
# - **Limits of the bed.** One cell against the batch integral and infinitely many cells against the one-line maximum, printed below. The first is an identity of the model; the second is a theorem (plug flow equals counter-current flow for a uniform start) and tests the operators.
# - **Orders** are self-convergence orders of the demand in the number of time steps, from three levels.
# - **Published limits.** Eq. 8 of Brendelberger et al. (2015) for nitrogen that enters at the final oxygen pressure, and Fig. 9 of Bulfin (2019).

# %%
for step, word in (("N2", "nitrogen"), ("steam", "steam")):
    o = B[f"orders_{step}"]
    one = CV[("N2_batch" if step == "N2" else "steam_printed") + "_x3.0"]
    print(f"{word:9s} one cell against the batch integral: below 1e-5 (here {abs(B[f'cells_{step}'][1] / one - 1):.1e}); "
          f"infinitely many cells over the limit: {1 + B[f'c11_{step}']:.6f}")
    print(f"{'':9s} against the Radau rows, 10 values of N: below 2e-5 (here {B[f'c12_gap_{step}']:.1e})")
    print(f"{'':9s} orders in the time step: {', '.join(f'N={n}: {q:.3f}' for n, q in o.items())}")
    print(f"{'':9s} last change with the time step over its round-off: above 1e3 (here {B[f'c12_resolved_{step}']:.0e})")
print(f"Eq. 8 of Brendelberger et al., gas entering at 1e-2, 1e-3 and 1e-4 bar: below 1e-4 (here {B['eq8_gap']:.1e}); the pinch then sits at the gas inlet")
print(f"Bulfin (2019), Fig. 9, 1 mol sweep per mol ceria, 1550 C: most vacancies per Ce {B['d19_cocurrent']:.4f} cocurrent, {B['d19_counter']:.4f} countercurrent;")
print(f"  the figure reads {2 * B19.kappa_max[0]:.4f} and {2 * B19.kappa_max[1]:.4f} (DIGITISED)")

# %% [markdown]
# ### Claims and break table
#
# Each claim below is registered with its check. The break table puts in one defect or one competing reading at a time and shows which claims fail.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("c1_ceria_x4", "value", V(1e-6)), ("c1_ceria_x5", "value", V(1e-6)), ("c1_ceria_x6", "value", V(1e-6)),
    ("c1_rounded", "exact", dict(margin=B["c1_margin"], min_margin=0.01, note="of 3 that round to the printed 29, 19, 12")),
    ("c2_fig1", "bound", dict(max=0.003, basis=CH, note="log10, 148 points, VECTOR")),
    ("c2_fig2", "bound", dict(max=0.003, basis=CH, note="log10, 165 points, VECTOR")),
    ("c3_drawn_all", "bound", dict(max=0.003, basis=CH, note="log10, 538 points of S Figs. 3 and 4, VECTOR")),
    ("c3_next_best", "bound", dict(min=0.5, basis=CH, note="log10, best of the other 15 forms with a value at every point")),
    ("c3_within", "exact", dict(margin=B["c3_margin"], min_margin=0.1, note="of 16 forms within 0.003 at every point")),
    ("c4_s5_drawn", "bound", dict(max=0.01, basis=CH, note="largest relative deviation, S Fig. 5, VECTOR")),
] + [(f"c4_fig{f}_drawn", "bound", dict(max=0.02, basis=CH, note=f"relative rms, A Fig. {f}, DIGITISED")) for f in M.FIG_SETUP] + [
    ("c4_rms_least_drawn", "value", V(1e-3)), ("c4_rms_most_drawn", "value", V(1e-3)),
    ("c4_rms_least_printed", "value", V(1e-4)), ("c4_rms_most_printed", "value", V(1e-4)), ("c4_s5_printed", "value", V(1e-4)),
    ("c5_drawn", "bound", dict(min=1e-4, basis=CH, note="net hydrogen fraction at delta_ox, swing 500 C")),
    ("c5_printed", "bound", dict(max=1e-9, basis="theory", note="identity: 2 x_O2^2, remainder of S Eq. 23")),
    ("steam_per_e", "value", V(1e-4)),
    ("c6_least", "value", V(1e-6)), ("c6_most", "value", V(1e-6)),
    ("c6_falls", "exact", dict(margin=B["c6_fall_margin"], min_margin=0.01, note="of 40 steps between 41 pressures")),
    ("saved_least", "bound", dict(min=2 / 3, basis=CH, note="steam saved by plug flow at 95 %, least over 41 pressures")),
    ("steam_heat_printed", "value", V(1e-6)), ("steam_heat_drawn", "value", V(1e-6)), ("total_heat_printed", "value", V(1e-6)),
] + [(f"c7_{h}_{c}_{e}", "value", V(1e-3)) for h in ("sweep", "pump") for c in M.CASES for e in ("500", "best")] + [
    ("swing_sweep_printed", "value", V(5e-3)), ("swing_pump_printed", "value", V(5e-3)),
    ("c8_eta_sweep", "value", V(1e-3)), ("c8_eta_pump", "value", V(1e-3)),
    ("c8_alpha_sweep", "bound", dict(min=0.78, max=0.87, basis=CH, note="best completed fraction, swing 500 C")),
    ("c8_alpha_pump", "bound", dict(min=0.78, max=0.87, basis=CH, note="the same with a pump")),
    ("c8_gain_sweep", "bound", dict(min=0.8, basis=CH, note="percentage points over 0.95")),
    ("c8_gain_pump", "bound", dict(min=0.8, basis=CH, note="percentage points over 0.95")),
    ("advice_alpha_most", "bound", dict(max=0.95, basis=CH, note="best completed fraction, largest of 6 (1400 to 1600 C, sweep and pump); the paper: 0.95")),
    ("advice_swing_least", "bound", dict(min=500.0, basis=CH, note="best swing, smallest of the same 6; the paper: about 500 C")),
    ("best_saved_least", "bound", dict(min=2 / 3, basis=CH, note="steam saved by plug flow at the 12 best cycles of R6, least")),
    ("c9_peak_ratio", "bound", dict(min=1.3, basis=CH, note="pump over sweep, least of 18 pairs")),
    ("c9_heat_ratio", "bound", dict(min=3.0, basis=CH, note="counter-current sweep heat over pump heat, 3 temperatures")),
    ("flip_price", "value", V(1e-4)),
    ("flip_5kj_least", "bound", dict(min=1.0, basis=CH, note="the same with nitrogen for 5 kJ electric")),
    ("flip_eta15_least", "bound", dict(min=1.0, basis=CH, note="the same with a pump efficiency of 0.15")),
    ("flip_points_least", "bound", dict(min=1.0, basis=CH, note="the same with the pump points of A Fig. 9, DIGITISED")),
    ("flip_free_most", "bound", dict(max=1.0, basis=CH, note="the same with free but heated nitrogen, largest of 3")),
    ("c10_n2_least", "bound", dict(min=2.4, max=2.6, basis=CH, note="batch over counter-current, x 2 to 5")),
    ("c10_n2_most", "bound", dict(min=2.4, max=2.6, basis=CH, note="the same, largest")),
    ("c10_steam_least", "bound", dict(min=3.5, max=3.8, basis=CH, note="batch over counter-current, x 1 to 5")),
    ("c10_steam_most", "bound", dict(min=3.5, max=3.8, basis=CH, note="the same, largest")),
    ("c11_N2", "bound", dict(min=-5e-4, max=5e-4, basis=CH, note="infinitely many cells over the limit, less 1")),
    ("c11_steam", "bound", dict(min=-5e-4, max=5e-4, basis=CH, note="the same for steam")),
    ("excess320_N2", "value", V(1e-2)), ("excess320_steam", "value", V(1e-2)),
] + [(f"saving_{s}_{n}", "value", V(1e-3)) for s in ("N2", "steam") for n in (2, 10, 320)] + [
] + [(f"c12_gap_{s}", "bound", dict(max=2e-5, basis="tolerance", note="pymrm bed against Radau, 10 values of N")) for s in ("N2", "steam")] + [
] + [(f"c12_order_{e}_{s}", "bound", dict(min=1.9, max=2.1, basis="theory", note="self-convergence in the time step, 10 values of N")) for s in ("N2", "steam") for e in ("least", "most")] + [
] + [(f"c12_resolved_{s}", "bound", dict(min=1e3, basis="tolerance", note="last change over 400 eps")) for s in ("N2", "steam")] + [
    ("uneven_same", "value", V(1e-2)), ("uneven_other", "value", V(1e-2)),
    ("c13_cocurrent", "bound", dict(max=0.02, basis=CH, note="Fig. 9 of Bulfin (2019), DIGITISED")),
    ("c13_counter", "bound", dict(max=0.02, basis=CH, note="the same, countercurrent")),
] + [
    ("eq8_gap", "bound", dict(max=1e-4, basis="theory", note="nitrogen limit against Eq. 8 of Brendelberger et al.")),
] + [(f"r_{k}_{e}", "value", V(1e-4)) for k in ("exact", "eq44", "s400", "sbest", "a80", "a90", "a98", "t1400", "t1600") for e in ("most", "least")]


def register(name, kind, opt):
    """Register one claim from the results."""
    v = B[name]
    if kind == "exact":
        claims.exact(name, int(v), **opt)
    else:
        getattr(claims, kind)(name, float(v), **opt)


for s_ in SPEC:
    register(*s_)
claims.says("2.8", "c6_least")
claims.says("8.5", "c6_most")
claims.says("0.8 %", "c4_rms_least_drawn")
claims.says("1.5 %", "c4_rms_most_drawn");   # the semicolon keeps the notebook from echoing the result

# %%
two_cells = dict(bed_cells=(2, 10))
ROWS = [  # (label, configuration, studies rerun, claims scored: None for all)
    ("pressure exponent 0.25 for 0.217 in A Eq. 5", replace(C0, exponent=0.25), ("yields", "zero", "factor", "least", "flips", "advice", "readings"), None),
    ("heat capacities left out of ln K", replace(C0, heat_capacities=False), ("si12", "forms"), None),
    ("oxygen-free nitrogen", replace(C0, feed=0.0), ("si12",), None),
    ("drawn form replaced by the printed one", replace(C0, drawn=M.AS_PRINTED), ("forms", "figures", "zero", "factor", "least"), None),
    ("RT_rd under the free energy only", replace(C0, drawn=(0, 1, 0, 1)), ("forms",), None),
    ("forms scored on swings up to 30 C only", replace(C0, most_swing=30.0), ("forms",), None),
    ("printed form replaced by the drawn one", replace(C0, printed=M.AS_DRAWN), ("figures", "zero", "factor", "alpha", "heat", "advice", "readings"), None),
    ("oxidation to 80 % instead of 95 %", replace(C0, alpha=0.8), ("factor",), None),
    ("heat of the steam left out", replace(C0, steam_heat=0.0), ("efficiency", "heat"), None),
    ("nitrogen free but heated", replace(C0, n2_price=0.0), ("pump", "flips"), None),
    ("nitrogen free and not heated", replace(C0, n2_price=0.0, n2_heated=False), ("pump",), None),
    ("no heat recovered from the gases", replace(C0, eps_gas=0.0), ("flips",), None),
    ("batch replaced by one continuous stirred stage", replace(C0, one_stage=True), ("factor",), None),
    ("100 ppm of oxygen in the nitrogen of the bed", None, ("bed",), None),
    ("hydrogen of pure steam not subtracted in the bed", replace(C0, subtract=False, bed_cells=(80, 160, 320), bed_sides=("steam",)), ("bed",), None),
    ("backward Euler, 2 and 10 cells", replace(C0, gamma=1.0, **two_cells), ("bed",), None),
    ("last refinement of the time step left out", replace(C0, bed_steps=(100, 200, 200), **two_cells), ("bed",), ("c12_resolved_N2", "c12_resolved_steam")),
    ("ceria mixed between the two steps", replace(C0, even_start=True), ("uneven",), None),
    ("2019 case: endless sweep instead of the pinch", replace(C0, pinch=False), ("2019",), None),
    ("2019 case: kappa = 2 delta as printed", replace(C0, kappa_as_printed=True), ("2019",), None),
    ("Eq. 8: gas enters at half the final oxygen pressure", replace(C0, brend_feed=0.5), ("eq8",), None),
]
claims.define_rows([r_[0] for r_ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only, scored in ROWS:
    Db = DIRTY if cfg is None else M.run(cfg, only, DATA)
    for name, kind, opt in SPEC:
        if name in Db and (scored is None or name in scored):
            BREAK.append((row, name, float(Db[name]), claims.breaks(row, name, float(Db[name]))))
TIMES["break table"] = time.time() - _s
print(f"{'injected defect or competing reading':<54} {'failed':>6}  examples (claim: value with the defect)")
for r_ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_[0] and c_]
    print(f"{r_[0]:<54} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(sorted(set(claims.metrics) - _caught)) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items() if v > 0.5) + ")")

# %% [markdown]
# **What the page does not claim.** Why the drawn curves follow this form of the exponent. Reactor sizes, rates of oxygen exchange or isothermal cycles. That a vacuum pump is cheaper in practice: the pump line is the paper's, and leakage and pressure drop are absent.
# The paper finds that a sweep gas beside the pump "only reduced the efficiency" (p. 1006); this was not calculated here. Anything new about counter-current flow, about stopping early or about a best swing as ideas.

# %% [markdown]
# ## What pymrm adds
#
# The bed of R7: both steps as a transient bed with partial mixing between the batch and the counter-current limit, for which this page has no closed form. pymrm supplies the upwind convection, the divergence, `newton` with the exact Jacobian, and the checks. The rest of the page is quadrature
# and one-line maxima with NumPy and SciPy.
#
# Beside the paper, the page adds a form of the exponent that its curves follow, and, with its printed equation, the efficiencies, the best end of the oxidation, the best swing and the steam saved by a bed without mixing.
# That such a bed saves gas is not new: Brendelberger et al. (2015) for the reduction, and Li et al. (2018), not read here, for both steps according to Bulfin (2019).

# %% [markdown]
# ## Reuse
#
# - **Another oxygen carrier.** Give its own equilibrium to `sweep_batch` and `sweep_limit` (oxygen per mole of sweep gas as a function of $\delta$) and to `steam_batch` and `steam_limit` (net fuel per mole of oxidiser). The functions raise when the end state is out of reach or
#   the states are swapped; between the two states the functions must be positive, which is not checked. `test_model.py` runs them on two carriers with a closed form; for an oxygen pressure that goes as $\delta^{-m}$ (small pressures, oxygen-free sweep gas, start at a very small number of vacancies, 1e-9 in the test; 0 raises) the batch needs $(1 + 1/m)^m$ times the counter-current amount.
# - **Test the end state of your own model.** At the state that is in equilibrium with the fresh gas, the net product is zero; evaluate it there before the integral of the demand.
# - **Choose the end of the oxidation and the swing with your own steam heat.** `Cycle.best_alpha` and `Cycle.best_swing` search final oxygen pressures from 0.1 to $10^{-5}$ bar. The values in R6 hold for 75 % recovery of the gas heat; with 95 % the best end of the oxidation at 1500 °C moves closer to 95 % and the best swing becomes smaller (the paper reports the same shift of the swing, from around 500 to 400 °C, p. 1005).
# - **How much mixing can be allowed.** `TwoSteps(cycle, T_rd, T_ox, x).run(step, N, steps)` gives the demand of $N$ cells and the bed at that moment, with both temperatures in kelvin, `x` = $-\log_{10}$ of the final
#   oxygen pressure in bar, and `step` "N2" or "steam". Compare two numbers of steps: at a large swing and a low final pressure, few steps are inaccurate or make the function raise (example at the end of R7). The batch and the limit need no bed.
# - **Related pages:** `J1.12` (purge that regenerates a bed), `J1.13` (counter-current contact and its pinch), `J1.9` (fronts of several components), `I1.8` (an oxygen carrier limited by rates), `I1.9` (equilibrium in a reacting bed). Here the pinch lies inside the bed, in both steps, and each gas has a price in heat.
#
# **References.** Bulfin et al., Energy & Fuels 29 (2015) 1001-1009, doi 10.1021/ef5019912, with Supporting Information. Brendelberger, Roeb, Lange and Sattler, Solar Energy 122 (2015) 1011-1022, doi 10.1016/j.solener.2015.10.036.
# Bulfin, Phys. Chem. Chem. Phys. 21 (2019) 2186-2195, doi 10.1039/C8CP07077F. Lidor and Bulfin, Solar Compass 11 (2024) 100077, doi 10.1016/j.solcom.2024.100077.
# Cited, not read: Li et al., Energy & Fuels 32 (2018) 10838-10847, doi 10.1021/acs.energyfuels.8b02081, and 10848-10863, doi 10.1021/acs.energyfuels.8b02082.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

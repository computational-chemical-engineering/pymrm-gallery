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
# title: "Tang, Bao and Skyllas-Kazacos (2011): where vanadium crossover leaves the capacity of a flow battery"
# description: "The leak model of a vanadium flow battery, followed past the cycles the paper simulates: from equal tanks the membrane that leaks least, Selemion AMV, fades slowest at first and ends worst, while two leakier membranes settle at a level. With the balance that explains it and the cycles between remixings."
# categories: [sec:J, struct:S1, tier:T1, data:tier6]
# date: 2026-12-24
# ---
#
# # Tang, Bao and Skyllas-Kazacos (2011): where vanadium crossover leaves the capacity of a flow battery
#
# **Catalog ID:** `J3.21` · **Structures:** `S1` · **Tier:** T1
#
# A vanadium flow battery loses capacity when vanadium ions leak through its membrane (crossover) and pile up in one tank.
# **In the leak model of Tang, Bao and Skyllas-Kazacos (2011), run from equal tanks at 60 mA/cm² between 1.7 V (charged) and 1.1 V (discharged) but past its 200
# cycles, the membrane that leaks least, Selemion AMV, fades slowest at first and ends worst: its capacity runs down towards zero, while the two leakier membranes
# settle, near 85 % of the first cycle for Selemion CMV and near 89 % for Nafion 115.**
# The paper shows the slow start of AMV, its lowest capacity at cycle 200 and the role of the relative leak coefficients, says the other two reach or approach a steady state
# (pp. 10741 to 10743) and expects one for AMV later (p. 10742); the levels, and that AMV has none above zero, are worked out here.
# From equal tanks, the coefficient ratios of AMV make the negative tank lose vanadium at every state of charge, current and voltage limit, so the loss goes on until the capacity is zero.
# The model has diffusion only and one set of measured coefficients; in a real cell the current and the water also carry vanadium and can reverse its direction, so this is no
# advice on choosing membranes.
#
# **Remixing** is here a return to the start state; the charge that separates the electrolyte again is not counted. At 60 mA/cm² and 1.7/1.1 V the model stays at
# or above 95 % up to cycle 66 for AMV, 42 for Nafion 115 and 29 for CMV. Do not choose a membrane by this order: at 90 % Nafion 115 comes first (143, against 113 for AMV
# and 66 for CMV). At 20 mA/cm² and 95 % the counts are 15 for AMV, 8 for Nafion 115 and 6 for CMV. Random errors of 10 % in the coefficients change the order too: at 60 mA/cm² and
# 95 % AMV has the largest count in only about half of the draws.
#
# **Not in the model:** water transfer, migration and convection through the membrane. They can turn the direction of the
# net transfer: the model of Knehr et al. (2012, p. A1456), which has them, finds vanadium moving from the positive to the negative tank with Nafion 117,
# while the coefficients of that same membrane in the present model move it the other way (R3).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.8"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.21-tang-vanadium-crossover-capacity"  # equals the page directory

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
# Imports. pymrm (in model.py): newton, BlockLayout and checks. numpy: the exact route and the balances.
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
TIMES = {}
NAMES = {"CMV": "Selemion CMV", "AMV": "Selemion AMV", "N115": "Nafion 115"}


def say(text, **v):
    """Prose whose numbers are written by code (``<<name:fmt>>``), so they cannot drift."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# A vanadium flow battery holds V²⁺/V³⁺ in the negative tank and V⁴⁺/V⁵⁺ in the positive one. All four ions leak through the
# membrane, react with what they meet, and shift vanadium from one tank to the other. The capacity falls with the tank that runs
# short. Tang et al. put measured diffusion coefficients for three membranes into a mixed-tank model and simulated 200 cycles.
# They report 85.5 % (CMV), 81.2 % (AMV) and 89.4 % (Nafion 115) of the capacity left, and say that CMV and Nafion 115 reach or approach a steady state in that time
# (pp. 10741 to 10743). For AMV they expect one as well: concentrations and capacity "should reach a steady state after a certain number of
# charge–discharge cycles, although this is not observed within the 200 cycles simulated here" (p. 10742). No level is printed for it.
# This page asks where each cell ends.
#
# **What is already in print.** Tang et al. state that larger coefficients level off in fewer cycles (p. 10747), that the relative
# values set the direction of the accumulation (p. 10743) and matter for reaching a steady state (p. 10742), that the capacity with AMV declines much more slowly than with CMV at first and has still dropped more after 200 cycles (p. 10741), that its decline
# continues where CMV reaches a steady state (p. 10742), that other relative values of the coefficients could possibly give different trends even in the same order of diffusion rates (p. 10745, from extra simulations), and that remixing the tanks restores this loss (p. 10739). They propose the model for deciding when to remix (abstract, pp. 10738, 10747), without giving an interval. Knehr et al. (2012) say
# that the depleted half-cell limits the charging time (p. A1455), and report that the models before theirs explain the direction by the average coefficients of V²⁺ and V³⁺
# against those of V⁴⁺ and V⁵⁺ (p. A1456). Neyhouse et al. (2022, PDF pp. 10 and 11) compute capacities that approach a steady value for other redox couples,
# discuss remixing at a threshold, and cite experiments in which more selective membranes faded faster. The level formula, the
# condition for a level and the course of AMV after cycle 200 are derived on this page; they were not found in these three papers (Tang et al. read in full, the
# other two searched by words).

# %% [markdown]
# ## The published model
#
# Each tank is perfectly mixed and keeps its volume $V$. V²⁺ and V³⁺ that cross to the positive tank react by
# V²⁺ + 2 V⁵⁺ → 3 V⁴⁺ (3) and V³⁺ + V⁵⁺ → 2 V⁴⁺ (4); V⁵⁺ and V⁴⁺ that cross to the negative tank react by V⁵⁺ + 2 V²⁺ → 3 V³⁺ (6) and
# V⁴⁺ + V²⁺ → 2 V³⁺ (7), all at once (p. 10738; assumption 3, p. 10740). With membrane area $S$ and current $I$, Eq. 10 (p. 10740) reads, upper sign on charge:
#
# $$V\frac{dc_2}{dt} = \pm\frac{I}{F} - S(k_2c_2 + 2k_5c_5 + k_4c_4), \qquad V\frac{dc_3}{dt} = \mp\frac{I}{F} - S(k_3c_3 - 3k_5c_5 - 2k_4c_4),$$
# $$V\frac{dc_4}{dt} = \mp\frac{I}{F} - S(k_4c_4 - 3k_2c_2 - 2k_3c_3), \qquad V\frac{dc_5}{dt} = \pm\frac{I}{F} - S(k_5c_5 + 2k_2c_2 + k_3c_3).$$
#
# The cell voltage is Eq. 12 plus the ohmic drop on charge and minus it on discharge,
# $E = E_0' + (RT/F)\ln[c_2c_5/(c_3c_4)] \pm I R_c/A$. Charge ends at 1.7 V, discharge at 1.1 V. Side reactions
# multiply the charging current in the V²⁺ and V³⁺ balances by an efficiency factor $\eta$ (p. 10743).
#
# **Repairs and readings.** Each is scored in R1 on the paper's own results.
#
# - Eq. 10 prints the sign ± in front of all four currents. Vanadium would then be made on charge; reactions (1) and (2) consume V³⁺ and V⁴⁺.
# - Table 1 gives the coefficients in dm/s, the symbol list in dm²/s, and Eq. 10 divides by the thickness $d$. The page reads Table 1 as already divided by $d$.
# - Eq. 12 has no resistance term, although the text announces it.
# - The paper does not say whether "capacity" is that of charge or discharge, and says only "original capacity" (p. 10743), not which cycle is 100 %.
#
# | symbol | meaning | code |
# |---|---|---|
# | $c_2 \dots c_5$ | V²⁺, V³⁺ (negative tank), V⁴⁺, V⁵⁺ (positive tank), mol/L | `state[..., 0:4]` |
# | $k_2 \dots k_5$ | coefficients of Table 1, dm/s | `Cell.k` |
# | $S$, $V$, $I$, $R_c$ | area, tank volume, current, cell resistance | `area`, `volume`, `current`, `r_cell` |
# | $\eta$ | current efficiency factor | `eta` |
# | $N$ | $c_2 + c_3$, vanadium in the negative tank, mol/L | `n_neg` |
# | $Q$ | capacity of a discharge, in mol/L in this text, in Ah in the results | `q` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed (p. 10740):** Table 1 below; $S = A = 30$ dm², $V = 1$ L per tank, 60 mA/cm² or 180 A, $R_c = 2$ Ω cm², 298.15 K, $E_0' = 1.4$ V,
# 1.7 and 1.1 V; start at 0.01 mol/L V²⁺ and V⁵⁺ and 1.99 mol/L V³⁺ and V⁴⁺.
#
# **Assumptions of the paper:** constant volumes, instant reactions, no side reactions unless $\eta < 1$, constant proton concentration, one constant coefficient per ion.
#
# **CHOSEN by the page:** the readings above; everything after cycle 200; the factors on the coefficients, the other currents and voltage
# limits; the counterexamples of R2; the error sizes, 1000 lognormal draws and the seed of R3; the limits of 95 and 90 % in R4; the unequal starts of R5; 8 steps per half
# cycle; all thresholds. The thresholds were set with results of a separate planning calculation known, so a pass shows agreement
# with that calculation and no more; where the margin is small the text says so.

# %%
C0 = M.C0
print(f"{'':<13}" + "".join(f"{'k' + str(i) + ' dm/s':>12}" for i in range(2, 6)) + f"{'k2/k4':>8}{'k5/k3':>8}")
for mem, k in M.MEMBRANES.items():
    print(f"{NAMES[mem]:<13}" + "".join(f"{x:12.3g}" for x in k) + f"{k[0] / k[2]:8.3f}{k[3] / k[1]:8.3f}")
b = C0.base
print(f"ohmic drop {b.current * b.r_cell / (100 * b.area):.2f} V; one tank of 2 mol/L holds {2 * M.F * b.volume / 3600:.2f} Ah")
# the other reading of Table 1: k in dm2/s, to be divided by the 127 um (1.27e-3 dm) of Nafion 115
print(f"Nafion 115 with k2 in dm2/s: V2+ at 1 mol/L would leak {M.MEMBRANES['N115'][0] / 1.27e-3 * b.area:.4f} mol/s, "
      f"the current supplies {b.current / M.F:.5f} mol/s, so the cell could not be charged")

# %% [markdown]
# ## The data
#
# **No measurement decides anything on this page.** The two files hold the paper's own simulated curves, read from the vector graphics of the PDF
# (DIGITISED, tier 6): the capacity against cycle number of seven runs, and the vanadium in each tank against time of three. They show which
# reading of the equations the authors solved. Two points of the measured curve of Fig. 1b are read by eye for a remark under Validation; Fig. 2 is not used. Figures of the same runs that were not
# digitised: 4, 16 and 19 (voltage), 6, 8, 11, 14, 15 (lower panel) and 20 (each ion), 21 (tank totals with side reactions) and 22 (protons).
# The check values come from separate scripts, not from this page's code.

# %%
DATA = {"curves": load_data("tang-2011-capacity-curves.csv", page=PAGE), "totals": load_data("tang-2011-tank-totals.csv", page=PAGE)}
for f in ("tang-2011-capacity-curves.csv", "tang-2011-tank-totals.csv", "check_values.csv"):
    print(cite_data(load_meta(f, page=PAGE)))
print({k: len(v) for k, v in DATA.items()}, "points")

# %% [markdown]
# ## PyMRM implementation
#
# There is no space axis, so no spatial operator of pymrm is used. A half cycle is $m$ trapezoidal steps of equal length, and its duration is
# an unknown: `BlockLayout` stacks the $4m$ concentrations and the time, the last equation is the voltage limit, and `newton` solves all of them with the
# exact Jacobian and `bounds=(0, inf)`. The unknown time puts the end of the half cycle on the limit without a search.
#
# The level needs no long march. Two half cycles that close on themselves are one system of $8m + 2$ unknowns. For a closed cycle two of the
# balances are redundant, since total vanadium and the sum of the oxidation states hold for any state; these two conditions replace them.
#
# The second route uses that Eq. 10 is linear with constant coefficients inside a half cycle: the state is a matrix exponential, summed as a
# power series, and only the end time is a root. It takes many membranes at once, which R3 needs.

# %%
_s = time.time()
B = {}
for name in M.STUDIES:
    _t = time.time()
    B.update(M.run(C0, (name,), DATA))
    TIMES[name] = time.time() - _t
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(C0), page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")
JAC = max(M.Cycler(C0.cell(m)).jacobian_error() for m in M.LEVELLED)
print(f"exact Jacobian of the closed cycle against central differences: relative mismatch below 1e-6 (here {JAC:.0e})")
assert JAC < 1e-6 and B["c1_hits"] == 7, "stop rule"

# %% [markdown]
# ## Results
#
# ### R1. The seven printed capacities and the drawn curves

# %%
READINGS = [("**the page's reading**", C0), ("charge capacity", replace(C0, capacity="q_charge")), ("cycle 2 as 100 %", replace(C0, first=2)),
            ("no resistance (Eq. 12 as printed)", replace(C0, base=replace(b, r_cell=0.0))),
            ("η on all four charging currents", replace(C0, base=replace(b, eta_on="all"))),
            ("η on discharge too", replace(C0, base=replace(b, eta_on="both_ways")))]
_t = time.time()
SCORES = [(n, M.study_figures(c, DATA)) for n, c in READINGS]
TIMES["readings"] = time.time() - _t
say("| run | printed, % of cycle 1 | page, % |\n|---|---|---|\n" + "\n".join(
    f"| Fig. {f}: {NAMES[m]}, η = {e:g}, {n} cycles | {p} | {B[f'kept_fig{f}']:.2f} |" for f, m, e, n, p in M.FIGURES))
say("| reading | printed values met, of 7 | largest gap to a drawn capacity, Ah |\n|---|---|---|\n" + "\n".join(
    f"| {n} | {r['c1_hits']} | {r['c2_gap']:.2f} |" for n, r in SCORES))
say("All 7 printed values are met within half a unit of their last digit; the largest miss is <<m:.2f>> half units. The largest gap to the <<n:d>> drawn capacities is "
    "<<g:.3f>> Ah. The drawn tank totals end within <<e:.4f>> mol/L and <<t:.3f>> h of the model. "
    "The other readings fit worse. "
    "The page also holds on a figure it did not digitise: in Fig. 8 (AMV, cycle 200) V⁴⁺ at 1.1 V and V⁵⁺ at 1.7 V read by eye as about 2.22 and 1.54 mol/L "
    "(±0.02), and the model gives <<a:.2f>> and <<c:.2f>>.",
    m=B["c1_miss"], n=len(DATA["curves"]), g=B["c2_gap"], e=B["c3_end_gap"], t=B["c3_time_gap"], a=B["amv_v4_200"], c=B["amv_v5_200"])

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
D = DATA["curves"]
STYLE = {"CMV": "C0", "AMV": "C3", "N115": "C2"}
for f, mem, eta, n, _ in M.FIGURES:
    a = ax[0] if eta == 1 else ax[1]
    d = D[D.figure == f]
    a.plot(d.cycle[::6 if n == 200 else 2], d.capacity_Ah[::6 if n == 200 else 2], "o", ms=3.5, mfc="none", color=STYLE[mem])
    q = M.march(C0.cell(mem, eta=eta), n)["q"]
    a.plot(np.arange(1, n + 1), q, color=STYLE[mem], ls="-" if eta in (1, 0.98) else ("--" if eta == 0.95 else ":"),
           label=NAMES[mem] + ("" if eta == 1 else f", η = {eta:g}"))
ax[0].set(title="No side reactions (Figs. 3, 7, 10)", ylabel="discharge capacity, Ah")
ax[1].set(title="With side reactions (Figs. 13, 15, 17, 18)")
for a in ax:
    a.set_xlabel("cycle")
    a.legend(title="model (lines), digitised (circles)")
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R2. Why a loss stops: a vanadium balance
#
# *Hypotheses: equal volumes, $c_0$ = 2 mol/L in each tank at the start, no side reactions, equal charge and discharge currents, and little crossover within one cycle.*
#
# Eq. 10 conserves $c_2+c_3+c_4+c_5 = 2c_0$ and $2c_2+3c_3+4c_4+5c_5 = 7c_0$ for any coefficients, so $c_5 - c_2 = N - c_0$. Let the
# negative tank be the one that has lost vanadium ($N < c_0$). At full swing, charge ends when V³⁺ is used up and discharge when V⁵⁺ is, so
# $Q = 2N - c_0$: **one unit of vanadium moved costs two units of capacity**. With $\theta$ the mean of $c_5/Q$ over a cycle, setting the mean gain of the negative tank,
# $-k_2c_2 - k_3c_3 + k_4c_4 + k_5c_5$, to zero gives
#
# $$\frac{Q^*}{c_0} = \frac{3k_4 - k_2}{k_4 - k_2 + 2(1-\theta)k_3 + 2\theta(k_2+k_4-k_5)}
#   \;\xrightarrow{\;\theta = 1/2\;}\; \frac{3k_4-k_2}{k_3+2k_4-k_5}, \qquad N^* = \tfrac12(c_0+Q^*).$$
#
# Nearly full charge and discharge has $\theta = 1/2$. Then $N$ relaxes to $N^*$ with the time constant $V/[S(k_3+2k_4-k_5)]$. If the positive tank is the one that loses, exchange $k_2$ with $k_5$ and $k_3$ with $k_4$.
#
# **The condition.** As $Q \to 0$ the cell holds only V²⁺ at $c_0/2$ and V⁴⁺ at $3c_0/2$, and the gain is $(3k_4-k_2)c_0/2$ for every $\theta$. So
# **if $k_2 < 3k_4$ and $k_5 < 3k_3$, the loss stops above zero whichever tank loses, under any voltage limits that the cell can reach at its current.** The first is enough when the negative tank loses, the second
# when the positive one does. The reverse, no level when $k_2 > 3k_4$ with the negative tank losing, needs nearly full charge and discharge. The 3 belongs to equal tanks: with $a$ mol/L in
# the negative and $b$ in the positive tank at the start, the conditions are $k_2 < k_4(a+2b)/a$ and $k_5 < k_3(b+2a)/b$. Unequal volumes are not covered.

# %%
rows = []
for mem in M.MEMBRANES:
    lim, half = M.closed_level(C0.cell(mem).k), M.closed_level(C0.cell(mem).k, rule="half")
    has = mem != "AMV"
    rows.append(f"| {NAMES[mem]} | {'negative' if lim['negative'] else 'positive'} | " + (f"{lim['n_neg']:.4f}" if has else "none")
                + " | " + (f"{B[f'level_n_{mem}']:.4f}" if has else "none") + f" | {half['n_neg']:.3f} | {1 / (lim['rate'] * 30 * 3600):.1f} | "
                + (f"{B[f'level_{mem}']:.1f} ({B[f'level_Ah_{mem}']:.2f} Ah)" if has else "none") + " |")
say("| membrane | tank that loses | $N^*$ closed form | $N^*$ cycle model | $N^*$ if every ion stayed at half of its tank | time constant, h | level, % of cycle 1 |\n"
    "|---|---|---|---|---|---|---|\n" + "\n".join(rows))
say("The closed form is within <<a:.4f>> mol/L of the cycle model for CMV and <<c:.4f>> for Nafion 115. The simpler balance that keeps every ion at half of its tank "
    "misses Nafion 115 by <<r:.3f>> mol/L and gives AMV a level, which the cycle model runs past.",
    a=B["c5_gap_CMV"], c=B["c5_gap_N115"], r=abs(float(M.closed_level(C0.cell("N115").k, rule="half")["n_neg"]) - B["level_n_N115"]))
say("**Size and ratio.** All four coefficients times 0.1 or 2 shift the levels by <<s:.2f>> points at most (the limit used here, 0.5, was set with this value known). "
    "Half of the loss is reached at cycle <<h:.0f>> (CMV) and <<n:.0f>> (Nafion 115), and doubling all coefficients divides that cycle number by <<lo:.2f>> to <<hi:.2f>>. "
    "So the thickness of a membrane sets mainly the time, and the ratios set the level.",
    s=B["c7_shift"], h=B["half_loss_CMV"], n=B["half_loss_N115"], lo=B["c7_step_min"], hi=B["c7_step_max"])
say("**The levels belong to 180 A and 1.7/1.1 V:**\n\n| level, % of cycle 1 | 60 A | 360 A | 1.6/1.2 V | 1.9/0.9 V |\n|---|---|---|---|---|\n" + "\n".join(
    f"| {NAMES[m]} | " + " | ".join(f"{B[f'level_{m}_{t}']:.1f}" for t, _ in M.OPERATING) + " |" for m in M.LEVELLED)
    + "\n\nTable 1 prints $k_4$ of CMV with one digit, 2×10⁻⁷ dm/s. Over 1.5 to 2.5×10⁻⁷ the level runs from <<lo:.1f>> to <<hi:.1f>> %; "
    "2.00×10⁻⁷ with the other values as printed meets the printed 85.5 %.", lo=B["level_CMV_k4_low"], hi=B["level_CMV_k4_high"])
say("**The condition is not necessary.** A made-up membrane with $k_2 \\dots k_5$ = 3.5, 10, 1 and 12×10⁻⁷ dm/s has $k_2/k_4$ = <<r:.1f>>. At 1.7/1.1 V it keeps <<f:.1f>> % after 1000 cycles and "
    "goes on falling. At 1.54/1.26 V it settles at <<n:.2f>> % of its (smaller) first cycle, with $N$ = <<nn:.4f>> mol/L.",
    r=B["counter_ratio"], f=B["counter_full"], n=B["counter_level"], nn=B["counter_level_n"])

say("**A positive fraction is not a level.** The sets $k_2 \\dots k_5$ = 3.5, 10, 1 and 12.2×10⁻⁷ dm/s and 10, 1, 1 and 4×10⁻⁸ dm/s give the fractions <<a:.1f>> and <<c:.0f>> from the formula above. "
    "Their numerators $3k_4 - k_2$ are negative and so are their denominators, so $N$ runs away from $N^*$, and the capacity of both is at most <<k:.2f>> % of cycle 1 after 3000 cycles. "
    "A level exists when the numerator is positive: the denominator is larger than the numerator by $k_2 + k_3 - k_4 - k_5$, which is positive for the negative tank when it loses (mirrored for the positive tank), so the numerator being positive gives a fraction between 0 and 1, "
    "and the test \"fraction between 0 and 1\" gives the same answer. "
    "The numerator rule is `closed_level(k)[\"has_level\"]`; it and the march agree on both sets (<<m:d>> called wrongly).",
    a=B["nolevel_fraction_1"], c=B["nolevel_fraction_2"], k=B["nolevel_kept"], m=int(B["nolevel_miscalled"]))

# %% [markdown]
# ### R3. AMV: no level

# %%
g = {m: 1e8 * M.corner_gains(C0.cell(m).k) for m in M.MEMBRANES}
say("For AMV $k_2/k_4$ = <<r:.2f>>, and at least <<lo:.2f>> with Table 1's rounding. A stronger statement needs no cycle mean. The gain of the negative tank is linear in the concentrations, so for "
    "every state with $N \\le 2$ mol/L it lies between its values at three corners (in 10⁻⁸ mol/L dm/s, times $S/V$):\n\n"
    "| $c_2, c_3, c_4, c_5$ | " + " | ".join(NAMES[m] for m in g) + " |\n|---|---|---|---|\n" + "\n".join(
        f"| {name} | " + " | ".join(f"{g[m][i]:+.2f}" for m in g) + " |"
        for i, name in enumerate(("charged: 2, 0, 0, 2", "discharged: 0, 2, 2, 0", "empty: 1, 0, 3, 0")))
    + "\n\nAll three are negative for AMV: **in this model its negative tank loses vanadium at every state of charge, at any current and voltage limits, and at rest.** "
    "The other two membranes have corners of both signs.", r=B["c9_ratio"], lo=B["c9_ratio_min"])
say("| AMV, cycle | hours | capacity, % of cycle 1 |\n|---|---|---|\n" + "\n".join(
    f"| {n} | {B[f'amv_hours_{n}']:.0f} | {B[f'amv_kept_{n}']:.1f} |" for n in (200, 500, 1000, 4000))
    + "\n| zero (closed form) | <<z:.0f>> | 0 |\n\nThe cycles get shorter as the capacity falls, so the hours are the better measure: the march is stopped at cycle 4000, and the end is taken from the "
    "closed form, which follows the march to that point within <<g:.4f>> mol/L. The paper expects a steady state for AMV and gives no level for it. Counted in cycles the equations do approach one, since the cycles shorten with the capacity, but it is the empty cell. "
    "V⁴⁺ after discharge rises to <<a:.2f>> mol/L at cycle 200, <<c:.2f>> at cycle 1000 and 3 at the end, while V⁵⁺ after charge falls. "
    "The model has no solubility limit and no volume change, so its far end is not a forecast.",
    z=B["amv_zero_h"], g=B["c8_closed_gap"], a=B["amv_v4_200"], c=B["amv_v4_1000"])

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
for mem in M.MEMBRANES:
    r = M.march(C0.cell(mem), 4000 if mem == "AMV" else 1000)
    y, n = M.kept(r["q"]), r["state"][:, 1, :2].sum(-1)
    ax[0].plot(np.arange(1, 1001), y[:1000], color=STYLE[mem], label=NAMES[mem])
    ax[1].plot(r["time"][:, 1], n, color=STYLE[mem], label=NAMES[mem])
    t = np.linspace(0, B["amv_zero_h"] if mem == "AMV" else r["time"][-1, 1], 60)
    ax[1].plot(t, M.closed_total(C0.cell(mem), t), "k:", lw=1.2, label="closed form" if mem == "CMV" else None)
    if mem != "AMV":
        ax[0].axhline(B[f"level_{mem}"], color=STYLE[mem], ls="--", lw=1)
ax[0].axvline(200, color="0.5", ls=":", label="end of the paper's runs")
ax[1].axhline(1, color="0.5", ls=":", label="zero capacity (negative tank short)")
ax[0].set(xlabel="cycle", ylabel="capacity, % of cycle 1", ylim=(0, 102), title="Capacity; dashed: level from one Newton solve")
ax[1].set(xlabel="time, h", ylabel="vanadium in the negative tank, mol/L", title="Tank total")
ax[0].legend()
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
E = lambda s: "\n".join(
    f"| {name} | " + " | ".join(row) + " |" for name, row in (
        ("AMV has no level, % of draws", (f"{B[f'err{s}_no_level']:.0f}",)),
        ("AMV has the lowest level (ties at 0 count), %", (f"{B[f'err{s}_lowest']:.0f}",)),
        ("other tank runs short: CMV, Nafion 115, %", (f"{B[f'err{s}_other_tank_CMV']:.0f}, {B[f'err{s}_other_tank_N115']:.0f}",)),
        *((f"kept at cycle 200, 5 to 95 % of draws: {NAMES[m]}", (f"{B[f'err{s}_p5_{m}']:.0f} to {B[f'err{s}_p95_{m}']:.0f}",)) for m in M.MEMBRANES)))
_a, _b = E(10).split("\n"), E(20).split("\n")
say("**How much rests on the coefficients.** The paper warns of \"considerable errors\" in measured diffusion coefficients (p. 10745) and prints no error bars. "
    "With independent lognormal errors on all twelve coefficients (<<n:d>> draws, seed fixed; levels from the closed form at full swing):\n\n| relative error (one standard deviation) | 10 % | 20 % |\n|---|---|---|\n"
    + "\n".join(x + y.rsplit("|", 2)[1] + "|" for x, y in zip(_a, _b))
    + "\n\nThat AMV ends lowest survives such errors. The levels of the other two do not: read them as belonging to these digits, not as properties of the membranes. "
    "The order of the remixing counts (R4) does not survive them either: at 95 % AMV has the largest count in <<f:.0f>> % of the 10 % draws (ties do not count).", n=C0.draws, f=B["err10_amv_first_95"])
say("**A second Nafion set changes the tank that runs short.** Knehr et al. (2012, Table V, p. A1450) list 3.125 (fitted), 5.93, 5.0 and 1.17×10⁻¹² m²/s for V²⁺ to V⁵⁺ in Nafion 117 of 203 µm. In the present model these leave "
    "<<k:.1f>> % at cycle 200 with <<n:.3f>> mol/L in the negative tank, so that tank loses; with Table 1's Nafion 115 it gains.", k=B["knehr_kept"], n=B["knehr_n"])

# %% [markdown]
# ### R4. Remixing, and what a short test shows
#
# *Remixing means here a return to the start state. The charge that separates the mixed electrolyte again is not in Eq. 10 and is not counted.*

# %%
say("| last cycle with the capacity at or above | " + " | ".join(NAMES[m] for m in M.MEMBRANES) + " |\n|---|---|---|---|\n" + "\n".join(
    f"| {x} % of cycle 1 | " + " | ".join(f"{int(B[f'remix_{x}_{m}'])}" for m in M.MEMBRANES) + " |" for x in (95, 90)))
say("**Conditions.** The table is for 60 mA/cm² (180 A) and 1.7/1.1 V. At 20 mA/cm² (<<i:.0f>> A) the counts for 95 % are <<a:.0f>> for AMV, <<n:.0f>> for Nafion 115 and <<c:.0f>> for CMV. "
    "The order depends on the limit (Nafion 115 comes first at 90 %) and on the errors of R3. "
    "The nearest whole cycle of all these counts lies <<m:.5f>> points from its limit on the exact route, and every whole cycle at least <<s:.1f>> times the error of the march away from it, so the exact route gives the same counts.",
    i=C0.low_current, a=int(B["remix_low_95_AMV"]), n=int(B["remix_low_95_N115"]), c=int(B["remix_low_95_CMV"]), m=B["remix_margin"], s=B["remix_safety"])
say("With the digits of Table 1, AMV holds the largest fraction at cycle 10 and the smallest at cycle 200. Its fraction is below that of Nafion 115 from cycle <<a:.0f>> and below that of CMV from cycle <<c:.0f>>; "
    "in Ah the same happens at cycles <<d:.0f>> and <<e:.0f>>, because the first-cycle capacities differ. These cycle numbers move with the errors of R3.",
    a=np.ceil(B["cross_N115"]), c=np.ceil(B["cross_CMV"]), d=np.ceil(B["cross_Ah_N115"]), e=np.ceil(B["cross_Ah_CMV"]))
say("**The first cycles hide the loss.** A line through cycles 1 and 10 predicts <<l1:.1f>>, <<l2:.1f>> and <<l3:.1f>> % at cycle 200 for CMV, AMV and Nafion 115, where the model has <<m1:.1f>>, <<m2:.1f>> and <<m3:.1f>> %: "
    "too low for the two that level off, too high for AMV. The paper already notes that the initial decline of AMV is much smaller than that of CMV (p. 10741). The slow start comes from the voltage limits: the loss from cycle 1 to 2 is at most <<f:.2f>> of the largest loss per cycle at 1.7/1.1 V, "
    "and with limits so wide that each half cycle uses up an ion (2.2/0.6 V) the first loss is the largest one in all three cells.",
    l1=B["line10_CMV"], l2=B["line10_AMV"], l3=B["line10_N115"], m1=B["kept_fig3"], m2=B["kept_fig7"], m3=B["kept_fig10"], f=B["c11_first"])
say("**Side reactions** are another matter: without crossover and at full swing the capacity falls by the factor η every cycle, so 1 % gassing leaves 0.99⁹⁹ = <<g:.0f>> % after 100 cycles, not the \"100% capacity loss\" of the paper's estimate (p. 10739).",
    g=100 * 0.99**99)

# %% [markdown]
# ### R5. The same vanadium, unequally shared at the start

# %%
AT = dict(C0.shifted)
say("| membrane | start, mol/L negative / positive | cycle 1, Ah | cycle 200, Ah | mean of 200 cycles, Ah | level, Ah |\n|---|---|---|---|---|---|\n" + "\n".join(
    f"| {NAMES[m]} | {a:g} / {4 - a:g} | {B[f'{t}_first_{m}']:.1f} | {B[f'{t}_last_{m}']:.1f} | {B[f'{t}_mean_{m}']:.1f} | "
    + (f"{B[f'{t}_level_{m}']:.1f}" if m != "AMV" else "none") + " |" for m in M.MEMBRANES for t, a in (("equal", 2.0), ("shift", AT[m]))))
say("The unequal starts are the best of 21 shares from 1.5/2.5 to 2.5/1.5 mol/L, judged by the mean of 200 cycles; volumes stay equal. For CMV and Nafion 115 the start then lies near the place where the drift would end: "
    "cycle 1 gives <<a:.1f>> and <<c:.1f>> Ah less, the level <<d:.1f>> and <<e:.1f>> Ah more. For AMV extra vanadium in the tank that loses only postpones the end. "
    "Remixing would undo such a start, because it makes the concentrations equal, and the best share moves with the coefficients.\n\n"
    "**AMV reaches a level from some unequal starts.** From 1.5/2.5 mol/L, the lowest start of this scan, it keeps a level of <<l:.1f>> Ah, <<p:.0f>> % of its cycle 1. "
    "The level vanishes at a start of <<f:.2f>> mol/L in the negative tank, where the factor $(a+2b)/a$ of R2 with $b = 4 - a$ equals $k_2/k_4$; "
    "two levels just inside that share extrapolate to zero within 10⁻³ mol/L of it (here <<g:.0e>>).",
    a=B["equal_first_CMV"] - B["shift_first_CMV"], c=B["equal_first_N115"] - B["shift_first_N115"],
    d=B["shift_level_CMV"] - B["equal_level_CMV"], e=B["shift_level_N115"] - B["equal_level_N115"],
    l=B["amv_start15_level_Ah"], p=B["amv_start15_level_pct"], f=B["amv_start_flip"], g=B["amv_start_flip_gap"])

# %% [markdown]
# ## Validation
#
# The rows of the check table for the marches, levels and gains come from another program without time steps (matrix exponential and a bracketing root finder). The rows named
# `closed`, `halfcharge`, `tau`, `relax`, `law` and `time_to_zero` repeat formulas of this page and guard the transcription only.

# %%
_l = M.study_steps(C0)["ladder"]
say("**Steps per half cycle.** Error of the capacity of cycle 200 against the exact route, Ah:\n\n| steps | 1 | 2 | 4 | 8 |\n|---|---|---|---|---|\n"
    + "\n".join(f"| {NAMES[m]} | " + " | ".join(f"{x:.1e}" for x in _l[m]) + " |" for m in _l)
    + "\n\nOrders against the exact route: <<a:.3f>> to <<c:.3f>>; from the steps alone (three levels at a time): <<d:.3f>> to <<e:.3f>>. The capacity extrapolated from 16 and 32 steps meets the exact route to below 10⁻⁸ Ah (here <<g:.0e>>). "
    "A Newton tolerance of 10⁻¹⁰ in place of 10⁻¹² moves the 32-step result by less than 10⁻¹⁰ Ah (here <<t:.0e>>), so the orders are not round-off.",
    a=B["c13_order_min"], c=B["c13_order_max"], d=B["c13_own_min"], e=B["c13_own_max"], g=B["c13_limit_gap"], t=B["c13_companion"])
say("**Identities.** Total vanadium and the oxidation sum hold by construction of Eq. 10: drift below 10⁻¹⁰ mol/L over all cycles (here <<v:.0e>> and <<o:.0e>>). They test the coding of the reactions, not the model.\n\n"
    "**The level by two routes.** One closed cycle and a march of 1000 cycles agree within 10⁻³ Ah (here <<l:.0e>>); both use the same steps.\n\n"
    "**The factor 3.** With $k_4$ of AMV as the unknown, the gain per cycle at 1.7/1.1 V vanishes at $k_2/k_4$ = <<f:.4f>> when the tank total is 1.001 mol/L, close to the total 1 at which the capacity is zero (exact route, against the derived 3).\n\n"
    "**The gassing law** holds within 10⁻⁶ relative at 2.2/0.6 V (here <<q:.0e>>).",
    v=B["c4_vanadium"], o=B["c4_oxidation"], l=B["c6_gap"], f=B["c9_flip"], q=B["c12_gap"])

# %%
FIG1B = {3: 90.0, 40: 56.9}  # mAh, read by eye from Fig. 1b (p. 10738) at 600 ppi, each within 0.5 mAh; the figure is a measurement, not a table
_read = 100 * FIG1B[40] / FIG1B[3]
say("**A measured curve.** The measured curves of Figs. 1 and 2 are not a test of the model. For the sealed cell of Fig. 1 the paper gives the current density (20 mA/cm²) and "
    "\"a perfluorinated cation exchange membrane\" (p. 10738), but the text and captions name no membrane, vanadium concentration or volume (searched by words). Fig. 2 is an open cell "
    "whose loss the paper attributes mainly to air oxidation (p. 10739). The authors set its loss of 86 % in 20 cycles beside their run with a current efficiency η = 0.9 (87 %) and conclude a 10 % loss of current "
    "efficiency (p. 10744); η is chosen there, so this too is no test of the leak terms. Fig. 1b, whose loss the paper attributes mainly to diffusion (p. 10738), falls from <<a:.0f>> mAh at cycle 3 to <<b:.0f>> mAh at cycle 40, "
    "<<r:.0f>> % (read from the figure, each within 0.5 mAh), and is still falling. The model with the Nafion 115 coefficients keeps <<m:.0f>> % between the same cycles at 20 mA/cm², 2 mol/L and 1.7/1.1 V (the measured cell was discharged to about 0.5 V, Fig. 1a), "
    "<<g:.0f>> points more, and the same at any tank volume: at a tenth of the volume the two fractions agree to 10⁻⁹ in relative terms (here <<v:.0e>>). The cell is not identified, so this is no test and no measurement supports the levels of this page.",
    a=FIG1B[3], b=FIG1B[40], r=_read, m=B["sealed_kept"], g=B["sealed_kept"] - _read, v=B["sealed_volume_gap"])

# %% [markdown]
# ### Claims and break table
#
# The numbers that carry a conclusion are registered with the check each must pass. Each row of the table injects one defect or a competing reading and reruns the
# studies it touches; a claim that no row can fail would test nothing.

# %%
V = lambda rtol, atol=0.0: dict(rtol=rtol, atol=atol)
CH = "chosen"
SPEC = [(f"kept_fig{f}", "value", V(1e-4)) for f, *_ in M.FIGURES] + [
    ("c1_hits", "exact", dict(margin=1 - B["c1_miss"], min_margin=0.05, note="printed end capacities met, of 7")),
    ("c1_miss", "bound", dict(max=1.0, basis=CH, note="half units of the last printed digit")),
    ("c2_gap", "bound", dict(max=0.1, basis=CH, note="Ah, 752 drawn points, DIGITISED")),
    ("c3_end_gap", "bound", dict(max=0.002, basis=CH, note="mol/L, six drawn curves, DIGITISED")),
    ("c3_time_gap", "bound", dict(max=0.1, basis=CH, note="h, DIGITISED")),
    ("c3_inner_gap", "bound", dict(max=0.002, basis=CH, note="mol/L, inner points, mean of the saw-tooth, DIGITISED")),
    ("c4_vanadium", "bound", dict(max=1e-10, basis="identity", note="mol/L")),
    ("c4_oxidation", "bound", dict(max=1e-10, basis="identity", note="mol/L")),
    ("c5_gap_CMV", "bound", dict(max=0.008, basis=CH, note="mol/L; the rival balance misses by 0.0103")),
    ("c5_gap_N115", "bound", dict(max=0.02, basis=CH, note="mol/L; the rival balance misses by 0.092")),
    ("c6_gap", "bound", dict(max=1e-3, basis="tolerance", note="Ah, closed cycle against 1000 cycles")),
    ("c7_shift", "bound", dict(max=0.5, basis=CH, note="points, all k times 0.1 and 2; set with 0.43 known")),
    ("c7_step_min", "bound", dict(min=1.96, max=2.04, basis=CH, note="half-loss cycle, ratio per doubling")),
    ("c7_step_max", "bound", dict(min=1.96, max=2.04, basis=CH, note="half-loss cycle, ratio per doubling")),
    ("c8_corner_AMV", "bound", dict(max=0.0, basis="theory", note="largest corner gain, 1e-8 mol/L dm/s")),
    ("c8_corner_other", "bound", dict(min=0.0, basis="theory", note="smaller of the largest corner gains of CMV and Nafion 115")),
    ("c8_closed_gap", "bound", dict(max=1e-3, basis=CH, note="mol/L, closed form against the march, 4000 cycles")),
    ("c9_flip", "bound", dict(min=2.99, max=3.01, basis="theory", note="k2/k4 at zero gain, total 1.001 mol/L")),
    ("c9_ratio", "value", V(1e-6)),
    ("c9_ratio_min", "bound", dict(min=3.0, basis="theory", note="k2/k4 of AMV at the rounding corner")),
    ("counter_ratio", "value", V(1e-6)), ("counter_full", "bound", dict(max=10.0, basis=CH, note="% at cycle 1000, 1.7/1.1 V")),
    ("counter_full_value", "value", V(1e-3)), ("counter_level", "value", V(1e-4)), ("counter_level_n", "value", V(1e-4)),
    ("amv_kept_4000", "bound", dict(max=10.0, basis=CH, note="% of cycle 1")), ("amv_zero_h", "value", V(1e-4)),
    ("c10_changes", "exact", dict(note="sign changes of AMV minus CMV and AMV minus Nafion 115 between cycles 10 and 200")),
    ("c10_lead_10", "bound", dict(min=0.0, basis="theory", note="points, AMV minus the better of the others at cycle 10")),
    ("c10_lead_200", "bound", dict(max=0.0, basis="theory", note="points, AMV minus the lower of the others at cycle 200")),
    ("c11_first", "bound", dict(max=0.25, basis=CH, note="loss 1 to 2 over the largest loss, 1.7/1.1 V")),
    ("c11_wide", "bound", dict(min=0.95, basis=CH, note="the same at 2.2/0.6 V, 60 cycles")),
    ("c12_gap", "bound", dict(max=1e-6, basis="tolerance", note="relative, gassing law")),
    ("c13_order_min", "bound", dict(min=1.95, max=2.05, basis="theory", note="against the exact route")),
    ("c13_order_max", "bound", dict(min=1.95, max=2.05, basis="theory", note="against the exact route")),
    ("c13_own_min", "bound", dict(min=1.95, max=2.05, basis="theory", note="self-convergence; the same window")),
    ("c13_own_max", "bound", dict(min=1.95, max=2.05, basis="theory", note="self-convergence; the same window")),
    ("c13_limit_gap", "bound", dict(max=1e-8, basis="tolerance", note="Ah, extrapolated from 16 and 32 steps")),
    ("c13_companion", "bound", dict(max=1e-10, basis="tolerance", note="Ah, Newton tolerance 1e-10 against 1e-12, 32 steps")),
    ("fig1b_gap", "bound", dict(min=20.0, basis=CH, note="points, model minus the reading of Fig. 1b; each reading within 0.5 mAh, about 1 point of the ratio")),
    ("amv_start_flip_gap", "bound", dict(max=1e-3, basis=CH, note="mol/L, level extrapolated to zero from two starts just inside the share, against 8/(1 + k2/k4)")),
    ("sealed_volume_gap", "bound", dict(max=1e-9, basis="identity", structural=True, note="relative, kept fraction at a tenth of the tank volume")),
    ("nolevel_miscalled", "exact", dict(note="of the two sets with a positive fraction and no level, those called differently by closed_level and by a march of 3000 cycles")),
    ("nolevel_kept", "bound", dict(max=1.0, basis=CH, note="% of cycle 1 at cycle 3000, larger of the two sets")),
    ("nolevel_fraction_1", "value", V(1e-9)), ("nolevel_fraction_2", "value", V(1e-9)),
    ("err10_lowest", "bound", dict(min=99.0, basis=CH, note="% of draws; 99.9 to 100 over twelve seeds")),
    ("remix_safety", "bound", dict(min=1.0, basis="theory", note="distance of a whole cycle to 95 or 90 % over the error of the march there")),
]
SPEC += [(n, "value", V(1e-4)) for m in M.LEVELLED for n in (f"level_{m}", f"level_Ah_{m}", f"level_n_{m}", f"closed_n_{m}", f"half_loss_{m}")]
SPEC += [(f"level_{m}_{t}", "value", V(1e-4)) for m in M.LEVELLED for t, _ in M.OPERATING]
SPEC += [(f"level_CMV_k4_{t}", "value", V(1e-4)) for t in ("low", "high")]
SPEC += [(f"amv_{x}_{n}", "value", V(1e-4)) for x in ("kept", "hours") for n in (200, 500, 1000)] + [("amv_hours_4000", "value", V(1e-4))]
SPEC += [(f"amv_{x}", "value", V(1e-4)) for x in ("v4_200", "v4_1000", "v5_200")]
SPEC += [(f"cross_{x}{m}", "value", V(5e-4)) for x in ("", "Ah_") for m in M.LEVELLED] + [(f"line10_{m}", "value", V(5e-4)) for m in M.MEMBRANES]
SPEC += [(f"err{s}_{n}", "value", V(0, a)) for s in (10, 20) for n, a in (
    ("no_level", 1.0 if s == 10 else 5.0), ("other_tank_CMV", 2.0), ("other_tank_N115", 4.0), ("p5_CMV", 6.0), ("p5_AMV", 1.1), ("p5_N115", 5.0),
    ("p95_CMV", 0.65), ("p95_AMV", 1.5), ("p95_N115", 0.4), ("amv_first_95", 5.5))] + [("err20_lowest", "value", V(0, 2.5))]
SPEC += [(f"amv_start{x}", "value", V(1e-4)) for x in ("_flip", "15_level_Ah", "15_level_pct")]
SPEC += [("knehr_kept", "value", V(1e-4)), ("knehr_n", "value", V(1e-4)), ("sealed_kept", "value", V(1e-4))]
SPEC += [(f"remix_low_95_{m}", "value", V(5e-3)) for m in M.MEMBRANES] + [(f"last_low_95_{m}", "exact", {}) for m in M.MEMBRANES]
SPEC += [(f"remix_{x}_{m}", "value", V(5e-3)) for x in (95, 90) for m in M.MEMBRANES]
SPEC += [(f"last_{x}_{m}", "exact", {}) for x in (95, 90) for m in M.MEMBRANES]
SPEC += [(f"{t}_{x}_{m}", "value", V(1e-4)) for m in M.MEMBRANES for t in ("equal", "shift") for x in ("first", "last", "mean", "level") if (m, x) != ("AMV", "level")]
SPEC += [(f"best_share_{m}", "exact", {}) for m in M.MEMBRANES]


def derive(R):
    """Claim values from a result dictionary."""
    D = dict(R)
    if "counter_full" in R:
        D["counter_full_value"] = R["counter_full"]
    if "sealed_kept" in R:
        D["fig1b_gap"] = R["sealed_kept"] - _read
    for key in [k for k in R if k.startswith("remix_") and not k.startswith(("remix_margin", "remix_safety"))]:
        D["last" + key[5:]] = int(R[key])
    return D


D0 = derive(B)
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, D0[name], **opt)

# %%
def cell_with(**kw):
    """The configuration with other cell values everywhere."""
    return replace(C0, base=replace(C0.base, **kw))


def k_with(*factors):
    """The configuration with factors on coefficients: (membrane, ion index, factor)."""
    return replace(C0, factors=factors)


ROWS = [  # (label, configuration, studies rerun)
    ("no resistance term (Eq. 12 as printed)", cell_with(r_cell=0.0), ("figures", "operating", "start", "ranks")),
    ("charge capacity for discharge capacity", replace(C0, capacity="q_charge"), ("figures",)),
    ("cycle 2 as 100 %", replace(C0, first=2), ("figures",)),
    ("eta on all four charging currents", cell_with(eta_on="all"), ("figures",)),
    ("eta on discharge too", cell_with(eta_on="both_ways"), ("figures",)),
    ("k4 of CMV 2.05e-7", k_with(("CMV", 2, 1.025)), ("figures", "levels", "size", "operating")),
    ("reaction (3) as V2+ + V5+ -> 2 V4+", cell_with(v5_used=1.0, v4_made=2.0), ("figures", "sealed")),
    ("reaction (7) makes one V3+", cell_with(v3_made=1.0), ("figures", "sealed", "start")),
    ("rival balance: every ion at half of its tank", replace(C0, rule="half"), ("levels", "amv")),
    ("level compared with cycle 200", replace(C0, level_cycles=200), ("levels",)),
    ("only k4 scaled (0.75 and 1.25)", replace(C0, size_ion=2, sizes=(0.75, 1.25)), ("size",)),
    ("factors sqrt(2) for the half-loss steps", replace(C0, step_sizes=(0.5**0.5, 1.0, 2**0.5)), ("size",)),
    ("k3 of Nafion 115 x 1.05", k_with(("N115", 1, 1.05)), ("levels", "size", "operating")),
    ("k4 of AMV x 1.4", k_with(("AMV", 2, 1.4)), ("corners", "amv", "ranks", "start")),
    ("k4 of CMV x 0.3", k_with(("CMV", 2, 0.3)), ("corners",)),
    ("k2 of AMV x 0.77", k_with(("AMV", 0, 0.77)), ("rule",)),
    ("flip taken at a total of 1.1 mol/L", replace(C0, flip_total=1.1), ("rule",)),
    ("counterexample with k4 x 1.4", replace(C0, counter_factor_k4=1.4), ("rule",)),
    ("k4 of AMV x 2", k_with(("AMV", 2, 2.0)), ("ranks",)),
    ("all coefficients of AMV x 30", k_with(("AMV", None, 30.0)), ("ranks",)),
    ("limits 1.9/0.9 V in place of 1.7/1.1 V", cell_with(v_up=1.9, v_low=0.9), ("ranks",)),
    ("limits 1.9/0.9 V in place of 2.2/0.6 V", replace(C0, wide=(1.9, 0.9)), ("ranks",)),
    ("gassing law tried at 1.7/1.1 V", replace(C0, gas_limits=(1.7, 1.1)), ("gassing",)),
    ("one step per half cycle", replace(C0, m=1), ("remix", "sealed")),
    ("implicit Euler steps", replace(C0, theta=1.0), ("steps",)),
    ("reaction (7) makes one V3+, stepping route only", replace(C0, defect_one_route=(("v3_made", 1.0),)), ("steps",)),
    ("companion with 31 steps", replace(C0, companion_m=31), ("companion",)),
    ("level taken as a positive fraction", replace(C0, level_rule="fraction"), ("errors", "nolevel")),
    ("sensitivity: all coefficients of the two no-level sets x 0.2", replace(C0, no_level_size=0.2), ("nolevel",)),
    ("sensitivity: k2 of the two no-level sets x 1.2", replace(C0, no_level_k2=1.2), ("nolevel",)),
    ("errors twice as large", replace(C0, spread=2.0), ("errors",)),
    ("errors ten times smaller", replace(C0, spread=0.1), ("errors",)),
    ("membrane of Knehr et al. three times as thick", replace(C0, knehr_thickness=3.0), ("knehr",)),
    ("all coefficients x 2", k_with(("all", None, 2.0)), ("amv", "remix", "start", "sealed")),
    ("unequal starts 0.05 mol/L nearer to equal", replace(C0, shifted=(("CMV", 1.85), ("N115", 2.1), ("AMV", 2.15))), ("start",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_t = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = derive(M.run(cfg, only, DATA))
    for name, kind, opt in SPEC:
        if name in Db:
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _t
print(f"{'injected defect or competing reading':<50} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<50} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That AMV is a poor membrane, or that a real cell with it dies: water transfer, migration, convection and side reactions are left out, and the
# paper itself notes that its model, with side reactions, collects the vanadium of Nafion 115 in the negative tank, where a kilowatt-scale test with Nafion 115 collected it in the positive
# tank (pp. 10744, 10745; the test used a low range of state of charge). That the paper's remark on a steady state is an error of its simulation.
# That thickness has no effect on the level (R2 gives the size of it). That remixing pays: its cost is not in the model. That crossover and gassing can be told apart from a capacity curve; this was not tested.

# %% [markdown]
# ## What pymrm adds
#
# Little, and no spatial operator: four concentrations in time are an ordinary initial value problem, and SciPy solves it as well. pymrm supplies
# `newton` with bounds and an exact Jacobian, `BlockLayout` for concentrations and unknown times in one vector, and the checks `check_jacobian`, `observed_orders` and
# `find_roots`. The one practical gain is the level from a single Newton solve of a closed cycle in place of a march of hundreds of cycles. The page adds to the paper the
# level, the condition for it, the course of AMV after cycle 200, the effect of errors in the coefficients and the remixing intervals. The paper already says that CMV and Nafion 115 reach or
# approach a steady state within 200 cycles, that AMV declines more slowly than CMV at first and ends lower at cycle 200, that the model can tell when to remix,
# and that relative values of the coefficients matter (pp. 10741 to 10743, 10745).

# %% [markdown]
# ## Reuse
#
# - **Another membrane or cell:** `Cell(k=(k2, k3, k4, k5), current=..., ...)`. Supply the four coefficients divided by the thickness, in dm/s (m²/s over m, times 10), the area, the
#   volume of one tank, the resistance, the current and the voltage limits. `march(cell, n)` gives the cycles and `level(cell)` the level.
# - **Estimate first:** `closed_level(k)` needs the four coefficients and no solver. It holds for equal tanks and nearly full charge and discharge. It returns `has_level`, True when a level above zero
#   exists (the numerator of the fraction is positive), and `fraction`, the level as a part of $c_0FV$; call `level` only when `has_level` is True, since a fraction above zero or above 1 can come with no level (R2). For tanks that do not start at 2 mol/L pass `c0`.
# - **When `march` or `level` stops with "held by a bound",** the cell cannot reach its voltage limits: check the units of the coefficients, the current and the limits.
# - **A higher current** also raises the ohmic drop and narrows the swing, and the closed form gets worse; the next cell shows by how much for a made-up membrane.
# - **Before trusting a level, vary the coefficients** within their errors, as in R3.
# - **Unequal starts:** `start_state(a)` puts `a` mol/L in the negative and `4 - a` in the positive tank. `closed_level` does not cover them.
# - **Related pages:** `J3.10` (a vanadium cell resolved in space, without crossover), `J3.18` (capacity fade by film growth in a lithium cell), `J1.11` and `D3.10` (other cyclic
#   steady states).

# %%
USER_K = (5e-7, 2e-7, 2.5e-7, 1.5e-7)  # made up
USER = {}
for tag, amps in (("180", 180.0), ("300", 300.0)):
    own = M.Cell(USER_K, current=amps)
    USER[tag] = (M.level(own)["n_neg"], M.exact_march(own, 1000)["state"][-1, :2, 0].sum())
    print(f"made-up membrane, {amps:g} A: level {USER[tag][0]:.4f} mol/L in the negative tank, exact route after 1000 cycles {USER[tag][1]:.4f}, "
          f"closed form {float(M.closed_level(USER_K)['n_neg']):.4f}")
    assert abs(USER[tag][0] - USER[tag][1]) < 1e-4

# %%
# The literals of the opening, checked against the claims.
for literal, name in (("85", "level_CMV"), ("89", "level_N115"), ("66", "last_95_AMV"), ("42", "last_95_N115"), ("29", "last_95_CMV"),
                      ("143", "last_90_N115"), ("113", "last_90_AMV"), ("66", "last_90_CMV"),
                      ("15", "last_low_95_AMV"), ("8", "last_low_95_N115"), ("6", "last_low_95_CMV")):
    claims.says(literal, name)
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

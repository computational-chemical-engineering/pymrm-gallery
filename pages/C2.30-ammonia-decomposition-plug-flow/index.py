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
# title: "Ammonia cracking in a plug-flow reactor: what the gas expansion does to a fitted rate constant"
# description: "First-order ammonia decomposition in an isothermal plug-flow reactor whose gas expands. For a first-order rate at an assumed 1 bar, counting the expansion makes the rate constant fitted to 16 printed conversions above 80 % 1.6 times larger while the fit to the conversions stays equally good, so a printed constant belongs to its own reactor equation. A second section puts the Temkin-Pyzhev law of Di Carlo, Vecchione and Del Prete (2014) in the same reactor."
# categories: [sec:C, struct:S2, tier:T1, data:tier2]
# date: 2026-12-24
# ---
#
# # Ammonia cracking in a plug-flow reactor: what the gas expansion does to a fitted rate constant
#
# **Catalog ID:** `C2.30` · **Structures:** `S2` · **Tier:** T1
#
# One mole of ammonia gives two moles of gas when it is cracked, so the products dilute the ammonia along the reactor more than
# the common plug-flow formula $1 - X = \exp(-k\,W/F)$ assumes ($X$ conversion, $k$ rate constant, $W/F$ catalyst mass per ammonia
# fed). **For a rate proportional to the ammonia pressure, at an assumed 1 bar, counting this expansion makes the rate constant
# fitted to the conversions above 80 % of Chellappa, Fischer and Thomson (2002) 1.6 times larger, while the fit to the conversions
# stays equally good.** So a good fit at high conversion does not show which reactor equation a constant belongs to: find that out
# before you size a reactor with it. At 1 bar, the larger constant in the common formula gives a reactor meant for 99.5 %
# conversion 1.8 times too little catalyst, and it would reach about 96 %. Keep to the pressure of the measurements as well, or
# correct for it and stay well below the equilibrium conversion: a higher pressure speeds up the reaction but lowers that limit.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.6"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.30-ammonia-decomposition-plug-flow"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_div, construct_convflux_upwind, NumJac and newton for the bed,
# checks.observed_orders and checks.find_roots. The closed forms, quadratures and fits are numpy and scipy.
import contextlib
import io
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
BLUE, RED, GREY = "#0072B2", "#D55E00", "#555555"
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def say(text):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(text))


# %% [markdown]
# ## Background
#
# Ammonia carries hydrogen in liquid form. A cracker splits it over a catalyst, NH₃ → ½ N₂ + 3/2 H₂, and its size follows
# from a rate law and a reactor equation. Chellappa, Fischer and Thomson measured conversions of pure ammonia over a nickel
# and platinum on alumina catalyst at 520 to 690 °C, for hydrogen supply to fuel cells. They found a rate that is first order in ammonia,
# and they tested it on their runs with conversions of 80 % and more (Table 3 of the paper), which come closest to what a fuel cell needs (more than 99.5 %, p. 232).
#
# The question here is narrower: what does the reactor equation do to the constant? The page fits the same 16 runs with
# the equation the paper prints and with the one that counts the gas expansion, compares the catalyst mass each pair asks for,
# and then looks at the lower conversions in the paper's figures. The effect of a volume change on a plug-flow reactor is
# textbook material (Levenspiel, 1999, p. 103; Example 18.3, p. 411, fits a constant to W/F data with it); what is worked out here is what it does to this fit.
#
# A shorter second part puts a rate law for a ruthenium catalyst (Di Carlo, Vecchione and Del Prete, 2014) in the same reactor.
# Its printed constant needs an interpretation before it can be used.

# %% [markdown]
# ## The published model
#
# **W/F** is the catalyst mass divided by the molar feed of ammonia, in g h/mol. Twice the W/F means twice the catalyst for
# the same feed.
#
# **Chellappa et al. (2002).** The rate per gram of catalyst (Eq. 13, p. 237, partial pressure in bar, $E$ in cal/mol) is
#
# $$r = 3.639\times10^{11}\,\exp\!\left(\frac{-46897}{RT}\right)p_{NH_3}\quad\text{mol/(g h)},$$
#
# from rates obtained by differentiating the conversion curves, set against the partial pressures that follow from the conversion (p. 234). For the high conversions the paper uses the integrated form
# (Eq. 14, p. 238) $1 - X = \exp(-k_f\,W/F)$ with the same constant (Eq. 15), and then fits $k_f$ again to all data with an integral
# analysis (Eq. 16, p. 239): $k_f = 1.309\times10^{12}\exp(-49229/RT)$.
#
# **The same rate in a gas that expands.** With a pure ammonia feed at pressure $P$, conversion $X$ leaves $1-X$ mol of ammonia in $1+X$ mol
# of gas, so $p_{NH_3} = P(1-X)/(1+X)$ and
#
# $$\frac{dX}{d(W/F)} = kP\,\frac{1-X}{1+X}\quad\Rightarrow\quad kP\,\frac{W}{F} = -2\ln(1-X) - X .$$
#
# This is Eq. 21 of Levenspiel (p. 103) with $\varepsilon_A = 1$. Setting $\varepsilon_A = 0$ and $P = 1$ bar gives Eq. 14 of the paper.
#
# | equation | catalyst for conversion $X$ | which constant belongs to it |
# |---|---|---|
# | plain (Eq. 14 of the paper) | $W/F = -\ln(1-X)/k$ | one fitted with $1-X=\exp(-kW/F)$, at the pressure of its runs; the paper uses $k_f$ of Eq. 16 in it |
# | with expansion | $W/F = [-2\ln(1-X) - X]/(kP)$ | one fitted with the expansion counted; as a rate per bar of ammonia, Eq. 13 too (see R3) |
#
# **Di Carlo et al. (2014).** The Temkin-Pyzhev law with reverse reaction (Eqs. 15 and 16, p. 812), in which hydrogen slows the reaction,
#
# $$R = k_{0,app}\,e^{-E_{app}/R_gT}\left[\left(\frac{p_{NH_3}^2}{p_{H_2}^3}\right)^{\beta} - \frac{p_{N_2}}{K_{eq}^2}\left(\frac{p_{H_2}^3}{p_{NH_3}^2}\right)^{1-\beta}\right],$$
#
# in an isothermal plug-flow balance for each molar flow (Eq. 17), which counts the expansion here through the partial pressures (the paper does not print them).
#
# | symbol | code |
# |---|---|
# | $-(1+\varepsilon)\ln(1-X) - \varepsilon X$ and its inverse | `group`, `conversion_of_group` |
# | conversion and catalyst with expansion | `conversion`, `catalyst` |
# | ratio of the two equations | `equation_factor` |
# | Temkin-Pyzhev law, plug flow | `TemkinPyzhev` |
# | finite-volume bed | `Bed` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed (2002):** pure ammonia feed (p. 233), Table 3, Eqs. 13 to 16, W/F between 0.3 and 57 g h/mol, and an absolute pressure at the reactor inlet that
# "varied from 0.96 to 2.0 bar" (p. 233). The pressure of a single run, in Table 3 or in a figure, is not printed
# (pp. 231 to 239 searched, captions included; the ordinate of Fig. 5 divided by k(T) gives estimates, which this page does not use), nor is the gas constant.
#
# **Printed (2014):** 15 ml of catalyst (p. 809), 300 to 2400 normal m³ of ammonia per m³ and hour (p. 810), and in Table 2 (p. 813)
# $k_{0,app} = 1.5\times10^{-9}$ mol m⁻³ s⁻¹, $E_{app}$ = 117 kJ/mol, $\beta$ = 0.27. Not printed on pp. 808 to 813: the unit of the partial
# pressures and the values of $K_{eq}$.
#
# **CHOSEN here:** 1 bar for all runs of the 2002 paper in the fits, and 1.3 bar as an example pressure of the runs in two illustrations (not an estimate of it); R = 1.98720426 cal/(mol K) and 0 °C = 273.15 K; least squares in the
# conversion; 620 °C as the temperature at which constants are quoted; $K_{eq}$ from the NIST Shomate equations; 22.414 L/mol for the normal volume.
#
# **Assumed by both models:** plug flow, constant temperature, constant pressure along the bed, ideal gas, no diffusion
# limitation. The 2014 paper states isothermal plug flow with negligible pressure drop (p. 812).
#
# The thresholds in the claims below were set with the planning values known. They guard the results; they are not predictions.

# %%
C0 = M.C0
print(f"k at 620 C as printed: Eq. 15 {M.arrhenius(C0.eq13, 620):.3f}, Eq. 16 {M.arrhenius(C0.eq16, 620):.3f} mol/(g h) at 1 bar")
print(f"ammonia fed at 2400 1/h: {M.ammonia_load(2400):.2f} mol/(m3 s) of bed")

# %% [markdown]
# ## The data
#
# - **Table 3 of the 2002 paper** (p. 238): 16 runs with measured conversion of 80 % or more and two calculated columns, copied as printed.
# - **Figs. 1 to 4 of the 2002 paper, DIGITISED**: 68 points with conversions from 0.11 up. Reading error about 0.003 in $X$. Four of them repeat runs of Table 3.
#   A second file holds 17 more points from Figs. 2 and 3 whose symbols overlap (reading error 0.01); they are used only as a check.
# - **Figs. 2 to 4 of the 2014 paper at 400 °C, DIGITISED** (12 points), and **its parity plot Fig. 5, DIGITISED** (the points away from the upper end).
#
# What the papers say about their accuracy: repeated gas analyses were "typically within ±5% of each other" (2002, p. 236) and the material balance
# closed "to within 10%" (p. 234). Two statements of the 2002 paper do not agree with its own tables or figures: the two runs at 540 °C stand at W/F
# 56.89 and 40.63 in Table 3 and near 51.5 and 36.7 in Fig. 2, and "all but one data point within 5%" (p. 239) is counted below.

# %%
DATA = {"table3": load_data("chellappa2002-table3.csv", page=PAGE), "figures": load_data("chellappa2002-figs1-4.csv", page=PAGE),
        "rest": load_data("chellappa2002-figs2-3-rest.csv", page=PAGE)}
RU = load_data("dicarlo2014-figs2-4-400C.csv", page=PAGE)
PARITY = load_data("dicarlo2014-fig5.csv", page=PAGE)
print(cite_data(load_meta("chellappa2002-table3.csv", page=PAGE)))
print(cite_data(load_meta("dicarlo2014-fig5.csv", page=PAGE)))
with contextlib.redirect_stdout(io.StringIO()):     # raises when a row misses its tolerance
    CHECK = assert_check_values(M.check_table(DATA), page=PAGE)
print(f"check values: all {len(CHECK)} rows agree within their tolerance, 1e-5 at most (here {max(map(abs, CHECK.values())):.1e})")
assert max(load_data("check_values.csv", page=PAGE).rtol) <= 1e-5
T3 = DATA["table3"]
t3_runs = tuple(T3[c].to_numpy(float) for c in ("T_C", "W_F", "X"))
fig_runs = tuple(DATA["figures"][c].to_numpy(float) for c in ("T_C", "W_F", "X"))
in_figs = [f"{t:.0f} C at W/F {w:.2f}" for t, w, x in zip(*t3_runs)
           if np.any((fig_runs[0] == t) & (abs(fig_runs[2] - x) < 0.004) & (abs(fig_runs[1] / w - 1) < 0.11))]
print(f"runs of Table 3 seen again in the digitised figures: {len(in_figs)}: {', '.join(in_figs)}")

# %% [markdown]
# The check values come from separate planning scripts (numpy and scipy, no pymrm, no code of this page). The rows named `dvd_...` use a second source for the
# equilibrium constant (GRI-Mech 3.0) and a normal volume of $R\cdot273.15/101325$ m³/mol; the page reproduces them with those inputs and uses its own choices in the results.

# %% [markdown]
# ## PyMRM implementation
#
# The first-order results are closed forms and the Temkin-Pyzhev conversions are one quadrature, so this problem does not need pymrm. `Bed` solves the same reactor
# as finite volumes, in the form to which a membrane, a heat balance or dispersion can be added:
#
# - **Unknowns.** The molar flows of NH₃, N₂ and H₂ over the ammonia feed, shape `(n, 3)`: position first, species last.
# - **Expansion.** No separate velocity equation. The flows add up to $1+X$ and the partial pressures are $p_i = P f_i/\sum f$.
# - **Operator.** `construct_div @ construct_convflux_upwind` with unit velocity over the bed fraction, assembled once in `__init__`. At the inlet the flows are fixed,
#   $f = (1, 0, 0)$; at the outlet the last cell's flow leaves (`{"outflow": True}`), so the conversion is read there.
# - **Rate.** Local, through `NumJac((n, 3))`; `newton` solves all cells at once with the flows bounded at zero.
# - **Inlet of the Temkin-Pyzhev law.** Without hydrogen the rate is infinite, but $X \propto v^{1/(1+3\beta)}$ stays finite. Faces at $v_j = (j/n)^2$ resolve it; the
#   Newton start is this power law blended with equilibrium.

# %%
law10 = M.TemkinPyzhev(400.0, 10.0)
k_ru = float(M.arrhenius((C0.k0_ru, C0.e_ru), 400.0, M.R_SI) / M.ammonia_load(2400.0))   # k over feed, 1.5e9 with bar
bed = M.ruthenium_bed(law10, k_ru, 200)
flows = bed.solve()
_x = np.linspace(0.2, 0.8, 200)[:, None]     # a state away from the solution and from the singular inlet
jac_ok = check_jacobian(bed.residual, np.hstack([1 - _x, 0.5 * _x, 1.5 * _x]).reshape(-1, 1))
print(f"200 cells: conversion {1 - flows[-1, 0]:.6f}, {bed.nit} Newton iterations; quadrature {law10.conversion(k_ru):.6f}")
print(f"Jacobian against central differences: ok = {jac_ok['ok']} (relative mismatch below 1e-4)")
assert jac_ok["ok"]

# %% [markdown]
# ## Results
#
# ### R1. The printed columns of Table 3 use the plain equation

# %%
B = M.run(C0, list(M.STUDIES), DATA)
plain, full = B["fits"]
fixed = {(r, z): M.fixed_reading(T3, r, z) for r in (1.987, 1.98721) for z in (273.0, 273.15)}
_best = max(fixed, key=lambda q: sum(fixed[q]))
_dev = np.abs(T3.X_c / T3.X - 1).to_numpy()
say(f"Eq. 14 with the constants of Eqs. 15 and 16 returns {B['entries_matched']} of the 32 calculated conversions of Table 3 within the rounding of the printed "
    f"inputs. (R and the zero of the Celsius scale are not printed and are free within 1.987 to 1.98721 cal/(mol K) and 273 to 273.15 K for each entry; one fixed pair, "
    f"{_best[0]} and {_best[1]} K, returns {sum(fixed[_best])}.) With the expansion counted at 1 bar, {B['expansion_entries']} of 32 come back, and the nearest "
    f"entry is missed by {B['expansion_min_miss']:.3f}. So the table was calculated with the plain equation, as the text of the paper says. The paper does not discuss the change in the number of moles in Eq. 14. "
    "Its rates for Eq. 13 were set against partial pressures (p. 234), whose printed ranges do not fit without the expansion if both describe the same points (R3).")
say(f"Against the measured conversions, the printed column for Eq. 16 is more than 5 % off in {int(np.sum(_dev > 0.05))} of 16 runs, where the text (p. 239) says \"all but one data point within 5%\". "
    f"If 5 % is read as 0.05 in the conversion, {int(np.sum(np.abs(T3.X_c - T3.X).round(3) > 0.05))} of 16 are more than 0.05 off and {int(np.sum(np.abs(T3.X_c - T3.X).round(3) == 0.05))} is off by exactly 0.050.")
assert int(np.sum(np.abs(T3.X_c - T3.X).round(3) > 0.05)) == B["off_abs"]

say("**Eq. 13 in both equations.** Eq. 13 is a rate per bar of ammonia, set against partial pressures that follow from the conversion (p. 234); if they count the expansion (R3), it goes with the expansion, and Eq. 14 leaves the expansion out. "
    f"At 650 °C, 1 bar and 99.5 % conversion Eq. 13 asks for {B['eq13_mass_exp']:.2f} g h/mol with the expansion and {B['eq13_mass_plain']:.2f} g h/mol in Eq. 14.")

# %% [markdown]
# ### R2. Two equations, one fit

# %%
say(f"Fitted at 1 bar to the 16 measured conversions (0.82 to 0.995, 540 to 690 °C), the plain equation gives k(620 °C) = {plain['k620']:.2f} mol/(g h) and E = {plain['E']:.1f} kcal/mol; "
    f"the equation with expansion gives {full['k620']:.2f} mol/(g h) and {full['E']:.1f} kcal/mol. The constants differ by a factor **{B['k_ratio']:.2f}**. The pressure of the runs is not printed; for a first-order rate they fix only the product of constant and pressure, so at {C0.p_example:g} bar, to take an example, the factor would be {B['k_ratio_13']:.1f}, and above about {B['k_ratio']:.1f} bar the constant per bar would be the smaller one. The root mean square errors in "
    f"the conversion are {plain['rms']:.3f} and {full['rms']:.3f}.")
_w = np.geomspace(M.group(0.8, 0.0), M.group(0.995, 0.0), 2001) / plain["k620"]
_gap = float(np.max(np.abs(M.conversion_of_group(plain["k620"] * _w, 0.0) - M.conversion_of_group(full["k620"] * _w))))
assert _gap < 0.02
say(f"At 620 °C the two fitted curves differ by at most {_gap:.3f} in the conversion between 80 and 99.5 %. The paper gives a repeatability of about 5 % for its gas analyses (p. 236), so these runs cannot tell the equations apart. "
    "The authors judge their own fit in the same terms: the first-order model is \"quite robust\" for conversions above 80 % (p. 239).")

# %%
k620 = {"plain": plain["k620"], "with expansion": full["k620"]}
to620 = lambda t, w: np.asarray(w) * full["k"](t) / full["k620"]   # noqa: E731
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
u = np.geomspace(0.12, 9, 300)
for a in ax:
    a.plot(u, M.conversion_of_group(k620["plain"] * u, 0.0), color=BLUE, lw=2, label=f"plain equation, k = {k620['plain']:.2f}")
    a.plot(u, M.conversion_of_group(k620["with expansion"] * u, 1.0), color=RED, lw=2, ls="--", label=f"with expansion, k = {k620['with expansion']:.2f}")
    a.set_xscale("log")
    a.set_xticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
    a.minorticks_off()
    a.set_xlabel("W/F reduced to 620 °C, g h/mol")
ax[0].plot(to620(t3_runs[0], t3_runs[1]), t3_runs[2], "ko", ms=5, label="Table 3, 16 runs (fitted)")
ax[0].set(ylabel="ammonia conversion X", title="Fitted here: conversions above 80 %", xlim=(1.3, 6), ylim=(0.75, 1.01))
hot = fig_runs[0] >= 560
for tc, mk in ((560, "s"), (580, "^"), (600, "o"), (620, "D"), (660, "v")):
    i = fig_runs[0] == tc
    ax[1].plot(to620(tc, fig_runs[1][i]), fig_runs[2][i], mk, ms=5, mfc="none", color=GREY, label=f"{tc} °C (DIGITISED)")
ax[1].set(title="Same curves, lower conversions (not fitted)", xlim=(0.12, 9), ylim=(0, 1.02))
for a in ax:
    a.legend(fontsize=8, loc="lower right")
fig.suptitle("The two equations nearly coincide where they were fitted and separate below 80 %")
fig.tight_layout()
plt.show()

# %% [markdown]
# *Left: the 16 runs of Table 3 with both fitted equations. Right: the same two curves, not refitted, and the DIGITISED points of Figs. 3 and 4 at 560 to 660 °C. Each W/F is multiplied by
# $k(T)/k(620\,°C)$ of the fit with expansion, so that all temperatures share one axis; the plain fit has nearly the same activation energy. This does not prove the expansion:
# the pressure of each run is not known, and another rate law in the plain equation fits these points as well (R4).*

# %%
low = hot & (fig_runs[2] < 0.8)
_err = {n: M.conversion_of_group(f["k"](fig_runs[0][low]) * fig_runs[1][low], e) - fig_runs[2][low] for n, f, e in (("plain", plain, 0.0), ("full", full, 1.0))}
say(f"Carried down to the {int(low.sum())} digitised points below 80 % at 560 to 660 °C, the two fits of Table 3 miss them by {M.rms(_err['plain']):.3f} (plain) and {M.rms(_err['full']):.3f} (with expansion) "
    f"root mean square; the mean errors are {np.mean(_err['plain']):+.3f} and {np.mean(_err['full']):+.3f}.")
conv = np.array([0.80, 0.90, 0.95, 0.995])
tp16 = M.fit(t3_runs, M.tabulated("temkin", 0.27, 1.0))
tp_law = M.TemkinPyzhev(620.0, 1.0, 0.27, reverse=False)
rows = ["| conversion | plain equation, its own k | expansion equation, its own k | expansion equation, k of the plain fit | plain equation, k of the expansion fit | Temkin-Pyzhev, its own k |",
        "|---|---|---|---|---|---|"]
for x in conv:
    p_, e_ = M.group(x, 0.0), M.group(x, 1.0)
    rows.append(f"| {100 * x:.1f} % | {p_ / plain['k620']:.2f} | {e_ / full['k620']:.2f} | {e_ / plain['k620']:.2f} | {p_ / full['k620']:.2f} | {tp_law.needed(x) / tp16['k620']:.2f} |")
say("**Catalyst mass W/F in g h/mol at 620 °C and the pressure of the runs (not printed, taken as 1 bar)**\n\n" + "\n".join(rows))
say(f"The first two columns pair each constant with its own equation: from 80 to 99.5 % conversion and 540 to 690 °C they differ by a factor between {B['mass_own_min']:.2f} and {B['mass_own_max']:.2f}. "
    f"The next two mix them: the mass is wrong by a factor {B['mass_mixed_80']:.2f} at 80 % and {B['mass_mixed_995']:.2f} at 99.5 %, too large with the plain constant in the expansion equation and too small the "
    "other way round, compared with the same constant in its own equation. At 1 bar this factor follows from the two equations alone and does not depend on the data. With runs and reactor at another pressure P (in bar) it is divided by P, "
    f"because one constant is per bar and the other contains the pressure: at 99.5 % it is {B['mass_mixed_995'] / C0.p_example:.2f} at {C0.p_example:g} bar, and above about {B['mass_mixed_995']:.1f} bar the error changes direction.")
_tp = tp_law.needed(0.995) / tp16["k620"]
say(f"The last column is a third law fitted to the same 16 runs (irreversible Temkin-Pyzhev, β = 0.27, with expansion, rms {tp16['rms']:.3f}). At 99.5 % the two first-order fits ask for {-np.log(0.005) / plain['k620'] / _tp:.1f} and {M.group(0.995) / full['k620'] / _tp:.1f} times its catalyst: "
    "near complete conversion the choice of the rate law matters too. The paper itself warns that conversions above 0.99 need the reverse reaction (p. 239), which none of these columns contains.")
_loo = []
for i in range(16):
    _r = tuple(np.delete(v, i) for v in t3_runs)
    _loo.append(M.fit(_r, M.first_order(1.0))["k620"] / M.fit(_r, M.first_order(0.0))["k620"])
say(f"Robustness of the factor. Fig. 3 shows three more runs above 80 % at 600 °C (DIGITISED) that Table 3 does not list; with them it is {B['k_ratio_19']:.3f}. "
    f"Leaving out one run at a time keeps it between {min(_loo):.2f} and {max(_loo):.2f}; least squares in ln k instead of the conversion gives {B['lnk_k_ratio']:.2f}, but there the plain equation fits better: "
    f"rms of ln k {B['lnk_rms_plain']:.2f} against {B['lnk_rms_exp']:.2f} (ratio {B['lnk_rms_ratio']:.2f}, outside the 0.9 to 1.1 used for the conversion), so \"equally good\" is said of the conversion. "
    f"Weights 1/(1 - X), which count the ammonia left, give the factor {B['w_k_ratio']:.2f} (weighted rms {B['w_rms_plain']:.2f} plain, {B['w_rms_exp']:.2f} with expansion).")

# %% [markdown]
# ### R3. The printed constant in the expansion equation: the answer depends on the pressure
#
# The paper uses Eq. 16 in the plain equation (Table 3) and does not print which equation the fit itself used. What happens when it is read as a constant per bar and the expansion is counted?

# %%
_P = np.arange(0.96, 2.0001, 0.04)
_k16 = M.arrhenius(C0.eq16, t3_runs[0])
_off = [int(np.sum(np.abs(M.conversion_of_group(p * _k16 * t3_runs[1]) / t3_runs[2] - 1) > 0.05)) for p in _P]
_need = M.group(t3_runs[2]) / (_k16 * t3_runs[1])
say(f"Runs more than 5 % off, of 16: {B['off_own']} with the paper's own equation; with expansion {B['off_p1']} at 1 bar, {B['off_p2']} at 1.2 bar and {B['off_p3']} at 1.43 bar (the common pressure that suits these runs best is {B['best_pressure']:.2f} bar). "
    f"Over 0.96 to 2.0 bar the count goes from {_off[0]} down to {min(_off)} and up to {_off[-1]}. If every run may have its own pressure in the printed range, {B['some_pressure']} of 16 can be met within 5 %. "
    f"(To meet each measured conversion exactly, the pressures would run from {_need.min():.2f} to {_need.max():.2f} bar.)")
_figP = M.best_pressure(fig_runs, C0.eq16, 1.0)
say("So this count does not judge the paper. A constant used in the plain equation is too small for the expansion equation, and the best common pressure only makes up for that: it is no estimate of the real pressure. "
    f"Data made with the expansion at a true pressure of {C0.p_true[0]:g}, {C0.p_true[1]:g} and {C0.p_true[2]:g} bar, fitted with the plain equation and then scored with the expansion at one pressure for all points, return a best pressure of "
    f"{B['circ_all'][0]:.2f}, {B['circ_all'][1]:.2f} and {B['circ_all'][2]:.2f} bar, whatever the true one; the {_figP:.2f} bar that the 68 digitised points give with Eq. 16 is of the same kind and no estimate either. "
    f"The paper prints ranges for the points behind Eq. 13, "
    f"100 to 780 Torr of ammonia and 150 to 600 Torr of hydrogen (p. 237): with expansion the total pressure is $p_{{NH_3}} + \\frac{{4}}{{3}}p_{{H_2}}$, at most {(100 + 800) / 750.06:.2f} bar for the point with 100 Torr of ammonia and at least "
    f"{(780 + 200) / 750.06:.2f} bar for the one with 780 Torr. Without expansion the 100 Torr point would need at least {1.5 * (0.96 * 750.06 - 100):.0f} Torr of hydrogen at 0.96 bar, more than the printed 600. So, if both ranges describe the same points, the pressure was not the same in all runs.")

# %% [markdown]
# ### R4. Lower conversions: the equations apart, for a first-order rate at one common pressure
#
# All numbers in this section rest on DIGITISED points of Figs. 1 to 4.

# %%
say(f"Refitted to the 68 digitised points (520 to 660 °C, conversions from {fig_runs[2].min():.2f} to {fig_runs[2].max():.2f}), the first-order law has an rms of {B['rms_plain_68']:.3f} with the plain equation and {B['rms_exp_68']:.3f} with expansion, a ratio of {B['rms_ratio_68']:.2f} "
    f"where Table 3 gave {B['rms_ratio']:.2f}. With the 16 runs of Table 3 added the ratio is {B['rms_ratio_84']:.2f}, with the 17 overlapping symbols added {B['rms_ratio_85']:.2f}. With one free constant for each temperature from 560 °C up, the errors are {B['iso_plain']:.3f} and {B['iso_exp']:.3f}. "
    f"The factor between the two constants shrinks to {B['k_ratio_68']:.2f} on these points.")
say(f"**The condition matters.** The plain equation with a rate of order {C0.order_plain} in ammonia fits the 68 points as well (rms {B['rms_order']:.3f}) as the first-order law with expansion. The Temkin-Pyzhev form (β = 0.27, no reverse reaction) "
    f"fits better than either, with expansion ({B['rms_temkin_exp']:.3f}) or without ({B['rms_temkin_plain']:.3f}). With one constant of its own for each temperature from 560 °C up, the Temkin-Pyzhev form and the first-order law with expansion tie (rms {B['iso_temkin']:.3f} against {B['iso_exp']:.3f}). "
    "The authors found no effect of hydrogen in a regression over 71 points from 520 to 660 °C (p. 237). Fitted separately, their data between 520 and 560 °C gave this form with orders 0.67 in ammonia and -1 in hydrogen, and they call hydrogen inhibition "
    "possible at the lower temperatures (p. 237). They conclude that \"there is no hydrogen inhibition\" at temperatures above 520 °C and pressures above 100 Torr (p. 239). "
    "So the figures decide between the two reactor equations only after the rate law is fixed. The comparison needs a first-order rate and one pressure common to all points. "
    f"With a pressure of its own for each run, inside the printed range, the plain equation with one Arrhenius constant meets all {B['n_hot']} points from 560 to 660 °C: the constants of its runs can be put on one Arrhenius line within a factor "
    f"{(C0.p_range[1] / C0.p_range[0]) / B['pressure_room']:.2f}, and the printed range allows {C0.p_range[1] / C0.p_range[0]:.2f}. So from 560 °C up a falling pressure could imitate all of the difference, and without the pressure of each run this page cannot decide. "
    f"The equation with expansion needs a factor {B['spread_exp']:.2f} in the same test, because of one point near 99 %, and {B['spread_exp_lower']:.2f} if that point is read 0.003 lower: this test favours neither. "
    f"With one constant of its own for each temperature the expansion fits better at {B['iso_exp_better']} of the {len(B['iso_each'])} temperatures; at 660 °C the plain equation does ({B['iso_each'][660.0][0]:.3f} against {B['iso_each'][660.0][1]:.3f}).")

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for a, eps, name in ((ax[0], 0.0, "plain equation"), (ax[1], 1.0, "with expansion")):
    for tc, mk in ((520, "x"), (540, "+"), (560, "s"), (580, "^"), (600, "o"), (620, "D"), (660, "v")):
        i = fig_runs[0] == tc
        k_run = M.group(fig_runs[2][i], eps) / fig_runs[1][i]
        a.plot(fig_runs[2][i], k_run / np.exp(np.mean(np.log(k_run))), mk, ms=5, mfc="none", color=RED if tc == 520 else GREY, label=f"{tc} °C")
    a.axhline(1, color="k", lw=0.8)
    a.set(yscale="log", xlabel="ammonia conversion X", title=f"First-order constant of each run, {name}", ylim=(0.35, 3))
    a.set_yticks([0.5, 1, 2], ["0.5", "1", "2"])
    a.minorticks_off()
ax[0].set_ylabel("constant / mean at that temperature")
ax[1].legend(fontsize=8, ncol=2)
fig.tight_layout()
plt.show()

# %% [markdown]
# *A correct reactor equation with the correct rate law and one pressure would put every point on the line. DIGITISED points, Figs. 1 to 4 of the 2002 paper.*

# %%
_f = B["falls"]
say(f"At 520 °C (red) even the constant with expansion falls as W/F rises: by a factor {min(q[0] for q in _f[520]):.1f} to {max(q[0] for q in _f[520]):.1f} in the three series, at least {B['fall_520_low']:.2f} after the reading error. "
    f"A pressure falling over the whole printed range could explain {2.0 / 0.96:.2f}. At 540 °C the two series fall by {_f[540][0][0]:.1f} and {_f[540][1][0]:.1f}, which decides nothing. "
    "The paper says the same in words: its first-order rates deviate most at 520 °C, and hydrogen inhibition is possible there but cannot be separated without hydrogen in the feed (p. 237).")

# %% [markdown]
# ### R5. The Temkin-Pyzhev law of Di Carlo et al. in the same reactor
#
# The pre-exponential factor is printed as $1.5\times10^{-9}$ mol m⁻³ s⁻¹ in the abstract, the text, Table 2 and the conclusions. Before it can be used, two things have to be settled: the exponent
# and the unit of the partial pressures. Each reading below is run at 400 °C and 2400 h⁻¹.

# %%
_k9 = float(M.arrhenius((1.5e-9, C0.e_ru), 400.0, M.R_SI))
gri = M.TemkinPyzhev(400.0, 10.0, source="gri").x_eq
say(f"**Equilibrium first.** The constant used here gives equilibrium conversions of {100 * B['xeq_500_1']:.2f} % at 500 °C and 1 bar (99.74 % printed in the 2002 paper, p. 236) and {100 * B['xeq_400_10']:.1f} % at 400 °C and 10 bar (92 % printed in the 2014 paper, p. 811), "
    f"so $K_{{eq}}$ does not explain what follows. A second source for $K_{{eq}}$ gives {100 * gri:.1f} % at 10 bar.")
rows = ["| reading of the printed factor | 1 bar | 5 bar | 10 bar |", "|---|---|---|---|",
        f"| 1.5e-9 as printed, bar | no conversion: k is {_k9:.1e} against a feed of {M.ammonia_load(2400):.0f} mol m⁻³ s⁻¹ | | |"]
_laws = {p: M.TemkinPyzhev(400.0, p) for p in (1.0, 5.0, 10.0)}
for name, f in (("1.5e9 mol m⁻³ s⁻¹, bar", 1.0), ("1.5e9 kmol m⁻³ s⁻¹, Pa", B["unit_factor"])):
    rows.append(f"| {name} | " + " | ".join(f"{100 * _laws[p].conversion(f * k_ru):.1f} %" for p in _laws) + " |")
_eq = " | ".join(f"{100 * _laws[p].x_eq:.1f} %" for p in _laws)
rows += [f"| equilibrium | {_eq} |", "| measured, DIGITISED (Figs. 2 to 4) | " + " | ".join(f"{100 * float(RU[(RU.P_bar == p) & (RU.GHSV == 2400)].X.iloc[0]):.1f} %" for p in _laws) + " |"]
say("\n".join(rows))
_sup = PARITY[PARITY.series == "ACTA Results"].X_model.to_numpy()
say(f"The authors' own model points in their Fig. 5 (DIGITISED, ±0.3 %) show what their constant gave: {100 * PARITY.X_model[0]:.1f} % for the run measured at 80.8 % (400 °C, 10 bar), and {100 * PARITY.X_model[1]:.1f} % for a run measured near {100 * PARITY.X_exp[1]:.0f} %. "
    f"Kilomoles with pressures in pascal make a factor $10^3\\,(10^5)^{{-0.27}}$ = {B['unit_factor']:.1f} and give {B['x_pa_10']:.3f} for the first run, {B['gap_10_pts']:.1f} points above its model point. Only this run tests the reading. "
    f"The condition of the second model point is not printed. If it is a run at 5 bar and 2400 h⁻¹ (inferred from the model value; Fig. 3 shows {100 * float(RU[(RU.P_bar == 5) & (RU.GHSV == 2400)].X.iloc[0]):.1f} % measured there, so the match is uncertain), the reading gives {B['x_pa_5']:.3f}; "
    f"its measured {100 * PARITY.X_exp[1]:.1f} % is closer to the run at 5 bar and 600 h⁻¹ ({100 * float(RU[(RU.P_bar == 5) & (RU.GHSV == 600)].X.iloc[0]):.1f} %), for which the reading gives {B['x_pa_5_600']:.3f} and misses the model point by {100 * (B['x_pa_5_600'] - PARITY.X_model[1]):.1f} points. So this point cannot be counted for the reading. With 2400 h⁻¹ for both, the two runs need {B['factor_10']:.1f} and {B['factor_5']:.1f} times $1.5\\times10^9$ mol m⁻³ s⁻¹ with pressures in bar. "
    f"The figure also holds three points of the catalyst supplier, with model conversions of {100 * _sup[2]:.0f}, {100 * _sup[1]:.0f} and {100 * _sup[0]:.0f} %; the paper gives their conditions only as ambient pressure and different temperatures (p. 812), so the reading cannot be tested on them.")
_ok = {n: M.rms(np.array([M.TemkinPyzhev(400.0, p).conversion(f * k_ru * 2400 / g) for p, g in zip(RU.P_bar.astype(float), RU.GHSV)]) - RU.X.to_numpy()) for n, f in (("bar", 1.0), ("Pa", B["unit_factor"]))}
say(f"On the 12 measured points at 400 °C this reading has an rms error of {_ok['Pa']:.3f}, against {_ok['bar']:.3f} for moles and bar. **It is a possibility, not a correction:** {B['unit_hits']} of {B['unit_readings']} combinations of mole, catalyst basis, time and pressure units "
    "give a factor between 25 and 70. The two papers read for this page do not settle which one was meant. The paper also notes that the wall can be more than 30 °C hotter than the measured temperature (p. 811) and that its model diverges somewhat at low conversion (p. 812).")

# %% [markdown]
# ## Validation

# %%
tab = ["| bed | limit of the ladder (Richardson) | second route | gap | orders against the second route | orders between levels |", "|---|---|---|---|---|---|"]
for q in B["bed_table"]:
    tab.append(f"| {q['case']} | {2 * q['x'][-1] - q['x'][-2]:.6f} | {q['ref']:.6f} | below 3e-6 (here {q['gap']:.1e}) | " + ", ".join(f"{o:.3f}" for o in q["exact"]) + " | " + ", ".join(f"{o:.3f}" for o in q["own"]) + " |")
say(f"**Finite volumes against closed form or quadrature** (outlet conversion, cells {M.LADDER})\n\n" + "\n".join(tab))
say(f"The upwind scheme is first order, and both order definitions give it: against the second route the window 0.95 to 1.05 holds with a farthest value of {B['order_exact']:.3f}; between levels it holds with {B['order_self']:.3f}. "
    f"Faces at equal distances would give {M.run(replace(C0, grid_power=1.0), ['bed'], DATA)['order_exact']:.2f} for the Temkin-Pyzhev bed because of its infinite inlet rate. The first bed shares only the rate expression with the closed form; the other two share the rate function's formula and $K_{{eq}}$ with the quadrature, and nothing of the discretisation.")
say(f"**Closed form against a march.** `conversion` agrees with an adaptive integration of the reactor equation below 1e-9 (here {B['march_gap']:.1e}) for pure ammonia and for 30 % ammonia in inert gas, for k P W/F from 0.02 to 12.")
say(f"**Identity (it holds by construction and tests the coding only).** Nitrogen and hydrogen atoms leave each bed as they enter, below 1e-10 (here {B['element_gap']:.1e}).")

say(f"**The sizing advice of the Reuse section, tried on a case of its own.** Synthetic runs of a first-order rate with expansion at {C0.p_example:g} bar (16 conversions from 0.82 to 0.995, k = 1 mol/(g h bar), no reverse reaction) are fitted with each equation; "
    f"the catalyst for {100 * C0.reuse_conversion:.0f} % conversion at another pressure is the mass of the fitted equation times (pressure of the runs)/(new pressure). Over the true mass: "
    + "; ".join(f"at {pn:g} bar {B['reuse'][('plain', pn)][0]:.2f} with the plain and {B['reuse'][('with expansion', pn)][0]:.2f} with the expansion equation" for pn in (5.0, 0.5))
    + f". Without the pressure factor the plain equation gives {B['reuse'][('plain', 5.0)][1]:.1f} times the true mass at 5 bar and {B['reuse'][('plain', 0.5)][1]:.2f} times at 0.5 bar.")

# %% [markdown]
# ### Claims and break table
#
# Every result is registered with its check. The break table injects one defect or one competing reading at a time.

# %%
V = lambda r=1e-4: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("entries_matched", "exact", dict(note="of 32 printed entries, Eq. 14")),
    ("expansion_entries", "exact", dict(margin=B["expansion_min_miss"], min_margin=5e-4, note="of 32, with expansion at 1 bar")),
    ("expansion_min_miss", "bound", dict(min=5e-4, basis=CH, note="beyond half a printed unit")),
    ("k_plain", "value", V()), ("k_exp", "value", V()), ("E_plain", "value", V()), ("E_exp", "value", V()),
    ("rms_plain", "value", V()), ("rms_exp", "value", V()), ("k_ratio", "value", V()), ("k_ratio_19", "value", V()),
    ("rms_ratio", "bound", dict(min=0.9, max=1.1, basis=CH, note="equally good: rms within 10 %")),
    ("mass_mixed_80", "value", V(1e-8)), ("mass_mixed_995", "value", V(1e-8)),
    ("mass_own_min", "bound", dict(min=0.84, max=1.16, basis=CH, note="80 to 99.5 %, 540 to 690 C")),
    ("mass_own_max", "bound", dict(min=0.84, max=1.16, basis=CH, note="80 to 99.5 %, 540 to 690 C")),
    ("off_own", "exact", dict(margin=B["off_own_margin"], min_margin=1e-3, note="of 16 runs, Eq. 16 in Eq. 14")),
    ("off_p1", "exact", dict(margin=B["off_p1_margin"], min_margin=1e-3, note="of 16, with expansion, 1 bar")),
    ("off_p2", "exact", dict(margin=B["off_p2_margin"], min_margin=1e-3, note="of 16, with expansion, 1.2 bar")),
    ("off_p3", "exact", dict(margin=B["off_p3_margin"], min_margin=1e-3, note="of 16, with expansion, 1.43 bar")),
    ("some_pressure", "exact", dict(margin=B["some_pressure_margin"], min_margin=1e-3, note="of 16, own pressure in 0.96 to 2.0 bar")),
    ("best_pressure", "bound", dict(min=0.96, max=2.0, basis=CH, note="the printed range, bar")),
    ("rms_plain_68", "value", V()), ("rms_exp_68", "value", V()), ("k_ratio_68", "value", V()),
    ("rms_ratio_68", "bound", dict(max=0.85, basis=CH, note="DIGITISED Figs. 1 to 4, 68 points")),
    ("rms_ratio_84", "bound", dict(max=0.85, basis=CH, note="the same with Table 3")),
    ("rms_ratio_85", "bound", dict(max=0.85, basis=CH, note="the same with the 17 overlapping symbols")),
    ("iso_ratio", "bound", dict(max=0.8, basis=CH, note="one constant per isotherm, 560 C and up, DIGITISED")),
    ("order_rival", "bound", dict(min=0.9, max=1.1, basis=CH, note="plain equation with order 1.5 over first order with expansion")),
    ("temkin_ratio", "bound", dict(min=0.9, max=1.1, basis=CH, note="Temkin-Pyzhev with over without expansion")),
    ("fall_520_low", "bound", dict(min=2.0 / 0.96, basis=CH, note="more than the printed pressure range can give, DIGITISED")),
    ("x_bar", "value", V()), ("x_pa_5", "value", V()), ("x_pa_10", "value", V()),
    ("x_pa_1", "bound", dict(min=0.99, basis=CH, note="the paper: always higher than 99 % at 1 bar")),
    ("pa_gap", "bound", dict(max=0.015, basis=CH, note="to the two DIGITISED model points of Fig. 5")),
    ("factor_10", "value", V()), ("factor_5", "value", V()), ("unit_factor", "value", V(1e-8)),
    ("unit_hits", "exact", dict(margin=B["unit_margin"], min_margin=1e-3, note="of 288 unit combinations")),
    ("xeq_500_1", "bound", dict(min=0.99735, max=0.99745, basis=CH, note="rounds to the printed 99.74 %")),
    ("xeq_400_10", "bound", dict(min=0.915, max=0.925, basis=CH, note="rounds to the printed 92 %")),
    ("order_exact", "bound", dict(min=0.95, max=1.05, basis="theory", note="farthest from 1, against the second route")),
    ("order_self", "bound", dict(min=0.95, max=1.05, basis="theory", note="farthest from 1, between levels")),
    ("richardson_gap", "bound", dict(max=3e-6, basis=CH, note="largest of three beds")),
    ("march_gap", "bound", dict(max=1e-9, basis="tolerance")),
    ("element_gap", "bound", dict(max=1e-10, basis="identity")),
    ("k_ratio_13", "value", V()),
    ("reach_995_pct", "value", V(1e-8)),
    ("eq13_mass_exp", "value", V(1e-8)), ("eq13_mass_plain", "value", V(1e-8)),
    ("off_abs", "exact", dict(margin=B["off_abs_margin"], min_margin=1e-3, note="of 16 runs, Eq. 16 in Eq. 14, more than 0.055 in the conversion")),
    ("lnk_rms_ratio", "bound", dict(min=1.1, basis=CH, note="rms of ln k, expansion over plain: the plain equation fits better")),
    ("n_hot", "exact", dict(structural=True, note="digitised points from 560 C up")),
    ("pressure_room", "bound", dict(min=1.0, basis=CH, note="printed pressure ratio over the spread of the plain constants on one Arrhenius line, DIGITISED")),
    ("iso_exp_better", "exact", dict(margin=B["iso_exp_better_margin"], min_margin=1e-3, note="of 7 temperatures, one constant per temperature, DIGITISED")),
    ("iso_660_ratio", "bound", dict(min=1.2, basis=CH, note="rms with over without expansion at 660 C: the plain equation fits better")),
    ("iso_temkin_ratio", "bound", dict(min=0.9, max=1.1, basis=CH, note="Temkin-Pyzhev over first order with expansion, one constant per temperature from 560 C")),
    ("circ_min", "bound", dict(min=1.25, max=1.45, basis=CH, note="least best common pressure of the synthetic data, bar")),
    ("circ_max", "bound", dict(min=1.25, max=1.45, basis=CH, note="greatest best common pressure of the synthetic data, bar")),
    ("reuse_gap_5", "bound", dict(max=0.1, basis=CH, note="sizing advice against the true mass at 5 bar, both equations")),
    ("reuse_gap_05", "bound", dict(max=0.1, basis=CH, note="sizing advice against the true mass at 0.5 bar, both equations")),
    ("reuse_unscaled_5", "value", V()),
    ("gap_10_pts", "value", V()),
    ("x_pa_5_600", "value", V()), ("xeq_620_10", "value", V()),
]
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, int(B[name]) if kind == "exact" else float(B[name]), **opt)
claims.says("1.6", "k_ratio")
claims.says("1.8", "mass_mixed_995")
claims.says("96", "reach_995_pct")
claims.says("1.2", "k_ratio_13")
claims.says("0.992", "xeq_620_10")                       # 99.2 % in Reuse
assert (round(100 * B["xeq_620_1"], 1), round(100 * B["xeq_620_5"], 1)) == (99.9, 99.6), "the other two values in Reuse"

# %%
_t, _f4, _r, _b = ("table3",), ("figures",), ("ruthenium",), ("bed",)
ROWS = [  # (label, configuration, studies rerun)
    ("k0 of Eq. 13 read as 3.693e11", replace(C0, eq13=(3.693e11, 46897.0)), _t),
    ("expansion 0.05 instead of 1 in Table 3", replace(C0, eps=0.05), _t),
    ("expansion 0.5 instead of 1 (one mole gives 1.5)", replace(C0, eps=0.5), _t + _f4),
    ("expansion 0.25 instead of 1 on the figures", replace(C0, eps=0.25), _f4),
    ("plain equation with expansion 0.1", replace(C0, eps_plain=0.1), _t + _f4),
    ("no expansion in either equation", replace(C0, eps=0.0), _t + _f4),
    ("E held at 40 kcal/mol in the fit with expansion only", replace(C0, e_fixed_exp=40.0), _t),
    ("each fitted constant put in the other equation", replace(C0, swap_constants=True), _t),
    ("E of Eq. 15 with k0 of Eq. 16", replace(C0, eq16=(1.309e12, 46897.0)), _t),
    ("pressure range cut at 1.1 bar", replace(C0, p_range=(0.96, 1.1)), _t + _f4),
    ("sizing advice without the pressure factor", replace(C0, reuse_exponent=0.0), _t),
    ("rival without expansion of order 1 instead of 1.5", replace(C0, order_plain=1.0), _f4),
    ("Temkin-Pyzhev rival with exponent 0.5", replace(C0, beta_plain=0.5), _f4),
    ("reading error of 1 g h/mol in W/F", replace(C0, wf_err=1.0), ("520",)),
    ("rate read per two NH3", replace(C0, rate_factor=2.0), _r),
    ("kilomoles with pressures in bar", replace(C0, pa_per_bar=1.0), _r),
    ("pre-exponential factor 1.5e8", replace(C0, k0_ru=1.5e8), _r),
    ("beta = 0.5", replace(C0, beta=0.5), _r),
    ("K of 2 NH3 used for one NH3", replace(C0, keq_power=2.0), _r),
    ("uniform faces in the bed", replace(C0, grid_power=1.0), _b),
    ("inlet flow 0.99, finite volumes only", replace(C0, feed=0.99), _b),
    ("1.4 H2 per NH3, finite volumes only", replace(C0, nu_h2=1.4), _b),
    ("expansion 0.5 in the marched reactor only", replace(C0, march_eps=0.5), ("march",)),
]
claims.define_rows([r for r, _, _ in ROWS])
print(f"{'injected defect or competing reading':<56} {'failed':>6}  examples (claim: value with the defect)")
for row, cfg, only in ROWS:
    bad = M.run(cfg, only, DATA)
    hit = [(n, bad[n]) for n, kind, _ in SPEC if n in bad
           and claims.breaks(row, n, int(bad[n]) if kind == "exact" else float(bad[n]))]
    print(f"{row:<56} {len(hit):6d}  " + "; ".join(f"{n}: {x:.4g}" for n, x in hit[:3]))
print(f"run time (here {time.time() - T_START:.1f} s)")

# %% [markdown]
# **What the page does not claim.** That the constants of Chellappa et al. are wrong: with the paper's own equation they return its Table 3. That the authors overlooked the expansion: their partial pressures seem to contain it, Eq. 14 does not, and they do not comment. What the
# pressure of any run was. That hydrogen inhibits the reaction, or does not, above 540 °C. What Di Carlo et al. meant to print. That the two papers disagree: they use
# different metals at different temperatures.

# %% [markdown]
# ## What pymrm adds
#
# Little. The first-order reactor is a closed form from a textbook and the Temkin-Pyzhev one is a quadrature. pymrm solves the same reactor as finite volumes for three molar flows, agrees with both, and
# gives a form that can be extended; no extension is worked out here. The comparison of the two fits, the sizing table and the readings of the 2014 constant are numpy and scipy work of this page.

# %% [markdown]
# ## Reuse
#
# - **Before you use a printed first-order constant, find the reactor equation it was fitted with,** and size with that same equation at the pressure of those runs. If the paper gives $1 - X = \exp(-k\,W/F)$ for a pure ammonia feed, $k$ contains that pressure: for another pressure multiply the catalyst mass of a first-order rate by (pressure of the runs)/(your pressure), with either equation. This rule has no reverse reaction. At 620 °C the equilibrium conversion falls from 99.9 % at 1 bar to 99.6 % at 5 bar and 99.2 % at 10 bar: near it the reactor needs more catalyst than the rule gives, and above it no amount is enough. The 2002 paper prints only the range 0.96 to 2.0 bar, so for its constants this correction is uncertain by about a factor of two.
# - **To move a constant to the equation with expansion,** refit the runs. For one run at conversion $X$, pressure $P$ in bar and ammonia fraction `y_feed`, the constant per bar is the plain constant times
#   `equation_factor(X, y_feed) / (P * y_feed)`. Without the division a run at 2 bar gives twice the constant and half the catalyst. A fit over many runs gives one value in between.
# - **Size with expansion:** `conversion(k, w_f, pressure, y_feed)` and `catalyst(k, conversion, pressure, y_feed)`, with $k$ per bar of ammonia. `y_feed` is the ammonia fraction of a feed diluted with inert gas; the
#   functions raise for a conversion of 1 and for negative inputs. They have no reverse reaction: keep the result below the equilibrium conversion, `TemkinPyzhev(t_c, pressure).x_eq` for pure ammonia.
# - **When you measure a cracker,** write down the pressure of every run and include low conversions. High conversions alone gave two constants a factor 1.6 apart here, at an assumed 1 bar.
#   Repeat some runs at a second pressure: at one pressure another reaction order can hide the expansion.
# - **Another rate law or an added term:** give `Bed` a `rate(p_nh3, p_n2, p_h2)` and a starting profile, and check the order again; a rate that is infinite at the inlet needs the refined faces.
#
# **Related pages:** `C2.3` (ammonia synthesis: a Temkin-type rate law and its equilibrium constant), `C2.19` (another published rate law put back into a plug-flow reactor), `C2.26` (a network in batch, plug flow and stirred
# tank), `J4.6` (one rate law whose data cannot separate two constants).

# %%
_y = [1.0, 0.5, 0.1]
print("factor between the equations at 95 % conversion, ammonia fraction of the feed", {y: round(float(M.equation_factor(0.95, y)), 3) for y in _y})
print(f"example: k = 2 mol/(g h bar), 3 bar, half ammonia, 97 %: W/F = {float(M.catalyst(2.0, 0.97, 3.0, 0.5)):.3f} g h/mol")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

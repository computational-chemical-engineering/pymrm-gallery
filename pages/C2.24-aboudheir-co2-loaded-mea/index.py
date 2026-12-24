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
# title: "The termolecular rate law for CO2 in loaded MEA and the effect of loading at equal free MEA (Aboudheir et al. 2003)"
# description: "A widely used rate law for CO2 absorption into amine solution that already carries CO2, set against the measurements it was fitted to: at equal free amine the measured rate constant is larger in the solution with less CO2, by more than the law can give at 303 to 333 K."
# categories: [sec:C, struct:S4, struct:S10, tier:T1, data:tier2]
# date: 2026-12-24
# ---
#
# # The termolecular rate law for CO2 in loaded MEA and the effect of loading at equal free MEA
#
# **Catalog ID:** `C2.24` · **Structures:** `S4`, `S10` · **Tier:** T1
#
# Carbon dioxide is washed out of flue gas with a solution of monoethanolamine (MEA), and an absorber model needs the
# reaction rate in solution that already carries CO2. Aboudheir et al. (2003) measured it up to a high loading (mol CO2 per
# mol MEA) and fitted a law in which only the free MEA, the part not bound to CO2, and the water set the apparent rate
# constant, the rate per mole of dissolved CO2. **At about equal free MEA, 2.0 to 2.2 mol/dm³, their measured apparent rate
# constants per mole of free MEA are larger in the solution that carries less CO2, 1.26 times at 293 K to 1.46 times at 333
# K; their law gives 1.07 to 1.15, and the largest ratio that positive values of its two constants could give is 1.27,
# unless the leaner solution is the denser one: enough at 293 K, not at 303 to 333 K.** So the law stays usable as a
# correlation, but its error differs between the two solutions: 6 to 26 % too low in the leaner one, within 7 % in the more
# loaded one. The paper does not show whether the rate itself, the solubility and diffusivity of CO2 in loaded solution, or
# something else makes the difference.
#
# A second set of runs in the same paper has the same sign. Its figure 14 plots the predicted over the measured
# enhancement factor (absorption with reaction over absorption without). The prediction is below the measurement in all
# 59 runs, by 16 % on average, and at similar free MEA up to 5.5 mol/dm³ it lies further below in the leaner solution, in
# 10 of 10 pairs. The general level of 16 % need not be an error of the rate: MEA is used up at the interface
# (depletion), and a law fitted to constants that were taken as uniform over the depth, then used with the local
# free MEA, gives that much too little by itself. The paper does not say which of the two its constants are.
#
# The authors themselves state that the apparent rate constant falls with loading, and explain it by lower concentrations of free MEA and
# hydroxyl ions (p. 5203). Their Fig. 9 (p. 5204) already shows a higher constant per mole of free MEA for the series with less CO2
# at all five temperatures, but there the two series also differ in free MEA (the paper calls them low and high concentration). This page adds the size of the effect at equal free MEA, the limit for any two constants,
# and what it means for a column.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.24-aboudheir-co2-loaded-mea"  # equals the page directory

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
import re
import time
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display

import model as M
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
B = {}          # every computed number of the page, by claim name


def fill(text, **v):
    """Fill ``<<name:fmt>>`` from ``v`` or the results ``B``; a format ``p1`` is a percentage with 1 decimal, ``a1`` its size."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        x = v[name] if name in v else B[name]
        if fmt[:1] in ("p", "a"):
            return f"{100 * (abs(x) if fmt[0] == 'a' else x):.{fmt[1:]}f}"
        return format(x, fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


# %% [markdown]
# ## Background
#
# In an absorber the solution enters with little CO2 (lean) and leaves with much (rich). The CO2 is bound as carbamate and
# protonated MEA, about two MEA for each CO2, so free MEA disappears as the loading rises. The reaction is fast: CO2
# reacts within a thin layer at the interface, and the flux goes as the square root of the rate constant. An
# error of 20 % in the constant is an error of about 10 % in the flux.
#
# Aboudheir et al. let CO2 at atmospheric pressure absorb into a laminar jet for a few milliseconds. For each run they adjusted an
# apparent rate constant $k_{app}$ until a numerical absorption model gave the measured enhancement factor (Eq. 40,
# p. 5201). They split the constants into series A (total CO2 about 1.8 mol/dm³) and series B (about 0.6 mol/dm³), fitted a power law to each
# (Table 3), and then fitted one law to all of them (Eqs. 41 to 43). From the fits they conclude that "all the observed
# phenomena of CO2 absorption into highly loaded and concentrated MEA solutions can be explained by the termolecular
# mechanism" (p. 5208). This page asks one narrow question about that: does the law follow the measurements when the
# loading changes and the free MEA does not?

# %% [markdown]
# ## The published model
#
# **Rate law** (pp. 5204 and 5205), concentrations in mol/dm³, constants in dm⁶/(mol² s):
#
# $$k_{app} = k_{RNH_2}[RNH_2]^2 + k_{H_2O}[H_2O][RNH_2] \quad (41)$$
#
# $$k_{RNH_2} = 4.61\times10^{9}\,e^{-4412/T}\quad(42) \qquad k_{H_2O} = 4.55\times10^{6}\,e^{-3287/T}\quad(43)$$
#
# RNH₂ is MEA. In a reversible form the rate is $-(k_{RNH_2}[RNH_2]+k_{H_2O}[H_2O])\,([RNH_2][CO_2] -
# [RNHCOO^-][H_3O^+]/K)$ (Eq. 44, p. 5205). The paper prints a plus sign before the reverse term; with a plus the rate
# would not vanish at equilibrium, so the page uses the minus sign and prints what the plus would change.
#
# **Bulk composition** (Eqs. 15 to 22, Table 2, p. 5199): balances of MEA, CO2 and charge with five equilibrium
# constants.
#
# **Absorption** (Eqs. 25 to 39, pp. 5200 and 5201): transient diffusion with reaction from the interface into a deep
# liquid. The enhancement factor is the mean flux over the contact time divided by the flux without reaction.
#
# **A limit that needs no fit.** Divide Eq. 41 by the free MEA $m$: $k_{app}/m = k_{RNH_2}\,m + k_{H_2O}\,[H_2O]$. Between
# two solutions B and A this quantity can differ at most by the factor
#
# $$\max\left(\frac{m_B}{m_A},\ \frac{[H_2O]_B}{[H_2O]_A}\right)$$
#
# for all non-negative constants, because a weighted mean of two ratios lies between them. At equal $m$ only
# the water can make a difference. The solution with less CO2 has less MEA in total and therefore more water.
#
# | symbol | code |
# |---|---|
# | $k_{app}$ of Eq. 41 | `law(T, m, w)` |
# | bulk composition, Eqs. 15 to 22 | `speciation(T, M0, alpha)`, `loading(T, M0, m)` |
# | power laws of Table 3 | `table3(T, series, m)` |
# | absorption model, Eqs. 25 to 38 with Eq. 44 | `Penetration(T, M0, alpha, inp, f)` |

# %% [markdown]
# ## Parameters and assumptions
#
# Printed in the paper: everything above, and Table 4 with the constants at each temperature. **Not printed**, and
# therefore chosen here (the paper names the sources of its own correlations, p. 5202, and refers to a thesis for the
# runs, p. 5203):
#
# | input | value | range tried | reason |
# |---|---|---|---|
# | water content | mass balance, density 1.05 kg/dm³ | 1.00 to 1.10, and a constant 55.5 mol/dm³ | the paper prints no value; for the bulk balances it writes that the water concentration "is assumed to remain constant" (p. 5199) |
# | diffusivity of MEA and all ions over that of CO2 | 1.0 | 0.4 to 1.0 | with the next line: chosen so that the page's model follows the paper's own lines in Fig. 15 |
# | solubility of CO2 over that in water | 0.85 | 0.7 to 1.0 | as above |
# | diffusivity of CO2 | N₂O analogy with the correlation of Ko et al. (2001), as reprinted by Jassim et al. (2007), Eqs. 17 to 20 | | the correlation the paper cites; contains no effect of loading |
# | solubility in water | Jassim et al. (2007), Eq. 21 | | |
# | contact time | 10 ms | 5 to 20 ms | the range on p. 5206; no value per run |
# | equilibrium constant of Eq. 44 | $K_2/K_8$ of Table 2 | | puts the bulk at equilibrium |
# | reactions of CO2 with water and hydroxide | left out | | constants not printed |
#
# The paper sets as an objective that properties "should be estimated as a function of temperature, MEA concentration, and
# CO2-loading" (p. 5197). Which of its correlations contain the loading is not said on p. 5202.
#
# One diffusivity for MEA and all ions allows an exact reduction to three fields: CO2, carbamate formed, and the
# protonated share of the amine.

# %%
C0 = M.Study()
print(C0.inp)

# %% [markdown]
# ## The data
#
# Printed: Tables 2 to 5. Read from figures: $k_{app}$ (Fig. 7 at 293 to 323 K, a bitmap; Fig. 8 at 333 K, a vector
# drawing with exact marker positions), $E_{pred}/E_{exp}$ of the second set of runs (Fig. 14, vector) and absorption rates
# against contact time (Fig. 15, vector). Figs. 7 and 8 were read twice, independently; the page uses the second
# reading, made without knowledge of the first or of any model, and keeps the first as a check. In Fig. 7 markers overlap; near
# 2.15 mol/dm³ two crosses (323 K) lie under two triangles (313 K) and could not be separated with certainty.
#
# Neither the total MEA nor the loading of a marker is printed. Both are **inferred**: Fig. 14 is drawn in blocks of 3, 5, 7
# and 9 mol/dm³ total MEA, the markers of Figs. 7 and 8 have the same free MEA, and Table 2 turns free into total.
# Two checks of this follow.
#
# Not used for the message, because no pair of solutions at equal free MEA can be formed from them: Fig. 9 (one
# constant per series and temperature, with the order in free MEA set to one) and Figs. 10 to 13 (literature data at 298 K).

# %%
NAMES = {"fig7": "fig7", "fig8": "fig8", "fig7_first": "fig7-first-reading", "fig8_first": "fig8-first-reading",
         "fig14": "fig14", "fig15": "fig15"}
DATA = {k: load_data(f"aboudheir-2003-{n}.csv", page=PAGE) for k, n in NAMES.items()}
print(cite_data(load_meta("aboudheir-2003-fig7.csv", page=PAGE)))
print({k: len(v) for k, v in DATA.items()})
_base = load_data("check_values_baseline.csv", page=PAGE).set_index("name")["value"]
M.REFERENCE.update({a: float(_base[f"base_flux_{a}"]) for a in (0.0996, 0.3015, 0.4725)})

# %% [markdown]
# The page's functions are first compared with two tables of independent check values: one from the plan of this page (other inputs: diffusivity ratio 0.6, solubility ratio 1), one at the page's
# own inputs. The rows named `fig8_`, `fig14_mean`, `fig14_max`, `fig14_largest`, `fig14_factor_floor`, `fig14_pair_floor`, `fig15_` and `markers_` repeat arithmetic and
# guard the transcription only. The flux rows come from other time integrators (BDF and LSODA) on the same conservation form; the
# independent routes for the flux are the closed form and the thin-layer integral under Validation.

# %%
_t = time.time()
assert_check_values(M.check_rows(DATA), page=PAGE)
assert_check_values(M.check_rows_baseline(DATA), "check_values_baseline.csv", page=PAGE)
TIMES = {"check values": time.time() - _t}
for study in (lambda: M.regress(C0), lambda: M.digits(DATA, C0), lambda: M.solution_check(DATA, C0)):
    B.update(study())
say("- **Transcription.** Regressing Table 4 gives back the four numbers of Eqs. 42 and 43 within <<c1_worst:a3>> %.\n"
    "- **Readings.** Power laws refitted to the markers of Fig. 8 give the orders of Table 3 within <<c2_fig8_order:.4f>> and its constants within "
    "<<c2_fig8_k:a2>> %; those of Fig. 7 within <<c2_fig7_order:.3f>> and <<c2_fig7_k:a1>> %. Fig. 14 has <<c2_fig14_n:d>> markers; "
    "their mean and largest shortfall are <<c6_mean_low:p2>> and <<c6_max_low:p2>> % (printed 15.9 and 33.5 %). In Fig. 15 the drawn lines lie "
    "<<c2_fig15_low:p1>> % below the points at the two lower loadings and <<c2_fig15_high:p1>> % at the highest (printed 9.3 and 14.5 %).\n"
    "- **Inferred solutions.** For the 5 mol/dm³ block at 303 K the inferred loadings differ by at most <<c3_worst:.4f>> from the three printed in "
    "Fig. 15. The mean total CO2 of the markers is <<c3_ct_A:.2f>> (series A) and <<c3_ct_B:.2f>> mol/dm³ (series B); the paper prints about 1.8 and 0.6.")

# %% [markdown]
# ## PyMRM implementation
#
# `Penetration` solves, on a layer from the interface $x=0$ to $8\sqrt{D\tau}$,
#
# $$\frac{\partial c}{\partial t} = D\frac{\partial^2 c}{\partial x^2} - r, \qquad
#   \frac{\partial \xi}{\partial t} = D_a\frac{\partial^2 \xi}{\partial x^2} + r, \qquad 0 = \text{charge balance}(\xi,\theta),$$
#
# with $c$ the CO2, $\xi$ the carbamate formed and $\theta$ the protonated share of the amine; $r$ is Eq. 44 at the local
# composition. Fields have shape `(n, 3)`: space first, field last.
#
# - **Boundary conditions** (pymrm: $a\,\partial c/\partial n + b\,c = d$ with $n$ outward, so $-x$ at the interface): $c = C^*$ and
#   $\partial\xi/\partial x = 0$ at $x = 0$; no gradients at the far end.
# - **Operators** `construct_grad`, `construct_div` and `construct_coefficient_matrix` are assembled once per solution; the
#   reaction and the charge balance are pointwise, so `NumJac` with shape `(n, 3)` gives their Jacobian. All three
#   fields are solved together by `newton`; the row of $\theta$ has no time derivative.
# - **Grid:** geometric, with the first cell a fraction of the reaction layer $\sqrt{D/k_{app}}$; time steps $t_k = \tau(k/N)^2$.
# - **Flux:** the CO2 taken up divided by the contact time.

# %%
p = M.Penetration(303, 5, 0.3015)
prof = {a: M.Penetration(303, 5, a).solve() for a in (0.0996, 0.3015, 0.4725)}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for (a, r), col in zip(prof.items(), ("C2", "C1", "C0")):
    ax[0].plot(1e6 * r["x"], r["c"], color=col, label=f"loading {a}")
    ax[1].plot(1e6 * r["x"], r["mea"], color=col, label=f"loading {a}")
ax[0].set(xlim=(0, 3), xlabel="depth, µm", ylabel="CO2 / interface value", title="CO2 stays in a thin layer")
ax[1].set(xlim=(0, 20), ylim=(0, 1.05), xlabel="depth, µm", ylabel="free MEA / bulk value", title="free MEA drops at the interface")
ax[1].legend()
fig.suptitle("Page's model: 303 K, 5 mol/dm³ MEA, CO2 at 1 atm, after 10 ms", y=1.02)
plt.show()

# %% [markdown]
# ## Results
#
# ### 1. Two solutions with the same free MEA
#
# Near 2.1 mol/dm³ free MEA the paper has two solutions: 3 mol/dm³ total MEA at a loading of about 0.14 (series B, called
# lean below) and 5 mol/dm³ at about 0.29 (series A, loaded). They differ in total MEA as well as in CO2; at equal free MEA
# the two go together, so the measurements cannot tell one from the other.

# %%
_t = time.time()
for study in (M.gap, M.fits):
    B.update(study(DATA, C0))
TIMES["markers"] = time.time() - _t
pr, pf = B["_pair"], B["_pair_first"]
print("k_app per mole of free MEA, lean over loaded solution (geometric means of the replicates)")
print(f"{'T, K':<46}" + "".join(f"{r['T']:>8d}" for r in pr))
for lab, key, fmt in (("free MEA lean, mol/dm3", "mB", ".2f"), ("free MEA loaded, mol/dm3", "mA", ".2f"),
                      ("measured ratio (Figs. 7, 8)", "ratio", ".3f"), ("  its reading error (1 s)", "err", ".3f"),
                      ("  lowest lean over highest loaded replicate", "lo", ".3f"), ("  highest lean over lowest loaded replicate", "hi", ".3f"),
                      ("law, Eqs. 41 to 43", "law", ".3f"), ("most that positive constants can give", "bound", ".3f"),
                      ("law over measured - 1, lean", "devB", "+.3f"), ("law over measured - 1, loaded", "devA", "+.3f"),
                      ("fitted lines of Table 3 at 2.15 mol/dm3", "table3", ".3f"),
                      ("density excess of lean solution that would do", "rho", "+.3f")):
    print(f"{lab:<46}" + "".join(f"{format(r[key], fmt):>8}" for r in pr))
print(f"{'measured ratio, first reading':<46}" + "".join(f"{r['ratio']:8.3f}" for r in pf))
print(f"{'left over after refitting both constants':<46}" + "".join(f"{r['left_two']:8.3f}" for r in B["_fit"]))

# %%
T = np.array(M.T_SET)
g = lambda k: np.array([r[k] for r in pr])
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for s, lab, col, mk_ in (("B", "lean: 3 mol/dm³ MEA, loading 0.14", "C0", "o"), ("A", "loaded: 5 mol/dm³ MEA, loading 0.29", "C3", "s")):
    q = [r for r in M.markers(DATA, C0) if r["s"] == s and 2.0 < r["m"] < 2.2]
    ax[0].errorbar([r["T"] for r in q], [r["k"] / r["m"] / 1e3 for r in q], yerr=[r["k"] / r["m"] / 1e3 * np.hypot(r["ek"], r["ex"]) for r in q],
                   fmt=mk_, color=col, mfc="none", capsize=2, label=lab)
    tt = np.linspace(293, 333, 41)
    M0, al, m_ = (3, 0.144, 2.14) if s == "B" else (5, 0.294, 2.09)
    ax[0].plot(tt, [M.law(t, m_, M.water(M0, al)) / m_ / 1e3 for t in tt], color=col, label="law, " + lab.split(":")[0] + " solution")
ax[0].set(yscale="log", xlabel="temperature, K", ylabel="$k_{app}$/[free MEA], 10³ dm³/(mol s)", title="Measured constants and the law")
ax[0].legend(fontsize=8)
ax[1].fill_between(T, 1, g("bound"), color="0.85", label="reachable with positive constants")
ax[1].errorbar(T, g("ratio"), yerr=g("err"), fmt="ko", capsize=3, label="measured, with reading error")
ax[1].vlines(T, g("lo"), g("hi"), color="0.5", lw=1, label="extreme replicates")
ax[1].plot(T, g("law"), "C1-", label="law of the paper")
ax[1].set(ylim=(1, 1.8), xlabel="temperature, K", ylabel="lean over loaded solution", title="The gap at equal free MEA")
ax[1].legend(fontsize=8, loc="upper left")
for a_ in ax:
    a_.set_xticks(T)
plt.tight_layout()
plt.show()
say("**The measured ratio is <<c4_ratio_293:.2f>>, <<c4_ratio_303:.2f>>, <<c4_ratio_313:.2f>>, <<c4_ratio_323:.2f>> and <<c4_ratio_333:.2f>> from 293 to 333 K; "
    "the law gives <<c4_law_min:.2f>> to <<c4_law_max:.2f>>.** The most that any non-negative constants can give is <<c4_bound_max:.3f>> (density of both solutions 1.00 kg/dm³; "
    "a higher density gives less). The measured ratio is above that at <<c4_above:d>> of 5 temperatures, by at least <<_h:.1f>> % at 303 to 333 K; at 293 K it is not. "
    "The geometric mean over the five temperatures is <<c4_mean:.2f>>, <<_o:.1f>> % above the limits, with a standard error of <<c4_se:p1>> %.\n\n"
    "How firm is this? The reading error of a ratio is up to <<c4_err_max:p1>> %. A harder test: at 333 K the bitmap of Fig. 7 gives <<c5_bitmap:.2f>> where the exact positions of Fig. 8 give "
    "<<c5_ratio:.2f>>, because the bitmap hides the lowest marker of the loaded solution. The first reading gives a mean of <<c4_first_mean:.2f>> and also exceeds the limit "
    "at 303 to 333 K, by at least <<_f:.1f>> %. Even the lowest lean over the highest loaded replicate exceeds it at <<c4_extremes_above:d>> of 5 temperatures. "
    "If the doubtful crosses at 323 K were not there, that temperature would have no pair and the other three would stand.\n\n"
    "The limit assumes that the leaner solution is not the denser one. To explain the ratios at 303 to 333 K by water alone, it would have to be denser by "
    "<<c4_rho_least:p0>> to <<c4_rho_most:p0>> %. The fitted lines of Table 3 at 2.15 mol/dm³ give larger ratios, <<c4_table3_min:.2f>> to <<c4_table3_max:.2f>>; they are "
    "fits over the whole range of each series, not measurements at this composition.",
    _h=100 * (B["c4_hot_least"] - 1), _o=100 * (B["c4_mean_over_bound"] - 1), _f=100 * (B["c4_first_least"] - 1))

# %%
print(" T, K   mean |law/measured - 1| in %, all markers, constants of Table 4      refitted at each T, %")
print("        printed   water by mass balance   water 55.5 mol/dm3                two constants   + hydroxyl term")
for r in B["_fit"]:
    print(f"{r['T']:5d} {r['printed']:9.1f} {r['aad_mass']:16.1f} {r['aad_const']:21.1f} {r['two']:27.1f} {r['oh']:16.1f}")
say("**Refitting does not close the gap.** With both constants refitted to all markers of a temperature, a factor <<fit_left_min:.2f>> to <<fit_left_max:.2f>> remains between the two solutions at 303 to 333 K "
    "(<<fit_left_293:.2f>> at 293 K). A third term with hydroxyl lowers the mean deviation from <<fit_aad_two:.1f>> to <<fit_aad_oh:.1f>> %, although the authors' regression kept no such term (p. 5208). "
    "That does not identify hydroxyl: another quantity that is lower in the loaded series could do the same (not tried here).\n\n"
    "**The water content** is a reading. The printed deviations of Table 4 are nearer to the mass balance at 303 to 333 K and nearer to constant water at 293 K. With constant "
    "water the law has no difference between the solutions except through the small difference in free MEA, so the gap would be larger.")

# %% [markdown]
# ### 2. The second set of runs
#
# Fig. 14 holds other runs than those used for the law (p. 5206). The authors report a mean absolute deviation of 15.9 %,
# largest 33.5 %, and call the agreement good. The figure also shows the sign.

# %%
_t = time.time()
B.update(M.signs(DATA, C0))
print("pairs at the same temperature with free MEA within 8 %: E_pred/E_exp of the leaner over that of the more loaded solution")
for part, lab in zip(B["_pairs"], ("free MEA up to 5.5 mol/dm3", "free MEA above 5.5 mol/dm3")):
    print(lab)
    for t, a, b, q in part:
        print(f"  {t} K  {a[1]} mol/dm3 at {a[4]:.2f} ({a[2]:.2f} free) / {b[1]} mol/dm3 at {b[4]:.2f} ({b[2]:.2f} free): {q:.3f}")
say("The law predicts too little in <<c6_below:d>> of <<c2_fig14_n:d>> runs. Up to 5.5 mol/dm³ free MEA it falls further short in the leaner solution in <<c6_low_8:d>> of "
    "<<c6_low_of_8:d>> pairs (free MEA within 5 %: <<c6_low_5:d>> of <<c6_low_of_5:d>>; within 12 %: <<c6_low_12:d>> of <<c6_low_of_12:d>>). Above that it is the other way round, in "
    "<<c6_high_of_8:d>> of <<c6_high_of_8:d>> pairs of 7 and 9 mol/dm³ solutions. The rule of 8 % and the limit of 5.5 mol/dm³ (the range of Table 3) are choices.\n\n"
    "**This does not contradict the paper's own remark**, that the deviation is larger \"when the solution is highly loaded\" and rises from 9.3 to 14.5 % as the loading reaches 0.47 (p. 5207). "
    "That is a comparison at equal *total* MEA (5 mol/dm³ in Fig. 15), where free MEA falls from about 4 to 0.4 mol/dm³ at the same time. Here the *free* MEA is equal.")

# %% [markdown]
# ### 3. What depletion at the interface does
#
# When the rate constant is taken as one value over the whole depth, the closed form of Danckwerts gives the flux. In
# the model the law acts on the local free MEA, which drops near the interface. The flux is then lower. If
# the constants of Figs. 7 and 8 are uniform values, the law fitted to them must give too little when it is put
# into a model with local concentrations. The paper defines $r = k_{app}[CO_2]$ (Table 3) and adjusts one $k_{app}$ per run (p. 5201), but does not
# say how it varies with depth. Both readings are compared with Fig. 14, with nothing fitted to it.

# %%
B.update(M.level(DATA, C0))
B.update(M.factors(DATA, C0))
B.update(M.factor_corners(DATA, C0))
B.update(M.bias(DATA, C0))
B.update(M.lines15(DATA, C0))
TIMES["absorption model"] = time.time() - _t
L = B["_level_10"]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(L[:, 2], L[:, 4], "k.", label="Fig. 14 of the paper (59 runs)")
ax.plot(L[:, 2], L[:, 6], "C0o", mfc="none", label="model, constants uniform over the depth")
ax.plot(L[:, 2], L[:, 7], "C1^", mfc="none", label="model, constants follow local free MEA")
ax.axhline(1, color="0.4", lw=0.8)
ax.set(xlabel="free MEA in the bulk, mol/dm³", ylim=(0.6, 1.35), ylabel="predicted / measured enhancement", title="The level of Fig. 14 at 10 ms contact time")
ax.legend(fontsize=8)
plt.show()
print("contact time   mean of Fig. 14 (50 runs)   uniform: mean, mean |difference|   local: mean, mean |difference|")
for ms in (5, 10, 20):
    print(f"{ms:6d} ms {B['c14_fig14_mean']:20.3f} {B[f'c14_mean_uniform_{ms}']:23.3f} {B[f'c14_uniform_{ms}']:10.3f} {B[f'c14_mean_local_{ms}']:24.3f} {B[f'c14_local_{ms}']:10.3f}")
say("**Depletion is enough to give the level of Fig. 14.** With the same law on both sides, the flux with local concentrations is on average <<_a:.0f>> % below the closed form at the page's inputs, "
    "and <<_b:.0f>> to <<_c:.0f>> % below it over the inputs tried (contact time 5 and 20 ms, diffusivity ratio 0.4 and 1, solubility ratio 0.7 and 1); it is lower in all <<c14_below:d>> solutions at every one of them. "
    "For the <<c14_runs:d>> runs inside the ranges of Table 3, uniform constants come closer to Fig. 14 than local ones at 5, 10 and 20 ms, though at 20 ms by little: the mean difference is "
    "<<c14_gain_20:.2f>> times that of local constants there, <<c14_gain_5:.2f>> times at 5 ms. So the shortfall of 16 % does not show that the rate is too low. It does not show the opposite either; "
    "another property could shift the level as well.",
    _a=100 * (1 - B["c14_law_mean"]), _b=100 * (1 - B["c14_mean_hi"]), _c=100 * (1 - B["c14_mean_lo"]))

# %%
print("factor by which both constants must be raised to give the measured enhancement of Fig. 14 (10 ms)")
print(" T, K    lean  loaded  lean/loaded   closed form   left over by the law in Figs. 7, 8   closed-form constant/true: loaded, lean")
for r, b in zip(B["_factor"], B["_bias"]):
    print(f"{r['T']:5d} {r['lean']:7.2f} {r['loaded']:7.2f} {r['ratio']:12.3f} {r['closed']:13.3f} {r['left']:22.3f} {b[0]:34.3f} {b[1]:7.3f}")
print("\ninputs against the lines of Fig. 15: root mean square of ln(page/paper) over the three lines")
for q in B["_lines"]:
    print(f"  diffusivity ratio {q['ratio']}, solubility ratio {q['chi']}: slope {q['slope_err']:.3f}, level {q['level_err']:.3f}")
say("**Depletion does not explain the difference between the two solutions.** It lowers a constant read with the closed form to <<c9_bias_min:.2f>> to <<c9_bias_max:.2f>> of the true one, but by the "
    "same factor in both: lean over loaded <<c9_least:.3f>> to <<c9_most:.3f>> at equal contact time, over all inputs tried. Contact times of 5 ms in one and 20 ms in the other solution would change "
    "that to <<c9_cross_min:.2f>> to <<c9_cross_max:.2f>>; the paper gives no contact time per run.\n\n"
    "**The two data sets ask for about the same correction.** To reach the measured enhancement of Fig. 14, both constants must be raised <<c7_lean_min:.2f>> to <<c7_lean_max:.2f>> times in the lean and "
    "<<c7_loaded_min:.2f>> to <<c7_loaded_max:.2f>> times in the loaded solution, a quotient of <<c7_ratio_min:.2f>> to <<c7_ratio_max:.2f>>. That is <<c7_least:.2f>> to <<c7_most:.2f>> times what the law leaves over in "
    "Figs. 7 and 8 (<<c7_corner_least:.2f>> to <<c7_corner_most:.2f>> over the inputs tried). At equal but unknown contact times the quotient is <<c7_same_min:.2f>> to <<c7_same_max:.2f>>, at unequal ones "
    "<<c7_cross_min:.2f>> to <<c7_cross_max:.2f>>. The closed form would give <<c8_closed_min:.2f>> to <<c8_closed_max:.2f>>, which is <<c8_least:p1>> to <<c8_most:p1>> % less. Both sets come from one apparatus and one set of "
    "property correlations, so their agreement says nothing about the cause.")

# %% [markdown]
# ### 4. What it means for a column
#
# In an absorber the CO2 pressure is about 10 kPa, not 1 atm, so depletion is smaller. When the liquid side controls, the
# packing height for a small step in loading goes as one over the flux. The table gives the height computed with the
# law over the height computed with the rate that the paper measured, for a contact time of 0.2 s (a liquid-side coefficient of about
# $10^{-4}$ m/s). The measured rate is taken in two ways: the markers of Figs. 7 and 8 as
# local constants, and the factor that Fig. 14 asks for.

# %%
_t = time.time()
B.update(M.reuse(DATA, C0))
B.update(M.by_solution(DATA, C0))
TIMES["column"] = time.time() - _t
print("solution of Figs. 7 and 8 (ranges over the temperatures measured)                                         runs of Fig. 14")
print("total MEA  loading  free MEA   temperatures   law/marker - 1, %   height with law, % (temperatures)       E_pred/E_exp")
for r in B["_solutions"]:
    print(f"{r['M0']:6d} {r['alpha']:11.2f} {r['m']:9.2f} {r['nT']:10d} {100 * r['dev_min']:+14.0f} to {100 * r['dev_max']:+3.0f} "
          f"{100 * r['h_min']:+15.0f} to {100 * r['h_max']:+3.0f}  ({r['nH']}) {r['e_min']:23.2f} to {r['e_max']:.2f}")
say("- **Lean solution, 3 mol/dm³ at a loading of 0.14: the law is on the safe side.** It gives <<use_lean_markers_min:p0>> to <<use_lean_markers_max:p0>> % too much height with the constants of Figs. 7 and 8, "
    "and <<use_lean_fig14_min:p0>> to <<use_lean_fig14_max:p0>> % too much with the factors from Fig. 14 (293 to 333 K, 10 kPa CO2, contact time 0.01 and 0.2 s).\n"
    "- **Loaded solution, 5 mol/dm³ at 0.29: close, and the side depends on the reading.** The height error is <<use_loaded_markers_min:+.1%>> to <<use_loaded_markers_max:+.1%>> with the constants of Figs. 7 and 8, "
    "<<use_loaded_fig14_min:+.0%>> to <<use_loaded_fig14_max:+.0%>> with the factors from Fig. 14.\n"
    "- **The loading alone does not order the error.** For 5 mol/dm³ up to a loading of 0.3 the law is <<_l:.0f>> % below to <<_u:.0f>> % above the markers. At all three loadings of the 3 mol/dm³ solution the law is <<sol_3M_max:a0>> to <<sol_3M_min:a0>> % too low. For 7 and 9 mol/dm³ at a loading of 0.28 it is "
    "<<sol_rich_min:p0>> to <<sol_rich_max:p0>> % too high, and with those constants the height comes out up to <<_s:.1f>> % too short. Fig. 14 does not show that: there the law is low in these "
    "solutions too (ratio up to <<sol_rich_e_max:.2f>>). A design with concentrated, loaded solution should be run with both.",
    _l=np.ceil(-100 * B["sol_5M_min"]), _u=np.ceil(100 * B["sol_5M_max"]), _s=np.ceil(-1000 * B["sol_height_short"]) / 10)

# %% [markdown]
# ## Validation

# %%
_t = time.time()
B.update(M.numerics(C0))
TIMES["validation"] = time.time() - _t
assert B["jac_error"] < 1e-3
print("orders in space (n = 30, 60, 120, 240; self-convergence, three loadings):", np.round(B["_space"], 3))
print("orders in time (N = 20, 40, 80, 160; self-convergence, three loadings):  ", np.round(B["_time"], 3))
print("gap to the thin-layer route at 1, 10 and 100 times the rate:", np.round(B["_thin"], 5))
plus = [M.flux(303, 5, a, replace(M.BASE, reverse=1.0)) / M.flux(303, 5, a) - 1 for a in (0.0996, 0.4725)]
B["plus_low"], B["plus_high"] = plus
say("- **Closed form.** With a uniform first-order rate the extrapolated pymrm flux agrees with Danckwerts' formula within 1e-5 (here <<c10_gap:.1e>>).\n"
    "- **Second integrator.** At the three loadings of Fig. 15 the extrapolated flux agrees with the check values from a different solver within 1e-4 (here <<c11_flux:.1e>>). Both discretise the same balances.\n"
    "- **Orders** by self-convergence: <<c11_space_min:.2f>> to <<c11_space_max:.2f>> in space, <<c11_time_min:.2f>> to <<c11_time_max:.2f>> in time (theory 2 and 1).\n"
    "- **A route without a differential equation in space.** For a reaction layer much thinner than the penetration depth, the flux follows from the interface composition and one integral over time. "
    "The gap to it falls with the rate as a power <<c12_exponent:.3f>> (theory -1/2), to <<c12_gap_100:p2>> % at 100 times the rate.\n"
    "- **Balance.** CO2 taken up equals the time integral of the interface flux to 1e-9 (an identity of the scheme). `check_jacobian` finds a difference of <<jac_error:.0e>>.\n"
    "- **The sign in Eq. 44.** The printed plus would change the flux by <<plus_high:p1>> % at a loading of 0.4725 and by <<plus_low:p3>> % at 0.0996.")

# %% [markdown]
# ### Claims and break table
#
# Each number is registered with its check. The break table injects one defect or one competing reading at a time and
# shows which claims fail. The limits for the pairs, the two data sets and the depletion factor were set in the plan of this page with approximate
# values known; they are guards, not blind predictions.

# %%
V = lambda r=1e-4: dict(rtol=r)   # noqa: E731
CH = "chosen"
W = lambda lo, hi, note, basis=CH: dict(min=lo, max=hi, basis=basis, note=note)   # noqa: E731
SPEC = [  # (name, kind, options)
    ("c1_worst", "bound", W(None, 1e-3, "Table 4 regressed against Eqs. 42 and 43")),
    ("c2_fig8_order", "bound", W(None, 0.005, "DIGITISED Fig. 8 against Table 3")),
    ("c2_fig8_k", "bound", W(None, 0.01, "DIGITISED Fig. 8 against Table 3")),
    ("c2_fig7_order", "value", V()), ("c2_fig7_k", "value", V()),
    ("c2_fig14_n", "exact", dict(note="DIGITISED markers of Fig. 14")),
    ("c2_fig14_mean", "bound", W(None, 1e-3, "mean shortfall against the printed 15.9 %")),
    ("c2_fig14_max", "bound", W(None, 1e-3, "largest shortfall against the printed 33.5 %")),
    ("c6_mean_low", "value", V()), ("c6_max_low", "value", V()), ("c2_fig15_low", "value", V()), ("c2_fig15_high", "value", V()),
    ("c3_worst", "bound", W(None, 0.01, "INFERRED loadings against Fig. 15")), ("c3_ct_A", "value", V()), ("c3_ct_B", "value", V()),
    *[(f"c4_ratio_{t}", "value", V(1e-3)) for t in M.T_SET],
    ("c4_law_min", "value", V()), ("c4_law_max", "value", V()), ("c4_bound_max", "value", V()), ("c4_mean", "value", V(1e-3)),
    ("c4_mean_over_bound", "bound", W(1.05, None, "geometric mean over five temperatures; more than the reading error of one ratio")),
    ("c4_se", "value", V(1e-3)),
    ("c4_above", "exact", dict(margin=0.0, min_margin=0.005, note="of 5 temperatures; 293 K sits 0.8 % under the limit")),
    ("c4_hot_least", "bound", W(1.0, None, "303 to 333 K, second reading")),
    ("c4_293", "value", V(1e-3)), ("c4_first_mean", "value", V(1e-3)), ("c4_first_least", "bound", W(1.0, None, "303 to 333 K, first reading")),
    ("c4_extremes_above", "exact", dict(note="of 5 temperatures, lowest lean over highest loaded replicate")),
    ("c4_err_max", "value", V()), ("c4_rho_least", "value", V(1e-3)), ("c4_rho_most", "value", V(1e-3)),
    ("c4_table3_min", "value", V()), ("c4_table3_max", "value", V()),
    ("c5_ratio", "bound", W(1.265, None, "333 K, exact marker positions")), ("c5_bitmap", "value", V()),
    ("law_lean_least", "value", V(1e-3)), ("law_lean_most", "value", V(1e-3)), ("law_loaded_least", "value", V(1e-3)), ("law_loaded_most", "value", V(1e-3)),
    ("fit_left_min", "value", V(1e-3)), ("fit_left_max", "value", V(1e-3)), ("fit_left_293", "value", V(1e-3)), ("fit_aad_two", "value", V(1e-3)),
    ("fit_aad_oh", "value", V(1e-3)),
    ("c6_below", "exact", dict(margin=0.0, min_margin=0.01, note="of 59 runs; margin in the ratio, reading error 0.003")),
    ("c6_low_8", "exact", dict(margin=0.0, min_margin=0.02, note="pairs within 8 %, up to 5.5 mol/dm3")), ("c6_low_of_8", "exact", {}),
    ("c6_low_5", "exact", {}), ("c6_low_of_5", "exact", {}), ("c6_low_12", "exact", {}), ("c6_low_of_12", "exact", {}),
    ("c6_high_8", "exact", dict(note="pairs above 5.5 mol/dm3 with the lower ratio in the leaner solution")), ("c6_high_of_8", "exact", {}),
    ("c7_least", "bound", W(0.80, 1.25, "quotient of Fig. 14 over that of Figs. 7 and 8, five T")),
    ("c7_most", "bound", W(0.80, 1.25, "as c7_least")), ("c7_corner_least", "bound", W(0.80, 1.25, "8 input sets, three T")),
    ("c7_corner_most", "bound", W(0.80, 1.25, "8 input sets, three T")),
    *[(n, "value", V(1e-3)) for n in ("c7_lean_min", "c7_lean_max", "c7_loaded_min", "c7_loaded_max", "c7_ratio_min", "c7_ratio_max", "c7_same_min",
                                      "c7_same_max", "c7_cross_min", "c7_cross_max")],
    ("c8_least", "value", V(0.01)), ("c8_most", "value", V(0.01)), ("c8_closed_min", "value", V()), ("c8_closed_max", "value", V()),
    ("c9_least", "bound", W(0.95, 1.05, "lean over loaded, equal contact time, all inputs")), ("c9_most", "bound", W(0.95, 1.05, "as c9_least")),
    *[(n, "value", V(1e-3)) for n in ("c9_bias_min", "c9_bias_max", "c9_cross_min", "c9_cross_max")],
    ("c10_gap", "bound", W(None, 1e-5, "extrapolated flux, frozen rate, three loadings", "tolerance")),
    ("c11_flux", "bound", W(None, 1e-4, "against data/check_values_baseline.csv, three loadings", "tolerance")),
    ("c11_space_min", "bound", W(1.8, 2.2, "self-convergence", "theory")), ("c11_space_max", "bound", W(1.8, 2.2, "self-convergence", "theory")),
    ("c11_time_min", "bound", W(0.9, 1.1, "self-convergence", "theory")), ("c11_time_max", "bound", W(0.9, 1.1, "self-convergence", "theory")),
    ("c11_roundoff", "bound", W(1e3, None, "last step of the space ladder over the balance error of the same solves")),
    ("c12_exponent", "bound", W(-0.55, -0.45, "(k tau)^(-1/2)", "theory")), ("c12_gap_100", "value", V(0.01)),
    ("c13_closure", "bound", W(None, 1e-9, "balance of the scheme", "identity")),
    ("jac_error", "bound", W(None, 1e-3, "check_jacobian", "tolerance")),
    *[(f"c14_gain_{ms}", "bound", W(None, 0.9, "uniform over local mean difference; below 1 favours uniform")) for ms in (5, 10, 20)],
    ("c14_below", "exact", dict(note="of 59 solutions, lowest count over 8 input sets; ratio below 0.99, as the coarse grid errs by 0.006")),
    *[(n, "value", V(1e-3)) for n in ("c14_law_mean", "c14_mean_lo", "c14_mean_hi", "c14_fig14_mean", "c14_uniform_5", "c14_uniform_10", "c14_uniform_20",
                                      "c14_local_5", "c14_local_10", "c14_local_20")],
    ("c14_runs", "exact", dict(note="runs of Fig. 14 inside the ranges of Table 3")),
    ("c15_slope_base", "value", V(1e-3)), ("c15_level_base", "value", V(1e-3)),
    *[(f"use_{w}_{r}_{e}", "value", V(1e-3)) for w in ("lean", "loaded") for r in ("markers", "fig14") for e in ("min", "max")],
    *[(n, "value", V(1e-3)) for n in ("sol_3M_min", "sol_3M_max", "sol_rich_min", "sol_rich_max", "sol_height_short", "sol_rich_e_max", "sol_5M_min", "sol_5M_max")],
    ("plus_high", "value", V(1e-3)), ("plus_low", "value", V(0.05)),
]
MARGIN = {"c4_above": "c4_above_margin", "c6_below": "c6_margin", "c6_low_8": "c6_pair_margin"}
for name, kind, opt in SPEC:
    if name in MARGIN:
        opt = opt | {"margin": float(B[MARGIN[name]])}
    if kind == "exact":
        claims.exact(name, int(B[name]), **opt)
    else:
        getattr(claims, kind)(name, float(B[name]), **opt)

# %%
I0 = C0.inp
dig, sol, gap, fit, sgn = M.digits, M.solution_check, M.gap, M.fits, M.signs
fac, cor, bia, lin, use, bys = M.factors, M.factor_corners, M.bias, M.lines15, M.reuse, M.by_solution
reg = lambda D, c: M.regress(c)                    # noqa: E731
num, short = lambda D, c: M.numerics(c), lambda D, c: M.numerics(c, ladders=False)   # noqa: E731
lev = lambda D, c: M.level(D, c)                   # noqa: E731
lev10 = lambda D, c: M.level(D, replace(c, corners=c.corners[:1]), (0.01,))          # noqa: E731
sign44 = lambda D, c: dict.fromkeys(("plus_low", "plus_high"), M.flux(303, 5, 0.3015, replace(c.inp, reverse=1.0)) / M.flux(303, 5, 0.3015, c.inp) - 1)  # noqa: E731
ROWS = [  # (label, study choices, studies rerun)
    ("Table 4 regressed with base-10 logarithms", replace(C0, log10_slope=True), (reg,)),
    ("k_H2O at 323 K typed 221.1 for 122.1", replace(C0, kw_323=221.1), (reg,)),
    ("k_app axis read with 1 % stretch per decade", replace(C0, axis_stretch=1.01), (dig, gap, fit)),
    ("last marker of Fig. 14 dropped", replace(C0, drop_last=True), (dig, sgn)),
    ("rate axis of Fig. 15 read 1 % high", replace(C0, fig15_scale=1.01), (dig,)),
    ("K8 of Table 2 doubled", replace(C0, inp=replace(I0, k8_scale=2.0)), (sol,)),
    ("lean and loaded exchanged in Figs. 7 and 8", replace(C0, swap_series=True), (gap,)),
    ("water content constant, 55.5 mol/dm3", replace(C0, inp=replace(I0, water_const=55.5)), (gap, fit, bys)),
    ("density 1.10 kg/dm3 in the limit", replace(C0, rho_bound=1.10), (gap,)),
    ("all series A markers above 2 mol/dm3 used", replace(C0, window_A=(2.0, 10.0)), (gap,)),
    ("Table 3 lines compared at 3.0 mol/dm3", replace(C0, table3_m=3.0), (gap,)),
    ("first reading of Figs. 7 and 8", replace(C0, reading="first"), (gap, fit, bys)),
    ("zero of Fig. 14 moved by 0.03", replace(C0, er_shift=0.03), (dig, sgn, bys)),
    ("zero of Fig. 14 moved by 0.12", replace(C0, er_shift=0.12), (lev,)),
    ("lean and loaded exchanged in Fig. 14", replace(C0, swap_pair=True), (sgn, fac, cor)),
    ("limit of the pairs 8 instead of 5.5 mol/dm3", replace(C0, pair_limit=8.0), (sgn,)),
    ("no depletion: reaction at the bulk composition", replace(C0, inp=replace(I0, deplete=False)), (fac, lev10)),
    ("one MEA per CO2 in the lean solution only", replace(C0, one_mea_in_B=True), (bia,)),
    ("upper end of series B 5.0 instead of 5.6 mol/dm3", replace(C0, b_max=5.0), (lev,)),
    ("inputs of the plan: diffusivity ratio 0.6, solubility ratio 1", replace(C0, inp=M.PLAN, sets15=C0.sets15[1::-1]), (fac, lin, bia)),
    ("frozen rate 1 % high", replace(C0, frozen_k=1.01), (short,)),
    ("closed form with C* instead of C* - C0", replace(C0, closed_dc_full=True), (short,)),
    ("diffusivity of MEA and ions 2 % high", replace(C0, inp=replace(I0, ratio_scale=1.02)), (short,)),
    ("cell centres moved by a quarter cell", replace(C0, inp=replace(I0, shift_centres=0.25)), (num,)),
    ("order in time read from extrapolated fluxes", replace(C0, time_extrapolated=True), (num,)),
    ("thin-layer route without its memory", replace(C0, memory=False), (short,)),
    ("carbamate flux through the interface", replace(C0, inp=replace(I0, wall_xi=0.01)), (num,)),
    ("Jacobian without the reaction 1 %", replace(C0, inp=replace(I0, jac_source=0.99)), (short,)),
    ("factor 1.1 in place of the measured ones", replace(C0, reuse_f=1.1), (use,)),
    ("Eq. 44 sign effect at a loading of 0.3015", C0, (sign44,)),
]
claims.define_rows([r[0] for r in ROWS])
_t, BREAK = time.time(), []
for row, cfg, studies in ROWS:
    d = {}
    for st in studies:
        d.update(st(DATA, cfg))
    for name, _, _ in SPEC:
        if name in d:
            BREAK.append((row, name, float(d[name]), claims.breaks(row, name, float(d[name]))))
TIMES["break table"] = time.time() - _t
print(f"{'injected defect or competing reading':<62} {'failed':>6}  examples (claim: value with the defect)")
for row, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == row and c_]
    print(f"{row:<62} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_open = sorted(set(claims.metrics) - {m_ for _, m_, _, c_ in BREAK if c_})
print(f"\n{len(ROWS)} rows, {len(claims.metrics)} claims; not failed by any row: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %%
for lit, name in (("1.26", "c4_ratio_293"), ("1.46", "c4_ratio_333"), ("1.07", "c4_law_min"), ("1.15", "c4_law_max"), ("1.27", "c4_bound_max"),
                  ("6 %", "law_lean_least"), ("26 %", "law_lean_most"), ("7 %", "law_loaded_most"), ("59", "c6_below"), ("16 %", "c6_mean_low"),
                  ("10", "c6_low_8"), ("10", "c6_low_of_8")):
    claims.says(lit.replace(" %", "%"), name)

# %% [markdown]
# **What the page does not claim.** That the law is wrong as a correlation, or that another mechanism is at work. That the remaining
# ratio is kinetic: a product of solubility and square root of diffusivity that is lower in the loaded solution than the correlations
# say would look the same. That the absorption rates of Fig. 15 are reproduced: the page's
# properties are not the paper's. That loading and total MEA can be told apart in these data.

# %% [markdown]
# ## What pymrm adds
#
# The gap at equal free MEA, its limit and the signs of Fig. 14 are arithmetic on printed and digitised numbers and need no
# pymrm. pymrm solves the transient penetration model with the reversible reaction and the charge balance in one Newton
# system. That gives the level that depletion causes in Fig. 14, turns a ratio of enhancement
# factors into a ratio of rates where MEA is depleted, and supplies the column estimates. `pymrm.checks` supplies the observed orders and
# the Jacobian check. The paper solved a model of the same kind for eight species.

# %% [markdown]
# ## Reuse
#
# - **Flux for your own condition:** `absorption_flux(T, M0, alpha, p_co2, tau, f)` in mol/(m² s), CO2 pressure at the interface in kPa. For a column take
#   $\tau = 4D/(\pi k_L^2)$. It stops outside the measured range and when the solution would give off CO2.
# - **Bracket the rate instead of trusting one value.** Run the lean end with `f` = 1 and with the factor of Fig. 14 for its temperature (table in Results 3). The cell below does it for a temperature between two measured ones.
#   The factors belong to about 2.1 mol/dm³ free MEA; for other solutions use the table in Results 4 for the sign and size.
# - **Say what a published constant is.** Before a constant goes into a model with local concentrations, find out whether it was derived as uniform over the depth.
# - **Another amine:** change `TABLE2`, `EQ42` and `EQ43`, and the stoichiometry in `Penetration.source`. That was not tried here.
# - **Related pages:** `F3.5` (steady film with several amines), `F3.1` (enhancement factor and its limits), `A3.2` (penetration without
#   reaction), `C2.25` (a rate constant belongs with the solubility and diffusivity it was derived with; there the properties, here the loading).

# %%
fl = B["_factor"]
print("CO2 pressure 10 kPa, contact time 0.2 s, 318 K; flux in mol/(m2 s)")
for who, M0, al in (("lean", 3, 0.143), ("loaded", 5, 0.294)):
    f_ = float(np.interp(318, T, [r[who] for r in fl]))
    a, b = M.absorption_flux(318, M0, al, 10.0, 0.2), M.absorption_flux(318, M0, al, 10.0, 0.2, f_)
    print(f"  {who:<7} {M0} mol/dm3 at {al}: law {a:.3e}, with factor {f_:.2f} {b:.3e} ({100 * (b / a - 1):+.0f} %)")
try:
    M.absorption_flux(333, 5, 0.47, 10.0, 0.2)
except ValueError as err:
    print("  333 K, 5 mol/dm3 at 0.47:", err)

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

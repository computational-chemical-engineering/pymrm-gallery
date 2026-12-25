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
# title: "The termolecular rate law for CO2 in loaded MEA, tested on two solutions with nearly equal free MEA (Aboudheir et al. 2003)"
# description: "A rate law for CO2 absorption into amine solution that already carries CO2, set against the measurements it was fitted to: at nearly equal free amine, the measured constant per mole of free amine in 3 mol/dm3 MEA with little CO2 is 1.26 to 1.46 times that in 5 mol/dm3 MEA with more CO2, where the law gives 1.07 to 1.15. The error goes with the total MEA; the cause is not established."
# categories: [sec:C, struct:S4, struct:S10, tier:T1, data:tier2]
# date: 2026-12-24
# ---
#
# # The termolecular rate law for CO2 in loaded MEA, tested on two solutions with nearly equal free MEA
#
# **Catalog ID:** `C2.24` · **Structures:** `S4`, `S10` · **Tier:** T1
#
# Absorber design for washing CO2 out of flue gas with aqueous monoethanolamine (MEA) needs the reaction rate in solution that
# already holds CO2. Aboudheir et al. (2003) measured apparent rate constants (the rate per mole of dissolved CO2) at 293 to 333
# K and fitted one law in which only water and free MEA (neither bound to CO2 nor protonated) count. **Two of their solutions
# have nearly the same free MEA, 3 mol/dm³ MEA with little CO2 and 5 mol/dm³ with more; divided by the free MEA, the measured
# constant of the first is on average 1.39 times that of the second, where the law gives at most 1.15.** The law is up to 26 %
# too low for the first and within 7 % for the second; the authors print mean deviations up to 22 % per temperature. The pair
# differs in total MEA and in CO2; in a second set of runs at these totals the error goes with total MEA. The cause is not
# established.
#
# The first solution has an inferred loading (mol CO2 per mol MEA) of about 0.14, the second of about 0.29; the paper prints neither the
# loading nor the total MEA of a marker. Whatever positive values the two constants of the law take, it gives at most 1.27 for this pair
# at equal density. The measured ratio is above that at 303 to 333 K; at 293 K the comparison is undecided.
#
# In the second set of runs (Fig. 14 of the paper) the predicted enhancement factor (absorption with reaction over absorption
# without) is below the measured one in all 59 runs, by 16 % on average. At similar loading it falls further short at 3 than at 5 mol/dm³ total
# MEA in 20 of 20 comparisons, by 2 to 16 %. At these two totals a loading between nearly 0 and about 0.3 changes the ratio by at most 8 %;
# near 0.48 the ratio is lower at both. The
# general level need not be an error of the rate: MEA is used up at the interface (depletion), and a law fitted to constants
# that were taken as uniform over the depth, then used with the local free MEA, gives about 15 % too little by itself with the inputs of
# this page, and 9 to 33 % over the range of inputs that the paper does not print. The paper does not say which of the two its constants are: its
# notation calls them pseudo-first-order (p. 5208), its introduction rejects that assumption (p. 5197), and the details of the model
# are in a companion paper (Can. J. Chem. Eng. 81, 604-612, 2003) that was not read for this page.
#
# The authors show the difference themselves: in their Fig. 8 (p. 5203) the series with less CO2 lies above the other at the same
# free MEA, and the lines of their Table 3 differ by a factor 1.40 to 1.53 at 2.15 mol/dm³. They say that the apparent rate constant
# falls with loading and explain it by lower concentrations of free MEA and hydroxyl ions. This page adds the comparison with
# their final law, the limit for any two constants, and what it means for a column.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.2"  # replaced by the release tag at publication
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
import warnings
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
# Aboudheir et al. let CO2 at atmospheric pressure absorb into a laminar jet for 5 to 20 ms. For each run they adjusted an
# apparent rate constant $k_{app}$ until a numerical absorption model gave the measured enhancement factor (Eq. 40,
# p. 5201). They split the constants into series A (total CO2 about 1.8 mol/dm³) and series B (about 0.6 mol/dm³), fitted a power law to each
# (Table 3), and then fitted one law to all of them (Eqs. 41 to 43). From the fits they conclude that "all the observed
# phenomena of CO2 absorption into highly loaded and concentrated MEA solutions can be explained by the termolecular
# mechanism" (p. 5208). This page asks one narrow question about that: does the law follow the measurements for two
# solutions with the same free MEA but different total MEA and loading?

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
# | contact time | 10 ms | 5 to 20 ms | the range on p. 5206; no value for the runs of Figs. 7, 8 and 14 |
# | equilibrium constant of Eq. 44 | $K_2/K_8$ of Table 2 | | puts the bulk at equilibrium |
# | reactions of CO2 with water and hydroxide | left out | | constants not printed |
#
# The paper sets as an objective that properties "should be estimated as a function of temperature, MEA concentration, and
# CO2-loading" (p. 5197). The density and viscosity correlation is for partly carbonated solutions (title of Weiland et al.,
# p. 5210); for solubility and diffusivity p. 5202 does not say whether the loading is in them.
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
# Neither the total MEA nor the loading of a marker is printed. Both are **inferred**: in the PDF the markers of Fig. 14 are drawn in blocks of 3, 5, 7
# and 9 mol/dm³ total MEA, the markers of Figs. 7 and 8 have the same free MEA, and Table 2 turns free into total.
# Two checks of this follow.
#
# Figs. 10 and 12 (vector) together give the constants of Hikita et al. (1979) at 298 K, for loaded and unloaded solution;
# they are used in Results 2. Not used: Fig. 9 (one constant per series and temperature, with the order in free MEA set to one), Fig. 11
# and Fig. 13 (literature data for which the figures name no loading).

# %%
NAMES = {"fig7": "fig7", "fig8": "fig8", "fig7_first": "fig7-first-reading", "fig8_first": "fig8-first-reading",
         "fig14": "fig14", "fig15": "fig15", "hikita": "fig10-12-hikita"}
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
print(f"303 K, 5 mol/dm3 at a loading of 0.3015: {p.inp.n} cells, {p.inp.nt} steps, mean flux {1e3 * p.solve()['flux']:.4f} mol/(m2 s)")

# %% [markdown]
# ## Results
#
# ### 1. Two solutions with nearly the same free MEA
#
# Near 2.1 mol/dm³ free MEA the paper has two solutions: 3 mol/dm³ total MEA at a loading of about 0.14 (series B) and
# 5 mol/dm³ at about 0.29 (series A). They differ in total MEA as well as in CO2; at equal free MEA the two go together, so
# this pair cannot tell one from the other. Section 2 returns to that.

# %%
_t = time.time()
for study in (M.gap, M.fits):
    B.update(study(DATA, C0))
TIMES["markers"] = time.time() - _t
pr, pf = B["_pair"], B["_pair_first"]
print("k_app per mole of free MEA, 3 mol/dm3 at 0.14 over 5 mol/dm3 at 0.29 (geometric means of the replicates)")
print(f"{'T, K':<46}" + "".join(f"{r['T']:>8d}" for r in pr))
for lab, key, fmt in (("free MEA of the 3 mol/dm3 solution", "mB", ".2f"), ("free MEA of the 5 mol/dm3 solution", "mA", ".2f"),
                      ("measured ratio (Figs. 7, 8)", "ratio", ".3f"), ("  its reading error (1 s)", "err", ".3f"),
                      ("  lowest over highest replicate", "lo", ".3f"), ("  highest over lowest replicate", "hi", ".3f"),
                      ("law, Eqs. 41 to 43", "law", ".3f"), ("limit for positive constants, density 1.00", "bound", ".3f"),
                      ("  same at density 1.05", "bound_page", ".3f"), ("  same, 3 mol/dm3 at 1.03, 5 mol/dm3 at 1.07", "bound_denser", ".3f"),
                      ("law over measured - 1, 3 mol/dm3", "devB", "+.3f"), ("law over measured - 1, 5 mol/dm3", "devA", "+.3f"),
                      ("fitted lines of Table 3 at 2.15 mol/dm3", "table3", ".3f"),
                      ("density excess of the 3 mol/dm3 one needed", "rho", "+.3f")):
    print(f"{lab:<46}" + "".join(f"{format(r[key], fmt):>8}" for r in pr))
print(f"{'measured ratio, first reading':<46}" + "".join(f"{r['ratio']:8.3f}" for r in pf))
print(f"{'left over after refitting both constants':<46}" + "".join(f"{r['left_two']:8.3f}" for r in B["_fit"]))

# %%
T = np.array(M.T_SET)
g = lambda k: np.array([r[k] for r in pr])
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for s, lab, col, mk_ in (("B", "3 mol/dm³ MEA, loading 0.14", "C0", "o"), ("A", "5 mol/dm³ MEA, loading 0.29", "C3", "s")):
    q = [r for r in M.markers(DATA, C0) if r["s"] == s and 2.0 < r["m"] < 2.2]
    ax[0].errorbar([r["T"] for r in q], [r["k"] / r["m"] / 1e3 for r in q], yerr=[r["k"] / r["m"] / 1e3 * np.hypot(r["ek"], r["ex"]) for r in q],
                   fmt=mk_, color=col, mfc="none", capsize=2, label=lab)
    tt = np.linspace(293, 333, 41)
    M0, al, m_ = (3, 0.144, 2.14) if s == "B" else (5, 0.294, 2.09)
    ax[0].plot(tt, [M.law(t, m_, M.water(M0, al)) / m_ / 1e3 for t in tt], color=col, label="law, " + lab.split(" MEA")[0])
ax[0].set(yscale="log", xlabel="temperature, K", ylabel="$k_{app}$/[free MEA], 10³ dm³/(mol s)", title="Measured constants and the law")
ax[0].legend(fontsize=8)
ax[1].fill_between(T, 1, g("bound"), color="0.85", label="within reach of positive constants\n(equal density)")
ax[1].errorbar(T, g("ratio"), yerr=g("err"), fmt="ko", capsize=3, label="measured, with reading error")
ax[1].vlines(T, g("lo"), g("hi"), color="0.5", lw=1, label="extreme replicates")
ax[1].plot(T, g("law"), "C1-", label="law of the paper")
ax[1].set(ylim=(1, 1.8), xlabel="temperature, K", ylabel="3 mol/dm³ (0.14) over 5 mol/dm³ (0.29)", title="Ratio at nearly equal free MEA")
ax[1].legend(fontsize=8, loc="upper left")
for a_ in ax:
    a_.set_xticks(T)
plt.tight_layout()
plt.show()
say("**The measured ratio is <<c4_ratio_293:.2f>>, <<c4_ratio_303:.2f>>, <<c4_ratio_313:.2f>>, <<c4_ratio_323:.2f>> and <<c4_ratio_333:.2f>> from 293 to 333 K; "
    "the law gives <<c4_law_min:.2f>> to <<c4_law_max:.2f>>.** The most that any non-negative constants can give is <<c4_bound_max:.2f>> (density of both solutions 1.00 kg/dm³; "
    "a higher density gives less). The measured ratio is above that at 303 to 333 K, by at least <<_h:.1f>> %, so at <<c4_above:d>> of 5 temperatures. "
    "At 293 K it lies between the limits for densities of 1.00 and 1.05 kg/dm³ (<<c4_bound_max:.2f>> and <<c4_limit_293:.2f>>) and its reading error is <<c4_err_293:.2f>>, so that temperature decides nothing. "
    "If the 5 mol/dm³ solution is 4 % denser (1.03 and 1.07) the limit is <<c4_limit_293_denser:.2f>>. "
    "The geometric mean over the five temperatures is <<c4_mean:.2f>>, with a standard error of <<c4_se:p1>> %.\n\n"
    "How firm is this? The reading error of a ratio is up to <<c4_err_max:p1>> %. A harder test: at 333 K the bitmap of Fig. 7 gives <<c5_bitmap:.2f>> where the exact positions of Fig. 8 give "
    "<<c4_ratio_333:.2f>>, because the bitmap hides the lowest marker of the 5 mol/dm³ solution. The first reading gives a mean of <<c4_first_mean:.2f>> and also exceeds the limit "
    "at 303 to 333 K, by at least <<_f:.1f>> %. Even the lowest replicate at 3 mol/dm³ over the highest at 5 mol/dm³ exceeds it at <<c4_extremes_above:d>> of 5 temperatures. "
    "If the doubtful crosses at 323 K were not there, that temperature would have no pair and the other three would stand.\n\n"
    "The limit is taken at equal density; a denser 5 mol/dm³ solution lowers it. To explain the ratios at 303 to 333 K by water alone, the 3 mol/dm³ solution would have to be denser by "
    "<<c4_rho_least:p0>> to <<c4_rho_most:p0>> % (5 mol/dm³ solution at 1.05 kg/dm³). The fitted lines of Table 3 at 2.15 mol/dm³ give larger ratios, <<c4_table3_min:.2f>> to <<c4_table3_max:.2f>>; they are "
    "fits over the whole range of each series, not measurements at this composition.",
    _h=100 * (B["c4_hot_least"] - 1), _f=100 * (B["c4_first_least"] - 1))

# %% [markdown]
# ### 2. One variable at a time
#
# The pair changes total MEA and loading together. The other solutions of the paper separate them. Free MEA changes in both comparisons, and
# the groups of loading are not exact: about 0.1 means 0.14 to 0.15 at 3 mol/dm³ and 0.09 to 0.11 at 5 and 7 mol/dm³. Fig. 14 holds 59
# runs that were not used for the law (p. 5206), at 3 to 9 mol/dm³ total MEA; the authors report a mean absolute deviation of 15.9 %,
# largest 33.5 %, and call the agreement good. Figs. 7 and 8 hold the constants to which the law was fitted. The
# table gives predicted over measured: enhancement factors in Fig. 14, rate constants in Figs. 7 and 8.

# %%
_t = time.time()
for study in (M.signs, M.one_variable, M.hikita):
    B.update(study(DATA, C0))
print("predicted over measured, geometric mean over the temperatures (number of temperatures)")
for part, mean, num_ in (("Fig. 14, enhancement factors", "_mean14", "_n14"), ("Figs. 7 and 8, rate constants", "_mean78", "_n78")):
    print(f"{part:<34}" + "".join(f"{'loading ' + g_:>20}" for g_ in M.LOADINGS))
    for M0 in (3, 5, 7, 9):
        print(f"  {M0} mol/dm3 total MEA             " + "".join(f"{B[mean][M0, g_]:16.3f} ({B[num_][M0, g_]})" if (M0, g_) in B[mean] else f"{'-':>20}" for g_ in M.LOADINGS))
print("\nquotient of predicted over measured when one variable changes, at fixed temperature: geometric mean (least to most)")
print(f"{'changed':<34}{'fixed':<18}{'Fig. 14':>22}{'Figs. 7 and 8':>24}")
show = lambda v: f"{M.GEO(v):.2f} ({v.min():.2f} to {v.max():.2f})" if len(v) else "-"
for what, fixed, a, b in B["_quotients"]:
    if len(a):
        print(f"{what:<34}{fixed if 'mol' in fixed else 'loading ' + fixed:<18}{show(a):>22}{show(b):>24}")
print("\n T, K   mean |law/measured - 1| in %, all markers, constants of Table 4      refitted at each T, %, with one term or factor more")
print("        printed   water by mass balance   water 55.5 mol/dm3       two constants   hydroxyl   loading   total CO2   total MEA")
for r in B["_fit"]:
    print(f"{r['T']:5d} {r['printed']:9.1f} {r['aad_mass']:16.1f} {r['aad_const']:21.1f} {r['two']:21.1f} {r['oh']:12.1f} {r['load']:9.1f} {r['co2']:11.1f} {r['mea']:11.1f}")
say("**Between 3 and 5 mol/dm³ the error of the law goes with the total MEA.** At the same temperature and about the same loading the ratio of Fig. 14 is lower at 3 than at 5 mol/dm³ in <<one_total_n:d>> of "
    "<<one_total_of:d>> comparisons, by <<one_total_least:p0>> to <<one_total_most:p0>> %. At fixed total MEA of 3 or 5 mol/dm³ a loading of about 0.28 instead of nearly 0 changes it by at most <<one_load_most:p0>> % "
    "at one temperature and by at most <<one_load_mean:p0>> % in the mean over the temperatures; with the solutions at about 0.1 in between, the largest change is <<one_load_step:p0>> %. "
    "The markers of Figs. 7 and 8 scatter more and show the same: 5 over 3 mol/dm³ gives <<one78_total_10:.2f>>, <<one78_total_28:.2f>> and <<one78_total_48:.2f>> at loadings of about 0.1, 0.28 and 0.48 "
    "(above 1 in <<one78_total_n:d>> of <<one78_total_of:d>> comparisons), while a loading of about 0.28 instead of 0.1 gives <<one78_load_3:.2f>> at 3 and <<one78_load_5:.2f>> at 5 mol/dm³. "
    "The paper itself prints one deviation, 9.3 %, for 5 mol/dm³ at loadings of about 0.1 and 0.3 (p. 5207).\n\n"
    "**What does not fit.** At about 0.48 the ratio is lower than at 0.1 at both 3 and 5 mol/dm³ in Fig. 14; the paper gives 14.5 % there and places its higher deviations in highly loaded solution and above 7 mol/dm³ free MEA (p. 5207). "
    "At 7 and 9 mol/dm³ the pattern is not regular: the ratio does not go on rising with total MEA in solutions with little CO2 (<<_n7:.2f>> at 7 and <<_n9:.2f>> at 9 mol/dm³ in the first column). "
    "And at 7 mol/dm³ the loading does matter: about 0.28 instead of 0.1 raises it by a factor <<one78_load_7:.2f>> in Figs. 7 and 8 and <<one14_load_7:.2f>> in Fig. 14, at three temperatures.\n\n"
    "**The two data sets rank the solutions alike.** Over the <<rank_n:d>> solutions that they share, the rank correlation (Spearman) of the two ratios is <<rank_sets:.2f>>. Both come from one apparatus and one set of property correlations.\n\n"
    "**No cause follows from this.** With both constants refitted at each temperature the mean deviation is <<fit_aad_two:.1f>> %, and a factor <<fit_left_min:.2f>> to <<fit_left_max:.2f>> remains between the two solutions of section 1 at 303 to 333 K "
    "(<<fit_left_293:.2f>> at 293 K). One more factor in loading brings the deviation to <<fit_aad_load:.1f>> %, one in total CO2 to <<fit_aad_co2:.1f>> %, one in total MEA to <<fit_aad_mea:.1f>> %, a term with hydroxyl to <<fit_aad_oh:.1f>> % "
    "(the authors' regression kept no such term, p. 5208). They do about equally well, so the data do not single out one of them.\n\n"
    "**Another laboratory.** Figs. 10 and 12 show nine constants of Hikita et al. (1979) at 298 K, four of them for loaded solution. Near 1 mol/dm³ free MEA the constant per mole of free MEA is <<hik_loaded:.0f>> dm³/(mol s) in the loaded "
    "and <<hik_unloaded:.0f>> in the unloaded solution (constants of Fig. 12; <<hik_loaded_fig10:.0f>> and <<hik_unloaded_fig10:.0f>> with those of Fig. 10, whose axis is coarser): no difference within the reading error of 2 to 3 %. At the same free MEA a loaded solution also holds more MEA in total, so this pair too changes both. "
    "The paper prints a mean deviation of its law of 19.4 % for the unloaded and 25.6 % for the loaded solutions (p. 5205); the loaded ones include the two lowest free MEA concentrations, where the law is furthest below. "
    "The limits of this: one pair at one temperature, total MEA and loading of the loaded solution are not printed, and the authors call the solubilities behind these data incorrect (p. 5205).\n\n"
    "**The water content** is a reading. The printed deviations of Table 4 are nearer to the mass balance at 303 to 333 K and nearer to constant water at 293 K. With constant "
    "water the law has no difference between the two solutions of section 1 except through the small difference in free MEA, so the ratio left over would be larger.",
    _n7=B["_mean14"][7, "near 0"], _n9=B["_mean14"][9, "near 0"])

# %% [markdown]
# ### 3. What depletion at the interface does
#
# When the rate constant is taken as one value over the whole depth, the closed form of Danckwerts gives the flux. In
# the model the law acts on the local free MEA, which drops near the interface. The flux is then lower. If
# the constants of Figs. 7 and 8 are uniform values, the law fitted to them must give too little when it is put
# into a model with local concentrations. The paper defines $r = k_{app}[CO_2]$ (Table 3) and adjusts one $k_{app}$ per run (p. 5201), but does not
# say how it varies with depth. Both readings are compared with Fig. 14, with nothing fitted to it.

# %%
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

# %%
_t = time.time()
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
say("**Depletion is enough to give the level of Fig. 14.** With the same law on both sides, the flux with local concentrations is on average <<c14_low:p0>> % below the closed form at the page's inputs, "
    "<<c14_low_least:p0>> % below it at the mildest and <<c14_low_most:p0>> % at the strongest inputs (contact time 5 and 20 ms, solubility ratio 0.7 and 1, diffusivity ratio 1 and 0.4); it is lower in all <<c14_below:d>> solutions at both. "
    "For the <<c14_runs:d>> runs inside the ranges of Table 3, uniform constants come closer to Fig. 14 than local ones at 5, 10 and 20 ms, though at 20 ms by little: the mean difference is "
    "<<c14_gain_20:.2f>> times that of local constants there, <<c14_gain_5:.2f>> times at 5 ms. So the mean shortfall of <<c6_mean_low:p0>> % in Fig. 14 does not show that the rate is too low. It does not show the opposite either; "
    "another property could shift the level as well.")

# %%
print("factor by which both constants must be raised to give the measured enhancement of Fig. 14 (10 ms)")
print(" T, K  3 mol/dm3 (0.14)  5 mol/dm3 (0.29)  quotient   closed form   left over by the law in Figs. 7, 8   closed-form constant/true: 5, 3 mol/dm3")
for r, b in zip(B["_factor"], B["_bias"]):
    print(f"{r['T']:5d} {r['3M']:13.2f} {r['5M']:17.2f} {r['ratio']:12.3f} {r['closed']:13.3f} {r['left']:22.3f} {b[0]:34.3f} {b[1]:7.3f}")
print("\ninputs against the lines of Fig. 15: root mean square of ln(page/paper) over the three lines")
for q in B["_lines"]:
    print(f"  diffusivity ratio {q['ratio']}, solubility ratio {q['chi']}: slope {q['slope_err']:.3f}, level {q['level_err']:.3f}")
say("**At equal contact time depletion does not explain the difference between the two solutions.** It lowers a constant read with the closed form to <<c9_bias_min:.2f>> to <<c9_bias_max:.2f>> of the true one, but by the "
    "same factor in both: 3 over 5 mol/dm³ gives <<c9_least:.3f>> to <<c9_most:.3f>> at equal contact time, over all inputs tried. Contact times of 5 ms in one and 20 ms in the other solution would change "
    "that to <<c9_cross_min:.2f>> to <<c9_cross_max:.2f>>; the paper gives no contact time for the runs of Figs. 7, 8 and 14.\n\n"
    "**The two data sets ask for about the same correction.** To reach the measured enhancement of Fig. 14, both constants must be raised <<c7_3M_min:.2f>> to <<c7_3M_max:.2f>> times for 3 mol/dm³ at 0.14 and "
    "<<c7_5M_min:.2f>> to <<c7_5M_max:.2f>> times for 5 mol/dm³ at 0.29, a quotient of <<c7_ratio_min:.2f>> to <<c7_ratio_max:.2f>>. That is <<c7_least:.2f>> to <<c7_most:.2f>> times what the law leaves over in "
    "Figs. 7 and 8 (<<c7_corner_least:.2f>> to <<c7_corner_most:.2f>> over the inputs tried). At equal but unknown contact times the quotient is <<c7_same_min:.2f>> to <<c7_same_max:.2f>>, at unequal ones "
    "<<c7_cross_min:.2f>> to <<c7_cross_max:.2f>>. Both sets come from one apparatus and one set of "
    "property correlations, so their agreement says nothing about the cause.")

# %% [markdown]
# ### 4. What it means for a column
#
# In an absorber the CO2 pressure is about 10 kPa, not 1 atm, so depletion is smaller. When the liquid side controls, the
# packing height for a small step in loading goes as one over the flux. The table gives the height computed with the
# law over the height computed with the rate that the paper measured, for a contact time of 0.2 s (a liquid-side coefficient of about
# $10^{-4}$ m/s). The measured rate is taken in two ways: the markers of Figs. 7 and 8 as
# local constants, and the factor that Fig. 14 asks for. Total MEA is the same at both ends of an absorber, so the pair of
# section 1 is not its lean and rich end; a column stays in one row of total MEA in the tables below.

# %%
_t = time.time()
B.update(M.reuse(DATA, C0))
B.update(M.by_solution(DATA, C0))
FACTORS = M.factor_table(DATA)
B.update(M.advice(C0, FACTORS))
TIMES["column"] = time.time() - _t
print("solution of Figs. 7 and 8 (ranges over the temperatures measured)                                         runs of Fig. 14")
print("total MEA  loading  free MEA   temperatures   law/marker - 1, %   height with law, % (temperatures)       E_pred/E_exp")
for r in B["_solutions"]:
    print(f"{r['M0']:6d} {r['alpha']:11.2f} {r['m']:9.2f} {r['nT']:10d} {100 * r['dev_min']:+14.0f} to {100 * r['dev_max']:+3.0f} "
          f"{100 * r['h_min']:+15.0f} to {100 * r['h_max']:+3.0f}  ({r['nH']}) {r['e_min']:23.2f} to {r['e_max']:.2f}")
print("\nfactor on both rate constants that Fig. 14 asks for (loading in brackets)")
for M0, rows in FACTORS.items():
    for t, v in rows.items():
        print(f"  {M0} mol/dm3  {t} K  " + "   ".join(f"{f_:.2f} ({a_:.2f})" for a_, f_ in v))
say("- **3 mol/dm³ at a loading of 0.14: the height with the law is too large.** It is <<use_3M_markers_min:p0>> to <<use_3M_markers_max:p0>> % too large with the constants of Figs. 7 and 8, "
    "and <<use_3M_fig14_min:p0>> to <<use_3M_fig14_max:p0>> % with the factors from Fig. 14 (293 to 333 K, 10 kPa CO2, contact time 0.01 and 0.2 s).\n"
    "- **5 mol/dm³ at 0.29: close, and the side depends on the reading.** The height error is <<use_5M_markers_min:+.1%>> to <<use_5M_markers_max:+.1%>> with the constants of Figs. 7 and 8, "
    "<<use_5M_fig14_min:+.0%>> to <<use_5M_fig14_max:+.0%>> with the factors from Fig. 14.\n"
    "- **Other solutions.** For 5 mol/dm³ up to a loading of 0.3 the law is <<_l:.0f>> % below to <<_u:.0f>> % above the markers. At all three loadings of 3 mol/dm³ it is <<sol_3M_max:a0>> to <<sol_3M_min:a0>> % too low. For 7 and 9 mol/dm³ at a loading of 0.28 it is "
    "<<sol_rich_min:p0>> to <<sol_rich_max:p0>> % too high, and with those constants the height comes out up to <<sol_height_short:a0>> % too short. Fig. 14 ranks the solutions the same way (<<rank_top:d>> of the four highest ratios of Fig. 14 are among these), "
    "but there the law stays below the measurement (ratio up to <<sol_rich_e_max:.2f>>). A design with 7 mol/dm³ and that much CO2 should be run with both; for 9 mol/dm³ the page has only the factor of Figs. 7 and 8.\n"
    "- **One column, 5 mol/dm³ at both ends** (313 K, 10 kPa, 0.2 s). With its own factors the flux rises by <<adv_low:p0>> % at a loading of 0.15 and by <<adv_high:p0>> % at 0.45. The factor of the 3 mol/dm³ solution would give "
    "<<adv_other:p0>> % at 0.15, so that part of the packing would come out <<adv_short:a0>> % shorter than with its own factor.",
    _l=round(-100 * B["sol_5M_min"]), _u=round(100 * B["sol_5M_max"]))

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
B.update(M.printed_sign(C0))
say("- **Closed form.** With a uniform first-order rate the extrapolated pymrm flux agrees with Danckwerts' formula within 1e-5 (here <<c10_gap:.1e>>).\n"
    "- **Second integrator.** At the three loadings of Fig. 15 the extrapolated flux agrees with the check values from a different solver within 1e-4 (here <<c11_flux:.1e>>). Both discretise the same balances.\n"
    "- **Orders** by self-convergence: <<c11_space_min:.2f>> to <<c11_space_max:.2f>> in space, <<c11_time_min:.2f>> to <<c11_time_max:.2f>> in time (theory 2 and 1).\n"
    "- **A route without a differential equation in space.** For a reaction layer much thinner than the penetration depth, the flux follows from the interface composition and one integral over time. "
    "The gap to it falls with the rate as a power <<c12_exponent:.3f>> (theory -1/2), to <<c12_gap_100:p2>> % at 100 times the rate.\n"
    "- **Balance.** CO2 taken up equals the time integral of the interface flux to 1e-9 (an identity of the scheme). `check_jacobian` finds a difference of <<jac_error:.0e>>.\n"
    "- **The sign in Eq. 44.** The printed plus would change the flux by <<plus_high:p1>> % at a loading of 0.4725 and by <<plus_low:p3>> % at 0.0996. Two other misprints: Eq. 20 (p. 5199) prints [CO⁼] for [CO₃⁼], and Table 5 (p. 5205) cites Eqs. (6.4) and (6.5) for Eqs. 42 and 43.")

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
    ("c4_se", "value", V(1e-3)),
    ("c4_above", "exact", dict(margin=0.0, min_margin=0.005, note="of 5 temperatures; 293 K sits 0.8 % under the limit")),
    ("c4_hot_least", "bound", W(1.0, None, "303 to 333 K, second reading")),
    *[(n, "value", V(1e-3)) for n in ("c4_limit_293", "c4_limit_293_denser", "c4_err_293")], ("c4_first_mean", "value", V(1e-3)), ("c4_first_least", "bound", W(1.0, None, "303 to 333 K, first reading")),
    ("c4_extremes_above", "exact", dict(note="of 5 temperatures, lowest replicate at 3 over highest at 5 mol/dm3")),
    ("c4_err_max", "value", V()), ("c4_rho_least", "value", V(1e-3)), ("c4_rho_most", "value", V(1e-3)),
    ("c4_table3_min", "value", V()), ("c4_table3_max", "value", V()),
    ("c5_bitmap", "value", V()),
    ("law_3M_least", "value", V(1e-3)), ("law_3M_most", "value", V(1e-3)), ("law_5M_least", "value", V(1e-3)), ("law_5M_most", "value", V(1e-3)),
    ("fit_left_min", "value", V(1e-3)), ("fit_left_max", "value", V(1e-3)), ("fit_left_293", "value", V(1e-3)), ("fit_aad_two", "value", V(1e-3)),
    *[(f"fit_aad_{n}", "value", V(1e-3)) for n in ("oh", "load", "co2", "mea")],
    ("one_total_n", "exact", dict(margin=0.0, min_margin=0.01, note="5 over 3 mol/dm3 above 1 in Fig. 14; margin in the quotient, reading error 0.003")),
    ("one_total_of", "exact", dict(note="loading groups times temperatures")),
    ("one_total_least", "value", V(1e-3)), ("one_total_most", "value", V(1e-3)),
    ("one_load_most", "value", V(1e-3)), ("one_load_mean", "value", V(1e-3)), ("one_load_step", "value", V(1e-3)),
    ("one78_total_n", "exact", {}), *[(f"one78_{n}", "value", V(1e-3)) for n in ("total_10", "total_28", "total_48", "load_3", "load_5", "load_7")],
    ("one14_load_7", "value", V(1e-3)), ("rank_sets", "value", V(0.01)),
    ("hik_loaded", "value", V(1e-3)), ("hik_unloaded", "value", V(1e-3)),
    ("c6_below", "exact", dict(margin=0.0, min_margin=0.01, note="of 59 runs; margin in the ratio, reading error 0.003")),
    ("c7_least", "bound", W(0.80, 1.25, "quotient of Fig. 14 over that of Figs. 7 and 8, five T")),
    ("c7_most", "bound", W(0.80, 1.25, "as c7_least")), ("c7_corner_least", "bound", W(0.80, 1.25, "8 input sets, three T")),
    ("c7_corner_most", "bound", W(0.80, 1.25, "8 input sets, three T")),
    *[(n, "value", V(1e-3)) for n in ("c7_3M_min", "c7_3M_max", "c7_5M_min", "c7_5M_max", "c7_ratio_min", "c7_ratio_max", "c7_same_min",
                                      "c7_same_max", "c7_cross_min", "c7_cross_max")],
    ("c9_least", "bound", W(0.95, 1.05, "3 over 5 mol/dm3, equal contact time, all inputs")), ("c9_most", "bound", W(0.95, 1.05, "as c9_least")),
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
    ("c14_below", "exact", dict(note="of 59 solutions, lowest count over the two extreme input sets; ratio below 0.99, as the coarse grid errs by 0.006")),
    *[(n, "value", V(1e-3)) for n in ("c14_low", "c14_low_least", "c14_low_most", "c14_fig14_mean", "c14_uniform_5", "c14_uniform_10", "c14_uniform_20",
                                      "c14_local_5", "c14_local_10", "c14_local_20")],
    *[(f"use_{w}_{r}_{e}", "value", V(1e-3)) for w in ("3M", "5M") for r in ("markers", "fig14") for e in ("min", "max")],
    *[(n, "value", V(1e-3)) for n in ("sol_3M_min", "sol_3M_max", "sol_rich_min", "sol_rich_max", "sol_height_short", "sol_5M_min", "sol_5M_max")],
    *[(n, "value", V(1e-3)) for n in ("adv_low", "adv_high", "adv_other", "adv_short")],
    ("plus_high", "value", V(1e-3)), ("plus_low", "value", V(0.05)),
]
MARGIN = {"c4_above": "c4_above_margin", "c6_below": "c6_margin", "one_total_n": "one_total_margin"}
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
fac, cor, bia, use, bys = M.factors, M.factor_corners, M.bias, M.reuse, M.by_solution
one, hik = M.one_variable, M.hikita
reg = lambda D, c: M.regress(c)                    # noqa: E731
num = lambda *parts: lambda D, c: M.numerics(c, parts)   # noqa: E731
lev = lambda D, c: M.level(D, c)                   # noqa: E731
lev10 = lambda D, c: M.level(D, replace(c, corners=c.corners[:1]), (0.01,), every=6)          # noqa: E731
sign = lambda D, c: M.printed_sign(c)              # noqa: E731
adv = lambda D, c: M.advice(c, FACTORS)            # noqa: E731
ROWS = [  # (label, study choices, studies rerun)
    ("Table 4 regressed with base-10 logarithms", replace(C0, log10_slope=True), (reg,)),
    ("k_H2O at 323 K typed 221.1 for 122.1", replace(C0, kw_323=221.1), (reg,)),
    ("k_app axis read with 1 % stretch per decade", replace(C0, axis_stretch=1.01), (dig, gap, fit, one, bys)),
    ("one 5 mol/dm3 marker of Fig. 14 missed", replace(C0, drop_one=True), (dig, sgn, one)),
    ("rate axis of Fig. 15 read 1 % high", replace(C0, fig15_scale=1.01), (dig,)),
    ("k_app axis of Fig. 12 read 1 % high", replace(C0, hikita_scale=1.01), (hik,)),
    ("orders of series B in Table 3 read 0.05 high", replace(C0, order_shift_B=0.05), (gap,)),
    ("K8 of Table 2 doubled", replace(C0, inp=replace(I0, k8_scale=2.0)), (sol, sign)),
    ("3 and 5 mol/dm3 exchanged in Figs. 7 and 8", replace(C0, swap_series=True), (gap,)),
    ("3 and 5 mol/dm3 exchanged in the table of section 2", replace(C0, swap_total=True), (one,)),
    ("sensitivity: water content constant, 55.5 mol/dm3", replace(C0, inp=replace(I0, water_const=55.5)), (gap, fit, one)),
    ("sensitivity: density 1.10 kg/dm3 in the limit", replace(C0, rho_bound=1.10), (gap,)),
    ("all series A markers above 2 mol/dm3 used", replace(C0, window_A=(2.0, 10.0)), (gap,)),
    ("sensitivity: first reading of Figs. 7 and 8", replace(C0, reading="first"), (gap, fit, one)),
    ("zero of Fig. 14 moved by 0.03", replace(C0, er_shift=0.03), (dig, sgn, one)),
    ("zero of Fig. 14 moved by 0.12", replace(C0, er_shift=0.12), (lev, sgn)),
    ("3 and 5 mol/dm3 exchanged in the pair of Fig. 14", replace(C0, swap_pair=True), (fac, cor)),
    ("no depletion: reaction at the bulk composition (every sixth run)", replace(C0, inp=replace(I0, deplete=False)), (bia, lev10)),
    ("one MEA per CO2 in the 3 mol/dm3 solution only", replace(C0, one_mea_in_B=True), (bia,)),
    ("frozen rate 1 % high", replace(C0, frozen_k=1.01), (num("closed"),)),
    ("closed form with C* instead of C* - C0", replace(C0, closed_dc_full=True), (num("closed"),)),
    ("diffusivity of MEA and ions 2 % high", replace(C0, inp=replace(I0, ratio_scale=1.02)), (num("second", "thin"),)),
    ("cell centres moved by a quarter cell", replace(C0, inp=replace(I0, shift_centres=0.25)), (num("closed", "second", "space"),)),
    ("order in time read from extrapolated fluxes", replace(C0, time_extrapolated=True), (num("time"),)),
    ("thin-layer route without its memory", replace(C0, memory=False), (num("thin"),)),
    ("carbamate flux through the interface", replace(C0, inp=replace(I0, wall_xi=0.01)), (num("second", "space", "balance"),)),
    ("Jacobian without the reaction 1 %", replace(C0, inp=replace(I0, jac_source=0.99)), (num("jacobian"),)),
    ("divided by the factor on the rate instead of multiplied", replace(C0, invert_f=True), (use, adv)),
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
for lit, name in (("1.39", "c4_mean"), ("1.15", "c4_law_max"), ("26 %", "law_3M_most"), ("7 %", "law_5M_most"),
                  ("1.26", "c4_ratio_293"), ("1.46", "c4_ratio_333"), ("1.07", "c4_law_min"), ("1.27", "c4_bound_max"),
                  ("1.40", "c4_table3_min"), ("1.53", "c4_table3_max"), ("59", "c6_below"), ("16 %", "c6_mean_low"),
                  ("20", "one_total_n"), ("20", "one_total_of"), ("8 %", "one_load_step"), ("2 %", "one_total_least"), ("16 %", "one_total_most"), ("15 %", "c14_low"), ("9 %", "c14_low_least"), ("33 %", "c14_low_most")):
    claims.says(lit.replace(" %", "%"), name)

# %% [markdown]
# **What the page does not claim.** That the law is wrong as a correlation, or that another mechanism is at work. That the remaining
# ratio is kinetic: a product of solubility and square root of diffusivity that is lower in one of the solutions than the correlations
# say would look the same. That the absorption rates of Fig. 15 are reproduced: the page's
# properties are not the paper's. That total MEA is the cause: Fig. 14 orders the error that way between 3 and 5 mol/dm³, but a factor in
# loading or in total CO2 improves the fit to Figs. 7 and 8 as well as one in total MEA.

# %% [markdown]
# ## What pymrm adds
#
# The ratio at nearly equal free MEA, its limit and the table of section 2 are arithmetic on printed and digitised numbers and need no
# pymrm. pymrm solves the transient penetration model with the reversible reaction and the charge balance in one Newton
# system. That gives the level that depletion causes in Fig. 14, turns a ratio of enhancement
# factors into a ratio of rates where MEA is depleted, and supplies the column estimates. `pymrm.checks` supplies the observed orders and
# the Jacobian check. The paper solved a model of the same kind for eight species.

# %% [markdown]
# ## Reuse
#
# - **Flux for your own condition:** `absorption_flux(T, M0, alpha, p_co2, tau, f)` in mol/(m² s), CO2 pressure at the interface in kPa. For a column take
#   $\tau = 4D/(\pi k_L^2)$. It stops outside 293 to 333 K, 3 to 9 mol/dm³ and loadings of 0 to 0.5, and when the solution would give off CO2; pressure and contact time are not checked.
# - **Bracket the rate instead of trusting one value.** Run each end of the column with three values of `f`: 1; the factor that Fig. 14 asks for
#   at your own total MEA and loading, `table_factor(FACTORS, T, M0, alpha)`, linear between the runs of the table in Results 4 (3, 5 or 7 mol/dm³);
#   and the factor of Figs. 7 and 8, $1/(1+d/100)$ with $d$ the column "law/marker - 1, %" of the first table in Results 4. The first two are not
#   enough (that column gives a range over the temperatures: take its upper end, and the larger of two rows when your loading lies between them): at 7 mol/dm³ and a loading of 0.28 the law is above the markers of Figs. 7 and 8 and below the runs of Fig. 14 (last lines of the cell below). The lowest flux gives the largest height.
#   A column keeps its total MEA: do not carry a factor from 3 to 5 mol/dm³. Outside the table the function warns and returns nan, which `absorption_flux` refuses.
#   The factors belong to the default inputs of the jet (contact time 10 ms), which the paper does not print.
# - **Say what a published constant is.** Before a constant goes into a model with local concentrations, find out whether it was derived as uniform over the depth.
# - **Another amine:** change `TABLE2`, `EQ42` and `EQ43`, and the stoichiometry in `Penetration.source`. That was not tried here.
# - **Related pages:** `F3.5` (steady film with several amines), `F3.1` (enhancement factor and its limits), `A3.2` (penetration without
#   reaction), `C2.25` (a rate constant belongs with the solubility and diffusivity it was derived with).

# %%
print("5 mol/dm3 MEA, CO2 pressure 10 kPa, contact time 0.2 s, 313 K; flux in mol/(m2 s)")
for end, al in (("low", 0.15), ("high", 0.45)):
    f_ = M.table_factor(FACTORS, 313, 5, al)
    a, b = M.absorption_flux(313, 5, al, 10.0, 0.2), M.absorption_flux(313, 5, al, 10.0, 0.2, f_)
    print(f"  {end:<5} loading {al}: law {a:.3e}, with factor {f_:.2f} {b:.3e} ({100 * (b / a - 1):+.0f} %)")
r7 = next(r for r in B["_solutions"] if r["M0"] == 7 and abs(r["alpha"] - 0.28) < 0.03)
f_all = [1.0, M.table_factor(FACTORS, 313, 7, 0.28), 1 / (1 + r7["dev_min"]), 1 / (1 + r7["dev_max"])]
flux7 = [M.absorption_flux(313, 7, 0.28, 10.0, 0.2, f_) for f_ in f_all]
print("  7 mol/dm3 at 0.28, change of the flux against f = 1: factor of Fig. 14 %.2f: %+.0f %%; factors of Figs. 7 and 8 %.2f and %.2f: %+.0f and %+.0f %%"
      % (f_all[1], 100 * (flux7[1] / flux7[0] - 1), f_all[2], f_all[3], 100 * (flux7[2] / flux7[0] - 1), 100 * (flux7[3] / flux7[0] - 1)))
with warnings.catch_warnings(record=True) as told:
    warnings.simplefilter("always")
    print("  4 mol/dm3 at 0.15:", M.table_factor(FACTORS, 313, 4, 0.15), "with the warning:", told[-1].message)
try:
    M.absorption_flux(333, 5, 0.47, 10.0, 0.2)
except ValueError as err:
    print("  333 K, 5 mol/dm3 at 0.47:", err)

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

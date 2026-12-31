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
# title: "Grabow and Mavrikakis (2011): 49 surface steps to methanol, and how firmly the rates fix the route"
# description: "Methanol on copper by 49 surface steps: 33 printed sets of fitted energies put 71 to 83 % of it on formate, the CO2 route, at an industrial condition, and 42 to 67 % at a test condition inside the runs. Holding the share elsewhere and fitting again shows, by our estimate, how much room the rates leave."
# categories: [sec:C, struct:S1, struct:S10, tier:T2, data:tier2]
# date: 2026-12-31
# ---
#
# # Grabow and Mavrikakis (2011): 49 surface steps to methanol, and how firmly the rates fix the route
#
# **Catalog ID:** `C1.8` · **Structures:** `S1`, `S10` · **Tier:** T2
#
# In the mechanism used here, methanol forms over copper from CO, CO2 and hydrogen by two routes, and an analysis of the outlet gas does not show how much takes each.
# Rangarajan, Maravelias and Mavrikakis (2017) fitted a model of 49 surface steps to measured rates from many random starts, and printed their
# 33 best fits. **At an industrial condition all 33 send 71 to 83 % of the methanol through formate, the CO2 route. How firmly the rates fix this
# share depends on how much worse a fit may be: by our estimate, fits forced to 60 or to 90 % are only about a tenth worse, which is within the
# article's limit for a good fit (about 20 %) but not within a 95 % test for independent random errors, which leaves about 64 to 84 %.** Fits that
# agree do not settle this by themselves: set the limit, hold the number elsewhere and fit again.
#
# - **How "worse" is estimated.** Not all conditions of the 75 runs are printed, so the fits cannot be repeated on the runs themselves. We take the
#   squared distance to the rates of the authors' best fit, at 108 chosen conditions. On 16 fits to synthetic runs, where the rise can be computed
#   directly, this was up to 6.1 points too low and up to 13.1 too high. With 6.1 added, the fits forced to 60 and 90 % are 17 and 14 % worse.
# - **Which share.** We count all steps by which carbon leaves formate or formic acid. By the narrower path that the article names, set 483 has 2 %.
# - **The 95 % test.** Its limit, a rise of 4.5 %, is smaller than the error of our estimate, so the range is rough. Free fits to eight synthetic
#   draws (few) gave 66 to 84 % where the true share is 73 %. The 33 fits span about as much, but not all of them lie within this limit (about 20 of the
#   33 by the article's Fig. 5, DIGITISED, and 9 by our estimate), so their span does not measure it.
# - **The origin of the carbon** is another number: in fits less than 20 % worse by our estimate, before the 6.1 points are added, 42 to 90 % of it
#   comes from the CO2 of the feed.
# - **The industrial condition** (528 K, 76 bar) lies outside the runs: the share is extrapolated. At a test condition inside the runs (499 K, 30 bar) the
#   33 sets give 42 to 67 %.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.31.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C1.8-grabow-methanol-route-share"  # equals the page directory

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
# Imports. pymrm (in model.py): newton solves all reactors of a set together; here checks.check_jacobian.
import re
import time

import numpy as np
import pandas as pd
import scipy.sparse as sps
from scipy.stats import f as f_dist
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian
from gallery_utils import Claims, assert_check_values, load_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:format>>`` is filled from ``v``."""
    display(Markdown(re.sub(r"<<(\w+):([^<>]+)>>", lambda m: format(v[m.group(1)], m.group(2)), text)))


# %% [markdown]
# ## Background
#
# Methanol is made from CO, CO2 and hydrogen over a copper catalyst by two routes. In the **CO route** carbon monoxide takes up hydrogen
# atoms one by one. In the **CO2 route** carbon dioxide first becomes formate (HCOO, bound to the copper) and then formic acid. The water-gas
# shift, CO and water to CO2 and hydrogen, mixes the two carbon sources. The 2011 article recalls that "the isotope labeling experiments by
# Chinchen et al. strongly suggested that CO2 is the main carbon source" (p. 366).
#
# A gas analysis at the reactor outlet gives the methanol and the water, not the routes. A **microkinetic model** writes every elementary step on the
# copper surface. Grabow and Mavrikakis (2011) set up 49 steps with energies from density functional theory (DFT) and
# changed them until the model followed rates measured by Graaf et al. (1988) on an industrial catalyst.
#
# **What the 2011 article says.** With 49 steps "multiple solutions could be found that fit the experimental data reasonably well" (p. 374). At 499.3 K "roughly 2/3 of CH3OH is
# formed from CO2" (p. 376), and "conclusions about the main carbon source in CH3OH can only be made for specific
# conditions and may not be generalized" (p. 379). The same page says that "it may be inappropriate to extrapolate results regarding the relative
# importance of CO versus CO2 hydrogenation" from laboratory to industrial conditions.
#
# **What the 2017 article says.** Rangarajan, Maravelias and Mavrikakis fitted the same 49 steps again, from 500 starts.
# In their best ("primary") solution, number 259, the CO2 pathway "contributes about 80% of the total methanol production
# rate", and "CO2 contributes over 70% of the carbon flux in methanol formation" (p. 25852). They judge it by its sum of
# squares, 0.29; the
# set of 2011 has 0.7 "for the same data set" (p. 25852). "There are 33 solutions with an objective value of less than 0.35 which is about 20% higher than the
# objective value of the primary solution (0.29)" (p. 25853), and the caption of its Fig. 5 calls them "good" solutions (p. 25854). The authors
# group the 33 by their energies and conclude that "it is likely that there are multiple distinct reaction mechanisms that account for the experimental
# data" (p. 25854). They test the errors of the best fit: it "is unbiased with statistical significance for methanol turnover frequency", while the
# analysis for water "showed deviation from normality", "primarily caused by a few points with large model-experimental mismatches" (p. 25852).
# On the uncertainty of the parameters: "An ill-conditioned Hessian often results in spurious large uncertainty bounds, as is the case for the
# specific problem at hand" (some combinations of energies hardly change the fit), and "A full-fledged analysis of the uncertainty on the parameter estimates is beyond the scope of
# this work" (p. 25859).
#
# **The article in between.** Rubert-Nason, Mavrikakis, Maravelias, Grabow and Biegler (2014, doi 10.1002/aic.14322) fitted 26
# energies of a smaller network to the same 75 runs, also from many starts. They "identified several solutions of similar quality,
# with different parameter sets" (p. 1344), and they write that the fit is in places "flat with respect to one or more parameters"
# (p. 1340). They print the energies of seven solutions, but no share of the two routes.

# %% [markdown]
# ## The published model
#
# **Steps.** A copper site, written `*`, holds one molecule; `CO*` is CO on a site. The 49 steps are 8 adsorptions and 41 surface steps such as
# `HCOOH* + H* -> CH3O2* + *`. Every species takes one site and neighbours do not interact (2011, p. 367). The **coverage** of a species is the
# share of the sites that it holds.
#
# **Energies.** The **binding energy** is the energy a molecule gains by sitting on the surface, the **barrier** $E_k$ the height of the transition
# state above the reactants. Rates are per site:
#
# $$r_k = k_k \prod_{\text{reactants}} a - \frac{k_k}{K_k}\prod_{\text{products}} a, \qquad
#   k_k = A_k\,e^{-E_k/RT}, \qquad K_k = e^{\Delta S_k/R - \Delta H_k/RT},$$
#
# with $a$ a pressure in bar or a coverage. Enthalpies and entropies follow the printed Shomate fits (2011, SI Eq. 2),
# with the gas corrections of -0.6 eV for CO and +0.2 eV for HCOOH (SI p. S1).
#
# **Barriers in 2017.** $E_k$ = DFT barrier + fitted deviation, then at least 0 and at least $\Delta H_k$ (Eqs. 15, 16,
# 20a). The fit varied 63 numbers: 41 transition state energies and 22 binding energies.
#
# **Barriers in 2011.** $E_k = E_{k,DFT} + \omega_k(\Delta H_k - \Delta E_{k,DFT})$ (p. 367): a barrier moves with the heat of its step.
# The page puts the zero-point and thermal terms into both DFT values, the reading that returns the printed Table 6 (R1).
#
# **Reactor.** One well-mixed vessel in steady state, $q$ mol of feed per mol of sites and second, $n$ mol out per mol in:
#
# $$q\,(y_{in,g} - n\,y_g) + R_g = 0, \qquad \sum_k \nu_{sk} r_k = 0, \qquad \sum_s\theta_s + \theta_* = 1 .$$
#
# **Three shares that must not be mixed.**
#
# | name | meaning | in the code |
# |---|---|---|
# | **route** | methanol that passes through formate or formic acid, over all methanol | `Solution.route` |
# | **net** | CO2 used up per methanol, net (water per methanol, but for traces of formic acid) | `Solution.net_co2` |
# | **label** | carbon in the methanol that came from the CO2 of the feed, as a run with labelled CO2 measures it | `Solution.label` |
#
# They differ for two reasons. The shift reaction turns CO into CO2, and steps that run both ways exchange carbon between the two routes.
#
# **Two counts of the route.** Ours counts the net rates of steps 22, 23, 28, 34, 35 and 36, where carbon leaves formate or formic acid. The 2017
# article names the path CO2\* -> HCO2\* -> HCOOH\* -> CH3O2\* -> CH2O\* -> CH3O\* -> CH3OH\* -> CH3OH (p. 25852); `Solution.route_ch3o2` counts its
# net rate over CH3O2\* (steps 23 and 36). It is narrower than ours, which also takes steps 22, 28, 34 and 35.

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed:** all energies, Shomate fits and factors; 0.3 mol of sites per kg (2011, p. 374); the industrial condition
# with its flow (2017, p. 25852); the 63 numbers of each of the 33 sets (2017, SI Table S2).
#
# **Not printed:** the conditions of the 75 runs (their number and the first two conditions stand in the SI, pp. S3 and S4; the rule that chose
# them is printed: runs above 518 K or with an exit mole fraction error above 40 % are dropped, 2011 p. 374, 2014 p. 1339); the flow behind the 2011
# calculations; the reference pressure of the entropies. **Not stated:** the area of a site.
#
# **CHOSEN by the page:**
#
# - 108 conditions stand for the 75 runs: feeds 1 to 5 of Graaf's Table 5 at 3 pressures, 3 temperatures and flows of 1e-3 and
#   6e-3 m³/(s kg) (90), and the 18 runs with feed 6 (no CO). Sums over them are scaled by 75/108.
# - Every fitted energy stays inside the range that it spans over the 33 printed sets (within 0.01 kJ/mol).
# - The test condition has a flow of 0.19 per second and site. One bar is the reference pressure. A site has the area of one
#   copper atom in the closest-packed face; adsorption is so fast that its value does not matter.
#
# **Assumed, and tested by no table here:** a barrier deviation that does not depend on temperature, with the factor taken
# at 298 K; one site per species; an ideal gas.

# %% [markdown]
# ## The data
#
# Printed tables of both articles and their Supporting Information, transcribed; curves of Figs. 8a and 9a of 2011 and the objectives of Fig. 5 of
# 2017, DIGITISED (`c18-fig5-scores.csv`). `c18-profile-sets.csv` (32 sets of energies with a share held) and `c18-synthetic-runs.csv` (the synthetic
# runs of R3) are **computed, not measured**: a separate search with several starts made them, and this page solves each set again.
# In Table 4 of the 2011 SI row R15 repeats R14, and rows R37 to R44 hold the numbers of steps R36 to R43. The page takes R15 from Table 2 and gives
# R36 to R43 the numbers printed one row lower.
#
# Borrowed from page `C2.4`: Graaf's conditions (Table 5) and the constants of his rate law (Eqs. 46 to 51). That page's findings about these
# rows: the constants are used as printed (its misprints M1, M2 and M4 are in the notation, not in the numbers), and it reads the flow as the
# outlet flow, while this page takes it as the feed, which matters for no verdict because the conditions are CHOSEN. On Graaf's Table 6, the CO2 shares of three runs, that
# page finds that his rate law gives 51 to 52 % where the table prints 56 to 61 %. Borrowed from page `C2.21`:
# pressures and flows of the feed-6 runs, DIGITISED from Graaf's Fig. 4, not the measured rates (the page notes a catalyst batch of another activity).

# %%
STEPS, SPECIES = (load_data(f"grabow-2011-{n}.csv", page=PAGE) for n in ("steps", "si-species"))
SHIFTS, TABLE6, FIGS = (load_data(f"grabow-2011-{n}.csv", page=PAGE) for n in ("enthalpy-shifts", "table6", "figs-8-9-10b"))
TABLE_S2, TABLES_12 = (load_data(f"rangarajan-2017-{n}.csv", page=PAGE) for n in ("table-s2", "tables-1-2"))
PROFILE = load_data("c18-profile-sets.csv", page=PAGE)
FIG5, SYN = (load_data(f"c18-{n}.csv", page=PAGE) for n in ("fig5-scores", "synthetic-runs"))
C24, C221 = "C2.4-graaf-methanol-synthesis", "C2.21-printed-rate-laws-co2-methanol-tube"
TABLE5 = load_data("graaf-1988-table5.csv", page=C24)
GRAAF = load_data("graaf-1988-printed.csv", page=C24, dtype=str)
GRAAF6 = load_data("graaf-1988-table6.csv", page=C24)
FEED6 = load_data("graaf-1988-fig4-feed6.csv", page=C221)
COLUMNS = [c for c in TABLE_S2.columns if c.startswith("set_")]
print(f"{len(STEPS)} steps, {len(M.SURFACE)} adsorbed species, {len(COLUMNS)} printed sets with "
      f"{len(TABLE_S2)} numbers each, {len(PROFILE)} stored sets with a share held")

# %% [markdown]
# ## PyMRM implementation
#
# Each reactor has 31 unknowns: the logarithms of 8 pressures, 22 coverages and the share of free sites, which span some 30 decades.
# `pymrm.newton` solves all reactors of one set of energies in one call with an exact, block-diagonal Jacobian. Every balance is divided by its one-way
# rates, and the gas balances take the production through the surface steps, since the fast adsorption steps cancel to many digits. There is no
# grid, and `NumJac` is no option here: finite differences lose the small net rates.
#
# The table `check_values.csv` comes from another program (other code, same equations); the page's functions must meet it before the first result.

# %%
MECH = M.Mechanism(STEPS, SPECIES)
RUNS = M.stack(M.graaf_conditions(TABLE5), M.feed6_conditions(TABLE5, FEED6))
N90, N108 = 90, len(RUNS["T"])
I_IND, I_TEST, I_SHORT = N108, N108 + 1, N108 + 2                    # after the runs: industrial, test, short contact
REACTORS = M.Reactors(MECH, **M.stack(RUNS, M.INDUSTRIAL, M.TEST, dict(M.TEST, q=20.0)))

_t = time.time()
CHECK_ARGS = (MECH, SHIFTS, TABLE_S2, PROFILE, GRAAF, TABLE5)
CHECK = assert_check_values(M.check_quantities(*CHECK_ARGS), page=PAGE)
CHECK_TABLE = load_data("check_values.csv", page=PAGE).set_index("name")


def worst_check(computed):
    """Largest deviation from the check table in units of each row's own tolerance."""
    return max(abs(computed[n] / r.value - 1.0) / r.rtol for n, r in CHECK_TABLE.iterrows())


B = {"c14_checks": max(abs(v) / CHECK_TABLE.rtol[n] for n, v in CHECK.items())}
TIMES["check table"] = time.time() - _t

# %%
_t = time.time()
E259 = M.table_s2_energies(MECH, TABLE_S2, "set_259")
E2011 = M.published_shifts(SHIFTS)
BEST = REACTORS.solve(E259)
LAW = M.graaf_rates(GRAAF, {k: v[:N90] for k, v in RUNS.items()})


def frozen(x):
    """Residual and Jacobian at the best set with the row scales frozen, for the check of the derivative."""
    g, J, _ = REACTORS._equations(x.reshape(BEST.x.shape), BEST.lnk, REACTORS.q, SCALE)
    return g, sps.block_diag([sps.csc_array(b) for b in J], format="csc")


_x = BEST.x + 0.1 * np.random.default_rng(0).standard_normal(BEST.x.shape)
SCALE = REACTORS._equations(_x, BEST.lnk, REACTORS.q)[2]
B["c17_jacobian"] = check_jacobian(frozen, _x)["max_rel_error"]
B["c17_restarts"] = REACTORS.restarts
print(f"{len(REACTORS.T)} reactors, {len(REACTORS.T) * M.NX} unknowns: {REACTORS.rungs} rungs of the flow, "
      f"{REACTORS.newton_iterations} Newton iterations, {REACTORS.restarts} restarts")
print(f"exact Jacobian against central differences: below 1e-5 (here {B['c17_jacobian']:.1e})")


def reading(sol, n=N108):
    """The numbers of one solution that the page uses; shares and rises in %."""
    m, w = sol.methanol, sol.water
    out = {"rise": 100 * M.estimated_rise(m[:n], w[:n], BEST.methanol[:n], BEST.water[:n]),
           "law": M.sum_of_squares(m[:N90], w[:N90], *LAW) / M.sum_of_squares(BEST.methanol[:N90], BEST.water[:N90], *LAW),
           "dM": 100 * np.sqrt(np.mean((m[:n] / BEST.methanol[:n] - 1) ** 2)),
           "dW": 100 * np.sqrt(np.mean((w[:n] / BEST.water[:n] - 1) ** 2))}
    label, article = sol.label, sol.route_ch3o2
    for tag, i in (("ind", I_IND), ("test", I_TEST), ("short", I_SHORT)):
        out |= {f"route_{tag}": 100 * sol.route[i], f"net_{tag}": 100 * sol.net_co2[i], f"label_{tag}": 100 * label[i],
                f"article_{tag}": 100 * article[i]}
    out["label_old_ind"] = 100 * sol.label_of_adsorbed_co2[I_IND]
    for name, sp in (("formate", "HCOO*"), ("H", "H*"), ("OH", "OH*"), ("CO", "CO*"), ("free", "*")):
        out[name] = sol.coverage(sp)[I_IND]
    return out


# %% [markdown]
# ## Results
#
# ### R1. The model returns the printed fluxes and coverages, but for two
#
# First the best set of 2017, number 259, at the industrial condition with the printed flow, nothing fitted. The **degree
# of rate control** of a step says by how many per cent the methanol rate rises when that step alone is made 1 % faster in both
# directions.

# %%
S259, ROWS_259, B["c1_rms"], USED = M.printed_primary(MECH, E259, TABLES_12)
print("set 259, 528 K, 75 atm      this page   printed")
for n, a, b in ROWS_259:
    print(f"  {n:22s} {a:10.4f} {b:9.3f}" + ("" if n in USED else "   (not in the rms)"))
P259 = {n: (a, b) for n, a, b in ROWS_259}
B["c1_methanol"] = P259["methanol, 1/s"][0]
B["c1_r25"] = P259["flux R25, 1/s"][0]
B["c1_ch3o"] = P259["coverage CH3O*"][0]


def met_within_print(rows, margin=0.10):
    """Printed fluxes and coverages (methanol rate included) of set 259, and those that the model misses by more than ``margin`` (relative)."""
    kept = [(n, a, b) for n, a, b in rows if not n.startswith("rate control")]
    return kept, [(n, a, b) for n, a, b in kept if abs(a / b - 1.0) > margin]


PRINTED_ROWS, MISSED = met_within_print(ROWS_259)
B["c1_met"] = len(PRINTED_ROWS) - len(MISSED)
B["c1_control_gap"] = max(abs(a - b) for n, a, b in ROWS_259 if n.startswith("rate control"))
_, B["c2_methanol"], B["c2_water"] = M.printed_run(MECH, E259)
B["c13_rms"], CONTROL = M.table6_rms(MECH, E2011, TABLE6)
F9 = FIGS[FIGS.panel == "9a"]
X9 = np.linspace(0.02, 0.98, 25)


def fig9a(en, x):
    """Coverages of Fig. 9a of 2011 (528 K, 75 atm, 20 % carbon oxides) at the CO2 shares ``x``."""
    y = np.array([M.feed(CO=0.2 * (1 - v), CO2=0.2 * v, H2=0.8) for v in x])
    s = M.Reactors(MECH, y, 528.0, 75 * M.ATM, 4.0).solve(en)
    return {n: s.coverage(c) for n, c in (("CH3O", "CH3O*"), ("H", "H*"), ("HCOO", "HCOO*"), ("vacant", "*"))}


def fig9a_rms(en):
    """Root mean square difference from the digitised points of Fig. 9a."""
    return float(np.sqrt(np.mean(np.concatenate(
        [fig9a(en, g.x_CO2_over_CO_plus_CO2)[n] - g.value for n, g in F9.groupby("curve")]) ** 2)))


B["c13_fig9"] = fig9a_rms(E2011)
say("**Set 259.** Of the <<n:d>> printed fluxes and coverages <<m:d>> are met within 10 %; the others are <<miss:s>>. Over the 8 numbers without a mark, the relative deviation is <<a:.1f>> % (rms). The four "
    "degrees of rate control agree within <<d:.3f>>. For the first run printed in the SI of 2017 (483.5 K, 15.1 bar) the model gives "
    "<<e:.2f>> times the methanol and <<f:.2f>> times the water that the SI lists as measured there.",
    n=len(PRINTED_ROWS), m=B["c1_met"], miss="; ".join(f"{n} {a:.3g} against {b} ({100 * (a / b - 1):+.0f} %)" for n, a, b in MISSED),
    a=100 * B["c1_rms"], d=B["c1_control_gap"], e=np.exp(B["c2_methanol"]), f=np.exp(B["c2_water"]))
_s11 = REACTORS.solve(E2011)
F8 = {c: FIGS[(FIGS.panel == "8a") & (FIGS.curve == c)].sort_values("x_CO2_over_CO_plus_CO2") for c in ("CO2_route", "CO_route")}
_f8 = {c: np.interp(0.5, g.x_CO2_over_CO_plus_CO2, g.value) for c, g in F8.items()}
B["r11_ind"], B["r11_test"] = 100 * _s11.route[I_IND], 100 * _s11.route[I_TEST]
say("**Set of 2011.** With its own rule for the barriers the model returns the 35 printed degrees of rate control (Table 6, "
    "499.3 K) within <<a:.3f>> (rms), and the coverages of Fig. 9a (528 K, DIGITISED) within <<b:.4f>>. The flow is not printed "
    "there: 0.19 and 4 per second and site are CHOSEN to fit. Its route share is <<c:.0f>> % at the industrial condition (its Fig. 8a, "
    "DIGITISED: about <<d:.0f>> %) and <<e:.0f>> % at 499.3 K, where the article says \"roughly 2/3\".", a=B["c13_rms"], b=B["c13_fig9"],
    c=B["r11_ind"], d=100 * _f8["CO2_route"] / (_f8["CO2_route"] + _f8["CO_route"]), e=B["r11_test"])

fig, ax = plt.subplots(figsize=(6.2, 3.6))
_c = fig9a(E2011, X9)
for (n, lab), col in zip((("vacant", "free sites"), ("CH3O", "CH3O*"), ("H", "H*"), ("HCOO", "HCOO* (formate)")),
                         ("0.35", "#0072B2", "#D55E00", "#009E73")):
    ax.plot(X9, _c[n], color=col, label=lab)
    g = F9[F9.curve == n]
    ax.plot(g.x_CO2_over_CO_plus_CO2, g.value, "o", ms=4, color=col)
ax.set(xlabel="CO2 / (CO + CO2) in the feed", ylabel="coverage", ylim=(0, None),
       title="Set of 2011: this page (lines), Fig. 9a digitised (points)")
ax.legend(fontsize=8, ncol=2)
plt.show()
TIMES["R1"] = time.time() - _t

# %% [markdown]
# ### R2. At the industrial condition the 33 sets agree on the route and not on the surface
#
# The caption of Table S2 reads "Activation barrier or binding energy deviations (from DFT)" (SI p. S7). The note to Table S1, the best set, says
# that the fit varied the transition state energy and that "we report changes in Ea herein for convenience" (SI pp. S4, S5). The page uses column 259
# so; for the other columns it takes the difference from column 259 as a difference of transition state energy. Read so, all 33 columns follow the rates about as well as the article says (judged
# at the 90 conditions of feeds 1 to 5 against Graaf's rate law, a fit to the runs and not the runs) and keep its two
# conditions on the barriers within 20 kJ/mol; added to the DFT barriers directly, 5 of the 33 do.

# %%
_t = time.time()


def solve_columns(reading_of_rows):
    """Readings, vectors and solutions of the 33 printed sets, and the largest violation of the two conditions on the barriers."""
    rows, vectors, floor, sols = [], [], 0.0, []
    for c in COLUMNS:
        en = M.table_s2_energies(MECH, TABLE_S2, c, reading=reading_of_rows)
        sols.append(REACTORS.solve(en))
        rows.append(reading(sols[-1]) | {"set": int(c[4:])})
        vectors.append(M.as_vector(MECH, en))
        raw = MECH.Ea_el[8:] + en.barrier[8:]
        dH = MECH.barriers([528.0], en)[1][0, 8:]
        floor = max(floor, float(np.max(np.maximum(dH, 0.0) - raw)))
    return pd.DataFrame(rows).set_index("set"), np.array(vectors), floor, sols


SETS, VECTORS, B["c3_floor"], SET_SOLS = solve_columns("transition state")
BOX = (VECTORS.min(axis=0), VECTORS.max(axis=0))


def set_results(sets, vectors):
    """Claims on the 33 sets."""
    return {"c3_count": int((sets.law <= 1.25).sum()), "c3_best": sets.law.min(), "c3_worst": sets.law.max(),
            "c4_n5": len(set(M.clusters(vectors, 5.0))), "c4_n10": len(set(M.clusters(vectors, 10.0))),
            "c4_n15": len(set(M.clusters(vectors, 15.0))), "c5_min": sets.route_ind.min(), "c5_max": sets.route_ind.max(),
            "c9_min": sets.route_test.min(), "c9_max": sets.route_test.max(), "c11_formate_min": sets.formate.min(),
            "c11_formate_max": sets.formate.max(), "c11_H_min": sets.H.min(), "c11_H_max": sets.H.max(),
            "c5_label_min": sets.label_ind.min(), "c5_label_max": sets.label_ind.max(),
            "est_worst": sets.rise.max()}


B |= set_results(SETS, VECTORS)
LABELS = M.clusters(VECTORS, 5.0)
NAMES = {259: "A", 2: "B1", 270: "B2", 15: "C", 45: "D", 248: "E", 482: "482", 483: "483"}
_name = {LABELS[list(SETS.index).index(s)]: n for s, n in NAMES.items()}
SETS["group"] = [_name[v] for v in LABELS]


def span(v, f=".0f"):
    a, b = format(v.min(), f), format(v.max(), f)
    return a if a == b else f"{a}-{b}"


print("groups: clusters at 5 kJ/mol; industrial condition unless stated; shares in %")
print(f"{'group':5s} {'sets':>4s} {'route':>8s} {'label':>8s} {'route, test':>12s} {'formate':>16s} {'H*':>14s} {'OH*':>16s} {'misfit/259':>10s}")
for g, t in SETS.groupby("group"):
    print(f"{g:5s} {len(t):4d} {span(t.route_ind):>8s} {span(t.label_ind):>8s} {span(t.route_test):>12s} "
          f"{span(t.formate, '.2g'):>16s} {span(t.H, '.2g'):>14s} {span(t.OH, '.1g'):>16s} {span(t.law, '.2f'):>10s}")
for g, t in SETS.groupby("group"):
    print(f"  {g}: " + " ".join(str(s) for s in t.index))
say("The route share runs from <<a:.0f>> to <<b:.0f>> % over the 33 sets, and at the test condition from <<c:.0f>> to <<d:.0f>> %. "
    "The coverage of formate runs from <<e:.4f>> to <<f:.3f>> and that of hydrogen atoms from <<g:.3f>> to <<h:.2f>>: factors of "
    "<<i:.0f>> and <<j:.0f>>.", a=B["c5_min"], b=B["c5_max"], c=B["c9_min"], d=B["c9_max"], e=B["c11_formate_min"],
    f=B["c11_formate_max"], g=B["c11_H_min"], h=B["c11_H_max"], i=B["c11_formate_max"] / B["c11_formate_min"],
    j=B["c11_H_max"] / B["c11_H_min"])
_s483 = REACTORS.solve(M.table_s2_energies(MECH, TABLE_S2, "set_483"))
B["r2_483_split"] = 100 * _s483.rate(34)[I_IND] / _s483.methanol[I_IND]
say("In set 483 the route has another end: formic acid splits into HCO\\* and OH\\* (<<a:.0f>> % of the methanol) and its carbon "
    "joins the CO route there. That mixes the carbon, so its label share is <<b:.0f>> % where the route share is <<c:.0f>> %.",
    a=B["r2_483_split"], b=SETS.label_ind[483], c=SETS.route_ind[483])
B["low_end_set"] = int(SETS.route_ind.idxmin())
_rest = SETS.index != 483
B["c5_min_no483"] = SETS.route_ind[_rest].min()
B["rb_n"] = int((SETS.article_ind > 50).sum())
B["rb_min"], B["rb_max"] = SETS.article_ind[SETS.article_ind > 50].min(), SETS.article_ind[SETS.article_ind > 50].max()
B["rb_483"] = SETS.article_ind[483]
say("**Two counts of the route.** By the path that the 2017 article names (CH3O2\\*, steps 23 and 36), <<n:d>> of the 33 sets give <<a:.0f>> to "
    "<<b:.0f>> % and set 483 gives <<c:.1f>> %; set 483 is also the low end of our count, <<e:.0f>> %, and without it the end is <<g:.0f>> %.",
    n=B["rb_n"], a=B["rb_min"], b=B["rb_max"], c=B["rb_483"], e=B["c5_min"], g=B["c5_min_no483"])
say("**The reading of Table S2.** Against the law, the 33 sets have <<a:.2f>> to <<b:.2f>> times the misfit of set 259 (the article: below about 1.2) "
    "and miss the two conditions on the barriers by at most <<c:.0f>> kJ/mol. The article counts \"eight, five, and two clusters\" at 5, 10 and 15 kJ/mol "
    "(p. 25854); the page finds <<d:d>>, <<e:d>> and <<f:d>>, clusters of the printed numbers themselves, which alone do not prove the reading.",
    a=B["c3_best"], b=B["c3_worst"], c=B["c3_floor"], d=B["c4_n5"], e=B["c4_n10"], f=B["c4_n15"])
B["c8_ratio"] = reading(_s11)["law"]
_abs = lambda s_: M.sum_of_squares(s_.methanol[:N90], s_.water[:N90], *LAW) * M.N_RUNS / N90 / 1e-4    # noqa: E731
say("**The misfit against the law.** On this misfit the set of 2011 has <<a:.2f>> times that of set 259; 0.7 and 0.29 of the 2017 article give <<b:.2f>>. "
    "The 2014 article prints 1.38 for the set of 2011; against the law, scaled to 75 runs, this page finds <<c:.2f>>. "
    "The law is not the runs, so this decides nothing.", a=B["c8_ratio"], b=0.7 / 0.29, c=_abs(_s11))

COLORS = dict(zip(("A", "B1", "B2", "C", "D", "E", "482", "483"),
                  ("#0072B2", "#56B4E9", "#CC79A7", "#009E73", "#D55E00", "#E69F00", "0.55", "0.0")))
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.5), sharey=True)
for ax, (n, lab) in zip(axs, (("formate", "formate HCOO*"), ("H", "hydrogen atoms H*"), ("OH", "hydroxyl OH*"))):
    for g, t in SETS.groupby("group"):
        ax.semilogx(t[n], t.route_ind, "o", ms=6, color=COLORS[g], label=g, mec="white", mew=0.5)
    ax.set(xlabel=f"coverage of {lab}", ylim=(0, 100))
axs[0].set_ylabel("share of the CO2 route, %")
axs[0].legend(title="group", fontsize=7, ncol=2, loc="lower left")
fig.suptitle("33 printed sets at the industrial condition: one route share, very different surfaces", fontsize=11)
fig.tight_layout()
plt.show()
TIMES["R2, 33 sets"] = time.time() - _t

# %% [markdown]
# ### R3. The route share held elsewhere
#
# Now the share is held at a chosen value and the 63 energies are fitted again, so that the rates stay as close as possible to
# those of set 259 and every energy stays inside the range of the 33 printed sets. The **misfit** is the sum of squared differences of methanol and water rates (weights of 1; Eq. 9, p. 25848; p. 25852), the
# **rise** its increase over that of the best set, in per cent, and the **objective** the authors' own, the misfit plus a small penalty on the size of
# the 63 deviations (Eq. 9; p. 25852), which the page leaves out.
#
# The authors plot the 75 runs without their conditions (their Fig. 3), so their misfit cannot be computed. **The estimate:** the best misfit is
# the printed 0.29. The 2017 article prints no unit; Table 1 of the 2014 article gives the same 0.34 for its best fit in units of 10^-4 (1/s)^2, so we
# take (0.01 1/s)^2. At a minimum the first-order change is zero, so the rise is the squared distance to the rates of the best set:
#
# $$\text{rise} \approx \frac{75}{108}\,\frac{\sum_{108}\left[(M - M_{259})^2 + (W - W_{259})^2\right]}{0.29\times10^{-4}\ \mathrm{s^{-2}}} .$$
#
# This assumes that set 259 is a minimum of the authors' objective and that our 108 conditions stand for their 75 runs.

# %%
_t = time.time()
HELD, HELD_VECTORS, HELD_SOLS = [], [], []
for _, row in PROFILE.iterrows():
    en = M.stored_energies(row)
    _sol = REACTORS.solve(en)
    HELD.append(reading(_sol) | {"kind": row.held_quantity, "where": row.held_condition, "held": row.held_value,
                                 "stored_rise": row.rise_percent})
    HELD_VECTORS.append(M.as_vector(MECH, en))
    HELD_SOLS.append(_sol)
HELD = pd.DataFrame(HELD)
B["c7_outside"] = M.outside_box(HELD_VECTORS, BOX)
B["c16_gap"] = float((HELD.rise - HELD.stored_rise).abs().max())
R259 = reading(BEST)


def held(kind, where, value):
    """The reading of one stored set."""
    r = HELD[(HELD.kind == kind) & (HELD["where"] == where) & (HELD.held == value)]
    if len(r) != 1:
        raise ValueError((kind, where, value))
    return r.iloc[0]


def profile_curve(kind, where):
    """Shares (%) and rises (%) of the sets with this share held, set 259 included, in order of the share."""
    tag = {"industrial": "ind", "test": "test"}[where]
    t = HELD[(HELD.kind == kind) & (HELD["where"] == where)]
    x, y = np.append(t[f"{kind}_{tag}"], R259[f"{kind}_{tag}"]), np.append(t.rise, 0.0)
    i = np.argsort(x)
    return x[i], y[i]


def limits(kind, where, limit):
    """Held range at a limit on the rise (linear interpolation)."""
    return M.rise_limits(*profile_curve(kind, where), limit)


RANDOM = 100 * 3.84 / 150                                            # 95 % limit of chi-square for one number, over 150 residuals
RANDOM_63 = 100 * f_dist.ppf(0.95, 1, 150 - 63) / (150 - 63)         # the same with the 63 fitted energies counted (F test)
AUTHORS = 20.0                                                       # the article calls fits up to 0.35 against 0.29, about 20 %, good
B["art_limit"], B["rnd_63"], B["rnd_150"] = 100 * (0.35 / 0.29 - 1), RANDOM_63, RANDOM
B["y20_low"], B["y20_high"] = limits("route", "industrial", AUTHORS)
B["y2_low"], B["y2_high"] = limits("route", "industrial", RANDOM)
B["y63_low"], B["y63_high"] = limits("route", "industrial", RANDOM_63)
B["yt_low"], B["yt_high"] = limits("route", "test", AUTHORS)
B["n_within"] = int((SETS.rise <= RANDOM_63).sum())
for tag, r in (("60", held("route", "industrial", 0.60)), ("90", held("route", "industrial", 0.90))):
    B |= {f"c6_rise_{tag}": r.rise, f"t_{tag}_route": r.route_ind}
B |= {"t_259_route": R259["route_ind"], "t_259_net": R259["net_ind"], "t_259_label": R259["label_ind"],
      "t_259_test": R259["route_test"], "t_259_net_test": R259["net_test"]}
BOTH = dict(low=("route", "industrial", 0.60), high=("route", "industrial", 0.95), part=("route", "industrial", 0.575),
            lab=("label", "industrial", 0.40), t_high=("route", "test", 0.75), t_a=("route", "test", 0.40), t_b=("route", "test", 0.35))
LABELS_HELD = dict(lo=("label", "industrial", 0.40), hi=("label", "industrial", 0.95))


def both_counts(rows=BOTH):
    """Our count, the count by the path of the article and the rise, for the stored sets at the ends of the ranges."""
    g = {k: held(*v) for k, v in rows.items()}
    return {"c6_rise_60": g["low"].rise, "t_60_route": g["low"].route_ind, "rb_60": g["low"].article_ind,
            "c6_rise_95": g["high"].rise, "t_95_route": g["high"].route_ind, "rb_95": g["high"].article_ind,
            "rb_575": g["part"].article_ind, "tl40_route": g["lab"].route_test,
            "t75_route": g["t_high"].route_test, "c9_rise_75": g["t_high"].rise,
            "rb_t40": g["t_a"].article_test, "rb_t35": g["t_b"].article_test}


def label_range(rows=LABELS_HELD):
    """The label (%) and the rise of the stored sets with the lowest and the highest label held."""
    g = {k: held(*v) for k, v in rows.items()}
    return {"c10_label_40": g["lo"].label_ind, "c10_rise_40": g["lo"].rise, "c10_label_95": g["hi"].label_ind}


B |= both_counts() | label_range()


def article_claims(steps):
    """The route share by the path of the article (``steps`` of the net rate through CH3O2*) in the 33 sets and the stored sets."""
    a = 100 * np.array([s.route_via(steps)[I_IND] for s in SET_SOLS])
    at = 100 * np.array([s.route_via(steps)[I_TEST] for s in SET_SOLS])
    g = {k: 100 * HELD_SOLS[held(*v).name].route_via(steps) for k, v in BOTH.items()}
    rest = np.array(SETS.index) != 483                                   # set 483 is named apart
    return {"rb_n": int((a > 50).sum()), "rb_min": a[rest].min(), "rb_max": a[rest].max(),
            "rb_483": a[list(SETS.index).index(483)],
            "rb_60": g["low"][I_IND], "rb_95": g["high"][I_IND], "rb_575": g["part"][I_IND],
            "rb_t40": g["t_a"][I_TEST], "rb_t35": g["t_b"][I_TEST]}


B |= article_claims(M.STEPS_CH3O2)
FEEDS = np.unique(RUNS["y_in"][:N108], axis=0, return_inverse=True)[1].ravel()


def leave_one_feed_out(rescale=True):
    """Rise (%) of the sets held at 60 and 90 % when the conditions of one feed are left out in turn, scaled to 75 runs again."""
    out = {}
    for tag, value in (("60", 0.60), ("90", 0.90)):
        sol = HELD_SOLS[held("route", "industrial", value).name]
        rises = []
        for k in np.unique(FEEDS):
            keep = FEEDS != k
            n = int(keep.sum()) if rescale else N108
            rises.append(100 * M.sum_of_squares(sol.methanol[:N108][keep], sol.water[:N108][keep], BEST.methanol[:N108][keep],
                                                BEST.water[:N108][keep]) * M.N_RUNS / n / M.SSR_PRIMARY)
        out |= {f"lv_min_{tag}": min(rises), f"lv_max_{tag}": max(rises)}
    return out


B |= leave_one_feed_out()
NEAR, FAR, IN95 = FIG5.iloc[0], FIG5.iloc[1], FIG5.iloc[2]


def fig5_numbers(best=NEAR.objective_min, edge_objective=NEAR.objective_max):
    """Edge of the near group, the far group above the best objective (%), and the 33 sets that the estimate puts within the edge."""
    edge = 100 * (edge_objective / best - 1)
    within = int((SETS.rise <= edge).sum())
    return {"f5_edge": edge, "f5_far_lo": 100 * (FAR.objective_min / best - 1), "f5_far_hi": 100 * (FAR.objective_max / best - 1),
            "f5_within": within, "f5_too_high": max(int(NEAR.sets_min) - within, 0)}


B |= fig5_numbers()


def penalty_bound(best=NEAR.objective_min, below=AUTHORS, ref=E259):
    """Upper bound (points of the rise) on the first-order term of a penalty that is the gap of the best objective to 0.29."""
    v259 = M.as_vector(MECH, ref)
    ok = (HELD.kind == "route") & (HELD["where"] == "industrial") & (HELD.rise < below)
    ratio = max(float(HELD_VECTORS[i] @ HELD_VECTORS[i]) for i in HELD.index[ok]) / float(v259 @ v259) - 1.0
    share = (best - 0.29) / best
    return {"pen_points": 100 * share * max(ratio, 0.0)}


B |= penalty_bound()


def lift_step12(en):
    """kJ/mol by which the barrier of step 12 is raised to meet the two conditions at 528 K (negative: not raised)."""
    raw = MECH.Ea_el[8:] + en.barrier[8:]
    return float(max(MECH.barriers([528.0], en)[1][0, 8:][3], 0.0) - raw[3])


_near = HELD[(HELD.kind == "route") & (HELD["where"] == "industrial") & (HELD.held >= 0.5) & (HELD.held <= 0.65)]
LIFT_HELD = max(lift_step12(M.stored_energies(PROFILE.loc[i])) for i in _near.index)
LIFT_PRINTED = max(lift_step12(M.table_s2_energies(MECH, TABLE_S2, c)) for c in COLUMNS)

STORED = [("route", "industrial", 0.575), ("route", "industrial", 0.60), ("route", "industrial", 0.90), ("route", "industrial", 0.95),
          ("label", "industrial", 0.40), ("label", "industrial", 0.95), ("route", "test", 0.35), ("route", "test", 0.40), ("route", "test", 0.75)]
print("stored sets that the text uses, shares in % (rise by our estimate; nearest printed set: root mean square difference of the 63 energies)")
print(f"{'held':35s}{'industrial: ours':>17s}{'article':>8s}{'label':>7s}{'test: ours':>13s}{'article':>8s}{'label':>7s}{'rise':>7s}  nearest printed set")
for kind, where, value in STORED:
    r = held(kind, where, value)
    near = np.sqrt(((VECTORS - HELD_VECTORS[r.name]) ** 2).mean(axis=1))
    what = "route" if kind == "route" else "label (adsorbed CO2)"
    print(f"{what + f' {100 * value:.1f} % at {where}':35s}{r.route_ind:17.1f}{r.article_ind:8.1f}{r.label_ind:7.1f}{r.route_test:13.1f}"
          f"{r.article_test:8.1f}{r.label_test:7.1f}{r.rise:7.1f}  set {SETS.index[near.argmin()]}, {near.min():.1f} kJ/mol")

# %%
SYN_REAL = 100 * (SYN["misfit_held_1e-6"] / SYN["misfit_free_1e-6"] - 1)
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True)
for ax, where, title in zip(axs, ("industrial", "test"),
                            ("industrial condition, 528 K, 76 bar (extrapolated)", "test condition, 499.3 K, 30 bar (inside the runs)")):
    tag = {"industrial": "ind", "test": "test"}[where]
    x, y = profile_curve("route", where)
    v = SETS[f"route_{tag}"]
    ax.axvspan(v.min(), v.max(), color="#D55E00", alpha=0.10, lw=0)
    ax.plot(x, y, "-s", ms=4, color="0.25", lw=1.5, label="share held, energies fitted again")
    ax.plot(v, SETS.rise, "o", ms=6, color="#D55E00", mec="white", mew=0.5, label="the 33 printed sets (shaded: their range; estimate too high for part of them)")
    if where == "industrial":
        ax.plot(100 * SYN.reached, SYN_REAL, "o", ms=6, mfc="none", mec="#CC79A7", mew=1.3, label="synthetic runs: real rise")
    ax.axhline(AUTHORS, color="#0072B2", ls="--", lw=1.2, label="20 %: the article's limit for a good fit")
    ax.axhline(RANDOM_63, color="#009E73", ls=":", lw=1.6, label="4.5 %: 95 % limit, independent random errors")
    ax.set(xlabel="share of the methanol that takes the CO2 route, %", ylim=(-1.5, 55))
    ax.set_title(title, fontsize=10)
    for s_, text in ((483, "483"), (270, "270, 474")):                # outside the 20 % by our estimate
        ax.annotate(text, (v[s_], SETS.rise[s_]), xytext=(6, -3), textcoords="offset points", fontsize=8)
axs[0].set_ylabel("rise of the misfit, %")
fig.suptitle("Points: the 33 printed sets. Line: the share held, energies fitted again (rise by our estimate)", fontsize=11)
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.09, 1, 1))
plt.show()

# %% [markdown]
# **How good is the estimate?** Two tests. The first uses synthetic runs, where the rise can be computed directly (`data/make_synthetic.py`, `c18-synthetic-runs.csv`;
# computed, not measured): eight times, the rates of set 259 at the 108 conditions get a relative error of one size, chosen so that set 259 misses
# them by the printed 0.29; the 63 energies are fitted freely and with the share held at 60 and at 90 %, from eleven and from ten starts. The real rise is the
# misfit of the held fit over that of the best free fit; the estimate is the squared distance of the two fits.

# %%
def synthetic_summary(table, limit=AUTHORS, base="misfit_free_1e-6", share="free_route"):
    """The numbers of the synthetic runs: real rises (%) against the misfit ``base``, the estimate against them, the route share ``share`` of the fits."""
    real = 100 * (table["misfit_held_1e-6"] / table[base] - 1)
    estimate = 100 * table["distance_sq_1e-6"] / table["misfit_free_1e-6"]
    return {"syn_n_below": int((real < limit).sum()), "syn_rise_min": real.min(), "syn_rise_max": real.max(),
            "syn_est_above": (estimate - real).max(), "syn_est_below": (real - estimate).max(),
            "syn_n_over_63": int((real > RANDOM_63).sum()), "syn_free_min": 100 * table[share].min(), "syn_free_max": 100 * table[share].max(),
            "rise_60_up": B["c6_rise_60"] + (real - estimate).max(), "rise_90_up": B["c6_rise_90"] + (real - estimate).max()}


def synthetic_recheck(row, free_energies=None):
    """Real rise and estimate (%) of one stored row from its stored energies and the draw of its seed."""
    data = M.synthetic_runs(BEST.methanol[:N108], BEST.water[:N108], int(row.seed), M.SSR_PRIMARY * N108 / M.N_RUNS)[:2]
    held_sol, free_sol = REACTORS.solve(M.stored_energies(row)), REACTORS.solve(
        M.stored_energies(row, "free_") if free_energies is None else free_energies)
    miss = lambda sol: M.sum_of_squares(sol.methanol[:N108], sol.water[:N108], *data)    # noqa: E731
    dist = M.sum_of_squares(held_sol.methanol[:N108], held_sol.water[:N108], free_sol.methanol[:N108], free_sol.water[:N108])
    return {"syn_live_gap": max(abs(100 * (miss(held_sol) / miss(free_sol) - 1) - row.rise_real_percent),
                                abs(100 * dist / miss(free_sol) - row.rise_estimate_percent))}


B |= synthetic_summary(SYN)
B["syn_n"] = len(SYN)
B["syn_capped"] = int(SYN.capped_held.sum() + SYN.capped_free.sum())
_row = SYN.loc[SYN.rise_real_percent.idxmax()]
B |= synthetic_recheck(_row)
print(f"one stored row (seed {int(_row.seed)}, share held {_row.held}) recomputed from its stored energies: real rise and estimate within 0.05 points "
      f"of the stored ones (here {B['syn_live_gap']:.1e})")
say("Over the <<n:d>> held fits the estimate lies from <<b:.1f>> points below to <<a:.1f>> points above the real rise, which is what the test is for. "
    "The real rises run from <<lo:.1f>> to <<hi:.1f>> %, and <<k:d>> of the <<n:d>> stay below 20 %; the exception, <<hi:.1f>> %, "
    "is a fit held at 60 %, in a draw whose free fit has <<x:.0f>> %. Both misfits are the best of several starts, so neither is proven to be the lowest "
    "(the cap of evaluations ended <<c:d>> of the searches that decide).", n=len(SYN), k=B["syn_n_below"], lo=B["syn_rise_min"],
    hi=B["syn_rise_max"], a=B["syn_est_above"], b=B["syn_est_below"], c=B["syn_capped"], x=100 * _row.free_route)

# %% [markdown]
# The second test uses the 33 printed sets, whose objectives the article's Fig. 5 (DIGITISED, `c18-fig5-scores.csv`) shows in two groups;
# the figure has no mark for each set, so the sizes of the groups are a range, and the reading is uncertain.

# %%
say("Between <<a:d>> and <<b:d>> of the 33 sets lie within <<e:.0f>> % of the best objective and the others <<c:.0f>> to <<d:.0f>> % above it, while the "
    "estimate puts only <<f:d>> within <<e:.0f>> %, so it is too high for at least <<h:d>> of them. For the worst, set <<s:d>>, it gives <<w:.0f>> % "
    "where Fig. 5 shows at most <<c2:.0f>> %.",
    a=int(NEAR.sets_min), b=int(NEAR.sets_max), c=B["f5_far_lo"], d=B["f5_far_hi"], e=B["f5_edge"], f=B["f5_within"],
    h=B["f5_too_high"], w=B["est_worst"], c2=B["f5_far_hi"], s=int(SETS.rise.idxmax()))
say("The penalty that the page leaves out is small: with the best objective of Fig. 5 at <<a:.3f>> against the squares of 0.29, it adds at most <<d:.1f>> "
    "points to the rise of the sets held at the industrial condition, and about 1 point at the test condition.", a=NEAR.objective_min, d=B["pen_points"])

# %%
say("**Route share at the industrial condition.** Held at 60 % the misfit rises by <<a:.1f>> %, held at 90 % by <<b:.1f>> %, by our estimate; leaving "
    "out one of the six feeds in turn (scaled to 75 runs again) it is <<c:.1f>> to <<d:.1f>> % and <<e:.1f>> to <<f:.1f>> %.",
    a=B["c6_rise_60"], b=B["c6_rise_90"], c=B["lv_min_60"], d=B["lv_max_60"], e=B["lv_min_90"], f=B["lv_max_90"])
say("**The 95 % test.** If the misfit of the 150 measured rates were independent random error of equal size, the 95 % limit on the rise for one "
    "number would be 3.84/150 = <<a:.1f>> %, or <<b:.1f>> % with all 63 fitted energies counted. By our estimate that leaves <<c:.0f>> to <<d:.0f>> % at "
    "<<a:.1f>> % and <<e:.0f>> to <<f:.0f>> % at <<b:.1f>> %; by our estimate only <<n:d>> of the 33 printed sets lie within <<b:.1f>> %, by the objectives of the article's "
    "Fig. 5 (DIGITISED) <<q1:d>> to <<q2:d>>; <<m:d>> of the <<t:d>> real rises of the synthetic runs (which have relative errors instead) lie above it. In those runs the best free fit has <<m1:.0f>> to <<m2:.0f>> % of the route over the <<k:d>> draws, where the true "
    "share is <<tr:.0f>> %: refitting with random errors of this size moves the share over about the range of the limit (<<k:d>> draws are few).",
    a=RANDOM, b=RANDOM_63, c=B["y2_low"], d=B["y2_high"], e=B["y63_low"], f=B["y63_high"], n=B["n_within"], q1=int(IN95.sets_min), q2=int(IN95.sets_max), m=B["syn_n_over_63"],
    t=len(SYN), k=SYN.seed.nunique(), m1=B["syn_free_min"], m2=B["syn_free_max"], tr=B["t_259_route"])
say("**Two counts, one range.** Held at 60 and at 95 % of the methanol at the industrial condition (<<c:.0f>> and <<d:.0f>> % by the path that the article "
    "names) the misfit rises by <<a:.1f>> and <<b:.1f>> %, and at the test condition the set with the label held at 40 % (route <<e:.0f>> %) and the set held at <<f:.0f>> % by <<g:.1f>> and <<h:.1f>> %, "
    "by our estimate: the table gives the article's path as well, and these ranges hold in both counts. Below about 58 % the counts part (the set "
    "held at 57.5 % has <<i:.0f>> % by the article's path; at the test condition the sets held at 40 and 35 % have <<j:.0f>> and <<k:.0f>> %). By our "
    "count alone, at a rise of 20 %, the share can be held from <<l:.0f>> to <<m:.0f>> % (industrial) and from <<n:.0f>> to <<o:.0f>> % (test).",
    a=B["c6_rise_60"], b=B["c6_rise_95"], c=B["rb_60"], d=B["rb_95"], e=B["tl40_route"], f=B["t75_route"],
    g=B["c10_rise_40"], h=B["c9_rise_75"], i=B["rb_575"], j=B["rb_t40"], k=B["rb_t35"], l=B["y20_low"], m=B["y20_high"], n=B["yt_low"], o=B["yt_high"])
say("To meet the two conditions on the barriers the stored sets held at 50 to 65 % lift the barrier of step 12 by up to <<a:.0f>> kJ/mol, the printed sets by up to <<b:.0f>>.", a=LIFT_HELD, b=LIFT_PRINTED)
_r = BEST.route[:N90]
B["s_min"], B["s_max"] = 100 * _r.min(), 100 * _r.max()
say("The share belongs to a condition: set 259 alone runs from <<a:.0f>> to <<b:.0f>> % over the 90 conditions of feeds 1 to 5 (above 100 % "
    "is possible: carbon that passed through formate can leave as CO).", a=B["s_min"], b=B["s_max"])
TIMES["R3, 32 sets"] = time.time() - _t

# %% [markdown]
# #### Three numbers for one set

# %%
print("industrial condition, %     route     net   label  article's path     test condition, %   route     net   label  article's path")
for lab, r in (("set 259", R259), ("route held at 60 %", held("route", "industrial", 0.60)),
               ("route held at 90 %", held("route", "industrial", 0.90))):
    print(f"{lab:24s} {r['route_ind']:8.1f}{r['net_ind']:8.1f}{r['label_ind']:8.1f}{r['article_ind']:14.1f}   "
          f"{'':12s} {r['route_test']:6.1f}{r['net_test']:8.1f}{r['label_test']:8.1f}{r['article_test']:14.1f}")
_p = GRAAF6.pct_CH3OH_from_CO2
B["w_net_gap"] = B["t_259_route"] - B["t_259_net"]
say("The \"about 80%\" of the 2017 article is the share of the path that it names: its printed fluxes give <<f1:.3f>>/<<f2:.2f>> = <<a:.0f>> %, this page "
    "<<b:.0f>> %. The article does not define its \"over 70% of the carbon flux\". The next sentence, \"The remainder of the carbon flux follows "
    "CO\\* -> HCO\\* -> CH2O\\*\", points to the same share; the label number, <<c:.0f>> %, would fit too, the net number, <<d:.0f>> %, less well.",
    f1=P259["flux R20, 1/s"][1], f2=P259["methanol, 1/s"][1], a=100 * P259["flux R20, 1/s"][1] / P259["methanol, 1/s"][1], b=B["t_259_route"],
    c=B["t_259_label"], d=B["t_259_net"])
say("Graaf et al. read the split from the water of three runs, with the shift reaction taken as zero, and print <<a:d>>, <<b:d>> and <<c:d>> % from "
    "CO2 (their Table 6; page `C2.4`). In this mechanism the shift runs: in set 259 at the test condition the CO2 used per methanol is <<d:.0f>> % and the route "
    "share <<e:.0f>> %.", a=int(_p[0]), b=int(_p[1]), c=int(_p[2]), d=B["t_259_net_test"], e=B["t_259_test"])
HIGH = HELD[(HELD.kind == "route") & (HELD["where"] == "industrial") & (HELD.held >= 0.85)]
B["c12_min"], B["c12_max"] = HIGH.label_ind.min(), HIGH.label_ind.max()
say("The route share is not the CO2 used. The label is the share of the carbon in the methanol that comes from the CO2 of the feed, which is what a run "
    "with labelled CO2 measures; over the 33 sets it runs from <<l:.0f>> to <<u:.0f>> %. In the sets held at 85 to 110 % of the route it stays at <<a:.1f>> "
    "to <<b:.1f>> %. Chinchen et al. made such tests (quoted in Background).",
    a=B["c12_min"], b=B["c12_max"], l=B["c5_label_min"], u=B["c5_label_max"])

# %% [markdown]
# #### One refit, live
#
# Start from set 259, hold the route share at 60 % and minimise the 216 plain differences in methanol and water with `scipy.optimize.least_squares`.
# The share enters as one more residual with a large weight; the derivatives are exact, from the block Jacobian that solves the reactors.

# %%
_t = time.time()
REFIT = M.refit(MECH, E259, BOX, RUNS, M.INDUSTRIAL, 0.60)
B["c18_rise"], B["c18_share"] = 100 * REFIT.rise, 100 * REFIT.share
B["c18_outside"] = M.outside_box(M.as_vector(MECH, REFIT.energies), BOX)
REFIT_90 = M.refit(MECH, E259, BOX, RUNS, M.INDUSTRIAL, 0.90, max_nfev=250)
B["c18_rise_90"], B["c18_capped"] = 100 * REFIT_90.rise, int(REFIT.capped)
TIMES["refit"] = time.time() - _t
print(f"share held {B['c18_share']:.1f} %; rise by our estimate 11 to 12 % (here {B['c18_rise']:.2f} %, {REFIT.evaluations} evaluations); stored set {B['c6_rise_60']:.1f} %")
print(f"the same with 90 % held, one start, at most 250 evaluations: ends by itself at 13 to 21 % (here {B['c18_rise_90']:.1f} %, "
      f"{REFIT_90.evaluations} evaluations); stored set {B['c6_rise_90']:.1f} %")
_v90 = HELD_VECTORS[held("route", "industrial", 0.90).name]
_near = lambda c: float(np.sqrt(np.mean((_v90 - VECTORS[list(SETS.index).index(c)]) ** 2)))    # noqa: E731
say("With 90 % held, this start ends at <<a:.1f>> %, <<r:.1f>> times the stored <<b:.1f>> %. The stored set lies nearer to printed set 15 "
    "(<<c:.1f>> kJ/mol, root mean square difference of the 63 energies) than to set 259 (<<d:.1f>>). So start from every distinct set you have, not from the "
    "best one alone.", a=B["c18_rise_90"], r=B["c18_rise_90"] / B["c6_rise_90"], b=B["c6_rise_90"], c=_near(15), d=_near(259))

# %% [markdown]
# ## Validation
#
# - **Another program.** Every row of `check_values.csv` is met within its own tolerance (above); that program integrates the same equations in time
#   from an empty surface and then in 40-digit arithmetic, so it checks solver and transcription. The rows of the stored sets guard the storage only.
# - **Balances.** Carbon in equals carbon out, and the CO2 used equals the water plus the formic acid made: identities that test the coding.
# - **Label balance.** The label that enters with the feed leaves again in all carbon gases (relative gap below 1e-5, a solver tolerance effect,
#   printed below).

# %%
def carbon_balance(leave_out=()):
    """Largest relative gap of the carbon balance over all reactors of set 259."""
    return float(np.abs(BEST.carbon_gap(leave_out)).max())


def water_identity(with_formic_acid=True):
    """Largest relative gap between the CO2 used and the water (and formic acid) made."""
    m = BEST.made
    made = m[:, M._IX["H2O"]] + with_formic_acid * m[:, M._IX["HCOOH"]]
    return float(np.abs(-m[:, M._IX["CO2"]] / made - 1.0).max())


B["c15_carbon"], B["c15_water"] = carbon_balance(), water_identity()
B["c19_label_balance"] = float(np.abs(BEST.label_balance_gap()).max())
print(f"label in = label out in all carbon gases: relative gap below 1e-5 (here {B['c19_label_balance']:.0e})")
print(f"check table: largest deviation below its tolerance (here {B['c14_checks']:.2f} of it)")
print(f"stored rises: within 0.1 point of the other program (here {B['c16_gap']:.3f})")
print(f"energies of the stored sets: at most {B['c7_outside']:.3f} kJ/mol outside the range of the 33 printed sets")
print(f"identities: carbon below 1e-9 (here {B['c15_carbon']:.0e}), CO2 used = water + formic acid below 1e-9 (here {B['c15_water']:.0e})")

# %% [markdown]
# ### Claims and break table
#
# Each number of the page is registered with its check. The break table puts in one defect, or one competing choice, at a time and
# shows which claims notice.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options); shares and rises in %, rises by our estimate
    ("c1_rms", "bound", dict(max=0.10, basis=CH, note="8 printed numbers of set 259, flux R25 not among them")),
    ("c1_methanol", "value", V(1e-3)), ("c1_r25", "value", V(1e-3)), ("c1_ch3o", "value", V(1e-3)),
    ("c1_met", "exact", dict(margin=float(min(abs(abs(a / b - 1.0) - 0.10) for n, a, b in PRINTED_ROWS)), min_margin=0.01,
                              note="of the 11 printed fluxes and coverages of set 259, met within 10 %")),
    ("c1_control_gap", "bound", dict(max=0.03, basis=CH, note="4 printed degrees of rate control")),
    ("c2_methanol", "bound", dict(min=-0.2, max=0.2, basis=CH, note="ln ratio, run printed in the SI of 2017")),
    ("c2_water", "bound", dict(min=-0.2, max=0.2, basis=CH, note="the same, water")),
    ("c3_count", "exact", dict(margin=1.25 - B["c3_worst"], min_margin=1e-3, note="of 33 sets within 1.25 times the misfit against the law of set 259")),
    ("c3_best", "value", V(1e-3)), ("c3_worst", "value", V(1e-3)),
    ("c3_floor", "bound", dict(max=20.0, basis=CH, note="kJ/mol, the two conditions on the barriers, 528 K")),
    ("c4_n5", "exact", dict(note="clusters at 5 kJ/mol; printed: eight")),
    ("c4_n10", "exact", dict(note="clusters at 10 kJ/mol; printed: five")),
    ("c4_n15", "exact", dict(note="clusters at 15 kJ/mol; printed: two")),
    ("c5_min", "value", V(1e-3)), ("c5_max", "value", V(1e-3)), ("c5_label_min", "value", V(1e-3)), ("c5_label_max", "value", V(1e-3)),
    ("c6_rise_60", "bound", dict(max=20.0, basis=CH, note="by our estimate, route held at 60 %; the article calls fits up to about 20 % good")),
    ("c6_rise_95", "bound", dict(max=20.0, basis=CH, note="by our estimate, route held at 95 %")),
    ("c6_rise_90", "bound", dict(max=20.0, basis=CH, note="by our estimate, route held at 90 %")),
    ("c7_outside", "bound", dict(max=0.01, basis=CH, note="kJ/mol outside the range of the 33 sets")),
    ("c8_ratio", "bound", dict(min=2.2, max=2.6, basis=CH, note="printed 0.7/0.29 with its rounding")),
    ("c9_min", "value", V(1e-3)), ("c9_max", "value", V(1e-3)),
    ("c9_rise_75", "bound", dict(max=20.0, basis=CH, note="by our estimate, route held at 75 %, test condition")),
    ("c10_rise_40", "bound", dict(max=20.0, basis=CH, note="by our estimate, approximate label held at 40 %")),
    ("c10_label_40", "value", V(1e-3)), ("c10_label_95", "value", V(1e-3)),
    ("c11_formate_min", "value", V(1e-2)), ("c11_formate_max", "value", V(1e-3)), ("c11_H_min", "value", V(1e-2)), ("c11_H_max", "value", V(1e-3)),
    ("c12_min", "value", V(1e-3)), ("c12_max", "value", V(1e-3)),
    ("c13_rms", "bound", dict(max=0.02, basis=CH, note="35 degrees of rate control of 2011")),
    ("c13_fig9", "bound", dict(max=0.02, basis=CH, note="coverages, DIGITISED Fig. 9a")),
    ("c14_checks", "bound", dict(max=1.0, basis="tolerance", note="largest deviation over the row's own tolerance")),
    ("c15_carbon", "bound", dict(max=1e-9, basis="identity", note="carbon balance")),
    ("c15_water", "bound", dict(max=1e-9, basis="identity", note="CO2 used = water + formic acid")),
    ("c16_gap", "bound", dict(max=0.1, basis=CH, note="points of the estimated rise, against rise_percent of the stored sets")),
    ("c17_restarts", "exact", dict(note="rungs of the flow that had to be tried again, set 259")),
    ("c17_jacobian", "bound", dict(max=1e-5, basis="tolerance", note="exact Jacobian against central differences")),
    ("c18_rise", "bound", dict(min=B["c6_rise_60"] - 1.0, max=B["c6_rise_60"] + 10.0, basis=CH, note="by our estimate, live refit, one start")),
    ("c18_rise_90", "bound", dict(min=B["c6_rise_90"] + 5.0, max=21.0, basis=CH, note="by our estimate, 90 % held, one start from set 259, ends by itself")),
    ("c18_capped", "exact", dict(note="1 if the refit with 60 % held ended at the cap of evaluations")),
    ("c18_share", "bound", dict(min=59.9, max=60.1, basis="tolerance", note="share held in the live refit")),
    ("r2_483_split", "value", V(1e-3)),
    ("est_worst", "value", V(1e-3)),
    ("n_within", "exact", dict(margin=float((SETS.rise - RANDOM_63).abs().min()), min_margin=0.1, note="by our estimate, of the 33 sets with a rise of at most 4.54 %")),
    ("y20_low", "value", V(1e-3)), ("y20_high", "value", V(1e-3)), ("y2_low", "value", V(1e-3)), ("y2_high", "value", V(1e-3)),
    ("yt_low", "value", V(1e-3)), ("yt_high", "value", V(1e-3)),
    ("s_min", "value", V(1e-3)), ("s_max", "value", V(1e-3)),
    ("art_limit", "value", V(1e-3)), ("rnd_63", "value", V(1e-3)), ("rnd_150", "value", V(1e-3)), ("y63_low", "value", V(1e-3)), ("y63_high", "value", V(1e-3)),
    ("lv_min_60", "value", V(1e-3)), ("lv_max_60", "value", V(1e-3)), ("lv_min_90", "value", V(1e-3)), ("lv_max_90", "value", V(1e-3)),
    ("t_95_route", "value", V(1e-3)), ("low_end_set", "exact", dict(note="set with the lowest route share at the industrial condition")),
    ("c5_min_no483", "value", V(1e-3)),
    ("rb_n", "exact", dict(note="of the 33 sets with more than 50 % by the path of the article")), ("rb_min", "value", V(1e-3)),
    ("rb_max", "value", V(1e-3)), ("rb_483", "value", V(1e-3)),
    ("rb_60", "value", V(1e-3)), ("rb_95", "value", V(1e-3)), ("rb_575", "value", V(1e-3)), ("rb_t40", "value", V(1e-3)), ("rb_t35", "value", V(1e-3)),
    ("tl40_route", "value", V(1e-3)), ("t75_route", "value", V(1e-3)),
    ("f5_edge", "value", V(1e-3)), ("f5_far_lo", "value", V(1e-3)), ("f5_far_hi", "value", V(1e-3)),
    ("f5_within", "exact", dict(margin=float((SETS.rise - B["f5_edge"]).abs().min()), min_margin=0.2, note="by our estimate, of the 33 sets within the edge of the near group of Fig. 5")),
    ("f5_too_high", "exact", dict(margin=float((SETS.rise - B["f5_edge"]).abs().min()), min_margin=0.2, note="sets in the near group of Fig. 5 (fewest) beyond those that the estimate puts within the edge")),
    ("pen_points", "bound", dict(max=1.0, basis=CH, note="points of the rise, upper bound on the first-order term of the penalty")),
    ("syn_n", "exact", dict(note="held fits of the synthetic runs")),
    ("syn_n_below", "exact", dict(margin=float((SYN_REAL - AUTHORS).abs().min()), min_margin=0.1, note="of the synthetic held fits with a real rise below 20 %")),
    ("syn_rise_min", "value", V(1e-3)), ("syn_rise_max", "value", V(1e-3)), ("syn_est_above", "value", V(1e-3)), ("syn_est_below", "value", V(1e-3)),
    ("syn_n_over_63", "exact", dict(margin=float((SYN_REAL - RANDOM_63).abs().min()), min_margin=0.1, note="of the synthetic real rises above the limit with 63 energies counted")),
    ("syn_free_min", "value", V(1e-3)), ("syn_free_max", "value", V(1e-3)), ("rise_60_up", "value", V(1e-3)), ("rise_90_up", "value", V(1e-3)),
    ("syn_live_gap", "bound", dict(max=0.05, basis="tolerance", note="points, one stored synthetic row recomputed from its stored energies")),
    ("c19_label_balance", "bound", dict(max=1e-5, basis="tolerance", note="label in minus label out, relative, set 259, 111 reactors")),
] + [(n, "value", V(1e-3)) for t in ("60", "90") for n in (f"t_{t}_route",)] + [
    (n, "value", V(1e-3)) for n in ("t_259_route", "t_259_net", "t_259_label", "t_259_test", "t_259_net_test")]
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(B[name]), **opt)
    else:
        getattr(claims, kind)(name, float(B[name]), **opt)

# %%
_t = time.time()


def of_set(r, tag):
    """Claims on a held set, taken from the reading ``r``."""
    return {f"c6_rise_{tag}": r.rise, f"t_{tag}_route": r.route_ind} | ({"rb_60": r.article_ind} if tag == "60" else {})


def row_thermal():
    en = M.Energies(E259.binding, E259.barrier, "2017-thermal")
    _, rows, rms, _ = M.printed_primary(MECH, en, TABLES_12)
    p = {n: (a, b) for n, a, b in rows}
    s = REACTORS.solve(en)
    r = reading(s)
    return {"c1_rms": rms, "c1_methanol": p["methanol, 1/s"][0], "c1_r25": p["flux R25, 1/s"][0], "c1_ch3o": p["coverage CH3O*"][0],
            "c1_met": len(met_within_print(rows)[0]) - len(met_within_print(rows)[1]),
            "c1_control_gap": max(abs(a - b) for n, a, b in rows if n.startswith("rate control")),
            "t_259_route": r["route_ind"], "t_259_net": r["net_ind"], "t_259_label": r["label_ind"], "t_259_test": r["route_test"],
            "t_259_net_test": r["net_test"],
            "s_min": 100 * s.route[:N90].min(), "s_max": 100 * s.route[:N90].max()}


def row_direct():
    sets, vectors, floor, _ = solve_columns("barrier")
    s = REACTORS.solve(M.table_s2_energies(MECH, TABLE_S2, "set_483", reading="barrier"))
    return set_results(sets, vectors) | {"c3_floor": floor, "n_within": int((sets.rise <= RANDOM_63).sum()),
                                         "r2_483_split": 100 * s.rate(34)[I_IND] / s.methanol[I_IND]}


def row_run():
    _, m, w = M.printed_run(MECH, E259, flow_factor=2.0)
    return {"c2_methanol": m, "c2_water": w}


def row_logs():
    a, b = ((s.methanol[:N90], s.water[:N90]) for s in (_s11, BEST))
    return {"c8_ratio": M.sum_of_squares(*a, *LAW, logs=True) / M.sum_of_squares(*b, *LAW, logs=True)}


def row_group_a():
    t = SETS[SETS.group == "A"]
    return {"c11_formate_min": t.formate.min(), "c11_H_min": t.H.min(), "c5_min": t.route_ind.min(), "c5_max": t.route_ind.max(),
            "c11_H_max": t.H.max(), "low_end_set": int(t.route_ind.idxmin()), "c5_min_no483": t.route_ind.min()}


def row_60_added():
    r = held("route", "industrial", 0.60)
    return {"c12_min": min(B["c12_min"], r.label_ind)}


def row_two_only():
    t = HIGH[HIGH.held <= 0.90]
    return {"c12_max": t.label_ind.max()}


def row_90():
    gap = [abs(100 * M.sum_of_squares(s.methanol[:N90], s.water[:N90], BEST.methanol[:N90], BEST.water[:N90]) * 75 / N90
               / M.SSR_PRIMARY - r.rise_percent) for r in (M.stored_row(PROFILE, "route", "industrial", v) for v in (0.60, 0.90, 1.05))
           for s in (REACTORS.solve(M.stored_energies(r)),)]
    return {"c16_gap": max(gap)}


def row_limits(industrial, test):
    a, b = limits("route", "industrial", industrial)
    c, d = limits("route", "test", test)
    return {"y20_low": a, "y20_high": b, "yt_low": c, "yt_high": d}


def row_random(limit):
    a, b = limits("route", "industrial", limit)
    return {"y2_low": a, "y2_high": b, "rnd_150": limit}


def row_refit():
    r = M.refit(MECH, E259, BOX, RUNS, M.INDUSTRIAL, 0.60, max_nfev=10)
    return {"c18_rise": 100 * r.rise, "c18_capped": int(r.capped)}


def row_near():
    r = M.refit(MECH, M.stored_energies(M.stored_row(PROFILE, "route", "industrial", 0.90)), BOX, RUNS, M.INDUSTRIAL, 0.90, max_nfev=40,
                target=(BEST.methanol[:N108], BEST.water[:N108]))
    return {"c18_rise_90": 100 * r.rise}


def row_soft():
    r = M.refit(MECH, E259, BOX, RUNS, M.INDUSTRIAL, 0.60, weight=1.0, max_nfev=40)
    return {"c18_share": 100 * r.share}


def row_rung():
    r = M.Reactors(MECH, **M.stack(RUNS, M.INDUSTRIAL, M.TEST))
    r.solve(E259, factor=10.0)
    return {"c17_restarts": r.restarts}


def row_jacobian():
    def wrong(x):
        g, J = frozen(x)
        return g, 1.001 * J
    return {"c17_jacobian": check_jacobian(wrong, _x)["max_rel_error"]}


def row_electronic():
    en = M.published_shifts(SHIFTS, "2011-electronic")
    return {"c13_rms": M.table6_rms(MECH, en, TABLE6)[0], "c13_fig9": fig9a_rms(en)}


def label_claims(fixed=()):
    """The label claims with the pools ``fixed`` forced to the label 1 (the defect: CO2 made from CO counted as labelled)."""
    lab = lambda sol: 100 * sol.label_with(fixed)    # noqa: E731
    b259, sets = lab(BEST), np.array([lab(s_)[I_IND] for s_ in SET_SOLS])
    hi = [lab(HELD_SOLS[i]) for i in HIGH.index]
    g = {k: lab(HELD_SOLS[held(*v).name])[I_IND] for k, v in LABELS_HELD.items()}
    return {"t_259_label": b259[I_IND], "c5_label_min": sets.min(),
            "c5_label_max": sets.max(), "c12_min": min(h[I_IND] for h in hi), "c12_max": max(h[I_IND] for h in hi),
            "c10_label_40": g["lo"],
            "c10_label_95": g["hi"], "c19_label_balance": float(np.abs(BEST.label_balance_gap(fixed)).max())}


def random_limits(fitted=63, cut=0.35):
    """The limit with ``fitted`` energies counted, the range of the share at it, and the limit of the article for the cut ``cut``."""
    limit = 100 * f_dist.ppf(0.95, 1, 150 - fitted) / (150 - fitted)
    low, high = limits("route", "industrial", limit)
    return {"rnd_63": limit, "y63_low": low, "y63_high": high, "n_within": int((SETS.rise <= limit).sum()), "art_limit": 100 * (cut / 0.29 - 1)}


ROWS = [
    ("set 259: barriers with zero-point and thermal terms", row_thermal),
    ("run printed in the SI: flow doubled", row_run),
    ("Table S2: barrier rows added to the DFT barriers directly", row_direct),
    ("route held at 55 % in place of 60 % (sensitivity)", lambda: of_set(held("route", "industrial", 0.55), "60")),
    ("route held at 105 % in place of 90 % (sensitivity)", lambda: of_set(held("route", "industrial", 1.05), "90")),
    ("range of the energies without set 483", lambda: {"c7_outside": M.outside_box(
        HELD_VECTORS, (VECTORS[SETS.index != 483].min(axis=0), VECTORS[SETS.index != 483].max(axis=0)))}),
    ("misfit on logarithms in place of plain differences", row_logs),
    ("test condition: held at 80 % in place of 75 %", lambda: {"c9_rise_75": held("route", "test", 0.80).rise}),
    ("label held at 100 % in place of 40 and 95 % (sensitivity)", lambda: label_range(dict(lo=("label", "industrial", 1.0),
                                                                                           hi=("label", "industrial", 1.0)))),
    ("CO2 made from CO counted as labelled", lambda: label_claims(("CO2*",))),
    ("stored sets held at 55, 105, 52.5 % (industrial), label 45 %, 80, 32.5, 30 % (test) (sensitivity)", lambda: both_counts(dict(
        low=("route", "industrial", 0.55), high=("route", "industrial", 1.05), part=("route", "industrial", 0.525),
        lab=("label", "industrial", 0.45), t_high=("route", "test", 0.80), t_a=("route", "test", 0.325), t_b=("route", "test", 0.30)))),
    ("article's path counted with the six steps of our count", lambda: article_claims(M.STEPS_CO2)),
    ("article's path counted by step 36 only", lambda: article_claims((36,))),
    ("one feed left out, rise not scaled back to 75 runs", lambda: leave_one_feed_out(rescale=False)),
    ("best objective of Fig. 5 read as 0.29 in place of 0.302 (sensitivity)", lambda: fig5_numbers(best=0.29)),
    ("penalty of 20 % of the objective in place of 4 % (sensitivity)", lambda: penalty_bound(best=0.29 / 0.8)),
    ("penalty measured from set 15 in place of set 259 (sensitivity)", lambda: penalty_bound(ref=M.table_s2_energies(MECH, TABLE_S2, "set_15"))),
    ("20 fitted energies counted in place of 63, cut at 0.40 in place of 0.35", lambda: random_limits(20, 0.40)),
    ("synthetic real rise against the misfit of set 259 in place of the best free fit", lambda: synthetic_summary(SYN, base="misfit_259_1e-6")),
    ("synthetic share taken from the held fits in place of the free fits", lambda: synthetic_summary(SYN, share="reached")),
    ("synthetic limit of 10 % in place of 20 % (sensitivity)", lambda: synthetic_summary(SYN, limit=10.0)),
    ("synthetic runs of the first four seeds only (sensitivity)", lambda: synthetic_summary(SYN[SYN.seed <= 4]) | {"syn_n": len(SYN[SYN.seed <= 4])}),
    ("synthetic row recomputed with the free fit replaced by set 259", lambda: synthetic_recheck(_row, free_energies=E259)),
    ("group A alone in place of the 33 sets", row_group_a),
    ("the set held at 60 % added to those held at 85 to 110 %", row_60_added),
    ("sets held at 85 and 90 % only", row_two_only),
    ("set of 2011: electronic barriers in its rule", row_electronic),
    ("change of the number of moles left out of the reactor", lambda: {
        "c14_checks": worst_check(M.check_quantities(*CHECK_ARGS, mole_change=False))}),
    ("by-products left out of the carbon balance", lambda: {"c15_carbon": carbon_balance(("CH2O", "HCOOH", "HCOOCH3"))}),
    ("formic acid left out of the CO2 balance", lambda: {"c15_water": water_identity(False)}),
    ("90 conditions in place of 108", row_90),
    ("limit of 30 % in place of 20 %, 25 % at the test condition", lambda: row_limits(30.0, 25.0)),
    ("limit of 10 % in place of 2.6 %", lambda: row_random(10.0)),
    ("flow raised by factors of 10", row_rung),
    ("Jacobian 0.1 % too large", row_jacobian),
    ("refit stopped after 10 evaluations", row_refit),
    ("refit with 90 % held started from the stored set", row_near),
    ("refit with a weight of 1 on the held share", row_soft),
]
claims.define_rows([n for n, _ in ROWS])
CAUGHT = {}
for label, run in ROWS:
    for name, value in run().items():
        CAUGHT.setdefault(label, []).append((name, value, claims.breaks(label, name, value)))
TIMES["break table"] = time.time() - _t
print(f"{'defect or competing choice':<64}{'failed':>7}   examples")
for label, hits in CAUGHT.items():
    bad = [(n, v) for n, v, c in hits if c]
    print(f"{label:<64}{len(bad):>7d}   " + "; ".join(
        f"{n}: (here {B[n]:.3g} -> {v:.3g})" if n[:3] in ("c15", "c17", "c18") else f"{n}: {B[n]:.3g} -> {v:.3g}" for n, v in bad[:3]))
_open = sorted(set(claims.metrics) - {n for h in CAUGHT.values() for n, _, c in h if c})
print(f"\n{len(ROWS)} rows, {len(claims.metrics)} claims, without a failing row: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s: " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %%
# The numbers typed in the opening and its bullets, tied to their claims
for text, name in (("71", "c5_min"), ("83", "c5_max"), ("33", "c3_count"), ("20", "art_limit"), ("60", "t_60_route"), ("90", "t_90_route"),
                   ("6.1", "syn_est_below"), ("13.1", "syn_est_above"),
                   ("16", "syn_n"), ("17", "rise_60_up"), ("14", "rise_90_up"),
                   ("2", "rb_483"), ("4.5", "rnd_63"), ("66", "syn_free_min"), ("84", "syn_free_max"), ("73", "t_259_route"), ("9", "n_within"), ("42", "c9_min"), ("67", "c9_max"),
                   ("42", "c10_label_40"), ("90", "c10_label_95"), ("64", "y63_low"), ("84", "y63_high")):
    claims.says(text, name)

# %% [markdown]
# **What the page does not claim.** That the authors are wrong about the share, or said that the data fix it. That the true share is known, or that no
# set exists outside the ranges found. That the held sets are physical. That the room found holds for independent random errors: by the 95 % test
# the range is narrow (opening).

# %% [markdown]
# ## What pymrm adds
#
# Little. `newton` solves all reactors of a set in one call, with the failure of a step reported, and `checks.check_jacobian` tests the exact Jacobian.
# There is no grid and no operator; SciPy in a loop would do the same, and the refit is SciPy's `least_squares`.

# %% [markdown]
# ## Reuse
#
# **1. Ask a fitted model how firmly the data fix the number you care about.** Take your best fit and the number you want (a share, a yield, a
# selectivity). Hold it at other values on both sides, adding it as one more residual with a large weight, fit all constants again and read off the
# range at a limit on the rise that you set first (textbooks call this a profile likelihood; it needs more measurements than constants): for N independent errors of equal size and p fitted constants the 95 % limit is 100 F/(N - p) %, with F the
# 95 % value of the F distribution for 1 and N - p degrees of freedom (here 4.5 %; 384/N % only if N is much larger than p). A looser limit
# needs its own reason. If the measurements are not printed, use the distance to the rates of the
# best fit, as here, and check it on synthetic runs, where the rise can be computed directly (R3); it holds near the best fit only, and for part of the 33 printed sets it is
# too high. Try several starts, because one may stop early. `refit(mech, start, box, runs, held, share)` does it for this mechanism.
#
# **2. Rates, shares and coverages of a set at your condition.** `shares_at(mech, energies, y_in, T, P, q)` returns them, with P in bar and q in mol of
# feed per mol of sites and second. It raises an error for impossible inputs (for example a negative feed, a temperature outside 483 to 528 K, and in
# `refit` a share outside -0.5 to 2: give a fraction, not a percentage) and warns outside the conditions of the runs.

# %%
_e = M.shares_at(MECH, E259, {"CO": 0.10, "CO2": 0.05, "H2": 0.85}, T=505.0, P=40.0, q=0.5)
print("set 259 at 505 K, 40 bar: " + ", ".join(f"{k} {_e[k]:.3g}" for k in ("methanol", "water", "route", "net_co2", "label")))

# %% [markdown]
# **Related pages:** `C2.4`, `C2.5`, `C2.21` (rate laws for the same gas), `C2.18`, `C1.1`.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

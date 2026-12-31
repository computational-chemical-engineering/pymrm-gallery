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
# title: "Grabow and Mavrikakis (2011): 49 surface steps to methanol, and why 33 fits that agree do not fix the route"
# description: "A surface mechanism for methanol on copper with the 33 printed sets of fitted energies: they agree on the share of the methanol that takes the CO2 route, through formate. Holding that share elsewhere and fitting again shows, by our estimate, how loosely the measured rates fix it."
# categories: [sec:C, struct:S1, struct:S10, tier:T2, data:tier2]
# date: 2026-12-31
# ---
#
# # Grabow and Mavrikakis (2011): 49 surface steps to methanol, and why 33 fits that agree do not fix the route
#
# **Catalog ID:** `C1.8` · **Structures:** `S1`, `S10` · **Tier:** T2
#
# Methanol forms over copper from CO, CO2 and hydrogen; how much CO2 is used up follows from the water that forms with
# the methanol, but by which route the methanol forms does not. So Rangarajan, Maravelias and Mavrikakis (2017) fitted a
# mechanism of 49 surface steps to measured rates from 500 random starts, and printed the 33 best sets of energies.
# **All 33 give nearly the same answer: at an industrial condition 71 to 83 % of the methanol takes the CO2 route,
# through formate. The rates do not fix it that well: hold this share at 60 or at 90 %, fit the energies again, and the
# misfit to the measured rates rises by about a tenth, by our estimate; the authors accepted a fifth.** Restarting a fit
# shows how many valleys there are, not how wide they are.
#
# - **How the rise is estimated.** The 75 measured runs are plotted without their conditions, so the misfit itself cannot
#   be computed here. By our estimate the rise is the squared distance between the rates of a new set and those of the
#   authors' best set. This assumes that their best set is a minimum of their score, so that small steps away from it cost nothing at first order, and that
#   our 108 conditions stand for their runs.
# - **A stricter yardstick gives a narrower range.** At the authors' own limit of 20 % the share can be held from 57 to
#   100 %, by our estimate. If the misfit is read as independent random error, the same numbers leave about 66 to 79 % (a rise of 2.6 %, by our estimate); that
#   test also excludes 24 of the 33 printed sets.
# - **Counted by the origin of the carbon** (what a run with labelled CO2 measures), the share can be held from 40 to 95 %
#   with a rise below 20 %, by our estimate.
# - **The industrial condition (528 K, 76 bar) lies outside the runs** (483.5 to 516.7 K, 15 to 50 bar), so the share
#   there is extrapolated. At a test condition inside the runs (499.3 K, 30 bar) the 33 sets give 42 to 67 %, and the
#   share can be held from 33 to 76 % at the authors' limit, by our estimate.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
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
# Methanol is made from CO, CO2 and hydrogen over a copper catalyst. Two routes lead to it. In the **CO route** carbon
# monoxide takes up hydrogen atoms one by one. In the **CO2 route** carbon dioxide first becomes formate (HCOO, a CO2
# with one hydrogen atom, bound to the copper) and then formic acid. A third reaction, the water-gas shift, turns CO and
# water into CO2 and hydrogen and mixes the two carbon sources. Which route carries the methanol has been argued about for decades. The
# 2011 article recalls that "the isotope labeling experiments by Chinchen et al. strongly suggested that CO2 is the main
# carbon source" (p. 366).
#
# A gas analysis at the reactor outlet gives the methanol and the water. It does not see the routes. A **microkinetic
# model** can be asked instead: it writes every elementary step on the copper surface with its own rate constant.
# Grabow and Mavrikakis (2011) set up 49 steps with energies from quantum chemistry (density functional theory, DFT: a
# calculation of the energy of molecules on a perfect copper crystal), and then changed the energies until the model followed
# rates measured by Graaf et al. (1988) on an industrial catalyst.
#
# **What the 2011 article says.** "The number of adjustable parameters in our complex model with 49 elementary steps is quite
# large, and multiple solutions could be found that fit the experimental data reasonably well" (p. 374). At 499.3 K "roughly 2/3 of CH3OH is
# formed from CO2" (p. 376), and "conclusions about the main carbon source in CH3OH can only be made for specific
# conditions and may not be generalized" (p. 379).
#
# **What the 2017 article says.** Rangarajan, Maravelias and Mavrikakis fitted the same 49 steps again, from 500 starts.
# In their best ("primary") solution, number 259, the CO2 pathway "contributes about 80% of the total methanol production
# rate", and "CO2 contributes over 70% of the carbon flux in methanol formation" (p. 25852). They judge it by its sum of
# squares, 0.29, "which corresponds to an average relative error of 12% for methanol and water turnover frequency"; the
# set of 2011 has 0.7 "for the same data set" (p. 25852). "There are 33 solutions with an objective value of less than 0.35 which is about 20% higher than the
# objective value of the primary solution (0.29)" (p. 25853). About 400 more "have an objective around 0.4" (p. 25853);
# they are not printed, and their Fig. 5 shows no gap at the cut of 0.35. The authors group the 33 by their energies and conclude that "it is likely that there are multiple distinct
# reaction mechanisms that account for the experimental data"; "A detailed analysis of each solution is beyond the scope of
# this work" (p. 25854). On many starts they write: "Although this does not rigorously ensure that all minima have been
# found, a multistart approach offers a systematic means to explore the parameter space comprehensively" (p. 25851). On the
# uncertainty of the parameters: "An ill-conditioned Hessian often results in spurious large uncertainty bounds, as is the
# case for the specific problem at hand", and "A full-fledged analysis of the uncertainty on the parameter estimates is
# beyond the scope of this work" (p. 25859).
#
# So the authors claim no range for the share, and none of the three articles named here gives one. **This page adds** the
# shares and the coverages of the other 32 printed solutions, and the range when the share is held and the energies are
# fitted again. To hold a quantity and refit is a known method (profile likelihood).
#
# **The article in between.** Rubert-Nason, Mavrikakis, Maravelias, Grabow and Biegler (2014, doi 10.1002/aic.14322) fitted 26
# energies of a smaller network to the same 75 runs, also from many starts. They "identified several solutions of similar quality,
# with different parameter sets" (p. 1344), and they write that the fit is in places "flat with respect to one or more parameters"
# (p. 1340). They print the energies of seven solutions, but no share of the two routes.

# %% [markdown]
# ## The published model
#
# **Steps.** A copper site, written `*`, is a place on the surface where one molecule can sit; `CO*` is CO on a site. The
# 49 steps are 8 adsorptions (a gas molecule takes a site, or H2 takes two) and 41 surface steps such as
# `HCOOH* + H* -> CH3O2* + *`. Every species takes one site and neighbours do not interact (2011, p. 367). The
# **coverage** of a species is the share of the sites that it holds.
#
# **Energies.** The **binding energy** is the energy a molecule gains by sitting on the surface. The **transition state
# energy** is the energy at the top of the hill between reactants and products; the **barrier** $E_k$ is its height above
# the reactants. Rates are per site:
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
# **Barriers in 2011.** $E_k = E_{k,DFT} + \omega_k(\Delta H_k - \Delta H_{k,DFT})$ (p. 367): a barrier moves with the
# heat of its step. The page reads $E_{k,DFT}$ with its zero-point and thermal terms, the reading that returns the
# printed Table 6 (R1).
#
# **Reactor.** One well-mixed vessel in steady state. With $q$ mol of feed per mol of sites and second and $n$ mol out per
# mol in,
#
# $$q\,(y_{in,g} - n\,y_g) + R_g = 0, \qquad \sum_k \nu_{sk} r_k = 0, \qquad \sum_s\theta_s + \theta_* = 1 .$$
#
# **Three shares that must not be mixed.**
#
# | name | meaning | in the code |
# |---|---|---|
# | **route** | methanol that passes through formate or formic acid, over all methanol: the CO2 route | `Solution.route` |
# | **net** | CO2 used up per methanol, net; equal to water per methanol but for traces of formic acid, so it is measured | `Solution.net_co2` |
# | **label** | carbon in the methanol that started as CO2; what a run with labelled CO2 measures | `Solution.label` |
#
# They differ because the shift reaction makes CO2 out of CO: carbon can start as CO and still take the CO2 route.

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed:** all energies, Shomate fits and factors; 0.3 mol of sites per kg (2011, p. 374); the industrial condition
# with its flow (2017, p. 25852); the 63 numbers of each of the 33 sets (2017, SI Table S2).
#
# **Not printed:** the conditions of the 75 runs of the fit (their number and the first two conditions stand in the SI, pp. S3
# and S4); the flow behind the 2011 calculations; the reference pressure of the entropies; the area of a site.
#
# **CHOSEN by the page:**
#
# - 108 conditions stand for the 75 runs: feeds 1 to 5 of Graaf's Table 5 at 3 pressures, 3 temperatures and flows of 1e-3 and
#   6e-3 m³/(s kg) (90), and the 18 runs with feed 6 (no CO). Sums over them are scaled by 75/108.
# - Every fitted energy stays inside the range that it spans over the 33 printed sets.
# - The CO2 route is counted where carbon leaves formate or formic acid (net rates of steps 22, 23, 28, 34, 35, 36).
# - The test condition has a flow of 0.19 per second and site. One bar is the reference pressure. A site has the area of one
#   copper atom in the closest-packed face; adsorption is so fast that its value does not matter.
# - The grid of held shares.
#
# **Assumed, and tested by no table here:** a barrier deviation that does not depend on temperature, with the factor taken
# at 298 K; one site per species; an ideal gas.
#
# The limits in the claims table were set with planning values known, except where they are the authors' (20 %).

# %% [markdown]
# ## The data
#
# Printed tables of both articles and their Supporting Information, transcribed; curves of Fig. 9a of 2011, DIGITISED.
# `c18-profile-sets.csv` holds 32 sets of energies with a share held. They are **computed, not measured**: a separate search
# with several starts made them, and this page solves each again.
#
# Borrowed from page `C2.4`: Graaf's conditions (Table 5) and the constants of his rate law (Eqs. 46 to 51). That page's
# findings about these rows: the constants are used as printed (its misprints M1, M2 and M4 are in the notation, not in the
# numbers), and it reads the flow as the outlet flow, while this page takes it as the feed, which matters for no verdict because the conditions are CHOSEN. Borrowed from
# page `C2.21`: pressures and flows of the feed-6 runs, DIGITISED from Graaf's Fig. 4. That page notes a catalyst batch of another
# activity and that some markers were read by eye; this page uses the pressures and flows, not the measured rates.

# %%
STEPS, SPECIES = (load_data(f"grabow-2011-{n}.csv", page=PAGE) for n in ("steps", "si-species"))
SHIFTS, TABLE6, FIGS = (load_data(f"grabow-2011-{n}.csv", page=PAGE) for n in ("enthalpy-shifts", "table6", "figs-8-9-10b"))
TABLE_S2, TABLES_12 = (load_data(f"rangarajan-2017-{n}.csv", page=PAGE) for n in ("table-s2", "tables-1-2"))
PROFILE = load_data("c18-profile-sets.csv", page=PAGE)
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
# Each reactor has 31 unknowns: the logarithms of 8 pressures, 22 coverages and the share of free sites, which span some
# 30 decades. `pymrm.newton` solves all reactors of one set of energies in one call with an exact, block-diagonal
# Jacobian. The start is chemical equilibrium of the gas and the surface, where nothing flows; the flow then rises to its
# value by factors of 3. Every balance is divided by its one-way rates. The gas balances take the production through the surface steps,
# since the fast adsorption steps cancel to many digits.
#
# There is no grid, and `NumJac` is no option here: finite differences lose the small net rates. A loop over the reactors with a
# solver from SciPy would do the same.
#
# The table `check_values.csv` comes from another program (other code, same equations). It guards the transcription and the
# solver, not the physics. The page's functions must meet it before the first result.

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
TIMES["check values"] = time.time() - _t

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
    for tag, i in (("ind", I_IND), ("test", I_TEST), ("short", I_SHORT)):
        out |= {f"route_{tag}": 100 * sol.route[i], f"net_{tag}": 100 * sol.net_co2[i], f"label_{tag}": 100 * sol.label[i]}
    for name, sp in (("formate", "HCOO*"), ("H", "H*"), ("OH", "OH*"), ("CO", "CO*"), ("free", "*")):
        out[name] = sol.coverage(sp)[I_IND]
    return out


# %% [markdown]
# ## Results
#
# ### R1. The model is the authors'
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
say("**Set 259.** Over the 8 numbers marked above, the relative deviation is <<a:.1f>> % (rms). One printed flux is not met: "
    "step 25, CH3O\\* + H\\* to CH3OH\\*, runs at <<b:.3f>> 1/s where the article prints <<c:.3f>>. The four degrees of rate "
    "control agree within <<d:.3f>>. For the first run printed in the SI of 2017 (483.5 K, 15.1 bar) the model gives "
    "<<e:.2f>> times the printed methanol and <<f:.2f>> times the printed water.",
    a=100 * B["c1_rms"], b=B["c1_r25"], c=P259["flux R25, 1/s"][1], d=B["c1_control_gap"], e=np.exp(B["c2_methanol"]),
    f=np.exp(B["c2_water"]))
say("**Set of 2011.** With its own rule for the barriers the model returns the 35 printed degrees of rate control (Table 6, "
    "499.3 K) within <<a:.3f>> (rms), and the coverages of Fig. 9a (528 K, DIGITISED) within <<b:.4f>>. The flow is not printed "
    "there: 0.19 and 4 per second and site are CHOSEN to fit.", a=B["c13_rms"], b=B["c13_fig9"])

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
# ### R2. The 33 sets agree on the route and not on the surface
#
# The barrier rows of Table S2 are used here as follows: the difference between a column and column 259 is taken as a
# difference of transition state energy, the quantity that was varied in the fit (SI pp. S4, S5). Read so, all 33 columns
# follow the rates as well as the article says and keep its two conditions on the barriers within 20 kJ/mol; added to the DFT
# barriers directly, 5 of the 33 do.
#
# "Follow the rates" is scored here against Graaf's rate law at the 90 conditions, by the sum of squares relative to that of set 259. The law
# is a fit to the measured runs and not the runs themselves.

# %%
_t = time.time()


def solve_columns(reading_of_rows):
    """Readings and vectors of the 33 printed sets, and the largest violation of the two conditions on the barriers."""
    rows, vectors, floor = [], [], 0.0
    for c in COLUMNS:
        en = M.table_s2_energies(MECH, TABLE_S2, c, reading=reading_of_rows)
        rows.append(reading(REACTORS.solve(en)) | {"set": int(c[4:])})
        vectors.append(M.as_vector(MECH, en))
        raw = MECH.Ea_el[8:] + en.barrier[8:]
        dH = MECH.barriers([528.0], en)[1][0, 8:]
        floor = max(floor, float(np.max(np.maximum(dH, 0.0) - raw)))
    return pd.DataFrame(rows).set_index("set"), np.array(vectors), floor


SETS, VECTORS, B["c3_floor"] = solve_columns("transition state")
BOX = (VECTORS.min(axis=0), VECTORS.max(axis=0))


def set_results(sets, vectors):
    """Claims on the 33 sets."""
    good = sets.rise[sets.rise < 25.0]
    return {"c3_count": int((sets.law <= 1.25).sum()), "c3_best": sets.law.min(), "c3_worst": sets.law.max(),
            "c4_n5": len(set(M.clusters(vectors, 5.0))), "c4_n10": len(set(M.clusters(vectors, 10.0))),
            "c4_n15": len(set(M.clusters(vectors, 15.0))), "c5_min": sets.route_ind.min(), "c5_max": sets.route_ind.max(),
            "c9_min": sets.route_test.min(), "c9_max": sets.route_test.max(), "c11_formate_min": sets.formate.min(),
            "c11_formate_max": sets.formate.max(), "c11_H_min": sets.H.min(), "c11_H_max": sets.H.max(),
            "c5_label_min": sets.label_ind.min(), "c5_label_max": sets.label_ind.max(),
            "est_count": len(good), "est_good_max": good.max(), "est_worst": sets.rise.max()}


B |= set_results(SETS, VECTORS)
LABELS = M.clusters(VECTORS, 5.0)
NAMES = {259: "A", 2: "B1", 270: "B2", 15: "C", 45: "D", 248: "E", 482: "482", 483: "483"}
_name = {LABELS[list(SETS.index).index(s)]: n for s, n in NAMES.items()}
SETS["group"] = [_name[v] for v in LABELS]


def span(v, f=".0f"):
    a, b = format(v.min(), f), format(v.max(), f)
    return a if a == b else f"{a}-{b}"


print("groups: clusters at 5 kJ/mol; industrial condition unless stated; shares in %")
print(f"{'group':5s} {'sets':>4s} {'route':>8s} {'label':>8s} {'route, test':>12s} {'formate':>16s} {'H*':>14s} {'OH*':>16s} {'score/259':>10s}")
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
say("**The reading of Table S2.** Scored against the law, the 33 sets have <<a:.2f>> to <<b:.2f>> times the sum of squares of set 259; "
    "the article has all of them below about 1.2 times. The two conditions on the barriers are missed by at most <<c:.0f>> kJ/mol. The article counts "
    "\"eight, five, and two clusters\" at 5, 10 and 15 kJ/mol (p. 25854); the page finds <<d:d>>, <<e:d>> and <<f:d>>. These clusters are those of "
    "the printed numbers themselves, so alone they do not prove the reading.", a=B["c3_best"], b=B["c3_worst"], c=B["c3_floor"],
    d=B["c4_n5"], e=B["c4_n10"], f=B["c4_n15"])
_s11 = REACTORS.solve(E2011)
B["c8_ratio"] = reading(_s11)["law"]
say("**The score.** On this score the set of 2011 has <<a:.2f>> times the sum of squares of set 259; the 0.7 and 0.29 printed in 2017 give "
    "<<b:.2f>>. The 2014 article prints 1.38 for the set of 2011 (Table 1) where the 2017 article has 0.7, and both have 0.34 for the "
    "best fit of 2014; with 1.38 the printed ratio is <<c:.1f>>. This page uses the score of the 2017 article.",
    a=B["c8_ratio"], b=0.7 / 0.29, c=1.38 / 0.29)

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
# those of set 259 and every energy stays inside the range of the 33 printed sets. How much worse does such a set describe
# the measurements?
#
# The authors plot the 75 runs without their conditions (their Fig. 3), so that misfit cannot be computed. **The estimate:** their score is the sum
# of squared differences of methanol and water rates, with weights of 1 (Eq. 9, p. 25848; p. 25852). Its
# best value is the printed 0.29, in units of (0.01 1/s)² (the unit stands in Table 1 of the 2014 article). At a minimum the first-order change is zero, so the rise is the squared distance
# to the rates of the best set:
#
# $$\text{rise} \approx \frac{75}{108}\,\frac{\sum_{108}\left[(M - M_{259})^2 + (W - W_{259})^2\right]}{0.29\times10^{-4}\ \mathrm{s^{-2}}} .$$
#
# This assumes that set 259 is a minimum of the authors' score and that our 108 conditions stand for their 75 runs.

# %%
_t = time.time()
HELD = []
HELD_VECTORS = []
for _, row in PROFILE.iterrows():
    en = M.stored_energies(row)
    HELD.append(reading(REACTORS.solve(en)) | {"kind": row.held_quantity, "where": row.held_condition,
                                                "held": row.held_value, "stored_rise": row.rise_percent})
    HELD_VECTORS.append(M.as_vector(MECH, en))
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


RANDOM = 100 * 3.84 / 150                                            # 95 % limit of chi-square, over 150 residuals
AUTHORS = 20.0
B["y20_low"], B["y20_high"] = limits("route", "industrial", AUTHORS)
B["y2_low"], B["y2_high"] = limits("route", "industrial", RANDOM)
B["yt_low"], B["yt_high"] = limits("route", "test", AUTHORS)
B["n_excluded"] = int((SETS.rise > RANDOM).sum())
for tag, r in (("60", held("route", "industrial", 0.60)), ("90", held("route", "industrial", 0.90))):
    B |= {f"c6_rise_{tag}": r.rise, f"l_{tag}": r.law, f"t_{tag}_route": r.route_ind, f"t_{tag}_net": r.net_ind,
          f"t_{tag}_label": r.label_ind, f"d_{tag}_M": r.dM, f"d_{tag}_W": r.dW, f"t_{tag}_test": r.route_test}
B |= {"t_259_route": R259["route_ind"], "t_259_net": R259["net_ind"], "t_259_label": R259["label_ind"],
      "t_259_test": R259["route_test"], "t_259_net_test": R259["net_test"], "t_259_label_test": R259["label_test"]}
B |= {"c9_rise_35": held("route", "test", 0.35).rise, "c9_rise_75": held("route", "test", 0.75).rise,
      "c10_rise_40": held("label", "industrial", 0.40).rise, "c10_rise_45": held("label", "industrial", 0.45).rise,
      "c10_rise_90": held("label", "industrial", 0.90).rise, "c10_rise_95": held("label", "industrial", 0.95).rise}

for kind, where in (("route", "industrial"), ("label", "industrial"), ("route", "test")):
    tag = {"industrial": "ind", "test": "test"}[where]
    t = HELD[(HELD.kind == kind) & (HELD["where"] == where)].sort_values("held")
    print(f"{kind} held, {where} condition, % (rises by our estimate)")
    for lab, col in ((f"{kind} held", f"{kind}_{tag}"), ("estimated rise", "rise"), ("net", f"net_{tag}"),
                     ("label" if kind == "route" else "route", ("label_" if kind == "route" else "route_") + tag)):
        print(f"  {lab:15s}" + "".join(f"{v:7.1f}" for v in t[col]))

# %%
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True)
for ax, where, title in zip(axs, ("industrial", "test"),
                            ("industrial condition, 528 K, 76 bar (extrapolated)", "test condition, 499.3 K, 30 bar (inside the runs)")):
    tag = {"industrial": "ind", "test": "test"}[where]
    x, y = profile_curve("route", where)
    v = SETS[f"route_{tag}"]
    ax.axvspan(v.min(), v.max(), color="#D55E00", alpha=0.10, lw=0)
    ax.plot(x, y, "-s", ms=4, color="0.25", lw=1.5, label="share held, energies fitted again")
    ax.plot(v, SETS.rise, "o", ms=6, color="#D55E00", mec="white", mew=0.5, label="the 33 printed sets (shaded: their range)")
    ax.axhline(AUTHORS, color="#0072B2", ls="--", lw=1.2, label="20 %: the authors' limit")
    ax.axhline(RANDOM, color="#009E73", ls=":", lw=1.6, label="2.6 %: limit for random error")
    ax.set(xlabel="share of the methanol that takes the CO2 route, %", ylim=(-1.5, 55))
    ax.set_title(title, fontsize=10)
    for s, text in ((483, "483"), (270, "270, 474")):                # outside the 20 % by our estimate
        ax.annotate(text, (v[s], SETS.rise[s]), xytext=(6, -3), textcoords="offset points", fontsize=8)
axs[0].set_ylabel("rise of the misfit, by our estimate, %")
fig.suptitle("The 33 fits sit close together; the misfit rises slowly to both sides (by our estimate)", fontsize=11)
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.06, 1, 1))
plt.show()

# %%
say("**Route share at the industrial condition.** Held at 60 % the misfit rises by <<a:.1f>> %, held at 90 % by <<b:.1f>> %, by our "
    "estimate. At the authors' limit of 20 % the share can be held from <<c:.1f>> to <<d:.1f>> %. These ends are found by linear "
    "interpolation between the sets of the table; a set outside them was not found, which does not exclude one.",
    a=B["c6_rise_60"], b=B["c6_rise_90"], c=B["y20_low"], d=B["y20_high"])
say("**A stricter yardstick.** If the misfit of the 150 measured rates were independent random error, a rise of 3.84/150 = <<a:.1f>> % would "
    "be the 95 % limit. By our estimate that leaves <<b:.1f>> to <<c:.1f>> %, and it also excludes <<d:d>> of the 33 printed sets. So the "
    "measurements can tell the held sets from the best one if their errors are random. The rates of the two held sets differ from those of set 259 by <<e:.1f>> and <<f:.1f>> % "
    "(methanol, rms) and <<g:.1f>> and <<h:.1f>> % (water); the best set itself misses the runs by 12 % on average (p. 25852).",
    a=RANDOM, b=B["y2_low"], c=B["y2_high"], d=B["n_excluded"], e=B["d_60_M"], f=B["d_90_M"], g=B["d_60_W"], h=B["d_90_W"])
say("**How good is the estimate?** The 33 printed sets test it, since the article has all of them below about 20 %. The estimate gives at most "
    "<<a:.0f>> % for <<b:d>> of them and <<c:.0f>> to <<d:.0f>> % for the other three (483, 270, 474), which lie in other valleys. "
    "There it is too high, in the worst case by a factor of two or more.", a=B["est_good_max"], b=B["est_count"],
    c=SETS.rise[SETS.rise > 25].min(), d=B["est_worst"])
assert B["est_worst"] > 2 * 100 * (0.355 / 0.285 - 1)                # the printed 0.35 and 0.29 with their rounding
B["r90_60"], B["r90_90"] = (100 * M.sum_of_squares(s.methanol[:N90], s.water[:N90], BEST.methanol[:N90], BEST.water[:N90])
                             * 75 / N90 / M.SSR_PRIMARY for s in (REACTORS.solve(M.stored_energies(M.stored_row(PROFILE, "route", "industrial", v)))
                                                                  for v in (0.60, 0.90)))
say("Without the 18 conditions of feed 6 the same two sets have rises of <<a:.1f>> and <<b:.1f>> %, by our estimate. A second way of scoring, against Graaf's law, "
    "does not reject them either: <<c:.2f>> and <<d:.2f>> times the sum of squares of set 259.", a=B["r90_60"], b=B["r90_90"], c=B["l_60"], d=B["l_90"])
say("**At the test condition**, inside the range of the runs, the 33 sets give <<a:.0f>> to <<b:.0f>> %. Held at 35 % the misfit rises by "
    "<<c:.1f>> %, at 75 % by <<d:.1f>> %; the ends at 20 % are <<e:.1f>> and <<f:.1f>> %, all by our estimate.",
    a=B["c9_min"], b=B["c9_max"], c=B["c9_rise_35"], d=B["c9_rise_75"], e=B["yt_low"], f=B["yt_high"])
_r = BEST.route[:N90]
B["s_min"], B["s_max"] = 100 * _r.min(), 100 * _r.max()
say("The share always belongs to a condition: over the 90 conditions of feeds 1 to 5 set 259 alone runs from <<a:.0f>> to <<b:.0f>> %. "
    "(More than 100 % is possible: carbon that has passed through formate can also leave as CO.)", a=B["s_min"], b=B["s_max"])
TIMES["R3, 32 sets"] = time.time() - _t

# %% [markdown]
# #### Three numbers for one set
#
# The route share is not the CO2 used, and not the origin of the carbon.

# %%
print("industrial condition, %     route     net   label     test condition, %   route     net   label")
for lab, r in (("set 259", R259), ("route held at 60 %", held("route", "industrial", 0.60)),
               ("route held at 90 %", held("route", "industrial", 0.90))):
    print(f"{lab:24s} {r['route_ind']:8.1f}{r['net_ind']:8.1f}{r['label_ind']:8.1f}   "
          f"{'':20s} {r['route_test']:6.1f}{r['net_test']:8.1f}{r['label_test']:8.1f}")
_p = GRAAF6.pct_CH3OH_from_CO2
B["w_net_gap"] = B["t_259_route"] - B["t_259_net"]
say("The \"about 80%\" of the 2017 article is the route share (its printed fluxes give 0.038/0.05 = 76 %); its \"over 70% of the carbon "
    "flux\" fits the net or the label number, <<a:.0f>> and <<b:.0f>> % here. Counted by label, the share can be held at 40 % (rise "
    "<<c:.0f>> %) and at 95 % (rise <<d:.0f>> %), by our estimate.", a=B["t_259_net"], b=B["t_259_label"], c=B["c10_rise_40"], d=B["c10_rise_95"])
say("Graaf et al. read the split from the water of three runs, with the shift reaction taken as zero, and print <<a:d>>, <<b:d>> and <<c:d>> % from "
    "CO2 (their Table 6; page `C2.4` is about this). In this mechanism the shift runs, and water per methanol and route differ: at the "
    "test condition <<d:.0f>> against <<e:.0f>> % in set 259.", a=int(_p[0]), b=int(_p[1]), c=int(_p[2]), d=B["t_259_net_test"], e=B["t_259_test"])

# %% [markdown]
# #### One refit, live
#
# This cell shows how a held set is made. Start from set 259, hold the route share at 60 % and minimise the 216 plain differences in methanol and water with
# `scipy.optimize.least_squares`. The share enters as one more residual with a large weight. The derivatives are exact: they
# come from the same block Jacobian that solves the reactors.

# %%
_t = time.time()
REFIT = M.refit(MECH, E259, BOX, RUNS, M.INDUSTRIAL, 0.60)
B["c18_rise"], B["c18_share"] = 100 * REFIT.rise, 100 * REFIT.share
B["c18_outside"] = M.outside_box(M.as_vector(MECH, REFIT.energies), BOX)
REFIT_90 = M.refit(MECH, E259, BOX, RUNS, M.INDUSTRIAL, 0.90, max_nfev=100)
B["c18_rise_90"] = 100 * REFIT_90.rise
TIMES["refit"] = time.time() - _t
print(f"share held {B['c18_share']:.1f} %; rise by our estimate 11 to 12 % (here {B['c18_rise']:.2f} %, {REFIT.evaluations} evaluations); stored set {B['c6_rise_60']:.1f} %")
print(f"the same with 90 % held, one start, 100 evaluations: at least 5 points above the stored set (here {B['c18_rise_90']:.1f} %); stored set {B['c6_rise_90']:.1f} %")

# %% [markdown]
# One start can stop early: with 90 % held, this single search ends well above the stored set, which came from several starts. A
# rise found this way is an upper value.

# %% [markdown]
# ### R4. What a run with labelled CO2 measures

# %%
HIGH = HELD[(HELD.kind == "route") & (HELD["where"] == "industrial") & (HELD.held >= 0.85)]
B["c12_min"], B["c12_max"] = HIGH.label_ind.min(), HIGH.label_ind.max()
B["c12_short_min"], B["c12_short_max"], B["c12_short_259"] = HIGH.label_short.min(), HIGH.label_short.max(), R259["label_short"]
say("A run with labelled CO2 measures where the carbon comes from, which is another number: in the sets held at 85 to 110 % of the route "
    "the label stays at <<a:.1f>> to <<b:.1f>> %. Such tests exist (Chinchen et al., quoted above from the 2011 article). At short contact (test condition, 20 mol of "
    "feed per mol of sites and second) the label is <<c:.1f>> to <<d:.1f>> % in those sets, <<e:.0f>> % in set 259 and <<f:.0f>> % in the set held at 60 %.",
    a=B["c12_min"], b=B["c12_max"], c=B["c12_short_min"], d=B["c12_short_max"], e=B["c12_short_259"],
    f=held("route", "industrial", 0.60).label_short)

# %% [markdown]
# ## Validation
#
# - **Another program.** Every row of `check_values.csv` is met within its own tolerance (above). That program solves the same equations
#   by time integration from an empty surface and then in 40-digit arithmetic, so it checks solver and transcription. The rows of the
#   stored sets guard the storage only.
# - **The stored sets.** Their column `rise_percent` comes from a third program; the page must return it.
# - **Balances.** Carbon in equals carbon out, and the CO2 used equals the water plus the formic acid made. Both hold by construction
#   (identities), so they test the coding.
# - **Printed results** of both articles, in R1.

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
    ("c1_methanol", "value", V(1e-3)), ("c1_r25", "value", V(1e-3)),
    ("c1_control_gap", "bound", dict(max=0.03, basis=CH, note="4 printed degrees of rate control")),
    ("c2_methanol", "bound", dict(min=-0.2, max=0.2, basis=CH, note="ln ratio, run printed in the SI of 2017")),
    ("c2_water", "bound", dict(min=-0.2, max=0.2, basis=CH, note="the same, water")),
    ("c3_count", "exact", dict(margin=1.25 - B["c3_worst"], min_margin=1e-3, note="of 33 sets within 1.25 times the score of set 259")),
    ("c3_best", "value", V(1e-3)), ("c3_worst", "value", V(1e-3)),
    ("c3_floor", "bound", dict(max=20.0, basis=CH, note="kJ/mol, the two conditions on the barriers, 528 K")),
    ("c4_n5", "exact", dict(note="clusters at 5 kJ/mol; printed: eight")),
    ("c4_n10", "exact", dict(note="clusters at 10 kJ/mol; printed: five")),
    ("c4_n15", "exact", dict(note="clusters at 15 kJ/mol; printed: two")),
    ("c5_min", "value", V(1e-3)), ("c5_max", "value", V(1e-3)), ("c5_label_min", "value", V(1e-3)), ("c5_label_max", "value", V(1e-3)),
    ("c6_rise_60", "bound", dict(max=20.0, basis=CH, note="by our estimate, route held at 60 %; 20 % is the authors' limit")),
    ("c6_rise_90", "bound", dict(max=20.0, basis=CH, note="by our estimate, route held at 90 %")),
    ("c7_outside", "bound", dict(max=0.01, basis=CH, note="kJ/mol outside the range of the 33 sets")),
    ("c8_ratio", "bound", dict(min=2.2, max=2.6, basis=CH, note="printed 0.7/0.29 with its rounding")),
    ("c9_min", "value", V(1e-3)), ("c9_max", "value", V(1e-3)),
    ("c9_rise_35", "bound", dict(max=20.0, basis=CH, note="by our estimate, route held at 35 %, test condition")),
    ("c9_rise_75", "bound", dict(max=20.0, basis=CH, note="by our estimate, route held at 75 %, test condition")),
    ("c10_rise_40", "bound", dict(max=20.0, basis=CH, note="by our estimate, label held at 40 %")),
    ("c10_rise_45", "bound", dict(max=20.0, basis=CH, note="by our estimate, label held at 45 %")),
    ("c10_rise_90", "bound", dict(max=20.0, basis=CH, note="by our estimate, label held at 90 %")),
    ("c10_rise_95", "bound", dict(max=20.0, basis=CH, note="by our estimate, label held at 95 %")),
    ("c11_formate_min", "value", V(1e-2)), ("c11_formate_max", "value", V(1e-3)), ("c11_H_min", "value", V(1e-2)), ("c11_H_max", "value", V(1e-3)),
    ("c12_min", "value", V(1e-3)), ("c12_max", "value", V(1e-3)),
    ("c12_short_min", "value", V(1e-3)), ("c12_short_max", "value", V(1e-3)), ("c12_short_259", "value", V(1e-3)),
    ("c13_rms", "bound", dict(max=0.02, basis=CH, note="35 degrees of rate control of 2011")),
    ("c13_fig9", "bound", dict(max=0.02, basis=CH, note="coverages, DIGITISED Fig. 9a")),
    ("c14_checks", "bound", dict(max=1.0, basis="tolerance", note="largest deviation over the row's own tolerance")),
    ("c15_carbon", "bound", dict(max=1e-9, basis="identity", note="carbon balance")),
    ("c15_water", "bound", dict(max=1e-9, basis="identity", note="CO2 used = water + formic acid")),
    ("c16_gap", "bound", dict(max=0.1, basis=CH, note="points of the estimated rise, against rise_percent of the stored sets")),
    ("c17_restarts", "exact", dict(note="rungs of the flow that had to be tried again, set 259")),
    ("c17_jacobian", "bound", dict(max=1e-5, basis="tolerance", note="exact Jacobian against central differences")),
    ("c18_rise", "bound", dict(min=B["c6_rise_60"] - 1.0, max=B["c6_rise_60"] + 10.0, basis=CH, note="by our estimate, live refit, one start")),
    ("c18_rise_90", "bound", dict(min=B["c6_rise_90"] + 5.0, basis=CH, note="by our estimate, 90 % held, one start from set 259, 100 evaluations")),
    ("c18_share", "bound", dict(min=59.9, max=60.1, basis="tolerance", note="share held in the live refit")),
    ("r2_483_split", "value", V(1e-3)),
    ("est_count", "exact", dict(margin=(25 - B["est_good_max"]) / 25, min_margin=0.01, note="by our estimate, of the 33 sets with a rise below 25 %")),
    ("est_good_max", "value", V(1e-3)), ("est_worst", "value", V(1e-3)),
    ("n_excluded", "exact", dict(margin=float((SETS.rise - RANDOM).abs().min()), min_margin=0.1, note="by our estimate, of the 33 sets with a rise above 2.56 %")),
    ("y20_low", "value", V(1e-3)), ("y20_high", "value", V(1e-3)), ("y2_low", "value", V(1e-3)), ("y2_high", "value", V(1e-3)),
    ("yt_low", "value", V(1e-3)), ("yt_high", "value", V(1e-3)),
    ("r90_60", "value", V(1e-3)), ("r90_90", "value", V(1e-3)), ("s_min", "value", V(1e-3)), ("s_max", "value", V(1e-3)),
] + [(n, "value", V(1e-3)) for t in ("60", "90") for n in (f"t_{t}_route", f"t_{t}_net", f"t_{t}_label", f"l_{t}", f"d_{t}_M", f"d_{t}_W")] + [
    (n, "value", V(1e-3)) for n in ("t_259_route", "t_259_net", "t_259_label", "t_259_test", "t_259_net_test", "t_259_label_test")]
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(B[name]), **opt)
    else:
        getattr(claims, kind)(name, float(B[name]), **opt)

# %%
_t = time.time()


def of_set(r, tag):
    """Claims on a held set, taken from the reading ``r``."""
    return {f"c6_rise_{tag}": r.rise, f"l_{tag}": r.law, f"t_{tag}_route": r.route_ind, f"t_{tag}_net": r.net_ind,
            f"t_{tag}_label": r.label_ind, f"d_{tag}_M": r.dM, f"d_{tag}_W": r.dW}


def row_thermal():
    en = M.Energies(E259.binding, E259.barrier, "2017-thermal")
    _, rows, rms, _ = M.printed_primary(MECH, en, TABLES_12)
    p = {n: (a, b) for n, a, b in rows}
    s = REACTORS.solve(en)
    r = reading(s)
    return {"c1_rms": rms, "c1_methanol": p["methanol, 1/s"][0], "c1_r25": p["flux R25, 1/s"][0],
            "c1_control_gap": max(abs(a - b) for n, a, b in rows if n.startswith("rate control")),
            "t_259_route": r["route_ind"], "t_259_net": r["net_ind"], "t_259_label": r["label_ind"], "t_259_test": r["route_test"],
            "t_259_net_test": r["net_test"], "t_259_label_test": r["label_test"], "c12_short_259": r["label_short"],
            "s_min": 100 * s.route[:N90].min(), "s_max": 100 * s.route[:N90].max()}


def row_direct():
    sets, vectors, floor = solve_columns("barrier")
    s = REACTORS.solve(M.table_s2_energies(MECH, TABLE_S2, "set_483", reading="barrier"))
    return set_results(sets, vectors) | {"c3_floor": floor, "n_excluded": int((sets.rise > RANDOM).sum()),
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
            "c11_H_max": t.H.max()}


def row_60_added():
    r = held("route", "industrial", 0.60)
    return {"c12_min": min(B["c12_min"], r.label_ind), "c12_short_min": min(B["c12_short_min"], r.label_short)}


def row_two_only():
    t = HIGH[HIGH.held <= 0.90]
    return {"c12_max": t.label_ind.max(), "c12_short_max": t.label_short.max()}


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
    return {"y2_low": a, "y2_high": b, "n_excluded": int((SETS.rise > limit).sum())}


def row_refit():
    r = M.refit(MECH, E259, BOX, RUNS, M.INDUSTRIAL, 0.60, max_nfev=10)
    return {"c18_rise": 100 * r.rise}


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


def row_scaled_108():
    return {"r90_60": held("route", "industrial", 0.60).rise, "r90_90": held("route", "industrial", 0.90).rise}


def row_electronic():
    en = M.published_shifts(SHIFTS, "2011-electronic")
    return {"c13_rms": M.table6_rms(MECH, en, TABLE6)[0], "c13_fig9": fig9a_rms(en)}


ROWS = [
    ("set 259: barriers with zero-point and thermal terms", row_thermal),
    ("run printed in the SI: flow doubled", row_run),
    ("Table S2: barrier rows added to the DFT barriers directly", row_direct),
    ("route held at 55 % in place of 60 %", lambda: of_set(held("route", "industrial", 0.55), "60")),
    ("route held at 105 % in place of 90 %", lambda: of_set(held("route", "industrial", 1.05), "90")),
    ("range of the energies without set 483", lambda: {"c7_outside": M.outside_box(
        HELD_VECTORS, (VECTORS[SETS.index != 483].min(axis=0), VECTORS[SETS.index != 483].max(axis=0)))}),
    ("score on logarithms in place of plain differences", row_logs),
    ("test condition: held at 32.5 and 80 % in place of 35 and 75 %", lambda: {
        "c9_rise_35": held("route", "test", 0.325).rise, "c9_rise_75": held("route", "test", 0.80).rise}),
    ("label held at 100 % in place of the four other values", lambda: {
        f"c10_rise_{k}": held("label", "industrial", 1.0).rise for k in (40, 45, 90, 95)}),
    ("group A alone in place of the 33 sets", row_group_a),
    ("the set held at 60 % added to those held at 85 to 110 %", row_60_added),
    ("sets held at 85 and 90 % only", row_two_only),
    ("set of 2011: electronic barriers in its rule", row_electronic),
    ("change of the number of moles left out of the reactor", lambda: {
        "c14_checks": worst_check(M.check_quantities(*CHECK_ARGS, mole_change=False))}),
    ("by-products left out of the carbon balance", lambda: {"c15_carbon": carbon_balance(("CH2O", "HCOOH", "HCOOCH3"))}),
    ("formic acid left out of the CO2 balance", lambda: {"c15_water": water_identity(False)}),
    ("90 conditions in place of 108", row_90),
    ("108 conditions in place of 90", row_scaled_108),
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
# The numbers typed in the opening, tied to their claims
for text, name in (("71", "c5_min"), ("83", "c5_max"), ("57", "y20_low"), ("100", "y20_high"), ("66", "y2_low"), ("79", "y2_high"),
                   ("24", "n_excluded"), ("42", "c9_min"), ("67", "c9_max"), ("33", "yt_low"), ("76", "yt_high"), ("33", "c3_count"),
                   ("8.3", "c6_rise_90"), ("11", "c6_rise_60")):
    claims.says(text, name)

# %% [markdown]
# **What the page does not claim.** That the authors are wrong about the share, or that they said the data fix it. That the true share is
# known. That the held sets are physical. That no set exists outside the ranges found. That the measurements cannot tell the
# held sets from the best one. That many starts are useless: they found the very different surfaces of R2.

# %% [markdown]
# ## What pymrm adds
#
# Little. `newton` solves all reactors of a set in one call, with the failure of a step reported, and `checks.check_jacobian` tests the exact Jacobian.
# There is no grid and no operator; SciPy in a loop would do the same. The refit is SciPy's `least_squares`. The numbers for the other 32 solutions and the
# held shares are worked out on this page.

# %% [markdown]
# ## Reuse
#
# **1. Ask a fitted model how firmly the data fix the number you care about.** This works for any fitted model:
#
# 1. Take your best fit and the number you want (a share, a yield, a selectivity).
# 2. Hold that number at another value and fit all constants again; add it as one more residual with a large weight.
# 3. Write down how much the sum of squares rises. Repeat for a few values on both sides.
# 4. Set a limit on the rise before you look, and read off the range.
#
# You need the residuals. If the measurements are not printed, use the distance to the rates of the best fit, as here; that holds near the best fit only
# (for three of the 33 printed sets it is too high, in the worst case by a factor of two or more). Try several starts, because one may stop early. `refit(mech, start, box, runs, held, share)` does
# it for this mechanism.
#
# **2. Rates, shares and coverages of a set at your condition.** `shares_at(mech, energies, y_in, T, P, q)` returns them. It raises an error for a
# feed that is negative or does not add to 1, for a pressure or flow that is not positive and for a temperature outside 483 to 528 K. It
# warns outside the conditions of the runs.

# %%
_e = M.shares_at(MECH, E259, {"CO": 0.10, "CO2": 0.05, "H2": 0.85}, T=505.0, P=40.0, q=0.5)
print("set 259 at 505 K, 40 bar: " + ", ".join(f"{k} {_e[k]:.3g}" for k in ("methanol", "water", "route", "net_co2", "label")))

# %% [markdown]
# **Related pages:** `C2.4` (Graaf's rate law and the split read from water), `C2.5` (a rate law with the CO2 route only), `C2.21` (seven printed
# rate laws in one tube), `C2.18` (dimethyl ether from the same gas), `C1.1` (rate laws from surface steps).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

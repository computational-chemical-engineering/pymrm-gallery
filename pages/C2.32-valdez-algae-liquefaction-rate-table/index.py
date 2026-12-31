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
# title: "Hydrothermal liquefaction of microalgae (Valdez, Tocco and Savage 2014): read the rate table by component"
# description: "A lumped kinetic model that turns the protein, lipid and carbohydrate content of an alga into yields of biocrude, dissolved products, gas and solids: in which order the rows of its rate table give the yields that the paper calculates, how much that order changes the calculated biocrude, and until when the calculated biocrude still depends on the alga."
# categories: [sec:C, struct:S1, struct:S3, tier:T2, data:tier2]
# date: 2026-12-30
# ---
#
# # Hydrothermal liquefaction of microalgae (Valdez, Tocco and Savage 2014): read the rate table by component
#
# **Catalog ID:** `C2.32` · **Structures:** `S1`, `S3` · **Tier:** T2
#
# You know the protein, lipid and carbohydrate content of an alga and want its biocrude yield from liquefaction in hot
# water, with the rate constants of Valdez, Tocco and Savage (2014). **At 250 and 300 °C, take the first six numbers in a
# column of their Table 3, from top to bottom, as protein to dissolved products, protein to biocrude, lipid to dissolved
# products, lipid to biocrude, carbohydrate to dissolved products, carbohydrate to biocrude; and do not use the model to
# rank algae at 300 °C from 20 min on, or at 350 and 400 °C.** With the row labels as printed at most 3 % of the solids can
# be left after 20 min at 250 °C, while the paper calculates 18 %; in the order above the table gives every yield that the
# paper calculates at these two temperatures to within 2 wt%. The measured yields do not settle the order (the rms distance
# to the measured biocrude at 250 °C is 3.9 instead of 4.8 wt%), but it changes the result: for the lipid-rich alga of the
# paper the calculated biocrude after 20 min at 250 °C is 26 instead of 19 wt% of the dry alga. From 20 min on at 300 °C, and in all runs at 350 and 400 °C, the model gives the three algae of the paper the same
# biocrude per ash-free mass to within 3 wt%, while the measured yield of the lipid-rich alga is on average about 7 wt%
# higher than that of each of the two protein-rich ones.
#
# The calculation starts from what water and dichloromethane take out of your alga at room temperature; the paper gives no
# rule without it.
#
# *Biocrude* is the oily product, the part that an organic solvent takes up. *Dissolved* or *aqueous-phase products*
# are what stays in the water. *Ash-free* means without the mineral part of the alga. *Calculated by the paper* (or *drawn*)
# means the model yields that the paper shows in its Figs. 2 and 3. This page reads them, and all yields of *Nannochloropsis*,
# from the drawings (DIGITISED). The supplement of the 2013 paper, where its new data appear, and Valdez et al. (2012), where
# similar *Nannochloropsis* data were reported (p. 125), were not read.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.31.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.32-valdez-algae-liquefaction-rate-table"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_convflux_upwind, construct_div,
# construct_coefficient_matrix, checks.find_roots, checks.observed_orders. scipy: the matrix exponential.
import itertools
import warnings
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])


def table(header, rows):
    """Show rows as a Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    display(Markdown("\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])))


# %% [markdown]
# ## Background
#
# Wet algae need not be dried to make oil from them: heated under pressure in their own water, to 250 to 400 °C, they
# fall apart into biocrude, dissolved products, a little gas and remaining solids. How much biocrude comes out depends on
# time, temperature and on what the alga is made of. Valdez and Savage (2013) described this for one alga with a network
# of first-order reactions between lumps. The 2014 paper splits the solids into protein, lipid and carbohydrate, each
# with its own rate constants, so that the model can "be used for other microalgae, regardless of species or growth
# conditions, simply by knowing the protein, lipid, carbohydrate, and ash content in the alga feedstock" (p. 124).
#
# **What the paper finds, in its own terms.** One set of ten constants per temperature serves three algae:
# *Nannochloropsis* sp. and *Scenedesmus* sp. (protein-rich), and *C. protothecoides* (lipid-rich). The reduced
# chi-square (the mean squared misfit in units of the measuring uncertainty) is 1.5, "signifying that the model provides a good description of the experimental
# data" (p. 127). On the fit at 300 °C it writes (p. 126): "Thus, the modeling framework used herein appears to be capable of capturing differences in the HTL behavior of microalgae that arise due to differences in their biochemical content."
# It also writes (p. 127): "Fig. 3 verifies that the model does not show any systematic bias toward
# any particular species of microalga or any particular product fractions, as the values corresponding to each microalga
# and each product fraction appear to be randomly distributed on both sides of the diagonal line." It concludes (p. 127):
# "The values of the rate constants for conversion of lipids, protein, and carbohydrate suggest that algae that are richer
# in lipids or proteins will produce a higher biocrude yield than an alga that is carbohydrate-rich."
#
# **What a later review finds.** A review by the same group (Savage is an author of both) tested published models on a large set of measured
# biocrude yields. For algal biomass the models of Valdez and Savage (2013) and Valdez et al. (2014) "perform very well and move closer
# to being the best models"; the best lumped kinetic model for microalgae is there that of Hietala and Savage (2021)
# (Guirguis, Seshasayee, Motavaf and Savage 2024, RSC Sustainability 2, 736-756, doi 10.1039/d3su00458a, p. 749). This
# concerns the size of the biocrude yield over many studies, not the ranking of algae at 300 °C and above. Neither the article nor
# its supplement states in which order it read the rows of Table 3; the supplement prints neither the constants of 2014 nor a remark on their labels.
# The systems whose biocrude yields were predicted
# poorly, with more than 100 % relative error, are there "HTL of isolated carbohydrates alone, isolated proteins alone, biomass with high
# carbohydrate and low protein content, and biomass with high protein and low carbohydrate content" (p. 749). So the pure feeds below
# are extremes of the model, not predictions of real feeds.
#
# **A later paper of the group** (Sheehan and Savage 2017, Bioresource Technology 239, 144-150, doi 10.1016/j.biortech.2017.05.013) refits
# the same network to the data of 2014 and to those of Vo et al. (2016), with Arrhenius constants (p. 145). It does not mention the row
# labels of the 2014 table and does not say how it read them (main text read; the supplement was not). On 133 published biocrude yields
# it reports R² = 0.45 for its constants and 0.19 for those of 2014 (Table 4, p. 148).

# %% [markdown]
# ## The published model
#
# Six lumps, all first order, isothermal batch. $x_{1,p}, x_{1,l}, x_{1,c}$ are protein, lipid and carbohydrate still in
# the ash-free solids, $x_2$ the aqueous-phase products, $x_3$ biocrude, $x_4$ gas (wt% of the dry alga).
#
# $$\frac{dx_{1,i}}{dt} = -(k_{1,i} + k_{2,i})\,x_{1,i}, \quad i = p, l, c \qquad \text{(Eqs. 1-3)}$$
#
# $$\frac{dx_2}{dt} = -(k_4 + k_5)\,x_2 + \sum_i k_{1,i}\,x_{1,i} + k_3\,x_3 \qquad \text{(Eq. 4)}$$
#
# $$\frac{dx_3}{dt} = -(k_3 + k_6)\,x_3 + \sum_i k_{2,i}\,x_{1,i} + k_4\,x_2 \qquad \text{(Eq. 5)}$$
#
# $$\frac{dx_4}{dt} = k_5\,x_2 + k_6\,x_3 \quad \text{(Eq. 6)}, \qquad x_1 = x_{1,p} + x_{1,l} + x_{1,c} \quad \text{(Eq. 7)}$$
#
# Path 1 makes dissolved products from the solids, path 2 biocrude; 3 and 4 exchange biocrude and dissolved products; 5
# and 6 make gas. The sum of all lumps is constant by construction of Eqs. 1 to 6. In the code the state is one vector of
# six entries and `network` is the matrix $M$ of $dx/dt = M x$.

# %% [markdown]
# ## Parameters and assumptions
#
# - **Constants**: Table 3 (p. 127), one column per temperature. The page reads its first six rows in two ways and calls
#   them by two names. **The printed labels** take the rows as labelled: protein, lipid and carbohydrate to aqueous-phase
#   products (AP), then protein, lipid and carbohydrate to biocrude. **The component order** takes the same six numbers as
#   protein to AP, protein to biocrude, lipid to AP, lipid to biocrude, carbohydrate to AP, carbohydrate to biocrude.
#   The entries at the limit of 0.35 1/min that the authors set (p. 126) are counted under The data.
# - **Composition**: Table 1 (p. 125), carbohydrate by difference. Fractions refer to the ash-free alga (p. 126).
# - **Start**: the extraction at ambient conditions (first row of Table 2), in which some of the alga already counts as biocrude or
#   dissolved. The markers of Fig. 2 start there; where its calculated curves start is given under The data. For *Nannochloropsis* the start is read from Fig. 7 of the 2013 paper; it differs per temperature (printed under The data).
# - **Time**: the time of the batch, heat-up included. In the 2013 paper of the group the heat-up took less than 3 min (p. 417), so the
#   12 min used in sections 3 and 5 and in Reuse contain a few minutes below the set temperature; the model is isothermal from time 0.
# - **Runs**: batch mini-reactors with 15 wt% alga in water; biocrude is the part soluble in dichloromethane (p. 124). The start of the
#   calculation needs the same solvent.
# - **CHOSEN by the page**: gas marked "not measurable" counts as 0; feeds of pure protein, lipid and
#   carbohydrate, all of it solids at the start; the tube with axial mixing; every threshold in the checks. The thresholds
#   were chosen with the results already known, so passing them is no blind test.
# - **3.1 wt%** is used as the size of a difference that a single run cannot show: it is the standard deviation that the paper takes
#   where it measured none (p. 127). The deviations printed for biocrude at 350 °C are 1 to 10 wt%.

# %% [markdown]
# ## The data

# %%
tab1 = load_data("valdez2014-table1-composition.csv", page=PAGE)
tab2 = load_data("valdez2014-table2-yields.csv", page=PAGE)
tab3 = load_data("valdez2014-table3-rate-constants.csv", page=PAGE, dtype=str)
fig2 = load_data("valdez2014-fig2-curves.csv", page=PAGE)
fig3 = load_data("valdez2014-fig3-parity.csv", page=PAGE)
fig7 = load_data("valdez2013-fig7-nannochloropsis.csv", page=PAGE)
tab17 = load_data("sheehan2017-table2.csv", page=PAGE)


def half_unit(text):
    """Half a unit of the last printed digit of a number given as text."""
    return 0.5 * 10.0 ** -len(text.partition(".")[2])


comp = {r.alga: (r.protein_wt_pct, r.lipid_wt_pct, r.carbohydrate_wt_pct, r.ash_wt_pct) for r in tab1.itertuples()}
K = {T: tab3[f"k_{T}"].astype(float).to_numpy() for T in M.TEMPERATURES}
HALF = {T: tab3[f"k_{T}"].map(half_unit).to_numpy() for T in M.TEMPERATURES}

drawn, measured, sd, start = {}, {}, {}, {}
for T, a in itertools.product(M.TEMPERATURES, M.ALGAE):
    f = fig3[(fig3.T_C == T) & (fig3.alga == a)].set_index(["t_min", "product"])
    idx = [(t, p) for t in M.TIMES[T] for p in M.PRODUCTS]
    drawn[T, a] = f.model_wt_pct.loc[idx].to_numpy().reshape(4, 4)
    if a == M.NAN:      # read from figures: Fig. 3 for the runs, Fig. 7 of the 2013 paper for the start
        measured[T, a] = f.measured_wt_pct.loc[idx].to_numpy().reshape(4, 4)
        s = fig7[(fig7.T_C == T) & (fig7.t_min == 0)].set_index("product").yield_wt_pct
        start[a, T] = (s["solids"], s["aqueous"], s["light biocrude"] + s["heavy biocrude"])
    else:               # Table 2; solids less ash, a negative difference set to 0 (p. 126); no gas measured: 0
        g = tab2[(tab2.T_C == T) & (tab2.alga == a)].set_index(["t_min", "product"])
        y = g.yield_wt_pct.loc[idx].fillna(0.0).to_numpy().reshape(4, 4).copy()
        y[:, 0] = np.maximum(y[:, 0] - comp[a][3], 0.0)
        measured[T, a], sd[T, a] = y, g.sd_wt_pct.loc[idx].to_numpy().reshape(4, 4)
        s = tab2[tab2.T_C.isna() & (tab2.alga == a)].set_index("product").yield_wt_pct
        start[a, T] = (s["solids"] - comp[a][3], s["aqueous"], s["biocrude"])
curves = {k: (g.t_min.to_numpy(), g.yield_wt_pct.to_numpy()) for k, g in fig2.groupby(["alga", "product"])}
DATA = M.Data(K, HALF, comp, start, measured, sd, drawn, curves, {r.constant: (r.log10_A_per_min, r.Ea_kJ_per_mol) for r in tab17.itertuples()})
STUDY = M.Study(DATA)
REFIT = STUDY.refit()      # the Arrhenius constants of Sheehan and Savage (2017) in place of Table 3

for name in ("valdez2014-table3-rate-constants.csv", "valdez2014-fig3-parity.csv", "valdez2013-fig7-nannochloropsis.csv", "sheehan2017-table2.csv"):
    print(cite_data(load_meta(name, page=PAGE)))
n_cut = int((fig3.colour.isna()).sum())
print(f"Fig. 3: {len(fig3)} rows, {len(fig3) - n_cut} markers read, {n_cut} solids cut off at the origin and set to 0")
cols = fig3.dropna(subset=["colour"]).groupby(["T_C", "alga"]).colour.first()
red = {(250, a) for a in M.ALGAE} | {(300, M.NAN)}
blue = {(350, M.SCE)} | {(400, a) for a in M.ALGAE}
green = set(itertools.product(M.TEMPERATURES, M.ALGAE)) - red - blue
assert all({k for k, v in cols.items() if v == c} == s for c, s in (("red", red), ("blue", blue), ("green", green))), "the colours of Fig. 3 differ from the text below"
at_limit = [(i, T) for i, r in enumerate(tab3.itertuples()) for T in M.TEMPERATURES if float(getattr(r, f"k_{T}")) == 0.35]
nan_solids = [start[M.NAN, T][0] for T in M.TEMPERATURES]
assert all(curves[a, "solids"][0][0] == 0 for a in M.ALGAE)
c0 = {a: curves[a, "solids"][1][0] for a in M.ALGAE}      # first point of each calculated solids curve of Fig. 2, at 0 min
display(Markdown(
    "The authors kept every constant between 0 and 0.35 1/min, \"to accommodate the fastest paths observed experimentally and to avoid excessive computational time\" (p. 126). "
    f"{len(at_limit)} of the {len(tab3) * len(M.TEMPERATURES)} entries of Table 3 stand at 0.35, {sum(i < 6 and T >= 300 for i, T in at_limit)} of them at 300 °C or more in the first six rows, so at these entries the fit stands at its limit. "
    f"The start of *Nannochloropsis* differs per temperature: ash-free solids {min(nan_solids):.0f} to {max(nan_solids):.0f} wt%. "
    f"The markers of Fig. 2 start at the solids of Table 2 without the ash of Table 1; its calculated solids curves start at {c0[M.CPR]:.1f} wt% for *C. protothecoides* and {c0[M.SCE]:.1f} for *Scenedesmus* (DIGITISED), "
    f"against {start[M.CPR, 300][0]:.0f} and {start[M.SCE, 300][0]:.0f} from Tables 1 and 2."))

# %% [markdown]
# Tables 1 to 3 of the 2014 paper and Table 2 of the 2017 paper are transcribed as printed. **Figs. 2 and 3 of the 2014 paper and Fig. 7 of the 2013 paper are DIGITISED**
# from the vector drawings in the PDFs, to about 0.05 wt%. Fig. 3 plots the measured yield of each run (ordinate) against the
# calculated one (abscissa), without saying which marker is which run. The order in which the markers are drawn tells it
# (temperature, then alga, then time); the measured values of Table 2, and for *Nannochloropsis* those of Fig. 7 of the 2013 paper, check it below. The caption gives one colour per
# alga, but the drawing does not follow it: red are all runs at 250 °C and *Nannochloropsis* at 300 °C, blue are *Scenedesmus* at
# 350 °C and all runs at 400 °C, green the rest (checked above against the colour of each marker). So the alga is taken from the
# sequence and not from the colour, and the colours alone cannot show whether there is a bias toward one alga.
#
# Table 3 as printed, with the component order in the last column:

# %%
READ_AS = {0: "protein to AP", 1: "protein to biocrude", 2: "lipid to AP", 3: "lipid to biocrude",
           4: "carbohydrate to AP", 5: "carbohydrate to biocrude"}
table(["path", "reaction (printed)", "250 °C", "300 °C", "350 °C", "400 °C", "read here as (component order)"],
      [(r.path, r.reaction, r.k_250, r.k_300, r.k_350, r.k_400, READ_AS.get(i, "as printed")) for i, r in enumerate(tab3.itertuples())])
display(Markdown("Rate constants in 1/min; AP = aqueous-phase products."))
gap = max(np.abs(fig3[(fig3.T_C == T) & (fig3.alga == a)].measured_wt_pct.to_numpy()
                 - measured[T, a].ravel()).max() for T in M.TEMPERATURES for a in (M.CPR, M.SCE))
print(f"measured yields of Fig. 3 against Table 2 (two algae, 128 rows): largest difference {gap:.2f} wt%")
fig7_sum = fig7.assign(product=fig7["product"].replace({"light biocrude": "biocrude", "heavy biocrude": "biocrude"})).groupby(["T_C", "t_min", "product"]).yield_wt_pct.sum()
nan3 = fig3[fig3.alga == M.NAN]
gap7 = max(abs(r.measured_wt_pct - fig7_sum[r.T_C, r.t_min, r.product]) for r in nan3.itertuples())
print(f"measured yields of Fig. 3 against Fig. 7 of the 2013 paper (Nannochloropsis, {len(nan3)} rows): largest difference {gap7:.2f} wt%")

# %% [markdown]
# ## PyMRM implementation
#
# The batch is six linear equations and needs no grid: `batch` applies the matrix exponential of scipy. A continuous unit
# does. The page's own steady tube has the same kinetics, flow and axial dispersion (mixing along the flow); its Peclet
# number, velocity times length over dispersion coefficient, is large for plug flow and small for a well-mixed vessel:
#
# $$0 = -\frac{dx}{dz} + \frac{1}{\mathrm{Pe}}\frac{d^2x}{dz^2} + \tau M x, \qquad
# x - \frac{1}{\mathrm{Pe}}\frac{dx}{dz} = x_\mathrm{in}\ (z = 0), \qquad \frac{dx}{dz} = 0\ (z = 1)$$
#
# with $z$ the position over the length and $\tau$ the mean time. `Tube` holds all six lumps in one array of shape
# `(n, 6)`: `construct_grad`, `construct_convflux_upwind` and `construct_div` carry the transport and
# `construct_coefficient_matrix` the full 6 by 6 coupling in each cell. The problem is linear, so the operators are
# assembled once and one sparse factorisation serves every feed.
#
# Before the first result, the page's functions meet check values that were computed by another route (exponentials and a
# 2 by 2 eigenproblem written out by hand, no matrix exponential and no code of this page).

# %%
def check_values():
    """The page's value for every row of data/check_values.csv."""
    s, cv, tag = STUDY, {}, {"component": "component", "printed": "labelled"}
    short = {M.CPR: "cp", M.SCE: "sc"}
    for role, name in tag.items():
        y = M.batch(s.m(300, role), s.x0(M.CPR, 300), [20.0])[0]
        cv |= {f"test_{name}_{p}": v for p, v in zip(M.PRODUCTS, y)}
        cv |= {f"bc250_20_{q}_{name}": M.batch(s.m(250, role), s.x0(a, 250), [20.0])[0, M.BC] for a, q in short.items()}
        for T in (250, 300):
            e = s.misses(T, role)
            cv |= {f"fig3_max_miss_{T}_{name}": np.abs(e).max(), f"fig3_rms_{T}_{name}": np.sqrt((e**2).mean())}
        cv |= {f"fade_{T}_{name}_min": s.fade(T, role) for T in (300, 350, 400)}
    for T in M.TEMPERATURES:
        cv |= {f"pure_{T}_20_{c}": v for c, v in zip(("protein", "lipid", "carbohydrate"), M.pure_biocrude(s.m(T), 20.0))}
    cv |= {f"cp_minus_sc_extreme_{T}": s.difference_extreme(T) for T in (250, 300, 350)}
    cv |= {n: s.pair(M.CPR, M.SCE, w, basis="dry").mean() for n, w in (
        ("pairs_mean_difference", "measured"), ("pairs_model_mean_difference", "calculated"), ("pairs_drawn_mean_difference", "drawn"))}
    cv |= {f"fig3_sum_400_cp_{t}": drawn[400, M.CPR][M.TIMES[400].index(t)].sum() for t in (10, 40)}
    cv["v14_nan_400_1min"] = M.batch(s.m(400), s.x0(M.NAN, 400), [1.0])[0, M.BC]
    x = {a: np.r_[100 * M.fractions(comp[a]), 0, 0, 0] for a in short}
    out = {(a, Pe): M.tube_exact(s.m(350), 10.0, Pe, x[a])[4] for a in short for Pe in (np.inf, 100.0, 10.0, 1.0, 0.0)}
    names = {100.0: "Pe100", 10.0: "Pe10", 1.0: "Pe1", np.inf: "plug", 0.0: "mixed"}
    cv |= {f"tube_350_10min_{n}_sc": out[M.SCE, Pe] for Pe, n in names.items()}
    cv["tube_350_10min_Pe1_cp_minus_sc"] = out[M.CPR, 1.0] - out[M.SCE, 1.0]
    return cv


CHECK = assert_check_values(check_values(), page=PAGE)
D = STUDY.numbers()          # every number behind a claim, in one place

# %% [markdown]
# ## Results
#
# ### 1. In which order the rows give the yields that the paper calculates
#
# **A bound that needs no fit.** By Eqs. 1 to 3 the solids are a mixture of three parts that each decay on their own, and a
# mixture cannot disappear more slowly than its slowest part. So the share of solids left after a time $t$ is at most
# $\exp(-t \min_i (k_{1,i} + k_{2,i}))$, for any composition, any start and whatever Eqs. 4 to 6 say.

# %%
rows = []
for T, t in ((250, 20), (300, 10)):
    share = STUDY.left(T)
    rows.append((f"{T} °C, {t} min", f"{100 * STUDY.bound(T, t):.1f} %", f"{100 * STUDY.bound(T, t, 'component'):.0f} %",
                 *(f"{100 * v:.1f} %" for v in share)))
table(["solids left, share of the start", "at most, printed labels", "at most, component order"]
      + [f"calculated by the paper, {a}" for a in M.ALGAE], rows)

RATE, SHARE = STUDY.slow_part()
table(["slow part of the solids that the paper calculates, 250 °C, 60 to 90 min", *M.ALGAE],
      [("rate, 1/min", *(f"{v:.4f}" for v in RATE)), ("share of the solids at the start", *(f"{v:.3f}" for v in SHARE)),
       *((f"{n} in the ash-free alga (Table 1)", *(f"{M.fractions(comp[a])[i]:.2f}" for a in M.ALGAE))
         for i, n in enumerate(("protein", "lipid", "carbohydrate")))])
display(Markdown(f"The printed constants are rounded: with each of the first eight moved by plus or minus half a unit of its last digit, the worst of the 256 combinations leaves at most "
                 f"{100 * D['bound_250_round']:.1f} % at 250 °C and 20 min and {100 * D['bound_300_round']:.1f} % at 300 °C and 10 min."))

# %%
BLUE, ORANGE, MARK = "#1f5fa8", "#d9730d", {M.NAN: "o", M.CPR: "s", M.SCE: "^"}
fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.0), sharey=True)
for ax, T in zip(axes, (250, 300)):
    tt = np.linspace(0, M.TIMES[T][-1], 241)
    meas_left = STUDY.left_measured(T)
    for i, a in enumerate(M.ALGAE):
        s0 = start[a, T][0]
        for role, c in (("component", BLUE), ("printed", ORANGE)):
            y = M.batch(STUDY.m(T, role), STUDY.x0(a, T), tt)[:, 0]
            ax.semilogy(tt, 100 * y / s0, color=c, lw=1.0, label={"component": "calculated here, component order", "printed": "calculated here, printed labels"}[role] if i == 0 else None)
        if T == 300:
            tc, yc = curves[a, "solids"]
            ax.semilogy(tc[yc > 0], 100 * yc[yc > 0] / s0, "k--", lw=1.0, label="calculated by the paper, curves of Fig. 2" if i == 0 else None)
        ax.semilogy(M.TIMES[T], 100 * drawn[T, a][:, 0] / s0, MARK[a], color="k", mfc="none", ms=8, mew=1.1, label=f"calculated by the paper (Fig. 3), {a}")
        pos = meas_left[i] > 0
        ax.semilogy(np.array(M.TIMES[T])[pos], 100 * meas_left[i][pos], MARK[a], color="0.55", ms=4.5, zorder=5, label=f"measured, {a}")
    ax.semilogy(tt, [100 * STUDY.bound(T, t) for t in tt], color=ORANGE, lw=3, alpha=0.45, label="most that the printed labels can leave")
    ax.set(title=f"{T} °C", xlabel="time, min", ylim=(0.02, 130), xlim=(0, tt[-1] * 1.02))
axes[0].set_ylabel("solids left, % of the start")
handles = {}
for ax in axes:
    for h, lab in zip(*ax.get_legend_handles_labels()):
        handles.setdefault(lab, h)
fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, fontsize=7.5)
fig.suptitle("Solids left: calculated by the paper (open) and measured (grey), and the most the printed labels can leave", fontsize=10)
fig.tight_layout(rect=(0, 0.16, 1, 1))
plt.show()
mshare = {T: STUDY.left_measured(T) for T in (250, 300)}
display(Markdown(
    f"The {100 * D['left_250']:.0f} % is what the paper calculates (mean of the three algae). Measured (Table 2 without ash; Fig. 3 for *Nannochloropsis*), "
    f"{100 * mshare[250][0, 0]:.0f}, {100 * mshare[250][1, 0]:.0f} and {100 * mshare[250][2, 0]:.0f} % of the starting solids are left after 20 min at 250 °C for *Nannochloropsis*, *C. protothecoides* and *Scenedesmus*, "
    f"and {100 * mshare[250][0, 1]:.0f}, {100 * mshare[250][1, 1]:.0f} and {100 * mshare[250][2, 1]:.0f} % after 30 min. Of the three measured shares at 20 min, {int((mshare[250][:, 0] <= STUDY.bound(250, 20)).sum())} "
    f"lie below the bound of the printed labels ({100 * STUDY.bound(250, 20):.1f} %), so the measured solids do not decide the order either."))

# %% [markdown]
# The solids that the paper calculates (DIGITISED) lie above the bound of the printed labels for all three algae. The late decay
# shows why: at 250 °C it has the rate 0.031 1/min, and it carries one third of the solids in each alga. Only
# carbohydrate has nearly the same share in all three. Table 3 prints 0.031 in the row "Lipid to Biocrude" and 0.25 in the row
# "Carb to AP". A later paper of the same group agrees with a slow carbohydrate: Hietala, Faeth and Savage (2016, p. 107) write that "carbohydrate
# conversion has been demonstrated to be slower than the conversion of proteins and lipids (Biller and Ross, 2011; Teri
# et al., 2014)" (those two papers were not read for this page).

# %%
LEAVE = {T: [(REFIT.leave_rate(T, i), STUDY.leave_rate(T, i), STUDY.leave_rate(T, i, "printed")) for i in range(3)] for T in M.TEMPERATURES}
prot = [LEAVE[T][0][0] / v for T in (250, 300, 350) for v in LEAVE[T][0][1:]]
assert all(LEAVE[T][1][0] < min(LEAVE[T][1][1:]) for T in (250, 300)) and LEAVE[350][1][0] > max(LEAVE[350][1][1:]), "lipid of the refit is not below both orders at 250 and 300 °C and above at 350 °C"
prot400 = [LEAVE[400][0][0] / v for v in LEAVE[400][0][1:]]
assert f"{LEAVE[400][2][1]:.2f}" == f"{LEAVE[400][2][2]:.2f}"
display(Markdown(
    f"In the refit of 2017 carbohydrate leaves the solids at {LEAVE[250][2][0]:.3f}, {LEAVE[300][2][0]:.3f} and {LEAVE[350][2][0]:.2f} 1/min at 250, 300 and 350 °C (computed from its Table 2), against "
    f"{LEAVE[250][2][1]:.3f}, {LEAVE[300][2][1]:.2f} and {LEAVE[350][2][1]:.2f} in the component order and {LEAVE[250][2][2]:.2f}, {LEAVE[300][2][2]:.2f} and {LEAVE[350][2][2]:.2f} with the printed labels. "
    f"Here the refit is close to the component order, but that is no independent proof: part of the data is the same and one author is common. Its protein constants are {min(prot):.0f} to {max(prot):.0f} times larger at 250 to 350 °C ({min(prot400):.0f} to {max(prot400):.0f} times at 400 °C) "
    f"than in either order, and lipid does not decide (below both orders at 250 and 300 °C, above at 350 °C). At 400 °C ({LEAVE[400][2][0]:.2f} against {LEAVE[400][2][1]:.2f} in both orders) nothing can be told."))

# %% [markdown]
# **The rest of the order.** Six rows can be ordered in 720 ways. Each one is scored on the 96 yields that Fig. 3 draws at
# 250 and 300 °C, with the composition of Table 1 and nothing fitted.

# %%
RANK = STUDY.ranking()
PRINTED = M.Study(DATA, M.Config(component="printed")).ranking()
SWAP = M.Study(DATA, M.Config(component="component, k2p and k2l exchanged"))
rows = []
for name, s in (("component order", STUDY), ("printed labels", M.Study(DATA, M.Config(component="printed"))),
                ("next best: component order with k2p and k2l exchanged", SWAP)):
    r = s.ranking()
    for T in (250, 300):
        rows.append((name, T, *(f"{v:.1f}" for v in np.abs(s.misses(T)).max((0, 1))), f"{r['own']:.2f}", f"{r['rank']} of {r['different']}"))
table(["order", "T, °C", *(f"largest miss, {p}" for p in M.PRODUCTS), "rms, both T", "rank"], rows)
ONE = {T: M.Study(DATA, M.Config(rank_T=(T,))).ranking() for T in M.TEMPERATURES}
ties = {T: 720 // ONE[T]["different"] for T in ONE}
fig2_printed = M.Study(DATA, M.Config(component="printed")).numbers(["k2_miss_fig2"])["k2_miss_fig2"]
assert ONE[250]["rank"] == ONE[300]["rank"] == 1
RC = STUDY.rival_comp()
assert abs(STUDY.cfg.rival_carb - M.fractions(comp[M.NAN])[2]) < 0.005
rs = {a: STUDY.x0(a, 250, RC[a])[:3].sum() for a in M.ALGAE}
display(Markdown(
    f"Misses in wt% of the dry alga. The component order comes first; the next one is {D['k3_next']:.2f} times as far away. "
    f"At 300 °C alone {ties[300]} orders give the same columns and tie, because the second and third row are both 0.35 there; 250 °C separates them. "
    f"The curves of Fig. 2, which the ranking does not use, give the same answer: largest miss {D['k2_miss_fig2']:.1f} wt% in the component order "
    f"and {fig2_printed:.1f} with the printed labels. "
    f"With one carbohydrate fraction for all three algae, {STUDY.cfg.rival_carb:.2f} (that of *Nannochloropsis* in Table 1) and the protein and lipid fractions of Table 1, the solids start at {rs[M.CPR]:.1f} and {rs[M.SCE]:.1f} wt% "
    f"for *C. protothecoides* and *Scenedesmus*, where the curves of Fig. 2 start at {c0[M.CPR]:.1f} and {c0[M.SCE]:.1f} (DIGITISED); the largest miss at 250 and 300 °C is then {D['rival_miss']:.2f} wt% and the order found is the same (rank {D['rival_rank']:.0f}); "
    f"whether the paper calculated so is not established.\n\n"
    f"Alone, 250 °C and 300 °C each put the component order first as well (300 °C: {ONE[300]['different']} different columns). "
    f"**At 350 and 400 °C the yields that the paper calculates do not tell the order.** Alone, 350 °C puts the component order at rank {ONE[350]['rank']} of {ONE[350]['different']} different columns "
    f"and 400 °C at rank {ONE[400]['rank']} of {ONE[400]['different']}, with rms values that differ from the best by at most {max(ONE[T]['own'] - ONE[T]['rms'][0] for T in (350, 400)):.3f} wt%. "
    f"For pure protein, lipid or carbohydrate the two readings give the same biocrude at 350 and 400 °C from 10 min on to within {D['order_diff_hot']:.2f} wt%. "
    f"With Table 1 fractions and nothing fitted, Eq. 5 as printed misses them by up to "
    f"{D['eq5_miss_400']:.1f} wt% at 400 °C ({STUDY.eq5_miss(350, 'printed'):.1f} at 350 °C); with the carbohydrate constant of path 2 acting on the dissolved products "
    f"the largest miss over all four temperatures is {D['k11_all']:.1f} wt% ({D['k11_aqueous']:.1f} at 350 and 400 °C). How they were calculated is not established. "
    f"The page uses Eq. 5 as printed; section 3 also gives the results with the other form."))

# %% [markdown]
# The text on p. 126 follows the printed labels: "At 350 and 400 °C, however, the rate constants for biocrude production
# from lipids exceed those for biocrude production from protein." If the order found at 250 and 300 °C also holds there,
# which the yields that the paper calculates cannot show, protein has the larger constant (0.35 against 0.28 and 0.32). Other statements of the
# paper hold in both orders: at 250 °C the largest constant for biocrude is that of protein, and carbohydrate goes to
# dissolved products orders of magnitude faster than to biocrude.
#
# ### 2. What the order means for the biocrude yield
#
# Measured biocrude is from Table 2, for *Nannochloropsis* from Fig. 3 (DIGITISED).

# %%
rows = []
for T in (250, 300):
    a_, b_, m_ = STUDY.calc(T), STUDY.calc(T, "printed"), STUDY.measured(T)
    for i, a in enumerate(M.ALGAE):
        for j, t in enumerate(M.TIMES[T]):
            rows.append((T, a, t, f"{m_[i, j, 2]:.0f}", f"{b_[i, j, 2]:.1f}", f"{a_[i, j, 2]:.1f}", f"{drawn[T, a][j, 2]:.1f}"))
table(["T, °C", "alga", "t, min", "measured", "printed labels", "component order", "calculated by the paper"], rows)
table(["T, °C", "rms to measured biocrude, printed labels", "component order", "mean measured biocrude"],
      [(T, f"{STUDY.rms_measured(T, 'printed'):.2f}", f"{STUDY.rms_measured(T):.2f}", f"{STUDY.measured(T)[:, :, 2].mean():.1f}") for T in M.TEMPERATURES])
far = {r: np.abs(STUDY.calc(250, r) - STUDY.measured(250))[1, :, 2] for r in ("component", "printed")}
sq = {(r, al): STUDY.squares(250, r, al) for r in ("component", "printed") for al in ((1, 2), (0, 1, 2))}
dd = (STUDY.calc(250) - STUDY.calc(250, "printed"))[:, :, 2]
display(Markdown(
    f"All in wt% of the dry alga. The rms distance to the measured biocrude changes by at most {D['k5_max']:.1f} wt% between the two orders (at 250 and 300 °C: {D['rms_250_component']:.1f} and {D['rms_300_component']:.1f} in the component order, "
    f"{D['rms_250_printed']:.1f} and {D['rms_300_printed']:.1f} with the printed labels). The calculated values themselves move more: by {np.sqrt((dd**2).mean()):.1f} wt% (rms) at 250 °C, "
    f"and by {np.sqrt((dd[1]**2).mean()):.1f} wt% for *C. protothecoides* there, in both directions from the measurement: the distance to the measured value goes "
    f"from {far['printed'][0]:.1f} to {far['component'][0]:.1f} wt% at 20 min, and from {far['printed'][2]:.1f} to {far['component'][2]:.1f} at 60 min. The measured yields do not settle the order: over all four products at 250 °C, "
    f"on the eight runs of Table 2 the printed labels are a little **closer** to the measurement (sum of squares {sq['printed', (1, 2)]:.0f} against {sq['component', (1, 2)]:.0f} wt%²); "
    f"with *Nannochloropsis* the component order is closer ({sq['component', (0, 1, 2)]:.0f} against {sq['printed', (0, 1, 2)]:.0f})."))

# %% [markdown]
# ### 3. Until when the biocrude depends on the alga
#
# Take the extreme algae: pure protein, pure lipid, pure carbohydrate, all of it solids at the start. The spread is the
# largest minus the smallest calculated biocrude of the three. Two real algae with the same start always differ by less.

# %%
fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True)
for ax, T in zip(axes, M.TEMPERATURES):
    tt = np.linspace(0.2, M.TIMES[T][-1], 260)
    for role, c, ls, lab in (("component", BLUE, "-", "component order"), ("printed", ORANGE, "--", "printed labels")):
        ax.semilogy(tt, [M.spread(STUDY.m(T, role), t) for t in tt], c=c, ls=ls, label=lab)
    ax.axhline(M.SIGMA, color="k", lw=1, ls=":", label="3.1 wt%")
    ax.set(title=f"{T} °C", xlabel="time, min", ylim=(0.05, 100))
axes[0].set_ylabel("spread of biocrude, wt%")
axes[0].legend(fontsize=8, loc="lower left")
fig.suptitle(f"Spread of the biocrude of pure protein, lipid and carbohydrate: below 3.1 wt% from {D['k6_latest']:.0f} min on at 350 and 400 °C")
fig.tight_layout()
plt.show()

rows = []
for T in (300, 350, 400):
    rows.append((T, *(f"{STUDY.fade(T, r, e):.1f}" for r in ("component", "printed") for e in ("printed", "aqueous")),
                 f"{STUDY.fade(T, level=2.0):.1f}", f"{STUDY.fade(T, level=5.3):.1f}"))
table(["last time (min) with a spread above", "3.1 wt%, component order", "the same, other Eq. 5", "3.1 wt%, printed labels", "the same, other Eq. 5",
       "2 wt%, component order", "5.3 wt%, component order"], rows)
p12 = {T: M.pure_biocrude(STUDY.m(T), 12.0) for T in M.TEMPERATURES}
table(["biocrude after 12 min, wt% of the ash-free mass (component order)", "protein", "lipid", "carbohydrate"],
      [(f"{T} °C", *(f"{v:.1f}" for v in p12[T])) for T in M.TEMPERATURES])
display(Markdown(
    f"\"Other Eq. 5\" has the carbohydrate constant of path 2 on the aqueous-phase products. From 12 to 90 min at 350 and 400 °C the spread is at most {D['spread_12']:.2f} wt%, over both orders and both forms of Eq. 5. "
    f"This half of the message does not depend on the order. The time at 300 °C does. At 250 °C the spread is still {M.spread(STUDY.m(250), 90.0):.0f} wt% after 90 min "
    f"({M.spread(STUDY.m(250, 'printed'), 90.0):.0f} with the printed labels). The line of 3.1 wt% is CHOSEN; 5.3 wt% is the mean printed deviation of biocrude at 350 °C, and with a stricter 2 wt% the time at 350 °C becomes "
    f"{STUDY.fade(350, level=2.0):.1f} min, or {STUDY.fade(350, eq5='aqueous', level=2.0):.1f} with the other Eq. 5: just past the 12 min used in Reuse.\n\n"
    f"The printed constants are rounded. With each of the first eight moved by plus or minus half a unit of its last digit, in the worst of the 256 combinations, the spread at 12 min is at most {D['round_spread_12']:.1f} wt% "
    f"and the last time above 3.1 wt% is {D['round_fade']:.1f} min."))

# %%
assert min(M.spread(STUDY.m(250), t) for t in M.TIMES[250]) > M.SIGMA
display(Markdown(
    "For *Nannochloropsis* the 2013 paper already said what happens to the products: at 350 °C, after 20 min, \"interconversion of the different product fractions dominates, "
    "rather than the production of the fractions from the algal biomass\" (Valdez and Savage 2013, p. 423). Here it means that the starting material is forgotten. "
    "The conclusion of the 2014 paper on algae \"richer in lipids or proteins\" (p. 127) comes without a temperature or a time. "
    f"In the component order the spread of the pure classes is above 3.1 wt% in all runs at 250 °C, until about {STUDY.fade(300):.1f} min at 300 °C ({STUDY.fade(300, 'printed'):.1f} min with the printed labels) "
    f"and {STUDY.fade(350):.1f} min at 350 °C."))

# %% [markdown]
# ### 4. Three algae at 300 to 400 °C
#
# At 300 °C from 20 min on, and at 350 and 400 °C, the measurements show a difference between the algae that the model does not. The first run at 300 °C (10 min) is shown and named, but not part of the means of this section (300 °C: 20 to 60 min).

# %%
fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), sharey=True)
for ax, T in zip(axes, (300, 350, 400)):
    calc, meas = STUDY.calc(T), STUDY.measured(T)
    for i, a in enumerate(M.ALGAE):
        ash = 1 - comp[a][3] / 100
        x = i + np.linspace(-0.27, 0.27, 4)
        err = sd[T, a][:, 2] / ash if T == 350 and a != M.NAN else None
        ax.errorbar(x, meas[i, :, 2] / ash, yerr=err, fmt="o", color="k", capsize=3, label="measured" if i == 0 else None)
        ax.plot(x, drawn[T, a][:, 2] / ash, "D", mfc="white", color="0.45", label="calculated by the paper (Fig. 3, read from the drawing)" if i == 0 else None)
        ax.plot(x, calc[i, :, 2] / ash, "_", ms=13, mew=2.5, color=BLUE, label="calculated here, component order" if i == 0 else None)
    ax.set(title=f"{T} °C" + (" (first point of each alga: 10 min)" if T == 300 else ""), xticks=range(3), xlim=(-0.5, 2.5), ylim=(20, 62))
    ax.set_xticklabels([f"{a}\n({'lipid' if a == M.CPR else 'protein'}-rich)" for a in M.ALGAE], fontsize=8)
axes[0].set_ylabel("biocrude, wt% of the ash-free alga")
RUNS = {T: slice(1 if T == 300 else 0, None) for T in (300, 350, 400)}      # the runs of the means: 300 °C from 20 min
RES = {T: (STUDY.drawn(T) - STUDY.measured(T))[:, RUNS[T], 2].mean(1) for T in (300, 350, 400)}
assert all(RES[T][1] < 0 for T in RES), "the lipid-rich alga is not above the calculation at every temperature"
assert (STUDY.drawn(300) - STUDY.measured(300))[1, :, 2].mean() < 0, "the title of the figure counts all four runs at 300 °C"
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8)
fig.suptitle("Over all four runs shown in each panel, the lipid-rich alga gave on average more biocrude than the paper's model gives it (four times per alga, left to right)", fontsize=10)
fig.tight_layout(rect=(0, 0.07, 1, 1))
plt.show()
display(Markdown("Error bars stand at 350 °C only, because Table 2 prints deviations only there (and none for *Nannochloropsis*, whose yields are read from a figure)."))

rows = []
for a, b in ((M.CPR, M.SCE), (M.CPR, M.NAN), (M.NAN, M.SCE)):
    for basis in ("ash-free", "dry"):
        v = {w: STUDY.pair11(a, b, w, basis=basis) for w in ("measured", "drawn", "calculated")}
        first = STUDY.pair(a, b, "measured", (300,), basis)[0]
        rows.append((f"{a} minus {b}", basis, f"{first:+.1f}", f"{v['measured'][:3].mean():+.1f}", f"{v['measured'][3:7].mean():+.1f}", f"{v['measured'][7:].mean():+.1f}",
                     f"{v['measured'].mean():+.1f} ({(v['measured'] > 0).sum()} of 11 positive)", f"{v['drawn'].mean():+.1f} ({(v['drawn'] > 0).sum()} of 11 positive)", f"{v['calculated'].mean():+.1f}"))
table(["biocrude, wt%", "per mass", "measured, 300 °C, 10 min (not in the means)", "measured, 300 °C, 20 to 60 min", "measured, 350 °C", "measured, 400 °C",
       "measured, 11 runs", "calculated by the paper, 11 runs", "calculated here, 11 runs"], rows)
table(["mean over the runs named, calculated by the paper minus measured biocrude, wt% dry", *M.ALGAE], [(f"{T} °C, {M.TIMES[T][RUNS[T]][0]} to {M.TIMES[T][-1]} min", *(f"{v:+.1f}" for v in RES[T])) for T in RES])
other = M.Study(DATA, replace(M.Config(), exchange=0.0))
df = M.fractions(comp[M.CPR]) - M.fractions(comp[M.SCE])
no_ex_solid = [np.mean([M.pure_biocrude(other.m(T), t) @ df for t in M.TIMES[T]]) for T in (350, 400)]
af = {a: 1 - comp[a][3] / 100 for a in M.ALGAE}


def cs(study, T, scale=1.0):
    """C. protothecoides minus Scenedesmus, biocrude per ash-free mass, mean over the four runs; the start of the first times ``scale``."""
    yc = M.batch(study.m(T), scale * study.x0(M.CPR, T), M.TIMES[T])[:, M.BC] / af[M.CPR]
    ys = M.batch(study.m(T), study.x0(M.SCE, T), M.TIMES[T])[:, M.BC] / af[M.SCE]
    return float(np.mean(yc - ys))


tot = {a: sum(start[a, 350]) / af[a] for a in (M.CPR, M.SCE)}      # start, wt% of the ash-free mass
with_ex = [cs(STUDY, T) for T in (350, 400)]
same = [cs(STUDY, T, tot[M.SCE] / tot[M.CPR]) for T in (350, 400)]
no_ex_meas = [cs(other, T) for T in (350, 400)]
pw, po = M.pure_biocrude(STUDY.m(350), 12.0), M.pure_biocrude(other.m(350), 12.0)
n11 = len(STUDY.pair11(M.CPR, M.SCE))
agree = n_cmp = 0
for T, n in ((250, 4), (300, 1)):
    for b in (M.SCE, M.NAN):
        m_, c_ = (STUDY.pair(M.CPR, b, w, (T,), "ash-free")[:n] for w in ("measured", "calculated"))
        agree, n_cmp = agree + int((np.sign(m_) == np.sign(c_)).sum()), n_cmp + n
agree3 = n3 = 0
for T, n in ((250, 4), (300, 1)):
    m_, c_ = (STUDY.pair(M.NAN, M.SCE, w, (T,), "ash-free")[:n] for w in ("measured", "calculated"))
    agree3, n3 = agree3 + int((np.sign(m_) == np.sign(c_)).sum()), n3 + n
assert all(RES[T][1] < 0 < min(RES[T][0], RES[T][2]) for T in (350, 400))
display(Markdown(
    f"Yields of *Nannochloropsis* and all yields that the paper calculates are DIGITISED. *C. protothecoides*, rich in lipid, gave on average {D['k8_measured_1']:.1f} and {D['k8_measured_2']:.1f} wt% more per ash-free mass "
    f"than *Scenedesmus* and *Nannochloropsis* over {n11} runs (300 °C from 20 min, 350 and 400 °C), more in {D['k8_positive_1']:.0f} and {D['k8_positive_2']:.0f} of them, "
    f"while these two, of nearly the same composition, differ by {abs(STUDY.pair11(M.NAN, M.SCE).mean()):.1f} wt% on average. The calculated yields show no such difference: {D['k8_drawn_1']:+.1f} and {D['k8_drawn_2']:+.1f} wt% "
    f"for those that the paper calculates, and at most {D['k8_calc_max']:.1f} wt% in any run, for any two of the three algae, for those calculated here. "
    f"At 250 °C, and at 300 °C after 10 min, the measurement and the calculation agree in sign in {agree} of {n_cmp} comparisons of *C. protothecoides* with the two others, and in {agree3} of {n3} comparisons of *Nannochloropsis* with *Scenedesmus*. "
    f"At 350 °C, where the paper prints standard deviations of three runs, the mean difference with *Scenedesmus* is {D['pair_350_af']:.1f} wt% per ash-free mass with a standard error of {D['pair_350_se_af']:.1f} "
    f"({D['pair_350']:.1f} and {D['pair_350_se']:.1f} per dry mass). The {n11} differences of a pair compare one feedstock per alga, and both pairs share *C. protothecoides*: they are not independent tests.\n\n"
    f"The calculated yields come out alike because biocrude and dissolved products exchange (k3 and k4) and bring every start to the same split. For example, after 12 min at 350 °C pure protein and pure lipid give "
    f"{pw[0]:.1f} and {pw[1]:.1f} wt% biocrude with the exchange and {po[0]:.1f} and {po[1]:.1f} without it (k3 = k4 = 0). From 12 min on, 100 wt% of protein, lipid, carbohydrate, dissolved products or biocrude "
    f"at the start all give the same biocrude to within {D['five_starts']:.1f} wt%. What is left between two algae is mainly the sum of their start: {tot[M.CPR]:.1f} wt% of the ash-free mass for *C. protothecoides* and "
    f"{tot[M.SCE]:.1f} for *Scenedesmus* (first row of Table 2, without ash). With the start of *C. protothecoides* scaled to the sum of *Scenedesmus*, the calculated difference at 350 and 400 °C is "
    f"{round(same[0], 1) + 0.0:+.1f} and {round(same[1], 1) + 0.0:+.1f} wt% in place of {with_ex[0]:+.1f} and {with_ex[1]:+.1f}. Without the exchange the model does not give the measured difference either: *C. protothecoides* minus *Scenedesmus* is then "
    f"{no_ex_meas[0]:+.1f} and {no_ex_meas[1]:+.1f} wt% at 350 and 400 °C from the measured starts, and {no_ex_solid[0]:+.1f} and {no_ex_solid[1]:+.1f} with all of the ash-free alga as solids at the start.\n\n"
    f"Beside the sentence on systematic bias quoted in Background: at 350 and 400 °C the yields that the paper calculates lie below the measured biocrude of the lipid-rich alga and above that of the two others on average. "
    f"Three algae do not show that lipid is the cause of the measured difference; the page gives none. "
    f"The 2014 paper writes that \"the biocrude yield is not dependent on the lipid portion only\" (p. 125). Of two lipid-rich algae in their fit, one of them *C. protothecoides*, that gave less biocrude than a third alga of similar lipid content, "
    f"Sheehan and Savage (2017, p. 147) write: \"This observation may indicate that proximate analysis of the crude biochemical compositions of HTL feedstocks alone may not always provide enough information for accurate predictions.\""))

# %%
table(["T, °C", "rms to measured biocrude, wt%: constants of 2014 (component order)", "constants of 2017", "spread of the pure feeds after 12 min, wt%: 2014", "2017"],
      [(T, f"{STUDY.rms_measured(T):.1f}", f"{REFIT.rms_measured(T):.1f}", f"{M.spread(STUDY.m(T), 12.0):.0f}", f"{M.spread(REFIT.m(T), 12.0):.0f}") for T in M.TEMPERATURES])
table(["mean of the 11 runs, biocrude per ash-free mass, wt%", "measured", "calculated, constants of 2014 (component order)", "calculated, constants of 2017",
       "constants of 2014, all of the ash-free alga as solids at the start", "constants of 2017, all as solids at the start"],
      [(f"{a} minus {b}", *(f"{v.pair11(a, b, w).mean():+.1f}" for v, w in ((STUDY, "measured"), (STUDY, "calculated"), (REFIT, "calculated"),
                                                                              (STUDY.solid_start(), "calculated"), (REFIT.solid_start(), "calculated"))))
       for a, b in ((M.CPR, M.SCE), (M.CPR, M.NAN), (M.NAN, M.SCE))])
assert D["refit_cs_mean"] < 0 < D["refit_cn_mean"]
_runs11 = [(T, t) for T in (300, 350, 400) for t in M.TIMES[T]][1:]


def nan21(scale):
    """C. protothecoides minus Nannochloropsis with 21 wt% carbohydrate for the latter, constants of 2017, solids at the start; scaled to the ash-free mass or not."""
    solid = [np.r_[np.array([11.0, 53.0, 29.0]) / 0.93, 0, 0, 0], np.r_[np.array([56.0, 9.0, 21.0]) / (0.86 if scale else af[M.NAN]), 0, 0, 0]]
    return np.array([np.subtract(*(M.batch(REFIT.m(T), x, [t])[0, M.BC] for x in solid)) for T, t in _runs11])


display(Markdown(
    f"With the constants of the 2017 paper, from the same measured starts, *C. protothecoides* comes out on average {-D['refit_cs_mean']:.1f} wt% below *Scenedesmus* and {D['refit_cn_mean']:.1f} wt% above *Nannochloropsis* over the {n11} runs, ash-free "
    f"(measured: about {D['k8_measured_1']:.0f} above both); with all of the ash-free alga as solids at the start it lies above both in {D['refit_solid_positive']:.0f} of {n11} runs, by {D['refit_solid_cs_mean']:.1f} and {D['refit_solid_cn_mean']:.1f} wt%. The composition also matters for longer: the spread of the pure feeds after 12 min at 350 °C is {D['refit_spread_350']:.0f} wt% instead of {M.spread(STUDY.m(350), 12.0):.0f} "
    f"(its k3 and k4 at 350 °C are {REFIT.m(350)[3, 4]:.3f} and {REFIT.m(350)[4, 3]:.3f} 1/min, against {STUDY.m(350)[3, 4]:.2f} and {STUDY.m(350)[4, 3]:.2f}). "
    f"The 2017 paper lists 21 wt% carbohydrate for *Nannochloropsis* (Table 1, p. 145), where the 2014 paper prints 32, used here. With 21 the three classes and the ash add to 89 wt%, and with solids at the start *C. protothecoides* minus *Nannochloropsis* is {nan21(False).mean():+.1f} wt% "
    f"with the classes as listed (in place of {D['refit_solid_cn_mean']:+.1f}) and {nan21(True).mean():+.1f} (above zero in {(nan21(True) > 0).sum()} of {n11} runs) with the classes scaled to the ash-free mass. "
    "The main text of the 2017 paper does not print the start of its fit (the supplement was not read), so this is no judgement of that fit. The contours of its Fig. 4 (p. 148), for four hypothetical algae, agree with a start as solids only "
    "(12 points at 60 min, compared by eye). For the data of 2014 the paper reports a sum of squares "
    "\"similar to the performance with the parameters in Valdez et al. (2014)\" (p. 146). "
    "Its conclusion on lipid-rich algae, \"HTL of microalgae D gives the highest biocrude yields\" (50 wt%, p. 149), is a calculated statement on four hypothetical compositions; "
    "the paper adds that their composition \"had just a modest effect on the maximum biocrude yields obtainable from HTL\"."))

# %% [markdown]
# ### 5. Does this also hold in a continuous unit?
#
# In plug flow a tube is the batch. With mixing along the flow some of the alga leaves early, before its carbohydrate has
# reacted. Spread of the three pure classes at the outlet, mean time 12 min (CHOSEN), component order:

# %%
GRID = {(T, Pe): [STUDY.tube_grid(T, Pe, 12.0, x) for x in M.PURE] for T in (350, 400) for Pe in (100.0, 10.0, 1.0)}
rows = []
for Pe, name in ((np.inf, "plug flow"), (100.0, "Pe 100"), (10.0, "Pe 10"), (1.0, "Pe 1"), (0.0, "stirred tank")):
    row = [name]
    for T in (350, 400):
        row += [f"{STUDY.tube_spread(T, Pe):.1f}", f"{np.ptp([g['richardson'] for g in GRID[T, Pe]]):.1f}" if (T, Pe) in GRID else "no grid"]
    rows.append(row)
table(["biocrude spread, wt%", "350 °C, closed form", "350 °C, pymrm", "400 °C, closed form", "400 °C, pymrm"], rows)
pl = max(abs(np.diff([M.tube_exact(STUDY.m(T), 12.0, 1.0, x)[4] for x in M.PURE[:2]])[0]) for T in (350, 400))
FEEDS3 = [np.r_[100 * M.fractions(comp[a]), 0, 0, 0] for a in M.ALGAE]
tube3 = max(np.ptp([M.tube_exact(STUDY.m(T), 12.0, 1.0, x)[4] for x in FEEDS3]) for T in (350, 400))
tube3_m = [np.ptp([M.tube_exact(STUDY.m(T), 12.0, 1.0, STUDY.x0(a, T) / af[a])[4] for a in M.ALGAE]) for T in (350, 400)]
HOT = [(T, r, e) for T in (350, 400) for r in ("component", "printed") for e in ("printed", "aqueous")]
plug_forms = max(STUDY.tube_spread(T, np.inf, role=r, eq5=e) for T, r, e in HOT)
mixed_forms = min(STUDY.tube_spread(T, 1.0, role=r, eq5=e) for T, r, e in HOT)
mixed_max = max(STUDY.tube_spread(T, 1.0) for T in (350, 400))
display(Markdown(
    f"In plug flow the composition moves the calculated biocrude by at most {D['k10_plug']:.1f} wt% after 12 min; with strong mixing (Pe 1) by {D['k10_mixed']:.1f} to {mixed_max:.1f}. "
    f"With the other form of Eq. 5, or with the printed labels, the plug-flow spread stays below {np.ceil(10 * plug_forms) / 10:.1f} wt% and the spread at Pe 1 above {np.floor(10 * mixed_forms) / 10:.1f}. "
    f"Most of the spread is carbohydrate that has not reacted yet: at Pe 1 protein and lipid differ by at most {pl:.1f} wt%. "
    f"Two algae that start as solids differ by less than the pure classes: the three algae of the paper by at most {tube3:.1f} wt% at Pe 1. From their measured starts they differ by {tube3_m[0]:.1f} (350 °C) and {tube3_m[1]:.1f} wt% (400 °C) of the ash-free mass. "
    f"At Pe 1 and 350 °C about {M.SIGMA / STUDY.tube_spread(350, 1.0):.2f} of the ash-free mass must change from carbohydrate to protein to move the biocrude by 3.1 wt%. "
    f"By the same linear kinetics no mixing can make two feeds differ more than they do at their worst moment in the batch."))

# %% [markdown]
# ## Validation
#
# - **Check values.** The table above meets the page's functions with an independent route. The rows `tube_*` use the same
#   closed form as the page; the independent route for the tube is the grid below.
# - **Balance.** The sum of the lumps stays constant: an identity of Eqs. 1 to 6, not a test of the constants. The yields
#   that the paper calculates at 400 °C do not have it.
# - **The tube on four grids** against its closed form. First-order upwind should give order 1.

# %%
rows, FEEDS = [], {a: np.r_[100 * M.fractions(comp[a]), 0, 0, 0] for a in (M.CPR, M.SCE)}
for a, x in FEEDS.items():
    for Pe in (100.0, 10.0, 1.0):
        g = STUDY.tube_grid(350, Pe, 10.0, x)
        rows.append((f"{a} as solids, 350 °C, 10 min", f"{Pe:.0f}", *(f"{v:.3f}" for v in g["values"]), f"{g['exact']:.3f}",
                     ", ".join(f"{q:.3f}" for q in g["orders_exact"]), ", ".join(f"{q:.3f}" for q in g["orders_self"]), f"{g['richardson_gap']:.0e}"))
for (T, Pe), gs in GRID.items():
    for name, g in zip(("protein", "lipid", "carbohydrate"), gs):
        rows.append((f"pure {name}, {T} °C, 12 min", f"{Pe:.0f}", *(f"{v:.3f}" for v in g["values"]), f"{g['exact']:.3f}",
                     ", ".join(f"{q:.3f}" for q in g["orders_exact"]), ", ".join(f"{q:.3f}" for q in g["orders_self"]), f"{g['richardson_gap']:.0e}"))
table(["biocrude at the outlet, wt%", "Pe", "100 cells", "200", "400", "800", "closed form", "orders against the closed form",
       "orders from three grids", "gap after extrapolation"], rows)
pure_o = np.array([g["orders_exact"] for gs in GRID.values() for g in gs])
miss = int(((pure_o < 0.99) | (pure_o > 1.05)).any(1).sum())
pure_gap = max(g["richardson_gap"] for gs in GRID.values() for g in gs)
ident = max(np.abs(STUDY.calc(T).sum(2) - np.array([STUDY.x0(a, T).sum() for a in M.ALGAE])[:, None]).max() for T in M.TEMPERATURES)
s400 = drawn[400, M.CPR].sum(1)
bad = [g for gs in GRID.values() for g in gs if ((g["orders_exact"] < 0.99) | (g["orders_exact"] > 1.05)).any()]
err100 = max(abs(g["values"][0] - g["exact"]) for g in bad)
assert all(np.all(np.diff(np.abs(g["orders_exact"] - 1)) < 0) for g in bad), "the orders do not move towards 1"
sol, sol_calc = STUDY.measured(250)[1, :, 0], STUDY.calc(250)[1, :, 0]
display(Markdown(
    f"The window for the orders against the closed form, 0.99 to 1.05, was set before this run for the two algae at 10 min: all of them lie inside. Of the 18 pure feeds at 12 min {miss} leave it (orders {pure_o.min():.2f} to {pure_o.max():.2f}): "
    f"a miss of that window, reported as such. In these {miss} the error is at most {err100:.3f} wt% at 100 cells, and the orders move towards 1 with each refinement. "
    f"Their limits agree with the closed form to better than 1e-4 wt%, which is what the table of section 5 needs (largest gap {pure_gap:.0e}).\n\n"
    f"The four yields that the paper calculates for *C. protothecoides* at 400 °C add up to {s400[0]:.1f}, {s400[1]:.1f}, {s400[2]:.1f} and {s400[3]:.1f} wt% at 10 to 40 min (DIGITISED), while Eqs. 1 to 6 conserve the sum.\n\n"
    "**Limits of the page.**\n\n"
    f"- **Short times.** The runs start at 10 min (20 min at 250 °C): do not use Table 3 below that. At 400 °C and 1 min the model gives {D['nan_400_1min']:.0f} wt% biocrude for *Nannochloropsis*; "
    "the later model of the group, made for short times, predicts up to 46 wt% there for an isothermal temperature of 400 °C (Hietala, Faeth and Savage 2016, p. 102 and p. 109), while the times of Table 3 include the heat-up.\n"
    f"- **Solids at 250 °C.** The measured solids of *C. protothecoides*, without ash, are {sol[0]:.1f}, {sol[1]:.1f}, {sol[2]:.1f} and {sol[3]:.1f} wt% at 20, 30, 60 and 90 min; the paper writes that the yield of solids from this alga "
    f"\"increases at longer reaction times (>20 min)\" and that the solids were \"black and tar-like\" (p. 125). The model lets them fall, from {sol_calc[0]:.1f} to {sol_calc[3]:.1f} wt%.\n"
    f"- **Aqueous phase by difference.** The paper determined the yield of the aqueous-phase products by difference (p. 124), so a sum of squares over four products counts an error of another product twice "
    f"(sums of squares above: {sq['printed', (1, 2)]:.0f} against {sq['component', (1, 2)]:.0f}).\n"
    "- **Solids of Figs. 2 and 3.** They are the yields of Table 2 minus the ash of Table 1, set to zero where the difference was negative (p. 126); the page applies the same rule to its measured solids."))

# %% [markdown]
# **Claims.** Each number that the page rests on is registered with the check that it must pass, and each check except the identity is shown to
# fail under a defect put into the calculation. The claims named k1 to k5, k8 and k11 rest on points read from figures. Their limits were
# chosen with the results known.

# %%
note = "threshold CHOSEN with the result known"
B = dict(basis="chosen", note=note)
claims.bound("k1_ratio_250", D["k1_ratio_250"], min=2, **B)
claims.bound("k1_ratio_300", D["k1_ratio_300"], min=2, **B)
claims.bound("k2_miss_250", D["k2_miss_250"], max=2.0, unit="wt%", **B)
claims.bound("k2_miss_300", D["k2_miss_300"], max=2.0, unit="wt%", **B)
claims.bound("k2_miss_fig2", D["k2_miss_fig2"], max=2.0, unit="wt%", **B)
claims.exact("k3_rank", D["k3_rank"], margin=D["k3_next"] - 1, min_margin=0.5, note="margin: rms of the next order over the first, minus 1")
claims.bound("k3_next", D["k3_next"], min=1.5, **B)
claims.bound("k4_component", D["k4_component"], max=1.0, unit="wt%", **B)
claims.bound("k4_printed", D["k4_printed"], min=5.0, unit="wt%", **B)
claims.bound("k5_max", D["k5_max"], max=M.SIGMA, unit="wt%", **B)
claims.bound("k6_latest", D["k6_latest"], max=12.0, unit="min", **B)
claims.bound("k7_fade_300", D["k7_fade_300"], min=25.0, max=35.0, unit="min", **B)
claims.bound("k8_measured_1", D["k8_measured_1"], min=6.2, unit="wt%", **B)
claims.bound("k8_measured_2", D["k8_measured_2"], min=6.2, unit="wt%", **B)
claims.bound("k8_drawn_1", D["k8_drawn_1"], min=-1.55, max=1.55, unit="wt%", **B)
claims.bound("k8_drawn_2", D["k8_drawn_2"], min=-1.55, max=1.55, unit="wt%", **B)
claims.bound("k8_positive_1", D["k8_positive_1"], min=11, unit="runs of 11", **B)
claims.bound("k8_positive_2", D["k8_positive_2"], min=11, unit="runs of 11", **B)
claims.bound("refit_solid_positive", D["refit_solid_positive"], min=11, unit="runs of 11", **B)
claims.bound("order_diff_hot", D["order_diff_hot"], max=0.5, unit="wt%", **B)
claims.bound("tube3_max", D["tube3_max"], max=0.5, unit="wt%", **B)
claims.exact("rival_rank", D["rival_rank"], margin=D["rival_next"] - 1, min_margin=0.5, note="margin: rms of the next order over the first, minus 1, with one carbohydrate fraction for all algae")
claims.bound("k8_calc_max", D["k8_calc_max"], max=3.0, unit="wt%", **B)
claims.bound("bound_250_round", D["bound_250_round"], max=0.03, **B)
claims.bound("k9_order", D["k9_order"], min=0.99, max=1.05, basis="theory", note="first-order upwind; the order farthest from 1.02")
claims.bound("k9_gap", D["k9_gap"], max=1e-3, unit="wt%", **B)
claims.bound("k10_plug", D["k10_plug"], max=M.SIGMA, unit="wt%", **B)
claims.bound("k10_mixed", D["k10_mixed"], min=2 * M.SIGMA, unit="wt%", **B)
claims.bound("k11_aqueous", D["k11_aqueous"], max=1.5, unit="wt%", **B)
claims.bound("k11_printed_form", D["k11_printed_form"], min=2.0, unit="wt%", **B)
claims.bound("sum_of_lumps", ident, max=1e-9, basis="identity", structural=True, note="Eqs. 1 to 6 conserve the sum by construction")
VALUES = ("bound_250", "bound_300", "left_250", "left_300", "slow_rate", "slow_share", "miss_printed_250", "miss_printed_300", "rms_250_component", "rms_250_printed",
          "rms_300_component", "rms_300_printed", "squares_component", "squares_printed", "fade_earliest", "spread_12", "pair_350", "pair_350_se", "nan_400_1min",
          "bound_300_round", "round_spread_12", "round_fade", "five_starts", "pe_limit_350", "pe_limit_400", "pair_350_af", "pair_350_se_af", "k11_all", "eq5_miss_400",
          "order_cp_250_component", "order_cp_250_printed", "order_shift_250", "refit_carb_250", "refit_carb_300", "refit_cs_mean", "refit_cn_mean", "refit_rms_250", "refit_rms_400",
          "refit_spread_350", "refit_solid_cs_mean", "refit_solid_cn_mean", "rival_miss", "k10_mixed_max")
for name in VALUES:
    claims.value(name, D[name], rtol=0.005 if name == "bound_250" else 0.02)

# %%
BASE = M.Config()
REFIT_CLAIMS = ["refit_carb_250", "refit_carb_300", "refit_cs_mean", "refit_cn_mean", "refit_rms_250", "refit_rms_400", "refit_spread_350",
                "refit_solid_cs_mean", "refit_solid_cn_mean", "refit_solid_positive"]
ROWS = {
    "the two row orders exchanged": (replace(BASE, component="printed", printed="component"),
        ["k1_ratio_250", "k1_ratio_300", "k2_miss_250", "k2_miss_300", "k2_miss_fig2", "k3_rank", "k3_next", "k4_component", "k4_printed", "k7_fade_300", "bound_250",
         "bound_300", "miss_printed_250", "miss_printed_300", "rms_250_component", "rms_250_printed", "rms_300_component", "rms_300_printed", "squares_component", "squares_printed",
         "order_cp_250_component", "order_cp_250_printed", "order_shift_250", "rival_miss", "rival_rank"]),
    "k2p and k2l exchanged in the component order": (replace(BASE, component="component, k2p and k2l exchanged"), ["k2_miss_250", "k2_miss_300", "k3_rank"]),
    "orders ranked at 400 °C only": (replace(BASE, rank_T=(400,)), ["k3_rank", "k3_next"]),
    "measured biocrude of one run only (C. protothecoides, first time)": (replace(BASE, runs="C. protothecoides, first time"), ["k5_max"]),
    "k3 and k4 ten times smaller": (replace(BASE, exchange=0.1), ["k6_latest", "fade_earliest", "spread_12", "nan_400_1min", "k8_calc_max", "round_spread_12", "round_fade", "five_starts", "order_diff_hot"]),
    "Table 1 fractions in place of one carbohydrate fraction for all algae (sensitivity)": (replace(BASE, rival_carb=None), ["rival_miss"]),
    "Nannochloropsis minus Scenedesmus in place of the lipid-rich alga": (replace(BASE, pairs=((M.NAN, M.SCE),) * 2),
        ["k8_measured_1", "k8_measured_2", "k8_positive_1", "k8_positive_2", "pair_350", "pair_350_af"]),
    "differences per dry mass": (replace(BASE, basis="dry"), ["k8_drawn_1", "k8_drawn_2"]),
    "printed deviations taken as those of a mean": (replace(BASE, replicates=1), ["pair_350_se", "pair_350_se_af"]),
    "start taken with the ash": (replace(BASE, start_ash=True), ["left_250", "left_300"]),
    "slow part read from 20 to 30 min": (replace(BASE, slow_window=(20, 30)), ["slow_rate", "slow_share"]),
    "inlet without the dispersion flux, pymrm route only": (replace(BASE, inlet_dispersion=False), ["k9_order", "k9_gap"]),
    "mean time 6 min": (replace(BASE, tube_time=6.0), ["k10_plug", "pe_limit_350", "pe_limit_400", "tube3_max"]),
    "Pe 100 in place of Pe 1": (replace(BASE, mixed_Pe=100.0), ["k10_mixed", "k10_mixed_max"]),
    "Eq. 5 as printed in the check of the other form": (replace(BASE, k11_eq5="printed"), ["k11_aqueous", "k11_all"]),
    "Eq. 5 with the carbohydrate constant on the dissolved products in place of the printed form": (replace(BASE, eq5="aqueous"), ["k11_printed_form", "eq5_miss_400"]),
    "activation energies of the 2017 constants taken in kcal/mol in place of kJ/mol": (replace(BASE, ea_factor=4.184), REFIT_CLAIMS),
    "natural logarithm in place of the decimal logarithm of A in the 2017 constants": (replace(BASE, log_base=np.e), REFIT_CLAIMS),
    "rounding of the constants five times larger (sensitivity)": (replace(BASE, round_scale=5.0), ["bound_250_round", "bound_300_round", "round_spread_12", "round_fade"]),
}
claims.define_rows(ROWS)
out = []
for label, (cfg, names) in ROWS.items():
    broken = M.Study(DATA, cfg).numbers(names)
    for n in names:
        out.append((label, n, f"{D[n]:.4g}", f"{broken[n]:.4g}", "fails" if claims.breaks(label, n, broken[n]) else "passes"))
table(["defect", "claim", "page", "with the defect", "its check"], out)

# %%
# The numbers typed in the opening and in the text
for text, name in (("at most 3 %", "bound_250_round"), ("18 %", "left_250"), ("at most 2", "k2_miss_250"), ("at most 2", "k2_miss_300"), ("at most 3", "k8_calc_max"),
                   ("7", "k8_measured_1"), ("7", "k8_measured_2"), ("3.9", "rms_250_component"), ("4.8", "rms_250_printed"), ("0.031", "slow_rate"),
                   ("26", "order_cp_250_component"), ("19", "order_cp_250_printed")):
    claims.says(text, name)

# %% [markdown]
# ## What pymrm adds
#
# To the kinetics, nothing: six linear equations need a matrix exponential, not a grid. pymrm supplies the tube with axial
# dispersion, with all six lumps coupled in each cell, `find_roots` for the times and Peclet numbers at which the spread
# passes a level, and `observed_orders` for the grid study. Beyond the paper the page adds the order in which the rows of
# Table 3 give the yields that the paper calculates, the time after which the calculated biocrude hardly depends on the
# composition, and the limit of that statement in a mixed unit.

# %% [markdown]
# ## Reuse
#
# `batch_yields` takes the constants, the three ash-free fractions, the temperature, the time and the start, and uses the
# component order. It raises between the four temperatures (the paper gives no law between its columns), for fractions
# that do not add to 1 and for a start in fractions. Mind the order: Table 1 prints carbohydrate before lipid, the function takes protein, lipid, carbohydrate. It warns outside the times of the runs and where the model should not
# rank algae: at 300 °C from 20 min and at 350 and 400 °C at any time. A start that still holds the ash cannot
# be seen: take the ash from the solids first (93 - 7 = 86 for *C. protothecoides*); the yields otherwise come out too high,
# as the second line below shows. The start must come from the same solvent as the runs (dichloromethane, p. 124). The yields come
# back on the basis of the start: wt% of the dry alga when it is given so, as in Table 2, with the ash out of the solids but not of the basis.

# %%
def show(*args, fn=None):
    """One call of batch_yields (or of ``fn``) with its warnings as plain text."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            y = fn(*args) if fn else M.batch_yields(K, *args)
            print(args, {k: round(v, 1) for k, v in y.items()}, *("\n   warning: " + str(q.message) for q in w))
        except ValueError as e:
            print(args, "\n   raises:", e)


show(0.12, 0.57, 0.31, 250, 20, (86, 0.88, 2.9))      # lipid-rich, start of Table 2
show(0.12, 0.57, 0.31, 250, 20, (93, 0.88, 2.9))      # the same with the ash left in the solids
show(0.12, 0.57, 0.31, 250, 20, (0.86, 0.0088, 0.029))  # a start in fractions
show(0.12, 0.57, 0.31, 300, 20, (86, 0.88, 2.9))      # 300 °C from 20 min: do not rank with this number
show(0.50, 0.20, 0.30, 350, 20, (80, 5, 5))           # an invented alga: do not rank with this number
show(0.50, 0.20, 0.30, 325, 20, (80, 5, 5))           # no column at 325 °C
show(0.50, 0.20, 0.20, 300, 20, (80, 5, 5))           # fractions add to 0.9
show(0.12, 0.57, 0.31, 325, 20, (86, 0.88, 2.9), fn=lambda *a: M.batch_yields_arrhenius(DATA.arrhenius, *a))   # constants of 2017: any temperature

# %%
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ex = {T: M.batch_yields(K, 0.12, 0.57, 0.31, T, 20, (86, 0.88, 2.9))["biocrude"] for T in (300, 350, 400)}
    four = [M.batch_yields(K, 0.40, 0.25, 0.35, 250, 20, s)["biocrude"]
            for s in (*(start[a, 250] for a in M.ALGAE), (sum(start[M.CPR, 250]), 0.0, 0.0))]
    y325 = M.batch_yields_arrhenius(DATA.arrhenius, 0.12, 0.57, 0.31, 325, 20, (86, 0.88, 2.9))["biocrude"]
    tube_ex = M.tube_exact(M.network(K[350], "component"), 12, 5, [85 * 0.35, 85 * 0.15, 85 * 0.50, 5, 3, 0])[4]    # protein, lipid, carbohydrate solids, dissolved, biocrude, gas
cmp = {(T, w): [STUDY.pair(M.CPR, b, w, (T,), "ash-free") for b in (M.SCE, M.NAN)] for T in (250, 300) for w in ("measured", "calculated")}
assert all((v < 0).all() for w in ("measured", "calculated") for v in cmp[250, w]), "250 °C: the lipid-rich alga is not below the others"
meas3, calc3 = [v[1:] for v in cmp[300, "measured"]], [v[1:] for v in cmp[300, "calculated"]]
ns = {w: STUDY.pair(M.NAN, M.SCE, w, (250,), "ash-free") for w in ("measured", "calculated")}
agree_ns = int((np.sign(ns["measured"]) == np.sign(ns["calculated"])).sum())
rms17 = [REFIT.rms_measured(T) for T in M.TEMPERATURES]
share = {T: np.mean(M.pure_biocrude(STUDY.m(T), 12.0)) / 100 for T in (350, 400)}
display(Markdown(
    f"- **At 250 °C** (runs from 20 min) use the component order, the composition of your alga and its own extraction at room temperature; the paper gives no rule for an alga without one. "
    f"The review of Guirguis et al. (2024, p. 748) writes that models that begin with lipids as reactants underpredict the early yields of pure lipid feedstocks, and that Qian et al. and Hietala et al. set the initial biocrude yield to the lipid content of the feedstock. "
    f"The start matters: for one alga (0.40, 0.25, 0.35; 20 min) four starts (the three algae of the paper, and {sum(start[M.CPR, 250]):.1f} wt% solids with nothing extracted) gave {min(four):.0f} to {max(four):.0f} wt% biocrude. "
    f"The model puts the lipid-rich alga below the two others at all four times, as measured. It does not rank the two protein-rich algae: the sign agrees in {agree_ns} of {len(ns['measured'])} runs.\n"
    f"- **At 300 °C** the same holds at 10 min only. From 20 min on *C. protothecoides* gave more biocrude per ash-free mass than each of the two others in {sum((v > 0).sum() for v in meas3)} of {sum(len(v) for v in meas3)} comparisons "
    f"(on average {meas3[0].mean():.1f} wt% more than *Scenedesmus* and {meas3[1].mean():.1f} more than *Nannochloropsis*), while the model gives it less in {sum((v < 0).sum() for v in calc3)} of them "
    f"({-calc3[0].mean():.1f} and {-calc3[1].mean():.1f} wt% less on average).\n"
    f"- **At 350 and 400 °C from 12 min on**, the model with the constants of 2014 gives every alga nearly the same biocrude per ash-free mass: the composition leaves at most about {D['spread_12']:.0f} wt%. "
    f"A difference in the sum of the start (solids without ash, dissolved products and biocrude) stays, times about {share[350]:.2f} at 350 °C and {share[400]:.2f} at 400 °C. To rank algae there, measure.\n"
    f"- **In a continuous unit** the same holds near plug flow: at a mean time of 12 min the spread stays below 3.1 wt% for Pe above about {D['pe_limit_350']:.0f} at 350 °C and {D['pe_limit_400']:.0f} at 400 °C. "
    f"For strong mixing use `tube_exact` or `Tube` with your own mean time and Peclet number, for example `M.tube_exact(M.network(K[350], \"component\"), 12, 5, [85*0.35, 85*0.15, 85*0.50, 5, 3, 0])`: "
    f"solids as protein, lipid, carbohydrate, then dissolved products, biocrude, gas ({tube_ex:.1f} wt% biocrude at the outlet); `Tube(m, tau, Pe, n_cells)` takes the same matrix, mean time and Peclet number. A negative Peclet number raises.\n"
    f"- **Between two temperatures** compute both neighbouring columns and report both: the paper of 2014 gives no rule between them, and the yield does not rise steadily "
    f"(*C. protothecoides* at 20 min gives {ex[300]:.0f}, {ex[350]:.0f} and {ex[400]:.0f} wt% at 300, 350 and 400 °C; the two neighbours are no bounds). The paper of 2017 gives a rule, with other constants: `arrhenius_constants` returns them at any "
    f"temperature from 250 to 400 °C and `batch_yields_arrhenius` uses them ({y325:.0f} wt% biocrude for *C. protothecoides* at 325 °C and 20 min). From the measured starts their biocrude lies {min(rms17):.1f} to {max(rms17):.1f} wt% (rms) "
    f"from the measured biocrude of the three algae (section 4), and *C. protothecoides* comes out on average above *Nannochloropsis* but below *Scenedesmus*. The ranking depends on the start: with all of the ash-free alga "
    f"as solids at the start and the compositions of the 2014 paper it comes out above both in {D['refit_solid_positive']:.0f} of {n11} runs (300 °C from 20 min, 350 and 400 °C), by {D['refit_solid_cs_mean']:.1f} and {D['refit_solid_cn_mean']:.1f} wt% (measured {D['k8_measured_1']:.1f} and {D['k8_measured_2']:.1f}). "
    f"The main text of the 2017 paper does not print the start of its fit; the contours of its Fig. 4, calculated for four hypothetical algae, agree with a start as solids only. On 133 published biocrude yields that were not in the fit (algae, cyanobacteria and mixtures of model compounds) it reports R² = 0.45 for these constants and 0.19 for those of 2014 (p. 148); "
    f"it does not say in which order it read the rows of the 2014 table (main text read).\n"
    "- **Do not use it** below 10 min (20 min at 250 °C), or as evidence that lipid gives more or less biocrude."))

# %% [markdown]
# Related pages: `C2.8`, `C2.26` and `C2.27` (other lumped kinetics), `B3.12` (another printed reaction table to check before use).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

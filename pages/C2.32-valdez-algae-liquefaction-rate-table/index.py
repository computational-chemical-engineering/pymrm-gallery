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
# description: "A lumped kinetic model that turns the protein, lipid and carbohydrate content of an alga into yields of biocrude, dissolved products, gas and solids: in which order the rows of its rate table give the yields that the paper draws, and until when the biocrude still depends on the alga."
# categories: [sec:C, struct:S1, struct:S3, tier:T2, data:tier2]
# date: 2026-12-30
# ---
#
# # Hydrothermal liquefaction of microalgae (Valdez, Tocco and Savage 2014): read the rate table by component
#
# **Catalog ID:** `C2.32` · **Structures:** `S1`, `S3` · **Tier:** T2
#
# You know the protein, lipid and carbohydrate content of an alga and want its biocrude yield from liquefaction in hot
# water, with the rate constants of Valdez, Tocco and Savage (2014). **Read the first six rows of their Table 3 in the
# order protein, lipid, carbohydrate, each first to dissolved products and then to biocrude, and do not use the model to
# rank algae at 350 or 400 °C.** In this order the table gives every yield that the paper draws at 250 and 300 °C to
# within 2 wt%; with the row labels as printed at most 2.7 % of the solids can be left after 20 min at 250 °C, and the
# paper's figure shows 18 %. At 350 and 400 °C, after 12 min or more in a batch, pure protein, pure lipid and pure
# carbohydrate give the same calculated biocrude to within 2.2 wt%, in either order, while in the paper's own runs the
# lipid-rich alga gave about 7 wt% more per ash-free mass than each of the two protein-rich ones. The order matters less
# for the biocrude itself: the rms distance to the measured yields is 3.9 instead of 4.8 wt% at 250 °C and 4.0 instead of
# 4.2 wt% at 300 °C.
#
# *Biocrude* is the oily product, the part that an organic solvent takes up. *Dissolved* or *aqueous-phase products*
# are what stays in the water. *Ash-free* means without the mineral part of the alga. The calculated yields of the paper,
# and all yields of one of the three algae, are printed only in figures; this page reads them from the drawings
# (DIGITISED).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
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
# *Nannochloropsis* sp. and *Scenedesmus* sp., rich in protein, and *Chlorella protothecoides*, rich in lipid. The reduced
# chi-square (the mean squared misfit in units of the measuring uncertainty) is 1.5, "signifying that the model provides a good description of the experimental
# data" (p. 127). The paper also writes (p. 127): "Fig. 3 verifies that the model does not show any systematic bias toward
# any particular species of microalga or any particular product fractions, as the values corresponding to each microalga
# and each product fraction appear to be randomly distributed on both sides of the diagonal line." It concludes (p. 127):
# "The values of the rate constants for conversion of lipids, protein, and carbohydrate suggest that algae that are richer
# in lipids or proteins will produce a higher biocrude yield than an alga that is carbohydrate-rich."
#
# **What others found with it.** A review that tested published models on a large set of measured biocrude yields finds
# that for algal biomass the models of Valdez and Savage (2013) and Valdez et al. (2014) "perform very well and move closer
# to being the best models"; the best lumped kinetic model for microalgae is there that of Hietala and Savage (2021)
# (Guirguis, Seshasayee, Motavaf and Savage 2024, RSC Sustainability 2, 736-756, doi 10.1039/d3su00458a, p. 749). This
# concerns the size of the biocrude yield over many studies, not the ranking of algae at 350 or 400 °C, and the article
# does not state which reading of Table 3 it used (its supplement was not read).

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
# - **Composition**: Table 1 (p. 125), carbohydrate by difference. Fractions refer to the ash-free alga (p. 126).
# - **Start**: the extraction at ambient conditions (first row of Table 2), in which some of the alga already counts as biocrude or
#   dissolved. The curves of Fig. 2 start there. For *Nannochloropsis* the start is read from Fig. 7 of the 2013 paper.
# - **Time**: the time of the batch, heat-up included. In the 2013 paper of the group the heat-up took less than 3 min (p. 417), so the
#   "12 min" of this page contain a few minutes below the set temperature; the model is isothermal from time 0.
# - **CHOSEN by the page**: gas marked "not measurable" counts as 0; feeds of pure protein, lipid and
#   carbohydrate, all of it solids at the start; the tube with axial mixing; every threshold in the claims. The thresholds
#   were set with planning values of the results already known, so passing them is no blind test.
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
    if a == M.NAN:      # printed only in figures: Fig. 3 for the runs, Fig. 7 of the 2013 paper for the start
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
DATA = M.Data(K, HALF, comp, start, measured, sd, drawn, curves)
STUDY = M.Study(DATA)

for name in ("valdez2014-table3-rate-constants.csv", "valdez2014-fig3-parity.csv", "valdez2013-fig7-nannochloropsis.csv"):
    print(cite_data(load_meta(name, page=PAGE)))
n_cut = int((fig3.colour.isna()).sum())
print(f"Fig. 3: {len(fig3)} rows, {len(fig3) - n_cut} markers read, {n_cut} solids cut off at the origin and set to 0")

# %% [markdown]
# Tables 1 to 3 are transcribed as printed. **Figs. 2 and 3 of the 2014 paper and Fig. 7 of the 2013 paper are DIGITISED**
# from the vector drawings in the PDFs, to about 0.05 wt%. Fig. 3 plots the calculated yield of each run against the
# measured one, without saying which marker is which run. The order in which the markers are drawn tells it (temperature,
# then alga, then time), and the measured values of Table 2 check it below. The caption gives one colour per alga; in the
# drawing the colours change along that same sequence, so the alga is taken from the sequence and not from the colour.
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
# ### 1. In which order the rows give the drawn yields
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
      + [f"drawn, {a}" for a in M.ALGAE], rows)

RATE, SHARE = STUDY.slow_part()
table(["slow part of the drawn solids, 250 °C, 60 to 90 min", *M.ALGAE],
      [("rate, 1/min", *(f"{v:.4f}" for v in RATE)), ("share of the solids at the start", *(f"{v:.3f}" for v in SHARE)),
       *((f"{n} in the ash-free alga (Table 1)", *(f"{M.fractions(comp[a])[i]:.2f}" for a in M.ALGAE))
         for i, n in enumerate(("protein", "lipid", "carbohydrate")))])

# %%
BLUE, ORANGE, MARK = "#1f5fa8", "#d9730d", {M.NAN: "o", M.CPR: "s", M.SCE: "^"}
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
for ax, T in zip(axes, (250, 300)):
    tt = np.linspace(0, M.TIMES[T][-1], 241)
    for i, a in enumerate(M.ALGAE):
        s0 = start[a, T][0]
        for role, c in (("component", BLUE), ("printed", ORANGE)):
            y = M.batch(STUDY.m(T, role), STUDY.x0(a, T), tt)[:, 0]
            ax.semilogy(tt, 100 * y / s0, color=c, lw=1.0, label={"component": "calculated, component order", "printed": "calculated, printed labels"}[role] if i == 0 else None)
        if T == 300:
            tc, yc = curves[a, "solids"]
            ax.semilogy(tc[yc > 0], 100 * yc[yc > 0] / s0, "k--", lw=1.0, label="drawn curves of Fig. 2" if i == 0 else None)
        ax.semilogy(M.TIMES[T], 100 * drawn[T, a][:, 0] / s0, MARK[a], color="k", mfc="white", ms=7, label=f"drawn in Fig. 3, {a}")
    ax.semilogy(tt, [100 * STUDY.bound(T, t) for t in tt], color=ORANGE, lw=3, alpha=0.45, label="most that the printed labels can leave")
    ax.set(title=f"{T} °C", xlabel="time, min", ylim=(0.02, 130), xlim=(0, tt[-1] * 1.02))
axes[0].set_ylabel("solids left, % of the start")
axes[1].legend(fontsize=7.5, loc="lower left")
fig.suptitle("The drawn solids lie far above the most that the printed labels can leave")
fig.tight_layout()
plt.show()

# %% [markdown]
# The drawn solids (DIGITISED) lie above the bound of the printed labels for all three algae. The late decay
# shows why: at 250 °C it has the rate 0.031 1/min, and it carries one third of the solids in each alga. Only
# carbohydrate has nearly the same share in all three. Table 3 prints 0.031 in the row "Lipid to Biocrude" and 0.25 in the row
# "Carb to AP". Independent support for a slow carbohydrate: Hietala, Faeth and Savage (2016, p. 107) write that "carbohydrate
# conversion has been demonstrated to be slower than the conversion of proteins and lipids (Biller and Ross, 2011; Teri
# et al., 2014)" (those two papers were not read for this page).
#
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
c33 = STUDY.ranking(M.REDRAWN)
fig2_printed = M.Study(DATA, M.Config(component="printed")).numbers(["k2_miss_fig2"])["k2_miss_fig2"]
display(Markdown(
    f"Misses in wt% of the dry alga. The component order comes first; the next one is {D['k3_next']:.2f} times as far away. "
    f"At 300 °C alone {ties[300]} orders give the same columns and tie, because the second and third row are both 0.35 there; 250 °C separates them. "
    f"The curves of Fig. 2, which the ranking does not use, give the same answer: largest miss {D['k2_miss_fig2']:.1f} wt% in the component order "
    f"and {fig2_printed:.1f} with the printed labels.\n\n"
    f"With carbohydrate at 0.33 for all three algae in place of Table 1, the rms falls from {RANK['own']:.2f} to {c33['own']:.2f} wt% and the next order stands at "
    f"{c33['best_other']:.2f}. The page keeps Table 1.\n\n"
    f"**At 350 and 400 °C the drawn yields do not tell the order.** Alone, 350 °C puts the component order at rank {ONE[350]['rank']} of {ONE[350]['different']} different columns "
    f"and 400 °C at rank {ONE[400]['rank']} of {ONE[400]['different']}, with rms values that differ from the best by less than 0.01 wt%. Both orders miss the drawn yields by up to "
    f"{np.abs(STUDY.misses(400)).max():.1f} wt% there. The drawn yields follow, within {D['k11_redraw']:.2f} wt% at all four temperatures, when three things are changed: the carbohydrate constant of path 2 acts on the "
    f"aqueous-phase products instead of on carbohydrate in Eq. 5, carbohydrate is 0.33 for all algae, and the ten constants may move inside the rounding of their printed digits. "
    f"The page uses Eq. 5 as printed and gives the other form beside each verdict."))

# %% [markdown]
# The text on p. 126 follows the printed labels: "At 350 and 400 °C, however, the rate constants for biocrude production
# from lipids exceed those for biocrude production from protein." If the order found at 250 and 300 °C also holds there,
# which the drawn yields cannot show, protein has the larger constant (0.35 against 0.28 and 0.32). Other statements of the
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
table(["T, °C", "alga", "t, min", "measured", "printed labels", "component order", "drawn by the paper"], rows)
table(["T, °C", "rms to measured biocrude, printed labels", "component order", "mean measured biocrude"],
      [(T, f"{STUDY.rms_measured(T, 'printed'):.2f}", f"{STUDY.rms_measured(T):.2f}", f"{STUDY.measured(T)[:, :, 2].mean():.1f}") for T in M.TEMPERATURES])
far = {r: np.abs(STUDY.calc(250, r) - STUDY.measured(250))[1, :, 2] for r in ("component", "printed")}
sq = {(r, al): STUDY.squares(250, r, al) for r in ("component", "printed") for al in ((1, 2), (0, 1, 2))}
display(Markdown(
    f"All in wt% of the dry alga. On average over the runs the two orders differ by less than the 3.1 wt% of one measurement. Single runs of the lipid-rich alga at 250 °C move more, and both ways: the distance to the measured value goes "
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
fig.suptitle("Biocrude of pure protein, lipid and carbohydrate: below 3.1 wt% after about 11 min at 350 and 400 °C")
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
    f"{STUDY.fade(350, level=2.0):.1f} min, or {STUDY.fade(350, eq5='aqueous', level=2.0):.1f} with the other Eq. 5: just past the 12 min of the message."))

# %% [markdown]
# For *Nannochloropsis* the 2013 paper already said what happens to the products: at 350 °C, after 20 min, "interconversion
# of the different product fractions dominates, rather than the production of the fractions from the algal biomass"
# (Valdez and Savage 2013, p. 423). Here it means that the starting material is forgotten. The conclusion of the 2014 paper on algae
# "richer in lipids or proteins" (p. 127) comes without a temperature or a time. On its own model it holds at 250 °C, for
# about 30 min at 300 °C and about 11 min at 350 °C.
#
# ### 4. Three algae at 350 and 400 °C
#
# The measurements do show a difference between the algae there.

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, T in zip(axes, (350, 400)):
    calc, meas = STUDY.calc(T), STUDY.measured(T)
    for i, a in enumerate(M.ALGAE):
        ash = 1 - comp[a][3] / 100
        x = i + np.linspace(-0.27, 0.27, 4)
        err = sd[T, a][:, 2] / ash if T == 350 and a != M.NAN else None
        ax.errorbar(x, meas[i, :, 2] / ash, yerr=err, fmt="o", color="k", capsize=3, label="measured" if i == 0 else None)
        ax.plot(x, drawn[T, a][:, 2] / ash, "D", mfc="white", color="0.45", label="calculated, drawn by the paper" if i == 0 else None)
        ax.plot(x, calc[i, :, 2] / ash, "_", ms=13, mew=2.5, color=BLUE, label="calculated here, component order" if i == 0 else None)
    ax.set(title=f"{T} °C", xticks=range(3), xlim=(-0.5, 2.5), ylim=(25, 62))
    ax.set_xticklabels([f"{a}\n({'lipid' if a == M.CPR else 'protein'}-rich)" for a in M.ALGAE], fontsize=8)
axes[0].set_ylabel("biocrude, wt% of the ash-free alga")
axes[1].legend(fontsize=8)
fig.suptitle("The lipid-rich alga gave more biocrude than the model gives it (four times per alga, left to right)")
fig.tight_layout()
plt.show()

rows = []
for a, b in ((M.CPR, M.SCE), (M.CPR, M.NAN), (M.NAN, M.SCE)):
    for basis in ("ash-free", "dry"):
        v = {w: STUDY.pair(a, b, w, basis=basis) for w in ("measured", "drawn", "calculated")}
        rows.append((f"{a} minus {b}", basis, f"{v['measured'][:4].mean():+.1f}", f"{v['measured'][4:].mean():+.1f}",
                     f"{v['measured'].mean():+.1f} ({(v['measured'] > 0).sum()} of 8 positive)", f"{v['drawn'].mean():+.1f} ({(v['drawn'] > 0).sum()} of 8 positive)", f"{v['calculated'].mean():+.1f}"))
table(["biocrude, wt%", "per mass", "measured, 350 °C", "measured, 400 °C", "measured, both", "drawn by the paper", "calculated here"], rows)
RES = {T: (STUDY.drawn(T) - STUDY.measured(T))[:, :, 2].mean(1) for T in (350, 400)}
table(["mean drawn minus measured biocrude, wt% dry", *M.ALGAE], [(f"{T} °C", *(f"{v:+.1f}" for v in RES[T])) for T in RES])
other = M.Study(DATA, M.Config(exchange=0.0))
df = M.fractions(comp[M.CPR]) - M.fractions(comp[M.SCE])
no_ex = [np.mean([M.pure_biocrude(other.m(T), t) @ df for t in M.TIMES[T]]) for T in (350, 400)]
display(Markdown(
    f"Yields of *Nannochloropsis* and all drawn yields are DIGITISED. *C. protothecoides*, rich in lipid, gave on average {D['k8_measured_1']:.1f} and {D['k8_measured_2']:.1f} wt% more than the two protein-rich algae, "
    f"while these two, of nearly the same composition, differ by {STUDY.pair(M.NAN, M.SCE).mean():.1f} wt%. At 350 °C, where the paper prints standard deviations of three runs, the mean difference with *Scenedesmus* is "
    f"{D['pair_350']:.1f} wt% (dry) with a standard error of {D['pair_350_se']:.1f}. The calculated yields show no such difference: {D['k8_drawn_1']:+.1f} and {D['k8_drawn_2']:+.1f} wt%. "
    f"Per dry mass they place *C. protothecoides* below *Nannochloropsis* in every run, and the measurement places it above in every run.\n\n"
    f"The calculated yields come out alike for a simple reason: at 350 and 400 °C the constants of protein and lipid are nearly equal, and the two algae hold nearly the same share of carbohydrate ({M.fractions(comp[M.CPR])[2]:.2f} and "
    f"{M.fractions(comp[M.SCE])[2]:.2f} of the ash-free mass). Without the exchange between biocrude and dissolved products (k3 = k4 = 0), and with all of the ash-free alga as solids at the start, "
    f"*C. protothecoides* minus *Scenedesmus* is {no_ex[0]:+.1f} and {no_ex[1]:+.1f} wt% at 350 and 400 °C: still not the measured {D['k8_measured_1']:+.1f}.\n\n"
    f"Beside the sentence on systematic bias quoted in Background: at 350 and 400 °C the drawn yields lie below the measured biocrude of the lipid-rich alga and above that of the two others on average. "
    f"Three algae do not show that lipid is the cause of the measured difference; the page gives none."))

# %% [markdown]
# ### 5. Does it still not matter in a continuous unit?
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
display(Markdown(
    f"In plug flow the composition no longer matters after 12 min; with strong mixing it does. Most of the spread is carbohydrate that has not reacted yet: at Pe 1 protein and lipid differ by at most {pl:.1f} wt%. "
    f"Two real algae differ by less than the pure classes: by about the spread times the difference of their carbohydrate fractions. At Pe 1 and 350 °C, 3.1 wt% takes a difference of about "
    f"{M.SIGMA / STUDY.tube_spread(350, 1.0):.2f} in carbohydrate fraction. By the same linear kinetics no mixing can make two feeds differ more than they do at their worst moment in the batch."))

# %% [markdown]
# ## Validation
#
# - **Check values.** The table above meets the page's functions with an independent route. The rows `tube_*` use the same
#   closed form as the page; the independent route for the tube is the grid below.
# - **Balance.** The sum of the lumps stays constant: an identity of Eqs. 1 to 6, not a test of the constants. The yields
#   drawn at 400 °C do not have it.
# - **The tube on four grids** against its closed form. First-order upwind should give order 1.

# %%
rows, FEEDS = [], {a: np.r_[100 * M.fractions(comp[a]), 0, 0, 0] for a in (M.CPR, M.SCE)}
for a, x in FEEDS.items():
    for Pe in (100.0, 10.0, 1.0):
        g = STUDY.tube_grid(350, Pe, 10.0, x)
        rows.append((f"{a}, 350 °C, 10 min", f"{Pe:.0f}", *(f"{v:.3f}" for v in g["values"]), f"{g['exact']:.3f}",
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
display(Markdown(
    f"The window for the orders against the closed form, 0.99 to 1.05, was set before this run for the two algae at 10 min: all of them lie inside. Of the 18 pure feeds at 12 min {miss} leave it (orders {pure_o.min():.2f} to {pure_o.max():.2f}): "
    f"a miss of that window, reported as such. Their limits agree with the closed form to better than 1e-4 wt%, which is what the table of section 5 needs (largest gap {pure_gap:.0e}).\n\n"
    f"The four yields drawn for *C. protothecoides* at 400 °C add up to {s400[0]:.1f}, {s400[1]:.1f}, {s400[2]:.1f} and {s400[3]:.1f} wt% at 10 to 40 min (DIGITISED), while Eqs. 1 to 6 conserve the sum; "
    f"the form of Eq. 5 with the carbohydrate constant on the aqueous-phase products gives such a rise. How the drawn yields were computed is not established.\n\n"
    f"**Short times.** The runs start at 10 min. At 400 °C and 1 min the model gives {D['nan_400_1min']:.0f} wt% biocrude for *Nannochloropsis*; the later model of the group, made for short times, predicts up to 46 wt% there "
    f"(Hietala, Faeth and Savage 2016, p. 102). Do not use Table 3 below 10 min."))

# %% [markdown]
# **Claims.** Each number that the page rests on is registered with the check that it must pass, and each check is shown to
# fail under a defect put into the calculation. K1 to K5, K8 and K11 rest on points read from figures. The windows were set
# with planning values known.

# %%
note = "threshold CHOSEN with the planning value known"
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
claims.bound("k9_order", D["k9_order"], min=0.99, max=1.05, basis="theory", note="first-order upwind; the order farthest from 1.02")
claims.bound("k9_gap", D["k9_gap"], max=1e-3, unit="wt%", **B)
claims.bound("k10_plug", D["k10_plug"], max=M.SIGMA, unit="wt%", **B)
claims.bound("k10_mixed", D["k10_mixed"], min=2 * M.SIGMA, unit="wt%", **B)
claims.bound("k11_redraw", D["k11_redraw"], max=0.25, unit="wt%", **B)
claims.bound("sum_of_lumps", ident, max=1e-9, basis="identity", structural=True, note="Eqs. 1 to 6 conserve the sum by construction")
VALUES = ("bound_250", "bound_300", "left_250", "left_300", "slow_rate", "slow_share", "miss_printed_250", "miss_printed_300", "rms_250_component", "rms_250_printed",
          "rms_300_component", "rms_300_printed", "squares_component", "squares_printed", "fade_earliest", "spread_12", "pair_350", "pair_350_se", "nan_400_1min")
for name in VALUES:
    claims.value(name, D[name], rtol=0.005 if name == "bound_250" else 0.02)

# %%
BASE = M.Config()
ROWS = {
    "the two row orders exchanged": (replace(BASE, component="printed", printed="component"),
        ["k1_ratio_250", "k1_ratio_300", "k2_miss_250", "k2_miss_300", "k2_miss_fig2", "k3_rank", "k3_next", "k4_component", "k4_printed", "k7_fade_300", "bound_250",
         "bound_300", "miss_printed_250", "miss_printed_300", "rms_250_component", "rms_250_printed", "rms_300_component", "rms_300_printed", "squares_component", "squares_printed"]),
    "k2p and k2l exchanged in the component order": (replace(BASE, component="component, k2p and k2l exchanged"), ["k2_miss_250", "k2_miss_300", "k3_rank"]),
    "orders ranked at 400 °C only": (replace(BASE, rank_T=(400,)), ["k3_rank", "k3_next"]),
    "measured biocrude of one run only (C. protothecoides, first time)": (replace(BASE, runs="C. protothecoides, first time"), ["k5_max"]),
    "k3 and k4 ten times smaller": (replace(BASE, exchange=0.1), ["k6_latest", "fade_earliest", "spread_12", "nan_400_1min"]),
    "Nannochloropsis minus Scenedesmus in place of the lipid-rich alga": (replace(BASE, pairs=((M.NAN, M.SCE),) * 2), ["k8_measured_1", "k8_measured_2", "pair_350"]),
    "differences per dry mass": (replace(BASE, basis="dry"), ["k8_drawn_1", "k8_drawn_2"]),
    "printed deviations taken as those of a mean": (replace(BASE, replicates=1), ["pair_350_se"]),
    "start taken with the ash": (replace(BASE, start_ash=True), ["left_250", "left_300"]),
    "slow part read from 20 to 30 min": (replace(BASE, slow_window=(20, 30)), ["slow_rate", "slow_share"]),
    "inlet without the dispersion flux, pymrm route only": (replace(BASE, inlet_dispersion=False), ["k9_order", "k9_gap"]),
    "mean time 6 min": (replace(BASE, tube_time=6.0), ["k10_plug"]),
    "Pe 100 in place of Pe 1": (replace(BASE, mixed_Pe=100.0), ["k10_mixed"]),
    "Eq. 5 as printed in the redrawing": (replace(BASE, k11_eq5="printed"), ["k11_redraw"]),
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
for text, name in (("2.7 %", "bound_250"), ("18 %", "left_250"), ("2.2", "spread_12"), ("at most 2", "k2_miss_250"), ("at most 2", "k2_miss_300"),
                   ("at most 12", "k6_latest"), ("7", "k8_measured_1"), ("7", "k8_measured_2"), ("3.9", "rms_250_component"), ("4.8", "rms_250_printed"),
                   ("4.0", "rms_300_component"), ("4.2", "rms_300_printed"), ("0.031", "slow_rate"), ("11", "k6_latest"), ("30", "k7_fade_300")):
    claims.says(text, name)

# %% [markdown]
# ## What pymrm adds
#
# To the kinetics, nothing: six linear equations need a matrix exponential, not a grid. pymrm supplies the tube with axial
# dispersion, with all six lumps coupled in each cell, `find_roots` for the times at which the spread passes a level, and
# `observed_orders` for the grid study. Beyond the paper the page adds the order in which the rows of Table 3 give its
# drawn yields, the time after which the calculated biocrude no longer depends on the composition, and the limit of that statement in a mixed unit.

# %% [markdown]
# ## Reuse
#
# `batch_yields` takes the constants, the three ash-free fractions, the temperature, the time and the start, and uses the
# component order. It raises between the four temperatures (the paper gives no law between its columns) and for fractions
# that do not add to 1, and it warns outside the times of the runs and when the composition no longer matters.

# %%
def show(*args):
    """One call of batch_yields with its warnings as plain text."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            y = M.batch_yields(K, *args)
            print(args, {k: round(v, 1) for k, v in y.items()}, *("\n   warning: " + str(q.message) for q in w))
        except ValueError as e:
            print(args, "\n   raises:", e)


show(0.12, 0.57, 0.31, 250, 20, (86, 0.88, 2.9))      # lipid-rich, start of Table 2
show(0.50, 0.20, 0.30, 350, 20, (80, 5, 5))           # an invented alga: do not rank with this number
show(0.50, 0.20, 0.30, 325, 20, (80, 5, 5))           # no column at 325 °C
show(0.50, 0.20, 0.20, 300, 20, (80, 5, 5))           # fractions add to 0.9

# %% [markdown]
# - **At 250 °C, and at 300 °C below about 30 min**, use the component order and the composition of your alga. You need its
#   own ambient extraction as the start; the paper gives no rule for an alga without one.
# - **At 350 and 400 °C from 12 min on**, the model gives one biocrude yield for every alga with the same start. Between two algae it leaves about the
#   spread times the difference of their carbohydrate fractions. To rank algae there, measure.
# - **In a continuous unit** the same holds only near plug flow. For strong mixing use `tube_exact` or `Tube` with your own
#   mean time and Peclet number.
# - **Do not use it** below 10 min, between the four temperatures, or as evidence that lipid gives more or less biocrude.
#
# Related pages: `C2.8`, `C2.26` and `C2.27` (other lumped kinetics), `B3.12` (another printed reaction table to check before use).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

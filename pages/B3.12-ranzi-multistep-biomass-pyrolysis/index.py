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
# title: "Ranzi, Debiagi and Frassoldati (2017): a biomass pyrolysis scheme with its missing products filled in"
# description: "Five of the 29 rows in the printed reaction table of a 2017 scheme for heated wood and straw do not balance. Completed with terms from other versions of the scheme and two choices of this page, it returns the article's calculated residues of cellulose, hemicellulose and lignin, but fewer than half of the product yields in its Table 2; levoglucosan is among those that differ. For new work take a version that is printed complete."
# categories: [sec:B, struct:S1, tier:T1, data:tier2]
# date: 2026-12-24
# ---
#
# # Ranzi, Debiagi and Frassoldati (2017): a biomass pyrolysis scheme with its missing products filled in
#
# **Catalog ID:** `B3.12` · **Structures:** `S1` · **Tier:** T1
#
# Wood and straw that are heated without air turn into gas, vapours that condense to an oil, and char. Ranzi, Debiagi
# and Frassoldati (2017, "Note I") describe this with 29 first-order reactions. This page types their Table 1, checks the
# element balance of every row, completes the rows that do not close, and compares the result with the numbers and the
# calculated lines of the same article.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.27.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "B3.12-ranzi-multistep-biomass-pyrolysis"  # equals the page directory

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
# Imports. pymrm (in model.py): newton, BlockLayout, checks.observed_orders and checks.find_roots.
# numpy and scipy: LSODA for the second route, the matrix exponential for a batch at constant temperature.
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])


def say(text):
    """Show a sentence written with computed values."""
    display(Markdown(text))


# The status of the added terms stands in one column of one file; the page takes it from here.
ADDED = load_data("added-products.csv", page=PAGE)
STATUS = ADDED.status_2017.iloc[0]
assert all(r.status_2017.startswith(STATUS) for r in ADDED.itertuples() if r.coefficient > 0)

# %%
# The message. Its numbers are checked against the claims at the end of the page.
say("**Do not type Table 1 of Ranzi, Debiagi and Frassoldati (2017), a reaction scheme for wood and straw heated without air, into a reactor model as printed: "
    "five of its 29 rows end in a bare plus sign and do not balance.** For pine heated at 80 K/min to 700 °C the printed rows lose 4.6 of 100 kg without a warning, "
    "while the calculated yields in the article's Table 2 add up to more than 99 kg: the loss is in the printed rows, not in the authors' yields. "
    "This page completes the rows with terms that the same group printed in other versions of the scheme and two small choices of its own; the completed scheme gives "
    "the residues that the article calculates for cellulose, hemicellulose and lignin to within 0.006 of the initial mass, where its curves are flat or fall slowly. "
    "It gives only 23 of the 52 product yields of Table 2 to the printed digit, and levoglucosan (the main sugar in the vapour) is not among them, so do not test a program on that table; "
    "no yield is compared with a measurement here. For new work take a version printed complete, such as the 2018 scheme of the same group "
    "(Table 1 of Debiagi et al., 2018), check that carbon, hydrogen and oxygen balance in every reaction, and name the version with every yield.")

# %% [markdown]
# ## Background
#
# A reactor model for biomass needs to know which products form, how much of each and how fast. The scheme of Note I
# answers this for most woods and straws: the feed is described as a mixture of a few **reference components** (cellulose,
# hemicellulose, three lignins, tannins and triglycerides, moisture), and each of them decomposes on its own.
#
# Four terms are needed to read the tables.
#
# - A **lumped species** stands for a family of molecules and has one formula. `CHAR` is pure carbon, `HMWL` stands for
#   heavy pieces of lignin.
# - **Active cellulose** (`CELLA`) is cellulose that has softened and depolymerised but has lost no mass yet. It turns
#   either into **levoglucosan** (`LVG`), a sugar that is the main vapour from cellulose, or into light products and char.
# - A **trapped** gas, written `G{CH4}`, `G{CO}` and so on in the article ("metaplastic") and `G_CH4` in the code, has formed
#   but still sits in the hot solid. It counts as solid until a slow last reaction releases it.
# - A reaction **closes** when its products hold as much carbon, hydrogen and oxygen as its reactant.
#
# The authors state the limits of their own test: Note I is validated on weight curves of reference species and of two biomasses,
# and it refers to earlier papers and to Note II for comparisons with measured product compositions; it calls the mechanism
# "a rough attempt to describe the complex behavior of pyrolysis products" (p. 2878).
# This page asks a smaller question: can the printed scheme be typed and run, and does it then return the article's own numbers?
#
# Sibling pages: `B3.9` compares competing paths of wood pyrolysis, `B3.7` two competing rates for coal, and `C1.5` treats the
# reporting of rate constants. This page adds a scheme with products, tested for its element balances and against the article that prints it.

# %% [markdown]
# ## The published model
#
# A small sample at one temperature $T(t) = T_0 + \beta t$; every reaction is first order in one solid species (p. 2872):
#
# $$\frac{dm_i}{dt} = \sum_r N_{ir}\,k_r(T)\,m_{s(r)}, \qquad N_{ir} = \nu_{ir}\,\frac{M_i}{M_{s(r)}},\quad N_{s(r)\,r} = -1, \qquad
# k_r = A_r\,T^{n_r}\,e^{-E_r/(RT)}$$
#
# | symbol | meaning | code |
# |---|---|---|
# | $m_i$ | mass of species $i$, kg | the unknown, one block per case |
# | $\nu_{ir}$ | mol of $i$ formed per mol of reactant (the printed coefficients) | `Reaction.products` |
# | $s(r)$ | reactant of reaction $r$ | `Reaction.reactant` |
# | $A_r, n_r, E_r$ | rate constants; $n_r$ is 1 where the article prints $T$ in the prefactor, else 0 | `Reaction.A, .n, .E` |
# | $\beta$ | heating rate, K/min | `Case.beta` |
#
# The **solid residue** is what a balance would weigh: solid species plus trapped gases. Reactions of the vapours in the gas
# phase are the subject of the companion article (Note II) and are not included: all yields here are **primary** yields.
#
# For a cellulose sample two ratios decide the products: $S_1 = k_1/(k_1+k_4)$, the share that becomes active cellulose, and
# $S_2 = k_3/(k_2+k_3)$, the share of active cellulose that becomes levoglucosan (p. 2877). Ash changes them: with
# $AF = \tanh(\mathrm{ash}/2)$, ash in wt %, the article shifts $E_2$, $E_4$ and $E_8$ by $-600$, $-1000$ and $-1000$ cal/mol times $(AF - 0.5)$. Table 1 holds for $AF = 0.5$.

# %% [markdown]
# ## Parameters and assumptions
#
# | quantity | value | origin |
# |---|---|---|
# | reactions and rate constants | 29 rows | Table 1, p. 2875 |
# | feed, 80 K/min, 700 °C | pine and wheat straw | Table 2, p. 2877 (CHOSEN: p. 2876 prints slightly different numbers for the pine; see the readings at the end of Results) |
# | split of the pine lignin | 80 % oxygen-rich, 20 % carbon-rich | p. 2875, applied to the lignin of Table 2 |
# | split of the straw lignin | 0.164 oxygen-rich, 0.025 carbon-rich (mass fractions of the biomass) | p. 2876 |
# | hemicellulose | glucomannan (pine), xylan (straw) | p. 2876 |
# | gas constant $R$ | 1.987 cal/(mol K) | CHOSEN: no value found in Note I or its Supporting Information; the unit of $E$ follows from p. 2877 and the 2015 scheme. Fig. 14 returns with 2.0 (rms gap 0.001) and not with 1.987 (0.011, five times the reading error); the loss and the missing residue of the pine change by less than 0.01 kg (R2), and R1, R4 and the readings table show what else changes |
# | start, end | 300 K, no hold at 700 °C | CHOSEN: no value found in Note I |
# | atomic masses C, H, O | 12.011, 1.008, 15.999 | CHOSEN |
# | lignin samples of Fig. 10 | Table S1 of the Supporting Information, scaled to their sum | CHOSEN: the caption does not say which composition the lines use |
#
# **Basis.** Yields are in kg per 100 kg of initial biomass, ash included, the basis of Table 2. The feed is taken as listed there: pine 99.4 kg
# without ash plus 0.7 kg of ash (100.1 with the rounding of the table), straw 98.1 plus 1.9 kg. Ash takes no part in the reactions.
#
# The added terms of this page come in three classes, by the strength of their evidence:
#
# - **(a)** only carbon is missing, so without changing a printed coefficient only char can close the row, and the coefficient is printed in another scheme of the group: reactions 10 and 17;
# - **(b)** printed in another scheme of the group. Tested on this page and supported: reaction 14 and the char of reaction 9. Tested and not confirmed: the char of reaction 2 (Fig. 7, see R1);
# - **(c)** a **choice of this page**, made to close the balance: the trapped hydrogen added to reaction 2, and the printed coefficient of trapped CO2 in reaction 9, lowered from 0.4 to 0.3.

# %%
# The tables: schemes, formulas, printed yields, drawn lines (all from data/, see The data).
SPECIES = load_data("species.csv", page=PAGE)
FORMULA_TEXT = dict(zip(SPECIES.species, SPECIES.formula))
FORMULAS = {s: M.parse_formula(f) for s, f in FORMULA_TEXT.items()}
T17, T18 = load_data("ranzi2017-table1.csv", page=PAGE), load_data("debiagi2018-as-reprinted-ornl.csv", page=PAGE)
SCHEMES = {"2017": M.scheme_from_table(T17), "2018": M.scheme_from_table(T18)}
TABLES = M.Tables(SCHEMES, FORMULAS, dict(zip(SPECIES.species, SPECIES.phase)), [(int(r.reaction), r.species, r.coefficient) for r in ADDED.itertuples()])
OLD = load_data("group-2014-2015-rows.csv", page=PAGE)
OLD_ROWS = {(int(r.source), int(r.reaction)): M.Reaction(r.reactant, M.parse_products(r.products), float(r.A), float(r.n), float(r.E)) for r in OLD.itertuples()}
RATES_2015 = {k: (k, r.A, r.n, r.E) for (year, k), r in OLD_ROWS.items() if year == 2015}
TABLE2 = load_data("ranzi2017-table2.csv", page=PAGE)
GROUPS = [(r.pine, r.straw) for r in load_data("ranzi2017-table2-totals.csv", page=PAGE).itertuples()]
PRINT = {r.row: (r.pine, r.straw) for r in TABLE2.itertuples()}
tuples = lambda name: [tuple(r) for r in load_data(name, page=PAGE).itertuples(index=False)]
DRAWN = {"7": tuples("ranzi2017-fig7-plateaus.csv"), "8": tuples("ranzi2017-fig8-plateaus.csv"), "10": tuples("ranzi2017-fig10-calc-tg.csv"),
         "12": tuples("ranzi2017-fig12-calc-tg.csv"), "14": tuples("ranzi2017-fig14-left.csv"),
         "steep": [(str(f), *r) for f, *r in tuples("ranzi2017-fig7-fig8-steep.csv")]}
LIGNINS = {r.panel: (("LIGH", r.LIGH), ("LIGO", r.LIGO), ("LIGC", r.LIGC)) for r in load_data("ranzi2017-si-lignins.csv", page=PAGE).itertuples()}
BATCH = load_data("ornl-batch.csv", page=PAGE).set_index("quantity").value
BATCH_FEED = {s: float(BATCH[s]) for s in ("CELL", "GMSW", "LIGC", "LIGH", "LIGO", "TANN", "TGL")}

lab = M.Lab(TABLES)
P = M.Page(lab, {r.row: (r.pine, r.straw) for r in TABLE2.itertuples() if r.kind == "product"}, LIGNINS, DRAWN, RATES_2015, OLD_ROWS[2015, 2].products)

# %% [markdown]
# ## The data
#
# - **Reaction tables**, transcribed from the page images: Table 1 of Note I; the 2018 scheme of the same group (Debiagi et al.), read as reprinted in
#   Table 9 of the report ORNL/TM-2021/2335 and compared with Table 1 of the 2018 article (p. 329), which has the same 32 reactions, products, coefficients and rate constants; and six rows each of the group's 2014 and 2015 schemes, from the Supporting
#   Information of Corbetta et al. (2014) and Debiagi et al. (2015).
# - **Formulas** of the lumped species: Fig. S4 of the Supporting Information of Note I and Table 10 of the ORNL report. A few follow from the compound's name; `data/species.csv` says which.
# - **Table 2** of Note I. Its caption says "Predicted Composition": these are the authors' calculated yields, not measurements.
#   Its totals of gases, condensables and solid residue stand in a file of their own.
# - **Calculated lines** of Figs. 7, 8, 10, 12 and 14, DIGITISED. The symbols in these figures are measurements; this page does not score them.
#   Reading error about 0.002 to 0.003 of the initial mass on the flat parts and about 2 °C on the falling parts.
# - **Check values** from a script that shares no code with this page.
# - **Not used:** Fig. 11 (tannins and triglycerides, whose rows all close), the derivative curves of Fig. 12, the right panel of Fig. 14,
#   the falling dashes of Fig. 10, Fig. 12 outside 540 to 740 °C, and the end of the 1000 K/min line of Fig. 7.
#
# The product lists of reactions 2, 9, 10, 14 and 17 end in a bare plus sign in Table 1, and also in Table S1 of the Supporting Information of Note II, which prints the same scheme.

# %%
for name in ("ranzi2017-table1.csv", "debiagi2018-as-reprinted-ornl.csv", "group-2014-2015-rows.csv", "ranzi2017-fig10-calc-tg.csv"):
    print(cite_data(load_meta(name, page=PAGE)))
print()
for r in T17[T17.open_end == 1].itertuples():
    print(f"{r.reaction:2d} {r.reactant} -> {r.products} +")

# %% [markdown]
# ## PyMRM implementation
#
# The network is linear with coefficients that depend on time only through $T$. `RampMarch` puts all cases (a scheme, a feed, a heating rate) in one
# state vector, one block per case (`BlockLayout`), and takes Crank-Nicolson steps that are uniform in temperature:
#
# $$\left(I - \tfrac{\Delta t}{2} K(T_{new})\right) m_{new} = \left(I + \tfrac{\Delta t}{2} K(T_{old})\right) m_{old}$$
#
# The stoichiometry is one constant matrix; only the rates change from step to step. `pymrm.newton` solves the step; the
# problem is linear, so the first iteration is exact. Runs with 400 and 800 steps are combined by Richardson extrapolation, and the residue curve between the
# 401 common temperatures is a cubic through values and slopes (the slope is known from the equation itself).
#
# There is no space in this model and no boundary condition; an ODE solver does the job as well (it does, in Validation).

# %%
# Before the first result: every row of the independent check table.
CHECK, = M.run_studies(lab, [M.check_rows(P, BATCH_FEED, float(BATCH["T"]), float(BATCH["t"]))])
assert_check_values(CHECK, page=PAGE);

# %%
# All studies of the page. Each is a function of the readings it uses, so that the break table can call it with a defect.
B = M.Reading()                       # the completed 2017 table
PRINTED = replace(B, added=())        # as printed
R2 = replace(B, R=2.0)
CHAR = PRINT["CHAR_WITHOUT_ASH"]
ROWS17 = [(int(r.reaction), r.reactant, r.products, float(r.A), float(r.n), float(r.E_cal_mol)) for r in T17.itertuples()]
ELEMENTS = {q: PRINT[f"CHAR_{q}"] for q in "CHO"}
STUDY = {
    "balance": lambda **k: M.study_balance(P, OLD_ROWS, **k),
    "totals": lambda **k: M.study_totals(**{"rows": GROUPS, **k}),
    "loss": lambda **k: M.study_loss(P, CHAR, ELEMENTS, **k),
    "gas_constant": lambda **k: M.study_gas_constant(P, **k),
    "feed": lambda **k: M.study_feed(P, **k),
    "endings": lambda **k: M.study_endings(P, **k),
    "lines": lambda **k: M.study_lines(P, **k),
    "fit": lambda **k: M.study_fit(P, **k),
    "products": lambda **k: M.study_products(P, **k),
    "branch": lambda **k: M.study_branch(P, **k),
    "single": lambda **k: M.study_single(P, **k),
    "later": lambda **k: M.study_later(P, **k),
    "weight": lambda **k: M.study_weight(P, **k),
    "orders": lambda **k: M.study_orders(P, **k),
    "routes": lambda **k: M.study_routes(P, ROWS17, FORMULA_TEXT, **k),
    "ornl": lambda **k: M.study_ornl(P, BATCH_FEED, float(BATCH["T"]), float(BATCH["t"]), **k),
    "fig14": lambda **k: M.study_fig14(P, **k),
}
RES = dict(zip(STUDY, M.run_studies(lab, [f() for f in STUDY.values()])))
D = {k: v for r in RES.values() for k, v in r.items()}
print(f"{lab.solves} cases solved")

# %% [markdown]
# ## Results
#
# ### R1. The five open rows, and what closes them
#
# Every row of Table 1 is balanced for carbon, hydrogen and oxygen.

# %%
M.print_balance(SCHEMES["2017"], FORMULAS, only_open=True)
CLASS = {"a": "(a) only carbon is missing; printed elsewhere", "b1": "(b) printed elsewhere, tested here", "b2": "(b) printed elsewhere, not confirmed by Fig. 7", "c": "(c) choice of this page"}
tested = {(2, "CHAR"): f"Fig. 7 asks for {D['fit_r2']:.2f} ({D['fit_r2_lo']:.2f} to {D['fit_r2_hi']:.2f}) with Table 1, {D['fit_r2_k23']:.2f} ({D['fit_r2_k23_lo']:.2f} to {D['fit_r2_k23_hi']:.2f}) with k2, k3 of 2015",
          (10, "CHAR"): f"Fig. 10 asks for {D['fit_r10']:.2f} ({D['fit_r10_lo']:.2f} to {D['fit_r10_hi']:.2f})", (17, "CHAR"): f"Fig. 10 asks for {D['fit_r17']:.2f} ({D['fit_r17_lo']:.2f} to {D['fit_r17_hi']:.2f})",
          (14, "ACROL"): f"Table 2 allows {D['acrolein_coeff_lo']:.4f} to {D['acrolein_coeff_hi']:.4f}", (14, "HMWL"): f"Table 2 allows {D['hmwl_coeff_lo']:.4f} to {D['hmwl_coeff_hi']:.4f}", (9, "CHAR"): f"Fig. 8 asks for {D['fit_r9']:.3f}"}
table = "| reaction | missing, % of the reactant's mass | change made here | evidence | scheme that prints it | test on this page | in the 2017 article |\n|---|---|---|---|---|---|---|\n"
for r in ADDED.itertuples():
    table += (f"| {r.reaction} | {D[f'missing_pct_r{r.reaction}']:.2f} | {r.coefficient:g} {r.species} | {CLASS[r.evidence_class]} | {r.printed_in.replace(';', ',')} | {tested.get((r.reaction, r.species), 'none')} | {r.status_2017} |\n")
say(table)
assert D["open_rows"] == ", ".join(str(k) for k in T17.reaction[T17.open_end == 1])
say(f"The {D['closed_printed']} rows that end without a plus sign close; the open ones are {D['open_rows']}, exactly the five that end in a plus sign. With the changes of the table all {D['closed_completed']} close. The added terms are {STATUS}.")
say(f"**Reaction 9 cannot be closed by adding products alone.** With the formulas used here its printed products hold {D['r9_oxygen_excess']:.1f} mol more oxygen than the reactant. The group's 2014 and 2015 schemes print 1.0 CHAR in this row, "
    "with other coefficients for some light products. This page adds that char and lowers the trapped CO2 from 0.4 to 0.3; lowering the free CO2 instead gives the same residue at 700 °C. "
    f"The six rows taken from each of the 2014 and 2015 schemes close ({D['closed_1415']} of {len(OLD_ROWS)}).")
say("**Reaction 17 stands in the 2018 scheme as reaction 18,** with 4.5 CHAR and with 0.6 CH4 + 0.75 C2H4 + 0.5 C2H6 where 2017 prints 1.1 CH4 + C2H4: the same carbon and hydrogen.")
say("**The three char terms of 2014 and 2015 stand in one more print of the group.** Gentile et al. (2017, Chem. Eng. J. 321, 458-473, Appendix B, p. 472) print 0.61, 1 and 5.735 CHAR in the rows that correspond to "
    "reactions 2, 9 and 10. Their row for LIGC has the same products and coefficients that Table 1 prints for reaction 10, and then 5.735 CHAR; its rate constant differs. Their other two rows differ from reactions 2 and 9 in several "
    "products, so they do not show which coefficient of reaction 9 holds the oxygen that is too much. The three rows have the same products and coefficients as those of 2014 and 2015, so they repeat the char terms and do not test them.")

# %% [markdown]
# **How to read the ranges.** Fig. 10 gives the residue of six lignins. The residue is linear in the two char coefficients of
# reactions 10 and 17, so least squares gives the pair that the drawn lines ask for; the range in brackets is what the pair becomes when all readings
# move down or up by the reading error of 0.003. For reaction 14 the range is what the rounding of four printed yields allows.

# %%
say(f"Both printed coefficients of class (a), 5.735 and 4.5, lie near the upper end of their range: they are inside only when the reading error is {D['fit_error_needed']:.4f} or more, and it is 0.002 to 0.003. "
    f"With $R = 2.0$ the best values are {D['fit_r10_R2']:.2f} and {D['fit_r17_R2']:.2f}, and both coefficients lie inside for a reading error of 0.002. The balance fixes the two numbers; Fig. 10 supports them, it does not determine them.")
assert D["row2_differ"] == D["row2_differ_2014"] and all(getattr(SCHEMES["2017"][k], q) == getattr(SCHEMES["2018"][k], q) for k in (2, 3) for q in ("A", "n", "E"))
say(f"**Reaction 2 has more than one possible ending.** The 0.61 CHAR is the coefficient of the 2014 and 2015 schemes, whose row differs from the 2017 row in {D['row2_differ']} of the {D['row2_terms']} printed terms. "
    "The 2018 row, which has the rate constants of 2017, prints 0.66 CHAR. Fig. 7 tests the mass that this reaction leaves: with 0.2 trapped hydrogen "
    f"it asks for {D['fit_r2']:.2f} CHAR ({D['fit_r2_lo']:.2f} to {D['fit_r2_hi']:.2f}) with the constants of Table 1 and for {D['fit_r2_k23']:.2f} ({D['fit_r2_k23_lo']:.2f} to {D['fit_r2_k23_hi']:.2f}) with $k_2$ and $k_3$ of 2015. The 0.61 lies just outside the first range and inside the second, so Fig. 7 does not confirm it. "
    "Trapped hydrogen stands in this row in all three schemes, with 0.05 (2014, 2015) and 0.1 (2018); the 0.2 is a choice.")
print(f"{'ending of reaction 2':36s} {'residue pine':>12s} {'straw':>8s} {'cells of Table 2':>17s} {'H2 pine':>8s} {'CH4 pine':>9s} {'Fig. 7 largest gap':>19s}")
for k, v in D["table"].items():
    print(f"{k:36s} {v['pine']:12.3f} {v['straw']:8.3f} {v['cells']:14d}/52 {v['H2']:8.3f} {v['CH4']:9.3f} {v['fig7'][0]:19.4f}")
say(f"All six endings close the balance. As long as the hydrogen stays trapped (the first three), the residue changes by less than 0.01 kg (here {D['end_trapped_max']:.4f} kg). Table 2 prints 0.0 for free H2 and 0.5 for methane of pine, "
    "which the last three endings miss in at least one column. Fig. 7 alone does not settle it: it sees only the mass that is left, and with the constants of Table 1 its lines lie nearest to the last ending. "
    f"The residue that the printed table misses for pine lies between {D['end_gap_lo']:.2f} and {D['end_gap_hi']:.2f} kg over the six.")

# %% [markdown]
# ### R2. What the open rows cost
#
# Pine and wheat straw at the conditions of Table 2, 80 K/min to 700 °C.

# %%
print(f"{'kg per 100 kg of initial biomass':52s} {'pine':>8s} {'straw':>8s}")
for label, key in (("mass that reaches no product, as printed", "lost"), ("solid residue without ash, as printed", "residue_printed"), ("solid residue without ash, completed", "residue"), ("residue missing from the printed table", "gap")):
    print(f"{label:52s} {D[key + '_pine']:8.2f} {D[key + '_straw']:8.2f}")
print(f"{'Table 2, CHAR (the residue without ash)':52s} {CHAR[0]:8.1f} {CHAR[1]:8.1f}")
print(f"{'Table 2, solid residue WITH ash':52s} {PRINT['RESIDUE_WITH_ASH'][0]:8.1f} {PRINT['RESIDUE_WITH_ASH'][1]:8.1f}")
print(f"{'completed minus CHAR of Table 2':52s} {D['char_diff_pine']:8.2f} {D['char_diff_straw']:8.2f}")
print(f"{'as printed minus CHAR of Table 2':52s} {D['char_diff_printed_pine']:8.2f} {D['char_diff_printed_straw']:8.2f}")
say(f"The program runs without any warning, and {D['lost_pine']:.2f} kg of pine disappear from the mass balance. That number is fixed by the balance: it does not depend on which products are added. "
    f"The part that belongs in the residue, {D['gap_pine']:.2f} kg, does. With $R = 2.0$ instead of 1.987 the two are {D['R2_lost_pine']:.2f} and {D['R2_gap_pine']:.2f} kg.")
say(f"**The residue of Table 2 does not return exactly in either case.** Compare like with like: our residues contain no ash, so they belong beside the row CHAR (19.6 and 19.8), not beside the solid residue (20.3 and 21.7), which contains 0.7 and 1.9 kg of ash. "
    f"The completed scheme is {D['char_diff_pine']:.2f} and {D['char_diff_straw']:.2f} kg too high, the printed one {-D['char_diff_printed_pine']:.2f} and {-D['char_diff_printed_straw']:.2f} kg too low.")
print(f"{'residue without ash, % C / H / O':52s} {'pine':>20s} {'straw':>20s}")
for label, key in (("as printed", "comp_printed"), ("completed", "comp")):
    print(f"{label:52s} " + " ".join(f"{' / '.join(format(D[f'{key}_{a}_{b}'], '.1f') for a in 'CHO'):>20s}" for b in ("pine", "straw")))
print(f"{'Table 2, C, H and O of CHAR':52s} " + " ".join(f"{' / '.join(format(ELEMENTS[a][i], '.1f') for a in 'CHO'):>20s}" for i in (0, 1)))
say(f"**The composition of the residue does not return either.** The completed scheme comes closer to the print than the printed rows in {D['comp_closer']} of the 6 numbers; for the oxygen of the straw the two are equally far away within the rounding of the print.")
say(f"**The article's own yields do not lose this mass.** Gases, condensables and solid residue of Table 2 add up to {D['table2_total_pine']:.1f} kg for the pine and {D['table2_total_straw']:.1f} kg for the straw, per 100 kg.")

# %% [markdown]
# ### R3. The calculated lines of the article
#
# Figs. 7, 8 and 10 of Note I draw the authors' own model for pure cellulose, two hemicelluloses and six lignins. These lines do not depend on how a biomass is
# split into components, so they test the reaction table itself. For the lignins the split of Table S1 is taken.

# %%
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.3))
colours = plt.cm.viridis(np.linspace(0, 0.88, 7))
for i, (b, lo, hi, v) in enumerate(sorted(DRAWN["7"]) + [(1000, None, None, None)]):
    c, q = (M.Case(r, P.feeds["cellulose"], float(b), M.TE_FIG["7"]) for r in (B, PRINTED))
    lab.need([c, q])
    x = np.linspace(200, 500, 400)
    ax[0].plot(x, lab.tg(c, x), color=colours[i], lw=1.4, label=f"{b:g}")
    ax[0].plot(x, lab.tg(q, x), color=colours[i], lw=0.8, ls=":")
    if v is not None:
        ax[0].plot(np.linspace(lo, hi, 4), np.full(4, v), "ko", ms=3.5, mfc="none")
for i, (b, s, v) in enumerate(DRAWN["8"]):
    c, q = (M.Case(r, P.feeds[s], float(b), M.TE_FIG["8"]) for r in (B, PRINTED))
    x = np.linspace(120, 795, 500)
    ax[1].plot(x, lab.tg(c, x), color=colours[i], lw=1.4, label=f"{s}, {b:g}")
    ax[1].plot(x, lab.tg(q, x), color=colours[i], lw=0.8, ls=":")
    ax[1].plot(np.linspace(560, 640, 4), np.full(4, v), "ko", ms=3.5, mfc="none")
for f, s, b, tg, T in DRAWN["steep"]:
    ax[0 if f == "7" else 1].plot(T, tg, "ks", ms=3.5, mfc="none")
for i, (p, c, q) in enumerate(zip(LIGNINS, P.line_cases(B, "10"), P.line_cases(PRINTED, "10"))):
    x = np.linspace(200, 949, 500)
    ax[2].plot(x, lab.tg(c, x), color=colours[i], lw=1.4, label=f"panel {p}")
    ax[2].plot(x, lab.tg(q, x), color=colours[i], lw=0.8, ls=":")
    ax[2].plot([T for a, T, _ in DRAWN["10"] if a == p], [v for a, _, v in DRAWN["10"] if a == p], "ko", ms=3.5, mfc="none")
for a, t, l in zip(ax, ("Cellulose (Fig. 7)", "Hemicelluloses (Fig. 8)", "Lignins, 20 K/min (Fig. 10)"), ("K/min", "K/min", None)):
    a.set(title=t, xlabel="temperature, °C", ylabel="residue / initial mass", ylim=(0, 1.03))
    a.legend(fontsize=7, title=l, title_fontsize=7)
fig.tight_layout()
plt.show()
say("*Solid lines: completed scheme. Dotted: the table as printed. Open symbols: points read from the article's calculated lines (circles on the flat parts, squares where a line falls).*")

# %%
names = {"fig7": "Fig. 7, cellulose, 6 plateaus", "fig8": "Fig. 8, hemicelluloses, 7 plateaus", "fig10": f"Fig. 10, six lignins, {len(DRAWN['10'])} points", "fig12_pine": "Fig. 12, pine", "fig12_straw": "Fig. 12, wheat straw"}
print(f"{'largest gap, fraction of the initial mass':42s} {'completed':>10s} {'as printed':>11s}")
for k, n in names.items():
    print(f"{n:42s} {D[k + '_max']:10.4f} {D[k + '_printed_max']:11.4f}")
say(f"On the flat or slowly falling parts of Figs. 7, 8 and 10 the completed scheme stays within 0.006 (largest gap {D['lines_max']:.4f}); the reading error is 0.002 to 0.003. Those parts are 430 to 498 °C in Fig. 7, 560 to 640 °C in Fig. 8 and the parts of Fig. 10 that are flat or fall slowly, between 434 and 946 °C. "
    f"The falling parts of Figs. 7 and 8 were read at {len(DRAWN['steep'])} points, and the 1000 K/min line of Fig. 7 only there, because it is flat only over its last 10 °C; there the completed scheme is within {np.ceil(D['steep_max'] * 10) / 10:.1f} °C, less than the reading error. With the table as printed the largest gap there is {D['steep_printed_max']:.0f} °C, in the last fall of the hemicellulose lines above 700 °C. "
    f"For the two biomasses of Fig. 12 (540 to 740 °C) the largest gaps are {D['fig12_pine_max']:.4f} and {D['fig12_straw_max']:.4f}.")
say("The thresholds of 0.006 and 0.01 were CHOSEN with the planning values at hand. Figs. 7 and 10 were not used to choose any added term. Fig. 8 was scored for two readings of reaction 9 before the 2014 and 2015 prints were at hand; "
    "the 1.0 CHAR rests on those prints. One curve speaks the other way: the pine line of Fig. 12 lies nearer when nothing is added to reaction 9, but Fig. 8 and the straw line exclude that (table of readings below).")

# %% [markdown]
# ### R4. Table 2, product by product
#
# A cell returns when the computed yield rounds to the printed one, that is, when it lies within 0.05 kg.

# %%
runs = D["tables"]
print(f"{'':10s} {'pine':>31s}   {'straw':>31s}")
print(f"{'product':10s} {'print':>7s} {'Table 1':>11s} {'k2, k3 2015':>11s}   {'print':>7s} {'Table 1':>11s} {'k2, k3 2015':>11s}")
mark = lambda run, s, i: f"{run['y'][i][s]:9.2f}{' *' if abs(run['cells'][s, i]) <= M.HALF else '  '}"
for s in P.products:
    print(f"{s:10s} " + "   ".join(f"{P.products[s][i]:7.1f} {mark(runs['completed'], s, i)} {mark(runs['k23'], s, i)}" for i in (0, 1)))
print("* rounds to the print")
say(f"**Products of lignin and tannin return.** Heavy lignin, acrolein, phenol, anisole, coumaryl alcohol and sinapyl aldehyde return in {D['lignin_cells']} of 12 cells; the closest call, sinapyl aldehyde of pine, has {D['lignin_margin']:.3f} kg to spare. "
    f"This includes the two products added to reaction 14: acrolein {D['acrolein_pine']:.3f} and {D['acrolein_straw']:.3f} kg against 0.3 and 0.2, heavy lignin {D['hmwl_pine']:.3f} and {D['hmwl_straw']:.3f} kg against 0.6 and 0.4. Neither biomass contains triglycerides, the only source of acrolein in the printed rows.")
say(f"**The two products that form from cellulose alone do not return.** Table 1 gives {D['lvg_pine']:.2f} and {D['lvg_straw']:.2f} kg of levoglucosan where Table 2 prints 22.0 and 19.7, and {D['hmfu_pine']:.2f} and {D['hmfu_straw']:.2f} kg of hydroxymethylfurfural against 3.2 and 2.8. No added term enters these four numbers. "
    f"With $k_2$ and $k_3$ of the 2015 scheme (2e6 exp(-19100/RT) and 4 T exp(-10000/RT)) they become {D['lvg_k23_pine']:.2f}, {D['lvg_k23_straw']:.2f}, {D['hmfu_k23_pine']:.2f} and {D['hmfu_k23_straw']:.2f}: all four return. "
    f"Of the 16 ways to take none, some or all of the four cellulose constants from 2015, {D['subsets_returning']} does this, {' and '.join(f'$k_{k}$' for k in D['full'][0])} together; all four together give {D['lvg_k1234_pine']:.2f} kg for pine.")
say(f"With $R = 2.0$ the straw gives {D['lvg_k23_R2_straw']:.2f} kg, just below what rounds to 19.7, so {D['branch_inside_k23_R2']} of the four cells return; the pine keeps 22.0 ({D['lvg_k23_R2_pine']:.2f}).")
say(f"Expressed as one factor on $k_3/k_2$, the four cells need {D['k3k2_lo']:.3f} to {D['k3k2_hi']:.3f}; the 2015 constants give {D['k3k2_2015']:.3f}. This is a comparison. It does not show with which constants Table 2 was made. "
    "The article presents Table 2 as \"the set of volatile species released by the biomass pyrolysis kinetic scheme reported in Table 1\" (p. 2876) and leaves the effect of ash on levoglucosan for a later section. "
    "No other constants for Table 2 were found in the article.")
say(f"**Weight curves say little about this.** The same change of $k_2$ and $k_3$ adds {D['lvg_k23_pine'] - D['lvg_pine']:.1f} kg of levoglucosan for the pine, but moves no point of the residue curve by more than "
    f"{np.ceil(D['curve_cellulose'] * 1e4) / 1e4:.4f} (cellulose) or {np.ceil(D['curve_pine'] * 1e4) / 1e4:.4f} (pine) of the initial mass at 5, 20 and 80 K/min. "
    "The drawn lines do not agree on a side: those of Fig. 7 and of the pine in Fig. 12 lie nearer to the run with the 2015 constants, that of the straw nearer to the run with Table 1 (readings below).")

# %%
say("**Can another choice that the article leaves open give 22.0 kg?** One at a time, for pine:")
for k, v in D["values"].items():
    print(f"  {k:40s} {v:6.2f} kg")
say(f"None reaches 21.9 kg; the largest is {D['single_max']:.2f} kg.")
say(f"**Ash.** Levoglucosan per kg of cellulose in Table 2 is {PRINT['LVG'][0] / PRINT['CELL'][0]:.3f} for pine (0.7 % ash) and {PRINT['LVG'][1] / PRINT['CELL'][1]:.3f} for straw (1.9 % ash). The article's ash rule (p. 2877) would make them differ: it gives {D['lvg_ash_pine']:.2f} and {D['lvg_ash_straw']:.2f} kg here.")

# %%
fig, ax = plt.subplots(figsize=(10.5, 3.9))
x = np.arange(len(P.products))
for j, (k, n, c, m) in enumerate((("completed", "completed, constants of Table 1", "C0", "o"), ("k23", "completed, k2 and k3 of 2015", "C1", "s"))):
    ax.plot(x + 0.16 * (2 * j - 1), [runs[k]["cells"][s, 0] for s in P.products], m, color=c, ms=5, label=n)
ax.axhspan(-M.HALF, M.HALF, color="0.75", alpha=0.6, label="rounds to the print")
ax.set_xticks(x, list(P.products), rotation=70, fontsize=8)
ax.set(ylabel="computed minus Table 2, kg", title="Pine, 80 K/min to 700 °C, per 100 kg of initial biomass")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
near = min(runs["completed"]["cells"], key=lambda q: abs(abs(runs["completed"]["cells"][q]) - M.HALF))
never = [s for s in P.products if all(abs(run["cells"][s, i]) > M.HALF for run in runs.values() for i in (0, 1))]
say(f"Of all 52 cells, {D['cells_completed']} return with the completed table and {D['cells_printed']} with the table as printed; with $k_2$ and $k_3$ of 2015 it is {D['cells_k23']}, and with the 2015 products of reaction 2 as well {D['cells_row2k3']}. The counts are sharp in places: the closest cell of the completed run is {near[0]} of {('pine', 'straw')[near[1]]}, {runs['completed']['margin']:.4f} kg from the limit. In none of these four runs does either cell of {', '.join(f'`{s}`' for s in never)} return.")

# %% [markdown]
# ### R5. The complete 2018 scheme at the same conditions

# %%
say(f"The 2018 scheme has {len(SCHEMES['2018'])} reactions, and {D['closed_2018']} close. At the conditions of Table 2 it gives {D['lvg18_pine']:.2f} kg of levoglucosan for pine and {D['lvg18_straw']:.2f} kg for straw ({D['lvg18_grass']:.2f} kg with its own grass hemicellulose). "
    f"The completed 2017 table gives {D['lvg_pine']:.2f} kg for the pine. In the 2018 scheme hemicellulose forms levoglucosan too (its reaction 8); in the 2017 table only cellulose does. The levoglucosan yield belongs to the version of the scheme, so name the version with it.")

# %% [markdown]
# ### Readings
#
# Every choice above, scored on the same numbers. LVG is levoglucosan (kg); "cells" counts the cells of Table 2 out of 52; the last columns are the largest gaps to the drawn lines.

# %%
add = P.without
K1234 = tuple(RATES_2015[k] for k in (1, 2, 3, 4))
READINGS = {
    "completed table (baseline)": B, "as printed": PRINTED, "R = 2.0": R2, "start at 273.15 K": replace(B, T0=273.15),
    "nothing added to reaction 9": replace(B, added=add(9)),
    "reaction 9: 0.9 CHAR, CO2 as printed": replace(B, added=add(9) + ((9, "CHAR", 0.9),)),
    "reaction 9: 0.1 less free CO2": replace(B, added=add(9) + ((9, "CHAR", 1.0), (9, "CO2", -0.1))),
    "reaction 9: 1.1 CHAR, 0.2 less CO": replace(B, added=add(9) + ((9, "CHAR", 1.1), (9, "CO", -0.2))),
    "reaction 2: free H2": replace(B, added=add(2) + M.ENDINGS["0.61 CHAR + 0.2 H2"]),
    "k2, k3 of 2015": replace(B, rates=P.k23), "k2, k3 of 2015, R = 2.0": replace(B, rates=P.k23, R=2.0), "k2, k3, products of 2015 in r2": replace(B, rates=P.k23, added=P.row2_of_2015()),
    "k1 to k4 of 2015": replace(B, rates=K1234)}
got = M.run_studies(lab, [P.table2(r) for r in READINGS.values()] + [P.lines(r) for r in READINGS.values()] + [P.table2(B, pine="pine_p2876")])
n = len(READINGS)
print(f"{'reading':38s} {'LVG pine':>8s} {'straw':>6s} {'residue':>8s} {'cells':>5s} {'rms':>6s} | {'Fig. 7':>7s} {'Fig. 8':>7s} {'Fig. 10':>7s} {'12 pine':>7s} {'12 straw':>8s}")
row = lambda k, t: f"{k:38s} {t['y'][0]['LVG']:8.2f} {t['y'][1]['LVG']:6.2f} {t['residue'][0]:8.2f} {t['inside']:5d} {t['rms']:6.3f} |"
for k, t, g in zip(READINGS, got[:n], got[n:]):
    print(row(k, t) + " " + " ".join(f"{g[f][0]:7.4f}" for f in ("7", "8", "10", "12pine", "12straw")))
print(row("pine composition of p. 2876", got[-1]) + " (not run for the figures)")
say(f"With the pine composition of p. 2876 the loss is {D['lost_p2876']:.2f} kg; levoglucosan with $k_2$ and $k_3$ of 2015 is then {D['lvg_k23_p2876']:.2f} kg and phenol {D['phenol_p2876']:.2f} kg, which do not round to the print (22.0 and 1.9).")
say("Fig. 8 separates 1.0 CHAR in reaction 9 from 0.9 and from 1.1. It cannot tell whether the oxygen in excess sits in the free or in the trapped CO2. The verdicts of R3 also hold with $R = 2.0$.")

# %% [markdown]
# ## Validation
#
# - **Two codes.** The march and an own network in moles, integrated with LSODA, which reads the typed table itself and shares no assembly code with the march.
#   The typed table is common to both. The element balance tests its coefficients; the drawn lines of R3 test the rates that move the weight.
# - **Check table.** All rows agree before the first result. They come from LSODA, a quadrature for the cellulose branch and a matrix exponential, not from the scheme of this page.
# - **Order of the march.** Self-convergence from 200, 400 and 800 steps, for four products and both schemes.
# - **Mass.** With the completed table the masses of all species add up to the feed. This holds by construction once every row closes.

# %%
own = D["own"]
print(f"{'LSODA in moles':34s} {'pine':>9s} {'straw':>9s}")
for label, key, q in (("mass out, as printed", "printed", "total"), ("residue, as printed", "printed", "residue"), ("residue, completed", "completed", "residue"), ("levoglucosan, completed", "completed", "LVG")):
    print(f"{label:34s} {own[key, 'pine'][q]:9.4f} {own[key, 'straw'][q]:9.4f}")
say(f"The largest relative gap between the two codes, over all products and residues of the four runs, is below 1e-6 (here {D['route_gap']:.1e}). The observed orders lie between {D['order_min']:.3f} and {D['order_max']:.3f}, and round-off is less than 1e-3 of the finest difference. "
    f"The feed is recovered to better than 1e-9 kg (here {D['closure_max']:.0e}).")

# %% [markdown]
# ### Claims and break rows
#
# Every number that the page states is registered with a tolerance or a bound. The break table then runs the same studies with one defect each and shows which claims fail.
# Verdict thresholds (0.006, 0.01, 0.03, 0.05 kg, 21.9 kg, 3 kg, 3 °C) are CHOSEN; all but the last were set with planning values known.

# %%
VALUE = {  # name: (relative tolerance, unit)
    **{f"missing_pct_r{k}": (1e-6, "%") for k in (2, 9, 10, 14, 17)}, "r9_oxygen_excess": (1e-6, "mol/mol"),
    **{f"{q}_{b}": (5e-3, "kg/100 kg") for q in ("lost", "gap", "residue", "residue_printed", "char_diff", "char_diff_printed") for b in ("pine", "straw")},
    **{f"{q}_{a}_{b}": (2e-3, "% of the residue") for q in ("comp", "comp_printed") for a in "CHO" for b in ("pine", "straw")},
    "table2_total_pine": (1e-6, "kg/100 kg"), "table2_total_straw": (1e-6, "kg/100 kg"), "lost_p2876": (2e-3, "kg/100 kg"), "lvg_k23_p2876": (2e-3, "kg/100 kg"), "phenol_p2876": (5e-3, "kg/100 kg"),
    **{f"fit_r2{t}{e}": (0.01, "mol/mol") for t in ("", "_k23") for e in ("", "_lo", "_hi")}, "fit_error_needed": (0.02, "-"), "fit_r10_R2": (5e-3, "mol/mol"), "fit_r17_R2": (0.01, "mol/mol"),
    "R2_lost_pine": (1e-3, "kg/100 kg"), "R2_gap_pine": (1e-3, "kg/100 kg"), "end_gap_lo": (0.01, "kg/100 kg"), "end_gap_hi": (0.01, "kg/100 kg"),
    **{f"{f}_printed_max": (0.02, "-") for f in ("fig7", "fig8", "fig12_pine", "fig12_straw")},
    "steep_printed_max": (0.02, "°C"), "fit_r10": (0.01, "mol/mol"), "fit_r10_lo": (0.01, "mol/mol"), "fit_r10_hi": (0.01, "mol/mol"), "fit_r17": (0.02, "mol/mol"), "fit_r17_lo": (0.02, "mol/mol"), "fit_r17_hi": (0.02, "mol/mol"), "fit_r9": (0.01, "mol/mol"),
    **{f"{q}_{b}": (5e-3, "kg/100 kg") for q in ("acrolein", "hmwl") for b in ("pine", "straw")}, **{f"{q}_coeff_{e}": (5e-3, "mol/mol") for q in ("acrolein", "hmwl") for e in ("lo", "hi")},
    **{f"{q}_{b}": (2e-3, "kg/100 kg") for q in ("lvg", "hmfu", "lvg_k23", "hmfu_k23", "lvg_k23_R2", "lvg_ash") for b in ("pine", "straw")}, "lvg_k1234_pine": (2e-3, "kg/100 kg"),
    "k3k2_lo": (2e-3, "-"), "k3k2_hi": (2e-3, "-"), "k3k2_2015": (1e-6, "-"), "rate_max_per_cellulose": (2e-3, "-"),
    **{f"lvg18_{b}": (2e-3, "kg/100 kg") for b in ("pine", "straw", "grass")},
    "ornl_solids": (2e-3, "wt %"), "ornl_solids_100": (2e-3, "wt %"), "fig14_rms": (0.02, "-"), "fig14_rms_R2": (0.02, "-"),
}
BOUND = {  # name: (min, max, basis)
    "closed_residual_max": (None, 1e-9, "identity"), "loss_min": (3.0, None, "chosen"), "closure_max": (None, 1e-9, "identity"), "end_trapped_max": (None, 0.01, "chosen"),
    "fig7_max": (None, 0.006, "chosen"), "fig8_max": (None, 0.006, "chosen"), "fig10_max": (None, 0.006, "chosen"), "lines_max": (None, 0.006, "chosen"), "fig10_printed_max": (0.03, None, "chosen"),
    "fig12_pine_max": (None, 0.01, "chosen"), "fig12_straw_max": (None, 0.01, "chosen"), "steep_max": (None, 3.0, "chosen"), "fit_r10_margin": (0.0, None, "chosen"), "fit_r17_margin": (0.0, None, "chosen"), "fit_r9_dev": (None, 0.03, "chosen"),
    "fit_error_needed_R2": (None, 0.002, "chosen"), "R2_change_max": (None, 0.01, "chosen"), "table2_total_min": (99.0, None, "chosen"),
    "lignin_margin": (0.0, None, "chosen"), "single_max": (None, 21.9, "chosen"), "curve_cellulose": (None, 0.006, "chosen"), "curve_pine": (None, 0.003, "chosen"),
    "order_min": (1.95, 2.05, "theory"), "order_max": (1.95, 2.05, "theory"), "order_roundoff": (None, 1e-3, "chosen"), "route_gap": (None, 1e-6, "tolerance"),
}
EXACT = {  # name: name of its margin
    "open_rows": None, "closed_printed": None, "closed_completed": None, "closed_2018": None, "closed_1415": None, "lignin_cells": "lignin_margin", "cells_completed": "cells_margin", "cells_printed": "cells_margin",
    "cells_k23": "cells_margin", "cells_row2k3": "cells_margin", "branch_inside_t1": "branch_margin_t1", "branch_inside_k23": "branch_margin_k23", "subsets_returning": "subset_margin",
    "branch_inside_k23_R2": "branch_margin_k23_R2", "row2_terms": None, "row2_differ": None, "comp_closer": "comp_closer_margin",
}
for k, (rtol, unit) in VALUE.items():
    claims.value(k, float(D[k]), rtol=rtol, unit=unit)
NOTE = {"steep_max": "CHOSEN before the comparison was run; the reading error is about 2 C", "order_roundoff": "round-off estimate from the machine precision, not from the model"}
for k, (lo, hi, basis) in BOUND.items():
    claims.bound(k, float(D[k]), min=lo, max=hi, basis=basis, structural=k == "order_roundoff", note=NOTE.get(k, "threshold CHOSEN with planning values known" if basis == "chosen" else None))
for k, m in EXACT.items():
    v = D[k] if isinstance(D[k], str) else int(D[k])
    claims.exact(k, v, **({} if m is None else {"margin": float(D[m]), "min_margin": 1e-5}))

# %%
s17, s18 = SCHEMES["2017"], SCHEMES["2018"]
edit = lambda *e: replace(B, edits=tuple(e))
rate = lambda k, x, s=s17: (k, s[k].A * x, s[k].n, s[k].E)
ALL4 = K1234
part = lambda *keep: tuple(a for a in TABLES.added if a[0] in keep)
BREAKS = [  # (row, study, defect, claims it should fail)
    ("reaction 16 typed with 1 G{COH2} instead of 2", "balance", dict(edits17=((16, "G_COH2", 1.0),)), "open_rows closed_printed closed_completed closed_residual_max"),
    ("half the CO in reactions 2, 10, 14 and 17", "balance", dict(edits17=((2, "CO", 0.305), (10, "CO", 0.16), (14, "CO", 0.325), (17, "CO", 1.3))), "missing_pct_r2 missing_pct_r10 missing_pct_r14 missing_pct_r17"),
    ("reaction 9 typed with 0.3 G{CO2}", "balance", dict(edits17=((9, "G_CO2", 0.3),)), "r9_oxygen_excess missing_pct_r9"),
    ("acrolein left out of reaction 14", "balance", dict(added=tuple(a for a in TABLES.added if a[1] != "ACROL")), "closed_completed"),
    ("2018 scheme, reaction 15 without acrolein", "balance", dict(edits18=((15, "ACROL", 0.0),)), "closed_2018 closed_residual_max"),
    ("2015 scheme, char of its HCE2 row 0.9", "balance", dict(edit15={(2015, 9): {"CHAR": 0.9}}), "closed_1415"),
    ("reaction 2 typed with 0.31 CO and without G{CH4}", "balance", dict(edits17=((2, "CO", 0.31), (2, "G_CH4", 0.0))), "row2_terms row2_differ"),
    ("CHAR typed in place of the solid residue with ash", "totals", dict(rows=GROUPS[:2] + [CHAR]), "table2_total_pine table2_total_straw table2_total_min"),
    ("only what is added to 2, 9 and 14 left out", "loss", dict(partial=part(10, 17)), "lost_pine lost_straw gap_pine gap_straw residue_printed_pine residue_printed_straw char_diff_printed_pine char_diff_printed_straw loss_min comp_closer " + " ".join(f"comp_printed_{a}_{b}" for a in "CHO" for b in ("pine", "straw"))),
    ("nothing added to reactions 10 and 17", "loss", dict(base=replace(B, added=part(2, 9, 14))), "residue_pine residue_straw char_diff_pine char_diff_straw closure_max " + " ".join(f"comp_{a}_{b}" for a in "CHO" for b in ("pine", "straw"))),
    ("R = 1.987 where 2.0 is meant", "gas_constant", dict(R=M.R_CAL), "R2_lost_pine R2_gap_pine"),
    ("R = 2.1 where 2.0 is meant", "gas_constant", dict(R=2.1), "R2_lost_pine R2_gap_pine R2_change_max"),
    ("pine of Table 2 where that of p. 2876 is meant", "feed", dict(feed="pine"), "lost_p2876 lvg_k23_p2876 phenol_p2876"),
    ("free H2 counted as trapped", "endings", dict(trapped=M.TRAPPED + ("0.61 CHAR + 0.2 H2",)), "end_trapped_max"),
    ("k2 and k3 of 2015 in all endings", "endings", dict(base=replace(B, rates=P.k23)), "end_gap_lo end_gap_hi"),
    ("nothing added to reaction 2", "lines", dict(base=replace(B, added=add(2))), "fig7_max lines_max fig12_straw_max"),
    ("nothing added to reaction 9", "lines", dict(base=replace(B, added=add(9))), "fig8_max lines_max fig12_straw_max"),
    ("nothing added to reaction 10", "lines", dict(base=replace(B, added=add(10))), "fig10_max lines_max fig12_pine_max"),
    ("nothing added to reaction 17", "lines", dict(base=replace(B, added=add(17))), "fig10_max lines_max"),
    ("k1 and k5 halved", "lines", dict(base=replace(B, rates=(rate(1, 0.5), rate(5, 0.5)))), "steep_max"),
    ("printed table with the additions to 2, 9 and 10", "lines", dict(printed=replace(B, added=part(2, 9, 10))), "fig7_printed_max fig8_printed_max fig10_printed_max fig12_pine_printed_max fig12_straw_printed_max steep_printed_max"),
    ("char of reaction 13 typed 5.75", "fit", dict(base=edit((13, "CHAR", 5.75))), "fit_r10 fit_r10_lo fit_r10_hi fit_r10_margin fit_error_needed"),
    ("char of reaction 14 typed 4.00", "fit", dict(base=edit((14, "CHAR", 4.0))), "fit_r17 fit_r17_lo fit_r17_hi fit_r17_margin"),
    ("G{CH4} of reaction 2 typed 0.2", "fit", dict(base=edit((2, "G_CH4", 0.2))), "fit_r2 fit_r2_lo fit_r2_hi fit_r2_k23 fit_r2_k23_lo fit_r2_k23_hi"),
    ("R = 1.987 where 2.0 is meant, in the fit", "fit", dict(R=M.R_CAL), "fit_r10_R2 fit_r17_R2 fit_error_needed_R2"),
    ("G{CH4} of reaction 9 typed 0.15", "fit", dict(base=edit((9, "G_CH4", 0.15))), "fit_r9 fit_r9_dev"),
    ("0.2 acrolein and 0.05 heavy lignin in reaction 14", "products", dict(base=replace(B, added=add(14) + ((14, "ACROL", 0.2), (14, "HMWL", 0.05)))), "acrolein_pine acrolein_straw hmwl_pine hmwl_straw acrolein_coeff_lo acrolein_coeff_hi hmwl_coeff_lo hmwl_coeff_hi lignin_cells lignin_margin cells_completed"),
    ("k15 halved", "products", dict(base=replace(B, rates=(rate(15, 0.5),))), "lignin_cells lignin_margin cells_completed cells_printed cells_k23 cells_row2k3"),
    ("k14 halved and 5 % less LIG from reaction 14", "products", dict(base=replace(B, rates=(rate(14, 0.5),), edits=((14, "LIG", 0.855),))), "lignin_margin"),
    ("k3 of 2015 already in Table 1", "branch", dict(base=replace(B, rates=(RATES_2015[3],))), "lvg_pine lvg_straw hmfu_pine hmfu_straw lvg_ash_pine lvg_ash_straw k3k2_2015"),
    ("k2 and k3 of 2015 already in Table 1", "branch", dict(base=replace(B, rates=P.k23)), "branch_inside_t1 lvg_pine"),
    ("k2 of 2015 only", "branch", dict(k23=(RATES_2015[2],)), "lvg_k23_pine lvg_k23_straw hmfu_k23_pine hmfu_k23_straw lvg_k23_R2_pine lvg_k23_R2_straw branch_inside_k23 branch_inside_k23_R2"),
    ("all four constants of 2015", "branch", dict(k23=ALL4), "lvg_k23_pine branch_inside_k23"),
    ("2015 scheme typed with k3 = 3.3 T", "branch", dict(k15={**RATES_2015, 3: (3, 3.3, 1, 10000)}), "subsets_returning lvg_k1234_pine k3k2_2015"),
    ("k1 halved", "branch", dict(base=replace(B, rates=(rate(1, 0.5),))), "k3k2_lo k3k2_hi"),
    ("k3 of 2015 in every single choice", "single", dict(base=replace(B, rates=(RATES_2015[3],))), "single_max rate_max_per_cellulose"),
    ("2018 scheme with k2 and k3 of 2015", "later", dict(rates=P.k23), "lvg18_pine lvg18_straw lvg18_grass"),
    ("k2 = 1e9 exp(-30000/RT), k3 = 4 T exp(-10000/RT)", "weight", dict(rates=((2, 1e9, 0, 30000), (3, 4.0, 1, 10000))), "curve_cellulose curve_pine"),
    ("implicit weight 0.55 instead of 0.5", "orders", dict(theta=0.55), "order_min order_max"),
    ("k3 with T frozen at 650 K, in the march only", "routes", dict(march=replace(B, rates=((3, 3.3 * 650, 0, 10000),))), "route_gap"),
    ("prefactor of reaction 17 of the 2018 scheme times 10", "ornl", dict(factor=10.0, big=1.0), "ornl_solids ornl_solids_100"),
    ("Fig. 14 with the constants of 2015", "fig14", dict(rates=tuple(RATES_2015[k][1:] for k in (2, 3))), "fig14_rms fig14_rms_R2"),
]
claims.define_rows([r for r, *_ in BREAKS])
broken = M.run_studies(lab, [STUDY[s](**d) for _, s, d, _ in BREAKS])
caught = set()
print(f"{'defect':58s} claims that fail (value with the defect)")
for (row, study, _, targets), res in zip(BREAKS, broken):
    hits = []
    for t in targets.split():
        v = res[t]
        if claims.breaks(row, t, v if isinstance(v, str) else (int(v) if t in EXACT else float(v))):
            caught.add(t)
            hits.append(f"{t} {v if isinstance(v, str) else format(float(v), '.4g')}")
        else:
            hits.append(f"[{t} holds: {v}]")
    print(f"{row:58s} " + "; ".join(hits))
print(f"\n{len(BREAKS)} rows; claims without a failing row:", ", ".join(sorted(set(claims.metrics) - caught)) or "none")

# %% [markdown]
# `order_roundoff` is structural: it is an estimate from the machine precision that says the differences behind the orders are not noise.

# %% [markdown]
# ## What pymrm adds
#
# Little. The model is a set of linear ordinary differential equations, and `scipy.integrate.solve_ivp` solves it as well; the second route of this page does so.
# pymrm supplies the bookkeeping of many cases in one system (`BlockLayout`), the step solver (`newton`, one linear solve per step) and the checks (`checks.observed_orders`,
# `checks.find_roots`). What the page adds to Note I is the balance of its table, the completed rows with the evidence for each, and the comparison with the article's own numbers and lines.
# The comparison of the model with measured weight curves is the authors' and is not repeated.

# %% [markdown]
# ## Reuse
#
# **Balance a scheme before you run it.** `print_balance` takes any table of reactions and formulas; a species without a formula stops it. It is run here on the 2017 table as printed,
# the completed one, the 2018 one, and the completed one with one wrong coefficient.

# %%
wrong = TABLES.scheme(edit((13, "CHAR", 5.75)))
for label, s in (("2017, as printed", SCHEMES["2017"]), ("2017, completed", TABLES.scheme(B)), ("2018, as reprinted by ORNL", SCHEMES["2018"]), ("completed, with 5.75 instead of 6.75 CHAR in reaction 13", wrong)):
    print(f"\n{label}")
    M.print_balance(s, FORMULAS, only_open=True)

# %%
say("- **A closed balance is only the first check.** It finds a missing or a single wrong coefficient, but not a wrong rate constant, not two products with the same formula that are exchanged (acetic acid and hydroxyacetaldehyde), and it says nothing about the yields. This page scores no scheme on a measured product yield. The yields are primary ones: the gas-phase reactions of the companion article are not included.\n"
    f"- **If you need the 2017 scheme**, for example to compare with work that used it, take the completed table (`TABLES.scheme(M.Reading())`) and say that five rows were completed as on this page. Test your program on the residues of Figs. 7, 8 and 10, not on Table 2: only {D['cells_completed']} of its 52 product yields return, and for the levoglucosan of the pine Table 1 gives {D['lvg_pine']:.1f} kg here, not 22.0.\n"
    f"- **For new work** take a scheme that is printed complete, and name its version. The 2018 scheme is one: Table 1 of the article (Debiagi et al., 2018, p. 329). A hyphen at the end of a line in that table is a line break, not a minus sign. `data/debiagi2018-as-reprinted-ornl.csv` has the same 32 rows. The article says (p. 328) that its Supplemental Material holds the scheme in CHEMKIN format; that file was not read here. At the conditions of Table 2 it gives {D['lvg18_pine']:.1f} kg of levoglucosan for the pine, where the completed 2017 table gives {D['lvg_pine']:.1f}.\n"
    "- **Do not test a typed 2018 scheme on the batch run of the ORNL report** (pp. 30 to 32: 27 wt % total solids at 773.15 K after 20 s). "
    f"With the feed `Residues` of its Table 15, its Table 9 as printed gives {D['ornl_solids']:.1f} wt % here; with a hundred times the printed prefactor of reaction 17 it gives {D['ornl_solids_100']:.1f} wt %. This is a comparison; the cause is not established. "
    "Table 9 prints 8.3 × 10⁻² $T$ for reaction 17, and so does Table 1 of the 2018 article. The 2015 and 2017 schemes print it too for this reaction (16 in 2017). Keep that value. "
    "The report goes on with faster release rates for the trapped gases, because the total solids then come closer to the char yield of about 15 wt % that it quotes from the NREL reactor (pp. 31 and 32); check them against your own char data.\n"
    "- **The authors' current scheme** is public: https://github.com/CRECKMODELING/Kinetic-Mechanisms, `Solid-Phase/Biomass/Solid_only/BIO.solid`, commit 90645ac7cccb8601ee3771465a142f29642966e0 (27 February 2025). It is not evaluated on this page.\n"
    "- **Another biomass, heating rate or scheme:** `M.Case(reading, feed, beta, TE)` with the feed as ((species, mass), ...), `beta` in K/min and `TE` in K, not °C (a wrong unit gives no error); then `lab.need([case])` and `lab.final(case)`. `Reading` replaces rate constants, coefficients or added terms. The march was compared with LSODA from 0.1 to 100 000 K/min for both schemes with another feed that also holds triglycerides. A feed name that no reaction consumes stops with an error.\n"
    "- **Related pages:** `B3.9` (competing paths in wood pyrolysis), `B3.7` (two competing rates, fitted to weight loss), `C1.5` (reporting rate constants).")

# %%
# Numbers written as text in this page, README.md, meta.yaml and models.yaml, each checked against its claim.
SAYS = {"closed_completed": ["29"], "cells_completed": ["23"], "lost_pine": ["4.6"], "table2_total_min": ["more than 99"], "lines_max": ["below 0.006"], "fig14_rms": ["0.011"], "fig14_rms_R2": ["0.001"], "R2_change_max": ["less than 0.01"]}
for name, literals in SAYS.items():
    for literal in literals:
        claims.says(literal, name)
print(f"{lab.solves} cases solved")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

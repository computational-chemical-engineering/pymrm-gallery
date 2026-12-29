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
# title: "Yagi and Kunii's effective conductivity: four mechanisms without flow, and the one Table 3 cannot test"
# description: "The 1957 packed-bed conductivity model: its Table 3 recomputed from the authors' own figures, the one radiation term that table cannot test, and the bias of the authors' data reduction for the mean bed temperature they define."
# categories: [sec:A, struct:S6, tier:T0, data:tier2, phase:gas-solid]
# date: 2026-08-05
# ---
#
# # Yagi and Kunii's effective thermal conductivity
#
# **Catalog ID:** `A3.12` · **Structures:** `S6` · **Tier:** T0
#
# **Equation (15) of Yagi and Kunii predicts the stagnant conductivity $k_e^0$ of a packed
# bed from four mechanisms: conduction through the solid, in series with the gas film and the
# solid-to-solid radiation at the contacts, plus radiation from void to void. With the film
# thickness $\varphi$ read from the authors' own Figures 9 and 10, and line A of Figure 9
# assigned by this page to the granular solids, it returns the calculated column of their
# Table 3 to a mean of 3.5 <!-- claim: table3_lines_vs_calcd_mean_abs_pct --> %; that column itself lies
# 15.3 <!-- claim: paper_calcd_vs_exp_mean_abs_pct --> % from the measurements in the same table on average,
# and 52.0 <!-- claim: paper_calcd_vs_exp_worst_abs_pct --> % at worst. Table 3 cannot test the term for radiation
# from solid to solid, which carries at most 5.3 <!-- claim: table3_hrs_share_max_pct --> % of $k_e^0$
# on its rows with a measurement and a particle diameter. The iron spheres of Figure 13 do
# need that term, provided $\beta$ stays at or below 1, the paper's own bound. The authors'
# data reduction plots a bed of iron spheres that obeys Equation (15) exactly
# 6.2 <!-- claim: reduction_bias_min_pct --> to 7.6 <!-- claim: reduction_bias_max_pct --> % too high at the
# temperature drops of Figure 12.**
#
# A packed bed conducts heat by several routes at once. Equation (15) puts conduction through
# the solid in series with two parallel paths at the contact points, the thin gas film and
# radiation from solid surface to solid surface, and adds radiation from void to void. Once gas
# flows, Equation (6) adds lateral mixing, after Ranz. The authors start from earlier theoretical
# studies and say that their equations are simpler (page 373). `A3.13` treats the formula of
# Zehner and Schlünder, which has a unit cell.
#
# That structure sets the honest question for this page. **A model built from
# several mechanisms is only as good as the range over which each term has been exercised.** If every
# number the model was checked against sits where one of the terms is negligible,
# the coefficient in front of that term is not evidence-backed, and a reader has no
# way to tell from the printed comparison. Section
# [Which mechanisms the data actually exercise](#which-mechanisms-the-data-actually-exercise)
# measures exactly that.
#
# ## Three kinds of result, kept apart
#
# The paper's own abstract announces three distinct pieces of work, and the gallery
# requires that **measurement** and **the authors' own computed output** never be
# blurred. This paper needs a third label as well:
#
# | | what it is | where | this page's label |
# |---|---|---|---|
# | **Theory** | Equations (1)–(19), derived from a picture of seven mechanisms, the seventh being Ranz's lateral mixing | journal pages 374–376 | *reproduced*, re-derived and cross-checked against its own printed limits |
# | **Other people's data, re-analysed** | Table 1 ($\alpha\beta$ from flow experiments) and Table 3 (20 rows of $k_e^0/k_g$, measured elsewhere, beside Yagi & Kunii's calculated value) | pages 373, 377 | *third-party measurement + the authors' reduction of it* |
# | **The authors' own measurements** | air over iron spheres, porcelain, cement clinker, insulating firebrick, Raschig rings, 0–1000 °C | **Figures 13–17 only**, as plotted points | Figure 13 *read*, Figures 14–17 *not read*, see below |
#
# Yagi & Kunii's own measurements exist **only as plotted points**; a footnote says the
# complete tabular material was deposited as document 5305 with the American
# Documentation Institute, and that deposit is not in hand. The page reads the points of
# one figure, the iron spheres of Figure 13, because they decide whether the
# solid-to-solid radiation term is needed. Two readings of them agree within the reading error stated in
# the sidecar of the markers, but no maintainer has reviewed the digitisation. **The measured points of Figures
# 14 to 17 are not read, and this page makes no claim about them.**
#
# What *is* printed for those beds is Table 4, every parameter Equation (15)
# needs, so the paper's own **calculated** curves can be reproduced, and several of
# the conclusions the authors draw from those figures are stated in the text as
# numbers and can be checked. That is what section [Results](#results) does. Besides
# the points of Figure 13, three things are read off the figures, all deliberately narrow:
#
# - the **ends of the smooth lines each of Figures 13–17 labels "THEORETICAL" or
#   "CALCD."**, the authors' own computed output, not their data. Section
#   [The curves the authors drew](#the-curves-the-authors-drew) compares them with
#   Equation (15) evaluated here, which is the only quantitative evidence on this
#   page about the emissivity the paper never prints.
# - the **two endpoints of each of Figure 12's five temperature profiles**, which fix
#   the temperature drop the apparatus actually ran. Nothing on this page uses that
#   figure's interior markers or its unlabelled abscissa.
# - the **straight lines of Figures 9 and 10**, which give the film thickness $\varphi$ as a
#   function of the voidage and of the fluid. With them Table 3 can be recomputed.
#
# Reading a curve's ordinate off a labelled tick ladder is not the same act as
# extracting a scatter of measured points, and the datasets say so in their
# sidecars.
#
# **Ranz is cited, not consulted.** Equation (1), the lateral-mixing mechanism,
# is attributed to Ranz, *Chem. Eng. Progr.* **48**, 247 (1952). That paper is not
# on disk, the only Ranz item here is a one-page 1993 "Citation Classic"
# reminiscence about Ranz & Marshall (1952), which carries no correlations at all.
# Nothing about Ranz is written here from memory: every statement about Equation (1)
# comes from what Yagi & Kunii themselves print.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.29.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "A3.12-yagi-kunii-effective-conductivity"  # equals the page directory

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
# Imports and options.
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import pymrm
from pymrm.checks import find_roots, observed_orders
from gallery_utils import load_data, load_meta, cite_data, Claims
from model import (SIG4, L_BED, D0_M, DI_M, R_I, R_O, set_air_table, set_iron_sphere_row,
                   h_rs, h_rv, eq15, eq16, eq14, eq6, kg_air, solve_annulus,
                   annulus_operators, one_root,
                   invert_phi, forward, phi_needed, can_match, sweep, eq15_row,
                   beta_of, eq13_from_network, ke0_iron, reduction_row, loglog_line,
                   straight_mean_fraction, reduction_bias_pct, fit_beta_phi)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
np.set_printoptions(linewidth=150)
METRICS = {}   # every number the page states, by name; registered as claims at the end
claims = Claims(PAGE.split("-")[0])
print("pymrm", pymrm.__version__)

# %% [markdown]
# ## Background
#
# ### Seven mechanisms, sorted into two groups
#
# Yagi & Kunii's Figure 1 lists seven ways heat crosses a packed bed. They sort
# them by whether fluid flow matters (journal page 374):
#
# *Independent of fluid flow*, (1) conduction through the solid; (2) conduction
# through the contact surfaces of two packings; (3) radiation between solid
# surfaces; (4) radiation between neighbouring voids.
#
# *Dependent on fluid flow*, (5) conduction through the fluid film near the
# contact surface of two packings; (6) convection solid–fluid–solid;
# (7) lateral mixing of fluid.
#
# Two of those get argued away immediately, and the argument is worth keeping
# because it is what allows Eq. (5) to split off the flow term. Mechanism 5 is analysed
# on a two-dimensional model (their Figure 2) and found to carry nearly all its
# heat through the thin film right at the contact point, interstices that "are
# embedded in the boundary layers except in the case of large Reynolds number", so
# flow barely touches it. Mechanism 6 is shown to be small at all Reynolds numbers.
# So mechanisms 1–5 are lumped into a flow-independent $k_e^0$, mechanism 7 is
# added in parallel, and mechanism 6 is dropped:
#
# $$ k_e = k_e^0 + (k_e)_t . \tag{5} $$
#
# ### The flow term, from Ranz
#
# Equation (1), attributed to Ranz, writes the lateral-mixing contribution as
# $(k_e)_t = \alpha C_p G / N$, where $N$ is the number of solids per unit length
# in the flow direction. With $\beta = l_p/D_p$ the ratio of centre-to-centre
# spacing to particle diameter (Eq. 2) and $N = 1/\beta D_p$ (Eq. 3), that becomes
#
# $$ \frac{(k_e)_t}{k_g} = (\alpha\beta)\,N_{Pr}N_{ReM} = (\alpha\beta)\,N_{PeM},
# \qquad N_{ReM} = \frac{D_pG}{\mu},\quad N_{PeM} = \frac{D_pC_pG}{k_g}. \tag{4} $$
#
# So the whole flow dependence collapses to a single slope $(\alpha\beta)$ against
# the particle Péclet number, and the paper's Table 1 is nothing but that slope,
# twenty rows of it, drawn from nine sources:
#
# $$ \frac{k_e}{k_g} = \frac{k_e^0}{k_g} + (\alpha\beta)\,N_{PeM}. \tag{6} $$
#
# Yagi & Kunii print two constraints on the constants: $\alpha = 0.179$ "in case of
# the rhombohedral packing of spheres", and "in practical packed beds $\beta$ takes
# a limited value between 0.82 and 1.0". Both are testable against Table 1, and
# [Results](#results) does that.
#
# ### The static term
#
# Radiation between two grey surfaces of emissivity $p$, and between two voids,
# gets the Stefan–Boltzmann coefficient linearised about the local temperature:
#
# $$ h_{rs} = 0.1952\,\frac{p}{2-p}\left(\frac{t+273}{100}\right)^{3}, \tag{7} $$
#
# $$ h_{rv} = \frac{0.1952}{\,1 + \dfrac{\epsilon}{2(1-\epsilon)}\dfrac{1-p}{p}\,}
#            \left(\frac{t+273}{100}\right)^{3}. \tag{8} $$
#
# The prefactor is $4\sigma$ in the paper's units, kcal/(m² hr °C) with the
# temperature group in hundreds of kelvin, so both coefficients reduce to the
# black-body value $0.1952\,(T/100)^3$ at $p = 1$. **The paper never prints a value
# of $p$.** Figure 3 describes the two surfaces bounding a void as "black body
# surface A′" and "black body surface B′", so $p = 1$ is used throughout here, and
# the sensitivity to that choice is measured in [Validation](#validation).
#
# Assembling the resistances of Figure 4, conduction along the solid in series
# with the contact region, in parallel with void-to-void radiation, gives the
# general result (their Eq. 13, with $\delta$ the fraction of area in perfect
# solid–solid contact, $\gamma = l_s/D_p$ and $\varphi = l_v/D_p$):
#
# $$ \frac{k_e^0}{k_g} = \delta\frac{k_s}{k_g}
#  + \frac{(1-\epsilon-\delta)\beta}
#         {\gamma\left(\dfrac{k_g}{k_s}\right)
#          + \dfrac{1}{\dfrac{1}{\varphi} + \dfrac{D_p h_{rs}}{k_g}}}
#  + \epsilon\beta\frac{D_p h_{rv}}{k_g}. \tag{13} $$
#
# Analysing powder data under 0.05–0.20 mm Hg the authors find $\delta < 10^{-5}$,
# so at atmospheric pressure $\delta$ drops out, and with it mechanism 2, conduction through
# the contact surfaces. Mechanisms 1, 3, 4 and 5 are left, and Eq. (13) becomes the working
# form:
#
# $$ \boxed{\;\frac{k_e^0}{k_g} =
#  \frac{\beta(1-\epsilon)}
#       {\gamma\left(\dfrac{k_g}{k_s}\right)
#        + \dfrac{1}{\dfrac{1}{\varphi} + \dfrac{D_p h_{rs}}{k_g}}}
#  + \epsilon\beta\frac{D_p h_{rv}}{k_g}\;} \tag{15} $$
#
# with two special cases printed beside it, the vacuum limit (Eq. 14) and, for
# fine particles or liquid-filled voids where radiation is negligible,
#
# $$ \frac{k_e^0}{k_g} = \beta\,\frac{1-\epsilon}{\dfrac{k_g}{k_s} + \varphi}. \tag{16} $$
#
# Notice what is **not** in Eq. (15): there is no term for plain conduction through
# the open void. The gas phase contributes only through the contact film (inside
# $\varphi$) and through void-to-void radiation. That limits its range. A bed whose solid
# conducts at least as well as its gas cannot conduct less than the gas alone, yet
# Eq. (16) gives 0.58 <!-- claim: ks_equals_kg_ratio_eps040 --> at $\epsilon = 0.40$ when $k_s = k_g$, and
# Table 3's calculated value for diphenylamine in hydrogen is below unity while the
# measured one is not.
#
# ### Reading the equations from the page image
#
# Every equation above was read from a page render at the scan's native 300 ppi (see
# [The data](#the-data)). The text layer of this 1957
# Wiley scan destroys them: Eq. (8) comes back as `.b}]{(t P + 273)/100)3`, Eq. (13)
# as `- ' k.= 6@ k,`, and Eq. (15) does not survive at all. Two printed identities
# make the transcription checkable without trusting a single reading, and both are
# run in [Validation](#validation): **Eq. (16) must be Eq. (15) with both radiation
# coefficients set to zero and $\gamma = 1$**, and **Eq. (14) must be the
# $k_g \to 0$ limit of Eq. (13)**. A mis-read term in the big equation breaks one or
# both.

# %% [markdown]
# ## The published model
#
# The implementation below is a direct transcription. `h_rs`, `h_rv`, `eq15`,
# `eq16` and `eq14` are the paper's Equations (7), (8), (15), (16) and (14); nothing
# in it is fitted. The only fits on this page are the two of
# [What Figure 13 adds](#what-figure-13-adds), which test a term.

# %%
# SIG4 = 0.1952   # = 4*sigma in the paper's units: kcal/(m2 hr degC) per (T/100 K)^3 (in model.py)


print("Eq. (15) sanity, iron-sphere parameters at 400 degC:")
print(f"  {eq15(0.40, 1.0, 1.0, 0.034, 11.0e-3, 45.0, 0.0447, h_rs(400.0), h_rv(400.0, 0.40)):.3f}")

# %% [markdown]
# ## Parameters and assumptions
#
# Everything Equation (15) needs, and where each piece comes from:
#
# | symbol | meaning | source |
# |---|---|---|
# | $\epsilon$ | fraction void | printed per row in Tables 3 and 4 |
# | $D_p$ | mean packing diameter | printed, in mm; converted to metres because $h_r$ is per m² |
# | $k_s$ | solid conductivity | printed per row |
# | $k_g$ | gas conductivity | **the paper's own printed table**, from Cowling, 0–1200 °C, linearly interpolated |
# | $\beta$ | $l_p/D_p$, centre-to-centre spacing over diameter | 1 for ordinary packings; derived per case for Raschig rings |
# | $\gamma$ | $l_s/D_p$, effective conduction length over diameter | 1 for ordinary packings; $1.2/9$ for the rings |
# | $\varphi$ | $l_v/D_p$, effective film thickness over diameter | **Figures 9 and 10**, as a function of $\epsilon$ and of the fluid; four values are printed in Table 4 |
# | $p$ | emissivity | **never printed**; $p=1$ assumed, sensitivity measured |
# | $\delta$ | perfect-contact area fraction | $<10^{-5}$ by the authors' own vacuum analysis; set to 0 |
#
# Three of those need saying plainly.
#
# **$\beta$ is printed twice for one bed.** Table 4's iron-sphere row gives "1.0 and
# 0.9", and Figure 13 draws a curve for each; the CSV carries the second as `beta_alt`.
# Because $\beta$ scales Equation (15) uniformly, it cancels out of every *ratio* this
# page reports, so no metric here distinguishes the two, except the curve-end check in
# [The curves the authors drew](#the-curves-the-authors-drew), which reproduces both.
#
# **$k_g$ is an input, not a detail.** Every quantity on this page is a ratio to
# $k_g$, so using a modern air correlation instead of the seven values Yagi & Kunii
# print would make the reproduction of their numbers depend on data they never had.
# The page interpolates linearly between their printed points and nowhere else.
#
# **$\varphi$ lives in two figures, and it is not free.** The authors computed it with
# Eq. (15) or (16) from beds of steel, lead, Carborundum and quartz (their Table 2), and
# drew it against the voidage in Figure 9, for air, and against the gas conductivity in
# Figure 10. Figure 9 has two lines: the text gives "curve B for cylinders or spheres",
# with 0.034 at $\epsilon = 0.4$, and Table 4 prints four $(\epsilon,\varphi)$ pairs its own
# footnote attributes to that line B. The porcelain granules and the cement clinker are
# among them. Line A lies higher; the paper does not say what it is for. For Table 3 the
# paper takes "the values of $\varphi$ being obtained from Figures 9 and 10 for the given
# values of fraction void $\epsilon$", so its calculated column is a prediction as far as
# $\varphi$ is concerned, not a fit of it. The solid conductivity is an estimate of the
# authors on the rows Table 3 stars.
# [Which mechanisms the data actually exercise](#which-mechanisms-the-data-actually-exercise)
# recomputes it.

# %% [markdown]
# ## The data
#
# Four printed tables and four readings off figures. None came from the text
# layer, which interleaves the two-column body text with the tables and shuffles rows.
#
# **On resolution.** `pdfimages -list` reports every page of this scan as a
# 2400 × 3299 CCITT-G4 bilevel image at **300 ppi native**. Rendering at a higher
# resolution is interpolation: it enlarges the image without adding information. Every
# numeric quoted here is read at the native 300 ppi.
#
# - **`yagi-kunii-1957-table1.csv`**, Table 1, page 373. Twenty rows of flow data
#   from nine sources, eight of them other laboratories, the ninth the authors' own
#   collaborators, each reduced by Yagi & Kunii to one slope $(\alpha\beta)$ and one
#   intercept $k_e^0/k_g$.
# - **`yagi-kunii-1957-table3.csv`**, Table 3, page 377. Twenty rows of measured
#   $k_e^0/k_g$ from nine sources other than the authors' own experiments, beside
#   Yagi & Kunii's own calculated value. **The only place in the paper where a measurement and a model prediction
#   are printed side by side as numbers.**
# - **`yagi-kunii-1957-table4.csv`**, Table 4, page 377. The authors' own packings
#   and every parameter their calculated curves used.
# - **`yagi-kunii-1957-air-conductivity.csv`**, the unnumbered $k_g(t)$ table under
#   Table 3, attributed to Cowling.
# - **`yagi-kunii-1957-figures13to17-curve-ends.csv`**, 17 readings of the ends of the
#   authors' own **theoretical** curves in Figures 13–17. Their computed output, not
#   their data.
# - **`yagi-kunii-1957-figure12-endpoints.csv`**, the outside and inside temperature of
#   each of Figure 12's five profiles, and nothing else from that figure.
# - **`yagi-kunii-1957-figures9-10-lines.csv`**, the ends of the authors' lines for
#   $\varphi$ in Figures 9 and 10, and the gas positions Figure 10 marks.
# - **`yagi-kunii-1957-figure13-markers.csv`**, the measured points of Figure 13.
#
# No dataset from another gallery page is loaded, so the cross-page rule does not
# apply here.
#
# Four properties of these rows have to be carried into everything below, because
# they are load-bearing:
#
# 1. **Three rows of Table 3 carry no printed `Exp.` value** (reference 4 at
#    $D_p = 12$, reference 5 at 12.7, reference 15 at 16.5). Their temperature and
#    voidage cells are blank because they repeat the row above, so whether the
#    experimental cell repeats too is genuinely ambiguous. They are recorded as
#    missing and excluded from every deviation statistic.
# 2. **Six rows carry no $D_p$** (an em dash). Both radiation coefficients enter
#    Eq. (15) only through the group $D_p h_r / k_g$, so those rows cannot have been
#    computed with Eq. (15) at all, they must be Eq. (16), its form without radiation; the
#    text names only Equation (15) for this table.
# 3. **$\varphi$ is not in Table 3.** Every use of Table 3 below therefore takes $\varphi$
#    from the authors' lines, or solves for the $\varphi$ each printed value implies.
# 4. **Table 3's `Exp.` column is footnoted.** Journal page 377 prints, under the
#    table, *"\*Estimated values. †Extrapolated values, $N_{ReM} \to 0$."* Seven of
#    the twenty rows carry the dagger and the CSV records them in `exp_extrapolated`.
#    Those seven are **not** stagnant measurements: they are Yagi & Kunii's own
#    extrapolation of somebody else's flow experiment to zero flow. Section
#    [4](#4-two-readings-of-one-number-not-two-measurements) is where that matters,
#    and it is the reason that section reads the comparison as a transcription check.

# %%
t1 = load_data("yagi-kunii-1957-table1.csv", page=PAGE)
t3 = load_data("yagi-kunii-1957-table3.csv", page=PAGE)
t4 = load_data("yagi-kunii-1957-table4.csv", page=PAGE)
kgt = load_data("yagi-kunii-1957-air-conductivity.csv", page=PAGE)
fcurves = load_data("yagi-kunii-1957-figures13to17-curve-ends.csv", page=PAGE)
f12 = load_data("yagi-kunii-1957-figure12-endpoints.csv", page=PAGE)
fphi = load_data("yagi-kunii-1957-figures9-10-lines.csv", page=PAGE)
f13 = load_data("yagi-kunii-1957-figure13-markers.csv", page=PAGE)
set_air_table(kgt)
# the curve-end sidecar states its reading error as "About +-0.15 in ke0/kg"; parse it
CURVE_READ_ERR = float(re.search(r"\+-([0-9.]+) in ke0/kg", load_meta(
    "yagi-kunii-1957-figures13to17-curve-ends.csv", page=PAGE)["acquisition"]["estimated_error"]).group(1))

for n in ("yagi-kunii-1957-table1", "yagi-kunii-1957-table3",
          "yagi-kunii-1957-table4", "yagi-kunii-1957-air-conductivity",
          "yagi-kunii-1957-figures13to17-curve-ends",
          "yagi-kunii-1957-figure12-endpoints",
          "yagi-kunii-1957-figures9-10-lines",
          "yagi-kunii-1957-figure13-markers"):
    print(cite_data(load_meta(n + ".csv", page=PAGE)))


print(f"\nTable 1: {len(t1)} rows;  Table 3: {len(t3)} rows "
      f"({int(t3.exp_ke0_over_kg.notna().sum())} with a printed Exp., "
      f"{int(t3.Dp_mm.isna().sum())} with no Dp);  Table 4: {len(t4)} packings")
print(f"kg(400 degC) = {kg_air(400.0):.4f} kcal/(m hr degC)")
print()
print(t3.to_string(index=False))

# %% [markdown]
# ## PyMRM implementation
#
# Equation (15) is algebra; it needs no PDE solver. What *does* need one is the
# measurement it was checked against, and that is where this page's own
# contribution lives.
#
# Yagi & Kunii's apparatus (their Figure 11) is a **cylindrical annulus**: a
# Carborundum heater inside a silica tube on the axis, packing in the annular space,
# thermocouples at fixed radii. They reduce the readings with the steady radial
# conduction solution,
#
# $$ (0.860)\,VI = \frac{\pi\,l\,k_e^{0}\,\Delta t}{2.3\log_{10}(D_0/D_i)},
#    \qquad \Delta t = t_{B3} - t_{A3}, \tag{17,18} $$
#
# and with $l = 0.25$ m, $D_0 = 0.146$ m, $D_i = 0.0375$ m this collapses to
#
# $$ k_e^{0} = 0.743\,(VI)/\Delta t. \tag{19} $$
#
# That is a `nu=1` problem, cylindrical geometry, area growing as $r$, which is
# exactly what `construct_div(..., nu=1)` is for. Solving it in pymrm buys three
# things the paper could not have:
#
# 1. an **independent route to the constant 0.743**, from a discretised solve rather
#    than from the closed form (and, as it turns out, an arithmetic defect in the
#    equation the paper derives it from);
# 2. the **shape** of the radial profile when $k_e^0$ depends on temperature, which
#    the paper comments on ("the distribution seems nearly straight") and uses;
# 3. the **bias in the reduction itself**, because Eq. (19) assumes a constant
#    $k_e^0$ over a bed whose conductivity changes across its own thickness.
#
# The solver is deliberately plain: `construct_grad` for the gradient with the two
# Dirichlet boundary conditions, `construct_div(nu=1)` for the divergence, and
# `construct_coefficient_matrix` for the face conductivities. Constant coefficients
# are assembled once per call; the temperature-dependent case is solved with
# `pymrm.newton`, and the convergence of every solve is checked, because an unconverged
# solve can still return a smooth profile.

# %%
# L_BED, D0_M, DI_M = 0.25, 0.146, 0.0375   # Eq. (19)'s printed geometry, metres (in model.py)
# R_I, R_O = DI_M / 2, D0_M / 2



# quick smoke test against the closed form
_ri, _rc, _T, _Q = solve_annulus(200, 500.0, 100.0, k_const=1.0)
_exact = 100.0 + 400.0 * np.log(R_O / _rc) / np.log(R_O / R_I)
print(f"apparatus as printed with Eq. (19): l = {L_BED} m, D_0 = {D0_M} m, D_i = {DI_M} m")
print(f"annulus bore ratio D_0/D_i = {D0_M / DI_M:.4f}")
print(f"constant-k check: max|T - exact|/dT = {np.max(np.abs(_T - _exact)) / 400:.2e}, "
      f"heat rate constant across faces to {np.ptp(_Q) / abs(_Q[0]):.1e}")

# %% [markdown]
# ## Results
#
# ### 1. What the paper's own arithmetic says about Equation (17)
#
# Equation (19) is not an independent statement, the paper says it "is derived from
# Equation (17)" using the three printed dimensions. So Eq. (17) and Eq. (19) are two
# readings of one thing, and they must agree. They do not.

# %%
ln_ratio = np.log(D0_M / DI_M)
c_printed_form = 0.860 * 2.3 * np.log10(D0_M / DI_M) / (1.0 * np.pi * L_BED)  # Eq. 17 as set
c_two_pi       = 0.860 * 2.3 * np.log10(D0_M / DI_M) / (2.0 * np.pi * L_BED)  # with 2*pi*l
c_two_pi_ln    = 0.860 * ln_ratio / (2.0 * np.pi * L_BED)                     # and exact ln

print("The constant in Eq. (19), k_e0 = C (VI)/dt, three ways:")
print(f"  Eq. (17) exactly as printed (pi l)          C = {c_printed_form:.6f}")
print(f"  the same with 2 pi l                        C = {c_two_pi:.6f}")
print(f"  2 pi l and exact ln(10) instead of 2.3      C = {c_two_pi_ln:.6f}")
print(f"  PRINTED Eq. (19)                            C = 0.743")
print()
print(f"  Eq.(17)-as-printed / Eq.(19)  = {c_printed_form / 0.743:.6f}")
print(f"  2 pi l form vs printed 0.743  = {100 * (c_two_pi / 0.743 - 1):+.4f} %")
print(f"  exact-ln form vs printed      = {100 * (c_two_pi_ln / 0.743 - 1):+.4f} %")
METRICS["eq17_as_printed_over_eq19_ratio"] = c_printed_form / 0.743
METRICS["eq19_constant_2pi_vs_printed_pct"] = 100 * (c_two_pi / 0.743 - 1)
METRICS["eq19_constant_exact_ln_vs_printed_pct"] = 100 * (c_two_pi_ln / 0.743 - 1)

# %% [markdown]
# The printed Eq. (17) gives a constant **exactly twice** the
# one the paper's own Eq. (19) prints. The correct steady cylindrical result has
# $2\pi l$, not $\pi l$, in the numerator, and putting the 2 back gives
# the printed 0.743 to three digits (the deviation printed above is that truncation
# and nothing else; that form already carries the paper's own 2.3). The rounding of
# $\ln 10$ to 2.3 is a **separate** effect, printed above with $\ln$ carried exactly.
#
# So **Equation (17) as set in the journal is a factor of two low**, and Equation
# (19), the one actually used to reduce every measurement, is right. This is not an
# inference from outside the paper: it follows from three printed dimensions and one
# printed constant. Anyone re-deriving the reduction from Eq. (17) would report every
# $k_e^0$ twice too large.
#
# ### 2. Table 4 against the $k_g$ table, through a division neither shows

# %%
fb = t4[t4.ks_over_kg_printed.notna()]
for _, r in fb.iterrows():
    got = r.ks_kcal_m_hr_C / kg_air(400.0)
    print(f"{r.solid:34s} ks/kg = {got:.4f}   printed {r.ks_over_kg_printed:.2f}   "
          f"dev {100 * (got / r.ks_over_kg_printed - 1):+.3f} %")
METRICS["table4_ks_over_kg_roundtrip_pct"] = float(
    100 * (fb.ks_kcal_m_hr_C.iloc[0] / kg_air(400.0) / fb.ks_over_kg_printed.iloc[0] - 1))
print(f"\nTable 4 prints ks = 0.20 at 400 degC; the kg table prints {kg_air(400.0):.4f} at 400 degC;"
      f"\ntheir quotient is the 4.48 Table 4 also prints. Two independently read tables agree.")

# %% [markdown]
# ### 3. The lateral-mixing group, against the two claims the paper makes about it

# %%
ab = t1.alpha_beta.astype(float)
is_ring = t1.solid.str.contains("Raschig", case=False)
is_shaped = t1.solid.str.contains("Raschig|saddle", case=False)
ordn, ras = ab[~is_shaped], ab[is_ring]
saddle = ab[is_shaped & ~is_ring]

in_band = int(((ordn >= 0.1 - 1e-9) & (ordn <= 0.14 + 1e-9)).sum())
print(f"Table 1 has {len(ab)} rows: {len(ordn)} ordinary + {len(ras)} Raschig + {len(saddle)} Berl "
      f"saddle. The saddle rows ({', '.join(f'{v:.3f}' for v in saddle)}) belong to\n"
      f"NEITHER group below -- they are shaped, so not 'ordinary solid packing', but the paper's "
      f"'about twice' claim is about rings. They are excluded from both, on purpose.\n")
print(f"Ordinary packings (spheres, cylinders, pellets, broken granules): n = {len(ordn)}")
print(f"  range {ordn.min():.4f} to {ordn.max():.4f}, mean {ordn.mean():.4f}, median {ordn.median():.4f}")
print(f"  paper: 'a narrow range, i.e., 0.1 to 0.14'  ->  {in_band}/{len(ordn)} inside; "
      f"outliers {sorted(ordn[(ordn < 0.1) | (ordn > 0.14)].round(4).tolist())}")
print()
print(f"Raschig rings: n = {len(ras)}, {ras.min():.3f} to {ras.max():.3f}, mean {ras.mean():.4f}")
print(f"  paper: lateral mixing 'about twice that for ordinary solid packing'")
print(f"  mean ring / mean ordinary = {ras.mean() / ordn.mean():.2f}; "
      f"largest ring / mean ordinary = {ras.max() / ordn.mean():.2f}")
print()
alpha_rhombo = 0.179
print(f"Theory: alpha = {alpha_rhombo} for rhombohedral spheres, beta in [0.82, 1.0]")
print(f"  -> (alpha beta) should lie in {alpha_rhombo * 0.82:.4f} to {alpha_rhombo:.4f}")
print(f"  observed ordinary mean {ordn.mean():.4f} is {100 * ordn.mean() / (alpha_rhombo * 0.82):.0f} % "
      f"of the band's LOWER edge -- the theoretical alpha over-predicts lateral mixing by "
      f"{alpha_rhombo * 0.82 / ordn.mean():.2f} to {alpha_rhombo / ordn.mean():.2f} times")
METRICS["alpha_beta_ordinary_mean"] = float(ordn.mean())
METRICS["alpha_beta_ordinary_in_printed_band_frac"] = in_band / len(ordn)
METRICS["alpha_beta_ring_over_ordinary_ratio"] = float(ras.mean() / ordn.mean())
METRICS["alpha_beta_theory_over_observed_lower"] = float(alpha_rhombo * 0.82 / ordn.mean())

sd = t1.dropna(subset=["ke0_over_kg"]).copy()
sd["Pe_crossover"] = sd.ke0_over_kg.astype(float) / sd.alpha_beta.astype(float)
print(f"\nN_PeM at which the flow term equals the motionless term (Eq. 6): "
      f"{sd.Pe_crossover.min():.0f} to {sd.Pe_crossover.max():.0f}, median {sd.Pe_crossover.median():.0f}")
METRICS["static_dynamic_crossover_PeM_median"] = float(sd.Pe_crossover.median())

# %% [markdown]
# The narrow-range claim holds for the share of ordinary rows printed above, and the
# rows outside it fall below the band. The "about twice" claim for Raschig rings comes
# out at the printed ratio of the means, so it is supported in direction and
# magnitude but is a rounding-up of the evidence, not a measurement. And the
# theoretical $\alpha = 0.179$ for rhombohedral spheres over-predicts the observed
# slope by the printed factor even at the most
# favourable $\beta$; the paper says as much in words ("such values seem to change
# considerably in an actual packed bed") but never puts the number on it.
#
# The crossover Péclet number is worth carrying away: below $N_{PeM} \approx 50$ the
# motionless term dominates, above it the flow term does, and the two extremes in
# Table 1 are 12 (Raschig rings, where $k_e^0/k_g$ is small and mixing is strong) and
# 251 (large glass spheres).
#
# ### 4. Two readings of one number, not two measurements
#
# Five references appear in **both** Table 1 (as the intercept of Eq. 6) and Table 3
# (as the `Exp.` column). It is tempting to call that a cross-check between two
# independent measurements. **It is not**, and the paper says so in a footnote.
#
# Table 3 marks its extrapolated entries with a dagger, *"†Extrapolated values,
# $N_{ReM} \to 0$"*, and the daggered rows are *exactly* the five shared references.
# Both columns are therefore the same thing: Yagi & Kunii's own extrapolation of
# somebody else's **flow** experiment to zero flow. Table 1 gets there as the
# intercept of Eq. (6); Table 3 quotes the limit directly. Neither is a stagnant
# measurement and neither is independent of the other.
#
# The comparison is still worth running, for what it can actually detect: a
# **transcription error**, and the **scatter in the paper's own reduction** of one
# experiment. The tell that it is nothing more is in the output below, three of the
# five deviations are exactly zero. Those are not two quantities agreeing; they are
# one quantity printed twice.

# %%
shared = sorted(set(t1.reference.dropna().astype(int)) & set(t3.reference.dropna().astype(int)))
STOP = {"a", "the", "etc", "sphere", "cylinder", "pellet", "granule", "and",
        "annular", "space", "hydrated"}


def pick_t1_row(ref, t3_solid, src=None):
    """Table 1 row for `ref` whose PACKING matches the Table 3 row -- not row order.

    Reference 15 carries four different intercepts in Table 1 (broken solid 10,
    Raschig 3, Berl saddle 6, catalyst cylinder 5.5). Pairing by row order happens
    to pick the right one; pairing by packing says so out loud.
    """
    src = t1 if src is None else src
    cand = src[(src.reference == ref) & src.ke0_over_kg.notna()]
    if len(cand) <= 1:
        return cand
    tok = lambda s: {w for w in str(s).lower().replace(",", " ").split() if w not in STOP}
    want = tok(t3_solid)
    score = cand.solid.apply(lambda s: len(want & tok(s)))
    return cand[score == score.max()] if score.max() > 0 else cand


def cross_table(t1x, t3x):
    rows = []
    for ref in shared:
        b3 = t3x[(t3x.reference == ref) & t3x.exp_ke0_over_kg.notna()]
        if len(b3) == 0:
            continue
        a = pick_t1_row(ref, b3.solid.iloc[0], src=t1x)
        if len(a) == 0:
            continue
        exp_mean = float(b3.exp_ke0_over_kg.astype(float).mean())
        rows.append(dict(ref=ref, t3_solid=b3.solid.iloc[0][:20], t1_solid=a.solid.iloc[0][:20],
                         t1_rows=int((t1x.reference == ref).sum()),
                         daggered=int(b3.exp_extrapolated.max()),
                         table1_intercept=float(a.ke0_over_kg.iloc[0]),
                         table3_exp_mean=exp_mean,
                         table3_calcd_min=float(t3x[t3x.reference == ref].calcd_ke0_over_kg.min()),
                         dev_pct=100 * (float(a.ke0_over_kg.iloc[0]) / exp_mean - 1)))
    return pd.DataFrame(rows)


cross = cross_table(t1, t3)
print(cross.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
assert cross.daggered.min() == 1, "a shared reference is NOT daggered -- rewrite this section"
METRICS["table1_vs_table3_exp_max_abs_pct"] = float(cross.dev_pct.abs().max())
METRICS["table1_vs_table3_identical_rows"] = float((cross.dev_pct.abs() < 1e-12).sum())
METRICS["table1_vs_table3_daggered_rows"] = float(cross.daggered.sum())
print(f"\n{int(cross.daggered.sum())} of the {len(cross)} shared references carry Table 3's dagger, "
      f"'Extrapolated values, N_ReM -> 0'.")
print(f"{int((cross.dev_pct.abs() < 1e-12).sum())} of {len(cross)} deviate by EXACTLY zero -- one "
      f"number printed in two tables, not two measurements agreeing.")
print(f"max |deviation| {cross.dev_pct.abs().max():.1f} %, median {cross.dev_pct.abs().median():.1f} %")
worst = cross.loc[cross.ref == 5].iloc[0]
print(f"\nReference 5 (Coberly & Marshall, Celite cylinders): ONE experiment, reduced twice by "
      f"Yagi & Kunii.\n  Table 1 intercept, over the 3.18 AND 12.7 mm beds as one block : "
      f"{worst.table1_intercept:.1f}")
print(f"  Table 3 extrapolation, the 3.18 mm bed alone                  : {worst.table3_exp_mean:.1f}"
      f"   ({abs(worst.dev_pct):.1f} % apart)")
print(f"  their own calculated value                                    : {worst.table3_calcd_min:.1f}"
      f"   ({100 * (1 - worst.table3_calcd_min / worst.table1_intercept):.0f} % below the first, "
      f"{100 * (1 - worst.table3_calcd_min / worst.table3_exp_mean):.0f} % below the second)")

# %% [markdown]
# So the Celite row still matters, but it says something narrower
# than it looks. **One measurement, reduced twice by the same authors, lands the
# printed largest deviation apart, and their calculation sits far below both
# reductions.** That deviation is a fair
# estimate of what the paper's own reduction is worth; it is *not* a reproducibility
# check by two laboratories, and this page has no second reading of that bed to offer.
# The worst miss stands on a single extrapolated datum.
#
# It is one of the two worst rows in the comparison below; the other is Kannuluick &
# Martin's diphenylamine in hydrogen, and removing the Celite row still leaves that
# one, at the printed worst deviation.
#
# The pairing above is done **by packing, not by row order**, and both packings are
# printed so a reader can check it. That is not fussiness: reference 15 carries four
# different intercepts in Table 1, broken solid 10, Raschig rings 3, Berl saddles 6,
# catalyst cylinders 5.5, and had the pairing landed on the Raschig row this
# section's headline would be a large deviation instead of an identity; the break
# row that pairs reference 15 by row order measures it.

# %% [markdown]
# ### 5. The paper's own comparison, scored

# %%
have = t3[t3.exp_ke0_over_kg.notna()].copy()
# One convention everywhere: (model - measured)/measured.
have["dev_pct"] = 100 * (have.calcd_ke0_over_kg / have.exp_ke0_over_kg - 1)
print(have[["reference", "solid", "fluid", "Dp_mm", "temp_C", "eps",
            "exp_ke0_over_kg", "calcd_ke0_over_kg", "dev_pct"]].to_string(index=False))
print(f"\nn = {len(have)} of {len(t3)} rows "
      f"({len(t3) - len(have)} have no printed Exp. value)")
print(f"  mean |dev| {have.dev_pct.abs().mean():.2f} %   bias {have.dev_pct.mean():+.2f} %   "
      f"worst {have.dev_pct.abs().max():.2f} %")
no_celite = have[have.reference != 5]
print(f"  without the reference-5 Celite row: mean |dev| {no_celite.dev_pct.abs().mean():.2f} %, "
      f"bias {no_celite.dev_pct.mean():+.2f} %, worst {no_celite.dev_pct.abs().max():.2f} %")
METRICS["paper_calcd_vs_exp_mean_abs_pct"] = float(have.dev_pct.abs().mean())
METRICS["paper_calcd_vs_exp_bias_pct"] = float(have.dev_pct.mean())
METRICS["paper_calcd_vs_exp_worst_abs_pct"] = float(have.dev_pct.abs().max())
METRICS["paper_calcd_vs_exp_mean_abs_pct_no_celite"] = float(no_celite.dev_pct.abs().mean())
METRICS["paper_calcd_vs_exp_bias_se_pct"] = float(have.dev_pct.std(ddof=1) / np.sqrt(len(have)))
print(f"  standard error of the bias: {METRICS['paper_calcd_vs_exp_bias_se_pct']:.2f} % "
      f"({len(have)} rows), so the bias is "
      f"{abs(METRICS['paper_calcd_vs_exp_bias_pct']) / METRICS['paper_calcd_vs_exp_bias_se_pct']:.2f} "
      f"standard errors from zero")

# %% [markdown]
# **This is a comparison with measurements on other people's beds.** The $\varphi$ behind
# the calculated column comes from Figures 9 and 10, that is from still other beds, so it
# was not fitted to the measured column. The solid conductivity is starred "estimated" on
# the number of rows printed above, and the paper does not say how it was estimated. How
# strongly the comparison tests each *term* of Eq. (15) is a separate question, and the
# next section measures it.

# %% [markdown]
# ## Which mechanisms the data actually exercise
#
# This is the section the case exists for. Equation (15) is built from several mechanisms, so the question
# is not "does it fit" but **which terms were switched on when it was checked**.
#
# Take the printed `Calcd.` column at face value and solve Eq. (15), or Eq. (16)
# where no $D_p$ is printed, for the $\varphi$ that reproduces it. That recovers the
# one input Table 3 does not print. The recomputation from the authors' own lines follows.

# %%
air = t3.fluid == "Air"
w = t3.copy()
w["kg"] = np.where(air, kg_air(t3.temp_C.values), np.nan)   # only air kg is printed


w["phi_implied"] = [invert_phi(r) for _, r in w.iterrows()]
wa = w[air].copy()
print(wa[["reference", "solid", "Dp_mm", "temp_C", "eps",
          "calcd_ke0_over_kg", "phi_implied"]].to_string(index=False))

at40 = wa[np.isclose(wa.eps, 0.40)].phi_implied.dropna()
print(f"\nAt eps = 0.40 alone, {len(at40)} rows imply phi from {at40.min():.4f} to {at40.max():.4f} "
      f"-- a factor of {at40.max() / at40.min():.1f}.")
# The floor of that spread is ONE row, reference 5's 12.7 mm Celite bed. Report it without too.
at40_no5 = wa[np.isclose(wa.eps, 0.40) & (wa.reference != 5)].phi_implied.dropna()
print(f"That factor rests on a single row -- reference 5's 12.7 mm Celite bed at phi = "
      f"{at40.min():.4f}. Drop it and the "
      f"eps = 0.40 spread is {at40_no5.max() / at40_no5.min():.1f}.")
print(f"Table 4 assigns the single value 0.034 to eps = 0.40, and the text calls it "
      f"'curve B for cylinders or spheres'.")
METRICS["phi_implied_spread_at_eps040"] = float(at40.max() / at40.min())
METRICS["phi_implied_spread_at_eps040_no_celite"] = float(at40_no5.max() / at40_no5.min())
METRICS["phi_implied_median_at_eps040"] = float(at40.median())

# %% [markdown]
# That spread is not a spread of the $\varphi$ the authors used. For a poor conductor
# $k_g/k_s$ dominates the series resistance, so a small rounding or input difference in
# the calculated value becomes a large one in the $\varphi$ inferred from it. The test that
# means something runs forward. First with one line for every row, the fit through the
# four pairs Table 4 prints for line B:

# %%
pairs = t4[["eps", "phi"]].drop_duplicates()
pairs = pairs[pairs.eps <= 0.60].sort_values("eps")      # the rings reuse the cylinder phi
coef = np.polyfit(pairs.eps, np.log(pairs.phi), 1)
phi_line = lambda e: np.exp(np.polyval(coef, e))
print("Table 4's printed (eps, phi) pairs, its footnote's 'B line in Figure 9':")
print(pairs.to_string(index=False))
print(f"  fit  ln phi = {coef[1]:.4f} + {coef[0]:.4f} eps ;  phi(0.40) = {phi_line(0.40):.5f} "
      f"against the printed anchor 0.034")
print(f"  max residual on the four printed pairs: "
      f"{100 * np.max(np.abs(phi_line(pairs.eps.values) / pairs.phi.values - 1)):.2f} %")
METRICS["phi_line_at_eps040_vs_printed_0034_pct"] = float(100 * (phi_line(0.40) / 0.034 - 1))


wa["fwd"] = [forward(r, phi_line(r.eps)) for _, r in wa.iterrows()]
wa["fwd_vs_calcd_pct"] = 100 * (wa.fwd / wa.calcd_ke0_over_kg - 1)
he = wa.exp_ke0_over_kg.notna()
wa["fwd_vs_exp_pct"] = 100 * (wa.fwd / wa.exp_ke0_over_kg - 1)
print(f"\nForward from the printed phi(eps) line, air rows only (n = {len(wa)}):")
print(f"  vs the paper's Calcd.: mean |dev| {wa.fwd_vs_calcd_pct.abs().mean():.2f} %, "
      f"worst {wa.fwd_vs_calcd_pct.abs().max():.2f} %")
print(f"  vs the measurement   : mean |dev| {wa.loc[he, 'fwd_vs_exp_pct'].abs().mean():.2f} %, "
      f"bias {wa.loc[he, 'fwd_vs_exp_pct'].mean():+.2f} %")
METRICS["forward_from_phi_line_vs_calcd_mean_abs_pct"] = float(wa.fwd_vs_calcd_pct.abs().mean())
METRICS["forward_from_phi_line_vs_exp_mean_abs_pct"] = float(wa.loc[he, "fwd_vs_exp_pct"].abs().mean())

# %% [markdown]
# One line for every row overshoots the granular solids. Figure 9 has a second line, A,
# and Figure 10 a correction for the fluid. The cell below takes line B for spheres
# and cylinders, as the paper says, and for pellets, and line A for the granular solids (glass
# and diphenylamine powder, coal, sand, broken solid). **That assignment of line A is
# this page's, not the paper's.** For helium and hydrogen the gas conductivity is the
# abscissa Figure 10 marks for the gas, times that of air.

# %%
def phi_lines(swap=False, flat_gas=False):
    """The authors' lines of Figures 9 and 10: {line: phi(eps)}, the gas factor and its exponent."""
    ends = lambda item: fphi[(fphi["item"] == item) & (fphi.kind == "line_end")][["x", "y"]].values.ravel()
    A, B = loglog_line(*ends("A"))[0], loglog_line(*ends("B"))[0]
    gas, m = loglog_line(*ends("fluid"))
    if flat_gas:
        gas, m = (lambda x: np.ones_like(np.asarray(x, float))), 0.0
    return ({"A": B, "B": A} if swap else {"A": A, "B": B}), gas, m


GAS_RATIO = {r["item"]: float(r.x) for _, r in fphi[fphi.kind == "gas"].iterrows()} | {"Air": 1.0}
GRANULAR = t3.solid.str.contains("^Glass$|Diphenylamine|Coal|Sand|Broken")     # line A


PHI_READ_ERR_FACTOR = 1.04      # a reading error of 4 % in phi, for the shift it causes
WITHIN_PCT = 5.0                # the tolerance of the count of rows reproduced


def table3_study(e15=eq15, HS=h_rs, HV=h_rv, kgf=kg_air, swap=False, flat_gas=False, all_b=False):
    """Table 3 recomputed with phi from the authors' lines, with and without h_rs.

    ``all_b`` takes line B for every row, the comparison for the page's assignment of line A.
    """
    lines, gas, m = phi_lines(swap, flat_gas)
    out = []
    for (_, r), gran in zip(t3.iterrows(), GRANULAR):
        ratio = GAS_RATIO[r.fluid]
        kg = float(kgf(r.temp_C)) * ratio
        line = "A" if (gran and not all_b) else "B"
        phi = float(lines[line](r.eps) * gas(ratio))
        Dp = 0.0 if np.isnan(r.Dp_mm) else r.Dp_mm * 1e-3       # no Dp: Eq. (16)
        hv = float(HV(r.temp_C, r.eps))
        hs = float(HS(r.temp_C))
        val, no_hrs, no_hrv = (float(e15(r.eps, 1.0, 1.0, phi, Dp, r.ks_kcal_m_hr_C, kg, a, b))
                               for a, b in ((hs, hv), (0.0, hv), (hs, 0.0)))
        val_hi = float(e15(r.eps, 1.0, 1.0, PHI_READ_ERR_FACTOR * phi, Dp, r.ks_kcal_m_hr_C, kg,
                           float(HS(r.temp_C)), hv))
        out.append(dict(solid=r.solid, fluid=r.fluid, Dp_mm=r.Dp_mm, line=line, phi=phi,
                        exp=r.exp_ke0_over_kg, calcd=r.calcd_ke0_over_kg, eq15=val,
                        dev_pct=100 * (val / r.calcd_ke0_over_kg - 1), no_hrs=no_hrs, no_hrv=no_hrv,
                        shift_pct=100 * (val_hi / val - 1),
                        hrs_share_pct=100 * (1 - no_hrs / val)))
    d = pd.DataFrame(out)
    both = d[d.exp.notna() & d.Dp_mm.notna()]
    kg_h2 = float(kgf(20.0)) * GAS_RATIO["H2"]                 # steel spheres in hydrogen
    steel = lambda phi: float(e15(0.40, 1.0, 1.0, phi, 0.0, iron_ks, kg_h2, 0.0, 0.0))
    iron_ks = float(t4[t4.solid == "Iron sphere"].ks_kcal_m_hr_C.iloc[0])
    M = {"table3_lines_vs_calcd_mean_abs_pct": d.dev_pct.abs().mean(),
         "table3_lines_vs_calcd_median_abs_pct": d.dev_pct.abs().median(),
         "table3_lines_vs_calcd_worst_abs_pct": d.dev_pct.abs().max(),
         "table3_lines_vs_exp_mean_abs_pct": (100 * (both.eq15 / both.exp - 1)).abs().mean(),
         "table3_lines_no_hrs_vs_exp_mean_abs_pct": (100 * (both.no_hrs / both.exp - 1)).abs().mean(),
         "table3_lines_no_hrv_vs_exp_mean_abs_pct": (100 * (both.no_hrv / both.exp - 1)).abs().mean(),
         "table3_hrs_share_min_pct": both.hrs_share_pct.min(),
         "table3_hrs_share_max_pct": both.hrs_share_pct.max(),
         "table3_hrs_share_no_exp_max_pct": d[d.exp.isna()].hrs_share_pct.max(),
         "fig9_line_b_vs_table4_worst_pct": float(np.max(np.abs(
             100 * (lines["B"](pairs.eps.values) / pairs.phi.values - 1)))),
         "fig10_exponent": m,
         "fig10_factor_H2": float(gas(GAS_RATIO["H2"])),
         "fig10_factor_water": float(gas(GAS_RATIO["H2O liquid"])),
         "steel_H2_air_phi_over_fig10_phi": steel(0.034) / steel(0.034 * float(gas(GAS_RATIO["H2"])))}
    if not all_b:
        db = table3_study(e15, HS, HV, kgf, swap, flat_gas, all_b=True)[0]
        g = np.asarray(GRANULAR, bool)
        off = d.dev_pct.abs() > WITHIN_PCT
        gm = g & d.exp.notna().values                          # granular rows with a measurement
        a, b, x = d.eq15[gm], db.eq15[gm], d.exp[gm]
        M.update({"granular_line_b_over_a_min_pct": (100 * (b / a - 1)).min(),
                  "granular_line_b_over_a_max_pct": (100 * (b / a - 1)).max(),
                  "granular_exp_between_lines_rows": ((x > np.minimum(a, b)) & (x < np.maximum(a, b))).sum(),
                  "granular_line_a_vs_exp_mean_abs_pct": (100 * (a / x - 1)).abs().mean(),
                  "granular_line_b_vs_exp_mean_abs_pct": (100 * (b / x - 1)).abs().mean(),
                  "granular_line_a_vs_exp_worst_abs_pct": (100 * (a / x - 1)).abs().max(),
                  "granular_line_b_vs_exp_worst_abs_pct": (100 * (b / x - 1)).abs().max(),
                  "table3_granular_line_a_mean_abs_pct": d.dev_pct.abs()[g].mean(),
                  "table3_granular_line_b_mean_abs_pct": db.dev_pct.abs()[g].mean(),
                  "table3_line_b_all_rows_mean_abs_pct": db.dev_pct.abs().mean(),
                  "table3_rows_within_5pct": (~off).sum(),
                  "table3_off_rows_phi_shift_max_pct": d.shift_pct.abs()[off].max() if off.any() else 0.0})
    return d, {k: float(v) for k, v in M.items()}


tab3, T3M = table3_study()
METRICS.update(T3M)
print(tab3.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(f"\nall {len(tab3)} rows against the paper's Calcd.: mean |dev| "
      f"{T3M['table3_lines_vs_calcd_mean_abs_pct']:.1f} %, median "
      f"{T3M['table3_lines_vs_calcd_median_abs_pct']:.1f} %, worst "
      f"{T3M['table3_lines_vs_calcd_worst_abs_pct']:.1f} % "
      f"({tab3.solid[tab3.dev_pct.abs().idxmax()]}, Dp = {tab3.Dp_mm[tab3.dev_pct.abs().idxmax()]:g} mm)")
print(f"line B as read here against the four values the authors read from it: worst "
      f"{T3M['fig9_line_b_vs_table4_worst_pct']:.1f} %")
print(f"\nrows with a measurement and a Dp: h_rs carries {T3M['table3_hrs_share_min_pct']:.2f} to "
      f"{T3M['table3_hrs_share_max_pct']:.1f} % of ke0; mean |dev| from the measurement "
      f"{T3M['table3_lines_vs_exp_mean_abs_pct']:.1f} % with it and "
      f"{T3M['table3_lines_no_hrs_vs_exp_mean_abs_pct']:.1f} % without it")
print(f"rows without a measurement: up to {T3M['table3_hrs_share_no_exp_max_pct']:.1f} %")
print(f"\nFigure 10: phi/phi_air = (kg/k_air)^{T3M['fig10_exponent']:.2f}; "
      f"hydrogen {T3M['fig10_factor_H2']:.1f}, water {T3M['fig10_factor_water']:.1f}")
print(f"steel spheres in hydrogen at 20 degC, no radiation: the phi for air gives ke0 a factor "
      f"{T3M['steel_H2_air_phi_over_fig10_phi']:.1f} too high")
METRICS["table3_ks_estimated_rows"] = float(t3.est_ks.sum())
print(f"\nrows whose ks Table 3 stars as estimated: {METRICS['table3_ks_estimated_rows']:.0f} of {len(t3)}")
print(f"granular rows: {np.sum(GRANULAR)}; mean |dev| from the calculated column "
      f"{T3M['table3_granular_line_a_mean_abs_pct']:.1f} % with line A, "
      f"{T3M['table3_granular_line_b_mean_abs_pct']:.1f} % with line B")
print(f"line B on every row, Figure 10 included: mean |dev| "
      f"{T3M['table3_line_b_all_rows_mean_abs_pct']:.1f} % instead of "
      f"{T3M['table3_lines_vs_calcd_mean_abs_pct']:.1f} %")
_off = tab3[tab3.dev_pct.abs() > WITHIN_PCT]
print(f"rows reproduced within {WITHIN_PCT:g} %: {T3M['table3_rows_within_5pct']:.0f} of {len(tab3)}; the others:")
print(_off[["solid", "fluid", "Dp_mm", "dev_pct"]].to_string(index=False, float_format=lambda v: f"{v:.1f}"))
print(f"a reading error of {100 * (PHI_READ_ERR_FACTOR - 1):.0f} % in phi moves ke0 on those rows by at most "
      f"{T3M['table3_off_rows_phi_shift_max_pct']:.1f} %")
_gran = pd.DataFrame(dict(solid=tab3.solid, fluid=tab3.fluid, Dp_mm=tab3.Dp_mm, exp=tab3.exp, calcd=tab3.calcd,
                          line_A=tab3.eq15, line_B=table3_study(all_b=True)[0].eq15))[np.asarray(GRANULAR, bool)]
print("\ngranular rows of Table 3 with either line of Figure 9:")
print(_gran.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
print(f"rows with a measurement: line B gives {T3M['granular_line_b_over_a_min_pct']:.0f} to "
      f"{T3M['granular_line_b_over_a_max_pct']:.0f} % more than line A; measurements between the two: "
      f"{T3M['granular_exp_between_lines_rows']:.0f} of {_gran.exp.notna().sum()}; mean |dev| from the measurement "
      f"{T3M['granular_line_a_vs_exp_mean_abs_pct']:.0f} % with A and {T3M['granular_line_b_vs_exp_mean_abs_pct']:.0f} % "
      f"with B, worst {T3M['granular_line_a_vs_exp_worst_abs_pct']:.0f} and "
      f"{T3M['granular_line_b_vs_exp_worst_abs_pct']:.0f} %")
_gs = t3.index[t3.solid.str.contains("Glass sphere")][0]
print(f"glass spheres (reference 14): calculated {t3.calcd_ke0_over_kg[_gs]:.1f}, line B {tab3.eq15[_gs]:.2f}, "
      f"line A {table3_study(swap=True)[0].eq15[_gs]:.2f}")
print(f"without h_rv the mean |dev| from the measurements on the rows with a Dp is "
      f"{T3M['table3_lines_no_hrv_vs_exp_mean_abs_pct']:.1f} % instead of {T3M['table3_lines_vs_exp_mean_abs_pct']:.1f} %")


def bound_study(e15=eq15, phi_factor=1.0):
    """Conduction part of Eq. (15), beta = gamma = 1, against the lower Hashin-Shtrikman bound.

    The bound is Maxwell's formula with the gas as the continuous phase. Returned: the ks/kg at which
    the two are equal, for phi of Table 4 (line B, air), for line A in air and for line B in hydrogen (all
    times ``phi_factor``, for the break table), and how far the insulating firebrick lies below the bound.
    """
    hs = lambda eps, q: 1 + 3 * (1 - eps) * (q - 1) / (3 + eps * (q - 1))
    cond = lambda eps, phi, q: float(e15(eps, 1.0, 1.0, phi_factor * phi, 0.0, q, 1.0, 0.0, 0.0))
    lines, gas, _ = phi_lines()
    q_eq = [one_root(lambda q: cond(e, p, q) / hs(e, q) - 1, 1.0, 50.0) for e, p in (
        (0.40, 0.034), (0.54, 0.060), (0.40, float(lines["A"](0.40))), (0.54, float(lines["A"](0.54))),
        (0.40, float(lines["B"](0.40) * gas(GAS_RATIO["H2"]))))]
    fb = t4[t4.solid.str.startswith("Insulating")]
    below = [100 * (1 - cond(r.eps, r.phi, r.ks_over_kg_printed) / hs(r.eps, r.ks_over_kg_printed))
             for _, r in fb.iterrows()]
    return {"hs_bound_ks_over_kg_eps040": q_eq[0], "hs_bound_ks_over_kg_eps054": q_eq[1],
            "hs_bound_line_a_eps040": q_eq[2], "hs_bound_line_a_eps054": q_eq[3], "hs_bound_hydrogen_eps040": q_eq[4],
            "firebrick_below_hs_min_pct": min(below), "firebrick_below_hs_max_pct": max(below)}


HSM = bound_study()
METRICS.update(HSM)
print(f"conduction part below the lower Hashin-Shtrikman bound for ks/kg under {HSM['hs_bound_ks_over_kg_eps040']:.1f} at "
      f"eps = 0.40 and {HSM['hs_bound_ks_over_kg_eps054']:.1f} at 0.54 (air, phi of Table 4); with line A "
      f"{HSM['hs_bound_line_a_eps040']:.1f} and {HSM['hs_bound_line_a_eps054']:.1f}; hydrogen, line B, eps = 0.40: "
      f"{HSM['hs_bound_hydrogen_eps040']:.1f}; firebrick (4.48) "
      f"{HSM['firebrick_below_hs_min_pct']:.0f} to {HSM['firebrick_below_hs_max_pct']:.0f} % below it")
METRICS["ks_equals_kg_ratio_eps040"] = float(eq16(0.40, 1.0, 0.034, 1.0, 1.0))
print(f"limit ks = kg at eps = 0.40: Eq. (16) gives ke0/kg = {METRICS['ks_equals_kg_ratio_eps040']:.2f}")

# %% [markdown]
# With the authors' own two lines and their gas correction, Eq. (15) and (16) return the
# calculated column, helium and hydrogen included, within 5 % on the rows counted above.
# The others are beds of large particles, listed above: Celite of 12.7 mm, the catalyst of
# 10.5 mm and alumina of 12 mm. The reading error of the lines does not explain them,
# since the printed shift of $k_e^0$ for a reading error in $\varphi$ is small beside
# their deviations. **Table 3 is a prediction as far as $\varphi$ is concerned, and it
# can be recomputed.**
#
# The same table settles what it can say about $h_{rs}$. With $\varphi$ fixed, the
# solid-to-solid term is a few per cent of $k_e^0$ or less on every row that has both a
# measurement and a diameter, and leaving it out does not change the agreement with the
# measurements by anything the scatter would show. The one row where it is large, the
# 16.5 mm broken solid, has no printed measurement.
#
# ### The decomposition
#
# With the per-row $\varphi$ in hand, Eq. (15) can be split into its four
# contributions on every row of Table 3 that has a $D_p$.

# %%
dec = wa[wa.Dp_mm.notna()].copy()
rows = []
for _, r in dec.iterrows():
    kg, ks, eps, Dp = r.kg, r.ks_kcal_m_hr_C, r.eps, r.Dp_mm * 1e-3
    hs, hv = h_rs(r.temp_C), h_rv(r.temp_C, eps)
    R_solid = kg / ks                                   # gamma = 1
    R_contact = 1.0 / ((1 / r.phi_implied) + Dp * hs / kg)
    rows.append(dict(ref=int(r.reference), t_C=r.temp_C, Dp_mm=r.Dp_mm,
                     pct_void_radiation=100 * (eps * Dp * hv / kg) / r.calcd_ke0_over_kg,
                     pct_hrs_of_contact=100 * (Dp * hs / kg) / ((1 / r.phi_implied) + Dp * hs / kg),
                     pct_solid_of_series=100 * R_solid / (R_solid + R_contact)))
mech = pd.DataFrame(rows)
print(mech.to_string(index=False))
print(f"\nvoid-to-void radiation, share of ke0        : {mech.pct_void_radiation.min():.1f} to "
      f"{mech.pct_void_radiation.max():.1f} %")
print(f"solid-solid radiation, share of the contact  : {mech.pct_hrs_of_contact.min():.1f} to "
      f"{mech.pct_hrs_of_contact.max():.1f} %")
print(f"solid conduction, share of the series resistance: {mech.pct_solid_of_series.min():.1f} to "
      f"{mech.pct_solid_of_series.max():.1f} %")
print(f"\nTemperature range covered by Table 3: {t3.temp_C.min():.0f} to {t3.temp_C.max():.0f} degC.")
METRICS["table3_max_void_radiation_share_pct"] = float(mech.pct_void_radiation.max())
METRICS["table3_max_hrs_share_of_contact_pct"] = float(mech.pct_hrs_of_contact.max())

# %% [markdown]
# ### The deletion test
#
# The shares above hold $\varphi$ at the value the authors read. A second question is
# whether the table could show a missing term to a reader who fits $\varphi$ row by row. In
# Eq. (15) the solid-to-solid radiation coefficient enters **only** as the sum
# $1/\varphi + D_p h_{rs}/k_g$, so with a free $\varphi$ the two are algebraically
# indistinguishable at a single temperature.
#
# Test it: delete a term outright, re-solve for $\varphi$, and see whether
# the printed `Calcd.` value can still be matched with $\varphi$ anywhere in a
# physical range.
#
# **"Anywhere" is doing work in that sentence, and it has to be pinned down.** A
# search over $\varphi \in [10^{-4}, 1]$ will absorb almost anything, because
# $\varphi = 1$ is a "film" as thick as the particle. The paper bounds $\varphi$ twice:
# Table 4 prints four values, 0.034 to 0.060, and **Figure 9's ordinate stops at 0.2**.
# So each deletion is reported three ways, reachable at all, reachable without leaving
# Table 4's printed band, and reachable without leaving Figure 9's axis, and the
# $\varphi$ the compensation actually demands is printed beside them.

# %%
PHI_PRINTED_LO, PHI_PRINTED_HI = float(t4.phi.min()), float(t4.phi.max())   # Table 4
PHI_FIG9_TOP = 0.2                                        # top of Figure 9's ordinate


DELETIONS = [
    ("nothing",             {},                                 "baseline"),
    ("h_rs",                dict(drop_hrs=True),                "solid-solid radiation, Eq. (7)"),
    ("h_rv",                dict(drop_hrv=True),                "void-void radiation, Eq. (8)"),
    ("both radiations",     dict(drop_hrs=True, drop_hrv=True), "Eqs. (7) and (8) together"),
    ("gamma(kg/ks)",        dict(gamma=0.0),                    "conduction along the solid"),
    ("half the numerator",  dict(beta=0.5),                     "CONTROL: beta 1 -> 0.5"),
]
print(f"phi as the paper bounds it: Table 4 prints {PHI_PRINTED_LO:.3f} to {PHI_PRINTED_HI:.3f}; "
      f"Figure 9's ordinate stops at {PHI_FIG9_TOP}.")
print(f"The baseline inversion needs phi {dec.phi_implied.min():.4f} to {dec.phi_implied.max():.4f} "
      f"-- inside Figure 9's axis on every row.\n")
print(f"{'term removed':>20s} {'unmatched':>12s} {'worst short':>12s} {'phi it demands':>20s} "
      f"{'> Tab.4 max':>13s} {'off Fig.9':>11s}   what it is")
delete_results, phi_needed_by = {}, {}
for tag, kw, what in DELETIONS:
    short = np.array([can_match(r, **kw) for _, r in dec.iterrows()])
    need = np.array([phi_needed(r, **kw) for _, r in dec.iterrows()])
    delete_results[tag], phi_needed_by[tag] = short, need
    print(f"{tag:>20s} {int((short > 1e-9).sum()):>4d} of {len(short):<5d} {short.max():>10.2f} % "
          f"{np.nanmin(need):>9.4f}-{np.nanmax(need):<9.4f} "
          f"{int(np.nansum(need > PHI_PRINTED_HI)):>6d} of {len(need):<4d} "
          f"{int(np.nansum(need > PHI_FIG9_TOP)):>5d} of {len(need):<4d}   {what}")

phi_nohrs = np.array([invert_phi(r, drop_hrs=True) for _, r in dec.iterrows()])
back = np.array([forward(r, ph, drop_hrs=True) for (_, r), ph in zip(dec.iterrows(), phi_nohrs)])
resid = float(np.max(np.abs(back / dec.calcd_ke0_over_kg.values - 1)))
shift = 100 * (phi_nohrs / dec.phi_implied.values - 1)
print(f"\nDeleting h_rs entirely and re-solving for phi reproduces every printed Calcd. value "
      f"to {resid:.1e} relative,\nwith phi moving by {np.nanmin(shift):+.1f} to "
      f"{np.nanmax(shift):+.1f} % to absorb it, and never leaving the span the baseline inversion "
      f"already\noccupies ({dec.phi_implied.min():.4f}-{dec.phi_implied.max():.4f}), "
      f"nor Figure 9's axis. "
      f"Deleting gamma(kg/ks) instead demands phi up to "
      f"{np.nanmax(phi_needed_by['gamma(kg/ks)']):.4f}: a 'film'\n"
      f"{100 * np.nanmax(phi_needed_by['gamma(kg/ks)']):.0f} % of the particle diameter, on a page "
      f"whose own words are that the film 'seems much smaller\nthan the nominal length of the void'.")
need_hrs, need_all = phi_needed_by["h_rs"], dec.phi_implied.values
print(f"\nphi without h_rs {np.nanmin(need_hrs):.4f} to {np.nanmax(need_hrs):.4f}, with it "
      f"{need_all.min():.4f} to {need_all.max():.4f}; rows below Table 4's lowest value "
      f"{PHI_PRINTED_LO}: {int((need_hrs < PHI_PRINTED_LO).sum())} and "
      f"{int((need_all < PHI_PRINTED_LO).sum())} of {len(need_all)}")
METRICS["delete_hrs_min_phi_needed"] = float(np.nanmin(need_hrs))
METRICS["delete_hrs_rows_phi_below_printed"] = float((need_hrs < PHI_PRINTED_LO).sum())
METRICS["phi_implied_dp_rows_min"] = float(need_all.min())
METRICS["phi_implied_dp_rows_max"] = float(need_all.max())
METRICS["phi_implied_rows_below_printed"] = float((need_all < PHI_PRINTED_LO).sum())
METRICS["delete_hrs_rows_unmatched"] = float((delete_results["h_rs"] > 1e-9).sum())
METRICS["delete_hrs_max_phi_shift_pct"] = float(np.nanmax(np.abs(shift)))
METRICS["delete_hrs_max_phi_needed"] = float(np.nanmax(phi_needed_by["h_rs"]))
METRICS["delete_hrs_rows_phi_above_printed"] = float(
    np.nansum(phi_needed_by["h_rs"] > PHI_PRINTED_HI))
METRICS["delete_hrv_rows_unmatched"] = float((delete_results["h_rv"] > 1e-9).sum())
METRICS["delete_hrv_worst_shortfall_pct"] = float(delete_results["h_rv"].max())
METRICS["delete_gamma_rows_unmatched"] = float((delete_results["gamma(kg/ks)"] > 1e-9).sum())
METRICS["delete_gamma_max_phi_needed"] = float(np.nanmax(phi_needed_by["gamma(kg/ks)"]))
METRICS["delete_gamma_rows_phi_above_printed"] = float(
    np.nansum(phi_needed_by["gamma(kg/ks)"] > PHI_PRINTED_HI))
METRICS["delete_gamma_rows_off_fig9_axis"] = float(
    np.nansum(phi_needed_by["gamma(kg/ks)"] > PHI_FIG9_TOP))
METRICS["delete_control_beta_half_rows_unmatched"] = float(
    (delete_results["half the numerator"] > 1e-9).sum())
METRICS["delete_control_beta_half_worst_shortfall_pct"] = float(
    delete_results["half the numerator"].max())
METRICS["delete_hrs_exact_reproduction_resid"] = resid

# %% [markdown]
# **The three columns separate the terms.**
#
# - **The solid-to-solid radiation coefficient $h_{rs}$ cannot be found from Table 3.**
#   With $\varphi$ from the authors' lines it is too small to see; with $\varphi$ free every
#   row can be reproduced *exactly* without it. The $\varphi$ that absorbs the deletion runs
#   from 0.0075 <!-- claim: delete_hrs_min_phi_needed --> to 0.054 <!-- claim: delete_hrs_max_phi_needed -->, the
#   span the undeleted equation needs as well (0.0077 <!-- claim: phi_implied_dp_rows_min --> to
#   0.058 <!-- claim: phi_implied_dp_rows_max -->). No row needs more than Table 4's highest value, and
#   7 <!-- claim: delete_hrs_rows_phi_below_printed --> rows lie below its lowest, as
#   7 <!-- claim: phi_implied_rows_below_printed --> do with the term in place.
# - **With $\varphi$ free, the void-to-void coefficient $h_{rv}$ is barely better.** It resists deletion on
#   only the printed count of rows, with the printed worst shortfall. With $\varphi$ from the
#   authors' lines it is needed: without it the mean deviation from the measurements rises from
#   11.8 <!-- claim: table3_lines_vs_exp_mean_abs_pct --> to 18.5 <!-- claim: table3_lines_no_hrv_vs_exp_mean_abs_pct --> %.
# - **$\gamma$ is a different case.** Deleting the whole $\gamma(k_g/k_s)$ term is
#   also "reachable", no row unmatched, but only because the search may run to
#   $\varphi = 1$. The $\varphi$ it demands (printed above) is a sizeable fraction of
#   the particle diameter, most rows need a $\varphi$ above every value Table 4 prints,
#   and some are off the top of Figure 9's ordinate altogether. Such a film is not a
#   film, and it
#   contradicts the paper's own sentence that "the effective thickness of fluid film in
#   voids seems much smaller than the nominal length of the void". **$\gamma$ is
#   identifiable from this table; $h_{rs}$ is not.**
# - **The test is not blind.** The last row is a control: halving the numerator
#   $\beta(1-\epsilon)$ caps what Eq. (15) can produce however small $\varphi$ gets,
#   and the test flags the printed count of rows with a large worst shortfall. So when
#   it flags no row for $h_{rs}$, that is a statement about $h_{rs}$, not about the
#   test.
# - The paper concludes that "the radiant heat transfer mechanism was found
#   to be most effective when the temperature of the bed was higher than 400 °C". **No row
#   of Table 3 reaches that regime.** The hottest is 300 °C, and most
#   are between 10 and 140 °C.
#
# This is the same shape as the defect found on `A1.8`, where every check sat on the
# dense branch of a branched correlation so two printed constants could be deleted
# outright. Here the term is not on a dead branch; it is small where the numbers are.
#
# ### What Figure 13 adds
#
# The authors measured one packing over a wide temperature range, the iron spheres of
# Figure 13. It is tempting to say that this separates the terms, because $\varphi$ is a
# geometric ratio and $h_{rs}$ grows as $T^3$. **A temperature sweep alone does not.** At
# $p = 1$ both coefficients are equal, and for a well conducting solid Eq. (15) tends to
#
# $$ \frac{k_e^0}{k_g} \to \frac{\beta(1-\epsilon)}{\varphi}
#    + \beta(1-\epsilon)\frac{D_p h_{rs}}{k_g} + \beta\epsilon\frac{D_p h_{rv}}{k_g}, $$
#
# so leaving out $h_{rs}$ gives the same curve at every temperature when $\beta$ and
# $\varphi$ are both divided by $\epsilon$. What decides is the size of $\beta$, which the
# paper bounds: "in practical packed beds $\beta$ takes a limited value between 0.82 and
# 1.0". The cell fits $\beta$ and $\varphi$ to the points of Figure 13, with and without the
# term, and without it once more with $\beta$ held to at most 1.

# %%
BETA_MAX = 1.0          # the paper's upper bound for practical beds, page 374


def fig13_study(e15=eq15, HS=h_rs, HV=h_rv, kgf=kg_air):
    """beta and phi of the iron-sphere bed fitted to Figure 13, with and without h_rs."""
    row = t4[t4.solid == "Iron sphere"].iloc[0]

    def shape(T, on):
        kg = kgf(T)
        return lambda phi: e15(row.eps, 1.0, row.gamma, phi, row.Dp_mm * 1e-3,
                               row.ks_kcal_m_hr_C, kg, on * HS(T), HV(T, row.eps))

    T, y = f13.t_C.values, f13.ke0_over_kg.values
    names = ("beta", "phi", "rms_pct")
    M = {}
    for tag, on, cap in (("hrs", 1.0, np.inf), ("no_hrs", 0.0, np.inf),
                         ("no_hrs_beta_capped", 0.0, BETA_MAX)):
        M.update({f"fig13_{tag}_{n}": v
                  for n, v in zip(names, fit_beta_phi(shape(T, on), y, cap))})
    del M["fig13_no_hrs_beta_capped_beta"], M["fig13_no_hrs_beta_capped_phi"]
    # the same fit without h_rs to Eq. (15)'s OWN curve, beta = 0.9, on the same temperatures
    M["eq15_curve_no_hrs_rms_pct"] = fit_beta_phi(
        shape(T, 0.0), 0.9 * shape(T, 1.0)(row.phi))[2]
    return M


F13 = fig13_study()
METRICS.update(F13)
print(f"Figure 13: {len(f13)} markers, {f13.t_C.min():.0f} to {f13.t_C.max():.0f} degC, iron spheres")
print(f"  with h_rs                 : beta {F13['fig13_hrs_beta']:.2f}, phi {F13['fig13_hrs_phi']:.3f}, "
      f"rms {F13['fig13_hrs_rms_pct']:.1f} %")
print(f"  without h_rs              : beta {F13['fig13_no_hrs_beta']:.2f}, phi {F13['fig13_no_hrs_phi']:.3f}, "
      f"rms {F13['fig13_no_hrs_rms_pct']:.1f} %")
print(f"  without h_rs, beta <= {BETA_MAX:g}   : rms {F13['fig13_no_hrs_beta_capped_rms_pct']:.1f} %")
print(f"without h_rs the equation follows its own complete curve to "
      f"{F13['eq15_curve_no_hrs_rms_pct']:.2f} % rms when beta and phi are free")

# %% [markdown]
# **Figure 13 needs $h_{rs}$, and it is the bound on $\beta$ that says so.** With both
# parameters free the two fits are equally good, but without the term $\beta$ comes out at
# 1.88 <!-- claim: fig13_no_hrs_beta -->, about twice the largest value the paper allows. With $\beta$
# at most 1 the scatter rises from 5.5 <!-- claim: fig13_hrs_rms_pct --> % to
# 14.0 <!-- claim: fig13_no_hrs_beta_capped_rms_pct --> %. A reader who does not accept the bound on
# $\beta$ cannot draw this conclusion. The fit also takes $p = 1$ and a $\varphi$ that does
# not change with temperature. It includes the term with $\beta$ =
# 0.82 <!-- claim: fig13_hrs_beta -->, at the lower end of the paper's range and lower than the 1.0
# and 0.9 the authors drew. An emissivity below 1 makes the void-to-void term smaller, so
# without $h_{rs}$ the fit then needs a still larger $\beta$.
#
# ### What the model does once the terms are switched on
#
# Table 4 prints every parameter for the authors' own beds, so Eq. (15) can be
# evaluated over the full temperature range. This is **reproduction of the calculated curves**, not
# validation.

# %%
Ts = np.array([0.0, 100, 200, 400, 600, 800, 1000])
print("ke0/kg from Eq. (15), and the % of it that is radiation, on the authors' own packings")
print(f"{'packing':34s} {'Dp':>6s} {'eps':>5s} | " + " ".join(f"{t:6.0f}" for t in Ts)
      + " | " + " ".join(f"{t:5.0f}" for t in Ts))
for _, r in t4.iterrows():
    f, _, pc = sweep(r, Ts)
    print(f"{r.solid:34s} {r.Dp_mm:6.2f} {r.eps:5.2f} | " + " ".join(f"{v:6.2f}" for v in f)
          + " | " + " ".join(f"{v:5.1f}" for v in pc))

print("\nTemperature at which radiation reaches half of ke0:")
cross_T = {}
for name, dp in [("Iron sphere", 11.0), ("Porcelain cylinder", 9.05),
                 ("Cement clinker", 5.00),
                 ("Insulating fire brick, sphere", 5.00)]:
    r = t4[(t4.solid == name) & np.isclose(t4.Dp_mm, dp)].iloc[0]
    g = lambda T: sweep(r, T)[2] - 50.0
    Tc = one_root(g, 0.0, 3000.0)          # scanned over 0 to 3000 degC: exactly one crossing
    cross_T[(name, dp)] = Tc
    print(f"  {name:32s} Dp = {dp:5.2f} mm   t = {Tc:6.0f} degC")
print("The fire-brick rows and crossing above hold ks at 0.20, the value Table 4 prints for 400 degC. With its constant\n"
      "ratio ks/kg = 4.48 the crossing is lower; see 'The two readings that do not fit'.")
METRICS["radiation_half_temp_iron_sphere_C"] = cross_T[("Iron sphere", 11.0)]
METRICS["radiation_half_temp_firebrick_sphere_C"] = cross_T[("Insulating fire brick, sphere", 5.0)]
_fine = t4[(t4.solid == "Cement clinker") & np.isclose(t4.Dp_mm, 0.18)].iloc[0]
METRICS["radiation_share_fine_clinker_at_1200C_pct"] = float(sweep(_fine, kgt.temp_C.max())[2])
print(f"Fine clinker (0.18 mm): radiation is {METRICS['radiation_share_fine_clinker_at_1200C_pct']:.1f} % "
      f"of ke0 at {kgt.temp_C.max():.0f} degC, the end of the printed air table; beyond it kg_air is "
      f"held at its last printed value, so no crossing is reported.")

# %% [markdown]
# Two of the paper's stated conclusions fall straight out of that
# table, and both are quantitative claims the model could have failed:
#
# > "thermal radiation from void to void causes considerable heat flux even in the
# > case of poorly conductive solids when the mean temperature of the packed bed is
# > higher than 400 °C"
#
# This sentence is about $h_{rv}$, not $h_{rs}$. The paper names solid-to-solid radiation
# for the iron spheres only: it "seriously affects the total heat flow in the case of
# iron spheres". The next cell measures both shares.
#
# For the insulating-firebrick spheres, the poorly conductive case, Figure 16,
# radiation passes half of $k_e^0$ well below 400 °C; for the iron spheres it crosses
# above it (both crossings printed above). The stated 400 °C sits between the two.
#
# > "the values of $k_e^0/k_g$ are nearly constant for beds of particles smaller than
# > 0.35 mm, an indication that thermal radiation can be neglected in such cases"
#
# That is Figure 15, cement clinker. The radiation terms scale with $D_p$, so at
# $D_p = 0.18$ mm the radiation share stays below half of $k_e^0$ within the air table (the share at its end is printed above):

# %%
def shares_800(e15=eq15, HS=h_rs, HV=h_rv, kgf=kg_air, T=800.0):
    """Per cent of ke0 lost at T when h_rs, or h_rv, is left out; packings of 2.6 mm and more."""
    out = []
    for _, r in t4[t4.Dp_mm >= 2.6].iterrows():
        kg = float(kgf(T))
        ks = r.ks_over_kg_printed * kg if np.isfinite(r.ks_over_kg_printed) else r.ks_kcal_m_hr_C
        f = lambda a, b: float(e15(r.eps, r.beta, r.gamma, r.phi, r.Dp_mm * 1e-3, ks, kg,
                                   a * HS(T), b * HV(T, r.eps)))
        full = f(1, 1)
        out.append(dict(solid=r.solid, Dp_mm=r.Dp_mm, hrs_pct=100 * (1 - f(0, 1) / full),
                        hrv_pct=100 * (1 - f(1, 0) / full)))
    d = pd.DataFrame(out)
    fe, rest = d[d.solid == "Iron sphere"].iloc[0], d[d.solid != "Iron sphere"]
    return d, {"iron_hrs_share_800C_pct": float(fe.hrs_pct), "iron_hrv_share_800C_pct": float(fe.hrv_pct),
               "others_hrs_share_800C_min_pct": float(rest.hrs_pct.min()),
               "others_hrs_share_800C_max_pct": float(rest.hrs_pct.max()),
               "others_hrv_share_800C_min_pct": float(rest.hrv_pct.min()),
               "others_hrv_share_800C_max_pct": float(rest.hrv_pct.max())}


sh800, SHM = shares_800()
METRICS.update(SHM)
print("per cent of ke0 lost at 800 degC when one radiation term is left out:")
print(sh800.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
print(f"iron: h_rs {SHM['iron_hrs_share_800C_pct']:.0f} %, h_rv {SHM['iron_hrv_share_800C_pct']:.0f} %; "
      f"all others: h_rs {SHM['others_hrs_share_800C_min_pct']:.0f} to "
      f"{SHM['others_hrs_share_800C_max_pct']:.0f} %, h_rv {SHM['others_hrv_share_800C_min_pct']:.0f} to "
      f"{SHM['others_hrv_share_800C_max_pct']:.0f} %\n")

fine = t4[(t4.solid == "Cement clinker") & np.isclose(t4.Dp_mm, 0.18)].iloc[0]
coarse = t4[(t4.solid == "Cement clinker") & np.isclose(t4.Dp_mm, 5.00)].iloc[0]
iron = t4[t4.solid == "Iron sphere"].iloc[0]
Tp = np.linspace(200.0, 1000.0, 81)
ff, cc, ii = sweep(fine, Tp)[0], sweep(coarse, Tp)[0], sweep(iron, Tp)[0]
for nm, v in [("cement clinker, Dp = 0.18 mm", ff), ("cement clinker, Dp = 5.0 mm", cc),
              ("iron sphere,    Dp = 11.0 mm", ii)]:
    print(f"  {nm:30s} ke0/kg {v.min():6.2f} to {v.max():6.2f} over 200-1000 degC, "
          f"spread {100 * (v.max() / v.min() - 1):6.1f} %")
METRICS["fine_clinker_spread_pct_200_1000C"] = float(100 * (ff.max() / ff.min() - 1))
METRICS["coarse_clinker_spread_pct_200_1000C"] = float(100 * (cc.max() / cc.min() - 1))
METRICS["iron_sphere_spread_pct_200_1000C"] = float(100 * (ii.max() / ii.min() - 1))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
Tplot = np.linspace(0.0, 1000.0, 201)
for _, r in t4.iterrows():
    lab = f"{r.solid}, $D_p$={r.Dp_mm:g} mm"
    ax[0].plot(Tplot, sweep(r, Tplot)[0], lw=1.4, label=lab)
    ax[1].plot(Tplot, sweep(r, Tplot)[2], lw=1.4)
ax[0].set_xlabel("mean bed temperature $t_m$, °C"); ax[0].set_ylabel("$k_e^0/k_g$, Eq. (15)")
ax[0].set_yscale("log"); ax[0].set_title("the model on the authors' own packings")
ax[1].set_xlabel("mean bed temperature $t_m$, °C")
ax[1].set_ylabel("radiation share of $k_e^0$, %")
ax[1].axhline(50, color="0.6", lw=0.8, ls=":")
ax[1].axvspan(t3.temp_C.min(), t3.temp_C.max(), color="0.85", zorder=0)
ax[1].text(160, 92, "range covered by\nTable 3", fontsize=8, ha="center")
ax[1].set_title("and where radiation matters")
ax[0].legend(fontsize=6.5, ncol=1, loc="lower right")
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout(); plt.show()

# %% [markdown]
# The shaded band on the right panel is the whole temperature
# range Table 3 covers. The decomposition above puts the void-radiation share of any
# Table 3 row, and the solid-to-solid term's share of the contact conductance, at the
# printed maxima, both well short of half. Where the paper's conclusions live, 400 °C
# and above, the same packings run far higher (the table above).
#
# ### The Raschig rings: a ratio from geometry
#
# Yagi & Kunii treat the rings by *arguing* $\beta$ from geometry rather than fitting
# it. For a regular stack, radiation crosses three voids to get from A to B, so
# $l_p = \sqrt3 D_p/3$ and $\beta = 1/\sqrt3$; packed randomly, a ring's axis lines up
# with the heat flow about one time in three, giving
# $\beta = 1\times(1/3) + (1/\sqrt3)\times(2/3)$. $\varphi$ and $\gamma$ are the same
# for both. The only other difference is the measured voidage, 0.67 against 0.72.
#
# The paper then states, of Figure 17, that the randomly packed data lie **about 20 %
# above** the regularly packed data. No parameter was fitted by regression, but the
# authors write that these factors are "more difficult to select" for rings and that the
# value of $l_p$ "is assumed", and they chose $\beta$ with the data in hand.

# %%
reg = t4[t4.solid == "Raschig ring, regularly packed"].iloc[0]
ran = t4[t4.solid == "Raschig ring, randomly packed"].iloc[0]
print(f"beta regular = 1/sqrt(3)                    = {reg.beta:.4f}")
print(f"beta random  = 1x(1/3) + (1/sqrt(3))x(2/3)  = {ran.beta:.4f}")
print(f"gamma both   = 1.2/9                        = {reg.gamma:.4f}\n")
for T in (200.0, 400, 600, 800, 1000):
    a_, b_ = sweep(reg, T)[0], sweep(ran, T)[0]
    print(f"  t = {T:6.0f} degC   regular {a_:6.2f}   random {b_:6.2f}   "
          f"random/regular {b_ / a_:.4f}  ({100 * (b_ / a_ - 1):+.1f} %)")
rr = sweep(ran, Tp)[0] / sweep(reg, Tp)[0]
print(f"\nOver 200-1000 degC the model gives random/regular = "
      f"{100 * (rr.min() - 1):.1f} to {100 * (rr.max() - 1):.1f} %; the paper says 'about 20% greater'.")
METRICS["raschig_random_over_regular_at_600C"] = float(sweep(ran, 600.0)[0] / sweep(reg, 600.0)[0])
METRICS["raschig_random_over_regular_min_pct"] = float(100 * (rr.min() - 1))
METRICS["raschig_random_over_regular_max_pct"] = float(100 * (rr.max() - 1))

# %% [markdown]
# ### A second printed defect, and what it costs
#
# Journal page 379 derives $\gamma$ for the rings:
#
# > $\gamma \doteq l_s/D_p$ = 1.2 mm./9.0 mm. = **0.0134**
#
# $1.2/9.0 = 0.1333$. Table 4 carries the ratio $1.2/9$ rather than the decimal, so
# the tabulated calculation is unaffected; only the printed decimal is wrong, by a
# factor of ten. It is worth measuring anyway, because a reader taking the decimal at
# face value gets a different answer:

# %%
print(f"gamma as the printed ratio 1.2/9.0 : {1.2 / 9.0:.6f}")
print(f"gamma as the printed decimal       : 0.0134   -> off by a factor "
      f"{(1.2 / 9.0) / 0.0134:.2f}\n")
for T in (400.0, 800.0):
    good, bad = sweep(reg, T)[0], sweep(reg, T, gamma=0.0134)[0]
    print(f"  Raschig rings at {T:.0f} degC: ke0/kg {good:.3f} with 1.2/9, "
          f"{bad:.3f} with 0.0134  ({100 * (bad / good - 1):+.2f} %)")
METRICS["gamma_printed_decimal_cost_at_400C_pct"] = float(
    100 * (sweep(reg, 400.0, gamma=0.0134)[0] / sweep(reg, 400.0)[0] - 1))

# %% [markdown]
# ### The curves the authors drew
#
# Everything above is a perturbation test: change an input, watch a number move. That
# family of check has one blind spot it cannot see past, **it detects a baseline that
# is *insensitive*, never a baseline that is simply wrong.** Section 4 is the worked
# example: three identical deviations looked like confirmation and were identity.
#
# So one quantity on this page is computed a second, independent way. Figures 13 to 17
# each carry, besides the measured points, a smooth line the
# figure itself labels **"THEORETICAL"** or **"CALCD."**, Yagi & Kunii's own
# evaluation of Equation (15) from the Table 4 parameters. Reading the ends of those
# lines off their labelled tick ladders gives 17 numbers that come from the paper and
# enter no other calculation here. If the transcription of Eq. (15), the Table 4
# parameter set, or the assumed emissivity were wrong, this is where it would show,
# and no injection in the break table below could have told us.

# %%
def t4_row(solid, Dp):
    return t4[(t4.solid == solid) & np.isclose(t4.Dp_mm, Dp)].iloc[0]


fc = fcurves.copy()
fc["eq15"] = [float(eq15_row(t4_row(r.solid, r.Dp_mm), r.t_C, beta=beta_of(r)))
              for _, r in fc.iterrows()]
fc["dev_pct"] = 100 * (fc.eq15 / fc.ke0_over_kg_read - 1)
print(fc[["figure", "solid", "Dp_mm", "beta_curve", "t_C", "ke0_over_kg_read",
          "eq15", "dev_pct"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

fb = fc.solid.str.startswith("Insulating")
print(f"\n{int((~fb).sum())} curve ends that use Table 4's ks column: mean |dev| "
      f"{fc.loc[~fb, 'dev_pct'].abs().mean():.2f} %, worst {fc.loc[~fb, 'dev_pct'].abs().max():.2f} %")
print(f"{int(fb.sum())} insulating-firebrick ends              : mean |dev| "
      f"{fc.loc[fb, 'dev_pct'].abs().mean():.2f} %, worst {fc.loc[fb, 'dev_pct'].abs().max():.2f} %"
      f"   <-- see below")
METRICS["fig13to17_curve_ends_mean_abs_pct"] = float(fc.loc[~fb, "dev_pct"].abs().mean())
METRICS["fig13to17_curve_ends_worst_abs_pct"] = float(fc.loc[~fb, "dev_pct"].abs().max())

# What p != 1 would look like on the same 17 readings.
for p in (1.0, 0.9, 0.8, 0.6):
    d = np.array([100 * (float(eq15_row(t4_row(r.solid, r.Dp_mm), r.t_C, beta=beta_of(r), p=p))
                         / r.ke0_over_kg_read - 1) for _, r in fc[~fb].iterrows()])
    print(f"  at p = {p:.1f}: mean deviation {d.mean():+6.2f} %, mean |deviation| {np.abs(d).mean():5.2f} %")
d08 = np.array([100 * (float(eq15_row(t4_row(r.solid, r.Dp_mm), r.t_C, beta=beta_of(r), p=0.8))
                       / r.ke0_over_kg_read - 1) for _, r in fc[~fb].iterrows()])
METRICS["fig13to17_curve_ends_mean_abs_pct_at_p08"] = float(np.abs(d08).mean())


def curve_end_devs(p):
    """Eq. (15) against the 14 curve ends that use Table 4's ks, in per cent, at emissivity p."""
    return np.array([100 * (float(eq15_row(t4_row(r.solid, r.Dp_mm), r.t_C, beta=beta_of(r), p=p))
                            / r.ke0_over_kg_read - 1) for _, r in fc[~fb].iterrows()])


# the sidecar's reading error, +-0.15 in ke0/kg, as a per-cent of each reading
READ_ERR_PCT = 100 * CURVE_READ_ERR / fc.loc[~fb, "ke0_over_kg_read"].values
d10, d09 = curve_end_devs(1.0), curve_end_devs(0.9)
METRICS["fig13to17_reading_error_mean_pct"] = float(READ_ERR_PCT.mean())
METRICS["fig13to17_curve_ends_se_pct"] = float(d10.std(ddof=1) / np.sqrt(len(d10)))
METRICS["fig13to17_curve_ends_positive_count"] = float((d10 > 0).sum())
METRICS["fig13to17_within_reading_error_p10"] = float((np.abs(d10) <= READ_ERR_PCT).sum())
METRICS["fig13to17_within_reading_error_p09"] = float((np.abs(d09) <= READ_ERR_PCT).sum())
METRICS["fig13to17_mean_dev_pct_at_p09"] = float(d09.mean())
METRICS["fig13to17_mean_dev_pct_at_p08"] = float(d08.mean())
METRICS["fig13to17_p_zero_mean_dev"] = one_root(lambda p: curve_end_devs(p).mean(), 0.5, 1.0,
                                                n_scan=11)
_rd = fc.loc[~fb, "ke0_over_kg_read"].values
for _k, _o in (("lo", -CURVE_READ_ERR), ("hi", CURVE_READ_ERR)):     # one offset on every reading
    METRICS[f"fig13to17_p_zero_offset_{_k}"] = one_root(
        lambda p, o=_o: (100 * (curve_end_devs(p) / 100 + 1) * _rd / (_rd + o) - 100).mean(),
        0.5, 1.0, n_scan=11)
print(f"\nreading error of the sidecar, +-{CURVE_READ_ERR} in ke0/kg: "
      f"{READ_ERR_PCT.min():.2f} to {READ_ERR_PCT.max():.2f} % of the readings, mean "
      f"{METRICS['fig13to17_reading_error_mean_pct']:.2f} %")
print(f"at p = 1: {METRICS['fig13to17_curve_ends_positive_count']:.0f} of {len(d10)} deviations "
      f"positive, mean {d10.mean():+.2f} % with standard error "
      f"{METRICS['fig13to17_curve_ends_se_pct']:.2f} %; "
      f"{METRICS['fig13to17_within_reading_error_p10']:.0f} of {len(d10)} within their reading error")
print(f"at p = 0.9: mean {d09.mean():+.2f} %; "
      f"{METRICS['fig13to17_within_reading_error_p09']:.0f} of {len(d09)} within their reading error")
print(f"the mean deviation is zero at p = {METRICS['fig13to17_p_zero_mean_dev']:.3f} "
      f"(one root of the mean deviation on 0.5 <= p <= 1)")
print(f"with every reading shifted by -/+{CURVE_READ_ERR} the zero moves to "
      f"{METRICS['fig13to17_p_zero_offset_lo']:.3f} / {METRICS['fig13to17_p_zero_offset_hi']:.3f}")

# %% [markdown]
# Fourteen of the seventeen readings (those that use Table 4's $k_s$ column) are
# compared above, with their mean and worst deviation printed. That includes **both**
# curves Figure 13 prints for the iron-sphere bed, the one Table 4 labels "1.0 and
# 0.9". Since $\beta$ scales Eq. (15) uniformly, nothing else on this page
# distinguishes those two; here they are distinguished, and both land close.
#
# **Against the reading error the agreement is not complete.** The sidecar states a
# reading error of $\pm 0.15$ in $k_e^0/k_g$; the cell prints what that is as a per
# cent of each reading. At $p = 1$ every one of the fourteen deviations is positive,
# the mean sits several standard errors above zero, and only the printed count of
# readings lies within its own reading error. **This is the page's only quantitative
# evidence about $p$.** Lowering $p$ moves the mean through zero at the printed root,
# a little below 1; at $p = 0.9$ more readings fall within their reading error, and at
# $p = 0.8$ the mean is far below zero. The printed zeros of the mean deviation, for
# the line as read and with every reading shifted by one offset of up to the reading
# error, bracket the root, so it is not an estimate of $p$. Only a large emissivity
# deficit is excluded.
#
# It is also the only check here that could have caught a mis-read $0.1952$, a mis-read
# $\varphi$ column, or a wrong $\beta$ for the rings, because all of those are
# *baseline* errors rather than sensitivities. The rings are the sharpest of the three:
# their $\beta$ is argued from geometry, is nowhere near 1, and both Figure 17 curves
# land inside the printed worst deviation.
#
# ### The two readings that do not fit, and what they show
#
# The insulating-firebrick curves miss badly at low temperature, and the miss is
# informative rather than embarrassing. Table 4 prints, for those two rows and no
# others, **both** a $k_s$ (0.20, "at 400 °C.") and a $k_s/k_g$ ("4.48 const.").
# Everywhere else the $k_s/k_g$ cell is an em dash and "const." stands with $k_s$. The next
# cell holds each of the two constant in turn.

# %%
KS_OVER_KG_FB = float(t4[t4.solid.str.startswith("Insulating")].ks_over_kg_printed.iloc[0])
print(f"Table 4 prints ks/kg = {KS_OVER_KG_FB} for the two insulating-firebrick rows, and an em dash "
      f"for every other row.\n")
print(f"{'curve':38s} {'t':>7s} {'read':>7s} {'ks=0.20 const':>16s} {'ks/kg=4.48 const':>19s}")
rows = []
for _, r in fc[fb].iterrows():
    row = t4_row(r.solid, r.Dp_mm)
    a = float(eq15_row(row, r.t_C))
    b = float(eq15_row(row, r.t_C, ks=KS_OVER_KG_FB * kg_air(r.t_C)))
    rows.append((100 * (a / r.ke0_over_kg_read - 1), 100 * (b / r.ke0_over_kg_read - 1)))
    print(f"{r.solid + f', Dp={r.Dp_mm:g}':38s} {r.t_C:7.1f} {r.ke0_over_kg_read:7.2f} "
          f"{a:8.2f} ({rows[-1][0]:+6.1f}%) {b:8.2f} ({rows[-1][1]:+6.1f}%)")
ks_const, ratio_const = np.array(rows).T
print(f"\nmean |deviation| over the three firebrick readings: "
      f"{np.abs(ks_const).mean():.1f} % holding ks, {np.abs(ratio_const).mean():.1f} % holding ks/kg.")
METRICS["firebrick_curve_ends_mean_abs_pct_ks_const"] = float(np.abs(ks_const).mean())
METRICS["firebrick_curve_ends_mean_abs_pct_ratio_const"] = float(np.abs(ratio_const).mean())

fbs = t4_row("Insulating fire brick, sphere", 5.0)
g_ratio = lambda T: 100 * (1 - float(eq15(fbs.eps, fbs.beta, fbs.gamma, fbs.phi, fbs.Dp_mm * 1e-3,
                                          KS_OVER_KG_FB * kg_air(T), kg_air(T), 0.0, 0.0))
                           / float(eq15_row(fbs, T, ks=KS_OVER_KG_FB * kg_air(T)))) - 50.0
T_half_ratio = one_root(g_ratio, 0.0, 3000.0)
print(f"\nRadiation reaches half of ke0 for the firebrick spheres at "
      f"{cross_T[('Insulating fire brick, sphere', 5.0)]:.0f} degC holding ks = 0.20, and at "
      f"{T_half_ratio:.0f} degC holding ks/kg = 4.48.\nBoth are far below the 400 degC the paper "
      f"claims, so the conclusion this page reproduces does not turn on the choice.")
METRICS["radiation_half_temp_firebrick_sphere_C_ks_over_kg_const"] = T_half_ratio

# %% [markdown]
# So the low-temperature end of Figure 16 agrees with the table: the authors held
# $k_s/k_g$ fixed at 4.48 for the insulating firebrick, not $k_s$ at 0.20.
#
# With that ratio the firebrick spheres reach a radiation share of one half at
# 233 <!-- claim: radiation_half_temp_firebrick_sphere_C_ks_over_kg_const --> °C. The table and the figure
# of [the section on the terms switched on](#what-the-model-does-once-the-terms-are-switched-on) hold
# $k_s = 0.20$ for every temperature, which gives 265 <!-- claim: radiation_half_temp_firebrick_sphere_C --> °C.
# Both lie well below the paper's 400 °C.

# %% [markdown]
# ## Validation
#
# Six checks, then a defect-injection table covering every metric this page reports.
#
# ### V1. Equation (16) is Equation (15) with the radiation switched off
#
# The paper prints both, three lines apart, and never says they are the same
# equation. They must be: with $h_{rs} = h_{rv} = 0$ and $\gamma = 1$, the contact
# resistance collapses to $\varphi$ and Eq. (15) becomes Eq. (16). This tests the
# transcription of *both*, over random parameters, and a single mis-read term breaks
# it.

# %%
rng = np.random.default_rng(20260805)
N = 20000
P = dict(eps=rng.uniform(0.25, 0.75, N), beta=rng.uniform(0.5, 1.0, N),
         phi=rng.uniform(0.01, 0.20, N), Dp=rng.uniform(1e-4, 2e-2, N),
         ks=rng.uniform(0.1, 50.0, N), kg=rng.uniform(0.02, 0.07, N),
         t=rng.uniform(0.0, 1200.0, N))

a = eq15(P["eps"], P["beta"], np.ones(N), P["phi"], P["Dp"], P["ks"], P["kg"],
         np.zeros(N), np.zeros(N))
b = eq16(P["eps"], P["beta"], P["phi"], P["ks"], P["kg"])
r16 = float(np.max(np.abs(a / b - 1.0)))
print(f"V1  max relative residual Eq.(16) vs Eq.(15)|_(h_r=0, gamma=1) over {N} draws: {r16:.3e}")
METRICS["V1_identity_eq16_from_eq15"] = r16

# %% [markdown]
# ### V2. Equation (14) is the $k_g \to 0$ limit of Equation (13)
#
# The vacuum form is normalised on $k_s$ instead of $k_g$, so the check is that
# $(k_g/k_s)\times$Eq. (15) converges to Eq. (14) as $k_g \to 0$. It is a limit rather
# than an identity, so the right thing to report is the **order**, which must be
# exactly 1, the neglected term is $k_g/\varphi$ beside $D_p h_{rs}$.

# %%
hs, hv = h_rs(P["t"]), h_rv(P["t"], P["eps"])
scales = np.array([1e-3, 1e-4, 1e-5, 1e-6, 1e-7])
res = []
for s in scales:
    kgs = P["kg"] * s
    lhs = eq15(P["eps"], P["beta"], np.ones(N), P["phi"], P["Dp"], P["ks"], kgs, hs, hv) * kgs / P["ks"]
    rhs = eq14(P["eps"], P["beta"], P["Dp"], P["ks"], hs, hv)
    res.append(float(np.max(np.abs(lhs / rhs - 1.0))))
res = np.array(res)
orders = np.log10(res[:-1] / res[1:]) / np.log10(scales[:-1] / scales[1:])
for s, r in zip(scales, res):
    print(f"  kg scaled by {s:6.0e}: max relative residual {r:.3e}")
print(f"V2  observed order in kg: {orders} -> mean {orders.mean():.4f} (must be 1)")
METRICS["V2_eq14_limit_order"] = float(orders.mean())
METRICS["V2_eq14_residual_at_1e-7"] = float(res[-1])   # the smallest kg scale, 1e-7

# %% [markdown]
# ### V3. Equation (13) reassembled from Equations (9)–(12)
#
# Equation (13) is stated as following from the resistance network of Eqs. (9), (10)
# and (11). Rebuilding it from those, $q = (k_e^0/\Delta x)\Delta t
# = \delta(k_s/\Delta x)\Delta t + U_s(1-\epsilon-\delta)\Delta t + U_v\epsilon\Delta t$
# with $1/U_s = (N\Delta x)\{\gamma D_p/k_s + 1/(k_g/(\varphi D_p)+h_{rs})\}$,
# $1/U_v = N\Delta x/h_{rv}$ and $N\Delta x = \Delta x/(\beta D_p)$, is a second,
# independent transcription of the same physics. The two must agree to machine
# precision.

# %%
delta = rng.uniform(0.0, 1e-6, N)
lhs = eq13_from_network(P["eps"], P["beta"], np.ones(N), P["phi"], P["Dp"], P["ks"],
                        P["kg"], hs, hv, delta)
rhs = (delta * P["ks"] / P["kg"]
       + (1 - P["eps"] - delta) * P["beta"]
       / (1.0 * (P["kg"] / P["ks"]) + 1.0 / ((1 / P["phi"]) + P["Dp"] * hs / P["kg"]))
       + P["eps"] * P["beta"] * P["Dp"] * hv / P["kg"])
r13 = float(np.max(np.abs(lhs / rhs - 1.0)))
print(f"V3  max relative residual, Eq.(13) vs the Eq.(9)-(12) network: {r13:.3e}")
METRICS["V3_eq13_from_network"] = r13

# %% [markdown]
# ### V4. The apparatus constant, from a pymrm solve, and what it does *not* prove
#
# Discretise the annulus, extract the heat rate, and ask what multiplies $VI/\Delta t$
# to give back $k_e^0$. With a constant conductivity the problem is linear: one sparse
# solve per grid. The heat rate goes on a ladder of 100 to 800 cells; its observed
# orders come from successive differences, its Richardson limit is compared with the
# closed form $2\pi k\,\Delta t/\ln(r_o/r_i)$, and the finest difference is compared
# with the round-off floor of the solve.
#
# **It is not a fourth, independent confirmation of the factor of two.** `solve_annulus` returns
# `Qprime = 2.0*np.pi*r_f*flux`: the $2\pi$ is typed in by hand, in the same expression
# as the disputed constant. `construct_div(..., nu=1)` enforces only that $r\,q_r$ is
# uniform; it never supplies the $2\pi$, because per unit bed length the conductance is
# $2\pi k/\ln(r_o/r_i)$ and the $2\pi$ is a convention about what "per unit length"
# means, not a discretisation result. The cell below substitutes $\pi$ and $4\pi$ to
# show exactly that: with $\pi$ the route returns the printed Eq. (17) constant, which
# is the thing under dispute.
#
# So V4 is a **discretisation check against the closed form it re-implements**. The
# proof that Eq. (17) is a factor of two low is the paper's own Eq. (19), and that
# proof needs no decoration.

# %%
k0, Tin, Tout = 1.0, 500.0, 100.0
exact = lambda r: Tout + (Tin - Tout) * np.log(R_O / r) / np.log(R_O / R_I)
NS_V4 = (100, 200, 400, 800)        # cells; the profile error is read at 800


def annulus_study(c_ln, nu=1, ns=NS_V4):
    """Constant-k annulus on a ladder of cells: the problem is linear, one solve per grid.

    Returns the heat rate's observed orders (successive differences), its
    Richardson limit against the closed form 2 pi k dT / ln(r_o/r_i), the
    round-off companion (finest difference over cond(A) eps |Q|), the face
    spread of the heat rate, the profile error at 800 cells and the constant
    of Eq. (19) recovered from the 800-cell solve, against ``c_ln``.
    """
    Q, spread = {}, 0.0
    for n in sorted(set(ns) | {800}):
        _, r_c, T, Qp = solve_annulus(n, Tin, Tout, k_const=k0, nu=nu)
        Q[n] = float(Qp[0])
        spread = max(spread, float(np.ptp(Qp) / abs(Qp[0])))
        if n == 800:
            err800 = float(np.max(np.abs(T - exact(r_c))) / (Tin - Tout))
    study = observed_orders(lambda n: Q[n], ns)
    Q_exact = 2 * np.pi * k0 * (Tin - Tout) / np.log(R_O / R_I)
    ops = annulus_operators(ns[-1], Tin, Tout, nu)
    cond = np.linalg.cond((ops["div"] @ (-k0 * ops["grad"])).toarray())
    c_pymrm = k0 * (Tin - Tout) / (Q[800] * L_BED / 0.860)   # kcal/hr -> watts, the paper's factor
    return {"V4_annulus_order_min": float(np.min(study["orders"])),
            "V4_annulus_order_max": float(np.max(study["orders"])),
            "V4_annulus_extrapolated_vs_closed_form": float(abs(study["extrapolated"] / Q_exact - 1)),
            "V4_annulus_roundoff_margin": float(abs(Q[ns[-1]] - Q[ns[-2]])
                                                / (cond * np.finfo(float).eps * abs(Q[ns[-1]]))),
            "V4_annulus_face_spread": spread,
            "V4_annulus_profile_err_n800": err800,
            "V4_pymrm_constant_vs_printed_pct": float(100 * (c_pymrm / 0.743 - 1)),
            "V4_pymrm_vs_closed_form": float(abs(c_pymrm / c_ln - 1)),
            "_Q": Q, "_Q_exact": Q_exact, "_orders": study["orders"], "_c_pymrm": c_pymrm}


V4 = annulus_study(c_two_pi_ln)
print("constant k: linear, one sparse solve per grid")
for n in NS_V4:
    print(f"  n = {n:4d}   heat rate / closed form - 1 = {V4['_Q'][n] / V4['_Q_exact'] - 1:+.3e}")
print(f"observed orders of the heat rate (successive differences): "
      + ", ".join(f"{o:.4f}" for o in V4["_orders"]))
print(f"Richardson limit against the closed form: {V4['V4_annulus_extrapolated_vs_closed_form']:.1e}")
print(f"finest difference over the round-off floor cond(A) eps |Q|: "
      f"{V4['V4_annulus_roundoff_margin']:.0f}")
print(f"heat rate through every face, largest spread over the ladder: "
      f"{V4['V4_annulus_face_spread']:.1e} (the divergence telescopes)")
print(f"profile error at 800 cells, max|T - exact|/dT: {V4['V4_annulus_profile_err_n800']:.3e}")
c_pymrm = V4["_c_pymrm"]
print(f"    constant recovered from the pymrm nu=1 solve: {c_pymrm:.6f}")
print(f"    printed Eq. (19):                             0.743   "
      f"({100 * (c_pymrm / 0.743 - 1):+.4f} %)")
print(f"    closed form with 2 pi l and exact ln:         {c_two_pi_ln:.6f}   "
      f"(the 800-cell solve is {V4['V4_pymrm_vs_closed_form']:.1e} from it)")
print("\nWhere that 2 pi comes from: it is TYPED, not solved for. Re-running the same solve with")
print("the prefactor changed and nothing else:")
for lab, pref in [("1.0*np.pi (Eq. 17 as printed)", 1.0), ("2.0*np.pi (correct)", 2.0),
                  ("4.0*np.pi", 4.0)]:
    _, _, _, Qz = solve_annulus(800, Tin, Tout, k_const=k0)
    Qz = Qz / (2.0 * np.pi) * (pref * np.pi)
    print(f"    {lab:30s} -> constant {k0 * (Tin - Tout) / (Qz[0] * L_BED / 0.860):.6f}")
print("So V4 tests the DISCRETISATION, not the geometry constant. Only the nu=1 -> nu=0")
print("break row tests the geometry.")
METRICS.update({k: v for k, v in V4.items() if not k.startswith("_")})

# %% [markdown]
# The discretised cylindrical solve lands on the exact-$\ln$ closed form to its
# printed discretisation error, and the printed 0.743 sits below it by the printed
# deviation, which is the paper's rounding of $\ln 10$ to 2.3.
#
# ### V5. Emissivity, the constant the paper never prints, and the one evaluation point everything else sits on
#
# $p$ enters Eqs. (7) and (8) and is nowhere given. Every other calculation on this
# page uses $p = 1$, and **at $p = 1$ the two coefficients are numerically identical**:
# Eq. (7)'s $p/(2-p)$ is 1, Eq. (8)'s $1 + [\epsilon/2(1-\epsilon)](1-p)/p$ is 1, and
# both collapse to the black-body $0.1952\,(T/100)^3$ independently of $\epsilon$. That
# makes every other metric on this page blind to the *entire* emissivity structure of
# both equations: Eqs. (7) and (8) could be exchanged wholesale and, before the V5
# family below existed, exactly **one** metric of 53 would have noticed, and that one
# was V5 itself, the output of the assumption under test.
#
# This is the `A1.8` exposure, every check standing at one evaluation point of a
# branched model. So V5 evaluates away from that point as well, and the break table
# below carries three injections that attack the $p$-structure directly.

# %%
print("iron spheres, Table 4 parameters")
base = None
for p in (1.0, 0.9, 0.8, 0.6):
    v = [float(sweep(iron, T, p=p)[0]) for T in (400.0, 1000.0)]
    if base is None:
        base = v
    print(f"  p = {p:.1f}:  ke0/kg = {v[0]:6.2f} at 400 degC ({100 * (v[0] / base[0] - 1):+5.1f} %), "
          f"{v[1]:6.2f} at 1000 degC ({100 * (v[1] / base[1] - 1):+5.1f} %)")
p08 = float(sweep(iron, 1000.0, p=0.8)[0])
METRICS["V5_emissivity_p08_vs_p10_at_1000C_pct"] = float(100 * (p08 / base[1] - 1))
print(f"\nA plausible p = 0.8 moves the 1000 degC value by "
      f"{100 * (p08 / base[1] - 1):+.1f} %. Every radiation number on this page carries that.")

print(f"\nThe collapse at p = 1, and what it hides. h_rs/h_rv at eps = 0.40:")
for p in (1.0, 0.8, 0.6):
    print(f"  p = {p:.1f}:  h_rs = {h_rs(500.0, p):.5f}   h_rv = {h_rv(500.0, 0.40, p):.5f}   "
          f"ratio {h_rs(500.0, p) / h_rv(500.0, 0.40, p):.5f}")
METRICS["V5_hrs_over_hrv_at_p06_eps040"] = float(h_rs(500.0, 0.6) / h_rv(500.0, 0.40, 0.6))
METRICS["V5_hrs_p06_over_blackbody"] = float(h_rs(500.0, 0.6) / h_rs(500.0, 1.0))
METRICS["V5_hrv_eps_spread_at_p06_pct"] = float(
    100 * (h_rv(500.0, 0.30, 0.6) / h_rv(500.0, 0.50, 0.6) - 1))
METRICS["V5_emissivity_p06_vs_p10_at_1000C_pct"] = float(
    100 * (float(sweep(iron, 1000.0, p=0.6)[0]) / base[1] - 1))
print(f"  Eq. (7)'s p-group alone at p = 0.6      : {METRICS['V5_hrs_p06_over_blackbody']:.5f} "
      f"(= 0.6/1.4)")
print(f"  Eq. (8)'s eps-group, 0.30 vs 0.50 at p = 0.6: "
      f"{METRICS['V5_hrv_eps_spread_at_p06_pct']:+.2f} % -- exactly zero at p = 1")

# %% [markdown]
# ### V6. Defect injection
#
# `recompute()` below rebuilds every number of the sections above, and of the
# reduction-bias section further down, from the data, with optional defects passed as
# arguments: a mis-read constant, a swapped equation group, a shifted column, the
# Cartesian divergence, a loose stopping rule. An assertion checks that it reproduces
# the narrative cells before any defect goes in. The claims each defect fails are
# decided in the [Claims](#claims) section at the end, once every claim is registered.
#
# **Every row perturbs an input and watches a number move, so no row can catch a
# baseline that is wrong rather than insensitive.** Section 4's three identical
# deviations are the worked example: they look like confirmation and are one number
# printed twice. The defence is a second computation from an independent source,
# [The curves the authors drew](#the-curves-the-authors-drew), which compares this
# page's Eq. (15) against numbers the paper printed and this page never otherwise
# touches.

# %%
def recompute(ell_factor=2.0, Di=DI_M, kg_flat=None, hr_scale=1.0, p=1.0,
              gamma_ring=None, beta_random=None, ks_fine=None, reciprocal=False,
              rings_ordinary=False, exp_shift=False, t1_shift=False, nu=1, eq15_kind="ok",
              eq13_kind="ok", drop_phi_pair=None, phi_beta=1.0, phi_gamma=1.0,
              swap_hr=False, hrs_kind="ok", hrv_kind="ok", t1_ref15_raschig=False,
              f12_pad=0.0, method="newton", tol=1e-8, read_err=None,
              tm_solved=False, swap_lines=False, flat_gas=False, est_col="est_ks"):
    """Recompute EVERY published metric under an optional injected defect.

    Called once with no arguments for the baseline, then once per row of the break
    table.  Keeping one function means a metric cannot quietly escape the table.
    """
    M = {}
    kgf = (lambda t: np.full_like(np.asarray(t, float), kg_air(kg_flat))) if kg_flat is not None else kg_air

    # --- variant radiation coefficients, for the p-structure injections ----------
    def HS(t_C, pp=None):
        pp = p if pp is None else pp
        g = (2*pp/(1+pp)) if hrs_kind == "pgroup2" else (pp/(2.0 - pp))
        return hr_scale * SIG4 * g * ((t_C + 273.0)/100.0)**3

    def HV(t_C, eps, pp=None):
        pp = p if pp is None else pp
        eg = ((1-eps)/(2*eps)) if hrv_kind == "epsinv" else (eps/(2*(1-eps)))
        return hr_scale * SIG4 / (1.0 + eg*(1-pp)/pp) * ((t_C + 273.0)/100.0)**3

    if swap_hr:
        HS, HV = (lambda t, pp=None, _v=HV: _v(t, 0.40, pp)), (lambda t, e, pp=None, _s=HS: _s(t, pp))

    # --- variant equation forms, for the identity checks -------------------------
    def e15(eps, beta, gamma, phi, Dp, ks, kg, hrs, hrv):
        if eq15_kind == "signflip":
            return beta*(1-eps)/(gamma*(kg/ks) - 1/((1/phi)+Dp*hrs/kg)) + eps*beta*Dp*hrv/kg
        if eq15_kind == "phiinv":
            return eq15(eps, beta, gamma, 1.0/phi, Dp, ks, kg, hrs, hrv)
        if eq15_kind == "nogamma":
            return beta*(1-eps)/(1/((1/phi)+Dp*hrs/kg)) + eps*beta*Dp*hrv/kg
        return eq15(eps, beta, gamma, phi, Dp, ks, kg, hrs, hrv)

    # --- A. the apparatus constants ---------------------------------------------
    c_pf = 0.860*2.3*np.log10(D0_M/Di)/(1.0*np.pi*L_BED)
    c_ok = 0.860*2.3*np.log10(D0_M/Di)/(ell_factor*np.pi*L_BED)
    c_ln = 0.860*np.log(D0_M/Di)/(ell_factor*np.pi*L_BED)
    M["eq17_as_printed_over_eq19_ratio"] = c_pf/0.743
    M["eq19_constant_2pi_vs_printed_pct"] = 100*(c_ok/0.743 - 1)
    M["eq19_constant_exact_ln_vs_printed_pct"] = 100*(c_ln/0.743 - 1)
    M["table4_ks_over_kg_roundtrip_pct"] = float(100*(0.20/kgf(400.0)/4.48 - 1))

    # --- B. Table 1 --------------------------------------------------------------
    shaped = t1.solid.str.contains("Raschig|saddle", case=False)
    rng_m = t1.solid.str.contains("Raschig", case=False)
    o = ab if rings_ordinary else ab[~shaped]
    kfb = KS_OVER_KG_FB
    M["alpha_beta_ordinary_mean"] = float(o.mean())
    M["alpha_beta_ordinary_in_printed_band_frac"] = float(
        ((o >= 0.1-1e-9) & (o <= 0.14+1e-9)).sum()/len(o))
    M["alpha_beta_ring_over_ordinary_ratio"] = float(ab[rng_m].mean()/o.mean())
    M["alpha_beta_theory_over_observed_lower"] = float(0.179*0.82/o.mean())
    t1x = t1.copy()
    if t1_shift:
        t1x["ke0_over_kg"] = t1x.ke0_over_kg.shift(1)
    _sd = t1x.dropna(subset=["ke0_over_kg"])
    M["static_dynamic_crossover_PeM_median"] = float(
        (_sd.ke0_over_kg.astype(float)/_sd.alpha_beta.astype(float)).median())

    # --- C. the paper's own comparison ------------------------------------------
    t3x = t3.copy()
    M["table3_ks_estimated_rows"] = float(t3x[est_col].sum())
    if exp_shift:
        t3x["exp_ke0_over_kg"] = t3x.exp_ke0_over_kg.shift(1)
    hv_ = t3x[t3x.exp_ke0_over_kg.notna()]
    dv = (100*(hv_.exp_ke0_over_kg/hv_.calcd_ke0_over_kg - 1) if reciprocal
          else 100*(hv_.calcd_ke0_over_kg/hv_.exp_ke0_over_kg - 1))
    M["paper_calcd_vs_exp_mean_abs_pct"] = float(dv.abs().mean())
    M["paper_calcd_vs_exp_bias_pct"] = float(dv.mean())
    M["paper_calcd_vs_exp_worst_abs_pct"] = float(dv.abs().max())
    M["paper_calcd_vs_exp_mean_abs_pct_no_celite"] = float(dv[hv_.reference != 5].abs().mean())
    M["paper_calcd_vs_exp_bias_se_pct"] = float(dv.std(ddof=1) / np.sqrt(len(dv)))
    if t1_ref15_raschig:      # pair reference 15 by ROW ORDER instead of by packing
        t1x = pd.concat([t1x[t1x.reference != 15],
                         t1x[(t1x.reference == 15) & t1x.solid.str.contains("Raschig")]])
    cx = cross_table(t1x, t3x)
    M["table1_vs_table3_exp_max_abs_pct"] = float(cx.dev_pct.abs().max())
    M["table1_vs_table3_identical_rows"] = float((cx.dev_pct.abs() < 1e-12).sum())
    M["table1_vs_table3_daggered_rows"] = float(cx.daggered.sum())

    # --- D. phi inversion, decomposition, deletion -------------------------------
    ww = t3.copy()
    ww["kg"] = np.where(air, kgf(t3.temp_C.values), np.nan)

    def fw(row, phi, **kw):
        eps, ks, kg = row.eps, row.ks_kcal_m_hr_C, row.kg
        if np.isnan(row.Dp_mm):
            return eq16(eps, phi_beta, phi, ks, kg)
        Dp = row.Dp_mm*1e-3
        hs_ = 0.0 if kw.get("drop_hrs") else HS(row.temp_C)
        hv2 = 0.0 if kw.get("drop_hrv") else HV(row.temp_C, eps)
        return e15(eps, kw.get("beta", phi_beta), kw.get("gamma", phi_gamma),
                   phi, Dp, ks, kg, hs_, hv2)

    def inv_row(row, **kw):
        eps, ks, kg, tgt = row.eps, row.ks_kcal_m_hr_C, row.kg, row.calcd_ke0_over_kg
        if np.isnan(kg):
            return np.nan
        if np.isnan(row.Dp_mm):
            return (1.0 - eps)/tgt - kg/ks
        Dp = row.Dp_mm*1e-3
        hs_ = 0.0 if kw.get("drop_hrs") else HS(row.temp_C)
        hv2 = 0.0 if kw.get("drop_hrv") else HV(row.temp_C, eps)
        res = tgt - eps*Dp*hv2/kg
        if res <= 0:
            return np.nan
        c = (1.0 - eps)/res - phi_gamma*kg/ks
        if c <= 0 or (1.0/c - Dp*hs_/kg) <= 0:
            return np.nan
        return 1.0/(1.0/c - Dp*hs_/kg)

    ww["phi_implied"] = [inv_row(r) for _, r in ww.iterrows()]
    wa_ = ww[air]
    a40 = wa_[np.isclose(wa_.eps, 0.40)].phi_implied.dropna()
    a40n5 = wa_[np.isclose(wa_.eps, 0.40) & (wa_.reference != 5)].phi_implied.dropna()
    M["phi_implied_spread_at_eps040"] = float(a40.max()/a40.min())
    M["phi_implied_spread_at_eps040_no_celite"] = float(a40n5.max()/a40n5.min())
    M["phi_implied_median_at_eps040"] = float(a40.median())

    pr = t4[["eps", "phi"]].drop_duplicates()
    pr = pr[pr.eps <= 0.60].sort_values("eps")
    if drop_phi_pair is not None:
        pr = pr[~np.isclose(pr.eps, drop_phi_pair)]
    cf = np.polyfit(pr.eps, np.log(pr.phi), 1)
    pl = lambda e: np.exp(np.polyval(cf, e))
    M["phi_line_at_eps040_vs_printed_0034_pct"] = float(100*(pl(0.40)/0.034 - 1))
    fwv = np.array([fw(r, pl(r.eps)) for _, r in wa_.iterrows()])
    M["forward_from_phi_line_vs_calcd_mean_abs_pct"] = float(
        np.mean(np.abs(100*(fwv/wa_.calcd_ke0_over_kg.values - 1))))
    hem = wa_.exp_ke0_over_kg.notna().values
    M["forward_from_phi_line_vs_exp_mean_abs_pct"] = float(
        np.mean(np.abs(100*(fwv[hem]/wa_.exp_ke0_over_kg.values[hem] - 1))))

    M.update(table3_study(e15, HS, HV, kgf, swap_lines, flat_gas)[1])
    M["ks_equals_kg_ratio_eps040"] = float(e15(0.40, 1.0, 1.0, 0.034, 0.0, 1.0, 1.0, 0.0, 0.0))
    for _f, _names in ((lambda: fig13_study(e15, HS, HV, kgf), F13),
                       (lambda: shares_800(e15, HS, HV, kgf)[1], SHM), (lambda: bound_study(e15), HSM)):
        try:
            M.update(_f())
        except ValueError:                      # the best phi lies on the end of its range
            M.update({k: np.nan for k in _names})

    dd2 = wa_[wa_.Dp_mm.notna()]
    M["phi_implied_dp_rows_min"] = float(dd2.phi_implied.min())
    M["phi_implied_dp_rows_max"] = float(dd2.phi_implied.max())
    M["phi_implied_rows_below_printed"] = float((dd2.phi_implied < PHI_PRINTED_LO).sum())
    vr, hr_c = [], []
    for _, r in dd2.iterrows():
        kg, ks, eps, Dp = r.kg, r.ks_kcal_m_hr_C, r.eps, r.Dp_mm*1e-3
        hs_, hv2 = HS(r.temp_C), HV(r.temp_C, eps)
        vr.append(100*(eps*Dp*hv2/kg)/r.calcd_ke0_over_kg)
        hr_c.append(100*(Dp*hs_/kg)/((1/r.phi_implied) + Dp*hs_/kg))
    M["table3_max_void_radiation_share_pct"] = float(np.max(vr))
    M["table3_max_hrs_share_of_contact_pct"] = float(np.max(hr_c))

    def cm(row, **kw):
        tgt = row.calcd_ke0_over_kg
        ends = [fw(row, 1e-4, **kw), fw(row, 1.0, **kw)]
        if (ends[0] - tgt)*(ends[1] - tgt) <= 0:
            return 0.0
        return 100*min(abs(v/tgt - 1) for v in ends)

    def pn(row, **kw):
        f = lambda ph: fw(row, ph, **kw) - row.calcd_ke0_over_kg
        roots = find_roots(f, 1e-8, 10.0, log=True, xtol=1e-14)["roots"]
        if len(roots) > 1:
            raise ValueError(f"more than one phi reproduces the row: {roots}")
        return float(roots[0]) if roots else np.nan      # no phi in the bracket: unmatched

    for key, kw in [("hrs", dict(drop_hrs=True)), ("hrv", dict(drop_hrv=True)),
                    ("gamma", dict(gamma=0.0)), ("control_beta_half", dict(beta=0.5*phi_beta))]:
        sh_ = np.array([cm(r, **kw) for _, r in dd2.iterrows()])
        M[f"delete_{key}_rows_unmatched"] = float((sh_ > 1e-9).sum())
        if key == "hrv":
            M["delete_hrv_worst_shortfall_pct"] = float(sh_.max())
        if key == "control_beta_half":
            M["delete_control_beta_half_worst_shortfall_pct"] = float(sh_.max())
        if key in ("hrs", "gamma"):
            nd_ = np.array([pn(r, **kw) for _, r in dd2.iterrows()])
            M[f"delete_{key}_max_phi_needed"] = (float(np.nanmax(nd_)) if np.isfinite(nd_).any()
                                                 else np.nan)
            if key == "hrs":
                M["delete_hrs_min_phi_needed"] = (float(np.nanmin(nd_)) if np.isfinite(nd_).any()
                                                  else np.nan)
                M["delete_hrs_rows_phi_below_printed"] = float(np.nansum(nd_ < PHI_PRINTED_LO))
            M[f"delete_{key}_rows_phi_above_printed"] = float(np.nansum(nd_ > PHI_PRINTED_HI))
            if key == "gamma":
                M["delete_gamma_rows_off_fig9_axis"] = float(np.nansum(nd_ > PHI_FIG9_TOP))
    ph_ = np.array([inv_row(r, drop_hrs=True) for _, r in dd2.iterrows()])
    bk_ = np.array([fw(r, q, drop_hrs=True) for (_, r), q in zip(dd2.iterrows(), ph_)])
    M["delete_hrs_exact_reproduction_resid"] = float(
        np.max(np.abs(bk_/dd2.calcd_ke0_over_kg.values - 1)))
    M["delete_hrs_max_phi_shift_pct"] = float(
        np.nanmax(np.abs(100*(ph_/dd2.phi_implied.values - 1))))

    # --- E. Table 4 sweeps -------------------------------------------------------
    def swp(row, T, gg=None, bb=None, kks=None):
        kg = kgf(T)
        Dp = row.Dp_mm*1e-3
        ks = row.ks_kcal_m_hr_C if kks is None else kks
        g = (row.gamma if gg is None else gg)
        b = (row.beta if bb is None else bb)
        hs_, hv2 = HS(T), HV(T, row.eps)
        full = e15(row.eps, b, g, row.phi, Dp, ks, kg, hs_, hv2)
        nor = e15(row.eps, b, g, row.phi, Dp, ks, kg, 0.0, 0.0)
        return full, 100*(1 - nor/full)

    for key, (nm, dp) in {"iron_sphere": ("Iron sphere", 11.0),
                          "firebrick_sphere": ("Insulating fire brick, sphere", 5.0),
                          }.items():
        rr_ = t4[(t4.solid == nm) & np.isclose(t4.Dp_mm, dp)].iloc[0]
        kks = None
        g_ = lambda T: swp(rr_, T, kks=kks)[1] - 50.0
        try:
            M[f"radiation_half_temp_{key}_C"] = one_root(g_, 0.0, 3000.0)
        except ValueError:                      # no single crossing on 0 to 3000 degC
            M[f"radiation_half_temp_{key}_C"] = np.nan
    _rf = t4[(t4.solid == "Cement clinker") & np.isclose(t4.Dp_mm, 0.18)].iloc[0]
    M["radiation_share_fine_clinker_at_1200C_pct"] = float(
        swp(_rf, kgt.temp_C.max(), kks=ks_fine)[1])
    for key, (nm, dp) in {"fine_clinker": ("Cement clinker", 0.18),
                          "coarse_clinker": ("Cement clinker", 5.0),
                          "iron_sphere": ("Iron sphere", 11.0)}.items():
        rr_ = t4[(t4.solid == nm) & np.isclose(t4.Dp_mm, dp)].iloc[0]
        kks = ks_fine if (key == "fine_clinker" and ks_fine is not None) else None
        v = swp(rr_, Tp, kks=kks)[0]
        M[f"{key}_spread_pct_200_1000C"] = float(100*(v.max()/v.min() - 1))
    br = beta_random if beta_random is not None else ran.beta
    gr = gamma_ring if gamma_ring is not None else reg.gamma
    rat = swp(ran, Tp, gg=gr, bb=br)[0]/swp(reg, Tp, gg=gr)[0]
    M["raschig_random_over_regular_at_600C"] = float(
        swp(ran, 600.0, gg=gr, bb=br)[0]/swp(reg, 600.0, gg=gr)[0])
    M["raschig_random_over_regular_min_pct"] = float(100*(rat.min() - 1))
    M["raschig_random_over_regular_max_pct"] = float(100*(rat.max() - 1))
    M["gamma_printed_decimal_cost_at_400C_pct"] = float(
        100*(swp(reg, 400.0, gg=0.0134)[0]/swp(reg, 400.0, gg=gr)[0] - 1))
    _ka = dict(eps=iron.eps, beta=iron.beta, gamma=iron.gamma, phi=iron.phi,
               Dp=iron.Dp_mm*1e-3, ks=iron.ks_kcal_m_hr_C, kg=kgf(1000.0))
    _k10 = e15(_ka["eps"], _ka["beta"], _ka["gamma"], _ka["phi"], _ka["Dp"], _ka["ks"], _ka["kg"],
               HS(1000.0), HV(1000.0, iron.eps))
    _k08 = e15(_ka["eps"], _ka["beta"], _ka["gamma"], _ka["phi"], _ka["Dp"], _ka["ks"], _ka["kg"],
               HS(1000.0, 0.8), HV(1000.0, iron.eps, 0.8))
    _k06 = e15(_ka["eps"], _ka["beta"], _ka["gamma"], _ka["phi"], _ka["Dp"], _ka["ks"], _ka["kg"],
               HS(1000.0, 0.6), HV(1000.0, iron.eps, 0.6))
    M["V5_emissivity_p08_vs_p10_at_1000C_pct"] = float(100*(_k08/_k10 - 1))
    M["V5_emissivity_p06_vs_p10_at_1000C_pct"] = float(100*(_k06/_k10 - 1))
    M["V5_hrs_over_hrv_at_p06_eps040"] = float(HS(500.0, 0.6)/HV(500.0, 0.40, 0.6))
    M["V5_hrs_p06_over_blackbody"] = float(HS(500.0, 0.6)/HS(500.0, 1.0))
    M["V5_hrv_eps_spread_at_p06_pct"] = float(100*(HV(500.0, 0.30, 0.6)/HV(500.0, 0.50, 0.6) - 1))

    # --- E2. the authors' own printed theoretical curves --------------------------
    def swp_row(row, T, ks=None, bb=None):
        kg = kgf(T)
        return e15(row.eps, row.beta if bb is None else bb, row.gamma, row.phi,
                   row.Dp_mm*1e-3, row.ks_kcal_m_hr_C if ks is None else ks, kg,
                   HS(T), HV(T, row.eps))

    fcx, fbm = fcurves, fcurves.solid.str.startswith("Insulating")
    bof = lambda r: (float(r.beta_curve) if np.isfinite(r.beta_curve) else None)
    dvc = np.array([100*(float(swp_row(t4_row(r.solid, r.Dp_mm), r.t_C, bb=bof(r)))
                         / r.ke0_over_kg_read - 1) for _, r in fcx[~fbm].iterrows()])
    M["fig13to17_curve_ends_mean_abs_pct"] = float(np.abs(dvc).mean())
    M["fig13to17_curve_ends_worst_abs_pct"] = float(np.abs(dvc).max())
    def _c08(r):
        rw = t4_row(r.solid, r.Dp_mm)
        b_ = bof(r)
        return float(e15(rw.eps, rw.beta if b_ is None else b_, rw.gamma, rw.phi, r.Dp_mm*1e-3,
                         rw.ks_kcal_m_hr_C, kgf(r.t_C), HS(r.t_C, 0.8), HV(r.t_C, rw.eps, 0.8)))

    dv08 = np.array([100*(_c08(r)/r.ke0_over_kg_read - 1) for _, r in fcx[~fbm].iterrows()])
    M["fig13to17_curve_ends_mean_abs_pct_at_p08"] = float(np.abs(dv08).mean())

    def _dev_p(pp, off=0.0):
        out = []
        for _, r in fcx[~fbm].iterrows():
            rw, b_ = t4_row(r.solid, r.Dp_mm), bof(r)
            out.append(100*(float(e15(rw.eps, rw.beta if b_ is None else b_, rw.gamma, rw.phi,
                                      r.Dp_mm*1e-3, rw.ks_kcal_m_hr_C, kgf(r.t_C), HS(r.t_C, pp),
                                      HV(r.t_C, rw.eps, pp)))/(r.ke0_over_kg_read + off) - 1))
        return np.array(out)

    rde = 100*(CURVE_READ_ERR if read_err is None else read_err)/fcx.loc[~fbm, "ke0_over_kg_read"].values
    d09_ = _dev_p(0.9)
    M["fig13to17_reading_error_mean_pct"] = float(rde.mean())
    M["fig13to17_curve_ends_se_pct"] = float(dvc.std(ddof=1)/np.sqrt(len(dvc)))
    M["fig13to17_curve_ends_positive_count"] = float((dvc > 0).sum())
    M["fig13to17_within_reading_error_p10"] = float((np.abs(dvc) <= rde).sum())
    M["fig13to17_within_reading_error_p09"] = float((np.abs(d09_) <= rde).sum())
    M["fig13to17_mean_dev_pct_at_p09"] = float(d09_.mean())
    M["fig13to17_mean_dev_pct_at_p08"] = float(dv08.mean())
    try:
        M["fig13to17_p_zero_mean_dev"] = one_root(lambda pp: _dev_p(pp).mean(), 0.5, 1.0, n_scan=11)
    except ValueError:                          # no single zero of the mean on 0.5 <= p <= 1
        M["fig13to17_p_zero_mean_dev"] = np.nan
    _roff = CURVE_READ_ERR if read_err is None else read_err
    for _k, _o in (("lo", -_roff), ("hi", _roff)):    # every reading shifted by one offset
        try:
            M[f"fig13to17_p_zero_offset_{_k}"] = one_root(
                lambda pp, o=_o: _dev_p(pp, o).mean(), 0.5, 1.0, n_scan=11)
        except ValueError:
            M[f"fig13to17_p_zero_offset_{_k}"] = np.nan
    fk = np.array([[100*(float(swp_row(t4_row(r.solid, r.Dp_mm), r.t_C))/r.ke0_over_kg_read - 1),
                    100*(float(swp_row(t4_row(r.solid, r.Dp_mm), r.t_C, ks=kfb*kgf(r.t_C)))
                         / r.ke0_over_kg_read - 1)] for _, r in fcx[fbm].iterrows()])
    M["firebrick_curve_ends_mean_abs_pct_ks_const"] = float(np.abs(fk[:, 0]).mean())
    M["firebrick_curve_ends_mean_abs_pct_ratio_const"] = float(np.abs(fk[:, 1]).mean())
    _fbs = t4_row("Insulating fire brick, sphere", 5.0)
    _gr = lambda T: 100*(1 - float(e15(_fbs.eps, _fbs.beta, _fbs.gamma, _fbs.phi,
                                       _fbs.Dp_mm*1e-3, kfb*kgf(T), kgf(T), 0.0, 0.0))
                         / float(swp_row(_fbs, T, ks=kfb*kgf(T)))) - 50.0
    try:
        M["radiation_half_temp_firebrick_sphere_C_ks_over_kg_const"] = one_root(_gr, 0.0, 3000.0)
    except ValueError:
        M["radiation_half_temp_firebrick_sphere_C_ks_over_kg_const"] = np.nan

    # --- F. the printed identities ----------------------------------------------
    aa = e15(P["eps"], P["beta"], np.ones(N), P["phi"], P["Dp"], P["ks"], P["kg"],
             np.zeros(N), np.zeros(N))
    M["V1_identity_eq16_from_eq15"] = float(np.max(np.abs(aa/b - 1.0)))
    rs_ = []
    for sc in scales:
        kgs = P["kg"]*sc
        lh = e15(P["eps"], P["beta"], np.ones(N), P["phi"], P["Dp"], P["ks"], kgs, hs, hv)*kgs/P["ks"]
        rs_.append(float(np.max(np.abs(lh/eq14(P["eps"], P["beta"], P["Dp"], P["ks"], hs, hv) - 1))))
    rs_ = np.array(rs_)
    M["V2_eq14_limit_order"] = float(np.mean(np.log10(rs_[:-1]/rs_[1:])
                                             / np.log10(scales[:-1]/scales[1:])))
    M["V2_eq14_residual_at_1e-7"] = float(rs_[-1])
    # beta enters eq13_from_network only through N = 1/(beta Dp); beta -> 1 injects N = 1/Dp
    beta_N = P["beta"] if eq13_kind == "ok" else np.ones(N)
    lh13 = eq13_from_network(P["eps"], beta_N, np.ones(N), P["phi"], P["Dp"],
                             P["ks"], P["kg"], hs, hv, delta)
    M["V3_eq13_from_network"] = float(np.max(np.abs(lh13/rhs - 1.0)))

    # --- G. the annulus ----------------------------------------------------------
    M.update({k: v for k, v in annulus_study(c_ln, nu=nu).items() if not k.startswith("_")})

    # --- H. the reduction bias ---------------------------------------------------
    def ke0_i(T):
        kg = kgf(T)
        return kg*e15(iron.eps, iron.beta, iron.gamma, iron.phi, iron.Dp_mm*1e-3,
                      iron.ks_kcal_m_hr_C, kg, HS(T),
                      HV(T, iron.eps))
    frac = straight_mean_fraction(Di / 2, R_O, nu)
    M["tm_fraction_straight"] = frac
    _, rcc, Tcc, _ = solve_annulus(400, 900.0, 100.0, k_const=1.0, nu=nu)
    volc = 2*np.pi*rcc*np.diff(np.linspace(R_I, R_O, 401))
    volc /= volc.sum()
    M["tm_fraction_of_dT_constant_k"] = float((900.0 - np.sum(volc*Tcc))/800.0)
    M["nonstraightness_constant_k"] = float(
        np.max(np.abs(Tcc - np.polyval(np.polyfit(rcc, Tcc, 1), rcc)))/800.0)
    M.update(packing_bias(e15, HS, HV, kgf, frac)[1])

    # --- H2. at the FIVE temperature drops Figure 12 actually shows -----
    bi12, bs12, ns12, dT12, sp12, kid = [], [], [], [], [], []
    for _, q in f12.iterrows():
        Ti_, To_ = float(q.t_inside_C) + f12_pad, float(q.t_outside_C) - f12_pad
        dT = Ti_ - To_
        dT12.append(dT)
        rf_, rc_, T_, Q_ = solve_annulus(400, Ti_, To_, kfun=ke0_i, nu=nu, method=method, tol=tol)
        sp12.append(float(np.ptp(Q_)/abs(Q_[0])))
        vol = 2*np.pi*rc_*np.diff(rf_)
        vol /= vol.sum()
        ka = float(Q_[0]/(2*np.pi)*np.log(R_O/R_I)/dT)
        tm_v = float(np.sum(vol*T_))
        bs12.append(100*(ka/ke0_i(tm_v) - 1))
        bi12.append(100*(ka/ke0_i(tm_v if tm_solved else Ti_ - frac*dT) - 1))
        Tg_ = np.linspace(To_, Ti_, 20001)
        kid.append(abs(ka/float(np.trapezoid(ke0_i(Tg_), Tg_)/dT) - 1))
        ns12.append(float(np.max(np.abs(T_ - np.polyval(np.polyfit(rc_, T_, 1), rc_)))/dT))
    M["fig12_dT_min_C"] = float(np.min(dT12))
    M["fig12_dT_max_C"] = float(np.max(dT12))
    M["reduction_bias_min_pct"] = float(np.min(bi12))
    M["reduction_bias_max_pct"] = float(np.max(bi12))
    M["reduction_bias_solved_tm_min_pct"] = float(np.min(bs12))
    M["reduction_bias_solved_tm_max_pct"] = float(np.max(bs12))
    M["k_app_vs_closed_form_identity"] = float(np.max(kid))
    M["nonstraightness_varK_at_fig12_max"] = float(np.max(ns12))
    M["straightness_factor_at_fig12_min"] = float(
        M["nonstraightness_constant_k"]/np.max(ns12))
    M["annulus_varK_face_spread_max"] = float(np.max(sp12))
    return M


def packing_bias(e15=eq15, HS=h_rs, HV=h_rv, kgf=kg_air, frac=None):
    """The reduction bias of every Table 4 packing at Figure 12's five drops, authors' t_m."""
    frac = straight_mean_fraction() if frac is None else frac
    out = []
    for _, r in t4.iterrows():
        def k0(T, r=r):
            kg = kgf(T)
            ks = r.ks_over_kg_printed * kg if np.isfinite(r.ks_over_kg_printed) else r.ks_kcal_m_hr_C
            return kg * e15(r.eps, r.beta, r.gamma, r.phi, r.Dp_mm * 1e-3, ks, kg, HS(T), HV(T, r.eps))
        v = [reduction_bias_pct(k0, float(q.t_inside_C), float(q.t_outside_C), frac)
             for _, q in f12.iterrows()]
        out.append(dict(solid=r.solid, Dp_mm=r.Dp_mm, bias_min=min(v), bias_max=max(v)))
    d = pd.DataFrame(out)
    fine_, fb_ = d[d.Dp_mm == 0.18], d[d.solid.str.startswith("Insulating")]
    return d, {"reduction_bias_fine_clinker_min_pct": float(fine_.bias_min.min()),
               "reduction_bias_fine_clinker_max_pct": float(fine_.bias_max.max()),
               "reduction_bias_firebrick_min_pct": float(fb_.bias_min.min()),
               "reduction_bias_firebrick_max_pct": float(fb_.bias_max.max())}


BASE = recompute()
drift = {k: (METRICS[k], BASE[k]) for k in BASE
         if k in METRICS and not np.isclose(METRICS[k], BASE[k], rtol=1e-8, atol=1e-12)}
print(f"recompute() rebuilds {len(BASE)} metrics; {len(METRICS)} narrative metrics exist at this "
      f"point in the notebook, and {len(drift)} of them differ by more than 1e-8 relative: {drift}")
assert not drift, "the break-table recompute has drifted from the narrative cells"
missing = sorted(set(BASE) - set(METRICS))
print(f"{len(missing)} metric(s) are defined by recompute() but not yet by a narrative cell: "
      f"{missing}\nThey are checked against their narrative cells at the END of "
      f"'What pymrm adds', so the assertion covers all {len(BASE)}.")
METRICS.update(BASE)   # single source of truth from here on

# %%
INJECTIONS = [
    ("Eq. (17) numerator pi l, exactly as printed",            dict(ell_factor=1.0)),
    ("D_i read as 0.0357 instead of 0.0375",                   dict(Di=0.0357)),
    ("kg frozen at its 0 degC value, not the printed kg(t)",   dict(kg_flat=0.0)),
    ("0.1952 in Eqs. (7)-(8) read as 0.01952",                 dict(hr_scale=0.1)),
    ("emissivity p = 0.8 instead of the assumed 1.0",          dict(p=0.8)),
    ("rings given the ordinary gamma = 1",                     dict(gamma_ring=1.0)),
    ("random-packing beta set to the regular 1/sqrt(3)",       dict(beta_random=float(reg.beta))),
    ("the 0.35~0.01 mm row read as firebrick, ks 1.7 -> 0.20", dict(ks_fine=0.20)),
    ("deviation taken as measured/model (reciprocal)",         dict(reciprocal=True)),
    ("rings and saddles left in the ordinary alpha-beta group", dict(rings_ordinary=True)),
    ("Table 3's Exp column shifted by one row",                dict(exp_shift=True)),
    ("Table 1's ke0/kg intercept column shifted by one row",   dict(t1_shift=True)),
    ("construct_div(nu=1) -> nu=0 (Cartesian)",                dict(nu=0)),
    ("sign flip on the contact term in Eq. (15)",              dict(eq15_kind="signflip")),
    ("1/phi in Eq. (15) read as phi",                          dict(eq15_kind="phiinv")),
    ("gamma(kg/ks) dropped from Eq. (15)'s denominator",       dict(eq15_kind="nogamma")),
    ("N = 1/Dp instead of Ranz's 1/(beta Dp)",                 dict(eq13_kind="N_no_beta")),
    ("the eps = 0.54 pair dropped from the phi(eps) fit",      dict(drop_phi_pair=0.54)),
    ("beta = 1 taken as 0.85 throughout the phi inversion",    dict(phi_beta=0.85)),
    ("gamma = 1 taken as 0.5 throughout the phi inversion",    dict(phi_gamma=0.5)),
    # --- the p-structure, which every p = 1 evaluation is blind to ---------------
    ("Eqs. (7) and (8) EXCHANGED wholesale",                   dict(swap_hr=True)),
    ("Eq. (7)'s p-group read as 2p/(1+p)",                     dict(hrs_kind="pgroup2")),
    ("Eq. (8)'s eps-group inverted to (1-eps)/2eps",           dict(hrv_kind="epsinv")),
    ("reference 15 paired to Table 1 by row order, not packing", dict(t1_ref15_raschig=True)),
    ("Figure 12's endpoints each read 3 degC out (its stated error)", dict(f12_pad=3.0)),
    ("annulus fixed point stopped at a 0.1 degC step",      dict(method="picard", tol=0.1)),
    ("curve-end reading error +-0.15 read as +-0.015",       dict(read_err=0.015)),
    ("t_m taken as the volume mean of the solved profile",   dict(tm_solved=True)),
    ("Figure 9's lines A and B exchanged",                   dict(swap_lines=True)),
    ("Figure 10's correction for the gas left out",          dict(flat_gas=True)),
    ("the stars on ks read from the temperature column",     dict(est_col="est_temp")),
]

# Each row reruns the whole computation with one defect; the claims each row fails
# are decided at the end of the page, once every claim is registered.
BROKEN = {label: recompute(**kw) for label, kw in INJECTIONS}
print(f"{len(INJECTIONS)} defects injected, each a full recompute() of {len(BASE)} numbers")


# %% [markdown]
# **Reading the rows.**
#
# - **The deletion test has a control.** The claim in
#   [Which mechanisms the data actually exercise](#which-mechanisms-the-data-actually-exercise)
#   is that deleting $h_{rs}$ changes nothing detectable. A test that never detects
#   anything would say the same of any term, so the same machinery is pointed at a
#   halved numerator $\beta(1-\epsilon)$, which caps what Eq. (15) can produce however
#   small $\varphi$ gets; the count of rows it flags is printed in that section.
# - **V1 and V3 are identities** between two printed forms of one equation, held to a
#   bound. They confirm a transcription and nothing else: they say nothing about
#   whether Eq. (15) describes a real packed bed. The sign flip, the $1/\varphi$ and the
#   $N = 1/D_p$ rows are what move them.
# - **The face spread of the heat rate** is the discrete divergence telescoping onto the
#   two walls; for the nonlinear solve its gap is the solve's residual, and the row
#   that stops the fixed point at a 0.1 degC step is what moves it. The `nu=1 -> nu=0`
#   row is the check that tests the geometry.
#
# ### What this table cannot detect
#
# 1. **A wrong baseline that every claim agrees on.** Nothing here asks whether the
#    unperturbed answer is right. The defence is a number computed a second way from
#    an independent source, which is what
#    [The curves the authors drew](#the-curves-the-authors-drew) is for.
# 2. **Anything about $p$ that survives at $p = 1$.** The $p$-group of Eq. (7) and the
#    $\epsilon$-group of Eq. (8) are both multiplied by zero at $p = 1$, so every
#    $p = 1$ evaluation is blind to them; the three $p$-structure rows and the
#    $p \ne 1$ evaluations exist for that. A branched model evaluated at one point is
#    guarded at one point.
# 3. **Whether $\varphi$ is right.** In the deletion test it is inverted from the answer on Table 3 and it is taken
#    from Table 4 for the authors' beds; no injection can distinguish a wrong $\varphi$ from a wrong
#    $h_{rs}$. On Table 3 the check is the recomputation from Figures 9 and 10.
# 4. **Anything about the measured points of Figures 14 to 17**, which are not read here.

# %% [markdown]
# ## What pymrm adds
#
# Most of this page is reproduction. Two things are not, and both come from putting
# the correlation back inside the measurement it came out of.
#
# ### The reduction formula assumes a constant conductivity over a bed whose conductivity varies
#
# Equation (19) inverts the *constant-coefficient* cylindrical solution. But $k_e^0$
# depends on temperature, that is the paper's whole point, and the annulus spans
# several hundred degrees. Two questions follow: how far the
# reduction is off, and what profile the bed has. The second needs the
# variable-coefficient solve.
#
# First, a closed-form fact worth stating because it makes the numerical answer
# checkable: for steady radial conduction, $r\,k\,dT/dr$ is constant, so
# $\int_{T_o}^{T_i} k\,dT = A\ln(r_o/r_i)$ and the conductivity Eq. (19) reports is
# exactly
#
# $$ k_{\rm app} = \frac{1}{\Delta t}\int_{T_o}^{T_i} k_e^{0}(T)\,dT , $$
#
# the average of $k_e^0$ **uniform in temperature**. The abscissa the paper plots it
# against, however, is $t_m$, "the mean temperature of the packed bed, based on the
# volume of the solids". The authors obtain it from a profile they take as straight
# (page 377: "the distribution seems nearly straight; therefore, the mean temperature of
# the packed bed $t_m$, based on the volume of the solids, can be obtained easily"). The
# volume mean of a straight profile is, with $\kappa = D_i/D_0$,
#
# $$ t_m = T_i - \frac{\tfrac23\,\frac{1-\kappa^3}{1-\kappa^2} - \kappa}{1-\kappa}\,\Delta t , $$
#
# which lies 0.599 <!-- claim: tm_fraction_straight --> of the drop from the hot face, not halfway,
# because the outer part of an annulus holds more of the bed. The two averages differ,
# and the gap between them is a bias in every point the authors plot.
#
# **The size of the bias depends on the bed and on $\Delta t$, so $\Delta t$ has to come from
# the paper.** Figure 12 prints five radial profiles on a
# labelled 0–900 °C ordinate; their endpoints give the temperature drops the apparatus
# actually ran. Those are the conditions used below. The caption of Figure 12 does not
# name the packing.

# %%
iron_sphere_row = t4[t4.solid == "Iron sphere"].iloc[0]
set_iron_sphere_row(iron_sphere_row)


# --- 1. the five temperature drops Figure 12 actually shows -------------------------
red12 = pd.DataFrame([reduction_row(float(q.t_inside_C), float(q.t_outside_C))
                      for _, q in f12.iterrows()])
print("The apparatus as Figure 12 shows it running -- endpoints read off its labelled ordinate:")
print(red12[["t_out", "t_in", "dT", "tm_straight", "tm_varK", "k_app", "k_at_tm", "bias_pct",
             "bias_solved_pct", "nonstraight_varK"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"\ntemperature drop across the bed: {red12.dT.min():.0f} to {red12.dT.max():.0f} degC")
print(f"bias k_app / ke0(t_m) - 1 with the authors' t_m (volume mean of a straight profile, "
      f"{straight_mean_fraction():.4f} of the drop from the hot face): "
      f"{red12.bias_pct.min():+.1f} % to {red12.bias_pct.max():+.1f} %")
print(f"with the volume mean of the solved profile instead ("
      f"{((red12.t_in - red12.tm_varK) / red12.dT).min():.3f} to "
      f"{((red12.t_in - red12.tm_varK) / red12.dT).max():.3f} of the drop): "
      f"{red12.bias_solved_pct.min():+.1f} % to {red12.bias_solved_pct.max():+.1f} %")
METRICS["tm_fraction_straight"] = straight_mean_fraction()
METRICS["reduction_bias_solved_tm_min_pct"] = float(red12.bias_solved_pct.min())
METRICS["reduction_bias_solved_tm_max_pct"] = float(red12.bias_solved_pct.max())
METRICS["fig12_dT_min_C"] = float(red12.dT.min())
METRICS["fig12_dT_max_C"] = float(red12.dT.max())
METRICS["reduction_bias_min_pct"] = float(red12.bias_pct.min())
METRICS["reduction_bias_max_pct"] = float(red12.bias_pct.max())
METRICS["annulus_varK_face_spread_max"] = float(red12.face_spread.max())
print(f"heat rate through every face of each run: largest spread "
      f"{METRICS['annulus_varK_face_spread_max']:.1e} of the rate (energy balance of the Newton solve)")

METRICS["k_app_vs_closed_form_identity"] = float(np.max(np.abs(red12.k_app / red12.k_app_closed - 1)))
print(f"pymrm k_app vs the closed-form T-average: max rel dev "
      f"{METRICS['k_app_vs_closed_form_identity']:.2e}")
_c = red12.iloc[0]
METRICS["tm_fraction_of_dT_constant_k"] = float((_c.t_in - _c.tm_constK) / _c.dT)
print(f"a CONSTANT k (logarithmic profile) would put the volume mean at "
      f"{METRICS['tm_fraction_of_dT_constant_k']:.4f} of the drop")

# --- 2. the other packings, at the same five drops, from the closed form of k_app -----
bias_by_packing, PBM = packing_bias()
METRICS.update(PBM)
print("\nthe same bias for every packing of Table 4, authors' t_m, per cent over the five drops:")
print(bias_by_packing.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

# %% [markdown]
# So a bed of iron spheres that obeys Equation (15) *exactly*, measured in Yagi &
# Kunii's own apparatus, reduced with their own Equation (19) and plotted at their own
# mean temperature, lies **above** the Equation (15) curve by the printed range at every
# drop Figure 12 shows. The volume mean of the *solved* profile lies lower than that of a
# straight one, so with it the offset would be larger; that is not the abscissa the
# authors describe.
#
# **The offset depends on the packing.** At the same five drops it is
# 1.5 <!-- claim: reduction_bias_fine_clinker_min_pct --> to 3.1 <!-- claim: reduction_bias_fine_clinker_max_pct --> %
# for the 0.18 mm clinker and 8.3 <!-- claim: reduction_bias_firebrick_min_pct --> to
# 11.5 <!-- claim: reduction_bias_firebrick_max_pct --> % for the insulating firebrick, because it
# follows the curvature and slope of $k_e^0(T)$. The drops of the beds behind Figures 14 to
# 17 are not printed, so no single number can be subtracted from those figures.
#
# The offset is entirely in the data reduction. It does not say the paper is wrong. It
# says that agreement within a few per cent in Figures 13 to 17 is not evidence at that
# level.
#
# ### The straightness the authors noticed is itself a measurement
#
# Journal page 377: *"Several examples of radial distribution of temperature are shown
# in Figure 12, where the distribution seems nearly straight; therefore, the mean
# temperature of the packed bed $t_m$, based on the volume of the solids, can be
# obtained easily."*
#
# A cylindrical annulus with a **constant** conductivity cannot give a straight
# profile, the exact solution is logarithmic, and over this bore ratio it is far from
# straight. A profile that looks straight is evidence *against* a constant $k_e^0$. How
# much of the straightening Eq. (15) actually accounts for is a separate question, and
# it has to be asked at the $\Delta t$ of the figure being discussed.

# %%
print(f"maximum departure from a straight line, as a fraction of dt:")
print(f"  constant k_e0 (any dt)                     : {red12.nonstraight_constK.iloc[0]:.4f}")
for _, r in red12.iterrows():
    print(f"  Eq.(15) k_e0(T), dt = {r.dT:5.0f}  [Figure 12] : {r.nonstraight_varK:.4f}")
f12_worst = float(red12.nonstraight_varK.max())
print(f"\nAt the drops Figure 12 shows ({red12.dT.min():.0f}-{red12.dT.max():.0f} degC), Eq. (15) "
      f"gives {red12.nonstraight_varK.min():.4f} to {f12_worst:.4f} of dt against\n"
      f"{red12.nonstraight_constK.iloc[0]:.4f} for a constant-conductivity bed -- a factor of "
      f"{red12.nonstraight_constK.iloc[0] / f12_worst:.1f} to "
      f"{red12.nonstraight_constK.iloc[0] / red12.nonstraight_varK.min():.1f} straighter.")
METRICS["nonstraightness_constant_k"] = float(red12.nonstraight_constK.iloc[0])
METRICS["nonstraightness_varK_at_fig12_max"] = f12_worst
METRICS["straightness_factor_at_fig12_min"] = float(red12.nonstraight_constK.iloc[0] / f12_worst)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
for k, c in zip((0, 2, 4), ("C0", "C1", "C2")):
    q = red12.iloc[k]
    Ti, To, dT = q.t_in, q.t_out, q.dT
    _, r_c, T, _ = solve_annulus(400, Ti, To, kfun=ke0_iron)
    _, r_cc, Tc_, _ = solve_annulus(400, Ti, To, k_const=1.0)
    x = (r_c - R_I) / (R_O - R_I)
    ax[0].plot(x, (T - To) / dT, c, lw=1.6,
               label=f"$k_e^0(T)$, Fig. 12 run {k + 1}: {To:.0f}$\\to${Ti:.0f} °C")
    ax[0].plot(x, (Tc_ - To) / dT, c, lw=1.0, ls="--")
ax[0].plot([0, 1], [1, 0], "k:", lw=1.0, label="straight")
ax[0].set_xlabel("$(r-r_i)/(r_o-r_i)$"); ax[0].set_ylabel(r"$(T-T_o)/\Delta t$")
ax[0].set_title("dashed = constant $k_e^0$ (logarithmic)"); ax[0].legend(fontsize=7)
yb = np.arange(len(bias_by_packing))
ax[1].barh(yb, bias_by_packing.bias_max - bias_by_packing.bias_min, left=bias_by_packing.bias_min,
           height=0.6, color="C0")
ax[1].set_yticks(yb, [f"{q.solid}, {q.Dp_mm:g} mm" for q in bias_by_packing.itertuples()], fontsize=7)
ax[1].invert_yaxis(); ax[1].set_xlim(0, None)
ax[1].set_xlabel(r"$k_{\rm app}/k_e^0(t_m) - 1$, %, over Figure 12's five drops")
ax[1].set_title("bias of the reduction, authors' $t_m$")
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout(); plt.show()

# %% [markdown]
# So the reading of the authors' remark is asymmetric:
#
# - **Against a constant conductivity: strong.** A constant-$k_e^0$ annulus at this
#   bore ratio departs from a straight line by the printed fraction of the
#   temperature drop, at every $\Delta t$. Figure 12's profiles do not look like that.
#   This assumes that the unlabelled abscissa is the radius, as the authors' use of it for
#   $t_m$ implies; on a logarithmic axis a constant conductivity would be straight.
# - **For Equation (15) specifically: partial.** At the drops Figure 12 shows, Eq. (15)
#   brings the departure down only by the printed factor. Eq. (15)'s profile is still
#   visibly bowed. Something makes the real bed straighter than Eq. (15) predicts, and this
#   page does not know what.
#
# ### Closing the assertion gap
#
# `recompute()` runs before these last cells, so its first assertion covers only the
# numbers defined up to that point. The ones defined here are checked against it now,
# at the same tolerance. Without this cell a change to `n=400`
# would leave the break rows testing a different computation from the published one.

# %%
checked = {k: (METRICS[k], BASE[k]) for k in BASE}
bad = {k: v for k, v in checked.items() if not np.isclose(v[0], v[1], rtol=1e-8, atol=1e-12)}
worst = max(abs(a - b) / max(abs(b), 1e-300) for a, b in checked.values())
assert not bad, f"narrative cells disagree with recompute(): {bad}"
print(f"all {len(BASE)} metrics, narrative cells vs recompute(): each within 1e-8 relative or 1e-12 absolute "
      f"(here at most {worst:.2e} relative)")
assert set(METRICS) == set(BASE), (
    f"reported but not in recompute(): {sorted(set(METRICS) - set(BASE))}; "
    f"in recompute() but never reported: {sorted(set(BASE) - set(METRICS))}")
print(f"recompute() and the narrative cells agree on all {len(BASE)} published metrics, and the "
      f"two sets are identical -- so no metric escapes the sweep and none is swept but unreported.")

# %% [markdown]
# ### The variable-conductivity solve: grid, and the second route
#
# With $k_e^0(T)$ the annulus is nonlinear. The page solves it with `pymrm.newton`
# on the scaled temperature, with a tridiagonal `NumJac((n, 1))`. The second route
# freezes the face conductivities, solves the linear problem and repeats (a fixed
# point), stopping when the largest change of a sweep is below `tol` degC. The cells
# below put the reported bias on a cell ladder, measure how fast the fixed point
# contracts, compare the two routes, and run the fixed point where its step stops
# falling.

# %%
RUN_LAST = f12.iloc[-1]                 # Figure 12's hottest run, a named data row


def bias_ladder(ns=(100, 200, 400, 800), n_pub=400, nu=1, kfun=None, row=RUN_LAST):
    """The reduction bias of one Figure 12 run on a ladder of cells (Newton solves)."""
    kfun = ke0_iron if kfun is None else kfun
    Ti, To = float(row.t_inside_C), float(row.t_outside_C)

    def bias(n):
        _, r_c, T, Qp = solve_annulus(n, Ti, To, kfun=kfun, nu=nu)
        k_app = Qp[0] / (2 * np.pi) * np.log(R_O / R_I) / (Ti - To)
        return float(100 * (k_app / kfun(Ti - straight_mean_fraction(nu=nu) * (Ti - To)) - 1))

    vals = {n: bias(n) for n in sorted(set(ns) | {n_pub})}
    study = observed_orders(lambda n: vals[n], ns)
    ops = annulus_operators(ns[-1], Ti, To, nu)
    cond = np.linalg.cond((ops["div"] @ ops["grad"]).toarray())
    return {"reduction_bias_order_min": float(np.min(study["orders"])),
            "reduction_bias_order_max": float(np.max(study["orders"])),
            "reduction_bias_grid_error_n400": float(abs(vals[n_pub] - study["extrapolated"])),
            "reduction_bias_roundoff_margin": float(abs(vals[ns[-1]] - vals[ns[-2]])
                                                    / (100 * cond * np.finfo(float).eps)),
            "_vals": vals, "_orders": study["orders"], "_extrapolated": study["extrapolated"]}


def picard_study(row=RUN_LAST, n=400, tol=1e-8, n_stall=1200, tol_stall=1e-10):
    """The fixed point against Newton on one Figure 12 run, and where its step stalls."""
    Ti, To = float(row.t_inside_C), float(row.t_outside_C)
    info_n, info_p = {}, {}
    _, _, Tn, _ = solve_annulus(n, Ti, To, kfun=ke0_iron, info=info_n)
    _, _, Tp, _ = solve_annulus(n, Ti, To, kfun=ke0_iron, method="picard", tol=tol, info=info_p)
    st = np.array(info_p["steps"])
    big = st[:-1] > 1e-6                 # sweeps well above the round-off floor
    stall = {}
    try:
        solve_annulus(n_stall, Ti, To, kfun=ke0_iron, method="picard", tol=tol_stall, info=stall)
    except RuntimeError:
        pass                             # reported through the steps it recorded
    info_c = {}
    _, _, Tc, _ = solve_annulus(n_stall, Ti, To, kfun=ke0_iron, method="picard", tol=tol, info=info_c)
    _, _, Tns, _ = solve_annulus(n_stall, Ti, To, kfun=ke0_iron, info=(newton_stall := {}))
    s2 = np.array(stall["steps"])
    big2 = s2[:-1] > 1e-6
    return {"picard_contraction_max": float(np.max(st[1:][big] / st[:-1][big])),
            "picard_n1200_contraction_max": float(np.max(s2[1:][big2] / s2[:-1][big2])),
            "picard_vs_newton_max_dT": float(np.max(np.abs(Tp - Tn)) / (Ti - To)),
            "picard_n1200_sweeps": float(len(info_c["steps"])),
            "picard_n1200_vs_newton_max_dT": float(np.max(np.abs(Tc - Tns)) / (Ti - To)),
            "picard_n1200_stall_step_C": float(np.median(stall["steps"][-100:])),
            "_sweeps": len(st), "_newton_it": info_n["iterations"],
            "_stall_sweeps": len(stall["steps"]), "_newton_stall_it": newton_stall["iterations"]}


STUDY = {}
BL = bias_ladder()
STUDY.update({k: v for k, v in BL.items() if not k.startswith("_")})
print(f"bias of the run {RUN_LAST.t_outside_C:.0f} -> {RUN_LAST.t_inside_C:.0f} degC on the ladder:")
for n, v in BL["_vals"].items():
    print(f"  n = {n:4d}: {v:.6f} %")
print(f"observed orders {', '.join(f'{o:.4f}' for o in BL['_orders'])}; Richardson limit "
      f"{BL['_extrapolated']:.6f} %; the 400-cell value is "
      f"{STUDY['reduction_bias_grid_error_n400']:.1e} percentage points from it")
print(f"finest difference over the round-off floor: {STUDY['reduction_bias_roundoff_margin']:.0f}")

PS = picard_study()
STUDY.update({k: v for k, v in PS.items() if not k.startswith("_")})
print(f"\nNewton: {PS['_newton_it']} iterations at 400 cells, {PS['_newton_stall_it']} at 1200.")
PICARD_TOL = 1e-8
print(f"fixed point at 400 cells: {PS['_sweeps']} sweeps to a {PICARD_TOL:g} degC step; each sweep shrinks "
      f"the step by a factor of at most {STUDY['picard_contraction_max']:.3f}")
print(f"the two routes agree to {STUDY['picard_vs_newton_max_dT']:.1e} of the temperature drop")
print(f"fixed point at 1200 cells: after {PS['_stall_sweeps']} sweeps the step fluctuates about "
      f"{STUDY['picard_n1200_stall_step_C']:.1e} degC (median of the last 100 sweeps), above the "
      f"1e-10 degC stopping rule it was given.")
print(f"with a {PICARD_TOL:g} degC rule the 1200-cell fixed point converges in "
      f"{STUDY['picard_n1200_sweeps']:.0f} sweeps, within {STUDY['picard_n1200_vs_newton_max_dT']:.1e} "
      f"of the temperature drop of Newton")
print(f"at 1200 cells each sweep above 1e-6 degC shrinks the step by at most "
      f"{STUDY['picard_n1200_contraction_max']:.3f}: the iteration contracts as fast as at 400 cells, "
      f"and stalls at {STUDY['picard_n1200_stall_step_C'] / float(RUN_LAST.t_inside_C):.0e} of the "
      f"hot-wall temperature, the round-off of the solve. Newton is unaffected.")
METRICS.update(STUDY)

# %% [markdown]
# ### Honestly, what is not added
#
# Everything else on this page is reproduction or bookkeeping. The correlation is
# not improved. The two parameters fitted to Figure 13 test a term and are not a
# recommendation, and with the authors' $t_m$ the bias itself follows from the closed form
# of $k_{\rm app}$ without a solver. The
# model is algebra and pymrm is not needed to evaluate it, `nu=1` earns its place
# only in the apparatus: it confirms $k_{\rm app}$ and gives the profile and its volume mean.

# %% [markdown]
# ## Claims
#
# Every number the page states, with how it is checked. Algebra on printed numbers
# and the solved bias and profile values are held to `RTOL` of the baseline;
# residuals, identities, orders and two-route gaps are bounds with their basis;
# counts carry the distance of the closest value to their threshold.

# %%
RTOL = 1e-6
BOUNDS = {
    "V1_identity_eq16_from_eq15": dict(max=1e-13, basis="identity",
                                       note="two printed forms of one equation, 20 000 draws"),
    "V3_eq13_from_network": dict(max=1e-13, basis="identity", note="Eq. (13) against its own network"),
    "delete_hrs_exact_reproduction_resid": dict(max=1e-13, basis="identity",
                                                note="phi inverted in closed form and put back"),
    "V2_eq14_limit_order": dict(min=0.99, max=1.01, basis="theory",
                                note="the kg -> 0 residual is O(kg): order 1"),
    "k_app_vs_closed_form_identity": dict(max=1e-5, basis="theory",
                                          note="400 cells, second order, against the T-average of ke0"),
    "V4_annulus_order_min": dict(min=1.9, max=2.05, basis="theory",
                                 note="second-order cells, ladder 100 to 800"),
    "V4_annulus_order_max": dict(min=1.9, max=2.05, basis="theory",
                                 note="second-order cells, ladder 100 to 800"),
    "V4_annulus_extrapolated_vs_closed_form": dict(max=1e-7, basis="theory",
                                                   note="Richardson limit; next-order terms"),
    "V4_annulus_roundoff_margin": dict(min=1e3, basis="theory",
                                       note="finest difference over cond(A) eps |Q|"),
    "V4_annulus_face_spread": dict(max=1e-10, basis="identity",
                                   note="the divergence telescopes; the gap is the solve's round-off"),
    "V4_annulus_profile_err_n800": dict(max=2e-7, basis="theory", note="second order on 800 cells"),
    "V4_pymrm_vs_closed_form": dict(max=1e-6, basis="theory", note="heat rate on 800 cells"),
    "annulus_varK_face_spread_max": dict(max=1e-10, basis="identity",
                                         note="energy balance of the converged Newton solve"),
    "reduction_bias_order_min": dict(min=1.85, max=2.05, basis="theory",
                                     note="second-order cells, 100 to 800"),
    "reduction_bias_order_max": dict(min=1.85, max=2.05, basis="theory",
                                     note="second-order cells, 100 to 800"),
    "reduction_bias_grid_error_n400": dict(max=1e-3, basis="chosen",
                                           note="percentage points; keeps the printed decimal"),
    "reduction_bias_roundoff_margin": dict(min=1e3, basis="theory",
                                           note="finest difference over 100 cond(A) eps, the round-off of the bias in per cent"),
    "radiation_share_fine_clinker_at_1200C_pct": dict(
        max=50.0, basis="theory",
        note="radiation share of ke0 at the end of the air table stays below half"),
    "picard_vs_newton_max_dT": dict(max=1e-11, basis="tolerance",
                                    note="fixed point stopped at a 1e-8 degC step, contraction <= 0.2"),
    "picard_n1200_vs_newton_max_dT": dict(max=1e-11, basis="tolerance",
                                          note="fixed point stopped at a 1e-8 degC step, contraction <= 0.2"),
    "picard_n1200_sweeps": dict(min=5, max=20, basis="tolerance",
                                note="sweeps to a 1e-8 degC step at 1200 cells"),
    "picard_n1200_stall_step_C": dict(min=1e-10, max=1e-7, basis="tolerance",
                                         note="median of the last 100 steps, above the 1e-10 degC stopping rule"),
}
cnt = {}
cnt["delete_hrs_rows_unmatched"] = claims.count(
    "delete_hrs_rows_unmatched", delete_results["h_rs"], 1e-9, min_margin=0.5,
    note="rows whose shortfall is positive; zero means matched")
cnt["delete_hrv_rows_unmatched"] = claims.count(
    "delete_hrv_rows_unmatched", delete_results["h_rv"], 1e-9, min_margin=0.5,
    note="rows whose shortfall is positive; zero means matched")
cnt["delete_gamma_rows_unmatched"] = claims.count(
    "delete_gamma_rows_unmatched", delete_results["gamma(kg/ks)"], 1e-9, min_margin=0.5,
    note="rows whose shortfall is positive; zero means matched")
cnt["delete_control_beta_half_rows_unmatched"] = claims.count(
    "delete_control_beta_half_rows_unmatched", delete_results["half the numerator"], 1e-9,
    min_margin=0.5, note="rows whose shortfall is positive; zero means matched")
_need = {k: v[np.isfinite(v)] for k, v in phi_needed_by.items()}
cnt["delete_hrs_rows_phi_above_printed"] = claims.count(
    "delete_hrs_rows_phi_above_printed", _need["h_rs"], PHI_PRINTED_HI, min_margin=0.02,
    note="phi needed above Table 4's largest printed phi")
cnt["delete_hrs_rows_phi_below_printed"] = claims.count(
    "delete_hrs_rows_phi_below_printed", _need["h_rs"], PHI_PRINTED_LO, above=False,
    min_margin=0.002, note="phi needed below Table 4's smallest printed phi")
cnt["phi_implied_rows_below_printed"] = claims.count(
    "phi_implied_rows_below_printed", dec.phi_implied.values, PHI_PRINTED_LO, above=False,
    min_margin=0.002, note="phi of the full equation below Table 4's smallest printed phi")
cnt["delete_gamma_rows_phi_above_printed"] = claims.count(
    "delete_gamma_rows_phi_above_printed", _need["gamma(kg/ks)"], PHI_PRINTED_HI, min_margin=0.01,
    note="phi needed above Table 4's largest printed phi")
cnt["delete_gamma_rows_off_fig9_axis"] = claims.count(
    "delete_gamma_rows_off_fig9_axis", _need["gamma(kg/ks)"], PHI_FIG9_TOP, min_margin=0.02,
    note="phi needed above the top of Figure 9's ordinate")
cnt["fig13to17_curve_ends_positive_count"] = claims.count(
    "fig13to17_curve_ends_positive_count", d10, 0.0, min_margin=0.1,
    note="curve ends that Eq. (15) at p = 1 overshoots; margin in per cent")
cnt["fig13to17_within_reading_error_p10"] = claims.count(
    "fig13to17_within_reading_error_p10", np.abs(d10) - READ_ERR_PCT, 0.0, above=False,
    min_margin=0.01, note="|deviation| inside the sidecar's reading error; margin in per cent")
cnt["fig13to17_within_reading_error_p09"] = claims.count(
    "fig13to17_within_reading_error_p09", np.abs(d09) - READ_ERR_PCT, 0.0, above=False,
    min_margin=0.01, note="|deviation| inside the sidecar's reading error; margin in per cent")
for k, v in cnt.items():
    assert v == METRICS[k], (k, v, METRICS[k])
_nz = cross.dev_pct.abs()[cross.dev_pct.abs() >= 1e-12]
claims.exact("table1_vs_table3_identical_rows", int(METRICS["table1_vs_table3_identical_rows"]),
             margin=float(_nz.min()), min_margin=0.01,
             note="shared references whose two printed values are identical; margin the smallest "
                  "nonzero |deviation| in per cent")
claims.exact("table1_vs_table3_daggered_rows", int(METRICS["table1_vs_table3_daggered_rows"]),
             note="shared references Table 3 daggers as extrapolated to zero flow")
claims.exact("alpha_beta_ordinary_in_printed_band_frac",
             float(METRICS["alpha_beta_ordinary_in_printed_band_frac"]),
             note="share of the printed alpha-beta values of ordinary packings inside the printed "
                  "0.1 to 0.14, compared as printed")
for k, kw in BOUNDS.items():
    claims.bound(k, METRICS[k], **kw)
for k, v in METRICS.items():
    if k not in claims.metrics:
        claims.value(k, v, rtol=RTOL)
assert set(claims.metrics) == set(METRICS)
print(f"{len(claims.metrics)} claims registered")

# %% [markdown]
# ### The defect-injection table
#
# Every claim needs a row that fails its own check. The rows of `INJECTIONS` each
# rerun the whole of `recompute()` with one defect, so every claim a defect reaches
# is tested. The ladder, the fixed point and the round-off claims get rows of their
# own, each a call argument of their study. A quantity that cannot be computed under
# a defect (a crossing the scan no longer finds) records `nan`, which fails its claim.

# %%
BREAK = []


def brk(row, name, broken):
    """One injected defect: ``broken`` is what claim ``name`` becomes with it."""
    if isinstance(broken, (float, np.floating)) and not np.isfinite(broken):
        broken = np.nan
    BREAK.append((row, name, claims.breaks(row, name, broken)))


def study_row(label, result):
    for name, v in result.items():
        if name in claims.metrics:
            brk(label, name, v)


for label, B in BROKEN.items():
    study_row(label, B)
_flat = lambda T: 1.0 + 0.0 * np.asarray(T, float)
study_row("annulus ladder started at 4 cells", annulus_study(c_two_pi_ln, ns=(4, 8, 16, 32)))
study_row("bias ladder started at 4 cells", bias_ladder(ns=(4, 8, 16, 32)))
study_row("bias published from 50 cells", bias_ladder(n_pub=50))
study_row("Cartesian bed with a constant k, where the scheme is exact",
          bias_ladder(nu=0, kfun=_flat))
study_row("fixed point stopped at a 1e-3 degC step", picard_study(tol=1e-3))
study_row("fixed point run on an 800 degC drop",
          picard_study(row=pd.Series(dict(t_inside_C=900.0, t_outside_C=100.0))))
study_row("phi of Table 4 read 10 % too large in the comparison with the lower bound", bound_study(phi_factor=1.1))
study_row("fixed point stall measured at 400 cells", picard_study(n_stall=400))

bt = pd.DataFrame(BREAK, columns=["row", "claim", "caught"])
caught = bt[bt.caught].groupby("row", sort=False).claim.apply(list)
print(f"{len(bt.row.unique())} rows; claims each row fails:")
for row, names in caught.items():
    print(f"  {row}:")
    print("      " + ", ".join(names))
idle = [r for r in bt.row.unique() if r not in caught.index]
print(f"\nrows that fail no claim: {idle if idle else 'none'}")
missing = [n for n in claims.metrics
           if not claims.metrics[n].get("structural") and not bt[(bt.claim == n) & bt.caught].shape[0]]
print(f"claims no row fails: {missing if missing else 'none'}")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises if any check failed or any claim has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

# %% [markdown]
# ## Reuse
#
# **Use Equation (15) when** you need a stagnant-bed conductivity, you know
# $\epsilon$, $D_p$, $k_s$ and $k_g$, and you can defend a value for $\varphi$. Take
# $\beta = \gamma = 1$ for spheres, cylinders and granules (Table 4; page 376: "approximately unity");
# Table 4 also prints $\beta = 0.9$ for the iron spheres. $k_e^0$ is proportional to $\beta$, for which
# the paper gives 0.82 to 1.0 in practical beds. Raschig rings
# need the values of Table 4. The authors' calculated values lie
# 15.3 <!-- claim: paper_calcd_vs_exp_mean_abs_pct --> % from the measurements of Table 3 on average and
# 52.0 <!-- claim: paper_calcd_vs_exp_worst_abs_pct --> % at worst. The equation is cheap, and its temperature
# dependence comes from the radiation terms and from $k_g$ instead of a fit.
#
# **Do not use it when $k_s$ is less than about 5.0 <!-- claim: hs_bound_ks_over_kg_eps040 --> times $k_g$ at
# $\epsilon = 0.40$, or 7.5 <!-- claim: hs_bound_ks_over_kg_eps054 --> times at $\epsilon = 0.54$.** These limits
# are for air with $\varphi$ of Table 4 (line B), and they rise with $\varphi$: with line A they are
# 5.9 <!-- claim: hs_bound_line_a_eps040 --> and 10.5 <!-- claim: hs_bound_line_a_eps054 -->, and for hydrogen with line B
# 8.9 <!-- claim: hs_bound_hydrogen_eps040 --> at $\epsilon = 0.40$. Below the limit the conduction part
# lies below the lower Hashin-Shtrikman bound, the least that an isotropic bed of the two materials can
# conduct. The insulating firebrick of Table 4, at 4.48, is already
# 4 <!-- claim: firebrick_below_hs_min_pct --> to 13 <!-- claim: firebrick_below_hs_max_pct --> % below it. The equation has no
# conduction through the open void, so for $k_s = k_g$ it gives
# 0.58 <!-- claim: ks_equals_kg_ratio_eps040 --> at $\epsilon = 0.40$ instead of 1. The omitted path is of the order
# of $\epsilon k_g$, which stops mattering once $k_e^0$ is many times $k_g$.
#
# **Know what is behind the radiation terms.** Table 3 cannot test the solid-to-solid
# coefficient $h_{rs}$, which is too small there. The iron spheres of Figure 13 need it as
# long as $\beta$ is held at or below 1. At 800 °C it carries
# 40 <!-- claim: iron_hrs_share_800C_pct --> % of $k_e^0$ for those spheres. For the other packings of
# 2.6 mm and more it carries 1.0 <!-- claim: others_hrs_share_800C_min_pct --> to
# 19 <!-- claim: others_hrs_share_800C_max_pct --> %, and void-to-void radiation $h_{rv}$ carries
# 42 <!-- claim: others_hrv_share_800C_min_pct --> to 86 <!-- claim: others_hrv_share_800C_max_pct --> %. The
# evidence for $h_{rv}$ in those beds is in Figures 14 to 17, whose points this page does
# not read. Table 3, up to 300 °C, does support $h_{rv}$: with $\varphi$ from the authors' lines,
# leaving it out raises the mean deviation from the measurements from
# 11.8 <!-- claim: table3_lines_vs_exp_mean_abs_pct --> to 18.5 <!-- claim: table3_lines_no_hrv_vs_exp_mean_abs_pct --> % on the
# rows with a measurement and a diameter.
#
# **Take $\varphi$ from the authors' lines, and correct it for the gas.** In air Table 4
# prints 0.034 at $\epsilon = 0.40$, 0.040 at 0.43, 0.050 at 0.50
# and 0.060 at 0.54, all from line B, for spheres and cylinders and also for porcelain
# granules and cement clinker. The calculated values of Table 3 for sand, coal, broken
# solids and the glass of reference 13, whose shape is not printed, fit the higher line A
# instead; the glass spheres of reference 14 fit line B. For a granular solid compute with both
# lines, but do not take their difference as the uncertainty. On the ten granular rows of Table 3
# that have a measurement, line B gives 4 <!-- claim: granular_line_b_over_a_min_pct --> to
# 23 <!-- claim: granular_line_b_over_a_max_pct --> % more than line A, and only
# 1 <!-- claim: granular_exp_between_lines_rows --> measurement lies between the two. The mean deviation from the
# measurements is 18 <!-- claim: granular_line_a_vs_exp_mean_abs_pct --> % with line A and
# 26 <!-- claim: granular_line_b_vs_exp_mean_abs_pct --> % with line B, the largest
# 51 <!-- claim: granular_line_a_vs_exp_worst_abs_pct --> and
# 56 <!-- claim: granular_line_b_vs_exp_worst_abs_pct --> %. Table 3 does not decide between the lines:
# for porcelain granules and cement clinker the authors use line B. **These values are for air.** Figure 10 gives
# the correction for another fluid, about $k_g/k_{air}$ to the power 0.35 <!-- claim: fig10_exponent -->: a factor
# 2.0 <!-- claim: fig10_factor_H2 --> for hydrogen and 3.0 <!-- claim: fig10_factor_water --> for water. Steel
# spheres in hydrogen, without radiation, come out a factor
# 1.9 <!-- claim: steel_H2_air_phi_over_fig10_phi --> too high with the value for air.
#
# **For insulating firebrick, use the printed $k_s/k_g$, not the printed $k_s$.**
# Table 4 gives $k_s = 0.20$ only "at 400 °C." and prints the ratio as "4.48 const."; every
# other packing has an em dash there. The low-temperature end of Figure 16 agrees: holding $k_s = 0.20$
# misses the authors' own curve badly there, while holding $k_s/k_g = 4.48$
# matches it to a few per cent (both printed in that section).
#
# **Two printed defects to carry.** Equation (17) is a factor of two low, it prints
# $\pi l$ where the cylindrical solution requires $2\pi l$, and the paper's own
# Equation (19) proves it. And the Raschig-ring $\gamma$ is printed as
# "1.2 mm./9.0 mm. = 0.0134", ten times too small for that ratio; Table 4 carries the
# ratio, so the paper's own calculations are unaffected, but using the decimal shifts
# $k_e^0/k_g$ of the regularly packed rings by 9.2 <!-- claim: gamma_printed_decimal_cost_at_400C_pct --> % at 400 °C.
#
# **Equation (19)'s reduction carries a bias that depends on the bed.** Its ordinate is a
# temperature average and its abscissa the volume mean of a straight profile, so a bed
# obeying Eq. (15) exactly plots high at *every* drop Figure 12 shows: by
# 6.2 <!-- claim: reduction_bias_min_pct --> to 7.6 <!-- claim: reduction_bias_max_pct --> % for iron spheres,
# 1.5 <!-- claim: reduction_bias_fine_clinker_min_pct --> to 3.1 <!-- claim: reduction_bias_fine_clinker_max_pct --> %
# for the 0.18 mm clinker and 8.3 <!-- claim: reduction_bias_firebrick_min_pct --> to
# 11.5 <!-- claim: reduction_bias_firebrick_max_pct --> % for the insulating firebrick. Compute it for the
# bed and the drop in question with `reduction_bias_pct(kfun, Ti, To, straight_mean_fraction())`, with
# `kfun` the conductivity $k_e^0$ itself, not $k_e^0/k_g$. The closed form behind it is exact for any drop;
# for another annulus use `straight_mean_fraction(Ri, Ro)`. The paper does not print the wall temperatures
# of the points in Figures 13 to 17, so do not subtract one number from those figures. `solve_annulus`
# gives the temperature profile as well, by a Newton solve whose bias is on a cell ladder in the section
# on the variable-conductivity solve. Its fixed-point route stops falling at the
# round-off of the temperatures on fine grids; stop it on a step relative to the
# temperatures, or use Newton.
#
# **Structure `S6` relatives.** [`A2.3`](../A2.3-taylor-aris-dispersion/) uses the
# same `nu=1` radial operators for Taylor–Aris dispersion; [`D1.1`](../D1.1-froment-fixed-bed-ladder/)
# holds the two-dimensional fixed bed (`D1.5`). Such a bed needs a radial conductivity with flow,
# which is $k_e$ of Eq. (6) and not $k_e^0$; that page takes its value from its textbook. The flow
# term of Eq. (6) is mixing across the flow: for spheres, cylinders, pellets and broken granules
# $\alpha\beta$ is 0.10 to 0.14 (page 376), a radial Péclet number of 7 to 10. [`A2.5`](../A2.5-edwards-richardson-dispersion/) treats mixing along the
# flow, where the Péclet number tends to 2, so one coefficient cannot replace the other.
#
# **What would extend this case.** The *measured points* of Figures 14 to 17, digitised with
# a maintainer review, would test the void-to-void term on poor conductors. The
# theoretical curves this page reads cannot do that job: they are the model's own output,
# so comparing against them tests the transcription, not the physics. The deposited
# tabular material
# (American Documentation Institute document 5305) would do the same without any
# figure work. Ranz's 1952 paper would let Equation (1) be checked against its own
# source rather than taken on the authority of this one.
#
# ## Reference
#
# Yagi, S., and Kunii, D. (1957). *Studies on effective thermal conductivities in
# packed beds.* **AIChE Journal 3**(3), 373–381.
# [doi:10.1002/aic.690030317](https://doi.org/10.1002/aic.690030317)
#
# Cited but not consulted: Ranz, W. E. (1952), *Chem. Eng. Progr.* **48**, 247, the
# source of Equation (1). Not on disk; nothing about it is stated here beyond what
# Yagi & Kunii themselves print.

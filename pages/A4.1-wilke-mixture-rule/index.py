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
# title: "Fick's law with Wilke's mixture rule for the effective diffusivity"
# description: "Wilke's 1950 rule is exact when a species diffuses through gases that are genuinely stagnant, so reporting agreement there proves nothing. His own paper supplies the test that can fail: eight ternary film problems solved three ways, with the exact Stefan-Maxwell solution printed beside the rule. Recomputed here, the rule is wrong by tens of percent on the minority flux because it weighs the flux of the other species with the wrong diffusivity; his own second method puts the flux ratios back and largely repairs it."
# categories: [sec:A, struct:S3, tier:T0, data:tier6, phase:gas]
# date: 2026-08-07
# ---
#
# # Fick's law with Wilke's mixture rule for the effective diffusivity
#
# **Catalog ID:** `A4.1` · **Structure:** `S3` (1-D steady BVP) · **Tier:** T0
#
# **Wilke's rule gives each species in a gas mixture one effective
# diffusivity, built from the binary ones; at a given composition it is exact
# when every other species stands still. On the eight ternary gas films of his
# own paper, each with one stagnant and two diffusing gases, the rule at the
# mean film composition misses the exact Stefan-Maxwell flux by 24.2 % to
# 86.6 % for the smaller of the two fluxes, and stays within 2.31 % only for a
# species that carries nearly the whole net flux, in films where the other moving
# gas is dilute (largest mole fraction 0.0333). The cause is the flux of the
# other species, which the rule weighs with its mean diffusivity instead of
# the binary one: evaluated at the local composition everywhere in the film,
# the rule is still up to 79.2 % wrong. Keeping the flux ratios at the same
# mean composition, as Wilke's second method does, brings the worst error down
# to 12.1 %.**
#
# Many reactor models that carry one diffusion coefficient per species in a
# multicomponent gas use some version of
#
# $$
# D'_A \;=\; \frac{1-y_A}{\dfrac{y_B}{D_{AB}}+\dfrac{y_C}{D_{AC}}+\dfrac{y_D}{D_{AD}}+\cdots}
# $$
#
# which is the equation printed in the abstract of Wilke (1950) and reprinted
# forty-three years later as eq. (6.1.14) of Taylor and Krishna, with
# `(Wilke, 1950)` inline. It is a weighted **harmonic** mean of the binary
# diffusivities, and Wilke derives it from the Stefan–Maxwell equations for
# "the effective diffusion coefficient of a gas with respect to a multicomponent
# mixture of **stagnant** gases".
#
# That last word is the whole problem with validating it. When species $i$ really
# does diffuse through $n-1$ gases that carry no flux, the rule is not an
# approximation at all: it is an algebraic identity, and any page that reports
# agreement there is reporting arithmetic. So this page does not stop there.
#
# Wilke's own paper contains the test that can fail. He sets up **eight ternary
# test examples**, solves each one three ways (his rule, Method 1; a refinement
# of it, Method 2; and the exact solution of the Stefan-Maxwell equations,
# Method 3) and prints all of it as Table 1. This page recomputes every cell of
# that table from the printed inputs, solves the exact problem three ways that
# share the Stefan-Maxwell balance but not the solution method (a closed form
# derived here, a matrix exponential, and a pymrm finite-volume solve), and
# measures how the rule fails.
#
# The headline cell below prints the errors. The weighted *arithmetic* mean that
# J. H. Arnold attributes to Hougen and Watson in the paper's own printed
# Discussion ("the latter is badly in error in some cases") is the null baseline:
# it is worse on most of the fluxes and its worst error is far larger. A
# second cell tests the cause. Wilke took the mean film composition as "the first
# possible explanation", tested it on Example IV and rejected it: the method "does
# not completely account for the effects of simultaneous diffusion of various
# components" (journal pp. 98 and 99). On p. 100 he still writes that "if the
# diffusion coefficient did not change across the film Method 1 would be valid";
# Examples II and III, whose two ends are nearly equal in composition, contradict
# that: the rule misses their smaller flux by about 30 %. The page evaluates the rule at the local
# composition in all eight films, so that nothing is frozen, and reaches the same
# verdict; and it shows that Method 2, written out, is the Stefan-Maxwell
# effective diffusivity with the flux ratios kept, at the unchanged mean
# composition. What freezing that composition costs is Method 2's remaining error.
#
# Two printed defects are proved from the paper's own numbers along the way: the
# lost minus signs in Table 1 and one subscript of eq. (22). One digit of Table 1,
# in the Method-1 $N_A$ of Example VI, is not clear on the scan: read as -0.194 it
# is within 1 % of Method 1 and gives a film pressure factor of 284 mm, near the 288 mm
# of p. 99; read as -0.104 it gives 380 mm. Two printed typos are quoted with `[sic]` rather than corrected, and one
# printed claim is checked and found to hold on the author's arithmetic and
# fail on the true solution.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.28.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "A4.1-wilke-mixture-rule"  # equals the page directory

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
import pymrm
import re, textwrap, time
from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import quad
from pymrm.checks import observed_orders
from gallery_utils import load_data, Claims
from model import (unpack, Dmat, wilke_rule, arith_rule, exact_closed, exact_expm,
                   roots_both_signs, single, exact_solve, SMFilm, method1,
                   m2_pieces, method2, set_table, ms_effective,
                   flux_ratio_iteration, g as film_log,
                   P_MM, XLEN, T_K, R_GAS, P_ATM, C_TOT, SCALE)

T_START = time.time()
claims = Claims(PAGE.split("-")[0])

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
np.set_printoptions(precision=6, suppress=False)
print("numpy", np.__version__, "| pymrm", pymrm.__version__)

# %% [markdown]
# ## Background
#
# ### The paper, and which Wilke it is
#
# C. R. Wilke, *"Diffusional Properties of Multicomponent Gases"*, **Chemical
# Engineering Progress 46**(2) 95–104, February 1950, presented at the Ninth
# Regional Meeting, Los Angeles. The file used here is a microfilm scan whose text
# layer is one of the two worst in this library (182 characters extract from
# journal page 97; the by-line comes back as `C.R. WI E`), so **nothing here is
# read from the text layer**. `pdfimages -list` reports JPEG grayscale at
# 400 × 400 ppi native, and every number on this page was read off a 400 dpi
# render, cropped and re-read at digit scale. The identity was confirmed from the
# document itself, title page, by-line, affiliation, running feet
# (`Vol. 46, No. 2` / `CHEMICAL ENGINEERING PROGRESS` / `February, 1950`,
# pages 95–104), the Literature Cited that runs to no. 33, and the signed Discussion, and
# independently by Taylor and Krishna's reference list.
#
# The name attaches to at least four different results and they get confused. The
# one this page is about is the **gas-phase diffusion** mixture rule of
# *Chem. Eng. Prog.* **46** (1950). It is **not**:
#
# - the Buddenberg–Wilke **viscosity** mixture rule (*Ind. Eng. Chem.* **41**,
#   1345, 1949; *J. Chem. Phys.* **18**, 517, 1950), which is what Bird, Stewart
#   and Lightfoot and Chapman and Cowling carry when they cite "Wilke", and which
#   appears in *this* paper too, as eqs. (39)–(43) and Table 2, a separate topic
#   scoped out below;
# - Wilke and Lee's binary-diffusivity **estimation** correlation
#   (*Ind. Eng. Chem.* **47**, 1253, 1955), which is a different paper, journal,
#   year and equation;
# - the Wilke–Chang liquid-diffusivity correlation.
#
# ### The second witness
#
# Taylor and Krishna (1993), *Multicomponent Mass Transfer*, Wiley, is on disk and
# is used here for four things only: it prints the general effective diffusivity
# with every flux kept, eq. (6.1.7), to which Method 2 is compared; it prints the
# rule as eq. (6.1.14) with
# `(Wilke, 1950)` inline and states the condition, quoted as printed, stray
# article and all: *"When species $i$ diffuses through **a** [sic] $n-1$ stagnant
# gases and we have $N_j = 0$, $i \neq j$"*; its section 8.6
# records the pedigree ("the oldest, simplest, and still widely used methods,
# pioneered by Hougen and Watson (1947) and by Wilke (1950)"); and its
# Example 8.5.1, explicitly "based on experiments conducted by Fairbanks and
# Wilke (1950) with a view to assessing the validity of Wilke's effective
# diffusivity formula", supplies a fully worked problem *in the stagnant regime*
# with five printed intermediates. That example is reproduced here to show what
# "exact" buys and what it does not.
#
# ### Scope
#
# **In scope:** the diffusion half of the paper, eqs. (1)–(38), Table 1 in full,
# the Example-VI sample calculation, and the Example-IV diffusivity averages.
#
# **Out of scope, and why:**
#
# - **Figure 1** (toluene into hydrogen–argon mixtures; the text of p. 96 also
#   names ethyl propionate into hydrogen–air, which the figure does not show)
#   compares eq. (6) with measurements, and it is a *figure*. Its data come
#   from Fairbanks's 1948 M.S. thesis (the paper's ref. 10) and the paper says the
#   experiments "are to be described in detail in a subsequent paper". Nothing on
#   this page rests on it and it is not digitised. The paper's own Comment section
#   is blunt about the consequence: validity of the Stefan–Maxwell equations "has
#   not been established experimentally in multicomponent systems for other than
#   the stagnant gas case cited here".
# - **Table 2** (journal p. 100) compares eq. (43), the viscosity rule, with
#   experimental viscosities of a number of gas mixtures. Wilke takes the agreement
#   as "an indirect indication of the correctness of Equation (6) as a general
#   form" (p. 101). It is not digitised and nothing on this page rests on it.
# - **Figure 3** is *recomputed*, not traced: both of its curves follow from the
#   paper's own eqs. (2) and (6) and the printed conditions of Example IV, and the
#   two scalars the text prints beside it (2.15 and 2.22 sq.cm./sec.) are
#   reproduced from that computation. Never trace a curve you can compute.
# - **Gas mixture viscosities** (eqs. 39–43, Table 2), the Buddenberg–Wilke
#   result, a different catalogue case.
# - **Equipment capacity coefficients** (eqs. 44–57), the transfer-unit algebra
#   that follows from the flux equations; it introduces no new closure.

# %% [markdown]
# ## The published model
#
# Notation is Wilke's own (journal p. 103): $p$ partial pressure in atm, $y$ mole
# fraction, $N$ rate of diffusion in g.mole/(sq.cm.)(sec.), $x$ the effective film
# thickness in cm, $R$ the gas constant in (cu.cm.)(atm.)/(g.mole)(°K).
#
# ### The rule: eq. (6)
#
# For diffusion of $A$ into a mixture of gases $B, C, D, \dots$, Wilke writes the
# Maxwell friction balance (his eq. 3), sets $U_B = U_C = \cdots = 0$ ("in the case
# of all gases being stagnant except $A$"), and reaches
#
# $$
# D'_A \;=\; \frac{1-y_A}{\dfrac{y_B}{D_{AB}}+\dfrac{y_C}{D_{AC}}+\dfrac{y_D}{D_{AD}}+\cdots}
# \tag{6}
# $$
#
# with the equivalent form (6a) in which the $y$'s are mole fractions "in the inert
# gas portion considered separately from diffusing gas $A$", so that $D'_A$ "is
# constant for a given inert gas composition and independent of the mole fraction
# of $A$". A footnote records that "this result was partially anticipated by
# Stefan".
#
# ### The flux equations: eqs. (9)–(17)
#
# The defining rate equation for component $A$ of a multicomponent system is
# Fick's law plus bulk flow,
#
# $$
# N_A \;=\; -\frac{D'_A P}{RT}\frac{\mathrm{d}y_A}{\mathrm{d}x} + N_t\,y_A ,
# \tag{9}
# $$
#
# with $N_t$ the total net rate of transfer. Wilke introduces
# $\phi_A = N_A/N_t$ (eq. 10) and integrates eq. (9) at constant $D''_A$ to
#
# $$
# N_A \;=\; \frac{\phi_A D''_A P}{RTx}\,\ln\frac{\phi_A - y_{A_2}}{\phi_A - y_{A_1}},
# \tag{14}
# $$
#
# which he rearranges into the film-pressure-factor form
#
# $$
# N_A \;=\; \frac{D''_A P}{RTx\,(p_f)_A}\,(p_{A_1}-p_{A_2}),
# \qquad
# (p_f)_A = \frac{P}{\phi_A}\,(\phi_A-y_A)_{lm}.
# \tag{15, 16}
# $$
#
# Eqs. (14) and (15) are the *same* equation; (14) is the form used below because
# it stays finite as $N_t \to 0$. The two familiar limits are printed: for one gas
# through a second stagnant gas $\phi_A = 1$ and $(p_f)_A = (P-p_A)_{lm}$, giving
# the classic Stefan equation (20); for equimolal counterdiffusion
# $\phi_A = \infty$ and $(p_f)_A = P$.
#
# ### Method 1: the rule, at the arithmetic-mean composition
#
# $$
# D''_A = \frac{1-y'_A}{\dfrac{y'_B}{D_{AB}}+\dfrac{y'_C}{D_{AC}}+\cdots},
# \qquad y'_A = \tfrac12\,(y_{A_1}+y_{A_2}),\ \ \text{etc.}
# \tag{25}
# $$
#
# ### Method 2: the rule with the flux ratios kept
#
# Wilke's own refinement, which he describes as the same rule at an *effective film
# composition*. Partial film pressure factors are defined pairwise
# (eqs. 30–32), for instance
#
# $$
# (p_f)_{AB} = \frac{P}{\phi_{AB}}\,(y'_A+y'_B)\,(\phi_{AB}-y'_{AB}),
# \qquad
# y'_{AB} = \frac{y'_A}{y'_A+y'_B},\quad \phi_{AB} = \frac{N_A}{N_A+N_B},
# $$
#
# normalised into effective mole fractions (eqs. 27–29),
# $y''_B = (p_f)_{AB}/[(p_f)_{AB}+(p_f)_{AC}+\cdots]$, and fed back into the same
# harmonic average (eq. 26):
#
# $$
# D''_A = \frac{1}{\dfrac{y''_B}{D_{AB}}+\dfrac{y''_C}{D_{AC}}+\cdots}.
# \tag{26}
# $$
#
# One branch is stated in words and is live in the data: *"it is possible to
# obtain a negative partial film pressure factor in Equations (30)-(32). In such
# cases it is recommended that the presence of the component giving the negative
# value be neglected … and its partial film pressure factor assumed equal to zero
# in Equations (27)-(29)."* Example VIII takes that branch.
#
# Wilke offers the effective composition "only in a qualitative sense with no
# pretense of rigor" (p. 100). Written out, its coefficient is exact at one composition. Inserting
# $y'_{AB}$ and $\phi_{AB}$ gives $(p_f)_{AB} = P\,(y'_B - y'_A N_B/N_A)$, so
# eq. (26), before any negative factor is set to zero, is
#
# $$
# D''_A = \frac{N_A - y'_A N_t}{\sum_{j\neq A}\,(N_A y'_j - y'_A N_j)/D_{Aj}} ,
# $$
#
# the Stefan-Maxwell effective diffusivity at the same arithmetic-mean
# composition: eq. (6.1.7) of Taylor and Krishna (p. 125), credited there to Bird
# et al. (1960). Their second sum is printed without its factor $x_i$; the
# balance requires it, and their eq. (6.1.11) has it. Method 2 therefore does not
# move the composition. It restores the flux ratios $N_j/N_A$, which eq. (6) loses
# by setting them to zero.
#
# What eq. (6) does when the other fluxes are *not* zero follows from putting it
# into eq. (9) and comparing with the Stefan-Maxwell balance:
#
# $$
# c\,\frac{\mathrm{d}y_A}{\mathrm{d}x} = -N_A\sum_{j\neq A}\frac{y_j}{D_{Aj}}
# + y_A\sum_{j\neq A}\frac{N_j}{D_{Aj}}
# \quad\text{(exact)},\qquad
# c\,\frac{\mathrm{d}y_A}{\mathrm{d}x} = -N_A\sum_{j\neq A}\frac{y_j}{D_{Aj}}
# + \frac{y_A}{D'_A}\sum_{j\neq A} N_j
# \quad\text{(the rule)}.
# $$
#
# The first terms are the same. The flux of each other species gets the mean
# coefficient $D'_A$ in place of its own binary $D_{Aj}$, and that is the whole
# difference at any one composition.
#
# ### Method 3: the exact solution
#
# For simultaneous diffusion of $A$ and $B$ through a third **stagnant** gas $C$
# Wilke quotes Sherwood's differential equations,
#
# $$
# -\frac{P}{RT}\frac{\mathrm{d}p_A}{\mathrm{d}x}
# =\left[\frac{1}{D_{AB}}-\frac{1}{D_{AC}}\right]N_A p_B
# -\left[\frac{N_B}{D_{AB}}+\frac{N_A}{D_{AC}}\right]p_A + \frac{N_A P}{D_{AC}},
# \tag{21}
# $$
#
# with eq. (22) the same expression under $A \leftrightarrow B$, and Gilliland's
# integral
#
# $$
# \frac{N_A}{D_{AC}}+\frac{N_B}{D_{BC}} = \frac{P}{RTx}\,\ln\frac{p_{C_2}}{p_{C_1}}
# \tag{23}
# $$
#
# together with eq. (24). Rates "calculated by Equations (21)–(24) are tabulated
# under method 3 in Table 1, and are considered to be correct solutions to these
# examples to be used for testing the approximate methods."
#
# ### These are the Stefan–Maxwell equations, and that is checked below
#
# Writing the standard Maxwell–Stefan balance for an ideal ternary at constant
# $T$, $P$, with $c = P/RT$,
#
# $$
# \frac{\mathrm{d}y_i}{\mathrm{d}x} \;=\; \sum_{j\neq i}\frac{y_i N_j - y_j N_i}{c\,D_{ij}},
# $$
#
# and imposing $N_C = 0$ reproduces eq. (21) term for term; the derivation is
# carried out in the notebook. **It reproduces eq. (22) only after one printed
# subscript is corrected**, and eq. (23) then follows in three lines as the exact
# integral of the $C$ equation. Both facts are used below.

# %% [markdown]
# ## Parameters and assumptions
#
# All eight examples share the conditions printed in Table 1's own footnote and
# repeated on journal p. 98: one film thickness, one total pressure, one
# temperature, the system H₂, H₂O and CO₂, and three distinct binary
# diffusivities. The cell below prints the values the page uses, from `model.py`.
#
# Assumptions, all Wilke's:
#
# 1. **Steady state, one dimension, constant $T$ and $P$.** $N_A$ and $N_B$ are
#    constants of the problem.
# 2. **Gas $C$ is stagnant in every example**: $N_C = 0$. This is what makes the
#    problem two-dimensional in the unknowns and what makes eq. (23) exact.
# 3. **Ideal gas.** $c = P/RT$ is uniform.
# 4. The diffusion coefficients are *not* real: the table's own dagger footnote
#    says they "are estimated and do not correspond to true values". Nothing on
#    this page is a statement about carbon dioxide, water or hydrogen; every
#    number is a statement about the *methods*, compared with each other on
#    identical inputs.
# 5. $R$ is chosen: the paper prints its units but no value. $T$ is the 40 °C of
#    the table's footnote. Every method-versus-method
#    error is a ratio of two fluxes computed at the same $c = P/RT$, so $c$
#    cancels from it; the break table measures what a misread $R$ does to the
#    reproduction of the printed table, which is not a ratio.
#
# **Fit or test?** Neither, and the distinction still matters. Nothing on this page
# is fitted to anything: there is no adjustable parameter anywhere in Methods 1, 2
# or 3. What the page reports is a **model-versus-model** comparison on the
# author's own eight problems, using the author's own exact solution as the
# reference: a *reproduction*, not a *validation*. The paper's comparisons with
# measurements, Figure 1 and Table 2, are scoped out, so **no number on this page is
# tested against a measurement**, and the page never says otherwise.

# %%
print(f"film thickness x = {XLEN} cm,  P = {P_MM} mm Hg = {P_ATM:.6f} atm")
print(f"T = {T_K} K (the footnote's 40 degC),  R = {R_GAS} cc atm/(g.mol K), chosen")
print(f"c = P/RT = {C_TOT:.6e} g.mol/cm3;  Table 1 rates are printed x {SCALE:.0e}")

# %% [markdown]
# ## The data
#
# Three tier-6 datasets, all of them the authors' own computations. No page
# image is reproduced and no figure is digitised.
#
# - `wilke-1950-table1.csv`: every cell of Table 1 (journal p. 99), which is
#   printed rotated and was rotated losslessly and read cell by cell.
# - `wilke-1950-printed-intermediates.csv`: the printed steps of the
#   Example-VI sample calculation (journal p. 101), the numbers of the
#   Example-VI film-pressure-factor paragraph (p. 99), the two Example-IV
#   diffusivity averages, and the paper's own accuracy claim for Method 2.
# - `taylor-krishna-1993-example-8-5-1.csv`: Taylor and Krishna's worked
#   evaporation example, printed pages 201 to 203.
#
# Every printed number is also loaded as the literal the paper prints
# (`dtype=str`), so that "within the printed precision" is a count in half-units
# of the last printed digit, never a guess from a float.
#
# **No other page's dataset is loaded**, so the cross-page reconciliation rule does
# not apply. The related page `A4.2` reaches a Wilke-versus-Maxwell-Stefan
# comparison from Krishna and Wesselingh (1997) on the Duncan-Toor two-bulb
# experiment; it shares no dataset, no solver and no number with this page.
#
# ### Three self-consistency checks the table imposes on itself
#
# Before anything is computed *from* the table, three constraints check what was
# read *off* it. All three are properties of the printed table alone.

# %%
T1 = load_data("wilke-1950-table1.csv", page=PAGE)
# the same files re-read as text, so that print-rounding bounds are taken from
# the LITERAL the paper prints rather than inferred from a float's repr (a
# printed trailing zero, "0.330", would otherwise be lost)
T1S = load_data("wilke-1950-table1.csv", page=PAGE, dtype=str)
PI = load_data("wilke-1950-printed-intermediates.csv", page=PAGE)
PIS = load_data("wilke-1950-printed-intermediates.csv", page=PAGE, dtype=str)
TK = load_data("taylor-krishna-1993-example-8-5-1.csv", page=PAGE)
TKS = load_data("taylor-krishna-1993-example-8-5-1.csv", page=PAGE, dtype=str)
tk = dict(zip(TK.quantity, TK.value))
tks = dict(zip(TKS.quantity, TKS.value))
pi = {(r.quantity, str(r.example), str(r.method)): r.value for r in PI.itertuples()}
pis = {(r.quantity, str(r.example), str(r.method)): r.value for r in PIS.itertuples()}

BASE = T1.drop_duplicates("example").set_index("example")
EXN = list(BASE.index)
set_table(BASE)


def _decimals(lit):
    """Digits after the decimal point in a printed literal."""
    lit = str(lit).strip()
    return len(lit.split(".")[1]) if "." in lit else 0


def half_unit(lit):
    """Half a unit in the last digit a printed literal shows."""
    return 0.5 * 10.0 ** -_decimals(lit)


def half_units(calc, printed, lit):
    """|calc - printed| in half-units of the literal's last printed digit."""
    return abs(calc - printed) / half_unit(lit)


s1 = BASE[["p1_A", "p1_B", "p1_C"]].sum(axis=1)
s2 = BASE[["p2_A", "p2_B", "p2_C"]].sum(axis=1)
print(f"check 1  {2 * len(BASE)} partial-pressure sums, max |sum - {P_MM:.0f} mm| = "
      f"{np.max(np.abs(np.r_[s1.values, s2.values] - P_MM)):.3e} mm Hg")
VALS = {}
for e, r in BASE.iterrows():
    for lab in ("AB", "AC", "BC"):
        pair = frozenset((r[f"gas_{lab[0]}"], r[f"gas_{lab[1]}"]))
        VALS.setdefault(pair, set()).add(r[f"D_{lab}"])
print(f"check 2  {3 * len(BASE)} diffusivity cells -> {len(VALS)} distinct gas pairs, "
      f"each with {[len(v) for v in VALS.values()]} distinct value(s)")
for pair, v in VALS.items():
    print(f"           {'-'.join(sorted(pair)):>10} : {sorted(v)[0]:.4f} cm2/s")
# check 3: the exponent glyph.  Both the Table 1 header multiplier and the
# exponent on journal p. 101 are illegible at native resolution.  Arithmetic,
# not pixel shape, fixes them: Method 1 for Example I and the p. 101 chain are
# recomputed below and land on the printed digits only for this multiplier.
print(f"check 3  multiplier set to {SCALE:.0e} by arithmetic (see Results); "
      "the printed glyph is not legible and is not used")

# %% [markdown]
# Check 1 is exact on every sum, which is what fixes the five-figure entries: a
# single mis-read digit in any of them would leave a residue. Check 2 collapses
# the diffusivity cells onto three numbers and passes on rows VI and VII, where
# $A$ and $C$ are permuted; a mis-assignment there is the most likely
# transcription error in the table, and the break table shows the check catching
# it. Check 3 is an ambiguous glyph settled by arithmetic rather than by pixel
# shape; the two recomputations that settle it are in Results.

# %% [markdown]
# ## PyMRM implementation
#
# ### The Stefan-Maxwell film, and Wilke's eqs. (21) to (23) derived from it
#
# With $c = P/RT$ constant, $N_C = 0$, and $y_C = 1-y_A-y_B$, the Maxwell-Stefan
# balances for $A$ and $B$ are **linear in $(y_A, y_B)$ with constant
# coefficients**:
#
# $$
# -c\,\frac{\mathrm{d}y_A}{\mathrm{d}x}
# = N_A\!\left(\frac{y_B}{D_{AB}}+\frac{y_C}{D_{AC}}\right) - N_B\frac{y_A}{D_{AB}},
# \qquad
# -c\,\frac{\mathrm{d}y_B}{\mathrm{d}x}
# = N_B\!\left(\frac{y_A}{D_{AB}}+\frac{y_C}{D_{BC}}\right) - N_A\frac{y_B}{D_{AB}} .
# $$
#
# Multiplying the first by $P$ and substituting $p = Py$ gives Wilke's eq. (21)
# **term for term**. The second gives his eq. (22) only if the bracket
# $[1/D_{AB} - 1/D_{AC}]$ is read as $[1/D_{AB} - 1/D_{BC}]$; that is proved to be
# a misprint below, from the paper's own eq. (23).
#
# Adding the two and using $y_A+y_B = 1-y_C$ collapses everything except a term in
# $y_C$:
#
# $$
# c\,\frac{\mathrm{d}y_C}{\mathrm{d}x} = \left(\frac{N_A}{D_{AC}}+\frac{N_B}{D_{BC}}\right) y_C
# \;\Longrightarrow\;
# \frac{N_A}{D_{AC}}+\frac{N_B}{D_{BC}} = \frac{c}{x}\ln\frac{y_{C_2}}{y_{C_1}},
# $$
#
# which is exactly eq. (23). It is used three ways: to reduce the exact problem to
# a **one-dimensional** root find, as a constraint on the *printed* Method-3
# numbers, and as the proof that eq. (22)'s subscript is wrong.
#
# ### Three routes to the exact answer
#
# | route | what it is | what it can catch |
# |---|---|---|
# | **closed form** | the linear system integrated analytically: $y_C$ is one eigenmode with rate $\lambda_C$, and $f = N_B y_A - N_A y_B$ obeys $f' = \lambda_2 f - (Q/c)\,y_C$ with $\lambda_2 = N_t/(cD_{AB})$ | everything except an error in this derivation |
# | **matrix exponential** | $\dot{y} = My + b$ propagated with a closed-form $2\times2$ $\exp(Mx)$, no eigen-decomposition of the problem structure | an error in the closed-form derivation |
# | **pymrm finite volume** | `construct_grad` + `construct_div`, face-wise $[B]^{-1}$ with the boundary faces from `compute_boundary_values`, `NumJac` + `pymrm.newton` | a discretisation or operator misuse; refines to the other two at second order |
#
# The first two share no algebra beyond the definition of $M$; the third shares
# only the matrix $[B]$ with either. The finite-volume residual is nonlinear in
# $y$ through $[B]^{-1}$, which is why it is a Newton solve; the two analytic
# routes need no solver beyond a root find on $N_A$.
#
# **Roots, and how many.** Every flux pair on this page is a root of one scalar
# equation, found by `pymrm.checks.find_roots` on a logarithmic scan of each sign:
# $N_A$ for the exact problem (eq. 23 eliminates $N_B$), the ratio $r = N_B/N_A$
# for Methods 1 and 2 (both film equations become functions of $r$ once
# $\phi_A + \phi_B = 1$). Each problem is expected to have exactly **one** root
# in the scanned range: one physical flux pair per example. The scan reports
# every sign change it finds, so a second root would be seen, and the count is a
# claim below.

# %%
IDENT = lambda t: t  # noqa: E731  (no defect: the binaries as printed)
_SOLVED = {}


def solve_all(rule=wilke_rule, comp="mean", clip=True, Dfix=IDENT, c=C_TOT, x=XLEN,
              lim=2e-2):
    """Root lists of the exact problem, Method 1, Method 2 and the arithmetic null
    for all eight examples, under one configuration (cached per configuration)."""
    key = (rule.__name__, comp, clip, id(Dfix), c, x, lim)
    if key not in _SOLVED:
        out = {}
        for e in EXN:
            b = Dfix(tuple(unpack(e)[3:]))
            out[e] = dict(ex=exact_solve(e, lim=lim, x=x, binaries=b, c=c),
                          m1=method1(e, rule=rule, comp=comp, x=x, binaries=b, c=c)[0],
                          m2=method2(e, clip=clip, x=x, binaries=b, c=c)[0],
                          nl=method1(e, rule=arith_rule, x=x, binaries=b, c=c)[0])
        _SOLVED[key] = out
    return _SOLVED[key]


def _one(roots):
    """The pair of a problem with exactly one root; nan when it has none or several."""
    return np.array(roots[0]) if len(roots) == 1 else np.full(2, np.nan)


def amax(v):
    """Largest |v|; nan if any entry is nan (a defect that left no solution) or
    the set is empty (a defect that emptied it)."""
    v = np.abs(np.asarray(v, float))
    return float(np.max(v)) if v.size else np.nan


def amin(v):
    """Smallest |v|; nan if any entry is nan or the set is empty."""
    v = np.abs(np.asarray(v, float))
    return float(np.min(v)) if v.size else np.nan


def amed(v):
    """Median |v|; nan if any entry is nan or the set is empty."""
    v = np.abs(np.asarray(v, float))
    return float(np.median(v)) if v.size else np.nan


def pf_A_of(NA, NB, y1, y2):
    """Film pressure factor (p_f)_A of eqs. (16) and (17), mm Hg."""
    phi = NA / (NA + NB)
    lmv = (y1[0] - y2[0]) / np.log((phi - y2[0]) / (phi - y1[0]))
    return P_MM / phi * lmv


# The two alternative Method-3 N_B readings are recorded in the CSV's own
# read_note column; they are parsed from there, not retyped here.
ALT = {}
for _, r in T1.iterrows():
    m = re.search(r"alternative reading (-?[\d.]+)", str(r.read_note))
    if m:
        ALT[r.example] = float(m.group(1))

# Example III's Method-3 N_A has a last digit that reads as 8 or as 3.
III_NA_ALT = re.search(r"may be 3 \(([\d.]+)\)",
                       str(T1.read_note[T1.example == "III"].iloc[0])).group(1)

GROSS = 0.01        # an eq.-(23) miss no hand-solution slop explains
PHI_NEAR = 0.05     # "phi close to 1": the dominant species carries the net flux


def study(T=T1, pi_=None, rule=wilke_rule, comp="mean", clip=True, Dfix=IDENT,
          c=C_TOT, x=XLEN, lim=2e-2, near_tol=PHI_NEAR):
    """Every Table-1 claim of the page, from the printed table T and printed
    intermediates pi_, under one injected defect (none by default).

    The solver inputs (terminal compositions) always come from the table as
    read; T and pi_ change only what the results are compared WITH, and the
    data checks.  Underscored keys are tables and margins for display."""
    pi_ = pi if pi_ is None else pi_
    A = {}
    base = T.drop_duplicates("example").set_index("example")
    # ---- checks 1 and 2: properties of the printed table alone
    sums = np.r_[base[["p1_A", "p1_B", "p1_C"]].sum(axis=1).values,
                 base[["p2_A", "p2_B", "p2_C"]].sum(axis=1).values]
    A["pp_sum_resid"] = float(np.max(np.abs(sums - P_MM)))
    vals = {}
    for e, r in base.iterrows():
        for lab in ("AB", "AC", "BC"):
            pair = frozenset((r[f"gas_{lab[0]}"], r[f"gas_{lab[1]}"]))
            vals.setdefault(pair, set()).add(r[f"D_{lab}"])
    A["pair_consistent"] = bool(all(len(v) == 1 for v in vals.values()))
    # ---- the four solutions of every example
    sol = solve_all(rule, comp, clip, Dfix, c, x, lim)
    A["examples_with_one_root_each_method"] = int(
        sum(len(v) == 1 for s in sol.values() for v in s.values()))
    EX, M1, M2, NL = ({e: _one(s[k]) for e, s in sol.items()} for k in ("ex", "m1", "m2", "nl"))
    A["_EX"], A["_M1"], A["_M2"], A["_NL"] = EX, M1, M2, NL
    # ---- Table 1, cell by cell: deviation and half-units of the printed digit
    rows = []
    for e in EXN:
        ib = T.index[T.example == e][0]
        ip = T.index[(T.example == e) & (T.m3_preferred == 1)][0]
        for i, spc in enumerate("AB"):
            row = dict(example=e, species=spc, gas=base.loc[e, f"gas_{spc}"])
            for m, idx, calc in (("m1", ib, M1[e][i]), ("m2", ib, M2[e][i]),
                                 ("m3", ip, EX[e][i])):
                prt, lit = T.loc[idx, f"{m}_N{spc}"], T1S.loc[idx, f"{m}_N{spc}"]
                row[f"{m}_print"], row[f"{m}_calc"] = prt, calc * SCALE
                row[f"{m}_dev"] = calc * SCALE / prt - 1.0
                row[f"{m}_hu"] = half_units(calc * SCALE, prt, lit)
            row["null_calc"] = NL[e][i] * SCALE
            rows.append(row)
    R = pd.DataFrame(rows)
    A["_R"] = R
    defect = R.example.isin(["I", "II"]) & (R.species == "B")
    A["_m1_defect"] = defect
    A["table1_method1_repro_max_reldev"] = amax(R.m1_dev[~defect])
    A["table1_exampleVI_method1_NA_dev"] = amax(R.m1_dev[(R.example == "VI") & (R.species == "A")])
    A["table1_method2_repro_max_reldev"] = amax(R.m2_dev)
    m3 = np.abs(R.m3_dev.values)
    order = np.argsort(-np.nan_to_num(m3, nan=np.inf))
    A["table1_method3_repro_max_reldev"] = float(m3[order[0]])
    A["table1_method3_repro_second_max"] = float(m3[order[1]])
    A["table1_method3_worst_cell"] = f"{R.example[order[0]]}-{R.species[order[0]]}"
    for m, mask in (("m1", ~defect), ("m2", R.m2_dev.notna() | True), ("m3", R.m3_dev.notna() | True)):
        hu = R[f"{m}_hu"][mask].values
        A[f"table1_{m}_cells_within_print"] = int(np.sum(hu <= 1.0))
        A[f"_{m}_margin"] = float(np.min(np.abs(hu - 1.0)))
    # ---- defect 1: the lost minus signs of Method 1 N_B
    sd = [e for e in ("I", "II", "III") if (base.loc[e, "m1_NB"] > 0) != (M1[e][1] > 0)]
    A["method1_sign_defect_rows"] = ",".join(sd)
    A["method1_sign_defect_magnitude_dev"] = (
        max(abs(abs(M1[e][1] * SCALE / base.loc[e, "m1_NB"]) - 1) for e in sd) if sd else np.nan)
    # ---- unclear digit: Example VI, Method 1, against the paper's own p. 99 paragraph
    _, y1v, y2v, *_ = unpack("VI")
    pf_stated = pi_[("p_f_A", "VI", "1")]
    A["pf_A_exampleVI_method1"] = float(pf_A_of(*M1["VI"], y1v, y2v))
    A["pf_A_from_printed_cell"] = float(pf_A_of(base.loc["VI", "m1_NA"] / SCALE,
                                                base.loc["VI", "m1_NB"] / SCALE, y1v, y2v))
    A["pf_A_exampleVI_method1_reldev"] = abs(A["pf_A_exampleVI_method1"] / pf_stated - 1)
    A["pf_A_exampleVI_half_units"] = half_units(A["pf_A_exampleVI_method1"], pf_stated,
                                                pis[("p_f_A", "VI", "1")])
    ym = 0.5 * (y1v + y2v) * P_MM
    para = [half_units(v, pi_[(q, "VI", "1")], pis[(q, "VI", "1")])
            for v, q in ((ym[1], "p_B_mean"), (ym[2], "p_C_mean"), (ym[1] + ym[2], "p_BC_mean_sum"))]
    A["pf_paragraph_within_print"] = int(sum(h <= 1.0 for h in para))
    A["_para_margin"] = float(np.min(np.abs(np.array(para) - 1.0)))
    A["_para"] = (ym, para)
    # ---- the headline: each method against the exact solution
    H = []
    for e in EXN:
        ex = EX[e]
        for i, spc in enumerate("AB"):
            H.append(dict(example=e, species=spc, gas=base.loc[e, f"gas_{spc}"],
                          exact=ex[i] * SCALE, share=abs(ex[i]) / np.max(np.abs(ex)),
                          phi=ex[i] / ex.sum(), m1=M1[e][i] * SCALE, m2=M2[e][i] * SCALE,
                          null=NL[e][i] * SCALE))
    H = pd.DataFrame(H)
    for k in ("m1", "m2", "null"):
        H[f"{k}_err"] = H[k] / H["exact"] - 1.0
    H = H.sort_values("share").reset_index(drop=True)
    A["_H"] = H
    minor, major = H[H.share < 0.5], H[H.share >= 0.5]
    A["wilke_rule_max_err_vs_exact"] = amax(H.m1_err)
    A["wilke_rule_median_err_vs_exact"] = amed(H.m1_err)
    A["wilke_rule_max_err_majority_flux"] = amax(major.m1_err)
    A["wilke_rule_median_err_majority_flux"] = amed(major.m1_err)
    A["wilke_rule_max_err_minority_flux"] = amax(minor.m1_err)
    A["wilke_rule_median_err_minority_flux"] = amed(minor.m1_err)
    A["wilke_rule_min_err_minority_flux"] = amin(minor.m1_err.values)
    for e in ("IV", "VII"):
        A[f"wilke_rule_err_{e}_B"] = float(H[(H.example == e) & (H.species == "B")].m1_err.iloc[0])
    A["method2_max_err_vs_exact"] = amax(H.m2_err)
    A["method2_median_err_vs_exact"] = amed(H.m2_err)
    A["arithmetic_null_max_err_vs_exact"] = amax(H.null_err)
    A["arithmetic_null_median_err_vs_exact"] = amed(H.null_err)
    ratio = (H.null_err / H.m1_err).abs().values      # the null's error over the rule's
    A["arithmetic_null_worse_fluxes"] = int(np.sum(ratio > 1.0))
    A["_null_margin"] = float(np.min(np.abs(ratio - 1.0)))
    dom = H[H.share == 1.0]
    near = (dom.phi - 1.0).abs().values
    A["examples_dominant_phi_near_1"] = int(np.sum(near < near_tol))
    A["_near_margin"] = float(np.min(np.abs(near - near_tol)) / near_tol)
    A["_near"] = list(dom.example[near < near_tol])
    A["wilke_rule_max_err_dominant_phi_near_1"] = amax(dom.m1_err[near < near_tol])
    # the other moving gas in those films: its largest mole fraction at either end
    oth = []
    for e_, s_ in zip(dom.example[near < near_tol], dom.species[near < near_tol]):
        _, y1o, y2o, *_ = unpack(e_)
        oth.append(max(y1o["AB".index(s_) ^ 1], y2o["AB".index(s_) ^ 1]))
    A["dominant_phi_near_1_other_gas_max_y"] = float(max(oth)) if oth else np.nan
    # ---- the paper's own claim for Method 2, both readings
    cl = pi_[("method2_max_deviation_claim", "-", "2")] / 100.0

    def own_max(alt=None):
        d, at = [], []
        for e in EXN:
            ib = T.index[T.example == e][0]
            ip = T.index[(T.example == e) & (T.m3_preferred == 1)][0]
            for spc in "AB":
                m3v = ALT[e] if (alt == e and spc == "B") else T.loc[ip, f"m3_N{spc}"]
                d.append(abs(T.loc[ib, f"m2_N{spc}"] / m3v - 1.0))
                at.append(f"{e}-{spc}")
        return float(np.max(d)), at[int(np.argmax(d))]

    own, own_at = own_max()
    alts = {a: own_max(a) for a in ALT}
    worst_read = max([own] + [v for v, _ in alts.values()])
    A["_own"] = (own, own_at, alts, cl)
    A["method2_max_dev_on_printed_columns"] = own
    A["method2_max_dev_on_printed_alt_reading"] = max(v for v, _ in alts.values())
    A["method2_claim_holds_on_printed"] = bool(own < cl)
    A["_m_holds_printed"] = abs(cl - own) / cl
    A["method2_claim_holds_every_reading"] = bool(worst_read < cl)
    A["_m_holds_every"] = abs(cl - worst_read) / cl
    A["method2_claim_holds_vs_exact"] = bool(A["method2_max_err_vs_exact"] < cl)
    A["_m_holds_exact"] = abs(cl - A["method2_max_err_vs_exact"]) / cl
    # ---- Example IV: eq. (25) and the path average along the exact profile
    _, y1_4, y2_4, *b4 = unpack("IV")
    b4 = Dfix(tuple(b4))
    yref4 = {"mean": 0.5 * (y1_4 + y2_4), "point1": y1_4, "point2": y2_4}[comp]
    d25 = float(rule(yref4, 1, Dmat(*b4)))
    NA4, NB4 = EX["IV"]

    def DpB(xx):
        yA, yB = exact_closed(NA4, NB4, y1_4, *b4, x=xx, c=c)
        yA, yB = float(np.ravel(yA)[0]), float(np.ravel(yB)[0])
        return (1 - yB) / (yA / b4[0] + (1 - yA - yB) / b4[2])     # eq. (6) for H2O

    dpath = (x / quad(lambda s: 1.0 / DpB(s), 0.0, x, limit=400, epsabs=1e-14,
                      epsrel=1e-12)[0]) if np.isfinite(NA4) else np.nan
    A["_DpB"] = DpB
    k25, kpath = ("D_pp_H2O_eq25", "IV", "1"), ("D_pp_H2O_graphical", "IV", "-")
    A["eq25_DppB_exampleIV"], A["path_average_DppB_exampleIV"] = d25, float(dpath)
    A["eq25_DppB_exampleIV_reldev"] = abs(d25 / pi_[k25] - 1)
    A["path_average_DppB_exampleIV_reldev"] = abs(dpath / pi_[kpath] - 1)
    A["eq25_DppB_exampleIV_half_units"] = half_units(d25, pi_[k25], pis[k25])
    A["path_average_DppB_exampleIV_half_units"] = half_units(dpath, pi_[kpath], pis[kpath])
    # ---- eq. (23) as a constraint on every printed Method-3 pair
    e23 = []
    for idx, r in T.iterrows():
        if pd.isna(r.m3_NA):
            continue
        _, y1, y2, *bb = unpack(r.example)
        DAB, DAC, DBC = Dfix(tuple(bb))
        rhs = c / x * np.log(y2[2] / y1[2])
        lhs = (r.m3_NA / DAC + r.m3_NB / DBC) / SCALE
        lit = T1S.loc[idx]
        # half a unit in the last printed digit of N_A and N_B, through eq. (23)
        bnd = (half_unit(lit.m3_NA) / DAC + half_unit(lit.m3_NB) / DBC) / SCALE / abs(rhs)
        # ...and of the two printed p_C, which enter through ln(p_C2/p_C1)
        h1, h2 = half_unit(lit.p1_C), half_unit(lit.p2_C)
        L0 = np.log(y2[2] / y1[2])
        lo = np.log((y2[2] * P_MM - h2) / (y1[2] * P_MM + h1))
        hi = np.log((y2[2] * P_MM + h2) / (y1[2] * P_MM - h1))
        pbnd = max(abs(lo / L0 - 1), abs(hi / L0 - 1))
        e23.append(dict(example=r.example, m3_set=int(r.m3_set), NA=r.m3_NA, NB=r.m3_NB,
                        resid=lhs / rhs - 1.0, round_bound=bnd, full_bound=bnd + pbnd,
                        rhs=rhs, DAC=DAC, DBC=DBC))
    E23 = pd.DataFrame(e23)
    A["_E23"] = E23
    ar = E23.resid.abs()
    A["eq23_pairs_inside_1pct"] = int(np.sum(ar <= GROSS))
    A["_e23_1pct_margin"] = float(np.min(np.abs(ar - GROSS)) / GROSS)
    A["eq23_pairs_inside_round_bound"] = int(np.sum(ar <= E23.round_bound))
    A["_e23_round_margin"] = float(np.min(np.abs(ar / E23.round_bound - 1)))
    A["eq23_pairs_inside_full_bound"] = int(np.sum(ar <= E23.full_bound))
    A["_e23_full_margin"] = float(np.min(np.abs(ar / E23.full_bound - 1)))
    A["eq23_max_resid_consistent_rows"] = amax(E23.resid[ar <= GROSS])
    r1 = E23[(E23.example == "I") & (E23.m3_set == 3)].iloc[0]
    r3 = E23[E23.example == "III"].iloc[0]
    A["eq23_exI_set3_resid"], A["eq23_exI_set3_round_bound"] = r1.resid, r1.round_bound
    A["eq23_exIII_resid"], A["eq23_exIII_round_bound"] = r3.resid, r3.round_bound
    # Example III under both readings of its N_A, and the best one-digit change
    lit_B = T1S[T1S.example == "III"].m3_NB.iloc[0]
    if r3.NB != float(lit_B):
        lit_B = f"{r3.NB:.4f}"

    def miss(a, b):
        return (float(a) / r3.DAC + float(b) / r3.DBC) / SCALE / r3.rhs - 1.0

    def one_digit(s):
        return [s[:k] + d + s[k + 1:] for k, ch in enumerate(s) if ch.isdigit()
                for d in "0123456789" if d != ch]

    A["eq23_exIII_resid_alt_reading"] = miss(III_NA_ALT, lit_B)
    lit_A = T1S[T1S.example == "III"].m3_NA.iloc[0]
    A["eq23_exIII_best_one_digit_resid"] = amin(
        [miss(a, b) for na in (lit_A, III_NA_ALT)
         for a, b in [(v, lit_B) for v in one_digit(na)] + [(na, v) for v in one_digit(lit_B)]])
    # Example I set 3: the best change of one digit in N_A and in N_B
    litI = T1S[(T1S.example == "I") & (T1S.m3_set == "3")].iloc[0]
    missI = lambda a, b: abs((float(a) / r1.DAC + float(b) / r1.DBC) / SCALE / r1.rhs - 1.0)  # noqa: E731
    candB = sorted(one_digit(litI.m3_NB), key=lambda v: missI(litI.m3_NA, v))
    candA = sorted(one_digit(litI.m3_NA), key=lambda v: missI(v, litI.m3_NB))
    A["eq23_exI_set3_best_NB_digit_resid"] = float(missI(litI.m3_NA, candB[0]))
    A["eq23_exI_set3_best_NB_digit_value"] = float(candB[0])
    A["eq23_exI_set3_best_NA_digit_resid"] = float(missI(candA[0], litI.m3_NB))
    A["eq23_exI_set3_NB_required"] = (r1.rhs - r1.NA / SCALE / r1.DAC) * r1.DBC * SCALE
    A["eq23_exI_set3_NA_required"] = (r1.rhs - r1.NB / SCALE / r1.DBC) * r1.DAC * SCALE
    return A


S0 = study()
print(f"{S0['examples_with_one_root_each_method']} of {4 * len(EXN)} problems (exact, "
      "Method 1, Method 2 and the null, for each example) have exactly one root in "
      "the scanned range")

# %% [markdown]
# ## Results
#
# ### The highest-ranked validation first: the sample calculation
#
# Journal p. 101 works Example VI by Method 2 and prints **every intermediate**.
# That is a rank-1 validation (a worked example with printed intermediates), so
# it comes before any comparison the page constructs for itself. The chain is
# reproduced with $\phi_A$ taken from the paper's own assumed pair ($N'_B$ and
# $N'_A$ of the first approximation, printed in the data file), so each printed
# line is checked against the same input the paper used, not against a
# converged answer.

# %%
_, y1_VI, y2_VI, DAB6, DAC6, DBC6 = unpack("VI")
yref6 = 0.5 * (y1_VI + y2_VI)
NpB, NpA = pi[("N_prime_B", "VI", "2")], pi[("N_prime_A_first", "VI", "2")]
phiA6 = NpA / (NpB + NpA)
SAMPLE_KEYS = ["phi_A", "p_f_A", "p_f_AB", "p_f_AC", "y_pp_B", "y_pp_C", "D_pp_A",
               "N_prime_A", "N_A"]


def sample_chain(Rg_=R_GAS, T_=T_K, x=XLEN, D_override=IDENT):
    """The printed steps of the p. 101 sample calculation, as a function of
    every input a misreading could damage."""
    DAB, DAC, DBC = D_override((DAB6, DAC6, DBC6))
    D = Dmat(DAB, DAC, DBC)
    lm_ = (y1_VI[0] - y2_VI[0]) / np.log((phiA6 - y2_VI[0]) / (phiA6 - y1_VI[0]))
    pf_A = P_MM / phiA6 * lm_                                  # eqs. (16) + (17)
    p = m2_pieces(yref6, phiA6, D)
    Npr = p[0] * (y1_VI[0] - y2_VI[0]) * P_MM / pf_A           # eq. (15), N' form
    Nabs = Npr * P_ATM / (Rg_ * T_ * x)
    return dict(zip(SAMPLE_KEYS, (phiA6, pf_A, p[("pf", 0)][1], p[("pf", 0)][2],
                                  p[("ypp", 0)][1], p[("ypp", 0)][2], p[0], Npr,
                                  Nabs * SCALE)))


def sample_study(**kw):
    """Largest relative deviation and the count within the printed digit."""
    ch = sample_chain(**kw)
    dev = [abs(ch[k] / pi[(k, "VI", "2")] - 1.0) for k in SAMPLE_KEYS]
    hu = np.array([half_units(ch[k], pi[(k, "VI", "2")], pis[(k, "VI", "2")])
                   for k in SAMPLE_KEYS])
    return {"sample_calc_max_reldev": float(np.max(dev)),
            "sample_calc_within_print": int(np.sum(hu <= 1.0)),
            "_margin": float(np.min(np.abs(hu - 1.0))), "_chain": ch, "_hu": hu, "_dev": dev}


SC = sample_study()
print(f"{'quantity':>12}{'printed':>12}{'recomputed':>14}{'rel dev':>11}{'half-units':>12}")
for k, d, h in zip(SAMPLE_KEYS, SC["_dev"], SC["_hu"]):
    print(f"{k:>12}{pis[(k, 'VI', '2')]:>12}{SC['_chain'][k]:14.6g}{d:11.2%}{h:12.2f}")
print(f"\n{SC['sample_calc_within_print']} of {len(SAMPLE_KEYS)} printed intermediates "
      "within half a unit of their last printed digit; max relative deviation "
      f"{SC['sample_calc_max_reldev']:.2%}")
print(f"The last line closes on {SC['_chain']['N_A'] / SCALE:.4g} g.mol/(s cm2), the printed "
      f"{pis[('N_A', 'VI', '2')]} only with the multiplier {SCALE:.0e}: that fixes the "
      "illegible exponent glyph.")

# %% [markdown]
# ### Table 1, recomputed cell by cell
#
# Deviations are relative; `hu` is the distance in half-units of the last digit
# the table prints, so `hu <= 1` means the recomputation rounds to the printed
# entry.

# %%
R = S0["_R"]
print("printed (as read) vs recomputed, all x 1e5 g.moles/(sec.)(sq.cm.)\n")
pd.set_option("display.width", 200, "display.max_columns", 40)
print(R[["example", "species", "gas", "m1_print", "m1_calc", "m1_dev", "m1_hu",
         "m2_print", "m2_calc", "m2_dev", "m2_hu", "m3_print", "m3_calc", "m3_dev",
         "m3_hu"]]
      .to_string(index=False,
                 formatters={**{c: (lambda v: f"{v:+.2%}") for c in ("m1_dev", "m2_dev", "m3_dev")},
                             **{c: (lambda v: f"{v:7.1f}") for c in ("m1_hu", "m2_hu", "m3_hu")}},
                 float_format=lambda v: f"{v:9.4f}"))
print(f"\nFew cells round to the printed entry: {S0['table1_m1_cells_within_print']} of "
      f"the {int((~S0['_m1_defect']).sum())} Method-1 cells (the two printed minus signs "
      f"below left out), at R = {R_GAS}, chosen because the paper prints no value; "
      f"largest deviation {S0['table1_method1_repro_max_reldev']:.2%}")
for m, lab in (("m2", "Method 2"), ("m3", "Method 3")):
    print(f"{lab}: {S0[f'table1_{m}_cells_within_print']} of {len(R)} cells round to the "
          f"printed entry, at the chosen R; largest deviation "
          f"{S0[f'table1_method{m[1]}_repro_max_reldev']:.2%}, nothing left out")
print(f"Method 3's largest miss is cell {S0['table1_method3_worst_cell']}; the next "
      f"largest is {S0['table1_method3_repro_second_max']:.2%}")
print(f"\nMethod 1 for Example I lands on {S0['_M1']['I'][0]:.4g} g.mol/(s cm2) against a "
      f"printed {T1S.m1_NA.iloc[0]} x 1e5: the second recomputation fixing the multiplier.")

# %% [markdown]
# Three things in that table need a note, and each is established below
# on the paper's own numbers rather than asserted:
#
# 1. **Examples I and II, Method 1, $N_B$**: the printed magnitudes are right and
#    the **minus signs are missing**. Example III, which has the identical
#    geometry, prints its minus sign.
# 2. **Example VI, Method 1, $N_A$**: the second decimal of the cell is unclear
#    on the scan. The page reads it from the paper's own text and numbers, and the
#    cell then agrees with the recomputation.
# 3. **Example I, Method 3**: three solution sets are printed. Only one is a
#    solution of the exact problem.
#
# A fourth entry is *not* a defect and is not excluded from anything: Example VI's
# **Method-3** $N_A$, the largest Method-3 miss in the table. It is Wilke's own
# hand solution going soft on the **minority** flux, the same species the page's
# headline is about, and it is carried in the Method-3 reproduction at full
# weight.

# %%
# ---------------- defect 1: the two missing minus signs ---------------------
M1 = S0["_M1"]
print("defect 1: Method 1, N_B, Examples I and II\n")
for e in ("I", "II", "III"):
    _, y1, y2, *_ = unpack(e)
    print(f"  Example {e:>3}: p_B goes {y1[1]*P_MM:7.3f} -> {y2[1]*P_MM:7.3f} mm "
          f"(B moves in -x, so N_B < 0) | printed m1_NB = {BASE.loc[e, 'm1_NB']:+8.4f} | "
          f"recomputed {M1[e][1]*SCALE:+8.4f}")
print(f"\n  rows whose printed sign contradicts the recomputation: "
      f"{S0['method1_sign_defect_rows']}")
print(f"  magnitudes agree to {S0['method1_sign_defect_magnitude_dev']:.2%}, so this is a "
      "lost minus sign, not a wrong number.")

# ---------------- an unclear digit: Example VI, Method 1 ---------------------
print("\n\nUnclear digit: Method 1, N_A, Example VI, against the paper's own p. 99 text\n")
pf_stated = pi[("p_f_A", "VI", "1")]
print(f"  paper, journal p. 99: '(the) film pressure factor for the diffusion of A "
      f"as calculated\n  under Method 1 is {pis[('p_f_A', 'VI', '1')]} mm'\n")
_, y1v, y2v, *_ = unpack("VI")
ALT_READING = -0.104  # the other reading of the unclear second decimal (0 for 9)
pf_alt = pf_A_of(ALT_READING / SCALE, BASE.loc["VI", "m1_NB"] / SCALE, y1v, y2v)
print(f"  from the stored Table-1 pair ({BASE.loc['VI', 'm1_NA']:+.3f}, "
      f"{BASE.loc['VI', 'm1_NB']:+.2f}) : (p_f)_A = {S0['pf_A_from_printed_cell']:7.1f} mm")
print(f"  the same pair with the unclear digit read as 0 ({ALT_READING:+.3f}) : (p_f)_A = {pf_alt:7.1f} mm")
print(f"  from Method 1 solved here  ({M1['VI'][0]*SCALE:+.3f}, {M1['VI'][1]*SCALE:+.2f}) : "
      f"(p_f)_A = {S0['pf_A_exampleVI_method1']:7.1f} mm, "
      f"{S0['pf_A_exampleVI_method1_reldev']:.2%} or {S0['pf_A_exampleVI_half_units']:.1f} "
      "half-units from the text")
ym, para = S0["_para"]
print(f"\n  the same paragraph's other three numbers, recomputed: "
      f"y'_B P = {ym[1]:.2f} mm (printed {pis[('p_B_mean', 'VI', '1')]}), "
      f"y'_C P = {ym[2]:.2f} mm (printed {pis[('p_C_mean', 'VI', '1')]}), "
      f"sum = {ym[1] + ym[2]:.2f} mm (printed {pis[('p_BC_mean_sum', 'VI', '1')]})")
print(f"  {S0['pf_paragraph_within_print']} of 3 round to the printed value: the paragraph "
      "is internally consistent and agrees with the recomputation.")
print(f"\n  The same passage ends: 'This would account for the high value for the rate of "
      f"diffusion of A obtained by Method 1 compared with the correct result obtained by "
      f"Method 3.' Method 3 prints {BASE.loc['VI', 'm3_NA']:+.3f}: "
      f"the stored Method-1 value {BASE.loc['VI', 'm1_NA']:+.3f} is larger in size "
      f"({abs(BASE.loc['VI', 'm1_NA']) > abs(BASE.loc['VI', 'm3_NA'])}), the other reading "
      f"{ALT_READING:+.3f} is not ({abs(ALT_READING) > abs(BASE.loc['VI', 'm3_NA'])}).")
print("  So the cell is read as -0.194; the scan alone does not decide, and the paper's own "
      "numbers do. The Method-1 recomputation agrees with it.")

# %%
# ---------------- defect 2: eq. (22)'s subscript ---------------------------
import sympy as smp
yA, yB, NAs, NBs, dAB, dAC, dBC = smp.symbols("y_A y_B N_A N_B D_AB D_AC D_BC")
yC = 1 - yA - yB
ms21 = yB*NAs/dAB - yA*NBs/dAB + yC*NAs/dAC           # Maxwell-Stefan, N_C = 0
ms22 = yA*NBs/dAB - yB*NAs/dAB + yC*NBs/dBC


def rhs21(d=dAC):
    """Wilke eq. (21) in mole fractions, its first bracket [1/D_AB - 1/d]."""
    return (1/dAB - 1/d)*NAs*yB - (NBs/dAB + NAs/dAC)*yA + NAs/dAC


def rhs22(d=dAC):
    """Wilke eq. (22) in mole fractions, its first bracket [1/D_AB - 1/d]."""
    return (1/dAB - 1/d)*NBs*yA - (NAs/dAB + NBs/dBC)*yB + NBs/dBC


def eq22_closes(bracket21=dAC):
    """Which reading of eq. (22)'s first bracket makes (21) + (22) integrate to eq. (23)."""
    ok = [tag for tag, d in (("D_AC", dAC), ("D_BC", dBC))
          if smp.simplify(smp.expand(rhs21(bracket21) + rhs22(d))
                          - (NAs/dAC + NBs/dBC)*yC) == 0]
    return ",".join(ok) or "none"


print("defect 2: eq. (22) as printed is inconsistent with eq. (23)\n")
print("  eq. (21) printed:  ... = [1/D_AB - 1/D_AC] N_A p_B - [N_B/D_AB + N_A/D_AC] p_A + N_A P/D_AC")
print("  eq. (22) printed:  ... = [1/D_AB - 1/D_AC] N_B p_A - [N_A/D_AB + N_B/D_BC] p_B + N_B P/D_BC")
print("  (21) minus Maxwell-Stefan :", smp.simplify(rhs21() - ms21))
print("  (22) as printed minus MS  :", smp.simplify(rhs22(dAC) - ms22))
print("  (22) with D_AC -> D_BC    :", smp.simplify(rhs22(dBC) - ms22))
EQ22 = eq22_closes()
print(f"  readings of (22)'s first bracket for which (21) + (22) integrate to eq. (23): {EQ22}")
print("\n  Eq. (23) is the equation Wilke says Method 3 was solved from, and most printed"
      " Method-3\n  pairs satisfy it (V2 below), so the free symbol is the subscript in (22)."
      "  Reported, not\n  repaired (the CSV holds no equations); every computation here uses"
      " the corrected form.")

# %% [markdown]
# ### The headline: where the rule is not exact, and how it fails
#
# The comparison is against the exact solution computed here, not against Wilke's
# Method-3 column; his column is used separately, as a transcription check.
# Species $C$ carries no flux in every example, so the departure from the rule's
# stated condition is measured by the **flux share** of each species,
# $|N_i|/\max(|N_A|,|N_B|)$, and by $\phi_i = N_i/N_t$.

# %%
H = S0["_H"]
print("Wilke's rule (Method 1), Method 2 (flux ratios kept) and the arithmetic-mean")
print("null, each against the exact solution of the SAME eight problems.\n")
print(H[["example", "species", "gas", "share", "phi", "exact", "m1", "m1_err",
         "m2", "m2_err", "null", "null_err"]].to_string(
    index=False,
    formatters={"m1_err": lambda v: f"{v:+.2%}", "m2_err": lambda v: f"{v:+.2%}",
                "null_err": lambda v: f"{v:+.2%}", "share": lambda v: f"{v:.4f}",
                "phi": lambda v: f"{v:8.4f}"},
    float_format=lambda v: f"{v:9.4f}"))
nmin, nmaj = int((H.share < 0.5).sum()), int((H.share >= 0.5).sum())
print(f"\n  Wilke rule (Method 1)   : max {S0['wilke_rule_max_err_vs_exact']:.1%}, "
      f"median {S0['wilke_rule_median_err_vs_exact']:.1%}")
print(f"  flux ratios kept        : max {S0['method2_max_err_vs_exact']:.1%}, "
      f"median {S0['method2_median_err_vs_exact']:.1%}   (Method 2)")
print(f"  arithmetic-mean null    : max {S0['arithmetic_null_max_err_vs_exact']:.1%}, "
      f"median {S0['arithmetic_null_median_err_vs_exact']:.1%}; "
      f"worse than Wilke's rule on {S0['arithmetic_null_worse_fluxes']} of {len(H)} fluxes")
print(f"\n  Method 1, minority-flux species (share < 0.5, n = {nmin}): median "
      f"{S0['wilke_rule_median_err_minority_flux']:.1%}, from "
      f"{S0['wilke_rule_min_err_minority_flux']:.1%} to {S0['wilke_rule_max_err_minority_flux']:.1%}")
print(f"  Method 1, majority-flux species (share >= 0.5, n = {nmaj}): median "
      f"{S0['wilke_rule_median_err_majority_flux']:.1%}, max {S0['wilke_rule_max_err_majority_flux']:.1%} "
      "(where the two fluxes are comparable)")
_small = H.loc[H.groupby("example").share.idxmin(), "m1_err"].abs()
_large = H[H.example.isin(["I", "II", "III"]) & (H.share == 1.0)].m1_err.abs()
print(f"  Method 1, the smaller flux of each of the {len(_small)} films: from {_small.min():.1%} to "
      f"{_small.max():.1%};\n    the larger flux of Examples I to III: from {_large.min():.1%} to "
      f"{_large.max():.1%}")
print(f"  signed, minority water: Example IV {S0['wilke_rule_err_IV_B']:+.1%}, "
      f"Example VII {S0['wilke_rule_err_VII_B']:+.1%}")
print(f"\n  dominant species with |phi - 1| < {PHI_NEAR}: Examples {', '.join(S0['_near'])}; "
      f"Method 1 is within {S0['wilke_rule_max_err_dominant_phi_near_1']:.2%} on all of them")

# %% [markdown]
# ### The cause: the flux of the other species, not the frozen composition
#
# Two ingredients separate Method 1 from the exact solution: the composition is
# frozen at the arithmetic mean, and the flux of the other species is weighed with
# $D'_i$ instead of $D_{ij}$. Each is removed on its own.
#
# - **Remove only the freezing.** The rule is evaluated at the local composition on
#   every face of the finite-volume film (`SMFilm(..., closure="rule")`). The only
#   difference from the exact film is then the off-diagonal of $[B]$.
# - **Remove only the wrong weight.** Method 2 keeps the arithmetic-mean composition
#   and restores the flux ratios. The cell checks that its coefficient, before the
#   clip, is the Stefan-Maxwell effective diffusivity given above.
#
# A third test asks whether any other film composition could rescue the rule: the
# constant $D_i$ that returns the exact minority flux through eq. (14) is compared
# with the range of $D'_i$ over the exact film. The last lines run the remedy as a
# reader would: successive substitution on the fluxes from the Method-1 pair.

# %%
CAUSE_N = 160       # cells of the local-composition film


# The three solves are cached, so a break row repeats only the one it changes.
@lru_cache(maxsize=None)
def _cause_exact(e, b):
    """Exact flux pair of one example."""
    return np.array(single(exact_solve(e, binaries=b, n_scan=300), f"closed form {e}"))


@lru_cache(maxsize=None)
def _cause_film(e, b, closure, n_z):
    """Flux pair of the finite-volume film with the given closure."""
    return SMFilm(e, n_z=n_z, binaries=b, closure=closure).solve()


@lru_cache(maxsize=None)
def _cause_end(e, b, comp, rule):
    """Method 1 with the rule frozen at one film end."""
    return np.array(single(method1(e, rule=rule, comp=comp, binaries=b)[0],
                           f"Method 1 frozen at {comp} of {e}"))


@lru_cache(maxsize=None)
def _cause_substitution(e, b, rtol):
    """Flux pair and passes of the substitution with the flux ratios kept."""
    return flux_ratio_iteration(e, binaries=b, rtol=rtol)


def cause_study(Dfix=IDENT, closure="rule", y_factor=True, rule=wilke_rule, n_z=CAUSE_N,
                sub_rtol=1e-9):
    """The tests of the cause on all eight examples, under one injected defect."""
    rows, gaps, its, sub = [], [], [], []
    for e in EXN:
        _, y1, y2, *b = unpack(e)
        b = tuple(Dfix(tuple(b)))
        D, ym = Dmat(*b), 0.5 * (y1 + y2)
        ex = _cause_exact(e, b)
        loc = _cause_film(e, b, closure, n_z)
        p = m2_pieces(ym, ex[0] / ex.sum(), D, clip=False)
        yA, yB = exact_closed(*ex, y1, *b, x=np.linspace(0.0, XLEN, 201))
        film = np.array([yA, yB, 1.0 - yA - yB])
        N_it, k = _cause_substitution(e, b, sub_rtol)
        its.append(k)
        at_end = {c_: _cause_end(e, b, c_, rule) for c_ in ("point1", "point2")}
        sub += list(N_it / ex - 1.0)
        for i, spc in enumerate("AB"):
            gaps.append(p[i] / ms_effective(ym, i, (*ex, 0.0), D, y_factor) - 1.0)
            Dloc = rule(film, i, D)
            rows.append(dict(example=e, species=spc, share=abs(ex[i]) / np.max(np.abs(ex)),
                             local_err=loc[i] / ex[i] - 1.0,
                             end1_err=at_end["point1"][i] / ex[i] - 1.0,
                             end2_err=at_end["point2"][i] / ex[i] - 1.0,
                             D_needed=ex[i] * XLEN / (C_TOT * float(film_log(ex.sum() / ex[i], y1[i], y2[i]))),
                             D_min=Dloc.min(), D_max=Dloc.max()))
    Q = pd.DataFrame(rows)
    mi = Q[Q.share < 0.5]
    edge = np.minimum((mi.D_needed / mi.D_min - 1).abs(), (mi.D_needed / mi.D_max - 1).abs())
    ends = np.abs(mi[["end1_err", "end2_err"]].values)
    return {"rule_local_composition_max_err": amax(Q.local_err),
            "rule_better_end_min_err": float(ends.min(axis=1).min()),
            "rule_better_end_max_err": float(ends.min(axis=1).max()),
            "rule_worse_end_max_err": float(ends.max(axis=1).max()),
            "rule_local_composition_median_err": amed(Q.local_err),
            "method2_stefan_maxwell_gap": amax(gaps),
            "minority_fluxes_out_of_reach": int(((mi.D_needed < mi.D_min)
                                                 | (mi.D_needed > mi.D_max)).sum()),
            "flux_ratio_substitution_max_err": amax(sub),
            "_reach_margin": float(edge.min()), "_Q": Q, "_minor": mi, "_its": max(its)}


CS = cause_study()
MIN_ENDS = CS["_minor"].merge(H[["example", "species", "m1_err"]], on=["example", "species"])
LOC = H[["example", "species", "share", "m1_err", "m2_err"]].merge(
    CS["_Q"][["example", "species", "local_err"]], on=["example", "species"])
print(LOC.rename(columns={"m1_err": "rule, mean comp.", "local_err": "rule, local comp.",
                          "m2_err": "flux ratios kept, mean comp."})[
    ["example", "species", "share", "rule, mean comp.", "rule, local comp.",
     "flux ratios kept, mean comp."]].to_string(
    index=False, float_format=lambda v: f"{v:+.4f}"))
print(f"\n  rule at the mean composition        : max {S0['wilke_rule_max_err_vs_exact']:.1%}, "
      f"median {S0['wilke_rule_median_err_vs_exact']:.1%}")
print(f"  rule at the LOCAL composition       : max {CS['rule_local_composition_max_err']:.1%}, "
      f"median {CS['rule_local_composition_median_err']:.1%}")
print(f"  flux ratios kept, mean composition  : max {S0['method2_max_err_vs_exact']:.1%}, "
      f"median {S0['method2_median_err_vs_exact']:.2%}")
print("  Method 2's coefficient before the clip against the Stefan-Maxwell effective "
      f"diffusivity:\n    relative gap below 1e-12 (here {CS['method2_stefan_maxwell_gap']:.1e})")
print("\n  Wilke's rule frozen at the mean composition and at either film end, minority "
      "fluxes, error against the exact flux:")
for q in MIN_ENDS.itertuples():
    print(f"    {q.example + '-' + q.species:>7}: mean {q.m1_err:+8.1%}   end 1 {q.end1_err:+8.1%}   "
          f"end 2 {q.end2_err:+8.1%}")
print(f"  at the better end the error is {CS['rule_better_end_min_err']:.1%} to "
      f"{CS['rule_better_end_max_err']:.1%}; at the worse end it reaches "
      f"{CS['rule_worse_end_max_err']:.1%}.")
print(f"\n  the constant D_i that returns the exact minority flux, against the range of D'_i "
      "in the film:")
for q in CS["_minor"].itertuples():
    print(f"    {q.example + '-' + q.species:>7}: needs {q.D_needed:.3f}, "
          f"range {q.D_min:.3f} to {q.D_max:.3f} cm2/s")
print(f"  outside the range for {CS['minority_fluxes_out_of_reach']} of {len(CS['_minor'])}: there no "
      "composition in the film makes the rule right.")
print(f"\n  successive substitution with the flux ratios kept, from the Method-1 fluxes: "
      f"converged for all {len(EXN)} examples\n    in at most {CS['_its']} passes, largest error "
      f"{CS['flux_ratio_substitution_max_err']:.1%}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
ax = axes[0]
for lab, col, c, mk in (("Wilke's rule, mean comp.", "m1_err", "C0", "o"),
                        ("Method 2: flux ratios kept, mean comp.", "m2_err", "C2", "s"),
                        ("arithmetic-mean null", "null_err", "C3", "^")):
    ax.loglog(np.maximum(H.share, 3e-3), 100 * H[col].abs().clip(lower=1e-5),
              mk, ms=6, color=c, label=lab, alpha=0.85)
ax.loglog(np.maximum(LOC.share, 3e-3), 100 * LOC.local_err.abs(), "x", ms=6, color="k",
          label="Wilke's rule, local comp.")
ax.axhline(100 * S0["_own"][3], color="0.5", ls=":", lw=1)
ax.annotate("the paper's claimed ceiling for Method 2", xy=(3.2e-3, 12),
            fontsize=7.5, color="0.35")
ax.set_xlabel("flux share of the species,  $|N_i|\\,/\\,\\max(|N_A|,|N_B|)$")
ax.set_ylabel("| error against the exact solution |  [%]")
ax.set_ylim(3e-4, 1e3)
ax.set_title("Wilke's rule fails on the minority flux, frozen or local")
ax.legend(fontsize=8, loc="lower left")
ax.text(0.03, 0.965, "values below 1e-3 % are drawn at 1e-3 %",
        transform=ax.transAxes, fontsize=6.5, color="0.45", va="top")

ax = axes[1]
ax.axhline(0, color="0.6", lw=1)
ax.axvline(1.0, color="0.5", ls=":", lw=1)
for lab, col, c, mk in (("Method 1 (Wilke's rule)", "m1_err", "C0", "o"),
                        ("Method 2 (flux ratios kept)", "m2_err", "C2", "s")):
    ax.plot(H.phi, 100 * H[col], mk, ms=6, color=c, label=lab, alpha=0.9)
for r in H.itertuples():                      # markers only: the points are not a curve
    if abs(r.m1_err) > 0.2:
        ax.annotate(f"{r.example}-{r.species}", (r.phi, 100 * r.m1_err),
                    textcoords="offset points", xytext=(6, -2), fontsize=7,
                    color="C0")
ax.set_xscale("symlog", linthresh=1.0)
ax.set_xlabel("$\\phi_i = N_i/N_t$   (symlog, linear within $|\\phi|<1$)")
ax.set_ylabel("signed error [%]")
ax.set_title("Signed error against the flux ratio")
ax.set_ylim(-55, 100)
ax.annotate("$\\phi_i = 1$: species $i$ carries\nthe whole net flux", xy=(1.3, 60),
            fontsize=7.5, color="0.35")
ax.legend(fontsize=8, loc="upper left")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### The paper's own accuracy claim for Method 2
#
# Journal p. 100, quoted exactly as printed: *"Comparison with results of Method 3
# indicates satisfactory agreement in all examples with a maximum **derivation**
# [sic] of less than 10%."* The word is crisp at native resolution: it is the
# author's or the compositor's slip for *deviation*, and like every other printed
# defect on this page it is reported rather than repaired. That is a checkable
# statement, and it has two readings: against Wilke's own Method-3 column, or
# against the true exact solution.

# %%
own, own_at, alts, cl = S0["_own"]
ex_row = H.loc[H.m2_err.abs().idxmax()]
print(f"  claim, journal p. 100 : maximum deviation of Method 2 from Method 3 "
      f"< {pis[('method2_max_deviation_claim', '-', '2')]} %\n")
print(f"  on WILKE'S OWN two printed columns : max {own:.2%} (at {own_at})   -> claim "
      f"{'HOLDS' if S0['method2_claim_holds_on_printed'] else 'FAILS'}")
print(f"  against the EXACT solution         : max {S0['method2_max_err_vs_exact']:.2%} "
      f"(at {ex_row.example}-{ex_row.species})   -> claim "
      f"{'HOLDS' if S0['method2_claim_holds_vs_exact'] else 'FAILS'}")
print(f"  both entries at issue are minority fluxes (share {ex_row.share:.4f} for "
      f"{ex_row.example}-{ex_row.species})")
print(f"\n  The two Method-3 N_B cells with alternative readings in the CSV's read_note "
      f"({', '.join(f'{k} -> {v}' for k, v in ALT.items())}) move the first number:")
for e, (v, at) in alts.items():
    print(f"    Example {e} at its alternative reading : max {v:.2%} at {at}")
print(f"  The claim holds on every reading: "
      f"{'yes' if S0['method2_claim_holds_every_reading'] else 'no'}, with a smallest "
      f"margin of {100 * cl * S0['_m_holds_every']:.2f} points. The transcribed readings "
      "are what the page reports.")

# %% [markdown]
# ### Example IV and Figure 3, recomputed rather than traced
#
# For Example IV the paper obtains the CO₂ profile from eq. (2), plots $D'_{H_2O}$
# from eq. (6) along it, and evaluates
# $D''_{H_2O} = (x_2-x_1)\big/\!\int \mathrm{d}x/D'_{H_2O}$ **graphically**,
# "found to be 2.15 sq.cm./sec. compared with 2.22 sq.cm./sec. calculated by
# Equation (25)". Both numbers follow from the paper's own equations; no pixel is
# read from the figure.

# %%
_, y1_IV, y2_IV, DAB4, DAC4, DBC4 = unpack("IV")
DpB = S0["_DpB"]
EX = S0["_EX"]
H4 = float(H[(H.example == "IV") & (H.species == "B")].m1_err.iloc[0])
print(f"  D''_H2O from eq. (25), arithmetic-mean composition : "
      f"{S0['eq25_DppB_exampleIV']:.4f} (printed {pis[('D_pp_H2O_eq25', 'IV', '1')]}): "
      f"{S0['eq25_DppB_exampleIV_reldev']:.3%}, {S0['eq25_DppB_exampleIV_half_units']:.2f} half-units")
print(f"  D''_H2O from the path integral (harmonic average)  : "
      f"{S0['path_average_DppB_exampleIV']:.4f} (printed {pis[('D_pp_H2O_graphical', 'IV', '-')]}): "
      f"{S0['path_average_DppB_exampleIV_reldev']:.3%}, "
      f"{S0['path_average_DppB_exampleIV_half_units']:.2f} half-units (a graphical evaluation)")
print(f"  the paper calls the gap 'small': it is "
      f"{S0['eq25_DppB_exampleIV'] / S0['path_average_DppB_exampleIV'] - 1:+.2%}, while the "
      f"Method-1 error on Example IV's water flux is {H4:+.1%}, the paper's own conclusion "
      "that 'this small difference in D\" could not account for the large error' and that "
      "'the method\n  as thus far developed does not completely account for the effects of "
      "simultaneous diffusion\n  of various components'.")
print(f"\n  D'_H2O at the two film faces: {DpB(0.0):.4f} and {DpB(XLEN):.4f} cm2/s "
      f"(= D_BC = {DBC4:.4f} at the face where CO2 has vanished)")

xs = np.linspace(0, XLEN, 400)
fig, ax = plt.subplots(figsize=(7.0, 4.2))
ax.plot(xs, [float(np.ravel(exact_closed(*EX["IV"], y1_IV, DAB4, DAC4, DBC4, x=x)[0])[0]) * P_MM
             for x in xs], color="C0", label="$p_{CO_2}$  [mm Hg]  (left)")
ax.set_xlabel("$x$  [cm]"); ax.set_ylabel("$p_{CO_2}$  [mm Hg]")
ax2 = ax.twinx(); ax2.grid(False)
ax2.plot(xs, [DpB(x) for x in xs], color="C1", label="$D'_{H_2O}$  (right)")
ax2.axhline(S0["eq25_DppB_exampleIV"], color="C3", ls="--", lw=1.2,
            label=f"eq. (25): {S0['eq25_DppB_exampleIV']:.3f}")
ax2.axhline(S0["path_average_DppB_exampleIV"], color="C2", ls=":", lw=1.6,
            label=f"path average: {S0['path_average_DppB_exampleIV']:.3f}")
ax2.set_ylabel("$D'_{H_2O}$  [sq.cm./sec.]"); ax2.set_ylim(1.6, 4.0)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
ax.set_title("Example IV, recomputed from eqs. (2) and (6); Fig. 3 is not digitised")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## Validation
#
# ### V1: the three exact routes, and the grid order
#
# The closed form and the matrix exponential are two integrations of the same
# $2\times2$ system, each root-found on its own; their gap is bounded by the root
# tolerance. The pymrm solve is a discretisation of it: its order is read from
# successive differences of a nested cell ladder (`pymrm.checks.observed_orders`),
# never against the exact value, with the round-off companion beside it, and the
# Richardson limit of the ladder is then compared with the closed form.
#
# The ladder's round-off floor is the flux non-uniformity $\max|N/\bar N - 1|$ at
# the finest grid: at steady state $\nabla\cdot N = 0$ makes $N$ the same on every
# face, so its spread is the solve's residual re-expressed. Examples II and III
# carry the smallest fluxes in the table, their exact profiles are close to
# linear, and their grid error sits at that floor; they are kept out of the order
# study and bounded on their own.

# %%
LADDER = (40, 80, 160, 320)
NEAR_LINEAR = ("II", "III")


def route_gap(Dfix_expm=IDENT):
    """Largest relative flux gap between the closed-form and matrix-exponential
    routes, each root-found on its own (Dfix_expm: a defect in the second only)."""
    gap = 0.0
    for e in EXN:
        a = np.array(single(exact_solve(e), f"closed form {e}"))
        b = np.array(single(exact_solve(e, route=exact_expm,
                                        binaries=Dfix_expm(tuple(unpack(e)[3:]))),
                            f"matrix exponential {e}"))
        gap = max(gap, float(np.max(np.abs(b / a - 1))))
    return gap


def film_study(near_linear=NEAR_LINEAR, face="mean", nu=0, ladder=LADDER):
    """The pymrm film on a nested ladder for all eight examples, against the
    closed form; orders from successive differences."""
    rows, orders, ext, over = [], [], [], []
    err_fin, near_err = {}, []
    for e in EXN:
        ex = np.array(EX[e])
        vals = {}
        for n in ladder:
            f = SMFilm(e, n_z=n, face=face, nu=nu)
            vals[n] = f.solve() / ex
            rows.append(dict(example=e, n_z=n, err=float(np.max(np.abs(vals[n] - 1))),
                             spread=f.flux_spread, newton_its=f.its))
        err_fin[e] = rows[-1]["err"]
        if e in near_linear:
            near_err.append(err_fin[e])
            continue
        st = observed_orders(lambda n: vals[n], ladder)
        orders += list(np.ravel(st["orders"]))
        ext.append(float(np.max(np.abs(st["extrapolated"] - 1))))
        over.append(float(np.min(np.abs(vals[ladder[-1]] - vals[ladder[-2]])))
                    / rows[-1]["spread"])
    G = pd.DataFrame(rows)
    return {"pymrm_vs_closed_form_reldiff_n320": max(err_fin.values()),
            "pymrm_grid_order_min": float(np.min(orders)),
            "pymrm_grid_order_max": float(np.max(orders)),
            "pymrm_extrapolated_vs_exact": max(ext),
            "pymrm_ladder_over_roundoff": min(over),
            "pymrm_flux_uniformity": float(G.spread.max()),
            "pymrm_err_near_linear_examples": max(near_err) if near_err else np.nan,
            "_G": G}


ROUTE = route_gap()
print(f"V1a  closed form vs matrix exponential, each root-found on its own: largest "
      f"relative flux gap below 1e-10 (here {ROUTE:.1e})")
FS = film_study()
print("\nV1b  pymrm finite volume against the closed form, nested ladder\n")
print(FS["_G"].to_string(index=False, formatters={
    "err": lambda v: f"{v:.3e}", "spread": lambda v: f"(here {v:.1e})"}))
print(f"\n     observed orders (successive differences, examples other than "
      f"{', '.join(NEAR_LINEAR)}): {FS['pymrm_grid_order_min']:.4f} to "
      f"{FS['pymrm_grid_order_max']:.4f}")
print(f"     finest successive difference over the flux non-uniformity, smallest: "
      f"above 1e3 (here {FS['pymrm_ladder_over_roundoff']:.1e})")
print(f"     Richardson limit of the ladder against the closed form: "
      f"{FS['pymrm_extrapolated_vs_exact']:.1e}")
print(f"     largest relative flux error at n_z = {LADDER[-1]}: "
      f"{FS['pymrm_vs_closed_form_reldiff_n320']:.3e}")
print(f"     Examples {', '.join(NEAR_LINEAR)}: error at n_z = {LADDER[-1]} "
      f"below 1e-9 (here {FS['pymrm_err_near_linear_examples']:.1e}), at the round-off floor")

# %% [markdown]
# ### V2: Wilke's own eq. (23) as a constraint on the printed table
#
# Eq. (23) is an exact integral of the equations Method 3 solves, so every printed
# Method-3 pair must satisfy it. This is a check on the **reading**, not on the
# page's computation, and it is the constraint that decides the ambiguous glyphs.
# `round_bound` propagates half a unit in the last printed digit of $N_A$ and
# $N_B$; `full_bound` adds the same for the two printed $p_C$, which enter through
# $\ln(p_{C_2}/p_{C_1})$. Check 1 is the argument that the printed pressures are
# not rounded (every sum is exact), so `round_bound` is the one the page uses and
# `full_bound` is carried beside it.

# %%
E23 = S0["_E23"]
print(E23[["example", "m3_set", "NA", "NB", "resid", "round_bound", "full_bound"]].to_string(
    index=False, formatters={"resid": lambda v: f"{v:+.4%}", "round_bound": lambda v: f"{v:8.4%}",
                             "full_bound": lambda v: f"{v:8.4%}"},
    float_format=lambda v: f"{v:9.4f}"))
print(f"\n  {S0['eq23_pairs_inside_round_bound']} of {len(E23)} pairs sit inside round_bound and "
      f"{S0['eq23_pairs_inside_full_bound']} of {len(E23)} inside full_bound.")
print(f"  {S0['eq23_pairs_inside_1pct']} of {len(E23)} sit inside {GROSS:.0%}, the worst of those "
      f"{S0['eq23_max_resid_consistent_rows']:.2%}: Wilke solved eqs. (23) and (24) by hand, so a\n"
      "  few tenths of a percent of solution error is expected and is not a reading error.")
for r in E23[E23.resid.abs() > GROSS].itertuples():
    print(f"  Example {r.example} set {r.m3_set} misses GROSSLY: {r.resid:+.1%} against a "
          f"{r.round_bound:.2%} rounding bound ({r.full_bound:.2%} with the pressures rounded too)")
r3 = E23[E23.example == "III"].iloc[0]
print(f"  Example III's p_C moves by {abs(BASE.loc['III', 'p2_C'] - BASE.loc['III', 'p1_C']):.3f} mm "
      f"out of {P_MM:.0f}, the most ill-conditioned row, but its miss is outside even full_bound by "
      f"a factor {abs(r3.resid) / r3.full_bound:.1f}. Holding N_A needs N_B = "
      f"{(r3.rhs - r3.NA / SCALE / r3.DAC) * r3.DBC * SCALE:+.4f}, holding N_B needs N_A = "
      f"{(r3.rhs - r3.NB / SCALE / r3.DBC) * r3.DAC * SCALE:+.4f}; the exact solution "
      f"({EX['III'][0]*SCALE:+.4f}, {EX['III'][1]*SCALE:+.4f}) sits between. Stored as read.")
print(f"  The last digit of its N_A is ambiguous on the scan. Read as {III_NA_ALT} the pair misses by "
      f"{S0['eq23_exIII_resid_alt_reading']:+.1%}. Over both\n  readings, the best change of one "
      f"digit in N_A or N_B leaves {S0['eq23_exIII_best_one_digit_resid']:.2%}, still outside "
      "round_bound\n  but inside the 1 % that the other pairs meet: a single misprint is possible, not shown.")

_, y1I, y2I, DABI, DACI, DBCI = unpack("I")
rI = E23[(E23.example == "I") & (E23.m3_set == 3)].iloc[0]
print(f"\n  Example I set 3, printed ({rI.NA}, {rI.NB}): holding N_A, eq. (23) requires "
      f"N_B = {S0['eq23_exI_set3_NB_required']:+.4f}; holding N_B it requires "
      f"N_A = {S0['eq23_exI_set3_NA_required']:+.4f}.")
print(f"    Over all changes of one digit, the best for N_B gives N_B = "
      f"{S0['eq23_exI_set3_best_NB_digit_value']:+.2f} with a miss of "
      f"{S0['eq23_exI_set3_best_NB_digit_resid']:.2%} (round_bound {rI.round_bound:.2%}); the best "
      f"for N_A leaves {S0['eq23_exI_set3_best_NA_digit_resid']:.2%}. The paper "
      "does not settle which value was meant, and no repair is adopted.")
print(f"\n  Do the printed sets solve the boundary-value problem?  y_A at x_2 should be "
      f"{y2I[0]:.6f}:")
for r in E23[E23.example == "I"].itertuples():
    yAx = float(np.ravel(exact_expm(r.NA / SCALE, r.NB / SCALE, y1I, DABI, DACI, DBCI)[0])[0])
    print(f"    set {r.m3_set} ({r.NA:+.2f}, {r.NB:+.2f}): y_A(x_2) = {yAx:+.6f}, "
          f"miss {yAx - y2I[0]:+.6f}")          # expm route: finite at N_t = 0
rhsI = C_TOT / XLEN * np.log(y2I[2] / y1I[2])
print(f"    exact solution found here : ({EX['I'][0]*SCALE:.4f}, {EX['I'][1]*SCALE:.4f})")
print(f"    the equimolal root of eq. (23) alone, N_A = -N_B = "
      f"{rhsI / (1/DACI - 1/DBCI) * SCALE:.4f} in closed form. The paper says so itself:\n"
      "    'Selection of N_A = -N_B always satisfies Equations (23) and (24) so that the "
      "equimolal\n    roots have no unique significance.'")

# %% [markdown]
# ### V3: Taylor and Krishna's worked example, in the regime where the rule is exact
#
# Example 8.5.1 of Taylor and Krishna (1993), printed pages 201 to 203: ethyl
# propionate (1) evaporating into air (2) and hydrogen (3), $N_2 = N_3 = 0$. This
# is the case Wilke's rule was derived for, and the case the paper's own Comment
# section says is the only one with experimental support. The exact flux solves
# $1 - y_{2,0}e^{N\ell/(cD_{12})} - y_{3,0}e^{N\ell/(cD_{13})} = y_{1,\delta}$,
# whose left side falls monotonically in $N$, so it has exactly one root on the
# whole line; the scan confirms it.

# %%
RG_SI, TK_K = 8.3143, 273.15 + tk["temperature"]
Pp = tk["pressure"] * 1e3
ell = tk["film_thickness"] * 1e-3
D12, D13 = tk["D_12"] * 1e-6, tk["D_13"] * 1e-6
y0 = np.array([tk["y_1_bulk"], tk["y_2_bulk"], tk["y_3_bulk"]])
yd = np.array([tk["y_1_interface"], tk["y_2_interface"], tk["y_3_interface"]])
TK_KEYS = ["c_t", "A_11", "Phi", "Xi", "N_1"]
TK_SWEEP = (yd[0], 0.2, 0.4, 0.6, 0.8)        # interface y_1: the printed one, then wider


def tk_study(Rg_=RG_SI, T_=TK_K, ell_=ell, D_override=IDENT):
    """T&K's five printed intermediates, and the frozen-composition error against
    the exact stagnant solution, under one misread input."""
    d12, d13 = D_override((D12, D13))
    ct_ = Pp / (Rg_ * T_)
    A11_ = 0.5 * (y0[1] + yd[1]) / d12 + 0.5 * (y0[2] + yd[2]) / d13
    Phi_ = np.log((1 - yd[0]) / (1 - y0[0]))
    Xi_ = 0.5 * Phi_ * (np.exp(Phi_) + 1) / (np.exp(Phi_) - 1)
    N1_ = ct_ * Xi_ * (y0[0] - yd[0]) / (A11_ * ell_)
    ch = dict(zip(TK_KEYS, (ct_, A11_, Phi_, Xi_, N1_)))
    dev = [abs(ch[k] / tk[k] - 1.0) for k in TK_KEYS]
    hu = np.array([half_units(ch[k], tk[k], tks[k]) for k in TK_KEYS])

    def exact_N(y1x):
        f = lambda N: (1 - y0[1] * np.exp(N * ell_ / (ct_ * d12))  # noqa: E731
                       - y0[2] * np.exp(N * ell_ / (ct_ * d13)) - y1x)
        return single(roots_both_signs(f, 1e-9, 50.0, n_scan=400), f"T&K y_1 = {y1x}")

    sweep = []
    for y1x in TK_SWEEP:
        Ne = exact_N(y1x)
        y2x, y3x = y0[1] * np.exp(Ne * ell_ / (ct_ * d12)), y0[2] * np.exp(Ne * ell_ / (ct_ * d13))
        A = 0.5 * (y0[1] + y2x) / d12 + 0.5 * (y0[2] + y3x) / d13
        Nw = ct_ * ((1 - 0.5 * (y0[0] + y1x)) / A) / ell_ * np.log((1 - y1x) / (1 - y0[0]))
        sweep.append(dict(y1_interface=y1x, exact=Ne, wilke=Nw, err=Nw / Ne - 1))
    S = pd.DataFrame(sweep)
    # Wilke's eq. (14) with phi_1 = 1 and D_1 = (1 - y_1)/A_11 at the mean composition
    N1w = ct_ * ((1 - 0.5 * (y0[0] + yd[0])) / A11_) / ell_ * Phi_
    return {"taylor_krishna_851_max_reldev": float(np.max(dev)),
            "tk_within_print": int(np.sum(hu <= 1.0)),
            "tk_wilke_identity_gap": abs(N1w / N1_ - 1),
            "tk_frozen_composition_err": float(S.err.iloc[0]),
            "stagnant_frozen_composition_worst_err": float(S.err.abs().max()),
            "_margin": float(np.min(np.abs(hu - 1.0))), "_ch": ch, "_dev": dev, "_hu": hu,
            "_S": S}


TKR = tk_study()
print(f"{'quantity':>8}{'printed':>12}{'recomputed':>14}{'rel dev':>11}{'half-units':>12}")
for k, d, h in zip(TK_KEYS, TKR["_dev"], TKR["_hu"]):
    print(f"{k:>8}{tks[k]:>12}{TKR['_ch'][k]:14.7g}{d:11.3%}{h:12.2f}")
print(f"\n  {TKR['tk_within_print']} of {len(TK_KEYS)} round to the printed value; max relative "
      f"deviation {TKR['taylor_krishna_851_max_reldev']:.1e}")
print(f"\n  IDENTITY, not agreement: Xi (y_10 - y_1d) = (Phi/2)(2 - y_10 - y_1d) = (1 - y_1,mean) Phi,"
      "\n  so T&K's flux formula and Wilke's eq. (14) with phi_1 = 1 are the SAME expression in this"
      f"\n  limit: they agree to round-off (here {TKR['tk_wilke_identity_gap']:.1e}), which proves nothing"
      " about the physics.")
print("\n  The live number: the frozen-composition flux against the exact stagnant solution,"
      "\n  at the printed interface and with the driving force widened (every N_j still zero):")
print(TKR["_S"].to_string(index=False, formatters={"err": lambda v: f"{v:+.3%}"},
                          float_format=lambda v: f"{v:10.5f}"))
print(f"\n  So 'exact for stagnant gases' is a statement about the POINTWISE coefficient,"
      f" eq. (6.1.14).\n  The flux still needs an integration, and freezing the rule at one"
      f" composition costs\n  {abs(TKR['tk_frozen_composition_err']):.3%} at the printed interface and "
      f"{TKR['stagnant_frozen_composition_worst_err']:.1%} at the widest driving force.")

# %% [markdown]
# ### A film where the safe condition is not enough
#
# A species that carries nearly all of the net flux, under a small driving force,
# is not yet safe. The film below uses Example I's diffusivities and a second
# end composition close to the first, so that the driving force of A is small and
# A carries nearly all of the net flux, while B carries a little. The exact
# solution and Method 1 are computed as for the eight examples.

# %%
REUSE_Y1 = (0.350, 0.300, 0.350)   # end compositions of the film (A, B, C)
REUSE_Y2 = (0.303, 0.333, 0.364)


def reuse_film(rule=wilke_rule, Dfix=IDENT, y2=REUSE_Y2, c=C_TOT, x=XLEN):
    """Exact fluxes and Method 1 on Example I's binaries between REUSE_Y1 and y2."""
    row = BASE.loc["I"].copy()
    for k, n in enumerate("ABC"):
        row[f"p1_{n}"], row[f"p2_{n}"] = REUSE_Y1[k] * P_MM, y2[k] * P_MM
    tbl = BASE.copy()
    tbl.loc["film"] = row
    set_table(tbl)
    try:
        _, _, _, *b = unpack("film")
        b = tuple(Dfix(tuple(b)))
        ex = np.array(single(exact_solve("film", binaries=b, c=c, x=x), "reuse film, exact"))
        m1 = np.array(single(method1("film", rule=rule, binaries=b, c=c, x=x)[0], "reuse film, Method 1"))
    finally:
        set_table(BASE)
    return {"reuse_film_NA_err": float(m1[0] / ex[0] - 1.0),
            "reuse_film_NB_method1_over_exact": float(m1[1] / ex[1]),
            "reuse_film_NB_share_exact": float(ex[1] / ex[0]),
            "_ex": ex, "_m1": m1, "_phi_A": float(ex[0] / ex.sum()),
            "_dy_A": abs(REUSE_Y1[0] - y2[0])}


def cheap_fix(y1, y2):
    """Exact fluxes, Method 1 and the flux-ratio substitution on Example I's binaries between y1 and y2.

    Returns (exact pair, substitution pair or None, the reason it stopped or None, Method-1 pair)."""
    row = BASE.loc["I"].copy()
    for k, n in enumerate("ABC"):
        row[f"p1_{n}"], row[f"p2_{n}"] = y1[k] * P_MM, y2[k] * P_MM
    tbl = BASE.copy()
    tbl.loc["film"] = row
    set_table(tbl)
    try:
        ex = np.array(single(exact_solve("film"), "cheap-fix film, exact"))
        m1 = np.array(single(method1("film")[0], "cheap-fix film, Method 1"))
        try:
            return ex, np.array(flux_ratio_iteration("film")[0]), None, m1
        except RuntimeError as exc:
            return ex, None, str(exc), m1
    finally:
        set_table(BASE)


CHEAP_STOP_Y = ((0.77, 0.12, 0.11), (0.19, 0.08, 0.73))   # end compositions outside Table 1
CHEAP_BIG_Y = ((0.13, 0.62, 0.25), (0.46, 0.21, 0.33))
CHEAP_STOP, CHEAP_BIG = cheap_fix(*CHEAP_STOP_Y), cheap_fix(*CHEAP_BIG_Y)
# two dilute gases against each other in much C, and a film where flux share and dilution do not help
DILUTE_ERR = {}
for _y in (0.01, 0.03):
    _f = cheap_fix((_y, 0.0, 1.0 - _y), (0.0, _y, 1.0 - _y))
    DILUTE_ERR[_y] = float(np.max(np.abs(_f[3] / _f[0] - 1.0)))
SHARE_Y = ((0.59, 0.0, 0.41), (0.63, 0.01, 0.36))
_f = cheap_fix(*SHARE_Y)
SHARE_PHI, SHARE_ERR = float(_f[0][0] / _f[0].sum()), float(_f[3][0] / _f[0][0] - 1.0)
RF = reuse_film()
print(f"flux-ratio substitution, film {CHEAP_STOP_Y[0]} to {CHEAP_STOP_Y[1]}: "
      f"{CHEAP_STOP[2] or 'converged'}")
print(f"flux-ratio substitution, film {CHEAP_BIG_Y[0]} to {CHEAP_BIG_Y[1]}: largest flux error "
      f"{np.max(np.abs(CHEAP_BIG[1] / CHEAP_BIG[0] - 1.0)):.1%} against the exact pair")
print(f"film: y = {REUSE_Y1} to {REUSE_Y2}; driving force of A {RF['_dy_A']:.3f}, "
      f"phi_A = {RF['_phi_A']:.3f}")
print(f"  exact      N_A, N_B = {RF['_ex'][0]*SCALE:+.4f}, {RF['_ex'][1]*SCALE:+.4f}  (x 1e-5); "
      f"N_B is {RF['reuse_film_NB_share_exact']:.1%} of N_A")
print(f"  Method 1   N_A, N_B = {RF['_m1'][0]*SCALE:+.4f}, {RF['_m1'][1]*SCALE:+.4f}  (x 1e-5): "
      f"N_A {RF['reuse_film_NA_err']:+.1%} off, N_B {RF['reuse_film_NB_method1_over_exact']:+.2f} "
      "times the exact value")

# %% [markdown]
# ### Claims
#
# Every number the page states, with how it is checked. Root-found and closed-form
# results are held to `FIXED`; the finite-volume result to `SOLV`. Counts over a
# set are exact claims with their margin to the threshold that decided them.
# Residuals, two-route gaps and orders are bounds with their basis.

# %%
FIXED, SOLV = 1e-6, 1e-4
# A half-unit margin of 1e-4 is about 1e-7 of a three-figure entry, far above the
# root finder's 1e-14: a count closer to its threshold than that is decided by noise.
MARGINS = {   # count or verdict -> (margin to its threshold, smallest margin allowed)
    "table1_m1_cells_within_print": (S0["_m1_margin"], 1e-4),
    "table1_m2_cells_within_print": (S0["_m2_margin"], 1e-4),
    "table1_m3_cells_within_print": (S0["_m3_margin"], 1e-4),
    "pf_paragraph_within_print": (S0["_para_margin"], 1e-4),
    "examples_dominant_phi_near_1": (S0["_near_margin"], 0.05),
    "method2_claim_holds_on_printed": (S0["_m_holds_printed"], 1e-3),
    "method2_claim_holds_every_reading": (S0["_m_holds_every"], 1e-3),
    "method2_claim_holds_vs_exact": (S0["_m_holds_exact"], 1e-3),
    "arithmetic_null_worse_fluxes": (S0["_null_margin"], 0.01),
    "eq23_pairs_inside_1pct": (S0["_e23_1pct_margin"], 0.01),
    "eq23_pairs_inside_round_bound": (S0["_e23_round_margin"], 0.01),
    "eq23_pairs_inside_full_bound": (S0["_e23_full_margin"], 0.01),
}
NOTES = {
    "examples_with_one_root_each_method": "find_roots scans of both signs; one root expected per problem",
    "pair_consistent": "check 2: every gas pair carries one diffusivity in all rows",
    "method1_sign_defect_rows": "rows whose printed Method-1 N_B sign contradicts Method 1",
    "table1_method3_worst_cell": "example-species of the largest Method-3 miss",
    "arithmetic_null_worse_fluxes": "fluxes on which the arithmetic mean errs more than Wilke's rule",
    "examples_dominant_phi_near_1": f"examples whose dominant species has |phi - 1| < {PHI_NEAR}",
}
for k, v in S0.items():
    if k.startswith("_"):
        continue
    if k == "pp_sum_resid":
        claims.bound(k, v, max=1e-9, basis="chosen",
                     note="check 1; a mis-read digit of a three-decimal pressure leaves at least 1e-3 mm")
    elif isinstance(v, (bool, str, int, np.integer)) and not isinstance(v, float):
        m = MARGINS.get(k)
        claims.exact(k, v, margin=None if m is None else m[0],
                     min_margin=None if m is None else m[1], note=NOTES.get(k))
    else:
        claims.value(k, v, rtol=FIXED)
claims.exact("eq22_bracket_that_gives_eq23", EQ22,
             note="symbolic: readings of eq. (22)'s first bracket for which (21) + (22) give eq. (23)")
for k in ("rule_local_composition_max_err", "rule_local_composition_median_err"):
    claims.value(k, CS[k], rtol=SOLV, note=f"Wilke's rule at the local composition, {CAUSE_N}-cell film")
claims.bound("method2_stefan_maxwell_gap", CS["method2_stefan_maxwell_gap"], max=1e-12, basis="identity",
             note="eq. (26) before the clip against the Stefan-Maxwell effective diffusivity, 16 cells")
claims.exact("minority_fluxes_out_of_reach", CS["minority_fluxes_out_of_reach"],
             margin=CS["_reach_margin"], min_margin=0.01,
             note="minority fluxes whose exact value needs a D_i outside the range of D'_i in the film")
claims.value("flux_ratio_substitution_max_err", CS["flux_ratio_substitution_max_err"], rtol=FIXED)
claims.value("sample_calc_max_reldev", SC["sample_calc_max_reldev"], rtol=FIXED)
claims.exact("sample_calc_within_print", SC["sample_calc_within_print"],
             margin=SC["_margin"], min_margin=1e-4, note="printed steps within half a unit of their last digit")
claims.value("taylor_krishna_851_max_reldev", TKR["taylor_krishna_851_max_reldev"], rtol=FIXED)
claims.exact("tk_within_print", TKR["tk_within_print"], margin=TKR["_margin"], min_margin=1e-4,
             note="T&K intermediates within half a unit of their last digit")
claims.bound("tk_wilke_identity_gap", TKR["tk_wilke_identity_gap"], max=1e-12, basis="identity",
             structural=True, note="Xi (y_10 - y_1d) = (1 - y_1,mean) Phi: the same expression; no row can move it")
claims.value("tk_frozen_composition_err", TKR["tk_frozen_composition_err"], rtol=FIXED)
claims.value("stagnant_frozen_composition_worst_err", TKR["stagnant_frozen_composition_worst_err"],
             rtol=FIXED)
claims.bound("exact_two_routes_reldiff", ROUTE, max=1e-10, basis="tolerance",
             note="two integrations of one system, each root refined to 1e-14 in Table-1 units")
claims.value("pymrm_vs_closed_form_reldiff_n320", FS["pymrm_vs_closed_form_reldiff_n320"], rtol=SOLV)
claims.bound("pymrm_grid_order_min", FS["pymrm_grid_order_min"], min=1.99, basis="theory",
             note="second-order cells; successive differences of the nested ladder")
claims.bound("pymrm_grid_order_max", FS["pymrm_grid_order_max"], max=2.02, basis="theory",
             note="second-order cells; successive differences of the nested ladder")
claims.bound("pymrm_extrapolated_vs_exact", FS["pymrm_extrapolated_vs_exact"], max=1e-7, basis="theory",
             note="Richardson limit of a second-order ladder against the closed form; next-order terms")
claims.bound("pymrm_ladder_over_roundoff", FS["pymrm_ladder_over_roundoff"], min=1e3, basis="theory",
             note="finest successive difference over the flux non-uniformity of the finest solve")
claims.bound("pymrm_flux_uniformity", FS["pymrm_flux_uniformity"], max=1e-9, basis="tolerance",
             note="div N = 0 makes N uniform; the spread is the Newton solve's residual")
claims.bound("pymrm_err_near_linear_examples", FS["pymrm_err_near_linear_examples"], max=1e-9,
             basis="theory", note="Examples II and III: near-linear exact profiles, grid error at the round-off floor")
for k in ("rule_better_end_min_err", "rule_better_end_max_err", "rule_worse_end_max_err"):
    claims.value(k, CS[k], rtol=FIXED, note="Wilke's rule frozen at a film end, minority fluxes of the cause cell")
for k in ("reuse_film_NA_err", "reuse_film_NB_method1_over_exact", "reuse_film_NB_share_exact"):
    claims.value(k, RF[k], rtol=FIXED, note="Example I's binaries, end compositions of the film cell above")
print(f"{len(claims.metrics)} claims registered")

# %% [markdown]
# ### The defect-injection table
#
# Every claim above needs a row that fails its own check. The Table-1 claims come
# from `study()`: each row injects one defect through a call argument (the mixture
# rule, the composition it is frozen at, the Method-2 clip, a binary diffusivity,
# the gas constant, the film thickness, the scan range) or hands it a table or
# printed intermediate with one cell misread, and reruns the whole study, so
# every claim the defect reaches is tested. A study that cannot be completed
# under a defect records `nan` for its claims, which fails them. The two printed
# chains, the symbolic test, the two exact routes and the pymrm film get rows of
# their own.

# %%
BREAK, DEFINED = [], []


def brk(row, values):
    """Record one row: every claim in ``values`` against its own check."""
    DEFINED.append(row)
    for name, v in values.items():
        if name in claims.metrics:
            BREAK.append((row, name, claims.breaks(row, name, v)))


def run_row(row, fn, keys, **kw):
    """Rerun one study under a defect; nan for all its claims if it cannot finish."""
    try:
        out = fn(**kw)
    except Exception as exc:                     # noqa: BLE001 - a failed study is a result
        print(f"  {row}: study raised {type(exc).__name__}, its claims record nan")
        out = {k: np.nan for k in keys}
    brk(row, {k: v for k, v in out.items() if not k.startswith("_")})


def misread(col, e, value, m3_set=None):
    """Table 1 with one cell (or one column of an example) read as ``value``."""
    T = T1.copy()
    mask = (T.example == e) if m3_set is None else (T.example == e) & (T.m3_set == m3_set)
    T.loc[mask, col] = value
    return T


def pi_misread(key, value):
    """The printed intermediates with one number read as ``value``."""
    return {**pi, key: value}


SK = [k for k in S0 if not k.startswith("_")]
SWAP = lambda t: (t[0], t[2], t[1])                     # noqa: E731
DAB15 = lambda t: (1.5 * t[0], t[1], t[2])              # noqa: E731
for row, kw in (("harmonic rule replaced by the arithmetic mean", dict(rule=arith_rule)),
                ("rule frozen at terminal 1 instead of the mean", dict(comp="point1")),
                ("D_AC and D_BC swapped", dict(Dfix=SWAP)),
                ("D_AB x 1.5", dict(Dfix=DAB15)),
                ("Method 2 negative-p_f clip disabled", dict(clip=False)),
                (f"R = {R_GAS} read as 83.0", dict(c=P_ATM / (83.0 * T_K))),
                (f"film thickness {XLEN} cm read as 0.11 cm", dict(x=0.11)),
                ("N_A scan cut to |N_A| < 1e-6 g.mol/(s cm2)", dict(lim=1e-6))):
    run_row(row, study, SK, **kw)
_v = T1.loc[T1.example == "V", "p1_C"].iloc[0]
run_row(f"Example V p1_C {_v} read as {_v + 0.01:.3f}", study, SK, T=misread("p1_C", "V", _v + 0.01))
_T = misread("D_AC", "VI", BASE.loc["VI", "D_BC"])
_T.loc[_T.example == "VI", "D_BC"] = BASE.loc["VI", "D_AC"]
run_row("Example VI D_AC and D_BC cells read in each other's place", study, SK, T=_T)
run_row("Example I Method-1 N_B read with a minus sign", study, SK,
        T=misread("m1_NB", "I", -abs(BASE.loc["I", "m1_NB"])))
for e, col, f in (("IV", "m2_NB", 1.1), ("VI", "m2_NA", 1.1), ("II", "m3_NA", 1.1),
                  ("III", "m3_NB", 1.1)):
    v0 = T1.loc[(T1.example == e) & (T1.m3_preferred == 1), col].iloc[0]
    run_row(f"Example {e} {col} {v0} read as {v0 * f:.4g}", study, SK,
            T=misread(col, e, v0 * f) if col[1] != "3" else
            misread(col, e, v0 * f, m3_set=int(T1.loc[(T1.example == e) & (T1.m3_preferred == 1), "m3_set"].iloc[0])))
run_row(f"Example VII Method-3 N_B at its alternative reading {ALT['VII']}", study, SK,
        T=misread("m3_NB", "VII", ALT["VII"]))
run_row(f"Example VI Method-1 N_A {BASE.loc['VI', 'm1_NA']} read as {BASE.loc['VI', 'm1_NA'] * 1.1:.4g}", study, SK,
        T=misread("m1_NA", "VI", BASE.loc["VI", "m1_NA"] * 1.1))
run_row(f"Example I set 3 N_B {rI.NB} read as {rI.NB * 0.9:.3f}", study, SK,
        T=misread("m3_NB", "I", rI.NB * 0.9, m3_set=3))
for key, f in ((("p_f_A", "VI", "1"), 0.98), (("p_C_mean", "VI", "1"), 1.04),
               (("D_pp_H2O_eq25", "IV", "1"), 1.02), (("D_pp_H2O_graphical", "IV", "-"), 1.02),
               (("method2_max_deviation_claim", "-", "2"), 1.5)):
    run_row(f"printed {key[0]} {pis[key]} read as {pi[key] * f:.4g}", study, SK,
            pi_=pi_misread(key, pi[key] * f))

# --- the printed chains --------------------------------------------------------------
for row, ks, kt in ((f"R + 1.1 % ({R_GAS} -> 83.0; {RG_SI} -> {RG_SI * 83.0 / R_GAS:.4f})",
                     dict(Rg_=83.0), dict(Rg_=RG_SI * 83.0 / R_GAS)),
                    ("T + 1 % on both chains", dict(T_=T_K * 1.01), dict(T_=TK_K * 1.01)),
                    ("film thickness x 1.1 on both chains", dict(x=XLEN * 1.1), dict(ell_=ell * 1.1)),
                    ("the two diffusivities each chain uses swapped",
                     dict(D_override=SWAP), dict(D_override=lambda t: (t[1], t[0]))),
                    ("D_AB / D_12 x 1.2", dict(D_override=lambda t: (1.2 * t[0], t[1], t[2])),
                     dict(D_override=lambda t: (1.2 * t[0], t[1])))):
    run_row(row + " (sample calculation)", sample_study, ["sample_calc_max_reldev",
                                                          "sample_calc_within_print"], **ks)
    run_row(row + " (Taylor and Krishna)", tk_study, [k for k in TKR if not k.startswith("_")], **kt)

# --- the symbolic test, the two exact routes and the pymrm film --------------------------
brk("eq. (21)'s first bracket read with D_BC", {"eq22_bracket_that_gives_eq23": eq22_closes(dBC)})
run_row("matrix-exponential route run with D_AC and D_BC swapped", lambda: {
    "exact_two_routes_reldiff": route_gap(SWAP)}, ["exact_two_routes_reldiff"])
CK = [k for k in CS if not k.startswith("_")]
run_row("other species' flux weighed with its own binary D_AB in the local rule", cause_study, CK,
        closure="pair")
run_row("factor y_i dropped before the N_j (eq. (6.1.7) of Taylor and Krishna as printed)",
        cause_study, CK, y_factor=False)
run_row("D_AB x 1.5 in the tests of the cause", cause_study, CK, Dfix=DAB15)
run_row("flux-ratio substitution stopped after its first pass", cause_study, CK, sub_rtol=1e9)
run_row("range of D'_i taken from the arithmetic mean", cause_study, CK, rule=arith_rule)
FK = [k for k in FS if not k.startswith("_")]
run_row("film divergence with nu = 1 (cylinder) instead of 0", film_study, FK, nu=1)
run_row("interior face composition from the left cell (first order)", film_study, FK, face="left")
run_row("Examples II and III kept in the order study", film_study, FK, near_linear=())

RK = [k for k in RF if not k.startswith("_")]
run_row("reuse film with the arithmetic mean rule", reuse_film, RK, rule=arith_rule)
run_row("reuse film, D_AB x 1.5", reuse_film, RK, Dfix=DAB15)
run_row("reuse film, second end composition (0.310, 0.325, 0.365)", reuse_film, RK,
        y2=(0.310, 0.325, 0.365))
run_row("phi window |phi - 1| < 30 instead of 0.05 for the dominant species", study, SK,
        near_tol=30.0)

bt = pd.DataFrame(BREAK, columns=["row", "claim", "caught"])
caught = bt[bt.caught].groupby("row", sort=False).claim.apply(list)
assert len(DEFINED) == len(set(DEFINED)) == bt.row.nunique(), "every defined row is printed once"
print(f"{len(DEFINED)} rows defined, {bt.row.nunique()} in the table; claims each row fails:")
for row, names in caught.items():
    print(f"  {row}:")
    print("      " + "\n      ".join(textwrap.wrap(", ".join(names), 96)))
idle = [r for r in bt.row.unique() if r not in caught.index]
print(f"\nrows that fail no claim: {idle if idle else 'none'}")
missing = [n for n in claims.metrics
           if not claims.metrics[n].get("structural") and not bt[(bt.claim == n) & bt.caught].shape[0]]
print(f"claims no row fails: {missing if missing else 'none'}")

# %% [markdown]
# ## What pymrm adds
#
# Honestly: **not the answer**. The exact problem here is a $2\times2$ linear
# system with constant coefficients, and it has a closed-form solution that this
# page derives and uses. A finite-volume solver is not needed to reproduce
# Wilke's Table 1 and the page does not pretend it is.
#
# What the pymrm route adds is three things the closed form cannot give:
#
# 1. **An independent check on the derivation.** The closed form rests on
#    spotting that $y_C$ is an eigenmode with rate $\lambda_C$ and that
#    $f = N_B y_A - N_A y_B$ obeys a forced first-order equation with rate
#    $\lambda_2 = N_t/(cD_{AB})$. That is exactly the kind of algebra that is
#    confidently wrong. `construct_grad`, `construct_div`, `NumJac` and
#    `pymrm.newton` know none of it (only $N = -c[B]^{-1}\nabla y$ and
#    $\nabla\!\cdot\! N = 0$), and the ladder in V1 converges onto the closed form
#    at second order, with a Richardson limit that meets it. That is the check
#    that could have failed, and it is why the closed form is trusted as the
#    reference everywhere else on the page.
# 2. **The route that survives when the linearity does not.** The closed form
#    exists because $c$, $T$, $P$ and every $D_{ij}$ are constant and $N_C$ is
#    exactly zero. More species with their own flux still allow a matrix
#    exponential, as long as those quantities are constant. With a reaction in the
#    film, a pressure gradient or composition-dependent $D_{ij}$ both analytic
#    routes end, while the pymrm residual keeps its form. The `Reuse` section
#    below is written around that.
# 3. **The profiles, at no extra cost.** Figure 3's two curves, the CO₂ pressure
#    profile and $D'_{H_2O}(x)$ along it, are what Wilke had to construct
#    graphically and integrate by planimeter; the page recomputes both instead of
#    digitising them.
#
# `pymrm.checks.find_roots` does the root finding: every flux pair is a scanned
# root with its count reported, never the first root an iteration happens to
# reach.
#
# What the *page* adds beyond the paper is separable from the solver, and every
# number behind it is printed in the cells above:
#
# - **The rule is measured where it is not exact.** Wilke prints the comparison but
#   never reduces it to a number; his own summary of Method 1 is qualitative
#   ("good agreement when the component under consideration is diffusing at a
#   relatively high rate compared with that of the other component, and poor
#   agreement otherwise"). Quantified, the split is by **flux share**, but
#   carrying at least half the larger flux is not enough: in these films the rule
#   is within a few percent only for a species that carries nearly the whole net
#   flux while the other moving gas is dilute. Where the two fluxes are
#   comparable (Examples I to III) both are wrong, by up to tens of percent.
# - **The cause is tested.** The rule at the local composition is nearly as wrong as
#   the frozen one, so the frozen composition is not the main cause. Restoring the
#   flux ratios at the same mean composition (Method 2) takes the worst case down
#   several-fold. That the mean composition is not the reason is Wilke's own
#   finding (p. 99, on Example IV); the page tests it on all eight examples, names
#   the coefficient that is wrong, and reads Method 2 as the Stefan-Maxwell
#   effective diffusivity.
# - **A null baseline**, taken from the paper's own printed Discussion rather than
#   invented; it is worse than the rule on most of the fluxes.
# - **The paper's own accuracy claim tested both ways**: it holds on Wilke's
#   arithmetic and fails on the true solution.
# - **Two printed defects proved from the paper's own numbers**, one unclear digit
#   read from them, and one ambiguity left unrepaired because the constraint does
#   not decide it.
# - **A statement of what "exact for stagnant gases" is worth**: it is a statement
#   about the pointwise coefficient. Freezing that coefficient at one composition
#   costs little on Taylor and Krishna's example and a lot when the driving force
#   is widened, with every $N_j$ still exactly zero.

# %% [markdown]
# ## Reuse
#
# %%
from IPython.display import Markdown, display
_S = TKR["_S"]
_e04 = float(_S.err[np.isclose(_S.y1_interface, 0.4)].iloc[0])
display(Markdown(
    f"**When Wilke's rule is safe.** Three limiting cases. (1) Every other species stands still "
    f"and the driving force is small. In Taylor and Krishna's example, with an "
    f"interface mole fraction of 0.0634, the error is "
    f"{abs(TKR['tk_frozen_composition_err']):.3%}; it is {abs(_e04):.1%} when that "
    f"mole fraction is 0.4. (2) All binary diffusivities are equal; the "
    f"effective diffusivity is then their common value (Taylor and Krishna, eq. 6.1.12). "
    f"(3) One gas is in large excess, all others are dilute and their fluxes are of similar "
    f"size. The rule then tends to the binary diffusivity with the gas in excess, as the exact "
    f"coefficient does (their eq. 6.1.13). With the diffusivities of Example I, A falling from "
    f"$y$ to 0 and B rising from 0 to $y$, both fluxes of Method 1 are within {DILUTE_ERR[0.01]:.1%} at "
    f"$y$ = 0.01 and within {DILUTE_ERR[0.03]:.1%} at $y$ = 0.03. "
    f"Beyond these cases the page has examples only. In the "
    f"{S0['examples_dominant_phi_near_1']} examples with $\\phi$ of the dominant species "
    f"close to one, the rule is within {S0['wilke_rule_max_err_dominant_phi_near_1']:.2%} for "
    f"that species. There the other moving gas is dilute, with a largest mole fraction of "
    f"{S0['dominant_phi_near_1_other_gas_max_y']:.4f}. The two together are no guarantee: with "
    f"end compositions {SHARE_Y[0]} and {SHARE_Y[1]} A carries {SHARE_PHI:.1%} of the net flux and "
    f"Method 1 gives $N_A$ {abs(SHARE_ERR):.1%} too low. A net flux carried by one species alone "
    f"can fail worse. With the diffusivities of Example I and end compositions "
    f"({', '.join(f'{v:.3f}' for v in REUSE_Y1)}) and ({', '.join(f'{v:.3f}' for v in REUSE_Y2)}), "
    f"the exact $N_B$ is {RF['reuse_film_NB_share_exact']:.1%} of $N_A$ and the driving force "
    f"of A is {RF['_dy_A']:.3f}, but Method 1 gives $N_A$ {abs(RF['reuse_film_NA_err']):.1%} too "
    f"low and $N_B$ with the wrong sign."))

# %% [markdown]
#
# **When it is not.** Anything you intend to read off the *minority* flux, and
# either flux when the two are comparable (Examples I to III), unless both gases are
# dilute. In the eight examples the
# minority-flux entries are wrong by tens of percent, and the sign of the error
# is not even consistent (compare Examples IV and VII in the headline cell).
#
# **What this says about a scalar diffusivity.** These errors belong to Wilke's
# diffusivities, not to the scalar form. For each minority flux of Examples IV to
# VIII some constant $D_i$ returns the exact value (last table of the cause cell),
# but for most of them the rule does not give it at any composition in the film,
# and it is known only once the flux is. One limit does belong to the form: when every species carries its own scalar law with its own $D_i$, the
# diffusive fluxes do not in general sum to zero, so one species has to be taken by
# difference or a correction flux added (`A4.2` takes one species by difference). In the films here the
# stagnant species is the one without a law.
#
# %%
_ex_stop, _N_stop, _why, _ = CHEAP_STOP
_ex_big, _N_big, _, _ = CHEAP_BIG
_fmt = lambda y: "(" + ", ".join(f"{v:.2f}" for v in y) + ")"  # noqa: E731
_err_big = float(np.max(np.abs(_N_big / _ex_big - 1.0)))
_ends = MIN_ENDS
display(Markdown(
    "**The cheap fix is to keep the flux ratios.** Use "
    "$D_i = (N_i - y_i N_t)\\big/\\sum_{j\\neq i}(N_i y_j - y_i N_j)/D_{ij}$ at the mean "
    "composition (`ms_effective`) and update it on the fluxes, starting from the "
    "Method-1 pair (`flux_ratio_iteration`). It converges on all eight examples, with a "
    f"worst error of {S0['method2_max_err_vs_exact']:.1%}, but it is not general. For other "
    "end compositions it can stop without a root: with the diffusivities of Example I and "
    f"end compositions {_fmt(CHEAP_STOP_Y[0])} and {_fmt(CHEAP_STOP_Y[1])} it stops "
    f"(`{_why}`), although the whole range of flux ratios is scanned. Where it converges, the error can exceed {S0['method2_max_err_vs_exact']:.1%}: "
    f"for {_fmt(CHEAP_BIG_Y[0])} and {_fmt(CHEAP_BIG_Y[1])} it is {_err_big:.1%}. This $D_i$ "
    "can also be negative or infinite (Taylor and Krishna, p. 126). \n\nWith constant binaries "
    "and one stagnant gas use `exact_solve` instead; it needs no effective diffusivity. "
    "Enter your own film, with the stagnant gas as C, as one more row of the table you hand to `set_table` (the film cell "
    "above does it), with partial pressures that add up to 150 mm, and pass its real `c` and "
    "`x`. An empty list means that the scan failed: raise `lim` for a very thin film, and "
    "use `route=exact_expm` when the binaries are equal.\n\nDo not start a Newton solve of "
    "eq. (14) near a zero flux: for a gas present at both ends (both moving gases of Examples "
    "II and III, carbon dioxide in Example VI) a flux of exactly zero solves eq. (14) with any "
    f"$D_i$.\n\nNo film composition makes Wilke's rule "
    f"exact for {CS['minority_fluxes_out_of_reach']} of the {len(CS['_minor'])} minority "
    f"fluxes (cause cell). At the better of the two film ends their errors are "
    f"{CS['rule_better_end_min_err']:.1%} to {CS['rule_better_end_max_err']:.1%}, but which "
    f"end is the better one changes from film to film, and at the other end the error "
    f"reaches {CS['rule_worse_end_max_err']:.1%}."))

# %% [markdown]
#
# **Reusing the code.**
#
# - `SMFilm` solves the exact ternary film with one stagnant species. To add a
#   fourth species, extend `_M` with $B_{ii} = \sum_{k\neq i} y_k/D_{ik}$ (the sum
#   includes the stagnant species $n$) and $B_{ij} = -y_i/D_{ij}$, and replace the
#   hard-coded 2 species in `__init__`, `_faces`, `flux`, `residual` and `solve` by
#   3. Keep `NumJac(shape, axes_diagonals=[0])`: `axes_blocks` defaults to the last
#   axis, which is the species axis, and that is what you want. This $[B]$ gives
#   $N$ and holds only while species $n$ is stagnant. The textbook form, with
#   $y_i/D_{in}$ added to $B_{ii}$ and $B_{ij} = -y_i(1/D_{ij} - 1/D_{in})$, gives
#   the flux $J$ relative to the mixture; with $N_n = 0$ it needs the bootstrap
#   relation $N_i = J_i + (y_i/y_n)\sum_{k<n} J_k$ before it can replace $N$.
# - To make a species *react* at one face, change that face's `bc` dict and rebuild
#   `grad` and `gbc` from it. The boundary condition is on the **outward** normal,
#   so $\{a: 1, b: 0, d: q\}$ means $\mathrm{d}y/\mathrm{d}x = -q$ at the left face
#   and $+q$ at the right. The dict sets the gradient, not the flux: at the left
#   face $q = (B_{AA}N_A + B_{AB}N_B)/c$ with the face composition, and minus that
#   at the right face. For a rate law $q$ therefore depends on the solution: solve
#   for the $q$ at which $N_A$ equals the rate at the face composition, with a
#   secant iteration. Start with a fast rate, from the film with both ends fixed, and
#   lower the rate constant in steps of at most a factor 3, each started from the last
#   $q$. A direct start fails for slow rates (Example I, right face, first order:
#   5 cm/s and below). With constant diffusivities and no reaction inside the film it is
#   simpler to keep the composition condition and to find, with a bracketing root finder,
#   the face mole fraction at which the flux from `exact_solve` equals the rate. Updating $q$ by plain
#   substitution can diverge (it does for a fixed flux or a first-order rate in
#   Example I).
# - `nu=0` in `construct_div` is the Cartesian film. For a sphere set `nu=2`, make
#   the condition at $r=0$ zero gradient (rebuild `grad` and `gbc`), add the
#   consumption rate to `residual`, which returns $+\nabla\cdot N$, and read the
#   flux at the outer face with `flux`: `solve` averages $N$ over the faces, which
#   is right only for the flat film without reaction.
# - `film_roots` is reusable for any two-species film-model closure: hand it a
#   callable returning $(K_A, K_B)$ as a function of $r = N_B/N_A$ and it returns
#   each sign change on a grid of `n_scan` points, not only the first root that a
#   Newton iteration reaches. A root close to the edge of the range where the
#   logarithm exists can be missed: raise `n_scan` when the list is empty. Wilke
#   gives a warning of the same kind for eqs. (23) and (24) of the exact solution,
#   "selection of the proper set of solutions is not always obvious", and lists
#   three sets for Example I.
#
# **What this page cannot conclude.**
#
# - Nothing about real carbon dioxide, water or hydrogen. The table's own footnote
#   says the diffusivities "are estimated and do not correspond to true values",
#   so every number here is a comparison *between methods* on identical inputs.
# - Nothing measured. The paper compares with measurements twice: Figure 1, for
#   toluene in hydrogen-argon mixtures, and Table 2, for gas-mixture viscosities,
#   which Wilke takes as an indirect indication that eq. (6) is correct (p. 101).
#   Both are out of scope here; the Comment section itself says the Stefan-Maxwell equations'
#   validity "has not been established experimentally in multicomponent systems
#   for other than the stagnant gas case". The exact solution is used here as the
#   *reference*, and if the Stefan-Maxwell equations are wrong for these mixtures
#   then so is every error bar on this page.
# - Nothing about mixtures of more than three species. Every example is ternary,
#   and Wilke says so himself of Method 2: "although the method has been tested
#   only with the present three-component examples, it seems reasonable to assume
#   that equally satisfactory results would be obtained in extending the method to
#   systems of any number of components." That extrapolation is not tested here.
# - Nothing certain about Example I's third Method-3 set. Eq. (23) shows that the
#   pair is not a solution. Of all changes of one digit, only one in $N_B$
#   brings it inside its rounding bound (the cell on eq. (23) prints it). The
#   paper does not settle which value was meant.
# - Nothing about Example III's Method-3 pair, whose $N_A$ has an ambiguous last
#   digit: it misses eq. (23) under either reading.

# %% [markdown]
# ## References
#
# Wilke, C. R. (1950). *Diffusional Properties of Multicomponent Gases*.
# **Chemical Engineering Progress 46**(2) 95–104. The source. Read in full on
# renders at the scan's native 400 ppi; no DOI exists. Presented at the Ninth
# Regional Meeting, Los Angeles. Every equation, every cell of Table 1 and every
# printed intermediate used here was cropped and re-read at digit scale; the text
# layer was not used for any character.
#
# Arnold, J. H. (1950), and Sage, B. H. (1950). Discussion of the above,
# **Chemical Engineering Progress 46**(2) 104. Printed with the paper. Arnold's
# contribution is the source of this page's null baseline: Wilke's expression "is
# simply a weighted harmonic mean, as opposed to the weighted arithmetic mean
# suggested by Hougen and Watson; the latter is badly in error in some cases."
#
# Taylor, R. and Krishna, R. (1993). *Multicomponent Mass Transfer*. Wiley,
# ISBN 0-471-57417-1. The independent second witness, on disk and read at its
# native 600 ppi. Section 6.1.3 (printed p. 126) prints the rule as eq. (6.1.14)
# with "(Wilke, 1950)" inline and states its condition; section 8.6 (p. 204)
# records the pedigree; Example 8.5.1 (pp. 201–203) is reproduced here in full.
# Section 6.1.2 (p. 125) prints the general effective diffusivity, eq. (6.1.7),
# with the credit "(Bird et al., 1960)"; that book was not consulted for it.
#
# Gilliland, E. R. and Sherwood, T. K. (1934). *Ind. Eng. Chem.* **26**, 516;
# Sherwood, T. K. (1937). *Absorption and Extraction*, McGraw-Hill;
# Hougen, O. A. and Watson, K. M. (1947). *Chemical Process Principles III*,
# Wiley; Fairbanks, D. F. (1948). M.S. thesis, University of California;
# Stefan, J. (1871, 1872, 1874). *Sitz. Akad. Wiss. Wien* **63**, **65**, **68**;
# Maxwell, J. C. (1866, 1890). **Origins not consulted.** These are Wilke's
# refs. 12, 24, 16, 10, 29–31, 20–21, read off the Literature Cited on journal
# p. 104. Note that Wilke's text cites "(25)" for both *"Sherwood (25) presents
# differential equations"* and *"Gilliland (25) has integrated (21) and (22)"*,
# but his ref. 25 is *Sherwood, T. K., Ibid., p. 11 (1937)*, the same book as
# ref. 24, while Gilliland & Sherwood (1934) is his ref. **12**. Both citations
# of "(25)" therefore point at Sherwood's book, not at the 1934 paper.
# Eqs. (21)–(24) reach this page **through**
# Wilke's transcription of them, and eqs. (21)–(23) are independently re-derived
# here from the Maxwell–Stefan balance rather than trusted. Hougen and Watson's
# arithmetic-mean rule reaches this page through **Arnold's one-sentence
# description of it** in the printed Discussion; their book was not opened and the
# page never cites a form of it beyond what that sentence names.
#
# Krishna, R. and Wesselingh, J. A. (1997). *Chemical Engineering Science* **52**,
# 861–911. Not used here. It is the source of sibling pages `A4.2`, `A4.3` and
# `A4.4`, which test effective diffusivities by a different route.

# %%
print(f"Runtime (here {time.time() - T_START:.0f} s)")
# The numbers of the opening, each checked against its claim.
for _lit, _k in (("24.2 %", "wilke_rule_min_err_minority_flux"),
                 ("86.6 %", "wilke_rule_max_err_minority_flux"),
                 ("2.31 %", "wilke_rule_max_err_dominant_phi_near_1"),
                 ("0.0333", "dominant_phi_near_1_other_gas_max_y"),
                 ("79.2 %", "rule_local_composition_max_err"),
                 ("12.1 %", "method2_max_err_vs_exact")):
    claims.says(_lit, _k)
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

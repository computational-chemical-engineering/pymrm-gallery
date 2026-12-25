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
# title: "Froment-Bischoff coke deactivation: parallel coke descends along the bed, consecutive coke ascends"
# description: "The 1961 paper that made catalyst activity a function of the deposited carbon: its three cases re-derived exactly and met by a pymrm transient bed, at second order for the parallel cases and at 1.7 to 1.9 for the consecutive one; its four hand approximations measured, a misprint in eq. (49) settled, and the assay error at which the slope of the coke profile can still be seen."
# categories: [sec:B, struct:S4, struct:S5, tier:T0, data:tier6, phase:gas, phase:gas-solid]
# date: 2026-08-06
# ---
#
# # Froment-Bischoff coke deactivation: parallel coke descends along the bed, consecutive coke ascends
#
# **Catalog ID:** `B2.2` · **Structures:** `S4` (1D transient PDE),
# `S5` (convection-dominated, van Leer TVD) · **Tier:** T0
#
# **In a fixed bed that loses activity by coke, coke made from the reactant is
# thickest at the inlet and coke made from the product is thickest at the outlet;
# when both form, coking uses little of the reactant, and coke slows both coking
# reactions equally or not at all, the slope of the deposit shows which of the two
# first-order coking reactions has the larger rate coefficient.**
# Froment and Bischoff (1961) derived the two directions by coupling the rate of
# coke formation to the gas composition along an isothermal plug-flow bed without
# diffusion, and they tied the activity to the carbon on the catalyst instead of
# to the time on stream. This page solves their three cases exactly,
# meets the solutions with one pymrm bed, and measures what their hand
# approximations cost: the approximation behind their consecutive curves is up to
# 29 % low in carbon on the time range they plot. The mean carbon content against
# time does not separate the routes: with the coking reaction deactivated as well,
# coke from the reactant also gives the exponents that Voorhies and others
# measured. Nothing here is compared with measured coke profiles.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.6"  # replaced by the release tag at publication
PYMRM = ">=3.3.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "B2.2-froment-bischoff-coking"  # equals the page directory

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
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from scipy.integrate import simpson
from scipy.special import ndtr
from scipy.optimize import minimize_scalar
from pymrm import compute_boundary_values, minmod
from pymrm.checks import find_roots, observed_orders
from gallery_utils import Claims, cite_data, load_data, load_meta
from model import (Bed, mixed_route_coke, SolveFailed, cbar_slope, ce_exact, ce_patch, contrast_of_profile,  # this page's model.py
                   err_vs_exact, half_contrast, patch_cbar, pe2_exact, pe_exact, pe_gamma_ode,
                   ph_exact, slope_assay_limit)

plt.rcParams.update({"figure.dpi": 110, "font.size": 9.5})
COL = {"PE": "#0072B2", "PH": "#E69F00", "CE": "#009E73", "PE2": "#CC79A7"}   # Okabe-Ito, the same on every figure
claims = Claims(PAGE.split("-")[0])
BREAK = []


def brk(row, metric, broken):
    """One injected defect: ``broken`` is what claim ``metric`` becomes with it."""
    caught = claims.breaks(row, metric, broken)
    BREAK.append((row, metric, claims[metric], broken, caught))
    return caught


# %% [markdown]
# ## Background
#
# **The source, precisely.** G. F. Froment and K. B. Bischoff, "Non-steady state
# behaviour of fixed bed catalytic reactors due to catalyst fouling", *Chemical
# Engineering Science* **16**(3-4) 189-201 (1961), doi:10.1016/0009-2509(61)80030-4,
# Laboratorium voor Organische Technische Chemie, Rijksuniversiteit Gent,
# identified from the scan's own running head, by-line and abstract (the OCR
# renders the year as "1901" and the by-line as "FI~OMENT"; the volume, page
# range and received-date are unambiguous). The scan is CCITT-G4 bilevel at
# 300 ppi native; every numeral on this page was read from cropped
# native-resolution renders, never from the text layer.
#
# **The catalogue cites two papers.** Its "CES 16 (1961), 17 (1962)" second half
# is Part II, *Kinetic data in reactors with catalyst decay*, CES **17** (1962)
# 105. **Part II was not read for this page**: no scan of it exists on disk, only
# an Elsevier api-text whose OCR class is known to drop decimal points, and the
# data rules forbid building on that. This page is built from Part I alone, which
# carries the model the case is named for in full.
#
# **The idea.** Until then the loss of conversion was correlated with time on
# stream, and so was the carbon content, by Voorhies' $c = m\,t'^n$. Froment and
# Bischoff make the activity a function of **the carbon actually sitting on the
# catalyst** and couple the formation of that carbon to the reactor's continuity
# equation. Two mechanisms are worked out: coke from a reaction **parallel** to
# the main one (fed by the reactant) and coke from a reaction **consecutive** to
# it (fed by the product). The coke then lays down as a **profile** along the bed,
# descending for the parallel mechanism and ascending for the consecutive one. In
# a real system both may act, and the profile then tends to become flat (p. 199).
# In the parallel case with the exponential law, the coking reaction not
# deactivated, the locus of maximum rate, and of maximum heat release,
# **travels down the bed** as the catalyst ages. In the consecutive case the
# maximum stays at the inlet, and so it does in the paper's parallel case with the
# hyperbolic law, although p. 200 says that it travels there too: eqs. (36)-(37)
# give a rate that falls along the bed at every time (computed below).
#
# **Hand computation.** The paper solves by hand: it simplifies the rate equations
# "so that the mathematical treatment remained fairly simple", and leaves out the
# energy balance because that "would have required a numerical treatment on an
# electronic computer" (p. 190). So everything in it is closed forms, series
# windows and asymptotic patches, and this page can check each: the $\gamma = 0$
# closure, the series window, the large-$\eta$ patch and the $\eta \simeq t$
# reading.
#
# **Where it sits in the literature.** The paper opens against the empirical
# tradition it replaces: Voorhies' 1945 correlation of average coke with time
# (*Ind. Eng. Chem.* **37** 318, the subject of `B2.1`; its exponents are quoted here
# only as this paper quotes them), Rudershausen & Watson, Tyuryaev et al., and Wilson & den
# Herder. Its central objection is mechanistic: coke "must result in some way
# either from the reactant or from the product", so its rate belongs in the same
# continuity framework as the main reaction, and once there is a profile, an
# activity correlated *only* with time is unsatisfactory (p. 191), because activity then varies
# along the bed. Section 7(a) argues that the coupled models reproduce the *range*
# of the observed Voorhies exponents; this page recomputes that comparison exactly
# and adds the parallel case in which the coking reaction is deactivated as well.
# The deactivation ladder continues in `B2.3` (Levenspiel's separable
# rate forms) and `B2.4` (Beeckman-Froment pore blockage). Related work of the
# two authors: Froment's o-xylene reactor (`C2.10`) and Bischoff's generalised modulus for a pellet (`B1.3`).

# %% [markdown]
# ## The published model
#
# All equation numbers are the paper's; every equation below was transcribed from
# a cropped 300 dpi render and is verified symbolically or numerically further
# down the page.
#
# **Continuity, and the exact change of variables.** With a flat velocity
# profile, no diffusion of any sort, constant density and mole number, and
# isothermal operation, the reactant mole fraction $y$ and the carbon content of
# the catalyst $c$ (kg carbon / kg catalyst) obey (eqs. 1-7)
#
# $$
# \frac{\partial y}{\partial t} + \frac{\partial y}{\partial z}
#   = -\frac{\Omega \rho_B d_p}{F}\, r_A, \qquad
# \frac{\partial c}{\partial t} = \frac{\epsilon \rho_A \Omega d_p}{F}\, r_c ,
# $$
#
# in reduced time $t = F t' / (\epsilon \rho_A \Omega d_p)$ and reduced length
# $z = z'/d_p$. The pair is hyperbolic, and the substitution $\eta = t - z$,
# time measured from the passage of the displacement front, removes the
# $\partial y/\partial t$ term **exactly** (eqs. 6-7). The paper then notes that
# for practical purposes $t \gg z$, so $\eta \simeq t$; this page *measures* what
# that reading costs.
#
# **Mechanisms** (eqs. 8-11), both first order in $A$:
#
# - **parallel**: $A \to R$ (rate $k_1 P y$) and $A \to C$ (rate $k_2 P y$),
#   coke fed by the *reactant*;
# - **consecutive**: $A \to R \to C$ with $r_A = k_1 P y$ and
#   $r_c = k_2 P (1-y)$, coke fed by the *product*.
#
# **Deactivation** (eqs. 12-13): $k_i = k_i^\circ \phi_i$, with the activity a
# function of the *local carbon content* (the paper's thesis) in one of two
# printed forms: exponential $\phi = e^{-\alpha c}$ (empirical) or hyperbolic
# $\phi = 1/(1+Kc)$ (a Langmuir picture: $K$ "a sort of adsorption equilibrium
# constant" between deposited carbon and fouled sites; a footnote generalises to
# $1/(\beta + Kc)$ and sets it aside).
#
# **The three solved cases**, in the canonical variables used throughout this
# page ($x \equiv az$, and $T \equiv \alpha b \eta$ for the exponential cases,
# $T \equiv K b \eta$ for the hyperbolic one, with
# $a = \Omega \rho_B d_p P k_1^\circ / F$,
# $b = \Omega \rho_A \epsilon d_p P k_2^\circ / F$,
# $\gamma = k_2^\circ/k_1^\circ$; boundary and initial data $y(0,\eta)=1$, pure
# feed, and $c(z,0)=0$, fresh bed):
#
# | case | gas phase | coke | exact solution |
# |---|---|---|---|
# | **PE** parallel, exponential (18)-(19), only $k_1$ affected | $y_x = -(e^{-C}+\gamma)\,y$ | $C_T = y$ | for $\gamma=0$, eqs. (32)-(33): $y = \{1 + e^{-T}(e^{x}-1)\}^{-1}$, $e^{-C} = \{1 + e^{-x}(e^{T}-1)\}^{-1}$ |
# | **PH** parallel, hyperbolic (34)-(35), both $k$'s affected, $a$ built on $k_1^\circ + k_2^\circ$ | $y_x = -\dfrac{y}{1+W}$ | $W_T = \dfrac{y}{1+W}$ | eqs. (36)-(37): $s = \sqrt{1+2T}-1$, $W e^{W} = s\,e^{s-x}$, $y = e^{-x+s-W}$ |
# | **CE** consecutive, exponential (40)-(41), only $k_1$ affected | $y_x = -e^{-C}\,y$ | $C_T = 1-y$ | no closed form; the paper gives a series (44), of which it prints three terms and uses four, and a large-$\eta$ patch (46)+(49) |
#
# with $C \equiv \alpha c$ and $W \equiv K c$. Three things worth noticing, each
# verified below:
#
# - **The PE pair is symmetric**: $e^{-C}(x,T)$ is $y(T,x)$ with the arguments
#   swapped: deactivation at depth $x$ mirrors breakthrough at time $T$.
# - **The PH implicit pair collapses to $y = W/s$** (substitute (37) into (36)),
#   which makes its verification elementary; the paper does not print that form.
#   It obtains (36)-(37) "with a procedure used by Du Domaine et al." (p. 195).
# - **The paper's own duality** (printed as a substitution table in Section 6):
#   the consecutive system is the parallel system with
#   $y \leftrightarrow e^{-\alpha c}$, $z \leftrightarrow \eta$ and
#   $\gamma \to -1$ (with $\alpha b \to a$ and $a \to -\alpha b$). Applied to
#   eq. (29) below, it gives the consecutive case as a scalar ODE in time,
#   $\hat C_T = 1 - \hat C - e^{-\hat C}$ for $\hat C = -\ln y$, $\hat C(0) = x$. The
#   paper uses the table only for the series (44); this page integrates the ODE.
#
# **A fourth case, named and not solved in the paper.** For the exponential law
# p. 192 gives two options: "both $k_1$ and $k_2$ may be affected", or only the main
# reaction, and it treats "the latter case". The first option, with $\gamma = 0$, is
# $y_x = -e^{-C}y$, $C_T = e^{-C}y$; the integration that leads to eq. (29) then gives
# $C_x = -C\,e^{-C}$ with $C(0,T) = \ln(1+T)$, and $y = C/\ln(1+T)$. It is
# called PE2 here and enters the comparison with the Voorhies exponents.
#
# **Derived quantities.** The paper's intermediate eq. (29),
# $C_x + \gamma C = e^{-C} - 1$ with $C(0) = T$, is an *exact* ODE reduction in
# $x$ that holds for **any** $\gamma$; this page uses it as an independent
# solution route. The dimensionless main-reaction rate is $r' = y\,e^{-\alpha c}$
# (53), whose surface over $(z,\eta)$ is the paper's Fig. 5; and the
# distance-averaged carbon $c_{z\,\mathrm{av.}}$ (51)-(52) is what an in-situ
# regeneration experiment measures, the paper's bridge to the Voorhies
# exponents.
#
# **A printed slip in eq. (49), settled below.** Eq. (48) reads
# $\int_1^y e^{-\alpha b \eta y'}/y' \, dy' = -\,a z\, e^{-\alpha b \eta}$
# (italic $a$: the dimensionless group). The very next line, eq. (49), prints
# $ei(\alpha b \eta y) = ei(\alpha b \eta) + \boldsymbol{\alpha} z\,
# e^{-\alpha b \eta}$, with $\alpha$ where the substitution
# $ei(u) = \int_u^\infty e^{-\lambda}/\lambda\, d\lambda$ requires $a$. For the
# paper's Appendix-2 constants $\alpha/a = 4.2\ \mathrm{m}/d_p$, about $10^3$ for
# pellets of a few mm (the paper does not give $d_p$), so the two readings differ
# grossly; the adjudication cell below measures both.
# In eq. (30) the $z^2$ term prints $e^{-ab\eta}$ (p. 193), with the $a$ of
# $\gamma a$, where the other exponentials of (30) print $e^{-\alpha b\eta}$; eq. (29)
# requires $\alpha$ there, and the check below uses $\alpha$ in that place.
# (Two cosmetic misprints are recorded in the data sidecar rather than here:
# $\rho_F$ vs $\rho_A$ for the same density, and a $\mathrm{kg/m^2}$ unit on
# $\rho_B$ in the notation table.)

# %% [markdown]
# ## Parameters and assumptions
#
# **Everything runs at the paper's own operating point.** Appendix 2 fixes the
# practical ranges from ethylbenzene-dehydrogenation data whose origin the paper
# does not give: $P = 1$ atm, $\epsilon = 0.38$, $\rho_B = 1130\ \mathrm{kg/m^3}$,
# $\rho_F = 1.33\ \mathrm{kg/m^3}$, $F = 0.30$ kg/hr, $L' = 0.084$ m,
# $\Omega = 6.3\times10^{-4}\ \mathrm{m^2}$, $T = 600\,^\circ$C, with
# $k_1^\circ \simeq 10\ \mathrm{atm^{-1}hr^{-1}}$ from a preliminary analysis
# and order-of-magnitude estimates
# $k_2^\circ \simeq 0.01\ \mathrm{atm^{-1}hr^{-1}}$, $\alpha \simeq 100$,
# $K \simeq 200$. From these the paper prints three worked intermediates,
# $aL = 0.2\,k_1^\circ \simeq 2.0$ (A.1), $\alpha b t = 5$ (A.2a),
# $K b t = 10$ (A.2b), which are recomputed below and anchor the transcription.
# So the production ranges of this page are the paper's: $az \in [0,2]$,
# $\alpha b \eta \in [0,5]$ (to 10 for the consecutive case, 20 for the
# hyperbolic, matching Figs. 2-3), and $\gamma = k_2^\circ/k_1^\circ = 10^{-3}$.
#
# Note $d_p$ appears in $a$, $b$ and $t$ separately but cancels from $az$,
# $\alpha b\eta$ and $aL$, which is why the paper never has to state it, and why
# this page can run entirely from printed values.
#
# **Assumptions inherited from the paper** (all stated by it): isothermal
# operation; plug flow, no diffusion of any sort (neither axial nor inside the
# pellets); constant density and mole number;
# both reactions first order in their gas-phase reactant; deactivation through
# $\phi(c)$ multiplying the fresh-bed coefficient; in PE and CE only the main
# reaction deactivates ($\phi_2 = 1$), in PH both deactivate identically. The
# $(z,\eta)$ change of variables is exact; the only approximations anywhere are
# the four the paper makes to *solve* the system ($\gamma = 0$ in PE, the
# series window and the large-$\eta$ patch in CE, and $\eta \simeq t$ when
# comparing with clock-time experiments), and each of the four is measured on
# this page.
#
# **Fit/test label: nothing on this page is fitted.** The model has no free
# parameter anywhere: every computation is fixed by the printed dimensionless
# groups. The paper's $k_2^\circ$, $\alpha$, $K$ are the *authors'*
# order-of-magnitude estimates from those data, used here only
# to set the base ranges above (some curves run further); no measurement exists in the paper to
# validate against, so every agreement below is a **reproduction or an
# internal-consistency check, never a validation**. The meta.yaml, README and
# data sidecars carry the same label.

# %%
# Appendix 2: every printed intermediate recomputed from the printed inputs.
COND = load_data("froment-bischoff-1961-appendix2-conditions.csv", page=PAGE).set_index("name")
PRINTED = load_data("froment-bischoff-1961-printed-claims.csv", page=PAGE).set_index("claim_id")
V = COND["value"]


def appendix2(v):
    """The paper's worked intermediates and the time-scale separation from inputs ``v``."""
    pre = v.Omega * v.rho_B * v.P * v.L_prime / v.F                # printed 0.2
    return {"appendix2_aL_prefactor": pre,
            "appendix2_aL": pre * v.k1_0,                          # printed 2.0 (A.1)
            "appendix2_alpha_b_t": v.alpha * v.P * v.k2_0 * v.t_process,   # printed 5 (A.2a)
            "appendix2_K_b_t": v.K * v.P * v.k2_0 * v.t_process,           # printed 10 (A.2b)
            "appendix2_gamma": v.k2_0 / v.k1_0,
            # eps_s = alpha b/a: units of coking time T per unit of gas transit x
            "appendix2_eps_s": v.alpha * (v.rho_F * v.eps_void * v.k2_0) / (v.rho_B * v.k1_0),
            # (alpha/a) d_p in m: the factor between the readings of eq. (49)
            "appendix2_alpha_dp_over_a": v.alpha * v.F / (v.Omega * v.rho_B * v.P * v.k1_0),
            "t_res_hr": v.rho_F * v.eps_void * v.Omega * v.L_prime / v.F}


A2 = appendix2(V)
for k in ("appendix2_aL_prefactor", "appendix2_aL", "appendix2_alpha_b_t", "appendix2_K_b_t",
          "appendix2_gamma", "appendix2_eps_s", "appendix2_alpha_dp_over_a"):
    claims.value(k, A2[k], rtol=1e-9, note="arithmetic on printed inputs")
GAMMA_PAPER, EPS_PAPER = A2["appendix2_gamma"], A2["appendix2_eps_s"]

for col, factor in (("Omega", 10.0), ("k2_0", 10.0)):
    v_bad = V.copy()
    v_bad[col] *= factor
    bad = appendix2(v_bad)
    for k in ("appendix2_aL_prefactor", "appendix2_aL", "appendix2_alpha_b_t", "appendix2_K_b_t",
              "appendix2_gamma", "appendix2_eps_s", "appendix2_alpha_dp_over_a"):
        if bad[k] != A2[k]:
            brk(f"{col} transcribed {factor:g} times too large ({V[col]:g} -> {v_bad[col]:g})", k, bad[k])

display(Markdown(f"""
| printed intermediate | paper prints | recomputed from the printed inputs |
|---|---|---|
| $aL$ prefactor $\\Omega\\rho_B P L'/F$ | {COND.loc['aL_prefactor', 'value']:g} | {A2['appendix2_aL_prefactor']:.4f} |
| $aL$ (eq. A.1) | {COND.loc['aL', 'value']:.1f} | {A2['appendix2_aL']:.3f} |
| $\\alpha b t$ (eq. A.2a) | {COND.loc['alpha_b_t', 'value']:g} | {A2['appendix2_alpha_b_t']:.2f} |
| $Kbt$ (eq. A.2b) | {COND.loc['K_b_t', 'value']:g} | {A2['appendix2_K_b_t']:.2f} |

The prefactor deviates from the printed {COND.loc['aL_prefactor', 'value']:g} by
{100 * abs(A2['appendix2_aL_prefactor'] / COND.loc['aL_prefactor', 'value'] - 1):.2f} %, the
paper's own rounding, propagated into its {COND.loc['aL', 'value']:.1f}. (A.2a) and (A.2b) are
exact products of printed values; they confirm the transcription of five constants at once but
cannot fail by less than a whole misprint, so they are anchors rather than sensitive checks.
Two derived numbers used throughout: $\\gamma = k_2^\\circ/k_1^\\circ = {GAMMA_PAPER:g}$, a factor
{PRINTED.loc['gamma_threshold', 'printed_value'] / GAMMA_PAPER:.0f} below the paper's own
{PRINTED.loc['gamma_threshold', 'printed_value']:g} validity bound for its $\\gamma=0$ closure,
and the time-scale separation: gas residence time {3600 * A2['t_res_hr']:.2f} s against a
{V.t_process:g} hr run, i.e. $\\eta$ and $t$ differ by {A2['t_res_hr'] / V.t_process:.1e} of the
run, slope $\\varepsilon_s = \\alpha b/a = {EPS_PAPER:.2e}$ in canonical units. That is the whole
content of the paper's "$\\eta \\simeq t$"; it is measured as an error below. The factor between the two
readings of eq. (49) is $\\alpha/a = {A2['appendix2_alpha_dp_over_a']:.1f}$ m$/d_p$.
"""))

# %% [markdown]
# ## The data
#
# **The paper contains no measurements.** Its figures are the authors' own
# computed curves; its experimental content is limited to the Appendix-2
# operating conditions and the Voorhies-type exponents it quotes from four other
# papers. Data tier is therefore **6** and the two datasets of this page are
# transcriptions, not measurements:
#
# | dataset | what it holds |
# |---|---|
# | `appendix2-conditions` | the printed operating conditions, estimated constants, and the paper's three worked intermediates (pp. 200-201) |
# | `printed-claims` | every quantitative prose claim: the five quoted Voorhies exponents, the $\gamma \le 0.02$ / 5 % statement, the series and asymptotic validity windows, the three Fig.-4 slope readings (pp. 193-198) |
#
# Both sidecars carry the same fit/test label as this page: nothing is a held-out
# measurement, and nothing on the page is fitted to either file.
#
# **No figure was digitised.** A few values are read off the printed curves and quoted
# as readings: the ends of the four CE and PH curves of Fig. 4 with their slopes
# (600 ppi, $\pm 0.01$ in the logarithm, $\pm 0.03$ in a slope), the first slope of its
# PE curve, and the end of the top curve of Fig. 3(b) ($\pm 0.02$) and of the curve $az = 2$ of Fig. 3(a) ($\pm 0.01$). Figs. 1(a)-3(b) plot the printed
# closed forms and approximations at parameter values stated in the text or
# readable from curve labels; Fig. 4 plots averages of those same solutions;
# Fig. 5 is the rate surface of eq. (54). Everything figure-shaped on this page
# is **recomputed from the printed equations** and can be compared with the paper
# by eye. The text says that Fig. 3's large-$\eta$ curves were computed from eqs.
# (46)+(49) and that Fig. 4 was integrated from Figs. 1 to 3. Those equations are
# low in carbon, so the *printed* Figs. 3(a) and 3(b) beyond $\alpha b\eta = 2$ and the CE curves of Fig. 4 are low
# too (below).
#
# **Cross-page obligations:** no other page's dataset is loaded. The Voorhies
# numbers quoted here are transcribed from *this* paper's Section 7(a) only;
# `B2.1` (Voorhies 1945) owns the original. Part II (CES 17, 1962) was not read
# from an image and contributes nothing here.

# %%
print(cite_data(load_meta("froment-bischoff-1961-appendix2-conditions.csv", page=PAGE)))
print(cite_data(load_meta("froment-bischoff-1961-printed-claims.csv", page=PAGE)))

# %% [markdown]
# ## PyMRM implementation
#
# One class, `Bed` in `model.py`, serves all three cases, the full-$\gamma$
# system and the mixed parallel+consecutive generalisation. The gas phase is
# quasi-steady in $x$ at each coking time $T$ (exactly the paper's $(z,\eta)$
# system; the full transient with the $\varepsilon_s\,\partial y/\partial T$ term
# retained is solved separately below and measured against it):
#
# - **Operators assembled once**: `ConvFluxTVD` (van Leer, velocity 1) gives the
#   face fluxes *and their exact Jacobian*; `construct_div` with `nu=0`
#   (Cartesian) on an `(n, 1)` layout, fields on the last axis. The activity
#   enters as `construct_coefficient_matrix(g)`, rebuilt each solve because $g$
#   depends on the coke.
# - **Boundary conditions on the outward normal**: the inlet is Dirichlet,
#   $y = 1$, written `{"a": 0, "b": 1, "d": 1}`. The outlet is a pure outflow,
#   `{"outflow": True}`, whose face carries the last *cell* value. That value
#   sits half a cell upstream of the face, an $O(h)$ error wherever $y$ has a
#   gradient at the outlet, and here it has one ($y' = -g y$). The bed therefore
#   adds one constant matrix, assembled once, that moves the outlet face value to
#   the linear extrapolation of the last two cells (the last row of
#   `interp_cntr_to_stagg` without a bc). The table below measures what each
#   outlet choice does to the order.
# - **Each gas profile by `newton`** (`damping="monotone"`, `stagnation=True`,
#   step tolerance $10^{-12}$ on $y \sim 1$), raising when it reports no success.
#   At frozen $C$ the problem is linear in $y$ except for the limiter, so the
#   Newton solve resolves only the limiter's nonlinearity.
# - **A second route to the same discrete equations**: van Leer deferred
#   correction (the upwind operator implicit, the limiter correction from the
#   previous sweep), swept until the largest change is below $10^{-13}$. Its
#   convergence and its agreement with `newton` are measured below.
# - **Coking marched by Heun's method** in $T$, two gas solves per step, records
#   only on the step grid. Both refinement axes ($n$ in $x$, $m$ in $T$) are
#   swept independently and jointly below, with error measured against exact
#   solutions through the passage of the activity ridge.
#
# First, the references must agree with *each other* before they judge the bed.

# %%
# The references cross-checked: the closed forms (32)-(33) against the paper's
# eq. (29) integrated as an ODE in x (no shared algebra), and spot identities.
T_CHK = np.linspace(0.5, 5.0, 10)
X_EVAL = np.linspace(0.0, 2.0, 401)
Y29, C29 = pe_gamma_ode(T_CHK, 0.0, X_EVAL)
y_cf, C_cf = pe_exact(X_EVAL[None, :], T_CHK[:, None])
claims.bound("pe_closedform_vs_eq29_ode", max(np.abs(Y29 - y_cf).max(), np.abs(C29 - C_cf).max()),
             max=1e-10, basis="tolerance", note="DOP853 at rtol 1e-12, atol 1e-14")
brk("eq. (29) route run at gamma = 0.02 instead of 0", "pe_closedform_vs_eq29_ode",
    max(np.abs(pe_gamma_ode(T_CHK, 0.02, X_EVAL)[0] - y_cf).max(), 0.0))
swap = abs(pe_exact(1.3, 0.4)[0] - np.exp(-pe_exact(0.4, 1.3)[1]))
claims.bound("pe_swap_symmetry", swap, max=1e-14, basis="identity", structural=True,
             note="exp(-C)(x, T) = y(T, x) from the closed forms")
ph_inlet = abs(ph_exact(0.0, 4.0)[1] - (np.sqrt(9.0) - 1.0))
claims.bound("ph_inlet_W_equals_s", ph_inlet, max=1e-12, basis="identity", structural=True,
             note="W(0, T) = s(T) from W e^W = s e^s")
ce_anchor = float(np.abs(ce_exact([0.0], np.linspace(0.5, 40.0, 20))[1]).max())
claims.bound("ce_inlet_anchor", ce_anchor, max=1e-14, basis="identity", structural=True,
             note="C(0, T) = 0: pure feed, no product, no consecutive coke at the inlet")
_ce_tight = ce_exact(X_EVAL[::10], [1.0, 5.0, 10.0], rtol=1e-13, atol=1e-15)
_ce_base = ce_exact(X_EVAL[::10], [1.0, 5.0, 10.0])
claims.bound("ce_reference_tolerance", max(np.abs(_ce_tight[0] - _ce_base[0]).max(),
                                           np.abs(_ce_tight[1] - _ce_base[1]).max()),
             max=1e-10, basis="tolerance", note="DOP853 rtol 1e-12 against 1e-13")
brk("consecutive-case reference integrated at rtol 1e-6", "ce_reference_tolerance",
    np.abs(ce_exact(X_EVAL[::10], [1.0, 5.0, 10.0], rtol=1e-6, atol=1e-8)[1] - _ce_tight[1]).max())
print(f"closed forms (32)-(33) against the eq. (29) ODE route (gamma = 0): below 1e-10 "
      f"(here {claims['pe_closedform_vs_eq29_ode']:.0e})")
print(f"swap symmetry exp(-C)(x, T) = y(T, x): below 1e-14 (here {swap:.0e}); "
      f"PH inlet W(0, T) = s(T): below 1e-12 (here {ph_inlet:.0e})")
print(f"consecutive reference: C(0, T) = 0 at the inlet (here {ce_anchor:.0e}); "
      f"rtol 1e-12 against 1e-13 changes it by below 1e-10 (here {claims['ce_reference_tolerance']:.0e})")

# %%
# Symbolic verification of every transcribed solution and series. Each residual is
# identically zero once the transcription is right: structural checks of the
# transcription and of this page's algebra, blind to any numerical error.
x_, T_, g_ = sp.symbols("x T gamma", positive=True)

# (32)-(33) satisfy the PE system with gamma = 0
y_s = 1 / (1 + sp.exp(-T_) * (sp.exp(x_) - 1))
C_s = sp.log(1 + sp.exp(-x_) * (sp.exp(T_) - 1))
res_pe = (sp.simplify(sp.diff(y_s, x_) + sp.exp(-C_s) * y_s), sp.simplify(sp.diff(C_s, T_) - y_s))

# (36)-(37) satisfy the PH system, through the parametrisation x(W, T)
W_ = sp.symbols("W", positive=True)
s_of_T = sp.sqrt(1 + 2 * T_) - 1
x_of_WT = s_of_T - W_ + sp.log(s_of_T / W_)     # from W e^W = s e^(s - x)
y_of_WT = W_ / s_of_T                           # (36) with (37) substituted
dxdW, dxdT = sp.diff(x_of_WT, W_), sp.diff(x_of_WT, T_)
res_ph = (sp.simplify(sp.diff(y_of_WT, W_) / dxdW + y_of_WT / (1 + W_)),
          sp.simplify(-dxdT / dxdW - y_of_WT / (1 + W_)))


def picard(f, ic, var, order):
    """Taylor solution of dU/dvar = f(U), U(0) = ic, by Picard iteration."""
    U = ic
    for k in range(1, order + 1):
        U = sp.expand(ic + sp.integrate(sp.series(f(U), var, 0, k).removeO(), var))
    return U


# (30): C_x = e^-C - 1 - gamma C, C(0) = T; the x and x^2 coefficients (alpha in the z^2 exponential)
C30 = picard(lambda c: sp.exp(-c) - 1 - g_ * c, T_, x_, 2)
ok30 = (sp.simplify(C30.coeff(x_, 1) - (-g_ * T_ + sp.exp(-T_) - 1)) == 0,
        sp.simplify(C30.coeff(x_, 2) - sp.Rational(1, 2) * (-g_ - sp.exp(-T_))
                    * (-g_ * T_ + sp.exp(-T_) - 1)) == 0)
# (44): Chat = -ln y obeys dChat/dT = 1 - Chat - e^-Chat, Chat(0) = x
LNY = sp.expand(-picard(lambda c: 1 - c - sp.exp(-c), x_, T_, 4))
ok44 = (sp.simplify(LNY.coeff(T_, 1) - (x_ + sp.exp(-x_) - 1)) == 0,
        sp.simplify(LNY.coeff(T_, 2) - sp.Rational(1, 2) * (sp.exp(-x_) - 1)
                    * (x_ + sp.exp(-x_) - 1)) == 0)
ce_series = sp.lambdify((x_, T_), LNY, "numpy")          # ln y, four terms beyond -x
ce_series_2 = sp.lambdify((x_, T_), sp.expand(-picard(lambda c: 1 - c - sp.exp(-c), x_, T_, 2)), "numpy")
SYMBOLIC_OK = all(r == 0 for r in res_pe + res_ph) and all(ok30) and all(ok44)
claims.exact("symbolic_transcription_checks", bool(SYMBOLIC_OK), structural=True,
             note="(32)-(33), (36)-(37) residuals zero; series (30) (with alpha in the exponential of its z^2 term, where p. 193 prints a) and (44) coefficients match")
print("PE (32)-(33) residuals in (18)-(19) at gamma = 0:", res_pe)
print("PH (36)-(37) residuals in (34)-(35):", res_ph)
print("series (30): coefficients of x and x^2 match, with alpha in the z^2 term where p. 193 prints a:", ok30)
print("series (44): printed eta and eta^2 coefficients reproduced:", ok44)

# %%
# Fresh bed (C = 0, exact y = exp(-x)): spatial accuracy, and the outlet face.
NF = (100, 200, 400, 800)
VARIANTS = (("first-order upwind", dict(limiter=None, outlet="outflow")),
            ("van Leer, outlet face = last cell ({'outflow': True})", dict(outlet="outflow")),
            ("van Leer, outlet zero gradient ({'a': 1, 'b': 0, 'd': 0})", dict(outlet="zero_gradient")),
            ("van Leer, outlet face linearly extrapolated", dict()))
FRESH = {}
for label, kw in VARIANTS:
    errs = []
    for n in NF:
        bed = Bed("PE", n=n, **kw)
        errs.append(np.abs(bed.solve_y(np.zeros(n)) - np.exp(-bed.x_c)).max())
    FRESH[label] = (errs, [np.log2(errs[i] / errs[i + 1]) for i in range(len(NF) - 1)])
LAB_X = VARIANTS[-1][0]
claims.value("fresh_bed_maxerr_n200", FRESH[LAB_X][0][1])
claims.bound("fresh_bed_order_min", min(FRESH[LAB_X][1]), min=1.9, max=2.1, basis="theory",
             note="second-order face values everywhere, the outlet face included")
for label, _ in VARIANTS[:-1]:
    brk(label, "fresh_bed_maxerr_n200", FRESH[label][0][1])
    brk(label, "fresh_bed_order_min", min(FRESH[label][1]))

bed = Bed("PE", n=200)
y_fresh = bed.solve_y(np.zeros(200))
EXACT_OUT = np.exp(-2.0)
OUT_ZG = float(np.ravel(compute_boundary_values(y_fresh.reshape(-1, 1), bed.x_f, bed.x_c,
                                                (bed.bc[0], {"a": 1.0, "b": 0.0, "d": 0.0}))[2])[0])
claims.value("outlet_read_err_extrapolated_face", abs(bed.outlet_value(y_fresh) - EXACT_OUT))
claims.value("outlet_read_err_boundary_values", abs(OUT_ZG - EXACT_OUT))
claims.value("outlet_read_err_last_cell", abs(y_fresh[-1] - EXACT_OUT))
_b_out = Bed("PE", n=200, outlet="outflow")
_y_out = _b_out.solve_y(np.zeros(200))
brk("outlet read from Bed(outlet='outflow'): compute_boundary_values gives the last cell",
    "outlet_read_err_extrapolated_face", abs(_b_out.outlet_value(_y_out) - EXACT_OUT))
_b100 = Bed("PE", n=100)
_y100 = _b100.solve_y(np.zeros(100))
brk("100 cells instead of 200", "outlet_read_err_last_cell", abs(_y100[-1] - EXACT_OUT))
brk("100 cells instead of 200", "outlet_read_err_boundary_values",
    abs(float(np.ravel(compute_boundary_values(_y100.reshape(-1, 1), _b100.x_f, _b100.x_c,
                                               (_b100.bc[0], {"a": 1.0, "b": 0.0, "d": 0.0}))[2])[0])
        - EXACT_OUT))

rows = "\n".join(f"| {lab} | {e[1]:.1e} | {', '.join(f'{o:.2f}' for o in o_)} |"
                 for lab, (e, o_) in FRESH.items())
display(Markdown(f"""
Fresh-bed spatial accuracy (exact $y = e^{{-x}}$), max-norm at $n = 200$ and the
observed orders over $n = {NF[0]}, {NF[1]}, {NF[2]}, {NF[3]}$:

| scheme | max error ($n = 200$) | observed orders |
|---|---|---|
{rows}

Both outlet dictionaries make the last few cells first order, and with them the maximum error;
farther upstream the scheme stays second order. The outlet cell carries an $O(h)$ error, whether its face takes the cell value or the zero-gradient reconstruction. With the
outlet face extrapolated, the scheme is second order. **Reading the outlet** (exact
$y(L) = e^{{-2}}$, $n = 200$): the last cell centre is off by
{claims['outlet_read_err_last_cell']:.1e}, `compute_boundary_values` under the zero-gradient
dict by {claims['outlet_read_err_boundary_values']:.1e} (it evaluates the bc it is given, and
that bc is the biased ingredient), and the face the bed transports, the linear extrapolation,
by {claims['outlet_read_err_extrapolated_face']:.1e}. All outlet numbers on this page are that
face value.
"""))

# %%
# The two routes to the same discrete equations at frozen coke: newton with the exact
# ConvFluxTVD Jacobian, and deferred-correction sweeps from the upwind start.
FROZEN = []
for n in (50, 200, 800):
    bn, bd = Bed("PE", n=n), Bed("PE", n=n, route="deferred", tol=1e-13)
    for T in (0.0, 2.0, 5.0):
        C = pe_exact(bn.x_c, T)[1]
        yn = bn.solve_y(C)
        yd = bd.solve_y(C, y0=np.ones(n))          # sweeps from a flat start
        FROZEN.append((n, T, bn.last_nit, bd.last_nit, np.abs(yn - yd).max()))
claims.bound("frozen_newton_vs_deferred", max(r[4] for r in FROZEN), max=1e-11, basis="tolerance",
             note="newton step tol 1e-12, sweeps until the largest change is below 1e-13")
claims.bound("frozen_deferred_sweeps_max", max(r[3] for r in FROZEN), max=60, basis="chosen",
             note="geometric convergence of the sweeps from a flat start, no stall")
bd1 = Bed("PE", n=200, route="deferred", tol=np.inf)    # a single sweep
brk("deferred correction stopped after one sweep (tol = inf)", "frozen_newton_vs_deferred",
    np.abs(bd1.solve_y(np.zeros(200), y0=np.ones(200)) - Bed("PE", n=200).solve_y(np.zeros(200))).max())
_bmm = Bed("PE", n=200, route="deferred", tol=1e-13, limiter=minmod)
try:
    _bmm.solve_y(np.zeros(200), y0=np.ones(200))
    _sw_mm = _bmm.last_nit
except SolveFailed:
    _sw_mm = _bmm.last_sweeps       # the sweep budget spent without settling, a lower bound
brk("minmod limiter in the sweeps (Bed(..., limiter=minmod))", "frozen_deferred_sweeps_max", _sw_mm)
print(f"{'n':>5} {'T':>4} {'newton iterations':>18}   deferred sweeps and route gap")
for n, T, ni, nd, gap in FROZEN:
    print(f"{n:5d} {T:4.1f} {ni:18d}   (here {nd} sweeps, gap {gap:.0e})")
print(f"the two routes agree to below 1e-11 (here {claims['frozen_newton_vs_deferred']:.0e}); "
      f"the sweeps converge in fewer than 60 (here {claims['frozen_deferred_sweeps_max']:.0f})")

# %% [markdown]
# Both routes reach the same discrete solution. The van Leer deferred correction
# converges here, as pitfall P10 reports for smooth steady 1-D profiles; it can stall where a
# flat profile bends, as behind an inlet in 2-D: on this pure-convection, monotone profile the sweeps contract steadily
# (the minmod row of the break table shows a limiter for which they do not settle
# within 300 sweeps). The production route is `newton`, which converges in a few
# iterations and reports success; the sweeps stay as the check.

# %% [markdown]
# ## Results
#
# Everything the paper drew, recomputed exactly, plus two things it does not
# give: the error of its own approximations (it prints one, "within 5 per cent" for $\gamma = 0$), and the assay error at which the
# slope of the coke profile can still be seen.

# %%
# The paper's Figs. 1-3, recomputed from the exact solutions (nothing digitised).
fig, ax = plt.subplots(3, 2, figsize=(9.0, 9.6))
xdepths = [0.5, 1.0, 1.5, 2.0]
shade = plt.cm.Blues(np.linspace(0.45, 0.95, 4))
greens = plt.cm.Greens(np.linspace(0.45, 0.95, 6))
oranges = plt.cm.Oranges(np.linspace(0.4, 0.95, 5))
xg = np.linspace(0, 2, 200)

Tg = np.linspace(0, 4, 300)
for xd, c in zip(xdepths, shade):
    ax[0, 0].plot(Tg, pe_exact(xd, Tg)[0], color=c, lw=2)
    ax[0, 0].annotate(f"$az$={xd}", (0.05, pe_exact(xd, 0.0)[0]), xytext=(4, -2),
                      textcoords="offset points", fontsize=8, color=c)
for Tv, c in zip([1, 2, 3, 4], shade):
    ax[0, 1].plot(xg, pe_exact(xg, Tv)[1], color=c, lw=2)
    ax[0, 1].annotate(f"{Tv}", (xg[60], pe_exact(xg[60], Tv)[1]), xytext=(0, 3),
                      textcoords="offset points", fontsize=8, color=c)
ax[0, 0].set(title="Fig. 1(a) recomputed: PE, $y$ vs $\\alpha b\\eta$", xlabel="$\\alpha b \\eta$", ylabel="$y$")
ax[0, 1].set(title="Fig. 1(b) recomputed: PE coke profiles ($\\alpha b\\eta$ labelled)",
             xlabel="$az$", ylabel="$\\alpha c$")

Tg = np.linspace(0, 20, 300)
for xd, c in zip(xdepths, oranges):
    ax[1, 0].plot(Tg, ph_exact(xd, Tg)[0], color=c, lw=2)
    ax[1, 0].annotate(f"$az$={xd}", (0.25, ph_exact(xd, 0.0)[0]), xytext=(4, -2),
                      textcoords="offset points", fontsize=8, color=c)
for Tv, c in zip([1, 3, 8, 15, 20], oranges):
    ax[1, 1].plot(xg, ph_exact(xg, Tv)[1], color=c, lw=2)
    ax[1, 1].annotate(f"{Tv}", (xg[100], ph_exact(xg[100], Tv)[1]), xytext=(0, 3),
                      textcoords="offset points", fontsize=8, color=c)
ax[1, 0].set(title="Fig. 2(a) recomputed: PH, $y$ vs $Kb\\eta$", xlabel="$Kb\\eta$", ylabel="$y$")
ax[1, 1].set(title="Fig. 2(b) recomputed: PH coke profiles ($Kb\\eta$ labelled)",
             xlabel="$az$", ylabel="$Kc$")

Tg = np.linspace(0.001, 10, 240)
yce_hist, _ = ce_exact(xdepths, Tg)
for i, (xd, c) in enumerate(zip(xdepths, greens)):
    ax[2, 0].plot(Tg, yce_hist[i], color=c, lw=2)
    ax[2, 0].annotate(f"$az$={xd}", (0.12, yce_hist[i, 0]), xytext=(4, -2),
                      textcoords="offset points", fontsize=8, color=c)
Tvals_ce = [1, 2, 3, 5, 7, 10]
_, Cce_prof = ce_exact(xg, Tvals_ce)
for j, (Tv, c) in enumerate(zip(Tvals_ce, greens)):
    ax[2, 1].plot(xg, Cce_prof[:, j], color=c, lw=2)
    ax[2, 1].annotate(f"{Tv}", (xg[-1], Cce_prof[-1, j]), xytext=(3, 0),
                      textcoords="offset points", fontsize=8, color=c)
ax[2, 0].set(title="Fig. 3(a) recomputed: CE, $y$ vs $\\alpha b\\eta$", xlabel="$\\alpha b \\eta$", ylabel="$y$")
ax[2, 1].set(title="Fig. 3(b) recomputed (exact, not the paper's eqs. 46+49)",
             xlabel="$az$", ylabel="$\\alpha c$")
for a in ax.ravel():
    a.grid(alpha=0.25)
fig.suptitle("The paper's six solution figures, recomputed from the printed equations "
             "at the printed parameter values", y=1.0)
fig.tight_layout()
plt.show()
print("Parallel profiles DESCEND from the inlet; consecutive profiles ASCEND from exactly zero "
      "at the inlet (pure feed carries no product, so no consecutive coke forms at z = 0).")

# %% [markdown]
# **Fig. 4 and the Voorhies exponents.** The paper computed
# $\bar c$ by graphical integration of Figs. 1-3 and compared the slopes of the
# curves in a log-log plot (Fig. 4, $\alpha b\eta$ or $Kb\eta$ from 1 to 10). Here $\bar c$ is a Simpson integral of the exact
# solutions, and the local exponent is computed without a difference quotient:
# $\mathrm{d}\ln\bar c/\mathrm{d}\ln T = T\,\bar c\,'(T)/\bar c$, where
# $\bar c\,'$ is the bed average of the coke rate ($y$ for PE, $y\,e^{-C}$ for PE2,
# $y/(1+W)$ for PH, $1-y$ for CE). Every crossing below is root-found on that exponent.

# %%
T_GRID = np.geomspace(0.05, 40.0, 240)
CB, SL = {}, {}
for mech in ("PE", "PH", "CE"):
    for aL in (1, 2):
        CB[(mech, aL)], SL[(mech, aL)] = cbar_slope(mech, aL, T_GRID)


def slope(mech, aL, T):
    """The exact local Voorhies exponent at one time."""
    return float(cbar_slope(mech, aL, [T])[1][0])


W_LO, W_HI = 1.0, 31.6                   # this page's window; the curves of the paper's Fig. 4 stop at 10


def window_extrema(mech, aL=2):
    """Smallest and largest exponent on this page's window: a scan, refined on the curve."""
    Ts = np.geomspace(W_LO, W_HI, 200)
    s = cbar_slope(mech, aL, Ts)[1]
    out = []
    for sign, i in ((1.0, int(np.argmin(s))), (-1.0, int(np.argmax(s)))):
        if 0 < i < Ts.size - 1:
            r = minimize_scalar(lambda lt: sign * slope(mech, aL, np.exp(lt)),
                                bounds=(np.log(Ts[i - 1]), np.log(Ts[i + 1])), method="bounded",
                                options={"xatol": 1e-10})
            out.append((sign * r.fun, float(np.exp(r.x))))
        else:
            out.append((float(s[i]), float(Ts[i])))         # an extremum at the window's edge
    return out


EXT = {m: window_extrema(m) for m in ("PE", "PE2", "PH", "CE")}
T_LOW = T_GRID[0]
claims.value("slope_low_T_all", np.mean([SL[k][0] for k in SL]), rtol=1e-6,
             note="mean of the six exponents at T = 0.05")
brk("exponent read at T = 1 instead of 0.05", "slope_low_T_all",
    np.mean([slope(m, a, 1.0) for m in ("PE", "PH", "CE") for a in (1, 2)]))
for mech in ("PE", "PH", "CE"):
    (lo, t_lo), (hi, t_hi) = EXT[mech]
    claims.value(f"{mech.lower()}_slope_min_aL2", lo, rtol=1e-6)
    claims.value(f"{mech.lower()}_slope_max_aL2", hi, rtol=1e-6)
_swap = {"PE": "PH", "PH": "CE", "CE": "PE"}
for mech in ("PE", "PH", "CE"):
    (lo, _), (hi, _) = EXT[_swap[mech]]
    brk(f"{_swap[mech]} cbar read as {mech} (mechanism swapped)", f"{mech.lower()}_slope_min_aL2", lo)
    brk(f"{_swap[mech]} cbar read as {mech} (mechanism swapped)", f"{mech.lower()}_slope_max_aL2", hi)
claims.value("ph_slope_at_T10_aL2", slope("PH", 2, 10.0), rtol=1e-6)
claims.value("ph_slope_at_T10_aL1", slope("PH", 1, 10.0), rtol=1e-6)
claims.value("ce_slope_at_T4_aL2", slope("CE", 2, 4.0), rtol=1e-6)
brk("PE cbar read as CE (mechanism swapped)", "ce_slope_at_T4_aL2", slope("PE", 2, 4.0))
brk("PE cbar read as PH (mechanism swapped)", "ph_slope_at_T10_aL2", slope("PE", 2, 10.0))
brk("PE cbar read as PH (mechanism swapped)", "ph_slope_at_T10_aL1", slope("PE", 1, 10.0))
CROSS = {}
for aL in (1, 2):
    r = find_roots(lambda T: slope("CE", aL, T) - 0.5, 1.0, 40.0, n_scan=40, log=True, xtol=1e-10)
    CROSS[aL] = r["roots"]
claims.exact("ce_slope_crosses_05_once", len(CROSS[1]) == 1 and len(CROSS[2]) == 1,
             note="one sign change of exponent - 0.5 on T in [1, 40] at aL = 1 and 2")
brk("PH exponent searched for 0.5 instead of CE (it does not reach it on [1, 40])",
    "ce_slope_crosses_05_once",
    len(find_roots(lambda T: slope("PH", 2, T) - 0.5, 1.0, 40.0, n_scan=40, log=True)["roots"]) == 1)
claims.value("ce_slope_cross_05_T_aL2", CROSS[2][0], rtol=1e-6)
claims.value("ce_slope_cross_05_T_aL1", CROSS[1][0], rtol=1e-6)
brk("crossing of 0.6 located instead of 0.5", "ce_slope_cross_05_T_aL2",
    find_roots(lambda T: slope("CE", 2, T) - 0.6, 1.0, 40.0, n_scan=40, log=True)["roots"][0])
brk("crossing of 0.6 located instead of 0.5", "ce_slope_cross_05_T_aL1",
    find_roots(lambda T: slope("CE", 1, T) - 0.6, 1.0, 40.0, n_scan=40, log=True)["roots"][0])
claims.value("ph_slope_asymptote_check_T1e4", slope("PH", 2, 1e4), rtol=1e-6)
brk("PH exponent read at T = 1e3 instead of 1e4", "ph_slope_asymptote_check_T1e4", slope("PH", 2, 1e3))
CE_038 = find_roots(lambda T: slope("CE", 2, T) - PRINTED.loc["voorhies_n_low", "printed_value"],
                    5.0, 100.0, n_scan=40, log=True)["roots"]

# the quoted measured exponents against the window's range of each mechanism
NQ = PRINTED.loc[["voorhies_n_low", "voorhies_n_high", "n_rudershausen_watson", "n_tyuryaev",
                  "n_wilson_denherder"], "printed_value"].to_numpy(float)
REACH = {}
for mech in ("PE", "PH", "CE"):
    (lo, _), (hi, _) = EXT[mech]
    inside = (NQ >= lo) & (NQ <= hi)
    margin = float(np.min(np.minimum(np.abs(NQ - lo), np.abs(NQ - hi))))
    REACH[mech] = int(inside.sum())
    claims.exact(f"voorhies_reachable_{mech}", REACH[mech], margin=margin, min_margin=1e-6,
                 note="quoted exponents inside [min, max] of the exponent on T = 1 to 31.6")
(_phlo, _), (_phhi, _) = EXT["PH"]
assert set(NQ[(NQ >= _phlo) & (NQ <= _phhi)]) == set(np.sort(NQ)[NQ.size - REACH["PH"]:]), \
    "the exponents that PH reaches are the upper ones"       # the page's text says 'the upper three'
for mech in ("PE", "PH", "CE"):
    (lo, _), (hi, _) = EXT[_swap[mech]]
    brk(f"{_swap[mech]} exponent range used for {mech}", f"voorhies_reachable_{mech}",
        int(((NQ >= lo) & (NQ <= hi)).sum()))

# PE2: parallel, exponential, the coking reaction deactivated as well (p. 192, not solved there).
# The exponent from the ODE in x (pe2_exact), and from the pymrm bed marched in T.
claims.value("pe2_slope_T1", slope("PE2", 2, W_LO), rtol=1e-6)
claims.value("pe2_slope_T316", slope("PE2", 2, W_HI), rtol=1e-6)
for name, T in (("pe2_slope_T1", W_LO), ("pe2_slope_T316", W_HI)):
    brk("coking reaction not deactivated (PE for PE2)", name, slope("PE", 2, T))


def pe2_time_at(n, aL=2):
    """Coking time at which the PE2 exponent has fallen to n."""
    return find_roots(lambda T: slope("PE2", aL, T) - n, 1.0, 100.0, n_scan=30, log=True, xtol=1e-10)["roots"][0]


PE2_T = {float(q): pe2_time_at(q) for q in NQ}
claims.value("pe2_T_at_exponent_070", PE2_T[float(NQ.max())], rtol=1e-6)
claims.value("pe2_T_at_exponent_038", PE2_T[float(NQ.min())], rtol=1e-6)
brk("aL = 1 instead of 2", "pe2_T_at_exponent_070", pe2_time_at(NQ.max(), aL=1))
brk("aL = 1 instead of 2", "pe2_T_at_exponent_038", pe2_time_at(NQ.min(), aL=1))


def reach(lo, hi):
    return int(((NQ >= lo) & (NQ <= hi)).sum())


(pe2_lo, _), (pe2_hi, _) = EXT["PE2"]
REACH["PE2"] = reach(pe2_lo, pe2_hi)
claims.exact("voorhies_reachable_PE2", REACH["PE2"],
             margin=float(np.min(np.minimum(np.abs(NQ - pe2_lo), np.abs(NQ - pe2_hi)))), min_margin=1e-6,
             note="quoted exponents inside [min, max] of the exponent on T = 1 to 31.6")
brk("coking reaction not deactivated (PE for PE2)", "voorhies_reachable_PE2", REACH["PE"])
REACH10 = {m: reach(*sorted((slope(m, 2, 1.0), slope(m, 2, 10.0)))) for m in ("PE2", "PH", "CE")}


def pe2_bed(**kw):
    """The pymrm bed marched to T = 31.6: largest error in C at T = 1 and 31.6, exponent gap to the ODE."""
    b = Bed("PE", n=200, **kw)
    rec = b.march(W_HI, 316, record_T=[W_LO, W_HI])
    err = gap = 0.0
    for T, (y, C) in rec.items():
        C_ref = pe2_exact(b.x_c, [T])[1][:, 0]
        err = max(err, np.abs(C - C_ref).max())
        gap = max(gap, abs(T * b.coke_rate(C, y).mean() / C.mean() - slope("PE2", 2, T)))
    return float(err), float(gap)


PE2_BED, PE2_BAD = pe2_bed(coking_deactivated=True), pe2_bed()
claims.value("pe2_bed_maxerr_C_n200", PE2_BED[0])
claims.bound("pe2_bed_exponent_gap", PE2_BED[1], max=1e-4, basis="chosen",
             note="bed (200 cells, 316 steps) against the ODE in x, at T = 1 and 31.6; 1e-4 is a "
                  "hundredth of the last digit quoted")
brk("coking reaction not deactivated (Bed without coking_deactivated=True)", "pe2_bed_maxerr_C_n200", PE2_BAD[0])
brk("coking reaction not deactivated (Bed without coking_deactivated=True)", "pe2_bed_exponent_gap", PE2_BAD[1])

# Fig. 4 itself: log10 of the average coke at 10 and the slope of the chord from 10^0.5 to 10,
# for the exact curves and for the average of the large-eta approximation (46)+(49)
CHORD = (np.sqrt(10.0), 10.0)


def log_and_chord(cbar_of_T):
    lo, hi = (float(np.log10(cbar_of_T(T))) for T in CHORD)
    return hi, (hi - lo) / 0.5


FIG4 = {(m, aL): log_and_chord(lambda T: cbar_slope(m, aL, [T])[0][0])
        for m in ("PE", "PH", "CE") for aL in (1, 2)}
FIG4_PATCH = {aL: log_and_chord(lambda T: patch_cbar(aL, T)) for aL in (1, 2)}
FIG4_BAD = log_and_chord(lambda T: patch_cbar(2, T, depth=lambda x: 200.0 * x))
# my readings of the printed Fig. 4 (p. 198, 600 ppi): log at 10 (+-0.01), chord (+-0.03)
FIG4_READ = {("CE", 2): (0.32, 0.51), ("CE", 1): (0.21, 0.61), ("PH", 2): (0.45, 0.80), ("PH", 1): (0.51, 0.70)}
claims.bound("fig4_ce_read_vs_patch_gap", max(abs(FIG4_READ["CE", aL][0] - FIG4_PATCH[aL][0]) for aL in (1, 2)),
             max=0.025, basis="tolerance",
             note="the reading error of 0.01 in the logarithm, plus the width of the plotted line")
brk("readings compared with the exact solution instead of (46)+(49)", "fig4_ce_read_vs_patch_gap",
    max(abs(FIG4_READ["CE", aL][0] - FIG4["CE", aL][0]) for aL in (1, 2)))
claims.bound("fig4_ce_exact_above_read", min(FIG4["CE", aL][0] - FIG4_READ["CE", aL][0] for aL in (1, 2)),
             min=0.10, basis="tolerance",
             note="exact minus printed curve in the logarithm at 10, smaller of aL = 1 and 2")
brk("readings compared with (46)+(49) instead of the exact solution", "fig4_ce_exact_above_read",
    min(FIG4_PATCH[aL][0] - FIG4_READ["CE", aL][0] for aL in (1, 2)))
claims.value("fig4_ce_log_cbar_T10_exact", FIG4["CE", 2][0], rtol=1e-6)
claims.value("fig4_ce_chord_exact", FIG4["CE", 2][1], rtol=1e-6)
claims.value("fig4_ce_log_cbar_T10_patch", FIG4_PATCH[2][0], rtol=1e-6)
claims.value("fig4_ce_chord_patch", FIG4_PATCH[2][1], rtol=1e-6)
claims.value("fig4_ph_chord_aL1", FIG4["PH", 1][1], rtol=1e-6)
claims.value("fig4_ph_chord_aL2", FIG4["PH", 2][1], rtol=1e-6)
brk("PE cbar read as CE (mechanism swapped)", "fig4_ce_log_cbar_T10_exact", FIG4["PE", 2][0])
brk("PE cbar read as CE (mechanism swapped)", "fig4_ce_chord_exact", FIG4["PE", 2][1])
brk("eq. (49) with 200 az for az", "fig4_ce_log_cbar_T10_patch", FIG4_BAD[0])
brk("eq. (49) with 200 az for az", "fig4_ce_chord_patch", FIG4_BAD[1])
brk("PE cbar read as PH (mechanism swapped)", "fig4_ph_chord_aL1", FIG4["PE", 1][1])
brk("PE cbar read as PH (mechanism swapped)", "fig4_ph_chord_aL2", FIG4["PE", 2][1])

# space-time claim (Sec. 7a): cbar against aL at T = 5, exactly at T = 5
ST = {m: (float(cbar_slope(m, 1, [5.0])[0][0]), float(cbar_slope(m, 2, [5.0])[0][0]))
      for m in ("PE", "PH", "CE")}
T_NEAR = float(T_GRID[np.argmin(np.abs(T_GRID - 5.0))])
for m in ("PE", "PH", "CE"):
    for i, aL in enumerate((1, 2)):
        name = f"spacetime_{m.lower()}_cbar_aL{aL}_T5"
        claims.value(name, ST[m][i], rtol=1e-6)
        brk(f"cbar read at the grid point nearest T = 5 (T = {T_NEAR:.3f})", name,
            float(cbar_slope(m, aL, [T_NEAR])[0][0]))
for m in ("PE", "PH", "CE"):
    d = ST[m][1] - ST[m][0]
    claims.exact(f"spacetime_{m.lower()}_increases", bool(d > 0), margin=abs(d) / ST[m][0], min_margin=1e-6)
    brk(f"aL = 0.5 in place of aL = 2 ({m})", f"spacetime_{m.lower()}_increases",
        bool(float(cbar_slope(m, 0.5, [5.0])[0][0]) - ST[m][0] > 0))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 4.0))
for (m, aL), v in CB.items():
    a1.loglog(T_GRID, v, color=COL[m], lw=2, ls="-" if aL == 2 else "--")
for m in ("PE", "PH", "CE"):
    a1.annotate(m, (30, np.interp(30, T_GRID, CB[(m, 2)])), color=COL[m], fontsize=9,
                fontweight="bold", xytext=(4, 0), textcoords="offset points")
a1.set(xlabel=r"$\alpha b\eta$ or $Kb\eta$", ylabel=r"$\alpha\bar c$ or $K\bar c$",
       title="Fig. 4 recomputed exactly (solid $aL=2$, dashed $aL=1$)")
a1.grid(alpha=0.25, which="both")
for (m, aL), v in SL.items():
    a2.semilogx(T_GRID, v, color=COL[m], lw=2, ls="-" if aL == 2 else "--")
a2.semilogx(T_GRID, cbar_slope("PE2", 2, T_GRID)[1], color=COL["PE2"], lw=2, ls="-.")
a2.annotate("PE2: coking\nalso deactivated", (0.06, 0.78), color=COL["PE2"], fontsize=9)
a2.axhline(1.0, color="0.6", lw=0.8)
a2.axhline(0.5, color="0.6", lw=0.8)
a2.axvspan(W_LO, W_HI, color="0.9", zorder=0)
for m, Tp in (("CE", PRINTED.loc["slope_ce_half_at", "printed_value"]),
              ("PH", PRINTED.loc["slope_ph_half_at", "printed_value"])):
    a2.plot([Tp], [0.5], "v", color=COL[m], ms=7)
    a2.annotate(f"printed:\n{m}=0.5 here", (Tp, 0.47), fontsize=8,
                color=COL[m], ha="right" if m == "CE" else "left", va="top")
for m in ("PE", "PH", "CE"):
    a2.annotate(m, (35, SL[(m, 2)][-1]), color=COL[m], fontsize=9, fontweight="bold")
a2.set(xlabel=r"$\alpha b\eta$ or $Kb\eta$", ylabel=r"d$\,\ln\bar c\,$/d$\,\ln T$",
       ylim=(0.2, 1.4), title="the exact local Voorhies exponent (grey: 1 to 31.6)")
a2.grid(alpha=0.25)
fig.tight_layout()
plt.show()

(pe_lo, _), (pe_hi, _) = EXT["PE"]
(ph_lo, ph_lo_T), (ph_hi, ph_hi_T) = EXT["PH"]
(ce_lo, ce_lo_T), (ce_hi, ce_hi_T) = EXT["CE"]
display(Markdown(f"""
**Printed slope claims against the exact exponent** ($aL = 2$ unless stated):

| printed claim (Sec. 7a) | printed | computed exactly |
|---|---|---|
| all three mechanisms: slope at low $T$ | {PRINTED.loc['slope_pe', 'printed_value']:.1f} | {claims['slope_low_T_all']:.4f} (mean over the six curves at $T = {T_LOW:g}$; the limit is 1, since $c \\propto T$ uniformly on a fresh bed) |
| PE "always approximately 1.0" | ~{PRINTED.loc['slope_pe', 'printed_value']:.1f} | {pe_lo:.3f} to {pe_hi:.3f} for $T$ = {W_LO:g} to {W_HI:g}, always *above* 1; the printed PE line has a slope of about 1.3 between 1 and 3.16 (my reading) |
| CE "0.5 as $\\alpha b\\eta$ approaches 4 and beyond" | 0.5 at {PRINTED.loc['slope_ce_half_at', 'printed_value']:g} | {claims['ce_slope_at_T4_aL2']:.3f} at $T = 4$; the exponent has **no plateau**: it crosses 0.5 once, at $T = {claims['ce_slope_cross_05_T_aL2']:.2f}$ ({claims['ce_slope_cross_05_T_aL1']:.2f} at $aL = 1$), and keeps falling (asymptotically $\\bar c \\sim 2\\ln T$, exponent $\\to 0$) |
| PH "approaches 0.5 at about 10" | 0.5 at {PRINTED.loc['slope_ph_half_at', 'printed_value']:g} | {claims['ph_slope_at_T10_aL2']:.3f} at $T = 10$ ({claims['ph_slope_at_T10_aL1']:.3f} at $aL = 1$). 0.5 **is** the asymptote ($\\bar c \\sim s \\sim \\sqrt{{2T}}$: {claims['ph_slope_asymptote_check_T1e4']:.3f} at $T = 10^4$) but far from reached at 10 |

The low-$T$ limits reproduce, and "approximately 1.0" for PE is loose. The two printed **onset values do
not agree with the exact exponents**:

| Fig. 4 (p. 198) | $\\log_{{10}}$ of $\\alpha\\bar c$ or $K\\bar c$ at 10: printed curve, my reading | (46)+(49) | exact | slope from 3.16 to 10: printed curve, my reading | (46)+(49) | exact |
|---|---|---|---|---|---|---|
| CE, $aL = 2$ | {FIG4_READ['CE', 2][0]:.2f} | {FIG4_PATCH[2][0]:.3f} | {FIG4['CE', 2][0]:.3f} | {FIG4_READ['CE', 2][1]:.2f} | {FIG4_PATCH[2][1]:.2f} | {FIG4['CE', 2][1]:.2f} |
| CE, $aL = 1$ | {FIG4_READ['CE', 1][0]:.2f} | {FIG4_PATCH[1][0]:.3f} | {FIG4['CE', 1][0]:.3f} | {FIG4_READ['CE', 1][1]:.2f} | {FIG4_PATCH[1][1]:.2f} | {FIG4['CE', 1][1]:.2f} |
| PH, $aL = 2$ | {FIG4_READ['PH', 2][0]:.2f} | | {FIG4['PH', 2][0]:.3f} | {FIG4_READ['PH', 2][1]:.2f} | | {FIG4['PH', 2][1]:.2f} |
| PH, $aL = 1$ | {FIG4_READ['PH', 1][0]:.2f} | | {FIG4['PH', 1][0]:.3f} | {FIG4_READ['PH', 1][1]:.2f} | | {FIG4['PH', 1][1]:.2f} |

(Readings: $\\pm 0.01$ in the logarithm, $\\pm 0.03$ in the slope.) The low consecutive slope comes from the
approximation (46)+(49), not from reading the graph: Fig. 4 was integrated from Fig. 3, whose large-$\\eta$
curves are (46)+(49), and the printed CE curves lie within {claims['fig4_ce_read_vs_patch_gap']:.2f} of that approximation and at least
{claims['fig4_ce_exact_above_read']:.2f} below the exact solution (both in the logarithm at 10, my readings $\\pm 0.01$). For
the hyperbolic case the printed curves agree with the exact ones and have a slope of 0.7 to 0.8 there; why
the text says 0.5 at about 10 is not known.

**The Voorhies comparison.** The paper quotes measured exponents
$n$ = {NQ[0]:g}-{NQ[1]:g} (Voorhies, gas-oil cracking), {NQ[2]:g} (cyclohexane), {NQ[3]:g}
($n$-butane), {NQ[4]:g} (reforming), and claims its mechanisms "lead to results that lie in
the range of the quoted experimental data". The exact exponent for $aL = 2$ and $T$ from {W_LO:g} to
{W_HI:g} (the curves in the paper's Fig. 4 stop at 10):

| case | exponent, $T$ = {W_LO:g} to {W_HI:g} | quoted exponents reached, of 5 | reached by $T = 10$ |
|---|---|---|---|
| PE, coking reaction not deactivated (the paper's choice) | {pe_lo:.3f}-{pe_hi:.3f} | {REACH['PE']} | {REACH['PE']} |
| PE2, coking reaction deactivated as well | {pe2_lo:.3f}-{pe2_hi:.3f} | {REACH['PE2']} | {REACH10['PE2']} |
| PH, coking reaction deactivated (the paper's choice) | {ph_lo:.3f}-{ph_hi:.3f} | {REACH['PH']} | {REACH10['PH']} |
| CE, coking reaction not deactivated (the paper's choice) | {ce_lo:.3f}-{ce_hi:.3f} | {REACH['CE']} | {REACH10['CE']} |

PE2 is the option that the paper names on p. 192 and does not solve. Its exponent falls to
{NQ.max():.2f} at $T = {claims['pe2_T_at_exponent_070']:.1f}$ and to {NQ.min():g} at
$T = {claims['pe2_T_at_exponent_038']:.0f}$; CE reaches {NQ.min():g} only at $T = {CE_038[0]:.1f}$. The pymrm bed
marched to $T$ = {W_HI:g} (200 cells, 316 steps) gives the same PE2 exponents to below 1e-4
(here {claims['pe2_bed_exponent_gap']:.0e}) and the same coke to {claims['pe2_bed_maxerr_C_n200']:.1e}.
The quoted exponents therefore do not separate parallel from consecutive coking. The upper {REACH['PH']} do not
separate the exponential from the hyperbolic law either; the lowest, {NQ.min():g}, lies below the 0.5 to which the PH
exponent falls. With the exponential law, the parallel cases stay above 1 or pass all five according to
whether the coking reaction is itself deactivated. The five experiments themselves were not consulted for this page.

**The space-time claim reproduces**: at $T = 5$, going from $aL = 1$ to $aL = 2$ moves
$\\bar c$ from {ST['PE'][0]:.3f} to {ST['PE'][1]:.3f} (PE, decreases) and {ST['PH'][0]:.3f} to
{ST['PH'][1]:.3f} (PH, decreases) but {ST['CE'][0]:.3f} to {ST['CE'][1]:.3f} (CE, increases):
the signs of Sec. 7(a) for runs at two space times, exact. The paper does not expect them to identify the mechanism in
practice: both routes may act, and in situ regeneration is probably "not sensitive enough" to reveal a profile from
data at different space times (pp. 199-200).
"""))

# %% [markdown]
# **Fig. 5 and the travelling hot spot.** The ridge of the rate surface
# $r' = y e^{-C}$ (eqs. 53-54) has a closed form the paper does not print.
# Setting $\mathrm{d}\ln r'/\mathrm{d}x = 0$ in eq. (54) gives $e^x = e^T - 1$
# exactly, so $x^{\ast}(T) = \ln(e^T - 1) \to T$: the locus of maximum rate (and
# maximum heat release) enters the bed at $T = \ln 2$ and travels at the speed
# $\mathrm{d}x^{\ast}/\mathrm{d}T = e^T/(e^T - 1)$: 2 at the inlet, 1.14 at the outlet
# of a bed of $aL = 2$, and 1 (that is, $\mathrm{d}z^{\ast}/\mathrm{d}\eta = \alpha b/a$)
# only for large $T$. The rate on the ridge is $(1 + 1/(e^T - 1))/4 \to 1/4$ of the
# fresh inlet rate. This holds for the parallel-exponential case with the coking
# reaction not deactivated. In the parallel-hyperbolic case the rate is
# $W/[s(1+W)]$, which falls along the bed because $W$ does, and in the consecutive
# case $y$ and $e^{-C}$ both fall along the bed: in both the maximum stays at the
# inlet (computed below).

# %%
Tg = np.linspace(0.01, 3.0, 320)
xgs = np.linspace(0.0, 2.5, 320)
Xm, Tm = np.meshgrid(xgs, Tg)
y_s5, C_s5 = pe_exact(Xm, Tm)
Rp = y_s5 * np.exp(-C_s5)
fig, axf = plt.subplots(figsize=(6.8, 4.2))
cf = axf.contourf(Xm, Tm, Rp, levels=14, cmap="Blues")
fig.colorbar(cf, label="$r' = y\\,e^{-\\alpha c}$")
Tr = Tg[Tg > np.log(2) + 1e-9]
axf.plot(np.log(np.expm1(Tr)), Tr, color="#B2182B", lw=2.2, label="ridge $x^*=\\ln(e^T-1)$ (closed form)")
axf.set(xlabel="$az$", ylabel="$\\alpha b\\eta$", xlim=(0, 2.5),
        title="Fig. 5 recomputed: the travelling locus of maximum rate (PE)")
axf.legend(loc="lower right", fontsize=8)
plt.show()


def rate_pe(x, T):
    y, C = pe_exact(x, T)
    return float(y * np.exp(-C))


RIDGE = minimize_scalar(lambda x: -rate_pe(x, 2.0), bounds=(0.0, 2.5), method="bounded",
                        options={"xatol": 1e-12})
X_STAR2 = np.log(np.expm1(2.0))


def ridge_speed(T, h=0.01):
    """dx*/dT by a central difference of two located maxima."""
    x = [minimize_scalar(lambda x: -rate_pe(x, t), bounds=(0.0, 8.0), method="bounded",
                         options={"xatol": 1e-12}).x for t in (T - h, T + h)]
    return (x[1] - x[0]) / (2 * h)


T_EXIT = float(np.log(np.exp(2.0) + 1.0))              # the ridge leaves a bed of aL = 2
claims.value("ridge_speed_outlet_aL2", ridge_speed(T_EXIT), rtol=1e-3)
claims.says("1.14", "ridge_speed_outlet_aL2")
brk("speed read at T = 5 instead of at the outlet", "ridge_speed_outlet_aL2", ridge_speed(5.0))
claims.bound("ridge_locus_num_vs_closed_T2", abs(RIDGE.x - X_STAR2), max=1e-7, basis="tolerance",
             note="bounded minimiser, xatol 1e-12; at a flat maximum the abscissa is fixed only to "
                  "about the square root of the rate's accuracy")
claims.bound("ridge_rate_vs_closed_T2", abs(-RIDGE.fun - (1 + 1 / np.expm1(2.0)) / 4), max=1e-12,
             basis="tolerance", note="rate at the located maximum against (1 + 1/(e^T - 1))/4")
_i2 = int(np.argmin(np.abs(Tg - 2.0)))
brk(f"maximum read off the plotted 320 x 320 grid (row T = {Tg[_i2]:.4f})", "ridge_locus_num_vs_closed_T2",
    abs(xgs[np.argmax(Rp[_i2])] - X_STAR2))
brk(f"maximum read off the plotted 320 x 320 grid (row T = {Tg[_i2]:.4f})", "ridge_rate_vs_closed_T2",
    abs(Rp[_i2].max() - (1 + 1 / np.expm1(2.0)) / 4))
print(f"ridge at T = 2: maximiser x = {RIDGE.x:.6f} against ln(e^2 - 1) = {X_STAR2:.6f} "
      f"(gap below 1e-7, here {claims['ridge_locus_num_vs_closed_T2']:.0e}); rate on the ridge "
      f"{-RIDGE.fun:.6f} against (1 + 1/(e^2 - 1))/4 (gap below 1e-12, here "
      f"{claims['ridge_rate_vs_closed_T2']:.0e})")
print(f"speed of the ridge as it leaves a bed of aL = 2 (T = {T_EXIT:.3f}): {claims['ridge_speed_outlet_aL2']:.3f} "
      f"from the located maxima, e^T/(e^T - 1) = {np.exp(T_EXIT) / np.expm1(T_EXIT):.3f}")
print("This is Sec. 7(b) made quantitative: in this parallel-exponential case the locus of maximum heat release "
      "MOVES along the bed; the paper says that this may complicate the design of the control system (p. 200). "
      "No temperature is computed here.")

# %% [markdown]
# **Where the maximum is in the other two cases.** The paper (p. 200) says of the
# parallel mechanism: "Whenever the carbon profile is such that it decreases along
# the reactor length, the locus of maximum rate, and consequently of maximum heat
# evolution, will travel down the bed as time progresses." and, after the heat
# exchange remarks, "This conclusion is also valid for the hyperbolic activity
# function, in fact, for any type of mechanism or any condition that leads to a
# descending carbon profile." The rate of the main reaction is
# $r' = y\,\varphi(C)$, with $y$ falling along the bed and the activity $\varphi$
# rising where the carbon falls, so a descending carbon profile alone does not
# place the maximum. For the hyperbolic law, eqs. (36)-(37) give
# $r' = W/[s(1+W)]$, which falls along the bed because $W$ does. The cell below
# evaluates the rate of the three exact solutions on $aL = 2$ at 30 times, $T = 1$ to 30.

# %%
X_RATE = np.linspace(0.0, 2.0, 201)
T_RATE = np.geomspace(1.0, 30.0, 30)


def rate_profile(mech, T, x=X_RATE):
    """Main-reaction rate ``y phi(C)`` of an exact solution at coking time ``T``."""
    if mech == "PE":
        y, C = pe_exact(x, T)
        return y * np.exp(-C)
    if mech == "PH":
        y, W = ph_exact(x, T)
        return y / (1.0 + W)
    y, C = ce_exact(x, [T])
    return y[:, 0] * np.exp(-C[:, 0])


def count_falling(mech):
    """At how many of the 30 times does the rate fall strictly along the bed."""
    return sum(bool(np.all(np.diff(rate_profile(mech, T)) < 0)) for T in T_RATE)


for mech in ("PH", "CE"):
    claims.exact(f"rate_falls_along_bed_{mech.lower()}_of_30", count_falling(mech),
                 note="the rate y phi(C) falls strictly along the bed at T = 1 to 30, aL = 2 (201 points)")
    brk("parallel-exponential law in place of the case named", f"rate_falls_along_bed_{mech.lower()}_of_30",
        count_falling("PE"))
_rph = rate_profile("PH", 10.0)
claims.value("ph_rate_outlet_over_inlet_T10", _rph[-1] / _rph[0], rtol=1e-3)
brk("parallel-exponential law in place of the hyperbolic", "ph_rate_outlet_over_inlet_T10",
    rate_profile("PE", 10.0)[-1] / rate_profile("PE", 10.0)[0])
print(f"rate at the outlet over the rate at the inlet, aL = 2, T = 10: PH "
      f"{claims['ph_rate_outlet_over_inlet_T10']:.3f} (the rate falls along the bed), "
      f"PE {rate_profile('PE', 10.0)[-1] / rate_profile('PE', 10.0)[0]:.2f} (it rises towards the moving ridge)")
print(f"times, of 30 between T = 1 and 30, at which the rate falls strictly from the inlet to the outlet: "
      f"PH {claims['rate_falls_along_bed_ph_of_30']}, CE {claims['rate_falls_along_bed_ce_of_30']}, "
      f"PE {count_falling('PE')}")

# %% [markdown]
# **The profile diagnostic: when can a carbon assay show the slope?** The measure is the half-bed contrast
# $\Delta_h = (\bar c_\mathrm{rear} - \bar c_\mathrm{front})/\bar c$, what the
# crudest sectioned regeneration experiment estimates; the half-bed means are
# Simpson integrals of the exact profile over each half. With a standard error
# $\sigma\bar c$ on each half's mean (that is, $\sigma$ relative to the bed average),
# the difference resolves only if $|\Delta_h| > 2\sqrt{2}\,\sigma$ (two sigma on a
# difference of two independent assays). For more than two equal sections, each
# assayed once with the same error, the criterion is that the slope of a
# least-squares straight line through the section means exceeds two of its own
# standard errors; for two sections that is the same condition. The paper says
# which *sign* each mechanism gives; this cell computes the magnitude, how it
# fades, and what a mixed source does to it.

# %%
FLOOR = 2.0 * np.sqrt(2.0)                    # |Delta_h| > FLOOR * sigma resolves the profile
Tscan = np.geomspace(0.5, 40, 40)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 4.0))
for aL, ls in ((2.0, "-"), (1.0, "--"), (0.5, ":"), (0.2, (0, (1, 1)))):
    for mech in ("PE", "CE"):
        a1.semilogx(Tscan, [abs(half_contrast(mech, aL, T, nx=201)) for T in Tscan],
                    color=COL[mech], ls=ls, lw=1.8)
for sig, lab in ((0.10, "10 % assays"), (0.02, "2 % assays")):
    a1.axhline(FLOOR * sig, color="0.45", lw=1.0)
    a1.annotate(f"two halves, {lab}", (0.55, FLOOR * sig * 1.06), fontsize=8, color="0.35")
a1.annotate("consecutive (ascending)", (2.2, 0.93), color=COL["CE"], fontsize=9)
a1.annotate("parallel (descending)", (6.0, 0.36), color=COL["PE"], fontsize=9)
a1.set(xlabel=r"$\alpha b\eta$", ylabel=r"$|\Delta_h|$ (half-bed contrast)",
       title="line style: $aL$ = 2, 1, 0.5, 0.2", ylim=(0, 1.08))
a1.grid(alpha=0.25)


def mixed_contrast(w, aL=2.0, T=5.0, n=160, m=120):
    """Half-bed contrast of the coke laid down by the mixed source on the pymrm bed."""
    bed = Bed("MIX", L=aL, n=n, w_mix=w)
    bed.march(T, m)
    return contrast_of_profile(bed.C, bed.x_c, rule="cells")


W_GRID = np.linspace(0, 1, 11)
DH_MIX = [mixed_contrast(w) for w in W_GRID]
a2.plot(W_GRID, DH_MIX, color="#4a4a4a", lw=2, marker="o", ms=4)
a2.axhline(0, color="0.6", lw=0.8)
a2.set(xlabel="consecutive weight $w$ in the mixed source $(1-w)y + w(1-y)$", ylabel=r"$\Delta_h$",
       title="coking not deactivated: the larger rate coefficient sets the sign")
a2.grid(alpha=0.25)
fig.tight_layout()
plt.show()


def node_average_contrast(mech, aL, T):
    """Half-bed means as plain averages over 400 equally spaced nodes (a defect row)."""
    xgr = np.linspace(0, aL, 400)
    C = ce_exact(xgr, [T])[1][:, 0] if mech == "CE" else {"PE": pe_exact, "PH": ph_exact}[mech](xgr, T)[1]
    return (C[200:].mean() - C[:200].mean()) / (simpson(C, x=xgr) / aL)


DIAG = {"diag_halfcontrast_pe_base": ("PE", 5.0), "diag_halfcontrast_ce_base": ("CE", 5.0),
        "diag_halfcontrast_pe_T20": ("PE", 20.0), "diag_halfcontrast_ce_T20": ("CE", 20.0),
        "diag_halfcontrast_ce_T1e2": ("CE", 1e2), "diag_halfcontrast_ce_T1e3": ("CE", 1e3),
        "diag_halfcontrast_ce_T1e4": ("CE", 1e4),
        "diag_halfcontrast_ph_T10": ("PH", 10.0), "diag_halfcontrast_ph_T1e2": ("PH", 1e2),
        "diag_halfcontrast_ph_T1e3": ("PH", 1e3)}
DH = {}
for name, (mech, T) in DIAG.items():
    DH[name] = half_contrast(mech, 2.0, T)
    claims.value(name, DH[name], rtol=1e-6)
    brk("half-bed means as averages over 400 nodes", name, node_average_contrast(mech, 2.0, T))
brk("mechanism swapped: the consecutive contrast read off the parallel profile",
    "diag_halfcontrast_ce_base", half_contrast("PE", 2.0, 5.0))
SIG = {"diag_sigma_max_pe_base": DH["diag_halfcontrast_pe_base"],
       "diag_sigma_max_ce_base": DH["diag_halfcontrast_ce_base"],
       "diag_sigma_max_ce_T20": DH["diag_halfcontrast_ce_T20"],
       "diag_sigma_max_ce_T1e3": DH["diag_halfcontrast_ce_T1e3"]}
for name, d in SIG.items():
    claims.value(name, abs(d) / FLOOR, rtol=1e-6)
    brk("floor of two sigma on one assay (factor 2) instead of a difference of two", name, abs(d) / 2.0)

claims.value("diag_sigma_pe_two_assays", np.sqrt(2.0) * abs(DH["diag_halfcontrast_pe_base"]) / FLOOR, rtol=1e-6)
brk("one assay of each half instead of two", "diag_sigma_pe_two_assays", abs(DH["diag_halfcontrast_pe_base"]) / FLOOR)
SECTIONS = (2, 3, 5, 10)
SEC = {(m, k): slope_assay_limit(m, 2.0, 5.0, k) for m in ("PE", "CE") for k in SECTIONS}
for k in SECTIONS[1:]:                                    # two sections: diag_sigma_max_pe_base
    claims.value(f"diag_sigma_pe_{k}_sections", SEC["PE", k], rtol=1e-6)
    brk("profile taken at T = 20 instead of 5", f"diag_sigma_pe_{k}_sections",
        slope_assay_limit("PE", 2.0, 20.0, k))


# How often a slope passes two sigma at the assay error of 10 %: the fitted slope has a normal error and a
# standard error proportional to sigma, so the slope is s and the limit sigma_lim is where s = 2 SE.
SIGMA_ASSAY = 0.10


def pass_fraction(sigma_limit, sigma=SIGMA_ASSAY):
    """Probability that the fitted slope exceeds two of its standard errors (one-sided, in the true direction)."""
    return float(ndtr(2.0 * sigma_limit / sigma - 2.0))


PASS = {k: pass_fraction(SEC["PE", k]) for k in SECTIONS}
PASS_TWO_ASSAYS = pass_fraction(np.sqrt(2.0) * abs(DH["diag_halfcontrast_pe_base"]) / FLOOR)
for k in SECTIONS:
    claims.value(f"diag_pass_pe_{k}_sections_10pct", PASS[k], rtol=1e-6)
    brk("profile taken at T = 20 instead of 5", f"diag_pass_pe_{k}_sections_10pct",
        pass_fraction(slope_assay_limit("PE", 2.0, 20.0, k)))
claims.value("diag_pass_pe_two_assays_10pct", PASS_TWO_ASSAYS, rtol=1e-6)
brk("one assay of each half instead of two", "diag_pass_pe_two_assays_10pct",
    pass_fraction(abs(DH["diag_halfcontrast_pe_base"]) / FLOOR))


def floor_crossing(sigma):
    """Coking time at which the consecutive signature drops to the floor of sigma-assays."""
    return find_roots(lambda T: abs(half_contrast("CE", 2.0, T)) / FLOOR - sigma, 2.0, 1e3,
                      n_scan=30, log=True, xtol=1e-8)["roots"]


CROSS20 = floor_crossing(0.20)
claims.exact("diag_ce_floor20_crosses_once", len(CROSS20), note="one root on [2, 1000]")
claims.value("diag_ce_floor20_crossing_T", CROSS20[0], rtol=1e-6)
brk("floor of 10 % assays located instead of 20 %", "diag_ce_floor20_crossing_T", floor_crossing(0.10)[0])
brk("floor of 25 % assays located instead of 20 % (none on [2, 1000])", "diag_ce_floor20_crosses_once",
    len(floor_crossing(0.25)))

# end-to-end PE contrast against its large-T asymptote -aL/(T - aL/2)
xgr = np.linspace(0, 2, 801)


def end_contrast_gap(T):
    C = pe_exact(xgr, T)[1]
    return abs((C[-1] - C[0]) / (simpson(C, x=xgr) / 2) + 2.0 / (T - 1.0))


claims.bound("diag_endcontrast_pe_T20_vs_asymptote", end_contrast_gap(20.0), max=1e-8, basis="theory",
             note="the asymptote drops terms of order exp(-(T - aL)), about 1.5e-8 at T = 20")
brk("asymptote compared at T = 5 instead of 20", "diag_endcontrast_pe_T20_vs_asymptote", end_contrast_gap(5.0))
claims.bound("mixed_w05_halfcontrast", abs(DH_MIX[5]), max=1e-12, basis="identity", structural=True,
             note="at w = 1/2 the coke source is 1/2 whatever y is, so C = T/2 everywhere")

for k, name in ((3, "mixed_w03_halfcontrast"), (7, "mixed_w07_halfcontrast")):
    claims.value(name, DH_MIX[k], rtol=1e-3)
    brk("weights of the two routes exchanged (w -> 1 - w)", name, DH_MIX[10 - k])


def mixed_half_exponent(deactivated, T=5.0):
    """Voorhies exponent of the mixed source at w = 1/2 on the pymrm bed."""
    b = Bed("MIX", n=50, w_mix=0.5, coking_deactivated=deactivated)
    y, C = b.march(T, 120, record_T=[T])[T]
    return float(T * b.coke_rate(C, y).mean() / C.mean())


claims.value("mixed_w05_deactivated_exponent_T5", mixed_half_exponent(True), rtol=1e-3)
brk("coking reaction not deactivated", "mixed_w05_deactivated_exponent_T5", mixed_half_exponent(False))


def route_study(w, T, deactivated=(False, False), aL=2.0):
    """End-to-end deposit ``C(L) - C(0)`` and the share of the coke from the reactant (bed average)."""
    x, A, B = mixed_route_coke(w, aL, T, int(60 * T), deactivated=deactivated)
    C = A + B
    return float(C[-1] - C[0]), float(A.mean() / C.mean())


_up, _share = route_study(0.6, 5.0)
claims.value("mixed_w06_share_from_reactant_T5", _share, rtol=1e-2)
brk("weights of the two routes exchanged (w -> 1 - w)", "mixed_w06_share_from_reactant_T5",
    route_study(0.4, 5.0)[1])
claims.exact("mixed_w06_deposit_ascends_T5", bool(_up > 0), margin=abs(_up) / 2.0, min_margin=1e-3)
brk("weights of the two routes exchanged (w -> 1 - w)", "mixed_w06_deposit_ascends_T5",
    bool(route_study(0.4, 5.0)[0] > 0))
_d5, _ = route_study(0.3, 5.0, (True, False))
_d20, _ = route_study(0.3, 20.0, (True, False))
claims.exact("mixed_w03_parallel_deactivated_descends_T5", bool(_d5 < 0), margin=abs(_d5) / 1.5, min_margin=1e-3)
claims.exact("mixed_w03_parallel_deactivated_ascends_T20", bool(_d20 > 0), margin=abs(_d20) / 2.7, min_margin=1e-3)
brk("weights of the two routes exchanged (w -> 1 - w)", "mixed_w03_parallel_deactivated_descends_T5",
    bool(route_study(0.7, 5.0, (True, False))[0] < 0))
brk("both routes deactivated", "mixed_w03_parallel_deactivated_ascends_T20",
    bool(route_study(0.3, 20.0, (True, True))[0] > 0))
sec_rows = "\n".join(f"| {k} | {100 * SEC['PE', k]:.1f} % | {100 * SEC['CE', k]:.1f} % |" for k in SECTIONS)

display(Markdown(f"""
**At the paper's own operating point** ($aL = 2$, $\\alpha b\\eta = 5$): the consecutive profile
carries a half-bed contrast of {DH['diag_halfcontrast_ce_base']:+.3f}, detectable with assays as
poor as $\\sigma \\approx {100 * claims['diag_sigma_max_ce_base']:.1f}$ %, while the parallel
profile carries only {DH['diag_halfcontrast_pe_base']:+.3f}, needing
$\\sigma \\lesssim {100 * claims['diag_sigma_max_pe_base']:.1f}$ %. More sections help:

| equal sections, each assayed once | assay error that still resolves PE | the same for CE |
|---|---|---|
{sec_rows}

**With 10 % assays, two half-bed samples show the descending profile at two sigma in a minority of experiments
({100 * claims['diag_pass_pe_2_sections_10pct']:.0f} %); three equal sections in a majority
({100 * claims['diag_pass_pe_3_sections_10pct']:.0f} %).** The descending profile fades with time on stream: for PE its contrast is
{DH['diag_halfcontrast_pe_T20']:+.4f} at $T = 20$ (asymptotically the whole profile flattens to
slope $-1$ and the end-to-end contrast obeys $-aL/(T - aL/2)$, which the exact integral meets to
below 1e-8, here {claims['diag_endcontrast_pe_T20_vs_asymptote']:.0e}), so it fades as $1/t$. For PH it fades as
$1/\\sqrt{{t}}$: {DH['diag_halfcontrast_ph_T10']:+.3f} at $Kb\\eta = 10$, {DH['diag_halfcontrast_ph_T1e2']:+.4f} at
$10^2$ and {DH['diag_halfcontrast_ph_T1e3']:+.4f} at $10^3$.

The ascending consecutive signature fades too, but only logarithmically: its contrast is
{DH['diag_halfcontrast_ce_T20']:+.3f} at $T = 20$, {DH['diag_halfcontrast_ce_T1e2']:+.3f} at
$10^2$, {DH['diag_halfcontrast_ce_T1e3']:+.3f} at $10^3$ and {DH['diag_halfcontrast_ce_T1e4']:+.3f}
at $10^4$ (the coke grows like $2\\ln T$ everywhere, so the contrast falls roughly as $1/\\ln T$).
The assay it needs with two halves tightens from {100 * claims['diag_sigma_max_ce_base']:.1f} % at $T = 5$ to
{100 * claims['diag_sigma_max_ce_T20']:.1f} % at 20 and {100 * claims['diag_sigma_max_ce_T1e3']:.1f} %
at $10^3$; it drops below 20 % at $T = {claims['diag_ce_floor20_crossing_T']:.2f}$.
In this model $c(0) = 0$ at every $T$, because pure feed carries no product and the pellets have no internal
gradients; with diffusion limitation the inlet pellets coke as well. So the paper's Sec. 7(a) verdict ("What is
needed are careful experiments in which the carbon profile is actually measured") has a quantitative edge:
with 10 % assays the descending profile at $\\alpha b\\eta = 5$ needs three sections (limit
{100 * claims['diag_sigma_pe_3_sections']:.1f} %, against {100 * claims['diag_sigma_max_pe_base']:.1f} % for two halves) or two assays
of each half (limit {100 * claims['diag_sigma_pe_two_assays']:.1f} %). At its limit a slope passes two sigma in only one experiment out
of two. With 10 % assays and normal errors the slope passes two sigma (one-sided) in
{100 * claims['diag_pass_pe_2_sections_10pct']:.0f} % of the experiments with two halves,
{100 * claims['diag_pass_pe_3_sections_10pct']:.0f} % with three sections,
{100 * claims['diag_pass_pe_two_assays_10pct']:.0f} % with two assays of each half,
{100 * claims['diag_pass_pe_5_sections_10pct']:.0f} % with five sections and
{100 * claims['diag_pass_pe_10_sections_10pct']:.0f} % with ten. These limits count the random error of the assays only.

**A mixed source.** With both routes first order and a consecutive weight $w$, the coke source is
$(1-w)y + w(1-y)$. The profile still descends at $w = 0.3$ (half-bed contrast
{claims['mixed_w03_halfcontrast']:+.2f} at $T = 5$) and ascends at $w = 0.7$
({claims['mixed_w07_halfcontrast']:+.2f}): the slope shows which coking reaction has the larger rate coefficient, not
which made more coke: at $w = 0.6$ the deposit ascends, although {100 * claims['mixed_w06_share_from_reactant_T5']:.0f} % of it
came from the reactant ($aL = 2$, $T = 5$). The rule is for two first-order routes that are deactivated alike: with only
the parallel route deactivated, the profile at $w = 0.3$ descends at $T = 5$ and ascends at $T = 20$ (claims
`mixed_w03_parallel_deactivated_descends_T5` and `mixed_w03_parallel_deactivated_ascends_T20`). At
$w = 1/2$ the source is $\\tfrac12$ whatever $y$ is, so the profile is *identically* flat
(the bed gives $|\\Delta_h|$ below 1e-12, here {claims['mixed_w05_halfcontrast']:.0e}) and independent of
$aL$, while the average coke grows linearly in time (exponent 1), or as $\\ln(1 + T/2)$ when the coking reaction
is deactivated too (exponent {claims['mixed_w05_deactivated_exponent_T5']:.2f} at $T = 5$). That such a balance gives a flat
profile and no effect of space time is the paper's own remark (p. 199), and it is already in Voorhies (1945,
p. 320), who ascribes carbon independent of feed rate to "a fortuitous balance between the carbonizing
tendencies of the unconverted feed and the total products of reaction". In a semiplant unit with four beds in series,
regenerated in parallel, he found from the temperature records about the same amount of carbon burned from each bed.
A flat profile is therefore *not*
evidence that coke forms independently of the gas composition.
"""))

# %% [markdown]
# ## Validation
#
# No measurement exists in the source, so everything here is **reproduction and
# internal consistency**, structured so that each number can fail:
#
# 1. the three analytic references are cross-checked against *each other*
#    (closed forms against the eq.-29 ODE route; the CE reduction against the
#    paper's own series, symbolically) before the bed is judged against them;
# 2. the pymrm bed is then refined in both axes, jointly and one at a time,
#    through the ridge passage, with the observed orders printed;
# 3. the paper's four approximations are measured against the exact solutions,
#    which turns its prose claims (the 5 % / $\gamma \le 0.02$ statement, the
#    series window, the "improves as $\eta$ increases" assertion, $\eta \simeq t$)
#    into numbers that could have come out wrong;
# 4. every claim has a break-table row that fails its own check, and the checks
#    that *cannot* move are labelled structural.
#
# **The pymrm bed against the three exact references.** The error is the
# max-norm over the cells and over profiles recorded at five times spanning the
# ridge passage (the PE ridge enters the bed at $T = \ln 2$ and leaves $x = 2$
# at $T = \ln(e^2 + 1)$, inside every record window used here).

# %%
T_END = {"PE": 5.0, "PH": 10.0, "CE": 5.0}
JOINT = {"PE": ((50, 60), (100, 120), (200, 240), (400, 480)),
         "PH": ((50, 60), (100, 120), (200, 240), (400, 480)),
         "CE": ((50, 60), (100, 120), (200, 240), (400, 480), (800, 960))}
ORDER_BOUNDS = {"PE": (1.95, 2.05, "theory", None), "PH": (1.95, 2.2, "chosen",
                "second order; the coarsest pair of the C error is pre-asymptotic (2.16)"),
                "CE": (1.7, 2.05, "chosen", "pre-asymptotic, rising with n: the error peaks in the "
                       "first cells, where the coke rises from zero at the inlet")}
ERR, ORD, TOP = {}, {}, {}
for mech, rungs in JOINT.items():
    out = [err_vs_exact(mech, T_END[mech], n, m, return_bed=True) for n, m in rungs]
    ERR[mech] = [(ey, eC) for ey, eC, _ in out]
    TOP[mech] = out[-1][2]
    ORD[mech] = {k: [np.log2(ERR[mech][i][k] / ERR[mech][i + 1][k]) for i in range(len(rungs) - 1)]
                 for k in (0, 1)}
    for (n, m), (ey, eC) in zip(rungs, ERR[mech]):
        if n >= 400:
            claims.value(f"{mech.lower()}_maxerr_y_n{n}", ey)
            claims.value(f"{mech.lower()}_maxerr_C_n{n}", eC)
    lo, hi, basis, note = ORDER_BOUNDS[mech]
    for k, f in ((0, "y"), (1, "C")):
        claims.bound(f"{mech.lower()}_order_{f}_min", min(ORD[mech][k]), min=lo, max=hi, basis=basis, note=note)
        claims.bound(f"{mech.lower()}_order_{f}_max", max(ORD[mech][k]), min=lo, max=hi, basis=basis, note=note)
claims.exact("ce_orders_rise", bool(np.all(np.diff(ORD["CE"][0]) > 0)),
             margin=float(np.min(np.diff(ORD["CE"][0]))), min_margin=1e-3,
             note="each refinement raises the observed order of the CE error in y")

# the round-off of the finest errors: the same march by the deferred-correction route
GAP = {}
for mech, rungs in JOINT.items():
    n, m = rungs[-1]
    bd = Bed(mech, n=n, route="deferred", tol=1e-13)
    bd.march(T_END[mech], m)
    GAP[mech] = float(np.abs(bd.C - TOP[mech].C).max())
claims.bound("march_newton_vs_deferred", max(GAP.values()), max=1e-10, basis="tolerance",
             note="final coke profiles on the finest rung of each joint ladder; newton step tol 1e-12, "
                  "sweeps to a change below 1e-13")
RATIO = min(ERR[m][-1][1] / max(GAP[m], 1e-16) for m in JOINT)
claims.bound("joint_finest_over_roundoff", RATIO, min=1e3, basis="theory",
             note="finest error in C over the two-route gap of the same march")
_bl = Bed("PE", n=400, route="deferred", tol=1e-4)
_bl.march(5.0, 480)
_gap_loose = float(np.abs(_bl.C - TOP["PE"].C).max())
brk("deferred sweeps stopped at a change of 1e-4", "march_newton_vs_deferred", _gap_loose)
brk("deferred sweeps stopped at a change of 1e-4", "joint_finest_over_roundoff",
    ERR["PE"][-1][1] / _gap_loose)

# break rows on the bed, each run on the rung its claim is read on
for mech, rungs in JOINT.items():
    for n, m in rungs:
        if n >= 400:
            ey, eC = err_vs_exact(mech, T_END[mech], n, m, y_in=0.9)
            brk("feed y = 0.9 instead of pure feed (Bed(..., y_in=0.9))", f"{mech.lower()}_maxerr_y_n{n}", ey)
            brk("feed y = 0.9 instead of pure feed (Bed(..., y_in=0.9))", f"{mech.lower()}_maxerr_C_n{n}", eC)
    eu = [err_vs_exact(mech, T_END[mech], nn, mm, scheme="euler") for nn, mm in rungs[:4]]
    for k, f in ((0, "y"), (1, "C")):
        o = [np.log2(eu[i][k] / eu[i + 1][k]) for i in range(3)]
        brk("forward Euler in T instead of Heun (march(..., scheme='euler'))", f"{mech.lower()}_order_{f}_min", min(o))
        brk("forward Euler in T instead of Heun (march(..., scheme='euler'))", f"{mech.lower()}_order_{f}_max", max(o))
        if mech == "CE" and k == 0:
            brk("forward Euler in T instead of Heun, CE, 50 to 400 cells", "ce_orders_rise",
                bool(np.all(np.diff(o) > 0)))
_eu_ce = [err_vs_exact("CE", 5.0, nn, mm, limiter=None) for nn, mm in JOINT["CE"][:4]]
_o_ce = [np.log2(_eu_ce[i][0] / _eu_ce[i + 1][0]) for i in range(3)]
brk("first-order upwind convection (limiter=None), CE, 50 to 400 cells", "ce_orders_rise",
    bool(np.all(np.diff(_o_ce) > 0)))
_sign = err_vs_exact("PE", 5.0, 400, 480, activity=lambda C: np.exp(+C))
brk("activity sign flipped, phi = exp(+alpha c) (Bed(..., activity=...))", "pe_maxerr_y_n400", _sign[0])
_off = err_vs_exact("PE", 5.0, 400, 466, on_grid=False)
brk("profiles recorded at the first step past each target time (466 steps)", "pe_maxerr_C_n400", _off[1])

# the cause of CE's lower orders, tested one ingredient at a time
CE_X = [err_vs_exact("CE", 5.0, n, 1920)[0] for n in (50, 100, 200, 400)]
def lin_upwind(c, x_c, x_d):
    """Unlimited second-order upwind as a 'limiter' (the correction c (x_d/x_c - 1))."""
    return c * (x_d / x_c - 1.0)
CE_LIN = [err_vs_exact("CE", 5.0, n, m, limiter=lin_upwind)[0] for n, m in JOINT["CE"][:4]]
_bce = Bed("CE", n=400)
_rce = _bce.march(5.0, 480, record_T=[5.0])
X_PEAK = float(_bce.x_c[np.argmax(np.abs(_rce[5.0][0] - ce_exact(_bce.x_c, [5.0])[0][:, 0]))])

lines = []
for mech, rungs in JOINT.items():
    for (n, m), (ey, eC) in zip(rungs, ERR[mech]):
        lines.append(f"| {mech} | {n} | {m} | {ey:.3e} | {eC:.3e} |")
display(Markdown("| case | $n$ | $m$ | error $y$ | error $C$ |\n|---|---|---|---|---|\n" + "\n".join(lines)))
_fmt = lambda v: ", ".join(f"{o:.3f}" for o in v)
display(Markdown(f"""
Observed orders, consecutive rungs (in $y$; in $C$):

- PE: {_fmt(ORD['PE'][0])}; {_fmt(ORD['PE'][1])}
- PH: {_fmt(ORD['PH'][0])}; {_fmt(ORD['PH'][1])}
- CE: {_fmt(ORD['CE'][0])}; {_fmt(ORD['CE'][1])}

PE and PH are second order. CE's orders sit below 2 and rise with every refinement. The cause was
tested one ingredient at a time. Not the coking time: refining $n$ alone at $m = 1920$ gives the
same errors in $y$ ({', '.join(f'{e:.3e}' for e in CE_X)}). Not the limiter: unlimited second-order
upwind gives lower orders still ({_fmt([np.log2(CE_LIN[i] / CE_LIN[i + 1]) for i in range(3)])}) at
larger errors. The largest error sits in the first cells (at $x = {X_PEAK:.4f}$ on 400 cells, $T = 5$),
where the consecutive coke rises from exactly zero at the inlet ($C \\approx 2\\ln(1 + xT/2)$ there),
the cause in the inlet cells is not isolated further. The newton and deferred-correction routes give the same
finest coke profiles to below 1e-10 (here {claims['march_newton_vs_deferred']:.0e}), so every finest
error is at least 1e3 times its round-off (here {claims['joint_finest_over_roundoff']:.0e} times).
"""))

# %%
# Each refinement axis on its own, with the other axis's error cancelled:
# x: the outlet face value at five record times, fixed m, n = 50..800 (the time error is
#    the same on every grid and cancels from the differences);
# T: the coke profile on a fixed grid, m = 30..480 (the space error cancels exactly).
REC = np.linspace(1.0, 5.0, 5)


def outlet_history(n, m=240, **kw):
    b = Bed("PE", n=n, **kw)
    rec = b.march(5.0, m, record_T=REC)
    return np.array([b.outlet_value(rec[T][0]) for T in REC])


def coke_profile(m, n=200, scheme="heun"):
    b = Bed("PE", n=n)
    b.march(5.0, m, scheme=scheme)
    return b.C


OX = observed_orders(outlet_history, (50, 100, 200, 400, 800))
OT = observed_orders(coke_profile, (30, 60, 120, 240, 480))
claims.bound("pe_order_x_min", min(OX["orders"]), min=1.95, max=2.05, basis="theory")
claims.bound("pe_order_x_max", max(OX["orders"]), min=1.95, max=2.05, basis="theory")
claims.bound("pe_order_T_min", min(OT["orders"]), min=1.95, max=2.05, basis="theory")
claims.bound("pe_order_T_max", max(OT["orders"]), min=1.95, max=2.05, basis="theory")
RO = claims["march_newton_vs_deferred"]
claims.bound("pe_axes_finest_over_roundoff",
             min(np.abs(OX["values"][-2] - OX["values"][-1]).max(),
                 np.abs(OT["values"][-2] - OT["values"][-1]).max()) / max(RO, 1e-16),
             min=1e3, basis="theory", note="finest differences of both ladders over the two-route gap")
_ox_bad = observed_orders(lambda n: outlet_history(n, limiter=None), (50, 100, 200, 400, 800))
brk("first-order upwind convection (limiter=None)", "pe_order_x_min", min(_ox_bad["orders"]))
brk("first-order upwind convection (limiter=None)", "pe_order_x_max", max(_ox_bad["orders"]))
_ot_bad = observed_orders(lambda m: coke_profile(m, scheme="euler"), (30, 60, 120, 240, 480))
brk("forward Euler in T instead of Heun", "pe_order_T_min", min(_ot_bad["orders"]))
brk("forward Euler in T instead of Heun", "pe_order_T_max", max(_ot_bad["orders"]))
brk("round-off taken from deferred sweeps stopped at a change of 1e-4", "pe_axes_finest_over_roundoff",
    min(np.abs(OX["values"][-2] - OX["values"][-1]).max(),
        np.abs(OT["values"][-2] - OT["values"][-1]).max()) / _gap_loose)
X720 = [err_vs_exact("PE", 5.0, n, 720)[0] for n in (50, 100, 200, 400)]
print("x alone (outlet values at m = 240, n = 50..800): orders " + ", ".join(f"{o:.3f}" for o in OX["orders"]))
print("T alone (coke on 200 cells, m = 30..480):        orders " + ", ".join(f"{o:.3f}" for o in OT["orders"]))
print("for contrast, the error against the exact profiles at m = 720, n = 50..400: orders "
      + ", ".join(f"{np.log2(X720[i] / X720[i + 1]):.2f}" for i in range(3))
      + " (the last step meets the time error of 720 steps)")

# %% [markdown]
# **The paper's first approximation: dropping $\gamma = k_2^\circ/k_1^\circ$.**
# Printed claim (Sec. 5a): for $\gamma \le 0.02$ the $\gamma = 0$ solution agrees
# with the series "within 5 per cent". Here the $\gamma = 0$ closed form is
# compared with the *exact* full-$\gamma$ solution (the eq. 29 route) over the
# whole production window, $x \le 2$ and $T \le 5$; the largest relative
# deviation in $y$ is found by a scan in $T$ refined on the curve, and the pymrm
# bed run at full $\gamma$ cross-checks the eq. 29 route.

# %%
X401 = np.linspace(0.0, 2.0, 401)


def gamma_dev(T, gamma):
    """Largest relative deviation in y of the gamma = 0 closed form along the bed at time T."""
    Yg, _ = pe_gamma_ode([T], gamma, X401)
    return float(np.max(np.abs(Yg[0] - pe_exact(X401, T)[0]) / Yg[0]))


def gamma_dev_max(gamma, T_samples=None):
    """Largest deviation over T in (0, 5]: a scan of 50 times refined on the curve, or the samples given."""
    if T_samples is not None:
        return max(gamma_dev(T, gamma) for T in T_samples), None
    Ts = np.linspace(0.1, 5.0, 50)
    d = [gamma_dev(T, gamma) for T in Ts]
    i = int(np.argmax(d))
    if i == Ts.size - 1:
        return d[i], Ts[i]
    r = minimize_scalar(lambda T: -gamma_dev(T, gamma), bounds=(Ts[max(i - 1, 0)], Ts[i + 1]),
                        method="bounded", options={"xatol": 1e-8})
    return -r.fun, float(r.x)


G_PAPER, T_GP = gamma_dev_max(GAMMA_PAPER)
G_BOUND, T_GB = gamma_dev_max(PRINTED.loc["gamma_threshold", "printed_value"])
claims.value("gamma_dev_at_paper_0001", G_PAPER, rtol=1e-5)
claims.value("gamma_claim_dev_at_002", G_BOUND, rtol=1e-5)
brk("k2/k1 slip by ten (gamma = 0.2)", "gamma_claim_dev_at_002", gamma_dev_max(0.2)[0])
brk("k2/k1 slip by ten (gamma = 0.01)", "gamma_dev_at_paper_0001", gamma_dev_max(0.01)[0])
_T10 = np.linspace(0.5, 5.0, 10)
brk("maximum over ten sampled times, T = 0.5..5", "gamma_claim_dev_at_002",
    gamma_dev_max(PRINTED.loc["gamma_threshold", "printed_value"], _T10)[0])
brk("maximum over ten sampled times, T = 0.5..5", "gamma_dev_at_paper_0001", gamma_dev_max(GAMMA_PAPER, _T10)[0])

# the eq. (29) route against the pymrm bed marched at gamma = 0.02, at the cell centres
bed_g = Bed("PE", n=400, gamma=0.02)
rec_g = bed_g.march(5.0, 480, record_T=[2.5, 5.0])
Yg29, _ = pe_gamma_ode([2.5, 5.0], 0.02, np.concatenate([[0.0], bed_g.x_c]))
claims.value("pymrm_vs_eq29_gamma002", max(np.abs(rec_g[T][0] - Yg29[i, 1:]).max()
                                            for i, T in enumerate([2.5, 5.0])))
bed_g0 = Bed("PE", n=400, gamma=0.0)
rec_g0 = bed_g0.march(5.0, 480, record_T=[2.5, 5.0])
brk("gamma left out of the bed (Bed(..., gamma=0))", "pymrm_vs_eq29_gamma002",
    max(np.abs(rec_g0[T][0] - Yg29[i, 1:]).max() for i, T in enumerate([2.5, 5.0])))

display(Markdown(f"""
| $\\gamma$ | largest relative deviation of the $\\gamma = 0$ closed form in $y$ | at $T$ |
|---|---|---|
| {GAMMA_PAPER:g} (the paper's own reactor) | {100 * G_PAPER:.3f} % | {T_GP:.2f} |
| {PRINTED.loc['gamma_threshold', 'printed_value']:g} (the printed validity bound) | {100 * G_BOUND:.3f} % | {T_GB:.2f} |

At the printed bound the worst deviation over the window, at the bed outlet, is
{100 * G_BOUND:.2f} %: the printed "within {PRINTED.loc['gamma_agreement_pct', 'printed_value']:g}
per cent" is accurate where the authors checked it (small $z$, where their series converges) and only
mildly optimistic at the far corner. For their own reactor the closure costs {100 * G_PAPER:.2f} %.
Two routes that share no code, the pymrm bed marched at $\\gamma = 0.02$ (400 cells, 480 steps)
and the eq. 29 integration, agree to {claims['pymrm_vs_eq29_gamma002']:.1e} at the cell centres,
the bed's discretisation error, so the deviation quoted is a property of the *approximation*,
not of either solver.
"""))

# %% [markdown]
# **The paper's second and third approximations** (the CE series window and the
# large-$\eta$ patch), and the eq. (49) typo, all measured against the exact
# solution (the scalar ODE).

# %%
XS = np.linspace(0.01, 2.0, 200)


def series_dev(T, series=ce_series):
    """Relative deviation in y of the four-term series (44): largest along the bed, and at az = 2."""
    ye = ce_exact(XS, [T])[0][:, 0]
    rel = np.abs(np.exp(series(XS, T)) - ye) / ye
    return float(rel.max()), float(rel[-1])


SER = {T: series_dev(T) for T in (1.0, 2.0)}
ce_series_3 = sp.lambdify((x_, T_), sp.expand(-picard(lambda c: 1 - c - sp.exp(-c), x_, T_, 3)), "numpy")
SER3 = {T: series_dev(T, ce_series_3) for T in (1.0, 2.0)}
claims.value("ce_series3_relerr_x2_T2", SER3[2.0][1], rtol=1e-6)
claims.value("ce_series_relerr_bed_T1", SER[1.0][0], rtol=1e-6)
claims.value("ce_series_relerr_x2_T1", SER[1.0][1], rtol=1e-6)
claims.value("ce_series_relerr_x2_T2", SER[2.0][1], rtol=1e-6)
SER2 = {T: series_dev(T, ce_series_2) for T in (1.0, 2.0)}
brk("series truncated after two terms in eta", "ce_series_relerr_bed_T1", SER2[1.0][0])
brk("series truncated after two terms in eta", "ce_series_relerr_x2_T1", SER2[1.0][1])
brk("series truncated after two terms in eta", "ce_series_relerr_x2_T2", SER2[2.0][1])
brk("series truncated after two terms in eta", "ce_series3_relerr_x2_T2", SER2[2.0][1])

# the large-eta patch (46)+(49): does it 'improve as eta increases'?
XP = np.linspace(0.0, 2.0, 201)


def patch_dev(T, depth=lambda x: x):
    """Largest |dy|, |dC| and relative dC of the patch along the bed (``depth`` maps az to eq. 49's z)."""
    y_ex, C_ex = (v[:, 0] for v in ce_exact(XP, [T]))
    yp, Cp = np.transpose([ce_patch(depth(x), T) for x in XP])
    return (float(np.abs(yp - y_ex).max()), float(np.abs(Cp - C_ex).max()),
            float((np.abs(Cp - C_ex)[1:] / C_ex[1:]).max()))


# eq. (49) as printed reads alpha z where a z belongs: with the unscaled constants of the
# adjudication below (a = 0.5, alpha = 100) its depth is (alpha/a) times a z
A_U, ALPHA_U = 0.5, 100.0
PRINTED_49 = lambda x: (ALPHA_U / A_U) * x
LAB_49 = f"eq. (49) as printed: alpha z for az (alpha/a = {ALPHA_U / A_U:g})"
T_PATCH = (2.0, 5.0, 10.0, 20.0, 40.0, 100.0)
PATCH = {T: patch_dev(T) for T in T_PATCH}
claims.value("ce_patch_dy_T2", PATCH[2.0][0], rtol=1e-6)
claims.value("ce_patch_dy_T10", PATCH[10.0][0], rtol=1e-6)
claims.value("ce_patch_dy_T40", PATCH[40.0][0], rtol=1e-6)
claims.value("ce_patch_dC_T10", PATCH[10.0][1], rtol=1e-6)
claims.value("ce_patch_relC_T10", PATCH[10.0][2], rtol=1e-6)


def history_term(x, T, y_end=None, n=2001):
    """The integral of ``y(T) - y(T')`` over ``T'`` from 0 to ``T`` at depth ``x``, from the exact ``y``.

    ``y_end`` replaces the ``y(T)`` of the integrand (default: the exact one).
    """
    Tg = np.linspace(0.0, T, n)
    y = ce_exact([x], Tg)[0][0]
    return float((y[-1] if y_end is None else y_end) * T - simpson(y, x=Tg))


HX, HT = 2.0, 10.0                          # az = 2, alpha b eta = 10 (Fig. 3 outlet curve)
Y_PATCH_HX, C_PATCH_HX = ce_patch(HX, HT)
Y_EXACT_HX, C_EXACT_HX = (float(v[0, 0]) for v in ce_exact([HX], [HT]))
FIG3A_READ, FIG3A_ERR = 0.72, 0.01             # my reading of the end of the az = 2 curve of Fig. 3(a), p. 197, 600 ppi
claims.value("ce_history_term_az2_T10", history_term(HX, HT), rtol=1e-6)
brk("history term with the patch's own y(T) in the integrand", "ce_history_term_az2_T10",
    history_term(HX, HT, y_end=Y_PATCH_HX))
GROW = [(PATCH[b][1] - PATCH[a][1]) / np.log(b / a) for a, b in ((10.0, 20.0), (20.0, 40.0), (40.0, 100.0))]
for (a, b), gr in zip(((10, 20), (20, 40), (40, 100)), GROW):
    claims.value(f"ce_patch_dC_growth_per_lnT_{a}_{b}", gr, rtol=1e-6)
for T, key in ((2.0, "ce_patch_dy_T2"), (10.0, "ce_patch_dy_T10"), (40.0, "ce_patch_dy_T40")):
    brk(LAB_49, key, patch_dev(T, depth=PRINTED_49)[0])
PATCH_49 = {T: patch_dev(T, depth=PRINTED_49) for T in (10.0, 20.0, 40.0, 100.0)}
brk(LAB_49, "ce_patch_dC_T10", PATCH_49[10.0][1])
brk(LAB_49, "ce_patch_relC_T10", PATCH_49[10.0][2])
for a, b in ((10, 20), (20, 40), (40, 100)):
    brk(LAB_49, f"ce_patch_dC_growth_per_lnT_{a}_{b}",
        (PATCH_49[float(b)][1] - PATCH_49[float(a)][1]) / np.log(b / a))

# eq. (49): az against alpha z, adjudicated with deliberately unscaled constants
T_ADJ = 5.0                                 # a != alpha, as in any real system
Z_U = 2.0 / A_U                             # a bed with az = 2 at its outlet
Y_EX = float(ce_exact([2.0], [T_ADJ])[0][0, 0])


def eq49_dev(depth):
    return abs(ce_patch(depth, T_ADJ)[0] - Y_EX) / Y_EX


claims.value("eq49_relerr_az_reading", eq49_dev(A_U * Z_U), rtol=1e-6)
claims.value("eq49_relerr_alphaz_reading", eq49_dev(ALPHA_U * Z_U), rtol=1e-6)
brk("eq. (49) taken as printed (alpha z for az)", "eq49_relerr_az_reading", eq49_dev(ALPHA_U * Z_U))
brk("constants with alpha = a, where the two readings coincide", "eq49_relerr_alphaz_reading",
    eq49_dev(A_U * Z_U))

rows = "\n".join(f"| {T:g} | {dy:.4f} | {dC:.3f} | {100 * rC:.1f} % |" for T, (dy, dC, rC) in PATCH.items())
display(Markdown(f"""
**Series window** (printed: four terms "safe up to about $az = {PRINTED.loc['series_window_az', 'printed_value']:g}$,
$\\alpha b\\eta = {PRINTED.loc['series_window_abeta', 'printed_value']:g}$"; Picard coefficients matching the
printed (44) through $T^2$). The paper does not say whether the four include the leading $-az$. With four terms
after $-az$, at $\\alpha b\\eta = 1$ the series is within
{100 * claims['ce_series_relerr_bed_T1']:.2f} % of exact everywhere in the bed ({100 * claims['ce_series_relerr_x2_T1']:.2f} %
at the outlet), but at the claimed corner $(az, \\alpha b\\eta) = (2, 2)$ it is off by
{100 * claims['ce_series_relerr_x2_T2']:.1f} %. With three after $-az$ it is off by {100 * SER3[1.0][1]:.1f} % at (2, 1) and by
{100 * claims['ce_series3_relerr_x2_T2']:.0f} % at (2, 2). Under either count the window is optimistic at its far corner.

**The large-$\\eta$ patch** (46)+(49), against exact (largest along the bed, at the outlet):

| $\\alpha b\\eta$ | max $|\\Delta y|$ | max $|\\Delta(\\alpha c)|$ | relative in $\\alpha c$ |
|---|---|---|---|
{rows}

The printed justification, "the approximation improves as $\\eta$ increases", is **true in $y$ only
eventually** (the deviation *rises* from {claims['ce_patch_dy_T2']:.4f} at $\\alpha b\\eta = 2$ to
{claims['ce_patch_dy_T10']:.4f} at 10 before decaying, to {claims['ce_patch_dy_T40']:.4f} at 40) **and is false
in the carbon profile**: the patch writes $c = b(1-y)\\eta$ with the *current* $y$ and so leaves out the extra carbon laid down earlier, when
the conversion was higher: $\\int_0^\\eta [y(\\eta)-y(\\eta')]\\,d\\eta'$, {claims['ce_history_term_az2_T10']:.2f} in
$\\alpha c$ at $az = {HX:g}$, $\\alpha b\\eta = {HT:g}$ with the exact $y$. Too little carbon also gives too active a bed and
too low a $y$ ({Y_PATCH_HX:.3f} against {Y_EXACT_HX:.3f}), which makes up part of the loss. The deficit that remains
keeps growing: {claims['ce_patch_dC_T10']:.3f} in
$\\alpha c$ ({100 * claims['ce_patch_relC_T10']:.1f} % relative) at $\\alpha b\\eta = 10$, and then by
{GROW[0]:.3f}, {GROW[1]:.3f} and {GROW[2]:.3f} per unit of $\\ln \\eta$ between 10 and 20, 20 and 40, 40 and
100: logarithmic growth. Since the paper states Fig. 3(b)'s large-$\\eta$ curves were computed from these
equations, the printed figure is low too: its top curve ends at 2.86 (my reading, $\\pm 0.02$), where the patch gives
{ce_patch(2.0, 10.0)[1]:.2f} and the exact solution {float(ce_exact([2.0], [10.0])[1][0, 0]):.2f}. The CE curves of
Fig. 4 were integrated from it. The recomputed Fig. 3(b) above is the exact one.
Fig. 3(a) is affected as well: its curve for $az = {HX:g}$ ends at about $y = {FIG3A_READ:.2f}$ (my reading at 600 ppi,
$\\pm {FIG3A_ERR:.2f}$), which agrees with the approximation (46)+(49), {Y_PATCH_HX:.3f}; the exact solution gives
{Y_EXACT_HX:.3f}.

**Eq. (49) adjudicated**: with the deliberately unscaled constants $a = {A_U:g}$, $\\alpha = {ALPHA_U:g}$, the
reading required by eq. (48) ($az$) reproduces the exact outlet $y$ to
{100 * claims['eq49_relerr_az_reading']:.1f} % (that residue *is* the patch's own error at $T = {T_ADJ:g}$),
while the character as printed ($\\alpha z$) misses by {100 * claims['eq49_relerr_alphaz_reading']:.1f} %: it
pushes the $ei$ argument off scale. A one-character typo, provable from the line above it.
"""))

# %% [markdown]
# **The paper's fourth approximation, $\eta \simeq t$, and the full transient
# solved.** The $(z, \eta)$ change of variables is exact; reading $\eta$ as
# clock time $t$ is not, and its cost is governed by
# $\varepsilon_s = \alpha b/a$, the coking accumulated during one gas transit.
# Because the exact solution of the full transient is $y(x, T - \varepsilon_s x)$,
# the cost has a closed form. The bed then solves the full transient itself,
# keeping $\varepsilon_s\,\partial y/\partial T$: backward Euler in $y$ (one
# `newton` solve per step, the same operators plus a diagonal
# $\varepsilon_s/\Delta T$) and the coke advanced with the mean of the old and new
# gas profiles. Its initial state lies on the characteristic solution (at clock
# time $T_0 = \varepsilon_s L$, where $T - \varepsilon_s x \ge 0$ everywhere),
# so the only remaining error is numerical.

# %%
EPS_DEMO = 0.1                      # a bed whose gas transit is a tenth of the coking time
N_TR, T_SPAN = 300, 2.0
T0 = EPS_DEMO * 2.0


def transient_err(m, eps_solve=EPS_DEMO, route="newton", tol=1e-12):
    """Error in y of the full-transient march against y(x, T - eps x); the final y, the exact C, the bed."""
    b = Bed("PE", n=N_TR, route=route)
    y, C = pe_exact(b.x_c, T0 - EPS_DEMO * b.x_c)
    y, C = b.march_transient(eps_solve, y, C, T_SPAN, m, tol=tol)
    y_char, C_char = pe_exact(b.x_c, T0 + T_SPAN - EPS_DEMO * b.x_c)
    return float(np.abs(y - y_char).max()), y, C_char, b


M_TR = (750, 1500, 3000)
TR = {m: transient_err(m) for m in M_TR}
O_TR = [np.log2(TR[a][0] / TR[b][0]) for a, b in zip(M_TR, M_TR[1:])]
claims.value("fulltransient_vs_characteristic_y", TR[3000][0])
claims.bound("fulltransient_order_min", min(O_TR), min=0.95, max=1.05, basis="theory",
             note="backward Euler in y and a first-order coke update")
claims.bound("fulltransient_order_max", max(O_TR), min=0.95, max=1.05, basis="theory",
             note="as fulltransient_order_min")
_b3 = TR[3000][3]
C_QS = pe_exact(_b3.x_c, T0 + T_SPAN)[1]                     # eta read as t: no shift
GAP_DEMO = float(np.abs(C_QS - TR[3000][2]).max())
claims.value("fulltransient_eta_as_t_gap_C", GAP_DEMO, rtol=1e-6)
brk("eta read as t in the reference (no shift eps x)", "fulltransient_vs_characteristic_y",
    float(np.abs(TR[3000][1] - pe_exact(_b3.x_c, T0 + T_SPAN)[0]).max()))
_bad = [transient_err(m, eps_solve=EPS_DEMO / 2)[0] for m in M_TR]
_o_bad = [np.log2(_bad[i] / _bad[i + 1]) for i in range(2)]
brk("eps_s halved in the solve, not in the reference", "fulltransient_vs_characteristic_y", _bad[-1])
brk("eps_s halved in the solve, not in the reference", "fulltransient_order_min", min(_o_bad))
brk("eps_s halved in the solve, not in the reference", "fulltransient_order_max", max(_o_bad))
brk("eps_s = 0.2 instead of 0.1", "fulltransient_eta_as_t_gap_C",
    float(np.abs(pe_exact(_b3.x_c, 0.4 + T_SPAN)[1] - pe_exact(_b3.x_c, 0.4 + T_SPAN - 0.2 * _b3.x_c)[1]).max()))
LAG = transient_err(3000, route="deferred", tol=np.inf)[0]   # one sweep per step, correction lagged
claims.value("fulltransient_lagged_vs_characteristic_y", LAG)
brk("eps_s halved in the solve, not in the reference (lagged sweep)", "fulltransient_lagged_vs_characteristic_y",
    transient_err(3000, eps_solve=EPS_DEMO / 2, route="deferred", tol=np.inf)[0])


# the paper's own reactor: the closed-form cost of eta ~= t, largest over the window
def eta_t_cost(T, eps=EPS_PAPER, k=0):
    return float(np.abs(pe_exact(X401, T)[k] - pe_exact(X401, T - eps * X401)[k]).max())


def eta_t_cost_max(k, eps=EPS_PAPER):
    Ts = np.linspace(eps * 2.0, 5.0, 100)
    c = [eta_t_cost(T, eps, k) for T in Ts]
    i = int(np.argmax(c))
    if i in (0, Ts.size - 1):
        return c[i], Ts[i]
    r = minimize_scalar(lambda T: -eta_t_cost(T, eps, k), bounds=(Ts[i - 1], Ts[i + 1]), method="bounded",
                        options={"xatol": 1e-9})
    return -r.fun, float(r.x)


COST_Y, COST_C = eta_t_cost_max(0), eta_t_cost_max(1)
claims.value("eta_vs_t_cost_y_paper", COST_Y[0], rtol=1e-5)
claims.value("eta_vs_t_cost_C_paper", COST_C[0], rtol=1e-5)
brk("eps_s ten times the paper's", "eta_vs_t_cost_y_paper", eta_t_cost_max(0, 10 * EPS_PAPER)[0])
brk("eps_s ten times the paper's", "eta_vs_t_cost_C_paper", eta_t_cost_max(1, 10 * EPS_PAPER)[0])

display(Markdown(f"""
With $\\varepsilon_s$ exaggerated to {EPS_DEMO:g}, the full-transient pymrm solve ({N_TR} cells) lands on the
exact characteristic solution $y(x, T - \\varepsilon_s x)$ to {claims['fulltransient_vs_characteristic_y']:.2e} with
{M_TR[-1]} steps, first order in the step as the scheme is (observed orders {', '.join(f'{o:.3f}' for o in O_TR)} over
{', '.join(str(m) for m in M_TR)} steps), where reading $\\eta$ as $t$ would err by {GAP_DEMO:.3f} in $\\alpha c$:
the solver distinguishes the two cleanly. Taking the van Leer correction from the previous step, one sweep per
step instead of a Newton solve, is a different first-order time discretisation and lands at
{claims['fulltransient_lagged_vs_characteristic_y']:.2e}.

At the paper's actual separation ($\\varepsilon_s = {EPS_PAPER:.2e}$: {3600 * A2['t_res_hr']:.2f} s of gas transit against
a {V.t_process:g} hr run) the closed-form cost of $\\eta \\simeq t$, largest over the production window, is
{claims['eta_vs_t_cost_y_paper']:.2e} in $y$ (at $T = {COST_Y[1]:.2f}$) and {claims['eta_vs_t_cost_C_paper']:.2e}
in $\\alpha c$ (at $T = {COST_C[1]:.2f}$): the smallest cost of the four approximations.
"""))

# %% [markdown]
# ### The break table
#
# Every number above is registered as a claim; each row injects one defect
# through an argument or a parameter and reports what the claim becomes, and
# whether the claim's own check catches it. Rows a claim does not catch are kept:
# they show what that check is blind to.

# %%
print(f"{'injected defect':<78} {'claim':<40} {'clean':>11} {'broken':>11}  caught")
for row, metric, clean, broken, caught in BREAK:
    is_bound = claims.metrics[metric]["kind"] == "bound"
    if isinstance(clean, bool) or isinstance(broken, (bool, np.bool_)):
        shown, br = str(bool(clean)), str(bool(broken))
    elif is_bound:
        shown, br = f"(here {clean:.0e})", f"{float(broken):.2e}"
    else:
        shown, br = f"{float(clean):11.5g}", f"{float(broken):11.5g}"
    print(f"{row[:78]:<78} {metric[:40]:<40} {shown:>11} {br:>11}  {'yes' if caught else 'NO'}")
_caught = {m for _, m, _, _, c in BREAK if c}
_structural = sorted(k for k, c in claims.metrics.items() if c.get("structural"))
_open = sorted(k for k in claims.metrics if k not in _caught and k not in _structural)
print(f"\n{len(BREAK)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"structural: {', '.join(_structural) or 'none'}; open: {', '.join(_open) or 'none'}")
print("rows that do not fail their claim: "
      + ("; ".join(f"{r} -> {m}" for r, m, _, _, c in BREAK if not c) or "none"))

# %% [markdown]
# **Structural checks, named.** They pin the transcription, not the numerics:
# the sympy residuals of (32)-(33) and (36)-(37) and the series coefficients are
# identically zero once the transcription is right; the swap symmetry of the PE
# pair, the PH inlet value $W(0, T) = s$ and the CE inlet anchor $C(0, T) = 0$
# hold by construction; and the mixed-mechanism flat profile at $w = 1/2$ is
# exact because the coke source is then $\tfrac12$ whatever $y$ is.
#
# **What no perturbation on this page can detect**: a systematic
# mis-transcription of the *dimensionless groups themselves* would move every
# route (closed forms, ODE reductions and the pymrm bed) together. The only
# guards against that class are the Appendix-2 printed intermediates (which pin
# $a$ and $b$ through $aL = 2.0$ and $\alpha b t = 5$) and the recomputed
# Figs. 1 and 2 and the PE and PH curves of Fig. 4 agreeing with the printed ones. They do **not** pin $\alpha$
# and $K$ separately, which enter only as the authors' order-of-magnitude
# estimates and cannot be validated from this paper. Stated so the reader does
# not mistake agreeing routes for independent witnesses of the scaling.

# %% [markdown]
# ## What pymrm adds
#
# The paper needs no computer to *state* its result, and this page reproduces
# rather than validates it: no measurement exists to validate against. Most of
# the audit is carried by closed forms and by the eq. 29 route, for the parallel
# case and, under the paper's own substitution, for the consecutive one (SciPy
# integration). pymrm supplies the
# finite-volume bed: `ConvFluxTVD` gives the van Leer fluxes with their exact
# Jacobian, so each gas profile is a `newton` solve that reports success, and
# the outlet is a boundary dictionary plus one constant matrix; the same class
# also runs full $\gamma$ (the paper has the series (30), for small $z$), the full transient (which the paper reduces
# exactly by $\eta = t - z$), and two cases that the paper names and does not solve, the coking reaction deactivated as
# well (p. 192) and the mixed source (p. 199). It meets every exact solution at its measured order. The
# numbers it adds are below.

# %%
display(Markdown(f"""
- **The four approximations become measurements.** $\\gamma = 0$ costs {100 * G_PAPER:.2f} % at the paper's own
  $\\gamma$ and {100 * G_BOUND:.2f} % at its printed validity bound; the four-term series is within
  {100 * claims['ce_series_relerr_bed_T1']:.2f} % along the bed at $\\alpha b\\eta = 1$ and
  {100 * claims['ce_series_relerr_x2_T2']:.1f} % off at its claimed corner (four terms after $-az$; without the fourth,
  {100 * claims['ce_series3_relerr_x2_T2']:.0f} %); the large-$\\eta$ patch under-counts
  carbon by {claims['ce_patch_dC_T10']:.3f} in $\\alpha c$ at $\\alpha b\\eta = 10$, a deficit that keeps growing
  logarithmically, so the printed Figs. 3(a) and 3(b) beyond $\\alpha b\\eta = 2$ and the CE curves of Fig. 4 are low and the claim that the approximation improves with $\\eta$
  is false in $c$; and $\\eta \\simeq t$ costs {claims['eta_vs_t_cost_y_paper']:.1e} in $y$ for the paper's reactor.
- **One bed meets all three exact solutions**, with errors at 400 cells and 480 steps of
  {claims['pe_maxerr_y_n400']:.1e} (PE), {claims['ph_maxerr_y_n400']:.1e} (PH) and
  {claims['ce_maxerr_y_n400']:.1e} (CE) in $y$; observed orders {min(ORD['PE'][0]):.2f}-{max(ORD['PE'][0]):.2f} (PE) and
  {min(ORD['PH'][0]):.2f}-{max(ORD['PH'][0]):.2f} (PH), and {min(ORD['CE'][0]):.2f} rising to
  {max(ORD['CE'][0]):.2f} on 800 cells (CE); each axis on its own {min(OX['orders']):.3f}-{max(OX['orders']):.3f}
  in $x$ and {min(OT['orders']):.3f}-{max(OT['orders']):.3f} in $T$.
- **Four more cases** run in the same class: full $\\gamma$ (agreeing
  with the eq. 29 route to {claims['pymrm_vs_eq29_gamma002']:.1e}), the parallel case with the coking reaction
  deactivated as well, the mixed parallel+consecutive source, and the full transient with
  $\\varepsilon_s\\,\\partial y/\\partial T$ retained. The paper names the second and the third and does not solve them.
- **The Voorhies comparison depends on whether the coking reaction is itself deactivated.** The
  parallel-exponential exponent stays above 1 when it is not, and falls from {claims['pe2_slope_T1']:.2f} to
  {claims['pe2_slope_T316']:.2f} between $\\alpha b\\eta$ = {W_LO:g} and {W_HI:g} ($aL = 2$) when it is, past all
  five quoted values.
- **The diagnostic gets an amplitude.** The paper gives the *sign* of the profile. With two half-bed samples at
  $\\alpha b\\eta = 5$ and $aL = 2$ the ascending profile needs assays of {100 * claims['diag_sigma_max_ce_base']:.1f} %
  and the descending one of {100 * claims['diag_sigma_max_pe_base']:.1f} %; with three equal sections the descending one
  needs {100 * claims['diag_sigma_pe_3_sections']:.1f} % and with ten {100 * claims['diag_sigma_pe_10_sections']:.0f} %
  ($\\sigma$ relative to the bed average, two sigma on a fitted line). The descending profile fades as $1/t$ with the
  exponential law and as $1/\\sqrt{{t}}$ with the hyperbolic one, the ascending one roughly as $1/\\ln t$.
- **The ridge of the parallel-exponential case in closed form**: $x^* = \\ln(e^T-1)$, the travelling hot spot of Sec. 7(b) (its speed falls from 2
  at the inlet towards 1 in canonical variables). The paper does not print this form.
"""))

# %% [markdown]
# ## Reuse
#
# | Change | Where |
# |---|---|
# | Another activity law | `Bed(..., activity=phi)`, any callable of the coke; `gcoef` and `coke_rate` hold the mechanism |
# | Coking reaction deactivated or not | `Bed(..., coking_deactivated=True)` multiplies the coking rate by the same activity |
# | Another coke source | `coke_rate`; the mixed source `Bed("MIX", w_mix=w)` is the template |
# | A bed whose gas transit is not fast | `Bed.march_transient(eps, ...)` keeps $\varepsilon_s\,\partial y/\partial T$ with the same operators |
# | Another limiter | `Bed(..., limiter=...)`, any pymrm limiter; `None` is first-order upwind |
# | Outlet handling | `Bed(..., outlet=...)`: the extrapolated face (second order), `"outflow"` or `"zero_gradient"` (both first order at the outlet cell, measured above) |
#
# - **For any transient-deactivation or moving-front bed** (aging
#   chromatography columns, adsorbent poisoning): the pattern, a quasi-steady gas phase solved
#   at frozen solid state and the solid state marched in slow time with both
#   axes refined, is `S4`+`S5` and is the standard reduction whenever gas transit
#   is fast against the process that ages the bed. The $\varepsilon_s$ cell
#   shows how to check that assumption *inside* the same operators rather than
#   assert it. Deactivation inside the pellet is treated in `B2.6` (poison front) and
#   `B2.4` (pore blockage).
# - **The outlet face.** `{"outflow": True}` puts the last cell value on the
#   outlet face, exact for a stirred volume and an $O(h)$ error for a
#   discretised profile with a gradient there; the zero-gradient dictionary
#   does no better. Add the constant extrapolation correction (as `Bed` does),
#   and read the outlet from the face the operators transport.
# - **Record on the step grid.** Comparing a marched profile at the first step
#   *past* a target time produces a spurious first-order "scheme error"
#   ($\mathcal{O}(\Delta t)$, since $\partial c/\partial t \sim 1$); the break
#   table keeps the measurement.
# - **Separate the axes before quoting an order.** An error against the exact
#   solution on a fixed time grid mixes in the time error; differences between
#   grids at a fixed step count (for $x$) or between step counts on a fixed
#   grid (for $T$) cancel the other axis exactly or to leading order.
# - **Related pages**: `B2.1` (Voorhies, the empirical law this paper argues
#   against), `B2.3`/`B2.4` (the rest of the deactivation ladder), `C2.10`/`D3.4`
#   (Froment's o-xylene kinetics and reactor), `A2.1` (outward-normal bc
#   conventions), `J1.7` (Rosen's fixed-bed adsorption breakthrough, in the same time variable $t - z/v$;
#   closed form, no pymrm operator).
# - **Fit/test, one line**: nothing on this page is fitted; every number is
#   reproduction of, or internal consistency between, printed equations and
#   printed arithmetic: data tier 6, no measurement exists in the source.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

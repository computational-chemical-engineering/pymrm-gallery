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
# title: "Ammonia converter: is Dyson and Simon's Eq 39 good enough to size the beds?"
# description: "Two chosen four-bed ammonia converters on the printed kinetics of Dyson and Simon (1968): the bed volumes with the printed effectiveness-factor polynomial against the printed pellet model, solved at every quadrature node with pymrm."
# categories: [sec:D, struct:S2, struct:S8, tier:T0, data:tier4, phase:gas-solid]
# date: 2026-12-07
# ---
#
# # Ammonia converter: is Dyson and Simon's Eq 39 good enough to size the beds?
#
# **Catalog ID:** `D3.2` · **Structures:** `S2` (adiabatic plug-flow bed), `S8` (a pellet solve nested in every quadrature node of every bed) · **Tier:** T0
#
# **For the two ammonia converters designed on this page, with the heat capacity and bed inlet temperature chosen here, the shortcut that Dyson and Simon (1968) print, the rate times a polynomial for the effectiveness factor (Eqs 40 and 39), gives the bed volume within 4% of their own pellet model for 19 of 21 beds; the last intercooled bed at 150 and 225 atm comes out 9% and 13% too small.**
# In those two beds, and in none of the others, the polynomial is above 1. So evaluate it along your bed first, and where it comes near or above 1, solve the pellet. The pellet model is Eq 37 as printed, with the compressibility that the paper leaves without a value taken in two ways.
# The converters are designs of this page, and nothing is compared with plant data.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "D3.2-dyson-simon-ammonia-converter"  # equals the page directory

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
# Imports. pymrm contributes the pellet solve at every quadrature node (page B1.1's finite-volume Pellet through page C2.3's
# effectiveness_pellet: construct_grad, construct_div, NumJac, newton), find_roots (equilibrium, uncapped exits, the maximum-rate temperature, noses, the Eq 39 = 1 root count in the last beds),
# observed_orders and residual_check. The bed quadrature is numpy (model.py, closed_form.py); the maximum-rate locus solves its stationarity condition with find_roots.
import importlib.util
import re
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm import NewtonBreakdown
from pymrm.checks import find_roots, observed_orders, residual_check
from gallery_utils import Claims, assert_check_values, cite_data, load_claims, load_data, load_meta
import closed_form as cf
import model as D

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def page_module(page):
    """Import another page's model.py: from the checkout, else from GitHub at GALLERY_REF."""
    src = next((p / "pages" / page / "model.py" for p in (Path.cwd(), *Path.cwd().parents)
                if (p / "pages" / page / "model.py").is_file()), None)
    if src is None:
        src = _shared / f"{page}-model.py"
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/computational-chemical-engineering/"
            f"pymrm-gallery/{GALLERY_REF}/pages/{page}/model.py", src)
    name = page.split("-")[0].replace(".", "_") + "_model"
    spec = importlib.util.spec_from_file_location(name, src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod            # dataclasses look their module up while defining
    spec.loader.exec_module(mod)
    return mod


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


# %% [markdown]
# ## Background
#
# Dyson and Simon (1968) print a Temkin-type rate law for ammonia synthesis, the diffusion model of a spherical pellet and a polynomial for its
# effectiveness factor (Eq 39, Table I), and use the product of the two as Eq 40 (p. 610). They print no bed volumes, feed rate, heat of reaction or heat capacity. This page builds two four-bed converters of its own choosing
# (a cold-shot "quench" converter and an intercooled one) at 150, 225 and 300 atm and asks whether Eq 40 with Eq 39 is good enough to size the beds, or whether the pellet must be solved.
# The bed volume is an integral of 1/(V3 ξ) over the conversion, so small values of V3 near equilibrium can increase the contribution to bed volume.
# The last beds of the chosen converters end at the selected fraction of equilibrium conversion or at the temperature cap.
#
# **Source.** D. C. Dyson and J. M. Simon, *A Kinetic Expression with Diffusion Correction for Ammonia Synthesis on Industrial Catalyst*, Ind. Eng. Chem.
# Fundam. **7**(4), 605-610 (1968), doi 10.1021/i160028a013, read in full from the page images (journal page = PDF page + 604). It is the document of page
# C2.3, which holds the rate law, the printed pellet model and the polynomial; this page imports them and does not rebuild them. Dyson and Simon name Temkin and Pyzhev in the abstract (1940 is the catalogue's citation), cite Temkin (1950) for the rate form and use
# the converter measurements of Nielsen, Kjaer and Hansen (1964); they also cite Nielsen (1956) for diffusivity and catalyst corrections. These works were **not consulted** and the page claims nothing about them.
#
# **What the paper prints about a reactor** (every statement is attributed to where it is printed):
#
# - the plug-flow mole balance of its *laboratory* converter, for a feed without ammonia, Eqs 14 and 15 (p. 606): "The plug flow model is assumed for the
#   laboratory converter whose feed contained no ammonia";
# - Eq 40 (p. 610), Rate = V3 ξ with ξ from Eq 39, for catalyst of 6 to 10 mm;
# - Figure 2 (p. 607): rate contours in the conversion-temperature plane at 150 atm for a stoichiometric inert-free mixture, with temperature in degrees
#   Fahrenheit, and a four-segment "plausible cold shot trajectory". The text says that "a trajectory calculated for a plausible set of industrial
#   conditions is displayed, so that one may observe the approximate region of the $\eta$, T plane which is of industrial importance" (p. 607, across the column break); the conditions are not printed.
#   R4 compares this trajectory with the bed that fails at 150 atm;
# - Figure 4 (p. 608): calculated minus measured exit ammonia for Nielsen's experimental converter, again without the run conditions (the integration is
#   named on p. 607: the Kutta-Merson algorithm).
#
# **What it does not print:** bed volumes, a feed rate, the heat of reaction, a heat capacity, or the conditions of the trajectory in Figure 2 other than its inlet gas (its four beds can only be read from the drawing).
# The Figure 2 trajectory is shown for orientation only. The paper says that "in both figures the inlet mixture to the reactor is considered to be an inert-free, stoichiometric mixture of hydrogen and nitrogen" (p. 607); this page's beds carry the reference mixture with 12.7 % inerts (p. 609).
# The paper omits inputs needed to reproduce its converter computations from the paper alone, and this page does not attempt that reproduction. From the printed
# kinetics the page derives the condition for maximum rate and solves it numerically; it checks five digitised Figure 2 contour maxima against the resulting locus. With a design of its own
# choosing it can decide the question above.
#
# **Case-file corrections.** The case file speaks of a conversion-temperature plane "at 50 atm": Figure 2 is at 150 atm and Figure 3 at 300 atm. It says the
# paper has no multi-bed quench design: right for design data, but Figure 2 does draw a four-bed cold-shot trajectory (without conditions). C2.3's note that
# Figure 2's plotted trajectory "stays below 1000 °F, about 810 K" stands; the hottest vertex read on this page is printed in "The data" below.
#
# **Inputs used by this page (details and reasons below):** the chosen heat capacity, inlet and cold-shot state, bed inlet and limit temperatures, exit rule, one four-bed
# layout per converter and verdict thresholds, plus the derived heat of reaction, the pressures printed in Table I and C2.3's four readings.
#
# **How the verdict is set.** The converters and the thresholds (AGREE within 1 % of the band, FAIL at 5 % or more) were fixed in the plan, with the planner's check values known; the page measures its own numbers and reports them as found.
# The band is the range of the pellet-model volume over the readings admitted. The counts depend on which readings are admitted, so R4 prints them for Eq 37 as printed alone (the reference of the opening) and for all four readings,
# and also with another bed inlet temperature, other heat capacities and thresholds of 2 % and 10 %.

# %% [markdown]
# ## The published model
#
# Paper equations retain their printed numbers. Entries marked "page" use this page's own labels and introduce notation for its derivations and choices.
#
# | id | statement | where | code |
# |---|---|---|---|
# | Eqs 1, 4, 5, 19 | rate law $V_3 = 2k(K_a^2 a_1 (a_2^3/a_3^2)^\alpha - (a_3^2/a_2^3)^{1-\alpha})$, with $a_i = X_i \gamma_i P$ and $\alpha = 0.5$ in Eq 19 | pp. 605-607 | `C2.rate_nh3` (page C2.3) |
# | Eq 2 | $K_a(T)$ (Gillespie and Beattie constant) | p. 605 | `C2.ka_gillespie_beattie` |
# | Eqs 6 to 8 | pure-component fugacity coefficients $\gamma_2$, $\gamma_1$, $\gamma_3$ | p. 606 | `C2.fugacity_coefficients` |
# | Eqs 11 to 13 | mole fractions from the conversion $\eta$ of nitrogen | p. 606 | `C2.mole_fractions` |
# | Eqs 14, 15 | plug flow, $d\eta/dz = -(A/F_1^0)V_1$, $V_1 = -V_3/2$ | p. 606 | `D.bed_integral` |
# | Eq 18 | $k = 8.849\times10^{14} e^{-40{,}765/RT}$, $R = 1.987$ | p. 607 | `C2.k_reverse` |
# | Eq 39, Table I | $\xi$ as a cubic polynomial in $T$ and in $\eta$, three pressures | p. 609, 610 | `C2.effectiveness_eq39` |
# | Eq 40 | Rate $= V_3 \cdot \xi$ | p. 610 | `D.bed_integral(v3, xi, ...)` |
# | pellet | Eqs 22 to 38, mapped onto page B1.1's `Pellet` by C2.3 | pp. 608-609 | `C2.effectiveness_pellet` |
# | D1 | **page:** bed volume $W = F_1^0 I$, with volume per unit reference-basis N$_2$ flow $I = \int 2\,d\eta/(V_3\xi)$ (Eqs 14, 15 and 40, with $\xi = 1$ for fine catalyst) | Eqs 14, 15, 40 | `D.bed_integral` |
# | D3 | **page:** ideal-gas heat of 1/2 N$_2$ + 3/2 H$_2$ = NH$_3$ from Eq 2 by van 't Hoff, $\Delta H^0_{1/2} = R T^2\, d\ln K_a/dT$ (the paper prints no heat of reaction) | Eq 2 | `D.dh0_half_cal` |
# | D4 | **page:** Lewis-Randall correction with Eqs 6 to 8, $\Delta H = 2\Delta H^0_{1/2} - R T^2(-g_1 - 3 g_2 + 2 g_3)$, $g_i = (\partial\ln\gamma_i/\partial T)_P$ | Eqs 4 to 8 | `D.dh_real_full_cal` |
# | D5 | **page:** adiabatic line $T = T_\mathrm{in} + \Delta T_\mathrm{ad}(\eta - \eta_\mathrm{in})$, $\Delta T_\mathrm{ad} = x_1^0(-\Delta H)/c_p$ | page | `D.adiabatic_line` |
# | D6 | **page:** every stream is the reference mixture of Eq 39 advanced by the reaction alone, so $\eta = x_3/(2x_1^0(1+x_3))$ (Eq 13 inverted) | Eqs 11 to 13 | `D.eta_from_x3` |
# | D7, D8 | **page:** quench $s = (T_\mathrm{out} - T_\mathrm{in})/(T_\mathrm{out} - T_q)$, $\eta_\mathrm{mix} = (1-s)\eta_\mathrm{out} + s\eta_q$; intercooler at constant $\eta$ | page | `D.quench_step`, `D.intercool_step` |
# | D9 | **page:** a bed ends where $\eta = 0.9\eta_\mathrm{eq}(T)$ or at $T_\mathrm{cap}$ | page | `D.bed_exit` |
# | D11 | **page:** maximum-rate locus at fixed composition: $K_a^2/Q = E_b^{\ast}/(E_b^{\ast} + \Delta H)$, $E_b^{\ast} = E + RT^2(1-\alpha)(2g_3 - 3g_2)$ | Eqs 1, 2, 6 to 8, 18 | `D.max_rate_temperature` |
#
# Eq 39 is a fit to the pellet model of the same paper; Eq 40 uses it to correct the rate for 6- to 10-mm catalyst. The paper adds that "several minor additional correction factors are necessary to correct this equation for the effects of particle size on reduction, poisoning, and catalyst aging (Nielsen, 1956)" (p. 610); this page leaves them out, so its volumes are for Eq 40 as it stands. This page tests that correction along its chosen beds.

# %% [markdown]
# ## Parameters and assumptions
#
# **Inputs:** the table gives the reason for each value.
#
# | quantity | value | why |
# |---|---|---|
# | heat capacity $c_p$ | 7.0 cal/(mol K) per reference-basis mole | round and in the range of a N$_2$/H$_2$ mixture; the paper gives no heat capacity, so the verdict is repeated at 6.3 and 7.7 |
# | heat of reaction | $\Delta H$ at $T_\mathrm{REF}$ = 723.15 K, held constant along a bed | the mid temperature of the range; derived from Eq 2 (D3, D4), not printed |
# | feed and cold shot | the reference mixture carrying 2.5 % NH$_3$ | recycle-like, and Figure 2's trajectory starts near $\eta$ = 0.055; an ammonia-free inlet is not computed (the fine-catalyst rate is singular as $\eta \to 0^+$) |
# | bed inlet $T_\mathrm{in}$ | 673.15 K | a round value inside the mapped domain of C2.3 (650 to 800 K), above its low end |
# | temperature cap $T_\mathrm{cap}$ | 793.15 K | inside the same domain, just below its upper end |
# | cold shot $T_q$ | 423.15 K | a cold feed gas |
# | exit rule | 0.9 of the equilibrium conversion at the bed's exit temperature, or $T_\mathrm{cap}$ | with the chosen inlet temperature, every bed stays within C2.3's mapped temperature range |
# | beds | four | Figure 2 draws four |
# | pressures | 150, 225, 300 atm | Table I |
# | readings | C2.3's four (the compressibility $\delta$ of Eq 34 and the inerts in Eq 37) | the paper gives no value of $\delta$; Eq 37 is taken as printed and with the inerts left out of its numerator; the pellet is solved under all four; the reference of the headline count is the band of the two readings with Eq 37 as printed, and the band of all four is the wider one (R4) |
# | pellet | sphere of equivalent radius 2.85 mm | "For industrial particles of 6- to 10-mm. range the particle radius is 2.85 mm" (p. 609), the value of C2.3's `CONSTANTS` |
# | thresholds | AGREE if $\vert{\rm dist}\vert \le 0.01$, FAIL if $\ge 0.05$, else MARGINAL | 1 % is the size of a bed one would not resize; 5 % is the smallest difference one would act on; fixed in the plan, with the planner's check values known |
# | quadrature | Gauss-Legendre, 3 panels of 16 points per bed in $\eta$ | checked against 6 panels of 16 |
#
# **Verdict metric (D13).** For each bed, $I$ is computed with the pellet under each of the four readings (finite volumes on 400 and 800 cells at every node,
# Richardson-extrapolated at second order), giving a band $[I_{\min}, I_{\max}]$ over the readings admitted (the two readings with Eq 37 as printed, or all four); $I_{39}$ is the same integral with Eq 39. dist is 0 inside the band,
# $(I_{39} - I_{\min})/I_{\min}$ below it and $(I_{39} - I_{\max})/I_{\max}$ above it. A verdict whose margin to its threshold is under ten of the bed's grid
# estimates ($|I_{800} - I_{400}|/3$ relative to $I$, the largest over the readings) is flagged "undecided".

# %%
C23_PAGE = "C2.3-dyson-simon-ammonia"
C = page_module(C23_PAGE)
B11 = page_module("B1.1-thiele-weisz-hicks")
CONST = dict(C.CONSTANTS)                         # the printed constants of page C2.3, never retyped
assert CONST["pellet_radius"] == 2.85              # mm, p. 609, quoted in the table above
DV = dict(D.DESIGN, x1_ref=C.REFERENCE_FEED[0])   # the CHOSEN design; x1_ref from the reference mixture of C2.3
PRESSURES = (150, 225, 300)
READINGS = {"A2aA3a": ("one", "printed"), "A2bA3a": ("lr", "printed"),
            "A2aA3b": ("one", "no_inerts"), "A2bA3b": ("lr", "no_inerts")}
AGREE_TOL, FAIL_TOL, UNDEC_FACTOR = 0.01, 0.05, 10.0
GL = (3, 16)                                      # panels, points per panel
NS = (400, 800)                                   # pellet cells for the verdict (Richardson at second order)
CP_VARIANTS = (6.3, 7.7)                          # the sensitivity to the chosen heat capacity
KINDS = (("quench", "Q"), ("intercooled", "I"))
LABELS = [(f"{K}{P}_b{k}", kind, P, k) for P in PRESSURES for kind, K in KINDS
          for k in (range(1, 5) if kind == "quench" else range(2, 5))]    # 21 distinct beds (bed 1 is shared)
print(f"{len(LABELS)} distinct beds; design: " + ", ".join(f"{k} = {DV[k]}" for k in ("cp", "T_ref", "x_nh3_in", "T_in", "T_cap", "T_q", "exit_frac", "n_beds")))

# %% [markdown]
# ## The data
#
# - `dyson-simon-1968-table1.csv` (Table I, Eq 39), loaded from page C2.3 with `load_data(..., page="C2.3-dyson-simon-ammonia")` and never retyped. **Findings of
#   that page about these rows, and whether each affects this page:** Table I reports coefficients to differing precision, and the effect on $I_{39}$ of half a unit in the last printed digit of each coefficient is bounded here (well below the thresholds); Eq 39 is a cubic in $T$ and $\eta$ with no cross term; on C2.3's sampled equilibrium line Eq 39 exceeds
#   1 on the low-temperature side of $T^*$ at each of the three pressures (C2.3's claims `r3_Tstar_P*`, loaded with `load_claims`, used below to split the beds descriptively); on C2.3's fixed map
#   (C2.3's rule: AGREE within its agreement tolerance of the band, FAIL at its failure tolerance or more from the band or with Eq 39 outside [0, 1]) the counts of FAIL
#   points per pressure, and where they lie, are printed below from its claims (some of the chosen beds sample the cold, near-equilibrium
#   region); the values of $\delta$ and the inert-free form of Eq 37 are C2.3's reconstructions, which is why R4 gives the counts for Eq 37 as printed alone and for the band of all four readings; and C2.3's solve gives the opposite
#   void-fraction trend to the one stated in the paper, consistent with Eq 33 (this page uses the authors' estimated void fraction and draws no conclusion about that trend).
# - `dyson-simon-1968-fig2-noses.csv`: five maxima of Figure 2's printed contours (p. 607), digitised for this page from the 300 dpi page image with a
#   calibration on the printed ticks; the conversion reading error is ±0.0025. **A claim rests on them** (the count of noses within the reading error of the
#   locus). Temperatures are given in °F as printed; each nose also carries the 1-pixel interval of its flat top.
# - `dyson-simon-1968-fig2-trajectory.csv`: vertices of Figure 2's "plausible cold shot trajectory", read by eye (±4 °F, ±0.004). **Orientation only; no claim
#   of this page rests on it** (page C2.3 counts Eq 39 against its pellet solves along it) and no design input comes from it except that the chosen inlet lies near its start.
# - `check_values.csv`: 185 independent check values computed from the paper's equations by a separate script (numpy and scipy, no pymrm, no page code): complex-step
#   heats, the locus and the noses, both converters, the bed integrals by quad and by a march in bed volume, and the pellet by shooting. The page's functions
#   reproduce every row before the first claim.

# %%
TABLE = load_data("dyson-simon-1968-table1.csv", page=C23_PAGE)
TABLE_STR = load_data("dyson-simon-1968-table1.csv", page=C23_PAGE, dtype=str)
NOSES = load_data("dyson-simon-1968-fig2-noses.csv", page=PAGE)
TRAJ = load_data("dyson-simon-1968-fig2-trajectory.csv", page=PAGE)
C23_CLAIMS = load_claims(C23_PAGE)
say("C2.3's rule on its fixed map: AGREE within <<at:.2f>> of the band, FAIL at <<ft:.2f>> or more from the band or with Eq 39 outside [0, 1]. Eq 39 FAILs at <<f1:d>>, <<f2:d>> and <<f3:d>> points at 150, 225 and 300 atm "
    "(<<c:d>> near equilibrium at 730 K or below, <<h:d>> hot at low conversion, <<e:d>> elsewhere).",
    at=C23_CLAIMS["r3_agree_tolerance"], ft=C23_CLAIMS["r3_fail_tolerance"], f1=C23_CLAIMS["r3_fail_P150"], f2=C23_CLAIMS["r3_fail_P225"], f3=C23_CLAIMS["r3_fail_P300"],
    c=C23_CLAIMS["r3_fail_cold_near_eq_total"], h=C23_CLAIMS["r3_fail_hot_low_total"], e=C23_CLAIMS["r3_fail_elsewhere_total"])
for f_, pg in (("dyson-simon-1968-table1.csv", C23_PAGE), ("dyson-simon-1968-fig2-noses.csv", PAGE),
               ("dyson-simon-1968-fig2-trajectory.csv", PAGE), ("check_values.csv", PAGE)):
    print(cite_data(load_meta(f_, page=pg)))
print(f"Table I rows at {list(TABLE.pressure_atm)} atm; {len(NOSES)} noses; {len(TRAJ)} trajectory vertices")
_TF = float(TRAJ["T_F"].max())
say("The hottest vertex of Figure 2's trajectory (orientation, read from the figure) reads <<tf:.0f>> °F, <<tk:.0f>> K.", tf=_TF, tk=(_TF - 32) / 1.8 + 273.15)

# %% [markdown]
# ## PyMRM implementation
#
# `C.effectiveness_pellet` (page C2.3) solves the printed pellet with page B1.1's `Pellet("sphere", n_r)`: `construct_grad` with the outward-normal Neumann
# centre and Dirichlet surface, `construct_div` with `nu = 2` for the sphere, `NumJac` on shape `(n_r, 1)` and `newton`, the surface flux read at the face. The
# rate term in $y$ is pointwise and has a diagonal Jacobian; the Laplacian contributes analytically to the residual Jacobian. This page calls it at **every Gauss-Legendre node of every bed**
# (48 nodes per bed, four readings, two grids), starting each solve after the first from the converged profile at the preceding node on that grid. Every
# solve is checked: `newton` must report success (`NewtonBreakdown` raises), and the effectiveness factor must lie in (0, 1); a failure
# stops the page, it is never skipped. `find_roots` is used for the equilibrium conversion, the uncapped bed exits, the maximum-rate temperature and the five noses (exactly one root, or an error); the Eq 39 = 1 scan counts the roots found in the two selected last intercooled beds. The bed quadrature, the adiabatic line and the mixing rules are numpy code in `model.py` with no import of
# C2.3; the rate, equilibrium and effectiveness callables are passed in, so the generic functions can serve another converter page.
#
# The page submits one job per bed, covering all four readings. The jobs are independent and deterministic, and their results are collected in submission order. They run in forked worker processes on Linux when several cores exist (`GALLERY_PROCESSES=1` forces one process), serially elsewhere; the whole page takes about 900 s on one core.

# %%
PELLETS = {}


def pellet(n):
    """One B1.1 Pellet per grid, assembled once."""
    if n not in PELLETS:
        PELLETS[n] = B11.Pellet("sphere", n_r=n)
    return PELLETS[n]


def setup_for(T, P, eta, reading, const=None):
    """The mapped pellet for one reading of delta (A2) and of Eq 37 (A3), as page C2.3."""
    delta_kind, eq37 = reading
    delta = 1.0
    if delta_kind == "lr":
        delta = C.compressibility_lr(T, P, C.mole_fractions(eta), const)
    return C.pellet_problem(T, P, eta, delta=delta, eq37=eq37, const=const)


def xi_fv(setup, n, y_init=None, face_read=False, **kw):
    """Finite-volume effectiveness factor on n cells, newton success checked; the converged profile is returned."""
    xi, y, _ = C.effectiveness_pellet(setup.T_K, setup.P_atm, None, pellet=pellet(n), setup=setup, y_init=y_init, **kw)
    if face_read:                                   # break row: surface rate read at the last cell centre, not the face
        xi = xi / float(setup.rate_y(y[-1]))
    if not 0.0 < xi < 1.0:
        raise RuntimeError(f"xi = {xi}")
    return xi, y


def eq_fn(P, const=None):
    return lambda T: C.equilibrium_conversion(T, float(P), const=const)


def v3_fn(P, const=None):
    return lambda T, e: np.real(C.rate_nh3(T, float(P), *C.mole_fractions(e), const=const))


def beds_for(kind, P, design=None, const=None):
    """The four beds of one converter (list of dicts, ``model.converter``)."""
    d = DV if design is None else design
    eta_feed = D.eta_from_x3(d["x_nh3_in"], d["x1_ref"])
    return D.converter(kind, eta_feed, float(P), eq_fn(P, const), CONST if const is None else const, d)


def bed_nodes_fv(P, bed, const=None, ns=NS, readings=None, face_read=False, solve_kw=None, gl=GL):
    """xi of every reading on every grid at the Gauss-Legendre nodes of one bed (warm start along the bed)."""
    readings = READINGS if readings is None else readings
    eta, w = D.bed_nodes(bed["eta_in"], bed["eta_out"], *gl)
    T = D.adiabatic_line(eta, bed["eta_in"], bed["T_in"], bed["dtad"])
    xi = {rn: {n: np.zeros(len(eta)) for n in ns} for rn in readings}
    for rn, rd in readings.items():
        prev = {n: None for n in ns}
        for i, (t_, e_) in enumerate(zip(T, eta)):
            s = setup_for(t_, float(P), e_, rd, const)
            for n in ns:
                xi[rn][n][i], prev[n] = xi_fv(s, n, y_init=prev[n], face_read=face_read, **(solve_kw or {}))
    return eta, w, T, xi


def solve_bed(label, P, bed, const=None, ns=NS, readings=None, face_read=False, solve_kw=None, gl=GL):
    """Everything one bed needs: nodes, rate, and the pellet xi of every reading and grid."""
    eta, w, T, xi = bed_nodes_fv(P, bed, const, ns, readings, face_read, solve_kw, gl)
    return dict(label=label, P=P, bed=bed, eta=eta, w=w, T=T, v3=v3_fn(P, const)(T, eta), xi=xi)


def run_all(design=None, const=None, ns=NS, readings=None, face_read=False, solve_kw=None, labels=None, gl=GL):
    """All distinct beds of both converters at the three pressures, one forked job per bed."""
    conv = {(kind, P): beds_for(kind, P, design, const) for kind, _ in KINDS for P in PRESSURES}
    jobs = [(lab, kind, P, k) for lab, kind, P, k in LABELS if labels is None or lab in labels]
    thunks = [(lambda lab=lab, kind=kind, P=P, k=k: solve_bed(lab, P, conv[(kind, P)][k - 1], const, ns, readings, face_read, solve_kw, gl))
              for lab, kind, P, k in jobs]
    out = cf.pmap(thunks)
    for r_, (lab, kind, P, k) in zip(out, jobs):
        r_["kind"] = kind
    return {r_["label"]: r_ for r_ in out}, conv


def integrals(res, factor=2.0, table=TABLE, rich=True):
    """Bed integrals (m3 bed h per kmol N2) at the stored nodes: fine catalyst, Eq 39 and the pellet of every reading and grid."""
    f = lambda xi: float(np.sum(res["w"] * factor / (res["v3"] * xi)))
    out = {"fine": f(np.ones_like(res["eta"])), "eq39": f(C.effectiveness_eq39(res["T"], res["eta"], res["P"], table))}
    for rn, d_ in res["xi"].items():
        ns = sorted(d_)
        out[rn] = {n: f(d_[n]) for n in ns}
        a, b = d_[ns[0]], d_[ns[1]]
        out[rn]["rich"] = f(b + (b - a) / 3.0)
        out[rn]["est"] = abs(out[rn][ns[1]] - out[rn][ns[0]]) / 3.0
    return out


def verdict(res, table=TABLE, factor=2.0, agree=AGREE_TOL, fail=FAIL_TOL, readings=None, ig=None):
    """D13 for one bed: band of the pellet I over the readings, dist of I39, class (0 AGREE, 1 MARGINAL, 2 FAIL), margin, undecided."""
    ig = integrals(res, factor, table) if ig is None else ig
    names = list(READINGS) if readings is None else readings
    Ir = [ig[rn]["rich"] for rn in names]
    dist = D.band_distance(ig["eq39"], Ir)
    est = max(ig[rn]["est"] / ig[rn]["rich"] for rn in names)
    a = abs(dist)
    if a >= fail:
        cls, margin = 2, a - fail
    elif a <= agree:
        cls, margin = 0, agree - a
    else:
        cls, margin = 1, min(a - agree, fail - a)
    return dict(dist=dist, cls=cls, margin=margin, est=est, undecided=bool(margin < UNDEC_FACTOR * est),
                lo=min(Ir), hi=max(Ir), I39=ig["eq39"], fine=ig["fine"])


# %%
t0 = time.time()
CHECK_ROWS = cf.check_rows(C, CONST, TABLE, TABLE_STR, lambda T, P, e, rd: setup_for(T, P, e, rd),
                           lambda T, e, P: C.effectiveness_eq39(T, e, P, TABLE), READINGS)
CHECK_DEV = assert_check_values(CHECK_ROWS, page=PAGE)
T_CHECK = time.time() - t0
print(f"check rows computed in (here {T_CHECK:.0f} s)")

# %% [markdown]
# ## Results
#
# ### R1. The heat of reaction the paper does not print, and the adiabatic rise
#
# The paper prints neither a heat of reaction nor a heat capacity. The ideal-gas heat of the reaction follows from Eq 2 (the Gillespie and Beattie equation for $K_a(T)$) by van 't
# Hoff (D3), and the departure from ideal gas from Eqs 6 to 8 with the Lewis-Randall rule the paper adopts (D4). The test condition TC of this page is 150 atm,
# 723.15 K and η = 0.20 of the reference mixture.

# %%
T_TC, P_TC, ETA_TC = 723.15, 150.0, 0.20
ETA_FEED = D.eta_from_x3(DV["x_nh3_in"], DV["x1_ref"])


def r1_values(const=None, design=None, **kw):
    c = CONST if const is None else const
    d = DV if design is None else design
    out = {"r1_dH0_half_TC": float(D.dh0_half_cal(T_TC, c))}
    out["r1_dH_real_TC"] = float(D.dh_real_full_cal(T_TC, P_TC, c))
    out["r1_LR_fraction_TC"] = (out["r1_dH_real_TC"] - 2.0 * out["r1_dH0_half_TC"]) / out["r1_dH_real_TC"]
    for P in PRESSURES:
        out[f"r1_dtad_P{P}"] = float(D.adiabatic_rise(float(P), c, d))
    out["r1_dH_complex_step_gap"] = abs(out["r1_dH_real_TC"] / cf.dh_real_cs(T_TC, P_TC, c) - 1.0)
    out["r1_dlnka_complex_step_gap"] = abs(float(D.dlnka_dT(T_TC, c)) / cf.dlnka_cs(T_TC, c) - 1.0)
    g = D.dlngamma_dT(T_TC, P_TC, c)
    gcs = cf.dlngamma_cs(T_TC, P_TC, c)
    out["r1_dlngamma_complex_step_gap"] = max(abs(float(a_) / b_ - 1.0) for a_, b_ in zip(g, gcs))
    out["r1_eta_in"] = float(D.eta_from_x3(d["x_nh3_in"], d["x1_ref"]))
    return out


R1 = r1_values()
say("At TC the ideal-gas heat of 1/2 N$_2$ + 3/2 H$_2$ = NH$_3$ is <<h0:.1f>> cal/mol NH$_3$ (derived from Eq 2; **not printed**); with the Lewis-Randall correction the heat "
    "of N$_2$ + 3 H$_2$ = 2 NH$_3$ is <<h:.1f>> cal/mol N$_2$, the correction being <<lr:.1%>> of it. With the CHOSEN $c_p$ the adiabatic rise per unit conversion is "
    "<<d1:.2f>>, <<d2:.2f>> and <<d3:.2f>> K at 150, 225 and 300 atm. The chosen inlet (2.5 % NH$_3$) is the reference mixture at $\\eta_\\mathrm{in}$ = <<ei:.7f>> "
    "(Eq 13 inverted). The analytic derivatives agree with complex-step derivatives to <<g1:.1e>> (heat), <<g2:.1e>> (d ln Ka/dT) and <<g3:.1e>> (d ln gamma/dT).",
    h0=R1["r1_dH0_half_TC"], h=R1["r1_dH_real_TC"], lr=R1["r1_LR_fraction_TC"], d1=R1["r1_dtad_P150"], d2=R1["r1_dtad_P225"], d3=R1["r1_dtad_P300"],
    ei=R1["r1_eta_in"], g1=R1["r1_dH_complex_step_gap"], g2=R1["r1_dlnka_complex_step_gap"], g3=R1["r1_dlngamma_complex_step_gap"])

# %% [markdown]
# ### R2. The maximum-rate locus and Figure 2
#
# At fixed composition and pressure the rate of the fine catalyst has a maximum in $T$ (D11): $K_a^2/Q = E_b^{\ast}/(E_b^{\ast} + \Delta H)$, a stationarity condition derived from Eqs 1, 2, 6 to 8
# and 18 (the frequency factor drops out; $\alpha$ cancels in $E_f^{\ast} - E_b^{\ast} = \Delta H$). At a smooth interior maximum of conversion along a calculated
# $V_3$ = const contour, $\partial V_3/\partial T = 0$ at fixed conversion. The page computes the locus for the stoichiometric, inert-free mixture at 150 atm, finds the conversion where $V_3$ on the locus equals each of the five digitised contour labels (a root, `find_roots`), and counts the noses whose conversion gaps lie within
# the reading error ±0.0025. The temperatures are orientation only (the tops are flat).

# %%
KA = lambda T, const=None: float(C.ka_gillespie_beattie(T, const))
FUG = lambda T, P, const=None: tuple(float(v) for v in C.fugacity_coefficients(T, P, const))
LB_PER_KMOL = cf.LBMOL_FT3_PER_KMOL_M3                      # lbmol/(ft3 h) per kmol/(m3 h)
F_OF_K = lambda T: (np.asarray(T) - 273.15) * 1.8 + 32.0    # deg F from K (the axis of Figures 2 and 3)


def mf_of(feed=None):
    return (lambda e: tuple(float(v) for v in C.mole_fractions(e))) if feed is None else \
           (lambda e: tuple(float(v) for v in C.mole_fractions(e, feed)))


def tm_model(eta, P, const=None, feed=None):
    """D11: T_m(eta) of the mixture at the pressure P (``model.max_rate_temperature``)."""
    c = CONST if const is None else const
    return D.max_rate_temperature(eta, float(P), mf_of(feed), lambda T: KA(T, const), lambda T, PP: FUG(T, PP, const), c)


def teq_model(eta, P, const=None):
    """Temperature at which the reference-mixture conversion eta is the equilibrium one (the rate vanishes): find_roots."""
    out = find_roots(lambda T: float(C.rate_nh3(T, float(P), *C.mole_fractions(eta), const=const)), 600.0, 1100.0, n_scan=100, xtol=1e-11)
    if len(out["roots"]) != 1:
        raise RuntimeError(f"teq_model: {len(out['roots'])} roots")
    return out["roots"][0]


def r2_values(const=None, route_const=None, **kw):
    c = CONST if const is None else const
    out = {}
    Tm = tm_model(ETA_TC, P_TC, const)
    x = mf_of()(ETA_TC)
    out["r2_Tm_TC"] = Tm
    out["r2_ratio_TC"] = D.max_rate_ratio(Tm, P_TC, x, lambda T: KA(T, const), lambda T, PP: FUG(T, PP, const), c)
    out["r2_Teq_TC"] = teq_model(ETA_TC, P_TC, const)
    out["r2_approach_TC"] = out["r2_Teq_TC"] - Tm
    out["r2_Tm_route_gap"] = abs(Tm - cf.tm_general(P_TC, ETA_TC, mf_of(), CONST if route_const is None else route_const))
    ideal = dict(c, ideal_gas=True)
    Tmi = tm_model(ETA_TC, P_TC, ideal)
    out["r2_Tm_ideal_TC"] = Tmi
    ri = D.max_rate_ratio(Tmi, P_TC, x, lambda T: KA(T, ideal), lambda T, PP: FUG(T, PP, ideal), ideal)
    out["r2_ideal_identity_gap"] = abs(ri - c["eq19_E"] / (c["eq19_E"] + 2.0 * cf.dh0_half_cs(Tmi, c))) / ri    # dH0 by complex step: independent of D3
    return out


R2 = r2_values()
LOCUS = pd.DataFrame({P: [tm_model(e, P) for e in (0.20, 0.25, 0.30)] for P in PRESSURES}, index=["eta 0.20", "eta 0.25", "eta 0.30"])
LOCUS.columns = [f"{P} atm" for P in PRESSURES]
print("T_m(eta) of the reference mixture, K")
print(LOCUS.round(2).to_string())
say("At TC the maximum-rate temperature is <<tm:.2f>> K, <<ap:.2f>> K below the equilibrium temperature <<te:.2f>> K of that composition. There $K_a^2/Q$ = <<r:.4f>>; "
    "with ideal gases it would be <<ri:.4f>> at <<tmi:.2f>> K (the classical $E/(E + 2\\Delta H^0_{1/2})$, which the closed form reproduces to <<ig:.1e>>). "
    "A second route (the root of the complex-step derivative of the rate itself) gives the same $T_m$ to <<rg:.1e>> K.",
    tm=R2["r2_Tm_TC"], ap=R2["r2_approach_TC"], te=R2["r2_Teq_TC"], r=R2["r2_ratio_TC"],
    ri=D.max_rate_ratio(R2["r2_Tm_ideal_TC"], P_TC, mf_of()(ETA_TC), lambda T: KA(T, dict(CONST, ideal_gas=True)),
                        lambda T, PP: (1.0, 1.0, 1.0), dict(CONST, ideal_gas=True)),
    tmi=R2["r2_Tm_ideal_TC"], ig=R2["r2_ideal_identity_gap"], rg=R2["r2_Tm_route_gap"])

# %%
STOICH = C.STOICH_FEED
NOSE_READ_ERR = 0.0025


def nose_claims(const=None, **kw):
    nv = nose_values(const)
    g = np.abs(nv["r2_nose_gaps"])
    return {"r2_nose_within_reading_error": int(np.sum(g < NOSE_READ_ERR)), "r2_nose_within_reading_error__margin": float(np.min(np.abs(NOSE_READ_ERR - g))),
            "r2_nose_gap_max": float(g.max()), "r2_nose_T_inside": nv["r2_nose_T_inside"]}


def nose_values(const=None, **kw):
    c = CONST if const is None else const
    rate = lambda T, e: float(C.rate_nh3(T, 150.0, *C.mole_fractions(e, STOICH), const=const))
    gaps, tin, rows = [], [], []
    for r_ in NOSES.itertuples():
        e_m, T_m = D.locus_nose(r_.contour_V3_lbmol_ft3_h / LB_PER_KMOL, 150.0, mf_of(STOICH), lambda T: KA(T, const),
                                lambda T, PP: FUG(T, PP, const), rate, c)
        gaps.append(e_m - r_.eta_nose)
        F = float(F_OF_K(T_m))
        tin.append(r_.T_lo_F <= F <= r_.T_hi_F)
        rows.append((r_.contour_V3_lbmol_ft3_h, r_.eta_nose, e_m, e_m - r_.eta_nose, F, r_.T_lo_F, r_.T_hi_F))
    return {"r2_nose_gaps": np.array(gaps), "r2_nose_T_inside": int(sum(tin)), "rows": rows}


NS_ = nose_values()
NOSE_TABLE = pd.DataFrame(NS_["rows"], columns=["V3 label", "eta read", "eta locus", "gap", "T locus / F", "T_lo / F", "T_hi / F"])
print(NOSE_TABLE.round(4).to_string(index=False))
NOSE_WITHIN = int(np.sum(np.abs(NS_["r2_nose_gaps"]) < NOSE_READ_ERR))
say("**Figure 2 against the locus.** <<n:d>> of <<t:d>> digitised noses lie within the reading error ±<<re:.4f>> of the locus; the gaps (locus minus reading) are "
    "<<gs>>, the smallest margin to the reading error is <<mg:.4f>>, and <<ti:d>> of <<t:d>> locus temperatures fall inside the flat-top intervals of the reading "
    "(orientation only). The locus is found by solving the stationarity condition derived from Eqs 1, 2, 6 to 8 and 18; agreement with the printed contours checks the use of those equations as read by page C2.3.",
    n=NOSE_WITHIN, t=len(NOSES), re=NOSE_READ_ERR, gs=", ".join(f"{g:+.4f}" for g in NS_["r2_nose_gaps"]),
    mg=float((NOSE_READ_ERR - np.abs(NS_["r2_nose_gaps"])).min()), ti=NS_["r2_nose_T_inside"])

# %%
eg = np.linspace(0.1, 0.6, 26)
fig, ax = plt.subplots(figsize=(7.2, 4.8))
ax.plot([tm_model(e, 150.0, feed=STOICH) for e in eg], eg, "C0", label="maximum-rate locus (D11), 150 atm, stoichiometric inert-free")
Tg = np.linspace(560.0, 930.0, 80)
ax.plot(Tg, [C.equilibrium_conversion(T, 150.0, STOICH) for T in Tg], "k", lw=1, label="equilibrium (rate = 0)")
ax.errorbar([(r.T_nose_F - 32) / 1.8 + 273.15 for r in NOSES.itertuples()], NOSES.eta_nose, yerr=NOSE_READ_ERR, fmt="s", color="C3", capsize=3,
            label="digitised Figure 2 noses (±0.0025)")
ax.plot((TRAJ["T_F"] - 32) / 1.8 + 273.15, TRAJ["eta"], "o--", color="0.5", ms=3, label="Figure 2 trajectory as read (orientation, other feed)")
ax.set_xlabel("temperature / K"); ax.set_ylabel("conversion of nitrogen")
ax.set_ylim(0, 0.7); ax.set_xlim(560, 930)
sec = ax.secondary_xaxis("top", functions=(lambda T: (T - 273.15) * 1.8 + 32.0, lambda F: (F - 32.0) / 1.8 + 273.15))
sec.set_xlabel("temperature / °F (the axis of Figure 2)")
ax.legend(fontsize=7, loc="upper right"); fig.tight_layout(); plt.show()

# %% [markdown]
# ### R3. Two chosen converters
#
# **Quench (Q)**: four adiabatic beds in series; after each of beds 1 to 3 a cold shot (423.15 K, the feed composition) is mixed in until the mixture is back at 673.15 K
# (D7), so the beds carry increasing flows (D10). **Intercooled (I)**: the same beds in series with the whole stream cooled to 673.15 K between them at constant
# conversion (D8). In both, a bed ends where it reaches 0.9 of the equilibrium conversion at its own exit temperature or 793.15 K (D9). Bed 1 is the same in both
# converters, so there are 7 distinct beds per pressure, 21 in all. For every bed the integral $I$ (m$^3$ of bed per kmol/h of reference-basis N$_2$ through the
# bed) is computed for fine catalyst, with Eq 39 and with the pellet under each of the four readings, by Gauss-Legendre in $\eta$ with the pellet solved at each of
# the 48 nodes on 400 and 800 cells and Richardson-extrapolated.

# %%
t0 = time.time()
RUN, CONV = run_all()
T_RUN = time.time() - t0
IG = {lab: integrals(r_) for lab, r_ in RUN.items()}
VER = {lab: verdict(RUN[lab]) for lab in RUN}
N_SOLVES = sum(len(r_["eta"]) * len(r_["xi"]) * len(NS) for r_ in RUN.values())
print(f"{len(RUN)} beds, {N_SOLVES} pellet solves, none failed (here {T_RUN:.0f} s)")

KIND_OF = {"Q": "quench", "I": "intercooled"}


def bed_table(P):
    rows = []
    for K, kind in KIND_OF.items():
        for b in CONV[(kind, P)]:
            lab = f"{K}{P}_b{b['bed']}" if not (K == "I" and b["bed"] == 1) else f"Q{P}_b1"
            ig, v = IG[lab], VER[lab]
            rows.append(dict(bed=f"{K}{b['bed']}", eta_in=b["eta_in"], eta_out=b["eta_out"], T_out=b["T_out"], exit=b["reason"][:4], s=b["s"],
                             flow=b["flow"], I_fine=ig["fine"], I_eq39=ig["eq39"], I_pel_lo=v["lo"], I_pel_hi=v["hi"], pel_over_fine=0.5 * (v["lo"] + v["hi"]) / ig["fine"],
                             dist=v["dist"], verdict="AGREE MARGINAL FAIL".split()[v["cls"]]))
    return pd.DataFrame(rows)


for P in PRESSURES:
    print(f"\n{P} atm (I in m3 bed h per kmol N2; bed 1 is shared)")
    print(bed_table(P).to_string(index=False, float_format=lambda v: f"{v:.5g}"))

# %%
def lab_of(K, b, P):
    """Label of a bed in ``RUN`` (bed 1 of the intercooled converter is the quench converter's bed 1)."""
    return f"{K}{P}_b{b['bed']}" if not (K == "I" and b["bed"] == 1) else f"Q{P}_b1"


def converter_totals(P, kind, what="fine", factor=2.0, conv=None):
    """Catalyst per unit reference-basis N2 of the total feed: sum of flow_k I_k (D10), at the stored nodes."""
    bs = CONV[(kind, P)] if conv is None else conv[(kind, P)]
    tot = 0.0
    for b in bs:
        r_ = RUN[lab_of(kind[0].upper(), b, P)]
        ig = integrals(r_, factor)
        tot += b["flow"] * (ig["fine"] if what == "fine" else ig["eq39"] if what == "eq39" else ig["A2aA3a"]["rich"])
    return tot


def r3_values(factor=2.0, conv=None, catalyst=True, **kw):
    """Summary numbers of the converters (``factor`` is the 2 of Eq 15; ``conv`` another set of beds)."""
    conv = CONV if conv is None else conv
    out = {"r3_exit_equilibrium_count": int(sum(b["reason"] == "equilibrium" for bs in conv.values() for b in bs)),
           "r3_beds_total": int(sum(len(bs) for bs in conv.values()))}
    for kind, K in KINDS:
        for P in PRESSURES:
            out[f"r3_final_eta_{K}{P}"] = conv[(kind, P)][-1]["eta_out"]
            if kind == "quench" and P == 150:
                for b in conv[(kind, P)][:3]:
                    out[f"r3_s_Q150_b{b['bed']}"] = b["s"]
            if catalyst:
                out[f"r3_catalyst_fine_{K}{P}"] = converter_totals(P, kind, "fine", factor, conv)
                out[f"r3_catalyst_pellet_{K}{P}"] = converter_totals(P, kind, "pellet", factor, conv)
    return out


RAT = {lab: 0.5 * (v["lo"] + v["hi"]) / v["fine"] for lab, v in VER.items()}
R3 = r3_values()
R3["r3_ratio_min"], R3["r3_ratio_max"] = min(RAT.values()), max(RAT.values())
RMAX = max(RAT, key=RAT.get)
say("**Converters (R3).** Final conversions of the chosen converters: quench <<q1:.4f>>, <<q2:.4f>>, <<q3:.4f>> and intercooled <<i1:.4f>>, <<i2:.4f>>, <<i3:.4f>> at 150, 225 and 300 atm. "
    "Catalyst per unit reference-basis N$_2$ of the total feed with the pellet (reading A2a/A3a): quench <<c1:.4f>>, <<c2:.4f>>, <<c3:.4f>> m$^3$ h/kmol at the three pressures, "
    "against <<f1:.4f>>, <<f2:.4f>>, <<f3:.4f>> for fine catalyst. The band-centre pellet integral exceeds the fine-catalyst integral by the factor <<rmin:.2f>> to <<rmax:.2f>> over the <<nb:d>> distinct beds "
    "(largest at <<rl>>). <<ne:d>> of the <<nt:d>> beds of the two converters end at 0.9 of the equilibrium conversion, the others at the temperature cap.",
    q1=R3["r3_final_eta_Q150"], q2=R3["r3_final_eta_Q225"], q3=R3["r3_final_eta_Q300"], i1=R3["r3_final_eta_I150"], i2=R3["r3_final_eta_I225"], i3=R3["r3_final_eta_I300"],
    c1=R3["r3_catalyst_pellet_Q150"], c2=R3["r3_catalyst_pellet_Q225"], c3=R3["r3_catalyst_pellet_Q300"],
    f1=R3["r3_catalyst_fine_Q150"], f2=R3["r3_catalyst_fine_Q225"], f3=R3["r3_catalyst_fine_Q300"], rmin=R3["r3_ratio_min"], rmax=R3["r3_ratio_max"],
    nb=len(RUN), rl=RMAX, ne=R3["r3_exit_equilibrium_count"], nt=R3["r3_beds_total"])

# %%
fig, axs = plt.subplots(2, 3, figsize=(11, 6.4), sharey=True)
TSTAR = {P: C23_CLAIMS[f"r3_Tstar_P{P}"] for P in PRESSURES}
CLS_COL = {0: "C2", 1: "C1", 2: "C3"}
for ia, (kind, K) in enumerate(KINDS):
    for ip, P in enumerate(PRESSURES):
        ax = axs[ia, ip]
        Tg = np.linspace(640.0, 830.0, 60)
        ax.plot(Tg, [C.equilibrium_conversion(T, float(P)) for T in Tg], "k", lw=1, label="equilibrium")
        eg = np.linspace(0.12, 0.5, 14)
        ax.plot([tm_model(e, P) for e in eg], eg, "C0:", lw=1, label="max-rate locus")
        ax.plot(TSTAR[P], C.equilibrium_conversion(TSTAR[P], float(P)), "k^", ms=6, label="T* of C2.3 (Eq 39 = 1 on equilibrium)")
        for b in CONV[(kind, P)]:
            lab = f"{K}{P}_b{b['bed']}" if not (K == "I" and b["bed"] == 1) else f"Q{P}_b1"
            ax.plot([b["T_in"], b["T_out"]], [b["eta_in"], b["eta_out"]], "-", color=CLS_COL[VER[lab]["cls"]], lw=2.2)
            if b["bed"] < 4:
                nxt = CONV[(kind, P)][b["bed"]]
                ax.plot([b["T_out"], nxt["T_in"]], [b["eta_out"], nxt["eta_in"]], "--", color="0.5", lw=1)
        ax.set_title(f"{KIND_OF[K]}, {P} atm", fontsize=9)
        if ia == 1:
            ax.set_xlabel("temperature / K")
        if ip == 0:
            ax.set_ylabel("conversion of nitrogen")
axs[0, 0].legend(fontsize=6, loc="upper right")
fig.suptitle("Beds coloured by verdict: green AGREE, orange MARGINAL, red FAIL", fontsize=9)
fig.tight_layout(); plt.show()

# %% [markdown]
# ### R4. The verdict
#
# For each bed: dist of Eq 39 from the band of the pellet integrals over the four readings (D13), and the class by the thresholds fixed above. A verdict is "undecided"
# when its margin is under ten of the bed's grid estimates.

# %%
CLASS = np.array([VER[lab]["cls"] for lab, *_ in LABELS])
UNDEC = np.array([VER[lab]["undecided"] for lab, *_ in LABELS])
GRID_EST = max(v["est"] for v in VER.values())
MIN_MARGIN = min(v["margin"] for v in VER.values())
VT = pd.DataFrame([dict(bed=lab, dist=v["dist"], verdict="AGREE MARGINAL FAIL".split()[v["cls"]], margin=v["margin"], grid_estimate=v["est"],
                        margin_over_estimate=v["margin"] / v["est"]) for lab, v in VER.items()])
print(VT.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
FAIL_LABELS = [lab for lab, v in VER.items() if v["cls"] == 2]
MARG_LABELS = [lab for lab, v in VER.items() if v["cls"] == 1]

# %%
LAST_I = ["I150_b4", "I225_b4"]
CLS_NAME = "AGREE MARGINAL FAIL".split()
PRINTED = [rn for rn, rd in READINGS.items() if rd[1] == "printed"]    # the two readings with Eq 37 as printed
BOUND4 = 0.04                                                           # the "within 4 %" of the opening


def printed_counts(ver, tag="r4p"):
    """Counts of a verdict set (band of the readings with Eq 37 as printed): classes and beds within BOUND4, each with its smallest margin."""
    out = {}
    for c_, nm in enumerate(("agree", "marginal", "fail")):
        sel = [lab for lab, v in ver.items() if v["cls"] == c_]
        out[f"{tag}_{nm}_total"] = len(sel)
        out[f"{tag}_{nm}_total__margin"] = min([ver[lab]["margin"] for lab in sel] or [np.inf])
    d_ = [abs(v["dist"]) for v in ver.values()]
    out[f"{tag}_within4_total"] = int(sum(x < BOUND4 for x in d_))
    out[f"{tag}_within4_total__margin"] = min(abs(x - BOUND4) for x in d_)
    return out


def verdict_claims(run=None, conv=None, table=TABLE, tstar=None, last_labels=LAST_I, printed=None, **vkw):
    """Every number of R4 from one set of runs: counts (each with its smallest margin), the bed numbers, the split by C2.3's T*."""
    run = RUN if run is None else run
    conv = CONV if conv is None else conv
    tstar = TSTAR if tstar is None else tstar
    ver = {lab: verdict(r_, table, **vkw) for lab, r_ in run.items()}
    vkw_p = {k_: v_ for k_, v_ in vkw.items() if k_ != "readings"}
    verp = {lab: verdict(r_, table, readings=PRINTED if printed is None else printed, **vkw_p) for lab, r_ in run.items()}
    out = printed_counts(verp)
    for lab in ("I150_b3", "I150_b4", "I225_b3", "I225_b4"):
        out[f"r4p_dist_{lab}"] = verp[lab]["dist"]
    out["r4p_under_I150_b4"], out["r4p_under_I225_b4"] = -verp["I150_b4"]["dist"], -verp["I225_b4"]["dist"]
    sets = {c_: [lab for lab, v in ver.items() if v["cls"] == c_] for c_ in (0, 1, 2)}
    for c_, nm in enumerate(("agree", "marginal", "fail")):
        out[f"r4_{nm}_total"] = len(sets[c_])
        out[f"r4_{nm}_total__margin"] = min([ver[lab]["margin"] for lab in sets[c_]] or [np.inf])
    out["r4_agree_quench"] = sum(lab.startswith("Q") for lab in sets[0])
    out["r4_agree_quench__margin"] = out["r4_agree_total__margin"]
    out["r4_agree_intercooled"] = sum(lab.startswith("I") for lab in sets[0])
    out["r4_agree_intercooled__margin"] = out["r4_agree_total__margin"]
    out["r4_fail_is_last_intercooled_150_225"] = bool(sorted(sets[2]) == sorted(last_labels))
    for lab in ("Q150_b1", "I150_b3", "I150_b4", "I225_b3", "I225_b4"):
        out[f"r4_dist_{lab}"] = ver[lab]["dist"]
    out["r4_min_agree_margin"] = out["r4_agree_total__margin"]
    n_roots, ximin = 0, {}
    for lab in last_labels:
        b = run[lab]["bed"]
        row = D.table_row(table, run[lab]["P"])
        n_roots += len(D.xi39_line_roots(b["eta_in"], b["eta_out"], b["T_in"], b["dtad"], row))
        ximin[lab] = D.xi39_line_min(b["eta_in"], b["eta_out"], b["T_in"], b["dtad"], row)
        out[f"r4_xi39_min_{lab}"] = ximin[lab]
    out["r4_xi39_roots_in_last_beds"] = n_roots
    ximax = {lab: D.xi39_line_max(run[lab]["bed"]["eta_in"], run[lab]["bed"]["eta_out"], run[lab]["bed"]["T_in"], run[lab]["bed"]["dtad"],
                                  D.table_row(table, run[lab]["P"])) for lab in run}
    out["r4_xi39_above1_beds"] = sum(v_ > 1.0 for v_ in ximax.values())
    out["r4_xi39_above1_beds__margin"] = min(abs(v_ - 1.0) for v_ in ximax.values())
    ratio = {lab: v["I39"] / v["fine"] for lab, v in ver.items()}
    out["r4_I39_below_fine"] = int(sum(r_ < 1.0 for r_ in ratio.values()))
    out["r4_I39_below_fine__margin"] = min(abs(r_ - 1.0) for r_ in ratio.values())
    gap = {lab: run[lab]["bed"]["T_out"] - tstar[run[lab]["P"]] for lab in run}
    below = [lab for lab in run if gap[lab] < 0.0]
    above = [lab for lab in run if gap[lab] >= 0.0]
    out["r4_below_Tstar_beds"], out["r4_above_Tstar_beds"] = len(below), len(above)
    out["r4_below_Tstar_agree"] = sum(ver[lab]["cls"] == 0 for lab in below)
    out["r4_above_Tstar_agree"] = sum(ver[lab]["cls"] == 0 for lab in above)
    out["r4_above_Tstar_max_dist"] = max(abs(ver[lab]["dist"]) for lab in above)
    tm = min(abs(g_) for g_ in gap.values())
    for nm in ("below_Tstar_beds", "above_Tstar_beds", "below_Tstar_agree", "above_Tstar_agree"):
        out[f"r4_{nm}__margin"] = tm
    rat = {lab: 0.5 * (v["lo"] + v["hi"]) / v["fine"] for lab, v in ver.items()}
    out["r3_ratio_min"], out["r3_ratio_max"] = min(rat.values()), max(rat.values())
    out["r4_largest_grid_estimate"] = max(v["est"] for v in ver.values())
    out["r4_min_margin_over_estimate"] = min(v["margin"] / v["est"] for v in ver.values())
    out["r4_undecided_beds"] = int(sum(v["undecided"] for v in ver.values()))
    out["r4_undecided_beds__margin"] = out["r4_min_margin_over_estimate"]
    return out, ver


R4, _ = verdict_claims()
TSTAR_GAP = {lab: RUN[lab]["bed"]["T_out"] - TSTAR[RUN[lab]["P"]] for lab in RUN}
print({k: v for k, v in R4.items() if not k.endswith("__margin")})

# %%
def cp_claims(cps=CP_VARIANTS, tags=("6p3", "7p7"), tstar=None):
    """The verdict counts of the whole converter family at other heat capacities."""
    out = {}
    for cp, tag in zip(cps, tags):
        run, conv = run_all(design=dict(DV, cp=cp))
        r4, ver = verdict_claims(run, conv, last_labels=LAST_I, tstar=tstar)
        for nm in ("agree", "marginal", "fail"):
            out[f"r4_cp{tag}_{nm}"] = r4[f"r4_{nm}_total"]
            out[f"r4_cp{tag}_{nm}__margin"] = r4[f"r4_{nm}_total__margin"]
        for nm in ("agree", "marginal", "fail", "within4"):
            out[f"r4p_cp{tag}_{nm}"] = r4[f"r4p_{nm}_total"]
            out[f"r4p_cp{tag}_{nm}__margin"] = r4[f"r4p_{nm}_total__margin"]
        if tag == "6p3":                                # the lower variant, quoted in Reuse
            out["r4_cp6p3_above_Tstar_beds"] = r4["r4_above_Tstar_beds"]
            out["r4_cp6p3_above_Tstar_notagree"] = r4["r4_above_Tstar_beds"] - r4["r4_above_Tstar_agree"]
            out["r4_cp6p3_above_Tstar_max_dist"] = r4["r4_above_Tstar_max_dist"]
        fl = [lab for lab, v in ver.items() if v["cls"] == 2]
        out[f"r4_cp{tag}_last_intercooled_fail"] = bool(set(LAST_I) <= set(fl))
        out[f"r4_cp{tag}_fail_labels"] = fl
        if tag == "7p7":                                # the upper variant, where the third FAIL appears
            out[f"r4_cp{tag}_nonlast_fail"] = len(set(fl) - set(LAST_I))
            out[f"r4_cp{tag}_third_fail_is_I225_b3"] = bool(sorted(set(fl) - set(LAST_I)) == ["I225_b3"])
            bb = run["I225_b3"]["bed"]
            row_ = D.table_row(TABLE, run["I225_b3"]["P"])
            out["r4_cp7p7_I225_b3_xi39_range"] = (D.xi39_line_min(bb["eta_in"], bb["eta_out"], bb["T_in"], bb["dtad"], row_),
                                                  D.xi39_line_max(bb["eta_in"], bb["eta_out"], bb["T_in"], bb["dtad"], row_))
    out["r4_cp_low"], out["r4_cp_high"] = cps
    return out


def loose_claims(agree=0.02, fail=0.10):
    """FAIL count of the 21 beds with the thresholds 2 % and 10 % on the bed volume (four-reading band), with the smallest distance of any bed's |dist| to the FAIL threshold."""
    ver = {lab: verdict(r_, agree=agree, fail=fail) for lab, r_ in RUN.items()}
    return {"r4_loose_fail_total": sum(v["cls"] == 2 for v in ver.values()),
            "r4_loose_fail_total__margin": min(abs(abs(v["dist"]) - fail) for v in ver.values())}


TIN_VARIANTS = (703.15, 733.71)                       # K: bed 2 to 4 inlet of the intercooled converter (733.71 K = 861 °F, the coldest reheat of Figure 2's trajectory as read)
TIN_LABELS = [f"{K}{P}_b{k}" for P in (150, 225) for K, ks in (("Q", (1,)), ("I", (2, 3, 4))) for k in ks]   # the 8 beds of the intercooled converters


def tin_claims(tins=TIN_VARIANTS, tags=("703", "734")):
    """Verdict counts of the intercooled converters at 150 and 225 atm when beds 2 to 4 enter at another temperature (bed 1 and every pressure-independent input unchanged)."""
    out = {}
    for tin, tag in zip(tins, tags):
        run, _ = run_all(design=dict(DV, T_in_later=tin), labels=TIN_LABELS)
        ver = {lab: verdict(run[lab]) for lab in TIN_LABELS}
        verp = {lab: verdict(run[lab], readings=PRINTED) for lab in TIN_LABELS}
        d_ = [abs(v["dist"]) for v in ver.values()]
        dp_ = [abs(v["dist"]) for v in verp.values()]
        if tag == "703":
            out["r4_tin703_fail_total"] = sum(v["cls"] == 2 for v in ver.values())
            out["r4_tin703_fail_total__margin"] = min(abs(x - FAIL_TOL) for x in d_)
            out["r4p_tin703_fail_total"] = sum(v["cls"] == 2 for v in verp.values())
            out["r4p_tin703_fail_total__margin"] = min(abs(x - FAIL_TOL) for x in dp_)
        else:
            out["r4_tin734_nonagree_total"] = sum(v["cls"] != 0 for v in ver.values())
            out["r4_tin734_nonagree_total__margin"] = min(abs(x - AGREE_TOL) for x in d_)
            out["r4p_tin734_nonagree_total"] = sum(v["cls"] != 0 for v in verp.values())
            out["r4p_tin734_nonagree_total__margin"] = min(abs(x - AGREE_TOL) for x in dp_)
    return out


def base_cp_claims(cp=DV["cp"]):
    """The verdict class of bed 3 of the intercooled converter at 225 atm at one heat capacity (the bed that is the third FAIL at the upper variant)."""
    run, conv = run_all(design=dict(DV, cp=cp), labels=["I225_b3"])
    return {"r4_cp_base": cp, "r4_I225_b3_marginal_base": bool(verdict(run["I225_b3"])["cls"] == 1)}


t0 = time.time()
CPS = cp_claims()
T_CP = time.time() - t0
print({k: v for k, v in CPS.items() if not k.endswith("__margin")}, f"(here {T_CP:.0f} s)")
CPS.update(base_cp_claims())
t0 = time.time()
TINS = tin_claims()
T_TIN = time.time() - t0
print({k: v for k, v in TINS.items() if not k.endswith("__margin")}, f"(here {T_TIN:.0f} s)")

# %%
lab = "I150_b4"
r_, v_ = RUN[lab], VER[lab]
fig, ax = plt.subplots(figsize=(6.4, 4.0))
for rn in READINGS:
    xi_ = r_["xi"][rn][800] + (r_["xi"][rn][800] - r_["xi"][rn][400]) / 3.0
    ax.plot(r_["eta"], xi_, ".-", ms=3, lw=0.8, label=f"pellet, reading {rn}")
ax.plot(r_["eta"], C.effectiveness_eq39(r_["T"], r_["eta"], 150, TABLE), "k", lw=2, label="Eq 39")
ax.axhline(1.0, color="C3", ls="--", lw=1, label="1")
ax.set_xlabel("conversion of nitrogen along the last intercooled bed at 150 atm"); ax.set_ylabel("effectiveness factor")
ax.legend(fontsize=7); fig.tight_layout(); plt.show()
VERP = {lab: verdict(RUN[lab], readings=PRINTED) for lab in RUN}
print(pd.DataFrame({"dist, Eq 37 as printed": {lab: v["dist"] for lab, v in VERP.items()}, "dist, all four readings": {lab: v["dist"] for lab, v in VER.items()}}).to_string(float_format=lambda v: f"{v:+.4f}"))
say("**Eq 37 as printed (R4), the reference of the headline count.** With the band of the two readings with Eq 37 as printed (the compressibility taken as 1 or from Eqs 6 to 8), Eq 39 is within <<w:.0%>> of the band for <<wn:d>> of the <<n:d>> distinct beds. "
    "By the rule above it AGREEs (|dist| ≤ <<at:.2f>>) for <<a:d>>, is MARGINAL for <<m:d>> and FAILs (|dist| ≥ <<ft:.2f>>) for <<f:d>>: the last intercooled beds at 150 and 225 atm, which Eq 39 undersizes by <<d1:.1%>> and <<d2:.1%>> relative to the band. "
    "The largest |dist| among the beds that do not fail is <<dm:.1%>> (<<dl>>).",
    w=BOUND4, wn=R4["r4p_within4_total"], n=len(VER), at=AGREE_TOL, ft=FAIL_TOL, a=R4["r4p_agree_total"], m=R4["r4p_marginal_total"], f=R4["r4p_fail_total"],
    d1=-R4["r4p_dist_I150_b4"], d2=-R4["r4p_dist_I225_b4"], dm=max(abs(v["dist"]) for v in VERP.values() if v["cls"] < 2),
    dl=max((lab for lab, v in VERP.items() if v["cls"] < 2), key=lambda lab: abs(VERP[lab]["dist"])))
say("**All four readings admitted (R4).** The band of all four readings is wider, because Eq 37 with the inerts left out of its numerator (a reconstruction; the paper prints 1 - X$_{ig}$) gives other pellet volumes. Eq 39 AGREEs with it (|dist| ≤ <<at:.2f>>) for <<a:d>> of the <<n:d>> distinct beds (<<aq:d>> of the <<nq:d>> quench beds and "
    "<<ai:d>> of the <<ni:d>> beds exclusive to the intercooled converter), is MARGINAL for <<m:d>> (<<ml>>) and FAILs (|dist| ≥ <<ft:.2f>>) for <<f:d>> (<<fl>>). The smallest AGREE margin to the 1 % "
    "threshold is <<mg:.5f>> (dist <<dq:+.5f>> at Q150 b1). In the FAIL beds Eq 39 lies above 1 over the whole bed (no root of Eq 39 = 1 in the bed: <<nr:d>> roots; its smallest values "
    "<<x1:.4f>> and <<x2:.4f>>) and undersizes the bed by <<d1:.1%>> and <<d2:.1%>> relative to the band, below even the fine-catalyst volume (Eq 39 integral below the fine-catalyst integral for <<bf:d>> of the <<n:d>> beds). "
    "No verdict is undecided. The largest grid estimate is <<ge:.1e>> and the smallest margin is <<mm:.4f>>. Each bed's margin is at least <<mr:.0f>> times its own grid estimate.",
    at=AGREE_TOL, ft=FAIL_TOL, a=R4["r4_agree_total"], n=len(VER), aq=R4["r4_agree_quench"], nq=sum(l.startswith("Q") for l in VER),
    ai=R4["r4_agree_intercooled"], ni=sum(l.startswith("I") for l in VER), m=R4["r4_marginal_total"], ml=", ".join(MARG_LABELS) or "none",
    f=R4["r4_fail_total"], fl=", ".join(FAIL_LABELS) or "none", mg=R4["r4_min_agree_margin"], dq=R4["r4_dist_Q150_b1"], nr=R4["r4_xi39_roots_in_last_beds"],
    x1=R4["r4_xi39_min_I150_b4"], x2=R4["r4_xi39_min_I225_b4"], d1=-R4["r4_dist_I150_b4"], d2=-R4["r4_dist_I225_b4"], bf=R4["r4_I39_below_fine"],
    ge=R4["r4_largest_grid_estimate"], mm=MIN_MARGIN, mr=R4["r4_min_margin_over_estimate"])
say("**Split by C2.3's T\\*.** Of the <<n:d>> beds, <<b:d>> end below the temperature $T^*$ at which Eq 39 crosses 1 on the equilibrium line (C2.3's claims, loaded with `load_claims`, "
    "<<t1:.1f>>, <<t2:.1f>> and <<t3:.1f>> K at the three pressures); AGREE for <<ba:d>> of them. <<ab:d>> end above it; AGREE for <<aa:d>> of them. This is a count in the chosen "
    "family of converters; the page claims no rule linking $T^*$ to a bed's verdict.",
    n=len(VER), b=R4["r4_below_Tstar_beds"], ba=R4["r4_below_Tstar_agree"], ab=R4["r4_above_Tstar_beds"], aa=R4["r4_above_Tstar_agree"],
    t1=TSTAR[150], t2=TSTAR[225], t3=TSTAR[300])
say("**Sensitivity to the chosen heat capacity** ($c_p$ = 7.0 above). With $c_p$ = <<c1:.1f>>: <<a1:d>> AGREE, <<m1:d>> MARGINAL, <<f1:d>> FAIL; with <<c2:.1f>>: <<a2:d>> AGREE, <<m2:d>> MARGINAL, <<f2:d>> FAIL. "
    "The FAIL beds are <<l1>> and <<l2>> respectively; the last intercooled beds at 150 and 225 atm FAIL at both (<<s1>> and <<s2>>). Each variant is solved the same way (pellet on all 21 beds of the changed converters).",
    c1=CP_VARIANTS[0], c2=CP_VARIANTS[1], a1=CPS["r4_cp6p3_agree"], m1=CPS["r4_cp6p3_marginal"], f1=CPS["r4_cp6p3_fail"], a2=CPS["r4_cp7p7_agree"], m2=CPS["r4_cp7p7_marginal"],
    f2=CPS["r4_cp7p7_fail"], l1=", ".join(CPS["r4_cp6p3_fail_labels"]), l2=", ".join(CPS["r4_cp7p7_fail_labels"]),
    s1=CPS["r4_cp6p3_last_intercooled_fail"], s2=CPS["r4_cp7p7_last_intercooled_fail"])

say("**The same counts with Eq 37 as printed.** With $c_p$ = <<c1:.1f>>: <<a1:d>> AGREE, <<m1:d>> MARGINAL, <<f1:d>> FAIL; with <<c2:.1f>>: <<a2:d>> AGREE, <<m2:d>> MARGINAL, <<f2:d>> FAIL. "
    "With beds 2 to 4 of the intercooled converter entering at <<t1:.2f>> K, <<tf1:d>> of the <<nt:d>> beds of the intercooled converters at 150 and 225 atm fail; at <<t2:.2f>> K, <<tn2:d>> of them are not AGREE.",
    c1=CP_VARIANTS[0], a1=CPS["r4p_cp6p3_agree"], m1=CPS["r4p_cp6p3_marginal"], f1=CPS["r4p_cp6p3_fail"], c2=CP_VARIANTS[1], a2=CPS["r4p_cp7p7_agree"], m2=CPS["r4p_cp7p7_marginal"], f2=CPS["r4p_cp7p7_fail"],
    t1=TIN_VARIANTS[0], tf1=TINS["r4p_tin703_fail_total"], nt=len(TIN_LABELS), t2=TIN_VARIANTS[1], tn2=TINS["r4p_tin734_nonagree_total"])
_traj_K = (TRAJ["T_F"] - 32) / 1.8 + 273.15
_bf = CONV[("intercooled", 150)][3]
assert _bf["eta_in"] > float(TRAJ["eta"].max())
say("**Figure 2's trajectory and the failing bed.** As read on this page the trajectory runs from <<t0:.0f>> to <<t1:.0f>> K and from $\\eta$ = <<e0:.3f>> to <<e1:.3f>>. The bed that fails at 150 atm runs from $\\eta$ = <<b0:.3f>> to <<b1:.3f>>, "
    "<<g:.3f>> above the largest conversion of the trajectory (read by eye, within about 0.01, and drawn for an inert-free gas; the bed carries 12.7 % inerts). Page C2.3 finds Eq 39 within <<at:.2f>> of its band at <<ag:d>> of <<np:d>> points on the trajectory and failing at <<fl:d>>.",
    t0=float(_traj_K.min()), t1=float(_traj_K.max()), e0=float(TRAJ["eta"].min()), e1=float(TRAJ["eta"].max()), b0=_bf["eta_in"], b1=_bf["eta_out"], g=_bf["eta_in"] - float(TRAJ["eta"].max()),
    at=C23_CLAIMS["r3_agree_tolerance"], ag=C23_CLAIMS["r3_traj_agree"], np=C23_CLAIMS["r3_traj_points"], fl=C23_CLAIMS["r3_traj_fail"])


def converter_dist(P, kind):
    """Distance of the flow-weighted bed volume of a whole converter with Eq 39 from the band of all four readings (D13 on the sums of D10)."""
    tot = {"eq39": 0.0, **{rn: 0.0 for rn in READINGS}}
    for b in CONV[(kind, P)]:
        ig = IG[lab_of(kind[0].upper(), b, P)]
        tot["eq39"] += b["flow"] * ig["eq39"]
        for rn in READINGS:
            tot[rn] += b["flow"] * ig[rn]["rich"]
    return D.band_distance(tot["eq39"], [tot[rn] for rn in READINGS])


CONV_DIST = {(kind, P): converter_dist(P, kind) for kind, _ in KINDS for P in PRESSURES}
_cm = max(CONV_DIST, key=lambda k_: abs(CONV_DIST[k_]))
_out = [f"the {k_[0]} converter at {k_[1]} atm ({v_:+.1%})" for k_, v_ in CONV_DIST.items() if v_ != 0.0]
say("**Whole converters.** The catalyst volume of a whole converter with Eq 39 (the flow-weighted sum of its bed volumes) lies outside the band of all four readings for <<out>> and inside it for the other <<nin:d>> of the six. "
    "The largest distance is <<mx:.1%>> (<<ml>>); the FAIL threshold of a bed is <<ft:.0%>>.",
    out=", ".join(_out) or "none", nin=sum(v_ == 0.0 for v_ in CONV_DIST.values()), mx=abs(CONV_DIST[_cm]), ml=f"{_cm[0]}, {_cm[1]} atm", ft=FAIL_TOL)

# %% [markdown]
# ## Validation
#
# Each check below could fail and prints its number. V1: second routes (complex-step heats, the locus by the root of the derivative of the rate itself, bed exits on the logarithmic equilibrium, the cold shot by explicit species flows, the bed integral by `quad` and by a
# `solve_ivp` march in bed volume, the pellet integral by shooting). V2: a grid ladder of the pellet integral with observed orders. V3: quadrature and printed precision.
# V4: analytical limits (the ideal-gas locus identity above, a first-order pellet with a closed form, the nitrogen balance of each converter). V5: the typed reference nitrogen fraction against C2.3's reference mixture. The noses' second route, a bounded maximisation along each contour, exists only in the independent check values (`data/check_values.csv`), not in this page's computation.

# %%
def v1_exit_quench(design=None):
    """Bed exits on the logarithmic equilibrium and the cold shot by explicit species flows against ``model.converter`` (design: model side only)."""
    de = dt = ds = 0.0
    for kind, K in KINDS:
        for P in PRESSURES:
            mb = beds_for(kind, P, design)
            cb = cf.converter_log(kind, ETA_FEED, float(P), CONST, mf_of(), DV)
            for b, (ei, eo, To, s_) in zip(mb, cb):
                de = max(de, abs(b["eta_out"] - eo), abs(b["eta_in"] - ei))
                dt = max(dt, abs(b["T_out"] - To))
                if not np.isnan(s_):
                    ds = max(ds, abs(b["s"] - s_))
    return {"v1_exit_eta_gap": de, "v1_exit_T_gap": dt, "v1_quench_s_gap": ds}


def v4_n2_balance(design=None):
    """Nitrogen balance of each converter from explicit flows: eta_final = eta_feed + sum flow_k (eta_out_k - eta_in_k) (fresh feed and cold shot carry eta_feed)."""
    gap = 0.0
    for kind, K in KINDS:
        for P in PRESSURES:
            bs = beds_for(kind, P, design)
            chain = ETA_FEED + sum(b["flow"] * (b["eta_out"] - b["eta_in"]) for b in bs)
            gap = max(gap, abs(chain - bs[-1]["eta_out"]))
    return {"v4_n2_balance_gap": gap}


def v1_integrals(factor=2.0):
    """The bed integral by 6 x 16 Gauss-Legendre against ``quad`` and a ``solve_ivp`` march in W (fine catalyst and Eq 39, every bed)."""
    gq = gm = 0.0
    for lab, r_ in RUN.items():
        b, P = r_["bed"], r_["P"]
        v3m = v3_fn(P)
        v3c = lambda T, e, P=P: float(np.real(cf.v3(T, float(P), C.mole_fractions(e), CONST)))
        for xm, xc in ((lambda T, e: 1.0 + 0.0 * e, lambda T, e: 1.0),
                       (lambda T, e, P=P: C.effectiveness_eq39(T, e, P, TABLE), lambda T, e, P=P: float(C.effectiveness_eq39(T, e, P, TABLE)))):
            Igl = D.bed_integral(v3m, xm, b["eta_in"], b["T_in"], b["dtad"], b["eta_out"], 6, 16, factor=factor)
            Iq = cf.bed_integral_quad(v3c, xc, b["eta_in"], b["T_in"], b["dtad"], b["eta_out"])
            Im = cf.bed_integral_march(v3c, xc, b["eta_in"], b["T_in"], b["dtad"], b["eta_out"])
            gq, gm = max(gq, abs(Igl / Iq - 1.0)), max(gm, abs(Igl / Im - 1.0))
    return {"v1_I_quad_gap": gq, "v1_I_march_gap": gm}


def v1_pellet(run=None):
    """Richardson of the finite-volume pellet integral (400 and 800 cells) against the shooting rows of the check values, in grid estimates."""
    run = RUN if run is None else run
    worst, worst_rel = 0.0, 0.0
    for lab in cf.PELLET_BEDS:
        ig = integrals(run[lab])
        for rn in READINGS:
            ref = CHECK_ROWS[f"R3_I_pellet_{rn}_{lab}_m3h_per_kmolN2"]
            worst = max(worst, abs(ig[rn]["rich"] - ref) / ig[rn]["est"])
            worst_rel = max(worst_rel, abs(ig[rn]["rich"] / ref - 1.0))
    return {"v1_pellet_gap_over_est": worst, "v1_pellet_gap_rel": worst_rel}


V = {}
V.update(v1_exit_quench())
V.update(v4_n2_balance())
V.update(v1_integrals())
V.update(v1_pellet())
say("**V1.** Exits and cold shots: the model and the second route (complex-step heats, equilibrium on the logarithmic form, cold shot by explicit N$_2$, H$_2$ and NH$_3$ flows) agree to <<a:.1e>> in conversion, "
    "<<b:.1e>> K and <<c:.1e>> in the cold-shot fraction. The bed integral by 6 x 16 Gauss-Legendre differs from `quad` by <<d:.1e>> and from a `solve_ivp` march in bed volume by <<e:.1e>> "
    "(relative, fine catalyst and Eq 39, all <<n:d>> beds). The finite-volume pellet integral, using Richardson-extrapolated effectiveness factors from 400 and 800 cells, differs from the shooting rows of the check values by <<f:.1e>> relative "
    "(at most <<g:.2f>> of the bed's own grid estimate) over the <<m:d>> pellet beds and four readings of the check values. The nitrogen balance of each converter from explicit flows closes to <<h:.1e>>.",
    a=V["v1_exit_eta_gap"], b=V["v1_exit_T_gap"], c=V["v1_quench_s_gap"], d=V["v1_I_quad_gap"], e=V["v1_I_march_gap"], n=len(RUN), f=V["v1_pellet_gap_rel"],
    g=V["v1_pellet_gap_over_est"], m=len(cf.PELLET_BEDS), h=V["v4_n2_balance_gap"])

# %%
LAD_NS = (100, 200, 400, 800, 1600)
LAD_BEDS = ("Q150_b1", "I150_b4")                  # smallest AGREE margin; a FAIL bed


def ladder_bed(label, face_read=False, comp_kw=None, comp_n=None, const=None):
    """Observed orders of the pellet integral of one bed, reading A2a/A3a, on 100 to 1600 cells; Richardson against shooting; round-off companion."""
    r_ = RUN[label]
    rd = READINGS["A2aA3a"]
    setups = [setup_for(t_, float(r_["P"]), e_, rd, const) for t_, e_ in zip(r_["T"], r_["eta"])]

    def solve(n, **kw):
        prev, xs = None, []
        for s in setups:
            x_, prev = xi_fv(s, n, y_init=prev, face_read=face_read, **kw)
            xs.append(x_)
        return float(np.sum(r_["w"] * 2.0 / (r_["v3"] * np.array(xs))))

    res = observed_orders(solve, LAD_NS)
    out = {"orders": np.asarray(res["orders"]), "values": np.asarray(res["values"])}
    out["order_min"], out["order_max"] = float(out["orders"].min()), float(out["orders"].max())
    ref = CHECK_ROWS[f"R3_I_pellet_A2aA3a_{label}_m3h_per_kmolN2"]
    out["gap_over_est"] = abs(res["extrapolated"] - ref) / res["error_estimate"]
    out["rel_gap"] = abs(res["extrapolated"] / ref - 1.0)
    finest = abs(res["values"][-1] - res["values"][-2])
    kw = dict(tol=1e-12, stagnation=True) if comp_kw is None else comp_kw
    out["roundoff_over_finest"] = abs(solve(LAD_NS[-1] if comp_n is None else comp_n, **kw) - res["values"][-1]) / finest
    out["finest_difference"] = float(finest)
    out["error_estimate"] = float(res["error_estimate"])
    return out


def v2_values(face_read=False, comp_kw=None, labels=LAD_BEDS, comp_n=None, const=None):
    res = cf.pmap([(lambda lab=lab: ladder_bed(lab, face_read, comp_kw, comp_n, const)) for lab in labels])
    out, full = {}, dict(zip(labels, res))
    for lab, o in full.items():
        out[f"v2_order_min_{lab}"], out[f"v2_order_max_{lab}"] = o["order_min"], o["order_max"]
        out[f"v2_gap_over_est_{lab}"] = o["gap_over_est"]
        out[f"v2_roundoff_over_finest_{lab}"] = o["roundoff_over_finest"]
    return out, full


def rc_backward_error(scale=1.0):
    """``residual_check`` of the 1600-cell solution of one node (Q150 b1, middle node, A2a/A3a); ``scale`` perturbs phi in the residual only."""
    r_ = RUN["Q150_b1"]
    i = len(r_["eta"]) // 2
    s = setup_for(r_["T"][i], 150.0, r_["eta"][i], READINGS["A2aA3a"])
    pel = pellet(1600)
    phi = float(np.sqrt(s.phi2))
    _, _, res = pel.solve_nonlinear(phi, s.rate_y)
    return {"v2_backward_error": residual_check(lambda y: pel.residual(y, scale * phi, s.rate_y), res.x)["backward_error"]}


T0_ = time.time()
V2, V2FULL = v2_values()
V.update(V2)
V.update(rc_backward_error())
for lab in LAD_BEDS:
    o = V2FULL[lab]
    print(f"{lab}: cells {LAD_NS}")
    print("  I      ", "  ".join(f"{v:.9e}" for v in o["values"]))
    print("  orders ", "  ".join(f"{v:.4f}" for v in o["orders"]), f"(window [1.95, 2.05])")
say("**V2.** Pellet integral of the bed with the smallest AGREE margin (Q150 b1) and of a FAIL bed (I150 b4) on 100 to 1600 cells (A2a/A3a): the three observed orders are "
    "<<a1:.4f>>, <<a2:.4f>>, <<a3:.4f>> and <<b1:.4f>>, <<b2:.4f>>, <<b3:.4f>> (window [1.95, 2.05] fixed before the run). The Richardson value of the two finest grids lies <<g1:.1e>> and <<g2:.1e>> "
    "grid estimates from the shooting rows (<<r1:.1e>> and <<r2:.1e>> relative). Changing the Newton settings (`tol` 1e-12 with `stagnation=True` against the default 1e-11) moves the 1600-cell integral by <<c1:.1e>> and "
    "<<c2:.1e>> of the finest grid difference. `residual_check` of one 1600-cell node solution: backward error <<be:.1e>>.",
    a1=V2FULL[LAD_BEDS[0]]["orders"][0], a2=V2FULL[LAD_BEDS[0]]["orders"][1], a3=V2FULL[LAD_BEDS[0]]["orders"][2],
    b1=V2FULL[LAD_BEDS[1]]["orders"][0], b2=V2FULL[LAD_BEDS[1]]["orders"][1], b3=V2FULL[LAD_BEDS[1]]["orders"][2],
    g1=V2FULL[LAD_BEDS[0]]["gap_over_est"], g2=V2FULL[LAD_BEDS[1]]["gap_over_est"], r1=V2FULL[LAD_BEDS[0]]["rel_gap"], r2=V2FULL[LAD_BEDS[1]]["rel_gap"],
    c1=V2FULL[LAD_BEDS[0]]["roundoff_over_finest"], c2=V2FULL[LAD_BEDS[1]]["roundoff_over_finest"], be=V["v2_backward_error"])
print(f"ladder (here {time.time() - T0_:.0f} s)")

# %%
GL_REF = (6, 16)


def v3_gl_values(gl=GL):
    """Gauss-Legendre 3 x 16 (``gl``) against 6 x 16 for the pellet integral (Richardson, every reading) and for Eq 39, every bed."""
    ref, _ = run_all(gl=GL_REF)
    run = RUN if gl == GL else run_all(gl=gl)[0]
    gp = ge = 0.0
    for lab in RUN:
        a, b = integrals(run[lab]), integrals(ref[lab])
        gp = max(gp, max(abs(a[rn]["rich"] / b[rn]["rich"] - 1.0) for rn in READINGS))
        ge = max(ge, abs(a["eq39"] / b["eq39"] - 1.0))
    return {"v3_gl_gap_pellet": gp, "v3_gl_gap_eq39": ge}


def v3_halfunit(digits=None):
    """D14: the largest relative change of I39 when each Table I entry moves by half a unit of its last printed digit (``digits``: Table I rounded to that many significant digits)."""
    ts = TABLE_STR if digits is None else TABLE_STR.assign(**{f"b{k}": [f"{float(x):.{digits - 1}e}" for x in TABLE_STR[f"b{k}"]] for k in range(7)})
    worst = 0.0
    for lab, r_ in RUN.items():
        b, P = r_["bed"], r_["P"]
        v3c = lambda T, e, P=P: np.real(cf.v3(T, float(P), C.mole_fractions(e), CONST))
        worst = max(worst, cf.halfunit_bound_I39(v3c, b["eta_in"], b["T_in"], b["dtad"], b["eta_out"], ts, P) / VER[lab]["I39"])
    return {"v3_halfunit_rel_bound": worst}


def v4_first_order(nu=None):
    """B1.1's Pellet with the first-order rate R(y) = y at the phi of every node of one bed, against the closed form 3(phi coth phi - 1)/phi^2: the bed integral by finite volumes (400 cells) against Gauss-Legendre of the closed form."""
    r_ = RUN["Q150_b1"]
    pel = B11.Pellet("sphere", n_r=400, nu=nu)
    xf, xc = [], []
    for t_, e_ in zip(r_["T"], r_["eta"]):
        phi = float(np.sqrt(setup_for(t_, 150.0, e_, READINGS["A2aA3a"]).phi2))
        _, x_, res = pel.solve_nonlinear(phi, lambda y: y)
        if not res.success:
            raise RuntimeError("first-order pellet did not converge")
        xf.append(float(x_)); xc.append(cf.thiele_sphere(phi))
    Ifv = float(np.sum(r_["w"] * 2.0 / (r_["v3"] * np.array(xf))))
    Icf = float(np.sum(r_["w"] * 2.0 / (r_["v3"] * np.array(xc))))
    return {"v4_first_order_bed_gap": abs(Ifv / Icf - 1.0)}


T0_ = time.time()
V.update(v3_gl_values())
V.update(v3_halfunit())
V.update(v4_first_order())
def v5_x1_gap(design=None):
    """The reference N2 fraction typed in the design against the reference mixture of C2.3."""
    return {"v5_x1_ref_gap": abs((D.DESIGN if design is None else design)["x1_ref"] - C.REFERENCE_FEED[0])}


V.update(v5_x1_gap())
say("**V3 and V4.** Gauss-Legendre 3 x 16 against 6 x 16 per bed: <<a:.1e>> relative for the pellet integral (Richardson, every reading) and <<b:.1e>> for Eq 39. The printed precision of Table I (half a unit of each entry's "
    "last digit) moves $I_{39}$ by at most <<c:.1e>> relative on the worst bed, against the 1 % threshold. A first-order pellet ($R(y) = y$) solved by B1.1's `Pellet` at the $\\phi$ of every node of Q150 b1 "
    "gives a bed integral within <<d:.1e>> of the one from $3(\\phi\\coth\\phi - 1)/\\phi^2$. The typed $x_1^0$ of the design differs from the reference mixture of C2.3 by <<e:.1e>>.",
    a=V["v3_gl_gap_pellet"], b=V["v3_gl_gap_eq39"], c=V["v3_halfunit_rel_bound"], d=V["v4_first_order_bed_gap"], e=V["v5_x1_ref_gap"])
print(f"V3/V4 (here {time.time() - T0_:.0f} s)")

# %% [markdown]
# ### Claims and the break table
#
# Every number registered below has at least one break-table row that makes its own check fail, or is labelled structural with the reason. A row injects its
# defect through an argument (a constant of the printed dictionary, a design value, a table, a threshold, a grid) into the same function that computes the claim.
# Rows that need the pellet re-solve it for all 21 beds; rows that change the classification reuse the stored runs.

# %%
M0 = {}
for d_ in (R1, R2, nose_claims(), R3, R4, V):
    M0.update(d_)
M0.update({k: v for k, v in CPS.items() if not k.endswith("_labels") and not k.endswith("_last_intercooled_fail") and not k.endswith("_range")})
M0.update(TINS)
M0.update(loose_claims())
M0["r1_dH_real_TC"] = R1["r1_dH_real_TC"]
M0["r4_beds_total"] = len(LABELS)
M0["r4_quench_beds_total"] = sum(l.startswith("Q") for l in VER)
M0["r4p_within_tol"] = BOUND4
M0["r4_loose_agree_tol"], M0["r4_loose_fail_tol"] = 0.02, 0.10
M0["r4_tin_beds_total"] = len(TIN_LABELS)
M0["r4_agree_tol"] = AGREE_TOL
M0["r4_fail_tol"] = FAIL_TOL
STRUCT = {
    "r4_quench_beds_total": "the quench beds of the design (four per pressure at three pressures, set by the label list); fixed by the design",
    "r4p_within_tol": "the 4 % of the opening, a chosen limit on the volume distance; the count claim r4p_within4_total shows what moving the bed or the band does",
    "r4_loose_agree_tol": "the AGREE threshold of the looser rule, a chosen value; the count claim r4_loose_fail_total shows what moving the FAIL threshold does",
    "r4_loose_fail_tol": "the FAIL threshold of the looser rule, a chosen value",
    "r4_tin_beds_total": "the eight beds of the intercooled converters at 150 and 225 atm (bed 1 and beds 2 to 4 at two pressures), set by the label list",
    "r4_agree_tol": "the AGREE threshold of the verdict rule, fixed in the plan, with the planner's check values known; the count claims show what moving it does",
    "r4_fail_tol": "the FAIL threshold of the verdict rule, fixed in the plan, with the planner's check values known",
    "r4_beds_total": "seven distinct beds (bed 1 is shared) at each of three pressures; the label set is fixed by the design",
    "r3_beds_total": "four beds in each of two converters at three pressures: set by the design, no argument of the page moves it without moving the design itself",
}
BOUNDS = {
    "r1_dH_complex_step_gap": (None, 1e-9, "tolerance", None),
    "r1_dlnka_complex_step_gap": (None, 1e-9, "tolerance", None),
    "r1_dlngamma_complex_step_gap": (None, 1e-9, "tolerance", None),
    "r2_Tm_route_gap": (None, 1e-7, "tolerance", "K; the closed form D11 against the root of the complex-step derivative of the rate"),
    "r2_ideal_identity_gap": (None, 1e-9, "identity", None),
    "v1_exit_eta_gap": (None, 1e-11, "tolerance", None),
    "v1_exit_T_gap": (None, 1e-8, "tolerance", "K"),
    "v1_quench_s_gap": (None, 1e-11, "tolerance", None),
    "v4_n2_balance_gap": (None, 1e-13, "identity", None),
    "v5_x1_ref_gap": (None, 1e-12, "tolerance", "the N2 fraction typed in the design against the reference mixture of C2.3"),
    "v1_I_quad_gap": (None, 1e-11, "tolerance", None),
    "v1_I_march_gap": (None, 1e-9, "tolerance", None),
    "v1_pellet_gap_over_est": (None, 10.0, "chosen", "the Richardson integral lies within ten of the bed's own grid estimates from the shooting rows"),
    "v1_pellet_gap_rel": (None, 1e-6, "tolerance", None),
    "v2_backward_error": (None, 1e-8, "tolerance", None),
    "v3_gl_gap_pellet": (None, 1e-10, "tolerance", None),
    "v3_gl_gap_eq39": (None, 1e-11, "tolerance", None),
    "v3_halfunit_rel_bound": (None, 1e-3, "chosen", "the printed precision of Table I moves I39 by less than a tenth of the 1 % AGREE threshold"),
    "v4_first_order_bed_gap": (None, 1e-4, "theory", "second-order finite volumes on 400 cells"),
    "r4_largest_grid_estimate": (None, 1e-5, "chosen", "this page's own tolerance on the largest verdict grid estimate (relative), chosen with the measured value in view; the undecided rule uses each bed's own estimate"),
    "r4_min_margin_over_estimate": (10.0, None, "chosen", "the undecided rule: every verdict lies at least ten of its own grid estimates from its threshold"),
}
for lab in LAD_BEDS:
    BOUNDS[f"v2_order_min_{lab}"] = (1.95, 2.05, "theory", "second-order finite volumes; window fixed before the run")
    BOUNDS[f"v2_order_max_{lab}"] = (1.95, 2.05, "theory", "second-order finite volumes; window fixed before the run")
    BOUNDS[f"v2_gap_over_est_{lab}"] = (None, 10.0, "chosen", "the Richardson value of the two finest grids lies within ten error estimates of shooting")
    BOUNDS[f"v2_roundoff_over_finest_{lab}"] = (None, 1e-2, "chosen", "round-off at least 100 times below the finest difference")
PELLET_VALUES = ("r4_dist_", "r4p_dist_", "r4p_under_", "r4_above_Tstar_max_dist", "r4_cp6p3_above_Tstar_max_dist", "r3_ratio_", "r3_catalyst_pellet_", "r4_xi39_min_", "r4_min_agree_margin")
COUNT_MARGIN = 1e-9


def register(M0):
    n = 0
    for name, v in M0.items():
        if name.endswith("__margin"):
            continue
        if name in STRUCT:
            if name in BOUNDS:
                claims.bound(name, v, max=1e-15, basis="identity", structural=True, note=STRUCT[name])
            else:
                claims.exact(name, v, structural=True, note=STRUCT[name])
        elif name in BOUNDS:
            lo, hi, basis, note = BOUNDS[name]
            claims.bound(name, v, min=lo, max=hi, basis=basis, note=note)
        elif name + "__margin" in M0:
            claims.exact(name, v, margin=M0[name + "__margin"], min_margin=COUNT_MARGIN)
        elif isinstance(v, (bool, int, np.integer)):
            claims.exact(name, v)
        else:
            claims.value(name, v, rtol=1e-4 if name.startswith(PELLET_VALUES) else 1e-6)
        n += 1
    return n


print(f"{register(M0)} claims registered")

# %%
def rotated(table):
    """Table I with each pressure row carrying the coefficients of the next row (300 atm takes those of 150 atm)."""
    t = table.copy()
    cols = [f"b{k}" for k in range(7)]
    t[cols] = table[cols].to_numpy()[[1, 2, 0]]
    return t


TAB_ROT = rotated(TABLE)
TAB_B0 = TABLE.assign(b0=TABLE["b0"] - 0.1)
TAB_B0S = TABLE.assign(b0=TABLE["b0"] - 0.04)
TAB_B0UP = TABLE.assign(b0=TABLE["b0"] + 0.06)
TSTAR_ROT = {150: TSTAR[225], 225: TSTAR[300], 300: TSTAR[150]}
with_c = lambda **kw: dict(CONST, **kw)
with_d = lambda **kw: dict(DV, **kw)


def part_r1(**kw):
    return r1_values(**kw)


def part_r2(**kw):
    out = r2_values(**kw)
    out.update(nose_claims(kw.get("const")))
    return out


def part_r3(**kw):
    return r3_values(**kw)


def conv_with(**dkw):
    return {(kind, P): beds_for(kind, P, with_d(**dkw)) for kind, _ in KINDS for P in PRESSURES}


def part_verdict(**kw):
    return verdict_claims(**kw)[0]


def part_run(const=None, ns=NS):
    run, conv = run_all(const=const, ns=ns)
    out = verdict_claims(run, conv)[0]
    out.update(v1_pellet(run))
    return out


def part_cp(cps, tags, tstar=None):
    return cp_claims(cps, tags, tstar)


def part_tin(tins, tags):
    return tin_claims(tins, tags)


def part_v2(**kw):
    return v2_values(**kw)[0]


DEFECTS = [
    ("R = 8.314 in the heat of reaction and the rate", [(part_r1, dict(const=with_c(eq18_R=8.314)))]),
    ("log10 where ln is needed in d ln Ka/dT (D3)", [(part_r1, dict(const=with_c(ln10=1.0))), (part_r2, dict(const=with_c(ln10=1.0)))]),
    ("Lewis-Randall term of the heat with the wrong sign (D4)", [(part_r1, dict(const=with_c(lr_sign=-1.0))), (part_r2, dict(const=with_c(lr_sign=-1.0)))]),
    ("H2 term of d ln gamma/dT dropped (D4)", [(part_r1, dict(const=with_c(dlngamma_h2_term=0.0)))]),
    ("inlet NH3 3 % instead of 2.5 %", [(part_r1, dict(design=with_d(x_nh3_in=0.03))), (part_r3, dict(conv=conv_with(x_nh3_in=0.03), catalyst=False))]),
    ("locus without the fugacity-coefficient terms (route unchanged)", [(part_r2, dict(const=with_c(ideal_gas=True), route_const=CONST))]),
    ("ideal gas (all gamma_i = 1) in the locus and the noses", [(part_r2, dict(const=with_c(ideal_gas=True)))]),
    ("activation energy 1 % high in the locus and the noses", [(part_r2, dict(const=with_c(eq18_E=40765.0 * 1.01, eq19_E=40765.0 * 1.01)))]),
    ("Eq 15 factor 2 dropped in the bed integral", [(part_r3, dict(factor=1.0)), (lambda **kw: v1_integrals(1.0), {})]),
    ("cold shot with eta_q = 0", [(part_r3, dict(conv=conv_with(eta_q=0.0), catalyst=False)), (lambda **kw: v4_n2_balance(with_d(eta_q=0.0)), {})]),
    ("temperature cap 783.15 K in the converter", [(part_r3, dict(conv=conv_with(T_cap=783.15), catalyst=False))]),
    ("exit fraction 0.95 in the model only", [(lambda **kw: v1_exit_quench(with_d(exit_frac=0.95)), {})]),
    ("cold-shot temperature 400 K in the model only", [(lambda **kw: v1_exit_quench(with_d(T_q=400.0)), {})]),
    ("pellet rate times (1 - eps) instead of divided by it", [(part_run, dict(const=with_c(rate_times_one_minus_eps=True)))]),
    ("Table I row of the neighbouring pressure", [(part_verdict, dict(table=TAB_ROT))]),
    ("Eq 39 constant b0 lowered by 0.1", [(part_verdict, dict(table=TAB_B0))]),
    ("Eq 39 constant b0 lowered by 0.04", [(part_verdict, dict(table=TAB_B0S))]),
    ("Eq 39 constant b0 raised by 0.06", [(part_verdict, dict(table=TAB_B0UP))]),
    ("T* of the neighbouring pressure", [(part_verdict, dict(tstar=TSTAR_ROT))]),
    ("T* read 10 K high", [(part_verdict, dict(tstar={P: v_ + 10.0 for P, v_ in TSTAR.items()}))]),
    ("AGREE threshold 0.03 instead of 0.01", [(part_verdict, dict(agree=0.03))]),
    ("FAIL threshold 0.10 instead of 0.05", [(part_verdict, dict(fail=0.10))]),
    ("band of the highest reading only", [(part_verdict, dict(readings=["A2bA3b"]))]),
    ("pellet on 10 and 20 cells", [(part_run, dict(ns=(10, 20)))]),
    ("heat capacities 5.0 and 9.0 instead of 6.3 and 7.7", [(part_cp, dict(cps=(5.0, 9.0), tags=("6p3", "7p7")))]),
    ("T* read 40 K high at both heat capacities", [(part_cp, dict(cps=CP_VARIANTS, tags=("6p3", "7p7"), tstar={P: v_ + 40.0 for P, v_ in TSTAR.items()}))]),
    ("variant inlet 673.15 K", [(part_tin, dict(tins=(673.15, 673.15), tags=("703", "734")))]),
    ("thresholds 2 % and 10 % with FAIL at 0.05", [(loose_claims, dict(agree=0.02, fail=0.05))]),
    ("band of the single printed reading A2b/A3a", [(part_verdict, dict(printed=["A2bA3a"]))]),
    ("base heat capacity 9.0 instead of 7.0 in the bed 3 verdict", [(lambda **kw: base_cp_claims(9.0), {})]),
    ("reference N2 fraction typed as 0.2183", [(lambda **kw: v5_x1_gap(with_d(x1_ref=0.2183)), {})]),
    ("surface rate read at the last cell centre", [(part_v2, dict(face_read=True))]),
    ("pellet rate times (1 - eps) in the ladder", [(part_v2, dict(const=with_c(rate_times_one_minus_eps=True)))]),
    ("round-off companion on 1500 cells instead of 1600", [(part_v2, dict(comp_n=1500))]),
    ("residual evaluated with phi ten times larger", [(lambda **kw: rc_backward_error(10.0), {})]),
    ("quadrature of one panel of 4 points", [(lambda **kw: v3_gl_values((1, 4)), {})]),
    ("Table I printed to 3 digits", [(lambda **kw: v3_halfunit(3), {})]),
    ("first-order check solved as a cylinder (nu = 1)", [(lambda **kw: v4_first_order(1), {})]),
]
claims.define_rows([r_ for r_, _ in DEFECTS])
BREAK, CRASH = [], {}
T_BREAK = time.time()
for row, parts in DEFECTS:
    Mb = {}
    for fn, kw in parts:
        try:
            with np.errstate(all="ignore"):
                Mb.update(fn(**kw))
        except (ValueError, RuntimeError, NewtonBreakdown, np.linalg.LinAlgError, IndexError, KeyError, ZeroDivisionError) as e_:
            CRASH.setdefault(row, []).append(f"{getattr(fn, '__name__', 'part')}: {type(e_).__name__}: {str(e_)[:70]}")
    for name in list(claims.metrics):
        if claims.metrics[name].get("structural") or name not in Mb:
            continue
        x_ = Mb[name]
        if x_ is None or (isinstance(x_, (float, np.floating)) and not np.isfinite(x_)):
            continue                                    # only finite values are recorded (rule 11)
        BREAK.append((row, name, claims.breaks(row, name, x_)))
    if not any(r_ == row for r_, _, _ in BREAK):
        claims.breaks(row, next(iter(claims.metrics)), float("nan"))

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
print(f"{'injected defect':<64} {'recorded':>8} {'failed':>7}")
for r_, _ in DEFECTS:
    print(f"{r_[:64]:<64} {len(by_row.get(r_, [])):8d} {sum(by_row.get(r_, [])):7d}")
for r_, msgs in CRASH.items():
    for m_ in msgs:
        print(f"  part raised in row '{r_[:40]}': {m_}")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print("\nclaims no row can move (structural), with the reason:")
for k_ in sorted(k_ for k_ in claims.metrics if claims.metrics[k_].get("structural")):
    print(f"  {k_}: {STRUCT[k_]}")
print(f"\nbreak table run time (here {time.time() - T_BREAK:.0f} s); total run time (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# ## What the numbers say

# %%
assert CPS["r4_cp7p7_third_fail_is_I225_b3"] and CPS["r4_I225_b3_marginal_base"]       # the third FAIL at the upper variant is I225 b3, MARGINAL at the base value
say("**In the two chosen converters at the base heat capacity <<cb:.1f>> cal/(mol K), the bed volume with Eq 39 is within <<w:.0%>> of the volume with the paper's pellet model (Eq 37 as printed, the compressibility of Eq 34 taken as 1 or from Eqs 6 to 8) for <<wn:d>> of <<n:d>> distinct beds. "
    "The last intercooled bed at 150 and 225 atm comes out <<d1:.0%>> and <<d2:.0%>> too small; there Eq 39 is above 1 over the whole bed.** By the page's rule (AGREE within <<at:.0%>> of the band, FAIL at <<ft:.0%>> or more) that is <<a:d>> AGREE, <<m:d>> MARGINAL and <<f:d>> FAIL. "
    "If Eq 37 with the inerts left out of its numerator, which the paper does not print, is admitted too, the band is wider and the counts are <<a4:d>>, <<m4:d>> and <<f4:d>> (<<aq:d>> of the <<nq:d>> quench beds AGREE). "
    "With Eq 37 as printed, <<c1:.1f>> cal/(mol K) gives <<ca1:d>>, <<cm1:d>> and <<cf1:d>> and <<c2:.1f>> gives <<ca2:d>>, <<cm2:d>> and <<cf2:d>> (AGREE, MARGINAL, FAIL); with <<c2:.1f>> the four-reading band has a third FAIL, <<l3>>, which is MARGINAL at the base value. "
    "The failures depend on the chosen bed inlet temperature: with beds 2 to 4 of the intercooled converter entering at <<t1:.2f>> K <<f1:d>> beds fail with Eq 37 as printed (<<f1b:d>> with all four readings), and at <<t2:.2f>> K, the coldest reheat of the Figure 2 trajectory as read, "
    "<<n2p:d>> of the <<nt:d>> beds of the intercooled converters at 150 and 225 atm are not AGREE with Eq 37 as printed (<<n2:d>> with all four readings). "
    "The thresholds (<<at:.0%>> and <<ft:.0%>>) were fixed in the plan, with the planner's check values known. With <<la:.0%>> and <<lf:.0%>> in place of them on the bed volume, <<lo:d>> bed fails (I225 b4); "
    "page C2.3's rule is another one: it is set on the effectiveness factor at a point and counts Eq 39 above 1 as a failure, which holds at every point of both failing beds. "
    "A fixed-design count is all this page can offer; it names no cause for the failures of Eq 39.",
    cb=CPS["r4_cp_base"], w=BOUND4, wn=R4["r4p_within4_total"], n=len(VER), d1=R4["r4p_under_I150_b4"], d2=R4["r4p_under_I225_b4"], at=AGREE_TOL, ft=FAIL_TOL,
    a=R4["r4p_agree_total"], m=R4["r4p_marginal_total"], f=R4["r4p_fail_total"], a4=R4["r4_agree_total"], m4=R4["r4_marginal_total"], f4=R4["r4_fail_total"],
    aq=R4["r4_agree_quench"], nq=sum(l.startswith("Q") for l in VER),
    c1=CP_VARIANTS[0], ca1=CPS["r4p_cp6p3_agree"], cm1=CPS["r4p_cp6p3_marginal"], cf1=CPS["r4p_cp6p3_fail"], c2=CP_VARIANTS[1], ca2=CPS["r4p_cp7p7_agree"], cm2=CPS["r4p_cp7p7_marginal"], cf2=CPS["r4p_cp7p7_fail"],
    l3=", ".join(sorted(set(CPS["r4_cp7p7_fail_labels"]) - set(LAST_I))) or "none",
    t1=TIN_VARIANTS[0], f1=TINS["r4p_tin703_fail_total"], f1b=TINS["r4_tin703_fail_total"], t2=TIN_VARIANTS[1], n2p=TINS["r4p_tin734_nonagree_total"], n2=TINS["r4_tin734_nonagree_total"], nt=len(TIN_LABELS),
    la=0.02, lf=0.10, lo=M0["r4_loose_fail_total"])
print(f"run times: check rows (here {T_CHECK:.0f} s), converters and pellet (here {T_RUN:.0f} s), c_p variants (here {T_CP:.0f} s), break table (here {time.time() - T_BREAK:.0f} s)")
print(f"{N_SOLVES} pellet solves in the base run; {len(PELLETS)} pellet grids assembled in this process")

# %% [markdown]
# **What the page does not claim.** That it reproduces the paper's converter computations (Figure 4, the Figure 2 trajectory) or agrees with Nielsen's data; anything about
# Temkin and Pyzhev or Nielsen's converter work, which were not consulted; that the chosen converters are a design, an optimum or a real plant, or that $c_p$ = 7.0 cal/(mol K)
# is a measured value; a general rule linking $T^*$ to the failure of a bed, or a cause for Eq 39's failure; anything at an ammonia-free inlet; that the paper prints a
# heat of reaction (it is derived from Eq 2). The Figure 2 trajectory is shown for orientation only. The paper says that "in both figures the inlet mixture to the reactor is considered to be an inert-free, stoichiometric mixture of hydrogen and nitrogen" (p. 607); this page's beds carry the reference mixture with 12.7 % inerts (p. 609).

# %% [markdown]
# ## What pymrm adds
#
# pymrm contributes **the pellet solve at every quadrature node**: page B1.1's finite-volume `Pellet` (`construct_grad`, `construct_div` with `nu = 2`, `NumJac`, a checked `newton`)
# through page C2.3's mapping, solved for 21 distinct beds, four readings and two grids at 48 nodes each; `find_roots` for the equilibrium conversion, the uncapped bed exits, the maximum-rate temperature
# and the noses (one root per search, or an error), and for counting the roots of Eq 39 = 1 in the two selected last intercooled beds; and `observed_orders` and `residual_check` for the validation. **The bed itself is a
# Gauss-Legendre quadrature in conversion (numpy), and the maximum-rate locus solves its stationarity condition with `find_roots`. SciPy shooting supplies independent pellet-integral check values for a subset of the beds and all four readings.** What the page adds to the paper is
# the question and its measurement: Eq 40 with Eq 39 against the paper's own pellet model on the bed volume, with the rule fixed in the plan, with the planner's check values known.

# %% [markdown]
# ## Reuse
#
# `model.py` holds bed and mixing functions that know nothing of ammonia: `adiabatic_line`, `bed_exit(eta_in, T_in, dtad, eta_eq, exit_frac, T_cap)`, `bed_nodes`, `bed_integral(v3, xi, ..., factor=2.0)` (the rate and the
# effectiveness factor are callables of $(T, \eta)$; the default factor 2 is Eq 15, two NH$_3$ per N$_2$: pass `factor=1.0` when your rate is the consumption of the reactant that $\eta$ counts), `quench_step`, `intercool_step` and `flow_fractions`. `converter` is for ammonia only: it takes the temperature rise from `adiabatic_rise`, the ammonia heat of Eqs 2 and 6 to 8.
# For another reaction, compute your own `dtad` and write the loop over the beds from the functions above. The ammonia-specific part (`dh0_half_cal`, `dh_real_full_cal`, `dlngamma_dT`,
# `adiabatic_rise`, `converter`, `max_rate_ratio`, `max_rate_temperature`) reads the printed constants of C2.3's `CONSTANTS`.

# %%
_above1 = sorted(lab for lab in RUN if D.xi39_line_max(RUN[lab]["bed"]["eta_in"], RUN[lab]["bed"]["eta_out"], RUN[lab]["bed"]["T_in"], RUN[lab]["bed"]["dtad"],
                                                      D.table_row(TABLE, RUN[lab]["P"])) > 1.0)
assert _above1 == sorted(LAST_I) and len(_above1) == R4["r4_xi39_above1_beds"]
assert R4["r4_above_Tstar_agree"] == R4["r4_above_Tstar_beds"] and CPS["r4_cp7p7_third_fail_is_I225_b3"]
_abv = [lab for lab in RUN if TSTAR_GAP[lab] >= 0.0]
_xlo, _xhi = CPS["r4_cp7p7_I225_b3_xi39_range"]
say("Before you use Eq 39 for a bed, evaluate it along the bed (`C2.effectiveness_eq39`). In the base runs it is above 1 only in the two beds that fail, the last intercooled beds at 150 and 225 atm; "
    "at the higher heat capacity intercooled bed 3 at 225 atm fails too, with Eq 39 between <<xlo:.2f>> and <<xhi:.2f>>. Where it comes near or above 1, solve the pellet (`C2.effectiveness_pellet`) at the quadrature nodes and compare. "
    "An exit temperature above $T^*$ is not a safe test: with the band of all four readings every such bed of the base runs met the <<at:.0%>> tolerance, but with Eq 37 as printed only <<na:d>> of <<nb:d>> did "
    "(largest distance <<mx:.1%>>), and at the lower heat capacity <<n3:d>> of <<n19:d>> miss it with all four readings too (by up to <<m3:.1%>> of the volume).",
    xlo=_xlo, xhi=_xhi, at=AGREE_TOL, na=sum(VERP[lab]["cls"] == 0 for lab in _abv), nb=len(_abv), mx=max(abs(VERP[lab]["dist"]) for lab in _abv),
    n3=CPS["r4_cp6p3_above_Tstar_notagree"], n19=CPS["r4_cp6p3_above_Tstar_beds"], m3=CPS["r4_cp6p3_above_Tstar_max_dist"])

# %% [markdown]
# To adapt: change `DESIGN` (the
# paper gives no heat capacity: repeat the verdict at two values), the pressures need a Table I row. Related pages: `C2.3` (the rate law, Eq 39 and the pellet), `B1.1` (`Pellet`),
# `D3.1` (a nested pellet in a reformer tube, S8 as here), `C2.5` (adiabatic PFR on printed kinetics).
#
# ## References
#
# Dyson, D. C. and Simon, J. M. (1968). *A Kinetic Expression with Diffusion Correction for Ammonia Synthesis on Industrial Catalyst.* Industrial & Engineering Chemistry Fundamentals
# **7**(4), 605-610, doi 10.1021/i160028a013. Read in full for this page and page C2.3.
#
# Temkin, M. I. and Pyzhev, V. (named in the abstract with no reference-list entry, 1940 is the catalogue's citation) and Temkin, M. (1950) for the rate form. Nielsen, A. (1956) for diffusivity and catalyst corrections. Nielsen, Kjaer and Hansen (1964) for the converter measurements. These works were not consulted.

# %%
# Prose literals of README.md, meta.yaml and models.yaml, each checked against its claim; then the claims report.
SAYS = {
    "r4_agree_total": ["17"], "r4_marginal_total": ["2"], "r4_fail_total": ["2"], "r4_beds_total": ["21"], "r4_agree_quench": ["12"],
    "r4_dist_I150_b4": ["-9.2%"], "r4_dist_I225_b4": ["-12.8%"], "r4_xi39_min_I150_b4": ["1.0282"], "r4_xi39_min_I225_b4": ["1.0428"],
    "r4_cp6p3_agree": ["16"], "r4_cp6p3_marginal": ["3"], "r4_cp6p3_fail": ["2"], "r4_cp7p7_agree": ["17"], "r4_cp7p7_marginal": ["1"], "r4_cp7p7_fail": ["3"],
    "r2_nose_within_reading_error": ["5"], "r1_dH_real_TC": ["-26123"], "r2_Tm_TC": ["749.4"], "r4_undecided_beds": ["0"], "r4_below_Tstar_beds": ["4"],
    "r4_cp_low": ["6.3"], "r4_cp_high": ["7.7"], "r4_cp_base": ["7.0"], "r4_quench_beds_total": ["12"], "r4_agree_tol": ["1%"], "r4_fail_tol": ["5%"],
    "r4_cp7p7_nonlast_fail": ["1"],
    "r4p_within4_total": ["19"], "r4p_within_tol": ["4%"], "r4p_dist_I150_b4": ["-9.2%"], "r4p_dist_I225_b4": ["-12.8%"], "r4p_under_I150_b4": ["9%"], "r4p_under_I225_b4": ["13%"],
    "r4p_agree_total": ["9"], "r4p_marginal_total": ["10"], "r4p_fail_total": ["2"],
    "r4p_cp6p3_agree": ["7"], "r4p_cp6p3_marginal": ["12"], "r4p_cp6p3_fail": ["2"], "r4p_cp7p7_agree": ["7"], "r4p_cp7p7_marginal": ["11"], "r4p_cp7p7_fail": ["3"],
    "r4p_tin703_fail_total": ["0"], "r4p_tin734_nonagree_total": ["2"], "r4_tin703_fail_total": ["0"], "r4_tin734_nonagree_total": ["0"], "r4_tin_beds_total": ["8"],
    "r4_loose_fail_total": ["1"], "r4_loose_agree_tol": ["2%"], "r4_loose_fail_tol": ["10%"],
    "r4_above_Tstar_beds": ["17"], "r4_above_Tstar_agree": ["17"], "r4_below_Tstar_agree": ["0"],
    "r4_xi39_above1_beds": ["2"],
}
for _k, _lits in SAYS.items():
    for _lit in _lits:
        claims.says(_lit, _k)
print(f"prose literals: {sum(len(v) for v in SAYS.values())} checked against their claims with claims.says")
print(f"run time (here {time.time() - T_START:.0f} s)")
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

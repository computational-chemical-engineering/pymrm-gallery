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
# title: "Skarstrom's purge rule: where equilibrium theory puts the boundary of a PSA cycle"
# description: "Skarstrom's 1960 patent sizes the purge of a heatless drier with one balance. This page derives where the equilibrium theory of the four-step cycle puts that boundary, finds it again as a root in a pymrm solution of the cycle at cyclic steady state, and measures how much more purge Ruthven's printed rates ask for."
# categories: [sec:J, struct:S4, struct:S7, tier:T0, data:tier2, phase:gas-solid]
# date: 2026-12-14
# ---
#
# # Skarstrom's purge rule: where equilibrium theory puts the boundary of a PSA cycle
#
# **Catalog ID:** `J1.11` · **Structures:** `S4` (the transient bed through a four-step cycle) and `S7` (gas and adsorbed phases coupled by a linear driving force, and two beds coupled through the purge) · **Tier:** T0
#
# **Skarstrom's balance is the boundary equilibrium theory finds when the bed holds nearly all of the key component (beta' -> 0); Ruthven's equations put it at gamma_c = (P_H/P_L)^beta' feed volumes (derived by this page; Ruthven prints only curves), a pymrm solution of the four-step cycle finds the boundary there as a root, at cyclic steady state 10 % more purge cleans the bed and 10 % less (and Skarstrom's equality itself) lets it fill, and at Ruthven's printed finite rates a 1-in-4000 product needs a purge inside his "one to two times".**
#
# The numbers behind each clause are printed below, each as computed by this page, with the check that could have contradicted it.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J1.11-skarstrom-psa-cycle"  # equals the page directory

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
import itertools
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm import describe_bc
from gallery_utils import load_data, load_meta, cite_data, assert_check_values, Claims
import closed_form as cf
from model import Bed, exact_drift_fn
from studies import (one_root, root_exact, root_be, ladder, phi_css, target, nt_of, slope_identity, balance, TARGET)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])


def md(text):
    """Render a computed Markdown paragraph."""
    display(Markdown(text))


def half_unit(printed):
    """Half a unit of the last printed digit of a printed string."""
    decimals = len(printed.split(".")[1]) if "." in printed else 0
    return 0.5 * 10.0 ** (-decimals)


def gc_band(strings):
    """Range of gamma_c over half a unit of the last printed digit of eps, K, P_H and P_L (printed strings).

    gamma_c is monotone in each of the four, so the extremes sit at the corners of the box.
    """
    vals = [cf.gcrit_vol({**P, **{k: float(strings[k]) + sg * half_unit(strings[k]) for k, sg in zip(strings, signs)}})
            for signs in itertools.product((-1.0, 1.0), repeat=len(strings))]
    return min(vals), max(vals)


def halves(value, printed, scale=1.0):
    """Distance of ``value`` from a printed string in half units of its last printed digit."""
    decimals = len(printed.split(".")[1]) if "." in printed else 0
    return abs(value - float(printed) * scale) / (0.5 * 10.0 ** (-decimals) * scale)


# %% [markdown]
# ## Background
#
# **What Skarstrom claims.** In his patent (US 2,944,627, 1960) Skarstrom dries air with two adsorbent beds that swap roles every few minutes: while one bed adsorbs at the high pressure and delivers dry product, a part of that product is let down and sent backwards through the other bed at the low pressure, which cleans it. For the stabilised cycle he gives one balance, R = (R + D)/(P1/P0) (column 9), with R the purge and D the recovered dry product in standard volumes per minute and P1/P0 the pressure ratio. He states its meaning: "the moisture removed in the secondary effluent product in each desorption cycle will equal the moisture removed from the feed gas stream during the adsorption cycle" (column 9). Claims 18 to 24 claim operation at and above it. In actual volumes the rule says that the purge volume measured at the low pressure equals the feed volume measured at the high pressure: a purge to feed ratio gamma = 1. He argues it from partial pressures: on reducing the pressure "the water retained by the adsorbent still has a vapor pressure of 16" mm Hg while the stream shows 4 (column 10).
#
# **What Ruthven prints.** Ruthven (1984, section 11.3) gives the equilibrium theory of the same four-step cycle (eqs. 11.5 to 11.9) and shows the critical purge to feed ratio only as curves (Fig. 11.20a, "Critical Purge/Feed" against P_H/P_L for several values of beta'). He also gives a rule of thumb, that the purge "measured at low pressure, should generally be between one and two times the volume of the feed stream" (p. 362), a dynamic model (Table 11.4) and a parameter set for CO2 in helium on silica gel (Table 11.5).
#
# **The question.** Is Skarstrom's balance the boundary between a cycle that cleans the bed and one that lets it fill, and what do Ruthven's own finite rates add? The patent prints no isotherm and no capacity, so none of its figures can be rebuilt; this page tests the rule, not the experiment. Nothing here uses the four original papers Ruthven cites for the theory (Shendalman and Mitchell 1972, Chan, Hill and Wong 1981, Mitchell and Shendalman 1973, Raghavan, Hassan and Ruthven 1984): they are cited, not consulted.

# %% [markdown]
# ## The published model
#
# **Equilibrium theory (Ruthven eqs. 11.5 to 11.9, book pp. 363 to 364).** For a trace key component on a non-adsorbed carrier (K_2 = 0) with a linear isotherm q = K c and no pressure drop, the key component obeys [1 + (1 - eps)K/eps] dy/dt + v dy/dz + (1 - eps)K/eps y d ln p/dt = 0 (eq. 11.7), and its characteristics satisfy dt/[1 + aK] = dz/v = d ln y / [-a K d ln p/dt] with a = (1 - eps)/eps (eq. 11.8 as corrected: the third member printed in the book is impossible, and the corrected form reproduces eq. 11.7 and the shape of Fig. 11.20a). The group beta' = [1 + aK_2]/[1 + aK_1] (eq. 11.9) is beta = 1/(1 + kappa) with kappa = (1 - eps)K/eps.
#
# **Dynamic model (Ruthven Table 11.4, after Raghavan, Hassan and Ruthven).** dc/dt + d(v c)/dz - D_L d2c/dz2 + ((1 - eps)/eps) d q_bar/dt = 0 with the linear driving force d q_bar/dt = k (K c - q_bar), a Danckwerts inlet and a zero-gradient outlet, k varying as 1/P (Table 11.5 note). Table 11.4 as printed has slips in its step 2 (no adsorption term, a sign and a symbol); the page writes the same balance for all four steps.
#
# **The four steps (Ruthven Fig. 11.18 and 11.19).** 1 pressurisation, 2 feed at the high pressure, 3 countercurrent blowdown, 4 purge from the product end.
#
# | symbol | meaning | code |
# |---|---|---|
# | x | z/L from the feed end | `x_c`, `x_f` |
# | theta | t v_H/L | time of the cycle |
# | c', Q | c/c_F(P_H) and q/(K c_F(P_H)) | state `X` (`(n, 2)` layout) |
# | w(x) | face velocity over v_H | `Bed.w` |
# | beta', kappa | eq. 11.9, (1 - eps)K/eps | `beta`, `kap` |
# | r | P_H/P_L | `r` |
# | gamma | purge volume over feed volume, both actual (v_L t_L/(v_H t_H)) | `gamma` |
# | phi | mean over the feed step of the product-end c' (C/C0 of Ruthven's Fig. 11.22) | `phi_css` |
#
# **What the page derives (labelled G on the page, none printed by either source).** (G4) A characteristic moves toward the product end by beta' (r^beta' v_H t_H - v_L t_L) per cycle, because the gas in the voids carries the front during blowdown and repressurisation: in a pressure step with the product end closed x_p = 1 - x obeys x_p P^beta' = const. (G5) The drift vanishes at gamma_c = r^beta' in actual volumes, (P_L/P_H)^(1 - beta') in moles. (G8, G9) The cyclic steady state is a set of front positions and, for gamma at or below gamma_c, a closed-form product purity phi. Skarstrom's balance is gamma = 1, which is gamma_c at beta' = 0.

# %% [markdown]
# ## Parameters and assumptions
#
# Test condition T is Ruthven's Table 11.5 (CO2 in He on silica gel), the only fully printed parameter set. Everything marked **CHOSEN** is a choice of this page that neither source prints, with its reason.

# %%
tab = load_data("ruthven-1984-table-11-5.csv", page=PAGE, dtype=str)
meta_t5 = load_meta("ruthven-1984-table-11-5.csv", page=PAGE)
T5 = dict(zip(tab["name"], tab["value"]))
P = dict(eps=float(T5["bed_porosity"]), K=float(T5["K"]), PH=float(T5["feed_pressure"]),
         PL=float(T5["purge_pressure"]), thetaF=float(T5["dimensionless_time"]),
         pfrac=float(T5["time_steps_2_and_4_over_tstar"]), alpha=float(T5["alpha"]), kH=float(T5["k"]),
         tstar=float(T5["tstar"]), Pe=float(T5["Pe_fig1122"]))
G = cf.groups(P)
GC = cf.gcrit_vol(P)
L_CM = float(T5["column_length"])
P_AIR = {**P, "eps": float(T5["drier_porosity"]), "K": float(T5["drier_K"]), "PH": float(T5["drier_PH"]),
         "PL": float(T5["drier_PL"])}
P_WEAK = {**P, "eps": 0.4, "K": 1.0, "PH": 3.7, "PL": 1.0}          # CHOSEN weak case, beta' = 0.4 at r = 3.7
SKA = load_data("skarstrom-1960-printed.csv", page=PAGE, dtype=str)
S = dict(zip(SKA["name"], SKA["value"]))
print(cite_data(meta_t5))
md(f"""| quantity | value | source |
|---|---|---|
| bed voidage eps, equilibrium constant K | {P['eps']}, {P['K']} | Table 11.5 |
| pressures P_H, P_L (atm), ratio r | {P['PH']}, {P['PL']}, {G['r']:.4f} | Table 11.5 |
| feed and purge (Table 11.5's steps 1 and 3) duration t* v_H/L, pressurisation and blowdown | {P['thetaF']}, {P['pfrac']} of it | Table 11.5 |
| purge to feed alpha = v_L/v_H (equal step times, so alpha = gamma) | {P['alpha']} | Table 11.5 |
| k at P_H (1/s), k proportional to 1/P | {P['kH']} | Table 11.5 and its note |
| Pe | {P['Pe']:.0f} | Fig. 11.22 legend (Pe = 10^3 with k = 0.0467) |
| kappa, beta' = 1/(1 + kappa) | {G['kap']:.4f}, {G['beta']:.6f} | derived (eq. 11.9, K_2 = 0) |""")

# %% [markdown]
# **CHOSEN by the page, none printed (and why).**
# - *Pressurisation with feed through the feed end, product end closed* (Skarstrom's valves 13 and 14 admit the feed; Ruthven's Fig. 11.19 draws the feed entering the feed end, and a stream leaving the product end, which the page does not model). *Countercurrent blowdown through the feed end, purge from the product end.* Reason: the printed Table 11.4 does not give step 1.
# - *Exponential pressure history P(t) in pressurisation and blowdown.* Reason: it makes the face velocity constant in time in each step, so each step has one operator; the equilibrium results do not depend on P(t) (G3).
# - *Dispersion D = v_H L/Pe, uniform in x in pressurisation and blowdown* (D proportional to v in the feed and purge, as Ruthven writes). Reason: the dispersion claim below holds for uniform D; a D proportional to the local velocity is a break row.
# - *k = k_H P_H/P(t)* (Ruthven's note to Table 11.5).
# - *Purge by a clean gas in the equilibrium results* (equilibrium theory's hypothesis); *the other bed's product as the purge in the finite-rate headline* (Table 11.4's inlet condition, closed by the symmetry of a two-bed cyclic steady state: this bed's own feed-step outlet at the same step index, let down to P_L). The clean purge is the named comparison.
# - *The purge to feed ratio is by actual volume, feed step only* (the gas that pressurises the bed is not counted). A ratio in moles is gamma/r; Fig. 11.20a is not labelled with its basis, and the page reports both.
# - *The target of the finite-rate study*, a product with 1 part in 4000 of the feed key component, is Skarstrom's drier (4000 mol parts per million in, about one out, columns 8 and 9) applied to Ruthven's system.
# - *Grids and tolerances*, fixed before the run: upwind convection, backward Euler with 544 n/100 steps in the feed step (every step a whole number of steps), n = 100 to 1600 cells; cyclic steady state by GMRES (relative residual 1e-12, then one cycle changes the state by at most 1e-10), successive substitution as the second route (1e-11, at most 3000 cycles); thresholds 1e-4, 1e-2, 1e-3, 0.05 and the band [1, 2].
# - *The weak case beta' = 0.4 at P_H/P_L = 3.7* (eps 0.4, K 1): an invented condition to show how far the balance falls short when the bed holds little.
# - *The atmosphere, 14.696 psia*, to turn 40 psig into a pressure ratio, and standard conditions equal to room conditions (neither is printed).
#
# **Assumptions of equilibrium theory.** Isothermal, a linear isotherm, a trace key component on an inert carrier, no pressure drop, plug flow. Ruthven himself reports "considerable deviations" from experiment for this system.

# %% [markdown]
# ## The data
#
# Everything the page reads is a printed number (no point is taken from a figure for any result): Ruthven's Table 11.5 and the caption of his Fig. 11.21, the numbers of the patent's worked drier example, its Fig. 3 argument and its nitrogen and oxygen examples, each as strings with a sidecar; and the check values, a table of independent numbers computed by a separate script from the same equations (no page code, no pymrm).
#
# - The patent's numbers are what its text prints. Its "about" values are printed to the digits given, and the standard conditions of its s.c.f.m. are not printed.
# - The Fig. 11.21 label prints alpha = 20 and K = 9084 against the caption's 2.0 and 9000: the caption is used.
# - The digitised points of Fig. 11.20(a) (reading error about 0.02, `ruthven-1984-fig11-20a.csv`) are used for one overlay and one deviation; no result rests on them.
# - Neither source prints a boundary value, a cyclic-steady-state purity or a finite-rate purge, so there is nothing printed to agree or disagree with there: the page reports what it computes.

# %% [markdown]
# ## PyMRM implementation
#
# The bed is `Bed` in `model.py`. Every convective flux is `construct_convflux_upwind` with a face velocity field (uniform in the feed and purge, linear in x in the pressure steps, where the gas holdup of the closed bed changes), dispersion is `construct_grad` with a face coefficient, and `construct_div` closes the balance (Cartesian). Boundary conditions use the outward normal; the physical equation of each is in a comment in `Bed._transport`:
#
# - inlet (feed end in pressurisation and feed, product end in the purge): the Danckwerts flux condition, total flux w c_in;
# - outlet and closed end: `{"outflow": True}`, the first-order convective outlet with no dispersive flux (w = 0 at a closed end).
#
# Product and exhaust values are read as face values with `compute_boundary_values` under the same dictionaries (pitfall P8), never from the last cell. The state is `(n, 2)` (gas, adsorbed) with the linear driving force; the equilibrium bed is the same balance with Q = c'. The model is linear (linear isotherm, trace key component, prescribed pressure history), so every backward-Euler step is one sparse solve with a matrix factorised once per step type (once per step index in the pressure steps, where k varies as 1/P). Neither `newton` nor `NumJac` is used: Newton would converge in one iteration on the same matrix and `NumJac` would rebuild a Jacobian that is known. The cyclic steady state of a linear cycle is a linear periodic problem, solved by GMRES with one cycle per matrix-vector product.

# %%
bed_demo = Bed(P, 100, 4, 1.0)
for name in ("press", "feed", "blow", "purge"):
    print(name, "\n" + describe_bc(bed_demo.bcs[name], bed_demo.x_f))

# %% [markdown]
# ## Results
#
# ### R1. What the sources print, and the arithmetic they imply
#
# The patent's printed arithmetic checked in half units of the last printed digit, from the strings in the CSV (a count of 1 or below means consistent with rounding).

# %%
D_P, P1P0_P = float(S["rule_D"]), float(S["rule_P1_over_P0"])
R_calc = cf.rule_R(D_P, P1P0_P)
P1P0_calc = cf.psig_ratio(float(S["example_feed_pressure"]))
purge_ratio = (float(S["example_total_primary"]) - float(S["example_withdrawn"])) / float(S["example_total_primary"]) * P1P0_P
fig3 = cf.fig3_chain(float(S["fig3_partial_pressure_start"]),
                     float(S["fig3_pressure_high"]) / float(S["fig3_pressure_low"]), int(S["fig3_reductions"]))
vbed, nvol = cf.bed_volumes(float(S["example_vessel_length"]), float(S["example_vessel_diameter"]),
                            float(S["example_total_primary"]), float(S["example_on_cycle"]),
                            float(S["example_feed_pressure"]))
n2 = cf.n2_product(float(S["n2_product_flow"]), float(S["n2_product_oxygen"]), float(S["n2_product_argon"]))
n2_rec = n2 / (float(S["n2_feed_nitrogen"]) * float(S["n2_feed_flow"]))
o2_gap = float(S["o2_feed"]) - float(S["o2_primary"]) - float(S["o2_secondary"])
r1 = {"R": halves(R_calc, S["rule_R"]), "P1P0": halves(P1P0_calc, S["rule_P1_over_P0"]),
      "fig3": halves(fig3, S["fig3_partial_pressure_after_four_steps"]), "n2": halves(n2, S["n2_product_nitrogen_flow"]),
      "n2_rec": abs(n2_rec - float(S["n2_recovery"])) / 0.005}
md(f"""| printed | recomputed | distance in half units |
|---|---|---|
| purge R = {S['rule_R']} s.c.f.m. from R = (R + {S['rule_D']})/{S['rule_P1_over_P0']} | {R_calc:.6f} | {r1['R']:.2f} |
| P1/P0 = {S['rule_P1_over_P0']} from {S['example_feed_pressure']} psig (atmosphere 14.696 psia CHOSEN) | {P1P0_calc:.4f} | {r1['P1P0']:.2f} |
| partial pressure {S['fig3_partial_pressure_after_four_steps']} mm Hg after four 4:1 steps from 16 | {fig3:.4f} | {r1['fig3']:.2f} |
| nitrogen product {S['n2_product_nitrogen_flow']} s.c.f.m. | {n2:.4f} | {r1['n2']:.2f} |
| nitrogen recovery "approximately 45%" | {100 * n2_rec:.2f} % | {r1['n2_rec']:.2f} |""")
md(f"""**Two things the patent does not state.** Its worked example fixes D = {S['rule_D']} and the total primary effluent {S['example_total_primary']} s.c.f.m., so the purge is {float(S['example_total_primary']) - float(S['example_withdrawn']):.1f} by difference and the actual-volume purge to feed ratio is {purge_ratio:.2f} (inside Ruthven's one to two). Two inconsistencies of the patent's own text, printed only for the record and never used below: the oxygen example leaves {o2_gap:.3f} of {S['o2_feed']} s.c.f.m. unaccounted, and the drier example passes {nvol:.1f} gross adsorbent volumes per on cycle where it prefers "about {S['max_bed_volumes_per_on_cycle']}" (column 10; a standard temperature equal to room temperature CHOSEN). The patent prints no isotherm, so Figs. 2 and 4 to 8 are not rebuilt, and the rule's assumptions are not stated.""")

# %% [markdown]
# ### R2. The boundary in closed form
#
# From the characteristics (page derivation G4, G5) the drift of an interior front per cycle vanishes at gamma_c = r^beta' in actual volumes, (P_L/P_H)^(1 - beta') in moles; Skarstrom's rule is beta' = 0. Ruthven prints the curves of Fig. 11.20(a) only, with no closed form and no stated basis: the page derives the form and overlays the digitised points, a consistency check with a reading error of about 0.02 and nothing more.

# %%
CF = {}
def closed_forms(Pc, bp=None, Pa=None, Pw=None):
    """The R2 closed forms, with ``bp`` replacing beta' (Skarstrom's assumption is 0)."""
    Pa, Pw = P_AIR if Pa is None else Pa, P_WEAK if Pw is None else Pw
    return {"beta_co2": cf.groups(Pc)["beta"], "gcrit_co2": cf.gcrit_vol(Pc, bp), "excess_co2": cf.gcrit_excess(Pc, bp),
            "mol_co2": cf.gcrit_mol(Pc, bp), "gcrit_air": cf.gcrit_vol(Pa, bp), "excess_air": cf.gcrit_excess(Pa, bp),
            "weak": cf.gcrit_vol(Pw, bp), "share": 1.0 / cf.gcrit_vol(Pw, bp)}
CF = closed_forms(P)
fig20 = load_data("ruthven-1984-fig11-20a.csv", page=PAGE, dtype=str)
bp_d, r_d, y_d = (fig20[c].astype(float).to_numpy() for c in ("beta_prime", "PH_over_PL", "critical_purge_feed"))


def overlay_dev(basis="mol"):
    """Largest distance of the digitised Fig. 11.20(a) points from the closed form (basis 'mol' or 'vol')."""
    pw = (bp_d - 1.0) if basis == "mol" else bp_d
    return float(np.max(np.abs(y_d - r_d ** pw)))


OV = overlay_dev("mol")
md(f"""| case | beta' | critical purge/feed, actual volume | in moles |
|---|---|---|---|
| Ruthven's air drier (Fig. 11.21 caption: K {P_AIR['K']:.0f}, eps {P_AIR['eps']}, r {P_AIR['PH'] / P_AIR['PL']:.0f}) | {cf.beta_prime(P_AIR['eps'], P_AIR['K']):.3e} | 1 + {CF['excess_air']:.3e} | {cf.gcrit_mol(P_AIR):.4f} |
| CO2 on silica gel (Table 11.5) | {CF['beta_co2']:.6f} | 1 + {CF['excess_co2']:.6f} | {CF['mol_co2']:.4f} |
| weak case, beta' = 0.4 at r = 3.7 (CHOSEN) | 0.4 | {CF['weak']:.4f} | {cf.gcrit_mol(P_WEAK):.4f} |

For Ruthven's drier the balance is exact to a part in {1.0 / CF['excess_air']:.0f}; for the CO2 system Skarstrom's balance (gamma = 1) is {100 * CF['excess_co2']:.2f} % short of the boundary; in the weak case it supplies {100 * CF['share']:.0f} % of the purge the boundary asks for. The closed form in moles lies within {OV:.3f} of all {len(y_d)} digitised points of Fig. 11.20(a) (largest distance, at beta' = 0 and P_H/P_L = 4, where the curves are steep; the reading error is about 0.02); in actual volumes the largest distance is {overlay_dev('vol'):.2f}. That the digitised curves are molar follows from their falling as 1/r at beta' = 0, as the closed form does; Ruthven's own rule of thumb is by actual volume.""")

fig, ax = plt.subplots(figsize=(6.4, 4.0))
rr = np.linspace(2.0, 20.0, 200)
for bp, col in zip((0.0, 0.2, 0.4, 0.6, 0.8), plt.cm.viridis(np.linspace(0, 0.9, 5))):
    ax.plot(rr, rr ** (bp - 1.0), color=col, label=f"beta' = {bp}")
    m = np.isclose(bp_d, bp)
    ax.plot(r_d[m], y_d[m], "o", color=col, ms=4)
ax.set_xlabel("P_H / P_L"); ax.set_ylabel("critical purge/feed (moles)")
ax.set_title("closed form (lines) and digitised Fig. 11.20(a) (points)"); ax.legend(fontsize=8); plt.show()

# %% [markdown]
# ### R3. The boundary as a root of a pymrm solution
#
# Equilibrium bed (Q = c'). A cos^2 patch of the key component (centre 0.5, half-width 0.06 bed lengths) goes through one cycle with a clean feed and a clean purge; the drift d(gamma) is the change of its centroid. By G4 it is affine in gamma and vanishes at gamma_c. The page finds the root with `find_roots` on gamma in [0.5, 2.5], raising unless there is exactly one, on the space ladder n = 200 to 1600 with the four steps advanced exactly in time (`expm_multiply` of the four constant step operators), and separately with backward Euler on n = 400.

# %%
N_SP = (200, 400, 800, 1600)
L3 = ladder(lambda n: root_exact(P, n), N_SP)
NT_LADDER = (272, 544, 1088, 2176, 4352)
Lt = ladder(lambda Nt: root_be(P, 400, Nt), NT_LADDER)
root_400, leak_400 = root_exact(P, 400, with_leak=True)
root_400_inf = root_exact(P, 400, Pe=np.inf)
root_400_53, leak_400_53 = root_exact(P, 400, with_leak=True, Pe=53.0)
N_PE = (400, 800, 1600)
PE53 = ladder(lambda n: root_exact(P, n, Pe=53.0) - root_exact(P, n, Pe=np.inf), N_PE)   # shift of the root at Pe = 53
slope_res = slope_identity(P, 400)
fin_diff = abs(L3["values"][-1] - L3["values"][-2])
md(f"""**The root.** Exactly one root on [0.5, 2.5] at every level. Exact in time, the root is {L3['values'][-1]:.7f} at n = 1600 against the closed form {GC:.7f}; its error halves with n (errors {', '.join(f'{v - GC:.3e}' for v in L3['values'])}), observed orders {', '.join(f'{o:.4f}' for o in L3['orders'])}, and the first-order extrapolation of the two finest levels is {L3['rich1']:.9f}, which differs from the closed form by {abs(L3['rich1'] - GC):.1e} (the competing reading, Skarstrom's 1, is {L3['rich1'] - 1.0:.4f} away from it).

**Time.** With backward Euler on n = 400 and 272 to 4352 steps the roots are {', '.join(f'{v:.7f}' for v in Lt['values'])}, observed orders {', '.join(f'{o:.4f}' for o in Lt['orders'])}; the first-order limit differs from the exact-time root at n = 400 ({L3['values'][1]:.7f}) by {abs(Lt['rich1'] - L3['values'][1]):.1e}.

**Slope identity.** In feed and purge upwind with backward Euler moves the first moment exactly (w times the mass per step), so d(gamma) - d(0) = -beta' theta_F gamma to round-off; relative residual (here {slope_res:.1e}). All discretisation error sits in the pressure steps.

**Dispersion.** At Pe = {P['Pe']:.0f} (D uniform in x within each step, and no trace crossing either end) the root equals the root without dispersion to (here {abs(root_400 - root_400_inf):.1e}) and the trace leaving through the ends is (here {abs(leak_400):.1e}) of the patch. These are the two hypotheses of the statement: at Pe = 53 (Fig. 11.22 legend) the root moves by {PE53['rich1']:.3e} (first-order extrapolation of the shifts {', '.join(f'{v:.3e}' for v in PE53['values'])} on n = {N_PE[0]}, {N_PE[1]}, {N_PE[2]}) and {leak_400_53:.3e} of the patch leaves through the ends. A claim that dispersion never moves the boundary is not made.""")

gam = np.linspace(0.5, 2.0, 7)
f_d = exact_drift_fn(P, 400)
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.plot(gam, [f_d(g)[0] for g in gam], "o-", label="d(gamma), n = 400, exact in time")
ax.plot(gam, [cf.drift_eq(P, g) for g in gam], "--", label="G4 closed form")
ax.axvline(GC, color="C3", label="root = gamma_c"); ax.axvline(1.0, color="k", ls=":", label="Skarstrom, gamma = 1")
ax.axvline(P["alpha"], color="C2", ls=":", label="Ruthven alpha = 1.5"); ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("purge to feed, gamma (actual volume)"); ax.set_ylabel("drift per cycle (bed lengths)")
ax.legend(fontsize=8); plt.show()

# %% [markdown]
# ### R4. Cyclic steady state of the full cycle
#
# Equilibrium bed at Pe = infinity (equilibrium theory's hypothesis: no dispersion), feed of the key component, clean purge. The cyclic steady state of this linear cycle solves (I - A) X = b with GMRES, one cycle per matrix-vector product; successive substitution from a clean bed is the second route. The product purity phi is the mean over the feed step of the product-end concentration relative to the feed. Rules fixed before the run: the bed **cleans** if phi(1.1 gamma_c) is at most 1e-4 on n = 200, 400 and 800; it **fills** if phi(0.9 gamma_c) is at least 1e-2; Skarstrom's equality **fills** if phi(1.0) and the closed form G9(1.0) are both at least 1e-3.

# %%
N_V = (200, 400, 800)
PHI = {f: [phi_css(P, f * GC, n, Pe=np.inf) for n in N_V] for f in (1.1, 0.9)}
PHI["eq"] = [phi_css(P, 1.0, n, Pe=np.inf) for n in N_V]
G9 = {"eq": cf.phi_eq(P, 1.0), "090": cf.phi_eq(P, 0.9 * GC), "110": cf.phi_eq(P, 1.1 * GC)}
FR = cf.fronts(P, P["alpha"])
md(f"""At Pe = infinity.

| purge ratio | phi on n = {N_V[0]}, {N_V[1]}, {N_V[2]} | closed form G9 |
|---|---|---|
| 1.1 gamma_c = {1.1 * GC:.4f} | {', '.join(f'{v:.2e}' for v in PHI[1.1])} | {G9['110']:.1f} |
| gamma = 1 (Skarstrom's equality) | {', '.join(f'{v:.4f}' for v in PHI['eq'])} | {G9['eq']:.5f} |
| 0.9 gamma_c = {0.9 * GC:.4f} | {', '.join(f'{v:.4f}' for v in PHI[0.9])} | {G9['090']:.5f} |

At the printed alpha = {P['alpha']} the equilibrium cycle is {P['alpha'] / GC:.3f} times gamma_c: the front reaches {FR['z2']:.4f} of the bed at the end of the feed (a pure product needs it below 1, and a bed longer than {FR['lmin']:.4f} of its length), and {FR['z4']:.4f} at the end of the purge (below 0: the bed is clean after every purge). Near gamma_c the finite-volume cyclic steady state approaches G9 only slowly (numerical dispersion accumulates over the many cycles a patch stays in the bed), so only the verdicts are claimed there; G9 itself is checked far from gamma_c in V3.""")
bed4 = Bed(P, 400, nt_of(400), P["alpha"], equilibrium=True)
X4, phi4, info4 = bed4.css(record=True)
GAMS = np.linspace(0.2, 1.3 * GC, 18)
PHI_CURVE = [phi_css(P, g, 100) for g in GAMS]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for key, lab in (("press", "after pressurisation"), ("feed", "end of feed"), ("blow", "end of blowdown"), ("purge", "end of purge")):
    axs[0].plot(bed4.x_c, info4["states"][key], label=lab)
for z, lab in ((FR["z1"], "G8 z1"), (FR["z2"], "G8 z2"), (FR["z3"], "G8 z3")):
    axs[0].axvline(z, color="k", ls=":", lw=0.8)
axs[0].set_xlabel("x = z/L"); axs[0].set_ylabel("c' (gas, over feed at P_H)"); axs[0].set_xlim(0, 0.4)
axs[0].set_title("cyclic steady state at alpha = 1.5, n = 400"); axs[0].legend(fontsize=8)
axs[1].semilogy(GAMS, np.maximum(PHI_CURVE, 1e-16), "o", ms=3, label="pymrm cyclic steady state, n = 100")
axs[1].semilogy(GAMS, np.maximum([cf.phi_eq(P, g) for g in GAMS], 1e-16), "-", label="G9")
axs[1].axvline(GC, color="C3", label="gamma_c"); axs[1].axvline(1.0, color="k", ls=":", label="Skarstrom")
axs[1].set_ylim(1e-12, 1); axs[1].set_xlabel("gamma"); axs[1].set_ylabel("phi"); axs[1].legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### R5. Ruthven's finite rates
#
# Table 11.5's k, with k proportional to 1/P and Pe = 1000, and the purge supplied by the other bed (Table 11.4), closed by the symmetry of a two-bed cyclic steady state; the clean purge as the named comparison. `find_roots` on log(4000 phi) over [1.15, 1.5] on n = 100, 200, 400 gives the purge to feed ratio gamma_target at which phi = 1/4000; it is extrapolated at first order from the two finest levels (rule: the quoted value is the extrapolated one).

# %%
N_R5 = (100, 200, 400)
R5 = {}
for name, coupled in (("coupled", True), ("clean", False)):
    vals = [target(P, n, coupled) for n in N_R5]
    d = np.diff(vals)
    R5[name] = {"values": vals, "order": math.log(abs(d[0] / d[1])) / math.log(2.0), "ext": 2.0 * vals[-1] - vals[-2],
                "ext_coarse": 2.0 * vals[1] - vals[0],
                "phi_alpha": [phi_css(P, P["alpha"], n, equilibrium=False, coupled=coupled) for n in N_R5]}
md(f"""| purge | gamma_target on n = {N_R5[0]}, {N_R5[1]}, {N_R5[2]} | observed order | extrapolated | phi at alpha = {P['alpha']} on the same grids |
|---|---|---|---|---|
| coupled (other bed's product) | {', '.join(f'{v:.5f}' for v in R5['coupled']['values'])} | {R5['coupled']['order']:.3f} | {R5['coupled']['ext']:.4f} | {', '.join(f'{v:.2e}' for v in R5['coupled']['phi_alpha'])} |
| clean | {', '.join(f'{v:.5f}' for v in R5['clean']['values'])} | {R5['clean']['order']:.3f} | {R5['clean']['ext']:.4f} | {', '.join(f'{v:.2e}' for v in R5['clean']['phi_alpha'])} |

Rules fixed before the run: **INSIDE** if 1 <= gamma_target <= 2 (coupled, extrapolated), **MOVED** if gamma_target - gamma_c >= 0.05 (half a unit of the printed alpha = 1.5). The coupled target is {R5['coupled']['ext']:.4f}, {R5['coupled']['ext'] - GC:.4f} above gamma_c = {GC:.4f} and {R5['coupled']['ext'] - 1.0:.4f} above Skarstrom's 1; the clean-purge target is {R5['clean']['ext']:.4f}, so the coupling raises it by {R5['coupled']['ext'] - R5['clean']['ext']:.4f}. At Ruthven's printed alpha = {P['alpha']} the product is below the target on every grid (the finest grid gives {R5['coupled']['phi_alpha'][-1]:.2e} coupled and {R5['clean']['phi_alpha'][-1]:.2e} clean, against {TARGET:.2e}).""")
GR = np.linspace(1.0, 1.6, 13)
bed5 = Bed(P, 100, nt_of(100), 1.0, coupled=True)
bed5c = Bed(P, 100, nt_of(100), 1.0)
PC, PCL = [], []
for g in GR:
    bed5.set_gamma(g); PC.append(bed5.css()[1]); bed5c.set_gamma(g); PCL.append(bed5c.css()[1])
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.semilogy(GR, PC, "o-", ms=3, label="coupled purge, n = 100"); ax.semilogy(GR, PCL, "s-", ms=3, label="clean purge, n = 100")
ax.axhline(TARGET, color="k", ls=":", label="1 in 4000"); ax.axvspan(1.0, 2.0, color="C2", alpha=0.08, label="Ruthven's band [1, 2]")
ax.axvline(GC, color="C3", label="gamma_c (equilibrium)"); ax.axvline(1.0, color="k", lw=0.6)
ax.axvline(R5["coupled"]["ext"], color="C0", ls="--", label="gamma_target, coupled, extrapolated")
ax.axvline(R5["clean"]["ext"], color="C1", ls="--", label="gamma_target, clean, extrapolated")
ax.set_xlabel("gamma"); ax.set_ylabel("phi (CSS)"); ax.legend(fontsize=7); plt.show()

# %% [markdown]
# ## Validation
#
# Each could have failed; each number is a registered claim, and the break table at the end shows the defect that makes each claim fail.
#
# **V7, the page's functions against independent check values.** The check values are one table of 43 numbers computed by a separate script (numpy and scipy, no pymrm, no page code) from the same printed numbers and equations; the page's own functions reproduce every row before any claim is registered, the finite-rate rows within their stated tolerance of 1 %.

# %%
def check_rows(Pc, ext_clean, ext_coupled):
    """The page's value for every row of ``data/check_values.csv`` (test condition T and the named points)."""
    g = cf.groups(Pc)
    fr = cf.fronts(Pc, Pc["alpha"])
    gc = cf.gcrit_vol(Pc)
    rows = {
        "pat_R_example_scfm": R_calc, "pat_example_purge_vol_ratio": purge_ratio, "pat_P1P0_from_40psig": P1P0_calc,
        "pat_fig3_pp_after_four_steps_mmHg": fig3, "pat_bed_volume_ft3": vbed,
        "pat_example_bed_volumes_per_on_cycle": nvol, "pat_n2_product_scfm": n2, "pat_n2_recovery": n2_rec,
        "pat_n2_secondary_scfm": float(S["n2_secondary_per_cycle"]) * float(S["n2_cycles_per_minute"]),
        "pat_o2_balance_gap_scfm": o2_gap,
        "ru_beta_air_drier": cf.beta_prime(P_AIR["eps"], P_AIR["K"]), "ru_gcrit_vol_air_drier": cf.gcrit_vol(P_AIR),
        "ru_gcrit_excess_air_drier": cf.gcrit_excess(P_AIR), "ru_gcrit_mol_air_drier": cf.gcrit_mol(P_AIR),
        "ru_beta_co2": g["beta"], "ru_gcrit_vol_co2": gc, "ru_gcrit_excess_co2": cf.gcrit_excess(Pc),
        "ru_gcrit_mol_co2": cf.gcrit_mol(Pc), "ru_alpha_over_gcrit_co2": Pc["alpha"] / gc,
        "ru_vH_cm_per_s": Pc["thetaF"] * L_CM / Pc["tstar"], "ru_kL_over_vH": g["kk"],
        "ru_linear_combination_pe1000": cf.linear_combination(Pc, float(T5["Pe_fig1122"]), Pc["kH"]),
        "ru_linear_combination_pe53_kinf": cf.linear_combination(Pc, float(T5["Pe_fig1122_b"]), None),
        "ru_linear_combination_pe60_k039": cf.linear_combination(Pc, float(T5["Pe_fig1122_c"]), float(T5["k_fig1122_c"])),
        "ch_weak_gcrit_vol": cf.gcrit_vol(P_WEAK),
        "eq_front_advance_per_feed": fr["advance"], "eq_front_after_pressurisation": fr["z1"],
        "eq_front_end_of_feed": fr["z2"], "eq_front_end_of_purge": fr["z4"], "eq_lmin_over_L": fr["lmin"],
        "eq_inventory_end_of_feed": fr["inventory"], "eq_drift_per_cycle_alpha": cf.drift_eq(Pc, Pc["alpha"]),
        "eq_drift_per_cycle_gamma1": cf.drift_eq(Pc, 1.0), "eq_phi_css_gamma1": cf.phi_eq(Pc, 1.0),
        "eq_phi_css_gamma09gc": cf.phi_eq(Pc, 0.9 * gc), "eq_phi_css_gamma05": cf.phi_eq(Pc, 0.5),
        "eq_phi_slope_at_gcrit": -1.0 / g["r"], "fv_gamma_target_co2": ext_clean,
        "fv_gamma_target_co2_coupled": ext_coupled}
    for bp, name in ((0.2, "beta2"), (0.4, "beta4"), (0.6, "beta6"), (0.8, "beta8")):
        rows[f"ru_fig1120a_r8_{name}"] = cf.gcrit_mol({**Pc, "PH": 8.0, "PL": 1.0}, bp)
    return rows


COMPUTED = check_rows(P, R5["clean"]["ext"], R5["coupled"]["ext"])
CHECK = load_data("check_values.csv", page=PAGE)
dev_ok = assert_check_values(COMPUTED, page=PAGE)


def worst_dev(computed, which):
    """Largest relative deviation from the check table over the closed-form rows or the finite-rate rows."""
    vals = {r.name: float(r.value) for r in CHECK.itertuples()}
    return max(abs(computed[k] / vals[k] - 1.0) for k in vals if k.startswith("fv_") == (which == "fv"))


# %% [markdown]
# ### The claims
#
# `define_rows` declares every break row before it runs. A defect enters through a call argument, wherever the parameter enters; the table at the end of the page records, for each claim, the row that makes its own check fail.

# %%
ROWS = [
    "beta' = 0 in the closed form (Skarstrom's assumption)",
    "40 psig read as absolute",
    "D read as 0.05 s.c.f.m.",
    "three pressure reductions read for four",
    "product oxygen read as 0.15",
    "P1/P0 read as 7.4",
    "Fig. 11.20(a) compared with the actual-volume form",
    "pressure steps frozen (no flow in pressurisation and blowdown)",
    "feed velocity error 1.0 sqrt(dx)",
    "feed velocity error 1.0 sqrt(dt)",
    "feed steps 545.5 rounded",
    "D proportional to |w| in pressurisation and blowdown",
    "Pe = 53 for the dispersion claims",
    "Pe read as 530 for the Pe = 53 claims",
    "K read as 5.27 (a decade low)",
    "K read as 527 (a decade high)",
    "purge velocity 1.25 times",
    "purge velocity 1.1 times",
    "feed during pressurisation at the P_H concentration",
    "GMRES stopped at 1e-4",
    "product read under a zero-gradient dictionary",
    "k read as half of Table 11.5",
    "purge velocity 0.5 times in the finite-rate target",
    "K read as 0.527 in gamma_c only",
    "coupling in one route only",
    "alpha read as 1.0",
    "feed velocity error -1.0 sqrt(dx) in the finite-rate ladder",
]
claims.define_rows(ROWS)
B = claims.breaks

# %% [markdown]
# **R1 and R2: the printed arithmetic and the closed forms.**

# %%
def r1_values(D=D_P, psig=float(S["example_feed_pressure"]), gauge=True, reductions=int(S["fig3_reductions"]),
              o2=float(S["n2_product_oxygen"]), P1P0=P1P0_P):
    """The R1 numbers from the printed strings; each argument is a misreading a break row injects."""
    ratio = cf.psig_ratio(psig, gauge=gauge)
    nv = cf.bed_volumes(float(S["example_vessel_length"]), float(S["example_vessel_diameter"]),
                        float(S["example_total_primary"]), float(S["example_on_cycle"]), psig)[1]
    if not gauge:
        nv = float(S["example_total_primary"]) * float(S["example_on_cycle"]) * 14.696 / psig / vbed
    n2f = cf.n2_product(float(S["n2_product_flow"]), o2, float(S["n2_product_argon"]))
    f3 = cf.fig3_chain(float(S["fig3_partial_pressure_start"]), float(S["fig3_pressure_high"]) / float(S["fig3_pressure_low"]), reductions)
    return {"R": halves(cf.rule_R(D, P1P0), S["rule_R"]), "P1P0": halves(ratio, S["rule_P1_over_P0"]),
            "fig3": halves(f3, S["fig3_partial_pressure_after_four_steps"]),
            "n2": halves(n2f, S["n2_product_nitrogen_flow"]),
            "n2_rec": abs(n2f / (float(S["n2_feed_nitrogen"]) * float(S["n2_feed_flow"])) - float(S["n2_recovery"])) / 0.005,
            "purge": (float(S["example_total_primary"]) - float(S["example_withdrawn"])) / float(S["example_total_primary"]) * P1P0,
            "nvol": nv}


R1V = r1_values()
note_half = "half a unit of the last printed digit (a distance of at most 1 is consistent with rounding)"
claims.bound("r1_R_halfunits", R1V["R"], max=1.0, basis="chosen", note=note_half)
claims.bound("r1_P1P0_halfunits", R1V["P1P0"], max=1.0, basis="chosen", note=note_half)
claims.bound("r1_fig3_halfunits", R1V["fig3"], max=1.0, basis="chosen", note=note_half)
claims.bound("r1_n2_flow_halfunits", R1V["n2"], max=1.0, basis="chosen", note=note_half)
claims.bound("r1_n2_recovery_halfunits", R1V["n2_rec"], max=1.0, basis="chosen", note=note_half)
claims.bound("r1_purge_ratio_in_band", R1V["purge"], min=1.0, max=2.0, basis="chosen",
             note="Ruthven's rule of thumb: between one and two times the feed volume")
claims.value("r1_bed_volumes", R1V["nvol"], rtol=0.01)
B("D read as 0.05 s.c.f.m.", "r1_R_halfunits", r1_values(D=0.05)["R"])
B("40 psig read as absolute", "r1_P1P0_halfunits", r1_values(gauge=False)["P1P0"])
B("40 psig read as absolute", "r1_bed_volumes", r1_values(gauge=False)["nvol"])
B("three pressure reductions read for four", "r1_fig3_halfunits", r1_values(reductions=3)["fig3"])
B("product oxygen read as 0.15", "r1_n2_flow_halfunits", r1_values(o2=0.15)["n2"])
B("product oxygen read as 0.15", "r1_n2_recovery_halfunits", r1_values(o2=0.15)["n2_rec"])
B("P1/P0 read as 7.4", "r1_purge_ratio_in_band", r1_values(P1P0=7.4)["purge"])

claims.value("r2_beta_co2", CF["beta_co2"], rtol=1e-6)
for key in ("gcrit_co2", "excess_co2", "mol_co2", "gcrit_air", "excess_air", "weak", "share"):
    claims.value(f"r2_{key}", CF[key], rtol=1e-6)
claims.value("r2_overlay_max_dev", OV, rtol=1e-3)
CF_K = closed_forms({**P, "K": 5.27})
CF_B0 = closed_forms(P, bp=0.0)
T5_PRINTED = {"eps": T5["bed_porosity"], "K": T5["K"], "PH": T5["feed_pressure"], "PL": T5["purge_pressure"]}
GC_BAND = gc_band(T5_PRINTED)
claims.value("r2_gcrit_co2_lo", GC_BAND[0], rtol=1e-6)
claims.value("r2_gcrit_co2_hi", GC_BAND[1], rtol=1e-6)
md(f"**Band of gamma_c.** gamma_c = {CF['gcrit_co2']:.4f} for Table 11.5; over half a unit of the last printed digit of eps ({T5_PRINTED['eps']}), K ({T5_PRINTED['K']}), P_H ({T5_PRINTED['PH']}) and P_L ({T5_PRINTED['PL']}) it lies in [{GC_BAND[0]:.4f}, {GC_BAND[1]:.4f}] (corners of the box: gamma_c is monotone in each).")
B("K read as 5.27 (a decade low)", "r2_gcrit_co2_lo", gc_band({**T5_PRINTED, "K": "5.27"})[0])
B("K read as 5.27 (a decade low)", "r2_gcrit_co2_hi", gc_band({**T5_PRINTED, "K": "5.27"})[1])
B("K read as 5.27 (a decade low)", "r2_beta_co2", CF_K["beta_co2"])
for key in ("gcrit_co2", "excess_co2", "mol_co2", "gcrit_air", "excess_air", "weak", "share"):
    B("beta' = 0 in the closed form (Skarstrom's assumption)", f"r2_{key}", CF_B0[key])
B("Fig. 11.20(a) compared with the actual-volume form", "r2_overlay_max_dev", overlay_dev("vol"))

# %% [markdown]
# **R3 and V1, V2: the root, the ladders and the dispersion statement.** Windows fixed before the run: observed orders in [0.95, 1.05] on each ladder, the extrapolated root within 1e-8 of r^beta' and at least 0.01 above 1, the slope identity and the dispersion statement at round-off (bounds 1e-12).

# %%
claims.bound("r3_root_gap_to_closed_form", abs(L3["rich1"] - GC), max=1e-8, basis="theory",
             note="extrapolated drift root against r^beta' (ROOT AT CLOSED FORM)")
claims.bound("r3_root_above_skarstrom", L3["rich1"] - 1.0, min=0.01, basis="chosen",
             note="the competing reading, Skarstrom's 1, is excluded by 0.01, over 100 times the finest grid error")
claims.bound("r3_order_min", float(np.min(L3["orders"])), min=0.95, max=1.05, basis="theory",
             note="first-order scheme; window fixed before the run")
claims.bound("r3_order_max", float(np.max(L3["orders"])), min=0.95, max=1.05, basis="theory",
             note="first-order scheme; window fixed before the run")
claims.value("r3_finest_error", L3["values"][-1] - GC, rtol=0.01)
claims.bound("r3_slope_identity_residual", slope_res, max=1e-12, basis="identity",
             note="d(gamma) - d(0) = -beta' theta_F gamma, upwind with backward Euler moves the first moment exactly")
claims.bound("r3_roundoff_companion", fin_diff / max(slope_res * cf.groups(P)["beta"] * P["thetaF"] * GC, 1e-18),
             min=1e4, basis="theory", note="finest root difference over the round-off of the exact first moment")
claims.bound("r3_time_order_min", float(np.min(Lt["orders"])), min=0.95, max=1.05, basis="theory",
             note="backward Euler; window fixed before the run")
claims.bound("r3_time_order_max", float(np.max(Lt["orders"])), min=0.95, max=1.05, basis="theory",
             note="backward Euler; window fixed before the run")
claims.bound("r3_time_limit_gap", abs(Lt["rich1"] - L3["values"][1]), max=1e-9, basis="theory",
             note="first-order limit in time against the exact-time root on the same grid")
claims.bound("r3_pe_shift", abs(root_400 - root_400_inf), max=1e-12, basis="theory",
             note="uniform D in x within each step and no trace crossing the ends: dispersion leaves the first moment")
claims.bound("r3_pe_leak", abs(leak_400), max=1e-12, basis="theory", note="trace leaving through the ends at Pe = 1000")
claims.value("r3_pe53_shift", PE53["rich1"], rtol=0.01)
claims.value("r3_pe53_leak", leak_400_53, rtol=0.05)

frozen = root_exact(P, 400, freeze_pressure=True)
rich_short = 2.0 * L3["values"][1] - L3["values"][0]                     # undefected, same shortened ladder (n = 200, 400)
rich_frozen = 2.0 * frozen - root_exact(P, 200, freeze_pressure=True)
B("pressure steps frozen (no flow in pressurisation and blowdown)", "r3_root_gap_to_closed_form", abs(rich_frozen - GC))
B("pressure steps frozen (no flow in pressurisation and blowdown)", "r3_root_above_skarstrom", rich_frozen - 1.0)
md(f"""**Break row on a shortened ladder.** With the pressure steps frozen the extrapolated root on n = 200, 400 is {rich_frozen:.6f} (distance from the closed form {abs(rich_frozen - GC):.4f}); the undefected extrapolation on the same two levels is {rich_short:.9f}, {abs(rich_short - GC):.1e} from it.""")
c_sp = 1.0
Ld = ladder(lambda n: root_exact(P, n, wdefect=c_sp * math.sqrt(1.0 / n)), N_SP)
B("feed velocity error 1.0 sqrt(dx)", "r3_order_min", float(np.min(Ld["orders"])))
B("feed velocity error 1.0 sqrt(dx)", "r3_order_max", float(np.max(Ld["orders"])))
B("feed velocity error 1.0 sqrt(dx)", "r3_finest_error", Ld["values"][-1] - GC)
Lr = ladder(lambda Nt: root_be(P, 400, Nt, wdefect=math.sqrt(P["thetaF"] / Nt)), NT_LADDER)
B("feed velocity error 1.0 sqrt(dt)", "r3_time_order_min", float(np.min(Lr["orders"])))
B("feed velocity error 1.0 sqrt(dt)", "r3_time_order_max", float(np.max(Lr["orders"])))
B("feed velocity error 1.0 sqrt(dt)", "r3_time_limit_gap", abs(Lr["rich1"] - L3["values"][1]))
slope_rd = slope_identity(P, 400, dt=P["thetaF"] / 545.5, steps_rounding=True)
B("feed steps 545.5 rounded", "r3_slope_identity_residual", slope_rd)
B("feed steps 545.5 rounded", "r3_roundoff_companion", fin_diff / max(slope_rd * cf.groups(P)["beta"] * P["thetaF"] * GC, 1e-18))
r_loc, lk_loc = root_exact(P, 400, with_leak=True, dispersion_pressure="local")
B("D proportional to |w| in pressurisation and blowdown", "r3_pe_shift", abs(r_loc - root_400_inf))
B("Pe = 53 for the dispersion claims", "r3_pe_shift", abs(root_400_53 - root_400_inf))
B("Pe = 53 for the dispersion claims", "r3_pe_leak", abs(leak_400_53))
r_530, lk_530 = root_exact(P, 400, with_leak=True, Pe=530.0)
B("Pe read as 530 for the Pe = 53 claims", "r3_pe53_shift", r_530 - root_400_inf)
B("Pe read as 530 for the Pe = 53 claims", "r3_pe53_leak", lk_530)

# %% [markdown]
# **R4 and V3 to V5: the verdicts, G9 far from the boundary, the two routes and the trace balance.** V3 compares the closed form G9 with the cyclic steady state at gamma = 0.3 (far from gamma_c) at Pe = infinity, G9's hypothesis (no dispersion), n = 400, 800, 1600; windows fixed before the run: observed order in [0.95, 1.05] and the first-order extrapolation within 1e-7 of G9. V4: GMRES against successive substitution, state gap at most 1e-8. V5: fed (pressurisation plus feed) minus product, blowdown and purge exhaust, per cycle, at most 1e-11 relative, from face values.

# %%
N_V3 = (400, 800, 1600)
G9_03 = cf.phi_eq(P, 0.3)
V3 = ladder(lambda n: phi_css(P, 0.3, n, Pe=np.inf), N_V3)
BED4 = Bed(P, 100, nt_of(100), 1.1 * GC, equilibrium=True)
BED4L = Bed(P, 100, nt_of(100), P["alpha"])
X_g, _ = BED4.css()
X_s, _, cyc4 = BED4.css_substitution()
XL_g, _ = BED4L.css()
XL_s, _, cycL = BED4L.css_substitution()
gap_eq = float(np.max(np.abs(X_g - X_s)))
gap_ldf = float(np.max(np.abs(XL_g - XL_s)))
bal_eq = balance(P, 200, 1.3, equilibrium=True)
bal_ldf = balance(P, 100, 1.3, equilibrium=False)
md(f"""**Verdicts.** CLEANS: phi(1.1 gamma_c) is {max(PHI[1.1]):.1e} at most (rule: at most 1e-4). FILLS: phi(0.9 gamma_c) is {min(PHI[0.9]):.4f} at least (rule: at least 1e-2). EQUALITY FILLS: phi(1.0) is {min(PHI['eq']):.4f} at least and G9(1.0) is {G9['eq']:.5f} (rule: at least 1e-3 each). All three rules hold, with margins {1e-4 / max(PHI[1.1]):.0f}, {min(PHI[0.9]) / 1e-2:.1f} and {min(min(PHI['eq']), G9['eq']) / 1e-3:.1f} times their thresholds.

**V3, G9 far from the boundary, at Pe = infinity (G9's hypothesis).** At gamma = 0.3 the closed form is {G9_03:.7f}; the cyclic steady state differs from it by {', '.join(f'{v - G9_03:.2e}' for v in V3['values'])} on n = {N_V3[0]}, {N_V3[1]}, {N_V3[2]}, observed order {V3['orders'][0]:.3f} (window [0.95, 1.05] fixed before the run: {'inside' if 0.95 <= V3['orders'][0] <= 1.05 else 'outside'}), and the first-order extrapolation differs by {V3['rich1'] - G9_03:.2e} (bound 1e-7 fixed with it: {'inside' if abs(V3['rich1'] - G9_03) <= 1e-7 else 'outside'}).

**V4.** The two routes to the cyclic steady state differ by (here {gap_eq:.1e}) in the equilibrium cycle at 1.1 gamma_c and (here {gap_ldf:.1e}) in the finite-rate cycle at alpha = 1.5 (n = 100). **V5.** The trace balance closes to (here {bal_eq:.1e}) (equilibrium, n = 200) and (here {bal_ldf:.1e}) (finite rate, n = 100).""")

claims.bound("r4_phi_110_max", max(PHI[1.1]), max=1e-4, basis="chosen",
             note="CLEANS: phi(1.1 gamma_c) at n = 200, 400, 800, threshold fixed before the run")
claims.bound("r4_phi_090_min", min(PHI[0.9]), min=1e-2, basis="chosen",
             note="FILLS: phi(0.9 gamma_c) at n = 200, 400, 800, threshold fixed before the run")
claims.bound("r4_phi_100_min", min(PHI["eq"]), min=1e-3, basis="chosen",
             note="EQUALITY FILLS: phi(1.0) at n = 200, 400, 800, threshold fixed before the run")
claims.bound("r4_G9_100_min", G9["eq"], min=1e-3, basis="chosen", note="EQUALITY FILLS: the closed form G9(1.0)")
claims.value("r4_G9_100", G9["eq"], rtol=1e-6)
claims.value("r4_G9_090", G9["090"], rtol=1e-6)
claims.value("r4_front_end_of_feed", FR["z2"], rtol=1e-6)
claims.value("r4_front_end_of_purge", FR["z4"], rtol=1e-6)
claims.value("r4_lmin_over_L", FR["lmin"], rtol=1e-6)
claims.value("v3_gap_finest", V3["values"][-1] - G9_03, rtol=0.05)
claims.bound("v3_order", float(V3["orders"][0]), min=0.95, max=1.05, basis="theory", note="first order; window fixed before the run; Pe = infinity, G9's hypothesis")
claims.bound("v3_extrapolated_gap", abs(V3["rich1"] - G9_03), max=1e-7, basis="chosen", note="first-order extrapolation against G9 at Pe = infinity; bound fixed before the run")
claims.bound("v4_gap_equilibrium", gap_eq, max=1e-8, basis="tolerance", note="GMRES 1e-12 against substitution 1e-11")
claims.bound("v4_gap_finite_rate", gap_ldf, max=1e-8, basis="tolerance", note="GMRES 1e-12 against substitution 1e-11")
claims.bound("v5_balance_equilibrium", bal_eq, max=1e-11, basis="identity", note="face values; inventory change zero at the cyclic steady state")
claims.bound("v5_balance_finite_rate", bal_ldf, max=1e-11, basis="identity", note="face values; inventory change zero at the cyclic steady state")

Kb = {**P, "K": 5.27}
B("K read as 5.27 (a decade low)", "r4_phi_110_max", phi_css(P, 1.1 * GC, 200, P_bed=Kb, Pe=np.inf))
B("purge velocity 1.25 times", "r4_phi_090_min", phi_css(P, 0.9 * GC, 200, purge_factor=1.25, Pe=np.inf))
B("purge velocity 1.1 times", "r4_phi_100_min", phi_css(P, 1.0, 200, purge_factor=1.1, Pe=np.inf))
B("K read as 527 (a decade high)", "r4_G9_100_min", cf.phi_eq({**P, "K": 527.0}, 1.0))
B("K read as 5.27 (a decade low)", "r4_G9_100", cf.phi_eq(Kb, 1.0))
B("K read as 5.27 (a decade low)", "r4_G9_090", cf.phi_eq(Kb, 0.9 * cf.gcrit_vol(Kb)))
B("K read as 5.27 (a decade low)", "r4_front_end_of_feed", cf.fronts(Kb, P["alpha"])["z2"])
B("K read as 5.27 (a decade low)", "r4_front_end_of_purge", cf.fronts(Kb, P["alpha"])["z4"])
B("K read as 5.27 (a decade low)", "r4_lmin_over_L", cf.fronts(Kb, P["alpha"])["lmin"])
V3b = phi_css(P, 0.3, 400, Pe=np.inf, press_feed_conc="P_H")
B("feed during pressurisation at the P_H concentration", "v3_gap_finest", V3b - G9_03)
B("feed during pressurisation at the P_H concentration", "v3_extrapolated_gap", abs(V3b - G9_03))
V3w = ladder(lambda n: phi_css(P, 0.3, n, Pe=np.inf, wdefect=1.0 * math.sqrt(1.0 / n)), N_V3)
B("feed velocity error 1.0 sqrt(dx)", "v3_order", float(V3w["orders"][0]))
Bt = Bed(P, 100, nt_of(100), 1.1 * GC, equilibrium=True)
Xt, _ = Bt.css(tol_krylov=1e-4, tol_state=1e-2)
Btl = Bed(P, 100, nt_of(100), P["alpha"])
Xtl, _ = Btl.css(tol_krylov=1e-4, tol_state=1e-2)
B("GMRES stopped at 1e-4", "v4_gap_equilibrium", float(np.max(np.abs(Xt - X_s))))
B("GMRES stopped at 1e-4", "v4_gap_finite_rate", float(np.max(np.abs(Xtl - XL_s))))
B("product read under a zero-gradient dictionary", "v5_balance_equilibrium",
  balance(P, 200, 1.3, equilibrium=True, outlet_read="zero_gradient"))
B("product read under a zero-gradient dictionary", "v5_balance_finite_rate",
  balance(P, 100, 1.3, equilibrium=False, outlet_read="zero_gradient"))

# %% [markdown]
# **R5 and V6: the finite-rate target.** Rules fixed before the run: INSIDE, MOVED, observed orders in [0.9, 1.2] (a coupled and a clean ladder of one order each), the check values' tolerance 1e-2 on the extrapolated target. The break rows of this section run on shortened ladders (n = 50, 100 for the extrapolated target, n = 50, 100, 200 for the order); each is compared with the undefected value on the same shortened ladder, printed below.

# %%
tc, tcl = R5["coupled"], R5["clean"]
claims.value("r5_target_coupled", tc["ext"], rtol=0.01)
claims.value("r5_target_clean", tcl["ext"], rtol=0.01)
claims.bound("r5_inside_band", tc["ext"], min=1.0, max=2.0, basis="chosen", note="INSIDE: Ruthven's one to two times, coupled, extrapolated")
claims.bound("r5_moved_coupled", tc["ext"] - GC, min=0.05, basis="chosen", note="MOVED: half a unit of the printed alpha = 1.5")
claims.bound("r5_moved_clean", tcl["ext"] - GC, min=0.05, basis="chosen", note="MOVED: half a unit of the printed alpha = 1.5")
claims.bound("r5_order_coupled", tc["order"], min=0.9, max=1.2, basis="theory", note="first order; window fixed before the run")
claims.bound("r5_order_clean", tcl["order"], min=0.9, max=1.2, basis="theory", note="first order; window fixed before the run")
claims.value("r5_gap_coupled_minus_clean", tc["ext"] - tcl["ext"], rtol=0.05)
claims.bound("r5_phi_at_alpha_max", max(max(tc["phi_alpha"]), max(tcl["phi_alpha"])), max=TARGET, basis="chosen",
             note="the product at the printed alpha = 1.5 is below 1 in 4000 on every grid of both purges")
claims.bound("v6_finite_rate_worst_dev", worst_dev(COMPUTED, "fv"), max=1e-2, basis="tolerance",
             note="extrapolated targets against the check table's finite-volume rows")
claims.bound("v7_closed_form_worst_dev", worst_dev(COMPUTED, "closed"), max=1e-11, basis="tolerance",
             note="every closed-form row of the check table")


claims.value("r5_target_coupled_n200", tc["ext_coarse"], rtol=0.01)
md(f"**Spread over the ladder.** The first-order extrapolation from n = {N_R5[0]}, {N_R5[1]} gives {tc['ext_coarse']:.4f} (coupled) and {tcl['ext_coarse']:.4f} (clean), against {tc['ext']:.4f} and {tcl['ext']:.4f} from n = {N_R5[1]}, {N_R5[2]}. P(t), D and k in the pressure steps are CHOSEN and were not varied.")


def short_target(n_pair, coupled, **kw):
    """First-order extrapolated target on a two-level shortened ladder."""
    a, b = (target(P, n, coupled, lo=1.15, hi=10.0, n_scan=8, **kw) for n in n_pair)
    return 2.0 * b - a, a, b


NP = (50, 100)
base_c = short_target(NP, True)
base_cl = short_target(NP, False)
k_c = short_target(NP, True, kscale=0.5)
k_cl = short_target(NP, False, kscale=0.5)
# a shortened ladder's undefected value is off the production one, so each row records the production value plus the
# defect's shift on the same shortened ladder
SHIFT_K_C, SHIFT_K_CL = k_c[0] - base_c[0], k_cl[0] - base_cl[0]
SHIFT_PF = short_target(NP, True, purge_factor=0.5)[0] - base_c[0]
B("k read as half of Table 11.5", "r5_target_coupled", tc["ext"] + SHIFT_K_C)
B("k read as half of Table 11.5", "r5_target_clean", tcl["ext"] + SHIFT_K_CL)
B("k read as half of Table 11.5", "r5_target_coupled_n200", tc["ext_coarse"] + SHIFT_K_C)
B("purge velocity 0.5 times in the finite-rate target", "r5_inside_band", tc["ext"] + SHIFT_PF)
B("k read as half of Table 11.5", "v6_finite_rate_worst_dev",
  worst_dev(check_rows(P, tcl["ext"] + SHIFT_K_CL, tc["ext"] + SHIFT_K_C), "fv"))
gc_k = cf.gcrit_vol({**P, "K": 0.527})
B("K read as 0.527 in gamma_c only", "r5_moved_coupled", tc["ext"] - gc_k)
B("K read as 0.527 in gamma_c only", "r5_moved_clean", tcl["ext"] - gc_k)
gap_one = (2.0 * target(P, N_R5[-1], False) - target(P, N_R5[-2], False)) - tcl["ext"]   # coupling in one route only
B("coupling in one route only", "r5_gap_coupled_minus_clean", gap_one)
B("alpha read as 1.0", "r5_phi_at_alpha_max", phi_css(P, 1.0, 100, equilibrium=False, coupled=True))
B("K read as 5.27 (a decade low)", "v7_closed_form_worst_dev", worst_dev(check_rows(Kb, tcl["ext"], tc["ext"]), "closed"))
NP3 = (50, 100, 200)
ord_base = {}
ord_def = {}


def order3(coupled, c=0.0):
    """Observed order of the target on n = 50, 100, 200 (bracket [1, 10], the coarse levels need the room);
    ``c`` is the coefficient of a feed velocity error ``c sqrt(dx)``."""
    known = dict(zip(N_R5, R5["coupled" if coupled else "clean"]["values"]))      # undefected roots already found in R5
    v = [known[n] if c == 0.0 and n in known else
         target(P, n, coupled, lo=1.0, hi=10.0, n_scan=6, wdefect=c * math.sqrt(1.0 / n)) for n in NP3]
    d = np.diff(v)
    return math.log(abs(d[0] / d[1])) / math.log(2.0)


for name, coupled in (("coupled", True), ("clean", False)):
    ord_base[name] = order3(coupled)
    ord_def[name] = order3(coupled, c=-1.0)
B("feed velocity error -1.0 sqrt(dx) in the finite-rate ladder", "r5_order_coupled", ord_def["coupled"])
B("feed velocity error -1.0 sqrt(dx) in the finite-rate ladder", "r5_order_clean", ord_def["clean"])
md(f"""**Break rows on shortened ladders, against the undefected value on the same ladder.** Extrapolated targets on n = {NP[0]}, {NP[1]} (coupled, clean): undefected {base_c[0]:.4f}, {base_cl[0]:.4f}; with k read as half of Table 11.5 {k_c[0]:.4f}, {k_cl[0]:.4f}; with the purge velocity halved (coupled) {base_c[0] + SHIFT_PF:.4f}. Observed orders on n = {NP3[0]}, {NP3[1]}, {NP3[2]} (coupled, clean): undefected {ord_base['coupled']:.3f}, {ord_base['clean']:.3f}; with a feed velocity error of -1.0 sqrt(dx) {ord_def['coupled']:.3f}, {ord_def['clean']:.3f}.""")

# %% [markdown]
# ### The break table
#
# For every claim, the defect (named by the row) that makes its own check fail; `claims.report()` below raises for any claim without one, and for a declared row that recorded nothing.

# %% [markdown]
# ## What pymrm adds
#
# The answer to "where is the boundary" is a closed form (G5), and a closed form is all that equilibrium theory needs. What pymrm contributes is the cycle that closed form idealises: the bed operators (`construct_convflux_upwind` with a face velocity field, `construct_grad` and `construct_div` for dispersion, Danckwerts and outflow conditions written as dictionaries and described with `describe_bc`, product and exhaust values as face values from `compute_boundary_values`), the `(n, 2)` gas and adsorbed layout with a linear driving force, and the checks (`find_roots` for the drift root and the finite-rate target, `observed_orders` for the ladders). The model is linear, so no Newton iteration and no numerical Jacobian are used; the cyclic steady state is one GMRES solve per condition instead of hundreds of start-up cycles. What the page can say only because the cycle is solved: that the boundary is a root of the discrete cycle at the derived place (and exactly 1 when the pressure steps are frozen), that 10 % more or less purge decides cleaning or filling, what Skarstrom's equality leaves in the product, what the finite rates and the second bed add (the finite-rate target and its gap to the equilibrium boundary), and that dispersion leaves the root unchanged only under the two hypotheses stated at R3. Where the page falls short: near gamma_c the cyclic steady state of the finite-volume equilibrium bed approaches its closed form slowly, so only the verdicts are claimed there; a scheme of higher order would be needed to test G9 more sharply. The equilibrium theory, its closed forms and the rule it tests are not pymrm's, and a scipy time march of the same bed would give the same numbers.

# %% [markdown]
# ## Reuse
#
# - Change `P` (isotherm constant, voidage, pressures, step times, k, Pe) to size the purge of another linear, trace-component PSA bed: `cf.gcrit_vol` gives the equilibrium boundary and `target` the finite-rate purge for a chosen product purity (`TARGET` in `studies.py`).
# - A non-linear isotherm or a bulk (non-trace) component needs `newton` and `NumJac` on the same layout; the operators and the cycle bookkeeping carry over.
# - Other regenerations of the same bed (thermal swing, vacuum swing, a four-bed cycle) are separate pages. Related pages: `J1.9` (equilibrium theory of multicomponent chromatography by characteristics), `J1.10` (the two-phase column with the same operators) and `J1.5` (the linear-driving-force constant behind k).

# %%
claims.report();   # the semicolon keeps the notebook from echoing the payload

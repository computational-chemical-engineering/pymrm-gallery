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
# title: "Burdyny and Smith (2019): why the CO2 at a gas-fed cathode falls with the current"
# description: "In this model of a thin gas-fed cathode that reduces CO2, the CO2 concentration falls with the current mainly because the liquid beside the gas turns into a carbonate solution, which dissolves less CO2: in 0.1 M KHCO3 at 200 mA/cm² only 0.4 of 15.3 mM is lost inside the catalyst layer, and the activity of the CO2 falls by 2 % (liquid at the gas side assumed in equilibrium with CO2 at 1 atm). In KOH up to 19 % of the fall is lost inside the layer (34 % with 0.465 D). In a thicker, liquid-filled layer the salt shortens the depth over which CO2 can feed the reaction."
# categories: [sec:J, struct:S3, tier:T2, data:tier4]
# date: 2026-12-29
# ---
#
# # Burdyny and Smith (2019): why the CO2 at a gas-fed cathode falls with the current
#
# **Catalog ID:** `J3.23` · **Structures:** `S3` · **Tier:** T2
#
# **In this model of a thin gas-fed cathode that reduces CO2, the CO2 concentration at the catalyst falls with the current mainly because the liquid
# there turns into a carbonate solution, which dissolves less CO2, and hardly because diffusion into the catalyst layer runs short.** Burdyny and Smith
# (2019) draw this fall, as a model curve and not a measurement, for a catalyst layer of 100 nm (a thin porous coating with liquid in its pores, CO2 gas
# on one side, still liquid on the other) behind 200 µm of still liquid: in 0.1 M KHCO3 from 32 mM without current to 18 mM at 200 mA/cm². With
# constants from other papers this page finds a fall of 15.3 mM (12.3 mM with migration of the ions), of which only 0.4 mM is lost inside the catalyst layer. The
# liquid that touches the gas is assumed to be in equilibrium with it, CO2 at 1 atm, so the salt lowers the concentration of the CO2 there but not its activity (the
# measure that drives diffusion), and in so thin a layer, up to 200 mA/cm², the activity stays close to that of the gas. Whether the lower concentration slows the reaction depends on kinetics
# that this model does not have; in a thicker, liquid-filled catalyst layer the salt does shorten the distance over which CO2 can feed the reaction.
#
# The page solves their four diffusion-reaction equations, lets the solubility of CO2 follow the ions beside the gas, and asks whether the fall of the
# CO2 in their Fig. 3c means that the catalyst runs short of it.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.02.5"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.23-burdyny-smith-gas-fed-cathode-co2"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_coefficient_matrix, newton and
# checks.observed_orders, checks.find_roots; here checks.check_jacobian.
import contextlib
import io
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from `v`."""
    display(Markdown(re.sub(r"<<([^<>:]+):([^<>]*)>>", lambda m: format(v[m.group(1)], m.group(2)), text)))


def up(x, digits=1):
    """`x` rounded away from zero at `digits` decimals, for "at most" and "within"."""
    return np.ceil(x * 10**digits) / 10**digits


# %% [markdown]
# ## Background
#
# An electrolyser can turn CO2 into CO, with hydroxide as by-product: CO2 + H2O + 2 e⁻ → CO + 2 OH⁻. The CO2 has
# to dissolve before it reacts. In an **H-cell** (a stirred glass cell with the electrode under water) it comes
# from the bulk of the liquid, through some 50 µm of still liquid. A **gas-fed cathode** has CO2 gas on its back.
# The gas touches the **catalyst layer**, a thin porous coating with liquid in its pores, and dissolves there, so the
# CO2 diffuses over some 50 nm. On the other side of the catalyst layer lies the **liquid layer**: still liquid
# through which the ions exchange with the bulk electrolyte.
#
# Burdyny and Smith compare the two with "Simplified predictions" (caption of Fig. 3, p. 1446) from a
# one-dimensional model. They conclude that a gas-fed cathode sustains far higher currents because the path of the
# CO2 is short (p. 1446), and that the pH at the catalyst is high at such currents in every common electrolyte
# (p. 1447). From the CO2 curves of Fig. 3c they conclude that CO2 left over around the catalyst "provides the
# capacity for even higher current densities" and that "the reaction will not be hindered by a deficit of CO2,
# even at higher local pH conditions" (p. 1448). This page contradicts none of this.
#
# Yet the drawn CO2 falls by almost half up to 200 mA/cm². The article does not comment on this fall, but the supplement holds the ingredients: the
# solubility depends on the salt content by Sechenov's equation (ESI, PDF p. 2), and the thickness of the liquid layer changes the concentrations of
# HCO3⁻ and CO3²⁻ (PDF p. 4). The article names salting out, next to porosity, tortuosity and the equilibrium reactions, where it reports that the
# thickness of the catalyst layer and the KOH concentration changed the limiting current in the work of Dinh et al. (p. 1449; not read for this page),
# and it reports, again after Dinh et al., that at high current the reaction is confined to a relatively small portion of the catalyst layer (p. 1450). **Salting out** means that a gas dissolves
# less in water that holds more salt. The paper does not say whether its model uses the *local* ions, those beside the gas, in this equation; this page
# does.
#
# The page uses two measures of CO2. The **concentration** counts molecules per volume. The **activity** is the measure
# that drives diffusion and sets the equilibrium with the gas; here it is given as a share of the gas: 1 means
# "in equilibrium with the CO2 gas". For a dissolved gas the activity is the concentration times a coefficient that rises with the
# salt just as the solubility falls (textbook; for CO2 in Hoff 2003, pp. 64 and 65, Eqs. 4.73 to 4.78).

# %% [markdown]
# ## The published model
#
# Four species, CO2, HCO3⁻, CO3²⁻ and OH⁻, diffuse and react (ESI, PDF p. 4, Eqs. S7 to S10). In steady state:
#
# $$0 = D_{CO_2} c'' - k_{1f}\,c\,h + k_{1r}\,b + R_{CO_2}, \qquad
#   0 = D_{HCO_3} b'' + k_{1f}\,c\,h - k_{1r}\,b - k_{2f}\,b\,h + k_{2r}\,k,$$
# $$0 = D_{CO_3} k'' + k_{2f}\,b\,h - k_{2r}\,k, \qquad
#   0 = D_{OH} h'' - k_{1f}\,c\,h + k_{1r}\,b - k_{2f}\,b\,h + k_{2r}\,k + R_{OH},$$
#
# with $c, b, k, h$ the concentrations of CO2, HCO3⁻, CO3²⁻ and OH⁻ and $x$ the distance from the gas. In the
# catalyst layer, $0 \le x \le L$, the current density $j$ takes up CO2 and makes OH⁻ evenly over the depth (Eqs. S11 and
# S12); in the liquid layer, $L < x \le L + \delta$, both source terms are zero. The current is prescribed: the model has no
# electrode kinetics. The equations of the carbonate reactions come from Gupta et al. (2006), as the supplement says; page
# `J3.22` solves them for the H-cell side, with a constant solubility.
#
# **Printed:** $L$ = 100 nm, porosity 60 %, 90 % of the current to CO with 2 electrons each (ESI, PDF p. 3), $\delta$ =
# 200 µm (Fig. 3c, d) and 50, 100, 200 µm (Fig. S1), the electrolytes 0.1 M KHCO3, 1 M KHCO3, 1 M KCl and 1 M KOH.
#
# **Not printed**, in the article or the supplement: all diffusion coefficients, the rate and equilibrium constants, the
# solubility in pure water, the salting-out coefficients, the condition at the gas side, and the temperature and CO2 pressure of
# this model.

# %% [markdown]
# ## Parameters and assumptions
#
# | constant | value | read in |
# |---|---|---|
# | $D$ of CO2, HCO3⁻, CO3²⁻, OH⁻ | 1.910, 1.185, 0.923, 5.293 × 10⁻⁹ m²/s | Weng et al. (2018), Table 1 |
# | $k_{1f}$ (CO2 + OH⁻) | 2.23 m³/(mol s) | Weng et al. (2018), Table 1, their $k_3$; the table lists 293.15 K as operating temperature, this page works at 25 °C |
# | $K_1 = k_{1f}/k_{1r}$, $K_2 = k_{2f}/k_{2r}$ | 4.44 × 10⁷, 4.66 × 10³ L/mol | Gupta et al. (2006), Eqs. 3b and 4 |
# | $k_{2f}$ (HCO3⁻ + OH⁻) | 10⁸ L/(mol s) | Gupta et al. (2006), Table 1, "(assumed)" |
# | CO2 in pure water, 25 °C, 101.3 kPa | 34.2 mM | Gupta et al. (2006), Table 4 |
# | salting-out coefficients $h_i$ of K⁺, Cl⁻, HCO3⁻, CO3²⁻, OH⁻, CO2 | 0.0922, 0.0318, 0.0967, 0.1423, 0.0839, −0.0172 L/mol | Weisenberger and Schumpe (1996), Table 1 (p. 299), at 25 °C |
#
# **CHOSEN by the page:**
#
# - The solubility follows the ions at the gas side (Sechenov's equation, base 10): $c_{sat} = c_{gas}\,10^{-S}$,
#   $S = \sum_i (h_i + h_{CO_2})\,c_i$. At $x = 0$ the CO2 equals $c_{sat}$ and no ion passes.
# - The page uses one OH⁻ per electron over the layer, $R_{OH} = j/(F L)$ and $R_{CO_2} = -0.45\,j/(F L)$; with the porosity in
#   the numerator as printed (S11, S12) the layer would make 0.6 of that. The CO2 over its start at 200 µm and 200 mA/cm² is printed below for both; the drawn value lies nearer to the full source.
# - 25 °C and 1 atm of CO2. The bulk of KHCO3 and KCl is saturated with CO2, that of KOH holds none. In the solubility of the bulk
#   the salt counts with its nominal ions.
# - The diffusion coefficients of the free liquid also hold in the catalyst layer, as in the supplement, which writes one $D$ per species. As a
#   variation they are multiplied by porosity$^{1.5}$ = 0.465 in the layer.
# - Reported values are means over the catalyst layer.
#
# **Two versions of the ions.** The printed equations hold no charge balance: with them 0.1 M KHCO3 turns into a solution of 2.1 M
# carbonate and 0.1 M potassium, which is not electrically neutral. They are used here for the comparison with the figures (K⁺ and Cl⁻ stay at their bulk
# values; that K⁺ also keeps its bulk value in the solubility is a choice of this page, and the agreement with the figures depends on it, see R2). Every number meant for a designer comes from the version **with migration** (the electric field pulls K⁺ in
# and balances the charge): the flux of an ion with charge number $z_i$ gets the term $-D_i z_i c_i \varphi'$, and K⁺ and Cl⁻ do not move,
# so that $\varphi' = -K'/K$ and $K = [q + (q^2 + 4 K_b Cl_b)^{1/2}]/2$ with $q = b + 2k + h$. No unknown is added.

# %%
P0, C0 = M.Case(migration=False), M.Case()     # the paper's equations; the version with migration
print(f"test condition: {C0.conc / 1e3:g} M {C0.salt}, liquid layer {C0.delta * 1e6:g} um, catalyst layer {C0.layer * 1e9:g} nm, 200 mA/cm2")
print(f"factor on D in the layer (variation): {M.EPS ** 1.5:.3f}")
print("salting-out coefficients, L/mol (Weisenberger and Schumpe 1996, Table 1):", M.SALTING)
for name in M.ELECTROLYTES:
    b = M.bulk_state(M.electrolyte(name))
    print(f"bulk {name:11s}: CO2 {b['c'][0]:7.3f} mM, HCO3- {b['c'][1]:8.3f}, CO3-- {b['c'][2]:7.4f}, pH {11 + np.log10(b['c'][3]):.2f}")

# %% [markdown]
# ## The data
#
# Figs. 3 and S1 are the **authors' model curves, not measurements**; they were digitised for this page (tier 4) from the images in the
# article and the supplement, to 0.1 mM and 0.03 pH. Used: the CO2 and the pH for liquid layers of 50 and 100 µm (Fig. S1a to d) and
# 200 µm (Fig. 3c, d). Fig. S1e and f carry the same layer thicknesses as Fig. 3c and d but show other curves; both captions say 200 µm. Fig. S1e
# (the CO2) is used in R1 and R2 beside Fig. 3c, never in its place in the other results.
# Figs. 3a and b show the H-cell: the case of page `J3.22`. The start of the 1 M KHCO3 curve in Fig. S1a, up to 30 mA/cm², lies hidden
# behind the KOH curve. No measured CO2 is compared anywhere on this page.

# %%
DATA = {"3": load_data("burdyny-2019-fig3.csv", page=PAGE), "S1": load_data("burdyny-2019-figS1.csv", page=PAGE),
        "check": load_data("check_values.csv", page=PAGE)}
for f in ("burdyny-2019-fig3.csv", "burdyny-2019-figS1.csv", "check_values.csv"):
    print(cite_data(load_meta(f, page=PAGE)))

# %% [markdown]
# ## PyMRM implementation
#
# `Layer` in `model.py` holds the unknowns as `(n, 4)`, position first and species last.
#
# - **`construct_grad`** takes the two boundary conditions. At the gas side the CO2 is a value that changes with the state, so
#   it enters through `shapes_d`: the operators are assembled once and $c_{sat}$ of the first cell multiplies a constant matrix.
# - **`construct_div`** (Cartesian) and **`construct_coefficient_matrix`** give the balances and the exact Jacobian, the migration terms and
#   the slope of $c_{sat}$ included. Where $D$ jumps, the face value is that of two half cells in series.
# - **`newton`** solves with the ions bounded at zero, by continuation in the current; a failed step is halved and counted.
#
# The mesh has 12 even cells in the catalyst layer and 120 cells in the liquid that grow away from the gas. The mesh for the depth in R4 has
# 60 cells in the catalyst layer.

# %%
_rng = np.random.default_rng(0)
for word, case in (("with migration", C0), ("paper's equations", P0), ("CO2 by activity", replace(C0, activity=True))):
    _l = M.Layer(replace(case, n_cat=4, n_liq=12))
    _j = check_jacobian(lambda u: _l.residual(u, 100.0), _rng.uniform(0.3, 1.5, _l.shape))
    print(f"Jacobian against central differences, {word}: ok {_j['ok']}")
    assert _j["ok"]

# %%
_t = time.time()
CHECKED = {n: M.check_row(n) for n in DATA["check"].name}
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(CHECKED, page=PAGE)
B = {}
for name in M.STUDIES:
    if name == "scores":
        RIVAL, RIVAL_RMS, RIVAL_E = M.refit_constant_solubility(DATA)
        RIVAL_S1E = M.refit_constant_solubility(DATA, panels=M.PANELS_S1E)[0]       # refitted again with Fig. S1e in place of Fig. 3c
    options = {"depth": lambda: {"rows": M.DEPTH_ROWS}, "scores": lambda: {"rival": RIVAL_RMS, "rival_s1e": RIVAL_S1E}, "offset": lambda: {"rival_case": RIVAL}}.get(name, dict)()
    B.update(M.run((name,), DATA, **options))
    TIMES[name] = time.time() - _t
    _t = time.time()
GUPTA = M.run(("test",), DATA, {"k1f": 5.93})
BASE_SOLVES = dict(M.HALVED)
print(f"{len(CHECK)} of {len(DATA['check'])} check values reproduced, each within its rtol")
print(f"steps in the current that had to be halved in all sweeps so far: {BASE_SOLVES['halved']}")
assert BASE_SOLVES["halved"] == 0, "stop rule"
_src = [M.state(c)["co2"] / M.state(c, 0.0)["co2"] for c in (P0, replace(P0, source=M.EPS))]
print(f"CO2 over its start at 200 mA/cm2, 200 um, printed equations: {_src[0]:.2f} with the source of this page, {_src[1]:.2f} with the porosity in the numerator; drawn {B['drawn_200'] / B['drawn_zero']:.2f}")
say("The check values come from another script and another method (see Validation). They are evaluated on the finest mesh, 64 + 480 cells; "
    "all results, tables and figures below use 12 + 120, where the grid error of OH⁻ is <<a:.1e>> of its value (<<b:.1e>> with migration), "
    "more than the tolerance of its two check rows.", a=B["oh_grid_p"], b=B["oh_grid_m"])

# %% [markdown]
# ## Results

# %%
J_FINE = tuple(float(x) for x in (0, 1, 2, 5, 10, 20, 30, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220))
fig, ax = plt.subplots(2, 1, figsize=(7.2, 6.6), sharex=True, height_ratios=[2, 1])
_s = M.sweep(P0, J_FINE)
_sat, _co2 = (np.array([s[k] for s in _s]) for k in ("sat", "co2"))
_held = [s["co2"] for s in M.sweep(replace(P0, solubility="bulk"), J_FINE)]
_j, _c = M.curve(DATA, 200, "0.1 M KHCO3")
ax[0].fill_between(J_FINE, _sat, _held[0], color="tab:blue", alpha=0.15, label="lost solubility (salt beside the gas)")
ax[0].fill_between(J_FINE, _co2, _sat, color="tab:red", alpha=0.9, label="lost inside the catalyst layer")
ax[0].plot(J_FINE, _held, "--", color="tab:gray", label="model, solubility held at its bulk value")
ax[0].plot(J_FINE, _co2, color="tab:blue", label="model, solubility follows the local ions")
ax[0].plot(_j, _c, "o", ms=4, mfc="none", color="k", label="drawn curve of Fig. 3c (DIGITISED, a model)")
ax[0].set(ylabel="CO2 in the catalyst layer (mM)", ylim=(0, 36), title="0.1 M KHCO3, 200 µm of still liquid: the concentration falls ...")
ax[0].legend(fontsize=8, loc="lower left")
ax[1].plot(J_FINE, [100 * s["activity"] for s in _s], color="tab:blue")
ax[1].set(ylim=(0, 105), xlabel="current density (mA/cm²)", ylabel="activity of CO2\n(% of the gas)", title="... the activity hardly does")
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R1. What the drawn curves show by themselves

# %%
say("**The 1 M KHCO3 curve rises first.** In all three panels the drawn CO2 starts near <<s:.1f>> mM and climbs to <<a:.2f>>, <<b:.2f>> and "
    "<<c:.2f>> mM (50, 100, 200 µm; reading error 0.1 mM) before it falls. The tops lie at 130, 65 and 30 mA/cm² at the digitised points, a current times "
    "liquid thickness of <<lo:.0f>> to <<hi:.0f>> (mA/cm²) µm. (At 50 µm the start is hidden; it is taken from the other two panels, which start within <<w:.2f>> mM of each other.) Consumption and diffusion cannot lift the CO2 above its value at zero current when the CO2 at the gas side is fixed. A solubility "
    "that follows the local ions can.",
    s=B["rise_start"], a=B["rise"][50][1], b=B["rise"][100][1], c=B["rise"][200][1], lo=B["rise_place_min"], hi=B["rise_place_max"], w=abs(B["rise"][100][0] - B["rise"][200][0]))
say("**The other curves of Figs. S1a, S1c and 3c scale with the liquid layer.** For 0.1 M KHCO3 and 1 M KCl the drawn CO2 is close to one exponential, "
    "$c = c(0)\\,e^{-j\\delta/\\Lambda}$. From the points at 100 mA/cm² and more:\n\n"
    "| $\\Lambda$, 10⁴ (mA/cm²) µm | 50 µm | 100 µm | 200 µm |\n|---|---|---|---|\n"
    + "\n".join(f"| {n} | " + " | ".join(f"{B['lam'][n, d] / 1e4:.2f}" for d in M.LAYERS) + " |" for n in ("0.1 M KHCO3", "1 M KCl"))
    + "\n\nThe largest is <<r:.2f>> times the smallest. Fig. S1e, also labelled 200 µm, does not fit this: its constants are <<e1:.2f>> and <<e2:.2f>> × 10⁴ (0.1 M KHCO3, 1 M KCl), "
    "and over all eight curves the largest is <<ra:.1f>> times the smallest. Both captions say 200 µm. Read as 500 µm of liquid, Fig. S1e would join the others (<<f1:.2f>> and <<f2:.2f>> × 10⁴), but the supplement prints 200 µm and this page keeps that, "
    "so the scaling is shown for Figs. S1a, S1c and 3c only (see R2). A loss inside the catalyst layer, 100 nm in every panel, would depend much less on the thickness of the liquid, only through the pH.",
    r=B["lam_ratio"], e1=B["lam_s1e_khco3"] / 1e4, e2=B["lam_s1e_kcl"] / 1e4, f1=2.5 * B["lam_s1e_khco3"] / 1e4, f2=2.5 * B["lam_s1e_kcl"] / 1e4, ra=B["lam_ratio_all"])

# %%
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for d, col in zip(M.LAYERS, ("tab:green", "tab:orange", "tab:purple")):
    _j, _c = M.curve(DATA, d, "1 M KHCO3")
    ax.plot(_j, _c, "o-", ms=4, lw=1, color=col, label=f"{d} µm of still liquid")
    ax.plot(B["rise"][d][2], B["rise"][d][1], "v", ms=10, color=col)
ax.axhline(B["rise_start"], ls=":", color="k")
ax.annotate("value at zero current", (222, B["rise_start"]), ha="right", va="bottom", fontsize=8)
ax.set(xlabel="current density (mA/cm²)", ylabel="CO2 (mM)", title="1 M KHCO3 as drawn (Figs. S1a, S1c, 3c, DIGITISED): the CO2 first rises (triangles: tops)")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R2. How the fall splits

# %%
say("At the test condition (0.1 M KHCO3, 200 µm, 200 mA/cm²) the printed equations take the CO2 from <<z:.1f>> to <<c:.1f>> mM, against <<dz:.1f>> and "
    "<<dc:.1f>> mM in the figure. Of this fall of <<f:.1f>> mM, <<s:.1f>> is lost solubility and <<d:.1f>> is lost inside the catalyst layer. The activity falls by "
    "<<l:.1f>> %. **So in this model, with the printed layer of 100 nm, the fall is not the approach to a limiting current.** With migration the CO2 ends at <<cm:.1f>> mM, <<dm:.1f>> mM is lost inside the layer and the activity falls by <<lm:.1f>> %. "
    "That the paper's constants are the ones chosen here cannot be concluded from the close agreement. The paper prints no diffusion coefficient, rate or equilibrium constant, solubility, salting-out "
    "coefficient or condition at the gas side, and the drawn curves are digitised model curves. K⁺ shows how much depends on such a choice: with K⁺ from the charge balance in the solubility sum only, "
    "the CO2 would be <<k:.1f>> mM and not <<c:.1f>> mM, so the closeness to the drawn <<dc:.1f>> mM does not support the constants.",
    z=B["zero_p"], c=B["co2_p"], dz=B["drawn_zero"], dc=B["drawn_200"], f=B["fall_p"], s=B["fall_sat_p"], d=B["drop_p"], l=100 * B["loss_p"],
    cm=B["co2_m"], dm=B["drop_m"], lm=100 * B["loss_m"], k=B["co2_klocal"])
say("**The cause removed.** With the solubility held at its bulk value the fall is <<h:.2f>> mM. With the reaction of CO2 and OH⁻ switched off it is <<o:.1f>> mM and "
    "the pH <<po:.1f>> instead of <<p:.1f>>: the carbonate takes away most of the solubility, not the hydroxide itself. Making it costs CO2: "
    "<<u:.0f>> mA/cm² worth of CO2 (two electrons each) dissolves for the 180 that is reduced. The paper points out this loss of CO2 to carbonate (p. 1450).",
    h=B["held_fall_p"], o=B["off_fall_p"], po=B["off_pH_p"], p=B["pH_p"], u=B["uptake_p"])
say("**How far the verdict is from turning.** At the test condition lost solubility would take only half of the fall if all salting-out coefficients were multiplied by <<a:.3f>> "
    "(<<b:.3f>> with migration). With migration the same happens if the catalyst layer is <<L:.1f>> µm thick instead of 0.1 µm. "
    "For the activity the limit lies at a far thinner layer: 10 % is lost at <<t:.2f>> µm, and <<q:.0f>> % at <<L:.1f>> µm.",
    a=B["flip_salting_p"], b=B["flip_salting_m"], L=B["flip_layer_m"], t=B["ten_m"], q=B["flip_loss_m"])

# %%
_T = B["survey"]
_rows = []
for n in M.ELECTROLYTES:
    for d in M.LAYERS:
        p, m = _T["p", n, d, 200.0], _T["m", n, d, 200.0]
        _rows.append(f"| {n} | {d} | {p[0]:.1f} | {p[1]:.1f} | {p[2]:.1f} | {100 * p[3]:.0f} | {100 - 100 * p[4]:.1f} | {m[0]:.1f} | {m[2]:.1f} | {100 * m[3]:.0f} | {100 - 100 * m[4]:.1f} |")
for _tag in ("p", "m", "p_pore", "m_pore"):          # where the smallest shares lie
    for _names in (M.WEAK, ("1 M KOH",)):
        _cell = min((k for k in _T if k[0] == _tag and k[1] in _names), key=lambda k: _T[k][3])
        assert _cell[2] == 50, _cell
say("**Every electrolyte and liquid layer, at 200 mA/cm².** *Share* is the part of the fall that lost solubility takes; *activity* is that of the CO2, in % of the gas.\n\n"
    "| | | printed equations | | | | | with migration | | | |\n|---|---|---|---|---|---|---|---|---|---|---|\n"
    "| electrolyte | liquid (µm) | CO2 at 0 (mM) | at the gas side | mean | share (%) | activity (%) | CO2 at 0 | mean | share (%) | activity (%) |\n" + "\n".join(_rows)
    + "\n\nKOH starts low because the liquid beside the gas already is a carbonate solution at zero current (p. 1450 describes the conversion of CO2 to carbonate in 1 M KOH). Over 50 to 200 mA/cm² and the three liquid layers the smallest shares are:\n\n"
    "| smallest share (%) | $D$ of the free liquid | with migration | 0.465 $D$ in the layer | with migration |\n|---|---|---|---|---|\n"
    "| KHCO3 and KCl | <<a:.1f>> | <<b:.1f>> | <<c:.1f>> | <<d:.1f>> |\n| KOH | <<e:.1f>> | <<f:.1f>> | <<g:.1f>> | <<h:.1f>> |\n\n"
    "All of them are for the thinnest liquid layer, 50 µm, where the liquid beside the gas gains the least salt.",
    a=100 * B["share_weak_p"], b=100 * B["share_weak_m"], c=100 * B["share_weak_p_pore"], d=100 * B["share_weak_m_pore"],
    e=100 * B["share_koh_p"], f=100 * B["share_koh_m"], g=100 * B["share_koh_p_pore"], h=100 * B["share_koh_m_pore"])

# %% [markdown]
# **Scores on the figures.** The model's CO2 over its value at zero current is compared with the drawn ratio at 20, 50, 100, 150 and 190 mA/cm² in the three panels; at 50 µm of 1 M KHCO3 the
# drawn start is taken from the other two panels. The rival explanation keeps the solubility constant and lets CO2 run down inside the layer. It gets the best chance: its layer thickness,
# its rate constant of CO2 with OH⁻, its source and its diffusion coefficients in the layer are refitted together to all four electrolytes.

# %%
_e_p, _e_m = M.ratio_errors(DATA, migration=False), M.ratio_errors(DATA)
_const = M.ratio_errors(DATA, migration=False, solubility="bulk")
say("| rms of CO2/CO2(0), <<n:d>> points | 0.1 M KHCO3 | 1 M KHCO3 | 1 M KCl | 1 M KOH | all |\n|---|---|---|---|---|---|\n"
    + "\n".join(f"| {w} | " + " | ".join(f"{M.rms(e, (n,)):.3f}" for n in M.ELECTROLYTES) + f" | {M.rms(e):.3f} |" for w, e in (
        ("local ions set the solubility, nothing fitted", _e_p), ("the same with migration", _e_m), ("constant solubility, nothing fitted", _const),
        ("constant solubility, four constants refitted", RIVAL_E)))
    + "\n\nThe refit wants a catalyst layer of <<L:.1f>> µm, not the printed 0.1 µm. Over all four electrolytes the unfitted model still scores better, but not by much (<<a:.3f>> against <<r:.3f>>; <<g:.3f>> at all <<m:d>> digitised points). "
    "For 0.1 M KHCO3 and 1 M KCl alone the unfitted model has <<t:.3f>>.",
    n=B["n_scored"], L=1e6 * RIVAL["layer"], a=B["score_all"], r=RIVAL_RMS, t=B["score_two"], g=B["score_full"], m=B["n_full"])
say("**The scores hide an offset.** Each curve is divided by its value at zero current. The coefficients of the table give <<s1:.1f>> and <<s2:.1f>> mM at zero current in 1 M KHCO3 and 1 M KCl, "
    "which agrees with the H-cell curves (Fig. 3a, R5), but the gas-fed curves start at <<d1:.1f>> and <<d2:.1f>> mM. In mM the model is off by <<a:.1f>> (0.1 M KHCO3), <<b:.1f>> (1 M KHCO3), "
    "<<c:.1f>> (1 M KCl) and <<d:.1f>> (1 M KOH), rms at the scored points. The cause is not established.",
    s1=B["start_k1_model"], s2=B["start_kcl_model"], d1=B["rise_start"], d2=B["start_kcl_drawn"], a=B["mm_k01"], b=B["mm_k1"], c=B["mm_kcl"], d=B["mm_koh"])
_koh = {d: M.curve(DATA, d, "1 M KOH")[1][0] for d in M.LAYERS}
say("**What speaks against a constant solubility.** (a) The decay constant of R1 of the refitted rival grows about <<g:.1f>> times from 50 to 200 µm of liquid (0.1 M KHCO3 and 1 M KCl; the smaller of the two factors), while the six drawn ones of Figs. S1a, S1c and 3c stay within a factor <<lr:.2f>> "
    "(with Fig. S1e for 200 µm the drawn constant falls <<d1:.1f>> to <<d2:.1f>> times from 50 to 200 µm, which the rival does not give either). "
    "(b) In 1 M KOH at zero current the drawn CO2 falls with the thickness of the liquid, <<a1:.1f>>, <<a2:.1f>> and <<a3:.1f>> mM behind 50, 100 and 200 µm. The model does the same (<<m1:.1f>>, <<m2:.1f>> and <<m3:.1f>> mM). "
    "With a constant solubility the CO2 goes the other way (<<r1:.1f>>, <<r2:.1f>> and <<r3:.1f>> mM), because a thicker liquid brings less OH⁻ to take up CO2. "
    "(c) The drawn CO2 in 1 M KHCO3 rises first (R1), which neither the model nor the rival gives. On the scores the refitted rival is better than the printed equations in 1 M KHCO3 (<<kr:.3f>> against <<kp:.3f>>), "
    "not better than the model with migration (<<km:.3f>>), and worse over all four electrolytes.",
    g=B["rival_growth"], lr=B["lam_ratio"], d1=B["s1e_drop_min"], d2=B["s1e_drop_max"], **{f"a{i}": _koh[d] for i, d in enumerate(M.LAYERS, 1)}, **{f"m{i}": B["koh_zero"][d] for i, d in enumerate(M.LAYERS, 1)},
    **{f"r{i}": B["koh_zero_rival"][d] for i, d in enumerate(M.LAYERS, 1)}, kr=M.rms(RIVAL_E, ("1 M KHCO3",)), kp=M.rms(_e_p, ("1 M KHCO3",)), km=M.rms(_e_m, ("1 M KHCO3",)))
say("**What the constants chosen here do not reproduce.** The supplement does not print the diffusion coefficients, rate constants or salting coefficients. With the constants chosen here the pH differs from the drawn curves by up to <<o:.1f>> in KCl, KOH "
    "and 0.1 M KHCO3 and by up to <<k:.1f>> near the step of the 1 M KHCO3 curve. The small rise of the CO2 in 1 M KHCO3 is missing (the model rises by <<r:.2f>> mM); the cause is not established. "
    "With the printed equations two single changes come closer than the <<sa:.3f>> of the table: the diffusion coefficients as printed in Table 2 of Gupta et al., where those of HCO3⁻ and CO3²⁻ stand the other way round than in Weng et al. (score <<g1:.3f>>), "
    "or a coefficient of 0.21 L/mol for HCO3⁻ (score <<g2:.3f>>, start <<g3:.1f>> mM). Neither shows what the authors used, and the activity stays at <<a1:.1f>> to <<a2:.1f>> % in both (with and without migration).\n\n"
    "Fig. S1e and f carry the same layer thicknesses as Fig. 3c and d but show other curves. Both captions say 200 µm, and this page cannot tell which of the two belongs to that thickness; the scores above use Fig. 3c. "
    "At 200 mA/cm² Fig. S1e gives <<se:.2f>> mM in 0.1 M KHCO3 where Fig. 3c gives <<dc:.1f>> mM. With Fig. S1e in place of Fig. 3c the model scores <<p1:.3f>> (<<p2:.3f>> with migration) and the rival, refitted for that set, <<p3:.3f>>. "
    "The order of the two stays, so the conclusion against the rival stands, but neither describes all three panels then. Fig. S1e alone scores <<x2:.3f>> with the printed equations at the printed 200 µm and <<x5:.3f>> if it is read as 500 µm; what thickness it was computed for is not known here.",
    o=up(B["ph_others"]), k=up(B["ph_k1"]), r=B["model_rise"], dc=B["drawn_200"], se=B["s1e_drawn_200"], sa=B["score_all"], g1=B["gupta_d_score"], g2=B["h21_score"], g3=B["h21_start"],
    a1=B["alt_act_min"], a2=B["alt_act_max"], p1=B["s1e_score_p"], p2=B["s1e_score_m"], p3=B["s1e_score_rival"], x2=B["s1e_alone_200"], x5=B["s1e_alone_500"])

# %% [markdown]
# ### R3. A rule for the CO2 beside the gas
#
# When all OH⁻ leaves as carbonate, the carbonate beside the gas grows in proportion to current times liquid thickness, and the solubility falls exponentially with it:
#
# $$c_{sat} = c_{sat}(0)\,e^{-j\delta/\Lambda}, \qquad \Lambda = \frac{2 F D_{CO_3}}{\ln 10\,(h_{CO_3} + h_{CO_2})}, \qquad
#   \Lambda_{migration} = \frac{6 F D_{CO_3}}{\ln 10\,(h_{CO_3} + 2 h_K + 3 h_{CO_2})}.$$
#
# With migration each carbonate brings two K⁺ along, which salt out as well, but the field also carries the carbonate away three times as fast.
# The small loss inside the layer follows from the balances: $c_{sat} - \bar c = (L/D_{CO_2})(N/3 + N_c/2)$, with $N$ the CO2 reduced and $N_c$ the CO2 passed on as carbonate.

# %%
say("$\\Lambda$ is <<a:.2f>> × 10⁴ (mA/cm²) µm for the printed equations and <<b:.2f>> × 10⁴ with migration. From 25 to 200 mA/cm² and 50 to 200 µm the rule differs from the solver by at most:\n\n"
    "| | 0.1 and 1 M KHCO3 | 1 M KCl |\n|---|---|---|\n| printed equations | <<c:.1f>> % | <<d:.1f>> % |\n| with migration | <<e:.1f>> % | <<f:.1f>> % |\n\n"
    "It does not hold in KOH. At the test condition the two closed forms together, with half a CO2 passed on per OH⁻, give a fall of <<g:.1f>> mM; the solver gives <<h:.1f>>.",
    a=B["lambda_p"] / 1e4, b=B["lambda_m"] / 1e4, c=up(B["rule_khco3_p"]), d=up(B["rule_kcl_p"]), e=up(B["rule_khco3_m"]), f=up(B["rule_kcl_m"]), g=B["closed_fall"], h=B["fall_p"])

# %% [markdown]
# ### R4. Activity, and what the salt does cost

# %%
say("**Concentration and activity answer differently.** One change at a time at the test condition:\n\n"
    "| change | CO2 (mM) | activity (% of the gas) | with migration: CO2 | activity |\n|---|---|---|---|---|\n"
    "| half the liquid layer | +<<a:.2f>> | +<<b:.1f>> | +<<c:.2f>> | +<<d:.1f>> |\n| half the catalyst layer | +<<e:.2f>> | +<<f:.1f>> | +<<g:.2f>> | +<<h:.1f>> |\n\n"
    "Measured by concentration the liquid layer matters most; measured by activity the catalyst layer does, and both gains are about one per cent or less. Over all the cases of the table in R2, 50 to 200 mA/cm² and both versions, the activity falls by at most "
    "<<w:.1f>> % in KHCO3 and KCl and <<k:.1f>> % in KOH (<<wp:.1f>> and <<kp:.1f>> % with 0.465 $D$ in the layer). With $k_{1f}$ of Gupta et al. (5.93 m³/(mol s)) the loss in KOH reaches up to <<kg:.1f>> %, more than the <<k:.1f>> % above.",
    a=B["gain_liquid_p"], b=B["gain_act_liquid_p"], c=B["gain_liquid_m"], d=B["gain_act_liquid_m"], e=B["gain_layer_p"], f=B["gain_act_layer_p"], g=B["gain_layer_m"], h=B["gain_act_layer_m"],
    w=up(B["loss_weak"]), k=up(B["loss_koh"]), wp=up(max(B["loss_weak_p_pore"], B["loss_weak_m_pore"])), kp=up(max(B["loss_koh_p_pore"], B["loss_koh_m_pore"])), kg=up(B["loss_koh_gupta"]))
say("The paper's equations let CO2 diffuse and react by its concentration. Doing both by activity changes the test case from <<a:.1f>> to <<b:.1f>> mM (<<c:.1f>> to <<d:.1f>> with migration). The loss of activity goes from <<e:.1f>> to <<f:.1f>> % (<<g:.1f>> to <<h:.1f>> % with migration).",
    a=B["co2_p"], b=B["act_co2_p"], c=B["co2_m"], d=B["act_co2_m"], e=100 * B["loss_p"], f=100 * B["act_loss_p"], g=100 * B["loss_m"], h=100 * B["act_loss_m"])
_D = B["depths"]
say("**The cost is depth.** A flux of CO2 needs dissolved CO2 to carry it, and salt leaves less. In a catalyst layer thicker than 100 nm, still filled with liquid and with the reaction spread evenly, the CO2 runs out at some depth. "
    "The table gives the layer thickness, in µm, at which the CO2 at the far end is down to 2 % of that at the gas side (CHOSEN), at 200 mA/cm².\n\n"
    "| | with migration: local ions | solubility of the bulk | printed equations: local ions | solubility of the bulk |\n|---|---|---|---|---|\n"
    + "\n".join(f"| {n}, {d} µm{', 0.465 D in the layer' if q < 1 else ''} | " + " | ".join(f"{x:.2f}" for t in "mp" for x in _D[t, n, d, q]) + " |"
                for _, n, d, q in [k for k in _D if k[0] == "p"])
    + "\n\nThe salt leaves <<lo:.0f>> to <<hi:.0f>> % of the depth in these twelve pairs. By a second criterion, 10 % loss of the mean activity, the layer at the test condition is <<a:.2f>> µm with the local ions and <<b:.2f>> µm with the solubility of the bulk (migration; "
    "<<c:.2f>> and <<d:.2f>> with the printed equations). A layer of 100 nm is far thinner than any of these.",
    lo=np.floor(100 * B["depth_ratio_min"]), hi=np.ceil(100 * B["depth_ratio_max"]), a=B["ten_m"], b=B["ten_held_m"], c=B["ten_p"], d=B["ten_held_p"])

# %%
_S = B["depth_sens"]
_lab = {"salting x 0.5": "all salting-out coefficients × 0.5", "salting x 1.5": "all salting-out coefficients × 1.5",
        "second set": "trial set (HCO3⁻, CO3²⁻, CO2: Hoff 2003, p. 204; K⁺, OH⁻, Cl⁻: values not read)", "all D x 0.75": "all diffusion coefficients × 0.75",
        "100 mA/cm2": "100 mA/cm² instead of 200"}
say("**How firm the depth is.** With migration at the test condition, in µm; the variations are CHOSEN, not found in the paper. *Share* is the depth with the local ions over that with the solubility of the bulk.\n\n"
    "| variation | local ions | solubility of the bulk | share (%) |\n|---|---|---|---|\n"
    + f"| none | {B['depth_m']:.1f} | {B['depth_held_m']:.1f} | {100 * B['depth_m'] / B['depth_held_m']:.0f} |\n"
    + "\n".join(f"| {_lab[k]} | {a:.1f} | {b:.1f} | {100 * a / b:.0f} |" for k, (a, b) in _S.items())
    + "\n\nWith the diffusion coefficients of the layer reduced for its porosity (0.465 $D$) the depth is <<p:.1f>> µm.", p=B["depth_pore_m"])

# %%
_L = B["depth_m"] * 1e-6
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
for word, sol, col in (("local ions set the solubility", "local", "tab:blue"), ("solubility of the bulk", "bulk", "tab:gray")):
    _c = replace(C0, layer=_L, n_cat=60, solubility=sol)
    _x, _y = M.Layer(_c).profile(M.sweep(_c)[-1]["u"])
    _in = _x < 1.6 * _L
    ax[0].plot(_x[_in] * 1e6, _y[_in, 0], color=col, label=word)
    _grid = np.linspace(0.5, B["depth_held_m"], 14)
    _ends = [M.sweep(replace(_c, layer=float(g) * 1e-6))[-1] for g in _grid if sol == "bulk" or g < B["depth_m"]]
    ax[1].plot([g for g in _grid if sol == "bulk" or g < B["depth_m"]] + [B["depth_held_m"] if sol == "bulk" else B["depth_m"]],
               [100 * o["end"] / o["sat"] for o in _ends] + [2.0], color=col, label=word)
ax[0].axvspan(0, _L * 1e6, color="tab:orange", alpha=0.12, label="catalyst layer")
ax[0].set(xlabel="distance from the gas (µm)", ylabel="CO2 (mM)", ylim=(0, None), title=f"a layer of {_L * 1e6:.1f} µm")
ax[1].axhline(2, ls=":", color="k", label="criterion, 2 %")
for x in (B["depth_m"], B["depth_held_m"]):
    ax[1].plot(x, 2, "ko", ms=5)
ax[1].set(xlabel="thickness of the catalyst layer (µm)", ylabel="CO2 at the far end\n(% of the gas side)", ylim=(0, 100), title="how thick a layer CO2 can feed")
ax[0].legend(fontsize=8)
ax[1].legend(fontsize=8)
fig.suptitle("0.1 M KHCO3, 200 µm of still liquid, 200 mA/cm², with migration", fontsize=10)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R5. Migration and the salting-out coefficients

# %%
say("**Migration.** The printed equations give <<kp:.1f>> M carbonate beside the gas at the test condition with 0.1 M potassium. With migration K⁺ rises to <<k:.1f>> M and carbonate to <<c:.2f>> M; over the four electrolytes at 200 µm and 200 mA/cm² K⁺ is <<k1:.1f>> to <<k2:.1f>> M and "
    "carbonate <<c1:.2f>> to <<c2:.2f>> M. The CO2 moves by about 3 mM, the share of the lost solubility stays: <<s1:.1f>> % without and <<s2:.1f>> % with migration.",
    kp=B["co3_p"] / 1e3, k=B["k_m"] / 1e3, c=B["co3_m"] / 1e3, k1=B["k_low"] / 1e3, k2=B["k_high"] / 1e3, c1=B["co3_low"] / 1e3, c2=B["co3_high"] / 1e3, s1=100 * B["share_p"], s2=100 * B["share_m"])
_start = []
for n in M.WEAK:
    _f = DATA["3"][(DATA["3"].panel == "a") & (DATA["3"].quantity == "co2_mM") & (DATA["3"].electrolyte == n)]
    (_j0, _j1), (_c0, _c1) = _f.current_mA_cm2.to_numpy()[:2], _f.value.to_numpy()[:2]
    _start.append(_c0 - _j0 * (_c1 - _c0) / (_j1 - _j0))
say("**Salting-out coefficients and rate constant.** Test condition, with migration:\n\n| coefficients | CO2 (mM) | share of lost solubility (%) | loss of activity (%) |\n|---|---|---|---|\n"
    "| as in the table of parameters | <<a:.1f>> | <<b:.1f>> | <<c:.1f>> |\n| all times 0.5 | <<d:.1f>> | <<e:.1f>> | <<f:.1f>> |\n| all times 1.5 | <<g:.1f>> | <<h:.1f>> | <<i:.1f>> |\n"
    "| trial set (HCO3⁻, CO3²⁻, CO2: Hoff 2003, p. 204; K⁺, OH⁻, Cl⁻: values not read) | <<k:.1f>> | <<l:.1f>> | <<m:.1f>> |\n| as in the table of parameters, $k_{1f}$ = 5.93 m³/(mol s) of Gupta et al. | <<n:.1f>> | <<o:.1f>> | <<q:.1f>> |\n\n"
    "The trial set takes HCO3⁻ 0.073, CO3²⁻ 0.021 and CO2 −0.019 L/mol from Hoff (2003), who gives them after Browning and Weiland (1994), for a law in the ionic strength of each salt; its K⁺ 0.074, OH⁻ 0.066 and Cl⁻ 0.021 were not read in a source for this page, so it does not count as an independent source. "
    "The verdict holds for every row; the CO2 itself moves by several mM. The curves of Fig. 3a (H-cell), extended from their first two digitised points to zero current, start at <<r:.1f>>, <<s:.1f>> and <<t:.1f>> mM in 0.1 M KHCO3, 1 M KHCO3 and 1 M KCl. The coefficients of the table give <<u:.1f>>, <<v:.1f>> and <<w:.1f>>. "
    "Fig. 3c starts lower than Fig. 3a in the same electrolytes, at <<x1:.1f>> mM in 1 M KHCO3 and <<x2:.1f>> mM in 1 M KCl. Burdyny and Smith call the CO2 concentration and the pH at low current \"relatively similar for both configurations\" (p. 1445). The coefficients of the table therefore agree with the H-cell curves and not with the gas-fed ones, "
    "and neither tests the coefficient of CO3²⁻, which carries the result.",
    a=B["co2_m"], b=100 * B["share_m"], c=100 * B["loss_m"], d=B["half_co2_m"], e=100 * B["half_share_m"], f=B["half_loss_m"], g=B["more_co2_m"], h=100 * B["more_share_m"], i=B["more_loss_m"],
    k=B["hoff_co2"], l=100 * B["hoff_share"], m=B["hoff_loss"], n=GUPTA["co2_m"], o=100 * GUPTA["share_m"], q=100 * GUPTA["loss_m"],
    x1=B["rise_start"], x2=B["start_kcl_drawn"], **dict(zip("rst", _start)), **{k: M.bulk_state(M.electrolyte(n))["c"][0] for k, n in zip("uvw", M.WEAK)})

# %% [markdown]
# ## Validation

# %%
_lad = B["ladder"]
print("mean CO2 (mM) at the test condition on 8 + 60 cells times 1, 2, 4, 8; second route; orders")
for t, w in (("p", "printed equations"), ("m", "with migration")):
    v, o, ref, e = _lad[t]
    print(f"  {w:18s} " + " ".join(f"{x:.6f}" for x in v) + f" | {ref:.6f} | from the ladder " + " ".join(f"{x:.2f}" for x in o)
          + " | against the second route " + " ".join(f"{x:.2f}" for x in e))
say("**Second route.** `bvp_route` solves the same physics with SciPy's collocation solver and other unknowns: the reaction of HCO3⁻ with OH⁻ at equilibrium and the fluxes of charge and carbon from the balances. The value extrapolated from the ladder agrees with it within "
    "$2\\times10^{-5}$ relative (here <<g:.1e>>). It shares with the finite volumes the constants, the bulk state and the assumptions of the model: Sechenov's equation, local ions, reaction by concentration, an even reaction. It also checks the depth: at the layer thickness found for the reuse case (Reuse) it gives <<re:.2f>> % of the CO2 of the gas side at the far end, against the 2 % asked.\n\n"
    "**Orders.** From three successive meshes of the ladder the orders are <<a:.2f>> to <<b:.2f>>; the range 1.8 to 2.3 belongs to this definition. Against the second route they are <<c:.2f>> to <<d:.2f>>; the outer values are on the finest pair of meshes, where the errors are only <<e:.0e>> and <<f:.0e>> mM.\n\n"
    "**Check table.** All <<n:d>> rows agree within their tolerance (here at worst <<w:.2f>> of it). They come from another collocation script, written before this page, that shares no code with it. The rows named `lambda_`, `bulk_` and `drop_closed` are closed forms and guard the transcription only.\n\n"
    "**Balance.** The negative charge that leaves into the bulk equals that of the OH⁻ made, to below $10^{-8}$ (here <<z:.1e>>). It is an identity of the scheme and tests the coding of the source.",
    re=100 * B["reuse_end"], g=B["route_gap"], a=B["order_min"], b=B["order_max"], c=B["exact_min"], d=B["exact_max"], e=abs(_lad["p"][0][3] - _lad["p"][2]), f=abs(_lad["m"][0][3] - _lad["m"][2]), n=B["check_count"], w=B["check_worst"], z=B["balance"])
_fine = M.Layer(replace(C0, n_cat=64, n_liq=480))
_u = M.sweep(replace(C0, n_cat=64, n_liq=480))[-1]
_again = _fine.describe(_fine.solve(_u["u"], 200.0, tol=1e-12)[0], 200.0)["co2"]
_noise, _step = abs(_again / _u["co2"] - 1), abs(_lad["m"][0][3] / _lad["m"][0][2] - 1)
say("The finest step of the ladder with migration (<<s:.1e>>) is far above the effect of the Newton tolerance on the finest mesh, below $10^{-8}$ (here <<n:.1e>>).", s=_step, n=_noise)
assert _noise < 1e-8

# %% [markdown]
# ### Claims and break table
#
# The bounds were set after the values were known; they guard the page and are not predictions. The break table injects one defect or one competing reading at a time.

# %%
V = lambda r=1e-3, **k: dict(rtol=r, **k)   # noqa: E731
CH = "chosen"
KNOWN = "bound set with the value known"
FIG = "DIGITISED model curves"
SPEC = [  # (name, kind, options)
    ("lam_ratio", "bound", dict(max=1.35, basis=CH, note=f"largest over smallest decay constant of six curves; {FIG}; {KNOWN}")),
    ("lam_min", "value", V(1e-6, note=FIG)), ("lam_max", "value", V(1e-6, note=FIG)),
    ("rise_least", "bound", dict(min=0.5, basis=CH, note=f"mM, 1 M KHCO3 above its start, smallest of three panels; {FIG}, reading error 0.1; {KNOWN}")),
    ("rise_start", "value", V(1e-6, note=FIG)), ("rise_place_min", "value", V(1e-6, note=FIG)), ("rise_place_max", "value", V(1e-6, note=FIG)),
    ("drawn_zero", "value", V(1e-6, note=FIG)), ("drawn_200", "value", V(1e-6, note=FIG)),
    *[(n, "value", V(1e-6, note=FIG)) for n in ("lam_s1e_khco3", "lam_s1e_kcl", "s1e_drop_min", "s1e_drop_max", "s1e_drawn_200")],
    ("lam_ratio_all", "bound", dict(min=2.0, basis=CH, note=f"largest over smallest decay constant of eight curves, Fig. S1e among them; {FIG}; {KNOWN}")),
    *[(n, "value", V(1e-3, note=FIG)) for n in ("s1e_score_p", "s1e_score_m", "s1e_score_rival", "s1e_alone_200", "s1e_alone_500")],
    *[(n, "value", V()) for n in ("gupta_d_score", "h21_score", "h21_start", "alt_act_min", "alt_act_max", "lowp_activity", "lowp_co2", "layer_loss_min", "layer_loss_max",
                                  "reuse_high", "reuse_high_rule", "reuse_high_sat", "poor_rule", "poor_sat", "poor_gap", "poor_depth")],
    ("score_two", "bound", dict(max=0.025, basis=CH, note=f"rms of CO2/CO2(0), 0.1 M KHCO3 and 1 M KCl, three panels; {FIG}; {KNOWN}")),
    ("score_all", "value", V(1e-3, note=FIG)), ("score_k1", "value", V(1e-3, note=FIG)), ("score_full", "value", V(1e-3, note=FIG)),
    ("score_margin", "bound", dict(min=0.0, basis=CH, note=f"rms of the refitted constant solubility minus that of the model, four electrolytes; {FIG}")),
    ("ph_others", "value", V(1e-3, note=FIG)), ("ph_k1", "value", V(1e-3, note=FIG)),
    ("model_rise", "bound", dict(max=0.1, basis=CH, note="mM, rise of the model in 1 M KHCO3; the reading error of the figure")),
    ("share_p", "bound", dict(min=0.955, max=0.985, basis=CH, note=KNOWN)), ("share_m", "bound", dict(min=0.955, max=0.985, basis=CH, note=KNOWN)),
    ("loss_p", "bound", dict(min=0.015, max=0.030, basis=CH, note=KNOWN)), ("loss_m", "bound", dict(min=0.015, max=0.030, basis=CH, note=KNOWN)),
    *[(n, "value", V()) for n in ("zero_p", "co2_p", "co2_m", "fall_p", "fall_m", "fall_sat_p", "drop_p", "drop_m", "held_fall_p", "off_fall_p", "off_pH_p", "pH_p", "uptake_p",
                                  "co3_p", "co3_m", "k_m", "act_co2_p", "act_co2_m", "gain_liquid_p", "gain_liquid_m", "gain_layer_p", "gain_layer_m", "gain_act_liquid_p",
                                  "gain_act_liquid_m", "gain_act_layer_p", "gain_act_layer_m", "mv_conc_p", "mv_conc_m", "mv_act_p", "mv_act_m", "closed_fall")],
    ("gain_diff_p", "bound", dict(min=0.0, basis=CH, note="% of the gas: gain of activity by half the catalyst layer minus that by half the liquid layer")),
    ("gain_diff_m", "bound", dict(min=0.0, basis=CH, note="the same with migration")),
    ("loss_weak", "bound", dict(max=3.0, basis=CH, note=f"%, KHCO3 and KCl, 50 to 200 mA/cm2 and um, both versions; {KNOWN}")),
    ("loss_koh", "bound", dict(max=6.0, basis=CH, note=f"%, KOH, the same cases; {KNOWN}")),
    *[(n, "value", V()) for n in ("share_weak_p", "share_weak_m", "share_weak_p_pore", "share_weak_m_pore", "share_koh_p", "share_koh_m", "share_koh_p_pore", "share_koh_m_pore",
                                  "k_low", "k_high", "co3_low", "co3_high")],
    *[(n, "value", V()) for n in ("mm_k01", "mm_k1", "mm_kcl", "mm_koh", "start_k1_model", "start_kcl_model", "co2_klocal", "flip_loss_m", "loss_koh_gupta", "depth_pore_m")],
    ("start_kcl_drawn", "value", V(1e-6, note=FIG)),
    ("rival_growth", "bound", dict(min=2.5, basis=CH, note=f"decay constant of the refitted rival at 200 over 50 um, smaller of 0.1 M KHCO3 and 1 M KCl; {KNOWN}")),
    ("koh_trend_m", "bound", dict(min=0.0, basis=CH, note="mM, CO2 in 1 M KOH at zero current behind 50 um minus behind 200 um, model; the drawn curves fall the same way")),
    ("koh_trend_rival", "bound", dict(max=0.0, basis=CH, note="the same for the refitted constant solubility, which goes the other way")),
    ("flip_salting_p", "value", V()), ("flip_salting_m", "value", V()), ("flip_layer_m", "value", V()),
    ("depth_ratio_p", "bound", dict(min=0.55, max=0.75, basis=CH, note=KNOWN)), ("depth_ratio_m", "bound", dict(min=0.55, max=0.75, basis=CH, note=KNOWN)),
    *[(n, "value", V()) for n in ("depth_p", "depth_m", "depth_held_p", "depth_held_m", "ten_p", "ten_m", "ten_held_p", "ten_held_m", "depth_ratio_min", "depth_ratio_max")],
    ("rule_p", "bound", dict(max=6.0, basis=CH, note=f"%, rule against solver, KHCO3 and KCl, printed equations; {KNOWN}, narrow")),
    ("rule_khco3_m", "value", V()), ("rule_kcl_m", "value", V()), ("lambda_p", "value", V(1e-6)), ("lambda_m", "value", V(1e-6)),
    ("half_share", "bound", dict(min=0.90, basis=CH, note=f"share with all salting-out coefficients halved, smaller of the two versions; {KNOWN}")),
    *[(n, "value", V()) for n in ("half_co2_m", "more_co2_m", "more_share_m", "hoff_co2", "hoff_share")],
    ("order_min", "bound", dict(min=1.8, max=2.3, basis="theory", note="self-convergence of the mean CO2, second order")),
    ("order_max", "bound", dict(min=1.8, max=2.3, basis="theory", note="self-convergence of the mean CO2, second order")),
    ("exact_min", "value", V(0.05)), ("exact_max", "value", V(0.05)),
    ("route_gap", "bound", dict(max=2e-5, basis="tolerance", note="extrapolated mean CO2 against solve_bvp")),
    ("balance", "bound", dict(max=1e-8, basis="identity", note="negative charge out over that made, minus 1")),
    ("check_count", "exact", dict(note="rows of data/check_values.csv within their rtol")),
    ("check_worst", "bound", dict(max=1.0, basis="tolerance", note="largest deviation over its rtol, 64 + 480 cells")),
    ("oh_grid_p", "value", V(0.02)), ("oh_grid_m", "value", V(0.02)),
    *[(n, "value", V()) for n in ("reuse_rule", "reuse_sat", "reuse_loss", "reuse_depth", "reuse_far")],
    ("reuse_rule_gap", "bound", dict(max=1.0, basis=CH, note="%, rule against the second route at the reuse case")),
    ("reuse_depth_gap", "bound", dict(max=0.02, basis=CH, note="far end over 2 % by the second route at the depth found, minus 1")),
]
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, int(B[name]) if kind == "exact" else float(B[name]), **opt)
for literal, name in (("32", "drawn_zero"), ("18", "drawn_200"), ("15.3", "fall_p"), ("12.3", "fall_m"), ("0.4", "drop_p"), ("0.4", "drop_m")):   # the opening
    claims.says(literal, name)

# %%
ROWS = [  # (label, Case fields, studies, options)
    ("figure: Fig. 3c taken as 100 um of liquid", {}, ("figure",), {"label": {200: 100}}),
    ("figure: Fig. S1a taken as 100 um of liquid", {}, ("figure",), {"label": {50: 100}}),
    ("figure: Fig. S1e taken as 500 um of liquid", {}, ("figure",), {"label_s1e": {200: 500}}),
    ("figure: 1 M KCl read instead of 0.1 M KHCO3 for the fall", {}, ("figure",), {"fall_of": "1 M KCl"}),
    ("figure: 1 M KCl read instead of 1 M KHCO3 for the rise", {}, ("figure",), {"rise_of": "1 M KCl"}),
    ("figure: 0.1 M KHCO3 read instead of 1 M KCl for the starts", {}, ("figure",), {"start_of": "0.1 M KHCO3"}),
    ("solubility held at its bulk value, scores", {"solubility": "bulk"}, ("scores",), {"rival": RIVAL_RMS}),
    ("solubility held at its bulk value, offset", {"solubility": "bulk"}, ("offset",), {}),
    ("rival taken with the local ions", {}, ("offset",), {"rival_case": {**RIVAL, "solubility": "local"}}),
    ("rival refitted for Fig. S1e taken with the local ions", {}, ("scores",), {"rival_s1e": {**RIVAL_S1E, "solubility": "local"}}),
    ("salting-out coefficient of HCO3- 0.30, scores (sensitivity)", {"salting": tuple({**M.SALTING, "HCO3": 0.30}.items())}, ("scores",), {"rival": RIVAL_RMS}),
    ("catalyst layer of 1 um", {"layer": 1e-6}, ("test", "survey"), {}),
    ("0.465 D in the layer", {"pore": M.EPS**1.5}, ("survey",), {}),
    ("0.2 D in the layer", {"pore": 0.2}, ("test", "survey"), {}),
    ("activity taken relative to the CO2 at zero current", {}, ("test",), {"relative_to": "zero"}),
    ("source with the porosity in the numerator", {"source": M.EPS}, ("test", "flip", "depth", "grid"), {}),
    ("CO2 in pure water 30 mM", {"c_gas": 30.0}, ("test", "salting", "reuse", "offset"), {}),
    ("no salting out", {"salting_factor": 1e-6}, ("test", "salting"), {}),
    ("solubility held at its bulk value, depth", {"solubility": "bulk"}, ("depth",), {}),
    ("rule with D of HCO3-", {}, ("rule",), {"rule_diff": M.DIFF[1]}),
    ("rule with D of HCO3-, reuse case", {}, ("reuse",), {"rule_diff": M.DIFF[1]}),
    ("depth read at 3 % instead of 2 %", {}, ("reuse",), {"far_end": 0.03}),
    ("half cell at the gas side taken as a whole cell", {"gas_cell": 2.0}, ("grid",), {}),
    ("k1f 1 % higher in the finite volumes only", {}, ("grid",), {"route_k1f": 1.01}),
    ("CO2 in pure water 34.1 mM", {"c_gas": 34.1}, ("check",), {}),
]
claims.define_rows([r_[0] for r_ in ROWS])
_t = time.time()
BREAK = []
for row, mod, names, options in ROWS:
    Db = M.run(names, DATA, mod, **options) if options else M.run(names, DATA, mod)
    for name, kind, _ in SPEC:
        if name in Db:
            x = int(Db[name]) if kind == "exact" else float(Db[name])
            BREAK.append((row, name, x, claims.breaks(row, name, x)))
TIMES["break table"] = time.time() - _t
print(f"{'injected defect or competing reading':<64} {'failed':>6}  examples (claim: value with the defect)")
_kind = {n: k for n, k, _ in SPEC}
for row, *_ in ROWS:
    hit = sorted(((n, x) for q, n, x, c in BREAK if q == row and c), key=lambda h: _kind[h[0]] != "bound")
    print(f"{row:<64} {len(hit):6d}  " + "; ".join(f"{n}: {x:.4g}" for n, x in hit[:4]))
_open = sorted(set(claims.metrics) - {n for _, n, _, c in BREAK if c})
print(f"\n{len(ROWS)} rows, {len(claims.metrics)} claims; not failed by any row: {', '.join(_open) or 'none'}")
print(f"(here {time.time() - T_START:.0f} s: " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** Anything about a measured electrode, a membrane cell, a gas poor in CO2, or selectivity. A limiting current. That a thinner liquid layer improves the electrode. That the rate follows the concentration
# or the activity. How the authors computed their curves: these are compared with the model of this page, whose constants the paper does not print. That the
# salting-out law holds at the salt contents reached here.

# %% [markdown]
# ## What pymrm adds
#
# The headline does not need the solver in KHCO3 and KCl at high current: the two closed forms of R3 give it. The solver, built on `construct_grad`, `construct_div`,
# `construct_coefficient_matrix` and `newton`, gives the low-current part of the model curves, where the electrolyte still buffers, KOH, the depth in a thicker layer and migration, and it
# measures how good the rule is. `observed_orders`, `find_roots` and `check_jacobian` do the checking.
#
# To the paper this page adds how much of the fall is lost solubility and how much is lost inside the catalyst layer, the rule in current times liquid
# thickness, the reading in activity, and numbers for the depth. That salt lowers the solubility, and that salting out and the thickness of the layer
# matter for the design, is in the paper (p. 1449). On the question of p. 1448 this page agrees with the authors: with these constants the CO2 at the
# catalyst of a thin layer is not short. Salting out itself, Sechenov's equation and the equality of activities at an interface in equilibrium are textbook knowledge.
# Later papers on CO2 electrolysers were not read for this page.

# %% [markdown]
# ## Reuse
#
# All functions take lengths in m, concentrations in mol/m³ (equal to mM; 0.5 M is 500) and currents in mA/cm², and raise an error for a negative current, a thickness above 5 mm, a
# concentration below 10 mol/m³, a `pore` outside 0 to 1, or, in `state`, a layer in which the CO2 falls below zero. A 1 M solution entered as 1 instead of 1000 is caught; a current entered in A/m² is not.
# Migration is on unless `migration=False`.

# %%
_c = M.Case(salt="KHCO3", conc=500.0, delta=150e-6)       # 0.5 M KHCO3, 150 um of still liquid, 100 nm layer
_a = M.state(_c, 120.0)                                    # 120 mA/cm2
print(f"solver: CO2 at the gas side {_a['sat']:.2f} mM, mean {_a['co2']:.2f} mM, activity {100 * _a['activity']:.1f} % of the gas, pH {_a['pH']:.2f}")
print(f"rule:   CO2 at the gas side {M.saturation_rule(_c, 120.0):.2f} mM; second route {B['reuse_sat_bvp']:.2f} mM")
print(f"loss inside the layer: solver {B['reuse_loss']:.3f} mM, second route {B['reuse_loss_bvp']:.3f} mM, closed form {M.layer_loss(_c, 120.0):.3f} mM")
print(f"depth that CO2 can feed: {1e6 * M.feed_depth(_c, 120.0):.2f} um; the second route finds {100 * B['reuse_end']:.2f} % CO2 at the far end of that layer")
for word, call in (("a thickness in um", lambda: M.Case(delta=150.0)), ("mol/L", lambda: M.Case(conc=0.5)), ("1 M entered as 1", lambda: M.Case(conc=1.0)), ("a negative current", lambda: M.saturation_rule(_c, -120.0)),
                   ("a layer that CO2 cannot feed", lambda: M.state(M.Case(layer=10e-6), 200.0)), ("the rule in KOH", lambda: M.saturation_rule(M.Case(salt="KOH", conc=1000.0), 120.0))):
    try:
        call()
    except ValueError as err:
        print(f"{word}: ValueError, {str(err)[:78]}")
    else:
        raise AssertionError(word)

# %%
say("- **Check the activity before you call a falling CO2 curve a shortage.** Divide the CO2 by its value at the gas side at the same current. If that ratio stays near 1 (`state` returns it as `activity`), diffusion through the catalyst layer is not what lowers the CO2. "
    "The ratio does not see a gas poor in CO2, a film of liquid between the gas and the catalyst, or a rate that follows the concentration: with 0.1 atm of CO2 instead of 1 atm (`c_gas=<<cg:.2f>>`) it is still <<la:.2f>> at the test condition, "
    "while the layer holds <<lc:.1f>> mM instead of <<c0:.1f>>. Burdyny and Smith point out that the partial pressure of CO2 decreases throughout a device that reaches a high single-pass conversion (p. 1446).\n"
    "- **For the concentration use `saturation_rule`** in KHCO3 and KCl. With migration it was within <<a:.1f>> % (KHCO3) and <<b:.1f>> % (KCl) of the solver for 0.1 and 1 M KHCO3 and 1 M KCl, 25 to 200 mA/cm², 50 to 200 µm and 1 atm of CO2; in KCl it is too high, by <<kl:.0f>> to <<kh:.0f>> %. Beyond that range solve the layer: with 0.1 atm of CO2 the rule gives <<pr:.2f>> mM at the test condition against <<ps:.2f>> (<<pg:.0f>> %), at 2 M KHCO3, 300 µm and 250 mA/cm² the rule is off by <<z:.1f>> %, and in 0.1 M KHCO3 behind 200 µm at 500 mA/cm² it gives <<hr:.1f>> mM against <<hs:.1f>> (<<hp:.0f>> %); "
    "it does not raise there. In KOH the function raises.\n"
    "- **For a thicker, liquid-filled layer use `feed_depth`.** It assumes an even reaction and, unless the `Case` sets `pore`, the diffusion coefficients of free liquid; with `pore=<<pp:.3f>>` the depth at the test condition is <<dp:.1f>> µm and not <<dm:.1f>>. Both are for 1 atm of CO2; with 0.1 atm and free liquid it is <<dl:.2f>> µm, so take the CO2 pressure where the gas is poorest. It is the depth at which the CO2 has run out, not a thickness to aim for: 10 % of the activity is already lost at <<ten:.2f>> µm. Where the bulk electrolyte is saturated with CO2 and the current is low, CO2 also comes from the liquid side; the depth may then not exist and the function raises. A thinner liquid layer lengthens this depth: in 0.1 M KHCO3 it is <<d50:.1f>> µm behind 50 µm of liquid and <<d200:.1f>> µm behind 200 µm.\n"
    "- **`layer_loss`** estimates the loss inside a thin layer without a solver, usually on the high side in KHCO3 and KCl because it takes the largest amount of carbonate that the current can make (between <<l1:.2f>> and <<l2:.1f>> times the solver in KHCO3 and KCl, 50 to 200 µm and 50 to 200 mA/cm², the largest in <<lw0:s>> at <<lw1:d>> µm and <<lw2:.0f>> mA/cm²); in KOH it asks for the CO2 uptake.\n"
    "- **What the fall costs depends on the kinetics, which this page does not have.** If the reaction is first order in CO2 and 118 mV per decade (CHOSEN), the fall at the test condition costs <<c:.0f>> mV when the rate follows the concentration (<<d:.0f>> with migration) and "
    "<<e:.0f>> mV when it follows the activity; this page does not decide between them. Burdyny and Smith expect that an increased CO2 concentration \"helps to kinetically ensure that CO2 rather than protons are able to populate the reaction surface\" (p. 1448).\n"
    "- **Not known here:** the kinetics, a real pore structure, gas in the pores, precipitation of salt, and the diffusion coefficients at <<k1:.1f>> to <<k2:.1f>> M K⁺ (those used hold in water; Gupta et al., p. 164, corrected them for the viscosity of the salt solution, 1.145 mPa s at 1 M KHCO3 and 1.319 at 2 M against 1.009 at 0.05 M, which would shorten the depth further).\n"
    "- **Range of the salting-out law.** Weisenberger and Schumpe (1996, p. 298) write that Sechenov's relation usually holds well up to about 2 mol/L of salt, sometimes to more than 5, and that above this the solubility tends to be underestimated, so that the fall computed here would be too large. At 200 mA/cm² behind 200 µm of liquid the K⁺ content here is <<k1:.1f>> to <<k2:.1f>> M. Their coefficient of HCO3⁻ rests on two entries of their data set, that of CO3²⁻ on eleven (Table 1). The coefficients are in one dictionary, `SALTING` in `model.py`.\n"
    "- **Related pages:** `J3.22` (the same reactions in an H-cell), `J3.11` (a gas-diffusion electrode with kinetics and a constant solubility), `F3.5` (gas absorption with reaction), `B1.1` (diffusion and reaction in a pellet).",
    a=up(B["rule_khco3_m"]), b=up(B["rule_kcl_m"]), z=B["reuse_far"], kl=B["rule_kcl_signed_m"][0], kh=B["rule_kcl_signed_m"][1], d50=B["depths"]["m", "0.1 M KHCO3", 50, 1.0][0], d200=B["depth_m"],
    k1=B["k_low"] / 1e3, k2=B["k_high"] / 1e3, c=B["mv_conc_p"], d=B["mv_conc_m"], e=B["mv_act_p"],
    cg=0.1 * M.C_GAS, la=B["lowp_activity"], lc=B["lowp_co2"], c0=B["co2_m"], hr=B["reuse_high_rule"], hs=B["reuse_high_sat"], hp=B["reuse_high"], pr=B["poor_rule"], ps=B["poor_sat"], pg=B["poor_gap"], dl=B["poor_depth"],
    pp=M.EPS**1.5, dp=B["depth_pore_m"], dm=B["depth_m"], ten=B["ten_m"],
    l1=B["layer_loss_min"], l2=B["layer_loss_max"], lw0=B["layer_loss_where"][0], lw1=B["layer_loss_where"][1], lw2=B["layer_loss_where"][2])

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

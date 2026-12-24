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
# title: "The steam rinse of a sorption-enhanced shift column: in the model, steam uptake raises the CO2 peak more than displacement does"
# description: "During the steam rinse of a pressure-swing column for CO2 capture a CO2 peak runs ahead of the steam. In the column model of Boon et al. (2015) with the page's isotherm constants the uptake of steam adds more to its height than steam lowering the CO2 loading does; the amount of CO2 in the peak does not separate the two."
# categories: [sec:I, struct:S4, struct:S5, struct:S7, tier:T3, data:tier6, phase:gas-solid]
# date: 2026-12-24
# ---
#
# # The steam rinse of a sorption-enhanced shift column: in the model, steam uptake raises the CO2 peak more than displacement does
#
# **Catalog ID:** `I1.30` · **Structures:** `S4` (transient column), `S5` (sharp fronts), `S7` (gas and sorbent coupled) · **Tier:** T3
#
# **Before a pressure-swing column gives up its captured CO2, a steam rinse displaces part of the syngas and a CO2 peak runs ahead of the steam.
# Boon et al. (2015) put this peak down to the roll-up effect: steam, the stronger adsorbate, displaces CO2.
# In their model (Case 1, 24 bar, 400 °C) the uptake of steam raises the peak more than displacement does, because gas that loses steam is left richer in CO2.
# Without that uptake a column model keeps 41 % <!-- claim: height_displacement_70 --> of the height; without the displacement it keeps 74 % <!-- claim: height_uptake_70 --> (axial dispersion fitted to their curves; the two shares overlap).
# The order does not hold for the amount of CO2 in the peak, and it can reverse when several isotherm constants lie at the ends of their 90 % intervals together; all of this is a model result, not a measurement.**
#
# "Displacement" is steam lowering the CO2 loading, the cause that the paper names. Both causes are real. In the dispersed column their shares add up to
# more than 100 %, probably because the rinse is too short for a flat zone behind the front, so that each cause still acts on a front that the other has changed; without dispersion they add up to nearly 100 %.
#
# **At equilibrium.** Without dispersion the CO2 fraction would rise from 0.251 <!-- claim: drawn_y_plateau --> (read from Fig. 5d) to 0.353 <!-- claim: front_full --> (computed); uptake alone gives
# 81 % <!-- claim: share_uptake --> of that rise and displacement alone 20 % <!-- claim: share_displacement --> (69 % <!-- claim: uptake_interval_min --> to
# 99.3 % <!-- claim: uptake_interval_max --> and 3 % <!-- claim: displacement_interval_min --> to 32 % <!-- claim: displacement_interval_max --> over the 90 % intervals of the isotherm constants).
# Case 1 does not reach this level: the peak drawn in Fig. 5d is 0.287 <!-- claim: drawn_peak -->.
#
# **Where the order reverses.** At equilibrium the order holds at all 512 corners of these intervals. In the dispersed column (axial dispersion 7e-4 m²/s) a few corners reverse it; at the worst one uptake alone gives
# 59 % <!-- claim: corner_height_uptake --> of the height and displacement alone 69 % <!-- claim: corner_height_displacement --> (R3).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "I1.30-steam-rinse-co2-peak"  # equals the page directory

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
# Imports. pymrm (in model.py): ConvFluxTVD, construct_div, construct_grad, NumJac, BlockLayout, newton,
# checks.check_jacobian and checks.find_roots. scipy: the fit of Fig. 2 and scalar roots.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2, norm
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
LOW, HIGH = (lambda x: np.floor(1000 * x) / 1000), (lambda x: np.ceil(1000 * x) / 1000)  # bounds are rounded outward
T_START = time.time()
TIMES = {}


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(re.sub(r"<<(\w+)(?::([^<>]+))?>>", lambda m: format(v[m.group(1)], m.group(2) or ""), text)))


# %% [markdown]
# ## Background
#
# In the sorption-enhanced water-gas shift (SEWGS) process, syngas flows at high pressure through a column of potassium-promoted hydrotalcite. The shift
# reaction makes CO2 and H2, and the sorbent takes the CO2 up, so hydrogen leaves. The column is then rinsed with steam in the same flow direction, "in which
# part of the unconverted syngas in the column is replaced by H2O" (p. 221), and only after that is the pressure let down to recover the CO2. Any H2 and CO still
# in the column would end up in the CO2 product.
#
# Boon, Cobden, van Dijk and van Sint Annaland (2015) simulate the whole cycle. In the rinse they see a CO2 peak just ahead of the steam and write: "The well known
# roll-up (roll-over) effect, in which a weaker adsorbate is displaced by a stronger adsorbate (Yang, 1987), is witnessed by the increase in CO2
# concentration just before the H2O front" (p. 223). They call it "rather subtle, which is due to the relatively modest impact of steam upon the amount of
# CO2 adsorbed" (p. 223), and on p. 225 they write that "CO2 is partially desorbed and displaced, exhibiting a small roll-up effect".
#
# Steam does two things to the CO2 in the gas. It lowers the CO2 loading a little (displacement). It is also taken up itself, in large amounts, and what is removed
# from the gas leaves the rest richer in CO2. The paper has a run without steam adsorption,
# "($q_{H_2O} = 0$, $A_{H_2O} = 0$)" (p. 225). It was made to assess the effect of the rinse, and the paper concludes from it that steam adsorption makes the rinse more efficient;
# it was not made to explain the peak, and it switches both effects off together. The paper does note that "a significant amount of steam is adsorbed" (p. 224) and that CO2
# adsorption "is only slightly affected by the steam partial pressure" (p. 221). This page switches the two effects off one at a time.

# %% [markdown]
# ## The published model
#
# **Isotherm** (Eqs. 4 to 6, p. 221 of the 2015 paper; the same as Eqs. 4 to 6, p. 409, of Boon et al., 2014). CO2 and steam each have their own surface sites and share the nanopores:
#
# $$q_{CO_2} = \frac{q^s K_{CO_2}p_{CO_2}}{1+K_{CO_2}p_{CO_2}} + \frac{A_{CO_2}(V_0 - V_0A_{H_2O})}{v_{m,CO_2}(1-A_{CO_2}A_{H_2O})},\qquad
# q_{H_2O} = K_{H_2O}p_{H_2O}^{1/n} + \frac{A_{H_2O}(V_0 - V_0A_{CO_2})}{v_{m,H_2O}(1-A_{CO_2}A_{H_2O})},$$
#
# $$A_i = \exp\left(-\left[\frac{RT}{E_i}\ln\frac{p_{0,i}}{p_i}\right]^{m_i}\right),\qquad p_{0,i} = p_{c,i}\left(\frac{T}{T_{c,i}}\right)^2,\qquad
# v_{m,i} = \frac{RT_{c,i}}{8p_{c,i}}\left(\frac{T}{T_{c,i}}\right)^{0.6}.$$
#
# The last two are Eqs. 7 and 8 of the 2014 paper (p. 409); the 2015 paper refers to it for the isotherm and the numerical solution.
#
# **Column** (Tables 1 and 2, p. 222): total and species balances for the gas in the bed voids with axial dispersion $D_z$, and a linear driving force into the particle,
# $d\langle c_i\rangle/dt = k_{LDF,i}(c_{int,i} - \langle c_i\rangle)$ with $k_{LDF,i} = 15D_{p,i}/[r_p^2(\epsilon_p + \rho_p\,\partial q_i/\partial c_i)]$ and $\langle q_i\rangle = f(\langle c\rangle)$.
#
# **As solved here**, in moles, at constant pressure and temperature, for three gases (CO2, H2O, and the rest, which is not adsorbed), with bed gas $y_i$, mean particle gas
# $x_i$, $c_t = p/RT$ and molar flux $G$:
#
# $$\epsilon_b c_t\frac{\partial y_i}{\partial t} + \frac{\partial (G y_i)}{\partial z} - \frac{\partial}{\partial z}\left(\epsilon_b D_z c_t\frac{\partial y_i}{\partial z}\right)
# = -(1-\epsilon_b)\,k_p c_t\,(y_i - x_i),\qquad k_p = \frac{15 D_p}{r_p^2},$$
#
# $$\epsilon_p c_t\frac{\partial x_i}{\partial t} + \rho_p\frac{\partial q_i(x)}{\partial t} = k_p c_t\,(y_i - x_i),\qquad \sum_i y_i = 1.$$
#
# The sum condition gives $G$, which falls where steam is taken up. The particle balance is the paper's when $dq_i/dt = (\partial q_i/\partial c_i)\,dc_i/dt$; the page keeps the whole $dq_i/dt$,
# so that both sorbates are conserved.
#
# **The gas behind the hydrogen front (worked out on this page; not in the two papers).** Ruthven (1984, pp. 231-232) treats two adsorbed gases with a changing velocity for small changes;
# the balance here is over the whole front. H2, CO and the inert gases are not adsorbed and none enters with the steam. At local equilibrium without
# dispersion they leave behind one front, and the gas behind it holds CO2 and steam only. That front moves with the gas ahead, at $G_P/[(\epsilon_b + (1-\epsilon_b)\epsilon_p)c_t]$. The balances of CO2 (1) and steam (2) over it give
#
# $$\frac{y_{1}}{1-y_{1}} = \frac{q_1(y_1) - q_{1,P}}{q_2(y_1) - q_{2,P}},$$
#
# with $P$ the state ahead: the gas behind the front has the composition of what the sorbent takes up there. The amount of rinse steam, the porosities and the bed length drop out. This
# needs local equilibrium, no dispersion, constant pressure and temperature, no reaction, and a zone behind the front that is wider than the front itself.
#
# | symbol | meaning | code |
# |---|---|---|
# | $q_i(p_1, p_2)$ | loadings, mol/kg | `Isotherm` |
# | $y_1$ | CO2 fraction behind the hydrogen front | `front_gas` |
# | $y_i$, $x_i$, $G$ | bed gas, particle gas, molar flux | fields 0-2, 3-5, 6 of `RinseColumn` |
# | $D_z$, $D_p$ | axial dispersion, effective pore diffusion | `Config.D_z`, `Config.D_p` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed** (2015, Tables 3 and 4, pp. 222-223): column 12.2 m by 3.66 m, $\rho_p$ 1329 kg/m³, $\epsilon_b$ 0.38, $\epsilon_p$ 0.65, $d_p$ 4.75 mm; feed 15.05 kg/s during 4/18 of the cycle; rinse with pure steam at 24 bar during
# 2/18 of the cycle; Case 1 has a cycle of 700 s and a rinse of 0.06 mol steam per mol of carbon fed (p. 223). The page takes the feed flow as that of one column.
#
# **Isotherm constants.** Table 4 of the 2014 paper (p. 411) gives nine constants, each with a confidence interval; the level, 90 %, is taken from the text of that page, the table does not print it. Table 3 of the 2015 paper repeats the values. The page uses values CHOSEN inside the printed rounding, fitted to
# the isotherms drawn in Fig. 2 of 2015, and prints the results with the printed digits beside them. The critical data in Eqs. 7 and 8 are general knowledge (CO2 7.374 MPa, 304.12 K; H2O 22.064 MPa, 647.14 K): the two papers name them in
# their nomenclature without values.
#
# **Not printed, CHOSEN by the page:** one $D_p$ of 6.5e-7 m²/s for all gases, from the $k_{LDF}$ of Fig. 9; $D_z$ = 7e-4 m²/s, a compromise fit to Fig. 5d-f at 194 and 233 s (R3), which says nothing about what the authors used; no film resistance ($c_{int}$ is the bed gas);
# steam in the bed gas equal to steam in the particle at the drawn start; two start states ahead of the rinse. The closed form starts from the plateau of Fig. 5 at 156 s. The runs on a uniform bed start from the
# composition of the check table, the feed shifted with an equilibrium constant of 7.2, which differs from the drawn plateau by at most 0.0011 in either mole fraction.
#
# **Left out:** the shift reaction, heat effects and pressure drop during the rinse, and all other steps of the cycle.

# %%
C0 = M.Config()
print(f"total gas concentration {C0.c_t:.2f} mol/m3; rinse {C0.t_rinse:.2f} s with {M.rinse_flux(C0):.4f} mol/(m2 s) of steam "
      f"(feed: {M.feed_flux(C0):.3f} mol/(m2 s))")
print(f"D_p {C0.D_p:g} m2/s, D_z {C0.D_z:g} m2/s (both CHOSEN); start of the runs on a uniform bed: "
      + ", ".join(f"{v:.6f}" for v in M.shifted_plateau(C0.K_shift)) + " (CO2, H2O)")
print("constant   printed 2014 (90 % interval)   used here")
for n_, a_, b_, c_ in zip(M.NAMES, M.PRINTED, M.INTERVAL, M.PAGE):
    print(f"  {n_:4s} {a_:10g} +- {b_:<10g} {c_:14g}")

# %% [markdown]
# ## The data
#
# Three figures of the 2015 paper, read from the vector paths of the PDF (tier 6). **All are curves of the authors' model, not measurements**: agreement shows that the page rebuilds the authors' model, not that the model is right.
# The isotherm constants were fitted to Fig. 2, $D_p$ is taken from Fig. 9 and $D_z$ was fitted to Fig. 5d-f; the comparison with Fig. 5e in R1 uses constants fitted to Fig. 2 alone and needs neither $D_p$ nor $D_z$. Of Fig. 5 the first drawn vertex of each curve (the inlet cell)
# is missing and is not extrapolated to. The check values were computed by other scripts, without pymrm and without the page's code.
#
# **What the page leaves out.** Fig. 7a and b (p. 226) draw the gas composition at the end of the rinse with and without steam adsorption, as stacked areas in a bitmap. The CO2 peak is visible in 7a and not in 7b, where the paper switches both causes off;
# that agrees with the zero rise found here for that case, and the figure is not scored. Fig. 5g-l, Figs. 8 and 10
# to 13 and Table 5 belong to later steps or to the whole cycle. Of Fig. 9 the depressurisation and purge symbols are not used. The measured loadings in Figs. 2 to 6 of the 2014 paper are not used; their scatter is what the 90 % intervals express.
#
# Fig. 7 of that 2014 paper is not used; Fig. 8a is used only in Validation. In a measured counter-current steam rinse (Fig. 8a, p. 413)
# about 1.2 mol of dry gas had left the column at the end of the rinse, where the authors' model gives about 0.2 mol (both read from the figure). For the slower desorption of CO2
# in their model they name a difference in the amount of CO2 adsorbed and pressure dynamics of the test unit as possible reasons. In Fig. 7 (p. 412), breakthrough runs, steam frees
# traces of CO2 that the model curves do not show, which they take as an indication of interaction between high-pressure steam and small amounts of adsorbed CO2. Eqs. 4 and 5 have
# no such interaction on the surface sites. No figure printed in the two papers shows a measured CO2 profile of a rinse (the supplement of the 2014 paper was not read), so the shares on this page are those of the model; the misfit in Fig. 8 does not test them.

# %%
DATA = {"fig2": load_data("boon-2015-fig2-isotherm.csv", page=PAGE), "fig5": load_data("boon-2015-fig5-adsorption-rinse.csv", page=PAGE),
        "fig9": load_data("boon-2015-fig9-kldf.csv", page=PAGE),
        "corners": load_data("corner_table.csv", page=PAGE)}
for f in ("boon-2015-fig2-isotherm.csv", "boon-2015-fig5-adsorption-rinse.csv", "boon-2015-fig9-kldf.csv", "check_values.csv", "corner_table.csv"):
    print(cite_data(load_meta(f, page=PAGE)))
print({k: len(v) for k, v in DATA.items()}, "rows")
FEED = M.study_feed(C0, DATA)
say("**The feed of one column.** Table 4 is headed \"for a single train of 9 columns\" (p. 223), and two columns adsorb at a time. Fig. 5a and b support the reading as one column: they show <<a:.1f>> kmol/m² of CO2 stored during "
    "the adsorption step, against <<b:.1f>> kmol/m² of carbon fed if one column takes the whole feed.", a=FEED["co2_stored"], b=FEED["carbon_fed"])

# %% [markdown]
# ## PyMRM implementation
#
# `RinseColumn` solves all fields in one Newton system with the layout `(N, 7)`: three bed gases, three particle gases and the flow per cell.
#
# - **Convection with a flow that is an unknown:** `ConvFluxTVD` with van Leer's limiter returns the derivative of the face fluxes to the gas and, with `jac_v=True`, to the face velocity. `BlockLayout` puts both
#   blocks in the full Jacobian.
# - **Boundary conditions:** at the inlet the entering gas is steam and the face has no gradient, so the total inlet flux is $G_{in}y_{in}$ (Danckwerts); the outlet is `{"outflow": True}`.
# - **Storage, exchange and the sum condition** act within one cell; `NumJac((N, 7))` differentiates them.
# - **Dispersion** is a constant operator from `construct_grad` and `construct_div` (`nu=0`, Cartesian), assembled once.
# - **Time:** backward Euler, which is first order. **Every column peak quoted for a uniform bed is therefore the value extrapolated to zero step, $2f(200) - f(100)$, from runs of 100 and 200 steps on 100 cells per metre.** "Peak" is the largest cell value.
#
# Before any result the page's functions are compared with the check values. The page computes 12 of the 16 column rows: the four at $D_z$ = 6e-4 m²/s are left out to keep the run short. The feed and closed-form rows and the
# column rows come from other scripts; the column rows use central differences and a different time integrator, so they are an independent route for the discretisation, not for the equations.

# %%
_t = time.time()
B = M.run(C0, ("isotherm", "front", "corners", "drawn", "wakao"), DATA)
TIMES["closed form"] = time.time() - _t
_t = time.time()
B.update(M.run(C0, ("split", "time", "grid"), DATA))
TIMES["uniform bed"] = time.time() - _t
_t = time.time()
B.update(M.run(C0, ("corner_column", "corner_table", "ratio", "roots"), DATA))
FOUR = (0, 0, 1, -1, 0, 0, 1, 0, 1)  # E_CO2 high, m_CO2 low, E_H2O high, V0 high, order of M.NAMES


def four_constants(cfg, signs):
    """Height shares in the column with the constants of ``signs`` at an end and the others printed."""
    r = M.study_corner_column(replace(cfg, corner_signs=signs))
    return {"four_height_uptake": r["corner_height_uptake"], "four_height_displacement": r["corner_height_displacement"]}


B.update(four_constants(C0, FOUR))
B.update(FEED)
TIMES["corner, ratio"] = time.time() - _t
assert abs(B["corner_height_uptake"] - B["table_worst_uptake"]) < 1e-5 and abs(B["corner_height_displacement"] - B["table_worst_displacement"]) < 1e-5
JAC = M.RinseColumn(C0, M.isotherm(C0), 1.6, 60, C0.D_z).jacobian_error()
assert JAC < 1e-4
print(f"check_jacobian on a smooth state that varies in every cell: largest relative mismatch below 1e-4 (here {JAC:.1e})")

CV = M.check_rows(C0, B["runs"])
_tab = load_data("check_values.csv", page=PAGE)
LEFT_OUT = {f"column_peak_{v.replace(' ', '_')}_Dz0.0006" for v in M.VARIANTS}
try:
    assert_check_values(CV, page=PAGE)
    raise RuntimeError("the four rows left out were expected to be missing")
except AssertionError as e:  # the helper lists every row that is missing or outside its rtol
    _lines = [q.strip() for q in str(e).splitlines()[1:]]
    if {q.removesuffix(": not computed") for q in _lines} != LEFT_OUT:
        raise
DEV = {n: CV[n] / v - 1 for n, v in zip(_tab.name, _tab.value) if n in CV}
print(f"check values: {len(DEV)} of {len(_tab)} rows computed and each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(DEV[n]) / r for n, r in zip(_tab.name, _tab.rtol) if n in DEV):.2f}); left out: the 4 column rows at 6e-4 m2/s")
B["c9_second_route"] = max(abs(v) for n, v in DEV.items() if n.startswith("column_"))

# %% [markdown]
# ## Results
#
# ### R1. The isotherm of 2014 is the one drawn in 2015

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
iso = M.isotherm(C0)
pp = np.linspace(0.005, 2.8, 300)
F2 = DATA["fig2"]
for sp_, a in (("CO2", ax[0]), ("H2O", ax[1])):
    for o_, c in zip(sorted(F2[F2.species == sp_].p_other_bar.unique()), ("C0", "C1", "C2")):
        q = F2[(F2.species == sp_) & (F2.p_other_bar == o_)]
        a.plot(q.p_bar[::4], q.q_mol_kg[::4], "o", ms=4, mfc="none", color=c)
        y_ = iso(pp, o_ / 10)[0] if sp_ == "CO2" else iso(o_ / 10, pp)[1]
        a.plot(pp * 10, y_, color=c, label=f"other gas at {o_:g} bar")
    a.set(xlabel=f"partial pressure of {sp_}, bar", ylabel="loading, mol/kg", title=f"{sp_}: Eqs. 4-8 (lines), Fig. 2 (every fourth vertex)")
    a.legend()
fig.tight_layout()
plt.show()

# %%
say("With Eqs. 7 and 8 of the 2014 paper and the nine constants moved within their printed rounding, the isotherm lies within <<a:.5f>> mol/kg of all <<n:.0f>> vertices of Fig. 2 (rms <<r:.5f>>), "
    "about the resolution of the drawing (0.0004 mol/kg). With the printed digits as they stand the largest gap is <<b:.3f>> mol/kg. Eq. 8 gives molar volumes of <<v1:.2f>> and <<v2:.2f>> cm³/mol; "
    "the 2014 paper prints 69 and 31 (p. 412).", a=B["c1_fig2_max"], n=B["c1_n"], r=B["c1_fig2_rms"], b=B["c1_printed_max"], v1=B["c1_vm_CO2"], v2=B["c1_vm_H2O"])
say("**A test on another figure.** The CO2 loading of Fig. 5e at 233 s, recomputed from Fig. 5d and 5f for z above 0.7 m (<<n:.0f>> vertices), has an rms gap of <<a:.4f>> mol/kg (CHOSEN limit 0.003). This test cannot see competition: with "
    "competition switched off in both loadings the gap is <<b:.4f>>.", n=B["c2_n"], a=B["c2_fig5e_rms"], b=B["c2_no_competition_rms"])
say("**The rate.** Table 2 F, with the slope of the isotherm at the particle state, turns the <<n:.0f>> symbols of Fig. 9 at the end of adsorption and of the rinse into $D_p$ between <<a:.2f>>e-7 and <<b:.2f>>e-7 m²/s. "
    "Within one step the largest is at most <<s:.3f>> times the smallest (CHOSEN limit 1.2), so one value, 6.5e-7, is used.", n=B["c3_n"], a=B["c3_Dp_min"], b=B["c3_Dp_max"], s=B["c3_spread"])

# %% [markdown]
# ### R2. Two causes, switched off one at a time
#
# | variant | steam lowers the CO2 loading | CO2 lowers the steam loading | steam is taken up |
# |---|---|---|---|
# | full | yes | yes | yes |
# | uptake only | no | yes | yes |
# | displacement only | yes | - | no |
# | no competition | no | no | yes |
#
# With neither cause (no uptake, and a CO2 loading that ignores steam) the gas behind the front equals the gas ahead: the rise is zero by construction. The variants are diagnostics, not thermodynamic models. A thermodynamic
# mixture isotherm needs $\partial q_1/\partial\ln p_2 = \partial q_2/\partial\ln p_1$; "no competition" meets this, the others do not, and the full isotherm of the paper does not either.

# %%
NAMES4 = ("full", "uptake only", "displacement only", "no competition")
KEYS = ("full", "uptake", "displacement", "none")
COL = dict(zip(KEYS, ("k", "C0", "C3", "C2")))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
yP = C0.y_plateau[0]
for i, k in enumerate(KEYS):
    ax[0].bar(i, B[f"front_{k}"] - yP, bottom=yP, color=COL[k])
    ax[0].text(i, B[f"front_{k}"] + 0.002, f"{B[f'front_{k}']:.4f}", ha="center")
ax[0].axhline(yP, color="0.4", ls="--")
ax[0].set_xticks(range(4), NAMES4, rotation=12)
ax[0].set(ylim=(0.23, 0.40), ylabel="CO$_2$ mole fraction", title="Behind the hydrogen front, closed form (dashed: ahead)")
_D = [0.0] + [1e4 * d for d in C0.sweep]
for k, n_ in list(zip(KEYS, NAMES4))[1:]:
    ax[1].plot(_D, [B[f"share_{k}"]] + [B[f"height_{k}_{d * 1e5:.0f}"] for d in C0.sweep], "o-", color=COL[k], label=f"{n_}, height")
    ax[1].plot(_D[1:], [B[f"extra_{k}_{d * 1e5:.0f}"] for d in C0.sweep], "s:", color=COL[k], mfc="none", label=f"{n_}, extra CO$_2$")
ax[1].set(xlabel="axial dispersion, 10$^{-4}$ m²/s (0: closed form)", ylabel="share of the full model", ylim=(0, 1.75), title="Share of the height and of the extra CO$_2$")
ax[1].legend(fontsize=8, ncol=2)
fig.tight_layout()
plt.show()

# %%
say("| CO2 fraction behind the front | full | uptake only | displacement only | no competition |\n|---|---|---|---|---|\n"
    "| closed form, from 0.2513 | <<f:.4f>> | <<u:.4f>> | <<d:.4f>> | <<n:.4f>> |\n| share of the rise | 1 | <<su:.3f>> | <<sd:.3f>> | <<sn:.3f>> |\n"
    "| share, printed digits | 1 | <<pu:.3f>> | <<pd:.3f>> | |",
    f=B["front_full"], u=B["front_uptake"], d=B["front_displacement"], n=B["front_none"], su=B["share_uptake"], sd=B["share_displacement"], sn=B["share_none"],
    pu=B["share_uptake_printed"], pd=B["share_displacement_printed"])
say("**Uptake alone gives <<u:.1f>> % of the rise and displacement alone <<d:.1f>> %.** The two add up to <<s:.3f>>, so at equilibrium the split hardly depends on which cause is removed first. At all 512 corners of the printed "
    "rounding the shares lie between <<a:.3f>> and <<b:.3f>> (uptake) and between <<c:.3f>> and <<e:.3f>> (displacement); at all 512 corners of the 90 % intervals between <<a9:.3f>> and <<b9:.3f>> and between <<c9:.3f>> and <<e9:.3f>>. "
    "At each of the 1024 corners uptake alone gives the larger share, by at least <<o:.3f>>, and the scan of the front condition from the plateau to 0.95 found one root.",
    u=100 * B["share_uptake"], d=100 * B["share_displacement"], s=B["share_sum"], a=LOW(B["uptake_round_min"]), b=HIGH(B["uptake_round_max"]), c=LOW(B["displacement_round_min"]), e=HIGH(B["displacement_round_max"]),
    a9=LOW(B["uptake_interval_min"]), b9=HIGH(B["uptake_interval_max"]), c9=LOW(B["displacement_interval_min"]), e9=HIGH(B["displacement_interval_max"]), o=LOW(min(B["order_round"], B["order_interval"])))
say("**Why uptake matters so much here.** Over the front the molar flow doubles (<<g:.3f>> times larger behind it), because the sorbent takes up both gases. The CO2 loading does not fall there but rises, from <<qa:.3f>> to <<qb:.3f>> mol/kg, "
    "while the steam loading rises from <<wa:.3f>> to <<wb:.3f>>. The figure shows the same: at 233 s the largest CO2 loading of Fig. 5e is <<dq:.3f>> mol/kg, against <<dp:.3f>> on the plateau. The CO2 desorbs further back, where the gas turns to pure steam.",
    g=B["flow_ratio"], qa=B["q1_ahead"], qb=B["q1_behind"], wa=B["q2_ahead"], wb=B["q2_behind"], dq=B["drawn_q1_peak"], dp=B["drawn_q1_plateau"])
say("**With no competition at all the rise would be larger**, <<n:.2f>> times the full one: CO2 also lowers the steam loading, and that reduces the uptake of steam. The 2014 paper says that \"the impact of CO2 on the capacity for H2O is much "
    "stronger than vice versa\" (p. 412). The split agrees with that remark; the remark is not about the peak, which that paper does not mention. The mismatch of the full isotherm with the thermodynamic condition: behind the front "
    "$\\partial q_1/\\partial\\ln p_2$ = <<x:.3f>> and $\\partial q_2/\\partial\\ln p_1$ = <<y:.3f>> mol/kg (with the printed digits of the constants <<xp:.3f>> and <<yp:.3f>>).", n=B["share_none"], x=B["slope_12"], y=B["slope_21"],
    xp=B["slope_12_printed"], yp=B["slope_21_printed"])
say("**Basis.** The rise is in the mole fraction of the whole gas, as the paper draws it. As a fraction of CO2 plus steam only, CO2 falls at the front, from <<a:.3f>> to <<b:.3f>>: hydrogen and the other gases are gone there.", a=B["dry_basis_ahead"], b=B["front_full"])

# %% [markdown]
# ### R3. The column
#
# **Against Fig. 5d-f.** The run starts from the profiles drawn at 156 s, on the paper's 200 cells over 12.2 m, with 200 steps and no extrapolation in time. It is scored between 0.08 and 1 m, the part of the bed that the rinse changes. The score adds the rms gaps of the three
# curves, each divided by a CHOSEN size (0.25, 0.85 and 0.75 mol/kg).

# %%
_t = time.time()
START = M.start_from_figure(C0, DATA["fig5"], 200)
SCAN = (2.8e-5, 2.3e-4, 5e-4, 7e-4, 8e-4, 1.05e-3)
FIG = {D: M.study_figure(C0, DATA, D_z=D, start=START) for D in SCAN}
ALT = M.study_figure(replace(C0, D_p=C0.D_p / 2), DATA, D_z=6e-4, start=START)
TIMES["Fig. 5"] = time.time() - _t
print("D_z, m2/s   score 194 s  score 233 s   rms at 233 s: y, q_CO2, q_H2O (limits 0.008, 0.015, 0.010)   peak at 233 s")
for D, r in FIG.items():
    print(f"  {D:8.2e} {r['score_194']:10.4f} {r['score_233']:12.4f}   {r['c4_y_233']:12.4f} {r['c4_qc_233']:8.4f} {r['c4_qw_233']:8.4f} {r['fig_peak_233']:40.4f}")
F0 = FIG[C0.D_z]
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9))
for a, (nm, pn, yl) in zip(ax, (("y", "d", "CO$_2$ mole fraction"), ("qc", "e", "CO$_2$ loading, mol/kg"), ("qw", "f", "H$_2$O loading, mol/kg"))):
    for t_, c in ((156, "0.5"), (194, "C0"), (233, "C3")):
        z_, v_ = M.drawn(DATA["fig5"], pn, t_)
        a.plot(z_[z_ < 1.3], v_[z_ < 1.3], "o", ms=4, mfc="none", color=c, label=f"Fig. 5{pn}, {t_} s")
        if t_ > 156:
            a.plot(F0["z"][F0["z"] < 1.3], F0["profiles"][t_, nm][F0["z"] < 1.3], color=c, label=f"page, {t_} s")
    a.set(xlabel="z, m", ylabel=yl)
ax[1].legend(fontsize=8)
fig.suptitle("The rinse from the drawn start, $D_z$ = 7e-4 m²/s")
fig.tight_layout()
plt.show()

# %%
B.update({k: F0[k] for k in ("c4_y_233", "c4_qc_233", "c4_qw_233", "c4_y_194", "c4_qc_194", "c4_qw_194")})
B.update(c4_peak_gap=B["drawn_peak"] - F0["fig_peak_233"], c4_peak=F0["fig_peak_233"], c4_qw_80=FIG[8e-4]["c4_qw_233"], alt_score=ALT["score_194"] + ALT["score_233"],
         score_194_70=F0["score_194"], score_194_80=FIG[8e-4]["score_194"], score_233_70=F0["score_233"], score_233_80=FIG[8e-4]["score_233"])
BEST = {t_: min(FIG, key=lambda D: FIG[D][f"score_{t_}"]) for t_ in (194, 233)}
assert BEST == {194: 8e-4, 233: 7e-4}, "the text below names the best values of the scan"
say("With $D_z$ = 7e-4 m²/s the rms gaps at 233 s are <<a:.4f>> (CO2 fraction), <<b:.4f>> and <<c:.4f>> mol/kg (CO2 and steam loading), within the CHOSEN limits 0.008, 0.015 and 0.010. The peak is <<p:.4f>>, <<g:.4f>> below the drawn <<d:.4f>>. "
    "The error of 200 time steps is much smaller: about <<e:.4f>> in the peak (Validation).", a=B["c4_y_233"], b=B["c4_qc_233"], c=B["c4_qw_233"], p=B["c4_peak"], g=B["c4_peak_gap"], d=B["drawn_peak"], e=B["time_error"])
y70, y80 = B["score_194_70"] + B["score_233_70"], B["score_194_80"] + B["score_233_80"]
assert abs(y70 - y80) < 5e-4 and B["alt_score"] < y70 and B["c4_qw_80"] > 0.010 and C0.D_p / 2 < 1e-7 * B["c3_Dp_min"]
say("**How $D_z$ was chosen, and what the figure does not fix.** Of the six values scanned the lowest score at 194 s is at 8e-4 m²/s (<<s8:.4f>>, against <<s7:.4f>> at 7e-4), and at 233 s at 7e-4 (<<t7:.4f>>, against <<t8:.4f>>). So 7e-4 is CHOSEN as a compromise between the "
    "two times, and the 233 s curves are no blind test of it. On the two times together 7e-4 and 8e-4 score the same (<<y7:.4f>> and <<y8:.4f>>); 7e-4 is kept because at 8e-4 the steam loading at 233 s misses its limit (<<q:.4f>> against 0.010). $D_z$ and $D_p$ also trade off: "
    "with $D_p$ halved, 6e-4 m²/s scores <<x:.4f>> on the two times together, lower than the page's pair, but the symbols of Fig. 9 give the larger $D_p$.",
    s8=B["score_194_80"], s7=B["score_194_70"], t7=B["score_233_70"], t8=B["score_233_80"], y7=y70, y8=y80, q=B["c4_qw_80"], x=B["alt_score"])
say("A dispersion of this size is plausible. Ruthven (1984, Eq. 7.11, p. 213) gives, after Wakao, a limiting expression for particles with a rectangular isotherm; at the rinse velocity it gives <<a:.1f>>e-4 m²/s for CO2 in steam and <<b:.1f>>e-4 for steam in hydrogen "
    "(molecular diffusivities by the method of Fuller, general knowledge). These two values bound the sweep below. The 2015 paper lists this book among its sources for constitutive equations (p. 221), but does not print a $D_z$ or name a formula for it.", a=B["wakao_low"], b=B["wakao_high"])

# %% [markdown]
# **The split in the dispersed column.** Runs on a uniform bed of 1.6 m, 77.8 s of rinse; the split starts from that uniform bed, not from the profiles drawn in Fig. 5. "Height" is the largest CO2 fraction minus the start value; "extra CO2" is the integral of the rise along the bed gas.

# %%
print("D_z, m2/s   peak (full)   share of the height: uptake, displacement, no competition   share of the extra CO2: the same")
for D in C0.sweep:
    t_ = f"{D * 1e5:.0f}"
    print(f"  {D:8.1e} {B['peak_' + t_]:11.4f}" + "".join(f"{B[f'height_{k}_{t_}']:14.3f}" for k in KEYS[1:]) + "      " + "".join(f"{B[f'extra_{k}_{t_}']:12.3f}" for k in KEYS[1:]))
fig, ax = plt.subplots(figsize=(7, 4))
for k, n_ in zip(KEYS, NAMES4):
    r = B["runs"][C0.D_z, k]
    ax.plot(r["z"], r["y"], color=COL[k], label=n_)
ax.set(xlabel="z, m", ylabel="CO$_2$ mole fraction", title="End of the rinse, uniform start, $D_z$ = 7e-4 m²/s", ylim=(0.15, 0.30))
ax.legend()
fig.tight_layout()
plt.show()

# %%
say("**At each of the three dispersions uptake alone gives the higher peak**: <<u1:.1f>> to <<u2:.1f>> % of the height, against <<d1:.1f>> to <<d2:.1f>> % for displacement alone (smallest difference <<o:.3f>>). The two shares now add up "
    "to more than 100 %, <<s1:.2f>>, <<s2:.2f>> and <<s3:.2f>> from the lowest to the highest dispersion, against <<s0:.2f>> without dispersion. The share depends on the order in which the causes are removed: at 7e-4 m²/s uptake gives <<a:.0f>> % when added first and <<b:.0f>> % when removed first. "
    "A probable reason is that the rinse is too short for a flat zone behind the front, so that removing one cause also changes the width and position of the front that the other acts on.",
    u1=100 * LOW(min(B[f"height_uptake_{t_}"] for t_ in (23, 70, 87))), u2=100 * HIGH(max(B[f"height_uptake_{t_}"] for t_ in (23, 70, 87))),
    d1=100 * LOW(min(B[f"height_displacement_{t_}"] for t_ in (23, 70, 87))), d2=100 * HIGH(max(B[f"height_displacement_{t_}"] for t_ in (23, 70, 87))), o=LOW(B["c8_order"]),
    s1=B["height_uptake_23"] + B["height_displacement_23"], s2=B["height_uptake_70"] + B["height_displacement_70"], s3=B["height_uptake_87"] + B["height_displacement_87"], s0=B["share_sum"],
    a=100 * B["height_uptake_70"], b=100 * (1 - B["height_displacement_70"]))
P_CORNER = chi2.sf(9 * norm.ppf(0.95) ** 2, 9)  # each constant at 1.645 standard deviations, the end of a 90 % interval
assert chi2.cdf(4 * norm.ppf(0.95) ** 2, 9) < 0.90  # four constants at 1.645 standard deviations, the other five at zero
say("**This order holds for the page's isotherm constants, not over all of their 90 % intervals.** At the corner with $q^s$, $m_{CO_2}$ and $K_{H_2O}$ low and the other six constants high, uptake alone gives <<cu:.0f>> % of the height and displacement alone <<cd:.0f>> %, "
    "at 7e-4 m²/s. Of the <<n:.0f>> corners, each computed in the column, <<r:.0f>> reverse the order, this one by the most. The closed form keeps the order at all of them. A corner puts all nine constants at an end of their intervals at once. With independent normal errors the probability of lying farther out than a corner is <<pc:.4f>>, but a reversal does not need a corner: with $E_{H_2O}$, $V_0$ and $E_{CO_2}$ high, $m_{CO_2}$ low and the other five at their printed values, uptake alone gives <<fu:.0f>> % and displacement alone <<fd:.0f>> %, and for independent normal errors that point lies inside the joint 90 % region. Table 4 prints no correlations. "
    "The count comes from a table computed offline with the page's column (`data/corner_table.csv`); the page runs the worst corner itself. Any row can be repeated with `M.study_corner_column(replace(C0, corner_signs=(...)))`, nine signs in the order of `M.NAMES` (+1 for a `+` in the table, -1 for a `-`); rows with 50 cells per metre also need `cells_per_m=50, extrapolate=False`.",
    cu=100 * B["corner_height_uptake"], cd=100 * B["corner_height_displacement"], n=len(DATA["corners"]), r=B["corners_reversed"], pc=P_CORNER,
    fu=100 * B["four_height_uptake"], fd=100 * B["four_height_displacement"])
say("**The amount of extra CO2 does not separate the causes.** At 7e-4 m²/s uptake alone gives <<a:.1f>> % of it and displacement alone <<b:.1f>> %. Without steam uptake the hump is lower but wider: no flow is lost to the sorbent, so the hydrogen front moves about twice as fast. The statement of this page is about the height.",
    a=100 * B["extra_uptake_70"], b=100 * B["extra_displacement_70"])

# %% [markdown]
# ## Validation
#
# The closed form and the column are two routes to the same number when the column is brought to local equilibrium: no dispersion and a particle rate 40 times faster, 200 cells on 1 m, 200 steps, read at z = 0.25 m.

# %%
_t = time.time()
B.update(M.study_equilibrium(C0))
TIMES["equilibrium"] = time.time() - _t
say("| variant | column minus closed form, absolute gap | window 2e-4 |\n|---|---|---|\n| full | <<a:.1e>> | met |\n| uptake only | <<b:.1e>> | met |\n| displacement only | <<c:.2e>> | **missed** |\n| no competition | <<d:.1e>> | met |\n\n"
    "Three of the four gaps are within the window that was set before this run; the one for displacement only is not. With 400 steps it is <<e:.2e>>, it falls with the time step.", a=B["c6_full"], b=B["c6_uptake"], c=B["c6_displacement"], d=B["c6_none"], e=B["c6_displacement_fine"])
assert max(B["c6_full"], B["c6_uptake"], B["c6_none"]) < 2e-4 < B["c6_displacement"]
_a, _b, _c = B["time_ladder"]
say("**Time step.** At the baseline (full, 7e-4 m²/s, 100 cells per metre) the peak is <<a:.6f>>, <<b:.6f>> and <<c:.6f>> with 100, 200 and 400 steps. The observed order in time from these three levels (self-convergence) is <<o:.3f>>, in the window 0.9 to 1.1 for a first-order method. "
    "The extrapolated value <<x:.6f>> can be compared with the second route, central differences and a variable-order integrator: over the 12 column rows of the check table the largest relative difference is <<g:.1e>>.", a=_a, b=_b, c=_c, o=B["time_order"], x=B["peak_70"], g=B["c9_second_route"])
_a, _b, _c = B["grid_ladder"]
say("**Grid.** With 100 steps the same peak is <<a:.6f>>, <<b:.6f>> and <<c:.6f>> on 50, 100 and 200 cells per metre. The change from 50 to 100 is <<d:.1e>> (CHOSEN limit 6e-4) and from 100 to 200 <<e:.1e>>.", a=_a, b=_b, c=_c, d=B["c9_grid"], e=B["grid_100_200"])
say("**Balance (an identity of the scheme, it tests the coding only).** CO2 and steam in, minus out, minus stored, close to below 1e-9 of the inventory in each of the 24 runs of the split (here <<g:.0e>>).", g=B["c13_balance"])
_t = time.time()
B.update(M.study_rinse_2014(C0))
TIMES["rinse of 2014"] = time.time() - _t
say("**A measured rinse (2014, Fig. 8a, p. 413).** At the conditions printed for that test (pp. 409-410: bed at 17 % CO2 and 25 % steam in nitrogen, 27 bar, 400 °C, 30 slpm of steam, 6 m by 38 mm) and with this page's isotherm, $D_p$ and $D_z$, "
    "the column releases <<a:.2f>> mol of dry gas in <<t:.0f>> s, the end of the rinse as drawn, and <<b:.2f>> mol if steam is not taken up. Measured were about 1.2 mol; the curve of the authors' model gives about 0.2 mol (both read from the figure). "
    "The equations and constants used here therefore do not give the large gap of that curve; its cause is not established. This compares the gas that leaves, not the shares of the peak.",
    a=B["rinse_2014"], b=B["rinse_2014_no_uptake"], t=C0.rinse_2014_time)

# %% [markdown]
# ### Claims and break table
#
# Each number above is registered with its check. Every limit marked chosen was set with planning values known, so a pass shows consistency with the plan, not a blind prediction. The break table puts in one defect or one competing reading at a time. Rows on the
# column that say "100 steps" are not extrapolated in time; their effect is much larger than the time error of about 0.3 %.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("c1_fig2_max", "bound", dict(max=0.002, basis=CH, note="mol/kg, 443 DIGITISED vertices of Fig. 2")),
    ("c1_fig2_rms", "value", V(1e-3)), ("c1_printed_max", "value", V(1e-4)), ("c1_vm_CO2", "value", V(1e-6)), ("c1_vm_H2O", "value", V(1e-6)),
    ("c2_fig5e_rms", "bound", dict(max=0.003, basis=CH, note="mol/kg, DIGITISED Fig. 5e at 233 s, z above 0.7 m")), ("c2_no_competition_rms", "value", V(1e-3)),
    ("c3_spread", "bound", dict(max=1.2, basis=CH, note="largest over smallest D_p within a step, DIGITISED Fig. 9")), ("c3_Dp_min", "value", V(1e-4)), ("c3_Dp_max", "value", V(1e-4)),
    *[(f"front_{k}", "value", V(1e-6)) for k in KEYS],
    ("share_uptake", "bound", dict(min=0.5, max=1.0, basis=CH, note="most of the rise; closed form")), ("share_displacement", "bound", dict(max=0.5, basis=CH, note="closed form")),
    ("share_none", "value", V(1e-5)), ("share_sum", "value", V(1e-5)), ("share_uptake_printed", "value", V(1e-5)), ("share_displacement_printed", "value", V(1e-5)),
    ("uptake_interval_min", "bound", dict(min=0.5, basis=CH, note="512 corners of the 90 % intervals")), ("displacement_interval_max", "bound", dict(max=0.5, basis=CH, note="512 corners of the 90 % intervals")),
    ("order_interval", "bound", dict(min=0.0, basis=CH, note="uptake minus displacement, 512 corners of the 90 % intervals")), ("order_round", "bound", dict(min=0.0, basis=CH, note="the same, printed rounding")),
    *[(k, "value", V(1e-5)) for k in ("uptake_interval_max", "displacement_interval_min", "uptake_round_min", "uptake_round_max", "displacement_round_min", "displacement_round_max")],
    *[(k, "value", V(1e-5)) for k in ("q1_ahead", "q1_behind", "q2_ahead", "q2_behind", "flow_ratio", "dry_basis_ahead", "slope_12", "slope_21")],
    *[(k, "value", V(1e-5)) for k in ("drawn_y_plateau", "drawn_q1_plateau", "drawn_xw_plateau", "drawn_peak", "drawn_q1_peak", "wakao_low", "wakao_high")],
    ("c4_y_233", "bound", dict(max=0.008, basis=CH, note="rms, DIGITISED Fig. 5d, z 0.08 to 1 m")), ("c4_qc_233", "bound", dict(max=0.015, basis=CH, note="mol/kg, Fig. 5e")), ("c4_qw_233", "bound", dict(max=0.010, basis=CH, note="mol/kg, Fig. 5f")),
    *[(k, "value", V(1e-3)) for k in ("c4_qw_80", "c4_peak", "c4_peak_gap", "score_194_70", "score_194_80", "score_233_70", "score_233_80", "alt_score")],
    *[(f"peak_{t_}", "value", V(1e-4)) for t_ in (23, 70, 87)],
    *[(f"{m_}_{k}_{t_}", "value", V(5e-4)) for m_ in ("height", "extra") for k in KEYS[1:] for t_ in (23, 70, 87)],
    ("c8_order", "bound", dict(min=0.0, basis=CH, note="height share of uptake minus displacement, least of three dispersions")),
    ("c6_full", "bound", dict(max=2e-4, basis=CH, note="column at local equilibrium against the closed form")), ("c6_uptake", "bound", dict(max=2e-4, basis=CH, note="the same")), ("c6_none", "bound", dict(max=2e-4, basis=CH, note="the same")),
    ("c6_displacement", "value", dict(rtol=1e-2, note="MISSES the window 2e-4 of the other three")), ("c6_displacement_fine", "value", dict(rtol=1e-2, note="with 400 steps")),
    ("time_order", "bound", dict(min=0.9, max=1.1, basis="theory", note="backward Euler; self-convergence, 100, 200, 400 steps")), ("time_error", "value", V(1e-2)),
    ("c9_grid", "bound", dict(max=6e-4, basis=CH, note="50 to 100 cells per m")), ("grid_100_200", "value", V(1e-1)),
    ("c9_second_route", "bound", dict(max=1e-3, basis=CH, note="12 column rows of the check table, relative")),
    *[(k, "value", V(5e-4)) for k in ("corner_height_uptake", "corner_height_displacement")],
    *[(k, "value", V(5e-4)) for k in ("four_height_uptake", "four_height_displacement")],
    *[(k, "value", V(5e-3)) for k in ("rinse_2014", "rinse_2014_no_uptake")],
    ("corners_reversed", "value", V(1e-9)), ("rise_ratio", "value", V(1e-3)), ("front_roots_low_steam", "value", V(1e-9)),
    *[(k, "value", V(1e-5)) for k in ("co2_stored", "carbon_fed", "slope_12_printed", "slope_21_printed")],
    ("c13_balance", "bound", dict(max=1e-9, basis="identity", note="CO2 and H2O, relative to the inventory")),
]
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, float(B[name]), **opt)
for lit, name in (("0.251", "drawn_y_plateau"), ("0.353", "front_full"), ("81 %", "share_uptake"), ("20 %", "share_displacement"), ("69 %", "uptake_interval_min"), ("99.3 %", "uptake_interval_max"),
                  ("3 %", "displacement_interval_min"), ("32 %", "displacement_interval_max"), ("74 %", "height_uptake_70"), ("41 %", "height_displacement_70"), ("59 %", "corner_height_uptake"), ("69 %", "corner_height_displacement"), ("0.287", "drawn_peak")):
    claims.says(lit, name)

# %%
_t = time.time()
SHORT = replace(C0, sweep=(C0.D_z,), extrapolate=False)


def from_scan(pairs):
    """Claim values when the run of one dispersion stands in for another."""
    out = {}
    for tag, D in pairs:
        r = FIG[D]
        if tag == 70:
            out.update({k: r[k] for k in ("c4_y_233", "c4_qc_233", "c4_qw_233")}, c4_peak=r["fig_peak_233"], c4_peak_gap=B["drawn_peak"] - r["fig_peak_233"])
        else:
            out["c4_qw_80"] = r["c4_qw_233"]
        out.update({f"score_194_{tag}": r["score_194"], f"score_233_{tag}": r["score_233"]})
    return out


def second_route(cfg):
    """Relative gap of the baseline peak to its check row."""
    return {"c9_second_route": abs(M.rinse(cfg, "full", cfg.D_z)["peak"] / float(_tab.set_index("name").value["column_peak_full_Dz0.0007"]) - 1)}


ROWS = [  # (label, study that returns claim values)
    ("Eq. 7 with exponent 1 instead of 2", lambda: M.study_isotherm(replace(C0, p0_exponent=1.0), DATA)),
    ("Eq. 8 with exponent 0 instead of 0.6", lambda: M.study_isotherm(replace(C0, vm_exponent=0.0), DATA)),
    ("n fixed at 1.7, the other eight constants refitted", lambda: M.study_isotherm(replace(C0, consts=M.refit_fig2(C0, DATA["fig2"], 1.7)[0]), DATA)),
    ("Fig. 5e recomputed at 22 bar", lambda: M.study_isotherm(replace(C0, test_pressure=2.2), DATA)),
    ("k_LDF with the secant q/c instead of the slope", lambda: M.study_isotherm(replace(C0, slope="secant"), DATA)),
    ("rinse at 20 bar in the closed form", lambda: M.run(replace(C0, p=2.0), ("front", "corners", "wakao"), DATA)),
    ("plateau (0.20, 0.30) instead of the drawn one", lambda: M.study_front(replace(C0, y_plateau=(0.20, 0.30)))),
    ("uptake-only run with steam on the surface sites only", lambda: M.run(replace(C0, uptake_variant="surface steam"), ("front", "corners"), DATA)),
    ("the two switches exchanged", lambda: M.run(replace(C0, uptake_variant="displacement only", displacement_variant="uptake only"), ("front", "corners", "split"), DATA)),
    ("Fig. 5 read at 194 s and, for the plateau, at 5 m", lambda: M.study_drawn(replace(C0, figure_time=194, plateau_z=5.0), DATA)),
    ("sensitivity: Fig. 5 run with D_z = 2.8e-5", lambda: from_scan([(70, 2.8e-5), (80, 2.8e-5)])),
    ("sensitivity: the page's D_p and D_z in place of the alternative pair", lambda: {"alt_score": FIG[7e-4]["score_194"] + FIG[7e-4]["score_233"]}),
    ("dispersions mixed up: 7e-4, 2.3e-4, 7e-4 solved for 2.3e-4, 7e-4, 8.7e-4", lambda: M.study_split(replace(C0, sweep_solved=(7e-4, 2.3e-4, 7e-4)))),
    ("column route only: 20 bar (100 steps)", lambda: M.study_equilibrium(replace(C0, column_pressure=2.0, equilibrium_steps=100))),
    ("last level of the time ladder with 250 steps, not 400", lambda: M.study_time(replace(C0, last_ladder_steps=250))),
    ("sensitivity: grid ladder with D_z = 2.8e-5 (100 steps)", lambda: M.study_grid(replace(C0, D_z=2.8e-5))),
    ("sensitivity: page's column only with D_p doubled", lambda: second_route(replace(C0, D_p=2 * C0.D_p))),
    ("sensitivity: worst corner replaced by the page constants", lambda: M.study_corner_column(replace(C0, corner_at_page=True))),
    ("sensitivity: the four-constant reversal with E_H2O at its printed value (100 steps)", lambda: four_constants(replace(C0, extrapolate=False), (0, 0, 1, -1, 0, 0, 0, 0, 1))),
    ("slpm of the measured rinse taken at 20 °C instead of 0 °C", lambda: M.study_rinse_2014(replace(C0, rinse_2014_slpm_T=293.15))),
    ("run of the measured rinse without steam uptake", lambda: M.study_rinse_2014(replace(C0, rinse_2014_variant="displacement only"))),
    ("corner table read with the two shares exchanged", lambda: M.study_corner_table(replace(C0, table_exchanged=True), DATA)),
    ("sensitivity: ratio of the rises against the column at D_z = 2.8e-5", lambda: M.study_ratio(replace(SHORT, D_z=2.8e-5))),
    ("sensitivity: roots counted with 10 % steam ahead", lambda: M.study_roots(replace(C0, roots_plateau=(0.25, 0.10)))),
    ("feed split over the two columns that adsorb", lambda: M.study_feed(replace(C0, columns_fed=2), DATA)),
    ("stored CO2 without the gas in bed and pores", lambda: M.study_feed(replace(C0, store_gas=False), DATA)),
    ("outlet flux of the old time level in the balance (100 steps)", lambda: {"c13_balance": M.rinse(replace(SHORT, old_outlet=True), "full", C0.D_z)["gap"]}),
]
claims.define_rows([r_ for r_, _ in ROWS])
BREAK = []
for row, study in ROWS:
    Db = study()
    for name, kind, opt in SPEC:
        if name in Db:
            BREAK.append((row, name, float(Db[name]), claims.breaks(row, name, float(Db[name]))))
TIMES["break table"] = time.time() - _t
print(f"{'injected defect or competing reading':<74} {'failed':>6}  examples (claim: value with the defect)")
for r_, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<74} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That displacement plays no part, or that the paper is wrong to name it. Which dispersion, scheme details or isotherm digits the authors used. That "uptake only" or "no competition" is a real isotherm. Anything about capture ratio, purity,
# steam demand or the other steps of the cycle, or about agreement with experiments. That CO2 is displaced nowhere: it desorbs behind the peak.

# %% [markdown]
# ## What pymrm adds
#
# The message at equilibrium needs only the closed form, a scalar root. pymrm adds the column with a finite rate and dispersion: a bulk separation in which the flow is an unknown, two competing sorbates and the gas in bed and particles, in
# one Newton system. That column shows what the closed form cannot: dispersion lowers the peak, makes the two shares overlap, and the amount of extra CO2 does not follow the height. The separation of the two causes and the closed form are not in the two papers read for this page.
# The page simulates one rinse step, not the cycle.

# %% [markdown]
# ## Reuse

# %%
say("- **The level that a long rinse approaches, for another sorbent, pressure or feed:** `front_gas(loads, (y1, y2), p)` takes any function `loads(p1, p2)` that returns two loadings (pressures in MPa), first the gas of the peak, second the rinse gas; `y1` and `y2` are their fractions ahead. In the other order the function can return the fraction of the rinse gas instead, without an error. The conditions are those stated under "
    "\"The published model\": two adsorbed gases of which one is the pure rinse gas, other gases that are not adsorbed, constant pressure and temperature, no reaction, local equilibrium, no dispersion, and enough rinse gas for a zone of constant "
    "composition behind the front. It is not an estimate of the peak of a short rinse: Case 1 does not meet the last condition, and there the closed form gives <<r:.2f>> times the rise of the column at 7e-4 m²/s. The function stops with an error unless it finds "
    "exactly one root below 0.95 (with less than 5 % rinse gas ahead the level itself can lie above 0.95); with this isotherm that happens at <<p:.0f>> bar when the gas ahead has <<a:.0f>> % CO2 and <<b:.0f>> % steam or less.\n"
    "- **To see which cause matters for your isotherm**, compute the variants: `Isotherm(..., variant=...)`, or the same switches in your own function.\n"
    "- **With dispersion and a finite rate** use `RinseColumn(cfg, loads, length, cells, D_z)`. Put your pressure, temperature, bed and particle data in `Config`, and set the rinse flow yourself with `column.u_in` (superficial velocity at the inlet, m/s); otherwise it follows from the feed and steam-to-carbon values in `Config`, by default those of Case 1. Extrapolate in the time step, or take small steps: backward Euler is first order.\n"
    "- **Related pages:** `I1.9` (the equilibrium of sorption-enhanced reforming, without a column), `J1.11` (a pressure-swing cycle), `J1.12` (the purge of a thermal-swing adsorber), `J1.9` (fronts of several adsorbed components at constant velocity), "
    "`J1.5` (the linear driving force).", r=B["rise_ratio"], p=10 * C0.p, a=100 * C0.roots_plateau[0], b=100 * C0.roots_plateau[1])

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# title: "N2 beside CO2 on zeolite 13X: the helium sweep of a desorption test as its flow meter"
# description: "With the loadings printed for zeolite 13X, the N2 held beside CO2 is worth less than the error of one flow controller in a breakthrough test. The page reads it from four published desorption curves instead, with the helium sweep as flow standard, and tests that on three curves of N2 alone, where it reads 11 to 23 % above Table 1 and level with or below the static N2 loadings that the authors print in their supplement."
# categories: [sec:J, struct:S4, struct:S5, struct:S10, tier:T2, data:tier4]
# date: 2026-12-28
# ---
#
# # N2 beside CO2 on zeolite 13X: the helium sweep of a desorption test as its flow meter
#
# **Catalog ID:** `J1.20` · **Structures:** `S4`, `S5`, `S10` · **Tier:** T2
#
# Zeolite 13X is a porous solid that takes up much CO2 and little N2, and serves to separate the two. Its
# *loading* is the amount of a gas that it holds, in mol per kg, measured on a small packed bed. In a *breakthrough* test
# a clean bed is fed with the mixture until the outlet equals the feed; in a *desorption* test the full bed is swept with
# a gas that is not held, here helium. The *selectivity* is the loading ratio CO2 to N2 divided by the ratio of their
# fractions in the gas.
#
# **When one gas is held much more strongly than the other, a breakthrough test weighs the weakly held gas badly: its
# loading is the small difference between what went in and what came out.**
# Wilkins and Rajendran (2019) explain this for CO2 and N2 on zeolite 13X and sweep the full bed with helium instead; with
# the loadings they print, all the N2 held beside CO2, spread over the time in which the CO2 fills the bed, is worth a flow of
# at most 1.2 cm3/min (at 0 °C and 1 atm), and each of their flow controllers is good to 2.
# If the gas that filled the bed contains helium, the ratio of N2 to helium at the outlet can stand in for the outlet
# flow meter, given the sweep flow, the gas volume of the bed with its pores and a model of the helium that stays in it.
# Read this way, their four curves with half helium give 1.1 to 1.8 times the printed N2 loading in the two runs with
# least CO2 and 0.5 to 0.7 times in the other two, inside the wide printed 95 % intervals, though not for every reading
# of the pore volume, the delay and the flow that the paper leaves open.
# On three curves of N2 alone the same balance, corrected for a warm bed, reads 11 % to 23 % above the loadings that the authors took
# from these runs (Table 1), and 0.93 to 1.00 times the loadings that they measured without flow by dosing gas, or 0.79 to 0.96 times
# those by weighing (supplement, N2 in the pores added), so the four loadings are a rough check of the table, not better values.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.31.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J1.20-helium-sweep-n2-loading-13x"  # equals the page directory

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
# Imports. pymrm (in model.py): ConvFluxTVD, the convection, gradient and divergence operators, NumJac, newton and
# the checks. numpy and scipy: quadrature, one spline and a bounded minimum.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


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
# To design a process that takes CO2 out of flue gas one must know how much N2 the solid still holds beside the CO2.
# Wilkins and Rajendran measured it on zeolite 13X in a bed of 23 g. In the breakthrough tests with CO2 and N2 the
# CO2 loading came out well, but the N2 loading came out negative; Table 1 prints it as [0]. The authors name the
# accuracies of the flow controllers (±2 sccm), the flow meter (±1 sccm) and the calibrator (±2 ccm), and as the
# largest cause the error that accumulates between the early breakthrough of N2 and the late one of CO2
# (p. 123). They add that this happens when the competition is very strong, and not with two gases of
# comparable affinity, where the selectivity was 1.5 (p. 124). Their remedy is desorption into 50 cm3/min of helium,
# after saturation with a mixture (p. 124), and they find the resulting N2 loadings
# physically realistic, reliable, and comparing well with those of Hefti et al. (2015) (p. 125; that paper was not read for this page).
#
# **Credit.** That a breakthrough fails for N2 because its loading is the small difference of two similar amounts and errors of flow and
# composition accumulate (Fig. 2a, p. 121; p. 123: "the areas A and B can be very similar"), that this happens when the competition is
# very strong (p. 124), that a desorption should avoid it because the N2 leaves "in a short time that prevents the
# accumulation of error" (their hypothesis, p. 124), and that the lines of one isotherm (UES, below) match the desorption
# curves (p. 129) is the authors'. The page adds the factor 1/selectivity, the
# helium balance, its test on the single-gas curves, and the four loadings read from the curves. An inert gas as internal
# standard is common practice, not new.

# %% [markdown]
# ## The published model
#
# **Column (Eqs. 1 to 11, pp. 119 and 120).** Gas flows with axial dispersion through a bed of spheres. With $c = P/(RT)$, mole
# fractions $y_i$, loadings $q_i$ in mol/kg, void fraction $\varepsilon$ and particle density $\rho_p$,
#
# $$\frac{\partial (c y_i)}{\partial t} = \frac{\partial}{\partial z}\left(c D_L \frac{\partial y_i}{\partial z} - v c y_i\right)
#   - \frac{1-\varepsilon}{\varepsilon}\rho_p\frac{\partial q_i}{\partial t}, \qquad
#   \frac{\partial c}{\partial t} = -\frac{\partial (v c)}{\partial z} - \frac{1-\varepsilon}{\varepsilon}\rho_p\sum_i\frac{\partial q_i}{\partial t},$$
#
# $$\frac{\partial q_i}{\partial t} = k_i (q_i^* - q_i), \qquad k_i = \frac{15\,\varepsilon_p D_m}{\tau r_p^2}\,\frac{c_i}{\rho_p q_i^*},
#   \qquad D_L = 0.7 D_m + v r_p .$$
#
# The bed exchanges heat with the steel wall, and the wall with the room (Eqs. 9 and 10). The heat of adsorption of CO2 is
# $50\,907 - 5156\,q_{CO_2}$ J/mol (Eq. 18, p. 121).
#
# **Isotherm (Eqs. 19 to 21, p. 126).** Two kinds of sites, b and d, on which CO2 (1) and N2 (2) compete:
#
# $$q_i^* = \frac{q_{b,i}^{sat} b_i c_i}{1 + b_1 c_1 + b_2 c_2} + \frac{q_{d,i}^{sat} d_i c_i}{1 + d_1 c_1 + d_2 c_2},
#   \qquad b_i = b_{0,i}\,e^{-\Delta U_{b,i}/(RT)}, \quad d_i = d_{0,i}\,e^{-\Delta U_{d,i}/(RT)} .$$
#
# The paper compares four sets of N2 constants (Table 2): **EES** (both sites hold N2 equally strongly) and **SSL-PP** and
# **SSL-PN** (one kind of site, placed on the strong or on the weak CO2 site), all fitted to N2 alone, and **UES** (two
# unequal sites), fitted to N2 alone and to the binary loadings of Table 1. The two SSL sets do not meet
# Eqs. 22 and 23, which the paper calls required for thermodynamic consistency (p. 127).
#
# **Loadings (Eqs. 13 and 15, p. 120).** Breakthrough: $m q_i$ + gas in the voids = fed minus left. Desorption: $m q_i$ + gas in the
# voids = all that leaves, $\int y_{i,out} P Q_{out}/(RT_{out})\,dt$. Eq. 15 needs the outlet flow $Q_{out}$. The authors measured
# it with a mass flow meter calibrated for the composition (pp. 118 and 119).
#
# ### What the page works out: two balances
#
# Time is counted in **bed volumes of gas**, $\bar t = t v/L$: at $\bar t = 1$ the sweep has filled the voids of the bed once.
#
# *Breakthrough.* The CO2 fills the bed at $t_s$, when the CO2 fed equals the CO2 held: $F y_1 t_s = m q_1 + y_1 n_{gas}$. The N2
# that was fed by then, less the N2 in the voids, is $F y_2 t_s - y_2 n_{gas} = m q_1 y_2/y_1$. The N2 loading is
# $1/\alpha$ of that, with the selectivity $\alpha = (q_1/y_1)/(q_2/y_2)$ of Eq. 26. This is an identity. By then the
# N2 that has left is $\alpha - 1$ times the N2 loading, so a relative error $e$ of the outlet amount becomes $(\alpha - 1)\,e$ in
# $q_2$ at $t_s$, for large $\alpha$ practically $\alpha e$, and $(\alpha\, t_{end}/t_s - 1)\,e$ when the balance runs until $t_{end}$
# (gas in the voids neglected). As a steady flow the N2 held is worth $Q y_2/\alpha$.
#
# *Desorption, helium as the flow standard.* Helium is not held, so what enters and is not stored in the bed leaves:
# $F_{out}\, y_{He} = F_{in} - dH/dt$. It is stored between the particles and in their pores. With the particle void fraction of
# Table 3 the pores hold $\beta = \varepsilon_p(1-\varepsilon)/\varepsilon$ times the gas between the particles (the value is printed with
# the check values below), taken to have the composition of the gas around the particle. Then
# $F_{out} y_2 = (y_2/y_{He})(F_{in} - dH/dt)$, and with $u$ the gas between the particles per
# kg of zeolite, $y_{20}$ and $y_{He,0}$ the starting gas and $h$ the helium between the particles over all gas there,
#
# $$q_2 = u\,\Big[\int_0^{25} \frac{y_2}{y_{He}}\,d\bar t \;-\; y_{20} \;-\; s\Big], \qquad
#   s = (1+\beta)\int \frac{y_2}{y_{He}}\,dh = (1+\beta)\,\kappa\,\frac{y_{20}^2}{y_{He,0}} .$$
#
# Eq. 15 subtracts only the gas between the particles and outside the bed, so it counts the N2 in the pores as loading, and so does this balance.
# The loadings below leave out the 0.6 mL outside the bed; R2 says what it takes off.
# The paper's Eq. 1 has no gas in the pores: its simulated lines are read with $\beta = 0$, and $\kappa$ comes from the page's column without
# it. The **storage term** $s$ is for the helium that stays in the bed. $h$ only rises, from $y_{He,0}$ to 1, and $y_2/y_{He}$ is largest at
# the start, so $0 \le s \le (1+\beta)(y_{20}/y_{He,0})(1 - y_{He,0})$: this gives the **bracket** of the loading, which needs $\beta$ but no column.
# (It takes the gas density as constant; R5 checks the limit for a bed that cools.) No outlet flow is needed, but some helium
# must be in the starting gas.

# %% [markdown]
# ## Parameters and assumptions
#
# Table 3 (p. 132), in `model.TABLE3`: 23.02 g in a bed of 6.4 cm by 2.82 cm, steel to 3.18 cm; $\varepsilon = 0.4$,
# $\varepsilon_p = 0.35$, $\tau = 3$, $\rho_p = 961.7$ kg/m³, $D_m = 1.6\times10^{-5}$ m²/s; heat transfer coefficients 11 and
# 10 W/(m² K) and $K_z = 0.19$ W/(m K), which the authors fitted. The volume outside the bed is 0.6 mL (p. 118).
#
# **CHOSEN by this page**, because the paper does not print one value:
#
# - particle radius 0.5 mm (p. 117 prints diameters between 0.8 and 1.2 mm);
# - heat capacity of the gas and of the adsorbed gas 30 J/(mol K) (see the list below);
# - heat of adsorption of N2 from Eq. 17 with the energy of the EES set, for all four sets;
# - constant pressure (the paper keeps Darcy's law, Eq. 8, and reports a drop below 0.02 bar, p. 119); the wall conducts no
#   heat along the bed;
# - the pressure at which the *simulated* beds of Fig. 7 were filled: both the printed pressure of the run and 1.0 bar are used;
# - the gas in the pores of the particles from $\varepsilon_p = 0.35$, which Table 3 marks as "Assumed". Page 118 also prints an internal
#   pore volume of $2.995\times10^{-7}$ m³/g; whether $\varepsilon_p$ contains it is not stated, so adding it is one reading in R2;
# - the measured beds count as filled at the pressure of the desorption run (0.95 to 0.97 bar). Table 1 prints 1.04, 1.00, 1.03 and
#   1.02 bar for the breakthroughs with the same four gases, after which the sweep began (p. 124); R2 gives the effect;
# - no delay between the bed and the recorded composition, in the reading "as planned".
#
# **Ambiguities in the paper that matter here**
#
# - Eq. 1 (p. 119) prints $+\,c_i v$ inside the bracket; Eqs. 2 and 3 have the convection term with a minus sign, used here.
# - Table 3 gives heat capacities in J/(mol K). For the solid (856) and the steel (502) the values are those per kg, and the gas
#   values (1600, 1440, 922) also fit J/(kg K). The Validation section shows what 1600 per mole does.
# - Table 3 gives $D_m$ in m s⁻²; m²/s is used. It marks $\varepsilon$ as "Assumed", while p. 128 says it was calculated from the particle size and
#   column diameter.
# - Page 122 gives 350 ccm for the breakthrough runs with 15, 50 and 75 % CO2, Table 1 gives 300, 201 and 202 ccm. Table 1 is used; the
#   other reading is scored.
# - Table 3 gives one $D_m$, and p. 128 says it was found for all mixtures with the Chapman-Enskog equation. Pairs with helium diffuse several times faster (general
#   knowledge, not from the paper); one reading uses $7\times10^{-5}$ m²/s.
# - "ccm" is taken at the temperature and pressure of the run.

# %% [markdown]
# ## The data
#
# Tables 1 and 2 as printed, Table 2 of the electronic supplement (SI Table 2) as printed for N2 at 0 and 25 °C (static loadings, volumetric and gravimetric rows; the table does not name the
# method, so the rows are labelled from the markers of Fig. 3b, see the sidecar), and four sets of points taken from the vector paths of the figures (DIGITISED): the four N2/CO2 desorption
# curves with half helium and the sixteen simulated lines of Fig. 7, the three N2/He breakthrough curves of Fig. 4a, and the
# 95 % intervals of Fig. 6. How the intervals were made is not stated in the paper.
#
# Not used: the five desorption runs without helium in the starting gas have no curve in the paper; their curves stand in the supplement (SI Figs. 1 and 2), and the helium balance
# cannot read their start, because the starting gas holds no helium; their loadings are in Table 1. Of the supplement only SI Table 2 (N2, 0 and 25 °C) is used; its other tables and figures are not. Of the CO2/N2 breakthrough curves of Fig. 5 only the times at which the three drawn CO2 lines reach half the feed are used. Of Fig. 5c only the three peak temperatures are used, read by eye (R5). Of Fig. 4b only three temperatures are used, read by eye (R3). The curves of Fig. 4c and d are not used, and Figs. 2, 3, 8 and 9 hold no
# curve of this kind.

# %%
FILES = {k: f"wilkins2019-{k}.csv" for k in ("table1", "table2", "fig4a-n2", "fig6-n2", "fig7", "fig5a-half", "si-table2-n2")}
frames = [load_data(f, page=PAGE) for f in FILES.values()]
lab = M.Lab(*frames[:6], static=frames[6])
for f in FILES.values():
    print(f"{f}: {cite_data(load_meta(f, page=PAGE))}")
print("\ndesorption with half helium, 50 cm3/min helium:")
print(f"{'run':>4} {'y_CO2/y_N2':>11} {'T, C':>6} {'P, bar':>7} {'q_N2, Table 1':>14} {'95 % interval':>16}")
for i, (T, P, y1, y2, q) in enumerate(lab.runs):
    w = lab.ci[5 + i]
    print(f"{i + 1:4d} {lab.names[i]:>11} {T:6.1f} {P:7.2f} {q:14.4f} {q - w:8.4f} - {q + w:.4f}")

# %% [markdown]
# ## PyMRM implementation
#
# `model.Column` solves many experiments side by side in one Newton system. The unknowns of a cell are $y_{CO_2}$, $y_{N_2}$,
# $T/100$ K and the molar flow $F/F_{in}$ that leaves the cell. The total mass balance fixes the flow, so the flow is an algebraic unknown:
# where gas comes off the solid the flow rises. Loadings and wall temperature are local, linear in the implicit step, and eliminated
# in it.
#
# - **Convection** with `ConvFluxTVD` and the van Leer limiter, with its exact Jacobian; dispersion and conduction with
#   `construct_grad`; one `construct_div` (flat geometry) for all four balances. The operators are built once.
# - **Boundaries.** Inlet: the total flux is $F_{in} y_{feed}$ (value for the convective part, no dispersive flux). Outlet: zero gradient, the
#   gas leaves with the state of the last cell.
# - **`NumJac`** gives the Jacobians of the cell balances and of the face fluxes, with the four unknowns of a cell as the block.
# - **Gas in the pores.** `Case(pore_ratio=...)` stores that much more gas in a cell, at the composition of the cell. It is 0 as in Eq. 1, except in the
#   beds of known loading (R3), the fits to measured curves (R4) and the new case (Reuse).
# - **Time.** Second-order backward differences, 250 steps for 25 bed volumes for the storage term and 500 against the independent column; the first
#   step is split in fifteen because the gas changes at time zero. 40 cells. The outlet integrals use the same formula, so the N2 balance closes to round-off.
#
# Before anything is reported, the page's functions are compared with check values from a second route.

# %%
_cv = load_data("check_values.csv", page=PAGE)
CHECK = dict(zip(_cv["name"], _cv["value"]))
assert_check_values(M.check_table(lab), page=PAGE)
B = M.numbers(lab, CHECK)
B["late"] = B["late_y2"]
RES = {r.label: lab.measured(r) for r in M.readings(lab)}
print(f"gas in the pores over gas between the particles: {M.PORE_RATIO:.3f}; with the internal pore volume of p. 118 added {M.PORE_RATIO_INTERNAL:.3f}")
print(f"check values and studies: (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# Rows `alg_` of the check table guard the typing of tables and formulas. Rows `dig_` repeat the same quadrature on the same digitised points, so
# they guard the coding only. Rows `col_` come from an independent column (finite volumes, SciPy's BDF integrator, wall conduction included), and
# rows `q_` and `control_` use both. The `dig_`, `q_` and `control_` rows have
# no gas in the pores: the loadings among them belong to the row "no helium in the pores" of R2. The rows named `alg_n2_worth_sccm` are in cm³/min at the temperature and pressure of the run.

# %% [markdown]
# ## Results
#
# ### R1. What the N2 is worth in a breakthrough
#
# The table gives, for the nine mixtures of Table 1, the selectivity, the steady flow that equals all the N2 held until the CO2 has
# filled the bed, in sccm (0 °C, 1 atm), and the largest error of the outlet amount that leaves the N2 loading 10 % accurate (CHOSEN).
# The last column is the desorption counterpart of the selectivity: the N2 that comes off, over the N2 that was held on the solid
# (the difference is the gas in the voids and in the 0.6 mL outside the bed).

# %%
alpha, ccm, sccm, factor = lab.flow_worth()
print(f"{'y_CO2/y_N2':>11} {'selectivity':>12} {'N2 worth, sccm':>15} {'with UES':>9} {'EES':>6} {'SSL-PN':>7} {'error for 10 %':>15} {'desorption':>11}")
_w = {r: lab.flow_worth(r)[2] for r in ("UES", "EES", "SSL-PN")}
for k in range(9):
    print(f"{lab.ads[k, 3]:6.2f}/{lab.ads[k, 4]:.2f} {alpha[k]:12.0f} {sccm[k]:15.2f} {_w['UES'][k]:9.2f} {_w['EES'][k]:6.2f} {_w['SSL-PN'][k]:7.2f} "
          f"{100 * M.bearable_flow_error(0.1, alpha[k]):13.3f} % {factor[k]:11.2f}")

# %%
say("""With the printed loadings the N2 is worth <<w_min:.2f>> to <<w_max:.2f>> sccm, less than the ±2 sccm of one controller (a mixed feed uses two or
three). It is not less than 2 for every loading one can think of: with the N2 loading of the EES set it reaches <<w_max_ees:.2f>> sccm, with the
largest correction found below <<w_corrected:.2f>>, both about the ±2 of one controller, and with SSL-PN <<w_max_pn:.2f>>. If the flow was
350 ccm in the three runs where p. 122 and Table 1 differ, the largest value stays <<w_max_350:.2f>> sccm.

The breakthrough weighs the N2 as one part in <<alpha_min:.0f>> to <<alpha_max:.0f>>, the desorption as one part in
<<des_min:.2f>> to <<des_max:.2f>>: the smallest selectivity is <<alpha_over_des:.0f>> times the largest desorption factor. That ratio is
<<alpha_over_des_ees:.0f>> with EES and <<alpha_over_des_ues:.0f>> with UES, but <<alpha_over_des_pn:.0f>> with SSL-PN, below the 50 chosen as the bound of the claim.
A longer balance makes it worse: the run with 15 % CO2 is drawn to 2000 bed volumes, <<fill_ratio_15:.2f>> times its $t_s$.

The factor multiplies any error of the outlet amount, in flow or in composition. Helium as a flow standard in a breakthrough would remove the flow error
only.""", **B)

# %%
fig, ax = plt.subplots(figsize=(7.4, 3.3))
x = np.arange(9)
ax.bar(x, sccm, 0.55, color="0.35", label="printed N2 loading (Table 1)")
for r, m_, c_ in (("UES", "o", "C0"), ("EES", "s", "C2"), ("SSL-PN", "^", "C3")):
    ax.plot(x, _w[r], m_, color=c_, ms=5, label=f"loading of {r}")
ax.axhline(2, color="k", lw=1.2)
ax.axhline(1, color="k", lw=1.2, ls="--")
ax.text(8.45, 2.04, "one flow controller, ±2", ha="right", va="bottom")
ax.text(8.45, 1.04, "flow meter, ±1", ha="right", va="bottom")
ax.set_xticks(x, [f"{a:.2f}/{b:.2f}" for a, b in lab.ads[:, 3:5]])
ax.set_xlabel("feed, y_CO2/y_N2 (rest helium)")
ax.set_ylabel("flow worth of the N2 held, sccm")
ax.set_title("With the printed loadings, all N2 held is worth less than one controller's ±2 sccm")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R2. The four measured desorption curves
#
# Each row below is one way to read the same curves. The first is the page's plan; the others change one step that the paper does not
# print, or that is in doubt. Two rows concern the spacing of the measured points, which differs between run 2 and the others: if the logger kept one interval, one
# of the time axes is off. "Inside" counts the runs whose loading lies in the printed 95 % interval, "bracket" the runs whose *printed* loading lies outside
# the bracket that needs no column. "Spread" is the largest over the smallest ratio of the UES loading to the loading read. "Lost" is
# the share of the N2 that is missed when the outlet flow is set equal to the sweep flow.

# %%
_tab, _ci = lab.table, lab.ci[5:]
print(f"{'reading':<46} {'loading of runs 1 to 4, mol/kg':^31} {'over the printed one':^23} {'inside':>6} {'bracket':>7} {'spread':>6} {'lost, %':>8}")
FLAGS = {}
for lab_, r in RES.items():
    ins = np.abs(r["q"] - _tab) <= _ci
    out = (_tab < r["low"]) | (_tab > r["high"])
    loss = 1 - r["flat"] / r["q"]
    FLAGS[lab_] = dict(inside=ins, out=out, spread=lab.spread(r["q"]), loss=loss, ratio=r["q"] / _tab)
    print(f"{lab_:<46} " + " ".join(f"{v:.4f}" for v in r["q"]) + "   " + " ".join(f"{v:5.2f}" for v in r["q"] / _tab)
          + f" {ins.sum():6d} {out.sum():7d} {FLAGS[lab_]['spread']:6.2f} {100 * loss.min():3.0f}-{100 * loss.max():.0f}")

# %%
def runs_text(mask):
    n = [str(i + 1) for i in np.flatnonzero(mask)]
    return ("run " if len(n) == 1 else "runs ") + " and ".join([", ".join(n[:-1]), n[-1]] if len(n) > 1 else n)


_edge_in = np.array([np.abs(1 - np.abs(r["q"] - _tab) / _ci) < 0.01 for r in RES.values()])
_edge_out = np.array([np.abs(np.maximum(r["low"] - _tab, _tab - r["high"]) / _tab) < 0.01 for r in RES.values()])


def named(flags):
    """Readings and runs for which ``flags`` (reading by run) is true."""
    return "; ".join(f"{k} ({runs_text(f)})" for k, f in zip(RES, flags) if np.any(f)) or "none"


_out = np.array([f["out"] for f in FLAGS.values()])
_leave = named(~np.array([f["inside"] for f in FLAGS.values()]) & ~_edge_in)
_inside_of = {i: "; ".join(k for k, o, e in zip(RES, _out[:, i], _edge_out[:, i]) if not o and not e) or "none" for i in (0, 2)}
_range1 = {w: " and ".join(f'"{k}"' for k in M.RANGE if FLAGS[k]["out"][0] == w) for w in (True, False)}
_m = np.array([1 - np.abs(RES[k]["q"] - _tab) / _ci for k in M.RANGE])
_k, _i = np.unravel_index(_m.argmin(), _m.shape)
_q = RES[M.RANGE[_k]]["q"][_i]
_near = f'run {_i + 1}, "{M.RANGE[_k]}" ({_q:.4f} against an end of {_tab[_i] + np.sign(_q - _tab[_i]) * _ci[_i]:.4f})'
_gone = (lab.single_gas()["warm"] - lab.single_gas(mid=0.05)["warm"]) / lab.single[:, 4]
_gap34 = np.abs(RES["as planned"]["q"] - _tab)[2:]
_cross = [np.diff(np.sort(lab.curve(2, "experiment", q)[0])).mean() for q in ("yN2", "yCO2")]
_wide = "; ".join(f"{k} ({f['spread']:.2f})" for k, f in FLAGS.items() if f["spread"] > 1.4)
_low, _top = (sum(bool(x) for x in v) for v in ([f["loss"].min() < 0.30 for f in FLAGS.values()], [f["loss"].max() > 0.75 for f in FLAGS.values()]))
assert min(B["ratio_low_1"], B["ratio_low_2"]) > 1 > max(B["ratio_high_3"], B["ratio_high_4"]), "direction against Table 1 changes with the end of the range"
say("""**The loadings are ranges, not bounds.** The three curves of N2 alone (R3) read above Table 1. The lower end of each range reads the desorption curves as if Table 1 were right for N2 alone: it carries the mean of that excess over, in two ways, as a
delay that is the same in seconds (0.29 bed volumes here; the reading with 0.19, the value against the EES isotherm, lies between the ends), or as times 13 % too long. Both lower the reading. The upper end is the balance as it comes out. Against the static N2 loadings of the supplement
the balance has no excess to carry over but a deficit, small for the volumetric rows and larger for the gravimetric rows (R3). So Table 1 supports the lower end, the volumetric rows the upper end or slightly more, and the gravimetric rows more than the upper end; the page does not decide between them. Against Table 1, runs 1 and 2 lie above it and runs 3 and 4 below it at both ends,
so that direction does not depend on the choice. Two other ways do not give these numbers.
A delay by a fixed volume of gas would be <<volume_lag_row:.1f>> to <<volume_lag_table:.1f>> bed volumes and would leave <<volume_left_max:.3f>> mol/kg or less, in runs 3 and 4 """
    + ("less than nothing" if max(B["volume_left_3"], B["volume_left_4"]) < 0 else "<<volume_left_3:.4f>> and <<volume_left_4:.4f>> or less") + """. A composition signal that reads
low halfway up the curve would also make the N2 curves read high, but correcting it raises the desorption loadings. An error of 5 % of the feed at half scale raises them by <<mid_min:.0%>> to <<mid_max:.0%>>
and takes only """ + f"{100 * _gone.min():.0f} to {100 * _gone.max():.0f}" + """ points off the excess over Table 1 of <<single_excess_min:.0%>> to <<single_excess_max:.0%>> on N2 alone. An error that removed the whole excess would be <<signal_zero_min:.0%>> to <<signal_zero_max:.0%>> of the feed. Run 2 is above its
interval from <<signal_out_2:.1%>> of the feed on and run 1 from <<signal_out_1:.1%>>, so with an error of that size both runs, read as planned, would lie above their printed intervals.
The range is not a confidence interval: other readings of the flow, the zero and the time axis, listed above, go beyond it.

| run | y_CO2/y_N2 | helium balance, mol/kg | over the printed loading | printed, mol/kg | 95 % interval |
|---|---|---|---|---|---|
""" + "\n".join(f"| {i + 1} | {lab.names[i]} | <<q_low_{i + 1}:.4f>> to <<q_high_{i + 1}:.4f>> | <<ratio_low_{i + 1}:.2f>> to <<ratio_high_{i + 1}:.2f>> | "
                f"{_tab[i]:.4f} | {_tab[i] - _ci[i]:.4f} to {_tab[i] + _ci[i]:.4f} |" for i in range(4)) + """

With the pore volume of Table 3 all <<inside_range:d>> values of these four readings lie inside the printed intervals, the nearest to an end is """ + _near + """. Of all <<readings:d>> readings in the table, <<readings_all_inside:d>> keep all four runs inside. Outside: """ + _leave
    + """. Within 1 % of an end (of the half width of the interval, or of the printed
loading for the bracket below) a run is counted as neither, because the digitising could move it (the table above counts it as it falls): """ + named(_edge_in) + """.
The 0.6 mL outside the bed, which Eq. 15 also takes off, is left out of the range; counted, it lowers the four readings by <<dead_min:.0%>> to <<dead_max:.0%>>.

**Helium in the pores.** Counted with $\\beta$ = <<pore_ratio:.3f>> it lowers every reading: compare "no helium in the pores". If the internal pore volume of p. 118 comes on top ($\\beta$ = <<pore_ratio_internal:.3f>>),
the reading as planned falls to <<internal_1:.2f>>, <<internal_2:.2f>>, <<internal_3:.2f>> and <<internal_4:.2f>> times the printed loadings, and the lower ends of the range to <<internal_low_1:.2f>>,
<<internal_low_2:.2f>>, <<internal_low_3:.2f>> and <<internal_low_4:.2f>> times: for run 1 the printed value itself, and for run 3 below its printed interval (""" + f"{B['internal_low_3'] * _tab[2]:.4f} against an end of {_tab[2] - _ci[2]:.4f}" + """ mol/kg).

**Without any column,** the printed loading lies outside the bracket for runs 2 and 4 in <<outside_bracket:d>> of """ + str(2 * len(RES)) + """ cases. Counted as neither: """
    + named(_edge_out) + """. For run 1 it lies outside for the readings """ + _range1[True] + """ of the range and inside for """ + _range1[False] + """; over the whole table it lies inside for: """
    + _inside_of[0] + """. For run 3 it lies inside for: """ + _inside_of[2] + """. So run 1 does not lie outside under every reading.

**Two weak rows.** The two rows on the time spacing assume that all runs were logged at one interval. Run 3 speaks against it: its N2 crosses lie """ + f"{_cross[0]:.3f}" + """ bed volumes apart, its CO2
crosses """ + f"{_cross[1]:.3f}" + """.

**Shape.** The ratio of the UES loading to the loading read varies between the four runs by a factor <<spread:.2f>> (as planned; <<spread_range:.2f>> at most in the four readings
of the range), with the printed loadings by <<spread_printed_helium:.2f>>; the printed values of the five runs without helium give <<spread_printed_none:.2f>>, all nine <<spread_printed_all:.2f>>.
The loadings, read or printed, include the N2 in the pores and the isotherm does not; with that N2 taken off the loading read, the factor is <<spread_adsorbed:.2f>>.
Above 1.4: """ + _wide + """. The N2 held per bar of N2 falls from <<per_bar_first:.3f>> to <<per_bar_last:.3f>> mol/(kg bar) from run 1 to run 4; the printed loadings rise from <<per_bar_table_first:.3f>>
to <<per_bar_table_last:.3f>>. After one free factor the largest misfit to the four loadings is <<shape_ues:.1%>> for UES, <<shape_ees:.1%>> for EES,
<<shape_ssl_pn:.1%>> for SSL-PN, and <<shape_plain:.1%>> for the plain form $y_2/(1 + 2 y_1)$, against <<shape_proportional:.0%>> for a loading proportional to the N2 pressure and
<<shape_ssl_pp:.0%>> for SSL-PP. So the four curves say that N2 per bar falls as CO2 rises, by less than SSL-PP has it; they do not choose between the other sets.

**Fig. 6b shows the same difference.** For runs 1 and 2 the UES line (<<ues_1:.3f>> and <<ues_2:.3f>> mol/kg) lies above the printed interval (up to """ + f"{_tab[0] + _ci[0]:.3f} and {_tab[1] + _ci[1]:.3f}" + """), and of the four
lines in Fig. 7 the UES line is the one closest to the measured N2 curve; the paper calls it an excellent prediction (p. 129).""", **B)

# %%
say("""**The sweep flow is not the outlet flow.** The authors used a flow meter calibrated for the composition; setting the outlet flow equal to
the sweep is a "what if" of this page. It would miss <<loss_min:.0%>> to <<loss_max:.0%>> of the N2 as planned (up to <<loss_range_max:.0%>> over the range), because the N2 and CO2 that come
off raise the outlet flow. In run """ + str(1 + int(np.argmin(FLAGS["as planned"]["loss"]))) + """ it is <<loss_min:.2%>> as planned. Of the <<readings:d>> readings """ + f"{_low} have a run below 30 % and {_top} one above 75 %" + """. The loadings of the measured curves would then be <<flat_1:.4f>>, <<flat_2:.4f>>, <<flat_3:.4f>> and <<flat_4:.4f>> mol/kg.

**How large the storage term is.** It takes <<share_min:.0%>> to <<share_max:.0%>> of the loading. Without the column the bracket leaves
<<half_min:.0%>> to <<half_max:.0%>> to either side of its middle, relative to the loading.

**The sweep flow** is printed as 50 cm³/min and a controller is good to ±2, so 4 %. Read as planned, run 2 leaves its interval when the true flow is <<flow_margin_2:.1%>> higher than printed; every other end of the four
intervals is at least <<flow_margin_other:.0%>> of the flow away. The loading takes up more than the error of the flow: 4 % more flow gives <<flow4_min:.1%>> to <<flow4_max:.1%>> more loading.

**The pressure at filling.** With the storage term of beds filled at the pressures of the four breakthrough runs the loadings change by <<fill_min:+.1%>> to <<fill_max:+.1%>>.

**What is not used.** Why curve and table differ cannot be told from what is printed: the outlet flows are not given, Eq. 15 was integrated to 500 bed volumes (p. 125)
and the figure ends at 25. After 15 bed volumes the measured y_N2 keeps a small mean value, <<end_min:.5f>> to <<end_max:.5f>>. If it were real and lasted until 500,
it would add <<tail_add_min:.0%>> to <<tail_add_max:.0%>> to the loadings. In the column y_N2 is at most <<late:.6f>> at 15 bed volumes, and it goes on falling, so the page takes the end value for a zero offset. That rests on the model, not on the data.
The authors' measured outlet flow needs no storage term. Their balance runs to 500 bed volumes, though: an error of 0.0005 in the zero of y_N2 over the 475 bed volumes that the figure
does not show is worth <<zero_error:.4f>> mol/kg, """ + ("more than" if B["zero_error"] > _gap34.max() else "against") + """ the difference between the reading as planned and the table in runs 3 and 4 (""" + f"{_gap34[0]:.4f} and {_gap34[1]:.4f}" + """).""", **B)

# %%
def draw_main():
    """Left: loadings over the printed one. Right: run 1, measured curves and the outlet flow of the column."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    base = RES["as planned"]
    for i in range(4):
        a.errorbar(i - 0.22, 1, yerr=_ci[i] / _tab[i], fmt="ks", ms=6, capsize=4, lw=1.2,
                   label="printed (Table 1), 95 % interval" if i == 0 else None)
        a.plot([i + 0.02] * 2, [base["low"][i] / _tab[i], base["high"][i] / _tab[i]], color="0.72", lw=9, solid_capstyle="butt",
               label="bracket as planned, no column needed" if i == 0 else None)
        a.plot([i + 0.24] * 2, [B[f"ratio_low_{i + 1}"], B[f"ratio_high_{i + 1}"]], color="C3", lw=5, solid_capstyle="butt",
               label="helium balance, range of readings" if i == 0 else None)
    a.axhline(1, color="k", lw=0.8, ls=":")
    a.set_ylim(0, 3.0)
    a.set_xticks(range(4), [f"run {i + 1}\n{n}" for i, n in enumerate(lab.names)])
    a.set_xlabel("y_CO2/y_N2 in the starting gas (rest helium)")
    a.set_ylabel("N2 loading over the printed one")
    a.set_title("Helium balance: above the table in runs 1 and 2, below it in 3 and 4")
    a.legend(fontsize=8, loc="upper right")
    t, y = lab.curve(0, "experiment", "yN2")
    t1, yc = lab.curve(0, "experiment", "yCO2")
    o = np.argsort(t)
    y, t = y[o], t[o]
    he = 1 - y - np.interp(t, np.sort(t1), yc[np.argsort(t1)])
    h = lab.storage()[2]
    b.plot(t, y, "x", color="C0", ms=4, label="measured y_N2")
    b.plot(t, y / he, "o", color="C3", ms=3, label="measured y_N2/y_He")
    b.plot(h["tbar"], h["F"][:, 1], "k-", lw=1.4, label="outlet flow over sweep flow (column)")
    b.fill_between(t, y, y / he, color="C3", alpha=0.15, lw=0)
    b.set_xlim(0, 14)
    b.set_ylim(0, 2.3)
    b.set_xlabel("bed volumes of helium fed")
    b.set_title("Run 1: the outlet carries more than the sweep")
    b.legend(fontsize=8)
    fig.tight_layout()
    plt.show()


draw_main()

# %% [markdown]
# ### R3. The helium balance on curves whose loading is known
#
# **Beds with gas in the pores.** The column (UES constants, runs 1 and 4) is given gas in the pores. The loading at the start, as Eq. 15 defines it, is
# then known: the adsorbed N2 and the N2 in the pores.

# %%
_pt = lab.pore_test()
print("helium balance on the column with gas in the pores, over the loading at the start; runs 1 and 4")
print("  pores in the balance:     " + " ".join(f"{v:.4f}" for v in _pt[0]))
print("  pores left out:           " + " ".join(f"{v:.4f}" for v in _pt[1]))
say("""The balance returns the loading within <<pore_test:.1%>>. With the helium in the pores left out it reads <<pore_without_1:.1%>> and <<pore_without_4:.1%>> high.""", **B)

# %% [markdown]
# **Simulated lines.** Fig. 7 also shows the authors' simulated lines for the four isotherm sets. There too the loading at the start is known. The balance is
# applied to the drawn lines, with the storage term of the same isotherm and with $\beta = 0$, because Eq. 1 has no gas in the pores.

# %%
print("helium balance on a drawn line over the loading of its isotherm; bed filled at the printed pressure | at 1.0 bar")
for r in M.ROWS:
    print(f"  {r:7s} " + " ".join(f"{v:.3f}" for v in lab.control(r)) + "  |  " + " ".join(f"{v:.3f}" for v in lab.control(r, 1.0)))
say("""For UES and EES the balance returns the known loading within <<worst:.1%>>. For SSL-PN it reads <<pn_lo:.0%>> to <<pn_hi:.0%>> high, and for SSL-PP it lies
between <<pp_lo:.0%>> and +<<pp_hi:.0%>>. In this balance the drawn SSL-PN lines give more N2 than the page computes from the SSL constants of Table 2; the page has no explanation. Judging the balance on UES
and EES is a choice made after seeing all four. Simulated lines test the algebra, the digitising and the time axis, not the apparatus.""",
    worst=max(B["control_max"] - 1, 1 - B["control_min"]), pn_lo=B["control_pn_min"] - 1, pn_hi=B["control_pn_max"] - 1,
    pp_lo=B["control_pp_min"] - 1, pp_hi=B["control_pp_max"] - 1)

# %% [markdown]
# **Measured curves of N2 alone.** Fig. 4a shows three breakthroughs of N2 in helium in the same apparatus, at 350 cm³/min. The authors
# write that the N2 loadings of these experiments, calculated with Eq. 13, "compare well with static equilibrium experiments (circles and squares) as shown in Fig. 3b and
# reported in Table 1" (p. 122). The page's balance is a second calculation of these loadings and is held against both references, Table 1 and the static data of the supplement. For N2 entering a helium bed the helium balance reads
#
# $$q_2 = u\,\Big[y_{in} t_{end} - (1-y_{in})\int_0^{t_{end}}\frac{y_2}{1-y_2}\,d\bar t - (1+\beta)\,s - y_{in}\Big], \qquad t_{end} = 50 .$$
#
# The page's column (N2/He feed, EES constants) gives $s$, now for helium that leaves the voids, and a factor for the bed that is still warm at
# $\bar t = 50$ and will take up more N2 as it cools. The zero of the curve ($\bar t < 6$) is subtracted and its plateau ($\bar t > 35$) set to the feed.

# %%
one, cold_line = lab.single_gas(), lab.single_gas("EES")
T_FIG4B = (24.0, 25.2, 27.4)  # C, measured, 25, 50 and 85 % N2, read by eye from Fig. 4b at 50 bed volumes
_warm = [lab.single_equilibrium(k) / M.equilibrium(0.0, y, T_, P, lab.co2, lab.n2["EES"])[1] for k, ((_, _, P, y, _), T_) in enumerate(zip(lab.single, T_FIG4B))]
print(f"{'y_N2 fed':>9} {'printed':>8} {'balance':>8} {'ratio':>6} {'without the warm-bed factor':>28} {'F_out = F_in, without it':>25} {'over EES':>9} {'drawn EES line over EES':>24}")
for k in range(3):
    print(f"{lab.single[k, 3]:9.2f} {one['table'][k]:8.4f} {one['warm'][k]:8.4f} {one['warm'][k] / one['table'][k]:6.2f} {one['q'][k] / one['table'][k]:28.2f} "
          f"{one['flat'][k] / one['table'][k]:25.2f} {one['warm'][k] / one['row'][k]:9.2f} {cold_line['warm'][k] / one['row'][k]:24.3f}")
say("""The balance reads <<single_excess_min:.0%>> to <<single_excess_max:.0%>> above the printed loadings. The warm-bed factor (""" + ", ".join(f"{v:.3f}" for v in one["cold"]) + """)
comes from a column and not from the measurement, but the temperatures measured at 0.8 of the bed length agree with it: read by eye from Fig. 4b at 50 bed volumes (""" + ", ".join(f"{v:.1f}" for v in T_FIG4B) + """ °C)
they give about """ + ", ".join(f"{v:.2f}" for v in _warm) + """ with the EES set. Without the factor the excess is <<single_cold_excess_min:.0%>> to <<single_cold_excess_max:.0%>>, and with three times the heat transfer
coefficients <<single_3h_min:.0%>> to <<single_3h_max:.0%>>. With the raw points, neither zero nor plateau adjusted, the ratios
are <<single_raw_min:.2f>> to <<single_raw_max:.2f>>. On the drawn EES lines the same recipe is within <<single_line_max:.1%>> of the EES loading.

Against Table 1 the helium balance is not closer than the plain assumption that the outlet flow equals the inlet flow
(<<single_flat_min:.2f>> to <<single_flat_max:.2f>> times Table 1, without the warm-bed factor); against the static rows below it is closer. It is needed where the flow changes much, as in the desorption with half helium.

Whether the excess comes from the time axis, a delay in the sampling, the flow or something else is not established. Read as a delay it is <<lag_seconds:.1f>> s on average against
Table 1 (<<lag_seconds_1:.1f>>, <<lag_seconds_2:.1f>> and <<lag_seconds_3:.1f>> s for the three curves), or <<lag_table:.2f>> bed volumes at 50 cm³/min (<<lag_row:.2f>> against EES, which counts the adsorbed N2 only, and
<<lag_row_pores:.2f>> with the N2 in the pores added to EES); read as a factor on time it is <<factor_table:.2f>> (<<factor_row:.2f>>). These are the readings behind the ranges of
R2. For the apparatus the paper prints a spread of about 0.3 bed volumes in a blank run, which it calls negligible, and no correction was applied
(p. 118). In the desorption curves a delay of 0.1 bed volumes costs <<lag01_cost_min:.0%>> to <<lag01_cost_max:.0%>> of the N2 loading, and one of 0.3 costs <<lag03_cost_min:.0%>> to <<lag03_cost_max:.0%>>.
In the CO2/N2 breakthrough of Fig. 5d the measured N2 also comes later than all four simulated lines, as the authors note (p. 129).""", **B)

# %% [markdown]
# **Against the static N2 loadings of the supplement.** SI Table 2 prints static N2 loadings of the authors from 0 to 150 °C, volumetric (gas dosed) and gravimetric (sample weighed); the rows at 0 and 25 °C are used. They are interpolated to the N2 pressure of each run
# (pressure times fraction) and, for the volumetric rows, to its temperature with $\ln q$ linear in $1/T$ between 0 and 25 °C (`Lab.static_n2`; no extrapolation). At 0 °C the table has no gravimetric rows,
# so for these the temperature dependence is taken from the volumetric rows. The page's loading counts the N2 in the pores of the particles, and the static loading does not, so that N2 is added to it.

# %%
_ref = {m: np.array([lab.static_n2(k, m) + lab.pore_n2(k) for k in range(3)]) for m in ("volumetric", "gravimetric")}
print(f"{'y_N2 fed':>9} {'p_N2, bar':>9} {'Table 1':>8} {'balance':>8} {'F_out = F_in':>12} | " + " | ".join(f"{m:>11} {'bal/ref':>8} {'flat/ref':>9} {'Table 1/ref':>12}" for m in _ref))
for k in range(3):
    print(f"{lab.single[k, 3]:9.2f} {lab.single[k, 2] * lab.single[k, 3]:9.3f} {one['table'][k]:8.4f} {one['warm'][k]:8.4f} {one['flat'][k]:12.4f} | "
          + " | ".join(f"{_ref[m][k]:11.4f} {one['warm'][k] / _ref[m][k]:8.3f} {one['flat'][k] / _ref[m][k]:9.3f} {one['table'][k] / _ref[m][k]:12.3f}" for m in _ref))
_s, _p = (np.array([f(k) for k in range(3)]) for f in (lab.static_n2, lab.pore_n2))
_e, _b = 1 - one["row"] / _s, one["warm"] / (one["row"] + _p) - 1
_fw = {m: one["flat"] * one["cold"] / _ref[m] for m in _ref}
say("""Over the static volumetric rows with the N2 in the pores added the balance reads <<static_v_min:.2f>> to <<static_v_max:.2f>> times, over the gravimetric rows <<static_g_min:.2f>> to <<static_g_max:.2f>> times:
level with or below the first and below the second. The plain assumption that the outlet flow equals the inlet flow reads <<static_flat_v_min:.2f>> to <<static_flat_v_max:.2f>> and <<static_flat_g_min:.2f>> to <<static_flat_g_max:.2f>>
times without the warm-bed factor (""" + f"{_fw['volumetric'].min():.2f} to {_fw['volumetric'].max():.2f} and {_fw['gravimetric'].min():.2f} to {_fw['gravimetric'].max():.2f}" + """ with it), so against these rows the balance is closer than that assumption, where against Table 1 it is not. The two references differ: the last column of the printout gives Table 1 over each. The page does not decide between them.
SI Table 2 does not name the method of a row; the rows are labelled from the markers of Fig. 3b, squares gravimetric and circles volumetric (data sidecar). The lowest gravimetric ratio (0.25 N2) uses the row
at 0.18 bar, below the 0.2 bar from which the paper says its weighing instrument can measure (p. 118). The paper calls the volumetric and gravimetric data consistent (p. 121).

The EES isotherm, which the paper fits to its volumetric data from 25 to 100 °C (p. 127; these runs are at about 22 °C), gives with the constants of Table 2 """ + f"{_e.min():.0%} to {_e.max():.0%}" + """ less than the volumetric rows at these three states. With the N2 in the pores
added, the balance is """ + f"{_b.min():.0%} to {_b.max():.0%}" + """ above EES, though not above the rows.""", **B)

# %% [markdown]
# ### R4. The column against the drawn lines, and fitted to the measured curves

# %%
print("column against the drawn N2 lines, rms over 0.3 to 25 bed volumes, % of y_N2 at the start; runs 1 to 4")
for r in M.ROWS:
    print(f"  {r:7s} filled at 1.0 bar: " + " ".join(f"{100 * v:5.2f}" for v in lab.line_rms(r, 1.0)) + "   at the printed pressure: "
          + " ".join(f"{100 * v:5.2f}" for v in lab.line_rms(r)))
_f = lab.fit("yN2")
_c = [lab.fit("yCO2", p)[0] for p in (None, 1.0)]
print("\nN2 loading at which the column fits the measured y_N2 best: " + " ".join(f"{v:.4f}" for v in _f[0]) + "; helium balance: " + " ".join(f"{v:.4f}" for v in RES["as planned"]["q"]))
print("the same with no gas in the pores of the column:                " + " ".join(f"{v:.4f}" for v in lab.fit("yN2", pore_ratio=0.0)[0]) + "; helium balance: "
      + " ".join(f"{v:.4f}" for v in RES["no helium in the pores"]["q"]))
say("""For UES and EES the column follows the drawn lines to <<rms_min:.2%>> to <<rms_max:.2%>> of the feed if the simulated bed was filled at 1.0 bar, and to
<<rms_printed_min:.2%>> to <<rms_printed_max:.2%>> at the printed pressure. For SSL-PN the distance is at least <<rms_pn_min:.1%>>.

**A second route to the four loadings.** One factor on the N2 constants of UES is fitted to the measured y_N2, over 0.5 to 25 bed volumes, for a bed filled at the printed pressure and with gas in the
pores of the column. The best loadings, adsorbed N2 and N2 in the pores as in the balance, are <<fit_1:.4f>>, <<fit_2:.4f>>, <<fit_3:.4f>> and <<fit_4:.4f>> mol/kg, within <<fit_gap:.0%>> of the helium balance. For a bed filled at
1.0 bar they are <<fit_1bar_1:.4f>>, <<fit_1bar_2:.4f>>, <<fit_1bar_3:.4f>> and <<fit_1bar_4:.4f>>. The route shares the time axis with the balance.

With the delay as a second unknown the curves do not settle it. The printed $D_m$ wants a delay below zero (<<fit_delay_min:.2f>> to <<fit_delay_max:.2f>> bed volumes; loadings <<fit_delay_q1:.3f>>, <<fit_delay_q2:.3f>>, <<fit_delay_q3:.3f>>
and <<fit_delay_q4:.3f>>), a $D_m$ of $7\\times10^{-5}$ m²/s for pairs with helium wants <<fit_delay_he_min:.2f>> to <<fit_delay_he_max:.2f>> (<<fit_delay_he_q1:.3f>>, <<fit_delay_he_q2:.3f>>, <<fit_delay_he_q3:.3f>> and <<fit_delay_he_q4:.3f>>).

The other measured curves do not decide. Fitted to the temperature, runs 1 and 2 want <<fit_T_1:.3f>> and <<fit_T_2:.3f>> mol/kg, and
<<fit_T_2h_1:.3f>> and <<fit_T_2h_2:.3f>> with twice the printed heat transfer coefficients; runs 3 and 4 have no single best value inside the scan. Fitted to y_CO2, run 1 gives """
    + f"{_c[0][0]:.3f} or {_c[1][0]:.3f}" + """, depending on the pressure at which the bed was filled. No verdict of the page rests on the CO2 of the column. Its temperature enters one: the warm-bed factor of R3.""", **B)

# %%
fig, axes = plt.subplots(1, 4, figsize=(10.6, 2.9), sharex=True)
for i, a in enumerate(axes):
    for r, c_ in (("SSL-PN", "C3"), ("EES", "C2"), ("UES", "k"), ("SSL-PP", "C0")):
        t, y = lab.curve(i, r, "yN2")
        a.plot(t, y, color=c_, lw=1, label=f"{r}, drawn")
        h = lab.storage(r, 1.0)[2]
        a.plot(h["tbar"][::8], h["y2"][::8, 3 * i + 1], ".", color=c_, ms=4, label="page's column" if r == "UES" else None)
    t, y = lab.curve(i, "experiment", "yN2")
    a.plot(t, y, "x", color="C1", ms=3.5, label="measured")
    a.set_title(f"run {i + 1}: {lab.names[i]}", fontsize=9)
    a.set_xlim(0, 15)
    a.set_xlabel("bed volumes of helium fed")
axes[0].set_ylabel("y_N2 at the outlet")
axes[0].legend(fontsize=6.5)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R5. What the column is not used for

# %%
say("""The page's column does not redraw the breakthrough of the CO2/N2 mixtures. With the printed constants (UES) the CO2 reaches half its feed after <<front_1:.0f>>, <<front_2:.0f>> and <<front_3:.0f>>
bed volumes for 15, 50 and 75 % CO2, at <<front_ratio_min:.2f>> to <<front_ratio_max:.2f>> of the times of the lines drawn in Fig. 5a (""" + ", ".join(f"{v:.0f}" for v in lab.half) + """). With three times the printed heat transfer coefficients the
ratios are <<front_3h_min:.2f>> to <<front_3h_max:.2f>>, so that time depends strongly on the heat balance. The bed then peaks at <<peak_3h_1:.0f>>, <<peak_3h_2:.0f>> and <<peak_3h_3:.0f>> °C, though, where Fig. 5c draws
about 69, 97 and 108 °C, so the heat transfer coefficients alone are not the cause, and none is established. No result of the page rests on these runs. In the desorption the bed moves by at most <<moved:.1f>> °C in the column. The helium in the voids reaches <<he_max:.3f>> of the gas
that filled them at the start, so the limit $h \\le 1$ of the bracket holds in these four runs; the colder gas is denser, so it is not a strict limit. The storage term hardly feels heat: compare the rows "as planned" and "isothermal bed" in R2.""", **B)

# %% [markdown]
# ## Validation

# %%
lad, gr = lab.ladder(), lab.grid()
print("run 1 to 4: area = int y_N2 dt / y_N2 at the start, and kappa")
for s_, v in zip((250, 500, 1000), lad):
    print(f"  {s_:5d} steps, 40 cells: " + " ".join(f"{x:.5f}" for x in v[0]) + "  | " + " ".join(f"{x:.5f}" for x in v[1]))
for n_, v in zip((15, 30, 60), gr):
    print(f"  {n_:5d} cells, 250 steps: " + " ".join(f"{x:.5f}" for x in v[0]) + "  | " + " ".join(f"{x:.5f}" for x in v[1]))
print("  independent column:  " + " ".join(f"{CHECK[f'col_area_{i}']:.5f}" for i in (1, 2, 3, 4)) + "  | " + " ".join(f"{CHECK[f'col_kappa_{i}']:.5f}" for i in (1, 2, 3, 4)))
say("""**Against an independent column** (120 cells, another integrator): at 500 steps the area agrees within <<area_gap:.1e>> and $\\kappa$ within <<kappa_gap:.1e>> (relative).
Extrapolated in the step, both agree within <<limit_gap:.1e>>. The two columns also differ in grid (40 and 120 cells) and in wall conduction, which only the independent one has.

**Order in time,** from the three step sizes (self-convergence): <<order_min:.2f>> to <<order_max:.2f>> over the four runs and both numbers, inside the window 1.5 to 2.1. Why it stays below 2 was not examined. The smallest difference
between the two finest levels is more than 1000 times the effect of the Newton tolerance. **Grid:** from 15 to 30 cells the two numbers change by at most <<grid_first:.1e>>, from 30 to 60 by at most <<grid_change:.1e>>. It does not shrink everywhere: for the area of run 1 it is <<grid_a:.1e>> and then <<grid_b:.1e>>,
so no order in space is claimed. The bound is 2e-3, because the column enters a loading only through the storage term: a change of <<grid_change:.1e>> there is <<grid_loading:.0e>> of a loading at most.

**N2 balance of the column:** what the bed loses equals what passes the last face, an identity of the scheme that holds by construction (here """ + f"{B['closure']:.0e}" + """; bound 1e-8).
**Jacobian** of a step against central differences: largest relative mismatch below 1e-3 (here """ + f"{B['jacobian']:.0e}" + """).

**Unit of the gas heat capacity.** With 30 J/(mol K) the column is <<T_rms_page:.2f>> °C (rms) from the temperature line that the paper draws for run 1 with UES; with the 1600 of Table 3 taken per
mole, <<T_rms_table3:.2f>> °C.""", grid_a=gr[1][0][0] / gr[0][0][0] - 1, grid_b=gr[2][0][0] / gr[1][0][0] - 1, grid_first=np.abs(gr[1] / gr[0] - 1).max(), grid_loading=B["share_max"] * B["grid_change"], **B)

# %% [markdown]
# ### Claims and break table
#
# Each number is registered with its check. The windows were set on 2026-12-28 with planning values already known, so passing
# them is no surprise in most cases. Two windows are missed and are kept here as plain values: the printed loading of run 1 lies inside the bracket in some readings, and
# the loss with a constant outlet flow starts just below 30 %. Besides, the time axis, the void fraction and the absence of a delay are shared by the page and the check table, and only R3
# tests them. The break table injects one defect or one competing reading at a time.

# %%
CH = "chosen"
def V(r=1e-3, **k): return dict(rtol=r, **k)
_nr = B["readings"]
SPEC = [  # (name, kind, options)
    ("w_max", "bound", dict(max=2.0, basis=CH, note="sccm, printed loadings; one controller is good to 2")),
    ("w_max_printed", "value", V(1e-6, unit="sccm", note="the same number, held as a value")),
    ("w_min", "value", V(1e-6)), ("w_max_ues", "value", V(1e-6)), ("w_max_ees", "value", V(1e-6)), ("w_max_pn", "value", V(1e-6)),
    ("w_max_350", "value", V(1e-6)), ("w_corrected", "value", V()),
    ("alpha_min", "value", V(1e-6)), ("alpha_max", "value", V(1e-6)), ("des_min", "value", V(1e-6)), ("des_max", "value", V(1e-6)),
    ("alpha_over_des", "bound", dict(min=50.0, basis=CH, note="smallest selectivity over largest desorption factor, printed loadings")),
    ("alpha_over_des_ues", "value", V(1e-6)), ("alpha_over_des_ees", "value", V(1e-6)), ("alpha_over_des_pn", "value", V(1e-6)),
    ("bearable_min", "value", V(1e-6)), ("bearable_max", "value", V(1e-6)), ("fill_ratio_15", "value", V(1e-6)),
    *[(f"q_{k}{i}", "value", V(unit="mol/kg", note="DIGITISED Fig. 7")) for k in ("low_", "high_") for i in (1, 2, 3, 4)],
    *[(f"ratio_{k}_{i}", "value", V(note="over Table 1")) for k in ("low", "high") for i in (1, 2, 3, 4)],
    *[(f"flat_{i}", "value", V(1e-6)) for i in (1, 2, 3, 4)],
    ("q_check_gap", "bound", dict(max=5e-3, basis=CH, note="as planned against the check values, relative")),
    ("inside_range", "exact", dict(margin=B["inside_margin"], min_margin=0.01, note="of 16: four readings, four runs; margin in half widths")),
    ("readings", "exact", dict(structural=True, note="rows of the table of readings")),
    ("readings_all_inside", "exact", dict(margin=B["inside_readings_margin"], min_margin=0.01, note="readings with all four runs inside")),
    ("outside_bracket", "exact", dict(margin=B["outside_margin"], min_margin=0.01, note="printed loading outside the bracket, runs 2 and 4, all readings")),
    ("run1_in_bracket", "exact", dict(margin=B["outside_margin"], min_margin=0.01, note="readings")),
    ("run3_in_bracket", "exact", dict(margin=B["outside_margin"], min_margin=0.01, note="readings")),
    ("spread", "bound", dict(max=1.4, basis=CH, note="UES over the loading read, largest over smallest")),
    ("spread_range", "value", V()), ("spread_adsorbed", "value", V(note="the same with the N2 in the pores taken off the loading read")),
    ("pore_ratio", "value", V(1e-6, note="gas in the pores over gas between the particles, Table 3")),
    ("pore_ratio_internal", "value", V(1e-6, note="the same with the internal pore volume of p. 118 added")),
    ("pore_test", "bound", dict(max=0.01, basis=CH, note="helium balance on beds of known loading with gas in the pores, runs 1 and 4, relative")),
    ("flow_margin_2", "value", V(note="excess of the true sweep flow at which run 2, read as planned, leaves its interval")),
    ("flow_margin_other", "value", V(note="smallest such change, up or down, of the other ends")),
    ("flow4_min", "value", V()), ("flow4_max", "value", V(note="effect of 4 % more sweep flow on the loadings")),
    ("mid_min", "value", V()), ("mid_max", "value", V(note="effect of y_N2 5 % of the feed too low at half scale")),
    ("signal_zero_min", "value", V(note="error of y_N2 at half scale, over the feed, that removes the excess on N2 alone, smallest of three curves")),
    ("signal_zero_max", "value", V(note="the same, largest")),
    *[(f"signal_out_{i}", "value", V(note="such an error at which this run, read as planned, leaves its interval")) for i in (1, 2)],
    ("dead_min", "value", V()), ("dead_max", "value", V(note="taken off the four readings of the range by the 0.6 mL outside the bed")),
    ("fill_min", "value", V(0.01)), ("fill_max", "value", V(0.01)),
    ("ues_1", "value", V(1e-6, unit="mol/kg")), ("ues_2", "value", V(1e-6, unit="mol/kg")),
    *[(f"internal_low_{i}", "value", V(note="lower end of the range over Table 1, internal pore volume added")) for i in (1, 2, 3, 4)],
    ("volume_lag_table", "value", V()), ("volume_lag_row", "value", V()), ("volume_left_max", "value", V(0.01, unit="mol/kg")),
    *[(f"fit_delay{k}", "value", V(0.01, note="delay fitted with the loading, bed volumes")) for k in ("_min", "_max", "_he_min", "_he_max")],
    ("spread_printed", "bound", dict(min=2.0, basis=CH, note="the same with the printed loadings, four runs with helium")),
    ("spread_printed_none", "value", V(1e-6)), ("spread_printed_all", "value", V(1e-6)),
    ("loss_min", "value", V(note="N2 missed with outlet flow = sweep flow; smallest of four runs")),
    ("loss_max", "bound", dict(min=0.30, max=0.75, basis=CH, note="the same, largest of four runs")),
    ("loss_range_max", "bound", dict(min=0.30, max=0.75, basis=CH, note="the same over the readings of the range")),
    ("share_min", "value", V()), ("share_max", "value", V()), ("half_min", "value", V()), ("half_max", "value", V()),
    ("end_min", "value", V(1e-6)), ("end_max", "value", V(1e-6)), ("tail_add_min", "value", V()), ("tail_add_max", "value", V()),
    ("late_y2", "value", V(note="y_N2 of the column at 15 bed volumes, largest of four runs (UES)")),
    ("he_max", "value", V(1e-4, note="most helium in the voids over the gas in them at the start (UES)")),
    ("moved", "value", V(unit="C", note="largest change of the bed temperature in the four desorptions")),
    *[(f"front_{k}", "value", V()) for k in (1, 2, 3)],
    *[(f"front_{k}", "value", V(note="over the drawn line, DIGITISED Fig. 5a")) for k in ("ratio_min", "ratio_max", "3h_min", "3h_max")],
    ("lag01_cost_min", "value", V()), ("lag01_cost_max", "value", V()), ("lag03_cost_min", "value", V()), ("lag03_cost_max", "value", V()),
    ("per_bar_first", "value", V()), ("per_bar_last", "value", V()), ("per_bar_table_first", "value", V(1e-6)), ("per_bar_table_last", "value", V(1e-6)),
    ("shape_ues", "value", V(1e-3)), ("shape_ees", "value", V(1e-3)), ("shape_ssl_pn", "value", V(1e-3)), ("shape_ssl_pp", "value", V(1e-3)),
    ("shape_plain", "value", V(1e-3)), ("shape_proportional", "value", V(1e-3)),
    ("control_min", "bound", dict(min=0.95, max=1.05, basis=CH, note="helium balance on the drawn UES and EES lines over the known loading")),
    ("control_max", "bound", dict(min=0.95, max=1.05, basis=CH, note="the same, largest of 16")),
    ("control_pn_min", "value", V()), ("control_pn_max", "value", V()), ("control_pp_min", "value", V()), ("control_pp_max", "value", V()),
    ("rms_max", "bound", dict(max=0.01, basis=CH, note="column against drawn UES and EES lines, bed filled at 1.0 bar")),
    ("rms_min", "value", V()), ("rms_printed_min", "value", V()), ("rms_printed_max", "value", V()), ("rms_pn_min", "value", V()),
    ("single_min", "bound", dict(min=1.0, max=1.3, basis=CH, note="helium balance on Fig. 4a over Table 1, with the warm-bed factor")),
    ("single_max", "bound", dict(min=1.0, max=1.3, basis=CH, note="the same, largest of three")),
    ("single_excess_min", "value", V()), ("single_excess_max", "value", V()),
    ("single_cold_min", "value", V()), ("single_cold_max", "value", V()), ("single_flat_min", "value", V()), ("single_flat_max", "value", V()),
    ("single_raw_min", "value", V()), ("single_raw_max", "value", V()), ("single_line_max", "value", V(0.01)),
    *[(f"static_{k}_{m}", "value", V(note=f"balance over the static {w} loading of the authors plus the N2 in the pores")) for k, w in (("v", "volumetric"), ("g", "gravimetric")) for m in ("min", "max")],
    *[(f"static_flat_{k}_{m}", "value", V(note=f"outlet flow = inlet flow, without the warm-bed factor, over the static {w} loading plus the N2 in the pores")) for k, w in (("v", "volumetric"), ("g", "gravimetric")) for m in ("min", "max")],
    ("single_cold_excess_min", "value", V()), ("single_cold_excess_max", "value", V()), ("single_3h_min", "value", V()), ("single_3h_max", "value", V()),
    ("lag_row_pores", "value", V()), ("lag_seconds", "value", V()), ("lag_table", "value", V()), ("lag_row", "value", V()), ("factor_table", "value", V()), ("factor_row", "value", V()),
    *[(f"fit_{i}", "value", V(unit="mol/kg")) for i in (1, 2, 3, 4)], ("fit_gap", "value", V(0.01)),
    *[(f"fit_1bar_{i}", "value", V(unit="mol/kg")) for i in (1, 2, 3, 4)], *[(f"peak_3h_{k}", "value", V(unit="C")) for k in (1, 2, 3)],
    ("fit_T_1", "value", V()), ("fit_T_2", "value", V()), ("fit_T_2h_1", "value", V()), ("fit_T_2h_2", "value", V()),
    ("area_gap", "bound", dict(max=1e-3, basis=CH, note="500 steps, against the independent column")),
    ("kappa_gap", "bound", dict(max=3e-3, basis=CH, note="500 steps, against the independent column")),
    ("limit_gap", "bound", dict(max=1e-3, basis=CH, note="extrapolated in the time step, against the independent column")),
    ("order_min", "bound", dict(min=1.5, max=2.1, basis="theory", note="self-convergence in time, area and kappa")),
    ("order_max", "bound", dict(min=1.5, max=2.1, basis="theory", note="the same, largest")),
    ("order_floor", "bound", dict(min=1e3, basis="tolerance", note="finest difference over the effect of the Newton tolerance")),
    ("grid_change", "bound", dict(max=2e-3, basis=CH, note="30 to 60 cells; reaches a loading only through the storage term")),
    ("closure", "bound", dict(max=1e-8, basis="identity", note="N2 lost by the bed against N2 through the last face")),
    ("jacobian", "bound", dict(max=1e-3, basis=CH, note="NumJac differences against central differences")),
    ("T_rms_page", "value", V(unit="C")), ("T_rms_table3", "value", V(unit="C")),
    ("new_true", "value", V(1e-6)), ("new_low", "value", V()), ("new_high", "value", V()),
    ("new_flow4", "value", V(note="effect of a sweep flow taken 4 % too high in the new case")),
    ("new_place", "bound", dict(min=0.0, max=1.0, basis="theory", note="place of the true loading in the bracket")),
]
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, int(B[name]) if kind == "exact" else float(B[name]), **opt)

# %%
C0 = M.Config()
ROWS = [  # (label, configuration, studies rerun)
    ("printed N2 loadings 10 % higher", replace(C0, table_factor=1.1), ("worth", "balance", "single")),
    ("N2 loading of the SSL-PN set instead of the printed one", replace(C0, n2_row="SSL-PN"), ("worth",)),
    ("N2 loading of the EES set instead of the printed one", replace(C0, n2_row="EES"), ("worth",)),
    ("selectivity without the mole fractions", replace(C0, fractions=False), ("worth",)),
    ("column: molar flow held at its inlet value", replace(C0, column_constant_flow=True), ("lines",)),
    ("balance: outlet flow = inlet flow, y_N2 in place of y_N2/y_He", replace(C0, flow_out="constant"), ("balance", "control", "single")),
    ("balance: outlet flow of the column", replace(C0, flow_out="column"), ("balance",)),
    ("balance: gas in the voids not subtracted", replace(C0, baseline=False), ("balance", "control", "single")),
    ("balance: helium in the pores left out", replace(C0, pores=0.0), ("balance", "single", "reuse")),
    ("balance: measured desorption curves 0.3 bed volumes late, not corrected", replace(C0, late=0.3), ("balance", "delay")),
    ("balance: sweep flow 5 % too high", replace(C0, sweep=1.05), ("balance", "reuse")),
    ("N2 alone: warm-bed factor left out", replace(C0, warm=False), ("single", "delay")),
    ("balance: storage term left out", replace(C0, storage=False), ("balance", "control")),
    ("storage term from the SSL-PN set", replace(C0, storage_row="SSL-PN"), ("balance",)),
    ("printed spread of the five runs without helium", replace(C0, printed_runs="none"), ("balance",)),
    ("spreads, and the loadings beside Fig. 6b, with the EES set instead of UES", replace(C0, spread_row="EES"), ("balance",)),
    ("times of the N2/He curves 15 % shorter", replace(C0, time_factor=0.85), ("single",)),
    ("CO2 breakthrough with heat transfer coefficients x 1.5", replace(C0, ads_h=1.5), ("breakthrough",)),
    ("new case with the UES set", replace(C0, new_row="UES"), ("reuse",)),
    ("times of all digitised curves 5 % longer", replace(C0, time_factor=1.05), ("worth", "balance", "control", "single", "fit")),
    ("end value of y_N2 taken from 8 bed volumes on", replace(C0, end_from=8.0), ("balance",)),
    ("plain form with 1 + y1 instead of 1 + 2 y1", replace(C0, langmuir=1.0), ("balance",)),
    ("fitted column filled at 1.0 bar", replace(C0, fit_P0=1.0), ("fit",)),
    ("fitted column with heat transfer coefficients x 1.5", replace(C0, fit_h=1.5), ("fit",)),
    ("first-order time steps throughout (run 1)", replace(C0, euler=True, ladder_runs=1), ("numerics",)),
    ("D_m doubled in the column (run 1)", replace(C0, Dm=3.2e-5, ladder_runs=1), ("numerics",)),
    ("grid check on 5 and 10 cells", replace(C0, cells=(5, 10), ladder_runs=4), ("numerics",)),
    ("Newton tolerance 0.01", replace(C0, loose_tol=1e-2), ("numerics",)),
    ("flux through the last face left out of the N2 balance", replace(C0, last_face=False), ("numerics",)),
    ("Jacobian 1 % off", replace(C0, jac_factor=1.01), ("numerics",)),
    ("gas heat capacity 60 instead of 30 J/(mol K)", replace(C0, Cpg_page=60.0), ("temperature",)),
    ("gas heat capacity 800 instead of 1600 J/(mol K)", replace(C0, Cpg_table=800.0), ("temperature",)),
    ("new case: record one bed volume late, not corrected", replace(C0, new_case_lag=1.0), ("reuse",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
BREAK = []
for row, cfg, only in ROWS:
    Db = M.numbers(lab, CHECK, cfg, only)
    for name, kind, opt in SPEC:
        if name in Db and not opt.get("structural"):
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
print(f"{'injected defect or competing reading':<64} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<64} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; not failed by any: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s, of which {lab.seconds:.0f} s in the column)")

# %%
# The numbers typed in the opening, tied to their claims.
claims.says("at most 1.2", "w_max_printed")
for text, name in (("1.1", "ratio_low_1"), ("1.8", "ratio_high_2"), ("0.5", "ratio_low_4"), ("0.7", "ratio_high_3"),
                   ("11 %", "single_excess_min"), ("23 %", "single_excess_max"),
                   ("0.93", "static_v_min"), ("1.00", "static_v_max"), ("0.79", "static_g_min"), ("0.96", "static_g_max")):
    claims.says(text, name)

# %% [markdown]
# **What the page does not claim.** That Table 1 is wrong, or why it differs from the curves. That the balance works for a bed filled without helium, or without a known sweep flow. That
# UES is the right isotherm: it was fitted to binary loadings of the same paper. That the column redraws the breakthrough curves of the mixtures or the temperatures. Anything about the
# vacuum swing process at the end of the paper; there the choice of the N2 set changes the energy from 137.84 (SSL-PP) over 151.64 (UES) to 212.82 (SSL-PN) kWh per tonne of CO2 (Fig. 9b, p. 131), which is
# why the N2 loading matters.

# %% [markdown]
# ## What pymrm adds
#
# One number per run: the storage term, for the helium that stays in the bed. The column with its flow as an unknown supplies it, for all runs, isotherm sets and readings side by side. It also supplies
# the correction for the warm bed in the test on N2 alone, the beds of known loading with gas in the pores, the comparison with the drawn lines and the fit to the measured curves. The flow worth, the ratio integral, the
# loss with a constant flow and the bracket need no column and no pymrm. SciPy could solve the column too; the check table does.

# %%
say("""In numbers: the storage term takes <<share_min:.0%>> to <<share_max:.0%>> of the loading, and the bracket without it leaves <<half_min:.0%>> to <<half_max:.0%>> to either side.""", **B)

# %% [markdown]
# ## Reuse
#
# **In practice:** if the gas you want to weigh is held much more weakly than the other one, compute the error that a breakthrough may have before you run it. With an outlet amount known to
# 0.5 %, a loading good to 10 % needs a selectivity of 21 at most, and lower still if the balance runs longer than $t_s$ (both percentages are examples). Above that, saturate the
# bed with a mixture that contains helium, desorb into a known helium flow, and record the composition. Keep the outlet flow meter as a second measurement: on
# three curves of N2 alone this balance read 11 % to 23 % above the printed loadings of Table 1 and level with or below the static N2 loadings of the supplement: a rough check, not a better value.
#
# - `bearable_flow_error(accuracy, selectivity, time_ratio)` gives the relative error that the outlet amount of a breakthrough may have.
# - `helium_sweep_loading(...)` gives the bracket, and with a `kappa` from a column also the value, from times (s), compositions (fractions), sweep flow (cm³/min), gas volume
#   between the particles (m³), mass (kg), temperature (°C), pressure (bar) and `pore_ratio`. The last is $\beta$ and has no default: give 0 only for particles without pores. It stops when the starting gas has no helium, a fraction lies outside 0 to 1, times do not increase, a flow is not positive, the curve
#   has not come down, the voids per kg are not those of a packed bed or less gas comes out than the voids hold, and it warns outside the conditions of the four runs. A pressure in kPa or a temperature in K gives only this warning.
# - **Measure the delay of a blank run first** and pass it as `lag_s`. For the four runs here a delay of 0.3 bed volumes costs as much as R3 shows.
# - **Use enough helium in the starting gas.** The width of the bracket is $(1+\beta)\,u\,y_{20}(1-y_{He,0})/y_{He,0}$. With 10 % helium it is nine times $(1+\beta)\,u\,y_{20}$ and says little.
# - **The loading belongs to the diluted gas:** to the partial pressures of the mixture with its helium.
# - **The sweep flow must be known.** An error of it is enlarged in the loading: R2 gives this for the four runs, the example for a new bed. The bracket covers the
#   helium in the bed, not the flow or a delay. A helium standard does not repair a breakthrough, where the selectivity
#   multiplies any error of the outlet amount, the composition included.
#
# The example is a bed that the page has not used (35 °C, 1.2 bar, 15 % CO2 and 15 % N2, 80 cm³/min, EES constants, simulated with the column with gas in the pores), and five inputs that the functions refuse.

# %%
new, fast = M.new_case(lab), M.new_case(lab, flow=1.04)
print(f"new case: true loading (N2 in the pores included) {new['true']:.5f} mol/kg, bracket {new['low']:.5f} to {new['high']:.5f} mol/kg")
print(f"  sweep flow taken 4 % too high: value {fast['value'] / new['true'] - 1:+.1%}, bracket {fast['low']:.5f} to {fast['high']:.5f} mol/kg: the true loading is "
      + ("still inside, near the lower end" if fast["low"] < new["true"] else "below it"))
for w in new["warnings"]:
    print("  warning:", w)
t_ = np.linspace(0, 6000, 50)
bad = [("no helium at the start", lambda: M.helium_sweep_loading(t_, 0 * t_, 0 * t_, 0.55, 0.45, 50, M.V_VOID, 0.023, 24, 0.96, M.PORE_RATIO)),
       ("a negative sweep flow", lambda: M.helium_sweep_loading(t_, 0 * t_, 0 * t_, 0.05, 0.45, -50, M.V_VOID, 0.023, 24, 0.96, M.PORE_RATIO)),
       ("the voids in mL", lambda: M.helium_sweep_loading(t_, 0 * t_, 0 * t_, 0.05, 0.45, 50, 16.0, 0.023, 24, 0.96, M.PORE_RATIO)),
       ("times in minutes", lambda: M.helium_sweep_loading(t_ / 60, 0 * t_, 0.45 * np.exp(-t_ / 60), 0.05, 0.45, 50, M.V_VOID, 0.023, 24, 0.96, M.PORE_RATIO)),
       ("a selectivity below 1", lambda: M.bearable_flow_error(0.1, 0.5))]
for what, call in bad:
    try:
        call()
        print(f"  {what}: accepted")
    except ValueError as err:
        print(f"  {what}: refused, {err}")
print(f"breakthrough error for a 10 % loading: selectivity 21: {M.bearable_flow_error(0.1, 21):.2%}; "
      f"smallest and largest selectivity of Table 1: {B['bearable_max']:.3%} and {B['bearable_min']:.3%}")

# %% [markdown]
# **What the page does not know:** the delay and the outlet flows of the real apparatus, how the 95 % intervals were made, and how the balance does when helium is a small
# part of the starting gas.
#
# **Related pages:** `J1.16` (vacuum swing on the same zeolite), `J1.21` (what the metal of a small column does to a breakthrough), `J1.18` (a printed isotherm row held against its data),
# `J1.5` (the linear driving force), `J1.4` (mixtures from single-gas isotherms), `J1.26` (heat and mass transfer in an adsorption step).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# title: "Tiemersma et al. (2006): a bare inlet keeps a palladium membrane out of the hot spike, not below the temperature at which the bed settles"
# description: "Autothermal reforming of methane in a packed bed with a palladium membrane wall: how long the spike at the inlet is, what a bare inlet costs, and the temperature at which the bed settles behind it."
# categories: [sec:H, struct:S3, struct:S10, tier:T2, data:tier6]
# date: 2026-12-25
# ---
#
# # Tiemersma et al. (2006): a bare inlet keeps a palladium membrane out of the hot spike, not below the temperature at which the bed settles
#
# **Catalog ID:** `H1.11` · **Structures:** `S3`, `S10` · **Tier:** T2
#
# **A palladium membrane in a packed bed that reforms methane with steam and a little oxygen must stand the temperature at
# which the bed settles; leaving the inlet bare does not lower it. In this page's model of the bed of Tiemersma et al.
# (2006), with their feed, flow, catalyst and membrane and near 1 bar, the bed settles at 650 °C, the adiabatic equilibrium
# temperature of the feed; at 3.3 bar it settles at 700 °C, a typical limit for such membranes. Before that comes a hot
# spike at the inlet, and the paper advises to keep the membrane out of it: here the bed is below 700 °C within 6 mm of a
# 600 mm tube, and leaving 6 mm bare costs 0.3 % of the hydrogen. Less oxygen, more steam, a colder feed or a lower
# pressure than here lowers the temperature at which the bed settles.**
#
# - **For which feeds.** The 650 °C and the 3.3 bar are for the paper's feed. The page checked O2/CH4 of 0.379 (the
#   paper's feed) and 0.40, with the feed at 600 °C and H2O/CH4 = 2 - O2/CH4; for these the level is the hottest temperature
#   behind the spike. With more oxygen, a hotter feed or more steam at the same oxygen the bed with a membrane can end
#   hotter than its level: at 1.1 bar by 16 K for O2/CH4 0.40 with H2O/CH4 3 (feed at 600 °C), and by 17 K for the
#   paper's feed at 700 °C. For the paper's oxygen, steam up to
#   H2O/CH4 3 still lowers the hottest temperature behind the spike.
# - **The limit.** 700 °C is a printed figure for palladium membranes, not a sharp one: "typically 700 °C" (Gallucci
#   et al. 2008, part 1, p. 134), "about 700 °C" (part 2, p. 155) and "600 °C–700 °C" (Medrano et al. 2014, p. 4734). For a
#   limit of 600 °C even the bed near 1 bar settles too high.
# - **The hydrogen lost** is a percentage of what the membrane takes out when it covers the whole tube, with the membrane of the paper.
# - All of this is a model. The paper gives no measurement, and its curves are model results too.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.26.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "H1.11-tiemersma-autothermal-membrane-reformer"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, interp_cntr_to_stagg, NumJac, newton and
# checks.check_jacobian, checks.find_roots. scipy: plug flow, collocation, splines.
import contextlib
import io
import re
import time

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from scipy.interpolate import CubicSpline
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
KELVIN = 273.15


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v`` or from the results ``Q``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name] if name in v else Q[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# Steam reforming, CH4 + H2O = CO + 3 H2, takes up heat. In *autothermal* reforming a little oxygen burns part of the
# methane inside the bed and supplies that heat. A palladium membrane in the wall lets only hydrogen through: it delivers
# pure hydrogen and pulls the equilibrium to more conversion. Tiemersma, Patil, van Sint Annaland and Kuipers (2006)
# modelled such a packed-bed membrane reactor in two dimensions, isothermal, adiabatic, with a cooled wall and with oxygen
# fed in stages.
#
# They found that the burning is faster than the reforming, so an adiabatic bed overshoots at the inlet: "a temperature
# overshoot of almost 200–300 K over a length less than 1 cm results" (p. 1611). They conclude that "the membrane should
# be positioned outside the inlet region" (p. 1614), and note that behind the peak the bed without membrane reaches
# equilibrium "very close to the reactor inlet" (p. 1610). The advice to keep the membrane out of the inlet, the overshoot
# shorter than 1 cm and the equilibrium behind it are thus the paper's.
#
# This page asks what a designer needs next: how long must the bare part be for a given limit, what does it cost, and at
# which temperature does the membrane then work? The paper gives no bare length, no loss and no limit in degrees (all 15
# pages were searched). That an adiabatic bed settles at its equilibrium temperature is textbook; `D3.8` computes such
# outlets without a membrane. What this page adds to its neighbours is oxygen feed and hydrogen removal in one heat balance, resolved at
# the inlet. `H1.3` and `H1.6` ask what limits the hydrogen flux, `H1.4` and `H1.5` treat dehydrogenation, `H1.15` the
# pressure ratio over the membrane, and `C2.2` the rate law of the reforming.

# %% [markdown]
# ## The published model
#
# Three reactions (Table 3, p. 1606; $p$ in bar, rates in mol/(kg s)):
#
# $$r_1 = \frac{k_{1a}p_{CH_4}p_{O_2}}{(1+K_{CH_4}p_{CH_4}+K_{O_2}p_{O_2})^2} + \frac{k_{1b}p_{CH_4}p_{O_2}}{1+K_{CH_4}p_{CH_4}+K_{O_2}p_{O_2}},$$
#
# $$r_2 = \frac{k_2\,(p_{CH_4}p_{H_2O} - p_{H_2}^3p_{CO}/K_{eq,2})}{p_{H_2O}^{1.596}}, \qquad
#   r_3 = \frac{k_3\,(p_{CO}p_{H_2O} - p_{H_2}p_{CO_2}/K_{eq,3})}{p_{H_2O}},$$
#
# for CH4 + 2 O2 → CO2 + 2 H2O, CH4 + H2O = CO + 3 H2 and CO + H2O = CO2 + H2. The membrane (Table 4) passes
#
# $$J_{H_2} = \frac{Q_{Pd}}{d_{mem}}\,p_{H_2}^{0.72}, \qquad Q_{Pd} = Q_0\,e^{-E/RT},$$
#
# with the shell at vacuum (p. 1604). $Q_{Pd}/d_{mem}$ is its *permeance*, the flux per unit of driving force.
#
# The paper solves these balances in two dimensions (Tables 1 and 2, pp. 1604 and 1605). The page keeps the axial part, for the cross-section average.
# With the mass flux $G$, weight fractions $w_i$ and $F_i = G w_i - \rho D_z\,dw_i/dz$:
#
# $$\frac{dF_i}{dz} = (1-\varepsilon)\rho_s M_i \sum_j \nu_{ij} r_j - \frac{4}{D_t}J_{H_2}M_{H_2}\delta_{i,H_2}, \qquad
#   \frac{dG}{dz} = -\frac{4}{D_t}J_{H_2}M_{H_2},$$
#
# $$\frac{d}{dz}\Big(\sum_i \frac{F_i h_i(T)}{M_i} - \lambda_z\frac{dT}{dz}\Big) = -\frac{4}{D_t}J_{H_2}h_{H_2}(T).$$
#
# At the inlet the total flux of every species and of heat equals that of the feed (the flux condition of Table 2); at
# the outlet the gradients vanish. Table 2 writes the heat balance for the temperature. This page writes it for the
# enthalpy, because the level is defined by the enthalpy.
#
# **The level.** In a bare adiabatic bed the total enthalpy flux is constant. Where the oxygen is used up, the bed is uniform and both
# reversible reactions are at equilibrium, the temperature follows from two equilibrium constants and one heat balance:
#
# $$\frac{p_{CO}p_{H_2}^3}{p_{CH_4}p_{H_2O}} = K_{eq,2}(T), \quad \frac{p_{H_2}p_{CO_2}}{p_{CO}p_{H_2O}} = K_{eq,3}(T), \quad
#   \sum_i n_i h_i(T) = \sum_i n_{i,0}h_i(T_0).$$
#
# The rate constants, the flow and the conductivity do not appear in it. We call this temperature the *level*.
#
# | symbol | meaning | code |
# |---|---|---|
# | $r_1, r_2, r_3$ | rates of combustion, reforming, shift | `rates` |
# | $J_{H_2}$ | hydrogen flux | `hydrogen_flux` |
# | $w_i$, $T$, $G$ | unknowns of the bed | `Bed` |
# | $D_z$, $\lambda_z$ | axial dispersion of mass and heat (Table 5) | `Bed._mix` |
# | $z_b$ | bare length at the inlet | `Case.bare` |
# | level | adiabatic equilibrium temperature | `level` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed.** All rate, adsorption and membrane constants (Tables 3 and 4) and the base case (Table 7, p. 1608): feed at
# 600 °C, 1.013 bar at the outlet, $10^{-5}$ kg/s, O2/CH4 = 0.379, H2O/CH4 = 1.621, porosity 0.43, solid density
# 2000 kg/m³, particles of 0.5 mm, a tube of 10 mm by 0.6 m. The pressure drop is "approximately 0.17 bar" (p. 1610).
#
# **Taken from NIST.** Enthalpies and equilibrium constants, from the Shomate coefficients of page `D3.8`; the paper
# prints reaction enthalpies at 298 K only.
#
# **CHOSEN by the page.**
#
# - One dimension. The base case has a uniform porosity and an adiabatic wall, so almost nothing drives a radial gradient in the
#   *bare* part, and the average there is the wall temperature. This says nothing about looser packing at the wall, heat
#   conducted along the steel, or a particle hotter than the gas, and little about a front of ten particle diameters.
# - A linear pressure profile.
# - The bed conductivity without flow, 0.4 W/(m K), because no conductivity of the catalyst is printed; scanned from 0.1
#   to 1.6. The molecular part of the mass dispersion, $1.6\times10^{-4}$ m²/s at 600 °C for all species; scanned from half to
#   three times that. The velocity in $D_z$ is the superficial one; the interstitial one, the $u$ of Table 1, is scanned beside it (R3).
# - No pellet model. Fig. 2 of the paper (read by eye) shows effectiveness factors of about 0.83 and 0.63 for the combustion in 0.5 mm
#   particles at 873 and 973 K and close to 1 for the reforming; the scan takes 0.63 and a lower 0.9.
# - Oxygen of the later stages enters at 873 K; a feed at 298 K is scored beside it.
# - Solid carbon is left out; its activity is printed with the level.
#
# Conventions used here: combustion heats the bed and reforming cools it, and $k_3$ is used per bar, in mol/(bar kg s). The
# gas constant is 8.314463 J/(mol K).
#
# The windows of the claims were set from planning runs whose values were known.

# %%
C = M.Case()
print(f"feed {C.T_in - KELVIN:.0f} C, O2/CH4 {C.o2}, H2O/CH4 {C.h2o}; tube {1e3 * M.D_T:g} mm x {C.L} m; {M.PHI:g} kg/s "
      f"= {M.PHI / M.AREA:.4f} kg/(m2 s)")
print(f"pressure {C.p_out + C.dp:.3f} bar at the inlet, {C.p_out} bar at the outlet")
print(f"CHOSEN: bed conductivity {C.lam0} W/(m K), molecular dispersion {C.Dm:g} m2/s, {C.n} cells")

# %% [markdown]
# ## The data
#
# **Every curve in this section is a model curve of the paper, not a measurement.** Figs. 7, 9, 10, 12 and 13 (pp. 1610 to
# 1612) are vector graphics, so the drawn nodes were read from the path data and scaled with the axis ticks (0.1 K on
# Fig. 9). The right axis of Fig. 10 has no tick marks; only its left axis is used here.
#
# Not digitised: Figs. 2 (its factors at 0.5 mm are read by eye) and 3 (inside a particle), 4 (the isothermal conversion; its
# membrane curve is drawn again in Fig. 13), 5, 6 and 11
# (radial profiles and a cooled wall), 8 (isothermal, other pressures), 14 to 18 (permeability, diameter, porosity).
#
# **Borrowed from `D3.8`:** the NIST Shomate rows and the JANAF rows of methane. That page finds that the Shomate ranges
# meet with small enthalpy steps (0.18 J/mol for H2 at 1000 K, 1.7 J/mol for O2 at 700 K, 13 J/mol for CH4 at 1300 K) and that the row of
# steam starts at 500 K. No result here uses steam below 500 K, and steps of this size do not reach a printed digit.

# %%
SHOMATE_PAGE = "D3.8-degroote-froment-cpox-adiabatic-reformer"
thermo = M.Thermo(load_data("nist-webbook-shomate.csv", page=SHOMATE_PAGE))
janaf = load_data("nist-janaf-tables.csv", page=SHOMATE_PAGE)
janaf = janaf[(janaf.species == "CH4") & (janaf.T_K >= 298)]
_lnK = CubicSpline(janaf.T_K.to_numpy(float), janaf.log10_Kf.to_numpy(float) * janaf.T_K.to_numpy(float))


def cracking(T):
    """Equilibrium constant of CH4 = C(graphite) + 2 H2 in bar, from the JANAF formation constant of methane."""
    return 10 ** (-_lnK(T) / T)


FILES = {"fig7": "fig7-weight-fractions", "fig9": "fig9-temperature", "fig10": "fig10-selectivity-yield",
         "fig12": "fig12-temperature", "fig13": "fig13-conversion"}
DATA = {}
for fig, name in FILES.items():
    file = f"tiemersma-2006-{name}.csv"
    table = load_data(file, page=PAGE)
    DATA[fig] = {c: (g.iloc[:, 1].to_numpy(float), g.iloc[:, 2].to_numpy(float)) for c, g in table.groupby("curve")}
    print(cite_data(load_meta(file, page=PAGE)), {c: len(v[0]) for c, v in DATA[fig].items()})

# %% [markdown]
# ## PyMRM implementation
#
# The bed is one nonlinear system with eight unknowns per cell: six weight fractions, the temperature and the mass flux.
# `model.Bed` builds it from standard pymrm parts.
#
# - `construct_grad` and `construct_div` on a non-uniform grid of 160 cells, assembled once. The first cell is 0.03 mm
#   long, the largest 11 mm.
# - Linear face values (`interp_cntr_to_stagg`), second order. At the inlet face the total flux is imposed, so the
#   gradient operator gets a zero gradient there and at the outlet (`a = 1`, `b = 0`, `d = 0` at both ends).
# - `NumJac((n, 8), axes_diagonals=[0])` differentiates the whole residual: here the residual itself reads the
#   neighbouring cells. `NumJac` steps by $10^{-6}$ in an unknown below 1, while oxygen and hydrogen fall below
#   $10^{-8}$, so both are scaled by $10^{-4}$.
# - `newton` with `damping="monotone"`. The first guess is plug flow with a fifth of the combustion rate; the scans
#   start from a solved bed.
#
# The level needs no bed. The shift extent is the root of a quadratic, the reforming extent and the temperature are
# bracketed roots (`checks.find_roots`).
#
# The check values come from an independent script without pymrm. Rows of the dispersed bed use the same kind of face values
# and guard the transcription; the independent routes for the bed are plug flow, collocation and the algebraic level.

# %%
lab = M.Lab(thermo, DATA, cracking)
base = {k: b.restarts for k, b in lab.root.items()}
assert not any(base.values()), "stop rule: the base beds converge without a restart"
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(lab), page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
XF = float(_tab.set_index("name").loc["P_level_700C_xf_bar", "value"])  # level of 700 C with the equilibrium constants of C2.1
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol")

# %%
# Every study of the page, as a function of its changes: the break table calls the same functions with a change.


def named(d, **names):
    """Rename entries of a study."""
    return {names[k]: v for k, v in d.items() if k in names}


def staged_study(**k):
    """Both staged runs, and how much less hydrogen they deliver than the runs with all oxygen at the inlet."""
    d = lab.staged_scores(**k)
    iso, ad = lab.bed(isothermal=True).removed, lab.bed().removed
    d["staged_less_3"] = 100 * (1 - d["staged_removed_3"] / ad)
    d["staged_less_10"] = 100 * (1 - d["staged_removed_10"] / ad)
    d["staged_less_iso_10"] = 100 * (1 - d["staged_removed_10"] / iso)
    return d


def levels_study(**k):
    """Levels in K and, for the message, in C."""
    d = lab.levels(**k)
    d["level_inlet_C"] = d["level_inlet"] - KELVIN
    d["level_outlet_C"] = d["level_outlet"] - KELVIN
    return d


STUDY = {
    "fig7": lab.fig7,
    "fig9": lab.fig9_flux,
    "fig9 held": lab.fig9_held,
    "held cells": lab.held_cells,
    "fig10": lab.fig10,
    "fig10 held": lambda inlet="held": named(lab.fig10(**{**M.HELD, "inlet": inlet}), fig10_rms_PB="fig10_held_PB",
                                             fig10_rms_PBMR="fig10_held_PBMR"),
    "staged": staged_study,
    "staged cold": lambda T_ox=298.15: named(lab.fig12(3, T_ox=T_ox), T="staged_cold_T_3"),
    "staged held": lambda inlet="held": named(lab.staged_held(3, inlet=inlet), T="staged_held_T_3"),
    "length": lab.length,
    "feeds": lab.feeds_hotter,
    "staged cold less": lab.staged_cold,
    "permeance": lab.perm_loss,
    "inset gap": lab.inset_gap,
    "lam flux": lab.lam_flux,
    "lengths": lab.lengths,
    "inset": lab.inset,
    "loss": lab.loss,
    "losses": lab.losses,
    "cold feed": lab.cold_feed,
    "levels": levels_study,
    "level gap": lab.level_gap,
    "dip": lab.dip,
    "hottest": lab.hottest,
    "over the ratio": lambda o2=0.42: named(lab.hottest(o2=(o2,), pressures=(1.1,)), c11_hotter="over_ratio_end"),
    "flip": lab.flip,
    "remedies": lab.remedies,
    "advice": lab.advice,
    "miss": lab.warning_miss,
    "carbon": lab.carbon_along,
    "orders": lab.orders,
    "round-off": lab.roundoff,
    "second route": lab.second_route,
    "later stages": lab.later_plug,
    "closure": lab.closure,
    "jacobian": lab.jacobian,
}
Q, TIMES = {}, {}
for name, study in STUDY.items():
    _t = time.time()
    Q.update(study())
    TIMES[name] = time.time() - _t
print(f"{len(STUDY)} studies, {lab.solves} beds (here {lab.restarts} needed a restart)")

# %% [markdown]
# ## Results
#
# ### R1. The isothermal case follows the paper

# %%
say("With the bed held at 600 °C, the methane fraction follows all drawn nodes of Fig. 7 with an rms difference of "
    "<<c1_fig7_rms_bed:.4f>> for the packed bed and <<c1_fig7_rms_mem:.4f>> for the membrane reactor. The *separation "
    "factor*, the share of all hydrogen in the products that left through the membrane (Eq. 1, p. 1608), is "
    "<<s:.1f>> %; the paper gives \"approximately 95%\" (p. 1609). The isothermal conversion drawn in Fig. 13 differs by "
    "<<fig13_iso_rms:.4f>> rms from 50 mm on.", s=100 * Q["c2_sep_iso"])
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for mem, key, col, lab_ in ((False, "PB_CH4", "C0", "packed bed"), (True, "PBMR_CH4", "C3", "with membrane")):
    b = lab.bed(isothermal=True, membrane=mem)
    ax.plot(b.z / M.L_T, b.w[:, M.CH4], col, label=lab_)
    z, w = DATA["fig7"][key]
    ax.plot(z[::8], w[::8], "o", color=col, mfc="none", ms=4)
ax.set(xlabel="z/L", ylabel="weight fraction of CH4", title="Isothermal case: page (lines), Fig. 7 of the paper (circles, model)")
ax.legend()
plt.show()

# %% [markdown]
# ### R2. The adiabatic bed: a spike, then a level

# %%
A, B = lab.bed(membrane=False), lab.bed()
HA, HB = lab.bed(membrane=False, **M.HELD), lab.bed(**M.HELD)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a in ax:
    a.plot(1e3 * A.z, A.T - KELVIN, "C0", label="page, packed bed")
    a.plot(1e3 * B.z, B.T - KELVIN, "C3", label="page, with membrane")
    a.plot(1e3 * HA.z, HA.T - KELVIN, "C0:", label="feed state held at z = 0, packed bed")
    a.plot(1e3 * HB.z, HB.T - KELVIN, "C3:", label="feed state held at z = 0, with membrane")
    a.axhline(700, color="0.4", ls="--", lw=1)
    a.set(xlabel="z (mm)", ylabel="temperature (°C)")
z, T = DATA["fig9"]["PB_inset"]
ax[0].plot(1e3 * M.L_T * z, T - KELVIN, "o", color="C0", mfc="none", ms=4, label="Fig. 9, inset (model)")
for key, col in (("PB", "C0"), ("PBMR", "C3")):
    z, T = DATA["fig9"][key]
    ax[1].plot(1e3 * M.L_T * z[::6], T[::6] - KELVIN, "o", color=col, mfc="none", ms=4)
P = A.p
lev = np.array([M.level(thermo, p) for p in P[::16]])
ax[1].plot(1e3 * A.z[::16], lev - KELVIN, "k--", lw=1, label="level at the local pressure")
ax[0].set(xlim=(-0.3, 14), ylim=(590, 950), title="the first 14 mm")
ax[1].set(ylim=(450, 760), title="whole tube; circles: Fig. 9 of the paper (model)")
ax[0].legend(fontsize=8)
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("The oxygen burns near the inlet faster than the reforming takes up heat, so the bed overshoots and then cools. The page does not use the "
    "height of the spike: in this model it depends on a conductivity that is not printed and lies within less than one "
    "particle of the inlet. Behind the spike the bare bed settles at <<level_inlet_C:.0f>> °C, the level at the inlet "
    "pressure, and follows the level down to <<level_outlet_C:.0f>> °C as the pressure falls along the tube. At constant "
    "pressure it dips at most <<c7_dip:.1f>> K below the level, at <<dip_at:.0f>> mm, because the shift lags, and returns to it. "
    "With a membrane the bed cools further: hydrogen leaves, and the reforming goes on. The bed ends at <<t:.0f>> °C with "
    "<<x:.1f>> % of the methane converted.", t=Q["mem_T_exit"] - KELVIN, x=100 * Q["mem_X"])

# %% [markdown]
# **Comparison with Fig. 9.** Our bed settles 19 to 22 K above Fig. 9 of the paper, and with the membrane it ends 53 K above it. A likely reason is the inlet: we let no heat flow back into the feed (the flux condition of Table 2), while the drawn curves start at the feed temperature at z = 0. With the feed state held there, on the 400 cells of the paper and with a bed conductivity of 0.175 W/(m K) (fitted; not printed), the same model with the printed feed follows both curves behind the inlet within 4 K and converts 96 % of the methane, as the paper reports. This is not proven: for the paper's run with three oxygen stages (Fig. 12) the flux condition fits better (2.6 K against 7.1 K), and the level of the held-inlet run depends on the cell size, so we use it only for this comparison.

# %%
# The fixed sentence above against this run. "Behind the inlet" is z/L >= 0.03, all drawn nodes.
assert M.HELD["lam0"] == 0.175 and M.HELD["n"] == 400
assert round(Q["fig9_gap_bed_min"]) == 19 and round(Q["fig9_gap_bed_max"]) == 22
assert max(Q["c8b_max_bed"], Q["c8b_max_mem"]) <= 4 and round(100 * Q["held_X"]) == 96
assert round(Q["fig9_gap_mem_end"]) == 53
assert (round(Q["c8a_T_3"], 1), round(Q["staged_held_T_3"], 1)) == (2.6, 7.1)
say("| quantity | feed flux at the inlet | feed state held at z = 0 |\n|---|---|---|\n"
    "| Fig. 9, packed bed, difference behind the inlet | <<fig9_gap_bed_min:.1f>> to <<fig9_gap_bed_max:.1f>> K | at most <<c8b_max_bed:.1f>> K |\n"
    "| Fig. 9, with membrane | <<fig9_gap_mem_end:.1f>> K at the last drawn node | at most <<c8b_max_mem:.1f>> K |\n"
    "| methane converted | <<x:.1f>> % | <<h:.1f>> % |\n"
    "| Fig. 10, CO selectivity, packed bed, rms | <<fig10_rms_PB:.3f>> | <<fig10_held_PB:.3f>> |\n"
    "| Fig. 10, CO selectivity, with membrane, rms | <<fig10_rms_PBMR:.3f>> | <<fig10_held_PBMR:.3f>> |\n"
    "| Fig. 12, three stages, rms | <<c8a_T_3:.1f>> K | <<staged_held_T_3:.1f>> K |\n\n"
    "Exit of the bare bed with the held inlet on 200, 400 and 800 cells: <<held_exit_200:.0f>>, <<held_exit_400:.0f>> and "
    "<<held_exit_800:.0f>> K. CO selectivity is CO over CO plus CO2. \"Behind the inlet\" means z/L of 0.03 and more, all drawn nodes; "
    "nearer to the inlet, at the nodes of the inset of Fig. 9 behind z = 0, the run with the held feed state lies up to "
    "<<held_inset_above:.0f>> K above the inset (figure above).\n\n"
    "The page's own bed keeps the chosen <<lam_own:g>> W/(m K), as the first column shows. With <<lam_held:g>> W/(m K) and the feed flux at "
    "the inlet the differences to Fig. 9 are <<fig9_gap_bed_min_lam:.1f>> to <<fig9_gap_bed_max_lam:.1f>> K behind the inlet and "
    "<<fig9_gap_mem_end_lam:.1f>> K at the last drawn node, against <<fig9_gap_bed_min:.1f>> to <<fig9_gap_bed_max:.1f>> K and "
    "<<fig9_gap_mem_end:.1f>> K with <<lam_own:g>>, and the bare length is <<length_lam:.1f>> mm against <<length_base:.1f>> mm.\n\n"
    "The run with the held feed state uses equal cells and first-order convection.",
    x=100 * Q["mem_X"], h=100 * Q["held_X"], lam_own=C.lam0, lam_held=M.HELD["lam0"])

# %% [markdown]
# **Oxygen in stages (Figs. 12 and 13).** The same model with the flux condition, each stage a bed in series:

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for n, col in ((3, "C1"), (10, "C2")):
    run = lab.fig12(n)["run"]
    ax[0].plot(1e3 * run["z"], run["T"] - KELVIN, col, label=f"page, {n} stages")
    ax[1].plot(1e3 * run["z"], run["X"], col, label=f"page, {n} stages")
    z = M.FIG12_Z[n]
    ax[0].plot(1e3 * z, np.interp(z, *DATA["fig12"][f"{n}_stages"]) - KELVIN, "o", color=col, mfc="none")
    ax[1].plot(1e3 * z, np.interp(z, *DATA["fig13"][f"{n}_stages"]), "o", color=col, mfc="none")
ax[0].set(xlabel="z (mm)", ylabel="temperature (°C)", title="Circles: Fig. 12 at the scored positions (model)")
ax[1].set(xlabel="z (mm)", ylabel="methane conversion", title="Circles: Fig. 13 at the same positions (model)")
ax[0].legend()
ax[1].legend()
fig.tight_layout()
plt.show()
say("Behind the spikes, over the whole tube, the rms differences are <<c8a_T_3:.1f>> K and <<c8a_X_3:.3f>> in conversion for three stages, "
    "<<c8a_T_10:.1f>> K and <<c8a_X_10:.3f>> for ten. With the later oxygen at 298 K instead of 873 K the three-stage "
    "difference is <<staged_cold_T_3:.1f>> K. Feeding a third or a tenth of the oxygen lowers the first level to "
    "<<a:.0f>> and <<b:.0f>> °C, but the later stages run hotter: from 20 mm behind the last injection the bed still reaches "
    "<<staged_last_3:.0f>> °C with three stages and <<staged_last_10:.0f>> °C with ten, against <<staged_last_1:.0f>> °C with all "
    "oxygen at the inlet. With three stages every injection has a spike of its own: the bed rises by at least "
    "<<staged_rise_3_min:.0f>> K and reaches <<staged_peak_3_2:.0f>> and <<staged_peak_3_3:.0f>> °C behind the second and the third "
    "injection. The paper gives an axial temperature peak of 985 K (<<pk:.0f>> °C) for three stages (p. 1611). With ten stages the "
    "second and the third injection only warm the bed, by at most <<staged_rise_10_max:.0f>> K. The cooler bed delivers less hydrogen "
    "in the same tube with the same total oxygen: <<staged_less_3:.0f>> and <<staged_less_10:.0f>> % less than with all oxygen at "
    "the inlet, <<staged_less_3_cold:.0f>> and <<staged_less_10_cold:.0f>> % less when the later oxygen enters at 298 K instead of "
    "the chosen 873 K. For ten stages the paper gives 21 % less than adiabatic and 23 % less than isothermal (p. 1611); here it is "
    "<<staged_less_10:.1f>> and <<staged_less_iso_10:.1f>> %.", a=Q["level_third"] - KELVIN, b=Q["level_tenth"] - KELVIN,
    pk=985 - KELVIN)

# %% [markdown]
# ### R3. How long the bare part must be

# %%
lims = np.linspace(925, 1050, 26)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, style, name in (({}, "C0", "base case"), (dict(reform=0.5), "C1--", "reforming rate halved"),
                       (dict(reform=2.0), "C2--", "reforming rate doubled"), (M.ALL_CHANGES, "C4:", "all changes of the scan")):
    b = lab.bed(membrane=False, **k)
    ax[0].plot(lims - KELVIN, [1e3 * b.bare_length(T) for T in lims], style, label=name)
ax[0].axvline(Q["level_inlet_C"], color="k", lw=1, ls="-.", label="level")
ax[0].set(xlabel="limit of the membrane (°C)", ylabel="bare length needed (mm)", ylim=(0, 18), title="Bare length against the limit of the membrane")
ax[0].legend()
zb = np.array([6, 10, 50, 100])
ax[1].plot(zb, [Q[f"loss_{z}mm"] for z in zb], "o-", label="hydrogen lost (%)")
ax[1].plot(zb, [Q[f"extra_{z}mm"] / 10 for z in zb], "s--", label="tube to add for the same hydrogen (cm)")
ax[1].set(xlabel="bare length (mm)", title="What the bare part costs")
ax[1].legend()
fig.tight_layout()
plt.show()

# %%
say("**Length.** With the printed feed and flow the bed falls through 700 °C at <<length_base:.1f>> mm. Over <<length_runs:d>> runs with other "
    "conductivities, mixing, velocities and effectiveness factors the length is <<length_min:.1f>> to <<c4_length_max:.1f>> mm; the largest has "
    "all changes together. In the inset of Fig. 9 the packed-bed curve crosses 700 °C at <<inset_mm:.1f>> mm. The reforming rate "
    "matters more than these: halved it gives <<length_reform_half:.1f>> mm, for which 6 mm is not enough, doubled <<length_reform_double:.1f>> mm. At a constant 3 bar the length is "
    "<<length_3bar:.1f>> mm. With the interstitial velocity in $D_z$ alone it is <<length_interstitial:.1f>> mm.\n\n"
    "**Other limits.** <<length_1000:.1f>> mm for 727 °C, <<length_950:.1f>> mm for 677 °C, <<length_930:.1f>> mm for "
    "657 °C and <<length_925:.0f>> mm for 652 °C. For a limit below <<level_outlet_C:.0f>> °C, the level at the "
    "outlet pressure, there is no bare length: the bed without membrane stays too hot over the whole tube.\n\n"
    "**It is not a number for another reactor.** The length grows with the flow per area: <<length_flow2:.1f>>, "
    "<<length_flow5:.0f>> and <<length_flow10:.0f>> mm at 2, 5 and 10 times the flow and the same pressure profile. A colder feed is less simple. Without back-conduction "
    "(plug flow) a feed of 400 °C moves the hottest point in to <<cold_plug_peak_mm:.0f>> mm. With conduction a bed that is lit keeps its spike "
    "at the inlet, and the length is <<cold_lit_mm:.1f>> mm. At 300 °C the model has both a lit state "
    "(<<l:.0f>> °C at the end) and an unlit one (<<u:.0f>> °C).", l=Q["cold300_lit"] - KELVIN, u=Q["cold300_unlit"] - KELVIN)
say("**Cost.** Six bare millimetres cost <<loss_base:.2f>> % of the hydrogen, <<loss_min:.2f>> to <<c5_loss_max:.2f>> % over <<loss_runs:d>> runs (the base case, lower conductivity, lower effectiveness, "
    "reforming rate halved and doubled, all changes together). "
    "The loss can be made up with <<extra_6mm:.0f>> mm more tube at the same pressure gradient. Longer bare parts cost more: "
    "<<loss_10mm:.1f>> % for 10 mm, <<loss_50mm:.1f>> % for 50 mm and <<loss_100mm:.1f>> % for 100 mm "
    "(<<extra_10mm:.0f>>, <<extra_50mm:.0f>> and <<extra_100mm:.0f>> mm of extra tube). With half the permeance of the membrane of the "
    "paper the loss of six bare millimetres is <<loss_half_perm:.2f>> %; with twice the permeance it is below 0.01 %, "
    "because the tube then takes out all the hydrogen (separation factor <<sep_double_perm:.6f>>).")

# %% [markdown]
# ### R4. The level, and what moves it
#
# The paper asks that the temperature at the membrane wall "remains below a limit determined by the membrane stability" (p. 1611)
# and advises to keep the membrane out of the inlet region. This page applies the same limit to the bed behind the inlet.

# %%
P = np.geomspace(1, 10, 25)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for o, col in ((0.40, "C3"), (0.379, "C0"), (0.35, "C1"), (0.30, "C2"), (0.25, "C4")):
    ax[0].plot(P, [M.level(thermo, p, M.feed_moles(o)) - KELVIN for p in P], col, label=f"{o:g}")
for h, col in ((1.621, "C0"), (2.0, "C1"), (2.5, "C2"), (3.0, "C4")):
    ax[1].plot(P, [M.level(thermo, p, M.feed_moles(h2o=h)) - KELVIN for p in P], col, label=f"{h:g}")
for a, t, n in zip(ax, ("O2/CH4", "H2O/CH4"), ("H2O/CH4 = 1.621", "O2/CH4 = 0.379")):
    a.axhspan(600, 700, color="0.5", alpha=0.15)
    a.set(xlabel="pressure (bar)", ylabel="level (°C)", xscale="log", ylim=(580, 800), title=f"{n}; band: printed limits of the membrane")
    a.set_xticks([1, 2, 3, 5, 10], ["1", "2", "3", "5", "10"])
    a.legend(title=t)
fig.tight_layout()
plt.show()

# %%
say("**Pressure.** The level reaches 700 °C at <<c6_P700:.2f>> bar (<<xf:.2f>> bar with the equilibrium constants of `C2.1`); it is <<a:.0f>> °C at 3 bar and <<b:.0f>> °C at 10 bar. Pressure holds back the reforming, "
    "so less heat is taken up. If a bed loses heat to its surroundings, for example enough to settle about <<dl:.0f>> K lower near 1 bar, 700 °C is reached only near "
    "<<pl:.1f>> bar (the same loss at every pressure). For isothermal operation the paper reports that in the membrane reactor the methane "
    "conversion increases at higher pressures, \"reaching 100% at 2 bar\", and that \"at 3 bar the separation factor becomes 100%\" "
    "(p. 1609). Here, in the adiabatic bed, at 3 bar "
    "the membrane takes out <<removed_3bar:.2f>> mol of hydrogen per mol of methane, against <<removed_base:.2f>> in the base case.\n\n"
    "**Feed, near 1 bar.**\n\n| change | level at the inlet | hydrogen removed per CH4 |\n|---|---|---|\n"
    "| base case | <<level_inlet_C:.0f>> °C | <<removed_base:.2f>> |\n"
    "| O2/CH4 = 0.30 | <<c:.0f>> °C | <<removed_less_o2:.2f>> |\n"
    "| H2O/CH4 = 3 | <<d:.0f>> °C | <<removed_more_steam:.2f>> (raising the steam is not counted) |\n"
    "| feed 100 K colder | <<e:.0f>> °C | <<removed_colder:.2f>> |\n\n"
    "**A limit of 600 °C** lies below the level even near 1 bar. With a membrane from 6 mm on, the bed falls below 600 °C only at "
    "<<below_600C:.0f>> mm, by the hydrogen removal itself.",
    a=Q["level_3bar"] - KELVIN, b=Q["level_10bar"] - KELVIN, c=Q["level_less_o2"] - KELVIN, d=Q["level_more_steam"] - KELVIN,
    e=Q["level_colder_feed"] - KELVIN, pl=Q["P700_loss"],
    xf=XF, dl=M.LOSS_DROP)
say("**Where the level stops being the hottest temperature.** With a membrane from 6 mm on, a feed at 600 °C and H2O/CH4 = 2 - O2/CH4, "
    "the bed from 20 mm on stays at least <<m:.1f>> K below its level for O2/CH4 of 0.379 and 0.40 at 1.1, 5 and 10 bar. At 1.1 bar, "
    "for that feed, the sign changes at O2/CH4 = <<flip_o2:.3f>>. At 0.42 the methane runs out, the surplus heat stays in the gas, "
    "and the bed ends <<h:.0f>> K above its level. A hotter feed or more steam at the same oxygen brings the end above the level "
    "sooner: at 1.1 bar the bed ends <<end_above_steam3:.1f>> K above its level for O2/CH4 0.40 with H2O/CH4 3 and the feed at 600 °C, "
    "and <<end_above_hot:.1f>> K above it for the paper's feed entering at 700 °C. "
    "For the paper's oxygen and a feed at 600 °C more steam still helps: H2O/CH4 3 instead of 1.621 lowers the hottest temperature "
    "from 20 mm on by <<steam_lowers:.0f>> K at 1.1 bar.", m=-Q["c11_hotter"], h=Q["over_ratio_end"])

# %% [markdown]
# ## Validation
#
# - **The level by two routes.** The end of the bare bed at constant pressure is compared with the algebraic level, also with the three rates changed
#   by factors of 0.3 to 10.
# - **The bare length by two routes.** Finite volumes against fourth-order collocation (`scipy.integrate.solve_bvp`) on the first 30 mm. Both use the
#   same rates, thermochemistry and dispersion, so this tests the numerics only.
# - **Orders.** *Self-convergence* takes the order from three grids (80, 160, 320 cells); the *order against a reference* uses
#   the collocation value.
# - **Stages in series.** The stages behind the first solved in plug flow instead of with dispersion.
# - **Balances** of C, H, O and heat are identities of the finite-volume form: they hold by construction, down to round-off.

# %%
a, r, t = Q["ladders"]
say("| check | value | window |\n|---|---|---|\n"
    "| bed end minus level, six sets of rates | below $10^{-2}$ K (here <<c3_level_gap:.1e>>) | 0.01 K |\n"
    "| bare length, finite volumes (limit) and collocation | <<fv_mm:.4f>> and <<colloc_mm:.4f>> mm | $10^{-4}$ relative |\n"
    "| self-convergence order: bare length, hydrogen removed, exit temperature | <<c9_order_length:.2f>>, <<c9_order_removed:.2f>>, <<c9_order_T:.2f>> | 1.8 to 2.2 |\n"
    "| order of the bare length against collocation | <<c9_order_exact:.2f>> | 1.8 to 2.2 |\n"
    "| three stages: largest change with plug flow behind the first | <<later_plug_gap:.2f>> K | 1 K |\n"
    "| C, H, O balance (identity) | below $10^{-9}$ (here <<c10_elements:.0e>>) | $10^{-9}$ |\n"
    "| heat balance over the heat of combustion of the feed (identity) | below $10^{-9}$ (here <<c10_heat:.0e>>) | $10^{-9}$ |\n"
    "| Jacobian against central differences | below $10^{-3}$ (here <<jacobian_error:.0e>>) | $10^{-3}$ |\n\n"
    "Limits of the ladders: bare length <<l:.4f>> mm (<<l1:.4f>> on the 160 cells used above), hydrogen removed <<m:.5f>> (<<m1:.5f>>), exit "
    "temperature <<n:.3f>> K (<<n1:.3f>>).", l=a["limit"], l1=a["values"][1], m=r["limit"], m1=r["values"][1], n=t["limit"], n1=t["values"][1])

# %%
# Claims. Windows C1 to C11 were set from planning runs with the values known.
BOUNDS = {
    "c1_fig7_rms_bed": (None, 2e-3, "chosen"), "c1_fig7_rms_mem": (None, 2e-3, "chosen"),
    "c2_sep_iso": (0.945, 0.955, "chosen"), "c3_level_gap": (None, 1e-2, "tolerance"),
    "c4_length_max": (None, 6.0, "chosen"), "c5_loss_max": (None, 0.35, "chosen"), "c6_P700": (3.2, 3.4, "chosen"),
    "c7_dip": (None, 3.0, "chosen"), "c8a_T_3": (None, 5.0, "chosen"), "c8a_T_10": (None, 5.0, "chosen"),
    "c8a_X_3": (None, 0.015, "chosen"), "c8a_X_10": (None, 0.015, "chosen"),
    "c8b_max_bed": (None, 5.0, "chosen"), "c8b_max_mem": (None, 5.0, "chosen"),
    "c9_order_length": (1.8, 2.2, "theory"), "c9_order_removed": (1.8, 2.2, "theory"), "c9_order_T": (1.8, 2.2, "theory"),
    "c9_order_exact": (1.8, 2.2, "theory"), "c9_route_gap": (None, 1e-4, "tolerance"), "c9_over_roundoff": (1e3, None, "theory"),
    "c10_elements": (None, 1e-9, "identity"), "c10_heat": (None, 1e-9, "identity"), "c11_hotter": (None, 0.0, "chosen"),
    "loss_double_perm": (None, 0.01, "chosen"),
    "later_plug_gap": (None, 1.0, "chosen"), "advice_gap": (None, 1e-2, "tolerance"), "jacobian_error": (None, 1e-3, "tolerance"),
}
VALUES = {  # relative tolerance, smaller than what the break row of each claim moves
    1e-3: ["level_3bar", "level_10bar", "level_less_o2", "level_more_steam", "level_colder_feed",
           "level_third", "level_tenth", "level_inlet_C", "level_warn_o2", "level_warn_cold",
           "level_warn_carbon", "cold300_unlit", "cold300_lit", "held_exit_200", "held_exit_400", "mem_T_exit"],
    1e-2: ["fig9_gap_bed_min", "fig9_gap_bed_max", "fig9_gap_mem_end", "held_X", "held_exit_800", "P700_loss", "o2_700C_10bar",
           "removed_base", "removed_less_o2", "removed_more_steam", "removed_colder", "mem_X", "below_600C", "length_min",
           "length_base", "length_1000", "length_950", "length_930", "length_925", "length_reform_half", "length_reform_double",
           "length_3bar", "length_flow2", "length_flow5", "length_flow10", "cold_lit_mm", "cold_plug_peak_mm", "loss_10mm",
           "loss_50mm", "loss_100mm", "extra_6mm", "extra_10mm", "extra_50mm", "extra_100mm", "loss_base", "loss_min", "inset_mm",
           "staged_less_3", "staged_less_10", "staged_less_iso_10", "flip_o2", "over_ratio_end",
           "end_above_hot", "end_above_steam3", "steam_lowers", "miss_excess", "carbon_max", "staged_less_3_cold", "staged_less_10_cold", "loss_half_perm",
           "staged_rise_3_min", "staged_rise_10_max"],
    5e-3: ["staged_last_3", "staged_last_10", "staged_last_1", "staged_peak_3_2", "staged_peak_3_3"],
    5e-2: ["fig13_iso_rms", "fig10_rms_PB", "fig10_rms_PBMR", "fig10_held_PB", "fig10_held_PBMR", "staged_cold_T_3", "staged_held_T_3"],
    1e-4: ["removed_3bar"],
}
for name, (lo, hi, basis) in BOUNDS.items():
    kw = {k: v for k, v in (("min", lo), ("max", hi)) if v is not None}
    claims.bound(name, Q[name], basis=basis, structural=name == "c10_elements",
                 note="planning value known when set" if basis == "chosen" else basis, **kw)
for rtol, names in VALUES.items():
    for name in names:
        claims.value(name, Q[name], rtol=rtol)
claims.says("at most 6", "c4_length_max")
claims.says("0.3", "loss_base")
claims.says("650", "level_inlet_C")
claims.says("3.3", "c6_P700")
claims.says("19", "fig9_gap_bed_min")
claims.says("22", "fig9_gap_bed_max")

# %% [markdown]
# **Break table.** Each row repeats a study with one change of the model or its input, passed as an argument, and must make the claims of that study fail.
# A change is not always an error: some rows are other valid forms of the same model.
# The balance of C, H and O is labelled structural: it follows from the stoichiometry and the flux form, and no row moves it.

# %%
BREAKS = [
    ("outlet pressure over the whole tube, isothermal", "fig7", dict(dp=0.0)),
    ("steam exponent 0.596 for 1.596 in the reforming rate", "fig7", dict(steam_exponent=0.596)),
    ("flux exponent 0.5 for 0.72", "fig7", dict(flux_exponent=0.5)),
    ("heat balance written for the temperature, Fig. 9", "fig9", dict(heat="temperature")),
    ("feed flux instead of the held feed state, Fig. 9", "fig9 held", dict(inlet="flux")),
    ("feed flux instead of the held feed state, cell size", "held cells", dict(inlet="flux")),
    ("a fifth less steam, Fig. 10", "fig10", dict(h2o=1.30)),
    ("feed flux instead of the held feed state, Fig. 10", "fig10 held", dict(inlet="flux")),
    ("other feed (O2/CH4 0.35), staged", "staged", dict(o2=0.35, h2o=1.65)),
    ("later oxygen at 600 K instead of 298 K", "staged cold", dict(T_ox=600.0)),
    ("later oxygen at 600 K instead of 298 K, hydrogen delivered (sensitivity)", "staged cold less", dict(T_ox=600.0)),
    ("1.1 bar replaced by 2.1 bar, feeds beyond the level", "feeds", dict(P=2.1)),
    ("half the permeance replaced by a quarter", "permeance", dict(half=0.25)),
    ("twice the permeance replaced by the printed permeance", "permeance", dict(double=1.0)),
    ("feed flux instead of the held feed state, three stages", "staged held", dict(inlet="flux")),
    ("reforming rate halved in every run of the scan", "length", dict(factor=0.5)),
    ("flow 20 % higher, bare lengths", "lengths", dict(flow=1.2)),
    ("inset read at 677 C", "inset", dict(T=950.0)),
    ("10 mm bare instead of 6 mm", "loss", dict(bare=0.010)),
    ("every bare inlet a fifth longer", "losses", dict(longer=1.2)),
    ("flow doubled, cold feed", "cold feed", dict(flow=2.0)),
    ("heat balance written for the temperature, cold feed", "cold feed", dict(heat="temperature")),
    ("reaction enthalpies frozen at 298 K", "levels", dict(frozen=True)),
    ("shift left out of the level", "levels", dict(shift=False)),
    ("heat balance written for the temperature, bed end", "level gap", dict(heat="temperature")),
    ("shift ten times slower, bed end", "level gap", dict(shift=0.1)),
    ("shift ten times slower, dip", "dip", dict(shift=0.1)),
    ("O2/CH4 0.42 at 1.1 bar", "hottest", dict(o2=(0.42,), pressures=(1.1,))),
    ("O2/CH4 0.43 instead of 0.42", "over the ratio", dict(o2=0.43)),
    ("sign change sought at 3 bar", "flip", dict(P=3.0)),
    ("flow 20 % higher, membrane bed", "remedies", dict(flow=1.2)),
    ("heat balance written for the temperature, new feeds", "advice", dict(heat="temperature")),
    ("O2/CH4 0.379 instead of 0.402, heat test", "miss", dict(o2=0.379)),
    ("paper's oxygen instead of O2/CH4 0.30, carbon", "carbon", dict(o2=0.379)),
    ("first-order (upwind) faces, ladders", "orders", dict(faces="upwind")),
    ("a value that does not depend on the grid", "round-off", dict(dp=0.0)),
    ("dispersion halved in the finite volumes only", "second route", dict(dispersion=0.5)),
    ("first-order (upwind) faces, 30 mm", "second route", dict(faces="upwind")),
    ("later oxygen at 298 K in the plug-flow route only", "later stages", dict(T_ox=298.15)),
    ("permeate leaves without its enthalpy", "closure", dict(permeate_heat=False)),
    ("O2 and H2 not scaled", "jacobian", dict(small=1.0)),
]
claims.define_rows([b[0] for b in BREAKS])
REGISTERED = {*BOUNDS, *(n for names in VALUES.values() for n in names)}
_t = time.time()
lines = []
for label, study, change in BREAKS:
    got = {k: v for k, v in STUDY[study](**change).items() if k in REGISTERED}
    for name, v in got.items():
        claims.breaks(label, name, v)
    moved = max(got, key=lambda k: abs(got[k] - Q[k]) / max(abs(Q[k]), 1e-12) if k != "c10_elements" else 0)
    lines.append(f"| {label} | {moved} | {Q[moved]:.4g} | {got[moved]:.4g} |")
TIMES["break table"] = time.time() - _t
display(Markdown("| change | claim it moves most | page | with the change |\n|---|---|---|---|\n" + "\n".join(lines)))

# %% [markdown]
# ## What pymrm adds
#
# The resolved inlet: a non-uniform grid with the full flux condition, solved for composition, temperature and flow as one
# system, and quick to repeat for the scans of bare length, feed and pressure. The code of the paper did more in other
# respects: two dimensions, the momentum balance and a porosity profile. The level is plain algebra and needs no pymrm; the
# stages, plug flow and collocation use scipy.
#
# ## Reuse
#
# Compute the level of your own feed first, then the bare length. `model.level_report` takes the pressure, the feed and its
# temperature. It warns when the feed brings nearly as much heat as complete reforming takes up, or more (with a membrane the
# bed can then end hotter than the level), when the feed is colder than 400 °C (the bed may not light), and when carbon can
# form at the level. It was run on these cases:

# %%
CASES = [("the paper's feed, 10 bar", 10.0, 0.379, 1.621, 873.15), ("less oxygen, more steam, colder feed", 10.0, 0.25, 3.0, 823.15),
         ("more oxygen", 1.1, 0.45, 1.55, 873.15), ("cold feed", 1.013, 0.379, 1.621, 623.15), ("little steam", 5.0, 0.20, 0.8, 873.15),
         ("more steam, O2/CH4 0.40", 1.1, 0.40, 3.0, 873.15), ("the paper's feed at 700 °C", 1.1, 0.379, 1.621, 973.15)]
rows = []
for name, p, o, h, T in CASES:
    r = M.level_report(thermo, cracking, p, o, h, T)
    rows.append(f"| {name} | {p:g} | {o:g} | {h:g} | {T - KELVIN:.0f} | {r['T'] - KELVIN:.0f} | {r['carbon']:.2f} | {'; '.join(r['warnings']) or 'none'} |")
display(Markdown("| case | bar | O2/CH4 | H2O/CH4 | feed (°C) | level (°C) | carbon activity | warnings |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(rows)))
say("In the model, bare beds with the first two feeds end within 0.01 K of these levels. At 10 bar the level is 700 °C for O2/CH4 = <<o2_700C_10bar:.3f>> "
    "(H2O/CH4 = 2 - O2/CH4, feed at 600 °C).\n\n"
    "The heat test compares the enthalpy of the feed with that of the end state in which all methane has reacted and all hydrogen "
    "is taken out, at the level minus <<margin:.0f>> K, a chosen margin. The paper chooses its feed by the same kind of balance (p. 1608). The margin is not always enough. At 10 bar, O2/CH4 0.402, H2O/CH4 1.3 and a feed at "
    "750 °C the function gives <<miss_warnings:d>> warnings, and the bed with a membrane from 6 mm on still ends <<miss_excess:.0f>> K above its level. "
    "The test is silent for "
    "H2O/CH4 + 2 O2/CH4 below 1, where the methane cannot react completely. At 1.1 bar it starts near O2/CH4 = <<o600:.2f>> for a "
    "feed at 600 °C and near <<o700:.2f>> for one at 700 °C (H2O/CH4 = 2 - O2/CH4).",
    margin=M.HEAT_MARGIN, o600=M.heat_warning_onset(thermo, 1.1, 873.15), o700=M.heat_warning_onset(thermo, 1.1, 973.15))

# %%
say("**What the function does not know:** the spike and its length, the radial profile, heat lost through the wall, whether the "
    "catalyst is active enough to reach equilibrium, and carbon behind the level. A membrane that drains the hydrogen raises the carbon "
    "activity along the tube, so no warning at the level does not exclude carbon further on. For O2/CH4 0.30 and H2O/CH4 1.621 near 1 bar "
    "the activity at the level is <<carbon_level:.2f>> with <<carbon_warnings:d>> warnings, while along the tube of the membrane bed from 20 mm on "
    "it reaches <<carbon_max:.1f>> and is above 1 from <<carbon_from_mm:.0f>> mm on. For the printed feed the largest value from 20 mm on is <<carbon_printed:.2f>>. "
    "Nearer the inlet, where little hydrogen has formed, the activity is above 1 for the printed feed too, over the first <<carbon_front_mm:.0f>> mm. The activity "
    "says that carbon can form, not that it does. Check your own bed with `model.carbon_activity`. Nitrogen is not in the balance: "
    "with air instead of oxygen it lowers the level.")

# %% [markdown]
# - **The bare length** for your flow: `Bed(thermo, Case(flow=..., reform=..., membrane=False)).solve().bare_length(T_limit)`.
#   `flow` is a multiple of the paper's flow per area, `reform` a factor on the reforming rate, `T_limit` is in K
#   (`bare_length(973.15)` for 700 °C; `bare_length(700)` raises) and the length comes back in m. Set `dp` (bar over the tube) and
#   `p_out` (bar) for your tube; for another tube length set `L` and `L_dp` to it. Set your feed too: `o2`, `h2o` (per CH4) and
#   `T_in` (K); otherwise the length is that of the paper's feed. More steam makes the bare part longer. Particle size, porosity and
#   solid density are constants at the top of `model.py`. Put in your own reforming rate first; it moves the length most. The function raises when the bed does not fall through the limit exactly once.
# - **The cost:** `Case(bare=...)` (the bare length in m) and `removed`.
# - **Related pages:** `H1.3` and `H1.6` before trusting the hydrogen flux of a better membrane (no gas film here), `H1.15` for
#   a permeate that is not at vacuum, `D3.8` for equilibrium outlets with more oxygen, `C2.2` for the range of the reforming
#   rate law, `I1.9` for reforming with CO2 removal.

# %%
print("runtime split in s (here", {k: round(v, 1) for k, v in sorted(TIMES.items(), key=lambda x: -x[1])[:6]}, f"all {time.time() - T_START:.0f})")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

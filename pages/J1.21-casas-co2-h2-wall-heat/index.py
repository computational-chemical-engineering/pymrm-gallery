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
# title: "CO2 and H2 on activated carbon: what the metal of a lab column adds to the capacity"
# description: "Adsorbers are sized on breakthrough curves measured in small steel columns. In the column model of Casas et al. (2012) for CO2 and H2 on activated carbon, the same clean bed without its metal keeps its heat and lets CO2 through after about 0.64 of the time (equal parts, 15 bar, 25 °C, wall coefficient and flow fitted by this page). The page holds the model against the thermocouples of 21 runs and gives a hand rule for the bed that keeps its heat."
# categories: [sec:J, struct:S4, struct:S5, struct:S7, struct:S10, tier:T2, data:tier4]
# date: 2026-12-25
# ---
#
# # CO2 and H2 on activated carbon: what the metal of a lab column adds to the capacity
#
# **Catalog ID:** `J1.21` · **Structures:** `S4`, `S5`, `S7`, `S10` · **Tier:** T2
#
# To size an adsorber, a vessel with a solid that takes one gas out of a mixture, people feed the mixture to a small clean
# column and record when that gas appears at the outlet. Casas et al. (2012) did this for CO2 and H2 on activated carbon in
# a column of 2.5 cm whose metal, tube and heating jacket together, can store far more heat than the carbon. **In their
# column model, with the wall coefficient and the flow fitted by this page to the measured temperatures of one run, the
# same clean bed without its metal keeps its heat and lets CO2 through after about 0.64 of the time (equal parts CO2 and
# H2, 15 bar, 25 °C); refits with other constants that follow all 21 runs no worse by the page's score (arrival times,
# highest readings and cooling together) gave between 0.52 and 0.70, which is what was tried and not an error margin.**
# The ratio belongs to this column: a longer bed, another flow or less metal changes it. For the first pass through a wide
# clean bed at feed temperature use the CO2 held per kg in the bed that keeps its heat: in the model it changes by less than 5 % from 1.2 to 5 m (25 to 75 % CO2, 15 bar, 25 °C) at the
# gas velocity of the lab column, and it is lower in a shorter or faster bed. No wide bed was
# measured, and the bed of a pressure swing cycle starts warm and partly loaded and needs a cycle model.
#
# To fit the model on the lab column and then set the heat transfer to the wall to zero is the authors' own route to a
# large bed (2013, p. 186), and they state that size and velocity change the times of their adiabatic cycle and not its
# performance (2013, pp. 185 and 188). The page adds the size of the effect for this column, a score of the lab
# column model against the 21 runs, which the authors also compare with their model in Figs. 7 and 9, and the refits. The
# hand rule was derived for this page; whether a textbook has it was not checked. The fitted model's highest temperatures,
# as a mean over the five thermocouples, lie below the measured ones in all 21 runs, by 3 to 4 K on average.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.26.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J1.21-casas-co2-h2-wall-heat"  # equals the page directory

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
# Imports. pymrm is used in model.py: ConvFluxTVD, construct_grad, construct_div, construct_convflux_upwind, NumJac,
# newton and checks.find_roots.
import re
import time
import warnings
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from pymrm import upwind
from pymrm.checks import check_jacobian
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}
B = {}          # every number that becomes a claim
NC = {}         # numbers that the text prints and that are no claim


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``, or from the numbers of the claims ``B``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name] if name in v else B[name] if name in B else NC[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


rms = lambda x: float(np.sqrt(np.mean(np.square(x))))

# %% [markdown]
# ## Background
#
# **Breakthrough.** A gas mixture enters a clean bed at one end. The carbon near the inlet fills with CO2, a front moves
# through the bed, and up to the breakthrough time pure H2 leaves at the other end. The *loading* is the amount held, in
# mol per kg of carbon. The time to breakthrough times the feed flow is the CO2 the bed can take in one pass.
#
# **Heat.** Adsorption releases heat, and warm carbon holds less. In a narrow metal column the heat goes into the metal around the bed. In
# a wide bed it stays with the carbon and the gas: the bed is then nearly *adiabatic*, it exchanges no heat with its
# surroundings. This page calls the two cases **the lab column** and **the bed that keeps its heat**.
#
# **What the authors say about it.** Their column was "insulated [...] to minimize heat losses at high temperature"
# (p. 145). The wall of their model is the steel tube together with the copper and brass shells of the heater (pp. 145 to
# 147), because "For the heat transfer the geometry of the column wall plays a crucial role" (p. 146). In their process study of 2013 they use the transport constants fitted on this column for a bed without heat
# transfer to the wall: "we assume adiabatic conditions hence the adsorbent bed and the gas flowing through the column are
# thermally insulated from the column wall, as it happens in industrial PSA plants" (2013, p. 186). They call the model
# "very sensitive to the details of the description of heat effects, particularly regarding temperature and adsorption
# capacity" (2012, p. 153). A comparison of the two beds, or a size of the effect, was not found in the three papers read
# (2012, 2013 and Schell et al. 2012). Of the works that the 2012 paper cites only Schell et al. (2012) was read; not read are,
# among others, Ruthven (1984), Kim et al. (1994), Lopes et al. (2011) and Mulgundmath et al. (2012).
#
# **Against the related pages.** `J1.18` treats a hydrogen bed at one temperature, `J1.26` weighs heat against the uptake
# rate in a cooled temperature swing step, and `J1.16` runs a cycle. This page asks what the metal of the measuring column
# does to the number that is scaled up.

# %% [markdown]
# ## The published model
#
# Casas et al. (2012), pp. 147 to 152. One space coordinate $z$; $c = p/(RT)$; components H2 and CO2 in helium, which
# fills the bed at the start and is taken as not adsorbed.
#
# Total and component balances (Eqs. 1, 2) with a linear driving force (Eq. 3):
#
# $$\varepsilon_t \frac{\partial c}{\partial t} + \frac{\partial (uc)}{\partial z} + \rho_b\sum_j\frac{\partial q_j}{\partial t} = 0,
# \qquad
# \varepsilon_t \frac{\partial c_i}{\partial t} + \frac{\partial (uc_i)}{\partial z} + \rho_b\frac{\partial q_i}{\partial t}
# - \varepsilon_b\frac{\partial}{\partial z}\Big(D_L c\frac{\partial y_i}{\partial z}\Big) = 0,
# \qquad \frac{\partial q_i}{\partial t} = k_i(q_i^* - q_i).$$
#
# Heat balances of the bed (Eq. 5) and of the metal (Eq. 6), with $C_g = \sum c_iC_i$ and $C_{ads} = \sum q_iC_i$ (Eqs. 11, 12):
#
# $$(\varepsilon_tC_g + \rho_bC_s + \rho_bC_{ads})\frac{\partial T}{\partial t} - \varepsilon_t\frac{\partial p}{\partial t}
# + uC_g\frac{\partial T}{\partial z} - \rho_b\sum_j(-\Delta H_j)\frac{\partial q_j}{\partial t}
# + \frac{2h_L}{R_i}(T-T_w) - \varepsilon_b\frac{\partial}{\partial z}\Big(K_L\frac{\partial T}{\partial z}\Big) = 0,$$
#
# $$\frac{\partial T_w}{\partial t} = \frac{2\pi}{C_wa_w}\big(h_LR_i(T-T_w) - h_WR_o(T_w-T_{amb})\big).$$
#
# Sips isotherm for the mixture (Eqs. 14, 15), called "an empirical competitive adsorption isotherm" (p. 149):
#
# $$q_i^* = \frac{q_{si}(K_ip_i)^{s_i}}{1+\sum_j(K_jp_j)^{s_j}},\quad q_{si}=\omega_ie^{-\theta_i/RT},\quad
# K_i=\Omega_ie^{-\Theta_i/RT},\quad s_i=s_{1i}\,\mathrm{atan}(s_{2i}(T-T_{ref,i}))+s_{ref,i}.$$
#
# The velocity follows from the Ergun equation (Eq. 10, p. 148) and the gas is ideal (Eq. 9; the compressibility factor lies between 0.9
# and 1, p. 148); this page keeps the pressure constant. Dispersion: $D_L = 0.7D_m + 0.5\,d_pu/\varepsilon$ (Eq. 19) and $K_L = D_LC_g$ (p. 151). At the inlet the flux of each
# component and of heat is that of the feed, at the outlet the gradients vanish. Breakthrough is the time "when the mole
# fraction of the component of choice becomes larger than 0.002" (p. 158).
#
# | symbol | code | symbol | code |
# |---|---|---|---|
# | $y_{CO_2}$ in the feed | `Bed.y` | $h_L$, $h_W$ | `Bed.hL`, `Bed.hW` |
# | feed flow at $p$, $T$ | `Bed.Q` | $C_s$, $C_w$ | `Bed.Cs`, `Bed.Cw` |
# | $\varepsilon_b$, $\varepsilon_t$ | `Bed.eps_b`, `Bed.eps_t` | $-\Delta H_i$ | `Bed.dH_CO2`, `Bed.dH_H2` |
# | $q_i^*$ | `loadings(T, p_H2, p_CO2)` | $k_i$ | `Bed.k_CO2`, `Bed.k_H2` |
#
# **The bed that keeps its heat** is the same model with $h_L = 0$ and no wall balance, as the authors implement it in 2013
# (p. 186).

# %% [markdown]
# ## Parameters and assumptions
#
# Printed (Tables 2 to 4, pp. 150 and 152): $L$ = 1.20 m, $R_i$ = 0.0125 m, $R_o$ = 0.02 m, $\varepsilon_b$ = 0.403,
# $\varepsilon_t$ = 0.742, $\rho_b$ = 507 kg/m³, $d_p$ = 3 mm, $C_s$ = 1000 J/(kg K), $C_w$ = 4·10⁶ J/(m³ K),
# $D_m$ = 4.3·10⁻⁶ m²/s, heats released 26 kJ/mol (CO2) and 9.8 kJ/mol (H2), $k$ = 0.15 1/s (CO2) and 1.0 1/s (H2),
# $h_W$ = 5 W/(m² K), the Sips constants, and a feed of 10 cm³/s (p. 146), read at the pressure and temperature of the
# column. $R_o$ and $C_w$ are lumped values for the steel tube and these shells (Table 2). The two $k$ and $h_W$ are the authors' fits to the
# reference run (pp. 149 and 152).
#
# Two reading notes. Table 4 (p. 152) prints the unit mol/m³ for the saturation loading beside mol/kg for its prefactor; Schell et al. print
# the same numbers in mmol/g, and mol/kg is used here. The 2013 paper gives the inner radius as 2.5 cm in the text (p. 185) and as 0.0125 m
# in its Table 4 (p. 189); the page uses 0.0125 m.
#
# CHOSEN by the page, because the papers do not print them:
#
# - **Gas heat capacities:** He 20.8, H2 29.0, CO2 42.0 J/(mol K). The paper uses averages over 298 to 373 K at 15 bar (pp. 148 and 150) and
#   does not print the numbers (Table 2 prints a unit and no value); the page's values are CHOSEN.
# - **$h_L$ = 55.6 (p/15 bar)^0.32 W/(m² K) and one velocity factor 0.863** (feed over 10 cm³/s). Both were fitted by the
#   page's makers to the measured temperatures of the reference run (equal parts CO2 and H2, 15 bar, 25 °C); the exponent
#   is the printed $\eta_2$ of Table 3. The authors also adjusted the velocity, per run (p. 153), and "view" their values
#   "as rather accurate estimates of the real velocities" (p. 158); for the reference run they call the deviation "very small"
#   (p. 153), see R1. The page does not say that the flow was low: with the flow as set, a capacity larger by a fifth follows
#   the runs as well (R1).
# - $u$ and $\varepsilon$ in Eq. 19 are the feed velocity and $\varepsilon_b$. Below 1 Pa the isotherm goes on linearly to
#   zero, because its slope is infinite at $p_i = 0$. The effect of the dispersion is in R3, that of the floor under *Validation*.
#
# Assumed by the paper and by this page: one temperature over the radius, no heat conduction along the wall, ideal gas (the paper
# gives a compressibility factor between 0.9 and 1, p. 148) and a mixture isotherm built from single-gas data (held against binary
# measurements under *Validation*). Assumed by this page only: constant pressure. The paper solves the Ergun equation (Eq. 10, p. 148);
# the size of the pressure drop for this bed is printed below.

# %%
REF = M.Bed()                              # the reference run with the page's fits
A = np.pi * REF.Ri ** 2
aw = np.pi * (REF.Ro ** 2 - REF.Ri ** 2)


def store(bed):
    """Heat the metal holds per degree, over that of the carbon: C_w a_w / (rho_b C_s A)."""
    return bed.Cw * bed.wall * np.pi * (bed.Ro ** 2 - bed.Ri ** 2) / (bed.rho_b * bed.Cs * np.pi * bed.Ri ** 2)


B["wall_over_carbon"] = store(REF)
say("**The metal as a heat store.** Per metre of column the metal (tube and heating jacket, lumped as in Table 2) holds $C_wa_w$ = <<w:.0f>> J/(m K) and the carbon "
    "$\\rho_bC_s\\pi R_i^2$ = <<c:.0f>> J/(m K): the metal can store <<wall_over_carbon:.1f>> times as much heat per degree.",
    w=REF.Cw * aw, c=REF.rho_b * REF.Cs * A)

NU = M.printed_nusselt(replace(REF, Q=1e-5))
READ = {(k, l, i): M.printed_nusselt(replace(REF, Q=1e-5), K_from=k, length=l, interstitial=i)["hL"]
        for k in ("D_L", "0.7 D_m", "D_m") for l in ("dp", "2 R_i") for i in (False, True)}
print("h_L in W/(m2 K) from Nu = 41.13 Re^0.32 exp(-6 dp/2R_i) at 10 cm3/s, 15 bar, 25 C, equal parts CO2 and H2")
print(f"{'K_L / C_g':>10} {'Re on dp':>10} {'(interst.)':>10} {'Re on 2R_i':>11} {'(interst.)':>10}")
for k in ("D_L", "0.7 D_m", "D_m"):
    print(f"{k:>10} {READ[k, 'dp', False]:10.0f} {READ[k, 'dp', True]:10.0f} {READ[k, '2 R_i', False]:11.0f} {READ[k, '2 R_i', True]:10.0f}")
B["hL_printed"] = NU["hL"]
B["hL_reading_min"], B["hL_reading_max"] = min(READ.values()), max(READ.values())
say("**Why $h_L$ is fitted here.** The paper fits $Nu = h_L2R_i/K_L = \\eta_1Re^{\\eta_2}\\exp(-6d_p/2R_i)$ with "
    "$\\eta_1$ = 41.13 and $\\eta_2$ = 0.32 (p. 152, Table 3), and states $K_L = D_LC_g$ (p. 151). It does not print the length in $Re$. "
    "With $Re$ on the particle (<<re:.0f>>, viscosity 1.5·10⁻⁵ Pa s CHOSEN) this gives <<hL_printed:.0f>> W/(m² K); the twelve readings tried "
    "(three for $K_L$, two lengths, superficial or interstitial velocity) give <<hL_reading_min:.0f>> to <<hL_reading_max:.0f>>. "
    "In this model the temperature lines drawn in Fig. 4 are followed with 61 W/(m² K) (R1). Which reading the authors used is not known here, so the "
    "page fits $h_L$ and does not use the expression.", re=NU["Re"])
_mu, _M = 1.5e-5, REF.y * 44.01e-3 + (1 - REF.y) * 2.016e-3          # viscosity CHOSEN, molar mass of the feed
_u = REF.Q / A
_dp = REF.L * (150 * _mu * (1 - REF.eps_b) ** 2 / (REF.eps_b ** 3 * REF.dp ** 2) * _u
               + 1.75 * (1 - REF.eps_b) * (REF.p * _M / (M.R * REF.T0)) / (REF.eps_b ** 3 * REF.dp) * _u ** 2)
say("**Pressure drop.** Eq. 10 of the paper, with the viscosity 1.5·10⁻⁵ Pa s (CHOSEN) and the flow of the reference run, gives <<dp:.0f>> Pa over the bed, "
    "<<rel:.1e>> of the pressure of 15 bar; the page keeps the pressure constant.", dp=_dp, rel=_dp / REF.p)

# %% [markdown]
# ## The data
#
# - **Thermocouples of 21 runs** at 10, 35, 60, 85 and 110 cm (Figs. 7 and 9 of the 2012 paper, vector graphics): time at
#   which the reading passes the set temperature + 12 K (the *arrival* of the CO2 front), highest reading, last reading, and
#   the cooling curve. The same features of the authors' simulated lines, for 20 runs. In the run at 25 °C, 35 bar and equal
#   parts, the last symbol of each thermocouple lies on the frame of the panel, 5 to 11 K above the cooling curve; these
#   five symbols are left out (sidecar). In the run at 45 °C, 5 bar and 25 % CO2 the model does not reach + 12 K beyond
#   10 cm: there model and measurement are compared at + 8 K, so that all 84 arrivals from 35 to 110 cm count.
# - **Table 5** (p. 158): 24 pairs of SIMULATED breakthrough times. **Fig. 11** (p. 159): SIMULATED pure H2 per pass and
#   recovery of nine runs with equal parts.
# - **Pressures as drawn.** Fig. 11 draws the runs with equal parts at 5, 11, 16, 26 and 37 bar (25 °C) and at
#   5, 9, 14 and 26 bar (45 °C), where Table 5 and Figs. 6 to 9 name 5, 10, 15, 25 and 35 bar. R1 scores both.
# - **Binary loadings** at 25 °C and 20 to 80 bar (Schell et al. 2012, Fig. 8), for the mixture isotherm.
# - **Refits:** constants, velocities and scores of the versions of the model in R3, computed with a second code (the scores of four of them with the model of this page; see the sidecars).
#
# Left out: the outlet curves of Figs. 4, 6 and 8 (the volume of the piping to the analyser is not printed), Fig. 5 (the first
# estimates of the authors, not used here), and the runs at 65 and 100 °C, which the authors do not discuss further (p. 151).

# %%
features = load_data("casas-2012-fig7-fig9-thermocouple-features.csv", page=PAGE)
thinned = load_data("casas-2012-fig7-fig9-thermocouples-thinned.csv", page=PAGE)
fig4_points = load_data("casas-2012-fig4-temperature-points.csv", page=PAGE)
fig4_lines = load_data("casas-2012-fig4-temperature-lines.csv", page=PAGE)
table5 = load_data("casas-2012-table5.csv", page=PAGE)
fig10 = load_data("casas-2012-fig10-velocity.csv", page=PAGE)
fig11 = load_data("casas-2012-fig11.csv", page=PAGE)
binary = load_data("schell-2012-fig8-binary.csv", page=PAGE)
refit_uf = load_data("refit-velocities.csv", page=PAGE)
refit_scores = load_data("refit-scores.csv", page=PAGE).set_index("refit")
runs = M.Runs(features, thinned)
print(cite_data(load_meta("casas-2012-table5.csv", page=PAGE)))
print(cite_data(load_meta("schell-2012-fig8-binary.csv", page=PAGE)))
print(f"{len(runs.keys)} runs, {5 * len(runs.keys)} thermocouple records, {len(table5)} conditions in Table 5")

# %% [markdown]
# ## PyMRM implementation
#
# `model.Column` solves many beds in one Newton system, with the axes (case, z, field) and four fields per cell: $y_{H_2}$,
# $y_{CO_2}$, $T$ and the molar flux $F = uc$ at the downstream face. The total balance is the row that gives $F$: at constant
# pressure it holds no other time derivative that could. The loadings and the wall temperature need no unknowns of their
# own: Eqs. 3 and 6 are linear in them, so the implicit time step eliminates them exactly.
#
# - **Faces.** `ConvFluxTVD` (van Leer) gives $y$ and $T$ on the faces with its exact Jacobian; `construct_grad` the slopes and
#   `construct_convflux_upwind` the flow, both assembled once. A `NumJac` function turns seven face values into the fluxes of H2,
#   CO2, all moles and enthalpy; `construct_div` closes the balances. What leaves one cell enters the next, so moles and
#   enthalpy are conserved. The heat balance is Eq. 5 in this form: the enthalpy flux is that of the moles that cross the face
#   plus conduction. (Eq. 5 leaves out the small heat carried by dispersion; the form used here includes it.)
# - **Boundaries.** At $z = 0$ the flux through the face is that of the feed: $y = y_{feed}$, $T = T_{feed}$ in the convective
#   part and no dispersive flux. At $z = L$ the gradients vanish.
# - **Time.** Second-order backward differences, 160 steps to just beyond breakthrough (240 for lean feeds), each case with its own time step.
#   Unknowns are scaled to order one ($T/100$ K, $F/F_{feed}$).
#
# Standard grid: 100 cells; 60 cells for the 21 runs, as in the refits.

# %%
_col = M.Column([REF, replace(REF, hL=0.0)], 6)
_rng = np.random.default_rng(1)
_v = np.stack([_rng.uniform(0.2, 0.6, (2, 6)), _rng.uniform(0.1, 0.4, (2, 6)), _rng.uniform(3.0, 3.6, (2, 6)),
               _rng.uniform(0.5, 1.0, (2, 6))], -1)
_z = np.zeros((2, 6))
_old = (_col._hold(REF.T0 + _z, _z, _z, _z, _z), _z, _z, REF.T0 + _z)
_J = check_jacobian(lambda x: _col.residual(x, _old, np.full((2, 1), 2.0)), _v)
print(f"Jacobian against central differences: ok = {_J['ok']}")
assert _J["ok"]

# %% [markdown]
# ### Check values
#
# Before the first result, 77 values from a second code (closed forms, the front theory by another root finder, and an explicit
# finite-volume march) are compared with the functions of this page. The march rows are Richardson values from three grids.

# %%
_s = time.time()
LADDER_BEDS = {"lab": REF, "adiabatic": replace(REF, hL=0.0), "lab_hW0": replace(REF, hW=0.0),
               "lab_wall_tenth": replace(REF, wall=0.1)}
GRIDS = (50, 100, 200)
LAD = M.cell_count_study(LADDER_BEDS, GRIDS)
limit = lambda name, key, i=None: M.orders([LAD[name][n][key] if i is None else LAD[name][n][key][i] for n in GRIDS])[1]


def closed_checks(bed=REF):
    """The rows of the check table that need no march."""
    c = {}
    p = bed.p
    c["q_H2_feed_298K"], c["q_CO2_feed_298K"] = M.loadings(298.15, p / 2, p / 2)
    c["q_H2_pure_298K"] = M.loadings(298.15, p, 0.0)[0]
    c["q_CO2_feed_350K"] = M.loadings(350.0, p / 2, p / 2)[1]
    c["q_CO2_feed_298K_langmuir"] = M.loadings(298.15, p / 2, p / 2, langmuir=1)[1]
    c["q_CO2_pure_298K_1bar"] = M.loadings(298.15, 0.0, 1e5)[1]
    s = M.SIPS["CO2"]
    c["s_CO2_298K"] = s[4] * np.arctan(s[5] * (298.15 - s[7])) + s[6]
    for tag, b in {"ref": bed, "lo": replace(bed, y=0.25, p=5e5), "hi": replace(bed, p=35e5), "warm": replace(bed, T0=318.15)}.items():
        f, h = M.fronts(b), M.hand_rule(b)
        c |= {f"front_{k}_{tag}": f[k] for k in ("T1", "T2", "y2", "F1", "F2", "q2")}
        c |= {f"front_tCO2_{tag}_s": f["tCO2"], f"front_tH2_{tag}_s": f["tH2"], f"hand_T2_{tag}": h["T2"],
              f"hand_q2_{tag}": h["q2"], f"iso_tCO2_{tag}_s": M.isothermal_front(b)}
    c["wall_heat_capacity_J_per_m_K"], c["wall_over_carbon"] = bed.Cw * aw, B["wall_over_carbon"]
    for tag, (y, p) in {"ref": (0.5, 15e5), "y25p15": (0.25, 15e5), "y50p5": (0.5, 5e5), "y75p15": (0.75, 15e5)}.items():
        c[f"slice_T_{tag}"] = M.slice_temperature(replace(bed, y=y, p=p))
    c["DL_ref"], c["KL_ref"], c["Re_dp_ref"], c["hL_printed_reading"] = NU["D_L"], NU["K_L"], NU["Re"], NU["hL"]
    return c


def march_checks(lim):
    c = {f"fv_tCO2_{k}_s": lim(k, "tCO2") for k in LADDER_BEDS}
    c |= {f"fv_tH2_{k}_s": lim(k, "tH2") for k in ("lab", "adiabatic")}
    c |= {f"fv_qCO2_{k}": lim(k, "qCO2") for k in ("lab", "adiabatic")}
    c["fv_ratio_t"] = c["fv_tCO2_adiabatic_s"] / c["fv_tCO2_lab_s"]
    c["fv_ratio_q"] = c["fv_qCO2_adiabatic"] / c["fv_qCO2_lab"]
    c["fv_Tmax_adiabatic"] = lim("adiabatic", "Tmax")
    return c | {f"fv_Tpeak_lab_{z}cm": lim("lab", "peaks", i) for i, z in enumerate((10, 35, 60, 85, 110))}


COMPUTED = closed_checks() | march_checks(limit)
CHECK = assert_check_values(COMPUTED, page=PAGE)
_fv = [k for k in CHECK if k.startswith("fv_")]
_times = [k for k in _fv if "_t" in k and "ratio" not in k or "qCO2" in k]
B["check_times"] = max(abs(CHECK[k]) for k in _times)
B["check_ratio"] = max(abs(CHECK[k]) for k in ("fv_ratio_t", "fv_ratio_q"))
TIMES["check values and grids"] = time.time() - _s
say("The <<n:d>> march rows use the same equations and nearly the same faces as this page, so they guard the transcription. The other "
    "<<m:d>> rows are closed forms and roots; the front theory among them is an independent route for the bed that keeps its heat (*Validation*).",
    n=len(_fv), m=len(CHECK) - len(_fv))

# %% [markdown]
# ## Results
#
# All batches of runs first; the sections below read from them.

# %%
_s = time.time()
NAN = float("nan")
T5 = [(float(r.T_C), float(r.y_CO2), float(r.p_bar)) for r in table5.itertuples()]
LENGTHS = [(1.2, 1), (1.2, 2), (1.2, 5), (2.4, 1), (5.0, 1)]          # m, times the feed velocity
FLOWS = (1, 2, 3, 4)                                                  # times 10 cm3/s
DIAMETERS = (0.05, 0.10, 0.20, 0.40)                                  # m
REFIT = {"base": {}, "Cs 768": {"Cs": 768.0}, "dH 33.8": {"dH_CO2": 33800.0}, "kCO2 0.336": {"k_CO2": 0.336},
         "beta 1.19": {}, "hL constant": {}, "Cw x0.5": {"Cw": 2e6}, "Cs 1200": {"Cs": 1200.0}, "dH 20": {"dH_CO2": 20000.0},
         "Cs 600": {"Cs": 600.0}, "dH 40": {"dH_CO2": 40000.0}, "axis 1.334 dH 19.3": {"dH_CO2": 19310.0}, "axis 1.5 dH 16": {"dH_CO2": 16000.0}}
BETA = {"beta 1.19": 1.19, "axis 1.334 dH 19.3": 1.334, "axis 1.5 dH 16": 1.5}      # reading of the thermocouple nearer the axis
LIVE = ("base", "dH 20", "Cs 600", "axis 1.5 dH 16")                              # the versions scored live: base and the ends of the range
UF_RUN = {(r.refit, r.T_set_C, r.y_CO2, r.p_bar): r.uf for r in refit_uf.itertuples()}
REF_RUN = (25.0, 0.5, 15.0)
FIG11 = [(float(r.T_C), 0.5, float(r.p_nominal_bar), float(r.p_drawn_bar), r.H2_mol, r.recovery) for r in fig11.itertuples()]
TIME_T5 = {(float(r.T_C), float(r.y_CO2), float(r.p_bar)): (r.t_H2_s, r.t_CO2_s) for r in table5.itertuples()}
F10 = {(float(r.T_C), float(r.y_CO2), float(r.p_nominal_bar)): 1 - r.rel_error for r in fig10.itertuples()}   # velocity of Fig. 10 over the set value


def refit_kw(name, **change):
    s = refit_scores.loc[name]
    return {"h0": float(s.h0), "a": float(s.a), **REFIT[name], **change}


def wide_column(D, keep_h=True, **kw):
    """The reference column at inner diameter ``D`` with the same 7.5 mm wall and the same velocity."""
    Ri = D / 2
    return replace(REF, Ri=Ri, Ro=Ri + 0.0075, Q=REF.Q * (Ri / REF.Ri) ** 2, hL=REF.hL * (1 if keep_h else REF.Ri / Ri), **kw)


def fig11_bed(row, drawn=True, **kw):
    """A run of Fig. 11 with the feed that Fig. 11 and Table 5 imply: H2 produced over recovery is the H2 fed until breakthrough."""
    T, y, pn, pd, H2, rec = row
    p = (pd if drawn else pn) * 1e5
    feed = H2 / rec / (1 - y) / TIME_T5[T, y, pn][1]                  # mol/s
    return M.Bed(p=p, T0=T + 273.15, y=y, Q=feed * M.R * (T + 273.15) / p, **{"hL": M.hl_law(p, 61.0), **kw})


def wall_beds(f=1.0):
    """Every bed with a wall whose time is quoted, with ``h_L`` multiplied by ``f`` (the break table uses 0.5)."""
    b = {("ref",): REF}
    b |= {("refit", k): M.refit_bed(REF_RUN, UF_RUN[(k, *REF_RUN)], **refit_kw(k)) for k in REFIT}
    b |= {("length", *x): replace(REF, L=x[0], Q=REF.Q * x[1]) for x in LENGTHS}
    b |= {("diameter", D, True): wide_column(D) for D in DIAMETERS}
    b |= {("diameter", D, False): wide_column(D, False) for D in DIAMETERS[:3]}
    b |= {("warm", d): replace(REF, warm=d) for d in (10.0, 20.0, 40.0)}
    b |= {("2013", q): M.Bed(p=34e5, T0=308.15, y=0.4, Q=q, hL=M.hl_law(34e5)) for q in (2e-5, REF.Q)}
    b |= {("flow", q, a): replace(REF, Q=q * 1e-5, hL=REF.hL * q ** a) for q in FLOWS for a in (0.0, 0.32) if q > 1 or a == 0}
    b |= {("tube",): replace(REF, Ro=REF.Ri + 0.002), ("fig10",): replace(REF, Q=F10[REF_RUN] * 1e-5),
          ("hLflow", 2): replace(REF, Q=REF.Q * 2, hL=REF.hL * 2 ** 0.32)}
    return {k: replace(v, hL=f * v.hL) for k, v in b.items()}


wall = wall_beds()
beds = dict(wall)
beds |= {("adiabatic", *k): M.without_wall(b) for k, b in wall.items() if k[0] not in ("diameter", "flow", "hLflow")}
beds |= {("T5", c): M.ref_bed(*c) for c in T5} | {("T5 adiabatic", c): M.ref_bed(*c, hL=0.0) for c in T5}
beds |= {("fig11", i, d): fig11_bed(r, d) for i, r in enumerate(FIG11) for d in (True, False)}
LEAN = [(25.0, y, 15.0) for y in (0.02, 0.04, 0.07, 0.10)] + [(25.0, 0.5, 1.0), (100.0, 0.5, 15.0)]
beds |= {("lean", c): M.ref_bed(*c, hL=0.0) for c in LEAN}
beds |= {("long", y): M.ref_bed(25.0, y, 15.0, hL=0.0, L=5.0) for y in (0.25, 0.75)}          # the bed that keeps its heat at 5 m, two more feeds
beds |= {("short",): replace(REF, hL=0.0, L=0.3)}                                             # and at 0.3 m
beds |= {("drawn",): replace(REF, hL=61.0, Q=0.871e-5), **{(k,): replace(REF, Q=1e-5, capacity=1.2, hL=v) for k, v in (("capacity", 70.0), ("adiabatic capacity", 0.0))}}
beds |= {("hL", f): replace(REF, hL=f * REF.hL) for f in (0.5, 2.0)}
OTHER = {"no dispersion": {"dispersion": 0.0}, "C_CO2 37": {"cp_CO2": 37.0}, "C_CO2 48": {"cp_CO2": 48.0}, "16 bar": {"p": 16e5, "hL": M.hl_law(16e5)}}
beds |= {("other", k): replace(REF, **v) for k, v in OTHER.items()} | {("adiabatic", "other", k): replace(REF, **{**v, "hL": 0.0}) for k, v in OTHER.items()}
beds |= {("floor", f): replace(REF, floor=f) for f in (0.1, 10.0)}
# lean feeds (more steps) and beds without dispersion have the steepest fronts, so they get batches of their own
steep = [[k for k in beds if k[0] == "lean"], [k for k in beds if k[-1] == "no dispersion"]]
S = M.march({k: b for k, b in beds.items() if k not in steep[0] + steep[1]})
S |= M.march({k: beds[k] for k in steep[0]}, steps=240) | M.march({k: beds[k] for k in steep[1]})
TIMES[f"{len(beds)} beds on 100 cells"] = time.time() - _s

_s = time.time()
SHOW = M.march({"lab": REF, "adiabatic": replace(REF, hL=0.0)}, t_end={"lab": 620.0, "adiabatic": 620.0}, steps=250, keep=True)
STORE = M.march({k: replace(REF, **v) for k, v in {"hW 0": {"hW": 0.0}, "hW 5": {}, "hW 8.8": {"hW": 8.8}, "tenth": {"wall": 0.1},
                                                   "tenth, hW 0": {"wall": 0.1, "hW": 0.0}}.items()},
                t_end=dict.fromkeys(("hW 0", "hW 5", "hW 8.8", "tenth", "tenth, hW 0"), 620.0), steps=250)
TIMES["reference pair and wall as a store"] = time.time() - _s


def score_runs(tag, make, beta=1.0, t_end=None, **kw):
    """The 21 runs on 60 cells with the beds of ``make(run)``, scored against the thermocouples."""
    res = M.march({k: make(k) for k in runs.keys}, n=60, t_end=t_end or {k: runs.t_end(k) for k in runs.keys})
    return runs.score(res, beta, **kw) | {"res": res}


_s = time.time()
SC = {"one factor": score_runs("one", lambda k: M.ref_bed(*k)),
      "adiabatic": score_runs("adiabatic", lambda k: M.ref_bed(*k, hL=0.0), t_end={k: max(runs.t_end(k), runs.obs[k]["t_last_35"]) for k in runs.keys}),
      "capacity": score_runs("capacity", lambda k: M.ref_bed(*k, Q=1e-5, capacity=1.2, hL=M.hl_law(k[2] * 1e5, 70.0, 0.245)))}
for name in LIVE:
    SC[name] = score_runs(name, lambda k: M.refit_bed(k, UF_RUN[(name, *k)], **refit_kw(name)), BETA.get(name, 1.0))
SC["authors"] = runs.score_drawn()
PLAT = SC["adiabatic"]["res"]                 # the bed that keeps its heat, run to the last reading at 35 cm
TIMES["seven versions of the 21 runs"] = time.time() - _s
print(f"{len(beds)} beds, {7 * len(runs.keys)} runs of the measured conditions")

# %% [markdown]
# ### R1. The lab column against 21 measured runs
#
# The page's two fitted numbers come from the reference run. The first line of the table uses them for all runs. The second line gives
# the model the freedom that the authors took, one velocity per run, and refits $h_L$ for all runs together.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
for i, z in enumerate((10, 35, 60, 85, 110)):
    a, b = fig4_points[fig4_points.z_cm == z], fig4_lines[fig4_lines.z_cm == z]
    ax[0].plot(a.t_s, a.T_K, "o", ms=2.6, mfc="none", color="0.45", label="measured (Fig. 4)" if i == 0 else None)
    ax[0].plot(b.t_s, b.T_K, "-", lw=0.9, color="tab:blue", label="authors' simulation" if i == 0 else None)
    ax[0].plot(SHOW["lab"]["t"], SHOW["lab"]["T"][:, i], "--", lw=1.4, color="tab:red", label="this page (h_L and velocity fitted to this run)" if i == 0 else None)
ax[0].set(xlabel="time [s]", ylabel="temperature [K]", title="Reference run: thermocouples at 10 to 110 cm", xlim=(0, 600))
ax[0].legend(fontsize=7)
for k, c, m in (("base", "tab:red", "o"), ("adiabatic", "tab:orange", "^")):
    x = np.concatenate([runs.obs[r]["peak"] for r in runs.keys])
    y = np.concatenate([M.peak(SC[k]["res"][r]["T"]) for r in runs.keys])
    ax[1].plot(x, y, m, ms=3.5, mfc="none", color=c, label={"base": "lab column (h_L law and one velocity per run fitted)", "adiabatic": "bed that keeps its heat (one velocity factor)"}[k])
_l = [315, 400]
ax[1].plot(_l, _l, "k-", lw=0.7)
ax[1].set(xlabel="highest reading, measured [K]", ylabel="computed [K]", title="21 runs, five thermocouples each")
ax[1].legend(fontsize=7)
fig.tight_layout()
plt.show()

print(f"{'':38s} {'arrival, 35-110 cm [%]':>24} {'highest reading [K]':>21}   runs with arrival rms <= 5 %, highest reading low")
for k, t in (("one factor", "h_L law and one velocity factor"), ("base", "h_L law refitted, velocity per run"),
             ("authors", "authors' drawn lines"), ("adiabatic", "bed that keeps its heat")):
    s = SC[k]
    n = len(s["run_arrival"])
    print(f"{t:38s} mean {s['arrival_mean']:6.1f}  rms {s['arrival_rms']:5.1f}   mean {s['peak_mean']:5.1f}  rms {s['peak_rms']:4.1f}"
          f"   {np.sum(s['run_arrival'] <= 5):2d} of {n}, {np.sum(s['run_peak_mean'] < 0):2d} of {n}")
for k, t in (("one factor", "one"), ("base", "run"), ("authors", "authors"), ("adiabatic", "adiabatic")):
    for a in ("arrival_rms", "peak_rms"):
        B[f"{a}_{t}"] = SC[k][a]
B["peak_low_run"], B["peak_low_one"] = -SC["base"]["peak_mean"], -SC["one factor"]["peak_mean"]
B["arrival_mean_adiabatic"] = SC["adiabatic"]["arrival_mean"]
B["runs_low_one"], B["runs_low_run"] = (int(np.sum(SC[k]["run_peak_mean"] < 0)) for k in ("one factor", "base"))
_n20 = [i for i, k in enumerate(runs.keys) if k != M.LOW_RUN]
B["runs_closer_peaks"] = int(np.sum(SC["base"]["run_peak"][_n20] < SC["authors"]["run_peak"]))
_uf = [UF_RUN[("base", *k)] for k in runs.keys]
say("With one factor the arrivals are off by <<arrival_rms_one:.1f>> % (rms over all <<n:d>>) and the highest readings by <<peak_rms_one:.1f>> K. With "
    "one velocity per run (factors <<a:.2f>> to <<b:.2f>>) it is <<arrival_rms_run:.1f>> % and <<peak_rms_run:.1f>> K; the authors' lines, also with one velocity per run, are off "
    "by <<arrival_rms_authors:.1f>> % and <<peak_rms_authors:.1f>> K. So their arrivals are closer and the highest readings of this page are closer, in <<runs_closer_peaks:d>> of the 20 "
    "runs with a line. **The highest temperatures of the model lie below the measured ones, as a mean over the five thermocouples, in <<runs_low_one:d>> of 21 runs with one factor and in "
    "<<runs_low_run:d>> of 21 with a velocity per run, by <<peak_low_one:.1f>> and <<peak_low_run:.1f>> K on average.** The authors say the same of their own lines in the reference run (\"somewhat lower than the experimental ones\", p. 152) and name "
    "the constant heat of adsorption and the neglected radial profile as possible reasons. The bed that keeps its heat does not describe the lab column: its front arrives <<x:.0f>> % too early and "
    "its rms errors are <<arrival_rms_adiabatic:.0f>> % and <<peak_rms_adiabatic:.1f>> K.",
    n=SC["base"]["n_arrivals"], a=min(_uf), b=max(_uf), x=-B["arrival_mean_adiabatic"])
_o = runs.obs[REF_RUN]
B["drawn_peak_gap"] = float(np.abs(S["drawn",]["peaks"] - _o["drawn_peak"]).max())
B["arrival_rms_capacity"], B["peak_rms_capacity"] = SC["capacity"]["arrival_rms"], SC["capacity"]["peak_rms"]
B["ratio_capacity"] = S["adiabatic capacity",]["tCO2"] / S["capacity",]["tCO2"]
say("**What $h_L$ and the velocity stand for.** With $h_L$ = 61 W/(m² K) and a velocity factor of 0.871, fitted by the page's makers to the lines *drawn* in Fig. 4, the five highest temperatures of the model lie within <<drawn_peak_gap:.1f>> K of those lines (<<a:.0f>> to <<b:.0f>> K). "
    "The velocity factor is one way to follow the arrivals, not the only one: with the flow as set, a capacity 20 % larger and $h_L$ = 70 (p/15 bar)^0.245 (offline refit) the 21 runs are met with <<arrival_rms_capacity:.1f>> % and <<peak_rms_capacity:.1f>> K, against <<arrival_rms_one:.1f>> % and <<peak_rms_one:.1f>> K with the one velocity factor. "
    "The ratio of R3 is then <<ratio_capacity:.2f>>. So the page does not say that the flow was low.",
    a=_o["drawn_peak"].min(), b=_o["drawn_peak"].max())
_f10 = F10
B["ratio_fig10"] = S["adiabatic", "fig10"]["tCO2"] / S["fig10",]["tCO2"]
say("The velocity factors of this page are not those of Fig. 10, which draws <<a:.2f>> to <<b:.2f>> for the same runs. "
    "For the reference run Fig. 10 draws <<r:.2f>> (the page: <<u:.3f>>), and the authors call the deviation there \"very small\" (p. 153). With <<r:.2f>> and the $h_L$ of the page the ratio of R3 is "
    "<<ratio_fig10:.2f>> instead of <<rr:.2f>>. Why the two sets differ is not established here.", a=min(_f10.values()), b=max(_f10.values()), r=F10[REF_RUN], u=REF.Q / 1e-5,
    rr=S["adiabatic", "ref"]["tCO2"] / S["ref",]["tCO2"])

# %% [markdown]
# **A test of the amount fed, without a fitted velocity.** Fig. 11 gives the pure H2 produced until CO2 breaks through and the recovery, "defined as the
# amount of H2 produced at the specified purity with respect to the amount fed" (p. 159). Read as *fed until CO2 breakthrough*, the two give the moles fed,
# and with the time of Table 5 the feed rate. The page's model gets this feed rate and the $h_L$ fitted to the lines drawn in Fig. 4 (61 W/(m² K) at 15 bar,
# same exponent). Because the time of Table 5 is in the feed rate, it nearly cancels: the comparison tests the moles that the simulated Fig. 11 implies, that is
# the capacity of the lab column in the paper's simulation, and not the printed times.

# %%
F11 = {}
for d in (True, False):
    F11[d] = np.array([[100 * (S["fig11", i, d]["tCO2"] / TIME_T5[r[:3]][1] - 1), 100 * (S["fig11", i, d]["H2"] / r[4] - 1),
                        S["fig11", i, d]["H2"] / (beds["fig11", i, d].Q * beds["fig11", i, d].p / M.R / beds["fig11", i, d].T0 * 0.5
                                                  * S["fig11", i, d]["tCO2"]) - r[5],
                        beds["fig11", i, d].Q / 1e-5] for i, r in enumerate(FIG11)])
print("  T    p named  p drawn   feed/10 cm3/s      CO2 fed until breakthrough against Fig. 11 [%]   pure H2 [%]   recovery")
print("  C     bar      bar     named   drawn       named     drawn                 drawn       drawn")
for i, r in enumerate(FIG11):
    print(f"{r[0]:4.0f} {r[2]:7.0f} {r[3]:8.0f} {F11[False][i, 3]:9.3f} {F11[True][i, 3]:7.3f} {F11[False][i, 0]:11.1f} {F11[True][i, 0]:9.1f}"
          f" {F11[True][i, 1]:21.1f} {F11[True][i, 2]:11.3f}")
B["fig11_worst_drawn"], B["fig11_worst_named"] = (float(np.abs(F11[d][:, 0]).max()) for d in (True, False))
B["fig11_rms_drawn"], B["fig11_rms_named"] = rms(F11[True][:, 0]), rms(F11[False][:, 0])
_iref = [r[:3] for r in FIG11].index(REF_RUN)
B["feed_drawn_ref"], B["feed_named_ref"] = F11[True][_iref, 3], F11[False][_iref, 3]
B["fig11_H2_low"], B["fig11_H2_high"] = -F11[True][:, 1].max(), -F11[True][:, 1].min()
say("The CO2 fed until breakthrough agrees with Fig. 11 within <<fig11_worst_drawn:.1f>> % at the pressures drawn (rms <<fig11_rms_drawn:.1f>> %) and within <<fig11_worst_named:.1f>> % at the pressures named "
    "(rms <<fig11_rms_named:.1f>> %). For the reference run the implied feed is <<feed_drawn_ref:.2f>> (drawn) or <<feed_named_ref:.2f>> (named) of 10 cm³/s; the page's own fit to the measured temperatures is 0.863. "
    "The pure H2 per pass is <<fig11_H2_low:.0f>> to <<fig11_H2_high:.0f>> % below Fig. 11 and the recovery <<lo:.2f>> to <<hi:.2f>> lower.",
    lo=-F11[True][:, 2].max(), hi=-F11[True][:, 2].min())

# %% [markdown]
# ### R2. The metal is the store
#
# **A balance by hand, without a fitted number.** Long after the front has passed, a slice of bed has taken up its CO2 and H2, and
# the heat released is shared between carbon and metal:
#
# $$\rho_bA\sum_iq_i(-\Delta H_i) = \big[C_wa_w + \rho_bA(C_s + C_{ads})\big](T_x - T_0),\qquad q_i = q_i^*(T_x, \text{feed}).$$
#
# It holds only printed constants (and the gas heat capacities in the small term $C_{ads}$). The table sets $T_x$ against the last reading at 35 cm in every run.

# %%
SLICE = np.array([[M.slice_temperature(M.ref_bed(*k)), runs.obs[k]["T_last_35"], M.fronts(M.ref_bed(*k))["T2"]] for k in runs.keys])
_d = SLICE[:, 0] - SLICE[:, 1]
B["slice_worst"], B["slice_rms"], B["slice_inside"] = float(np.abs(_d).max()), rms(_d), int(np.sum(np.abs(_d) <= 3.5))
B["hW_effect_pct"] = 100 * abs(STORE["hW 0"]["tCO2"] / STORE["hW 5"]["tCO2"] - 1)
B["hW_effect_s"] = STORE["hW 0"]["tCO2"] - STORE["hW 8.8"]["tCO2"]
_T590 = {k: np.array([np.interp(590.0, STORE[k]["t"], STORE[k]["T"][:, j]) for j in range(5)]) for k in STORE}
B["hW_effect_K"] = float(np.abs(_T590["hW 0"] - _T590["hW 8.8"]).max())
B["tenth_ratio"] = S["adiabatic", "ref"]["tCO2"] / STORE["tenth"]["tCO2"]
print("last reading at 35 cm [K]: balance / measured, by run (T C, y_CO2, p bar)")
for i, k in enumerate(runs.keys):
    print(f"  {k[0]:.0f} {k[1]:.2f} {k[2]:4.0f}: {SLICE[i, 0]:.1f} / {SLICE[i, 1]:.1f}", end="\n" if i % 3 == 2 else "   ")
_rise35 = np.array([SLICE[i, 1] - k[0] - 273.15 for i, k in enumerate(runs.keys)])
_p35 = np.array([np.interp(runs.obs[k]["t_last_35"], PLAT[k]["t"], PLAT[k]["T"][:, 1]) for k in runs.keys])
say("The balance misses the last reading by at most <<slice_worst:.1f>> K (rms <<slice_rms:.1f>> K) over the 21 runs, in which this reading lies <<lo:.0f>> to <<hi:.0f>> K above the set temperature. In the model a bed that kept its heat would then be at <<a:.0f>> to <<b:.0f>> K at 35 cm.",
    a=_p35.min(), b=_p35.max(), lo=_rise35.min(), hi=_rise35.max())
say("**Insulating the outside changes little.** Taking the heat loss to the surroundings from the 8.8 W/(m² K) of the correlation in Table 3 to zero moves the reference time by <<hW_effect_s:.1f>> s "
    "and the temperatures at 590 s by at most <<hW_effect_K:.1f>> K. The authors write that \"the shape of the tail is controlled by the heat transfer from the column to the environment\" (p. 151). In this model the step of that path that counts up to 590 s is the one from the bed into the metal; the "
    "step from the metal outwards counts later. With a tenth of the metal the bed that keeps its heat needs <<tenth_ratio:.2f>> of the lab time instead of <<r:.2f>>.",
    r=S["adiabatic", "ref"]["tCO2"] / S["ref",]["tCO2"])

# %% [markdown]
# ### R3. The time without the metal

# %%
def pair(k, res=S):
    """Ratios (bed that keeps its heat over lab column) of time, loading and pure H2."""
    a, b = res[("adiabatic", *k)], res[k]
    return a["tCO2"] / b["tCO2"], a["qCO2"] / b["qCO2"], a["H2"] / b["H2"]


B["ratio_ref"], B["qratio_ref"], B["H2ratio_ref"] = pair(("ref",))
B["t_lab"], B["t_adiabatic"] = COMPUTED["fv_tCO2_lab_s"], COMPUTED["fv_tCO2_adiabatic_s"]
B["q_lab"], B["q_adiabatic"] = COMPUTED["fv_qCO2_lab"], COMPUTED["fv_qCO2_adiabatic"]
R24 = np.array([[S["T5 adiabatic", c][k] / S["T5", c][k] for k in ("tCO2", "qCO2", "H2")] for c in T5])
for j, k in enumerate(("ratio", "qratio", "H2ratio")):
    B[f"{k}24_min"], B[f"{k}24_max"] = float(R24[:, j].min()), float(R24[:, j].max())
B["ratio_2013"], B["ratio_2013_slow"] = pair(("2013", 2e-5))[0], pair(("2013", REF.Q))[0]
B["ratio_tube"], B["ratio_fig10"] = pair(("tube",))[0], pair(("fig10",))[0]
B["ratio_L1p2_u2_hL32"] = S["adiabatic", "length", 1.2, 2]["tCO2"] / S["hLflow", 2]["tCO2"]
NC["tube_store"] = store(replace(REF, Ro=REF.Ri + 0.002))
_other = {k: pair(("other", k))[0] for k in OTHER}
B["other_inputs_shift"] = max(abs(v - B["ratio_ref"]) for v in _other.values())
B["ratio_hL_half"], B["ratio_hL_double"] = (S["adiabatic", "ref"]["tCO2"] / S["hL", f]["tCO2"] for f in (0.5, 2.0))

fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.7))
for k, c, t in (("lab", "tab:red", "lab column"), ("adiabatic", "tab:orange", "bed that keeps its heat")):
    s = SHOW[k]
    ax[0].plot(s["t"], s["yCO2"], color=c, label=t)
    j = int(np.searchsorted(s["t"], 0.6 * s["tCO2"]))
    ax[1].plot(s["z"], s["profiles"][0][j], color=c, label=f"{t}, {s['t'][j]:.0f} s")
ax[0].set(xlabel="time [s]", ylabel="mole fraction CO2 at the outlet", title="Reference condition")
ax[1].set(xlabel="z [m]", ylabel="temperature [K]", title="At 0.6 of the breakthrough time")
for (T, y), g in {(T, y): [(c[2], R24[i, 0]) for i, c in enumerate(T5) if c[:2] == (T, y)] for T in (25.0, 45.0) for y in (0.25, 0.5, 0.75)}.items():
    g = np.array(sorted(g))
    ax[2].plot(g[:, 0], g[:, 1], ("o-" if T == 25 else "s--"), ms=4, color={0.25: "tab:green", 0.5: "tab:blue", 0.75: "tab:purple"}[y], label=f"{y:.0%} CO2, {T:.0f} °C")
ax[2].set(xlabel="pressure [bar]", ylabel="time without the metal / with it", title="24 conditions of Table 5", ylim=(0.55, 0.85))
for a, f in zip(ax, (8, 7, 6.5)):
    a.legend(fontsize=f)
fig.tight_layout()
plt.show()

print("   T  CO2   p   CO2 time [s]        CO2 held [mol/kg]      ratio of                  lab column against")
print("   C       bar  lab  keeps heat     lab   keeps heat    time  held   H2     Table 5 [s]   Table 5 [%]")
_d5 = []
for i, c in enumerate(T5):
    a, b = S["T5", c], S["T5 adiabatic", c]
    _d5.append(100 * (a["tCO2"] / TIME_T5[c][1] - 1))
    print(f"{c[0]:4.0f} {c[1]:.2f} {c[2]:4.0f} {a['tCO2']:5.0f} {b['tCO2']:8.0f} {a['qCO2']:12.2f} {b['qCO2']:9.2f} {R24[i, 0]:11.3f} {R24[i, 1]:.3f} {R24[i, 2]:.3f}"
          f" {TIME_T5[c][1]:11.0f} {_d5[-1]:12.1f}")
say("**Against Table 5.** The last two columns put the lab time of this page beside the simulated time of Table 5 (p. 158), with one velocity factor for all conditions: the two differ by <<rms:.1f>> % (rms), "
    "from <<lo:+.0f>> to <<hi:+.0f>> %.", rms=rms(_d5), lo=min(_d5), hi=max(_d5))
say("**Reference condition** (equal parts, 15 bar, 25 °C, limits of the grid study): the lab column lets CO2 through at <<t_lab:.0f>> s and holds <<q_lab:.2f>> mol/kg; the bed that keeps its heat at "
    "<<t_adiabatic:.0f>> s with <<q_adiabatic:.2f>> mol/kg. The ratio of the times is **<<ratio_ref:.3f>>**, of the loadings <<qratio_ref:.3f>>, of the pure H2 per pass <<H2ratio_ref:.3f>>.")
say("**Over the 24 conditions** the ratio of the times runs from <<ratio24_min:.3f>> to <<ratio24_max:.3f>>, of the CO2 held from <<qratio24_min:.3f>> to <<qratio24_max:.3f>>, of the H2 from <<H2ratio24_min:.3f>> to <<H2ratio24_max:.3f>>, "
    "with the page's $h_L$ law and one velocity factor. The adsorption step of the 2013 base case (40 % CO2, 34 bar, 35 °C, 20 cm³/s), taken as a first pass through a clean bed of the size of the lab column, gives <<ratio_2013:.3f>>, and <<ratio_2013_slow:.3f>> at the flow of the reference run (h_L not changed with the flow; R5 has the effect of the flow). "
    "With half and twice the $h_L$ of the lab column the reference ratio is <<ratio_hL_half:.2f>> and <<ratio_hL_double:.2f>>. No dispersion, 37 or 48 instead of 42 J/(mol K) for CO2, or 16 instead of 15 bar shift it by at most <<other_inputs_shift:.3f>>. Times in the tables are on 100 cells, <<x:.1f>> % short for the reference run.",
    x=100 * (1 - S["ref",]["tCO2"] / B["t_lab"]))

# %% [markdown]
# **How firm is 0.64?** Each line below is a refit to the 21 runs: one constant is freed or changed, the $h_L$ law is fitted again
# and each run gets its own velocity. The score is a sum of squares over the arrivals (in units of 5 %), the highest readings (3 K)
# and the cooling (3 K), so lower is better: a version can score better although one of the three is followed less well; the arrivals at 10 cm and the cooling readings have a lower weight (`Runs.score`). The $h_L$ law and the velocities were fitted with a second code and are not repeated here;
# the scores of Cs 600, 40 kJ/mol and the two axis readings were computed with the model of this page (see the sidecars). The column "live" is the page's own score of the four versions run
# here, and the last column is the page's own runs. "Axis reading": the thermocouple is taken to read $T_w + \beta\,(T - T_w)$, nearer the axis than the mean temperature, with
# $\beta$ = 1.19, and for two versions 1.334 and 1.5.
#
# **Heat of adsorption.** The model takes the average of 26 kJ/mol (Table 4). Fig. 3 of the paper draws a heat of CO2 that falls with the loading at 45 °C and first falls and then rises slightly at 25 °C and 100 °C,
# between about 17 and 48 kJ/mol. The authors write that the average "leads to an underestimation of $\Delta H_i$ at low loadings particularly in the temperature range of 45 °C and 65 °C, and an
# overestimation at CO2 loadings larger than 2 mol/kg" (p. 149). The refits below span 16 to 40 kJ/mol.

# %%
REFIT_TEXT = {"base": "base: h_L law and velocities", "Cs 768": "C_s free: 768 J/(kg K)", "dH 33.8": "heat of CO2 free: 33.8 kJ/mol",
              "kCO2 0.336": "k_CO2 free: 0.336 1/s", "beta 1.19": "axis reading, factor 1.19", "hL constant": "h_L without pressure",
              "Cw x0.5": "half the metal", "Cs 1200": "C_s 1200 J/(kg K)", "dH 20": "heat of CO2 20 kJ/mol",
              "Cs 600": "C_s 600 J/(kg K)", "dH 40": "heat of CO2 40 kJ/mol", "axis 1.334 dH 19.3": "axis reading 1.334, heat 19.3 kJ/mol",
              "axis 1.5 dH 16": "axis reading 1.5, heat 16 kJ/mol"}
_ref_score = refit_scores.score["base"]
print(f"{'refit':34s} {'h_L(15 bar)':>11} {'exp.':>5} {'arrival %':>9} {'peak K':>7} {'score':>6} {'live':>6}   as good?  ratio of times")
GOOD = {}
for k, t in REFIT_TEXT.items():
    r, s = refit_scores.loc[k], pair(("refit", k))[0]
    B[f"refit_{k.replace(' ', '_').replace('.', 'p')}"] = s
    GOOD[k] = r.score <= _ref_score
    live = f"{SC[k]['score']:.0f}" if k in SC else ""
    print(f"{t:34s} {r.h0:11.1f} {r.a:5.2f} {r.arrival_rms_pct:9.1f} {r.peak_rms_K:7.1f} {r.score:6.0f} {live:>6}   {'yes' if GOOD[k] else 'no':>8}  {s:.3f}")


def refit_range(limit=1.0):
    """Number of versions that score within ``limit`` times the base, and the range of their ratios."""
    good = [k for k in REFIT if refit_scores.score[k] <= limit * _ref_score]
    v = [B[f"refit_{k.replace(' ', '_').replace('.', 'p')}"] for k in good]
    return len(good), min(v), max(v)


B["refit_count"], B["refit_min"], B["refit_max"] = refit_range()
B["score_live_gap"] = max(abs(SC[k]["score"] / refit_scores.score[k] - 1) for k in LIVE)
B["score_dH20_excess"] = SC["dH 20"]["score"] / SC["base"]["score"]
say("The <<refit_count:d>> versions that score no worse than the base give ratios of <<refit_min:.3f>> to <<refit_max:.3f>>. They change one or two constants, and the ends depend on how far the constants are moved, "
    "so this is what was tried and not a confidence interval. At the lower end (C_s 600) the arrivals (<<a6:.1f>> against <<a0:.1f>> %) and the highest readings (<<p6:.1f>> against <<p0:.1f>> K) are followed less well than in the base and the cooling better "
    "(<<c6:.1f>> against <<c0:.1f>> K). The 21 runs do not single out one version. "
    "For the base and for 20 kJ/mol the live score agrees with that of the second code within <<g:.1f>> %; the other two offline scores come from the model of this page. A heat of 20 kJ/mol gives <<refit_dH_20:.3f>>, but its score is <<score_dH20_excess:.2f>> times that of the base. "
    "The changes are not of equal size; the table ranks no causes.", g=100 * max(abs(SC[k]["score"] / refit_scores.score[k] - 1) for k in ("base", "dH 20")),
    **{f"{n}{i}": refit_scores.loc[k, c] for n, c in (("a", "arrival_rms_pct"), ("p", "peak_rms_K"), ("c", "tail_rms_K")) for i, k in ((0, "base"), (6, "Cs 600"))})
say("The base of this table and the first line of R1 are two fits of the same model: <<refit_base:.3f>> and <<ratio_ref:.3f>>.")

# %% [markdown]
# ### R4. A hand rule for the bed that keeps its heat
#
# Two balances give the breakthrough time without a computer model.
#
# 1. **Heat.** Behind the CO2 front each kg of carbon holds $q_2$ mol of CO2. The heat this released, $q_2(-\Delta H)$, is still there. It has warmed the
#    carbon and the CO2 on it from $T_0$ to $T_2$:
#    $$q_2\,(-\Delta H_{CO_2}) = (C_s + q_2C_{CO_2})(T_2 - T_0),\qquad q_2 = q^*_{CO_2}(T_2,\ \text{feed gas}).$$
#    Guess $T_2$, read $q_2$ from the isotherm, compute $T_2$ again; repeat until it stays.
# 2. **CO2.** What was fed up to breakthrough fills the bed and its voids. With $F_0$ the feed in mol/(m² s) and $y_F$ its CO2 fraction:
#    $$F_0y_Ft = L\,(\rho_bq_2 + \varepsilon_tc_2y_F),\qquad c_2 = p/(RT_2).$$
#
# The rule leaves out that the gas carries heat forward. A slow heat front starts at the inlet: the feed cools the carbon there back to $T_0$, and that
# heat moves into the plateau. The real plateau is therefore hotter than $T_2$ of the rule and holds less. In the other direction, the cooled zone near the inlet
# holds more than $q_2$. In the time the two errors partly cancel.

# %%
HAND = {c: M.hand_rule(M.ref_bed(*c)) for c in T5 + LEAN}
FRONT = {c: M.fronts(M.ref_bed(*c)) for c in T5}
late = lambda c, h, res: 100 * (h["t"] / res["tCO2"] - 1)
L24 = np.array([late(c, HAND[c], S["T5 adiabatic", c]) for c in T5])
LL = {c: late(c, HAND[c], S["lean", c]) for c in LEAN}
_dT = np.array([S["T5 adiabatic", c]["Tmax"] - HAND[c]["T2"] for c in T5])
B["hand_late_min"], B["hand_late_max"], B["hand_late_mean"] = float(L24.min()), float(L24.max()), float(L24.mean())
B["hand_T_low_min"], B["hand_T_low_max"] = float(_dT.min()), float(_dT.max())
B["hand_T2_ref"], B["hand_t_ref"] = HAND[REF_RUN]["T2"], HAND[REF_RUN]["t"]
for c in LEAN[:4]:
    B[f"hand_late_{100 * c[1]:.0f}pct"] = LL[c]
B["hand_late_1bar"], B["hand_late_100C"] = LL[LEAN[4]], LL[LEAN[5]]
for x, k in (((1.2, 2), "u2"), ((1.2, 5), "u5")):
    B[f"hand_late_{k}"] = 100 * (M.hand_rule(beds["length", *x])["t"] / S["adiabatic", "length", *x]["tCO2"] - 1)
_kt = min(REF.k_CO2 * HAND[c]["t"] for c in T5)
assert np.floor(_kt) == M.RATE_TESTED
print("   T   CO2    p    rule: T2 [K]  q2   t [s]    column: T [K]    t [s]    rule late [%]")
for c in T5 + LEAN:
    r = S["T5 adiabatic" if c in T5 and ("T5 adiabatic", c) in S else "lean", c]
    print(f"{c[0]:4.0f}  {c[1]:.2f} {c[2]:4.0f} {HAND[c]['T2']:12.1f} {HAND[c]['q2']:6.2f} {HAND[c]['t']:6.0f} {r['Tmax']:14.1f} {r['tCO2']:9.0f} {late(c, HAND[c], r):12.1f}")
say("**Over the 24 conditions the rule is <<hand_late_min:.1f>> to <<hand_late_max:.1f>> % late (mean <<hand_late_mean:.1f>> %)**, although its temperature is <<hand_T_low_min:.1f>> to <<hand_T_low_max:.1f>> K low. "
    "At the reference condition: <<hand_T2_ref:.0f>> K and <<hand_t_ref:.0f>> s.")
_f2 = M.fronts(M.ref_bed(25.0, 0.02, 15.0))
NC["speed_ratio_2pct"] = _f2["tCO2"] / _f2["t_heat"]
say("**Where it was tried.** For lean feeds at 15 bar the rule is late by <<hand_late_10pct:.0f>>, <<hand_late_7pct:.0f>>, <<hand_late_4pct:.0f>> and <<hand_late_2pct:.0f>> % at 10, 7, 4 and 2 % CO2: the gas then carries more of the heat forward. "
    "The heat front is still the slower one (at 2 % CO2 it moves at <<speed_ratio_2pct:.2f>> of the speed of the CO2 front in the front theory). "
    "With equal parts it is <<hand_late_1bar:.0f>> % late at 1 bar and <<hand_late_100C:.0f>> % at 100 °C (15 bar), both outside the 24 conditions. "
    "The rule also leaves out the uptake rate, so the front needs time to form: at the reference condition with two and five times the flow it is <<hand_late_u2:.0f>> and <<hand_late_u5:.0f>> % late. "
    "`hand_rule(bed, check=True)` warns when $k_{CO_2}t$ is below <<k:.0f>>, the smallest value of the 24 conditions.", k=M.RATE_TESTED)

# %% [markdown]
# **The front theory** does the same without leaving out the heat front: helium, pure H2, a hot plateau and the feed state are separated by three
# jumps, and the balances of CO2, H2 (or He) and enthalpy over each jump give nine equations for the two temperatures, the plateau
# composition, three flows and three speeds (`model.fronts`; local equilibrium, no dispersion, the heat front taken as one jump). Its plateau temperature is a
# ceiling for a column that loses heat to a wall.

# %%
_top = np.array([max(runs.obs[k]["peak"]) for k in runs.keys])


def ceiling(**kw):
    """Plateau temperature of the front theory minus the highest reading, for each run."""
    return np.array([M.fronts(M.ref_bed(*k, **kw))["T2"] for k in runs.keys]) - _top


_c = ceiling()
B["ceiling_count"], B["ceiling_margin"] = int(np.sum(_c > 0)), float(_c.min())
_c17 = ceiling(dH_CO2=17000.0)
_c34 = ceiling(dH_CO2=34000.0)
B["ceiling_count_17"] = int(np.sum(_c17 > 0))
_f = M.fronts(REF)
_q = np.array([FRONT[c]["q2"] / M.feed_loadings(M.ref_bed(*c))[1] for c in T5])
B["front_T2"], B["front_t"] = _f["T2"], _f["tCO2"]
B["q2_share_min"], B["q2_share_max"] = float(_q.min()), float(_q.max())
B["iso_t"] = M.isothermal_front(REF)
_low = runs.keys[int(_c.argmin())]
_t45 = features.T_first_meas_K[features.T_set_C == 45] - 318.15
say("At the reference condition the plateau is at <<front_T2:.1f>> K and the front leaves after <<front_t:.0f>> s; a bed held at 25 °C would last <<iso_t:.0f>> s. The hot plateau holds <<q2_share_min:.2f>> to <<q2_share_max:.2f>> of the loading at feed temperature over the 24 conditions.")
say("**A test without $h_L$.** The highest reading of each measured run lies below the plateau temperature in <<ceiling_count:d>> of 21 runs. The smallest margin is <<ceiling_margin:.1f>> K (<<T:.0f>> °C, <<y:.0f>> % CO2, <<p:.0f>> bar), less than the scatter of the first readings at 45 °C, which lie between <<s1:.1f>> K below and <<s2:.1f>> K above the set temperature. "
    "The test is one-sided: with a heat of 17 kJ/mol only <<ceiling_count_17:d>> runs stay below, with 34 kJ/mol all <<n:d>> do, so it bounds the heat of adsorption from below only.",
    s1=-_t45.min(), s2=_t45.max(), T=_low[0], y=100 * _low[1], p=_low[2], n=int(np.sum(_c34 > 0)))

# %% [markdown]
# ### R5. What carries over to another length and flow
#
# The same bed at other lengths and feed velocities, with $h_L$ held at 55.6 W/(m² K).

# %%
print("length   velocity      lab column            bed that keeps its heat     ratio of")
print("  [m]   [x 1.76 cm/s]  t [s]  held [mol/kg]    t [s]  held [mol/kg]       times")
for x in LENGTHS:
    a, b = S[("length", *x)], S[("adiabatic", "length", *x)]
    tag = f"L{x[0]:g}_u{x[1]}".replace(".", "p")
    B[f"ratio_{tag}"], B[f"q_heat_{tag}"], B[f"q_lab_{tag}"] = b["tCO2"] / a["tCO2"], b["qCO2"], a["qCO2"]
    print(f"{x[0]:5.1f} {x[1]:9d} {a['tCO2']:13.0f} {a['qCO2']:12.2f} {b['tCO2']:15.0f} {b['qCO2']:12.2f} {b['tCO2'] / a['tCO2']:16.3f}")
_u12 = [B[f"q_heat_{t}"] for t in ("L1p2_u1", "L1p2_u2", "L2p4_u1", "L5_u1")]
_l12 = [B[f"q_lab_{t}"] for t in ("L1p2_u1", "L1p2_u2", "L2p4_u1", "L5_u1")]
B["q_heat_min"], B["q_heat_max"], B["q_lab_min"], B["q_lab_max"] = min(_u12), max(_u12), min(_l12), max(_l12)
_ql = [100 * (S["long", y]["qCO2"] / S["T5 adiabatic", (25.0, y, 15.0)]["qCO2"] - 1) for y in (0.25, 0.75)]
B["q_heat_length_other"] = max(abs(v) for v in _ql)
say("The bed that keeps its heat holds <<q_heat_min:.2f>> to <<q_heat_max:.2f>> mol/kg from 1.2 to 5 m and at one and two times the flow, and <<q_heat_L1p2_u5:.2f>> at five times the flow. "
    "At 25 and 75 % CO2 (15 bar, 25 °C) its loading differs by <<a:+.1f>> and <<b:+.1f>> % between 1.2 and 5 m. The lab column holds <<q_lab_min:.2f>> to <<q_lab_max:.2f>> in the cases at one and two times the flow. A bed of 0.3 m without its metal would hold <<q_short:.2f>> mol/kg. So the ratio belongs to the length and the flow of the lab column: "
    "<<ratio_L1p2_u1:.2f>> at the length and flow of the reference run, <<ratio_L1p2_u2_hL32:.2f>> to <<ratio_L1p2_u2:.2f>> at twice the flow (h_L with flow^0.32, or constant), <<ratio_L5_u1:.2f>> at 5 m. In this model a faster lab run is nearer to the bed without a wall, because less heat reaches the metal before breakthrough.", a=_ql[0], b=_ql[1], q_short=S["short",]["qCO2"])
say("The authors write on size: \"for an adiabatic process the size of the adsorption column has only an effect on the cycle time but not on the process performance, i.e. CO2 purity and capture rate\" (2013, p. 185), and, of the velocities of the adsorption and the purge step, that \"the velocity values have no impact on the Pareto set shown in Fig. 4, but only scale the duration of the two steps correspondingly\" (2013, p. 188). The nearly constant loading of the bed that keeps its heat is the first-pass counterpart; at five times the flow the uptake rate starts to count.")

_tq = {(q, a): q * S[("flow", q, a if q > 1 else 0.0)]["tCO2"] for q in FLOWS for a in (0.0, 0.32)}
print("\nlab column, time x flow in s x (flow / 10 cm3/s), velocity as set:")
for a, t in ((0.0, "h_L independent of the flow"), (0.32, "h_L with flow^0.32")):
    print(f"  {t:30s} " + "  ".join(f"{10 * q} cm3/s: {_tq[q, a]:.0f}" for q in FLOWS))
for q in (2, 4):
    d = [100 * (1 - _tq[q, a] / _tq[1, a]) for a in (0.32, 0.0)]
    B[f"flow_drop_{10 * q}_min"], B[f"flow_drop_{10 * q}_max"] = min(d), max(d)
say("On the flow rate the 2012 paper reports runs at 10, 20, 30 and 40 cm³/s (p. 146) and finds that \"the effect of the feed flow rate on the mass transfer and consequently on the breakthrough profiles, is found to be negligible in the area of interest\" (p. 151). "
    "The sentence names the mass transfer as the path, for which the page also takes constant $k_i$. In the page's model the flow acts through the heat: the CO2 fed until breakthrough falls by <<flow_drop_20_min:.0f>> to <<flow_drop_20_max:.0f>> % at 20 cm³/s and by <<flow_drop_40_min:.0f>> to <<flow_drop_40_max:.0f>> % at 40 cm³/s, both against 10 cm³/s. The paper prints no profiles of these runs, so this was not compared with a measurement.")

# %% [markdown]
# **From which diameter does the metal stop mattering?** The wall thickness (7.5 mm, tube and heating jacket lumped as in Table 2) and the gas velocity are held. How $h_L$ changes with
# the diameter is not known, so the table gives two cases that are meant as bounds: $h_L$ stays at its value, or it falls as $1/R$ (heat conduction
# over the radius).

# %%
for D in DIAMETERS:
    B[f"diam_keep_{100 * D:.0f}"] = S["adiabatic", "ref"]["tCO2"] / S["diameter", D, True]["tCO2"]
    if ("diameter", D, False) in S:
        B[f"diam_fall_{100 * D:.0f}"] = S["adiabatic", "ref"]["tCO2"] / S["diameter", D, False]["tCO2"]
print("inner diameter [cm]          " + "".join(f"{100 * D:8.1f}" for D in (0.025, *DIAMETERS)))
print("time ratio, h_L kept         " + f"{B['ratio_ref']:8.3f}" + "".join(f"{B[f'diam_keep_{100 * D:.0f}']:8.3f}" for D in DIAMETERS))
print("time ratio, h_L as 1/R       " + f"{B['ratio_ref']:8.3f}" + "".join(f"{B[f'diam_fall_{100 * D:.0f}']:8.3f}" for D in DIAMETERS[:3]))
say("At 20 cm the bed that keeps its heat and the column differ by <<a:.0f>> to <<b:.0f>> % in time, at 5 cm still by <<c:.0f>> to <<d:.0f>> %.", a=100 - 100 * B["diam_fall_20"], b=100 - 100 * B["diam_keep_20"],
    c=100 - 100 * B["diam_fall_5"], d=100 - 100 * B["diam_keep_5"])

for d in (10, 20, 40):
    B[f"ratio_warm_{d}"], B[f"t_warm_{d}"] = pair(("warm", float(d)))[0], S["adiabatic", "warm", float(d)]["tCO2"]
say("**A warm start.** With bed and metal 10, 20 and 40 K above the feed at the start, the ratio is <<ratio_warm_10:.2f>>, <<ratio_warm_20:.2f>> and <<ratio_warm_40:.2f>>, and the bed that keeps its heat lets CO2 through at <<t_warm_10:.0f>>, <<t_warm_20:.0f>> and <<t_warm_40:.0f>> s. "
    "The ratio of the opening therefore holds for a first pass from a clean bed at feed temperature. The bed of a PSA cycle starts warm and partly loaded and gets heat back when it desorbs; the page computes no cycle.")

# %% [markdown]
# ## Validation

# %%
# grid and time step
_s = time.time()
_ord = {k: M.orders([LAD[k][n]["tCO2"] for n in GRIDS])[0] for k in LAD}
B["order_grid_lab"], B["order_grid_heat"] = _ord["lab"], _ord["adiabatic"]
_r = {n: LAD["adiabatic"][n]["tCO2"] / LAD["lab"][n]["tCO2"] for n in GRIDS}
B["ratio_limit"] = COMPUTED["fv_ratio_t"]
B["ratio_grid_error"] = abs(_r[100] - B["ratio_limit"])
B["order_against_check"] = float(np.log2(abs(LAD["adiabatic"][50]["tCO2"] / 293.642460466 - 1) / abs(LAD["adiabatic"][100]["tCO2"] / 293.642460466 - 1)))


TIME_STEPS, N_TIME = (150, 300, 600), 30


def time_orders(second_order=True):
    """Orders in the time step on 30 cells: breakthrough of the bed that keeps its heat, temperature at 110 cm and 620 s in the lab column."""
    q = []
    for steps in TIME_STEPS:
        h = M.Column([REF, replace(REF, hL=0.0)], N_TIME).run([620.0, 420.0], steps, tol=1e-7, second_order=second_order)
        q.append((h.summary(1)["tCO2"], float(h.T[-1, 0, 4])))
    return [M.orders([a[i] for a in q])[0] for i in (0, 1)], q


(B["order_time_t"], B["order_time_T"]), _q = time_orders()
print("cells        " + "".join(f"{n:>10d}" for n in GRIDS) + "    order   limit")
for k in LAD:
    print(f"{k:15s}" + "".join(f"{LAD[k][n]['tCO2']:10.2f}" for n in GRIDS) + f"{_ord[k]:9.2f} {limit(k, 'tCO2'):8.2f}   CO2 breakthrough [s]")
print("ratio          " + "".join(f"{_r[n]:10.4f}" for n in GRIDS) + f"{'':9s} {B['ratio_limit']:8.4f}")
print("time steps 150, 300, 600 on 30 cells: breakthrough " + ", ".join(f"{a[0]:.3f}" for a in _q) + " s; temperature at 110 cm, 620 s " + ", ".join(f"{a[1]:.4f}" for a in _q) + " K")
TIMES["time-step orders"] = time.time() - _s
B["floor_effect_pct"] = max(100 * abs(S["floor", f]["tCO2"] / S["ref",]["tCO2"] - 1) for f in (0.1, 10.0))
say("**Grid.** Self-convergence orders of the breakthrough time from three grids: <<order_grid_lab:.2f>> (lab column) and <<order_grid_heat:.2f>> (bed that keeps its heat). The window of 1.2 to 2.0 was set after the first ladder: van Leer faces are second order where the profile is smooth and first order at a front. "
    "The limits use order 2 as the check table does. Against the limit of the second code the order of the bed that keeps its heat from 50 to 100 cells is <<order_against_check:.2f>>. The ratio hardly depends on the grid: on 100 cells it is within <<ratio_grid_error:.4f>> of the limit.")
say("**Time step.** Orders of <<order_time_t:.2f>> for a breakthrough time and <<order_time_T:.2f>> for a temperature of the cooling bed (window 1.5 to 2.5 around the 2 of the scheme).")
say("**The floor of 1 Pa.** With 0.1 or 10 Pa the reference time moves by at most <<floor_effect_pct:.3f>> %.")

# %%
# balances, front theory, isotherm
B["closure_CO2"] = max(LAD[k][n]["closure"][1] for k in LAD for n in GRIDS)
B["closure_H2"] = max(LAD[k][n]["closure"][0] for k in LAD for n in GRIDS)
B["closure_heat"] = max(LAD[k][n]["closure"][3] for k in LAD for n in GRIDS)
say("**Balances (they hold by construction).** What entered minus what left equals what is held, for CO2, H2 and enthalpy, to less than 10⁻⁶ of the feed (enthalpy: of the feed flux times 3 kJ/mol). The gaps are what the Newton tolerance leaves "
    "(here <<closure_CO2:.0e>>, <<closure_H2:.0e>> and <<closure_heat:.0e>>); they test the coding, not the model. They are structural: no input of the page moves them, only the Newton tolerance, which tests the solver.")
_g = np.array([S["T5 adiabatic", c]["Tmax"] - FRONT[c]["T2"] for c in T5])
B["front_gap_T"] = float(abs(LAD["adiabatic"][200]["Tmax"] - _f["T2"]))
B["front_gap_y"] = float(abs(LAD["adiabatic"][200]["y_end"] - _f["y2"]))
B["front_gap_T24"] = float(np.abs(_g).max())
_s = time.time()
FAST = M.cell_count_study({"fast": replace(REF, hL=0.0, k_CO2=2.0, k_H2=2.0, dispersion=0.0)}, (100,), steps=300, early=None)["fast"][100]
TIMES["fast uptake"] = time.time() - _s
_half = M.crossing(FAST["t"], FAST["yCO2"], _f["y2"] / 2)
B["front_gap_t_pct"] = 100 * abs(_half / _f["tCO2"] - 1)
say("**The bed that keeps its heat against the front theory.** The theory solves no column: it shares the isotherm and the heat capacities with the model, and nothing of the grid. On 200 cells the plateau temperature differs by <<front_gap_T:.2f>> K and the plateau composition by <<front_gap_y:.4f>>; "
    "over the 24 conditions on 100 cells the hottest point is within <<front_gap_T24:.2f>> K of it. With a fast uptake (2 1/s for both gases, no dispersion, 100 cells) the front leaves at <<h:.1f>> s, against <<front_t:.1f>> s, a gap of <<front_gap_t_pct:.1f>> %. The lab column has no such theory; there the two finite-volume codes agree.", h=_half)
_qs = M.loadings(298.15, (1 - binary.y_CO2) * binary.p_MPa * 1e6, binary.y_CO2 * binary.p_MPa * 1e6)[1]
_ql = M.loadings(298.15, (1 - binary.y_CO2) * binary.p_MPa * 1e6, binary.y_CO2 * binary.p_MPa * 1e6, langmuir=1)[1]
B["binary_worst"] = float(100 * np.abs(_qs / binary.q_CO2_mol_kg - 1).max())
_bl = float(100 * np.abs(_ql / binary.q_CO2_mol_kg - 1).max())
say("**The mixture isotherm.** The CO2 loadings of all <<n:d>> binary points at 25 °C and 20 to 80 bar are met within <<binary_worst:.1f>> % by the Sips set; the Langmuir set of Table 4 misses by up to <<b:.0f>> %. The measured H2 loadings are not used: the source shows that a small leak changes them strongly (Schell et al. 2012, p. 63).", n=len(binary), b=_bl)

# %% [markdown]
# ### Claims and break table
#
# Each number is registered with its check. The thresholds were set with planning values known. The break table then injects one defect or one competing reading
# at a time and shows which claims fail.

# %%
_s = time.time()
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [("wall_over_carbon", "value", V(1e-9)), ("hL_printed", "value", V(1e-6)), ("hL_reading_min", "value", V(1e-6)), ("hL_reading_max", "value", V(1e-6)),
        ("check_times", "bound", dict(max=0.01, basis=CH, note="march rows for times and loadings; rtol of the check table")),
        ("check_ratio", "bound", dict(max=0.005, basis=CH, note="march rows for the two ratios; rtol of the check table")),
        ("arrival_rms_one", "bound", dict(max=12.0, basis=CH, note="%, one velocity factor; planning value known")),
        ("peak_rms_one", "bound", dict(max=6.0, basis=CH, note="K, one velocity factor")),
        ("arrival_rms_run", "value", V(0.01)), ("peak_rms_run", "value", V(0.01)), ("peak_low_run", "value", V(0.02)), ("peak_low_one", "value", V(0.02)),
        ("arrival_rms_authors", "value", V(1e-6)), ("peak_rms_authors", "value", V(1e-6)),
        ("arrival_rms_adiabatic", "bound", dict(min=20.0, basis=CH, note="%, the bed that keeps its heat must fail")),
        ("peak_rms_adiabatic", "bound", dict(min=10.0, basis=CH, note="K, the bed that keeps its heat must fail")),
        ("arrival_mean_adiabatic", "value", V(0.01)),
        ("runs_low_one", "exact", dict(margin=float(np.abs(SC["one factor"]["run_peak_mean"]).min()), min_margin=0.05, note="of 21; margin in K")),
        ("runs_low_run", "exact", dict(margin=float(np.abs(SC["base"]["run_peak_mean"]).min()), min_margin=0.05, note="of 21; margin in K")),
        ("fig11_worst_drawn", "bound", dict(max=4.0, basis=CH, note="%, CO2 fed until breakthrough, nine runs of Fig. 11, pressures as drawn")),
        ("fig11_worst_named", "value", V(0.03)),
        ("feed_drawn_ref", "value", V(1e-6)), ("feed_named_ref", "value", V(1e-6)), ("fig11_H2_low", "value", V(0.05)), ("fig11_H2_high", "value", V(0.02)),
        ("slice_worst", "value", V(1e-4)), ("slice_rms", "value", V(1e-4)),
        ("hW_effect_pct", "bound", dict(max=1.0, basis=CH, note="% of the reference time, h_W 5 to 0")), ("hW_effect_s", "value", V(0.05)), ("hW_effect_K", "value", V(0.05)),
        ("tenth_ratio", "value", V(0.01)),
        ("ratio_ref", "bound", dict(min=0.628, max=0.648, basis=CH, note="0.638 +- 0.01")), ("ratio_limit", "value", V(0.005)),
        ("t_lab", "value", V(0.005)), ("t_adiabatic", "value", V(0.005)), ("q_lab", "value", V(0.005)), ("q_adiabatic", "value", V(0.005)),
        ("qratio_ref", "value", V(0.005)), ("H2ratio_ref", "value", V(0.005)),
        ("ratio24_min", "bound", dict(min=0.60, basis=CH, note="24 conditions of Table 5")), ("ratio24_max", "bound", dict(max=0.73, basis=CH, note="24 conditions of Table 5")),
        ("qratio24_min", "value", V(0.005)), ("qratio24_max", "value", V(0.005)), ("H2ratio24_min", "value", V(0.005)), ("H2ratio24_max", "value", V(0.005)),
        ("ratio_2013", "value", V(0.01)), ("ratio_2013_slow", "value", V(0.01)), ("ratio_hL_half", "value", V(0.01)), ("ratio_hL_double", "value", V(0.01)),
        ("other_inputs_shift", "bound", dict(max=0.01, basis=CH, note="four other inputs, the allowance of ratio_ref")),
        ("drawn_peak_gap", "bound", dict(max=1.5, basis=CH, note="K, five peaks of the lines drawn in Fig. 4")), ("ratio_capacity", "value", V(0.01)),
        ("ratio_tube", "value", V(0.01)), ("ratio_fig10", "value", V(0.01)), ("ratio_L1p2_u2_hL32", "value", V(0.01)),
        ("q_heat_length_other", "bound", dict(max=5.0, basis=CH, note="%, loading of the bed that keeps its heat from 1.2 to 5 m at 25 and 75 % CO2; the bound was set after the values were known"))]
SPEC += [(f"refit_{k.replace(' ', '_').replace('.', 'p')}", "value", V(0.005)) for k in REFIT if k != "dH 20"]
SPEC += [("refit_dH_20", "bound", dict(min=0.70, basis=CH, note="the refit with 20 kJ/mol lies outside the range")),
         ("refit_min", "bound", dict(min=0.52, basis=CH, note="refits that score no worse than the base; the bound was set after the scores were known")),
         ("refit_max", "bound", dict(max=0.70, basis=CH, note="refits that score no worse than the base; the bound was set after the scores were known")),
         ("refit_count", "exact", dict(margin=float(np.abs(refit_scores.score.drop(["base", "one factor"]) / _ref_score - 1).min()), min_margin=0.02, note="of 12, offline scores")),
         ("score_live_gap", "bound", dict(max=0.05, basis=CH, note="live scores against the offline ones, four refits")),
         ("hand_late_min", "bound", dict(min=1.0, basis=CH, note="%, 24 conditions")), ("hand_late_max", "bound", dict(max=8.0, basis=CH, note="%, 24 conditions")), ("hand_late_mean", "value", V(0.03)),
         ("hand_T_low_min", "value", V(0.03)), ("hand_T_low_max", "value", V(0.03)), ("hand_T2_ref", "value", V(1e-6)), ("hand_t_ref", "value", V(1e-6))]
SPEC += [(f"hand_late_{t}", "value", V(0.05)) for t in ("10pct", "7pct", "4pct", "2pct", "100C", "u2", "u5")] + [("hand_late_1bar", "value", dict(rtol=0.1))]
SPEC += [("ceiling_count", "exact", dict(margin=B["ceiling_margin"], min_margin=0.5, note="of 21; margin in K")), ("ceiling_margin", "value", V(1e-3)),
         ("ceiling_count_17", "exact", dict(margin=float(np.abs(_c17).min()), min_margin=0.01, note="of 21, heat 17 kJ/mol; margin in K")),
         ("front_T2", "value", V(1e-6)), ("front_t", "value", V(1e-6)), ("iso_t", "value", V(1e-9)), ("q2_share_min", "value", V(1e-6)), ("q2_share_max", "value", V(1e-6))]
_tags = [f"L{x[0]:g}_u{x[1]}".replace(".", "p") for x in LENGTHS]
_keep = {"ratio_L1p2_u2", "ratio_L5_u1", "q_heat_L1p2_u5"}           # the numbers that the README quotes
SPEC += [(f"{q}_{t}", "value", V(0.01)) for t in _tags for q in ("ratio", "q_heat", "q_lab") if f"{q}_{t}" in _keep]
SPEC += [("q_heat_min", "value", V(0.01)), ("q_heat_max", "value", V(0.01)), ("q_lab_min", "value", V(0.01)), ("q_lab_max", "value", V(0.01))]
SPEC += [(f"flow_drop_{q}_{m}", "value", V(0.03)) for q in (20, 40) for m in ("min", "max")]
SPEC += [(f"diam_{m}_{100 * D:.0f}", "value", V(0.005)) for m, ds in (("keep", DIAMETERS), ("fall", DIAMETERS[:3])) for D in ds if D == 0.2]
SPEC += [(f"ratio_warm_{d}", "value", V(0.01)) for d in (10, 20, 40)] 
SPEC += [("order_grid_lab", "bound", dict(min=1.2, max=2.0, basis=CH, note="self-convergence, 50, 100, 200 cells; window set after the first ladder")),
         ("order_grid_heat", "bound", dict(min=1.2, max=2.0, basis=CH, note="the same, bed that keeps its heat")), ("order_against_check", "value", V(0.05)),
         ("ratio_grid_error", "bound", dict(max=0.003, basis=CH, note="ratio on 100 cells against the limit")),
         ("order_time_t", "bound", dict(min=1.5, max=2.5, basis="theory", note="second-order backward differences")), ("order_time_T", "bound", dict(min=1.5, max=2.5, basis="theory", note="second-order backward differences")),
         ("floor_effect_pct", "bound", dict(max=0.1, basis=CH, note="% of the reference time, floor 0.1 and 10 Pa")),
         ("closure_CO2", "bound", dict(max=1e-6, basis="tolerance", structural=True, note="of the feed; Newton tolerance 1e-7")), ("closure_H2", "bound", dict(max=1e-6, basis="tolerance", structural=True, note="of the feed")),
         ("closure_heat", "bound", dict(max=1e-6, basis="tolerance", structural=True, note="of the feed flux times 3 kJ/mol")),
         ("front_gap_T", "bound", dict(max=0.2, basis=CH, note="K, column against front theory")), ("front_gap_y", "bound", dict(max=0.002, basis=CH, note="plateau mole fraction")),
         ("front_gap_T24", "bound", dict(max=0.5, basis=CH, note="K, 24 conditions on 100 cells")), ("front_gap_t_pct", "bound", dict(max=1.5, basis=CH, note="%, fast uptake")),
         ("binary_worst", "bound", dict(max=6.0, basis=CH, note="%, ten CO2 loadings"))]
DROP = [f"{q}_{t}" for t in _tags for q in ("ratio", "q_heat", "q_lab") if f"{q}_{t}" not in _keep]
DROP += [f"t_warm_{d}" for d in (10, 20, 40)] + [f"diam_{m}_{100 * D:.0f}" for m, ds in (("keep", DIAMETERS), ("fall", DIAMETERS[:3])) for D in ds if D != 0.2]
DROP += ["arrival_rms_capacity", "peak_rms_capacity", "runs_closer_peaks", "fig11_rms_drawn", "fig11_rms_named", "slice_inside", "score_dH20_excess"]
NC |= {k: B.pop(k) for k in DROP}                                  # printed by the text, no claim: they decide nothing that the text states
assert set(B) == {n for n, _, _ in SPEC}, set(B) ^ {n for n, _, _ in SPEC}
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(B[name]), **opt)
    else:
        getattr(claims, kind)(name, float(B[name]), **opt)

# %%
ROWS = {}       # label: {claim: value with the defect}
ratio = lambda a, b, k="tCO2": a[k] / b[k]
_pick = [int(np.argmax(R24[:, j])) for j in range(3)] + [int(np.argmin(R24[:, j])) for j in range(3)]
EXT = [T5[i] for i in dict.fromkeys(_pick)]                      # the conditions with the extreme ratios
half = {("half", *k): b for k, b in wall_beds(0.5).items() if not (k[0] == "diameter" and k[1] != 0.2) and k != ("length", 1.2, 5)} | {("half", "T5", c): M.ref_bed(*c, hL=0.5 * M.hl_law(c[2] * 1e5)) for c in EXT}
BAD = half | {("double", c): M.ref_bed(*c, hL=2 * M.hl_law(c[2] * 1e5)) for c in EXT}
BAD |= {("Cs", *x): replace(REF, hL=0.0, Cs=768.0, L=x[0], Q=REF.Q * x[1]) for x in LENGTHS}
BAD |= {("slow", y, L): M.ref_bed(25.0, y, 15.0, hL=0.0, L=L, k_CO2=0.05) for y in (0.25, 0.75) for L in (1.2, 5.0)}
BAD |= {("void", "lab"): replace(REF, eps_gas=0.403 / 0.742), ("void", "adiabatic"): replace(REF, hL=0.0, eps_gas=0.403 / 0.742)}
BAD |= {("fig11", i): fig11_bed(r, hL=0.0) for i, r in enumerate(FIG11)} | {("floor",): replace(REF, floor=1e4)}
BAD |= {("Cs 500", w): replace(M.refit_bed(REF_RUN, UF_RUN[("Cs 600", *REF_RUN)], **refit_kw("Cs 600", Cs=500.0)), **({"hL": 0.0} if w else {})) for w in (0, 1)}
BAD |= {("flow^0.8", q): replace(REF, Q=q * 1e-5, hL=REF.hL * q ** 0.8) for q in (2, 4)}
X = M.march(BAD)
SB5 = score_runs("Cs 500", lambda k: M.refit_bed(k, UF_RUN[("Cs 600", *k)], **refit_kw("Cs 600", Cs=500.0)))
assert SB5["score"] > refit_scores.score["base"], SB5["score"]
W = M.march({"gas": replace(REF, hL=0.0, gas_heat=0.0), "H2": replace(REF, hL=0.0, dH_H2=0.0)}, t_end={"gas": 420.0, "H2": 420.0})

h = lambda *k: X[("half", *k)]
r = {"ratio_ref": ratio(S["adiabatic", "ref"], h("ref")), "qratio_ref": ratio(S["adiabatic", "ref"], h("ref"), "qCO2"), "H2ratio_ref": ratio(S["adiabatic", "ref"], h("ref"), "H2"),
     "ratio_2013": ratio(S["adiabatic", "2013", 2e-5], h("2013", 2e-5)), "ratio_2013_slow": ratio(S["adiabatic", "2013", REF.Q], h("2013", REF.Q)),
     "ratio_capacity": S["adiabatic capacity",]["tCO2"] / h("ref")["tCO2"],
     "ratio_tube": ratio(S["adiabatic", "tube"], h("tube")), "ratio_fig10": ratio(S["adiabatic", "fig10"], h("fig10")),
     "ratio_L1p2_u2_hL32": ratio(S["adiabatic", "length", 1.2, 2], h("hLflow", 2)), "other_inputs_shift": abs(ratio(S["adiabatic", "ref"], h("ref")) - B["ratio_ref"]), "drawn_peak_gap": float(np.abs(h("ref")["peaks"] - _o["drawn_peak"]).max())}
for j, (n_, k_) in enumerate((("ratio", "tCO2"), ("qratio", "qCO2"), ("H2ratio", "H2"))):
    r[f"{n_}24_max"] = max(ratio(S["T5 adiabatic", c], h("T5", c), k_) for c in EXT)
r |= {f"refit_{k.replace(' ', '_').replace('.', 'p')}": ratio(S["adiabatic", "refit", k], h("refit", k)) for k in REFIT if k != "dH 20"}
for x, t in zip(LENGTHS, _tags):
    if x == (1.2, 5):
        continue
    r[f"ratio_{t}"], r[f"q_lab_{t}"] = ratio(S[("adiabatic", "length", *x)], h("length", *x)), h("length", *x)["qCO2"]
_l = [r[f"q_lab_{t}"] for t in ("L1p2_u1", "L1p2_u2", "L2p4_u1", "L5_u1")]
r |= {"q_lab_min": min(_l), "q_lab_max": max(_l)}
r["diam_keep_20"] = ratio(S["adiabatic", "ref"], h("diameter", 0.2, True))
r["diam_fall_20"] = ratio(S["adiabatic", "ref"], h("diameter", 0.2, False))
r |= {f"ratio_warm_{d}": ratio(S["adiabatic", "warm", float(d)], h("warm", float(d))) for d in (10, 20, 40)}
_t = {(q, a): q * h("flow", q, a if q > 1 else 0.0)["tCO2"] for q in FLOWS for a in (0.0, 0.32)}
for q in (2, 4):
    d = [100 * (1 - _t[q, a] / _t[1, a]) for a in (0.32, 0.0)]
    r[f"flow_drop_{10 * q}_min"], r[f"flow_drop_{10 * q}_max"] = min(d), max(d)
ROWS["sensitivity: h_L of the lab columns x 0.5"] = r
ROWS["sensitivity: h_L of the lab columns x 2 (conditions with the extreme ratios)"] = {f"{n_}24_min": min(ratio(S["T5 adiabatic", c], X["double", c], k_) for c in EXT)
                                                                          for n_, k_ in (("ratio", "tCO2"), ("qratio", "qCO2"), ("H2ratio", "H2"))}
_l = {t: X[("Cs", *x)]["qCO2"] for x, t in zip(LENGTHS, _tags)}
_m = [_l[t] for t in ("L1p2_u1", "L1p2_u2", "L2p4_u1", "L5_u1")]
ROWS["sensitivity: C_s 768 J/(kg K) in the bed that keeps its heat"] = {f"q_heat_{t}": v for t, v in _l.items()} | {"q_heat_min": min(_m), "q_heat_max": max(_m)} | {
    k: ratio(X["Cs", 1.2, 1], S["hL", f]) for k, f in (("ratio_hL_half", 0.5), ("ratio_hL_double", 2.0))}
_vl, _va = (X["void", k]["tCO2"] / LAD[k][100]["tCO2"] for k in ("lab", "adiabatic"))
_ql, _qa = (X["void", k]["qCO2"] / LAD[k][100]["qCO2"] for k in ("lab", "adiabatic"))
ROWS["voids of the balances eps_b instead of eps_t (100 cells, scaled to the limit)"] = {
    "t_lab": B["t_lab"] * _vl, "t_adiabatic": B["t_adiabatic"] * _va, "q_lab": B["q_lab"] * _ql, "q_adiabatic": B["q_adiabatic"] * _qa,
    "check_times": abs(_vl * (1 + CHECK["fv_tCO2_lab_s"]) - 1), "check_ratio": abs(_va / _vl * (1 + CHECK["fv_ratio_t"]) - 1), "ratio_limit": B["ratio_limit"] * _va / _vl}
ROWS["a tenth of the metal in the test of the outside insulation"] = {
    "hW_effect_pct": 100 * abs(ratio(STORE["tenth, hW 0"], STORE["tenth"]) - 1), "hW_effect_s": STORE["tenth, hW 0"]["tCO2"] - STORE["tenth"]["tCO2"],
    "hW_effect_K": float(np.abs(_T590["tenth, hW 0"] - _T590["tenth"]).max())}
ROWS["a tenth of the metal in the heat store"] = {"wall_over_carbon": store(replace(REF, wall=0.1))}
ROWS["the full metal where a tenth is claimed"] = {"tenth_ratio": S["adiabatic", "ref"]["tCO2"] / STORE["hW 5"]["tCO2"]}
ROWS["a plain tube of 2 mm in the heat store"] = {"wall_over_carbon": store(replace(REF, Ro=REF.Ri + 0.002))}
SB = score_runs("dH", lambda k: M.ref_bed(*k, dH_CO2=0.6 * 26000.0))
SBr = score_runs("run, no metal", lambda k: M.without_wall(M.refit_bed(k, UF_RUN[("base", *k)], **refit_kw("base"))))
ROWS["heat of CO2 x 0.6 in the 21 runs, one velocity factor"] = {"arrival_rms_one": SB["arrival_rms"], "peak_rms_one": SB["peak_rms"], "peak_low_one": -SB["peak_mean"]}
ROWS["the 21 runs without the metal, velocity factors of the base refit"] = {
    "arrival_rms_run": SBr["arrival_rms"], "peak_rms_run": SBr["peak_rms"], "peak_low_run": -SBr["peak_mean"], "runs_low_run": int(np.sum(SBr["run_peak_mean"] < 0)),
    "score_live_gap": abs(SBr["score"] / refit_scores.score["base"] - 1)}
ROWS["the wall put back into the bed that keeps its heat"] = {"arrival_rms_adiabatic": B["arrival_rms_one"], "peak_rms_adiabatic": B["peak_rms_one"], "arrival_mean_adiabatic": SC["one factor"]["arrival_mean"]}
ROWS["the 21 runs scored for the bed that keeps its heat, one velocity factor"] = {"runs_low_one": int(np.sum(SC["adiabatic"]["run_peak_mean"] < 0))}
_sh = {k: {**o, "arrive": o["arrive"] - 5.0, "peak": o["peak"] - 1.0} for k, o in runs.obs.items()}
_keep, runs.obs = runs.obs, _sh
_a = runs.score_drawn()
runs.obs = _keep
ROWS["measured arrivals 5 s and highest readings 1 K lower, authors' lines"] = {"arrival_rms_authors": _a["arrival_rms"], "peak_rms_authors": _a["peak_rms"]}
_e = np.array([100 * (X["fig11", i]["tCO2"] / TIME_T5[c[:3]][1] - 1) for i, c in enumerate(FIG11)])
_eh = np.array([100 * (X["fig11", i]["H2"] / c[4] - 1) for i, c in enumerate(FIG11)])
ROWS["bed that keeps its heat for the nine runs of Fig. 11"] = {"fig11_worst_drawn": float(np.abs(_e).max()), "fig11_rms_drawn": rms(_e), "fig11_worst_named": float(np.abs(_e).max()), "fig11_rms_named": rms(_e),
                                                               "fig11_H2_low": -_eh.max(), "fig11_H2_high": -_eh.min()}
ROWS["recovery left out of the implied feed"] = {"feed_drawn_ref": B["feed_drawn_ref"] * FIG11[_iref][5], "feed_named_ref": B["feed_named_ref"] * FIG11[_iref][5]}
_ds = np.array([M.slice_temperature(M.ref_bed(*k, Cw=2e6)) - runs.obs[k]["T_last_35"] for k in runs.keys])
ROWS["sensitivity: C_w x 0.5 in the slice balance"] = {"slice_inside": int(np.sum(np.abs(_ds) <= 3.5)), "slice_worst": float(np.abs(_ds).max()), "slice_rms": rms(_ds)}
_n2 = M.printed_nusselt(replace(REF, Q=1e-5), viscosity=3e-5)["hL"] / NU["hL"]
ROWS["sensitivity: viscosity 3e-5 Pa s in the printed Nusselt expression"] = {k: B[k] * _n2 for k in ("hL_printed", "hL_reading_min", "hL_reading_max")}
ROWS["C_s 500 J/(kg K) with the constants of the C_s 600 refit, admitted as a refit"] = {"refit_min": ratio(X["Cs 500", 1], X["Cs 500", 0])}
ROWS["refits admitted up to 1.5 times the base score"] = dict(zip(("refit_count", "refit_min", "refit_max"), refit_range(1.5)))
ROWS["sensitivity: the refit with 33.8 kJ/mol in place of that with 20"] = {"refit_dH_20": B["refit_dH_33p8"]}
_t8 = {q: q * (X["flow^0.8", q] if q > 1 else S["flow", 1, 0.0])["tCO2"] for q in (1, 2, 4)}
ROWS["sensitivity: h_L with flow^0.8 instead of flow^0.32"] = {f"flow_drop_{10 * q}_min": 100 * (1 - _t8[q] / _t8[1]) for q in (2, 4)}


def hand_numbers(rule):
    """The numbers of R4 for one version of the hand rule."""
    H = {c: rule(M.ref_bed(*c)) for c in T5 + LEAN}
    a = np.array([late(c, H[c], S["T5 adiabatic", c]) for c in T5])
    dT = np.array([S["T5 adiabatic", c]["Tmax"] - H[c]["T2"] for c in T5])
    e = {c: late(c, H[c], S["lean", c]) for c in LEAN}
    return {"hand_late_min": a.min(), "hand_late_max": a.max(), "hand_late_mean": a.mean(), "hand_T_low_min": dT.min(), "hand_T_low_max": dT.max(),
            "hand_T2_ref": H[REF_RUN]["T2"], "hand_t_ref": H[REF_RUN]["t"], "hand_late_1bar": e[LEAN[4]], "hand_late_100C": e[LEAN[5]]} | {
                f"hand_late_{100 * c[1]:.0f}pct": e[c] for c in LEAN[:4]} | {
                    f"hand_late_{k}": 100 * (rule(beds["length", *x])["t"] / S["adiabatic", "length", *x]["tCO2"] - 1) for x, k in (((1.2, 2), "u2"), ((1.2, 5), "u5"))}


ROWS["hand rule without the gas in the voids"] = hand_numbers(lambda b: M.hand_rule(b, voids=False))
ROWS["hand rule without the heat of the adsorbed CO2"] = hand_numbers(lambda b: M.hand_rule(b, adsorbed_heat=False))
ROWS["sensitivity: hand rule with 20 kJ/mol"] = hand_numbers(lambda b: M.hand_rule(replace(b, dH_CO2=20000.0)))
ROWS["sensitivity: Langmuir set instead of the Sips set"] = {"binary_worst": _bl, "iso_t": M.isothermal_front(replace(REF, langmuir=1.0))}
_q17 = np.array([M.fronts(M.ref_bed(*c, dH_CO2=17000.0))["q2"] / M.feed_loadings(M.ref_bed(*c))[1] for c in T5])
_f17 = M.fronts(replace(REF, dH_CO2=17000.0))
ROWS["sensitivity: heat of CO2 17 kJ/mol in the front theory"] = {"ceiling_count": B["ceiling_count_17"], "ceiling_margin": float(_c17.min()), "front_T2": _f17["T2"], "front_t": _f17["tCO2"],
                                                    "q2_share_min": _q17.min(), "q2_share_max": _q17.max()}
ROWS["sensitivity: heat of CO2 15 instead of 17 kJ/mol in the ceiling test"] = {"ceiling_count_17": int(np.sum(ceiling(dH_CO2=15000.0) > 0))}
UP = M.cell_count_study({k: LADDER_BEDS[k] for k in ("lab", "adiabatic")}, GRIDS, limiter=upwind)
_u = {k: [UP[k][n]["tCO2"] for n in GRIDS] for k in UP}
ROWS["first-order upwind faces"] = {"order_grid_lab": M.orders(_u["lab"])[0], "order_grid_heat": M.orders(_u["adiabatic"])[0],
                                    "order_against_check": float(np.log2(abs(_u["adiabatic"][0] / 293.642460466 - 1) / abs(_u["adiabatic"][1] / 293.642460466 - 1)))}
ROWS["lab column on 100 cells, bed that keeps its heat on 50"] = {"ratio_grid_error": abs(LAD["adiabatic"][50]["tCO2"] / LAD["lab"][100]["tCO2"] - B["ratio_limit"])}
_be = time_orders(second_order=False)[0]
ROWS["backward Euler steps"] = {"order_time_t": _be[0], "order_time_T": _be[1]}
ROWS["isotherm linear below 10 kPa"] = {"floor_effect_pct": 100 * abs(X["floor",]["tCO2"] / S["ref",]["tCO2"] - 1)}
ROWS["heat carried by the gas left out of the column only"] = {"front_gap_T": abs(W["gas"]["Tmax"] - _f["T2"]), "front_gap_y": abs(W["gas"]["yCO2"][-1] - _f["y2"]), "front_gap_T24": abs(W["gas"]["Tmax"] - _f["T2"])}
ROWS["heat of H2 left out of the column only"] = {"front_gap_T": abs(W["H2"]["Tmax"] - _f["T2"]), "front_gap_y": abs(W["H2"]["yCO2"][-1] - _f["y2"])}
ROWS["front theory without the gas in the voids"] = {"front_gap_t_pct": 100 * abs(_half / M.fronts(replace(REF, eps_t=1e-6))["tCO2"] - 1)}

_ls = [abs(100 * (X["slow", y, 5.0]["qCO2"] / X["slow", y, 1.2]["qCO2"] - 1)) for y in (0.25, 0.75)]
ROWS["sensitivity: uptake rate k_CO2 0.05 in the bed that keeps its heat at 1.2 and 5 m, 25 and 75 % CO2"] = {"q_heat_length_other": max(_ls)}
ROWS = {row: {k: v for k, v in d.items() if k in claims.metrics} for row, d in ROWS.items()}     # claims that decide nothing are no claim
assert all(ROWS.values()), [row for row, d in ROWS.items() if not d]
claims.define_rows(list(ROWS))
_hit = {}
for row, d in ROWS.items():
    _hit[row] = [(k, v) for k, v in d.items() if claims.breaks(row, k, v)]
TIMES["break table"] = time.time() - _s
print(f"{'injected defect or competing reading':<80} {'failed':>8}  examples (claim: value with the defect)")
for row, d in ROWS.items():
    print(f"{row:<80} {len(_hit[row]):3d} of {len(d):2d}  " + "; ".join(f"{k}: {v:.4g}" for k, v in _hit[row][:2]))
_caught = {k for v in _hit.values() for k, _ in v}
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(sorted(set(claims.metrics) - _caught)) or 'none'}")

# %% [markdown]
# **What the page does not claim.** That a wide bed was measured; that the metal of the lab column is the steel tube alone (it is the tube with its heating jacket); that the ratio holds in a cycle, from a warm or loaded bed, or at another length or flow; that the
# fitted $h_L$ is the one of the paper; that the program of the authors was reproduced, or why it differs; that a constant or a figure of the paper is
# wrong; that the flow was low. Table 5 and Fig. 11 are simulations of the paper, not measurements.

# %% [markdown]
# ## What pymrm adds
#
# The column with its wall as one Newton system: `ConvFluxTVD` with its exact Jacobian for the fronts, `NumJac` for the local balances and the face fluxes, the gas flow as
# an unknown, and many beds at once on a leading axis, which makes the 21 runs and the 24 conditions cheap enough to run live. A SciPy script could do the same; the check values
# come from one. The model is that of the paper without its pressure drop, and the route (fit the lab column, then set the heat transfer to the wall to zero) is the authors' own (2013,
# p. 186). The size of the effect for this column, the score against the 21 runs, the refits, the slice balance and the hand rule are the page's; whether a textbook has the hand rule was not checked.

# %% [markdown]
# ## Reuse
#
# - **What it means in practice.** For the first pass through a clean bed at feed temperature do as the authors do (2013, p. 186): fit the model to the lab run, then set the heat transfer to the wall to zero
#   for a wide bed (`model.breakthrough` with `hL = 0`, or `model.hand_rule`). In this model that loading barely changes from 1.2 to 5 m and between one and two times the flow; at five times the flow or in a shorter bed it is lower (R5). The time ratio of the lab column does not carry over.
# - **Measuring.** In this model a faster or a wider lab column is nearer to the bed without a wall. Outside insulation changes the time little: the metal itself takes the heat.
# - **`breakthrough(bed)`** takes a `Bed` (sizes, feed fraction, pressure in Pa, flow in m³/s at the pressure and temperature of the column, `hL` and metal, or `hL = 0`) and returns time, loading, pure H2 and highest temperature. **`hand_rule(bed, check=True)`** returns the plateau temperature, the loading and the time. Both are run below on a new case.
#   They raise on a wrong input, outside the range of the isotherm data and when a run ends before breakthrough; `hand_rule` warns outside the tested feeds, temperatures and pressures, when $k_{CO_2}t$ is below 28, and for a bed shorter than 0.6 m, where dispersion makes the rule later still.
# - **For your own column** set `Ro` and `Cw` to your own metal and fit `hL` to two or more thermocouples: the ratio depends on both. The paper says that "these parameters have to be
#   estimated from experiments carried out in the range of conditions (geometry, flows, etc.) of interest" (p. 152). The first line below gives the ratio for a plain steel tube of 2 mm.
# - **What the page does not know:** another adsorbent (change `SIPS`, the heats and `Cs` together), water in the gas, a cycle, temperature profiles over the radius, pressure drop.
# - **Related pages:** `J1.26` (heat in a temperature swing step), `J1.18` (choice of the isotherm for a hydrogen bed), `J1.16` (a cycle), `J1.5` (the linear driving force), `J1.9` (front theory for several components at one temperature), `J1.4` (mixture adsorption), `I1.30` (steam rinse of a CO2 bed).
#
# **Cite the source, not this page:** Casas, N., Schell, J., Pini, R., Mazzotti, M. (2012), Adsorption 18, 143-161, doi 10.1007/s10450-012-9389-z.
#
# **References.** Casas, N., Schell, J., Joss, L., Mazzotti, M. (2013), Sep. Purif. Technol. 104, 183-192, doi 10.1016/j.seppur.2012.11.018. Schell, J., Casas, N., Pini, R., Mazzotti, M. (2012), Adsorption 18, 49-65, doi 10.1007/s10450-011-9382-y.
# Cited by the 2012 paper and not read, among others: Ruthven (1984), Kim et al. (1994), Lopes et al. (2011), Mulgundmath et al. (2012).

# %%
say("**A plain steel tube of 2 mm** in place of the lumped tube and heating jacket, with the same $h_L$ (reference condition): the metal holds <<tube_store:.1f>> times the heat of the carbon, against <<wall_over_carbon:.1f>>, "
    "and the ratio of the times is <<ratio_tube:.2f>>.")
new = M.Bed(L=2.0, y=0.40, p=20e5, Q=1.5e-5, hL=M.hl_law(20e5))
a, b, c = M.breakthrough(new), M.breakthrough(M.without_wall(new)), M.hand_rule(new, check=True)
print("2 m, 40 % CO2, 20 bar, 25 C, 15 cm3/s in the same tube:")
print(f"  lab column               {a['t']:6.0f} s  {a['q']:.2f} mol/kg  highest {a['Tmax']:.0f} K")
print(f"  bed that keeps its heat  {b['t']:6.0f} s  {b['q']:.2f} mol/kg  highest {b['Tmax']:.0f} K   (ratio {b['t'] / a['t']:.2f})")
print(f"  hand rule                {c['t']:6.0f} s  {c['q2']:.2f} mol/kg  plateau {c['T2']:.0f} K   ({100 * (c['t'] / b['t'] - 1):.1f} % late)")
print("\nwhat a wrong or untested input does:")
for text, call in (("feed fraction 1", lambda: M.breakthrough(replace(new, y=1.0))), ("negative flow", lambda: M.hand_rule(replace(new, Q=-1e-5), check=True)),
                   ("pressure in bar", lambda: M.breakthrough(replace(new, p=20.0))), ("0 C", lambda: M.hand_rule(replace(new, T0=273.15), check=True)),
                   ("run of 100 s", lambda: M.breakthrough(new, n=50, t_end=100.0)), ("4 % CO2, hand rule", lambda: M.hand_rule(replace(new, y=0.04), check=True)),
                   ("15 % CO2, hand rule", lambda: M.hand_rule(replace(new, y=0.15), check=True)),
                   ("0.3 m, 40 cm3/s", lambda: M.hand_rule(replace(new, L=0.3, Q=4e-5), check=True)),
                   ("0.1 m, 1 cm3/s", lambda: M.hand_rule(M.ref_bed(45.0, 0.25, 15.0, L=0.1, Q=1e-6, hL=0.0), check=True)),
                   ("120 C, no wall", lambda: M.breakthrough(replace(new, T0=393.15, hL=0.0), n=50))):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            call()
            msg = "warns: " + str(w[0].message) if w else "no message"
        except (ValueError, RuntimeError) as e:
            msg = "raises: " + str(e)
    print(f"  {text:20s} {msg}")
print("\nthe hand rule in two cases inside its tested conditions (45 C, 25 % CO2, the flow of the reference run, no wall):")
_late = []
for L_, p_ in ((0.62, 15.0), (0.95, 35.0)):
    bed_ = M.ref_bed(45.0, 0.25, p_, L=L_, hL=0.0)
    with warnings.catch_warnings(record=True) as w_:
        warnings.simplefilter("always")
        h_ = M.hand_rule(bed_, check=True)
    t_ = M.breakthrough(bed_)["t"]
    _late.append(100 * (h_["t"] / t_ - 1))
    print(f"  {L_} m, {p_:.0f} bar: rule {h_['t']:.0f} s, column {t_:.0f} s, late {_late[-1]:.1f} %, " + (f"warns: {w_[0].message}" if w_ else "no message"))
_all = [*L24, *LL.values(), B["hand_late_u2"], B["hand_late_u5"], *_late]
say("Without a warning the rule can still be about <<x:.0f>> % late, for a lean, warm feed in a bed of about 0.6 m." + (" In the cases compared above it was late every time, so do not run up to its time." if min(_all) > 0 else ""), x=max(_late))
B_REUSE = 100 * (c["t"] / b["t"] - 1)
assert 0 < B_REUSE < 8 and msg != "no message"
print(f"\nrun time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.says("0.64", "ratio_ref")
claims.says("0.52", "refit_min")
claims.says("0.70", "refit_max")
claims.says("3", "peak_low_run")
claims.says("4", "peak_low_one")
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# title: "Electrically heated reformer tube: how much of the exit temperature rise is gas diffusion?"
# description: "For the same methane conversion the exit of Wismann and co-workers' electrically heated reformer must be hotter at higher flow. A laminar tube model without catalyst kinetics gives the part of that rise that diffusion in the gas accounts for: about a quarter at 72 % conversion, less if the coat is weak near the exit; near the end of the full coat, calculated for one run, the larger part of the distance to equilibrium."
# categories: [sec:I, struct:S6, struct:S10, tier:T1, data:tier4, phase:gas-solid]
# date: 2026-12-24
# ---
#
# # Electrically heated reformer tube: how much of the exit temperature rise is gas diffusion?
#
# **Catalog ID:** `I1.11` · **Structures:** `S6`, `S10` · **Tier:** T1
#
# **In the electrically heated reformer tube of Wismann et al. (2019), the exit has to be hotter at higher flow for the same
# methane conversion: at 72 %, 73 °C hotter at 1700 than at 340 Nml/min (read from their Fig. 3D). The authors see the limit
# set by diffusion in the gas in this rise. For a coat that keeps the gas at the wall at equilibrium, diffusion in the
# laminar gas gives an estimated 19 °C of it, a quarter, or a fifth to a half with the other choices tried; if the coat is
# weak near the exit, like the thin residual layer there, it gives less, 12 °C in the case computed here. Near the end of
# the full coat gas diffusion seems to be the larger part of the distance to equilibrium (calculated for one run, at 1700
# Nml/min), but much of the rise seems to come from behind the coat, where the exit temperature is measured. So before you
# read a hotter exit as gas diffusion, calculate the gas part and ask how much catalyst is left at the thermocouple.**
#
# In their Fig. 3A run (1700 Nml/min, 85 %) the exit is 71 K hotter than the end of the full coat, while the drawn
# equilibrium temperature (their model, read here as gas on the axis) rises 24 K: about half of the 101 K gap arises behind
# the full coat. The thesis (Fig. 6.1, read by eye) shows a jump there of about 50 K at 1020 Nml/min and 76 %, and 7 K at
# 340 and 58 %. It calls the reaction there kinetically limited (p. 67); the cause is not established. Inside the coat, at
# 36 cm, the model gives the gas part as about 25 of 41 K in this run, with the conversion from a heat balance.
#
# The gas part is an estimate, not a bound: 21 to 34 % of the rise for diffusivities 20 % higher or lower, taken at the end of
# the full coat.
#
# The gas part is a calculation, set against a measured rise. The paper cites its fig. S10 for the external limitation; that
# figure is in the supplement, which was not consulted for this page.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "I1.11-electrified-reformer-gas-diffusion-share"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, BlockLayout, NumJac, newton,
# checks.observed_orders and checks.find_roots. numpy and scipy: property functions, splines, the film.
import re
import time
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# Steam reforming of methane takes in much heat. In industry the heat comes from burners outside the tubes. Wismann and co-workers let an
# alternating current run through the tube wall instead and coat the inside of the tube with a thin nickel catalyst. The heat is
# then made a fraction of a millimetre from where the reaction needs it.
#
# The gas still has to reach the coat. The flow is laminar, so methane and steam get to the wall by diffusion alone,
# and the gas at the wall is closer to complete conversion than the mean gas. A wall gas with a higher conversion needs a higher
# temperature. This makes the wall hotter than the equilibrium temperature of the mixed gas, more so at higher flow. A slow
# reaction, or slow diffusion inside the coat, does the same. The question of this page is how much of the measured
# effect of the flow is diffusion in the gas.

# %% [markdown]
# ## The published model
#
# The paper prints two reactions (p. 756) and no other equation:
#
# $$\mathrm{CH_4 + H_2O \rightleftharpoons CO + 3H_2},\qquad \mathrm{CO + H_2O \rightleftharpoons CO_2 + H_2}.$$
#
# Its results come from experiments and from a computational fluid dynamics model; for materials and methods the paper refers to its supplement. The four
# pages of the paper give no rate equation, no diffusivity, no power and no heat flux as a number.
#
# **What the authors say about the flow.** In the paper and in the first author's thesis, on the same measurements:
#
# | Science, p. 758 | Thesis, p. 69 |
# |---|---|
# | "The external diffusion limit can be seen by the increased temperature required to reach equivalent conversion as the flow rate increases (Fig. 3D)." | "At low conversion, the approach is nearly independent of conversion, but increases with flow, indicating external mass transfer limitation." |
#
# The approach is the exit temperature minus the equilibrium temperature of the exit gas. Neither sentence says that all of the rise is
# diffusion in the gas, and neither text gives a share there. The paper also names diffusion inside the coat, which "limits the utilization of the catalyst"
# (p. 758), and "increasing kinetic hindrance of the reaction" near full conversion (p. 758).
# Of its own model the thesis says that it "slightly overpredicts the approach temperature at low conversion" (p. 69).
# The thesis puts the reading at its strongest: "The linear part at low conversion indicate mass transfer limitation, while
# the exponential part indicate kinetic limitation" (caption of Fig. 6.2, p. 69), and, for industrial conditions, "external
# mass transfer is limiting for the majority of the reactor length, as predicted based on Figure 6.2" (p. 86). The calculated
# share of the rise does not follow the caption: it grows with conversion. The sentence of p. 86 is about the length of the
# reactor, and at the one position that this page looks at, near the end of the full coat, gas diffusion is the larger part too (below).
# The thesis appends a follow-up paper that prints a description of a model of this reactor (pp. 120, 137 to 139), and it
# prints a calculated heat flux (Fig. 6.4, p. 71); this page does not use them.
#
# **Where the temperature is read.** The paper calls it the "catalyst exit temperature" (Fig. 3D) and gives no position. The thesis takes the "highest
# measured temperature" and prints z = 44.5 (cm on the axis of its Fig. 6.1; p. 69); in its Fig. 6.1 the last thermocouple in the
# residual catalytic region is drawn near 43 cm. The full coat ends at 39 cm. Behind it lies what the paper calls "a thin
# residual layer of catalytically active coat (<5 µm)" (p. 757), and of
# the stretch from 40 to 45 cm the thesis says that "the steeper slope indicates it is kinetically limited" (p. 67).
#
# **The model of this page** (CHOSEN; not the authors'). The gas in the coated part is at equilibrium *at the wall*. Any real catalyst needs a hotter
# wall than that, so the model gives the part of the temperature gap that remains with an infinitely fast catalyst that is active
# up to where the temperature is read. With mole
# fractions $y_i$, axial molar flux $G$, wall extents $N_1, N_2$ of the two reactions (mol/m²/s) and radius $a$:
#
# $$\frac{\partial (G y_i)}{\partial z} + \frac1r\frac{\partial (r N_i)}{\partial r} = 0,\qquad
#   N_i = N_r\,y_i - C D_i\frac{\partial y_i}{\partial r},\qquad
#   G = 2 G_m\left(1-\frac{r^2}{a^2}\right),\qquad \frac{dG_m}{dz}=\frac{4N_1}{a}$$
#
# $$\frac{\partial}{\partial z}\Big(G\sum_i y_i h_i\Big) + \frac1r\frac{\partial}{\partial r}\Big[r\Big(\sum_i N_i h_i - \lambda\frac{\partial T}{\partial r}\Big)\Big]=0$$
#
# At the wall $-N_i = \nu_{1i}N_1+\nu_{2i}N_2$, the heat flux $q$ enters, and in the coated part
# $\ln K_j(T_w) = \sum_i \nu_{ji}\ln y_{i,w} + (2, 0)_j \ln p$ with $p$ in bar. $N_r$ is the inward flow of the gas that the reaction makes. The two equilibrium conditions
# replace a rate equation: they are algebraic equations for $N_1$ and $N_2$, which is why the page carries the structure `S10`
# besides the two-dimensional `S6`.
#
# | symbol | meaning | code |
# |---|---|---|
# | $X$ | methane conversion of the mixed gas | `x_cup` |
# | $T_{eq}(X)$ | temperature at which the feed at full equilibrium has conversion $X$ | `Gas.t_eq` |
# | measured gap | $T_{exit}$ of Fig. 3D minus $T_{eq}(X)$ | `Studies.measured` |
# | gas gap | calculated wall temperature at the end of the coat minus $T_{eq}(X)$ | `GapCurve.gap` |
# | rise | gap at the higher flow minus gap at the lower flow, at the same $X$ | `Studies.rise` |
# | share | calculated gas part of the measured rise | `Studies.shares` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Also read in the paper:** the thermocouples are spot welded to the tube (p. 757); the difference across the coat does not
# exceed 2 °C along the linear section of the temperature profile, and there is no discernible gradient across the wall
# (p. 758). The thesis ascribes the gentle fall of its heat flux along the coat to heat loss through the insulation (p. 71).
#
# **Printed in the paper** (pp. 757, Figs. 2 and 3): outer diameter 6.0 mm, wall 0.35 mm, coat 128 µm over 28 cm, feed
# CH₄/H₂O/H₂ 30/60/10 preheated to 100 °C, 50 mbar above ambient, flows 1700, 1020 and 340 Nml/min. The thesis labels the middle flow 1020 in
# its Fig. 6.1 and 920 in its Fig. 6.2; the rival fit below uses that series.
#
# **CHOSEN by the page:**
#
# - ambient pressure 101325 Pa; the feed ratio as mole fractions; Nml at 0 °C and 101325 Pa;
# - Poiseuille profile kept while the gas expands; no axial diffusion, no pressure drop, no buoyancy, no radiation of the gas,
#   no thermal diffusion, no temperature drop across the coat (at most 2 °C along the linear section, p. 758);
# - diffusivities after Fuller et al. (1966) with the volumes of page `A4.5`, mixed after Wilke, all varied by ±20 %;
# - conductivity $\lambda = C c_p D_{H_2O}$ (Lewis number 1; 0.5 and 2 tried);
# - uniform heat flux, starting 5 cm before the coat (1 and 10 cm tried); the paper speaks of "the nearly constant heat flux" (p. 758);
# - enthalpies and equilibrium constants from the NIST Shomate rows on page `D3.8`; the water row starts at 500 K and is used from 373 K.
#
# **Thresholds.** The limits in the claims table (one third, one half, and so on) were set when values from a planning calculation were
# already known. They are not predictions.

# %%
shomate = load_data("nist-webbook-shomate.csv", page="D3.8-degroote-froment-cpox-adiabatic-reformer")
fuller = load_data("fuller-1966-table1-diffusion-volumes.csv", page="A4.5-fuller-schettler-giddings").set_index("entry")["diffusion_volume"]
volumes = {"CH4": fuller["C"] + 4 * fuller["H"], **{s: fuller[s] for s in ("H2O", "H2", "CO", "CO2")}}
C0 = M.Config()
gas = M.Gas(shomate, volumes, pressure=C0.pressure)
print("tube radius open to the gas: %.3f mm" % (C0.tube.radius * 1e3))
print("feed: " + ", ".join(f"{f} Nml/min = {M.molar_flow(f) * 1e3:.4f} mmol/s" for f in M.FLOWS))
print("Fuller diffusivity at 900 K and the tube pressure, cm2/s, water with " + ", ".join(
    f"{s} {gas.d_binary[1, i] * 900**1.75 * 1e4:.2f}" for i, s in enumerate(M.SPECIES) if i != 1))

# %% [markdown]
# ## The data
#
# Fig. 3 of the paper is vector graphics, so markers, bars and lines were read from the drawing itself. Used here: the 16 measured points of Fig. 3D, its
# equilibrium line, the thermocouples of Fig. 3A, and the conversion line of Fig. 3A, which is the authors' model and not a measurement.
# The thesis shows the same measurements as approach temperatures (Fig. 6.2). A few of its markers were read by
# eye, only to check the gaps computed here.
#
# **Borrowed data.** Page `D3.8` supplies the NIST rows. It finds small enthalpy steps where the ranges of the rows meet (13 J/mol for methane at 1300 K), far too small
# to matter beside the heats of reaction. Page `A4.5` supplies the diffusion volumes. Its findings matter here: the mean error of 4.3 % that the correlation is known for is a fit error,
# single simple-gas points miss by more than 10 %, and its data were measured mostly far below the temperatures of a reformer. The band of ±20 % allows for this.
#
# **Not used:** Fig. 3B and C and Fig. 4 of the paper; one more point in its Fig. 6.2, at the middle flow and
# 50 % conversion, below the axis of Fig. 3D.

# %%
names = {"measured": "wismann-2019-fig3d-measured.csv", "lines": "wismann-2019-fig3d-lines.csv",
         "wall": "wismann-2019-fig3a-wall-temperature.csv", "line_a": "wismann-2019-fig3a-model-lines.csv",
         "eye": "wismann-2019-thesis-by-eye.csv"}
data = {k: load_data(v, page=PAGE) for k, v in names.items()}
table = load_data("check_values.csv", page=PAGE)
data["check"] = table.set_index("name")["value"]
for v in names.values():
    print(cite_data(load_meta(v, page=PAGE)))

# %% [markdown]
# ## PyMRM implementation
#
# The model is marched along the tube with backward Euler steps of 5 mm on 20 radial cells. One step is one Newton system with three groups of unknowns
# (`BlockLayout`): the cells `(case, r, 6)` with five mole fractions and the temperature, the same six fields at the wall, and the
# two wall extents.
#
# - `construct_grad` and `construct_div` with `nu=1` (cylindrical) are assembled once. The wall value is an unknown, so it enters the gradient through `shapes_d`.
# - The radial flux depends on all fields at a face; `NumJac` differentiates it there, and the operators carry this to the cells.
# - Many cases march side by side: every flow, heat flux and diffusivity factor is one entry on the first axis.
# - The conversion cannot be prescribed. A set of heat fluxes is run for each flow, and the wall temperature is interpolated at the wanted conversion.
#
# `model.py` holds the march (`March`), the gas properties (`Gas`), the film estimate and the studies.

# %%
S = M.Studies(shomate, volumes, data)
B = {}
for study in (S.equilibrium, S.shares, S.rival, S.split, S.residual, S.position, S.by_eye, S.route, S.orders, S.linear, S.coat, S.film, S.film_limits,
              S.sensitivity, S.balance):
    B.update(study(C0))
B.update(S.line_a(C0))
T_BASE = time.time() - T_START

# %%
# Check table: every row must be met before the first claim is registered.
computed = {"eq_line_maxdev_points": B["eq_line_gap"]}
for t_c in (600, 700, 800):
    computed[f"eq_X_{t_c}C"], computed[f"eq_W_{t_c}C"] = gas.equilibrium(t_c + M.KELVIN)
computed["lnK1_900K"], computed["lnK2_900K"] = gas.ln_k(900.0)
computed["graetz_wall_minus_mean"], computed["graetz_centre_minus_wall"] = M.graetz_limits()
for f, x, gap, *_ in B["points"]:
    computed[f"meas_gap_{f}_{100 * x:.1f}"] = gap
    if f > 340 and x < 0.83:
        computed[f"film_gap_{f}_{100 * x:.1f}"] = M.film_gap(gas, C0.tube, f, x)
computed.update(B["route_rows"])
for tag, lab in (("61", "61.1"), ("72", "72.4"), ("85", "85.0")):
    for ours, theirs in (("rise_meas_", "rise_meas_"), ("rise_gas_", "rise_gas_"), ("share_", "rise_share_")):
        computed[theirs + lab] = B[ours + tag]
    computed[f"rise_share_D08_{lab}"], computed[f"rise_share_D12_{lab}"] = B[f"share_{tag}_low_d"], B[f"share_{tag}_high_d"]
assert_check_values(computed, page=PAGE)
used = np.array([abs(computed[r.name] / r.value - 1) / r.rtol for r in table.itertuples(index=False)])
is_gas = table["name"].str.startswith("gas_").to_numpy()
is_rise = table["name"].str.startswith("rise_").to_numpy()
say("All <<n:d>> check rows are met. The <<a:d>> rows of the gas gap, flux and wall extent come from another finite-volume code on the same equations: they guard the coding and the "
    "numerics. The <<b:d>> rows of the rise come from a third code with another diffusion law (Maxwell-Stefan) and other equilibrium constants; they are the "
    "independent route for the shares, apart from the same diffusivity volumes, laminar profile, uniform flux and digitised points.", n=len(table), a=is_gas.sum(), b=is_rise.sum())

# %% [markdown]
# ## Results
#
# ### The equilibrium line of the paper

# %%
say("The printed feed and pressure with the NIST data give the drawn equilibrium line of Fig. 3D to within <<g:.2f>> points of conversion at <<n:d>> vertices "
    "from 55 to 99.5 %. So the measured gap to equilibrium can be computed on the authors' own basis.", g=B["eq_line_gap"] + 0.005, n=B["eq_line_points"])
say("**Against the thesis.** Below 83 % conversion the gaps computed here differ from the <<n:d>> approach temperatures read by eye from Fig. 6.2 by at most <<a:.1f>> K; "
    "over all <<m:d>> markers read, by at most <<b:.1f>> K. The rise from 340 to 1700 Nml/min at 72.4 % is <<r:.0f>> K on the thesis markers and <<p:.0f>> K here. "
    "The last thermocouple that the thesis marks at each flow in Fig. 6.1 (read by eye, good to about 4 °C) agrees with the exit temperature of Fig. 3D within <<t:.0f>> °C at all three flows, so the plotted temperature is the one behind the full coat.",
    n=sum(e[1] < 83 for e in B["eye"]), m=len(B["eye"]), a=B["eye_used"] + 0.05, b=B["eye_worst"] + 0.05, r=B["eye_rise_72"], p=B["rise_meas_72"], t=B["eye_last_worst"] + 0.5)

# %% [markdown]
# ### The rise of the exit temperature with flow

# %%
curve = B["curves"]
colour = {1700: "C0", 1020: "C3", 340: "C2"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
x_line = np.linspace(0.57, 0.97, 60)
eq_c = np.array([gas.t_eq(v) for v in x_line]) - M.KELVIN
ax[0].plot(100 * x_line, eq_c, "k--", label="equilibrium of the feed")
for f in M.FLOWS:
    d = data["measured"].query(f"flow_Nml_min == {f}")
    ax[0].errorbar(d["X_percent"], d["T_exit_C"], xerr=d["half_bar_X"], yerr=d["half_bar_T"], fmt="o", ms=4, color=colour[f],
                   label=f"measured, {f} Nml/min")
    c = curve[1.0, f]
    k = (x_line >= c.x[0]) & (x_line <= c.x[-1])
    ax[0].plot(100 * x_line[k], eq_c[k] + c.gap(x_line[k]), color=colour[f], label=f"gas diffusion alone, {f}")
ax[0].set(xlabel="methane conversion (%)", ylabel="exit temperature (°C)", title="Fig. 3D and the tube without kinetics")
ax[0].legend(fontsize=7)
xs = np.linspace(B["meas"][1700][0, 0], B["meas"][1700][2, 0], 80)
ax[1].fill_between(100 * xs, B["share"](xs, 1.2), B["share"](xs, 0.8), alpha=0.3, label="diffusivities ±20 %")
ax[1].plot(100 * xs, B["share"](xs), label="diffusivities after Fuller")
ax[1].plot(100 * xs, B["share"](xs, 0.8, True), "k:", label="diffusivities -20 % and all bars closing the rise")
ax[1].axhline(1.0, color="0.5", lw=1)
ax[1].set(xlabel="methane conversion (%)", ylabel="share of the measured rise", ylim=(0, 1.05),
          title="Gas part of the rise from 340 to 1700 Nml/min")
ax[1].legend(fontsize=7)
fig.tight_layout()
plt.show()

# %%
rows = ["| flows, Nml/min | conversion, % | measured rise, K | gas part, K | share | share, D ×0.8 | share, D ×1.2 | share, D ×0.8 and bars |", "|---|---|---|---|---|---|---|---|"]
for hi, lo, x, m, g, s, s8, s12, corner in B["rows"]:
    rows.append(f"| {lo:.0f} to {hi:.0f} | {100 * x:.1f} | {m:.1f} | {g:.1f} | {s:.2f} | {s8:.2f} | {s12:.2f} | {corner:.2f} |")
display(Markdown("\n".join(rows)))
say("The measured gaps are interpolated linearly in conversion between the points of one flow. In the last column the temperature and conversion bars are all taken "
    "in the direction that makes the measured rise smaller. The paper does not say what its bars are; the thesis calls the vertical ones the standard "
    "deviation of the thermocouple (p. 69).")
say("**At 72.4 % conversion** the exit is <<m:.1f>> K hotter at 1700 than at 340 Nml/min. Diffusion in the gas gives <<g:.1f>> K of this in the model, a share of <<s:.2f>> "
    "(<<a:.2f>> to <<b:.2f>> for diffusivities 20 % higher or lower).", m=B["rise_meas_72"], g=B["rise_gas_72"], s=B["share_72"], a=B["share_72_high_d"], b=B["share_72_low_d"])
say("- **From 61 to 76 %** the share lies between <<a:.2f>> and <<b:.2f>> (scanned over the whole range), and it stays below one half in the worst corner (<<c:.2f>>). It is below one third with Fuller's diffusivities; "
    "with diffusivities 20 % lower it is above one third from 72.4 % conversion on.\n"
    "- **Above 80 % the verdict is open.** At 82.2 % the share is <<d:.2f>> and the worst corner <<e:.2f>>; at 85.0 % they are <<f:.2f>> and <<g:.2f>>. "
    "The share passes one third at <<h:.1f>> % conversion, and the worst corner passes one half at <<i:.1f>> %.\n"
    "- **Which diffusivity would change the verdict?** At 72.4 % the share reaches one third at <<j:.2f>> times Fuller's diffusivities and one half at <<k:.2f>> times; at 75.6 % at <<l:.2f>> and <<n:.2f>> times.",
    a=B["share_smallest"], b=B["s1_largest"], c=B["s2_largest"], d=B["share_82"], e=B["corner_82"], f=B["share_85"], g=B["corner_85"],
    h=100 * B["x_third"], i=100 * B["x_corner_half"], j=B["f_third_72"], k=B["f_half_72"], l=B["f_third_76"], n=B["f_half_76"])
say("- **The other steps in flow, 63 to 76 % conversion.** From 340 to 1020 Nml/min the share is <<a:.2f>> to <<b:.2f>> (worst corner <<c:.2f>>). From 1020 to 1700 it is <<d:.2f>> to <<e:.2f>>, but there the "
    "measured rise is small against the bars and the worst corner is <<f:.2f>>: this step alone does not decide.",
    a=B["mid_low_min"], b=B["mid_low_max"], c=B["mid_low_corner"], d=B["high_mid_min"], e=B["high_mid_max"], f=B["high_mid_corner"])

# %% [markdown]
# **The gap at each of the 16 points.** The share of one gap contains the equilibrium temperature and any constant error of the thermocouple; the rise at equal
# conversion does not. The shares of the rise are therefore the result, and this table is the material behind them.

# %%
rows = ["| flow | conversion, % | measured gap, K | bar on T, K | bar on X as K | gas gap, K | D ×0.8 | D ×1.2 |", "|---|---|---|---|---|---|---|---|"]
for f, x, gap, bar, bar_x, g, g8, g12 in B["points"]:
    rows.append(f"| {f} | {100 * x:.1f} | {gap:.1f} | {bar:.1f} | {bar_x:.1f} | {g:.1f} | {g8:.1f} | {g12:.1f} |")
display(Markdown("\n".join(rows)))
say("At 1700 Nml/min and 72.4 % the measured gap is <<a:.1f>> K and the gas gap <<b:.1f>> K.", a=B["gap_meas_72"], b=B["gap_gas_72"])

# %% [markdown]
# ### The rival: all of it is gas diffusion
#
# Could the whole gap be gas diffusion with diffusivities that differ from Fuller's? The rival gets one free factor on all diffusivities, and in a second fit also a
# constant offset of the thermocouple. The score is the root mean square of the misfit over the temperature bars.

# %%
rows = ["| points | fitted factor on D | misfit / bars | rms misfit, K | with bars on X too | with a constant offset: factor, offset (K), misfit / bars | D as is |", "|---|---|---|---|---|---|---|"]
for tag, lab in (("83", "all flows, below 83 %"), ("90", "all flows, below 90 %"), ("two", "340 and 1700 only, below 83 %")):
    r = lambda k: B[f"rival_{tag}{k}"]   # noqa: E731
    rows.append(f"| {lab} ({r('_n')}) | {r('_f'):.2f} | {r('_chi'):.1f} | {r('_rms'):.1f} | {r('_chi_wide'):.1f} | {r('_shift_f'):.2f}, {r('_shift_offset'):+.1f}, {r('_shift_chi'):.1f} | {r('_chi_as_is'):.1f} |")
display(Markdown("\n".join(rows)))
say("Below 83 % conversion the best factor is <<f:.2f>>, far outside the ±20 % band, and the misfit is still <<c:.1f>> times the bars. One factor cannot serve all flows at once: the fitted "
    "model is <<lo:.0f>> K below the measured gap at 1700 Nml/min and 61.1 %, and <<hi:.0f>> K above it at 340 Nml/min and 58.0 %. With an offset the misfit is <<d:.1f>> times the bars. "
    "Without the middle flow the misfit is still <<t:.1f>> times the bars.", t=B["rival_two_chi"],
    f=B["rival_83_f"], c=B["rival_83_chi"], d=B["rival_83_shift_chi"], lo=-B["rival_83_residuals"][0][2], hi=[r for r in B["rival_83_residuals"] if r[0] == 340][0][2])

# %% [markdown]
# ### Can the two parts be added?
#
# The model has an infinitely fast catalyst. If the real catalyst adds a temperature drop of its own, does the gas part stay the same?

# %%
say("A catalyst-side drop of 25 and 50 K (at a methane flux of 0.05 mol/m²/s) was added along the whole coat at 1700 Nml/min, and the heat flux raised to reach 72.4 % again. The total gap goes from "
    "<<a:.1f>> to <<b:.1f>> and <<c:.1f>> K, and the gas part changes by less than <<d:.2f>> K. With the extra resistance spread evenly along the coat, the gas part stays the same.",
    a=B["split_total"][0], b=B["split_total"][1], c=B["split_total"][2], d=B["split_change"] + 0.005)
say("**The resistance behind the full coat.** The catalyst is weak only behind the full coat, so the tube is marched to 43 cm (32 cm of coat) with the extra resistance from the end of the full coat "
    "on, its size fitted at each of the two flows so that the total gap at 72.4 % conversion equals the measured one. A uniform strength in these 4 cm is an assumption. The fitted drop is "
    "<<da:.0f>> K at 1700 and <<db:.0f>> K at 340 Nml/min (at a methane flux of 0.05 mol/m²/s). If the resistance sits in the residual layer behind the coat, less methane reacts there: the gas part "
    "is <<a:.1f>> K at 1700 and <<b:.1f>> K at 340 Nml/min, and the gas part of the rise falls to <<r:.0f>> K, a share of <<s:.2f>>. The measured gap could also have come out smaller than the "
    "calculated one; it did not at any of the 16 points.", da=B["residual_drop_1700"], db=B["residual_drop_340"], a=B["residual_gas_1700"],
    b=B["residual_gas_340"], r=B["residual_rise"], s=B["residual_share"])
assert all(p[2] > p[5] for p in B["points"])

# %% [markdown]
# ### Where does the rest come from?
#
# The cause is not established: the model has no kinetics. The place can be read in part from Fig. 3A.

# %%
say("In the run of Fig. 3A (1700 Nml/min, 85.0 %) the exit temperature of Fig. 3D is within <<a:.1f>> K of the thermocouple at 43 cm and <<b:.0f>> K above the one at 39 cm, the end of the full coat. "
    "The equilibrium temperature drawn from the authors' model (read here as gas on the axis) rises by <<e:.0f>> K over these 4 cm. So about half of the measured gap of <<g:.0f>> K arises behind the full coat. "
    "The thesis (Fig. 6.1, read by eye) shows a jump there of about 50 K at 1020 Nml/min and 76 %, and 7 K at 340 and 58 %. "
    "It calls the reaction there kinetically limited (p. 67). Diffusion inside the coat, which the paper names too, would also be in the rest.",
    a=B["pos_43"] + 0.05, b=B["pos_39"], e=B["eq_rise_4cm"], g=B["gap_meas_85"])
say("At 36 cm, near the end of the full coat, the authors' reading holds up in this run: the gas part is about <<gas:.0f>> of <<gap:.0f>> K, a share of <<s:.2f>> (<<hi:.2f>> to <<lo:.2f>> for diffusivities 20 % higher or lower). "
    "This is a model result for one position in one run. The conversion there is not measured; it follows from the heat balance of the model, with the resistance behind the coat fitted to the exit temperature.",
    gas=B["coat_gas"], gap=B["coat_gap"], s=B["coat_share"], hi=B["coat_share_high_d"], lo=B["coat_share_low_d"])

# %% [markdown]
# ### The other choices of the page

# %%
rows = ["| choice | gas gap at 1700, K | at 340, K | gas part of the rise, K | share |", "|---|---|---|---|---|"]
for name, hi, lo, rise, share_ in B["sens"]:
    rows.append(f"| {name} | {hi:.1f} | {lo:.1f} | {rise:.1f} | {share_:.2f} |")
display(Markdown("\n".join(rows)))
say("All at 72.4 % conversion and with Fuller's diffusivities (12 radial cells). The share stays between <<a:.2f>> and <<b:.2f>>, a band about as wide as that of the diffusivities. The flux profile counts most: "
    "the heat flux at the *end* of the coat sets the gap there. The length of 32 cm adds the residual layer up to 43 cm as if it were full coat. "
    "Each choice in the table was changed alone.", a=B["sens_min"], b=B["sens_max"])
rows = ["| combination at D ×0.8 | gas part of the rise, K | share | share with all bars closing the rise |", "|---|---|---|---|"]
for name, rise, share_, bars in B["combos"]:
    rows.append(f"| {name} | {rise:.1f} | {share_:.2f} | {bars:.2f} |")
display(Markdown("\n".join(rows)))
say("Combined, the choices go further: together they reach one half (<<a:.2f>>, with all bars closing the rise <<b:.2f>>). The verdict \"below one half\" above holds with the other choices as on the page.",
    a=B["combo_three"], b=B["combo_three_bars"])

# %% [markdown]
# ## Validation
#
# ### A drawn line that the model can redraw
#
# Fig. 3A shows the conversion along the tube in the authors' model. The paper does not say whether this is the gas on the axis or the mixed gas. The tube model is fitted to the line in both
# readings, with the heat flux and one factor on the diffusivities free in each.

# %%
say("As **gas on the axis** the line is matched to <<a:.2f>> points rms over <<n:d>> positions; as **mixed gas** the best fit is <<b:.1f>> points off. So the line behaves as the conversion on the axis, and the page's tube has the "
    "shape of the authors' model. The fitted factor on the diffusivities is <<f:.2f>>, with 5 cm of bare heated wall; this is a choice of the page, so no diffusivity is taken from the fit.",
    a=B["line_centre"], b=B["line_cup"], n=B["line_points"], f=B["line_centre_f"])
_d = data["line_a"][data["line_a"]["z_cm"].between(11.5, 39)]
_run = M.March(gas, C0.tube, M.Cases(1700, B["line_centre_q"], f_d=B["line_centre_f"]), nr=12).solve()
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(_d["z_cm"], _d["X_model_percent"], "k.", ms=4, label="Fig. 3A, line of the authors' model")
ax.plot(11 + 100 * _run.z, 100 * _run.x_centre[:, 0], label="this page, gas on the axis (fitted)")
ax.plot(11 + 100 * _run.z, 100 * _run.x_cup[:, 0], "--", label="this page, mixed gas of the same run")
ax.set(xlabel="axial position (cm)", ylabel="methane conversion (%)", xlim=(6, 39.5))
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# ### Grids, balances and a second code

# %%
say("**Second code.** At the five points of 1700 and 1020 Nml/min below 83 %, extrapolated in both grids, the gas gap agrees with the finite-volume code of the check table to within <<a:.1e>> (relative; threshold 2e-2).", a=1.05 * B["route_gap"])
print("gas gap at 1700 Nml/min, 72.4 %, K")
print("  steps along the tube 66, 132, 264 (20 cells):", ", ".join(f"{v:.4f}" for v in B["ladder_z"]))
print("  radial cells 10, 20, 40 (66 steps):          ", ", ".join(f"{v:.4f}" for v in B["ladder_r"]))
say("**Orders** (self-convergence, three successive grids). Along the tube the order is <<z:.2f>>, inside the window 0.7 to 1.2 set for backward Euler. In the radius the order on 10, 20 and 40 cells is <<r:.2f>>: "
    "**the window 1.7 to 2.4 set for it is missed.** The whole ladder of 10, 20 and 40 cells spans only <<s:.1e>> of the gap, and the 20 by 66 grid of the results is "
    "<<g:.2f>> % from the limit along the tube, so no share depends on this. The limit itself is compared with the second code above.",
    z=B["order_z"], r=B["order_r"], s=B["radial_spread"], g=100 * B["grid_error"])
say("**Why the radial order is low.** On the same radial operators, fully developed laminar flow with a uniform wall flux has the exact wall-minus-mixed value 11/24. The discrete value has the error "
    "h²/24 − 3h³/8 + h⁴/6 + h⁶/12 (h the cell width over the radius; largest difference to the computed errors <<e:.0e>>, threshold 1e-9). The second- and third-order errors nearly cancel at about <<n:d>> cells, "
    "so the coarse end of the ladder is not yet in the second-order range. The observed order against the exact value is <<a:.2f>> from 40 to 80 cells, <<b:.2f>> from 80 to 160 and <<c:.2f>> from 160 to 320.",
    e=B["lin_expansion_gap"], n=B["lin_cells"], a=B["lin_order_80"], b=B["lin_order_160"], c=B["lin_order_320"])
say("**Balances** (identities: they hold by construction of the scheme and test only the coding). Carbon and enthalpy over the whole tube close to better than 1e-10 (here <<c:.0e>> and <<h:.0e>>).", c=B["carbon"], h=B["heat"])

# %% [markdown]
# ### The film estimate
#
# For fully developed laminar flow with a uniform wall flux the Sherwood number is 48/11 = 4.364, the value that the thesis uses in its time scales (p. 48). A film of thickness $2a/\mathrm{Sh}$ with
# Maxwell-Stefan diffusion and equilibrium at the wall gives the gas gap with a calculator.

# %%
print("film over tube model, minus 1:")
for f in M.FLOWS:
    print(f"  {f:5d} Nml/min: " + ", ".join(f"{100 * x:.1f} %: {100 * e:+.1f} %" for g, x, e in B["film_scan"] if g == f))
say("From 61 to 76 % conversion the film is at most <<a:.0f>> % too high at the scanned points. At 1700 Nml/min and 85.0 % it is <<b:.0f>> % too high: the methane flux falls along the tube, and the film keeps it uniform. For the rise from 340 to 1700 Nml/min "
    "it is <<c:.0f>> % too high at 72.4 % and <<d:.0f>> % at 85.0 %.", a=np.ceil(100 * B["film_scan_worst"]), b=100 * B["film_error_85"], c=100 * B["film_rise_72"], d=100 * B["film_rise_85"])
say("The film leaves out the bare heated length. With <<l:.0f>> cm of bare wall on this tube, not 5 cm, it is <<a:.0f>> % too high at 1700 Nml/min and 72.4 %. On a tube of 10 mm outer diameter (60 cm coat, 10 cm bare, "
    "feed 24/72/4 CH₄/H₂O/H₂, 6000 Nml/min, 5 bar) at 55 % conversion it is <<b:.0f>> % too low.", l=10, a=100 * B["film_bare10"], b=100 * B["film_low_5bar"])

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. The break table injects one defect or one competing reading at a time and shows which claims fail. All limits were set with
# the planning values known.

# %%
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("eq_line_gap", "bound", dict(max=0.4, basis=CH, note="points of conversion, 25 vertices of the drawn line")),
    ("s1_largest", "bound", dict(max=1 / 3, basis=CH, note="largest share of the rise 340 to 1700, 61 to 76 %")),
    ("s2_largest", "bound", dict(max=1 / 2, basis=CH, note="the same with D x0.8 and all bars closing the rise")),
    ("rival_83_chi", "bound", dict(min=2.0, basis=CH, note="misfit over bars, D refitted, 7 points")),
    ("rival_83_shift_chi", "bound", dict(min=2.0, basis=CH, note="the same with a constant offset")),
    ("rival_83_chi_wide", "bound", dict(min=2.0, basis=CH, note="the same with the bars on X added")),
    ("rival_90_chi", "bound", dict(min=2.0, basis=CH, note="10 points below 90 %")),
    ("rival_two_chi", "bound", dict(min=2.0, basis=CH, note="without the middle flow, 4 points")),
    ("lin_expansion_gap", "bound", dict(max=1e-9, basis="theory", note="discrete wall-minus-mean error against its expansion")),
    ("split_change", "bound", dict(max=0.5, basis=CH, note="K, change of the gas part with a 50 K catalyst-side drop")),
    ("pos_43", "bound", dict(max=3.0, basis=CH, note="K, Fig. 3D against Fig. 3A at 43 cm")),
    ("pos_39", "bound", dict(min=50.0, basis=CH, note="K, Fig. 3D minus Fig. 3A at 39 cm")),
    ("line_centre", "bound", dict(max=0.5, basis=CH, note="points rms, axis reading, q and D fitted")),
    ("line_cup", "bound", dict(min=2.0, basis=CH, note="points rms, mixed-gas reading, q and D fitted")),
    ("route_gap", "bound", dict(max=0.02, basis=CH, note="gas gap against the check table's code, 5 points")),
    ("order_z", "bound", dict(min=0.7, max=1.2, basis="theory", note="self-convergence, 66-132-264 steps")),
    ("film_worst", "bound", dict(max=0.12, basis=CH, note="film against tube at four points, 61 to 76 %")),
    ("carbon", "bound", dict(max=1e-10, basis="identity", structural=True, note="conservative scheme")),
    ("heat", "bound", dict(max=1e-10, basis="identity", structural=True, note="conservative scheme")),
]
VALUES = """rise_meas_72 rise_gas_72 share_61 share_63 share_72 share_72_low_d share_72_high_d share_76 share_82 share_85
corner_82 corner_85 share_smallest gap_meas_72 gap_gas_72 x_third x_corner_half f_third_72 f_half_72 f_third_76 f_half_76
mid_low_min mid_low_max mid_low_corner high_mid_min high_mid_max high_mid_corner rival_83_f rival_83_rms rival_83_shift_f rival_83_shift_offset
rival_90_f rival_two_f eye_used eye_worst eye_rise_72 eye_last_worst line_centre_f
order_r radial_spread grid_error film_scan_worst film_error_85 film_rise_72 film_rise_85 sens_min sens_max
residual_gas_1700 residual_gas_340 residual_rise residual_share eq_rise_4cm coat_gap coat_gas coat_share coat_share_low_d coat_share_high_d gap_meas_85 combo_tilt combo_tilt_bars
combo_three combo_three_bars film_bare10 film_low_5bar lin_cells lin_order_80 lin_order_160 lin_order_320""".split()
LOOSE = {"order_r": 0.02, "radial_spread": 0.01, "grid_error": 0.01}
SPEC += [(n, "value", dict(rtol=LOOSE.get(n, 1e-3))) for n in VALUES]
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, float(B[name]), **opt)
claims.exact("order_r_in_window", int(1.7 <= B["order_r"] <= 2.4), note="radial order on 10-20-40 cells in the window 1.7 to 2.4: a miss is recorded as 0")

# the numbers of the opening
claims.says("73", "rise_meas_72")
claims.says("19", "rise_gas_72")
claims.says("21 %", "share_72_high_d")
claims.says("34 %", "share_72_low_d")
claims.says("12", "residual_rise")
claims.says("71", "pos_39")
claims.says("24", "eq_rise_4cm")
claims.says("25", "coat_gas")
claims.says("41", "coat_gap")
claims.says("101", "gap_meas_85")

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("pressure without the 50 mbar", replace(C0, pressure=M.ATM), (S.equilibrium, S.by_eye)),
    ("all diffusivities x0.4", replace(C0, f_d=0.4), (lambda c: S.shares(c, table=False),)),
    ("exit temperatures 5 K high at 1700 and 2.5 K at 1020 Nml/min", replace(C0, top=5.0), (S.shares, S.rival, S.by_eye, S.sensitivity, S.position)),
    ("chosen: the extra resistance over the whole coat (sensitivity)", replace(C0, drop_from=-np.inf), (S.residual,)),
    ("no extra resistance behind the coat: a coat at equilibrium up to 43 cm", replace(C0, coat_drop=False), (S.coat,)),
    ("thesis markers taken 3 % too high", replace(C0, eye_factor=1.03), (S.by_eye,)),
    ("rival: measured gaps replaced by gas gaps at D x0.4", replace(C0, rival_data="gas"), (S.rival,)),
    ("split compared at equal heat flux", replace(C0, equal_flux=True), (S.split,)),
    ("thermocouple list shifted by one", replace(C0, shift=1), (S.position,)),
    ("the two readings of the line exchanged", replace(C0, swap_readings=True), (S.line_a,)),
    ("flat velocity profile in the pymrm route only", replace(C0, plug=True), (S.route, S.radial, S.linear)),
    ("wall temperature read from the last cell", replace(C0, last_cell=True), (S.orders,)),
    ("the two grid ladders exchanged", replace(C0, swap_ladders=True), (S.orders,)),
    ("finest level of the z ladder run with 198 steps, not 264", replace(C0, z_run=(66, 132, 198)), (S.orders,)),
    ("Sherwood number 3.66 (uniform wall value)", replace(C0, sherwood=3.66), (S.film, S.film_limits, S.sensitivity)),
]
claims.define_rows([r[0] for r in ROWS])
_known = {n for n, _, _ in SPEC}
BREAK = []
for label, cfg, studies in ROWS:
    for study in studies:
        for name, x in study(cfg).items():
            if name in _known:
                BREAK.append((label, name, float(x), claims.breaks(label, name, float(x))))
            if name == "order_r":
                claims.breaks(label, "order_r_in_window", int(1.7 <= x <= 2.4))

# %%
print(f"{'injected defect or competing reading':<62} {'failed':>6}  examples (claim: value with the defect)")
for label, _, _ in ROWS:
    hit = [(n, x) for r, n, x, caught in BREAK if r == label and caught]
    print(f"{label:<62} {len(hit):6d}  " + "; ".join(f"{n}: {x:.4g}" for n, x in hit[:3]))
say("With a flat velocity profile the same radial ladder has order <<p:.2f>>, inside the window, so the miss comes with the laminar profile.",
    p=next(x for r, n, x, _ in BREAK if r.startswith("flat") and n == "order_r"))
print(f"run time (here {time.time() - T_START:.0f} s, of which {T_BASE:.0f} s before the break table)")

# %% [markdown]
# **What the page does not claim.** Which cause on the catalyst side makes the rest. That the authors' model lacks something, or anything about fig. S10 and their kinetics.
# Shares above 80 % conversion as a verdict. That Fig. 3A fixes the diffusivities. Anything about the benefit of electric heating, carbon formation or scale-up.

# %% [markdown]
# ## What pymrm adds
#
# From 61 to 76 % conversion, in this tube with 5 cm of bare heated wall, the film estimate gives nearly the same answer without pymrm. What pymrm adds is the tube itself: developing profiles, a
# wall flux that falls along the coat, and the gas on the axis, without which the conversion line of Fig. 3A cannot be read. It supplies the radial operators, the block layout of cells, wall
# and wall extents, the Newton solver that handles the algebraic equilibrium at the wall, and the checks of orders and roots. The authors' model includes the coat, its kinetics and the electric
# heating; this one leaves them out on purpose.

# %% [markdown]
# ## Reuse

# %%
say("- **Before you read a rise of the exit temperature with flow as gas diffusion, compute the gas part.** In this tube, with 5 cm of bare heated wall, `film_gap(gas, tube, flow, x)` is within "
    "<<w:.0f>> % from 61 to 76 % conversion, the range scanned; at lower conversion it becomes too low. It leaves out the bare length: with 10 cm it is <<a:.0f>> % too high. It can also be too low: on the 10 mm tube at 5 bar above it is <<b:.0f>> % too low. "
    "For another tube run the model; in this tube at 85 % the film is <<c:.0f>> % too high.\n"
    "- **A coat that ends before the thermocouple.** The film and the tube model give the gas part for a coat that is active up to where the temperature is read. If the catalyst ends or thins out "
    "before it, the gas part there is smaller, and the comparison should be made with a wall temperature measured on the full coat.",
    w=np.ceil(100 * B["film_scan_worst"]), a=100 * B["film_bare10"], b=100 * B["film_low_5bar"], c=100 * B["film_error_85"])

# %% [markdown]
# - **Another tube or flow:** `curves, _ = gap_curves(gas, tube, [(dict(flow=...), (0.45, 0.55, 0.65))])`, then `curves[0].gap(0.55)` is the gas gap in K, with
#   `tube = Tube(d_outer=..., l_coat=...)`. Give at least two conversions, on both sides of the one you want. Pressure and feed are set in
#   `M.Gas(shomate, volumes, pressure=..., feed=...)`. The march rounds the coat and bare lengths to whole axial steps without an error, so choose a step that divides them.
#   The page runs it for this tube from 340 to 1700 Nml/min and for the 10 mm tube above.
# - **Compare at equal conversion.** At equal heat flux the gas part and the catalyst part do not add up (break table).
# - **Give the diffusivities a band** and look at which end of it changes your conclusion; the share here is nearly inversely proportional to them.
# - **Related pages:** `D3.1` (a packed reformer tube limited by its heat supply), `I1.3` (one- and two-dimensional models of a monolith channel), `B1.1` (diffusion and reaction in a pellet), `A4.5` (the diffusivity
#   correlation), `D3.8` (reforming equilibrium at a reactor outlet), `J3.27` (reforming at equilibrium or with kinetics in a fuel cell anode).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

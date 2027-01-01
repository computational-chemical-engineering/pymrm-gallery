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
# title: "CO2 to hydrocarbons on iron (Riedel et al., 2001): how to read the printed rate constants"
# description: "Widely used rate laws for turning CO2 and hydrogen into hydrocarbons on an iron catalyst: one change of the printed constants that returns the paper's own curves at 300 °C, and by how much the same change overshoots at 330 and 360 °C."
# categories: [sec:C, struct:S2, struct:S3, tier:T2, data:tier4]
# date: 2026-12-30
# ---
#
# # CO2 to hydrocarbons on iron (Riedel et al., 2001): how to read the printed rate constants
#
# **Catalog ID:** `C2.29` · **Structures:** `S2`, `S3` · **Tier:** T2
#
# **The rate constants that Riedel and co-workers (2001) printed for making hydrocarbons from CO2 and hydrogen on a potassium-promoted
# iron catalyst do not, as printed, return the conversion curves of the same paper. At 300 °C they do, in the paper's own balances (its
# Eqs. 12 to 14), once they are read in micromol instead of mol and the two constants that form hydrocarbons are multiplied by 3: the
# longest plug-flow bed (21.4 g s/cm³) then converts 49 % of the CO2, close to the paper's own curve, against 39 % with the micromol
# alone. Do not use the factor 3 at 330 or 360 °C: there the longest bed would convert 9 and 15 points more than was measured, against 3
# points at 300 °C. Constants credited to the first author's dissertation, reprinted in a later thesis, are close to the changed ones at
# all three temperatures and overshoot in the same way. The cause of the difference is not established.**

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.5"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.29-riedel-co2-hydrogenation-iron-constants"  # equals the page directory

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
import contextlib
import io
import time
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from scipy.interpolate import PchipInterpolator

from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()

# One name, colour and line per reading, the same in every table and figure
READINGS = {"micromol only": M.MICROMOL, "micromol with the factor 3": M.FACTOR3,
            "dissertation constants": M.DISSERTATION}
STYLE = {"micromol only": dict(color="#D55E00", ls="--"),
         "micromol with the factor 3": dict(color="#0072B2", ls="-"),
         "dissertation constants": dict(color="#009E73", ls=":", lw=2.4)}


class Text(Markdown):
    """Markdown whose plain-text form is its source, so that runs can be compared as text."""

    def __repr__(self):
        return self.data


def table(rows, columns, digits=2):
    """Show a list of rows as a table."""
    cells = [[f"{x:.{digits}f}" if isinstance(x, float) else str(x) for x in r] for r in rows]
    lines = [columns, ["---"] + ["---:"] * (len(columns) - 1), *cells]
    display(Text("\n".join("| " + " | ".join(r) + " |" for r in lines)))

# %% [markdown]
# ## Background
#
# Hydrogen can turn CO2 into liquid fuel in one reactor with an iron catalyst. Two reactions follow each other. In the
# *reverse water gas shift* (the paper says CO2 shift) CO2 and H2 give CO and water. In the *Fischer-Tropsch reaction* CO and
# more H2 give hydrocarbon chains and water. A designer needs rate laws for both, and those of Riedel, Schaub, Jun and Lee
# (2001) are, in the words of Brübach, Hodonj and Pfeifer (2022, p. 1651), "widely used in the literature".
#
# The paper measured 14, 9 and 7 runs at 300, 330 and 360 °C at 1 MPa in a small packed tube, with a feed of about three H2 per
# CO2, and reports in its own terms:
#
# - the CO yield rises and then falls with residence time, "the typical behavior of an intermediate product in a consecutive
#   reaction" (p. 1359), so hydrocarbons form by way of CO;
# - a third reaction, hydrocarbons directly from CO2, "plays only a very minor role" (p. 1361);
# - calculated and measured conversions differ by "less than ±10%", "Except for the lowest residence time applied", and the
#   selectivities agree "within an error range of ±15%" (p. 1361); the abstract and the conclusions give one limit for all of them,
#   "less than 15%" (pp. 1355, 1362);
# - "The resulting kinetics should be regarded as a formal description for the catalytic system investigated in this study."
#   (p. 1362)
#
# This page asks with which change the printed constants return the curves of the paper, and how far the constants then carry.

# %% [markdown]
# ## The published model
#
# The rate laws (Table 2, p. 1356) have the partial pressures $p$ in MPa. Water, CO2 and CO in the denominators slow all three
# reactions:
#
# $$r_\mathrm{shift} = k_\mathrm{shift}\frac{p_{CO_2}p_{H_2} - p_{CO}p_{H_2O}/K_{eq}}{p_{CO} + a\,p_{H_2O} + b\,p_{CO_2}},\qquad
# r_\mathrm{FT} = k_\mathrm{FT}\frac{p_{CO}p_{H_2}}{p_{CO} + a\,p_{H_2O} + b\,p_{CO_2}},\qquad
# r_\mathrm{direct} = k_\mathrm{direct}\frac{p_{CO_2}p_{H_2}}{p_{CO} + a\,p_{H_2O} + b\,p_{CO_2}}$$
#
# Each reaction has its own $a$ and $b$. The constants follow $k = k_0\exp(-E_A/RT)$ (Eq. 15) and
# $\log_{10}(1/K_{eq}) = 2073/T - 2.029$ (Eq. 5). The gas moves in plug flow through a bed at one temperature, and the balances
# printed for CO2, CO and hydrocarbon (Eqs. 12 to 14, p. 1360) are, with $\rho$ the catalyst mass per volume of bed,
#
# $$\frac{dF_{CO_2}}{dx} = -(r_\mathrm{shift} + r_\mathrm{direct})\rho,\qquad \frac{dF_{CO}}{dx} = (r_\mathrm{shift} - r_\mathrm{FT})\rho,\qquad
# \frac{dF_{C_3H_8}}{dx} = \tfrac13 (r_\mathrm{FT} + r_\mathrm{direct})\rho .$$
#
# The paper compares beds by the *modified residence time* $\tau$ (Eq. 7), the catalyst mass over the gas volume fed per second,
# with the volume at 0 °C and 0.1 MPa; its unit is g s/cm³. With it, $\rho$ and the tube drop out. *Yields* and *selectivities*
# are in per cent of carbon (C %): the share of the carbon fed as CO2, or of the carbon converted, that is found in a product.
#
# **Three readings of the constants** run through the page:
#
# | name on this page | the constants |
# |---|---|
# | micromol only | Table 4 of the paper with µmol where it prints mol; Eqs. 12 to 14 as printed |
# | micromol with the factor 3 | the same, with $k_\mathrm{FT}$ and $k_\mathrm{direct}$ times 3 |
# | dissertation constants | Table K.18 in the thesis of Iglesias González (2015, p. 252), headed "(Riedel 2002)", the dissertation of the first author |
#
# Where could a factor 3 come from? Eq. 9 (p. 1358) defines a rate per formula unit of the reaction, so its value depends on how the
# reaction is written. Written per carbon atom, as in Eqs. 2 and 3 (pp. 1355 and 1356), Eqs. 8 and 9 give Eqs. 12 to 14 as printed, the
# 1/3 for C3H8 included, and the paper is consistent. Fig. 5 (p. 1359) writes the reactions per molecule C$_n$H$_{2n}$. For the three
# carbon atoms of propane, the paper's model product, a rate counted that way would use three carbon atoms, and both constants that
# form hydrocarbons would have to be multiplied by 3. The paper does not say that its constants were counted that way. Its calculations
# were made with the plug-flow model RPLUG of ASPEN PLUS (p. 1358); how the reactions were entered there is not printed.

# %%
a4, b4 = M.TABLE4["a"], M.TABLE4["b"]
table([[n, f"{M.TABLE4['k0'][j]:.3g}", M.TABLE4["E"][j] / 1e3, a4[j], b4[j], M.PRINTED.k(M.T300)[j]] for j, n in
       enumerate(("CO2 shift", "Fischer-Tropsch", "direct"))],
      ["Table 4 (p. 1361)", "k0, printed mol/(s g MPa)", "E_A, kJ/mol", "a (H2O)", "b (CO2)", "k at 300 °C"], 3)
table([[n] + [M.TABLE_K18["k"][t][j] * 1e9 for t in (300, 330, 360)] + [M.TABLE_K18["a"][j], M.TABLE_K18["b"][j]]
       for j, n in enumerate(("CO2 shift", "Fischer-Tropsch", "direct"))],
      ["Table K.18 (thesis, p. 252)", "k 300 °C, 1e-9 mol/(s kg Pa)", "330 °C", "360 °C", "a (H2O)", "b (CO2)"], 2)

# %% [markdown]
# ## Parameters and assumptions
#
# **From the paper.** Feed H2/CO2/Ar = 71.76/24.1/4.14 mol %, 1 MPa, residence times 0.042 to 21.4 g s/cm³ (p. 1357), Tables 2
# and 4, Eq. 5. The $a$ and $b$ estimated at 300 °C serve at all temperatures (p. 1360).
#
# **CHOSEN on this page.**
#
# - The paper prints no balance for H2 and H2O. The page takes the coefficients of its Eqs. 1 to 3 and Fig. 5: 2 H2 per carbon
#   atom in Fischer-Tropsch and 3 in the direct reaction. The product is then C3H6, the C$_n$H$_{2n}$ of Fig. 5 with $n = 3$;
#   the paper counts it as propane, C3H8, which needs 7/3 H2 per carbon atom. That variant is printed too.
# - Ideal gas, no pressure drop, one temperature.
# - The value 19.7e-9 for the direct reaction at 330 °C in Table K.18 is read as 1.97e-9, because it is 12 times its neighbour at
#   300 °C and 8 times that at 360 °C. The effect is printed under R4.
# - A reading "gives the curves" when its root mean square distance to each of six drawn curves is below 2.5 percentage points. The
#   limit was set after the first runs on these curves were known, as were the other limits on this page. How far the
#   paper's own curves differ among themselves is printed under R2.
#
# **Not printed in the paper:** the residence time of each run (300 °C can be read from Fig. 3; at 330 and 360 °C only the range of
# Fig. 6 and the longest bed are known), the measured values as numbers except a few, confidence intervals, the balances of H2 and
# H2O, the bed length of each run, the porosity, the bulk density of the diluted bed (the catalyst alone has 1.15 g/cm³, p. 1357) and the
# inlet flows after the fit (p. 1358, R4).

# %% [markdown]
# ## The data
#
# **All curves and points of the paper are DIGITISED** (tier 4) from Figs. 2, 3, 4 and 7, with reading errors of 0.2 to 0.5
# percentage points and 0.05 g s/cm³ (sidecars). In Figs. 3 and 4 the curves are the paper's calculations and the points its
# measurements. Fig. 7 plots calculated against measured conversion at three temperatures. One of the 9 points at 330 °C lies under
# another symbol and is missing. Fig. 6 (chain lengths) is outside this model, and 400 °C was left out of the fit by the paper itself.
#
# The curves of the paper come in six series at 300 °C. What the scores leave out is printed under the first table below.
#
# The check values come from a separate script with its own transcription of the equations, not from this page's code.

# %%
FIG = {f"fig{i}": load_data(f"riedel2001-fig{i}.csv", page=PAGE) for i in (2, 3, 4, 7)}
for f in [f"riedel2001-fig{i}.csv" for i in (2, 3, 4, 7)] + ["check_values.csv"]:
    print(cite_data(load_meta(f, page=PAGE)))
_first = FIG["fig3"].index[(FIG["fig3"].kind == "measured") & (FIG["fig3"].quantity == "X_CO2")][0]
FIG["fig3"].loc[_first, ["tau_g_s_per_cm3", "percent"]] = [0.042, 3.35]     # printed (pp. 1357, 1359); hidden in a cluster of symbols
CURVES = M.drawn_curves(FIG)
print("points per drawn curve at 300 °C:", {k: len(v[0]) for k, v in CURVES.items()})
MEASURED = {t: float(FIG["fig2"].query("series == 'measured' and abs(T_C - @t) < 2").X_CO2_percent.iloc[0])
            for t in (300, 330, 360)}
_last = FIG["fig7"].groupby("T_C").tail(1).set_index("T_C")       # the run with the highest conversion
MEASURED7 = _last.X_measured_percent.to_dict()
DRAWN = _last.X_calculated_percent.to_dict()
table([[t, MEASURED[t], MEASURED7[t], DRAWN[t]] for t in (300, 330, 360)],
      ["longest bed, °C", "measured, Fig. 2", "measured, Fig. 7", "calculated by the paper, Fig. 7"], 1)


def within(percent=10.0):
    """Runs of Fig. 7 whose calculated conversion is within the given per cent of the measured one,
    without the lowest residence time at each temperature: count, total and margin (points of per cent)."""
    d = [100 * (g.X_calculated_percent / g.X_measured_percent - 1).abs().iloc[1:] for _, g in FIG["fig7"].groupby("T_C")]
    d = np.concatenate(d)
    return int((d < percent).sum()), len(d), float(np.abs(d / percent - 1).min())


_a = FIG["fig3"].query("kind == 'measured' and quantity == 'X_CO2'").percent.iloc[6]
print(f"the run near 1.04 g s/cm3 is drawn at {_a:.1f} % in Fig. 3, {FIG['fig4'].query("kind == 'measured' and quantity == 'S_HC'").X_CO2_percent.iloc[6]:.1f} % in Fig. 4 "
      f"and {FIG['fig7'].query('T_C == 300').X_measured_percent.iloc[6]:.1f} % in Fig. 7")
print("Fig. 7, calculated within 10 % of measured, lowest residence time left out as in the paper's statement: "
      f"{within()[0]} of {within()[1]} points; the largest deviation is "
      f"{max(100 * float((g.X_calculated_percent / g.X_measured_percent - 1).abs().iloc[1:].max()) for _, g in FIG['fig7'].groupby('T_C')):.0f} %; "
      f"{within(15.0)[0]} of {within(15.0)[1]} are within the 15 % that the abstract states")

ERR = {300: 0.15, 330: 0.5, 360: 0.5}        # reading error of Fig. 7, points (sidecar)


def beyond(percent=10.0, err=ERR):
    """Runs of Fig. 7 (lowest residence time left out) beyond the given per cent of the measured conversion: temperature,
    deviation, and deviation when both values are moved towards each other by the reading error."""
    out = []
    for T, g in FIG["fig7"].groupby("T_C"):
        c, m = g.X_calculated_percent.to_numpy()[1:], g.X_measured_percent.to_numpy()[1:]
        sg = np.sign(c - m)
        d = 100 * np.abs(c / m - 1)
        d2 = 100 * np.maximum(sg * ((c - sg * err[T]) / (m + sg * err[T]) - 1), 0)
        out += [(int(T), float(a), float(b)) for a, b in zip(d, d2) if a >= percent]
    return out


BEY = beyond()
BEY_LEAST = min(r[2] for r in BEY)
_only = sum(r[2] < 10.0 for r in BEY)
_mc, _sc = FIG["fig3"].query("kind == 'model curve'"), FIG["fig4"].query("kind == 'model curve'")
display(Text(
    f"**Not scored:** the {len(FIG['fig7'].query('T_C == 300')) - len(CURVES['Fig. 7 X'][0])} points of Fig. 7 between 0.1 and 0.6 g s/cm³, where the reading error of the time alone "
    "moves the conversion by more than a point, and the steep first parts of the drawn curves, which were not digitised: conversion below "
    f"{_mc[_mc.quantity == 'X_CO2'].tau_g_s_per_cm3.min():g} g s/cm³ and yields below {_mc[_mc.quantity != 'X_CO2'].tau_g_s_per_cm3.min():g} g s/cm³ in Fig. 3, "
    f"selectivities below {_sc.X_CO2_percent.min():g} % conversion in Fig. 4.\n\n"
    f"Of the {len(BEY)} points beyond 10 %, {_only} {'lies' if _only == 1 else 'lie'} there only within the reading error. Move the calculated and the measured value towards each "
    "other by it, and the deviations change as follows: " + "; ".join(f"{a:.1f} to {b:.1f} % at {T} °C" for T, a, b in BEY) + "."))

# %% [markdown]
# ## PyMRM implementation
#
# The plug-flow bed is an initial value problem. `plug_flow` marches six component flows with SciPy's LSODA; pymrm has no part in
# it. With the conversion instead of $\tau$ as the variable (`along_conversion`), the time, the molar volume and any factor common to
# the three constants drop out, so **selectivity against conversion tests the ratios of the constants only**.
#
# pymrm carries the bed with axial dispersion in R6 (`DispersedBed`), a boundary value problem:
#
# - the unknowns are six component flows per cell, shape `(n, 6)`, because the total flow falls along the bed;
# - `construct_convflux_upwind` moves the flows, `construct_grad` acts on the mole fractions, `construct_div` (`nu=0`, Cartesian)
#   balances both; the constant operators are assembled once;
# - at the inlet convection and dispersion together equal the feed (Danckwerts), at the outlet the dispersive flux is zero;
# - `NumJac((n, 6))` gives the Jacobian of the reaction terms and `newton` solves.
#
# Before any result, every row of the check table must agree within its tolerance.

# %%
REFIT = M.refit_unit_and_factor(CURVES)
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(CURVES, REFIT), page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")

# %% [markdown]
# ## Results
#
# ### R1. The unit, without a reactor model

# %%
B = {}                                      # every named result of the page
B["beyond_10_least_moved"] = BEY_LEAST
B.update(M.study_unit())
u = M.unit_check()
display(Text(
    f"At the shortest residence time, 0.042 g s/cm³, each gram of catalyst is fed {u['fed']:.3g} mol of CO2 per second. The printed "
    f"constant of the shift gives a rate of {u['inlet']:.3g} mol/(s g) at the inlet composition, **about {round(u['ratio'], -3):,.0f} times the CO2 "
    f"that arrives**. The mean rate that was measured (3.35 % conversion, p. 1359) is {u['measured'] / u['inlet']:.2g} times the printed one. "
    f"With the unit as printed the model converts {B['X_printed_unit_short']:.0f} % of the CO2 in this shortest bed. The unit mol/(s·g·MPa) stands in "
    "Table 4, twice in the text of p. 1361 and twice in the Nomenclature (p. 1362). It also heads Table 3 (p. 1357), over constants of other authors "
    f"({min(M.TABLE3_KFT):g} to {max(M.TABLE3_KFT):g}), which this page did not check."))

# %% [markdown]
# ### R2. Which reading gives the paper's curves at 300 °C?
#
# The figure redraws Fig. 3 of the paper: circles are its measurements, black dots its calculated curves (both DIGITISED), and the
# lines are this page's three readings. The CO points are the selectivities of Fig. 4 times the conversion, because Fig. 3 hides some of them.

# %%
tau = np.concatenate([[0.0], np.geomspace(0.01, 22, 200)])
LINES = {n: np.vstack([[0, 0, 0], M.plug_flow(r, tau[1:])]) for n, r in READINGS.items()}
fig, axs = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True)
f3, f4 = FIG["fig3"], FIG["fig4"]
panels = ((0, "X_CO2", "conversion of CO2, %"), (1, "Y_CO", "yield of CO, C %"), (2, "Y_HC", "yield of hydrocarbons, C %"))
for ax, (col, q, label) in zip(axs, panels):
    if q == "Y_CO":              # the CO points of Fig. 3 are half hidden: selectivity of Fig. 4 times conversion
        s = f4[(f4.kind == "measured") & (f4.quantity == "S_CO")]
        run = f3[(f3.kind == "measured") & (f3.quantity == "X_CO2")]
        t = [run.tau_g_s_per_cm3.to_numpy()[int(np.abs(run.percent - x).argsort().iloc[0])] for x in s.X_CO2_percent]
        ax.plot(t, s.X_CO2_percent * s.selectivity_C_percent / 100, "o", mfc="none", color="0.45", label="measured (paper)")
    else:
        s = f3[(f3.kind == "measured") & (f3.quantity == q)]
        ax.plot(s.tau_g_s_per_cm3, s.percent, "o", mfc="none", color="0.45", label="measured (paper)")
    for n, y in LINES.items():
        ax.plot(tau, y[:, col], label=n, **STYLE[n])
    s = f3[(f3.kind == "model curve") & (f3.quantity == q)]
    ax.plot(s.tau_g_s_per_cm3, s.percent, ".", color="black", ms=7, label="calculated by the paper")
    ax.set(xlabel="modified residence time, g s/cm³", ylabel=label, xlim=(-0.4, 22.5))
    ax.set_ylim(bottom=0)
axs[0].legend(loc="lower right", fontsize=8)
fig.suptitle("300 °C: the paper's calculated curves follow the readings with the factor 3, not the micromol alone")
plt.show()

# %%
VARIANTS = {**READINGS,
            "factor 3 on the Fischer-Tropsch constant only": M.FT_ONLY,
            "a and b of Fischer-Tropsch divided by 3 instead": M.AB_THIRD,
            "factor 3, propane (7/3 H2 per C)": replace(M.FACTOR3, h2_per_c=7 / 3),
            "factor 3, constant molar flow": replace(M.FACTOR3, constant_flow=True),
            "factor 3, feed 25/75 without Ar": replace(M.FACTOR3, feed=(0.25, 0.0, 0.0, 0.75, 0.0, 0.0)),
            "factor 3, gas volume at 25 °C and 1 atm": replace(M.FACTOR3, T_volume=298.15, p_volume=0.101325)}
SCORES = {n: M.score(r, CURVES) for n, r in VARIANTS.items()}
table([[n] + [SCORES[n][c] for c in M.CURVES] + [SCORES[n]["all"], M.plug_flow(r, M.TAU_LONG)[0, 0]]
       for n, r in VARIANTS.items()],
      ["rms distance to the drawn curves, points", *M.CURVES, "all six", "X at 21.4 g s/cm³, %"])
for tag, n in (("micromol", "micromol only"), ("factor3", "micromol with the factor 3"), ("dissertation", "dissertation constants")):
    B.update(M.study_reading(READINGS[n], CURVES, tag))
    B.update(M.study_longest(READINGS[n], tag))
B.update(M.study_single(M.MICROMOL, CURVES))
B.update(M.study_free(CURVES))
B.update(M.study_bed())
B.update(M.study_inlet_refit(CURVES))
_node = f3[f3["kind"] == "model curve"]
NODES = {t: tuple(float(_node[(_node.quantity == q) & (_node.tau_g_s_per_cm3 == t)].percent.iloc[0]) for q in ("X_CO2", "Y_HC")) for t in (5, 20)}
B.update(M.study_inlet_pairs(NODES))
display(Text(
    "**Could other inlet flows replace the factor?** The paper's fit varied them (R4). Two families were refitted to the six curves without the factor. "
    f"The ratio H2/CO2 alone ({B['inlet_ratio']:.2f}, against {M.NOMINAL_RATIO:.2f} printed) leaves {B['inlet_ratio_all']:.1f} points over all six curves. "
    f"The ratio with the residence time scale ({B['inlet_flow_ratio']:.2f} and {B['inlet_flow_scale']:.1f} times the printed one) leaves {B['inlet_flow_all']:.1f}. "
    f"The factor 3 with the printed feed leaves {B['all_factor3']:.2f}. A change of the inlet flows common to all runs does not replace the factor at 300 °C. "
    "Flows changed separately for each run could imitate it, but they would have to lie far from the printed feed: "
    f"H2/CO2 = {B['inlet_pair_ratio_5']:.2f} and {B['inlet_pair_scale_5']:.2f} times the residence time at 5 g s/cm³, {B['inlet_pair_ratio_20']:.2f} and {B['inlet_pair_scale_20']:.2f} at 20 "
    "(the micromol alone, the conversion and the hydrocarbon yield of the drawn curve of Fig. 3 returned at each). "
    "The paper prints neither the fitted flows nor their range (its Eq. 10 counts each inlet deviation against its standard deviation)."))
_end = f3[(f3.kind == "model curve") & (f3.quantity == "X_CO2")].iloc[-1]
B["ft_mult_fig3_300"] = M.ft_multiplier_for(_end.percent, M.T300, tau=_end.tau_g_s_per_cm3)
_x3 = f3[(f3.kind == "model curve") & (f3.quantity == "X_CO2")]
_t7, _c7 = CURVES["Fig. 7 X"]
_long = _t7 >= 4
_curve = PchipInterpolator(_x3.tau_g_s_per_cm3, _x3.percent)         # nodes from 3 to 21 g s/cm3
SELF = _c7[_long] - _curve(np.minimum(_t7[_long], 21.0))
_run = f3[(f3.kind == "measured") & (f3.tau_g_s_per_cm3 > 0.6)]
_sh = f4[(f4.kind == "measured") & (f4.quantity == "S_HC")]


def to_measurements(reading):
    """Rms distance to the measured conversions and hydrocarbon yields beyond 0.6 g s/cm3 and selectivities."""
    d = [M.plug_flow(reading, q.tau_g_s_per_cm3)[:, c] - q.percent.to_numpy()
         for c, q in ((0, _run[_run.quantity == "X_CO2"]), (2, _run[_run.quantity == "Y_HC"]))]
    d.append(M.along_conversion(reading, _sh.X_CO2_percent)["S_HC"] - _sh.selectivity_C_percent.to_numpy())
    return [float(np.sqrt(np.mean(x ** 2))) for x in d]


display(Text(
    f"**With the micromol alone** the model is {SCORES['micromol only']['worst']:.1f} points (rms) from the worst of the six curves and "
    f"{SCORES['micromol only']['least']:.1f} from the best. **With the factor 3 as well** the worst is {B['worst_factor3']:.2f} points. Moving every "
    f"digitised point by its reading error (0.3 points, 0.05 g s/cm³) leaves these at {B['worst_micromol_read_low']:.1f} or more and "
    f"{B['worst_factor3_read_high']:.2f} or less. At 21.4 g s/cm³ the model converts {B['X_factor3_300']:.1f} % with the factor and {B['X_micromol_300']:.1f} % "
    f"without. The curve of Fig. 3 ends at {_end.percent:.1f} % (at {_end.tau_g_s_per_cm3:g} g s/cm³), Fig. 7 has {DRAWN[300]:.1f} % for the longest bed, and "
    f"{MEASURED[300]:.1f} % was measured. The two readings differ by far more than the two runs at the same 7.5 g s/cm³ do "
    f"({f3.percent.iloc[9]:.1f} and {f3.percent.iloc[10]:.1f} %). For 45 % conversion the micromol alone asks for "
    f"{B['bed_ratio_factor3']:.1f} times as much catalyst as the reading with the factor 3."))
_three = [SCORES[n]["all"] for n in VARIANTS if n != "micromol only"]
FEEDUP = M.plug_flow(replace(M.FACTOR3, feed=M.feed_with_ratio(1.05 * M.NOMINAL_RATIO)), M.TAU_LONG)[0, 0] - B["X_factor3_300"]
_y21 = CURVES["Fig. 3 Y_HC"][1][-1]
_m21 = M.plug_flow(M.FACTOR3, CURVES["Fig. 3 Y_HC"][0][-1])[0, 2]
_dm = {n: to_measurements(READINGS[n]) for n in READINGS}
display(Text(
    f"How sharp can such a score be? From 4 g s/cm³ on the calculated points of Fig. 7 lie {SELF.min():.1f} to {SELF.max():.1f} points above the "
    f"curve of Fig. 3, and the paper does not say why. Its fit \"varied\" more than the constants (p. 1358; R4), so a calculated point of Fig. 7 may belong to a feed slightly different from the nominal one. "
    f"5 % more H2 per CO2 would raise the longest bed by {FEEDUP:.1f} points. The variants that contain the factor 3 score {min(_three):.2f} to {max(_three):.2f} points over all six "
    "curves. Differences that small do not choose between them: not between a factor on both constants and on the Fischer-Tropsch constant alone, "
    "nor between C3H6 and propane, nor between reference states of the gas volume. The agreement is not perfect: the hydrocarbon yield ends at "
    f"{_m21:.1f} C % at 21 g s/cm³, where the curve of Fig. 3 is at {_y21:.1f}."))
display(Text(
    "Against the paper's *measured* points the order is the same. The rms distance for conversion and hydrocarbon yield (9 runs each beyond 0.6 g s/cm³) and for hydrocarbon selectivity "
    f"(14 runs) is {', '.join(f'{x:.1f}' for x in _dm['micromol only'])} points with the micromol only and {', '.join(f'{x:.1f}' for x in _dm['micromol with the factor 3'])} with the factor 3."))

# %% [markdown]
# **Could another change do it?** Each of the ten constants ($k$, $a$ and $b$ of the three reactions, and $K_{eq}$) is refitted alone to the six curves, with the others in micromol as printed; the last row moves the three $k$ together.

# %%
table([[n, m, s["worst"], s["all"]] for n, (m, s) in sorted(B["table"].items(), key=lambda kv: kv[1][1]["worst"])],
      ["constant refitted alone (0.01 to 100)", "best multiplier", "worst of six, points", "all six, points"])
pair = M.MICROMOL.times(a=(1, M.PAIR_A_FT, 1), b=(M.PAIR_B_SHIFT, 1, 1))          # from a scan of pairs
PAIR = M.score(pair, CURVES)
B.update(M.study_pair(CURVES))
PAIR_X = M.plug_flow(pair, (M.TAU_SHORT, M.TAU_LONG))[:, 0]
display(Text(
    f"Of the ten constants refitted alone, only the Fischer-Tropsch constant brings all six curves within 2.5 points, at "
    f"{B['single_ft']:.2f} times its value; the next best leaves {B['single_next']:.1f} points on one curve. If the unit and the factor (on both constants "
    f"that form hydrocarbons) are both left free, the curves return {B['free_unit']:.3f}e-6 and {B['free_factor']:.2f}; with one curve left out in "
    f"turn, {B['free_unit_min']:.2f} to {B['free_unit_max']:.2f}e-6 and {B['free_factor_min']:.2f} to {B['free_factor_max']:.2f}. A scan of all pairs of constants, made when "
    "this page was planned and not repeated here, found three pairs without the Fischer-Tropsch constant that also pass (worst of six below 2.5 points). Two are the "
    "same change written differently (all constants up and the shift down; $a$ and $b$ of Fischer-Tropsch down). The third takes "
    f"$a$ of Fischer-Tropsch times {M.PAIR_A_FT} and $b$ of the shift times {M.PAIR_B_SHIFT}: worst {PAIR['worst']:.2f} points, all six {PAIR['all']:.2f} against "
    f"{B['all_factor3']:.2f}. It gives {PAIR_X[0]:.1f} % at the shortest time, where Fig. 7 has {CURVES['Fig. 7 X'][1][0]:.1f} %, and the constants credited to the dissertation (R3) have neither change. "
    "So the curves alone do not prove the factor; it is the simplest single change that works, and the next result supports it."))

# %%
ROUND = {}
for e in (-500.0, 500.0):                     # half a unit of the printed 55 kJ/mol
    m = np.exp(e / (M.R_GAS * M.T300))
    ROUND[e] = (m, M.score(M.FACTOR3.times(k=(m, 1, 1)), CURVES)["worst"], M.score(M.MICROMOL.times(k=(m, 1, 1)), CURVES)["worst"])
_lo, _hi = ROUND[-500.0], ROUND[500.0]
WINDOW = M.find_roots(lambda m: M.score(M.MICROMOL.times(k=(1, m, m)), CURVES)["worst"] - M.THRESHOLD, 1.5, 6.0, n_scan=24)["roots"]
display(Text(
    f"**Where the result turns.** The factor may lie between {WINDOW[0]:.2f} and {WINDOW[1]:.2f} before one curve passes 2.5 points, so the figures do "
    f"not show that it is exactly 3. Rounding matters too: 55 kJ/mol stands for 54.5 to 55.5, which moves the shift constant by "
    f"{_lo[0]:.2f} to {_hi[0]:.2f}. The factor 3 then scores {_lo[1]:.2f} and {_hi[1]:.2f} on its worst curve, the last just over the limit; the micromol "
    f"alone stays at {min(_lo[2], _hi[2]):.1f} or more."))

# %% [markdown]
# ### R3. A second set of constants, credited to the first author
#
# The thesis of Iglesias González (Karlsruhe, 2015) reprints constants for the same three rate laws at 300, 330 and 360 °C. The
# caption credits "Riedel 2002", the first author's dissertation; the text on p. 251 credits Riedel et al. (2001).

# %%
B.update(M.study_k18())
B.update(M.study_table_differences())
_r = B["ratios"]
table([[n] + list(_r[:, j]) for j, n in enumerate(("CO2 shift", "Fischer-Tropsch", "direct"))],
      ["dissertation constant / Table 4 in micromol", "300 °C", "330 °C", "360 °C"], 3)
display(Text(
    f"**The dissertation constants are close to the changed ones.** The shift constants are {B['k18_shift_min']:.2f} to {B['k18_shift_max']:.2f} times those of Table 4 read in "
    f"micromol, so their size is that of micromol. The Fischer-Tropsch constants are {B['k18_ft_min']:.2f} to {B['k18_ft_max']:.2f} times larger, the direct ones "
    f"{B['k18_direct_min']:.2f} to {B['k18_direct_max']:.2f} times. At 300 °C "
    f"these constants, with no factor added, give the paper's six curves with a worst rms of {B['worst_dissertation']:.2f} points. This is not independent evidence: it is "
    "another fit, presumably of the same runs, credited to the same first author. It also differs in detail: $a$ of the direct reaction is 60 "
    "instead of 90, $b$ of the shift 7.5 instead of 7.4, and one value is printed 19.7e-9. The thesis lines that name Riedel do not "
    "mention the difference from the 2001 table."))

# %% [markdown]
# ### R4. The same constants at 330 and 360 °C
#
# At these temperatures the paper prints no residence time for the single runs. What can be inferred is printed first.

# %%
_hi = FIG["fig7"].query("T_C == 360").X_measured_percent
_in6 = sorted(float(x) for x in _hi if 46 - ERR[360] <= x <= 52 + ERR[360])
display(Text(
    f"Two residence times can be inferred. The run with the highest conversion is taken to be the longest bed, {M.TAU_LONG:g} g s/cm³ (captions of Figs. 2 and 7). "
    f"Fig. 2 gives nearly the same measured value at that time ({MEASURED[360]:.1f} % at 360 °C, {MEASURED7[360]:.1f} % in Fig. 7). The caption of Fig. 6 gives 15 to 21.4 g s/cm³ "
    f"for runs with 46 to 52 % conversion. At 360 °C {len(_in6)} runs fall in that range ({' and '.join(f'{x:.1f}' for x in _in6)} % measured, DIGITISED); the higher one is used here."))
fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
Ts = (300, 330, 360)
for n, tag in zip(READINGS, ("micromol", "factor3", "dissertation")):
    st = dict(STYLE[n])
    ax.plot(Ts, [B[f"X_{tag}_{t}"] for t in Ts], marker="s", ms=5, label=n, **st)
ax.plot(Ts, [MEASURED[t] for t in Ts], "o", mfc="none", color="0.35", ms=9, label="measured (Fig. 2)")
ax.plot(Ts, [DRAWN[t] for t in Ts], "k.", ms=13, label="calculated by the paper (Fig. 7)")
ax.axhline(60, color="0.4", lw=1, ls="-.")
ax.text(299, 60.7, "both axes of Fig. 7 end here", fontsize=9, color="0.3")
ax.set(xlabel="temperature, °C", ylabel="conversion of CO2 in the longest bed, %", xticks=Ts, xlim=(296, 364), ylim=(35, 75),
       title="Longest bed: with the factor 3 the model overshoots at 330 and 360 °C")
ax.legend(loc="lower right", fontsize=9)
plt.show()

# %%
B.update(M.study_drawn360())
B.update(M.study_gap330(DRAWN[330]))
B.update(M.study_excess(MEASURED))
B.update(M.study_inlet_roots(DRAWN))
for t in (330, 360):
    B[f"over_{t}"] = min(B[f"X_factor3_{t}"], B[f"X_dissertation_{t}"]) - MEASURED[t]
B["X_measured_360"], B["X_measured7_360"], B["X_drawn_360"] = MEASURED[360], MEASURED7[360], DRAWN[360]
_o = FIG["fig7"]
display(Text(
    f"At 360 °C the reading with the factor 3 converts {B['X_factor3_360']:.1f} % in the longest bed and the dissertation constants {B['X_dissertation_360']:.1f} %. "
    f"Measured are {MEASURED[360]:.1f} % (Fig. 2) and {MEASURED7[360]:.1f} % (Fig. 7, taken to be the same run), and **the paper's own calculated value for the longest bed is {DRAWN[360]:.1f} %, close to the "
    f"{B['X_micromol_360']:.1f} % without the factor 3**. The second highest run at 360 °C was at 15 to 21.4 g s/cm³: calculated {float(_o[_o.T_C == 360].X_calculated_percent.iloc[5]):.1f} %, without the "
    f"factor {M.plug_flow(M.MICROMOL, 15, M.T360)[0, 0]:.1f} to {B['X_micromol_360']:.1f} %, with it {M.plug_flow(M.FACTOR3, 15, M.T360)[0, 0]:.1f} to {B['X_factor3_360']:.1f} %. "
    "That statement rests on these two runs. One argument needs no digitising. "
    f"Fig. 7 is the plot \"for all experimental and calculated CO2 conversion values\", its axes end at 60 %, and a value of {B['X_factor3_360']:.0f} % would not fit in it "
    f"(the {B['X_micromol_360']:.1f} % without the factor would miss it by {B['X_micromol_360'] - 60:.1f} points). "
    f"At 330 °C the paper's value, {DRAWN[330]:.1f} %, is {B['gap_330_factor3']:.1f} points below the reading with the factor 3 and {B['gap_330_micromol']:.1f} points above the one without it "
    f"({B['X_factor3_330']:.1f} and {B['X_micromol_330']:.1f} %), so there neither reading gives it; {MEASURED[330]:.1f} % was measured. "
    f"**None of the three readings holds at all three temperatures.** (The rate laws contain no equilibrium for the hydrocarbon step; the paper's curve B in Fig. 2 puts it at about "
    f"{FIG['fig2'].query("series == 'curve B' and T_C == 350").X_CO2_percent.iloc[0]:.0f} % conversion near 360 °C, only just above the value with the factor 3.)"))
display(Text(
    "One thing about the paper's calculation is not printed. Its fit varied the constants and also the inlet flows: \"molar flows at the reactor inlet were varied within a specified "
    "range of values\" (p. 1358). The fitted flows and the range are not printed. "
    f"This page uses the printed feed, H2/CO2 = {M.NOMINAL_RATIO:.2f}. With the factor 3 the paper's value at 330 °C would follow from H2/CO2 = {B['inlet_ratio_330']:.2f}, "
    f"or from {B['inlet_flow_330']:.1f} times the printed flow. At 360 °C it would take {B['inlet_ratio_360']:.2f}, or {B['inlet_flow_360']:.1f} times the printed flow."))

# %%
MULT = {k: M.study_multiplier(DRAWN, direct=k) for k in (1.0, 3.0)}
LOWM = {k: M.study_multiplier({t: DRAWN[t] - ERR[t] for t in Ts}, direct=k) for k in (1.0, 3.0)}
HIGHM = {k: M.study_multiplier({t: DRAWN[t] + ERR[t] for t in Ts}, direct=k) for k in (1.0, 3.0)}
MEASM = M.study_multiplier(MEASURED, direct=1.0)
B.update(MULT[1.0])
B.update(M.study_feed_spread(DRAWN))
table([[t, DRAWN[t], MULT[1.0][f"ft_mult_{t}"],
        f"{min(LOWM[k][f'ft_mult_{t}'] for k in LOWM):.2f} to {max(HIGHM[k][f'ft_mult_{t}'] for k in HIGHM):.2f}",
        MEASM[f"ft_mult_{t}"]] for t in Ts],
      ["longest bed, °C", "calculated by the paper, %", "Fischer-Tropsch multiplier that returns it",
       "range: reading error, direct x 1 or x 3", "multiplier that returns the measured value"])
_runs = f3[(f3.kind == "measured") & (f3.quantity == "X_CO2")].tau_g_s_per_cm3.to_numpy()
SETTINGS = np.unique(np.concatenate([[M.TAU_SHORT], _runs[1:13], [M.TAU_LONG]]))
ASSIGN, ASSIGN_WO, NPOINTS = {}, {}, {}
for t, T in ((330, M.T330), (360, M.T360)):
    _d = np.sort(_o[_o.T_C == t].X_calculated_percent.to_numpy())
    NPOINTS[t] = len(_d)
    for n, r in READINGS.items():
        ASSIGN[t, n], _path = M.best_assignment(r, T, _d, SETTINGS)
        ASSIGN_WO[t, n] = M.assignment_misfit(r, T, _d, _path, last=False)
B["assign_360_micromol"], B["assign_360_factor3"] = ASSIGN[360, "micromol only"], ASSIGN[360, "micromol with the factor 3"]
B["assign_360_micromol_wo"], B["assign_360_factor3_wo"] = ASSIGN_WO[360, "micromol only"], ASSIGN_WO[360, "micromol with the factor 3"]
_fl = {t: [(min(B[f"ft_mult_feed_{k}_{t}"] for k in ("low", "high")), max(B[f"ft_mult_feed_{k}_{t}"] for k in ("low", "high")))] for t in Ts}
display(Text(
    f"The multiplier that returns the paper's own value falls from {B['ft_mult_300']:.1f} at 300 °C over {B['ft_mult_330']:.1f} at 330 °C to {B['ft_mult_360']:.2f} at 360 °C. "
    "**A different unit, or a rate counted per molecule instead of per carbon atom, would be the same factor at every temperature.** So "
    "neither is the whole explanation. 3 is also the number of carbon atoms of propane, the paper's model product; if the rates counted "
    "molecules, the factor would be 3 at every temperature, and at 360 °C it is not. The dissertation constants, with their factor at all three "
    "temperatures, do not repair this. These values take the printed feed. Were H2/CO2 behind Fig. 7 5 % lower or higher (this page's choice, no range is printed), "
    f"they would run from {_fl[300][0][0]:.1f} to {_fl[300][0][1]:.1f} at 300 °C, {_fl[330][0][0]:.1f} to {_fl[330][0][1]:.1f} at 330 °C and {_fl[360][0][0]:.1f} to {_fl[360][0][1]:.1f} at 360 °C. "
    f"The value at 360 °C stays far below 3; at 330 °C the upper end comes within {3 - _fl[330][0][1]:.1f} of it. Cause not established."))
display(Text(
    "The other runs do not decide it. Suppose the runs at 330 and 360 °C used the time settings of those at 300 °C (not printed, assumed here), with the first at "
    f"{M.TAU_SHORT:g} and the last at {M.TAU_LONG:g} g s/cm³. The best increasing assignment then leaves, over all {NPOINTS[360]} points at 360 °C, "
    f"{ASSIGN[360, 'micromol only']:.1f} points (rms) without the factor, {ASSIGN[360, 'micromol with the factor 3']:.1f} with it and {ASSIGN[360, 'dissertation constants']:.1f} with the dissertation constants. "
    f"Without the longest bed it is {ASSIGN_WO[360, 'micromol only']:.1f}, {ASSIGN_WO[360, 'micromol with the factor 3']:.1f} and {ASSIGN_WO[360, 'dissertation constants']:.1f}: "
    f"the longest bed carries most of the difference between the readings. At 330 °C it is {ASSIGN[330, 'micromol only']:.1f}, {ASSIGN[330, 'micromol with the factor 3']:.1f} and "
    f"{ASSIGN[330, 'dissertation constants']:.1f} over {NPOINTS[330]} points, and {ASSIGN_WO[330, 'micromol only']:.1f}, {ASSIGN_WO[330, 'micromol with the factor 3']:.1f} and "
    f"{ASSIGN_WO[330, 'dissertation constants']:.1f} without the longest bed."))

# %%
E20 = replace(M.FACTOR3, E_FT=20e3)
B["X_E20_330"], B["X_E20_360"] = M.plug_flow(E20, 21.4, M.T330)[0, 0], M.plug_flow(E20, 21.4, M.T360)[0, 0]
PROP = {t: M.plug_flow(replace(M.FACTOR3, h2_per_c=7 / 3), 21.4, T)[0, 0] for t, T in ((300, M.T300), (360, M.T360))}
B["X_propane_300"], B["X_propane_360"] = PROP[300], PROP[360]
_dh = M.plug_flow(M.DISSERTATION.times(k=(1, 1, 10)), 21.4, M.T330)[0, 0]
OTHERS = {n: M.plug_flow(r, 21.4, M.T360)[0, 0] for n, r in {**VARIANTS, "pair": pair}.items() if n != "micromol only"}
display(Text(
    f"Three checks. (1) Every variant that gives the curves at 300 °C overshoots at 360 °C: the readings of the table under R2 and the pair convert {min(OTHERS.values()):.1f} "
    f"to {max(OTHERS.values()):.1f} % there; propane as the product gives {PROP[360]:.1f} % (and {PROP[300]:.1f} % at 300 °C). (2) As arithmetic only: with an activation energy of 20 kJ/mol for "
    f"Fischer-Tropsch instead of 72, and the factor 3 at 300 °C, the longest bed would give {B['X_E20_330']:.1f} % at 330 °C and {B['X_E20_360']:.1f} % at 360 °C, within 2.5 points of the paper's "
    "values. But the paper prints 72 in Table 4, on p. 1361 and on p. 1362, and the dissertation constants rise with temperature in the same way. "
    f"(3) The value 19.7e-9 in Table K.18, taken as printed, gives {_dh:.1f} % at 330 °C instead of {B['X_dissertation_330']:.1f} %, further from both the measured and the calculated value."))

# %% [markdown]
# ### R5. Is the direct reaction needed at the lowest conversion?
#
# At 3.35 % conversion the paper found 5.9 C % hydrocarbons and 93.7 C % CO (p. 1359). It extrapolated to zero conversion, found a value
# above zero, and concluded "that also hydrocarbons can be formed as a primary product, however, in significantly smaller quantities than
# CO". It added the direct reaction for this, and warns that this "cannot be seen as evidence" for a direct step on one active site (p. 1362).

# %%
B.update(M.study_direct())
bar = f4[f4.kind.str.startswith("error bar")].selectivity_C_percent
B["bar_low"], B["bar_high"] = float(bar.min()), float(bar.max())
X = np.linspace(0.05, 46, 300)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
hc = f4[(f4.kind == "measured") & (f4.quantity == "S_HC")]
cv = f4[(f4.kind == "model curve") & (f4.quantity == "S_HC")]
for ax in axs:
    ax.plot(hc.X_CO2_percent, hc.selectivity_C_percent, "o", mfc="none", color="0.45", label="measured (paper)")
    ax.plot(X, M.along_conversion(M.FACTOR3, X)["S_HC"], label="factor 3, with the direct reaction", **STYLE["micromol with the factor 3"])
    ax.plot(X, M.along_conversion(M.FACTOR3.times(k=M.NO_DIRECT), X)["S_HC"], color="black", ls=":", lw=2, label="factor 3, without it")
    ax.plot(X, M.along_conversion(M.MICROMOL, X)["S_HC"], label="micromol only", **STYLE["micromol only"])
    ax.set(xlabel="conversion of CO2, %", ylabel="selectivity to hydrocarbons, C %")
axs[0].plot(cv.X_CO2_percent, cv.selectivity_C_percent, "k.", label="calculated by the paper")
axs[0].legend(fontsize=8)
axs[1].errorbar([3.35], [5.9], yerr=[[5.9 - B["bar_low"]], [B["bar_high"] - 5.9]], color="0.3", capsize=4, fmt="none")
axs[1].set(xlim=(0, 8), ylim=(0, 16), title="lowest conversions, with the paper's error bar")
axs[0].set_title("300 °C: the direct reaction hardly shows")
plt.show()

# %%
NODH = M.along_conversion(M.FACTOR3.times(k=M.NO_DIRECT), hc.X_CO2_percent)["S_HC"] - hc.selectivity_C_percent.to_numpy()
S0 = {n: float(M.along_conversion(r, 3.35)["S_HC"][0]) for n, r in READINGS.items()}
B["S_no_direct"], B["S_micromol"] = B["values"][1], S0["micromol only"]
display(Text(
    f"Without the direct reaction the consecutive scheme with the factor 3 gives {B['S_no_direct']:.1f} C % at 3.35 % conversion, next to the 5.9 that was measured: some CO "
    f"has already reacted on. With the dissertation constants it is {B['values'][3]:.1f}, and with factors of 2.73 to 3.43 {B['values'][0]:.1f} to {B['values'][2]:.1f}, all inside the error "
    f"bar drawn in Fig. 4 ({B['bar_low']:.1f} to {B['bar_high']:.1f}, DIGITISED). So within these rate laws this point does not ask for a direct reaction. With the micromol only the "
    f"model gives {B['S_micromol']:.1f}, below the bar; without the direct reaction and without the factor it gives {B['S_no_direct_micromol']:.1f}. Without the direct reaction the model lies above the measured selectivity at {int((NODH > 0).sum())} of "
    f"the {len(NODH)} points ({NODH.min():+.1f} to {NODH.max():+.1f} points), so the others do not ask for it either. (The model has no carbon loss. Fig. 4 gives {f4[f4.quantity == 'S_dC'].selectivity_C_percent.min():.1f} to {f4[f4.quantity == 'S_dC'].selectivity_C_percent.max():.1f} C % as read here; the text puts S_ΔC below 400 °C between -2 and +5 C %, p. 1359.) The fitted model itself starts at only {B['S_initial']:.2f} C % at zero conversion. "
    "This agrees with the paper's \"very minor role\" (p. 1361). The paper itself adds: \"The results obtained for this reaction appear to be preliminary; additional work is required\" (p. 1362). "
    "The test here rests on this form of the rate laws and on their shift constant, and does not show that no direct reaction exists."))

# %% [markdown]
# ### R6. Axial dispersion in the laboratory bed (the page's own estimate)
#
# The paper neglects axial dispersion, on the basis of "preliminary theoretical studies" with a Bodenstein number $uL/D_L$ above 800
# (p. 1357 to 1358). The longest bed runs at the lowest flow, 7 cm³/min. The page estimates the dispersion coefficient $D_L$ from the correlation of
# Edwards and Richardson (1968, as on page `A2.5`) and the H2-CO2 diffusivity of Fuller et al. (1966, as on page `A4.5`), used for all
# species. CHOSEN: porosity 0.4, particles of 325 µm (middle of the printed 250 to 400).
#

# %%
B.update(M.study_dispersion())
_d = M.dispersion(7.0)
_name = {8.0: "8 cm (printed range)", 15.0: "15 cm (printed range)", 27.0: "27 cm", 30.0: "30 cm (base)", 33.0: "33 cm", "Bo 800": "Bo = 800"}
table([[_name[k], v["Bo"], v["outlet"][0], v["loss"], v["orders"][1, 0]] for k, v in B["table"].items()],
      ["bed", "Bo", "conversion at 21.4 g s/cm³, %", "loss against plug flow, points", "observed order"])
B["loss_33"], B["loss_27"] = B["table"][33.0]["loss"], B["table"][27.0]["loss"]
WARM1 = M.plug_flow(M.FACTOR3, 21.4, M.T300 + 1)[0, 0] - B["X_factor3_300"]
WARM = M.plug_flow(M.FACTOR3, 21.4, M.T300 + 3)[0, 0] - B["X_factor3_300"]
display(Text(
    "The bed length follows from the masses: 2.5 g of catalyst with ten times its mass of silica is 27.5 g. At a bulk density of 1.3 to 1.6 g/cm³ (assumed) that takes "
    f"{M.bed_length(2.5, 1.6):.0f} to {M.bed_length(2.5, 1.3):.0f} cm, about the whole tube of 32 cm. The 8 to 15 cm printed on p. 1357 would then hold only smaller charges. "
    f"The 27.5 g would need {M.bed_length(2.5, 1.0) / 15:.1f} g/cm³ to fit in 15 cm, more than solid quartz (2.65). At this flow the gas moves at {_d['u']:.3f} cm/s and molecular diffusion makes nearly all of $D_L$ = {_d['D_L']:.3f} cm²/s ($u d_p/D_L$ = {_d['pe']:.3f}; the paper gives about 2). For a bed "
    f"of 27 to 33 cm the estimated Bodenstein number is about {B['table'][30.0]['Bo']:.0f} and the conversion {B['loss_33']:.1f} to {B['loss_27']:.1f} points lower than in plug flow, at 300 °C "
    f"with the factor 3. At the highest flow, 140 cm³/min, it is at most {B['Bo_high_flow']:.0f} (whole tube). With Bo = 800 the loss would be {B['table']['Bo 800']['loss']:.2f} points. One degree more moves the conversion by {WARM1:.1f} points and three degrees by {WARM:.1f}; "
    "the paper prints a spread of ±1 to ±3 °C along the bed, with the 3 at 400 °C (pp. 1357 and 1358). This is an estimate from correlations, not a measurement, and it does not explain the distance between model and data."))

# %% [markdown]
# ## Validation

# %%
B.update(M.study_routes())
B.update(M.study_carbon())
B["shift_eq_300"] = M.shift_equilibrium(M.T300)
_ladder = B["table"][30.0]["values"]
FLOWS = M.dispersed_ladder(M.FACTOR3, 1e9, ns=(400, 800))[1][0] - B["X_factor3_300"]
print("dispersed bed of 30 cm: X, Y_CO, Y_HC on 100, 200, 400, 800 cells")
print(np.round(_ladder, 4))
display(Text(
    f"- **Two routes for plug flow.** Six flows by LSODA and three reaction extents by Radau agree on conversion and yields to better than 1e-6 relative (here {B['routes_gap']:.1e}) for three readings at three temperatures. "
    f"Selectivity marched against conversion agrees with the march in time to the same bound (here {B['selectivity_gap']:.1e}). Both routes use the same rate function; the check table is a separate transcription.\n"
    f"- **Dispersed bed.** Self-convergence orders from three successive grids are {B['disp_order_min']:.3f} to {B['disp_order_max']:.3f} for conversion and both yields in six cases, as first-order upwind should give. "
    f"The extrapolated values differ from collocation (`solve_bvp`) by less than 5e-4 points (here {B['disp_gap']:.1e}). The rows for this bed in the check table use the same collocation method, so the finite volumes are the independent route.\n"
    f"- **Limit without dispersion.** At Bo = 1e9 the finite volumes extrapolate to plug flow within 1e-3 points (here {abs(FLOWS):.1e}).\n"
    f"- **Carbon.** Conversion equals the sum of the two yields to round-off; this holds by construction (identity).\n"
    f"- **Shift equilibrium.** Eq. 5 gives {B['shift_eq_300']:.1f} % conversion at 300 °C by the shift alone; the paper states \"about 23%\" (p. 1358).\n"
    f"- **Balances of C, H and O** close for the three reactions with C3H6 as the product (`test_model.py`)."))
assert abs(FLOWS) < 1e-3

# %% [markdown]
# ### Claims and break table
#
# Every number that the page or its README relies on is registered below with its check. The break table then injects one defect, or puts one competing
# reading in place, and shows which claims fail. The verdict limits were fixed before this run, but with the values of the planning runs known:
# they guard against a changed result and are not statistical tests.

# %%
CH = "chosen"
V = dict(rtol=1e-5)
DIG = "DIGITISED"
SPEC = [  # (name, kind, options)
    ("unit_ratio", "bound", dict(min=1e4, basis=CH, note="inlet rate over CO2 fed per gram at 0.042 g s/cm3")),
    ("X_printed_unit_short", "value", V),
    ("worst_factor3", "bound", dict(max=2.5, basis=CH, note=f"points rms, worst of six {DIG} curves, 300 C")),
    ("all_factor3", "value", V),
    ("worst_factor3_read_high", "bound", dict(max=2.5, basis=CH, note="the same with every point moved by its reading error")),
    ("worst_micromol", "bound", dict(min=5.0, basis=CH, note=f"worst of six {DIG} curves")),
    ("all_micromol", "bound", dict(min=5.0, basis=CH, note=f"all six {DIG} curves")),
    ("worst_dissertation", "bound", dict(max=2.5, basis=CH, note=f"worst of six {DIG} curves")),
    ("single_count", "exact", dict(margin=B["single_margin"], min_margin=0.05, note="of ten constants refitted alone, and the three k together, 300 C")),
    ("single_ft", "value", dict(rtol=1e-3)),
    ("single_next", "value", dict(rtol=1e-3)),
    ("free_unit", "bound", dict(min=0.9, max=1.1, basis=CH, note="refitted unit in 1e-6")),
    ("free_unit_min", "bound", dict(min=0.9, basis=CH, note="lowest with one curve left out")),
    ("free_unit_max", "bound", dict(max=1.1, basis=CH, note="highest with one curve left out")),
    ("free_factor", "bound", dict(min=2.7, max=3.4, basis=CH, note="refitted factor on both hydrocarbon constants")),
    ("free_factor_min", "bound", dict(min=2.7, basis=CH, note="lowest with one curve left out")),
    ("free_factor_max", "bound", dict(max=3.4, basis=CH, note="highest with one curve left out")),
    ("k18_shift_min", "bound", dict(min=0.9, basis=CH, note="Table K.18 over Table 4 in micromol, three temperatures")),
    ("k18_shift_max", "bound", dict(max=1.0, basis=CH, note="the same, largest")),
    ("k18_ft_min", "bound", dict(min=2.7, basis=CH, note="Fischer-Tropsch, smallest of three temperatures")),
    ("k18_ft_max", "bound", dict(max=3.1, basis=CH, note="Fischer-Tropsch, largest")),
    ("bed_ratio_factor3", "bound", dict(min=2.5, max=2.8, basis=CH, note="catalyst for 45 %, micromol only over factor 3")),
    ("bed_ratio_dissertation", "bound", dict(min=2.5, max=2.8, basis=CH, note="the same over the dissertation constants")),
    *[(f"X_{r}_{t}", "value", V) for r in ("micromol", "factor3", "dissertation") for t in Ts],
    ("X_measured_360", "value", V), ("X_measured7_360", "value", V), ("X_drawn_360", "value", V),
    ("over_330", "bound", dict(min=5.0, basis=CH, note=f"lower of two readings minus {DIG} Fig. 2")),
    ("over_360", "bound", dict(min=10.0, basis=CH, note=f"lower of two readings minus {DIG} Fig. 2")),
    ("drawn360_micromol", "bound", dict(max=2.5, basis=CH, note=f"largest gap to two {DIG} points of Fig. 7 at 15 and 21.4")),
    ("drawn360_factor3", "bound", dict(min=5.0, basis=CH, note="smallest excess over the same two points")),
    *[(f"ft_mult_{t}", "value", V) for t in Ts],
    ("assign_360_micromol", "value", V), ("assign_360_factor3", "value", V),
    ("X_E20_330", "value", V), ("X_E20_360", "value", V), ("X_propane_300", "value", V), ("X_propane_360", "value", V),
    ("direct_min", "bound", dict(min=B["bar_low"], basis=CH, note=f"above the lower end of the {DIG} error bar")),
    ("direct_max", "bound", dict(max=B["bar_high"], basis=CH, note=f"below the upper end of the {DIG} error bar")),
    ("S_no_direct", "value", V), ("S_micromol", "value", V),
    ("S_initial", "bound", dict(max=1.0, basis=CH, note="C %, closed form at zero conversion")),
    ("Bo_low_flow", "bound", dict(max=50.0, basis=CH, note="largest of beds of 8, 15 and 32 cm at 7 cm3/min")),
    ("Bo_high_flow", "bound", dict(max=800.0, basis=CH, note="32 cm at 140 cm3/min, an upper bound")),
    ("loss_base", "bound", dict(min=1.0, max=2.5, basis=CH, note="points, bed of 30 cm")),
    ("loss_27", "value", dict(rtol=1e-4)), ("loss_33", "value", dict(rtol=1e-4)),
    ("disp_order_min", "bound", dict(min=0.95, basis="theory", note="first order upwind, self-convergence")),
    ("disp_order_max", "bound", dict(max=1.05, basis="theory", note="first order upwind, self-convergence")),
    ("disp_finest", "bound", dict(min=1e-9, basis="tolerance", note="finest grid difference, over 1e3 times round-off")),
    ("disp_gap", "bound", dict(max=5e-4, basis="tolerance", note="points, Richardson limit against collocation")),
    ("routes_gap", "bound", dict(max=1e-6, basis="tolerance", note="six flows against three extents")),
    ("selectivity_gap", "bound", dict(max=1e-6, basis="tolerance", note="march in conversion against march in time")),
    ("carbon_gap", "bound", dict(max=1e-9, basis="identity", note="points, conversion minus yields")),
    ("shift_eq_300", "value", V),
    ("within_10_percent", "exact", dict(margin=within()[2], min_margin=0.02, note=f"of {within()[1]} {DIG} points of Fig. 7")),
    ("within_15_percent", "exact", dict(margin=within(15.0)[2], min_margin=0.02, note=f"of {within(15.0)[1]} {DIG} points of Fig. 7")),
    ("beyond_10_least_moved", "bound", dict(max=10.0, basis=CH, note=f"%, deviation of the point beyond 10 % that moves most when both values move by the {DIG} reading error")),
    ("excess_factor3_330", "value", V), ("excess_factor3_360", "value", V),
    ("gap_330_factor3", "value", V), ("gap_330_micromol", "value", V),
    *[(f"inlet_{k}_{t}", "value", dict(rtol=1e-4)) for k in ("ratio", "flow") for t in (330, 360)],
    *[(f"ft_mult_feed_{k}_{t}", "value", dict(rtol=1e-4)) for k in ("low", "high") for t in Ts],
    ("feed_gain_300", "value", dict(rtol=1e-4)),
    ("a_direct_thesis", "value", V), ("a_direct_paper", "value", V), ("k_direct_330_read", "value", V),
    ("inlet_ratio_all", "value", dict(rtol=1e-3)), ("inlet_flow_all", "value", dict(rtol=1e-3)),
    *[(f"inlet_pair_{k}_{t}", "value", dict(rtol=1e-4)) for k in ("ratio", "scale") for t in (5, 20)],
    ("excess_factor3_300", "value", V),
    ("inlet_ratio_worst", "bound", dict(min=M.THRESHOLD, basis=CH, note=f"points rms, worst of six {DIG} curves, ratio H2/CO2 refitted without the factor")),
    ("inlet_flow_worst", "bound", dict(min=M.THRESHOLD, basis=CH, note=f"points rms, worst of six {DIG} curves, ratio and residence time scale refitted without the factor")),
    ("assign_360_micromol_wo", "value", V), ("assign_360_factor3_wo", "value", V),
    ("pair_worst", "bound", dict(max=M.THRESHOLD, basis=CH, note=f"points rms, worst of six {DIG} curves, pair of constants other than k_FT")),
    ("pair_all", "value", V), ("S_no_direct_micromol", "value", V), ("ft_mult_fig3_300", "value", V),
    ("k18_direct_min", "bound", dict(min=2.5, basis=CH, note="direct constant, Table K.18 over Table 4 in micromol, smallest of three temperatures")),
    ("k18_direct_max", "bound", dict(max=3.1, basis=CH, note="the same, largest")),
]
B["within_10_percent"] = within()[0]
B["within_15_percent"] = within(15.0)[0]
B["feed_gain_300"] = FEEDUP
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(B[name]), **opt)
    else:
        getattr(claims, kind)(name, float(B[name]), **opt)

# numbers typed in the opening
for lit, name in (("49", "X_factor3_300"), ("39", "X_micromol_300"), ("9", "excess_factor3_330"), ("15", "excess_factor3_360"), ("3", "excess_factor3_300")):
    claims.says(lit, name)

# %%
F3, MI, DI = M.FACTOR3, M.MICROMOL, M.DISSERTATION
inv = replace(F3, keq_inverted=True)


def over(a, b):
    """Overshoot claims for the two readings a and b."""
    return {f"over_{t}": min(M.plug_flow(r, 21.4, T)[0, 0] for r in (a, b)) - MEASURED[t]
            for t, T in ((330, M.T330), (360, M.T360))}


def assigned(a, b):
    """Assignment scores at 360 °C, with and without the longest bed, for the readings a (micromol only) and b (factor 3)."""
    d = np.sort(_o[_o.T_C == 360].X_calculated_percent.to_numpy())
    out = {}
    for t, r in (("micromol", a), ("factor3", b)):
        out[f"assign_360_{t}"], path = M.best_assignment(r, M.T360, d, SETTINGS)
        out[f"assign_360_{t}_wo"] = M.assignment_misfit(r, M.T360, d, path, last=False)
    return out


def long_as(r, names):
    """Conversion of the longest bed for the reading r under other claim names (name: K)."""
    return {n: M.plug_flow(r, 21.4, T)[0, 0] for n, T in names.items()}


def with_loss(d):
    """Add the losses of the 27 and 33 cm beds to a dispersion study."""
    return {**d, **{f"loss_{L}": d["table"][float(L)]["loss"] for L in (27, 33) if float(L) in d["table"]}}


ROWS = [  # (label, function that reruns the study with the defect)
    ("printed numbers taken as micromol", lambda: M.study_unit(1e-6)),
    ("equilibrium constant inverted (factor 3)", lambda: {**M.study_reading(inv, CURVES, "factor3"), **M.study_longest(inv, "factor3")}),
    ("factor 3 put into 'micromol only'", lambda: {**M.study_reading(F3, CURVES, "micromol"), **M.study_longest(F3, "micromol"),
                                                  **M.study_gap330(DRAWN[330], low=F3)}),
    ("dissertation hydrocarbon constants divided by 3", lambda: {**M.study_reading(DI.times(k=(1, 1 / 3, 1 / 3)), CURVES, "dissertation"),
                                                                 **M.study_longest(DI.times(k=(1, 1 / 3, 1 / 3)), "dissertation"),
                                                                 **M.study_bed(dissertation=DI.times(k=(1, 1 / 3, 1 / 3)))}),
    ("single refits started from the factor 3", lambda: M.study_single(F3, CURVES)),
    ("free refit with the gas volume at 300 °C", lambda: M.study_free(CURVES, replace(MI, T_volume=M.T300))),
    ("free refit with the equilibrium constant inverted", lambda: M.study_free(CURVES, replace(MI, keq_inverted=True))),
    ("free refit with k_FT already 4 times larger", lambda: M.study_free(CURVES, MI.times(k=(1, 4, 4)))),
    ("free refit with the gas volume at 0.2 MPa", lambda: M.study_free(CURVES, replace(MI, p_volume=0.2))),
    ("Pa to MPa without the g per kg", lambda: M.study_k18(1e6)),
    ("kg taken as 1100 g", lambda: M.study_k18(1e6 / 1100)),
    ("bed size with the factor 3 on the direct reaction only", lambda: M.study_bed(factor3=MI.times(k=(1, 1, 3)))),
    ("overshoot computed with the micromol only", lambda: over(MI, MI)),
    ("measured and drawn values taken from the 330 °C run", lambda: {"X_measured_360": MEASURED[330], "X_measured7_360": MEASURED7[330], "X_drawn_360": DRAWN[330]}),
    ("the two readings exchanged at 360 °C", lambda: {**M.study_drawn360(low=F3, high=MI), **assigned(F3, MI)}),
    ("activation energy 20 kJ/mol in the factor 3", lambda: M.study_drawn360(high=E20)),
    ("multiplier for the measured instead of the drawn value", lambda: M.study_multiplier(MEASURED)),
    ("activation energy 30 instead of 20 kJ/mol", lambda: long_as(replace(F3, E_FT=30e3), {"X_E20_330": M.T330, "X_E20_360": M.T360})),
    ("propane variant with 2 H2 per C", lambda: long_as(F3, {"X_propane_300": M.T300, "X_propane_360": M.T360})),
    ("no factor in the test without the direct reaction", lambda: (lambda d: {**d, "S_no_direct": d["values"][0]})(M.study_direct(factors=(1.0,)))),
    ("factor 6 in the test without the direct reaction", lambda: M.study_direct(factors=(6.0,))),
    ("selectivity of 'micromol only' with the factor 3", lambda: {"S_micromol": S0["micromol with the factor 3"]}),
    ("direct constant 100 times larger", lambda: M.study_direct(k_direct=100.0)),
    ("particle Peclet number 2, as the paper states", lambda: with_loss(M.study_dispersion(pe_particle=2.0, extra_bo=()))),
    ("Dirichlet inlet in the finite volumes only", lambda: with_loss(M.study_dispersion(inlet="dirichlet", extra_bo=()))),
    ("levels 200, 400, 600 read as doublings", lambda: M.study_dispersion(lengths=(30.0,), extra_bo=(), ns=(200, 400, 600), read_as=(100, 200, 400))),
    ("refinement ratio 2 read as 2.5", lambda: M.study_dispersion(lengths=(30.0,), extra_bo=(), read_as=(16, 40, 100, 250))),
    ("grid study at a residence time of 1e-9 g s/cm3", lambda: {"disp_finest": M.study_dispersion(lengths=(30.0,), extra_bo=(), tau=1e-9)["disp_finest"]}),
    ("agreement counted within 8 % instead of 10 %", lambda: {"within_10_percent": within(8.0)[0]}),
    ("7/3 H2 per C in the second route only", lambda: M.study_routes(h2_other=7 / 3)),
    ("hydrocarbon counted with 2 carbon atoms", lambda: M.study_carbon(2.0)),
    ("H2/CO2 = 2 in the shift equilibrium", lambda: {"shift_eq_300": M.shift_equilibrium(M.T300, 2.0)}),
    ("inlet roots with the micromol only instead of the factor 3", lambda: M.study_inlet_roots(DRAWN, base=MI)),
    ("sensitivity: H2/CO2 spread of 10 % instead of 5 %", lambda: {**M.study_feed_spread(DRAWN, spread=0.10),
                                                                  "feed_gain_300": M.plug_flow(replace(F3, feed=M.feed_with_ratio(1.10 * M.NOMINAL_RATIO)), 21.4)[0, 0] - B["X_factor3_300"]}),
    ("inlet refit with the factor 3 already in", lambda: M.study_inlet_refit(CURVES, F3)),
    ("Table K.18 taken as printed: a of the direct reaction 90 and its constant at 330 °C 19.7e-9",
     lambda: M.study_table_differences(k18={"a": (65.0, 33.0, 90.0), "k": {**M.TABLE_K18["k"], 330: (2.50e-7, 4.27e-7, 19.7e-9)}})),
    ("Table 4 with the water constant a of the direct reaction as in Table K.18",
     lambda: M.study_table_differences(table4={**M.TABLE4, "a": (65.0, 33.0, 60.0)})),
    ("inlet pairs per run with the factor 3 already in", lambda: M.study_inlet_pairs(NODES, F3)),
    ("the two readings exchanged at 330 °C", lambda: M.study_gap330(DRAWN[330], high=MI, low=F3)),
    ("excess over the measured value computed with the micromol only", lambda: M.study_excess(MEASURED, reading=MI)),
    ("pair of constants with both multipliers left at 1", lambda: M.study_pair(CURVES, 1.0, 1.0)),
    ("factor 3 put into the reading without the factor, test without the direct reaction", lambda: M.study_direct(micromol=F3)),
    ("reading error of Fig. 7 taken as zero", lambda: {"beyond_10_least_moved": min(r[2] for r in beyond(err={300: 0.0, 330: 0.0, 360: 0.0}))}),
    ("agreement counted within 12 % instead of 15 %", lambda: {"within_15_percent": within(12.0)[0]}),
    ("multiplier for the end of Fig. 3 taken to return the measured value", lambda: {"ft_mult_fig3_300": M.ft_multiplier_for(MEASURED[300], M.T300, tau=_end.tau_g_s_per_cm3)}),
]
claims.define_rows([r for r, _ in ROWS])
BREAK = []
for row, run in ROWS:
    D = run()
    for name, _, _ in SPEC:
        if name in D:
            BREAK.append((row, name, float(D[name]), claims.breaks(row, name, float(D[name]))))

# %%
print(f"{'injected defect or competing reading':<58} {'failed':>6}  examples (claim: value with the defect)")
for r, _ in ROWS:
    hit = [(m, x) for q, m, x, c in BREAK if q == r and c]
    print(f"{r:<58} {len(hit):6d}  " + "; ".join(f"{m}: {x:.4g}" for m, x in hit[:3]))
_caught = {m for _, m, _, c in BREAK if c}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# **What the page does not claim.** That the authors worked in micromol, or why the printed table and the drawn curves differ. That the factor
# is exactly 3. Which reading is right at 360 °C, or which of the two printed sources is wrong. That no direct reaction exists. That
# dispersion explains the distance to the data. That the constants hold for another catalyst, pressure or H2/CO2 ratio.
#
# **Other texts.** Read for this page were the paper; the thesis of Iglesias González (2015, all lines that name Riedel); the article and supporting information of Brübach et al. (2022); and the modelling part of Willauer et al. (2013, pp. 59 to 62). The article of Brübach et al. writes that the model "can
# reproduce the data satisfactorily but strongly suffers from statistically ill behaved parameters" (p. 1651). That is about a refit of the
# form of the model, without the direct reaction, to their own data (p. S-9; in Table S5 every $k$, $a$ and $b$ has a confidence interval
# above 100 %), not about Table 4 of 2001. Brübach et al. write that Willauer et al. "omitted the kinetic expression for the DH reaction and adapted the model
# and most of the parameters to simulate their experimental data" and that Panzone et al. "adopted the Riedel model" (p. 1645).
#
# Willauer et al. (2013, Table 2, p. 61) take the activation energies, $a$, $b$ and the $k_0$ of the shift from the paper; they print the latter as $1.51\times10^7$, the number of
# Table 4, in mol/s. With the $k_0$ of the paper for the Fischer-Tropsch reaction their model gave too much hydrocarbon, so they fitted it to their own measurements at 300 °C on a K/Mn/Fe
# catalyst: $1.29\times10^3$, "five orders of magnitude smaller than that reported by Riedel et al.", which they call "somewhat surprising", because the
# CO2 conversion and the selectivities and yields of CO and C2 to C5+ that they measured are higher than those of Riedel et al. at similar space velocity, temperature and pressure. They name differences between the catalysts as a possible reason. This is no test of the readings on this page: the catalyst is another
# one, the shift constant was not changed, and the printed unit differs.
#
# Riedel's dissertation (2002) and Panzone et al. could not be read, so this page does not say which constants they used or in which unit. Crossref lists no correction to the paper (30 December 2026).

# %% [markdown]
# ## What pymrm adds
#
# Nothing to the message: the plug-flow bed is an initial value problem that SciPy integrates. pymrm solves the bed with axial dispersion of
# R6, which the paper does not have: `construct_convflux_upwind`, `construct_grad` and `construct_div` on six component flows, `NumJac` and
# `newton`. `checks.observed_orders` reads the grid study and `checks.find_roots` finds the crossings and multipliers. The comparison of the readings with the drawn curves, the limit at 330 and
# 360 °C and the dispersion estimate are worked out on this page; the rate laws, the constants and the definition of a rate per formula unit are the paper's.

# %%
_k = M.FACTOR3.k(M.T300)
_k0 = [m * M.MICROMOL.unit * k for m, k in zip(M.FACTOR3.mult, M.TABLE4["k0"])]
SHORT = {t: g.X_measured_percent.iloc[0] / 100 * M.unit_check()["fed"]
         / (M.unit_check(1e-6)["inlet"] * M.MICROMOL.k(273.15 + t)[0] / M.MICROMOL.k(M.T300)[0])
         for t, g in FIG["fig7"].groupby("T_C")}                 # first run of each temperature
display(Text(
    "## Reuse\n\n"
    f"- **At 300 °C, 1 MPa and H2/CO2 = 3** use $k_0$ = {_k0[0]:.1f}, {_k0[1]:.0f} and {_k0[2]:.3g} mol/(s g MPa) for the shift, Fischer-Tropsch and direct reactions, per carbon atom, "
    f"with the printed activation energies, $a$ and $b$. At 300 °C they are {_k[0]:.3g}, {_k[1]:.3g} and {_k[2]:.3g}. **Test your code:** the feed of this page must give {B['X_factor3_300']:.2f} % "
    "conversion at 21.4 g s/cm³ (2 H2 per carbon atom in Fischer-Tropsch). "
    f"The Fischer-Tropsch and direct values contain the factor 3. If your simulator writes these two reactions per molecule C3H6 (3 CO + 6 H2, 3 CO2 + 9 H2), "
    f"it multiplies by the three carbon atoms itself: at every temperature enter a third of the constant per carbon atom (at 300 °C {_k0[1] / 3:.0f} and {_k0[2] / 3:.3g}). "
    "At 330 and 360 °C the micromol constants entered undivided would give the same conversions as the factor 3.\n"
    f"- **At 330 and 360 °C do not use the factor 3:** the longest bed would convert {B['excess_factor3_330']:.0f} and {B['excess_factor3_360']:.0f} points more than was measured. "
    f"At 330 °C the factor is nearer to the paper's own calculated value ({B['gap_330_factor3']:.1f} points above it, against {B['gap_330_micromol']:.1f} below it without the factor), "
    "and still above what was measured. "
    f"First choose what you want to return. The paper's own calculated value for the longest bed needs a multiplier of {B['ft_mult_330']:.1f} at 330 °C and {B['ft_mult_360']:.2f} at 360 °C "
    f"on the Fischer-Tropsch constant; the measured value ({MEASURED[330]:.1f} and {MEASURED[360]:.1f} %, DIGITISED) needs {MEASM['ft_mult_330']:.2f} and {MEASM['ft_mult_360']:.2f}. "
    f"At 300 °C the same two multipliers are {B['ft_mult_300']:.1f} and {MEASM['ft_mult_300']:.1f}. Each is fitted to one bed: use it at that temperature only, not in between, "
    "and check the split between CO and hydrocarbons yourself. "
    f"The measured longest bed does not test {MEASM['ft_mult_330']:.2f} and {MEASM['ft_mult_360']:.2f}, because they return it by construction. "
    "Measure at your own conditions before you design with any of these.\n"
    "- **`rates` in `model.py`** returns the three rates in mol/(s g) per carbon atom. The multiplier is a required argument and scales the Fischer-Tropsch and the direct constant alike. The function raises outside 300 to 360 °C, on negative pressures and "
    "on partial pressures above the total (bar instead of MPa, for example), and warns away from 1 MPa or H2/CO2 = 3, and when a multiplier of 2.5 or more is given above 310 °C (the factor 3 was found at 300 °C only).\n"
    "- **Another catalyst** needs its own fit; the paper calls its kinetics a formal description of this one.\n"
    "- **Test a unit before you simulate.** Compare the rate at the inlet composition with the mean rate measured in the shortest bed. In micromol the measured rate is "
    f"{SHORT[300]:.2f}, {SHORT[330]:.2f} and {SHORT[360]:.2f} of the inlet rate at 300, 330 and 360 °C (first run of Fig. 7, taken to be at 0.042 g s/cm³); as printed it is a million times smaller. This finds a wrong unit, not a factor of 3.\n"
    "- **Related pages:** `C2.5` and `C2.21` (printed rate laws for methanol from CO2), `C2.7` (what a Fischer-Tropsch rate counts), `C2.30` (a fitted constant belongs to its reactor equation), "
    "`D3.7` (heat in a Fischer-Tropsch tube), `A2.5` (axial dispersion)."))

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

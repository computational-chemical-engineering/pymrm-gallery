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
# title: "Iveson and Litster's granule growth regime map, tested on all 25 drum runs"
# description: "The map of 1998 sorts granule growth by pore saturation and a deformation number. In the authors' own drum runs, 31 and 60 um glass with the same glycerol content lie close together on it, yet one stays small for 4000 revolutions and the other grows at once."
# categories: [sec:J, tier:T2, data:tier4, phase:gas-liquid-solid]
# date: 2026-12-24
# ---
#
# # Iveson and Litster's granule growth regime map, tested on all 25 drum runs
#
# **Catalog ID:** `J2.10` · **Structures:** none (two algebraic groups) · **Tier:** T2
#
# Fine powders are made into granules by tumbling them with a liquid, the binder, and Iveson and Litster
# (1998) sort how the granules grow on a map with two coordinates: how full of liquid the pores are, and how
# much a granule deforms when it collides (the deformation number De, impact energy over yield stress, the
# stress at which the wet granule gives way). **With the same viscous binder, glycerol at 0.441 mL per mL of
# glass, granules of 31 µm glass stay below 4 mm for 4000 drum revolutions and granules of 60 µm glass reach
# 7 mm in 900, although the map puts both runs in the induction region, where growth starts only after a
# wait: their yield stress is about the same and their pore saturation close (0.76 and 0.74).** The yield
# stress of the 60 µm glass was measured at 0.490 mL/mL, with wide error bars, not at 0.441; with water
# instead of glycerol both powders reach 7 mm or more within 1000 revolutions. In 2001 Iveson and co-workers
# wrote that the map lacks further coordinates, such as binder viscosity, and advise it for binders of similar
# viscosity in the same equipment, which would not have warned here, since binder and drum are the same. So do
# not read the kind of growth of a new powder off the map from another particle size: run a drum test with
# your own size.
#
# If you do place a powder on the map, take coordinates and borders from the same paper: the velocity, a
# factor 2 and the porosity changed in 2001, so that a De of 1998 is 8 times the deformation number of 2001.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J2.10-iveson-litster-growth-regime-map"  # equals the page directory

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
# Imports. pymrm supplies checks.find_roots (in model.py) for one equation; the map itself is algebra.
import re
from dataclasses import replace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v``."""
    display(Markdown(re.sub(r"<<([^<>:]+):([^<>]*)>>", lambda m: format(v[m.group(1)], m.group(2)), text)))


# %% [markdown]
# ## Background
#
# A powder that is tumbled in a drum with a little liquid forms granules, clusters held together by liquid between
# the grains. Iveson and Litster (1998) distinguish these kinds of behaviour:
#
# - **steady growth**: the granules are soft, flatten when they collide, and stick; size rises from the start;
# - **induction**: the granules are strong and hardly deform, so they do not stick until slow compaction has squeezed
#   liquid to their surface; nothing happens for a while, then they grow fast;
# - **nucleation**: small first granules form and stay small;
# - **rapid growth**: so much liquid that they grow fast at once;
# - **crumb**: too weak to hold together.
#
# Their abstract (p. 1510) states the result that this page looks at: "Increasing granule yield stress by decreasing
# particle size and increasing binder viscosity caused the system to move from steady growth to induction behavior as
# predicted by the regime map." They judge their own test as "good agreement" (p. 1515) and call the verification
# "preliminary" (p. 1516). The map is not a rate model: it "does not predict the rate or extent of granule growth"
# (p. 1517). Pages `J2.1`, `J2.4` and `J2.6` solve population balances, which follow how many particles of each size
# there are; this map only says which kind of growth to expect.
#
# Three papers are used, here called by their year:
#
# - **1998**: Iveson and Litster, *AIChE Journal* 44, 1510: the map and the 25 drum runs;
# - **1998a**: Iveson and Litster, *Powder Technology* 99, 234: the yield stresses;
# - **2001**: Iveson, Wauters, Forrest, Litster, Meesters and Scarlett, *Powder Technology* 117, 83: the revised map.

# %% [markdown]
# ## The published model
#
# **Pore saturation** (1998, Eq. 4): the share of the pores that liquid fills when the granule is as compact as it gets,
#
# $$ s_{max} = \frac{w\,\rho_s\,(1-\epsilon_{min})}{\rho_l\,\epsilon_{min}} , $$
#
# with $w$ the mass of liquid per mass of solid, $\rho_s$ and $\rho_l$ the densities, and $\epsilon_{min}$ the lowest porosity.
#
# **Deformation number** (1998, Eq. 6): kinetic energy of the impact over the energy that plastic flow absorbs,
#
# $$ De = \frac{\rho_g U_c^2}{Y_g} , \qquad U_c = \omega D , $$
#
# with $\rho_g$ the granule density, $Y_g$ its dynamic yield stress, $\omega$ and $D$ the speed and diameter of the drum.
#
# **Borders of 1998** (pp. 1515, 1516): rapid growth for $s_{max} > 0.78$; below that, steady growth for
# $0.02 < De < 0.2$, induction for $De < 0.02$ and crumb for $De > 0.2$. Fig. 7 also draws the border of rapid growth as a
# slightly slanted line.
#
# **The map of 2001** (pp. 85 to 95) uses
#
# $$ St_{def} = \frac{\rho_g U_c^2}{2 Y_g} , \qquad U_c = \omega D/2 , $$
#
# because $\omega D$ "is actually twice the wall speed of the drum" with $\omega$ in rad/s (footnote, p. 86). With equal density
# and yield stress, $St_{def} = De/8$: a factor 2 from the definition and 4 from the velocity. The saturation is computed
# with measured porosities of the granules, and the rapid growth regime "was found to be ill-defined and so was removed" (p. 96).
#
# | symbol | code | |
# |---|---|---|
# | $s_{max}$, Eq. 4 | `saturation` | |
# | $\rho_g$ | `granule_density` | wet granule at $\epsilon_{min}$ |
# | $U_c$ of 1998 | `omega_d` | the 2001 velocity is half of it |
# | $De$, $St_{def}$ | `deformation_number`, `stokes_deformation` | |

# %% [markdown]
# ## Parameters and assumptions
#
# | quantity | value | source |
# |---|---|---|
# | glass spheres (ballotini), density | 2450 kg/m³ | 1998, p. 1514 |
# | mean sizes | 60, 31, 19 µm | 1998, Table 1 |
# | wet-tapped porosity (powder tapped down in liquid), same order | 0.373 ± 0.005, 0.367 ± 0.004, 0.382 ± 0.005 | 1998, Table 1 |
# | density of water, glycerol | 997, 1256 kg/m³ | 1998, Table 2 |
# | viscosity of water, glycerol | 0.0011, 1.1 Pa s | 1998, Table 2 |
# | drum | 0.30 m, 30 rpm, up to 4000 revolutions | 1998, pp. 1514, 1515 |
# | pellets for the yield stress | 41 % porosity | 1998, p. 1515 |
#
# How 1998 fills in the coordinates (p. 1515): $U_c = \omega D$; $\epsilon_{min}$ was "not measured", the wet-tapped porosity takes its
# place, which "ignores the influence of binder viscosity and binder content"; the granule density is taken at that
# porosity; the yield stress is that of the 41 % pellets.
#
# CHOSEN by this page: the growth rate of a run, (last size minus 2 mm)/(revolutions at the last sample); names of the points
# in Fig. 7, which prints none (found from their saturation); estimates of the yield stress for runs that Fig. 7 does not
# show; and all limits of the claims, set when planning values were already known.

# %%
# The inputs as numbers live in model.PRINTED; the reference recipe is model.Config().
K = M.PRINTED
CFG = M.Config()
print({k: v for k, v in K.items()})

# %% [markdown]
# ## The data
#
# Yield stresses, growth curves and map points are printed as figures only. They were digitised from the page scans: Figs. 5 to
# 8 of 1998, Fig. 10 of 1998a and Fig. 13 of 2001. Each file has a sidecar with the method and the reading error (sizes ±0.3 mm,
# yield stress and De about ±1.5 %, overlapping symbols worse). **All results below except the saturations rest on these readings.**
#
# - Samples in Fig. 6 were taken from the top of the bed; the paper says they "were not representative (in fact they were biased
#   towards the smaller granules)" but good enough to separate steady growth from induction (p. 1515).
# - Fig. 6d draws the flat 31 µm glycerol series with the filled triangle that the legend gives to 0.490 mL/mL. Fig. 7 has a point at the
#   saturation of 0.417, and the text says that growth stopped at low binder contents, so 0.417 is used here.
# - Not used: the series of Fig. 5 with a surfactant solution, which no drum run used.

# %%
def table(name):
    return load_data(name, page=PAGE)


FIGS = [f"iveson1998-fig{k}.csv" for k in (5, 6, 7, 8)] + ["iveson1998a-fig10.csv", "iveson2001-fig13.csv"]
TAB = M.Tables(*[table(f) for f in FIGS])
for f in FIGS:
    print(cite_data(load_meta(f, page=PAGE)))

# %% [markdown]
# ## PyMRM implementation
#
# There is no balance to discretise, so there are no pymrm operators. `model.py` holds the groups, the tables and one function,
# `study`, that computes every claimed number for one recipe; a break row changes one field of the recipe. `pymrm.checks.find_roots`
# inverts one equation, Eq. 5 of 1998 for the flattening of a cylinder, and refuses a result that is not exactly one root.
#
# Before any result the functions are compared with a table of check values from a second script. The rows for saturation, De and Eq. 5 use other
# forms of the same algebra; the counts on digitised points guard the transcription only. Some rows belong to quantities that this page does not discuss.

# %%
assert_check_values(M.check_rows(TAB), page=PAGE)
R = M.study(TAB, CFG)
RUNS = M.all_runs(TAB, CFG)

# %% [markdown]
# ## Results
#
# ### The two glycerol runs

# %%
COL = {"steady": "#0072B2", "rapid": "#D55E00", "induction": "#009E73", "nucleation": "#7F7F7F", "undecided": "#CC79A7"}
MARK = {"steady": "s", "rapid": "^", "induction": "o", "nucleation": "X", "undecided": "D"}
fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 5.0))
for run, c, ls in (((60, "glycerol", 0.441), "#D55E00", "-"), ((31, "glycerol", 0.441), "#0072B2", "-"),
                   ((60, "water", 0.441), "#D55E00", ":"), ((31, "water", 0.441), "#0072B2", ":")):
    for j, (n, d) in enumerate(TAB.sizes(run)):
        ax.plot(np.r_[0, n], np.r_[M.START_MM, d], ls, color=c, marker="o" if ls == "-" else "^", mfc=c if ls == "-" else "w",
                lw=2.2 if ls == "-" else 1.3, label=f"{run[0]} µm, {run[1]}" if j == 0 else None)
ax.annotate("60 µm grows", (900, 7.0), (1300, 8.0), color="#D55E00", arrowprops={"arrowstyle": "->", "color": "#D55E00"})
ax.annotate("31 µm stays small", (3000, 3.5), (2300, 5.0), color="#0072B2", arrowprops={"arrowstyle": "->", "color": "#0072B2"})
ax.set(xlabel="drum revolutions", ylabel="median granule size, mm", ylim=(0, 13), title="Size at 0.441 mL/mL (Fig. 6 of 1998, digitised)")
ax.legend(loc="upper right")
for r in RUNS:
    g = r["regime"]
    bx.errorbar(r["s"], r["De"], yerr=None if r["drawn"] else [[r["De"] - r["De_lo"]], [r["De_hi"] - r["De"]]], fmt=MARK[g], color=COL[g],
                mfc=COL[g] if r["drawn"] else "w", ms=8, lw=1)
De = np.geomspace(1.5e-3, 0.25, 50)
bx.axvline(K["s_rapid"], color="k", lw=1, ls="--")
bx.plot([0.66, K["s_rapid"]], [K["De_steady"]] * 2, "k--", lw=1)
bx.plot(M.DRAWN_LINE[0] + M.DRAWN_LINE[1] * np.log10(De), De, color="0.6", lw=1)
for run, txt, xy in ((CFG.run_60g, "60 µm\nglycerol", (0.7365, 0.0098)), (CFG.run_31g, "31 µm\nglycerol", (0.757, 0.0021))):
    r = next(q for q in RUNS if q["run"] == run)
    bx.plot(r["s"], r["De"], "o", ms=19, mfc="none", mec="k", mew=1.8)
    bx.annotate(txt, (r["s"], r["De"]), xy, fontsize=10, ha="center", weight="bold")
for x, y, t in ((0.70, 0.10, "steady"), (0.695, 0.0022, "induction"), (0.86, 0.012, "rapid")):
    bx.text(x, y, t, style="italic", color="0.35", fontsize=12)
bx.set(yscale="log", xlim=(0.66, 0.92), ylim=(1.5e-3, 0.25), xlabel="pore saturation $s_{max}$ (wet-tapped)", ylabel="deformation number De (1998)",
       title="All 25 runs on the 1998 map (symbols: observed growth)")
bx.legend(handles=[plt.Line2D([], [], ls="", marker=MARK[g], color=COL[g], ms=8, label=g) for g in COL], loc="upper center",
          bbox_to_anchor=(0.5, -0.13), ncol=5, fontsize=8.5, frameon=False)
fig.tight_layout()
plt.show()

# %%
say("""**Left:** at 0.441 mL/mL with glycerol the 31 µm run has sizes of <<a:.1f>>, 3.4 and <<b:.1f>> mm at 600, 1800 and <<n:.0f>> revolutions; the 60 µm
run reaches <<c:.1f>> mm at <<n6:.0f>>, the same as with water (<<d:.1f>> mm). With water the two 31 µm experiments end at <<e:.1f>> and <<f:.1f>> mm.
**Right:** filled symbols are drawn in Fig. 7 of the paper; open symbols are placed by this page, with a bar for the range of yield stresses.

On the map the two glycerol runs lie at s = <<s31:.3f>> and <<s60:.3f>>. The 60 µm run also lies between the 31 µm runs with 0.417 and 0.441 mL/mL (s = 0.719 and 0.761),
which both stay small. Of the <<k:.0f>> glycerol runs with a clear outcome below s = 0.78, <<kd:.0f>> are drawn as nucleation or induction; the 60 µm run is the other.
So the 31 µm side rests on three runs, the 60 µm side on one, in which five samples rise step by step from 3.5 to 7.0 mm.
The paper itself says that the 60 µm glass "also exhibited steady-growth behavior when granulated with glycerol" (p. 1515); setting the run against the map is this page's.
We found no remark on that contrast in the 1998 or the 2001 paper.""",
    a=R["size_31g_600"], b=R["size_31g_max"], n=R["revs_31g"], c=R["size_60g_900"], n6=R["revs_60g"], d=R["size_60w_900"], e=R["size_31w_least"],
    f=R["size_31w_most"], s31=R["s_31g"], s60=R["s_60g"], k=R["glycerol_low_s"], kd=R["glycerol_delayed"])

# %% [markdown]
# ### How firm is "about the same yield stress"?

# %%
fig, ax = plt.subplots(figsize=(7.2, 4.4))
f10 = TAB.fig10
for (liq, w), c, mk in ((("glycerol", 0.441), "#0072B2", "o"), (("glycerol", 0.490), "#0072B2", "^"), (("water", 0.441), "#D55E00", "o"), (("water", 0.490), "#D55E00", "^")):
    q = f10[(f10.liquid == liq) & np.isclose(f10.binder_mL_per_mL, w)]
    err = np.nan_to_num([q.Y_kPa - q.Y_bar_low, q.Y_bar_high - q.Y_kPa])
    ax.errorbar(q.size_um + (0.4 if w > 0.45 else -0.4), q.Y_kPa, yerr=err, fmt=mk, color=c, mfc=c if w > 0.45 else "w", ms=8, capsize=3, label=f"{liq}, {w:.3f} mL/mL")
ax.axhline(R["Y_needed_60g"], color="k", ls="--", lw=1)
ax.text(33, R["Y_needed_60g"] * 1.07, "60 µm, glycerol, 0.441: steady growth\non the map needs less than this", fontsize=8.5, va="bottom")
ax.set(yscale="log", xlabel="particle size, µm", ylabel="dynamic yield stress, kPa", title="Yield stress of pellets (Fig. 10 of 1998a, digitised)")
ax.legend(fontsize=8, loc="lower left")
plt.show()
src = pd.DataFrame([(n, v, b, M.coords(CFG, CFG.run_60g, v)[1], M.coords(CFG, CFG.run_60g, b)[1]) for n, v, b in M.glycerol_yields(TAB)],
                   columns=["glycerol yield stress taken from", "Y, kPa", "lowest bar, kPa", "De of the 60 µm run", "De at the lowest bar"])
print(src.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

# %%
say("""The yield stress of 60 µm glass is published in 1998a (Fig. 10) for 0.490 mL/mL: <<y60:.0f>> kPa with glycerol, against <<y31:.0f>> kPa for 31 µm, a ratio of <<q:.2f>> with bars
that overlap widely, and <<yw:.1f>> kPa with water, <<qw:.0f>> times less. **At 0.441 mL/mL, the content of the two runs, there is no 60 µm symbol.** The paper found no measurable effect
of particle size with glycerol, calls that "surprising" and "possibly due to the low accuracy when measuring small amounts of deformation" (p. 241).

So the page takes every glycerol yield stress in the two papers from 0.415 mL/mL up. With any of them the 60 µm run has De between <<lo:.4f>> and <<hi:.4f>>, and at the lowest end of any error bar
<<bar:.4f>>, still below 0.02. The run would leave the induction region only with a yield stress below <<need:.0f>> kPa. One bar in Fig. 5 reaches lower: that of 31 µm glass at 0.391 mL/mL,
drier than any drum run, which would give De = <<x:.3f>>.

The two figures of yield stress agree for <<n5:.0f>> of the six symbols that both show (within <<d2:.1f>> %); the sixth, 19 µm with water at 0.490, is drawn <<d1:.0f>> % higher in 1998a than in 1998. The bars also
differ between the papers. The page uses the 1998 value, which also fits the glass points of the 2001 paper below.""",
    y60=R["Y_60g_490"], y31=R["Y_31g_490"], q=R["Y_ratio_60_31_glycerol"], yw=R["Y_60w_490"], qw=R["Y_ratio_glycerol_water_60"], lo=R["De_60g_low"], hi=R["De_60g_high"],
    bar=R["De_60g_bar"], need=R["Y_needed_60g"], x=R["De_60g_bar_0391"], n5=R["fig10_agree"], d2=100 * R["fig10_dev_second"], d1=100 * R["fig10_dev_worst"])

# %% [markdown]
# ### Does growth in units of the particle size remove the difference?
#
# The 2001 paper proposes to divide the growth of a granule by the size of its particles, $G = \Delta D_{gran}/(d_{part} N)$ with $N$ the number of
# significant impacts (Eq. 5, p. 87), and expects $G$ to follow from the position on the map. Impacts were not counted; in one
# drum at one speed, revolutions take their place here.

# %%
say("""| growth of 60 µm over 31 µm, glycerol, 0.441 mL/mL | in mm | in particle sizes |
|---|---|---|
| each run to its last sample (900 and 4000 revolutions) | <<a:.1f>> | <<b:.1f>> |
| both over the first 900 revolutions (31 µm interpolated between 600 and 1800) | <<c:.1f>> | <<d:.1f>> |

Growth per 1000 revolutions is <<g60:.0f>> particle sizes for 60 µm and <<g31:.0f>> for 31 µm. **No: the normalisation divides the ratio by 60/31 and leaves a factor <<d:.1f>> to <<b:.1f>>**; with ±0.3 mm on both sizes the smaller
one is still at least <<low:.1f>>. It also cannot turn a run that stopped growing at about 3 mm into one that grows on.

What differs between the runs is the particle size and what goes with it, pore size for one. Which of these matters is **not established** here: no run varies them one at a time.""",
    a=R["rate_ratio"], b=R["G_ratio"], c=R["rate_ratio_900"], d=R["G_ratio_900"], g60=1000 * R["G_60g"], g31=1000 * R["G_31g"], low=np.floor(10 * R["G_ratio_900_low"]) / 10)

# %% [markdown]
# ### All nine pairs: the same powder and binder content, another liquid
#
# The paper draws from its runs that a more viscous binder shifts a material "from steady growth to induction time behavior" (p. 1517). Nine
# combinations of powder and binder content were run with both liquids. Equal saturation within a pair holds by the paper's own
# assumption that the porosity does not depend on the binder.

# %%
reg = {r["run"]: r for r in RUNS}
rows = [(f"{d} µm", w, reg[d, "water", w]["s"], reg[d, "water", w]["regime"], reg[d, "glycerol", w]["regime"])
        for d in (60, 31, 19) for w in M.RUNS[d, "water"] if (d, "glycerol", w) in reg]
print(pd.DataFrame(rows, columns=["glass", "mL/mL", "s", "with water", "with glycerol"]).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
say("""In <<same:.0f>> of the <<n:.0f>> pairs the liquid does not change the kind of growth, among them all three of 60 µm glass; one is undecided. The change from steady growth to small granules is seen
for 31 µm at 0.417 and 0.441 mL/mL. At 0.466 the same powder goes the other way, from steady to rapid. The 19 µm glass follows no simple rule: at 0.441 it is drawn as nucleation with water and as induction with glycerol.
Each entry is one run or a few, and duplicates differ: with 19 µm and glycerol at 0.441, granules of more than 30 mm appeared after 200, 600 and 900 revolutions in three experiments.""", same=R["pairs_same"], n=R["pairs"])

# %% [markdown]
# ### The 25 runs against the borders of 1998
#
# Rule: rapid growth right of s = 0.78; left of it, steady growth above De = 0.02 and induction below. Nucleation in the induction
# region counts as right, as in the paper, which notes that induction looks like nucleation "if the experiment is stopped before the
# induction time is reached" (p. 1515).

# %%
t = pd.DataFrame([(f"{r['run'][0]} µm {r['run'][1]}", r["run"][2], r["s"], r["De"], "" if r["drawn"] else f"{min(r['De_lo'], r['De_hi']):.4f} to {max(r['De_lo'], r['De_hi']):.4f}",
                   r["regime"], ", ".join(f"{x:.1f}" for x in r["rate"]), "yes" if r["drawn"] else "no", r["verdict"], r["verdict_line"]) for r in RUNS],
                 columns=["run", "mL/mL", "s", "De", "De range", "observed", "mm/1000 rev", "in Fig. 7", "s = 0.78", "drawn line"])
print(t.to_string(index=False, float_format=lambda x: f"{x:.4f}" if x < 0.4 else f"{x:.3f}"))
cuts = (0.77, 0.775, 0.78, 0.783, 0.79)
print("\nruns right of 25 and of the 16 drawn, border in s at", cuts, ":",
      [(M.study(TAB, replace(CFG, s_rapid=c))["map25_right"], M.study(TAB, replace(CFG, s_rapid=c))["map16_right"]) for c in cuts])
cuts = (0.005, 0.01, 0.017, 0.02, 0.026, 0.04)
print("the same, border in De at", cuts, ":",
      [(M.study(TAB, replace(CFG, de_steady=c))["map25_right"], M.study(TAB, replace(CFG, de_steady=c))["map16_right"]) for c in cuts])

# %%
say("""**<<a:.0f>> of the 25 runs fall in the right region with the border s = 0.78, <<b:.0f>> with the slanted line; <<w:.0f>> are wrong and one is undecided.** The wrong ones are the 60 µm glycerol run and 31 µm
with water at 0.466 mL/mL, steady at s = 0.804. The undecided one, 19 µm with glycerol at 0.466, gave 6.9 and 29.9 mm in two samples at 200 revolutions and 4.9 mm at 400. Of the 16 points in
Fig. 7, <<c:.0f>> are right with s = 0.78 and <<d:.0f>> with the line.

Nine of the 25 runs are not in Fig. 7; we found no remark on this in the paper. Of these, <<u:.0f>> agree with the map, one is undecided and one is the 60 µm glycerol run. Two of the nine lie outside the frame of the
figure (s = 0.906), and two more probably do (60 µm with water at 0.441 and 0.515, De about 0.1).

How stable is the count? The reading errors move <<fr:.0f>> of the 16 drawn points across a border. The porosity errors of Table 1 are larger: <<fp:.0f>> of the 25 runs lie within them of s = 0.78. The scan above shows
the count for other borders.""", a=R["map25_right"], b=R["map25_right_line"], w=R["map25_wrong"], c=R["map16_right"], d=R["map16_right_line"], u=R["undrawn_right"],
    fr=R["flips_reading"], fp=R["flips_porosity"])

# %% [markdown]
# ### The same runs in the coordinates of 2001, and what mixing the papers does

# %%
print(f"{'drawn runs with':<28}{'De (1998)':>22}{'De/8 (2001)':>22}")
for g in ("steady", "induction", "nucleation"):
    v = np.array([p["De"] for p in TAB.named7() if p["regime"] == g])
    print(f"{g:<28}{v.min():>12.4f} to {v.max():.4f}{v.min() / R['De_over_St']:>12.5f} to {v.max() / R['De_over_St']:.5f}")
print(f"border steady/induction     {'0.02':>22}{'0.001 to 0.003':>22}")
print("\n", TAB.fig13.to_string(index=False))

# %%
# wet density over the density of the solid from the porosities and binder contents (g/g) of Tables 3 and 4 of 2001
WET = [M.granule_density(w, e, 1.0) for w, e in ((0.08, 0.24), (0.08, 0.29), (0.10, 0.24), (0.10, 0.29), (0.105, 0.29), (0.110, 0.29))]
say("""**Converted properly, the runs keep their place.** The border De = 0.02 becomes <<b:.4f>>, inside the 0.001 to 0.003 that the 2001 paper finds (pp. 93, 94). All four steady runs lie above that band (from
<<st:.4f>>) and both induction runs below it (up to <<ind:.5f>>).

**Mixed, they do not.** Numbers computed by the recipe of 2001 and held against the 1998 border 0.02 put <<m1:.0f>> of <<n1:.0f>> steady runs in the induction region. A De of 1998 held against the band of 2001 puts <<m2:.0f>> of
the <<n2:.0f>> induction and nucleation runs with De below 0.02 in the steady region.

**The saturation borders of 2001 cannot be applied to these runs.** They belong to measured granule porosities, and for the 25 runs only the wet-tapped ones are printed. The two scales do differ: Fig. 13 of 2001 shows four glass points,
and their positions fit 19 µm glass (names inferred here) with a porosity of <<e1:.2f>> to <<e2:.2f>> instead of 0.382. With that, the printed formula returns the four drawn numbers within <<q:.1f>> %.

**A caution about Fig. 13.** For the other two powders, iron ore and chalcopyrite (a copper mineral), the drawn numbers do not follow from the printed definition and the printed drum speeds and yield stresses: they would need granules
at least <<d:.1f>> times as dense as the solid itself. Without the 2 in the definition they would need <<h1:.2f>> to <<h2:.2f>> times the density of the solid, close to the <<w1:.2f>> to <<w2:.2f>> that the printed porosities and binder contents give;
the cause is not established. The highest induction points in the figure, just below the lower end of the band, are chalcopyrite.""",
    b=R["St_border"], st=R["St_steady_min"], ind=R["St_induction_max"], m1=R["mix_steady_lost"], n1=R["mix_steady_total"], m2=R["mix_slow_as_steady"], n2=R["mix_slow_total"],
    e1=R["fig13_eps_min"], e2=R["fig13_eps_max"], q=np.ceil(10 * 100 * max(R["fig13_glass_ratio_max"] - 1, 1 - R["fig13_glass_ratio_min"])) / 10, d=np.floor(10 * R["fig13_density_need_min"]) / 10, h1=R["fig13_density_need_min"] / 2, h2=R["fig13_density_need_max"] / 2, w1=min(WET), w2=max(WET))

# %% [markdown]
# ### The crumb border
#
# The 25 runs contain no crumb. The border De = 0.2 comes from literature data for sands (Fig. 8 of 1998), with a calculated tensile strength in
# the place of the yield stress.

# %%
for b in (0.2, 0.25, 0.26, 0.267, 0.3, 0.4):
    c, n, low = M.crumb_scan(TAB, b)
    print(f"border {b:5.3f}: {c} of {n} marks above it are crumb, {low} crumb below")
say("""The paper says that the crumb results "all lie at the top of the plot" (p. 1516), and they do: none is below 0.2. The reverse does not hold: of the <<n:.0f>> marks above 0.2, <<c:.0f>> are crumb. At the
border drawn in the figure, 0.267, it is 6 of 10 with one crumb mark below. The 2001 paper puts crumb at $St_{def}$ of order 0.1, that is De of order 0.8.""", n=R["marks_above"], c=R["crumb_above"])

# %% [markdown]
# ## Validation
#
# 1. **The recipe returns the drawn points.** Saturation of all 16 points of Fig. 7 from Eq. 4 and Tables 1 and 2 of 1998, and De of the seven whose yield stress is a symbol
#    in Fig. 5. Since the names of the points come from their saturation, the first is a test of a set, not of single points.
# 2. **An independent paper.** The 2001 definition on its own Fig. 13, above.
# 3. **Eq. 5 of 1998**, the flattening of a rigid-plastic cylinder, by `find_roots` against the closed form with the Lambert W function in the check table.

# %%
say("""1. Largest deviation in s: <<s:.4f>>. Ratio of computed to drawn De: <<a:.3f>> to <<b:.3f>>. Read backwards, the points imply a collision velocity of <<u1:.2f>> to <<u2:.2f>> m/s; $\\omega D$ with $\\omega$ in rad/s is 0.94 m/s,
   as the footnote of 2001 says, and the speed of the rim is half of it.
2. Ratio of computed to drawn $St_{def}$ for the four glass points: <<c:.3f>> to <<d:.3f>>.
3. A cylinder that hits a flat plate widens its face by <<e:.0f>> % at De = 0.02 and by <<f:.0f>> % at De = 0.2. For granules De is used "by analogy" (p. 1512).""",
    s=R["s_dev_max"], a=R["De_ratio_min"], b=R["De_ratio_max"], u1=R["U_implied_min"], u2=R["U_implied_max"], c=R["fig13_glass_ratio_min"], d=R["fig13_glass_ratio_max"],
    e=100 * R["area_steady"], f=100 * R["area_crumb"])

# %% [markdown]
# ### Claims and their break table
#
# Each number is registered with its check. Each row of the break table repeats the study with one thing wrong.

# %%
INT = {"fig10_agree", "map25_right", "map25_right_line", "map16_right", "map16_right_line", "map25_wrong", "undrawn_right", "flips_reading", "flips_porosity", "pairs_same",
       "glycerol_delayed", "glycerol_low_s", "mix_steady_lost", "mix_slow_as_steady", "crumb_above", "marks_above", "crumb_below"}
FIXED = {"pairs": "a count of the table of runs", "pairs_undecided": "the run whose samples disagree, named by hand",
         "mix_steady_total": "a count of drawn symbols", "mix_slow_total": "a count of drawn symbols"}
BOUND = {"s_dev_max": (None, 0.002), "De_ratio_min": (0.95, 1.05), "De_ratio_max": (0.95, 1.05), "U_implied_min": (0.90, 0.99), "U_implied_max": (0.90, 0.99),
         "size_31g_max": (None, 4.0), "size_gap_60": (None, 0.6), "De_60g_bar": (None, 0.02), "De_60w_low": (0.02, None), "bars_overlap": (1.0, None),
         "G_ratio_900_low": (1.0, None), "St_steady_min": (0.003, None), "St_induction_max": (None, 0.001),
         "fig13_glass_ratio_min": (0.95, 1.05), "fig13_glass_ratio_max": (0.95, 1.05), "fig13_density_need_min": (1.0, None)}
for name, v in R.items():
    if name in FIXED:
        claims.exact(name, int(v), structural=True, note=FIXED[name])
    elif name in INT:
        claims.exact(name, int(v))
    elif name in BOUND:
        lo, hi = BOUND[name]
        claims.bound(name, float(v), min=lo, max=hi, basis="chosen", note="limit set with the planning values known")
    else:
        claims.value(name, float(v), rtol=0.01)

# %%
pel = dict.fromkeys(K["eps_wet"], K["eps_pellet"])
g31, g60, w31, w60 = CFG.run_31g, CFG.run_60g, CFG.run_31w, CFG.run_60w
ROWS = {
    "dry-tapped porosity": dict(eps=K["eps_dry"]),
    "41 % porosity of the pellets": dict(eps=pel),
    "speed of the rim in De": dict(speed_factor=0.5),
    "De with a factor 1/2": dict(de_factor=0.5),
    "granule density without liquid": dict(wet=False),
    "border of rapid growth at s = 0.79": dict(s_rapid=0.79),
    "border of rapid growth at s = 0.75": dict(s_rapid=0.75),
    "border of rapid growth at a drawn point, s = 0.783": dict(s_rapid=0.783),
    "border of steady growth at De = 0.1": dict(de_steady=0.1),
    "drawn line without its slope": dict(line=(0.8292, 0.0)),
    "crumb border at 0.4": dict(de_crumb=0.4),
    "31 um water run in the place of 31 um glycerol": dict(run_31g=w31),
    "31 um glycerol 0.449 in the place of 0.441": dict(run_31g=(31, "glycerol", 0.449)),
    "31 um glycerol run in the place of 60 um glycerol": dict(run_60g=g31),
    "31 um glycerol run in the place of 60 um water": dict(run_60w=g31),
    "31 um glycerol run in the place of 31 um water": dict(run_31w=g31),
    "yield stress with water for the 60 um glycerol run": dict(y60g_liquid="water"),
    "60 um symbols of Fig. 10 read at half height": dict(y60_factor=0.5),
    "60 um water symbol of Fig. 10 read 10 % high": dict(y60w_factor=1.1),
    "all symbols of Fig. 10 read 10 % high": dict(fig10_factor=1.1),
    "31 um pellets at 0.441 beside 60 um at 0.490": dict(pellet_31=0.441),
    "growth not divided by the particle size": dict(size_31=60.0),
    "31 um glycerol 0.441 read as steady": dict(relabel=((g31, "steady"),)),
    "St_def without its 2": dict(stokes_two=1.0),
    "St_def with its 2 applied twice": dict(stokes_two=4.0),
    "saturations of Fig. 13 (2001) read 0.05 low": dict(s13_shift=-0.05),
    "St_def with omega D": dict(stokes_speed=1.0),
    "powders of 2001 twice as dense": dict(solid_density_factor=2.0),
    "Eq. 5 without its 2": dict(eq5_two=1.0),
}
claims.define_rows(list(ROWS))
hit = {}
for row, change in ROWS.items():
    B = M.study(TAB, replace(CFG, **change))
    hit[row] = [n for n in claims.metrics if n not in FIXED and claims.breaks(row, n, float(B[n]) if n not in INT else int(B[n]))]
for row, names in hit.items():
    print(f"{row:<55}{len(names):3d}  {', '.join(names[:4])}{' ...' if len(names) > 4 else ''}")
print("claims that no row fails:", [n for n in claims.metrics if n not in FIXED and not any(n in v for v in hit.values())] or "none")

# %%
# The numbers typed in the opening, tied to their claims.
claims.says("0.76", "s_31g")
claims.says("0.74", "s_60g")
claims.says("at most 4", "size_31g_max")
claims.says("4000", "revs_31g")
claims.says("900", "revs_60g")
claims.says("7", "size_60g_900")
claims.says("7", "size_60w_900")
claims.says("8", "De_over_St")
print("smallest last size with water, 31 um:", R["size_31w_least"], "mm")

# %% [markdown]
# ## What pymrm adds
#
# Very little. The map is two algebraic groups; `pymrm.checks.find_roots` inverts Eq. 5, and scipy would do it as well. The page is in the gallery because users of
# population balances (`J2.1`, `J2.4`, `J2.6`) meet this map when they choose a mechanism of growth, and because its coordinates are easily mixed up. The papers contain no
# balance equation and no growth kernel, so nothing is solved here.
#
# What the page adds to the papers it read: the two glycerol runs set against the map, the count over all 25 runs, the answer that growth per particle size does not remove the
# difference, and the check of the 2001 figure against its own definition. The limits of the map, binder viscosity among them, are stated by the authors in 2001.

# %% [markdown]
# ## Reuse
#
# `place_on_map` takes the drum speed in rpm and returns both sets of coordinates, each with its own borders. It refuses porosities in per cent, a yield stress
# in kPa, densities in g/mL and a drum that would centrifuge.

# %%
cases = {
    "31 µm glass, water, 0.466, the drum of 1998": dict(rpm=30, diameter=0.30, eps_wet_tapped=0.367, binder_content=0.466, rho_s=2450, rho_l=997, yield_stress=39.5e3),
    "the same powder, drum of 0.60 m at 30 rpm": dict(rpm=30, diameter=0.60, eps_wet_tapped=0.367, binder_content=0.466, rho_s=2450, rho_l=997, yield_stress=39.5e3),
    "chalcopyrite, water, 0.105 g/g (2001)": dict(rpm=20, diameter=0.30, eps_wet_tapped=0.29, binder_content=0.105 * 3796 / 997, rho_s=3796, rho_l=997, yield_stress=300e3, eps_granule=0.29),
}
for name, kw in cases.items():
    a, b = M.place_on_map(**kw).values()
    print(f"{name}: 1998 s = {a['s']:.3f} ({a['s_change']:+.3f} for 0.005 less porosity), De = {a['De']:.4f}; "
          f"2001 s = {'needs the granule porosity' if b['s'] is None else format(b['s'], '.3f')}, St_def = {b['St_def']:.5f}")
print("borders of 1998:", a["borders"], "\nborders of 2001:", b["borders"])
good = cases["31 µm glass, water, 0.466, the drum of 1998"]
for bad in (dict(eps_wet_tapped=36.7), dict(yield_stress=39.5), dict(rho_s=2.45), dict(diameter=30), dict(rpm=0), dict(rpm=100), dict(eps_granule=1.0)):
    try:
        M.place_on_map(**good | bad)
        raise AssertionError(f"accepted {bad}")
    except ValueError as err:
        print(f"refused {bad}: {err}")

# %% [markdown]
# - **Do not carry the kind of growth over from another particle size.** With one binder and one drum, 31 and 60 µm glass behaved differently at nearly the same place on the map. Run a drum
#   test with your own size.
# - **The authors' advice** is to compare powders "with liquid binders of similar viscosities in the same piece of equipment" (2001, p. 96). Follow it, but it would not have warned of the two runs above.
# - **Take coordinates and borders from one paper.** With the borders of 1998: $\omega D$, no factor 2, the wet-tapped porosity of the powder and the yield stress of pellets of about 41 % porosity. With those of 2001:
#   the speed of the rim, the factor 2 and the measured porosity of the granules, which is the better physics; mind the caution about its Fig. 13.
# - **Another drum** is outside what these runs test: one drum at one speed. In the second case above, doubling the diameter at equal rpm multiplies De by 4 by definition; whether the borders stay in place was not tested.
#
# Related pages: `A1.7` and `E2.3` test the borders of other regime maps on data; `J2.1`, `J2.4` and `J2.6` are population balances.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

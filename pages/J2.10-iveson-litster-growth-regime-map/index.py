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
# title: "Iveson and Litster's granule growth regime map, tested on the authors' own drum runs"
# description: "The map of 1998 sorts granule growth by pore saturation and a deformation number. In the authors' own drum runs with glycerol, one run with 60 um glass grows from the start while 31 um glass with nearly the same liquid content stays small for 3000 revolutions, although the map, with an estimated yield stress for the 60 um run, puts both in its induction region."
# categories: [sec:J, tier:T2, data:tier4, phase:gas-liquid-solid]
# date: 2026-12-24
# ---
#
# # Iveson and Litster's granule growth regime map, tested on the authors' own drum runs
#
# **Catalog ID:** `J2.10` · **Structures:** none (two algebraic groups) · **Tier:** T2
#
# Wet powder tumbled in a drum forms granules, and Iveson and Litster (1998) sort how the granules grow on a map with
# two coordinates: how full of liquid the pores are, and how far a granule deforms when it collides. **In their own drum
# runs with glycerol, one run with 60 µm glass grew from the start, to 7 mm in 900 revolutions, while three runs with 31
# µm glass and nearly the same liquid content stayed at 5 mm or less for 3000, although the map puts all four in its
# region of delayed growth.** The place of the 60 µm run is an estimate: the papers read here give neither its yield
# stress, the stress at which a granule gives way, nor the porosity of its granules at this liquid content, but with
# glycerol the authors found no significant effect of particle size on the yield stress. The cause of the difference is
# not established; in 2001 the authors named the size of the pores between the particles among the quantities needed to
# predict the borders of the map. So do not take the kind of growth of your powder from runs with another particle size:
# test the powder itself, more than once and for at least as many revolutions as your process; in a smaller or slower
# drum the test may still miss growth, because the authors expect stronger collisions to turn delayed growth into steady
# growth (1998, p. 1517).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.5"  # replaced by the release tag at publication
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
# - **induction**, or delayed growth: the granules are strong and hardly deform, so they do not stick until slow compaction has squeezed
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
# - **1998**: Iveson and Litster, *AIChE Journal* 44, 1510: the map and drum experiments with 25 formulations (powder,
#   liquid, binder content), called runs below; some formulations were run more than once;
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
# and yield stress, $St_{def} = De/8$: a factor 2 from the definition and 4 from the velocity, the conversion the authors make
# themselves (same footnote: De of 0.3 becomes 0.04). The saturation is computed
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
# | surface mean size (mass mean) | 60 (122), 31 (68), 19 (36) µm | 1998, Table 1 |
# | wet-tapped porosity (powder tapped down in liquid), same order | 0.373 ± 0.005, 0.367 ± 0.004, 0.382 ± 0.005 | 1998, Table 1 |
# | density of water, glycerol | 997, 1256 kg/m³ | 1998, Table 2 |
# | viscosity of water, glycerol | 0.0011, 1.1 Pa s | 1998, Table 2 |
# | drum | 0.30 m, 30 rpm, up to 4000 revolutions | 1998, pp. 1514, 1515 |
# | pellets for the yield stress | 41 % porosity | 1998, p. 1515 |
#
# A sieve or laser size is closer to the mass mean, about twice the number used here.
#
# How 1998 fills in the coordinates (p. 1515): $U_c = \omega D$; $\epsilon_{min}$ was "not measured", the wet-tapped porosity takes its
# place, which "ignores the influence of binder viscosity and binder content"; the granule density is taken at that
# porosity; the yield stress is that of the 41 % pellets.
#
# CHOSEN by this page: the growth rate of a run, (last size minus 2 mm)/(revolutions at the last sample); names of the points
# in Fig. 7, which prints none (found from their saturation); estimates of the yield stress for runs that Fig. 7 does not
# show, described with the table of the runs; and all limits of the claims, set when planning values were already known.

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
#   saturation of 0.417, and the text says that at low binder contents "granules remained as nuclei for the length of the experiment"
#   (p. 1515), so this page takes the series as 0.417.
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
       title="The runs on the 1998 map (symbols: observed growth)")
bx.legend(handles=[plt.Line2D([], [], ls="", marker=MARK[g], color=COL[g], ms=8, label=g) for g in COL], loc="upper center",
          bbox_to_anchor=(0.5, -0.13), ncol=5, fontsize=8.5, frameon=False)
fig.tight_layout()
plt.show()

# %%
X31 = [M.coords(CFG, (31, "glycerol", w), 1.0)[0] for w in CFG.runs_31]
G60 = TAB.sizes(CFG.run_60g)[0][1]
say("""**Left:** at 0.441 mL/mL with glycerol the 31 µm run has sizes of <<a:.1f>>, <<a2:.1f>> and <<b:.1f>> mm at 600, 1800 and <<n:.0f>> revolutions; the 60 µm
run reaches <<c:.1f>> mm at <<n6:.0f>>, the same as with water (<<d:.1f>> mm). With water two experiments with 31 µm glass differ by more than that: at 600 revolutions
one is at <<f:.1f>> mm and the other at <<e1:.1f>>, which reaches <<e:.1f>> mm at 1000. So a difference between two runs at 900 revolutions alone would prove little; what counts
is that three 31 µm glycerol runs stay at 5 mm or less for <<small:.0f>>. A second 60 µm run could still look different.
**Right:** filled symbols are drawn in Fig. 7 of the paper; open symbols are placed by this page, with a bar for the range of yield stresses.

On the map the two glycerol runs lie at s = <<s31:.3f>> and <<s60:.3f>>. The three 31 µm runs have 0.417, 0.441 and 0.449 mL/mL and lie on both sides of the 60 µm run, at
s = <<x1:.3f>>, <<x2:.3f>> and <<x3:.3f>>; the map puts all <<four:.0f>> in the induction region. The one at 0.417 stays small to its last sample at 3000 revolutions; the one at 0.449 is at <<top:.1f>> mm there and
reaches <<g:.1f>> mm at <<ng:.0f>>. Of the <<k:.0f>> glycerol runs with a clear outcome below s = 0.78, <<kd:.0f>> are drawn as nucleation or induction; the 60 µm run is the other. Its <<ns:.0f>> samples
rise step by step from <<g1:.1f>> to <<c:.1f>> mm, but they come from one experiment.

The paper itself sets the two powders side by side (p. 1515): the 60 µm glass "also exhibited steady-growth behavior when granulated with glycerol"; "However, when
granulated with glycerol, the 31-µm ballotini" had "one example of induction-time behavior". It takes this as support for the map, which expects induction more often as the yield stress increases,
"that is, as particle size is decreased and binder viscosity increased"; the same page reports that particle size "had no significant effect when glycerol was used". What this page adds
is the place of the 60 µm run at 0.441 mL/mL on the map: Fig. 7 does not show it.""",
    a=R["size_31g_600"], a2=TAB.sizes(CFG.run_31g)[0][1][1], b=R["size_31g_max"], n=R["revs_31g"], c=R["size_60g_900"], n6=R["revs_60g"], d=R["size_60w_900"], e=R["size_31w_least"],
    e1=R["dup_31w_low"], f=R["dup_31w_high"], small=R["revs_31_small"], s31=R["s_31g"], s60=R["s_60g"], x1=X31[0], x2=X31[1], x3=X31[2], four=R["four_in_induction"], top=R["size_31_3000"],
    g=R["size_449_end"], ng=R["revs_449_end"], k=R["glycerol_low_s"], kd=R["glycerol_delayed"], ns=len(G60), g1=G60[0])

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
ax.text(33, R["Y_needed_60g"] * 1.07, "60 µm, glycerol, 0.441: less than this\nputs the run in the steady region", fontsize=8.5, va="bottom")
ax.set(yscale="log", xlabel="particle size, µm", ylabel="dynamic yield stress, kPa", title="Yield stress of pellets (Fig. 10 of 1998a, digitised)")
ax.legend(fontsize=8, loc="lower left")
plt.show()
src = pd.DataFrame([(n, v, b, M.coords(CFG, CFG.run_60g, v)[1], M.coords(CFG, CFG.run_60g, b)[1]) for n, v, b in M.glycerol_yields(TAB)],
                   columns=["glycerol yield stress taken from", "Y, kPa", "lowest bar, kPa", "De of the 60 µm run", "De at the lowest bar"])
print(src.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

# %%
B10 = {c: {d: TAB.y10(d, "glycerol", 0.490, c) for d in (31, 60)} for c in ("Y_bar_low", "Y_bar_high")}
say("""The yield stress of 60 µm glass is published in 1998a (Fig. 10) for 0.490 mL/mL: <<y60:.0f>> kPa with glycerol, against <<y31:.0f>> kPa for 31 µm, a ratio of <<q:.2f>>; the bars
overlap and allow a ratio of <<q1:.2f>> to <<q2:.1f>>. With water it is <<yw:.1f>> kPa, <<qw:.0f>> times less. **At 0.441 mL/mL, the content of the two runs, there is no 60 µm symbol.** The paper found no measurable effect
of particle size with glycerol, calls that "surprising" and "possibly due to the low accuracy when measuring small amounts of deformation" (p. 241).

So the page takes every glycerol yield stress in the two papers from 0.415 mL/mL up. With any of them the 60 µm run has De between <<lo:.4f>> and <<hi:.4f>>, and at the lowest end of any error bar
<<bar:.4f>>, still below 0.02. Along De the run would leave the induction region only with a yield stress below <<need:.0f>> kPa, <<mar:.1f>> times less than the lower end of the bar measured
for 60 µm glass at 0.490. One bar in Fig. 5 reaches lower: that of 31 µm glass at 0.391 mL/mL, drier than any drum run, which would give De = <<x:.3f>>.

**Along s the margin is smaller.** The 1998 paper did not measure the porosity of the granules; it assumes that of the powder tapped down in liquid. Granules less porous by <<d60:.3f>> (60 µm) or <<d31:.3f>> (31 µm at 0.441 mL/mL; at 0.449 less than the error in Table 1 is enough)
lie beyond s = 0.78, where the map expects rapid growth; that is <<r60:.1f>> and <<r31:.1f>> times the error of the tapped porosity in Table 1.
Real shifts can be larger: the authors expect granules to compact further than a tapped powder (2001, p. 86), and the numbers of 2001 fit granules of 19 µm glass with a porosity of <<e1:.2f>> to <<e2:.2f>> instead of 0.382 (see below).
The borders of 1998 were drawn with the tapped porosity, so a shift that all runs share would move the borders as well; what counts here is a difference between the two powders, and it was not measured. So near a border the answer of the map depends on a porosity that the paper assumes.
A steady 60 µm run would be in the wrong region there too.

The two figures of yield stress agree for <<n5:.0f>> of the six symbols that both show (within <<d2:.1f>> %); the sixth, 19 µm with water at 0.490, is drawn <<d1:.0f>> % higher in 1998a than in 1998. The bars also
differ between the papers. The page uses the 1998 value, which also fits the glass points of the 2001 paper below.""",
    y60=R["Y_60g_490"], y31=R["Y_31g_490"], q=R["Y_ratio_60_31_glycerol"], yw=R["Y_60w_490"], qw=R["Y_ratio_glycerol_water_60"], lo=R["De_60g_low"], hi=R["De_60g_high"],
    q1=B10["Y_bar_low"][60] / B10["Y_bar_high"][31], q2=B10["Y_bar_high"][60] / B10["Y_bar_low"][31], mar=R["Y_margin_60g"], d60=R["eps_drop_60g"], d31=R["eps_drop_31g"],
    e1=R["fig13_eps_min"], e2=R["fig13_eps_max"], r60=R["eps_drop_60g"] / K["eps_err"][60], r31=R["eps_drop_31g"] / K["eps_err"][31], bar=R["De_60g_bar"], need=R["Y_needed_60g"], x=R["De_60g_bar_0391"], n5=R["fig10_agree"], d2=100 * R["fig10_dev_second"], d1=100 * R["fig10_dev_worst"])

# %% [markdown]
# ### Does growth in units of the particle size remove the difference?
#
# The 2001 paper proposes to divide the growth of a granule by the size of its particles, $G = \Delta D_{gran}/(d_{part} N)$ with $N$ the number of
# significant impacts (Eq. 5, p. 87), and expects $G$ to follow from the position on the map. Impacts were not counted; in one
# drum at one speed, revolutions take their place here.

# %%
say("""| growth of 60 µm over 31 µm, glycerol, 0.441 mL/mL | in mm | in particle sizes |
|---|---|---|
| each run to its last sample in the figure (900 and 4000 revolutions; the line of the 60 µm run leaves the frame at 1000) | <<a:.1f>> | <<b:.1f>> |
| both over the first 900 revolutions (31 µm interpolated between 600 and 1800) | <<c:.1f>> | <<d:.1f>> |

Growth per 1000 revolutions is <<g60:.0f>> particle sizes for 60 µm and <<g31:.0f>> for 31 µm. **Not in these runs: the normalisation divides the ratio by 60/31 and leaves a factor <<d:.1f>> to <<b:.1f>>**; with ±0.3 mm on both sizes the smaller
one is still at least <<low:.1f>>, but it is less than the scatter of the duplicates above, a factor <<dup:.1f>>.

What differs between the runs is the particle size and what goes with it. The authors name two ways in which that can matter besides the yield stress: particle size has "variable effects on minimum porosity" (1998, p. 1513),
which would move the true saturation, and the liquid that becomes available in a collision depends on "the size of the pores between the particles in the granules" (2001, p. 95).
Which of these matters is **not established** here: no run varies them one at a time.""",
    a=R["rate_ratio"], b=R["G_ratio"], c=R["rate_ratio_900"], d=R["G_ratio_900"], g60=1000 * R["G_60g"], g31=1000 * R["G_31g"], low=np.floor(10 * R["G_ratio_900_low"]) / 10, dup=R["dup_31w_high"] / R["dup_31w_low"])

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
say("""In <<same:.0f>> of the <<n:.0f>> pairs the liquid does not change the kind of growth, among them all three of 60 µm glass; one is undecided. In <<rap:.0f>> of the <<same:.0f>> both runs lie beyond s = 0.78, where the map expects no change;
the other is 60 µm at 0.441. The change from steady growth to small granules is seen
for 31 µm at 0.417 and 0.441 mL/mL. At 0.466 the same powder goes the other way, from steady to rapid. The 19 µm glass follows no simple rule: at 0.441 it is drawn as nucleation with water and as induction with glycerol.
Each entry is one run or a few, and duplicates differ: with 19 µm and glycerol at 0.441, granules of more than 30 mm appeared after 200, 600 and 900 revolutions in three series, in which each point is a fresh batch.""", same=R["pairs_same"], n=R["pairs"], rap=R["pairs_same_rapid"])

# %% [markdown]
# ### The runs against the borders of 1998
#
# Rule: rapid growth right of s = 0.78; left of it, steady growth above De = 0.02 and induction below. Nucleation in the induction
# region counts as right, as in the paper, which notes that induction looks like nucleation "if the experiment is stopped before the
# induction time is reached" (p. 1515). Fig. 7 also draws a border of nucleation near s = 0.71, which is not scored here.
#
# The kinds of growth are growth rates, "arbitrarily defined" (Table 3 and p. 1515), in mm per 1000 revolutions: nucleation below 1, slow 1 to 5, steady 5 to 25,
# rapid above 25, induction below 5 followed by rapid growth. For the nine runs that Fig. 7 does not show this page calls rapid what grows faster than
# 25 and steady the rest, except the undecided one. Their yield stresses are estimates of this page: with water, 60 µm glass has the value of 1998a at 0.490 mL/mL, carried to the
# binder content with the trend of the finer glass in Fig. 5, and 19 µm glass its value at 0.490; with glycerol, 60 µm glass has the value of 1998a at 0.490, or at 0.441 that of 31 µm glass, and
# 19 µm glass that of 31 µm glass. The ranges follow the readings used for the estimate, not all errors of the measurement. For the 16 drawn runs the kind
# is the one Fig. 7 draws; two of them, 19 µm glass with water at 0.441 and 0.490 mL/mL, would be slow and steady growth by the rate used here.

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
W = {r["run"]: r for r in RUNS}
U19 = TAB.sizes((19, "glycerol", 0.466))[0][1]
say("""<<a:.0f>> of the 25 runs fall in the right region with the border s = 0.78, <<b:.0f>> with the slanted line; <<w:.0f>> are wrong and one is undecided. **The borders come from Fig. 7, which shows <<c0:.0f>> of these runs, so
this count is no independent test**; of the 9 others, <<ur:.0f>> of the <<u:.0f>> right ones are rapid at s of 0.79 or more. The wrong ones are the 60 µm glycerol run and 31 µm
with water at 0.466 mL/mL, steady at s = <<sw:.3f>>. The undecided one, 19 µm with glycerol at 0.466, gave <<h1:.1f>> and <<h2:.1f>> mm in two samples at 200 revolutions and <<h3:.1f>> mm at 400. Of the <<c0:.0f>> points in
Fig. 7, <<c:.0f>> are right with s = 0.78 and <<d:.0f>> with the line.

The 60 µm glycerol run grows by <<g0:.1f>> mm per 1000 revolutions from its start and by <<g1:.1f>> from its first sample on: near the lower limit of steady growth in 1998, well inside it in 2001, where steady growth begins at 1 (Table 5).

Nine of the 25 runs are not in Fig. 7; we found no remark on this in the paper. Of these, <<u:.0f>> agree with the map, one is undecided and one is the 60 µm glycerol run. Two of the nine lie outside the frame of the
figure (s = <<so:.3f>>), one more probably does (60 µm with water at 0.515, De <<d5:.2f>>) and one may (0.441, De <<e1:.2f>> to <<e2:.2f>>); both De are estimates.

How stable is the count? The reading errors move <<fr:.0f>> of the <<c0:.0f>> drawn points across a border. The porosity errors of Table 1 are larger: <<fp:.0f>> of the 25 runs lie within them of s = 0.78. The scan above shows
the count for other borders.""", a=R["map25_right"], b=R["map25_right_line"], w=R["map25_wrong"], c0=sum(r["drawn"] for r in RUNS), c=R["map16_right"], d=R["map16_right_line"], u=R["undrawn_right"],
    ur=R["undrawn_right_rapid"], sw=W[31, "water", 0.466]["s"], h1=U19[1], h2=U19[2], h3=U19[3], g0=R["rate_60g"], g1=R["rate_60g_first"], so=W[60, "water", 0.539]["s"],
    d5=W[60, "water", 0.515]["De"], e1=R["De_60w_low"], e2=R["De_60w_high"], fr=R["flips_reading"], fp=R["flips_porosity"])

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
GLASS = M.glass_2001(TAB)
print(pd.DataFrame([(f"{g['run'][0]} µm {g['run'][1]}, {g['run'][2]:.3f}", g["s"], g["St_def"], g["De_1998"] / g["St_def"], g["observed"], g["region"]) for g in GLASS],
                   columns=["glass point of Fig. 13", "s (2001)", "St_def", "De of 1998 / St_def", "observed", "borders of 2001"]).to_string(index=False, float_format=lambda x: f"{x:.4g}"))
ratio = [g["De_1998"] / g["St_def"] for g in GLASS]
rapid = next(g for g in GLASS if g["observed"] == "rapid")
say("""**Converted properly, the runs keep their place.** The border De = 0.02 becomes <<b:.4f>>, inside the 0.001 to 0.003 that the 2001 paper finds (pp. 93, 94). All four steady runs lie above that band (from
<<st:.4f>>) and both induction runs below it (up to <<ind:.5f>>); one nucleation run falls inside it (<<nuc:.4f>>). For the four glass points that both papers draw, De of 1998 is <<r1:.2f>> to <<r2:.2f>> times St_def, not exactly 8,
because the density changed with the porosity.

**Mixed, they do not.** Numbers computed by the recipe of 2001 and held against the 1998 border 0.02 put <<m1:.0f>> of <<n1:.0f>> steady runs in the induction region. A De of 1998 held against the band of 2001 puts <<m2:.0f>> of
the <<n2:.0f>> induction and nucleation runs with De below 0.02 in the steady region.

**The saturation borders of 2001 can be applied only to the four glass runs in the table.** They belong to measured porosities of the granules. Fig. 13 of 2001 contains "a sub-set of the original data" of 1998 "for which the actual final product
porosity had been experimentally measured" (p. 93); those porosities are in a paper not read here (its Ref. 16). The glass is the 19 µm powder (2001, Table 1); the binder contents are inferred here from the kind of growth, and with them the drawn saturations fit
a porosity of <<e1:.2f>> to <<e2:.2f>> instead of 0.382. With that, the printed formula returns the four drawn St_def within <<q:.1f>> %.
Growth starts between s of 0.8 and 0.9 on the map of 2001, so the borders leave <<und:.0f>> of the four undecided, the nucleation and the induction run. The border drawn in the figure, near 0.83, puts both on its nucleation side: right for the first, not for the second. The authors note the low saturation of this induction run themselves and think of the viscosity of glycerol (p. 94). The steady run is in the right region. The rapid run lies at s = <<sr:.3f>>, just short of the 1.00 above
which the paper reports rapid growth for all. None of the four has 31 or 60 µm glass, so this does not place the two glycerol runs.

**Fig. 13, iron ore and chalcopyrite** (a copper mineral). For these two powders the drawn numbers are about twice (<<o1:.1f>> to <<o2:.1f>> times) what the printed definition gives with the printed speeds and porosities and the peak stresses of Table 3 (slow compression tests, p. 90); the cause is not established.
Halved, they leave the band 0.001 to 0.003 where it is: the highest induction point of the figure would be <<hi:.5f>> and the lowest steady one <<hs:.4f>>.""",
    b=R["St_border"], st=R["St_steady_min"], ind=R["St_induction_max"], nuc=R["St_nucleation_max"], r1=min(ratio), r2=max(ratio), m1=R["mix_steady_lost"], n1=R["mix_steady_total"], m2=R["mix_slow_as_steady"],
    n2=R["mix_slow_total"], e1=R["fig13_eps_min"], e2=R["fig13_eps_max"], q=np.ceil(10 * 100 * max(R["fig13_glass_ratio_max"] - 1, 1 - R["fig13_glass_ratio_min"])) / 10, und=R["glass2001_undecided"], sr=rapid["s"],
    o1=R["fig13_over_min"], o2=R["fig13_over_max"], hi=R["St_halved_induction_max"], hs=R["St_halved_steady_min"])

# %% [markdown]
# ### The crumb border
#
# The 25 runs contain no crumb. The border De = 0.2 comes from literature data for sands (Fig. 8 of 1998), with a calculated tensile strength in
# the place of the yield stress.

# %%
for b in (0.2, 0.25, 0.26, 0.267, 0.3, 0.4):
    c, n, low = M.crumb_scan(TAB, b)
    print(f"border {b:5.3f}: {c} of {n} marks above it are crumb, {low} crumb below")
C267 = M.crumb_scan(TAB, 0.267)
say("""The paper says that the crumb results "all lie at the top of the plot" (p. 1516), and they do: none is below 0.2. The reverse does not hold: of the <<n:.0f>> marks above 0.2, <<c:.0f>> are crumb. At the
border drawn in the figure, 0.267, it is <<c2:.0f>> of <<n2:.0f>>, with <<l2:.0f>> crumb mark just below the line. The 2001 paper puts crumb at $St_{def}$ of order 0.1, that is De of order 0.8.""", n=R["marks_above"], c=R["crumb_above"], c2=C267[0], n2=C267[1], l2=C267[2])

# %% [markdown]
# ## Validation
#
# 1. **The recipe returns the drawn points.** Saturation of all 16 points of Fig. 7 from Eq. 4 and Tables 1 and 2 of 1998, and De of the seven whose yield stress is a symbol
#    in Fig. 5. Since the names of the points come from their saturation, the first is a test of a set, not of single points.
# 2. **The 2001 definition** on the four glass points of its Fig. 13, which are runs of 1998 with the same yield stresses: a test of the factor 2 and of the
#    velocity, not an independent one.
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
       "glycerol_delayed", "glycerol_low_s", "mix_steady_lost", "mix_slow_as_steady", "crumb_above", "marks_above", "pairs_same_rapid", "undrawn_right_rapid",
       "four_in_induction", "glass2001_undecided"}
FIXED = {"pairs": "a count of the table of runs", "mix_steady_total": "a count of drawn symbols", "mix_slow_total": "a count of drawn symbols"}
BOUND = {"s_dev_max": (None, 0.002), "De_ratio_min": (0.95, 1.05), "De_ratio_max": (0.95, 1.05), "U_implied_min": (0.90, 0.99), "U_implied_max": (0.90, 0.99),
         "size_31g_max": (None, 4.0), "size_31_3000": (None, 5.0), "De_60g_bar": (None, 0.02), "Y_margin_60g": (1.0, None),
         "G_ratio_900_low": (1.0, None), "St_steady_min": (0.003, None), "St_induction_max": (None, 0.001),
         "fig13_glass_ratio_min": (0.95, 1.05), "fig13_glass_ratio_max": (0.95, 1.05), "fig13_over_min": (1.5, 2.5), "fig13_over_max": (1.5, 2.5),
         "St_halved_induction_max": (None, 0.001), "St_halved_steady_min": (0.003, None)}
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
    "31 um glycerol 0.454 in the place of 0.449 beside 60 um": dict(runs_31=(0.417, 0.441, 0.454)),
    "31 um glycerol run in the place of 60 um glycerol": dict(run_60g=g31),
    "31 um glycerol run in the place of 60 um water": dict(run_60w=g31),
    "31 um glycerol run in the place of 31 um water": dict(run_31w=g31),
    "yield stress with water for the 60 um glycerol run": dict(y60g_liquid="water"),
    "60 um symbols of Fig. 10 read at half height": dict(y60_factor=0.5),
    "lower end of the 60 um glycerol bar at a quarter of its height": dict(y60_bar_factor=0.25),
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
    "sensitivity: iron ore and chalcopyrite of Fig. 13 doubled, not halved": dict(drawn_factor=2.0),
    "sensitivity: iron ore and chalcopyrite of Fig. 13 at a quarter": dict(drawn_factor=0.25),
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
claims.says("7", "size_60g_900")
claims.says("900", "revs_60g")
claims.says("at most 5", "size_31_3000")
claims.says("3000", "revs_31_small")
claims.says("4", "four_in_induction")

# %% [markdown]
# ## What pymrm adds
#
# Very little. The map is two algebraic groups; `pymrm.checks.find_roots` inverts Eq. 5, and scipy would do it as well. The page is in the gallery because users of
# population balances (`J2.1`, `J2.4`, `J2.6`) meet this map when they choose a mechanism of growth, and because its coordinates are easily mixed up. The papers contain no
# balance equation and no growth kernel, so nothing is solved here.
#
# What the page adds to the papers it read: the place of the 60 µm glycerol run on the map, the count over all 25 runs, the answer that growth per particle size does not remove the
# difference, and the check of the 2001 figure against its own definition. The limits of the map, binder viscosity among them, are stated by the authors in 2001.

# %% [markdown]
# ## Reuse
#
# `place_on_map` takes the drum speed in rpm and returns both sets of coordinates, each with its own borders. It refuses porosities in per cent, a yield stress
# given as less than 1000 (kPa typed for Pa), densities in g/mL and a drum that would centrifuge.
# Give the binder content as volume of liquid per volume of solid (g/g times the density of the solid over that of the liquid); it does not check that.

# %%
cases = {
    "31 µm glass, water, 0.466, the drum of 1998": dict(rpm=30, diameter=0.30, eps_wet_tapped=0.367, binder_content=0.466, rho_s=2450, rho_l=997, yield_stress=39.5e3),
    "the same powder, drum of 0.60 m at 30 rpm": dict(rpm=30, diameter=0.60, eps_wet_tapped=0.367, binder_content=0.466, rho_s=2450, rho_l=997, yield_stress=39.5e3),
    "chalcopyrite, water, 0.105 g/g (2001), porosity of the granules": dict(rpm=20, diameter=0.30, eps_wet_tapped=None, binder_content=0.105 * 3796 / 997, rho_s=3796, rho_l=997, yield_stress=300e3, eps_granule=0.29),
}
for name, kw in cases.items():
    a, b = M.place_on_map(**kw).values()
    first = ("s needs the wet-tapped porosity, which 2001 does not print" if a["s"] is None else
             f"s = {a['s']:.3f} ({a['s_change']:+.3f} for 0.005 less porosity), De = {a['De']:.4f}")
    print(f"{name}: 1998 {first}; "
          f"2001 s = {'needs the granule porosity' if b['s'] is None else format(b['s'], '.3f')}, St_def = {b['St_def']:.5f}")
print("The St_def of chalcopyrite is about half of the drawn one, see Fig. 13 above.")
print("borders of 1998:", a["borders"], "\nborders of 2001:", b["borders"])
good = cases["31 µm glass, water, 0.466, the drum of 1998"]
for bad in (dict(eps_wet_tapped=36.7), dict(yield_stress=39.5), dict(rho_s=2.45), dict(diameter=30), dict(rpm=0), dict(rpm=100), dict(eps_granule=1.0), dict(eps_wet_tapped=None)):
    try:
        M.place_on_map(**good | bad)
        raise AssertionError(f"accepted {bad}")
    except ValueError as err:
        print(f"refused {bad}: {err}")

# %%
P20 = sorted(float(n[np.argmax(d > 20)]) for n, d in TAB.sizes((19, "glycerol", 0.441)))      # first sample above 20 mm
say("""- **Do not carry the kind of growth over from another particle size.** With one binder and one drum, 31 and 60 µm glass behaved differently at nearly the same place on the map.
  Test your own powder, more than once, for at least as many revolutions as the process and, where the drum allows it, at the same collision speed (drum speed times diameter). A drum much smaller than that of the process
  centrifuges before it reaches that speed, and it may need more revolutions, because the number of collisions may go with the distance tumbled (2001, p. 87); such a test can miss growth. Two examples of late growth: 31 µm glass with glycerol at 0.449 mL/mL stayed below 5 mm for <<n:.0f>> revolutions and was at <<g:.0f>> mm at <<ng:.0f>>,
  and three series with 19 µm glass and glycerol at 0.441, in which each point is a fresh batch, passed 20 mm at <<p1:.0f>>, <<p2:.0f>> and <<p3:.0f>> revolutions. A test that stops before that shows small granules only.
- **The authors' advice.** In 1998 they saw in the map the potential to customise formulations "without the need to perform any granulation experiments" (p. 1517). In 2001 they call it a tool to compare powders "with liquid binders of similar viscosities in the same piece of equipment"
  (p. 96); the runs above meet both conditions and still differ. They also write that its parameters cannot all be determined "without prior granulation experience with the given formulation and piece of equipment" (p. 95), so they too ask for experience with the formulation, and with the equipment.
- **Take coordinates and borders from one paper.** With the borders of 1998: $\\omega D$, no factor 2, the wet-tapped porosity of the powder and the yield stress of pellets of about 41 % porosity. With those of 2001:
  the speed of the rim, the factor 2 and the measured porosity of the granules. A De of 1998 is then about <<k:.0f>> times the St_def of 2001.
- **Near a border** a small error of the porosity decides: 0.005 less moves s by the amount printed above.
- **Another drum** is outside what these runs test: one drum at one speed. In the second case above, doubling the diameter at equal rpm multiplies De by 4 by definition; whether the borders stay in place was not tested.

Related pages: `A1.7` and `E2.3` test the borders of other regime maps on data; `J2.1`, `J2.4` and `J2.6` are population balances.""",
    n=R["revs_31_small"], g=R["size_449_end"], ng=R["revs_449_end"], p1=P20[0], p2=P20[1], p3=P20[2], k=R["De_over_St"])

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

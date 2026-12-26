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
# title: "Open-cell foam against a bed of spheres at the same pressure drop"
# description: "How much larger is a bed of spheres than the metal foam it replaces, at equal gas, flow, pressure drop, area per volume and conversion? The foam is better with every correlation, as Giani, Groppi and Tronconi conclude; the packed-bed expressions of their Table 2 give a larger volume ratio than three standard correlations."
# categories: [sec:I, struct:S3, tier:T2, data:tier2]
# date: 2026-12-23
# ---
#
# # Open-cell foam against a bed of spheres at the same pressure drop
#
# **Catalog ID:** `I1.5` · **Structures:** `S3` · **Tier:** T2
#
# Giani, Groppi and Tronconi (2005) measure mass transfer and pressure drop in metal foams used as catalyst supports, and
# compare the foams with honeycombs and packed beds through one index. This page turns the comparison with the packed bed into
# a reactor size: how large is the bed of spheres that does the foam's duty? It then asks how much of the answer
# depends on the packed-bed correlation and on axial dispersion in the bed.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.26.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "I1.5-open-cell-foam-vs-packed-bed"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_convflux_upwind, compute_boundary_values
# and checks.find_roots; here checks.observed_orders.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import observed_orders
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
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
# When a reaction on a catalyst surface is fast, the gas-to-surface mass transfer sets the size of the reactor. A good support
# then has much surface per volume and a high mass-transfer coefficient, at a low pressure drop. Metal foams have
# void fractions near 0.95, beds of spheres near 0.40. The authors oxidise CO on washcoated foams, read the mass-transfer coefficient
# from the conversion plateau after light-off, and measure the pressure drop of the foams separately.
#
# They conclude that foams are "largely superior to packed beds, because of their high voidage" (abstract, p. 4993), and that the
# index of the packed bed is "lower by 1 order of magnitude" (p. 5000). The index is not a reactor size.
# The paper compares reactor sizes for foams and honeycombs (Fig. 15, p. 5000), not for packed beds.

# %% [markdown]
# ## The published model
#
# **Geometry (Eqs. 2 to 7, p. 4996).** The foam is a cubic lattice of cylinders, with cell size $a$ (the pore size) and void
# fraction $\varepsilon$: strut diameter $d_S = a\,[4(1-\varepsilon)/(3\pi)]^{1/2}$ and area per bed volume
# $S_V = 4(1-\varepsilon)/d_S$.
#
# **Reactor (Eq. 9, p. 4997; Eq. 17, p. 4999).** Isothermal plug flow, irreversible reaction, external control:
# $\ln(1-\eta) = -k_m S_V L/u$, with $u$ the superficial velocity and $\eta$ the conversion.
#
# **Foam (Eq. 10, p. 4997; Eqs. 14 to 16, p. 4999).** $Sh = 1.1\,Re^{0.43}Sc^{1/3}$ and $f' = 0.87 + 13.56/Re$, both on $d_S$.
#
# **Index (Eqs. 18 and 19, p. 4999).** With $\Delta P/L = (2f/d)\rho u^2$ for a support of characteristic length $d$,
#
# $$ I = \frac{-\ln(1-\eta)}{\Delta P/(\rho u^2)} = \frac{d\,S_V\,Sh}{2f\,Re\,Sc}. $$
#
# **Packed bed (Table 2, p. 5000).** $d_pS_V = 6(1-\varepsilon)$,
# $2f = \frac{1-\varepsilon}{\varepsilon^3}\left[1.75 + 150\frac{1-\varepsilon}{Re}\right]$ (Ergun, page `A1.1`) and
# $Sh = a\,Re^b Sc^{1/3}$ with $a, b$ = 0.91, 0.49 for $0.01 < Re < 50$ and 0.61, 0.59 for $50 < Re < 1000$. The paper takes these two
# lines from Perry's handbook (ref 33, 7th edition), which was not read for this page. Table 2 gives $d_p$ as the
# characteristic dimension; the paper prints no separate Reynolds number for the two lines. It has a separate symbol, $Re_S$, for
# the Reynolds number on the area (Eq. 12, p. 4998) and does not use it in Table 2.
#
# **Three standard packed-bed lines, for comparison.** All are written here on $d_p$ and the superficial velocity.
#
# | tag | source | line |
# |---|---|---|
# | FB | Froment, De Wilde and Bischoff (2011), Eqs. 3.2.1-6a and 6b, p. 158 | $j_D = 1.66Re^{-0.51}$ ($Re<190$), $0.983Re^{-0.41}$ above, for $\varepsilon = 0.37$ (used here at 0.40) |
# | BSL | Bird, Stewart and Lightfoot (2002), Eqs. 14.5-2 to 14.5-4, p. 441, "shallow packed beds" | $j = 2.19\,Re_a^{-2/3} + 0.78\,Re_a^{-0.381}$, $Re_a = Re/(1-\varepsilon)$ |
# | WF | Wakao and Funazkri (1978), page `A3.4` | $Sh = 2 + 1.1\,Sc^{1/3}Re^{0.6}$ |
#
# with $Sh = j\,Re\,Sc^{1/3}$. Bird et al. print their line for heat transfer and state that an identical formula holds for mass transfer.
#
# **Dispersed bed (the page's addition; the paper has no dispersion).** With $x = z/L$, $N = k_mS_VL/u$ and
# $Pe = uL/(\varepsilon D_{ax})$:
#
# $$ -\frac{1}{Pe}\frac{d^2c}{dx^2} + \frac{dc}{dx} + N c = 0, \qquad c - \frac{1}{Pe}\frac{dc}{dx} = 1 \text{ at } x=0, \qquad
#    \frac{dc}{dx} = 0 \text{ at } x = 1, $$
#
# with Wakao and Funazkri's coefficient $\varepsilon D_{ax}/D = 20 + 0.5\,Sc\,Re$. A transfer correlation belongs with the reactor model that
# was used to extract it from the measurements: that is the message of page `A3.4`. The foam's Eq. 10 was obtained in plug flow,
# Wakao and Funazkri's line with their dispersion. For Table 2, FB and BSL the pages read do not state the model.
#
# | symbol | code |
# |---|---|
# | $Sh$ of foam, of a bed | `sh_foam`, `sh_bed(Re, Sc, line)` |
# | $I$ | `index_foam`, `index_bed` |
# | bed that replaces a foam | `compare(Re, line, dispersed, duty)` |
# | outlet of the dispersed bed | `slip_pymrm`, `slip_closed` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed:** the void fractions 0.95 (foam) and 0.40 (spheres) of Fig. 14, and all correlation constants.
#
# **CHOSEN by the page:**
#
# - Conversion 99 % and $Sc = 0.75$ (CO in air; the paper prints no $Sc$). The foam Reynolds numbers are 10, 20, 30, 50 and 76, which spans the
#   points plotted in Fig. 9.
# - Plug flow for FB and BSL, because their reduction model is not stated on the pages read. The paper itself uses Table 2 in plug flow (Eqs. 17
#   and 19). The sensitivity is given below.
# - Air: Sutherland's viscosity, ideal-gas density at 1 atm, $D_{CO} = 2.00\times10^{-5}(T/298.15)^{1.75}$ m²/s. The volume ratios do not use these laws;
#   they are used for Figs. 8 to 10 only.
#
# **Assumed, as in the paper:** isothermal reactor, one gas, external control.

# %% [markdown]
# ## The data
#
# Table 1 of the paper is typed; Figs. 7, 8, 9, 10 and 14 are DIGITISED (each file has a sidecar). Figs. 11 and 13 (pressure drop) are
# not digitised: the page takes Eq. 16 as printed. The points of Fig. 13 start at a foam Re of about 20 (read by eye), so every value at foam
# Re 10 uses an extrapolated friction factor; the foam curve of Fig. 14 starts near Re 10 too. Fig. 15 has no packed bed.
#
# The packed-bed points are borrowed from page `A3.4`: Fig. 2 of Wakao and Funazkri, water evaporating into a gas, $Sc = 0.6$, $Re$ on $d_p$ and
# the superficial velocity. What that page states about them, and what it means here:
#
# - **They carry a dispersion correction.** They are not the values first published: Wakao and Funazkri raised them with their own
#   dispersion coefficient. It matters here, so the comparison is repeated with the points put back to plug flow.
# - **The extraction is provisional.** Maintainer review of the second pass is pending, and the figure has more symbols than were read.
# - Rows that share a `marker_id` are one symbol: one row per symbol is used. In 16 rows the symbol fit was weak and the first reading is kept.
# - Its calibration check suggests that all $Sh$ may be read about 2.7 % too high, not corrected. This is tested below.
# - The eight original data sets are pooled without labels, so scatter within one set is unknown.
# - Its own scores of the WF line on these points are given in another measure (mean deviations); both use the same 79 symbols.

# %%
DATA = M.load_page_data(load_data, PAGE)
_missing = str(load_meta("wakao-funazkri-1978-fig2.csv", page="A3.4-wakao-funazkri")["missing"])
DRAWN = [int(x) for x in re.search(r"estimated (\d+)-(\d+) drawn", " ".join(_missing.split())).groups()]   # A3.4's estimate
for f in ("giani-2005-table1.csv", "giani-2005-fig8-km.csv", "giani-2005-fig10-lines.csv"):
    print(cite_data(load_meta(f, page=PAGE)).replace("\u2014", "|"))
print(cite_data(load_meta("wakao-funazkri-1978-fig2.csv", page="A3.4-wakao-funazkri")).replace("\u2014", "|"))
print(f"packed-bed symbols: {len(DATA['beds'][0])}, of which {DATA['beds_low_fit']} keep their first reading; "
      f"foam points: {DATA['fig8_n']} in Fig. 8, {len(DATA['fig9'][0])} in Fig. 9")

# %% [markdown]
# ## PyMRM implementation
#
# `slip_pymrm` solves the dispersed bed on a uniform grid with `construct_grad`, `construct_convflux_upwind` and `construct_div`, one linear solve
# per bed, and reads the outlet from `compute_boundary_values`. The boundary conditions use the outward normal: at the inlet
# `{"a": 1/Pe, "b": 1, "d": 1}` is the flux balance, at the outlet `{"a": 1, "b": 0, "d": 0}`. Upwind convection is first order, so
# the outlet value is extrapolated from two grids (400 and 800 cells in the
# checks, 800 and 1600 in the volume table).
#
# `compare` finds the bed. The unknown is the velocity ratio $u_{bed}/u_{foam}$ that gives equal pressure drop. In a dispersed bed the depth is a second
# root inside the first, because $Pe$ grows with the depth. Both use `checks.find_roots` and stop unless there is exactly one root.
#
# Before the first result the page's functions are compared with an independent table. Its volume ratios were computed with dimensions
# and with SciPy's `solve_bvp` for the dispersed bed; the geometry, index and $N$ rows are closed forms and guard the transcription only.

# %%
CHECK = assert_check_values(M.check_table({k: v[:2] for k, v in DATA["table1"].items()}), page=PAGE)
C0 = M.Config()
B = M.run(C0, tuple(M.STUDIES), DATA)
T, NAME = B["table"], {"T2": "Table 2 of the paper", "FB": "Froment et al. (FB)", "BSL": "Bird et al. (BSL)",
                       "WF_disp": "Wakao-Funazkri with its dispersion (WF)", "WF": "WF in plug flow (wrong pairing)",
                       "T2area": "Table 2 constants, Re and Sh on the area"}
COL = {"T2": "#D55E00", "FB": "#0072B2", "BSL": "#009E73", "WF_disp": "#CC79A7", "WF": "#CC79A7", "T2area": "#E69F00"}

# %% [markdown]
# ## Results
#
# ### The message

# %%
say("**Giani, Groppi and Tronconi (2005) conclude that a metal foam carries a fast reaction better than a bed of spheres, because the foam is"
    " so open; here too the foam is better, with every packed-bed correlation tried. This page computes how much larger the bed must be for "
    "the same gas, flow, pressure drop, conversion and surface area per volume. With three standard mass-transfer correlations (two used in "
    "plug flow, one with the axial dispersion it was derived with) the bed needs <<a:.1f>> to <<b:.1f>> times the foam's volume and about "
    "three times its frontal area. The correlation in the paper's Table 2 gives <<e:.1f>> to <<f:.1f>> times the volume of these three, but "
    "it lies below the points for beds of spheres collected by Wakao and Funazkri (1978), so it probably overstates the foam's advantage. The ranges hold for the void fractions of the paper's"
    " foams A to E and its Figure 14, a bed void fraction of 0.40, and foam Reynolds numbers (on the strut diameter) of 20 to 76, where the "
    "paper's pooled data cover both mass transfer and pressure drop.**",
    a=B["foams_V_min"], b=B["foams_V_max"], e=B["foams_ratio_min"], f=B["foams_ratio_max"])
say("The conversion is 99 %; the frontal area is <<c:.1f>> to <<d:.1f>> times the foam's. Equal area per volume is the page's choice: at void"
    " fraction 0.95 it means spheres of <<eq:.0f>> strut diameters. With spheres of <<p:.1f>> to <<q:.1f>> strut diameters the two plug-flow "
    "beds have the foam's volume (void fraction 0.95, foam Re 20 to 76), with <<u:.1f>> to <<w:.1f>> times its front; with smaller spheres they are smaller than the foam.",
    c=B["foams_front_min"], d=B["foams_front_max"], eq=B["dp_equal_sv"], p=B["equal_dp_min"], q=B["equal_dp_max"], u=B["equal_front_min"],
    w=B["equal_front_max"])
say("At foam Re 10 the foam's friction factor is extrapolated (Fig. 13 starts at a Re of about 20). At the void fraction 0.95 of Fig. 14 the bed "
    "there is <<a:.1f>> to <<b:.1f>> times the foam with the standard lines and <<c:.1f>> times with Table 2. For foams A to E the Wakao-Funazkri "
    "bed there has <<A:.2f>>, <<B:.2f>>, <<C:.2f>>, <<D:.2f>> and <<E:.2f>> of the Table 2 volume. Axial dispersion matters in such shallow beds: "
    "at void fraction 0.95, with Wakao and Funazkri's coefficient the bed needs <<g:.2f>> times the transfer units of plug flow at foam Re 20 and "
    "<<h:.2f>> times at Re 76. Table 2's packed-bed line lies below all <<n:d>> points read from Wakao and Funazkri's Figure 2 (<<lo:d>> to "
    "<<hi:d>> are drawn, by the estimate of page `A3.4`), which include their dispersion correction; put back to plug flow the points are on "
    "average <<k:.1f>> to <<l:.1f>> times that line (bed Re 50 and more).",
    a=B["std10_min"], b=B["std10_max"], c=B["V_T2_10"], g=B["N_ratio_20"], h=B["N_ratio_76"], n=B["n3_above"], lo=DRAWN[0], hi=DRAWN[1],
    k=B["back_mean_min"], l=B["back_mean_max"], **B["share10"])

# %% [markdown]
# ### R1. The foams

# %%
say("| foam | $d_S$ printed (mm) | Eq. 5 | $S_V$ printed (1/m) | Eq. 7 |\n|---|---|---|---|---|\n"
    + "\n".join(f"| {s} | {p:.2f} | {q:.4f} | {v:d} | {w:.1f} |" for s, p, q, v, w in B["geometry"])
    + "\n\nFor foams A to E <<n:d>> of 10 printed cells agree with Eqs. 5 and 7 within the rounding of the printed $a$ and $\\varepsilon$. Foam F is stretched "
    "(3.3 mm along the flow, 4.6 mm across, p. 4997). The paper says that the cube is then replaced by a prism (p. 4995) but prints no formula; with the prism written "
    "out by the page, $d_S$ = <<f:.4f>> mm, inside the rounding window <<lo:.4f>> to <<hi:.4f>> mm of the printed 0.80 mm.",
    n=B["c14_cells"], f=B["c14_F_dS"], lo=B["c14_F_lo"], hi=B["c14_F_hi"])

# %% [markdown]
# ### R2. The duty: what is equal and what is not
#
# | equal for foam and bed | different |
# |---|---|
# | gas, temperature, volumetric flow | void fraction (0.95 and 0.40) |
# | conversion (99 %) | velocity, so frontal area |
# | pressure drop over the reactor | depth |
# | area per volume $S_V$, so $d_p = 18\,d_S$ | mass-transfer coefficient |
#
# With $x = u_{bed}/u_{foam}$, equal pressure drop means $x^2 N_{bed}/I_{bed} = N_{foam}/I_{foam}$, and the volume ratio is
# $(N_{bed}/N_{foam})\,(k_{m,foam}/k_{m,bed})$. In plug flow both have $N = -\ln(1-\eta)$, so the ratio depends neither on the conversion nor on the size of the
# struts. The rows of the next table differ in the bed's Sherwood line and, for WF, in the bed's reactor model. Foam and friction are the same in all rows.

# %%
hdr = "| bed line | " + " | ".join(f"foam Re {r:g}" for r in M.RES) + " | share of Table 2 |\n|" + "---|" * (len(M.RES) + 2) + "\n"
rows = []
for t in ("T2", "FB", "BSL", "WF_disp", "WF", "T2area"):
    v = [r["volume"] for r in T[t]]
    s = [a / b["volume"] for a, b in zip(v, T["T2"])]
    rows.append(f"| {NAME[t]} | " + " | ".join(f"{x:.2f}" for x in v) + (" | 1 |" if t == "T2" else f" | {min(s):.2f} to {max(s):.2f} |"))
say("**Bed volume over foam volume**\n\n" + hdr + "\n".join(rows)
    + "\n\nThe three standard rows stay above <<m:.1f>>: the foam wins with each of them. A scan of <<ns:d>> Reynolds numbers from 10 to 76 gives "
    "<<a:.2f>> to <<b:.2f>> for Table 2, <<c:.2f>> to <<d:.2f>> for the three standard rows, and shares from <<e:.3f>> to <<f:.3f>>. "
    "The frontal area of the bed is <<g:.1f>> to <<h:.1f>> times that of the foam with Table 2 and <<i:.1f>> to <<j:.1f>> times with the standard rows. The two lines of Table 2 differ by "
    "<<st:.1f>> % at bed Re 50, so its curve has a small step just below foam Re <<rs:.2f>>, a point that the scan includes.\n\n"
    "Equal area per volume is the page's choice and means spheres of <<eq:.0f>> strut diameters at the void fractions of Fig. 14. Finer spheres "
    "shrink the bed: with spheres of <<p:.1f>> to <<q:.1f>> strut diameters the FB and BSL beds have the foam's volume at the same pressure drop, "
    "with <<u:.1f>> to <<v:.1f>> times its front (foam void fraction 0.95, foam Re 20 to 76).",
    ns=len(M.RE_SCAN), st=100 * (M.sh_table2(50 * (1 - 1e-12), 1.0) / M.sh_table2(50.0, 1.0) - 1), rs=M.RE_STEP,
    eq=B["dp_equal_sv"], p=B["equal_dp_min"], q=B["equal_dp_max"], u=B["equal_front_min"], v=B["equal_front_max"],
    m=np.floor(10 * B["n2_V_min"]) / 10, a=B["scan_T2_min"], b=B["scan_T2_max"], c=B["scan_std_min"], d=B["scan_std_max"],
    e=B["scan_share_min"], f=B["scan_share_max"], g=B["front_T2_min"], h=B["front_T2_max"], i=B["front_std_min"], j=B["front_std_max"])

# %%
fig, ax = plt.subplots(figsize=(7.2, 4.4))
for t in ("T2", "FB", "BSL", "WF_disp"):
    ax.plot(M.RE_SCAN, [r["volume"] for r in B["scan"][t]], color=COL[t], lw=2, label=NAME[t])
    ax.plot(M.RES, [r["volume"] for r in T[t]], "o", color=COL[t], ms=5)
ax.axhline(1, color="0.4", lw=1)
ax.text(11, 1.12, "equal volume", color="0.35", fontsize=9)
ax.set(xscale="log", xlabel="foam Reynolds number (strut diameter)", ylabel="bed volume / foam volume", ylim=(0, 11.5),
       title="Bed that replaces a foam: same pressure drop and area per volume, 99 % conversion")
ax.set_xticks([10, 20, 30, 50, 76], ["10", "20", "30", "50", "76"])
ax.minorticks_off()
ax.legend(fontsize=9)
fig.tight_layout()
plt.show()

# %%
P20 = B["pair_20"]
say("**The pairing matters.** Plug flow for FB and BSL is the page's choice. With Wakao and Funazkri's dispersion added to the bed, FB gives "
    + ", ".join(f"{v:.2f}" for v in P20["FB"]) + " instead of the row above, so up to <<a:.1f>> at foam Re 10. If Table 2's bed gets the same dispersion too "
    "($\\varepsilon D_{ax}/D$ = 20 + 0.5 Sc Re; for an inert tracer the stagnant term is (0.6 to 0.8) $\\varepsilon_b$, page `A3.4`, and the page "
    "takes 0.28, which is 0.7 $\\varepsilon_b$), the shares are <<b:.2f>> to <<c:.2f>>.\n\n"
    "**The CHOSEN inputs matter less, with one exception.** The table was recomputed at the <<n:d>> corners of Sc 0.7 to 0.9, bed void fraction 0.37 to 0.43, foam void fraction 0.93 "
    "to 0.95, foam friction times 0.8 to 1.35 and foam Sherwood number times 0.9 to 1.3. Without the WF bed at foam Re 10 the shares are <<d:.2f>> to <<e:.2f>>. That "
    "one bed, the shallowest with dispersion, runs from <<f:.2f>> to <<g:.2f>>. With only the foam void fraction changed it reaches 0.75 at <<h:.3f>>. "
    "The smallest standard volume ratio at any corner is <<i:.2f>>.\n\n"
    "**Conversion.** The plug-flow rows do not depend on it. The WF row at foam Re 10 is <<j:.2f>> at 90 % and <<k:.2f>> at 99.9 %.\n\n"
    "**Friction at foam Re 10.** With 0.7 or 1.35 times the friction of Eq. 16 the WF volume ratio there is <<l:.1f>> or <<m:.1f>> instead of "
    "<<o:.1f>>.",
    a=np.ceil(10 * B["pair_FB_max"]) / 10, b=B["pair_share_min"], c=B["pair_share_max"], n=B["corner_n"], d=B["corner_rest_min"], e=B["corner_rest_max"],
    f=B["corner_low_min"], g=B["corner_low_max"], h=B["flip_eps_f"], i=B["corner_V_min"], j=B["V_WF_eta0.9_10"], k=B["V_WF_eta0.999_10"], l=B["V_WF_10_ff_low"], m=B["V_WF_10_ff_high"], o=B["V_WF_disp_10"])

# %%
say("**Against the paper's own measure.** Table 2's bed index is lower than the foam's by a factor <<a:.1f>> to <<b:.1f>> at equal Re (10 to 76), in line with "
    "\"1 order of magnitude\". With FB it is <<c:.1f>> to <<d:.1f>> at equal Re. At equal velocity and area per volume (foam Re 10 to 55, where the bed Re reaches the "
    "end of Table 2's range, 1000) FB gives <<e:.1f>> to <<f:.1f>>. So the order of magnitude holds with FB on that basis; at equal Re it is reached only near Re 10. "
    "The smallest factor over both bases is <<g:.2f>> with the three lines used in plug flow, and <<h:.2f>> "
    "if the WF line is put into Eq. 19, which has no dispersion. The index is not a volume ratio: it compares "
    "pressure drops at a given velocity, while the table above lets the bed take a larger front.",
    a=B["idx_sameRe_T2_min"], b=B["idx_sameRe_T2_max"], c=B["idx_sameRe_FB_min"], d=B["idx_sameRe_FB_max"], e=B["idx_sameu_FB_min"],
    f=B["idx_sameu_FB_max"], g=B["c16_three"], h=B["c16_min"])

# %% [markdown]
# ### R3. The bed lines against measured points

# %%
fig, ax = plt.subplots(figsize=(7.2, 4.6))
Re, Sh = DATA["beds"]
ax.plot(Re, Sh, "o", color="0.45", mfc="none", ms=5, label="Wakao and Funazkri, Fig. 2 (DIGITISED)")
rr = np.geomspace(4, 1000, 300)
for t, l_, ls in (("T2", "T2", "-"), ("FB", "FB", "-"), ("BSL", "BSL", "-"), ("WF", "WF", "-"), ("T2area", "T2area", "--")):
    ax.plot(rr, M.sh_bed(rr, 0.6, l_), ls, color=COL[t], lw=1.8,
            label={"WF": "Wakao-Funazkri (WF)"}.get(t, NAME[t]))
ax.plot(rr, M.sh_sphere(rr, 0.6), ":", color="k", lw=1.5, label="one sphere alone (Ranz-Marshall)")
ax.set(xscale="log", yscale="log", xlabel="Re on the sphere diameter", ylabel="Sh", title="Packed-bed lines and gas-phase points, Sc = 0.6")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
S = B["score"]
say("| line | measured / line, geometric mean | rms of ln(measured / line) | points above the line |\n|---|---|---|---|\n"
    + "\n".join(f"| {'Wakao-Funazkri (WF)' if t == 'WF' else NAME[t]} | {S[t][0]:.2f} | {S[t][1]:.3f} | {S[t][2]} of {B['n_points']} |" for t in ("T2", "FB", "BSL", "WF", "T2area"))
    + "\n\nTable 2's line, read on $d_p$ as the paper uses it, lies below all <<n:d>> points; the closest is <<m:.3f>> times the line. If all $Sh$ were read 2.7 % too high, it "
    "would still be <<m2:.3f>> times. WF and these points come from the same paper, so its score is no independent test.",
    n=B["n_points"], m=B["n3_least"], m2=B["n3_least"] / 1.027)
say("**The points carry a correction.** Put back to plug flow, for beds of 1, 2, 5 and 10 particles (the depths are not known), the <<n:d>> points with Re of 50 and more are on average "
    "above Table 2, <<c:d>> to <<d:d>> of them one by one. Over all <<nn:d>> points it is <<e:d>> to <<f:d>>. So part of the gap is the correction, and the word "
    "\"all\" holds for the points as Wakao and Funazkri give them.\n\n"
    "The lines used in plug flow here (Table 2, FB, BSL) should be compared with the points put back to plug flow. Re 50 is taken because the "
    "beds of this page run at a bed Re of about 50 and more (<<r0:.0f>> to <<r1:.0f>>). On average the points from Re 50 up are then <<a:.2f>> to "
    "<<b:.2f>> times Table 2, <<p:.2f>> to <<q:.2f>> times FB and <<r:.2f>> to <<s:.2f>> times BSL (<<t:.2f>> to <<u:.2f>> times Table 2 with Re and Sh "
    "on the area). For the <<nl:d>> points below Re 50 the factor on Table 2 is <<v:.2f>> to <<w:.2f>>, so those do not decide.",
    n=B["back_n"], a=B["back_mean_min"], b=B["back_mean_max"], c=B["back_above_min"], d=B["back_above_max"], e=B["back_all_min"], f=B["back_all_max"], nn=B["n_points"], r0=B["bed_re_min"], r1=B["bed_re_max"], p=B["back_FB_min"], q=B["back_FB_max"],
    r=B["back_BSL_min"], s=B["back_BSL_max"], t=B["back_T2area_min"], u=B["back_T2area_max"], nl=B["back_low_n"], v=B["back_low_min"],
    w=B["back_low_max"])
say("**A check without bed data.** Below Re = <<r:.1f>> (Sc 0.75) Table 2 gives a sphere in the bed a lower $Sh$ than the same sphere alone at the same superficial velocity (page `A3.5`).",
    r=B["one_sphere_Re"])
say("**The likely cause is the Reynolds number.** If the two lines of Table 2 were written for $Re = G/(S_V\\mu)$ and a $Sh$ on the length $1/S_V$, then on $d_p$ at $\\varepsilon$ = 0.37 the constants 0.91 and 0.61 "
    "become <<a:.2f>> and <<b:.2f>> and the switch 50 becomes <<c:.0f>>. Froment et al. print 1.66, 0.983 and 190. The one factor $6(1-\\varepsilon)$ brings the two constants to within "
    "about <<d1:.0f>> % and the switch within <<d2:.0f>> % of theirs. The exponents are the same too (in $j_D$, -0.51 and -0.41); the converted constants "
    "lie <<d3:.0f>> to <<d1:.0f>> % above the printed ones. Froment et al. relate their lines to Hougen (1961) and Yoshida et al. (1962), which "
    "were not read. Table 2 read this way gives <<lo:.3f>> to <<hi:.3f>> times the volume ratios of FB. This is not established: the handbook was not read, and the points alone "
    "do not single it out. Table 2's line times one constant fitted to these points (<<k:.2f>>) scores <<s1:.3f>> on them, the area reading <<s2:.3f>>.",
    a=B["conv_low"], b=B["conv_high"], c=B["conv_switch"], d1=B["conv_dev_hi"], d2=np.ceil(B["conv_dev_switch"]), d3=B["conv_dev_lo"], k=S["T2"][0], s1=B["rms_T2_scaled"], s2=S["T2area"][1],
    lo=min(p["volume"] / q["volume"] for p, q in zip(T["T2area"], T["FB"])), hi=max(p["volume"] / q["volume"] for p, q in zip(T["T2area"], T["FB"])))
say("**What the paper draws.** The bed curve of Fig. 14 (DIGITISED, <<n:d>> reads) is <<a:.3f>> to <<b:.3f>> times Table 2 with Re on $d_p$, a constant factor to within <<s:.1f>> %. So the figure "
    "uses the $d_p$ reading. The offset of about 10 % is not explained here.",
    n=B["c15_n"], a=B["c15_lo"], b=B["c15_hi"], s=np.ceil(1000 * (B["c15_spread"] - 1)) / 10)

# %% [markdown]
# ### R4. The dispersed bed

# %%
W = T["WF_disp"]
say("WF bed at 99 % conversion, solved with pymrm (800 and 1600 cells, extrapolated):\n\n| foam Re | bed Re | depth / $d_p$ | Pe | transfer units $N$ | $N$ / plug flow | bed / foam volume |\n|---|---|---|---|---|---|---|\n"
    + "\n".join(f"| {r:g} | {w['Re']:.0f} | {w['depth']:.1f} | {w['Pe']:.1f} | {w['N']:.2f} | {B[f'N_ratio_{r:g}']:.2f} | {w['volume']:.2f} |" for r, w in zip(M.RES, W))
    + "\n\nOver the four rows Table 2, FB, BSL and WF the beds are <<a:.1f>> to <<b:.1f>> particles deep, at bed Re <<c:.0f>> to <<d:.0f>>. "
    "The WF line used in plug flow, against its own derivation, would give <<e:.2f>> instead of <<f:.2f>> at foam Re 10.",
    a=B["depth_min"], b=B["depth_max"], c=B["bed_re_min"], d=B["bed_re_max"], e=B["V_WF_10"], f=B["V_WF_disp_10"])

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
for r, w, c in ((10, W[0], "#0072B2"), (76, W[-1], "#D55E00")):
    x, y, y0, y1 = M.slip_pymrm(w["N"], w["Pe"], 800, profile=True)
    ax[0].plot(np.r_[0, x, 1], np.r_[y0, y, y1], color=c, lw=2, label=f"foam Re {r}: N {w['N']:.2f}, Pe {w['Pe']:.1f}")
    ax[0].plot([0], [1], "o", color="0.3", ms=4)
ax[0].plot(x, np.exp(-np.log(100) * x), "--", color="0.4", label="plug flow, N 4.61")
ax[0].set(yscale="log", xlabel="depth / bed depth", ylabel="CO / feed CO", title="CO in the bed; dot: feed")
ax[0].legend(fontsize=9)
ax[1].plot(M.RE_SCAN, [w["N"] / np.log(100) for w in B["scan"]["WF_disp"]], color=COL["WF_disp"], lw=2)
ax[1].plot(M.RES, [w["N"] / np.log(100) for w in W], "o", color=COL["WF_disp"])
ax[1].set(xlabel="foam Reynolds number", ylabel="transfer units / plug flow", ylim=(1, 1.7), title="Extra transfer units due to dispersion")
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R5. Using the foam correlation: one temperature

# %%
fig, ax = plt.subplots(figsize=(6.6, 4.1))
for s, c in (("E", "#0072B2"), ("D", "#D55E00")):
    q, km = DATA["fig8"][s]
    ax.plot(*DATA["fig10"][s], "-", color=c, lw=2, label=f"foam {s}: line of Fig. 10 (Eq. 10)")
    ax.plot(q, km * DATA["table1"][s][3], "o", color=c, mfc="none", label=f"foam {s}: points of Fig. 8")
ax.set(xlabel="flow at inlet conditions (1e-5 m³/s)", ylabel="$k_m S_V$ (1/s)", title="The paper's line and points, both DIGITISED", ylim=(0, 1050))
ax.legend(fontsize=9)
fig.tight_layout()
plt.show()

# %%
say("The line that the paper draws as Eq. 10 in Fig. 10 lies <<a:.2f>> to <<b:.2f>> times the paper's points for the same foam and abscissa (Fig. 8, <<n:d>> points, foams D and E). With the velocity from the "
    "abscissa and the page's air laws, Eq. 10 gives the drawn lines at gas properties of <<c:.0f>> to <<d:.0f>> K, inside the 300 to 450 °C of the plateaus, although the abscissa is a flow at inlet conditions. The points correspond to "
    "properties at <<e:.0f>> to <<f:.0f>> K. Mixing an inlet velocity with foam-temperature properties, as the drawn line appears to do, gives a $k_m$ above the paper's own points.\n\n"
    "With velocity and properties at one temperature, 350 °C, Eq. 10 gives foam E (6 mm) <<g:.2f>> and <<h:.2f>> transfer units at 3000 and 6000 cm³/min (STP). The points of Fig. 8 give <<i:.2f>> and <<j:.2f>> "
    "(first and fourth point, taking the eight points as 3000 to 10000 cm³/min in equal steps).",
    a=np.floor(100 * B["n5_min"]) / 100, b=np.ceil(100 * B["n5_max"]) / 100, n=B["n5_n"], c=B["line_T_min"], d=B["line_T_max"], e=B["point_T_min"], f=B["point_T_max"],
    g=B["N_eq10_3000"], h=B["N_eq10_6000"], i=B["N_fig8_3000"], j=B["N_fig8_6000"])
say("**Range.** The text gives 10 < Re < 200 for the mass-transfer data (pp. 5000 and 5001). The largest Re in Fig. 9 is <<a:.1f>> (DIGITISED). The largest stated flow over the thickest strut of foams A to E "
    "gives <<b:.0f>> at 300 °C and <<c:.0f>> even at 0 °C, so this page stops at Re 76.\n\n"
    "**Two conversions in the text.** The 96 and 80 % quoted for foam E (p. 4997) are not the plateaus of Fig. 7, about <<d:.1f>> and <<e:.1f>> % "
    "(DIGITISED). Those plateaus are <<n1:.2f>> and <<n2:.2f>> transfer units, while Fig. 8 gives <<i:.2f>> and <<j:.2f>> for the same foam and flows "
    "(<<c1:.0f>> and <<c2:.0f>> %, taking the flows as above). A different flow temperature in Eq. 9 scales both alike and cannot remove this, because "
    "the two ratios differ. Do not refit its exponent from either pair of conversions: the plotted "
    "pair gives <<bx:.2f>> and the quoted pair zero (4 % is the square of 20 %), against 0.43.\n\n"
    "**Isothermal is an assumption.** With rounded values for air and CO (283 kJ/mol, 30.5 J/mol/K, CHOSEN), burning 3 % CO heats the gas by about <<f:.0f>> K if no heat is lost. The paper reports that the temperatures of the thermocouples in the "
    "inlet and outlet section of the foam never differed by more than 25 °C (p. 4997).",
    a=B["c13_fig9"], b=B["c13_300C"], c=B["c13_cold"], d=B["fig7_3000"], e=B["fig7_6000"], f=B["adiabatic_K"], n1=B["N_fig7_3000"], n2=B["N_fig7_6000"], i=B["N_fig8_3000"], j=B["N_fig8_6000"], c1=B["conv_fig8_3000"],
    c2=B["conv_fig8_6000"], bx=B["b_fig7"])

# %% [markdown]
# ## Validation

# %%
say("**pymrm against the closed form.** Danckwerts' closed form solves the same equation exactly (page `A2.1`). $N$ is the value that gives 96 or 80 % (ten cases) or 99 % (the five beds of R4).\n\n"
    "| N | Pe | $1-\\eta$, closed form | extrapolated minus closed | order against closed form, 200-400-800 | self-convergence order |\n|---|---|---|---|---|---|\n"
    + "\n".join(f"| {r[0]:.3f} | {r[1]:.1f} | {r[2]:.4f} | {r[3]:.1e} | {r[4]:.4f}, {r[5]:.4f} | {r[6]:.4f} |" for r in B["routes"])
    + "\n\nThe largest gap is below 3e-5 (here <<a:.1e>>). The window 0.95 to 1.1 was set for the orders against the closed form; they lie between <<b:.4f>> and <<c:.4f>>. "
    "The self-convergence orders need no exact solution and lie between <<d:.4f>> and <<e:.4f>>.",
    a=B["c5_gap"], b=B["c6_order_min"], c=B["c6_order_max"], d=B["c6_self_min"], e=B["c6_self_max"])
_o = observed_orders(lambda n: M.slip_pymrm(W[0]["N"], W[0]["Pe"], n), (200, 400, 800, 1600))
say("On the bed at foam Re 10 `checks.observed_orders` gives " + " and ".join(f"{x:.4f}" for x in _o["orders"]) + " up to 1600 cells.\n\n"
    "**The volume ratio by two routes.** The WF row found with pymrm and with the closed form agrees to below 3e-5 (here <<g:.1e>>). The check table has a third route: dimensions and `solve_bvp`. "
    "The closed-form route agrees with its ten bed rows to below 1e-5 (here <<h:.1e>>), and the pymrm route (800 and 1600 cells) agrees with "
    "its five volume rows to below 1e-5 as well (here <<p:.1e>>); its gap to the closed form falls by a factor <<q:.1f>> when the cells are halved in size.",
    g=B["c5_V_gap"], p=B["c5_V_tab"], q=B["V_gap_factor"], h=max(abs(v) for k, v in CHECK.items() if k.startswith(("V_bed_over_foam_WF_disp", "frontal_bed_over_foam_WF_disp"))))
_c = [M.slip_pymrm(w["N"], w["Pe"], 400, profile=True) for w in W]
_bal = max(abs(1 - q[3] - w["N"] * q[1].mean()) for q, w in zip(_c, W))
say("**Balance.** CO in minus CO out equals the uptake to below 1e-10 (here <<b:.0e>>). This is an identity of the finite-volume scheme and tests the coding only.", b=_bal)
assert _bal < 1e-10

# %% [markdown]
# ### Claims and break table
#
# Every threshold and window was set with the planning values known, so none is a blind test. Two checks can fail only through transcription or data: the count of points above Table 2 and the constant ratio of Fig. 14.
# Each break row injects one defect or one competing reading. Rows that recompute the volume table use the closed form for the dispersed bed, except the inlet row.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [("c5_gap", "bound", dict(max=3e-5, basis=CH, note="1 - eta, Richardson(400, 800) against the closed form, 15 cases")),
        ("c5_V_gap", "bound", dict(max=3e-5, basis=CH, note="volume ratio, pymrm against closed form, 5 beds")),
        ("c6_order_min", "bound", dict(min=0.95, max=1.1, basis="theory", note="first-order upwind, against the closed form")),
        ("c6_order_max", "bound", dict(min=0.95, max=1.1, basis="theory", note="first-order upwind, against the closed form")),
        ("c6_self_min", "value", V(1e-3)), ("c6_self_max", "value", V(1e-3)),
        ("c13_cold", "bound", dict(max=200.0, basis=CH, note="the text's upper Re; foam B, 10000 cm3/min STP, 0 C")),
        ("c13_fig9", "bound", dict(max=100.0, basis=CH, note="DIGITISED Fig. 9, largest Re")),
        ("c13_300C", "value", V(1e-6)), ("c14_cells", "exact", dict(note="of 10 printed cells, foams A to E")),
        ("c14_F_dS", "bound", dict(min=B["c14_F_lo"], max=B["c14_F_hi"], basis=CH, note="mm; rounding window of a, b and eps")),
        ("c15_spread", "bound", dict(max=1.03, basis=CH, note="DIGITISED Fig. 14 over Table 2, max/min; transcription or data check")),
        ("c15_lo", "value", V(1e-3)), ("c15_hi", "value", V(1e-3)),
        ("c16_min", "bound", dict(min=3.0, basis=CH, note="foam index over bed index, four lines, two bases")),
        ("n1_share_min", "bound", dict(min=0.35, max=0.75, basis=CH, note="standard over Table 2 volume ratio, 5 Re, 3 lines, at the void fractions of Fig. 14")),
        ("n1_share_max", "bound", dict(min=0.35, max=0.75, basis=CH, note="the same, largest")),
        ("n2_V_min", "bound", dict(min=2.5, basis=CH, note="smallest standard volume ratio")),
        ("n3_mean", "bound", dict(min=1.7, basis=CH, note="DIGITISED points over Table 2, geometric mean")),
        ("n4_N_ratio", "bound", dict(min=1.4, max=1.8, basis=CH, note="transfer units over plug flow, foam Re 10")),
        ("n5_min", "bound", dict(min=1.2, basis=CH, note="DIGITISED Fig. 10 line over Fig. 8 points")),
        ("foams_share_min", "bound", dict(min=0.35, max=0.75, basis=CH, note="standard over Table 2 volume ratio, foams A to E and Fig. 14, foam Re 20 to 76")),
        ("foams_share_max", "bound", dict(min=0.35, max=0.75, basis=CH, note="the same, largest")),
        ("c5_V_tab", "bound", dict(max=1e-5, basis=CH, note="pymrm volume ratios against the check table, 5 beds")),
        ("back_above_min", "exact", {}), ("back_above_max", "exact", {}), ("back_all_min", "exact", {}), ("back_all_max", "exact", {}),
        ("above_T2area", "exact", {})]
SPEC += [(n, "value", V(1e-3)) for n in
         [f"V_{t}_{r:g}" for t in ("T2", "FB", "BSL", "WF_disp", "WF", "T2area") for r in M.RES]
         + [f"N_ratio_{r:g}" for r in M.RES] + [f"depth_WF_{r:g}" for r in M.RES]
         + ["share_low", "share_high", "scan_T2_min", "scan_T2_max", "scan_std_min", "scan_std_max", "scan_share_min", "scan_share_max", "front_T2_min", "front_T2_max",
            "front_std_min", "front_std_max", "depth_min", "depth_max", "bed_re_min", "bed_re_max", "bed_pe_min", "bed_pe_max",
            "pair_FB_max", "pair_share_min", "pair_share_max", "corner_rest_min", "corner_rest_max", "corner_low_min", "corner_low_max",
            "corner_V_min", "flip_eps_f", "V_WF_eta0.9_10", "V_WF_eta0.999_10", "idx_sameRe_T2_min", "idx_sameRe_T2_max",
            "idx_sameRe_FB_min", "idx_sameRe_FB_max", "idx_sameu_FB_min", "idx_sameu_FB_max", "c16_least", "n3_ratio_mean",
            "n3_least", "mean_FB", "mean_BSL", "mean_WF", "mean_T2area", "rms_T2", "rms_FB", "rms_BSL", "rms_WF", "rms_T2area",
            "back_mean_min", "back_mean_max", "one_sphere_Re", "conv_low", "conv_high", "conv_switch", "n5_lo", "n5_max",
            "line_T_min", "line_T_max", "point_T_min", "point_T_max", "N_eq10_3000", "N_eq10_6000", "N_fig8_3000", "N_fig8_6000",
            "Re_fig9", "Re_cold", "fig7_3000", "fig7_6000", "adiabatic_K",
            "foams_V_min", "foams_V_max", "foams_front_min", "foams_front_max", "foams_ratio_min", "foams_ratio_max",
            "share10_A", "share10_B", "share10_C", "share10_D", "share10_E", "share10_min", "share10_max", "std10_min", "std10_max",
            "equal_dp_min", "equal_dp_max", "equal_front_min", "equal_front_max", "dp_equal_sv", "V_WF_10_ff_low", "V_WF_10_ff_high",
            "V_gap_factor", "back_FB_min", "back_FB_max", "back_BSL_min", "back_BSL_max", "back_T2area_min", "back_T2area_max",
            "back_low_min", "back_low_max", "c16_three", "conv_dev_lo", "conv_dev_hi", "conv_dev_switch",
            "N_fig7_3000", "N_fig7_6000", "conv_fig8_3000", "conv_fig8_6000", "b_fig7"]]
ALIAS = {"share_low": "n1_share_min", "share_high": "n1_share_max", "c16_least": "c16_min", "n3_ratio_mean": "n3_mean",
         "n5_lo": "n5_min", "Re_fig9": "c13_fig9", "Re_cold": "c13_cold"}


def derive(R):
    """Claim values of a result; some verdicts are also published as values."""
    return {**R, **{a: R[b] for a, b in ALIAS.items() if b in R}}


D0 = derive(B)
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(D0[name]), **opt)
    else:
        getattr(claims, kind)(name, float(D0[name]), **opt)
claims.count("n3_above", B["n3_ratios"], 1.0, min_margin=0.05, note="DIGITISED points above Table 2, of 79; transcription or data check");

# %%
D = C0.duty
CL = replace(C0, route="closed")
ROWS = [  # (label, configuration, studies rerun)
    ("Table 2's bed Re and Sh read on the area, 1/SV", replace(CL, duty=replace(D, t2_on_area=True)), ("volume", "foams", "pairing", "data", "index", "corners")),
    ("bed friction without (1 - eps)/eps^3", replace(CL, duty=replace(D, ergun_eps=False)), ("volume", "foams", "spheres", "pairing", "index", "corners")),
    ("no dispersion in the WF bed", replace(CL, duty=replace(D, E0=None)), ("volume", "foams")),
    ("stagnant dispersion term 0.28 instead of 20 (sensitivity)", replace(CL, duty=replace(D, E0=0.28)), ("volume",)),
    ("Sc 0.9 instead of 0.75 (sensitivity)", replace(CL, duty=replace(D, Sc=0.9)), ("volume", "foams", "spheres", "pairing", "index", "flip")),
    ("bed void fraction 0.37 instead of 0.40 (sensitivity)", replace(CL, duty=replace(D, eps_b=0.37)), ("volume", "foams", "spheres", "pairing", "index")),
    ("foam friction doubled (changed input)", replace(CL, duty=replace(D, foam_friction=2.0)), ("volume", "foams", "spheres", "pairing", "index", "flip")),
    ("stagnant dispersion term 40 in the corner scan (changed input)", replace(CL, duty=replace(D, E0=40.0)), ("corners",)),
    ("inlet concentration set to the feed, pymrm route only", replace(C0, inlet="value"), ("volume", "routes")),
    ("numerical diffusion subtracted, pymrm route only", replace(C0, compensate=True), ("routes",)),
    ("area by the packed-bed model, Eq. 8", replace(C0, sv_eq8=True), ("geometry",)),
    ("foam F as a cube", replace(C0, f_cube=True), ("geometry",)),
    ("foam Re on the pore size", replace(C0, re_on_pore=True), ("foam",)),
    ("Fig. 14 compared with the FB line", replace(C0, fig14_line="FB"), ("index",)),
    ("measured Sh 10 % lower", replace(C0, data_factor=0.9), ("data",)),
    ("plug-flow reading with beds of 0.2 and 40 particles (changed input)", replace(C0, data_depths=(0.2, 40)), ("data",)),
    ("sphere comparison at Sc 0.6", replace(C0, sphere_sc=0.6), ("data",)),
    ("Fig. 10 lines recomputed with properties at 465 K (changed input)", replace(C0, line_T=465.0), ("fig10",)),
    ("CO diffusivity 20 % higher (changed input)", replace(C0, d_factor=1.2), ("fig10",)),
    ("foam E 7 mm deep instead of 6 (changed input)", replace(C0, depth=7e-3), ("fig10",)),
    ("Fig. 7 read 1 point low (changed input)", replace(C0, fig7_shift=-1.0), ("foam",)),
    ("heat of combustion 242 kJ/mol (changed input)", replace(C0, dH=242e3), ("foam",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
BREAK, NAMES = [], [s[0] for s in SPEC] + ["n3_above"]
for row, cfg, only in ROWS:
    Db = derive(M.run(cfg, only, DATA))
    for name in NAMES:
        if name in Db and np.isfinite(Db[name]):
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))

# %%
print(f"{'injected defect or competing reading':<58} {'failed':>6}  verdicts it fails (claim: value with the defect)")
VERDICT = {n for n, k, _ in SPEC if k != "value"} | {"n3_above"}
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    show = [h for h in hit if h[0] in VERDICT] or hit
    print(f"{r_:<58} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in show[:4]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(sorted(set(claims.metrics) - _caught)) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# **What the page does not claim.** That the authors misread their handbook: it was not read. That Eq. 10 fails above Re 76: these data do not test it there. That foams beat beds at equal void fraction: Ergun's
# equation at 0.95 is outside its range, and the authors themselves give the high void fraction as the reason. Anything about honeycombs, which the paper finds slightly better than foams on the index (p. 5001).

# %% [markdown]
# ## What pymrm adds
#
# A modest part. The correlations, the index and the plug-flow comparison need a calculator and a root finder. pymrm solves the dispersed bed, which changes the WF row of the table, most at low Re (R4),
# and its `find_roots` guards the nested search. A closed form exists for this linear bed, and the page uses it for the scans and to check the pymrm solution. The paper has no dispersion and no
# bed volume; Wakao and Funazkri's dispersion model and the three correlations are theirs and the textbooks', not this page's.

# %% [markdown]
# ## Reuse
#
# - **Compute the ratio for your own case:** `M.compare(Re, line, dispersed, M.Duty(eta=..., Sc=..., eps_f=..., eps_b=...))` (in `model.py`; `line` is `"T2"`, `"FB"`, `"BSL"` or `"WF"`)
#   returns the volume and frontal-area ratio, the depth and the bed Re. `Re` is the foam's, on the strut diameter. The spheres get the foam's area per volume; `dp_ratio=` sets their
#   diameter in strut diameters instead. Do not carry the factors of this page to other void fractions.
# - **Use a correlation with its reactor model.** Pair `"WF"` with `dispersed=True`.
# - **Look at the returned bed `Re` and `depth`.** Table 2's range ends at bed Re 1000. A bed a few particles deep is at the edge of any continuum model.
# - **Use Eq. 10 with velocity and properties at one temperature,** and inside Re 10 to 76, where the paper shows
#   points for it; `M.compare` also needs Eq. 16, which has points from a Re of about 20.
# - **Related pages:** `A3.4` (the WF line and why it needs its dispersion), `A3.5` (one sphere), `A1.1` (Ergun), `A2.1` (the closed vessel), `I1.3` and `I1.4` (honeycombs).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# title: "Drag from particle-resolved DNS: Beetstra's law against its own data, a later DNS, and a bed"
# description: "Beetstra, van der Hoef and Kuipers fitted one drag law to lattice-Boltzmann results for static random sphere arrays at 35 conditions. This page recovers the drag values from the printed deviation table, sets them beside a later DNS in the same normalisation and a third DNS law, and carries the difference into the force balance of a homogeneously expanded bed. The printed fit band is not the uncertainty a user inherits: from Re of about 200 Beetstra's values lie well above the later simulations of Tang and co-workers, as those authors state, and with this static-array drag they give a lower gas velocity than those simulations do for the same expanded bed. Richardson and Zaki's expansion law gives a higher bed velocity than both at Re up to 100."
# categories: [sec:A, struct:S3, tier:T1, data:tier2, phase:gas-solid]
# date: 2026-12-15
# ---
#
# # Drag from particle-resolved DNS: Beetstra's law against its own data, a later DNS, and a bed
#
# **Catalog ID:** `A1.10` · **Structures:** `S3` (algebraic closures and one scalar force balance; no operator or grid; the only solve is a scalar root per balance (`find_roots`)) · **Tier:** T1
#
# **The drag law that Beetstra, van der Hoef and Kuipers (2007) fitted to simulations of flow through static random sphere arrays follows its own 35 simulated values to within 8.0 % (3.1 % on average), but that is not its uncertainty: from a particle Reynolds number Re of about 200 those values lie above the later simulations of Tang et al. (2015) at all 14 matched conditions, by a factor of 1.5 to 2.1 at Re = 1049.4 (Tang et al. report the disagreement, pages 695 and 696), while near Re = 100 the two agree at 4 of 6. At Re = 200 and solids fractions phi up to 0.5 the third law, of Tenneti et al. (2011), is 0.77 to 1.05 times Tang's data and Beetstra's is 1.12 to 1.41 times them, so Tenneti's law stands closer to Tang's data than Beetstra's does there, except at phi = 0.2 (at this Re Tenneti et al. simulated up to phi = 0.4); at Re = 100 Tenneti's law lies below both, at 0.78 to 0.92 times Tang's data. For given particles in a homogeneously expanded bed with this static-array drag, Beetstra's law gives a lower gas velocity than Tang's data from Re = 200 on, by a factor of up to 1.55 (phi = 0.6, Re = 1000); at Re up to 100 the two differ by 8.7 % or less. Richardson and Zaki's expansion law gives a higher bed velocity than both at all 22 conditions with Re up to 100, by a factor of 1.16 to 1.40 with Schiller and Nauman's or Turton and Levenspiel's drag of a single sphere, and by only 0.8 % to 22 % with White's or Dallavalle's; from Re = 200 on it lies above, between or below them, depending on phi and on the single-sphere law.**
#
# Verdict rules are fixed before the run, with one exception: the single-sphere laws compared in the Richardson and Zaki rule were chosen with the counts known, and R4 gives the outcome for the other choices. The page reports the verdicts and prints threshold distances for the underlying comparisons; "agree" means within three times a chosen uncertainty scale of the log ratio (see Parameters and assumptions). pymrm contributes little (`find_roots`), and the page says so plainly.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.27.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "A1.10-particle-resolved-dns-drag"  # equals the page directory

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
import math
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import find_roots
from gallery_utils import load_data, load_meta, cite_data, assert_check_values, Claims
import closed_form as cf
import studies as SD

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])


def md(text):
    """Render a computed Markdown paragraph."""
    display(Markdown(text))


# %% [markdown]
# ## Background
#
# **What Beetstra et al. did.** Beetstra, van der Hoef and Kuipers (2007) simulated the flow past static random arrays of monodisperse spheres with the lattice-Boltzmann method, at packing fractions phi = 0.1 to 0.6 and particle Reynolds numbers Re from 21.0 to 1049.4, and fitted one drag law, eq. 17, to the result. The simulated drag values are not tabulated; Figures 3 and 4 plot the simulated coefficient alpha times (1 - phi)^2. Table 2 prints, for 35 (phi, Re) cells, the relative deviation of each value from three correlations (eq. 17, Hill-Koch-Ladd's eq. 7, and Wen-Yu or Ergun), so the data can be recovered from the table: that is the first thing this page does.
#
# **The question.** The paper states its precision twice: the data carry an error "on average 2.5%" (p. 494) and the fit stays within "the maximum deviation of the simulation data with Eq. 17 is 8%, where the average deviation is only 3%" (p. 498). A user of eq. 17 in a fluidised-bed model inherits a different uncertainty: how far the law sits from what another fully resolved simulation finds. Two later DNS are on disk: Tang, Peters, Kuipers, Kriebitzsch and van der Hoef (2015) print 66 drag values with their standard deviations (Table 3) in the same normalisation, and Tenneti, Garg and Subramaniam (2011) print a law (eq. 43). Both papers report that they disagree with Beetstra's law at higher Re: Tang et al. find it "in a reasonable agreement with the results at lower Reynolds number of 50 and 100" but "markedly" different at higher Re (p. 695), and Tenneti et al. find a difference of "about 30%" at Re = 200 and of "20%" at 100 (p. 1085). What this page asks is how large the spread is at each matched (phi, Re) when Beetstra's own data points are used, whether it exceeds the scatter, and what it does to the gas velocity that holds a homogeneously expanded bed.
#
# **What is not claimed.** Neither paper is said to be right: Tang et al. and Tenneti et al. attribute under-resolution to the Beetstra simulations, and Beetstra et al. report their own resolution test; the page leaves the cause of the gap open (see What the sources say about resolution). Everything concerns static arrays; nothing here is about moving particles, fluidised-bed experiments or why Richardson-Zaki's index differs from them. The bidisperse part of Beetstra's paper (eq. 18) is not used.

# %% [markdown]
# ## The published model
#
# The drag comparisons use the normalisation of Beetstra's eq. 1, `F = F_d / (3 pi mu d U)`, with `F_d` the drag force on a particle, `F_d = (1 - phi) F_(g->s)` (`F_(g->s)` is the total fluid force), `U` the superficial velocity and `Re = rho_g U d / mu` (eq. 2). Tang's `F_d` is the same quantity (their p. 690). Tenneti's `F` is the total force over `3 pi mu D (1 - phi) |W|` (their eqs. 33 and 35), so `F_Beetstra = (1 - phi) F_Tenneti` with the same Re (their eq. 29).
#
# | item | law | code |
# |---|---|---|
# | Stokes limit, eq. 6 (printed in eqs. 17 and 21) | `F(phi,0) = 10 phi/(1-phi)^2 + (1-phi)^2 (1 + 1.5 sqrt(phi))` | `cf.f_stokes` |
# | Beetstra eq. 16 | `alpha = 0.413/(24(1-phi)^2) [ (1-phi)^-1 + 3 phi (1-phi) + 8.4 Re^-0.343 ] / [ 1 + 10^(3 phi) Re^-((1+4 phi)/2) ]` | `cf.alpha16` |
# | Beetstra eq. 17 (= eq. 21 on p. 499) | `F = F(phi,0) + alpha Re` | `cf.f17` |
# | Hill-Koch-Ladd in this normalisation, eqs. 7 and 8 | `alpha = 0.03365(1-phi) + 0.106 phi(1-phi) + 0.0116/(1-phi)^4 + dF/Re`, `dF = (6 phi - 10 phi^2)/(1-phi)^2` | `cf.alpha7` |
# | Tang et al. eq. 21 | `F = F(phi,0) + [0.11 phi(1+phi) - 0.00456/(1-phi)^4 + (0.169(1-phi) + 0.0644/(1-phi)^4) Re^-0.343] Re` | `cf.f21_tang` |
# | Tenneti et al. eq. 43 | `F_T = F_isol/(1-phi)^3 + 5.81 phi/(1-phi)^3 + 0.48 phi^(1/3)/(1-phi)^4 + phi^3 Re (0.95 + 0.61 phi^3/(1-phi)^2)` | `cf.f43_tenneti` |
# | Single sphere (Beetstra Table 1) | Schiller and Nauman `1 + 0.15 Re^0.687` (below 1000, `0.44 Re/24` above); White `1 + 0.25 Re^0.5/(1+Re^-0.5) + 0.4 Re/24`; Turton and Levenspiel `1 + 0.173 Re^0.657 + (0.413/24) Re/(1 + 16300 Re^-1.09)`; Dallavalle `1 + 0.2624 Re^0.5 + 0.413 Re/24` | `cf.f_sn`, `cf.f_white`, `cf.f_tl`, `cf.f_dallavalle` |
# | Ergun and Wen-Yu rows of Table 2 (Beetstra eqs. 3 to 5 on p. 491 and the Wen-Yu description on p. 492) | `F = (150 phi + 1.75 Re)/(18(1-phi)^2)`; `F = F(0,Re) (1-phi)^-3.7` with Schiller and Nauman, as Beetstra describes Wen and Yu | `cf.f_ergun`, `cf.f_wenyu` |
# | Richardson-Zaki (1954, eqs. 33 to 36 at d/D = 0, reprint page S94) | index 4.65 (Re_t < 0.2), 4.35 Re_t^-0.03 (0.2 to 1), 4.45 Re_t^-0.1 (1 to 500), 2.39 (above 500) | `cf.n_rz` |
#
# **Derived here (labelled "derived here" wherever used).** (G1) A recovered simulation value: `F_sim = F_17/(1 - d)` for the top-row deviation `d = (F_sim - F)/F_sim`. (G4) A homogeneously expanded bed holds when drag plus pressure force balance the buoyant weight, per particle `F_(g->s) = V_p (rho_p - rho_g) g`, that is `F(phi, Re) Re = (1 - phi) Ar/18` with `Ar = rho_g (rho_p - rho_g) g d^3/mu^2`. (G5) Its viscous limit is `Re = (1 - phi)(Ar/18)/F(phi,0)` with Richardson-Zaki index `n0 = 1 - ln F(phi,0)/ln(1 - phi)`; its inertial limit from eq. 16 at Re to infinity is `Re = sqrt((1 - phi)(Ar/18)/alpha_inf)` with `alpha_inf = 0.413/24 (1 + 3 phi (1-phi)^2)/(1-phi)^3` and index `n_inf = 2 - ln(1 + 3 phi (1-phi)^2)/(2 ln(1-phi))`. (G6) A law `F = c Re^s (1-phi)^-beta` gives index `n = (1 + beta)/(1 + s)`: `s = 0` gives `beta = n - 1` and `s = 1` gives `beta = 2n - 1`, the two rules Beetstra prints on p. 492.
#
# **Printed misprints and inconsistencies found.** The Fig. 2 caption (p. 495) gives alpha = 0.2375 + 1.85/Re for eq. 7 at phi = 0.5, which eqs. 7 and 8 as printed do not give (measured below). Page 493 says "phi = 0.4 - 0.9" for the 35 combinations: Table 2 spans phi = 0.1 to 0.6, so 0.4 to 0.9 is the voidage. The Table 2 footnote gives phi < 0.2 for Wen-Yu and phi > 0.2 for Ergun, leaving phi = 0.2 unassigned; the phi = 0.2 entries favour the Wen-Yu interpretation in the page's comparison (measured below). Reference 11 gives the wrong journal for Wen and Yu, and reference 22 gives the wrong volume and page for Richardson and Zaki.

# %% [markdown]
# ## Parameters and assumptions
#
# The constants in the laws come from the sources (the table above). The page labels its own test conditions, thresholds and other choices CHOSEN and gives its reasons.
#
# - **CHOSEN test condition** phi = 0.4, Re = 105: a Table 2 cell next to Tang's (0.4, 100); it gives the check values one point.
# - **CHOSEN near-matching pairs** of Beetstra Re and Tang Re: (105, 100), (210, 200), (1049.4, 1000), the closest in each Re group. **CHOSEN rescaling:** Tang's value is moved to Beetstra's Re by the ratio of a law at the two Re. Eq. 21 is the basis; eq. 17 is the other, and a verdict is only AGREE or DISAGREE when both rescalings give it, else UNDECIDED with both z printed.
# - **CHOSEN uncertainty** `sigma = hypot(0.025, DeltaF/F_d)` of the log ratio: Beetstra's "on average 2.5%" is applied to every cell because no per-cell value is printed, and `DeltaF` is Tang's printed standard deviation. Tang's `DeltaF` is a standard deviation over 10 to 20 configurations. The page uses Beetstra's average error, estimated from scatter across typically 10 to 30 configurations, as a common fractional uncertainty proxy. For Tenneti's law the same 0.025 stands for its printed average deviation of 2.5 % (p. 1089), an average deviation and not an SD. **CHOSEN threshold** `k = 3` on `z = |ln r|/sigma`.
# - **Re is superficial in all three sources** (Beetstra eq. 2, Tang p. 690, Tenneti eq. 29); the interstitial reading is a break row.
# - **CHOSEN expansion hypotheses (G4):** a homogeneous bed, particles at rest on average, and the static-array drag applying to it. **CHOSEN single-sphere law** for Richardson-Zaki's terminal velocity: Schiller and Nauman (the law Tang uses, p. 691, and Tenneti uses in eq. 43, p. 1089); the rule for Richardson-Zaki compares it with White and with Turton and Levenspiel, and Dallavalle, the fourth correlation of Beetstra's Table 1, is reported. Eq. 17 at phi = 0 is not used as a single-sphere law: it is fitted to arrays, and at Re = 1000 it is above all four correlations of Table 1 (R4 prints the factor). **CHOSEN** Richardson-Zaki at d/D = 0 (eqs. 33 to 36).
# - **CHOSEN bracket** `[1e-8, 2000]` is the default for the Re of a bed-balance root. The inertial-limit checks use a larger upper bound (printed under V4 below). Each scan must return exactly one root.
# - **CHOSEN thresholds fixed before the run** (stated with each verdict below) are 0.075 to 0.085 and 0.025 to 0.035 for "8 %" and "3 %"; 3 for the scaled log-ratio `z`; 1.5 and 2.0 for the factor; 7 of 9 for Tenneti; 0.10 in ln of a velocity ratio for "apart" and "together"; 33 of 66 for Richardson-Zaki (its set of single-sphere laws is the exception named above).
#
# There is no discretisation: no grid, no ladder, no observed order and no round-off companion exist on this page, so checklist rule 36 does not apply. The results come from evaluations of printed laws, arithmetic on printed tables, and algebraic root solves.

# %% [markdown]
# ## The data
#
# Two tables are transcribed digit by digit from the page images into `data/*.csv` as strings (read with `dtype=str` for the table-based computations), each with a `.meta.yaml` provenance sidecar. No digitised figure data are used.
#
# - `beetstra-2007-table2.csv`: the three deviation rows of Table 2 (journal page 498) for the 35 cells, three decimals, signs read from the image. The PDF text layer drops minus signs, so the build-time cross-check compared the magnitudes with the text layer; the signs rest on the image.
# - `tang-2015-table3.csv`: Table 3 (journal page 694), `F_d` and `DeltaF` at Re = 50, 100, 200, 500, 800 and 1000 and phi = 0.1 to 0.6, with the digits as printed.
# - `check_values.csv`: values computed by a second route (the plan's own script, numpy and scipy, none of this page's code) at the test condition and named points; the page's functions must reproduce them before the first claim is registered.
#
# **What the sources say about resolution.** Beetstra et al. report a grid test at the densest, fastest case: the difference in alpha between d = 25 and d = 34 lattice spacings "was only 2.2%, which is comparable to the error in the simulation data itself" (p. 495), and note that the phi = 0.60 systems "showed some ordering" (p. 500). Tang et al. write that "BVK drag law is under resolved" at constant resolution for phi from 0.2 to 0.6 (p. 696). Tenneti et al. write of the same constant resolution over Re from 21 to 1000 that "Clearly, the boundary layers cannot be resolved at this resolution" (p. 1074) and that the results "might not be grid independent" (p. 1085); they also find that their own simulations in a setup that is not Galilean invariant are "in excellent agreement with the BVK drag correlation" (p. 1085). The page quotes all three and names no cause of its own. All three concern static arrays: Beetstra et al. stress that the relation "is for static arrays of spheres, whereas in many practical applications the particles are moving about" (p. 501). Tenneti et al. tabulate no per-cell drag values, so their law enters only as an equation. They note that Beetstra et al. subtracted "the contribution of mean pressure gradient" from the force (p. 1079), which gives the factor 1 - phi. Beetstra et al. evaluated alpha with "the raw simulation data" for F(phi, 0) "and not expression (6)" (p. 495), while eq. 17 adds that alpha to eq. 6. For the data of Figure 5 the paper prints "F(phi, Re) = F(phi, 0) + alpha Re, with F(phi, 0) given by Eq. 6" (p. 496). The page does not size the difference between the two choices of F(phi, 0) for Table 2's F^sim.

# %%
t2_df = load_data("beetstra-2007-table2.csv", page=PAGE, dtype=str)
t3_df = load_data("tang-2015-table3.csv", page=PAGE, dtype=str)
for nm in ("beetstra-2007-table2.csv", "tang-2015-table3.csv"):
    print(cite_data(load_meta(nm, page=PAGE)))
t2 = SD.table2_cells(t2_df)
t3 = SD.table3_cells(t3_df)

# %% [markdown]
# ## PyMRM implementation
#
# `closed_form.py` holds every printed law and the closed-form limits (numpy only). `studies.py` holds the data recovery, the pair verdicts and the bed-balance roots; each of its roots is `pymrm.checks.find_roots` on the chosen bracket, scanned on a logarithmic grid, and the page stops unless the scan returns exactly one root (V4). `studies.compute` supplies the metrics read by the claims and is rerun with a keyword override for each break row. The page's functions are first held to the independent check values.

# %%
M, RAW = SD.compute(t2, t3)
CHECK = SD.check_computed(M, RAW)
CHECK_DEV = assert_check_values(CHECK, page=PAGE)
print(f"solves: {M['r4_solves']}, roots per solve between {M['r4_roots_min']} and {M['r4_roots_max']}")

# %% [markdown]
# ## Results
#
# ### R1. What the source prints, and what it does not
#
# The source's own arithmetic, recomputed and compared in half units of the last printed digit (a distance of 1 is the edge of rounding).

# %%
labels = ["Ergun alpha at phi = 0.5 (Fig. 2 caption)", "HKL Cd, dilute and inertial (p. 490)", "Gibilaro F(0,0) (p. 493)",
          "Gibilaro Cd at Re to infinity (p. 493)", "0.413 x 8.4/24 (p. 498)", "beta = n - 1 for n = 4.65 (p. 492)",
          "beta = 2n - 1 for n = 2.4 (p. 492)"]
printed = ["0.389", "1.09", "0.96", "0.448", "0.145", "3.65", "3.8"]
r1 = pd.DataFrame({"item": labels, "printed": printed, "half-unit distance": np.round(M["r1_half_unit_dist"], 3)})
display(r1)
md(f"**{M['r1_items_within_half_unit']} of {M['r1_items_total']}** printed arithmetic items are within half a unit of their last printed digit "
   f"(smallest margin {M['r1_margin']:.2f} half units). In a separate check, the Hill correlation in the Fig. 2 caption differs from eqs. 7 and 8: at phi = 0.5 the equations give "
   f"alpha = {M['r1_fig2_const_phi05']:.6f} + {M['r1_fig2_dF_phi05']:.3f}/Re, and the caption prints 0.2375 + 1.85/Re. "
   f"The constant differs by {M['r1_fig2_const_miss']:.6f}. Which of the two is right is not decidable from the paper. "
   f"The conversion behind eq. 7 (Hill et al. eq. 7 with `F_B = (1 - phi) F_H` and `Re_B = 2 Re_H`, derived here) matches its Reynolds-independent part at the sampled packing fractions (largest gap {M['r1_hkl_conversion_gap']:.1e}).")

# %% [markdown]
# ### R2. Beetstra's data, recovered
#
# The recovered value in each cell is `F_sim = F_17/(1 - d_top)` (derived here, G1). By construction it reproduces the printed top row. The other two rows are then cross-checks of the paper's own table.

# %%
keys = RAW["keys"]
rec = pd.DataFrame({"Re": [k[0] for k in keys], "phi": [k[1] for k in keys],
                    "F_sim": [RAW["Fsim"][k] for k in keys], "d_top": RAW["d1"], "d_middle": RAW["d2"], "d_bottom": RAW["d3"]})
display(rec.round(4))
md(f"Printed fit precision, measured on the {M['r2_cells']} cells: largest |d| = **{M['r2_max_abs']:.3f}**, mean |d| = **{M['r2_mean_abs']:.4f}**. "
   f"Rule fixed before the run: 8 % holds iff the largest lies in [0.075, 0.085) (margin {M['r2_v8_margin']:.3f}), 3 % iff the mean lies in [0.025, 0.035) (margin {M['r2_v3_margin']:.4f}): "
   f"8 %: **{'holds' if M['r2_v8'] else 'does not hold'}**, 3 %: **{'holds' if M['r2_v3'] else 'does not hold'}**. "
   f"The rounding of the printed deviations moves a recovered value by at most {M['r2_band_max']:.1e} (relative).\n\n"
   f"*Middle row.* Read as eq. 7 and eq. 8 on top of eq. 6 it does not reproduce the top row: {M['r2_middle_outside']} of {M['r2_cells']} cells lie outside the rounding of the two printed entries, "
   f"largest gap {M['r2_middle_max_gap']:.4f}. That excludes eq. 6 as its Stokes term, not the row. "
   f"Turned around, each entry gives the Stokes-flow drag it was computed with, `F_sim (1 - d_middle) - alpha7 Re` (alpha7 of eqs. 7 and 8), which must be one number at each packing fraction, whatever the Re. "
   f"It is: one value per packing fraction fits **{M['r2_middle_one_stokes_cells']} of {M['r2_cells']}** entries within the rounding of the two printed deviations (phi = 0.45 has one entry and no partner to test; at every packing fraction one entry sets the value and the others are checks). "
   f"From phi = 0.4 that value is Carman's as Hill, Koch and Ladd (2001a, J. Fluid Mech. 448, 213, p. 222, eq. 11) print it, times 1 - phi: `10 phi/(1 - phi)^2` fits {M['r2_middle_carman_within']} of {M['r2_middle_carman_total']} entries. "
   f"Below, it fits {M['r2_middle_carman_below']}, and the row's own values are {M['r2_middle_stokes_phi0.1']:.3f}, {M['r2_middle_stokes_phi0.2']:.3f} and {M['r2_middle_stokes_phi0.3']:.3f} at phi = 0.1, 0.2 and 0.3. "
   f"So the row is consistent with eqs. 7 and 8 on a Stokes-flow drag that the paper does not print, and it confirms the recovered values, signs included, by a second row of the table. "
   f"Beetstra et al. say that Hill et al. give a fit for that drag (p. 491), without its formula; no such fit was found in either of the two Hill papers (the first prints eqs. 10 and 11, the second tabulates simulated values). Koch and Sangani (1999, J. Fluid Mech. 400, 229), whose use of that drag Hill et al. mention (2001a, p. 214), do print one for phi < 0.4 (p. 239, eq. 26): `(1 + 3 (phi/2)^0.5 + (135/64) phi ln phi + 17.14 phi)/(1 + 0.681 phi - 8.48 phi^2 + 8.16 phi^3)`. "
   f"Times 1 - phi and with 16.14 in place of the printed 17.14 it fits **{M['r2_ks_1614_within']} of the {M['r2_ks_total']}** entries below phi = 0.4 within rounding; with 17.14 it fits {M['r2_ks_printed_within']}. With the other constants as printed, the {M['r2_ks_total']} entries together allow a coefficient from {M['r2_ks_coef_lo']:.2f} to {M['r2_ks_coef_hi']:.2f}. "
   f"The 17.14 is no misprint of eq. 26 against their own numbers: it gives {M['r2_ks_table3_within']} of the {len(SD.KS_TABLE3)} values in the column \"Eq. (26)\" of their Table 3 (p. 239) within rounding. So below phi = 0.4 the middle row follows their fit with a coefficient about one lower, and from phi = 0.4 it follows Carman's expression without the 0.7 that Koch and Sangani add to it (p. 239). Where the 16.14 comes from is not known here.\n\n"
   f"*Bottom row.* Wen-Yu (beta = 3.7, Schiller and Nauman, as Beetstra describes it) for phi <= 0.2 and Ergun above: it closes on the top row within rounding at {M['r2_bottom_re21_within']} of the {M['r2_bottom_re21_total']} Ergun cells at Re = 21, up to {M['r2_bottom_max_gap']:.4f} elsewhere. "
   f"The footnote leaves phi = 0.2 unassigned. The phi = 0.2 entries are closer to the Wen-Yu form in this check: the implied exponent differs from 3.7 by {M['r2_phi02_Re21_beta_minus_assumed']:.4f}, {M['r2_phi02_Re105_beta_minus_assumed']:.4f} and {M['r2_phi02_Re210_beta_minus_assumed']:.4f} at Re = 21, 105, 210, "
   f"while an Ergun b implied by the same entries is {M['r2_phi02_Re21_implied_ergun_b']:.3f}, {M['r2_phi02_Re105_implied_ergun_b']:.3f}, {M['r2_phi02_Re210_implied_ergun_b']:.3f} against 1.75. "
   f"A law is not 'checked' by this: the bottom row is closer to Wen-Yu at the tested phi = 0.2 cells and agrees with Ergun within rounding at {M['r2_bottom_re21_within']} of the {M['r2_bottom_re21_total']} Ergun cells at Re = 21.")

# %% [markdown]
# ### R3. Between DNS
#
# First the transcription check on Tang's own table: eq. 21 against Table 3 (their printed "average relative deviation" is 4 %). Then the 20 near-matching pairs.

# %%
md(f"Tang's eq. 21 against their Table 3 (all {len(t3)} cells): mean |relative deviation| = **{M['r3_eq21_mean_dev']:.4f}**, largest {M['r3_eq21_max_dev']:.4f}. "
   f"Rule fixed before the run: the transcription is consistent with the printed \"average relative deviation\" iff the mean lies in [0.035, 0.045), the half unit of the printed integer percent (margin {M['r3_v3_margin']:.4f}): "
   f"**{'holds' if M['r3_v3'] else 'does not hold'}**.")
rows = []
for (ReB, p), (r21, z21, r17, z17) in RAW["ratios"].items():
    verdict = "DISAGREE" if (z21 > 3 and z17 > 3) else ("AGREE" if (z21 <= 3 and z17 <= 3) else "UNDECIDED")
    rows.append(dict(Re_Beetstra=ReB, phi=p, ratio_eq21=r21, z_eq21=z21, ratio_eq17=r17, z_eq17=z17, verdict=verdict))
pairs = pd.DataFrame(rows)
display(pairs.round(3))
md(f"Ratio `r = F_sim/F_Tang(moved to Beetstra's Re)`, `z = |ln r|/sigma` (CHOSEN sigma and k = 3 above). Counts: Re near 100, {M['r3_pairs100_agree']} agree, {M['r3_pairs100_disagree']} disagree, {M['r3_pairs100_undecided']} undecided "
   f"(of {M['r3_pairs100_total']}); Re near 200, {M['r3_pairs200_disagree']} of {M['r3_pairs200_total']} disagree; Re near 1000, {M['r3_pairs1000_disagree']} of {M['r3_pairs1000_total']} disagree. "
   f"The undecided cell (phi = 0.3, Re = 105) has z = {M['r3_z_phi03_Re105_eq21']:.3f} under the eq. 21 rescaling and {M['r3_z_phi03_Re105_eq17']:.3f} under eq. 17: the verdict turns on the rescaling law, and the smallest distance of any z from 3 is {M['r3_z_margin']:.4f}. "
   f"Using the rounding samples for the printed entries (the Table 2 deviation, Tang's F_d and DeltaF, each moved by half a unit of its last digit, all corners), z at that cell under eq. 17 ranges from {M['r3_z_edge_lo']:.3f} to {M['r3_z_edge_hi']:.3f}, crossing the cutoff for the disagree/undecided split. With the printed entries unchanged, z equals 3 at an assumed Beetstra fractional uncertainty of {M['r3_sd_at_z3']:.4f} (the page uses {M['r3_sigma_beetstra']}). "
   f"Near Re = 200 the smallest z is {M['r3_z_min_pairs200']:.2f} (phi = 0.2, eq. 17 rescaling); it falls to 3 at an assumed Beetstra fractional uncertainty of {M['r3_sd_spread_flip']:.4f}, above which that cell no longer disagrees and the SPREAD rule does not hold. "
   f"That z is small because Tang's entry at phi = 0.2, Re = 200 is {100 * M['r3_tang_phi02_Re200_excess']:.1f} % above their own eq. 21, while its neighbours at phi = 0.15 and 0.25 are {-100 * M['r3_tang_neighbours_excess'][0]:.1f} % and {-100 * M['r3_tang_neighbours_excess'][1]:.1f} % below it; with eq. 21 in place of the entry z would be {M['r3_z_phi02_Re200_smooth']:.2f}. "
   f"The AGREE cells are robust: the largest z over all rounding corners of the cells that agree under both rescalings is {M['r3_z_agree_max']:.2f}. "
   f"At the test condition (phi = 0.4, Re = 105) the ratio is {M['r3_ratio_T']:.4f}; at phi = 0.1, Re = 105 it is {M['r3_ratio_phi01_Re105']:.4f}. "
   f"SPREAD (rule: disagree at all of the Re ~ 200 and all of the Re ~ 1000 pairs, agree at 3 or more of the 6 at Re ~ 100): **{'holds' if M['r3_spread_holds'] else 'does not hold'}**. "
   f"At Re = 1049.4 the ratio runs {M['r3_ratio1000_min_eq21']:.3f} to {M['r3_ratio1000_max_eq21']:.3f} (eq. 21 rescaling) and {M['r3_ratio1000_min_eq17']:.3f} to {M['r3_ratio1000_max_eq17']:.3f} (eq. 17); "
   f"FACTOR (rule: smallest at least 1.5 and largest at least 2.0 under both): **{'holds' if M['r3_factor_holds'] else 'does not hold'}** (smallest margin {M['r3_factor_margin']:.3f}).")
md(f"**Tenneti's law (eq. 43, converted by `1 - phi`)** against Tang's data at Re = 100, phi = 0.1 to 0.5: the ratio lies between {M['r3_ten_over_tang_min']:.3f} and {M['r3_ten_over_tang_max']:.3f}; "
   f"it is below the data beyond 3 sigma at **{M['r3_ten_below_count']} of {M['r3_ten_total']}** cells (smallest distance of z from 3: {M['r3_ten_z_margin']:.3f}; sigma as for the pairs, {M['r3_sigma_beetstra']} standing for the 'average deviation of 2.5%' Tenneti prints for its law, p. 1089 (an average deviation, not an SD); Tang's DeltaF alone gives {M['r3_ten_below_count_tang_sd']} of {M['r3_ten_total']}, smallest distance of z from 3 {M['r3_ten_z_margin_tang_sd']:.3f}). TENNETI BELOW (rule: at least 7 of 9): **{'holds' if M['r3_ten_below_holds'] else 'does not hold'}**. "
   f"**At Re = 200** Tenneti's law is {M['r3_ten_over_tang200_min']:.3f} to {M['r3_ten_over_tang200_max']:.3f} times Tang's data over the same packing fractions and within 3 sigma at {M['r3_ten_tang200_within']} of {M['r3_tang200_total']} cells, where eq. 17 is {M['r3_eq17_over_tang200_min']:.3f} to {M['r3_eq17_over_tang200_max']:.3f} times them and within 3 sigma at {M['r3_eq17_tang200_within']}: there Tenneti's law stands closer to Tang's data than eq. 17 does at {M['r3_ten_closer_tang200']} of {M['r3_tang200_total']} cells (at phi = 0.2: {'closer' if M['r3_ten_closer_phi02'] else 'not closer'}). Tenneti et al. simulated at Re above 100 only up to phi = 0.4 (their Table 2, p. 1084). "
   f"Against Beetstra's recovered data at Re = 105 the ratio is at most {M['r3_ten_over_beetstra_max']:.3f}. At phi = 0.2, Re = 300 (the edge of Tenneti's stated Re range) it is {M['r3_ten_over_eq17_phi02_Re300']:.3f} of eq. 17. "
   "Tenneti's abstract (p. 1072) states 0.1 <= phi <= 0.5 and 0.01 <= Re_m <= 300 for the fit; eq. 43 is on p. 1089. In the panels with Re <= 300, the plot shows Tenneti's law up to phi = 0.5 and includes points below phi = 0.1, outside the stated range.")

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 4.0))
phis = np.linspace(0.08, 0.62, 80)
for ax, (ReB, ReTs) in zip(axs, [(105.0, "100"), (210.0, "200"), (1049.4, "1000")]):
    ReT = float(ReTs)
    ax.plot(phis, cf.f17(phis, ReT) * (1 - phis) ** 2, "C0-", label="eq. 17 (Beetstra)")
    ax.plot(phis, cf.f21_tang(phis, ReT) * (1 - phis) ** 2, "C1--", label="eq. 21 (Tang)")
    if ReT <= 300:
        pm = phis[phis <= 0.5]
        ax.plot(pm, cf.f43_tenneti(pm, ReT) * (1 - pm) ** 2, "C2:", label="eq. 43 (Tenneti, converted)")
    kk = [k for k in RAW["keys"] if k[0] == ReB]
    ax.errorbar([k[1] for k in kk], [RAW["Fsim"][k] * (1 - k[1]) ** 2 for k in kk],
                yerr=[0.025 * RAW["Fsim"][k] * (1 - k[1]) ** 2 for k in kk], fmt="C0o", capsize=2, label=f"Beetstra data, Re = {ReB:g} (2.5 % average error)")
    tt = [(k, v) for k, v in t3.items() if k[0] == ReT]
    ax.errorbar([k[1] for k, v in tt], [v[0] * (1 - k[1]) ** 2 for k, v in tt], yerr=[v[1] * (1 - k[1]) ** 2 for k, v in tt],
                fmt="C1s", mfc="none", capsize=2, label=f"Tang data, Re = {ReT:g} (SD)")
    ax.set_xlabel("phi"); ax.set_title(f"Re near {ReT:g}"); ax.set_yscale("log")
axs[0].set_ylabel("F (1 - phi)^2"); axs[0].legend(fontsize=7)
fig.tight_layout(); plt.show()

# %% [markdown]
# ### R4. A homogeneously expanded bed
#
# **Closed forms first** (derived here, G5 and G6). The Stokes limit is shared by eqs. 17 and 21 (both print eq. 6). Its Richardson-Zaki index is above the viscous 4.65 at the three sampled packing fractions, and the inertial limit of eq. 17 has its own index.

# %%
md(f"Viscous-limit index `n0` of eq. 6: {M['r4_n0_phi0.1']:.3f} at phi = 0.1, {M['r4_n0_phi0.4']:.3f} at 0.4, {M['r4_n0_phi0.6']:.3f} at 0.6, all above Richardson-Zaki's 4.65; at phi = 0.4 the viscous-limit velocity of eq. 6 is "
   f"{M['r4_stokes_velocity_ratio_RZ']:.3f} of the velocity Richardson-Zaki's 4.65 gives. Inertial-limit index of eq. 17 at phi = 0.4: {M['r4_n_inf_T']:.4f}. "
   f"A Wen-Yu type law with beta = 3.7 recovers Beetstra's two rules from the root solver: index {M['r4_wy_index_viscous']:.3f} for `s = 0` (n - 1 = beta) and {M['r4_wy_index_inertial']:.3f} for `s = 1` (2n - 1 = beta), against the closed form to {M['r4_wy_gap']:.1e}. "
   f"At the test packing fraction, using separate `Ar/18` values for the two limits, the viscous and inertial closed forms agree with the general root solver to {M['r4_stokes_gap']:.1e} and {M['r4_inertial_gap']:.1e}, respectively. "
   f"The bed root at `Ar/18 = {M['r4_A18_T']:.2f}` (from the recovered datum at the test condition) is Re = {M['r4_rebed_T']:.4f}, not 105, by the residual of that cell's eq. 17 fit.")
md(f"**Velocity gap at Tang's 66 cells** (derived here, G7): `Ar/18` from the cell by G4, `Re_B` the eq. 17 root of the same balance, gap `Re_T/Re_B`. "
   f"At phi = 0.6, Re = 1000 the gap is **{M['r4_gap_phi06_Re1000']:.3f}** (largest of all {len(t3)} cells {M['r4_gap_max']:.3f}); at phi = 0.4, Re = 100 it is {M['r4_gap_phi04_Re100']:.3f}. "
   f"Over the cells with Re up to 100 the largest |ln gap| is {M['r4_gap_maxabslog_le100']:.4f} (a factor {1 + M['r4_gap_pct_le100'] / 100:.3f}, {M['r4_gap_pct_le100']:.1f} %); over those with Re from 500 the smallest is {M['r4_gap_minabslog_ge500']:.4f}. "
   f"TOGETHER (rule: largest |ln gap| below 0.10 at Re up to 100, margin {M['r4_together_margin']:.4f}): **{'holds' if M['r4_together_holds'] else 'does not hold'}**; "
   f"APART (smallest above 0.10 at Re from 500, margin {M['r4_apart_margin']:.4f}): **{'holds' if M['r4_apart_holds'] else 'does not hold'}**. ")

# %%
def terminal_curve(single, A18s):
    return np.array([SD.re_terminal(single, a) for a in A18s])


def bed_curve(law, p, A18s):
    return np.array([SD.re_bed(law, p, a, what="curve") for a in A18s])


fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
A18s = np.geomspace(3.0e2, 3.0e4, 24)
for ax, p in zip(axs, (0.3, 0.6)):
    ax.plot(18 * A18s, bed_curve(cf.f17, p, A18s), "C0-", label="eq. 17 root")
    ax.plot(18 * A18s, bed_curve(cf.f21_tang, p, A18s), "C1--", label="eq. 21 root")
    bands = []
    for single in (cf.f_sn, cf.f_white, cf.f_tl):
        Rt = terminal_curve(single, A18s)
        bands.append(Rt * (1 - p) ** np.array([cf.n_rz(r) for r in Rt]))
    ax.fill_between(18 * A18s, np.min(bands, axis=0), np.max(bands, axis=0), color="0.7", alpha=0.6, label="Richardson-Zaki, three single-sphere laws")
    tt = [(k, v) for k, v in t3.items() if abs(k[1] - p) < 1e-9]
    ax.plot([18 * v[0] * k[0] / (1 - p) for k, v in tt], [k[0] for k, v in tt], "ks", mfc="none", label="Tang cells (Ar from F_d, Re)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Ar"); ax.set_ylabel("Re of the bed"); ax.set_title(f"phi = {p}")
axs[0].legend(fontsize=7)
fig.tight_layout(); plt.show()

# %%
LAWS = {"SN": "Schiller and Nauman (CHOSEN)", "TL": "Turton and Levenspiel", "White": "White", "Dalla": "Dallavalle", "eq17phi0": "eq. 17 at phi = 0 (a fit to arrays)"}
display(pd.DataFrame([{"single-sphere law": label, "F at Re = 1000, over Turton and Levenspiel": round(M[f"r4_single_{nm}_over_TL"], 2),
                       "above both": M[f"r4_rz_{nm}_above"], "between": M[f"r4_rz_{nm}_in"], "below both": M[f"r4_rz_{nm}_below"]} for nm, label in LAWS.items()]))
SETS = {"rule": "Schiller-Nauman, White, Turton-Levenspiel (the rule)", "SN_TL": "Schiller-Nauman, Turton-Levenspiel",
        "table1": "all four correlations of Table 1", "eq17phi0": "Schiller-Nauman, White, eq. 17 at phi = 0"}
display(pd.DataFrame([{"laws compared": label, "same position": M[f"r4_rz_same_{st}"], "range for constants moved": f"{M[f'r4_rz_same_{st}_lo']} to {M[f'r4_rz_same_{st}_hi']}",
                       "verdict": "decided" if M[f"r4_rz_same_{st}_lo"] >= M["r4_rz_threshold"] else ("undecided" if M[f"r4_rz_same_{st}_hi"] < M["r4_rz_threshold"] else "turns on the constants")} for st, label in SETS.items()]))
md(f"Compare Richardson-Zaki's bed Reynolds number (index from eqs. 33 to 36 at the single particle's terminal Re, derived at the cell's `Ar/18`, `d/D = 0`) with the bed Reynolds numbers `Re_B` from eq. 17 and `Re_T` from Tang's data, at the {M['r4_rz_total']} Tang cells. "
   f"**At Re up to 100 it is above both at {M['r4_rz_slow_above_table1']} of {M['r4_rz_slow_total']} cells under every one of the four correlations of Table 1**, by a factor of {M['r4_rz_slow_factor_min']:.2f} to {M['r4_rz_slow_factor_max']:.2f} with Schiller and Nauman or Turton and Levenspiel; the smallest excess, {100 * M['r4_rz_slow_margin']:.1f} %, is with one of the other two. "
   f"When one constant of eqs. 33 to 36 moves by {SD.DEFAULTS['rz_step']} the count stays at least {M['r4_rz_slow_above_SN_TL_lo']} with those two laws and {M['r4_rz_slow_above_table1_lo']} with all four. "
   f"At Re from 500 it is {M['r4_rz_fast_factor_min']:.2f} to {M['r4_rz_fast_factor_max']:.2f} times Tang's with those two, high in dilute and low in dense arrays. "
   f"At phi = 0.6, Re = 1000 it is {M['r4_rz_phi06_Re1000_SN']:.1f} (Schiller and Nauman), {M['r4_rz_phi06_Re1000_TL']:.1f} (Turton and Levenspiel) and {M['r4_rz_phi06_Re1000_White']:.1f} (White), against {M['r4_rebed_phi06_Re1000']:.1f} for eq. 17 and 1000 for Tang's data.\n\n"
   f"Over all cells the position is the same under the three laws of the rule at **{M['r4_rz_same_rule']} of {M['r4_rz_total']}** and above both at {M['r4_rz_above_rule']}; "
   f"RZ UNDECIDED (rule: the same position under all three at fewer than {M['r4_rz_threshold']} of {M['r4_rz_total']}): **{'holds' if M['r4_rz_undecided_holds'] else 'does not hold'}**. "
   f"The count runs from {M['r4_rz_same_rule_lo']} to {M['r4_rz_same_rule_hi']} when one constant of eqs. 33 to 36 moves by {SD.DEFAULTS['rz_step']} (each of the six, both signs). "
   f"The second table shows that the count depends on the laws compared: Schiller-Nauman and Turton-Levenspiel nearly always give one position, and White and Dallavalle, whose drag at Re = 1000 is {M['r4_single_White_over_TL']:.2f} and {M['r4_single_Dalla_over_TL']:.2f} times Turton and Levenspiel's, bring it down to the threshold. "
   f"Eq. 17 at phi = 0 is not a single-sphere law to use here: its drag at Re = 1000 is {M['r4_single_eq17phi0_over_TL']:.2f} times Turton and Levenspiel's. So the statement that stands for every correlation is the one for Re up to 100; above it, the answer needs the single-sphere law and phi. "
   f"Smallest relative distance of a position from an interval edge: {M['r4_rz_margin']:.1e}. "
   "No claim follows about why Richardson-Zaki differs from either DNS.")

# %% [markdown]
# ## Validation
#
# Each check could fail and prints its number.
#
# - **V1 check values.** All rows of `check_values.csv` (the second route) are reproduced (the cell above prints how many and the worst relative deviation).
# - **V2 shortcuts against the general root solver.** The closed forms of the viscous and inertial limits and the Wen-Yu index rules are second routes to the root solver at one point each (R4 above; bounds registered below).
# - **V3 transcriptions.** Tang's eq. 21 has a mean absolute relative deviation from Table 3 consistent with the printed "4 %" (R3). The build-time text-layer comparison used Table 2 magnitudes and Table 3 entries (sidecars); Table 2 signs came from the page image.
# - **V4 one root.** Every bed-balance and terminal-velocity solve returned exactly one root on its bracket (scanned on a finite logarithmic grid, no reported failures); the page stops otherwise.
# - **V5 identities.** At Re = 105, the phi = 0 limit printed on p. 498 agrees with eq. 17 at phi = 0 when the exact coefficient 0.413 x 8.4/24 is used (the printed 0.145 gives a gap, registered below). At the sampled packing fractions, the Hill-Koch-Ladd conversion reproduces the Reynolds-independent part of eq. 7.

# %%
print(f"V4: {M['r4_solves']} solves, each with exactly {M['r4_roots_max']} root (largest root count {M['r4_roots_max']}, smallest {M['r4_roots_min']}); bracket [{SD.BRACKET[0]:g}, {SD.BRACKET[1]:g}], inertial-limit checks up to {SD.BRACKET_INERTIAL_HI:g}")
print(f"V5: phi = 0 identity gap {M['r1_B9_identity_gap']:.1e}; conversion gap {M['r1_hkl_conversion_gap']:.1e}")

# %%
# Claims: every number the page states, with the break row(s) that move it. A row is one keyword of studies.compute.
S = []                                    # (name, kind, getter, options)


def val(name, key, rtol):
    S.append((name, "value", key if callable(key) else (lambda M, k=key: M[k]), dict(rtol=rtol)))


def bnd(name, key, max, basis, structural=False, note=None):
    S.append((name, "bound", lambda M, k=key: M[k], dict(max=max, basis=basis, structural=structural, note=note)))


def ex(name, key, margin=None, min_margin=None, structural=False, note=None):
    S.append((name, "exact", lambda M, k=key: M[k], dict(margin=margin, min_margin=min_margin, structural=structural, note=note)))


zm = lambda M: M["r3_z_margin"]
# R1
ex("r1_items_within_half_unit", "r1_items_within_half_unit", lambda M: M["r1_margin"], 0.05)
ex("r1_items_total", "r1_items_total", structural=True, note="the number of printed arithmetic items listed in the table")
val("r1_ergun_alpha_phi05", "r1_ergun_alpha_phi05", 1e-3)
val("r1_fig2_const_phi05", "r1_fig2_const_phi05", 1e-3)
val("r1_fig2_const_miss", "r1_fig2_const_miss", 1e-3)
val("r1_fig2_dF_phi05", "r1_fig2_dF_phi05", 1e-3)
bnd("r1_B9_identity_gap", "r1_B9_identity_gap", 1e-13, "identity", note="eq. 17 at phi = 0 against the p. 498 form with the exact coefficient")
bnd("r1_hkl_conversion_gap", "r1_hkl_conversion_gap", 1e-14, "identity",
    note="algebraic identity: (1 - phi) F3/2 expands to the three coefficients of eq. 7")
# R2
ex("r2_cells", "r2_cells", structural=True, note="rows of the transcribed table")
val("r2_max_abs", "r2_max_abs", 0.01)
val("r2_mean_abs", "r2_mean_abs", 0.01)
ex("r2_verdict_8", "r2_v8", lambda M: M["r2_v8_margin"], 1e-3)
ex("r2_verdict_3", "r2_v3", lambda M: M["r2_v3_margin"], 1e-3)
bnd("r2_top_reproduced", "r2_top_reproduced", 1e-14, "identity", note="F_sim reproduces the printed top row by construction")
val("r2_Fsim_T", "r2_Fsim_T", 1e-6)
val("r2_Fsim_phi06_Re1049", "r2_Fsim_phi06_Re1049", 1e-3)
ex("r2_middle_outside", "r2_middle_outside")
val("r2_middle_max_gap", "r2_middle_max_gap", 0.01)
ex("r2_middle_one_stokes_cells", "r2_middle_one_stokes_cells", lambda M: M["r2_middle_one_stokes_edge"], 1e-4)
ex("r2_middle_carman_within", "r2_middle_carman_within")
ex("r2_middle_carman_total", "r2_middle_carman_total", structural=True, note="cells of the table with phi of 0.4 and more")
ex("r2_ks_1614_within", "r2_ks_1614_within")
ex("r2_ks_printed_within", "r2_ks_printed_within")
ex("r2_ks_total", "r2_ks_total", structural=True, note="cells of the table with phi below 0.4")
ex("r2_ks_table3_within", "r2_ks_table3_within")
val("r2_ks_coef_lo", "r2_ks_coef_lo", 0.0005)
val("r2_ks_coef_hi", "r2_ks_coef_hi", 0.0005)
for p in (0.1, 0.2, 0.3):
    val(f"r2_middle_stokes_phi{p}", f"r2_middle_stokes_phi{p}", 0.005)
ex("r2_bottom_re21_within", "r2_bottom_re21_within")
ex("r2_bottom_re21_total", "r2_bottom_re21_total", structural=True, note="phi >= 0.3 cells at Re = 21 in the table")
val("r2_bottom_max_gap", "r2_bottom_max_gap", 0.01)
for Re in (21, 105, 210):
    val(f"r2_phi02_Re{Re}_beta_minus_assumed", f"r2_phi02_Re{Re}_beta_minus_assumed", 0.05)
    val(f"r2_phi02_Re{Re}_implied_ergun_b", f"r2_phi02_Re{Re}_implied_ergun_b", 0.01)
# R3
val("r3_eq21_mean_dev", "r3_eq21_mean_dev", 0.01)
val("r3_eq21_max_dev", "r3_eq21_max_dev", 0.05)
ex("r3_verdict_tang_4pct", "r3_v3", lambda M: M["r3_v3_margin"], 1e-3)
for k, names in (("100", ("agree", "disagree", "undecided")), ("200", ("disagree",)), ("1000", ("disagree",))):
    for w in names:
        ex(f"r3_pairs{k}_{w}", f"r3_pairs{k}_{w}", zm, 1e-3)
    ex(f"r3_pairs{k}_total", f"r3_pairs{k}_total", structural=True, note="cells with a near-matching pair")
ex("r3_spread_holds", "r3_spread_holds", zm, 1e-3)
for w in ("min_eq21", "max_eq21", "min_eq17", "max_eq17"):
    val(f"r3_ratio1000_{w}", f"r3_ratio1000_{w}", 0.01)
ex("r3_factor_holds", "r3_factor_holds", lambda M: M["r3_factor_margin"], 0.01)
val("r3_ratio_T", "r3_ratio_T", 0.01)
val("r3_ratio_phi01_Re105", "r3_ratio_phi01_Re105", 0.01)
val("r3_z_phi03_Re105_eq21", "r3_z_phi03_Re105_eq21", 0.01)
val("r3_z_phi03_Re105_eq17", "r3_z_phi03_Re105_eq17", 0.01)
val("r3_z_edge_lo", "r3_z_edge_lo", 0.01)
val("r3_z_edge_hi", "r3_z_edge_hi", 0.01)
val("r3_sd_at_z3", "r3_sd_at_z3", 0.01)
val("r3_z_min_pairs200", "r3_z_min_pairs200", 0.01)
ex("r3_pairs_all_undecided", "r3_pairs_all_undecided", zm, 1e-3)
ex("r3_pairs_all_total", "r3_pairs_all_total", structural=True, note="matched pairs over the three Reynolds numbers")
val("r3_sd_spread_flip", "r3_sd_spread_flip", 0.01)
val("r3_z_agree_max", "r3_z_agree_max", 0.01)
val("r3_sigma_beetstra", "r3_sigma_beetstra", 0.01)
val("r4_rz_step", "r4_rz_step", 0.01)
val("r3_ten_over_tang_min", "r3_ten_over_tang_min", 0.01)
val("r3_ten_over_tang_max", "r3_ten_over_tang_max", 0.01)
ex("r3_ten_below_count", "r3_ten_below_count", lambda M: M["r3_ten_z_margin"], 0.05)
ex("r3_ten_below_count_tang_sd", "r3_ten_below_count_tang_sd", lambda M: M["r3_ten_z_margin_tang_sd"], 0.05)
ex("r3_ten_total", "r3_ten_total", structural=True, note="cells at Re = 100 with phi up to 0.5")
ex("r3_ten_below_holds", "r3_ten_below_holds", lambda M: M["r3_ten_z_margin"], 0.05)
val("r3_ten_over_beetstra_max", "r3_ten_over_beetstra_max", 0.01)
val("r3_ten_over_eq17_phi02_Re300", "r3_ten_over_eq17_phi02_Re300", 0.01)
for nm in ("ten", "eq17"):
    for w in ("min", "max"):
        val(f"r3_{nm}_over_tang200_{w}", f"r3_{nm}_over_tang200_{w}", 0.01)
    ex(f"r3_{nm}_tang200_within", f"r3_{nm}_tang200_within", lambda M, k=nm: M[f"r3_{k}_tang200_z_margin"], 0.02)
ex("r3_tang200_total", "r3_tang200_total", structural=True, note="cells at Re = 200 with phi up to 0.5")
ex("r3_ten_closer_tang200", "r3_ten_closer_tang200", lambda M: M["r3_ten_closer_margin"], 0.02)
ex("r3_ten_closer_phi02", "r3_ten_closer_phi02", lambda M: M["r3_ten_closer_margin"], 0.02)
for k in ("eq17_over_eq21_low_min", "eq17_over_eq21_low_max", "eq17_over_eq21_mid_min", "eq17_over_eq21_mid_max", "ten_over_eq21_min", "ten_over_eq21_max", "tang_phi02_Re200_excess", "z_phi02_Re200_smooth"):
    val(f"r3_{k}", f"r3_{k}", 0.01)
S.append(("r3_pairs_above200_disagree", "exact", lambda M: M["r3_pairs_above200_up"], dict(margin=zm, min_margin=1e-3, structural=False, note=None)))
# R4
val("r4_rebed_T", "r4_rebed_T", 1e-4)
bnd("r4_stokes_gap", "r4_stokes_gap", 1e-9, "tolerance", note="closed form against the find_roots root, at the test condition")
bnd("r4_inertial_gap", "r4_inertial_gap", 1e-9, "tolerance", note="closed form against the find_roots root, at the test condition")
for p in (0.1, 0.4, 0.6):
    val(f"r4_n0_phi{p}", f"r4_n0_phi{p}", 0.01)
val("r4_n_inf_T", "r4_n_inf_T", 0.01)
val("r4_stokes_velocity_ratio_RZ", "r4_stokes_velocity_ratio_RZ", 0.01)
val("r4_wy_index_viscous", "r4_wy_index_viscous", 0.01)
val("r4_wy_index_inertial", "r4_wy_index_inertial", 0.01)
bnd("r4_wy_gap", "r4_wy_gap", 1e-9, "tolerance", note="root-solver index against (1 + beta)/(1 + s)")
for k in ("gap_phi06_Re1000", "gap_phi04_Re100", "gap_max", "gap_maxabslog_le100", "gap_minabslog_ge500"):
    val(f"r4_{k}", f"r4_{k}", 0.01)
val("r4_gap_frac_le100", lambda M: M["r4_gap_pct_le100"] / 100, 0.01)
ex("r4_gap_lower_ge200", "r4_gap_lower_ge200", lambda M: M["r4_gap_lower_margin"], 0.02)
ex("r4_gap_total_ge200", "r4_gap_total_ge200", structural=True, note="Tang cells with Re of 200 and more")
ex("r4_together_holds", "r4_together_holds", lambda M: M["r4_together_margin"], 0.005)
ex("r4_apart_holds", "r4_apart_holds", lambda M: M["r4_apart_margin"], 0.01)
rzm = lambda M: M["r4_rz_margin"]
for nm in LAWS:
    for w in ("in", "above", "below"):
        ex(f"r4_rz_{nm}_{w}", f"r4_rz_{nm}_{w}", rzm, 1e-5)
for nm in ("SN", "TL", "White"):
    val(f"r4_rz_phi06_Re1000_{nm}", f"r4_rz_phi06_Re1000_{nm}", 0.01)
for st in SETS:
    for w in ("", "_lo", "_hi"):
        ex(f"r4_rz_same_{st}{w}", f"r4_rz_same_{st}{w}", rzm, 1e-5)
ex("r4_rz_above_rule", "r4_rz_above_rule", rzm, 1e-5)
for w in ("table1_lo", "SN_TL", "SN_TL_lo"):
    ex(f"r4_rz_slow_above_{w}", f"r4_rz_slow_above_{w}", rzm, 1e-5)
ex("r4_rz_slow_above_table1", "r4_rz_slow_above_table1", lambda M: M["r4_rz_slow_margin"], 1e-3)
ex("r4_rz_slow_total", "r4_rz_slow_total", structural=True, note="Tang cells with Re up to 100")
for k in ("slow_factor_min", "slow_factor_max", "fast_factor_min", "fast_factor_max"):
    val(f"r4_rz_{k}", f"r4_rz_{k}", 0.01)
for k in ("wd_min", "wd_max"):
    val(f"r4_rz_slow_{k}", f"r4_rz_slow_{k}", 0.01)
for nm in ("White", "Dalla", "eq17phi0"):
    val(f"r4_single_{nm}_over_TL", f"r4_single_{nm}_over_TL", 0.01)
ex("r4_rz_total", "r4_rz_total", structural=True, note="Tang cells")
ex("r4_rz_threshold", "r4_rz_threshold", structural=True, note="the Richardson-Zaki rule's threshold, fixed before the run")
ex("r4_rz_undecided_holds", "r4_rz_undecided_holds", lambda M: abs(33 - M["r4_rz_same_rule"]), 1)
ex("r4_roots_max", "r4_roots_max", structural=True, note="find_roots raises unless it returns exactly one root; a count other than 1 stops the page")

GET = {name: g for name, kind, g, o in S}
for name, kind, g, o in S:
    x = g(M)
    if kind == "value":
        claims.value(name, x, rtol=o["rtol"])
    elif kind == "bound":
        claims.bound(name, x, max=o["max"], basis=o["basis"], structural=o["structural"], note=o["note"])
    else:
        mg = o["margin"]
        claims.exact(name, int(x), margin=None if mg is None else mg(M), min_margin=o["min_margin"], structural=o["structural"], note=o["note"])

ALLNAMES = [s[0] for s in S]
RZ_NAMES = [f"r4_rz_{nm}_{w}" for nm in LAWS for w in ("in", "above", "below")]
SAME = [f"r4_rz_same_{st}{w}" for st in SETS for w in ("", "_lo", "_hi")]
STOKES = [f"r2_middle_stokes_phi{p}" for p in (0.1, 0.2, 0.3)]
BETA = [f"r2_phi02_Re{R}_beta_minus_assumed" for R in (21, 105, 210)]
ERGB = [f"r2_phi02_Re{R}_implied_ergun_b" for R in (21, 105, 210)]
GAPS = ["r4_gap_phi06_Re1000", "r4_gap_phi04_Re100", "r4_gap_max", "r4_gap_maxabslog_le100", "r4_gap_minabslog_ge500", "r4_gap_frac_le100"]
RATIOS = ["r3_ratio1000_min_eq21", "r3_ratio1000_max_eq21", "r3_ratio1000_min_eq17", "r3_ratio1000_max_eq17"]
PAIRN = ["r3_pairs100_agree", "r3_pairs100_disagree", "r3_pairs100_undecided", "r3_pairs200_disagree", "r3_pairs1000_disagree"]
EDGE = ["r3_z_edge_lo", "r3_z_edge_hi", "r3_sd_at_z3", "r3_z_agree_max"]
TEN = ["r3_ten_over_tang_min", "r3_ten_over_tang_max", "r3_ten_below_count", "r3_ten_below_holds", "r3_ten_below_count_tang_sd",
       "r3_ten_over_beetstra_max", "r3_ten_over_eq17_phi02_Re300"]
ROWS = [
    ("Ergun b = 1.5 instead of 1.75", dict(ergun_b=1.5), ["r1_items_within_half_unit", "r1_ergun_alpha_phi05", "r2_bottom_max_gap"]),
    ("phi = 0 limit with the rounded 0.145", dict(phi0_coef_exact=False), ["r1_B9_identity_gap"]),
    ("eq. 8 term dF left out of eq. 7", dict(hkl_dF=False), ["r1_fig2_dF_phi05", "r2_middle_max_gap"] + STOKES),
    ("Hill's F3 used without the conversion", dict(hkl_conversion=False), ["r1_fig2_const_phi05", "r1_fig2_const_miss", "r1_hkl_conversion_gap"]),
    ("8 % and 3 % counted on the middle row", dict(count_rows="middle"), ["r2_max_abs", "r2_mean_abs", "r2_verdict_8", "r2_verdict_3"]),
    ("deviation sign reversed (F_sim = F (1 + d))", dict(deviation_sign="F_minus_Fsim"), ["r2_Fsim_T", "r2_Fsim_phi06_Re1049", "r2_top_reproduced", "r2_middle_one_stokes_cells"]),
    ("middle row compared with the top row", dict(middle_compare="top"), ["r2_middle_outside", "r2_middle_max_gap"]),
    ("Carman coefficient 12 instead of 10", dict(hill_carman=12.0), ["r2_middle_carman_within"]),
    ("16.14 and 17.14 exchanged in Koch and Sangani's eq. 26", dict(ks_printed=16.14, ks_read=17.14), ["r2_ks_1614_within", "r2_ks_printed_within", "r2_ks_table3_within"]),
    ("Koch and Sangani's 0.681 read as 0.861", dict(ks_den=0.861), ["r2_ks_1614_within", "r2_ks_table3_within", "r2_ks_coef_lo", "r2_ks_coef_hi"]),
    ("Wen-Yu beta = 2.7", dict(wenyu_beta=2.7), BETA + ["r2_bottom_max_gap"]),
    ("Ergun a = 180", dict(ergun_a=180.0), ["r2_bottom_re21_within", "r2_bottom_max_gap"] + ERGB),
    ("Beetstra's SD read as 25 %", dict(sigma_beetstra=0.25),
     PAIRN + ["r3_spread_holds", "r3_z_phi03_Re105_eq21", "r3_z_phi03_Re105_eq17", "r3_z_edge_lo", "r3_z_edge_hi", "r3_sigma_beetstra",
             "r3_ten_below_count", "r3_ten_below_holds", "r3_z_min_pairs200", "r3_pairs_all_undecided", "r3_pairs_above200_disagree", "r3_eq17_tang200_within", "r3_z_phi02_Re200_smooth"]),
    ("Tang's F read as the total force (times 1 - phi)", dict(tang_as_total=True),
     ["r3_eq21_mean_dev", "r3_eq21_max_dev", "r3_verdict_tang_4pct", "r3_ratio_T", "r3_ratio_phi01_Re105"] + RATIOS + GAPS + ["r4_together_holds"]
     + ["r4_rz_slow_wd_min", "r4_rz_slow_wd_max"] + EDGE + ["r3_ten_below_count_tang_sd", "r3_tang_phi02_Re200_excess", "r3_eq17_over_tang200_min", "r3_eq17_over_tang200_max"]),
    ("Tang's F divided by (1 - phi)", dict(tang_as_total="divide"), ["r3_factor_holds", "r4_apart_holds", "r4_gap_minabslog_ge500", "r4_gap_lower_ge200"]),
    ("no rescaling of Tang's value to Beetstra's Re", dict(rescale=None), ["r3_pairs100_agree", "r3_pairs100_disagree", "r3_pairs100_undecided"] + EDGE + ["r3_sd_spread_flip", "r3_pairs_all_undecided"]),
    ("Tenneti's F not converted by 1 - phi", dict(tenneti_conversion=False),
     TEN + ["r3_ten_closer_tang200", "r3_ten_closer_phi02", "r3_ten_over_tang200_min", "r3_ten_over_tang200_max", "r3_ten_tang200_within", "r3_ten_over_eq21_min", "r3_ten_over_eq21_max"]),
    ("eq. 17 root read on the interstitial Re (that route only)", dict(beetstra_re="interstitial"),
     ["r4_rebed_T"] + GAPS + ["r4_together_holds", "r3_eq17_over_eq21_low_min", "r3_eq17_over_eq21_low_max", "r3_eq17_over_eq21_mid_min", "r3_eq17_over_eq21_mid_max"]),
    ("closed viscous limit drops 1 - phi (closed form only)", dict(stokes_closed_drop_voidage=True), ["r4_stokes_gap"]),
    ("asymptote with 0.44 for 0.413 (asymptote only)", dict(alpha_inf_coef=0.44), ["r4_inertial_gap"]),
    ("Wen-Yu exponent sign flipped", dict(wy_beta_sign=1.0), ["r4_wy_index_viscous", "r4_wy_index_inertial", "r4_wy_gap"]),
    ("Richardson-Zaki index read as n + 1", dict(rz_index_reading="n+1"),
     RZ_NAMES + SAME + ["r4_rz_above_rule", "r4_rz_slow_above_table1", "r4_rz_slow_above_table1_lo", "r4_rz_slow_above_SN_TL", "r4_rz_slow_above_SN_TL_lo"]
     + [f"r4_rz_{k}" for k in ("slow_factor_min", "slow_factor_max", "fast_factor_min", "fast_factor_max")]
     + [f"r4_rz_phi06_Re1000_{n}" for n in ("SN", "TL", "White")]),
    ("Turton and Levenspiel's 16300 read as 1630", dict(tl_c=1630.0),
     ["r4_rz_TL_in", "r4_rz_TL_above", "r4_rz_TL_below", "r4_rz_phi06_Re1000_TL", "r4_rz_same_SN_TL", "r4_rz_slow_factor_min"]
     + [f"r4_single_{n}_over_TL" for n in ("White", "Dalla", "eq17phi0")]),
    ("eq. 17 at phi = 0 as the third single-sphere law", dict(third_law="eq17phi0"), ["r4_rz_undecided_holds", "r4_rz_same_rule", "r4_rz_same_rule_lo", "r4_rz_same_rule_hi"]),
    ("Richardson-Zaki constants moved by 0.05 instead of 0.005", dict(rz_step=0.05), ["r4_rz_step", "r4_rz_same_rule_lo", "r4_rz_same_table1_lo"]),
    ("Stokes coefficient 15 instead of 10 (closed forms)", dict(stokes_coef=15.0),
     ["r4_n0_phi0.1", "r4_n0_phi0.4", "r4_n0_phi0.6", "r4_stokes_velocity_ratio_RZ"]),
    ("3 phi (1 - phi) term replaced by 2 phi (1 - phi) (inertial index)", dict(alpha_term3=2.0), ["r4_n_inf_T"]),
]
claims.define_rows([r[0] for r in ROWS])
pd.set_option("display.width", 200)
table = []
for label, kw, names in ROWS:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)      # a defect can push a root above the range of the law; the row records it
        Mb, _ = SD.compute(t2, t3, **kw)
    moved = [n for n in names if claims.breaks(label, n, GET[n](Mb))]
    table.append(dict(row=label, defect=str(kw), claims_targeted=len(names), claims_failing=len(moved)))
display(pd.DataFrame(table).drop(columns="defect"))
uncovered = [n for n in ALLNAMES if n not in {m for r in ROWS for m in r[2]}]
print("claims with no row (structural, labelled so):", len(uncovered))

# the page's headline numbers are claims; the literals below are those the title cell writes
for lit, nm in [("8.0 %", "r2_max_abs"), ("3.1 %", "r2_mean_abs"), ("35", "r2_cells"), ("14", "r3_pairs_above200_disagree"),
                ("1.5", "r3_ratio1000_min_eq21"), ("2.1", "r3_ratio1000_max_eq21"), ("4", "r3_pairs100_agree"), ("6", "r3_pairs100_total"),
                ("0.77", "r3_ten_over_tang200_min"), ("1.05", "r3_ten_over_tang200_max"), ("1.12", "r3_eq17_over_tang200_min"), ("1.41", "r3_eq17_over_tang200_max"),
                ("0.78", "r3_ten_over_tang_min"), ("0.92", "r3_ten_over_tang_max"), ("1.55", "r4_gap_phi06_Re1000"), ("8.7 %", "r4_gap_frac_le100"),
                ("0.8 %", "r4_rz_slow_wd_min"), ("22 %", "r4_rz_slow_wd_max"), ("22", "r4_rz_slow_above_table1"), ("1.16", "r4_rz_slow_factor_min"), ("1.40", "r4_rz_slow_factor_max")]:
    claims.says(lit, nm)

# %% [markdown]
# ## What pymrm adds
#
# Little, and the page says so. The one pymrm call is `find_roots` (`pymrm.checks`), used for the bed-balance and terminal-velocity roots: the page requires its bracket scan to return exactly one root and report no failures, and stops otherwise. Everything else is closed-form evaluation of printed laws and arithmetic on two printed tables; scipy's `brentq` would do the same work. There is no operator, grid, `NumJac` or Newton solve (the only solve is a scalar root per balance), so nothing here exercises pymrm's discretisation, and the page does not claim a pymrm advantage. The disagreement itself is Tang et al.'s finding (pages 695 and 696) and, up to Re = 300, Tenneti et al.'s (page 1085). The page adds the data points recovered from a deviation table, the factor at each matched cell with its verdict and margin, and the balance that turns it into a bed velocity (all derived here and labelled).

# %% [markdown]
# ## Reuse
#
# - `closed_form.py` evaluates Beetstra's eq. 17, Tang's eq. 21, Tenneti's eq. 43 (with the `1 - phi` conversion), Ergun, Wen-Yu as Beetstra describes it, the four single-sphere laws of Beetstra's Table 1 and Richardson-Zaki's index. Three constants of eq. 17 are arguments: the 10 of eq. 6, the 0.413 and the 3 of `3 phi (1 - phi)` (`stokes_c`, `a0`, `term3` of `f17`). So are both constants of Ergun (`a`, `b`), the exponent 3.7 of Wen-Yu (`beta`), the 16300 of Turton and Levenspiel (`c`) and the six constants of Richardson-Zaki (`consts` of `n_rz`). All other constants of these functions are fixed in the code. `studies.re_bed(F, phi, A18)` accepts a different drag law as a callable `F(phi, Re)` and requires its bracket scan to return exactly one root with no reported failures.
# - The bed balance assumes a homogeneous bed of particles at rest on average, with the static-array drag; it is not a fluidised-bed model and contains no effect of particle motion. Tang et al. (p. 697, Fig. 5) find a higher drag for freely moving spheres than for static ones at phi = 0.5 and Re from about 45 to 830. So for moving particles at that packing and in that range expect a lower gas velocity than eq. 21 gives.
# - Related pages: `A1.8` (drag closures for gas-solid beds), `A1.5` (Richardson-Zaki), `A1.1` (Ergun), `A1.6` and `A1.7` (minimum fluidisation).

# %%
HI_RE = (1.0e3, 1.0e4, 1.0e5)
try:
    SD.re_bed(cf.f17, 0.2, 1.0e6)
    range_note = "a root inside the default bracket"
except RuntimeError as err:
    range_note = f"\"{str(err).split(',')[0]}\""
with warnings.catch_warnings(record=True) as wrec:
    warnings.simplefilter("always")
    re_over = SD.re_bed(cf.f21_tang, 0.6, 8.0e5)
assert len(wrec) == 1 and re_over > SD.RE_LAW_MAX, "re_bed must warn for a root above the range of the law"
jump = {R: float(cf.f_ergun(0.2, R) / cf.f_wenyu(0.2, R)) for R in (1e-6, 1.0, 10.0, 100.0, 1000.0)}
md(f"""**Which law to use, for static random arrays of equal spheres at phi from 0.1 to 0.6.**

- *Re from 100 to 1000:* Tang's eq. 21. It follows their {len(t3)} values at Re from 50 to 1000 to {100 * M['r3_eq21_mean_dev']:.0f} % on average (largest {100 * M['r3_eq21_max_dev']:.0f} %), and at Re = 200 and 300 and phi up to 0.5 Tenneti's independent law is {M['r3_ten_over_eq21_min']:.2f} to {M['r3_ten_over_eq21_max']:.2f} times it. Between Re = 100 and 200 eq. 17 is {M['r3_eq17_over_eq21_mid_min']:.2f} to {M['r3_eq17_over_eq21_mid_max']:.2f} times eq. 21. No second later simulation on this page supports it above Re = 300, nor above phi = 0.4 once Re exceeds 100 (Tenneti et al., Table 2, p. 1084). As a sensitivity test, repeat the calculation with eq. 17.
- *Re from 50 to 100:* eq. 17 or eq. 21; eq. 17 is {M['r3_eq17_over_eq21_low_min']:.2f} to {M['r3_eq17_over_eq21_low_max']:.2f} times eq. 21. Tenneti's law lies below both.
- *Re from 21 to 50:* eq. 17, fitted to data there; Tang's data start at Re = 50.
- *Not above Re = 1000 with eq. 21:* it is fitted up to there, and in dense arrays it turns negative: at phi = 0.6 it gives F = {float(cf.f21_tang(0.6, HI_RE[0])):.0f}, {float(cf.f21_tang(0.6, HI_RE[1])):.0f} and {float(cf.f21_tang(0.6, HI_RE[2])):.0f} at Re = 1e3, 1e4 and 1e5.
- *The printed 8 %* of eq. 17 is its fit to Beetstra's own data, not its uncertainty.

`studies.re_bed` searches up to Re = {SD.BRACKET[1]:g}. For a heavier particle it stops (Ar/18 = 1e6 at phi = 0.2 gives {range_note}); pass a larger `hi`, with a law that holds there. The search range is not the range of the law: `re_bed` warns when a root lies above `re_max` (default {SD.RE_LAW_MAX:g}, the limit of eq. 21; pass the limit of another law, or `None`). With eq. 21 at phi = 0.6 and Ar/18 = 8e5 the root is Re = {re_over:.0f} and the function warns.

**The Ergun and Wen-Yu switch.** Beetstra et al. (p. 493) reprint the hybrid rule they attribute to Gidaspow: Ergun above phi = 0.2, Wen-Yu below, with "a discontinuity" at the switch. Both laws are here, so the jump can be read off: at phi = 0.2 Ergun's drag is {jump[1e-6]:.2f} times Wen-Yu's in the limit of small Re, {jump[1.0]:.2f} at Re = 1, {jump[10.0]:.2f} at 10, {jump[100.0]:.2f} at 100 and {jump[1000.0]:.2f} at 1000.""")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

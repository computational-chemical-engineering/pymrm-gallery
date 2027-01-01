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
# title: "Alkaline hydrolysis of PET: two rate constants a factor of 140 apart at 120 °C (Wan 2001; Kumar and Guria 2005)"
# description: "Two printed surface rate constants for dissolving PET bottle flakes in hot KOH, a factor of about 140 apart at 120 °C with Kumar and Guria's surface factor λ included, put on one count of moles; what extra KOH and what 20 °C more bring in the two sets of runs; and a settled heap of flakes in still liquid as a test of slow diffusion."
# categories: [sec:B, struct:S1, struct:S12, struct:S4, tier:T1, data:tier4]
# date: 2026-12-29
# ---
#
# # Alkaline hydrolysis of PET: two rate constants a factor of 140 apart at 120 °C (Wan 2001; Kumar and Guria 2005)
#
# **Catalog ID:** `B3.13` · **Structures:** `S1`, `S12`, `S4` · **Tier:** T1
#
# **Two papers print a rate constant for dissolving PET bottle flakes in hot potassium hydroxide (KOH); at `120 °C` and `4 mol`
# KOH per repeat unit they differ by a factor of about 140, with Kumar and Guria's factor λ for the KOH at the surface
# included (178 without it). Nearly all of it is a way of counting: Kumar and Guria (2005) use a solid density in moles of whole polymer chains, Wan, Kao and Cheng (2001) count repeat units, and with repeat units in both a factor of
# about 1 to 5 is left, depending on the area assumed for the pieces (flakes `0.25` to `0.39 mm` thick, or spheres). Extra KOH acts differently in the two sets of runs:
# `4` in place of `2 mol` per unit in the same liquid makes the step from `3.3` to `20 %` dissolved 2.6 times shorter in Wan et al.
# (`120 °C`) and 1.15 times in Kumar and Guria (`130 °C`). Slow diffusion of KOH in a settled heap of flakes does not explain the small effect: in the four heaps computed here, with a
# first-order surface reaction, `4` in place of `2 mol` still makes this step 1.9 to 2.9 times shorter, whether the KOH starts between the pieces too or only above them. Before paying for more KOH,
# run the same amount of flakes in the same volume at two KOH concentrations, at your temperature and stirring, up to the conversion you need.**
#
# PET, poly(ethylene terephthalate), is the plastic of drink bottles: a long chain of one small group of atoms, the
# repeat unit, joined by ester bonds that KOH cuts. Dissolving `1 mol` of repeat units takes `2 mol` KOH. The constants are
# compared at `120 °C` and a charge of `4 mol` KOH per mole of repeat units; for Kumar and Guria that is the product of
# their constant and their coefficient lambda at this charge. The effect of KOH is the step from `2` to `4 mol` per unit,
# read between `3.3` and `20 %` conversion, at `120 °C` in Wan et al. and `130 °C` in Kumar and Guria. The two papers
# also differ in the effect of temperature (Results). The heap is this page's own model, with a vessel size, a packing
# and a diffusivity that are CHOSEN.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.5"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "B3.13-pet-alkaline-hydrolysis-rate-constants"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_coefficient_matrix, NumJac and newton for the
# heap, checks.find_roots. numpy and scipy: the closed forms, the fits and the second route.
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian, observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
COLOR = {1.0: "#8a8984", 2.0: "#2a78d6", 4.0: "#eb6834", 6.0: "#4a3aa7"}


def md(text):
    display(Markdown(text))


# %% [markdown]
# ## Background
#
# Bottles come back as flakes, pieces of a few tenths of a millimetre thick. In hot KOH solution the solid dissolves
# from its surface: each repeat unit takes two KOH and gives ethylene glycol and the potassium salt of terephthalic
# acid, both dissolved. To size a reactor one needs moles dissolved per area and time, and how that rate depends on KOH.
#
# Wan, Kao and Cheng (2001) stirred `15 g` of flakes in `90 mL` of solution at `120`, `140` and `160 °C`. Kumar and
# Guria (2005) heated `1 g` of sieved pieces in `10 mL` in a small autoclave in an oil bath at `383` to `408 K`. They
# know the paper of Wan et al. and criticise its model: a constant surface area "is not true during hydrolysis of PET
# particles", and it takes the KOH concentration at the surface equal to that in the bulk (p. 238). They do not compare the
# two constants. This page does, and asks what the two sets of runs say about paying for more KOH.

# %% [markdown]
# ## The published model
#
# `X` is the conversion of PET, `M` the moles of KOH charged per mole of repeat units (the charge), `C` the KOH
# concentration. The code names are given in brackets.
#
# **Wan et al.** take a constant area (p. 512). Their Eq. 3, first order in KOH, is
#
# $$2 k\,\frac{N_{As}}{V}\,t = \ln\frac{M-2X_0}{M-2X}\qquad(\texttt{kt\_flat})$$
#
# with $X_0$ the conversion when the vessel is hot. The area is the weight divided by the density and by the
# thickness ($N_{As}$, `wan_area`): that is one face of each flake. A second-order form (Eq. 4) fits each run better (R² above `0.996` against `0.989`), but its constant varies more with the charge, so the paper takes Eq. 3 (p. 512).
#
# **Kumar and Guria** take spheres that shrink (Eqs. 5 to 8, p. 240):
#
# $$-\rho_A\frac{dr}{dt}=b\,k\,\lambda\,C,\qquad
# \frac{dX}{dt}=K\,(M-2X)(1-X)^{2/3},\qquad K=\frac{3\,b\,\lambda\,k\,N_{A0}}{\rho_A r_0 V_0}$$
#
# with $b=0.5$ and $\rho_A=52.3426$ mol/m³. The coefficient λ is the ratio of the KOH concentration at the surface to that
# in the bulk. They determine one λ for each charge: `1.005`, `1.288`, `2.798` and `4.690` at `6`, `4`, `2` and
# `1 mol` KOH per unit (p. 249). The integrated forms are their Eqs. 9 to 12 (`kt_sphere`).
#
# **What the density counts.** The printed `52.34 mol/m³` is `1385.4 kg/m³` divided by the molar mass of a whole chain.
# Their Eq. 13 gives that mass as `26.4679 kg/mol`, and the quotient agrees with the printed `52.3426` within half a unit
# of its last digit, so the density counts chains. With it, b k λ C is the moles of chains dissolved per area and time.
# The view that the reaction runs mainly at the chain ends does not settle the count. Kumar and Guria hold it ("the major
# hydrolytic decomposition reaction occurs at the polymer chain end section of the PET surface", p. 242; on p. 239 they
# also write of "random scission of ester linkage on the solid PET surface"). Wan et al. hold it too ("However, the
# reaction occurring on the polymer chain end section should be the major reaction", p. 513) and count repeat units. By
# Eqs. 1 to 3 of Kumar and Guria (p. 239) each two KOH release one repeat unit. Their text defines $N_A$ as moles of
# repeating units (p. 240); on that count the density is `7216 mol/m³` and the constant 138 times larger. The conversion
# curves are the same either way. The paper calls it "the molar density of PET particles" (p. 240); we found no statement of which moles it counts.
# The question returns in a later paper. López-Fonseca et al. (2009, doi `10.1016/j.cej.2008.09.039`) write their rate in moles of repeat units
# (Eq. 4, p. 290) and calculate their constants with a molar density of PET of `76.4 mol/m³` (p. 292). At the `1385.4 kg/m³` of Kumar and Guria that corresponds to about
# `18 kg/mol`, the size of a chain; a repeat unit has `0.192 kg/mol`. We found no statement there of which moles the density counts. So look at the count there too before you compare constants.
#
# **A settled heap (this page's own addition; neither paper contains it).** We found no stirring inside the autoclave
# mentioned by Kumar and Guria; the oil bath around it has an agitator (p. 241). They do not say that the pieces lay in a heap. They take the surface
# reaction as the slow step: it is an assumption of their model (p. 239), and from the effect of the size of the pieces they conclude that the kinetics
# was "controlled by chemical reaction alone" (p. 242). They write that the KOH concentration has a "marked effect on depolymerization kinetics" (p. 245), which they read as "in accord with the kinetically controlled model"; "small" is this page's word, against a rate proportional to KOH. The heap is another test of the same question. The
# question here is only what a heap would do. Pieces lie on the bottom, $0<x<h$, under clear liquid up to $H$. KOH moves
# by diffusion alone:
#
# $$\varepsilon\frac{\partial c}{\partial t}=\frac{\partial}{\partial x}\Big(D_e\frac{\partial c}{\partial x}\Big)
# -2\rho\phi_0\,r,\qquad \frac{\partial s}{\partial t}=-r,\qquad
# r=\frac{3k_A}{\rho a_0}\,c^{\,n}s^{2/3},\qquad X=1-\bar s$$
#
# with $s$ the undissolved fraction of the pieces, $\phi_0$ the solid fraction of the heap, $\varepsilon=1-\phi_0$ and
# $D_e=D\varepsilon^{1.5}$ in the heap, $\varepsilon=1$ and $D_e=D$ above it, $\rho$ in repeat units and no flux at the bottom and at the liquid surface.
# The liquid volume is constant, as in both papers. For $D\to\infty$ this is Kumar and Guria's Eq. 7.
# At the start every piece is whole and the KOH is spread evenly through all the liquid, also between the pieces.

# %% [markdown]
# ## Parameters and assumptions
#
# Printed constants stand in one dictionary (`model.Config`) with their units; the page numbers were checked on the
# page images. CHOSEN by this page, not printed in the papers:
#
# - the heap: solid fraction `0.25`, inner diameter of the vessel `15` or `25 mm`, KOH diffusivity `1e-8` or `3e-9 m²/s`
#   (the lower value is near that of the ions at room temperature, the higher allows for hot water);
#   the first-order constant of the heap is the printed set at `403 K` and 4 mol KOH per unit;
# - the flat reading of Kumar and Guria's pieces: squares of `1 mm`, as thick as Wan's flakes (`0.39 mm`); `0.25 mm` as a second, thinner choice;
# - the molar mass of a repeat unit, `0.19199 kg/mol`, from the `1 g` and `5.2085e-3 mol` of Kumar and Guria, for both papers;
# - the windows of conversion in which times are compared. `3.3 %` is the first point of Wan's run with 4 mol.
#
# Free convection, swelling and the change of the heap's height are not in the heap model.
# The limits that decide pass or fail were set before the final run, with approximate values known.

# %%
CFG = M.Config()
HEAP = M.HeapCase()
md(f"""| quantity | value |
|---|---|
| repeat units per volume of solid, Kumar and Guria | {CFG.rho_unit:.0f} mol/m³ |
| repeat units per chain | {CFG.chain_length:.1f} |
| KOH per unit of M, Wan et al. / Kumar and Guria | {M.koh_units(CFG)[0]:.0f} / {M.koh_units(CFG)[1]:.0f} mol/m³ |
| surface constant in the heap, per repeat unit, `403 K` | {HEAP.kA:.3e} m/h |
| heap height and liquid height, `25 mm` vessel | {1e3*HEAP.height:.2f} and {1e3*HEAP.depth:.2f} mm |
| the same, `15 mm` vessel | {1e3*replace(HEAP, vessel=0.015).height:.2f} and {1e3*replace(HEAP, vessel=0.015).depth:.2f} mm |""")

# %% [markdown]
# ## The data
#
# Table 4 of Wan et al. is printed and was transcribed. Kumar and Guria give their conversions in figures only; their
# Figs. 3 (size), 5 (charge) and 6 (temperature) were digitised with a reading error of `0.3` conversion points, `0.5`
# where symbols overlap (at `1` and `2 h`). The run with 4 mol at `403 K` is drawn in all three figures.
# The legend of Fig. 6 prints `303 K` for the run that the text (p. 245) and the legend of Fig. 11 give as `393 K`.
# The clocks differ: Wan's starts when the vessel is hot, with some PET already dissolved; Kumar and Guria's
# vessels are heated in the bath (p. 241) and their curves start at zero conversion.


# %%
def runs(name, key, t, x, scale):
    d = load_data(name, page=PAGE)
    print(cite_data(load_meta(name, page=PAGE)))
    return {float(k): (g[t].to_numpy(float), g[x].to_numpy(float) * scale) for k, g in d.groupby(key)}


WAN = runs("wan-2001-table4.csv", "koh_per_unit", "time_min", "conversion", 1.0)
FIG3 = runs("kumar-guria-2005-fig3.csv", "size_m", "time_h", "conversion_percent", 0.01)
FIG5 = runs("kumar-guria-2005-fig5.csv", "koh_per_unit", "time_h", "conversion_percent", 0.01)
FIG6 = runs("kumar-guria-2005-fig6.csv", "temperature_K", "time_h", "conversion_percent", 0.01)
DATA = (WAN, FIG3, FIG5, FIG6)


lo_c, hi_c = (M.koh_units(CFG)[1] * m for m in (1.0, 6.0))
md(f"""**What the runs hold fixed.** Wan et al. used `15 g` of flakes in `90 mL` for the three charges (Table 3, p. 511; p. 512 treats the volume and the PET per volume as constants):
twice the KOH is twice the concentration in the same liquid. Kumar and Guria print the amounts for 4 mol only (`1.0 g` of pieces, `1.1667 g` KOH, `10 mL`, p. 241). The starting
concentrations of their Fig. 10, about `520` to `3100 mol/m³`, are those of `1 g` in `10 mL` at the four charges ({lo_c:.0f} to {hi_c:.0f}).
Wan et al. also ran `5` to `25 g` of PET in `90 mL` at `1.73 mol/L` and found nearly the same conversion, `8 %` after half an hour (p. 511):
over that first half hour the KOH concentration counts, not the KOH per repeat unit.

**Left out.** Wan et al. at `140` and `160 °C`, for the constants only (Figs. 2 and 4: one charge, so nothing on KOH). Their Table 3 matches the `30 min` rows of Table 4 (`3.6`, `8.6`, `17.8 %` against `3.7`, `8.6`, `17.8 %`), so it is no second test. The point at `60 min` with 4 mol in their Figs. 2 and 3, close to `30 %`, is not in Table 4 and is not used.""")

# %% [markdown]
# ## PyMRM implementation
#
# The heap is the only part that needs a grid. `model.Heap` has two fields per cell, KOH and the undissolved fraction.
#
# - The surface of the heap is a cell face; the cells widen smoothly away from it.
# - `construct_grad` with `dc/dx = 0` at both ends (`a = 1, b = 0, d = 0`, outward normal) and `construct_div` with
#   `nu = 0` (a straight column) give one constant diffusion matrix. At the heap surface the face diffusivity is the harmonic mean. The
#   face coefficient of the undissolved fraction is zero, because the solid does not move.
# - `NumJac` differences the local rate; `newton` solves both fields together in each step of backward Euler.
# - The numbers on the page are extrapolated from `40` and `80` cells and from `48`, `96` and `192` steps per `8 h`.
#
# Before any result, every row of an independent check table (written without this page's code and without pymrm) must be reproduced.

# %%
BASE, Q = M.paper_claims(DATA, CFG)
CASES = [(1e-8, 0.025), (3e-9, 0.025), (1e-8, 0.015), (3e-9, 0.015)]  # D in m2/s, vessel diameter in m


def limits(cases, n=1.0, **kw):
    return {c: M.heap_limit(replace(HEAP, D=c[0], vessel=c[1], n=n, **kw)) for c in cases}


FIRST = limits(CASES)
ABOVE = limits(CASES, start="above")  # the same KOH, only in the clear liquid above the heap
WEAK = limits([(1e-8, 0.025), (1e-8, 0.015)], n=0.28)


def check_rows():
    w, k, c = Q["wan"], Q["kumar"], Q["count"]
    o = {f"Kt_X0.3_M{m}": M.kt_sphere(0.3, float(m)) for m in (6, 4, 2, 1)}
    o |= {"mw_mark_houwink": 3.61e4 * CFG.k_viscosity**1.46, "rho_chain": CFG.k_density / CFG.k_chain,
          "rho_repeat_unit": CFG.rho_unit, "density_factor": CFG.chain_length, "k_wan_one_face_m_h": c["one_face"],
          "ratio_printed": c["against_k"], "kA_kumar_radius": c["kA_radius"], "ratio_radius": c["radius"],
          "ratio_diameter": c["diameter"], "dig_ratio_flake": c["flake"]}
    o |= {f"wan_slope_M{m}": w["slopes"][float(m)] for m in (1, 2, 4)}
    o |= {"wan_slope_mean": w["mean"], "wan_slope_sd": w["sd"], "wan_R2_min": w["R2_min"],
          "wan_area_cm2": M.wan_area(CFG), "wan_slope_from_table5": w["slope_table5"],
          "wan_slope_order": w["slope_order"], "wan_E_exactT_kJ": w["E_exact"], "wan_A_exactT": w["A_exact"],
          "wan_E_roundedT_kJ": w["E_rounded"], "wan_A_roundedT": w["A_rounded"],
          "kumar_E_over_R": k["E_over_R"], "kumar_k0": k["k0"], "dig_size_exponent": k["size_exponent"]}
    o |= {f"dig_fig5_lamk_M{m}": k["fig5"][float(m)] for m in (6, 4, 2, 1)}
    o |= {f"dig_fig6_k_{T}K": k["fig6"][float(T)] for T in (408, 403, 393, 383)}
    o |= {f"dig_fig3_lamk_{1e3*d:g}mm": v for d, v in k["fig3"].items()}
    for lo in (0.033, 0.05):
        o[f"wan_time_ratio_2to4_{lo:g}"] = M.step_ratio(WAN, 2.0, 4.0, lo, 0.2, False)
        o[f"dig_kumar_time_ratio_2to4_{lo:g}"] = M.step_ratio(FIG5, 2.0, 4.0, lo, 0.2, True)
    o["first_order_time_ratio_2to4"] = M.law_step_ratio(2, 4, 0.033, 0.2)
    o["kumar_printed_lambda_power"] = Q["lambda_power"]
    for tag, row in (("kumar", "dig_kumar"), ("wan", "wan")):
        for g in ("flat", "sphere"):
            f = Q["fit"][tag, "power", g]
            o |= {f"{row}_power_{g}": f["q"][0], f"{row}_rms_power_{g}": f["rms"],
                  f"{row}_rms_first_{g}": Q["fit"][tag, "first", g]["rms"],
                  f"{row}_rms_first_own_K_{g}": Q["own"][tag, g],
                  f"{row}_power_loo_min_{g}": Q["loo"][tag, g][0], f"{row}_power_loo_max_{g}": Q["loo"][tag, g][1]}
    o["KOH_mol_m3_per_unit_wan"], o["KOH_mol_m3_per_unit_kumar"] = M.koh_units(CFG)
    o |= {f"dig_rate_ratio_{n}_C{C:g}": v for C, d in Q["same_C"].items() for n, v in d.items()}
    o |= {f"dig_{f}_rms_{g}": Q["own"][f, g] for f in ("fig3", "fig6") for g in ("flat", "sphere")}
    hours = M.kt_sphere(0.485, 4.0) / (3 * CFG.k_b * CFG.lam(4.0) * CFG.k_of_T(393.0) * CFG.k_units
                                       / (CFG.k_rho_molar * CFG.k_size * CFG.k_volume))
    kA = CFG.k_b * CFG.lam(4.0) * CFG.k_of_T(403.0) * CFG.factor
    o |= {"hours_printed_density": hours, "hours_repeat_unit_density": hours * CFG.factor, "cell_kA403": kA,
          "cell_mixed_X8": M.mixed_conversion(8 * replace(HEAP, kA=kA).K, 4.0)}
    for n, table in ((1, FIRST), (0.28, WEAK)):
        for (D, v), (q, _) in table.items():
            tag = f"n{n:g}_D{D:.0e}_dia{1e3*v:.0f}"
            o |= {f"heap_X2_M4_{tag}": q[0], f"heap_X8_M4_{tag}": q[1], f"heap_X8_M2_{tag}": q[2],
                  f"heap_time_ratio_{tag}": q[3]}
    o["mixed_time_ratio_n1"] = M.law_step_ratio(2, 4, 0.033, 0.2, 1.0, 2 / 3)
    o["mixed_time_ratio_n0.28"] = M.law_step_ratio(2, 4, 0.033, 0.2, 0.28, 2 / 3)
    weak = replace(HEAP, n=0.28)
    f = M.law_rate("power", np.array([4.0]), 2 / 3)
    o["mixed_X8_M4_n0.28"] = M._march_law(lambda X: weak.K * f(X, [0.28]), np.zeros(1), np.array([[8.0]]), 200)[0, 0]
    return o


ROWS = check_rows()
assert_check_values(ROWS, page=PAGE)
MIXED = {pair: M.law_step_ratio(*pair, 0.033, 0.2, 1.0, 2 / 3) for pair in ((2.0, 4.0), (1.0, 2.0))}
MIXED_X8 = {m: M.mixed_conversion(8 * HEAP.K, m) for m in (2.0, 4.0)}
print(f"check rows reproduced: {len(ROWS)} of {len(load_data('check_values.csv', page=PAGE))}")

# %% [markdown]
# ## Results
#
# ### Most printed constants return

# %%
b = BASE
kw_, ks = Q["wan"], Q["kumar"]
md(f"""**Wan et al.** Straight lines through the first point of each run, as Eq. 3 asks and Fig. 4 shows, have slopes of {b['wan_slope_M1_e3']:.2f}, {b['wan_slope_M2_e3']:.2f} and
{b['wan_slope_M4_e3']:.2f} (all 1e-3 per min) at 1, 2 and 4 mol KOH per unit. Their mean and standard deviation are {b['wan_mean_e3']:.2f} ± {b['wan_sd_e3']:.2f}; the paper prints
`2.1 ± 0.3`. The smallest R² is {b['wan_R2_min']:.4f} (printed: "above 0.989"). The constant of Table 5 at `120 °C`, with one face as the area, gives
{b['wan_slope_table5_e3']:.2f}, the slope of the run with 4 mol. The slope rises with the charge; the paper calls this a "slight difference" and gives two possible
reasons (p. 512): the reaction volumes "were not correctly estimated", because ideal solutions were assumed, and the area per volume
"was not easily controlled to be equal during the reaction".

**Kumar and Guria.** Lines with a free intercept through the digitised points of Figs. 5 and 6, with their Eq. 8, their density and the listed size as $r_0$, return the
eight printed constants (four charges, four temperatures) within {100*b['kumar_worst']:.1f} %.

The four sizes of Fig. 3 do not: the same rule gives {', '.join(f'{ks["fig3"][d]*1e6:.2f}' for d in sorted(ks["fig3"], reverse=True))}e-6 m/h
for `1.68`, `1.2`, `1.0` and `0.70 mm`, where the paper has an average of `1.68e-6 m/h` and "almost identical values" (p. 246). The largest departure
from that average is {100*b['fig3_dev']:.0f} %. We did not find the reason. Read by eye on the page image, the slopes of the lines of their Fig. 7 (p. 247), multiplied by the size, are not equal either (reading error about 2 %). They stand in the same order as the four values above, highest for `1.68 mm` and lowest for `0.70 mm`, with `1.0 mm` above `1.2 mm`, where their Fig. 8 shows a flat line.""")

# %% [markdown]
# ### On one count of moles, a factor of about 1 to 5 is left at 120 °C, depending on the area assumed

# %%
c = Q["count"]
md(f"""At `120 °C` and 4 mol KOH per unit, Wan's constant is `3.32e-7 L/min/cm²` = {c['one_face']:.3e} m/h. Kumar and Guria's is λk = `1.288 × 1.12e-6` = {CFG.lam(4.0)*CFG.k_of_T(393.0):.3e} m/h.

| step | Wan / Kumar and Guria |
|---|---|
| as printed, λk | {b['printed_ratio']:.1f} |
| both per repeat unit (divide by {b['factor']:.2f}) | {b['after_count']:.4f} |
| area: spheres, the listed size is the radius | {b['ratio_radius']:.2f} |
| area: spheres, the listed size is the diameter | {b['ratio_diameter']:.2f} |
| area: flat squares, 1 mm x 0.39 mm | {b['ratio_flake']:.2f} |

For the last row the constant is fitted again, with a constant area, to the run at `393 K` of Fig. 6; it is not the area alone. It takes the thickness of Wan's flakes, `0.39 mm`; Kumar and Guria print none, and at `0.25 mm` it is {b['ratio_flake_thin']:.1f}. If Wan's flakes had the density
that Kumar and Guria measured (a factor of {b['density_ratio']:.2f}), the three rows would be {b['ratio_radius_kd']:.2f}, {b['ratio_diameter_kd']:.2f} and {b['ratio_flake_kd']:.2f}.

The comparison with k alone, the value for concentrated KOH, starts at {b['against_k']:.0f}. In the second row two conventions cancel: the factor $b = 1/2$ of Kumar
and Guria, and the one face that Wan's area rule counts where a flake has two. That this row is so close to 1 is a coincidence of conventions, not a confirmation. The last
three rows use the whole surface of the pieces in both papers. Kumar and Guria list "average particle diameters (r0)" (p. 241) and put the same
numbers in Eq. 8 as $r_0$, the start of the radius; their Fig. 4 plots half of them. The runs do not tell which area is right: over the four sizes of Fig. 3 the rate goes
as the size to the power {b['size_exponent']:.2f} ± {b['size_exponent_ci']:.2f} (95 %, four points), which includes -1 (sphere) and {b['flat_size_exponent']:.2f} (flat squares);
Kumar and Guria read an inverse proportion (p. 242). One constant area describes the curves better than a shrinking sphere (rms in Fig. 5, with a constant for each run:
{b['rms_kumar_own_flat']:.1f} against {b['rms_kumar_own_sphere']:.1f} points).

These ratios are at equal charge, not at equal concentration: 4 mol per unit is {4*M.koh_units(CFG)[0]/1e3:.2f} mol/L in Wan's vessel and {4*M.koh_units(CFG)[1]/1e3:.2f} mol/L in the other. At one KOH concentration, with
the power laws of the next section (flat pieces at `0.39 mm`), the ratio of the rates is {b['same_C_870_radius']:.2f} to {b['same_C_870_flake']:.2f} at `0.87 mol/L` and {b['same_C_3100_radius']:.2f} to {b['same_C_3100_flake']:.2f} at `3.1 mol/L`, again over
the three areas.""")

fig, ax = plt.subplots(figsize=(7.6, 3.0))
labels = ["as printed (λk)", "one count, printed\narea conventions", "whole surface,\nsize = radius",
          "whole surface,\nsize = diameter", "whole surface,\nflat squares"]
vals = [b["printed_ratio"], b["after_count"], b["ratio_radius"], b["ratio_diameter"], b["ratio_flake"]]
ax.hlines(range(5), 1, vals, color=["#8a8984", "#2a78d6", "#eb6834", "#eb6834", "#eb6834"], lw=3)
ax.scatter(vals, range(5), color=["#8a8984", "#2a78d6", "#eb6834", "#eb6834", "#eb6834"], s=55, zorder=3)
for i, v in enumerate(vals):
    ax.annotate(f"{v:.0f}" if v > 10 else f"{v:.2f}", (v, i), xytext=(9, 0), textcoords="offset points", va="center")
ax.set(xscale="log", xlim=(0.8, 400), yticks=range(5), yticklabels=labels,
       xlabel="constant of Wan et al. / constant of Kumar and Guria (120 °C, 4 mol KOH per unit)",
       title="Counting repeat units in both papers removes nearly all of the factor")
ax.invert_yaxis()
plt.tight_layout()
plt.show()

# %% [markdown]
# ### The factor between the two constants grows with temperature

# %%
md(f"""20 °C more raises the printed constant {b['wan_T_factor']:.2f} times in Wan et al. (`120` to `140 °C`, Table 5) and {b['kumar_T_points']:.2f} times in Kumar and Guria
(`110` to `130 °C`, p. 249; their own fitted slope of `3537.7 K` gives {b['kumar_T_fit']:.2f}). Wan et al. print an activation energy of `69 kJ/mol` (p. 512); the slope of Kumar and Guria corresponds to {8.314e-3 * 3537.7:.0f} kJ/mol. So the factor between the two constants grows. At `130 °C`, with Wan's constant interpolated in 1/T between `120` and `140 °C`, it is {b['ratio130_printed']:.0f} with λ, and {b['ratio130_min']:.1f} to {b['ratio130_max']:.1f} over the three readings of the area (flat pieces at `0.39 mm`).
The cause is not established.""")

# %% [markdown]
# ### Extra KOH: a large effect in one set of runs, a small one in the other

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharex=True, sharey=True)
for ax, rr, tscale, s0, name, key in (
        (axes[0], WAN, 1 / 60, False, "Wan et al., 120 °C", "step_wan_3.3_20"),
        (axes[1], FIG5, 1.0, True, "Kumar and Guria, 130 °C", "step_kumar_3.3_20")):
    for m, (t, X) in rr.items():
        t, X = (M.with_start((t, X)) if s0 else (t, X))
        main = m in (2.0, 4.0)
        ax.plot(t * tscale, 100 * X, marker="o", ls={1.0: ":", 6.0: "--"}.get(m, "-"), color=COLOR[m] if main else "#8a8984",
                ms=5 if main else 3.5, lw=2 if main else 1.3, label=f"{m:g} mol KOH per unit")
    for m, y in ((2.0, 25.5), (4.0, 28.0)):
        t, X = (M.with_start(rr[m]) if s0 else rr[m])
        a, e = (np.interp(v, X, t) * tscale for v in (0.033, 0.20))
        ax.annotate("", (e, y), (a, y), arrowprops={"arrowstyle": "<->", "color": COLOR[m], "lw": 1.8})
        ax.text(e + 0.06, y, f"{e - a:.2f} h", color=COLOR[m], va="center", fontsize=9,
                bbox={"fc": "white", "ec": "none", "pad": 1})
    ax.axhspan(3.3, 20, color="0.5", alpha=0.10, lw=0)
    ax.set(title=f"{name}: {b[key]:.2f} times faster", xlabel="time, h", xlim=(0, 4.3), ylim=(0, 30))
axes[0].set_ylabel("conversion of PET, %")
axes[1].legend(fontsize=8, loc="lower right")
fig.suptitle("Time from 3.3 to 20 % conversion (grey band) with 2 and with 4 mol KOH per repeat unit", fontsize=10)
plt.tight_layout()
plt.show()

table = "\n".join(f"| {lo:g} to {hi:g} % | {b[f'step_wan_{lo:g}_{hi:g}']:.2f} | {b[f'step_kumar_{lo:g}_{hi:g}']:.2f} | "
                  f"{M.law_step_ratio(2, 4, lo/100, hi/100):.2f} |" for lo, hi in ((3.3, 20), (5, 20), (3.3, 10), (10, 20)))
table += f"\n| 20 to 50 % | not reached | {b['step_kumar_20_50']:.2f} | {M.law_step_ratio(2, 4, 0.2, 0.5):.2f} |"
wk, kk = (u / 1e3 for u in M.koh_units(CFG))
md(f"""Factor by which 4 instead of 2 mol KOH per repeat unit shortens a step in conversion, read from the points with straight lines between them, no model:

| step | Wan et al. | Kumar and Guria | rate proportional to KOH |
|---|---|---|---|
{table}

A reading error of 0.5 points in every digitised point gives the {b['step_kumar_3.3_20']:.2f} a standard error of {b['step_kumar_error']:.2f}; the two other drawings of the run with 4 mol give {b['step_copy_fig3']:.2f}
and {b['step_copy_fig6']:.2f}. The step from 10 to 20 % lies after the first hour in both runs of Kumar and Guria, so what happens in the first hour, when the vessel heats up, does not make the small factor. From 1 to 2 mol, Wan's runs give
{b['step_wan_low']:.2f} (`3.7` to `10.2 %`; proportional: {M.law_step_ratio(1, 2, 0.037, 0.102):.2f}), at {wk:.2f} and {2*wk:.2f} mol/L, near the {2*kk:.2f} and {4*kk:.2f} mol/L of Kumar and Guria's step from 2 to 4 mol.

**How the authors put it.** Wan et al. find the rate "roughly proportional to the concentration of potassium hydroxide" (p. 511). Kumar and Guria write that "bulk concentration has a
marked effect on depolymerization kinetics" (p. 245): from 1 to 6 mol the conversion after `8 h` rises from {100*FIG5[1.0][1][-1]:.0f} to {100*FIG5[6.0][1][-1]:.0f} %. "Small" is this page's word, against a rate proportional to
KOH. Their model does carry it: λ falls as the charge rises, so λ times the starting concentration changes little ({Q['lambda_C'].min()/1e3:.1f} to {Q['lambda_C'].max()/1e3:.1f} mol/L over the four charges). They say that a constant λ holds "only at higher molar
concentrations of KOH" and at lower conversions (p. 245). They read λ as an equilibrium at the surface (p. 240) that rises with dilution (p. 245): KOH at the surface up to {b['lambda_max']:.1f} times that in the liquid.
λ comes from these runs, so they do not test this reading. The printed λ alone would give a factor of {b['step_lambda']:.2f} for the step from 3.3 to 20 %, the points give {b['step_kumar_3.3_20']:.2f}: the lines behind λ do not have to pass through the start.""")

# %%
md(f"""**One law for all runs of a paper.** With a rate proportional to $C^n$ and one constant per paper (rms difference in conversion points; flat pieces, then spheres):

| law | Wan, Table 4 | Kumar and Guria, Fig. 5 |
|---|---|---|
| power n, fitted | n = {b['power_wan_flat']:.2f}, {b['power_wan_sphere']:.2f}; rms {b['rms_wan_power_flat']:.1f}, {b['rms_wan_power_sphere']:.1f} | n = {b['power_kumar_flat']:.2f}, {b['power_kumar_sphere']:.2f}; rms {b['rms_kumar_power_flat']:.1f}, {b['rms_kumar_power_sphere']:.1f} |
| n = 1, one constant | {b['rms_wan_first_flat']:.1f}, {b['rms_wan_first_sphere']:.1f} | {b['rms_kumar_first_flat']:.1f}, {b['rms_kumar_first_sphere']:.1f} |
| n = 1, a constant for every run (their way) | {b['rms_wan_own_flat']:.1f}, {b['rms_wan_own_sphere']:.1f} | {b['rms_kumar_own_flat']:.1f}, {b['rms_kumar_own_sphere']:.1f} |
| C/(1 + k'C) | | {b['rms_kumar_saturating_flat']:.1f}, {b['rms_kumar_saturating_sphere']:.1f} |
| n = 1, all runs started at one KOH concentration | | {b['rms_kumar_equal_flat']:.1f}, {b['rms_kumar_equal_sphere']:.1f} |

Leaving out one run at a time, the power stays between {b['power_wan_loo_min']:.2f} and {b['power_wan_loo_max']:.2f} for Wan and between
{b['power_kumar_loo_min']:.2f} and {b['power_kumar_loo_max']:.2f} for Kumar and Guria; the runs with 2 and 4 mol alone give
{b['power_kumar_two_min']:.2f} to {b['power_kumar_two_max']:.2f}, and the printed λ alone {b['power_lambda']:.2f}. With the exponent of (1 - X) free as well, the fit gives a power of {b['free_power']:.2f}, an exponent of {b['free_area_exponent']:.2f} and an rms of {b['rms_free']:.1f}. So a power
between 0.1 and 0.3 describes the runs of Kumar and Guria. It is a description: a rate that saturates does nearly as well.

Wan's power is a number *between* runs. Fitted inside one run it is {b['wan_inside_min']:.1f} to {b['wan_inside_max']:.1f}: within a run the rate falls faster than a power near 1.2 allows. The two R² of Wan et al. (p. 512: `0.996` for Eq. 4 against `0.989` for Eq. 3) point the same way. The cause is not established.

**A rival reading for Kumar and Guria.** The recipe is printed for 4 mol only (p. 241). Had the other charges been made with one KOH concentration and different amounts of PET, a proportional rate with one constant would leave
{b['rms_kumar_equal_flat']:.1f} to {b['rms_kumar_equal_sphere']:.1f} points, not far from the power law. Three things speak against it. The caption of their Fig. 5 is "Effects of bulk concentration of KOH solution on PET depolymerization". Their Fig. 10 plots the four charges at starting concentrations of about `520`, `1040`, `2080` and `3120 mol/m³`. And inside the run
with 2 mol the KOH falls to {100*b['koh_left_inside']:.0f} % of its value at `1 h`, while the rate stays between {b['rate_inside_min']:.1f} and {b['rate_inside_max']:.1f} points per hour from `1` to `8 h`.""")

# %% [markdown]
# ### Over this step a settled heap, soaked with the solution at the start, makes extra KOH count for more

# %%
REFIT_D = (1e-7, 1e-8, 1e-9)
REFIT = {(D, v): M.heap_refit(FIG5, D, v) for D in REFIT_D for v in (0.025, 0.015) if v == 0.025 or D == 1e-8}
OTHER = {f: limits([(1e-8, 0.025), (3e-9, 0.025)], solid=f) for f in (0.15, 0.40)}
LOW = {cs: M.heap_limit(replace(HEAP, D=cs[0], vessel=cs[1]), pair=(1.0, 2.0)) for cs in (CASES[0], CASES[3])}


def scan(n=1.0, exponents=np.arange(-10, -6.9, 0.5)):
    """Time ratio 2 -> 4 mol against D, 20 cells, 48 and 96 steps extrapolated."""
    out = {}
    for v in (0.025, 0.015):
        for D in 10.0 ** exponents:
            cs = replace(HEAP, D=D, vessel=v, n=n)
            out[D, v] = 2 * M.heap_numbers(cs, 20, 96)[0][3] - M.heap_numbers(cs, 20, 48)[0][3]
    return out


SCAN = scan()
LATE = M.spectral_numbers(HEAP, lo=0.4, hi=0.7)[3]
LATE_MIXED = M.law_step_ratio(2, 4, 0.4, 0.7, 1.0, 2 / 3)


def mixed28(m):
    """X(8 h) in % of a mixed vessel with the surface power 0.28 and the charge m."""
    f = M.law_rate("power", np.array([m]), 2 / 3)
    return 100 * M._march_law(lambda X: replace(HEAP, n=0.28).K * f(X, [0.28]), np.zeros(1), np.array([[8.0]]), 200)[0, 0]


MIXED28 = M.law_step_ratio(2, 4, 0.033, 0.2, 0.28, 2 / 3)
drop = 100 * (MIXED_X8[4.0] - FIRST[CASES[0]][0][1])
rows = "\n".join(f"| 1 | {D:.0e} | {1e3*v:.0f} | {100*q[1]:.1f} | {100*q[2]:.1f} | {q[3]:.2f} |" for (D, v), (q, _) in FIRST.items())
rows += f"\n| 0.28 | mixed | | {mixed28(4.0):.1f} | {mixed28(2.0):.1f} | {MIXED28:.2f} |\n" + "\n".join(f"| 0.28 | {D:.0e} | {1e3*v:.0f} | {100*q[1]:.1f} | {100*q[2]:.1f} | {q[3]:.2f} |" for (D, v), (q, _) in WEAK.items())
md(f"""| power of KOH at the surface | D, m²/s | vessel, mm | X(8 h) with 4 mol, % | X(8 h) with 2 mol, % | factor 2 to 4 mol, 3.3 to 20 % |
|---|---|---|---|---|---|
| 1 | mixed | | {100*MIXED_X8[4.0]:.1f} | {100*MIXED_X8[2.0]:.1f} | {MIXED[2.0, 4.0]:.2f} |
{rows}

The heap slows the reaction: after `8 h` with 4 mol the conversion falls from {100*MIXED_X8[4.0]:.0f} % in a mixed vessel to {100*min(q[1] for q, _ in FIRST.values()):.0f} % in the worst of the four cases. Over the step from 3.3 to 20 % the
factor for extra KOH with a first-order surface rises above the mixed value in all of them, up to {max(q[3] for q, _ in FIRST.values()):.2f}. The data of Kumar and Guria give {b['step_kumar_3.3_20']:.2f}. These heaps start with the KOH spread evenly through all the liquid, also between the pieces.

With the same total KOH only in the clear liquid at the start, so that it has to diffuse into the heap, the factors of the four heaps are {min(q[3] for q, _ in ABOVE.values()):.2f} to {max(q[3] for q, _ in ABOVE.values()):.2f},
a little below the {MIXED[2.0, 4.0]:.2f} of a mixed vessel and still far above the {b['step_kumar_3.3_20']:.2f} of Kumar and Guria: neither start comes near the measured effect.

For the start this follows without a grid: the pieces are still whole, the equations are linear in the KOH concentration, and the starting rate is proportional to the charge for any vessel shape and any constant diffusivity.
It is not a rule for the whole run: in the `25 mm` vessel at `1e-8 m²/s` the factor from `40` to `70 %` conversion is {LATE:.2f}, against {LATE_MIXED:.2f} in a mixed vessel. It stays far above the factors of Kumar and Guria, {b['step_kumar_3.3_20']:.2f} from 3.3 to 20 % and {b['step_kumar_20_50']:.2f} from 20 to 50 %.
The size does need the grid. For D from `1e-10` to `1e-7 m²/s` in both vessels the factor lies between {min(SCAN.values()):.2f} and {max(SCAN.values()):.2f}. A solid fraction of `0.15` or `0.40` in the `25 mm` vessel
gives {min(q[3] for t in OTHER.values() for q, _ in t.values()):.2f} to {max(q[3] for t in OTHER.values() for q, _ in t.values()):.2f}, and the step from 1 to 2 mol gives {LOW[CASES[0]][0][3]:.2f} and {LOW[CASES[3]][0][3]:.2f} where a mixed vessel gives {MIXED[1.0, 2.0]:.2f}.

**Refit.** With a first-order surface in a heap, one free constant for the 20 points of Fig. 5 leaves an rms of {100*min(r for _, r in REFIT.values()):.1f} to {100*max(r for _, r in REFIT.values()):.1f} points for D of `1e-7`, `1e-8` and `1e-9 m²/s` in the `25 mm` vessel and `1e-8 m²/s` in the `15 mm` vessel; the power law in a mixed vessel
leaves {b['rms_kumar_power_flat']:.1f} to {b['rms_kumar_power_sphere']:.1f}. So poor mixing by diffusion does not give the small KOH effect if the surface reaction is first order. Beyond Kumar and Guria's own reading, an equilibrium at the surface that these runs do not test, the cause of the small effect is not established. Nason et al. (2025, doi `10.1021/acs.macromol.4c02602`, pp. 4675 and 4677) followed single PET fibers in 1, 5, 10 and 15 M NaOH at 80 °C and write that the slope of 1.0009 in a log-log plot "suggests that the reaction is approximately first-order to NaOH concentration"; the line has an R² of 0.91, the standard deviation between fibers was over 20 % of the mean, and from 1 to 5 M the rate rises about 2.3 times (read by eye from their Fig. 5b). Density-driven flow in the liquid is not in this model.

Around one separate piece no grid is needed: the KOH concentration at its surface is at most {100*2*HEAP.kA/3600*HEAP.a0/HEAP.D:.1f} % below the bulk (2 k_A a₀/D at `1e-8 m²/s`), below 1 %, and {100*2*HEAP.kA/3600*HEAP.a0/3e-9:.1f} % at `3e-9 m²/s`.""")

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
tm = np.linspace(0, 8, 33)
show = replace(HEAP, vessel=0.015)
for m in (4.0, 2.0):
    axes[0].plot(tm, [100 * M.mixed_conversion(HEAP.K * t, m) if t else 0 for t in tm], "--", color=COLOR[m], lw=1.6,
                 label=f"{m:g} mol, mixed")
    hp = M.Heap(replace(show, M=m), 80)
    r = hp.march(8.0, 192, keep=(4.0,))
    axes[0].plot(r["t"], 100 * r["X"], color=COLOR[m], lw=2, label=f"{m:g} mol, heap")
    y = r["states"][4.0]
    axes[1].plot(y[:, 0] * HEAP.c_unit / 1e3, 1e3 * hp.x_c, color=COLOR[m], lw=2, label=f"{m:g} mol KOH per unit")
    axes[1].axvline(HEAP.c_unit / 1e3 * (m - 2 * M.mixed_conversion(HEAP.K * 4, m)), color=COLOR[m], ls="--", lw=1.4)
axes[0].set(xlabel="time, h", ylabel="conversion of PET, %", title="First-order surface: the heap costs conversion")
axes[0].legend(fontsize=8)
axes[1].axhspan(0, 1e3 * show.height, color="0.5", alpha=0.18, lw=0)
axes[1].text(0.05, 1.5, "heap", fontsize=9)
axes[1].set(xlabel="KOH, mol/L", ylabel="height, mm", xlim=(0, 2.2), ylim=(0, 1e3 * show.depth),
            title="KOH after 4 h (dashed: mixed)")
axes[1].legend(fontsize=8, loc="upper left")
fig.suptitle("15 mm vessel, D = 1e-8 m²/s (both CHOSEN), 403 K", fontsize=10)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### What a designer can take over

# %%
md(f"""- **Enough KOH first**: full conversion uses `2 mol` per unit, and with `1 mol` at most half of the PET can dissolve. The factors above hold for the steps named, so run both charges to the conversion you need.
- **Wan's constant**: a stirred reactor, flakes about `0.4 mm` thick, `120 °C`, `0.9` to `3.5 mol/L` KOH, up to {100*WAN[4.0][1][-1]:.1f} % conversion with 4 mol, where that run of Table 4 ends. Use `3.32e-7 L/min/cm²` with their own area rule (volume of solid divided by thickness, one face), first order in KOH; or
{b['kA_wan_e4']:.2f}e-4 m/h on the whole surface with a solid density of {b['rho_unit_wan']:.0f} mol units/m³ (`1180 kg/m³`). The slope differs by charge, from {b['wan_slope_M1_e3']:.2f} to {b['wan_slope_M4_e3']:.2f}e-3 per min, and the printed constant is that of the largest charge. At `140` and `160 °C` the paper has one charge (4 mol);
at `160 °C` its line "did not fit to the data with conversions higher than 90%" (p. 512).
- **Kumar and Guria's constant**: as the printed set only: λk at the charge used, `52.34 mol/m³`, the listed size as $r_0$, a sphere; sizes `0.7` to `1.7 mm`, `383` to `408 K`. Do not scale it with the KOH concentration at constant λ. For another charge between 1 and 6 mol at `403 K` (see `hours_kumar`), a power of
{b['power_kumar_sphere']:.2f} with one constant leaves {b['rms_kumar_power_sphere']:.1f} points rms.
- **The spread to expect**: at the same charge (4 mol) and temperature (`120 °C`, `393 K`) the step from 3.3 to 20 % took {b['hours_wan']:.2f} h in Wan et al. and {b['hours_kumar']:.2f} h in Kumar and Guria, read from the points without a model: a factor of
{b['hours_ratio']:.1f}. The two differ in KOH concentration ({4*M.koh_units(CFG)[0]/1e3:.2f} against {4*M.koh_units(CFG)[1]/1e3:.2f} mol/L), size, stirring and clock, so no single cause can be named.""")

# %% [markdown]
# ## Validation

# %%
LADDER_N, LADDER_T = (20, 40, 80), (48, 96, 192)
AXES = ((1e-8, 0.025), (3e-9, 0.015))


def order_study(coarse=48, **kw):
    """Self-convergence orders of the four numbers of a heap, for two cases: cells, then steps.

    ``coarse`` is the number of steps really used at the level called 48 (a defect when it differs).
    """
    on, ot = [], []
    for D, v in AXES:
        cs = replace(HEAP, D=D, vessel=v, **kw)
        on.append(observed_orders(lambda n: M.heap_numbers(cs, n, 48)[0], LADDER_N)["orders"][-1])
        ot.append(observed_orders(lambda n: M.heap_numbers(cs, 20, coarse if n == 48 else n)[0], LADDER_T)["orders"][-1])
    return np.array(on), np.array(ot)


def companion(tol=1e-9):
    """Smallest difference between the two finest grids over what the Newton tolerance and round-off leave."""
    cs = replace(HEAP, tol=tol)
    q = [M.heap_numbers(cs, n, 48) for n in (40, 80)]
    floor = np.abs(q[1][0] - M.heap_numbers(replace(cs, tol=1e-11), 80, 48)[0]) + 1e-13 + q[1][1]
    return float(np.min(np.abs(q[1][0] - q[0][0]) / floor))


def route_gap(koh=2.0):
    """Largest gap in a conversion between pymrm (with ``koh`` per unit) and the spectral elements (always 2)."""
    g = [np.abs((FIRST[cs][0] if koh == 2 else M.heap_limit(replace(HEAP, D=cs[0], vessel=cs[1], koh_per_unit=koh))[0])
                - M.spectral_numbers(replace(HEAP, D=cs[0], vessel=cs[1]))) for cs in (CASES if koh == 2 else CASES[:1])]
    return max(x[:3].max() for x in g), max(x[3] for x in g)


def mixed_gap(D=1e-3):
    """X(8 h) of the heap at a very large diffusivity against the closed form of Kumar and Guria's Eqs. 9 to 12."""
    return abs(M.heap_limit(replace(HEAP, D=D))[0][1] - MIXED_X8[4.0])


def jacobian_error(keep=True):
    hp = M.Heap(replace(HEAP, rate_in_jacobian=keep), 20)
    old = np.column_stack([np.full(20, 4.0), np.ones(20)])
    x = np.column_stack([3 + np.linspace(0, 0.8, 20), np.linspace(0.6, 0.9, 20)])
    return check_jacobian(lambda v: hp.residual(v, old, 0.5), x)["max_rel_error"]


ORD_N, ORD_T = order_study()
GAP_X, GAP_R = route_gap()
balance = max(bal for _, bal in [*FIRST.values(), *WEAK.values()])
md(f"""- **Check table.** All {len(ROWS)} rows are reproduced. The heap rows come from another code (finite volumes with an adaptive integrator); most rows of densities and ratios guard only the transcription.
- **Second route for the heap.** Spectral elements with `scipy`'s BDF, written separately, agree with the extrapolated pymrm values within {GAP_X:.1e} in every conversion of the four first-order cases with the even start and within {GAP_R:.1e} in the time ratios. Both routes solve the
same balances: this tests the numbers, not the model.
- **Orders** (self-convergence, three levels, for the three conversions and the time ratio of two cases): {ORD_N.min():.2f} to {ORD_N.max():.2f} in the cells (`20, 40, 80`), {ORD_T.min():.2f} to {ORD_T.max():.2f} in the steps (`48, 96, 192`).
- **Limit.** At D = `1e-3 m²/s` the heap returns the closed form of Eqs. 9 to 12 within {mixed_gap():.0e} in X(8 h).
- **KOH balance.** KOH in the liquid plus two per dissolved unit stays equal to the charge; an identity of the scheme, zero up to round-off, below 1e-10 (here {balance:.0e}).
- **Newton.** The Jacobian agrees with central differences to {jacobian_error():.0e}; no step failed to converge, and nothing is restarted.""")

# %%
# Claims: the numbers of the text, with their limits.
RT = {"step_first": 0.01, "step_kumar_3.3_20": 0.02, "wan_mean_e3": 0.01, "step_kumar_20_50": 0.02, "mw_chain_eq13": 1e-4}
SKIP = {"kumar_worst", "wan_R2_min", "wan_power_min", "kumar_power_max", "step_wan_min", "step_kumar_max", "chain_length",
        "rho_chain_half_units", "size_ci_reach"}
for name, v in BASE.items():
    if name not in SKIP:
        claims.value(name, v, rtol=RT.get(name, 0.05))


def verdicts(p):
    """Rounded and extreme numbers behind the verdicts, from one set of paper_claims."""
    ratios = [p["ratio_radius"], p["ratio_diameter"], p["ratio_flake"]]
    return {"c1_mean_rounded": round(p["wan_mean_e3"], 1), "c1_sd_rounded": round(p["wan_sd_e3"], 1), "c1_R2": p["wan_R2_min"],
            "c2_worst": p["kumar_worst"], "c3_factor_rounded": int(round(p["factor"])),
            "printed_tens": int(10 * round(p["printed_ratio"] / 10)), "c4_min": min(ratios), "c4_max": max(ratios),
            "c5_kumar": p["kumar_power_max"], "c5_wan": p["wan_power_min"], "c6_wan": p["step_wan_min"],
            "c6_kumar": p["step_kumar_max"], "c9_power_law": p["rms_kumar_power_sphere"],
            "rho_chain_half_units": p["rho_chain_half_units"],
            "size_ci_reach": max(abs(p["size_exponent"] + 1), abs(p["size_exponent"] - p["flat_size_exponent"])) / p["size_exponent_ci"]}


V = verdicts(BASE)
claims.exact("c1_mean_rounded", V["c1_mean_rounded"])
claims.exact("c1_sd_rounded", V["c1_sd_rounded"])
claims.bound("c1_R2", V["c1_R2"], min=0.989, max=0.995, basis="chosen", note="the paper prints 'above 0.989'")
claims.bound("c2_worst", V["c2_worst"], max=0.05, basis="chosen", note="eight printed constants of Kumar and Guria")
claims.exact("c3_factor_rounded", V["c3_factor_rounded"])
claims.exact("printed_tens", V["printed_tens"])
claims.bound("c4_min", V["c4_min"], min=0.9, max=4.0, basis="chosen", note="smallest ratio over three readings of the area")
claims.bound("c4_max", V["c4_max"], min=0.9, max=4.0, basis="chosen", note="largest ratio over three readings of the area")
claims.bound("c5_kumar", V["c5_kumar"], max=0.5, basis="chosen", note="largest power, both areas, every leave-one-out")
claims.bound("c5_wan", V["c5_wan"], min=1.1, basis="chosen", note="smallest power between runs, both areas, every leave-one-out")
claims.bound("c6_wan", V["c6_wan"], min=2.2, basis="chosen", note="windows 3.3 to 20 and 5 to 20 %")
claims.bound("c6_kumar", V["c6_kumar"], max=1.3, basis="chosen", note="windows 3.3 to 20 and 5 to 20 %")
claims.bound("c9_power_law", V["c9_power_law"], max=2.0, basis="chosen", note="points; power law, mixed vessel, spheres")
claims.bound("rho_chain_half_units", V["rho_chain_half_units"], max=1.0, basis="chosen",
             note="Eq. 13 molar mass of a chain against the printed density, in half units of its last digit")
claims.bound("size_ci_reach", V["size_ci_reach"], max=1.0, basis="chosen",
             note="distance of -1 and of the flat reading from the size power, in 95 % half-widths")


def above_values(above):
    """Numbers of the heaps that start with the KOH only above the heap."""
    top = max(q[3] for q, _ in above.values())
    return {"above_ratio_min": min(q[3] for q, _ in above.values()), "above_ratio_max": top,
            "above_excess": MIXED[2.0, 4.0] - top}


def heap_values(first, other, low):
    """Numbers of the heap that the text states."""
    q0 = first[CASES[0]][0]
    o = {"c7_drop": 100 * (MIXED_X8[4.0] - q0[1]), "c8_excess": min(q[3] for q, _ in first.values()) - MIXED[2.0, 4.0],
         "heap_ratio_max": max(q[3] for q, _ in first.values()), "heap_X8_min": 100 * min(q[1] for q, _ in first.values()),
         "solid_excess": min(q[3] for t in other.values() for q, _ in t.values()) - MIXED[2.0, 4.0],
         "low_excess": min(q[3] for q, _ in low.values()) - MIXED[1.0, 2.0]}
    return o


H = heap_values(FIRST, OTHER, LOW)
claims.bound("c7_drop", H["c7_drop"], min=2.0, max=5.0, basis="chosen", note="points of X(8 h), 25 mm, 1e-8 m2/s, 4 mol")
claims.bound("c8_excess", H["c8_excess"], min=0.0, basis="chosen", note="time ratio above the mixed one, four cases")
claims.bound("solid_excess", H["solid_excess"], min=0.0, basis="chosen", note="solid fractions 0.15 and 0.40")
claims.bound("low_excess", H["low_excess"], min=0.0, basis="chosen", note="pair 1 and 2 mol")
claims.bound("scan_excess", min(SCAN.values()) - MIXED[2.0, 4.0], min=-0.002, basis="chosen", note="D 1e-10 to 1e-7, both vessels")
claims.value("heap_ratio_max", H["heap_ratio_max"])
claims.value("heap_X8_min", H["heap_X8_min"])
claims.value("mixed_X8", 100 * MIXED_X8[4.0])
claims.value("mixed_ratio", MIXED[2.0, 4.0], rtol=0.02)
A = above_values(ABOVE)
claims.value("above_ratio_min", A["above_ratio_min"], rtol=0.02)
claims.value("above_ratio_max", A["above_ratio_max"], rtol=0.02)
claims.bound("above_excess", A["above_excess"], min=0.0, basis="chosen", note="mixed-vessel factor minus the largest factor of the four heaps that start with KOH above the heap")
claims.bound("c9_heap_rms", 100 * min(r for _, r in REFIT.values()), min=9.0, basis="chosen", note="points; first-order heap refitted to Fig. 5")
claims.bound("c10_gap", GAP_X, max=2e-5, basis="chosen", note="conversions, pymrm against spectral elements")
claims.bound("c10_gap_ratio", GAP_R, max=1e-4, basis="chosen", note="time ratios, pymrm against spectral elements")
claims.bound("c11_cells_min", ORD_N.min(), min=1.8, max=2.2, basis="theory")
claims.bound("c11_cells_max", ORD_N.max(), min=1.8, max=2.2, basis="theory")
claims.bound("c11_steps_min", ORD_T.min(), min=0.9, max=1.1, basis="theory")
claims.bound("c11_steps_max", ORD_T.max(), min=0.9, max=1.1, basis="theory")
claims.bound("c11_companion", companion(), min=1e3, basis="tolerance", note="finest difference over round-off and Newton tolerance")
claims.bound("c12_balance", balance, max=1e-10, basis="identity", note="KOH + 2X - M")
claims.bound("mixed_gap", mixed_gap(), max=1e-5, basis="theory", note="D = 1e-3 m2/s against Eqs. 9 to 12")
claims.bound("jacobian_error", jacobian_error(), max=1e-4, basis="tolerance")
claims.bound("single_piece", 100 * 2 * HEAP.kA / 3600 * HEAP.a0 / HEAP.D, max=1.0, basis="chosen", note="% below the bulk")


def heap_table(cases):
    """The table entries of the heap by name."""
    o = {}
    for (D, v), (q, _) in cases.items():
        tag = f"D{D:.0e}_{1e3*v:.0f}mm"
        o |= {f"heap_X8_4mol_{tag}": 100 * q[1], f"heap_X8_2mol_{tag}": 100 * q[2], f"heap_ratio_{tag}": q[3]}
    return o


for name, v in heap_table(FIRST).items():
    claims.value(name, v)
for name, v in heap_table(WEAK).items():
    claims.value("weak_" + name, v)
for (D, v), (q, _) in LOW.items():
    claims.value(f"low_ratio_D{D:.0e}_{1e3*v:.0f}mm", q[3])
claims.value("mixed_low_ratio", MIXED[1.0, 2.0], rtol=0.02)
claims.value("mixed_X8_2mol", 100 * MIXED_X8[2.0])
claims.value("scan_max", max(SCAN.values()))
claims.value("solid_max", max(q[3] for t in OTHER.values() for q, _ in t.values()))
claims.value("refit_max", 100 * max(r for _, r in REFIT.values()))
claims.value("late_heap", LATE, rtol=0.003)
claims.value("late_mixed", LATE_MIXED, rtol=0.003)
claims.value("mixed28_X8_4mol", mixed28(4.0))
claims.value("mixed28_X8_2mol", mixed28(2.0))
claims.value("mixed28_ratio", MIXED28, rtol=0.02)

# the opening
claims.says("140", "printed_tens")
claims.says("178", "against_k")
claims.says("1", "c4_min")
claims.says("5", "ratio_flake_thin")
claims.says("1.9", "above_ratio_min")
claims.says("2.9", "heap_ratio_max")
claims.says("2.6", "step_wan_3.3_20")
claims.says("1.15", "step_kumar_3.3_20")
claims.says("138", "c3_factor_rounded")
claims.says("26.4679", "mw_chain_eq13")
claims.says("7216", "rho_unit")

# %% [markdown]
# ### What each check can see
#
# Every row puts one defect in through a call argument and runs the same functions again.

# %%
PAPER_ROWS = {
    "1 KOH per repeat unit in the lines of Wan": (DATA, replace(CFG, koh_per_unit=1.0)),
    "density per repeat unit in Kumar and Guria's Eq. 8": (DATA, replace(CFG, k_density_unit=True)),
    "lines of Kumar and Guria through the origin": (DATA, replace(CFG, k_line_intercept=False)),
    "molar mass of KOH for the repeat unit": (DATA, replace(CFG, unit_molar_mass=0.0561)),
    "chains kept in the comparison": (DATA, replace(CFG, chain_count_kept=True)),
    "charges of the runs with 2 and 4 mol exchanged": (DATA, replace(CFG, swap_koh=True)),
    "conversions made with a first-order law": (
        (M.first_order_runs(WAN, False), FIG3, M.first_order_runs(FIG5, True), FIG6), CFG),
    "run at 403 K read for 393 K": ((WAN, FIG3, FIG5, {**FIG6, 393.0: FIG6[403.0]}), CFG),
    "smallest and largest size exchanged": (
        (WAN, {**FIG3, 7e-4: FIG3[1.68e-3], 1.68e-3: FIG3[7e-4]}, FIG5, FIG6), CFG),
    "every lambda equal to 1": (DATA, replace(CFG, k_lambda=(1.0, 1.0, 1.0, 1.0))),
    "Wan's constant at 140 °C read for 120 °C": (DATA, replace(CFG, w_k=(8.31e-7, 8.31e-7, 22.4e-7))),
}
LIGHT_ROWS = {
    "constant of Kumar and Guria at 403 K read for 383 K": (DATA, replace(CFG, k_k=(1.66e-6, 1.30e-6, 1.12e-6, 1.30e-6))),
    "sign of the fitted slope of Kumar and Guria reversed": (DATA, replace(CFG, k_E_over_R=-3537.7)),
    "thickness of Kumar and Guria's pieces entered in mm in place of cm": (DATA, replace(CFG, k_thin=0.25)),
    "thickness of Wan's flakes entered in mm in place of cm": (DATA, replace(CFG, w_thickness=0.39)),
    "density of Wan's flakes entered in kg/m³": (DATA, replace(CFG, w_density=1180.0)),
    "repeat units charged by Kumar and Guria entered ten times too large": (DATA, replace(CFG, k_units=5.2085e-2)),
    "intrinsic viscosity of Kumar and Guria read as 0.81": (DATA, replace(CFG, k_viscosity=0.81)),
    "run with 4 mol read for the run with 2 mol": (({**WAN, 2.0: WAN[4.0]}, FIG3, {**FIG5, 2.0: FIG5[4.0]}, FIG6), CFG),
}
R_WEAK, R_FAST, R_KOH = "surface power 0.28 in the heap", "D = 1e-4 m²/s in the heap", "1 KOH per unit in pymrm only"
R_ARITH, R_LADDER, R_TOL = ("arithmetic face mean at the heap surface", "first time level with 24 steps, not 48",
                            "Newton tolerances of 1 and 10")
R_FULL = "first-order surface in place of the power 0.28"
R_START = "KOH spread evenly through all the liquid in place of the clear liquid above the heap"
R_SELF, R_D6, R_JAC, R_D9 = ("refit to points made by the heap model", "closed form compared at D = 1e-6 m²/s",
                             "rate left out of the Jacobian", "single piece at D = 1e-9 m²/s")
claims.define_rows([*PAPER_ROWS, *LIGHT_ROWS, R_WEAK, R_FAST, R_KOH, R_ARITH, R_LADDER, R_TOL, R_SELF, R_D6, R_JAC, R_D9, R_FULL, R_START])
HIT = {}


def broken(row, name, value):
    if claims.breaks(row, name, value):
        HIT.setdefault(row, []).append(name)


for row, (data, cfg) in PAPER_ROWS.items():
    p = M.paper_claims(data, cfg)[0]
    for name, v in {**{k: v for k, v in p.items() if k not in SKIP}, **verdicts(p)}.items():
        broken(row, name, v)

for row, (data, cfg) in LIGHT_ROWS.items():
    for name, v in M.light_claims(data, cfg).items():
        broken(row, name, v)

weak4 = {**WEAK, **limits(CASES[1:2], n=0.28), **limits(CASES[3:], n=0.28)}
low4 = {cs: M.heap_limit(replace(HEAP, D=cs[0], vessel=cs[1], n=0.28), pair=(1.0, 2.0)) for cs in LOW}
solid4 = {f: limits([(1e-8, 0.025)], n=0.28, solid=f) for f in (0.15, 0.40)}
hw = {**heap_values(weak4, solid4, low4), **heap_table(weak4)}
hw |= {f"low_ratio_D{D:.0e}_{1e3*v:.0f}mm": q[3] for (D, v), (q, _) in low4.items()}
hw |= {"solid_max": max(q[3] for t in solid4.values() for q, _ in t.values()),
       "mixed_low_ratio": M.law_step_ratio(1, 2, 0.033, 0.2, 0.28, 2 / 3)}
f28 = M.law_rate("power", np.array([2.0]), 2 / 3)
hw["mixed_X8_2mol"] = 100 * M._march_law(lambda X: replace(HEAP, n=0.28).K * f28(X, [0.28]),
                                         np.zeros(1), np.array([[8.0]]), 200)[0, 0]
hw |= {"late_heap": M.spectral_numbers(replace(HEAP, n=0.28), lo=0.4, hi=0.7)[3],
       "late_mixed": M.law_step_ratio(2, 4, 0.4, 0.7, 0.28, 2 / 3)}
for name, v in hw.items():
    broken(R_WEAK, name, v)
weak_scan = scan(0.28, np.array([-9.0, -8.0]))
broken(R_WEAK, "scan_excess", min(weak_scan.values()) - MIXED[2.0, 4.0])
broken(R_WEAK, "scan_max", max(weak_scan.values()))
for name, v in heap_table({cs: FIRST[cs] for cs in WEAK}).items():
    broken(R_FULL, "weak_" + name, v)
broken(R_FULL, "mixed28_X8_4mol", 100 * MIXED_X8[4.0])
broken(R_FULL, "mixed28_X8_2mol", 100 * MIXED_X8[2.0])
broken(R_FULL, "mixed28_ratio", MIXED[2.0, 4.0])
for name, v in above_values(limits(CASES, start="even")).items():
    broken(R_START, name, v)
broken(R_WEAK, "mixed_ratio", M.law_step_ratio(2, 4, 0.033, 0.2, 0.28, 2 / 3))
broken(R_WEAK, "mixed_X8", 100 * ROWS["mixed_X8_M4_n0.28"])
fast = M.heap_limit(replace(HEAP, D=1e-4))[0]
broken(R_FAST, "c7_drop", 100 * (MIXED_X8[4.0] - fast[1]))
one_gap = route_gap(1.0)
broken(R_KOH, "c10_gap", one_gap[0])
broken(R_KOH, "c10_gap_ratio", one_gap[1])
broken(R_KOH, "c12_balance", M.heap_numbers(replace(HEAP, koh_per_unit=1.0))[1])
an, _ = order_study(face_mean="arithmetic")
broken(R_ARITH, "c11_cells_min", an.min())
broken(R_ARITH, "c11_cells_max", an.max())
arith_gap = np.abs(M.heap_limit(replace(HEAP, face_mean="arithmetic"))[0] - M.spectral_numbers(HEAP))[:3].max()
broken(R_ARITH, "c10_gap", arith_gap)
_, lt = order_study(coarse=24)
broken(R_LADDER, "c11_steps_min", lt.min())
broken(R_LADDER, "c11_steps_max", lt.max())
broken(R_TOL, "c11_companion", companion(1.0))
own = replace(HEAP, D=1e-8)
made = {m: (t, 2 * M.Heap(replace(own, M=m), 20).march(8.0, 48)["X"][np.rint(6 * t).astype(int)]
            - M.Heap(replace(own, M=m), 20).march(8.0, 24)["X"][np.rint(3 * t).astype(int)]) for m, (t, _) in FIG5.items()}
self_rms = 100 * M.heap_refit(made, 1e-8)[1]
broken(R_SELF, "c9_heap_rms", self_rms)
broken(R_SELF, "refit_max", self_rms)
broken(R_D6, "mixed_gap", mixed_gap(1e-6))
broken(R_JAC, "jacobian_error", jacobian_error(False))
broken(R_D9, "single_piece", 100 * 2 * HEAP.kA / 3600 * HEAP.a0 / 1e-9)

md("| defect | claims it fails |\n|---|---|\n" + "\n".join(f"| {row} | {', '.join(HIT.get(row, ['none']))} |" for row in
                                                             [*PAPER_ROWS, *LIGHT_ROWS, R_WEAK, R_FAST, R_KOH, R_ARITH, R_LADDER, R_TOL, R_SELF, R_D6, R_JAC, R_D9, R_FULL, R_START]))
md(f"""An arithmetic face mean at the heap surface shows in the orders, not in the result: at this grid it leaves a gap of only {arith_gap:.0e} to the second route.""")

# %% [markdown]
# ## What pymrm adds
#
# To the two papers' own numbers, nothing: their laws are one ordinary differential equation with closed solutions, and the
# count of moles is arithmetic. pymrm serves the heap: `construct_grad`, `construct_div` and `construct_coefficient_matrix` for
# diffusion through a packed and a clear layer, `NumJac` for the local rate and `newton` for both fields at once. It gives how much
# a heap changes the effect of extra KOH. At the very start linearity alone makes the rate proportional to the charge, with or without a heap. The comparison of the two constants and of the two effects of KOH, and the heap,
# are in neither paper; no claim is made that others have not done it.
#
# ## Reuse
#
# Before you use a surface rate constant from any paper, ask three things: which moles it counts (units or chains), which area it is divided by,
# and whether one or both faces of a flake are in that area. Three functions of `model.py` to take away. The first two raise an error outside
# their range; the heap refuses only impossible values, so check the units of `D`, `a0` and `kA` yourself.
#
# 1. `k_per_repeat_unit(k, rho_molar, rho_kg, m_unit)`: k in any unit per area; `rho_molar` in mol/m³, the density that the source used *with* this k; `rho_kg` in
#    kg/m³; `m_unit` in kg/mol. It returns the constant per repeat unit in the unit of k, without factors such as b or λ.
# 2. `hours_wan(X, M, runs, X0)` and `hours_kumar(X, M, T, runs, X0)`: hours between two conversions (fractions) in the vessel of either paper, for M in mol
#    KOH per mol repeat unit and T in K. `runs` is `WAN` for `hours_wan` and `FIG5` for `hours_kumar`; the other table is not refused. `hours_wan` takes 1 to 4 mol at `120 °C`; `hours_kumar` takes 1 to 6 mol at `403 K`, or `383` to `408 K` at 4 mol. Both refuse a conversion above the largest one in `runs` at the neighbouring charges. They do not check the lower end, and `hours_kumar` does not check how far the run at another temperature went (at `383 K`: 42 %). They do not transfer to another
#    vessel or size; the constant of `hours_kumar` is a power of the KOH concentration fitted to Fig. 5.
# 3. `HeapCase` with `heap_limit` or `Heap(case).march(...)`: your own heap. Set every input; the defaults are this page's case: `M` (mol KOH per mol repeat unit),
#    `mass` (kg), `vessel` (inner diameter, m), `solid`, `volume` (liquid, m³), `D` (m²/s), `rho_kg` (kg/m³), `m_unit` (kg/mol), `a0` (m, the radius of the sphere
#    with the same area per volume, 3 x volume / area; for thin flakes 1.5 times the thickness) and `kA` (m/h, per repeat unit and per m² of the whole surface), `n` (power of the KOH concentration in the surface
#    rate, default 1), `c_ref` (mol/m³, the concentration at which the rates of all powers are equal) and `start` (`"even"`, the default: the KOH is spread evenly through all the liquid at the start, also between the pieces; `"above"`: the same KOH only in the clear liquid above the heap).
#    For Wan et al. `kA` is half their constant in m/h; for Kumar and Guria it is b λ times the result of function 1, with the listed size as `a0`, as the cell below does.
#    `heap_limit(case, pair=(2, 4))` takes its two charges from `pair` and ignores `M`. It returns X after 2 and 8 h at the higher charge, X after 8 h at the
#    lower, and the time factor from 3.3 to 20 %. For one charge use `Heap(case).march(t_end=8, steps=192)`, which does use `M`. Take both as an estimate
#    without flow in the liquid.
#
# Related pages: `B3.1` (a shrinking core with a product layer left behind), `B3.10` (reduction of oxygen carriers), `J4.19` (PET and an
# enzyme: what a constant counts there).

# %%
dev_w = [M.hours_wan(x, m, WAN, X[0]) * 60 / t_ for m, (t, X) in WAN.items() for t_, x in zip(t[1:], X[1:])]
dev_k = [M.hours_kumar(x, m, 403.0, FIG5) / t_ for m, (t, X) in FIG5.items() for t_, x in zip(t, X)]
mine = M.HeapCase(M=3.0, D=2e-9, vessel=0.040, solid=0.35, a0=6e-4, mass=5e-3, volume=6e-5, rho_kg=1200.0, m_unit=0.21)
got, other_route = M.heap_limit(mine, pair=(1.5, 3.0))[0], M.spectral_numbers(mine, pair=(1.5, 3.0))
refused = []
for label, call in (("density in kg/m³ for mol/m³", lambda: M.k_per_repeat_unit(1e-6, 1385.4, 1385.4, 0.192)),
                    ("conversion above M/2", lambda: M.kt_sphere(0.6, 1.0)),
                    ("solid fraction 1.2", lambda: replace(HEAP, solid=1.2)),
                    ("6 mol KOH per unit in Wan's vessel", lambda: M.hours_wan(0.1, 6.0, WAN))):
    try:
        call()
    except ValueError:
        refused.append(label)
claims.value("hours_wan_low", min(dev_w))
claims.value("hours_wan_high", max(dev_w))
claims.value("hours_kumar_low", min(dev_k))
claims.value("hours_kumar_high", max(dev_k))
claims.exact("refused", len(refused))
claims.bound("reuse_gap", np.abs(got - other_route)[:3].max(), max=2e-5, basis="chosen", note="another heap, against the second route")
R_CASE = "the page's heap in place of the reader's"
R_140 = "hours of Wan with the constant at 140 °C"
R_REV = "hours of Kumar and Guria for points made with a first-order law"
R_CHECK = "a density of chains given to the refusal test"
R_NOBL = "result of function 1 put into the heap without b and lambda"
R_NOFN1 = "printed constant put into the heap without function 1"
claims.define_rows([R_CASE, R_140, R_REV, R_CHECK, R_NOBL, R_NOFN1])
claims.breaks(R_CASE, "reuse_gap", np.abs(FIRST[CASES[0]][0] - other_route)[:3].max())
hot = replace(CFG, w_k=(8.31e-7, 8.31e-7, 22.4e-7))
bad = [M.hours_wan(x, m, WAN, X[0], hot) * 60 / t_ for m, (t, X) in WAN.items() for t_, x in zip(t[1:], X[1:])]
claims.breaks(R_140, "hours_wan_low", min(bad))
claims.breaks(R_140, "hours_wan_high", max(bad))
flat_runs = M.first_order_runs(FIG5, True)
bad = [M.hours_kumar(x, m, 403.0, flat_runs) / t_ for m, (t, X) in FIG5.items() for t_, x in zip(t, X)
       if x <= M._top(flat_runs, m)]
claims.breaks(R_REV, "hours_kumar_low", min(bad))
claims.breaks(R_REV, "hours_kumar_high", max(bad))
claims.breaks(R_CHECK, "refused", len(refused) - int(M.k_per_repeat_unit(1e-6, 52.34, 1385.4, 0.192) > 1e-6))
k403 = CFG.k_of_T(403.0)
k1 = M.k_per_repeat_unit(k403, CFG.k_rho_molar, CFG.k_density, CFG.m_unit)
bl = CFG.k_b * CFG.lam(4.0)


def chained(kA):
    """X(8 h) of the page's heap (25 mm, 1e-8 m2/s, 4 mol; 40 cells, 48 steps) with the surface constant kA."""
    return M.Heap(replace(HEAP, kA=kA), 40).march(8.0, 48)["X"][-1]


X_CHAIN, X_BASE = chained(bl * k1), chained(HEAP.kA)
claims.bound("chain_gap", abs(X_CHAIN - X_BASE), max=1e-8, basis="chosen", note="X(8 h): function 1 chained into the heap against the page's base heap")
claims.breaks(R_NOBL, "chain_gap", abs(chained(k1) - X_BASE))
claims.breaks(R_NOFN1, "chain_gap", abs(chained(bl * k403) - X_BASE))
md(f"""Tried on another case, 5 g of a solid of `1200 kg/m³` in `60 mL`, `40 mm` vessel, 1.5 and 3 mol KOH: the four numbers of the heap ({', '.join(f'{v:.4f}' for v in got)}) agree with the second
route within {np.abs(got - other_route)[:3].max():.0e} in the conversions. The hours of function 2 over the measured hours are {min(dev_w):.2f} to {max(dev_w):.2f} for Wan (lowest at 1 mol, because the printed constant is that of 4 mol)
and {min(dev_k):.2f} to {max(dev_k):.2f} for Kumar and Guria. Refused as they should be: {len(refused)} of 4 ({'; '.join(refused)}).

Chained for Kumar and Guria at `403 K` and 4 mol: function 1 turns their k of {k403:.2e} m/h into {k1:.3e} m/h per repeat unit; times b λ = {bl:.3f} it gives `kA` = {bl*k1:.4e} m/h, and `HeapCase` with
this `kA` returns X after `8 h` = {100*X_CHAIN:.2f} %, that of the page's base heap ({100*X_BASE:.2f} %). Without b and λ it gives {100*chained(k1):.1f} %, with the printed k in place of function 1 {100*chained(bl*k403):.1f} %.
For Wan et al., `kA` is half the printed constant: {BASE['kA_wan_e4']:.2f}e-4 m/h.""")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

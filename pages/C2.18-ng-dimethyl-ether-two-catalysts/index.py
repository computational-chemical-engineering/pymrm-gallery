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
# title: "Ng, Chadwick and Toseland (1999): dimethyl ether from synthesis gas over two catalysts, and how to read K3 in Table 1"
# description: "A rate law for methanol and dimethyl ether over two catalysts in one mixed reactor: K3 of the printed table read as the square root of the hydrogen adsorption constant returns the paper's simulated lines with one fitted catalyst mass, the measured points do not decide between the readings, and what the acid catalyst gives for each feed."
# categories: [sec:C, struct:S1, tier:T1, data:tier4]
# date: 2026-12-25
# ---
#
# # Ng, Chadwick and Toseland (1999): dimethyl ether from synthesis gas over two catalysts, and how to read K3 in Table 1
#
# **Catalog ID:** `C2.18` · **Structures:** `S1` · **Tier:** T1
#
# Dimethyl ether can be made from synthesis gas (carbon monoxide, carbon dioxide and hydrogen) in one reactor with two catalysts, one that makes methanol and an acid one that turns methanol into ether and water; Ng, Chadwick and Toseland (1999) measured this at 250 °C and 50 bar and print one rate law for both.
# **Read the constant K3 of their Table 1 as the square root of the hydrogen adsorption constant, as Vanden Bussche and Froment (1996) tabulate it: with one fitted number, the catalyst mass per flow, the law then returns the paper's own simulated yields within 2 points, while K3 put under the root of Eq. 8 misses the methanol line of Fig. 1 by 3.3 points even with the best mass.**
# The lines support this reading mainly where carbon dioxide is scarce, below about a tenth of the carbon oxides, with the equilibrium constants quoted in 1996 and k6 counted per mole of methanol in mol/(g h), as the lines select and as the source of that law counts it (Bercic and Levec, 1992); the measured points do not decide.
# The fitted mass is about 4.5 times what the printed space velocity suggests for an ordinary bed, so fit it to your own runs: well away from equilibrium, with carbon dioxide in the feed and without the acid catalyst, because the authors found deactivated catalysts after runs with both at high flow.
# The acid catalyst pays most where carbon dioxide is scarce, as the authors report: in a feed that the paper does not have (one hydrogen per carbon oxide, a tenth of the oxides as carbon dioxide, a tenth of helium) it raises the total methanol yield of the law from 23 to 37 %, at the fitted mass per mole of feed.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.18-ng-dimethyl-ether-two-catalysts"  # equals the page directory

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
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian
from scipy.optimize import minimize_scalar
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M  # the page's model.py, put on sys.path by setup()

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START, TIMES = time.time(), {}


def say(text):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(text))

# %% [markdown]
# ## Background
#
# Synthesis gas is a mixture of hydrogen, CO and CO$_2$. Over a copper catalyst it gives methanol, but the reaction stops at a chemical equilibrium well short of full conversion. Dimethyl ether forms when two methanol molecules lose one water molecule between them (dehydration), which an acid solid such as alumina catalyses. With both solids in one reactor the methanol is removed where it is made, and more of the carbon can react. The water of both reactions meets CO in the water gas shift, which gives back CO$_2$ and hydrogen.
#
# Ng, Chadwick and Toseland (1999) measured this in an internal recycle reactor, in which a stirrer keeps the gas uniform, at 5 MPa and 250 °C with the two solids in separate layers. They described it with a methanol rate law of Vanden Bussche and Froment (1996) and a dehydration law of Bercic and Levec (1992), refitted the pre-exponential factors, took over most temperature coefficients and printed the constants in one table. The gallery has the methanol law as printed by its authors (page `C2.5`), seven methanol laws compared in measured tubes (`C2.21`) and Graaf's law in a mixed reactor (`C2.4`). This page adds the second catalyst, the coupling of the two through water, and the question of how to read one entry of the table.
#
# A yield below is moles of methanol made per 100 moles of carbon oxides fed; the *total* methanol yield counts each ether as two methanol (Eq. 5), and the ether yield is moles of ether per 100 moles of carbon oxides fed. A *point* is one percent of yield. The *approach to equilibrium* is the yield over the equilibrium yield of the methanol catalyst alone. The *space velocity* is the volume of feed gas per hour and volume of catalyst.

# %% [markdown]
# ## The published model
#
# The reactor is perfectly mixed, isothermal and isobaric (p. 3588: "based on a CSTR model"). Per mole of feed, with $\theta$ the mass of methanol catalyst per molar flow and $\varphi$ the mass of alumina per mass of methanol catalyst, the balances of the three extents are
#
# $$ n_{COx}\,e_1 = \theta\, r_1, \qquad n_{COx}\,e_2 = \theta\, r_2, \qquad n_{COx}\,e_3 = \tfrac12\,\varphi\,\theta\, r_3 $$
#
# for CO$_2$ + 3 H$_2$ = CH$_3$OH + H$_2$O, CO$_2$ + H$_2$ = CO + H$_2$O and 2 CH$_3$OH = CH$_3$OCH$_3$ + H$_2$O. The rates are Eqs. 8 to 10 (p. 3589):
#
# $$ r_1 = \frac{k_1 p_{H_2} p_{CO_2}\left[1 - \dfrac{p_{CH_3OH}\,p_{H_2O}}{K_{eqm1}\,p_{CO_2}\,p_{H_2}^3}\right]}{D^3}, \qquad r_2 = \frac{k_5 p_{CO_2}\left[1 - \dfrac{p_{CO}\,p_{H_2O}}{K_{eqm2}\,p_{CO_2}\,p_{H_2}}\right]}{D} $$
#
# $$ D = 1 + K_2\,\frac{p_{H_2O}}{p_{H_2}} + \sqrt{K_3\,p_{H_2}} + K_4\,p_{H_2O} \qquad\text{(as printed)} $$
#
# $$ r_3 = k_6 K_{CH_3OH}^2\,\frac{C_{CH_3OH}^2 - C_{H_2O} C_{DME}/K_{eqm3}}{\left(1 + 2\sqrt{K_{CH_3OH} C_{CH_3OH}} + K_{H_2O} C_{H_2O}\right)^4} $$
#
# **Two readings of K3.** Eqs. 8 and 9 are printed as in Vanden Bussche and Froment (their Eq. 3, p. 6): the root covers the hydrogen constant and the pressure. Those authors do not tabulate the hydrogen constant itself. Their Tables 1 and 2 (p. 6) list its *root*, $\sqrt{K_{H_2}}$. Table 1 of Ng et al. lists a constant with the same temperature coefficient under the name K3. So there are two ways to use its number:
#
# - **as the root**: K3 $=\sqrt{K_{H_2}}$, and the hydrogen term of $D$ is $K_3\sqrt{p_{H_2}}$;
# - **under the root**: K3 $= K_{H_2}$, and the hydrogen term is $\sqrt{K_3\,p_{H_2}}$.
#
# | symbol | code | symbol | code |
# |---|---|---|---|
# | $e_1, e_2, e_3$ per mole of COx fed | `z[:, 0:3]` | $3.6\,\theta$ (g h/mol), the one fitted number | `A` |
# | CO$_2$/(CO$_2$+CO) in the feed | `x` | $\varphi$ | `phi` |
# | H$_2$/COx in the feed | `h` | mole fraction of COx in the feed | `cox` |
# | reading of K3 | `Law.k3_is_root` | reading of k6 | `Law.k6_count`, `Law.k6_unit` |

# %% [markdown]
# ## Parameters and assumptions
#
# Printed and taken as they stand: the eight constants of Table 1 (p. 3590), the feeds, temperature, pressure, the space velocity of 27,500 1/h and the ratios of the two solids. The six pages, captions and notation included, were searched for the following and do not print them: the units of the constants (the Notation, p. 3592, gives every rate in mol per gram of catalyst and hour), the values of the three equilibrium constants (two are cited from Twigg, one from Stull et al.), the mass of catalyst, and the volume and reference state behind the space velocity (the paper gives a reactor of 300 cm³ with a catalyst basket of 100 cm³, p. 3588, but not which volume the space velocity uses). The choices of this page are:
#
# - **CHOSEN** Pressures in bar and the methanol rates in mol/(kg s), as Vanden Bussche and Froment state for their Eq. 3 (p. 6).
# - **CHOSEN** $K_{eqm1}$ and $K_{eqm2}$ from the forms that Vanden Bussche and Froment quote from Graaf et al. (1986) (p. 5); $K_{eqm3}$ from NASA polynomials. The NASA values of the first two are the alternative.
# - **CHOSEN, scored below** Concentrations in kmol/m³ and k6 in moles of methanol per gram of alumina and hour. These are the units of Bercic and Levec for the same law: adsorption constants in m³/kmol and rate constant in mol per gram and hour (1992, p. 1040), rate as methanol that disappears (1993, p. 2483). Ng et al. do not say that they kept them.
# - **CHOSEN** Ideal gas at 50 bar, no fugacity coefficients.
# - **CHOSEN** Space velocity counted on the volume of the CuO/ZnO/Al$_2$O$_3$ alone, gas at 0 °C and 1 atm, and a bed density equal to the mass over the tube volume in Table 3 of Vanden Bussche and Froment (p. 7). The particle density and porosity of the same table give a lighter bed. This enters only the comparison with the space velocity.
# - **CHOSEN** Fits use the points of Fig. 1 with more than one percent of the carbon oxides as CO$_2$, yield in points and outlet fraction times 100, with equal weights. Other lower ends are tried below.
# - **CHOSEN** For Fig. 2 the law is also run with 0.7 of the fitted mass, a number picked after looking at the measured totals of that figure.
# - **CHOSEN** A reading *returns* a line when its largest miss is at most 2.0 points of yield. The two drawings of the methanol-only line in the paper (Figs. 1 and 3) differ by up to about one point. All thresholds of this page were set with planning values of the results known.

# %%
NASA = load_data("nasa9-dme-equilibria.csv", page=PAGE)
FIG = load_data("ng-1999-figs1-5.csv", page=PAGE)
KEQ_NASA = M.keq_nasa(NASA)
KEQ = (*M.keq_graaf(), KEQ_NASA[2])
ROOT = M.Law(KEQ)  # K3 of Table 1 is sqrt(K_H2); k6 per mole of methanol in mol/(g h)
UNDER = replace(ROOT, k3_is_root=False)  # K3 of Table 1 goes under the root

c, v = M.arrhenius(M.TABLE1), M.arrhenius(M.VBF_TABLE2)
print("A exp(B/RT)      Ng et al., Table 1                 Vanden Bussche and Froment, Table 2")
print("constant         A          B     at 250 C          A          B     at 250 C   ratio")
for k, (a, b) in M.TABLE1.items():
    line = f"{k:<8} {a:>9.3g} {b:>10.0f} {c[k]:>12.5g}"
    if k in v:
        line += f" {M.VBF_TABLE2[k][0]:>10.4g} {M.VBF_TABLE2[k][1]:>10.0f} {v[k]:>12.5g} {c[k] / v[k]:>7.3f}" + ("   <- there sqrt(K_H2)" if k == "K3" else "")
    print(line)
print(f"equilibrium constants     methanol (1/bar2)   reverse shift   dehydration")
print(f"  Graaf, quoted by VB&F        {KEQ[0]:.4e}        {KEQ[1]:.5f}")
print(f"  NASA polynomials             {KEQ_NASA[0]:.4e}        {KEQ_NASA[1]:.5f}        {KEQ_NASA[2]:.3f}")

# %% [markdown]
# ## The data
#
# The paper prints no yield as a number. The lines and symbols of its five figures were digitised for this page (tier 4). Lines and symbols are different things and are never mixed below: **a line is the authors' own simulation** (captions of Figs. 1, 3, 4 and 5), **a symbol is a measured point**. The text says of Fig. 4 that its simulation uses the parameters in Table 1 (p. 3591) and refers to Table 1 where it discusses Figs. 1 and 3 (pp. 3589, 3590). The reading error of a line is about 0.1 point, and larger on the steep rise of Fig. 1 where CO$_2$ is nearly absent. The solid line of Fig. 3 was read from a CO$_2$ fraction of 0.0465 upward; its steep part is left out because Fig. 1 draws the same simulation. The symbols for methanol and ether in Fig. 4, several of which overlap, are left out, and the solid triangles of Fig. 5 (a higher space velocity) are not among the measured points scored below. The two symbols on the right-hand frame of Fig. 1 (CO$_2$ only: yield and outlet) are in the file as series ending in `_on_frame`, read by eye like the others of that kind.
#
# The comparison with the lines tests how to read the table. It is not a test of the rate law against nature; the scores on the measured points stand beside it.

# %%
for name in ("ng-1999-figs1-5.csv", "nasa9-dme-equilibria.csv"):
    print(cite_data(load_meta(name, page=PAGE)))
print(FIG.groupby(["figure", "kind"]).size().unstack(fill_value=0).to_string())

# %% [markdown]
# ## PyMRM implementation
#
# The unknowns are the three extents of each feed, an array of shape `(n_feeds, 3)`. `NumJac((n_feeds, 3))` differentiates the pointwise source, and `newton` solves all feeds in one sparse system. The steady state is reached by implicit steps of the unsteady reactor, each three times longer than the one before. There is no transport operator and no grid, so there is no order study.
#
# Before the first result, the functions are held against two tables of check values that were computed by scripts without pymrm and without the page's code (`data/check_values.csv`, `data/check_values_extra.csv`); the second table comes from a copy of the first script made while this page was written, so it is a second route but not an independent transcription. Their states come from a damped Newton iteration in one feed at a time with a complex-step Jacobian. They share with this page the equations, the constants and the digitised figures, so they guard the coding and not the choices listed above.

# %%
_s = time.time()
A0 = 15.23  # g h/mol times 3.6: the test condition of the check values, not a result
z0 = M.steady(ROOT, [0.1, 0.1], phi=[0.0, 0.5], A=A0)
n0 = M.feed(0.1) + M.COX * z0[1] @ M.NU
CV = {f"const_{k}_523": c[k] for k in c} | {"const_sqrtKH2_vbf_523": v["K3"], "Keqm1_graaf": KEQ[0], "Keqm2_graaf": KEQ[1], "Keqm3_nasa": KEQ[2]}
CV |= {"Keqm1_nasa": KEQ_NASA[0], "Keqm2_nasa": KEQ_NASA[1]} | {f"S0_e{i + 1}_per_COx": z0[1, i] for i in range(3)}
CV |= dict(zip(("S0_yield_total", "S0_yield_methanol", "S0_yield_dme"), M.yields(z0[1])))
CV |= dict(zip([f"S0_p_{k}_bar" for k in ("CO2", "CO", "H2", "H2O", "MeOH", "DME")], M.P * n0 / n0.sum()))
CV |= dict(zip(("S0_r1_mol_kg_s", "S0_r2_mol_kg_s", "S0_r3_mol_methanol_g_h"), M.rates(n0, ROOT)))
CV |= {"S0_outlet_co2_fraction": M.outlet_fraction(z0[1], 0.1), "S1_only_yield": 100 * z0[0, 0], "S1_only_outlet_co2_fraction": M.outlet_fraction(z0[0], 0.1)}
CV |= dict(zip(("S2_only_yield_printed_root_same_mass", "S2_only_yield_printed_root_A4.77"), M.total(UNDER, 0.1, A=[A0, 4.77])))
for h in (4, 1):
    x = [0.02, 0.1, 0.3, 0.6, 1.0]
    g = M.gain(ROOT, A0, x, h)
    CV |= {f"only_x{a}_H{h}": b for a, b in zip(x, g["without"])} | {f"total_x{a}_H{h}": b for a, b in zip(x, g["with"])}
CV["x_where_gain_is_3"] = np.exp(M.one_root(lambda lx: M.gain(ROOT, A0, np.exp(lx))["ratio"] - 3, np.log(5e-4), np.log(0.05)))[0]
s = minimize_scalar(lambda x: -M.total(ROOT, x, A=A0)[0], bounds=(0.03, 0.2), method="bounded", options={"xatol": 1e-8})
CV |= {"only_max_x": s.x, "only_max_yield": -s.fun}
xs, hs = [0.1, 0.6, 0.1, 0.02, 1.0], [4, 4, 1, 1, 4]
g90 = M.gain_at_approach(ROOT, xs, hs)
for i, (a, h) in enumerate(zip(xs, hs)):
    CV |= {f"eq_only_x{a}_H{h}": g90["equilibrium"][i], f"A_at_90pct_x{a}_H{h}": g90["A"][i], f"gain_at_90pct_x{a}_H{h}": g90["ratio"][i]}
for G in (27500, 192500):
    t = M.total(ROOT, 0.1, phi=[0.5, 1, 2], A=A0 * 27500 / G)
    CV |= {f"total_x0.1_phi{p}_GHSV{G}": q for p, q in zip((0.5, 1, 2), t)}
CV |= dict(zip(("only_x0.5_GHSV192500", "total_x0.5_phi0.5_GHSV192500"), M.total(ROOT, 0.5, phi=[0, 0.5], A=A0 / 7)))
f2 = FIG[(FIG.figure == 2) & (FIG.series == "combined_total_yield")]
free = lambda A: 100 * M.steady_co2_free(ROOT, A=A)[:, 0]
excess = free(A0 * 27500 / f2.x.to_numpy()) - f2.y.to_numpy()
CV |= {"co2free_total_GHSV27500": free(A0)[0], "fig2_combined_max_excess": excess.max(), "fig2_combined_min_excess": excess.min()}
CV |= {"bed_density_vbf_g_cm3": M.BED, "mass_factor": M.mass_factor(A0), "density_needed": M.mass_factor(A0) * M.BED,
       "S0_total_with_mass_from_GHSV": M.total(ROOT, 0.1, phi=0.5, A=A0 / M.mass_factor(A0))[0]}
f1, f345 = M.Fig1(FIG), M.Figs345(FIG)
Ap = M.fit_mass(UNDER, f1)
CV |= {"fit_A_K3_outside": M.fit_mass(ROOT, f1), "fit_A_printed_root": Ap}
UNITS = dict(zip(M.READINGS, ("perMeOH_kg_s", "perDME_kg_s", "perMeOH_same_unit", "perDME_same_unit")))
for tag, law, A in (("outside", ROOT, A0), ("printed", UNDER, Ap)):
    q, m = f1.score(law, A), f1.misses(law, A)[0][: f1.ny]
    CV |= {f"fig1_yield_max_{tag}": q["y_max"], f"fig1_yield_rms_{tag}": q["y_rms"], f"fig1_ratio_max_{tag}": q["o_max"],
           f"fig1_yield_max_x_above_0.1_{tag}": np.abs(m[f1.x[: f1.ny] > 0.1]).max()}
    CV |= {f"figs345_max_{tag}_{u}": np.abs(f345.misses(M.with_k6(law, r), A)).max() for r, u in UNITS.items()}
    nasa = replace(law, keq=KEQ_NASA)
    CV[f"fig1_yield_max_{tag}_nasaK"] = f1.score(nasa, M.fit_mass(nasa, f1))["y_max"]
for k, q in f345.by_series(f345.misses(ROOT, A0)).items():
    CV[k.replace("methanol_only_yield", "only").replace("_yield", "") + "_max"] = q
CV["mass_ratio_outside_over_printed_51pct"] = M.mass_for_yield(ROOT, 51, 0.1)[0][0] / M.mass_for_yield(UNDER, 51, 0.1)[0][0]
CHECK = assert_check_values(CV, page=PAGE)

CE, he = {}, M.gain(ROOT, A0, 0.1, [1.0, 2.0], cox=M.HE10([1.0, 2.0]))
for k, name in (("without", "only"), ("with", "total"), ("ratio", "ratio"), ("points", "points")):
    CE |= {f"he10_{name}_x0.1_H{h}": he[k][i] for i, h in enumerate((1, 2))}
CE |= {f"points_at_90pct_x{a}_H{h}": g90["points"][i] for i, (a, h) in enumerate(zip(xs, hs)) if a < 1}
for x, h, flow, G in ((0.1, 4, 1, 27500), (0.3, 4, 1, 27500), (0.1, 4, 7, 192500), (0.5, 4, 7, 192500), (1.0, 4, 7, 192500)):
    y = M.total(ROOT, x, h, A=A0 / flow)[0]
    lo, hi = M.mass_for_yield(ROOT, [y - 1, y + 1], x, h)[0] * flow / A0
    CE |= {f"mass_minus1_x{x}_GHSV{G}": lo, f"mass_plus1_x{x}_GHSV{G}": hi}
runs = FIG[(FIG.figure == 1) & (FIG.kind == "marker") & (FIG.series.str.replace("_on_frame", "") == "methanol_yield")]
for q in (runs.iloc[(runs.x - 0.1).abs().argmin()], runs.iloc[(runs.x - 0.5).abs().argmin()]):
    CE |= {f"run_x{q.x:.3f}_mass": M.mass_for_yield(ROOT, q.y, q.x)[0][0], f"run_x{q.x:.3f}_share": q.y / M.equilibrium_yield(q.x)}
CHECK2 = assert_check_values(CE, "check_values_extra.csv", page=PAGE)
jac = check_jacobian(lambda u: M.residual_function(ROOT, np.array([0.02, 0.1, 0.6]), phi=0.5, A=A0)(u), np.array([0.2, -0.1, 0.02, 0.2, -0.15, 0.05, 0.2, 0.1, 0.03]))
print("Jacobian against central differences:", "agrees" if jac["ok"] else "DIFFERS", "(relative tolerance 1e-4)")
TIMES["check values"] = time.time() - _s

# %%
CASE = M.Case(root=ROOT, printed=UNDER, nasa=KEQ_NASA)
WINDOW = (14.7, 15.5)  # CHOSEN window of the fitted A
STUDY = M.Study(CASE, FIG)
B = {}
for name in ("documents", "lines1", "borders", "equilibria", "singles", "lines345", "joint", "rival", "keq3", "corners", "points",
             "runs", "sensitivity", "gains", "approach", "weights", "fig2", "routes", "balances"):
    _s = time.time()
    B |= getattr(STUDY, name)()
    TIMES[name] = time.time() - _s
print(f"one mass per flow fitted to the lines of Fig. 1: A = {STUDY.A:.2f}, theta = {STUDY.A / 3.6:.2f} g h/mol")
assert np.isfinite(B["ap_dry_max"]), "the gain at a fiftieth of CO2 has no interior maximum"
assert B["corner_A_high"] > WINDOW[1]  # the text says that the highest rounding corner lies above the window of the fitted A

# %% [markdown]
# ## Results
#
# ### R1. Which reading of K3?
#
# **First the documents.** They do not depend on any calculation or on an equilibrium constant.

# %%
say(f"The five temperature coefficients of the methanol catalyst in Table 1 are those of Vanden Bussche and Froment ({B['doc_same_B']} of 5 equal), as the authors say (p. 3589), and the coefficient of K3 is the one tabulated there for the "
    f"root $\\sqrt{{K_{{H_2}}}}$. The authors add that \"Only minor changes to the parameters of the original rate equations were required\" (p. 3589). Read as the root, K3 is {B['doc_K3_over_root']:.2f} times the original value, a change of the same size as that of "
    f"$k_1$ (factor {B['doc_k1']:.2f}). Read as $K_{{H_2}}$ itself it would be {B['doc_K3_under_root']:.0f} times smaller than the original. "
    f"Against this stands the paper's own wording: the text calls K3 \"the adsorption constant of hydrogen\" (p. 3589), the Notation lists $K_i$ as adsorption constants (p. 3592), and no note under Table 1 says that it holds a root.")

# %% [markdown]
# **Then the calculation.** For each reading the mass per flow is fitted to the dashed lines of Fig. 1 (methanol catalyst alone), and the same mass is used for Figs. 3 to 5. This part depends on the equilibrium constants, which come after the table.

# %%
cols = f"{'reading of K3':<24}{'A':>7}{'mass factor':>12}{'Fig. 1':>9}{'best mass':>11}{'all points':>12}{'outlet':>9}{'Figs. 3-5':>11}{'measured 1':>12}{'measured 3-5':>14}"
print(cols)
for tag, name, f345_ in (("root", "as the root", B["f345_root"]), ("printed", "under the root", B["f345_printed_best"])):
    print(f"{name:<24}{B['A_' + tag]:>7.2f}{B['factor_' + tag]:>12.2f}{B['f1_y_max_' + tag]:>9.2f}{B['f1_minimax_' + tag]:>11.2f}{B['f1_every_' + tag]:>12.2f}{B['f1_o_max_' + tag]:>9.2f}{f345_:>11.2f}"
          f"{B[f'pt_{tag}_f1_points']:>12.2f}{B[f'pt_{tag}_f345_points']:>14.2f}")
print("A is 3.6 times the grams of methanol catalyst per mol/h of feed. Fig. 1: largest miss of the simulated yield, points; best mass: the mass that makes the largest miss smallest; all points: also those below 1 % of CO2 in COx;")
print("outlet: largest miss of the outlet CO2 fraction, x 100; Figs. 3-5: largest miss of the simulated lines, best of the four readings of k6;")
print("measured: rms on the MEASURED points, mass fitted to the measured runs of Fig. 1 (k6 per ether under the root, which is the better one there)")
print("\nlowest CO2/COx used in the fit   largest miss of Fig. 1: as the root / under the root / under the root with the best mass")
for b, (p, q, r_) in zip(M.BORDERS, B["border_table"]):
    print(f"{b:>10.3f} {p:>30.2f} {q:>12.2f} {r_:>12.2f}")

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.2))
xx = np.r_[np.linspace(0.004, 0.05, 40), np.linspace(0.055, 1, 60)]
F = lambda s, kind, n=1: FIG[(FIG.figure == n) & (FIG.series.str.replace("_on_frame", "") == s) & (FIG.kind == kind)]
for law, A, col, lab in ((ROOT, B["A_root"], "C0", "K3 as the root"), (UNDER, B["A_printed"], "C1", "K3 under the root")):
    q = M.steady(law, xx, A=A)
    ax[0].plot(xx, 100 * q[:, 0], col, label=lab)
    ax[1].plot(xx, M.outlet_fraction(q, xx), col, label=lab)
for a, s in zip(ax, ("methanol_yield", "outlet_co2_fraction")):
    a.plot(F(s, "line").x, F(s, "line").y, ".", color="0.35", ms=4, label="simulated line of the paper, digitised")
    a.plot(F(s, "marker").x, F(s, "marker").y, "o", color="k", mfc="none", ms=5, label="measured")
    a.set(xlabel="CO$_2$/(CO$_2$ + CO) in the feed")
ax[0].set(ylabel="methanol yield, %", title="Fig. 1: yield, methanol catalyst alone", ylim=(0, 60), xscale="log", xlim=(0.004, 1))
ax[1].set(ylabel="CO$_2$/(CO$_2$ + CO) in the outlet", title="Fig. 1: outlet")
ax[0].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
steep = F("methanol_yield", "line").query("x < 0.01").sort_values("x")
slope = np.polyfit(steep.x, steep.y, 1)[0]  # points of yield per unit of the CO2 fraction
low, high = B["f1_every_root"], min(B["f1_minimax_printed"], B["free_printed_minimax"])
say(f"With K3 as the root, one fitted mass brings the simulated yield of Fig. 1 to {B['f1_y_max_root']:.2f} points at worst (rms {B['f1_y_rms_root']:.2f}). With K3 under the root the largest miss is {B['f1_y_max_printed']:.1f} points, at a CO2 fraction of {B['f1_at_printed']:.3f}, and "
    f"{B['f1_minimax_printed']:.1f} for the mass that makes the largest miss smallest. The two differ mainly where CO2 is scarce: if only the points above a tenth of CO2 are used, the reading under the root misses by {B['border_printed_last']:.2f} and also passes the 2.0 of this page. "
    f"With the best mass it passes already from a CO2 fraction of 0.05 up ({B['border_best_from_005']:.2f}), and below that the best mass leaves a miss of at least {B['border_best_below_005']:.1f}, so this line separates the readings only below about five percent of CO2; the lines with both catalysts are in R2. "
    f"The digitised points below one percent of CO2, where a reading error of 0.0005 in the abscissa is {0.0005 * slope:.1f} points of yield, raise the misses to {B['f1_every_root']:.1f} and {B['f1_every_printed']:.1f}. The verdict is the same for any threshold between {low:.1f} and {high:.1f} points. The outlet fraction does not separate the readings: both stay within 0.02 ({B['f1_o_max_root'] / 100:.3f} and {B['f1_o_max_printed'] / 100:.3f}). "
    f"The weight of the outlet fraction in the fit of the mass is CHOSEN: without it the misses are {B['w0_root']:.2f} and {B['w0_printed']:.1f} for the root and under the root, with three times the weight {B['w3_root']:.2f} and {B['w3_printed']:.1f}.")
say(f"**The measured points do not decide.** With the mass fitted to the measured runs of Fig. 1, the rms on the {B['points_n']} measured points of Figs. 3 to 5 is {B['pt_root_f345_points']:.2f} points for K3 as the root and {B['pt_printed_f345_points']:.2f} for K3 under the root with k6 per mole of ether; on the measured points of Fig. 1 itself it is {B['pt_root_f1_points']:.2f} and {B['pt_printed_f1_points']:.2f}. "
    f"With the mass from the simulated lines the rms is {B['pt_root_f345_lines']:.2f} and {B['pt_printed_f345_lines']:.2f} on Figs. 3 to 5 and {B['pt_root_f1_lines']:.2f} and {B['pt_printed_f1_lines']:.2f} on Fig. 1. "
    f"The authors find that their model agrees well with the experiments over a range of feeds (p. 3592), and note a deviation from it at high space velocity and large ratios of alumina to methanol catalyst (p. 3592).")

# %% [markdown]
# **The equilibrium constants.** The paper cites them and prints no value. The table gives the largest miss of the simulated yield of Fig. 1 with the mass refitted each time.

# %%
print(f"{'pair Keqm1, Keqm2':<48}{'as the root':>12}{'under the root':>16}")
print(f"{'Graaf, quoted by Vanden Bussche and Froment':<48}{B['f1_y_max_root']:>12.2f}{B['f1_y_max_printed']:>16.2f}")
print(f"{'NASA polynomials':<48}{B['nasa_root']:>12.2f}{B['nasa_printed']:>16.2f}")
print(f"{'both fitted, least squares':<48}{B['free_root']:>12.2f}{B['free_printed']:>16.2f}")
print(f"{'both fitted, smallest largest miss':<48}{B['free_root_minimax']:>12.2f}{B['free_printed_minimax']:>16.2f}")
print(f"fitted over Graaf: as the root {B['free_K1_root']:.3f} and {B['free_K2_root']:.3f}; under the root {B['free_K1_printed']:.3f} and {B['free_K2_printed']:.3f}")
say(f"With NASA's constants neither reading returns the line. What singles out the first reading is that, with both constants free, it finds Graaf's values again within {100 * max(abs(1 - B['free_K1_root']), abs(1 - B['free_K2_root'])):.1f} %, "
    f"while the reading under the root still misses by {B['free_printed_minimax']:.1f} points at best with the mass and both constants free. The values in the handbook that the paper cites were not available for this page, so that pair is untested.")
print("\nK3 under the root with ONE printed constant refitted as well (factor on the constant, largest miss of the yield)")
print("constant   least squares        smallest largest miss")
for k, (a, b, d, e) in B["single_table"].items():
    print(f"{k:<8} x {a:<8.3g} {b:>6.2f}      x {d:<8.3g} {e:>6.2f}")
n_single = int(np.sum(B["single_minimax"] <= 2.0))
say(f"**The best rival.** Fig. 1 alone does not decide once a printed constant may change: {n_single} of the {len(M.SINGLES)} refits come within 2.0 points, the best with K4 at {B['rival_K4']:.2f} of its value. That set, however, misses Figs. 3 to 5 with every reading of k6. "
    f"It returns them, to {B['rival_f345']:.1f} points, only when k6 is refitted too, to {B['rival_k6']:.1f} times the printed value. So the lines do not exclude K3 under the root as such; with Graaf's equilibrium constants they exclude it together with the other constants of the table as printed. (K2 runs to the end of its range, practically zero.)")

# %% [markdown]
# ### R2. Which reading of k6?
#
# The paper does not say whether the rate of Eq. 10 counts methanol consumed or ether formed. Eq. 7 multiplies each rate by a stoichiometric coefficient and Eq. 4 has two methanol; taken literally, that counts ether. Its Notation gives one unit for all rates, mol per gram of catalyst and hour; the constants of the methanol catalyst come from a law in mol/(kg s). A common unit for all three rates only rescales the fitted mass, so what can be tested is the unit of k6 against that of k1 and k5. Four readings are scored on all lines of Figs. 3, 4 and 5 with the mass from Fig. 1, so no number is fitted here.

# %%
print(f"{'k6 counts, in':<32}" + "".join(f"{k:>26}" for k in ("K3 as the root", "under the root", "under, K4 refitted")))
for i, r in enumerate(M.READINGS):
    print(f"{r:<32}{B['f345_table_root'][i]:>26.2f}{B['f345_table_printed'][i]:>26.2f}{B['f345_table_K4'][i]:>26.2f}")
print("\nK3 as the root, k6 per mole of methanol in mol/(g h), largest miss per line:")
print("  " + ", ".join(f"{k.replace('_yield', '').replace('_', ' ')} {q:.2f}" for k, q in B["f345_series"].items()))
say(f"With K3 as the root the figures select moles of methanol per gram and hour for k6, beside mol/(kg s) for k1 and k5: {B['f345_root']:.2f} points at worst over {len(STUDY.f345.col)} points of eleven lines. The next reading misses by {np.sort(B['f345_table_root'])[1]:.1f}, and one unit for all three rates, as the Notation has it, by {B['f345_table_root'][2]:.1f}. The selected reading is also the unit of the source of the law: Bercic and Levec plot the rate in moles of methanol per gram and hour (1992, Fig. 3), and in 1993 (p. 2483) define it as methanol that disappears, in kmol/(kg h), which is the same number in mol/(g h). "
    f"With K3 under the root the best of the four misses by {B['f345_printed_best']:.1f}, with the least-squares mass of Fig. 1. One mass chosen for the smallest largest miss over the lines of Figs. 1, 3, 4 and 5 together, with the best of the four readings of k6, still leaves {B['joint_printed_005']:.1f} points for the lines from a CO2 fraction of 0.05 up and {B['joint_printed_010']:.1f} from 0.1 up; K3 as the root leaves {B['joint_root_005']:.1f} from 0.05 up. By the 2.0 points of this page the lines therefore separate the readings up to a CO2 fraction of about a tenth. With 8, 12 or 25 as the equilibrium constant of the dehydration the first number stays at or below {B['keq3_worst']:.2f}. "
    f"The rounding of the five constants of the methanol catalyst (32 corners) moves the fitted A between {B['corner_A_low']:.1f} and {B['corner_A_high']:.1f} and the miss in Fig. 1 to {B['corner_miss']:.2f} at most (the highest corner, {B['corner_A_high']:.2f}, lies just above the window of {WINDOW[0]} to {WINDOW[1]} that was set for the fitted value itself).")

# %%
fig, ax = plt.subplots(1, 3, figsize=(12.6, 4.2), sharey=True)
A = B["A_root"]
grids = (np.linspace(0.005, 1, 70), np.linspace(1, 4, 40), np.linspace(0, 2, 50))
args = (lambda q: dict(x=q, phi=0.5), lambda q: dict(x=0.1, h=q, phi=0.5), lambda q: dict(x=0.1, phi=q))
for a, n, g, f in zip(ax, (3, 4, 5), grids, args):
    y = M.yields(M.steady(ROOT, A=A, **f(g)))
    for j, (s, col) in enumerate((("total_yield", "C0"), ("methanol_yield", "C2"), ("dme_yield", "C3"))):
        a.plot(g, y[:, j], col, label={0: "total methanol", 1: "methanol", 2: "dimethyl ether"}[j])
        a.plot(F(s, "line", n).x, F(s, "line", n).y, ".", color=col, ms=4, alpha=0.6)
        a.plot(F(s, "marker", n).x, F(s, "marker", n).y, "o", color=col, mfc="none", ms=5)
    if n < 5:
        a.plot(g, M.total(ROOT, A=A, **(f(g) | {"phi": 0.0})), "0.4", ls="--", label="methanol catalyst alone")
        a.plot(F("methanol_only_yield", "line", n).x, F("methanol_only_yield", "line", n).y, ".", color="0.4", ms=3)
    a.set_title(f"Fig. {n}")
ax[0].set(xlabel="CO$_2$/(CO$_2$ + CO) in the feed", ylabel="yield, %", ylim=(0, 70))
ax[1].set(xlabel="H$_2$/COx in the feed (helium replaces H$_2$)")
ax[2].set(xlabel="g alumina per g methanol catalyst")
ax[0].legend(fontsize=8)
fig.suptitle("Curves: the law, K3 as the root. Dots: simulated lines of the paper. Open circles: measured.", fontsize=10)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R3. How much catalyst?
#
# The paper prints a space velocity and no mass. The next cell compares the fitted mass with the one that the space velocity gives for a bed of ordinary density, and shows how well one run fixes the mass.

# %%
say(f"The fit gives {B['A_root'] / 3.6:.2f} g of methanol catalyst per mol/h of feed. The printed space velocity gives {B['A_root'] / 3.6 / B['factor_root']:.2f} for a bed of {M.BED:.2f} g/cm³ and gas at 0 °C and 1 atm, so the fitted mass is {B['factor_root']:.1f} times larger ({B['factor_light_root']:.1f} to {B['factor_dense_root']:.1f} times for beds of {0.78 * M.BED:.1f} to {1.3 * M.BED:.1f} g/cm³). "
    f"The cause is not established. **This counts against the reading chosen here:** with K3 under the root the factor is {B['factor_printed']:.1f}, and for the best rival of the table above, with K4 and k6 refitted, it is {B['rival_factor']:.2f}. It is not decisive, because the original constants of Vanden Bussche and Froment, read as they define them, ask for still more catalyst in this reactor (factor {M.mass_factor(M.fit_mass(replace(ROOT, table=M.TABLE1 | M.VBF_TABLE2), f1)):.1f}). "
    f"A model that takes the mass from the space velocity gives {B['ghsv_total']:.0f} % total yield in the feed with a tenth of CO2 and four hydrogen per carbon oxide, where the law with the fitted mass gives {B['load_first']:.0f} %.")
print("one point of yield, methanol catalyst alone: mass for a yield one point low and one point high, over the true mass (law, K3 as the root)")
print("CO2/COx  H2/COx  flow   yield  share of equilibrium    low    high")
for x, h, flow, y, sh, lo, hi in B["sens_table"]:
    print(f"{x:>6.2f} {h:>7.0f} {flow:>5.0f}x {y:>7.1f} {sh:>14.2f} {lo:>14.2f} {hi:>7.2f}")
print("\nthe number A (3.6 times the grams of methanol catalyst per mol/h of feed) from ONE measured run of Fig. 1, and its error on the measured points of Figs. 3 to 5")
print("CO2/COx   yield   share     A    (yield -1, +1)     rms   worst")
for x, y, sh, a, lo, hi, r, w in B["run_table"]:
    print(f"{x:>6.3f} {y:>8.1f} {sh:>7.2f} {a:>6.1f}   ({lo:>5.1f}, {hi:>6.1f}) {r:>7.1f} {w:>7.1f}")
i, j, t = B["run_i"], B["run_j"], B["run_table"]
spread_, far_ = np.maximum(t[:, 5] / t[:, 3] - 1, 1 - t[:, 4] / t[:, 3]), t[:, 2] <= M.LIMIT
say(f"**Fit the mass to runs well away from equilibrium.** The authors call their flow \"sufficiently far from equilibrium conditions that the data are sensitive to the reaction kinetics of methanol synthesis, and close enough that synergy in DME synthesis is significant\" (p. 3590). In the law, for the mass, one point of yield at that flow is worth {100 * (1 - B['sens_low']):.0f} to {100 * (B['sens_high'] - 1):.0f} % of the mass in the feed of the first row, "
    f"and {100 * (1 - B['sens_low_7']):.0f} % at seven times the flow. The measured run at a CO2 fraction of {t[i, 0]:.3f} gives A = {B['run_near_A']:.1f} and then misses the measured points of Figs. 3 to 5 by {B['run_near_worst']:.1f} points at worst; the run at {t[j, 0]:.3f}, at {t[j, 2]:.2f} of equilibrium, gives {B['run_far_A']:.1f} and {B['run_far_worst']:.1f} points. "
    f"The {len(t)} runs lie between {B['run_share_least']:.2f} and {B['run_share_most']:.2f} of equilibrium, and one at a time they give A from {B['run_A_least']:.1f} to {B['run_A_most']:.1f}. "
    f"Only {B['run_far_n']} of them are as far from equilibrium as {M.LIMIT} of its yield or farther (CO2 fractions {' and '.join(f'{v_:.2f}' for v_ in t[far_, 0])}), and at those one point of yield moves A by {' and '.join(f'{100 * v_:.0f}' for v_ in spread_[far_])} %, more than the {100 * M.SPREAD:.0f} % that the rule allows, so {f'none of these {len(t)} runs meets' if B['run_both_n'] == 0 else 'some of these runs meet'} both conditions of the rule. "
    f"The rule is therefore a result of the law and not one tested here on measurements, and the scatter among the runs is a reason to use several. "
    f"The table also shows its limit: with CO2 only, or with little hydrogen, the yield is small or flat, and one point is much of the mass at the higher flow too.")

# %% [markdown]
# ### R4. When does the second catalyst pay?
#
# The authors report strong synergy for feeds with little CO$_2$ (p. 3590) and for low H$_2$/COx (p. 3591), and negligible synergy at high CO$_2$ (p. 3591). The law puts numbers on this. In Fig. 4 the hydrogen is replaced by helium, so its leanest feed holds 64 % helium. The right-hand columns below keep a tenth of helium instead, at the same mass per mole of feed. That is an application of the law to feeds that the paper does not have.

# %%
lean = F("total_yield", "marker", 4).query("x < 1.5").y
alone = F("methanol_only_yield", "marker", 4).query("x < 1.5").y
hh, xx4 = M.MAP_H, M.MAP_X
X, H = np.meshgrid(xx4, hh)
MAP = {k: M.gain(ROOT, B["A_root"], X.ravel(), H.ravel(), cox=cox) for k, cox in (("helium replaces hydrogen", M.COX), ("a tenth of helium", M.HE10(H.ravel())))}
for k, g in MAP.items():
    print(f"{k}: total yield without -> with 0.5 g alumina per g, %")
    print("H2/COx " + "".join(f"  CO2/COx {x:<6g}" for x in xx4))
    for i, h in enumerate(hh):
        print(f"{h:>5.1f}  " + "".join(f"  {a:>5.1f} -> {b:<5.1f}" for a, b in zip(g["without"].reshape(X.shape)[i], g["with"].reshape(X.shape)[i])))
fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.0), sharey=True)
for a, (k, g) in zip(ax, MAP.items()):
    for n, x in enumerate((0.02, 0.1, 0.3, 0.6)):
        a.plot(hh, g["points"].reshape(X.shape)[:, list(xx4).index(x)], "o-", color=f"C{n}", label=f"CO$_2$/COx {x:g}")
    a.set(xlabel="H$_2$/COx in the feed", title=k)
ax[0].set(ylabel="gain in total methanol yield, points")
ax[0].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say(f"With a tenth of helium, a tenth of the oxides as CO2 and one hydrogen per carbon oxide, the total yield goes from {B['he10_without_h1']:.1f} to {B['he10_with_h1']:.1f} %, a gain of {B['he10_points_h1']:.1f} points ({B['he10_ratio_h1']:.2f} times). With two hydrogen it is {B['he10_points_h2']:.1f} points ({B['he10_ratio_h2']:.2f} times), with four {B['he10_points_h4']:.1f} ({B['he10_ratio_h4']:.2f} times). These gains are at the same mass per mole of feed; at the same mass per mole of carbon oxides they are {B['he10_cox_points_h1']:.1f} and {B['he10_cox_points_h2']:.1f} points with one and two hydrogen, and {B['he10_points_h4']:.2f} with four, where the two bases coincide. "
    f"In that feed with one hydrogen the gain hardly depends on the reading of K3: the best rival of Fig. 1, with K4 and k6 refitted, gives {B['he10_rival_without_h1']:.1f} and {B['he10_rival_with_h1']:.1f} % without and with the second catalyst. It does depend on the equilibrium constants: with NASA's pair, the mass refitted, the yields are {B['he10_nasa_without_h1']:.1f} and {B['he10_nasa_with_h1']:.1f} %, a gain of {B['he10_nasa_points_h1']:.1f} points instead of {B['he10_points_h1']:.1f}, still larger than the {B['he10_nasa_points_h4']:.1f} points with four hydrogen. At the fitted mass per mole of carbon oxides instead of per mole of feed the feed with one hydrogen gives {B['he10_cox_without_h1']:.1f} and {B['he10_cox_with_h1']:.1f} %. "
    f"In the paper's lean feed with 64 % helium the yield goes from {B['lean_without_h1']:.1f} to {B['lean_with_h1']:.1f} %, as the authors' Fig. 4 shows (measured {alone.iloc[0]:.0f} and {lean.min():.0f} to {lean.max():.0f}), and the ratio of {B['lean_ratio_h1']:.1f} owes much to that dilution. On the map with a tenth of helium the gain in points falls with more hydrogen at CO2 fractions from 0.1 to 0.6; at 0.05 it is flat up to an H2/COx of 1.5 and then falls, at 0.02 it is largest near {B['map_x002_h_at_max']:g}, and with CO2 only it is at most {B['map_co2only_max']:.1f} points and rises with hydrogen.")
say(f"**The factor of three.** The authors find the total yield \"roughly three times higher\" for \"the low CO2 content syngas\" (p. 3591) without naming the composition. In the law with four hydrogen per carbon oxide the ratio depends on where the steep line of Fig. 1 is read: {B['ratio_x005']:.1f} at a CO2 fraction of 0.005, {B['ratio_x024']:.1f} at 0.024, and three at {B['x_ratio_3']:.4f}.")
q = B["ap_table"]
print("methanol catalyst alone at 0.90 of its equilibrium yield, then alumina added at the same mass of methanol catalyst")
print("CO2/COx  H2/COx      A   without    with   ratio   points")
for k, (x, h) in enumerate(((0.6, 4), (0.1, 4), (0.1, 1), (0.02, 1))):
    print(f"{x:>6.2f} {h:>7d} {q['A'][k]:>7.2f} {q['without'][k]:>8.1f} {q['with'][k]:>8.1f} {q['ratio'][k]:>7.2f} {q['points'][k]:>8.1f}")
say(f"**Equilibrium.** The authors state that the synergy is largest close to the methanol equilibrium (p. 3590) and show it with one feed, without CO2, at several flows (Fig. 2). Over the methanol catalyst alone the law gives nothing for that feed. With alumina (0.5 g per g, the paper's usual ratio; the caption gives none) it has a reacting state, reached here from a trace of CO2: with the fitted mass it lies {B['fig2_excess_min']:.1f} to {B['fig2_excess_max']:.1f} points above the {B['fig2_n']} measured totals, and with {M.CHOSEN_SCALE} of that mass (CHOSEN after looking at the points) within {B['fig2_gap_scaled']:.1f} points of each. The authors write that catalyst deactivation was insignificant in their methanol runs except with a CO2-free feed (p. 3589), and separately that deactivation in DME synthesis was not observed at the flow of 27,500 1/h (p. 3591); no cause is given here for the excess. For the feed with a tenth of CO2 and four hydrogen the law agrees: over {len(B['ap_points'])} masses, from {B['ap_share'][0]:.2f} to {B['ap_share'][-1]:.3f} of equilibrium, the gain in points rises at each of the {B['ap_steps_up']} steps. "
    f"With a fiftieth of CO2 it does not: the gain has a maximum of {B['ap_dry_max']:.1f} points near {B['ap_dry_share']:.2f} of equilibrium. Between feeds the approach alone does not tell the gain: at 0.90 of equilibrium the ratio runs from {B['ap_ratio_0']:.2f} to {B['ap_ratio_3']:.2f} and the gain from {B['ap_points_0']:.1f} to {B['ap_points_3']:.1f} points in the four feeds above. The feeds with one hydrogen hold 64 % helium.")

# %% [markdown]
# ### R5. How much alumina, and where not to use the law

# %%
f2m = FIG[(FIG.figure == 2) & (FIG.series == "methanol_only_yield")].y
say(f"From half a gram of alumina per gram of methanol catalyst to two, the total yield rises from {B['load_first']:.1f} to {B['load_last']:.1f} % and the ether yield from {B['load_ether_first']:.1f} to {B['load_ether_last']:.1f} %, in the feed with a tenth of CO2 at the printed flow. The authors describe this plateau (p. 3591). They also measured a maximum near half a gram at higher space velocities, which they attribute to irreversible deactivation of the catalyst; the law has no deactivation.")
say(f"Without CO2 the law makes no methanol over the methanol catalyst alone, where {f2m.min():.0f} to {f2m.max():.0f} % was measured (Fig. 2). The authors left these runs out of the fit because of deactivation (p. 3589); do not use the law there.")

# %% [markdown]
# ## Validation
#
# Six steady states are computed by two routes that share the rate function: the implicit march with pymrm, and LSODA integrating the unsteady reactor until it rests. The check tables above are the independent transcription. Two further checks use other equations: at a very large mass the methanol-only yield must meet the equilibrium computed from mass action alone, without any rate, and a mass must come back from a run that the second route has made. The element balances hold by construction, because the unknowns are extents.

# %%
print("largest gap, pymrm march against LSODA, 6 states: below 1e-7 " + f"(here {B['route_gap']:.1e})")
print("largest change with a hundred times tighter Newton tolerance: below 1e-9 " + f"(here {B['route_tol']:.1e})")
print("yield at a very large mass against mass action, 5 feeds: below 1e-5 points " + f"(here {B['route_action']:.1e})")
print("mass recovered from a run made by LSODA at CO2/COx 0.3, H2/COx 3, seven times the flow: relative error below 1e-7 " + f"(here {B['route_back']:.1e})")
print("element balances of C, H and O per mole of feed (by construction): below 1e-13 " + f"(here {B['balance_gap']:.1e})")
print("largest rate over the methanol catalyst in a feed without CO2:", B["co2_free_rate"])
print("steps of the march that had to be repeated with a shorter step at the test condition:", end=" ")
M.STEPS.update(dict.fromkeys(M.STEPS, 0))
M.steady(ROOT, np.linspace(0.02, 1, 50), phi=0.5, A=B["A_root"])
print(M.STEPS["failed"], "of", M.STEPS["failed"] + M.STEPS["accepted"])
assert M.STEPS["failed"] == 0

# %% [markdown]
# The numbers of the opening and those that carry a result are claims with their own check, and each claim has a defect or a competing reading below that makes it fail. Numbers in the tables and maps are printed by the code.

# %%
V, CH = (lambda r=0.02: {"rtol": r}), "chosen"
N2 = "2.0 points: CHOSEN, twice the distance between the paper's two drawings of one line"
SPEC = [  # (claim, kind, options)
    ("doc_same_B", "exact", {}), ("doc_K3_over_root", "value", V(1e-6)), ("doc_K3_under_root", "value", V(1e-6)), ("doc_k1", "value", V(1e-6)),
    ("A_root", "bound", dict(min=WINDOW[0], max=WINDOW[1], basis=CH, note="window of the build plan")), ("A_printed", "value", V()),
    ("f1_y_max_root", "bound", dict(max=2.0, basis=CH, note=N2)), ("f1_o_max_root", "bound", dict(max=2.0, basis=CH, note="0.02 in the outlet fraction, x 100")),
    ("f1_y_rms_root", "value", V(0.05)), ("f1_y_max_printed", "bound", dict(min=4.0, basis=CH, note="twice the 2.0 points")),
    ("f1_y_max_printed_value", "value", V(0.01)), ("f1_minimax_printed", "bound", dict(min=2.0, basis=CH, note=N2)), ("f1_minimax_value", "value", V()),
    ("f1_every_root", "bound", dict(max=2.0, basis=CH, note=N2)), ("f1_every_printed", "value", V()),
    ("border_root_worst", "bound", dict(max=2.0, basis=CH, note=N2)), ("border_printed_others", "bound", dict(min=2.0, basis=CH, note=N2)), ("border_printed_last", "value", V()),
    ("border_best_from_005", "value", V()), ("border_best_up", "bound", dict(max=2.0, basis=CH, note=N2)), ("border_best_below_005", "bound", dict(min=2.0, basis=CH, note=N2)),
    ("w0_root", "value", V()), ("w0_printed", "value", V()), ("w3_root", "value", V()), ("w3_printed", "value", V()),
    ("nasa_least", "bound", dict(min=2.0, basis=CH, note=N2)), ("nasa_root", "value", V()), ("nasa_printed", "value", V()),
    ("free_root", "bound", dict(max=2.0, basis=CH, note=N2)), ("free_printed", "bound", dict(min=2.0, basis=CH, note=N2)), ("free_printed_minimax", "bound", dict(min=2.0, basis=CH, note=N2)),
    ("free_K1_root", "bound", dict(min=0.9, max=1.1, basis=CH, note="a tenth of the quoted constant")), ("free_K2_root", "bound", dict(min=0.9, max=1.1, basis=CH, note="a tenth of the quoted constant")),
    ("rival_f1", "value", V(0.03)), ("rival_factor", "value", V(0.03)), ("rival_K4", "value", V(0.03)), ("rival_f345", "value", V(0.03)), ("rival_k6", "value", V(0.03)), ("f345_K4_best", "bound", dict(min=2.0, basis=CH, note=N2)),
    ("f345_root", "bound", dict(max=2.0, basis=CH, note=N2)), ("f345_root_value", "value", V()), ("f345_printed_best", "bound", dict(min=2.0, basis=CH, note=N2)), ("f345_printed_value", "value", V()),
    ("joint_printed_005", "value", V()), ("joint_printed_010", "value", V()), ("joint_root_005", "bound", dict(max=2.0, basis=CH, note=N2)),
    ("keq3_worst", "bound", dict(max=2.0, basis=CH, note=N2)), ("corner_A_low", "value", V(0.003)), ("corner_A_high", "value", V(0.003)), ("corner_miss", "bound", dict(max=2.0, basis=CH, note=N2)),
    ("pt_root_f345_points", "value", V()), ("pt_printed_f345_points", "value", V()), ("pt_root_f345_lines", "value", V()), ("pt_printed_f345_lines", "value", V()), ("pt_root_f1_points", "value", V()), ("pt_printed_f1_points", "value", V()), ("pt_root_f1_lines", "value", V()), ("pt_printed_f1_lines", "value", V()),
    ("factor_root", "value", V(0.005)), ("factor_dense_root", "bound", dict(min=3.0, basis=CH, note="well above one for the densest bed tried")), ("factor_printed", "value", V()), ("ghsv_total", "value", V(1e-3)),
    ("run_near_A", "value", V(1e-3)), ("run_far_A", "value", V(1e-3)), ("run_near_worst", "value", V()), ("run_far_worst", "value", V()), ("run_share_least", "value", V(1e-3)), ("run_share_most", "value", V(1e-3)), ("run_far_n", "exact", {}), ("run_both_n", "exact", {}), ("run_A_least", "value", V(1e-3)), ("run_A_most", "value", V(1e-3)),
    ("sens_low", "value", V(1e-3)), ("sens_low_7", "value", V(1e-3)),
    ("he10_without_h1", "value", V(1e-3)), ("he10_with_h1", "value", V(1e-3)), ("he10_points_h1", "value", V(1e-3)), ("he10_points_h2", "value", V(1e-3)), ("he10_points_h4", "value", V(1e-3)),
    ("he10_cox_without_h1", "value", V(1e-3)), ("he10_cox_with_h1", "value", V(1e-3)), ("he10_cox_points_h1", "value", V(1e-3)), ("he10_cox_points_h2", "value", V(1e-3)),
    ("he10_rival_without_h1", "value", V(1e-3)), ("he10_rival_with_h1", "value", V(1e-3)), ("he10_nasa_without_h1", "value", V(1e-3)), ("he10_nasa_with_h1", "value", V(1e-3)),
    ("he10_nasa_points_h1", "value", V(1e-3)), ("he10_nasa_points_h4", "value", V(1e-3)),
    ("map_falls_x01_06", "exact", {}), ("map_x005_first_step", "bound", dict(min=-0.01, max=0.01, basis=CH, note="flat: below a hundredth of a point")), ("map_x005_falls_after", "exact", {}),
    ("map_x002_h_at_max", "value", V(1e-3)), ("map_co2only_max", "value", V(1e-3)), ("map_co2only_rises", "exact", {}),
    ("fig2_excess_max", "value", V(1e-3)), ("fig2_excess_min", "value", V(1e-3)), ("fig2_gap_scaled", "value", V(1e-3)),
    ("lean_ratio_h4", "bound", dict(min=1.10, max=1.15, basis=CH, note="window of the build plan")), ("lean_ratio_h1", "bound", dict(min=4.0, max=5.0, basis=CH, note="window of the build plan")), ("lean_with_h1", "value", V(1e-3)),
    ("x_ratio_3", "bound", dict(min=0.0030, max=0.0042, basis=CH, note="window of the plan check")), ("ratio_x005", "value", V(2e-3)), ("ratio_x024", "value", V(2e-3)),
    ("ap_ratio_spread", "bound", dict(min=2.0, basis=CH, note="a factor of two between feeds at one approach")), ("ap_points_3", "value", V(1e-3)), ("ap_steps_up", "exact", {}),
    ("load_first", "value", V(1e-3)), ("load_last", "value", V(1e-3)), ("load_ether_last", "value", V(1e-3)),
    ("route_gap", "bound", dict(max=1e-7, basis="tolerance")), ("route_tol", "bound", dict(max=1e-9, basis="tolerance")), ("route_action", "bound", dict(max=1e-5, basis="tolerance")), ("route_back", "bound", dict(max=1e-7, basis="tolerance")),
    ("balance_gap", "bound", dict(max=1e-13, basis="identity", note="holds by construction: the unknowns are extents")),
    ("co2_free_rate", "bound", dict(max=1e-12, basis="identity", note="holds by construction: every rate has CO2 or a product as a factor")),
]
SAME = {"f1_y_max_printed_value": "f1_y_max_printed", "f1_minimax_value": "f1_minimax_printed", "f345_root_value": "f345_root", "f345_printed_value": "f345_printed_best"}


def derive(R):
    """Results by claim name; a few appear both as a verdict and as a value."""
    return dict(R) | {a: R[b] for a, b in SAME.items() if b in R}


D0 = derive(B)
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(D0[name]), **opt)
    else:
        getattr(claims, kind)(name, float(D0[name]), **opt)
claims.count("single_refits_within", B["single_minimax"], 2.0, above=False, min_margin=0.05)

ALL = ("lines1", "borders", "equilibria", "lines345", "points", "runs", "sensitivity", "gains", "approach", "weights", "fig2")
NO_ACID = ROOT.scaled(k6=1e-12)
WRONG = replace(ROOT, nu=np.where((np.arange(3)[:, None] == 2) & (np.arange(7) == 3), 0.0, M.NU))
ROWS = [  # (label, configuration, studies rerun)
    ("K3 put under the root in the page's own reading", replace(CASE, root=UNDER), ALL),
    ("K3 taken as the root in the competing reading", replace(CASE, printed=ROOT), ("lines1", "borders", "equilibria", "singles", "lines345", "joint", "rival", "points", "weights")),
    ("k6 per mole of ether instead of methanol", replace(CASE, root=M.with_k6(ROOT, "ether, mol/(g h)")), ("lines345", "gains", "approach")),
    ("concentrations in mol/m3 in Eq. 10", replace(CASE, root=replace(ROOT, conc=1000.0)), ("lines345", "joint")),
    ("constants of Vanden Bussche and Froment, Table 2", replace(CASE, root=replace(ROOT, table=M.TABLE1 | M.VBF_TABLE2)), ("documents", "lines1", "corners", "sensitivity")),
    ("equilibrium constant of the reverse shift halved", replace(CASE, root=ROOT.scaled(Keqm2=0.5)), ("lines1",)),
    ("Table 2 mistyped: k1 1.70, B of the root 17,917", replace(CASE, vbf=M.VBF_TABLE2 | {"k1": (1.70, 36696.0), "K3": (0.499, 17917.0)}), ("documents",)),
    ("NASA's equilibrium constants in the competing reading", replace(CASE, printed=replace(UNDER, keq=KEQ_NASA)), ("borders",)),
    ("Graaf's equilibrium constants in place of NASA's", replace(CASE, nasa=KEQ), ("equilibria",)),
    ("rival: only k6 refitted, K4 as printed", replace(CASE, rival=()), ("rival",)),
    ("dehydration equilibrium constant up to 1e9", replace(CASE, keq3_top=1e9), ("keq3",)),
    ("rounding corners of 50 half units", replace(CASE, corner_size=50.0), ("corners",)),
    ("alumina without activity", replace(CASE, root=NO_ACID), ("gains", "approach", "fig2")),
    ("bed twice as dense", replace(CASE, bed=2 * M.BED), ("lines1", "gains")),
    ("measured yields of Fig. 1 two points lower", replace(CASE, measured_shift=-2.0), ("runs",)),
    ("measured yields of Fig. 1 twelve points lower", replace(CASE, measured_shift=-12.0), ("runs",)),
    ("K2 0.1 % higher in the second route only", replace(CASE, lsoda_K2=1.001), ("routes",)),
    ("Keqm1 0.1 % higher in the mass action only", replace(CASE, action_K1=1.001), ("routes",)),
    ("companion march stopped after a step of ten residence times", replace(CASE, companion_last=10.0), ("routes",)),
    ("water of the dehydration left out", replace(CASE, root=WRONG), ("balances",)),
    ("a trace of CO2 (0.1 % of COx) in the CO2-free feed", replace(CASE, trace=1e-3), ("balances",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s, BREAK = time.time(), []
for row, case, only in ROWS:
    study, res = M.Study(case, FIG), {}
    for name in only:
        res |= getattr(study, name)()
    res = derive(res)
    if "single_minimax" in res:
        res["single_refits_within"] = int(np.sum(res["single_minimax"] < 2.0))
    BREAK += [(row, k, res[k], claims.breaks(row, k, res[k])) for k in claims.metrics if k in res]
TIMES["break table"] = time.time() - _s
print(f"{'injected defect or competing reading':<62} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<62} {len(hit):6d}  " + "; ".join(f"{m_}: {0.0 if abs(x_) < 1e-9 else float(x_):.4g}" for m_, x_ in hit[:3]))
_open = sorted(set(claims.metrics) - {m_ for _, m_, _, c_ in BREAK if c_})
print(f"\n{len(ROWS)} rows; claims that no row fails: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {q:.1f}" for k, q in TIMES.items()) + ")")

# %% [markdown]
# **What this page does not claim.** What the authors computed with: only the print is judged, and one reading of it returns their lines. The true mass of catalyst, or why the fitted one is larger than the space velocity suggests. That the measured points favour a reading of K3. Which rate law is best. Anything away from 250 °C and 50 bar, or in a tube. That deactivation does or does not explain a difference.
#
# **Other notes for a reader of the paper.** The caption of Fig. 4 gives helium up to 72 %; with 18 % carbon oxides and 18 % hydrogen it is 64 %. Table 1 cites Twigg (1986) and the reference list has Twigg (1989). The abstract and the conclusions date the dehydration model 1993, the reference list 1992, for the same volume and pages. The footnote of Table 1 takes the temperature coefficient of k6 from Bercic and Levec; the text of the same page says it was changed to 105 kJ/mol, about 10 % up. Table IV of Bercic and Levec (1992, p. 1037) gives 143.7 kJ/mol for this law and 117.2 kJ/mol from the slope of the initial rates, so 105 kJ/mol lies below both. The two heats of adsorption in Table 1, 70.5 and 41.1 kJ/mol, are those of Table IV for this law; the abstract of 1992 has 42.1 kJ/mol for water.

# %% [markdown]
# ## What pymrm adds
#
# Little. `NumJac` and `newton` solve all feeds, or all masses of a scan, in one sparse system, which makes the many refits of this page quick; SciPy would do the same feed by feed. `checks.find_roots` and `checks.check_jacobian` guard the equilibrium and the Jacobian. There is no transport operator, no grid and no tube on this page. The rate law, the yields and the effect of the feed are the authors'. What the page works out is how to read K3 and k6, what that rests on, and the gain at a fixed share of helium.

# %% [markdown]
# ## Reuse

# %%
say(f"""- **Typing in the table.** Use K3 as $\\sqrt{{K_{{H_2}}}}$, so the hydrogen term of Eqs. 8 and 9 is $K_3\\sqrt{{p_{{H_2}}}}$ with pressures in bar and $k_1$, $k_5$ in mol/(kg s). Take k6 per mole of methanol in mol/(g h), with concentrations in kmol/m³: the figures select this reading, and Bercic and Levec use these units for the same law. Take all three dehydration constants from one paper: Ng et al. refitted theirs to their own runs (p. 3590), and those of Bercic and Levec come from 320 to 360 °C (1992, Table IV). Use the equilibrium constants of Graaf et al. as quoted by Vanden Bussche and Froment (`keq_graaf`) with this table; with NASA's pair the constants do not return the paper's lines, and the handbook values that the paper cites were not available for this page.
- **The number A.** `fit_to_run` returns A from one measured yield, together with A for a yield one point lower and higher. `predict` takes A at the flow of the prediction: with the same catalyst at another flow, multiply A by the flow of the run and divide it by the new flow. A is 3.6 times the mass: divide it by 3.6 to get grams of methanol catalyst per mol/h of feed, helium included (`fit_to_run` returns that as `theta`). It warns when the run is above {M.LIMIT} of equilibrium (CHOSEN) or when one point moves A by more than a quarter (CHOSEN), and raises when the yield is above equilibrium or the feed has no CO$_2$. That a run near equilibrium fixes A badly follows from the law; the two limits are chosen, and none of the measured runs of Fig. 1 meets both. Use several runs, over the methanol catalyst alone and with CO$_2$ in the feed: the authors found that catalysts from runs with both catalysts at high space velocity had deactivated irreversibly (p. 3591). Do not take the mass from a space velocity whose basis is not given.
- **Range.** `predict` returns the three yields at 250 °C and 50 bar. The paper's feeds have CO$_2$ fractions from 0 to 1, H$_2$/COx from 1 to 4 and up to two grams of alumina per gram. Another temperature or pressure was not tested here. The authors note deviations from their model at high space velocity with much alumina (p. 3592). In the one series over several flows with alumina (Fig. 2, no CO$_2$) the law with the fitted mass is {B['fig2_excess_min']:.1f} to {B['fig2_excess_max']:.1f} points above the measured totals.""")

# %%
import warnings

LAW = M.Law(KEQ)
near, far = runs.iloc[B["run_i"]], runs.iloc[B["run_j"]]  # two measured runs of Fig. 1
for q in (near, far, runs.loc[runs.x.idxmax()]):  # the last is the run with CO2 only, far from equilibrium but poorly fixing A
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        r = M.fit_to_run(LAW, q.y, q.x)
    print(f"CO2/COx {q.x:.3f}, yield {q.y:.1f} %: A = {r['A']:.1f} ({r['low']:.1f} to {r['high']:.1f}); warning: {seen[0].message if seen else 'none'}")

# a run away from the page's feeds and at twelve times the flow of the prediction, made by the second route, then other conditions
A_true = 12.0
y_run = 100 * M.rest_lsoda(LAW, 0.25, 3.0, 0.0, A_true / 12)[0]
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    r = M.fit_to_run(LAW, y_run, 0.25, h=3.0)
print(f"made-up run at CO2/COx 0.25, H2/COx 3: yield {y_run:.1f} %, share {r['share']:.2f}, A = {r['A']:.3f} for {A_true / 12:.3f} ({r['low']:.2f} to {r['high']:.2f}); warnings: {len(seen)}")
p, q = M.predict(LAW, 12 * r["A"], 0.05, h=2.0, phi=1.0)[0], M.yields(M.rest_lsoda(LAW, 0.05, 2.0, 1.0, A_true))
print("A times twelve, for a flow twelve times lower than that of the run")
print("predicted at CO2/COx 0.05, H2/COx 2, one gram of alumina per gram: total {:.2f}, methanol {:.2f}, ether {:.2f} %".format(*p))
print("the second route there:                                            total {:.2f}, methanol {:.2f}, ether {:.2f} %".format(*q))
for bad in (dict(measured=70.0, x=0.1), dict(measured=30.0, x=0.0)):
    try:
        M.fit_to_run(LAW, **bad)
    except ValueError as err:
        print("raises:", err)

# %% [markdown]
# **Related pages.** `C2.5` has the law of Vanden Bussche and Froment as they print it, `C2.21` compares it with six others in measured tubes, `C2.4` has Graaf's law in a mixed reactor, and `D3.3` a cooled methanol tube.
#
# ### References
#
# Ng, K. L., Chadwick, D. and Toseland, B. A. (1999). *Kinetics and modelling of dimethyl ether synthesis from synthesis gas.* Chemical Engineering Science **54**, 3587-3592, doi 10.1016/S0009-2509(98)00514-4. Read in full.
#
# Vanden Bussche, K. M. and Froment, G. F. (1996). *A steady-state kinetic model for methanol synthesis and the water gas shift reaction on a commercial Cu/ZnO/Al$_2$O$_3$ catalyst.* Journal of Catalysis **161**, 1-10, doi 10.1006/jcat.1996.0156. Pages 5 to 7 read for this page.
#
# McBride, B. J., Zehe, M. J. and Gordon, S. (2002). *NASA Glenn coefficients for calculating thermodynamic properties of individual species.* NASA/TP-2002-211556. The data file was read, the report was not.
#
# Bercic, G. and Levec, J. (1992). *Intrinsic and global reaction rate of methanol dehydration over γ-Al$_2$O$_3$ pellets.* Industrial & Engineering Chemistry Research **31**, 1035-1040, doi 10.1021/ie00004a010. Read for the dehydration law, its units and Tables III and IV.
#
# Bercic, G. and Levec, J. (1993). *Catalytic dehydration of methanol to dimethyl ether. Kinetic investigation and reactor simulation.* Industrial & Engineering Chemistry Research **32**, 2478-2484, doi 10.1021/ie00023a006. Read for Eq. 1, Table III and the Nomenclature. The correction of 2023 (**62**, 5449, doi 10.1021/acs.iecr.3c00674) puts the apparent law (Eq. 12) in mole percent, with adsorption constants in 1/%; this page does not use that law.
#
# Cited by these and not consulted: Graaf et al. (1986) (equilibrium constants); Twigg (1989) and Stull et al. (1969) (the equilibrium constants cited in Table 1).

# %%
# The numbers written by hand in the opening, README.md, meta.yaml and models.yaml, each against its claim
SAYS = {"f345_root": ["at most 2.0"], "f1_every_root": ["at most 2.0"], "f1_minimax_value": ["3.3"], "factor_root": ["4.5"],
        "he10_without_h1": ["23"], "he10_with_h1": ["37"]}
for name, literals in SAYS.items():
    for literal in literals:
        claims.says(literal, name)
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

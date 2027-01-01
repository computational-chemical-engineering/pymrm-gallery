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
# title: "Numaguchi and Kikuchi (1988): a steam-reforming rate law tied to one effectiveness factor"
# description: "The Numaguchi-Kikuchi reforming law rebuilt and tested as an intrinsic law: one constant effectiveness factor redraws the paper's 2-bar design curves from 5,000 to 8,500 1/h, while its own pellet equation, solved for an isothermal pellet without film, gives, for the pore diffusivities scanned here, which rise as T^0.5 to T^1.75, a factor that falls about tenfold or more along that bed."
# categories: [sec:C, struct:S2, struct:S3, struct:S8, tier:T2, data:tier4]
# date: 2026-12-22
# ---
#
# # Numaguchi and Kikuchi (1988): a steam-reforming rate law tied to one effectiveness factor
#
# **Catalog ID:** `C2.2` · **Structures:** `S2` (bed), `S3` (pellet), `S8` (pellets nested in the bed) · **Tier:** T2
#
# Numaguchi and Kikuchi fitted a rate law for steam reforming and shift to five runs of a packed tube with
# cylindrical pellets of 5/8 × 1/4 and 5/8 × 5/8 (units not printed). They give two sets of constants: YY, "the intrinsic rate equation", and NN, an apparent law
# fitted without diffusion (p. 2299), and compare the catalyst volumes that the two need. This page rebuilds the
# law from its printed constants, solves the paper's pellet equation for an isothermal pellet without film, and asks
# whether the design curves and the five measured outlets show an intrinsic law.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.6"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.2-numaguchi-kikuchi-smr-effectiveness"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, NumJac, newton and checks.
# scipy: the march along the bed (solve_ivp) and the refits (least_squares).
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_claims, load_data, load_meta
import model as M
import studies as S

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def quick(**changes):
    """A changed configuration, marched with looser tolerances."""
    return replace(M.C0, tol=1e-7, **changes)


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# Steam reforming, CH₄ + H₂O ⇌ CO + 3 H₂ (RF), runs together with the shift reaction, CO + H₂O ⇌ CO₂ + H₂ (SF).
# Industrial pellets are millimetres in size and the reaction is fast, so the gas inside a pellet is far more
# converted than the gas around it. A law fitted to such pellets without a pellet model is an *apparent* law: it
# holds for that pellet. An *intrinsic* law can be put in any pellet, provided that diffusion was removed from the
# data correctly.
#
# The paper describes how it did this: the rate equations "were determined by the calculation of mass and heat
# balances considering interphase and intraphase diffusions using a numerical solution of the non-linear two-point
# boundary value problem" (abstract, p. 2295). It also states the consequence for the constants: the apparent
# activation energy "is approximately half of the intrinsic activation energy" (p. 2299), which it
# ascribes to "the effect of intraphase diffusion" (p. 2299), and it says that the deviation in catalyst volume "could
# be mainly ascribed to the difference of activation energy between YY and NN" (p. 2295). These statements are the authors'.
#
# The question here is narrower. Can the printed law be used as what it is called, and does the printed material
# decide it? `C2.1` tests the rival law of Xu and Froment on data taken with crushed catalyst and has no pellet;
# `D3.1` puts that rival law in a pellet and a tube; `C2.5` puts a printed kinetic model back against the authors' own reactor simulations.

# %% [markdown]
# ## The published model
#
# **Rate law (p. 2298, Eqs. 13 and 14, Table 2).** Rates are per m³ of catalyst *bed*, pressures in bar:
#
# $$R_{RF} = k_R^\circ e^{-E_R/RT}\,\frac{P_{CH_4}-P_{CH_4}(eq)}{P_{CH_4}^{\alpha_R}P_{H_2O}^{\delta_R}},\qquad
#   R_{SF} = k_S^\circ e^{-E_S/RT}\,\frac{P_{CO}-P_{CO}(eq)}{P_{CH_4}^{\alpha_S}P_{H_2O}^{\delta_S}} .$$
#
# | constant | Table 2 | constant | Table 2 |
# |---|---|---|---|
# | $k_R^\circ$ | 9.286 × 10⁸ | $k_S^\circ$ | 8.688 × 10⁵ |
# | $E_R$ | 106,870 | $E_S$ | 54,531 |
# | $\alpha_R$, $\delta_R$ | 0.00, 0.596 | $\alpha_S$, $\delta_S$ | 0.00, 0.00 |
#
# The paper prints no formula for the equilibrium pressures. Dividing the numerator of its Eq. 11 by $P_{H_2O}$
# gives the reading used here, $P_{CH_4}(eq) = P_{CO}P_{H_2}^3/(K_1P_{H_2O})$ and
# $P_{CO}(eq) = P_{CO_2}P_{H_2}/(K_2P_{H_2O})$; a competing reading is scored in R3.
#
# **Apparent law NN.** The same form, with constants printed as curves in Fig. 6.
#
# **Bed (Eqs. 1 and 2, p. 2297).** One-dimensional plug flow. With $x$ the methane converted and $y$ the CO₂
# formed per mole of methane fed, $z$ the length fraction, $F = SV_0/[V_N(1+S/C)]$ and tube diameter $d$:
#
# $$\frac{dx}{dz}=\frac{R_{RF}}{F},\qquad \frac{dy}{dz}=\frac{R_{SF}}{F},\qquad
#   \Big(\sum_i n_ic_{p,i}\Big)\frac{dT}{dz}=\frac{4\,q(z)}{d\,F}-\frac{dx}{dz}\Delta H_{RF}-\frac{dy}{dz}\Delta H_{SF}.$$
#
# The design cases use $d$ = 0.06 m and a heat flux that rises linearly from 84,000 to 250,000 kJ/(m² h) (p. 2299).
# The tube length of the design cases is not printed and drops out of these equations.
#
# **Pellet (Eq. 6, p. 2297).** A sphere with $dC_j/dr=0$ at the centre and $C_j=C_{js}$ at the surface. In
# $\rho=r/R_p$ and partial pressures, one group remains,
# $\Lambda_j = D_{jv}(\rho_p/\rho_a)/R_p^2$ (1/h):
#
# $$\Lambda_j\,\frac{100}{RT}\,\frac{1}{\rho^2}\frac{d}{d\rho}\Big(\rho^2\frac{dP_j}{d\rho}\Big) = -\sum_k R_k(j),
#   \qquad \eta_k=\frac{\text{rate in the pellet}}{\text{rate }R_k(j)\text{ of Eq. 8, taken here at the surface composition}}\ \text{(Eq. 8)}.$$
#
# **How the paper designs with the two laws:** "The reformer is designed by calculating equations (1) - (6) with YY
# or equations (1) - (2) with NN" (p. 2299). So the design with YY solves the pellet equation.
#
# **When can the factor be constant? (the page's own remark, from the Thiele modulus).** With strong diffusion resistance and one
# irreversible first-order reaction, $\eta\propto(\Lambda/k)^{1/2}$. A constant $\eta$ over a range of temperatures then
# needs $\Lambda\propto k$: a diffusivity with the activation energy of the reaction. R4 tests this with the full
# reversible kinetics.
#
# | symbol | meaning | code |
# |---|---|---|
# | $R_{RF}$, $R_{SF}$ | rates, kmol/(m³ bed h) | `ReformingLaw` |
# | $\Lambda$ | diffusivity group of CH₄ at 1000 K, 1/h | `diffusivity`, `Lam` |
# | $\eta$ | effectiveness factor of RF | `eta_along` |
# | $x$, $y$, $T$ | extents and temperature of the bed | `Bed.at` |
# | $\Delta T_{ap}$ | approach temperature with NN minus that with YY, K | `approach_difference` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed:** Table 2; the heat flux and tube diameter; the conditions of Figs. 7 to 11; the range of
# effectiveness factors, "ηR, ηS = 0.05 - 0.065" (abstract, p. 2295); the excess catalyst volume of 11.9 % at 2.0 bar,
# 5,000 1/h, S/C 4.5 and 823 K (p. 2295); "(rate by NN)/(rate by YY) = 13.5 at 2 bar, 723 K" (p. 2299).
#
# **Not printed:** the pore diffusivity, the densities, the film coefficients, the pellet conductivity, the
# equilibrium constants, the heats of reaction, the constants of NN as numbers, and the temperature profiles of
# four of the five runs.
#
# **Fitted by the page:** one number, η = 0.054, CHOSEN at about the larger of the best values for Fig. 11 and for the
# approach temperatures, which R3 prints.
#
# **CHOSEN by the page:**
#
# - E in Table 2 is in J/mol, although the foot of the table prints kJ/g-mol (the abstract prints 106.87 kJ/g-mol);
# - NN: least squares of $\ln k$ in $1/T$ on Fig. 6, each residual weighted by $k$; steam exponent as in YY, after
#   "expressed by the same term" (p. 2299);
# - $\eta_S=\eta_R$, after the abstract; normal conditions 0 °C and 1 atm, $V_N$ = 22.414 m³/kmol (the paper prints
#   "N.T.P.", p. 2301, without a temperature);
# - $K_1$, $K_2$, heats and heat capacities from the NIST Shomate rows of page `D3.8`; ideal gas; no pressure drop;
# - pellet: isothermal, no film (the paper calls the difference of concentration by interphase diffusion "small", p. 2299;
#   it does not say so of the film temperature difference), diffusivity
#   $\Lambda\,(T/1000)^m$ with $m$ = 0.5 or 1.75, equal diffusivities or Knudsen ratios $D_j\propto M_j^{-1/2}$, no
#   effect of pressure on D, and Λ from 20 to 500 1/h;
# - for the variants in R4 only: conductivity of the pellet 0.3 W/(m K), heat film 500 W/(m² K), $\rho_p/\rho_a$ = 0.6, and
#   a diffusivity of CH₄ in the local bulk gas after Wilke with the diffusion volumes of Fuller et al.;
# - the shape of the unprinted temperature profiles of Table 1: that of Fig. 2, or a power of $z$;
# - in R7, $E_S/E_R$ kept at the ratio of Table 2; in R8, one scale factor between the two laws;
# - every threshold in the claims table: windows for the results (C1 to C19), tolerances of the numerics, and the test
#   under other choices.
#
# The headline results are repeated at competing choices in "The headline under other choices".

# %%
C0 = M.C0
R_P = M.R_PELLET  # m, sphere with the V/S of a 5/8 x 1/4 inch cylinder
LAM_TO_D = R_P**2 / 3600  # Lam (1/h) to D rho_p/rho_a (m2/s)
print(f"Table 2: kR0 {C0.kR0:g}, ER {C0.ER:g} J/mol, kS0 {C0.kS0:g}, ES {C0.ES:g} J/mol, delta_R {C0.dR}")
print(f"design: d {C0.d_tube} m, heat flux {C0.q_in:g} to {C0.q_out:g} kJ/(m2 h); V_N {C0.VN} m3/kmol; eta {C0.eta} (fitted)")
print(f"equivalent sphere R_p {1e3 * R_P:.2f} mm (inch assumed); Lam 20, 66, 500 1/h is D rho_p/rho_a = "
      + ", ".join(f"{L * LAM_TO_D:.1e}" for L in (20, 66, 500)) + " m2/s (page's estimate, not the paper's)")

# %% [markdown]
# ## The data
#
# - **Table 1 (p. 2296), MEASURED:** the outlet methane and CO₂ of five runs. It is the page's only set of
#   measurements read as printed numbers, and it is typed into `model.py` as `RUNS`.
# - **Figs. 2, 3, 5 to 11, DIGITISED** (tier 4), one file and one provenance sidecar each. Fig. 2 is measured (run
#   No-4). The abscissae of Fig. 3 are measured. **Figs. 5 and 6 are regression results and Figs. 7 to 11 are the
#   authors' simulations**: they show what the paper computed.
# - **Fig. 4 (p. 2298), not used:** measured concentrations along the bed of a sixth run (21 bar, 840 K at the inlet,
#   7,260 1/h), which the paper compares with the curve computed with Table 2 ("the computed curve agrees with the
#   experimental results", p. 2298). Its temperature profile is not printed (its S/C is not printed either, but follows from
#   the drawn concentrations) and the page did not digitise it, so what it could add to the five outlets is not tested here.
# - **From page `C2.1`:** the constants of Xu and Froment (1989). What that page found about these rows and what it
#   means here: the constants have two reference temperatures (the CSV's pre-exponential factors already account for
#   that); they hold for the partially deactivated reference catalyst, which enters here only through a free scale
#   factor; there is no CO₂ term in the denominator; the pre-exponential factors recomputed from the printed values of
#   Table 5 (the constant at its reference temperature, and E) differ from those tabulated in Table 6 by up to the
#   percentage printed below, more than the rounding of E alone allows and small against the comparison in R8.
# - **From page `D3.8`:** the NIST Shomate rows. That page notes small enthalpy steps where two temperature
#   ranges meet (up to 13 J/mol); they are far below the heats of reaction.
# - **Check values:** computed by an independent script, not by this page.

# %%
FIGS = (2, 3, 5, 6, 7, 8, 9, 10, 11)
D = {f"fig{i}": load_data(f"numaguchi1988-fig{i}.csv", page=PAGE) for i in FIGS}
D["thermo"] = M.Thermo(load_data("nist-webbook-shomate.csv", page="D3.8-degroote-froment-cpox-adiabatic-reformer"))
D["xf"] = load_data("xu-froment-1989-parameters.csv", page="C2.1-xu-froment-smr")
for f in [f"numaguchi1988-fig{i}.csv" for i in FIGS] + ["check_values.csv"]:
    print(cite_data(load_meta(f, page=PAGE)))
print("points per figure:", {n: len(v) for n, v in D.items() if n.startswith("fig")})
print(f"C2.1, largest round-trip deviation of a pre-exponential factor: "
      f"{load_claims('C2.1-xu-froment-smr')['param_round_trip_worst_pct']:.2f} %")

# %% [markdown]
# ## PyMRM implementation
#
# pymrm solves the pellet. The results with a constant factor (R1 to R3, R7) do not need it: `scipy`'s `solve_ivp`
# does them.
#
# - **Operators.** `construct_grad` and `construct_div` with `nu=2` (sphere) on a grid graded to the surface, depth
#   = `expm1(6 s)/expm1(6)`, assembled once. Boundary conditions with the outward normal: $dP/d\rho=0$ at the centre;
#   $P=P_{bulk}$ at the surface.
# - **Fields.** Two reactions, so two unknown pressures (CH₄, CO₂); the other three follow from the flux relations.
#   The equation is divided by $\Lambda$, which leaves the diffusion operator constant.
# - **`NumJac` on (pellet, cell, field)** couples the two fields of one cell; **`newton`** solves all pellets of a
#   batch at once: 101 positions of a bed, or one pellet in each of many beds.
# - **Nesting.** Each evaluation of the right-hand side of the bed solves its pellets, warm-started. Beds with
#   different $\Lambda$ march together, and every pellet result is extrapolated from 40 and 80 cells (Richardson).
#
# The studies are functions of one configuration, so a break row below is a call with one argument changed. The
# scored readings, the other choices and the break rows march with looser tolerances (relative 1e-7, and 1e-5 with
# pellets) than the results (1e-10 and 1e-7); the row "page's choices" shows how little that matters.

# %%
base = M.Case(C0, D)
B = {}
for name in ("law", "point", "outlets", "fig11", "design", "excess", "L66", "eta", "sets", "family", "overdesign",
             "reference", "variants", "run1", "fig3", "ident", "xf", "reverse", "order", "routes", "radau"):
    _t = time.time()
    B.update(getattr(M, f"study_{name}")(base))
    TIMES[name] = time.time() - _t
B.update(S.study_fig7(base, detail=True))
B.update(S.study_scale(base, 10.0, tag="x10_"))
B.update(S.study_scale(base, 10.0, 140e3, tag="E140_"))
B.update(S.study_scale(base, 0.1, tag="x01_"))
_k = M.Case(replace(C0, VN=24.055), D)
B["reject_VN_24.055_rms_K"] = M.study_design(_k, detail=False)["dTap_2bar_rms_K"]
B["reject_VN_24.055_fig11_YY_pct"] = M.study_fig11(_k)["c7_YY_rms"]
B["table1_fit_rms_fig2_ER200"] = M.study_ident(base, (200.0,), ("fig2",))["c16_max"]
ERR11 = sorted(float(v) for v in re.findall(r"([\d.]+) %", load_meta("numaguchi1988-fig11.csv", page=PAGE)["acquisition"]["estimated_error"])[:2])  # of Fig. 11, % CH4
B["reject_deltaNN_0.8_rms_K"] = M.study_design(M.Case(replace(C0, dR_NN=0.8), D), detail=False)["dTap_2bar_rms_K"]
B["excess_volume_pct_flux_held"] = M.study_excess(M.Case(replace(C0, excess_reading="held"), D))["excess_volume_pct_eta0.054"]
_tab = load_data("check_values.csv", page=PAGE)
CHECK = assert_check_values({n: B[n] for n in _tab.name}, page=PAGE)
_gap = M.jacobian_gap(base)
assert _gap < 1e-3
print(f"check_jacobian of the pellet residual on 40 cells: relative mismatch below 1e-3 (here {_gap:.1e})")
assert B["c18_rich_gap"] < 1e-5 and B["c19_gap"] < 2e-3, "stop rule: numerics"
assert 0.045 < B["fig11_best_eta"] < 0.06, "stop rule: eta of the YY curve"

# %% [markdown]
# ## Results
#
# ### The message

# %%
OD = [B[f"overdesign_pct_L{L}_m{m}"] for L in (20, 500) for m in ("0.5", "1.75")]
MESSAGE = (
    "**One constant effectiveness factor, 0.054, on the intrinsic rates of Table 2 redraws this paper's design curves at 2 bar and space velocities from 5,000 to 8,500 1/h; use it only for that, not inside a pellet model.** "
    "This page fitted the factor, inside the range 0.05 to 0.065 that the abstract prints; under those conditions it meets the methane profile of Fig. 11 within <<c:.3f>> % CH₄ (rms) and the approach temperatures of "
    "Figs. 7 to 10 within <<k:.2f>> K (rms), but at 3,200 1/h it misses Fig. 10 by <<miss:.0f>> K. "
    "The paper's own pellet equation does not give a constant factor along that bed: for an isothermal pellet without film, with a pore diffusivity that rises as $T^{0.5}$ to $T^{1.75}$, "
    "the factor falls <<lo:.1f>> to <<hi:.1f>> fold from inlet to outlet over the diffusivities scanned here (723 K at the inlet). "
    "The size of the pore diffusivity is not printed, and it decides how much extra catalyst the apparent rate law asks for: 11.9 % in the paper (823 K at the inlet), <<a:+.1f>> to <<b:+.1f>> % over the range of diffusivities scanned here. "
    "The paper says that it designs by \"calculating equations (1) - (6) with YY\" (p. 2299), so with its film and pellet equations; which diffusivity it used, and why its curves at 2 bar and 5,000 to 8,500 1/h follow a constant factor, is not known.")
say(MESSAGE, lo=B["c10_const_states_min"], hi=B["c10_const_states_max"], a=min(OD), b=max(OD), c=B["c7_YY_rms"], k=B["dTap_2bar_rms_K"], miss=B["dTap_SV3200_minus_fig_K"])
say("The diffusivity is given here as Λ, the pore diffusivity of methane at 1000 K times the ratio of bed to pellet density, over the pellet radius squared; the scan covers Λ from 20 to 500 1/h. "
    "Two ways to fix it do not agree. Where the intrinsic law comes closest to the paper's apparent curve (Λ <<L0:.1f>> to <<L1:.1f>> 1/h, within <<n1:.3f>> % CH₄ rms) the extra catalyst is "
    "<<m0:+.1f>> to <<m1:+.1f>> %; where the pellet meets the methane measured in run 1 (Λ <<l0:.1f>> to <<l1:,.0f>> 1/h, taken equal at 1.2 and 2 bar) it is <<e0:+.2f>> to <<e1:+.1f>> % (seven temperature profiles were tried, because that of run 1 is not printed; for two of them Λ lies above the scanned 500 1/h). "
    "The abstract does not say whether its range belongs to the runs or to this bed.",
    L0=B["c12_Lam_min"], L1=B["c12_Lam_max"], n1=B["c12_max"], m0=B["nnfit_excess_min"], m1=B["nnfit_excess_max"], l0=B["run1_Lam_min"], l1=B["run1_Lam_max"],
    e0=B["run1_excess_min"], e1=B["run1_excess_max"])
say("**The sign of the extra volume.** The 11.9 % is for 2 bar, and the page has two diffusivities to put in it. The one that run 1 asks for (R6; the same diffusivity at the 1.2 bar of that run and at the 2 bar of the "
    "design is assumed) gives the paper's sign, from <<e0:+.1f>> to <<e1:+.1f>> %; the one that meets the apparent curve of Fig. 11 (Λ <<L0:.1f>> to <<L1:.1f>> 1/h) gives <<n0:+.1f>> to <<n1:+.1f>> %, so no over-design. "
    "Run 1 asks for Λ from <<l0:.0f>> to <<l1:,.0f>> 1/h, Fig. 11 for <<L0:.0f>> to <<L1:.0f>> 1/h: the two diffusivities do not agree. Part of the spread is the apparent law's: Λ <<L0:.1f>> to <<L1:.1f>> is fitted to its curve, "
    "and that law itself needs a factor of <<f0:.2f>> to <<f1:.2f>> on its rates for run 1, depending on the temperature profile, which is not printed. "
    "For the measured methane the smallest Λ of the pellet is <<l0:.1f>> 1/h; the page has no cause for that difference (R6).",
    e0=B["run1_excess_min"], e1=B["run1_excess_max"], n0=B["nnfit_excess_min"], n1=B["nnfit_excess_max"], l0=B["run1_Lam_min"], l1=B["run1_Lam_max"],
    L0=B["c12_Lam_min"], L1=B["c12_Lam_max"], f0=B["run1_NN_eta_min"], f1=B["run1_NN_eta_max"])
say("The numbers behind it. Fig. 11 (DIGITISED, reading error <<r0:g>> to <<r1:g>> % CH₄): with η = 0.054 the YY curve is met within <<c:.2f>> % CH₄ (rms); with the pellet equation "
    "the closest approach to it over Λ and three sets of diffusivities is <<y:.2f>> %, and the same law comes within "
    "<<n0:.2f>> to <<n1:.2f>> % of the NN curve. The scanned Λ corresponds to $D\\rho_p/\\rho_a$ from <<d0:.1e>> to <<d1:.1e>> m²/s "
    "for a sphere with the volume to surface ratio of the 5/8 × 1/4 (inch assumed) pellet; that is the page's estimate. "
    "The range is the authors' own number, printed in the abstract. The paper does not say at which temperature or position it holds. The page's result is that the "
    "printed law in the printed pellet equation (isothermal, no film), with a diffusivity rising as $T^{0.5}$ to $T^{1.75}$, does not stay in such a narrow range over this bed. "
    "A diffusivity with an activation energy near 100 kJ/mol would keep the factor nearly constant (R4), but that is not gas diffusion. A printed number points the same way: "
    "the ratio 13.5 at the inlet needs η = <<e:.4f>> at 723 K, where the pellet gives <<i0:.2f>> to <<i1:.2f>> for Λ from 20 to 500 1/h, outside the printed range.",
    c=B["c7_YY_rms"], y=B["c11_min"], n0=min(B[f"pellet_{s[0]}_best_rms_NN"] for s in M.SETS), n1=B["c12_max"],
    d0=20 * LAM_TO_D, d1=500 * LAM_TO_D, r0=ERR11[0], r1=ERR11[1], e=B["eta_from_13p5"], i0=B["pellet_eta_in_min"], i1=B["pellet_eta_in_max"])
say("**Two choices turn the constant-factor part.** The page gets <<x:.2f>> % for the printed 11.9 % when the flux profile of 84,000 to 250,000 kJ/(m² h) is stretched over the longer bed, so that the total heat grows with the volume; with the flux held at its outlet value beyond the outlet it is "
    "<<h:.2f>> %, and the paper does not say how the volumes were matched. The factor 0.054 redraws the curves with a normal volume at 0 °C; at 20 °C it misses Fig. 11 by <<m:.2f>> % CH₄ and the "
    "approach temperatures by <<k:.1f>> K (rms). The paper prints \"N.T.P.\" (p. 2301) without a temperature.",
    x=B["excess_volume_pct_eta0.054"], h=B["excess_volume_pct_flux_held"], m=B["reject_VN_24.055_fig11_YY_pct"], k=B["reject_VN_24.055_rms_K"])
say("**The five measured outlets do not settle it.** Four of them left within <<a:.0f>> K of reforming equilibrium. On the fifth, one run with "
    "one CO₂ analysis, the pellet makes about three times the measured CO₂; so does the apparent law NN, which has no pellet, so this miss does not single out the pellet. With the two rate constants refitted, a law with $E_R$ imposed at six values from 30 to "
    "180 kJ/mol fits the ten outlet numbers within <<f:.2f>> % each time (rms, two temperature shapes, no effectiveness factor, $E_S/E_R$ kept at the ratio of Table 2).",
    a=np.ceil(B["c4_max"]), f=B["c16_max"])

# %% [markdown]
# ### R1. The law

# %%
T = np.linspace(700, 1200, 200)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
for a, law, f, title in ((ax[0], base.yy, "fig5", "Fig. 5: intrinsic law YY, Table 2"),
                         (ax[1], base.nn, "fig6", "Fig. 6: apparent law NN, fitted to the points")):
    for s, y, c in zip(("RF", "SF"), law.constants(T), ("C0", "C3")):
        d = base.fig(f, s)
        a.plot(d[:, 0], d[:, 1], "o", ms=3, mfc="none", color=c, label=f"{s}, digitised")
        a.plot(T, y, color=c, label=f"{s}, law")
    a.set(xlabel="temperature, K", ylabel="rate constant, kmol/(m³ bed h bar)", title=title)
    a.legend()
ax[0].set_ylim(0, 5200)
fig.tight_layout()
plt.show()
say("Table 2 with E in J/mol gives the curves of Fig. 5 (DIGITISED) within <<a:.1f>> % (RF) and <<b:.1f>> % (SF) wherever k exceeds 400; "
    "$k_R$ and $k_S$ cross at <<x:.0f>> K, and the text says the order is reversed \"at over 900 K\" (p. 2299). The fit of Fig. 6 gives "
    "$E_R$ = <<e1:.1f>> and $E_S$ = <<e2:.1f>> kJ/mol for NN, <<r1:.3f>> and <<r2:.3f>> times the intrinsic values: the \"approximately half\" of the "
    "paper. The NN curves cross at <<x2:.0f>> K (the abstract gives 1185 K).",
    a=100 * B["fig5_RF_max_rel_dev"], b=100 * B["fig5_SF_max_rel_dev"], x=B["T_cross_YY_K"], x2=B["T_cross_NN_K"],
    e1=B["ER_NN_J"] / 1e3, e2=B["ES_NN_J"] / 1e3, r1=B["ER_NN_over_YY"], r2=B["ES_NN_over_YY"])
say("The points of Fig. 5 were taken as the dark pixels nearest to the curve of Table 2 (the sidecar gives the window), so the agreement above is partly built in; a second reading without that help, from 960 to 1180 K, agrees within 3 % (sidecar).")

# %% [markdown]
# Three slips in the paper, none of which changes a number here. Eq. 13 is printed with $\delta_R=m+\beta_R$; dividing
# Eq. 11 by $P_{H_2O}$ gives $m+\beta_R-1$ (Table 2 lists $\delta_R$ itself). Eq. 5 has a sign that conflicts with Eqs. 1
# and 3 (the page's pellet is isothermal). The nomenclature calls $R_p$ a diameter, and Eq. 8 uses it as a radius.

# %% [markdown]
# ### R2. The five measured outlets (Table 1)
#
# Methane, CO₂ and S/C fix the complete outlet by stoichiometry. The corners are the 32 combinations of half a unit
# in the last printed digit of pressure, S/C, outlet temperature, CH₄ and CO₂.

# %%
rows = "\n".join(
    f"| {i} | {r[0]:g} | {r[4]:.0f} | {r[5]:.2f}, {r[6]:.2f} | " + ", ".join(f"{B[f'run{i}_{n}']:.2f}" for n in ("H2O", "H2", "CO"))
    + f" | {B[f'run{i}_approach_K']:.1f} ({B[f'run{i}_approach_corner_min']:.1f} to {B[f'run{i}_approach_corner_max']:.1f})"
    + f" | {B[f'run{i}_beta_SF']:.3f} ({B[f'run{i}_beta_SF_corner_min']:.3f} to {B[f'run{i}_beta_SF_corner_max']:.3f}) |"
    for i, r in enumerate(M.RUNS, 1))
say("| run | P, bar | T out, K | CH₄, CO₂, % (MEASURED) | H₂O, H₂, CO, % (completed) | approach to RF equilibrium, K (corners) | Q/K of the shift (corners) |\n"
    "|---|---|---|---|---|---|---|\n" + rows)
assert all(B[f"run{i}_beta_SF_corner_min"] > 1 for i in (2, 3, 4))
say("Runs 2 to 5 left between <<a:.1f>> and <<b:.1f>> K from reforming equilibrium and with the shift near equilibrium. Such an outlet says "
    "little about a rate. Run 1 is at least <<c:.1f>> K away and carries the kinetic information. In runs 2 to 4 the shift quotient is above 1 in "
    "every corner (in run 2 at least <<d:.2f>>): the gas is past the equilibrium of its printed outlet temperature. A shift during cooling or an error in the "
    "analysis are possibilities; the page does not decide.",
    a=B["c4_min"], b=B["c4_max"], c=B["c4_run1"], d=B["c5_run2_min"])
say("The feed is taken as methane and steam: Fig. 1 shows a methane cylinder and a water tank. The <<n:d>> abscissae of Fig. 3 that could be read "
    "(DIGITISED, of 25) equal Table 1 completed in this way within <<g:.2f>> % absolute.", n=len(D["fig3"]), g=B["fig3_abscissa_max_gap_pct"])

# %% [markdown]
# Xu and Froment (1989) met the same difficulty and say so. "Yet, the temperature had to be limited to these values to
# avoid measuring only equilibrium conversions" (p. 89), and "the water-gas shift is very close to equilibrium so that
# k₂ cannot be estimated significantly at such conditions" (p. 92). Numaguchi and Kikuchi do not discuss it.

# %% [markdown]
# ### R3. One constant effectiveness factor and the design curves
#
# The abstract prints one narrow range for both factors, "ηR, ηS = 0.05 - 0.065" (p. 2295). The paper does not
# say where along a bed this range holds. Here one value is used for both reactions over the whole bed.

# %%
yy, nn = base.fig("fig11", "YY"), base.fig("fig11", "NN")
z = np.linspace(0, 1, 101)
b_nn, b_yy = base.bed(base.nn, Tin=723.0), base.bed(base.yy, Tin=723.0, eta=C0.eta)
L_NN = B["pellet_equal_m0.5_best_Lam_NN"]
pel_curve = base.pellet_beds(L_NN, Tin=723.0, take=lambda b: b.ch4(z))[0]
fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.2))
ax[0].plot(yy[:, 0], yy[:, 1], "o", ms=4, mfc="none", color="C0", label="YY, digitised")
ax[0].plot(nn[:, 0], nn[:, 1], "s", ms=4, mfc="none", color="C1", label="NN, digitised")
ax[0].plot(100 * z, b_yy.ch4(z)[0], "C0-", label="Table 2 times 0.054")
ax[0].plot(100 * z, b_nn.ch4(z)[0], "C1-", label="NN, constants of Fig. 6")
ax[0].plot(100 * z, pel_curve, "k--", label=f"Table 2 in the pellet, Λ = {L_NN:.0f} 1/h")
ax[0].set(xlabel="catalyst length, %", ylabel="CH₄, wet %", title="Fig. 11: 2 bar, S/C 4.5, 5,000 1/h, 723 K")
ax[0].legend()
q = B["design_table"]  # P, S/C, SVo, T_in, drawn value, figure, computed value
for f, mk, c in ((7, "D", "C2"), (8, "o", "C0"), (9, "^", "C1"), (10, "s", "C3")):
    i = (q[:, 5] == f) & (q[:, 0] == 2.0)
    ax[1].plot(q[i, 4], q[i, 6], mk, color=c, mfc="none", label=f"Fig. {f}")
ax[1].plot([-30, 150], [-30, 150], "0.5", lw=1)
ax[1].set(xlim=(-30, 155), ylim=(-30, 170), xlabel="ΔT_ap drawn (DIGITISED), K", ylabel="ΔT_ap with η = 0.054, K",
          title="ΔT_ap at 2 bar (3,200 and 3,500 1/h off scale)")
ax[1].legend()
fig.tight_layout()
plt.show()

# %%
_main = q[(q[:, 0] == 2.0) & (q[:, 2] > 4990)]
say("**The rate ratio.** With the constants of Fig. 6 the inlet ratio NN/YY at 723 K is <<r:.3f>> if the YY rate is not reduced; the paper prints 13.5. The two agree "
    "for η = <<e:.4f>>, inside the printed range.", r=B["NN_over_YY_intrinsic_723K"], e=B["eta_from_13p5"])
say("**Fig. 11.** Table 2 times 0.054 coincides with the drawn YY curve to <<a:.3f>> % CH₄ (rms, <<n:d>> points; without the factor <<o:.2f>> %), and the NN law "
    "with the constants of Fig. 6 coincides with the drawn NN curve to <<b:.3f>> %. The best single value on the YY curve alone is <<c:.4f>>; "
    "on the approach temperatures below it is <<d:.4f>>, and 0.054 is CHOSEN, at about the larger of the two.",
    a=B["c7_YY_rms"], n=len(yy), o=B["fig11_YY_rms_eta1"], b=B["fig11_NN_rms_pct"], c=B["fig11_best_eta"], d=B["dTap_2bar_best_eta"])
say("**Figs. 7 to 10 at 2 bar, SVo from 5,000 to 8,500 1/h.** Over <<n:d>> drawn points (T_in <<t0:.0f>> to <<t1:.0f>> K, S/C <<s0:.1f>> to <<s1:.1f>>) the rms distance is <<a:.2f>> K and the largest "
    "<<b:.2f>> K, on differences from <<v0:.0f>> to <<v1:.0f>> K. Taken point by point, the drawn values need η between <<c:.4f>> and <<d:.4f>>. The factor of the shift is weakly "
    "determined by these curves (table below), so η here is that of the reforming reaction.",
    n=B["dTap_2bar_count"], a=B["dTap_2bar_rms_K"], b=B["dTap_2bar_max_K"], c=B["dTap_2bar_eta_min"], d=B["dTap_2bar_eta_max"],
    t0=_main[:, 3].min(), t1=_main[:, 3].max(), s0=_main[:, 1].min(), s1=_main[:, 1].max(), v0=_main[:, 4].min(), v1=_main[:, 4].max())
say("**The 11.9 %.** NN at a lower space velocity, with the flux profile of 84,000 to 250,000 kJ/(m² h) stretched over the longer bed, so that the total heat grows with the volume, reaches the outlet methane of YY with <<a:.2f>> % more catalyst at η = 0.054 "
    "(<<b:.2f>> % at 0.05; the printed value needs <<c:.4f>>). If the flux is held at its outlet value beyond the outlet instead, it is <<d:.2f>> %. "
    "The solid curve of Fig. 7 reads <<f:.1f>> % at 2 bar (DIGITISED), against the printed 11.9 %.",
    a=B["excess_volume_pct_eta0.054"], b=B["excess_volume_pct_eta0.05"], c=B["eta_for_11p9_pct"], d=B["excess_volume_pct_flux_held"],
    f=[v / 10 for s, x, v in D["fig7"].itertuples(index=False) if s == "excess_x10" and abs(x - 2) < 0.02][0])

# %%
SV = np.array([3200.0, 3500.0, 4000.0, 4500.0])
_o = base.bed(base.yy, sv=SV, eta=C0.eta).outlet()
f8 = q[(q[:, 0] == 7.0) & (q[:, 5] == 8) & (abs(q[:, 3] - 823) < 5), 4][0]
f8_11 = q[(q[:, 0] == 11.0) & (q[:, 5] == 8) & (abs(q[:, 3] - 823) < 5), 4][0]
g8_11 = q[(q[:, 0] == 11.0) & (q[:, 5] == 8) & (abs(q[:, 3] - 723) < 5), 4][0]
g9_11 = D["fig9"].query("series == '11 bar'").dTap_K.iloc[0]
f7 = [v for s, x, v in D["fig7"].itertuples(index=False) if s == "dTap" and abs(x - 7) < 0.02][0]
say("**Recorded misses.** One value does not redraw everything.\n\n"
    "| SVo in Fig. 10, 1/h | ΔT_ap minus drawn, K | outlet CH₄ with YY, % |\n|---|---|---|\n"
    + "\n".join(f"| {s:,.0f} | {B[f'dTap_SV{s:.0f}_minus_fig_K']:+.1f} | {v:.1e} |" for s, v in zip(SV, _o[:, 0]))
    + "\n\n| pressure in Fig. 8, bar | mean ΔT_ap minus drawn, K | mean η needed |\n|---|---|---|\n"
    + "\n".join(f"| {P} | {B[f'dTap_{P}bar_mean_gap_K']:+.1f} | {B[f'dTap_{P}bar_eta_mean']:.4f} |" for P in (4, 7, 11)))
say("At 3,200 and 3,500 1/h the computed YY outlet holds only traces of methane, and the approach temperature is then read from those traces. On Fig. 8 the mean gap grows "
    "with pressure. The figures also disagree with each other, more at higher pressure: at 7 bar, 823 K, S/C 4.5 and 5,000 1/h Fig. 7 reads <<a:.1f>> K and Fig. 8 <<b:.1f>> K "
    "(DIGITISED, reading error about 1 K), and Fig. 7 reads <<c:.1f>> K at 10 bar where Fig. 8 still reads <<d:.1f>> K at 11 bar, so no single model meets both; Figs. 8 and 9 agree within 2 K at 723 K and 11 bar "
    "(<<e:.1f>> and <<g:.1f>> K). The 4-bar curve of Fig. 9 is not scored. Of its curves at 7 to 25.5 bar only those at 11, 16 and 25.5 bar were read, at S/C 4.5 (table below).", a=f7, b=f8, c=B["fig7_drawn_10bar_K"], d=f8_11, e=g8_11, g=g9_11)
say("**Fig. 7 above 2 bar** (823 K, S/C 4.5, 5,000 1/h; DIGITISED), scored with η = 0.054 and the page's model. The extra volume is that of the flux profile of 84,000 to 250,000 kJ/(m² h) stretched over the longer bed, so that the total heat grows with the volume; the pressures of its points are those of the drawn curve "
    "of the extra volume, rounded to whole bar.\n\n"
    "| pressure, bar | ΔT_ap drawn, K | model minus drawn, K | η needed for ΔT_ap |\n|---|---|---|---|\n"
    + "\n".join(f"| {n} | {B[f'fig7_drawn_{n}bar_K']:.1f} | {B[f'fig7_gap_{n}bar_K']:+.1f} | {B[f'fig7_eta_{n}bar']:.4f} |" for n in (4, 7, 10, 15, 20, 25))
    + "\n\n| pressure, bar | extra volume drawn, % | extra volume, model, % |\n|---|---|---|\n"
    + "\n".join(f"| {n} | {B[f'fig7_drawn_excess_{n}bar_pct']:.1f} | {B[f'fig7_excess_{n}bar_pct']:.1f} |" for n in (7, 11, 15, 25)))
say("On Fig. 8 the mean gap is <<a:.1f>>, <<b:.1f>> and <<c:.1f>> K at 4, 7 and 11 bar. On Fig. 7 (823 K, S/C 4.5) the gap grows from <<d:.1f>> K at 7 bar to <<e:.1f>> K at 25 bar, where the figure reads <<f:.1f>> K, "
    "and the extra volume at 25 bar is <<g:.1f>> % against <<h:.1f>> % drawn (the flux profile of 84,000 to 250,000 kJ/(m² h) stretched over the longer bed, so that the total heat grows with the volume; DIGITISED); with the flux held at its outlet value beyond the outlet the model gives <<j:.1f>> % at 25 bar, so the miss against the drawn value stays. "
    "The factor that the approach temperature of Fig. 7 needs at 25 bar is <<i:.4f>>; its extra volume needs a larger one.",
    a=B["dTap_4bar_mean_gap_K"], b=B["dTap_7bar_mean_gap_K"], c=B["dTap_11bar_mean_gap_K"], d=B["fig7_gap_7bar_K"], e=B["fig7_gap_25bar_K"], f=B["fig7_drawn_25bar_K"],
    g=B["fig7_excess_25bar_pct"], h=B["fig7_drawn_excess_25bar_pct"], i=B["fig7_eta_25bar"], j=B["fig7_excess_25bar_held_pct"])
say("**Fig. 9 at S/C 4.5** (723 K, 5,000 1/h; the three points were read on the page image at 600 ppi, DIGITISED, reading error about 1 K):\n\n"
    "| pressure, bar | ΔT_ap drawn, K | model minus drawn, K |\n|---|---|---|\n"
    + "\n".join(f"| {P} | {v:.1f} | {B[f'fig9_gap_{n}bar_K']:+.1f} |" for P, n, v in ((11, "11", D["fig9"].query("series == '11 bar'").dTap_K.iloc[0]),
              (16, "16", D["fig9"].query("series == '16 bar'").dTap_K.iloc[0]), (25.5, "25p5", D["fig9"].query("series == '25.5 bar'").dTap_K.iloc[0]))))
say("The same factor, 0.054, lies <<a:.1f>> to <<b:.1f>> K above the curves of Fig. 9 at 11 to 25.5 bar (723 K) and misses Fig. 7 at 25 bar (823 K) by <<c:.1f>> K: the two figures are not met by one factor with the page's model, and the page names no cause.",
    a=min(B["fig9_gap_11bar_K"], B["fig9_gap_16bar_K"], B["fig9_gap_25p5bar_K"]), b=max(B["fig9_gap_11bar_K"], B["fig9_gap_16bar_K"], B["fig9_gap_25p5bar_K"]), c=B["fig7_gap_25bar_K"])

# %%
READ = [("base", quick()), ("K of page C2.1", quick(K_source="c21")), ("P(eq) at full equilibrium of the local gas", quick(full_eq=True)),
        ("V_N at 20 °C, 24.055", quick(VN=24.055)), ("steam exponent of NN 0", quick(dR_NN=0.0)),
        ("steam exponent of NN 0.8", quick(dR_NN=0.8)), ("steam exponent of NN 1", quick(dR_NN=1.0)),
        ("η_S = 0.5 η_R", quick(eta_S_ratio=0.5)), ("η_S = 3 η_R", quick(eta_S_ratio=3.0)),
        ("η_S = 1", quick(eta_S_ratio=1 / C0.eta)), ("η = 0.050", quick(eta=0.05)), ("η = 0.058", quick(eta=0.058)),
        ("η = 0.065", quick(eta=0.065))]
_t, RD = time.time(), {}
for lab, c in READ:
    k = M.Case(c, D)
    a, b = M.study_design(k, detail=False), M.study_fig11(k)
    RD[lab] = (a["dTap_2bar_rms_K"], b["fig11_YY_rms_eta0.054"], b["fig11_NN_rms_pct"])
TIMES["readings"] = time.time() - _t
say("**Steps that the paper does not print, scored at one η** (rms distances; ΔT_ap on the 2-bar points above, Fig. 11 in % CH₄; all DIGITISED):\n\n"
    "| reading | ΔT_ap, K | Fig. 11 YY | Fig. 11 NN |\n|---|---|---|---|\n" + "\n".join(f"| {n} | {a:.2f} | {b:.3f} | {c:.3f} |" for n, (a, b, c) in RD.items()))
say("The source of the equilibrium constants hardly moves the scores: the curves do not test it. The other normal volume, the other steam exponents and "
    "the other equilibrium pressures score worse on at least one of the three. An unhindered shift (η_S = 1) raises the ΔT_ap distance to <<x:.1f>> K only, so the approach temperatures say little about the shift (Fig. 11 YY does move, table above).", x=RD["η_S = 1"][0])
_T = [M.Case(replace(C0, VN=v), D).bed(base.yy, Tin=np.array([723.0, 823.0]), eta=C0.eta).at(1.0)[2] for v in (C0.VN, 24.055)]
say("The paper prints an outlet at 1173 K (p. 2299), without the inlet temperature. The bed with η = 0.054 leaves at <<a:.0f>> K (inlet 723 K) or <<b:.0f>> K (823 K), and with the normal volume at 20 °C at "
    "<<c:.0f>> or <<d:.0f>> K, so this number does not decide the normal volume.", a=_T[0][0], b=_T[0][1], c=_T[1][0], d=_T[1][1])

# %% [markdown]
# ### R4. The pellet equation, solved for an isothermal pellet without film
#
# The same bed (Fig. 11: 2 bar, S/C 4.5, 5,000 1/h, 723 K at the inlet), now with Eq. 6 solved at every position. The
# factor is read in two ways: at the bulk states of the bed with the constant factor, and along a bed that marches
# with its own pellets.

# %%
zz = np.linspace(0, 1, 101)
_t = time.time()
LS = np.array([20.0, 66.0, 500.0])
E_Z, info = M.eta_along(base, LS, z=zz, full=True)
print(f"{E_Z.size} pellets in one Newton solve: {info['nit']} iterations on 80 cells; beds and pellets on both grids (here {time.time() - _t:.1f} s)")
falls = int((np.diff(E_Z, axis=1) < 0).all(1).sum())
ED = B["family_best_ED_kJ"]
E_F = M.eta_along(base, [B["family_best_Lam"]], 0.0, ED, z=zz)[0]
fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.2))
for L, e, c in zip(LS, E_Z, ("C0", "C2", "C4")):
    ax[0].semilogy(100 * zz, e, color=c, label=f"Λ = {L:.0f} 1/h, $T^{{0.5}}$")
ax[0].semilogy(100 * zz, E_F, "k--", label=f"Λ = {B['family_best_Lam']:.0f} 1/h, $E_D$ = {ED:.0f} kJ/mol")
ax[0].axhspan(0.05, 0.065, color="C1", alpha=0.4, label="abstract: 0.05 to 0.065")
ax[0].set(xlabel="catalyst length, %", ylabel="effectiveness factor of RF", title="η along the bed of Fig. 11, marched with its pellets")
ax[0].legend(fontsize=8)
pe = (0.0, 20.0, 60.0, 100.0, 140.0)
ax[1].plot(pe, [B[f"family_ED{e:.0f}_best_rms_YY"] for e in pe], "o-", label="closest to the YY curve")
ax[1].axhline(B["c7_YY_rms"], color="C1", ls="--", label="constant η = 0.054")
ax[1].axvline(C0.ER / 1e3, color="0.5", ls=":", label="$E_R$")
ax[1].set(xlabel="activation energy of the diffusivity, kJ/mol", ylabel="rms distance, % CH₄", ylim=(0, None), title="Which diffusivity gives the YY curve?")
ax[1].legend()
fig.tight_layout()
plt.show()

# %%
say("**The factor falls along the bed.** At the bulk states of the bed with the constant factor (723 K to <<tc:.0f>> K) the pellets fall <<r0:.1f>> to <<r1:.1f>> fold from inlet to outlet, over nine values "
    "of Λ from 20 to 500 1/h with $T^{0.5}$ and $T^{1.75}$. At the inlet they give η from <<i0:.2f>> to <<i1:.2f>>; the printed ratio 13.5 needs <<e:.4f>> there.",
    tc=B["fig11_YY_T_out_eta0.054"], r0=B["c10_const_states_min"], r1=B["c10_const_states_max"], i0=B["pellet_eta_in_min"], i1=B["pellet_eta_in_max"], e=B["eta_from_13p5"])
say("**Along beds that march with their own pellets** the fall is wider, <<lo:.1f>> to <<hi:.1f>> fold (smallest <<lo:.2f>>, threshold 8): <<a:.1f>> and <<b:.1f>> for Λ = 20 and 500 1/h with $T^{0.5}$, <<c:.1f>> and <<d:.1f>> with $T^{1.75}$. "
    "Over the same nine values of Λ the ratio lies between <<s0:.1f>> and <<s1:.1f>>. The temperatures probably make the difference: these beds leave at <<t0:.0f>> to <<t1:.0f>> K, hottest for the slowest diffusion, because less reaction then takes up the "
    "same heat. At Λ = 66 1/h η goes from <<i:.3f>> through <<m:.4f>> halfway to <<o:.4f>>. On 101 positions the factor falls at every step in <<f:d>> of the 3 beds drawn. "
    "The rate constant rises with temperature along this bed much faster than these diffusivities do.",
    a=B["pellet_L20_m0.5_eta_in_over_out"], b=B["pellet_L500_m0.5_eta_in_over_out"], c=B["pellet_L20_m1.75_eta_in_over_out"],
    d=B["pellet_L500_m1.75_eta_in_over_out"], lo=B["c10_min"], hi=B["c10_max"], i=B["pellet_L66_eta_in"], m=B["pellet_L66_eta_mid"], o=B["pellet_L66_eta_out"], f=falls,
    s0=B["eta_scan"].min(), s1=B["eta_scan"].max(), t0=B["pellet_T_out_min"], t1=B["pellet_T_out_max"])
_v = [("isothermal, no film", "$T^{0.5}$", B["pellet_L20_m0.5_eta_in_over_out"], B["pellet_L500_m0.5_eta_in_over_out"]),
      ("isothermal, no film", "$T^{1.75}$", B["pellet_L20_m1.75_eta_in_over_out"], B["pellet_L500_m1.75_eta_in_over_out"]),
      ("isothermal, no film", "$T^3$", *B["fall_T3"]),
      (f"conductivity {C0.var_cond:g} W/(m K)", "$T^{0.5}$", *B["fall_cond"][:2]), (f"conductivity {C0.var_cond:g} W/(m K)", "$T^{1.75}$", *B["fall_cond"][2:]),
      (f"the same, with a heat film of {C0.var_film:g} W/(m² K)", "$T^{0.5}$", *B["fall_film"]),
      ("isothermal, diffusivity follows the bulk composition", "$T^{1.75}$", *B["fall_mix"])]
say("**Other pellets.** The paper also prints the heat balances of the film and of the pellet (Eqs. 3 and 5, p. 2297) and solves Eq. 5 together with Eq. 6. Fall of η from inlet to outlet, each bed marched with its own pellets; "
    "the heat-transfer values are CHOSEN, the paper prints none:\n\n| pellet | diffusivity | fall at Λ = 20 1/h | fall at Λ = 500 1/h |\n|---|---|---|---|\n"
    + "\n".join(f"| {n} | {p} | {a:.1f} | {b:.1f} |" for n, p, a, b in _v))
say("The smallest fall in this table is <<a:.1f>> fold, and the ends of the printed range differ by a factor <<b:.1f>>: none of these pellets keeps the factor in the printed range.",
    a=min(min(v[2:]) for v in _v), b=0.065 / 0.05)
say("**Which curve does the intrinsic law then give?** Closest approach over Λ from 20 to 200 1/h, rms in % CH₄ (Fig. 11, DIGITISED, reading error " + f"{ERR11[0]:g} to {ERR11[1]:g}" + " %):\n\n"
    "| diffusivities | to the YY curve | at Λ | to the NN curve | at Λ |\n|---|---|---|---|---|\n"
    + "\n".join(f"| {t} | {B[f'pellet_{s}_best_rms_YY']:.3f} | {B[f'pellet_{s}_best_Lam_YY']:.1f} | {B[f'pellet_{s}_best_rms_NN']:.3f} | {B[f'pellet_{s}_best_Lam_NN']:.1f} |"
                for s, t in (("equal_m0.5", "equal, $T^{0.5}$"), ("knudsen_m0.5", "Knudsen ratios, $T^{0.5}$"), ("equal_m1.75", "equal, $T^{1.75}$"))))
say("With one fitted diffusivity (Λ <<l0:.0f>> to <<l1:.0f>> 1/h) the YY law in the pellet comes close to the curve of the *apparent* law, not to its own. **What would give the YY curve?** A diffusivity with its own activation "
    "energy $E_D$: the closest is $E_D$ = <<e:.1f>> kJ/mol at Λ = <<L:.0f>> 1/h (rms <<r:.3f>> %; a direct solve there gives <<rd:.3f>> %), close to $E_R$ = 106.87 kJ/mol. "
    "The factor has equal values at both ends of the bed (Λ = 43 1/h) for $E_D$ = <<q:.1f>> kJ/mol. For comparison, a diffusivity in $T^{1.75}$ has the slope of "
    "<<s:.0f>> kJ/mol at 1000 K. Gas diffusion in pores rises as $T^{0.5}$ (Knudsen) to $T^{1.75}$ (molecular); an activation energy near 100 kJ/mol is not a property of gas diffusion.",
    l0=B["c12_Lam_min"], l1=B["c12_Lam_max"], e=ED, L=B["family_best_Lam"], r=B["family_best_rms_YY"], rd=B["family_best_rms_direct"], q=B["family_ED_equal_ends_kJ"], s=1.75 * M.R)
say("The paper says that its design with YY calculates equations (1) - (6) (p. 2299), film and pellet equations included, and does not print the diffusivity; why its curves at 2 bar and 5,000 to 8,500 1/h follow a constant factor is not known to this page. The drawn YY curve coincides with that of a constant factor; it does not coincide with that of any "
    "$T^{0.5}$ or $T^{1.75}$ diffusivity scanned here.")

# %% [markdown]
# ### R5. The over-design against the pore diffusivity

# %%
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for m, c in ((0.5, "C0"), (1.75, "C3")):
    ax.semilogx(M.OD_LAMS, B["od_curve"][m], "o-", color=c, label=f"isothermal pellet, no film, $T^{{{m:g}}}$")
ax.axhline(11.9, color="k", ls="--", lw=1, label="printed: 11.9 %")
ax.axhline(0, color="0.5", lw=1)
ax.set(xlabel="Λ (CH₄, 1000 K), 1/h", ylabel="extra catalyst volume with NN, %", title="2 bar, S/C 4.5, 5,000 1/h, 823 K")
ax.set_xticks([20, 50, 100, 200, 500], ["20", "50", "100", "200", "500"])
ax.minorticks_off()
ax.legend()
fig.tight_layout()
plt.show()
say("With Table 2 in the pellet, the extra volume that NN asks for runs from <<a:.1f>> % at Λ = 20 1/h to <<b:.1f>> % at 500 1/h ($T^{0.5}$), and from <<c:.1f>> to <<d:.1f>> % with $T^{1.75}$. It is zero at "
    "Λ = <<e:.1f>> and <<f:.1f>> 1/h, one crossing each, and equals the printed 11.9 % at <<g:.0f>> and <<h:.0f>> 1/h. In a pellet that diffuses more slowly than the crossing value, this calculation makes the "
    "reformer designed with NN too small. This does not say that the over-design of the paper is absent; it says that the printed material does not fix it. "
    "If the diffusivity is the same at 1.2 and at 2 bar, the methane of run 1 asks for a Λ that gives the paper's sign: in <<w:d>> of the <<n:d>> cases of R6 the extra volume is positive, "
    "and over all of them it runs from <<x0:+.1f>> to <<x1:+.1f>> %.", w=len(B["run1_excess"]) - B["run1_wrong_sign"], n=len(B["run1_excess"]), x0=B["run1_excess_min"], x1=B["run1_excess_max"],
    a=B["overdesign_pct_L20_m0.5"], b=B["overdesign_pct_L500_m0.5"], c=B["overdesign_pct_L20_m1.75"], d=B["overdesign_pct_L500_m1.75"],
    e=B["overdesign_zero_Lam_m0.5"], f=B["overdesign_zero_Lam_m1.75"], g=B["Lam_for_11p9_m0.5"], h=B["Lam_for_11p9_m1.75"])

# %% [markdown]
# ### The headline under other choices
#
# The page made choices that the paper does not print. Each row changes one of them and repeats the headline
# calculations ($T^{0.5}$, equal diffusivities).

# %%
ALT = [("page's choices", quick()), ("K of page C2.1", quick(K_source="c21")), ("V_N at 20 °C, 24.055", quick(VN=24.055)),
       ("Fig. 6 fitted without weights", quick(fig6_weight="none")), ("steam exponent of NN 0", quick(dR_NN=0.0)),
       ("steam exponent of NN 1", quick(dR_NN=1.0)), ("slab with the sphere's V/S", quick(nu=0, lam_factor=9.0))]
_t = time.time()
AL = {n: M.study_alternative(M.Case(c, D)) for n, c in ALT}
TIMES["other choices"] = time.time() - _t


def holds(r):
    """Smallest margin of the pellet headline: fall over 8, YY over 0.4, NN under 0.25, one change of sign."""
    return min(r["ratio"] / 8 - 1, r["yy_pellet"] / 0.4 - 1, 1 - r["nn_pellet"] / 0.25, -r["od20"] / 10, r["od500"] / 10,
               1.0 if r["roots"] == 1 else -1.0)


def alt_count(al):
    """Number of alternatives (the page's own choices left out) in which the pellet headline holds, and the margin."""
    v = [holds(r) for n, r in al.items() if n != ALT[0][0]]
    return sum(x > 0 for x in v), min(abs(x) for x in v)


B["alt_count"], B["alt_margin"] = alt_count(AL)
say("| choice | η 0.054: YY, % | NN, % | extra volume, % | fall of η, smaller of Λ = 20 and 500 1/h, $T^{0.5}$ | pellet to YY, % | pellet to NN, % | extra volume at Λ 20 and 500, % |\n|---|---|---|---|---|---|---|---|\n"
    + "\n".join(f"| {n} | {r['yy_const']:.3f} | {r['nn']:.3f} | {r['excess']:.1f} | {r['ratio']:.1f} | {r['yy_pellet']:.3f} | {r['nn_pellet']:.3f} | {r['od20']:.1f}, {r['od500']:.1f} |" for n, r in AL.items()))
say("The pellet part of the message (fall of η over 8 fold, YY curve missed by more than 0.4 %, NN curve met within 0.25 %, one change of sign) holds in <<n:d>> of <<m:d>> alternatives. "
    "The constant-factor part does not survive every choice: with the normal volume at 20 °C the drawn curves are missed for both laws, NN included, which is why 0 °C was kept. "
    "For the slab, Λ is multiplied by 9, which keeps the volume to surface ratio. "
    "R4 gives the fall of η with a film, a temperature gradient in the pellet and a composition-dependent diffusivity; the extra volume was not computed with them, and a pressure-dependent diffusivity was not run.", n=B["alt_count"], m=len(ALT) - 1)

# %% [markdown]
# ### R6. Run 1, the one kinetic outlet
#
# For each temperature shape the free number (η, or Λ) is set so that the outlet methane equals the measured 5.84 %;
# the outlet CO₂ is then a prediction. The same is done with the apparent law NN, which has no pellet, by one factor on
# both of its rates. The last columns give the Λ that the methane of run 1 asks for, and the extra catalyst volume of R5
# at that Λ.

# %%
_n = [s[0] for s in M.SETS]
_lab = {s: "Fig. 2" if s == "fig2" else "$" + s.replace("^", "^{") + "}$" for s in M.SHAPES}
say("CO₂ at the outlet of run 1, %; measured 1.10. Fig. 3 (DIGITISED, reading error 0.2 %) carries the authors' own estimate of it.\n\n"
    "| temperature shape | constant η | CO₂, constant η | factor on both rates of NN | CO₂, law NN | CO₂, authors (Fig. 3) | CO₂ with the pellet: equal $T^{0.5}$ | Knudsen $T^{0.5}$ | equal $T^{1.75}$ |\n|---|---|---|---|---|---|---|---|---|\n"
    + "\n".join(f"| {_lab[s]} | {B['run1_const'][s][0]:.4f} | {B['run1_const'][s][1]:.2f} | {B['run1_NN'][s][0]:.2f} | {B['run1_NN'][s][1]:.2f} | {B['fig3_run1_CO2_est']:.2f} | "
                + " | ".join(f"{B['run1_pellet'][s, n][1]:.2f}" for n in _n) + " |" for s in M.SHAPES))
say("| temperature shape | Λ needed, 1/h: equal $T^{0.5}$ | Knudsen $T^{0.5}$ | equal $T^{1.75}$ | extra volume at that Λ, %: equal $T^{0.5}$ | Knudsen $T^{0.5}$ | equal $T^{1.75}$ |\n|---|---|---|---|---|---|---|\n"
    + "\n".join(f"| {_lab[s]} | " + " | ".join(f"{B['run1_pellet'][s, n][0]:,.0f}" for n in _n) + " | " + " | ".join(f"{B['run1_excess'][s, n]:+.1f}" for n in _n) + " |" for s in M.SHAPES))
_slow = M.study_run1(M.Case(replace(C0, run1_kS=0.1), D), ("fig2",), M.SETS[:1], ("pellet",))["run1_CO2_all_pellet_min"]
say("On this one run, with its one CO₂ analysis of 1.10 %, a constant factor gives <<a:.2f>> to <<b:.2f>> % CO₂ and the pellet (isothermal, no film) <<c:.2f>> to <<d:.2f>> %, over seven temperature shapes and "
    "three sets of diffusivities. The apparent law NN, fitted without a pellet, gives <<n0:.2f>> to <<n1:.2f>> % at the same methane, so this miss does not single out the pellet. "
    "The authors' own estimate reads <<g:.2f>> % in Fig. 3, nearer to the constant factor than to either. In the pellet the excess goes with the shift inside the pellet: with $k_S^\\circ$ ten times smaller the pellet gives <<e:.2f>> % (shape of Fig. 2). The profile of run 1 is not printed, "
    "and the pellet here is isothermal and has no film.", n0=B["run1_CO2_NN_min"], n1=B["run1_CO2_NN_max"], g=B["fig3_run1_CO2_est"], a=B["run1_CO2_all_const_min"], b=B["run1_CO2_all_const_max"], c=B["run1_CO2_all_pellet_min"], d=B["run1_CO2_all_pellet_max"], e=_slow)

_far = [s for s in M.SHAPES if all(B["run1_pellet"][s, n][0] > 500 for n in _n)]
say("**The diffusivity that run 1 asks for.** Λ runs from <<l0:.0f>> to <<l1:,.0f>> 1/h, for <<f:d>> of the <<m:d>> shapes beyond the scanned 500 1/h, and always above the <<k0:.0f>> to <<k1:.0f>> 1/h at which the pellet gives the NN curve of Fig. 11. "
    "The two diffusivities do not agree. Part of the spread is the apparent law's: it needs a factor of <<n0:.2f>> to <<n1:.2f>> on its rates for run 1, depending on the temperature profile, which is not printed; for the measured methane the smallest Λ of the pellet is <<l0:.1f>> 1/h, and the page has no cause for that difference. With the diffusivity of run 1 (1.2 bar) also at 2 bar, the extra volume runs from <<x0:+.1f>> to <<x1:+.1f>> %, "
    "with the paper's sign in <<p:d>> of <<n:d>> cases.", l0=B["run1_Lam_min"], l1=B["run1_Lam_max"], f=len(_far), m=len(M.SHAPES), k0=B["c12_Lam_min"], k1=B["c12_Lam_max"],
    x0=B["run1_excess_min"], x1=B["run1_excess_max"], n0=B["run1_NN_eta_min"], n1=B["run1_NN_eta_max"], n=len(B["run1_excess"]), p=len(B["run1_excess"]) - B["run1_wrong_sign"])

# %% [markdown]
# ### R7. What Table 1 can decide
#
# $E_R$ is imposed. **Refitted at each energy:** the two rate constants at 1000 K, by least squares on the ten outlet
# numbers. **Held:** $E_S/E_R$ at the ratio of Table 2, $\delta_R$ = 0.596, and no effectiveness factor (the fit is of an
# apparent law). Two temperature shapes: Fig. 2 for all runs, and linear.

# %%
say("| rms, % | " + " | ".join(f"$E_R$ = {e:g}" for e in M.ENERGIES) + " | Table 2 × 0.054 | Table 2 × 0.065 |\n|" + "---|" * 9 + "\n"
    + "\n".join(f"| {t} | " + " | ".join(f"{B[f'table1_fit_rms_{s}_ER{e:g}']:.3f}" for e in M.ENERGIES)
                + f" | {B[f'table1_rms_const_eta0.054_{s}']:.3f} | {B[f'table1_rms_const_eta0.065_{s}']:.3f} |" for s, t in (("fig2", "shape of Fig. 2"), ("z^1", "linear"))))
_f2 = [B[f"table1_fit_rms_fig2_ER{e:g}"] for e in M.ENERGIES]
_syn = M.study_ident(M.Case(replace(C0, data_SV=10.0), D), (30.0, 180.0), ("fig2",))
say("Every imposed energy fits within <<a:.3f>> % (smallest <<b:.3f>> %), for this form of law, this refit and these two shapes. With the shape of Fig. 2 the rms <<up:s>>, from <<g0:.3f>> to <<g1:.3f>> %, and is <<g2:.3f>> % at 200 kJ/mol, beyond the scanned range. "
    "All of these are below the <<s:.2f>> % rms between the authors' own estimates and the measured values in Fig. 3 (DIGITISED, <<n:d>> circles), and the shape is not known, so the page reads no preference from them. The distance to "
    "equilibrium matters here, not only the number of runs: synthetic outlets of the same five runs at ten times the space velocity (Table 2 times 0.054, shape of Fig. 2) are missed by <<c:.2f>> % at 30 kJ/mol "
    "and <<d:.2f>> % at 180 kJ/mol. The constant factor 0.054 fits Table 1 with the shape of Fig. 2 (<<e:.2f>> %) and poorly with a linear profile (<<f:.2f>> %).",
    up="rises with the imposed energy at every step" if (np.diff(_f2) > 0).all() else "does not rise at every step", g0=_f2[0], g1=_f2[-1], g2=B["table1_fit_rms_fig2_ER200"],
    s=B["fig3_scatter_rms"], n=len(D["fig3"]), a=B["c16_max"], b=B["c16_min"], c=_syn["table1_fit_rms_fig2_ER30"], d=_syn["table1_fit_rms_fig2_ER180"], e=B["table1_rms_const_eta0.054_fig2"], f=B["table1_rms_const_eta0.054_z^1"])

# %% [markdown]
# ### R8. Against Xu and Froment (1989)
#
# The two laws are compared through what an experiment would show: the apparent activation energy of methane
# consumption (from T ± 5 K) and the order in hydrogen, at the 24 steam-reforming conditions of Xu and Froment's
# Table 1 (p. 89). One scale factor makes the rates equal at 823 K, 10 bar, H₂O/CH₄ 3 and H₂/CH₄ 1.25, because the bed
# density is not printed; the activities are not compared. The diffusivities in the pellet are equal and do not
# depend on temperature.

# %%
say("| | Λ, 1/h | E, this law | E, Xu and Froment | mean gap over 24 conditions | largest gap | H₂ order, this law | H₂ order, Xu and Froment |\n|---|---|---|---|---|---|---|---|\n"
    + "\n".join(f"| {t} | {L} | {B[f'xf_E_NK_{n}']:.1f} | {B[f'xf_E_XF_{n}']:.1f} | {B[f'xf_mean_E_gap_{n}']:.1f} | {B[f'xf_max_E_gap_{n}']:.1f} | {B[f'xf_H2order_NK_{n}']:.2f} | {B[f'xf_H2order_XF_{n}']:.2f} |"
                for n, t, L in (("intrinsic", "no diffusion", "-"), ("L100", "pellet", "100"), ("L25", "pellet", "25"))))
say("Energies in kJ/mol; the single columns are at the central condition. Without diffusion the two laws differ by <<a:.0f>> kJ/mol on average, and in a hydrogen order of <<h:.1f>> against zero. In a pellet (η = <<e1:.3f>> and <<e2:.3f>> for this law at the central condition) "
    "the mean gap is about <<b:.0f>> kJ/mol. This law's energy rises in the pellet, to <<e3:.0f>> kJ/mol at Λ = 100 1/h, where the paper finds \"approximately half\" for its apparent law; without the reverse term of reforming it is "
    "<<e4:.0f>> kJ/mol there. In such pellets the activation energy hardly separates the two laws, while their orders in hydrogen still differ. This is a comparison of two laws, without a referee: Xu and Froment measured steam reforming with "
    "crushed catalyst at 773 to 848 K, and this law was fitted up to 1160 K. Their rate becomes infinite without hydrogen in the gas; this one does not.",
    a=B["xf_mean_E_gap_intrinsic"], h=B["xf_H2order_XF_intrinsic"], b=max(B["xf_mean_E_gap_L100"], B["xf_mean_E_gap_L25"]), e1=B["xf_eta_L100"], e2=B["xf_eta_L25"], e3=B["xf_E_NK_L100"], e4=B["xf_E_NK_L100_no_reverse"])
say("Xu and Froment require $E>\\Delta H$ (Eq. 8, p. 94) and note that most authors found less than 170 kJ/mol; they do not name Numaguchi and Kikuchi there. Here $E_R$ is 106.87 and $\\Delta H_{RF}$ is <<h:.1f>> kJ/mol at 1000 K. "
    "An energy that lumps adsorption terms need not meet that criterion, so the page draws no verdict from it.", h=B["dH_RF_1000K_kJ"])

# %% [markdown]
# ## Validation
#
# None of these checks uses the figures. Two definitions of the order of convergence are printed: from three
# successive grids (`checks.observed_orders`), and from the error against an independent solution, Chebyshev
# collocation. The window 1.9 to 2.1 was set for the first; the page applies it to both.

# %%
print("test point: 1000 K, 2 bar, S/C 4.5, x 0.30, y 0.12, Lam 66 1/h")
print("cells   eta_RF        eta_SF        relative error against collocation")
for n, v in B["values"].items():
    print(f"{n:5d}   {v[0]:.8f}    {v[1]:.8f}    {B['err'][n][0]:.2e}  {B['err'][n][1]:.2e}")
print("order from three grids (40 to 320):", np.round(B["self_orders"], 3).tolist())
print("order against collocation (40-80, 80-160, 160-320):", np.round(B["exact_orders"], 3).tolist())
_flux = M.flux_identity(base)
B["flux_identity"] = _flux
say("**Pellet.** The orders lie between <<a:.3f>> and <<b:.3f>> (three grids) and between <<c:.3f>> and <<d:.3f>> (against collocation). The limit extrapolated from 80 and 160 cells agrees with collocation to below $10^{-5}$ "
    "(here <<g:.1e>>), and for a first-order reaction with the closed form of the sphere to below $10^{-5}$ (here <<f:.1e>>).",
    a=B["c18_order_min"], b=B["c18_order_max"], c=B["c18_exact_min"], d=B["c18_exact_max"], g=B["c18_rich_gap"], f=B["c18_first_gap"])
say("**Bed with nested pellets.** Outlet methane with pymrm pellets (40 and 80 cells, extrapolated) minus that with collocation pellets: "
    + ", ".join(f"{g:+.1e} % at Λ = {L:.0f}" for g, L in zip(B["c19_gaps"], LS)) + " 1/h (window 2e-3 %).")
say("**Integrator.** `Radau` and `LSODA` agree on the outlet methane to below $10^{-5}$ % for a constant factor (here <<a:.1e>>) and for three beds with pellets (here <<b:.1e>>).",
    a=B["radau_const_gap"], b=B["radau_gap"])
say("**Identity.** The volume average of the source and the surface flux of Eq. 8, read with `compute_boundary_values`, are equal by construction of a finite-volume scheme: below $10^{-10}$ relative (here <<a:.1e>>). It tests the coding, not the model.", a=_flux)
_w = max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol))
say("**The table of check values.** <<n:d>> of <<m:d>> rows are reproduced, each within its tolerance (largest deviation over tolerance below 1; here <<w:.2f>>). The rows with pellets are independent of the page: collocation against finite "
    "volumes. The rows of beds with a constant factor use the same integrator (`LSODA`) and the same equations; they guard the transcription only, and `Radau` above is the second method for them.", n=len(CHECK), m=len(_tab), w=_w)

# %% [markdown]
# ### Claims and break table
#
# The numbers of the message and the main numbers of the results are registered with their checks; the tables print
# further values that the check table above covers. Each row of the break table changes one input, or takes a competing
# reading or another CHOSEN value (marked "sensitivity"), and shows which claims then fail.

# %%
CH = "chosen"
V = lambda r=1e-3: ("value", dict(rtol=r))  # noqa: E731
lt = lambda x, note, basis=CH: ("bound", dict(max=x, basis=basis, note=note))  # noqa: E731
gt = lambda x, note, basis=CH: ("bound", dict(min=x, basis=basis, note=note))  # noqa: E731
win = lambda a, b, note, basis=CH: ("bound", dict(min=a, max=b, basis=basis, note=note))  # noqa: E731
SPEC = {
    "fig5_RF_max_rel_dev": lt(0.08, "C1: Table 2 against DIGITISED Fig. 5, k > 400"),
    "fig5_SF_max_rel_dev": lt(0.08, "C1: the same for the shift"),
    "ER_NN_over_YY": win(0.45, 0.55, "C2: 'approximately half', DIGITISED Fig. 6"),
    "ES_NN_over_YY": win(0.45, 0.55, "C2: the same for the shift"),
    "fig3_abscissa_max_gap_pct": lt(1.0, "C3: DIGITISED Fig. 3 against Table 1 completed, % absolute"),
    "c4_min": gt(10.0, "C4: approach to RF equilibrium, runs 2 to 5, lowest corner, K"),
    "c4_max": lt(25.0, "C4: the same, highest corner, K"),
    "c4_run1": gt(280.0, "C4: run 1, lowest corner, K"),
    "c5_min": gt(0.85, "C5: Q/K of the shift, runs 2 to 5, lowest corner"),
    "c5_max": lt(1.25, "C5: the same, highest corner"),
    "c5_run1": lt(0.1, "C5: run 1, highest corner"),
    "c5_run2_min": gt(1.0, "run 2 past shift equilibrium in every corner"),
    "eta_from_13p5": win(0.05, 0.065, "C6: the range of the abstract; DIGITISED Fig. 6"),
    "c7_YY_rms": lt(0.2, "C7: constant eta 0.054 on DIGITISED Fig. 11, % CH4"),
    "fig11_NN_rms_pct": lt(0.2, "C7: NN on DIGITISED Fig. 11, % CH4"),
    "fig11_best_eta": V(),
    "dTap_2bar_rms_K": lt(2.5, "C8: DIGITISED Figs. 7 to 10, 2 bar, SVo >= 5,000, K"),
    "dTap_2bar_max_K": lt(5.0, "C8: the same, largest, K"),
    "dTap_2bar_eta_min": gt(0.050, "C8: eta needed per point, lowest"),
    "dTap_2bar_eta_max": lt(0.058, "C8: eta needed per point, highest"),
    "excess_volume_pct_eta0.054": win(10.9, 12.9, "C9: printed 11.9 %, within 1.0"),
    "eta_for_11p9_pct": V(),
    "c10_min": gt(8.0, "C10: eta at the inlet over eta at the outlet, smallest of Lam 20, 500 and T^0.5, T^1.75"),
    "c10_max": V(),
    "c11_min": gt(0.4, "C11: pellet to the YY curve, best Lam, smallest of three sets, % CH4; reading error 0.06 to 0.1"),
    "c12_max": lt(0.25, "C12: pellet to the NN curve, best Lam, largest of three sets, % CH4; reading error 0.06 to 0.1"),
    "family_best_ED_kJ": win(80.0, 115.0, "C13: E_D whose pellet gives the YY curve, kJ/mol; E_R is 106.87"),
    "family_best_rms_YY": V(1e-3), "family_ED_equal_ends_kJ": V(),
    "c14_at20": lt(0.0, "C14: extra volume at Lam 20, both T powers, %"),
    "c14_at500": gt(15.0, "C14: extra volume at Lam 500, both T powers, %"),
    "c14_roots": ("exact", dict(note="C14: changes of sign for Lam from 20 to 500 1/h, each T power")),
    "run1_CO2_all_pellet_min": gt(2.2, "C15: one run, one CO2 analysis (1.10 %); 7 shapes, 3 sets"),
    "run1_CO2_all_const_max": lt(1.4, "C15: the same with a constant eta, 7 shapes"),
    "c16_max": V(),
    "run1_wrong_sign": ("exact", dict(note="cases, of 21, in which the Lam of run 1 gives no extra volume (Lam taken equal at 1.2 and 2 bar)")),
    "xf_mean_E_gap_intrinsic": gt(40.0, "C17: kJ/mol, 24 conditions"),
    "c17_in_pellet": lt(8.0, "C17: mean and central gap at Lam 100 and 25, largest, kJ/mol"),
    "c18_order_min": win(1.9, 2.1, "C18: three grids, 40 to 320 cells", "theory"),
    "c18_order_max": win(1.9, 2.1, "C18: the same, largest", "theory"),
    "c18_exact_min": win(1.9, 2.1, "C18: against collocation", "theory"),
    "c18_exact_max": win(1.9, 2.1, "C18: the same, largest", "theory"),
    "c18_finest_diff": gt(1e-9, "round-off companion: smallest difference of eta on 160 and 320 cells; newton tol 1e-11", "tolerance"),
    "c18_rich_gap": lt(1e-5, "C18: Richardson limit against collocation, relative", "tolerance"),
    "c18_first_gap": lt(1e-5, "Richardson limit against the closed form of the first-order sphere", "tolerance"),
    "c19_gap": lt(2e-3, "C19: outlet CH4, FV pellets against collocation pellets, Lam 20, 66, 500, %"),
    "radau_const_gap": lt(1e-5, "Radau against LSODA, constant eta, % CH4", "tolerance"),
    "radau_gap": lt(1e-5, "Radau against LSODA, three beds with pellets, % CH4", "tolerance"),
    "alt_count": ("exact", dict(margin=B["alt_margin"], min_margin=0.05, note="alternatives, of 6, in which the pellet headline holds")),
}
for n in (7, 25):
    SPEC[f"fig7_gap_{n}bar_K"] = V(2e-3)
SPEC["scale_x10_rms_pct"] = lt(0.05, "K4: design bed (Lam 66, T^0.5), rate constants of both reactions 10 times larger, Lam refitted, rms % CH4; reading error of Fig. 11 0.06 to 0.1")
SPEC["scale_E140_rms_pct"] = gt(0.15, "K4: the same with E_R 140 kJ/mol and k_R at 1000 K kept, rms % CH4")
SPEC["scale_x01_rms_pct"] = gt(0.2, "K4: the same with rate constants of both reactions 10 times smaller (more than the 0.26 % of the wrong E_R), Lam refitted, rms % CH4")
for n in ("nnfit_excess_min", "nnfit_excess_max", "fig7_eta_25bar", "fig7_excess_25bar_pct", "fig7_excess_25bar_held_pct", "fig7_drawn_25bar_K", "fig7_drawn_excess_25bar_pct", "fig9_gap_11bar_K", "fig9_gap_16bar_K",
          "fig9_gap_25p5bar_K", "run1_NN_eta_min", "run1_NN_eta_max"):
    SPEC[n] = V(2e-3)
for s in ("SV3200_minus_fig_K", "SV3500_minus_fig_K", "SV4000_minus_fig_K", "SV4500_minus_fig_K", "4bar_mean_gap_K", "7bar_mean_gap_K",
          "11bar_mean_gap_K", "4bar_eta_mean", "7bar_eta_mean", "11bar_eta_mean"):
    SPEC["dTap_" + s] = V(2e-3)
for s in M.SETS:
    SPEC[f"pellet_{s[0]}_best_rms_NN"] = V(1e-3)
    SPEC[f"pellet_{s[0]}_best_rms_YY"] = V(1e-3)
for n in ("pellet_equal_m0.5_best_Lam_NN", "pellet_L66_eta_in", "pellet_L66_eta_mid", "pellet_L66_eta_out", "overdesign_pct_L20_m0.5", "overdesign_pct_L500_m0.5",
          "overdesign_pct_L20_m1.75", "overdesign_pct_L500_m1.75", "overdesign_zero_Lam_m0.5", "overdesign_zero_Lam_m1.75", "Lam_for_11p9_m0.5",
          "Lam_for_11p9_m1.75", "run1_CO2_all_pellet_max", "run1_CO2_all_const_min", "c16_min", "table1_rms_const_eta0.054_fig2",
          "table1_rms_const_eta0.054_z^1", "xf_E_NK_L100", "xf_E_XF_L100", "xf_mean_E_gap_L100", "xf_E_XF_intrinsic", "xf_H2order_XF_intrinsic",
          "c10_const_states_min", "c10_const_states_max", "pellet_eta_in_min", "pellet_eta_in_max", "pellet_T_out_max", "fig11_YY_T_out_eta0.054",
          "c12_Lam_min", "c12_Lam_max", "fall_cond_min", "fall_cond_max", "fall_film_min", "fall_film_max", "fall_mix_min", "fall_mix_max", "fall_T3_min", "fall_T3_max",
          "run1_Lam_min", "run1_Lam_max", "run1_excess_min", "run1_excess_max", "run1_eta_min", "run1_eta_max", "run1_CO2_NN_min", "run1_CO2_NN_max",
          "fig3_run1_CO2_est", "fig3_scatter_rms", "table1_fit_rms_fig2_ER30", "table1_fit_rms_fig2_ER200", "xf_E_NK_L100_no_reverse",
          "excess_volume_pct_flux_held", "reject_VN_24.055_rms_K", "reject_VN_24.055_fig11_YY_pct"):
    SPEC[n] = V()
REFIT = ("c16_max", "table1_fit_rms_fig2_ER30", "table1_fit_rms_fig2_ER200")  # four decimals: the optimiser's tolerance reaches the fifth
for name, (kind, opt) in SPEC.items():
    x = round(float(B[name]), 4) if name in REFIT else B[name]
    getattr(claims, kind)(name, int(x) if kind == "exact" else float(x), **opt)
claims.bound("flux_identity", B["flux_identity"], max=1e-10, basis="identity", structural=True,
             note="volume average of the source against the face flux; equal by construction, no input moves it")

# %%
half = quick(ER=C0.ER / 2, kR0=C0.kR0 * float(np.exp(-C0.ER / 2 / (M.R * 1000))))
one = ("fig2",)
ROWS = [  # (label, configuration, studies with their arguments)
    ("E_R 108,670 (digits of 106,870 exchanged)", quick(ER=108670.0), [("law", {})]),
    ("E_S 45,531 (digits of 54,531 exchanged)", quick(ES=45531.0), [("law", {})]),
    ("the two curves of Fig. 6 exchanged", quick(swap_fig6=True), [("law", {})]),
    ("H2/CH4 of 0.2 in the feed of Table 1", quick(feed_H2=0.2), [("outlets", {})]),
    ("Table 1 read as dry %", quick(table1="dry"), [("outlets", {})]),
    ("CH4 and CO2 columns of Table 1 exchanged", quick(table1="swapped"), [("outlets", {})]),
    ("outlet temperatures of Table 1 lower by 60 K", quick(T_shift=-60.0), [("outlets", {})]),
    ("steam exponent of NN 0", quick(dR_NN=0.0), [("law", {}), ("fig11", {})]),
    ("no effectiveness factor on Fig. 11", quick(fig11_eta_one=True), [("fig11", {})]),
    ("V_N 24.055 (20 C)", quick(VN=24.055), [("fig11", {}), ("design", {}), ("fig7", {}), ("excess", {}), ("ident", dict(energies=(106.87,)))]),
    ("heat flux 3 % low", quick(q_in=0.97 * C0.q_in, q_out=0.97 * C0.q_out), [("design", {}), ("eta", {}), ("fig7", {})]),
    ("values of Fig. 7 read 10 % high", quick(fig7_scale=1.1), [("fig7", {})]),
    ("test law of the intrinsic-law check with E_R 140 kJ/mol", quick(), [("scale", dict(ER_test=140e3, tag="x10_"))]),
    ("test law of the intrinsic-law check with Table 2's E_R", quick(), [("scale", dict(ER_test=C0.ER, tag="E140_"))]),
    ("test law of the intrinsic-law check with rate constants 10 times larger, not smaller", quick(), [("scale", dict(factor=10.0, tag="x01_"))]),
    ("design curves with the pellet, Lam 66", quick(design_pellet=66.0), [("design", dict(detail=False))]),
    ("flux held at its outlet value beyond the outlet", quick(excess_reading="held"), [("excess", {})]),
    ("diffusivity with E_D = 100 kJ/mol", quick(pellet_ED=100.0), [("eta", {}), ("sets", {}), ("L66", {}), ("reference", {}), ("variants", dict(parts=("T3",)))]),
    ("pellet conductivity 0.03 instead of 0.3 W/(m K) (sensitivity)", quick(var_cond=0.03), [("variants", dict(parts=("cond",)))]),
    ("heat film 200 instead of 500 W/(m2 K) (sensitivity)", quick(var_film=200.0), [("variants", dict(parts=("film",)))]),
    ("Wilke's rule without the diffusion volumes", quick(mix_D="mass"), [("variants", dict(parts=("mix",)))]),
    ("E_R halved in the pellet, k_R(1000 K) kept", half, [("family", dict(EDs=(80.0, 110.0, 140.0, 170.0, 200.0), detail=False))]),
    ("k_R0 ten times larger in the pellet", quick(kR0=10 * C0.kR0), [("overdesign", dict(powers=(0.5,)))]),
    ("k_R0 ten times smaller in the pellet", quick(kR0=0.1 * C0.kR0), [("overdesign", dict(powers=(0.5,)))]),
    ("k_R0 10 % larger in the pellet", quick(kR0=1.1 * C0.kR0), [("overdesign", {})]),
    ("k_S0 ten times smaller, run 1 with the pellet", quick(run1_kS=0.1), [("run1", dict(shapes=one, sets=M.SETS[:1], parts=("pellet",)))]),
    ("k_S0 five times larger, run 1 with constant eta", quick(run1_kS=5.0), [("run1", dict(shapes=one, parts=("const",)))]),
    ("k_S0 ten times smaller, run 1 with NN", quick(run1_kS=0.1), [("run1", dict(parts=("nn",)))]),
    ("SVo of run 1 4,530 (digits of 5,430 exchanged)", quick(run1_SV=4530 / 5430),
     [("run1", dict(shapes=("z^0.25", "z^2.5"), sets=(M.SETS[0], M.SETS[2]), parts=("const", "pellet")))]),
    ("estimates of Fig. 3 read 10 % high", quick(fig3_scale=1.1), [("fig3", {})]),
    ("synthetic outlets at ten times the space velocity", quick(data_SV=10.0), [("ident", dict(energies=(30.0, 180.0, 200.0), shapes=one))]),
    ("Xu and Froment: pellets with Lam 29,000 instead of 100", quick(xf_lams=(29000.0, 25.0)), [("xf", {}), ("reverse", {})]),
    ("Xu and Froment: 'intrinsic' taken in a pellet, Lam 100", quick(xf_intrinsic=100.0), [("xf", {})]),
    ("one-sided surface gradient", quick(surface="onesided"), [("order", {})]),
    ("slab operator (nu = 0) for the sphere", quick(nu=0), [("order", {})]),
    ("beds with 20 cells, no extrapolation", replace(C0, n_bed=20, richardson=False), [("routes", dict(parts=("cells",)))]),
    ("rate or Lam 1 % high in the Radau route only", replace(C0, radau_route=1.01), [("routes", dict(parts=("radau",))), ("radau", {})]),
]
R_ALT = "E_D = 100 kJ/mol in the alternative 'K of page C2.1'"
R_FLUX = "heat flux 3 % low, in the two readings that turn the result"
R_NEWTON = "round-off companion read on two equal grids"
claims.define_rows([r[0] for r in ROWS] + [R_ALT, R_FLUX, R_NEWTON])
_t, BREAK = time.time(), []


def record(row, name, v):
    BREAK.append((row, name, v, claims.breaks(row, name, v)))


for row, cfg, studies in ROWS:
    k = M.Case(cfg, D)
    for name, kw in studies:
        for n, v in getattr(S if hasattr(S, f"study_{name}") else M, f"study_{name}")(k, **kw).items():
            if n in SPEC:
                record(row, n, v)
_al = dict(AL)
_al["K of page C2.1"] = M.study_alternative(M.Case(quick(K_source="c21", pellet_ED=100.0), D))
record(R_ALT, "alt_count", alt_count(_al)[0])
_low = dict(q_in=0.97 * C0.q_in, q_out=0.97 * C0.q_out)
_k = M.Case(quick(VN=24.055, **_low), D)
record(R_FLUX, "reject_VN_24.055_rms_K", M.study_design(_k, detail=False)["dTap_2bar_rms_K"])
record(R_FLUX, "reject_VN_24.055_fig11_YY_pct", M.study_fig11(_k)["c7_YY_rms"])
record(R_FLUX, "excess_volume_pct_flux_held", M.study_excess(M.Case(quick(excess_reading="held", **_low), D))["excess_volume_pct_eta0.054"])
record(R_NEWTON, "c18_finest_diff", float(np.abs(M.point_eta(base, 320) - B["values"][320]).max()))
TIMES["break table"] = time.time() - _t

# %%
print(f"{'injected defect or competing reading':<63} {'failed':>6}  examples (claim: value with the defect)")
for r_ in dict.fromkeys(b[0] for b in BREAK):
    hit = [(n, v) for q_, n, v, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<63} {len(hit):6d}  " + "; ".join(f"{n}: {v:.4g}" for n, v in hit[:3]))
_caught = {n for _, n, _, c_ in BREAK if c_}
print(f"\n{len(ROWS) + 3} rows; {len(_caught)} of {len(claims.metrics)} claims fail in at least one row; not moved: "
      f"{', '.join(sorted(set(claims.metrics) - _caught)) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{a} {b:.1f}" for a, b in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** How the authors computed their curves beyond what p. 2299 says (equations (1) - (6) with YY), or that they made an error: the drawn
# curves at 2 bar, for 5,000 to 8,500 1/h, coincide with a constant factor, and that is all the figures can show. That Table 2 is wrong as an apparent
# law, or that the true factor is 0.054. That any diffusivity here is the paper's. That the over-design is absent.
# That Xu and Froment's law is the referee. Anything about the shift factor from Figs. 7 to 10. That Table 1 favours
# a low activation energy. That the pellet result for run 1 holds with a film or a temperature gradient in the pellet.
# Why run 1 and Fig. 11 ask for different diffusivities.

# %% [markdown]
# ## What pymrm adds
#
# The pellet. `construct_grad` and `construct_div` give the graded sphere, `NumJac` the coupling of the two fields, and
# `newton` solves hundreds of pellets in one system, which makes a bed with nested pellets cheap enough to scan the
# diffusivity. `checks.observed_orders`, `checks.find_roots` and `checks.check_jacobian` serve the validation and the
# crossings. The results with a constant factor, the refits of Table 1 and the march along the bed are `scipy`. The
# comparison itself, the paper's law in the paper's pellet equation against the paper's curves, is not in the paper.

# %% [markdown]
# ## Reuse

# %%
say("- **Table 2 times 0.054, without a pellet model (`march(..., eta=0.054)`): only to redraw the paper's design with YY.** That is a 0.06 m tube with the printed heat flux, 2 bar, <<v0:,.0f>> to <<v1:,.0f>> 1/h, "
    "S/C <<s0:.1f>> to <<s1:.1f>> and <<t0:.0f>> to <<t1:.0f>> K at the inlet. The factor rests on the paper's simulation; no measurement tests it. Run 1, at 1.2 bar, needs <<a:.3f>> to <<b:.3f>>, "
    "depending on its unprinted temperature profile. Above 2 bar one value fails: Fig. 8 needs <<e0:.3f>> to <<e1:.3f>> at 4 to 11 bar, the approach temperature of Fig. 7 needs <<f0:.3f>> at 7 bar and <<f1:.3f>> at 25 bar.",
    v0=round(_main[:, 2].min(), -2), v1=round(_main[:, 2].max(), -2), s0=_main[:, 1].min(), s1=_main[:, 1].max(), t0=_main[:, 3].min(), t1=_main[:, 3].max(), a=B["run1_eta_min"], b=B["run1_eta_max"],
    e0=B["dTap_4bar_eta_mean"], e1=B["dTap_11bar_eta_mean"], f0=B["fig7_eta_7bar"], f1=B["fig7_eta_25bar"])

# %% [markdown]
# - **Do not put Table 2 in a pellet model** and expect the paper's design. For a pellet model use a law measured on
#   crushed catalyst, such as `C2.1`, within its own range.
# - **Another law or pellet:** a law is an object whose `at(T, extra=False)` returns a function `rate(p)`; that function gives
#   the CH₄ consumed and the CO₂ formed for pressures `p` with the five species on the last axis (with `extra=True` the
#   constants get a trailing axis for the radial cells, see `XuFromentLaw`). `FVPellet(n, m).solve(p, T, Lam, g, law)` solves m pellets on n radial cells:
#   `p` (bar) has shape (m, 5) in the order CH₄, H₂O, H₂, CO, CO₂, `T` and the values `Lam = diffusivity(L, 0.5)(T)` have shape (m,), and `g`, the diffusivities relative to CH₄,
#   has shape (m, 5), `np.ones((m, 5))` for equal ones. `march(C0, thermo, law, Lam=diffusivity(L, 0.5), pel=FVPellet(n, 1))` marches one bed with it and takes the function, not its values.
#   Give the law no attribute `k` unless it is a tuple: `march` reads `law.k` to count the beds.

# %%
say("- **To test the activation energy of a law fitted on pellets,** put it back in the pellet with a physical temperature dependence of the diffusivity, refit the diffusivity, and compare with a measured profile along the bed, not only with the outlet. "
    "The effect is small: in the design bed (Λ 66 1/h) an activation energy of 140 kJ/mol leaves <<b:.2f>> % CH₄ (rms), less than the <<s:.2f>> % between the paper's own estimates and its measurements (Fig. 3, DIGITISED), "
    "so the profile must be measured much better than that. A misfit does not single out the energy: rate constants ten times larger are taken up by the diffusivity (<<a:.2f>> %), but constants ten times smaller leave <<c:.2f>> %. "
    "For the size of the constants the diffusivity must be known from elsewhere.", a=B["scale_x10_rms_pct"], b=B["scale_E140_rms_pct"], c=B["scale_x01_rms_pct"], s=B["fig3_scatter_rms"])

# %% [markdown]
# - **Related pages:** `C2.1` (the rival law and its data), `D3.1` (that law in a pellet and an industrial tube), `C2.5` (a printed
#   law against the authors' own simulations), `B1.1` (the effectiveness factor), `D3.8` (thermochemistry).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

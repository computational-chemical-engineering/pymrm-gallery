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
# title: "Hydrotreater trickle bed (Korsten & Hoffmann, 1996)"
# description: "In the three-phase model of a pilot hydrotreater, taking away the resistance to H2S transfer from oil to gas lowers the outlet sulfur sevenfold; taking away either hydrogen film lowers it by 2 % at most."
# categories: [sec:D, sec:G, struct:S7, struct:S2, struct:S10, tier:T1, data:tier4]
# date: 2026-12-17
# ---
#
# # Hydrotreater trickle bed (Korsten & Hoffmann): in the pilot-reactor model, slow escape of H2S from the oil costs more conversion than any other film
#
# **Catalog IDs:** `D3.9`, `G1.9` · **Structures:** `S7`, `S2`, `S10` · **Tier:** T1
#
# In a trickle-bed hydrotreater the H2S made on the catalyst slows the reaction as long as it is dissolved
# in the oil; Korsten and Hoffmann (1996) model this for vacuum gas oil in a pilot reactor and call the mass
# transfer of H2S very important (p. 1352), and this page puts a number on it. **In their model at 370 C,
# 10 MPa, WHSV 0.85 1/h and 1135 Nl H2/kg, with the temperature in their H2S solubility correlation read in
# C (the paper prints no unit), taking away only the resistance to H2S transfer from oil to gas lowers the
# outlet sulfur from 548.4 to 77.2 ppm, while taking away either hydrogen film lowers it by 1.9 % at most.**
# The ranking of the films holds under either reading of that unit; incomplete wetting, which the authors
# give as the reason for the poor conversion of pilot reactors, is part of the rate constant and is not one
# of the films compared. Against Fig. 8 (p. 1357) the page's solution of the model with the printed constants
# and the page's choice of bed length and catalyst loading is 11 %, 1 % and 52 % above the three measured
# outlet sulfur values and 10 to 32 % above the authors' own curve; the cause is not known.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.02.5"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "D3.9-korsten-hoffmann-hds-trickle-bed"  # equals the page directory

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
# Imports. pymrm: construct_convflux_upwind, construct_div, NumJac and newton (the finite-volume
# model, all cells at once), compute_boundary_values (the outlet), find_roots (the c4L maximum, the
# L2 closed form). scipy: solve_ivp, the second route. numpy: the audit on the printed strings.
import contextlib
import io
import math
import re
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M
import studies as S
from studies import Cfg

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


# %% [markdown]
# ## Background
#
# In a trickle-bed hydrotreater the oil flows down over the catalyst as a film while hydrogen flows
# with it as gas. The sulfur compounds react at the catalyst surface with dissolved hydrogen; the H2S
# produced transfers from the catalyst surface into the oil and can then transfer to the gas.
# Adsorption at the catalyst surface slows the reaction. The pilot bed in Table 2 runs at a liquid mass
# velocity well below the industrial comparison ("about 70" times lower, p. 1356, recomputed in R6),
# and its film coefficients are lower.
#
# Korsten and Hoffmann (AIChE J. 42 (1996) 1350-1360) write a steady three-phase plug-flow model of
# their pilot reactor and fit the stoichiometric coefficient of H2S, the reaction orders, the H2S
# adsorption constant and the rate constant to figure data. In the abstract (p. 1350): "The sulfur
# content of the product oil was found to depend strongly on the gas/oil flow ratio within the
# reactor. This is due to the inhibiting effect of hydrogen sulfide on the chemical reaction rates
# described by Langmuir-Hinshelwood kinetics." On p. 1352: "Figures 4a and 4b show that the mass
# transfer and the distribution of hydrogen sulfide in the different phases are very important in
# modeling hydrotreating reactions." On mass transfer they apply Satterfield's criterion to hydrogen
# (p. 1356): industrially "we come to the same conclusion as Satterfield et al. (1969) that mass
# transfer does not play an important role", while "In pilot plants the left and the right sides of
# Satterfield's criterion (Eq. 38) are of the same order of magnitude. Consequently, the assumption
# that mass transfer in pilot plant reactors could be neglected is very doubtful."
#
# For the poor conversion of pilot reactors the abstract gives another reason than a film: it "can be explained by incomplete
# catalyst wetting produced by low liquid velocities". In the model that is the wetting factor of eq 41
# on the rate constant; R3 compares it with the five films.
#
# The paper shows its measured sulfur contents as figure symbols (Figs 2, 3, 6 to 9, 11 and 12; Fig. 4a
# has symbols at the inlet and outlet that it does not explain). The page reads the three measured points
# of Fig. 8 (p. 1357), which has the conditions of the standard run, and compares the model with them in
# R5; it reads no other measurement. It also tests the printed numbers and the model's consequences.

# %% [markdown]
# ## The published model
#
# Journal pages; the PDF page is the journal page minus 1349. Species 1 is the lumped organic sulfur
# compound, 2 hydrogen, 4 hydrogen sulfide. Co-current plug flow of gas and liquid (eqs 7-11,
# pp. 1353-1354), algebraic surface balances (eqs 13-15, p. 1354):
#
# $$\frac{u_G}{RT}\frac{dp_j}{dz} = -k_j^La_L\left(\frac{p_j}{H_j}-c_j^L\right),\qquad
# u_L\frac{dc_j^L}{dz} = k_j^La_L\left(\frac{p_j}{H_j}-c_j^L\right)+\nu_j r\quad (j = 2, 4),\qquad
# u_L\frac{dc_1^L}{dz} = \nu_1 r,$$
#
# $$k_i^Sa_S\,(c_i^L-c_i^S) = -\nu_i r\quad (i = 1, 2, 4),\qquad
# r = \rho_b\zeta\,k_{app}\frac{(c_1^S)^{m_1}(c_2^S)^{m_2}}{(1+K_4c_4^S)^2}\quad\text{(eq 39, p. 1356, converted to a bed-volume rate)},$$
#
# with the wetting-corrected rate constant $1/k_{app} - 1/k_{in} = A/G_L^B$ (eq 41, p. 1358), Henry
# coefficients $H_i = v_N/(\lambda_i\rho_L)$ (eq 27) from the solubilities of eqs 28 (H2, T in C)
# and 29 (H2S, $\lambda_4 = \exp(3.3670 - 0.008470\,T)$, unit of T not printed), the density of
# eqs 24-26 (Standing and Katz as the paper prints it), the feed sulfur $c_1^L = \rho_L w_1/M_1$
# (eq 23) and inlet conditions p2 = p20, p4 = 0, c4L = 0 (eqs 18-22). The paper gives eq 30
# (gas-liquid, Goto and Smith), eq 36 (liquid-solid, van Krevelen and Krekels), eq 37
# ($a_S = 6(1-\epsilon)/d_P$), eq 33 (diffusivity, Tyn and Calus) with eqs 34-35, and eqs 31-32 for
# viscosity (Glaso), with a separately cited pressure correction. The originals were not consulted;
# the page uses the forms the paper prints. Under Satterfield's criterion (eq 38, p. 1356), mass
# transfer cannot be neglected if $10\,d_P(-\nu_i r)/(3c_i^L) > k_i^S$, where $r$ in this criterion is
# on a catalyst-volume basis.
#
# | symbol | code (`model.py`) | meaning |
# |---|---|---|
# | $p_2, p_4$ | fields 0, 1 | gas partial pressures, MPa |
# | $c_1^L, c_2^L, c_4^L$ | fields 2-4 | liquid concentrations (unknowns in mol/m3) |
# | $c_1^S, c_2^S, c_4^S$ | fields 5-7 | surface concentrations (algebraic rows) |
# | $\rho_b\zeta$ | `q["rbz"]` | catalyst mass per bed volume, g/cm3 |
# | $k_j^La_L$, $k_i^Sa_S$ | `q["kLa2"]`... | Table 2, pilot column |
# | $T_j = (u_G/RT)p_j + u_Lc_j^L$ | field 0 or 1 when `"gl2"`/`"gl4"` is removed | the total carried at gas-liquid equilibrium |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed and used:** Table 1 (density at 15.6 and 50 C, molar mass 420, mean average boiling point
# 451 C, 2.00 wt % S; p. 1352), Table 2 (p. 1356), the Fig. 4 legend ($u_L$ = 7.522e-3 cm/s,
# $u_G$ = 0.1606 cm/s; p. 1353), the correlation constants of eqs 24-37, $\nu_1 = -1$, $\nu_2 = -15$,
# $\nu_4 = 9$, $m_1 = 1$, $m_2 = 0.45$, $K_4$ = 70,000 cm3/mol (p. 1357), $k_{in}$ = 0.67, A = 0.21,
# B = 1.40 (p. 1358), the pellet diameter 1.72 mm and the 66.5 cm catalyst section (p. 1351). Set
# points (10 MPa, 370 C, 0.85 1/h) are taken as exact.
#
# **CHOSEN by the page** (not printed; not credited to the source):
#
# - R = 8.314 J/(mol K) and $v_N$ = 22.414 L/mol (0 C, 101.325 kPa, the "Nl" of the solubilities);
# - $\rho_{20}$ of eq 28 by linear interpolation between the printed 15.6 and 50 C densities;
# - **$\lambda_4$ with T in C** (eq 29 prints no unit; eq 28 in the same paragraph uses C). With the
#   other printed constants kept, only this reading comes near Fig. 8 in the fall of outlet sulfur with
#   the gas/oil ratio and near Fig. 4a in the outlet liquid H2S (R3, R5); the K reading is disclosed in R3;
# - the 15.6 C density as the specific gravity of eqs 31 and 35;
# - feed saturated with pure hydrogen at 10 MPa (oil vapour neglected);
# - $\rho_b\zeta = G_L/(\text{WHSV}\,L)$ (no catalyst bulk density is printed; with $G_L=\rho_L u_L$, the
#   catalyst mass divided by the volumetric liquid feed rate is $\rho_L/\text{WHSV}$);
# - $u_G$ of pure H2 as an ideal gas for the gas/oil sweep of R5; $M_S$ = 32.06 g/mol;
# - the rounding-corner rule (each input selected for a given check at plus or minus half a unit of its last digit);
# - every threshold of the claims (printed with its margin where the claim is made), the
#   removal-by-limit definition of a resistance's effect, the elasticity
#   $\ln(S(2\nu)/S(\nu/2))/\ln 4$, the axial grid (stretching $\beta_{map}$ = 4, N = 200 to 1600) and
#   the post-processing rules (maximum from a cubic spline through the cell values).

# %% [markdown]
# ## The data
#
# Table 1, Table 2 and the Fig. 4 legend as strings exactly as printed, read from the page images. The
# three measured sulfur points and the authors' curve of Fig. 8 (p. 1357) are digitised from the page
# image at 600 ppi into a second file (its sidecar gives the method and the reading error); no other
# figure is digitised. Table 2 holds the authors' computed coefficients, not measurements. A third
# file holds independent check values: the plan's equations computed by a script that is not the page
# (numpy and scipy, no pymrm).

# %%
TAB = load_data("korsten-1996-printed-tables.csv", page=PAGE, dtype=str)
print(cite_data(load_meta("korsten-1996-printed-tables.csv", page=PAGE)))
PR = M.printed_strings(TAB)
FIG8 = load_data("korsten-1996-fig8-sulfur.csv", page=PAGE)
print(cite_data(load_meta("korsten-1996-fig8-sulfur.csv", page=PAGE)))
FIG8_M = FIG8[FIG8.series == "measured"]
FIG8_PPM = {float(p_): float(v_) for p_, v_ in zip(FIG8_M.phi_Nl_per_kg, FIG8_M.sulfur_ppm)}  # Nl/kg -> ppm
FIG8_ERR = float(FIG8_M.read_error_ppm.max())
FIG8_C = FIG8[FIG8.series == "authors_curve"]      # the authors' curve: u_G (cm/s) and outlet sulfur (ppm)
FIG8_CURVE = (FIG8_C.u_G_cm_s.values, FIG8_C.sulfur_ppm.values)
FEED_PPM = 20000.0                                 # sulfur in the feed, legend of Fig. 8
print(TAB[TAB.table != "T1"][["table", "quantity", "column", "printed", "units", "page"]].to_string(index=False))

# %% [markdown]
# ## PyMRM implementation
#
# One cell layout `(N, 8)` (S7): two gas fields, three liquid fields and three surface fields per
# axial cell. The five transported fields are first-order upwind finite volumes
# (`construct_convflux_upwind` with a velocity per field: $u_G/RT$ for the gas, $u_L$ for the liquid,
# zero for the surface fields; `construct_div` with `nu=0`, plug flow in z). The inlet is a Dirichlet
# condition (`b c = d`, the inlet values) and the outlet `{"outflow": True}`; outlet values come from
# `compute_boundary_values` under the same conditions. The three surface balances are algebraic rows
# in every cell (S10), and all rows form one monolithic `newton` system with a `NumJac` Jacobian
# (stencil: the last axis in full, since the source is pointwise). Concentrations are unknowns in
# mol/m3 (c1L between about 1e-2 and 36, c2L near 600) so that NumJac's absolute step of 1e-6 is a
# small secant. Co-current plug flow with every condition at z = 0 is an initial-value problem in z
# (S2): the system is block lower bidiagonal and its LU costs little.
#
# Removing a film resistance is an exact limit, not a large coefficient: an infinite $k_j^La_L$
# replaces the gas field by the total $T_j$ with $dT_j/dz = \nu_j r$ and makes $c_j^L = T_j/(\beta H_j +
# u_L)$ an algebraic row ($\beta = u_G/RT$); an infinite $k_i^Sa_S$ sets $c_i^S = c_i^L$. The same code
# solves these DAE variants. The second route integrates the same equations with scipy's `solve_ivp`
# (Radau, and LSODA for the check table; rtol 1e-11, atol 1e-22 in mol/cm3) with the surface balance
# solved as one bracketed scalar root in r at every right-hand-side call. The routes use the same
# parameter set and rate expression with different numerical solvers.
#
# Before any result the page's functions reproduce all rows of the independent check table.

# %%
_t = time.time()
CV = S.check_rows(PR)
with contextlib.redirect_stdout(io.StringIO()):     # its summary line prints a round-off digit
    _dev = assert_check_values(CV, page=PAGE)
TIMES["check values"] = time.time() - _t
print(f"{len(_dev)} check values met, each within its own rtol "
      f"(here worst relative deviation {max(abs(v) for v in _dev.values()):.1e})")

# %%
_t = time.time()
BASE = {}
R1 = S.r1_audit(PR)
TIMES["R1"] = time.time() - _t
_t = time.time()
R2 = S.r2_base(PR)
TIMES["R2"] = time.time() - _t
_t = time.time()
R3 = S.r3_resistances(PR, cfg=Cfg(variant_radau=True), base=R2["r2_S_out"])
R4 = S.r4_stoichiometry(PR, base=R2["r2_S_out"])
R5 = S.r5_gas_oil(PR, Cfg(variant_radau=True), fig8=FIG8_PPM, curve=FIG8_CURVE)
R7 = S.r7_bed(PR)
LIM = S.limits(PR)
TIMES["R3-R5, limits"] = time.time() - _t
for d_ in (R1, R2, R3, R4, R5, R7, LIM):
    BASE.update({k: v for k, v in d_.items() if not k.startswith("_")})
_fv1600 = R2["_fvs"][-1]
print(f"pymrm ladder N = {', '.join(str(n) for n in S.LADDER)} (here {R2['_t_ladder']:.1f} s; "
      f"newton iterations at N = 1600: {_fv1600.nit})")

# %% [markdown]
# ## Results
#
# ### R1: Table 2 against the printed correlations
#
# Each printed transfer coefficient is inverted for the property it carries, using rounding corners
# for the inputs selected for that inversion. Exponents: the ratio of the industrial to the pilot coefficient fixes the industrial $G_L$
# (eq 30: exponent 0.4; eq 36: 0.5). Species: ratios within a column depend only on the diffusivities
# ($D^{1/2}$ for eq 30, $D^{2/3}$ for eq 36), and $a_S = k_2^Sa_S/k_2^S$ in both columns. Viscosity:
# each of the ten transfer coefficients gives an interval of $\mu_L$.

# %%
A = R1["_audit"]
rows = [("G_L,ind from 5 coefficient pairs (common interval)", f"[{A['A_GLi_common_lo']:.6f}, {A['A_GLi_common_hi']:.6f}]",
         "0.4", f"gap {A['A_GLi_common_gap_negative_means_overlap']:+.6f} (<= 0: shared)")]
for nm in ("kLa2_over_kLa4_p", "kSa2_over_kSa1_p", "kSa4_over_kSa1_p", "kLa2_over_kLa4_i", "kSa2_over_kSa1_i",
           "kSa4_over_kSa1_i", "aS_p_vs_aS_i"):
    rows.append((f"species: {nm}", f"{A[f'A_sp_{nm}_predicted']:.5f}", f"{A[f'A_sp_{nm}_printed']:.5f}",
                 f"overlap margin {A[f'A_sp_{nm}_overlap_margin']:+.5f}"))
rows += [("mu_L shared by the 10 coefficients, mPa s", f"[{A['A_mu_common_noD1_lo_mPas']:.6f}, {A['A_mu_common_noD1_hi_mPas']:.6f}]",
          "-", f"gap {A['A_mu_common_noD1_gap_negative_means_overlap']:+.6f}"),
         ("mu_L Glaso without pressure correction, mPa s", f"{A['A_mu_glaso_lowpressure_mPas']:.6f}", "-",
          f"shared interval / Glaso {A['A_mu_common_noD1_lo_over_glaso']:.4f}-{A['A_mu_common_noD1_hi_over_glaso']:.4f}"),
         ("mu_L from D1 by eqs 33-35 (M8, reported)", f"{A['A_mu_D1_tyn_calus_mPas']:.5f}", "-",
          f"upper corner {-A['A_mu_D1_hi_minus_common_noD1_lo']:.5f} below the shared interval"),
         ("a_S pilot, 1/cm; epsilon by eq 37", f"{A['A_aS_pilot_per_cm']:.3f}; {A['A_eps_implied_eq37_pilot']:.4f}", "-", "not printed"),
         ("rho_L eqs 24-26 vs G_L/u_L, g/cm3", f"{A['A_rhoL_eq24_26_gcc']:.6f}", f"{A['A_rhoL_from_GL_over_uL_gcc']:.6f}",
          f"corner overlap {R1['k4_rho_overlap']:+.2e}"),
         ("c2* = lambda2 rho_L p/v_N vs c2L behind eq 38, mol/cm3", f"{A['A_c2star_10MPa_mol_per_cm3']:.5e}",
          f"{A['A_c2L_from_eq38_lhs_mol_per_cm3']:.5e}", f"inside margin {R1['k5_inside_margin']:.2e}"),
         ("eq 38 left side / k2S (pilot, industrial)", f"{A['A_eq38_lhs_over_k2S_pilot']:.4f}, {A['A_eq38_lhs_over_k2S_industrial']:.4f}",
          "-", "> 1 means mass transfer matters")]
print(pd.DataFrame(rows, columns=["quantity", "recomputed", "printed", "verdict basis"]).to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(7.5, 4.2))
iv = A["_mu_intervals"]
names = list(iv)
for i, k in enumerate(names):
    lo, hi, nom = iv[k]
    ax.plot([lo, hi], [i, i], lw=5, color="tab:grey" if k == "D1_tyn_calus" else "tab:blue")
    ax.plot(nom, i, "k|", ms=10)
ax.axvspan(A["A_mu_common_noD1_lo_mPas"], A["A_mu_common_noD1_hi_mPas"], color="tab:blue", alpha=0.15,
           label="shared by the 10 transfer coefficients")
ax.axvline(A["A_mu_glaso_lowpressure_mPas"], color="tab:red", ls="--", label="Glaso, no pressure correction")
ax.set_yticks(range(len(names)), [n.replace("_tyn_calus", " (eq 33, M8)") for n in names])
ax.set_xlabel("liquid viscosity implied, mPa s (rounding-corner intervals)")
ax.legend(loc="lower right", fontsize=8)
ax.set_title("Table 2 inverted for the liquid viscosity")
plt.tight_layout()
plt.show()

# %%
say("The five pilot/industrial pairs share the industrial $G_L$ interval [<<lo:.4f>>, <<hi:.4f>>] "
    "g/(cm2 s) (printed 0.4, gap <<gap:+.6f>>, which must be at most 0). The species-ratio checks against "
    "powers of the printed diffusivities and the packing-area comparison give <<n:d>> of <<nt:d>> overlaps "
    "(smallest margin <<sm:.5f>>). The ten transfer coefficients share a viscosity interval of <<mlo:.4f>> "
    "to <<mhi:.4f>> mPa s (gap <<mgap:+.4f>>), <<plo:.0f>> to <<phi:.0f>> % above Glaso's value without the "
    "pressure correction the paper names. The pilot packing area is <<aS:.2f>> 1/cm (epsilon = <<eps:.3f>> "
    "by eq 37, both inferred). The density of eqs 24-26 and $G_L/u_L$ of the Fig. 4 legend overlap at "
    "their corners (margin <<rov:.2e>> g/cm3), and the eq 38 entry implies a dissolved hydrogen "
    "concentration whose corner interval contains the concentration calculated from eqs 27-28 at 10 MPa "
    "(margin <<c2m:.2e>> mol/cm3). The diffusivity $D_1$ with eqs 33-35 gives <<mud1:.5f>> mPa s, "
    "<<d1:.5f>> below the shared interval at its upper corner. The discrepancy leaves the cause "
    "unresolved (M8). The Reid et al. (1987) critical volumes cited for H2 and H2S were not consulted. "
    "R2-R5 take the transfer coefficients directly from Table 2. Satterfield's ratio, left side over "
    "$k_2^S$, is <<s1:.3f>> (pilot) and <<s2:.4f>> (industrial), so the inequality of eq 38 is false in "
    "<<nf:d>> of 2 columns. The paper describes the pilot terms as being of the same order of magnitude "
    "and doubts that pilot liquid-solid transfer can be neglected.",
    lo=A["A_GLi_common_lo"], hi=A["A_GLi_common_hi"], gap=R1["k1_GLi_gap"], n=R1["k2_sp_count"],
    nt=A["A_sp_count_total"], sm=R1["k2_sp_margin_min"], mlo=R1["k3_mu_lo"], mhi=R1["k3_mu_hi"],
    mgap=R1["k3_mu_gap"], plo=100 * (R1["k3_lo_over_glaso"] - 1), phi=100 * (R1["k3_hi_over_glaso"] - 1),
    aS=R1["k3_aS_pilot"], eps=R1["k3_eps"], rov=R1["k4_rho_overlap"], c2m=R1["k5_inside_margin"],
    mud1=R1["m8_mu_D1"], d1=R1["m8_D1_hi_below_lo"], s1=R1["r3_eq38_pilot"], s2=R1["r3_eq38_industrial"],
    nf=2 - sum(v > 1 for v in (R1["r3_eq38_pilot"], R1["r3_eq38_industrial"])))

# %% [markdown]
# ### R2: the model at the standard run
#
# 370 C, 10 MPa, WHSV 0.85 1/h, the Table 2 pilot coefficients and the Fig. 4 legend's velocities.
# Quoted model numbers are Richardson-extrapolated on the ladder N = 200, 400, 800, 1600.

# %%
fv = _fv1600
Y, z = fv.cells(), fv.z_c
q0 = fv.q
fig, axs = plt.subplots(2, 2, figsize=(10, 6.8))
a_ = axs[0, 0]
a_.plot(z, Y[:, 2] * 1e5, label="$c_1^L$")
a_.plot(z, Y[:, 5] * 1e5, "--", label="$c_1^S$")
a_.set_ylabel("sulfur compound, 1e-5 mol/cm3")
a_.legend()
a_ = axs[0, 1]
a_.plot(z, Y[:, 4] * 1e6, label="$c_4^L$")
a_.plot(z, Y[:, 7] * 1e6, "--", label="$c_4^S$")
a_.plot(z, Y[:, 1] / q0["H4"] * 1e6, ":", label="$c_4^* = p_4/H_4$")
a2 = a_.twinx()
a2.plot(z, Y[:, 1], color="tab:red", lw=1, label="$p_4$")
a2.set_ylabel("$p_4$, MPa", color="tab:red")
a_.set_ylabel("H2S, 1e-6 mol/cm3")
a_.legend(loc="center right")
a_ = axs[1, 0]
a_.plot(z, Y[:, 3] * 1e4, label="$c_2^L$")
a_.plot(z, Y[:, 6] * 1e4, "--", label="$c_2^S$")
a_.plot(z, Y[:, 0] / q0["H2"] * 1e4, ":", label="$c_2^* = p_2/H_2$")
a_.set_ylabel("hydrogen, 1e-4 mol/cm3")
a_.set_xlabel("z, cm")
a_.legend()
a_ = axs[1, 1]
a_.semilogx(z, Y[:, 4] / (Y[:, 1] / q0["H4"]), label="$c_4^L/c_4^*$")
a_.semilogx(z, Y[:, 3] / (Y[:, 0] / q0["H2"]), label="$c_2^L/c_2^*$")
a_.set_yscale("log")
a_.set_xlabel("z, cm (log)")
a_.set_ylabel("liquid over gas-liquid equilibrium")
a_.legend()
fig.suptitle("Standard run, pymrm finite volumes, N = 1600 (cell values)")
plt.tight_layout()
plt.show()

# %%
say("The outlet sulfur is <<S:.2f>> ppm (Richardson on the pymrm ladder; Radau <<Sr:.4f>> ppm) and the "
    "outlet H2S partial pressure <<p4:.5f>> MPa. The liquid holds <<m:.3f>> times the H2S in equilibrium "
    "with the gas at mid-bed and <<o:.3f>> times at the outlet. Its H2S "
    "maximum, c4L = <<c4:.4e>> mol/cm3, sits at z = <<zm:.3f>> cm, where the liquid holds <<sm:.1f>> times "
    "its gas equilibrium. The computed ratio rises toward the inlet, where the gas holds almost no H2S. "
    "Hydrogen is close to saturation at mid-bed (c2L/c2* = <<h2:.4f>>). At the inlet the "
    "surface sulfur is <<c1s:.4f>> of the liquid value and H2S adsorption already divides the rate by "
    "<<inh:.3f>>. Read by eye, the outlet liquid H2S in Fig. 4a (p. 1353) is close to the C reading "
    "(<<c4o:.2f>> mol/m3 here) and several times the K reading (<<c4k:.2f>> mol/m3, R3). The plotted gas "
    "H2S and liquid H2S maximum look compatible with both readings. The computed maximum is broad, with "
    "c4L at 5 cm equal to <<f5:.3f>> of its maximum. The figure's curves end beyond the printed <<L0:.1f>> cm catalyst section (by eye at "
    "<<L1:.1f>> cm on its axis; R3 gives the model at that length). The page does not digitise Fig. 4 and "
    "makes no claim on its curves; it claims the model values that it compares with them by eye.",
    S=R2["r2_S_out"], Sr=R2["r2_S_radau"], p4=R2["r2_p4_out"], m=R2["r2_sat4_mid"], o=R2["r2_sat4_out"],
    c4=R2["r2_c4max"], zm=R2["r2_c4max_z"], sm=R2["r2_c4max_over_eq"], h2=R2["r2_sat2_mid"],
    c1s=R2["r2_inlet_c1S_over_c1L"], inh=R2["r2_inlet_inhibition"], c4o=R2["r2_c4L_out_mol_m3"],
    c4k=R3["kread_c4L_out_mol_m3"], f5=R2["r2_c4L5_over_max"], L0=M.L_BED, L1=S.L_FIG4)

# %% [markdown]
# ### R3: which resistance matters
#
# Each of the five film resistances is removed as an exact limit (the coefficient taken to infinity,
# every other resistance and parameter kept: Table 2 pilot column, $K_4$, the $\nu$'s, $k_{app}$ and
# $\rho_b\zeta$ as above), then all five together, and the H2S inhibition alone ($K_4$ = 0). The
# effect of a resistance is $\ln(S/S_{base})$. This holds for the paper's model class at the printed
# numbers of the standard run, nothing wider.

# %%
lab = {"gl2": "H2 gas-liquid", "gl4": "H2S gas-liquid", "ls1": "sulfur liquid-solid", "ls2": "H2 liquid-solid",
       "ls4": "H2S liquid-solid"}
logs = R3["_logs"]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
keys = list(lab) + ["all", "K4zero"]
vals = [logs[k] for k in lab] + [math.log(R3["r3_S_all"] / R3["_S_short"]), math.log(R3["r3_S_K4zero"] / R3["_S_short"])]
axs[0].barh(range(len(keys)), vals, color=["tab:blue"] * 5 + ["tab:grey", "tab:orange"])
axs[0].set_yticks(range(len(keys)), [lab.get(k, {"all": "all five removed", "K4zero": "K4 = 0"}[k] if k not in lab else lab[k]) for k in keys])
axs[0].set_xlabel("ln(S / S_base)")
axs[0].set_title("Removing one resistance (exact limit)")
for kk, fac in (("printed", 1.0), ("kLa4 x 10", 10.0)):
    f_ = R2["_fvs"][-1] if fac == 1.0 else M.s_fv(dict(q0, kLa4=q0["kLa4"] * fac), 1600)
    yy = f_.cells()
    axs[1].semilogy(f_.z_c, yy[:, 4] / (yy[:, 1] / q0["H4"]), label=f"$k_4^La_L$ {kk}")
axs[1].axhline(1.0, color="k", lw=0.8)
axs[1].set_xlabel("z, cm")
axs[1].set_ylabel("$c_4^L / c_4^*$")
axs[1].legend()
axs[1].set_title("H2S in the liquid over gas-liquid equilibrium (N = 1600)")
plt.tight_layout()
plt.show()

# %%
pd.DataFrame({"S, ppm": [R3[f"r3_S_{k}"] for k in lab] + [R3["r3_S_all"], R3["r3_S_K4zero"]],
              "S/S_base": [R3[f"r3_ratio_{k}"] for k in lab] + [R3["r3_S_all"] / R3["_S_short"], R3["r3_S_K4zero"] / R3["_S_short"]]},
             index=[lab[k] + " removed" for k in lab] + ["all five removed", "K4 = 0"]).round(5)

# %%
say("**Of the five film resistances, removing the H2S oil-to-gas resistance changes the outlet most, by far.** Removing the H2S gas-liquid resistance lowers "
    "the outlet sulfur <<f:.2f>>-fold, from <<S0:.1f>> to <<S4:.2f>> ppm (S/S_base = <<r4:.4f>>; the "
    "verdict needs at most 0.25), <<sh:.0f>> % of the log effect of removing all five resistances "
    "(<<Sall:.2f>> ppm); its log effect is <<nx:.2f>> times the next largest (liquid-solid H2S; the verdict "
    "needs at least 5). Removing the hydrogen films changes the outlet by "
    "<<g2:.2f>> % (gas-liquid, |ln| = <<lg2:.4f>> against at most 0.05) and <<l2:.2f>> % (liquid-solid, "
    "|ln| = <<ll2:.4f>> against at most 0.01). Eq 38 tests the latter film. Without H2S inhibition ($K_4$ = 0) the outlet would be <<k0:.3f>> ppm "
    "and removing the H2S gas-liquid resistance is <<si:.3f>> of that inhibition's log effect. With the "
    "catalyst loading of 160 g over the 3 cm tube (<<rb:.4f>> g/cm3 instead of the CHOSEN <<rg:.4f>>) the "
    "outlet is <<Sb:.1f>> ppm and the same removal lowers it <<fb:.2f>>-fold. Using the Fig. 4a "
    "curve endpoint as a sensitivity case (<<L1:.1f>> cm by eye, versus the printed <<L0:.1f>> cm catalyst "
    "section), the outlet is <<SL:.0f>> ppm and the removal <<fL:.2f>>-fold at the CHOSEN $\\rho_b\\zeta$, or "
    "<<SL2:.0f>> ppm and <<fL2:.2f>>-fold at $\\rho_b\\zeta = G_L/(\\text{WHSV}\\,L)$ for that length "
    "(second route).",
    f=1 / R3["r3_ratio_gl4"], S0=R3["_S_short"], S4=R3["r3_S_gl4"], r4=R3["k9_ratio_gl4"],
    sh=100 * R3["k9_share_of_five"], Sall=R3["r3_S_all"], nx=R3["k9_log_gl4_over_next"],
    g2=100 * (1 - R3["r3_ratio_gl2"]), lg2=R3["k10_log_gl2"], l2=100 * (1 - R3["r3_ratio_ls2"]),
    ll2=R3["k10_log_ls2"], k0=R3["r3_S_K4zero"], si=R3["k9_share_of_inhibition"], rb=R1["r6_rbz_160g"],
    rg=R1["r6_rbz_GL"], Sb=R7["chosen_rbz160_S_out"], fb=R7["chosen_rbz160_gl4_factor"], L1=S.L_FIG4, L0=M.L_BED,
    SL=R7["chosen_L682_S_out"], fL=R7["chosen_L682_gl4_factor"], SL2=R7["chosen_L682rb_S_out"],
    fL2=R7["chosen_L682rb_gl4_factor"])
_klargest = R3["kread_log_gl4_over_next"] > 1
say("**The unit of T in eq 29 (CHOSEN: C).** With T in K the H2S solubility falls from <<l4c:.4f>> to "
    "<<l4k:.5f>> Nl/(kg MPa), and the second route gives an outlet of <<Sk:.2f>> ppm instead of <<S:.2f>>; "
    "the liquid then holds <<smk:.0f>> times its gas equilibrium at its H2S maximum (z = <<zk:.2f>> cm; "
    "<<sok:.3f>> at the outlet), and removing the H2S gas-liquid resistance lowers the outlet <<fk:.1f>>-fold. Under the K "
    "reading that resistance <<still>> the largest of the five (log effect <<nk:.2f>> times the next). With the "
    "paper's other printed constants the K reading does not follow its figures: Fig. 8 (p. 1357) shows the "
    "measured outlet sulfur falling <<fm:.1f>>-fold from 665 to 2305 Nl/kg and the authors' curve <<fa:.1f>>-fold, the C "
    "reading gives <<fc:.1f>>-fold and the K reading <<fkk:.1f>>-fold at the same gas velocities (R5), and at the liquid outlet Fig. 4a's H2S curve is close to the C "
    "reading (R2) and several times the K reading. The gas/oil damping verdict of R5 holds under the C reading only.",
    l4c=M.lambda_h2s(), l4k=M.lambda_h2s(unit="K"), Sk=R3["kread_S_out"], S=R2["r2_S_radau"],
    smk=R3["kread_sat_max"], zk=R3["kread_sat_max_z"], sok=R3["kread_sat_out"], fk=R3["kread_gl4_factor"],
    still="is still" if _klargest else "is no longer", nk=R3["kread_log_gl4_over_next"],
    fm=FIG8_PPM[665.0] / FIG8_PPM[2305.0], fa=FIG8_C.sulfur_ppm.iloc[0] / FIG8_C.sulfur_ppm.iloc[-1],
    fc=R5["fig8_fall_printed"], fkk=R5["fig8_fall_kread"])

# %%
say("**The wetting factor against the films.** The abstract explains the poor conversion of pilot reactors by incomplete "
    "catalyst wetting. Here that is the factor <<fw:.3f>> on the rate constant (eq 41 at the pilot liquid flow). A factor of "
    "<<fe:.3f>> would lower the outlet sulfur as much as removing the H2S gas-liquid resistance does, so the ranking in "
    "this section is among films only.",
    fw=R1["r6_fw_0p85"], fe=R7["k3_fw_equal_gl4"])

# %% [markdown]
# ### R4: stoichiometry
#
# Eq 23 counts one "mole" of the lumped sulfur compound per 420 g of sulfur, equivalent to 420/32.06 mol
# of sulfur atoms.
# The H2S balances are linear in $(p_4, c_4^L, c_4^S)$ with source $\nu_4 r$ and zero inlet, and H2S
# enters the rate only as $K_4c_4^S$: with zero inlet H2S and all other parameters fixed, the sulfur profiles depend on $\nu_4$ and
# $K_4$ through their product. The transformation $(\nu_4, K_4) \to (\lambda\nu_4, K_4/\lambda)$ multiplies
# the H2S state variables $(p_4, c_4^L, c_4^S)$ by $\lambda$. That is an identity of the model
# equations, checked here at the outlet for sulfur and gas-phase H2S partial pressure at N = 400.

# %%
say("The fitted $\\nu_4$ = 9 against the sulfur balance <<nb:.3f>>: it releases <<pc:.1f>> % of the "
    "removed sulfur as H2S (an identity of arithmetic; the verdict threshold 0.80). The symmetry holds to "
    "|S ratio - 1| = <<sd:.1e>> and |p4 ratio/(<<nb:.3f>>/9) - 1| = <<pd:.1e>> (bound 1e-8). With "
    "$\\nu_4$ = <<nb:.2f>> and $K_4$ kept at 70,000 the outlet sulfur rises <<rb:.3f>>-fold. Doubling "
    "against halving each coefficient gives elasticities <<e2:.4f>> ($\\nu_2$) and <<e4:.4f>> ($\\nu_4$), a "
    "ratio of <<er:.1f>> (the verdict needs at least 10): the paper's \"Since hydrogen is used in excess, "
    "its stoichiometric coefficient $\\nu_2$ does not influence the simulation as strongly as $\\nu_4$\" "
    "(p. 1357) holds in its model at the printed numbers.",
    nb=R1["k6_nu4_balance"], pc=100 * R1["k6_nu4_over_balance"], sd=R4["k7_S_ratio_dev"],
    pd=R4["k7_p4_ratio_dev"], rb=R4["r4_nu4_balanced_over_base"], e2=R4["r4_e_nu2"], e4=R4["r4_e_nu4"],
    er=R4["k8_e4_over_e2"])

# %% [markdown]
# ### R5: the gas/oil ratio
#
# The gas/oil ratios of the Fig. 6 legend at WHSV 0.85 1/h (665, 1135, 2309 Nl/kg; Fig. 8 prints the
# last as 2305), with $u_G$ of pure H2 as an ideal gas (CHOSEN) in the sweep. Three versions of the model: the printed coefficients, H2S at gas-liquid
# equilibrium (that resistance removed) and $K_4$ = 0. The curves are the second route on a sweep; the
# markers at the three legend values are the pymrm Richardson values. The squares are the three measured
# points of Fig. 8 (p. 1357) and the grey line is the authors' curve there, both read from the page image
# (reading error and calibration in the sidecar). The comparison with Fig. 8 below takes the printed gas
# velocity of the standard run (Fig. 4 legend, p. 1353) times $\varphi$/1135, so its gas velocities come from printed numbers only; the
# authors' curve is drawn at $\varphi$ = 1135 $u_G$ / (the printed $u_G$).

# %%
phis = np.linspace(300.0, 2500.0, 12)
gl = float(PR["GL_p"])
fig, ax = plt.subplots(figsize=(6.8, 4.2))
for lab_, over, key in (("printed coefficients", {}, "printed"), ("H2S at gas-liquid equilibrium", dict(inf=("gl4",)), "eq"),
                        ("$K_4$ = 0", dict(K4=0.0), "K4zero")):
    ax.semilogy(phis, [M.s_ivp(dict(q0, uG=M.u_gas_ideal(p_, gl), **over)) for p_ in phis], label=lab_)
    ax.semilogy(S.PHI, [R5[f"r5_S_{key}_{p_:.0f}"] for p_ in S.PHI], "ko", ms=4)
_cv = FIG8[FIG8.series == "authors_curve"]
ax.semilogy(1135.0 * _cv.u_G_cm_s / float(PR["uG"]), _cv.sulfur_ppm, color="0.55", lw=1.5, label="authors' curve, Fig. 8")
ax.errorbar(FIG8_M.phi_Nl_per_kg, FIG8_M.sulfur_ppm, yerr=FIG8_M.read_error_ppm, fmt="s", mfc="none", mec="k",
            ecolor="k", label="measured, Fig. 8")
ax.set_xlabel("gas/oil ratio, Nl/kg")
ax.set_ylabel("outlet sulfur, ppm")
ax.legend()
ax.set_title("Gas/oil sweep at WHSV 0.85 1/h, with the measured points of Fig. 8")
plt.tight_layout()
plt.show()

# %%
say("The ideal-gas velocity of the sweep is <<du:.0f>> % below the printed one at 1135 Nl/kg, so the black markers "
    "lie higher (<<sm:.0f>> ppm there) than the <<sc:.0f>> ppm of the comparison below. "
    "From 665 to 2309 Nl/kg the outlet sulfur falls <<rp:.3f>>-fold with the printed coefficients, "
    "<<re:.2f>>-fold with H2S at gas-liquid equilibrium (second route) and <<rk:.4f>>-fold with $K_4$ = 0. "
    "Across the three equilibrium runs, the largest Richardson-Radau outlet gap is <<gp:.2f>> of its "
    "tolerance (the verdict needs at most 1). "
    "The H2S gas-liquid resistance damps the gas/oil effect by a factor <<d:.3f>> (the verdict needs at "
    "least 2). Under the K reading of eq 29 the same sweep gives <<krp:.3f>>-fold and <<kre:.3f>>-fold, a "
    "damping of <<kd:.3f>>: the damping verdict holds under the C reading only. With $K_4$ = 0, gas rate "
    "affects outlet sulfur through hydrogen availability, leaving a <<rk:.4f>>-fold change (the verdict "
    "needs at most 1.10). H2S inhibition accounts for most of the gas/oil effect in this model, "
    "consistent with the abstract, and the oil-to-gas transfer of H2S damps it.",
    du=100 * (1 - M.u_gas_ideal(1135.0, gl) / float(PR["uG"])), sm=R5["r5_S_printed_1135"], sc=R5["r5_fig8_S_1135"],
    rp=R5["r5_ratio_printed"], re=R5["r5_ratio_eq_radau"], gp=R5["v2_r5_eq_gap_over_tol"],
    rk=R5["r5_ratio_K4zero"], d=R5["k12_damping"], krp=R5["kread_r5_ratio_printed"],
    kre=R5["kread_r5_ratio_eq"], kd=R5["kread_damping"])

# %%
_ks = R5["_fig8_kread_S"]
_uc, _pc = FIG8_CURVE
_kup = 1.05      # the rate constant 5 % higher
_ic = [0, int(np.argmin(abs(_uc - 0.16))), len(_uc) - 1]
_sk = [M.s_ivp(dict(q0, uG=_uc[i_], kapp=_kup * q0["kapp"])) for i_ in _ic]
say("**Against Fig. 8** (read from the page image, reading error about <<err:.0f>> ppm each). The page's solution of the "
    "model "
    "with the printed constants and the page's choice of bed length and catalyst loading, at the printed gas velocity of the standard run (<<up:.4f>> cm/s at 1135 Nl/kg) "
    "scaled with the gas/oil ratio, gives <<s1:.0f>>, <<s2:.0f>> and <<s3:.0f>> ppm at 665, 1135 and 2305 Nl/kg "
    "against <<m1:.0f>>, <<m2:.0f>> and <<m3:.0f>> ppm measured, that is <<d1:.1f>> %, <<d2:.1f>> % and <<d3:.1f>> % above "
    "the measurement. The K reading gives <<k1:.0f>>, <<k2:.0f>> and <<k3:.0f>> ppm, <<kd1:.0f>> %, <<kd2:.0f>> % and "
    "<<kd3:.0f>> % (a negative number is below). The authors' own curve in the same figure lies lower than the solution "
    "at each of its <<nc:d>> digitised points, at the curve's own gas velocities: the solution is <<cmin:.1f>> to "
    "<<cmax:.1f>> % above it. The page's solution with that choice does not reproduce the authors' curve, and the "
    "cause is not known. The level depends on that choice. At the standard run the solution gives <<s2:.0f>> ppm for the "
    "printed catalyst section of 66.5 cm (p. 1351) with the loading G_L/(WHSV L) = <<g1:.3f>> g/cm3. A bed of 68.2 cm, where the "
    "curves of Fig. 4a end, gives <<b1:.0f>> ppm with the same <<g1:.3f>> g/cm3 and <<b2:.0f>> ppm with G_L/(WHSV L) for that "
    "length (<<g2:.3f>> g/cm3, the same mass of catalyst as in the first bed). The 66.5 cm section with the 160 g of catalyst "
    "printed on p. 1351 (<<g3:.3f>> g/cm3) gives <<b3:.0f>> ppm. The authors' curve is at <<c2:.0f>> ppm near that gas velocity. With the rate constant <<kup:.0f>> % higher the solution gives <<a1:.0f>>, <<a2:.0f>> and "
    "<<a3:.0f>> ppm at <<u1:.4f>>, <<u2:.4f>> and <<u3:.4f>> cm/s against <<c1:.0f>>, <<c2:.0f>> and <<c3:.0f>> ppm on the "
    "curve, so at a conversion of <<v1:.1f>> to <<v3:.1f>> % a few per cent in the rate constant matter as much as this "
    "difference (p. 1358 says that a small overestimate of the wetting efficiency gives a sulfur conversion that is too high). The measured sulfur falls <<fm:.1f>>-fold from 665 to 2305 Nl/kg, the authors' curve <<fa:.1f>>-fold, the "
    "C reading <<fc:.1f>>-fold and the K reading <<fkk:.1f>>-fold. No threshold is applied: the deviations are stated as "
    "they are.",
    b1=R7["chosen_L682_S_out"], b2=R7["chosen_L682rb_S_out"], b3=R7["chosen_rbz160_S_out"],
    g1=R1["r6_rbz_GL"], g2=R1["r6_rbz_GL"] * M.L_BED / S.L_FIG4, g3=R1["r6_rbz_160g"],
    err=FIG8_ERR, up=float(PR["uG"]), s1=R5["r5_fig8_S_665"], s2=R5["r5_fig8_S_1135"], s3=R5["r5_fig8_S_2305"],
    m1=FIG8_PPM[665.0], m2=FIG8_PPM[1135.0], m3=FIG8_PPM[2305.0], d1=R5["r5_fig8_dev_665"],
    d2=R5["r5_fig8_dev_1135"], d3=R5["r5_fig8_dev_2305"], k1=_ks[665.0], k2=_ks[1135.0], k3=_ks[2305.0],
    kd1=100 * (_ks[665.0] / FIG8_PPM[665.0] - 1), kd2=100 * (_ks[1135.0] / FIG8_PPM[1135.0] - 1),
    kd3=100 * (_ks[2305.0] / FIG8_PPM[2305.0] - 1), nc=len(_uc), cmin=R5["r5_curve_dev_min"], cmax=R5["r5_curve_dev_max"],
    kup=100 * (_kup - 1), a1=_sk[0], a2=_sk[1], a3=_sk[2], u1=_uc[_ic[0]], u2=_uc[_ic[1]], u3=_uc[_ic[2]],
    c1=_pc[_ic[0]], c2=_pc[_ic[1]], c3=_pc[_ic[2]], v1=100 * (1 - _pc[_ic[0]] / FEED_PPM), v3=100 * (1 - _pc[_ic[2]] / FEED_PPM),
    fm=FIG8_PPM[665.0] / FIG8_PPM[2305.0], fa=_pc[0] / _pc[-1], fc=R5["fig8_fall_printed"], fkk=R5["fig8_fall_kread"])

# %% [markdown]
# ### R6: printed text numbers
#
# R6 reports computed values without verdicts, alongside the paper's numbers or ranges where available.

# %%
r6 = [("L_b/d_P (p. 1353)", "400", R1["r6_Lb_over_dp"]), ("G_L industrial/pilot (p. 1356)", "about 70", R1["r6_GL_ratio"]),
      ("f_w eq 41 at WHSV 0.85 1/h", "0.12-0.6 (p. 1357)", R1["r6_fw_0p85"]), ("f_w eq 41 at WHSV 0.90 1/h", "0.15-0.6 (p. 1359)", R1["r6_fw_0p90"]),
      ("f_w eq 41 at WHSV 4.58 1/h", "0.15-0.6 (p. 1359)", R1["r6_fw_4p58"]), ("f_w eq 41 at the industrial G_L", "0.7-1.0 (p. 1357)", R1["r6_fw_industrial"]),
      ("K4 drop 370 to 390 C, % of the 370 C value", "1.6 % (p. 1359)", R1["r6_K4_drop_rel370_pct"]),
      ("K4 drop, % of the 390 C value", "1.6 % (p. 1359)", R1["r6_K4_drop_rel390_pct"]),
      ("k(390)/k(370), eq 43", "-", R1["r6_k_ratio"]), ("eq 43 at 370 C (another oil)", "k_in = 0.67", R1["r6_k_eq43_370"]),
      ("rho_b zeta = G_L/(WHSV L), g/cm3", "not printed", R1["r6_rbz_GL"]),
      ("160 g over the 3 cm tube and 66.5 cm, g/cm3", "not printed", R1["r6_rbz_160g"]),
      ("cross-section implied by G_L, WHSV, 160 g, cm2", "not printed", R1["r6_area_cm2"]),
      ("Table 2 rate / the model's inlet -nu2 r", "2.53e-6", R1["r6_rate_over_inlet"])]
print(pd.DataFrame(r6, columns=["quantity", "text", "computed"]).to_string(index=False))

# %%
ZETA_FIG23 = 0.5      # printed in the legends of Figs 2 and 3 (p. 1352)
say("Fig. 10 (p. 1358) plots the authors' own wetting efficiencies ('This work') at low liquid Reynolds numbers "
    "above the value that eq 41 gives here at the pilot liquid flow (<<fw:.3f>>); the page does not know why the two "
    "differ and uses eq 41. The paper's own $L_b/d_P$ = <<lb:.0f>> (p. 1353) gives <<Lb:.1f>> cm at the pellet diameter "
    "<<dp:.2f>> mm, which supports the <<L1:.1f>> cm read from Fig. 4a; the table above lists the printed "
    "<<lb:.0f>> against the computed <<lbc:.0f>> for the 66.5 cm section. Figs 2 and 3 print $\\zeta$ = <<z:.1f>> in their "
    "legends; with $\\rho_b\\zeta$ = <<rbz:.4f>> g/cm3 that means $\\rho_b$ = <<rb:.3f>> g/cm3.",
    fw=R1["r6_fw_0p85"], lb=400.0, Lb=400.0 * M.D_P, dp=10 * M.D_P, L1=S.L_FIG4, lbc=R1["r6_Lb_over_dp"],
    z=ZETA_FIG23, rbz=R1["r6_rbz_GL"], rb=R1["r6_rbz_GL"] / ZETA_FIG23)

# %%
say("The \"1.6 %\" drop of $K_4$ is <<a:.3f>> % of the 370 C value and <<b:.3f>> % of the 390 C value as "
    "computed above; the paper's Table 2 \"reaction rate\" is printed positive although $\\nu_2$ = -15, and "
    "it cannot be reproduced without the unprinted catalyst density (the ratio above is per bed volume "
    "with the page's $\\rho_b\\zeta$).",
    a=R1["r6_K4_drop_rel370_pct"], b=R1["r6_K4_drop_rel390_pct"])

# %% [markdown]
# ## Validation
#
# Rules fixed before the run:
#
# - V1: observed orders on N = 200, 400, 800, 1600 of the outlet sulfur, the c4L maximum and its z, the
#   outlet p4 and the whole-axis c1L profile difference, each in [0.8, 1.2] (first-order upwind),
#   applied per quantity;
# - V2: the Richardson values of the outlet sulfur, the c4L maximum and its z against the Radau route
#   within max(3 times the change of the extrapolant between the last two pairs, 1e-7 relative);
# - V3: the two linear invariants (H2S, H2) in every cell on every level of the standard-run ladder,
#   with relative residual at most 1e-12 (exact for the conservative upwind form);
# - V4: the limits L1 ($K_4$ = 0, $\nu_2$ = 0, no liquid-solid resistance, $S = 20000\,e^{-Da}$) and
#   L2 ($\nu_2$ = 0, no liquid-solid resistance, H2S inhibition retained, H2S at gas-liquid equilibrium,
#   closed form solved by `find_roots`) on the pymrm ladder against their closed forms by the V2 rule,
#   with their orders in the V1 window;
# - V5: the equilibrium-limit variant compared with the ODE at $k_4^La_L$ times 10 and 100. The two gaps
#   must have a ratio in [5, 20], with a ratio of 10 expected for first-order scaling in $1/k_4^La_L$.

# %%
for k in ("S_out", "c4max_z", "c4max", "p4_out"):
    lv = R2[f"_levels_{k}"]
    print(f"V1 {k:8s}: levels {', '.join(f'{v:.8g}' for v in lv)}; orders {R2[f'v1_order_{k}_min']:.4f}-{R2[f'v1_order_{k}_max']:.4f}; "
          f"Richardson {R2[f'_rich_{k}']:.8g} (change {R2[f'_rich_change_{k}']:.2g})")
print(f"V1 profile : orders {R2['v1_order_profile_min']:.4f}-{R2['v1_order_profile_max']:.4f}")
for k in ("S_out", "c4max_z", "c4max"):
    print(f"V2 {k:8s}: Richardson - Radau = {R2[f'_gap_{k}']:+.3e}, tolerance {R2[f'_tol_{k}']:.3e} "
          f"(ratio {R2[f'v2_{k}_gap_over_tol']:.3f})")
print(f"V3 invariants: H2S and H2 relative residuals at most 1e-12 in every cell of every level "
      f"(here {R2['v3_inv_H2S_max']:.1e}, {R2['v3_inv_H2_max']:.1e})")
for lab_ in ("L1", "L2"):
    print(f"V4 {lab_}: closed form {LIM[f'_{lab_}_closed']:.6f} ppm; Richardson - closed {LIM[f'_{lab_}_gap']:+.4e} ppm, "
          f"tolerance {LIM[f'_{lab_}_tol']:.3e}; orders {LIM[f'v4_{lab_}_order_min']:.3f}-{LIM[f'v4_{lab_}_order_max']:.3f}")
print(f"V5: S(kLa4 x 10) - S(equilibrium) = {LIM['v5_gap10']:.3f} ppm, x 100: {LIM['v5_gap100']:.4f} ppm, "
      f"ratio {LIM['v5_gap_ratio']:.3f}")
print(f"Second-route gap at the standard run: |LSODA - Radau| = {abs(CV['M_S_out_ppm'] - R2['r2_S_radau']):.1e} ppm")

# %% [markdown]
# ### Claims
#
# The registry lists how each quantitative claim is checked. Values carry their tolerance;
# verdicts are bounds whose threshold was fixed before the run (CHOSEN, margins printed above);
# identities are bounds labelled as identities.

# %%
VAL9 = ["k1_GLi_lo", "k1_GLi_hi", "k2_sp_margin_min", "k3_mu_lo", "k3_mu_hi", "k3_mu_glaso", "k3_lo_over_glaso",
        "k3_hi_over_glaso", "k3_aS_pilot", "k3_eps", "m8_mu_D1", "m8_D1_hi_below_lo", "k4_rhoL", "k5_c2star",
        "k5_c2L_eq38", "k6_nu4_balance", "r3_eq38_pilot", "r3_eq38_industrial", "r6_Lb_over_dp", "r6_GL_ratio",
        "r6_fw_0p85", "r6_fw_0p90", "r6_fw_4p58", "r6_fw_industrial", "r6_K4_drop_rel370_pct", "r6_K4_drop_rel390_pct",
        "r6_k_ratio", "r6_k_eq43_370", "r6_rbz_GL", "r6_rbz_160g", "r6_area_cm2", "r6_rate_over_inlet",
        "r2_inlet_c1S_over_c1L", "r2_inlet_inhibition", "r2_L1_closed", "r2_L2_closed"]
VAL6 = (["r2_S_out", "r2_p4_out", "r2_c4max", "r2_c4max_z", "r2_c4max_over_eq", "r2_sat4_mid", "r2_sat4_out",
         "r2_sat2_mid", "k9_share_of_five", "r3_S_all", "r3_S_K4zero", "r4_nu4_balanced_over_base", "r4_e_nu2",
         "r4_e_nu4", "v5_gap10", "v5_gap100", "kread_S_out", "kread_sat_max", "kread_sat_max_z", "kread_sat_out",
         "kread_gl4_factor", "r2_S_radau", "r2_c4L_out_mol_m3", "r2_c4L5_over_max", "kread_c4L_out_mol_m3", "k9_share_of_inhibition",
         "r3_S_gl4_radau", "r5_ratio_eq_radau", "kread_r5_ratio_printed", "kread_r5_ratio_eq", "kread_damping",
         "r5_fig8_dev_665", "r5_fig8_dev_1135", "r5_fig8_dev_2305", "r5_curve_dev_min", "r5_curve_dev_max", "k3_fw_equal_gl4", "r3_h2films_max_pct"]
        + [f"chosen_{c_}_{k_}" for c_ in ("rbz160", "L682", "L682rb") for k_ in ("S_out", "gl4_factor")]
        + [f"r3_S_{k}" for k in S.REMOVALS] + [f"r3_ratio_{k}" for k in S.REMOVALS]
        + [f"r5_S_{lab_}_{p_:.0f}" for lab_ in ("printed", "eq", "K4zero") for p_ in S.PHI]
        + [f"r5_ratio_{lab_}" for lab_ in ("printed", "eq", "K4zero")])
BASE["r3_h2films_max_pct"] = 100 * max(1 - R3["r3_ratio_gl2"], 1 - R3["r3_ratio_ls2"])
for n_ in VAL9:
    claims.value(n_, BASE[n_], rtol=1e-9)
for n_ in VAL6:
    claims.value(n_, BASE[n_], rtol=1e-6)
CH = "verdict threshold fixed before the run (CHOSEN)"
BOUNDS = [  # name, min, max, basis, note
    ("k1_GLi_gap", None, 0.0, "chosen", "the five G_L,ind corner intervals share a point; " + CH),
    ("k3_mu_gap", None, 0.0, "chosen", "the ten mu corner intervals share a point; " + CH),
    ("k4_rho_overlap", 0.0, None, "chosen", "eqs 24-26 and G_L/u_L corner intervals overlap; " + CH),
    ("k5_inside_margin", 0.0, None, "chosen", "c2* corner interval inside the eq 38 interval; " + CH),
    ("k6_nu4_over_balance", None, 0.80, "chosen", "identity of arithmetic (nu4 M_S / M1); " + CH),
    ("k7_S_ratio_dev", None, 1e-8, "identity", "K4 nu4 symmetry of the model equations, outlet values, discrete solution at N = 400"),
    ("k7_p4_ratio_dev", None, 1e-8, "identity", "H2S scales with nu4 at fixed K4 nu4, discrete solution at N = 400"),
    ("k8_e4_over_e2", 10.0, None, "chosen", "paper's model class at the printed numbers; " + CH),
    ("k9_ratio_gl4", None, 0.25, "chosen", "exact limit, all other resistances kept; " + CH),
    ("k9_log_gl4_over_next", 5.0, None, "chosen", "exact limits; " + CH),
    ("k10_log_gl2", None, 0.05, "chosen", "exact limit; " + CH),
    ("k10_log_ls2", None, 0.01, "chosen", "exact limit; " + CH),
    ("k11_sat_mid", 2.0, None, "chosen", "c4L/c4* at L/2; " + CH),
    ("k11_sat_out", 1.1, None, "chosen", "c4L/c4* at the outlet; " + CH),
    ("k12_damping", 2.0, None, "chosen", "gas/oil ratio effect at H2S equilibrium over printed coefficients; " + CH),
    ("k12_K4zero_ratio", None, 1.10, "chosen", "without inhibition only hydrogen consumption responds to the gas rate; " + CH),
    ("kread_log_gl4_over_next", 1.0, None, "chosen", "under the K reading the H2S gas-liquid resistance is the largest; " + CH),
    ("k13_L1_gap_over_tol", None, 1.0, "chosen", "V4 rule: max(3 x Richardson change, 1e-7 relative)"),
    ("k13_L2_gap_over_tol", None, 1.0, "chosen", "V4 rule: max(3 x Richardson change, 1e-7 relative)"),
    ("v2_S_out_gap_over_tol", None, 1.0, "chosen", "V2 rule: max(3 x Richardson change, 1e-7 relative)"),
    ("v2_c4max_gap_over_tol", None, 1.0, "chosen", "V2 rule"),
    ("v2_c4max_z_gap_over_tol", None, 1.0, "chosen", "V2 rule"),
    ("v2_r3_variants_gap_over_tol", None, 1.0, "chosen", "V2 rule, largest over the six resistance-removal variants of R3"),
    ("v2_r5_eq_gap_over_tol", None, 1.0, "chosen", "V2 rule, largest over the three gas/oil ratios of the equilibrium-limit variant"),
    ("v3_inv_H2S_max", None, 1e-12, "identity", "conservative upwind form: exact up to the newton residual"),
    ("v3_inv_H2_max", None, 1e-12, "identity", "conservative upwind form: exact up to the newton residual"),
    ("v5_gap_ratio", 5.0, 20.0, "chosen", "first order in 1/kLa gives 10"),
]
BOUNDS += [(f"v1_order_{k}_{e}", 0.8, 1.2, "theory", "first-order upwind, applied per quantity")
           for k in ("S_out", "c4max_z", "c4max", "p4_out", "profile") for e in ("min", "max")]
BOUNDS += [(f"v4_{lab_}_order_{e}", 0.8, 1.2, "theory", "first-order upwind") for lab_ in ("L1", "L2") for e in ("min", "max")]
BASE["k11_sat_mid"], BASE["k11_sat_out"] = BASE["r2_sat4_mid"], BASE["r2_sat4_out"]
for n_, lo_, hi_, b_, note_ in BOUNDS:
    claims.bound(n_, BASE[n_], min=lo_, max=hi_, basis=b_, note=note_)
claims.count("k2_sp_count", A["_sp_margins"], 0.0, min_margin=1e-4, relative=False,
             note="species and area corner intervals that overlap, of 7")
claims.count("r3_eq38_n_true", [R1["r3_eq38_pilot"], R1["r3_eq38_industrial"]], 1.0, min_margin=0.1,
             note="columns of Table 2 where eq 38 (left side > k2S) is true, of 2")


def k11(m):
    """The K11 verdict values from an R2 study result."""
    m = dict(m)
    if "r2_sat4_mid" in m:
        m["k11_sat_mid"], m["k11_sat_out"] = m["r2_sat4_mid"], m["r2_sat4_out"]
    if "r3_eq38_pilot" in m:
        m["r3_eq38_n_true"] = sum(v > 1 for v in (m["r3_eq38_pilot"], m["r3_eq38_industrial"]))
    if "_audit" in m:
        m["k2_sp_count"] = m["_audit"]["A_sp_count_overlap"]
    if "r3_ratio_gl2" in m:
        m["r3_h2films_max_pct"] = 100 * max(1 - m["r3_ratio_gl2"], 1 - m["r3_ratio_ls2"])
    return m


# the numbers typed in the opening paragraph (the same words as README.md) against the computed values
assert (f"{BASE['r2_S_out']:.1f}", f"{BASE['r3_S_gl4']:.1f}", f"{BASE['r3_h2films_max_pct']:.1f}", f"{BASE['r5_fig8_dev_665']:.0f}",
        f"{BASE['r5_fig8_dev_1135']:.0f}", f"{BASE['r5_fig8_dev_2305']:.0f}", f"{BASE['r5_curve_dev_min']:.0f}",
        f"{BASE['r5_curve_dev_max']:.0f}", f"{float(PR['uG']):.4f}") == (
    "548.4", "77.2", "1.9", "11", "1", "52", "10", "32", "0.1606"), "the opening paragraph disagrees with the computed values"
print(f"{len(claims.metrics)} claims registered")

# %% [markdown]
# ### The break table
#
# Each row injects one defect through `Cfg` and reruns the studies it reaches with the page's own
# functions; every claim a rerun returns is compared with its check. A route-gap claim gets a row that
# perturbs one route only, and the order row runs on the short ladder 200-800, whose undefected orders
# are printed below the table.

# %%
C0 = Cfg()
MODEL = ("r2", "r3", "r4", "r5", "r7", "lim")
ROWS = [  # (label, configuration, studies rerun)
    ("control: clean rerun of R1", C0, ("r1",)),
    ("eq 36 Reynolds exponent 0.4", replace(C0, ls_re_exponent=0.4), ("r1",)),
    ("eq 36 Schmidt exponent 1/2", replace(C0, ls_sc_exponent=0.5), ("r1",)),
    ("alpha1 = 7.5 in eq 30", replace(C0, alpha1=7.5), ("r1",)),
    ("no pressure term in eqs 24-26", replace(C0, pressure_term=False), ("r1",)),
    ("v_N at 20 C in eq 27", replace(C0, vN_ref_C=20.0), ("r1",)),
    ("molar mass 300 in the sulfur balance", replace(C0, M1=300.0), ("r1",)),
    ("Table 1 density at 15.6 C read 0.9246", replace(C0, misread=(("d156", "0.9246"),)), ("r1",)),
    ("Table 1 mean average boiling point read 461 C", replace(C0, misread=(("TMeABP_C", "461"),)), ("r1",)),
    ("Table 2 reaction rate read 2.63e-6", replace(C0, misread=(("rate", "2.63e-6"),)), ("r1",)),
    ("Table 2 k2S pilot read 2.28e-3", replace(C0, misread=(("k2S_p", "2.28e-3"),)), ("r1",)),
    ("Table 2 left side of eq 38 read 2.48e-3", replace(C0, misread=(("lhs38", "2.48e-3"),)), ("r1",)),
    ("Table 2 G_L pilot read 0.00582 (R1 and R6 only)", replace(C0, misread=(("GL_p", "0.00582"),)), ("r1",)),
    ("Table 2 G_L industrial read 0.5", replace(C0, misread=(("GL_i", "0.5"),)), ("r1",)),
    ("pellet diameter 1.62 mm", replace(C0, d_p=0.162), ("r1",)),
    ("R = 8.0 in the text numbers", replace(C0, r_gas_text=8.0), ("r1",)),
    ("catalyst mass 150 g", replace(C0, cat_g=150.0), ("r1",)),
    ("K4 5 % high", replace(C0, K4_scale=1.05, variant_radau=True), MODEL),
    ("k_app 2 % high", replace(C0, kapp_scale=1.02), MODEL),
    ("kLa4 x 10", replace(C0, kLa4_scale=10.0), ("r2", "r3")),
    ("kLa2 x 0.05", replace(C0, kLa2_scale=0.05), ("r3",)),
    ("kSa2 x 0.01", replace(C0, kSa2_scale=0.01), ("r3",)),
    ("nu4 = 13.10 with K4 printed", replace(C0, nu4_compensate=False), ("r4",)),
    ("K4 = 0 in R4", replace(C0, K4_zero=True), ("r4",)),
    ("kLa4 x 100 in R5's printed-coefficient route only", replace(C0, kLa4_scale_r5_printed=100.0), ("r5",)),
    ("eq 29 read with T in K (R5)", replace(C0, lambda4_unit="K"), ("r5",)),
    ("K4 = 7e4 in R5's K4 = 0 route", replace(C0, K4_r5_zero_route=7e4), ("r5",)),
    ("rho_b zeta x 1.01 in the pymrm route of the limits only", replace(C0, rbz_scale_fv=1.01), ("lim",)),
    ("trapezoidal source (second order), levels 200-800", replace(C0, quadrature="trapezoid", ladder=S.SHORT_BREAK),
     ("r2", "lim")),
    ("grid stretching +1 per level (grids not nested)", replace(C0, beta_step=1.0), ("r2", "lim")),
    ("kLa4 x 1.01 in the pymrm route only", replace(C0, kLa4_scale_fv=1.01), ("r2",)),
    ("liquid H2 and H2S sources from the upstream cell", replace(C0, quadrature="lagged"), ("r2",)),
    ("H4 x 1.05 in the equilibrium-limit variant of V5 only", replace(C0, H4_scale_eq=1.05), ("lim",)),
    ("H4 x 1.05 in the pymrm route of the R3 and R5 variants only", replace(C0, H4_scale_fv_var=1.05, variant_radau=True), ("r3", "r5")),
]


def study(cfg, part):
    """One study of the page under ``cfg``: the same functions as the baseline."""
    f = {"r1": S.r1_audit, "r2": S.r2_base, "r3": S.r3_resistances, "r4": S.r4_stoichiometry,
         "r5": S.r5_gas_oil, "r7": S.r7_bed, "lim": S.limits}[part]
    return k11(f(PR, cfg, fig8=FIG8_PPM, curve=FIG8_CURVE) if part == "r5" else f(PR, cfg))


_t = time.time()
claims.define_rows([r_ for r_, _, _ in ROWS])
BREAK, CRASH = [], set()
for row, cfg, parts in ROWS:
    Mb = {}
    for p_ in parts:
        try:
            with np.errstate(all="ignore"):
                Mb.update(study(cfg, p_))
        except (ValueError, RuntimeError, ZeroDivisionError) as e:
            print(f"{row} [{p_}]: {type(e).__name__}: {str(e)[:90]}")
            CRASH.add(row)
    for name in claims.metrics:
        x_ = Mb.get(name, None)
        if x_ is None or (isinstance(x_, (float, np.floating)) and not np.isfinite(x_)):
            continue
        BREAK.append((row, name, claims.breaks(row, name, x_)))
TIMES["break table"] = time.time() - _t

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
_bad = [(r_, m_) for r_, m_, c_ in BREAK if r_.startswith("control") and c_]
assert not _bad, f"a control row failed a claim: {_bad}"
print(f"{'injected defect':<60} {'claims failed':>13}")
for r_, _, _ in ROWS:
    print(f"{r_[:60]:<60} {sum(by_row.get(r_, [])):13d}")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}; rows with a study that raised: {', '.join(sorted(CRASH)) or 'none'}")
_short = S.r2_base(PR, replace(C0, ladder=S.SHORT_BREAK))
_shortl = S.limits(PR, replace(C0, ladder=S.SHORT_BREAK))
print("undefected short ladder 200-800 orders: " + ", ".join(
    f"{k} {_short[f'v1_order_{k}_min']:.3f}" for k in ("S_out", "c4max_z", "c4max", "p4_out", "profile"))
      + f", L1 {_shortl['v4_L1_order_min']:.3f}, L2 {_shortl['v4_L2_order_min']:.3f} (window [0.8, 1.2])")
print(f"\nrun time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# ## What the numbers say

# %%
say("**In the model at the standard run, with $\\lambda_4$ read with T in C (CHOSEN), H2S leaving the oil is by far the "
    "largest of the five film resistances for outlet sulfur.** The liquid holds <<m:.2f>> times the H2S in equilibrium "
    "with the gas at mid-bed and <<o:.2f>> times at the outlet (<<smx:.1f>> times at its H2S maximum, z = <<zm:.2f>> cm, "
    "a ratio that grows toward the inlet, where the gas holds almost no H2S). Removing that one gas-liquid resistance "
    "lowers the outlet sulfur <<f:.1f>>-fold (<<S0:.0f>> to <<S4:.0f>> ppm, <<sh:.0f>> % of the log effect of removing "
    "all five film resistances). Removing the gas-liquid and liquid-solid hydrogen films changes it by <<g2:.1f>> % and "
    "<<l2:.1f>> %, respectively; Satterfield's criterion tests the liquid-solid film. The same resistance damps the "
    "gas/oil effect from <<re:.1f>>-fold to <<rp:.1f>>-fold between 665 and 2309 Nl/kg (under the C reading only). "
    "Against Fig. 8 the page's solution of the model with the printed constants and the page's choice of bed length and catalyst loading is <<d1:.1f>> %, <<d2:.1f>> % and "
    "<<d3:.1f>> % above the three measured points and <<cmin:.1f>> to <<cmax:.1f>> % above the authors' own curve; the "
    "cause is not known. "
    "The sulfur predictions see the H2S stoichiometry only through $K_4\\nu_4$ (exact), and the fitted $\\nu_4$ = 9 "
    "releases <<pc:.0f>> % of the removed sulfur as H2S. With T in K in eq 29 the outlet would be <<Sk:.0f>> ppm and the "
    "H2S gas-liquid resistance <<still>> the largest (<<fk:.1f>>-fold). "
    "**The Table 2 audit behind it.** The transfer-coefficient checks are consistent with the exponents of eqs 30 and 36 "
    "at a common industrial $G_L$ (common interval <<glo:.4f>>-<<ghi:.4f>> g/(cm2 s), printed 0.4). The species-ratio "
    "checks against the printed diffusivities and the packing-area check all overlap at their rounding corners "
    "(<<n:d>> of 7). The ten coefficients give a shared viscosity interval (<<mlo:.4f>>-<<mhi:.4f>> mPa s, "
    "<<plo:.0f>>-<<phi:.0f>> % above Glaso's low-pressure value) and compatible packing areas (pilot <<aS:.2f>> 1/cm, "
    "epsilon = <<eps:.3f>>, unprinted). Fig. 4's $u_L$ is consistent with $G_L$ over the Standing-Katz density, and the "
    "dissolved hydrogen implied by the eq 38 entry is consistent with the solubility calculated from eq 28 at 10 MPa. "
    "The page judges no measured conversion other than the three sulfur points of Fig. 8.",
    glo=R1["k1_GLi_lo"], ghi=R1["k1_GLi_hi"], n=R1["k2_sp_count"], mlo=R1["k3_mu_lo"], mhi=R1["k3_mu_hi"],
    plo=100 * (R1["k3_lo_over_glaso"] - 1), phi=100 * (R1["k3_hi_over_glaso"] - 1), aS=R1["k3_aS_pilot"],
    eps=R1["k3_eps"], m=R2["r2_sat4_mid"], o=R2["r2_sat4_out"], smx=R2["r2_c4max_over_eq"], zm=R2["r2_c4max_z"],
    f=1 / R3["r3_ratio_gl4"], S0=R3["_S_short"], S4=R3["r3_S_gl4"], sh=100 * R3["k9_share_of_five"],
    g2=100 * (1 - R3["r3_ratio_gl2"]), l2=100 * (1 - R3["r3_ratio_ls2"]), re=R5["r5_ratio_eq_radau"],
    rp=R5["r5_ratio_printed"], pc=100 * R1["k6_nu4_over_balance"], Sk=R3["kread_S_out"],
    still="is still" if _klargest else "is no longer", fk=R3["kread_gl4_factor"],
    d1=R5["r5_fig8_dev_665"], d2=R5["r5_fig8_dev_1135"], d3=R5["r5_fig8_dev_2305"],
    cmin=R5["r5_curve_dev_min"], cmax=R5["r5_curve_dev_max"])

# %% [markdown]
# **What the page does not claim.** It judges no measurement except the three sulfur points of Fig. 8, it does
# not claim that Fig. 4 was reproduced (by eye only), that the authors' program used
# $\rho_b\zeta = G_L/(\text{WHSV}\,L)$, $\lambda_4$ in C or $v_N$ = 22.414 L/mol (only that these are the
# page's choices and reproduce Table 2 where Table 2 depends on them), that $D_1$ is misprinted, that
# $\nu_4$ = 9 is wrong (it is a fit), or that the H2S gas-liquid limitation holds at other pressures,
# temperatures or space velocities, outside the paper's model class, or in an industrial reactor (the
# paper simulates none; the page uses only the industrial column of Table 2, the eq 38 ratio and the
# industrial wetting range of p. 1357). Misprints and inconsistencies in the source: Table 2 prints the
# "reaction rate" positive although $\nu_2$ = -15; Fig. 6 prints the top gas/oil ratio as 2309 Nl/kg and
# Fig. 8 as 2305. A difference of terminology, not a misprint: the abstract calls the model "based on the
# two-film theory" (p. 1350) and p. 1353 "the three-film theory".

# %% [markdown]
# ## What pymrm adds
#
# pymrm solves the five transported balances (`construct_convflux_upwind`, `construct_div`) with three
# algebraic surface rows per cell as one monolithic `newton` system with a `NumJac` Jacobian, and the
# gas-liquid-equilibrium limits as DAE variants of the same code; `compute_boundary_values` gives the
# outlet and `pymrm.checks.find_roots` the c4L maximum and the L2 closed form. Said plainly: co-current
# plug flow with every condition at the inlet is an initial-value problem that scipy's `solve_ivp`
# solves (the page's second route does, in a fraction of a second per run), and pymrm adds no
# capability beyond scipy for this case. This implementation solves the co-current plug-flow equations
# with both inlets at z = 0.
#
# What the page adds to the gallery: G1.8 computes one partially wetted pellet (no bed, no H2S); G1.5
# and G1.7 are wetting and hydrodynamic correlations; G1.1 a two-phase flow map; C2.9 audits DBT
# hydrodesulfurization kinetics with H2S inhibition in a differential reactor. This is a
# three-phase reactor along a bed: film transfer on both sides of the liquid, an inhibiting product
# that must leave the liquid, and the gas/oil ratio.

# %% [markdown]
# ## Reuse
#
# `model.TrickleBedFV(q, n)` takes a parameter dictionary (`model.model_params` builds the standard
# run): change the coefficients, the kinetics in `model.rate`, or remove a resistance with
# `q["inf"] = ("gl4",)`. The dictionary holds values, not correlations: `model_params` is for 370 C, 10 MPa and
# the pilot $G_L$, and it refuses a changed `T` without `kapp`. For another temperature, pressure or flow also
# give `uL`, `uG`, `kapp`, `H2`, `H4`, `c10` and the five film coefficients, and for another pressure `p20` as well
# (the inlet hydrogen pressure in MPa; 10 if it is not given). `u_gas_ideal` holds for 370 C and 10 MPa only. A product that inhibits can be limited by its own escape from the liquid:
# test the gas-liquid transfer of the inhibitor, not only of the reactants (Satterfield's criterion
# cannot see it). The rate law and its constants should not be imported into C2.9, whose H2S inhibition is a different rate
# form; eq 41 is empirical and is not G1.5's or G1.8's wetting model. Related: G1.9 (this page), C2.9,
# G1.8, G1.5, G1.7, G1.1.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

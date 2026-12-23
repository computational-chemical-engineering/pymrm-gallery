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
# title: "Methanol synthesis: Graaf's printed three-reaction rate law and the excess of water behind the paper's CO2 route to methanol"
# description: "Graaf, Stamhuis and Beenackers (1988) print a three-reaction LHHW rate law and argue from a spinning-basket reactor that methanol forms from both CO and CO2. The page recomputes the printed model in the paper's own perfectly mixed reactor, with and without the CO2 route and at the three runs of Table 6; the rate law is the importable kinetics of the methanol reactor page."
# categories: [sec:C, struct:S1, tier:T1, data:tier2, phase:gas-solid]
# date: 2026-12-09
# ---
#
# # Methanol synthesis: Graaf's printed three-reaction rate law and the excess of water behind the paper's CO2 route to methanol
#
# **Catalog ID:** `C2.4` · **Structures:** `S1` (steady perfectly mixed reactor, algebraic) · **Tier:** T1
#
# **The printed rate law of Graaf, Stamhuis and Beenackers (1988), model A3B2C3, put in the paper's own perfectly mixed
# reactor, gives the excess of water over the shift equilibrium from which the authors infer that methanol also forms
# directly from CO2.** Q2/Kp2 (CO times H2O over CO2 times H2 in the outlet gas, divided by its value at shift
# equilibrium; above 1 there is excess water) peaks at 1.24, 1.72 and 2.20 at 15, 30 and 50 bar, all at 499.3 K, and
# without the CO2 route it stays below 1 at every flow computed. The paper itself draws the model's lines through its
# runs; the page recomputes them from the printed constants. For the three runs from which the authors infer that both
# CO and CO2 form methanol (their Table 6), the model puts 51.4 to 51.9 % on the CO2 route against the paper's 56 to
# 61 %; three runs cannot settle this difference, because with the scatter of the paper's runs around the model any
# water-to-methanol ratio between 38 and 80 % would pass the page's test. The runs are plotted in the paper and not
# digitised here, so there is no run-by-run comparison and no new fit.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.11"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.4-graaf-methanol-synthesis"  # equals the page directory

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
# Imports. pymrm contributes newton (with NumJac) for the reactor and the equilibrium, find_roots for the crossings
# and matched points, and residual_check on every solve (model.py); the rate law is a closed form.
import re
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm import NewtonBreakdown
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import closed_form as cf
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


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
# Low-pressure methanol synthesis over Cu-Zn-Al catalysts runs three reactions of which only two are independent:
# CO hydrogenation (A), the shift written as CO2 + H2 -> CO + H2O (B) and CO2 hydrogenation (C = A + B). Which
# carbon oxide feeds the methanol was disputed in the 1980s (the paper's Table 1 lists the positions by author).
# Graaf et al. derived 48 dual-site rate models, discriminated among them on spinning-basket data at 15 to 50 bar
# and 210 to 245 C, and kept A3B2C3, whose rate law and constants (eqs 43-51) this page implements as an importable API
# (`model.py`), used by the methanol reactor page D3.3.
#
# Their argument for two routes rests on the same reactor: at some flows the outlet holds more water than the shift
# equilibrium allows (Fig. 3), and at three runs near shift equilibrium they split the methanol between CO and CO2
# (Table 6).
#
# **Source decision.** The paper read in full, from the page images, is G. H. Graaf, E. J. Stamhuis and
# A. A. C. M. Beenackers, *Chem. Eng. Sci.* **43**(12), 3185-3195 (1988), doi 10.1016/0009-2509(88)85127-3. It
# prints the rate law (eqs 43-45) and its constants (eqs 46-51, not a table), the reactor balances (eqs 39-40), the
# experimental conditions (Table 5), three runs near shift equilibrium (Table 6), model statistics (Tables 7, 8 and
# 10) and adsorption entropies (Table 9). The runs are only plotted: the ratio $Q_2/K_{p2}$ of feed 7 in Fig. 3, the
# methanol and water rates of feed 6 in Fig. 4, both with the model's lines, and the left side of eq 53 in Fig. 7. The
# constants per temperature are only in Figs 5 and 6. **The equilibrium constants are "taken from Graaf et al. (1986)" (p. 3188),
# which was not consulted**: the page uses the two-term forms that Vanden Bussche and Froment (1996, p. 5; page
# `C2.5`) quote from it, and checks $K_{p2}$ against the one value this paper prints (Table 6); $K_{p1}$ and $K_{p3}$ are not checked. The inputs of the fugacities
# (Soave-Redlich-Kwong in the paper) and the catalyst activity of the Fig. 3 lines are not printed. The paper's standard
# pressure is 1.013 bar (superscript o, p. 3194); the page's default leaves the quoted equilibrium forms in bar and gives the
# other reading beside it. Each is a page choice, labelled CHOSEN where it is used. Table 6
# prints no pressure, but its runs are the ones marked with an arrow in Fig. 3 (p. 3190), and the heights of those
# symbols (0.92, 1.08 and 1.00, read to about 0.01) match its $Q_2/K_{p2}$ (0.915, 1.088 and 0.995): row 1 was
# run at 15 bar (triangle), rows 2 and 3 at 30 bar (squares).
#
# **What is computed**, from the printed model in the paper's own reactor: R1 rebuilds the rate law and
# its anatomy, R2 the equilibrium, R3 the water overshoot of Fig. 3, R4 the methanol split of Table 6, R5 the
# adsorption entropies of Table 9, and R6 lists the misprints, one disagreement and what cannot be checked.

# %% [markdown]
# ## The published model
#
# Reactions (eqs 1-3, p. 3186): (A) CO + 2 H2 = CH3OH, (B) CO2 + H2 = CO + H2O, (C) CO2 + 3 H2 = CH3OH + H2O. Reaction
# B as written makes CO and H2O, so a positive $r_{B2}$ is the reverse shift; at the test conditions below it is
# negative (the forward shift runs). C = A + B, so $K^\circ_{p3} = K^\circ_{p1} K^\circ_{p2}$ (eq 26, p. 3188): three
# parallel kinetic routes, one thermodynamic link.
#
# Rate law of model A3B2C3 (eqs 43-45, p. 3192), fugacities $f_i$ in bar, rates in mol s$^{-1}$ kg$^{-1}$:
#
# $$r'_{\mathrm{CH_3OH},A3} = \frac{k'_{ps,A3} K_{CO}\,[f_{CO} f_{H_2}^{3/2} - f_{CH_3OH}/(f_{H_2}^{1/2} K^\circ_{p1})]}{D},\qquad
# r'_{\mathrm{H_2O},B2} = \frac{k'_{ps,B2} K_{CO_2}\,[f_{CO_2} f_{H_2} - f_{H_2O} f_{CO}/K^\circ_{p2}]}{D},$$
#
# $$r'_{\mathrm{CH_3OH},C3} = \frac{k'_{ps,C3} K_{CO_2}\,[f_{CO_2} f_{H_2}^{3/2} - f_{CH_3OH} f_{H_2O}/(f_{H_2}^{3/2} K^\circ_{p3})]}{D},\qquad
# D = (1 + K_{CO} f_{CO} + K_{CO_2} f_{CO_2})\,[f_{H_2}^{1/2} + (K_{H_2O}/K_{H_2}^{1/2}) f_{H_2O}].$$
#
# Constants (eqs 46-51): $k'_{ps,j} = A_j \exp(E_j/RT)$ with the printed numerators $E_j$ (negative for the three
# rate constants, positive for the three adsorption groups) and R from the Notation.
#
# **Anatomy** (the vocabulary of page `C1.1`; C1.1 exposes no generic anatomy function, so the link is a reading, not
# code):
#
# | factor | content | power | source |
# |---|---|---|---|
# | site-1 group | $1 + K_{CO} f_{CO} + K_{CO_2} f_{CO_2}$: CO and CO2 compete | 1 | eqs 43-45; p. 3187 |
# | site-2 group | $f_{H_2}^{1/2} + (K_{H_2O}/K_{H_2}^{1/2}) f_{H_2O}$: H2 dissociative, H2O | 1 | eq 42 drops the 1 (free sites 2 negligible) |
# | kinetic group | $k'_{ps,j} K_{CO}$ or $k'_{ps,j} K_{CO_2}$ | | $k'_{ps}$ contains $K_{H_2}$ (p. 3192) |
# | driving force | $f$-products $(1 - Q_j/K^\circ_{pj})$ | | eqs 43-45 |
#
# The paper states that the denominators of all rate expressions are identical (p. 3187). The perfectly mixed
# spinning basket (eqs 39-40, p. 3190) gives the rates from the outlet: $r'_{CH_3OH} = y_{CH_3OH}\,(\phi_v/W)\,p/(RT)$
# and the same for water, with $p$ and $T$ the conditions at which $\phi_v$ is measured (25 C and 1.013 bar,
# Notation).

# %% [markdown]
# ## Parameters and assumptions
#
# - Constants: eqs 46-51 as printed (one dictionary, `model.GRAAF1988`, built from the strings of the data file and
#   asserted equal to the typed one). Units of the pre-exponentials are not printed with the equations: they follow
#   from the dimensions of eqs 43-45 and agree with the axes of Figs 5 and 6.
# - Equilibrium: $\log_{10} K_{p3} = 3066/T - 10.592$ and $\log_{10} K_{p2} = -2073/T + 2.029$ as quoted by Vanden
#   Bussche and Froment (1996, p. 5) from Graaf et al. (1986), not consulted (the VB&F $K_3^*$ is $1/K_{p2}$);
#   $K_{p1} = K_{p3}/K_{p2}$ by eq 26.
# - **CHOSEN** F1: ideal-gas fugacities $f = y p$ (the paper uses SRK, with inputs not printed); allowance: Table 6's
#   $Q_2$ is matched at 0.95, 1 and 1.05 times its printed value.
# - **CHOSEN** E1/E2: the correlation's $K_{p1}$, $K_{p3}$ with fugacities in bar (E1, default, as VB&F and page
#   `C2.5`), or divided by $1.013^2$ (E2, the paper's standard pressure). $K_{p2}$ is the same in both. Both enter
#   every band.
# - **CHOSEN** activity 1 (Fig. 3's lines carry an activity correction "with respect to methanol" whose value is not
#   printed, nor whether it multiplies all three rates). For one factor on all three rates, by S2 below it moves only
#   the $\phi_v/W$ axis, so no height and no Table 6 result depends on it; the positions of maxima and crossings do. If
#   the factor multiplied only the methanol rates, the heights would move.
# - **CHOSEN** $\phi_v$ is the total outlet flow at 25 C and 1.013 bar (eq 39 as a balance needs it); this reading only
#   relabels the $\phi_v/W$ axis of the same reactor locus (as S2 does for a constant factor), so no height and no
#   Table 6 result depends on it either; the positions of maxima and crossings do.
# - **CHOSEN** test conditions TC and IC (below) and the Table 6 rule with $\sigma_S$ from Table 7. The pressures (15, 30
#   and 30 bar for rows 1 to 3) and the high-flow branch are read from Fig. 3: the three arrows lie right of the maxima of
#   the 15 and 30 bar lines.
#   Reasons: the C3 rule is that 0.95 times the smaller E1/E2 maximum must reach 1.10, outside the paper's
#   "within 10%" band (p. 3191) after the Q2 allowance; the C5 rule is $|z| < 2$ with
#   $\sigma_S$ built from Table 7's mean deviations combined as independent errors; PHI_WINDOW is 1e-5 to 6e-3 m3/(s kg),
#   Table 5's feed-7 range (1e-4 to 6e-3, Fig. 3) extended down to 1e-5 (CHOSEN, toward the small-flow limit of C4), and
#   the largest value of the no-CO2-route case over it sits at that extended low end (it is lower from 1e-4 up).
# - Validity: the paper fitted 210 to 245 C and 15 to 50 bar; nothing on this page goes outside it.

# %%
# Test conditions (page choices): TC = Table 5's middle temperature at 50 bar; IC = the window's 245 C corner.
TC = (499.3, 50.0, np.array([0.08, 0.10, 0.79, 0.02, 0.01]))     # T (K), p (bar), y (CO, CO2, H2, CH3OH, H2O)
IC = (518.15, 50.0, np.array([0.10, 0.04, 0.82, 0.03, 0.01]))
Q_FACTORS = (0.95, 1.0, 1.05)        # CHOSEN allowance for the SRK step not reproduced
STDS = ("bar", "atm")                # readings E1, E2
OVERSHOOT_BOUND, OVERSHOOT_SAFETY = 1.10, 0.95   # C3 rule, fixed in the plan before the run
Z_BOUND = 2.0                        # C5 rule: CONSISTENT if |z| < 2 at both band ends
S_GAS_TOL = 2.0                      # C6: J/(mol K), larger than every standard-state convention
PHI_WINDOW = (1e-5, 6e-3)            # m3/(s kg), Fig. 3's range extended to 1e-5 at the low end
K0 = M.GraafKinetics()
print(f"constants: {len(K0.par)}; TC {TC[0]} K, {TC[1]} bar; IC {IC[0]} K, {IC[1]} bar")

# %% [markdown]
# ## The data
#
# Five datasets of this page, all extracted from the page images of the paper (no figure or page image is
# reproduced; each has a sidecar): `graaf-1988-printed.csv` (eqs 46-51, Notation, Table 9 as printed strings),
# `graaf-1988-table5.csv` (conditions), `graaf-1988-table6.csv` (three runs near shift equilibrium),
# `graaf-1988-model-statistics.csv` (Tables 7, 8, 10) and `graaf-1988-fig3-readings.csv` (eye readings of the maxima
# and crossings of the Fig. 3 lines, an overlay labelled "figure reading", used in no claim). **No measured rate is
# used: the rates are only plotted (Fig. 4) and not digitised here.** Table 6 is used for its own arithmetic and as the target of the matched points; Table 7
# supplies the scatter $\sigma_S$; Table 9 is rechecked from eqs 49-50.
#
# Borrowed: the Shomate rows of CO and CO2 from page `C2.5`'s `nist-webbook-thermo.csv` (loaded, never retyped), as
# one of two routes to the gas entropy of Table 9. C2.5 uses those rows for heat capacities and flags only its H2O row
# (extrapolated below 500 K), which this page does not use; 500 K lies inside the CO and CO2 ranges.
#
# `check_values.csv` holds independent values of the page's quantities, computed from the paper's equations by a separate
# script (plain Python and scipy, no pymrm, no page code). The page's functions reproduce every row before the first claim.

# %%
PRINTED = load_data("graaf-1988-printed.csv", page=PAGE, dtype=str, keep_default_na=False)
TAB5 = load_data("graaf-1988-table5.csv", page=PAGE, dtype=str)
TAB6 = load_data("graaf-1988-table6.csv", page=PAGE, dtype=str)
STATS = load_data("graaf-1988-model-statistics.csv", page=PAGE, dtype=str, keep_default_na=False)
FIG3 = load_data("graaf-1988-fig3-readings.csv", page=PAGE)
C25 = "C2.5-vandenbussche-froment-methanol-co2-route"
SHOMATE = load_data("nist-webbook-thermo.csv", page=C25, dtype=str).set_index("species")
for f_ in ("graaf-1988-printed.csv", "graaf-1988-table5.csv", "graaf-1988-table6.csv",
           "graaf-1988-model-statistics.csv", "graaf-1988-fig3-readings.csv", "check_values.csv"):
    print(cite_data(load_meta(f_, page=PAGE)))
print(cite_data(load_meta("nist-webbook-thermo.csv", page=C25)))

PR = dict(zip(PRINTED["item"], PRINTED["printed"]))
assert M.from_table(PRINTED) == M.GRAAF1988, "typed constants differ from the printed strings"
assert float(PR["R"]) == M.R_GAS and np.isclose(float(PR["phi_v_reference_p"]) * 1e5, M.P0_PHI, rtol=1e-15)
assert np.isclose(float(PR["phi_v_reference_T"]) + 273.15, M.T0_PHI, rtol=1e-15)
F7 = TAB5[TAB5["feed"] == "7"].iloc[0]
FEED7 = np.array([float(F7["y_CO"]), float(F7["y_CO2"]), float(F7["y_H2"]), 0.0, 0.0])
T7 = float(F7["T_K"])
PRESSURES = tuple(float(s) for s in F7["p_bar"].split(","))
KP2_PRINTED = TAB6["Kp2_1e3"].iloc[0]
assert (TAB6["Kp2_1e3"] == KP2_PRINTED).all()
KB2_PM = PRINTED.set_index("item").loc["A_kps_B2", "pm_printed"]     # eq 47's +- on the pre-exponential
T7_ROW = STATS[(STATS["table"] == "7")].set_index("model")
ACT8 = STATS[(STATS["table"] == "8") & (STATS["model"] == "A3B2C3")].iloc[0]
ACT_METHANOL = float(ACT8["activity_methanol"].split("+-")[0])
print(f"feed 7: y = {FEED7[:3]}, T = {T7} K, p = {PRESSURES} bar; Table 6: {len(TAB6)} rows, 1e3 Kp2 printed {KP2_PRINTED}")

# %% [markdown]
# ## PyMRM implementation
#
# `model.py` holds the D3.3 interface: `GraafKinetics` (rates, species rates, approach to equilibrium, `edited` for one
# constant), `equilibrium_constants` and `fugacities_ideal`. The page-only `SpinningBasket` solves the steady perfectly
# mixed reactor of eqs 39-40 for the three extents $z_j = W r_j/F_\mathrm{out}$ (moles per mole of outlet):
# the outlet is $y = (1 + 2(z_A + z_C))\,y_\mathrm{in} + \nu z$ and the residual $z - (W/F_\mathrm{out})\,r(y p)$,
# with $F_\mathrm{out}/W = p_0 (\phi_v/W)/(R T_0)$. Each solve is a `pymrm.newton` on the extents scaled to order one
# (divided by 0.1, pitfall P7), with `NumJac((3,))` (dense is right for a pointwise system of three unknowns, P3),
# `success` checked, `NewtonBreakdown` caught and re-raised as an error, and `residual_check` (backward error below
# 1e-10) on every solution; solutions are continued in $\ln(\phi_v/W)$ from $8\times10^{-3}$ down. The Fig. 3 maximum
# is a bounded maximisation refined from a 60-point scan of the window; the crossings of 1 and the Table 6 matched
# points are roots by `find_roots` (the crossings: exactly one, or an error; the matched points: at most one, else an error). `equilibrium_composition` solves the A and B equilibria
# in their two extents with `newton` and `NumJac((2,))`. There is no discretised model, hence no convergence study.
#
# Second routes (`closed_form.py`): the rate law in factored form; the equilibrium with the
# shift solved in closed form and one root search; the maximum as the root of $d(Q_2/K_{p2})/d\ln\phi$ by implicit
# differentiation (complex step); each matched point as one Newton solve in the extents and $\ln\phi$ together; the
# gas entropy by Shomate and by the rigid-rotor harmonic-oscillator model.
# The power form of $K_{p2}$ is the same formula written differently: an identity check, not a second route.

# %%
def study_rates(kin=K0, chk=None):
    """C8: rates at TC and IC, the sign of r_B2; S3: printed against factored form."""
    out, gaps = {}, []
    for tag, (T, p, y) in (("TC", TC), ("IC", IC)):
        f = M.fugacities_ideal(y, p)
        r = kin.rates(f, T)
        gaps.append(float(np.max(np.abs(cf.rates_factored(kin, f, T) / r - 1.0))))
        for j, nm in enumerate(("rA3", "rB2", "rC3")):
            out[f"c8_{nm}_{tag}"] = float(r[j])
    vals = [out["c8_rB2_TC"], out["c8_rB2_IC"]]
    out["c8_rB2_negative"] = int(sum(v < 0 for v in vals))
    out["c8_rB2_negative__margin"] = float(min(abs(v) for v in vals))
    out["s3_factored_gap"] = max(gaps)
    if chk is not None:
        for T in (483.5, 499.3, 516.7):
            c = kin.constants(T)
            for k, nm in (("k_A3", "kA3"), ("k_B2", "kB2"), ("k_C3", "kC3"), ("K_CO", "KCO"), ("K_CO2", "KCO2"),
                          ("K_H2O_sqrtK_H2", "KW")):
                chk[f"R1_{nm}_T{T}"] = c[k]
        T, p, y = TC
        f = M.fugacities_ideal(y, p)
        for j, nm in enumerate(("rA3", "rB2", "rC3")):
            chk[f"R1_{nm}_TC"] = out[f"c8_{nm}_TC"]
            chk[f"R1_{nm}_IC_T518.15_p50"] = out[f"c8_{nm}_IC"]
        for sp, v in zip(M.SPECIES, kin.species_rates(f, T)):
            chk[f"R1_r_{sp}_TC"] = v
        c = kin.constants(T)
        chk["R1_site1_TC"] = 1 + c["K_CO"] * f[0] + c["K_CO2"] * f[1]
        chk["R1_site2_TC"] = np.sqrt(f[2]) + c["K_H2O_sqrtK_H2"] * f[4]
        for nm, v in zip(("QA_over_Kp1", "QB_over_Kp2", "QC_over_Kp3"), kin.approach(f, T)):
            chk[f"R1_{nm}_TC"] = v
        chk["R1_model_count_table4"] = 4 * 2 * 6          # Table 4: 4 x 2 x 6 rate-determining-step choices
        assert chk["R1_model_count_table4"] == int(PR["N_models"])
    return out


def study_equilibrium(eq=M.EQUIL_VBF, kp3_rule="product", eq_newton=None, chk=None):
    """C1 (Kp2 against Table 6) and C2 (common equilibrium of feed 7), S1 (rates vanish there)."""
    kin = replace(K0, eq=eq)
    kin_n = kin if eq_newton is None else replace(K0, eq=eq_newton)
    kp1, kp2, kp3 = kin.equilibrium(T7)
    out = {"c1_1e3Kp2": 1e3 * kp2, "c1_Kp2_halfunits": cf.half_units(KP2_PRINTED, 1e3 * kp2),
           "s1_Kp2_power_gap": abs(cf.kp_power_form(T7, eq["Kp2"]) / kp2 - 1.0)}
    gaps, qgaps, vanish = [], [], []
    for p in (15.0, 50.0):
        try:
            y1, xa, xb = cf.equilibrium_route1(FEED7, T7, p, kin)
            y2, _ = M.equilibrium_composition(FEED7, T7, p, kin_n)
        except (RuntimeError, ValueError):
            return out                                 # no equilibrium under this defect: C1 values only
        gaps.append(float(np.max(np.abs(y2 / y1 - 1.0))))
        fe = y1 * p
        q3 = fe[3] * fe[4] / (fe[1] * fe[2] ** 3)
        k3 = kp1 * kp2 if kp3_rule == "product" else kp1 / kp2       # eq 26, or the defect Kp3 = Kp1/Kp2
        qgaps.append(abs(q3 / k3 - 1.0))
        fwd = kin.rates(np.array([fe[0], fe[1], fe[2], 0.0, 0.0]), T7)
        vanish.append(float(np.max(np.abs(kin.rates(fe, T7) / fwd))))
        out[f"c2_yeq_CH3OH_p{p:g}"] = y1[3]
        if p == 50.0:
            out["c2_yeq_H2O_p50"] = y1[4]
        if chk is not None:
            for sp, v in zip(M.SPECIES, y1):
                chk[f"R2_yeq_{sp}_feed7_T499.3_p{p:g}"] = v
            chk[f"R2_QC_over_Kp3_at_AB_eq_p{p:g}"] = q3 / kp3
            chk[f"BRK_R2_QC_over_Kp3_ratio_rule_p{p:g}"] = q3 / (kp1 / kp2)
    out["c2_route_gap"] = max(gaps)
    out["c2_Q3_gap"] = max(qgaps)
    out["s1_rates_vanish"] = max(vanish)
    out["c2_yeq_CH3OH_p50_E2"] = cf.equilibrium_route1(FEED7, T7, 50.0, replace(kin, std="atm"))[0][3]
    if chk is not None:
        for T in (483.5, 499.3, 516.7):
            for nm, v in zip(("Kp1", "Kp2", "Kp3"), kin.equilibrium(T)):
                chk[f"R2_{nm}_T{T}"] = v
        chk["R2_log10Kp1_slope"] = eq["Kp3"][0] - eq["Kp2"][0]
        chk["R2_log10Kp1_icpt"] = eq["Kp3"][1] - eq["Kp2"][1]
        chk["R2_1e3Kp2_T499.3"] = out["c1_1e3Kp2"]
        chk["R2_1e3Kp2_T499.3_halfunits"] = out["c1_Kp2_halfunits"]
        chk["R2_yeq_CH3OH_feed7_T499.3_p50_stdatm"] = out["c2_yeq_CH3OH_p50_E2"]
    return out


KEEP = {}     # (p, std) -> (basket, peak) of the undefected model, reused by Table 6


def study_fig3(kin=K0, deriv_std=None, chk=None, keep=None):
    """C3: the Fig. 3 maximum of Q2/Kp2 at each pressure and reading, its second route, the crossing of 1."""
    out, gaps = {}, []
    for p in PRESSURES:
        for std in STDS:
            sb = M.SpinningBasket(replace(kin, std=std), FEED7, T7, p)
            pk = sb.peak_ratio(*PHI_WINDOW)
            tag = f"p{p:g}" + ("" if std == "bar" else "_E2")
            out[f"c3_peak_{tag}"] = pk["value"]
            try:
                cross = sb.crossing(pk["phi"])
            except RuntimeError:
                cross = float("nan")                      # no crossing of 1 on the high-flow branch
            sbd = sb if deriv_std in (None, std) else M.SpinningBasket(replace(kin, std=deriv_std), FEED7, T7, p)
            try:
                phd, vd = cf.peak_by_derivative(sbd, pk["bracket"])
                gaps.append(abs(vd / pk["value"] - 1.0))
            except RuntimeError:
                phd, vd = float("nan"), float("nan")      # no interior maximum: no derivative root
            if std == "bar":
                out[f"c3_peak_phi_p{p:g}"] = pk["phi"]
                out[f"c3_cross_p{p:g}"] = cross
            if keep is not None:
                keep[(p, std)] = (sb, pk)
            if chk is not None:
                ctag = f"p{p:g}" + ("" if std == "bar" else "_stdatm")
                chk[f"R3_peak_ratio_{ctag}"] = pk["value"]
                chk[f"R3_peak_phiW_{ctag}"] = pk["phi"]
                chk[f"R3_phiW_ratio1_{ctag}"] = cross
                if std == "bar":
                    for ph in (1e-3, 3e-3):
                        _, y, r = sb.state(ph)
                        chk[f"R3_yCH3OH_p{p:g}_phiW{ph:g}"] = y[3]
                        chk[f"R3_yH2O_p{p:g}_phiW{ph:g}"] = y[4]
                        chk[f"R3_rCH3OH_p{p:g}_phiW{ph:g}"] = r[0] + r[2]
                        chk[f"R3_rH2O_p{p:g}_phiW{ph:g}"] = r[1] + r[2]
    vals = [OVERSHOOT_SAFETY * min(out[f"c3_peak_p{p:g}"], out[f"c3_peak_p{p:g}_E2"]) for p in PRESSURES]
    out["c3_overshoot_count"] = int(sum(v >= OVERSHOOT_BOUND for v in vals))
    out["c3_overshoot_count__margin"] = float(min(abs(v - OVERSHOOT_BOUND) for v in vals) / OVERSHOOT_BOUND)
    out["c3_route_gap"] = max(gaps) if gaps else float("nan")
    return out


def study_no_route_c(factor=0.0, chk=None):
    """C3 converse: Q2/Kp2 over the window with k_C3 scaled by ``factor`` (0: no CO2 route); its supremum."""
    out, sups = {}, []
    for p in PRESSURES:
        sb = M.SpinningBasket(K0.edited("k_C3", A=K0.par["k_C3"][0] * factor), FEED7, T7, p)
        xs = np.linspace(np.log(PHI_WINDOW[0]), np.log(PHI_WINDOW[1]), 40)
        v = np.array([sb.ratio(float(np.exp(x))) for x in xs])
        falls = bool(np.all(np.diff(v) < 0))
        sups.append(v[0] if falls else sb.peak_ratio(*PHI_WINDOW)["value"])   # falls: the supremum is the low end
        out[f"c3_noC_falls_p{p:g}"] = falls
        if chk is not None:
            assert falls
            chk[f"BRK_R3_max_ratio_noC_p{p:g}"] = v[0]
    out["c3_noC_sup_max"] = max(sups)
    return out


def study_no_route_a(factor=1e-12):
    """C3: the maximum of Q2/Kp2 at each pressure with k_A3 (the CO route) scaled by ``factor``.

    The default stands for no CO route: an exact zero leaves the extent of route A at round-off (1e-30), which the
    componentwise backward-error check of the solver rejects; at 1e-12 the maxima differ from it by under 1e-8.
    """
    out = {}
    for p in PRESSURES:
        sb = M.SpinningBasket(K0.edited("k_A3", A=K0.par["k_A3"][0] * factor), FEED7, T7, p)
        out[f"c3_noA_peak_p{p:g}"] = sb.peak_ratio(*PHI_WINDOW)["value"]
    return out


def study_kb2_interval(share=1.0, kin=K0):
    """The 50 bar maximum of Q2/Kp2 at both ends of eq 47's printed interval of the k_B2 pre-exponential (E1).

    ``share`` scales the printed half-width.
    """
    a0, pm = kin.par["k_B2"][0], share * float(KB2_PM)
    return {f"c3_kB2{end}_peak_p50": M.SpinningBasket(kin.edited("k_B2", A=a0 + sg * pm), FEED7, T7, 50.0)
            .peak_ratio(*PHI_WINDOW)["value"] for end, sg in (("lo", -1.0), ("hi", 1.0))}


def study_limit(kin_cstr=K0, kin_ref=K0, ratio=2.0, phi0=1e-6, chk=None):
    """C4: the small-flow limit at 50 bar: the outlet methanol approaches the route-1 equilibrium, first order."""
    yeq = cf.equilibrium_route1(FEED7, T7, 50.0, kin_ref)[0]
    sb = M.SpinningBasket(kin_cstr, FEED7, T7, 50.0)
    phis = [phi0 / ratio ** k for k in range(5)]
    g = [sb.state(ph)[1][3] - yeq[3] for ph in phis]
    orders = [np.log2((g[k] - g[k + 1]) / (g[k + 1] - g[k + 2])) for k in range(3)]   # ladder ratio 2
    lim = (g[2] - 6.0 * g[3] + 8.0 * g[4]) / 3.0      # three-level Richardson for g = L + a phi + b phi^2, ratio 2
    if chk is not None:
        for ph, gk in zip(phis, g):
            chk[f"R3_gap_yCH3OH_to_eq_p50_phiW{ph:.6g}"] = gk
        for k, o in enumerate(orders):
            chk[f"R3_order_small_flow_{k}"] = o
    return {"c4_order_min": min(orders), "c4_order_max": max(orders), "c4_limit_gap": abs(lim),
            "_gaps": g, "_orders": orders}


# %% [markdown]
# ## Results
#
# ### R1 and R2: the rate law and the equilibrium

# %%
CHK = {}
R1 = study_rates(chk=CHK)
R2 = study_equilibrium(chk=CHK)
# defects used by the break table below; two of them are also check rows
EQ_INV = {"Kp3": M.EQUIL_VBF["Kp3"], "Kp2": (-M.EQUIL_VBF["Kp2"][0], -M.EQUIL_VBF["Kp2"][1])}   # VB&F's K3* = 1/Kp2
EQ_I2028 = {"Kp3": M.EQUIL_VBF["Kp3"], "Kp2": (M.EQUIL_VBF["Kp2"][0], 2.028)}
EQ_S3067 = {"Kp3": (3067.0, M.EQUIL_VBF["Kp3"][1]), "Kp2": M.EQUIL_VBF["Kp2"]}
EQ_IRREV = {"Kp3": M.EQUIL_VBF["Kp3"], "Kp2": (0.0, 30.0)}      # Kp2 = 1e30, with Kp1 = Kp3/Kp2 driven to zero as well
with np.errstate(invalid="ignore", divide="ignore"):     # the inverted constant leaves the shift without a root
    CHK["BRK_R2_1e3_inverse_Kp2_T499.3"] = study_equilibrium(eq=EQ_INV)["c1_1e3Kp2"]
CHK["BRK_R2_1e3Kp2_icpt2.028_halfunits"] = study_equilibrium(eq=EQ_I2028)["c1_Kp2_halfunits"]
T, p, y = TC
f_tc = M.fugacities_ideal(y, p)
print(f"TC ({T} K, {p} bar): r_A3 = {R1['c8_rA3_TC']:.4e}, r_B2 = {R1['c8_rB2_TC']:.4e}, r_C3 = {R1['c8_rC3_TC']:.4e} mol/(s kg); "
      f"Q/Kp = {np.array2string(K0.approach(f_tc, T), precision=4)}")
print(f"IC ({IC[0]} K, {IC[1]} bar): r_A3 = {R1['c8_rA3_IC']:.4e}, r_B2 = {R1['c8_rB2_IC']:.4e}, r_C3 = {R1['c8_rC3_IC']:.4e} mol/(s kg)")
say("At both test conditions $r_{B2}$ is negative (<<n:d>> of 2): the shift runs forward, making CO2 and H2 from CO and "
    "water. The printed and the factored forms of eqs 43-45 agree to <<fg:.1e>> (S3, an identity). "
    "With the quoted correlation, $10^3 K_{p2}(499.3\\,\\mathrm{K})$ = <<k2:.4f>> against the printed <<kp>> of Table 6: "
    "<<hu:.3f>> half-units of its last digit (C1, AGREE at most 1; margin <<mg:.3f>>). At the A and B equilibrium of "
    "feed 7 at 15 and 50 bar, $Q_3/K_{p3} - 1$ is at most <<q3:.1e>> and the three rates are at most <<rv:.1e>> of their "
    "forward terms (eq 26, S1); the two equilibrium routes agree to <<rg:.1e>>. Equilibrium methanol at 50 bar: "
    "<<y50:.4f>> (E1) and <<y50a:.4f>> (E2).",
    n=R1["c8_rB2_negative"], fg=R1["s3_factored_gap"], k2=R2["c1_1e3Kp2"], kp=KP2_PRINTED,
    hu=R2["c1_Kp2_halfunits"], mg=1 - R2["c1_Kp2_halfunits"], q3=R2["c2_Q3_gap"], rv=R2["s1_rates_vanish"],
    rg=R2["c2_route_gap"], y50=R2["c2_yeq_CH3OH_p50"], y50a=R2["c2_yeq_CH3OH_p50_E2"])

# %%
TT = np.linspace(483.5, 516.7, 30)
fig, ax = plt.subplots(figsize=(6.4, 4.0))
for k, (a_, e_) in M.GRAAF1988.items():
    ax.semilogy(1000 / TT, [K0.constants(t)[k] for t in TT], label=k)
ax.set_xlabel("1000/T (1/K)")
ax.set_ylabel("constant (units of each, see model.py)")
ax.set_title("Eqs 46-51 over Table 5's temperatures (no data on this plot)")
ax.legend(fontsize=8, ncol=2)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### R3: the water overshoot of Fig. 3 in the paper's reactor
#
# Feed 7 at 499.3 K (Table 5), 15, 30 and 50 bar, $\phi_v/W$ from 1e-5 to 6e-3 m3/(s kg), activity 1 (CHOSEN). A steady
# perfectly mixed reactor fed without water (feed 7, like every feed of Table 5) has the outlet water $W (r_B + r_C)/F_\mathrm{out}$
# with the rates at the outlet; with route B alone ($k_{C3} = 0$) it is positive only while $Q_2 < K_{p2}$, so $Q_2/K_{p2} > 1$ needs route C. The paper's own words (p. 3190): "more water is formed than is
# predicted thermodynamically", explained by "a second water-yielding reaction". The lines of Fig. 3 are this model,
# corrected for the catalyst activity (caption, p. 3190), and the authors call the agreement with their runs good (p. 3191);
# this section recomputes the lines from the printed constants and adds the same reactor without route C.

# %%
R3 = study_fig3(chk=CHK, keep=KEEP)
R3.update(study_no_route_c(chk=CHK))
R3.update(study_no_route_a())
R3.update(study_kb2_interval())
R4 = study_limit(chk=CHK)
# S2: a common positive factor of the three rates leaves the reactor locus unchanged
sb_kw = M.SpinningBasket(K0.edited("K_H2O_sqrtK_H2", A=10 * K0.par["K_H2O_sqrtK_H2"][0]), FEED7, T7, 30.0)
pk_kw = sb_kw.peak_ratio(*PHI_WINDOW)
CHK["R3_peak_ratio_p30_KWx10"] = pk_kw["value"]
S2_KW_GAP = abs(pk_kw["value"] / R3["c3_peak_p30"] - 1.0)
sb_a = M.SpinningBasket(replace(K0, activity=1.6), FEED7, T7, 30.0)
y_a = sb_a.state(2e-3)[1]
CHK["R3_yCH3OH_p30_act1.6_phiW0.002"] = y_a[3]
S2_ACT_GAP = float(np.max(np.abs(y_a - KEEP[(30.0, "bar")][0].state(2e-3 / 1.6)[1])))
# S3: eq 39 holds at every reactor solution of the undefected sweeps (checked at the scan nodes)
S3_EQ39 = 0.0
for (p_, std_), (sb_, pk_) in KEEP.items():
    for ph in np.geomspace(*PHI_WINDOW, 12):
        _, y_, r_ = sb_.state(ph)
        S3_EQ39 = max(S3_EQ39, abs(y_[3] * ph * M.P0_PHI / (M.R_GAS * M.T0_PHI) / (r_[0] + r_[2]) - 1.0),
                      abs(y_[4] * ph * M.P0_PHI / (M.R_GAS * M.T0_PHI) / (r_[1] + r_[2]) - 1.0))
rows3 = [(f"{p:g}", R3[f"c3_peak_p{p:g}"], R3[f"c3_peak_p{p:g}_E2"], 1e3 * R3[f"c3_peak_phi_p{p:g}"],
          1e3 * R3[f"c3_cross_p{p:g}"]) for p in PRESSURES]
print(pd.DataFrame(rows3, columns=["p (bar)", "peak Q2/Kp2 (E1)", "peak (E2)", "1e3 phi at peak", "1e3 phi at Q2/Kp2 = 1"]).to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(7.0, 4.4))
colors = {15.0: "C2", 30.0: "C1", 50.0: "C0"}
phis = np.geomspace(*PHI_WINDOW, 80)
for p in PRESSURES:
    for std, ls in (("bar", "-"), ("atm", "--")):
        sb_, pk_ = KEEP[(p, std)]
        ax.plot(1e3 * phis, [sb_.ratio(ph) for ph in phis], ls, color=colors[p],
                label=f"{p:g} bar, model ({'E1' if std == 'bar' else 'E2'})")
    sb0 = M.SpinningBasket(K0.edited("k_C3", A=0.0), FEED7, T7, p)
    ax.plot(1e3 * phis, [sb0.ratio(ph) for ph in phis], ":", color=colors[p], lw=1)
    rd = FIG3[(FIG3["pressure_bar"] == p)]
    ax.errorbar(rd["phi_v_over_W_1e3"], rd["ratio"], xerr=rd["reading_error_phi_1e3"], yerr=rd["reading_error_ratio"],
                fmt="o", mfc="none", color=colors[p], label=f"{p:g} bar, figure reading" if len(rd) else None)
ax.axhline(1.0, color="k", lw=0.8)
ax.set_xlabel(r"$10^3\,\phi_v/W$ (m$^3$ s$^{-1}$ kg$^{-1}$)")
ax.set_ylabel(r"$Q_2/K_{p2}$")
ax.set_title("Feed 7, 499.3 K: dotted lines without the CO2 route (k_C3 = 0)")
ax.legend(fontsize=7, ncol=2)
plt.tight_layout()
plt.show()

# %%
say("**The printed model reproduces the overshoot.** The maximum of $Q_2/K_{p2}$ is <<a:.3f>>, <<b:.3f>> and <<c:.3f>> "
    "at 15, 30 and 50 bar (E1; E2 <<a2:.3f>>, <<b2:.3f>>, <<c2:.3f>>); <<n:d>> of 3 pressures keep it at least <<bd:.2f>> "
    "after multiplying the smaller reading by <<sf:.2f>> (C3; smallest relative margin <<m:.3f>>). The maximisation and "
    "the derivative root agree to <<rg:.1e>>. Without the CO2 route ($k'_{ps,C3}$ = 0) the ratio falls monotonically "
    "over the scanned points of the window at every pressure and its largest value, at the lowest flow computed (1e-5 m3/(s kg)), is <<s0:.3f>>: below 1, as the "
    "argument requires. Without the CO route instead ($k'_{ps,A3}$ at 1e-12 of its printed value, zero in effect) the maxima are higher, <<na:.2f>>, <<nb:.2f>> and <<nc:.2f>>, so the "
    "excess of water says nothing about the CO route. The eye-read maxima of the Fig. 3 lines (figure reading, outside every claim) are "
    "<<fa:.2f>>, <<fb:.2f>> and <<fc:.3f>>. The position of the maximum and of the crossing of 1 depend on the catalyst "
    "activity, which is not printed (S2, for one factor on all three rates), so only the heights are compared. The crossings of 1 "
    "read from the Fig. 3 lines lie at <<x30:.2f>> (30 bar) and <<x15:.2f>> (15 bar) times the model's flow, which one activity of "
    "that size on all three rates would give.",
    **{f"x{p:g}": 1e-3 * FIG3[(FIG3.pressure_bar == p) & (FIG3.quantity == "line crossing of 1.0")].phi_v_over_W_1e3.iloc[0]
       / R3[f"c3_cross_p{p:g}"] for p in (15.0, 30.0)},
    a=R3["c3_peak_p15"], b=R3["c3_peak_p30"], c=R3["c3_peak_p50"], a2=R3["c3_peak_p15_E2"],
    b2=R3["c3_peak_p30_E2"], c2=R3["c3_peak_p50_E2"], n=R3["c3_overshoot_count"], bd=OVERSHOOT_BOUND,
    sf=OVERSHOOT_SAFETY, m=R3["c3_overshoot_count__margin"], rg=R3["c3_route_gap"], s0=R3["c3_noC_sup_max"],
    na=R3["c3_noA_peak_p15"], nb=R3["c3_noA_peak_p30"], nc=R3["c3_noA_peak_p50"],
    fa=FIG3[(FIG3.pressure_bar == 15) & (FIG3.quantity == "line maximum")].ratio.iloc[0],
    fb=FIG3[(FIG3.pressure_bar == 30) & (FIG3.quantity == "line maximum")].ratio.iloc[0],
    fc=FIG3[(FIG3.pressure_bar == 50) & (FIG3.quantity == "line maximum")].ratio.iloc[0])
say("**Small-flow limit (C4).** At 50 bar the outlet methanol approaches the equilibrium (the first of the two computations of R2) as "
    "$\\phi_v/W \\to 0$: on the ladder $\\phi_v/W = 10^{-6}/2^k$, $k = 0..4$, the gaps are <<g0:.3e>> to <<g4:.3e>>, "
    "the observed orders <<o0:.5f>>, <<o1:.5f>>, <<o2:.5f>> (first order, a linear approach) and the three-level "
    "extrapolated gap (Richardson in $\\phi$ and $\\phi^2$) to the equilibrium is below 1e-10 (here <<L:.1e>>). The "
    "extrapolation formula is the one rule not fixed in the plan before the run: the planned Aitken extrapolation "
    "missed the 1e-10 bound and was replaced by the three-level Richardson form.",
    g0=R4["_gaps"][0], g4=R4["_gaps"][4], o0=R4["_orders"][0], o1=R4["_orders"][1], o2=R4["_orders"][2],
    L=R4["c4_limit_gap"])
say("**The printed interval of $k'_{ps,B2}$.** Eq 47 prints the pre-exponential with an interval of <<w:.0%>>, at the 99 % level "
    "and for one parameter at a time (eq 52, p. 3192). At its two ends the 50 bar maximum of $Q_2/K_{p2}$ is <<lo:.2f>> (low "
    "end) and <<hi:.2f>> (high end), with the other constants as printed.",
    w=float(KB2_PM) / K0.par["k_B2"][0], lo=R3["c3_kB2lo_peak_p50"], hi=R3["c3_kB2hi_peak_p50"])

# %% [markdown]
# ### R4: the methanol split of Table 6
#
# Table 6 (p. 3191) prints three feed-7 runs near shift equilibrium with $Q_2$, $y_\mathrm{CH_3OH}$, $y_\mathrm{H_2O}$ and
# the percentages of methanol from CO and CO2. The table prints no pressure; the arrows of Fig. 3 give it (15 bar for row 1,
# 30 bar for rows 2 and 3, see Background). The authors' reasoning (p. 3190): at
# shift equilibrium all water comes from route C, so the CO2 share is $S = 100\,y_\mathrm{H_2O}/y_\mathrm{CH_3OH}$. The
# model is put at the same $Q_2$ and the row's pressure, on the high-flow branch (the arrows lie right of the maxima), at every
# standard-state reading and $Q_2$ factor, and its $S_\mathrm{op} = 100\,y_\mathrm{H_2O}/y_\mathrm{CH_3OH}$ is compared with
# $S_\mathrm{meas}$ through $e = S_\mathrm{op}/S_\mathrm{meas} - 1$. The one-sample statistic over the three rows is
# $z = \bar e \sqrt{3}/\sigma_S$ with $\sigma_S = \sqrt{\pi/2}\,\sqrt{0.242^2 + 0.064^2}$ (Table 7's mean deviations of
# the water and methanol rates of A3B2C3, read as mean absolute relative deviations: CHOSEN), evaluated at the band's
# per-row minima and at its maxima. The model's true route split $S_\mathrm{true} = 100\,r_C/(r_A + r_C)$ is shown
# beside it.

# %%
def study_tab6_arith(s_def="ratio", q_tol=0.10, chk=None):
    """C7: Table 6's own arithmetic, S from the printed y and Q2 against the printed Kp2."""
    out, within, qv = {}, [], []
    for j, row in enumerate(TAB6.itertuples(), start=1):
        ym, yw = float(row.y_CH3OH), float(row.y_H2O)
        s = 100 * yw / ym if s_def == "ratio" else 100 * yw / (ym + yw)
        # allowance: half a unit of the printed % plus the half-units of both y propagated
        hu_m, hu_w = (0.5 * 10.0 ** -len(v.split(".")[1]) for v in (row.y_CH3OH, row.y_H2O))
        allow = 0.5 + s * (hu_w / yw + hu_m / ym)
        out[f"c7_S_row{j}"] = s
        within.append((s - float(row.pct_CH3OH_from_CO2)) / allow)
        qv.append(abs(float(row.Q2_1e3) / float(KP2_PRINTED) - 1.0))
        if chk is not None:
            chk[f"R4_tab6_S_from_y_row{j}"] = s
            chk[f"R4_tab6_S_minus_printed_over_allow_row{j}"] = within[-1]
            chk[f"R4_tab6_Q_over_Kp2printed_row{j}"] = float(row.Q2_1e3) / float(KP2_PRINTED)
            chk[f"BRK_R4_tab6_S_as_yW_over_sum_row{j}"] = 100 * yw / (ym + yw)
            assert int(row.pct_CH3OH_from_CO) + int(row.pct_CH3OH_from_CO2) == 100
    out["c7_S_within"] = int(sum(abs(w) <= 1.0 for w in within))
    out["c7_S_within__margin"] = float(min(abs(1.0 - abs(w)) for w in within))
    out["c7_Q_within"] = int(sum(v <= q_tol for v in qv))
    out["c7_Q_within__margin"] = float(min(abs(v - q_tol) for v in qv))
    if chk is not None:
        chk["R4_tab6_max_abs_Q_over_Kp2_minus1"] = max(qv)
    return out


def sigma_s(model="A3B2C3"):
    """sqrt(pi/2) times the root sum of squares of Table 7's water and methanol deviations (fractions)."""
    r = T7_ROW.loc[model]
    return float(np.sqrt(np.pi / 2) * np.hypot(float(r["r_H2O_dev_pct"]) / 100, float(r["r_CH3OH_dev_pct"]) / 100))


ARROW_P = {1: (15.0,), 2: (30.0,), 3: (30.0,)}         # Table 6 row -> bar, from the arrows of Fig. 3 (p. 3190)
ALL_P = {j: PRESSURES for j in ARROW_P}                 # every row at 15, 30 and 50 bar: check values only


def study_band(kin=K0, sigma_row="A3B2C3", newton_std=None, pressures=ARROW_P, chk=None):
    """C5: the model's S at matched Q2 over {E1, E2} x {Q factors} at each row's pressure; the z statistic, its verdict."""
    sig = sigma_s(sigma_row)
    band, gaps = {}, []
    for (p, std) in [(p, s) for p in PRESSURES for s in STDS]:
        if not any(p in ps for ps in pressures.values()):
            continue
        if kin is K0:
            sb, pk = KEEP[(p, std)]
        else:
            sb = M.SpinningBasket(replace(kin, std=std), FEED7, T7, p)
            pk = sb.peak_ratio(*PHI_WINDOW)
        for j, row in enumerate(TAB6.itertuples(), start=1):
            if p not in pressures[j]:
                continue
            ym, yw = float(row.y_CH3OH), float(row.y_H2O)
            s_meas = 100 * yw / ym
            for qf in Q_FACTORS:
                q = 1e-3 * float(row.Q2_1e3) * qf
                ph = sb.matched_point(q, pk["phi"])
                if ph is None:
                    continue                                   # target above this reading's maximum: no match
                _, y, r = sb.state(ph)
                rec = dict(p=p, std=std, qf=qf, ph=ph, e=(100 * y[4] / y[3]) / s_meas - 1, s_op=100 * y[4] / y[3],
                           s_true=100 * r[2] / (r[0] + r[2]), eM=y[3] / ym - 1, eW=y[4] / yw - 1, yM=y[3], yW=y[4])
                band.setdefault(j, []).append(rec)
                if std == "bar" and qf == 1.0:
                    sbn = sb if newton_std is None else M.SpinningBasket(replace(kin, std=newton_std), FEED7, T7, p)
                    gaps.append(abs(cf.matched_point_newton(sbn, q, ph) / ph - 1.0))
    lo = [min(r["e"] for r in band[j]) for j in sorted(band)]
    hi = [max(r["e"] for r in band[j]) for j in sorted(band)]
    z_lo, z_hi = np.mean(lo) * np.sqrt(len(lo)) / sig, np.mean(hi) * np.sqrt(len(hi)) / sig
    za = (abs(z_lo), abs(z_hi))
    verdict = "CONSISTENT" if max(za) < Z_BOUND else ("DIFFERENT" if min(za) >= Z_BOUND else "UNDECIDED")
    allr = [r for j in band for r in band[j]]
    out = {"c5_sigma_S": sig, "c5_z_lo": z_lo, "c5_z_hi": z_hi, "c5_verdict": verdict,
           "c5_verdict__margin": float(min(abs(Z_BOUND - a) for a in za)),
           "c5_rows_below": int(sum(h < 0 for h in hi)), "c5_rows_below__margin": float(min(abs(h) for h in hi)),
           "c5_readings": len(allr), "c5_route_gap": max(gaps) if gaps else float("nan"),
           "_band": band, "_lo": lo, "_hi": hi}
    # the rule's width: a model with one ratio S at all three rows passes |z| < Z_BOUND for S between these two values
    s_mean = 1.0 / np.mean([float(w.y_CH3OH) / (100 * float(w.y_H2O)) for w in TAB6.itertuples()])
    out["c5_pass_lo"], out["c5_pass_hi"] = (s_mean * (1.0 + sg * Z_BOUND * sig / np.sqrt(len(TAB6))) for sg in (-1, 1))
    for key in ("s_true", "eM", "eW"):
        out[f"c5_{key}_min"] = min(r[key] for r in allr)
        out[f"c5_{key}_max"] = max(r[key] for r in allr)
    if chk is not None:
        chk["R4_sigma_S_from_table7"] = sig
        for j in sorted(band):
            for rec in band[j]:
                if rec["std"] == "bar" and rec["qf"] == 1.0:
                    tag = f"row{j}_p{rec['p']:g}"
                    chk[f"R4_phiW_match_{tag}"] = rec["ph"]
                    chk[f"R4_yCH3OH_match_{tag}"] = rec["yM"]
                    chk[f"R4_yH2O_match_{tag}"] = rec["yW"]
                    chk[f"R4_S_op_match_{tag}"] = rec["s_op"]
                    chk[f"R4_S_true_match_{tag}"] = rec["s_true"]
                    chk[f"R4_e_S_match_{tag}"] = rec["e"]
                    if rec["p"] in ARROW_P[j]:
                        chk[f"R4_e_S_identified_row{j}"] = rec["e"]
            for key in ("e", "eM", "eW", "s_true"):
                chk[f"R4_band_{key}_min_row{j}"] = min(r[key] for r in band[j])
                chk[f"R4_band_{key}_max_row{j}"] = max(r[key] for r in band[j])
        chk["R4_z_lo"], chk["R4_z_hi"] = z_lo, z_hi
        chk["R4_z_margin_to_2"] = Z_BOUND - max(za)
        chk["R4_rows_S_model_below_meas_all_readings"] = out["c5_rows_below"]
    return out


R7 = study_tab6_arith(chk=CHK)
R5 = study_band()
for j in R5["_band"]:
    for key in ("e", "eM", "eW", "s_true"):
        CHK[f"R4_arrow_{key}_min_row{j}"] = min(r[key] for r in R5["_band"][j])
        CHK[f"R4_arrow_{key}_max_row{j}"] = max(r[key] for r in R5["_band"][j])
CHK["R4_arrow_z_lo"], CHK["R4_arrow_z_hi"] = R5["c5_z_lo"], R5["c5_z_hi"]
# the check values also hold every row at all three pressures, and that band with k_C3/3
study_band(pressures=ALL_P, chk=CHK)
_brk = study_band(kin=K0.edited("k_C3", A=K0.par["k_C3"][0] / 3), pressures=ALL_P)
CHK["BRK_R4_z_lo_kC3third"], CHK["BRK_R4_z_hi_kC3third"] = _brk["c5_z_lo"], _brk["c5_z_hi"]
CHK["BRK_R4_readings_kC3third"] = _brk["c5_readings"]
tab = []
for j, row in enumerate(TAB6.itertuples(), start=1):
    b = R5["_band"][j]
    tab.append((j, f"{ARROW_P[j][0]:g}", row.Q2_1e3, f"{R7[f'c7_S_row{j}']:.2f}", f"{min(r['s_op'] for r in b):.2f} to {max(r['s_op'] for r in b):.2f}",
                f"{R5['_lo'][j - 1]:+.4f} to {R5['_hi'][j - 1]:+.4f}", row.pct_CH3OH_from_CO2,
                f"{min(r['s_true'] for r in b):.2f} to {max(r['s_true'] for r in b):.2f}", len(b)))
print(pd.DataFrame(tab, columns=["row", "p (bar)", "1e3 Q2", "S_meas", "S_op (model band)", "e band", "printed % from CO2",
                                 "S_true (model band)", "readings"]).to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for j in sorted(R5["_band"]):
    b = R5["_band"][j]
    ax.plot([j - 0.1] * 2, [min(r["s_op"] for r in b), max(r["s_op"] for r in b)], "-", color="C0", lw=6, alpha=0.6,
            label="model $S_\\mathrm{op}$ band" if j == 1 else None)
    ax.plot([j + 0.1] * 2, [min(r["s_true"] for r in b), max(r["s_true"] for r in b)], "-", color="C2", lw=6, alpha=0.6,
            label="model $S_\\mathrm{true}$ band" if j == 1 else None)
    ax.plot(j, R7[f"c7_S_row{j}"], "kD", label="Table 6, $100\\,y_{H_2O}/y_{CH_3OH}$" if j == 1 else None)
ax.set_xticks([1, 2, 3])
ax.set_xlabel("Table 6 row")
ax.set_ylabel("% of methanol from CO2")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %%
say("**Table 6.** Its own arithmetic holds: $100\\,y_\\mathrm{H_2O}/y_\\mathrm{CH_3OH}$ = <<s1:.2f>>, <<s2:.2f>>, <<s3:.2f>> "
    "rounds to the printed percentages within the allowance of the printed digits at <<n:d>> of 3 rows, and $Q_2/K_{p2}$ is "
    "within 10 % of 1 at <<nq:d>> of 3 rows (the paper's screening, p. 3191: \"within 10%\"; smallest margin <<mq:.4f>>). "
    "At matched $Q_2$ the model gives less water per methanol than the runs: $e$ is negative at every reading of <<nb:d>> "
    "of 3 rows (smallest margin <<mb:.4f>>), and $z$ lies between <<zl:.3f>> and <<zh:.3f>> over the <<nr:d>> readings "
    "($\\sigma_S$ = <<sg:.5f>>): **<<v>>** within $|z| < 2$ (margin <<mz:.3f>>). Three rows decide no bias, and the rule is "
    "coarse: with Table 7's scatter (the 89 runs of feeds 1 to 5, p. 3191) a model ratio of 100 $y_\\mathrm{H_2O}/y_\\mathrm{CH_3OH}$ "
    "anywhere between <<cl:.0f>> and <<ch:.0f>> % would pass. The model's "
    "true CO2 share is <<t0:.1f>> to <<t1:.1f>> %, beside the printed <<p0>> to <<p1>> %; its water lies <<w0:+.1%>> to "
    "<<w1:+.1%>> and its methanol <<m0:+.1%>> to <<m1:+.1%>> from the printed mole fractions. The 4 x 4 Newton route "
    "reproduces the matched points to <<rg:.1e>>.",
    s1=R7["c7_S_row1"], s2=R7["c7_S_row2"], s3=R7["c7_S_row3"], n=R7["c7_S_within"], nq=R7["c7_Q_within"],
    mq=R7["c7_Q_within__margin"], nb=R5["c5_rows_below"], mb=R5["c5_rows_below__margin"], zl=R5["c5_z_lo"],
    zh=R5["c5_z_hi"], nr=R5["c5_readings"], sg=R5["c5_sigma_S"], v=R5["c5_verdict"], mz=R5["c5_verdict__margin"],
    t0=R5["c5_s_true_min"], t1=R5["c5_s_true_max"], w0=R5["c5_eW_min"], w1=R5["c5_eW_max"], m0=R5["c5_eM_min"],
    m1=R5["c5_eM_max"], rg=R5["c5_route_gap"], cl=R5["c5_pass_lo"], ch=R5["c5_pass_hi"], p0=TAB6.pct_CH3OH_from_CO2.min(), p1=TAB6.pct_CH3OH_from_CO2.max())

# %% [markdown]
# ### R5: Table 9, the adsorption entropies
#
# Eq 34 gives $\Delta S_\mathrm{ads} = R \ln A_K$ from the pre-exponentials of eqs 49 and 50; Table 9 (p. 3193) prints
# $-\Delta S_\mathrm{ads}$ and the gas entropy at 500 K (from Stull et al., 1969, not consulted). The page recomputes
# both: the first from the printed $A$ (allowance: half a unit of the printed entropy plus the rounding of $A$), the
# second by two routes at 1 atm (CHOSEN, Stull's standard state): C2.5's Shomate rows and the rigid-rotor
# harmonic-oscillator model with spectroscopic constants listed by NIST CCCBDB (CHOSEN).

# %%
def study_table9(log=np.log, T_s=500.0, sigma_co=1, chk=None):
    """C6: -Delta S_ads from eqs 49-50 against Table 9, and S_gas(500 K) by two routes against Table 9."""
    out, rg = {}, []
    for sp, key, item in (("CO", "K_CO", "dS_ads_CO"), ("CO2", "K_CO2", "dS_ads_CO2")):
        a_str = PR[M.TABLE_ITEMS[key][0]]
        ds = M.R_GAS * log(float(a_str))
        allow = 0.05 + M.R_GAS * 0.005 / float(a_str.split("e")[0])
        out[f"c6_dS_{sp}_over_allow"] = abs(-ds - float(PR[item])) / allow
        s_sh = cf.shomate_entropy(SHOMATE.loc[sp], T_s)
        c = dict(cf.RRHO[sp])
        if sp == "CO":
            c["sigma"] = sigma_co
        s_rr = cf.rrho_entropy(c["M"], c["B"], c["sigma"], c["nus"], T_s)
        printed = float(PR[f"S_gas_500_{sp}"])
        out[f"c6_Sgas_{sp}_gap_shomate"] = abs(printed - s_sh)
        out[f"c6_Sgas_{sp}_gap_rrho"] = abs(printed - s_rr)
        rg.append(abs(s_sh - s_rr))
        if chk is not None:
            chk[f"R5_dS_ads_{key.replace('_', '')}"] = ds
            chk[f"R5_dS_ads_{key.replace('_', '')}_gap_over_allow"] = out[f"c6_dS_{sp}_over_allow"]
            chk[f"R5_dS_ads_{key.replace('_', '')}_halfunits_direct"] = cf.half_units(PR[item], -ds)
            chk[f"BRK_R5_dS_ads_{key.replace('_', '')}_log10"] = M.R_GAS * np.log10(float(a_str))
            chk[f"R5_S500_{sp}_shomate_1atm"] = s_sh
            chk[f"R5_S500_{sp}_rrho_1atm"] = s_rr
            chk[f"R5_S500_{sp}_printed_minus_shomate"] = printed - s_sh
            chk[f"R5_S500_{sp}_printed_minus_rrho"] = printed - s_rr
            chk[f"R5_rule5_margin_{sp}"] = cf.shomate_entropy(SHOMATE.loc[sp], T_s, p_pa=1e5) - float(PR[item])
    out["c6_route_gap"] = max(rg)
    if chk is not None:
        a_lo, a_hi = np.exp(-133.95 / M.R_GAS), np.exp(-133.85 / M.R_GAS)   # half a unit either side of 133.9
        chk["R5_KCO2_A_lo_for_133.9"], chk["R5_KCO2_A_hi_for_133.9"] = a_lo, a_hi
        a_pr = float(PR["A_K_CO2"])
        chk["R5_KCO2_A_overlap_with_print_rounding"] = min(a_hi, a_pr + 0.005e-7) - max(a_lo, a_pr - 0.005e-7)
        c = cf.RRHO["CO"]
        chk["BRK_R5_S500_CO_rrho_sigma2"] = cf.rrho_entropy(c["M"], c["B"], 2, c["nus"], T_s)
        chk["BRK_R5_S600_CO2_shomate_1atm_minus_printed"] = (cf.shomate_entropy(SHOMATE.loc["CO2"], 600.0)
                                                              - float(PR["S_gas_500_CO2"]))
    return out


R9 = study_table9(chk=CHK)
say("$R\\ln A$ reproduces Table 9's $-\\Delta S_\\mathrm{ads}$ within <<a:.2f>> (CO) and <<b:.2f>> (CO2) of the allowance "
    "(C6). The gas entropy of CO at 500 K and 1 atm lies <<c1:.2f>> (Shomate) and <<c2:.2f>> (rigid rotor) J/(mol K) "
    "from the printed <<pc>>; for CO2 the printed <<pc2>> lies <<d1:.2f>> and <<d2:.2f>> J/(mol K) from both routes, beyond "
    "every standard-state convention (tolerance <<tol:.0f>> J/(mol K); the routes agree to <<rg:.2f>>). This is M5 below; "
    "the page names no cause. Rule 5 of the paper ($0 < -\\Delta S_\\mathrm{ads} < S_\\mathrm{gas}$) holds with either value.",
    a=R9["c6_dS_CO_over_allow"], b=R9["c6_dS_CO2_over_allow"], c1=R9["c6_Sgas_CO_gap_shomate"],
    c2=R9["c6_Sgas_CO_gap_rrho"], d1=R9["c6_Sgas_CO2_gap_shomate"], d2=R9["c6_Sgas_CO2_gap_rrho"], tol=S_GAS_TOL,
    rg=R9["c6_route_gap"], pc=PR["S_gas_500_CO"], pc2=PR["S_gas_500_CO2"])

# %% [markdown]
# ### R6: misprints, one disagreement and what cannot be checked
#
# M1 to M4 are misprints, M5 is a disagreement whose cause is not established (each read on the page image):
#
# - **M1** (Notation, p. 3194): $K_{CO}$ is defined as $f_{CO} c_{s1}/c_{COs1}$ at equilibrium with unit bar$^{-1}$; that
#   ratio has unit bar. Eq 43 needs $c_{COs1}/(f_{CO} c_{s1})$. The page uses eq 49 as printed.
# - **M2** (subscript list, p. 3195): "3 indicates methanol from CO2 reaction" is attached to $K^\circ_{p1}$; eqs 24, 26 and
#   45 use $K^\circ_{p3}$. Read $K^\circ_{p3}$.
# - **M3** (Fig. 4 caption, p. 3192): the 15 bar methanol points are given the open square of 30 bar; the plot uses open
#   triangles.
# - **M4** (eqs 43 and 44, p. 3192): the site-2 term prints $K_{H_2O}/k_{H_2}^{1/2}$ with a lower-case k; eqs 45 and 51
#   print $K_{H_2O}/K_{H_2}^{1/2}$. Read K.
# - **M5** (Table 9, p. 3193): $S_\mathrm{gas}$(500 K) of CO2 = 243.9 J/(mol K) disagrees with the two routes of R5 (gaps
#   printed above); the CO entry agrees.
#
# Not checked here: the runs of Figs 3, 4 and 7 (plotted, not digitised), the per-temperature constants of
# Figs 5 and 6 (plotted), the chi-square statistics, Tables 7, 8 and 10 beyond using Table 7's deviations as the
# yardstick, and the SRK fugacities.

# %% [markdown]
# ## Validation
#
# The page's functions reproduce every independent check value of `check_values.csv` (cell below). Within the page: the equilibrium by two
# routes, the Fig. 3 maximum by maximisation and by the root of its derivative, the matched points by a root search
# and by one Newton solve, the rate law in printed and factored form, the gas entropy by Shomate and by the rigid
# rotor, the small-flow limit (C4) against the equilibrium, and the identities S1 to S3. A round-off companion solves
# the maxima and the matched points again with `newton` at tol 1e-13 and `stagnation=True`.

# %%
def study_companion(std="bar"):
    """Round-off companion: Q2/Kp2 at the maxima and Q2 at the matched points, re-solved at tol 1e-13."""
    gaps = []
    for p in PRESSURES:
        sb, pk = KEEP[(p, "bar")]
        sc = M.SpinningBasket(replace(K0, std=std), FEED7, T7, p, tol=1e-13, stagnation=True)
        gaps.append(abs(sc.ratio(pk["phi"]) / pk["value"] - 1.0))
        for j in sorted(R5["_band"]):
            for rec in R5["_band"][j]:
                if rec["p"] == p and rec["std"] == "bar" and rec["qf"] == 1.0:
                    gaps.append(abs(sc.q2(rec["ph"]) / sb.q2(rec["ph"]) - 1.0))
    return {"c3_companion_gap": max(gaps)}


RC = study_companion()
CHECK_DEV = assert_check_values(CHK, page=PAGE)
say("Round-off companion: the maxima and matched points move by at most 1e-10 between newton tol 1e-12 and 1e-13 "
    "(here <<g:.1e>>). Structural identities: the 30 bar maximum with $K_{H_2O}/K_{H_2}^{1/2}$ ten times larger "
    "differs by <<kw:.1e>>, and activity 1.6 at $\\phi$ equals activity 1 at $\\phi/1.6$ to <<ac:.1e>> (S2); eq 39 holds "
    "at every reactor solution checked to <<e39:.1e>> (S3).", g=RC["c3_companion_gap"], kw=S2_KW_GAP, ac=S2_ACT_GAP,
    e39=S3_EQ39)

# %% [markdown]
# ### Claims and the break table
#
# Every claim registered below has at least one break-table row that makes its own check fail, or is labelled
# structural with the reason. Each row injects one defect through an argument of the study that computes the claim
# (a constant of `model.GRAAF1988`, an equilibrium correlation, a reading, a definition or a tolerance of the page's
# rule) and records every claim that study returns.

# %%
M0 = {}
for d_ in (R1, R2, R3, R4, R7, R5, R9, RC):
    M0.update({k: v for k, v in d_.items() if not k.startswith("_") and not k.startswith("c3_noC_falls")})
M0["s2_KW_peak_gap"], M0["s2_activity_gap"], M0["s3_eq39_gap"] = S2_KW_GAP, S2_ACT_GAP, S3_EQ39

STRUCT = {
    "s1_Kp2_power_gap": (1e-12, "two evaluations of one correlation (the power form carries about |a| eps of round-off); no argument changes one without the other"),
    "s1_rates_vanish": (1e-9, "eq 26 is built into equilibrium_constants: at the A and B equilibrium route C vanishes too, for any constants"),
    "s2_KW_peak_gap": (1e-9, "the three rates share the denominator D, so the reactor locus cannot depend on K_H2O/K_H2^0.5"),
    "s2_activity_gap": (1e-12, "one factor on all three rates rescales only phi_v/W"),
    "s3_eq39_gap": (1e-11, "eq 39 is the reactor's own balance, satisfied by every converged solution"),
    "s3_factored_gap": (1e-12, "the factored form is the printed form rearranged"),
}
BOUNDS = {
    "c1_Kp2_halfunits": (None, 1.0, "chosen", "AGREE: within half a unit of the last printed digit of Table 6's 7.54"),
    "c2_Q3_gap": (None, 1e-10, "tolerance", "equilibrium solved to tol 1e-13"),
    "c2_route_gap": (None, 1e-10, "tolerance", None),
    "c3_route_gap": (None, 1e-9, "tolerance", "bounded Brent xatol 1e-10 in ln(phi)"),
    "c3_noC_sup_max": (None, 1.0, "theory", "a perfectly mixed reactor fed without water, with route B only, cannot pass the shift equilibrium"),
    "c3_companion_gap": (None, 1e-10, "tolerance", "newton tol 1e-12 against 1e-13 with stagnation"),
    "c4_order_min": (0.99, 1.01, "theory", "first-order approach to the equilibrium as phi_v/W -> 0"),
    "c4_order_max": (0.99, 1.01, "theory", "first-order approach to the equilibrium as phi_v/W -> 0"),
    "c4_limit_gap": (None, 1e-10, "tolerance", "three-level extrapolation of the gap to the equilibrium (the first of the two computations of R2)"),
    "c5_route_gap": (None, 1e-9, "tolerance", None),
    "c6_dS_CO_over_allow": (None, 1.0, "chosen", "half a unit of the printed entropy plus the rounding of A"),
    "c6_dS_CO2_over_allow": (None, 1.0, "chosen", "half a unit of the printed entropy plus the rounding of A"),
    "c6_Sgas_CO_gap_shomate": (None, S_GAS_TOL, "chosen", "larger than every standard-state and calorie convention"),
    "c6_Sgas_CO_gap_rrho": (None, S_GAS_TOL, "chosen", "larger than every standard-state and calorie convention"),
    "c6_Sgas_CO2_gap_shomate": (S_GAS_TOL, None, "chosen", "beyond every standard-state and calorie convention"),
    "c6_Sgas_CO2_gap_rrho": (S_GAS_TOL, None, "chosen", "beyond every standard-state and calorie convention"),
    "c6_route_gap": (None, 0.1, "chosen", "two independent routes to the ideal-gas entropy"),
}
COUNT_MIN_MARGIN = {"c8_rB2_negative": 1e-6, "c3_overshoot_count": 1e-3, "c7_S_within": 1e-3, "c7_Q_within": 1e-3,
                    "c5_rows_below": 1e-3, "c5_verdict": 1e-2}


def register(m0):
    n = 0
    for name, v in m0.items():
        if name.endswith("__margin"):
            continue
        if name in STRUCT:
            claims.bound(name, v, max=STRUCT[name][0], basis="identity", structural=True, note=STRUCT[name][1])
        elif name in BOUNDS:
            lo, hi, basis, note = BOUNDS[name]
            claims.bound(name, v, min=lo, max=hi, basis=basis, note=note)
        elif name + "__margin" in m0:
            claims.exact(name, v, margin=m0[name + "__margin"], min_margin=COUNT_MIN_MARGIN[name])
        elif isinstance(v, (bool, int, np.integer, str)):
            claims.exact(name, v)
        else:
            claims.value(name, v, rtol=1e-6)
        n += 1
    return n


print(f"{register(M0)} claims registered")

# %%
A_ = {k: a for k, (a, _) in M.GRAAF1988.items()}

DEFECTS = [(f"{k} pre-exponential x 10", [(study_rates, dict(kin=K0.edited(k, A=10 * A_[k])))]) for k in M.GRAAF1988]
DEFECTS[2][1].append((study_band, dict(kin=K0.edited("k_C3", A=10 * A_["k_C3"]))))
DEFECTS += [
    ("Kp2 read as VB&F's K3* (1/Kp2)", [(study_rates, dict(kin=replace(K0, eq=EQ_INV))),
                                        (study_equilibrium, dict(eq=EQ_INV))]),
    ("Kp2 intercept 2.028", [(study_equilibrium, dict(eq=EQ_I2028))]),
    ("Kp3 = Kp1/Kp2 in the eq 26 check", [(study_equilibrium, dict(kp3_rule="ratio"))]),
    ("Kp3 slope 3067", [(study_equilibrium, dict(eq=EQ_S3067))]),
    ("Kp3 slope 3067 in the Newton equilibrium route only", [(study_equilibrium, dict(eq_newton=EQ_S3067))]),
    ("k_C3 = 0 (no CO2 route) in the Fig. 3 sweep", [(study_fig3, dict(kin=K0.edited("k_C3", A=0.0)))]),
    ("no-CO2-route sweep with k_C3/3 instead of 0", [(study_no_route_c, dict(factor=1 / 3))]),
    ("no-CO-route sweep with k_A3/3 instead of 1e-12", [(study_no_route_a, dict(factor=1 / 3))]),
    ("catalyst activity of Table 8 (methanol) in the Fig. 3 sweep", [(study_fig3, dict(kin=replace(K0, activity=ACT_METHANOL)))]),
    ("derivative-root route on reading E2", [(study_fig3, dict(deriv_std="atm"))]),
    ("round-off companion on reading E2", [(study_companion, dict(std="atm"))]),
    ("E2 in the reactor, E1 in the equilibrium reference", [(study_limit, dict(kin_cstr=replace(K0, std="atm")))]),
    ("Kp2 = 1e30 (with Kp1 = Kp3/Kp2 also driven to zero) in the reactor", [(study_limit, dict(kin_cstr=replace(K0, eq=EQ_IRREV)))]),
    ("small-flow ladder refined by 3, orders taken for 2 (tests the post-processing)", [(study_limit, dict(ratio=3.0))]),
    ("small-flow ladder starting at phi = 1e-4 (physical: the ladder is not yet asymptotic)", [(study_limit, dict(phi0=1e-4))]),
    ("S = y_H2O/(y_CH3OH + y_H2O)", [(study_tab6_arith, dict(s_def="fraction"))]),
    ("Q2 screening band 5 %", [(study_tab6_arith, dict(q_tol=0.05))]),
    ("k_C3 / 3 in the Table 6 band", [(study_band, dict(kin=K0.edited("k_C3", A=A_["k_C3"] / 3)))]),
    ("k_C3 = 0 (no CO2 route) in the Table 6 band", [(study_band, dict(kin=K0.edited("k_C3", A=0.0)))]),
    ("Table 6 rows at the wrong pressures (30, 15 and 15 bar)", [(study_band, dict(pressures={1: (30.0,), 2: (15.0,), 3: (15.0,)}))]),
    ("k_B2 interval taken half as wide as printed", [(study_kb2_interval, dict(share=0.5))]),
    ("sigma_S from Table 7's A3B1C2 row", [(study_band, dict(sigma_row="A3B1C2"))]),
    ("matched points: Newton route on reading E2", [(study_band, dict(newton_std="atm"))]),
    ("eq 34 with log10 in place of ln", [(study_table9, dict(log=np.log10))]),
    ("S_gas evaluated at 600 K", [(study_table9, dict(T_s=600.0))]),
    ("symmetry number 2 for CO", [(study_table9, dict(sigma_co=2))]),
]
claims.define_rows([r_ for r_, _ in DEFECTS])
BREAK, CRASH = [], {}
T_BREAK = time.time()
for row, parts in DEFECTS:
    Mb = {}
    for fn, kw in parts:
        try:
            with np.errstate(all="ignore"):
                Mb.update(fn(**kw))
        except (ValueError, RuntimeError, NewtonBreakdown, np.linalg.LinAlgError, ZeroDivisionError) as e_:
            CRASH.setdefault(row, []).append(f"{fn.__name__}: {type(e_).__name__}: {str(e_)[:70]}")
    for name in list(claims.metrics):
        if claims.metrics[name].get("structural") or name not in Mb:
            continue
        x_ = Mb[name]
        if x_ is None or (isinstance(x_, (float, np.floating)) and not np.isfinite(x_)):
            continue                                    # only finite values are recorded (rule 11)
        BREAK.append((row, name, claims.breaks(row, name, x_), x_))
    if not any(b_[0] == row for b_ in BREAK):
        claims.breaks(row, next(iter(claims.metrics)), float("nan"))

# %%
by_row = {}
for r_, m_, c_, _ in BREAK:
    by_row.setdefault(r_, []).append(c_)
print(f"{'injected defect':<62} {'recorded':>8} {'failed':>7}")
for r_, _ in DEFECTS:
    print(f"{r_[:62]:<62} {len(by_row.get(r_, [])):8d} {sum(by_row.get(r_, [])):7d}")
for r_, msgs in CRASH.items():
    for m_ in msgs:
        print(f"  part raised in row '{r_[:40]}': {m_}")
_caught = {m_ for r_, m_, c_, _ in BREAK if c_}
print("\nsmall-flow rows (C4), each claim with its value under the defect:")
for r_, m_, c_, x_ in BREAK:
    if m_.startswith("c4_"):
        print(f"  {r_[:56]:<56} {m_:<14} {x_:.6g} {'fails' if c_ else 'passes'}")
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print("\nclaims no row can move (structural), with the reason:")
for k_ in sorted(k_ for k_ in claims.metrics if claims.metrics[k_].get("structural")):
    print(f"  {k_}: {STRUCT[k_][1]}")
print(f"\nbreak table run time (here {time.time() - T_BREAK:.0f} s); total run time (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# ## What the numbers say

# %%
say("With the CO2 route the outlet water rises above the shift equilibrium at all three pressures: the maximum of $Q_2/K_{p2}$ is <<a:.3f>>, "
    "<<b:.3f>> and <<c:.3f>> at 15, 30 and 50 bar. Without the CO2 route the ratio is below 1 (<<s0:.3f>> at the lowest flow computed). At the Table 6 "
    "points, each at the pressure its arrow in Fig. 3 gives, $Q_2$ is matched and the model's water is within <<w0:+.1%>> to "
    "<<w1:+.1%>> while methanol deviates by <<m0:+.1%>> to <<m1:+.1%>> (the model reaches the same Q2 at a lower flow than the run), and the model puts <<t0:.1f>> to <<t1:.1f>> % of the "
    "methanol on the CO2 route against the <<p0>> to <<p1>> % the paper infers. The gap in "
    "$y_\\mathrm{H_2O}/y_\\mathrm{CH_3OH}$ is <<v>> with the model's own scatter (Table 7), $z$ between <<zl:.2f>> and "
    "<<zh:.2f>>, by a coarse rule: any model ratio between <<cl:.0f>> and <<ch:.0f>> % would pass. The runs are only plotted "
    "(Figs 3 and 4) and this page does not digitise them, so it makes no run-by-run comparison.",
    a=R3["c3_peak_p15"], b=R3["c3_peak_p30"], c=R3["c3_peak_p50"], s0=R3["c3_noC_sup_max"], w0=R5["c5_eW_min"],
    w1=R5["c5_eW_max"], m0=R5["c5_eM_min"], m1=R5["c5_eM_max"], t0=R5["c5_s_true_min"], t1=R5["c5_s_true_max"], v=R5["c5_verdict"].lower(), zl=R5["c5_z_lo"],
    zh=R5["c5_z_hi"], cl=R5["c5_pass_lo"], ch=R5["c5_pass_hi"], p0=TAB6.pct_CH3OH_from_CO2.min(), p1=TAB6.pct_CH3OH_from_CO2.max())

# %% [markdown]
# **What the page does not claim.** Agreement with the paper's runs, a refit, or agreement with Figs 4 to 7
# or Tables 7, 8 and 10 beyond using Table 7's deviations as the yardstick; SRK-level fidelity (the fugacity step is
# not reproduced); a bias of the model from three points; a cause for M5; that Graaf et al. (1986) was consulted or
# that the two-term equilibrium forms are that paper's own (they are Vanden Bussche and Froment's quotation, agreeing
# with Table 6 at one temperature); validity outside 210 to 245 C and 15 to 50 bar; any reactor result (page D3.3's).

# %% [markdown]
# ## What pymrm adds
#
# Little. pymrm solves the perfectly mixed reactor and the equilibrium (`newton` with `NumJac`, `success` checked,
# `residual_check` on every solution), finds the crossings and the matched points (`find_roots`: one root or an error for a crossing, at most one for a matched point),
# and nothing else: the rate law is a closed form, and `scipy.optimize` would do all of the solving equally well. The
# paper itself draws model A3B2C3 through the runs of Fig. 3 and calls the agreement good (p. 3191), so the overshoot here
# is a recomputation of its lines from the printed constants. What the page adds is the same reactor without the CO2 route,
# the model at the Table 6 points, and the rate law as an importable, checked API for page D3.3. Every rule was fixed in the
# plan before the run except C4's extrapolation (R3).

# %% [markdown]
# ## Reuse
#
# Page D3.3 (the methanol synthesis reactor) imports this page's kinetics with the `page_module` helper of page D3.1
# (it falls back to GitHub), as D3.1 imports C2.1:
#
# ```python
# C24 = page_module("C2.4-graaf-methanol-synthesis")
# kin = C24.GraafKinetics()                          # eqs 43-51; eq=C24.EQUIL_VBF, std="bar", activity=1.0
# f = C24.fugacities_ideal(y, p_bar)                 # (..., 5) in bar, order C24.SPECIES
# r = kin.rates(f, T_K)                              # (..., 3) r_A3, r_B2, r_C3 in mol/(s kg_cat)
# R = kin.species_rates(f, T_K)                      # (..., 5) = r @ C24.NU.T
# kin.approach(f, T_K)                               # Q_j/Kp_j
# kin.edited("k_C3", A=...)                          # one constant changed
# # a feed without CO needs a guess with x_B > x_A, e.g. guess=(0.03, 0.04)
# y5, x = C24.equilibrium_composition(y_in, T_K, p_bar, kin)   # y5 sums to 1 over the five species; with inerts use x:
# y = (y_in + C24.NU[:, :2] @ x) / (1 - 2 * x[0])    # equilibrium mole fractions including the inert
# ```
#
# Notes for D3.3: $r_{B2} > 0$ makes CO and H2O (the reverse shift as written); VB&F's $K_3^*$ is $1/K_{p2}$ (the break
# row "Kp2 read as VB&F's K3*" shows the trap); inerts enter the rates only through $y$, and
# `equilibrium_composition` returns mole fractions without them; the constants were fitted at 210 to 245 C and 15 to 50 bar.
#
# The constants are the 1988 ones. The authors updated the set in 1990 (Graaf et al., not consulted), as Nestler et al.
# (2020, p. 3) report, who print the later set in their Table 6 (p. 10); check which set a paper uses before comparing.
# Eq 47 prints the pre-exponential of $k'_{ps,B2}$ with an interval of 67 % (99 % level, one parameter at a time); within it
# the 50 bar maximum of $Q_2/K_{p2}$ runs from 1.9 to 2.8.
#
# Related pages: `C1.1` (LHHW anatomy), `C2.1` (Xu-Froment, the same shape for steam
# reforming), `C2.5` (Vanden Bussche and Froment, the CO2-route alternative), `D3.1`, `D3.3`.
#
# ## References
#
# Graaf, G. H., Stamhuis, E. J. and Beenackers, A. A. C. M. (1988). *Kinetics of low-pressure methanol synthesis.*
# Chemical Engineering Science **43**(12), 3185-3195, doi 10.1016/0009-2509(88)85127-3. Read in full for this page.
#
# Graaf, G. H., Sijtsema, P. J. J. M., Stamhuis, E. J. and Joosten, G. E. H. (1986). Chemical equilibria in methanol
# synthesis. Chemical Engineering Science 41, 2883-2890, as listed in the references of the paper above (p. 3195),
# which cites it on p. 3188 as the source of the equilibrium constants. Not consulted.
#
# Graaf, G. H., Scholtens, H., Stamhuis, E. J. and Beenackers, A. A. C. M. (1990). Intra-particle diffusion limitations in
# low-pressure methanol synthesis. Chemical Engineering Science 45, 773-783, doi 10.1016/0009-2509(90)85001-T, as listed by
# Nestler et al. (their reference 45). Not consulted.
#
# Nestler, F. et al. (2020). Chemical Engineering Journal 394, 124881, doi 10.1016/j.cej.2020.124881: p. 3 and Table 6 (p. 10),
# read for the note on the 1990 constants.
#
# Vanden Bussche, K. M. and Froment, G. F. (1996). Journal of Catalysis 161, 1-10, doi 10.1006/jcat.1996.0156 (page
# `C2.5`): the source of the two-term equilibrium forms used here.

# %%
# Prose literals of the notebook, README.md and meta.yaml, each checked against its claim; then the claims report.
SAYS = {"c3_peak_p15": ["1.237", "1.24"], "c3_peak_p30": ["1.717", "1.72"], "c3_peak_p50": ["2.204", "2.20"],
        "c3_noC_sup_max": ["0.972"], "c3_noA_peak_p15": ["1.55"], "c3_noA_peak_p30": ["2.21"], "c3_noA_peak_p50": ["2.86"], "c3_kB2lo_peak_p50": ["2.8"], "c3_kB2hi_peak_p50": ["1.9"],
        "c5_s_true_min": ["51.4"], "c5_s_true_max": ["51.9"], "c5_z_lo": ["-0.77"], "c5_z_hi": ["-0.58"],
        "c5_pass_lo": ["38"], "c5_pass_hi": ["80"],
        "c5_eW_min": ["-4.4 %"], "c5_eW_max": ["+7.5 %"], "c5_eM_min": ["-1.7 %"], "c5_eM_max": ["+31 %"],
        "c1_Kp2_halfunits": ["0.64"], "c6_Sgas_CO2_gap_shomate": ["9.1"]}
for _k, _lits in SAYS.items():
    for _lit in _lits:
        claims.says(_lit, _k)
print(f"prose literals: {sum(len(v) for v in SAYS.values())} checked against their claims with claims.says")
print(f"run time (here {time.time() - T_START:.0f} s)")
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

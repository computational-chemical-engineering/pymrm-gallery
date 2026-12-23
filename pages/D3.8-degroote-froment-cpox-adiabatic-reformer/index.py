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
# title: "Catalytic partial oxidation of methane (De Groote & Froment, 1996)"
# description: "The consistent printed outlets of an adiabatic CPOX reformer are close to reforming equilibrium with C2.1's correlation, fit a common shift intercept, and carry less enthalpy than the stated feed."
# categories: [sec:D, struct:S2, struct:S10, tier:T1, data:tier2]
# date: 2026-12-17
# ---
#
# # Catalytic partial oxidation of methane: equilibrium outlets that miss the energy balance
#
# **Catalog ID:** `D3.8` · **Structures:** `S2`, `S10` · **Tier:** T1
#
# De Groote and Froment (1996) simulated an adiabatic bed of nickel catalyst that turns methane and
# oxygen, with or without steam, into synthesis gas, and printed the feeds and the outlets. **At
# their printed temperatures the outlet gases are close to equilibrium for steam reforming and
# water-gas shift, with the constants quoted for the Xu and Froment kinetics (the shift constant slightly
# lower), but each of the eight self-consistent outlets carries 22 to 45 kJ per mol of methane
# fed less enthalpy than its feed brings in.** The printed outlet temperatures are therefore not
# those of an adiabatic bed with the printed feeds: for the feed of methane, oxygen and steam at
# 808 K, equilibrium and the energy balance together give 1331 K, where the paper prints 1247 K and
# 1210 K for its two descriptions of the catalyst. To use such an outlet, take the temperature and
# the gas composition together from equilibrium and the energy balance of the feed, not from the
# table. The page does not test the paper's temperature profiles, because the paper does not print
# its rate constants.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.10"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "D3.8-degroote-froment-cpox-adiabatic-reformer"  # equals the page directory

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
# Imports. pymrm: newton (the adiabatic equilibrium, every finite-volume cell), NumJac,
# construct_convflux_upwind and construct_div (the assembled residual check), find_roots and
# observed_orders. scipy: the Radau route. numpy: the closed forms on the printed tables.
import contextlib
import io
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
from model import Printed, Thermo
import studies as S
from studies import Cfg, VERDICT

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
# Catalytic partial oxidation turns methane, oxygen and steam into synthesis gas in one adiabatic
# bed: part of the methane burns, the heat drives steam reforming, and the water-gas shift sets
# the H2/CO ratio. De Groote and Froment (Appl. Catal. A 138 (1996) 245-264) simulate such a bed
# on nickel with two descriptions of the catalyst. In the VDR model the reforming rates are
# multiplied by $(x_{O_2})^{12}$, strongly suppressing them at low oxygen conversion (the exponent
# "was determined by trial and error with respect to the maximum temperature in the partial oxidation
# of a CH4/O2 feed", p. 249); in the
# BV model combustion and reforming run in parallel (p. 249). They compare the exit with an
# industrial reformer and write (p. 252): "This indicates at least that the equilibrium values
# calculated in the simulation program are correct."
#
# The paper prints feeds (Table 5 gives 808 K and 25.331 bar); the page audits nine simulated outlet
# columns from Tables 3, 4 and 6. The paper omits the numerical kinetic and equilibrium constants,
# heat capacities, reaction enthalpies and bed density, so its profiles cannot be rebuilt from its
# printed constants alone. The printed numbers can still be tested: against each other, against thermochemistry, and against the energy balance of an
# adiabatic bed.

# %% [markdown]
# ## The published model
#
# The reaction scheme (p. 246) lists (1) CH4 + 2 O2 ⇌ CO2 + 2 H2O, (2) CH4 + H2O ⇌ CO + 3 H2,
# (2') CH4 + CO2 ⇌ 2 CO + 2 H2, (3) CH4 + 2 H2O ⇌ CO2 + 4 H2, (4) CO + H2O ⇌ CO2 + H2, and (5)-(8)
# coking and gasification. The rate law for (1) is forward-only.
# Rates: Table 1 forms (combustion after Trimm and Lam, reforming and shift after Xu and
# Froment), with the reduction factor $(x_{O_2})^{12}$ on $r_2, r_3, r_4$ in the VDR model and
# constant effectiveness factors $\eta_1..\eta_8$ = 0.05, 0.07, 0.06, 0.70, 0.05, 0.05, 0.05,
# 0.05 (p. 251). The reactor (p. 250) is adiabatic plug flow with pressure drop. The paper prints
# continuity equations that also carry the coking terms $\eta_5 r_5, \dots, \eta_8 r_8$ and no reduction
# factor, and the energy equation
# $dT/dz = \frac{\rho_b}{u_s \rho_g C_p}\sum_{i=1}^{8}\eta_i r_i(-\Delta H_i)$. The page's model departs
# from these by choice (CHOSEN): no coking ($r_5 = \dots = r_8$ = 0); the reduction factor $f_{red}$ of
# p. 249 (1 in the BV model, $(x_{O_2})^{12}$ in the VDR model) on $r_2, r_3, r_4$, shown below; and the
# conservative enthalpy form in place of the $c_p$ form, which carries the temperature-dependent
# $c_p$ and the Shomate enthalpy steps exactly (the two forms are compared in R5):
#
# $$\frac{dx_{CO}}{dz} = \frac{\rho_b \Omega}{F^0_{CH_4}} f_{red}(\eta_2 r_2 - \eta_4 r_4),\quad
# \frac{dx_{CO_2}}{dz} = \frac{\rho_b \Omega}{F^0_{CH_4}}\left(\eta_1 r_1 + f_{red}(\eta_3 r_3 + \eta_4 r_4)\right),\quad
# \frac{dx_{O_2}}{dz} = \frac{2\rho_b\Omega}{F^0_{O_2}}\eta_1 r_1,$$
#
# with the energy balance solved as the enthalpy row $H(T, x) = H_0$ in every cell.
#
# The page uses these equations as follows (code names in brackets):
#
# | symbol | meaning | code |
# |---|---|---|
# | $x_{CH_4}, x_{O_2}, x_{CO}, x_{CO_2}$ | conversions (%), $x_{CO_2}$ net of the CO2 fed | `outlet` (E2) |
# | $Q_{SMR}, Q_{WGS}$ | equilibrium quotients of an outlet | `quotients` (E3) |
# | $K_1, K_2$ | equilibrium constants (JANAF, or the correlation of page C2.1) | `Thermo.K_janaf`, `K_xf` (E4) |
# | $h_i(T)$ | molar enthalpy with formation | `Thermo.hA` (E5) |
# | $T_{ad,eq}$ | adiabatic equilibrium of a feed | `adiabatic_equilibrium` (E6) |
# | $s = \ln(1 - x_{O_2})$ | the oxygen unknown of the plug flow | `PlugFlow`, `march`, `radau` (E8) |
#
# E2 (outlet per mol CH4 fed): $n_{CH_4} = 1 - x_{CH_4}$, $n_{CO} = x_{CO}$,
# $n_{CO_2} = r_{CO_2} + x_{CO_2}$, $n_{O_2} = r_{O_2}(1 - x_{O_2})$, $n_{H_2} = (H_2/CO)\, n_{CO}$,
# $n_{H_2O}$ from the hydrogen balance; the carbon deficit is coke. E3:
# $Q_{SMR} = y_{CO} y_{H_2}^3 p^2/(y_{CH_4} y_{H_2O})$, $Q_{WGS} = y_{CO_2} y_{H_2}/(y_{CO} y_{H_2O})$.

# %% [markdown]
# ## Parameters and assumptions
#
# Printed and used: Table 5 feeds (five decimals), $T_0$ = 808 K, $p$ = 25.331 bar, the Tables 3,
# 4 and 6 outlets ($x$ to 0.01 %, $T$ to 1 K, $p$ to 1 mbar, H2/CO to 1e-4), the $\eta$'s, the
# exponent 12, $d_r$ = 1.20 m and the bed lengths (VDR 3 m, BV 6 m, p. 253). A printed number is
# taken with its rounding corners, half a unit of its last digit; the paper prints no uncertainty.
# Nothing is read from a figure. The industrial column of Table 2 (its printed gas has a lower H/C
# than its printed feed ratios give, and Table 2 lists no inlet temperature for it; p. 252 names 808 K,
# which may be meant for the simulations only) gets no verdict. Its measured outlet, "1223" K, is also
# lower than the equilibrium result of feed 1 (R4); a cooler feed or heat loss could explain that.
# The two methane/air columns of Table 7 are checked apart from the other nine, after R3: the table
# states neither the composition of the air nor the feed temperature.
#
# **CHOSEN by the page** (not printed, not credited to the source):
# - NIST-JANAF thermochemistry supplies the baseline enthalpies and equilibrium constants through
#   the NIST WebBook Shomate rows of every range (route A). The comparisons use the JANAF tables
#   through splines (route B), the Smith-Van Ness-Abbott heat capacities of page H1.5 (with JANAF
#   O2) as data bands, and C2.1's equilibrium correlation for the quotient and equilibrium-constant
#   comparisons.
# - $R$ = 8.314462618 J/(mol K); 22.414 Nm3/kmol.
# - The correlation $K_1 = \exp(-26830/T + 30.114)$ bar², $K_2 = \exp(4400/T - 4.036)$ of page
#   C2.1 (credited there to Twigg, 1989) as "the set quoted with the Xu-Froment kinetics" (Xu and Froment print no constants).
# - The corner rule (all $2^n$ corners of the half-unit box) and the thresholds of the claims.
# - For R5 only: $r_5..r_8 = 0$ (the coking kinetics are cited to Wagner and Froment, unpublished,
#   and the paper gives no numerical coking or gasification rate constants), constant $p$, the
#   conservative energy balance (an algebraic enthalpy row), $\rho_b$ = 1177.6 kg/m³ (page D3.1's catalyst),
#   Xu-Froment activity 1 with page C2.1's Tables 5-6, combustion = the form of Table 1's combustion rate (its numerator, no adsorption
#   denominator) with $A_1$ = 1 kmol/(kg_cat s (mol-%)²) and $E_1$ = 90 kJ/mol (Trimm and Lam's values were not
#   consulted), the sweep values, the stretched grid $\beta$ = 10 and the peak rule (a spline
#   through the cell temperatures with a derivative root sought near the hottest cell).
# - For R5 (CHOSEN): the finite-volume ladder N = 1600, 3200, 6400, 12800 (coarser levels carry large
#   first-order errors at the inlet front, see Validation) and the combustion-rate sweep on the Radau
#   route with a finite-volume ladder at its fastest scale (cost).

# %% [markdown]
# ## The data
#
# - `degroote-1996-printed-tables.csv`: Tables 2-7 as printed strings, read on 300 dpi page images
#   (the PDF is a scan whose text layer is garbled). Every verdict is computed from these strings.
# - `nist-webbook-shomate.csv`, `nist-janaf-tables.csv`: NIST-JANAF reference data (Chase 1998).
#   The Shomate ranges meet with small enthalpy steps (CH4 -12.9 J/mol at 1300 K). The baseline
#   balances use enthalpy, and R5 compares against a temperature-form balance.
# - Borrowed, page C2.1 `xu-froment-1989-parameters.csv` (R5 only): C2.1 reads Tables 5-6 from a
#   600 dpi render (the text layer mangles the exponents), notes the split reference temperature
#   (648 K, and 823 K for K_CH4, K_H2O; the rows store A and E, so it does not enter here), that
#   the values are the steam-reforming reference activity, and that Xu and Froment print no
#   equilibrium constants. This page uses the A and E columns with its own $R$ (C2.1's
#   `XuFroment.constants` uses 8.314e-3 kJ/(mol K)); none of C2.1's findings changes a number here.
# - Borrowed, page H1.5 `svna-thermo.csv`: Smith, Van Ness and Abbott Tables C.1 and C.4 for five
#   species, no O2 row; H1.5 uses them for its $K_p$. Used here only as a data band.
# - `check_values.csv`: independent values from a second route (a separate script).

# %%
T_DATA = time.time()
PRINTED = load_data("degroote-1996-printed-tables.csv", page=PAGE, dtype=str)
TH = Thermo(load_data("nist-webbook-shomate.csv", page=PAGE), load_data("nist-janaf-tables.csv", page=PAGE),
            load_data("svna-thermo.csv", page="H1.5-tsotsis-packed-bed-membrane-reactor"))
XF = load_data("xu-froment-1989-parameters.csv", page="C2.1-xu-froment-smr")
PR = Printed(PRINTED)
for name in ("degroote-1996-printed-tables.csv", "nist-webbook-shomate.csv", "nist-janaf-tables.csv",
             "check_values.csv"):
    print(cite_data(load_meta(name, page=PAGE)))

# %% [markdown]
# ## PyMRM implementation
#
# The closed forms of R1-R3 are numpy on the printed strings (`studies.r1_audit`,
# `r2_fingerprint`, `r3_energy`). R4 solves the adiabatic equilibrium of a feed as one pymrm
# `newton` on six unknowns $(\ln n_{CH_4}, \ln n_{CO}, \ln n_{CO_2}, \ln n_{H_2}, \ln n_{H_2O}, T/1000)$
# with the three element balances, the two equilibria and the enthalpy row, its Jacobian by
# `NumJac((1, 6))`; a nested bracketed solve is its second route. R5 writes E8 for the unknowns
# $(s, x_{CO}, x_{CO_2}, T/1000)$ with $s = \ln(1 - x_{O_2})$ (oxygen falls to $e^{-21}$), first-order
# upwind finite volumes on $z = L(e^{\beta\xi} - 1)/(e^\beta - 1)$ and the algebraic row
# $H(n_i, T_i) = H(\text{feed}, 808\ \text{K})$ in every cell. The upwind system is block lower
# triangular, so the page marches it: one pymrm `newton` per cell on four unknowns, seeded with the
# upstream cell, `NumJac((1, 4), eps_jac=1e-9)` (H2 is 3e-4 mol per mol CH4 at the inlet, where the
# rates carry $1/p_{H_2}^{2.5}$); a cell whose newton fails is reached by continuation in its length
# from the upstream state, which follows the branch connected to the upstream cell. The marched
# state is then put into the assembled form, `construct_convflux_upwind` (inlet value fixed,
# `{"outflow": True}` outlet) and `construct_div` (`nu = 0`), as a check that the march solved the
# finite-volume system. The outlet is the outlet face, which under `{"outflow": True}` carries the
# last cell's value. The second route integrates the same equations with scipy's Radau
# (rtol 1e-10, atol 1e-13), T from the enthalpy row by a bracketed root at every call.

# %%
_t = time.time()
CV, BASE = {}, {}
for fn in (lambda: S.r1_audit(PR), lambda: (S.k_constants(TH, PR), {}), lambda: S.r2_fingerprint(TH, PR),
           lambda: S.r3_energy(TH, PR)):
    c_, m_ = fn()
    CV.update(c_)
    BASE.update(m_)
c_, m_ = S.r4_equilibrium(TH, PR, CV["Q_b2_mean_8cols"])
CV.update(c_)
BASE.update(m_)
BASE.update(S.air_columns(TH, PR, (BASE["r2_b2_interval_lo"], BASE["r2_b2_interval_hi"])))
TIMES["R1-R4"] = time.time() - _t
_t = time.time()
M0 = S.plugflow(TH, PR, XF)
c_, RUNS = S.r5_radau(M0, CV["E_feed1_T_comb_K"])
CV.update(c_)
CV["P_Tad_eq_at_25331_K"] = CV["E_feed1_Tad_eq_K_p25331"]
m_, RPK, SWEEP = S.r5_radau_claims(M0, CV["E_feed1_Tad_eq_K_p25331"], CV["E_feed1_T_comb_K"])
BASE.update(m_)
TIMES["R5 Radau"] = time.time() - _t
with contextlib.redirect_stdout(io.StringIO()):     # its own summary line carries a round-off digit
    _dev = assert_check_values(CV, page=PAGE)
print(f"{len(_dev)} check values met, each within its own rtol "
      f"(here worst relative deviation {max(abs(v) for v in _dev.values()):.1e})")

# %%
_t = time.time()
m_, LAD = S.r5_fv(M0, RPK)
BASE.update(m_)
TIMES["R5 FV ladder"] = time.time() - _t
_t = time.time()
BASE.update(S.r5_coarse(M0))
BASE.update(S.r5_check(M0))
BASE.update(S.r5_probe(M0))
BASE.update(S.r5_slow(M0))
BASE.update(S.r5_flip(M0))
TIMES["R5 coarse levels and cross-check"] = time.time() - _t
print(f"cost per cell (here {1e3 * TIMES['R5 FV ladder'] / (2 * sum(Cfg().ladder)):.2f} ms)")

# %% [markdown]
# ## Results
#
# ### R1: the printed tables against each other
#
# Each outlet column is recomputed from the printed conversions (E2): the carbon balance, the CO
# conversion from the printed CO flow $F_{CO}/F^0_{CH_4}$ with $F^0_{CH_4} = F_{t0}\, y^0_{CH_4}$, and
# H2/CO from $F_{H_2}/F_{CO}$. A cell counts as consistent when the difference is within the rounding
# allowance propagated from the printed inputs and the reported value.

# %%
say("Carbon balance within its allowance in <<a:d>> of 9 columns, CO conversion against $F_{CO}$ in <<b:d>> of 9, "
    "H2/CO against $F_{H_2}/F_{CO}$ in <<c:d>> of 9; Table 2's model mole fractions recomputed from Tables 3 and 4 "
    "lie within half a unit in <<d:d>> of 10 cells. Each count is cell by cell. The one column that fails is VDR "
    "feed 3 (Table 3): its carbon balance is <<e:.1f>> half-units off and its $x_{CO}$ = 73.28 is <<f:.1f>> "
    "allowances from its own $F_{CO}$. The R2 and R3 summaries over consistent columns exclude it, and R2 also "
    "reports its quotients with $x_{CO}$ calculated from its own $F_{CO}$. Table 2 prints $F^0_{CH_4}$ = 3483 Nm3/h "
    "while the feed-1 runs carry <<g:.6f>> times that. The text gives 25 bar for the industrial reformer; Table 5 gives 25.331 bar for the simulations, "
    "corresponding to 25 atm. "
    "Feed B's printed 61.423 bar with the partial pressures of feed 2 implies air with <<h:.4f>> % O2. "
    "The industrial outlet gas has H/C at most <<i:.3f>> over its rounding corners, compared with 6.8 "
    "for the methane/steam feed ratios in Table 2.",
    a=BASE["r1_n_cbal"], b=BASE["r1_n_xco"], c=BASE["r1_n_h2co"], d=BASE["r1_n_T2_cells"],
    e=BASE["r1_VDR_f3_cbal_halfunits"], f=BASE["r1_VDR_f3_xco_allowances"], g=BASE["r1_F_CH4_over_3483"],
    h=BASE["r1_air_O2_pct"], i=BASE["r1_industrial_HC_corner_hi"])

# %% [markdown]
# ### R2: the equilibrium fingerprint of the outlets
#
# At its printed $T_{out}$ and $p_{t,out}$ every outlet has an SMR and a WGS quotient. Divided by an
# equilibrium constant, each is 1 at equilibrium. Bars span the $2^7$ rounding corners of the
# seven printed inputs ($x$'s, H2/CO, $T_{out}$, $p_{t,out}$).

# %%
LABS = [lab for _, _, lab in PR.COLS]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for k, (w, lab_) in enumerate((("smr", "SMR"), ("wgs", "WGS"))):
    for j, (src, mk, col) in enumerate((("xf", "o", "C0"), ("janaf", "s", "C3"))):
        x = np.arange(len(LABS)) + (j - 0.5) * 0.2
        v = np.array([CV[f"Q_{l}_{w}_{src}"] for l in LABS])
        lo = np.array([CV[f"Q_{l}_{w}_{src}_lo"] for l in LABS])
        hi = np.array([CV[f"Q_{l}_{w}_{src}_hi"] for l in LABS])
        ax[k].errorbar(x, v, yerr=[v - lo, hi - v], fmt=mk, color=col, capsize=3,
                       label="over page C2.1's correlation" if src == "xf" else "over NIST-JANAF")
    ax[k].axhline(1.0, color="k", lw=0.8)
    ax[k].set_xticks(range(len(LABS)), [l.replace("_", " ") for l in LABS], rotation=45)
    ax[k].set_ylabel(f"$Q_{{{lab_}}}/K$")
    ax[k].legend(fontsize=8)
ax[0].set_title("steam reforming")
ax[1].set_title("water-gas shift (VDR f3 as printed)")
fig.tight_layout()
plt.show()

# %%
say("**SMR.** In <<n8:d>> of the 8 consistent columns the rounding-corner interval of $Q_{SMR}/K_1$ (page C2.1's "
    "correlation) contains 1; in the other it ends <<a:.5f>> short of 1, while against NIST-JANAF the quotients are "
    "<<b:.4f>> to <<c:.4f>> and no corner reaches above <<d:.4f>>. **WGS.** $Q_{WGS}/K_2$ (C2.1) is <<e:.5f>> to "
    "<<f:.5f>> (corners <<g:.5f>> to <<h:.5f>>), a shortfall in every consistent column. The eight WGS corner "
    "intervals admit a common $b_2$ in $K_2 = \\exp(4400/T + b_2)$ from <<i:.5f>> to <<j:.5f>> (mean <<k:.5f>>), "
    "<<l:.4f>> or more from C2.1's -4.036. This is a property of the printed outlets, not a constant the "
    "authors state. Between the lowest and highest printed outlet temperature C2.1's constants lie below "
    "the JANAF values by factors <<m:.4f>> to <<n:.4f>> ($K_1$) and <<o:.4f>> to <<q:.4f>> ($K_2$). VDR feed 3, "
    "read with $x_{CO}$ from its own $F_{CO}$, gives <<r:.4f>> and <<s:.4f>>.",
    n8=BASE["r2_n_smr_corner_has_1"], a=BASE["r2_smr_xf_dist_max"], b=BASE["r2_smr_janaf_min"], c=BASE["r2_smr_janaf_max"],
    d=BASE["r2_smr_janaf_hi_max"], e=BASE["r2_wgs_xf_min"], f=BASE["r2_wgs_xf_max"], g=BASE["r2_wgs_xf_lo_min"],
    h=BASE["r2_wgs_xf_hi_max"], i=BASE["r2_b2_interval_lo"], j=BASE["r2_b2_interval_hi"], k=BASE["r2_b2_mean"],
    l=BASE["r2_b2_gap_to_c21"], m=BASE["r2_K1_ratio_Thi"], n=BASE["r2_K1_ratio_Tlo"], o=BASE["r2_K2_ratio_Thi"],
    q=BASE["r2_K2_ratio_Tlo"], r=BASE["r2_VDR_f3_FCO_smr_xf"], s=BASE["r2_VDR_f3_FCO_wgs_xf"])

# %% [markdown]
# ### R3: the energy balance of the printed outlets
#
# An adiabatic bed with negligible kinetic energy conserves the enthalpy flow:
# $H(\text{outlet}, T_{out}) = H(\text{feed}, 808\ \text{K})$. The surplus
# $S = H(\text{feed}, T_0) - H(\text{outlet}, T_{out})$ (kJ per mol CH4 fed) should be zero; $T_H$
# is the outlet temperature that would make it zero. Three single numbers that would each close
# a column: a feed temperature $T_0^*$, a factor $\varphi$ on every sensible enthalpy, and a fraction
# $f_1$ of the standard combustion heat of the burned methane.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
x = np.arange(len(LABS))
Sv = np.array([CV[f"H_{l}_surplus_kJ_per_molCH4"] for l in LABS])
lo = np.array([CV[f"H_{l}_surplus_lo"] for l in LABS])
hi = np.array([CV[f"H_{l}_surplus_hi"] for l in LABS])
ax[0].errorbar(x, Sv, yerr=[Sv - lo, hi - Sv], fmt="o", capsize=3, label="JANAF, corners incl. $T_0$")
ax[0].plot(x, Sv + np.array([CV[f"H_{l}_surplus_svna_minus_janaf"] for l in LABS]), "x", label="SVNA band")
ax[0].axhline(0, color="k", lw=0.8)
ax[0].set_ylabel("surplus S (kJ/mol CH4)")
ax[1].plot(x, [CV[f"H_{l}_T_H_K"] for l in LABS], "o", label="$T_H$ (enthalpy closes)")
ax[1].plot(x, [PR.f(t, c, "T_out") for t, c, _ in PR.COLS], "s", label="printed $T_{out}$")
ax[1].set_ylabel("T (K)")
for a in ax:
    a.set_xticks(x, [l.replace("_", " ") for l in LABS], rotation=45)
    a.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("Each of the 8 consistent printed outlets is short of the 808 K feed enthalpy by <<a:.2f>> to <<b:.2f>> kJ per mol "
    "CH4 fed, or <<c:.1f>> to <<d:.1f>> % of the standard combustion heat of the burned methane. "
    "The smallest corner minimum, after subtracting the enthalpy the coke could carry at the printed $T_{max}$ "
    "(at most <<e:.2f>> kJ) and the SVNA band (at most <<f:.2f>> kJ), is still <<g:.1f>> kJ. Closing the "
    "enthalpy would need $T_{out}$ = <<h:.1f>> K for VDR feed 1 (printed 1247 K) and <<i:.1f>> K for BV feed 1 "
    "(printed 1210 K). No single repair closes the columns together. $\\varphi$ runs from <<j:.4f>> to <<k:.4f>> "
    "and $f_1$ from <<l:.4f>> to <<m:.4f>>, spreads <<n:.0f>> and <<o:.0f>> times the largest corner half-width. "
    "Among columns with a solved $T_0^*$ at or above 298.15 K it runs from <<p:.1f>> to <<q:.1f>> K. "
    "For <<r:d>> of 8 columns the feed already has more enthalpy than the outlet at 298.15 K. "
    "The page names no cause of the deficit.",
    a=BASE["r3_surplus_min"], b=BASE["r3_surplus_max"], c=BASE["r3_surplus_pct_comb_min"],
    d=BASE["r3_surplus_pct_comb_max"], e=BASE["r3_coke_bound_max"], f=BASE["r3_svna_band_max"],
    g=BASE["r3_surplus_margin_min"], h=BASE["r3_VDR_f1_T_H"], i=BASE["r3_BV_f1_T_H"], j=BASE["r3_phi_min"],
    k=BASE["r3_phi_max"], l=BASE["r3_f1_min"], m=BASE["r3_f1_max"], n=BASE["r3_phi_spread_over_hw"],
    o=BASE["r3_f1_spread_over_hw"], p=BASE["r3_T0s_min"], q=BASE["r3_T0s_max"], r=BASE["r3_n_T0s_below_298"])
say("**The methane/air columns (Table 7, feeds A and B)** give the same result. With the air of <<x:.2f>> % O2 "
    "that feed B's pressure implies (R1), $Q_{SMR}/K_1$ (C2.1) is <<a:.4f>> and <<b:.4f>>, and in <<n:d>> of the 2 "
    "columns its rounding interval contains 1; in <<m:d>> of the 2 the $b_2$ interval contains the whole interval "
    "common to the eight columns above. If the feed enters at 808 K, which Table 7 does not state, the outlets carry "
    "<<c:.1f>> and <<d:.1f>> kJ per mol CH4 less than the feed, before the enthalpy of the carbon that is missing "
    "from the gas (<<ca:.0f>> and <<cb:.0f>> % of the methane carbon), which as graphite at the outlet temperature "
    "would take <<ea:.1f>> and <<eb:.1f>> kJ off that shortfall.",
    x=BASE["r1_air_O2_pct"], a=BASE["r2_air_A_smr_xf"], b=BASE["r2_air_B_smr_xf"],
    n=BASE["r2_air_n_smr_corner_has_1"], m=BASE["r2_air_n_b2_common"], c=BASE["r3_air_A_surplus"],
    d=BASE["r3_air_B_surplus"], ca=BASE["_r3_air_A_coke_pct"], cb=BASE["_r3_air_B_coke_pct"],
    ea=BASE["_r3_air_A_coke_bound_kJ"], eb=BASE["_r3_air_B_coke_bound_kJ"])

# %% [markdown]
# ### R4: the adiabatic equilibrium of the printed feeds
#
# With oxygen treated as exhausted, R4 computes the adiabatic SMR/WGS equilibrium for the given
# feed and pressure using three element balances, two equilibria and the enthalpy row (E6),
# solved by pymrm `newton`. The equilibrium calculation omits molecular oxygen (its
# partial pressure is computed below) and solid carbon. For the
# reported equilibrium the carbon activities are below 1, so carbon formation is not favoured
# at equilibrium.

# %%
fig, ax = plt.subplots(figsize=(6, 3.6))
for k, (feed, t3, t4) in enumerate((("1", "T3", "T4"), ("3", "T3", "T4"))):
    Tad = BASE["r4_Tad1"] if feed == "1" else BASE["r4_Tad3"]
    ax.plot([k - 0.15], [Tad], "o", color="C3", label="$T_{ad,eq}$ (JANAF)" if k == 0 else None)
    ax.plot([k], [PR.f(t3, feed, "T_out")], "s", color="C0", label="printed VDR $T_{out}$" if k == 0 else None)
    ax.plot([k + 0.15], [PR.f(t4, feed, "T_out")], "^", color="C2", label="printed BV $T_{out}$" if k == 0 else None)
ax.set_xticks([0, 1], ["feed 1", "feed 3"])
ax.set_ylabel("T (K)")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("Feed 1 at the printed BV outlet pressure reaches $T_{ad,eq}$ = <<a:.2f>> K: <<b:.1f>> K above the printed "
    "BV outlet and <<c:.1f>> K above the VDR outlet (smallest gap at the two 808 ± 0.5 K corners, over feeds 1 "
    "and 3: <<d:.1f>> K). Feed 3: <<e:.2f>> K, <<f:.1f>> and <<g:.1f>> K above its BV and VDR outlets. The "
    "two tested changes in equilibrium constants leave most of the gap: C2.1's correlation with the fitted "
    "mean WGS intercept $b_2$ shifts $T_{ad,eq}$ by <<h:.2f>> K, and C2.1's published correlation shifts it by <<i:.2f>> K. "
    "At equilibrium H2/CO = <<j:.4f>>, the carbon activity by methane cracking is <<k:.4f>> and the "
    "oxygen pressure left against H2 and H2O is <<o2:.1e>> bar. With combustion "
    "only (all O2 burns methane to CO2 and H2O) the bed would reach <<l:.1f>> K. The newton route agrees with "
    "the nested bracketed route within 1e-6 K (here <<m:.0e>> K).",
    a=BASE["r4_Tad1"], b=BASE["r4_gap_BV1"], c=BASE["r4_gap_VDR1"], d=BASE["r4_gap_min_corner"],
    e=BASE["r4_Tad3"], f=BASE["r4_gap_BV3"], g=BASE["r4_gap_VDR3"], h=BASE["r4_K_auth_shift"],
    i=BASE["r4_K_c21_shift"], j=BASE["r4_eq_H2_CO"], k=BASE["r4_aC_crack"], l=BASE["r4_Tcomb"],
    m=abs(BASE["v4_newton_minus_nested_K"]), o2=BASE["r4_pO2_bar"])

# %% [markdown]
# ### R5: the paper's model structure in pymrm
#
# E8 with the chosen combustion rate, feed 1 at 25.331 bar: VDR ($n$ = 12, 3 m) and BV ($n$ = 0, 6 m).
# In the page's model the temperature peak depends on the chosen combustion rate. At fixed pressure
# the model's adiabatic equilibrium outlet is fixed by the feed and thermochemistry once the oxygen
# is exhausted and SMR and WGS equilibrate. These results apply to the runs with the stated A1, E1,
# $\rho_b$, $n$ and bed lengths. The rate constants are not the paper's, and at scale 1 the
# combustion front lies far upstream of the paper's: the page's VDR peak is within the first
# centimetre, the paper prints it at 1.3963 m (Table 3). The run that puts the page's peak there is
# given below, next to the run that brings the BV outlet near its printed 1210 K. The paper states (p. 253) that the
# maximum temperature "is much higher when total combustion and steam reforming occur consecutively", and
# (pp. 253-254) "Since all reactions occur simultaneously in the BV-model, a plateau is observed in the
# predicted temperature profile, instead of a peak." For the chosen rate and scales, the sweep below tests whether the BV
# interior peak exceeds the outlet temperature by more than 10 K and locates a crossing of that threshold.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for lab, col in (("VDR", "C0"), ("BV", "C3")):
    rr = RUNS[lab]
    zz = np.geomspace(1e-5, rr.model.L, 600)
    ax[0].plot(zz, [rr.T(z) for z in zz], color=col, label=f"{lab}, Radau")
    fv = LAD[lab][Cfg().ladder[-1]]
    ax[0].plot(fv.z_c, fv.T, ":", color="k", lw=1, label="FV, finest level" if lab == "VDR" else None)
ax[0].axhline(BASE["r4_Tad1_p25331"], color="grey", ls="--", label="$T_{ad,eq}$")
ax[0].set_xscale("log")
ax[0].set_xlabel("z (m)")
ax[0].set_ylabel("T (K)")
ax[0].legend(fontsize=8)
sc = [r[0] for r in SWEEP]
ax[1].plot(sc, [r[1] for r in SWEEP], "o-", label="VDR $T_{max}$")
ax[1].plot(sc, [r[2] for r in SWEEP], "s-", label="BV $T_{max}$ (or $T_{out}$ without a peak)")
slow = (("slow", Cfg().slow_scale), ("outlet", Cfg().outlet_scale))
ax[1].plot([s for _, s in slow], [BASE[f"r5_{t}_VDR_Tmax"] for t, _ in slow], "o", mfc="w", color="C0",
           label="VDR $T_{max}$, slow scales")
ax[1].plot([s for _, s in slow], [BASE[f"r5_{t}_BV_Tout"] for t, _ in slow], "s", mfc="w", color="C1",
           label="BV $T_{out}$, slow scales")
ax[1].axhline(BASE["r4_Tad1_p25331"], color="grey", ls="--", label="$T_{ad,eq}$")
ax[1].axhline(BASE["r4_Tcomb"], color="k", ls=":", label="$T_{comb}$")
ax[1].set_xscale("log")
ax[1].set_xlabel("combustion-rate factor on $A_1$")
ax[1].set_ylabel("T (K)")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("At $A_1$ = 1 the VDR peak is <<a:.2f>> K at <<b:.3f>> mm and the BV peak <<c:.2f>> K at <<d:.3f>> mm "
    "(Radau). Across the combustion scales × <<sc>> (the VDR bed is 6 m long in the sweep, 3 m at scale 1; the sweep runs on the Radau route; a finite-volume "
    "ladder at the fastest scale is below) the VDR peak lies between $T_{ad,eq}$ and $T_{comb}$, at least "
    "<<e:.1f>> K above the first and <<f:.1f>> K below the second (the $T_{comb}$ bound assumes a non-negative "
    "net reforming extent along the bed), and at least <<g:.1f>> K above the BV maximum over these scales; "
    "the smallest of these margins lies at the fastest scale swept, the edge of the swept range. At the separate "
    "× <<s13:.1f>> point the margin is <<m13:.1f>> K, below the 50 K threshold. The BV scheme shows an interior peak more than 10 K above its "
    "outlet at <<h:d>> of <<n:d>> scales, those above the computed crossing near × <<fl:.3f>> (largest excess "
    "<<i:.1f>> K). At × <<ps:.1f>> the BV bed burns <<pb:.2f>> % of its oxygen and the computed interior peak "
    "excess over the outlet is <<pe:.1f>> K. The BV runs at the faster tested scales can show an interior peak "
    "despite parallel reactions. With $E_1$ = <<e1:.0f>> kJ/mol (rate matched at the feed "
    "temperature) the computed BV peak excess over the outlet at scale 1 is <<e1x:.1f>> K. The count, the crossing and "
    "the margins hold for the chosen $A_1$ and $E_1$. **Identity (labelled):** each of the <<j:d>> base, exponent and "
    "sweep runs that burn their oxygen ($\\ln(1 - x_{O_2,out}) < -18$) ends within 1e-4 K of $T_{ad,eq}$ at 25.331 bar "
    "(here <<k:.1e>> K). The <<jt:d>> runs looked at are the two base beds, the VDR bed with $n$ = <<nr>>, and "
    "both beds at the other sweep scales. This holds for any model of this class with the conservative energy form, once the "
    "oxygen is exhausted as defined by $\\ln(1 - x_{O_2,out}) < -18$ and the bed is long enough for SMR and WGS to "
    "equilibrate; it is not a test of the kinetics. The page's model carries enthalpy in its energy balance; "
    "the $c_p$ form of the paper's energy equation is run only as a comparison. For the same VDR bed in Radau "
    "it ends <<tf:+.3f>> K from the enthalpy form at the outlet.",
    a=BASE["r5_VDR_Tmax"], b=BASE["r5_VDR_zmax_mm"], c=BASE["r5_BV_Tmax"], d=BASE["r5_BV_zmax_mm"],
    sc=", ".join(f"{x:g}" for x in Cfg().scales), n=len(Cfg().scales),
    e=BASE["k10_vdr_minus_tad_min"], f=BASE["k10_tcomb_minus_vdr_min"], g=BASE["k10_vdr_minus_bv_min"],
    m13=BASE["k10_vdr_minus_bv_disclosed_K"], s13=Cfg().disclose_scale, fl=BASE["k11_bv_flip_scale"],
    h=BASE["k11_n_bv_peaks"], i=BASE["k11_bv_peak_excess_max"], ps=Cfg().probe_scale,
    pb=BASE["k11_bv_o2_burned_probe_pct"], pe=BASE["k11_bv_excess_probe_K"], e1=Cfg().E1_probe / 1e3,
    e1x=BASE["k11_bv_excess_E1probe_K"], j=BASE["k9_n_runs"], jt=BASE["_k9_n_listed"],
    nr=", ".join(str(n) for n in S.N_RED_CV), k=BASE["k9_max_gap_K"],
    tf=CV["P_VDR_Tout_Tform_minus_Hform_K"])
print(f"{'feed 1':<14} {'VDR peak':>18} {'VDR at 3 m':>22} {'BV at 6 m':>22}")
for t, s in slow:
    print(f"{'scale ' + format(s, 'g'):<14} {BASE[f'r5_{t}_VDR_Tmax']:7.0f} K, {BASE[f'r5_{t}_VDR_zmax_m']:.4f} m "
          f"{BASE[f'r5_{t}_VDR_T_3m']:7.0f} K, xO2 {BASE[f'r5_{t}_VDR_o2_3m_pct']:5.2f} % "
          f"{BASE[f'r5_{t}_BV_Tout']:7.0f} K, xO2 {BASE[f'r5_{t}_BV_o2_pct']:5.2f} %")
P3, P4 = (lambda q: PR.f("T3", "1", q)), (lambda q: PR.f("T4", "1", q))
print(f"{'printed':<14} {P3('T_max'):7.0f} K, {P3('ax_max'):.4f} m {P3('T_out'):7.0f} K, xO2 {P3('x_O2'):5.2f} % "
      f"{P4('T_out'):7.0f} K, xO2 {P4('x_O2'):5.2f} %")
say("**Against the printed feed-1 beds.** At scale 1 the page's VDR peak lies at <<zb:.1f>> mm and over the swept "
    "scales at <<z0:.1f>> to <<z1:.0f>> mm, far upstream of the <<pz:.4f>> m that the paper prints. At × <<s0:g>> the page's VDR peak lies at <<a:.3f>> m, but with "
    "<<b:.0f>> K (printed <<pT:.0f>> K), and the BV bed does not light: it burns <<c:.0f>> % of its oxygen and "
    "leaves at <<d:.0f>> K (printed <<px:.0f>> % and <<pB:.0f>> K). At × <<s1:g>> the BV bed leaves at <<e:.0f>> K, "
    "near the printed <<pB:.0f>> K, and has no interior peak, in line with the paper's plateau, although it "
    "burns only <<f:.0f>> % of its oxygen; the VDR peak then lies at <<g:.2f>> m. With this rate form and "
    "$E_1$ no single one of these scales gives both printed beds. The BV peaks above belong to combustion "
    "at least <<q:.0f>> times faster than at the scale that gives about the printed BV outlet temperature, so they do "
    "not contradict the paper's plateau.",
    zb=BASE["r5_VDR_zmax_mm"], z0=1e3 * min(r[4] for r in SWEEP), z1=1e3 * max(r[4] for r in SWEEP), pz=P3("ax_max"),
    s0=Cfg().slow_scale, a=BASE["r5_slow_VDR_zmax_m"],
    b=BASE["r5_slow_VDR_Tmax"], pT=P3("T_max"), c=BASE["r5_slow_BV_o2_pct"], d=BASE["r5_slow_BV_Tout"],
    px=P4("x_O2"), pB=P4("T_out"), s1=Cfg().outlet_scale, e=BASE["r5_outlet_BV_Tout"],
    f=BASE["r5_outlet_BV_o2_pct"], g=BASE["r5_outlet_VDR_zmax_m"],
    q=np.floor(BASE["k11_bv_flip_scale"] / Cfg().outlet_scale))
assert BASE["k11_n_bv_peaks"] == sum(x > BASE["k11_bv_flip_scale"] for x in Cfg().scales)

# %% [markdown]
# ## Validation
#
# - V1: the finite-volume ladder N = 1600, 3200, 6400, 12800 ($\beta$ = 10), observed orders of the
#   peak temperature and position of both cases and of the whole-axis profile difference
#   (max over coarse cells of $|T_{N,i} - (T_{2N,2i} + T_{2N,2i+1})/2|$, front included), each in
#   [0.8, 1.2] (first-order upwind), applied per quantity.
# - V2: the Richardson value of each peak against the Radau route, within
#   max(3 × the finest ladder difference, 1e-3 K or 1e-6 m).
# - V3: the algebraic row $|H_i - H_0|/|H_0| \le$ 1e-12 in every cell of every level; the marched
#   state in the assembled operator form; the element balances are structural (three conversions
#   carry them).
# - V4: the R4 newton against the nested bracketed route.
# - The ladder starts at N = 1600 (CHOSEN, $\beta$ = 10): the coarse levels carry large first-order
#   errors at the inlet front, measured below at N = 200 and 800 against the Radau peak. Round-off
#   companion: the orders recomputed from single-precision copies of the levels.

# %%
for lab in ("VDR", "BV"):
    for q, u in (("Tmax", "K"), ("zmax", "mm")):
        lv = ", ".join(f"{v:.4f}" for v in BASE[f"_v2_{lab}_{q}_levels"])
        print(f"{lab} {q}: levels {lv} {u}; orders {BASE[f'v1_{lab}_{q}_order_min']:.3f} to "
              f"{BASE[f'v1_{lab}_{q}_order_max']:.3f}; Richardson {BASE[f'v2_{lab}_{q}_ext']:.4f} {u}, "
              f"minus Radau {BASE[f'v2_{lab}_{q}_minus_radau']:+.4f} {u} (tolerance {BASE[f'_v2_{lab}_{q}_tol']:.4f})")
    print(f"{lab} profile: orders {BASE[f'v1_{lab}_profile_order_min']:.3f} to {BASE[f'v1_{lab}_profile_order_max']:.3f}")
print(f"V3: enthalpy row below 1e-12 relative (here {BASE['v3_H_residual_max']:.1e}); assembled-operator "
      f"residual below 1e-8 of the largest source (here {BASE['v3_operator_residual_max']:.1e})")

# %%
say("Every ladder order lies in [0.8, 1.2] per quantity (printed above), and each Richardson peak agrees with "
    "Radau inside its tolerance: VDR <<a:.2f>> K against <<b:.2f>> K, BV <<c:.2f>> K against <<d:.2f>> K. "
    "The orders recomputed from single-precision copies of the levels change by at most <<z:.1e>> (round-off "
    "companion, here). The ladder starts at N = 1600 (CHOSEN) because the coarse BV grid estimates of the "
    "peak have large errors: the hottest BV cell is <<e:.1f>> K at N = <<n1:d>> and <<f:.1f>> K "
    "at N = <<n2:d>>, against the Radau peak <<d:.1f>> K. The error ratio <<r:.2f>> over a "
    "refinement of <<q:d>> is consistent with first-order truncation. At the sweep's fastest scale (× <<fs:.1f>>, BV) a finite-volume ladder "
    "N = <<ld>> has gaps to Radau of <<g1:+.1f>>, <<g2:+.1f>> and <<g3:+.1f>> K, orders <<u:.3f>> to <<v:.3f>> "
    "(round-off companion <<z2:.1e>>, here) and a Richardson peak <<g:.2f>> K from Radau; the sweep runs on "
    "the Radau route, whose base case the ladder confirms, because a finite-volume sweep at the resolution "
    "of the ladder would cost minutes.",
    a=BASE["v2_VDR_Tmax_ext"], b=BASE["r5_VDR_Tmax"], c=BASE["v2_BV_Tmax_ext"], d=BASE["r5_BV_Tmax"],
    z=BASE["v1_roundoff_order_shift_max"], e=BASE["f_BV200_hottest_cell_K"], n1=Cfg().coarse_levels[0],
    f=BASE["f_BV800_hottest_cell_K"], n2=Cfg().coarse_levels[-1], r=BASE["f_BV_200_800_error_ratio"],
    q=Cfg().coarse_levels[-1] // Cfg().coarse_levels[0], fs=max(Cfg().scales),
    ld=", ".join(str(x) for x in Cfg().check_ladder), g1=BASE["_x_sweep_fv_gaps_K"][0],
    g2=BASE["_x_sweep_fv_gaps_K"][1], g3=BASE["_x_sweep_fv_gaps_K"][2], u=BASE["x_sweep_fv_order_min"],
    v=BASE["x_sweep_fv_order_max"], z2=BASE["_x_sweep_fv_roundoff_shift"], g=BASE["x_sweep_fv_ext_minus_radau_K"])

# %% [markdown]
# ### The claims
#
# Values computed in closed form are held tightly; bounds carry the threshold fixed before the run
# with their margin printed above; counts carry their distance to the threshold.

# %%
B = {  # name: (min, max, basis, note)
    "r2_smr_xf_dist_max": (None, 0.005, "chosen", "K2: each SMR corner interval within 0.005 of 1 (C2.1's K1)"),
    "x_sweep_fv_order_min": (0.8, 1.2, "theory", "FV cross-check ladder at the fastest scale: first-order upwind"),
    "x_sweep_fv_order_max": (0.8, 1.2, "theory", "FV cross-check ladder at the fastest scale: first-order upwind"),
    "x_sweep_fv_ext_minus_radau_K": (None, 0.1, "chosen", "Richardson peak of the cross-check ladder within 0.1 K of Radau"),
    "v1_roundoff_order_shift_max": (None, 4e-4, "chosen", "round-off companion: orders from single-precision copies"),
    "k11_bv_excess_probe_K": (None, 10.0, "chosen", "K11: no BV peak above the outlet by 10 K at the slow probe scale"),
    "k11_bv_o2_burned_probe_pct": (99.5, None, "chosen", "K11: the BV bed burns 99.5 % of its O2 at the probe scale"),
    "k11_slow_bv_excess_K": (None, 10.0, "chosen", "K11: no BV peak above the outlet by 10 K where the bed does not light"),
    "k11_outlet_bv_excess_K": (None, 10.0, "chosen", "K11: no BV peak above the outlet by 10 K near the printed BV outlet"),
    "k11_bv_excess_E1probe_K": (None, 10.0, "chosen", "K11: no BV peak at scale 1 for the probe activation energy"),
    "k10_vdr_minus_bv_disclosed_K": (None, 50.0, "chosen", "K10 beyond the sweep: the 50 K margin is no longer met"),
    "r2_smr_janaf_hi_max": (None, 0.985, "chosen", "K2: no SMR corner reaches 0.985 of the JANAF constant"),
    "r2_wgs_xf_lo_min": (0.960, None, "chosen", "K3: WGS corner intervals inside [0.960, 0.985] of C2.1's K2"),
    "r2_wgs_xf_hi_max": (None, 0.985, "chosen", "K3: WGS corner intervals inside [0.960, 0.985] of C2.1's K2"),
    "r2_b2_interval_width": (0.0, None, "chosen", "K3: one b2 fits all 8 columns jointly (interval not empty)"),
    "r2_b2_gap_to_c21": (0.02, None, "chosen", "K3: the common interval 0.02 or more from C2.1's -4.036"),
    "r3_surplus_margin_min": (10.0, None, "chosen", "K4: corner minimum minus coke bound minus SVNA band, kJ/mol CH4"),
    "r3_phi_spread_over_hw": (20.0, None, "chosen", "K5: spread of phi over 20 largest corner half-widths"),
    "r3_f1_spread_over_hw": (20.0, None, "chosen", "K5: spread of f1 over 20 largest corner half-widths"),
    "r4_gap_min_corner": (50.0, None, "chosen", "K6: T_ad,eq - printed T_out at every T0 corner, K"),
    "r4_K_auth_shift": (None, 5.0, "chosen", "K8: the fingerprinted constants move T_ad,eq by at most 5 K"),
    "v4_newton_minus_nested_K": (None, 1e-6, "chosen", "K7/V4: two routes of E6 agree to 1e-6 K"),
    "k9_max_gap_K": (None, 1e-4, "identity", "K9: conservative form; runs that burn their O2 end at T_ad,eq"),
    "k10_vdr_minus_tad_min": (0.0, None, "chosen", "K10: T_ad,eq < VDR peak at all scales (model class)"),
    "k10_tcomb_minus_vdr_min": (0.0, None, "theory", "K10: VDR peak below T_comb (non-negative net reforming)"),
    "k10_vdr_minus_bv_min": (50.0, None, "chosen", "K10: VDR peak 50 K or more above the BV maximum"),
    "v3_H_residual_max": (None, 1e-12, "identity", "V3: the algebraic enthalpy row in every cell"),
    "v3_operator_residual_max": (None, 1e-8, "identity", "V3: the march solves the assembled FV system"),
}
for lab in ("VDR", "BV"):
    for q in ("Tmax", "zmax", "profile"):
        for e in ("min", "max"):
            B[f"v1_{lab}_{q}_order_{e}"] = (0.8, 1.2, "theory", "V1: first-order upwind, per quantity")
    for q in ("Tmax", "zmax"):
        B[f"v2_{lab}_{q}_gap_over_tol"] = (None, 1.0, "chosen", "V2: Richardson against Radau within the tolerance")
    B[f"k9_fv_{lab}_out_gap_K"] = (None, 1e-4, "identity", "K9 on the FV ladder: outlet at the Radau outlet")
EXACT = {"r2_n_smr_corner_has_1", "r1_n_cbal", "r1_n_xco", "r1_n_h2co", "r1_n_T2_cells", "r3_n_T0s_below_298", "k9_n_runs",
         "k11_n_bv_peaks", "r2_air_n_smr_corner_has_1", "r2_air_n_b2_common"}
MIN_MARGIN = {"k11_n_bv_peaks": 1.0, "k9_n_runs": 0.1}      # K from the 10 K threshold; ln units from the -18 cutoff
LOOSE = {k: 1e-5 for k in BASE if k.startswith(("v2_", "x_", "f_BV", "k11_bv_flip"))}
SMALL = {"r2_smr_xf_dist_max": 1e-6, **{k: 1e-4 for k in BASE if k.startswith("v2_") and k.endswith("_minus_radau")}}


def register(M):
    for name, v in M.items():
        if name.startswith("_") or name.endswith("__margin") or name == "r4_backward_error":
            continue
        if name in B:
            lo, hi, basis, note = B[name]
            claims.bound(name, v, min=lo, max=hi, basis=basis, note=note)
        elif name in EXACT:
            mg = M.get(name + "__margin")
            claims.exact(name, int(v), margin=mg, min_margin=None if mg is None else MIN_MARGIN.get(name, 1e-6))
        elif name.startswith(("r5_", "k10", "k11")):
            claims.value(name, v, rtol=1e-6)
        else:
            claims.value(name, v, rtol=LOOSE.get(name, 1e-7), atol=SMALL.get(name, 0.0))


register(BASE)
for text, name in (("22", "r3_surplus_min"), ("45", "r3_surplus_max"), ("1331", "r4_Tad1")):   # the opening's numbers
    claims.says(text, name)
print(f"{len(claims.metrics)} claims registered")

# %% [markdown]
# ### The break table
#
# Each row injects one defect through `Cfg` and reruns the parts of the study it reaches; the claims
# each row fails are counted. Three ladder defect rows use levels 1600-6400, and the T-form defect uses
# N = 1600. The break counts use the registered claims; matching clean three-level peak diagnostics
# are printed below the table.

# %%
SHORT = (1600, 3200, 6400)
MISREAD_R1 = ((("T5", "1", "F_t0"), "10409.40"), (("T7", "B", "p_t0"), "61.432"),
              (("T2", "industrial", "y_H2"), "0.465"), (("T3", "3", "F_CO"), "2567"))
MISREAD_R3 = ((("T3", "1", "T_out"), "1347"), (("T3", "2", "T_out"), "1512"), (("T3", "2", "T_max"), "1882"))
C0 = Cfg()
ROWS = [  # (label, configuration, parts rerun)
    ("control: clean rerun of R1-R4 and the Radau runs of R5", C0,
     ("r1", "r2", "r3", "air", "r4", "r5r", "probe", "slow")),
    ("C-bal without the CO2 fed", replace(C0, cbal_feed_co2=False), ("r1",)),
    ("x_CO from F_CO on Table 2's 3483 Nm3/h", replace(C0, F_CH4_basis=3483.0), ("r1",)),
    ("H2/CO allowance without the rounding of F_H2, F_CO", replace(C0, h2co_F_rounding=False), ("r1",)),
    ("Table 2 mole fractions on a dry basis", replace(C0, T2_basis="dry"), ("r1",)),
    ("four printed cells of R1 misread", replace(C0, override=MISREAD_R1), ("r1",)),
    ("printed outlet temperatures 5 K high", replace(C0, T_out_shift=5.0), ("r2", "air")),
    ("printed outlet temperatures 5 K low", replace(C0, T_out_shift=-5.0), ("r2", "air")),
    ("WGS intercept at the fitted mean", replace(C0, wgs_b2=BASE["r2_b2_mean"]), ("r2",)),
    ("VDR f3 as printed in the b2 interval", replace(C0, include_printed_VDR_f3=True), ("r2",)),
    ("feed at 550 K", replace(C0, T0=550.0), ("r3", "air")),
    ("methane/air columns without the nitrogen", replace(C0, air_nitrogen=False), ("air",)),
    ("outlets made by E6 with sensible enthalpies x 1.40", replace(C0, outlets="synthetic_phi"), ("r3",)),
    ("outlets made by E6 with the feed short by 0.13 of the combustion heat", replace(C0, outlets="synthetic_f1"),
     ("r3",)),
    ("VDR f1, f2 outlet and f2 peak temperatures read 100 K high", replace(C0, override=MISREAD_R3), ("r3",)),
    ("feed at 650 K (R4 and the T_ad,eq, T_comb of K9, K10)", replace(C0, T0=650.0), ("r4", "r5r")),
    ("JANAF constants halved", replace(C0, K_scale=0.5), ("r4",)),
    ("cp x 1.001 in the newton route only", replace(C0, cp_factor_newton=1.001), ("r4",)),
    ("printed T-form energy balance (FV at N = 1600)", replace(C0, energy_form="T", ladder=(1600,)), ("r5r", "r5fv")),
    ("no reduction factor in the VDR runs (n = 0)", replace(C0, n_red_vdr=0), ("r5r",)),
    ("sweep without the three fastest scales", replace(C0, scales=(0.066, 0.3)), ("r5r",)),
    ("trapezoidal source (second order), levels 1600-6400", replace(C0, quadrature="trapezoid", ladder=SHORT),
     ("r5fv", "check")),
    ("eta1 x 1.1 in the FV route only, levels 1600-6400", replace(C0, eta1_fv=0.055, ladder=SHORT),
     ("r5fv",)),
    ("peak from the hottest cell (a grid read-off), levels 1600-6400", replace(C0, peak_rule="argmax", ladder=SHORT),
     ("r5fv",)),
    ("E1 = 91 kJ/mol", replace(C0, E1=91.0e3), ("r5base",)),
    ("E1 = 89 kJ/mol, BV peak-excess crossing", replace(C0, E1=89.0e3), ("flip",)),
    ("no-peak probe at scale 0.66", replace(C0, probe_scale=0.66), ("probe",)),
    ("no-peak probe at scale 0.066", replace(C0, probe_scale=0.066), ("probe",)),
    ("both slow comparison scales at 0.66", replace(C0, slow_scale=0.66, outlet_scale=0.66), ("slow",)),
    ("disclosure scale at the sweep edge 6.6", replace(C0, disclose_scale=6.6), ("probe",)),
    ("probe activation energy at the chosen 90 kJ/mol", replace(C0, E1_probe=90.0e3), ("probe",)),
    ("combustion rate x 0.66 in the coarse-level runs", replace(C0, coarse_scale=0.66), ("coarse",)),
]


def study(cfg, part):
    """One part of the page's study under ``cfg``: the same functions as the baseline."""
    Mb, cvb = {}, {}
    if part in ("r1",):
        cvb, Mb = S.r1_audit(PR, cfg)
    elif part == "r2":
        cvb, Mb = S.r2_fingerprint(TH, PR, cfg)
    elif part == "r3":
        cvb, Mb = S.r3_energy(TH, PR, cfg)
    elif part == "air":
        Mb = S.air_columns(TH, PR, (BASE["r2_b2_interval_lo"], BASE["r2_b2_interval_hi"]), cfg)
    elif part in ("r4", "r5r"):
        c4, m4 = S.r4_equilibrium(TH, PR, CV["Q_b2_mean_8cols"], cfg)
        if part == "r4":
            Mb = m4
        else:
            Mb = S.r5_radau_claims(M0, c4["E_feed1_Tad_eq_K_p25331"], c4["E_feed1_T_comb_K"], cfg)[0]
    elif part == "r5base":
        Mb = S.r5_radau_claims(M0, CV["E_feed1_Tad_eq_K_p25331"], CV["E_feed1_T_comb_K"],
                               replace(cfg, scales=()), sweep=False)[0]
    elif part == "r5fv":
        Mb = S.r5_fv(M0, RPK, cfg)[0]
    elif part == "coarse":
        Mb = S.r5_coarse(M0, cfg)
    elif part == "check":
        Mb = S.r5_check(M0, cfg)
    elif part == "probe":
        Mb = S.r5_probe(M0, cfg)
    elif part == "slow":
        Mb = S.r5_slow(M0, cfg)
    elif part == "flip":
        Mb = S.r5_flip(M0, cfg)
    return Mb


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
    if not any(r_ == row for r_, _, _ in BREAK):
        claims.breaks(row, next(iter(claims.metrics)), float("nan"))
TIMES["break table"] = time.time() - _t

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
_bad = [(r_, m_) for r_, m_, c_ in BREAK if r_.startswith("control") and c_]
assert not _bad, f"a control row failed a claim: {_bad}"
print(f"{'injected defect':<62} {'claims failed':>13}")
for r_, _, _ in ROWS:
    print(f"{r_[:62]:<62} {sum(by_row.get(r_, [])):13d}")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught)
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}; rows with a part that raised: {', '.join(sorted(CRASH)) or 'none'}")
# the undefected three-level ladder the two short-ladder rows are compared with
_short = {}
for lab in ("VDR", "BV"):
    for q in ("Tmax", "zmax"):
        lv = BASE[f"_v2_{lab}_{q}_levels"][:3]
        o = np.log2(abs(lv[0] - lv[1]) / abs(lv[1] - lv[2]))
        ext = lv[2] - (lv[1] - lv[2]) / (2 ** o - 1)
        rad = BASE[f"r5_{lab}_{q}" if q == "Tmax" else f"r5_{lab}_zmax_mm"]
        tol = max(3 * abs(lv[2] - lv[1]), 1e-3)
        print(f"undefected 1600-6400 {lab} {q}: order {o:.3f}, Richardson minus Radau {ext - rad:+.4f} "
              f"(tolerance {tol:.4f})")
print(f"\nrun time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# ## What the numbers say

# %%
say("In <<n8:d>> of the 8 self-consistent outlet columns the steam-reforming quotient equals, within rounding, the "
    "equilibrium constant quoted with the Xu-Froment kinetics (page C2.1; the other column ends <<o8:.5f>> short of "
    "it), and all 8 fit one common water-gas shift constant, <<a:.1f>> to <<b:.1f>> % below that set's. Each of these "
    "outlets carries <<e:.0f>> to <<f:.0f>> kJ per mol of methane fed less enthalpy than the stated feed at 808 K. "
    "With NIST-JANAF thermochemistry an adiabatic bed at equilibrium would leave feed 1 at <<g:.0f>> K, <<i:.0f>> K "
    "above the printed VDR outlet and <<h:.0f>> K above the printed BV outlet. "
    "The common shift constant is $K_2 = \\exp(4400/T + b_2)$ with any $b_2$ in [<<c:.4f>>, <<d:.4f>>], and the "
    "equilibrium temperature is taken at the printed BV outlet pressure. No single tested "
    "feed temperature, heat-capacity factor or combustion-heat factor closes the consistent columns together. "
    "The fitted-constant change moves that temperature by <<j:.1f>> K. In the page's R5 model "
    "(Xu-Froment kinetics of C2.1, a chosen combustion rate), the listed Radau runs that burn their "
    "oxygen end within 1e-4 K of the adiabatic equilibrium temperature at 25.331 bar, and the BV scheme shows an "
    "interior peak more than 10 K above its outlet at <<p:d>> of <<np:d>> combustion scales, those above the "
    "computed crossing near × <<fl:.2f>>; these runs have their front far upstream of the printed one. At the scale "
    "<<s0:g>>, which puts the VDR peak near the printed position, the BV bed does not light, and at <<s1:g>>, near the printed BV outlet temperature, it has no interior peak. "
    "The page tests the "
    "printed outlets and the model structure, not the profiles. The paper reads its agreement with the "
    "industrial reformer as a sign that its equilibrium values are correct (p. 252). The paper reports no "
    "enthalpy check of its exit.",
    a=100 * (1 - BASE["r2_wgs_xf_max"]), b=100 * (1 - BASE["r2_wgs_xf_min"]), c=BASE["r2_b2_interval_lo"],
    d=BASE["r2_b2_interval_hi"], e=BASE["r3_surplus_min"], f=BASE["r3_surplus_max"], g=BASE["r4_Tad1"],
    h=BASE["r4_gap_BV1"], i=BASE["r4_gap_VDR1"], j=BASE["r4_K_auth_shift"], n8=BASE["r2_n_smr_corner_has_1"],
    o8=BASE["r2_smr_xf_dist_max"], p=BASE["k11_n_bv_peaks"], np=len(Cfg().scales), fl=BASE["k11_bv_flip_scale"],
    s0=Cfg().slow_scale, s1=Cfg().outlet_scale)

# %% [markdown]
# What the page does not claim: that the paper's profiles, peaks (1444, 1782 K), peak positions,
# coke rates or the exponent 12 were reproduced or tested; that the authors used any named
# constant (only that the eight WGS corner intervals share a $b_2$ interval); a cause of the energy deficit; that the
# industrial reformer violates anything (Table 2 lists no inlet temperature for it); that the R5
# kinetics are the paper's or valid at 2000 K, or that its peaks predict the paper's; that coking is
# negligible for feeds 2, 4 and 5; the feed temperature of
# the air runs. Trimm and Lam, Wagner and Froment and Dissanayake et al. were not consulted.

# %% [markdown]
# ## What pymrm adds
#
# pymrm solves the adiabatic equilibrium as one monolithic `newton` (six rows, `NumJac`) and the
# plug flow as first-order upwind finite volumes with an algebraic enthalpy row per cell, marched
# with one `newton` per cell, whose marched state is checked in the assembled
# `construct_convflux_upwind`/`construct_div` form; `checks.find_roots` locates bracketed roots,
# including the finite-volume spline peak near the hottest cell, and `checks.observed_orders` reads
# the ladder. Nothing here goes beyond scipy: R1-R3 use printed inputs and include bracketed roots
# for the R3 temperature repairs, R4 is done by scipy in the check values' second route, and the
# R5 sweep runs on scipy's Radau. What the page adds to D3.1 (a heated tube with
# resolved pellets), C2.1 (isothermal kinetics at 773-848 K), D3.7 (a cooled hot spot) and I1.9
# (an isothermal equilibrium without oxygen) is oxygen, an adiabatic energy balance, the switch
# between the two catalyst states, and an audit of a paper's printed outlets against
# thermochemistry.

# %% [markdown]
# ## Reuse
#
# - `model.adiabatic_equilibrium(thermo, feed_moles, p, Kfun)` gives the adiabatic SMR/WGS
#   equilibrium of a CH4/O2/H2O/CO2/H2 feed; pass another `Kfun` for other constants. It was tried for
#   O2/CH4 from 0.4 to 0.8, H2O/CH4 from 0 to 3, CO2/CH4 of 0 and 0.3, 1 to 60 bar and feeds at
#   600 to 1000 K, and converged for all of them; at O2/CH4 of 0.35 and less some feeds at 1 bar did
#   not converge. A feed it cannot solve raises an error, and so does air (N2 is not supported).
# - Solid carbon is left out of that equilibrium, so check `model.carbon_activity`: above 1, carbon
#   can form and the temperature is not that of the full equilibrium (values for dry feeds below).
# - H and OH radicals are left out too. Where the result is above about 2000 K (little steam, O2/CH4 near 0.8 and more) it is
#   too high, most at low pressure, and above the tried range such a value can come back without an error.
# - `model.outlet`, `quotients` and `studies.r2_fingerprint` compare printed-outlet quotients
#   with selected equilibrium correlations and test the overlap of the WGS intercept intervals;
#   `model.surplus`, `T_H` and `repairs` test its energy balance.
#   Use them before reading agreement of a simulated exit as validation of the program.
# - `model.PlugFlow` with `march` (pymrm) or `radau` (scipy) is the adiabatic plug flow with an
#   algebraic enthalpy row. Resolve the combustion front: the ladder here starts at
#   N = 1600 ($\beta$ = 10).
# - Carry enthalpy, not temperature: the Shomate ranges have enthalpy steps, and a T-form balance
#   drifts from the state-function balance.
# - Related pages: `D3.1`, `C2.1`, `I1.9`, `D3.7`, `D3.5`.

# %%
say("Dry methane/oxygen feeds at 808 K and 25 bar: O2/CH4 = 0.50 gives <<a:.1f>> K with a carbon activity of "
    "<<b:.2f>>; O2/CH4 = 0.40 gives <<c:.1f>> K with <<d:.2f>>, so there carbon can form.",
    a=BASE["r4_dry050_T"], b=BASE["r4_dry050_aC"], c=BASE["r4_dry040_T"], d=BASE["r4_dry040_aC"])

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

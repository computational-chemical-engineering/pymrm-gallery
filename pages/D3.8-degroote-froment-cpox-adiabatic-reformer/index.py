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
# description: "The printed outlets of an adiabatic CPOX reformer are reforming and shift equilibria of one set of constants, but none carries the enthalpy of the stated feed."
# categories: [sec:D, struct:S2, struct:S10, tier:T1, data:tier6]
# date: 2026-12-17
# ---
#
# # Catalytic partial oxidation of methane: equilibrium outlets that miss the energy balance
#
# **Catalog ID:** `D3.8` · **Structures:** `S2`, `S10` · **Tier:** T1
#
# De Groote and Froment (1996) simulate an adiabatic fixed bed on nickel in which methane is
# burned, reformed and shifted, with two states of the catalyst, and print the feeds and nine
# simulated outlet columns but none of the constants. This page asks what those printed numbers
# decide: whether the outlets are chemical equilibria, of which constants, whether they carry the
# enthalpy of the feed, and what the paper's model structure does when it is solved with the
# Xu-Froment kinetics and a combustion rate chosen by the page. It does not reproduce or test the
# paper's profiles.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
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
# multiplied by $(x_{O_2})^{12}$, so reforming starts only when the oxygen is nearly used; in the
# BV model combustion and reforming run in parallel (p. 249). They compare the exit with an
# industrial reformer and write (p. 252): "This indicates at least that the equilibrium values
# calculated in the simulation program are correct."
#
# The paper prints the feeds (Table 5: 808 K, 25.331 bar) and nine simulated outlet columns
# (Tables 3, 4 and 6), but no kinetic or equilibrium constant, heat capacity, reaction enthalpy or
# bed density, so its profiles (Figs. 1-14) cannot be rebuilt. The printed numbers can still be
# tested: against each other, against thermochemistry, and against the energy balance of an
# adiabatic bed.

# %% [markdown]
# ## The published model
#
# Reactions (p. 246): (1) CH4 + 2 O2 -> CO2 + 2 H2O; (2) CH4 + H2O = CO + 3 H2;
# (3) CH4 + 2 H2O = CO2 + 4 H2; (4) CO + H2O = CO2 + H2; (5)-(8) coking and gasification.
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
# Nothing is read from a figure. The industrial column of Table 2 (natural gas, inlet temperature
# not printed) gets no verdict.
#
# **CHOSEN by the page** (not printed, not credited to the source):
# - NIST-JANAF thermochemistry for every enthalpy and equilibrium constant, through the NIST
#   WebBook Shomate rows of every range (route A); the JANAF tables through splines (route B) and
#   the Smith-Van Ness-Abbott heat capacities of page H1.5 (with JANAF O2) as data bands.
# - $R$ = 8.314462618 J/(mol K); 22.414 Nm3/kmol.
# - The correlation $K_1 = \exp(-26830/T + 30.114)$ bar², $K_2 = \exp(4400/T - 4.036)$ of page
#   C2.1 as "the set quoted with the Xu-Froment kinetics" (Xu and Froment print no constants).
# - The corner rule (all $2^n$ corners of the half-unit box) and the thresholds of the claims.
# - For R5 only: $r_5..r_8 = 0$ (coking kinetics unpublished), constant $p$, the energy balance in
#   conservative form (an algebraic enthalpy row), $\rho_b$ = 1177.6 kg/m³ (page D3.1's catalyst),
#   Xu-Froment activity 1 with page C2.1's Tables 5-6, combustion = Table 1's first term with
#   $A_1$ = 1 kmol/(kg_cat s (mol-%)²) and $E_1$ = 90 kJ/mol (Trimm and Lam's values were not
#   consulted), the sweep values, the stretched grid $\beta$ = 10 and the peak rule (a spline
#   through the cell temperatures, the root of its derivative).
# - For R5 (CHOSEN): the finite-volume ladder N = 1600, 3200, 6400, 12800 (coarser levels carry large
#   first-order errors at the inlet front, see Validation) and the combustion-rate sweep on the Radau
#   route with a finite-volume ladder at its fastest scale (cost).

# %% [markdown]
# ## The data
#
# - `degroote-1996-printed-tables.csv`: Tables 2-7 as printed strings, read on 300 dpi page images
#   (the PDF is a scan whose text layer is garbled). Every verdict is computed from these strings.
# - `nist-webbook-shomate.csv`, `nist-janaf-tables.csv`: NIST-JANAF reference data (Chase 1998).
#   The Shomate ranges meet with small enthalpy steps (CH4 -12.9 J/mol at 1300 K): the page
#   carries enthalpy, never temperature, in its energy balances.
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
# H2/CO from $F_{H_2}/F_{CO}$. A cell counts as consistent when the difference is within the sum of the
# half units of every printed number it combines.

# %%
say("Carbon balance within its allowance in <<a:d>> of 9 columns, CO conversion against $F_{CO}$ in <<b:d>> of 9, "
    "H2/CO against $F_{H_2}/F_{CO}$ in <<c:d>> of 9; Table 2's model mole fractions recomputed from Tables 3 and 4 "
    "lie within half a unit in <<d:d>> of 10 cells. Each count is cell by cell. The one column that fails is VDR "
    "feed 3 (Table 3): its carbon balance is <<e:.1f>> half-units off and its $x_{CO}$ = 73.28 is <<f:.1f>> "
    "allowances from its own $F_{CO}$, so one of its printed entries is a misprint; it is judged under both "
    "readings and left out of every statement over the columns below. Table 2 prints $F^0_{CH_4}$ = 3483 Nm3/h "
    "while the feed-1 runs carry <<g:.6f>> times that. \"25 bar\" in the text is 25 atm (Table 5: 25.331 bar). "
    "Feed B's printed 61.423 bar with the partial pressures of feed 2 implies air with <<h:.4f>> % O2. "
    "The industrial column is natural gas: its H/C is at most <<i:.3f>> at every rounding corner against 6.8 "
    "for the feed of Table 2.",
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
    "<<f:.5f>> (corners <<g:.5f>> to <<h:.5f>>), the same shortfall in every column: one intercept $b_2$ in "
    "$K_2 = \\exp(4400/T + b_2)$ fits all 8 columns jointly, from <<i:.5f>> to <<j:.5f>> (mean <<k:.5f>>), "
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
say("No printed outlet carries the enthalpy of the 808 K feed: the surplus is <<a:.2f>> to <<b:.2f>> kJ per mol "
    "CH4 in the 8 consistent columns, <<c:.1f>> to <<d:.1f>> % of the standard combustion heat of the burned methane. "
    "The smallest corner minimum, after subtracting the enthalpy the coke could carry at the printed $T_{max}$ "
    "(at most <<e:.2f>> kJ) and the SVNA band (at most <<f:.2f>> kJ), is still <<g:.1f>> kJ. Closing the "
    "enthalpy would need $T_{out}$ = <<h:.1f>> K for VDR feed 1 (printed 1247 K) and <<i:.1f>> K for BV feed 1 "
    "(printed 1210 K). No single repair closes the columns together: $\\varphi$ runs from <<j:.4f>> to <<k:.4f>> "
    "and $f_1$ from <<l:.4f>> to <<m:.4f>>, spreads <<n:.0f>> and <<o:.0f>> times the largest corner half-width; "
    "$T_0^*$ runs from <<p:.1f>> to <<q:.1f>> K, and <<r:d>> of 8 columns would need a feed below 298.15 K. "
    "The page names no cause of the deficit.",
    a=BASE["r3_surplus_min"], b=BASE["r3_surplus_max"], c=BASE["r3_surplus_pct_comb_min"],
    d=BASE["r3_surplus_pct_comb_max"], e=BASE["r3_coke_bound_max"], f=BASE["r3_svna_band_max"],
    g=BASE["r3_surplus_margin_min"], h=BASE["r3_VDR_f1_T_H"], i=BASE["r3_BV_f1_T_H"], j=BASE["r3_phi_min"],
    k=BASE["r3_phi_max"], l=BASE["r3_f1_min"], m=BASE["r3_f1_max"], n=BASE["r3_phi_spread_over_hw"],
    o=BASE["r3_f1_spread_over_hw"], p=BASE["r3_T0s_min"], q=BASE["r3_T0s_max"], r=BASE["r3_n_T0s_below_298"])

# %% [markdown]
# ### R4: the adiabatic equilibrium of the printed feeds
#
# With all oxygen burned and SMR and WGS at equilibrium, the outlet of an adiabatic bed long
# enough is fixed by the feed: three element balances, two equilibria and the enthalpy row (E6),
# solved by pymrm `newton`. Its oxygen against H2/H2O at this temperature has a partial pressure
# below 1e-14 bar and is dropped; the carbon activities stay below 1, so no carbon is formed.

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
    "constants do not explain the gap: with C2.1's correlation and the fitted mean $b_2$ (the set the outlets "
    "fingerprint) $T_{ad,eq}$ moves by <<h:.2f>> K, with C2.1's correlation as published by <<i:.2f>> K. "
    "At equilibrium H2/CO = <<j:.4f>> and the carbon activity by methane cracking is <<k:.4f>>. With combustion "
    "only (all O2 burns methane to CO2 and H2O) the bed would reach <<l:.1f>> K. The newton route agrees with "
    "the nested bracketed route within 1e-6 K (here <<m:.0e>> K).",
    a=BASE["r4_Tad1"], b=BASE["r4_gap_BV1"], c=BASE["r4_gap_VDR1"], d=BASE["r4_gap_min_corner"],
    e=BASE["r4_Tad3"], f=BASE["r4_gap_BV3"], g=BASE["r4_gap_VDR3"], h=BASE["r4_K_auth_shift"],
    i=BASE["r4_K_c21_shift"], j=BASE["r4_eq_H2_CO"], k=BASE["r4_aC_crack"], l=BASE["r4_Tcomb"],
    m=max(BASE["v4_newton_minus_nested_K"], 1e-12))

# %% [markdown]
# ### R5: the paper's model structure in pymrm
#
# E8 with the chosen combustion rate, feed 1 at 25.331 bar: VDR ($n$ = 12, 3 m) and BV ($n$ = 0, 6 m).
# The temperature peak depends on the combustion constants the paper does not print; the outlet,
# when the oxygen is burned and the bed is long enough, does not. These are statements about the
# chosen model class (A1, E1, $\rho_b$, $n$ and the bed lengths as stated), not about the paper's
# profiles, whose peaks (1444 K VDR, 1210 K BV) the page does not test. The paper states (p. 253) that the
# maximum temperature "is much higher when total combustion and steam reforming occur consecutively", and
# (pp. 253-254) "Since all reactions occur simultaneously in the BV-model, a plateau is observed in the
# predicted temperature profile, instead of a peak." The sweep below tests the second sentence for the
# chosen rate and the scales listed, and locates where the BV peak appears.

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
    "(Radau). Across the combustion scales × <<sc>> (the sweep runs on the Radau route; a finite-volume "
    "ladder at the fastest scale is below) the VDR peak lies between $T_{ad,eq}$ and $T_{comb}$, at least "
    "<<e:.1f>> K above the first and <<f:.1f>> K below the second (the $T_{comb}$ bound assumes a non-negative "
    "net reforming extent along the bed), and at least <<g:.1f>> K above the BV maximum over these scales; "
    "the margin falls with the scale and its minimum is at the fastest scale swept, with <<m13:.1f>> K at "
    "× <<s13:.1f>>, below the 50 K threshold. The BV scheme shows an interior peak more than 10 K above its "
    "outlet at <<h:d>> of <<n:d>> scales, those above × <<fl:.3f>> (largest excess <<i:.1f>> K), and none at the "
    "slower scales. At × <<ps:.1f>> the BV bed burns <<pb:.2f>> % of its oxygen and has no peak (excess "
    "<<pe:.1f>> K): the plateau of the paper's sentence holds there, and parallel reactions alone do not "
    "remove the peak once combustion is fast enough. With $E_1$ = <<e1:.0f>> kJ/mol (rate matched at the feed "
    "temperature) the BV bed has no peak at scale 1 either (excess <<e1x:.1f>> K). The count, the crossing and "
    "the margins hold for the chosen $A_1$ and $E_1$. **Identity (labelled):** every Radau run that burns its "
    "oxygen ($\\ln(1 - x_{O_2,out}) < -18$, <<j:d>> runs) ends within 1e-4 K of $T_{ad,eq}$ at 25.331 bar "
    "(here <<k:.1e>> K). This holds for any model of the class with the conservative energy form; it is not a "
    "test of the kinetics. The $c_p$ form of the paper's energy equation, marched on the same VDR bed, ends "
    "<<tf:+.3f>> K from the enthalpy form at the outlet.",
    a=BASE["r5_VDR_Tmax"], b=BASE["r5_VDR_zmax_mm"], c=BASE["r5_BV_Tmax"], d=BASE["r5_BV_zmax_mm"],
    sc=", ".join(f"{x:g}" for x in Cfg().scales), n=len(Cfg().scales),
    e=BASE["k10_vdr_minus_tad_min"], f=BASE["k10_tcomb_minus_vdr_min"], g=BASE["k10_vdr_minus_bv_min"],
    m13=BASE["k10_vdr_minus_bv_disclosed_K"], s13=Cfg().disclose_scale, fl=BASE["k11_bv_flip_scale"],
    h=BASE["k11_n_bv_peaks"], i=BASE["k11_bv_peak_excess_max"], ps=Cfg().probe_scale,
    pb=BASE["k11_bv_o2_burned_probe_pct"], pe=BASE["k11_bv_excess_probe_K"], e1=Cfg().E1_probe / 1e3,
    e1x=BASE["k11_bv_excess_E1probe_K"], j=BASE["k9_n_runs"], k=BASE["k9_max_gap_K"],
    tf=CV["P_VDR_Tout_Tform_minus_Hform_K"])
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
    "companion, here). The ladder starts at N = 1600 (CHOSEN) because the coarse levels carry large "
    "first-order errors at the inlet front: the hottest BV cell is <<e:.1f>> K at N = <<n1:d>> and <<f:.1f>> K "
    "at N = <<n2:d>> against the Radau peak <<d:.1f>> K, first-order truncation (error ratio <<r:.2f>> over a "
    "refinement of <<q:d>>). At the sweep's fastest scale (× <<fs:.1f>>, BV) a finite-volume ladder "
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
# (fixed before the run) with their margin printed above; counts carry their distance to the threshold.

# %%
B = {  # name: (min, max, basis, note)
    "r2_smr_xf_dist_max": (None, 0.005, "chosen", "K2: each SMR corner interval within 0.005 of 1 (C2.1's K1)"),
    "x_sweep_fv_order_min": (0.8, 1.2, "theory", "FV cross-check ladder at the fastest scale: first-order upwind"),
    "x_sweep_fv_order_max": (0.8, 1.2, "theory", "FV cross-check ladder at the fastest scale: first-order upwind"),
    "x_sweep_fv_ext_minus_radau_K": (None, 0.1, "chosen", "Richardson peak of the cross-check ladder within 0.1 K of Radau"),
    "v1_roundoff_order_shift_max": (None, 4e-4, "chosen", "round-off companion: orders from single-precision copies"),
    "k11_bv_excess_probe_K": (None, 10.0, "chosen", "K11: no BV peak above the outlet by 10 K at the slow probe scale"),
    "k11_bv_o2_burned_probe_pct": (99.5, None, "chosen", "K11: the BV bed burns 99.5 % of its O2 at the probe scale"),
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
    "k11_n_bv_peaks": (1, None, "chosen", "K11: BV interior peak 10 K above T_out at one scale or more"),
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
EXACT = {"r2_n_smr_corner_has_1", "r1_n_cbal", "r1_n_xco", "r1_n_h2co", "r1_n_T2_cells", "r3_n_T0s_below_298", "k9_n_runs"}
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
            claims.exact(name, int(v), margin=mg, min_margin=None if mg is None else 1e-6)
        elif name.startswith(("r5_", "k10", "k11")):
            claims.value(name, v, rtol=1e-6)
        else:
            claims.value(name, v, rtol=LOOSE.get(name, 1e-7), atol=SMALL.get(name, 0.0))


register(BASE)
print(f"{len(claims.metrics)} claims registered")

# %% [markdown]
# ### The break table
#
# Each row injects one defect through `Cfg` and reruns the parts of the study it reaches; the claims
# each row fails are counted. Rows on the finite-volume ladder use the three levels 1600-6400 and
# are compared with the same three levels without the defect (printed below the table).

# %%
SHORT = (1600, 3200, 6400)
MISREAD_R1 = ((("T5", "1", "F_t0"), "10409.40"), (("T7", "B", "p_t0"), "61.432"),
              (("T2", "industrial", "y_H2"), "0.465"), (("T3", "3", "F_CO"), "2567"))
MISREAD_R3 = ((("T3", "1", "T_out"), "1347"), (("T3", "2", "T_out"), "1512"), (("T3", "2", "T_max"), "1882"))
C0 = Cfg()
ROWS = [  # (label, configuration, parts rerun)
    ("control: clean rerun of R1-R4", C0, ("r1", "r2", "r3", "r4")),
    ("C-bal without the CO2 fed", replace(C0, cbal_feed_co2=False), ("r1",)),
    ("x_CO from F_CO on Table 2's 3483 Nm3/h", replace(C0, F_CH4_basis=3483.0), ("r1",)),
    ("H2/CO allowance without the rounding of F_H2, F_CO", replace(C0, h2co_F_rounding=False), ("r1",)),
    ("Table 2 mole fractions on a dry basis", replace(C0, T2_basis="dry"), ("r1",)),
    ("four printed cells of R1 misread", replace(C0, override=MISREAD_R1), ("r1",)),
    ("printed outlet temperatures 5 K high", replace(C0, T_out_shift=5.0), ("r2",)),
    ("printed outlet temperatures 5 K low", replace(C0, T_out_shift=-5.0), ("r2",)),
    ("WGS intercept at the fitted mean", replace(C0, wgs_b2=BASE["r2_b2_mean"]), ("r2",)),
    ("VDR f3 as printed in the b2 interval", replace(C0, include_printed_VDR_f3=True), ("r2",)),
    ("feed at 550 K", replace(C0, T0=550.0), ("r3",)),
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
say("**Every consistent printed outlet is a chemical equilibrium at its printed temperature, of one set of "
    "constants: the steam-reforming quotient meets the correlation quoted with the Xu-Froment kinetics within "
    "the rounding of the printed numbers in <<n8:d>> of 8 consistent columns and within <<o8:.5f>> of 1 in the "
    "other, and the shift quotient sits "
    "<<a:.1f>> to <<b:.1f>> % below C2.1's constant in every one (one $b_2$ in [<<c:.4f>>, <<d:.4f>>] fits all "
    "eight). Those constants lie below NIST-JANAF values. But no outlet carries the enthalpy of the 808 K feed: "
    "each is short by <<e:.0f>> to <<f:.0f>> kJ per mol of methane fed, so the adiabatic equilibrium of feed 1 is "
    "<<g:.0f>> K, <<h:.0f>> K above the printed BV outlet and <<i:.0f>> K above the VDR outlet, and no single feed "
    "temperature, heat-capacity factor or combustion-heat factor closes the columns. The constants move that "
    "temperature by <<j:.1f>> K. Solved with pymrm in the paper's model structure (Xu-Froment kinetics of C2.1, "
    "a chosen combustion rate), every run that burns its oxygen ends at that adiabatic equilibrium (an identity "
    "of the conservative form), and the BV scheme shows a peak at <<p:d>> of <<np:d>> combustion scales, those above × <<fl:.2f>>.** The page tests the "
    "printed outlets and the model structure, not the profiles. The paper reads its agreement with the "
    "industrial reformer as a sign that its equilibrium values are correct (p. 252). The printed outlets are "
    "equilibria, of constants other than JANAF's, at temperatures <<i:.0f>> to <<h:.0f>> K (feed 1) below the adiabatic equilibrium of the "
    "stated feed, so agreement at the exit does not test the energy balance.",
    a=100 * (1 - BASE["r2_wgs_xf_max"]), b=100 * (1 - BASE["r2_wgs_xf_min"]), c=BASE["r2_b2_interval_lo"],
    d=BASE["r2_b2_interval_hi"], e=BASE["r3_surplus_min"], f=BASE["r3_surplus_max"], g=BASE["r4_Tad1"],
    h=BASE["r4_gap_BV1"], i=BASE["r4_gap_VDR1"], j=BASE["r4_K_auth_shift"], n8=BASE["r2_n_smr_corner_has_1"],
    o8=BASE["r2_smr_xf_dist_max"], p=BASE["k11_n_bv_peaks"], np=len(Cfg().scales), fl=BASE["k11_bv_flip_scale"])

# %% [markdown]
# What the page does not claim: that the paper's profiles, peaks (1444, 1782 K), peak positions,
# coke rates or the exponent 12 were reproduced or tested; that the authors used any named
# constant (only that one $b_2$ interval fits all columns); a cause of the energy deficit; that the
# industrial reformer violates anything (its inlet temperature and gas are not printed); that the R5
# kinetics are the paper's or valid at 2000 K, or that its peaks predict the paper's; that coking is
# negligible for feeds 2, 4 and 5; anything from the air feeds beyond the inferred O2 fraction. Trimm
# and Lam, Wagner and Froment and Dissanayake et al. were not consulted.

# %% [markdown]
# ## What pymrm adds
#
# pymrm solves the adiabatic equilibrium as one monolithic `newton` (six rows, `NumJac`) and the
# plug flow as first-order upwind finite volumes with an algebraic enthalpy row per cell, marched
# with one `newton` per cell, whose marched state is checked in the assembled
# `construct_convflux_upwind`/`construct_div` form; `checks.find_roots` locates every crossing and
# peak and `checks.observed_orders` reads the ladder. Nothing here goes beyond scipy: the verdicts
# of R1-R3 are closed forms on printed numbers, R4 is done by scipy in the check values' second
# route, and the R5 sweep runs on scipy's Radau. What the page adds to D3.1 (a heated tube with
# resolved pellets), C2.1 (isothermal kinetics at 773-848 K), D3.7 (a cooled hot spot) and I1.9
# (an isothermal equilibrium without oxygen) is oxygen, an adiabatic energy balance, the switch
# between the two catalyst states, and an audit of a paper's printed outlets against
# thermochemistry.

# %% [markdown]
# ## Reuse
#
# - `model.adiabatic_equilibrium(thermo, feed_moles, p, Kfun)` gives the adiabatic SMR/WGS
#   equilibrium of any CH4/O2/H2O/CO2/H2 feed; pass another `Kfun` for other constants.
# - `model.outlet`, `quotients` and `studies.r2_fingerprint` test whether a printed outlet is an
#   equilibrium and of which constants; `model.surplus`, `T_H` and `repairs` test its energy balance.
#   Use them before reading agreement of a simulated exit as validation of the program.
# - `model.PlugFlow` with `march` (pymrm) or `radau` (scipy) is the adiabatic plug flow with an
#   algebraic enthalpy row. Resolve the combustion front: the ladder here starts at
#   N = 1600 ($\beta$ = 10).
# - Carry enthalpy, not temperature: the Shomate ranges have enthalpy steps, and a T-form balance
#   drifts from the state-function balance.
# - Related pages: `D3.1`, `C2.1`, `I1.9`, `D3.7`, `D3.5`.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

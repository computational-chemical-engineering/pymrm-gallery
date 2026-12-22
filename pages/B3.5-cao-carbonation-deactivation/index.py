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
# title: "CaO carbonation deactivation: does the temperature law carry its own fits?"
# description: "Criado, Arias and Abanades (2018) propose, for the Grasa-Abanades decay curve, a three-constant law (eq 6) for the same temperatures as their per-temperature fits. The page tests what the 13 printed constants decide: eq 6 ties k X_r to one value at every temperature, the note's own table does not, and over N = 1 to 10, the cycles the note measured, the two still track each other while their asymptotes differ."
# categories: [sec:B, struct:S1, tier:T1, data:tier2, phase:gas-solid]
# date: 2026-12-09
# ---
#
# # CaO carbonation deactivation: does the temperature law carry its own fits?
#
# **Catalog ID:** `B3.5` · **Structures:** `S1` (eq 5 as an initial-value problem in the cycle number $N$) · **Tier:** T1
#
# The CO2 carrying capacity of a CaO sorbent falls from cycle to cycle. Grasa and Abanades (2006) described that decay with one curve in two constants, the deactivation constant $k$ and the residual conversion $X_r$.
# Criado, Arias and Abanades (2018) refit that curve at five carbonation temperatures (a table inside their Figure 2) and propose a law in three constants, eq 6, for the same temperatures, from a product-layer model (eqs 2 to 5).
# This page holds the note to what it prints: does eq 6 follow from eqs 2 to 5, and does it carry the note's own per-temperature fits? The points behind the fits are printed only as figure markers, so the page uses the equations and the printed
# numbers, nothing digitised.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.22.10"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "B3.5-cao-carbonation-deactivation"  # equals the page directory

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
# Imports. pymrm contributes newton (one implicit step of eq 5, one unknown, analytic Jacobian) and observed_orders (the
# step ladder). The closed forms and second routes in closed_form.py use numpy and scipy only.
import re
import time

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm import NewtonBreakdown
from pymrm.checks import observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import closed_form as cf
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt_ = m.group(1).partition(":")
        return format(v[name], fmt_)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))

# %% [markdown]
# ## Background
#
# **Source read (reprint route).** Y. A. Criado, B. Arias, J. C. Abanades, *Effect of the Carbonation Temperature on the CO2 Carrying Capacity of CaO*, Ind. Eng. Chem. Res. **57**(37), 12595-12599 (2018), Research Note,
# doi 10.1021/acs.iecr.8b02111 (the standard ACS form, not resolved against Crossref), read in full from 300 ppi page images (5 pages; journal page = PDF page + 12594). **What it prints:** the decay curve as its eq 1
# (p. 12597), attributed as "the equation proposed by Grasa et al."; the product-layer model, eqs 2 to 5 (p. 12597); eq 6 and its three constants in the body text below Figure 3 (p. 12598); the table inside the Figure 2 image, $k$ and $X_r$ of eq 1
# fitted at 725, 650, 550, 500 and 450 °C (p. 12596); the 650 °C fit of the 5 min capacity $X_N$ and the two values it quotes from the literature (p. 12597). **What it does not print:** the value of $R$, the fit method, weights or
# uncertainties of the table and of eq 6, the initial value from which eq 5 is integrated, the $(X_{K\text{-}D})_N$ points as numbers (Figures 1 to 3 show markers only), and $X_N$ at any temperature but 650 °C.
#
# **Origin, checked.** G. S. Grasa, J. C. Abanades, *CO2 capture capacity of CaO in long series of carbonation/calcination cycles*, Ind. Eng. Chem. Res. **45**(26), 8846-8851 (2006), doi 10.1021/ie0606946: reference 15 of the note, read for this check from the page images (6 pages, 8846 to 8851): eq 5 on p. 8850 is the form of the note's eq 1, and Table 1 (p. 8850; limestone, calcination below 950 °C for at most 20 min, carbonation at 650 °C) prints $k$ = 0.52, $X_r$ = 0.075, the two values the note quotes. Its eq 4 (p. 8850) integrates the decay with the same minus sign and the same start, $X$ = 1 at $N$ = 0, that this page chooses for the note's eq 5.
# The page takes from it only these: the form of eq 1, the two values, and the sign and start of its eq 4. It claims nothing else about the 2006 paper.
#
# **The claim under test.** The note says eq 6 follows "by integrating eq 5 with N" (p. 12597), that it is "analogous to eq 1" (p. 12598), and that "A reasonable good agreement" with the measured points is obtained with its three
# constants (p. 12598), with eqs 2 to 6 holding "between 450 and 725 °C". The points are not printed, so the page cannot test the agreement with the data. It tests what the printed material decides: **does eq 6 follow from eqs 2 to 5,
# and does it carry the note's own per-temperature fits (the Figure 2 table)?** Choices of the page are labelled CHOSEN where they enter.

# %% [markdown]
# ## The published model
#
# The note's symbols; $T$ in K inside every exponential.
#
# | eq (page) | as printed | role on this page |
# |---|---|---|
# | 1 (p. 12597) | $X_N = \dfrac{1}{\frac{1}{1 - X_r} + kN} + X_r$ | the decay curve; fitted to $X_N$ at 650 °C and to $(X_{K\text{-}D})_N$ at five $T$ (Figure 2 table) |
# | 2 (p. 12597) | $h_{K\text{-}D} = \dfrac{(X_{K\text{-}D})_N}{S_N}\dfrac{V^M_{CaCO_3}\rho_{CaO}}{M_{CaO}} = \dfrac{(X_{K\text{-}D})_N}{S_N}\kappa_{CaO}$ | conversion proportional to product-layer thickness |
# | 3 (p. 12597) | $h_{K\text{-}D}(T) = h_0 \exp(-E_h/RT)$ | Arrhenius thickness |
# | 4 (p. 12597) | $\dfrac{d(S/S_0)}{dN} = k'\left(\dfrac{S}{S_0} - \dfrac{S_r}{S_0}\right)^2$ | second-order surface decay |
# | 5 (p. 12597) | $\dfrac{dX_{K\text{-}D}}{dN} = \dfrac{k'\kappa_{CaO}}{S_0 h_0 \exp(-E_h/RT)}\left(X - \dfrac{S_r h_0 \exp(-E_h/RT)}{\kappa_{CaO}}\right)^2$ | eqs 2 to 4 combined; groups $\alpha_k = k'\kappa_{CaO}/(S_0h_0)$, $\beta_r = S_r h_0/\kappa_{CaO}$ |
# | 6 (p. 12598) | $(X_{K\text{-}D})_N(T) = \dfrac{1}{\frac{1}{1 - \beta_r e^{-E_h/RT}} + N\alpha_k e^{E_h/RT}} + \beta_r e^{-E_h/RT}$ | the temperature law; $k(T) = \alpha_k e^{E_h/RT}$, $X_r(T) = \beta_r e^{-E_h/RT}$ (p. 12598) |
#
# | symbol | meaning | code |
# |---|---|---|
# | $X_N$ | CO2 carrying capacity after 5 min of carbonation in cycle $N$ (mol CO2 / mol CaO) | `XN` (R4) |
# | $(X_{K\text{-}D})_N$ | capacity at the end of the fast, kinetically controlled stage | `X` |
# | $k$, $X_r$ | deactivation constant and residual conversion of eq 1 | `k`, `xr` |
# | $K$, $X_r(T)$ | $k(T)$ and $X_r(T)$ of eq 6 | `cf.k6`, `cf.xr6` |
# | $\alpha_k$, $\beta_r$, $E_h$ | the three constants of eq 6 | `CONST["alpha_k"]`, `CONST["beta_r"]`, `CONST["E_h"]` |
# | $N_p$ | pole of eq 5 with its printed sign | `cf.n_pole` |
# | $N^*$ | cycle at which the decaying part of eq 1 equals $X_r$ | `cf.n_star` |
#
# **Re-derived on this page.** (D1) Eq 5 follows exactly from eqs 2 to 4 at fixed $T$, with the sign of eq 4: eq 2 gives $X = S h/\kappa$ (the note assumes $S_N$ identical in all experiments, p. 12597). (D2) With
# $u = 1/(X - X_r)$, eq 5 with a **minus** sign, $dX/dN = -K(X - X_r)^2$, gives $u' = K$ and from $X(0) = 1$ exactly eq 6. With the printed (plus) sign $u' = -K$, and $u$ reaches 0 at the pole $N_p = 1/(K(1 - X_r))$.
# (D3) Eq 2 at $N = 0$ gives $X_0 = S_0 h(T)/\kappa$, so $K X_0 = k'$ at every $T$, and eq 5 integrated from that $X_0$ gives curves at different $T$ that are proportional to $h(T)$. Eq 6 instead starts every $T$ at $X(0) = 1$,
# which eq 2 allows only with $E_h = 0$: "analogous to eq 1" (the note's words) is accurate; "by integrating eq 5" holds with $X(0) = 1$ assumed. (D4) Eq 6 fixes $k(T)\,X_r(T) = \alpha_k\beta_r$ at every $T$, and gives $\ln k$ and $\ln X_r$
# slopes $+E_h/R$ and $-E_h/R$ in $1/T$: one energy for both columns. (D5) $N^* = (1/X_r - 1/(1 - X_r))/k$.
#
# **Misprints and ambiguities (as printed, corrected, evidence).** M1: eqs 4 and 5 print no minus sign; a decay needs $d(S/S_0)/dN < 0$, and eq 6 is the integral only with the minus sign (D2); with the printed sign the solution has a pole
# (R1). Eq 6 agrees with the minus sign. M2: $M_{CaO}$ is called "molecular volume" (p. 12597 and the nomenclature) with units kg/kmol: it is the molar mass.
# M3: eq 5 writes $dX_{K\text{-}D}/dN$ on the left and $X$ in the bracket: the same quantity. M4: "Grasa et al." for a two-author paper (reference 15). A1: "the table attached to the figure" (p. 12597) is the table inside the Figure 2 image.
# A2: the 650 °C values of R4 are for $X_N$ (5 min); the table and eq 6 are for $(X_{K\text{-}D})_N$: different quantities. A3: the note does not say whether eq 6 was fitted to the points or to the table.

# %% [markdown]
# ## Parameters and assumptions
#
# Every constant below names the document it came from. **CHOSEN** on this page, with the reason: $R$ = 8.314462618 J/(mol K) (the note prints no value); $T$[K] = $T$[°C] + 273.15; the minus sign of eq 5 and $X(0) = 1$
# (the only reading under which eq 6 is the integral of eq 5, D2); the rounding model (a printed entry stands for half a unit of its last digit either side; for $\lambda^*$ the larger of the two log half-widths); unweighted least squares on
# all five $T$ for the Arrhenius slopes (the note prints no weights); the variant without 725 °C (the note picks that point by a different rule, "the time at which the reaction rate starts to sharply decrease", p. 12597);
# the window $N$ = 1 to 10 (the note's ten cycles) and $N$ = 60 for plots; the thresholds of verdicts (d) and (e); and the step ladder of the march. Every threshold was fixed before the run.

# %%
C0 = dict(cf.CONST)
print(f"eq 6 constants (Criado et al. 2018, text p. 12598): alpha_k = {C0['alpha_k']:.3g}, beta_r = {C0['beta_r']:.3g}, E_h = {C0['E_h']:.4g} J/mol")
print(f"650 degC X_N fits (Criado et al. 2018, p. 12597): k = {C0['k_2018']}, X_r = {C0['xr_2018']}; Grasa & Abanades (2006), Table 1, p. 8850 (quoted by Criado et al. 2018, p. 12597): k = {C0['k_2006']}, X_r = {C0['xr_2006']}")
print(f"eq 2 factors (Criado et al. 2018, p. 12597): V_CaCO3 = {C0['V_CaCO3']} m3/kmol, rho_CaO = {C0['rho_CaO']:g} kg/m3, M_CaO = {C0['M_CaO']:g} kg/kmol, kappa_CaO printed {C0['kappa_printed']}")
print(f"CHOSEN: R = {C0['R']} J/(mol K), T0 = {C0['T0']} K, window N = 1..{C0['n_window']}, plots to N = {C0['n_plot']}, "
      f"ladder h = {C0['h0']} / 2^k, k = 0..{C0['levels'] - 1}")

# %% [markdown]
# ## The data
#
# `data/criado-2018-fig2-table.csv` holds the ten numbers of the table printed inside the Figure 2 image (p. 12596): $k$ and $X_r$ of eq 1 fitted to $(X_{K\text{-}D})_N$ at five temperatures. They are **printed numbers read from the
# figure image** at 300 ppi, stored as printed strings, not digitised points; the text layer of the PDF does not contain them. They are fitted parameters, not measurements, and their uncertainty is not printed. The markers and
# curves of Figures 1 to 3 are not read and carry nothing on this page. `data/check_values.csv` holds the check values (their count is printed below), computed from the equations by a script of the build plan (numpy and scipy,
# no pymrm, no page code); they compare nothing with a printed number.

# %%
TAB_DF = load_data("criado-2018-fig2-table.csv", page=PAGE, dtype=str)
TAB0 = cf.table_from_frame(TAB_DF)
print(cite_data(load_meta("criado-2018-fig2-table.csv", page=PAGE)))
print(cite_data(load_meta("check_values.csv", page=PAGE)))
print(TAB_DF.to_string(index=False))

# %% [markdown]
# ## PyMRM implementation
#
# `model.py` integrates eq 5, $dX/dN = sK(X - X_r)^2$, from $X(0)$ to $N$ = 10 by the theta-method ($\theta = 1/2$, Crank-Nicolson), one `pymrm.newton` solve per step (one unknown, analytic Jacobian $1 - h\theta\, 2sK(X - X_r)$;
# `success` checked at every step, `NewtonBreakdown` caught and reported as a step with no solution). $s = -1$ is the page's reading (CHOSEN), $s = +1$ the printed sign. The same march on $u = 1/(X - X_r)$, $u' = -sK$, is exact for
# any $\theta$: it is the round-off companion of the step ladder. `closed_form.py` holds eqs 1 and 6, the pole, $N^*$, the rounding tests, the Arrhenius slopes, a numpy march with each step's quadratic root in closed form,
# and scipy's DOP853 for the pole. **The contract:** every check value is reproduced by `closed_form.check_rows` before the first claim.

# %%
t0 = time.time()
CHECK_ROWS = cf.check_rows(C0, TAB0)
CHECK_DEV = assert_check_values(CHECK_ROWS, page=PAGE)
CHECK = dict(CHECK_ROWS)
print(f"{len(CHECK_ROWS)} check rows reproduced, largest relative deviation {max(abs(v) for v in CHECK_DEV.values()):.1e} (here {time.time() - t0:.1f} s)")

# %%
T_EVAL, T_MARCH = cf.T_EVAL, cf.T_MARCH
ERRS = (ValueError, RuntimeError, NewtonBreakdown, np.linalg.LinAlgError, ZeroDivisionError)


def consts(alpha_k_factor=1.0, beta_r_factor=1.0, **over):
    """The constants dictionary with a defect applied (the break table's entry point)."""
    C = dict(C0, **over)
    C["alpha_k"] *= alpha_k_factor
    C["beta_r"] *= beta_r_factor
    return C


def get_table(C, table="printed"):
    return TAB0 if table == "printed" else cf.eq6_rounded_table(C, TAB0)


def margin_of(vals, thr):
    """Smallest distance of ``vals`` to the threshold, relative to it."""
    return float(np.min(np.abs(np.asarray(vals, dtype=float) - thr)) / abs(thr))


def part_r1(alpha_k_factor=1.0, beta_r_factor=1.0):
    """R1: eq 6's k(T), X_r(T), X_N; the pole of the printed sign; where the printed-sign march stops."""
    C = consts(alpha_k_factor, beta_r_factor)
    out = {"r1_ak_br": C["alpha_k"] * C["beta_r"]}
    nps, stops = [], []
    for T in T_EVAL:
        K, xr = cf.k6(C, T), cf.xr6(C, T)
        out[f"r1_k6_T{T}"], out[f"r1_xr6_T{T}"] = K, xr
        nps.append(cf.n_pole(K, xr))
        out[f"r1_Np_T{T}"] = nps[-1]
        try:
            M.march(K, xr, C["h0"], C["n_end"], sign=1.0)
            stops.append(float(C["n_end"]))
        except M.NoStep as e:
            stops.append(e.n_reached)
    out["r1_X6_T650_N1"] = float(cf.e6(C, 650, 1))
    for T in T_MARCH:
        out[f"r1_X6_T{T}_N10"] = float(cf.e6(C, T, C["n_end"]))
    out["r1_count_Np_below_2"], out["_m_np"], out["_np_max"] = int(sum(v < 2.0 for v in nps)), margin_of(nps, 2.0), max(nps)
    out["r1_count_march_stops_below_2"], out["_m_stop"] = int(sum(v < 2.0 for v in stops)), margin_of(stops, 2.0)
    out["_stops"] = stops
    for T, s_ in zip(T_EVAL, stops):
        out[f"r1_stop_T{T}"] = s_
    return out


def part_march(x0=1.0, eq5_sign=-1.0, theta=0.5):
    """Verdict (a): the march of eq 5 (Richardson on the two finest levels at the theory order 2) against eq 6 at N = 10.
    The gap is absolute in X (conversion), as the plan's window was set. NaN when a step has no solution."""
    C = consts()
    out = {}
    for T in T_MARCH:
        K, xr = cf.k6(C, T), cf.xr6(C, T)
        try:
            _, v = M.ladder(K, xr, C["n_end"], C["h0"], C["levels"], x0=x0, sign=eq5_sign, theta=theta)
            out[f"r1_march_gap_T{T}"] = abs(v[-1] + (v[-1] - v[-2]) / 3.0 - float(cf.e6(C, T, C["n_end"])))
        except M.NoStep as e:
            out[f"r1_march_gap_T{T}"] = float("nan")
            out[f"_stop_T{T}"] = e.n_reached
    return out


def part_pole(x0=1.0):
    """V1: the pole of the printed sign by DOP853 (stopped at X - X_r = 1e10) against the closed form."""
    C = consts()
    return {"v1_pole_gap_max": max(abs(cf.pole_event(C, T, x0) / cf.n_pole(cf.k6(C, T), cf.xr6(C, T)) - 1.0) for T in T_EVAL)}


def part_kappa(M_CaO=None):
    C = consts() if M_CaO is None else consts(M_CaO=M_CaO)
    kap = cf.kappa(C)
    return {"e2_kappa": kap, "e2_kappa_halfunits": abs(float(C["kappa_printed"]) - kap) / cf.half_unit(C["kappa_printed"])}


def part_r2(table="printed", alpha_k_factor=1.0, beta_r_factor=1.0, lp_side="larger"):
    """R2: the table against eq 6's structure."""
    C = consts(alpha_k_factor, beta_r_factor)
    tab = get_table(C, table)
    out = {f"r2_kxr_T{T}": v for T, v in cf.kxr_table(tab).items()}
    for T, r in tab.items():
        out[f"r2_kxr_lo_T{T}"] = (r["k"] - r["dk"]) * (r["xr"] - r["dxr"])
        out[f"r2_kxr_hi_T{T}"] = (r["k"] + r["dk"]) * (r["xr"] + r["dxr"])
    out["r2_rho"] = cf.rho_product(tab)
    lam_all, fit_all = cf.lambda_lp(C, tab, side=lp_side)
    lam_no, _ = cf.lambda_lp(C, tab, drop=(725,), side=lp_side)
    out["r2_lambda_all"], out["r2_lambda_no725"] = lam_all, lam_no
    out["r2_lambda_route_gap"] = max(abs(lam_all / cf.lambda_enum(C, tab) - 1.0), abs(lam_no / cf.lambda_enum(C, tab, drop=(725,)) - 1.0))
    out["r2_lambda_eq6_rounded"] = cf.lambda_lp(C, cf.eq6_rounded_table(C, TAB0), side=lp_side)[0]
    lp_ = cf.lambda_parts(C, tab, side=lp_side)
    out["r2_lambda_k_only"], out["r2_lambda_xr_only"], out["r2_lambda_two_energies"], out["r2_lambda_tie"] = (
        lp_["k_only"], lp_["xr_only"], lp_["two_energies"], lp_["tie"])
    out["r2_count_consistent"] = cf.count_consistent(C, tab)
    lo = min(out["r2_rho"], lam_all, lam_no)
    out["r2_verdict_b"], out["_m_b"] = bool(lo > 1.0), lo - 1.0
    s = cf.arrhenius_slopes(C, tab)
    out["r2_E_k"], out["r2_E_k_lo"], out["r2_E_k_hi"] = s["k"]
    out["r2_E_xr"], out["r2_E_xr_lo"], out["r2_E_xr_hi"] = s["xr"]
    out["_fit_all"] = fit_all
    return out


def part_r3(table="printed", n_window=None, alpha_k_factor=1.0, beta_r_factor=1.0):
    """R3: the window N = 1..n_window against the asymptote X_r."""
    C = consts(alpha_k_factor, beta_r_factor)
    tab = get_table(C, table)
    out, ns, ratios = {}, [], []
    for T in T_EVAL:
        g = cf.window_gaps(C, tab, T, n_window)
        out[f"r3_X6_T{T}_N10"] = float(cf.e6(C, T, C["n_end"]))
        out[f"r3_Xtab_T{T}_N10"], out[f"r3_gapwin_T{T}"], out[f"r3_gapinf_T{T}"] = g["xtab10"], g["gapwin"], g["gapinf"]
        out[f"r3_Nstar_tab_T{T}"], out[f"r3_Nstar_eq6_T{T}"] = g["nstar_tab"], g["nstar_eq6"]
        ns += [g["nstar_tab"], g["nstar_eq6"]]
        out[f"r3_ratio_T{T}"] = g["gapinf"] / g["gapwin"]
        out[f"r3_gapwin_k_T{T}"], out[f"r3_gapwin_xr_T{T}"] = g["gapwin_k"], g["gapwin_xr"]
        if T in (725, 650):                             # verdict (e) counts these two only (fixed in the plan)
            ratios.append(out[f"r3_ratio_T{T}"])
    out["r3_gapwin_max"] = max(out[f"r3_gapwin_T{T}"] for T in T_EVAL)
    out["r3_inv_akbr"] = 1.0 / (C["alpha_k"] * C["beta_r"])
    out["r3_nstar_min"] = min(ns)
    out["r3_count_nstar_gt10"], out["_m_d"] = int(sum(v > C["nstar_threshold"] for v in ns)), margin_of(ns, C["nstar_threshold"])
    out["r3_count_ratio_ge3"], out["_m_e"] = int(sum(v >= C["ratio_threshold"] for v in ratios)), margin_of(ratios, C["ratio_threshold"])
    return out


def part_d3(d3_x0=None):
    """D3: eq 5 from eq 2's X_0 gives curves proportional to h(T); ``d3_x0`` starts both temperatures from one X(0)."""
    return {"r1_d3_prop_gap": cf.d3_proportional_gap(d3_x0=d3_x0)}


def part_r4(table="printed", k_2006=None, xr_2018=None, beta_r_factor=1.0):
    """R4: the 650 degC X_N curves of 2018 and 2006 (Table 1 of 2006, quoted by the note), and X_r of X_N against (X_K-D)_N."""
    over = {k_: v for k_, v in (("k_2006", k_2006), ("xr_2018", xr_2018)) if v is not None}
    C = consts(beta_r_factor=beta_r_factor, **over)
    r = cf.r4_rows(C, get_table(C, table))
    return {"r4_gap_max": r["gap"], "r4_n_gap": r["n_gap"], "r4_XN_2018_N1": r["x18_1"], "r4_XN_2018_N10": r["x18_10"],
            "r4_XN_2006_N1": r["x06_1"], "r4_XN_2006_N10": r["x06_10"], "r4_ratio_tab": r["ratio_tab"], "r4_ratio_eq6": r["ratio_eq6"]}


def part_v2(theta=0.5, local_richardson=False, companion_via_x=False):
    """V2: the step ladder at 650, 450, 725 degC: observed orders, level 0 against the numpy march, the u-form companion."""
    C = consts()
    out, lad = {}, {}
    ns = [int(round(C["n_end"] / C["h0"])) * 2 ** k for k in range(C["levels"] - (1 if local_richardson else 0))]
    for T in T_MARCH:
        K, xr = cf.k6(C, T), cf.xr6(C, T)
        ex = float(cf.e6(C, T, C["n_end"]))

        def solve(n):
            a = M.x_end(K, xr, C["n_end"] / n, C["n_end"], theta=theta)
            if not local_richardson:
                return a
            b = M.x_end(K, xr, C["n_end"] / (2 * n), C["n_end"], theta=theta)
            return b + (b - a) / 3.0
        res = observed_orders(solve, ns)
        out[f"v2_order_min_T{T}"], out[f"v2_order_max_T{T}"] = min(res["orders"]), max(res["orders"])
        hs, xs = M.ladder(K, xr, C["n_end"], C["h0"], C["levels"], theta=theta)
        if T in (650, 450):
            out[f"v2_level0_gap_T{T}"] = abs(xs[0] / CHECK[f"V_cn_X10_T{T}_h0.125"] - 1.0)
        if companion_via_x:
            comp = [abs(xr + 1.0 / (1.0 / (x - xr)) - ex) / ex for x in xs]
        else:
            comp = [abs(M.x_end(K, xr, h, C["n_end"], theta=theta, form="u") - ex) / ex for h in hs]
        out[f"v2_companion_T{T}"] = max(comp)
        out[f"v2_companion_over_finest_T{T}"] = max(comp) / (abs(xs[-1] - xs[-2]) / ex)
        lad[T] = dict(h=hs, x=xs, orders=res["orders"], ex=ex)
    out["_ladders"] = lad
    return out

# %% [markdown]
# ## Results
#
# ### R1. The model as printed: eq 6 from eq 5, and the printed sign's pole
#
# Eq 5 marched with the minus sign from $X(0) = 1$ against eq 6 (D2), at three temperatures; the printed sign's pole $N_p$ in closed form at all five, and the same march run with the printed sign, which stops where its implicit
# step has no solution. Figure: 650 °C, eq 6 with the march points ($h$ = 1/8 at integer $N$), and the printed-sign solution running to its pole.

# %%
t0 = time.time()
R1 = part_r1()
MARCH = part_march()
POLE = part_pole()
KAP = part_kappa()
T_R1 = time.time() - t0
print(f"{'T (degC)':>8} {'k(T)':>10} {'X_r(T)':>10} {'N_p (printed sign)':>19} {'printed-sign march stops at N':>30}")
for i, T in enumerate(T_EVAL):
    print(f"{T:8d} {R1[f'r1_k6_T{T}']:10.6f} {R1[f'r1_xr6_T{T}']:10.6f} {R1[f'r1_Np_T{T}']:19.6f} {R1['_stops'][i]:30.3f}")
say("Eq 6 gives $k(T)X_r(T) = \\alpha_k\\beta_r$ = <<ab:.5f>> at every $T$ (D4). The march with the minus sign, after Richardson, lies <<g650:.1e>>, <<g450:.1e>> and <<g725:.1e>> (absolute, in $X$) from eq 6 at $N$ = 10 at 650, 450 and 725 °C. "
    "With the printed sign the pole $N_p$ lies below $N$ = 2 at <<nn:d>> of 5 temperatures (largest <<npm:.3f>>, at 725 °C), and the march stops before $N$ = 2 at <<ns:d>> of 5: the printed eq 5, with $X(0) = 1$ (chosen), has no $X_2$ at any of the five temperatures. "
    "Eq 2's group recomputed from its printed factors is $\\kappa_{CaO}$ = <<kap:.5f>>, <<hu:.2f>> half-units of the last printed digit from the printed 2.21.",
    ab=R1["r1_ak_br"], g650=MARCH["r1_march_gap_T650"], g450=MARCH["r1_march_gap_T450"], g725=MARCH["r1_march_gap_T725"],
    nn=R1["r1_count_Np_below_2"], npm=R1["_np_max"], ns=R1["r1_count_march_stops_below_2"], kap=KAP["e2_kappa"], hu=KAP["e2_kappa_halfunits"])
D3_GAP = part_d3()["r1_d3_prop_gap"]
say("D3 at arbitrary $k'$, $S_0$, $S_r$, $h_0$ (CHOSEN values, not printed: the identity holds for any): eq 5 from eq 2's $X_0$ gives $X_N(450\\,°C)/X_N(725\\,°C) = h(450\\,°C)/h(725\\,°C)$ at every $N$ = 0 to 60 to <<d3:.1e>> (bound 1e-12).", d3=D3_GAP)

fig, ax = plt.subplots(figsize=(6.2, 4))
K650, xr650 = R1["r1_k6_T650"], R1["r1_xr6_T650"]
Nf = np.linspace(0, 10, 401)
ax.plot(Nf, cf.e6(C0, 650, Nf), "C0-", label="eq 6, 650 °C")
xm = M.march(K650, xr650, C0["h0"], C0["n_end"])
ax.plot(np.arange(0, 11), xm[::8], "C0o", mfc="none", label="eq 5, minus sign, march $h$ = 1/8")
Np650 = R1["r1_Np_T650"]
Npl = np.linspace(0, Np650 * (1 - 1e-3), 400)
ax.plot(Npl, xr650 + 1.0 / (1.0 / (1.0 - xr650) - K650 * Npl), "C3-", label="eq 5 as printed (plus sign)")
ax.axvline(Np650, color="C3", ls=":", label=f"pole $N_p$")
ax.set_yscale("log"); ax.set_ylim(0.02, 50); ax.set_xlabel("cycle $N$"); ax.set_ylabel("$(X_{K-D})_N$")
ax.legend(fontsize=8); fig.tight_layout()

# %% [markdown]
# ### R2. Does the table obey eq 6's structure?
#
# Eq 6 forces $k X_r$ to one value at every $T$ (D4). Three tests of the table, each with the rounding of its printed digits: $\rho$, the largest lower end of the rounding intervals of $k X_r$ over the smallest upper end ($\rho > 1$:
# no common product exists, a necessary condition, closed form); $\lambda^*$, the smallest number of log half-widths within which some $(\alpha_k, \beta_r, E_h)$ reproduces all ten cells (scipy `linprog`; all five $T$, and without 725 °C);
# and a count of the cells whose rounding interval meets eq 6's value over the rounding box of its three printed constants. Then the Arrhenius slopes of each column (unweighted least squares, CHOSEN; descriptive, no significance claim).

# %%
R2 = part_r2()
print(f"{'T (degC)':>8} {'k':>6} {'X_r':>7} {'k X_r':>9} {'rounding interval of k X_r':>28}")
for T, r in TAB0.items():
    print(f"{T:8d} {r['k_str']:>6} {r['xr_str']:>7} {R2[f'r2_kxr_T{T}']:9.5f} [{R2[f'r2_kxr_lo_T{T}']:.5f}, {R2[f'r2_kxr_hi_T{T}']:.5f}]")
say("Eq 6 needs one product $\\alpha_k\\beta_r$ = <<ab:.5f>>; the table's $k X_r$ runs from <<lo:.4f>> (550 °C) to <<hi:.4f>> (650 °C). $\\rho$ = <<rho:.4f>>. "
    "$\\lambda^*$ = <<la:.2f>> with all five temperatures and <<ln:.2f>> without 725 °C (linprog against the vertex enumeration of `closed_form.lambda_enum`: <<rg:.1e>>; bound 1e-8): no $(\\alpha_k, \\beta_r, E_h)$ reproduces the table within <<lf:.0f>> half-units. "
    "That number is set by the $k$ column alone: $k = \\alpha_k e^{E_h/RT}$ fitted to the five $k$ cells without $X_r$ gives <<lk:.2f>> (the cells at 650, 550 and 450 °C bind, which is why dropping 725 °C changes nothing), "
    "two Arrhenius laws with separate energies and no tie give <<l4:.2f>>, the $X_r$ column alone <<lx:.2f>>, and the tie alone (one common product, no Arrhenius form) <<lt:.2f>>. "
    "The same test on eq 6's own values rounded to the table's digits gives <<le:.3f>>: it passes a table that obeys eq 6. "
    "<<nc:d>> of the 10 cells meet eq 6's value over its rounding box. Arrhenius slopes: $E_k$ = <<ek:.2f>> kJ/mol (rounding envelope <<ekl:.2f>> to <<ekh:.2f>>), $E_{X_r}$ = <<ex:.2f>> kJ/mol (<<exl:.2f>> to <<exh:.2f>>), against one $E_h$ in eq 6.",
    ab=R1["r1_ak_br"], lo=R2["r2_kxr_T550"], hi=R2["r2_kxr_T650"], rho=R2["r2_rho"], la=R2["r2_lambda_all"], ln=R2["r2_lambda_no725"], rg=R2["r2_lambda_route_gap"],
    lf=np.floor(min(R2["r2_lambda_all"], R2["r2_lambda_no725"])), le=R2["r2_lambda_eq6_rounded"], lk=R2["r2_lambda_k_only"], l4=R2["r2_lambda_two_energies"], lx=R2["r2_lambda_xr_only"], lt=R2["r2_lambda_tie"], nc=R2["r2_count_consistent"],
    ek=R2["r2_E_k"] / 1e3, ekl=R2["r2_E_k_lo"] / 1e3, ekh=R2["r2_E_k_hi"] / 1e3, ex=R2["r2_E_xr"] / 1e3, exl=R2["r2_E_xr_lo"] / 1e3, exh=R2["r2_E_xr_hi"] / 1e3)

fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
Ts = np.array(T_EVAL)
lo_ = np.array([R2[f"r2_kxr_lo_T{T}"] for T in T_EVAL])
hi_ = np.array([R2[f"r2_kxr_hi_T{T}"] for T in T_EVAL])
mid = np.array([R2[f"r2_kxr_T{T}"] for T in T_EVAL])
axs[0].errorbar(Ts, mid, yerr=[mid - lo_, hi_ - mid], fmt="ks", capsize=4, label="Figure 2 table, rounding interval")
axs[0].axhline(R1["r1_ak_br"], color="C0", label=r"eq 6: $\alpha_k\beta_r$")
axs[0].set_xlabel("T (°C)"); axs[0].set_ylabel("$k X_r$"); axs[0].legend(fontsize=8)
x_ = 1e3 / (Ts + C0["T0"]); xx = np.linspace(x_.min(), x_.max(), 50)
for col, c_, sg in (("k", "C0", 1.0), ("xr", "C3", -1.0)):
    y = np.array([TAB0[T][col] for T in T_EVAL])
    axs[1].plot(x_, np.log(y), c_ + "o", label=f"table, {col}")
    f6 = cf.k6 if col == "k" else cf.xr6
    axs[1].plot(xx, [np.log(f6(C0, 1e3 / v - C0["T0"])) for v in xx], c_ + "-", label=f"eq 6, {col}")
    E = R2["r2_E_k"] if col == "k" else R2["r2_E_xr"]
    axs[1].plot(xx, np.mean(np.log(y)) + sg * E / C0["R"] * (xx - x_.mean()) / 1e3, c_ + "--", label=f"least squares, {col}")
axs[1].set_xlabel("1000/T (1/K)"); axs[1].set_ylabel("ln k, ln $X_r$"); axs[1].legend(fontsize=7, ncol=2)
fig.tight_layout()

# %% [markdown]
# ### R3. N = 1 to 10 against the asymptote
#
# Per temperature: the largest relative gap of eq 6 to the table's eq 1 on $N$ = 1 to 10 (the window), the relative gap of the two asymptotes $X_r$, and $N^*$ of both sets (D5). Under D4, $N^* = 1/(\alpha_k\beta_r) - 1/(k(1 - X_r))$
# for eq 6, close to $1/(\alpha_k\beta_r)$ at every $T$. Figure: $X_N$ to $N$ = 60 (table dashed, eq 6 solid, the window shaded, $N^*$ marked), and the surface $X(N, T)$ of eq 6 on 450 to 725 °C only (eq 6 has no equilibrium term;
# the note puts the equilibrium "around 775 °C" at its conditions, p. 12597, and nothing is drawn above 725 °C).

# %%
R3 = part_r3()
print(f"{'T (degC)':>8} {'X_10 table':>11} {'X_10 eq 6':>10} {'gap N<=10':>10} {'gap X_r':>8} {'ratio':>7} {'N* table':>9} {'N* eq 6':>8}")
for T in T_EVAL:
    rr = f"{R3[f'r3_ratio_T{T}']:7.2f}"
    print(f"{T:8d} {R3[f'r3_Xtab_T{T}_N10']:11.5f} {R3[f'r3_X6_T{T}_N10']:10.5f} {R3[f'r3_gapwin_T{T}']:10.4f} {R3[f'r3_gapinf_T{T}']:8.4f} {rr} {R3[f'r3_Nstar_tab_T{T}']:9.2f} {R3[f'r3_Nstar_eq6_T{T}']:8.2f}")
say("Over $N$ = 1 to 10 eq 6 lies within <<gm:.3f>> (relative) of the table's curves at worst (450 °C), <<g650:.3f>> at 650 °C and <<g725:.3f>> at 725 °C. The asymptotes differ by up to <<gi:.3f>> (650 °C: eq 6's $X_r$ below the table's). "
    "$N^*$ exceeds 10 for <<nd:d>> of 10 (temperature, set) pairs, smallest <<nmin:.2f>>; $1/(\\alpha_k\\beta_r)$ = <<inv:.3f>>. Where the decaying term is larger than $X_r$ in the window, a gap in $X_r$ is diluted there. "
    "The ratio of the asymptote gap to the window gap is <<r725:.2f>>, <<r650:.2f>>, <<r550:.2f>>, <<r500:.2f>> and <<r450:.2f>> at 725, 650, 550, 500 and 450 °C (verdict (e) counts 725 and 650 °C only). "
    "At 550 and 450 °C the window gap is comparable to or larger than the asymptote gap, a gap in $k$: with the table's $X_r$ and eq 6's $k$ it is <<gk550:.3f>> and <<gk450:.3f>>, with the table's $k$ and eq 6's $X_r$ <<gx550:.3f>> and <<gx450:.3f>>.",
    gm=R3["r3_gapwin_max"], g650=R3["r3_gapwin_T650"], g725=R3["r3_gapwin_T725"], gi=R3["r3_gapinf_T650"], nd=R3["r3_count_nstar_gt10"], nmin=R3["r3_nstar_min"], inv=R3["r3_inv_akbr"],
    r725=R3["r3_ratio_T725"], r650=R3["r3_ratio_T650"], r550=R3["r3_ratio_T550"], r500=R3["r3_ratio_T500"], r450=R3["r3_ratio_T450"],
    gk550=R3["r3_gapwin_k_T550"], gk450=R3["r3_gapwin_k_T450"], gx550=R3["r3_gapwin_xr_T550"], gx450=R3["r3_gapwin_xr_T450"])

fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9))
Np_ = np.arange(0, C0["n_plot"] + 1)
for i, T in enumerate(T_EVAL):
    r = TAB0[T]
    axs[0].plot(Np_, cf.e6(C0, T, Np_), f"C{i}-", label=f"{T} °C")
    axs[0].plot(Np_, cf.e1(Np_, r["k"], r["xr"]), f"C{i}--")
    for ns_, mk in ((R3[f"r3_Nstar_eq6_T{T}"], "o"), (R3[f"r3_Nstar_tab_T{T}"], "s")):
        axs[0].plot(ns_, float(cf.e1(ns_, *((cf.k6(C0, T), cf.xr6(C0, T)) if mk == "o" else (r["k"], r["xr"])))), f"C{i}{mk}", mfc="none")
axs[0].axvspan(1, C0["n_window"], color="0.85", zorder=0)
axs[0].set_yscale("log"); axs[0].set_xlabel("cycle $N$"); axs[0].set_ylabel("$(X_{K-D})_N$ (eq 6 solid, table dashed; $N^*$ circles, squares)")
axs[0].legend(fontsize=7)
TT = np.linspace(450, 725, 56); NN = np.linspace(0, C0["n_plot"], 121)
Z = np.array([[float(cf.e6(C0, t_, n_)) for t_ in TT] for n_ in NN])
cs = axs[1].contourf(TT, NN, Z, levels=np.geomspace(Z.min(), 1.0, 13), cmap="viridis", norm=plt.matplotlib.colors.LogNorm())
fig.colorbar(cs, ax=axs[1], label="eq 6 $X(N, T)$")
axs[1].set_xlabel("T (°C), eq 6 range 450 to 725 only"); axs[1].set_ylabel("cycle $N$")
fig.tight_layout()

# %% [markdown]
# ### R4. The 5 min capacity at 650 °C: the note's fit against the 2006 values it quotes
#
# Eq 1 with this note's $X_N$ fit at 650 °C (p. 12597) and with the values $k$ = 0.52, $X_r$ = 0.075 of Grasa and Abanades (2006), Table 1, p. 8850 (quoted by Criado et al. 2018, p. 12597). The note calls them "in agreement" and prints no tolerance;
# the page reports the gap. Then $X_r$ of $X_N$ against $X_r$ of $(X_{K\text{-}D})_N$ at 650 °C (A2: different quantities, kept apart).

# %%
R4 = part_r4()
say("On $N$ = 1 to 10 the two curves differ by at most <<g:.4f>> (relative to the 2018 curve, at $N$ = <<n:d>>), with the same $X_r$: $X_1$ = <<a1:.4f>> against <<b1:.4f>>, $X_{10}$ = <<a10:.4f>> against <<b10:.4f>>. "
    "$X_r$ of $X_N$ (5 min) is <<rt:.3f>> times the table's $X_r$ of $(X_{K\\text{-}D})_N$ at 650 °C and <<re:.3f>> times eq 6's.",
    g=R4["r4_gap_max"], n=R4["r4_n_gap"], a1=R4["r4_XN_2018_N1"], b1=R4["r4_XN_2006_N1"], a10=R4["r4_XN_2018_N10"], b10=R4["r4_XN_2006_N10"], rt=R4["r4_ratio_tab"], re=R4["r4_ratio_eq6"])

# %% [markdown]
# ## Validation
#
# **V1 (analytic).** The march against eq 6 (R1, verdict (a)); the pole $N_p$ in closed form against scipy's DOP853 on the printed sign, stopped at $X - X_r$ = 1e10 (the event offset is $1/(K\cdot 10^{10})$).
# **V2 (step ladder).** $\theta = 1/2$, $h_k = h_0/2^k$ with $h_0$ = 1/8, $k$ = 0 to 5, $X_{10}$ at 650, 450 and 725 °C: observed orders from `observed_orders` (window [1.9, 2.1] per case, fixed before the run); level 0 against the
# numpy march at 650 and 450 °C (the check values carry no 725 °C level-0 row) with the quadratic root in closed form (check values, 1e-9); the round-off companion, the same march on $u = 1/(X - X_r)$, against eq 6 at every level (1e-12, and at least 100 times below the finest difference).
# The rest of the page is algebra on printed numbers: no grid, no ladder.

# %%
t0 = time.time()
V2 = part_v2()
T_V = time.time() - t0
say("**V1.** DOP853 reaches $X - X_r$ = 1e10 within <<g:.1e>> (relative) of the closed-form pole at all five temperatures (bound 1e-9).", g=POLE["v1_pole_gap_max"])
print(f"{'T':>4} {'orders (min..max)':>20} {'Richardson gap':>15} {'level-0 gap':>12} {'companion':>10} {'companion/finest diff':>22}")
for T in T_MARCH:
    print(f"{T:4d} {V2[f'v2_order_min_T{T}']:9.4f}..{V2[f'v2_order_max_T{T}']:<9.4f} {MARCH[f'r1_march_gap_T{T}']:15.1e} {(f"{V2[f'v2_level0_gap_T{T}']:12.1e}" if f'v2_level0_gap_T{T}' in V2 else f"{'no check value':>12}")} "
          f"{V2[f'v2_companion_T{T}']:10.1e} {V2[f'v2_companion_over_finest_T{T}']:22.1e}")
print(f"ladder run time (here {T_V:.1f} s)")
fig, ax = plt.subplots(figsize=(5.5, 3.8))
for T in T_MARCH:
    L = V2["_ladders"][T]
    ax.loglog(L["h"][:-1], np.abs(np.diff(L["x"])), "o-", label=f"{T} °C")
hh = np.array([0.125, 1 / 256])
ax.loglog(hh, 3e-4 * (hh / 0.125) ** 2, "k:", label="slope 2")
ax.set_xlabel("step $h_k$"); ax.set_ylabel(r"$|X_{10}(h_{k+1}) - X_{10}(h_k)|$"); ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ### Verdicts, fixed before the run (a miss is recorded, never re-windowed)
#
# (a) the march (minus sign, $X(0) = 1$) after Richardson equals eq 6 at $N$ = 10 within 1e-10 (absolute in $X$) at 450, 650 and 725 °C, and the printed sign gives $N_p < 2$ at 5 of 5 temperatures; (b) $\lambda^*_{all} > 1$, $\lambda^*_{no725} > 1$ and $\rho > 1$;
# (c) the count of the ten cells consistent with eq 6's rounding box (a count, no threshold); (d) $N^* > 10$ at 10 of 10 (temperature, set) pairs; (e) gap of the asymptotes over gap in the window $\ge 3$ at 650 and 725 °C.

# %%
GAPS_A = [MARCH[f"r1_march_gap_T{T}"] for T in T_MARCH]


def verdict_a(gaps, np_count, np_max):
    met = bool(all(g <= 1e-10 for g in gaps) and np_count == 5)
    return met, min(min(1.0 - g / 1e-10 for g in gaps), (2.0 - np_max) / 2.0)


VA, MA = verdict_a(GAPS_A, R1["r1_count_Np_below_2"], R1["_np_max"])
REL450 = MARCH["r1_march_gap_T450"] / float(cf.e6(C0, 450, C0["n_end"]))
say("(a) largest march gap <<ga:.1e>> (window 1e-10, absolute in $X$; <<rel450:.1e>> relative at 450 °C), $N_p < 2$ at <<nn:d>> of 5 (largest <<npm:.3f>>): **<<ra>>** (margin <<ma:.3f>>). "
    "(b) $\\rho$ = <<rho:.4f>>, $\\lambda^*_{all}$ = <<la:.2f>>, $\\lambda^*_{no725}$ = <<ln:.2f>>: **<<rb>>** (margin <<mb:.3f>> above 1). (c) <<nc:d>> of 10 cells. "
    "(d) <<nd:d>> of 10 pairs, nearest <<nmin:.2f>> (margin <<md:.3f>>): **<<rd>>**. (e) ratio <<r650:.2f>> at 650 °C and <<r725:.2f>> at 725 °C, <<ne:d>> of 2 at or above 3 (margin <<me:.3f>>): **<<re>>**.",
    ga=max(GAPS_A), rel450=REL450, nn=R1["r1_count_Np_below_2"], npm=R1["_np_max"], ra="met" if VA else "missed", ma=MA,
    rho=R2["r2_rho"], la=R2["r2_lambda_all"], ln=R2["r2_lambda_no725"], rb="met" if R2["r2_verdict_b"] else "missed", mb=R2["_m_b"], nc=R2["r2_count_consistent"],
    nd=R3["r3_count_nstar_gt10"], nmin=R3["r3_nstar_min"], md=R3["_m_d"], rd="met" if R3["r3_count_nstar_gt10"] == 10 else "missed",
    r650=R3["r3_ratio_T650"], r725=R3["r3_ratio_T725"], ne=R3["r3_count_ratio_ge3"], me=R3["_m_e"], re="met" if R3["r3_count_ratio_ge3"] == 2 else "missed")

# %% [markdown]
# ## Claims and the break table
#
# Every number registered below has at least one break-table row that makes its own check fail, or is labelled structural with the reason. A row injects its defect through an argument (a constant, the table, the window,
# the sign or initial value of the march, the theta of the method, the Richardson or companion route, the side of the rounding model) into the same function that computes the claim. One row, eq 5 with its printed sign, leaves
# the march with no solution past $N_p$; that failure is the detection, and the closed-form pole (R1) and the DOP853 event (V1) are the second route showing that no solution exists there. The same claims also have the finite row
# $X(0)$ = 0.95.

# %%
def finalise(M_, base):
    """Public claims of the parts, with the cross-part verdict (a) recomputed when a row touched its inputs."""
    out = {k_: v for k_, v in M_.items() if not k_.startswith("_")}
    if any(k_ in M_ for k_ in ("r1_count_Np_below_2", *[f"r1_march_gap_T{T}" for T in T_MARCH])):
        g = [M_.get(f"r1_march_gap_T{T}", base[f"r1_march_gap_T{T}"]) for T in T_MARCH]
        met, m_ = verdict_a(g, M_.get("r1_count_Np_below_2", base["r1_count_Np_below_2"]), M_.get("_np_max", base["_np_max"]))
        out["r1_verdict_a"], out["_m_a"] = met, m_
    return out


RAW = {**R1, **MARCH, **POLE, **KAP, **R2, **R3, **R4, **V2, "r1_d3_prop_gap": D3_GAP}
M0 = finalise(RAW, RAW)
MARGIN = {"r1_count_Np_below_2": R1["_m_np"], "r1_count_march_stops_below_2": R1["_m_stop"], "r1_verdict_a": MA,
          "r2_verdict_b": R2["_m_b"], "r3_count_nstar_gt10": R3["_m_d"], "r3_count_ratio_ge3": R3["_m_e"]}
STRUCT = {}
BOUNDS = {
    "r1_d3_prop_gap": (None, 1e-12, "identity", "D3: eq 5 integrated from eq 2's X_0 gives curves proportional to h(T) (K X_0 = k' at every T); starting both temperatures from one X(0), as eq 6 does, breaks it"),
    "v1_pole_gap_max": (None, 1e-9, "tolerance", "DOP853 event at X - X_r = 1e10 against the closed-form pole; the event offset is 1/(K 1e10)"),
    "e2_kappa_halfunits": (None, 1.0, "theory", "the printed kappa_CaO is its recomputed value rounded to the printed digits"),
    "r2_lambda_route_gap": (None, 1e-8, "tolerance", "linprog against the vertex enumeration of the convex piecewise-linear lambda(E_h/R)"),
}
for T in T_MARCH:
    BOUNDS[f"r1_march_gap_T{T}"] = (None, 1e-10, "chosen", "verdict (a): absolute gap in X of the Richardson march to eq 6 at N = 10, window fixed before the run")
    BOUNDS[f"v2_order_min_T{T}"] = (1.9, 2.1, "theory", "second order; window fixed before the run")
    BOUNDS[f"v2_order_max_T{T}"] = (1.9, 2.1, "theory", "second order; window fixed before the run")
    BOUNDS[f"v2_companion_T{T}"] = (None, 1e-12, "tolerance", "the u-form march is exact for any theta: round-off only")
    BOUNDS[f"v2_companion_over_finest_T{T}"] = (None, 1e-2, "chosen", "round-off at least 100 times below the finest difference of the ladder")
for T in (650, 450):
    BOUNDS[f"v2_level0_gap_T{T}"] = (None, 1e-9, "tolerance", "level 0 of the newton march against the numpy march with the closed-form step root")
RTOL = {"r2_lambda_all": 1e-7, "r2_lambda_no725": 1e-7, "r2_lambda_eq6_rounded": 1e-7, "r2_lambda_k_only": 1e-7, "r2_lambda_xr_only": 1e-7,
        "r2_lambda_two_energies": 1e-7, "r2_lambda_tie": 1e-7}
nreg = 0
for name, v in M0.items():
    if name.startswith("_"):
        continue
    if name in BOUNDS:
        lo, hi, basis, note = BOUNDS[name]
        claims.bound(name, v, min=lo, max=hi, basis=basis, structural=name in STRUCT, note=STRUCT.get(name, note))
    elif name in MARGIN:
        claims.exact(name, v, margin=MARGIN[name], min_margin=0.05)
    elif isinstance(v, (bool, int, np.integer)):
        claims.exact(name, v)
    else:
        claims.value(name, v, rtol=RTOL.get(name, 1e-9))
    nreg += 1
print(f"{nreg} claims registered")

# %%
P_ = dict(d3=part_d3, r1=part_r1, march=part_march, pole=part_pole, kappa=part_kappa, r2=part_r2, r3=part_r3, r4=part_r4, v2=part_v2)
CONST_PARTS = ("r1", "r2", "r3", "r4")


def row(text, calls, by_failure=False):
    """A break row: ``calls`` are (part name, keyword arguments); the label is built from the first call."""
    kw = ", ".join(f"{k_}={v!r}" for k_, v in calls[0][1].items())
    return f"{text} [{kw}]", [(P_[n], kw_) for n, kw_ in calls], by_failure


def const_row(text, **kw):
    return row(text, [(p, kw) for p in CONST_PARTS if p != "r4" or "beta_r_factor" in kw])


DEFECTS = [
    row("march started from eq 2's X_0 != 1", [("march", dict(x0=0.95)), ("pole", dict(x0=0.95))]),
    row("eq 5 with its printed sign in the march", [("march", dict(eq5_sign=1.0))], by_failure=True),
    const_row("alpha_k ten times smaller", alpha_k_factor=0.1),
    const_row("alpha_k five times larger", alpha_k_factor=5.0),
    const_row("beta_r 10 % high", beta_r_factor=1.1),
    row("the table replaced by eq 6's own values rounded to its digits", [("r2", dict(table="eq6_rounded")), ("r3", dict(table="eq6_rounded")), ("r4", dict(table="eq6_rounded"))]),
    row("window N = 1..40, past N*", [("r3", dict(n_window=40))]),
    row("the 2006 k halved", [("r4", dict(k_2006=0.26))]),
    row("X_r of (X_K-D)_N used for the 2018 X_N curve", [("r4", dict(xr_2018=0.035))]),
    row("M_CaO as the molar mass to four digits", [("kappa", dict(M_CaO=56.08))]),
    row("lambda* by linprog with the smaller log half-width", [("r2", dict(lp_side="smaller"))]),
    row("both temperatures of D3 started from X(0) = 1", [("d3", dict(d3_x0=1.0))]),
    row("theta of the method", [("march", dict(theta=0.55)), ("v2", dict(theta=0.55))]),
    row("Richardson applied at every level of the ladder", [("v2", dict(local_richardson=True))]),
    row("companion read from the X-form march", [("v2", dict(companion_via_x=True))]),
]
claims.define_rows([r_ for r_, _, _ in DEFECTS])
BREAK, CRASH, BYFAIL = [], {}, []
T_BREAK = time.time()
for lab, parts, by_failure in DEFECTS:
    Mb_ = {}
    for fn, kw in parts:
        try:
            with np.errstate(all="ignore"):
                Mb_.update(fn(**kw))
        except ERRS as e_:
            CRASH.setdefault(lab, []).append(f"{type(e_).__name__}: {str(e_)[:70]}")
    Mb = finalise(Mb_, RAW)
    for name in list(claims.metrics):
        if claims.metrics[name].get("structural") or name not in Mb:
            continue
        x_ = Mb[name]
        if x_ is None or not np.isfinite(float(x_)):
            if by_failure:                              # no solution past N_p: the failure is the detection
                BREAK.append((lab, name, claims.breaks(lab, name, float("nan"), detects_by_failure=True)))
                BYFAIL.append((lab, name, Mb_.get(f"_stop_T{name[-3:]}")))
            continue                                    # otherwise only finite values are recorded (rule 11)
        BREAK.append((lab, name, claims.breaks(lab, name, x_)))
    if not any(r_ == lab for r_, _, _ in BREAK):
        claims.breaks(lab, next(iter(claims.metrics)), float("nan"))

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
print(f"{'injected defect':<92} {'recorded':>8} {'failed':>7}")
for r_, _, _ in DEFECTS:
    print(f"{r_[:92]:<92} {len(by_row.get(r_, [])):8d} {sum(by_row.get(r_, [])):7d}")
for r_, msgs in CRASH.items():
    for m_ in msgs:
        print(f"  part raised in row '{r_[:50]}': {m_}")
for r_, m_, s_ in BYFAIL:
    print(f"  '{r_[:40]}' leaves {m_} with no value: the printed-sign march finds no step from N = {s_} (pole N_p in R1)")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print("\nclaims no row can move (structural), with the reason:")
for k_ in sorted(k_ for k_ in claims.metrics if claims.metrics[k_].get("structural")):
    print(f"  {k_}: {STRUCT[k_]}")
print(f"\nbreak table run time (here {time.time() - T_BREAK:.1f} s)")

# %% [markdown]
# ## What the numbers say

# %%
say("**Eq 6 ties the two fit parameters together: $k(T)X_r(T) = \\alpha_k\\beta_r$ = <<ab:.4f>> at every $T$. The note's own per-temperature fits do not obey that tie: their $k X_r$ runs from <<lo:.4f>> (550 °C) to <<hi:.4f>> (650 °C), "
    "and one common product needs the cells moved by <<lt:.1f>> log half-widths of their printed digits. No $(\\alpha_k, \\beta_r, E_h)$ reproduces the table within <<lf:.0f>> half-widths, a number set by the $k$ column alone (<<lk:.2f>> without $X_r$ and without the tie). "
    "Over $N$ = 1 to 10, the cycles the note measured, eq 6 still tracks those fits to <<gm:.0f>> % at worst (<<g650:.0f>> % at 650 °C, <<g725:.0f>> % at 725 °C). "
    "At 650 and 725 °C the gap sits in the asymptote $X_r$, which eq 6 puts <<gi:.0f>> % below the 650 °C fit and which the window dilutes because the decaying term exceeds the residual there ($N^*$ > <<nmin:.0f>> at every $T$). "
    "At 550 and 450 °C the asymptote gap is <<r550:.2f>> and <<r450:.2f>> times the window gap: there the two sets differ in $k$. Eq 6 is a correlation for $N \\le 10$ in 450 to 725 °C; "
    "the note does not pin the long-cycle capacity.** Eq 6 is the integral of eq 5 only with the minus sign and $X(0) = 1$; as printed and with $X(0) = 1$ (chosen), eq 5 has a pole before $N$ = 2 at all five temperatures.",
    ab=R1["r1_ak_br"], lo=R2["r2_kxr_T550"], hi=R2["r2_kxr_T650"], lf=np.floor(min(R2["r2_lambda_all"], R2["r2_lambda_no725"])), gm=100 * R3["r3_gapwin_max"],
    g650=100 * R3["r3_gapwin_T650"], g725=100 * R3["r3_gapwin_T725"], nmin=np.floor(R3["r3_nstar_min"]), gi=100 * R3["r3_gapinf_T650"],
    lt=R2["r2_lambda_tie"], lk=R2["r2_lambda_k_only"], r550=R3["r3_ratio_T550"], r450=R3["r3_ratio_T450"])
print(f"run times: R1 (here {T_R1:.1f} s), ladder (here {T_V:.1f} s), break table (here {time.time() - T_BREAK:.1f} s)")

# %% [markdown]
# **What the page does not claim.** That eq 6 or the table is wrong, or that eq 6 misfits the data: the points are not used, and Figure 3 is the note's comparison. That $X_r$ is statistically unidentifiable (no data, no uncertainties
# are printed). Anything taken from Grasa and Abanades (2006) beyond the form of eq 1, the two numbers and the sign and start of its eq 4. That the misprinted sign entered the note's results: eq 6 agrees with the minus sign. Anything above 725 °C
# or below 450 °C, or about other sorbents ("could be valid, by tuning", p. 12598, is the note's hedge). $X_N$ curves at other temperatures (only 650 °C is printed). That pymrm adds a capability here.

# %% [markdown]
# ## What pymrm adds
#
# Nothing that scipy lacks, and less than that. `pymrm.newton` solves each implicit step of eq 5 (one unknown, analytic Jacobian, `success` checked) and `pymrm.checks.observed_orders` reads the step ladder. The step is a quadratic
# with a closed-form root, which the check values and `closed_form.theta_march_numpy` use; the march exists as the second route of D2, eq 6 from eq 5. The message of the page is algebra on 13 printed numbers plus one linear
# programme (scipy `linprog`, no pymrm). What the page adds to the note is the question and its measurement: whether eq 6's structure carries the note's own per-temperature table, and where in $N$ the two part.

# %% [markdown]
# ## Reuse
#
# `closed_form.py` holds eqs 1 and 6 (`e1`, `e6`, `k6`, `xr6`), the pole, $N^*$, the rounding tests (`rho_product`, `lambda_lp`, `lambda_enum`, `count_consistent`), the Arrhenius slopes and the R3 and R4 rows, all taking one
# constants dictionary `CONST` and a `table` dictionary; `model.py` holds the theta march of eq 5 with `pymrm.newton` (`theta_step`, `march`, `ladder`, the switches `sign`, `theta`, `x0`, `form`). To adapt: put another sorbent's
# fitted $(k, X_r)$ table in the CSV and its three constants in `CONST`; the tests of R2 then say whether one $(\alpha_k, \beta_r, E_h)$ can carry that table. **What this page hands to the looping cluster** (`B3.10` and `I1.8`, not built):
# eq 6 as a per-cycle capacity inside 450 to 725 °C and $N \le 10$; the caveat that its $k$ and $X_r$ differ from the note's own fits ($X_r$ most at 650 and 725 °C), which matters for a looping reactor with make-up where the sorbent sees many cycles and $X_r$ dominates;
# and $X_N$ (5 min) kept apart from $(X_{K\text{-}D})_N$. **Related pages:** [`B3.1`](../B3.1-shrinking-core/) (shrinking core), [`B3.2`](../B3.2-grain-model/) (grain model) and [`B3.3`](../B3.3-random-pore-model/) (random pore model) resolve conversion within one carbonation; this page is the cycle-to-cycle
# coordinate, a closure for their maximum conversion per cycle.
#
# ## References
#
# Criado, Y. A., Arias, B., Abanades, J. C. (2018). *Effect of the Carbonation Temperature on the CO2 Carrying Capacity of CaO.* Industrial & Engineering Chemistry Research **57**(37), 12595-12599, doi 10.1021/acs.iecr.8b02111. Read in full for this page.
#
# Grasa, G. S., Abanades, J. C. (2006). *CO2 capture capacity of CaO in long series of carbonation/calcination cycles.* Industrial & Engineering Chemistry Research **45**(26), 8846-8851. doi:10.1021/ie0606946. Checked for eq 5, Table 1 and eq 4 (p. 8850).

# %%
# Prose literals of README.md, meta.yaml and models.yaml, each checked against its claim; then the claims report.
SAYS = {
    "r1_ak_br": ["0.0265"], "r2_kxr_T550": ["0.0255"], "r2_kxr_T650": ["0.0438"], "r2_lambda_all": ["30"], "r2_lambda_tie": ["9.8"], "r2_lambda_k_only": ["30.30"], "r3_ratio_T550": ["0.61"], "r3_ratio_T450": ["1.10"], "r3_gapwin_max": ["12 %"],
    "r3_gapwin_T650": ["6 %"], "r3_nstar_min": ["22.03"], "r3_gapinf_T650": ["35 %"], "r1_count_Np_below_2": ["5"], "r1_Np_T725": ["1.185"],
    "r2_rho": ["1.625"], "r2_count_consistent": ["3"], "r2_E_k": ["30238"], "r2_E_xr": ["39272"], "r4_gap_max": ["3.2 %"],
    "r4_ratio_tab": ["2.14"], "r4_ratio_eq6": ["3.28"],
}
for _k, _lits in SAYS.items():
    for _lit in _lits:
        claims.says(_lit, _k)
print(f"prose literals: {sum(len(v) for v in SAYS.values())} checked against their claims with claims.says")
print(f"run time (here {time.time() - T_START:.0f} s)")
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

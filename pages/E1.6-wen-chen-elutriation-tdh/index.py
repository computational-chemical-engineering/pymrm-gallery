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
# title: "Elutriation and freeboard height (Wen and Chen, 1982): state the tolerance of a TDH, and do not extend the correlation below 37 µm"
# description: "Wen and Chen let the entrainment flux above a fluidized bed decay exponentially with height from its value at the bed surface to the elutriation flux, and correlate the elutriation rate constant per particle size. The page recomputes selected printed numbers, compares Table 2 with the correlation at the printed sizes, shows how the freeboard height depends on the tolerance chosen for it and how the correlation behaves for fine particles, and solves the batch elutriation of a chosen bed in pymrm against its exact solution. No measured data are judged."
# categories: [sec:E, struct:S1, tier:T1, data:tier6]
# date: 2026-12-17
# ---
#
# # Elutriation and freeboard height (Wen and Chen)
#
# **Catalog ID:** `E1.6` · **Structures:** `S1` · **Tier:** T1
#
# **Wen and Chen (1982) estimate how fast a gas carries solids out of a bubbling bed: the upward flux of solids falls
# exponentially with height to an elutriation flux that a correlation gives per particle size, and 80 % of their
# elutriation data lie within 50 % of it (pp. 120, 124), for sizes of 37 to 3400 µm and columns of 0.034 to 2.06 m. A
# freeboard height (the TDH) means something only with its tolerance, because the flux only approaches its final value:
# at their recommended decay constant of 4.0 1/m each factor of ten in the tolerance adds 0.58 m. Below about 44 µm (sand, 0.99 m/s,
# the column of Table 2) the printed equations give less elutriation for finer particles, and the authors' range stops at
# 37 µm, so do not extend the correlation to finer fines. Seven of the eight calculated values of their Table 2 are
# within 12 % of what the printed equations give at the printed sizes for sand of 2650 kg/m3 in air at 300 K (Table 2 states neither); the
# eighth, 14.0 kg/(m2 s) at 30 µm and 1.22 m/s, is about 1.3 times the largest value the equations allow within the
# authors' gas limits.**

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.02.5"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "E1.6-wen-chen-elutriation-tdh"  # equals the page directory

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
# Imports. pymrm: newton and NumJac (the batch elutriation by implicit steps), checks.find_roots (roots on supplied
# brackets: the d_p maximum, the velocity exponent, theta90, the TDH by eq 18), checks.observed_orders (the step ladder).
# numpy and scipy: the audit, the exact batch solution, Radau (second route).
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
from studies import C0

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
# Above a bubbling bed, bursting bubbles throw particles into the freeboard. Coarse particles fall back; fines whose
# terminal velocity $U_{ts}$ is below the gas velocity $U_0$ are carried out. Wen and Chen describe the flux with
# height by one decay law, correlate the flux at the bed surface against bubble size and excess gas velocity (eq 6,
# Fig. 2), and the flux that remains above the TDH by a saturation carrying capacity per size (eqs 10-17). The TDH
# then follows from how close to $F_\infty$ a designer wants the flux to be. They reject the rule of Tanaka and
# Shinohara (1978), as they quote it: "This approximation is not suitable for calculation of TDH because the value so
# obtained is too small compared to experimental data." (p. 121). For Table 2 they write: "At the high gas velocity,
# the comparison is fair; however, it is not satisfactory at the low gas velocity." (pp. 124-125).
#
# The question of this page: what do the printed numbers decide? Wen and Chen's data are those of the investigators
# listed in Appendix 1 (pp. 125-127), shown in figures. The page uses printed figure labels, reads a few curve values of Figs 6 and 12 by eye (R3,
# R4) and digitises no plotted points. George and Grace (1980), Geldart et al. (1979), Tanaka and Shinohara (1978) and Leva (1951) are cited as Wen
# and Chen cite them; the originals were not consulted.

# %% [markdown]
# ## The published model
#
# Journal pages of Wen and Chen (1982); PDF page = journal page - 116.
#
# | eq | as printed | page |
# |---|---|---|
# | 2 | $\dfrac{dX_i}{dt} = -E_{i\infty}\dfrac{A}{W}X_i$ | 118 |
# | 6 | $\dfrac{F_0}{A D_B} = 3.07\times10^{-9}\,\dfrac{\rho_g^{3.5} g^{0.5}}{\mu^{2.5}}(U_0-U_{mf})^{2.5}$ kg/m$^5$s | 119 |
# | 7, 8 | $F_{i0} = F_0 X_i$, $F_{i\infty} = E_{i\infty}X_i$ | 119 |
# | 10 | $E_{i\infty} = \rho_s(1-\epsilon_i)U_{si}$, with $U_{si} \approx U_0 - U_{ts}$ | 119 |
# | 12 | $\epsilon_i = \left[1 + \lambda(U_0-U_{ts})^2/(2gD_c)\right]^{-1/4.7}$ | 120 |
# | 14, 15 | $\dfrac{\lambda\rho_s}{d_p^2}\left(\dfrac{\mu}{\rho_g}\right)^{2.5} = 5.17\,Re_p^{-1.5}D_c^2$ ($Re_p \le Re_{pc}$), $12.3\,Re_p^{-2.5}D_c$ ($Re_p \ge Re_{pc}$) | 120 |
# | 16, 17 | $Re_{pc} = 2.38/D_c$, $Re_p = \rho_g(U_0-U_{ts})d_p/\mu$ | 120 |
# | 18 | $F = F_\infty + (F_0 - F_\infty)\exp(-ah)$ | 120 |
# | TDH | the 1 % excess example, printed inline without brackets as $(1/a)\ln(F_0-F_\infty)/(0.01F_\infty)$ and read here as $(1/a)\ln[(F_0-F_\infty)/(0.01F_\infty)]$; Tanaka and Shinohara as quoted: $F(\mathrm{TDH}) = 0.01F_0$ | 121 |
# | App. 2 | Geldart et al.: $E_{i\infty}/(\rho_e U_0) = 23.7\exp(-5.4U_{ts}/U_0)$, $\rho_e = \rho_g + \sum\rho_i$ | 127 |
#
# Code names: `correlation` (eqs 10, 12, 14-17), `eq6_coefficient`, `tdh_wen_chen`, `tdh_tanaka`, `eq18_over_finf`,
# `geldart`, `BatchElutriation` (the batch below), all in `model.py`; Fig. 3's caption gives the units (SI).
#
# The batch. Eq 2 writes the bed weight $W$ outside the derivative. For a bed that loses its fines the balance of
# each cut is $d(WX_i)/dt = -AE_iX_i$, so with $w_i = WX_i/W_0$ and $\theta = At/W_0$ (m$^2$s/kg):
# $dw_i/d\theta = -E_iw_i/\widehat W$, with $\widehat W = W/W_0 = \sum_i w_i$ (the page's balance). Eq 2 evaluated at
# fixed $W = W_0$ corresponds to $\widehat W = 1$. With $d\tau = d\theta/\widehat W$ the exact solution is
# $w_i = w_{i0}e^{-E_i\tau}$ and $\theta = \sum_{E_i\ne0}w_{i0}(1-e^{-E_i\tau})/E_i$, plus $w_{c0}\tau$ for the coarse cut
# with $E = 0$. Eq 2 with $W$ fixed is $\tau = \theta$.

# %% [markdown]
# ## Parameters and assumptions
#
# Printed and used: Table 1 and Table 2 (two to three digits), eqs 6, 12, 14-16, the labels of Figs 2 and 3, the range
# of applicability (p. 124), the George and Grace row of Appendix 1 and Geldart et al.'s form (Appendix 2, p. 127), and
# Grace (1986) Table 2 for the terminal velocity. Tables 1 and 2 give no uncertainty intervals for the entries used
# here. The page uses rounding corners at the printed digits (half a unit of the last digit).
#
# Values chosen for this page (CHOSEN) include the gas pair taken from the paper's printed range limits and the cut
# allocation for the batch. The batch adopts the 50 % fines fraction printed for George and Grace in Appendix 1. The
# list: $g$ = 9.81 m/s$^2$; $\rho_s$ = 2650
# kg/m$^3$ (silica sand); the gas pair $\rho_g$ = 1.18 kg/m$^3$, $\mu$ = 1.75e-5 kg/(m s), the limits of the printed
# range that also reproduce Fig. 2's coefficient (R1), with the alternative air near 300 K ($\rho_g$ = 1.177, $\mu$ =
# 1.846e-5) for the reported sensitivities in R2, R3 and R5; $U_{ts}$ of a sphere from Grace's Table 2 (Wen and Chen print no method);
# Table 2's second size read as 45.5 µm (printed 65.5) for the levels and the batch; $\rho_e = \rho_g$ in Geldart's
# form; the batch bed (four equal fines cuts at the Table 2 sizes, 12.5 % each, and 50 % coarse with $E = 0$, freeboard
# above the TDH, $U_0$ = 0.99 m/s, $W_0/A$ = 500 kg/m$^2$ only for a seconds axis); $F_0/F_\infty$ = 1000 for the TDH
# illustration (no number is printed; Fig. 6 shows eleven curves with a plateau, ten of them at about 13 to 90, read by eye, and the page chooses $r$ = 1000 to show both rules); the 90 % of the fines of the batch criterion; every verdict threshold of K1-K15 (in the claims below); the step ladder;
# the 1 µm slope point; "elasticity" = $d\ln E/d\ln d_p$.

# %%
cfg_table = pd.DataFrame([
    ("g", C0.g, "m/s2", "CHOSEN"), ("rho_s", C0.rho_s, "kg/m3", "CHOSEN, silica sand"),
    ("rho_g", C0.rho_g, "kg/m3", "CHOSEN, printed range limit (p. 124)"), ("mu", C0.mu, "kg/(m s)", "CHOSEN, printed range limit (p. 124)"),
    ("rho_g (alternative)", C0.rho_g_alt, "kg/m3", "CHOSEN, air near 300 K"), ("mu (alternative)", C0.mu_alt, "kg/(m s)", "CHOSEN, air near 300 K"),
    ("Table 2 second size", float(C0.row2_um), "um", "CHOSEN reading of the printed 65.5"),
    ("F0/F_inf (TDH illustration)", C0.r_illus, "-", "CHOSEN"), ("W0/A", C0.w0a, "kg/m2", "CHOSEN, seconds axis only"),
    ("fines fraction", C0.fines_fraction, "-", "printed 50 % (Appendix 1)"),
], columns=["parameter", "value", "unit", "source"])
print(cfg_table.to_string(index=False))

# %% [markdown]
# ## The data
#
# Two files of printed strings, read from the page images (nothing digitised): Wen and Chen's Tables 1 and 2, the range
# of applicability and the constants; Grace's Table 2. The Grace coefficients are the same printed numbers as rows
# `t2_*` of E2.3's data file; this page keeps its own copy and copies E2.3's three terminal-velocity functions instead
# of importing them. E2.3's findings on those rows: the pieces join with relative jumps of 1.17e-4 at $d^{\ast}$ = 3.8,
# -4.29e-4 at 7.58 and -6.97e-4 at 227. At the CHOSEN gas every Table 2 size has $d^{\ast} < 3.8$ (piece 1), so the jumps
# enter only the scans over the range. A third file holds independent check values: the plan's equations computed by
# a script that is not the page (numpy and scipy, no pymrm).
#
# Table 2 prints George and Grace's measurements. The page uses Table 2's experimental entries to compare deviations,
# to compare the two velocities and to test a possible exchange of entries. It makes no verdict on an individual
# measurement.

# %%
WC = load_data("wen-chen-1982-printed-tables.csv", page=PAGE, dtype=str)
GR = load_data("grace-1986-table2.csv", page=PAGE, dtype=str)
print(cite_data(load_meta("wen-chen-1982-printed-tables.csv", page=PAGE)))
print(cite_data(load_meta("grace-1986-table2.csv", page=PAGE)))
PR = M.printed_strings(WC, GR)
print(WC[WC.table == "T2"][["investigator_or_block", "row", "quantity", "printed", "page"]].to_string(index=False))

# %% [markdown]
# ## PyMRM implementation
#
# The audit, the correlation and the TDH are closed forms. The one solve is the batch elutriation, an ODE initial-value
# problem in time (structure S1). It is solved by backward-Euler steps: each step is the nonlinear system
# $w^{n+1} - w^n + \Delta\theta\,E\,w^{n+1}/\widehat W^{n+1} = 0$ with $\widehat W^{n+1} = \sum w^{n+1}$ for the five cut masses,
# solved by `pymrm.newton` with a `NumJac((1, 5))` Jacobian (one point, five fields; the last axis is coupled in full
# because $\widehat W$ couples every cut). Elutriated mass is accumulated from the same implicit fluxes. The page tracks
# $|\sum w + M_{out} - 1|$ at every step as the mass-balance companion. The smallest unknown falls to about 1e-3 at the end of the march (it stays
# above 1e-2 up to $\theta$ = 0.25), so NumJac's step of 1e-6 is a small secant. The step ladder is $\Delta\theta$ =
# 0.25/N, N = 50, 100, 200, 400, marched past $\theta_{90}$ (to 1.1 times eq 2's value, an upper bound); $\theta_{90}$ of the fines is the root of a cubic spline
# through the step values (`find_roots`, exactly one root required), then extrapolated in $\Delta\theta$. The checks are
# the exact $\tau$ solution and scipy's Radau. The numerical root searches use `pymrm.checks.find_roots` on specified
# brackets and require exactly one returned root in each search.
#
# Before any result the page's functions reproduce every row of the independent check table.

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
R1, R2, R3, R4 = S.r1_audit(PR), S.r2_table2(PR), S.r3_shape(PR), S.r4_tdh(PR)
TIMES["R1-R4"] = time.time() - _t
_t = time.time()
R5 = S.r5_batch(PR)
TIMES["R5"] = time.time() - _t
BASE = {}
for d_ in (R1, R2, R3, R4, R5):
    BASE.update({k: v for k, v in d_.items() if not k.startswith("_")})
if R2["_k6_straddle"]:
    raise RuntimeError("a K6 scan state straddles Re_pc: the hypothesis no longer covers the box")
print(f"pymrm ladder N = {', '.join(map(str, S.LADDER))}: at most {R5['_nit']} newton iterations per step")

# %% [markdown]
# ## Results
#
# ### R1: printed-number audit
#
# Table 1 (p. 122) prints the decay constant $a$ of 25 runs to 0.1 m$^{-1}$ and an average per investigator. Each
# recomputed mean can move by at most 0.05 under the rounding of its runs; the average is printed to 0.1. Eqs 14 and 15
# meet at $Re_p = (12.3/5.17)D_c^{-1}$, which agrees with eq 16's $2.38/D_c$ within printed rounding. Fig. 3 labels the
# locus of the joints "Z = 2.93×10 Re_p^-3.5", which agrees within printed rounding with eq 14 evaluated at eq 16
# ($5.17 \times 2.38^2$). Table 2's title gives the bed as 0.254 ×
# 0.432 m with an "equivalent column diameter assumed = 0.374m". Eq 6 with a gas pair gives the coefficient that Fig. 2
# prints as 1.34×10$^4$ (a fingerprint of the pair, taken with the inputs as exact; any pair on a curve in
# $(\rho_g, \mu)$ gives it).

# %%
rows = []
for inv, short in S.SHORT.items():
    rows.append((f"Table 1 mean, {inv}", f"{R1[f't1_mean_{short}']:.4f}", PR["T1"][inv][1],
                 f"overlap {R1[f't1_margin_{short}']:+.4f}"))
rows += [("12.3/5.17 (eq 15 over eq 14)", f"{R1['repc_coeff_from_14_15']:.6f} [{R1['repc_coeff_lo']:.6f}, {R1['repc_coeff_hi']:.6f}]",
          "2.38", f"overlap {R1['repc_margin']:+.4f}"),
         ("locus 5.17 x 2.38^2", f"{R1['locus_coeff_14']:.4f} [{R1['locus_coeff_14_lo']:.4f}, {R1['locus_coeff_14_hi']:.4f}]",
          "29.3 (2.93 x 10)", f"overlap {R1['locus_margin']:+.4f}"),
         ("equivalent diameter, area sqrt(4ab/pi)", f"{R1['dc_eq_area']:.6f} [{R1['dc_eq_area_lo']:.6f}, {R1['dc_eq_area_hi']:.6f}]",
          "0.374", f"overlap {R1['_dc_overlaps'][0]:+.6f}"),
         ("equivalent diameter, hydraulic 2ab/(a+b)", f"{R1['dc_eq_hydraulic']:.6f}", "0.374", f"overlap {R1['_dc_overlaps'][1]:+.5f}"),
         ("area diameter of p. 125's 0.254 x 0.632", f"{R1['dc_eq_area_0632']:.6f}", "0.374", f"overlap {R1['_dc_overlaps'][2]:+.5f}"),
         ("eq 6 coefficient at the CHOSEN gas", f"{R1['eq6_coeff_box']:.2f}", "1.34e4",
          f"inside by {R1['eq6_box_margin_lo']:.1f} and {R1['eq6_box_margin_hi']:.1f}"),
         ("eq 6 coefficient at 1.2, 1.8e-5", f"{R1['eq6_coeff_ambient_1p2_1p8']:.2f}", "1.34e4", "outside"),
         ("eq 6 coefficient at the alternative gas", f"{R1['eq6_coeff_alt']:.2f}", "1.34e4", "outside")]
print(pd.DataFrame(rows, columns=["check", "recomputed [corners]", "printed", "margin"]).to_string(index=False))

# %%
say("**Table 1:** <<n:d>> of 6 recomputed means overlap the printed averages at their rounding corners (smallest "
    "overlap <<m:.2f>>, Large et al.). The recommended $a$ = 4.0 m$^{-1}$ equals the median of the <<nr:d>> runs "
    "(<<med:.1f>>), while the mean of the runs is <<mr:.3f>> and the mean of the six averages <<ma:.4f>>. The paper gives "
    "a reason for recommending a default and does not specify how 4.0 was derived from Table 1. The averages span a factor <<fa:.4f>> and the runs a factor <<fr:.2f>>. **Eqs 14-16:** "
    "12.3/5.17 = <<rc:.6f>> overlaps 2.38 at the corners (overlap <<rm:.3f>>), and 5.17 x 2.38$^2$ = <<lc:.4f>> overlaps "
    "Fig. 3's 2.93×10 (overlap <<lm:.2f>>); at $Re_{pc}$ the two branches differ by the factor <<z:.6f>>. **Equivalent "
    "diameter:** the area-equivalent diameter of 0.254 × 0.432 m, <<da:.6f>> m, is the only one of 3 readings whose "
    "corner interval overlaps 0.374 (overlap <<dm:.6f>> m); the hydraulic diameter <<dh:.6f>> m and the area diameter "
    "of the '0.254 × 0.632 m' printed on p. 125, <<d6:.6f>> m, do not, so p. 125's 0.632 is inconsistent with Table 2's "
    "title and the p. 124 text. **Eq 6 against Fig. 2:** the CHOSEN pair gives <<c6:.2f>>, inside Fig. 2's interval "
    "[13350, 13450] by <<c6m:.1f>>; air at 1.2 and 1.8e-5 gives <<c6a:.1f>> and the alternative pair <<c6b:.1f>>, "
    "both outside. This identifies the pair only as one of a one-parameter family.",
    n=R1["k1_t1_overlap"], m=R1["k1_margin_min"], nr=R1["t1_n_runs"], med=R1["t1_median_runs"], mr=R1["t1_mean_runs"],
    ma=R1["t1_mean_of_averages"], fa=R1["t1_a_ratio_averages"], fr=R1["t1_a_ratio_runs"], rc=R1["repc_coeff_from_14_15"],
    rm=R1["repc_margin"], lc=R1["locus_coeff_14"], lm=R1["locus_margin"], z=R1["z14_over_z15_at_repc"],
    da=R1["dc_eq_area"], dm=R1["dc_eq_area_margin"], dh=R1["dc_eq_hydraulic"], d6=R1["dc_eq_area_0632"],
    c6=R1["eq6_coeff_box"], c6m=R1["k5_margin"], c6a=R1["eq6_coeff_ambient_1p2_1p8"], c6b=R1["eq6_coeff_alt"])

# %% [markdown]
# ### R2: Table 2 against the paper's own correlation
#
# Table 2 does not print the gas state, the particle density or the terminal-velocity method behind its E cal.
# Appendix 1 (p. 127) gives the gas of George and Grace's experiments as air at 300 to 445 K, which at atmospheric
# pressure lies inside the gas limits below; it does not say that Table 2 used that state. The page therefore compares K4 with a branchwise cap and a scan, and makes K7 a **bound at the printed diameter** using the
# paper's gas-property and particle-density limits (p. 124: 0.1 < $U_0$ < 10 m/s, 860 < $\rho_s$ < 7850 kg/m$^3$,
# 1.64e-1 < $\rho_g$ < 1.18 kg/m$^3$, 1.75e-5 < $\mu$ < 4.5e-5 kg/(m s), at $D_c$ = 0.374 m), for any terminal velocity
# that does not fall with size. The 30 µm row is below the stated size range (floor 37 µm), and the bound does not
# establish that the unprinted inputs met those limits. K6 uses Grace's $U_{ts}$ and K8 printed numbers only. The CHOSEN
# gas is shown beside a bound only as an illustration.
#
# - **K4, the 65.5 µm row.** In eqs 10-17, within a branch, $d\ln E/d\ln d_p \le 1/2$ for any $U_{ts}(d_p)$ that does not
#   fall with size: on branch 14, $\ln x = \mathrm{const} + \frac12(\ln d_p + \ln(U_0-U_{ts}))$, so $d\ln E/d\ln d_p =
#   \frac12 e(1-s) - s \le \frac12$ with $e \in (0, 1]$ the elasticity of $1-\epsilon$ in $x$ and $s \ge 0$. On branch 15
#   the full slope is $-e/2-(1-e/2)s\le0$. The one-half cap applies within either branch wherever the derivative exists.
#   The printed pair 65.5/63.5 µm requires the following secant slopes at the most favorable rounding corners.
# - **K6, the velocity ratio** (hypothesis, stated here: one gas state for all rows, Grace's $U_{ts}$, the printed range).
#   On the same branch $R(d_p)=E(1.22)/E(0.99)$ rises with $U_{ts}$, so $R(30)\le R(89.5)$ when both sizes stay on that
#   branch. The scan checks the ratios and straddles at the sampled states.
# - **K7, the supremum of E(30 µm, 1.22 m/s).** On branch 14 the dilute form $E \le 5.17D_c d_p^{1/2}(\rho_g/\mu)
#   (U_0-U_{ts})^{1.5}/(9.4g)$ bounds the exact one, does not contain $\rho_s$, and is largest at $U_{ts}$ = 0 and the
#   largest $\rho_g/\mu$ of the range; within those limits it holds for any $U_{ts}$ law and any $\rho_s$.
# - **K8, the text against the table**, by the paper's own deviation measure (p. 124). The printed radical ends before
#   "/N", so read literally it is $\sqrt{\Sigma}/N$; the RMS reading is $\sqrt{\Sigma/N}$. Both blocks have $N$ = 4, so
#   their ratio does not depend on the reading. The gap nearly disappears when the 89.5 µm row at 1.22 m/s is omitted,
#   and the ordering depends on the measure. The authors' own reservation is "This may be due to the non-circular bed"
#   (p. 125).

# %%
rows = [("K4 slope 65.5/63.5 um, 0.99 m/s (nominal; lower corner)", f"{R2['t2_elast_655_635_0p99']:.4f}; {R2['t2_elast_655_635_lo_0p99']:.4f}", "branchwise cap 0.5"),
        ("K4 slope 65.5/63.5 um, 1.22 m/s (nominal; lower corner)", f"{R2['t2_elast_655_635_1p22']:.4f}; {R2['t2_elast_655_635_lo_1p22']:.4f}", "branchwise cap 0.5"),
        ("model slope between 65.5 and 63.5 um, max over a 9x7x7x2 scan", f"{R2['t2_model_elast_max_scan']:.4f}", "branchwise cap 0.5 (V5)"),
        ("K6 printed R(30)/R(89.5), lower corner", f"{R2['t2_R30_over_R895_lo']:.4f}", f"model max {R2['t2_model_R30_over_R895_max_scan']:.5f} + 0.05"),
        ("K7 printed 14.0, lower corner", "13.95", f"dilute bound {R2['t2_sup_E30_122']:.4f} (ratio {R2['k7_ratio']:.4f})"),
        ("seven entries at the printed sizes (all but 14.0), largest |E/printed - 1| in %, both gases", f"{R2['t2_seven_max_dev_pct']:.2f}", "CHOSEN threshold 12"),
        ("K8 deviation 0.99 m/s (RMS; literal)", f"{R2['t2_dev_rms_0p99']:.4f}; {R2['t2_dev_literal_0p99']:.4f}", ""),
        ("K8 deviation 1.22 m/s (RMS; literal)", f"{R2['t2_dev_rms_1p22']:.4f}; {R2['t2_dev_literal_1p22']:.4f}", f"ratio {R2['t2_dev_ratio_122_099']:.4f}"),
        ("K8 ratio without 89.5 um at 1.22 m/s (RMS, N = 3 and 4)", f"{R2['t2_dev_ratio_drop_895']:.4f}", "leave-one-row-out"),
        ("K8 ratio by the RMS of ln(cal/exp)", f"{R2['t2_devlog_ratio_122_099']:.4f}", "symmetric measure"),
        ("K7 sup and ratio, size and velocity at upper rounding corners", f"{R2['t2_sup_E30_122_corners']:.4f}", f"ratio {R2['k7_ratio_corners']:.4f}")]
print(pd.DataFrame(rows, columns=["test", "value", "against"]).to_string(index=False))
lv = []
for u in ("0.99", "1.22"):
    for i in range(4):
        tag = f"{u.replace('.', 'p')}_row{i}"
        lv.append((u, PR["T2"][(u, i)][0] + (" (read 45.5)" if i == 1 else ""), PR["T2"][(u, i)][2],
                   f"{R2[f't2_Ecal_{tag}']:.4f}", f"{R2[f't2_Ecal_over_printed_{tag}']:.4f}", f"{R2[f't2_eps_{tag}']:.5f}"))
print("\nCHOSEN closure (illustration, not a verdict):")
print(pd.DataFrame(lv, columns=["U0", "dp printed, um", "E cal printed", "E CHOSEN", "ratio", "eps"]).to_string(index=False))

# %%
say("**K4:** the printed pairs at 65.5 and 63.5 µm require secant slopes of at least <<e1:.3f>> at 0.99 m/s (7.05 and "
    "6.01) and <<e2:.3f>> at 1.22 m/s (10.2 and 9.38), allowing for rounding. The branchwise cap is 0.5 and the largest "
    "modeled secant on the scan is <<em:.4f>>. The smaller of the two required slopes is <<k4:.2f>> times the branchwise "
    "cap. Read as 45.5 µm, the row "
    "gives E(45.5)/E(30) = <<q1:.4f>> with the CHOSEN closure (<<q2:.4f>> with the alternative gas) against the printed "
    "<<qp:.4f>>; read as 45.5 µm the CHOSEN closure is within <<f455:.3f>> % of both printed entries, and its computed "
    "<<wl:.1f>> % fit window is approximately <<wlo:.2f>> to <<whi:.2f>> µm. That is a reading, not a correction: the "
    "possible 45.5 µm reading would continue the sieve means 45.5 = (38 + 53)/2, 63.5 = (53 + 74)/2 and 89.5 = (74 + "
    "105)/2 (an observation, not a statement of the paper). At 0.99 m/s the printed size of 65.5 µm gives "
    "<<e655:.3f>> with the CHOSEN closure. **K6:** the printed ratio of the 30 µm velocity ratio to the 89.5 µm one is at "
    "least <<r6:.4f>>, while the model's largest over a 15 × 11 × 11 scan of the range is <<rm:.5f>> (margin <<m6:.4f>> "
    "above that plus 0.05; <<ns:d>> scan states straddle $Re_{pc}$; <<nk:d>> states with $U_{ts}(89.5\\ µm) \\ge U_0$ "
    "carry no flux and are skipped). With a terminal-velocity law below about 0.85 times Grace's, "
    "a branch crossing for 89.5 µm between the two velocities is possible. The scan with Grace's law found none. "
    "**K7:** the printed 14.0 has a "
    "lower corner 13.95, which is <<k7:.4f>> times the dilute upper bound <<sup:.4f>> of the correlation at 30 µm, 1.22 m/s "
    "and the printed $D_c$, over the stated gas-property and particle-density limits (at $Re_p$ = <<rep:.4f>>, "
    "branch <<br:d>>; with the exact $\\epsilon$ the supremum is <<sx:.4f>>). With the printed size and velocity at "
    "their upper rounding corners the bound is <<supc:.3f>> and the ratio <<k7c:.4f>>. At the nominal size and velocity, "
    "reaching 13.95 would require $D_c \\ge$ <<dcn:.4f>> m, longer than the bed's long side of 0.432 m. The CHOSEN "
    "closure gives <<c30:.4f>>. The audit does not identify a cause for the 14.0. **K8:** the paper's mean deviation is "
    "<<d1:.4f>> at 0.99 m/s and <<d2:.4f>> at 1.22 m/s (RMS "
    "reading; literal <<l1:.4f>> and <<l2:.4f>>). In both readings the high-velocity block has <<k8:.4f>> times the "
    "deviation of the low-velocity block, the reverse of the text by that measure. Omitting the 89.5 µm row at 1.22 m/s "
    "nearly closes the gap (RMS ratio <<k8d:.4f>>), and the root mean square of ln(cal/exp) reverses the order "
    "(<<k8l:.4f>>). At 63.5 and 89.5 µm the printed measurements fall with velocity (ratios <<x2:.4f>> and "
    "<<x3:.4f>>); exchanging those two exp entries between the blocks would give <<s1:.4f>> and <<s2:.4f>> (ratio "
    "<<s3:.4f>>), a possibility the page names, not a correction. At the Table 2 conditions the CHOSEN voidage runs "
    "from <<ea:.5f>> to <<eb:.5f>>, inside the printed 'ranges from 0.99 to 0.9999' (p. 124). Table 2's 30 µm lies "
    "below the printed range's lower size, 37 µm.",
    e1=R2["t2_elast_655_635_lo_0p99"], e2=R2["t2_elast_655_635_lo_1p22"], em=R2["t2_model_elast_max_scan"],
    k4=R2["k4_elast_lo_min"] / 0.5, q1=R2["t2_ratio_455_30_model_0p99"], q2=R2["t2_ratio_455_30_model_0p99_alt"],
    qp=R2["t2_ratio_455_30_printed_0p99"], e655=R2["t2_E655_literal_0p99"], r6=R2["t2_R30_over_R895_lo"],
    rm=R2["t2_model_R30_over_R895_max_scan"], m6=R2["k6_margin"], ns=R2["_k6_straddle"], nk=R2["_k6_skipped"],
    k7=R2["k7_ratio"], sup=R2["t2_sup_E30_122"], rep=R2["t2_sup_rep"], br=R2["_sup_branch"],
    sx=R2["K_sup_exact_eps_E30_122"], dcn=R2["t2_dc_needed_for_14"], c30=R2["t2_Ecal_1p22_row0"],
    d1=R2["t2_dev_rms_0p99"], d2=R2["t2_dev_rms_1p22"], l1=R2["t2_dev_literal_0p99"], l2=R2["t2_dev_literal_1p22"],
    k8=R2["t2_dev_ratio_122_099"], x2=R2["t2_exp_R_row2"], x3=R2["t2_exp_R_row3"], s1=R2["t2_dev_rms_0p99_swap"],
    s2=R2["t2_dev_rms_1p22_swap"], s3=R2["t2_dev_ratio_swap"], ea=R2["t2_eps_min"], eb=R2["t2_eps_max"],
    f455=R2["t2_misfit_455_pct"], wlo=R2["t2_window_lo_um"], whi=R2["t2_window_hi_um"], wl=R2["t2_window_misfit_pct"],
    supc=R2["t2_sup_E30_122_corners"], k7c=R2["k7_ratio_corners"], k8d=R2["t2_dev_ratio_drop_895"],
    k8l=R2["t2_devlog_ratio_122_099"])

# %%
say("**Seven of eight:** at the printed sizes (65.5 and 63.5 µm as printed) and 0.99 and 1.22 m/s, the page's function "
    "gives values within <<m7:.1f>> % of the printed E cal for every entry except the 14.0 at 30 µm and 1.22 m/s, "
    "with the CHOSEN closure and with the alternative gas. Between the printed 65.5 and 63.5 µm rows the printed "
    "E would have to rise with size faster than the branchwise cap allows (K4). The <<m7:.1f>> % holds for sand of 2650 kg/m3 in "
    "air at 300 K, which Table 2 does not state; at 293 K the largest deviation of the seven is <<m293:.1f>> %, at 445 K "
    "<<m445:.1f>> % (air at 101325 Pa, ideal gas, Sutherland viscosity).",
    m7=R2["t2_seven_max_dev_pct"], m293=S.t2_seven_dev_at_air(PR, C0, 293.0), m445=S.t2_seven_dev_at_air(PR, C0, 445.0))

# %%
st0 = S.state(S.printed(PR, C0), C0)
dgrid = np.geomspace(5e-6, 200e-6, 300)
fig, ax = plt.subplots(figsize=(7.5, 4.4))
for U0, col in ((0.99, "tab:blue"), (1.22, "tab:red")):
    ax.plot(dgrid * 1e6, [M.E_of(d, U0, st0) for d in dgrid], color=col, label=f"eqs 10-17, CHOSEN closure, {U0} m/s")
    ax.plot(dgrid * 1e6, [M.geldart(d, U0, st0) for d in dgrid], color=col, ls=":", label=f"Geldart (App. 2, rho_e = rho_g), {U0} m/s")
    u = f"{U0:.2f}"
    for i, dp in enumerate((30, 45.5, 63.5, 89.5)):
        ax.plot(dp, float(PR["T2"][(u, i)][2]), "o", color=col, mfc="none" if i != 1 else col)
    ax.plot(65.5, float(PR["T2"][(u, 1)][2]), "x", color=col, ms=8)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("d_p, um"); ax.set_ylabel("E, kg/(m2 s)")
ax.set_title("Table 2's E cal (circles; filled: second row at 45.5 um, x: as printed at 65.5 um)", fontsize=9)
ax.set_ylim(0.3, 60)
ax.legend(fontsize=7, loc="lower left")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### R3: the shape of the correlation
#
# Below the size where $Re_p$ reaches $Re_{pc}$, branch 14 applies, and as $d_p \to 0$ with $U_{ts} \to 0$ the slope
# tends to $\frac12$: E vanishes as $d_p^{1/2}$ (an identity of the class, from K4's form with $e \to 1$, $s \to 0$).
# By eqs 14-17 as printed, E falls as $d_p^{1/2}$ in the limit of vanishing size. The authors' range stops at 37 µm
# (p. 124), so that limit is an extrapolation, not a prediction of theirs; inside the range, for sand at 0.99 m/s in the column of Table 2, only the stretch from 37 µm
# to the peak falls. The text, describing Fig. 12 (p. 123), says "the elutriation rate constant will reach a constant
# value for small particles". The drawn curves of Fig. 12 (p. 124; sand, $D_c$ read as 1.01 m, axis 10 to 1000 µm,
# curves ending near 200 to 400 µm) do neither: read by eye at 300 ppi (error about 5 %), they rise down to 10 µm, to
# about 47, 55 and 65 kg/(m2 s) at 1.52, 2.13 and 2.74 m/s. Between the two limits of eqs 14-17 E has a maximum in
# $d_p$. For the illustrated conditions the calculation locates the peak by a bracketed root of `slope_dp`.
# At fixed $U_{ts}$ the velocity exponent is $n = d\ln E/d\ln U_0 = \frac{U_0}{U_0-U_{ts}}(1 \pm \frac12 e)$ (+ on
# branch 14, - on 15), so in the dilute limit $n$ = 6 at $U_0 = \frac43 U_{ts}$ and $n$ = 4 at $1.6U_{ts}$. The paper:
# "could be as high as the 6th power of the gas velocity for lower gas velocities. At higher gas velocities, the power
# diminishes to less than one." (p. 123).

# %%
# Fig. 12's three velocities at 10 µm: eqs 14-17 as printed, and eq 15 alone (c16 = 0 puts the switch of eq 16 at
# zero, so branch 15 applies at every size), sand, D_c = 1.01 m, the CHOSEN gas.
_st12 = dict(st0, Dc=1.01)
F12 = {U: (M.E_of(10e-6, U, _st12), M.E_of(10e-6, U, dict(_st12, c16=0.0))) for U in (1.52, 2.13, 2.74)}
say("Fig. 12 at 10 µm (sand, $D_c$ = 1.01 m, 1.52, 2.13 and 2.74 m/s): eqs 14-17 as printed give <<a1:.1f>>, <<a2:.1f>> and "
    "<<a3:.1f>> kg/(m2 s) (CHOSEN closure), against about 47, 55 and 65 read by eye. The curves are close to eq 15 continued "
    "below the switch of eq 16, which gives <<b1:.1f>>, <<b2:.1f>> and <<b3:.1f>>. All of this is below the 37 µm floor.",
    a1=F12[1.52][0], a2=F12[2.13][0], a3=F12[2.74][0], b1=F12[1.52][1], b2=F12[2.13][1], b3=F12[2.74][1])

# %%
say("At 1 µm and 0.99 m/s the slope is <<s:.4f>> (finite-difference second route within <<g:.1e>>), and E is <<e1:.4f>> "
    "kg/(m2 s) at 1 µm and <<e10:.4f>> at 10 µm (CHOSEN closure). E peaks at <<d1:.2f>> µm (<<m1:.4f>> kg/(m2 s), "
    "$U_{ts}/U_0$ = <<u1:.4f>>) at 0.99 m/s and at <<d2:.2f>> µm (<<m2:.4f>>, $U_{ts}/U_0$ = <<u2:.4f>>) at 1.22 m/s, "
    "both on branch 14. For 30 µm the exponent is 6 at $U_0$ = <<n6:.6f>> m/s, i.e. <<r6:.5f>> $U_{ts}$ (below the "
    "range's 0.1 m/s; this size is itself below the 37 µm floor). For sand of 37 and 89.5 µm it is 6 (in the dilute "
    "limit) at $U_0 = \\frac43 U_{ts}$ = <<u37:.2f>> and <<u90:.2f>> m/s, inside the stated velocity range, in line with the "
    "paper's \"as high as the 6th power\". "
    "For 30 µm the exponent is 4 at <<n4:.6f>> m/s (<<r4:.5f>> $U_{ts}$). Where $Re_p$ crosses $Re_{pc}$ (at $U_0$ = "
    "<<ur:.5f>> m/s), the exponent drops from <<nb:.5f>> to <<na:.5f>>, a factor <<nj:.4f>>. Up to 10 m/s, the "
    "branch-14 minimum and branch-15 supremum are approximately <<nmin:.4f>> and <<nmax:.4f>>, respectively (the "
    "exponent at 10 m/s is <<n10:.5f>>). With the alternative gas the peak at 0.99 m/s is at <<da:.3f>> µm, the "
    "exponent drops <<nja:.4f>>-fold, and the corresponding branch limits are approximately <<nmina:.4f>> and "
    "<<nmaxa:.4f>>. "
    "Geldart's form (CHOSEN $\\rho_e = \\rho_g$) instead tends to the finite 23.7 $\\rho_g U_0$ = "
    "<<gl:.4f>> kg/(m2 s) at 0.99 m/s for vanishing size and gives <<g0:.4f>>, <<g1:.4f>>, <<g2:.4f>>, <<g3:.4f>> at the "
    "four Table 2 sizes (second read as 45.5 µm). Read with computed loadings $\\rho_i = E_iX_i/U_0$, Geldart's $\\rho_e$ "
    "becomes $\\rho_g/(1 - 23.7\\sum_i X_i e^{-5.4U_{ts}/U_0})$, which has no positive value once that sum reaches "
    "1/23.7 = <<gs:.4f>>.",
    s=R3["C_slope_dp_1um"], g=R3["v_slope_fd_gap"], e1=R3["C_E_1um"], e10=R3["C_E_10um"], d1=R3["C_dpmax_um_0p99"],
    m1=R3["C_Emax_0p99"], u1=R3["C_ut_over_U0_at_dpmax_0p99"], d2=R3["C_dpmax_um_1p22"], m2=R3["C_Emax_1p22"],
    u2=R3["C_ut_over_U0_at_dpmax_1p22"], n6=R3["C_U0_n6_30um"], r6=R3["C_U0_over_ut_n6_30um"], n4=R3["C_U0_n4_30um"],
    r4=R3["C_U0_over_ut_n4_30um"], ur=R3["C_U0_at_repc_30um"], nb=R3["C_n_below_repc_30um"],
    na=R3["C_n_above_repc_30um"], nj=R3["C_n_jump_ratio_30um"], nmin=R3["C_n_min_branch14_30um"],
    nmax=R3["C_n_max_branch15_30um"], n10=R3["C_n_at_10_m_s_30um"], gl=R3["C_geldart_limit_dp0_0p99"],
    g0=R3["C_geldart_0p99_row0"], g1=R3["C_geldart_0p99_row1"], g2=R3["C_geldart_0p99_row2"],
    g3=R3["C_geldart_0p99_row3"], gs=R3["C_geldart_ratio_rho_e_singular_fines"], da=R3["C_dpmax_um_0p99_alt"],
    u37=4 / 3 * M.terminal_velocity(37e-6, st0), u90=4 / 3 * M.terminal_velocity(89.5e-6, st0),
    nja=R3["C_n_jump_ratio_30um_alt"], nmina=R3["C_n_min_branch14_30um_alt"], nmaxa=R3["C_n_max_branch15_30um_alt"])
if R3["_n_decreasing"] != 399:
    raise RuntimeError("n is not monotone on branch 14: its minimum is not the end value")

# %%
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for dp, col in ((30e-6, "tab:blue"), (45.5e-6, "tab:green"), (89.5e-6, "tab:red")):
    ut = M.terminal_velocity(dp, st0)
    ug = np.geomspace(ut * 1.02, 10.0, 600)
    ax.plot(ug, [M.velocity_exponent(dp, u, st0, ut=ut) for u in ug], color=col, label=f"{dp * 1e6:g} um")
for lvl in (4, 6):
    ax.axhline(lvl, color="k", lw=0.6, ls="--")
ax.axhline(1, color="k", lw=0.6, ls=":")
ax.axvline(R3["C_U0_at_repc_30um"], color="tab:blue", lw=0.6, ls=":", label="Re_pc, 30 um")
ax.axvspan(0.99, 1.22, color="grey", alpha=0.15, label="Table 2 velocities")
ax.set_xscale("log"); ax.set_ylim(0, 12)
ax.set_xlabel("U0, m/s"); ax.set_ylabel("n = d ln E / d ln U0 (U_ts fixed)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### R4: the freeboard profile and the TDH
#
# Wen and Chen use TDH "in the loose sense as conventionally used: 'the height of freeboard above which rate of solids
# entrainment does not change appreciably'" (p. 120), and give the formula for an excess of one per cent as an example
# (p. 121). With a common $a$ for all cuts, eqs 7, 8 and 18 summed over the cuts give the mixture the same decay law with
# $F_\infty = \sum_i E_iX_i$ (an identity, since $\sum X_i = 1$). With $r = F_0/F_\infty$, Wen and Chen's rule gives
# $\mathrm{TDH}_{WC} = \ln((r-1)/f)/a$ with $f$ = 0.01, and Tanaka and Shinohara's as quoted gives $\mathrm{TDH}_{TS} =
# \ln((r-1)/(fr-1))/a$, which exists only for $r > 100$. Hence, from eq 18 alone: each decade of $f$ adds $\ln 10/a$;
# $\mathrm{TDH}_{TS} < \mathrm{TDH}_{WC}$ exactly when $r > 101$; $\mathrm{TDH}_{WC} - \mathrm{TDH}_{TS} = \ln(r-100)/a$.
# These are identities of the decay law, not findings about data, and no TDH of a real bed is computed. No
# $F_0/F_\infty$ is printed as a number. Read by eye from Fig. 6 (p. 121; error about 15 %), ten of its eleven curves
# with a plateau start about 13 to 90 times above it. For nine of these ten (up to about 60) the flux never falls to
# 0.01 $F_0$ and Tanaka and Shinohara's rule has no solution; the tenth, about 90, reaches 100 within its error. The heights
# below are at the common $a$ recommended on p. 122, not those of the beds: the $a$ of Table 1 differs from bed to bed and a
# height is inversely proportional to it. $r$ = 1000 is CHOSEN to show both rules.

# %%
FIG6_R = (13.0, 90.0)   # ends of the readings by eye of Fig. 6 (ratio of the first point of a curve to its plateau)
say("At the decay constant $a$ = <<a:.1f>> m$^{-1}$ the one per cent rule gives <<h1:.2f>> m at r = <<r1:.0f>> and <<h2:.2f>> m "
    "at r = <<r2:.0f>>, the ends of the readings of Fig. 6; Tanaka and Shinohara's rule exists only for r > 100.",
    a=R4["_a4"], h1=M.tdh_wen_chen(FIG6_R[0], R4["_a4"]), h2=M.tdh_wen_chen(FIG6_R[1], R4["_a4"]), r1=FIG6_R[0], r2=FIG6_R[1])

# %%
say("Each decade of the chosen fraction adds <<pd:.4f>> m at the recommended $a$ = <<a:.1f>> m$^{-1}$ (f = 0.1, 0.01, "
    "0.001 give <<f1:.4f>>, <<f2:.4f>>, <<f3:.4f>> m at r = <<r:.0f>>). At r = <<r:.0f>>, $\\mathrm{TDH}_{WC}$ is "
    "<<w1:.4f>>, <<w2:.4f>>, <<w3:.4f>>, <<w4:.4f>>, <<w5:.4f>> m for $a$ = <<a1:.1f>>, <<a2:.1f>>, <<a3:.1f>>, <<a4:.1f>>, "
    "<<a5:.1f>> m$^{-1}$ (smallest run, smallest average, recommended, largest average, largest run of Table 1): the "
    "printed $a$ alone moves the TDH by a factor <<fa:.4f>> over the averages and <<fr:.2f>> over the runs. Tanaka and "
    "Shinohara's rule gives <<t1:.4f>> m at r = <<r:.0f>>, shorter by <<df:.4f>> m = ln(<<rm:.0f>>)/4. On r = 100.5, "
    "101.5, 150, 1e3, 1e4, 1e6 it is the shorter in <<nts:d>> of 6 cases (all but 100.5, where it is <<ts5:.4f>> m "
    "against <<wc5:.4f>> m), and it does not exist in <<nno:d>> of 2 cases (r = 50, 100); the roots of eq 18 itself "
    "agree with the closed forms within <<rg:.1e>> m. Wen and Chen reject the approximation because it gives a TDH they describe as too small "
    "compared with experimental data. On eq 18 the two rules choose different fractions.",
    pd=R4["H_per_decade_a4"], a=R4["_a4"], f1=R4["H_tdh_wc_f1e-1_r1e3_a4"], f2=R4["H_tdh_wc_r1e3_a4p0"],
    f3=R4["H_tdh_wc_f1e-3_r1e3_a4"], r=C0.r_illus, w1=R4["H_tdh_wc_r1e3_a2p2"], w2=R4["H_tdh_wc_r1e3_a3p5"],
    w3=R4["H_tdh_wc_r1e3_a4p0"], w4=R4["H_tdh_wc_r1e3_a6p4"], w5=R4["H_tdh_wc_r1e3_a6p6"], a1=R1["_a_run_min"],
    a2=R1["_a_avg_min"], a3=R4["_a4"], a4=R1["_a_avg_max"], a5=R1["_a_run_max"], fa=R1["t1_a_ratio_averages"],
    fr=R1["t1_a_ratio_runs"], t1=R4["H_tdh_ts_r1e3_a4"], df=R4["H_tdh_diff_r1e3_a4"], rm=C0.r_illus - 100,
    nts=R4["k11_n_ts_shorter"], ts5=R4["H_tdh_ts_r100p5_a4"], wc5=R4["H_tdh_wc_r100p5_a4"], nno=R4["k11_n_no_ts"],
    rg=max(R4["v4_root_gap"], 1e-15))

# %%
rg_ = np.geomspace(100.01, 1e6, 400)
fig, ax = plt.subplots(figsize=(7.5, 4.0))
ax.plot(rg_, [M.tdh_wen_chen(x, R4["_a4"]) for x in rg_], label="Wen-Chen: F - F_inf = 0.01 F_inf")
ax.plot(rg_, [M.tdh_tanaka(x, R4["_a4"]) for x in rg_], label="Tanaka-Shinohara as quoted: F = 0.01 F0")
ax.axvline(100, color="k", lw=0.6, ls=":"); ax.axvline(101, color="k", lw=0.6, ls="--")
ax.set_xscale("log"); ax.set_xlabel("r = F0 / F_inf"); ax.set_ylabel("TDH, m (a = 4.0 1/m)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### R5: batch elutriation of a chosen 50 % fines bed
#
# Appendix 1 prints George and Grace's bed as silica sand with 30-90 µm fines, 90-272 µm coarse and 50 % fines; no size
# distribution, bed weight or freeboard is printed. The CHOSEN bed: four equal fines cuts at Table 2's sizes (second read
# as 45.5 µm), 50 % coarse with $E = 0$, freeboard above the TDH ($K_i = E_i$), 0.99 m/s. The page compares the exact
# balance with eq 2 taken literally (fixed $W$); $\theta_{90}$ is the scaled time (m$^2$ s/kg) at which 90 % of the fines are
# gone. Quoted pymrm values are Richardson-extrapolated on the step ladder.

# %%
say("The four cuts have E = <<e0:.4f>>, <<e1:.4f>>, <<e2:.4f>>, <<e3:.4f>> kg/(m2 s). The exact balance empties 90 % of "
    "the fines at $\\theta_{90}$ = <<t9:.6f>> m2 s/kg (<<ts:.1f>> s at the CHOSEN $W_0/A$ = 500 kg/m2), eq 2 with $W$ "
    "fixed at <<te:.6f>>: **<<k12:.4f>> times too long** (<<k12a:.4f>> with the alternative gas). The pymrm ladder "
    "gives $\\theta_{90}$ = <<tr:.6f>> (Richardson), a ratio of <<k12r:.4f>>. With the second size as printed (65.5 µm) the ratio is <<k12p:.4f>>, and with <<ff:.2f>> "
    "of the bed as fines it is <<k12f:.4f>>. The 45.5 µm cut is the first to lose 90 % "
    "(at <<c1:.5f>>), before 30 µm (<<c0:.5f>>), 63.5 µm (<<c2:.5f>>) and 89.5 µm (<<c3:.5f>>), because E(45.5)/E(30) "
    "- 1 = <<m:.4f>> (<<ma:.4f>> with the alternative gas) is positive. This order rests on the CHOSEN reading 45.5 µm: "
    "as printed, 65.5 µm has E = <<e655:.4f>>, below the 30 µm cut. At $\\theta$ = 0.25 the bed holds <<W:.6f>> of its "
    "initial weight and <<fl:.6f>> of its fines (eq 2 says <<fe:.6f>>).",
    e0=R5["B_E_cut0"], e1=R5["B_E_cut1"], e2=R5["B_E_cut2"], e3=R5["B_E_cut3"], t9=R5["B_theta_fines90_exact"],
    ts=R5["B_t_fines90_s_W0A500"], te=R5["B_theta_fines90_eq2"], k12=R5["B_ratio_fines90_eq2_over_exact"],
    k12a=R5["B_alt_ratio_fines90_eq2_over_exact"], tr=R5["r5_theta90_rich"], k12r=R5["r5_theta90_ratio_rich"],
    c0=R5["B_theta90_cut0_exact"], c1=R5["B_theta90_cut1_exact"], c2=R5["B_theta90_cut2_exact"],
    c3=R5["B_theta90_cut3_exact"], m=R5["k13_margin"], ma=R5["k13_margin_alt"], e655=R2["t2_E655_literal_0p99"],
    W=R5["B_wtot_theta025"], fl=R5["B_fines_left_theta025_exact"], fe=R5["B_fines_left_theta025_eq2"],
    k12p=R5["B_ratio_fines90_eq2_over_exact_655"], ff=R5["B_fines_fraction_low"],
    k12f=R5["B_ratio_fines90_eq2_over_exact_low_fines"])
if R5["k13_first_cut"] != 1:
    raise RuntimeError("the 45.5 um cut is not the first to empty")

# %%
E_, w0_ = R5["_E"], R5["_w0"]
tg = np.linspace(0, 0.4, 200)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
taus = [M.batch_exact(E_, w0_, t)[0] if t > 0 else 0.0 for t in tg]
for i, (dp, col) in enumerate(zip((30, 45.5, 63.5, 89.5), ("tab:blue", "tab:green", "tab:orange", "tab:red"))):
    ax.plot(tg, [w0_[i] * math.exp(-E_[i] * t) for t in taus], color=col, label=f"{dp:g} um, exact")
    ax.plot(tg, w0_[i] * np.exp(-E_[i] * tg), color=col, ls="--", lw=0.8)
ax.plot(tg, [sum(w0_ * np.exp(-E_ * t)) - 0.5 for t in taus], "k", lw=1.2, label="all fines, exact (W - coarse)")
_lv = S.ladder_level(E_, w0_, 50, C0)[1]
ax.plot(_lv["theta"][::6], _lv["w"][::6, :4].sum(axis=1), "k.", ms=4, label="pymrm, N = 50 (every 6th step)")
ax.set_xlabel("theta = A t / W0, m2 s/kg"); ax.set_ylabel("w_i = W X_i / W0")
ax.set_title("Batch elutriation: exact balance (solid) and eq 2 with W fixed (dashed)", fontsize=9)
ax.legend(fontsize=7)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Validation
#
# Rules fixed before the run:
#
# - V1: backward-Euler ladder N = 50, 100, 200, 400 to $\theta$ = 0.25: observed orders of every fines-cut mass, $W/W_0$,
#   the cumulative elutriated mass at $\theta$ = 0.25 and of $\theta_{90}$ (fines), each in [0.9, 1.1], applied per
#   quantity;
# - V2: Richardson values (first order, last two pairs) against the exact $\tau$ solution within max(3 × the change of
#   the extrapolant between the last two pairs, 1e-9 relative), per quantity;
# - V3: round-off companion $|\sum w + M_{out} - 1| \le$ 1e-12 at every step of every level;
# - V4: Radau (rtol 1e-12) against the exact solution at $\theta$ = 0.25 within 1e-9 relative, and the roots of eq 18
#   against the TDH closed forms within 1e-9 m;
# - V5: the K4 slope scan of the range below its analytic bound 0.5, the dilute supremum above the exact-$\epsilon$
#   value at the same state, and the analytic slope against a finite-difference second route within 1e-8.

# %%
for k, lo_, hi_ in R5["_orders"]:
    lv_ = [l_[k] for l_ in R5["_levels"]]
    print(f"V1 {k:8s}: levels {', '.join(f'{v:.10f}' for v in lv_)}; orders {lo_:.4f}-{hi_:.4f}")
for k, g_, t_ in R5["_gaps"]:
    print(f"V2 {k:8s}: |Richardson - exact| = {g_:.2e}, tolerance {t_:.2e} (ratio {g_ / t_:.3f})")
print(f"V3 companion: at most 1e-12 at every step (here {R5['v3_companion']:.1e})")
print(f"V4 Radau - exact at theta = 0.25: at most 1e-9 relative (here {R5['v4_radau_gap']:.1e}); "
      f"eq 18 roots - closed forms at most 1e-9 m (here {R4['v4_root_gap']:.1e})")
print(f"V5 slope scan max {R2['t2_model_elast_max_scan']:.4f} <= 0.5; dilute sup - exact = {R2['v5_sup_dilute_minus_exact']:.5f} "
      f"> 0; slope analytic - finite difference at most 1e-8 (here {R3['v_slope_fd_gap']:.1e})")

# %% [markdown]
# ### Claims
#
# Values carry their tolerance; verdicts are bounds whose threshold was fixed before the run (CHOSEN, margins printed
# above); identities are labelled as identities.

# %%
VAL = (["t1_mean_" + s for s in S.SHORT.values()]
       + ["t1_median_runs", "t1_mean_runs", "t1_mean_of_averages", "t1_a_ratio_averages", "t1_a_ratio_runs",
          "repc_coeff_from_14_15", "locus_coeff_14", "z14_over_z15_at_repc", "dc_eq_area", "dc_eq_hydraulic",
          "dc_eq_area_0632", "eq6_coeff_box", "eq6_coeff_ambient_1p2_1p8", "eq6_coeff_alt",
          "t2_elast_655_635_lo_0p99", "t2_elast_655_635_lo_1p22", "t2_R30_over_R895_lo",
          "t2_model_R30_over_R895_max_scan", "t2_sup_E30_122", "t2_sup_rep", "K_sup_exact_eps_E30_122",
          "t2_dc_needed_for_14", "t2_dev_rms_0p99", "t2_dev_rms_1p22", "t2_dev_literal_0p99", "t2_dev_literal_1p22",
          "t2_dev_rms_0p99_swap", "t2_dev_rms_1p22_swap", "t2_dev_ratio_swap", "t2_exp_R_row2", "t2_exp_R_row3",
          "t2_eps_min", "t2_eps_max", "t2_E655_literal_0p99", "t2_ratio_455_30_model_0p99",
          "t2_ratio_455_30_printed_0p99", "t2_ratio_455_30_model_0p99_alt", "t2_Ecal_1p22_row0",
          "v5_sup_dilute_minus_exact", "t2_dev_ratio_drop_895", "t2_devlog_ratio_122_099", "t2_sup_E30_122_corners",
          "k7_ratio_corners", "t2_misfit_455_pct", "t2_window_misfit_pct", "t2_window_lo_um", "t2_window_hi_um",
          "C_dpmax_um_0p99_alt", "B_ratio_fines90_eq2_over_exact_655", "B_ratio_fines90_eq2_over_exact_low_fines",
          "B_fines_fraction_low",
          "C_E_1um", "C_E_10um", "C_U0_n6_30um", "C_U0_over_ut_n6_30um", "C_U0_n4_30um", "C_U0_over_ut_n4_30um",
          "C_U0_at_repc_30um", "C_n_below_repc_30um", "C_n_above_repc_30um", "C_n_at_10_m_s_30um",
          "C_geldart_limit_dp0_0p99", "C_geldart_ratio_rho_e_singular_fines"]
       + [f"C_{k}_{u}" for k in ("dpmax_um", "Emax", "ut_over_U0_at_dpmax") for u in ("0p99", "1p22")]
       + [f"C_geldart_0p99_row{i}" for i in range(4)]
       + ["H_per_decade_a4", "H_tdh_ts_r1e3_a4", "H_tdh_diff_r1e3_a4", "H_tdh_ts_r100p5_a4", "H_tdh_wc_r100p5_a4",
          "H_tdh_wc_f1e-1_r1e3_a4", "H_tdh_wc_f1e-3_r1e3_a4"]
       + [f"H_tdh_wc_r1e3_a{a}" for a in ("2p2", "3p5", "4p0", "6p4", "6p6")]
       + [f"B_E_cut{i}" for i in range(4)] + [f"B_theta90_cut{i}_exact" for i in range(4)]
       + ["B_theta_fines90_exact", "B_theta_fines90_eq2", "B_t_fines90_s_W0A500", "B_alt_ratio_fines90_eq2_over_exact",
          "B_wtot_theta025", "B_fines_left_theta025_exact", "B_fines_left_theta025_eq2"])
for n_ in VAL:
    claims.value(n_, BASE[n_], rtol=1e-9)
for n_ in ("r5_theta90_rich", "r5_theta90_ratio_rich"):
    claims.value(n_, BASE[n_], rtol=1e-6)
CH = "verdict threshold fixed before the run (CHOSEN)"
BOX = "holds for every state in the range of applicability and any U_ts law"
BOUNDS = [  # name, min, max, basis, note, structural
    ("repc_margin", 0.0, None, "chosen", "12.3/5.17 and 2.38 corner intervals overlap; " + CH, False),
    ("locus_margin", 0.0, None, "chosen", "5.17 x 2.38^2 and Fig. 3's 2.93 x 10 corner intervals overlap; " + CH, False),
    ("dc_eq_area_margin", 0.0, None, "chosen", "area-equivalent diameter corner interval overlaps 0.374; " + CH, False),
    ("k5_margin", 0.0, None, "chosen", "eq 6 coefficient at the CHOSEN gas inside Fig. 2's [13350, 13450] (a fingerprint, inputs exact)", False),
    ("k4_elast_lo_min", 2.0, None, "chosen", "printed slope (lower corners) at least 4 x the sup 0.5; " + BOX, False),
    ("t2_model_elast_max_scan", None, 0.5, "theory", "branchwise cap: d ln E/d ln d_p <= 1/2 within a branch (V5)", False),
    ("k6_margin", 0.0, None, "chosen", "printed R(30)/R(89.5) lower corner >= model max + 0.05; hypothesis: one gas state, Grace's U_ts", False),
    ("k7_ratio", 1.2, None, "chosen", "printed 14.0 lower corner over the supremum; " + BOX, False),
    ("t2_seven_max_dev_pct", None, 12.0, "chosen", "largest |E/printed - 1| over the seven entries other than the 14.0, at the printed sizes, both gases; " + CH, False),
    ("t2_dev_ratio_122_099", 1.2, None, "chosen", "paper's deviation measure, 1.22 over 0.99 block (same in both readings); " + CH, False),
    ("C_slope_dp_1um", 0.49, 0.51, "theory", "slope at 1 um near the d_p^(1/2) limit (identity of the class)", False),
    ("k10_n6_dev", None, 0.005, "theory", "|U0/U_ts at n = 6 - 4/3| for 30 um (dilute identity)", False),
    ("C_n_jump_ratio_30um", 2.5, None, "chosen", "exponent drop at Re_pc; " + CH, False),
    ("C_n_jump_ratio_30um_alt", 2.5, None, "chosen", "exponent drop at Re_pc, alternative gas; " + CH, False),
    ("C_n_min_branch14_30um_alt", 1.0, None, "chosen", "n on branch 14 stays above 1, alternative gas; " + CH, False),
    ("C_n_max_branch15_30um_alt", None, 1.0, "chosen", "n on branch 15 below 1 up to 10 m/s, alternative gas; " + CH, False),
    ("C_n_min_branch14_30um", 1.0, None, "chosen", "n on branch 14 stays above 1 (monotone, end value); " + CH, False),
    ("C_n_max_branch15_30um", None, 1.0, "chosen", "n on branch 15 below 1 up to 10 m/s (scan of 200 points); " + CH, False),
    ("B_ratio_fines90_eq2_over_exact", 1.3, None, "chosen", "eq 2 with W fixed over the exact theta90 of the fines; " + CH, False),
    ("k13_margin", 0.02, None, "chosen", "E(45.5)/E(30) - 1, CHOSEN closure; " + CH, False),
    ("k13_margin_alt", 0.02, None, "chosen", "E(45.5)/E(30) - 1, alternative gas; " + CH, False),
    ("v1_order_min", 0.9, 1.1, "theory", "backward Euler, per quantity, smallest of 7 quantities x 2 triples", False),
    ("v1_order_max", 0.9, 1.1, "theory", "backward Euler, per quantity, largest", False),
    ("v2_gap_over_tol", None, 1.0, "chosen", "V2 rule: max(3 x Richardson change, 1e-9 relative)", False),
    ("v3_companion", None, 1e-12, "identity", "sum(w) + M_out = 1 with M_out from the implicit fluxes, to the newton residual", False),
    ("v4_radau_gap", None, 1e-9, "tolerance", "Radau rtol 1e-12 against the tau solution", False),
    ("v4_root_gap", None, 1e-9, "tolerance", "find_roots xtol 1e-15 on eq 18 against the closed forms", False),
    ("v_slope_fd_gap", None, 1e-8, "tolerance", "central difference, step 1e-5: truncation and round-off near 1e-10", False),
    ("v4_diff_closed_gap", None, 1e-12, "identity", "TDH_WC - TDH_TS = ln((f r - 1)/f_wc)/a, an identity of eq 18", True),
]
for n_, lo_, hi_, b_, note_, s_ in BOUNDS:
    claims.bound(n_, BASE[n_], min=lo_, max=hi_, basis=b_, note=note_, structural=s_)
claims.count("k1_t1_overlap", R1["_t1_margins"], 0.0, min_margin=0.01, relative=False,
             note="Table 1 investigators whose recomputed mean overlaps the printed average, of 6")
claims.count("k3_n_overlap", R1["_dc_overlaps"], 0.0, min_margin=1e-4, relative=False,
             note="readings of the equivalent diameter (area, hydraulic, area of 0.632) overlapping 0.374, of 3")
claims.count("k11_n_ts_shorter", R4["_k11_diffs"], 0.0, min_margin=0.05, relative=False,
             note="r in {100.5, 101.5, 150, 1e3, 1e4, 1e6} where TDH_TS < TDH_WC, of 6 (identity of eq 18)")
claims.exact("k11_n_no_ts", R4["k11_n_no_ts"], note="r in {50, 100} with no TDH_TS, of 2 (identity of eq 18)")
claims.exact("k13_first_cut", R5["k13_first_cut"], margin=R5["k13_margin"], min_margin=0.02,
             note="index of the first cut to lose 90 % (1 = 45.5 um, CHOSEN reading)")
print(f"{len(claims.metrics)} claims registered")

# %% [markdown]
# ### The break table
#
# Each row injects one defect through `Cfg` (a misread printed string, a changed exponent or constant, a changed page
# choice, or a defect in one route only) and reruns all five studies with the page's own functions. Each row reruns all
# five studies with the page's functions and compares the available, finite values for registered claims with their
# checks.

# %%
ROWS = [  # (label, configuration)
    ("control: clean rerun", C0),
    ("Table 1 averages divided by n - 1", replace(C0, mean_divisor_offset=1)),
    ("Table 1 Tweddle et al. run read 6.3", replace(C0, misread=(("T1:Tweddle et al. (1970):0", "6.3"),))),
    ("Table 1 Large et al. run 3 read 7.6", replace(C0, misread=(("T1:Large et al. (1976):2", "7.6"),))),
    ("Table 1 Bachovchin et al. run 3 read 3.0", replace(C0, misread=(("T1:Bachovchin et al. (1979):2", "3.0"),))),
    ("Table 1 Large et al. average read 6.9", replace(C0, misread=(("T1avg:Large et al. (1976)", "6.9"),))),
    ("eq 15 coefficient read 13.3", replace(C0, misread=(("CONST:eq15_coefficient", "13.3"),))),
    ("eq 14 coefficient read 5.27", replace(C0, misread=(("CONST:eq14_coefficient", "5.27"),))),
    ("eq 16 coefficient read 2.48", replace(C0, misread=(("CONST:eq16_coefficient", "2.48"),))),
    ("equivalent diameter read as hydraulic", replace(C0, equivalent="hydraulic")),
    ("Table 2 title short side read 0.264 m", replace(C0, misread=(("Dc", "0.264 x 0.432"),))),
    ("gas density 1.20 kg/m3", replace(C0, rho_g=1.20)),
    ("eq 6 coefficient read 3.17e-9", replace(C0, misread=(("CONST:eq6_coefficient", "3.17 x 10^-9"),))),
    ("Fig. 2 coefficient read 1.43e4", replace(C0, misread=(("CONST:fig2_coefficient", "1.43 x 10^4"),))),
    ("Table 2 row 2 cal read 6.05 and 9.40", replace(C0, misread=(("T2:0.99:1:cal", "6.05"), ("T2:1.22:1:cal", "9.40")))),
    ("eq 14 exponent -1.0", replace(C0, p14=-1.0)),
    ("Table 2 cal(30 um, 1.22 m/s) read 9.40", replace(C0, misread=(("T2:1.22:0:cal", "9.40"),))),
    ("D_c 0.52 m in the supremum", replace(C0, dc_sup=0.52)),
    ("range upper gas density read 1.28", replace(C0, misread=(("RANGE:hi:rho_g", "1.28"),))),
    ("exp entries of 63.5 and 89.5 um exchanged between the blocks", replace(C0, swap_exp_rows=(2, 3))),
    ("Table 2 exp(63.5 um, 0.99 m/s) read 3.6", replace(C0, misread=(("T2:0.99:2:exp", "3.6"),))),
    ("Table 2 exp(89.5 um, 1.22 m/s) read 6.53", replace(C0, misread=(("T2:1.22:3:exp", "6.53"),))),
    ("particle density 2000 kg/m3", replace(C0, rho_s=2000.0)),
    ("eq 14 exponent -2.0", replace(C0, p14=-2.0)),
    ("eq 15 written in eq 14's form (5.17 D_c, -1.5)", replace(C0, eq15_from_eq14=True)),
    ("Geldart coefficient read 27.3", replace(C0, misread=(("CONST:geldart_coefficient", "27.3"),))),
    ("finite-difference step 0.1 in the slope's second route", replace(C0, fd_h=0.1)),
    ("Wen-Chen fraction f = 1", replace(C0, f_wc=1.0)),
    ("Tanaka-Shinohara fraction 0.02", replace(C0, f_ts=0.02)),
    ("decay constant x (1 + 1e-6) in the eq 18 root route only", replace(C0, a_root_scale=1.0 + 1e-6)),
    ("recommended a read 4.5", replace(C0, misread=(("CONST:a_recommended", "4.5"),))),
    ("fines fraction 5 %", replace(C0, fines_fraction=0.05)),
    ("window misfit 1.2 % for Table 2's second row", replace(C0, window_misfit=0.012)),
    ("comparison bed with 10 % fines", replace(C0, fines_fraction_low=0.10)),
    ("alternative gas density 1.30 kg/m3", replace(C0, rho_g_alt=1.30)),
    ("eq 14 exponent -2.5", replace(C0, p14=-2.5)),
    ("E x 1.01 in the pymrm route only", replace(C0, e_scale_pymrm=1.01)),
    ("E x 1.01 in the Radau route only", replace(C0, e_scale_radau=1.01)),
    ("Crank-Nicolson in the pymrm route", replace(C0, theta_s=0.5)),
    ("elutriated mass from the old state (explicit outflow)", replace(C0, outflow_explicit=True)),
]


_t = time.time()
claims.define_rows([r_ for r_, _ in ROWS])
BREAK, CRASH = [], set()
for row, cfg in ROWS:
    Mb = {}
    for f in (S.r1_audit, S.r2_table2, S.r3_shape, S.r4_tdh, S.r5_batch):   # each study on its own
        try:
            with np.errstate(all="ignore"):
                Mb.update(f(PR, cfg))
        except (ValueError, RuntimeError, ZeroDivisionError) as e:
            print(f"{row} [{f.__name__}]: {type(e).__name__}: {str(e)[:90]}")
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
print(f"{'injected defect':<64} {'claims failed':>13}")
for r_, _ in ROWS:
    print(f"{r_[:64]:<64} {sum(by_row.get(r_, [])):13d}")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}; rows with a study that raised: {', '.join(sorted(CRASH)) or 'none'}")
print(f"\nrun time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# ## What the numbers say

# %%
say("**Within printed rounding, <<n1:d>> of 6 Table 1 averages agree, the crossover from eqs 14-15 agrees with eq 16 "
    "and Fig. 3's locus, and the area-equivalent diameter agrees with 0.374 m. Table 2 is their only comparison of the "
    "elutriation correlation with data that prints the single values; Figs 4 and 9-13 show points as symbols, and the text "
    "gives two summary numbers (80 % of the data within 50 %, p. 120; a mean deviation of 20 % for 170 points, p. 124). At the printed "
    "sizes seven of its eight calculated values are within <<m7:.1f>> % of what the correlation gives for sand of 2650 kg/m3 "
    "in air at 300 K; the 14.0 at 30 µm "
    "and 1.22 m/s exceeds the fixed-diameter bound using the paper's gas-property and particle-density limits (ratio "
    "<<k7:.2f>>). The row printed 65.5 µm needs a secant slope at least <<k4:.2f>> times the branchwise cap (read as "
    "45.5 µm it is within <<f455:.2f>> % of both printed entries, and the computed <<wl:.1f>> % fit window runs from "
    "about <<wlo:.1f>> to <<whi:.1f>> µm under the chosen closure). By the paper's own deviation measure the 1.22 m/s "
    "block has <<k8:.2f>> times the deviation of the 0.99 m/s block, the reverse of the text by that measure. Omitting "
    "the 89.5 µm row at 1.22 m/s nearly closes the gap (RMS ratio <<k8d:.4f>>), and the root mean square of ln(cal/exp) "
    "reverses the order (<<k8l:.4f>>). The authors call the low-velocity comparison \"not satisfactory\" and write "
    "\"This may be due to the non-circular bed\" (p. 125). Under the chosen closure the correlation falls as $d_p^{1/2}$ for the finest fines, below the authors' "
    "37 µm floor, and peaks near <<dm:.0f>> µm at 0.99 m/s; Fig. 12 shows neither that nor the constant value of the "
    "text. The exponent of the velocity is six at $U_0=<<r6:.3f>>U_{ts}$ for 30 µm, falling <<nj:.2f>>-fold at the "
    "branch switch. A TDH needs its tolerance: each decade of the chosen fraction adds ln 10/a = <<pd:.2f>> m at the "
    "recommended a = 4.0 m$^{-1}$, and Tanaka and Shinohara's rule is the shorter whenever $F_0 > 101F_\\infty$, an "
    "identity of eq 18, not a finding about data. For the chosen 50 % fines bed, the pymrm comparison gives a "
    "fixed-weight eq 2 time <<k12:.2f>> times the varying-weight time to lose 90 % of the fines, and the 45.5 µm cut "
    "reaches 90 % loss before the 30 µm cut.** The page uses Table 2's experimental entries to compare deviations, to "
    "compare the two velocities and to test a possible exchange of entries. It makes no verdict on an individual "
    "measurement.",
    m7=R2["t2_seven_max_dev_pct"],     n1=R1["k1_t1_overlap"], k4=R2["k4_elast_lo_min"] / 0.5, sup=R2["t2_sup_E30_122"], k7=R2["k7_ratio"], k8=R2["t2_dev_ratio_122_099"],
    dm=R3["C_dpmax_um_0p99"], r6=R3["C_U0_over_ut_n6_30um"], nj=R3["C_n_jump_ratio_30um"], pd=R4["H_per_decade_a4"],
    k12=R5["B_ratio_fines90_eq2_over_exact"], f455=R2["t2_misfit_455_pct"], wlo=R2["t2_window_lo_um"],
    whi=R2["t2_window_hi_um"], wl=R2["t2_window_misfit_pct"], k8d=R2["t2_dev_ratio_drop_895"],
    k8l=R2["t2_devlog_ratio_122_099"])

# %% [markdown]
# **What the page does not claim.** That Table 2's entries are misprints: the 65.5 µm row requires slopes above the branchwise cap and the scanned maximum,
# and 14.0 exceeds the fixed-diameter bound at 30 µm. The page uses 45.5 µm as a possible reading and leaves the cause of
# the 14.0 open. That George
# and Grace's data were consulted or are wrong. That the CHOSEN gas, $\rho_s$ or $U_{ts}$ are what Wen and Chen used
# (only that the gas pair reproduces Fig. 2's coefficient and that the CHOSEN closure comes close to some Table 2
# entries, R2). That the correlation is wrong for fine particles in reality: its $d_p^{1/2}$ limit lies below the printed
# 37 µm floor, and Fig. 12's curves below it are not compared with data. That Tanaka and Shinohara's rule is wrong (only the identity), that $a$ = 4.0 is the median by design,
# anything about Figs 2-13 beyond their printed labels and three readings of Fig. 12 and two of Fig. 6, read by eye, that pymrm adds capability beyond the exact solution or scipy, or
# that a TDH of any real bed was computed. Misprints, inconsistencies and a formula ambiguity recorded from the page images: "0.254 × 0.632 m"
# on p. 125 against 0.432 elsewhere (R1); the Notation's "W = weight fraction of the bed, kg" where eq 2 needs the bed
# weight; Table 1's header "a (L/m)" for m$^{-1}$; the mean-deviation radical ending before "/N" allows a literal reading alongside the RMS reading (K8); "chanelling" (p. 124).

# %% [markdown]
# ## What pymrm adds
#
# Said plainly: nothing the closed forms do not give. The batch balance has the exact $\tau$ solution, and scipy's Radau
# also solves it. The audit, the correlation and the TDH are closed forms. pymrm's
# `newton` with backward-Euler steps and a `NumJac` Jacobian is shown as the S1 template a user extends, checked against
# the exact solution (orders, Richardson values, the mass companion); `checks.find_roots` locates roots on the supplied brackets
# ($\theta_{90}$, the $d_p$ maximum, the velocity of a given exponent, the TDH by eq 18) and `checks.observed_orders`
# evaluates the step ladder. What a solve would have to add that the closed form cannot: a surface flux that depends on
# the remaining bed's composition (eq 6 with the $U_{mf}$ of the remaining bed below the TDH). It would need a different
# solution, since the constant-rate exponentials would no longer apply. Wen and Chen cite the closures for $U_{mf}$ and
# $D_B$ without printing them, so it is not built.
#
# What the page adds to the gallery: E1.1 and E2.1 are the bubbling bed below the surface, E1.2 bubble rise, E1.4
# interphase transfer, E2.3 Geldart's boundaries and Grace's terminal velocity. None has a freeboard, a TDH or
# elutriation; this page is the gallery's first.

# %% [markdown]
# ## Reuse
#
# `model.correlation(dp, U0, st)` gives E and every intermediate for a parameter dictionary `st` (`studies.state` builds
# it); `model.BatchElutriation(E, w0)` marches any number of cuts, and a freeboard of height H is $K_i = E_i + (F_0 -
# E_i)e^{-aH}$ in place of $E_i$. Use the correlation within its printed range (37 µm to 3400 µm, with the other limits on p. 124). The
# underlying experiments used primarily room-temperature air, and the authors advise care with other gases or
# temperatures. State the TDH fraction whenever a TDH is quoted. $F_0$ (kg/(m2 s)) comes from eq 6 or a measurement.
# Eq 6 as printed makes $F_0$ proportional to the column area $A$ (and to $D_B$), and its range is narrower: columns of 0.051 to 0.61 m and 0.12 to
# 0.9 m/s (Fig. 2). Above the TDH $F_0$ matters only within the chosen tolerance, but the TDH itself depends on it, through the term $\ln(F_0/F_\infty - 1)/a$. For the chosen batch, the fixed-weight approximation has
# a larger time error at 50 % fines than at 5 %. Eq 2 with fixed $W$ is the dilute limit of the varying-weight balance.
# For equal rates $E$ in all fines cuts, a fines fraction $f$ gives the ratio of the fixed-weight to the exact time to
# lose 90 % of the fines as $\ln 10/(0.9f + (1-f)\ln 10)$, which depends on the initial $f$ alone (the rest of the bed is not elutriated). With unequal rates the ratio is larger.
# The batch uses 30 µm as its smallest cut, below the 37 µm floor advised above. Related: E2.3 (Grace's terminal velocity, the same Table 2), A1.7, E2.1, E1.2, E1.1, E1.4.

# %%
# The opening at the top is typed text: each computed number in it is checked here against its computed value.
assert f"{R4['H_per_decade_a4']:.2f}" == "0.58" and f"{R3['C_dpmax_um_0p99']:.0f}" == "44"
assert f"{R2['t2_seven_max_dev_pct']:.0f}" == "12" and f"{R2['k7_ratio']:.1f}" == "1.3"

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

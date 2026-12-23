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
# title: "Thompson–Bi–Grace bubbling/turbulent model: the printed conversions need a smaller Péclet number than the printed correlation gives"
# description: "Works out what the printed numbers of Thompson, Bi and Grace's generalized bubbling/turbulent fluidized-bed model decide. The single-phase limit has an exact solution. With the printed Péclet correlation its mean excess over the eleven ADPFR entries below 100 is at least 0.8 percentage point over the tested rounding corners and voidages. With the printed inputs taken as exact, a Péclet number 0.53 to 0.60 times as large reproduces all twelve entries, each at a compatible voidage; within the rounding of the inputs the range is about 0.5 to 0.8. With the bubble velocity and the inputs as printed, one factor (0.58) and a fitted voidage of 0.51 let the two-phase model, solved in pymrm and by eigenmodes, reproduce the bubbling and the blended column; at the drawn voidage of 0.48 it does so only with a bubble size near 75 mm, which the 0.08 m of the paper's Table 2 admits and the 80 mm of its text does not. With the dense-phase gas at the minimum fluidization velocity in the bubbling limit, in place of the printed bubble velocity, it does so at 0.48 with the inputs as printed, and the gas split follows the paper's figure from 0.1 m/s up. An unweighted least-squares refit of the Péclet coefficient to the printed data at the paper's two fit velocities gives about 0.14. With first-order kinetics the blended model leaves the band of its two end models, slightly; on the runs used in no fit, Table 1 does not rank it above the bubbling model."
# categories: [sec:E, struct:S3, struct:S7, tier:T1, data:tier6]
# date: 2026-12-17
# ---
#
# # Thompson, Bi and Grace generalized bubbling/turbulent model
#
# **Catalog ID:** `E2.4` · **Structures:** `S3`, `S7` · **Tier:** T1
#
# **Thompson, Bi and Grace (1999) print conversions for a turbulent fluidized bed that their correlation for axial gas
# mixing does not give: the Péclet number (gas flow over axial mixing) must be about 0.6 times as large, 0.5 to 0.8
# within the rounding of the inputs.** With that one factor and a fitted voidage of 0.51, their equations also give
# most conversions printed for the bubbling and blended beds. Putting the dense phase at the minimum fluidization
# velocity, in place of their printed bubble velocity, also matches the gas split they draw from 0.1 m/s up; this is a
# reconstruction. With the printed correlation, the blended conversions lie on average 2 points above the measurements
# from 0.75 m/s up.
#
# Thompson, Bi and Grace (1999) write one model for a fluidized bed from the bubbling to the turbulent regime. A
# two-phase bubbling model (G2PB: a low-density L phase and a high-density H phase, both axially dispersed, with
# interphase exchange and Danckwerts conditions) is merged into a single-phase axially dispersed plug flow (ADPFR)
# by averaging three parameters, the L-phase gas velocity, its dispersion coefficient and its solids fraction, with
# the probability $P_T(U)$ that the bed is turbulent (eqs 27-29). One code gives all three models: $P_T = 0$ (G2PB),
# $P_T = 1$ (ADPFR) and a sigmoid (GBT). Table 1 prints Sun's ozone-decomposition data beside the three models'
# conversions, as integers. Table 2 lists model parameters and properties; the voidage at minimum fluidization is not
# given as a number, but Figs. 3 and 5 draw it at 0.48. The paper checked its numerical ADPFR results against an
# analytical solution. This page works out what those printed numbers decide, solves the two-phase model in pymrm and
# by an exact eigenmode route, and extends it to second-order kinetics.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.11"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "E2.4-thompson-bi-grace-bubbling-turbulent"  # equals the page directory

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
# Imports. pymrm: construct_convflux_upwind, construct_div, construct_grad and compute_boundary_values (the
# two-phase model on one (n, 2) layout), newton (second order), checks.find_roots (crossings, windows),
# checks.observed_orders (the cell ladder). numpy and scipy: the Danckwerts closed form, the eigenmode route,
# solve_bvp (second route), the fits.
import contextlib
import io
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
# Fluidized-bed reactor models are usually written for one regime: two-phase bubbling models below the transition
# velocity $U_c$, near-homogeneous dispersed plug flow above it. Thompson, Bi and Grace (1999, cited below as
# [TBG]) bridge the two with "probabilistic averaging" of the model parameters rather than of the predictions. Their
# test case is Sun's (1991) ozone decomposition on FCC catalyst in a column 0.1 m in diameter and 2 m high, twelve
# runs at two catalyst activities and six gas velocities; [TBG] explain that "The simple first-order kinetics and known
# rate constants of this system allow us to assess how well the GBT model captures the effects of hydrodynamic
# behavior on conversion across regime transitions". [TBG] fit three parameters: $f_{kq}$ and $\phi_{L0}$ to the runs at $U$ = 0.10 and 0.30 m/s, and the
# Péclet coefficient: "Next, for turbulent conditions, the Peclet number coefficient f_Pe in Eq. (37) was estimated
# using the ADPFR model and only the data at U = 0.95 and 1.15 m/s." (p. 2181). They conclude that "In contrast, the
# GBT model gives good predictions of conversion at all U." (p. 2183).
#
# Two printed facts make the paper testable without its program. The ADPFR column of Table 1 comes from the same
# code with $P_T = 1$, and "Numerical accuracy was confirmed by comparing the prediction of exit ozone conversion by
# the GBT model with P_T = 1 to the analytical solution of Eqs. (14)-(16): the numerical calculations were within
# 0.01% of the analytical ADPFR solution for all U and k_r." (p. 2181). The page evaluates that analytical
# solution with the printed inputs and closures, including eq 37, a chosen reaction-rate basis and a voidage at
# minimum fluidization $\varepsilon_{mf}$ that is only drawn (0.48 in Figs. 3 and 5).

# %% [markdown]
# ## The published model
#
# Steady state, height-independent properties, no radial variation (p. 2177). For phase $j \in \{L, H\}$ with
# volume fraction $\psi_j$, gas velocity $u_j$, dispersion coefficient $D_{z,j}$ and solids fraction $\phi_j$, and a
# first-order reaction (reading A below: rate $k_r\phi_jC_j$ per unit volume of phase $j$):
#
# $$u_L C_L' = D_{z,L} C_L'' - k_r\phi_L C_L - k_q a_I \varepsilon_L (C_L - C_H) \qquad (2)$$
# $$u_H C_H' = D_{z,H} C_H'' - k_r\phi_H C_H + \frac{\psi_L}{\psi_H} k_q a_I \varepsilon_L (C_L - C_H) \qquad (3)$$
# $$z = 0:\ u_j (C_j - C_{IN}) = D_{z,j} C_j' \quad (4), \qquad z = H:\ C_j' = 0 \quad (5), \qquad
#   C_{out} = q_L C_L(H) + q_H C_H(H),\ q_j = \psi_j u_j / U \quad (1, 9).$$
#
# The ADPFR (eqs 14-16) is the same with one phase: $U C' = D_z C'' - k_r\phi C$, Danckwerts inlet, closed outlet.
# The transition equations (p. 2179) average the L-phase parameters between their bubbling and turbulent values,
#
# $$u_L = (1 - P_T)U_b + P_T U \ (27), \quad D_{z,L} = (1 - P_T)D_m + P_T\frac{UH}{Pe} \ (28), \quad
#   \phi_L = (1 - P_T)\phi_{L0} + P_T\phi \ (29), \quad \psi_L = \frac{\varepsilon - \varepsilon_{mf}}{1 - \phi_{L0}
#   - \varepsilon_{mf}} \ (30),$$
#
# with $\phi_H$ and $u_H$ from the solids and gas balances, $D_{z,H} = D_z$ (eq 38) and the closures (pp. 2179-2180):
# $U_c = 0.57 Ar^{0.46}\mu_G/(\rho_G d_p)$ (31), $\varepsilon = 1 - (1 - \varepsilon_{mf})/(1 + (U - U_{mf})/(0.711
# \sqrt{g d_b}))$ (32), $U_{mf} = \frac{\mu_G}{\rho_G d_p}(\sqrt{27.2^2 + 0.0408 Ar} - 27.2)$ (33), $U_b = (U -
# U_{mf})(1 + 0.711\sqrt{g d_b}/U)$ (34), $k_q = f_{kq}(U_{mf}/3 + 2\sqrt{D_m\varepsilon_{mf}U_b/(\pi d_b)})$ (35),
# $a_I = 6/d_b$ (36), and
#
# $$Pe = \frac{UH}{D_z} = f_{Pe}\,Ar^{0.32}(D_t/d_p)^{0.02344}\,Sc^{-0.2317}\,(H/D_t)^{0.2854}. \qquad (37)$$
#
# $P_T(U) = P[U > U_c]$ (eq 39) is the cumulative probability for the gamma-distributed transition velocity $U_c$ (eqs 39-40; Fig. 2: mean 0.485
# m/s, $\sigma$ = 0.2 m/s); the GBT runs used "a sigmoidal approximation to the cumulative gamma distribution" (p. 2181), not printed.
# The bed holds $M_s = (1 - f_c)M_{s0} = \rho_S\phi H A_c$, so $\phi H$ = 0.31 m at every $U$; $H$ is "the expanded bed
# height" (p. 2179). As cited by [TBG], equation (31) is from Bi and Grace (1995), (32) from Clift and Grace (1985), (33) from Grace
# (1982), (34) is modified from Davidson and Harrison (1962), (35) is from Sit and Grace (1981), (37) is from Bi and
# Grace (1997), and the G2PB is from Grace (1984). None of these sources was consulted.
#
# | symbol | code | unit | | symbol | code | unit |
# |---|---|---|---|---|---|---|
# | $u_L, u_H$ | `uL`, `uH` | m/s | | $\psi_L, \psi_H$ | `psiL`, `psiH` | - |
# | $D_{z,L}, D_{z,H}$ | `DL`, `DH` | m2/s | | $k_q a_I\varepsilon_L$, $(\psi_L/\psi_H)k_qa_I\varepsilon_L$ | `KL`, `KH` | 1/s |
# | $\phi_L, \phi_H$ | `phiL`, `phiH` | - | | $k_r\phi_L, k_r\phi_H$ | `rL`, `rH` | 1/s |
# | $q_L, q_H$ | `qL`, `qH` | - | | $Pe$ multiplier | `m` | - |

# %% [markdown]
# ## Parameters and assumptions
#
# Every printed number is read from the data file as a string, so that half a unit of its last digit can be taken
# (the rounding corners). $H$ in eq 37 is not a choice: eq 37 writes $Pe = UH/D_z$ and the Notation (p. 2184) defines
# $H$ as "expanded bed height, m" ($H_t$, "reactor height, m", is a separate symbol). The column height $H_t$ = 2 m and
# the bed height at minimum fluidization $\phi H/(1 - \varepsilon_{mf})$ are scored beside it in R2 as sensitivities,
# not as readings.
#
# Page choices (CHOSEN), each labelled where it is used:
#
# - **Reaction basis, reading A:** rate $k_r\phi_jC$ per unit volume of phase $j$ ($k_r$ per particle volume). The
#   Notation gives $k_r$ in s$^{-1}$ and $R$ in kmol/(kg s), so $\rho R$ in eqs 2, 3 and 14 is not a rate per volume
#   as printed; readings B ($k_r\rho_S\phi_jC$) and D ($k_r\varepsilon_jC$) are scored below.
# - **$\varepsilon_{mf}$:** not printed as a number; Figs. 3 and 5 draw 0.48 (reading E2): p. 2179 gives
#   $\varepsilon_{mf}$ as the low-$U$ limit of the H-phase voidage, and at the lowest $U$ Fig. 3 has the H-phase gas
#   from 0.522 to 1 of the bed and Fig. 5 an H-phase density of 822 kg/m3 against $\rho_S$ = 1580 kg/m3.
#   The scans use the window [0.40, 0.60]; reading E1 fits it jointly with a Péclet multiplier
#   $m$ (Nelder-Mead from (0.6, 0.5), xatol 1e-10, fatol 1e-11, at most 1000 iterations, over the 11 ADPFR entries below 100 and the 12 G2PB entries;
#   "100" read as at least 99.5).
# - **Bubbling limit of $u_L$ in eq 27:** eq 34 as printed, the bubble rise velocity that the paper assigns (p. 2179). A second reading, which the paper does
#   not print, has the dense
#   phase at $U_{mf}$, so that the gas balance gives $u_L = (U - \psi_HU_{mf})/\psi_L$ (`split="Umf"` in `phases`; eq 34
#   stays in eq 35). It is used only in the section on the gas split, beside eq 34.
# - **$P_T$:** the gamma CDF with mean 0.485 m/s and standard deviation 0.2 m/s (Fig. 2 caption). Readings: mean 0.49
#   (text p. 2180), mean at eq 31's $U_c$, and a logistic with the same mean and variance.
# - **$D_t$ = 0.102 m** (Table 2) everywhere; the captions' 0.10 m is scored.
# - **Eq 4 for $u_H < 0$:** applied as printed, as the total flux $u_HC_{IN}$ at $z = 0$.
# - **The $f_{Pe}$ refit:** unweighted least squares on conversion; the single-point window is shown beside it.
# - **Test condition:** $k_r$ = 2.41 1/s, $U$ = 0.50 m/s, $\varepsilon_{mf}$ = 0.50, $m$ = 1.
# - **Runs used in no fit:** $U$ = 0.50 and 0.75 m/s (p. 2181 names the fitted ones).
# - **Second order (R7):** rate $k_r\phi_jC_j^2$ with $k_2 C_{IN} = k_r$.
# - **Thresholds** of C1 to C6, fixed before the run (listed with the claims).

# %%
WK = load_data("thompson-bi-grace-1999-printed-tables.csv", page=PAGE, dtype=str)
PR = S.printed(WK)
_p, _h = PR["p"], PR["half"]
print(pd.DataFrame([dict(quantity=k, value=_p[k], half_unit=_h[k]) for k in _h]).to_string(index=False))
print(f"text: U_c {PR['uc_text']} m/s (p. 2180), mean U_c {PR['uc_mean']} m/s and sigma {PR['sigma']} m/s "
      f"(Fig. 2 caption), column height {_p['Ht']} m, diameter {PR['Dt_text']} m (p. 2179)")
print(f"CHOSEN: eps_mf window {S.EPS_WIN}, test eps_mf {S.EPS_TEST}, figure reading eps_mf {S.EPS_FIG}, "
      f"runs used in no fit: U = {[PR['US'][i] for i in S.OOS]} m/s")

# %% [markdown]
# ## The data
#
# `thompson-bi-grace-1999-printed-tables.csv` holds Table 1 (p. 2179: data and the GBT, G2PB and ADPFR columns, in
# per cent), Table 2 (p. 2181) and the constants printed in the text, as strings read from the page images. The data
# column is Sun's (1991), as [TBG] print it (the Table 1 caption cites Sun and Grace, 1992); neither was consulted.
# `thompson-bi-grace-1999-figure-reads.csv` holds a few points digitised from Figs 2 to 5, for scoring
# readings of unprinted quantities (the voidage, the sigmoid, the gas split); no fit uses them, and none of the verdicts
# C1 to C6 rests on them at its central reading. `check_values.csv` holds
# independent check values (next section). Each file has a provenance sidecar. No other page's data are loaded.

# %%
print(cite_data(load_meta("thompson-bi-grace-1999-printed-tables.csv", page=PAGE)))
print(cite_data(load_meta("thompson-bi-grace-1999-figure-reads.csv", page=PAGE)))
T1 = PR["T1"]
print(pd.DataFrame([dict(k_r=kr, U=U, **{q: T1[kr][q][i] for q in ("data", "GBT", "G2PB", "ADPFR")})
                    for kr in PR["KR"] for i, U in enumerate(PR["US"])]).to_string(index=False))
FR = load_data("thompson-bi-grace-1999-figure-reads.csv", page=PAGE)
PR["fig4"] = {float(u): float(v) for u, v in FR[FR.quantity == "% of gas flow in H (300 ppi)"][["U_m_per_s", "value"]].values}

# %% [markdown]
# ## PyMRM implementation
#
# The first-order model conversions have exact solutions. The ADPFR is the Danckwerts closed form,
# written without overflow: $X = 1 - 4a\,e^{Pe(1-a)/2}/((1+a)^2 - (1-a)^2e^{-aPe})$, $a = \sqrt{1 + 4Da/Pe}$,
# $Da = k_r\phi H/U$. The two-phase model is a linear system $y' = Ay$ for $y = (C_L, C_L', C_H, C_H')$, solved by
# its four eigenmodes, each normalised at the end where it decays, so nothing overflows when $|\lambda|H$ reaches
# about 3e4 (the L-phase outlet layer at $P_T = 0$, width $D_m/u_L \approx$ 4e-5 m).
#
# pymrm solves the same model on a uniform grid of cells on $[0, H]$, state `C` of shape `(n, 2)` (height first,
# then L and H). Per phase, `construct_convflux_upwind` with the phase velocity (either sign: with eqs 27 and 34 as
# printed the G2PB H-phase gas flows down; the paper's Fig. 4 draws it upward for the GBT at every $U$), `construct_grad` and `construct_div` (`nu=0`, constant cross-section) give the face flux
# $u_jC - D_{z,j}C'$; exchange and reaction are a per-cell 2 x 2 block. The inlet bc is
# `{"a": D, "b": u, "d": u C_IN}` at $z = 0$ (outward normal $-z$: $u C - D C' = u C_{IN}$, eq 4), so the face
# carries the total flux $u_jC_{IN}$ for either sign of $u_j$; the outlet bc is `{"a": 1, "b": 0, "d": 0}`
# ($C' = 0$, eq 5), and the outlet values come from `compute_boundary_values` under the same bc. First order is one
# sparse LU solve; second order is `pymrm.newton` with the exact Jacobian, started from the first-order solution.
# The grid (CHOSEN) is uniform; upwind does not resolve the L-phase outlet layer and need not: the upwind diffusion
# $u_Lh/2$ is part of the first-order error that the ladder measures and Richardson removes, and the cell after the
# check table prints how far a hundredfold change of $D_{z,L}$ moves the exact $X$. A third route, scipy `solve_bvp` on
# a mesh refined into the outlet layer, checks the first-order eigenmode solution, which is also the reference for the pymrm ladder. All three routes take their coefficients from `phases()`; the
# check table (no page code) covers those, so the routes are independent in the solve only.
#
# Before any result, the page's functions reproduce every row of an independent check table: values computed by a
# separate script (numpy and scipy, no pymrm, no page code) from the same equations. The joint fit fixes
# $\varepsilon_{mf}^*$ only to about 1e-9 (its objective changes by 1e-12 over that range), so the check rows
# evaluated at the fit point with a tolerance finer than that (the gas split $q_H$, the phase densities, the
# prediction-averaging maximum) are evaluated at the check table's fit point; the page's own fit point is checked
# against the table's to 1e-5.

# %%
_t = time.time()
F0 = S.fit(PR)
STUDIES = {"r1": S.r1, "ident": S.ident, "r2": S.r2, "r3": S.r3,
           "split": S.split_study, "dbs": S.db_study, "r4": lambda PR_, c_, F_: S.r4(PR_, c_, F_), "r5": lambda PR_, c_, F_: S.r5(PR_, c_, F_),
           "r6": lambda PR_, c_, F_: S.r6(PR_, c_, F_), "rd": lambda PR_, c_, F_: S.rd(PR_, c_, F_),
           "fv": lambda PR_, c_, F_: S.fv_study(PR_, c_, F_)}
NEEDS_FIT = {"r4", "r5", "r6", "rd", "fv"}
RES = {}
for sn, f in STUDIES.items():
    _t1 = time.time()
    RES[sn] = (S.fv_study(PR, C0, F0, figure=True) if sn == "fv" else f(PR, C0, F0) if sn in NEEDS_FIT
               else f(PR, C0))
    TIMES[sn] = time.time() - _t1
FVF = RES["fv"]
_cvref = load_data("check_values.csv", page=PAGE).set_index("name")["value"]
_t1 = time.time()
CV = S.check_rows(PR, dict(_fit=F0, **RES), (_cvref["F_m_star"], _cvref["F_eps_star"]))
with contextlib.redirect_stdout(io.StringIO()):     # its summary line prints a round-off digit
    _dev = assert_check_values(CV, page=PAGE)
TIMES["check values"] = time.time() - _t1
print(f"{len(_dev)} check values met, each within its own rtol "
      f"(here worst relative deviation {max(abs(v) for v in _dev.values()):.1e})")
BASE = {}
for d_ in RES.values():
    BASE.update({k_: v for k_, v in d_.items() if not k_.startswith("_")})
if (abs(BASE["tc_X_ADPFR"] / _cvref["TC_ADPFR_X_closed"] - 1.0) > 1e-9
        or abs(BASE["tc_X_G2PB"] / _cvref["TC_G2PB_X"] - 1.0) > 1e-9):
    raise RuntimeError("stop rule: the test condition is not reproduced")
if BASE["c1_margin_bed"] < 0.25 or BASE["c1_count_max_bed"] > 6:
    raise RuntimeError("stop rule: C1's margin or count left its planning range; re-read Tables 1 and 2")

# %%
_ph = M.phases(_p, 2.41, 0.5, S.EPS_TEST, 0.0)           # G2PB at the test condition, eigen route
_x0 = float(M.two_phase_exact(_ph)["X"])
_dzl = {f_: float(M.two_phase_exact(dict(_ph, DL=_ph["DL"] * f_))["X"]) - _x0 for f_ in (0.01, 100.0)}
say("Sensitivity of the exact $X$ (G2PB, test condition) to $D_{z,L}$: <<dn:+.2e>> for $D_{z,L}/100$ and <<up:+.2e>> "
    "for $100 D_{z,L}$.", dn=_dzl[0.01], up=_dzl[100.0])

# %% [markdown]
# ## Results
#
# ### R1: the closures and the transition velocity (C4)

# %%
r1 = RES["r1"]
say("At Table 2's values, $Ar$ = <<ar:.4f>>, $U_{mf}$ = <<umf:.4f>> mm/s and eq 31 gives $U_c$ = <<uc:.4f>> m/s; over "
    "the 32 rounding corners of $d_p$, $\\mu_G$, $\\rho_G$, $\\rho_S$ and $g$ it spans [<<lo:.4f>>, <<hi:.4f>>] m/s. "
    "**The mean transition velocity in Fig. 2 (0.485 m/s) and the value assumed in the text (0.49 m/s) both exceed "
    "eq 31's result at the printed constants. The Fig. 2 mean lies <<mg:.4f>> m/s above the largest corner (C4).** [TBG] do not say where 0.485 comes from. "
    "The gamma $P_T$ with mean 0.485 m/s and standard deviation 0.2 m/s has shape <<k:.4f>> and scale <<th:.5f>> m/s; "
    "$P_T$(0.485) = <<pm:.4f>>, and at the test condition $P_T$(0.50) = <<pt:.4f>>.",
    ar=r1["Ar"], umf=r1["Umf_mm_s"], uc=r1["Uc_eq31"], lo=r1["Uc_corner_min"], hi=r1["Uc_corner_max"],
    mg=r1["c4_margin"], k=r1["gamma_k"], th=r1["gamma_theta"], pm=r1["PT_at_mean"], pt=r1["PT_test"])
_U = np.linspace(0.0, 1.2, 241)
_mu, _sd = PR["uc_mean"], PR["sigma"]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(_U, M.pt_gamma(_U, _mu, _sd), "k-", label="gamma, mean 0.485 (CHOSEN)")
ax.plot(_U, M.pt_gamma(_U, PR["uc_text"], _sd), "C0--", label="gamma, mean 0.49")
ax.plot(_U, M.pt_gamma(_U, r1["Uc_eq31"], _sd), "C2-.", label="gamma, mean at eq 31's U_c")
ax.plot(_U, M.pt_logistic(_U, _mu, _sd), "C1:", lw=2, label="logistic, mean 0.485")
_f2 = FR[FR.figure == "Fig2"]
ax.plot(_f2.U_m_per_s.head(4), _f2.value.head(4), "rs", mfc="none", label="Fig. 2, digitised (scores only)")
ax.axvspan(r1["Uc_corner_min"], r1["Uc_corner_max"], color="C2", alpha=0.2, label="eq 31, rounding corners")
ax.axvline(_mu, color="k", lw=0.8)
ax.set_xlabel("U [m/s]")
ax.set_ylabel("$P_T(U)$")
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# ### R2: the ADPFR column against its exact solution (C1, the headline)
#
# Under reading A, the ADPFR prediction is a closed form of printed quantities plus $\varepsilon_{mf}$, which enters
# only through $H^{0.2854}$ in eq 37 (the conversion rises with $\varepsilon_{mf}$, so the window's minimum is at 0.40, a
# scanned point). C1 takes the printed ADPFR column as exact and
# its half unit as the 0.5-point threshold: the mean of $100X$ minus the printed entry over the 11 entries below 100, minimised over
# the rounding corners of the printed inputs ($f_{Pe}$, $D_m$, $d_p$, $\mu_G$, $\rho_G$, $\rho_S$, $D_t$, $M_{s0}$,
# $d_b$, $f_c$, $g$, each of the two $k_r$ and $U$; one corner for all rows) and 21 values of $\varepsilon_{mf}$ in
# [0.40, 0.60]. The scan checks that each row's $X$, which depends on its own $U$ only, decreases with $U$ at every
# scanned corner, and uses one common sign of $U$ for all six values.

# %%
r2 = RES["r2"]
say("**With $f_{Pe}$ = 0.247 as the printed central value, the smallest mean excess of the exact ADPFR solution over the "
    "eleven printed entries below 100 is at least <<c1:.3f>> point across the <<nc:d>> rounding corners and any "
    "$\\varepsilon_{mf}$ in [0.40, 0.60] (C1, threshold 0.5 point, margin <<mg:.3f>>), with $H$ in eq 37 the paper's "
    "(pp. 2179, 2184).** $X$ rises with $\\varepsilon_{mf}$, so the window's minimum is at 0.40, a scanned point. At most "
    "<<n:d>> of 12 entries lie within their half unit in the scan, and the smallest single excess among the eleven "
    "entries printed below 100 is <<rw:.3f>> point. $X$ decreases with $U$ at every scanned corner (largest $dX/dU$ "
    "<<dx:.2f>> points per m/s). At the printed values the mean excess is <<a4:.3f>> point at $\\varepsilon_{mf}$ = 0.40 and <<a6:.3f>> at "
    "0.60, with <<n4:d>> and <<n6:d>> of 12 entries within their half unit.",
    c1=np.floor(1000 * r2["c1_min_mean_bed"]) / 1000, mg=r2["c1_margin_bed"], n=r2["c1_count_max_bed"], rw=r2["c1_rowwise_min_bed"],
    nc=r2["c1_n_corners"], dx=r2["c1_dxdu_max"],
    a4=r2["a_mean_excess_eps0.40"], a6=r2["a_mean_excess_eps0.60"], n4=r2["a_count_m1_eps0.40"],
    n6=r2["a_count_m1_eps0.60"])
_alt = []
for h, lab in (("bed", "expanded bed height H (the paper's)"), ("Ht", "column height H_t = 2 m"),
               ("Hmf", "bed height at minimum fluidization")):
    _alt.append(dict(H_in_eq37=lab, min_mean_excess=r2[f"c1_min_mean_{h}"], margin=r2[f"c1_margin_{h}"],
                     C1=("holds" if r2[f"c1_margin_{h}"] > 0 else "fails"), max_count=r2[f"c1_count_max_{h}"]))
print(pd.DataFrame(_alt).to_string(index=False))
say("**Heights other than the paper's in eq 37.** With the column height $H_t$ the smallest mean excess is "
    "<<ht:.3f>> point (C1 holds); with the bed height at minimum fluidization it is <<hm:.3f>> point: C1 then fails, "
    "and holds only for $\\varepsilon_{mf}$ above <<fe:.4f>>. Neither is a reading of the paper, which defines $H$ as "
    "\"the expanded bed height\" (p. 2179) and names the reactor height $H_t$ (p. 2184).",
    ht=r2["c1_min_mean_Ht"], hm=r2["c1_min_mean_Hmf"], fe=r2["c1_flip_eps_Hmf"])
_w = [(e, r2[f"w_lo_eps{e:.2f}"], r2[f"w_hi_eps{e:.2f}"]) for e in (0.40, 0.50, 0.60)]
for e, lo, hi in _w:
    print(f"eps_mf {e:.2f}: all 12 entries within their half unit for m in [{lo:.5f}, {hi:.5f}]")
say("With the printed inputs taken as exact, all twelve entries are reproduced by a Péclet multiplier $m$ in "
    "[<<lo:.4f>>, <<hi:.4f>>] (each $m$ at its own $\\varepsilon_{mf}$ in [0.40, 0.60]); $m$ = 1 lies <<d:.3f>> above the "
    "window. Over the rounding corners of C1, with $U$ shifted by one common amount (0, 1/4, 1/2 or all of its half unit) for the "
    "six velocities, the range of $m$ widens "
    "to <<bl:.2f>> to <<bh:.2f>>; $m$ = 1 stays outside. An observation, no cause: "
    "$10^{-0.2317}$ = <<sc:.4f>>, the factor a Schmidt number ten times $\\mu_G/(\\rho_GD_m)$ would give, lies "
    "inside the window (<<inw:.4f>> from its nearer edge). With the inputs exact it reproduces all twelve entries for "
    "$\\varepsilon_{mf}$ from <<el:.4f>> to <<eh:.4f>>; it also does so at $\\varepsilon_{mf}$ = 0.48 and at 0.513 when "
    "$M_{s0}$ is lower and $f_c$ and $D_t$ are higher by <<t1:.2f>> to <<u1:.2f>> (at 0.48) and <<t2:.2f>> to <<u2:.2f>> "
    "(at 0.513) of their half units. This does not show "
    "that it is the cause.",
    bl=r2["w_box_lo"], bh=r2["w_box_hi"], t1=r2["sc10_frac_eps048"], t2=r2["sc10_frac_eps0513"], u1=r2["sc10_frac_hi_eps048"], u2=r2["sc10_frac_hi_eps0513"],
    lo=r2["w_union_lo"], hi=r2["w_union_hi"], d=1.0 - r2["w_union_hi"], sc=r2["m_sc10"], inw=r2["m_sc10_in_window"],
    el=r2["sc10_eps_lo"], eh=r2["sc10_eps_hi"])

# %%
F = RES["r4"]
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
_Uf = np.linspace(0.06, 1.2, 80)
for kr, c in zip(PR["KR"], ("C0", "C3")):
    ax = axs[0]
    ax.plot(_Uf, [100 * S.xad(_p, kr, u, 0.50) for u in _Uf], c + "--", lw=1, label=f"k_r {kr}: m = 1, eps_mf 0.50")
    ax.plot(_Uf, [100 * S.xad(_p, kr, u, F["eps_star"], F["m_star"]) for u in _Uf], c + "-",
            label=f"k_r {kr}: m*, eps_mf*")
    ax.errorbar(PR["US"], T1[kr]["ADPFR"], yerr=0.5, fmt="ks", ms=3, capsize=3)
axs[0].set_xlabel("U [m/s]")
axs[0].set_ylabel("ADPFR conversion [%]")
axs[0].legend(fontsize=7)
axs[0].set_title("printed ADPFR column (squares, half unit) and closed form")
for j, (e, lo, hi) in enumerate(_w):
    axs[1].plot([lo, hi], [j, j], "C0-", lw=6)
axs[1].plot([r2["w_union_lo"], r2["w_union_hi"]], [3, 3], "k-", lw=6)
axs[1].axvline(r2["m_sc10"], color="C1", ls="--", label="10^-0.2317")
axs[1].axvline(F["m_star"], color="C3", ls=":", label="m* (joint fit)")
axs[1].set_yticks(range(4), [f"eps_mf {e:.2f}" for e, *_ in _w] + ["union"])
axs[1].set_xlabel("Péclet multiplier m")
axs[1].legend(fontsize=8)
axs[1].set_title("m reproducing all 12 entries, printed inputs exact")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### R3: the paper's f_Pe step repeated on its printed data (C3)
#
# [TBG] estimated $f_{Pe}$ with the ADPFR model from the data at $U$ = 0.95 and 1.15 m/s (p. 2181). The page repeats
# that step on Table 1's four data points (both $k_r$) by unweighted least squares on conversion (CHOSEN; the
# objective is not printed), over the 16 rounding corners of the data and $\varepsilon_{mf}$ = 0.40 and 0.60.

# %%
r3 = RES["r3"]
say("**The least-squares $f_{Pe}$ is <<f5:.4f>> at $\\varepsilon_{mf}$ = 0.50 and lies in [<<lo:.4f>>, <<hi:.4f>>] "
    "over the data corners and $\\varepsilon_{mf}$; the printed 0.247 lies <<mg:.4f>> above the upper edge (C3).** "
    "The claim rests on the unweighted reading. The single-point fits span [<<s0:.4f>>, <<s1:.4f>>] over the tested "
    "points, rounding corners and voidages, an interval containing 0.247. The interval of the least-squares fit varies "
    "the data and $\\varepsilon_{mf}$ only; with $M_{s0}$, $f_c$ and $D_t$ on their rounding corners as well, its upper "
    "edge is <<hi2:.2f>>, still below 0.247.", hi2=r3["f_ls_hi_inputs"],
    f5=r3["f_ls_eps0.50"], lo=r3["f_ls_lo"], hi=r3["f_ls_hi"], mg=r3["c3_margin"], s0=r3["f_single_lo"],
    s1=r3["f_single_hi"])

# %% [markdown]
# ### R4: the two-phase model, the joint fit and the held-out GBT column (C2)
#
# The joint fit (reading E1) chooses $(m, \varepsilon_{mf})$ to reproduce the ADPFR and G2PB columns; the GBT column
# is held out and then scored under the CHOSEN $P_T$ and its readings.

# %%
F = RES["r4"]
say("The joint fit gives $m^*$ = <<m:.4f>> and $\\varepsilon_{mf}^*$ = <<e:.4f>> (rms <<r:.3f>> point over 23 "
    "entries); $m^*/10^{-0.2317}$ = <<ms:.3f>>. At $m$ = 1 the best $\\varepsilon_{mf}$ is <<e1:.4f>> with rms <<r1:.3f>> "
    "point. **Held out, the GBT column is reproduced with rms <<g:.3f>> point (<<gn:d>> of 12 entries within their "
    "half unit) at $(m^*, \\varepsilon_{mf}^*)$ under the CHOSEN gamma $P_T$, against <<g1:.3f>> point (<<g1n:d>> of 12) "
    "with the printed Péclet number and $\\varepsilon_{mf}$ refitted (C2: thresholds 0.5 and 1.0 point; margins "
    "<<mg0:.3f>> and <<mg1:.3f>>).** C2 rests on the CHOSEN fit rule and $P_T$ reading, and on eq 34 with the fitted "
    "voidage. The test is mild, because the GBT lies between the two fitted columns: blending the printed ADPFR and G2PB "
    "integers with the same $P_T$ gives rms <<br:.2f>> point (<<bn:d>> of 12) without any model (logistic $P_T$: <<bl:.2f>>, "
    "<<bm:d>> of 12). Against Sun's data as printed, for the six runs at $U \\ge$ 0.75 m/s, the GBT conversions lie on "
    "average <<b1:.2f>> points too high with the printed Péclet number and <<b2:.2f>> point with $m^*$.",
    br=RES["r6"]["blend_gamma485_rms"], bn=RES["r6"]["blend_gamma485_count"], bl=RES["r6"]["blend_logistic485_rms"],
    bm=RES["r6"]["blend_logistic485_count"], b1=F["bias_m1_highU"], b2=F["bias_mstar_highU"],
    m=F["m_star"], e=F["eps_star"], r=F["rms_fit"], ms=F["m_star_over_sc10"], e1=F["eps_m1"], r1=F["rms_m1"],
    g=F["GBT_mstar_gamma485_rms"], gn=F["GBT_mstar_gamma485_count"], g1=F["GBT_m1_gamma485_rms"],
    g1n=F["GBT_m1_gamma485_count"], mg0=F["c2_held_margin"], mg1=F["c2_printed_margin"])
_rows = []
for lab, desc in (("mstar", "(m*, eps_mf*), E1"), ("m1", "(1, eps_mf refitted)"), ("eps048", "(m refitted, 0.48), E2")):
    for name in ("gamma485", "gamma49", "gammaUc31", "logistic485"):
        _rows.append(dict(setting=desc, P_T=name, GBT_rms=F[f"GBT_{lab}_{name}_rms"],
                          within=f"{F[f'GBT_{lab}_{name}_count']} of 12"))
print(pd.DataFrame(_rows).to_string(index=False))
for col in ("ADPFR", "G2PB"):
    print(f"{col}: " + "; ".join(f"{lab} rms {F[f'{col}_{lab}_rms']:.3f}, {F[f'{col}_{lab}_count']} of 12"
                                  for lab in ("mstar", "m1", "eps048")))
say("Under reading E2 ($\\varepsilon_{mf}$ = 0.48, the voidage that Figs. 3 and 5 draw, with eq 34, $m$ refitted to <<m48:.4f>>, rms <<r48:.3f>> "
    "point over the 23 fitted entries) the held-out GBT rms is <<g48:.3f>> point: **a miss of the 0.5 bound under that "
    "reading**, recorded, not re-windowed. With eq 34 and the inputs as printed, the columns and the drawn voidage do not "
    "go together. The fitted voidage follows the bubble size: with $d_b$ = <<db:.4f>> m, inside the half unit of Table 2's "
    "0.08 m but not of the 80 mm in the text (p. 2179), the joint fit gives <<ef:.3f>>, and eq 34 at 0.48 (with $m$ "
    "refitted to <<md:.3f>>) puts <<ng:d>> of the 12 entries of the G2PB and <<nb:d>> of the GBT column within their half "
    "unit. The misfit with Fig. 4 stays: the gas flow in the H phase is <<d4:.1f>> points from the drawn curve at "
    "0.10 to 0.70 m/s (section on the gas split).", m48=F["m_eps048"], r48=F["rms_eps048"], g48=F["GBT_eps048_gamma485_rms"],
    db=RES["dbs"]["db_used"], ef=RES["dbs"]["db_eps_free"], md=RES["dbs"]["db_m048"], ng=RES["dbs"]["db_G2PB_count"],
    nb=RES["dbs"]["db_GBT_count"], d4=RES["dbs"]["db_fig4_dev"])

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
_ptf = S.pt_readings(PR, C0)["gamma485"]
for kr, c in zip(PR["KR"], ("C0", "C3")):
    ax = axs[0]
    ax.plot(_Uf, [100 * S.x2(_p, kr, u, F["eps_star"], 0.0, F["m_star"]) for u in _Uf], c + "-.", lw=1)
    ax.plot(_Uf, [100 * S.x2(_p, kr, u, F["eps_star"], float(_ptf(u)), F["m_star"]) for u in _Uf], c + "-",
            label=f"k_r {kr}: GBT (solid), G2PB (dash-dot), ADPFR (dashed)")
    ax.plot(_Uf, [100 * S.xad(_p, kr, u, F["eps_star"], F["m_star"]) for u in _Uf], c + "--", lw=1)
    ax.plot(PR["US"], T1[kr]["data"], "ko", ms=4)
    ax.plot(PR["US"], T1[kr]["GBT"], "k+", ms=7)
axs[0].set_xlabel("U [m/s]")
axs[0].set_ylabel("conversion [%]")
axs[0].set_title("at (m*, eps_mf*); data (circles), printed GBT (+)")
axs[0].legend(fontsize=7)
for lab, c in (("G2PB", "C0"), ("GBT", "C3")):
    xc, C, prof = FVF[f"_profile_{lab}"]
    cl, ch = prof(xc)
    axs[1].plot(xc, C[:, 0], c + "-", lw=2, alpha=0.5, label=f"{lab} C_L, pymrm n = 1000")
    axs[1].plot(xc, C[:, 1], c + "--", lw=2, alpha=0.5, label=f"{lab} C_H, pymrm")
    axs[1].plot(xc[::50], cl[::50], c + "o", ms=3, label=f"{lab}, eigenmodes")
    axs[1].plot(xc[::50], ch[::50], c + "s", ms=3)
axs[1].set_xlabel("z [m]")
axs[1].set_ylabel("C / C_IN")
axs[1].set_title("profiles at the test condition")
axs[1].legend(fontsize=7)
plt.tight_layout()
plt.show()
r5 = RES["r5"]
say("Reported (a property of eqs 27, 30, 32 and 34 with $\\phi_{L0} > 0$, not a physical claim, and not what Fig. 4 "
    "draws for the GBT): for the fitted voidage "
    "they give a G2PB dense-phase gas-flow reversal at <<u0:.5f>> m/s. Formal extrapolation of the signed flow ratio "
    "gives $q_H \\to 1 - \\kappa$ = <<ql:.4f>> as $U \\to \\infty$. $q_H$ at $U$ = 0.10, 0.30, 1.15 m/s: G2PB <<a:.4f>>, <<b:.4f>>, <<c:.4f>>; "
    "GBT <<d:.4f>>, <<e:.4f>>, <<f:.4f>>. At the test condition the G2PB H-phase velocity is <<uh:.4f>> m/s.",
    u0=r5["qH_zero_U"], ql=r5["qH_limit"], a=r5["qH_G2PB_U0.10"], b=r5["qH_G2PB_U0.30"], c=r5["qH_G2PB_U1.15"],
    d=r5["qH_GBT_U0.10"], e=r5["qH_GBT_U0.30"], f=r5["qH_GBT_U1.15"], uh=RES["ident"]["tc_uH_G2PB"])

# %% [markdown]
# ### The gas split: a reading that fits the drawn voidage and Fig. 4
#
# With eq 34 as the bubbling limit of $u_L$ in eq 27 and the inputs as printed, Table 1 asks for a voidage of 0.51 while Figs. 3 and 5 draw 0.48,
# and at $U$ = 0.10 and 0.30 m/s the gas flow in the H phase is smaller than Fig. 4 draws. The second reading puts the
# dense phase at $U_{mf}$ in that limit, $u_L = (U - \psi_HU_{mf})/\psi_L$ in place of eq 34. The paper does not print
# it: it assigns the bubble rise velocity instead (p. 2179), and its words that "excess gas in the bubbling bed mostly
# passes through the bed as bubbles" (p. 2181) fit both. Both readings get the same freedom here: (a) $\varepsilon_{mf}$ = 0.48 with $m$ taken from the ADPFR column alone
# (the middle of the window that reproduces its twelve entries; the ADPFR does not depend on the split), so that nothing
# is fitted to the G2PB or GBT column; (b) the joint fit of $m$ with $\varepsilon_{mf}$ kept at 0.48; (c) the free joint
# fit of $m$ and $\varepsilon_{mf}$.

# %%
sp = RES["split"]
_nm = {"eq34": "eq 34", "Umf": "dense phase at U_mf"}
_rows = []
for s_ in S.SPLITS:
    for st, desc, m_, e_ in (("048", "(a) m from the ADPFR", sp["sp_m048"], S.EPS_FIG),
                             ("free", "(c) free joint fit", sp[f"sp_{s_}_m_free"], sp[f"sp_{s_}_eps_free"])):
        _rows.append(dict(bubbling_limit=_nm[s_], setting=desc, m=f"{m_:.3f}", eps_mf=f"{e_:.3f}",
                          **{lab: f"{sp[f'sp_{s_}_{st}_{c_}_rms']:.3f}, {sp[f'sp_{s_}_{st}_{c_}_count']}"
                             for lab, c_ in (("G2PB", "G2PB"), ("GBT_gamma", "GBTg"), ("GBT_logistic", "GBTl"))}))
print("rms [points] and entries of 12 within the half unit")
print(pd.DataFrame(_rows).to_string(index=False))
print("(b) joint fit of m at eps_mf 0.48: " + "; ".join(
    f"{_nm[s_]}: m {sp[f'sp_{s_}_m_joint048']:.3f}, rms {sp[f'sp_{s_}_rms_joint048']:.3f} over 23 entries" for s_ in S.SPLITS))
print(pd.DataFrame([{"U [m/s]": u, "Fig. 4": v, **{_nm[s_]: round(sp[f"sp_{s_}_qH_U{u:.3f}"], 1) for s_ in S.SPLITS}}
                    for u, v in PR["fig4"].items()]).to_string(index=False)
      + "\n(gas flow in the H phase, % of the total; eps_mf 0.48, logistic P_T)")
say("**With the dense phase at $U_{mf}$ in the bubbling limit, $\\varepsilon_{mf}$ = 0.48 and $m$ = <<m:.3f>>, "
    "<<na:d>>, <<ng:d>> and <<nb:d>> of the 12 entries of the ADPFR, G2PB and GBT columns lie within their half unit "
    "(rms <<ra:.3f>>, <<rg:.3f>> and <<rb:.3f>> point; GBT with the logistic $P_T$: <<nl:d>>, <<rl:.3f>>).** Eq 34 "
    "with the same two numbers gives <<n34:d>> and <<b34:d>> for the G2PB and the GBT (rms <<r34:.3f>> and <<s34:.3f>>). "
    "Left free, the joint fit returns $\\varepsilon_{mf}$ = <<ef:.3f>> with the second reading (rms <<rf:.3f>> over 23 entries) "
    "and <<e34:.3f>> with eq 34 (<<rf34:.3f>>): Table 1 alone does not choose between them, and the drawn voidage does so only for $d_b$ = 80 mm; "
    "Fig. 4 is where they differ. The gas flow in the H phase stays within "
    "<<du:.1f>> points of Fig. 4 at $U$ = 0.10, 0.30, 0.50 and 0.70 m/s (logistic $P_T$), against <<d34:.1f>> with eq 34. At the start of the "
    "drawn curve, 0.005 m/s, it is the other way round: Fig. 4 has about 64 %, eq 34 gives <<q34:.0f>> % and the second reading "
    "<<qu:.0f>> %. What the paper's program did is not known.",
    m=sp["sp_m048"], na=sp["sp_ADPFR_count"], ng=sp["sp_Umf_048_G2PB_count"], nb=sp["sp_Umf_048_GBTg_count"],
    ra=sp["sp_ADPFR_rms"], rg=sp["sp_Umf_048_G2PB_rms"], rb=sp["sp_Umf_048_GBTg_rms"], nl=sp["sp_Umf_048_GBTl_count"],
    rl=sp["sp_Umf_048_GBTl_rms"], n34=sp["sp_eq34_048_G2PB_count"], b34=sp["sp_eq34_048_GBTg_count"],
    r34=sp["sp_eq34_048_G2PB_rms"], s34=sp["sp_eq34_048_GBTg_rms"], ef=sp["sp_Umf_eps_free"], rf=sp["sp_Umf_rms_free"],
    e34=sp["sp_eq34_eps_free"], rf34=sp["sp_eq34_rms_free"], du=sp["sp_Umf_fig4_dev"], d34=sp["sp_eq34_fig4_dev"],
    q34=sp["sp_eq34_qH_U0.005"], qu=sp["sp_Umf_qH_U0.005"])
fig, ax = plt.subplots(figsize=(7, 4))
_Uq = np.concatenate([np.linspace(0.005, 0.05, 40), np.linspace(0.055, 1.2, 100)])
for s_, c in (("eq34", "C0--"), ("Umf", "C3-")):
    ax.plot(_Uq, [100 * M.phases(_p, 2.41, u, S.EPS_FIG, float(M.pt_logistic(u, _mu, _sd)), split=s_)["qH"] for u in _Uq], c,
            label=f"bubbling limit of u_L: {_nm[s_]}")
ax.plot(list(PR["fig4"]), list(PR["fig4"].values()), "ks", mfc="none", label="Fig. 4, digitised")
ax.set_xlabel("U [m/s]")
ax.set_ylabel("gas flow in the H phase [%]")
ax.set_title("GBT gas split at eps_mf 0.48, logistic P_T")
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# ### R5: what parameter averaging does near the transition (C5)
#
# [TBG] write: "Also, because of the typically nonlinear reaction kinetics term R_i(C), the GBT composition
# predictions for all species may not lie between those of the two separate regime models." (p. 2179). The page
# measures how far the first-order GBT leaves the band $[\min, \max](X_{G2PB}, X_{ADPFR})$, by a bounded
# maximisation refined from a scan of $U \in$ [0.05, 1.2] m/s.

# %%
_rows = [dict(k_r=kr, reading=lab, max_excursion_pts=r5[f"band_{kr}_{lab}"], at_U=r5[f"band_U_{kr}_{lab}"])
         for kr in PR["KR"] for lab in ("mstar_gamma485", "mstar_logistic485", "m1_gamma485", "eps048_gamma485")]
print(pd.DataFrame(_rows).to_string(index=False))
say("**With first-order kinetics the GBT already leaves the band of its end models: by <<b1:.4f>> point at $U$ = "
    "<<u1:.3f>> m/s ($k_r$ = 2.41) and <<b2:.4f>> point at <<u2:.3f>> m/s ($k_r$ = 8.95) at $(m^*, \\varepsilon_{mf}^*)$ "
    "(C5: threshold 0.01 point, margin <<mg:.4f>>; under every reading above, margin <<mga:.4f>>).** This is a property "
    "of averaging parameters; a convex combination of the end models' predictions cannot leave the band (break row). "
    "The excursion is a tenth of a point, below the printed resolution of Table 1. Parameter averaging minus "
    "prediction averaging peaks at <<p1:.3f>> point ($U$ = <<pu1:.3f>>) and <<p2:.3f>> point ($U$ = <<pu2:.3f>>). Over "
    "the Table 1 rows, the four $P_T$ readings move the GBT by at most <<sp:.3f>> point.",
    b1=r5["band_2.41_mstar_gamma485"], u1=r5["band_U_2.41_mstar_gamma485"], b2=r5["band_8.95_mstar_gamma485"],
    u2=r5["band_U_8.95_mstar_gamma485"], mg=r5["c5_margin"], mga=r5["c5_margin_all_readings"], p1=r5["pmp_2.41"],
    pu1=r5["pmp_U_2.41"], p2=r5["pmp_8.95"], pu2=r5["pmp_U_8.95"], sp=r5["pt_spread_table1"])
fig, ax = plt.subplots(figsize=(7, 4))
_Ub = np.linspace(0.05, 1.2, 70)
for kr, c in zip(PR["KR"], ("C0", "C3")):
    xg = np.array([S.x2(_p, kr, u, F["eps_star"], float(_ptf(u)), F["m_star"]) for u in _Ub])
    xb = np.array([S.x2(_p, kr, u, F["eps_star"], 0.0, F["m_star"]) for u in _Ub])
    xa = np.array([S.xad(_p, kr, u, F["eps_star"], F["m_star"]) for u in _Ub])
    pt = np.array([float(_ptf(u)) for u in _Ub])
    ax.plot(_Ub, 100 * (xg - np.maximum(xb, xa)), c + "-", label=f"k_r {kr}: GBT - max(G2PB, ADPFR)")
    ax.plot(_Ub, 100 * (xg - (pt * xa + (1 - pt) * xb)), c + "--", label=f"k_r {kr}: parameter - prediction averaging")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("U [m/s]")
ax.set_ylabel("difference [points]")
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# ### R6: Table 1's data on the runs used in no fit (C6)
#
# Eight of the twelve data points were fitting points for $f_{kq}$, $\phi_{L0}$ and $f_{Pe}$ (p. 2181); the runs at
# $U$ = 0.50 and 0.75 m/s were used in no fit. C6 compares the printed GBT and G2PB columns with the printed data on
# those four runs, by the paired difference of absolute errors and its rounding-corner interval (every printed
# entry at its half unit).

# %%
r6 = RES["r6"]
print(pd.DataFrame([dict(column=c, MAE_4_runs=r6[f"mae_{c}_oos"], MAE_all_12=r6[f"mae_{c}_all"],
                         MAE_recomputed_4_runs=r6[f"mae_recomputed_{c}_oos"]) for c in ("GBT", "G2PB", "ADPFR")])
      .to_string(index=False))
say("**On the four runs used in no fit, Table 1 does not rank the GBT above the G2PB:** the paired mean of "
    "$|e_{GBT}| - |e_{G2PB}|$ is <<m:.3f>> point with standard error <<se:.3f>> ($|t|$ = <<t:.3f>>, threshold 2, margin "
    "<<mt:.3f>>), and over the rounding corners the difference of mean absolute errors spans [<<lo:.2f>>, <<hi:.2f>>] "
    "point, which contains 0 (C6, margin <<mc:.2f>>). Over all 12 runs: <<ma:.3f>> point, standard error <<sea:.3f>>, $t$ "
    "= <<ta:.3f>>, corner interval [<<loa:.3f>>, <<hia:.3f>>]; leaving one run out moves the mean difference within "
    "[<<l0:.3f>>, <<l1:.3f>>].",
    m=r6["paired_mean_oos"], se=r6["paired_se_oos"], t=abs(r6["paired_t_oos"]), mt=r6["c6_t_margin"],
    lo=r6["dmae_lo_oos"], hi=r6["dmae_hi_oos"], mc=r6["c6_corner_contains_0"], ma=r6["paired_mean_all"],
    sea=r6["paired_se_all"], ta=r6["paired_t_all"], loa=r6["dmae_lo_all"], hia=r6["dmae_hi_all"], l0=r6["loo_min"],
    l1=r6["loo_max"])

# %% [markdown]
# ### Readings scored against Table 1 and the figures (reported)

# %%
rd = RES["rd"]
print(pd.DataFrame([
    dict(reading="reaction A (CHOSEN), m = 1", ADPFR=f"rms {F['ADPFR_m1_rms']:.2f}, {F['ADPFR_m1_count']} of 12",
         G2PB=f"rms {F['G2PB_m1_rms']:.2f}, {F['G2PB_m1_count']} of 12"),
    dict(reading="reaction B (k_r rho_S phi), m = 1",
         ADPFR=f"rms {rd['rateB_ADPFR_rms']:.1f}", G2PB=f"rms {rd['rateB_G2PB_rms']:.1f}"),
    dict(reading="reaction D (k_r eps), m = 1",
         ADPFR=f"rms {rd['rateD_ADPFR_rms']:.1f}", G2PB=f"rms {rd['rateD_G2PB_rms']:.1f}"),
    dict(reading="Pe multiplier m* (joint fit)", ADPFR=f"rms {F['ADPFR_mstar_rms']:.3f}, {F['ADPFR_mstar_count']} of 12",
         G2PB=f"rms {F['G2PB_mstar_rms']:.3f}, {F['G2PB_mstar_count']} of 12"),
    dict(reading=f"Da multiplier {rd['da_fit']:.4f} in place of m", ADPFR=f"rms {rd['da_rms']:.3f}, {rd['da_count']} of 12",
         G2PB="-"),
    dict(reading="D_t = 0.10 m (captions), m = 1", ADPFR=f"{rd['dt010_count']} of 12", G2PB="-"),
]).to_string(index=False))
_f5 = FR[FR.figure == "Fig5"].set_index("quantity")["value"]
_f4 = PR["fig4"]
print(pd.DataFrame([
    dict(quantity="H-phase density, U 0.008 [kg/m3]", Fig_read=_f5["H-phase density"], E1=rd["rhoH_epsstar"],
         E2=rd["rhoH_eps048"]),
    dict(quantity="bed density, U 1.18 [kg/m3]", Fig_read=_f5["bed average density (phases merged)"],
         E1=rd["rho_bed_epsstar"], E2=rd["rho_bed_eps048"]),
    dict(quantity="gas flow in H, U 0.10 [%] (logistic P_T)", Fig_read=_f4[0.10], E1=100 * rd["qH_log_epsstar_U0.10"],
         E2=100 * rd["qH_log_eps048_U0.10"]),
    dict(quantity="gas flow in H, U 0.30 [%] (logistic P_T)", Fig_read=_f4[0.30], E1=100 * rd["qH_log_epsstar_U0.30"],
         E2=100 * rd["qH_log_eps048_U0.30"]),
]).to_string(index=False))
print(f"Fig. 2 sigmoid read {FR[FR.figure == 'Fig2'].value.iloc[0]} and {FR[FR.figure == 'Fig2'].value.iloc[1]} at U "
      f"0.01 and 0.05: logistic {float(M.pt_logistic(0.01, _mu, _sd)):.3f} and {float(M.pt_logistic(0.05, _mu, _sd)):.3f}, "
      f"gamma {float(M.pt_gamma(0.01, _mu, _sd)):.1e} and {float(M.pt_gamma(0.05, _mu, _sd)):.1e}")

# %% [markdown]
# Readings B and D miss both columns by tens of points; reading A is CHOSEN. Figs. 3 and 5
# draw $\varepsilon_{mf}$ = 0.48 (E2), while with eq 34 Table 1 is fitted better by $\varepsilon_{mf}^*$ (E1). C2 is
# stated under E1; E2 enters the sensitivity margins (C2's miss under E2, C5's all-readings margin). Fig. 4's "% of Gas
# flow" curve in the H phase at $U$ = 0.10 and 0.30 m/s is larger than eqs 27, 30, 32 and 34 give at either voidage; the
# section on the gas split gives a reading that removes this misfit and that of the voidage.

# %% [markdown]
# ### R7: second-order kinetics (reported, no claim of agreement)
#
# The general rate $R(C)$ of eq 6 applied to a quadratic sink $k_r\phi_jC_j^2$ in normalized concentrations (CHOSEN
# $k_2C_{IN} = k_r$) gives nonlinear equations, solved numerically. pymrm solves them by `newton` with the exact Jacobian on the pair n = 500, 1000 (Richardson value),
# with `solve_bvp` as the second route.

# %%
fv = RES["fv"]
say("At the test condition with $(m^*, \\varepsilon_{mf}^*)$: ADPFR <<a:.5f>>, GBT <<g:.5f>>, G2PB <<b:.5f>>. "
    "With second-order kinetics the GBT leaves the band by at most <<bm:.4f>> point over $U \\in$ [0.40, 0.95] m/s "
    "($k_r$ = 2.41), by a bounded maximisation refined from a 12-point scan, using Richardson values (the location, $U$ = <<bu:.3f>> "
    "m/s, is printed as a run value, not a claim).",
    a=fv["r7_X_ADPFR"], g=fv["r7_X_GBT"], b=fv["r7_X_G2PB"], bm=fv["r7_band_max"], bu=fv["r7_band_U"])

# %% [markdown]
# ## Validation
#
# V1: the pymrm ladder n = 250 to 8000 cells at the test condition for the G2PB, the GBT and $P_T = 1$: the four
# observed orders of $X$ per model (`pymrm.checks.observed_orders`, successive triples), window [0.95, 1.05] fixed
# before the run (first-order upwind); the finest difference is at least 1e3 times the round-off companion. V2: the
# Richardson value of the finest pair against the eigenmode route within max(3 x the change of the extrapolant over
# the last two pairs, 1e-8). V3: the discrete global balance $|U(1 - C_{out}) - \sum h(\psi_Lk_r\phi_LC_L +
# \psi_Hk_r\phi_HC_H)| / (U(1 - C_{out}))$ for the first-order pymrm ladder; the exchange cancels in $\psi_L(2) + \psi_H(3)$
# exactly. V4: the 36 Table 1 values (12 rows, 3 models) at n = 2000 against the exact routes within 2e-4. V5: the
# check table above; the eigenmode route against `solve_bvp`; $P_T = 1$ against the Danckwerts closed form, and
# $\psi_L$ independent of $P_T$ (identities). V6: R7's pymrm values against `solve_bvp` within 1e-5.

# %%
for lab in ("G2PB", "GBT", "PT1"):
    print(f"{lab:<5} balance gap by level (here at {', '.join(str(n_) for n_ in FVF[f'_v3_ns_{lab}'])} cells: "
          f"{', '.join(f'{g_:.2e}' for g_ in FVF[f'_v3_gaps_{lab}'])}; one refinement step changes the finest by "
          f"{FVF[f'_v3_refine_{lab}']:.1%})")
    print(f"{lab:<5} X ladder {', '.join(f'{x:.8f}' for x in FVF[f'_xs_{lab}'])}; orders "
          f"{', '.join(f'{o:.4f}' for o in fv[f'v1_orders_{lab}'])}; finest minus exact {fv[f'v1_err_finest_{lab}']:.2e}")
idn = RES["ident"]
say("V1: orders <<o0:.4f>> to <<o1:.4f>> (window [0.95, 1.05]); finest difference over round-off at least 1e3 "
    "(here <<rr:.0f>>). V2: every gap within its allowance (here largest <<g2:.1e>>, at most <<r2:.3f>> of its "
    "allowance). V3: the pymrm balance gap (here at most <<c3:.1e>>; the 1e-8 guard was set after the run) **misses the "
    "planned round-off bound of 1e-12** at <<nm:d>> of the <<np:d>> model and level pairs of the ladder; it grows about "
    "as the square of the cell count (here as a power <<x0:.1f>> to <<x1:.1f>> from the coarsest to the finest level), "
    "and one step of iterative refinement changes it little at the finest level (here at most <<rf:.1%>>), as "
    "round-off in the assembled operator would; recorded as a miss. V4: every gap below 2e-4 (here largest <<g4:.1e>>). V5: all check "
    "rows met; eigenmodes against `solve_bvp` below 1e-8 (here <<eb:.0e>>); $P_T = 1$ against the closed form below 1e-12 "
    "(here <<pt1:.0e>>); $\\psi_L$ identity below 1e-12 (here <<ps:.0e>>). V6: every gap below 1e-5 (here largest "
    "<<g6:.1e>>, with at most <<it:d>> Newton iterations per solve).",
    o0=fv["v1_order_min"], o1=fv["v1_order_max"], rr=fv["v1_diff_over_roundoff_min"], g2=max(fv[f"v2_gap_{l}"] for l in ("G2PB", "GBT", "PT1")),
    r2=fv["v2_ratio_max"], c3=fv["v3_companion_max"], nm=fv["v3_n_missed"], np=fv["v3_n_pairs"],
    x0=fv["v3_exp_min"], x1=fv["v3_exp_max"], rf=fv["v3_refine_change_max"], g4=fv["v4_gap_max"], eb=max(idn["eig_bvp_gap_max"], 1e-16),
    pt1=max(idn["pt1_minus_adpfr"], 1e-17), ps=max(idn["psiL_identity"], 1e-17), g6=fv["v6_gap_max"],
    it=fv["r7_newton_iter_max"])

# %% [markdown]
# ### Claims
#
# Values registered in the closed-form, eigenmode and printed-table group use a relative tolerance of 1e-9, with an
# absolute tolerance of 1e-12 for the printed-table zeros in that group; fitted and root-found values and the pymrm
# Richardson values use 1e-6, and the registered maximum locations 1e-4. Verdicts are bounds on their margins with the
# thresholds fixed before the run (CHOSEN); identities are labelled so. The V3 guard of 1e-8 is the exception: it was set
# after the run, and the planned 1e-12 is reported as missed.

# %%
V9 = (["Ar", "Umf_mm_s", "Uc_eq31", "Uc_corner_min", "Uc_corner_max", "gamma_k", "gamma_theta", "PT_at_mean", "PT_test",
       "tc_eps", "tc_H", "tc_Pe", "tc_Dz", "tc_Ub", "tc_kq", "tc_X_GBT", "tc_X_G2PB", "tc_X_ADPFR", "stiff_lamH",
       "tc_uH_G2PB", "a_mean_excess_eps0.40", "a_mean_excess_eps0.60", "c1_min_mean_bed", "c1_min_mean_Ht",
       "c1_min_mean_Hmf", "c1_rowwise_min_bed"]
      + [f"mae_{c}_{s}" for c in ("GBT", "G2PB", "ADPFR") for s in ("oos", "all")]
      + ["dmae_lo_oos", "dmae_hi_oos", "dmae_lo_all", "dmae_hi_all", "paired_se_oos", "paired_mean_all",
         "paired_se_all", "paired_t_all", "loo_min"])
for n_ in V9:
    claims.value(n_, BASE[n_], rtol=1e-9)
for n_ in ("paired_mean_oos", "paired_t_oos", "loo_max"):
    claims.value(n_, BASE[n_], atol=1e-12, rtol=0.0, note="zero on the printed integers")
V6 = (["c1_flip_eps_Hmf", "w_union_lo", "w_union_hi", "sc10_eps_lo", "sc10_eps_hi"]
      + [f"w_{s}_eps{e:.2f}" for e in (0.40, 0.50, 0.60) for s in ("lo", "hi")]
      + ["f_ls_eps0.50", "f_ls_lo", "f_ls_hi", "f_single_lo", "f_single_hi", "m_star", "eps_star", "rms_fit",
         "eps_m1", "rms_m1", "m_eps048", "rms_eps048", "m_star_over_sc10", "ADPFR_mstar_rms", "ADPFR_m1_rms",
         "G2PB_mstar_rms", "G2PB_m1_rms", "G2PB_eps048_rms", "GBT_m1_gamma485_rms", "GBT_eps048_gamma485_rms"]
      + [f"GBT_mstar_{n}_rms" for n in ("gamma485", "gamma49", "gammaUc31", "logistic485")]
      + [f"band_{kr}_{lab}" for kr in PR["KR"] for lab in ("mstar_gamma485", "mstar_logistic485", "m1_gamma485",
                                                           "eps048_gamma485")]
      + ["pmp_2.41", "pmp_8.95", "pt_spread_table1", "qH_limit", "qH_zero_U"]
      + [f"qH_{m}_U{u}" for m in ("G2PB", "GBT") for u in ("0.10", "0.30", "1.15")]
      + [f"mae_recomputed_{c}_oos" for c in ("GBT", "G2PB", "ADPFR")]
      + ["rateB_ADPFR_rms", "rateB_G2PB_rms", "rateD_ADPFR_rms", "rateD_G2PB_rms", "da_fit", "da_rms",
         "rhoH_epsstar", "rhoH_eps048", "rho_bed_epsstar", "rho_bed_eps048",
         "r7_X_ADPFR", "r7_X_GBT", "r7_X_G2PB", "r7_band_max"])
V6 += (["w_box_lo", "w_box_hi", "sc10_frac_eps048", "sc10_frac_eps0513", "sc10_frac_hi_eps048", "sc10_frac_hi_eps0513", "f_ls_hi_inputs", "bias_m1_highU",
        "bias_mstar_highU", "blend_gamma485_rms", "blend_logistic485_rms", "sp_m048", "sp_ADPFR_rms",
        "db_used", "db_eps_free", "db_m048", "db_rms048", "db_fig4_dev"]
       + [f"sp_{s_}_048_{c_}_rms" for s_ in S.SPLITS for c_ in ("G2PB", "GBTg", "GBTl")]
       + [f"sp_Umf_free_{c_}_rms" for c_ in ("G2PB", "GBTg", "GBTl")]
       + [f"sp_Umf_{k_}" for k_ in ("m_free", "eps_free", "rms_free", "m_joint048", "rms_joint048")]
       + [f"sp_{s_}_qH_U{u:.3f}" for s_ in S.SPLITS for u in PR["fig4"]] + [f"sp_{s_}_fig4_dev" for s_ in S.SPLITS])
for n_ in V6:
    claims.value(n_, BASE[n_], rtol=1e-6)
for n_ in ("band_U_2.41_mstar_gamma485", "band_U_8.95_mstar_gamma485", "pmp_U_2.41", "pmp_U_8.95"):
    claims.value(n_, BASE[n_], rtol=1e-4, note="location of a maximum")
claims.bound("m_sc10", BASE["m_sc10"], min=0.5865, max=0.5866, basis="identity", structural=True,
             note="10^-0.2317, arithmetic of eq 37's printed exponent")
COUNTS = [("a_count_m1_eps0.40", "a_margin_m1_eps0.40"), ("a_count_m1_eps0.60", "a_margin_m1_eps0.60")] + [
    (f"{c}_{l}_count", f"{c}_{l}_margin") for c in ("ADPFR", "G2PB") for l in ("mstar", "m1")] + [
    (f"GBT_{l}_count", f"GBT_{l}_margin") for l in ("mstar_gamma485", "mstar_gamma49", "mstar_gammaUc31",
                                                     "mstar_logistic485", "m1_gamma485", "eps048_gamma485")] + [
    ("da_count", "da_margin"), ("dt010_count", "dt010_margin")] + [
    (f"blend_{l}_count", f"blend_{l}_margin") for l in ("gamma485", "logistic485")] + [
    (f"sp_{l}_{c}_count", f"sp_{l}_{c}_margin") for l in ("eq34_048", "Umf_048", "Umf_free") for c in ("G2PB", "GBTg", "GBTl")] + [
    (f"sp_Umf_048_{c}_count", f"sp_Umf_048_{c}_margin") for c in ("GBTa", "GBTc")] + [
    (f"db_{c}_count", f"db_{c}_margin") for c in ("G2PB", "GBT")]
for n_, mg_ in COUNTS:
    claims.exact(n_, BASE[n_], margin=BASE[mg_], min_margin=1e-6,
                 note="entries within the printed half unit, of 12; margin = smallest distance from the half unit")
claims.exact("c1_n_corners", BASE["c1_n_corners"], structural=True, note="rounding corners scanned: 2^14 signs, the length of the array")
claims.exact("sp_ADPFR_count", BASE["sp_ADPFR_count"], structural=True, note="12 of 12 by the choice of m inside the window")
claims.exact("v3_n_missed", BASE["v3_n_missed"], note="model and level pairs of the ladder above the planned 1e-12 round-off bound")
claims.exact("v3_n_pairs", BASE["v3_n_pairs"], structural=True, note="three models times the six ladder levels")
claims.exact("c1_count_max_bed", BASE["c1_count_max_bed"], note="largest count within the half unit over corners and eps_mf, of 12")
CH = "threshold fixed before the run (CHOSEN)"
BOUNDS = [  # name, min, max, basis, note, structural
    ("c4_margin", 0.0, None, "chosen", "0.485 minus the largest eq 31 corner [m/s]; " + CH, False),
    ("c1_margin_bed", 0.0, None, "chosen", "C1 corner minimum of the mean excess minus 0.5 point, H the bed height; " + CH, False),
    ("m_sc10_in_window", 0.0, None, "chosen", "10^-0.2317 inside the all-12 window of m (observation)", False),
    ("c3_margin", 0.0, None, "chosen", "0.247 minus the upper edge of the LS window; " + CH, False),
    ("c2_held_margin", 0.0, None, "chosen", "0.5 minus the held-out GBT rms at (m*, eps*); " + CH, False),
    ("c2_printed_margin", 0.0, None, "chosen", "GBT rms at m = 1 minus 1.0; " + CH, False),
    ("c5_margin", 0.0, None, "chosen", "smaller band excursion at (m*, eps*) minus 0.01 point; " + CH, False),
    ("c5_margin_all_readings", 0.0, None, "chosen", "same over the four readings; " + CH, False),
    ("c6_t_margin", 0.0, None, "chosen", "2 minus |t| of the paired difference, four runs; " + CH, False),
    ("c6_corner_contains_0", 0.0, None, "chosen", "distance of 0 inside the corner interval of dMAE; " + CH, False),
    ("eig_bvp_gap_max", None, 1e-8, "tolerance", "eigenmodes against solve_bvp (tol 1e-8), GBT and G2PB", False),
    ("pt1_minus_adpfr", None, 1e-12, "identity", "two-phase model at P_T = 1 against the Danckwerts closed form", True),
    ("psiL_identity", None, 1e-12, "identity", "psi_L at P_T = 0 against P_T = 1 (eq 30)", True),
    ("v1_order_min", 0.95, None, "theory", "first-order upwind, four orders per model, three models", False),
    ("v1_order_max", None, 1.05, "theory", "first-order upwind, four orders per model, three models", False),
    ("v1_diff_over_roundoff_min", 1e3, None, "theory", "finest difference over the balance gap", False),
    ("v2_ratio_max", None, 1.0, "chosen", "|Richardson - eigen| / max(3 x change of the extrapolant, 1e-8); " + CH, False),
    ("v3_companion_max", None, 1e-8, "chosen", "round-off guard only: the planned 1e-12 is missed and reported as a miss", False),
    ("v3_exp_min", 1.5, None, "chosen", "growth exponent of the balance gap with the cell count, coarsest to finest level, smallest of three models; " + CH, False),
    ("v3_exp_max", None, 2.5, "chosen", "same, largest of three models; " + CH, False),
    ("v3_refine_change_max", None, 0.04, "chosen", "relative change of the balance gap under one refinement step at the finest level, largest of three models; " + CH, False),
    ("v4_gap_max", None, 2e-4, "chosen", "36 Table 1 values at n = 2000 against the exact routes; " + CH, False),
    ("v6_gap_max", None, 1e-5, "chosen", "second order: pymrm Richardson against solve_bvp; " + CH, False),
]
for n_, lo_, hi_, b_, note_, s_ in BOUNDS:
    claims.bound(n_, BASE[n_], min=lo_, max=hi_, basis=b_, note=note_, structural=s_)
print(f"{len(claims.metrics)} claims registered")

# %% [markdown]
# ### The break table
#
# The first row reruns the clean configuration. Each other row injects one defect through a configuration field,
# everywhere that field enters, and reruns the studies that read it. A row that applies a defect to one route only
# says so in its label.

# %%
ROWS = [  # (label, configuration)
    ("control: clean rerun", C0),
    ("eq 37: Pe x 0.58 everywhere", replace(C0, pe_mult=0.58)),
    ("d_p = 75 um everywhere", replace(C0, dp=7.5e-5)),
    ("eq 37: Pe x 0.98 everywhere (f_Pe read 0.242)", replace(C0, pe_mult=0.242 / 0.247)),
    ("eq 37: Pe x 1.02 everywhere (f_Pe read 0.252)", replace(C0, pe_mult=0.252 / 0.247)),
    ("P_T mean 0.49 m/s (text) in place of 0.485 (Fig. 2)", replace(C0, pt_mean=0.49)),
    ("GBT column scored with P_T = 0", replace(C0, gbt_pt0=True)),
    ("f_Pe refit with the Sc exponent sign flipped", replace(C0, sc_flip_refit=True)),
    ("GBT by averaging predictions, not parameters", replace(C0, blend="pred")),
    ("printed G2PB column misaligned by one row", replace(C0, g2pb_shift=True)),
    ("printed data column +3 points", replace(C0, data_shift=3.0)),
    ("printed ADPFR column misaligned by one row", replace(C0, adpfr_shift=True)),
    ("pymrm route only: ladder n - 50 cells, ratio 2 assumed", replace(C0, fv_ladder_offset=-50)),
    ("pymrm route only: K x (1 + 1/sqrt(n))", replace(C0, fv_exch_sqrt=1.0)),
    ("pymrm route only: Dirichlet inlet C = C_IN", replace(C0, fv_inlet="dirichlet")),
    ("pymrm route only: second-order rate x 1.001", replace(C0, fv_rate2=1.001)),
    ("pymrm route only: linear solve in single precision", replace(C0, fv_single=True)),
    ("eigen route only: K_H x 1.01", replace(C0, eig_kh=1.01)),
    ("d_b = 0.080 m (Table 2 as exact) in the d_b study", replace(C0, db=0.080)),
]
_t = time.time()
claims.define_rows([r_ for r_, _ in ROWS])
BREAK, CRASH, T_ROW = [], set(), {}
for row, cfg in ROWS:
    _tr = time.time()
    ctl = row.startswith("control")
    Fb = S.fit(PR, cfg) if (ctl or any(getattr(cfg, f) != getattr(C0, f) for f in S.FIT_FIELDS)) else F0
    Mb = {}
    for sn, f in STUDIES.items():
        if not (ctl or S.changed(cfg, sn) or (sn in NEEDS_FIT and Fb is not F0)):
            Mb.update(RES[sn])
            continue
        try:
            Mb.update(f(PR, cfg, Fb) if sn in NEEDS_FIT else f(PR, cfg))
        except (ValueError, RuntimeError, ZeroDivisionError) as e:
            print(f"{row} [{sn}]: {type(e).__name__}: {str(e)[:90]}")
            CRASH.add(row)
    for name in claims.metrics:
        x_ = Mb.get(name, None)
        if x_ is None or (isinstance(x_, (float, np.floating)) and not np.isfinite(x_)):
            continue
        BREAK.append((row, name, claims.breaks(row, name, x_)))
    T_ROW[row] = time.time() - _tr
TIMES["break table"] = time.time() - _t

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
_bad = [(r_, m_) for r_, m_, c_ in BREAK if r_.startswith("control") and c_]
assert not _bad, f"a control row failed a claim: {_bad}"
print(f"{'injected defect':<56} {'claims failed':>13}")
for r_, _ in ROWS:
    print(f"{r_[:56]:<56} {sum(by_row.get(r_, [])):13d}   (here {T_ROW[r_]:.1f} s)")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}; rows with a study that raised: {', '.join(sorted(CRASH)) or 'none'}")
_verdicts = {"C1 (pe x 0.58)": "c1_margin_bed", "C2 (P_T = 0)": "c2_held_margin", "C3 (Sc sign)": "c3_margin",
             "C4 (d_p 75 um)": "c4_margin", "C5 (prediction averaging)": "c5_margin", "C6 (G2PB misaligned)": "c6_corner_contains_0"}
print("verdict rows: " + "; ".join(f"{k} caught" for k, v in _verdicts.items() if any(m_ == v and c_ for _, m_, c_ in BREAK)))
print(f"\nrun time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** What causes the Péclet factor: a Schmidt number ten times $\mu_G/(\rho_GD_m)$
# is one value the window admits, nothing more. That eq 37, $f_{Pe}$ = 0.247 or Table 1 is wrong: only that eq 37 with
# 0.247 at Table 2's values does not give the printed ADPFR column with the paper's $H$ (the expanded bed height) and reaction reading A; a
# bed height at minimum fluidization, which eq 37 does not use, would leave C1 to $\varepsilon_{mf}$. What the paper's program did, in
# eq 37 or in the gas split. That $\varepsilon_{mf}^*$ is the FCC's voidage. That the GBT or the G2PB is the better model: Table 1 does not separate
# them, and eight of its twelve data were fitting points. [TBG] themselves write that the G2PB's good prediction at high $U$
# "is due to the constant $d_b$", and that with a $d_b$ that grows with $U$ "The GBT model should thus show better
# performance than the G2PB model at high U." (p. 2183). Anything about Sun's data beyond Table 1 as printed. That
# the band excursion of R5, a tenth of a point, is visible in data, or that the paper says first-order kinetics stay
# inside the band. That pymrm adds anything to the first-order numbers beyond reproducing the closed forms. That the
# downward dense-phase gas flow is physical: it is a property of eqs 27, 30 and 34 with $\phi_{L0} > 0$, absent when the dense phase is put at $U_{mf}$.

# %% [markdown]
# ## What pymrm adds
#
# For first-order kinetics, nothing beyond the exact closed forms: the ADPFR is the Danckwerts solution and the
# two-phase model a 4 x 4 linear system solved by eigenmodes, and these are the first-order reference solutions. pymrm solves the same two-phase model as one sparse linear system on an `(n, 2)` layout, each phase convected
# by `construct_convflux_upwind` with its own sign of velocity and dispersed through `construct_grad` and
# `construct_div`, the Danckwerts inlet as a Robin bc that carries the total flux for either sign, outlet values from
# `compute_boundary_values`; it reproduces the closed forms at first order with observed orders checked by
# `checks.observed_orders`. What the closed form cannot do is R7: the paper's general rate (eq 6), here second order,
# solved by `newton` with the exact Jacobian and checked against `solve_bvp`. `checks.find_roots` locates the
# crossings (the Péclet windows, the $f_{Pe}$ single-point window, where the dense-phase gas flow changes sign,
# where an alternative reading of $H$ flips C1).

# %% [markdown]
# ## Reuse
#
# - Another bed: fill a dictionary `p` with the keys listed in `model.py`, choose $\varepsilon_{mf}$, $k_r$, $U$ and $P_T$,
#   and call `phases` and `two_phase_exact`. Do not edit the data file: the joint fit, the check values and the stop rules
#   belong to Table 1 and stop the run. $f_{kq}$, $\phi_{L0}$ and $f_{Pe}$ are fits to Sun's bed. Pass `m` yourself: the
#   default 1 is eq 37 as printed, which for Sun's six runs at $U \ge$ 0.75 m/s puts the GBT about 2 points above the data
#   on average, against 0.3 with $m^*$. `split="Umf"` gives the second reading of the gas split. Keep $U > U_{mf}$ and
#   check that the bed height `H` in the result of `phases` stays below the column height.
# - Another regime probability: any $P_T(U)$ in [0, 1] can be passed to `phases`; the L-phase volume fraction
#   $\psi_L$ is independent of $P_T$ (eq 30).
# - Another reaction: in `TwoPhaseFV.solve2`, replace `r2 * c ** 2` and its derivative `2.0 * r2 * c`; `newton` does the
#   rest (`FVSolution.companion` assumes a power law, so its balance needs the same change). A downward dense-phase gas flow needs no special treatment: the inlet bc carries the total flux.
# - A model column printed beside data is worth a closed-form check before any data comparison: here it located the
#   Péclet factor of C1.
# - Related pages: E2.1 (Kunii and Levenspiel's bubbling-bed model, eigenmode solution and recirculation loop),
#   E2.3 (regime boundaries, the same eq 33 constants), E1.4 (interphase exchange of single bubbles), E1.1
#   (two-phase theory), A2.1 (Danckwerts boundary conditions in pymrm). Beyond them, E2.4 adds both phases dispersed
#   with a velocity of either sign (E2.1), the transition used as a probability $P_T$ (E2.3), and the interphase
#   exchange and the gas split inside a reactor model (E1.4, E1.1).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

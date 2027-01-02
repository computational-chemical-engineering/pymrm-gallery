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
# title: "Krishna and Sie (2000): in a two-phase dispersion model at the printed 10 m2/s, the syngas conversion of the 7 m Fischer-Tropsch slurry column at 0.35 m/s is closer to plug flow than to well mixed"
# description: "Krishna and Sie take the slurry of their 7 m Fischer-Tropsch bubble column as well mixed from a liquid dispersion coefficient of 10 m2/s, which their correlations reproduce. In a two-phase model chosen by the page (large bubbles in plug flow, the dense phase dispersed at that value) and solved in pymrm, the syngas conversion at 0.35 m/s lies closer to the plug-flow limit than to the well-mixed one, for the four solids fractions of Fig. 18. The page uses their rate, moles of CO; it was measured as moles of H2 plus CO, a third of that activity. With the measured rate the verdict stays, but the conversion is much lower and the well-mixed assumption costs far less of it. Near the lowest velocities of Fig. 18 the verdict reverses for some solids fractions with either rate."
# categories: [sec:F, struct:S7, tier:T1, data:tier6]
# date: 2026-12-20
# ---
#
# # Krishna and Sie (2000): is the dense phase of the 7 m slurry column well mixed?
#
# **Catalog ID:** `F2.4` · **Structures:** `S7` · **Tier:** T1
#
# Krishna and Sie (2000) model the slurry of a 7 m Fischer-Tropsch bubble column as well mixed, because their
# correlations give a liquid dispersion coefficient of 10 m²/s. **In a two-phase dispersion model chosen by this page,
# that dispersion puts the syngas conversion at 0.35 m/s and 30 vol% solids at 0.73, closer to plug flow (0.76) than to
# a well-mixed slurry (0.68).** This takes their rate as moles of CO; it was measured as moles of H₂ plus CO (Yates and
# Satterfield 1991), a third of that activity, and with the measured rate the three conversions are 0.268, 0.269 and
# 0.264: the verdict stays, but assuming a well-mixed slurry then costs 0.4 point of conversion instead of 5.6. These
# numbers leave out the paper's gas-density correction of the large-bubble rise velocity; with it and their rate they
# are 0.54, 0.55 and 0.52 and the cost is 2.6 points, and at 0.35 m/s the verdict holds with and without it, for both
# rates and for the four solids fractions of the paper's Fig. 18. Near the lowest velocities of that figure it reverses
# for some solids fractions with either rate.
#
# Krishna and Sie (2000) design a commercial Fischer-Tropsch slurry bubble column (7 m diameter, 30 m dispersion
# height) from cold-flow correlations, and model it with large bubbles in plug flow over a well-mixed dense phase
# (their Fig. 17, a model of Maretto and Krishna). They cite the liquid axial dispersion coefficient of 10 m²/s
# from eqs 15-16 for the 7 m column at 0.35 m/s as evidence for a well-mixed dense phase. This page recomputes the
# printed numbers, then inserts that dispersion coefficient into a two-phase dispersion model built from the paper's
# own correlations and asks whether it gives the well-mixed conversion.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.02.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "F2.4-krishna-sie-slurry-ft-dense-phase-mixing"  # equals the page directory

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
# Imports. pymrm: construct_convflux_upwind, construct_grad, construct_div, compute_boundary_values, NumJac and
# newton (the dispersed two-phase reactor, model.py), checks.find_roots (the psi = 0.5 crossing) and
# checks.observed_orders (the cell ladder). numpy and scipy: the closures, the well-mixed and plug-flow routes
# (solve_ivp, root), the linear eigenmode form and solve_bvp (second route).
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
# In the churn-turbulent regime a slurry bubble column holds two bubble classes: large bubbles that rise fast
# through the column, and small bubbles entrained in the slurry, which share its backmixing (KS p. 83). Krishna and
# Sie (KS) build their commercial design on this picture. Section 4.5 estimates the liquid dispersion from the
# centre-line liquid velocity (eq. 15, Riquarts as cited) and a fit to measured coefficients (eq. 16), and concludes,
# for the 7 m reactor at $U$ = 0.35 m/s:
#
# > "Eqs. (15) and (16) yield an estimate of D<sub>ax,L</sub> = 10 m²/s, suggesting that the “dense” phase can be
# > considered to be well-mixed." (KS p. 95)
#
# Section 5 then reports conversions computed with the well-mixed dense phase of Fig. 17 (their reference [44], Maretto
# and Krishna 1999). Sie and Krishna (1999, SK) give a second recipe, $D_{ax} = 0.25\,V_b D_T$
# (SK p. 67, Krishna et al. as cited), with "4 m2/s" for a 10 m column, and write that "a commercial reactor of
# several metres in diameter will be highly backmixed whereas a pilot plant reactor of 0.2 m diameter or less would
# have a high degree of staging" (SK p. 67).
#
# **The question.** Does a dense phase dispersed at the printed coefficient give the well-mixed conversion? The paper
# writes no dispersion model and no reactor result at finite dispersion. The page therefore tests one sentence of
# the paper with a model the paper does not write: the dispersed two-phase model, its boundary conditions, small
# bubbles at equilibrium with the liquid and the mixing measure $\psi$ with its 0.5 rule are CHOSEN by the page. The
# paper's own reactor results (Figs 18-20, from Maretto and Krishna's model) are not recomputed and not judged.

# %% [markdown]
# ## The published model
#
# Closures, as printed in KS (SI units; pressures in bar only inside the rate):
#
# | eq. | relation | symbol in the code |
# |---|---|---|
# | (9), (1) | $\varepsilon_{df} = \varepsilon_{df,0}(\rho_G/\rho_{G,ref})^{0.48}(1 - 0.7\varepsilon_s/\varepsilon_{df,0})$; $V_{small} = V_{small,0}(1 + 0.8\varepsilon_s/V_{small,0})$, giving $U_{df} = V_{small}\varepsilon_{df}$ | `edf`, `vs`, `udf` |
# | (6), (5), (4) | $d_b = \gamma(U - U_{df})^\delta$; $AF = \alpha + \beta(U - U_{df})$; $SF$ from $d_b/D_T$ | `db`, `af`, `sf` |
# | (3) or (10), (11) | $V_b = 0.71\sqrt{g d_b}\,SF\,AF\,(DF)$, $DF = \sqrt{1.29/\rho_G}$ | `vb`, `df` |
# | (2), (12) | $\varepsilon_b = (U - U_{df})/V_b$; $\varepsilon = \varepsilon_b + \varepsilon_{df}(1 - \varepsilon_b)$ | `eb`, `e` |
# | (14) | $k_La/\varepsilon_b = 0.5\sqrt{D_L/D_{L,ref}}$, with $K_i = (k_La)_i/m_i$ defined for the dispersion model | `K` |
# | (15), (16) | $V_L(0) = 0.2(gD_T)^{1/2}(U^3/g\nu_L)^{1/8}$; $D_{ax,L} = 0.31\,V_L(0)\,D_T$ | `dax_eq16` |
# | (17)-(19) | $-R_{CO} = a\,p_H p_{CO}/(1 + b\,p_{CO})^2$, in mol CO/(kg s) as KS print it (p. 98), $a$ and $b$ Arrhenius forms about 493.15 K | `rate` |
# | p. 99 | gas contraction $U(1 + \phi\chi)$, $\phi$ printed for 100 % conversion | `contraction` |
#
# **The dispersion model (CHOSEN; KS writes none).** Large bubbles in plug flow (KS p. 97) exchange with a dense phase
# that carries the dissolved syngas and the small bubbles (in equilibrium with the liquid, CHOSEN) and is axially
# dispersed. With $F_i$ the large-bubble molar flux, $w_i = m_i c_{L,i}$ the dense-phase gas-equivalent concentration
# and $u_b = (U - U_{df})(1 + \phi\chi_b)$, $\chi_b$ the molar syngas conversion of the large bubbles:
#
# $$\frac{dF_i}{dz} = -K_i\left(\frac{F_i}{u_b} - w_i\right), \qquad
# \frac{d}{dz}\left[U_{df} w_i - E_i \frac{dw_i}{dz}\right] = K_i\left(\frac{F_i}{u_b} - w_i\right) - \nu_i \rho_{cat} R(w),$$
#
# $$E_i = D_{ax}\left(\frac{\varepsilon_L}{m_i} + \varepsilon_{sb}\right), \quad \varepsilon_L = (1 - \varepsilon)(1 - \varepsilon_s),
# \quad \varepsilon_{sb} = \varepsilon_{df}(1 - \varepsilon_b), \quad \rho_{cat} = (1 - \varepsilon)\varepsilon_s\rho_p,$$
#
# with $F_i(0) = (U - U_{df})c_{in,i}$, the Danckwerts inlet $U_{df}w_i - E_i\,dw_i/dz = U_{df}c_{in,i}$ and
# $dw_i/dz = 0$ at $z = H$; $\nu = (1, 2)$ for (CO, H₂). The syngas conversion is
# $\chi = 1 - [\sum_i F_i(H) + U_{df}\sum_i w_i(H)]/(U\sum_i c_{in,i})$. $D_{ax}$, the holdups and $k_La$ are evaluated at
# the inlet $U$ and held constant along $z$ (CHOSEN). The dense phase carries dissolved syngas at $c_G/m_i$ per unit liquid volume, so its
# dispersion acts on the gas balance only through $E_i$, a fraction of $D_{ax}$.
#
# **Limits.** $E \to \infty$: a well-mixed dense phase as in Fig. 17, small bubbles at equilibrium (CHOSEN). $E = 0$: a plug-flow dense phase.
# **Mixing measure (CHOSEN, fixed before the run):** $\psi = (\chi_{plug} - \chi_D)/(\chi_{plug} - \chi_{wm})$; $\psi = 1$
# is the well-mixed conversion and $\psi = 0$ the plug-flow one; "closer to plug flow than to well mixed" means
# $\psi < 0.5$.

# %% [markdown]
# ## Parameters and assumptions
#
# Every printed number used is read, as printed, from `data/krishna-sie-2000-printed-numbers.csv` (table below).
#
# - **Readings of the rise velocity at pressure.** KS write that eqs 10-11 "can be introduced into the Eqs.
#   (1)–(7)" (p. 91): reading A uses eq. 10 with $DF$ of eq. 11; reading B uses eq. 3 ($DF = 1$). Maretto and Krishna
#   [44] use neither: their eq. 9 (p. 283) gives $\varepsilon_b = 0.3\,(U - U_{df})^{0.58}$ for columns wider than 1 m,
#   without a density factor on the large bubbles. The page calls it reading MK and gives $\psi$ with it (R4). Reading B is the baseline (CHOSEN: it scores better against the Fig. 18 curves, R2; [44] left the density factor out as well, so this score does not test eqs 10-11), and the headline
#   and dispersion comparisons report both readings. Every verdict is computed under both readings; the verdicts that hold for
#   both, and those that hold for reading B only, are listed with the verdict margins (Claims).
# - **The basis of the rate.** Yates and Satterfield's rate is moles of H₂ plus CO converted per time per mass of
#   unreduced catalyst (1991, p. 168), measured at 0.5 to 1.5 MPa. Krishna and Sie (eq. 17) and Maretto and Krishna
#   (1999, eqs 19 and 20) use it as moles of CO, three times the measured activity, here at 3 MPa. The page keeps their
#   rate because it tests their model; the rate as measured ($a/3$, `Config(a_fac=MEASURED)`) is the labelled
#   alternative. `F2.3` computes the reactor of [44] with both.
# - **CHOSEN:** the dispersion model and its boundary conditions above; small bubbles at equilibrium with the liquid;
#   no liquid throughflow; external liquid only in $E_i$ (the pore liquid is an alternative of C10); the contraction
#   with $\chi_b$ the molar syngas conversion of the large bubbles (that it acts on the large bubbles only is taken from
#   [44], eq. 21, p. 285); $R$ = 8.314 J/(mol K), $g$ = 9.81 m/s², feed
#   from the ideal gas at $P$ and $T$ with 5 % inerts and H₂/CO = 2; the test condition $U$ = 0.35 m/s (KS p. 95) and
#   $\varepsilon_s$ = 0.30 (a curve of Fig. 18); the 0.38 m pilot at the same $H$, $U$ and $\varepsilon_s$ (R5).
# - **Tolerances of the verdicts (CHOSEN, fixed before the run):** $\psi < 0.5$; a well-mixed deficit of at least
#   one point of conversion (0.01); a dissolved-CO top-to-bottom ratio of at most 0.75.

# %%
PRINTED = load_data("krishna-sie-2000-printed-numbers.csv", page=PAGE, dtype=str)
P = S.printed(PRINTED)
display(PRINTED)

# %% [markdown]
# ## The data
#
# - `data/krishna-sie-2000-printed-numbers.csv`: contains the Table 1 values and equation constants used by the page, the text values (7 kg/m³, 0.43,
#   10 m²/s, phi, 5 % inerts), and SK's recipe and "4 m2/s", as strings, each with its page.
# - `data/krishna-sie-2000-fig18-reads.csv`: points of Fig. 18 (simulation results of [44]) digitised at 300 dpi,
#   about 0.002 in $\chi$ (sidecar). They only score the readings of the large bubbles (R2); no headline result
#   rests on them.
# - `data/check_values.csv`: independent check values (numpy and scipy, not this page's code) at the test condition.

# %%
FIG18 = S.load_fig18(load_data, PAGE)
for f_ in ("krishna-sie-2000-printed-numbers.csv", "krishna-sie-2000-fig18-reads.csv", "check_values.csv"):
    print(cite_data(load_meta(f_, page=PAGE)))

# %% [markdown]
# ## PyMRM implementation
#
# `model.DispersedFV` solves the dispersed model as one Newton system on a uniform cell-centred grid in the layout
# `(n, 2 phases, 2 species)`, unknowns $y_i = F_i/F_{in,i}$ and $x_i = w_i/c_{in,i}$ (all of order 0.2 to 1):
#
# - large bubbles: a constant unit-velocity upwind operator acting on the molar flux $y$, inlet Dirichlet
#   `{"a": 0, "b": 1, "d": 1}`, outlet `{"outflow": True}`; the contraction enters only the transfer term $F/u_b(F)$;
# - dense phase, per species: upwind convection $U_{df}x$ and dispersion $E_i$ with the Danckwerts dictionary
#   `{"a": E_i/U_df, "b": 1, "d": 1}` at $z = 0$ (outward normal $-z$: $x - (E_i/U_{df})\,dx/dz = 1$) and
#   `{"a": 1, "b": 0, "d": 0}` at $z = H$ ($dx/dz = 0$), the same dictionary in `construct_grad` and
#   `construct_convflux_upwind`; `construct_div` with `nu=0` (constant cross-section);
# - operators built once; the residual forms the face fluxes first and differences them once; the pointwise
#   transfer and reaction get their Jacobian from `NumJac((n, 2, 2), axes_blocks=[-2, -1])`;
# - `newton` from the well-mixed state (continuation in $D_{ax}$ for the root), outlet and inlet values from
#   `compute_boundary_values` under each field's bc.
#
# The main dispersed conversion and profile metrics use Richardson extrapolations of the first-order solutions at n = 1600 and 3200 (CHOSEN in the plan,
# with the orders of V5 as its check). The well-mixed and plug-flow limits are scipy routes (solve_ivp and root).

# %%
_t = time.time()
BASE, SOLV = S.run_all(P, S.C0, FIG18)
S.derived(BASE)
TIMES["studies"] = time.time() - _t
_t = time.time()
CV, CVINFO = S.check_rows(P, BASE, SOLV)
with contextlib.redirect_stdout(io.StringIO()):     # its summary line prints a round-off digit
    _dev = assert_check_values(CV, page=PAGE)
TIMES["check values"] = time.time() - _t
print(f"{len(_dev)} of {len(load_data('check_values.csv', page=PAGE))} check values met, each within its own rtol "
      f"(here worst relative deviation {max(abs(v) for v in _dev.values()):.1e})")
assert CVINFO["fv_vs_bvp_max"] <= 1e-7, "pymrm Richardson and solve_bvp differ by more than 1e-7 (C15)"
print(f"The {CVINFO['fv_vs_bvp_n']} dispersed points of the check table are compared through the page's solve_bvp "
      f"route; the pymrm Richardson conversions lie within 1e-7 of that route (here {CVINFO['fv_vs_bvp_max']:.1e}).")
_cvt = load_data("check_values.csv", page=PAGE).set_index("name")
CV_FV, _ = S.check_rows(P, BASE, SOLV, route="fv")       # the same rows with pymrm in place of solve_bvp
_disp = [k for k in CV if CV[k] != CV_FV[k]]
_miss = {k: abs(CV_FV[k] / _cvt.loc[k, "value"] - 1) / _cvt.loc[k, "rtol"] for k in _disp
         if abs(CV_FV[k] / _cvt.loc[k, "value"] - 1) > _cvt.loc[k, "rtol"]}
print(f"Through pymrm (Richardson {S.N_FINE}) in place of solve_bvp, {len(_disp) - len(_miss)} of the {len(_disp)} "
      f"dispersed rows meet their own rtol; the others miss it by (here "
      + "; ".join(f"{k} {CV_FV[k] / _cvt.loc[k, 'value'] - 1:.2e} against rtol {_cvt.loc[k, 'rtol']:.0e}, "
                  f"{v:.1f} times" for k, v in _miss.items()) + ").")
print(f"Newton: {len(SOLV.its)} solves, iterations {min(SOLV.its)} to {max(SOLV.its)}, restarts {SOLV.restarts}")
assert SOLV.restarts == 0, "a baseline solve needed a restart"
_retry = {k[len("wm_retries_"):]: v for k, v in BASE.items() if k.startswith("wm_retries_")}
print("well-mixed root, starts rejected for a non-physical root (0 < x < 1 required), per study: "
      + ", ".join(f"{k} {v}" for k, v in _retry.items()))
assert all(v == 0 for k, v in _retry.items() if k not in ("range", "r2_mk")), "a baseline well-mixed root needed a second start"
_cv = load_data("check_values.csv", page=PAGE).set_index("name")["value"]
for rd_, nm_ in (("B", "m_B_psi_DaxKS"), ("A", "m_A_psi_DaxKS")):    # stop rule of the plan
    if abs(BASE[f"psi_{rd_}"] - _cv[nm_]) > 1e-4:
        raise RuntimeError(f"stop rule: psi ({rd_}) differs from the check value by more than 1e-4")

# %% [markdown]
# ## Results
#
# ### R1: the printed numbers recomputed (numpy)

# %%
say("Eqs 15-16 at $D_T$ = 7 m and $U$ = 0.35 m/s give $D_{ax,L}$ = <<d:.4f>> m²/s (printed \"10\", p. 95). "
    "$DF = \\sqrt{1.29/7}$ = <<df:.5f>> (printed 0.43, p. 91). SK's recipe at 10 m, 0.3 m/s with eqs 3-7 at "
    "1.29 kg/m³ and $\\varepsilon_s$ = 0.36 (the $\\varepsilon_s$ of SK's Fig. 15) gives <<sk:.4f>> m²/s (printed "
    "\"4 m2/s\", p. 67). SK take $V_b$ from their Fig. 15, which has no curve at 0.3 m/s: halfway between its plateaus "
    "at 0.25 and 0.35 m/s (<<v1:.2f>> and <<v2:.2f>> m/s, read to about 0.01) $V_b$ is <<vb:.2f>> m/s, which gives "
    "<<sf:.2f>> m²/s. At that column and velocity eq. 16 gives <<d10:.2f>> m²/s: the two "
    "recipes of the same authors differ <<rr:.2f>>-fold. At the reactor the SK recipe gives <<skb:.2f>> m²/s (B) and "
    "<<ska:.2f>> m²/s (A).",
    d=BASE["dax_7m"], df=BASE["DF"], sk=BASE["sk_dax_10m"], d10=BASE["dax_10m"], rr=BASE["recipe_ratio_10m"],
    skb=BASE["sk_dax_B"], ska=BASE["sk_dax_A"], v1=S.FIG15_SK[0.25], v2=S.FIG15_SK[0.35], vb=BASE["sk_fig15_vb"],
    sf=BASE["sk_fig15_dax"])
say("The printed 10 m²/s is an extrapolation in diameter and in magnitude: the measured coefficients of KS's Fig. 15 "
    "stay below 1 m²/s, in columns of at most 1.07 m. SK's Fig. 16 shows two gas-liquid points near 3.2 m, at about 0.25 and "
    "0.5 m²/s (read to about 10 %; the printed U = 0.3 m/s belongs to the curve); eq. 16 gives <<d:.1f>> m²/s at 3.2 m "
    "and 0.3 m/s. A smaller coefficient than 10 m²/s would put the conversion still closer to plug flow (figure of R3).",
    d=BASE["dax_3p2m"])
say("At the test condition the dense phase disperses CO with $E_{CO}$ = <<eb:.3f>> $D_{ax}$ (B) and <<ea:.3f>> "
    "$D_{ax}$ (A), an effective Péclet number $(U - U_{df})H/E_{CO}$ of <<pb:.2f>> (B) and <<pa:.2f>> (A), for "
    "orientation only.", eb=BASE["Efac_CO_B"], ea=BASE["Efac_CO_A"], pb=BASE["Pe_CO_B"], pa=BASE["Pe_CO_A"])
display(pd.DataFrame({rd: {"V_b [m/s]": BASE[f"vb_{rd}"], "eps_b": BASE[f"eb_{rd}"], "eps": BASE[f"e_{rd}"],
                           "K_CO [1/s]": BASE[f"K_CO_{rd}"], "rho_cat [kg/m3]": BASE[f"cat_{rd}"]}
                      for rd in ("B", "A")}))

# %% [markdown]
# ### R2: the readings scored against Fig. 18 (well-mixed model, scipy)

# %%
say("Well-mixed conversion against the <<n:d>> scoring points of Fig. 18: rms <<rb:.4f>> (B) and <<ra:.4f>> (A), "
    "largest deviation <<mb:.4f>> and <<ma:.4f>>; the reads carry about 0.002 of digitisation uncertainty, far "
    "below the gap of <<g:.4f>>. Reading B is the baseline. At $\\varepsilon_s$ = 0.30 the model gives <<b12:.3f>> "
    "(B) and <<a12:.3f>> (A) at $U$ = 0.12 m/s and <<b40:.3f>> (B) and <<a40:.3f>> (A) at 0.40 m/s; the Fig. 18 "
    "curve reads <<f12:.3f>> and <<f40:.3f>> (at 0.398), the text \"96%\" and \"63%\" (p. 99).",
    n=BASE["n_points"], rb=BASE["rms_B"], ra=BASE["rms_A"], mb=BASE["maxabs_B"], ma=BASE["maxabs_A"],
    g=BASE["rms_gap"], b12=BASE["wm_es030_U012_B"], a12=BASE["wm_es030_U012_A"], b40=BASE["wm_es030_U040_B"],
    a40=BASE["wm_es030_U040_A"],
    f12=float(FIG18.query("eps_s == 0.3 and U_m_per_s == 0.12")["chi_read"].iloc[0]),
    f40=float(FIG18.query("eps_s == 0.3 and U_m_per_s == 0.398")["chi_read"].iloc[0]))
say("With the holdup of [44] (reading MK), whose model made Fig. 18, the rms is <<rm:.4f>>. The simulations of [44] "
    "rest on the rate as moles of CO: they report that doubling $a$ raises the productivity by 60 % at $U$ = 0.40 m/s and "
    "$\\varepsilon_s$ = 0.25 (p. 287); the well-mixed model here (reading B, not the holdup of [44]) gives <<g:.0f>> % with their rate and <<gm:.0f>> % "
    "with the rate as measured.", rm=BASE["rms_MK"], g=BASE["double_a_gain"], gm=BASE["double_a_gain_meas"])

# %% [markdown]
# ### R3: the headline (pymrm)

# %%
say("**At $U$ = 0.35 m/s and $\\varepsilon_s$ = 0.30, with the large bubbles in plug flow and the dense phase "
    "dispersed at the eq. 16 value (<<d:.2f>> m²/s), the syngas conversion is <<xd:.4f>>, closer to the plug-flow "
    "<<xp:.4f>> than to the well-mixed <<xw:.4f>> ($\\psi$, the fraction of the way from the plug-flow limit to the well-mixed limit of the CHOSEN model, = <<psib:.4f>>; reading B). Under reading A: "
    "<<xda:.4f>>, <<xpa:.4f>> and <<xwa:.4f>> ($\\psi$ = <<psia:.4f>>). The dissolved CO at the top is "
    "<<wb:.3f>> (B) and <<wa:.3f>> (A) of its value at the bottom.** These rest on the CHOSEN dispersion model, its "
    "boundary conditions, small bubbles at equilibrium and the measure $\\psi$ with its 0.5 rule; they say nothing "
    "about the paper's Figs 18-20, which are not recomputed here.",
    d=BASE["dax_B"], xd=BASE["X_D_B"], xp=BASE["X_plug_B"], xw=BASE["X_wm_B"], psib=BASE["psi_B"],
    xda=BASE["X_D_A"], xpa=BASE["X_plug_A"], xwa=BASE["X_wm_A"], psia=BASE["psi_A"], wb=BASE["wratio_B"],
    wa=BASE["wratio_A"])
_ec = {rd: SOLV.case(replace(S.C0, reading=rd)).E() for rd in ("B", "A")}
_side = {rd: "above" if BASE[f"psi_noM_{rd}"] > 0.5 else "below" for rd in ("B", "A")}
say("The well-mixed conversion lies <<db:.4f>> (B) and <<da:.4f>> (A) below the dispersed one. The page computes "
    "two contributions. First, the dense phase carries the syngas at its solubility, $E = D_{ax}(\\varepsilon_L/m + "
    "\\varepsilon_{sb})$, <<eb:.3f>> $D_{ax}$ (B) and <<ea:.3f>> $D_{ax}$ (A) for CO: without the $1/m_i$, $\\psi$ "
    "is <<nb:.4f>> (B, <<sb>> 0.5) and <<na:.4f>> (A, <<sa>> 0.5). Second, $E_{CO}$ is <<rb:.3f>> (B) and <<ra:.3f>> "
    "(A) times $E_{H_2}$: with both at their mean, $\\psi$ is <<qb:.4f>> (B) and <<qa:.4f>> (A). No other cause is "
    "computed.", db=BASE["deficit_B"], da=BASE["deficit_A"], eb=BASE["Efac_CO_B"], ea=BASE["Efac_CO_A"],
    nb=BASE["psi_noM_B"], na=BASE["psi_noM_A"], sb=_side["B"], sa=_side["A"], rb=_ec["B"][0] / _ec["B"][1],
    ra=_ec["A"][0] / _ec["A"][1], qb=BASE["var_psi_equalE"], qa=BASE["var_psi_equalE_A"])
say("**With the rate as measured** ($a/3$) the dispersed, plug-flow and well-mixed conversions are <<xd:.4f>>, "
    "<<xp:.4f>> and <<xw:.4f>> (B, $\\psi$ = <<pb:.3f>>) and <<xda:.4f>>, <<xpa:.4f>> and <<xwa:.4f>> (A, $\\psi$ = "
    "<<pa:.3f>>). The verdict stays, but the well-mixed conversion lies only <<cb:.2f>> (B) and <<ca:.2f>> (A) points "
    "below the dispersed one, against <<c0b:.2f>> and <<c0a:.2f>> with the source's rate. The dissolved CO at the top is "
    "<<wb:.3f>> (B) and <<wa:.3f>> (A) of its value at the bottom, and without the $1/m_i$ $\\psi$ stays below 0.5 "
    "(<<nb:.3f>> and <<na:.3f>>).",
    xd=BASE["X_D_meas_B"], xp=BASE["X_plug_meas_B"], xw=BASE["X_wm_meas_B"], pb=BASE["psi_meas_B"],
    xda=BASE["X_D_meas_A"], xpa=BASE["X_plug_meas_A"], xwa=BASE["X_wm_meas_A"], pa=BASE["psi_meas_A"],
    cb=BASE["cost_points_meas_B"], ca=BASE["cost_points_meas_A"], c0b=BASE["cost_points_B"],
    c0a=BASE["cost_points_A"], wb=BASE["wratio_meas_B"], wa=BASE["wratio_meas_A"], nb=BASE["psi_noM_meas_B"],
    na=BASE["psi_noM_meas_A"])
assert max(BASE["psi_noM_meas_A"], BASE["psi_noM_meas_B"]) < 0.5

# %%
_t = time.time()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for rd, ls in (("B", "-"), ("A", "--")):
    cf = replace(S.C0, reading=rd)
    r = SOLV.fv_solve(cf, 400, SOLV.case(cf).dax)
    z, y, x = r["fv"].profile()
    ax[0].plot(z, x[:, 0], "C0" + ls, label=f"dense phase, eq. 16 ({rd})")
    ax[0].axhline(SOLV.well_mixed(cf)["x"][0], color="C1", ls=ls, label=f"well mixed ({rd})")
    dd = np.geomspace(1.0, 1000.0, 13)
    xw_, xp_ = SOLV.well_mixed(cf)["chi"], SOLV.plug(cf)
    ax[1].semilogx(dd, [S.psi_of(xp_, SOLV.fv_solve(cf, 400, d_)["chi"], xw_) for d_ in dd], "C0" + ls,
                   label=f"reading {rd} (n = 400)")
    ax[1].axvline(BASE[f"dax_half_{rd}"], color="C3", ls=ls)
    ax[1].axvline(BASE[f"dax_{rd}"], color="C2", ls=ls)
ax[0].set(xlabel="z [m]", ylabel="w_CO / c_in,CO", title="dissolved CO (n = 400 cells)")
ax[1].axhline(0.5, color="k", lw=0.8)
ax[1].set(xlabel="D_ax [m2/s]", ylabel="psi", title="psi against D_ax (green: eq. 16, red: psi = 0.5)")
for a_ in ax:
    a_.legend(fontsize=8)
plt.tight_layout()
plt.show()
TIMES["figure"] = time.time() - _t

# %% [markdown]
# ### R4: dispersion at the conversion midpoint, the velocity sweep, the alternatives and the range of Fig. 18 (pymrm)

# %%
say("$\\psi$ = 0.5 is reached at $D_{ax}$ = <<rb:.2f>> m²/s (B) and <<ra:.2f>> m²/s (A), <<qb:.2f>> and <<qa:.2f>> "
    "times the eq. 16 value (root by `find_roots` on $\\log_{10}D_{ax}$ in [0, 3]).",
    rb=BASE["dax_half_B"], ra=BASE["dax_half_A"], qb=BASE["dax_half_ratio_B"], qa=BASE["dax_half_ratio_A"])
_rows = []
for rd in ("B", "A"):
    for U in S.U_SWEEP[:3] + (0.35,) + S.U_SWEEP[3:]:
        tag = f"{rd}_U{int(round(U * 100)):03d}"
        _rows.append((rd, U, BASE[f"psi_{tag}"] if U != 0.35 else BASE[f"psi_{rd}"]))
display(pd.DataFrame(_rows, columns=["reading", "U [m/s]", "psi at eq. 16"]).pivot(index="U [m/s]",
                                                                                    columns="reading"))
say("Over the five sampled velocities from 0.20 to 0.40 m/s and both readings the largest $\\psi$ is <<m:.4f>>.", m=BASE["psi_U_max"])
display(pd.DataFrame({k: [BASE[f"var_psi_{k}"], BASE[f"var_psi_{k}_A"]] for k in S.VARIANTS},
                     index=["psi (B)", "psi (A)"]))
say("Under the alternatives (CHOSEN: $\\phi$ stoichiometric <<ps:.3f>> or 0, pore liquid in the dissolved "
    "inventory, $k_La$ halved or doubled; and $E_{CO} = E_{H_2}$ at their mean) the largest $\\psi$ is <<m:.4f>> (B) "
    "and <<ma:.4f>> (A). With SK's recipe at the reactor $\\psi$ is <<sb:.4f>> (B) and <<sa:.4f>> (A).",
    ps=BASE["phi_stoich"], m=BASE["var_psi_max"], ma=BASE["var_psi_max_A"], sb=BASE["psi_SK_B"],
    sa=BASE["psi_SK_A"])
say("With the large-bubble holdup of [44] (reading MK) the dispersed conversion at the test condition is <<xm:.4f>> and "
    "$\\psi$ is <<pm:.3f>>; over the four solids fractions of Fig. 18 at 0.35 m/s the largest $\\psi$ is <<mm:.3f>>. "
    "[44] use a contraction factor of <<ph:.3f>> for the same 5 % inerts (p. 285), where KS print -0.48; with it $\\psi$ "
    "is <<pp:.3f>> (B).", xm=BASE["X_D_MK"], pm=BASE["psi_MK"], mm=BASE["psi_U035_max_MK"], ph=S.MK_PHI,
    pp=BASE["psi_phi_MK"])

# %% [markdown]
# **The range of Fig. 18.** The headline refers to one test point. Fig. 18 spans $U$ from 0.12 to 0.40 m/s (the span the text of p. 99 gives; the
# $\varepsilon_s$ = 0.20 curve from 0.16 m/s, read from the figure and digitised in the reads CSV) and four solids
# fractions (p. 99); KS's design case is $U$ = 0.3 m/s at 35 vol.%
# solids (p. 101). Per curve and reading, a 7-point scan of $\psi(U)$ is followed by a `find_roots` search for crossings of $\psi$ = 0.5
# and a bounded maximisation around the largest scan value. The map uses Richardson on
# n = 800 and 1600; its value at the headline point is compared below with the page's pair.

# %%
_es = {f"{es:.2f}": f"es{int(round(es * 100)):03d}" for es in S.FIG18_CURVES}
display(pd.DataFrame([(es, rd, BASE[f"psi_U035_{t}_{rd}"], BASE[f"psi_Umax_{t}_{rd}"], BASE[f"U_psimax_{t}_{rd}"],
                       BASE[f"U_half_{t}_{rd}"]) for es, t in _es.items() for rd in ("B", "A")],
                     columns=["eps_s", "reading", "psi at U 0.35", "largest psi", "U of largest psi",
                              "U at psi = 0.5"]).set_index(["eps_s", "reading"]))
_flip = {rd: [es for es, t in _es.items() if BASE[f"psi_Umax_{t}_{rd}"] > 0.5] for rd in ("B", "A")}
_near = {rd: max((BASE[f"psi_Umax_{t}_{rd}"], es) for es, t in _es.items() if es not in _flip[rd])
         for rd in ("B", "A")}
for rd in ("B", "A"):     # one crossing, psi above 0.5 below it: the flip region is U below the root
    assert BASE[f"n_half_es020_{rd}"] == 1 and BASE[f"psi_Umax_es020_{rd}"] > 0.5
    assert len(_flip[rd]) == BASE[f"n_curves_flip_{rd}"]
say("At $U$ = 0.35 m/s the largest $\\psi$ over the four solids fractions is <<mb:.4f>> (B) and <<ma:.4f>> (A), at "
    "$\\varepsilon_s$ = 0.20. At the design case, $U$ = 0.30 m/s and $\\varepsilon_s$ = 0.35, $\\psi$ is <<db:.4f>> (B) "
    "and <<da:.4f>> (A). At low velocity and low solids the verdict flips: on the $\\varepsilon_s$ = 0.20 curve "
    "the root search found $\\psi$ = 0.5 at $U$ = <<ub:.4f>> m/s (B) and <<ua:.4f>> m/s (A). The dispersed conversion "
    "is nearer the well-mixed limit at the curve's first velocity, 0.16 m/s, where $\\psi$ = <<xb:.4f>> (B) and "
    "<<xa:.4f>> (A). The scan and refinement found $\\psi$ above 0.5 on the $\\varepsilon_s$ = <<fb>> (B) and <<fa>> (A) "
    "curves of Fig. 18. "
    "The nearest of the others is $\\varepsilon_s$ = <<nbe>> (B), largest $\\psi$ <<nbv:.5f>>, <<nbg:.1e>> short of 0.5, "
    "so the count of one curve sits at the edge of the CHOSEN 0.5 rule, and $\\varepsilon_s$ = <<nae>> (A), <<nav:.4f>>. The map's Richardson pair moves $\\psi$ at the headline point "
    "by <<dm:.1e>> (B) against the page's pair.",
    mb=BASE["psi_U035_max_B"], ma=BASE["psi_U035_max_A"], db=BASE["psi_design_B"], da=BASE["psi_design_A"],
    ub=BASE["U_half_es020_B"], ua=BASE["U_half_es020_A"], xb=BASE["psi_Umax_es020_B"],
    xa=BASE["psi_Umax_es020_A"], fb=", ".join(_flip["B"]), fa=", ".join(_flip["A"]), nbe=_near["B"][1],
    nbv=_near["B"][0], nbg=0.5 - _near["B"][0], nae=_near["A"][1], nav=_near["A"][0],
    dm=abs(BASE["psi_U035_es030_B"] - BASE["psi_B"]))
assert all(BASE[f"psi_U035_max_{rd}"] == BASE[f"psi_U035_es020_{rd}"] for rd in ("B", "A"))
assert BASE["U_psimax_es020_B"] == S.FIG18_CURVES[0.20][0] == BASE["U_psimax_es020_A"]
_fm = {rd: [es for es, t in _es.items() if BASE[f"psi_Umax_meas_{t}_{rd}"] > 0.5] for rd in ("B", "A")}
assert _fm == {"B": ["0.25", "0.30"], "A": ["0.25"]}
for rd in ("B", "A"):     # the largest psi of every curve sits at its first velocity: the flip region is below the root
    assert all(BASE[f"U_psimax_meas_{t}_{rd}"] == S.FIG18_CURVES[float(es)][0] for es, t in _es.items())
say("**With the rate as measured** the largest $\\psi$ at 0.35 m/s is <<mb:.3f>> (B) and <<ma:.3f>> (A), and at the design "
    "case $\\psi$ is <<db:.3f>> (B) and <<da:.3f>> (A). The reversal moves to other curves: $\\psi$ exceeds 0.5 below "
    "<<u25:.3f>> m/s at $\\varepsilon_s$ = 0.25 and below <<u30:.3f>> m/s at 0.30 (B), and below <<a25:.3f>> m/s at 0.25 "
    "(A). On the 0.20 curve it stays below 0.5 (at most <<x20:.3f>> for B and <<a20:.3f>> for A), as on the "
    "remaining curves.", mb=BASE["psi_U035_max_meas_B"], ma=BASE["psi_U035_max_meas_A"],
    db=BASE["psi_design_meas_B"], da=BASE["psi_design_meas_A"], u25=BASE["U_half_meas_es025_B"],
    u30=BASE["U_half_meas_es030_B"], a25=BASE["U_half_meas_es025_A"], x20=BASE["psi_Umax_meas_es020_B"],
    a20=BASE["psi_Umax_meas_es020_A"])

# %% [markdown]
# ### R5: a 0.38 m pilot column (CHOSEN hypothetical, pymrm)
#
# The same $H$, $U$ and $\varepsilon_s$ at $D_T$ = 0.38 m. Eq. 4 gives the same scale factor at both diameters
# ($d_b/D_T$ below its first threshold), so the holdups and $k_La$ are identical and the shift comes from
# backmixing alone, through eq. 16 at the smaller diameter.

# %%
say("At 0.38 m eq. 16 gives <<d:.4f>> m²/s and the conversion is <<x:.4f>>, <<s:.4f>> above the 7 m column "
    "(reading B). Under reading A it is <<xa:.4f>>, <<sa:.4f>> above, short of the 0.01 of C12: the whole gap "
    "between the plug-flow and the dispersed conversion of the 7 m column is <<ga:.4f>> there (<<gb:.4f>> under B). "
    "C12 holds for reading B only.", d=BASE["pilot_dax"], x=BASE["pilot_X"], s=BASE["pilot_shift"],
    xa=BASE["pilot_X_A"], sa=BASE["pilot_shift_A"], ga=BASE["pilot_gap_A"], gb=BASE["pilot_gap"])
assert BASE["pilot_shift_A"] < 0.01 <= BASE["pilot_shift"]
say("With the rate as measured the shift is <<mb:.4f>> (B) and <<ma:.4f>> (A). The equal holdups are a property of eq. 4: "
    "the relation of [44] depends on the diameter below 1 m ($\\varepsilon_b$ = <<e38:.3f>> at 0.38 m and <<e7:.3f>> at "
    "7 m), and with it the shift is <<mk:.4f>> with the source's rate.", mb=BASE["pilot_shift_meas_B"],
    ma=BASE["pilot_shift_meas_A"], e38=BASE["eb_pilot_MK"], e7=BASE["eb_MK"], mk=BASE["pilot_shift_MK"])
print(f"d_b/D_T at 0.38 m: {SOLV.case(replace(S.C0, D_T=S.PILOT_DT)).h['db'] / S.PILOT_DT:.4f}; "
      f"eps_b difference to 7 m: {max(BASE['pilot_eb_diff'], BASE['pilot_eb_diff_A']):.1e} (A and B)")

# %% [markdown]
# ## Validation
#
# - **V1 zero order (identity).** With $R = R(\text{feed})$ the conversion is $3\rho_{cat}R_0H/(U\sum c_{in})$ for
#   every $D_{ax}$ and every $n$; it holds for any conservative model of the class and tests the assembly.
# - **V2 linear surrogate.** $\phi = 0$, $R = k\,p_{CO}$: the CO equations are linear and decouple; pymrm against the
#   eigenmode solution.
# - **V3 nonlinear.** pymrm against scipy `solve_bvp` (tol 1e-9) at the test condition, both readings. The two
#   routes share the closures and the kinetics functions of `Case` (and solve_bvp starts from the pymrm profile at
#   n = 400); the discretisation, the boundary treatment and the solver are separate. The check table's dispersed
#   rows are met through this route (see the check-value lines of the implementation).
# - **V4 limits.** pymrm at $D_{ax}$ = 1e4 against the well-mixed route; pymrm at
#   $E = 0$ against the plug-flow IVP.
# - **V5 orders and balance.** Observed orders on the ladder n = 50 to 3200 (first-order upwind), and the syngas
#   balance of every solve on that ladder (an identity of the conservative scheme).

# %%
say("Zero order: relative deviation at most 1e-10 (here <<z:.1e>>) over three $D_{ax}$ and seven grids. Linear "
    "surrogate: pymrm Richardson <<lr:.7f>> against the eigenmode <<le:.7f>> (gap at most 1e-7, here <<lg:.1e>>). "
    "solve_bvp: gap at most 1e-7 (here <<bg:.1e>>, largest over A and B). Well-mixed limit: gap <<wg:.1e>> at "
    "$D_{ax}$ = 1e4 (B). Plug limit: gap at most 1e-6 (here <<pg:.1e>>). Observed orders: <<o1:.4f>> to <<o2:.4f>> "
    "over the four finest triples of three quantities; balance at most 1e-12 (here <<bal:.1e>>), the finest grid "
    "difference <<fd:.1e>>.",
    z=BASE["zero_dev"], lr=BASE["lin_rich_ks"], le=BASE["lin_exact_ks"], lg=BASE["lin_gap"],
    bg=BASE["bvp_gap_max"], wg=BASE["wm_route_gap"], pg=BASE["plug_gap_max"], o1=BASE["orders_min"],
    o2=BASE["orders_max"], bal=BASE["balance_max"], fd=BASE["finest_diff_min"])

# %% [markdown]
# ### Claims

# %%
def bnd(name, lo=None, hi=None, basis="chosen", note="", structural=False):
    claims.bound(name, BASE[name], min=lo, max=hi, basis=basis, note=note, structural=structural)


bnd("dax_7m", 9.5, 10.5, note="C1: half a unit of the printed 10 (p. 95)")
bnd("DF", 0.425, 0.435, note="C2: half a unit of the printed 0.43 (p. 91)")
bnd("sk_dax_10m", 3.5, 4.5, note="C3: half a unit of SK's printed 4 (p. 67)")
bnd("rms_gap", 0.03, note="C4: reading B scores better on Fig. 18 by at least 0.03 rms")
bnd("psi_max_AB", hi=0.5, note="C5: psi below 0.5 for A and B")
bnd("deficit_min_AB", 0.01, note="C6: well-mixed deficit of at least one point for A and B, with the source's rate")
bnd("wratio_max_AB", hi=0.75, note="C7: dissolved CO top/bottom at most 0.75 for A and B, with the source's rate")
bnd("dax_half_ratio_min", 2.0, note="C8: psi = 0.5 needs more than twice eq. 16, A and B")
bnd("psi_U_max", hi=0.45, note="C9: U 0.20-0.40, A and B")
bnd("var_psi_max", hi=0.45, note="C10: the six alternatives (B)")
bnd("var_psi_max_A", hi=0.45, note="C10: the six alternatives (A)")
bnd("psi_SK_max_AB", hi=0.1, note="C11: SK recipe at the reactor, A and B")
bnd("pilot_shift", 0.01, note="C12: 0.38 m pilot minus 7 m, B, with the source's rate (fails under A: pilot_shift_A)")
bnd("psi_U035_max_AB", hi=0.45, note="C19: psi at U 0.35 on every Fig. 18 solids fraction, A and B")
bnd("psi_U035_max_meas_AB", hi=0.5,
    note="C20: the verdict with the rate as measured, U 0.35 on every Fig. 18 solids fraction, A and B")
bnd("zero_dev", hi=1e-10, basis="identity", note="C13: zero-order identity, 3 D_ax x 7 grids")
bnd("lin_gap", hi=1e-7, basis="tolerance", note="C14: pymrm Richardson against the eigenmode form")
bnd("bvp_gap_max", hi=1e-7, basis="tolerance", note="C15: pymrm Richardson against solve_bvp tol 1e-9")
bnd("orders_min", 0.95, 1.05, basis="theory", note="C16: first-order upwind, four finest triples")
bnd("orders_max", 0.95, 1.05, basis="theory", note="C16: first-order upwind, four finest triples")
bnd("order_companion", 1e3, basis="theory", note="finest grid difference over the round-off (largest balance)")
bnd("balance_max", hi=1e-12, basis="identity", note="C17: syngas balance of every ladder solve")
bnd("wm_route_gap", hi=5e-4, basis="theory", note="C18: D_ax 1e4 against the well-mixed route, first order in 1/D_ax")
bnd("plug_gap_max", hi=1e-6, basis="tolerance", note="V4: E = 0 against the plug IVP (stop rule)")
for n_ in ("dax_10m", "recipe_ratio_10m", "sk_dax_A", "sk_dax_B", "Efac_CO_A", "Efac_CO_B", "Pe_CO_A", "Pe_CO_B",
           "rms_A", "rms_B", "maxabs_A", "maxabs_B", "wm_es030_U012_A", "wm_es030_U012_B", "wm_es030_U040_A",
           "wm_es030_U040_B", "X_wm_A", "X_wm_B", "X_plug_A", "X_plug_B", "X_D_A", "X_D_B", "dax_A", "dax_B",
           "psi_A", "psi_B", "deficit_A", "deficit_B", "wratio_A", "wratio_B", "dax_half_A", "dax_half_B",
           "dax_half_ratio_A", "dax_half_ratio_B", "psi_SK_A", "psi_SK_B", "pilot_dax", "pilot_X", "phi_stoich",
           "lin_rich_ks", "lin_exact_ks", "pitch_N6000", "tube_frac_N6000", "asf_c10_c5",
           "psi_noM_A", "psi_noM_B", "var_psi_equalE", "var_psi_equalE_A", "pilot_X_A", "pilot_shift_A",
           "psi_design_A", "psi_design_B", "psi_U035_max_A", "psi_U035_max_B", "U_half_es020_A", "U_half_es020_B",
           "psi_Umax_es020_A", "psi_Umax_es020_B", "psi_Umax_es025_B", "psi_Umax_es025_A",
           "dax_3p2m", "sk_fig15_dax", "rms_MK", "double_a_gain", "double_a_gain_meas", "cost_points_A",
           "cost_points_B", "psi_MK", "X_D_MK", "psi_U035_max_MK", "psi_phi_MK", "pilot_shift_MK",
           *(f"{k_}_meas_{rd_}" for k_ in ("X_D", "X_plug", "X_wm", "psi", "cost_points", "wratio", "psi_noM",
                                          "pilot_shift", "psi_design", "psi_U035_max") for rd_ in ("A", "B")),
           "U_half_meas_es025_A", "U_half_meas_es025_B", "U_half_meas_es030_B", "psi_Umax_meas_es020_A",
           "psi_Umax_meas_es020_B"):
    claims.value(n_, BASE[n_], rtol=1e-6)
for rd_ in ("A", "B"):
    claims.exact(f"n_curves_flip_{rd_}", BASE[f"n_curves_flip_{rd_}"],
                 note=f"Fig. 18 curves with psi above 0.5 somewhere in their U range ({rd_})")
claims.exact("n_points", BASE["n_points"], structural=True, note="the scoring set: 20 of the 27 reads")
_marg = [("C1", min(BASE["dax_7m"] - 9.5, 10.5 - BASE["dax_7m"])), ("C2", min(BASE["DF"] - 0.425, 0.435 - BASE["DF"])),
         ("C3", min(BASE["sk_dax_10m"] - 3.5, 4.5 - BASE["sk_dax_10m"])), ("C4", BASE["rms_gap"] - 0.03),
         ("C5", 0.5 - BASE["psi_max_AB"]), ("C6", BASE["deficit_min_AB"] - 0.01),
         ("C7", 0.75 - BASE["wratio_max_AB"]), ("C8", BASE["dax_half_ratio_min"] - 2.0),
         ("C9", 0.45 - BASE["psi_U_max"]), ("C10", 0.45 - BASE["var_psi_max"]),
         ("C11", 0.1 - BASE["psi_SK_max_AB"]), ("C11 (A only)", 0.1 - BASE["psi_SK_A"]),
         ("C12", BASE["pilot_shift"] - 0.01)]
_marg.append(("C19", 0.45 - BASE["psi_U035_max_AB"]))
print("verdict margins: " + "; ".join(f"{k} {v:.4g}" for k, v in _marg))
assert all(v > 0 for _, v in _marg)
_psiU = {rd: max([BASE[f"psi_{rd}"]] + [BASE[f"psi_{rd}_U{int(round(U * 100)):03d}"] for U in S.U_SWEEP])
         for rd in ("A", "B")}
_sfx = {"A": "_A", "B": ""}
VERDICTS = {   # verdict: (the value per reading, the test)
    "C5": ({rd: BASE[f"psi_{rd}"] for rd in "AB"}, lambda v: v < 0.5),
    "C6": ({rd: BASE[f"deficit_{rd}"] for rd in "AB"}, lambda v: v >= 0.01),
    "C7": ({rd: BASE[f"wratio_{rd}"] for rd in "AB"}, lambda v: v <= 0.75),
    "C8": ({rd: BASE[f"dax_half_ratio_{rd}"] for rd in "AB"}, lambda v: v >= 2.0),
    "C9": (_psiU, lambda v: v <= 0.45),
    "C10": ({rd: BASE[f"var_psi_max{_sfx[rd]}"] for rd in "AB"}, lambda v: v <= 0.45),
    "C11": ({rd: BASE[f"psi_SK_{rd}"] for rd in "AB"}, lambda v: v <= 0.1),
    "C12": ({rd: BASE[f"pilot_shift{_sfx[rd]}"] for rd in "AB"}, lambda v: v >= 0.01),
    "C19": ({rd: BASE[f"psi_U035_max_{rd}"] for rd in "AB"}, lambda v: v <= 0.45)}
_both = [k for k, (v, t) in VERDICTS.items() if t(v["A"]) and t(v["B"])]
_bonly = [k for k, (v, t) in VERDICTS.items() if t(v["B"]) and not t(v["A"])]
assert len(_both) + len(_bonly) == len(VERDICTS), "a verdict fails under reading B"
print(f"Hold under both readings: {', '.join(_both)}. Hold under reading B only: "
      + ", ".join(f"{k} (A: {VERDICTS[k][0]['A']:.4f})" for k in _bonly) + ".")
_meas = {"C5": "psi", "C6": "cost_points", "C7": "wratio", "C12": "pilot_shift", "C19": "psi_U035_max"}
_mv = {k: {rd: BASE[f"{q}_meas_{rd}"] / (100.0 if k == "C6" else 1.0) for rd in "BA"} for k, q in _meas.items()}
_mh = [k for k, v in _mv.items() if all(VERDICTS[k][1](v[rd]) for rd in "BA")]
_mf = [k for k, v in _mv.items() if not any(VERDICTS[k][1](v[rd]) for rd in "BA")]
assert len(_mh) + len(_mf) == len(_mv)
print(f"With the rate as measured, of {', '.join(_mv)}: hold under both readings {', '.join(_mh)}; fail under both "
      + ", ".join(f"{k} ({_mv[k]['B']:.4f}, {_mv[k]['A']:.4f})" for k in _mf) + ".")

# %% [markdown]
# ### The break table
#
# Each row injects one defect through a configuration field, everywhere that field enters, and reruns the studies
# that read it. A row that applies a defect to one route only says so in its label. Of R4's map of Fig. 18, the
# points at 0.35 m/s and at the design case are rerun by the three rows that change the dispersion (eq. 15, the
# $D_T$ exponent, $E_i$ without $1/m_i$), and the scan of the curves only by the eq. 15 row; the other rows keep
# their baseline values, so they test nothing of the map. The results with the rate as measured are rerun by the
# row that converts it with a wrong usage ratio and, except the scan of the curves, by the $D_T$ exponent row, which also
# reruns $\psi$ with the holdup and the contraction factor of [44].

# %%
ROWS = [  # (label, configuration, studies that read the field)
    ("eq. 15 with nu_L = mu_L/rho_L of Table 1", replace(S.C0, nu_table=True), "dispersion_map"),
    ("syngas density 7.51 kg/m3 (ideal gas) in eqs 9 and 11", replace(S.C0, rho_ideal=True), "all"),
    ("SK recipe with DF of eq. 11 in V_b", replace(S.C0, sk_df=True), "sk_recipe"),
    ("Fig. 18 score: both readings computed as A", replace(S.C0, score_as="A"), "score"),
    ("eqs 16 and SK with D_T squared (dimensional slip)", replace(S.C0, dax_dt_pow=2.0), "dispersion_meas"),
    ("rate as measured: a/2.5 for a/3 (H2/CO usage 1.5)", replace(S.C0, meas_fac=1 / 2.5), "measured"),
    ("b x 10 in eq. 19 (zero-order regime)", replace(S.C0, b_fac=10.0), "all"),
    ("E_i without 1/m_i, every route", replace(S.C0, e_no_m="all"), "dispersion"),
    ("pilot column with the 7 m D_ax", replace(S.C0, pilot_dax_7m=True), "pilot"),
    ("pymrm route only: H2 consumed 1.9 per CO", replace(S.C0, nu_h2_fv=1.9), "pymrm"),
    ("pymrm route only: E_i without 1/m_i", replace(S.C0, e_no_m="pymrm"), "pymrm"),
    ("pymrm route only: central face values", replace(S.C0, central=True), "pymrm"),
    ("well-mixed route only: small-bubble outflow dropped", replace(S.C0, drop_udf_wm=True), "well_mixed"),
    ("plug-flow route only: contraction dropped", replace(S.C0, plug_phi0=True), "plug"),
    ("chain growth 0.8 for the printed 0.9", replace(S.C0, asf_alpha=0.8), "algebra"),
    ("2700 tubes for the printed 6000", replace(S.C0, tubes_N=2700.0), "algebra"),
    ("water counted as liquid in the stoichiometric phi", replace(S.C0, phi_water_liquid=True), "stoich_phi"),
]
_t = time.time()
claims.define_rows([r_ for r_, _, _ in ROWS])
BREAK, T_ROW = [], {}
for row, cfg, which in ROWS:
    _tr = time.time()
    Mb, _ = S.run_all(P, cfg, FIG18, only=set(S.STUDY_SETS[which]))
    Mb = S.derived({**BASE, **Mb})
    for name in claims.metrics:
        x_ = Mb.get(name, None)
        if x_ is None or not np.isfinite(x_):
            continue
        BREAK.append((row, name, claims.breaks(row, name, x_)))
    T_ROW[row] = time.time() - _tr
TIMES["break table"] = time.time() - _t

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
print(f"{'injected defect':<56} {'claims failed':>13}")
for r_, _, _ in ROWS:
    print(f"{r_[:56]:<56} {sum(by_row.get(r_, [])):13d}   (here {T_ROW[r_]:.1f} s)")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}")
print(f"\nrun time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That Figs 18-20 or the conversions of [44] are wrong by the deficit. That the rate
# law holds at 3 MPa, twice the highest pressure at which it was measured. Anything about the catalyst distribution, solids gradients
# or temperature. That the dispersion model is the paper's: it is CHOSEN from the paper's statements. That SK computed
# their 4 m2/s with eqs 3-7. Generality beyond Table 1, the velocities and solids fractions of R4 (the range of
# Fig. 18 and the design case) and the one pilot point. The effective Péclet number as a criterion: it is shown for orientation only.

# %% [markdown]
# ## What pymrm adds
#
# R1 and R2, and the well-mixed and plug-flow limits, are algebra and scipy (numpy, solve_ivp, root); pymrm adds
# nothing there. pymrm solves the dispersed two-phase reactor (R3-R5): a contracting large-bubble gas written as a
# molar flux with a constant upwind operator, and a dense phase per species with a Danckwerts inlet, in one Newton
# system on an `(n, 2, 2)` layout with a `NumJac` block per cell, plus the cell ladder (`checks.observed_orders`) and
# the $\psi = 0.5$ root (`checks.find_roots`). The paper computes no reactor at finite dispersion; the page's
# finite-dispersion results rest on the CHOSEN model. `F2.3` models [44] with a well-mixed dense phase; this page tests
# that assumption at the source's $D_{ax}$ and adds the pilot shift. `F2.1`: Deckwer's liquid dispersion without FT
# kinetics.

# %% [markdown]
# ## Reuse
#
# - Change the case through `M.Config` in a new cell (reading, $U$, $\varepsilon_s$, $D_T$, $\phi$, $k_La$ factor, dissolved
#   inventory), for example `M.Case(P, M.Config(U=0.25, eps_s=0.33, D_T=5.0))`. The reactor takes $U$ and $D_T$ from `Config`, not
#   from the rows `U_test` and `D_T` of the printed numbers. For another printed number pass a changed copy, for example
#   `M.Case(dict(P, H=20.0), M.Config())`. Do not edit the CSV: the notebook compares its results with stored values and stops.
#   `rho_G`, `nu_L`, `phi`, `m_CO`, `m_H2` and the diffusivities do not follow `P`, `T`, `inerts` or `H2_CO`: change them
#   together. The rows `mu_L`, `rho_L` and `rho_SK` do not enter the reactor; eq. 15 uses `nu_L`.
# - `M.DispersedFV(case, n, dax)` accepts a nonnegative dispersion coefficient. For a small `dax` at high conversion start
#   Newton from the solution at 10 m²/s (`fv10 = M.DispersedFV(case, n, 10.0)`, the same `n`, solved from
#   `fv10.guess_well_mixed(M.well_mixed(case))`; then `fv.solve(fv10.u)`), not from the well-mixed state: from there it can fail or
#   reach a root with negative concentrations, and `solve` raises. `M.plug_ivp(case)` gives the plug-flow limit directly.
# - Stay inside the ranges of the closures: $U$ above about 0.1 m/s, where KS find the small-bubble holdup approximately
#   constant (p. 87); $U - U_{df}$ between about 0.05 and 0.5 m/s, where their Fig. 10 (p. 88) compares the closures with data;
#   and $\varepsilon_s$ between 0.16 and 0.36, where they find the large-bubble holdup practically independent of
#   $\varepsilon_s$ (p. 87). These data are for air in columns of 0.10 to 0.38 m, and the data on pressure (Fig. 11, p. 90) end at
#   1.2 MPa: a column of several metres at 3 MPa, as on this page, is an extrapolation.
# - The code gives no warning outside these ranges. Above $\varepsilon_s$ = 0.386 `M.Case` stops with a `ValueError` (negative
#   small-bubble holdup of eq. 9). Below $U_{df}$ there is no solution: `M.Case` stops with a `TypeError` or, when $U$ is a
#   NumPy number, gives `nan`; then `M.plug_ivp` returns `nan` and `M.well_mixed` raises.
# - For a design with this catalyst use the rate as measured, `M.Config(a_fac=M.MEASURED)`: the default is three times the
#   measured activity, and 3 MPa is twice the highest pressure of the measurements. The default reading B leaves out the paper's
#   gas-density correction of the large bubbles, and KS write that their model must be modified for high-pressure operation
#   (p. 89). Compute a design also with `M.Config(a_fac=M.MEASURED, reading="A")`: at the test condition the conversion is 0.268
#   with B and 0.188 with A.
# - The large-bubble flux formulation and per-species Danckwerts conditions are reusable in two-class bubble-column
#   models with plug-flow large bubbles and a dispersed, reacting slurry under the same boundary assumptions.
# - Related: `F2.3` (the well-mixed slurry reactor with Maretto-Krishna closures), `F2.1` (Deckwer's
#   liquid-dispersion model), `F2.2` and `F1.4` (two-class gas holdup), `C2.7` (FT kinetics), `D3.7` (the fixed-bed
#   alternative).

# %%
# Numbers stated in the opening, each checked against its claim.
for lit_, name_ in (("10", "dax_7m"), ("0.73", "X_D_B"), ("0.76", "X_plug_B"), ("0.68", "X_wm_B"),
                    ("0.268", "X_D_meas_B"), ("0.269", "X_plug_meas_B"), ("0.264", "X_wm_meas_B"),
                    ("0.4", "cost_points_meas_B"), ("5.6", "cost_points_B"), ("0.54", "X_D_A"), ("0.55", "X_plug_A"),
                    ("0.52", "X_wm_A"), ("2.6", "cost_points_A"), ("0.188", "X_D_meas_A")):
    claims.says(lit_, name_)

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

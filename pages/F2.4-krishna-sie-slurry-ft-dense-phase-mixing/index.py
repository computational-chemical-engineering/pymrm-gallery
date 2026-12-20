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
# title: "Krishna and Sie (2000): the dense phase of a 7 m Fischer-Tropsch slurry column is closer to plug flow than to well mixed"
# description: "Krishna and Sie justify the well-mixed slurry of their Fischer-Tropsch bubble column model by a liquid dispersion coefficient of 10 m2/s. Their correlations reproduce that number. With the large bubbles in plug flow and the dense phase dispersed at that value, a two-phase model chosen by this page and solved in pymrm gives a syngas conversion closer to the plug-flow limit than to the well-mixed one, under both readings of the rise velocity at pressure."
# categories: [sec:F, struct:S7, tier:T1, data:tier6]
# date: 2026-12-20
# ---
#
# # Krishna and Sie (2000): is the dense phase of the 7 m slurry column well mixed?
#
# **Catalog ID:** `F2.4` · **Structures:** `S7` · **Tier:** T1
#
# Krishna and Sie (2000) design a commercial Fischer-Tropsch slurry bubble column (7 m diameter, 30 m dispersion
# height) from cold-flow correlations, and model it with large bubbles in plug flow over a well-mixed dense phase
# (their Fig. 17, a model of Maretto and Krishna). They justify the well-mixed dense phase by one number: their
# eqs 15-16 give a liquid axial dispersion coefficient of 10 m²/s at the design condition. This page recomputes the
# printed numbers, then inserts that dispersion coefficient into a two-phase dispersion model built from the paper's
# own correlations and asks whether it gives the well-mixed conversion.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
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
# for the 7 m reactor at the design velocity:
#
# > "Eqs. (15) and (16) yield an estimate of D<sub>ax,L</sub> = 10 m²/s, suggesting that the “dense” phase can be
# > considered to be well-mixed." (KS p. 95)
#
# Section 5 then reports conversions computed with the well-mixed dense phase of Fig. 17 ([44], Maretto and
# Krishna, cited and not consulted). Sie and Krishna (1999, SK) give a second recipe, $D_{ax} = 0.25\,V_b D_T$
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
# | (9), (1) | $\varepsilon_{df} = \varepsilon_{df,0}(\rho_G/\rho_{G,ref})^{0.48}(1 - 0.7\varepsilon_s/\varepsilon_{df,0})$; $V_{small} = V_{small,0}(1 + 0.8\varepsilon_s/V_{small,0})$; $U_{df} = V_{small}\varepsilon_{df}$ | `edf`, `vs`, `udf` |
# | (6), (5), (4) | $d_b = \gamma(U - U_{df})^\delta$; $AF = \alpha + \beta(U - U_{df})$; $SF$ from $d_b/D_T$ | `db`, `af`, `sf` |
# | (3) or (10), (11) | $V_b = 0.71\sqrt{g d_b}\,SF\,AF\,(DF)$, $DF = \sqrt{1.29/\rho_G}$ | `vb`, `df` |
# | (2), (12) | $\varepsilon_b = (U - U_{df})/V_b$; $\varepsilon = \varepsilon_b + \varepsilon_{df}(1 - \varepsilon_b)$ | `eb`, `e` |
# | (14) | $k_La/\varepsilon_b = 0.5\sqrt{D_L/D_{L,ref}}$; $K_i = (k_La)_i/m_i$ | `K` |
# | (15), (16) | $V_L(0) = 0.2(gD_T)^{1/2}(U^3/g\nu_L)^{1/8}$; $D_{ax,L} = 0.31\,V_L(0)\,D_T$ | `dax_eq16` |
# | (17)-(19) | $-R_{CO} = a\,p_H p_{CO}/(1 + b\,p_{CO})^2$, $a$ and $b$ Arrhenius forms about 493.15 K | `rate` |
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
# $\chi = 1 - [\sum_i F_i(H) + U_{df}\sum_i w_i(H)]/(U\sum_i c_{in,i})$. $D_{ax}$ is constant along $z$, evaluated at
# the inlet $U$ (CHOSEN). The dense phase carries dissolved syngas at $c_G/m_i$ per unit liquid volume, so its
# dispersion acts on the gas balance only through $E_i$, a fraction of $D_{ax}$.
#
# **Limits.** $E \to \infty$: the well-mixed dense phase of Fig. 17. $E = 0$: a plug-flow dense phase.
# **Mixing measure (CHOSEN, fixed before the run):** $\psi = (\chi_{plug} - \chi_D)/(\chi_{plug} - \chi_{wm})$; $\psi = 1$
# is the well-mixed conversion and $\psi = 0$ the plug-flow one; "closer to plug flow than to well mixed" means
# $\psi < 0.5$.

# %% [markdown]
# ## Parameters and assumptions
#
# Every printed number used is read, as printed, from `data/krishna-sie-2000-printed-numbers.csv` (table below).
#
# - **Readings of the rise velocity at pressure.** KS write that eqs 10-11 "can be introduced into the Eqs.
#   (1)–(7)" (p. 91): reading A uses eq. 10 with $DF$ of eq. 11; reading B uses eq. 3 ($DF = 1$). Which one [44]
#   used is not stated. Reading B is the baseline (CHOSEN: it scores better against the Fig. 18 curves, R2), and A
#   is shown beside it everywhere. No headline verdict depends on the choice.
# - **CHOSEN:** the dispersion model and its boundary conditions above; small bubbles at equilibrium with the liquid;
#   no liquid throughflow; external liquid only in $E_i$ (the pore liquid is an alternative of C10); the contraction
#   on the large bubbles with $\chi_b$ their molar syngas conversion; $R$ = 8.314 J/(mol K), $g$ = 9.81 m/s², feed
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
# - `data/krishna-sie-2000-printed-numbers.csv`: Table 1, the constants of eqs 1-19, the text values (7 kg/m³, 0.43,
#   10 m²/s, phi, 5 % inerts) and SK's recipe and "4 m2/s", as strings, each with its page.
# - `data/krishna-sie-2000-fig18-reads.csv`: points of Fig. 18 (simulation results of [44]) digitised at 300 dpi,
#   about 0.002 in $\chi$ (sidecar). They only score the two readings of the rise velocity (R2); no headline result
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
# Reported values are Richardson extrapolations of the first-order solutions at n = 1600 and 3200 (CHOSEN in the plan,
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
print(f"pymrm Richardson against the page's solve_bvp route at the {CVINFO['fv_vs_bvp_n']} dispersed check points: "
      f"largest gap {CVINFO['fv_vs_bvp_max']:.1e}")
print(f"Newton: {len(SOLV.its)} solves, iterations {min(SOLV.its)} to {max(SOLV.its)}, restarts {SOLV.restarts}")
assert SOLV.restarts == 0, "a baseline solve needed a restart"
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
    "1.29 kg/m³ and $\\varepsilon_s$ = 0.36 (the conditions of SK's Fig. 15; SK do not say how they computed it) gives "
    "<<sk:.4f>> m²/s (printed \"4 m2/s\", p. 67). At that column and velocity eq. 16 gives <<d10:.2f>> m²/s: the two "
    "recipes of the same authors differ <<rr:.2f>>-fold. At the reactor the SK recipe gives <<skb:.2f>> m²/s (B) and "
    "<<ska:.2f>> m²/s (A).",
    d=BASE["dax_7m"], df=BASE["DF"], sk=BASE["sk_dax_10m"], d10=BASE["dax_10m"], rr=BASE["recipe_ratio_10m"],
    skb=BASE["sk_dax_B"], ska=BASE["sk_dax_A"])
say("At the test condition the dense phase disperses CO with $E_{CO}$ = <<eb:.3f>> $D_{ax}$ (B) and <<ea:.3f>> "
    "$D_{ax}$ (A), an effective Péclet number $(U - U_{df})H/E_{CO}$ of <<pb:.2f>> (B) and <<pa:.2f>> (A), for "
    "orientation only.", eb=BASE["Efac_CO_B"], ea=BASE["Efac_CO_A"], pb=BASE["Pe_CO_B"], pa=BASE["Pe_CO_A"])
display(pd.DataFrame({rd: {"V_b [m/s]": BASE[f"vb_{rd}"], "eps_b": BASE[f"eb_{rd}"], "eps": BASE[f"e_{rd}"],
                           "K_CO [1/s]": BASE[f"K_CO_{rd}"], "rho_cat [kg/m3]": BASE[f"cat_{rd}"]}
                      for rd in ("B", "A")}))

# %% [markdown]
# ### R2: the two readings scored against Fig. 18 (well-mixed model, scipy)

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

# %% [markdown]
# ### R3: the headline (pymrm)

# %%
say("**At $U$ = 0.35 m/s and $\\varepsilon_s$ = 0.30, with the large bubbles in plug flow and the dense phase "
    "dispersed at the eq. 16 value (<<d:.2f>> m²/s), the syngas conversion is <<xd:.4f>>, closer to the plug-flow "
    "<<xp:.4f>> than to the well-mixed <<xw:.4f>> ($\\psi$ = <<psib:.4f>>; reading B). Under reading A: "
    "<<xda:.4f>>, <<xpa:.4f>> and <<xwa:.4f>> ($\\psi$ = <<psia:.4f>>). The dissolved CO at the top is "
    "<<wb:.3f>> (B) and <<wa:.3f>> (A) of its value at the bottom.** These rest on the CHOSEN dispersion model, its "
    "boundary conditions, small bubbles at equilibrium and the measure $\\psi$ with its 0.5 rule; they say nothing "
    "about the paper's Figs 18-20, which are not recomputed here.",
    d=BASE["dax_B"], xd=BASE["X_D_B"], xp=BASE["X_plug_B"], xw=BASE["X_wm_B"], psib=BASE["psi_B"],
    xda=BASE["X_D_A"], xpa=BASE["X_plug_A"], xwa=BASE["X_wm_A"], psia=BASE["psi_A"], wb=BASE["wratio_B"],
    wa=BASE["wratio_A"])
say("The well-mixed conversion lies <<db:.4f>> (B) and <<da:.4f>> (A) below the dispersed one. The cause is "
    "the computed one only: the dense phase carries the syngas at its solubility, $E = D_{ax}(\\varepsilon_L/m + "
    "\\varepsilon_{sb})$.", db=BASE["deficit_B"], da=BASE["deficit_A"])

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
# ### R4: how much dispersion the well-mixed conversion needs, the velocity sweep and the CHOSEN alternatives (pymrm)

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
say("Over $U$ from 0.20 to 0.40 m/s and both readings the largest $\\psi$ is <<m:.4f>>.", m=BASE["psi_U_max"])
display(pd.DataFrame({k: [BASE[f"var_psi_{k}"]] for k in S.VARIANTS}, index=["psi (B)"]))
say("Under the CHOSEN alternatives ($\\phi$ stoichiometric <<ps:.3f>> or 0, pore liquid in the dissolved "
    "inventory, $k_La$ halved or doubled) the largest $\\psi$ is <<m:.4f>>. With SK's recipe at the reactor "
    "$\\psi$ is <<sb:.4f>> (B) and <<sa:.4f>> (A).",
    ps=BASE["phi_stoich"], m=BASE["var_psi_max"], sb=BASE["psi_SK_B"], sa=BASE["psi_SK_A"])

# %% [markdown]
# ### R5: a 0.38 m pilot column (CHOSEN hypothetical, pymrm)
#
# The same $H$, $U$ and $\varepsilon_s$ at $D_T$ = 0.38 m. Eq. 4 gives the same scale factor at both diameters
# ($d_b/D_T$ below its first threshold), so the holdups and $k_La$ are identical and the shift comes from
# backmixing alone, through eq. 16 at the smaller diameter.

# %%
say("At 0.38 m eq. 16 gives <<d:.4f>> m²/s and the conversion is <<x:.4f>>, <<s:.4f>> above the 7 m column "
    "(reading B).", d=BASE["pilot_dax"], x=BASE["pilot_X"], s=BASE["pilot_shift"])
print(f"d_b/D_T at 0.38 m: {SOLV.case(replace(S.C0, D_T=S.PILOT_DT)).h['db'] / S.PILOT_DT:.4f}; "
      f"eps_b difference to 7 m: {BASE['pilot_eb_diff']:.1e}")

# %% [markdown]
# ## Validation
#
# - **V1 zero order (identity).** With $R = R(\text{feed})$ the conversion is $3\rho_{cat}R_0H/(U\sum c_{in})$ for
#   every $D_{ax}$ and every $n$; it holds for any conservative model of the class and tests the assembly.
# - **V2 linear surrogate.** $\phi = 0$, $R = k\,p_{CO}$: the CO equations are linear and decouple; pymrm against the
#   eigenmode solution.
# - **V3 nonlinear.** pymrm against scipy `solve_bvp` (tol 1e-9) at the test condition, both readings.
# - **V4 limits.** pymrm at $D_{ax}$ = 1e4 against the well-mixed route (first order in $1/D_{ax}$); pymrm at
#   $E = 0$ against the plug-flow IVP.
# - **V5 orders and balance.** Observed orders on the ladder n = 50 to 3200 (first-order upwind), and the syngas
#   balance of every solve (an identity of the conservative scheme).

# %%
say("Zero order: largest relative deviation <<z:.1e>> over three $D_{ax}$ and seven grids. Linear surrogate: "
    "pymrm Richardson <<lr:.9f>> against the eigenmode <<le:.9f>> (gap <<lg:.1e>>). solve_bvp: gap <<bg:.1e>> "
    "(largest over A and B). Well-mixed limit: gap <<wg:.1e>> at $D_{ax}$ = 1e4 (B). Plug limit: gap <<pg:.1e>>. "
    "Observed orders: <<o1:.4f>> to <<o2:.4f>> over the four finest triples of three quantities; largest balance "
    "<<bal:.1e>>, the finest grid difference <<fd:.1e>>.",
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
bnd("deficit_min_AB", 0.01, note="C6: well-mixed deficit of at least one point for A and B")
bnd("wratio_max_AB", hi=0.75, note="C7: dissolved CO top/bottom at most 0.75 for A and B")
bnd("dax_half_ratio_min", 2.0, note="C8: psi = 0.5 needs more than twice eq. 16, A and B")
bnd("psi_U_max", hi=0.45, note="C9: U 0.20-0.40, A and B")
bnd("var_psi_max", hi=0.45, note="C10: the five CHOSEN alternatives (B)")
bnd("psi_SK_max_AB", hi=0.1, note="C11: SK recipe at the reactor, A and B")
bnd("pilot_shift", 0.01, note="C12: 0.38 m pilot minus 7 m, B")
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
           "lin_rich_ks", "lin_exact_ks", "pitch_N6000", "tube_frac_N6000", "asf_c10_c5"):
    claims.value(n_, BASE[n_], rtol=1e-6)
claims.exact("n_points", BASE["n_points"], structural=True, note="the scoring set: 20 of the 27 reads")
_marg = [("C1", min(BASE["dax_7m"] - 9.5, 10.5 - BASE["dax_7m"])), ("C2", min(BASE["DF"] - 0.425, 0.435 - BASE["DF"])),
         ("C3", min(BASE["sk_dax_10m"] - 3.5, 4.5 - BASE["sk_dax_10m"])), ("C4", BASE["rms_gap"] - 0.03),
         ("C5", 0.5 - BASE["psi_max_AB"]), ("C6", BASE["deficit_min_AB"] - 0.01),
         ("C7", 0.75 - BASE["wratio_max_AB"]), ("C8", BASE["dax_half_ratio_min"] - 2.0),
         ("C9", 0.45 - BASE["psi_U_max"]), ("C10", 0.45 - BASE["var_psi_max"]),
         ("C11", 0.1 - BASE["psi_SK_max_AB"]), ("C11 (A only)", 0.1 - BASE["psi_SK_A"]),
         ("C12", BASE["pilot_shift"] - 0.01)]
print("verdict margins: " + "; ".join(f"{k} {v:.4g}" for k, v in _marg))
assert all(v > 0 for _, v in _marg)

# %% [markdown]
# ### The break table
#
# Each row injects one defect through a configuration field, everywhere that field enters, and reruns the studies
# that read it. A row that applies a defect to one route only says so in its label.

# %%
ROWS = [  # (label, configuration, studies that read the field)
    ("eq. 15 with nu_L = mu_L/rho_L of Table 1", replace(S.C0, nu_table=True), "dispersion"),
    ("syngas density 7.51 kg/m3 (ideal gas) in eqs 9 and 11", replace(S.C0, rho_ideal=True), "all"),
    ("SK recipe with DF of eq. 11 in V_b", replace(S.C0, sk_df=True), "sk_recipe"),
    ("Fig. 18 score: both readings computed as A", replace(S.C0, score_as="A"), "score"),
    ("eqs 16 and SK with D_T squared (dimensional slip)", replace(S.C0, dax_dt_pow=2.0), "dispersion"),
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
# **What the page does not claim.** That Figs 18-20 or the conversions of [44] are wrong by the deficit, or which
# hydrodynamics [44] used (reading B only scores better). Anything about the catalyst distribution, solids gradients
# or temperature. That the dispersion model is the paper's: it is CHOSEN from the paper's statements. That SK computed
# their 4 m2/s with eqs 3-7. Generality beyond Table 1, $U$ from 0.20 to 0.40 m/s, $\varepsilon_s$ = 0.30 and the one
# pilot point. The effective Péclet number as a criterion: it is shown for orientation only.

# %% [markdown]
# ## What pymrm adds
#
# R1 and R2, and the well-mixed and plug-flow limits, are algebra and scipy (numpy, solve_ivp, root); pymrm adds
# nothing there. pymrm solves the dispersed two-phase reactor (R3-R5): a contracting large-bubble gas written as a
# molar flux with a constant upwind operator, and a dense phase per species with a Danckwerts inlet, in one Newton
# system on an `(n, 2, 2)` layout with a `NumJac` block per cell, plus the cell ladder (`checks.observed_orders`) and
# the $\psi = 0.5$ root (`checks.find_roots`). The paper computes no reactor at finite dispersion; the page's
# finite-dispersion results rest on the CHOSEN model.

# %% [markdown]
# ## Reuse
#
# - Change `Config` (reading, $U$, $\varepsilon_s$, $D_T$, $\phi$, $k_La$ factor, dissolved inventory) or the printed
#   numbers CSV; `DispersedFV(case, n, dax)` solves any dispersion coefficient, `dax=0` the plug-flow dense phase.
# - The large-bubble flux with the contraction only in the transfer term, and the per-species Danckwerts dense phase,
#   carry over to any two-class bubble column with a reaction in the slurry.
# - Related: `F2.3` (the well-mixed slurry reactor with Maretto-Krishna closures), `F2.1` (Deckwer's
#   liquid-dispersion model), `F2.2` (two-class holdup), `F1.4`, `C2.7` (FT kinetics), `D3.7` (the fixed-bed
#   alternative).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

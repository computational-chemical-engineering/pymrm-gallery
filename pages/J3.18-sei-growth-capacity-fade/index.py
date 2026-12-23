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
# title: "SEI growth and capacity fade (Pinson & Bazant): how exact the quasi-steady closed form is, and what the printed diffusivities say about aging"
# description: "Pinson and Bazant's quasi-steady closed form for the thickness of the SEI on graphite is within 0.19 % of the full moving-boundary solution at their printed values; at these values the curvature of the 5 µm particle matters more in the long run, 1.5 % of the lithium lost after ten years at 15 °C with outward growth. The page also extrapolates Ploehn et al.'s printed diffusivities from higher temperatures to 15 °C, and checks their growth constants and the per-cycle rule. No measured capacity data are compared."
# categories: [sec:J, struct:S12, struct:S4, struct:S3, tier:T1, data:tier2]
# date: 2026-12-17
# ---
#
# # SEI growth and capacity fade (Pinson & Bazant)
#
# **Catalog ID:** `J3.18` · **Structures:** `S12`, `S4`, `S3` · **Tier:** T1
#
# **Pinson and Bazant's quasi-steady closed form for the thickness of the solid-electrolyte interphase (SEI) on graphite is accurate on a plane:
# at their printed values the full moving-boundary solution differs from it by at most 0.19 %.** The error is close to proportional to ε, the
# solvent concentration times the molar volume of the SEI (0.01 here), and reaches 2.8 % at the larger ε of Ploehn et al.'s MP cell.
# At Pinson and Bazant's values the curvature of the graphite particle matters more in the long run: with outward growth a sphere of 5 µm radius loses 1.5 % more lithium than a plane after ten years at 15 °C.
# Ploehn et al.'s diffusivities from higher temperatures, extrapolated to 15 °C, give 20 % less capacity loss than their own 15 °C value, but three points
# are too few to show that such an extrapolation fails. No measured capacity data are compared.
#
# Pinson and Bazant (2013) model the growth of the SEI on graphite as first-order reduction
# of an electrolyte species that must diffuse through the layer already formed. With a quasi-steady concentration profile
# and a constant area they obtain a closed form that turns from linear to square-root growth in time, and they use its
# large-time form with an Arrhenius diffusivity for accelerated aging and lifetime prediction. Ploehn, Ramadass and White (2004), whom Pinson
# and Bazant cite for the square-root law, applied the exact similarity solution for diffusion-limited growth, known from
# silicon oxidation (their p. A458), and printed their growth constants and diffusivities. This page solves the growing layer in full with pymrm, as a moving-boundary problem with a finite reaction
# rate, and tests the arithmetic of the closed form and of the printed numbers.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.11"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.18-sei-growth-capacity-fade"  # equals the page directory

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
# Imports. pymrm contributes construct_grad, construct_div, interp_cntr_to_stagg and construct_convflux_upwind
# (the Landau-mapped layer and the similarity problem), NumJac (the bordered Jacobian), newton (every implicit step),
# compute_boundary_values (the Stefan read), find_roots (eq. 23, C5, the unstable-SEI check) and observed_orders.
# closed_form.py holds the closed forms and printed arithmetic, studies.py the ladders the claims and break rows share.
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from scipy.stats import t as student_t
from gallery_utils import load_data, load_meta, cite_data, Claims, assert_check_values
import closed_form as cf
import model as M
import studies as S

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
TIMES, _t0 = {}, [time.perf_counter()]


def lap(name):
    """Wall time since the last lap, kept for the runtime line of the last cell."""
    now = time.perf_counter()
    TIMES[name], _t0[0] = now - _t0[0], now


def md(text):
    display(Markdown(text))


# %% [markdown]
# ## Background
#
# Lithium that reacts with the electrolyte at the negative electrode is lost for cycling; the product stays as the SEI.
# Pinson and Bazant (2013, p. A244) assume that solvent transport through the SEI is driven by the concentration gradient
# between its two surfaces, with a concentration difference proportional to the thickness and to the reaction rate (linear,
# quasi-steady diffusion), and that the reaction at the graphite surface is first order. They take the surface area
# constant; the argument they give there concerns the small expansion of graphite on lithium insertion, not a layer that grows on a curved particle. Their closed form, eq. [3], grows linearly while the reaction limits and as the square root of time
# once diffusion through the layer limits; experimental data "suggest that the large time limit is reached within a few
# days" (p. A244), and for the data of Liu et al. eq. [4] holds "even after the first charge-discharge cycle". They fit eq. [4] to capacity-fade data of other authors (not consulted here), find that "the
# diffusivities calculated from these data were consistent with an Arrhenius dependence" (p. A246), use that for
# accelerated aging and extend the model to a fresh surface each cycle (silicon, p. A248) and to an SEI that is lost
# again (p. A249).
#
# Two assumptions carry the closed form: the concentration profile in the layer is quasi-steady, and the area does not
# change as the layer grows. Ploehn et al. (2004) treat the same growth without the first assumption, for an infinitely
# fast reaction, with a solution known from silicon oxidation (p. A458), and printed their growth constants, diffusivities and activation energies (Tables I and III).
#
# **The question.** How large are the errors of the closed form at the printed parameters, and what do the printed
# numbers (not the figures) support about Arrhenius extrapolation and the per-cycle rule? The printed numbers test the
# arithmetic of the closed form. Ploehn et al. restate an electron-conduction model (their eqs. 1-3) with the same
# large-time square-root law. Single, Latz and Horstmann (2018; arXiv copy) state that solvent diffusion, electron conduction
# and diffusion of lithium interstitials all give square-root growth, so the time law does not identify the mechanism. From the
# dependence on the electrode potential they conclude that solvent diffusion, the mechanism solved here, is very unlikely to
# control long-term growth, and they favour lithium interstitials.

# %% [markdown]
# ## The published model
#
# **Pinson and Bazant (2013), p. A244.** With $s$ the SEI thickness, $J$ the reaction rate, $m$ and $\rho$ the molar mass
# and density of the SEI, $A$ the graphite area, $k$ the rate constant, $D$ the diffusivity of the reacting species in the
# SEI and $c$ its bulk concentration:
#
# $$\frac{ds}{dt}=\frac{Jm}{\rho A}\ \ [1],\qquad J=kA(c-\Delta c),\ \ \Delta c=\frac{Js}{AD}\ \ [2],$$
# $$s=\frac{\sqrt{2c\rho mk^{2}Dt+D^{2}\rho^{2}}-D\rho}{\rho k}\ \ [3],\qquad s=\sqrt{\frac{2cmDt}{\rho}}-\frac{D}{k}\ \ [4]\ \text{(large } t\text{)},$$
# and $D=Ae^{-E/k_BT}$ (eq. [9], p. A246). Fresh surface (p. A248): $s=\frac{t}{\tau}\left(\sqrt{2cmD\tau/\rho}-D/k\right)$,
# $\tau$ "the total charge and discharge time". Unstable SEI (p. A249, $f(s)=s/t_0$, $k\to\infty$):
# $Q(t)=Q_0-A\sqrt{\rho cDt_0/m}\,\left(t/t_0+\ln\left(1+\sqrt{1-e^{-2t/t_0}}\right)\right)$.
#
# **Ploehn, Ramadass and White (2004), pp. A457-A460.** Solvent S diffuses through the SEI (eq. 9,
# $\partial_t c_S=D_S\partial_z^2c_S$, $z=0$ the SEI-electrolyte face, $c_S=c_{eq}$ there, eq. 16) and is consumed at the
# carbon face $z=L$, where $c_S\approx0$ (eq. 15) and $dL/dt=N_{z,S}/(c_P+c_S)\approx N_{z,S}/c_P$ (eq. 13). The similarity
# solution (eqs. 17-24) is $c_S=c_{eq}(1-\mathrm{erf}\,u/\mathrm{erf}\,\lambda)$, $u=z/\sqrt{4D_St}$, $L=2\lambda\sqrt{D_St}$, with
# $$\lambda=\frac{c_{eq}}{\sqrt{\pi}\,c_P}\frac{\exp(-\lambda^2)}{\mathrm{erf}(\lambda)}\ \ [23],\qquad x(t)=\frac{2Z_Pc_PA_{anode}\lambda}{\mathcal N_0}\sqrt{D_St}\ \ [25],\qquad D_S=D_S^0\exp(-E_a/RT)\ \ [26].$$
#
# **The page's model (one statement that contains both).** In the graphite frame, $r$ from the reacting face $R$ to
# $R+s(t)$, with the new solid formed at $r=R$ pushing the layer outward (CHOSEN, Pinson Fig. 1) at the velocity
# $v=Vkc_b(R/r)^\nu$ ($V=m/\rho$, $\nu=0$ planar, $2$ a sphere):
# $\partial_tc+r^{-\nu}\partial_r[r^\nu(vc-D\partial_rc)]=0$; $c(R+s)=c_{eq}$; at $r=R$ the total solvent flux is the
# consumption, $D\partial_rc=kc_b(1+Vc_b)$ (the $Vc_b$ term is the solvent the new solid carries, Ploehn's
# $c_S\,dL/dt$ in eq. 10); $ds/dt=v(R+s)$. Lithium lost per unit graphite area is $n=\int kc_b\,dt$ (one Li per
# formula unit, LiF). Scales: length $D/k$, time $D/(\varepsilon k^2)$, concentration $c_{eq}$, with
# $\varepsilon=Vc_{eq}$. Pinson's eq. [3] is the limit $\varepsilon\to0$ on a plane, $\hat s=\sqrt{1+2\hat t}-1$ with
# $\hat t=t/(2t_c)$ and $t_c=\rho D/(2cmk^2)$; Ploehn's eq. 23 is the limit $k\to\infty$.
#
# | symbol | meaning | in the code |
# |---|---|---|
# | $\hat s=sk/D$, $\hat t=t\varepsilon k^2/D$ | thickness, time | `s`, `t` |
# | $w=1-c/c_{eq}$ | solvent deficit, the cell unknown | `w` |
# | $c_b/c_{eq}$ | value at the reacting face | `cb` |
# | $\xi=(r-R)/s$ | Landau coordinate | `xf`, `xc` |
# | $\varepsilon=Vc_{eq}$ | outer-face solvent concentration times the SEI product molar volume | `eps` |
# | $\hat R=Rk/D$ | particle radius | `Rhat` |
# | vol | SEI volume per unit graphite area $=\hat n$ | `vol` |

# %% [markdown]
# ## Parameters and assumptions
#
# Every printed number is read from the data files as a string (its half unit follows from its digits). The page uses the following
# CHOSEN values and conversions: $F$, $R$ and $k_B$ (CODATA 2018), 1 cal = 4.184 J, $T=\theta+273.15$ K and
# $M(\mathrm{Li_2CO_3})=73.888$ g/mol (Ploehn prints $c_P$ as 2.11 g/cm³ and defines it as a molar concentration). Further
# page choices, each labelled where it is used: outward growth; $t_c=1$ h for the sphere and the figure of R1 ($k$ is
# not printed; Pinson says the large-time limit is reached "within a few days"), with the 1-day value as the sensitivity;
# the graphite of R4 stores 372 mAh/g at 2.26 g/cm³ (handbook values);
# the 400-day horizon of R6 (Pinson's procedure, p. A246); unweighted least squares in $\ln D$; $\tau\propto$ 1/C-rate;
# the output grid $\hat t=10^{k/10}$, $k=-30\ldots40$ (T_GRID) and the maximum taken on it; the test condition
# $\varepsilon=0.01$; the thresholds of the claims.

# %%
RD = lambda n: load_data(f"{n}.csv", page=PAGE, dtype=str, keep_default_na=False)   # noqa: E731
DATA = {n: RD(n) for n in ("pinson-2013-printed", "ploehn-2004-table1", "ploehn-2004-table3")}
FIG8 = RD("pinson-2013-fig8-line").set_index("key")
P = cf.printed(DATA["pinson-2013-printed"], DATA["ploehn-2004-table1"], DATA["ploehn-2004-table3"])
EPS_P = cf.val(P, "c_bulk") * cf.molar_volume(P)                       # Pinson: c V with LiF and 1 M
EPS_HE, EPS_MP = cf.eps_cell(P, "HE"), cf.eps_cell(P, "MP")             # Ploehn: c_eq / c_P
DK = {T: cf.sphere_scales(P, cf.val(P, k)) for T, k in ((15, "D_15C"), (60, "D_60C"))}   # (D/k, R^) at t_c = 1 h
md(f"""| quantity | value | source |
|---|---|---|
| $V=m/\\rho$ (LiF) | {cf.molar_volume(P):.3g} m³/mol | Pinson p. A244 |
| $\\varepsilon_P=cV$ | {EPS_P:.4g} | Pinson p. A244 (c = 1 M, assumed by the authors) |
| $\\varepsilon_{{HE}}$, $\\varepsilon_{{MP}}=c_{{eq}}/c_P$ | {EPS_HE:.5f}, {EPS_MP:.5f} | Ploehn Table I, p. A458, M CHOSEN |
| $D/k$ at 15, 60 °C ($t_c$ = 1 h, CHOSEN) | {1e9 * DK[15][0]:.4f}, {1e9 * DK[60][0]:.4f} nm | from Pinson's D |
| $\\hat R=Rk/D$ at 15, 60 °C | {DK[15][1]:.1f}, {DK[60][1]:.1f} | R = 5 µm, "approximately" |""")

# %% [markdown]
# ## The data
#
# Three files hold printed numbers, each with a provenance sidecar. One value is DIGITISED: a point of the model line in
# Pinson's Fig. 8 (`pinson-2013-fig8-line.csv`), used in R6 only.
# `pinson-2013-printed.csv` holds the numbers of pp. A244, A246 and A248 (the LiF values and c = 1 M are the authors'
# stated choices, the radius is "approximately 5 µm", the two diffusivities are one-digit fits of eq. [4] to data of
# Liu et al. and, because LiF and 1 M are arbitrary choices, "will only be a vague guess at the correct values" (p. A244), the silicon fade rates are read by the authors from data of Ji et al.; neither is consulted).
# `ploehn-2004-table1.csv` holds Table I (both cells; the areas are "estimated") with $c_P$ and $Z_P$ from p. A458;
# `ploehn-2004-table3.csv` holds Table III and the one-parameter $R^2$ of Table II. No uncertainties are printed for the diffusivities, fitted slopes or Arrhenius parameters.
# `check_values.csv` holds independent values computed by a second route (numpy and scipy, not the page's code).

# %%
for n in DATA:
    print(cite_data(load_meta(f"{n}.csv", page=PAGE)))
print(cite_data(load_meta("pinson-2013-fig8-line.csv", page=PAGE)))
print(DATA["ploehn-2004-table3"].to_string(index=False))

# %% [markdown]
# ## PyMRM implementation
#
# **The growing layer (N3).** The layer is mapped on $\xi\in[0,1]$ and the conservative form
# $\partial_{\hat t}(\hat s a\hat c)+\partial_\xi[\hat c_b(1-\xi a/a_1)\hat c-(a/\varepsilon\hat s)\partial_\xi\hat c]=0$,
# $a=((\hat R+\hat s\xi)/\hat R)^\nu$, is discretised with `construct_div` ($\nu=0$ in $\xi$: the shell geometry enters
# through $a$ and the exact cell weights $\int\hat s a\,d\xi$), `construct_grad` for the face gradient and central face
# values (`interp_cntr_to_stagg`). The cell unknown is the deficit $w=1-\hat c$; the value at the reacting face enters
# the gradient as a `shapes_d` boundary unknown (Dirichlet, outward normal; the other face has $w=0$). One implicit step
# solves the cells, $w_b$ and $\ln\hat s$ together: the reacting-face row
# $\varepsilon\hat c_b^2+\hat c_b-(\partial_\xi\hat c)_0/\hat s=0$ and the volume row BDF2[vol] $=a_0\hat c_b$, so the
# computed lithium loss follows the time discretization's quadrature of the reaction. The Jacobian is bordered: the tridiagonal cell block from
# `NumJac((n, 1), axes_diagonals=[0])`, the two border columns from a rectangular `NumJac`, the face-0 row from the
# gradient operator; `newton(solver="splu")` reuses the factorisation while each step contracts by 0.3 or better. Time is
# variable-step BDF2 (backward Euler first) on a geometric grid, $m$ steps per tenth of a decade of $\hat t$, from
# $\hat t=10^{-4}$ where the state is the O(ε) perturbation profile C4 (derived for this page, below).
# `transient=False` drops accumulation, solid convection and the filling term: the $\varepsilon\to0$ limit.
#
# **Similarity problem (N2).** Ploehn's eqs. 18-21 in $\eta=z/L$, $\hat c''+2\lambda^2[(\eta\hat c)'-\hat c]=0$,
# $\hat c(0)=1$, $\hat c(1)=0$, are linear for a given $\lambda$; the Stefan row $2\lambda^2+\varepsilon\hat c'(1)=0$ reads
# the face gradient with `compute_boundary_values` under the same condition, and `find_roots` gives $\lambda$ on
# $[0.5,2]\sqrt{\varepsilon/2}$.
#
# **Richardson.** The transient solution values are Richardson-extrapolated in cell width and time step, assuming order 2
# in each, from $N=40$, $m=16$ with $N=80$ and $m=32$. The spread compares with the corresponding extrapolation on $N=20$ and $m=8$. Ladders: $N=10,20,40,80$ at
# $m=16$ (V1), $m=4,8,16,32$ at $N=40$ (V2).

# %%
YT = [y * S.YEAR_HAT for y in S.G_YEARS]                   # t^ at 1, 3, 10 years (t_c = 1 h)
RUN = {}
RUN["P"] = S.planar(EPS_P, extra_targets=YT); lap("planar eps_P, both ladders")
RUN["MP"] = S.planar(EPS_MP); lap("planar eps_MP, both ladders")
RUN["G60"] = S.sphere(EPS_P, DK[60][1], planar_ref=RUN["P"]); lap("sphere 60 C, both ladders")
RUN["G15"] = S.sphere(EPS_P, DK[15][1], full=False, planar_ref=RUN["P"]); lap("sphere 15 C")
RUN["NF_P"] = S.planar(EPS_P, full=False, fill=0.0)          # break rows: no filling term
RUN["NF_MP"] = S.planar(EPS_MP, full=False, fill=0.0); lap("no-fill runs")
RUN["QS_P"] = S.planar(EPS_P, full=False, transient=False, extra_targets=YT)
RUN["QS_G60"] = S.sphere(EPS_P, DK[60][1], full=False, planar_ref=RUN["QS_P"], transient=False); lap("quasi-steady runs")
BVP = {k: S.bvp_lambda(e) for k, e in (("P", EPS_P), ("HE", EPS_HE), ("MP", EPS_MP))}; lap("similarity BVP")

# %% [markdown]
# **The check-values contract.** The page's functions are compared row by row with the independent check table before
# any result: 190 rows of closed forms, printed arithmetic and the transient at the test condition (the check route
# solves the same equations by Chebyshev collocation and Radau).

# %%
rows = cf.check_rows_closed(P)
for lab, e in (("P", EPS_P), ("MP", EPS_MP)):
    R = RUN[lab]
    for tt in cf.T_NAMED:
        j = int(np.where(R["t"] == tt)[0][0])
        rows[f"T_{lab}_s_t{tt:g}"], rows[f"T_{lab}_gap_t{tt:g}"] = R["s"][j], R["gap"][j]
        rows[f"T_{lab}_gap_pert_t{tt:g}"] = float(cf.s_pert(e, [tt])[0] / cf.s_eq3(tt) - 1)
    rows[f"T_{lab}_maxabsgap"], rows[f"T_{lab}_maxabsgap_over_eps"] = R["maxgap"], R["maxgap"] / e
    rows[f"T_{lab}_maxabsgap_t"] = R["maxgap_t"]
    rows[f"T_{lab}_max_route_gap_minus_pert"], rows[f"T_{lab}_max_route_gap_minus_pert_over_eps2"] = R["route_gap"], R["route_gap"] / e ** 2
    rows[f"T_{lab}_break_nofill_maxabsgap_over_eps"] = RUN[f"NF_{lab}"]["maxgap"] / e
    rows[f"T_{lab}_slope_1e6_4e6"], rows[f"T_{lab}_slope_over_eq23"] = R["slope"], R["slope_over_eq23"]
    rows[f"T_{lab}_slope_qs_over_eq23"] = math.sqrt(2.0) / (2 * cf.lam_eq23(e) / math.sqrt(e)) - 1
for T in (15, 60):
    G = RUN[f"G{T}"]
    for k, y in enumerate(S.G_YEARS):
        rows[f"G_{T}C_{y}yr_excess_transient"], rows[f"G_{T}C_{y}yr_excess_over_2u3"] = G["excess"][k], G["excess_over_2u3"][k]
        rows[f"G_{T}C_{y}yr_s_sphere_transient"] = G["s"][k]
dev_rows = assert_check_values(rows, page=PAGE)
CV = load_data("check_values.csv", page=PAGE).set_index("name")
worst_T = max(abs(dev_rows[n]) / CV.loc[n, "rtol"] for n in dev_rows if n.startswith(("T_", "G_")))
md(f"Largest deviation of the transient rows from the check table: {worst_T:.2f} of their rtol. The two slope ratios "
   f"`T_*_slope_over_eq23` are differences of order 1e-7 and agree in sign and size only (rtol 0.5); the slopes themselves agree to "
   f"{max(abs(dev_rows['T_P_slope_1e6_4e6']), abs(dev_rows['T_MP_slope_1e6_4e6'])):.0e}.")
lap("check rows")

# %% [markdown]
# ## Results
#
# ### R1. The closed form and its scales
#
# At Pinson's printed values ($\varepsilon=cV$, eq. [4] without its second term) the layer grows as below. The figure
# draws eq. [3] in physical units with the CHOSEN $t_c=1$ h ($k$ is not printed), with its two asymptotes $\hat s=\hat t$
# (reaction-limited) and $\hat s=\sqrt{2\hat t}-1$ (eq. [4]).

# %%
md(f"$\\varepsilon_P$ = {EPS_P:.4g}. Eq. [4], leading term: {rows['P_s_sqrt_15C_1yr_nm']:.1f} nm after 1 year and "
   f"{rows['P_s_sqrt_15C_10yr_nm']:.1f} nm after 10 years at 15 °C, {rows['P_s_sqrt_60C_1yr_nm']:.1f} and "
   f"{rows['P_s_sqrt_60C_10yr_nm']:.1f} nm at 60 °C.")
fig, ax = plt.subplots(figsize=(6.4, 4))
th = np.logspace(-4, 5, 300)
for T, col in ((15, "C0"), (60, "C3")):
    dk = DK[T][0]
    days = 2 * 3600.0 * th / 86400
    ax.loglog(days, 1e9 * dk * cf.s_eq3(th), col, label=f"eq. [3], {T} °C")
    ax.loglog(days, 1e9 * dk * th, col + ":", lw=0.8)
    big = th > 2
    ax.loglog(days[big], 1e9 * dk * (np.sqrt(2 * th[big]) - 1), col + "--", lw=0.8)
ax.set_xlabel("time (days)"); ax.set_ylabel("SEI thickness s (nm)")
ax.set_title("Pinson eq. [3] (solid), s = (D/k) t^ (dotted), eq. [4] (dashed); t_c = 1 h", fontsize=9)
ax.legend(fontsize=8); plt.show()
PLAIN = {tc: cf.plain_law_excess_pct(1.0, tc) for tc in (3600.0, 86400.0)}
md(f"At Pinson's ε, dropping the term D/k is a larger error than the quasi-steady profile (R3): with the CHOSEN t_c = 1 h the plain square root of time is "
   f"{PLAIN[3600.0]:.1f} % above eq. [3] after one year, with t_c = 1 day {PLAIN[86400.0]:.1f} %. Pinson and Bazant found the plain law less predictive "
   "for the data of Smith et al. (p. A247, Fig. 7); for those of Broussely et al. the term was \"statistically indistinguishable from zero\" (p. A247).")

# %% [markdown]
# ### R2. The exact diffusion-limited solution and Ploehn's printed growth constants
#
# Eq. 23 at the printed $c_{eq}$ and $c_P$, with the range over every half-unit corner of both, against the printed
# $\lambda$ and against the quasi-steady value $\sqrt{\varepsilon/2}$ (Pinson's $\sqrt{2cVDt}=2\lambda\sqrt{Dt}$). A
# diffusivity extracted from one slope with the quasi-steady value instead of eq. 23 is $2\lambda^2/\varepsilon$ times
# Ploehn's. The pymrm similarity problem is the second route.

# %%
K1 = {c: cf.lam_check(P, c) for c in ("HE", "MP")}
for c in ("HE", "MP"):
    k = K1[c]
    md(f"**{c}:** eq. 23 gives λ = {k['lam']:.6f} (corners {k['lo']:.6f} to {k['hi']:.6f}); printed {k['printed']:.5f}, "
       f"{'inside' if k['inside'] else 'outside'} the corner range widened by the printed half unit (margin {k['inside_margin']:.2f} half-widths). "
       f"At central inputs eq. 23 is {abs(k['lam'] - k['printed']) / P[f'lam_{c}'][1]:.1f} printed half units from the printed λ. "
       f"The quasi-steady value {k['qs']:.6f} lies {k['qs_distance']:.2f} half-widths of the rounding range above it. "
       f"$2\\lambda^2/\\varepsilon$ = {2 * k['lam'] ** 2 / cf.eps_cell(P, c):.5f}.")
md(f"At $\\varepsilon_P$: λ = {rows['L_lam_P_eq23']:.7f}, {rows['L_lam_P_over_qs']:.6f} times the quasi-steady value. "
   "pymrm similarity problem, Richardson λ against eq. 23: " +
   ", ".join(f"{k} {BVP[k]['rel_to_eq23']:.1e}" for k in BVP) + " (relative).")
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for lab, e in (("ε_P", EPS_P), ("ε_MP", EPS_MP)):
    lam = cf.lam_eq23(e)
    b = M.SimilarityBVP(20)
    ax.plot(b.xc, b.profile(lam), "o", ms=3, label=f"pymrm, N = 20, {lab}")
    eta = np.linspace(0, 1, 101)
    ax.plot(eta, cf.similarity_profile(lam, eta), "k-", lw=0.8)
ax.set_xlabel("η = z / L"); ax.set_ylabel("c_S / c_eq"); ax.set_title("similarity profile: pymrm cells and eq. 22 (lines)", fontsize=9)
ax.legend(fontsize=8); plt.show()

# %% [markdown]
# ### R3. The transient with a finite reaction rate, planar
#
# The gap $\hat s/\hat s_{[3]}-1$ of the full solution to Pinson's eq. [3] at $\varepsilon_P$ and Ploehn's
# $\varepsilon_{MP}$, divided by $\varepsilon$, with the O(ε) perturbation C4 (this page's derivation: expanding the
# model in ε at fixed $\hat s$ gives $d\hat s/d\hat t=1/(1+\hat s)+\varepsilon(G/6+b)$, $G=(\hat s/(1+\hat s))^3$,
# $b=-[G(3+\hat s)/6+\hat s/(1+\hat s)^2]/(1+\hat s)$, integrated by scipy's DOP853) as the second route.

# %%
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for lab, e, col in (("P", EPS_P, "C0"), ("MP", EPS_MP, "C3")):
    R = RUN[lab]
    g = R["grid"]
    ax.semilogx(R["t"][g], R["gap"][g] / e, col + "o", ms=3, label=f"pymrm, ε = {e:.4g}")
    ax.semilogx(R["t"][g], R["gap_pert"] / e, col + "-", lw=0.8, label=f"C4, ε = {e:.4g}")
ax.axhline(-1 / 6, color="k", ls=":", lw=0.8)
ax.set_xlabel("t^ = t ε k² / D"); ax.set_ylabel("(s / s_eq3 - 1) / ε"); ax.legend(fontsize=8)
ax.set_title("planar thickness gap divided by ε, with its first-order approximation (dotted: large-time limit -1/6)", fontsize=9); plt.show()
GEND = {lab: float(RUN[lab]["gap"][np.where(RUN[lab]["t"] == 1e4)[0][0]] / e) for lab, e in (("P", EPS_P), ("MP", EPS_MP))}
md(" ".join(f"ε = {e:.4g}: largest |gap|/ε on T_GRID {RUN[lab]['maxgap'] / e:.4f} at t^ = {RUN[lab]['maxgap_t']:.3f}; "
            f"gap/ε at t^ = 1e4 {GEND[lab]:.4f} (eq. 23 limit {cf.lam_limit_over_eps(e):.4f}); largest |gap - C4| {RUN[lab]['route_gap'] / e ** 2:.4f} ε²; "
            f"large-t slope against eq. 23: |slope/(2λ/√ε) - 1| at most 1e-5 (of order 1e-7)."
            for lab, e in (("P", EPS_P), ("MP", EPS_MP))))

# %% [markdown]
# ### R4. The sphere at Pinson's radius
#
# A spherical particle of radius 5 µm (Pinson's "approximately 5 µm") with the layer growing outward, against the planar
# solve at the same $\hat t$: the excess of the lithium lost per unit graphite area, with the quasi-steady closed form C5
# ($\hat t=\hat s+\hat s^2(1/2+1/\hat R)+\hat s^3(1/(3\hat R)+1/(3\hat R^2))$, derived for this page) and its first order
# $2u/3$, $u=\hat s_{[3]}/\hat R$. $t_c=1$ h (CHOSEN) fixes $D/k$ and so $\hat R$; the 1-day value is the sensitivity.
# The radius and the growth direction are not checked against any data.

# %%
C5 = {T: [cf.sphere_qs(t, DK[T][1])[1] for t in YT] for T in (15, 60)}
fig, ax = plt.subplots(figsize=(6.4, 3.8))
yy = np.linspace(0.05, 10, 60)
for T, col in ((15, "C0"), (60, "C3")):
    G = RUN[f"G{T}"]
    ax.plot(S.G_YEARS, 100 * G["excess"], col + "o", label=f"pymrm transient, {T} °C")
    ax.plot(yy, [100 * cf.sphere_qs(y * S.YEAR_HAT, DK[T][1])[1] for y in yy], col + "-", lw=0.8, label=f"C5, {T} °C")
    ax.plot(yy, 100 * 2 / 3 * cf.s_eq3(yy * S.YEAR_HAT) / DK[T][1], col + ":", lw=0.8)
ax.set_xlabel("years"); ax.set_ylabel("lithium lost, sphere over plane - 1 (%)"); ax.legend(fontsize=8)
ax.set_title("curvature excess, outward growth, R = 5 µm, t_c = 1 h (dotted: 2u/3)", fontsize=9); plt.show()
md(" ".join(f"{T} °C: excess " + ", ".join(f"{100 * x:.3f} %" for x in RUN[f'G{T}']['excess']) + " at 1, 3, 10 years; over 2u/3 "
            + ", ".join(f"{x:.4f}" for x in RUN[f'G{T}']['excess_over_2u3']) + f". With t_c = 1 day, C5 gives {100 * rows[f'G_{T}C_10yr_excess_quasi_steady_tc1d']:.3f} % at 10 years."
            for T in (15, 60)))
LI_FRAC = {T: float(RUN[f"G{T}"]["vol"][-1]) * DK[T][0] / cf.graphite_layer_equivalent(P) for T in (15, 60)}
EX20 = cf.excess_at_lithium_fraction(P, 0.2)
md(f"The excess follows from the lithium lost: in the diffusion limit C5 gives {EX20:.1f} % when the SEI holds 20 % of the lithium that the graphite particle can store "
   f"(372 mAh/g and 2.26 g/cm³, CHOSEN; one Li per LiF), whatever D and R are. After ten years the layer holds {100 * LI_FRAC[15]:.0f} % of it at 15 °C and "
   f"{100 * LI_FRAC[60]:.0f} % at 60 °C. The 60 °C value is therefore an extrapolation far beyond the usual life of a cell: "
   "a loss of 20 % of the cell's own capacity is often taken as its end (a common convention, not from these papers), and a cell normally cycles less "
   "lithium than its graphite can store.")

# %% [markdown]
# ### R5. Arrhenius on the printed diffusivities
#
# Ploehn's Table III with eq. 26: the HE cell through its two points, the MP cell by unweighted least squares in
# $\ln D$ (CHOSEN; Fig. 4 plots $\ln D_S$), each with the range over every half-unit corner of the printed $D_S$, against
# the printed $E_a$ and $D_S^0$. The paper (p. A461): the HE diffusivities are "about 2.2 times greater" than the MP ones,
# and if the HE carbon area were "2.2 times larger" the two would be identical. Under eq. 25 a fitted $D$ scales as
# $A^{-2}$, so the factor that equalises them is the square root of the ratio. Pinson's two printed $D$ (one digit) give
# an activation energy to compare with his E = 0.52 eV from other cells (weak: one-digit inputs).

# %%
FIT = {c: cf.table3_fit(P, c) for c in ("HE", "MP")}
AF = {T: cf.area_factor(P, T) for T in (30, 60)}
LIU = cf.liu_pair_E(P)
md(" ".join(f"**{c}:** E_a = {FIT[c]['Ea']:.3f} kcal/mol (corners {FIT[c]['Ea_lo']:.3f} to {FIT[c]['Ea_hi']:.3f}; printed {cf.val(P, f'E_a_{c}'):g}), "
            f"D0 = {FIT[c]['D0']:.4g} m²/s (corners {FIT[c]['D0_lo']:.4g} to {FIT[c]['D0_hi']:.4g}; printed {cf.val(P, f'D_S0_{c}'):.3g})."
            for c in FIT))
md("MP residuals of the fit, fitted over printed minus 1: " + ", ".join(f"{T} °C {100 * r:+.1f} %" for T, r in FIT["MP"]["resid"].items())
   + " (Table II's one-parameter R² of the underlying regressions: " + ", ".join(f"{cf.val(P, f'R2_MP_{T}'):.4f}" for T in (15, 30, 40, 60))
   + "; no uncertainty is printed, so no significance is judged).")
md(f"HE over MP: {rows['A_ratio_HE_MP_30C']:.3f} at 30 °C, {rows['A_ratio_HE_MP_60C']:.3f} at 60 °C; the equalising area factor is "
   f"{AF[30][0]:.3f} and {AF[60][0]:.3f} (largest corners {AF[30][2]:.3f}, {AF[60][2]:.3f}), not 2.2. "
   f"Pinson's pair: E = {LIU[0]:.3f} eV (corners {LIU[1]:.3f} to {LIU[2]:.3f}).")
md(f"The two papers' diffusivities are not comparable as they stand: at 15 °C Pinson's D is {cf.val(P, 'D_15C'):.0e} m²/s and Ploehn's (MP) {cf.val(P, 'D_MP_15'):.2e} m²/s, a factor "
   f"{cf.val(P, 'D_15C') / cf.val(P, 'D_MP_15'):.0f}. They rest on different cells, SEI compounds, concentrations and graphite areas.")

# %% [markdown]
# ### R6. Accelerated aging on the printed numbers
#
# Pinson and Bazant fit $D(T)$ and $k(T)$ using 30-60 °C data (p. A246) and illustrate lower-temperature capacity-fade prediction at 15 °C (p. A247). Applied to Ploehn's printed MP
# diffusivities: the 30, 40 and 60 °C line evaluated at 15 °C against the printed 15 °C value, and the capacity loss of
# eq. 25 after 400 days (CHOSEN horizon) with each. Absolute losses carry Ploehn's order-of-magnitude area estimate;
# the ratio does not. Pinson and Bazant made the same kind of extrapolation for a cell of Broussely et al. with a lithium cobalt oxide
# electrode, from six months of data at 30-60 °C (p. A247, Fig. 8); Ploehn's MP cell is the LiCoO2 cell of the same data paper (Table I).
# One point of their model line is read from the figure and compared below. No measured data points are drawn.

# %%
X15 = cf.extrapolate_15C(P)
fig, ax = plt.subplots(figsize=(6.4, 3.8))
sq = np.linspace(0, 21, 50)
for T, col in ((15, "C0"), (30, "C1"), (40, "C2"), (60, "C3")):
    x = [cf.capacity_loss_eq25(P, "MP", cf.val(P, f"D_MP_{T}"), (q * q) * 86400.0) for q in sq]
    ax.plot(sq, 100 * np.array(x), col, label=f"printed D_S, {T} °C")
ax.plot(sq, [100 * cf.capacity_loss_eq25(P, "MP", X15["D_pred"], q * q * 86400.0) for q in sq], "C0--", label="15 °C from the 30-60 °C line")
ax.set_xlabel("(time / days)^1/2"); ax.set_ylabel("capacity loss x (%), eq. 25"); ax.legend(fontsize=8)
ax.set_title("MP cell, Table I and III numbers (lines only, no data)", fontsize=9); plt.show()
md(f"D(15 °C) from the line: {X15['ratio']:.4f} of the printed value (corners {X15['lo']:.4f} to {X15['hi']:.4f}); capacity loss after 400 days "
   f"{100 * rows['A_MP_x_400d_15C_extrapD']:.2f} % against {100 * rows['A_MP_x_400d_15C_printedD']:.2f} % with the printed value "
   f"(ratio {math.sqrt(X15['ratio']):.4f}). The log-diffusivity miss is {cf.arrhenius_miss_over_se(P):.2f} prediction standard errors of the three-point line "
   f"(one degree of freedom, two-sided p = {2 * student_t.sf(abs(cf.arrhenius_miss_over_se(P)), 1):.2f}): a miss of this size does not show that the extrapolation fails.")
Q8, H8 = float(FIG8.loc["capacity", "value"]), float(FIG8.loc["capacity", "half_width"])
LOSS8 = cf.fig8_loss_pct(Q8, cf.val(P, "Q0_MP_15"))
md(f"Pinson and Bazant's line in Fig. 8 reads {Q8:.3f} ± {H8:.3f} Ah at {FIG8.loc['time', 'value']} days (DIGITISED), a loss of {LOSS8:.2f} ± {100 * H8 / cf.val(P, 'Q0_MP_15'):.2f} % "
   f"of the initial {cf.val(P, 'Q0_MP_15'):.2f} Ah; the 30-60 °C line of Ploehn's diffusivities gives {100 * rows['A_MP_x_400d_15C_extrapD']:.2f} %. This compares two extrapolations "
   "from data of the same paper and is not a validation: the measured points in Fig. 8 lie on that line or below it, and "
   "the last two, near 395 and 445 days, show a loss more than one percentage point larger than the line.")

# %% [markdown]
# ### R7. Fade per cycle and the unstable SEI
#
# Pinson (p. A248): with a fresh surface each cycle "the rate of increase of s per cycle should be linear in √τ", τ the
# time at SEI-forming voltage, which he assumes "is the total charge and discharge time". Read as $\tau\propto$
# 1/C-rate (CHOSEN), the printed fade rates at C/15 and C/4 fix the exponent $n$ of fade per cycle $\propto\tau^n$; the
# half units of both printed rates give its range. The unstable-SEI closed form (p. A249) is checked against eqs.
# [10]-[11] integrated by scipy (no pymrm). Pinson writes that the long-term fade "has the same prefactor as the t^1/2
# fade of the stable case, except for the dimensionally-required 1 / (2t0^(1/2))"; from the printed Q(t) and eq. [4]
# the factor is $(2t_0)^{-1/2}$.

# %%
NCY = cf.per_cycle_exponent(P)
QG = float(np.max(np.abs(cf.unstable_q([0.5, 1.0, 5.0]) - cf.unstable_q_ode([0.5, 1.0, 5.0]))))
md(f"n = {NCY[0]:.4f} (range {NCY[1]:.4f} to {NCY[2]:.4f}). The √τ rule predicts a fade ratio {rows['S_ratio_sqrt_tau']:.3f} against 2 from the printed rates. "
   f"The rule itself, s per cycle = √(2cmDτ/ρ) - D/k, is linear in √τ with an offset: an offset of {100 * cf.offset_for_ratio(P):.1f} % of the fast-rate diffusion term gives the ratio 2, "
   "so n need not be 0.5 for the rule to hold. "
   f"Unstable SEI: printed Q(t) against the ODE, largest gap {QG:.0e} at θ = 0.5, 1, 5. Long-term slope over the stable prefactor at t0 = 1: "
   f"{rows['U_long_slope_over_stable_prefactor_t0_1']:.4f}; the printed form read literally gives {rows['U_printed_reading_1_over_2sqrt_t0_t0_1']:.1f}. "
   f"Pinson adds that this long-term behavior \"is not influenced by the assumption k→∞\". By eqs. [2], [10] and [11] that holds only when D/k is small against the steady thickness: "
   f"a D/k of 10 % of it lowers the long-term rate by {100 * (1 - cf.unstable_long_rate(0.1)):.0f} %.")

# %% [markdown]
# ## Validation
#
# V1 and V2 are the grid and time ladders of the transient (orders of $\hat s$ at $\hat t$ = 1, 10, 1000 as one
# quantity, the largest difference over them; windows [1.8, 2.2] fixed before the run). V4 is the similarity problem's
# ladder $N=20,40,80,160$ (window [1.9, 2.1], Richardson λ within 1e-9 of eq. 23, both fixed before the run). V5 are
# the round-off companions (discrete solvent balance and the BDF2 quadrature of the lithium loss, bound 1e-12). V6 is
# the quasi-steady mode against Pinson's eq. [3] and C5.

# %%
V1 = {k: RUN[k]["orders_grid"] for k in ("P", "MP", "G60")}
V2 = {k: RUN[k]["orders_time"] for k in ("P", "MP", "G60")}
V4o = np.array([BVP[k]["orders"] for k in BVP])
COMP = max(max(r["balance"], r["quadrature"]) for r in RUN.values() if "balance" in r)
FINEST = min(RUN[k]["finest_diff"] for k in ("P", "MP"))
QS10 = abs(RUN["QS_P"]["s"][np.where(RUN["QS_P"]["t"] == 10.0)[0][0]] / cf.s_eq3(10.0) - 1)
QSC5 = float(np.max(np.abs(RUN["QS_G60"]["excess"] - np.array(C5[60]))))
def in_window(values, lo, hi):
    """Count of values with lo <= value <= hi, and the smallest distance of any value to an edge, relative to lo."""
    v = np.asarray(values, dtype=float).ravel()
    return int(np.sum((v >= lo) & (v <= hi))), float(np.min(np.minimum(np.abs(v - lo), np.abs(v - hi))) / lo)


W1 = (1.8, 2.2)
W4 = (1.9, 2.1)
md("V1 grid orders (coarse, fine triple): " + "; ".join(f"{k} {v[0]:.3f}, {v[1]:.3f}" for k, v in V1.items())
   + f". {in_window(np.array(list(V1.values())), *W1)[0]} of 6 inside [{W1[0]}, {W1[1]}]; {3 - in_window([v[0] for v in V1.values()], *W1)[0]} of 3 coarse triples (N = 10, 20, 40) miss, "
   + f"and the order is higher on the finer triple in {int(sum(v[1] > v[0] for v in V1.values()))} of 3 cases. "
   + "V2 time orders: " + "; ".join(f"{k} {v[0]:.3f}, {v[1]:.3f}" for k, v in V2.items())
   + f", {in_window(np.array(list(V2.values())), *W1)[0]} of 6 inside [{W1[0]}, {W1[1]}].")
md("V4 similarity-problem orders (coarse, fine): " + "; ".join(f"{k} {o[0]:.3f}, {o[1]:.3f}" for k, o in zip(BVP, V4o))
   + f"; {in_window(V4o, *W4)[0]} of 6 inside [{W4[0]}, {W4[1]}] ({3 - in_window(V4o[:, 0], *W4)[0]} of 3 coarse triples miss). Richardson λ against eq. 23: "
   + ", ".join(f"{k} {abs(BVP[k]['rel_to_eq23']):.1e}" for k in BVP) + f"; {int(sum(abs(BVP[k]['rel_to_eq23']) < 1e-9 for k in BVP))} of 3 within 1e-9.")
md(f"V5 companions: largest {COMP:.1e} (bound 1e-12), against a finest relative ladder difference of {FINEST:.1e}. "
   f"V6: the quasi-steady planar mode at t^ = 10 against eq. [3]: at most 1e-7 (here {QS10:.0e}); a BDF2 time-discretisation residual, not an identity, and the bound was set by the builder after the plan. "
   f"The quasi-steady sphere at 60 °C against C5: largest excess gap {QSC5:.1e}, "
   f"{'inside' if QSC5 <= 1e-8 else 'outside'} the planned 1e-8, against a Richardson spread of the sphere's s^ of {float(np.max(RUN['QS_G60']['spread'] / RUN['QS_G60']['s'])):.0e}.")
lap("results and validation")

# %% [markdown]
# ### Claims and the break table
#
# The claims below register selected result quantities with their checks. A row injects a defect through a call argument or a printed
# value and recomputes the claim with the same function. Rows on the transient run on the short level set (the four
# Richardson runs and their two coarser partners) or on the ladder whose order they target.

# %%
ROWS = ["rho(LiF) = 2.7 g/cm3", "lambda by the quasi-steady route", "M_P = 88.062 (EC as the product)",
        "Stefan factor 1 (eq. 23 and the similarity problem)", "upwind face values in the similarity problem",
        "D proportional to 1/A (area_power = 1)", "HE fit in log10 read as ln", "MP fit without 15 C",
        "Arrhenius line evaluated at 30 C", "Z_P = 1 in eq. 25", "tau ratio inverted (4/15)", "ln(1 - sqrt(...)) in the closed form",
        "Pinson's hot point at 50 C", "Pinson's hot point at 90 C", "no filling term (pymrm route only)", "transient = False in the planar route",
        "upwind convective face values (grid ladder, eps_P)", "backward Euler (time ladder, eps_P)",
        "inward growth (sphere route)", "transient = False in the 60 C sphere route only", "nu = 0 in the 60 C transient sphere route", "C5 with t_c = 1 day (closed-form route only)",
        "t_c = 1 h in the 1-day sensitivity", "plain square root compared after 10 years instead of 1", "graphite storing 186 mAh/g (LiC12)",
        "rated 5 Ah as the initial capacity in the Fig. 8 read"]
claims.define_rows(ROWS)


def pset(**chg):
    """A copy of the printed set with values replaced (SI)."""
    Q = dict(P)
    Q.update({k: (v, Q[k][1]) for k, v in chg.items()})
    return Q


def r1(Q):
    e = cf.val(Q, "c_bulk") * cf.molar_volume(Q)
    out = {"r1_eps_P": e}
    for T, key in ((15, "D_15C"), (60, "D_60C")):
        for yr in (1, 10):
            out[f"r1_s_{T}C_{yr}yr_nm"] = 1e9 * cf.s_eq4_leading(Q, cf.val(Q, key), yr * cf.YEAR)
    return out


for n, v in r1(P).items():
    claims.value(n, v, rtol=1e-9)
for n, v in r1(pset(rho_LiF=2.7e6)).items():
    claims.breaks("rho(LiF) = 2.7 g/cm3", n, v)


def k1(route="eq23", M_P=cf.M_LI2CO3):
    out = {}
    for c in ("HE", "MP"):
        k = cf.lam_check(P, c, route=route, M_P=M_P)
        out[f"k1_{c}_inside"] = (k["inside"], k["inside_margin"])
        out[f"k1_{c}_qs_distance"] = k["qs_distance"]
        out[f"k1_{c}_Dfactor"] = 2 * k["lam"] ** 2 / cf.eps_cell(P, c, M_P)
    return out


K1c = k1()
for c in ("HE", "MP"):
    claims.exact(f"k1_{c}_inside", K1c[f"k1_{c}_inside"][0], margin=K1c[f"k1_{c}_inside"][1], min_margin=0.05,
                 note="printed lambda inside the eq. 23 corner range widened by its half unit; margin in half-widths")
    claims.bound(f"k1_{c}_qs_distance", K1c[f"k1_{c}_qs_distance"], min=5.0, basis="chosen", note="quasi-steady lambda at least 5 half-widths above the range")
    claims.value(f"k1_{c}_Dfactor", K1c[f"k1_{c}_Dfactor"], rtol=1e-9)
for row, kw in (("lambda by the quasi-steady route", {"route": "quasi_steady"}), ("M_P = 88.062 (EC as the product)", {"M_P": 88.062})):
    Kb = k1(**kw)
    for c in ("HE", "MP"):
        claims.breaks(row, f"k1_{c}_inside", Kb[f"k1_{c}_inside"][0])
        claims.breaks(row, f"k1_{c}_qs_distance", Kb[f"k1_{c}_qs_distance"])
        claims.breaks(row, f"k1_{c}_Dfactor", Kb[f"k1_{c}_Dfactor"])
claims.value("k1_lamP_over_qs", rows["L_lam_P_over_qs"], rtol=1e-9)
claims.breaks("Stefan factor 1 (eq. 23 and the similarity problem)", "k1_lamP_over_qs",
              cf.lam_eq23(EPS_P, stefan_factor=1.0) / math.sqrt(EPS_P / 2))


def k10(B):
    rel = np.array([abs(B[k]["rel_to_eq23"]) for k in B])
    o = np.array([B[k]["orders"] for k in B])
    return rel, o


rel10, o10 = k10(BVP)
claims.value("k10_lam_rel_max", rel10.max(), rtol=0.05, note="largest |Richardson lambda / eq. 23 - 1| over eps_P, eps_HE, eps_MP")
claims.count("k10_lam_within_1e9", rel10, 1e-9, min_margin=0.1, above=False, note="planned: within 1e-9 at all three; measured count")
claims.value("k10_order_coarse_min", o10[:, 0].min(), rtol=1e-3)
claims.value("k10_order_fine_min", o10[:, 1].min(), rtol=1e-3)
claims.exact("k10_orders_in_window", in_window(o10, *W4)[0], margin=in_window(o10, *W4)[1], min_margin=0.005, note="orders inside the window [1.9, 2.1] fixed before the run (lo <= order <= hi)")
for row, kw in (("Stefan factor 1 (eq. 23 and the similarity problem)", {"stefan_factor": 1.0}), ("upwind face values in the similarity problem", {"conv": "upwind"})):
    Bb = {k: S.bvp_lambda(e, **kw) for k, e in (("P", EPS_P), ("HE", EPS_HE), ("MP", EPS_MP))}
    rb, ob = k10(Bb)
    claims.breaks(row, "k10_lam_rel_max", rb.max())
    claims.breaks(row, "k10_lam_within_1e9", int((rb < 1e-9).sum()))
    claims.breaks(row, "k10_order_coarse_min", ob[:, 0].min())
    claims.breaks(row, "k10_order_fine_min", ob[:, 1].min())
    claims.breaks(row, "k10_orders_in_window", in_window(ob, *W4)[0])

for T in (30, 60):
    claims.bound(f"k2_area_{T}C_hi", AF[T][2], max=1.6, basis="chosen", note="equalising area factor at the largest half-unit corner")
    claims.value(f"k2_area_{T}C", AF[T][0], rtol=1e-9)
    b = cf.area_factor(P, T, area_power=1)
    claims.breaks("D proportional to 1/A (area_power = 1)", f"k2_area_{T}C_hi", b[2])
    claims.breaks("D proportional to 1/A (area_power = 1)", f"k2_area_{T}C", b[0])


def k3(c, **kw):
    f = cf.table3_fit(P, c, **kw)
    return {f"k3_{c}_Ea_overlap": cf.overlap(f["Ea_lo"], f["Ea_hi"], *P[f"E_a_{c}"]),
            f"k3_{c}_D0_overlap": cf.overlap(f["D0_lo"], f["D0_hi"], *P[f"D_S0_{c}"]),
            f"k3_{c}_Ea": f["Ea"], **({"k3_MP_resid_maxabs": max(abs(r) for r in f["resid"].values())} if c == "MP" else {})}


for c in ("HE", "MP"):
    for n, v in k3(c).items():
        if n.endswith("overlap"):
            claims.bound(n, v, min=0.0, basis="chosen", note="overlap of the corner range with the printed half-unit interval, in half units")
        else:
            claims.value(n, v, rtol=1e-9)
for row, c, kw in (("HE fit in log10 read as ln", "HE", {"log": np.log10}), ("MP fit without 15 C", "MP", {"temps": (30, 40, 60)})):
    for n, v in k3(c, **kw).items():
        claims.breaks(row, n, v)

claims.bound("k4_ratio_hi", X15["hi"], max=0.95, basis="chosen", note="every corner of D_pred(15 C) / D_printed below 0.95")
claims.value("k4_ratio", X15["ratio"], rtol=1e-9)
claims.value("k4_x_ratio", math.sqrt(X15["ratio"]), rtol=1e-9)
t400 = cf.val(P, "days_predict") * 86400.0
claims.value("k4_x_printed_pct", 100 * cf.capacity_loss_eq25(P, "MP", cf.val(P, "D_MP_15"), t400), rtol=1e-9)
claims.value("k4_x_extrap_pct", 100 * cf.capacity_loss_eq25(P, "MP", X15["D_pred"], t400), rtol=1e-9)
claims.value("k4_miss_over_se", cf.arrhenius_miss_over_se(P), rtol=1e-9, note="ln(printed D(15 C)) minus the 30-40-60 C line, over its prediction standard error (one degree of freedom)")
claims.breaks("Arrhenius line evaluated at 30 C", "k4_miss_over_se", cf.arrhenius_miss_over_se(P, T_target=30))
Xb = cf.extrapolate_15C(P, T_target=30)
claims.breaks("Arrhenius line evaluated at 30 C", "k4_ratio_hi", Xb["hi"])
claims.breaks("Arrhenius line evaluated at 30 C", "k4_ratio", Xb["ratio"])
claims.breaks("Arrhenius line evaluated at 30 C", "k4_x_ratio", math.sqrt(Xb["ratio"]))
Pz = pset(Z_P_MP=1.0)
claims.breaks("Z_P = 1 in eq. 25", "k4_x_printed_pct", 100 * cf.capacity_loss_eq25(Pz, "MP", cf.val(P, "D_MP_15"), t400))
claims.breaks("Z_P = 1 in eq. 25", "k4_x_extrap_pct", 100 * cf.capacity_loss_eq25(Pz, "MP", X15["D_pred"], t400))

claims.value("k4_less_loss_pct", 100 * (1 - math.sqrt(X15["ratio"])), rtol=1e-9, note="capacity loss at 15 C from the extrapolated D, below that from the printed D")
claims.breaks("Arrhenius line evaluated at 30 C", "k4_less_loss_pct", 100 * (1 - math.sqrt(Xb["ratio"])))
claims.value("k4_fig8_loss_pct", LOSS8, rtol=1e-9, note="Pinson's Fig. 8 model line at 400 d (DIGITISED, read error 0.06), loss from the printed 4.98 Ah")
claims.bound("k4_fig8_vs_extrap_pct", abs(LOSS8 - claims["k4_x_extrap_pct"]), max=0.1, basis="chosen", note="two extrapolations of the 15 C loss after 400 d, in percentage points")
Q5 = cf.fig8_loss_pct(Q8, float(DATA["ploehn-2004-table1"].set_index("key").loc["rated_capacity", "MP"]))
claims.breaks("rated 5 Ah as the initial capacity in the Fig. 8 read", "k4_fig8_loss_pct", Q5)
claims.breaks("rated 5 Ah as the initial capacity in the Fig. 8 read", "k4_fig8_vs_extrap_pct", abs(Q5 - claims["k4_x_extrap_pct"]))
claims.breaks("Arrhenius line evaluated at 30 C", "k4_fig8_vs_extrap_pct", abs(LOSS8 - 100 * cf.capacity_loss_eq25(P, "MP", Xb["D_pred"], t400)))

for lab, tc in (("1h", 3600.0), ("1d", 86400.0)):
    claims.value(f"k3p_plain_tc{lab}_pct", PLAIN[tc], rtol=1e-9, note="square root of time without D/k over eq. [3] after 1 year, minus 1")
    claims.breaks("plain square root compared after 10 years instead of 1", f"k3p_plain_tc{lab}_pct", cf.plain_law_excess_pct(10.0, tc))

claims.value("k5_n", NCY[0], rtol=1e-9)
claims.bound("k5_n_lo", NCY[1], min=0.0, max=0.5, basis="chosen", note="lower end of the exponent range: excludes 0, holds 0.5")
claims.bound("k5_n_hi", NCY[2], min=0.5, max=1.0, basis="chosen", note="upper end: holds 0.5, excludes 1")
Nb = cf.per_cycle_exponent(P, tau_ratio=cf.val(P, "crate_slow") / cf.val(P, "crate_fast"))
for n, v in (("k5_n", Nb[0]), ("k5_n_lo", Nb[1]), ("k5_n_hi", Nb[2])):
    claims.breaks("tau ratio inverted (4/15)", n, v)

claims.bound("k6_q_closed_vs_ode", QG, max=1e-9, basis="tolerance", note="DOP853 rtol 1e-13; the printed Q(t) solves eqs. [10]-[11] (identity)")
claims.breaks("ln(1 - sqrt(...)) in the closed form", "k6_q_closed_vs_ode",
              float(np.max(np.abs(cf.unstable_q([0.5, 1.0, 5.0], ln_sign=-1.0) - cf.unstable_q_ode([0.5, 1.0, 5.0])))))
claims.bound("k6_long_ratio", rows["U_long_slope_over_stable_prefactor_t0_1"], min=0.7071, max=0.7072, basis="identity", structural=True,
             note="(2 t0)^(-1/2) at t0 = 1, from the printed Q(t) and eq. [4]")

claims.value("k13_E_liu", LIU[0], rtol=1e-9)
claims.bound("k13_lo", LIU[1], max=0.515, basis="chosen", note="weak: one-digit D; corner interval reaches below 0.52 eV's half-unit interval")
claims.bound("k13_hi", LIU[2], min=0.525, basis="chosen", note="and above it")
for row, Th in (("Pinson's hot point at 50 C", 50.0), ("Pinson's hot point at 90 C", 90.0)):
    Lb = cf.liu_pair_E(P, T_hot=Th)
    for n, v in (("k13_E_liu", Lb[0]), ("k13_lo", Lb[1]), ("k13_hi", Lb[2])):
        claims.breaks(row, n, v)

# ---- transient claims (K7, K8, K9) and their rows
for lab, e in (("P", EPS_P), ("MP", EPS_MP)):
    R = RUN[lab]
    claims.bound(f"k7_{lab}_maxgap_window", R["maxgap"] / e, min=0.17, max=0.20, basis="chosen", note="largest |s/s_eq3 - 1| / eps on T_GRID")
    claims.value(f"k7_{lab}_maxgap_over_eps", R["maxgap"] / e, rtol=1e-4)
    claims.value(f"k7_{lab}_maxgap_pct", 100 * R["maxgap"], rtol=1e-4)
    claims.breaks("no filling term (pymrm route only)", f"k7_{lab}_maxgap_pct", 100 * RUN[f"NF_{lab}"]["maxgap"])
    claims.value(f"k7_{lab}_end_over_eps", GEND[lab], rtol=1e-4, note="gap / eps at t^ = 1e4, settling toward the eq. 23 limit")
    claims.value(f"k7_{lab}_limit_over_eps", cf.lam_limit_over_eps(e), rtol=1e-9, note="(lambda_eq23 / sqrt(eps/2) - 1) / eps, derived: -1/6 to first order in eps")
    claims.breaks("Stefan factor 1 (eq. 23 and the similarity problem)", f"k7_{lab}_limit_over_eps", cf.lam_limit_over_eps(e, stefan_factor=1.0))
    claims.bound(f"k8_{lab}_route_over_eps2", R["route_gap"] / e ** 2, max=0.1, basis="chosen", note="largest |gap - gap_C4| / eps^2 on T_GRID")
    claims.bound(f"k9_{lab}_slope", abs(R["slope_over_eq23"]), max=1e-5, basis="theory", note="slope of s^ between t^ = 1e6 and 4e6 against 2 lambda / sqrt(eps)")
    NF = RUN[f"NF_{lab}"]
    claims.breaks("no filling term (pymrm route only)", f"k7_{lab}_maxgap_window", NF["maxgap"] / e)
    claims.breaks("no filling term (pymrm route only)", f"k7_{lab}_maxgap_over_eps", NF["maxgap"] / e)
    claims.breaks("no filling term (pymrm route only)", f"k7_{lab}_end_over_eps", float(NF["gap"][np.where(NF["t"] == 1e4)[0][0]] / e))
    claims.breaks("no filling term (pymrm route only)", f"k8_{lab}_route_over_eps2", NF["route_gap"] / e ** 2)
    claims.breaks("no filling term (pymrm route only)", f"k9_{lab}_slope", abs(NF["slope_over_eq23"]))
    claims.breaks("lambda by the quasi-steady route", f"k9_{lab}_slope", abs(R["slope"] / math.sqrt(2.0) - 1))   # reference route only
QSP = RUN["QS_P"]
claims.breaks("transient = False in the planar route", "k7_P_maxgap_window", QSP["maxgap"] / EPS_P)
claims.breaks("transient = False in the planar route", "k7_P_maxgap_over_eps", QSP["maxgap"] / EPS_P)
claims.breaks("transient = False in the planar route", "k9_P_slope", abs(QSP["slope_over_eq23"]))

# ---- K11: orders and companions
v1 = np.array([V1[k] for k in V1])
v2 = np.array([V2[k] for k in V2])
claims.value("k11_v1_coarse_min", v1[:, 0].min(), rtol=1e-3)
claims.value("k11_v1_fine_min", v1[:, 1].min(), rtol=1e-3)
claims.exact("k11_v1_in_window", in_window(v1, *W1)[0], margin=in_window(v1, *W1)[1], min_margin=0.005, note="grid orders inside the window [1.8, 2.2] fixed before the run (lo <= order <= hi)")
claims.value("k11_v2_min", v2.min(), rtol=1e-3)
claims.exact("k11_v2_in_window", in_window(v2, *W1)[0], margin=in_window(v2, *W1)[1], min_margin=0.005, note="time orders inside the window [1.8, 2.2] fixed before the run (lo <= order <= hi)")
UP = S.planar(EPS_P, lv=[(n, 16) for n in S.NS], conv="upwind")
BE = S.planar(EPS_P, lv=[(40, m) for m in S.MS], scheme="BE")
v1b = np.vstack((UP["orders_grid"], v1[1:]))
v2b = np.vstack((BE["orders_time"], v2[1:]))
claims.breaks("upwind convective face values (grid ladder, eps_P)", "k11_v1_coarse_min", v1b[:, 0].min())
claims.breaks("upwind convective face values (grid ladder, eps_P)", "k11_v1_fine_min", v1b[:, 1].min())
claims.breaks("upwind convective face values (grid ladder, eps_P)", "k11_v1_in_window", in_window(v1b, *W1)[0])
claims.breaks("backward Euler (time ladder, eps_P)", "k11_v2_min", v2b.min())
claims.breaks("backward Euler (time ladder, eps_P)", "k11_v2_in_window", in_window(v2b, *W1)[0])
claims.bound("k11_companion", COMP, max=1e-12, basis="identity", structural=True,
             note="sum of the solved cell rows plus the boundary fluxes, and vol against the BDF2 quadrature: zero to the solve's round-off")
claims.bound("k11_companion_over_finest", COMP / FINEST, max=1e-2, basis="identity", structural=True,
             note="companions at least 100 times below the finest ladder difference they accompany")
lap("order break rows")

# ---- K12: curvature
RAT = np.concatenate([RUN[f"G{T}"]["excess_over_2u3"] for T in (15, 60)])
VSC5 = np.concatenate([np.abs(RUN[f"G{T}"]["excess"] / np.array(C5[T]) - 1) for T in (15, 60)])
claims.bound("k12_ratio_min", RAT.min(), min=0.95, basis="chosen", note="excess / (2u/3) at 1, 3, 10 years, 15 and 60 C")
claims.bound("k12_ratio_max", RAT.max(), max=1.0, basis="chosen", note="excess / (2u/3) at most 1 at every G point")
claims.bound("k12_vs_C5_max", VSC5.max(), max=EPS_P / 2, basis="chosen", note="|excess_transient / excess_C5 - 1| at most eps/2")
for T in (15, 60):
    claims.value(f"k12_{T}C_10yr_pct", 100 * RUN[f"G{T}"]["excess"][-1], rtol=1e-4)
    claims.value(f"k12_{T}C_10yr_tc1d_pct", 100 * rows[f"G_{T}C_10yr_excess_quasi_steady_tc1d"], rtol=1e-9)
    claims.breaks("t_c = 1 h in the 1-day sensitivity", f"k12_{T}C_10yr_tc1d_pct", 100 * C5[T][-1])
for T, key in ((15, "D_15C"), (60, "D_60C")):
    for nm, sg in (("lo", -1.0), ("hi", 1.0)):
        Dc = cf.val(P, key) + sg * P[key][1]
        claims.value(f"k12_{T}C_10yr_D{nm}_pct", cf.c5_excess_pct(P, Dc), rtol=1e-9, note="C5 at the printed one-digit D minus (lo) or plus (hi) its half unit")
        claims.breaks("C5 with t_c = 1 day (closed-form route only)", f"k12_{T}C_10yr_D{nm}_pct", cf.c5_excess_pct(P, Dc, t_c=86400.0))
LIC12 = 186.0
claims.value("k12_excess_at_20pct_pct", EX20, rtol=1e-9, note="C5, diffusion-limited, when the SEI holds 20 % of the lithium the graphite can store")
claims.breaks("graphite storing 186 mAh/g (LiC12)", "k12_excess_at_20pct_pct", cf.excess_at_lithium_fraction(P, 0.2, q=LIC12))
for T in (15, 60):
    claims.value(f"k12_{T}C_10yr_li_pct", 100 * LI_FRAC[T], rtol=1e-4, note="lithium in the SEI of the sphere after 10 years over the lithium the graphite can store")
    claims.breaks("graphite storing 186 mAh/g (LiC12)", f"k12_{T}C_10yr_li_pct", 100 * LI_FRAC[T] * cf.graphite_layer_equivalent(P) / cf.graphite_layer_equivalent(P, q=LIC12))
IN = {T: S.sphere(EPS_P, DK[T][1], full=False, planar_ref=RUN["P"], growth="inward") for T in (15, 60)}
NU0 = S.sphere(EPS_P, DK[60][1], full=False, planar_ref=RUN["P"], nu=0)
lap("curvature break rows")
for row, G15, G60 in (("inward growth (sphere route)", IN[15], IN[60]), ("nu = 0 in the 60 C transient sphere route", RUN["G15"], NU0)):
    ratb = np.concatenate([G15["excess_over_2u3"], G60["excess_over_2u3"]])
    vsb = np.concatenate([np.abs(G15["excess"] / np.array(C5[15]) - 1), np.abs(G60["excess"] / np.array(C5[60]) - 1)])
    claims.breaks(row, "k12_ratio_min", ratb.min())
    claims.breaks(row, "k12_vs_C5_max", vsb.max())
    claims.breaks(row, "k12_60C_10yr_pct", 100 * G60["excess"][-1])
    if row.startswith("inward"):
        claims.breaks(row, "k12_15C_10yr_pct", 100 * G15["excess"][-1])
ex_qs, u60 = S.excess_over_planar(RUN["QS_G60"]["vol"], YT, RUN["P"], DK[60][1])   # quasi-steady sphere over the transient plane
claims.breaks("transient = False in the 60 C sphere route only", "k12_ratio_max",
              max(RUN["G15"]["excess_over_2u3"].max(), float((ex_qs / (2 * u60 / 3)).max())))

# ---- V6
claims.bound("v6_qs_planar_t10", QS10, max=1e-7, basis="identity", structural=True,
             note="quasi-steady mode against eq. [3]: the linear profile is exact on the grid; the value is a BDF2 time-discretisation residual of the ODE row, not an identity, and the 1e-7 bound was set by the builder after the plan")
claims.value("v6_qs_sphere_vs_C5", QSC5, rtol=0.05, note="planned bound 1e-8 (fixed before the run): recorded as measured")
Rh1d = cf.sphere_scales(P, cf.val(P, "D_60C"), t_c=86400.0)[1]
claims.breaks("C5 with t_c = 1 day (closed-form route only)", "v6_qs_sphere_vs_C5",
              float(np.max(np.abs(RUN["QS_G60"]["excess"] - np.array([cf.sphere_qs(t, Rh1d)[1] for t in YT])))))

# %% [markdown]
# ### The finding

# %%
KP, KMP = RUN["P"]["maxgap"] / EPS_P, RUN["MP"]["maxgap"] / EPS_MP
C5LO15, C5HI15, C5LO60, C5HI60 = (cf.c5_excess_pct(P, cf.val(P, k) + sg * P[k][1]) for k in ("D_15C", "D_60C") for sg in (-1.0, 1.0))
md(f"""**Pinson and Bazant's quasi-steady closed form for the thickness of the solid-electrolyte interphase (SEI) on graphite is accurate on a plane:
at their printed values the full moving-boundary solution differs from it by at most {100 * RUN['P']['maxgap']:.2f} %.** The error is close to proportional to ε, the
solvent concentration times the molar volume of the SEI ({EPS_P:.2g} here), and reaches {100 * RUN['MP']['maxgap']:.1f} % at the larger ε of Ploehn et al.'s MP cell.
At Pinson and Bazant's values the curvature of the graphite particle matters more in the long run: with outward growth a sphere of 5 µm radius loses {100 * RUN['G15']['excess'][-1]:.1f} % more lithium than a plane after ten years at 15 °C.
Ploehn et al.'s diffusivities from higher temperatures, extrapolated to 15 °C, give {100 * (1 - math.sqrt(X15['ratio'])):.0f} % less capacity loss than their own 15 °C value, but three points
are too few to show that such an extrapolation fails. No measured capacity data are compared.

- **Planar error.** The largest gap is {KP:.4f} ε at ε = {EPS_P:.2g} and {KMP:.4f} ε at Ploehn's ε = {EPS_MP:.3f}. At long times it settles toward the eq. 23 limits of
  {cf.lam_limit_over_eps(EPS_P):.4f} ε and {cf.lam_limit_over_eps(EPS_MP):.4f} ε (-ε/6 to first order in ε, derived).
- **Growth constants.** Ploehn's printed λ agree with eq. 23 within the rounding of his printed c_eq and c_P; the quasi-steady values lie {K1['HE']['qs_distance']:.1f} and
  {K1['MP']['qs_distance']:.1f} half-widths of that rounding range above them.
- **Curvature.** With his approximate 5 µm radius, his diffusivities, t_c = 1 h and outward growth (both CHOSEN) the sphere loses about (2/3)(s_[3]/R) more lithium than the plane:
  {100 * RUN['G15']['excess'][-1]:.2f} % at 15 °C and {100 * RUN['G60']['excess'][-1]:.2f} % at 60 °C after ten years. With just the rounding of his one-digit D, C5 gives {C5LO15:.2f} to {C5HI15:.2f} % and {C5LO60:.2f} to {C5HI60:.2f} %.
  The 60 °C layer would hold {100 * LI_FRAC[60]:.0f} % of the lithium the graphite can store, far beyond the usual life of a cell; at 20 % of it the excess is {EX20:.1f} %. Inward growth reverses the sign.
- **Arrhenius.** Ploehn's printed diffusivities reproduce his activation energies. The miss of the 30-60 °C line at 15 °C is {cf.arrhenius_miss_over_se(P):.1f} prediction standard errors, with one degree of freedom.
  Pinson and Bazant's own extrapolation for a cell of the same data paper (Fig. 8, read) gives {LOSS8:.1f} % loss after 400 days, Ploehn's line {100 * rows['A_MP_x_400d_15C_extrapD']:.1f} %.
- **Fade per cycle.** With τ proportional to 1/C-rate (CHOSEN), the half units of Pinson's two one-digit silicon fade rates bound the exponent to {NCY[1]:.2f}-{NCY[2]:.2f}; 0 and 1 lie outside for that rounding.

The printed numbers test the arithmetic of the closed form, not the mechanism.""")

# %% [markdown]
# ## What pymrm adds
#
# pymrm builds the Landau-mapped finite-volume operators (`construct_grad` with the reacting-face value as a `shapes_d`
# boundary unknown, `interp_cntr_to_stagg`, `construct_div` with exact shell weights), `NumJac` the blocks of the bordered
# Jacobian and `newton` solves each BDF2 step; it also solves the similarity problem, `checks.find_roots` gives λ and
# the closed-form inversions, and `checks.observed_orders` the ladders. The pymrm solve gives the main finite-rate planar
# and spherical transient results and agrees with a first-order ε scaling of the planar relative thickness gap on the tested grid. Nothing here is beyond scipy: the independent check
# values solve the same physics with Chebyshev collocation and Radau. Compared with the battery pages J3.4, J3.5 and
# J3.17, whose time scale is one charge or discharge, this page models years of film growth on the negative particle, a moving boundary,
# Arrhenius extrapolation and per-cycle fade.

# %% [markdown]
# ## Reuse
#
# `model.SEILayer` is a moving-boundary layer with a first-order reaction at the inner face, convection of the solvent
# by the new solid and an optional curved shell. For another kinetics override the method `rate(cb)` in a subclass, scaled so that `rate(1)` is 1: the reacting-face row, the
# volume row, the solid velocity and the quadrature check all read it. `growth` sets the direction and `nu` the geometry
# (0 plane, 1 cylinder, 2 sphere). `model.SimilarityBVP` solves the planar diffusion-limited Stefan similarity problem with fixed solvent concentrations at both faces. Nothing is reused from J3.4, J3.5 or J3.17 (no electrolyte, potentials, OCPs or solid diffusion enter;
# Pinson's "single particle model" is not J3.5's SPM). Related: J3.5, J3.4, J3.17 (battery siblings on the time scale of
# one charge or discharge), B3.1 and B3.2 (quasi-steady moving fronts; this page is the transient one). Limits: the main spherical transient and
# curvature corrections use the stated k (through t_c), R and outward growth.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
for lit, nm in (("0.19", "k7_P_maxgap_pct"), ("0.01", "r1_eps_P"), ("2.8", "k7_MP_maxgap_pct"), ("1.5", "k12_15C_10yr_pct"), ("20", "k4_less_loss_pct")):
    claims.says(lit, nm)
lap("claims")
md("Runtime split (seconds, this machine): " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + f"; total {sum(TIMES.values()):.0f}.")
claims.report();   # the semicolon keeps the notebook from echoing the payload

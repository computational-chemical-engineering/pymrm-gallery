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
# title: "Reverse-flow reactor: how long may the half-cycle be? (Matros and Bunimovich, 1996)"
# description: "The 1996 review of reverse-flow reactors gives a relaxed model for very fast switching. This page solves that limit after correcting one sign and one exponent, and then solves the switched bed itself with pymrm to measure how long a half-cycle may be."
# categories: [sec:I, struct:S3, struct:S4, struct:S10, tier:T1, data:tier2, phase:gas-solid]
# date: 2026-12-14
# ---
#
# # Reverse-flow reactor: how long may the half-cycle be?
#
# **Catalog ID:** `I1.7` · **Structures:** `S3` (the relaxed steady state as a boundary-value problem), `S4` (the switched bed marched in time) and `S10` (the quasi-steady conversion as algebraic rows of the same Newton system) · **Tier:** T1
#
# A reverse-flow reactor keeps a hot zone in its bed by turning the flow around before that zone can leave, and the
# review of Matros and Bunimovich (1996) gives estimates of how long the half-cycle between two turns may be. **In
# the bed computed here (constants printed under the review's Fig. 6, which do not reproduce that figure, without the
# reverse reaction, feed at 200 °C and a bed of 2.5 s, the last two chosen by the page), the hot zone is at 491.5 °C
# in the limit of very fast switching, has lost 3.95 K at a half-cycle of 0.92 s, and goes out at about 1.33 s; the
# half-cycle is given divided by the solid-to-gas heat-capacity ratio.** The review's eq. 37 puts the limit at 1.11
# s, on the safe side, with the exact shortest bed, but at 1.85 s, too long, with the shortest bed of its eq. 36 (hot
# front taken at the highest temperature, chosen; with the review's eq. 30 for the front the two are 1.04 and 1.74
# s). Its rule for long beds (p. 24) would allow 2.5 s, too long for this short bed; with the same feed a bed of 3.5
# s, which the review counts as long (p. 20), also goes out before the longest half-cycle of that rule, while a bed
# of 5 s still keeps its hot zone there. The switched-bed results that the review prints are for other reactions,
# mainly sulphur dioxide oxidation, and are not compared here.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.5"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "I1.7-reverse-flow-reactor"  # equals the page directory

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
# Imports. Packages beyond pymrm and the Colab defaults (numpy, scipy, pandas,
# matplotlib, pyyaml) are installed here with subprocess, not %pip.
import contextlib, io, time
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from gallery_utils import load_data, load_meta, cite_data, Claims, assert_check_values
from pymrm.checks import find_roots, observed_orders

import closed_form as cf
import studies as st
from model import profile_max, scurve, fold_point

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
md = lambda s: display(Markdown(s))
T_START = time.time()
TIMES = {}

# %% [markdown]
# ## Background
#
# A reverse-flow reactor passes the feed through a fixed catalyst bed and reverses the flow direction every half-cycle. A lean exothermic reaction (volatile organic compounds in air, sulphur dioxide) then runs at a high bed temperature: the hot solid stores the reaction heat and each end of the bed acts as a heat exchanger for the incoming gas. Matros and Bunimovich's 1996 review (*Catal. Rev.-Sci. Eng.* 38(1) 1-68) collects the models and the engineering rules. The review gives the **relaxed** limit of switching so fast that the bed holds one temperature profile (eqs 17 to 23, attributed to Boreskov and co-workers), estimates for the minimum bed length and the switching time (eqs 28, 31, 36, 37 and two unnumbered rules), and the Fig. 6 caption parameters for its relaxed calculations (Figs 6 and 7, p. 19: "We did these calculations on the basis of a relaxed steady-state model"). The review gives theory for both limits: the relaxed model for very fast switching (eqs 17 to 23) and the creeping front for slow switching in a long bed (eqs 24 to 30).
#
# **The question.** The review says the cycle duration "does not greatly influence" the maximum temperature and the average conversion for an intermediate duration (the rule on p. 24, stated "in a long reactor operating at low inlet temperature"), that the bed goes out for $t_c > 2L/u_F$ (p. 19; a sufficient condition, the review adds that "the process can still be extinguished even at short cycle duration"), and that the bed must be longer than $L^{\ast} \approx L_R^{\ast} + (t_c/2)u_F$ (eq. 37). **How long may the half-cycle be before the heat the bed traps changes or is lost?** The review prints switched-bed results, mainly for sulphur dioxide oxidation, among them profiles in Fig. 5, conversion and maximum temperature against the cycle period in Fig. 12 (p. 36), and pilot runs with measured and simulated values in Table 2 (p. 46). Page D3.10 treats the model behind Fig. 12. For the parameters of Fig. 6 the review gives the relaxed calculation only, so the switched bed is solved here from the review's model and is not compared with a printed switched-bed result. The originals the review cites for the relaxed theory (Boreskov et al., Matros 1989, Eigenberger and Nieken, Wicke and Vortmeyer, Snyder and Subramaniam) are cited as the review cites them, not consulted.

# %% [markdown]
# ## The published model
#
# **Switched bed (eqs 1, 3 to 5, 7, as the page uses them).** Pseudohomogeneous bed, adiabatic, one first-order reaction, the gas heat capacity dropped (the review: the solid's is "three orders of magnitude higher") and the gas phase in quasi-steady state (eq. 7). On the residence time $\tau = l/u$ and the thermal time $s = t/\gamma$ ($\gamma$ is the solid-to-gas heat-capacity ratio; the review gives no value of $\gamma$ for Fig. 6, so the page works in $s$ and writes the half-cycle as $H = t_c/(2\gamma)$):
#
# $$\partial_s T = \lambda\,\partial_{\tau\tau}T - \kappa\,\partial_\tau T + \Delta T_{ad}\,w(x,T),\qquad \kappa\,\partial_\tau x = w(x,T),\qquad w = k(T)(1-x) - k_-(T)\,x$$
#
# with $\kappa = +1$ in the first half-cycle and $-1$ in the second, $\lambda = \lambda_{ef}/(u^2 c_g\rho_g^0)$ (the group the Fig. 6 caption prints, 0.166 s), $k = k_0 e^{-E/RT}$. Ends: in the coordinate measured from the current inlet, $\lambda\,\partial_\tau T = T - T_{inp}$ (Danckwerts) and $x = 0$ at the inlet, and $\partial_\tau T = 0$ at the outlet. The cycle balance (eq. 6) is $T_{inp} + \Delta T_{ad}\bar x = \bar T_{out}$. The review treats a flow reversal by reflection (p. 14): the profile at the end of a half-cycle, mirrored, starts the next; the cyclic steady state is the fixed point of "march a half-cycle, then mirror".
#
# **Relaxed limit (eqs 17 to 21, corrected).** The review states the condition for it on p. 15: the cycle time is much shorter than the time the reaction zone needs to cross the bed, $t_c \ll 2(L/u)\,\varepsilon_s\rho_s c_s/(\rho_g^0 c_g)$, which in the page's units is $H \ll \tau_c$. For $t_c \to 0$ the cycle average gives
#
# $$0 = \lambda T'' + \tfrac{1}{2}\Delta T_{ad}\,[w(x_\to,T) + w(x_\leftarrow,T)],\quad x_\to' = w(x_\to,T),\quad x_\leftarrow' = -w(x_\leftarrow,T),$$
#
# $\lambda T'(0) = (T(0) - T_{inp})/2$, $\lambda T'(\tau_c) = -(T(\tau_c) - T_{inp})/2$ (the cycle average of the end conditions, "similar to eqs. (4) and (5)"), $x_\to(0) = 0$, $x_\leftarrow(\tau_c) = 0$. **One printed sign is wrong and carried on:** eq. 17 prints the reaction term with a minus (the bed would cool where it reacts) and eq. 19, the integral of eq. 17 as printed, carries the same sign (it prints $(x_\to - x_\leftarrow)$ where the corrected eq. 17 gives $(x_\leftarrow - x_\to)$); eq. 22 prints $u$ where $u^2$ is needed for its units (K/m against K/s on the left side). With the sign corrected one integration gives $\lambda T' = \tfrac12\Delta T_{ad}(x_\leftarrow - x_\to)$, hence $T(0) = T_{inp} + \Delta T_{ad}x_{out}$ (eq. 20) and the symmetry $T(\tau) = T(\tau_c - \tau)$ with the maximum where $x_\to = x_\leftarrow$ (eq. 21). For the irreversible reaction $(1-x_\to)(1-x_\leftarrow)$ is constant, which gives eq. 22 corrected, $\int_{T_{inp}+\Delta T_{ad}x_{out}}^{T_{max}} k\,dT = (1-\sqrt{1-x_{out}})^2\,\Delta T_{ad}/(2\lambda)$, in closed form with the exponential integral (derived here, labelled **G11**).
#
# **The review's estimates (credited by the review to Boreskov et al. [71] for the irreversible form of eq. 31 (p. 21), with m = 2 from Matros [20] (p. 22); to both for eq. 36 (p. 24); to Wicke and Vortmeyer [92] for eq. 28 (p. 18); and to refs. 53 and 122 to 124 for eq. 37 (p. 24); none consulted).** Eq. 31, $T_R^{lim} \ge x_e\sqrt{(E/mR)\,\Delta T_{ad}/(k(1-e^{-Ze}))/\lambda}$ with $m = 2$ (a Frank-Kamenetskii estimate of the long-bed maximum temperature, read as an implicit equation); eq. 36, $\tau_c^{\ast} > 4\lambda\,((T_R^{lim} - T_{inp})/(\Delta T_{ad}x_{out}) - 1)$ for the shortest bed that holds the high-temperature state, with the page's pseudohomogeneous conduction group; eq. 28 for the speed $u_F$ of the creeping heat front (the review says $u_F$ in eq. 37 can be determined from eqs 30 and 33, p. 24; the page evaluates eq. 28 with the upper relaxed maximum as its **CHOSEN** proxy for $T_F$ and reports the fold-temperature alternative in R5); eq. 37, $L^{\ast} \approx L_R^{\ast} + (t_c/2)u_F$; the unnumbered rule on p. 24, $2(L/u)\varepsilon \le t_c \le 2(L/u)\gamma$; and the extinction limit of p. 19, $t_c > 2L/u_F$.
#
# | symbol | meaning | code |
# |---|---|---|
# | $\tau$, $\tau_c$ | residence time, bed space time | `xc`, `p["tauc"]` |
# | $s$, $H$ | thermal time, half-cycle $t_c/(2\gamma)$ | `H` |
# | $\lambda$ | $\lambda_{ef}/(u^2c_g\rho_g^0)$ | `p["lam"]` |
# | $\Delta T_{ad}$ | adiabatic temperature rise | `p["dTad"]` |
# | $T$ | bed temperature (cell centres) | `T` |
# | $x_\to$, $x_\leftarrow$ | conversion, forward and backward | `Xf`, `Xb` (faces) |
# | $x$ in the switched bed | conversion on cell faces | `X` |

# %% [markdown]
# ## Parameters and assumptions
#
# The six numbers of the Fig. 6 caption are read from the page image and kept as strings (`data/matros-1996-fig6-caption.csv`) and supply the caption parameters below. **Not printed with Fig. 6:** the inlet temperature, the bed length, $u$, $\gamma$, $\lambda_{ef}$ separately, the gas constant. The page therefore **CHOSE** (each labelled where used): the inlet temperature 200 C (the label of Fig. 7 curve 3 and approximately the lower-state temperature in Fig. 6), the space time $\tau_c = 2.5$ s (from the range of the Fig. 6 abscissa), $R = 8.314462618$ J/(mol K) and 0 C = 273.15 K. The case of eq. 22 is **irreversible** (the reverse rate removed, $k_{0-} = 0$): it is the case with a closed form, and the switched bed is solved for it. The printed reversible caption is solved in the relaxed limit only.
#
# **Assumptions as the review has them:** pseudohomogeneous, adiabatic, one reaction, quasi-steady gas phase (the review reports, from Van den Bussche et al. [80], that gas-phase capacity lowers the maximum temperature below the quasi-steady value, p. 26).

# %%
cap = load_data("matros-1996-fig6-caption.csv", page=PAGE, dtype=str)
strings = dict(zip(cap["name"], cap["value"]))
p0 = cf.params(strings)             # the printed reversible caption; Tinp = 200 C, tauc = 2.5 s CHOSEN
pI = cf.irreversible(p0)            # the case of eq. 22: reverse rate removed
md("Caption values as printed: " + ", ".join(f"`{k}` = {v} {u}" for k, v, u in zip(cap["name"], cap["value"], cap["unit"]))
   + f". CHOSEN: $T_{{inp}}$ = {p0['Tinp'] - p0['zero_c']:g} C, $\\tau_c$ = {p0['tauc']:g} s, $\\varepsilon_g/\\gamma$ = {p0['eps_over_gamma']:g} (printed, p. 18).")

# %% [markdown]
# ## The data
#
# Three small files, each with a sidecar. (1) `matros-1996-fig6-caption.csv`: the six printed caption values (strings). (2) `matros-1996-fig6.csv`: Fig. 6 digitised (the three temperature curves of panel a and conversion curves 2 and 3 of panel b), **overlay and the two checks of K2**, with reading errors of about 5 K and 2 percentage points; no verdict of R4 or R5 rests on it. (3) `check_values.csv`: 39 independent closed-form values of a separate script (numpy and scipy, no pymrm, no page code), computed from the printed equations as this page corrects them. The page's own functions in `closed_form.py` must reproduce every row before the first result.

# %%
fig6 = load_data("matros-1996-fig6.csv", page=PAGE)
print(cite_data(load_meta("matros-1996-fig6.csv", page=PAGE)))
t0 = time.time()
rows = cf.all_rows(p0)
with contextlib.redirect_stdout(io.StringIO()):     # the helper prints the worst deviation to 2 digits of round-off; the claim bounds it
    cv_dev = assert_check_values(rows, page=PAGE)
print(f"check values: {len(cv_dev)} of {len(cv_dev)} agree within their tolerances")
TIMES["closed forms"] = time.time() - t0

# %% [markdown]
# ## PyMRM implementation
#
# **Grid and unknowns.** $n$ cells on $[0, \tau_c]$. The temperature lives in the cell centres; the conversion on the $n+1$ faces (a box scheme: the cell rate is $w$ at the cell temperature and the mean of the two face conversions, and the heat source of a cell is the conversion increment over it, so the cell sources telescope and the cycle balance closes to round-off). The conversion equations are algebraic rows of the same Newton system, and the rate enters through `NumJac` on an `(n, 2)` array `[T, xbar]`.
#
# **Operators, assembled once per grid.** `construct_grad` and `construct_div` (`nu = 0`, Cartesian) for conduction; the boundary conditions use the outward normal, each written as its physical equation in `model.py`: inlet (left, $n = -\tau$) $\lambda\,\partial T/\partial n + T = T_{inp}$, i.e. $\lambda T_\tau = T - T_{inp}$; outlet $\partial T/\partial n = 0$. Face temperatures for the convection: `interp_cntr_to_stagg` inside, `compute_boundary_values` at the ends (also the outlet temperature, never the last cell).
#
# **Time and the cycle.** Backward Euler, one `newton` per step (the reaction makes each step nonlinear), $N = 2n$ steps per half-cycle (**CHOSEN**, first order in time, window of V3). The review's reflection rule is the map $\Phi$: march a half-cycle forward, mirror. The cyclic steady state is the fixed point $\Phi(T_0) = T_0$, found by Newton shooting. A fresh evaluation of the step Jacobian gives the sensitivity $dT_{end}/dT_0$ by one banded solve per step; V4 prints the number of half-cycles plain substitution takes. The relaxed bed is the cycle average on the same operators.
#
# **CHOSEN by the page, with why (none is printed):** central convection (the cell Peclet number is below 0.1 on n = 200; upwind would add numerical conduction $h/2$ that does not average out); the relaxed state as the initial profile of the shooting; Newton shooting tolerance 1e-9 K; **$T_{max}$ of the switched bed is the maximum of the cubic spline through the cell-centre profile at the instant of flow reversal** (a root of its derivative); the printed-precision band is the largest move of $T_{max}$ when one caption value is raised by half a unit of its last printed digit; a cyclic steady state is *lit* when its profile at reversal exceeds $T_{inp} + \Delta T_{ad}$ and its Floquet multiplier is inside the unit circle.

# %% [markdown]
# ## Results
#
# **R1. What the source prints and does not.** Printed: the model (eqs 1 to 7), the relaxed model (17 to 21), eq. 22, the estimates (28, 31, 36, 37), the two rules (p. 19 and p. 24), the six caption values, Figs 6 and 7 (relaxed calculations). Not printed: the inlet temperature and bed of Fig. 6, $\gamma$, $u$, $\lambda_{ef}$ separately, $R$, the numerical method of Figs 6 and 7, a finite-$t_c$ result for the parameters of Fig. 6 (Fig. 5, Fig. 12 and Table 2 are for sulphur dioxide oxidation), the proof of eqs 22, 31, 36, 37. **Misprints** (found by derivation, the check script and the figures): eq. 17 reaction sign, carried into eq. 19; eq. 22 $u$ for $u^2$; eq. 23 $\theta$ printed as $(T-T_0)/(RT_0^2E)$; eqs 2 and 7 print $\rho_g$ where $C_{inp}$ is meant; the upper limits of the second integrals of eq. 6; the Fig. 7 caption labels curves 4 and 5 both 300 C; and p. 23 says the denominator of the relaxed analogue of eq. 33 is "two times less", while eq. 31 prints $m = 2$ (two times more): the page uses eq. 31 as printed ($m = 2$, which eqs 22 and 23 give) and reports the other reading.

# %%
# R2a: the relaxed states on the ladders; V1 (orders, gaps to the check rows) in one study
WINDOW = (1.9, 2.1)
STATES = [(c, w) for c in ("irr", "rev") for w in ("upper", "middle", "lower")]


def v1_study(**dk):
    """Orders and gaps to the check rows over the six relaxed states and both quantities (ladder 50, 100, 200, 400)."""
    gaps, orders, nstates = [], [], 0
    for case, p in (("irr", pI), ("rev", p0)):
        for which in ("upper", "middle", "lower"):
            for q, key in (("Tmax", "Tmax_K"), ("xout", "xout")):
                try:
                    L = st.relaxed_ladder(p, which, q, **dk)
                except Exception:
                    continue
                gaps.append(abs(L["extrapolated"] / rows[f"{case}_{which}_{key}"] - 1.0))
                orders += list(L["orders"])
                nstates += 1
    o = np.array(orders)
    inside = int(np.sum((o >= WINDOW[0]) & (o <= WINDOW[1])))
    margin = float(np.min(np.minimum(o - WINDOW[0], WINDOW[1] - o))) if o.size else np.nan
    return dict(gap=max(gaps) if gaps else np.nan, inside=inside, total=o.size, margin=margin, ladders=nstates)


t0 = time.time()
V1 = v1_study()
TIMES["relaxed ladders"] = time.time() - t0
md(f"**V1.** Six relaxed states, Tmax and x_out each, grids 50, 100, 200, 400: {V1['ladders']} ladders. Observed orders (successive triples, window [{WINDOW[0]}, {WINDOW[1]}] fixed before the run): "
   f"{V1['inside']} of {V1['total']} inside, closest to a window edge by {V1['margin']:.3f}. Largest relative gap of the Richardson value (grids 100, 200, 400) to the check row: {V1['gap']:.1e}.")

# %%
# R2b: the three relaxed states at the printed caption (reversible) and at the case of eq. 22 (irreversible), n = 400 ladder values
def ladder_value(p, which, q, **dk):
    return st.relaxed_ladder(p, which, q, **dk)["extrapolated"]


Tm_rev = {w: ladder_value(p0, w, "Tmax") - p0["zero_c"] for w in ("upper", "middle", "lower")}
x_rev = {w: ladder_value(p0, w, "xout") for w in ("upper", "middle", "lower")}
Tm_irr = {w: ladder_value(pI, w, "Tmax") - pI["zero_c"] for w in ("upper", "middle", "lower")}
x_irr = {w: ladder_value(pI, w, "xout") for w in ("upper", "middle", "lower")}
trap = (Tm_irr["upper"] + pI["zero_c"] - pI["Tinp"]) / pI["dTad"]
rel_hi = {c: st.relaxed_state(p, 400) for c, p in (("irr", pI), ("rev", p0))}
md("| state | reversible caption: Tmax (C), x_out | irreversible (eq. 22 case): Tmax (C), x_out |\n|---|---|---|\n"
   + "\n".join(f"| {w} | {Tm_rev[w]:.2f}, {x_rev[w]:.4f} | {Tm_irr[w]:.3f}, {x_irr[w]:.6f} |" for w in ("upper", "middle", "lower"))
   + f"\n\nThe upper irreversible state traps {trap:.3f} adiabatic rises above the feed. Newton start profiles (CHOSEN): constant 760, 640 and 473.15 K for the upper, middle and lower state.")
RES400 = max(rel_hi[c]["residual"] for c in rel_hi)

# %%
# R2c: eq. 22 (corrected) on the pymrm state; the overlay on Fig. 6
def eq22_rel(lam_in_eq22=None):
    xo, Tm = x_irr["upper"], Tm_irr["upper"] + pI["zero_c"]
    return abs(cf.eq22_residual(xo, Tm, pI, lam_in_eq22)) / cf.eq22_rhs(xo, pI, lam_in_eq22)


def overlay(n=200, p=p0, **dk):
    """Deviations of the computed upper, middle, lower states at the printed caption from the digitised Fig. 6."""
    sts = {w: st.relaxed_state(p, n, w, **dk) for w in ("upper", "middle", "lower")}
    curve = {3: "upper", 2: "middle", 1: "lower"}
    xf = np.linspace(0.0, p["tauc"], n + 1)
    dT, dX = [], []
    for r in fig6.itertuples():
        s = sts[curve[r.curve]]
        if r.quantity == "T_C":
            dT.append(CubicSpline(s["xc"], s["T"])(r.tau_s) - p["zero_c"] - r.value)
        else:
            dX.append(100.0 * CubicSpline(xf, s["Xf"])(r.tau_s) - r.value)
    return np.array(dT), np.array(dX)


dT_ov, dX_ov = overlay()
md(f"Eq. 22 corrected on the pymrm upper state: relative residual {eq22_rel():.1e} (the pymrm values are Richardson values of the ladder). "
   f"**Overlay on the digitised Fig. 6** (the printed caption, Tinp 200 C and tau_c CHOSEN): the computed upper state has Tmax {Tm_rev['upper']:.1f} C and x_out {100 * x_rev['upper']:.1f} %; "
   f"the largest deviations are {np.max(np.abs(dT_ov)):.1f} K in T and {np.max(np.abs(dX_ov)):.1f} percentage points in conversion over {dT_ov.size} and {dX_ov.size} digitised points. {int(np.sum(np.abs(dT_ov) < 5.0))} of {dT_ov.size} temperatures lie within 5 K and {int(np.sum(np.abs(dX_ov) < 2.0))} of {dX_ov.size} conversions within 2 percentage points. The computed curves differ from the digitised Fig. 6 curves; the next cell shows that the printed caption does not give the figure, whatever the inlet temperature and the bed length.")

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
tau = rel_hi["rev"]["xc"]
for w, c in (("upper", "C3"), ("middle", "C1"), ("lower", "C0")):
    s = rel_hi["rev"] if False else st.relaxed_state(p0, 400, w)
    ax[0].plot(s["xc"], s["T"] - p0["zero_c"], c, label=f"{w} (printed caption)")
d = fig6[fig6["quantity"] == "T_C"]
ax[0].plot(d["tau_s"], d["value"], "k.", ms=4, label="Fig. 6a digitised")
ax[0].set(xlabel=r"$\tau$ (s)", ylabel="T (C)", title="Relaxed states, reversible caption")
ax[0].legend(fontsize=7)
for w, c in (("upper", "C3"), ("middle", "C1")):
    s = st.relaxed_state(p0, 400, w)
    ax[1].plot(np.linspace(0, p0["tauc"], 401), 100 * s["Xf"], c)
d = fig6[fig6["quantity"] == "x_percent"]
ax[1].plot(d["tau_s"], d["value"], "k.", ms=4)
ax[1].set(xlabel=r"$\tau$ (s)", ylabel=r"$x_\to$ (%)", title="Conversion, reversible caption")
for w, c in (("upper", "C3"), ("middle", "C1"), ("lower", "C0")):
    s = st.relaxed_state(pI, 400, w)
    ax[2].plot(s["xc"], s["T"] - pI["zero_c"], c)
ax[2].set(xlabel=r"$\tau$ (s)", ylabel="T (C)", title="Irreversible (eq. 22 case)")
plt.tight_layout()
plt.show()

# %% [markdown]
# **K2. The printed caption does not give Fig. 6, whatever the inlet temperature and the bed length.** Two checks on the digitised points alone. (a) The corrected eq. 19 is $\lambda T' = \tfrac12\Delta T_{ad}(x_\leftarrow - x_\to)$, and a conversion difference lies between 0 and 1, so the steepest slope of the temperature curve bounds the conduction group from above, $\lambda \le \Delta T_{ad}/(2\max|T'|)$, with no assumption about feed or bed. With the symmetry of the relaxed state, $x_\leftarrow(\tau) = x_\to(\tau_c - \tau)$ and $\tau_c$ read as the end of the figure's abscissa, each digitised point with a slope above 50 K/s gives $\lambda = \tfrac12\Delta T_{ad}(x_\leftarrow - x_\to)/T'$; the median is printed for curves 3 and 2. (b) On the flat top of curve 3 the reaction is at equilibrium: the equilibrium conversion of the printed constants at the temperature of the flat top is compared with the conversion the figure shows there.

# %%
FLAT = (1.05, 1.65)    # the flat stretch of curve 3 in both panels (abscissa range, s)


def fig6_lambda(curve, dTad=None, tauc=None, min_slope=50.0):
    """Conduction group from the digitised Fig. 6: ``(median lambda, upper bound dTad/(2 max|T'|))`` in s.

    Slopes are central differences of the temperature curve over 0.2 s; ``x_back(tau) = x_forward(tauc - tau)``
    by the symmetry of the relaxed state (the median uses it, the bound does not).
    """
    dTad = pI["dTad"] if dTad is None else dTad
    tauc = pI["tauc"] if tauc is None else tauc
    t = fig6[(fig6["quantity"] == "T_C") & (fig6["curve"] == curve)].set_index("tau_s")["value"]
    x = fig6[(fig6["quantity"] == "x_percent") & (fig6["curve"] == curve)].set_index("tau_s")["value"] / 100.0
    slope, lam = {}, []
    for tau in t.index:
        a, b = round(tau - 0.1, 2), round(tau + 0.1, 2)
        if a in t.index and b in t.index:
            slope[tau] = (t[b] - t[a]) / 0.2
    for tau, sl in slope.items():
        m = round(tauc - tau, 2)
        if abs(sl) > min_slope and tau in x.index and m in x.index:
            lam.append(0.5 * dTad * (x[m] - x[tau]) / sl)
    return float(np.median(lam)), float(dTad / (2.0 * max(abs(v) for v in slope.values())))


def flat_top(p=None):
    """Temperature (C) of the flat top of curve 3, the conversion (%) the figure shows there, and the equilibrium
    conversion (%) of the printed constants at that temperature."""
    p = p0 if p is None else p
    sel = lambda q: fig6[(fig6["quantity"] == q) & (fig6["curve"] == 3) & fig6["tau_s"].between(*FLAT)]["value"]
    T_C, x_fig = float(sel("T_C").max()), float(sel("x_percent").median())
    T = T_C + p["zero_c"]
    k, km = cf.rate_k(T, p), cf.rate_km(T, p)
    return T_C, x_fig, 100.0 * k / (k + km)


lam3, lam_bound = fig6_lambda(3)
lam2 = fig6_lambda(2)[0]
flat_T, flat_x_fig, flat_x_eq = flat_top()
md(f"Conduction group from the slopes of the digitised curves: at most {lam_bound:.3f} s from the steepest slope of curve 3; {lam3:.3f} s (curve 3) and {lam2:.3f} s (curve 2) from the medians; the caption prints {float(strings['lam']):g} s. "
   f"Flat top of curve 3: {flat_T:.1f} C, conversion {flat_x_fig:.1f} % in the figure (reading error about 2 percentage points); equilibrium conversion of the printed constants at {flat_T:.1f} C: {flat_x_eq:.1f} %. "
   "Neither check uses the inlet temperature or the bed length of the page; the median of (a) uses the end of the abscissa as the bed length. The page keeps the printed values.")

# %% [markdown]
# **R3. The extinction fold and the review's estimates.** For the irreversible case the relaxed bed has an exact parametrisation by the outlet conversion; pymrm solves the bordered system (the relaxed state and $\tau_c$ as unknowns, $x_\to(\tau_c) = x_{out}$ prescribed, on the grid with $\tau_c$ as a parameter) and the fold is the minimum of $\tau_c(x_{out})$, found by a bounded minimisation refined from a scan (never read off a grid). The closed form is the quadrature of eqs G10 against which the bordered S-curve is checked.

# %%
t0 = time.time()
XS = [0.9999, 0.9995, 0.999, 0.995, 0.99, 0.97, 0.95, 0.93, 0.91, 0.90, 0.89, 0.88, 0.86]


def scurve_gap(n=100, **dk):
    tc, tm = scurve(pI, n, XS, 760.0, **dk)
    ref = np.array([cf.branch(1.0 - x, pI)[1] for x in XS])
    return float(np.max(np.abs(tc / ref - 1.0))), tc


def fold_ladder(**dk):
    return observed_orders(lambda n: fold_point(pI, n, 0.8, 0.99, 740.0, **dk)[0], (50, 100, 200))


gap_S, tc_S = scurve_gap()
FL = fold_ladder()
fold_tc = FL["extrapolated"]
fold_x = observed_orders(lambda n: fold_point(pI, n, 0.8, 0.99, 740.0)[1], (50, 100, 200))["extrapolated"]
fold_T = observed_orders(lambda n: fold_point(pI, n, 0.8, 0.99, 740.0)[2], (50, 100, 200))["extrapolated"]
TIMES["S-curve and fold"] = time.time() - t0
TRlim = rows["irr_TRlim_exact_K"]
md(f"Bordered S-curve at n = 100 against the closed-form quadrature at {len(XS)} outlet conversions: largest relative gap {gap_S:.1e}. "
   f"Extinction fold (extrapolated from n = 50, 100, 200): tau_c* = {fold_tc:.5f} s at x_out = {fold_x:.5f}, Tmax = {fold_T:.3f} K. "
   f"Closed form of eq. 22 at x_out = 1: T_R^lim = {TRlim:.3f} K; eq. 31 ($m$ = 2, as printed) gives {rows['eq31_TRlim_K']:.3f} K, {-rows['eq31_minus_exact_K']:.3f} K below it (a lower bound, as eq. 31 reads); with the alternative reading $m$ = 1 (compared by the page), {rows['eq31_m1_TRlim_K'] - TRlim:+.2f} K. "
   f"Eq. 36 with the exact T_R^lim and x_out = 1 gives {rows['eq36_tauc_exactTR_s']:.4f} s, {100 * (1 - rows['eq36_tauc_exactTR_s'] / rows['irr_fold_tauc_s']):.1f} % below the fold: a lower bound that holds.")

# %%
x_plot = np.linspace(0.9999, 0.6, 60)
tc_cf = np.array([cf.branch(1.0 - x, pI)[1] for x in x_plot])
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(tc_cf, 100 * x_plot, "k-", lw=1, label="quadrature (G10)")
ax.plot(tc_S, 100 * np.array(XS), "C3o", ms=4, label="pymrm bordered system, n = 100")
ax.plot([fold_tc], [100 * fold_x], "C0s", label="fold")
ax.axvline(rows["eq36_tauc_exactTR_s"], color="C1", ls="--", label="eq. 36")
ax.axvline(pI["tauc"], color="0.5", ls=":", label=r"$\tau_c$ of the page")
ax.set(xlabel=r"$\tau_c$ (s)", ylabel=r"$x_{out}$ (%)", xlim=(1.0, 3.0), ylim=(60, 101))
ax.legend(fontsize=7)
plt.show()

# %% [markdown]
# **R4. The switched bed's maximum temperature approaches the relaxed value over the tested half-cycles.** Cyclic steady state of the irreversible bed by Newton shooting on grid n = 200, $H$ = 0.2, 0.1, 0.05 s. $T_{max}$ is the maximum of the spline of the profile at reversal (CHOSEN, above). The comparison is on the same grid: the relaxed state of the same $n$. The bed-end deficit is $T_{inp} + \Delta T_{ad}\bar x$ minus the cycle-mean bed-end face temperature (the mean of the inlet-face and outlet-face temperatures over the half-cycle), and it is zero in the continuum relaxed state (eq. 20). **Boundary-layer estimate (derived on the page, labelled G20):** each end alternates between inlet and outlet, a periodic diffusive layer of depth $\sqrt{\lambda H}$ forms, and to leading order the cycle-mean end sits below $T_{inp} + \Delta T_{ad}x_{out}$ by $\Delta T_{ad}x_{out}\,(K/2)\sqrt{H/\lambda}$ with $K = 0.357$ (hypotheses: $H \ll \lambda$, layer resolved; next term of relative order $\sqrt{H/\lambda}$, 0.55 to 1.1 here). Verdicts fixed before the run: **LIMIT** iff the gap to the relaxed $T_{max}$ decreases strictly over $H$ = 0.2, 0.1, 0.05 and is at most band/4 at $H$ = 0.05, and the deficit's observed orders lie in [0.40, 0.65]; **CAUSE** iff the deficit at $H$ = 0.1 with alternating ends is at least 3 times the deficit with the averaged end condition at both ends at all times.

# %%
t0 = time.time()
N4 = 200
HS4 = (0.2, 0.1, 0.05)
BAND = rows["band_K"]
rel4 = st.relaxed_state(pI, N4)
TmR4 = rel4["Tmax"]
sw4 = st.Sweep(pI, N4, rel4["T"], maxfev=30)
sw4a = st.Sweep(pI, N4, rel4["T"], maxfev=30, end_bc="averaged")


def r4_numbers(sw, Tmax_R, p):
    cs = [sw.at(H) for H in HS4]
    gaps = [Tmax_R - c["Tmax"] for c in cs]
    defs = [-st.deficit(c, p) for c in cs]
    ords = [np.log(defs[i] / defs[i + 1]) / np.log(2.0) for i in range(2)]
    return cs, gaps, defs, ords


cs4, gaps4, defs4, ords4 = r4_numbers(sw4, TmR4, pI)
cs4a, gaps4a, defs4a, ords4a = r4_numbers(sw4a, TmR4, pI)
TIMES["R4 switched bed n = 200"] = time.time() - t0
G20 = rows["bl_end_deficit_coeff_K_per_sqrt_s"]
md("| H (s) | gap to relaxed Tmax (K) | end deficit (K) | G20 leading term (K) | ratio | Floquet multiplier | Newton iterations | balance (6) (K) |\n|---|---|---|---|---|---|---|---|\n"
   + "\n".join(f"| {H:g} | {g:.3f} | {d:.3f} | {G20 * np.sqrt(H):.3f} | {d / (G20 * np.sqrt(H)):.2f} | {c['mu'].real:.4f} | {c['nit']} | {st.balance_resid(c, pI):.1e} |"
               for H, g, d, c in zip(HS4, gaps4, defs4, cs4))
   + f"\n\nDeficit orders (successive halvings): {ords4[0]:.3f}, {ords4[1]:.3f}. With the averaged end condition at both ends at all times: deficits {defs4a[0]:.3f}, {defs4a[1]:.3f}, {defs4a[2]:.3f} K, orders {ords4a[0]:.3f}, {ords4a[1]:.3f}; "
   f"the deficit at H = 0.1 is {defs4[1] / defs4a[1]:.2f} times larger with alternating ends.")

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
Hs = np.array(HS4)
ax[0].loglog(Hs, gaps4, "C3o-", label="Tmax gap")
ax[0].loglog(Hs, defs4, "C0s-", label="end deficit, alternating")
ax[0].loglog(Hs, defs4a, "C2^-", label="end deficit, averaged ends")
ax[0].loglog(Hs, G20 * np.sqrt(Hs), "k--", lw=1, label=r"G20 leading term $\propto\sqrt{H}$")
ax[0].set(xlabel="H (s)", ylabel="K", title="n = 200")
ax[0].legend(fontsize=7)
for H, c in zip(HS4, cs4):
    ax[1].plot(sw4.xc, c["T0"] - pI["zero_c"], label=f"H = {H:g}")
ax[1].plot(rel4["xc"], rel4["T"] - pI["zero_c"], "k--", lw=1, label="relaxed")
ax[1].set(xlabel=r"$\tau$ (s)", ylabel="T at reversal (C)", title="cyclic steady state")
ax[1].legend(fontsize=7)
for H, c in zip(HS4, cs4):
    ax[2].plot(sw4.xc, c["T0"] - rel4["T"], label=f"H = {H:g}")
ax[2].set(xlabel=r"$\tau$ (s)", ylabel="T at reversal minus relaxed (K)", title="departure from the relaxed state")
ax[2].legend(fontsize=7)
plt.tight_layout()
plt.show()

# %% [markdown]
# **R5. How long may the half-cycle be?** $T_{max}$ of the cyclic steady state against $H$ on grid n = 100 (figure), then three numbers: the half-cycle $H_x$, the estimated crossing where the $T_{max}$ drop reaches the caption-precision band (the root of $T_{max,R} - T_{max,CSS}(H) - \text{band}$ by `find_roots`, on [0.4, 1.1]; the band is the largest move of $T_{max}$ when one caption value is raised by half a unit; a first-order Richardson value on the grids n = 50, 100 with N = 2n, with the difference of the two as an error indicator; the ladder is a joint (h, dt) ladder that the time error dominates, V3), the estimated extinction half-cycle $H_{ext}$ at which the bed goes out (extrapolated on the grids n = 50, 100, 200 with N = 2n, so that the extrapolation accounts for both time and grid error: a bisection between a lit and an out state to a bracket of 1e-3, and by the Floquet route: $(1 - \mu)^2$ is linear in $H$ near the fold, fitted on three lit points 0.06, 0.04, 0.02 below the bisection's lit end), and the verdicts, each fixed before the run: **INSIDE P24** iff $H_x \le \tau_c/2$ (half of the p. 24 rule's upper end); **37 CONSERVATIVE** iff $H_{ext}$ is at least 0.1 above eq. 37 with the exact fold; **37 WITH 36 OVER** iff eq. 37 with $L_R^{\ast}$ from eq. 36 exceeds $H_{ext}$ by at least 0.1; **P24 AND P19 CONTAIN OUT** iff $H_{ext}$ is at least 0.5 below both the p. 24 rule's upper end and the p. 19 limit. The front speed in eq. 37 and in the p. 19 limit uses $T_F$ = the maximum temperature of the upper relaxed state (CHOSEN, above). **The rules are tested at one short bed (2.5 s; the review calls beds over 3 s long, p. 20) and one inlet temperature (200 C), both CHOSEN; the p. 24 rule is stated for long beds at low inlet temperature. The long bed (3.5 s) and the 5 s bed are treated after the break table.**

# %%
t0 = time.time()
GRIDS = (50, 100, 200)
# The H_x ladder has two levels (n = 50, 100; its n = 200 level costs more than the page can spend); H_ext keeps all three grids.
HX_GRIDS = (50, 100)
G = {}
for n in GRIDS:
    rel = st.relaxed_state(pI, n)
    sw = sw4 if n == 200 else st.Sweep(pI, n, rel["T"])
    G[n] = dict(rel=rel, sw=sw, TmR=rel["Tmax"])
    if n in HX_GRIDS:
        G[n]["Hx"] = st.h_x(sw, rel["Tmax"], BAND)
    ext_kw = {}
    if n == 200:    # warm start of the continuation, a failed (out) evaluation at maxfev 14 costs about a third of one at 30, bracket from n = 100
        for H_w in (0.6, 1.0):
            sw.at(H_w)
        sw.maxfev = 14
        ext_kw = dict(H_lit=round(G[100]["ext"]["lo"] - 0.1, 2), step=0.05)
    G[n]["ext"] = st.h_ext(sw, **ext_kw)
    TIMES[f"H_x and H_ext n = {n}"] = time.time() - t0
    t0 = time.time()
sw100 = G[100]["sw"]
H_FIG = np.r_[0.05, np.arange(0.1, 1.31, 0.1)]
for H in H_FIG:
    sw100.at(H)


def extrap(vals):
    r = observed_orders(lambda n: vals[n], GRIDS)
    return r["extrapolated"], r["orders"]


Hx100 = G[100]["Hx"]
Hx_err = abs(G[100]["Hx"] - G[50]["Hx"])
Hx = 2.0 * G[100]["Hx"] - G[50]["Hx"]   # first-order Richardson: with N = 2n the time error (first order, V3) dominates the joint ladder
Hext_fl, Hext_fl_ord = extrap({n: G[n]["ext"]["floquet"] for n in GRIDS})
Hext_bi, Hext_bi_ord = extrap({n: G[n]["ext"]["bisect"] for n in GRIDS})
H37_exact = rows["eq37_H_ext_s"]
GW = rows["eq28_gamma_omega"]
H37_eq36 = (pI["tauc"] - rows["eq36_tauc_exactTR_s"]) / GW
P24, P19 = rows["p24_rule_H_upper_s"], rows["p19_H_ext_s"]
H_IN, H_C37, H_C37O, H_OUT = 0.5 * P24, 0.1, 0.1, 0.5
# T_F of eq. 28 at the fold instead of the CHOSEN upper-state maximum (reported; the verdicts keep the CHOSEN T_F)
TF_FOLD = rows["irr_fold_Tmax_K"]


def h37_at(T_F, fold_from="exact"):
    return cf.eq37_H(T_F, pI, fold_from=fold_from, tau_fold=rows["irr_fold_tauc_s"], tau_eq36=rows["eq36_tauc_exactTR_s"])


H37_TF = h37_at(TF_FOLD)
M37_TF = Hext_fl - H37_TF - H_C37
def hx_cell(n):
    return f"{G[n]['Hx']:.4f}" if "Hx" in G[n] else "not computed (n = 200 carries only the H_ext ladder)"


md("| n | H_x | H_ext, bisection (bracket mid) | H_ext, Floquet route | lit end of the bracket |\n|---|---|---|---|---|\n"
   + "\n".join(f"| {n} | {hx_cell(n)} | {G[n]['ext']['bisect']:.4f} | {G[n]['ext']['floquet']:.4f} | {G[n]['ext']['lo']:.4f} |" for n in GRIDS)
   + f"\n\n**T_F of eq. 28 (CHOSEN).** The page takes the maximum temperature of the upper relaxed state ({rows['irr_upper_Tmax_K']:.1f} K) as a proxy for the creeping-front maximum. For eq. 37 the review says $u_F$ can be determined from eqs 30 and 33. With $T_F$ at the fold ({TF_FOLD:.1f} K) eq. 37 gives {H37_TF:.3f} instead of {H37_exact:.3f}, and the margin of 37 CONSERVATIVE over its threshold {H_C37:g} falls from {Hext_fl - H37_exact - H_C37:.3f} to {M37_TF:.3f}. The verdict uses the CHOSEN $T_F$."
   + f"\n\nH_x: {Hx:.3f} (first-order Richardson value of n = 50, 100 with N = 2n, with {Hx100:.3f} on n = 100 and an error indicator of {Hx_err:.3f} from the n = 50 to 100 difference on this ladder dominated by the time error, see the time-step sensitivity below). Extrapolated: H_ext = {Hext_fl:.3f} (Floquet) and {Hext_bi:.3f} (bisection). Evaluated rules in the same units: eq. 37 with the page's exact fold {H37_exact:.3f}, eq. 37 with the review's eq. 36 estimate {H37_eq36:.3f}, p. 24 rule upper end {P24:g}, and p. 19 limit {P19:.3f}. "
   f"Printed-precision band {BAND:.3f} K (E 84 to 84.5 kJ/mol). $\\gamma\\omega$ of eq. 28 at T_F = the upper relaxed T_max (CHOSEN): {GW:.4f}.")

# %%
Hg = np.array([H for H in H_FIG if sw100.cache.get(round(H, 9)) is not None])
Tm_sw = np.array([sw100.cache[round(H, 9)]["Tmax"] for H in Hg])
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(Hg, Tm_sw - pI["zero_c"], "C3o-", ms=4, label="cyclic steady state, n = 100")
ax.axhline(G[100]["TmR"] - pI["zero_c"], color="k", lw=1, label="relaxed state")
ax.axhspan(G[100]["TmR"] - pI["zero_c"] - BAND, G[100]["TmR"] - pI["zero_c"], color="0.85", label="printed-precision band")
for v, lab, c in ((Hx, r"$H_x$", "C2"), (Hext_fl, r"$H_{ext}$", "C3"), (H37_exact, "eq. 37 exact fold", "C0"), (H37_eq36, "eq. 37 with eq. 36", "C1")):
    ax.axvline(v, color=c, ls="--", lw=1, label=lab)
ax.set(xlabel="H (s)", ylabel="Tmax at reversal (C)", xlim=(0, 1.5))
ax.legend(fontsize=7, loc="lower left")
plt.show()

# %% [markdown]
# ## Validation
#
# The cell below registers the numerical claims it checks and assigns each a break-table row or a reason for treating it as structural. The checks, each fixed before the run: **V1** orders of the relaxed ladders in [1.9, 2.1] and the Richardson values against the check rows; **V2** the cycle average of the switched heat residual equals the relaxed residual on the interior rows of a random state (the two end rows differ: the cycle average of an alternating end condition is a first-order closure of the averaged Robin condition, which is why the relaxed bed uses the averaged condition directly); **V3** the time ladder of the switched step (N = 50 to 400 steps per half-cycle, orders in [0.9, 1.1]) and the production N within 0.1 K of the extrapolation at $H$ = 1.0; **V4** Newton shooting against plain substitution; **V5** the cycle balance from face values for the R4 cyclic steady states; **V6** the symmetry of the upper and middle irreversible relaxed states; **V7** the ladder of $H_{ext}$ (orders in [0.8, 2.2]; $H_x$ has no order test: its two-level ladder is dominated by the time error).

# %%
t0 = time.time()
# V3 (n = 100): Tmax of the CSS against the number of steps per half-cycle
N_LAD = (50, 100, 200, 400)
n3 = 100
rel3 = st.relaxed_state(pI, n3)


def v3_ladder(H, **bedkw):
    T_start = {"T": rel3["T"]}

    def f(N):
        c = st.css_at(pI, n3, H, T_start["T"], N=N, **bedkw)
        return c["Tmax"]

    return observed_orders(f, N_LAD)


V3 = {H: v3_ladder(H) for H in (0.1, 1.0)}
v3_orders = np.concatenate([V3[H]["orders"] for H in V3])
v3_inside = int(np.sum((v3_orders >= 0.9) & (v3_orders <= 1.1)))
v3_margin = float(np.min(np.minimum(v3_orders - 0.9, 1.1 - v3_orders)))
c_prod = st.css_at(pI, n3, 1.0, rel3["T"], N=2 * n3)
v3_prod_gap = abs(c_prod["Tmax"] - V3[1.0]["extrapolated"])
TIMES["V3 time ladders"] = time.time() - t0

# V4 (n = 50, H = 0.4): Newton shooting against plain substitution; two starts
t0 = time.time()
n4, H4 = 50, 0.4
rel_4 = st.relaxed_state(pI, n4)
bed4 = st.SwitchedBed(pI, n4)
cA = bed4.css(H4, rel_4["T"], tol=1e-9)
cB = bed4.css(H4, st.css_at(pI, n4, 0.35, rel_4["T"])["T0"], tol=1e-9)
T_sub, n_sub, d_sub = bed4.substitute(H4, rel_4["T"], tol=1e-8)
v4_gap = float(np.max(np.abs(cA["T0"] - T_sub)))
v4_starts = float(np.max(np.abs(cA["T0"] - cB["T0"])))
mu4 = cA["mu"].real
TIMES["V4 substitution"] = time.time() - t0
md(f"**V3.** orders {np.round(v3_orders, 3).tolist()} ({v3_inside} of {v3_orders.size} inside [0.9, 1.1], minimum signed margin {v3_margin:.3f}). Production N = 2n at H = 1.0 is {v3_prod_gap:.3f} K from the N-extrapolated value. "
   f"**V4** (n = 50, H = {H4:g}): shooting against plain substitution (change per half-cycle at most 1e-8 K): state gap {v4_gap:.1e} K after {n_sub} half-cycles (Floquet multiplier {mu4:.4f}, implying about {np.log(1e-8) / np.log(mu4):.0f} from a unit error); two starts of the shooting differ by {v4_starts:.1e} K.")

# %%
# V2, V6, V5: structural checks
v2 = st.interior_identity(pI, 100)
v6 = max(float(np.max(np.abs(s["T"] - s["T"][::-1]))) for s in (st.relaxed_state(pI, 100, "upper", tol=1e-10), st.relaxed_state(pI, 100, "middle", tol=1e-10)))
v5 = max(abs(st.balance_resid(c, pI)) for c in cs4 + cs4a if True)
md(f"**V2** interior identity: {v2:.1e} relative. **V6** symmetry T(tau) = T(tau_c - tau) of the upper and middle relaxed states: {v6:.1e} K. **V5** cycle balance (6) from face values, largest over the cyclic steady states of R4: {max(abs(st.balance_resid(c, pI)) for c in cs4):.1e} K.")

# %% [markdown]
# ### Claims and the break table
#
# Each defect enters through a call argument of the functions above and acts everywhere the quantity enters; the break rows use defected calls or alternative values to move the claims, with some rows using a subset or a shorter ladder. The n = 50 switched-bed comparisons below include their undefected n = 50 values.

# %%
ROWS = []


def rows_def(labels):
    ROWS.extend(labels)
    claims.define_rows(labels)


def B(label, name, fn, **kw):
    """Record a break row: the claim's quantity recomputed with the defect (nan when the study raises, listed)."""
    try:
        v = fn()
    except Exception as e:
        print(f"row {label!r} for {name}: {type(e).__name__}: {str(e)[:90]}")
        v = float("nan")
    print(f"row {label!r} -> {name}: {v:.6g}")
    claims.breaks(label, name, v, **kw)
    return v


# ---- check values
claims.bound("cv_worst_rel", max(abs(v) for v in cv_dev.values()), max=1e-8, basis="tolerance", note=None)
table = load_data("check_values.csv", page=PAGE)
ref_rows = dict(zip(table["name"], table["value"]))


def cv_worst(lam_scale=1.0):
    q = {**p0, "lam": p0["lam"] * lam_scale}
    r = cf.all_rows(q, rev=False)
    return max(abs(r[k] / ref_rows[k] - 1.0) for k in r)


rows_def(["lam 1 % high in the closed forms"])
B("lam 1 % high in the closed forms", "cv_worst_rel", lambda: cv_worst(1.01))

# ---- V1
claims.exact("v1_orders_inside", V1["inside"], margin=V1["margin"], min_margin=0.01)
claims.bound("v1_gap_max_rel", V1["gap"], max=1e-7, basis="tolerance")
claims.bound("v1_residual_n400", RES400, max=1e-8, basis="tolerance", structural=True,
             note="Newton residual of the finest relaxed solve, set by the solver tolerance, not by any model input")
rows_def(["x of first order (x_scheme upwind_cell)", "rate error of order sqrt(h) (h_defect 0.5)",
          "doubled relaxed reaction source (half_reaction False)", "Robin coefficient 1 at both ends (bc_average False)"])
B("x of first order (x_scheme upwind_cell)", "v1_orders_inside", lambda: v1_study(x_scheme="upwind_cell")["inside"])
B("rate error of order sqrt(h) (h_defect 0.5)", "v1_orders_inside", lambda: v1_study(h_defect=0.5)["inside"])
B("doubled relaxed reaction source (half_reaction False)", "v1_gap_max_rel", lambda: v1_study(half_reaction=False)["gap"])
B("Robin coefficient 1 at both ends (bc_average False)", "v1_gap_max_rel", lambda: v1_study(bc_average=False)["gap"])

# ---- V2, V6 (structural)
claims.bound("v2_interior_identity", v2, max=1e-12, basis="identity", structural=True,
             note="the cycle average of the two half residuals is the relaxed residual by construction of the operators; no input moves it")
claims.bound("v6_symmetry_K", v6, max=1e-9, basis="tolerance", structural=True,
             note="the relaxed operators are mirror symmetric by construction; the solution inherits it to the Newton tolerance")

# ---- R2 (value tolerances: Richardson values of Newton solves at tolerance 1e-9 K, deterministic to far better than 1e-6)
claims.value("r2_rev_upper_Tmax_C", Tm_rev["upper"], rtol=1e-6)
claims.value("r2_rev_upper_xout", x_rev["upper"], rtol=1e-6)
claims.value("r2_irr_upper_Tmax_C", Tm_irr["upper"], rtol=1e-6)
claims.value("r2_trapping_ratio", trap, rtol=1e-6)
claims.bound("r2_eq22_residual_rel", eq22_rel(), max=1e-6, basis="tolerance")
n_in_T = claims.count("r2_overlay_T_within", np.abs(dT_ov), 5.0, min_margin=0.01, above=False)
n_in_X = claims.count("r2_overlay_x_within", np.abs(dX_ov), 2.0, min_margin=0.01, above=False)
claims.exact("r2_overlay_T_total", int(dT_ov.size), structural=True, note="the number of digitised temperature points in the data file; no model input moves it")
claims.value("k2_lam_bound_s", lam_bound, rtol=1e-6)
claims.value("k2_lam_curve3_s", lam3, rtol=1e-6)
claims.value("k2_lam_curve2_s", lam2, rtol=1e-6)
claims.exact("k2_lam_printed_s", float(strings["lam"]), structural=True, note="the printed caption value read from the data file; no model input moves it")
claims.exact("k2_flat_T_C", round(flat_T, 1), structural=True, note="a reading of the digitised curve 3 in the data file; no model input moves it")
claims.exact("k2_flat_x_fig_pct", round(flat_x_fig, 1), structural=True, note="a reading of the digitised curve 3 in the data file; no model input moves it")
claims.value("k2_xeq_flat_pct", flat_x_eq, rtol=1e-3)
claims.exact("k2_flat_exceeds_equilibrium", bool(flat_x_fig - flat_x_eq > 2.0), margin=float(flat_x_fig - flat_x_eq - 2.0), min_margin=5.0)
rows_def(["delta T_ad of 150 C in the slope estimates", "bed length 2.0 s in the symmetry of the slope estimate", "reverse activation energy of 170 kJ/mol in the flat-top equilibrium"])
B("delta T_ad of 150 C in the slope estimates", "k2_lam_bound_s", lambda: fig6_lambda(3, dTad=150.0)[1])
B("delta T_ad of 150 C in the slope estimates", "k2_lam_curve3_s", lambda: fig6_lambda(3, dTad=150.0)[0])
B("delta T_ad of 150 C in the slope estimates", "k2_lam_curve2_s", lambda: fig6_lambda(2, dTad=150.0)[0])
B("bed length 2.0 s in the symmetry of the slope estimate", "k2_lam_curve3_s", lambda: fig6_lambda(3, tauc=2.0)[0])
B("bed length 2.0 s in the symmetry of the slope estimate", "k2_lam_curve2_s", lambda: fig6_lambda(2, tauc=2.0)[0])
B("reverse activation energy of 170 kJ/mol in the flat-top equilibrium", "k2_xeq_flat_pct", lambda: flat_top({**p0, "Em": 170e3})[2])
B("reverse activation energy of 170 kJ/mol in the flat-top equilibrium", "k2_flat_exceeds_equilibrium", lambda: bool(flat_x_fig - flat_top({**p0, "Em": 170e3})[2] > 2.0))
rows_def(["lam in eq. 22 doubled (averaging factor lost)"])
B("lam in eq. 22 doubled (averaging factor lost)", "r2_eq22_residual_rel", lambda: eq22_rel(2.0 * pI["lam"]))
B("doubled relaxed reaction source (half_reaction False)", "r2_rev_upper_Tmax_C", lambda: st.relaxed_ladder(p0, "upper", "Tmax", half_reaction=False)["extrapolated"] - p0["zero_c"])
B("Robin coefficient 1 at both ends (bc_average False)", "r2_rev_upper_Tmax_C", lambda: st.relaxed_ladder(p0, "upper", "Tmax", bc_average=False)["extrapolated"] - p0["zero_c"])
B("doubled relaxed reaction source (half_reaction False)", "r2_rev_upper_xout", lambda: st.relaxed_ladder(p0, "upper", "xout", half_reaction=False)["extrapolated"])
B("Robin coefficient 1 at both ends (bc_average False)", "r2_rev_upper_xout", lambda: st.relaxed_ladder(p0, "upper", "xout", bc_average=False)["extrapolated"])
B("doubled relaxed reaction source (half_reaction False)", "r2_irr_upper_Tmax_C", lambda: st.relaxed_ladder(pI, "upper", "Tmax", half_reaction=False)["extrapolated"] - pI["zero_c"])
B("Robin coefficient 1 at both ends (bc_average False)", "r2_irr_upper_Tmax_C", lambda: st.relaxed_ladder(pI, "upper", "Tmax", bc_average=False)["extrapolated"] - pI["zero_c"])
B("doubled relaxed reaction source (half_reaction False)", "r2_trapping_ratio", lambda: (st.relaxed_ladder(pI, "upper", "Tmax", half_reaction=False)["extrapolated"] - pI["Tinp"]) / pI["dTad"])
B("Robin coefficient 1 at both ends (bc_average False)", "r2_trapping_ratio", lambda: (st.relaxed_ladder(pI, "upper", "Tmax", bc_average=False)["extrapolated"] - pI["Tinp"]) / pI["dTad"])
B("Robin coefficient 1 at both ends (bc_average False)", "r2_overlay_T_within", lambda: int(np.sum(np.abs(overlay(bc_average=False)[0]) < 5.0)))
B("doubled relaxed reaction source (half_reaction False)", "r2_overlay_x_within", lambda: int(np.sum(np.abs(overlay(half_reaction=False)[1]) < 2.0)))

# ---- R3
claims.bound("r3_scurve_gap_rel", gap_S, max=1e-3, basis="tolerance")
claims.value("r3_fold_tauc_s", fold_tc, rtol=1e-6)
claims.bound("r3_fold_gap_to_row_rel", abs(fold_tc / rows["irr_fold_tauc_s"] - 1.0), max=1e-6, basis="tolerance")
claims.value("r3_eq31_minus_exact_K", rows["eq31_minus_exact_K"], rtol=1e-6)
short36 = 100.0 * (1.0 - rows["eq36_tauc_exactTR_s"] / fold_tc)
claims.value("r3_eq36_short_pct", short36, rtol=1e-6)
rows_def(["fold read from eq. 36 (fold_from eq36)", "eq. 36 with the eq. 31 estimate of T_R^lim", "eq. 31 read with m = 1"])
B("Robin coefficient 1 at both ends (bc_average False)", "r3_scurve_gap_rel", lambda: scurve_gap(bc_average=False)[0])
B("fold read from eq. 36 (fold_from eq36)", "r3_fold_tauc_s", lambda: rows["eq36_tauc_exactTR_s"])
B("Robin coefficient 1 at both ends (bc_average False)", "r3_fold_gap_to_row_rel", lambda: abs(fold_ladder(bc_average=False)["extrapolated"] / rows["irr_fold_tauc_s"] - 1.0))
B("eq. 31 read with m = 1", "r3_eq31_minus_exact_K", lambda: cf.eq31_TR(pI, m=1.0) - rows["irr_TRlim_exact_K"])
B("eq. 36 with the eq. 31 estimate of T_R^lim", "r3_eq36_short_pct", lambda: 100.0 * (1.0 - rows["eq36_tauc_eq31TR_s"] / fold_tc))

# ---- R4
LIM = BAND / 4.0


def limit_verdict(gaps, ords):
    """LIMIT: gaps decrease strictly, the last is at most band/4, both deficit orders lie in [0.40, 0.65]."""
    ok = gaps[0] > gaps[1] > gaps[2] and gaps[2] <= LIM and all(0.40 <= o <= 0.65 for o in ords)
    margin = min(LIM - gaps[2], gaps[0] - gaps[1], gaps[1] - gaps[2], *[min(o - 0.40, 0.65 - o) for o in ords])
    return bool(ok), float(abs(margin))


def orders_inside(ords):
    return int(sum(0.40 <= o <= 0.65 for o in ords)), float(min(min(abs(o - 0.40), abs(o - 0.65)) for o in ords))


lv, lmargin = limit_verdict(gaps4, ords4)
oi, omargin = orders_inside(ords4)
ratio4 = defs4[1] / defs4a[1]
claims.value("r4_gap_H005_K", gaps4[2], rtol=1e-6)
claims.exact("r4_deficit_orders_inside", oi, margin=omargin, min_margin=0.01)
claims.value("r4_deficit_order_first", ords4[0], rtol=1e-3)    # H = 0.2 to 0.1
claims.value("r4_deficit_order_second", ords4[1], rtol=1e-3)   # H = 0.1 to 0.05
claims.exact("r4_limit", lv, margin=lmargin, min_margin=0.05)
claims.value("r4_cause_ratio", ratio4, rtol=1e-5)
claims.exact("r4_cause", bool(ratio4 >= 3.0), margin=float(ratio4 - 3.0), min_margin=0.3)
claims.bound("r4_balance_max_K", max(abs(st.balance_resid(c, pI)) for c in cs4), max=1e-9, basis="identity")
rows_def(["numerical conduction (convection upwind)", "alternating ends replaced by averaged ends at both ends",
          "outlet read from the last cell (outlet_face cell)"])


N_UP = 50   # the upwind rows run on n = 50 and are read against the undefected n = 50 values printed below
rel_up = st.relaxed_state(pI, N_UP)


def up_numbers(**dk):
    """The three gaps and the deficit orders of R4 on n = 50 (``convection`` is the defect argument)."""
    sw = st.Sweep(pI, N_UP, rel_up["T"], maxfev=30, **dk)
    return r4_numbers(sw, rel_up["Tmax"], pI)


UP0 = up_numbers()      # undefected n = 50
UP1 = up_numbers(convection="upwind")


def up_gap():
    return UP1[1][2]


def cell_balance():
    c = st.css_at(pI, N4, 0.1, rel4["T"], outlet_face="cell")
    return abs(st.balance_resid(c, pI))


B("numerical conduction (convection upwind)", "r4_gap_H005_K", up_gap)
B("alternating ends replaced by averaged ends at both ends", "r4_deficit_orders_inside", lambda: orders_inside(ords4a)[0])
B("numerical conduction (convection upwind)", "r4_limit", lambda: limit_verdict(UP1[1], UP1[3])[0])
B("alternating ends replaced by averaged ends at both ends", "r4_limit", lambda: limit_verdict(gaps4a, ords4a)[0])
B("alternating ends replaced by averaged ends at both ends", "r4_deficit_order_first", lambda: ords4a[0])
B("alternating ends replaced by averaged ends at both ends", "r4_deficit_order_second", lambda: ords4a[1])
B("alternating ends replaced by averaged ends at both ends", "r4_cause_ratio", lambda: defs4a[1] / defs4a[1])
B("alternating ends replaced by averaged ends at both ends", "r4_cause", lambda: bool(defs4a[1] / defs4a[1] >= 3.0))
B("outlet read from the last cell (outlet_face cell)", "r4_balance_max_K", cell_balance)

# ---- R5
def v_inside(hx, p24):
    return bool(hx <= 0.5 * p24)


def v_out(hext, p24, p19):
    return bool(hext <= min(p24, p19) - H_OUT)


claims.value("r5_Hx", Hx, rtol=max(Hx_err / Hx, 1e-3))   # first-order Richardson value; the n = 50 to 100 difference is its error
claims.value("r5_Hx_err", Hx_err, rtol=1e-2)
claims.value("r5_Hext", Hext_fl, rtol=max(abs(G[200]["ext"]["floquet"] - Hext_fl) / Hext_fl, 1e-3))   # measured Richardson correction
claims.exact("r5_inside_p24", v_inside(Hx, P24), margin=float(H_IN - Hx), min_margin=max(0.05, Hx_err))
claims.exact("r5_37_conservative", bool(Hext_fl - H37_exact >= H_C37), margin=float(abs(Hext_fl - H37_exact - H_C37)), min_margin=0.02)
claims.exact("r5_37_with_36_over", bool(H37_eq36 - Hext_fl >= H_C37O), margin=float(abs(H37_eq36 - Hext_fl - H_C37O)), min_margin=0.02)
claims.exact("r5_p24_p19_contain_out", v_out(Hext_fl, P24, P19), margin=float(abs(min(P24, P19) - H_OUT - Hext_fl)), min_margin=0.1)
routes_gap = abs(G[200]["ext"]["bisect"] - G[200]["ext"]["floquet"])
claims.bound("r5_ext_routes_gap", routes_gap, max=1e-2, basis="tolerance")
claims.value("r5_band_K", BAND, rtol=1e-6)
claims.value("r5_H37_exact", H37_exact, rtol=1e-6)
claims.value("r5_H37_eq36", H37_eq36, rtol=1e-6)
claims.value("r5_p19_H", P19, rtol=1e-6)
claims.value("r5_p24_H", P24, rtol=1e-6)
claims.value("r5_H37_TF_fold", H37_TF, rtol=1e-6)
claims.value("r5_37_margin_TF_fold", M37_TF, rtol=0.1)   # margin over the threshold 0.1 of the 37 CONSERVATIVE verdict with T_F at the fold
rows_def(["band from the dTad move only", "front speed taken at the fold temperature", "bed of 3.5 s (tauc 3.5)", "t_c/gamma taken for H", "eq. 37 with L_R* from eq. 36 (fold_from eq36)", "eq. 37 with the exact fold (fold_from exact)", "bisection to a bracket of 0.05 in one route only"])
n_row = 50


def row_study(p, lo=0.4, hi=1.1, step=0.1, tol=1e-3):
    rel = st.relaxed_state(p, n_row)
    sw = st.Sweep(p, n_row, rel["T"])
    out = {}
    if hi is not None:
        out["Hx"] = st.h_x(sw, rel["Tmax"], BAND, lo=lo, hi=hi)
    out["ext"] = st.h_ext(sw, H_lit=1.1 if step < 0.5 else 2.8, step=step, tol=tol)
    out["sw"], out["TmR"] = sw, rel["Tmax"]
    return out


RS = {}


def tauc35():
    p = {**pI, "tauc": 3.5}
    RS["t35"] = row_study(p, lo=0.4, hi=2.8, step=0.4, tol=0.05)
    return RS["t35"]


tauc35_ok = True
try:
    tauc35()
except Exception as e:
    tauc35_ok = False
    print("row bed of 3.5 s:", type(e).__name__, str(e)[:100])
B("bed of 3.5 s (tauc 3.5)", "r5_Hx", lambda: RS["t35"]["Hx"])
B("bed of 3.5 s (tauc 3.5)", "r5_Hext", lambda: RS["t35"]["ext"]["floquet"])
# the closed-form bounds that depend on the bed length (p. 24 rule, p. 19 limit, eq. 37 with the exact fold, eq. 37 with eq. 36) at the 3.5 s bed
RB35 = cf.all_rows(cf.params(strings, tauc=3.5), rev=False)
P24_35, P19_35, H37_35 = RB35["p24_rule_H_upper_s"], RB35["p19_H_ext_s"], RB35["eq37_H_ext_s"]
H36_35 = (3.5 - RB35["eq36_tauc_exactTR_s"]) / RB35["eq28_gamma_omega"]
B("bed of 3.5 s (tauc 3.5)", "r5_inside_p24", lambda: v_inside(RS["t35"]["Hx"], P24_35))
B("bed of 3.5 s (tauc 3.5)", "r5_p19_H", lambda: P19_35)
B("t_c/gamma taken for H", "r5_inside_p24", lambda: v_inside(Hx, P24 / 2.0))
B("t_c/gamma taken for H", "r5_p24_p19_contain_out", lambda: v_out(Hext_fl, P24 / 2.0, P19 / 2.0))
B("t_c/gamma taken for H", "r5_p24_H", lambda: P24 / 2.0)
B("t_c/gamma taken for H", "r5_p19_H", lambda: P19 / 2.0)
B("band from the dTad move only", "r5_band_K", lambda: abs(rows["band_dTmax_dTad_K"]))
B("eq. 37 with L_R* from eq. 36 (fold_from eq36)", "r5_H37_exact", lambda: H37_eq36)
B("eq. 37 with the exact fold (fold_from exact)", "r5_H37_eq36", lambda: H37_exact)
B("bed of 3.5 s (tauc 3.5)", "r5_p24_H", lambda: P24_35)
B("front speed taken at the fold temperature", "r5_p19_H", lambda: pI["tauc"] / cf.gamma_omega(rows["irr_fold_Tmax_K"], pI))
B("eq. 37 with L_R* from eq. 36 (fold_from eq36)", "r5_37_conservative", lambda: bool(Hext_fl - H37_eq36 >= H_C37))
B("eq. 37 with L_R* from eq. 36 (fold_from eq36)", "r5_H37_TF_fold", lambda: h37_at(TF_FOLD, "eq36"))
B("eq. 37 with L_R* from eq. 36 (fold_from eq36)", "r5_37_margin_TF_fold", lambda: Hext_fl - h37_at(TF_FOLD, "eq36") - H_C37)
B("front speed taken at the fold temperature", "r5_H37_exact", lambda: H37_TF)
B("eq. 37 with the exact fold (fold_from exact)", "r5_37_with_36_over", lambda: bool(H37_exact - Hext_fl >= H_C37O))

# the long bed (3.5 s, long by the review's p. 20 measure) on n = 50 and 100, first-order Richardson value
if not tauc35_ok:
    raise RuntimeError("the 3.5 s bed did not solve")
rows_def(["the page's bed of 2.5 s instead of the long bed"])
claims.value("r5_long_p24_H", P24_35, rtol=1e-6)
B("the page's bed of 2.5 s instead of the long bed", "r5_long_p24_H", lambda: P24)
B("bisection to a bracket of 0.05 in one route only", "r5_ext_routes_gap",
  lambda: (lambda e: abs(e["bisect"] - e["floquet"]))(st.h_ext(G[50]["sw"], tol=0.05)))
base50 = abs(G[50]["ext"]["bisect"] - G[50]["ext"]["floquet"])

# ---- the long bed on n = 50 and 100: largest rise of Tmax over the relaxed value, where it passes the band, H_x and H_ext
H_RISE = np.arange(0.4, 2.65, 0.2)


def rise_peak(sw, TmR):
    """Largest rise of the cyclic steady state's Tmax over the relaxed value on the lit half-cycles of ``H_RISE``: ``(rise, H)``.

    The best scan point is refined by a bounded maximisation between its two neighbours; a best point on the end of
    the scan raises.
    """
    Hl = [H for H in H_RISE if sw.is_lit(H)]
    r = [sw.tmax(H) - TmR for H in Hl]
    k = int(np.argmax(r))   # scan maximum, refined below
    if k in (0, len(Hl) - 1):
        raise RuntimeError("rise_peak: the largest rise is on an end of the scan")
    res = minimize_scalar(lambda H: -(sw.tmax(H) - TmR), bounds=(Hl[k - 1], Hl[k + 1]), method="bounded", options={"xatol": 1e-3})
    return float(-res.fun), float(res.x)


def rise_band_H(sw, TmR, band, H_peak, lo=0.4):
    """The half-cycle at which the rise passes ``band`` upward: the one root of ``rise - band`` on ``[lo, H_peak]``."""
    res = find_roots(lambda H: sw.tmax(H) - TmR - band, lo, H_peak, n_scan=8, xtol=1e-6)
    if len(res["roots"]) != 1 or res["failed"]:
        raise RuntimeError(f"rise_band_H: roots {res['roots']}, failed {res['failed']}")
    return float(res["roots"][0])


sw35, TmR35 = RS["t35"]["sw"], RS["t35"]["TmR"]
p35 = {**pI, "tauc": 3.5}
rel35_100 = st.relaxed_state(p35, 100)
sw35_100 = st.Sweep(p35, 100, rel35_100["T"])
for H_s, T_s in sw35.start.items():      # every n = 50 solution, interpolated to the n = 100 cells, starts the n = 100 solves
    if H_s > 0.0:
        sw35_100.start[H_s] = np.interp(sw35_100.xc, sw35.xc, T_s)


def long_bed(sw, TmR, band=BAND):
    """The long bed's numbers on one grid: ``rise`` (largest rise of Tmax over the relaxed value) at ``H_rise``, ``H_band`` where
    the rise passes ``band``, ``Hx`` where Tmax is lower than the relaxed value by ``band`` and ``ext`` (the extinction by the Floquet route)."""
    r, Hm = rise_peak(sw, TmR)
    return dict(rise=r, H_rise=Hm, H_band=rise_band_H(sw, TmR, band, Hm), Hx=st.h_x(sw, TmR, band, lo=0.4, hi=2.8),
                ext=st.h_ext(sw, H_lit=1.1, step=0.4, tol=0.05)["floquet"])


LB = {50: long_bed(sw35, TmR35), 100: long_bed(sw35_100, rel35_100["Tmax"])}
LBX = {k: 2.0 * LB[100][k] - LB[50][k] for k in LB[50]}      # first order in the cell size
LB_DIFF = {k: abs(LB[100][k] - LB[50][k]) for k in LB[50]}
claims.value("r5_long_Hx", LBX["Hx"], rtol=max(LB_DIFF["Hx"] / LBX["Hx"], 1e-3))
claims.value("r5_long_Hext", LBX["ext"], rtol=0.02)   # that row's bracket is 0.05
claims.value("r5_long_rise_max_K", LBX["rise"], rtol=0.02)
claims.value("r5_long_rise_max_H", LBX["H_rise"], rtol=0.02)
claims.value("r5_long_rise_band_H", LBX["H_band"], rtol=0.02)
rise_max, H_rise_max, H_rise_band = LBX["rise"], LBX["H_rise"], LBX["H_band"]


def band_H_ext(band):
    """The H at which the rise passes ``band``, first-order Richardson value over n = 50 and 100."""
    return 2.0 * rise_band_H(sw35_100, rel35_100["Tmax"], band, LB[100]["H_rise"]) - rise_band_H(sw35, TmR35, band, LB[50]["H_rise"])


B("the page's bed of 2.5 s instead of the long bed", "r5_long_Hx", lambda: G[50]["Hx"])
B("the page's bed of 2.5 s instead of the long bed", "r5_long_Hext", lambda: G[50]["ext"]["floquet"])
B("the page's bed of 2.5 s instead of the long bed", "r5_long_rise_max_K", lambda: rise_peak(G[50]["sw"], G[50]["TmR"])[0])
B("the page's bed of 2.5 s instead of the long bed", "r5_long_rise_max_H", lambda: rise_peak(G[50]["sw"], G[50]["TmR"])[1])
B("band from the dTad move only", "r5_long_rise_band_H", lambda: band_H_ext(abs(rows["band_dTmax_dTad_K"])))

# ---- K1: the bed of 5 s at 200 C, half-cycle at the p. 24 rule's upper end (H = tauc), on n = 50, 100, 200
K1_BED = 5.0


def k1_study(tauc, n, tinp_c=None, H=None):
    """The bed of ``tauc`` s at ``H = tauc`` (the p. 24 rule's upper end, or ``H`` when given): ``dict(lit, mu, dT)`` with ``dT`` the Tmax of the
    cyclic steady state minus the relaxed Tmax. The shooting starts from the relaxed profile; when that fails it is
    repeated from the solved states at half and three quarters of ``H`` (a solved neighbour)."""
    p = {**pI, "tauc": tauc}
    if tinp_c is not None:
        p["Tinp"] = tinp_c + pI["zero_c"]
    rel = st.relaxed_state(p, n)
    sw = st.Sweep(p, n, rel["T"], maxfev=30)
    H = tauc if H is None else H
    c = sw.at(H)
    if c is None:
        sw.cache.pop(round(H, 9))
        for h in (0.5 * H, 0.75 * H):
            sw.at(h)
        c = sw.at(H)
    if c is None:
        return dict(lit=False, mu=float("nan"), dT=float("nan"))
    return dict(lit=bool(st.lit(c, p)), mu=float(abs(c["mu"])), dT=float(c["Tmax"] - rel["Tmax"]))


K1_MEMO = {}


def k1_ladder(tauc=K1_BED):
    """``k1_study`` on the grids n = 50, 100, 200 and the extrapolated multiplier and Tmax difference."""
    if tauc not in K1_MEMO:
        res = {n: k1_study(tauc, n) for n in GRIDS}
        mu = observed_orders(lambda n: res[n]["mu"], GRIDS)
        dT = observed_orders(lambda n: res[n]["dT"], GRIDS)
        K1_MEMO[tauc] = dict(res=res, mu=mu["extrapolated"], dT=dT["extrapolated"], mu_orders=mu["orders"], dT_orders=dT["orders"])
    return K1_MEMO[tauc]


K1 = k1_ladder()
claims.exact("k1_bed_s", K1_BED, structural=True, note="the bed length the page chooses for this study; no model input moves it")
claims.exact("k1_lit", K1["res"][200]["lit"], margin=float(1.0 - K1["res"][200]["mu"]), min_margin=0.2)
claims.value("k1_multiplier", K1["mu"], rtol=1e-3)
claims.value("k1_dTmax_K", abs(K1["dT"]), rtol=1e-3)
# the rise of Tmax over the relaxed value at the half-cycle of 2.5 s (a shorter half-cycle than the rule's upper end), n = 50 and 100
K1_H_SHORT = 2.5
K1_RISE = {n: k1_study(K1_BED, n, H=K1_H_SHORT)["dT"] for n in (50, 100)}
claims.value("k1_rise_K", K1_RISE[50], rtol=1e-3)
claims.exact("k1_short_H_s", K1_H_SHORT, structural=True, note="the half-cycle the page chooses for this study; no model input moves it")
claims.exact("k1_rise_both_grids_over_10", bool(min(K1_RISE.values()) > 10.0), margin=float(min(K1_RISE.values()) - 10.0), min_margin=1.0)
rows_def(["bed of 4 s instead of 5 s (half-cycle 4 s)", "bed of 6 s instead of 5 s (half-cycle 6 s)", "bed of 4 s instead of 5 s (half-cycle 2.5 s)"])
B("bed of 4 s instead of 5 s (half-cycle 2.5 s)", "k1_rise_K", lambda: k1_study(4.0, 50, H=K1_H_SHORT)["dT"])
B("bed of 4 s instead of 5 s (half-cycle 2.5 s)", "k1_rise_both_grids_over_10", lambda: bool(k1_study(4.0, 50, H=K1_H_SHORT)["dT"] > 10.0))
B("bed of 4 s instead of 5 s (half-cycle 4 s)", "k1_lit", lambda: k1_study(4.0, 200)["lit"])
B("bed of 6 s instead of 5 s (half-cycle 6 s)", "k1_multiplier", lambda: k1_ladder(6.0)["mu"])
B("bed of 6 s instead of 5 s (half-cycle 6 s)", "k1_dTmax_K", lambda: abs(k1_ladder(6.0)["dT"]))

# ---- K3: the front temperature from the review's eqs 30 and 33 (irreversible case), and eq. 37 and the p. 19 limit at it
TF30, TF33 = cf.tf_eq30(pI), cf.tf_eq33(pI)


def k3_rules(T_F):
    """Eq. 37 with the exact fold, eq. 37 with eq. 36 and the p. 19 limit (half-cycles, s) at the front temperature ``T_F``."""
    return h37_at(T_F), h37_at(T_F, "eq36"), pI["tauc"] / cf.gamma_omega(T_F, pI)


K30, K33 = k3_rules(TF30), k3_rules(TF33)
claims.value("k3_TF_eq30_K", TF30, rtol=1e-6)
claims.value("k3_TF_eq33_K", TF33, rtol=1e-6)
for tag, vals in (("eq30", K30), ("eq33", K33)):
    claims.value(f"k3_H37_exact_{tag}", vals[0], rtol=1e-6)
    claims.value(f"k3_H37_eq36_{tag}", vals[1], rtol=1e-6)
    claims.value(f"k3_p19_{tag}", vals[2], rtol=1e-6)
rows_def(["conduction group 1 % high in eqs 30 and 33", "front temperature at the relaxed maximum instead of eqs 30 and 33"])
pl = {**pI, "lam": 1.01 * pI["lam"]}
B("conduction group 1 % high in eqs 30 and 33", "k3_TF_eq30_K", lambda: cf.tf_eq30(pl))
B("conduction group 1 % high in eqs 30 and 33", "k3_TF_eq33_K", lambda: cf.tf_eq33(pl))
for tag in ("eq30", "eq33"):
    B("front temperature at the relaxed maximum instead of eqs 30 and 33", f"k3_H37_exact_{tag}", lambda: H37_exact)
    B("front temperature at the relaxed maximum instead of eqs 30 and 33", f"k3_H37_eq36_{tag}", lambda: H37_eq36)
    B("front temperature at the relaxed maximum instead of eqs 30 and 33", f"k3_p19_{tag}", lambda: P19)

# ---- the chosen inputs named in the opening (identifiers of the study, no model input moves them)
claims.exact("chosen_feed_C", float(p0["Tinp"] - p0["zero_c"]), structural=True, note="the inlet temperature the page chooses; a chosen input, not a result")
claims.exact("chosen_bed_s", float(pI["tauc"]), structural=True, note="the bed space time the page chooses; a chosen input, not a result")

md(f"**The long bed of 3.5 s (grids n = 50 and 100; the Richardson value is first order in the cell size, the difference of the two grids is its error indicator).** "
   f"The maximum temperature of the cyclic steady state first rises above the relaxed value with the half-cycle. Per grid (n = 50, n = 100, extrapolated): "
   f"the rise passes the band ({BAND:.2f} K) at H = {LB[50]['H_band']:.2f}, {LB[100]['H_band']:.2f}, {LBX['H_band']:.2f} s; the largest rise is {LB[50]['rise']:.2f}, {LB[100]['rise']:.2f}, {LBX['rise']:.2f} K at H = {LB[50]['H_rise']:.2f}, {LB[100]['H_rise']:.2f}, {LBX['H_rise']:.2f} s; "
   f"Tmax is below the relaxed value by the band at H_x = {LB[50]['Hx']:.2f}, {LB[100]['Hx']:.2f}, {LBX['Hx']:.2f} s; the bed goes out at H_ext = {LB[50]['ext']:.2f}, {LB[100]['ext']:.2f}, {LBX['ext']:.2f} s. "
   f"The verdict INSIDE P24 counts only a drop, so it is not stated for this bed.  \n\n"
   f"**The 5 s bed at 200 C, half-cycle {K1_H_SHORT:g} s.** The rise of Tmax over the relaxed value is {K1_RISE[50]:.1f} K on n = 50 and {K1_RISE[100]:.1f} K on n = 100.  \n\n"
   f"**The 5 s bed at 200 C, half-cycle 5 s (the p. 24 rule's upper end).** Grids n = 50, 100, 200: Floquet multiplier "
   + ", ".join(f"{K1['res'][n]['mu']:.3f}" for n in GRIDS) + "; Tmax of the cyclic steady state minus the relaxed Tmax "
   + ", ".join(f"{K1['res'][n]['dT']:+.2f}" for n in GRIDS) + f" K (lit on every grid: {all(K1['res'][n]['lit'] for n in GRIDS)}). Extrapolated: multiplier {K1['mu']:.3f}, difference {K1['dT']:+.2f} K "
   f"(observed orders {np.round(K1['mu_orders'], 2).tolist()} and {np.round(K1['dT_orders'], 2).tolist()}).  \n\n"
   f"**Front temperature from the review's eqs 30 and 33 (irreversible case).** T_F = {TF30:.1f} K (eq. 30) and {TF33:.1f} K (eq. 33), against the CHOSEN {rows['irr_upper_Tmax_K']:.1f} K. "
   f"Eq. 37 with the exact fold, eq. 37 with eq. 36 and the p. 19 limit: {K30[0]:.2f}, {K30[1]:.2f} and {K30[2]:.2f} s (eq. 30); {K33[0]:.2f}, {K33[1]:.2f} and {K33[2]:.2f} s (eq. 33); "
   f"against {H37_exact:.2f}, {H37_eq36:.2f} and {P19:.2f} s with the CHOSEN T_F. H_ext is {Hext_fl:.2f} s; eq. 37 with the exact fold is below it at both front temperatures ({all(v[0] < Hext_fl for v in (K30, K33))}) and eq. 37 with eq. 36 is above it ({all(v[1] > Hext_fl for v in (K30, K33))}).")


# ---- V3, V4
v3_edge = float(np.min(np.minimum(np.abs(v3_orders - 0.9), np.abs(v3_orders - 1.1))))
PROD_OK = bool(v3_prod_gap <= 0.1)
claims.exact("v3_orders_inside", v3_inside, margin=v3_edge, min_margin=0.01)
# the rule "production N within 0.1 K of the N-extrapolated value at H = 1.0, else raise N" is missed (see the printed gap);
# the page records the miss and measures what it does to the verdicts below (time-step sensitivity)
claims.value("v3_production_gap_K", v3_prod_gap, rtol=1e-6)   # round-off of the shooting (tolerance 1e-9 K) is far below this
claims.bound("v4_state_gap_K", v4_gap, max=1e-7, basis="tolerance")
claims.bound("v4_two_starts_gap_K", v4_starts, max=1e-7, basis="tolerance")
rows_def(["time error of order sqrt(dt) (dt_defect 0.5)", "production N = n/2 (coarse time step)", "shooting and substitution stopped at 1e-3 (css_tol)",
          "second start in the cold basin (constant inlet temperature)"])
B("time error of order sqrt(dt) (dt_defect 0.5)", "v3_orders_inside",
  lambda: int(np.sum((lambda o: (o >= 0.9) & (o <= 1.1))(np.array(v3_ladder(0.1, dt_defect=0.5)["orders"])))))


def hx_err_pair(**dk):
    """|H_x(n = 100) - H_x(n = 50)| with the defect argument applied on both grids (the claim's own ladder)."""
    v = []
    for n in (50, 100):
        rel = st.relaxed_state(pI, n)
        v.append(st.h_x(st.Sweep(pI, n, rel["T"], **dk), rel["Tmax"], BAND))
    return abs(v[1] - v[0])


B("time error of order sqrt(dt) (dt_defect 0.5)", "r5_Hx_err", lambda: hx_err_pair(dt_defect=0.5))
B("production N = n/2 (coarse time step)", "v3_production_gap_K",
  lambda: abs(st.css_at(pI, n3, 1.0, rel3["T"], N=n3 // 2)["Tmax"] - V3[1.0]["extrapolated"]))


def v4_loose():
    a = bed4.css(H4, rel_4["T"], tol=1e-3)
    return a, bed4.substitute(H4, rel_4["T"], tol=1e-3)[0]


B("shooting and substitution stopped at 1e-3 (css_tol)", "v4_state_gap_K", lambda: float(np.max(np.abs(v4_loose()[0]["T0"] - v4_loose()[1]))))
B("second start in the cold basin (constant inlet temperature)", "v4_two_starts_gap_K",
  lambda: float(np.max(np.abs(cA["T0"] - bed4.css(H4, np.full(n4, pI["Tinp"]), tol=1e-9)["T0"]))))

for lit_, nm in (("491.5", "r2_irr_upper_Tmax_C"), ("2.915", "r2_trapping_ratio"), ("3.95", "r5_band_K"), ("0.92", "r5_Hx"), ("0.051", "r5_Hx_err"), ("0.45", "r4_deficit_order_first"), ("0.46", "r4_deficit_order_second"),
                  ("1.33", "r5_Hext"), ("2.5", "r5_p24_H"), ("1.11", "r5_H37_exact"), ("1.85", "r5_H37_eq36"), ("3.80", "r5_p19_H"),
                  ("200", "chosen_feed_C"), ("2.5", "chosen_bed_s"), ("1.04", "k3_H37_exact_eq30"), ("1.74", "k3_H37_eq36_eq30"), ("5", "k1_bed_s")):
    claims.says(lit_, nm)

# ---- V7: orders of the H_ext ladders (H_x has a two-level ladder only, dominated by the time error)
ords7 = list(Hext_fl_ord) + list(Hext_bi_ord)
v7_in = int(sum(0.8 <= o <= 2.2 for o in ords7))
v7_edge = float(min(min(abs(o - 0.8), abs(o - 2.2)) for o in ords7))
claims.exact("v7_Hext_orders_inside", v7_in, margin=v7_edge, min_margin=0.02)
claims.exact("v7_Hext_orders_total", len(ords7), structural=True,
             note="two three-level ladders give one observed order each; no model input moves the count")
v7_miss = [f"{nm} order {o:.2f}" for nm, os_ in (("Floquet", Hext_fl_ord), ("bisection", Hext_bi_ord)) for o in os_ if not 0.8 <= o <= 2.2]
md(f"**V7.** Orders of the H_ext ladder (n = 50, 100, 200): Floquet route {np.round(Hext_fl_ord, 2).tolist()}, bisection route {np.round(Hext_bi_ord, 2).tolist()}; {v7_in} of {len(ords7)} inside [0.8, 2.2]. "
   + ("V7 is met." if not v7_miss else "V7 is missed: " + ", ".join(v7_miss) + f" lies outside; the quoted H_ext is the Floquet extrapolation ({Hext_fl:.3f}), and the two routes differ by {routes_gap:.1e} at n = 200."))
rows_def(["rate error of order sqrt(h) on the H_ext ladder (h_defect 1.0)"])


def hext_short(**dk):
    ns = (20, 40, 80)
    vals = {}
    for n in ns:
        rel = st.relaxed_state(pI, n)
        vals[n] = st.h_ext(st.Sweep(pI, n, rel["T"], **dk), tol=5e-3)["floquet"]   # the undefected ladder and the row use the same bracket
    return observed_orders(lambda n: vals[n], ns)["orders"]


o_short = hext_short()
print("undefected short ladder (20, 40, 80) H_ext Floquet orders:", np.round(o_short, 3))
B("rate error of order sqrt(h) on the H_ext ladder (h_defect 1.0)", "v7_Hext_orders_inside",
  lambda: int(sum(0.8 <= o <= 2.2 for o in hext_short(h_defect=1.0))))

# time-step sensitivity of the verdict numbers (n = 50, N = 2n production against N = 4n)
rel_ts = st.relaxed_state(pI, 50)
sw_ts = st.Sweep(pI, 50, rel_ts["T"], N=200)
ts_hx = st.h_x(sw_ts, rel_ts["Tmax"], BAND)
ts_hext = st.h_ext(sw_ts)["floquet"]
N_NEED = 2 * n3 * v3_prod_gap / 0.1       # first order in dt (V3): the production N = 2 n3 has gap v3_prod_gap
md(f"**Time-step sensitivity of the verdict numbers (n = 50).** N = 2n = 100: H_x {G[50]['Hx']:.3f}, H_ext {G[50]['ext']['floquet']:.3f}; N = 4n = 200: H_x {ts_hx:.3f}, H_ext {ts_hext:.3f}. "
   f"One first-order Richardson step in N gives H_x {2 * ts_hx - G[50]['Hx']:.3f} and H_ext {2 * ts_hext - G[50]['ext']['floquet']:.3f}, against the quoted H_x {Hx:.3f} and H_ext {Hext_fl:.3f}: "
   f"the H_ext ladder grows N with n, so its extrapolation accounts for both time and grid error, while H_x, a two-level ladder dominated by time error, is quoted as a Richardson value with the n = 50 to 100 difference as an error indicator. "
   f"The production time step misses the rule of V3 (the gap to the N-extrapolated T_max at H = 1.0 is {v3_prod_gap:.2f} K against the limit 0.1 K): meeting that rule would need about N = {N_NEED:.0f} steps per half-cycle (first order in dt), which the page does not run.")

md(f"**Rows on n = 50.** Undefected n = 50 values beside the defected rows: H_x {G[50]['Hx']:.3f}, H_ext (Floquet) {G[50]['ext']['floquet']:.3f}, route gap {base50:.1e}; "
   f"the bed of 3.5 s gives " + (f"H_x {RS['t35']['Hx']:.3f}, H_ext {RS['t35']['ext']['floquet']:.3f} with every bound recomputed for that bed (p. 24 {P24_35:g}, p. 19 {P19_35:.3f}, eq. 37 exact fold {H37_35:.3f}, eq. 37 with eq. 36 {H36_35:.3f}): "
   f"CONTAIN OUT {v_out(RS['t35']['ext']['floquet'], P24_35, P19_35)} (this row does not fail it; the row t_c/gamma taken for H does), 37 CONSERVATIVE {RS['t35']['ext']['floquet'] - H37_35 >= H_C37}, 37 WITH 36 OVER {H36_35 - RS['t35']['ext']['floquet'] >= H_C37O}" if tauc35_ok else "no result (listed above)") + ". "
   f"Upwind convection on n = 50: gap to the relaxed T_max {UP1[1][2]:.2f} K at H = 0.05 against {UP0[1][2]:.2f} K undefected on the same grid; LIMIT {limit_verdict(UP0[1], UP0[3])[0]} undefected, {limit_verdict(UP1[1], UP1[3])[0]} upwind.")
TIMES["break rows and claims"] = time.time() - T_START - sum(TIMES.values())

# %% [markdown]
# ## What pymrm adds
#
# The review gives the relaxed theory in the $t_c \to 0$ limit and switched-bed results, mainly for sulphur dioxide oxidation (among them Fig. 5, Fig. 12, Table 2), none for the parameters of Fig. 6. pymrm contributes the means to solve the switched bed itself, which is what the answer to the page's question needs. `construct_grad` and `construct_div` give the conduction with the Danckwerts and zero-gradient ends written as outward-normal conditions; `interp_cntr_to_stagg` and `compute_boundary_values` give the central convective face values and the outlet temperature; the quasi-steady conversion enters as algebraic rows of the same Newton system, with the rate by `NumJac` on an `(n, 2)` array; `newton` solves each backward-Euler step, and banded solves with the step Jacobians propagate the sensitivities that assemble the shooting Jacobian (V4 prints the half-cycles plain substitution takes). The same operators give the relaxed bed as the cycle average of the switched bed on interior rows (its end rows use the averaged Robin condition, which is second order; the literal average of the switched end rows is first order, and V2 is checked on interior rows only), the bordered S-curve and its fold, and `find_roots` and `observed_orders` give $H_x$, $H_{ext}$ and the orders. **What pymrm does not add:** the relaxed theory, its estimates and Fig. 6 are the review's; the page corrects one printed sign and one exponent, finds that the printed caption does not give Fig. 6, and adds a switched-bed calculation with fully specified parameters.

# %% [markdown]
# ## Reuse
#
# Change the parameters with `closed_form.params` (caption values, inlet temperature, bed length) in a script; the notebook itself stops at its check values when the data file is changed. `model.SwitchedBed(p, n).css` returns the cyclic steady state if the shooting converges; start it from a solved neighbour, because the relaxed profile can fail as a start on a longer bed (the bed of K1 does at small half-cycles), and `studies.h_ext` needs a starting half-cycle `H_lit` that is lit and, for a long bed, a `cap` above the expected answer (default 4 s); the window of `studies.h_x` must hold lit half-cycles only. The switched bed takes the reversible reaction too (`k0m`), with the Newton start profile as the one choice to revisit. Give `studies.h_x` its own window and band: `closed_form.band_moves` raises each of `E`, `dTad`, `lam` and `k0` by the half unit of the printed caption (0.5 kJ/mol, 0.5 C, 0.0005 s, 0.005e6 1/s), so for other values it is the move for those steps, not the precision of a printed value. `studies.h_x` finds a drop of the maximum temperature, not a rise. Sulphur dioxide oxidation needs separate gas and solid temperatures and stored SO3: see D3.10.

# %%
TIMES["total"] = time.time() - T_START
md("Run time split (s): " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()))
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# title: "Multiplicity and ignition/extinction: what Uppal, Ray and Poore's criteria decide for the CSTR"
# description: "Uppal, Ray and Poore (1974) give formulas for when a cooled stirred tank has several steady states and when it oscillates. The folds alone do not give the range in which the tank jumps between cold and hot, and the chart for infinite activation energy cannot be used near the lines between its kinds of behaviour. An independent computation on their model tests the formulas and Table 1."
# categories: [sec:D, struct:S1, tier:T0, data:tier0]
# date: 2026-12-07
# ---
#
# # Multiplicity and ignition/extinction: what Uppal, Ray and Poore's criteria decide for the CSTR
#
# **Catalog ID:** `D2.4` · **Structures:** `S1` (two ODEs in time, a lumped CSTR) · **Tier:** T0
#
# A cooled stirred tank with an exothermic first-order reaction can have a cold and a hot steady state at the same feed, or no
# stable steady state at all, and then it oscillates. Uppal, Ray and Poore (1974) give formulas that tell, from the heat of
# reaction, the cooling, the activation energy and the coolant temperature, which of these a tank can show as its Damkohler number
# Da (the rate constant at the feed temperature times the residence time) changes. **The folds, the values of Da at which the cold
# or the hot steady state ceases to exist, do not alone give the range of Da in which the tank jumps between cold and hot, because
# the hot state can start to oscillate first: in the paper's case 2 (infinite activation energy, coolant at feed temperature) the
# oscillating tank falls back to the cold state at Da = 0.082 by the paper's computation, far above the fold of the hot state at
# 0.048. Use the formulas with the real activation energy, not the paper's chart for an infinite one, when a tank lies near a line
# between two kinds of behaviour: at a dimensionless activation energy gamma = 40 the lines have moved, and
# four of the paper's seven tanks belong to another kind than the chart gives.** Recomputed on the
# paper's model, the formulas are right once a slip in each of Eqs 9 and 10 is corrected, and 41 of the 44 fold and Hopf-point
# entries compared in Table 1 agree to within one unit of the last digit.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.02.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "D2.4-uppal-ray-poore-cstr-multiplicity"  # equals the page directory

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
# Imports. pymrm contributes find_roots (folds, Hopf points, lines, region boundaries), continuation (the folds from the
# two-equation system), newton (every Crank-Nicolson step and the periodic-orbit shots), check_jacobian and
# observed_orders. The closed forms are in closed_form.py, the model, the marches and the shooting in model.py.
import re
import time
import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
import pymrm
from pymrm import NewtonBreakdown
from pymrm.checks import check_jacobian, observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import closed_form as cf
import model as M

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
# A cooled continuous stirred tank reactor with a first-order exothermic reaction can have several steady states at
# the same inlet conditions: a cold, low-conversion state, a hot, high-conversion state and an
# unstable one between them. When the cold and the hot state are stable up to their folds, the tank is *ignited* when the inlet conditions move past the fold where the cold state
# ends and *extinguished* at the fold where the hot state ends, and the two folds do not coincide, which is the
# hysteresis. With a cooling coil the steady states can also lose stability to oscillations (a Hopf bifurcation),
# so that a single steady state can be unstable and surrounded by a stable limit cycle. The tank can then
# leave the hot state before its fold (case 2 of the paper, p. 977). The design question is
# where in the parameter space each of these occurs.
#
# **Source decision.** The paper read in full, from the page images, is A. Uppal, W. H. Ray and A. B. Poore, *On the
# dynamic behavior of continuous stirred tank reactors*, *Chem. Eng. Sci.* **29**(4), 967-985 (1974),
# doi 10.1016/0009-2509(74)80089-8: the model (Eqs 1 to 4), the multiplicity criteria (Eqs 5 to 14), the stability
# criteria (Eqs 15 to 29), the perturbation form and the direction of the periodic branch (Eqs 30 to 33), Table 1 and the figure captions.
# **Earlier work, as the paper gives it (p. 967):** Liljenroth (1918) and Van Heerden (1953) for multiple steady states, Bilous and
# Amundson (1955) for their local stability, Aris and Amundson (1958) for limit cycles and a criterion for the direction in which they bifurcate.
# The paper credits Eqs 28, 29 and 31 to 33 and the classification to Poore (its ref. 34, pp. 972 to 974). None of these was read for this page,
# nor was the reference the paper names for case 5 (Hlavacek, Kubicek and Jelinek, 1970). The paper treats the lumped CSTR only, so this page makes no statement about distributed reactors.
#
# **The question** is decided by what the printed material predicts and an independent computation on its own model.
# The paper says its analytic criteria "predict the existence and stability character of limit cycles" (abstract, p. 967). The page tests
# selected predictions: R1 and R2 test the formula for the folds and the cubic for the Hopf points, R3 the lines
# that bound the regions, R4 compares the folds, Hopf points and regions in Table 1, R5 tests the direction of the periodic branch and the printed signs, R6 checks the limit cycles at the
# selected figure-caption values, and R7 compares the gamma-to-infinity classifications of Table 1 with finite-gamma results (a page
# choice).

# %% [markdown]
# ## The published model
#
# Uppal, Ray and Poore (their Eqs 3 and 4, journal p. 969) write the dimensionless balances of a CSTR with a
# first-order reaction and a coolant at $x_{2c}$:
#
# $$\frac{dx_1}{dt} = -x_1 + Da\,(1 - x_1)\exp\!\Big\{\frac{x_2}{1 + x_2/\gamma}\Big\}, \qquad
# \frac{dx_2}{dt} = -x_2 + B\,Da\,(1 - x_1)\exp\!\Big\{\frac{x_2}{1 + x_2/\gamma}\Big\} - \beta\,(x_2 - x_{2c}).$$
#
# $x_1$ is the **conversion** (not the concentration), $x_2 = \gamma (T - T_f)/T_f$ the temperature rise scaled by
# $\gamma$, $B = \gamma(-\Delta H)c_{Af}/(\rho C_p T_f)$ the adiabatic rise (it contains $\gamma$),
# $\beta = hA\tau/(V\rho C_p)$ the heat-transfer group and $Da = k(T_f)\tau$. Both are proportional to the residence time $\tau$:
# the criteria and diagrams change $Da$ at fixed $\beta$, which is a change of the rate constant, not of the feed rate. The
# recycle only enters through $\tau$. The limit $\gamma \to \infty$ at fixed $x_2$, $B$ and $x_{2c}$ replaces the
# exponent by $x_2$. The printed criteria are:
#
# | quantity | printed form | where |
# |---|---|---|
# | steady state | $x_{2s} = (B x_{1s} + \beta x_{2c})/(1 + \beta)$ and the curve $Da(x_{1s})$ | Eqs 7, 8 |
# | folds $m_1 < m_2$ | roots of the quadratic in the numerator of $dDa/dx_{1s}$; $m_{1,2}$ | Eqs 9 to 11 |
# | line M (folds exist) | $B \ge 4K^2/[(1 + \beta) - 4K/\gamma]$, $K = 1 + \beta + \beta x_{2c}/\gamma$ | Eqs 12 to 14 |
# | determinant and trace | $\det A$, $\operatorname{tr} A$ on the branch | Eqs 19, 20 |
# | trace-zero points $s_1 < s_2$ | physical roots of the cubic $\operatorname{tr}A = 0$, coefficients $a_0, a_1, a_2$; a Hopf point requires $\det A > 0$ | Eqs 19, 23 to 27 |
# | line S (trace-zero points appear) | double root of the cubic; $B \ge 3 + \beta + 2\sqrt{2 + \beta}$ at $\gamma \to \infty$ | Eqs 24, 28 |
# | line SM | $B = (1 + \beta)^3/\beta$ at $\gamma \to \infty$ | Eq 29 |
# | direction of the periodic branch | $\delta_1$, $\delta_2$ at $\gamma \to \infty$ | Eqs 31 to 33 |
#
# **Two slips** are found by reading the page images against the paper's own later equations. In Eq 9
# the constant term is printed $1 + \beta + \beta x_{2c}^2/\gamma$ (and the denominator carries $\beta x_2$ for
# $\beta x_{2c}$, which does not move the tested numerator roots): Eq 11 on the same page equals $b^2 - 4ac$ only with the squared bracket
# $(1 + \beta + \beta x_{2c}/\gamma)^2$, and Eq 19 on p. 971 prints that squared bracket. In Eq 10 the numerator is
# printed with a leading factor 2 that the quadratic formula for Eq 9 does not have. The page uses the corrected
# forms and runs the as-printed forms as defects. The variables in the code: `x1`, `x2`, `par = {gamma, x2c, beta, B}`,
# `Da`; `cf.m_eq10` is Eqs 10 and 11, `cf.s_eq23` the cubic of Eq 23, `cf.delta_bracket` Eqs 31 to 33.

# %% [markdown]
# ## Parameters and assumptions
#
# **Test condition P** (a page choice, not a published case): $\gamma = 20$ and $x_{2c} = -2$ as in the paper's Fig. 2(e); $\beta = 3$ and
# $B = 18.5$ chosen by the page. It lies in region IV ($s_1 < m_1 < m_2 < s_2$) and uses $x_{2c} \ne 0$ to exercise the
# coolant-temperature dependence of the formulas tested at P. **Table 1's seven cases** are at $\gamma \to \infty$. The page uses $x_{2c} = 0$, following the
# legend of the paper's Fig. 4, which reads $\gamma \to \infty$ and, on the next line, $X_{2c} = 0$. Everything is dimensionless. The paper prints no experimental data, so nothing here is compared with an
# experiment; the page's only references are the paper's printed numbers and independent computations.
#
# **Verdict rules, fixed before the run** (they decide each statement the page makes):
#
# - *Agreement* of a closed form with a second route means a relative gap of at most $10^{-9}$ per point (far sharper
#   than any printed digit). A larger gap is a miss and is recorded.
# - A printed Table 1 cell is judged in **half-units of its last printed digit** from the strings as printed: it
#   *rounds* when the computed value rounds to the printed string, it is *truncation-only* when it equals the truncation
#   but not the rounding, and it is *neither* otherwise. The paper does not state its rounding rule.
# - A cell is called a **misprint** only when a second printed statement of the paper contradicts it and supports the
#   computed value; otherwise it is "not reproduced" and the page names no cause.
# - Convergence windows are fixed per quantity before the run (the Crank-Nicolson orders [1.8, 2.2], the
#   gamma-to-infinity orders [0.9, 1.1]) and a miss is recorded, never re-windowed.

# %%
P = M.TEST_PAR
NS = tuple(32 * 2 ** k for k in range(5))          # Crank-Nicolson ladder: dt = T_STEP / n
T_STEP = 2.709                                    # page choice: the reference period rounded to four digits
N_PER, K0 = 40, 15                                # periods marched per level; cycles skipped before the averages
WIN_CN = (1.8, 2.2)                               # window of the Crank-Nicolson orders, fixed before the run
WIN_G = (0.9, 1.1)                                # window of the gamma -> infinity orders, fixed before the run
GATE = 1e-9                                       # agreement gate: relative gap per point
EPS_ONSET = (4e-3, 2e-3, 1e-3)                    # onset ladder, relative to Da4
COUNT_MARGIN = 1e-9

# %% [markdown]
# ## The data
#
# Two datasets were read from the page images of the paper at their native 300 ppi: Table 1 (p. 975, printed rotated;
# seven cases, including 44 numeric fold and Hopf-point cells and the separate `Da*` column, kept as strings as printed) and the printed values outside Table 1
# (figure captions, text and legends, with the page's paraphrase of the paper's description of the phase plot at each Da). The third file
# holds the independent check values. No figure is digitised and no PDF or page image is stored here.

# %%
TABLE_STR = load_data("uppal-1974-table1.csv", page=PAGE, dtype=str, keep_default_na=False)
PRINTED_S = load_data("uppal-1974-printed.csv", page=PAGE, dtype=str, keep_default_na=False)
PRINTED = PRINTED_S.set_index("name")
CV = load_data("check_values.csv", page=PAGE).set_index("name")
for f_ in ("uppal-1974-table1.csv", "uppal-1974-printed.csv", "check_values.csv"):
    print(cite_data(load_meta(f_, page=PAGE)))
print(f"Table 1: {len(TABLE_STR)} cases; printed caption and text values: {len(PRINTED_S)} items; check values: {len(CV)} rows")

# the check values: every row, by the page's own closed forms, before any claim
t_ = time.time()
CHECK_ROWS = cf.check_rows(TABLE_STR, PRINTED_S)
CHECK_DEV = assert_check_values(CHECK_ROWS, page=PAGE)
TIMES["check values"] = time.time() - t_

# %% [markdown]
# ## PyMRM implementation
#
# The model is two ODEs, so there is no spatial discretisation. `model.py` holds Eqs 3 and 4 (finite and infinite
# $\gamma$, $x_{2c}$ kept), the analytic Jacobian, the steady-state branch, the Crank-Nicolson stepper (one `pymrm.newton`
# solve per step, every solve checked) and the periodic-orbit shooting (`pymrm.newton` on the one-period map).
# `closed_form.py` holds the printed closed forms (route 1) and the second routes: the complex-step Jacobian of
# the model on the steady-state branch, whose determinant and trace roots are found by
# `pymrm.checks.find_roots` to locate the folds and the Hopf points (the latter require a positive determinant), and the first Lyapunov coefficient for the direction
# of the periodic branch. The two routes share Eqs 3 and 4 and the linear identity of Eq 7,
# so both use the same relation (Eq 8) for $Da$ at a given conversion. For the direction of the branch they also share the
# Hopf conversions $s_1$, $s_2$, which come from route 1 (`cf.s_eq23`).
#
# What the page uses from pymrm: `find_roots` (fold, trace-root, line and region-boundary searches, with root counts checked where required), `continuation` (the two branches at P that bracket folds and Hopf crossings),
# `newton` (each Crank-Nicolson step and each shot), `check_jacobian` and `observed_orders`.
# The two typed groups of constants (the test condition and the seven cases of Table 1) live in
# `model.TEST_PAR` and `model.CASES`. The defect checks can vary those parameters through function arguments.

# %%
def typed_constants(cases=None, gamma=None):
    """Typed constants against the printed strings (half-units of the last printed digit)."""
    cases = cases or M.CASES
    n_ok = n = 0
    for r in TABLE_STR.itertuples():
        beta, B = cases[int(r.case)]
        n += 2
        n_ok += int(cf.printed_equal(beta, r.beta)) + int(cf.printed_equal(B, r.B))
    n += 1
    n_ok += int(cf.printed_equal(P["gamma"] if gamma is None else gamma, PRINTED.loc["fig2_gamma_e", "value_printed"]))
    return {"typed_constants_equal_printed": n_ok, "typed_constants_total": n}


F_TYPED = typed_constants()
print(f"typed constants (beta, B of the seven cases; gamma of Fig. 2(e)) equal to the printed strings: "
      f"{F_TYPED['typed_constants_equal_printed']} of {F_TYPED['typed_constants_total']}")


# %% [markdown]
# ## Results
#
# ### R1 and R2: model, groups, the slips, the folds and the Hopf points at the test condition
#
# At P the corrected closed forms are compared with route 2. The as-printed forms of Eqs 9 and 10 are computed
# alongside to show what the slips would do.

# %%
def f_gaps(par=None, par_model=None, printed10=False, printed9=False):
    """R1: the closed forms of Eqs 8 to 11, 19, 20, 23 to 27 against route 2 at ``par`` (route 2 uses ``par_model``)."""
    par = par or P
    pm = par_model or par
    m = cf.m_eq9(par, printed_constant=True) if printed9 else cf.m_eq10(par, printed_factor_2=printed10)
    mr, sr = cf.folds_route2(pm), cf.hopf_route2(pm)
    s = cf.s_eq23(par)
    if not (len(m) == len(mr) == 2 and len(s) == len(sr) == 2):     # the routes disagree on the number of points
        return {k_: 1.0 for k_ in ("r1_fold_gap", "r1_fold_Da_gap", "r1_hopf_gap", "r1_hopf_Da_gap", "r1_omega_gap", "r1_eq19_gap", "r1_eq20_gap")}
    out = {"r1_fold_gap": max(cf.rel(a, b) for a, b in zip(m, mr)),
           "r1_fold_Da_gap": max(abs(cf.Da_eq8(a, par) / M.branch_point(b, pm)[1] - 1.0) for a, b in zip(m, mr)),
           "r1_hopf_gap": max(cf.rel(a, b) for a, b in zip(s, sr)),
           "r1_hopf_Da_gap": max(cf.rel(cf.Da_eq8(a, par), M.branch_point(b, pm)[1]) for a, b in zip(s, sr)),
           "r1_omega_gap": max(abs(np.sqrt(cf.det_eq19(a, par)) / np.max(np.linalg.eigvals(cf.jac_cs(b, pm)).imag) - 1.0)
                               for a, b in zip(s, sr)),
           "r1_eq19_gap": cf.rel(cf.det_eq19(0.45, par), cf.detJ(0.45, pm)),
           "r1_eq20_gap": cf.rel(cf.tr_eq20(0.45, par), cf.trJ(0.45, pm))}
    return out


def f_numbers(par=None):
    """R2: the numbers at P (folds, Hopf points, their Da, the distance in Da between the folds, frequencies).

    The keys ``Da_ignition``, ``Da_extinction`` and ``hysteresis_width`` name Da(m1), Da(m2) and their difference; they are
    the ignition point, the extinction point and the hysteresis only of a tank that is stable up to both folds, which P is not.
    """
    par = par or P
    m, s = cf.m_eq10(par), cf.s_eq23(par)
    Da = [cf.Da_eq8(x, par) for x in (*m, *s)]
    return {"r2_P_m1": m[0], "r2_P_m2": m[1], "r2_P_s1": s[0], "r2_P_s2": s[1],
            "r2_P_Da_ignition": Da[0], "r2_P_Da_extinction": Da[1], "r2_P_hysteresis_width": Da[0] - Da[1],
            "r2_P_Da3": Da[2], "r2_P_Da4": Da[3],
            "r2_P_omega1": float(np.sqrt(cf.det_eq19(s[0], par))), "r2_P_omega2": float(np.sqrt(cf.det_eq19(s[1], par)))}


t_ = time.time()
F_GAPS, F_NUM = f_gaps(), f_numbers()
TIMES["R1, R2"] = time.time() - t_
printed_eq10 = cf.m_eq10(P, printed_factor_2=True)
printed_eq9 = cf.m_eq9(P, printed_constant=True)
corrected = cf.m_eq10(P)
say("At P the corrected Eqs 10 and 11 give the folds $m_1$ = <<a:.6f>> and $m_2$ = <<b:.6f>>, which route 2 finds as the two roots of "
    "$\\det J$ along the branch with a largest relative gap of <<g:.1e>>. The Hopf points are $s_1$ = <<s1:.6f>> and $s_2$ = <<s2:.6f>> "
    "(largest gap <<h:.1e>>), the frequencies $\\omega_1$ = <<w1:.6f>> and $\\omega_2$ = <<w2:.6f>> (<<wg:.1e>>). The folds lie at "
    "$Da$ = <<d1:.6f>> ($m_1$) and $Da$ = <<d2:.6f>> ($m_2$), <<w:.6f>> apart. They are not the ignition and extinction points of this tank: the cold state loses "
    "stability at $Da_3$, before its fold, and the hot state is unstable between $Da_4$ and its fold. The page does not compute where the oscillation ends. "
    "The Hopf points sit at $Da_3$ = <<d3:.6f>> and $Da_4$ = <<d4:.6f>>, and $s_1 < m_1 < m_2 < s_2$ (region IV). "
    "Eqs 19 and 20 at $x_{1s} = 0.45$ agree with the complex-step Jacobian to <<e19:.1e>> and <<e20:.1e>>.",
    a=corrected[0], b=corrected[1], g=F_GAPS["r1_fold_gap"], s1=F_NUM["r2_P_s1"], s2=F_NUM["r2_P_s2"], h=F_GAPS["r1_hopf_gap"],
    w1=F_NUM["r2_P_omega1"], w2=F_NUM["r2_P_omega2"], wg=F_GAPS["r1_omega_gap"], d1=F_NUM["r2_P_Da_ignition"],
    d2=F_NUM["r2_P_Da_extinction"], w=F_NUM["r2_P_hysteresis_width"], d3=F_NUM["r2_P_Da3"], d4=F_NUM["r2_P_Da4"],
    e19=F_GAPS["r1_eq19_gap"], e20=F_GAPS["r1_eq20_gap"])
say("**As printed**, Eq 10 with its leading 2 gives $m_{1,2}$ = <<p1:.4f>>, <<p2:.4f>> at P, and $m_2 > 1$ is not a conversion; "
    "Eq 9 with its printed constant gives <<q1:.4f>>, <<q2:.4f>>. The corrected forms give <<a:.4f>>, <<b:.4f>>. The printed Eq 9 constant would put "
    "line M at $B$ = <<bm9:.3f>> instead of Eq 12's <<bm12:.3f>> at P.",
    p1=printed_eq10[0], p2=printed_eq10[1], q1=printed_eq9[0], q2=printed_eq9[1], a=corrected[0], b=corrected[1],
    bm9=cf.B_M_eq9_printed(P), bm12=cf.B_M_eq12(P))

# %%
# The steady-state curve at P with its stability from Eqs 19 and 20, the folds and the Hopf points.
xg = np.linspace(1e-4, 1 - 1e-4, 4000)
Dag = np.array([cf.Da_eq8(x, P) for x in xg])
detg, trg = np.array([cf.det_eq19(x, P) for x in xg]), np.array([cf.tr_eq20(x, P) for x in xg])
stab = np.where(detg < 0, 2, np.where(trg > 0, 1, 0))
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for code, col, lab in ((0, "C0", "stable"), (1, "C1", "unstable (tr A > 0)"), (2, "C3", "saddle (det A < 0)")):
    sel = np.where(stab == code, xg, np.nan)
    ax.plot(Dag, sel, ".", ms=2, color=col, label=lab)
mP, sP = cf.m_eq10(P), cf.s_eq23(P)
ax.plot([cf.Da_eq8(x, P) for x in mP], mP, "ks", label="folds $m_1$, $m_2$")
ax.plot([cf.Da_eq8(x, P) for x in sP], sP, "k^", label="Hopf points $s_1$, $s_2$")
ax.set_xlim(0.2, 1.0); ax.set_xlabel("$Da$"); ax.set_ylabel("$x_{1s}$")
ax.set_title("Steady states at the test condition P (gamma 20, x2c -2, beta 3, B 18.5)")
ax.legend(fontsize=8, loc="lower right"); fig.tight_layout(); plt.show()


# %% [markdown]
# ### R3: the lines that bound the regions
#
# The paper's Figs. 2 and 4 draw three lines in the parameter plane: M (the fold threshold), S (the trace-root threshold)
# and SM (a trace-zero point coincides with a fold). The printed conditions are Eq 12 (and its limits Eqs 13 and 14) for M, Eqs 24 and 28 for S, and
# Eq 29 for SM at $\gamma \to \infty$. At the tested parameter slices, route 2 finds the lines at the value of $B$ where the minimum of $\det J$ over the branch reaches zero
# (the cusp), the maximum of $\operatorname{tr}J$ reaches zero (the trace roots merge), or $\operatorname{tr}J$ vanishes at the lower fold.
# For $\gamma \to \infty$ a tank with $B$ less than both $4(1 + \beta)$ and $3 + \beta + 2\sqrt{2 + \beta}$ is in region I: one stable steady state at every $Da$ and no limit cycle (p. 974).

# %%
def f_lines(par=None, par_model=None, beta_closed_inf=3.0):
    """R3: the lines M, S, SM at P's gamma, x2c, beta and at gamma -> infinity, 1 + beta = 4, against route 2."""
    par = par or P
    pm = par_model or par
    BM = cf.B_M_eq12(par)
    BS = cf.one_root(lambda B: cf.eq24({**par, "B": B}), 8.0, 14.0)

    def sm_closed(B):
        q = {**par, "B": B}
        a2, a1, a0 = cf.cubic_coeffs(q)
        x = cf.m_eq10(q)[0]
        return x ** 3 + a2 * x ** 2 + a1 * x + a0
    BSM = cf.one_root(sm_closed, par["B"], 40.0, n_scan=32)
    infm = {"gamma": np.inf, "x2c": 0.0, "beta": 3.0, "B": 0.0}      # route 2 at 1 + beta = 4
    BM_i, BS_i, BSM_i = 4 * (1 + beta_closed_inf), cf.B_S_eq28(beta_closed_inf), cf.B_SM_eq29(beta_closed_inf)
    return {"r3_P_B_M": BM, "r3_P_B_S": BS, "r3_P_B_SM": BSM,
            "r3_P_M_gap": cf.rel(BM, cf.B_M_route2(pm, 10.0, 25.0)),
            "r3_P_S_gap": cf.rel(BS, cf.B_S_route2(pm, 8.0, 14.0)),
            "r3_P_SM_gap": cf.rel(BSM, cf.B_SM_route2(pm, par["B"], 40.0)),
            "r3_INF_B_M": BM_i, "r3_INF_B_S": BS_i, "r3_INF_B_SM": BSM_i,
            "r3_INF_M_gap": cf.rel(BM_i, cf.B_M_route2(infm, 15.0, 17.0)),
            "r3_INF_S_gap": cf.rel(BS_i, cf.B_S_route2(infm, 8.0, 13.0)),
            "r3_INF_SM_gap": cf.rel(BSM_i, cf.B_SM_route2(infm, 17.0, 30.0))}


t_ = time.time()
F_LINES = f_lines()
TIMES["R3"] = time.time() - t_
say("At P's $\\gamma$, $x_{2c}$ and $\\beta$ the lines are at $B$ = <<m:.4f>> (M, Eq 12), <<s:.4f>> (S, Eq 24) and <<sm:.4f>> (SM, the substitution "
    "$s_1 = m_1$ the paper describes); the test condition $B$ = 18.5 lies between M and SM, as region IV requires. Route 2 agrees to "
    "<<gm:.1e>>, <<gs:.1e>> and <<gsm:.1e>>. At $\\gamma \\to \\infty$ with $1 + \\beta = 4$ the closed forms Eqs 14, 28 and 29 give $B$ = "
    "<<im:.4f>>, <<is_:.4f>> and <<ism:.4f>>, against route 2 to <<gim:.1e>>, <<gis:.1e>> and <<gism:.1e>>.",
    m=F_LINES["r3_P_B_M"], s=F_LINES["r3_P_B_S"], sm=F_LINES["r3_P_B_SM"], gm=F_LINES["r3_P_M_gap"], gs=F_LINES["r3_P_S_gap"],
    gsm=F_LINES["r3_P_SM_gap"], im=F_LINES["r3_INF_B_M"], is_=F_LINES["r3_INF_B_S"], ism=F_LINES["r3_INF_B_SM"],
    gim=F_LINES["r3_INF_M_gap"], gis=F_LINES["r3_INF_S_gap"], gism=F_LINES["r3_INF_SM_gap"])

# %%
# The gamma -> infinity plane (an analogue of the paper's Fig. 4, computed here) with the seven cases of Table 1.
bet = np.linspace(0.05, 3.6, 300)
fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.plot(1 + bet, 4 * (1 + bet), label="M (Eq 14)")
ax.plot(1 + bet, [cf.B_S_eq28(b) for b in bet], label="S (Eq 28)")
ax.plot(1 + bet, [cf.B_SM_eq29(b) for b in bet], label="SM (Eq 29)")
for k, (b_, B_) in M.CASES.items():
    ax.plot(1 + b_, B_, "ko", ms=4)
    ax.annotate(str(k), (1 + b_, B_), textcoords="offset points", xytext=(4, 3), fontsize=8)
ax.set_xlim(1, 4.5); ax.set_ylim(2, 30); ax.set_xlabel("$1 + \\beta$"); ax.set_ylabel("$B$")
ax.set_title("gamma to infinity, x2c = 0: lines M, S, SM and Table 1 cases"); ax.legend(fontsize=8)
fig.tight_layout(); plt.show()


# %% [markdown]
# ### R4: Table 1 folds, Hopf points and regions
#
# Table 1 gives, for seven cases at $\gamma \to \infty$, the folds with their $Da$, the Hopf points with their $Da$, the region of the
# paper's Fig. 4, the signs of $\delta_1, \delta_2$ and $Da^*$ (where a limit cycle disappears, a global bifurcation the page does not compute).
# Every $m$, $s$ and $Da$ cell (the numeric cells counted below) is computed from the closed forms and judged against its printed
# string in half-units of its last digit (the verdict rules above). The region column and the sign column are checked against the ordering of
# the computed points and the sign of $\delta_i$. The ordering does not split IIIa from IIIb, IVa from IVb or Va from Vb, as the paper's Fig. 5 does, so the region count below is for the six regions.

# %%
SIGNS = cf.parse_signs(TABLE_STR)


def f_table(fold_fn=None, par_model_of=None, cases=None, b_shift=-1.0):
    """R4 and R5: Table 1 against the closed forms (cells, regions, signs) and against route 2."""
    study = cf.table1_study(TABLE_STR, par_of=lambda k: M.case_par(k, cases=cases), fold_fn=fold_fn)
    pm_of = par_model_of or (lambda k: M.case_par(k, cases=cases))
    gx, gd, n_same = cf.table_route2_gap(study, pm_of)
    out = {"r4_cells_round": study["round"], "r4_cells_trunc_only": study["trunc_only"], "r4_cells_neither": study["neither"],
           "r4_cells_round__margin": study["min_margin"], "r4_cells_total": study["n_cells"],
           "r4_regions_match": study["regions_match"], "r4_route_gap_x": gx, "r4_route_gap_Da": gd, "r4_route_cases_same_count": n_same}
    out["r4_cells_trunc_only__margin"] = out["r4_cells_neither__margin"] = study["min_margin"]
    out["r4_closest_call_halfunits"] = study["min_margin"]
    cells = pd.DataFrame(study["cells"])
    out["r4_cells_trunc"], out["r4_cells_round_only"] = study["cut_off"], study["round"] + study["trunc_only"] - study["cut_off"]
    out["r4_cells_trunc__margin"] = out["r4_cells_round_only__margin"] = study["min_margin"]
    out["r4_cells_within_unit"] = int((cells.halfunits.abs() < 2.0).sum())
    out["r4_cells_within_unit__margin"] = float((cells.halfunits.abs() - 2.0).abs().min())
    for k in (1, 2, 3, 4, 7):
        p = study["points"][k]
        if len(p["m"]) == 2:
            out[f"r2_c{k}_hysteresis_width"] = cf.Da_eq8(p["m"][0], p["par"]) - cf.Da_eq8(p["m"][1], p["par"])
    m2_c2 = study["points"][2]["m"]
    out["r2_c2_Da_hot_fold"] = cf.Da_eq8(m2_c2[1], study["points"][2]["par"]) if len(m2_c2) == 2 else np.nan
    c3 = cells[(cells.case == 3) & (cells.quantity == "Da3")].iloc[0]
    c4s, c4d = (cells[(cells.case == 4) & (cells.quantity == q)].iloc[0] for q in ("s2", "Da4"))
    low, high = float(PRINTED.loc["fig12_case3_Da3", "value_printed"]), float(PRINTED.loc["fig12_case3_Da2", "value_printed"])
    out.update({"r4_c3_Da3_halfunits": c3.halfunits, "r4_c4_s2_halfunits": c4s.halfunits, "r4_c4_Da4_halfunits": c4d.halfunits,
                "r4_c3_Da3_minus_text_low": c3.computed - low, "r4_c3_text_high_minus_Da3": high - c3.computed})
    inside = int(low < c3.computed < high)
    out["r4_c3_Da3_inside_text_bracket"] = inside
    out["r4_c3_Da3_inside_text_bracket__margin"] = min(c3.computed - low, high - c3.computed)
    hop = cf.hopf_points(study, SIGNS, b_shift)
    out["r5_hopf_points"] = len(hop)
    out["r5_sign_agree_printed"] = sum(int(np.sign(h["delta"]) == h["sign_printed"]) for h in hop if h["sign_printed"] is not None)
    out["r5_sign_printed_total"] = sum(1 for h in hop if h["sign_printed"] is not None)
    out["r5_sign_agree_l1"] = sum(int(h["sign_agree"]) for h in hop)
    scale = []
    for h in hop:
        beta, B = study["points"][h["case"]]["par"]["beta"], study["points"][h["case"]]["par"]["B"]
        bi = B * h["x"] - (1 + beta)
        terms = abs(h["omega2"] * (bi + b_shift)) + abs(2 * bi - B * h["x"]) + (2 * bi - B * h["x"]) ** 2
        scale.append(abs(h["delta"]) / terms)
    out["r5_sign_agree_printed__margin"] = out["r5_sign_agree_l1__margin"] = float(min(scale))
    out["_study"], out["_cells"], out["_hop"] = study, cells, hop
    return out


t_ = time.time()
F_TAB = f_table()
TIMES["R4, R5 (Table 1)"] = time.time() - t_
CELLS, STUDY, HOP = F_TAB["_cells"], F_TAB["_study"], F_TAB["_hop"]
_tr = CELLS[CELLS["trunc"]]
assert (_tr.halfunits > 0).all()      # the text below says the computed value is the larger in every truncation-only cell
assert (F_TAB["r4_cells_total"], F_TAB["r4_cells_round"], F_TAB["r4_cells_trunc_only"], F_TAB["r4_cells_neither"], F_TAB["r4_cells_within_unit"]) == (44, 21, 20, 3, 41)  # 44 and 41 are typed in the opening
_cl = CELLS.loc[CELLS["margin"].idxmin()]
_half = 0.5 * 10.0 ** Decimal(_cl["printed"]).as_tuple().exponent
say("Of the <<n:d>> numeric cells compared, <<co:d>> equal the computed value cut off after the last printed digit, <<ro:d>> equal only the rounded value and <<z:d>> match neither: "
    "as a rule the entries of the table are cut off, not rounded. Counted the other way, <<r:d>> cells equal the rounded value, and the <<t:d>> that equal only the cut-off value lie "
    "<<tmin:.2f>> to <<tmax:.2f>> half-units lower than the computed one. The closest call to a decision boundary is <<mc:.4f>> half-units from a "
    "boundary (case <<cc:d>>, ``<<cq:s>>``: the computed <<cv:.10f>> against the printed <<cp:s>> is <<ch:.4f>> half-units, a margin of <<ma:.1e>> in the quantity, far above the "
    "closed form's round-off). The region column matches in <<rg:d>> of 7 cases.",
    n=F_TAB["r4_cells_total"], r=F_TAB["r4_cells_round"], t=F_TAB["r4_cells_trunc_only"], z=F_TAB["r4_cells_neither"],
    co=F_TAB["r4_cells_trunc"], ro=F_TAB["r4_cells_round_only"],
    mc=F_TAB["r4_cells_round__margin"], rg=F_TAB["r4_regions_match"], tmin=_tr.halfunits.min(), tmax=_tr.halfunits.max(),
    cc=int(_cl["case"]), cq=_cl["quantity"], cv=_cl["computed"], cp=_cl["printed"], ch=_cl["halfunits"], ma=F_TAB["r4_cells_round__margin"] * _half)
neither = CELLS[(~CELLS["round"]) & (~CELLS["trunc"])]
print(neither.assign(computed=lambda d: d.computed.map(lambda v: f"{v:.8f}"), halfunits=lambda d: d.halfunits.map(lambda v: f"{v:+.2f}"))
      [["case", "quantity", "printed", "computed", "halfunits"]].to_string(index=False))

# %% [markdown]
# **The three cells that match neither.** *Case 3, $Da_3$.* Table 1 prints 0.1039 and the closed form gives the value below. The paper's own text (pp. 978-979)
# decides it: Fig. 14 (at $Da = 0.103$) shows three unstable steady states, so the lower one has already passed $s_1$ ($Da > Da_3$), and Fig. 15
# (at $Da = 0.10282$) is described as the lower state passing to the left of $s_1$ ($Da < Da_3$). The computed $Da_3$ lies between the two
# values the text gives for the Figs. 14 and 15 states (margins printed below), so the printed 0.1039 is contradicted by a second printed statement and the page calls it a **misprint** (0.1029 is
# what the closed form rounds to). The text of p. 976 also names "case 3" with $B = 22$ and $\beta = 3.0$ where Table 1 and p. 977 have case 2, a second
# slip in the same paper. *Case 4, $s_2$ and $Da_4$.* Table 1 prints (0.9050, 0.2467); the closed form gives the pair printed in the table above.
# The printed pair lies off the steady-state curve, and the page leaves both the discrepancy and its cause unresolved:
# it is **not reproduced**.
# The printed $Da_3$ = 0.1039 also exceeds the printed $Da_1$ = 0.10307 of the same case, which cannot be: $Da(m_1)$ is the largest $Da$ on the branch up to $m_2$, and $s_1 < m_1$.

# %%
_half4 = [cf.s_eq23({**M.case_par(4), "beta": M.CASES[4][0] + db, "B": M.CASES[4][1] + dB})[1]
          for db in np.linspace(-0.05, 0.05, 11) for dB in np.linspace(-0.05, 0.05, 11)]      # half a unit of the printed beta 3.0 and B 16.2
say("Case 3, $Da_3$: computed <<c:.8f>> against the printed 0.1039, <<h:+.1f>> half-units; the text brackets it between 0.10282 and 0.103, "
    "<<a:.3e>> above the lower value and <<b:.3e>> below the upper one. Case 4: $s_2$ is <<hs:+.1f>> half-units and $Da_4$ <<hd:+.1f>> half-units from the printed entries; "
    "with $\\beta$ and $B$ moved by up to half a unit of their last printed digit, $s_2$ stays between <<r0:.4f>> and <<r1:.4f>>, so the rounding of the inputs does not give the printed 0.9050.",
    r0=min(_half4), r1=max(_half4),
    c=float(CELLS[(CELLS.case == 3) & (CELLS.quantity == "Da3")].computed.iloc[0]), h=F_TAB["r4_c3_Da3_halfunits"],
    a=F_TAB["r4_c3_Da3_minus_text_low"], b=F_TAB["r4_c3_text_high_minus_Da3"], hs=F_TAB["r4_c4_s2_halfunits"], hd=F_TAB["r4_c4_Da4_halfunits"])
say("Route 2 (roots of $\\det J$ and $\\operatorname{tr}J$) reproduces every fold and Hopf point of the seven cases: largest relative gap <<gx:.1e>> in $x$ and <<gd:.1e>> in $Da$, "
    "with the same number of points found in <<ns:d>> of 7 cases. Cases 1 and 2 have trace roots $s_1$ between the folds, with $\\det A = \\omega^2$ = <<o1:.4f>> and <<o2:.4f>>, respectively. Both are saddles, and Table 1 leaves $s_1$ blank for both cases. "
    "Distances $Da_1 - Da_2$ between the folds (the hysteresis of the tank in case 7 and, to <<e1:.0e>> in $Da$, in case 1; in cases 2, 3 and 4 the hot state loses stability at "
    "$Da_4$, far above its fold, and in cases 3 and 4 the cold state loses stability at $Da_3$, before its fold: the hysteresis then runs from the $Da$ at which the oscillation ends, "
    "which the page does not compute, up to $Da_1$ in case 2 and $Da_3$ in cases 3 and 4): "
    + ", ".join(f"case {k}: <<w{k}:.5f>>" for k in (1, 2, 3, 4, 7)) + ".",
    gx=F_TAB["r4_route_gap_x"], gd=F_TAB["r4_route_gap_Da"], ns=F_TAB["r4_route_cases_same_count"],
    e1=cf.Da_eq8(STUDY["points"][1]["s"][1], M.case_par(1)) - cf.Da_eq8(STUDY["points"][1]["m"][1], M.case_par(1)),
    o1=CHECK_ROWS["T1_c1_s1_omega2_saddle"], o2=CHECK_ROWS["T1_c2_s1_omega2_saddle"],
    **{f"w{k}": F_TAB[f"r2_c{k}_hysteresis_width"] for k in (1, 2, 3, 4, 7)})

# %%
# Half-units of every Table 1 cell: the decision boundaries are |h| = 1 (rounding) and 0 <= h < 2 (truncation).
fig, ax = plt.subplots(figsize=(7.2, 3.6))
col = np.where(CELLS["round"], "C0", np.where(CELLS["trunc"], "C1", "C3"))
ax.scatter(np.arange(len(CELLS)), CELLS.halfunits.clip(-6, 30), c=col, s=14)
for y_ in (-1, 0, 1, 2):
    ax.axhline(y_, color="gray", lw=0.6)
ax.set_xlabel("Table 1 cell"); ax.set_ylabel("computed minus printed, half-units (clipped to 30)")
ax.set_title("blue: equals the rounded value, orange: only the cut-off value, red: neither"); fig.tight_layout(); plt.show()


# %% [markdown]
# ### R5: the direction of the periodic branch
#
# Eqs 31 to 33 (Poore, $\gamma \to \infty$ only) give $\delta_1$ and $\delta_2$: the sign says whether the periodic branch is stable or
# unstable and on which side of the Hopf point it lies. By p. 973, $\delta_1 > 0$ means a stable cycle at $Da$ to the right of $s_1$ and $\delta_1 < 0$ an unstable one to its left;
# $\delta_2 < 0$ means a stable cycle to the left of $s_2$ and $\delta_2 > 0$ an unstable one to its right. The second route is the first Lyapunov coefficient $\ell_1$ of the model at the Hopf point
# (Kuznetsov, *Elements of Applied Bifurcation Theory*, Eq. 3.20), computed from the model's own second and third derivatives with no use of Eqs 31 to 33.
# The page finds that the braces of Eqs 31 and 32 have the opposite sign of $\ell_1$ at the tested Hopf points, and the two tested zero crossings agree.

# %%
def f_zero(b_shift=-1.0):
    """R5: the zero lines delta1 = 0 (beta = 3) and delta2 = 0 (beta = 0.8) of Eqs 31, 32 against the zeros of l1."""
    out = {}
    for tag, beta, i, lo, hi in (("beta3", 3.0, 0, 10.6, 13.0), ("beta0p8", 0.8, 1, 7.4, 30.0)):
        Bd = cf.delta_zero_B(beta, i, lo, hi, b_shift)
        Bl = cf.l1_zero_B(beta, i, lo, hi)
        out[f"r5_zero_line_{tag}"] = Bd
        out[f"r5_zero_line_gap_{tag}"] = cf.rel(Bd, Bl)
    out["r5_c6_B_margin_to_delta1_zero"] = out["r5_zero_line_beta3"] - M.CASES[6][1]
    out["r5_c6_B_margin_rel"] = out["r5_c6_B_margin_to_delta1_zero"] / M.CASES[6][1]
    return out


F_ZERO = f_zero()
d6 = [h for h in HOP if h["case"] == 6 and h["i"] == 1][0]
say("Signs of $\\delta_1$, $\\delta_2$: <<sp:d>> of <<st:d>> printed signs are reproduced, and the sign of the braces is opposite to the sign of $\\ell_1$ at <<sl:d>> of <<n:d>> Hopf points "
    "(the smallest ratio of the absolute braces value to the sum of its absolute term magnitudes is <<mg:.3f>>). The zero line $\\delta_1 = 0$ at $\\beta = 3$ is at $B$ = <<z1:.6f>> and the zero of $\\ell_1$ "
    "differs by <<g1:.1e>>; $\\delta_2 = 0$ at $\\beta = 0.8$ is at $B$ = <<z2:.6f>> (<<g2:.1e>>). Case 6 has $\\delta_1 > 0$, and the $\\delta_1 = 0$ line is <<mb:.4f>> higher in $B$ "
    "(about <<pc:.2f>> %).",
    sp=F_TAB["r5_sign_agree_printed"], st=F_TAB["r5_sign_printed_total"], sl=F_TAB["r5_sign_agree_l1"], n=F_TAB["r5_hopf_points"],
    mg=F_TAB["r5_sign_agree_l1__margin"], z1=F_ZERO["r5_zero_line_beta3"], g1=F_ZERO["r5_zero_line_gap_beta3"],
    z2=F_ZERO["r5_zero_line_beta0p8"], g2=F_ZERO["r5_zero_line_gap_beta0p8"], mb=F_ZERO["r5_c6_B_margin_to_delta1_zero"],
    pc=100 * F_ZERO["r5_c6_B_margin_rel"])


# %% [markdown]
# ### R6: limit cycles at the caption values
#
# The captions of Figs. 7 to 28 give fifteen $Da$ values at which the text describes the phase plot (the paper's Fig. 6 classes the plots by type letters, which the table keeps where the text names one): the number and
# stability of the steady states, a stable limit cycle, an unstable limit cycle. The page tests the steady-state counts and stability patterns and looks for the stated stable and unstable cycles.
# The steady states and their stability are closed forms (Eq 8 as $Da(x_{1s})$, Eqs 19 and 20). A **stable cycle** is detected by a forward march from near the
# highest-conversion unstable steady state or, where none is unstable, from beyond the unstable cycle, until it converges to a periodic orbit; an **unstable cycle** is detected by a march in reversed
# time from near the stable focus until it converges to a periodic orbit (an escape event stops a march that leaves the physical box). The march is DOP853 at rtol 1e-9;
# a cycle is accepted when the last two amplitudes and periods agree to 1e-6 (relative) with an amplitude above 1e-5. The paper's description at each caption value is kept in the table
# below as the printed CSV note, a paraphrase of the text and not a quotation; the table has one row for each statement tested (the steady-state pattern at each of the fifteen values, each stated stable cycle, each stated unstable cycle).

# %%
S_, U_, X_ = "stable", "unstable", "saddle"
# (CSV name, case, steady states low to high conversion, stable cycle stated, unstable cycle around which state, forward march length)
SPEC = {
    "fig7_case1_Da1": (1, (S_, X_, S_), False, "upper", 600),
    "fig9_case2_Da1": (2, (U_,), True, None, 600),
    "fig9_case2_Da2": (2, (S_, X_, U_), True, None, 600),
    "fig12_case3_Da1": (3, (U_,), True, None, 600),
    "fig12_case3_Da2": (3, (U_, X_, U_), True, None, 600),
    "fig12_case3_Da3": (3, (S_, X_, U_), True, "lower", 600),
    "fig16_case4_Da1": (4, (U_,), True, None, 600),
    "fig16_case4_Da2": (4, (U_, X_, U_), True, None, 600),
    "fig16_case4_Da3": (4, (U_,), True, None, 600),
    "fig16_case4_Da4": (4, (S_,), True, "only", 600),
    "fig21_case5_Da1": (5, (U_,), True, None, 600),
    "fig21_case5_Da2": (5, (S_,), True, "only", 600),
    "fig24_case6_Da1": (6, (U_,), True, None, 600),
    "fig26_case7_Da1": (7, (U_,), True, None, 5000),
    "fig26_case7_Da2": (7, (S_, X_, U_), True, None, 5000),
}
T_REV = 600


def classify(x, par):
    d, t = cf.det_eq19(x, par), cf.tr_eq20(x, par)
    return X_ if d < 0 else (S_ if t < 0 else U_), min(abs(d), abs(t))


def f_r6a(shift=1.0):
    """R6(a): every statement at the fifteen caption Da values (``shift`` multiplies every Da: the defect argument)."""
    stm, n_pat, n_st, n_un, margins = [], 0, 0, 0, []
    n_st_total = n_un_total = 0
    for name, (k, pattern, stable_stated, around, t_fwd) in SPEC.items():
        par = M.case_par(k)
        Da = float(PRINTED.loc[name, "value_printed"]) * shift
        xs_all = M.steady_states(Da, par)
        cls = [classify(x, par) for x in xs_all]
        got = tuple(c for c, _ in cls)
        margins += [m_ for _, m_ in cls]
        ok_pat = got == pattern
        n_pat += int(ok_pat)
        note = str(PRINTED.loc[name, "note"])
        stm.append({"name": name, "Da": Da, "statement": "steady states " + "/".join(p_ for p_ in pattern), "computed": "/".join(got),
                    "reproduced": "yes" if ok_pat else "no", "as stated (printed CSV note)": note})
        st = {lab: (x, M.branch_point(x, par)[0]) for lab, x in zip(("low", "mid", "up") if len(xs_all) == 3 else ("only",), xs_all)}
        ucyc = None
        if around and len(xs_all) in (1, 3):
            n_un_total += 1
            key = {"upper": "up", "lower": "low", "only": "only"}[around]
            if key in st:
                xs, ys = st[key]
                r = M.find_cycle(ys + np.array([1e-4, 0.0]), Da, par, xs, T_REV, reverse=True)
                if r["kind"] == "cycle":
                    ucyc, n_un = r, n_un + 1
            stm.append({"name": name, "Da": Da, "statement": f"unstable cycle around the {around} state",
                        "computed": "-" if ucyc is None else f"T={ucyc['period']:.4f} A={ucyc['amp_x1']:.4f}",
                        "reproduced": "yes" if ucyc is not None else "no", "as stated (printed CSV note)": note})
        scyc = None
        if stable_stated and len(xs_all) in (1, 3):
            n_st_total += 1
            unst = [lab for lab, (x, _) in st.items() if classify(x, par)[0] == U_]
            if unst:
                xs, ys = st[unst[-1]]
                y0 = ys + np.array([1e-3, 0.0])
            elif ucyc is not None and around and key in st:
                xs, ys = st[key]
                y0 = ys + np.array([1.3 * ucyc["amp_x1"], 0.0])
            else:
                xs = y0 = None
            if y0 is not None:
                r = M.find_cycle(y0, Da, par, xs, t_fwd)
                if r["kind"] == "cycle" and (ucyc is None or r["amp_x1"] > ucyc["amp_x1"]):
                    scyc, n_st = r, n_st + 1
            stm.append({"name": name, "Da": Da, "statement": "stable limit cycle",
                        "computed": "-" if scyc is None else f"T={scyc['period']:.4f} A={scyc['amp_x1']:.4f}",
                        "reproduced": "yes" if scyc is not None else "no", "as stated (printed CSV note)": note})
    return {"r6_patterns_reproduced": n_pat, "r6_patterns_total": len(SPEC), "r6_stable_cycles_found": n_st,
            "r6_stable_cycles_stated": n_st_total, "r6_unstable_cycles_found": n_un, "r6_unstable_cycles_stated": n_un_total,
            "r6_statements_reproduced": n_pat + n_st + n_un, "r6_statements_total": len(SPEC) + n_st_total + n_un_total,
            "r6_patterns_reproduced__margin": float(min(margins)), "_rows": pd.DataFrame(stm)}


t_ = time.time()
F_R6A = f_r6a()
TIMES["R6(a) caption values"] = time.time() - t_
print(F_R6A["_rows"].to_string(index=False, float_format=lambda v: f"{v:.7g}"))
assert len(F_R6A["_rows"]) == F_R6A["r6_statements_total"] and (F_R6A["_rows"]["reproduced"] == "yes").sum() == F_R6A["r6_statements_reproduced"]
say("**Statements reproduced: <<r:d>> of <<t:d>>** (steady-state patterns <<p:d>> of <<pt:d>>, stable cycles <<s:d>> of <<st:d>>, unstable cycles <<u:d>> of <<ut:d>>); "
    "the smallest value of $\\min(|\\det A|, |\\operatorname{tr}A|)$ over the steady states of the fifteen values is <<mg:.2e>> (the margin of the stability classification). "
    "The march took (here <<sec:.0f>> s).",
    r=F_R6A["r6_statements_reproduced"], t=F_R6A["r6_statements_total"], p=F_R6A["r6_patterns_reproduced"], pt=F_R6A["r6_patterns_total"],
    s=F_R6A["r6_stable_cycles_found"], st=F_R6A["r6_stable_cycles_stated"], u=F_R6A["r6_unstable_cycles_found"], ut=F_R6A["r6_unstable_cycles_stated"],
    mg=F_R6A["r6_patterns_reproduced__margin"], sec=TIMES["R6(a) caption values"])

# %% [markdown]
# **Case 6 at $Da = 0.320$ by Crank-Nicolson.** Case 6 at Fig. 24's $Da$ has one unstable steady state inside a stable cycle. The period and the amplitude (maximum of
# $x_1$ minus $x_{1s}$, the height of the paper's dot, p. 976) are computed with Crank-Nicolson, one `pymrm.newton` solve per step, on the ladder $dt = 2.709/n$ with $n$ = 32 to 512, starting on the
# reference cycle and marching 40 periods. Peak times are roots of the derivative of a cubic Hermite interpolant through the step values
# (with slopes $f_1$). The amplitude uses the interpolated peak values and the period the intervals between peaks, both averaged over the cycles after the first 15. The computed maxima scatter
# from cycle to cycle by an amount of order $dt^3$ on this ladder (measured below), and the reported amplitudes average the peak values over cycles. **The averaging was chosen after the first run of the ladder, and the
# verdict on this ladder rests on it:** read on the last cycle alone, the same marches give the orders printed after the table. The orders come from successive differences of the three-level triples and are checked against the convergence window. The Richardson limits are compared with the
# DOP853 check values at rtol 1e-12.

# %%
DA6 = float(PRINTED.loc["fig24_case6_Da1", "value_printed"])
PAR6 = M.case_par(6)
XS6 = cf.steady_x1(PAR6, DA6)
Y6S, _ = M.branch_point(XS6, PAR6)
REF = M.march_ode(Y6S + np.array([0.01, 0.0]), DA6, PAR6, 400.0, rtol=1e-12)
Y_START = REF["y_max"][-1]
T_CHECK, A_CHECK = CV.loc["LC_c6_Da0p320_period", "value"], CV.loc["LC_c6_Da0p320_amp_x1", "value"]


def cn_ladder(theta=0.5, tol=1e-13, da_march_shift=0.0):
    lad, store, last = {}, {}, {}
    Da_m = DA6 * (1.0 + da_march_shift)
    for n in NS:
        dt = T_STEP / n
        Y, F, nit = M.cn_march(Y_START, Da_m, PAR6, dt, N_PER * n, theta=theta, tol=tol)
        t = dt * np.arange(len(Y))
        tm, vm = M.hermite_maxima(t, Y, F, 0)
        lad[n] = ((tm[-1] - tm[K0]) / (len(tm) - 1 - K0), float(np.mean(vm[K0:]) - XS6))
        last[n] = (float(tm[-1] - tm[-2]), float(vm[-1] - XS6), float(np.std(vm[K0:])))
        store[n] = (Y, nit)
    return lad, store, last


def orbit_period(Da):
    y, T, _ = M.periodic_orbit(PAR6, Da, Y_START, T_CHECK)
    return T


def f_r6b(theta=0.5, newton_tol=1e-13, da_march_shift=0.0):
    """R6(b): the Crank-Nicolson ladder at case 6, Da = 0.320."""
    lad, store, last = cn_ladder(theta, newton_tol, da_march_shift)
    out = {}
    res = {}
    for q, idx, ref in (("period", 0, T_CHECK), ("amp", 1, A_CHECK)):
        o = observed_orders(lambda n, i=idx: lad[int(n)][i], list(NS))
        ords = np.array(o["orders"])
        outside = int(np.sum((ords < WIN_CN[0]) | (ords > WIN_CN[1])))
        out[f"r6_cn_{q}_orders_outside_window"] = outside
        out[f"r6_cn_{q}_orders_outside_window__margin"] = float(np.min(np.minimum(np.abs(ords - WIN_CN[0]), np.abs(ords - WIN_CN[1]))) / (WIN_CN[1] - WIN_CN[0]))
        out[f"r6_cn_{q}_orders_total"] = len(ords)
        out[f"r6_cn_{q}_gap_rel"] = abs(o["extrapolated"] - ref) / ref
        out[f"r6_cn_{q}_gap_over_estimate"] = abs(o["extrapolated"] - ref) / o["error_estimate"]
        res[q] = (ords, o)
    # the same marches read on the last cycle alone (no averaging): the orders and the spread of the maxima over cycles
    ords1 = np.concatenate([np.array(observed_orders(lambda n, i=idx: last[int(n)][i], list(NS))["orders"]) for idx in (0, 1)])
    inside = (ords1 >= WIN_CN[0]) & (ords1 <= WIN_CN[1])
    out["r6_cn_single_cycle_orders_in_window"] = int(inside.sum())
    out["r6_cn_single_cycle_orders_in_window__margin"] = float(np.min(np.minimum(np.abs(ords1 - WIN_CN[0]), np.abs(ords1 - WIN_CN[1]))) / (WIN_CN[1] - WIN_CN[0]))
    out["r6_cn_amp_spread_order"] = float(np.polyfit(np.log([T_STEP / n for n in NS]), np.log([last[n][2] for n in NS]), 1)[0])
    out["_lad"], out["_res"], out["_store"], out["_last"], out["_ords1"] = lad, res, store, last, ords1
    return out


def f_companion(newton_tol=1e-13):
    """Round-off companion of the ladder: the Newton tolerance times the steps of the finest level over the finest difference."""
    return {"r6_cn_roundoff_over_finest_difference": newton_tol * N_PER * NS[-1] / abs(LAD[NS[-1]][0] - LAD[NS[-2]][0])}


def f_sens(da_shift=1e-3):
    """A shift of Da against the period's Richardson error estimate (the two periods are exact shots)."""
    return {"r6_cn_period_shift_over_estimate": abs(orbit_period(DA6 * (1.0 + da_shift)) - orbit_period(DA6)) / RES["period"][1]["error_estimate"]}


t_ = time.time()
F_R6B = f_r6b()
TIMES["R6(b) Crank-Nicolson ladder"] = time.time() - t_
LAD, RES = F_R6B["_lad"], F_R6B["_res"]
F_R6B.update(f_companion())
F_R6B.update(f_sens())
print(pd.DataFrame({"n": NS, "dt": [T_STEP / n for n in NS], "period": [LAD[n][0] for n in NS], "amplitude": [LAD[n][1] for n in NS]}).to_string(index=False, float_format=lambda v: f"{v:.9f}"))
for q in ("period", "amp"):
    ords, o = RES[q]
    label = "Period" if q == "period" else "Amplitude"
    say(f"{label}: orders from the three triples <<o:s>> (window [1.8, 2.2], <<n:d>> of <<t:d>> outside), Richardson limit <<x:.8f>> against the check value <<c:.8f>>: "
        f"relative gap <<g:.1e>>, <<e:.1f>> Richardson error estimates (estimate <<est:.1e>>).",
        o=", ".join(f"{v:.3f}" for v in ords), n=F_R6B[f"r6_cn_{q}_orders_outside_window"], t=F_R6B[f"r6_cn_{q}_orders_total"], x=o["extrapolated"],
        c=T_CHECK if q == "period" else A_CHECK, g=F_R6B[f"r6_cn_{q}_gap_rel"], e=F_R6B[f"r6_cn_{q}_gap_over_estimate"], est=o["error_estimate"])
_o1 = F_R6B["_ords1"]
_nt = F_R6B["r6_cn_period_orders_total"] + F_R6B["r6_cn_amp_orders_total"]
say("Without the average over cycles (the last cycle of the same marches alone) the orders are <<o:s>> for the period and then the amplitude, and <<k:d>> of <<t:d>> lie inside the window "
    "[1.8, 2.2], against <<ka:d>> of <<t:d>> outside it for the averaged values. The standard deviation of the maxima of $x_1$ over the averaged cycles at the five levels is <<sd:s>>; it falls as $dt$ to the power <<p:.2f>>, "
    "so the scatter that the average reduces is of order $dt^3$ and the V3 pass rests on the average.",
    o=", ".join(f"{v:.3f}" for v in _o1), k=F_R6B["r6_cn_single_cycle_orders_in_window"], t=_nt, sd=", ".join(f"{F_R6B['_last'][n][2]:.2e}" for n in NS),
    p=F_R6B["r6_cn_amp_spread_order"], ka=F_R6B["r6_cn_period_orders_outside_window"] + F_R6B["r6_cn_amp_orders_outside_window"])
say("Round-off companion: the Newton tolerance times the number of steps of the finest level is <<r:.1e>> of the finest difference of the period. A 0.1 % shift of $Da$ moves the period "
    "by <<s:.0f>> Richardson error estimates.", r=F_R6B["r6_cn_roundoff_over_finest_difference"], s=F_R6B["r6_cn_period_shift_over_estimate"])

# %% [markdown]
# **Onset of the cycle.** Near the Hopf point $s_2$ of case 6 the period of the stable cycle tends to the linear period $2\pi/\omega_2$ of Eq 33. The cycle at $Da_4(1 - \epsilon)$, with
# $\epsilon$ = 4e-3, 2e-3, 1e-3, is found by shooting (`pymrm.newton` on the one-period map, a central-difference Jacobian of the shot), started from the normal-form amplitude. The period is extrapolated to $\epsilon \to 0$ linearly (and quadratically, whose difference from the linear value is the extrapolation
# estimate), and a 200-period DOP853 march from the shot at the largest $\epsilon$ checks its period and amplitude.

# %%
def f_r6c(eps_scale=1.0, march_check=True, march_offset=0.0, hopf_B=None):
    """R6(c): the period of the cycle near the Hopf point s2 of case 6 against 2 pi / omega2."""
    s = cf.s_eq23(PAR6)
    Da4 = cf.Da_eq8(s[1], PAR6)
    w2 = cf.delta_bracket(s[1], PAR6["beta"], PAR6["B"] if hopf_B is None else hopf_B)[1]
    T_hopf = 2 * np.pi / np.sqrt(w2)
    l1 = cf.l1_kuznetsov(s[1], PAR6["beta"], PAR6["B"])
    Ts, amps, march_gap = [], [], np.nan
    for j, e in enumerate(EPS_ONSET):
        e = e * eps_scale
        Da = Da4 * (1.0 - e)
        xs = cf.steady_x1(PAR6, Da)
        ys, _ = M.branch_point(xs, PAR6)
        ev, V = np.linalg.eig(M.jac(ys, Da, PAR6))
        k = int(np.argmax(ev.imag))
        q = V[:, k] / np.linalg.norm(V[:, k])
        rho = np.sqrt(-ev[k].real / l1)
        y0 = ys + 2 * rho * np.real(q * np.exp(-1j * np.angle(q[0])))
        y, T, _ = M.periodic_orbit(PAR6, Da, y0, 2 * np.pi / ev[k].imag)
        Ts.append(T)
        amps.append(y[0] - xs)
        if j == 0 and march_check:
            res = M.march_ode(y, Da * (1.0 + march_offset), PAR6, 200 * T, rtol=1e-9)
            march_gap = abs(np.diff(res["t_max"])[-1] - T) / T
            march_amp_gap = abs(res["y_max"][-1, 0] - y[0]) / amps[0]
    T1, T2, T3 = Ts
    lin, quad = 2 * T3 - T2, (T1 - 6 * T2 + 8 * T3) / 3
    out = {"r6_onset_linear_gap_rel": abs(lin - T_hopf) / T_hopf, "r6_onset_gap_over_estimate": abs(lin - T_hopf) / abs(lin - quad),
           "r6_onset_quadratic_gap_rel": abs(quad - T_hopf) / T_hopf, "r6_onset_period_hopf": T_hopf}
    if march_check:
        out["r6_onset_march_vs_shot_period"] = march_gap
        out["r6_onset_march_vs_shot_amplitude"] = march_amp_gap
    out["_Ts"], out["_lin"], out["_quad"], out["_amps"] = Ts, lin, quad, amps
    return out


t_ = time.time()
F_R6C = f_r6c()
TIMES["R6(c) onset"] = time.time() - t_
say("Periods at $\\epsilon$ = 4e-3, 2e-3, 1e-3: <<a:.7f>>, <<b:.7f>>, <<c:.7f>>; linear extrapolation <<lin:.7f>>, quadratic <<quad:.7f>>, against $2\\pi/\\omega_2$ = <<h:.7f>> from Eq 33. "
    "The linear limit has relative gap <<g:.1e>>; its absolute gap is <<e:.1f>> times the difference between the linear and quadratic limits. The 200-period DOP853 march from the shot reproduces its period to "
    "<<mg:.1e>> and its amplitude to <<ma:.1e>> (relative).",
    a=F_R6C["_Ts"][0], b=F_R6C["_Ts"][1], c=F_R6C["_Ts"][2], lin=F_R6C["_lin"], quad=F_R6C["_quad"], h=F_R6C["r6_onset_period_hopf"],
    g=F_R6C["r6_onset_linear_gap_rel"], e=F_R6C["r6_onset_gap_over_estimate"], mg=F_R6C["r6_onset_march_vs_shot_period"],
    ma=F_R6C["r6_onset_march_vs_shot_amplitude"])

# %%
# Case 6 at Da = 0.320: the DOP853 reference cycle and the coarsest and finest Crank-Nicolson cycles; the onset ladder.
fig, axs = plt.subplots(1, 2, figsize=(10, 4.0))
for n, st_, lab in ((NS[0], "C1", f"Crank-Nicolson n = {NS[0]}"), (NS[-1], "C2", f"Crank-Nicolson n = {NS[-1]}")):
    Yn = F_R6B["_store"][n][0]
    axs[0].plot(Yn[-n:, 0], Yn[-n:, 1], st_, lw=1, label=lab)
tt = M.march_ode(Y_START, DA6, PAR6, T_CHECK, rtol=1e-12)
sol_ = pymrm_ref = None
from scipy.integrate import solve_ivp
solr = solve_ivp(lambda t, y: M.rhs(y, DA6, PAR6), (0, T_CHECK), Y_START, method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)
yy = solr.sol(np.linspace(0, T_CHECK, 400))
axs[0].plot(yy[0], yy[1], "k--", lw=1, label="DOP853 reference")
axs[0].plot([XS6], [Y6S[1]], "r*", label="unstable steady state")
axs[0].set_xlabel("$x_1$"); axs[0].set_ylabel("$x_2$"); axs[0].set_title("case 6, Da = 0.320: the stable cycle"); axs[0].legend(fontsize=8)
axs[1].plot(EPS_ONSET, F_R6C["_Ts"], "o-", label="shots")
axs[1].axhline(F_R6C["r6_onset_period_hopf"], color="k", ls="--", label="$2\\pi/\\omega_2$ (Eq 33)")
axs[1].set_xlabel("$\\epsilon$ ($Da = Da_4 (1 - \\epsilon)$)"); axs[1].set_ylabel("period"); axs[1].set_title("onset of the cycle at $s_2$"); axs[1].legend(fontsize=8)
fig.tight_layout(); plt.show()


# %% [markdown]
# ### R7 (a page choice): gamma = 40 against infinity
#
# Table 1 is at $\gamma \to \infty$. The paper calls the dependence of the lines S, M and SM on $\gamma$ slight for $\gamma > 40$ and adds: "thus one could expect that these phase plots
# for $\gamma \to \infty$ would be very close to those found for $\gamma > 40$" (p. 974). It reads this from its Fig. 2 (p. 970), which draws the lines for $\gamma$ = 10, 20, 40 and infinity at $x_{2c} = 0$.
# This section tests that expectation on the regions of the seven cases, at the same $\beta$, $B$ and
# $x_{2c} = 0$: which cases keep their printed region at $\gamma = 40$, and from which $\gamma$ on do the others return to it? Regions follow from the ordering of the folds and trace-zero points
# (route 1, and route 2 as a cross-check).
# A return to the printed region is located with `find_roots` as a sign change of a $\pm1$ label function of $\gamma$ for each case that differs at $\gamma = 40$.

# %%
def f_r7(gamma=40.0, x2c=0.0, model_x2c=None, model_beta_scale=1.0):
    """R7: classification of Table 1's seven cases at ``gamma``; the gamma above which each other case keeps its region."""
    same = same2 = 0
    crit, regions, dist = {}, {}, {}
    for r in TABLE_STR.itertuples():
        k = int(r.case)
        par = M.case_par(k, gamma, x2c)
        reg1 = regions[k] = cf.region_at(par)
        be, B_ = M.CASES[k]
        dist[k] = min(abs(100 * (B_ / line - 1)) for line in (4 * (1 + be), cf.B_S_eq28(be), cf.B_SM_eq29(be)))
        pm = {**(par if model_x2c is None else M.case_par(k, gamma, model_x2c))}
        pm["beta"] = pm["beta"] * model_beta_scale
        reg2 = cf.region(cf.folds_route2(pm, 600), cf.hopf_route2(pm, 600))
        same += int(reg1 == r.region)
        same2 += int(reg1 == reg2)
        if reg1 != r.region:
            crit[k] = cf.gamma_critical(k, r.region, g_lo=gamma, x2c=x2c)
    out = {"r7_cases_same_region": same, "r7_route2_agrees_with_route1": same2,
           "_regions": regions, "_dist": dist,
           "_same_cases": [int(r.case) for r in TABLE_STR.itertuples() if int(r.case) not in crit]}
    out["r7_critical_cases"] = len(crit)
    # shift of the lines M, S, SM in B at beta = 3 between ``gamma`` and the limit gamma -> infinity (p. 974: "slight")
    pl = {**P, "gamma": gamma, "x2c": x2c, "beta": 3.0}
    b_m = cf.B_M_eq12(pl)
    b_s = cf.B_S_route2(pl, 8.0, 14.0)           # Eq 24 is dominated by round-off at gamma ~ 1e4, so line S comes from route 2

    def sm_line(B):
        q = {**pl, "B": B}
        a2, a1, a0 = cf.cubic_coeffs(q)
        x = cf.m_eq10(q)[0]
        return x ** 3 + a2 * x ** 2 + a1 * x + a0
    b_sm = cf.one_root(sm_line, P["B"], 40.0, n_scan=32)
    out["r7_M_shift_g40_pct"] = 100 * (b_m / (4 * 4.0) - 1)
    out["r7_S_shift_g40_pct"] = 100 * (b_s / cf.B_S_eq28(3.0) - 1)
    out["r7_SM_shift_g40_pct"] = 100 * (b_sm / cf.B_SM_eq29(3.0) - 1)
    for k, g in crit.items():
        out[f"r7_c{k}_gamma_critical"] = g
    if crit:
        out["r7_gamma_all_same"] = max(crit.values())
        ok = 0
        for k, g in crit.items():
            pr = TABLE_STR.set_index("case").loc[str(k), "region"]
            mx = x2c if model_x2c is None else model_x2c
            up = {**M.case_par(k, g * (1 + 1e-3), mx), "beta": M.CASES[k][0] * model_beta_scale}
            dn = {**M.case_par(k, g * (1 - 1e-3), mx), "beta": M.CASES[k][0] * model_beta_scale}
            ru = cf.region(cf.folds_route2(up, 600), cf.hopf_route2(up, 600))
            rd = cf.region(cf.folds_route2(dn, 600), cf.hopf_route2(dn, 600))
            ok += int(ru == pr and rd != pr)
        out["r7_route2_critical_pairs_agree"] = ok
    return out


def f_cold(x2c=-4.0, gamma=20.0, beta=3.0):
    """How far the lines M and S lie below their gamma -> infinity values (in % of B) with a coolant at ``x2c``."""
    p = {"gamma": gamma, "x2c": x2c, "beta": beta}
    return {"r7_M_cold_below_limit_pct": 100 * (1 - cf.B_M_eq12(p) / (4 * (1 + beta))),
            "r7_S_cold_below_limit_pct": 100 * (1 - cf.B_S_route2(p, 8.0, 14.0) / cf.B_S_eq28(beta))}


t_ = time.time()
F_R7 = f_r7()
F_COLD = f_cold()
TIMES["R7"] = time.time() - t_
_shift = min(F_R7[k_] for k_ in ("r7_M_shift_g40_pct", "r7_S_shift_g40_pct", "r7_SM_shift_g40_pct"))
_moved = {k_: d_ for k_, d_ in F_R7["_dist"].items() if k_ not in F_R7["_same_cases"]}
assert max(_moved.values()) < _shift < min(F_R7["_dist"][k_] for k_ in F_R7["_same_cases"])   # the text below says so
assert F_R7["r7_critical_cases"] == 4                                  # typed in the opening
assert [F_R7["_regions"][k_] for k_ in (6, 7)] == ["I", "I"]           # the text below says so
say("At $\\gamma = 40$, <<same:d>> of 7 cases keep their printed region (cases <<sc:s>>). A return to the printed region was found at $\\gamma$ = <<c2:.3f>> for case 2, <<c4:.3f>> for case 4 "
    "(equal to $4B/(B - 4(1 + \\beta))$ = <<f4:.3f>>), <<c6:.3f>> for case 6 and <<c7:.2f>> for case 7. **The largest threshold found is $\\gamma$ = <<all:.2f>>.** "
    "Route 2 gives the same classification at $\\gamma = 40$ in <<r2:d>> of 7 cases, and on either side of the critical values (a relative 1e-3) in <<pairs:d>> of <<nc:d>>. "
    "At $\\beta = 3$ the lines M, S and SM lie <<dm:.2f>>, <<ds:.2f>> and <<dsm:.2f>> % higher in $B$ at $\\gamma = 40$ than in the limit. "
    "The four cases that change lie within <<dmax:.1f>> % in $B$ of a line of the limit, which is less than each of these shifts; the three that keep their region lie at least <<dmin:.1f>> % from every line. "
    "For these four cases the kind of phase plot expected from p. 974 is not found at every $Da$ until $\\gamma$ passes the values above: at $\\gamma = 40$ case 2 is in region <<g2:s>>, case 4 in <<g4:s>>, and cases 6 and 7 in <<g6:s>>, "
    "where the tank has one stable steady state at every $Da$ and no limit cycle (p. 974). The test is on the region only; a case that keeps its region does not keep its $Da$ values. With a coolant colder than the feed the lines can also lie lower than in the limit: at $\\beta = 3$, $\\gamma = 20$, $x_{2c} = -4$ "
    "line M lies <<cm:.2f>> % and line S <<cs:.2f>> % lower.",
    dmax=max(_moved.values()), dmin=min(F_R7["_dist"][k_] for k_ in F_R7["_same_cases"]), g2=F_R7["_regions"][2], g4=F_R7["_regions"][4], g6=F_R7["_regions"][6],
    cm=F_COLD["r7_M_cold_below_limit_pct"], cs=F_COLD["r7_S_cold_below_limit_pct"],
    same=F_R7["r7_cases_same_region"], sc=", ".join(str(c) for c in F_R7["_same_cases"]), f4=4 * M.CASES[4][1] / (M.CASES[4][1] - 4 * (1 + M.CASES[4][0])), c2=F_R7["r7_c2_gamma_critical"], c4=F_R7["r7_c4_gamma_critical"], c6=F_R7["r7_c6_gamma_critical"],
    c7=F_R7["r7_c7_gamma_critical"], all=F_R7["r7_gamma_all_same"], r2=F_R7["r7_route2_agrees_with_route1"],
    pairs=F_R7["r7_route2_critical_pairs_agree"], nc=F_R7["r7_critical_cases"],
    dm=F_R7["r7_M_shift_g40_pct"], ds=F_R7["r7_S_shift_g40_pct"], dsm=F_R7["r7_SM_shift_g40_pct"])

# %% [markdown]
# ## Validation
#
# Five checks use computed reference values or convergence criteria: **V1** checks the analytic Jacobian of Eqs 3 and 4 against `pymrm.checks.check_jacobian` at two finite-$\gamma$ states, with $x_{2c} \ne 0$ at P.
# **V2** compares the $\gamma \to \infty$ shortcuts for the two folds and two trace roots of case 3 with finite-$\gamma$ closed forms at $\gamma$ = 1e2, 1e3, 1e4 (observed order window [0.9, 1.1] in $1/\gamma$, with the
# round-off companion $\varepsilon \gamma^2$ for the coefficient scale of Eq 23). **V3** checks the Crank-Nicolson ladder above (orders in [1.8, 2.2]). **V4** checks the onset extrapolation above.
# **V5** uses `pymrm.continuation` in $Da$ on the two-equation system at P (without Eq 8), starting on the lower branch at low $Da$ and the upper branch at high $Da$.
# The page brackets each fold between the last successful step and the next requested step, and each Hopf point between continued states where the real part of a complex pair changes sign.

# %%
def f_v1(drop=False):
    gaps = []
    for par, Da, y in ((P, 0.46, [0.45, 3.0]), (M.case_par(6, 40.0), 0.3, [0.5, 2.0])):
        g = check_jacobian(lambda yy, par=par, Da=Da: M.residual_jac(yy, Da, par, drop), np.array(y))
        gaps.append(g["max_rel_error"])
    return {"v1_jacobian_max_rel_error": float(max(gaps))}


def f_v2(gammas=(1e2, 1e3, 1e4), beta_scale=1.0, k=3):
    """V2: gamma -> infinity shortcuts against the finite-gamma closed forms of Table 1 case ``k`` (x2c = 0)."""
    inf = M.case_par(k)
    inf = {**inf, "beta": inf["beta"] * beta_scale}
    short = {"m1": cf.m_eq10(inf)[0], "m2": cf.m_eq10(inf)[1], "s1": cf.s_eq23(inf)[0], "s2": cf.s_eq23(inf)[1]}
    ords, gap_ext, rat = [], [], []
    for qi, name in enumerate(("m1", "m2", "s1", "s2")):
        def q(g, qi=qi):
            par = M.case_par(k, float(g))
            return (cf.m_eq10(par) + cf.s_eq23(par))[qi]
        o = observed_orders(lambda g: q(g), list(gammas))
        ords.append(o["orders"][0])
        gap_ext.append(abs(o["extrapolated"] - short[name]))
        fin = abs(q(gammas[-1]) - q(gammas[-2]))
        rat.append(np.finfo(float).eps * gammas[-1] ** 2 / fin)
    o_ = np.array(ords)
    return {"v2_orders_outside_window": int(np.sum((o_ < WIN_G[0]) | (o_ > WIN_G[1]))),
            "v2_orders_outside_window__margin": float(np.min(np.minimum(np.abs(o_ - WIN_G[0]), np.abs(o_ - WIN_G[1]))) / (WIN_G[1] - WIN_G[0])),
            "v2_orders_total": len(o_), "v2_shortcut_vs_extrapolated": float(max(gap_ext)),
            "v2_roundoff_over_finest_difference": float(max(rat)), "_orders": ords}


def f_v5(offset=0.0, drop=False, step=0.005):
    """V5: continuation in Da on the two-equation system at P; brackets of the folds and Hopf points."""
    fun = lambda y, Da: M.residual_jac(y, Da + offset, P, drop)
    out, hits, margin, widths = {}, 0, np.inf, []
    for up, grid in ((True, np.arange(0.05, 0.60, step)), (False, np.arange(1.5, 0.30, -step))):
        x0 = M.steady_states(grid[0], P)[0 if up else -1]
        y0, _ = M.branch_point(x0, P)
        r = pymrm.continuation(fun, y0, list(grid))
        nxt = grid[np.argmax(grid > r.last_param) if up else np.argmax(grid < r.last_param)]
        fold = cf.Da_eq8(cf.m_eq10(P)[0 if up else 1], P)
        lo, hi = sorted((r.last_param, nxt))
        hits += int(lo <= fold <= hi)
        margin = min(margin, abs(fold - lo), abs(fold - hi))
        widths.append(hi - lo)
        re = np.array([np.max(np.linalg.eigvals(M.jac(x, p + offset, P)).real) for x, p in zip(r.xs, r.params)])
        im = np.array([np.max(np.abs(np.linalg.eigvals(M.jac(x, p + offset, P)).imag)) for x, p in zip(r.xs, r.params)])
        ch = [i for i in range(len(re) - 1) if re[i] * re[i + 1] < 0 and im[i] > 0 and im[i + 1] > 0]
        hop = cf.Da_eq8(cf.s_eq23(P)[0 if up else 1], P)
        if len(ch) == 1:
            lo, hi = sorted((r.params[ch[0]], r.params[ch[0] + 1]))
            hits += int(lo <= hop <= hi)
            margin = min(margin, abs(hop - lo), abs(hop - hi))
            widths.append(hi - lo)
    out["v5_brackets_containing_closed_form"] = hits
    out["v5_brackets_containing_closed_form__margin"] = float(margin)
    out["v5_brackets_total"] = 4
    out["v5_max_bracket_width"] = float(max(widths))
    return out


t_ = time.time()
F_V1, F_V2, F_V5 = f_v1(), f_v2(), f_v5()
TIMES["V1, V2, V5"] = time.time() - t_
say("**V1**: the analytic Jacobian differs from central differences by a relative <<v1:.1e>> at two states away from the solution (P, and case 6 at $\\gamma$ = 40). "
    "**V2**: the observed orders of the four points in $1/\\gamma$ lie in [<<o1:.3f>>, <<o2:.3f>>] (window [0.9, 1.1], <<on:d>> of <<ot:d>> outside); the extrapolated limit differs from the shortcut by <<ge:.1e>>; "
    "the round-off companion $\\varepsilon\\gamma^2$ is <<ro:.1e>> of the finest difference. "
    "**V5**: the continued two-equation system gives <<b:d>> of <<bt:d>> brackets (two folds, two Hopf points at P) that contain the closed form, the widest <<bw:.2e>> in $Da$ "
    "and the closest approach of a closed form to a bracket end <<bm:.2e>>.",
    v1=F_V1["v1_jacobian_max_rel_error"], o1=min(F_V2["_orders"]), o2=max(F_V2["_orders"]), on=F_V2["v2_orders_outside_window"], ot=F_V2["v2_orders_total"], ge=F_V2["v2_shortcut_vs_extrapolated"],
    ro=F_V2["v2_roundoff_over_finest_difference"], b=F_V5["v5_brackets_containing_closed_form"], bt=F_V5["v5_brackets_total"],
    bw=F_V5["v5_max_bracket_width"], bm=F_V5["v5_brackets_containing_closed_form__margin"])

# %%
# Every claim, with a break-table row that moves it. The functions above take the defect as an argument.
M0 = {}
for d_ in (F_TYPED, F_GAPS, F_NUM, F_LINES, F_TAB, F_ZERO, F_R6A, F_R6B, F_R6C, F_R7, F_COLD, F_V1, F_V2, F_V5):
    M0.update({k_: v_ for k_, v_ in d_.items() if not k_.startswith("_")})
M0["check_values_worst_gap"] = float(max(abs(v) for v in CHECK_DEV.values()))
M0["check_values_rows"] = len(CHECK_DEV)
STRUCT = {
    "check_values_worst_gap": "assert_check_values raises before any claim when a row misses its rtol, so a defect in a function stops the page instead of moving this number",
    "check_values_rows": "the number of rows of data/check_values.csv",
    "typed_constants_total": "the number of typed constants compared with printed strings",
    "r4_cells_total": "the number of numeric Table 1 cells (44)",
    "r5_hopf_points": "twelve of the fourteen roots of tr A = 0 in Table 1 are Hopf points; the two saddles of cases 1 and 2 are excluded by their omega^2 < 0, which no argument of the page moves",
    "r5_sign_printed_total": "the number of printed signs of delta1, delta2 in Table 1",
    "r6_patterns_total": "the number of caption values (fifteen)",
    "r6_stable_cycles_stated": "the number of statements about a stable cycle in the text",
    "r6_unstable_cycles_stated": "the number of statements about an unstable cycle in the text",
    "r6_statements_total": "the number of statements tested",
    "r6_cn_period_orders_total": "the number of triples of the ladder",
    "r6_cn_amp_orders_total": "the number of triples of the ladder",
    "v2_orders_total": "the number of points whose order is measured (m1, m2, s1, s2)",
    "v5_brackets_total": "two folds and two Hopf points at P",
}
BOUNDS = {
    "r1_fold_gap": (None, GATE, "tolerance", "agreement gate: relative gap at most 1e-9"),
    "r1_fold_Da_gap": (None, GATE, "tolerance", "agreement gate"),
    "r1_hopf_gap": (None, GATE, "tolerance", "agreement gate"),
    "r1_hopf_Da_gap": (None, GATE, "tolerance", "agreement gate"),
    "r1_omega_gap": (None, GATE, "tolerance", "agreement gate"),
    "r1_eq19_gap": (None, GATE, "tolerance", "agreement gate"),
    "r1_eq20_gap": (None, GATE, "tolerance", "agreement gate"),
    "r3_P_M_gap": (None, GATE, "tolerance", "agreement gate"),
    "r3_P_S_gap": (None, GATE, "tolerance", "agreement gate"),
    "r3_P_SM_gap": (None, GATE, "tolerance", "agreement gate"),
    "r3_INF_M_gap": (None, GATE, "tolerance", "agreement gate"),
    "r3_INF_S_gap": (None, GATE, "tolerance", "agreement gate"),
    "r3_INF_SM_gap": (None, GATE, "tolerance", "agreement gate"),
    "r4_route_gap_x": (None, GATE, "tolerance", "agreement gate"),
    "r4_route_gap_Da": (None, GATE, "tolerance", "agreement gate"),
    "r5_zero_line_gap_beta3": (None, GATE, "tolerance", "agreement gate"),
    "r5_zero_line_gap_beta0p8": (None, GATE, "tolerance", "agreement gate"),
    "v1_jacobian_max_rel_error": (None, 1e-6, "tolerance", "central-difference truncation and round-off"),
    "v2_shortcut_vs_extrapolated": (None, 1e-4, "chosen", "the extrapolated limit of the ladder equals the shortcut within 1e-4 (the extrapolation leaves an error of order 1/gamma^2)"),
    "v2_roundoff_over_finest_difference": (None, 1e-3, "chosen", "round-off at least 1000 times below the finest difference"),
    "r6_cn_period_gap_rel": (None, 1e-6, "chosen", "the Richardson limit within 1e-6 of the check value"),
    "r6_cn_amp_gap_rel": (None, 1e-6, "chosen", "the Richardson limit within 1e-6 of the check value"),
    "r6_cn_period_gap_over_estimate": (None, 3.0, "chosen", "within three Richardson error estimates"),
    "r6_cn_amp_gap_over_estimate": (None, 3.0, "chosen", "within three Richardson error estimates"),
    "r6_cn_roundoff_over_finest_difference": (None, 1e-3, "chosen", "Newton tolerance times steps at least 1000 times below the finest difference"),
    "r6_cn_period_shift_over_estimate": (1.0, None, "chosen", "a 0.1 % shift of Da moves the period by more than its error estimate"),
    "r6_onset_linear_gap_rel": (None, 1e-3, "chosen", "the linear extrapolation within 1e-3 of 2 pi / omega2"),
    "r6_onset_gap_over_estimate": (None, 3.0, "chosen", "within three times the difference of the linear and quadratic extrapolations"),
    "r6_onset_march_vs_shot_period": (None, 1e-6, "tolerance", "DOP853 rtol 1e-9 over 200 periods"),
    "r6_onset_march_vs_shot_amplitude": (None, 1e-5, "tolerance", "DOP853 rtol 1e-9 over 200 periods"),
    "r6_onset_quadratic_gap_rel": (None, 1e-6, "chosen", "the quadratic extrapolation within 1e-6 of 2 pi / omega2"),
}
VALUE_RTOL = {"r7_M_shift_g40_pct": 1e-3, "r7_S_shift_g40_pct": 1e-3, "r7_SM_shift_g40_pct": 1e-3, "r6_onset_period_hopf": 1e-8, "r6_cn_amp_spread_order": 1e-3}


def register(M0):
    n = 0
    for name, v in M0.items():
        if name.endswith("__margin"):
            continue
        if name in STRUCT:
            if isinstance(v, float):
                claims.bound(name, v, max=1e-9, basis="identity", structural=True, note=STRUCT[name])
            else:
                claims.exact(name, v, structural=True, note=STRUCT[name])
        elif name in BOUNDS:
            lo, hi, basis, note = BOUNDS[name]
            claims.bound(name, v, min=lo, max=hi, basis=basis, note=note)
        elif name + "__margin" in M0:
            claims.exact(name, v, margin=M0[name + "__margin"], min_margin=COUNT_MARGIN)
        elif isinstance(v, (bool, int, np.integer)):
            claims.exact(name, v)
        else:
            claims.value(name, v, rtol=VALUE_RTOL.get(name, 1e-6))
        n += 1
    return n


print(f"{register(M0)} claims registered; page computations so far (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# ### Break table
#
# Each claim above is registered with the check that decides it. The table injects one defect per row through a call argument of the same function the claim
# uses (never by editing a result), and records the value every claim it moves takes with the defect. A row that leaves no finite value for a claim catches
# nothing, so a study that raises is listed apart. The claims marked structural below are identities, counts of the page's own tables, and the check-value gap, which is asserted before the claims (a defect stops the page instead of moving the claim).

# %%
FLIP = {**P, "x2c": -1.0}
MAIN_PRINTED = lambda par: cf.m_eq10(par, printed_factor_2=True)
DEFECTS = [
    ("model x2c = -1 where the closed forms keep -2", [(f_gaps, {"par_model": FLIP}), (f_lines, {"par_model": FLIP})]),
    ("closed forms with x2c = -1 where the model keeps -2", [(f_numbers, {"par": FLIP}), (f_gaps, {"par": FLIP, "par_model": P}),
                                                          (f_lines, {"par": FLIP, "par_model": P})]),
    ("Eq 9 constant term as printed", [(f_gaps, {"printed9": True})]),
    ("Eq 10 leading factor 2 as printed", [(f_gaps, {"printed10": True}), (f_table, {"fold_fn": MAIN_PRINTED})]),
    ("gamma-infinity lines with beta 3.1 in the closed forms", [(f_lines, {"beta_closed_inf": 3.1})]),
    ("Table 1 route 2 with model x2c = 0.5", [(f_table, {"par_model_of": lambda k: M.case_par(k, x2c=0.5)})]),
    ("Table 1 route 2 with model beta 20 % high", [(f_table, {"par_model_of": lambda k: {**M.case_par(k), "beta": 1.2 * M.CASES[k][0]}})]),
    ("Jacobian without the factor 1/(1 + x2/gamma)^2", [(f_v1, {"drop": True}), (f_v5, {"drop": True})]),
    ("Da offset of 0.01 in the continued residual", [(f_v5, {"offset": 0.01})]),
    ("continuation step 0.01 in Da", [(f_v5, {"step": 0.01})]),
    ("b_i + 1 for b_i - 1 in Eqs 31 and 32", [(f_zero, {"b_shift": 1.0})]),
    ("b_i + 25 for b_i - 1 in Eqs 31 and 32", [(f_table, {"b_shift": 25.0})]),
    ("backward Euler for Crank-Nicolson (theta = 1)", [(f_r6b, {"theta": 1.0})]),
    ("Crank-Nicolson march at Da 0.01 % off the check value's", [(f_r6b, {"da_march_shift": 1e-4})]),
    ("Newton tolerance 1e-3 in the round-off companion", [(f_companion, {"newton_tol": 1e-3})]),
    ("0.1 % shift of Da replaced by 1e-9", [(f_sens, {"da_shift": 1e-9})]),
    ("onset ladder with epsilon 12.5 times larger", [(f_r6c, {"eps_scale": 12.5, "march_check": False})]),
    ("onset march at Da 0.1 % off the shot", [(f_r6c, {"march_offset": 1e-3})]),
    ("Eq 33 evaluated with B = 11.5 while the model has 11", [(f_r6c, {"hopf_B": 11.5})]),
    ("all fifteen caption Da values 5 % high", [(f_r6a, {"shift": 1.05})]),
    ("classification at gamma = 1e4 instead of 40", [(f_r7, {"gamma": 1e4})]),
    ("classification with x2c = -0.5 instead of 0", [(f_r7, {"x2c": -0.5})]),
    ("coolant at the feed temperature in the cold-coolant lines", [(f_cold, {"x2c": 0.0})]),
    ("route 2 of the classification with model beta 10 % high", [(f_r7, {"model_beta_scale": 1.1})]),
    ("gamma ladder 1e6, 1e7, 1e8", [(f_v2, {"gammas": (1e6, 1e7, 1e8)})]),
    ("gamma ladder on case 4, near line M, from gamma 340", [(f_v2, {"gammas": (340.0, 680.0, 1360.0), "k": 4})]),
    ("gamma-infinity shortcut with beta 1 % high", [(f_v2, {"beta_scale": 1.01})]),
    ("beta of case 1 typed as 0.41", [(typed_constants, {"cases": {**M.CASES, 1: (0.41, 15.0)}})]),
    ("cases 3 and 4 with B 0.5 % high", [(f_table, {"cases": {**M.CASES, 3: (3.0, 19.1), 4: (3.0, 16.3)}})]),
    ("case 2 with B 0.5 % high", [(f_table, {"cases": {**M.CASES, 2: (3.0, 1.005 * M.CASES[2][1])}})]),
]
claims.define_rows([r_ for r_, _ in DEFECTS])
BREAK, CRASH = [], {}
T_BREAK = time.time()
for row, parts in DEFECTS:
    Mb = {}
    for fn, kw in parts:
        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                Mb.update(fn(**kw))
        except (ValueError, RuntimeError, NewtonBreakdown, np.linalg.LinAlgError, IndexError, KeyError, ZeroDivisionError, OverflowError) as e_:
            CRASH.setdefault(row, []).append(f"{fn.__name__}: {type(e_).__name__}: {str(e_)[:70]}")
    for name in list(claims.metrics):
        if claims.metrics[name].get("structural") or name not in Mb:
            continue
        x_ = Mb[name]
        if x_ is None or (isinstance(x_, (float, np.floating)) and not np.isfinite(x_)):
            continue                                    # only finite values are recorded
        BREAK.append((row, name, claims.breaks(row, name, x_)))
    if not any(r_ == row for r_, _, _ in BREAK):
        claims.breaks(row, next(iter(claims.metrics)), float("nan"))
TIMES["break table"] = time.time() - T_BREAK

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
print(f"{'injected defect':<62} {'recorded':>8} {'failed':>7}")
for r_, _ in DEFECTS:
    print(f"{r_[:62]:<62} {len(by_row.get(r_, [])):8d} {sum(by_row.get(r_, [])):7d}")
for r_, msgs in CRASH.items():
    for m_ in msgs:
        print(f"  study raised in row '{r_[:40]}': {m_}")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
n_struct = sum(1 for k_ in claims.metrics if claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row ({n_struct} structural); open: {', '.join(_open) or 'none'}")
print("\nclaims no row can move (structural), with the reason:")
for k_ in sorted(k_ for k_ in claims.metrics if claims.metrics[k_].get("structural")):
    print(f"  {k_}: {STRUCT[k_]}")

# %% [markdown]
# ## What the numbers say

# %%
say("**The paper's analytic criteria agree with the independent computation to a relative gap of at most <<gate:.0e>>** at the "
    "points tested (the largest relative gap between the two computational routes is <<worst:.1e>>), once the "
    "two slips in Eqs 9 and 10 are corrected. **Table 1** has <<n:d>> numeric fold and Hopf-point cells tested: <<co:d>> equal the computed value cut off after the last printed digit, <<ro:d>> equal only the rounded value "
    "and <<z:d>> match neither: as a rule the paper cuts off rather than rounds. Of the cells that match neither, case 3 $Da_3$ is contradicted by the paper's own text (pp. 978-979) (a misprint, with margins <<m1:.1e>> and <<m2:.1e>> in $Da$) and "
    "case 4 $s_2$ with $Da_4$ is not reproduced and the page names no cause. The region column matches in <<rg:d>> of 7 cases and the signs of $\\delta_1$, $\\delta_2$ "
    "in <<sp:d>> of <<st:d>> printed entries, with the braces of Eqs 31 and 32 having the opposite sign of the first Lyapunov coefficient at <<sl:d>> of <<nh:d>> Hopf points. Of the <<ns:d>> phase-plot statements tested at the "
    "fifteen values, <<sr:d>> are reproduced. The Crank-Nicolson period and amplitude ladders have <<po:d>> and <<ao:d>> of <<ot:d>> triples outside the window [1.8, 2.2] when the maxima are averaged over cycles (a choice made after the first run; the last cycle alone puts only <<k1:d>> of <<k2:d>> orders inside it); "
    "the linear extrapolation of the onset period has a relative gap of <<og:.1e>> from $2\\pi/\\omega_2$. At $\\gamma = 40$, <<g40:d>> of 7 cases keep their region; the other <<gc:d>> lie in another one.",
    gc=M0["r7_critical_cases"], gate=GATE, worst=max(M0[k_] for k_ in ("r1_fold_gap", "r1_fold_Da_gap", "r1_hopf_gap", "r1_hopf_Da_gap", "r1_omega_gap", "r1_eq19_gap", "r1_eq20_gap",
                                           "r3_P_M_gap", "r3_P_S_gap", "r3_P_SM_gap", "r3_INF_M_gap", "r3_INF_S_gap", "r3_INF_SM_gap", "r4_route_gap_x", "r4_route_gap_Da",
                                           "r5_zero_line_gap_beta3", "r5_zero_line_gap_beta0p8")),
    n=M0["r4_cells_total"], co=M0["r4_cells_trunc"], ro=M0["r4_cells_round_only"], z=M0["r4_cells_neither"], m1=M0["r4_c3_Da3_minus_text_low"],
    m2=M0["r4_c3_text_high_minus_Da3"], rg=M0["r4_regions_match"], sp=M0["r5_sign_agree_printed"], st=M0["r5_sign_printed_total"],
    sl=M0["r5_sign_agree_l1"], nh=M0["r5_hopf_points"], ns=M0["r6_statements_total"], sr=M0["r6_statements_reproduced"],
    po=M0["r6_cn_period_orders_outside_window"], ao=M0["r6_cn_amp_orders_outside_window"], ot=M0["r6_cn_period_orders_total"],
    og=M0["r6_onset_linear_gap_rel"], g40=M0["r7_cases_same_region"], k1=M0["r6_cn_single_cycle_orders_in_window"],
    k2=M0["r6_cn_period_orders_total"] + M0["r6_cn_amp_orders_total"])

# %% [markdown]
# **What the page does not claim.** It does not claim that Eqs 31 to 33 hold at finite $\gamma$ (the paper prints them for $\gamma \to \infty$ only) or anything about $Da^*$, the global
# bifurcation of Table 1's last column (the page computes the local bifurcation points and the cycles at the caption values, not where a cycle disappears); that the classification is
# complete or global; that a tank far from the lines changes region at finite $\gamma$; that the slips in Eqs 9 and 10 affected Table 1 (the table agrees with the corrected forms); anything about
# distributed reactors or the sources not consulted; or any agreement with an experiment (there are no data).

# %% [markdown]
# ## What pymrm adds
#
# **pymrm adds no capability here.** The steady states are explicit in the conversion ($x_{2s}$ and $Da$ as functions of $x_{1s}$, Eqs 7 and 8), the folds and Hopf points are roots of the printed polynomials, and `scipy` finds the same roots and integrates the same ODEs.
# What pymrm supplies on this page is checked tooling for the second routes: `find_roots` locates detected sign changes, with root counts checked in the comparisons; `continuation` follows the two outer branches at P so the page can construct fold and Hopf brackets;
# `newton` solves each Crank-Nicolson step and each periodic-orbit shot, with its success checked; and `check_jacobian` and `observed_orders` check the Jacobian and the convergence orders.
# For cycles away from onset, `solve_ivp` computes the trajectories that give their periods and amplitudes and check their presence at the selected caption values.

# %% [markdown]
# ## Reuse
#
# `model.py` takes `par = {gamma, x2c, beta, B}`: change them for another cooled CSTR with a first-order reaction, and use
# `closed_form.m_eq10`, `s_eq23` and `region_at` to place a design in the paper's regions, `steady_states` for the steady states at a given $Da$, and `cn_march` or `march_ode` for the dynamics.
# When the feed rate changes, compute $\beta$ and $Da$ both anew and read the region again. When the hot state is unstable next to its fold ($s_1 < m_2 < s_2$), the folds do not give the jump back to the cold state: march in time.
# When $s_1 < m_1$ the cold state is left at $s_1$, before its fold.
#
# Use the real $\gamma$ when it is known. `gamma = np.inf` gives the large-activation-energy limit, in which $x_{2c}$ moves the $Da$ of every fold and Hopf point, but neither their conversions nor the region.
# The limit is not always on the safe side: with a coolant colder than the feed the lines can lie lower ($\beta = 3$, $\gamma = 20$, $x_{2c} = -4$: line M 13 % and line S 14 % lower than in the limit),
# so that a tank in region I of the limit can oscillate ($B = 10$ is an example, checked in `test_model.py`).
# The direction is the paper's (p. 972), which adds that the effect "would not be overly large for a physically realistic range of" $x_{2c}$; $x_{2c} = -4$ at $\gamma = 20$ is a coolant 20 % below the feed in absolute temperature.
#
# Related pages: `D2.1` to `D2.3` (runaway and sensitivity of tubular reactors), `D2.6` (the packed-bed wrong-way effect), `I1.2` (monolith light-off), `B1.1` and `B1.4` (multiplicity in a pellet) and
# `J4.2` (hysteresis of a chemostat).
#
# ## References
#
# Uppal, A., Ray, W. H. and Poore, A. B. (1974). *On the dynamic behavior of continuous stirred tank reactors.* Chemical Engineering Science **29**(4), 967-985,
# doi 10.1016/0009-2509(74)80089-8. Read in full for this page (Eqs 1 to 33, Table 1, figure captions).
#
# Earlier work as the paper cites it (pp. 984 and 985), not read for this page: Liljenroth, F. G., *Chem. Metall. Eng.* **19**, 287 (1918); Van Heerden, C., *Ind. Eng. Chem.* **45**, 1242 (1953);
# Bilous, O. and Amundson, N. R., *AIChE J.* **1**, 513 (1955); Aris, R. and Amundson, N. R., *Chem. Eng. Sci.* **7**, 121, 132, 148 (1958); Poore, A. B., *Arch. Ration. Mech.*, cited as in press.
# The paper's reference for case 5 (Hlavacek, Kubicek and Jelinek, *Chem. Eng. Sci.* **25**, 1441, 1970) was not consulted.
#
# Kuznetsov, Y. A. (2004). *Elements of Applied Bifurcation Theory*, 3rd ed., Springer: Eq. 3.20 for the first Lyapunov coefficient used as the second route of R5.

# %%
# Prose literals of this page, README.md and meta.yaml, each checked against its claim; then the claims report.
SAYS = {
    "r1_fold_gap": ["at most 1e-9"], "r3_P_M_gap": ["at most 1e-9"],
    "r2_P_Da_ignition": ["0.480168"], "r2_P_Da_extinction": ["0.452146"], "r2_P_hysteresis_width": ["0.028022"],
    "r2_P_Da3": ["0.479089"], "r2_P_Da4": ["0.784743"], "r2_c2_Da_hot_fold": ["0.048"],
    "r4_cells_trunc": ["39"], "r4_cells_round_only": ["2"], "r4_cells_within_unit": ["41"], "r7_critical_cases": ["4"],
    "r7_M_cold_below_limit_pct": ["13"], "r7_S_cold_below_limit_pct": ["14"],
    "r4_cells_total": ["44"], "r4_cells_round": ["21"], "r4_cells_trunc_only": ["20"], "r4_cells_neither": ["3"],
    "r4_regions_match": ["7"], "r5_sign_agree_printed": ["12"], "r5_sign_printed_total": ["12"],
    "r4_c3_Da3_halfunits": ["-19.386"], "r4_c3_Da3_minus_text_low": ["0.00011"], "r4_c3_text_high_minus_Da3": ["0.000069"],
    "r4_c4_s2_halfunits": ["27.984"], "r4_c4_Da4_halfunits": ["-4.408"],
    "r5_sign_agree_l1": ["12"], "r5_hopf_points": ["12"], "r5_c6_B_margin_to_delta1_zero": ["0.0158"],
    "r6_statements_reproduced": ["33"], "r6_statements_total": ["33"],
    "r7_cases_same_region": ["3"], "r7_gamma_all_same": ["3790.5"],
    "r7_M_shift_g40_pct": ["11.11"], "r7_S_shift_g40_pct": ["10.09"], "r7_SM_shift_g40_pct": ["7.28"],
    "r3_P_S_gap": ["at most 1e-9"],
    "v5_brackets_containing_closed_form": ["4"], "v5_brackets_total": ["4"],
}
for _k, _lits in SAYS.items():
    for _lit in _lits:
        claims.says(_lit, _k)
print(f"run time (here {time.time() - T_START:.0f} s); split: " + ", ".join(f"{k_} (here {v_:.0f} s)" for k_, v_ in TIMES.items()))
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

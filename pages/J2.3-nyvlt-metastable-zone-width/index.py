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
# title: "Nyvlt (1968): nucleation order from the metastable zone width"
# description: "Nyvlt (1968) reads the nucleation order m off the slope of the log cooling rate against the log maximum undercooling at three cooling rates. In a batch cooling model solved with pymrm that slope depends on what is detected (a number of nuclei or the supersaturation peak) and on crystal growth; the page also computes how often three rates tell m from m + 1 when the error of the undercooling is known."
# categories: [sec:J, struct:S1, tier:T0, data:tier6, phase:liquid-solid]
# date: 2026-12-07
# ---
#
# # Nyvlt (1968): nucleation order from the metastable zone width
#
# **Catalog ID:** `J2.3` · **Structures:** `S1` (batch initial-value problem in time, closed moments) · **Tier:** T0
#
# **Nyvlt (1968) cools a solution at three rates, measures the undercooling at which the first crystals appear, and takes the slope of log cooling rate against log undercooling as the nucleation order m.
# In this page's batch cooling model, where the true order is 4 <!-- claim: chosen_m --> and the growth rate is proportional to the supersaturation, that slope depends on what is taken as the appearance of crystals and on how fast they grow.
# For a fixed number of nuclei without growth it is 5.000 <!-- claim: r2_m_app_nref1e-6 --> at the smallest number tried and 7.896 <!-- claim: r2_m_app_nref1 --> at the largest.
# For the moment at which the supersaturation peaks it is 3.598 <!-- claim: r3_m_app_gref1e-6 --> at the slowest growth on the page's grid and falls to 2.5 <!-- claim: r3_growth_limit_exponent --> as growth becomes dominant.
# With one measurement per rate and an error known to be 2 % <!-- claim: chosen_sigma -->, the 95 % interval of such a fit leaves out m + 1 in 95 % of the experiments only for m up to 4.29 <!-- claim: r4_m95 -->.**
#
# Nyvlt obtains the line, Eq. (16), by combining Eqs. (12) to (15) (p. 380). This page notes the condition that this needs ($\mathrm{d}c/\mathrm{d}t$ of Eq. 14 equal to $\mathrm{d}c_s/\mathrm{d}t$ of Eq. 15) and checks the algebra.
# It then asks what the three-rate slope measures in a model that does not assume Eqs. (11) and (15) but removes the mass the nuclei take out of solution. The two detection rules are the page's own
# (a nucleus count and the supersaturation peak); the paper records the first appearance of crystals without a quantitative threshold. No data are used and no salt is judged.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.11"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J2.3-nyvlt-metastable-zone-width"  # equals the page directory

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
# Imports. pymrm contributes newton (one Crank-Nicolson step of the five-unknown model), find_roots (the detection events on the Hermite
# interpolant, the bound Pi_m, the limit m*) and observed_orders (the step ladders). The second routes in closed_form.py use numpy and scipy only.
import re
import time

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm import NewtonBreakdown
from pymrm.checks import find_roots, observed_orders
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
# **Source.** J. Nyvlt, *Kinetics of nucleation in solutions*, J. Crystal Growth **3-4**, 377-383 (1968), doi 10.1016/0022-0248(68)90179-6, read in full from the page images
# (7 pages, journal page = PDF page + 376). **What it prints:** the nucleation law (Eqs. 1-10, pp. 377-378), the zone-limit balance (Eq. 11, p. 379), its logarithm (Eq. 12), the
# supersaturation rate of a cooled solution (Eqs. 13-14, p. 380), the limit supersaturation (Eq. 15), the result (Eq. 16, p. 380), the undercooling ratio (p. 382), and Figures 1-10 (Fig. 1 is a schematic of the nucleation rate against the supersaturation). **What it does not print:** a table, a worked
# example, fitted $k$ or $m$ values for individual substances in numbers (Figure 6 plots $m$ against the molecular weight of the substance and Figure 7 plots $k^{1/m}$ for named halides and sulphates), numerical values of the three cooling rates, a quantitative threshold for "the first crystals", the least-squares details, or an error of $\Delta t_{max}$ in numbers (Figures 2-5 plot several measurements per rate). Figures 2-10
# are cited on this page; no data point is read from them and nothing is digitised. **Not consulted:** Mullin, *Crystallization*, and Mersmann, *Crystallization Technology Handbook*; the page claims nothing from them.
#
# **The claim under test.** The paper measures "the first crystals appeared" on cooling and the temperature at which they dissolved on slow reheating, "determined for three different cooling rates b" (p. 379).
# It offers the linearity of the plots as support ("These plots are always linear", p. 379) and concludes that "their slopes equal to the order of nucleation m" (p. 380).
# The paper adds a caution about the meaning of $m$, not about the slope: "a concrete physical meaning should not be ascribed to these nucleation parameters" (p. 379), repeated for $m$ in the printed discussion (p. 383), and it calls $k$ and $m$ "adjustable parameters" (p. 379). The premises are Eq. (11),
# valid "within a limited period during which it is possible to neglect the growth of just formed crystals" (p. 379), and Eq. (15), which sets the supersaturation at the limit equal to the solubility
# slope times the measured undercooling. **The question:** the paper gives a rate balance at the zone limit, without tracking the solution's depletion up to that event. If the nuclei are counted at the size $r_z$ of Eq. (9) and take their
# mass out of solution, can (11) and (15) both hold at the event, and what does the three-rate slope then measure? This page is the page's own model of that question (CHOSEN, labelled below), not the paper's.

# %% [markdown]
# ## The published model
#
# Nyvlt's chain, with the equation numbers and pages of the paper ($t$ is temperature, $\tau$ is time):
#
# | Eq. | page | statement |
# |---|---|---|
# | (8) | 378 | $\mathrm{d}N_z/\mathrm{d}\tau = k_0 P^m$, nuclei formed per unit volume and time, $P = c - c_s$ (Eq. 4) |
# | (9)-(10) | 378 | $m_z = N_z\alpha\rho r_z^3$ for crystals of a size $r_z$ "markedly larger than the critical size"; $\mathrm{d}m_z/\mathrm{d}\tau = k_0\alpha\rho r_z^3 P^m = kP^m$ |
# | (11) | 379 | $\mathrm{d}m_z/\mathrm{d}\tau = A = kP^m$ at $P = P_{max}$ |
# | (12) | 379 | $\log A = \log k + m\log P$ |
# | (13)-(14) | 380 | $A = k_1 b$, $k_1 = \varepsilon\,\mathrm{d}c/\mathrm{d}t$, $\varepsilon = (1 - c/\mu\rho_l)^{-1}$, $b = -\mathrm{d}t/\mathrm{d}\tau$ |
# | (15) | 380 | $P_{max} = (\mathrm{d}c_s/\mathrm{d}t)\,\Delta t_{max}$ |
# | (16) | 380 | $\log b = (m-1)\log\frac{\mathrm{d}c}{\mathrm{d}t} - \log\varepsilon + \log k + m\log\Delta t_{max}$ |
#
# Eq. (16) is the logarithm of the chain $P = c'\,\Delta t$, $A = kP^m$, $b = A/(\varepsilon c')$ with $c' = \mathrm{d}c_s/\mathrm{d}t$; it needs $\mathrm{d}c/\mathrm{d}t$ of (14) and $\mathrm{d}c_s/\mathrm{d}t$ of (15) to be one
# number (the paper writes both; the page takes both as $c'$). It reads the same chain as: $\Delta t_{max} = \big(\varepsilon b/(k c'^{\,m-1})\big)^{1/m}$, so the slope of $\log b$ on $\log\Delta t_{max}$ is $m$ by construction.
# The fit direction, the weights and the error model are not stated (the page fixes them in R4). Units: $c$, $c_s$, $P$ in kg m$^{-3}$ (the same units as $\rho_l$ in the dimensionless hydrate factor $\varepsilon$ of Eq. 14; the paper leaves the units of $c$ unstated),
# $k$ in kg$^{1-m}$ m$^{3m-3}$ h$^{-1}$, the number rate constant $k_N$ of (8) (the paper's $k_0$ of (8); the paper uses $k_0$ for three constants) in m$^{-3}$ h$^{-1}$ (kg m$^{-3}$)$^{-m}$.
#
# **Misprints and unnumbered items, checked on the page images** (as printed, corrected, evidence):
#
# | where | as printed | corrected or noted | evidence |
# |---|---|---|---|
# | p. 378 | the formula after "may be transformed as follows" has no number | it is the equation the text calls "eq. (5)" below Eq. (6) | numbers (3), (4), (6), (7) are printed; "and, therefore, eq. (5) becomes" |
# | p. 379 | "more that 25 different substances" | "more than 25" | p. 380 prints "more than 25 substances" |
# | p. 382 | $\Delta t_0/\Delta t_f = (k/k_0)^{1/m}$ | $(k_f/k_0)^{1/m}$ | the captions of Figures 9 and 10 (p. 382) plot $(k_f/k_0)^{1/m}$; Eq. (16) at equal $b$, $m$, $\mathrm{d}c/\mathrm{d}t$ and $\varepsilon$ gives $(k_f/k_0)^{1/m}$ |
#
# **The page's model (CHOSEN, labelled).** The paper uses crystals of size $r_z$ in Eq. (9) and gives an instantaneous balance at the zone limit, without tracking subsequent solute depletion. The page takes linear cooling from saturation,
# nuclei born at $r_z$ at the rate $B = k_N P^m$, optional growth $G = k_g P^g$ independent of size, and the deposited crystal mass taken out of the solution balance, $\mathrm{d}P/\mathrm{d}\tau = c'b - \dot M/\varepsilon$
# (the factor $\varepsilon$ of (14) converts deposited mass to supersaturation, as it does for cooling in $k_1$; the page's reading of (13)-(14)). With growth off the mass rate is exactly $kP^m$ of (10) and $\mathrm{d}P/\mathrm{d}\tau = 0$ is exactly (11):
# the model contains Nyvlt's balance and adds depletion and growth. With size-independent growth the population balance closes in its moments, so no size grid is needed (page J2.1 treats the
# size-resolved balance; this page keeps the moment form). Scaled with $P_N = (\varepsilon c' b/k)^{1/m}$ (Nyvlt's $P_{max}$), $\tau_N = P_N/(c' b)$, $u = P/P_N$ and $s = \tau/\tau_N = \Delta t/\Delta t_N$:
#
# $$\frac{\mathrm{d}u}{\mathrm{d}s} = 1 - u^m - 3\gamma u^g y_2,\quad \frac{\mathrm{d}y_0}{\mathrm{d}s} = u^m,\quad \frac{\mathrm{d}y_1}{\mathrm{d}s} = \gamma u^g y_0 + u^m,\quad
# \frac{\mathrm{d}y_2}{\mathrm{d}s} = 2\gamma u^g y_1 + u^m,\quad \frac{\mathrm{d}y_3}{\mathrm{d}s} = 3\gamma u^g y_2 + u^m,\quad Y(0) = 0.$$
#
# $y_j$ are the scaled moments of the crystal size distribution ($y_0$ the number, $y_3$ the mass), and $u + y_3 = s$ holds exactly (the solute balance). The two groups are
# $\gamma = k_g P_N^g\tau_N/r_z$ (growth in one $\tau_N$ over the birth size) and $n = N_{det}\rho\alpha r_z^3/(\varepsilon P_N)$ (the mass of the detected nuclei over $\varepsilon P_N$). At fixed physical constants
# $\gamma(b) = \gamma_{ref}(b/b_{ref})^{(g+1)/m - 1}$, $n(b) = n_{ref}(b/b_{ref})^{-1/m}$ and $\Delta t_N \propto b^{1/m}$. The measured quantity is $\delta = s$ at the event, i.e. $\Delta t = \delta\,\Delta t_N$.
#
# **Two diagnostics at any event.** $R_{11} = kP^m/A = u^m$ (Nyvlt's (11) holds iff $R_{11} = 1$) and $R_{15} = P/(c'\Delta t) = u/s$ ((15) holds iff $R_{15} = 1$). At the supersaturation peak $R_{11}$ is the share of the deposition that is nucleation, $f_N = u_P^m$.
#
# **Detection rules (CHOSEN; the paper observes the first appearance of crystals without specifying a quantitative threshold).** NYVLT: $kP^m = A$ at $P = c'\Delta t$, which is $s = 1$. COUNT: the first time $y_0 = n$ (a nucleus count). PEAK: the first time $\mathrm{d}u/\mathrm{d}s = 0$
# (the supersaturation maximum, "a rapid drop in the supersaturation", p. 379). **Apparent order $m_{app}$ (CHOSEN, fixed before the run):** the least-squares slope $\hat s$ of $\ln\Delta t$ on $\ln b$ over the three rates with equal weights, $m_{app} = 1/\hat s$.

# %% [markdown]
# ## Parameters and assumptions
#
# Every value below is the page's design (CHOSEN): the numbers are inputs chosen for this page. The paper gives the number of cooling rates in the text, and Figs. 2-5 show rates graphically. The three rates were set by eye near the marker rows on the b axes of Figures 2 to 5; no value is digitised, and a narrower span changes verdict (e) (break table). The notebook copies the reference parameters from `closed_form.CONST`.

# %%
C0 = dict(cf.CONST)
BS, BREF, Mo, Go = C0["b_rates"], C0["b_ref"], C0["m"], C0["g"]
I_REF = list(BS).index(BREF)
fmt = cf.fmt
rows_ = [
    ("m", f"{Mo:g}", "-", "nucleation order of Eq. (8). The grids use one order, and R2 also evaluates the analytic bound at other orders"),
    ("g", f"{Go:g}", "-", "growth order of $G = k_g P^g$; one order chosen"),
    ("b", ", ".join(f"{b:g}" for b in BS), "K h$^{-1}$", f"the three cooling rates (CHOSEN), spanning a factor of {BS[-1] / BS[0]:g}; the paper's text gives the number of rates, not their values"),
    ("$b_{ref}$", f"{BREF:g}", "K h$^{-1}$", "reference rate at which $\\gamma_{ref}$ and $n_{ref}$ are stated"),
    ("$c'$", f"{C0['c_prime']:g}", "kg m$^{-3}$ K$^{-1}$", "solubility slope (R1 only; the dimensionless model does not need it); an R1 test value, the identity holds for any"),
    ("$\\varepsilon$", f"{C0['eps']:g}", "-", "hydrate factor of (14) (R1 only); an R1 test value, the identity holds for any"),
    ("$k$", f"{C0['k']:g}", "kg$^{-3}$ m$^{9}$ h$^{-1}$", "mass rate constant of (10) at $m = 4$ (R1 only); an R1 test value, the identity holds for any"),
    ("$\\kappa_0$", f"{C0['kappa0']:g}", "-", "solubility curvature $c''\\Delta t_N(b_{ref})/c'$ in the R1 test of 'dc_s/dt constant'; a mild curvature, so that the test asks whether a curvature of that size matters for the slope (the bound `r1_curv_shift`; a larger value is its break row)"),
    ("$\\sigma$", f"{C0['sigma_rel']:g}", "-", "known standard deviation of the log error of one $\\Delta t_{max}$ (R4), approximately its relative standard deviation, for one measurement per rate; the paper gives no measurement error in numbers (Figures 2-5 plot several measurements per rate), so this value is the page's choice; R4 prints the boundary for verdict (e)"),
    ("$h_0$ (peak march)", f"{M.h0_peak(1.0):g} min(1, $\\gamma^{{{-3 / (Mo + 3 * Go + 3):g}}}$)", "-", "level-0 step of the peak march; production uses $h_0/2^k$ with $k = 4, 5$. At large $\\gamma$ the step shrinks with the growth-limit scale $\\gamma^{-3/(m+3g+3)}$ of R3, keeping the step count approximately constant in that regime; V2 checks second order on selected ladders"),
    ("seed, draws", f"{C0['seed']}, {C0['n_draw']:g}", "-", "Monte Carlo of R4; across the 12 seeds tested there, each result's spread is less than one third of the tolerance (asserted in R4, which prints the spreads)"),
]
display(Markdown("| quantity | value | unit | role |\n|---|---|---|---|\n" + "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows_)))
say("The count and peak groups are scanned on $n_{ref}$ = <<nr>> and $\\gamma_{ref}$ = <<gr>> (CHOSEN grids). **Assumptions:** linear cooling from saturation; $\\mathrm{d}c_s/\\mathrm{d}t$ constant except in the R1 curvature test; "
    "nuclei born at one size $r_z$; size-independent growth; no agglomeration or breakage; well mixed; the supersaturation is the only driving force.",
    nr=", ".join(f"{x:g}" for x in cf.N_REF), gr=", ".join(f"{x:g}" for x in cf.GAM_REF))

# %% [markdown]
# ## The data
#
# **No data are used.** The paper prints no table and no number that enters a claim; its Figures 2-10 are cited, no data point is read from them, and nothing is digitised. The one dataset of the page is `data/check_values.csv` (with its
# `check_values.meta.yaml` sidecar): the check values (their count is printed below), computed from the page's equations by a script of the build plan (numpy and scipy, no pymrm, no page code), against which `closed_form.py` and the model are asserted.
# They compare nothing with a printed number.

# %%
meta_cv = load_meta("check_values.csv", page=PAGE)
print(cite_data(meta_cv))

# %% [markdown]
# ## PyMRM implementation
#
# `model.py` marches the five-unknown model with Crank-Nicolson, one `pymrm.newton` solve per step with the analytic Jacobian (the moments span 1e-10 to 1e2, so the step test is relative to a per-field `scale`: pitfall P7),
# every `success` checked (a failed solve raises; the break table catches and reports it). A detection event is the root of the cubic Hermite interpolant of the event function on the step that brackets it
# (`pymrm.checks.find_roots`, exactly one root or an error): for the count, $y_0 - n$ with the slopes of the model; for the peak, $\mathrm{d}u/\mathrm{d}s$ with the slopes along the solution. Production values are the Richardson combination of
# the two finest levels of the ladder $h_k = h_0/2^k$ ($k = 4, 5$) at the order 2 that the ladder confirms (V2). `closed_form.py` is the second route (no import of `model.py`): Nyvlt's closed form, the quadrature of the count rule,
# the bound $\Pi_m$ and the limit $m^*$ by `find_roots`, scipy's Radau with the event refined by switching the independent variable, a plain numpy Crank-Nicolson march, and a Monte Carlo.
# **The contract:** every check value is reproduced by `closed_form.check_rows` before the first claim is registered. V2 and the claim `cn_vs_check_gap` compare the model with the corresponding ladder and production check rows.

# %%
t0 = time.time()
CHECK_ROWS = cf.check_rows(C0)
CHECK_DEV = assert_check_values(CHECK_ROWS, page=PAGE)
T_CHECK = time.time() - t0
CHECK = dict(CHECK_ROWS)
REF = dict(delta={n: cf.count_delta(n, Mo, route="elementary")[0] for n in cf.N_COUNT})
REF["pi4"], REF["ustar"], REF["nstar"] = cf.bound_pi(4.0)
print(f"{len(CHECK_ROWS)} check rows reproduced by the second routes, largest relative deviation {max(abs(v) for v in CHECK_DEV.values()):.1e} (here {T_CHECK:.0f} s)")

# %%
CASES = [("count_n1e-2", "count", 0.0, 0.02, 1e-2, "R2_delta_n1e-2", "V_cn_count_n1e-2_h0.02"),
         ("peak_g1", "peak", 1.0, 0.04, None, "R3_delta_p_gref1", "V_cn_peak_g1_h0.04"),
         ("peak_g1e4", "peak", 1e4, 0.004, None, "R3_delta_p_gref1e4", None)]


def gam_at(gref, b):
    """Growth group at cooling rate ``b`` from its value at the reference rate (E11)."""
    return gref * (b / BREF) ** ((Go + 1.0) / Mo - 1.0)


def n_at(nref, b):
    """Detected-count group at cooling rate ``b`` from its value at the reference rate (E11)."""
    return nref * (b / BREF) ** (-1.0 / Mo)


def gap_to(check, pairs):
    """Largest relative gap of model values to check rows; ``pairs`` is a list of (value, check row name)."""
    return max(abs(v / check[r] - 1.0) for v, r in pairs)


def part_r1(eps_in_13=True, kappa0=None):
    dts, slope, icpt = cf.r1_closure(C0, eps_in_13)
    out = {f"r1_DtN_b{b:g}": d for b, d in zip(BS, dts)}
    out["r1_slope_gap"] = abs(slope - Mo)
    out["r1_intercept"] = icpt
    out["r1_intercept_gap"] = abs(icpt - cf.eq16_intercept(C0))
    out["r1_identity_gap"] = cf.eq16_identity_gap()
    _, local, mapp = cf.r1_curved(C0, kappa0)
    out["r1_curv_m_app"] = mapp
    out["r1_curv_shift"] = abs(mapp - Mo)
    out["_r1_curv_local"] = local
    return out


def part_bound(nm=1.0):
    out = {}
    for mm in (2.0, 4.0, 10.0):
        pi, us, ns = cf.bound_pi(mm, nm)
        out[f"r2_Pi_m{mm:g}"] = pi
        if mm == 4.0:
            out["r2_ustar_m4"], out["r2_nstar_m4"] = us, ns
    return out


def part_count(check, ref, ph=None, rule="count"):
    """Count rule at gam = 0: the four named points, the n_ref grid at the three rates, and the event at n*."""
    out, events, pairs = {}, [], []
    umax, nge1, minr, gap_q = 0.0, 0, [], 0.0
    def run(n):
        nonlocal umax, nge1
        r = M.event_richardson(0.0, "count", M.h0_count(), n, ph)
        umax, nge1 = max(umax, r["umax"]), nge1 + r["n_u_ge_1"]
        events.append((r["u"] / r["s"], r["u"] ** Mo))
        minr.append(min(r["u"] / r["s"], r["u"] ** Mo))
        return r
    for n in cf.N_COUNT:
        r = run(n)
        out[f"r2_delta_n{fmt(n)}"] = r["s"]
        gap_q = max(gap_q, abs(r["s"] / ref["delta"][n] - 1.0))
        pairs.append((r["s"], f"R2_delta_n{fmt(n)}"))
        if n in (1e-4, 1e-1):
            out[f"r2_R11_n{fmt(n)}"], out[f"r2_R15_n{fmt(n)}"] = r["u"] ** Mo, r["u"] / r["s"]
            pairs += [(r["u"] ** Mo, f"R2_R11_n{fmt(n)}"), (r["u"] / r["s"], f"R2_R15_n{fmt(n)}")]
    out["r2_delta_gap"] = gap_q
    for nr in cf.N_REF:
        ds = [run(n_at(nr, b))["s"] for b in BS]
        if rule == "nyvlt":
            ds = [1.0] * len(BS)               # Nyvlt's rule: kP^m = A at P = c' Dt, s = 1 at every rate
        out[f"r2_m_app_nref{fmt(nr)}"] = cf.m_app(ds, C0)
        pairs.append((out[f"r2_m_app_nref{fmt(nr)}"], f"R2_m_app_nref{fmt(nr)}"))
    out["r2_count_m_app_gap"] = abs(out["r2_m_app_nref1e-4"] - (Mo + 1.0))
    out["_minR_count"] = max(minr)                      # the grid events only; the event at n* is the bound's own point
    r = run(ref["nstar"])
    out["r2_nstar_event_gap"] = max(abs(r["u"] ** Mo - ref["pi4"]), abs(r["u"] / r["s"] - ref["pi4"]))
    out["_umax_count"], out["_nge1_count"] = umax, nge1
    out["_events_count"] = events
    out["_cn_gap_count"] = gap_to(check, pairs)
    return out


def part_peak(check, growth_factor=1.0, observable="peak", ph=None):
    out, events, pairs, minr = {}, [], [], []
    umax, nge1, mapps = 0.0, 0, []
    for gr in cf.GAM_REF:
        dl, up = [], []
        for b in BS:
            gam = growth_factor * gam_at(gr, b)
            r = M.event_richardson(gam, "peak", M.h0_peak(gam), None, ph)
            dl.append(r["s"])
            up.append(r["u"])
            umax, nge1 = max(umax, r["umax"]), nge1 + r["n_u_ge_1"]
            events.append((r["u"] / r["s"], r["u"] ** Mo))
            minr.append(min(r["u"] / r["s"], r["u"] ** Mo))
        t = fmt(gr)
        out[f"r3_delta_p_gref{t}"], out[f"r3_uP_gref{t}"] = dl[I_REF], up[I_REF]
        out[f"r3_fN_gref{t}"], out[f"r3_R15_gref{t}"] = up[I_REF] ** Mo, up[I_REF] / dl[I_REF]
        out[f"r3_m_app_gref{t}"] = cf.m_app(dl if observable == "peak" else up, C0)
        mapps.append(out[f"r3_m_app_gref{t}"])
        pairs += [(dl[I_REF], f"R3_delta_p_gref{t}"), (up[I_REF], f"R3_uP_gref{t}"),
                  (up[I_REF] ** Mo, f"R3_fN_gref{t}"), (up[I_REF] / dl[I_REF], f"R3_R15_gref{t}"),
                  (cf.m_app(dl, C0), f"R3_m_app_gref{t}")]
        if gr == 1e-6:
            out["r3_m_app_obs15_gref1e-6"] = cf.m_app(up, C0)
            pairs.append((out["r3_m_app_obs15_gref1e-6"], "R3_m_app_obs15_gref1e-6"))
    below = np.asarray(mapps) < Mo - 0.3
    out["r3_peak_below_count"] = int(below.sum())
    out["_peak_below_margin"] = float(np.min(np.abs(np.asarray(mapps) - (Mo - 0.3))))
    out["r3_limit_gap"] = abs(out["r3_m_app_gref1e6"] - (Mo + 3.0 * Go + 3.0) / 4.0)
    out["r3_fN_dominance"] = out["r3_fN_gref1e-6"]
    out["_minR_peak"], out["_umax_peak"], out["_nge1_peak"] = max(minr), umax, nge1
    out["_events_peak"] = events
    out["_cn_gap_peak"] = gap_to(check, pairs)
    return out


def part_count_growth(gam_ref=1.0, nref=1e-1):
    """Count rule with growth on: ``m_app`` at one count threshold and one growth group (the grids of R2 have growth off)."""
    ds = [M.event_richardson(gam_at(gam_ref, b), "count", M.h0_count(), n_at(nref, b))["s"] for b in BS]
    return {"r3_m_app_count_growth": cf.m_app(ds, C0)}


ORDER2 = dict(m=6.0, g=2.0)     # a second pair of orders, to run the page's functions away from m = 4, g = 1


def part_orders(ph=ORDER2, gam_ref=1.0):
    """Peak ``m_app`` for a model of the orders ``ORDER2``; ``ph`` is what the marches are told (the break row leaves it out)."""
    C = dict(C0, **ORDER2)
    gams = [gam_ref * (b / BREF) ** ((C["g"] + 1.0) / C["m"] - 1.0) for b in BS]
    return {"v5_m_app_m6_g2": cf.m_app([M.event_richardson(g_, "peak", M.h0_peak(g_), ph=ph)["s"] for g_ in gams], C)}


ENTER_LG = (-9.0, -3.0)      # bracket of log10(gam_ref) for the crossing of the peak m_app and the interval's lower end
ENTER_DEG = 6                # Chebyshev degree of the interpolant of the peak m_app over the bracket
_ENTER_CACHE = {}


def peak_m_app(lg, ph=None):
    """Peak ``m_app`` at ``gam_ref = 10**lg`` by the page's route: CN march, Richardson on levels (4, 5), three rates."""
    gams = [gam_at(10.0 ** lg, b) for b in BS]
    return cf.m_app([M.event_richardson(g_, "peak", M.h0_peak(g_), None, ph)["s"] for g_ in gams], C0)


def part_enter(sigma_rel=None):
    """``gam_ref`` at which the peak ``m_app`` equals the lower end of the 95 % interval (one root by ``find_roots`` on log10).

    The peak ``m_app`` is marched at Chebyshev nodes of the bracket (cached: the nodes do not depend on ``sigma_rel``), the root of the
    interpolant minus the lower end is found, and the page's own route is then run at the root: its distance from the lower end is the error of the interpolant.
    """
    nodes = 0.5 * (ENTER_LG[0] + ENTER_LG[1]) + 0.5 * (ENTER_LG[1] - ENTER_LG[0]) * np.polynomial.chebyshev.chebpts1(ENTER_DEG + 1)
    for x_ in nodes:
        if x_ not in _ENTER_CACHE:
            _ENTER_CACHE[x_] = peak_m_app(x_)
    poly = np.polynomial.Chebyshev.fit(nodes, [_ENTER_CACHE[x_] for x_ in nodes], ENTER_DEG, domain=ENTER_LG)
    lo = cf.three_rate_stats(C0, sigma_rel)["lo"]
    out = find_roots(lambda lg: float(poly(lg)) - lo, *ENTER_LG, n_scan=64, xtol=1e-10)
    if len(out["roots"]) != 1:
        raise ValueError(f"crossing of the peak m_app and the interval's lower end: {out['message']}")
    lg = out["roots"][0]
    gap = abs(peak_m_app(lg) - lo)
    if gap > ENTER_TOL:
        raise ValueError(f"the interpolant misses the page's route at the root by {gap:.1e} in m_app")
    return {"r3_gref_enter_ci": 10.0 ** lg, "_enter_gap": gap, "_enter_lg": lg}


ENTER_TOL = 2e-5             # m_app, the route's own error at these growth groups (set after the measurement printed in R3)


def part_v1(check, deplete=False, theta=0.5):
    """Count event without consumption against the closed form: the planned levels (4, 5) and, labelled as chosen after the miss, (7, 8)."""
    out = {}
    for tag, ks in (("", (4, 5)), ("_k78", (7, 8))):
        gaps = []
        for n in (1e-4, 1e-2):
            r = M.event_richardson(0.0, "count", M.h0_count(), n, dict(deplete=deplete), theta, ks)
            gaps.append(abs(r["s"] / cf.count_nodepl(n, Mo) - 1.0))
        out["v1_nodepl_gap" + tag] = max(gaps)
        if not tag:
            ds = [M.event_richardson(0.0, "count", M.h0_count(), n_at(1e-4, b), dict(deplete=deplete), theta, ks)["s"] for b in BS]
            out["r2_m_app_nodepl"] = cf.m_app(ds, C0)
    return out


def part_v2(check, theta=0.5, local_richardson=False, inconsistent_y3=False, nm=1.0, dep_moment=2):
    out, tab = {}, {}
    ph = dict(inconsistent_y3=inconsistent_y3, nm=nm, dep_moment=dep_moment)
    for name, rule, gam, h0, level, ref_row, v_row in CASES:
        ms = [M.march_event(gam, rule, h0 / 2 ** k, level, ph, theta) for k in range(6)]
        s = [r["s"] for r in ms]
        if local_richardson:
            vals, ns = [M.richardson(s[i - 1], s[i]) for i in range(1, 6)], (2, 4, 8, 16, 32)
        else:
            vals, ns = s, (1, 2, 4, 8, 16, 32)
        orders = observed_orders(lambda n: vals[ns.index(n)], ns, ratio=2)["orders"]
        rich = M.richardson(s[4], s[5])
        est = abs(s[5] - rich)
        out[f"v2_order_min_{name}"], out[f"v2_order_max_{name}"] = min(orders), max(orders)
        out[f"v2_gap_{name}"] = abs(rich / check[ref_row] - 1.0)
        out[f"v2_gap_over_est_{name}"] = abs(rich - check[ref_row]) / est
        comp = max(r["companion"] for r in ms)
        out[f"v2_companion_{name}"] = comp
        out[f"v2_companion_over_finest_{name}"] = comp / abs(s[5] - s[4])
        if v_row:
            out[f"v2_level0_gap_{name}"] = abs(s[0] / check[v_row] - 1.0)
        tab[name] = dict(h=[h0 / 2 ** k for k in range(6)], s=s, orders=orders)
    out["_ladders"] = tab
    return out


def part_v3(check, bs=1.0, dep_moment=2):
    th = check["R3_reduced_theta_p"]
    gaps = {}
    for gam in (1e4, 1e6, 1e8):
        r = M.event_richardson(gam, "peak", M.h0_peak(gam), None, dict(bs=bs, dep_moment=dep_moment))
        gaps[gam] = r["s"] / (cf.lam_scale(gam) * th) - 1.0
    out = {"v3_gap_1e4": gaps[1e4], "v3_gap_1e6": gaps[1e6]}
    out["v3_rate_1e4_1e6"] = float(np.log(gaps[1e4] / gaps[1e6]) / np.log(100.0))
    out["v3_rate_1e6_1e8"] = float(np.log(gaps[1e6] / gaps[1e8]) / np.log(100.0))
    return out


SIGMA_WHATIF = 0.05          # a larger error of one Dt_max, for the what-if value of m*


def part_r4(mapps, sigma_rel=None, rates=None, mc_sigma_factor=1.0, mc_z=None):
    C = dict(C0, b_rates=rates or BS, mc_sigma_factor=mc_sigma_factor, mc_z=mc_z)
    st = cf.three_rate_stats(C, sigma_rel)
    sd, fr = cf.monte_carlo(C, sigma_rel=sigma_rel)
    dist = [max(st["lo"] - m_, m_ - st["hi"]) for m_ in mapps]

    def margin(sg):
        s_ = cf.three_rate_stats(C, sg)
        return min(max(s_["lo"] - m_, m_ - s_["hi"]) for m_ in mapps)

    smax = find_roots(margin, 1e-3, 3e-2, n_scan=64, xtol=1e-12)
    if len(smax["roots"]) != 1:
        raise ValueError(f"sigma at which verdict (e) fails: {smax['message']}")
    return {"r4_sigma_max_pct": 100.0 * smax["roots"][0], "r4_Sxx": st["sxx"], "r4_sigma_s": st["sigma_s"], "r4_mstar": st["mstar"],
            "r4_m95": st["m95"], "r4_mstar_sigma5": cf.three_rate_stats(C, SIGMA_WHATIF)["mstar"],
            "r4_ci_lo": st["lo"], "r4_ci_hi": st["hi"], "r4_mc_sigma_gap": abs(sd / st["sigma_s"] - 1.0),
            "r4_mc_exclusion_gap": abs(fr - 0.5),
            "r4_outside_ci_count": int(sum(d_ > 0 for d_ in dist)), "r4_ci_margin": min(dist),
            "_mstar_closed_gap": abs(st["mstar"] / st["mstar_closed"] - 1.0)}


# %% [markdown]
# ## Results
#
# ### R1. Closure of Eq. (16), the p. 382 ratio, and a solubility curvature
#
# Nyvlt combines (12) to (15) into (16) (p. 380); with $\mathrm{d}c/\mathrm{d}t = \mathrm{d}c_s/\mathrm{d}t$ that step is exact. The page checks the identity at random parameter sets and, at the test condition, the three rates give $\Delta t_N$, a log-log fit returns the slope and the intercept of (16).
# The premise "$\mathrm{d}c_s/\mathrm{d}t$ constant" is then broken by a solubility curvature, $c_s(T_{sat} - \Delta t) = c_{s0} - c'\Delta t + c''\Delta t^2/2$, for which (15) reads $P = c'\Delta t - c''\Delta t^2/2$ and $A = \varepsilon(c' - c''\Delta t)b$.

# %%
R1 = part_r1()
dts_ = [R1[f"r1_DtN_b{b:g}"] for b in BS]
print(f"{'b (K/h)':>8} {'Dt_N (K)':>10}")
for b, d in zip(BS, dts_):
    print(f"{b:8g} {d:10.6f}")
say("The fitted slope of $\\log b$ on $\\log\\Delta t_{max}$ is <<sl:.6f>> = $m$, the intercept <<ic:.6f>> against <<ic16:.6f>> read off the printed terms of (16), and, with the two concentration derivatives identified, the chain (11)-(15) reproduces (16) at random parameters to <<idg:.1e>> "
    "(round-off: the identity is algebra, named structural in the claims). The p. 382 ratio $\\Delta t_0/\\Delta t_f$ at $k_f/k_0 = 2$ is <<rt:.6f>> $= 2^{1/m}$ with $k_f$ in the numerator of the corrected base. "
    "**Curvature:** with $\\kappa_0 = c''\\Delta t_N(b_{ref})/c'$ = <<k0:g>>, the three-rate apparent order $m_{app}$ is <<mc:.4f>> (a shift of <<sh:.3f>> from $m$), smaller than the shifts in R2 and R3.",
    sl=Mo + R1["r1_slope_gap"], ic=R1["r1_intercept"], ic16=cf.eq16_intercept(C0), idg=R1["r1_identity_gap"], rt=CHECK["R1_ratio_p382_kf_over_k0_2"],
    k0=C0["kappa0"], mc=R1["r1_curv_m_app"], sh=R1["r1_curv_shift"])

# %% [markdown]
# ### R2. Nyvlt's own balance with depletion ($\gamma = 0$): the bound, the count rule
#
# With growth off the model is Nyvlt's balance plus depletion: $\mathrm{d}u/\mathrm{d}s = 1 - u^m$, so $u < 1$ at every time (the comparison principle) and $P_N$ is a strict upper bound of $P$, approached only as $s \to \infty$.
# For every $\gamma \ge 0$ the growth term is non-negative, so $\mathrm{d}u/\mathrm{d}s \le 1 - u^m$: $u < 1$ for every detection rule, and $s \ge s_0(u) = \int_0^u \mathrm{d}v/(1 - v^m)$, hence
# $$\min(R_{11}, R_{15}) \le \Pi_m = \max_u \min\big(u^m,\ u/s_0(u)\big),$$
# attained at $u^*$, the root of $u^{*\,m-1}s_0(u^*) = 1$, where $\Pi_m = u^{*\,m}$: Eqs. (11) and (15) cannot hold together in this model, less badly as $m$ grows. The bound is attained by the gam = 0 count event at $n^* = s_0(u^*) - u^*$, where $R_{11} = R_{15} = \Pi_m$.
# **Count rule:** for $\gamma = 0$ the event is $F(u_d) = n$ with $F(u) = \int_0^u v^m/(1 - v^m)\,\mathrm{d}v$ and $\delta = u_d + n$ (elementary at $m = 4$: $F = -u + (\mathrm{artanh}\,u + \arctan u)/2$). Without depletion
# $\delta = ((m+1)n)^{1/(m+1)}$, so $\Delta t \propto b^{1/(m+1)}$ once $n(b)$ is scaled as above: **slope $m + 1$ exactly**. The local slope with depletion is $m/(1 - n/(\delta u_d^m))$, from $m + 1$ at $n \to 0$ upward without bound.

# %%
t0 = time.time()
R2b = part_bound()
R2 = part_count(CHECK, REF)
T_R2 = time.time() - t0
print(f"{'m':>3} {'Pi_m':>10}")
for mm in (2, 4, 10):
    print(f"{mm:3d} {R2b[f'r2_Pi_m{mm}']:10.6f}")
print(f"m = 4: u* = {R2b['r2_ustar_m4']:.6f}, n* = {R2b['r2_nstar_m4']:.6f}; the CN count event at n* returns R11 and R15 within {R2['r2_nstar_event_gap']:.1e} of Pi_4")
print(f"\n{'n':>8} {'delta (CN)':>12} {'delta (quad)':>13} {'R11':>9} {'R15':>9} {'local slope':>12}")
for n in (1e-4, 1e-1):
    d_ = R2[f"r2_delta_n{fmt(n)}"]
    print(f"{n:8g} {d_:12.8f} {REF['delta'][n]:13.8f} {R2[f'r2_R11_n{fmt(n)}']:9.6f} {R2[f'r2_R15_n{fmt(n)}']:9.6f} {cf.count_local_slope(n, Mo):12.5f}")
for n in (1e-2, 1.0):
    d_ = R2[f"r2_delta_n{fmt(n)}"]
    print(f"{n:8g} {d_:12.8f} {REF['delta'][n]:13.8f} {'':>9} {'':>9} {cf.count_local_slope(n, Mo):12.5f}")
print(f"\nlargest relative gap of the four CN count events to the quadrature: {R2['r2_delta_gap']:.1e}; largest u over the count marches {R2['_umax_count']:.6f}, steps with u >= 1: {R2['_nge1_count']}")
print(f"\n{'n_ref':>8} {'m_app (count)':>14}")
for nr in cf.N_REF:
    print(f"{nr:8g} {R2[f'r2_m_app_nref{fmt(nr)}']:14.5f}")

# %% [markdown]
# ### R3. Growth and the supersaturation peak
#
# With growth on, the peak of $u$ is the PEAK event. In the growth-dominated limit ($r_z \to 0$, $\gamma \to \infty$) the scaling $u = \lambda x$, $s = \lambda\theta$ with $\lambda = (6\gamma^3)^{-1/(m+3g+3)}$ leaves a parameter-free system, so
# $\Delta t_P \propto b^{4/(m+3g+3)}$ and $m_{app} \to (m + 3g + 3)/4$ exactly; the leading correction (the birth size) scales as $\gamma^{-m/(m+3g+3)}$. At the other end ($\gamma \to 0$, negligible growth) the peak is where
# nucleation consumption balances the cooling, $f_N = R_{11} \to 1$ and $m_{app}$ tends to $m$ only logarithmically; at the smallest growth of the grid (11) is nearly satisfied and (15) has the much larger discrepancy (see the table below).

# %%
t0 = time.time()
R3 = part_peak(CHECK)
T_R3 = time.time() - t0
t0 = time.time()
R3e = part_enter()
T_ENTER = time.time() - t0
_lo0 = cf.three_rate_stats(C0)["lo"]
assert R3e["_enter_gap"] < ENTER_TOL
ENTER_RADAU = abs(cf.m_app([cf.ode_event(gam_at(R3e["r3_gref_enter_ci"], b), "peak")[0] for b in BS], C0) - _lo0)   # independent integrator at the root
print(f"{'gam_ref':>8} {'delta_P':>10} {'u_P':>10} {'f_N=R11':>11} {'R15':>9} {'m_app':>8}")
for gr in cf.GAM_REF:
    t = fmt(gr)
    print(f"{gr:8g} {R3[f'r3_delta_p_gref{t}']:10.6f} {R3[f'r3_uP_gref{t}']:10.7f} {R3[f'r3_fN_gref{t}']:11.4e} {R3[f'r3_R15_gref{t}']:9.5f} {R3[f'r3_m_app_gref{t}']:8.5f}")
say("**Below the grid.** The peak $m_{app}$ tends to $m$ logarithmically as growth tends to zero ($\\delta_P \\sim \\ln(1/\\gamma)/m$). "
    "Marching the page's own route (CN, Richardson on levels (4, 5)) at <<nn:d>> Chebyshev nodes of $\\log_{10}\\gamma_{ref} \\in$ [<<l0:g>>, <<l1:g>>] and finding one root of the interpolant minus the lower end <<lo:.4f>> of the three-rate interval (`find_roots`) "
    "locates an estimated crossing at $\\gamma_{ref}$ = <<ge:.4e>>. At that root the page's route is <<gp:.1e>> from the lower end in $m_{app}$ (limit <<tl:.0e>>), and scipy's Radau is <<gr:.1e>> from it.",
    nn=ENTER_DEG + 1, l0=ENTER_LG[0], l1=ENTER_LG[1], lo=_lo0, ge=R3e["r3_gref_enter_ci"], gp=R3e["_enter_gap"], tl=ENTER_TOL, gr=ENTER_RADAU)
say("With Nyvlt's (15) as the observable ($\\Delta t = P_{max}/c'$, i.e. $u_P$ in place of $\\delta$) at $\\gamma_{ref}$ = <<g1:g>> the same data give $m_{app}$ = <<m15:.5f>>. At that growth (11) is nearly satisfied at the peak "
    "($f_N$ = <<fn:.6f>>) and (15) has the much larger discrepancy. The growth limit is $m_{app} \\to (m + 3g + 3)/4$ = <<lim:g>>; at $\\gamma_{ref}$ = <<g6:g>> the page finds <<m6:.5f>>.",
    g1=1e-6, m15=R3["r3_m_app_obs15_gref1e-6"], fn=R3["r3_fN_gref1e-6"], lim=(Mo + 3 * Go + 3) / 4, g6=1e6, m6=R3["r3_m_app_gref1e6"])
R3c = part_count_growth()
_count_radau = cf.m_app([cf.ode_event(gam_at(1.0, b), "count", n_at(1e-1, b))[0] for b in BS], C0)
say("**Growth moves the count slope as well.** At the count threshold $n_{ref}$ = <<n:g>>, $m_{app}$ is <<c0:.3f>> without growth (R2) and <<c1:.3f>> at $\\gamma_{ref}$ = <<g:g>> (scipy's Radau differs by <<d:.0e>>).",
    n=1e-1, c0=R2["r2_m_app_nref1e-1"], c1=R3c["r3_m_app_count_growth"], g=1.0, d=abs(R3c["r3_m_app_count_growth"] - _count_radau))

# %% [markdown]
# **The $(R_{15}, R_{11})$ plane.** Each R2 count event and R3 peak grid event is a point; Nyvlt's premises are the point (1, 1). The curve is the $\gamma = 0$ boundary $(u/s_0(u), u^m)$ and the shaded corner is the region the bound excludes.

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
uu = np.linspace(0.02, 0.99995, 600)
s0u = 0.5 * (np.arctanh(uu) + np.arctan(uu))
ax = axs[0]
ax.plot(uu / s0u, uu ** Mo, "k-", lw=1, label="gam = 0 boundary $(u/s_0(u), u^m)$")
ev_c, ev_p = np.array(R2["_events_count"]), np.array(R3["_events_peak"])
ax.plot(ev_c[:, 0], ev_c[:, 1], "o", ms=4, color="C0", label="count events")
ax.plot(ev_p[:, 0], ev_p[:, 1], "s", ms=4, color="C3", label="peak events")
pi4 = R2b["r2_Pi_m4"]
ax.fill_between([pi4, 1.05], pi4, 1.05, color="0.85", label=f"excluded: both above $\\Pi_4$ = {pi4:.3f}")
ax.plot([1], [1], "k*", ms=11, label="Nyvlt: (11) and (15) both hold")
ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.05)
ax.set_xlabel("$R_{15} = P/(c'\\Delta t)$"); ax.set_ylabel("$R_{11} = kP^m/A$"); ax.legend(fontsize=7, loc="upper left")
ax = axs[1]
ax.semilogx(cf.GAM_REF, [R3[f"r3_m_app_gref{fmt(g)}"] for g in cf.GAM_REF], "s-", color="C3", label="peak rule, $m_{app}$")
ax.semilogx(cf.GAM_REF, [R3["r3_m_app_obs15_gref1e-6"] if g == 1e-6 else np.nan for g in cf.GAM_REF], "v", color="C1", label="peak read through (15)")
for yv, lab, st in ((Mo, "$m$", "-"), (Mo + 1, "$m + 1$ (count rule, no growth, small threshold)", "--"), ((Mo + 3 * Go + 3) / 4, "$(m+3g+3)/4$", ":")):
    ax.axhline(yv, color="k", ls=st, lw=1)
    ax.text(cf.GAM_REF[-1], yv + 0.03, lab, ha="right", fontsize=8)
ax.set_xlabel("$\\gamma_{ref}$"); ax.set_ylabel("$m_{app}$"); ax.legend(fontsize=8, loc="center left")
fig.tight_layout()

# %% [markdown]
# ### R4. What three rates can resolve
#
# The model of the measurement (CHOSEN): $\ln\Delta t_i = s\ln b_i + c + \sigma\xi_i$ with independent standard normal $\xi_i$ and known log-error standard deviation $\sigma$, approximately the relative standard deviation of one $\Delta t_{max}$. The slope has standard error
# $\sigma_s = \sigma/\sqrt{S_{xx}}$, $S_{xx} = \sum(\ln b_i - \overline{\ln b})^2$, at the expected slope $s = 1/m$ the 95 % interval for $m$ is $[1/(s + z\sigma_s),\ 1/(s - z\sigma_s)]$ when both slope endpoints are positive, and its upper limit lies below $m + 1$ iff
# $1/m - 1/(m+1) > z\sigma_s$, i.e. below $m^* = \big(\sqrt{1 + 4/(z\sigma_s)} - 1\big)/2$. At $m^*$ half of the experiments leave $m + 1$ out of their interval; a fraction $q$ does so at the order for which
# $1/m - 1/(m+1) = (z + z_q)\sigma_s$, $z_q$ being the one-sided normal quantile of $q$. A Monte Carlo at $m = m^*$ (seed and draws fixed in the parameters) checks both $\sigma_s$ and the exclusion fraction against the upper-side benchmark of 1/2.

# %%
mapps_base = [R2[f"r2_m_app_nref{fmt(n)}"] for n in cf.N_REF] + [R3[f"r3_m_app_gref{fmt(g)}"] for g in cf.GAM_REF]
R4 = part_r4(mapps_base)
spread_sd, spread_fr = cf.mc_seed_spread(C0)
assert 5e-3 >= 3 * spread_sd and 5e-3 >= 3 * spread_fr, (spread_sd, spread_fr)
labels_ = [f"count n_ref={n:g}" for n in cf.N_REF] + [f"peak gam_ref={g:g}" for g in cf.GAM_REF]
print(f"{'rule, grid point':<24} {'m_app':>8} {'distance outside the interval':>30}")
for lab, m_ in zip(labels_, mapps_base):
    print(f"{lab:<24} {m_:8.4f} {max(R4['r4_ci_lo'] - m_, m_ - R4['r4_ci_hi']):30.4f}")
say("$S_{xx}$ = <<sxx:.5f>>, $\\sigma_s$ = <<ss:.6f>>, the 95 % interval at $m$ = <<m:g>> is [<<lo:.4f>>, <<hi:.4f>>], and $m^*$ = <<ms:.4f>> (root by `find_roots`, closed form agrees to <<cg:.0e>>). "
    "At $m^*$ the interval leaves $m + 1$ out in half of the experiments; it does so in 95 % of them at $m$ = <<m95:.3f>>, and more often below that. "
    "**The error is the page's choice.** The paper gives no measurement error in numbers; Figures 2 to 5 plot several measurements per rate, whose scatter it does not quantify (Figure 3 pools 30 to 70 °C), and it speaks of \"the stochastic nature of nucleation\" (p. 382). "
    "The <<sg:g>> % is chosen for one measurement per rate; $r$ independent repeats per rate divide it by $\\sqrt{r}$. At <<s5:g>> % and one measurement per rate $m^*$ is <<ms5:.3f>>. "
    "At the assumed $\\sigma$ = <<sg:g>> %, verdict (e) puts all 12 values outside the interval. Its boundary is $\\sigma$ = <<smx:.2f>> % (the root, by `find_roots`, of the smallest signed distance to the interval). "
    "The Monte Carlo reproduces $\\sigma_s$ to <<mg:.1e>> and the exclusion fraction to <<fg:.1e>> (tolerance 5e-3; the seed spread over 12 seeds is <<s1:.1e>> and <<s2:.1e>>, three times the larger is below it).",
    sxx=R4["r4_Sxx"], ss=R4["r4_sigma_s"], m=Mo, lo=R4["r4_ci_lo"], hi=R4["r4_ci_hi"], ms=R4["r4_mstar"], cg=R4["_mstar_closed_gap"],
    mg=R4["r4_mc_sigma_gap"], fg=R4["r4_mc_exclusion_gap"], s1=spread_sd, s2=spread_fr, sg=100 * C0["sigma_rel"], smx=R4["r4_sigma_max_pct"],
    m95=R4["r4_m95"], s5=100 * SIGMA_WHATIF, ms5=R4["r4_mstar_sigma5"])
fig, ax = plt.subplots(figsize=(5.5, 4))
mgrid = np.linspace(1.0, 12.0, 100)
zs = R4["r4_sigma_s"] * cf.three_rate_stats(C0)["z"]
ax.fill_between(mgrid, 1 / (1 / mgrid + zs), 1 / (1 / mgrid - zs), color="C0", alpha=0.25, label="95 % interval of a three-rate fit at true $m$")
ax.plot(mgrid, mgrid + 1, "k--", label="$m + 1$")
ax.plot(R4["r4_mstar"], R4["r4_mstar"] + 1, "ro", label=f"$m^*$ = {R4['r4_mstar']:.3f}")
ax.set_xlabel("true $m$"); ax.set_ylabel("$m_{app}$"); ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Validation
#
# **V1 (analytic).** With the consumption of supersaturation switched off the analytic count event is $((m+1)n)^{1/(m+1)}$; the page compares it with the CN event (Richardson on the planned levels $k = 4, 5$, relative window 1e-10, missed: the measurement is printed in V1). With depletion it compares the $\gamma = 0$ count events with the quadrature (R2).
# **V2 (time step).** Ladders $h_k = h_0/2^k$, $k = 0, \dots, 5$ for the count at $n$ = 1e-2 ($h_0$ = 0.02), the peak at $\gamma$ = 1 ($h_0$ = 0.04) and the peak at $\gamma$ = 1e4 ($h_0$ = 0.004); orders from `observed_orders`, windows fixed before the run (theory 2); the level-0 count and $\gamma = 1$ peak values reproduce the check values of the plain numpy Crank-Nicolson march;
# the round-off companion is $\max|u + y_3 - s|/s$ over every step of every level. **V3 (growth limit).** $\delta_P/(\lambda\theta_p) - 1$ at $\gamma$ = 1e4, 1e6, 1e8 and its observed approach exponent against $m/(m + 3g + 3)$.
# **V4 (Monte Carlo)** is in R4. **V5 (other orders).** The peak $m_{app}$ at $m = 6$, $g = 2$, $\gamma_{ref} = 1$: the marches of `model.py` with these orders passed as `ph`, against scipy's Radau.

# %%
t0 = time.time()
V1 = part_v1(CHECK)
V2 = part_v2(CHECK)
V3 = part_v3(CHECK)
V5 = part_orders()
_v5_radau = cf.m_app(cf.peak_events(1.0, dict(C0, **ORDER2))[0], dict(C0, **ORDER2))
T_V = time.time() - t0
say("**V1.** Without depletion the CN count events at the planned levels $k = 4, 5$ lie <<g1:.1e>> (relative) from $((m+1)n)^{1/(m+1)}$ against the planned window of 1e-10: **<<rv>>**. "
    "As an additional row, chosen after that result and not part of the plan, the levels $k = 7, 8$ give <<g78:.1e>>. The apparent order without depletion is <<ma:.6f>> ($m + 1$ = <<m1:g>>). With depletion, the four count events lie within <<g2:.1e>> of the quadrature.",
    g1=V1["v1_nodepl_gap"], rv="met" if V1["v1_nodepl_gap"] <= 1e-10 else "missed", g78=V1["v1_nodepl_gap_k78"], ma=V1["r2_m_app_nodepl"], m1=Mo + 1, g2=R2["r2_delta_gap"])
print(f"{'ladder':<14} {'orders (min..max)':>20} {'gap to check':>13} {'gap/estimate':>13} {'level-0 gap':>12} {'companion':>10} {'companion/finest diff':>22}")
for name, *_ in CASES:
    o = V2["_ladders"][name]["orders"]
    print(f"{name:<14} {min(o):9.4f}..{max(o):<9.4f} {V2['v2_gap_' + name]:13.1e} {V2['v2_gap_over_est_' + name]:13.1e} "
          f"{V2.get('v2_level0_gap_' + name, float('nan')):12.1e} {V2['v2_companion_' + name]:10.1e} {V2['v2_companion_over_finest_' + name]:22.1e}")
say("**V3.** At $\\gamma$ = 1e4 and 1e6 the peak lies <<a:.3e>> and <<b:.3e>> (relative) from the growth limit $\\lambda\\theta_p$, and the approach exponent is <<r1:.5f>> between 1e4 and 1e6 and <<r2:.5f>> between 1e6 and 1e8 (theory $m/(m+3g+3)$ = <<th:.2f>>).",
    a=V3["v3_gap_1e4"], b=V3["v3_gap_1e6"], r1=V3["v3_rate_1e4_1e6"], r2=V3["v3_rate_1e6_1e8"], th=Mo / (Mo + 3 * Go + 3))
say("**V5.** At $m$ = <<m:g>>, $g$ = <<g:g>>, $\\gamma_{ref}$ = 1 the peak $m_{app}$ is <<v:.4f>>; scipy's Radau differs by <<d:.0e>>. The growth limit $(m + 3g + 3)/4$ is <<l:g>>.",
    m=ORDER2["m"], g=ORDER2["g"], v=V5["v5_m_app_m6_g2"], d=abs(V5["v5_m_app_m6_g2"] - _v5_radau), l=(ORDER2["m"] + 3 * ORDER2["g"] + 3) / 4)
fig, ax = plt.subplots(figsize=(5.5, 4))
for name, *_ in CASES:
    L = V2["_ladders"][name]
    ax.loglog(L["h"][:-1], np.abs(np.diff(L["s"])), "o-", label=name)
hh = np.array([0.04, 0.0012])
ax.loglog(hh, 3e-3 * (hh / 0.04) ** 2, "k:", label="slope 2")
ax.set_xlabel("step $h_k$"); ax.set_ylabel("$|\\delta_{k+1} - \\delta_k|$"); ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ### Verdicts, fixed before the run (a miss is recorded, never re-windowed)
#
# (a) count $m_{app}$ at $n_{ref}$ = 1e-4 within 0.01 of $m + 1$; (b) peak $m_{app} < m - 0.3$ at all 7 values of $\gamma_{ref}$, and $|m_{app}(\gamma_{ref} = 10^6) - (m + 3g + 3)/4| \le 0.005$; (c) $f_N(\gamma_{ref} = 10^{-6}) \ge 0.9999$;
# (d) every grid event has $\min(R_{11}, R_{15}) \le \Pi_4$, and the CN count event at $n^*$ returns $R_{11} = R_{15} = \Pi_4$ within 1e-8; (e) all twelve model values of $m_{app}$ (5 count, 7 peak) lie outside the 95 % interval of a three-rate fit at $m = 4$.

# %%
mn = max(R2["_minR_count"], R3["_minR_peak"])
VERD = dict(a=R2["r2_count_m_app_gap"], b_count=R3["r3_peak_below_count"], b_margin=R3["_peak_below_margin"], b_lim=R3["r3_limit_gap"], c=R3["r3_fN_dominance"], d=mn, d_n=R2["r2_nstar_event_gap"],
            e=R4["r4_outside_ci_count"], e_margin=R4["r4_ci_margin"])
say("(a) count $m_{app}$ at $n_{ref}$ = 1e-4: <<ma:.5f>>, <<ga:.5f>> from $m + 1$ (window 0.01): **<<ra>>**. "
    "(b) peak $m_{app}$ below $m - 0.3$ at <<nb:d>> of <<nt:d>> values of $\\gamma_{ref}$ (nearest <<mb:.4f>> from the threshold), and <<lg:.5f>> from the growth limit (window 0.005): **<<rb>>**. "
    "(c) $f_N$ at $\\gamma_{ref}$ = 1e-6: <<fc:.6f>> (window 0.9999): **<<rc>>**. "
    "(d) largest $\\min(R_{11}, R_{15})$ over all grid events <<dm:.4f>> against $\\Pi_4$ = <<p4:.4f>>, and the event at $n^*$ within <<dn:.1e>> of it (window 1e-8): **<<rd>>**. "
    "(e) <<ne:d>> of 12 model values lie outside the interval; the nearest is <<em:.3f>> outside (<<ml:.3f>> against the lower end <<lo:.3f>>): **<<re>>**.",
    ma=R2["r2_m_app_nref1e-4"], ga=VERD["a"], ra="met" if VERD["a"] <= 0.01 else "missed",
    nb=VERD["b_count"], nt=len(cf.GAM_REF), mb=VERD["b_margin"], lg=VERD["b_lim"], rb="met" if VERD["b_count"] == 7 and VERD["b_lim"] <= 0.005 else "missed",
    fc=VERD["c"], rc="met" if VERD["c"] >= 0.9999 else "missed",
    dm=VERD["d"], p4=R2b["r2_Pi_m4"], dn=VERD["d_n"], rd="met" if VERD["d"] <= R2b["r2_Pi_m4"] and VERD["d_n"] <= 1e-8 else "missed",
    ne=VERD["e"], em=VERD["e_margin"], ml=max(mapps_base[5:]), lo=R4["r4_ci_lo"], re="met" if VERD["e"] == 12 else "missed")

# %% [markdown]
# ## Claims and the break table
#
# Every number registered below has at least one break-table row that makes its own check fail, or is labelled structural with the reason. A row injects its defect through an argument (a model switch, a physical
# parameter, the detection rule, the method's theta, the Monte Carlo settings) into the same function that computes the claim; rows that touch only the statistics reuse the stored model values. The page reports
# caught exceptions, including failed Newton solves, and records finite results, with a NaN placeholder for a row that has no finite result.

# %%
def finalise(M_):
    """Merge the private keys of the parts into the page's cross-part claims."""
    out = {k: v for k, v in M_.items() if not k.startswith("_")}
    for key, ks, fn in (("r23_max_minR", ("_minR_count", "_minR_peak"), max), ("r23_umax", ("_umax_count", "_umax_peak"), max),
                        ("r23_steps_u_ge_1", ("_nge1_count", "_nge1_peak"), sum), ("cn_vs_check_gap", ("_cn_gap_count", "_cn_gap_peak"), max)):
        vals = [M_[k] for k in ks if k in M_]
        if vals:
            out[key] = fn(vals)
    return out


M0 = finalise({**R1, **R2b, **R2, **R3, **R3e, **R4, **V1, **V2, **V3, **R3c, **V5})
MARGIN = {"r3_peak_below_count": R3["_peak_below_margin"], "r4_outside_ci_count": R4["r4_ci_margin"]}
STRUCT = {
    "r1_slope_gap": "Eq. (16) is the logarithm of the chain (11)-(15), so the slope of log b on log Dt is m by algebra: an identity no argument of the page moves",
    "r1_identity_gap": "the same algebra at 200 random parameter sets: round-off by construction",
    "r3_growth_limit_exponent": "the closed form (m + 3g + 3)/4 of the scaling of E15: an identity of the scaling, tested against the model by r3_limit_gap",
    "chosen_m": "the page's nucleation order (CHOSEN): an input, not a result",
    "chosen_g": "the page's growth order (CHOSEN): an input, not a result",
    "chosen_sigma": "the page's relative error of one Dt_max (CHOSEN): an input, not a result",
}
M0.update(r3_growth_limit_exponent=(Mo + 3 * Go + 3) / 4, chosen_m=Mo, chosen_g=Go, chosen_sigma=C0["sigma_rel"])
PI4 = R2b["r2_Pi_m4"]
BOUNDS = {
    "r1_slope_gap": (None, 1e-12, "identity", None), "r1_identity_gap": (None, 1e-12, "identity", None),
    "r1_intercept_gap": (None, 1e-12, "identity", "fitted intercept against the terms of Eq. (16) at the test condition"),
    "r1_curv_shift": (None, 0.1, "chosen", "the curvature test of R1 should leave the three-rate slope within 0.1 of m, fixed before the run"),
    "r2_delta_gap": (None, 1e-8, "tolerance", "the four gam = 0 count events against the quadrature"),
    "r2_nstar_event_gap": (None, 1e-8, "tolerance", "verdict (d): R11 and R15 at the count event at n* against Pi_4"),
    "r2_count_m_app_gap": (None, 0.01, "chosen", "verdict (a): window fixed before the run"),
    "r3_limit_gap": (None, 0.005, "chosen", "verdict (b), second part: window fixed before the run"),
    "r3_fN_dominance": (0.9999, None, "chosen", "verdict (c): window fixed before the run"),
    "r23_max_minR": (None, PI4, "theory", "verdict (d): the comparison-principle bound Pi_4 (E13), computed with the unscaled balance"),
    "cn_vs_check_gap": (None, 1e-6, "tolerance", "the model at production precision against the check values (largest relative gap over every row it computes)"),
    "v1_nodepl_gap_k78": (None, 1e-10, "chosen", "count event without consumption against ((m+1)n)^(1/(m+1)), Richardson on levels 7 and 8: a row chosen after the planned levels 4 and 5 missed the planned window"),
    "r4_mc_sigma_gap": (None, 5e-3, "chosen", "at least three times the 12-seed spread (printed in R4)"),
    "r4_mc_exclusion_gap": (None, 5e-3, "chosen", "at least three times the 12-seed spread (printed in R4)"),
}
for name, *_ in CASES:
    BOUNDS[f"v2_order_min_{name}"] = (1.9, 2.1, "theory", "second order; window fixed before the run")
    BOUNDS[f"v2_order_max_{name}"] = (1.9, 2.1, "theory", "second order; window fixed before the run")
    BOUNDS[f"v2_gap_{name}"] = (None, 1e-8, "tolerance", "Richardson value against the check value")
    BOUNDS[f"v2_gap_over_est_{name}"] = (None, 3.0, "chosen", "the Richardson value lies within three Richardson estimates of the check value")
    BOUNDS[f"v2_level0_gap_{name}"] = (None, 1e-9, "tolerance", "level-0 value against the check value of the numpy march")
    BOUNDS[f"v2_companion_{name}"] = (None, 1e-11, "tolerance", "round-off of the solute balance u + y3 = s")
    BOUNDS[f"v2_companion_over_finest_{name}"] = (None, 1e-2, "chosen", "round-off at least 100 times below the finest difference of the ladder")
BOUNDS.update({"v3_rate_1e4_1e6": (0.38, 0.42, "theory", "m/(m+3g+3) = 0.4 with a window fixed before the run"),
               "v3_rate_1e6_1e8": (0.38, 0.42, "theory", "m/(m+3g+3) = 0.4 with a window fixed before the run")})
V2_LEVEL0 = {f"v2_level0_gap_{n}" for n, *_, v in CASES if v}
BOUNDS = {k: v for k, v in BOUNDS.items() if not k.startswith("v2_level0_gap_") or k in V2_LEVEL0}
nreg = 0
for name, v in M0.items():
    if name in STRUCT:
        if name in BOUNDS:
            lo, hi, basis, note = BOUNDS[name]
            claims.bound(name, v, min=lo, max=hi, basis=basis, structural=True, note=STRUCT[name])
        else:
            claims.exact(name, v, structural=True, note=STRUCT[name])
    elif name in BOUNDS:
        lo, hi, basis, note = BOUNDS[name]
        claims.bound(name, v, min=lo, max=hi, basis=basis, note=note)
    elif name in MARGIN:
        claims.exact(name, v, margin=MARGIN[name], min_margin=0.01 if name.startswith("r4") else 0.05)
    elif isinstance(v, (bool, int, np.integer)):
        claims.exact(name, v)
    else:
        claims.value(name, v, rtol=1e-3 if name in ("v1_nodepl_gap", "r3_gref_enter_ci") else 1e-6, atol=1e-18 if name == "v1_nodepl_gap" else 0.0)
    nreg += 1
print(f"{nreg} claims registered")

# %%
from functools import partial

P_ = dict(r1=part_r1, bound=part_bound, count=partial(part_count, CHECK, REF), peak=partial(part_peak, CHECK), enter=part_enter,
          v1=partial(part_v1, CHECK), v2=partial(part_v2, CHECK), v3=partial(part_v3, CHECK), r4=partial(part_r4, mapps_base),
          count_growth=part_count_growth, orders=part_orders)


def row(text, *calls):
    """A break row: ``calls`` are (part name, keyword arguments); the label is built from the first call."""
    kw = ", ".join(f"{k}={v!r}" for k, v in calls[0][1].items())
    return f"{text} [{kw}]", [(P_[n], kw_) for n, kw_ in calls]


DEFECTS = [
    row("eps of (14) left out of Dt_N", ("r1", dict(eps_in_13=False))),
    row("solubility curvature kappa0", ("r1", dict(kappa0=0.3))),
    row("consumption left on in the no-depletion check", ("v1", dict(deplete=True))),
    row("supersaturation not consumed in the count march", ("count", dict(ph=dict(deplete=False)))),
    row("nucleation consumes 1.001 of the nuclei mass", ("bound", dict(nm=1.001)), ("count", dict(ph=dict(nm=1.001))), ("v2", dict(nm=1.001))),
    row("count replaced by Nyvlt's rule (11) at P = c' Dt", ("count", dict(rule="nyvlt"))),
    row("peak read through Nyvlt's (15)", ("peak", dict(observable="eq15"))),
    row("deposition read from the first moment", ("peak", dict(ph=dict(dep_moment=1))), ("v3", dict(dep_moment=1)), ("v2", dict(dep_moment=1))),
    row("growth rate constant times 1e3", ("peak", dict(growth_factor=1e3))),
    row("sigma of one Dt_max", ("r4", dict(sigma_rel=0.03)), ("enter", dict(sigma_rel=0.03))),
    row("three rates 2, 5, 10 K/h", ("r4", dict(rates=(2.0, 5.0, 10.0)))),
    row("Monte Carlo errors scaled", ("r4", dict(mc_sigma_factor=1.1))),
    row("Monte Carlo exclusion test at a one-sided quantile", ("r4", dict(mc_z=1.645))),
    row("theta of the method", ("v1", dict(theta=0.55)), ("v2", dict(theta=0.55))),
    row("Richardson applied at every level of the ladder", ("v2", dict(local_richardson=True))),
    row("y3 without the birth mass", ("v2", dict(inconsistent_y3=True))),
    row("nuclei at zero size in the moments", ("v3", dict(bs=0.0))),
    row("growth off in the count march with growth", ("count_growth", dict(gam_ref=0.0))),
    row("marches left at m = 4, g = 1 for a model of other orders", ("orders", dict(ph=None))),
]
claims.define_rows([r_ for r_, _ in DEFECTS])
BREAK, CRASH = [], {}
T_BREAK = time.time()
for lab, parts in DEFECTS:
    Mb_ = {}
    for fn, kw in parts:
        try:
            with np.errstate(all="ignore"):
                Mb_.update(fn(**kw))
        except (ValueError, RuntimeError, NewtonBreakdown, np.linalg.LinAlgError, KeyError, ZeroDivisionError) as e_:
            CRASH.setdefault(lab, []).append(f"{type(e_).__name__}: {str(e_)[:70]}")
    Mb = finalise(Mb_)
    for name in list(claims.metrics):
        if claims.metrics[name].get("structural") or name not in Mb:
            continue
        x_ = Mb[name]
        if x_ is None or not np.isfinite(float(x_)):
            continue                                    # only finite values are recorded (rule 11)
        BREAK.append((lab, name, claims.breaks(lab, name, x_)))
    if not any(r_ == lab for r_, _, _ in BREAK):
        claims.breaks(lab, next(iter(claims.metrics)), float("nan"))

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
print(f"{'injected defect':<92} {'recorded':>8} {'failed':>7}")
for r_, _ in DEFECTS:
    print(f"{r_[:92]:<92} {len(by_row.get(r_, [])):8d} {sum(by_row.get(r_, [])):7d}")
for r_, msgs in CRASH.items():
    for m_ in msgs:
        print(f"  part raised in row '{r_[:50]}': {m_}")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print("\nclaims no row can move (structural), with the reason:")
for k_ in sorted(k_ for k_ in claims.metrics if claims.metrics[k_].get("structural")):
    print(f"  {k_}: {STRUCT[k_]}")
print(f"\nbreak table run time (here {time.time() - T_BREAK:.0f} s)")

# %% [markdown]
# ## What the numbers say

# %%
say("**Nyvlt's derivation.** Nyvlt obtains Eq. (16) by combining Eqs. (12) to (15); this needs the two concentration derivatives to be the same number, and is then exact. In the page's batch model the two premises (11) and (15) never hold together: "
    "$\\min(R_{11}, R_{15}) \\le \\Pi_4$ = <<p4:.3f>> at every event of the page's grids. "
    "**Count rule, growth off** ($m$ = <<m:g>>). The three-rate slope is $m + 1$ without depletion; with depletion it goes from <<c0:.3f>> to <<c1:.3f>> as the count threshold $n_{ref}$ rises from <<n0:g>> to <<n1:g>>. "
    "**Peak rule, growth on** ($m$ = <<m:g>>, $g$ = <<g:g>>). The slope is <<pk:.3f>> at the grid's smallest growth and falls to the limit $(m + 3g + 3)/4$ = <<lim:g>> "
    "as growth becomes dominant; with less growth it rises slowly toward $m$, inside the three-rate interval below $\\gamma_{ref}$ = <<ge:.1e>>. "
    "**Three rates.** With one measurement per rate and an error known to be <<sg:g>> % the 95 % interval leaves $m + 1$ out in half of the experiments at $m^*$ = <<ms:.3f>> and more often below it. "
    "All <<ne:d>> of 12 model values of $m_{app}$ on the page's grids lie outside the three-rate interval evaluated at the expected slope for $m$ = <<m:g>> and the chosen error; the nearest is <<l:.3f>> against the lower end <<lo:.3f>> (margin <<mg:.3f>>). "
    "This is a result for the page's model and its two chosen detection rules, at $m$ = <<m:g>> and $g$ = <<g:g>>; the paper records the first appearance of crystals without specifying a quantitative threshold, so the page leaves its correspondence to these rules open.",
    p4=PI4, m=Mo, g=Go, n0=cf.N_REF[0], n1=cf.N_REF[-1], c0=R2["r2_m_app_nref1e-6"], c1=R2["r2_m_app_nref1"], pk=R3["r3_m_app_gref1e-6"], lim=(Mo + 3 * Go + 3) / 4, sg=100 * C0["sigma_rel"],
    ms=R4["r4_mstar"], ne=R4["r4_outside_ci_count"], l=max(mapps_base[5:]), lo=R4["r4_ci_lo"], mg=R4["r4_ci_margin"], ge=R3e["r3_gref_enter_ci"])
print(f"run times: check rows (here {T_CHECK:.0f} s), count marches (here {T_R2:.0f} s), peak marches (here {T_R3:.0f} s), crossing below the grid (here {T_ENTER:.0f} s), validation (here {T_V:.0f} s), break table (here {time.time() - T_BREAK:.0f} s)")

# %% [markdown]
# **What the page does not claim.** That any salt's $m$ or $k$ is wrong (no data are used); anything about the linearity of Figures 2-5 (no data point of them is read); which detection rule is right (the paper records first appearance without a quantitative threshold); that the offset $m + 1$ is new
# (later literature on it was not consulted and nothing is cited); anything from Mullin or Mersmann; results for other $m$ or $g$ beyond the analytic relations and the R2 bound (the grids use one $m$ and one $g$; V5 is a single point at other orders); that growth kinetics can be read from zone widths;
# that the error of $\Delta t_{max}$ is the one chosen (the paper gives none in numbers; the scatter of the measurements in Figures 2-5 is not evaluated here); that pymrm adds a capability here.

# %% [markdown]
# ## What pymrm adds
#
# Nothing that scipy lacks. `pymrm.newton` solves each Crank-Nicolson step (five unknowns, analytic Jacobian, per-field `scale`), `pymrm.checks.find_roots` locates the detection events on the Hermite interpolant, the bound $\Pi_m$ and $m^*$,
# and `pymrm.checks.observed_orders` reads the step ladders. scipy's `solve_ivp` with events does the same job (the check values use it, on a different integrator). The fixed-step march is chosen so that the time-step study
# has a known order. What the page adds to the paper is the question and its measurement: whether Eq. (16) survives a balance that removes the nucleated mass, and what the three-rate apparent order then reads. The planned verdict windows were fixed before the run; the crossing tolerance and the additional V1 comparison were chosen after their measurements.

# %% [markdown]
# ## Reuse
#
# `model.py` holds `march_event(gam, rule, h, level, ph, theta)` for count and peak events within the march limit, the ladder and Richardson helpers, and the switches `ph` (`m`, `g`, `nm`, `deplete`, `bs`, `dep_moment`, `inconsistent_y3`) that the break table uses;
# `closed_form.py` holds Nyvlt's closed form, the count quadrature, the bound, the growth limit and the three-rate statistics with one constants dictionary `CONST`.
#
# **Other orders.** The notebook stops at its check values when `m` or `g` in `CONST` changes, so call the functions. `model.py` does not read `CONST`: a march keeps $m = 4$ and $g = 1$ unless `ph` says otherwise. For the peak rule at $m = 6$, $g = 2$ (V5):
#
# ```python
# C = dict(cf.CONST, m=6.0, g=2.0)
# gam = [1.0 * (b / C["b_ref"]) ** ((C["g"] + 1) / C["m"] - 1) for b in C["b_rates"]]        # gam_ref = 1
# d = [M.event_richardson(x, "peak", M.h0_peak(x), ph=dict(m=6, g=2))["s"] for x in gam]
# cf.m_app(d, C)                            # model.py
# cf.m_app(cf.peak_events(1.0, C)[0], C)    # second route, scipy's Radau
# ```
#
# Both give 4.335 <!-- claim: v5_m_app_m6_g2 -->. For the count rule scale the threshold as $n(b) = n_{ref}(b/b_{ref})^{-1/m}$ with the new $m$, and check it at $\gamma = 0$ with `count_delta(n, m)` (its `elementary` route is for $m = 4$ and raises otherwise). The scanned thresholds and growth groups are the module constants
# `N_REF` and `GAM_REF` of `closed_form.py`, not entries of `CONST`.
#
# **Another detection rule.** Add its name to `RULES` and a branch to `_event_value` in `model.py` that returns the event function (negative before the event, positive after it) and its time derivative; an unknown name raises a `ValueError`.
# A level that stands for a fixed number or mass of crystals changes with the cooling rate in the scaled variables: pass $n_{ref}(b/b_{ref})^{-1/m}$, as for the count rule. The second route in `closed_form.py` knows `count` and `peak` only.
#
# **What this page hands to page J2.2** (the MSMPR crystalliser, planned): the kinetic forms $B = k_N P^m$ and $G = k_g P^g$, the groups $\gamma$ and $n$, and the rule that a zone-width $(k, m)$ is not a nucleation law until its
# detection rule and the growth up to the detection are known (at $m = 4$ the peak rule alone gives the range of $m_{app}$ in the R3 table). **Related pages:** `J2.1` (the size-resolved population balance and the moment closure used here), `J2.2` (planned), `J2.6` (Smoluchowski's closed forms read against
# printed counts: a data page, where this page has none) and `J2.7` (a steady population balance with breakage and coalescence kernels; this page has no kernel and no size grid).
#
# ## References
#
# Nyvlt, J. (1968). *Kinetics of nucleation in solutions.* Journal of Crystal Growth **3-4**, 377-383, doi 10.1016/0022-0248(68)90179-6. Read in full for this page.
#
# Mullin, J. W., *Crystallization*, and Mersmann, A., *Crystallization Technology Handbook*: not consulted.

# %%
# Prose literals of this notebook's Markdown, README.md, meta.yaml and models.yaml, each checked against its claim; then the claims report.
SAYS = {
    "r2_Pi_m4": ["0.764"], "chosen_m": ["4"], "chosen_g": ["1"], "r2_m_app_nref1e-4": ["5.001"], "r3_m_app_gref1e-6": ["3.598"],
    "r3_growth_limit_exponent": ["2.5"], "chosen_sigma": ["2 %"], "r4_mstar": ["5.986"], "r4_outside_ci_count": ["12"],
    "r2_m_app_nref1e-6": ["5.000"], "r2_m_app_nref1": ["7.896"], "r2_m_app_nref1e-1": ["5.274"], "r3_m_app_count_growth": ["5.919"],
    "r4_m95": ["4.29"], "r4_mstar_sigma5": ["3.62"], "v5_m_app_m6_g2": ["4.335"],
    "r4_ci_lo": ["3.651"], "r4_ci_margin": ["0.053"], "r3_gref_enter_ci": ["4.8e-8"],
}
for _k, _lits in SAYS.items():
    for _lit in _lits:
        claims.says(_lit, _k)
print(f"prose literals: {sum(len(v) for v in SAYS.values())} checked against their claims with claims.says")
print(f"run time (here {time.time() - T_START:.0f} s)")
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

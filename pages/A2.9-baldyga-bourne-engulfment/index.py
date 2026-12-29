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
# title: "Baldyga and Bourne (1989): micromixing-limited selectivity from engulfment alone"
# description: "The engulfment model of micromixing rebuilt from its two papers and scored on every printed product distribution that can be recomputed: the error of a finite number of feed parts, the steady stirred tank that does not depend on it, and the ranking of three reactors, with the semi-batch reactor fed slowly."
# categories: [sec:A, struct:S1, tier:T1, data:tier6]
# date: 2026-12-22
# ---
#
# # Baldyga and Bourne (1989): micromixing-limited selectivity from engulfment alone
#
# **Catalog ID:** `A2.9` · **Structures:** `S1` · **Tier:** T1
#
# Two solutions that react while they mix can give more by-product than well-mixed solutions would, because the fresh
# feed reacts before it is spread. Baldyga and Bourne (1989) describe this with one zone of fresh feed that grows by
# engulfing its surroundings, at a rate that follows from the dissipation rate and the viscosity. **Rebuilt from
# their two papers, with the readings of R3 where a step can be read in more than one way, the model returns 126 of the
# 130 printed results that can be recomputed to within one unit of the last digit. Dividing the feed into 20 parts, as in
# part of their tables, lowers the by-product selectivity $X_S$ (the share of the fed reagent B that ends in the
# by-product) by up to 0.0045 for a slow feed of B with 5 % more of the other reagent, A, at the two volume ratios
# tested, about their own analytical error, but by 0.017 (against 400 parts) in a case with a plug
# flow feed zone. Their order of reactors (most by-product in the stirred tank, then in the batch reactor, then in the
# slowly fed semi-batch reactor) holds at all 133 conditions scanned.**

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.29.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "A2.9-baldyga-bourne-engulfment"  # equals the page directory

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
# Imports. pymrm (in model.py): newton with NumJac, checks.observed_orders and checks.find_roots.
# scipy: the feed part (odeint), the limit of many parts (solve_ivp); mpmath: the closed form.
import contextlib
import io
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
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
# A residence-time distribution does not fix the conversion of a nonlinear reaction; `A2.8` gives the two limits that it leaves
# for one premixed feed and a power-law rate. Here two feeds enter unmixed, two reactions compete, and the rate of mixing on the
# molecular scale has a value. The result is a selectivity, not a bracket.
#
# The reactions are A + B → R and R + B → S, the first much faster than the second. If B is mixed at once it
# meets A only and gives R. If B stays for some time in a concentrated zone, the A in that zone runs out and B
# goes on to react with R. The yield of S therefore measures the mixing. The papers' example is the coupling of
# 1-naphthol (A) with diazotized sulphanilic acid (B).
#
# The engulfment, deformation and diffusion (EDD) model, which the E model simplifies, solves unsteady diffusion and reaction in a deforming vortex (I eq. 1, p. 83). Part I argues that
# deformation and diffusion can be left out "provided that Sc ≪ 4000 and F ≪ 1", and that the engulfment (E)
# model that remains "contains no arbitrary parameters" (p. 83).
#
# In the text below, "I" is Part I (*The Chemical Engineering Journal* 42, 83-92) and "II" is Part II (42, 93-101).

# %% [markdown]
# ## The published model
#
# **Rate (I eqs. 8 to 11, pp. 85 and 86).** A vortex doubles its volume in its lifetime $\tau_\omega = 12(\nu/\varepsilon)^{1/2}$,
# so the zone volume grows as $dV/d\alpha = EV$ with
#
# $$E = \frac{\ln 2}{\tau_\omega} = 0.05776\left(\frac{\varepsilon}{\nu}\right)^{1/2}.$$
#
# **One feed part (I eqs. 23 to 27 and 31 to 40).** With $C_i = c_i/c_{B0}$, $T = \alpha E$ and
# $\mathrm{Da} = k_2c_{B0}/E$, and with the first reaction instantaneous, A and B do not coexist and two variables
# are enough, $U = C_B - C_A$ and $Z = C_A + C_R$:
#
# $$\frac{dU}{dT} = \langle U\rangle - U - \mathrm{Da}\,Z\,C_B,\quad
#   \frac{dZ}{dT} = \langle Z\rangle - Z - \mathrm{Da}\,Z\,C_B,\quad
#   \frac{dS}{dT} = \langle S\rangle - S + \mathrm{Da}\,Z\,C_B,$$
#
# from $U = 1$, $Z = S = 0$ until B is used up ($U = 0$). The surroundings $\langle\cdot\rangle$ are constant
# during one part, and the zone has grown to $e^T$ times its first volume.
#
# **Feed (I eq. 29, p. 87).** Solution B is fed in $\sigma$ equal parts, one after the other. With $a = V_A/V_B$,
#
# $$\langle C_i\rangle_j = \frac{\langle C_i\rangle_{j-1}(a\sigma + j - e^T) + C_{i,T}\,e^T}{a\sigma + j}.$$
#
# The paper prints $\alpha\sigma + j$ in the denominator; the volumes in its text give $a\sigma + j$.
#
# **Result.** $X_S = 2S/(R + 2S)$ (I eq. 5), the fraction of the consumed B that ends in S. It depends on $a$,
# $F = c_{A0}/c_{B0}$ and $\overline{\mathrm{Da}} = \mathrm{Da}/(1+a)$. The page also uses
# $n = aF = N_{A0}/N_{B0}$, the moles of A per mole of B.
#
# **Extensions of Part II.** Four coupling reactions with the isomers R and T (eqs. 3 to 22); a stirred tank
# marched from start-up (eqs. 25 to 30); self-engulfment, where the zone meets itself with probability $X_B$ and
# grows as $dX_B/d\alpha = EX_B(1-X_B)$ from $Z_0 = Q_B/(Q_A+Q_B)$ (eqs. 31 to 38), used for a batch reactor and
# for a plug flow zone in a semi-batch process (eq. 42); R added to solution A (eq. 43); and two parallel reactions A + B → P
# (instantaneous) and A + C → Q (eqs. 44 to 67), with yield $X_Q$.
#
# **What the page derives (we did not find items 1, 2 and 4 and the feed equation of item 3 stated in the two papers; the tank balance of item 3 follows from II eqs. 27 to 30), checked below.**
#
# 1. *$U$ as the independent variable.* $U$ falls during the whole part, so $\ln v$ ($v = e^T$), $Z$ and the S formed per unit of B
#    fed, $s$, are integrated from $U = 1$ to $U = 0$. No stop rule is needed.
# 2. *Closed form.* $vU$ obeys a Riccati equation in $v$. With $A = \langle C_A\rangle$, $B = \langle C_A\rangle + \langle Z\rangle$
#    and $x = 1/v$ it becomes linear:
#    $x^2p'' + [-\mathrm{Da}\,B\,x + \mathrm{Da}(1+B)x^2]\,p' + A\,\mathrm{Da}\,p = 0$, solved by
#    $x^m M(m,\,2m - \mathrm{Da}B,\,-\mathrm{Da}(1+B)x)$ with Kummer's function $M$ and
#    $m = \frac12[1 + \mathrm{Da}B \pm ((1+\mathrm{Da}B)^2 - 4A\,\mathrm{Da})^{1/2}]$. The part ends at the first zero of $p'$ below $x = 1$.
# 3. *Many parts.* With $\theta$ the fraction of B fed, the limit $\sigma\to\infty$ is one more differential equation,
#    $d[(a+\theta)\langle C\rangle]/d\theta$ = what one part adds per unit of B. Eq. 29 is a first-order march of it in the
#    feed, with step $1/\sigma$ (it has the form of a forward Euler step). For the steady stirred tank II eqs. 27 to 30, with equal values before and after a part, give
#    $(a+v)\langle C\rangle = v\,C_T + a\,C_{feed}$, without $\sigma$. Part II names iteration as the other method for this reactor (p. 95, its ref. 4) and does not print this balance.
# 4. *Slow second reaction.* For $\mathrm{Da}\to0$ one part gives $s/\mathrm{Da} = g_0(A) = (1+2A)\ln(1+1/A) - 2$, and
#    $X_S/\overline{\mathrm{Da}}$ tends to $2(1+a)n\int_0^1 g_0\!\left(\frac{n-t}{a+t}\right)\frac{dt}{a+t}$ (semi-batch) and
#    $2n\,g_0\!\left(\frac{n-1}{a+1}\right)$ (tank).

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed inputs.** Every case below has its $a$, $F$, $\overline{\mathrm{Da}}$ and $\sigma$ in the papers; most have
# $n = 1.05$. Rate constants of the four couplings at 298 K and pH 10, "Preliminary estimates" (II p. 93):
# $k_{1p}$ = 10 600, $k_{1o}$ = 700, $k_{2o}$ = 1.7 and $k_{2p}$ = 8.0 m³/(mol s). The papers give the analytical error of
# $X_S$ as about ±0.004 (I p. 88, II pp. 95 and 98).
#
# **Not printed.** The velocity $u(x,t)$ and the layer conditions of the EDD equation (I eq. 1), and all equilibrium constants of the
# pH model (I eqs. 43 to 45). So the condition on the Schmidt number and Tables 1 and 3 to 7 of Part I cannot be recomputed.
#
# **Steps with more than one reading**, scored in R3: the $\overline{\mathrm{Da}}$ behind the $X_{SS}$ values, $F$ at $a = 50$ in II Table 2 (printed as 0.105 in its footnote and as $n = 1.05$ on p. 96),
# and the $R_0$ to subtract in II eq. 43. The end of a part is printed (B goes to zero, II p. 97); R3 also scores the numerical cut-off used for it.
#
# **CHOSEN by the page:** with self-engulfment a part ends at $U = 10^{-9}$, because the exchange and $U$ can vanish together; with finite
# $k_1$ it ends at $C_B = 10^{-9}$; the grid of conditions for the ranking in R6 ($n$ from 1.01 to 5, $a$ from 5 to 200, $\overline{\mathrm{Da}}$ from
# $10^{-4}$ to 100, $F \le 0.5$); 99 % of B in R7; $5\times10^{-4}$ as the meaning of "three-figure accuracy"; "within one unit of
# the last digit" as the score; and the thresholds of the claims.
#
# **Assumptions of the papers:** B is fed slowly into perfectly mixed surroundings; the composition in a zone is uniform;
# A is in excess over the B fed or, in the parallel reactions, equal to it.

# %% [markdown]
# ## The data
#
# The "data" are **model results printed by the authors**, not measurements. "No specific comparison is made here between
# models and experiments" (I p. 91). Part II says the same (p. 101); of the two parallel reactions it adds that "Experimental results agree with the trends calculated from the model". The first file has every printed result of the E model that can be
# recomputed, as printed strings, because the score counts units of the last digit. The second has the EDD and E values of
# I Table 4, which the page quotes and does not compute. The check values come from a separate script, not from the page.

# %%
TAB = load_data("baldyga-bourne-1989-printed-results.csv", page=PAGE, dtype=str, keep_default_na=False)
EDD = load_data("baldyga-bourne-1989-table4-edd-e.csv", page=PAGE, dtype=str)
CHK = load_data("check_values.csv", page=PAGE)
for f in ("baldyga-bourne-1989-printed-results.csv", "baldyga-bourne-1989-table4-edd-e.csv", "check_values.csv"):
    print(cite_data(load_meta(f, page=PAGE)))
NOT_COMPUTED = {"Table 1": 8, "Table 3": 14, "Table 4": 8, "Table 5": 12, "Table 6": 12, "Table 7": 6}  # X_S entries, Part I
print(f"{len(TAB)} printed results to recompute; {sum(NOT_COMPUTED.values())} X_S entries of Part I that cannot be: {NOT_COMPUTED}")

# %% [markdown]
# ## PyMRM implementation
#
# There is no space coordinate, so no pymrm operator is used. A feed part is a small initial value problem (`scipy` `odeint`, relative tolerance
# $10^{-10}$), the feed is a loop, and the limit of many parts is `solve_ivp`. pymrm supplies:
#
# - **`newton` with `NumJac((1, 3))`** for the steady stirred tank with four reactions. The unknowns are
#   $\langle C_A\rangle$, $\langle Z\rangle$ and $\langle W\rangle$, each divided by its feed value so that they are of order one;
# - **`checks.observed_orders`** for the order in $1/\sigma$;
# - **`checks.find_roots`** for the crossing where a ratio of yields equals 1.1.
#
# S is integrated as a state of its own. Taken from the B balance it would lose its digits at small Da.
#
# Every row of the check table must agree within its tolerance before the Results section.

# %%
STUDY_ORDER = ("printed", *M.STUDIES)
B = {}
for _name in STUDY_ORDER:
    _s = time.time()
    B.update(M.run(M.C0, (_name,), TAB))
    TIMES[_name] = time.time() - _s
_s = time.time()
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(), page=PAGE)
TIMES["check values"] = time.time() - _s
print(f"{len(CHECK)} of {len(CHK)} check values reproduced, each within its rtol "
      f"(here worst |deviation|/rtol {max(abs(CHECK[n]) / r for n, r in zip(CHK.name, CHK.rtol)):.2f})")
assert B["c1_within_unit"] == 126 and B["c6_gap"] < 1e-7 and B["c9_gap"] < 1e-7, "stop rule"

# %% [markdown]
# ## Results
#
# ### The message

# %%
say("**With the reaction constants the papers print, and the readings of R3 where a step can be read in more than one way, the engulfment model (a feed zone that grows by engulfing its surroundings; "
    "$X_S$ is the share of the fed B that ends as the secondary product S) reproduces <<k:d>> of the <<n:d>> printed results that can be recomputed to within one unit of the "
    "last digit, and <<r:d>> of them round to the print. The authors say that 20 feed parts are too few for three figures but acceptable for experimental accuracy, and show it for $a = 50$; "
    "for a slowly fed semi-batch reactor without self-engulfment the page extends that to the limit of many parts: the error is first order in $1/\\sigma$, and at $\\sigma = 20$ it reaches <<e50:.4f>> at $a = 50$ and <<e10:.4f>> at $a = 10$ ($n = 1.05$), "
    "beside their analytical error of about 0.004, while with a plug flow feed zone (Part II, Table 3) it is up to <<g4:.3f>> against 400 parts. In a stirred tank at steady state $\\sigma$ drops out. Their "
    "ranking of reactors (stirred tank above batch above semi-batch), printed for one stoichiometric ratio, holds at <<m:d>> of the <<mm:d>> conditions scanned when the semi-batch reactor is fed slowly; "
    "with the plug flow feed zone the semi-batch reactor can form more $X_S$ than the tank.**",
    k=B["c1_within_unit"], n=len(TAB), r=B["c1_rounded"], e10=B["c10_error_a10"], e50=B["c10_error_a50"], g4=B["c17_gap400"],
    m=B["c14_both"], mm=len(M.SCAN))
say("Three limits of that statement. The 0.004 is the authors' analytical error of a measured $X_S$, given as \"about\", not a numerical tolerance. The reference matters: against 100 parts, the number the authors name, "
    "the error at $a = 10$ is <<g:.4f>> (R4). And the authors give $\\sigma$ a physical meaning, the feed time "
    "over the bulk mixing time, about $10^2$ to $10^3$ at laboratory scale (I eq. 30, p. 88); when $\\sigma$ is that ratio, a finite $\\sigma$ is part of the model and not an error, but they call 20 too low for it.", g=B["c10_gap100_a10"])

# %% [markdown]
# ### R1. The rate and the groups

# %%
say("$E = (\\ln 2/12)(\\varepsilon/\\nu)^{1/2}$, with $\\ln 2/12$ = <<k:.7f>> (printed: 0.05776). At 1 W/kg and $10^{-6}$ m²/s, $E$ = <<e:.2f>> 1/s and $1000/E$ = <<t:.2f>> s "
    "(II p. 97 prints 57.8 and 17).", k=B["c0_rate"], e=1e3 * B["c0_rate"], t=1 / B["c0_rate"])
say("**A misprint on I p. 88.** The text sets $M = 50$ with $\\overline{\\mathrm{Da}} = 0.1358$, Sc = 1000 and $a = 50$. Eq. 19 gives <<d1:.4f>> for $M = 50$ and "
    "<<d2:.4f>> for $M = 100$. With the first the model gives $X_S$ = <<x1:.4f>>, with the second <<x2:.4f>>; the paper prints 0.3301. The same page and "
    "p. 89 use $M = 100$ for 0.1358. Part II repeats $M = 50$ for $a = 50$ in problem 1 (c) (p. 94), where eq. 19 and the $k_2$-based value 0.315 need $M$ = <<m:.0f>>.",
    d1=M.da_bar(50, 1000, 50), d2=B["c5_dabar"], x1=M.semibatch(50, 0.021, M.da_bar(50, 1000, 50), 20)[0], x2=B["c5_xs"],
    m=0.315 / M.da_bar(1, 1000, 50))

# %% [markdown]
# ### R2. One feed part

# %%
U = np.concatenate([np.linspace(1, 0.02, 200), np.geomspace(0.02, 1e-6, 100)])
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
for D, ls in ((0.1358, "-"), (0.01358, "--")):
    y = M.zone_path(0.021, 0.021, 0.0, D * 51, u_grid=U)
    v = np.exp(y[:, 0])
    ax[0].plot(y[:, 0], U, "C0" + ls, label=f"$C_B$, Da-bar {D:g}")
    ax[0].plot(y[:, 0], 10 * y[:, 1], "C1" + ls, label=f"10 $C_R$, Da-bar {D:g}")
    ax[1].plot(y[:, 0], v * U, "C0" + ls, label=f"B left, Da-bar {D:g}")
    ax[1].plot(y[:, 0], 2 * y[:, 3], "C2" + ls, label=f"B in S, Da-bar {D:g}")
ax[0].set(xlabel="age $T = \\alpha E$", ylabel="concentration over $c_{B0}$", title="first feed part, a = 50, F = 0.021")
ax[1].set(xlabel="age $T = \\alpha E$", ylabel="fraction of the B fed", title="amounts in the zone")
for q in ax:
    q.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
_v = [M.zone(A, Z, 0.0, Da)[0] for A, Z, Da in M.PARTS]
print("     <A>       <Z>        Da    zone volume at the end   relative gap to the closed form (round-off level)")
for (A, Z, Da), v, g in zip(M.PARTS, _v, B["part_gaps"]):
    print(f"{A:9.7f} {Z:9.7f} {Da:9.5f} {v:18.5f}       (here {g:.0e})")
say("In the five parts tried (CHOSEN: low and high Da, much and little A) the zone grows to between <<a:.0f>> and <<b:.0f>> times its first volume before its B is gone. The integration and the "
    "Kummer closed form, a different equation, agree to better than $10^{-7}$ (here <<g:.1e>>). The balance of B, $s = 1 - A(v-1)$, is an identity: it holds "
    "by construction and only tests the coding (below $10^{-7}$, here <<i:.0e>>).",
    a=min(_v), b=max(_v), g=B["c6_gap"], i=B["id_balance"])

# %% [markdown]
# ### R3. Every printed result that can be recomputed

# %%
TAB["half_units"] = B["half_units"]
print("source         entries  round to the print  within one unit  worst miss in half units")
for _src, q in TAB.groupby("source", sort=False):
    h = q.half_units
    print(f"{_src:14s} {len(h):6d} {int((h <= 1).sum()):15d} {int((h <= 2).sum()):17d} {h.max():19.2f}")
_rows = "\n".join(
    f"| {r.source} | {r.quantity}, a = {r.a}, Da-bar = {r.Da_bar}, t/tau = {r.t_over_tau} | {r.value} | {M.printed_value(r):.5f} | {r.half_units:.2f} |"
    for r in TAB[TAB.half_units > 2].itertuples())
say("<<k:d>> of <<n:d>> entries lie within one unit of the last printed digit (two half units), and <<r:d>> round to the print. The nearest entries on the two sides of the "
    "limit are at <<i:.2f>> and <<o:.2f>> half units. **The <<m:d>> that miss:**\n\n"
    "| source | entry | printed | computed | half units |\n|---|---|---|---|---|\n" + _rows,
    k=B["c1_within_unit"], n=len(TAB), r=B["c1_rounded"], m=int((TAB.half_units > 2).sum()),
    i=TAB.half_units[TAB.half_units <= 2].max(), o=TAB.half_units[TAB.half_units > 2].min())

# %%
_t1 = TAB[TAB.source == "II Table 1"]
_f4 = M.four_reactions(701.5)
_run = M.tank_march(10, 0.105, 0.25986 * 11, 20, _f4)
T1_WINDOW = sum(M.half_units(M.selectivity(_run[int(r.t_over_tau)], _f4)[int(r.quantity == "S_T")], r.value) <= 1
                for r in _t1.itertuples())
_t2c = TAB[(TAB.source == "II Table 2") & (TAB.a == "10")]


def _column(F, D, printed_D):
    """Half units of the four entries of one column of II Table 2 (a = 10): tank, batch, semi-batch with 1 and 100 parts."""
    q = _t2c[_t2c.Da_bar == printed_D].set_index(["reactor", "sigma"]).value
    v = [M.selectivity(M.tank_march(10, F, D * 11, 20)[-1])[0], M.batch(10, F, D), M.semibatch(10, F, D, 1)[0], M.semibatch(10, F, D, 100)[0]]
    return [M.half_units(x, q[k]) for x, k in zip(v, (("tank", "20"), ("batch", "1"), ("semi-batch", "1"), ("semi-batch", "100")))]


# inputs that round to the printed F = 0.105 and Da-bar = 0.0315: a grid over both rounding windows, and the nearest point of a finer search
_grid = [(max(_column(F, D, "0.0315")), D, F) for F in np.linspace(0.10455, 0.10545, 5) for D in np.linspace(0.031455, 0.031545, 5)]
_best = min(_grid)
_near = _column(0.10478, 0.031475, "0.0315")
_next = minimize_scalar(lambda D: max(_column(0.10478, D, "0.315")), bounds=(0.31450, 0.31550), method="bounded", options={"xatol": 1e-6}).fun
say("- **The three $S_T$ entries** need no other model. With $\\overline{\\mathrm{Da}}$ = 0.25986 and $k_{1o}$ = 701.5, both a small change of the printed 0.260 and 700, "
    "<<w:d>> of the <<nw:d>> entries of II Table 1 round to the print at once. That shows a window of inputs, not the values the authors used.\n"
    "- **0.1449** (II Table 2, stirred tank, $a = 10$, $\\overline{\\mathrm{Da}}$ = 0.0315) is <<s:.1f>> half units from the computed value, and the next largest deviation among the $X_S$, $X_{SS}$ and $X_Q$ entries is "
    "<<x:.2f>>. No inputs that round to the printed $\\overline{\\mathrm{Da}}$ and $F$ were found that make all four entries of this column round to the print: on a grid of <<ng:d>> such inputs the smallest largest miss is <<g:.2f>> half units, "
    "and the nearest point found by a finer search made outside the page ($\\overline{\\mathrm{Da}}$ 0.031475, $F$ 0.10478) brings them within <<b:.2f>> half units. But the same $F$ misses the next column (0.315) by <<c:.1f>> half units even at the best "
    "$\\overline{\\mathrm{Da}}$ that rounds to 0.315 (bounded search). A slip in the last digits (0.1445) is likely; it is not proved.",
    w=T1_WINDOW, nw=len(_t1), s=B["c2_slip"], x=B["c2_next"], ng=len(_grid), g=_best[0], b=max(_near), c=_next)
assert T1_WINDOW == len(_t1) and _best[0] > 1 and max(_near) > 1 and _next > 2

# %%
_sel = {"xss": TAB.quantity == "X_SS", "t2": (TAB.source == "II Table 2") & (TAB.a == "50"),
        "t3": TAB.source == "II Table 3", "t4": TAB.source == "II Table 4"}
READ = [("Da-bar of $X_{SS}$ (II pp. 94, 95)", "on $k_2$ (0.0315, 0.315, I eq. 19)", "xss", M.C0, 1),
        ("", "as printed, on $k_{2o}$", "xss", replace(M.C0, da_xss="k2o"), 0),
        ("F at a = 50 (II Table 2)", "0.021, from $n$ = 1.05 (p. 96)", "t2", M.C0, 1),
        ("", "0.105 (footnote)", "t2", replace(M.C0, f_table2_a50=0.105), 0),
        ("$R_0$ in II eq. 43 (Table 4)", "diluted by the feed, $a/(a+1)$", "t4", M.C0, 1),
        ("", "not diluted", "t4", replace(M.C0, r0_rule="undiluted"), 0),
        ("", "not subtracted", "t4", replace(M.C0, r0_rule="kept"), 0),
        ("end of a part (II Table 3)", "B used up, $U = 10^{-9}$ (CHOSEN)", "t3", M.C0, 1)]
READ += [("", f"$U$ = {u:g}", "t3", replace(M.C0, uend_t3=u), k) for u, k in ((1e-8, 1), (1e-10, 1), (1e-5, 0), (1e-4, 0), (1e-3, 0))]
_out = []
for step, reading, key, cfg, kept in READ:
    h = M.misses(cfg, TAB[_sel[key]])
    _out.append((kept, len(h), int((h <= 2).sum())))
    _out[-1] += (f"| {step} | {'**' + reading + '**' if kept else reading} | {int((h <= 1).sum())} of {len(h)} | {int((h <= 2).sum())} of {len(h)} | {h.max():.1f} |",)
say("**Steps with more than one reading** (bold: the reading the page uses, and the neighbours of the CHOSEN cut-off):\n\n"
    "| step | reading | round to the print | within one unit | worst, half units |\n|---|---|---|---|---|\n" + "\n".join(q[3] for q in _out))
assert all((k == n) == bool(kept) for kept, n, k, _ in _out)
say("The footnote $F = 0.105$ of II Table 2 holds for $a = 10$ only: with $n = 1.05$ (p. 96), $F$ is 0.021 at $a = 50$. The $X_{SS}$ values follow when $\\overline{\\mathrm{Da}}$ is based on $k_2$, "
    "which II p. 94 hints at (\"It should be noted that Da is based on $k_{2o}$, whereas $M$ contains $k_2$\"). $k_2$ itself is not printed; the numbers of problem 2 imply <<k:.2f>> m³/(mol s). "
    "In II Table 3 the B of a part has to be used up completely, which takes long when A runs short (R7).", k=M.K2O * M.da_bar(10, 1280, 10) / 0.0406)

# %% [markdown]
# ### R4. The number of feed parts
#
# What the authors say on I p. 88: "The value σ = 20 used here is too low and increasing σ has previously [2, 21] been found to raise
# $X_S$ slightly", and "These results show that σ should exceed 10² for three-figure accuracy; however, for experimental accuracy
# σ = 20 is acceptable." Eq. 30 gives σ a meaning, the time to feed solution B over the bulk mixing time, about $10^2$ to $10^3$ at laboratory scale.

# %%
print("   a   Da-bar   sigma-free X_S   self-convergence orders     orders against the sigma-free value    error, 100 parts")
print("                                 (50-100-200, 100-200-400)   (50-100, 100-200, 200-400)")
for a, D, L, o, e, e100 in B["order_table"]:
    print(f"{a:4d} {D:8.5f} {L:14.7f}      " + " ".join(f"{q:8.4f}" for q in o) + "          " + " ".join(f"{q:8.4f}" for q in e) + f"        {e100:.2e}")
say("**First order.** The last self-convergence order (from 100, 200 and 400 parts, no reference used) lies between <<a:.4f>> and <<b:.4f>> in the three cases; the window [0.98, 1.02] applies to it. "
    "The orders against the sigma-free value are printed beside it. The change of $X_S$ from a tighter integration tolerance is below $10^{-3}$ of the finest difference (here <<n:.0e>>). "
    "The limit itself has a second route: extrapolating the march (100, 200 and 400 parts, first and second order removed) gives the solution of the feed equation to better than $10^{-7}$ (here <<g:.0e>>). "
    "Both routes use the same feed part, which R2 checks.", a=B["c8_order_min"], b=B["c8_order_max"], n=B["c8_noise"], g=B["c9_gap"])

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
_s = np.array([10, 20, 50, 100, 200, 400])
for (a, D), c in zip(M.SIGMA_CASES, ("C0", "C1", "C2")):
    ax[0].loglog(_s, [M.parts_error(a, M.N0, D, int(q)) for q in _s], "o-", color=c, label=f"a = {a}, Da-bar = {D:g}")
ax[0].loglog(_s, 0.1 / _s, "k:", label="slope -1")
ax[0].set(xlabel="feed parts $\\sigma$", ylabel="$X_S(\\infty) - X_S(\\sigma)$", title="error against the number of parts")
_x = 10 ** np.linspace(-3, 1, 9)
for a, c in ((10, "C2"), (50, "C1")):
    ax[1].semilogx(_x, [M.parts_error(a, M.N0, 10 ** q, 20) for q in np.linspace(-3, 1, 9)], "o--", color=c, lw=1, label=f"a = {a}, scan")
    ax[1].plot(B[f"c10_da_a{a}"], B[f"c10_error_a{a}"], "*", ms=12, color=c, label=f"a = {a}, maximum")
ax[1].axhline(0.004, color="k", ls=":", label="analytical error 0.004")
ax[1].set(xlabel="Da-bar", ylabel="$X_S(\\infty) - X_S(20)$", title="error of 20 parts, n = 1.05")
for q in ax:
    q.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
_t2 = TAB[(TAB.source == "I Table 2") & (TAB.a == "50") & (TAB.Da_bar == "0.1358")].set_index("sigma").value
say("**How large.** With 20 parts $X_S$ is too low by up to <<e10:.6f>> at $a = 10$ (at $\\overline{\\mathrm{Da}}$ = <<d10:.3f>>) and <<e50:.6f>> at $a = 50$ (at <<d50:.3f>>), for $n = 1.05$. "
    "Each maximum comes from a scan of $\\overline{\\mathrm{Da}}$ from 0.001 to 10 with one turning point, then a bounded search. "
    "The sentence \"for experimental accuracy σ = 20 is acceptable\" follows \"Table 2 shows the effect of σ\", the table for $a = 50$, which itself prints <<x20>> for 20 parts and <<x1000>> for 1000: a difference of <<t2:.4f>> "
    "at $\\overline{\\mathrm{Da}}$ = 0.1358. At $a = 10$ Part I makes no such statement. The page gives no verdict against their \"about\" 0.004 at $a = 10$: against the limit "
    "of many parts the error there is <<e10:.4f>>, and against 100 parts, the number the authors name, it is <<g:.4f>> ($X_S$ with 100 parts minus $X_S$ with 20, at the same $\\overline{\\mathrm{Da}}$). "
    "Both are of the size of the authors' error. These errors hold for a slow feed without self-engulfment. In II Table 3, also computed with 20 parts, $X_S$ lies below its value with 400 parts by <<g4:.4f>> "
    "at $a = 17.5$ and $Z_0 = 0.0148$, four times the authors' 0.004 (R7).",
    g4=B["c17_gap400"], e10=B["c10_error_a10"], e50=B["c10_error_a50"], d10=B["c10_da_a10"], d50=B["c10_da_a50"], g=B["c10_gap100_a10"],
    x20=_t2["20"], x1000=_t2["1000"], t2=float(_t2["1000"]) - float(_t2["20"]))
say("**Three figures.** At $a = 50$ and $\\overline{\\mathrm{Da}}$ = 0.1358 the error is <<x:.2e>> with 100 parts and <<y:.2e>> with 200. Read as $5\\times10^{-4}$ (CHOSEN), \"should exceed 10²\" is right. "
    "At $\\overline{\\mathrm{Da}}$ = 0.01358 the error with 100 parts is <<z:.2e>>, already below $5\\times10^{-4}$.",
    x=B["c11_error_100"], y=B["c11_error_200"], z=M.parts_error(50, 1.05, 0.01358, 100))
_s = time.time()
QERR = {s: max(M.yield_q(a, float(D)) - M.yield_q(a, float(D), s)
               for a in (10, 50) for D in TAB[(TAB.source == "II Table 5") & (TAB.a == "10")].Da_bar) for s in (50, 100)}
TIMES["X_Q parts"] = time.time() - _s
say("For the parallel reactions Part II finds three figures \"with σ in excess of 50\" (p. 100). Over the 28 entries of its Table 5 the largest error is <<a:.1e>> with 50 parts and <<b:.1e>> with 100. "
    "The second is so close to $5\\times10^{-4}$ that the page gives no verdict.", a=QERR[50], b=QERR[100])

# %% [markdown]
# ### R5. The stirred tank

# %%
_t = _t1[_t1.quantity == "X_S"]
fig, ax = plt.subplots(figsize=(6.4, 3.9))
for s, c in ((5, "C0"), (20, "C1"), (100, "C2")):
    ax.plot(np.arange(1, 11), B["tank_ends"][s][:10], "o-", ms=4, color=c, label=f"two reactions, Da-bar 0.315, $\\sigma$ = {s}")
ax.axhline(B["tank_X"], color="k", ls=":", label="steady state, no $\\sigma$")
_x4 = [M.selectivity(r, M.FOUR)[0] for r in M.tank_march(10, 0.105, 0.26 * 11, 20, M.FOUR)[1:]]
ax.plot(np.arange(1, 11), _x4, "C3-", label="four reactions, Da-bar 0.260")
ax.plot(_t.t_over_tau.astype(float), _t.value.astype(float), "kx", label="II Table 1 (printed)")
ax.set(xlabel="time over residence time", ylabel="$X_S$", title="start-up of the stirred tank, a = 10, F = 0.105")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
print("sigma     X_S at t/tau = 1        2        10       25")
for s, e in B["tank_ends"].items():
    print(f"{s:5d} {e[0]:20.5f} {e[1]:8.5f} {e[9]:8.5f} {e[24]:8.5f}")
say("**At steady state $\\sigma$ drops out.** The start-up depends on $\\sigma$, but after 25 residence times runs with 5, 20 and 100 parts per residence time all reach the root of the steady balance "
    "(<<x:.5f>>) to better than $10^{-7}$ (here <<g:.0e>>). The balance does not contain $\\sigma$, so equal results for $\\sigma$ = 20 and 100 are expected in the authors' own test: \"$X_S$ and $S_T$ are "
    "unchanged. Thus σ = 20 seems to be suitable\" (II p. 95). For the steady tank it is.", x=B["tank_X"], g=B["c12_gap"])
say("**Four reactions with `pymrm.newton`.** $a = 10$, $F = 0.105$, $\\overline{\\mathrm{Da}}$ = 0.260: $X_S$ = <<x:.5f>> and $S_T$ = <<s:.5f>> in <<i:d>> iterations (printed after ten residence times: 0.473 and 0.040). "
    "The march over 25 residence times gives the same two values to better than $10^{-7}$ (here <<a:.0e>> and <<b:.0e>>).",
    x=B["c13_xs"], s=B["c13_st"], i=B["newton_its"], a=B["c13_gap_xs"], b=B["c13_gap_st"])
say("**When self-engulfment can be neglected.** Part II asks for a residence time above $1000/E$ (p. 97). The zones that still contain B then fill up to <<f:.5f>> of the tank in the four cases of II Table 2 "
    "(largest at $a = 50$, $\\overline{\\mathrm{Da}}$ = 0.01358), just under 1 % (CHOSEN threshold). The volume in zones is $(v-1)/[(1+a)E\\tau]$, the page's own formula.", f=B["c16_fraction"])

# %% [markdown]
# ### R6. The ranking of the reactors
#
# II p. 97: "The results show that secondary product formation is greatest with a CSTR and least in a semi-batch reactor, the batch reactor
# being intermediate when considering $X_S$." The printed cases have $n = 1.05$ and $a$ = 10 and 50.

# %%
X = B["scan_X"]
_q = np.array(M.SCAN)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
for q, a in zip(ax, (10, 50)):
    k = (_q[:, 0] == a) & (_q[:, 1] == 1.05)
    for j, (lab, c) in enumerate((("stirred tank", "C3"), ("batch", "C0"), ("semi-batch, many parts", "C2"))):
        q.semilogx(_q[k, 2], X[k, j], "o-", ms=4, color=c, label=lab)
    q.set(xlabel="Da-bar", title=f"a = {a}, n = 1.05")
    q.legend(fontsize=8)
ax[0].set_ylabel("$X_S$")
fig.tight_layout()
plt.show()

# %%
_c1, _c2 = B["scan_at"]
_i = M.SCAN.index(_c1)
_a, _b = M.three_reactors(*_c1)[:2], [M.tank_steady(_c1[0], _c1[1] / _c1[0], _c1[2], 1e-12)[0], M.batch(_c1[0], _c1[1] / _c1[0], _c1[2], 1.0, 1e-12)]
RANK_NOISE = max(abs(p / q - 1) for p, q in zip(_a, _b))
RANK_AGE = max(abs(p / q - 1) for p, q in zip(M.tank_and_batch_in_age(*_c1), _a))
_ex = [(lambda x: x[0] / x[1] - 1)(M.three_reactors(_c1[0], _c1[1], q)) for q in (_c1[2] / 10, _c1[2])]
RANK_DECADE = _ex[0] / _ex[1]
say("**The scan (CHOSEN grid).** Two reactions, semi-batch in the limit of many parts, <<t:d>> conditions: $a$ = 5, 10, 50, 200; $n$ = 1.01, 1.05, 1.2, 2, 5; $\\overline{\\mathrm{Da}}$ from $10^{-4}$ to 100 by decades; $F \\le 0.5$. "
    "The tank is above the batch reactor at <<p:d>> and the batch reactor above the semi-batch reactor at <<q:d>> of them. This is a scan, not a proof.\n\n"
    "**Is it resolved?** The smallest ratio of tank to batch is <<r1:.7f>>, at $a$ = <<a1:d>>, $n$ = <<n1:g>>, $\\overline{\\mathrm{Da}}$ = <<d1:g>>, where $X_S$ is <<x0:.7f>> and <<x1:.7f>>. A hundred times tighter integration tolerance "
    "changes these two by less than $10^{-7}$ relative (here <<e:.0e>>), and a second route, `scipy`'s Radau on the equations in the age $T$ with an event instead of in $U$, gives both to better than $10^{-7}$ (here <<k:.0e>>), so the difference of <<w:.1e>> is resolved. "
    "It is far below any measurement. Both smallest ratios sit at the corner of the grid (the largest $a$, $n$ and $\\overline{\\mathrm{Da}}$), where the excess of the tank over the batch reactor still falls by a factor of <<f:.1f>> per decade "
    "of $\\overline{\\mathrm{Da}}$ (from 10 to 100): the smallest ratio of tank to batch is the smallest on the grid, not a lower bound; the ratio of batch to semi-batch was not followed along $\\overline{\\mathrm{Da}}$. <<o:d>> of the <<t:d>> conditions have $F$ above 0.105, the largest value printed in the papers; they lie beyond the largest $F$ the papers print, where $F \\ll 1$ may no longer hold, "
    "and test the equations, not the range of the model. The smallest ratio of batch to semi-batch is <<r2:.5f>>, at $a$ = <<a2:d>>, $n$ = <<n2:g>>, $\\overline{\\mathrm{Da}}$ = <<d2:g>>.",
    t=len(M.SCAN), p=B["c14_tank_batch"], q=B["c14_batch_semi"], r1=B["c14_ratio_tank"], r2=B["c14_ratio_batch"], a1=_c1[0], n1=_c1[1], d1=_c1[2],
    a2=_c2[0], n2=_c2[1], d2=_c2[2], x0=X[_i, 0], x1=X[_i, 1], e=RANK_NOISE, k=RANK_AGE, w=B["c14_ratio_tank"] - 1,
    f=RANK_DECADE, o=sum(q[1] / q[0] > 0.105 + 1e-9 for q in M.SCAN))
assert RANK_NOISE < 1e-7 and RANK_AGE < 1e-7
assert _c1 == _c2 == (max(q[0] for q in M.SCAN), max(q[1] for q in M.SCAN), max(q[2] for q in M.SCAN)), "the corner of the grid"
_d = [M.batch(a, M.N0 / a, D) - M.limit(a, M.N0 / a, D) for a, D in M.TABLE2]
_cz = [M.tank_causes(a, M.N0, D) for a, D in M.TABLE2]
_bt = [M.batch(a, M.N0 / a, D) for a, D in M.TABLE2]
assert all(r > b > l for (r, l), b in zip(_cz, _bt)), "R alone keeps the tank above the batch reactor, low A alone does not"
say("**Two causes.** Without self-engulfment the batch reactor is not above the semi-batch reactor at any condition of the scan (break table). In the four cases of II Table 2 self-engulfment raises the batch "
    "$X_S$ by a factor of <<f0:.2f>>, <<f1:.2f>>, <<f2:.2f>> and <<f3:.2f>>. The tank is highest because its zones engulf accumulated R: with that R in fresh solution A, $X_S$ is <<r0:.4f>>, <<r1:.4f>>, <<r2:.4f>> and <<r3:.4f>> "
    "in the four printed cases, above the batch values <<b0:.4f>>, <<b1:.4f>>, <<b2:.4f>> and <<b3:.4f>>; with A as low as in the tank but no R it is <<l0:.4f>>, <<l1:.4f>>, <<l2:.4f>> and <<l3:.4f>>, below them. "
    "The break-table row \"tank zones fed with fresh A\" is the batch reactor without self-engulfment: it removes both at once, and it leaves the tank above the batch reactor nowhere on the scan.\n\n"
    "Batch minus semi-batch (many parts) in the four printed cases is <<d0:.4f>>, <<d1:.4f>>, <<d2:.4f>> and <<d3:.4f>>. Against the analytical error of 0.004 the third could not be measured and the first is on the edge.",
    **{f"f{i}": q for i, q in enumerate(B["self_factors"])}, **{f"d{i}": q for i, q in enumerate(_d)},
    **{f"r{i}": q[0] for i, q in enumerate(_cz)}, **{f"l{i}": q[1] for i, q in enumerate(_cz)}, **{f"b{i}": q for i, q in enumerate(_bt)})

# %%
print("X_S / Da-bar for Da to 0 (closed forms of the page), n = 1.05; solver at Da-bar = 1e-5 over the closed form, minus 1")
print("   a   semi-batch     batch        tank         X_Q          |gap| semi-batch, batch, tank, X_Q")
for a in (10, 50):
    print(f"{a:4d} {M.slope_semibatch(a, 1.05):11.5f} {M.slope_batch(a, 1.05):11.5f} {M.slope_tank(a, 1.05):11.5f} {M.slope_q(a):11.5f}          "
          + " ".join(f"{q:.1e}" for q in B["slope_gaps"][a, 1e-5]) + f" {B['slope_gaps_q'][a, 1e-5]:.0e}")
_oq = [np.log10(B["slope_gaps_q"][a, 1e-4] / B["slope_gaps_q"][a, 1e-5]) for a in (10, 50)]
say("**Slow second reaction.** At $\\overline{\\mathrm{Da}} = 10^{-5}$ the largest gap between solver and closed form is <<g:.1e>>, and the gap falls in proportion to Da: its order from $10^{-4}$ to $10^{-5}$ is <<o1:.4f>> to <<o2:.4f>> for the three reactors "
    "at $a$ = 10 and 50. For $X_Q$ the larger gap at $10^{-5}$ is about <<q:.0e>> and its order is <<q1:.2f>> and <<q2:.2f>>, outside the window [0.99, 1.01] that was set for the three reactors. The page states no reason for that.",
    g=B["c7_gap"], o1=B["c7_order_min"], o2=B["c7_order_max"], q=B["c7_q_gap"], q1=_oq[0], q2=_oq[1])

# %% [markdown]
# ### R7. A plug flow reaction zone

# %%
_t3 = TAB[TAB.source == "II Table 3"]
_z = np.array([0, 0.0074, 0.0120, 0.0140, 0.0148])
fig, ax = plt.subplots(figsize=(6.2, 3.8))
for a, c in (("20", "C0"), ("18.34", "C1"), ("17.5", "C2")):
    q = _t3[_t3.a == a]
    ax.plot(_z, [M.printed_value(r) for r in q.itertuples()], "-", color=c, label=f"a = {a}, n = {0.06 * float(a):.2f}")
    ax.plot(_z, q.value.astype(float), "o", color=c, mfc="none")
ax.set(xlabel="$Z_0 = Q_B/(Q_A + Q_B)$", ylabel="$X_S$", title="II Table 3: printed (markers), computed (lines)")
ax.legend()
fig.tight_layout()
plt.show()
print("     a      Z0   parts with less A than B   A over B, last part   T for 99 % of B, last part")
for a in (20, 18.34, 17.5):
    for z in (0.0, 0.0074, 0.0120, 0.0148):
        n, s, T = M.plug_zone(a, z)
        print(f"{a:6g} {z:7.4f} {n:14d} of 20 {s:22.3f} {T:24.2f}")
_w20 = [M.selectivity(M.feed_march(20, 0.06, 0.2927, 20, Z0=z)[-1])[0] for z in (0.0, 0.0120)]
assert M.plug_zone(20, 0.0120)[0] == 0 and _w20[1] > _w20[0], "no part short of A at a = 20, Z0 = 0.0120"
say("The paper explains the rise of $X_S$ by \"too little A flowing into the reaction zone (especially towards the end of the run\" (II p. 98). The numbers agree for the steep rises, which come where parts run short of A (the table above). At $a = 20$ no part is short up to $Z_0$ = 0.0120, and $X_S$ still rises from <<w0:.4f>> to <<w1:.4f>>: "
    "self-engulfment raises $X_S$ also with A in excess. At $a = 17.5$ and $Z_0 = 0.0148$, <<k:d>> of the 20 parts meet less A than they bring B; the last "
    "part meets <<s:.2f>> mol of A per mol of B. Its B can go only into S once A is gone: 99 % of it (CHOSEN) is used after $T$ = <<t:.0f>>, <<r:.0f>> times as long as without self-engulfment. "
    "\"Fresh solution B reacts completely in the plug flow reactor\" (II p. 97) therefore asks for a long reactor in these cases. "
    "At that $a$ and $Z_0$ the $X_S$ of the semi-batch reactor with the plug flow zone is <<v:.2f>> times (with 20 parts, as printed; more with 400) that of the steady tank at the same $a$, $F$ and $\\overline{\\mathrm{Da}}$, "
    "and II p. 98 says that $X_S$ \"can rise rapidly above the value corresponding to true semi-batch operation with slow feeding\": the ranking of R6 is for the slowly fed reactor.",
    v=B["c17_vs_tank"], k=B["c17_short"], s=B["c17_supply"], t=B["c17_T"], r=B["c17_ratio"], w0=_w20[0], w1=_w20[1])

# %% [markdown]
# ### R8. Added R, and two parallel reactions

# %%
_e = [M.selectivity(M.feed_march(10, 0.105, 1e-6 * 11, 100, R0=R)[-1], R0=R * 0.105 * 10 / 11)[0] for R in (0.0, 1.0, 5.0)]
_p4 = TAB[(TAB.source == "II Table 4") & (TAB.a == "10") & (TAB.Da_bar == "0.001")].set_index("R0_A0").value.astype(float)
say("**Added R (II Table 4).** For $\\mathrm{Da}\\to0$ adding $R_0$ mol of R per mol of A multiplies $X_S$ by $1 + R_0/A_0$: at $\\overline{\\mathrm{Da}} = 10^{-6}$, $a = 10$ and 100 parts the factors for 1 and 5 mol are <<a:.4f>> and <<b:.4f>>. "
    "At $10^{-3}$ the printed entries give <<c:.2f>> and <<d:.2f>>. For this $\\overline{\\mathrm{Da}}$ the authors say that 5 mol of R per mol of A at $a = 10$, or 1 to 5 mol at $a = 50$, lifts $X_S$ \"to the level where it can be reasonably measured\" (II p. 99). With 1 mol at $a = 10$ their entry is <<e1:g>>, under the 1 % below which they say that $X_S$ cannot be determined accurately (II p. 98).", a=_e[1] / _e[0], b=_e[2] / _e[0], c=_p4["1"] / _p4["0"], d=_p4["5"] / _p4["0"], e1=_p4["1"])
assert _p4["1"] < 0.01 <= _p4["5"], "the 1 % of II p. 98"
_p450 = TAB[(TAB.source == "II Table 4") & (TAB.a == "50") & (TAB.Da_bar == "0.001")].set_index("R0_A0").value.astype(float)
_t5 = TAB[TAB.source == "II Table 5"]
fig, ax = plt.subplots(figsize=(6.2, 3.8))
for a, c in ((10, "C0"), (50, "C1")):
    q = _t5[_t5.a == str(a)]
    _D = q.Da_bar.astype(float)
    ax.semilogx(_D, [M.yield_q(a, D) for D in _D], "-", color=c, label=f"a = {a}, many parts")
    ax.semilogx(_D, q.value.astype(float), "o", color=c, mfc="none", label=f"a = {a}, printed, 100 parts")
ax.axhline(0.5, color="k", ls=":")
ax.set(xlabel="Da-bar", ylabel="$X_Q$", title="II Table 5: yield of Q")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
say("**Volume ratio.** \"The effect of a is rather weak\" (II p. 100) is said beside a fivefold rise of $c_{A0}$ (from $a = 10$ to 50 at constant $aF$): \"Because of the mixing limitation of the reaction rate, whose extent depends on "
    "Da-bar, the Q-forming reaction is accelerated by less than a factor of 5.\" From $a = 10$ to 50 at the same $\\overline{\\mathrm{Da}}$ the yield $X_Q$ rises by a factor of <<r:.4f>> at $\\overline{\\mathrm{Da}}$ = 0.005 "
    "(the limit for Da to 0 is <<l:.4f>>), far below 5, so the effect of $a$ on the yield is weak against that factor (the authors' factor is for the reaction rate, which the page does not compute). The authors also say that a higher volume ratio raises $X_S$ at a given turbulence intensity and stoichiometric ratio (II p. 99, \"a further way of increasing $X_S$\"); their entries without added R, recomputed in R3, show it: <<x1:g>> at $a = 10$ and <<x5:g>> at $a = 50$ ($\\overline{\\mathrm{Da}}$ = 0.001). The factor of $X_Q$ falls to 1.1 at "
    "$\\overline{\\mathrm{Da}}$ = <<d:.3f>> (one crossing between 0.03 and 10), and the largest ratio from 0.5 up is <<h:.3f>>. The mark of 1.5 in the claim is the page's, not the paper's.\n\n"
    "**Segregated limit.** $0.5 - X_Q$ at $a = 10$ is <<g1:.5f>>, <<g2:.5f>> and <<g3:.5f>> at $\\overline{\\mathrm{Da}}$ = $10^2$, $10^3$ and $10^4$. The local exponent over the last decade is <<e:.4f>>: the approach goes as $\\mathrm{Da}^{-1/2}$.",
    r=B["c18_ratio"], l=B["c18_limit"], h=max(M.yield_q(50, float(D)) / M.yield_q(10, float(D)) for D in _t5.Da_bar if float(D) >= 0.5), d=B["c18_da"], g1=B["q_gaps"][0], g2=B["q_gaps"][1], g3=B["q_gaps"][2], e=B["c19_slope"], x1=_p4["0"], x5=_p450["0"])

# %% [markdown]
# ### R9. "A and B will not coexist"

# %%
_f7 = [M.semibatch_finite_k1(a, F, D, 20, cb_end=1e-7)[0] for _, a, F, D in M.PROBLEM1]
_rows = "\n".join(f"| ({l}) a = {a}, Da-bar = {D:g} | {i[0]:.5f} | {f[0]:.5f} | {d:.5f} |"
                  for (l, a, F, D), i, f, d in zip(M.PROBLEM1, B["instant"], B["finite"], B["finite_shift"]))
say("Part II assumes that $k_{1p} + k_{1o}$ is so high that \"A and B will not coexist\" (p. 93). With its own four rate constants and five species the assumption can be tested (problem 1, 20 parts):\n\n"
    "| case | $X_S$, instantaneous | $X_S$, printed constants | shift |\n|---|---|---|---|\n" + _rows + "\n\n"
    "The shift is <<a:.5f>> to <<b:.5f>>: below the analytical error of 0.004, but it changes the third decimal that Part II prints. The CHOSEN end of a part, $C_B = 10^{-9}$, does not matter: $10^{-7}$ gives the same $X_S$ to better than $10^{-5}$ (here <<c:.0e>>).\n\n"
    "In case (a) the last zone of a part reaches <<z1:.2f>> times the reactor contents at that end, so I eq. 29 has a negative weight there; $X_S$ does not depend on it (the $10^{-7}$ end above). "
    "The same happens, much more, for one pair A + B → R, R + B → S with $k_1/k_2$ = 200 ($a = 10$, $F = 0.105$, $\\overline{\\mathrm{Da}}$ = 0.1, 20 parts): the largest zone is <<z2:.1f>> times the contents (Reuse).\n\n"
    "Part I made the same test in its pH model: $X_S$ is <<t1>>, <<t2>> and <<t3>> at $k_1/k_2$ = 4000, 8000 and infinity (I Table 7, read from the page image, the row $\\overline{\\mathrm{Da}}$ = 0.01358; the row 0.1358 gives 0.2653, 0.2645 and 0.2635, the same shift), a decrease it calls \"not measurable\" (p. 90). "
    "Here $(k_{1p} + k_{1o})/k_{2o}$ is <<q:.0f>> and the shift has the same sign and size.",
    a=B["c20_min"], b=B["c20_max"], c=max(abs(p - q[0]) for p, q in zip(_f7, B["finite"])),
    t1="0.0419", t2="0.0412", t3="0.0401", q=(M.K1P + M.K1O) / M.K2O,
    z1=M.semibatch_finite_k1(10, 0.105, 0.026, 20, zone_ratio=True)[2],
    z2=M.semibatch_finite_k1(10, 0.105, 0.1, 20, rates=(200.0, 0.0, 0.0), zone_ratio=True)[2])
assert M.semibatch_finite_k1(10, 0.105, 0.026, 20, rates=(M.K1P / M.K2O, M.K1O / M.K2O, M.K2P / M.K2O)) == M.semibatch_finite_k1(10, 0.105, 0.026, 20)


def finite_k1(a, F, Da_bar, k, parts=20, **kw):
    """(X_S, S_T, largest zone over the contents) with ``parts`` feed parts, or None when the function stops.

    ``k`` is k1/k2 of one pair; None takes the four couplings with the printed constants.
    """
    try:
        return M.semibatch_finite_k1(a, F, Da_bar, parts, rates=None if k is None else (k, 0.0, 0.0), zone_ratio=True, **kw)
    except RuntimeError:
        return None


# (a, F, Da-bar), a k1/k2 with a value, a k1/k2 with a stop
_lim = [((10, 0.105, 0.1), 100, 80), ((20, 0.06, 0.02), 500, 200), ((10, 0.105, 0.001), 20000, 10000)]
_hi = [finite_k1(*q_, hi_) for q_, hi_, _ in _lim]
assert all(_hi) and not any(finite_k1(*q_, lo_) for q_, _, lo_ in _lim), "the limits stated here and in Reuse"
assert min(h_[2] for h_ in _hi) > 1, "the zone ratio passes 1 before the function stops"
assert finite_k1(10, 0.105, 10, 0.5), "a value although the first reaction is the slower one"
_four = [(10, 0.105), (50, 0.021)]
assert all(finite_k1(*q_, 0.005, None) and not finite_k1(*q_, 0.001, None) for q_ in _four), "the four couplings"
_way = [(*q_, lo_) for q_, _, lo_ in _lim] + [(*q_, 0.001, None) for q_ in _four]
_w6, _w5 = ([finite_k1(*c_, cb_end=e_) for c_ in _way] for e_ in (1e-6, 1e-5))
assert all(_w6) and max(abs(p[0] - q[0]) for p, q in zip(_w6, _w5)) < 1e-4, "cb_end = 1e-6 gives a value that 1e-5 repeats"
assert finite_k1(10, 0.105, 0.1, 20, cb_end=1e-6) is None, "cb_end = 1e-6 has a limit too"
assert finite_k1(10, 0.2, 0.1, 40), "a larger excess of A (aF = 2) moves the limit down"
_h6, _h5 = (finite_k1(10, 0.105, 0.001, None, parts=100, cb_end=e_) for e_ in (1e-6, 1e-5))
assert _h6 is None and _h5, "with 100 parts the four couplings need cb_end = 1e-5"
print("largest k1/k2 tried that stops, one pair, 20 parts, C_B = 1e-9 at the end of a part; X_S with cb_end = 1e-6:")
for (q_, hi_, lo_), h_, w_ in zip(_lim, _hi, _w6):
    print(f"  a = {q_[0]}, F = {q_[1]:g}, Da-bar = {q_[2]:g}: stops at {lo_} (product with Da-bar {lo_ * q_[2]:.0f}; X_S = {w_[0]:.4f}), "
          f"value at {hi_} (product {hi_ * q_[2]:.0f}; largest zone {h_[2]:.0f} times the contents)")
say("**Limit of the function.** `semibatch_finite_k1` stops with \"B is not used up\" when the first reaction is too slow against engulfment. The measure is $k_1/k_2$ times $\\overline{\\mathrm{Da}}$, not $k_1/k_2$ alone, and the limit falls when A is in larger excess: "
    "at $a = 10$ and $F = 0.105$ it stops for $k_1/k_2$ = 10 000 at $\\overline{\\mathrm{Da}}$ = 0.001, and returns a value for 0.5 at $\\overline{\\mathrm{Da}}$ = 10; at $\\overline{\\mathrm{Da}}$ = 0.1 it stops for 80 at $aF$ = 1.05 and returns a value for 40 at $aF$ = 2. The four couplings with the printed constants "
    "stop at $\\overline{\\mathrm{Da}}$ = 0.001 and give a value at 0.005 (both volume ratios). An earlier end of the part, `cb_end=1e-6`, returns a value in all these cases (20 parts), and $10^{-5}$ gives the same $X_S$ to better than $10^{-4}$; "
    "it has a limit too ($k_1/k_2$ = 20 at $a = 10$, $F = 0.105$, $\\overline{\\mathrm{Da}}$ = 0.1 still stops, and so do the four couplings at $a = 10$, $\\overline{\\mathrm{Da}}$ = 0.001 with 100 parts).")
assert min(B["finite_shift"]) > 0, "finite k1 raises X_S, as the decrease with k1 in I Table 7"
assert max(abs(p - q[0]) for p, q in zip(_f7, B["finite"])) < 1e-5

# %% [markdown]
# ### R10. The E model beside the EDD model (printed values only)

# %%
_p = EDD.pivot(index="Sc", columns="model", values="X_S")
_p = _p.loc[sorted(_p.index, key=int)]
print("I Table 4 (pH model, M = 100, sigma = 20), printed:   Sc     EDD       E     E/EDD - 1")
for sc, r in _p.iterrows():
    print(f"{'':52s}{sc:>5s}  {r.EDD}  {r.E}   {float(r.E) / float(r.EDD) - 1:8.4f}")
say("These values are quoted. The page computes neither column, because the pH constants and the EDD layer velocity are not printed. Part I puts the E values at Sc = 4000 and 8000 in parentheses and calls them inaccurate (p. 90). "
    "The printed equations alone do not show why the limit is near 4000: the diffusion time over the first half-thickness, $\\delta_0^2/D$, over the vortex lifetime is Sc/48 (I eqs. 10, 14, 15), or <<r:.1f>> at Sc = 1000, so the argument needs the "
    "thinning of the layers by $u(x,t)$.", r=1000 / 48)

# %% [markdown]
# ## Validation
#
# What each check compares, and what the two sides share:
#
# | check | routes | shared |
# |---|---|---|
# | zone volume (R2) | integration in $U$; Kummer closed form | the equations of one part |
# | limit of many parts (R4) | feed equation; extrapolated march | the feed part |
# | steady tank (R5) | scalar root; march with three values of $\sigma$ | the feed part |
# | four reactions (R5) | `newton`; march | the feed part |
# | slow reaction (R6) | solver; closed-form slopes | nothing of the numerics |
# | check table | the page; a script that integrates in $T$ with an event | the equations of the papers |
#
# In the check table the zone volumes are Kummer values, the limits are extrapolated marches, and the steady tanks are fixed points. Its rows for
# $E$, the groups and the slopes repeat the page's formulas, and guard the transcription only. Its finite-$k_1$ rows solve the same five equations with another integrator.
# None of these checks tests the model against an experiment.

# %% [markdown]
# ### Claims and break table
#
# Each claim below is registered with its check. The break table injects one defect or one competing reading at
# a time and shows which claims fail.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
B.update(c1_total=len(TAB), c1_not_computed=sum(NOT_COMPUTED.values()), c14_total=len(M.SCAN))
SPEC = [  # (name, kind, options)
    ("c0_rate", "value", V(1e-6)),
    ("c1_total", "exact", dict(structural=True, note="rows of the data file; no defect of the model can move it")),
    ("c1_not_computed", "exact", dict(structural=True, note="entries of I Tables 1 and 3 to 7, counted, not computed")),
    ("c1_within_unit", "exact", dict(margin=B["c1_margin"], min_margin=0.02, note="of 130, within 2 half units; margin in half units")),
    ("c1_rounded", "exact", dict(note="of 130, within 1 half unit; two entries sit on the edge")),
    ("c2_slip", "bound", dict(min=5.0, basis=CH, note="half units from the printed 0.1449")),
    ("c2_slip_value", "value", V(1e-3)),
    ("c2_next", "bound", dict(max=2.0, basis=CH, note="next largest miss among X_S, X_SS and X_Q, half units")),
    ("c3_xss", "exact", dict(margin=B["c3_margin"], min_margin=0.1, note="of 5 X_SS entries, round to the print")),
    ("c4_table3", "exact", dict(margin=B["c4_margin"], min_margin=0.1, note="of 15 entries of II Table 3, within one unit")),
    ("c5_dabar", "bound", dict(min=0.13575, max=0.13585, basis=CH, note="rounds to 0.1358")),
    ("c5_xs", "bound", dict(min=0.33005, max=0.33015, basis=CH, note="rounds to 0.3301")),
    ("c6_gap", "bound", dict(max=1e-7, basis="tolerance", note="zone volume, integration against Kummer, 5 parts")),
    ("id_balance", "bound", dict(max=1e-7, basis="identity", structural=True, note="s = 1 - A (v - 1)")),
    ("c7_gap", "bound", dict(max=5e-4, basis="theory", note="X_S over its small-Da slope at 1e-5, minus 1")),
    ("c7_order_dev", "bound", dict(max=0.01, basis="theory", note="order of that gap in Da, largest distance from 1 in 6 cases")),
    ("c7_q_gap", "bound", dict(max=5e-4, basis="theory", note="the same gap for X_Q, a = 10 and 50")),
    ("c8_order_min", "bound", dict(min=0.98, max=1.02, basis="theory", note="self-convergence order in 1/sigma, 100-200-400")),
    ("c8_order_max", "bound", dict(min=0.98, max=1.02, basis="theory", note="the same, largest of 3 cases")),
    ("c8_noise", "bound", dict(max=1e-3, basis="tolerance", note="tolerance effect over the finest difference")),
    ("c9_gap", "bound", dict(max=1e-7, basis="tolerance", note="feed equation against the extrapolated march")),
    ("c10_value_a10", "value", V(1e-4)),
    ("c10_value_a50", "value", V(1e-4)),
    ("c10_gap100_a10", "value", V(1e-4)),
    ("c11_error_100", "bound", dict(min=5e-4, basis=CH, note="a = 50, Da-bar 0.1358, 100 parts")),
    ("c11_error_200", "bound", dict(max=5e-4, basis=CH, note="the same, 200 parts")),
    ("c12_gap", "bound", dict(max=1e-7, basis="tolerance", note="march at 25 tau with 5, 20, 100 parts against the root")),
    ("c13_gap_xs", "bound", dict(max=1e-7, basis="tolerance", note="newton against the march, X_S")),
    ("c13_gap_st", "bound", dict(max=1e-7, basis="tolerance", note="newton against the march, S_T")),
    ("c13_xs", "value", V(1e-6)),
    ("c13_st", "value", V(1e-6)),
    ("c14_total", "exact", dict(structural=True, note="size of the CHOSEN grid")),
    ("c14_tank_batch", "exact", dict(margin=B["c14_margin_tank"], min_margin=1e-5, note="of 133 conditions; margin in the ratio")),
    ("c14_batch_semi", "exact", dict(margin=B["c14_margin_batch"], min_margin=1e-4, note="of 133 conditions; margin in the ratio")),
    ("c14_both", "exact", dict(margin=min(B["c14_margin_tank"], B["c14_margin_batch"]), min_margin=1e-5, note="the smaller of the two counts; margin in the ratio")),
    ("c14_ratio_tank", "value", V(1e-6)),
    ("c14_ratio_batch", "value", V(1e-6)),
    ("c15_factor", "bound", dict(min=1.2, basis=CH, note="smallest of the 4 cases of II Table 2")),
    ("c15_value", "value", V(1e-5)),
    ("c16_fraction", "bound", dict(max=0.01, basis=CH, note="largest zone fraction of the tank at tau = 1000/E")),
    ("c16_value", "value", V(1e-5)),
    ("c17_ratio", "bound", dict(min=10.0, basis=CH, note="time for 99 % of B, Z0 = 0.0148 over 0, a = 17.5")),
    ("c17_value", "value", V(1e-3)),
    ("c17_gap400", "bound", dict(min=0.01, basis=CH, note="X_S with 400 parts minus 20, plug flow zone, a = 17.5, Z0 = 0.0148")),
    ("c17_gap400_value", "value", V(1e-3)),
    ("c17_vs_tank", "bound", dict(min=1.0, basis=CH, note="X_S of the semi-batch reactor with the plug flow zone over the steady tank, same a, F, Da-bar")),
    ("c17_vs_tank_value", "value", V(1e-3)),
    ("c17_short", "exact", dict(margin=B["c17_margin"], min_margin=0.003, note="of 20 parts, less A than B; margin in A/B")),
    ("c18_ratio", "bound", dict(min=1.5, basis=CH, note="X_Q at a = 50 over a = 10, Da-bar 0.005")),
    ("c18_value", "value", V(1e-5)),
    ("c18_limit", "value", V(1e-6)),
    ("c18_da", "value", V(1e-4)),
    ("c19_slope", "bound", dict(min=-0.51, max=-0.49, basis="theory", note="exponent -1/2")),
    ("c20_min", "bound", dict(min=5e-4, max=4e-3, basis=CH, note="shift of X_S by finite k1, smallest of 3")),
    ("c20_max", "bound", dict(min=5e-4, max=4e-3, basis=CH, note="the same, largest")),
    ("c20_max_value", "value", V(1e-3)),
]
COPY = {"c2_slip_value": "c2_slip", "c10_value_a10": "c10_error_a10", "c10_value_a50": "c10_error_a50", "c15_value": "c15_factor",
        "c16_value": "c16_fraction", "c17_value": "c17_ratio", "c17_gap400_value": "c17_gap400", "c17_vs_tank_value": "c17_vs_tank", "c18_value": "c18_ratio", "c20_max_value": "c20_max"}


def derive(R):
    """Claim values from a result dictionary; a verdict and its value share one source."""
    return {**R, **{k: R[s] for k, s in COPY.items() if s in R}}


D0 = derive(B)
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(D0[name]), **opt)
    else:
        getattr(claims, kind)(name, float(D0[name]), **opt)
for lit_, name_ in (("126", "c1_within_unit"), ("130", "c1_total"), ("0.0045", "c10_value_a10"), ("0.017", "c17_gap400_value"), ("133", "c14_both")):
    assert claims.says(lit_, name_), name_            # the numbers of the opening

# %%
C0 = M.C0
ROWS = [  # (label, configuration, studies rerun)
    ("vortex lifetime 10 instead of 12", replace(C0, lifetime=10.0), ("rate",)),
    ("F = 0.105 at a = 50 in II Table 2 (its footnote)", replace(C0, f_table2_a50=0.105), ("printed",)),
    ("the entry 0.1449 read as 0.1445", replace(C0, entry_1449="0.1445"), ("printed",)),
    ("X_SS with the printed Da-bar (on k2o)", replace(C0, da_xss="k2o"), ("printed",)),
    ("II Table 3: a part stopped at C_B = 1e-4", replace(C0, uend_t3=1e-4), ("printed",)),
    ("R0 of II eq. 43 not diluted", replace(C0, r0_rule="undiluted"), ("printed",)),
    ("M = 50 for Da-bar 0.1358 (I p. 88)", replace(C0, p88_M=50.0), ("rate",)),
    ("closed form only: Da B for Da (1 + B)", replace(C0, kummer_drop=1.0), ("part",)),
    ("small-Da slopes without the term 2A", replace(C0, two_a=0.0), ("slopes",)),
    ("feed marched by the midpoint rule", replace(C0, midpoint=True), ("order",)),
    ("integration tolerance 1e-3 in the order study", replace(C0, march_rtol=1e-3), ("order",)),
    ("feed volume left out of the feed equation", replace(C0, dilute=False), ("order",)),
    ("50 parts instead of 20, a = 10", replace(C0, parts=50, parts_a=(10,)), ("parts",)),
    ("10 parts instead of 20, a = 50", replace(C0, parts=10, parts_a=(50,)), ("parts",)),
    ("sensitivity: 200 parts as the reference of the gap, a = 10", replace(C0, parts_ref=200, parts_a=(10,)), ("parts",)),
    ("three figures judged at Da-bar 0.01358", replace(C0, da_c11=0.01358), ("hundred",)),
    ("three figures judged at 50 and 100 parts", replace(C0, parts_c11=(50, 100)), ("hundred",)),
    ("stirred tank: a' left out of (phi - a' - e^T)", replace(C0, drop_feed=True), ("tank",)),
    ("newton route only: beta3 = 1", replace(C0, newton_beta3=1.0), ("tank",)),
    ("residence time 500/E", replace(C0, tau_E=500.0), ("tank",)),
    ("scan: batch without self-engulfment", replace(C0, batch_switch=0.0), ("ranking",)),
    ("scan: tank zones fed with fresh A", replace(C0, tank_backmixed=False), ("ranking",)),
    ("batch with a tenth of Z0", replace(C0, z0_factor=0.1), ("self",)),
    ("plug flow zone with Z0 = 0.0074", replace(C0, z0_short=0.0074), ("plug",)),
    ("plug flow zone: 100 parts instead of 20 against 400", replace(C0, plug_parts=100), ("plug",)),
    ("a = 20 instead of 50 for X_Q", replace(C0, a_high=20.0), ("parallel",)),
    ("loss of C second order in A", replace(C0, loss_power=2), ("parallel",)),
    ("k1 a tenth of the printed value", replace(C0, k1_factor=0.1), ("finite",)),
    ("k1 ten times the printed value", replace(C0, k1_factor=10.0), ("finite",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = derive(M.run(cfg, only, TAB))
    for name, kind, opt in SPEC:
        if name in Db:
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _s
_bv = {(r_, m_): x_ for r_, m_, x_, _ in BREAK}
assert _bv["scan: batch without self-engulfment", "c14_batch_semi"] == 0, "the first cause in R6"
assert _bv["scan: tank zones fed with fresh A", "c14_tank_batch"] == 0, "the second cause in R6"

# %%
print(f"{'injected defect or competing reading':<50} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<50} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; the others are structural: {', '.join(_open)}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That the E model agrees with experiment, or that it equals the EDD model: neither can be tested with what is printed. That 20 parts are
# wrong for the steady tank, or at $a = 50$ with an error of 0.004. That 0.1449 is proved a misprint, or that the authors' runs were inaccurate: their entries come back for the $\sigma$ they
# state, except the four listed in R3. That the ranking holds outside the scan, for $F$ near 1 or with B in excess. That the bounds of `A2.8` bracket these results: that page has one premixed feed.

# %% [markdown]
# ## What pymrm adds
#
# Nothing to the physics: **this is a scipy page.** The feed part, the feed march and the limit of many parts are `scipy` integrations and the closed form is `mpmath`. pymrm supplies `newton` with
# `NumJac` for the steady tank with four reactions, which replaces a march over many residence times, and the checks `observed_orders` and `find_roots`. The diffusion equation
# of the older EDD model is where pymrm's operators would matter, and its layer velocity and conditions are not printed in these papers.
#
# The page itself adds the closed form of one part, the sigma-free limit, the slopes for a slow second reaction and the scan of the ranking. We did not find them stated in the two papers. The test with finite $k_1$ extends the one Part I makes in its pH model (R9).

# %% [markdown]
# ## Reuse
#
# - **Use the sigma-free limit** (`limit(a, F, Da_bar)`) for a slow feed. A finite $\sigma$ (`semibatch`) can stand for the feed time over the bulk mixing time (I eq. 30), but not for a fast feed: it leaves out self-engulfment, so few parts give a lower $X_S$, while all B at once gives a higher one (`batch`). Part II calls one part without self-engulfment "physically unrealistic" (p. 96).
# - **A steady stirred tank needs no march:** `tank_steady` for two reactions, `tank_steady_newton` for four.
# - **From a stirred vessel to Da:** $E = 0.05776(\varepsilon/\nu)^{1/2}$ with the dissipation rate where the feed reacts ("in the reaction zone", II p. 98), then $\overline{\mathrm{Da}} = k_2c_{B0}/[E(1+a)]$. That is the value at the feed point only if a part is used up close to it: in the five parts of R2 it lasts about 2 to 5 times $1/E$. For the four couplings (`tank_steady_newton`, `semibatch` and `limit` with `scheme=M.FOUR`, and `semibatch_finite_k1` without `rates`) put $k_{2o}$ in place of $k_2$ (II p. 94).
# - **Other fast-slow pairs:** `limit`, `semibatch`, `batch` and `tank_steady` take any pair A + B → R (instantaneous), R + B → S with second-order rates. `yield_q` holds only for $c_{B0} = c_{C0}$ and one mole of A fed per mole of B and of C (II eqs. 63 and 64). `semibatch_finite_k1` computes the four couplings of the papers; for one pair with your own rate constants call it with `rates=(k1/k2, 0, 0)` and $\overline{\mathrm{Da}}$ on $k_2$. The function stops with "B is not used up" when $k_1/k_2$ times $\overline{\mathrm{Da}}$ (the first reaction against engulfment) is too small; $k_1/k_2$ alone does not decide, and the limit falls when A is in larger excess (R9). With 20 parts, $a = 10$ and $F = 0.105$ it stops for $k_1/k_2$ = 80 at $\overline{\mathrm{Da}}$ = 0.1 and for 10 000 at $\overline{\mathrm{Da}}$ = 0.001, and returns a value for 100 and for 20 000; the four couplings with the printed constants stop at $\overline{\mathrm{Da}}$ = 0.001. In these cases, with 20 parts, `cb_end=1e-6` returns a value; the four couplings at $a = 10$ and $\overline{\mathrm{Da}}$ = 0.001 with 100 parts need `1e-5`. Repeat a value with a second end: equal values show that $X_S$ does not depend on the end chosen (R9), not that zones larger than the reactor contents have no effect. `zone_ratio=True` also returns the largest zone over the reactor contents. Above 1, I eq. 29 has a negative weight. The function can stop only after the ratio has passed 1 in an earlier part, so the ratio warns of the stop; it does not say that $X_S$ is wrong.
# - **Stay inside the papers' conditions:** Sc ≪ 4000, $F$ ≪ 1, A not short of the B fed, B fed slowly against bulk mixing and against the vortex lifetime (I p. 87, II p. 96), and for the tank a residence time above $1000/E$ (II p. 97). The page does not test the first two, nor that the feed is slow.
# - **Related pages:** `A2.8` (bounds on conversion for one premixed feed), `A2.4` (tanks in series) and `A2.1` (axial dispersion and its boundary conditions).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

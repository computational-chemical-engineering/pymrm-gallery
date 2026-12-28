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
# title: "Franckaerts and Froment (1964): ethanol dehydrogenation, and the gas constant the paper does not print"
# description: "The dual-site rate equation for ethanol dehydrogenation over a copper-cobalt-chromia catalyst: its printed Arrhenius lines lie closer to the paper's own tables with a gas constant of 2.00 cal/(mol K), which the paper does not state, than with the usual 1.987. A plug-flow reactor recalculates 29 printed conversions, and the constants are restated as E over the gas constant."
# categories: [sec:C, struct:S2, tier:T2, data:tier2]
# date: 2026-12-23
# ---
#
# # Franckaerts and Froment (1964): ethanol dehydrogenation, and the gas constant the paper does not print
#
# **Catalog ID:** `C2.19` · **Structures:** `S2` · **Tier:** T2
#
# **The Arrhenius equations that Franckaerts and Froment (1964) give for ethanol dehydrogenation, with energies in cal/mol
# and no gas constant, belong with 2.00 cal/(mol K), not the usual 1.987, which makes the rate constant $k$ 9 to 10 % too low.**
# All 11 lines lie closer to their own tables with 2.00,
# though their slopes alone fit 1.987 better. With 2.00 and the paper's final equations (eq. 16), the 29 conversions at 275 °C
# in Froment's textbook come out 2.6 % low on average, with 1.987 7.8 % low. The constants
# rest on azeotropic ethanol-water feed at 1 to 10 atm and 225 to 285 °C, and on four feeds with acetaldehyde at 1 and 3 atm.
#
# - **Use.** If you use these constants, take $E/R_g$ from the section "The constants without a gas constant".
# - **The paper's Table 6.** For the azeotropic feed the mean deviation of the initial rates (rebuilt from Table 1 or read
#   from Figs. 4 and 5) is 7.1 to 8.1 % with 2.00, against the 15.8 % that the paper prints without naming the feeds; if that
#   figure is for the same feed, a smaller constant in that one calculation would explain the difference, and so would other
#   causes. Over the averaging rules tried it is 7.1 to 9.0 %, and the printed column is matched best with a constant below 1.99
#   (1.98 for eq. (16) as printed). If the column also holds mixed feeds, for which only model values exist, the deviation with
#   2.00 is 11.9 to 14.0 % if they carry half of the weight, and no constant matches as well. The paper also prints a deviation
#   for all rates (mean 21.8 %). This page does not test it: the paper does not print those rates.
# - **Lines that still miss.** With 2.00, 3 of the lines still miss the mean of their tables by more than rounding allows.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.28.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.19-franckaerts-froment-ethanol-dehydrogenation"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_convflux_upwind, construct_div, NumJac, newton, compute_boundary_values,
# checks.check_jacobian, checks.observed_orders, checks.find_roots. scipy: regressions, refits, bounded searches.
import contextlib
import io
import math
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``, the claim values when a name is not given."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name] if name in v else D0[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


# %% [markdown]
# ## Background
#
# Ethanol dehydrogenates to acetaldehyde and hydrogen over a copper-cobalt-chromia catalyst. Franckaerts and
# Froment measured the kinetics in an integral flow reactor between 225 and 285 °C and 1 and 10 atm. They chose the
# rate equation from initial rates, fitted its constants temperature by temperature, and summarised them in four
# Arrhenius equations, eq. (16). That equation is what a later user takes from the paper.
#
# To use $k = A\,e^{-E/R_gT}$ with $E$ in cal/mol one needs $R_g$. The paper gives no value, and in its notation list
# (p. 818) R stands for acetaldehyde. Here $E/R_gT$ is about 15, so one per cent in $R_g$ is about 15 per cent in $k$.
# The page asks which constant belongs to the printed lines, what it does to the paper's own measure of
# quality (Table 6), and what it does to the conversion of a reactor.
#
# `C2.5` (Vanden Bussche and Froment) also infers a gas constant, from printed tables of simulations.

# %% [markdown]
# ## The published model
#
# **Reaction (eq. 2, p. 809).** $\mathrm{C_2H_5OH \rightleftharpoons CH_3CHO + H_2}$. Subscripts A, R, S, W are
# ethanol, acetaldehyde, hydrogen and water.
#
# **"Pure" feed (eq. 3, p. 811)**, the ethanol-water azeotrope, with $x$ the conversion of ethanol and $p_t$ in atm:
#
# $$p_A = \frac{1-x}{1.155+x}\,p_t, \qquad p_R = p_S = \frac{x}{1.155+x}\,p_t, \qquad p_W = \frac{0.155}{1.155+x}\,p_t$$
#
# **Rate (eqs. 4 and 5, p. 811)**, surface reaction on two sites, in mol/(h g). The water term of eq. (5) is left out,
# as in every printed constant except those of Table 3:
#
# $$r_{A0} = \frac{k K_A\,p_{A0}}{(1+K_A p_{A0})^2}, \qquad
#   r = \frac{k K_A\,(p_A - p_R p_S/K)}{(1 + K_A p_A + K_R p_R + K_S p_S)^2}$$
#
# In pure feed $p_R = p_S$, so only $K_R + K_S$ acts.
#
# **Regression (eqs. 6, 7 and 11, pp. 812 and 813).** $y = \sqrt{(p_A - p_Rp_S/K)/r}$ is linear in the pressures. For initial
# rates $y = a + b\,p_{A0}$, $k = 1/(ab)$ and $K_A = b/a$. Tables 1 (initial rates), 2 (pure feed), 4 (initial
# rates with mixed feeds) and 5 (all data) print the constants with 95 % limits.
#
# **Arrhenius lines.** Eleven lines of the form $\ln c = E'/(R_gT) + I$, two to four per table. Those of Table 5 are
# eq. (16) (p. 815):
#
# | | $k$, mol/(h g) | $K_A$, 1/atm | $K_R$, 1/atm | $K_S$, 1/atm |
# |---|---|---|---|---|
# | $E'$, cal/mol | $-16310$ | $5890$ | $11070$ | $6850$ |
# | $I$ | $16.25$ | $-6.40$ | $-9.40$ | $-7.18$ |
#
# **Reactor.** Isothermal plug flow, $dx/d(W/F_{A0}) = r(x)$ with $x = 0$ at the inlet. The paper calls it "the
# integrated rate equation" (p. 817) and draws three curves with it in Fig. 7.

# %% [markdown]
# ## Parameters and assumptions
#
# From the paper: feeds, pressures, rate equation, tables and lines; $W$ is the mass of unreduced catalyst (p. 818),
# so $k$ is per gram of unreduced catalyst; no pellet diffusion limitation ("negligible",
# p. 809); fouling neglected (p. 809). From the textbook of Froment, De Wilde and Bischoff (2011): 29 conversions
# and $K$ = 0.589 atm at 275 °C (pp. 146-147).
#
# **CHOSEN by the page:**
#
# 1. $T = t + 273.16$ K; the paper prints °C and 1/T axes.
# 2. 1.987 cal/(mol K) as the usual value of the gas constant.
# 3. $K$ is the printed 0.589 atm at 275 °C. At the other temperatures it is the line drawn in Fig. 2. The paper
#    determined $K$ experimentally (p. 809) and only plots it. The line is empirical, for 225 to 285 °C.
# 4. Table 6 is tested with pure feeds. The paper does not print its averaging rule, nor which feeds it contains.
# 5. The runs: at 275 °C the book's, at the other temperatures the plotted ones. The plotted copies are left out and scored.
# 6. The side reaction to ethyl acetate is neglected, as in the paper. It consumes two acetaldehyde per ester, and with
#    the printed $x_E = 0.0363\,x_A$ (p. 808) it removes 7.3 % of the acetaldehyde, so $p_R$ is not quite $p_S$.
# 7. The rival rate laws, the logarithmic residuals and the equal weights in the refits, the sizing example, and
#    every threshold in the claims table.

# %% [markdown]
# ## The data
#
# **PRINTED:** Tables 1, 2, 4 and 5 with the eleven lines, Table 6, the t and F values of Table 3, and problem 2.12 of
# the book. **DIGITISED** from the page scans: Figs. 2 to 7. The paper prints neither a conversion nor a rate; it refers
# to a thesis for its tables (p. 810). The initial rates of Figs. 4 and 5 are the same rates in two plots, found as
# slopes of the conversion curves (p. 811), so rates and conversions are not independent data.
#
# Three points about the book's table: its pressures are headed bar and are read as atm; row 3 prints 0.292 where 0.262
# is used (p. 136 of the book and Fig. 3 agree on 0.26); three of its runs have $W/F_{A0}$ beyond the programme
# printed in the paper (p. 810), which ends at 1.6. Each is scored below.

# %%
FILES = dict(arr="franckaerts1964-arrhenius", tab="franckaerts1964-tables-1-2-4-5", t6="franckaerts1964-table6",
             t3="franckaerts1964-table3-t-f", k2="franckaerts1964-fig2-line", k2p="franckaerts1964-fig2-points",
             f3="franckaerts1964-fig3", f4="franckaerts1964-fig4", f5="franckaerts1964-fig5", f6="franckaerts1964-fig6-lines",
             f7c="franckaerts1964-fig7-curves", f7p="franckaerts1964-fig7-points", book="froment-2011-problem-2-12")
FRAMES = {k: load_data(f + ".csv", page=PAGE) for k, f in FILES.items()}
DATA = M.Data(FRAMES)
for f in [*FILES.values(), "check_values"]:
    print(cite_data(load_meta(f + ".csv", page=PAGE)))
print({k: len(v) for k, v in FRAMES.items()}, "rows per file")
_all = DATA.t6_all
print(f"Table 6, second column (all rates): entries average {_all.mean():.1f}, printed mean {DATA.t6_all_mean:.1f}")

# %% [markdown]
# ## PyMRM implementation
#
# The unknowns are the molar flows of A, R, S and W divided by the ethanol feed, shape `(n, 4)`, on the coordinate
# $w = W/F_{A0}$:
#
# $$\frac{dF_j}{dw} = \nu_j\,r(F), \qquad \nu = (-1, 1, 1, 0), \qquad F(0) = (1, 0, 0, 0.155)$$
#
# `construct_convflux_upwind` with unit velocity and `construct_div` give the constant operator, `NumJac((n, 4))` the
# Jacobian of the reaction term, and `newton` solves all cells at once. The conversion at a face is
# $1 - F_A$ of the cell upstream. The scheme is first order; the results are extrapolated from the two finest of three
# grids. At 275 °C: $w$ from 0 to 4.54 with 454, 908 and 1816 cells. Other temperatures: 0 to 1.6 with 160, 320 and 640.
# Every $W/F_{A0}$ of the data is a face of each grid.
#
# The second route is the integral of $dx/r$ in closed form, inverted by a bracketed root search. The book prints this
# integral (pp. 134-135) for one sign of its discriminant; here the sign is the other one on every run, and the
# logarithmic branch applies.

# %%
C0 = M.Config()
_s = time.time()
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_values(DATA), page=PAGE)
TIMES["check values"] = time.time() - _s
_tab = load_data("check_values.csv", page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")
jac = M.PlugFlow(20, 1.0, 1.0, M.eq16(DATA, 275, 2.0), M.K_BOOK).jacobian_check()
print("checks.check_jacobian on the reactor:", "ok" if jac["ok"] else "FAILS", f"(here {jac['max_rel_error']:.1e})")
assert jac["ok"]
B = {}
for name in M.STUDIES:
    _s = time.time()
    B.update(M.run(C0, (name,), DATA))
    TIMES[name] = time.time() - _s
D0 = M.claim_values(B, C0)
D0.update(t6=DATA.t6_mean, t6all=DATA.t6_all_mean)
assert D0["c1_closer"] == 11 and 1.995 <= D0["c3_min"] <= D0["c3_max"] <= 2.005 and D0["c8_gap"] < 1e-4, "stop rule"
assert D0["march_gap"] < 1e-4 and D0["second_start"] < 1e-8, "refits: march or start values"

# %% [markdown]
# ## Results
#
# ### The gas constant of the printed lines
#
# A least-squares line passes through the mean of its points. With $X$ the mean of $1/T$ over the six temperatures, the
# constant that puts a printed line through its own table is
#
# $$R_g = \frac{E'X}{\overline{\ln c} - I}$$
#
# The allowance is the largest offset that rounding of $E'$, of $I$ and of the six cells can cause together. The test
# uses printed numbers only.

# %%
print("line      R_g through its table (rounding corners)   offset in ln c / allowance:  1.987    2.00")
for q in B["rows"]:
    print(f"T{q['table']} {q['c']:4s}   {q['R']:.4f}  ({q['lo']:.4f} to {q['hi']:.4f})            "
          f"          {q['usual'] / q['allow']:8.2f} {q['line'] / q['allow']:8.2f}")
print("Fig. 6 (DIGITISED), constant that puts eq. (16) on the drawn line: "
      + ", ".join(f"{c} {v:.4f}" for c, v in B["R6"].items()))
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.1))
lab = [f"Table {q['table']}, ${q['c'].replace('K_A', 'K_{A}')}$" for q in B["rows"]]
pos = np.arange(len(lab))
for key, mk, c, l in (("usual", "o", "C3", "1.987"), ("line", "s", "C0", "2.00")):
    ax[0].plot([abs(q[key]) / q["allow"] for q in B["rows"]], pos, mk, color=c, label=f"$R_g$ = {l}")
ax[0].axvline(1, color="k", lw=1)
ax[0].text(1.1, -1.2, "rounding allowance", fontsize=8)
ax[0].set(yticks=pos, yticklabels=lab, xlabel="|offset from the table mean| / allowance", ylim=(10.8, -2.2))
ax[0].legend(loc="lower right")
for q, y in zip(B["rows"], pos):
    ax[1].plot([q["lo"], q["hi"]], [y, y], color="0.6", lw=3)
ax[1].plot([q["R"] for q in B["rows"]], pos, "k|", ms=11, label="through its own table (PRINTED)")
six = {q["c"]: i for i, q in enumerate(B["rows"]) if q["table"] == "5"}
ax[1].plot([B["R6"][c] for c in six], list(six.values()), "D", color="C1", ms=5, label="line drawn in Fig. 6 (DIGITISED)")
for v, c in ((1.987, "C3"), (2.0, "C0")):
    ax[1].axvline(v, color=c, lw=1)
ax[1].set(yticks=pos, yticklabels=[], xlabel="$R_g$, cal/(mol K); bar: rounding corners", ylim=(10.8, -2.2))
ax[1].legend(loc="upper right", fontsize=8)
plt.tight_layout()
plt.show()

# %%
assert sum(q["lo"] < (C0.R_usual + C0.R_line) / 2 for q in B["rows"]) == 1   # one line has a rounding corner nearer to 1.987
say("**The lines are reproduced with 2.00.** The eleven constants average <<R_mean:.4f>> (standard error <<R_se:.4f>>, "
    "range <<R_min:.4f>> to <<R_max:.4f>>), and the lowest rounding corner of any line is <<R_corner_lo:.4f>>. All <<c1_closer:d>> of 11 "
    "lines lie closer to their table with 2.00 than with 1.987 for the printed digits; at its lowest rounding corner one line is nearer to 1.987 (midpoint <<mid:.4f>>). Within the allowance are <<c1_inside_usual:d>> of 11 with 1.987 and "
    "<<c1_inside_line:d>> of 11 with 2.00. The three that miss with 2.00 too are off by <<miss>> in $\\ln c$. For the four $k$ lines "
    "the offset at 1.987 is <<c2_min_ratio:.1f>> to <<c2_max_ratio:.1f>> times the allowance.",
    miss=", ".join(f"{abs(q['line']):.3f} (Table {q['table']}, ${q['c'].replace('_', '_')}$)" for q in B["rows"] if abs(q["line"]) > q["allow"]), mid=(C0.R_usual + C0.R_line) / 2)
say("**How the lines were made.** The paper says \"method of least squares\" of the lines of Table 1 (p. 813) and Table 5 (p. 815). Those "
    "of Tables 2 and 4 are from plots (pp. 813 and 815), where the mean need not lie on the line. The six least-squares lines alone give "
    "<<R_ls_mean:.4f>>, standard error <<R_ls_se:.4f>>. The four lines drawn in Fig. 6 need no such assumption: eq. (16) falls on "
    "them with <<c3_min:.4f>> to <<c3_max:.4f>>.")
say("**Counter-evidence: the slopes.** $E'$ over the least-squares slope of the cells is <<slope_min:.3f>> to "
    "<<slope_max:.3f>>, all below 2.00, and in root mean square closer to 1.987 (<<slope_rms_usual:.0f>> against <<slope_rms_line:.0f>> cal/mol). "
    "Within the rounding of $E'$ (10 cal/mol) and of the cells (0.01) the slopes allow 1.987 for <<slope_ok_usual:d>> of 11 lines and 2.00 for <<slope_ok_line:d>> of 11 (6 if 0 °C is taken as 273 K). "
    "The level of the lines goes with 2.00: for all <<c1_closer:d>> of 11 the line passes closer to the mean of its cells with 2.00, and Fig. 6 (DIGITISED) gives <<c3_min:.4f>> to <<c3_max:.4f>>. "
    "And what 1.987 does to $k$, <<k_low_min_pc:.1f>> to <<k_low_max_pc:.1f>> % too low from 285 to 225 °C, lies inside the 95 % limits printed for "
    "$k$ in Table 5 (<<l5a:.0f>> to <<l5b:.0f>> %).",
    k_low_min_pc=100 * D0["k_low_min"], k_low_max_pc=100 * D0["k_low_max"],
    l5a=min(100 * DATA.tab["5", "k", t][1] / DATA.tab["5", "k", t][0] for t in M.TEMPS),
    l5b=max(100 * DATA.tab["5", "k", t][1] / DATA.tab["5", "k", t][0] for t in M.TEMPS))

# %% [markdown]
# ### Table 6: the printed deviation
#
# Table 6 (p. 817) lists, for each temperature, the deviation between rates calculated from eq. (16) and
# "experimental" rates. The measured initial rates are only plotted, so three sets stand for them: eq. (4) with the
# constants of Table 1 (PRINTED numbers only), and the points of Fig. 5 and of Fig. 4 (DIGITISED). The deviation is
# $|r_{calc}/r_{meas} - 1|$, averaged over the five pressures.

# %%
T6 = B["T"]
print("mean absolute deviation, %      " + " ".join(f"{t:6d}" for t in M.TEMPS) + "    mean  rms gap to print")
print(f"{'printed, Table 6':<32}" + " ".join(f"{v:6.1f}" for v in DATA.t6) + f"  {DATA.t6_mean:6.1f}")
for s in T6.rates:
    for R in (C0.R_t6, C0.R_usual, C0.R_line):
        c = B["col"][s, R]
        print(f"{s + ', R_g = ' + format(R, '.3f'):<32}" + " ".join(f"{v:6.1f}" for v in c) + f"  {c.mean():6.1f}  {T6.gap(c):6.1f}")
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
ax[0].plot(M.TEMPS, DATA.t6, "ko-", lw=2, label="printed, Table 6")
for R, c in ((1.98, "C2"), (1.987, "C3"), (2.0, "C0")):
    ax[0].plot(M.TEMPS, B["col"]["Table 1", R], "s--", color=c, ms=4, label=f"recalculated, $R_g$ = {R:.4g}" if R != 2 else "recalculated, $R_g$ = 2.00")
ax[0].set(xlabel="temperature, °C", ylabel="mean deviation of eq. (16), %", ylim=(0, 32))
ax[0].legend(fontsize=8)
RR = np.linspace(1.95, 2.02, 141)
for s, c in (("Table 1", "k"), ("Fig. 5", "C1"), ("Fig. 4", "C4")):
    ax[1].plot(RR, [T6.gap(T6.column(R, s)) for R in RR], color=c, label=f"rates from {s}")
for v in (1.987, 2.0):
    ax[1].axvline(v, color="0.6", lw=1, ls=":", label="$R_g$ = 1.987 and 2.00" if v == 1.987 else None)
ax[1].set(xlabel="$R_g$ in eq. (16), cal/(mol K)", ylabel="rms gap to Table 6, points", ylim=(0, 25))
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %%
_g = {(q["rates"], q["norm"], q["average"]): q for q in B["readings"]}
_near = [p for p in B["pairs"] if p[0] < 2 and (p[2], p[3]) != ("5", "5") and p[1] > 1.983]
say("**For pure feeds, Table 6 is matched with a constant below 1.99 and not with 2.00.** From printed numbers alone the closest value for eq. (16) as "
    "printed is <<c15_best:.4f>>. With 1.98 the six entries come back with a root mean square gap of <<c15_gap_198:.1f>> points (1.987: "
    "<<c15_gap_1987:.1f>>; 2.00: <<c15_gap_200:.1f>>), and leaving out one temperature moves the closest value only between <<loo_lo:.4f>> and "
    "<<loo_hi:.4f>>. With the rates of Fig. 5 the mean deviation is <<c16_mean_198:.1f>> % at 1.98, against the printed <<t6:.1f>> %.")
say("**With 2.00 in eq. (16)** the mean deviation for pure feeds is <<c15_mean_200:.1f>> % (Table 1), <<c16_mean_200:.1f>> % (Fig. 5) and <<fig4_mean_200:.1f>> % (Fig. 4), "
    "against the printed <<t6:.1f>> %, whose feeds are not named. With mixed feeds carrying half of the total weight "
    "the mean deviation at 2.00 is <<mixed_mean_lo:.1f>> to <<mixed_mean_hi:.1f>> %. The paper compares its "
    "<<t6:.1f>> and <<t6all:.1f>> % with 19.4 % for codimer hydrogenation and 31.4 % for ethyl chloride (p. 817).")
say("**Counter-evidence: the averaging rule.** It is not printed. Over 18 readings (three sets of rates; divided by the measured rate, the calculated rate or "
    "their mean; mean absolute or root mean square) the closest constant is <<c17_min_R:.4f>> to <<c17_max_R:.4f>>, and 2.00 misses by <<gl:.1f>> "
    "points or more. Divided by the calculated rate, 1.987 matches better than 1.98 (Table 1: <<a:.1f>> against <<b:.1f>> points). So 1.98 is not singled out.",
    a=_g["Table 1", "calculated", "mean absolute"]["g1987"], b=_g["Table 1", "calculated", "mean absolute"]["g1980"],
    gl=np.floor(10 * D0["c17_min_gap_200"]) / 10)
assert _near
say("**Counter-evidence: other pairs of lines.** For all 16 pairs of the paper's own $k$ and $K_A$ lines, divided by either rate, 2.00 misses by "
    "<<gl:.1f>> points or more, and the closest constant stays at or under <<c17_pairs_max_R:.4f>>. But some other pairs match Table 6 about as well as eq. (16) does at "
    "1.98.",
    gl=np.floor(10 * D0["c17_pairs_min"]) / 10)
say("**Counter-evidence: other causes.** For pure feeds, Table 6 is what a $k$ about 15 % under the lines at 2.00 would give; it does not show why. At 2.00, a factor <<rival_fk_lo:.2f>> to "
    "<<rival_fk_hi:.2f>> on $k$ (gap up to <<gk:.1f>> points) or a temperature shift of <<rival_shift_lo:.1f>> to <<rival_shift_hi:.1f>> K (gap up to "
    "<<gs:.1f>>) matches Table 6 about as well as a gas constant of 1.98.",
    gk=np.ceil(10 * D0["rival_fk_gap"]) / 10, gs=np.ceil(10 * D0["rival_shift_gap"]) / 10)
say("**Counter-evidence: pure feeds are CHOSEN.** The paper's own set of initial rates in Table 4 has 10 points per temperature, mixed feeds included (p. 815), where the pure-feed set of Table 1 has 5, so the column may "
    "hold mixed feeds too. With mixed feeds carrying half of the total weight (rates rebuilt from the cells of Table 4, so model values) the mean deviation with 2.00 is <<mixed_mean_lo:.1f>> to <<mixed_mean_hi:.1f>> %, "
    "not about 8 %, and no constant matches as well: the closest is <<mixed_R_lo:.3f>> to <<mixed_R_hi:.3f>> with gaps of <<mixed_gap_lo:.1f>> to <<mixed_gap_hi:.1f>> points. "
    "Then 1.987 is ahead of 2.00 if the deviation is divided by the measured rate (<<a:.1f>> against <<b:.1f>>) and behind it if divided by the calculated rate (<<c:.1f>> against <<d:.1f>>; Fig. 5 rates).",
    a=B["mixed"][0]["g1987"], b=B["mixed"][0]["g2000"], c=B["mixed"][1]["g1987"], d=B["mixed"][1]["g2000"])
say("**The second column (<<t6all:.1f>> %) cannot be tested here.** It needs rates along the conversion curves. Rates differentiated from the 29 printed "
    "conversions in three ways give mean deviations of <<scatter_lo:.0f>> to <<scatter_hi:.0f>> % at 275 °C, depending on the way and the constant.")

# %% [markdown]
# ### The 29 printed conversions, recalculated in the reactor
#
# The paper's programme ends at $W/F_{A0}$ = 1.6 (p. 810) and three of these runs lie beyond it, so it is not known whether those three
# belong to the experiments behind the constants; this is a recalculation, not an independent test. The
# lines are the pymrm reactor on its finest grid.

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3))
for i, P in enumerate(M.P_TOTAL):
    q = DATA.conv29[DATA.conv29[:, 1] == P]
    ax[0].plot(q[:, 2], q[:, 3], "o", color=f"C{i}", ms=5, label=f"{P:g} atm")
    for R, ls in ((C0.R_line, "-"), (C0.R_usual, "--")):
        rx = M.PlugFlow(1816, 4.54, P, M.eq16(DATA, 275, R), M.K_BOOK)
        x_face = rx.solve()[0]
        keep = rx.w_f <= (4.6 if P == 1 else 1.7)
        ax[0].plot(rx.w_f[keep], x_face[keep], ls, color=f"C{i}", lw=1.2)
ax[0].plot([], [], "k-", label="$R_g$ = 2.00")
ax[0].plot([], [], "k--", label="$R_g$ = 1.987")
ax[0].set(xlabel="$W/F_{A0}$, g h/mol", ylabel="conversion of ethanol", xlim=(0, 4.7), ylim=(0, 0.66), title="275 °C; points PRINTED")
ax[0].legend(fontsize=8, ncol=2, loc="lower right")
for R, l, c, x in ((1.987, "1.987", "C3", B["x_usual"]), (2.0, "2.00", "C0", B["x_line"])):
    ax[1].plot(DATA.conv29[:, 3], 100 * (x / DATA.conv29[:, 3] - 1), "o", color=c, ms=5, label=f"275 °C, PRINTED, $R_g$ = {l}")
    y = M.recalculated(DATA, DATA.conv37, R)
    ax[1].plot(DATA.conv37[:, 3], 100 * (y / DATA.conv37[:, 3] - 1), "x", color=c, ms=5, alpha=0.7, label=f"other temperatures, DIGITISED, $R_g$ = {l}")
ax[1].axhline(0, color="k", lw=1)
ax[1].set(xlabel="measured conversion", ylabel="recalculated against measured, %", ylim=(-20, 16))
ax[1].legend(fontsize=7, loc="upper right")
plt.tight_layout()
plt.show()
print("mean and rms deviation (%), points that come out low    R_g = 1.987             R_g = 2.00")
for name, q in B["conv_table"]:
    print(f"  {name:<50} " + "    ".join(f"{100 * m:6.1f} {100 * r:5.1f} {low:3d}" for m, r, low in q))

# %%
say("**With 1.987 the 29 conversions come out <<a:.1f>> % low on average, with 2.00 <<b:.1f>> % low** (root mean square <<ra:.1f>> and <<rb:.1f>> %, a ratio of "
    "<<c5_ratio:.2f>>). <<closer29:d>> of 29 runs lie closer with 2.00. The 37 plotted runs at the other temperatures give the same picture: <<c:.1f>> and <<d:.1f>> % low; "
    "over all 66 runs <<closer66:d>> lie closer with 2.00. The table above scores each choice about the data; in each row the mean with 2.00 is nearer zero, "
    "except for the 29 runs with $K$ doubled.",
    a=100 * D0["low29_usual"], b=100 * D0["low29_line"], ra=100 * D0["c4_rms_usual"], rb=100 * D0["c4_rms_line"],
    c=-100 * D0["conv37_usual"], d=-100 * D0["conv37_line"])
_rows = dict(B["conv_table"])
assert [n for n, q in B["conv_table"] if abs(q[1][0]) >= abs(q[0][0])] == ["K x 2"]
say("**The conversions do not identify $R_g$.** With $k$ free as well, 1.987 with $k$ times <<free66_usual:.3f>> fits all 66 runs with a root mean square of "
    "<<a:.1f>> %, and 2.00 with $k$ times <<free66_line:.3f>> with <<b:.1f>> %. On the 29 runs alone 1.987 is ahead (<<c:.1f>> against <<d:.1f>> %, with factors "
    "<<free29_usual:.3f>> and <<free29_line:.3f>>). The order of the two constants on the 29 runs reverses when $K$ is <<flip_K:.2f>> times the printed value, or when $k$ is "
    "raised by <<e:.0f>> %. A refit moves $k$ by more than that: the book quotes 2.00 from a nonlinear fit of the integral data by Peterson and Lapidus (1965), where the paper has 1.66 at 250 °C "
    "(p. 110 of the book, whose table is headed 285 °C). The lines "
    "and Fig. 6 fix the constant; the conversions show its consequence.",
    a=100 * D0["free66_usual_rms"], b=100 * D0["free66_line_rms"], c=100 * D0["free29_usual_rms"], d=100 * D0["free29_line_rms"], e=100 * (D0["flip_k"] - 1))
say("**A bias remains with 2.00.** The <<n:d>> series (one temperature, one pressure) average <<a:.1f>> %, standard error <<b:.1f>> %. The lowest is the one at 285 °C, <<c:.1f>> %.",
    n=len(B["series"]), a=100 * D0["series_mean"], b=100 * D0["series_se"], c=100 * D0["series_285"])
assert min(B["series"], key=lambda s: B["series"][s][1]) == (285.0, 1.0)

# %% [markdown]
# ### The constants without a gas constant

# %%
print("eq. (16) as c = exp(I + s E/R_g / T)      E/R_g, K    kJ/mol")
for (c, v), sg in zip(B["E_over_R"].items(), "-+++"):
    print(f"  {c:4s} intercept {DATA.arr['5', c][1]:6.2f}, sign {sg}          {v:8.0f}   {B['E_kJ'][c]:7.1f}")
print("k with 1.987 against k with 2.00, and K_A, K_R, K_S likewise, %:")
for t, v in B["ratio"].items():
    print(f"  {t} C: " + " ".join(f"{100 * q:6.1f}" for q in v))
_w = M.space_time(C0.x40, 1.0, M.eq16(DATA, 275, C0.R_usual), DATA.k_line(275)) / M.space_time(C0.x40, 1.0, M.eq16(DATA, 275, C0.R_line), DATA.k_line(275)) - 1
_p1 = DATA.conv29[DATA.conv29[:, 1] == 1]
_p1 = _p1[np.argsort(_p1[:, 2])]
assert np.all(np.diff(_p1[:, 3]) > 0)
_w_runs = float(np.interp(C0.x40, _p1[:, 3], _p1[:, 2]))
assert _w_runs < min(B["WF"].values())
say("Using the lines with 1.987 instead of 2.00 lowers $k$ by <<a:.1f>> to <<b:.1f>> % and raises the adsorption constants by <<c:.1f>> to <<d:.1f>> % between 285 and 225 °C. "
    "$E/R_gT$ of $k$ is <<sens_min:.1f>> to <<sens_max:.1f>> here, so 1 % in $R_g$ is about as many per cent in $k$. For $x$ = <<x:.2f>> at 275 °C and 1 atm (CHOSEN) a designer who uses 1.987 "
    "installs <<e:.1f>> % more catalyst (<<w1:.3f>> against <<w2:.3f>> g h/mol, $K$ = 0.589 atm; <<f:.1f>> % with $K$ from the line of Fig. 2). "
    "The printed 1 atm runs at 275 °C reach $x$ = <<x:.2f>> near <<wr:.2f>> g h/mol (linear interpolation), so both constants give too much catalyst.", wr=_w_runs,
    a=100 * D0["k_low_min"], b=100 * D0["k_low_max"], c=100 * D0["ads_high_min"], d=100 * D0["ads_high_max"], x=C0.x40,
    e=100 * D0["catalyst"], w1=B["WF"][C0.R_usual], w2=B["WF"][C0.R_line], f=100 * _w)

# %% [markdown]
# ### Supporting result: the printed 95 % limits
#
# In Tables 1, 2, 4 and 5 the relative limits of $k$ and $K_A$ are nearly equal. With $k = 1/(ab)$ and $K_A = b/a$ that happens when
# the covariance of $a$ and $b$ is left out. The covariance follows from the five printed pressures alone; the
# residual scatter comes from Fig. 5 (DIGITISED).

# %%
k1, l1 = np.array([DATA.tab["1", "k", t] for t in M.TEMPS]).T
print("  C    k: Table 1  Fig. 5   95 % limit of k: printed  without cov.  with cov.   factor on the limit of k, of K_A")
for t, a, b, f, g in zip(M.TEMPS, k1, l1, B["fits"], B["fac"]):
    print(f"{t}      {a:5.2f}   {f[0]:6.3f}                      {b:5.2f}       {f[2]:6.3f}      {f[3]:6.3f}            {g[0]:.2f}   {g[1]:.2f}")
print("Table 3, max(t)^2/3 for three regressors against the printed F: "
      + ", ".join(f"{a:.2f} and {b:g}" for a, b in zip(B["F_floor"], DATA.t3[:, 5])))
say("<<c10_overlap:d>> of 24 rows have equal relative limits within rounding. Fig. 5 returns Table 1's $k$ within <<a:.1f>> % and $K_A$ within <<b:.1f>> %. The printed limit of $k$ is "
    "closer to the value without covariance at <<c11_closer:d>> of 6 temperatures. So the printed limits follow without the covariance. With it, the limits of $k$ in Table 1 are "
    "<<cov_k_lo:.2f>> to <<cov_k_hi:.2f>> times the printed ones and those of $K_A$ <<cov_KA_lo:.2f>> to <<cov_KA_hi:.2f>> times: the limits of $k$ would be narrower and those of $K_A$ wider than printed. The limits of $K_A$ do not decide: "
    "at 250 °C rounding favours the covariance. The F values of Table 3 (1.126, 2.247, 4.840) are read as thousands: Table 3 marks all three highly significant, which as decimals they are not "
    "(1 % limit 9.8 for 3 and 6 degrees of freedom), Fig. 6 also prints a point in thousands (\"16.310\" for 16310 cal/mol), and at <<c12_count:d>> of 3 temperatures the printed t values alone require a larger F than the decimal reading.",
    a=np.ceil(1000 * D0["fig5_k_dev"]) / 10, b=np.ceil(1000 * D0["fig5_KA_dev"]) / 10)

# %% [markdown]
# ### Supporting result: two sites or three
#
# The paper says that the initial rates reveal "unambiguously" the rate-controlling step (p. 811), and concludes for
# "surface reaction on dual sites, without dissociation" (p. 817). For the product hydrogen, initial rates of a feed
# without hydrogen cannot show the last part: at $p_S = 0$ its adsorption term vanishes, dissociated or not. The
# textbook rejects adsorption and desorption control on conversions of this set at 275 °C (pp. 133 to 136). Here the
# constants of each rival law are refitted, on 66 conversions (29 PRINTED, 37 DIGITISED) and the 30 initial rates of Fig. 5
# (DIGITISED), with equal weights on $\ln$(model/measured). $K$ stays at its values unless the row says otherwise. The laws
# marked $K_R = 0$ have dissociated hydrogen and no adsorption term for acetaldehyde; the law marked "K_R, H2 diss." has both
# terms, $K_R p_R + \sqrt{K_S p_S}$.

# %%
_L = ("two sites, K_R=0, H2 diss.", "three sites, K_R=0, H2 diss.", "two sites, K_R and H2 diss.")
print(f"{'sum of squares relative to two sites':<42} {'3 sites':>8} {'2, K_R=0, H2 diss.':>19} {'3, K_R=0, H2 diss.':>19} {'2, K_R, H2 diss.':>17}   free exponent (95 %)")
for name, q in B["rival_table"].items():
    f = q["free"]
    print(f"{name:<42} {q['three sites'][0]:8.3f} {q[_L[0]][0]:19.3f} {q[_L[1]][0]:19.3f} {q[_L[2]][0]:17.3f}   {f['n']:.2f} +- {f['half']:.2f}")
_o = B["one_T"]
print(f"{'29 printed conversions alone':<42} {_o['three sites']:8.3f} {_o[_L[0]]:19.3f} {_o[_L[1]]:19.3f} {_o[_L[2]]:17.3f}")
print("other laws on the first set: " + ", ".join(f"{k} {v:.1f}" for k, v in B["other_laws"].items()))
print("initial rates alone, two constants per temperature, rms three sites over two: "
      + "; ".join(f"{f} in {'the ordinate y' if k == 'y' else 'ln r'} {v:.3f}" for (f, k), v in B["initial"].items()))
say("**Two sites are ahead of three, but the margin depends on the data and the weighting.** On the full set three sites have <<c13_ratio:.2f>> times the sum of squares, and a free exponent comes "
    "out at <<c13_n:.2f>> ± <<c13_half:.2f>> (linearised 95 %, constant scatter). On the 66 conversions alone the ratio is <<set_conv:.2f>>, on the 29 printed ones <<set_29:.2f>>: these do not exclude three sites. "
    "From the initial rates alone, in the paper's own ordinate $y$ the two laws fit about equally (ratio <<c14_fig5:.2f>> on Fig. 5, <<c14_fig4:.2f>> on Fig. 4), while in $\\ln r$ two sites are ahead (<<ln_fig5:.2f>> and <<ln_fig4:.2f>>). "
    "Adsorption control, desorption control and a single site have at least <<ol:.1f>> times the sum of squares.", ol=np.floor(10 * D0["other_laws_min"]) / 10)
_d = [q[_L[0]][0] for q in B["rival_table"].values()] + [B["one_T"][_L[0]]]
assert sum(v < 1 for v in _d) == 1
say("**These data cannot tell whether hydrogen dissociates.** All runs used here are azeotropic feed, with $p_R = p_S$; the paper's runs with acetaldehyde in the feed, where the two differ, are not printed. A law with the terms $K_R p_R + \\sqrt{K_S p_S}$ contains the paper's law as $K_S = 0$, "
    "so it fits at least as well: <<kr_diss_66:.2f>> times the sum of squares of two sites on the full set, <<kr_diss_conv:.2f>> times on the 66 conversions alone. "
    "The columns \"$K_R = 0$, H2 diss.\" of the table are a narrower law, in which acetaldehyde does not adsorb and only dissociated hydrogen does. "
    "That law has <<a:.2f>> times the sum of squares on the full set and <<b:.2f>> times on the 29 printed conversions; with $K(T)$ refitted too the ratio is "
    "<<diss_66_Kfree:.2f>> on the full set and <<diss_43_Kfree:.2f>> on the 43 plotted conversions with the Fig. 5 rates. The answer depends on "
    "$K(T)$, which the paper only plots. The paper found $K_S$ not significant (p. 815). The rates are slopes of the same conversion curves, so the two kinds of data are not independent.", a=_d[0], b=_d[-1])

# %% [markdown]
# ## Validation
#
# The reactor has an independent route, the closed-form integral. The digitising is checked with the three curves the
# paper drew in Fig. 7, which the page redraws from Table 2 and Fig. 2.

# %%
print("pymrm against the closed form, 66 runs: largest relative error on three grids, after extrapolation, and orders")
print("R_g    runs                     coarse    middle    fine      extrapolated  self-convergence     against closed form")
for R, name, e, g, a, b, c, d in B["num_table"]:
    print(f"{R:<6} {name:<24} " + " ".join(f"{v:.2e}" for v in e) + f"   {g:.1e}      {a:.4f} to {b:.4f}   {c:.4f} to {d:.4f}")
say("**Reactor against the closed form.** The largest relative gap of the extrapolated conversions, over all 66 runs and both constants, is <<c8_gap:.1e>> (threshold 1e-4). The order from the three grids "
    "alone is <<c9_order_min:.4f>> to <<c9_order_max:.4f>> (window 0.97 to 1.01, which applies to this definition); against the closed form it is <<ref_order_min:.4f>> to <<ref_order_max:.4f>>. "
    "The two routes share the rate equation and its constants, and nothing of the discretisation. Newton needs <<i0:d>> to <<i1:d>> iterations.",
    i0=B["iterations"][0], i1=B["iterations"][1])
say("**Identity.** $F_A + F_R = 1$ holds by construction on every face (below 1e-12; here <<x:.0e>>). It tests the coding only.", x=B["identity"])
_ls = [n for n in CHECK if n.startswith(("conv29", "x_275_1atm_WF4.54", "x_275_10atm_WF1.6_R"))]
say("**Check table.** Of the <<n:d>> rows, the <<m:d>> for the 29 printed runs come from a time integrator (LSODA) and are independent of the closed form. The other conversion rows use the same closed "
    "form as the page and guard the transcription only. No row can test the digitised files, 273.16 or 0.155.", n=len(CHECK), m=len(_ls))
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
c2 = (DATA.tab["2", "k", 250][0], DATA.tab["2", "K_A", 250][0], DATA.tab["2", "K_R+K_S", 250][0], 0.0)
for i, P in enumerate((1.0, 4.0, 10.0)):
    q = DATA.f7c[DATA.f7c[:, 1] == P]
    w = np.linspace(0.01, q[:, 2].max(), 80)
    ax[0].plot(w, [M.conversion(v, P, c2, DATA.k_line(250)) for v in w], color=f"C{i}", label=f"Table 2, {P:g} atm")
    ax[0].plot(q[:, 2], q[:, 3], "+", color=f"C{i}", ms=9)
ax[0].plot([], [], "k+", label="curve drawn in Fig. 7 (DIGITISED)")
ax[0].set(xlabel="$W/F_{A0}$, g h/mol", ylabel="conversion", title="250 °C")
ax[0].legend(fontsize=8)
x = np.arange(6)
ax[1].bar(x - 0.27, l1 / k1 * 100, 0.27, color="0.4", label="printed, Table 1")
ax[1].bar(x, [100 * f[2] / f[0] for f in B["fits"]], 0.27, color="C1", label="from Fig. 5, no covariance")
ax[1].bar(x + 0.27, [100 * f[3] / f[0] for f in B["fits"]], 0.27, color="C0", label="from Fig. 5, with covariance")
ax[1].set(xticks=x, xticklabels=M.TEMPS, xlabel="temperature, °C", ylabel="95 % limit of $k$, %", ylim=(0, 62))
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
say("**Fig. 7.** Table 2 with $K$ from the line of Fig. 2 redraws the three curves within <<c7_max:.4f>> in $x$ at <<n:d>> points (threshold 0.004). This tests the reading of Figs. 2 and 7 and the integrated equation together.", n=len(DATA.f7c))

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. **Every threshold was set with the values already known** from the planning of the page,
# so a pass says that the page reproduces them, and the distance to the threshold is what counts. The break
# table injects one defect at a time and shows which claims fail.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
D_ = "DIGITISED"
SPEC = [  # (name, kind, options)
    ("c1_closer", "exact", dict(margin=B["c1_closer_margin"], min_margin=0.01, note="of 11 lines closer to their table with 2.00; margin in ln c")),
    ("c1_inside_usual", "exact", dict(margin=B["c1_usual_margin"], min_margin=0.1, note="of 11 lines within rounding with 1.987; margin relative to the allowance")),
    ("c1_inside_line", "exact", dict(margin=B["c1_line_margin"], min_margin=0.1, note="of 11 lines within rounding with 2.00")),
    ("slope_ok_usual", "exact", dict(margin=B["slope_ok_margin"], min_margin=1e-4, note="of 11 lines whose least-squares slope allows 1.987 within the rounding of E' and of the cells; margin relative")),
    ("slope_ok_line", "exact", dict(margin=B["slope_ok_margin"], min_margin=1e-4, note="of 11 lines whose least-squares slope allows 2.00 within the rounding of E' and of the cells; margin relative")),
    ("c1_outside_line", "exact", dict(margin=B["c1_line_margin"], min_margin=0.1, note="of 11 lines outside rounding with 2.00")),
    ("c2_min_ratio", "bound", dict(min=5.0, basis=CH, note="offset over allowance, four k lines, 1.987")),
    ("c2_max_ratio", "value", V(1e-6)), ("R_mean", "value", V(1e-4)), ("R_se", "value", V(1e-3)), ("R_min", "value", V(1e-4)), ("R_max", "value", V(1e-4)),
    ("R_corner_lo", "value", V(1e-4)), ("R_ls_mean", "value", V(1e-4)), ("R_ls_se", "value", V(1e-3)),
    ("slope_min", "value", V(1e-3)), ("slope_max", "value", V(1e-3)), ("slope_rms_usual", "value", V(1e-3)), ("slope_rms_line", "value", V(1e-3)),
    ("c3_min", "bound", dict(min=1.995, max=2.005, basis=CH, note=D_ + " Fig. 6, lowest of four lines")),
    ("c3_max", "bound", dict(min=1.995, max=2.005, basis=CH, note=D_ + " Fig. 6, highest of four lines")),
    ("c15_best", "bound", dict(min=1.975, max=1.985, basis=CH, note="closest constant to Table 6, rates from Table 1, printed numbers only")),
    ("c15_gap_198", "bound", dict(max=2.0, basis=CH, note="points, rms over six temperatures")),
    ("c15_gap_200", "bound", dict(min=5.0, basis=CH, note="points, rms over six temperatures")),
    ("c15_gap_1987", "value", V(1e-5)), ("c15_mean_200", "value", V(1e-5)),
    ("c16_mean_198", "bound", dict(min=14.8, max=16.8, basis=CH, note="%, " + D_ + " Fig. 5; printed 15.8")),
    ("c16_mean_200", "bound", dict(max=10.0, basis=CH, note="%, " + D_ + " Fig. 5")),
    ("c16_line_lo", "value", V(1e-4)), ("c16_line_hi", "value", V(1e-4)), ("c16_share_lo", "value", V(1e-4)), ("c16_share_hi", "value", V(1e-4)),
    ("c17_max_R", "bound", dict(max=1.99, basis=CH, note="highest closest constant over 18 averaging readings")),
    ("c17_min_R", "value", V(1e-4)), ("c17_min_gap_200", "value", V(1e-3)),
    ("c17_pairs_min", "bound", dict(min=5.0, basis=CH, note="points, smallest gap with 2.00 over 16 pairs of lines, two divisors")),
    ("c17_pairs_max_R", "value", V(1e-4)), ("loo_lo", "value", V(1e-4)), ("loo_hi", "value", V(1e-4)),
    ("rival_fk_lo", "value", V(1e-3)), ("rival_fk_hi", "value", V(1e-3)), ("rival_shift_lo", "value", V(1e-3)), ("rival_shift_hi", "value", V(1e-3)),
    ("mixed_mean_lo", "value", V(1e-3)), ("mixed_mean_hi", "value", V(1e-3)), ("mixed_alone_lo", "value", V(1e-3)), ("mixed_alone_hi", "value", V(1e-3)), ("c17_mean_200_lo", "value", V(1e-3)), ("c17_mean_200_hi", "value", V(1e-3)),
    ("mixed_R_lo", "value", V(1e-4)), ("mixed_R_hi", "value", V(1e-4)), ("mixed_gap_lo", "value", V(1e-3)), ("mixed_gap_hi", "value", V(1e-3)),
    ("scatter_lo", "value", V(1e-3)), ("scatter_hi", "value", V(1e-3)),
    ("c4_mean_usual", "bound", dict(max=-0.06, basis=CH, note="29 PRINTED conversions, 1.987")),
    ("c4_mean_line", "bound", dict(min=-0.05, max=0.0, basis=CH, note="29 PRINTED conversions, 2.00")),
    ("low29_usual", "value", V(1e-4)), ("low29_line", "value", V(1e-4)), ("c4_rms_usual", "value", V(1e-4)), ("c4_rms_line", "value", V(1e-4)),
    ("c5_ratio", "bound", dict(min=1.5, basis=CH, note="rms with 1.987 over rms with 2.00, 29 PRINTED conversions")),
    ("closer29", "exact", dict(margin=B["closer_margin"], min_margin=1e-4, note="of 29 runs closer with 2.00; margin relative")),
    ("closer66", "exact", dict(margin=B["closer_margin"], min_margin=1e-4, note="of 66 runs closer with 2.00; 37 " + D_)),
    ("conv37_usual", "value", V(1e-4)), ("conv37_line", "value", V(1e-4)),
    ("free66_usual", "value", V(1e-4)), ("free66_line", "value", V(1e-4)), ("free29_usual", "value", V(1e-4)), ("free29_line", "value", V(1e-4)),
    ("free66_usual_rms", "value", V(1e-4)), ("free66_line_rms", "value", V(1e-4)),
    ("flip_K", "value", V(1e-4)), ("flip_k", "value", V(1e-4)), ("series_mean", "value", V(1e-4)), ("series_se", "value", V(1e-4)), ("series_285", "value", V(1e-4)),
    ("r6_k", "value", V(1e-9)), ("r6_K_A", "value", V(1e-9)), ("r6_K_R", "value", V(1e-9)), ("r6_K_S", "value", V(1e-9)),
    ("r6_k_kJ", "value", V(1e-6)), ("r6_K_A_kJ", "value", V(1e-6)), ("r6_K_R_kJ", "value", V(1e-6)), ("r6_K_S_kJ", "value", V(1e-6)),
    ("k_low_min", "value", V(1e-6)), ("k_low_max", "value", V(1e-6)), ("ads_high_min", "value", V(1e-6)), ("ads_high_max", "value", V(1e-6)),
    ("catalyst", "value", V(1e-6)), ("sens_min", "value", V(1e-6)), ("sens_max", "value", V(1e-6)), ("reuse_k_dev", "value", V(1e-6)),
    ("c10_overlap", "bound", dict(min=20, basis=CH, note="of 24 rows with equal relative limits within rounding")),
    ("c11_closer", "exact", dict(margin=B["c11_margin"], min_margin=0.02, note="of 6 temperatures, " + D_ + " Fig. 5; margin in ln")),
    ("fig5_k_dev", "value", V(1e-4)), ("fig5_KA_dev", "value", V(1e-4)),
    ("cov_k_lo", "value", V(1e-4)), ("cov_k_hi", "value", V(1e-4)), ("cov_KA_lo", "value", V(1e-4)), ("cov_KA_hi", "value", V(1e-4)),
    ("c12_count", "exact", dict(margin=B["c12_margin"], min_margin=0.1, note="of 3 temperatures; relative margin")),
    ("c13_ratio", "bound", dict(min=1.15, basis=CH, note="SSE three over two sites, all constants refitted; 37 conversions and 30 rates " + D_)),
    ("c13_holds", "exact", dict(margin=D0["c13_margin"], min_margin=0.02, note="1 when the 95 % range of the free exponent holds 2 and ends below 3")),
    ("c13_n", "value", V(1e-3)), ("c13_half", "value", V(1e-2)),
    ("set_conv", "value", V(1e-3)), ("set_29", "value", V(1e-3)), ("kr_diss_66", "value", V(1e-3)), ("kr_diss_conv", "value", V(1e-3)), ("diss_66", "value", V(1e-3)), ("diss_66_Kfree", "value", V(1e-3)), ("diss_43_Kfree", "value", V(1e-3)), ("other_laws_min", "value", V(1e-3)),
    ("c14_fig5", "bound", dict(min=0.9, max=1.1, basis=CH, note="rms of y, three over two sites, " + D_ + " Fig. 5")),
    ("c14_fig4", "bound", dict(min=0.9, max=1.1, basis=CH, note="rms of y, three over two sites, " + D_ + " Fig. 4")),
    ("ln_fig5", "value", V(1e-4)), ("ln_fig4", "value", V(1e-4)),
    ("c7_max", "bound", dict(max=0.004, basis=CH, note="21 points on the curves of Fig. 7, " + D_)),
    ("c8_gap", "bound", dict(max=1e-4, basis="tolerance", note="extrapolated pymrm against closed form, 66 runs, both constants")),
    ("c9_order_min", "bound", dict(min=0.97, max=1.01, basis="theory", note="first order, self-convergence on three grids, lowest")),
    ("c9_order_max", "bound", dict(min=0.97, max=1.01, basis="theory", note="first order, self-convergence on three grids, highest")),
    ("c9_roundoff", "bound", dict(max=1e-6, basis="tolerance", note="companion of the orders: error of the identity over the smallest grid difference")),
    ("identity", "bound", dict(max=1e-12, basis="identity", note="F_A + F_R = 1 on every face")),
    ("march_gap", "bound", dict(max=1e-4, basis="tolerance", note="march used in the refits against the closed form, 66 runs")),
]
D0["c1_outside_line"] = 11 - D0["c1_inside_line"]
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(D0[name]), **opt)
    else:
        getattr(claims, kind)(name, float(D0[name]), **opt)
for lit, name in (("11", "c1_closer"), ("3", "c1_outside_line"), ("1.98", "c15_best"), ("7.1", "c16_line_lo"), ("8.1", "c16_line_hi"),
                  ("9 %", "k_low_min"), ("10 %", "k_low_max"), ("7.1", "c17_mean_200_lo"), ("9.0", "c17_mean_200_hi"),
                  ("11.9", "mixed_mean_lo"), ("14.0", "mixed_mean_hi"),
                  ("7.8 %", "low29_usual"), ("2.6 %", "low29_line"), ("8155", "r6_k"), ("2945", "r6_K_A"), ("5535", "r6_K_R"), ("3425", "r6_K_S")):
    claims.says(lit, name)      # numbers written in the opening

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("lines set against the cells of Table 2", replace(C0, lines_against="2"), ("lines",)),
    ("cells rounded to one decimal", replace(C0, half_cell=0.05), ("lines",)),
    ("ordinate of Fig. 6 read 10 px off", replace(C0, px6=10.0), ("fig6",)),
    ("intercept of k 16.35 instead of 16.25, Table 6", replace(C0, Ik=16.35), ("table6", "readings6", "rivals6")),
    ("intercept of K_A -5.97 instead of -6.40", replace(C0, IKA=-5.97), ("table6", "readings6", "conv_readings")),
    ("k line of eq. (16) with intercept 16.14 in the 16 pairs", replace(C0, pairs_Ik=16.14), ("table6", "rivals6")),
    ("intercept of k 16.36, conversions", replace(C0, Ik=16.36), ("conversions", "conv_readings", "restated")),
    ("2.00 replaced by 1.987 in the restatement", replace(C0, R_line=1.987), ("restated",)),
    ("limits of K_A times the covariance factor", replace(C0, cov_on_KA=True), ("table1",)),
    ("2 degrees of freedom instead of 3", replace(C0, dof=2), ("table1",)),
    ("Table 1 regression without the 10 atm point", replace(C0, points=4), ("table1",)),
    ("F of Table 3 read as thousands", replace(C0, F_scale=1000.0), ("table1",)),
    ("ordinate of Fig. 5 read without its square root", replace(C0, sqrt5=False), ("table6", "rivals", "rival_laws", "initial")),
    ("initial rates at 10 atm 20 % higher", replace(C0, rate_10atm=1.2), ("rivals", "rival_sets", "initial")),
    ("refits without the reverse reaction", replace(C0, reverse=False), ("rival_sets",)),
    ("K_R of the law with both adsorption terms set to zero", replace(C0, kr_diss=0.0), ("kr_law",)),
    ("refit march with 3 steps instead of 12", replace(C0, rk_steps=3), ("rivals",)),
    ("Fig. 7 with K times 1.5", replace(C0, fK7=1.5), ("fig7",)),
    ("Fig. 7 with K_A = 0.55", replace(C0, KA7=0.55), ("fig7",)),
    ("water ratio 0.165 in the pymrm route only", replace(C0, water_fv=0.165), ("numerics",)),
    ("finest grid 3 times the coarse one, taken for 4 times", replace(C0, third_grid=3), ("numerics",)),
    ("0.9 acetaldehyde per ethanol in the pymrm route", replace(C0, nu_R=0.9), ("numerics",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = M.claim_values(M.run(cfg, only, DATA), cfg)
    if "c1_inside_line" in Db:
        Db["c1_outside_line"] = 11 - Db["c1_inside_line"]
    for name, kind, opt in SPEC:
        if name in Db:
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect':<58} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    hit.sort(key=lambda h: not re.match(r"c\d", h[0]))
    print(f"{r_:<58} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:4]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items() if v > 0.3) + ")")

# %% [markdown]
# **What the page does not claim.** That the authors made an error, or which constant they used: the lines are reproduced
# with 2.00 and, for pure feeds, Table 6 is matched with less than 1.99, and that is all the printed numbers can show. That the
# conversions prove a gas constant. That $K_S$ is known, or that hydrogen does not dissociate. That the printed limits
# are wrong by an error: they follow without the covariance. Anything about pellets or diffusion, for which the paper prints no data, or
# about how $K(T)$ compares with present thermochemistry beyond the textbook's value quoted under Reuse.
#
# **Small conflicts in print.** Two mixed feeds sum to 99.0 and 99.4 mole % (p. 810); the head of Table 2 prints
# $(K_R \pm K_S)$ (p. 814); the text on Fig. 7 prints "1·4 and 10 atm" for 1, 4 and 10 (p. 817); the azeotrope's 13.5 mole %
# water (p. 807) gives 0.156, not 0.155. The book's Table 2.6.2-1 is headed 285 °C, but its first row is the paper's Table 5 at 250 °C. The paper says it determined
# $K$ experimentally (p. 809); the book says "from thermodynamic data" (p. 108).

# %% [markdown]
# ## What pymrm adds
#
# The plug-flow reactor: `construct_convflux_upwind`, `construct_div`, `NumJac` and `newton` march four flows for 12 series and
# two constants, and `checks.observed_orders`, `checks.check_jacobian` and `checks.find_roots` test and use it. For this one reaction the
# closed form does the same, and the paper integrated the same equation for Fig. 7, so the reactor is a convenience here;
# it pays off when the feed, the stoichiometry or a second reaction leaves no closed form. The test of the
# lines is arithmetic, and the regressions and refits are scipy.

# %% [markdown]
# ## Reuse
#
# The advice is run first, at both ends of the range.

# %%
def restated(t):
    """Eq. (16) from E/R_g: no gas constant enters."""
    T = t + 273.16
    return np.exp([16.25 - 8155 / T, -6.40 + 2945 / T, -9.40 + 5535 / T, -7.18 + 3425 / T])


print("   C   k restated   Table 5   ratio   k with 1.987, ratio    conversion at 1 atm: runs' mean deviation, restated")
for t, k5 in zip(M.TEMPS, DATA.cells("5", "k")):
    runs = DATA.conv66[(DATA.conv66[:, 0] == t) & (DATA.conv66[:, 1] == 1)]
    x = np.array([M.conversion(W, P, tuple(restated(t)), DATA.k_eq(t)) for _, P, W, _ in runs])
    print(f"  {t}   {restated(t)[0]:7.3f}   {k5:7.2f}   {restated(t)[0] / k5:6.3f}   {M.eq16(DATA, t, 1.987)[0] / k5:12.3f}   {100 * M.stats(x, runs)[0]:30.1f} %")
_KR = np.array([restated(t)[2] for t in M.TEMPS]) / DATA.cells("5", "K_R") - 1
_i = int(np.argmax(np.abs(_KR)))
_all66 = 100 * dict(B["conv_table"])["all 66 runs"][1][1]
_ksh = sum(DATA.tab["5", "K_S", 275])   # printed value plus its 95 % limit at 275 °C
_c275 = M.eq16(DATA, 275, 2.00)


def _x_hydrogen(c):
    """Conversion with 1 mol hydrogen per mol ethanol at 275 °C, 3 atm, 0.6 g h/mol, extrapolated from 200 and 400 cells."""
    x = [M.PlugFlow(n, 0.6, 3.0, c, M.K_BOOK, feed=[1, 0, 1, M.WATER]).solve()[0][-1] for n in (200, 400)]
    return 2 * x[1] - x[0]


_xh = {0.0: _x_hydrogen((*_c275[:3], 0.0)), _ksh: _x_hydrogen((*_c275[:3], _ksh)), "eq16": _x_hydrogen(_c275)}
_sl = -np.diff(DATA.k2[:, 1])[0] / np.diff(DATA.k2[:, 0])[0] * 1e3
say("- **Use $E/R_g$** = 8155 ($k$), 2945 ($K_A$), 5535 ($K_R$) and 3425 K ($K_S$) with the printed intercepts. From 225 to 285 °C this returns $k$ of Table 5 within <<a:.1f>> %; "
    "with 1.987 the largest deviation is <<b:.1f>> %. $K_R$ differs from its cells by up to <<kr:.0f>> % (<<krt:d>> °C). At 285 °C the conversions come out lowest (table above).\n"
    "- **For any old paper with $E$ in cal/mol:** put the printed line through the printed constants at the mean of $1/T$ before you use it. Tables need to be printed next to the line. "
    "The test needs a line that passes through the mean of its points. The intercept must be dimensionless (divide an intercept printed as an entropy by $R_g$ first, with the same trial value as in the test), "
    "and the offset is to be compared with what rounding allows.\n"
    "- **When you publish,** print $E/R_g$ or the constant itself, and the value at a reference temperature.\n"
    "- **The temperature is that of thermocouples in a central tube in the bed** (p. 807), not of the catalyst surface. The paper found film mass transfer negligible, by calculation and by runs at "
    "different mass velocity and equal $W/F_{A0}$ (p. 809). For one run at 275 °C, 1 bar and $W/F_{A0}$ = 1 g h/mol, with a tube of 3.5 cm (the paper prints 3.3 cm) and a pellet size "
    "that the paper does not print, the textbook estimates a film temperature difference of 10.6 K \"that has to be accounted for\" (pp. 165 to 172); the reaction takes up heat, so the catalyst would be the colder side. "
    "If there was such a difference, the constants contain it for the paper's bed and gas velocity only.\n"
    "- **Use this $K(T)$ with these constants, and do not extrapolate it.** The paper used its own $K$ to obtain them (eq. 6). The line of Fig. 2 (DIGITISED) is $\\ln K$ = <<kl0:.2f>> - <<s:.0f>>/$T$, with $K$ in atm and $T$ in K (a heat of reaction of <<h:.0f>> kJ/mol). It is empirical for 225 to 285 °C. At 275 °C it gives <<k275:.3f>> atm, where the textbook prints 0.589; "
    "the textbook uses 70 kJ/mol for the heat of this reaction (p. 172). The two heats give different $K$ inside the range as well: from 225 to 285 °C the line raises $K$ <<kfac:.0f>> times, 70 kJ/mol <<kfac70:.1f>> times.\n"
    "- **For the azeotropic feed, do not take 15.8 % as the error of these equations with the $E/R_g$ above.** There the initial rates deviate by <<lo:.1f>> to <<hi:.1f>> % on average, "
    "and the 66 conversions by <<c66:.1f>> % (root mean square). For feeds with acetaldehyde no measured rate is printed; against rates rebuilt from Table 4 (model values) the four feeds of p. 810 at 1 and 3 atm "
    "deviate by <<alo:.1f>> to <<ahi:.1f>> % on average (divided by the rebuilt or by the calculated rate), so the smaller figures do not apply there. The 21.8 % that the paper prints for all rates is not tested here.\n"
    "- **Range of the constants.** They rest on the ethanol-water azeotrope at 1 to 10 atm and on feeds with 4.0 to 18.3 mole % acetaldehyde at 1 and 3 atm (p. 810). No printed feed contains hydrogen and $K_S$ is not significant: "
    "with 1 mol of hydrogen per mol of ethanol at 275 °C, 3 atm and 0.6 g h/mol, $K_S$ between 0 and its printed upper limit (<<ksh:.2f>> 1/atm, p. 815) gives conversions from <<xh0:.2f>> to <<xh1:.2f>> "
    "(<<xh_eq:.2f>> with eq. (16)). Water was varied up to 22.8 mole % (p. 815) and has no adsorption term here; a feed with more water is outside the data.\n"
    "- **Another feed or a second reaction:** `PlugFlow` in `model.py` takes the feed (mol per mol ethanol), the constants and $K$. It is first order in the cell size (with eq. (16) and a feed that reacts forward the conversion comes out low): extrapolate from runs with $n$ and $2n$ cells, $2x_{2n} - x_n$. A second reaction needs its own rate and a row in `nu`, "
    "with `source` returning `np.stack([r1, r2], -1) @ self.nu`, and one more flow (the 4 in the shapes, one more entry in `feed`) if it makes a new species. "
    "$F_A + F_R$ is then not constant, so the third value of `solve` is no longer a check.\n"
    "- **Related pages:** `C1.1` (choosing between mechanisms), `C2.1` and `C2.9` (printed kinetics tested against their own data), `C2.5` (printed kinetics tested against the paper's own simulations), `C2.10`.",
    kfac=DATA.k_line(285) / DATA.k_line(225), kfac70=math.exp(70e3 / M.R_SI * (1 / 498.16 - 1 / 558.16)),
    alo=D0["mixed_alone_lo"], ahi=D0["mixed_alone_hi"], ksh=_ksh, xh0=_xh[0.0], xh1=_xh[_ksh], xh_eq=_xh["eq16"],
    a=np.ceil(1000 * D0["reuse_k_dev"]) / 10, b=100 * B["reuse_k_dev_usual"], s=_sl, kl0=math.log(DATA.k_line(275)) + _sl / 548.16, k275=DATA.k_line(275), h=_sl * M.R_SI / 1e3,
    kr=100 * abs(_KR[_i]), krt=M.TEMPS[_i], lo=D0["c16_line_lo"], hi=D0["c16_line_hi"], c66=_all66)

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

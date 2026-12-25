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
# title: "Noureddini and Zhu (1997): soybean-oil transesterification, and the sign of two activation energies"
# description: "Biodiesel from soybean oil and methanol in three reversible steps. Table 1 of the paper prints the two activation energies of the last step without a minus sign, while p. 1462 and Figs. 6 and 7 show both constants falling with temperature; the page computes what the sign does to the time to 70 % ester yield."
# categories: [sec:C, struct:S1, tier:T1, data:tier2]
# date: 2026-12-24
# ---
#
# # Noureddini and Zhu (1997): soybean-oil transesterification, and the sign of two activation energies
#
# **Catalog ID:** `C2.28` · **Structures:** `S1` · **Tier:** T1
#
# Biodiesel is made from vegetable oil and methanol in three reversible steps. Noureddini and Zhu (1997) give rate
# constants at 50 °C (Table 2) and activation energies to carry them to other temperatures (Table 1). Table 1 prints the
# two energies of the last step, monoglyceride to glycerol and back, without a minus sign, so both constants would rise
# with temperature, while the text on p. 1462 and Figs. 6 and 7 report that they fall. **At 70 °C the time to 70 % ester
# yield calculated from the two tables is 3.8 min with the energies as printed and 7.8 min with a minus sign on those
# two.** To follow p. 1462 and Figs. 6 and 7, put the minus sign on both energies, and treat the times as estimates: Fig. 4 shows
# about 7.1 min at 70 °C, and at 50 °C, where the sign plays no part, about 22 min where Table 2 gives 15, slow start
# included.
#
# Conditions: energies for an impeller Reynolds number of 6200, 6 mol methanol per mol oil, 0.20 wt% sodium hydroxide on oil, pure oil at the start of the
# kinetic region (the slow first minutes, when oil and methanol are still two liquids, are left out, as in the paper's own
# fit), 0.82 mol/L oil. The 22 min is the run at the stirring speed of Table 2; at twice that speed Fig. 2 reaches 70 %
# after about 15 min. The times are calculated from the printed constants, not measured. Fig. 4 counts from the start of the stirrer, so its 7.1 min includes the slow start and the 7.8 min does not. At 50 °C the sign changes nothing,
# by construction. The minus sign is what p. 1462 and Figs. 6 and 7 need; it says nothing about the barrier of the
# elementary step.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.28-noureddini-zhu-transesterification"  # equals the page directory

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
# Imports. pymrm (in model.py): NumJac, newton and checks.find_roots; here checks.observed_orders.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import observed_orders
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift: ``<<name:fmt>>``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# Vegetable oil is a triglyceride (TG): three fatty acids on one glycerol. With methanol and a little sodium hydroxide the
# acids come off one by one as methyl esters, the biodiesel. Diglyceride (DG) and monoglyceride (MG) are the
# intermediates and glycerol (GL) is the by-product. Oil and methanol do not mix, so the reaction starts slowly and takes
# off when enough ester has formed to make one liquid (p. 1460).
#
# Noureddini and Zhu measured conversions at 30 to 70 °C and three stirring speeds, fitted a second-order model to the
# region after the slow start, and report the constants at 50 °C (Table 2), the activation energies (Table 1) and plots of
# the constants against temperature (Figs. 6 and 7). To use the model at another temperature one can combine
# the two tables, or read the constants from Fig. 6 or 7 at one of the five temperatures. This page asks whether Table 1 can be used as it is printed.
#
# **The paper reads the energies in two ways.** On p. 1460 they "ranged from about 6400 to 20,000 cal/mol", which the
# authors call consistent with literature values, among them 8000 to 20,000 cal/mol of Freedman and coworkers. On p. 1461 they
# conclude from the lower forward energy of the last step "a more favorable reverse reaction at higher temperatures", an effect that they
# take to be offset by higher concentrations of MG. Both passages take the numbers as positive. On p. 1462 the text says that Fig. 6 "shows an apparent decrease in the reaction rate constants"
# of the last step with temperature: the forward constant "is reduced by only a factor of 2", the reverse one "by a
# factor of 10", which "means a more favorable forward reaction". In Figs. 6 and 7 both constants are lower at 70 °C than at
# 30 °C (R1).

# %% [markdown]
# ## The published model
#
# Three steps (Eq. 2, p. 1459), with A for methanol and E for methyl ester:
#
# $$\mathrm{TG + A \rightleftharpoons DG + E}\ (k_1, k_2), \quad \mathrm{DG + A \rightleftharpoons MG + E}\ (k_3, k_4), \quad
# \mathrm{MG + A \rightleftharpoons GL + E}\ (k_5, k_6)$$
#
# with $r_1 = k_1[TG][A] - k_2[DG][E]$ and $r_2$, $r_3$ alike, in a well mixed batch at constant volume and temperature (Eq. 3):
#
# $$\frac{d[TG]}{dt} = -r_1,\quad \frac{d[DG]}{dt} = r_1 - r_2,\quad \frac{d[MG]}{dt} = r_2 - r_3,\quad \frac{d[GL]}{dt} = r_3,\quad
# \frac{d[E]}{dt} = -\frac{d[A]}{dt} = r_1 + r_2 + r_3 .$$
#
# Eq. 3 is corrected here in four places. The printed $d[TG]/dt$ has $k_2[DG][A]$ where the equations for DG and E have
# $k_2[DG][E]$; only the second conserves the glycerides (R2). The same line has $k_8[A][GL]^3$ where the equations for E and
# GL have $k_8[GL][E]^3$; the page uses the second in the one result with the overall reaction (R2). The printed $d[A]/dt$
# has two minus signs, which would make methanol a product. The printed $d[E]/dt$ counts one ester per overall reaction where Eq. 2 has
# three; this matters only in the result with the overall reaction.
#
# The temperature enters through $k(T) = A\,T^n e^{-E/RT}$ (Eq. 4), with $n = 0$ ("Arrhenius") or $n = 1$ ("Modified Arrhenius") in
# Table 1. The table gives no prefactors, so the page takes $n = 0$ and fixes each constant at 50 °C with Table 2:
#
# $$k_i(T) = k_i(50\,°\mathrm{C})\,\exp\!\left[-\frac{s_iE_i}{R}\left(\frac1T - \frac1{323.15\,\mathrm{K}}\right)\right]$$
#
# with $s_i = 1$ for the energies as printed, and $s_5 = s_6 = -1$ for the case "with the minus signs".
#
# The paper also tries an overall reaction $\mathrm{TG + 3A \rightleftharpoons 3E + GL}$ and finds it unnecessary (p. 1461). The page leaves it
# out; its effect with the constants of Table 2 is printed in R2.
#
# With $u = c/c_0$ and $\theta = c_0 t$ ($c_0$ is the initial oil concentration) neither $c_0$ nor the unit of time is left in
# the equations. Ratios of times and equilibrium yields therefore do not depend on $c_0$; times in minutes do.
#
# | symbol | meaning | code |
# |---|---|---|
# | $u$ | TG, DG, MG, GL, E, A over $c_0$ | last axis of `March.u` |
# | $k_1 \ldots k_6$ | rate constants, L/(mol min) | `constants` |
# | $s_i$ | sign of the energy | `PRINTED`, `MINUS` |
# | $y = [E]/(3c_0)$ | ester yield | `March.ester(j)` over 3 |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed:** 6 mol methanol per mol oil and 0.20 wt% sodium hydroxide on oil (p. 1458), six constants at 50 °C (Table 2, p. 1462, column "Without shunt
# reaction"), 24 energies (Table 1, p. 1459), temperatures 30, 40, 50, 60 and 70 °C.
#
# **CHOSEN by the page**, because the paper prints no value or because a choice is needed:
#
# - Unit of the constants: L/(mol min). Table 2 prints none; the page scores three time units on Fig. 5 (R2).
# - $c_0$ = 0.82 mol/L, read from the first triglyceride marker of Fig. 1 and kept at every temperature. The minutes scale with $1/c_0$.
# - Pure oil and methanol at time zero, which is the start of the kinetic region.
# - Target yield 70 %. Fig. 4 reaches it at 40 to 70 °C, and the calculation reaches it for both signs at all five temperatures. R3 scans the target.
# - Anchor: Table 2 at 50 °C. Energies: $n = 0$, $N_{Re}$ = 6200, the Reynolds number of Table 2. R3 tries other sets.
# - $R$ = 1.987204 cal/(mol K).
# - The set of six constants that redraws Fig. 5 (`FIG5_SET`) and the two single changes of R4, all found in fits made before this page, the lag rule for Figs. 3 and 4 (R3) and the
#   thresholds of the verdicts. The thresholds were set when planning values of these results were already known.
#
# **Assumed:** isothermal, constant volume, one liquid phase.

# %%
B = M.Config()                                     # every choice of the page, with its value
print(B)

# %% [markdown]
# ## The data
#
# Tables 1 and 2 and the factors in the text of p. 1462 are transcribed from the page images. The figures are digitised:
# measured conversions (Figs. 3 and 4, and three markers of Fig. 2), the curves the authors drew through Fig. 5 with the
# composition of its first sample, and the 60 average rate constants of Figs. 6 and 7. Not used: Fig. 1 except $c_0$, the rest
# of Fig. 2, the runs of Fig. 3 at 30 to 50 °C, and the ranges drawn as vertical bars in Figs. 6 and 7.

# %%
FILES = dict(table1="table1", table2="table2", folds="folds", fig2="fig2", fig3="fig3", fig4="fig4", fig5="fig5-drawn-curves",
             fig5_start="fig5-start", fig67="fig6-fig7")
DATA = {k: load_data(f"noureddini-zhu-1997-{v}.csv", page=PAGE) for k, v in FILES.items()}
print(cite_data(load_meta("noureddini-zhu-1997-table1.csv", page=PAGE)))
for k, v in FILES.items():
    a = load_meta(f"noureddini-zhu-1997-{v}.csv", page=PAGE)["acquisition"]
    print(f"{v:18s} {len(DATA[k]):3d} rows  {a['method']:12s} {a['figure']}")
print()
print(DATA["table1"].to_string(index=False))

# %% [markdown]
# ## PyMRM implementation
#
# The state has shape `(n_case, 6)` with the species on the last axis, so `NumJac` couples the six species of one batch and
# never two batches, and one march runs many sets of constants at once. Each time step is a second-order backward
# difference (BDF2, first step backward Euler) on a grid that is stretched towards the end of the batch, solved with
# `newton`. Times come from `find_roots` on the cubic Hermite interpolant of the ester. Every time and every yield of the march is the limit of
# 400 and 800 steps, assuming second order; Validation tests that order with a third level of 1600.
#
# The equilibrium yield needs no march. With $\rho = [A]/[E]$ the glycerides stand as $1 : K_1\rho : K_1K_2\rho^2 : K_1K_2K_3\rho^3$,
# $K_1 = k_1/k_2$ and so on, which leaves one root in $[E]$.
#
# Before the first result the functions must reproduce 121 check values, which were computed by two other scripts with
# `scipy` integrators and no page code. The rows of Table 1, the factors and the ratios of constants are arithmetic on printed
# numbers and guard the transcription only; the times and yields are an independent route. Both routes share the
# equations, the anchor at 50 °C, the start and the digitised readings.

# %%
STUDIES = dict(table1=M.table1, signs=M.sign_study, alternatives=M.alternatives, corners=M.corners, own=M.own_constants,
               conversions=M.conversions, fig5=M.fig5, shunt=M.shunt, literal=M.literal_sum, validation=M.validation)


def run(cfg, only=tuple(STUDIES)):
    """Run the named studies for one configuration."""
    out = {n: STUDIES[n](cfg, DATA) for n in only}
    if "signs" in out:
        out["scan"] = M.target_scan(cfg, out["signs"], (0.25, 0.5, 0.6, 0.7, 0.8, 0.85))
        out["equal"] = M.equal_time(cfg, out["signs"])
    return out


S = run(B)
gaps = assert_check_values(M.check_rows(B, DATA, S), page=PAGE)
print(f"{len(gaps)} check rows reproduced, each within its tolerance")
A, G = S["table1"], S["signs"]

# %% [markdown]
# ## Results
#
# ### R1. What the paper says about the sign
#
# **The two columns of Table 1.** The energies for $n = 0$ and $n = 1$ describe the same constants, so their difference is not
# free. Fit $\ln k$ and $\ln k - \ln T$ against $1/T$ by linear least squares, with the same temperatures and weights: the
# energies differ by $R\,T_w$, where $T_w$ is a weighted mean that lies between the lowest and the highest temperature.
# This is algebra and holds for any rate data. The difference $E_{n=0} - E_{n=1}$ must then be positive and between
# $R\cdot 303.15$ K and $R\cdot 343.15$ K.

# %%
print(f"band R T_w for 30 to 70 C: {A['lo']:.1f} to {A['hi']:.1f} cal/mol; times ln 10: {A['lo10']:.1f} to {A['hi10']:.1f}")
print(f"{'':4s}{'N_Re 6200':>10s}{'N_Re 12,400':>13s}   E(n=0) - E(n=1), cal/mol")
for i, n in enumerate(M.NAMES):
    print(f"{n:4s}{A['d'][0, i]:10.0f}{A['d'][1, i]:13.0f}")
print("\nenergy from the factors printed on p. 1462 (30 to 70 C, N_Re 12,400), cal/mol:")
print("  " + ", ".join(f"{n} {x:.0f}" for n, x in zip(M.NAMES, A["fold_E"])))
print("\nslopes of the markers of Figs. 6 and 7 with standard errors, cal/mol, against Table 1 (n = 0 | n = 1)")
for a, (f, n) in enumerate(((7, 6200), (6, 12400))):
    for i, k in enumerate(M.NAMES):
        print(f"  Fig. {f}, N_Re {n:5d}  {k} {A['slope'][a, i]:8.0f} +- {A['se'][a, i]:4.0f}   {A['E'][a, i]:6.0f} | {A['F'][a, i]:6.0f}")

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
x = np.arange(6)
for a, (n, c) in enumerate(((6200, "C0"), (12400, "C1"))):
    ax[0].bar(x + (a - 0.5) * 0.36, A["d"][a], 0.34, color=c, label=f"$N_{{Re}}$ = {n}")
ax[0].axhspan(A["lo"], A["hi"], color="C2", alpha=0.5, label="any rate data, 30 to 70 °C")
ax[0].axhline(0, color="k", lw=0.8)
ax[0].set_xticks(x, [f"$k_{i + 1}$" for i in range(6)])
ax[0].set_ylabel("$E_{n=0} - E_{n=1}$ (cal/mol)")
ax[0].set_title("Table 1, as printed")
ax[0].legend(fontsize=8)
T = np.linspace(30, 70, 50) + M.K0
m = DATA["fig67"]
for i, c, mk in ((4, "C3", "^"), (5, "C4", "x")):
    q = m[(m.N_Re == 6200) & (m.constant == M.NAMES[i])]
    X = 1000 / (q.T_C + M.K0)
    ax[1].plot(X, q.log10_k, mk, color=c, label=f"$k_{i + 1}$, Fig. 7 (digitised)")
    for s, ls in ((1, "--"), (-1, "-")):
        slope = -s * A["E"][0, i] / B.R / np.log(10) / 1000
        ax[1].plot(1000 / T, q.log10_k.mean() + slope * (1000 / T - X.mean()), ls, color=c, lw=1.2)
ax[1].plot([], [], "k--", label="Table 1 as printed")
ax[1].plot([], [], "k-", label="Table 1 with a minus sign")
ax[1].set_xlabel("1000/T (1/K)")
ax[1].set_ylabel("$\\log_{10} k$")
ax[1].set_title("Last step, $N_{Re}$ = 6200, lines through the mean")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
D_ = abs(A["d"])
OWN = M.inputs(B, DATA)["own"]
fall = {f: OWN[f, 30] / OWN[f, 70] for f in (6, 7)}
n_neg, n_pos = int((A["d"][:, 4:] < 0).sum()), int((A["d"][:, :4] > 0).sum())
n_out = int(((D_ < A["lo"]) | (D_ > A["hi"])).sum())
n_in10 = int(((D_ > A["lo10"]) & (D_ < A["hi10"])).sum())
n_match = int((A["off_n0"] < 0.02).sum())
say("""The difference is positive in <<p>> of 8 cells of the first two steps and negative in <<n>> of 4 cells of the last
step (largest of the four <<a:.0f>>, smallest of the eight <<b:.0f>> cal/mol). With a minus sign on all four pairs of the last step the difference
is positive in every row. The table alone does not require this: if the two columns of the last step were exchanged, plus signs would also give
positive differences. That reading is excluded by p. 1462 and by Figs. 6 and 7. The slopes of both constants are
negative in both figures, and in size <<m4>> of the 4 lie within 2 % of the first column (<<m>> of 12 for all constants) and <<w4>> of 4
within 2 % of the second. The exception is $k_5$ at $N_{Re}$ = 6200: the markers give <<s:.0f>> ± <<e:.0f>> cal/mol, the table 6421.
This is the energy that sets the delay in R3; with the value from Fig. 7 the factor there is <<x5:.2f>> instead of <<x0:.2f>>.
The factors in the text and in the figures differ: 2 and 10 on p. 1462, <<a6:.1f>> and <<b6:.1f>> between the markers of Fig. 6, <<a7:.1f>>
and <<b7:.1f>> in Fig. 7. The fall is not steady: from 60 to 70 °C $k_5$ rises by <<r5:.0%>> in Fig. 7 and $k_6$ by <<r6:.0%>> in Fig. 6.""",
    x5=S["alternatives"]["ratio"]["T2_E5fig7"], x0=G["ratio"][70], p=n_pos, n=n_neg, a=A["d"][:, 4:].max(), b=A["d"][:, :4].min(), m=n_match, m4=int((A["off_n0"][:, 4:] < 0.02).sum()), w4=int((A["off_n1"][:, 4:] < 0.02).sum()), s=A["slope"][0, 4], e=A["se"][0, 4],
    a6=fall[6][4], b6=fall[6][5], a7=fall[7][4], b7=fall[7][5], r5=OWN[7, 70][4] / OWN[7, 60][4] - 1, r6=OWN[6, 70][5] / OWN[6, 60][5] - 1)
say("""**Take the $n = 0$ columns.** The size of the difference misses the band in <<o>> of 12 cells. <<t>> of 12 lie in the band times
ln 10, as if $\\ln T$ had been subtracted from $\\log_{10} k$ instead of $\\ln k$. That is a hypothesis; the cause is not established. For the time
the choice matters little: with the $n = 1$ energies ($k = AT\\,e^{-E/RT}$, the same constants at 50 °C) the time to 70 % at 70 °C is
<<a:.2f>> min as printed and <<b:.2f>> min with the minus signs, against <<c:.2f>> and <<d:.2f>> min.""",
    o=n_out, t=n_in10, a=G["t_n1"][0], b=G["t_n1"][1], c=G["t"][70, "p"], d=G["t"][70, "m"])

# %% [markdown]
# **What the minus sign means.** A negative energy here is the slope of fitted constants. It does not show that the
# elementary step has a negative barrier. The paper calls the fall "an apparent decrease", remarks just before
# that rates "almost always increase with temperature for elementary irreversible reactions" (p. 1462), and says that
# this "was discussed earlier in terms of the energy of activation"; that discussion, on p. 1461, takes the energies as
# positive. It also warns that the solution of a nonlinear fit "may be nonunique", and reports ranges (p. 1459). Why Table 1 has no sign is not
# established either: it may simply list sizes.

# %% [markdown]
# ### R2. The batch at 50 °C
#
# Table 2 alone, so the energies play no part.

# %%
F5 = S["fig5"]
j = G["at"][50, "p"]
print("yield at 5, 10, 30 and 90 min:", ", ".join(f"{100 * v:.1f} %" for v in M.yields_at(G["sols"], j, (5, 10, 30, 90), B.c0)))
print("RMS on the drawn curves of Fig. 5 (mol/L) for the three time units:",
      ", ".join(f"{u} {F5['rms'][f'Table 2, per {u}']:.3f}" for u in ("minute", "second", "hour")))
say("""The equilibrium yield is <<y:.1%>> and 70 % is reached after <<t:.1f>> min. With $d[TG]/dt$ as printed in Eq. 3, the glycerides would add up to
<<l:.2f>> times their initial amount after 90 min; with $k_2[DG][E]$ the sum stays 1 (Validation). Of three time units, the minute redraws Fig. 5 best.
With the overall reaction (three esters each, as in Eq. 2; the printed d[E]/dt lacks the factor 3) and its column of Table 2 the
yield changes by at most <<d:.2f>> points in 90 min, in line with the paper's conclusion that it is not needed.""", y=G["y"][50, "p"], t=G["t"][50, "p"], l=S["literal"], d=100 * S["shunt"]["dy"])

# %% [markdown]
# ### R3. What the sign does
#
# Both cases use the same constants at 50 °C and the same sizes of the energies. They differ only in the signs of $E_5$ and $E_6$.

# %%
print("  T    time to 70 % (min)            equilibrium yield (%)")
print("  C    printed   minus   ratio       printed   minus")
for T_ in (30, 40, 50, 60, 70):
    g = ("p", "p") if T_ == 50 else ("p", "m")
    a, b = (G["t"][T_, i] for i in g)
    c, d = (100 * G["y"][T_, i] for i in g)
    print(f" {T_:3d} {a:9.2f} {b:8.2f} {b / a:7.3f}   {c:10.2f} {d:8.2f}")
sc = S["scan"]
print("\n70 C, ratio of the two times against the target yield: " +
      ", ".join(f"{100 * y:.0f} % {r:.2f}" for y, r in zip((0.25, 0.5, 0.6, 0.7, 0.8, 0.85), sc["ratio"])))
print(f"largest ratio between 5 and 85 %: {sc['max']:.3f} at a yield of {100 * sc['at']:.1f} %")

# %%
C = S["conversions"]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
tt = np.linspace(0, 60, 400)
q = DATA["fig4"][DATA["fig4"].T_C == 70]
for g, c, lab in (("p", "C1", "energies as printed"), ("m", "C0", "with the minus signs")):
    lag = C[4, 70, g]["lag"]
    ax[0].plot(tt + lag, 100 * M.yields_at(G["sols"], G["at"][70, g], tt, B.c0), color=c, label=f"{lab}, shifted by {lag:.2f} min")
ax[0].plot(q.t_min, q.conversion_percent, "ks", mfc="none", ms=5, label="Fig. 4 (measured, digitised)")
ax[0].axhline(70, color="0.5", lw=0.8, ls=":")
ax[0].set_xlim(0, 60)
ax[0].set_xlabel("time from the start of the stirrer (min)")
ax[0].set_ylabel("ester yield (%)")
ax[0].set_title("70 °C, constants of Table 2")
ax[0].legend(fontsize=8, loc="lower right")
Ts = np.linspace(30, 70, 41)
k50, E62 = M.inputs(B, DATA)["k50"], M.inputs(B, DATA)["E62"]
for g, sg, c in (("p", M.PRINTED, "C1"), ("m", M.MINUS, "C0")):
    ax[1].plot(Ts, [100 * M.equilibrium(M.constants(t, k50, E62, sg))[0] for t in Ts], color=c, label={"p": "as printed", "m": "minus signs"}[g])
    ax[2].semilogy((30, 40, 50, 60, 70), [G["t"][t, "p" if t == 50 else g] for t in (30, 40, 50, 60, 70)], "o-", color=c)
O = S["own"]
for f, mk in ((7, "s"), (6, "D")):
    ax[1].plot((30, 40, 50, 60, 70), [100 * O["y"][f, t] for t in (30, 40, 50, 60, 70)], "k" + mk, mfc="none", ls="none", label=f"constants of Fig. {f} at each T")
    ax[2].semilogy((40, 50, 60, 70), [O["t"][f, t] for t in (40, 50, 60, 70)], "k" + mk, mfc="none", ls="none")
ax[1].set_xlabel("temperature (°C)")
ax[1].set_ylabel("equilibrium yield (%)")
ax[1].set_title("Equilibrium")
ax[1].legend(fontsize=8)
ax[2].set_xlabel("temperature (°C)")
ax[2].set_ylabel("time to 70 % yield (min)")
ax[2].set_title("Time to 70 % yield")
fig.tight_layout()
plt.show()

# %%
say("""At 70 °C the time to 70 % yield is <<a:.2f>> min with the energies as printed and <<b:.2f>> min with the minus signs, <<r:.2f>> times
as long. After 5 min the yield is <<g:.1f>> points lower with the minus signs; the two curves cross at <<x:.0f>> min, and at equilibrium the
minus signs give more ester (<<ym:.1%>> against <<yp:.1%>>). At 30 °C the order of the times to 70 % is
reversed: <<c:.1f>> min as printed, <<d:.1f>> min with the minus signs. For 74 % at 30 °C it is not: <<e:.0f>> against <<f:.0f>> min, because the equilibrium yield with the minus
signs is only <<y:.1%>> there. The order changes at a target of <<oc:.0%>>.""",
    a=G["t"][70, "p"], b=G["t"][70, "m"], r=G["ratio"][70], g=-100 * S["equal"]["gap5"], x=S["equal"]["cross"], ym=G["y"][70, "m"],
    yp=G["y"][70, "p"], c=G["t"][30, "p"], d=G["t"][30, "m"], e=G["late"][0], f=G["late"][1], y=G["y"][30, "m"], oc=G["order_change"])
L_ = {(T_, g): C["lagged", T_, g] for T_ in (30, 40, 50, 60, 70) for g in "pm"}
assert all(L_[T_, g] < C["fig4", T_] for T_ in (40, 50) for g in "pm") and all(L_[30, g] < C["end4", 30][0] for g in "pm") and C["end4", 30][1] < 70
say("""Fig. 4 ($N_{Re}$ = 6200, time from the start of the stirrer) reaches 70 % after about <<a:.0f>>, <<b:.0f>>, <<c:.1f>> and <<d:.1f>> min at 40,
50, 60 and 70 °C, and stands at <<e:.0f>> % after <<f:.0f>> min at 30 °C. With the fitted lag (R3, below) the calculation gives <<g:.0f>>, <<h:.0f>>, <<i:.1f>>
and <<j:.1f>> min as printed and <<k:.0f>>, <<l:.0f>>, <<m:.1f>> and <<n:.1f>> min with the minus signs, and <<o:.0f>> and <<p:.0f>> min at 30 °C. With either
sign the tables are too fast at 30, 40 and 50 °C.""",
    a=C["fig4", 40], b=C["fig4", 50], c=C["fig4", 60], d=C["fig4", 70], e=C["end4", 30][1], f=C["end4", 30][0],
    g=L_[40, "p"], h=L_[50, "p"], i=L_[60, "p"], j=L_[70, "p"], k=L_[40, "m"], l=L_[50, "m"], m=L_[60, "m"], n=L_[70, "m"],
    o=L_[30, "p"], p=L_[30, "m"])
say("""**Which sign does it.** With a minus on $E_5$ only, the time at 70 °C is <<a:.2f>> min; with a minus on $E_6$ only it is <<b:.2f>> min. The delay comes from $E_5$, the
forward constant. On the equilibrium yield the two pull in opposite directions (<<c:.1%>> and <<d:.1%>>).""",
    a=G["t"][70, "only5"], b=G["t"][70, "only6"], c=G["y"][70, "only5"], d=G["y"][70, "only6"])

# %% [markdown]
# **Other constants.** The factor is recomputed for the 64 corners of the half units of Table 2, and for twelve combinations of
# four sets at 50 °C (Table 2, the set that redraws Fig. 5, the markers of Figs. 6 and 7) with three sets of energies (6200,
# 12,400, and 6200 with the size of $E_5$ read from Fig. 7), plus the two repairs of R4.

# %%
Q, K = S["alternatives"], S["corners"]
print(f"{'50 C constants_energies':24s} ratio of times   difference of equilibrium yields (points)")
for n in Q["names"]:
    print(f"{n:24s} {Q['ratio'][n]:10.3f} {100 * Q['dy'][n]:16.2f}")
r12, d12 = [Q["ratio"][n] for n in Q["names"][:12]], [Q["dy"][n] for n in Q["names"][:12]]
r_all = list(Q["ratio"].values())
others = sorted(r12)
assert others[-1] == Q["ratio"]["T2_E6200"] and others[0] == min(r_all)
say("""<<t:.1f>> (Table 2 with the energies for 6200) is the largest factor of the twelve sets; the others give <<a:.2f>> to <<n:.2f>>. Two single
changes that nearly redraw Fig. 5 give up to <<b:.2f>>. At the corners of Table 2 the factor lies between <<c:.3f>> and <<d:.3f>>. In every case tried the
factor is above 1.4 and the gain in equilibrium yield above 3 points; the smallest values are <<a:.2f>> and <<e:.1f>> points. The energies also carry the regression errors of R1, which are not propagated here.""",
    t=others[-1], a=min(r_all), n=others[-2], b=max(r_all), c=K["ratio"].min(), d=K["ratio"].max(), e=100 * min(min(d12), K["dy"].min()))

# %% [markdown]
# **Against the paper's own constants at each temperature.** The markers of Figs. 6 and 7 are rate constants at 30 to 70 °C, so
# they can be used without any energy (squares and diamonds in the figure).

# %%
R_ = O["rms"]
say("""At 70 °C they give <<a:.1f>> min (Fig. 7) and <<b:.1f>> min (Fig. 6) to 70 % yield, nearer to the <<m:.1f>> min of the minus signs than to the <<p:.1f>> min of the printed
energies. At 40 °C it is the other way round: <<a4:.1f>> and <<b4:.1f>> min, nearer to the <<p4:.1f>> min of the printed signs than to <<m4:.1f>> min.
The level at 50 °C differs too (<<a5:.1f>> and <<b5:.1f>> min against <<p5:.1f>> min), so this is not a test of the sign alone. For the equilibrium yield at 70 °C it is the other way round: <<y7:.1%>> and <<y6:.1%>>, nearer to the <<yp:.1%>> of the printed signs than to <<ym:.1%>>. Over 30,
40, 60 and 70 °C together the minus signs are nearer: RMS <<r7m:.1f>> against <<r7p:.1f>> points for Fig. 7, and <<r6m:.1f>> against <<r6p:.1f>> points for Fig. 6 (with the
energies for 12,400). So <<m:.1f>> min is not "the right value" either; it is what Tables 1 and 2 give once the sign follows p. 1462.""",
    a=O["t"][7, 70], b=O["t"][6, 70], m=G["t"][70, "m"], p=G["t"][70, "p"], y7=O["y"][7, 70], y6=O["y"][6, 70], yp=G["y"][70, "p"], ym=G["y"][70, "m"],
    r7m=100 * R_[7, "m"], r7p=100 * R_[7, "p"], r6m=100 * R_[6, "m"], r6p=100 * R_[6, "p"],
    a4=O["t"][7, 40], b4=O["t"][6, 40], p4=G["t"][40, "p"], m4=G["t"][40, "m"], a5=O["t"][7, 50], b5=O["t"][6, 50], p5=G["t"][50, "p"])

# %% [markdown]
# **Against the measured conversions.** Each run is compared after a shift by one lag for the slow start (between 0 and the time of the first
# sample, smallest RMS). Constants: Table 2 with the energies for 6200.

# %%
print("              printed signs          minus signs        (RMS in points, lag in min)")
for (f, t_) in [(4, 30), (4, 40), (4, 60), (4, 70), (3, 60), (3, 70)]:
    a, b = C[f, t_, "p"], C[f, t_, "m"]
    print(f"Fig. {f}, {t_} C  RMS {a['rms']:5.2f} lag {a['lag']:5.2f}   RMS {b['rms']:5.2f} lag {b['lag']:5.2f}")
_last = lambda f, T: float(DATA[f][DATA[f].T_C == T].sort_values("t_min").conversion_percent.iloc[-1])   # noqa: E731
_end = {T: min(_last(f, T) for f in ("fig3", "fig4")) for T in (60, 70)}
assert all(_end[T] > 100 * G["y"][T, "p"] for T in _end) and _end[60] > 100 * G["y"][60, "m"]
n_plus = sum(C[4, t_, "p"]["rms"] < C[4, t_, "m"]["rms"] for t_ in (30, 40, 60, 70))
say("""At 70 °C the minus signs score better (Fig. 4: <<a:.1f>> against <<b:.1f>> points; Fig. 3: <<c:.1f>> against <<d:.1f>>). At 30, 40 and 60 °C in Fig. 4 the printed
signs score slightly better, so they win at <<n>> of 4 temperatures there. For the 60 °C run of Fig. 3 both are poor and the lag sits at its upper limit. The last
samples lean to the minus signs: after 90 min the four runs of Figs. 3 and 4 at 60 and 70 °C stand at <<e6:.1f>> % or more (60 °C) and <<e7:.1f>> % or more (70 °C), above
the equilibrium yields of the printed signs, <<y6:.1f>> and <<y7:.1f>> %. The runs at 60 °C also end above that of the minus signs, <<z6:.1f>> %, so this does not settle
it. Taken together, the conversions give no verdict on the sign with these constants.
The case for the minus sign rests on p. 1462 and on the constants in Figs. 6 and 7.""",
    e6=_end[60], e7=_end[70], y6=100 * G["y"][60, "p"], y7=100 * G["y"][70, "p"], z6=100 * G["y"][60, "m"],
    a=C[4, 70, "m"]["rms"], b=C[4, 70, "p"]["rms"], c=C[3, 70, "m"]["rms"], d=C[3, 70, "p"]["rms"], n=n_plus)

# %% [markdown]
# ### R4. Table 2 does not redraw Fig. 5
#
# The paper says that Table 2 holds the constants of the fit shown in Fig. 5 (p. 1461); the title of the table calls them
# average constants, and p. 1459 says that the fits gave ranges. If Table 2 is the set behind the drawn curves, the corrected
# Eq. 3 with Table 2 redraws them. Averages need not redraw one fitted curve; this is a possible reason for a gap, not tested
# here. The calculation starts from the composition of the first sample.

# %%
fig, ax = plt.subplots(figsize=(8.4, 4))
tg = np.linspace(0, 86, 300)
for sp, c, i in (("E", "C0", 4), ("GL", "C2", 3), ("TG", "C3", 0), ("DG", "C1", 1), ("MG", "C4", 2)):
    for name, ls in (("Table 2, per minute", "-"), ("Fig. 5 set", ":")):
        ax.plot(tg + 2, F5["sols"][-1].state(F5["names"].index(name))(tg)[:, i], ls, color=c, lw=1.3)
    ax.plot(DATA["fig5"].t_min, DATA["fig5"][sp], "o", color=c, ms=4, label=f"{sp}, drawn curve of Fig. 5")
ax.plot([], [], "k-", label="Table 2")
ax.plot([], [], "k:", label="set that redraws Fig. 5")
ax.set_xlabel("time (min)")
ax.set_ylabel("concentration (mol/L)")
ax.set_xlim(0, 90)
ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.tight_layout()
plt.show()
for n in F5["names"]:
    print(f"{n:24s} RMS {F5['rms'][n]:.4f} mol/L, ester at 88 min {F5['ester'][n]:.3f} mol/L (drawn {F5['drawn']:.3f})")

# %%
gap_c = 100 * (K["y50"].min() - F5["drawn_yield"])
# methanol per mol oil from the charge: 44.3 g of 0.907 wt% NaOH in methanol (32.04 g/mol), 200 g oil
methanol_ratio = [44.3 * (1 - 0.00907) / 32.04 / (200.0 / mw) for mw in (870.0, 885.0)]
say("""Table 2 misses the drawn curves by <<a:.3f>> mol/L (RMS), against a reading error of 0.004. The drawn yield at 88 min is <<y:.1%>>; that is <<g:.1f>> points
below the lowest equilibrium yield at the rounding corners of Table 2. The equations can draw the curves: another set of six constants does so
to <<s:.4f>> mol/L. One changed number is nearly enough, and two different ones do equally well: 5.4 instead of 6 mol
methanol per mol oil (<<m:.4f>>) or $k_3$ = 0.136 instead of 0.215 (<<k:.4f>>). The masses on p. 1458 (200 g oil, 44.3 g methanol
solution) give <<w0:.1f>> to <<w1:.1f>> mol per mol for an oil of 870 to 885 g/mol, which speaks against the first. The cause is not established. The factor of R3 survives both changes (<<r1:.2f>> and <<r2:.2f>>).""",
    a=F5["rms"]["Table 2, per minute"], y=F5["drawn_yield"], g=gap_c, s=F5["rms"]["Fig. 5 set"], m=F5["rms"]["Table 2, methanol 5.4"],
    k=F5["rms"]["Table 2, k3 = 0.136"], r1=Q["ratio"]["meoh5.4"], r2=Q["ratio"]["k3_0.136"], w0=methanol_ratio[0], w1=methanol_ratio[1])
OWN50 = M.inputs(B, DATA)["own"][7, 50]
say("""On the same clock Table 2 reaches 70 % yield at <<t:.1f>> min and the drawn curve at about <<d:.0f>> min. The markers of Fig. 7, also
averages for 50 °C and $N_{Re}$ = 6200, differ from Table 2: $k_3$ <<a:.3f>> against <<b:.3f>>, $k_5$ <<c:.3f>> against <<e:.3f>>.""",
    t=F5["t70_model"], d=F5["t70_drawn"], a=OWN50[2], b=M.inputs(B, DATA)["k50"][2], c=OWN50[4], e=M.inputs(B, DATA)["k50"][4])

# %% [markdown]
# ## Validation
#
# The checks that do not use the figures: the order of the march (from three levels, no exact value needed), its limit against the independent
# check values, the equilibrium yield by the algebraic root against a march to $\theta$ = 2500 mol min/L, and the two conserved sums. The order window of 1.9 to 2.1 is
# claimed for the 70 % target. For a target of 5 % the observed orders leave it (break table).

# %%
V = S["validation"]
CHECK = load_data("check_values.csv", page=PAGE).set_index("name").value
REF = np.array([CHECK["t70_70_p"], CHECK["t70_70_m"]])
oo = observed_orders(lambda n: V["t"][(400, 800, 1600).index(n)], (400, 800, 1600))
print("time to 70 % at 70 C (min), printed | minus")
for n, r in zip((400, 800, 1600), V["t"]):
    print(f"  {n:5d} steps  {r[0]:.7f}  {r[1]:.7f}   error against the check value {r[0] / REF[0] - 1:.1e}  {r[1] / REF[1] - 1:.1e}")
print("self-convergence orders", np.round(V["orders"], 3), "(observed_orders:", np.round(np.ravel(oo["orders"]), 3), "), window 1.9 to 2.1")
e_ = abs(V["t"] / REF - 1)
print("orders against the check values", np.round(np.log2(e_[:-1] / e_[1:]), 3).tolist())
print(f"limit of 800 and 1600 steps against the check values: below 1e-6 (here {abs(V['limit'] / REF - 1).max():.0e})")
print(f"equilibrium, root against long march: below 1e-9 (here {V['eq_gap']:.0e})")
print(f"glyceride sum and ester plus methanol, an identity of the scheme: below 1e-11 (here {V['balance']:.0e})")

# %% [markdown]
# ### Claims and break rows
#
# Each claim is computed again with a defect or a competing reading put in. The values change through the same functions; at least one row must fail each claim.

# %%
def derive(S):
    """The value (and margin) of every claim that the studies in ``S`` can give."""
    D = {}
    if "table1" in S:
        a = S["table1"]
        d, s = a["d"], abs(a["d"])
        D["r1_last_step_negative"] = (int((d[:, 4:] < 0).sum()), abs(d[:, 4:]).min())
        D["r1_other_steps_positive"] = (int((d[:, :4] > 0).sum()), abs(d[:, :4]).min())
        D["r1_outside_band"] = (int(((s < a["lo"]) | (s > a["hi"])).sum()), min(abs(s - a["lo"]).min(), abs(s - a["hi"]).min()))
        D["r1_inside_ln10_band"] = (int(((s > a["lo10"]) & (s < a["hi10"])).sum()), min(abs(s - a["lo10"]).min(), abs(s - a["hi10"]).min()))
        z = a["slope"][:, 4:] / a["se"][:, 4:]
        D["r1_slopes_negative"] = (int((z < 0).sum()), abs(z).min())
        D["r1_slopes_match_n0"] = (int((a["off_n0"] < 0.02).sum()), abs(a["off_n0"] - 0.02).min())
        D["r1_last_step_match_n1"] = (int((a["off_n1"][:, 4:] < 0.02).sum()), abs(a["off_n1"][:, 4:] - 0.02).min())
    if "signs" in S:
        g = S["signs"]
        D.update(r2_t70_50=g["t"][50, "p"], r3_t70_70_printed=g["t"][70, "p"], r3_t70_70_minus=g["t"][70, "m"],
                 r3_ratio_70=g["ratio"][70], r3_t70_30_printed=g["t"][30, "p"], r3_t70_30_minus=g["t"][30, "m"],
                 r3_yeq_70_printed=g["y"][70, "p"], r3_yeq_70_minus=g["y"][70, "m"], r3_t70_only_E5=g["t"][70, "only5"], r3_order_change_30=100 * g["order_change"],
                 r3_ratio_target50=S["scan"]["ratio"][1], r3_ratio_target80=S["scan"]["ratio"][4], r3_ratio_30_target74=g["late"][1] / g["late"][0], r3_gap_5min=100 * S["equal"]["gap5"], r3_cross_min=S["equal"]["cross"])
    if "alternatives" in S:
        q = S["alternatives"]
        r, d = np.array(list(q["ratio"].values())), 100 * np.array([q["dy"][n] for n in q["names"][:12]])
        D.update(r3_alt_ratio_min=r.min(), r3_alt_ratio_next=np.sort(r[:12])[-2], r3_alt_ratio_max=r.max())
        D["r3_verdict_size"] = (int((r[:12] > 1.4).all() and (d > 3).all()), min(abs(r[:12] / 1.4 - 1).min(), abs(d / 3 - 1).min()))
    if "corners" in S:
        c = S["corners"]
        D.update(r3_corner_ratio_min=c["ratio"].min(), r3_corner_ratio_max=c["ratio"].max(), r4_drawn_yield_gap=100 * (c["y50"].min() - F5["drawn_yield"]))
    if "own" in S:
        o = S["own"]
        D.update(r3_own_t70_fig7=o["t"][7, 70], r3_own_rms_fig7_printed=100 * o["rms"][7, "p"], r3_own_rms_fig7_minus=100 * o["rms"][7, "m"],
                 r3_own_rms_fig6_printed=100 * o["rms"][6, "p"], r3_own_rms_fig6_minus=100 * o["rms"][6, "m"])
    if "conversions" in S:
        c = S["conversions"]
        e = np.array([c[4, t, "m"]["rms"] - c[4, t, "p"]["rms"] for t in (30, 40, 60, 70)])
        D.update(r3_fig4_t70_50=c["fig4", 50], r3_fig4_t70_70=c["fig4", 70], r2_t70_50_lag=c["lagged", 50, "p"], r3_fig2_t70=c["fig2"])
        D["r3_fig4_printed_better"] = (int((e > 0).sum()), abs(e).min())
    if "fig5" in S:
        D.update(r4_t70_table2=S["fig5"]["t70_model"], r4_t70_drawn=S["fig5"]["t70_drawn"])
        f = S["fig5"]["rms"]
        D.update(r4_rms_table2=f["Table 2, per minute"], r4_rms_set=f["Fig. 5 set"], r4_rms_methanol=f["Table 2, methanol 5.4"], r4_rms_k3=f["Table 2, k3 = 0.136"])
    if "shunt" in S:
        D["r2_shunt_max_points"] = 100 * S["shunt"]["dy"]
    if "literal" in S:
        D["r2_literal_glycerides"] = S["literal"]
    if "validation" in S:
        v = S["validation"]
        D.update(v_order_min=v["orders"].min(), v_order_max=v["orders"].max(), v_limit_gap=abs(v["limit"] / REF - 1).max(), v_equilibrium_gap=v["eq_gap"], v_balance=v["balance"])
    return D


MARGIN = dict(r1_last_step_negative=1, r1_other_steps_positive=1, r1_outside_band=1, r1_inside_ln10_band=1, r1_slopes_negative=2, r1_slopes_match_n0=0.002,
              r1_last_step_match_n1=0.05, r3_verdict_size=0.01, r3_fig4_printed_better=0.1)
RTOL = dict(r4_rms_set=0.05, r4_rms_methanol=0.02, r4_rms_k3=0.02, r2_shunt_max_points=0.01,
            r3_fig4_t70_50=0.02, r3_fig4_t70_70=0.02, r3_fig2_t70=0.02, r4_t70_drawn=0.02)          # all other values 2e-3
BOUND = dict(v_order_min=dict(min=1.9, basis="theory"), v_order_max=dict(max=2.1, basis="theory"), v_limit_gap=dict(max=1e-6, basis="tolerance"),
             v_equilibrium_gap=dict(max=1e-9, basis="tolerance"), v_balance=dict(max=1e-11, basis="identity"))
for name, x in derive(S).items():
    if isinstance(x, tuple):
        claims.exact(name, x[0], margin=x[1], min_margin=MARGIN[name])
    elif name in BOUND:
        claims.bound(name, x, **BOUND[name])
    else:
        claims.value(name, x, rtol=RTOL.get(name, 2e-3))

# %%
# the rows use shorter ladders to save time; the run without a defect shows that this fails no claim
def ladder_of(study):
    return (200, 400) if study == "validation" else (100, 200)


ROWS = [  # (label, configuration, studies rerun)
    ("minus signs written into both columns of the last step", replace(B, restore_signs=True), ("table1",)),
    ("the two columns of the last step exchanged", replace(B, swap_last_step=True), ("table1",)),
    ("the two columns of k1 at 6200 exchanged", replace(B, swap_first=True), ("table1",)),
    ("second column of k1 at 6200 read as 12,507", replace(B, k1_n1=12507.0), ("table1",)),
    ("natural instead of base-10 logarithms in Figs. 6 and 7", replace(B, log_base=float(np.e)), ("table1", "own")),
    ("temperature axis of Figs. 6 and 7 reversed", replace(B, reverse_T=True), ("table1",)),
    ("k6 = 0.008 instead of 0.007", replace(B, k_scale=(1, 1, 1, 1, 1, 8 / 7)), ("signs", "own", "literal")),
    ("k2 smaller by 10 %", replace(B, k_scale=(1, 0.9, 1, 1, 1, 1)), ("literal", "fig5")),
    ("anchor at 25 C instead of 50 C", replace(B, anchor=25.0), ("signs",)),
    ("minus sign on E5 only", replace(B, minus=tuple(M.ONLY5)), ("signs", "alternatives", "own")),
    ("minus sign on E6 only", replace(B, minus=tuple(M.ONLY6)), ("signs", "alternatives", "conversions")),
    ("initial oil concentration 1.0 instead of 0.82 mol/L", replace(B, c0=1.0), ("signs", "own", "shunt")),
    ("methanol 9 instead of 6 mol per mol oil", replace(B, methanol=9.0), ("signs", "corners", "fig5")),
    ("half unit of Table 2 taken as 0.002", replace(B, half_unit=0.002), ("corners",)),
    ("no lag for the slow start", replace(B, use_lag=False), ("conversions",)),
    ("Fig. 5 started from pure oil at the first sample", replace(B, fig5_from_oil=True), ("fig5",)),
    ("k7 ten times smaller", replace(B, k7_scale=0.1), ("shunt",)),
    ("backward Euler", replace(B, scheme="euler"), ("validation",)),
    ("BDF2 weights of a constant step on the stretched grid", replace(B, scheme="constant"), ("validation",)),
    ("order test at a target yield of 5 %", replace(B, target=0.05), ("validation",)),
    ("k4 larger by 1 % in the march only", replace(B, march_k4=1.01), ("validation",)),
    ("K2 inverted in the equilibrium root only", replace(B, root_invert_k2=True), ("validation",)),
    ("Figs. 2, 4 and 5 read 1 point too high", replace(B, read_shift=1.0), ("conversions", "fig5")),
    ("d[TG]/dt as printed in Eq. 3", replace(B, literal=True), ("validation",)),
]
claims.define_rows([r for r, _, _ in ROWS])
BREAK = []
TIMES["claims"] = time.time() - T_START


def broken(cfg, only):
    """The claims under ``cfg`` on the short ladder."""
    out = {}
    for study in only:
        for n, x in derive(run(replace(cfg, levels=ladder_of(study)), (study,))).items():
            out[n] = x[0] if isinstance(x, tuple) else x
    return out


def off(name, x):
    """Distance of ``x`` from the claim, as a fraction of what the claim allows (values only)."""
    c = claims.metrics[name]
    return abs(x / c["value"] - 1) / c["rtol"] if c["kind"] == "value" else float(x != c["value"]) if c["kind"] == "exact" else 0.0


short = broken(B, tuple(STUDIES))
moved = max(off(n, x) for n, x in short.items())
print(f"no defect, short ladders: no value moves by more than 5 % of its tolerance and no count changes (here {100 * moved:.1f} %)")
assert moved < 0.05 and short["v_limit_gap"] < 1e-6
for row, cfg, only in ROWS:
    for name, x in broken(cfg, only).items():
        if cfg.target != B.target and not name.startswith("v_order"):
            continue                                     # the reference belongs to the 70 % target
        BREAK.append((row, name, x, claims.breaks(row, name, x)))
print(f"{'injected defect or competing reading':<62} failed  examples (claim: value with the defect)")
for r, _, _ in ROWS:
    hit = [(n, x) for q, n, x, c in BREAK if q == r and c]
    print(f"{r:<62} {len(hit):4d}    " + "; ".join(f"{n}: {x:.4g}" for n, x in hit[:3]))
_open = sorted(set(claims.metrics) - {n for _, n, _, c in BREAK if c})
print(f"\n{len(ROWS)} rows, {len(claims.metrics)} claims; claims that no row fails: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s, of which {time.time() - T_START - TIMES['claims']:.0f} s for the break table)")

# %% [markdown]
# ## What pymrm adds
#
# Little. The model is a batch of six ordinary differential equations, which `scipy.integrate.solve_ivp` solves as well. pymrm supplies
# one implicit march for many sets of constants at once (`NumJac` with the species on the last axis, `newton`), and the
# root and order checks (`checks.find_roots`, `checks.observed_orders`).
#
# The paper itself says that both constants of the last step fall with temperature (p. 1462). What this page works out is that Table 1 does not
# show it, that p. 1460 and p. 1461 read the numbers as positive, and what the difference does to a calculated batch. The later literature
# was not surveyed for this point.

# %% [markdown]
# ## Reuse
#
# - **Another temperature or methanol ratio:** `time_to_yield(T, target, k50, E, signs, methanol, c0)`. Give `c0`, the initial oil
#   concentration, yourself when you change the methanol ratio: the default of 0.82 mol/L belongs to 6:1 and is used without a warning. You must name the signs: `MINUS` follows p. 1462, `PRINTED` follows Table 1. The
#   function stops with an error outside 30 to 70 °C and for a target above the equilibrium yield. The constants were measured at 6 mol methanol per mol oil
#   and 0.20 wt% sodium hydroxide on oil only. Another methanol ratio is an extrapolation of the rate law. Eq. 3 has no catalyst term, and the paper gives no
#   correction for another catalyst loading.
# - **Run both signs** and report the difference if your conclusion depends on a temperature other than 50 °C.
# - **Take the $n = 0$ columns of Table 1** (R1).
# - **At 30, 40, 50, 60 or 70 °C you need no energy:** pass the six constants of Fig. 7 for that temperature as `k50` with `E = np.zeros(6)`; the sign
#   then plays no part. At 30 °C these constants give an equilibrium yield just below 70 %, so the function stops for that target.

# %%
dT = {T_: M.time_to_yield(T_, 0.7, k50, E62, M.MINUS) / M.time_to_yield(T_, 0.7, k50, E62, M.PRINTED) - 1 for T_ in (45.0, 55.0, 60.0)}
say("""- **The minutes start after the slow first region.** Add the lag of your own mixer. The error of the tables changes direction with temperature.
With the minus signs and the fitted lag they reach 70 % after <<p4:.0f>>, <<p5:.0f>>, <<p6:.1f>> and <<p7:.1f>> min at 40, 50, 60 and 70 °C, where Fig. 4 has
about <<q4:.0f>>, <<q5:.0f>>, <<q6:.1f>> and <<q7:.1f>> min. At 30 °C they give <<p3:.0f>> min, but the run of Fig. 4 stands at <<y3:.0f>> % after 90 min. Do not carry the misfit at
one temperature over to another. The sign changes the time by <<c:.0%>> at 45 °C, <<d:.0%>> at
55 °C and <<e:.0%>> at 60 °C.
- **Related pages:** `C2.26` (a batch network with humin side steps), `C1.5` (why a rate constant is best given at a reference temperature
inside the data), `C2.19` and `C2.8` (other papers whose printed rate constants are tested against their own tables).""",
    p3=L_[30, "m"], p4=L_[40, "m"], p5=L_[50, "m"], p6=L_[60, "m"], p7=L_[70, "m"], q4=C["fig4", 40], q5=C["fig4", 50], q6=C["fig4", 60], q7=C["fig4", 70],
    y3=C["end4", 30][1], c=abs(dT[45.0]), d=abs(dT[55.0]), e=abs(dT[60.0]))

# %%
for T_ in (40, 50, 60, 70):
    print(f"{T_} C, constants of Fig. 7, no energy: 70 % yield after {M.time_to_yield(float(T_), 0.7, OWN[7, T_], np.zeros(6), M.MINUS):.1f} min")
for T_, m_, c_ in ((45.0, 6.0, 0.82), (65.0, 6.0, 0.82), (65.0, 9.0, 0.75)):
    a, b = (M.time_to_yield(T_, 0.7, k50, E62, s, methanol=m_, c0=c_) for s in (M.PRINTED, M.MINUS))
    print(f"{T_:.0f} C, methanol {m_:.0f}:1, {c_} mol/L oil: 70 % yield after {a:.2f} min (as printed), {b:.2f} min (minus signs)")
try:
    M.time_to_yield(80.0, 0.7, k50, E62, M.MINUS)
except ValueError as err:
    print("ValueError:", err)

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

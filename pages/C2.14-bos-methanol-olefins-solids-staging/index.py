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
# title: "Bos, Tromp and Akse (1995): what a second solids stage does in a methanol-to-olefins fluidised bed"
# description: "The staged fluidised bed of Bos, Tromp and Akse, with the coke balance closed: for two equal stages at 99 % conversion with the gas meeting the older catalyst first, little of the ethene gain is left at equal solids residence time and about two points at equal mean coke in the bed; the other two gas paths lose at equal residence time."
# categories: [sec:C, struct:S2, struct:S7, struct:S11, tier:T1, data:tier4]
# date: 2026-12-23
# ---
#
# # Bos, Tromp and Akse (1995): what a second solids stage does in a methanol-to-olefins fluidised bed
#
# **Catalog ID:** `C2.14` · **Structures:** `S2`, `S7`, `S11` · **Tier:** T1
#
# **Coked methanol-to-olefins catalyst turns a larger share of the methanol into ethene, so Bos, Tromp and Akse (1995) proposed to pass the catalyst of a fluidised bed through two mixed stages in series. Their formula gives the whole bed the coke of the catalyst that leaves the second stage; at a residence time of 30 min that catalyst would carry away more than twice the coke that the gas lays down. With a coke balance that closes, two equal stages raise the ethene selectivity over that of one stage with the same residence time by 0.9 percentage point if the methanol meets the older catalyst first (the formula gives 6.0), and lower it if the gas is split or meets the fresh catalyst first. At equal mean coke in the bed, the basis the paper names for its Fig. 8, the first of these gas paths gains about 2 points; the split gas gains there too, but needs more catalyst than one stage. All of this is calculated with the paper's rate constants at 99 % methanol conversion; no staged bed was measured.**

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.6"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.14-bos-methanol-olefins-solids-staging"  # equals the page directory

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
# Imports. pymrm (in model.py): ConvFluxTVD, construct_div, NumJac, BlockLayout and newton for the
# population balance; checks.check_jacobian, checks.observed_orders and checks.find_roots.
import contextlib
import io
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
SPENT = {}


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


def table(head, rows):
    """A Markdown table from formatted cells."""
    lines = ["| " + " | ".join(r) + " |" for r in (head, ["---"] * len(head), *rows)]
    display(Markdown("\n".join(lines)))


# %% [markdown]
# ## Background
#
# Methanol turns into ethene, propene and butenes over the zeolite-like catalyst SAPO-34. Coke fills the
# catalyst within minutes. It slows every reaction, but the three that make ethene least (Table 2), so old catalyst
# turns the largest share of the methanol into ethene. In a fluidised bed with circulation to a regenerator the catalyst has a spread of ages, and
# the selectivity is an average over that spread.
#
# Bos, Tromp and Akse fitted twelve rate constants to pulse experiments and used them to choose a reactor. For
# a mixed bed they average the rate constants over the ages of the catalyst and warn against
# using the mean coke content instead. They then propose two solids stages in series: "To suppress
# contact between fresh catalyst and methanol feed, staging of the solids is preferred" (p. 3815).
#
# The page asks how much ethene the second stage brings when the same constants are used in a bed whose coke balance closes. It is written for readers who design or model a fluidised bed
# with a coking catalyst.

# %% [markdown]
# ## The published model
#
# **Kinetics (Eqs. 1, 6, 9, 17 to 21; Fig. 2; Table 2).** With $w$ in kg CH2 per kg CH2 fed, $m$, $p$ and $b$ the
# values of methanol, propene and the C4 lump, and $P^*$ the inlet partial pressure of methanol (Eq. 10):
#
# $$\frac{dw}{d\tau^*} = S\,r,\qquad r_i = k_i m P^*\ (i = 1..7),\quad r_8 = k_8\,p\,m P^{*2},\quad r_{9..11} = k_i\,p P^*,\quad
#   r_{12} = k_{12}\,b\,m P^{*2},\qquad k_i = k_{i0}e^{-\alpha_i c}.$$
#
# Methanol gives CH4, C2=, C3=, C3, C4, C5 and coke (1 to 7); propene gives C2=, C3, coke and C4 (8 to 11); C4
# gives C2= (12). $\tau^*$ is the contact time in kg catalyst h per kg methanol, $c$ the coke content in wt%.
#
# **Coke on a particle (Eqs. 23, 31 to 34).** In a mixed bed a particle collects coke from the mean gas:
# $dc/dt = 100 f (k_7\langle m\rangle + k_{10}\langle p\rangle)P^*$ with $f = 14/32$. The paper
# leaves the propene term out of the coke history and takes one log-mean methanol pressure for the whole bed.
#
# **One stage (Eq. 37).** Every rate constant is averaged over the ages of a mixed vessel,
# $\bar k_i = \int_0^\infty k_i(c(t))\,e^{-t/\tau_{cat}}\,dt/\tau_{cat}$.
#
# **Two stages (Eq. 38).** With $t_s$ the solids residence time per stage, the paper uses one set of constants for the bed:
#
# $$\bar k_i = \int_0^\infty k_i(c(t))\,\frac{t}{t_s}\,e^{-t/t_s}\,\frac{dt}{t_s}.$$
#
# In words: this is the age distribution of the catalyst that **leaves** the second stage. The first stage, which
# holds half of the catalyst, holds younger particles.
# This is the page's reading: the paper prints one set of constants "for a two-stage fluidized-bed" (p. 3815) and
# does not discuss the ages in the first stage.

# %% [markdown]
# ### What the page puts beside it
#
# **The ages in the bed.** The ages in a steady vessel follow from the ages at its exit (Danckwerts 1953, Eq. 5,
# p. 3). For two equal mixed stages the bed holds $\frac12$ of Eq. 37 at $t_s$ and $\frac12$ of Eq. 38. The page calls
# this the averaged bed.
#
# **A coke balance for the bed.** What the catalyst carries out must equal what the gas lays down:
# $(\tau^*/\tau_{cat})\,c_{out}/100 = f\,w_{coke}$. If both stages coke at one rate, as with the
# paper's one mean methanol pressure, and coke comes from methanol only, Eq. 38 gives
#
# $$\frac{\text{coke leaving}}{\text{coke made}} = \frac{e_1+e_2}{2e_2},\quad e_1 = \frac{e^{1/x}E_1(1/x)}{x},\quad e_2 = \frac{1-e_1}{x},\quad
#   x = 100 f\alpha_7 k_{70}\langle m\rangle P^* t_s ,$$
#
# where $e_1$ and $e_2$ are the averages of $e^{-\alpha_7 c}$ in stage 1 and stage 2. Stage 2 is older, so $e_2 < e_1$ and
# the ratio exceeds 1.
#
# **The closed bed.** Each stage cokes at its own gas composition. With $n_j(c)$ the density of the
# catalyst of stage $j$ over the coke content,
#
# $$\frac{d(v_j n_j)}{dc} = \frac{n_{j-1}-n_j}{t_j},\qquad v_j = 100 f\,g_j\,e^{-\alpha_7 c},\qquad
#   g_j = P^*\left(k_{70}\langle m\rangle_j + k_{10,0}\langle p\rangle_j\right),$$
#
# with fresh catalyst entering stage 1 at $c = 0$, and the gas in plug flow through the averaged constants of each stage. A population
# balance of this kind for the coke content in methanol-to-olefins beds is given by Li et al. (2019): Eq. 10
# (p. 1151) for a mixed bed, with its solution for any coke distribution of the inflow in Eq. 11, and two connected
# beds in Eqs. 38 to 42 (p. 1155), and they name the limit without back mixing between the two beds (p. 1156), which is
# two stages in series. They note (p. 1150) that averaging over ages gives the same result
# for a steady mixed bed fed with catalyst of one coke content.
#
# **Three gas paths.** The paper speaks of two reactors that "can be placed in series (which may actually be two
# circulating sections within one vessel)" (p. 3815). It does not print how the gas passes the two stages. The page computes three (CHOSEN):
# *older catalyst first* (stage 2, then stage 1), *fresh catalyst first*, and *gas split* equally over the
# stages. Older catalyst first is the path that fits the purpose quoted above, and the paper calls
# countercurrent contact the best way to reach it (p. 3812).

# %% [markdown]
# ## Parameters and assumptions

# %%
DATA = {k: load_data(f"bos1995-{k}.csv", page=PAGE) for k in ("table1", "table2", "fig5", "fig6", "fig8")}
C0 = M.Config()
_t2 = DATA["table2"]
assert tuple(_t2.k0) == M.K0 and tuple(_t2.alpha) == M.ALPHA, "model.py must carry Table 2 as typed"
print("Table 2 (p. 3812): k0 in 1/(h bar), reactions 8 and 12 in 1/(h bar2); alpha in 1/wt%")
print(_t2[["reaction", "reactant", "product", "k0", "alpha"]].to_string(index=False))
print(f"\ninlet methanol pressure P* = {C0.p_in} bar, conversion {C0.conv:.0%}, f = 14/32 = {C0.kin.f}")

# %% [markdown]
# - **Taken from the paper:** Table 2 at 450 °C; 99 % methanol conversion; a total pressure of 1.7 bar (p. 3812);
#   isothermal operation; gas in plug flow; two equal mixed stages (Eq. 38 has one residence time per stage); fresh catalyst without coke.
#   The paper dilutes the catalyst fourfold with binder in its reactors (p. 3811); the page counts pure catalyst, so an absolute mass of
#   solids is four times larger. Selectivities, coke contents and ratios do not change.
# - **Inferred:** pure methanol feed, so $P^* = 1.7$ bar for the beds. The paper does not print $P^*$ for them. With 1.7 bar the model meets the printed sentence
#   on the one-stage bed (R2); with 1.4 bar it does not.
# - **CHOSEN by the page:** the three gas paths, coke from propene in the coke history of the closed bed,
#   and every threshold in the claims table.
# - **Total residence time.** All residence times are totals over the stages; per stage it is half.
# - **Points.** Selectivity is a percentage of the converted CH2, coke included, except for Table 1, which leaves coke out.

# %% [markdown]
# ## The data
#
# Table 1 holds the only measurements the page uses: selectivities of pulses over catalyst with four coke
# contents. Tables 1 and 2 are typed from the page images. Figs. 5, 6 and 8 are DIGITISED and show **curves that the paper
# computed**, not measurements. Fig. 8 does not print the residence times of its markers. The
# page takes 1, 5, 15, 30 and 60 min in order, because the one-stage ethene values are those of Fig. 6; for two stages that is an assumption.
#
# **Left out of the page.** Fig. 1 (yields against time on stream), Fig. 3 (the paper's fit to its pulse experiments), Fig. 4 (coke profiles
# in a fixed bed; the check values below include two fronts), Fig. 7 (a turbulent bed with the selectivities of Fig. 6) and the bed volumes,
# of which R2 compares only the growth in Fig. 6.

# %%
for _f in [f"bos1995-{k}.csv" for k in DATA] + ["check_values.csv"]:
    print(cite_data(load_meta(_f, page=PAGE)).replace("\u2014", "|"))
print({k: len(v) for k, v in DATA.items()}, "rows per file")

# %% [markdown]
# ## PyMRM implementation
#
# Eqs. 37 and 38, the averaged bed and the coke ratio are quadratures. They need no pymrm. The closed bed is solved twice, by
# two routes that share the constants but no unknowns and no grid:
#
# - **Dose route** (NumPy). Because $\alpha_{10} = \alpha_7$, the coke content depends only on the dose
#   $\int g\,dt$. The averages are quadratures over the ages in the two stages, the gas is solved by collocation, and Newton finds the
#   dose rate of each stage.
# - **Population balance** (pymrm, class `StagedBed`). `ConvFluxTVD` carries the catalyst along the coke axis and the gas along
#   the bed, `construct_div` closes both balances, `NumJac` gives the reaction Jacobian, and `BlockLayout` joins the distribution,
#   the gas, the averaged constants, the dose rates and $\tau^*$ in one system for `newton`.
#   The coking average is taken from the face fluxes, so coke out equals coke made on every grid.
#   The first solve uses first-order upwind from a gamma distribution of ages; van Leer starts from that solution.
#
# The function `check_rows` recomputes every row of an independent check table (NumPy and SciPy, no pymrm, no code of this
# page) before the first result. The rows of the one-stage, older-first and fresh-first beds are recomputed here with the population balance, by
# a different scheme. The rows of Eqs. 37 and 38, of the averaged and the split bed and the rate rows use the
# same quadratures as the page and guard the transcription only.

# %%
_s = time.time()
CV = M.check_rows()
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(CV, page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")
JAC = M.jacobian_gap(C0.kin)
assert JAC < 1e-3
print(f"Jacobian of the population balance against finite differences: relative mismatch below 1e-3 (here {JAC:.1e})")
SPENT["check values"] = time.time() - _s

B = {}
for _name in M.STUDIES:
    _s = time.time()
    B.update(M.run(C0, (_name,), DATA))
    SPENT[_name] = time.time() - _s
T = np.array(M.TIMES)

# %% [markdown]
# ## Results
#
# ### R1. The kinetics against the measured pulses
#
# Table 2 was fitted to Table 1, so this is a check of the transcription and of the basis, not a test of the kinetics.

# %%
say("""With $P^*$ = 0.6 bar the model misses the <<n:d>> measured selectivities of Table 1 by <<a:.2f>> points rms, and with 0.625 bar by
<<b:.2f>>. The ethene error depends on the coke content: on average <<e0:+.1f>> points without coke and <<e1:+.1f>> at the next coke content. The riser of Fig. 5
(gas and catalyst in co-current plug flow, Eq. 23, DIGITISED) is redrawn to <<c:.2f>> points rms over <<m:d>> markers.""",
    n=B["n_table1"], a=B["c1_rms_060"], b=B["c1_rms_0625"], e0=B["ethene_error_060"][0], e1=B["ethene_error_060"][1], c=B["c2_rms"], m=B["n_fig5"])

# %% [markdown]
# ### R2. One mixed stage against the drawn curves

# %%
_f6, _f8 = DATA["fig6"], DATA["fig8"]
_tt = np.geomspace(0.7, 90, 60)
_one = [M.paper_bed(C0.kin, "eq37", t) for t in _tt]
_two = [M.paper_bed(C0.kin, "eq38", t) for t in _tt]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for key, col, lab, colr in (("E", "S_C2H4", "ethene", "C0"), ("Pr", "S_C3H6", "propene", "C1"), ("C4", "S_C4", "C4", "C2")):
    ax[0].plot(_tt, [d[key] for d in _one], color=colr, label=f"{lab}, Eq. 37")
    ax[0].plot(_f6.tau_cat_min, _f6[col], "o", color=colr, mfc="none")
ax[0].set(xlabel="solids residence time, min", ylabel="selectivity, % of converted CH2", title="One stage; circles: Fig. 6, DIGITISED")
ax[0].legend(loc=(0.55, 0.36), fontsize=8)
for d, s, lab, colr in ((_one, 1, "one stage, Eq. 37", "C0"), (_two, 2, "two stages, Eq. 38", "C3")):
    ax[1].plot([q["cex"] for q in d], [q["E"] for q in d], color=colr, label=lab)
    _m = _f8[_f8.stages == s]
    ax[1].plot(_m.coke_wt_pct, _m.S_C2H4, "o", color=colr, mfc="none")
ax[1].set(xlabel="coke on the leaving catalyst, wt%", ylabel="ethene selectivity, %", xlim=(3, 18.5), ylim=(32, 61),
          title="Circles: Fig. 8, DIGITISED")
ax[1].legend()
plt.tight_layout()
plt.show()

# %%
say("""For one stage the paper prints that ethene and propene are equal at "roughly 7 min" and 8.2 wt% coke (p. 3815). The model gives
<<t:.2f>> min and <<c:.2f>> wt%. The curves of Fig. 6 are redrawn to <<g6:.2f>> points rms (15 values), with propene too high by up to <<p:.1f>> points, and the
one-stage markers of Fig. 8 to <<g8:.2f>> (5 ethene and 5 coke values). That is more than the reading error of about 0.1 (0.2 at 5 min), so Table 2
is not exactly what drew the figures. The cause is not established. Misfits of this size sit in the absolute level; the gains below are differences between two beds with the
same constants, and R6 repeats them with constants that redraw the figures more closely.

At a fixed ethene production the bed volume goes as contact time over ethene selectivity. The bed volumes of Fig. 6 grow by a factor <<vf:.1f>>
from 1 to 60 min, those of Table 2 by <<cf:.1f>>, so the page's catalyst savings are less certain than its selectivities.""",
    t=B["c3_minutes"], c=B["c3_coke"], g6=B["d1_fig6_rms"], p=B["d1_fig6_gap"][:, 1].max(), g8=B["d1_fig8_rms"], vf=B["volume_factor"],
    cf=B["contact_factor"])

# %% [markdown]
# ### R3. What Eq. 38 does to the coke balance

# %%
table(["total solids residence time, min", *[f"{t:g}" for t in T]],
      [["coke leaving / coke made, Eq. 38", *[f"{x:.3f}" for x in B["ratios"]]],
       ["the same, both stages averaged", *[f"{x:.3f}" for x in B["averaged"]]]])
say("""With Eq. 38 for the whole bed, and with the paper's one mean methanol pressure, the catalyst carries away <<a:.2f>> to <<b:.2f>> times the coke that the gas lays
down, <<c:.2f>> times at 30 min. The closed form (methanol coke only) gives <<d:.4f>> there. Averaging over both stages closes the balance to
<<e:.4f>>; that rest is the coke from propene, which the paper leaves out of the coke history (p. 3814).

The text of p. 3815 introduces Eq. 38 as the calculation of the rate constants "for a two-stage fluidized-bed", with $\\tau_{cat}$ the time per stage. At the coke contents of the first four
two-stage markers of Fig. 8, Eq. 38 gives gains of <<g0:.2f>>, <<g1:.2f>>, <<g2:.2f>> and <<g3:.2f>> points; the figure shows
<<h0:.2f>>, <<h1:.2f>>, <<h2:.2f>> and <<h3:.2f>> (rms <<r:.2f>>; the averaged bed misses by <<ra:.2f>>). The fifth marker lies beyond the one-stage curve.""",
    a=B["c4_ratio_min"], b=B["c4_ratio_max"], c=B["c4_ratio_30"], d=B["c6_ratio_30"], e=B["c5_gap_max"], r=B["c7_rms"], ra=B["fig8_rms"]["avg"],
    **{f"g{i}": x for i, x in enumerate(B["fig8_gains"]["eq38"])}, **{f"h{i}": x for i, x in enumerate(B["fig8_drawn"])})

# %% [markdown]
# **Does another reading of the two-stage curve fit Fig. 8?** Table 2 does not redraw the figure exactly, so the page frees four constants ($\alpha_7$, $k_{70}$,
# $P^*$ up to the total pressure of 1.7 bar, and a coke content at which coking stops) separately for each reading and scores the ten markers of both
# curves. The starting points come from a search with five to seven starts per reading, made outside the page; a better minimum for a losing reading is
# not excluded. Three further readings (both stages averaged with the mean coke, fresh catalyst first, and older catalyst first with the coke of
# the leaving catalyst) are not refitted here.

# %%
_rows = []
for _n, _q in B["refits"].items():
    _l = B["refits_locus"].get(_n)
    _rows.append([_n, f"{_q['rms']:.2f} ({_q['worst']:.2f})", f"{_l['rms']:.2f} ({_l['worst']:.2f})" if _l else "same as above"])
table(["reading of the two-stage curve / coke on the axis", "ethene and coke at 1 to 60 min, 20 values: rms (largest)",
       "ethene at the drawn coke, no times used, 10 values: rms (largest)"], _rows)
say("""With four constants freed, Eq. 38 for the whole bed, with the coke of the leaving catalyst on the axis, redraws Fig. 8 with rms <<a:.2f>> with
the times and <<b:.2f>> without, against <<c:.2f>> and <<d:.2f>> for the best other reading, which gives each stage its own ages at one mean methanol
pressure. The figure therefore favours Eq. 38 for the whole bed but does not decide alone; the wording of p. 3815, one set of rate constants
"for a two-stage fluidized-bed", points the same way. These fits only rank readings; the constants they
return are not meant for use.

Two observations need no fit. They take the two-stage markers at 1, 5, 15, 30 and 60 min in total. At equal residence time every bed here that counts both stages
holds at least <<h:.2f>> wt% less coke than one stage, while the drawn two-stage markers lie <<s0:.2f>> to <<s1:.2f>> wt% to the right of the one-stage ones. And the paper says that at the same average coke the two-stage
reactor needs "a somewhat larger bed volume" (p. 3815): Eq. 38 needs <<v0:.2f>> to <<v1:.2f>> times the catalyst of one stage, the closed bed with the older
catalyst first <<w0:.2f>> to <<w1:.2f>> times.""",
    a=B["c23_formula"], b=B["c23_formula_locus"], c=B["c23_rival"], d=B["c23_rival_locus"], h=np.floor(-100 * B["d2_counted_high"]) / 100, s0=B["d2_shift_low"],
    s1=B["d2_shift_high"], v0=min(x[1] for x in B["coke_table"]["eq38"]), v1=max(x[1] for x in B["coke_table"]["eq38"]),
    w0=min(x[1] for x in B["coke_table"]["counter"]), w1=max(x[1] for x in B["coke_table"]["counter"]))

# %% [markdown]
# ### R4. The closed bed with three gas paths, equal residence time

# %%
_g = B["gains"]
_lab = {"formula": "Eq. 38 for the whole bed", "counted": "both stages averaged, one gas pressure", "counter": "closed, older catalyst first",
        "split": "closed, gas split", "co": "closed, fresh catalyst first"}
table(["gain in ethene over one stage, points; total residence time, min", *[f"{t:g}" for t in T]],
      [[_lab[k], *[f"{x:+.2f}" for x in _g[k]]] for k in _lab] + [["catalyst saved, older first, %", *[f"{100 * x:.1f}" for x in B["saved"]]]])
say("""At equal total residence time and with two equal stages, only the bed whose gas meets the older catalyst first gains. Its gain is <<a:.2f>> to <<b:.2f>> points at
the five times and peaks at <<p:.3f>> point at <<tp:.1f>> min (bounded search between 1 and 60 min). The formula gives <<f:.2f>> at 30 min. The other two paths and
the averaged bed lose at every one of 25 times scanned between 1 and 60 min. The bed with the older catalyst first needs <<s0:.1f>> to <<s1:.1f>> % less catalyst than one stage.

"Two equal stages" matters: with the gas meeting the fresh catalyst first, a very small first stage (0.5 or 1 % of the catalyst) gains <<c0:.2f>> to <<c1:.2f>> points at 30 and 60 min.
With the older catalyst first the best division has <<ph:.0f>> % of the catalyst in stage 1 and gains <<bs:.2f>> points at 30 min.""",
    a=B["c9_min"], b=B["c9_max"], p=B["c9_peak"], tp=B["c9_peak_min"], f=B["c9_formula_30"], s0=np.floor(1000 * B["c11_min"]) / 10, s1=np.ceil(1000 * B["c11_max"]) / 10,
    c0=min(B["small_first"].values()), c1=max(B["small_first"].values()),
    ph=100 * B["c24_split_share"], bs=B["c24_split_gain"])

# %% [markdown]
# ### R5. Equal mean coke, the comparison the paper draws

# %%
_ct = B["coke_table"]
_name = {"eq38": "Eq. 38 for the whole bed", "counter": "closed, older catalyst first", "split": "closed, gas split", "co": "closed, fresh catalyst first"}
table(["gain at equal mean coke, points (catalyst over that of one stage); coke, wt%", *[f"{x:g}" for x in M.COKE_POINTS]],
      [[_name[k], *[f"{g:+.2f} ({r:.2f})" for g, r in _ct[k]]] for k in _name])
say("""Here staging pays. The bed with the older catalyst first gains <<a:.2f>> to <<b:.2f>> points between 4.1 and 15.8 wt% (largest at <<at:.1f>> wt%), the formula <<c:.2f>> to
<<d:.2f>>. The two agree at <<x:.2f>> wt%, so below that the formula understates the gain. At 8.2 wt%, where the paper has equal ethene and propene in one stage, most of the
gain is left: <<e:.1f>> of <<f:.1f>> points. The split bed gains too, with more catalyst. The bed with the fresh catalyst first loses at all seven coke contents.

What is held equal decides the number. At 30 min the bed with the older catalyst first gains <<b0:+.2f>> points over a single stage with the same residence time, <<b1:+.2f>> over one with
the same mean coke, <<b2:+.2f>> over one with the same amount of catalyst, and <<b3:+.2f>> against one whose leaving catalyst has the same coke.
For the closed beds mean coke is that of the whole bed; for the formula it is the coke of the leaving catalyst, which the formula gives to the whole bed.""",
    a=B["c12_counter_low"], b=B["c12_counter_top"], at=B["c12_counter_top_at"], c=B["c12_formula_low"], d=B["c12_formula_high"], x=B["c12_cross"],
    e=_ct["counter"][2][0], f=_ct["eq38"][2][0], b0=B["c9_gain_30"], b1=B["c12_bed_coke"], b2=B["c12_size"], b3=B["c12_leaving_coke"])

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
_style = {"formula": ("C3", "-"), "counter": ("C0", "-"), "split": ("C1", "--"), "co": ("C2", "-."), "counted": ("0.5", ":")}
for k, (col, ls) in _style.items():
    ax[0].plot(T, _g[k], ls, color=col, marker="o", ms=4, label=_lab[k])
ax[0].set(xscale="log", xlabel="total solids residence time, min", ylabel="ethene gain over one stage, points", title="Equal residence time")
ax[0].set_xticks(T, [f"{t:g}" for t in T])
ax[0].legend(fontsize=8)
for k, q in (("eq38", "formula"), ("counter", "counter"), ("split", "split"), ("co", "co")):
    ax[1].plot(M.COKE_POINTS, [x[0] for x in _ct[k]], _style[q][1], color=_style[q][0], marker="o", ms=4)
_m2, _m1 = _f8[_f8.stages == 2], _f8[_f8.stages == 1]
ax[1].plot(_m2.coke_wt_pct[:4], B["fig8_drawn"], "s", color="k", mfc="none", label="Fig. 8, DIGITISED")
ax[1].set(xlabel="mean coke content, wt%", ylabel="ethene gain over one stage, points", title="Equal mean coke")
ax[1].legend(fontsize=8)
for a in ax:
    a.axhline(0, color="k", lw=0.8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### R6. How far the numbers depend on the constants, the conversion and the pressure
#
# Besides Table 2 the page uses three sets that redraw the paper's curves more closely: $\alpha_7$ = 0.246 (with
# $\alpha_{10}$), $k_{70}$ = 46.3, and $\alpha_7$ = 0.226 with a ceiling of 18 wt% where coking stops, on the particle and in the gas.

# %%
_a7, _k7 = C0.kin.a[6], C0.kin.k[6]
_inlet = [np.log1p(_a7 * 100 * C0.kin.f * _k7 * 0.6 * t) / _a7 for t in (0.4, 2.0)]    # coke at the inlet, P* = 0.6 bar, t in h
say("""Fig. 4A of the paper draws a flat plateau at 19 wt% coke from 0.4 to 2 h. Table 2 without a ceiling gives <<a:.1f>> wt% at the inlet at 0.4 h
and <<b:.1f>> at 2 h (with $P^*$ = 0.6 bar, assumed), so no plateau. The paper's text mentions no coke ceiling.""", a=_inlet[0], b=_inlet[1])

# %%
_fit = {n: M.run(replace(C0, kin=k), ("drawn",), DATA) for n, k in M.constant_sets(C0.kin).items()}
table(["one stage against the DIGITISED markers, rms", *_fit],
      [["Fig. 6, 15 selectivities, points", *[f"{d['d1_fig6_rms']:.2f}" for d in _fit.values()]],
       ["Fig. 8, 5 ethene and 5 coke values", *[f"{d['d1_fig8_rms']:.2f}" for d in _fit.values()]]])
table(["constants", "time, min", "equal time: Eq. 38", "equal time: older first", "equal mean coke: Eq. 38", "equal mean coke: older first"],
      [[n, f"{t:g}", *[f"{d[k]:.2f}" for k in ("time_formula", "time_counter", "coke_formula", "coke_counter")]] for (n, t), d in B["sets"].items()])
_r = B["reach"]
table(["methanol conversion, 30 min, older catalyst first", *[f"{100 * z:g} %" for z in _r]],
      [["gain at equal time, points", *[f"{x[0]:+.2f}" for x in _r.values()]], ["gain at equal mean coke, points", *[f"{x[1]:+.2f}" for x in _r.values()]]])
_z = B["zero_conversion"]
table(["total residence time, min", *[f"{t:g}" for t in T]], [["conversion where the gain at equal time vanishes, %", *[f"{100 * _z[t][0]:.1f}" for t in M.TIMES]]])
say("""At equal residence times of 5, 30 and 60 min the closed bed gains <<a:.2f>> to <<b:.2f>> points over the four sets, at most <<c:.0%>> of what the formula gives with the same
constants. At equal mean coke the shortfall against Eq. 38 is not robust: with the ceiling at 60 min the closed bed gains more than the formula. The set with a
ceiling gains <<l:.1f>> to <<u:.1f>> points at equal mean coke at 30 and 60 min.

The rate constant of coking from methanol, $k_{70}$, is printed as 30 with a standard deviation of 42 (Table 2). With 30 plus 42 the closed bed with the
older catalyst first gains <<k:.2f>> points at 30 min and equal time.

The gain of two equal stages at equal time needs a high conversion. It vanishes at <<z:.1f>> % for 30 min and already at <<zm:.1f>> % for 1 min (one crossing between 50 and 99.99 % at each time);
below that, two equal stages cost ethene at equal time. At 90 % and 30 min it still gives <<q:.2f>> point at equal mean coke. The formula shows no such reversal at 90 %
(<<h:.1f>> points at equal time). With $P^*$ = 0.6 bar the gain at 30 min is <<p:.2f>> points instead of <<g:.2f>>.""",
    a=B["c22_min"], b=B["c22_max"], c=np.ceil(100 * B["c22_ratio"]) / 100, z=100 * B["c19_conversion"], zm=100 * B["c19_highest"], q=B["r1_conv90_coke"],
    h=CV["gain_eq38_tc30_conv0.9"], p=B["r2_pressure"], g=B["c9_gain_30"], l=B["c22_cap_low"], u=B["c22_cap_high"], k=B["c22_k7_high"])

# %% [markdown]
# ### R7. Why the bed with the older catalyst first gains: the order of contact, not the lack of young catalyst

# %%
_c = np.linspace(0, 25, 300)
_a, _b = M.closed_bed(C0.kin, "one", 30.0), M.closed_bed(C0.kin, "counter", 30.0)
_n1, _n2 = M.coke_density(C0.kin, _a, _c)[0], M.coke_density(C0.kin, _b, _c)
_fv = M.StagedBed(C0.kin, 30.0, n_coke=400)
_nfv = M.staged_bed(C0.kin, "counter", 30.0, 400, M.vanleer, flux_average=True, p_in=1.7, conv=0.99)["n"]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.plot(_c, _n1, "k-", label="one stage")
for j, col in ((0, "C1"), (1, "C0")):
    ax.plot(_c, _n2[j], color=col, label=f"two stages, stage {j + 1}")
    ax.plot(_fv.c[::12], _nfv[::12, j], "o", color=col, mfc="none", ms=4)
ax.plot(_c, _n2.mean(0), "--", color="0.5", label="two stages, whole bed")
ax.axvline(5, color="k", lw=0.7, ls=":")
ax.set(xlabel="coke content, wt%", ylabel="density over the coke content, 1/wt%", xlim=(0, 25), ylim=(0, 0.17),
       title="30 min, older catalyst first; lines: dose route, circles: population balance")
ax.legend()
plt.tight_layout()
plt.show()
say("""The paper explains the gain by the coke distribution: the fraction of catalyst with little coke "is much lower in the case of two stages" (p. 3815). That holds for the catalyst that
**leaves**: <<l:.2f>> % of it has less than 5 wt% coke, against <<o:.1f>> % in one stage. It does not hold for the catalyst in the closed bed with the older catalyst first, at 30 min.
There <<b:.1f>> % has less than 5 wt%, more than in one stage of equal residence time (<<o:.1f>> %) or of equal mean coke (<<e:.1f>> %). The bed holds more young catalyst
because stage 1 is young (<<s:.0f>> % below 5 wt%). It still makes more ethene, because the gas has lost <<m:.0f>> % of its
methanol to the old catalyst before it reaches the young. Reversing the gas path turns the gain into a loss (R4 and R5). The split bed, which gains at equal mean coke, has no order of contact; this explanation does not cover it.""",
    l=100 * B["c21_leaving"], o=100 * B["c21_one"], b=100 * B["c21_bed"], e=100 * B["c21_one_coke"], s=100 * B["young"]["stage"][0], m=100 * (1 - _b["between"]))

# %% [markdown]
# **Fair to the paper.** The paper names both bases of comparison, "the same total solids residence time or, more conveniently, at the same
# average coke content" (p. 3815), and draws the second. Its aim, little contact between fresh catalyst and methanol feed, is met by the path with the older catalyst first. Its conclusion that
# staging helps stands at equal mean coke unless the gas meets the fresh catalyst first, and at equal residence time only for the
# older catalyst first, at 99 % conversion. What changes is the size, and at equal time the condition on the gas path.
#
# **Limits.** No staged bed was measured. The gas is in plug flow without bubbles, the stages are ideally mixed, the bed is isothermal, and the closed bed uses equal
# stages unless stated. The young-catalyst comparison is made at 30 min.

# %% [markdown]
# ## Validation
#
# The two routes to the closed bed meet as the grid is refined. **Orders from successive differences** (100, 200, 400, 800 cells) carry the claim's window;
# **orders against the dose route** are printed beside them. First-order upwind is in the break table.

# %%
print("30 min; rows: grids 100-200-400 and 200-400-800 (successive), 100-200, 200-400, 400-800 (against the dose route)")
print(f"{'bed':<9}{'E':>8}{'tau*':>8}{'coke':>8}   |{'E':>8}{'tau*':>8}{'coke':>8}")
for _p in B["fv_orders"]:
    _o, _x = B["fv_orders"][_p], B["fv_exact"][_p]
    for i in range(len(_x)):
        _left = "".join(f"{v:8.3f}" for v in _o[i]) if i < len(_o) else " " * 24
        print(f"{_p if i == 0 else '':<9}{_left}   |" + "".join(f"{v:8.3f}" for v in _x[i]))
_gap = B["fv_gaps"]
print("\nextrapolated from 200 and 400 cells against the dose route, largest relative gap over the three beds")
for t in M.TIMES:
    print(f"{t:4g} min: " + ", ".join(f"{k} {max(_gap[p, t][q] for p in ('one', 'counter', 'co')):.1e}"
                                      for k, q in (("ethene", "E"), ("tau*", "tau"), ("leaving coke", "cex"), ("bed coke", "cbed"))))
print(f"\nidentities of the scheme, all grids: coke out = coke made and sum of CH2 = 1, below 1e-12 (here {B['c16_coke']:.0e} and {B['c16_ch2']:.0e})")
print(f"closed form of the coke ratio against quadrature: below 1e-10 (here {B['c6_gap_max']:.0e})")

# %% [markdown]
# ### Claims and break table
#
# The rules below were set with the planning values known; none was changed after a run of this page. The coke balance and the CH2 sum of the population balance hold by
# construction of the scheme and are labelled identities. The break table injects one defect or one competing choice at a time and shows which
# claims fail.

# %%
V = dict(rtol=1e-5)
R = dict(rtol=1e-3)
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("c1_rms_060", "bound", dict(max=2.2, basis=CH, note="points, Table 1, P* 0.6 bar")),
    ("c1_rms_0625", "bound", dict(max=2.2, basis=CH, note="points, Table 1, P* 0.625 bar")),
    ("k1_activity", "value", V),
    ("c2_rms", "bound", dict(max=0.7, basis=CH, note="points, DIGITISED Fig. 5, 22 markers")),
    ("c3_minutes", "bound", dict(min=6.5, max=7.5, basis=CH, note="within 0.5 min of the printed 7")),
    ("c3_coke", "bound", dict(min=8.05, max=8.35, basis=CH, note="within 0.15 wt% of the printed 8.2")),
    ("d1_fig6_rms", "value", V), ("d1_fig8_rms", "value", V),
    ("c4_ratio_min", "bound", dict(min=1.2, basis=CH, note="coke leaving over made, Eq. 38, five times")),
    ("c4_ratio_max", "value", V), ("c4_ratio_30", "value", V),
    ("c5_gap_max", "bound", dict(max=0.003, basis=CH, note="averaged bed; the rest is coke from propene")),
    ("c6_gap_max", "bound", dict(max=1e-10, basis="tolerance", note="exponential integral against quadrature")),
    ("c6_ratio_30", "value", V),
    ("c7_rms", "bound", dict(max=0.7, basis=CH, note="points, four gains of DIGITISED Fig. 8")),
    ("c23_formula", "bound", dict(max=0.25, basis=CH, note="Eq. 38 with four constants freed, 20 DIGITISED values")),
    ("c23_rival", "bound", dict(min=0.4, basis=CH, note="best other reading, 20 values")),
    ("c23_formula_locus", "bound", dict(max=0.1, basis=CH, note="the same without times, 10 values")),
    ("c23_rival_locus", "bound", dict(min=0.15, basis=CH, note="best other reading, 10 values")),
    ("d2_counted_high", "bound", dict(max=0.0, basis=CH, note="bed coke of the beds that count both stages minus one stage, wt%")),
    ("d2_shift_low", "bound", dict(min=0.3, basis=CH, structural=True, note="DIGITISED Fig. 8 only: no model input can move it")),
    ("c9_min", "bound", dict(min=0.0, basis=CH, note="older first, smallest gain at five times")),
    ("c9_max", "bound", dict(max=0.9, basis=CH, note="older first, largest gain at five times")),
    ("c9_peak", "bound", dict(min=0.0, max=0.9, basis=CH, note="bounded maximum, 1 to 60 min")),
    ("c9_peak_min", "value", R), ("c9_gain_30", "value", V), ("c9_formula_30", "value", V),
    ("c10_co_max", "bound", dict(max=0.0, basis=CH, note="fresh first, largest gain at five times")),
    ("c10_split_max", "bound", dict(max=0.0, basis=CH, note="gas split, largest")),
    ("c10_averaged_max", "bound", dict(max=0.0, basis=CH, note="averaged bed, largest")),
    ("c10_averaged_30", "value", V),
    ("scan_loss", "bound", dict(max=0.0, basis=CH, note="the three together, 25 times from 1 to 60 min")),
    ("c11_min", "bound", dict(min=0.18, max=0.25, basis=CH, note="share of catalyst saved, smallest at five times")),
    ("c11_max", "bound", dict(min=0.18, max=0.25, basis=CH, note="largest at five times")),
    ("c11_peak", "bound", dict(min=0.18, max=0.25, basis=CH, note="bounded maximum, 1 to 60 min")),
    ("c11_saved_30", "value", V),
    ("closed_balance", "bound", dict(max=1e-9, basis="tolerance", note="coke leaving over made minus 1, dose route, three paths")),
    ("c12_size", "bound", dict(min=2.5, basis=CH, note="30 min, equal catalyst")),
    ("c12_bed_coke", "bound", dict(min=1.5, basis=CH, note="30 min, equal mean coke")),
    ("c12_leaving_coke", "bound", dict(max=-2.0, basis=CH, note="30 min, equal coke of the leaving catalyst")),
    ("c12_counter_low", "value", V), ("c12_counter_top", "value", V), ("c12_formula_low", "value", V), ("c12_formula_high", "value", V),
    ("c12_split_low", "bound", dict(min=0.0, basis=CH, note="gas split gains at equal coke, seven contents")),
    ("c12_co_high", "bound", dict(max=0.0, basis=CH, note="fresh first loses at equal coke, seven contents")),
    ("c12_cross", "value", V),
    ("c14_low", "bound", dict(min=1.95, max=2.10, basis="theory", note="lowest order, successive differences, 100 to 800")),
    ("c14_high", "bound", dict(min=1.95, max=2.10, basis="theory", note="highest order, the same")),
    ("c15_ethene", "bound", dict(max=1e-5, basis=CH, note="population balance against dose route, 15 beds")),
    ("c15_tau", "bound", dict(max=5e-5, basis=CH, note="the same, tau*")),
    ("c16_coke", "bound", dict(max=1e-12, basis="identity", note="coke out = coke made, every grid")),
    ("c16_ch2", "bound", dict(max=1e-12, basis="identity", structural=True, note="sum of w = 1; every reaction column sums to 0")),
    ("c19_roots", "exact", dict(note="crossings of zero gain between 50 and 99.99 % conversion, 30 min")),
    ("c19_all_single", "exact", dict(note="1: exactly one crossing at each of the five times")),
    ("c19_conversion", "bound", dict(min=0.94, max=0.95, basis=CH, note="30 min")),
    ("c19_highest", "value", V),
    ("c21_leaving_ratio", "bound", dict(max=0.2, basis=CH, note="share below 5 wt%, leaving over one stage, 30 min")),
    ("c21_bed_ratio", "bound", dict(min=1.0, basis=CH, note="the same in the bed over the larger of the two single stages")),
    ("c21_bed", "value", V), ("c21_leaving", "value", V), ("c21_one", "value", V), ("c21_one_coke", "value", V),
    ("c22_min", "bound", dict(min=0.5, max=1.5, basis=CH, note="older first, equal time, four sets, 5 to 60 min, smallest")),
    ("c22_max", "bound", dict(min=0.5, max=1.5, basis=CH, note="the same, largest")),
    ("c22_ratio", "bound", dict(max=0.25, basis=CH, note="the same over the gain of Eq. 38, largest")),
    ("c22_balance", "bound", dict(max=1e-9, basis="tolerance", note="coke balance of the closed bed, all sets")),
    ("c22_cap_low", "value", V), ("c22_cap_high", "value", V), ("c22_k7_high", "value", V),
    ("c24_split_share", "value", R), ("c24_split_gain", "value", V),
    ("r1_conv90", "value", V), ("r1_conv90_coke", "value", V), ("r2_pressure", "value", V),
    ("r3_small_first", "bound", dict(min=0.0, basis=CH, note="fresh first, first stage 0.5 and 1 %, 30 and 60 min")),
    ("contact_factor", "value", R), ("r4_three_30", "value", R), ("r4_three_1", "bound", dict(max=0.05, min=-0.05, basis=CH, note="three stages, older first, 1 min")),
]
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, int(B[name]) if kind == "exact" else float(B[name]), **opt)
for _lit, _nm in (("0.9", "c9_gain_30"), ("6.0", "c9_formula_30"), ("2", "c12_bed_coke"), ("8.9", "k1_activity")):
    claims.says(_lit, _nm)

# %%
K = C0.kin
_mole = K.changed(k={8: K.k0[7] / 3, 9: K.k0[8] / 3, 10: K.k0[9] / 3, 11: K.k0[10] / 3, 12: K.k0[11] / 4})
_flat = K.changed(alpha={i: 0.23 for i in range(1, 13)})
_BEDS = ("time", "peaks", "bases", "coke", "young", "sets", "reach", "phi")
_FV = dict(fv_times=(30.0,), fv_paths=("counter",))
_eq38 = "Eq. 38 for the whole bed, leaving coke"
ROWS = [  # (label, configuration, studies rerun)
    ("secondary rates with mole fractions of the lumps", replace(C0, kin=_mole), ("pulse",)),
    ("one deactivation constant 0.23 for all reactions", replace(C0, kin=_flat), ("pulse",)),
    ("P* = 1.4 bar in the reactors", replace(C0, p_in=1.4), ("riser", "sentence", "drawn", "time", "coke")),
    ("coke left out of the selectivity basis", replace(C0, coke_in_basis=False), ("riser",)),
    ("factor 1 instead of 14/32 in the coke balance", replace(C0, kin=replace(K, f=1.0)), ("sentence", "balance")),
    ("both stages averaged in the place of Eq. 38", replace(C0, formula="avg"), ("balance", "fig8", "time", "coke")),
    ("Eq. 38 in the place of the averaged bed", replace(C0, counted="eq38"), ("balance", "drawn", "time", "peaks")),
    ("total time taken as time per stage in the closed form", replace(C0, stage_time_factor=1.0), ("balance",)),
    ("best other reading and Eq. 38 exchanged in the refits", replace(
        C0, refit_first="closed, older catalyst first, bed coke", refit_rivals=(_eq38, "closed, gas split, bed coke")), ("refit",)),
    ("sensitivity: gas path reversed in both two-stage beds", replace(C0, counter="co", co="counter"), _BEDS),
    ("gas split taken as older catalyst first", replace(C0, split="counter"), ("time", "peaks")),
    ("fresh catalyst first taken for the split bed", replace(C0, split="co"), ("coke",)),
    ("Eq. 38 in the place of the closed bed", replace(C0, counter="eq38"), ("time", "peaks", "bases", "sets", "conversion")),
    ("first stage of 20 and 50 % where 0.5 and 1 % are meant", replace(C0, small_first=(0.2, 0.5)), ("small",)),
    ("conversion 90 %", replace(C0, conv=0.9), ("time", "peaks")),
    ("conversion 95 %", replace(C0, conv=0.95), ("sets", "young")),
    ("P* = 0.6 bar in the reactors", replace(C0, p_in=0.6), ("conversion",)),
    ("fresh catalyst first in the search for the crossing", replace(C0, counter="co"), ("conversion",)),
    ("stage 1 taken for the leaving catalyst", replace(C0, leaving_stage=0), ("young",)),
    ("first-order upwind", replace(C0, limiter=M.upwind, **_FV), ("fv",)),
    ("factor 14/32 raised by 0.1 % in the population balance only", replace(C0, fv_f=1.001, fv_grids=(100, 200, 400), **_FV), ("fv",)),
    ("coking average from cell sums", replace(C0, flux_average=False, fv_grids=(100, 200, 400), **_FV), ("fv",)),
]
claims.define_rows([r for r, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = M.run(replace(cfg, interior=False), only, DATA)   # a defect may remove an interior maximum
    for name, kind, opt in SPEC:
        if name in Db and np.isfinite(Db[name]) and not opt.get("structural"):
            BREAK.append((row, name, float(Db[name]), claims.breaks(row, name, Db[name])))
SPENT["break table"] = time.time() - _s

# %%
print(f"{'injected defect or competing choice':<62} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<62} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.3g}" for m_, x_ in hit[:4]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open (structural): {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in SPENT.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That staging is useless. How the authors' program worked, or that Fig. 8 proves the reading of Eq. 38. That any staged
# result here is measured. That the gains hold at lower conversion or for other constants. Why Table 2 misses Figs. 6 and 8, or why the bed volumes of Fig. 6 grow faster than Table 2 gives. What later papers say on Eq. 38.
#
# **Differences between the paper's text, equations and figures.**
#
# - Reactions 10 and 11: the text of p. 3810 numbers butenes from propene as 10 and coke as 11; Fig. 2, Eq. 23 and p. 3814 (coking
#   from propene is "reaction 10") have them the other way round. The page follows Table 2.
# - Eqs. 9 and 23 count rates in kg methanol and Eq. 24 (p. 3813) in kg CH2; Eq. 22 (p. 3812) is complete only on the second
#   basis. Eq. 32 (p. 3814) lacks the factors 100 and 14/32 of Eq. 23.
# - The loss of activity at 10 wt% coke is given as a factor of roughly 7 (p. 3811); Table 2 gives 8.9.
# - Equal ethene and propene are printed at "roughly 7 min" and 8.2 wt% coke (p. 3815). The markers of Fig. 6 fit that time: at 5 min
#   propene is still about 1 point above ethene, although the drawn curves cross there. The coke does not fit: Fig. 8 has 8.2 wt% at the
#   marker with the ethene selectivity of 5 min.

# %% [markdown]
# ## What pymrm adds
#
# The paper's own beds are quadratures and gain nothing from pymrm. The closed bed is where it helps: the coke distribution of every stage and the gas profiles are solved
# as one system in which coke is conserved on every grid, and the number of stages, their sizes and the gas path are arguments. The population balance
# itself is known for this process (Li et al. 2019). The added results are the open coke balance of Eq. 38, the
# gains with a closed balance on several bases, and the role of the gas path. For two stages and $\alpha_{10} = \alpha_7$ the dose route gives the same
# numbers faster.

# %% [markdown]
# ## Reuse

# %%
say("""- **Average the rate constants per stage, pass the gas through the stages in their real order, and check that coke leaving equals coke made.** The
check (the `balance` entry of every bed here) finds the error of Eq. 38, but is not enough. One average over both stages also closes the balance, but
it loses the order of contact: <<av:+.2f>> point at 30 min and equal time instead of <<g30:+.2f>>.
- **State the basis with every gain from staging.** At 30 min one and the same bed gains between <<lo:.1f>> and <<hi:+.1f>> points, depending on what is held equal (R5).
- **For more or unequal stages use `StagedBed(kin, tc_min, parts=(1/3, 1/3, 1/3), order="counter").solve()`.** The solve starts itself from a first-order
upwind solution. If it stops with an error, change `n_coke` (100 to 800); for two stages `closed_bed(kin, path, tc_min, phi=...)` needs no grid. The helper `staged_bed` knows one stage or two equal stages only. Three equal stages with the older catalyst first gain
<<g:.2f>> points at 30 min and equal time, but nothing worth having at 1 min (between -0.05 and 0.05 point). More stages do not always mean more ethene: compute the case.
- **Another catalyst:** change `Kinetics`. Both routes need $\\alpha_{10} = \\alpha_7$ and stop otherwise; a coke ceiling works in the dose route only.
`StagedBed` loses coke above `c_max` (30 wt%); if `balance` is below 1, raise `c_max`.
- **Related pages:** `B2.1` (coke against time), `B2.2` (coke profiles in a fixed bed), `B2.3` (classes of deactivation), `C2.11` (selectivity from printed kinetics).""",
    lo=B["c12_leaving_coke"], hi=B["c12_size"], g=B["r4_three_30"], av=B["c10_averaged_30"], g30=B["c9_gain_30"])

# %% [markdown]
# **References.** A. N. R. Bos, P. J. J. Tromp and H. N. Akse, *Ind. Eng. Chem. Res.* 34(11), 3808-3816 (1995), doi 10.1021/ie00038a018.
# P. V. Danckwerts, *Chem. Eng. Sci.* 2(1), 1-13 (1953), doi 10.1016/0009-2509(53)80001-1.
# H. Li, X. Yuan, M. Gao, M. Ye and Z. Liu, *AIChE J.* 65(4), 1149-1161 (2019), doi 10.1002/aic.16518.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

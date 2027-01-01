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
# title: "Contois: does doubling the feed double the half-saturation constant?"
# description: "Not shown by Contois's own tables: with the printed nutrient concentrations and all the error put in the growth rate, Monod's half-saturation constant A rose by a factor of about 1.6 in both of his pairs of chemostat cultures. With one maximum rate per pair that is more than the factor 1 of Monod's law; whether it differs from 2, the factor of A = b S0 from which Contois derives R = u_m S/(B P + S), depends on the error model. This page refits the tables, tests constant A and proportional A against them, and puts eq. (12) into a pymrm chemostat checked against its closed form."
# categories: [sec:J, struct:S1, tier:T2, data:tier1, phase:liquid]
# date: 2026-11-29
# ---
#
# # Contois: does doubling the feed double the half-saturation constant?
#
# **Catalog ID:** `J4.3` · **Structures:** `S1` · **Tier:** T2
#
# **Contois's tables do not show it: with the printed nutrient concentrations and all the
# error put in the growth rate, $A$ rose by a factor of about 1.6 when the feed doubled,
# in both of his pairs of chemostat cultures.** Contois (1959) concluded
# that Monod's half-saturation constant $A$ is proportional to the feed
# concentration of the limiting nutrient, $A = bS_0$, which makes the specific
# growth rate $R$ depend on population density $P$ as well as on nutrient $S$,
# $R = u_m S/(BP + S)$, the law now called Contois kinetics. At the steady states of
# one chemostat culture this law is Monod exactly, so they cannot separate the two;
# a second feed concentration can. Refitted with one maximum rate per pair, both
# pairs give more than the factor 1 of Monod's law. Whether the factor differs from
# 2 depends on the error model: the 95 % intervals reach 2.15 and 2.07 when the fit
# is weighted for a constant relative error in $R$, and without weights one of them
# stops at 1.86; all of them take the nutrient concentrations as exact.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.7"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J4.3-contois-growth-kinetics"  # equals the page directory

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
import time

import matplotlib.pyplot as plt
import numpy as np
import sympy as sy
from IPython.display import Markdown, display

from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "font.size": 9.5})
# Okabe-Ito, assigned in fixed order
C_BLUE, C_ORANGE, C_GREEN, C_PURPLE, C_GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "0.45"
claims = Claims(PAGE.split("-")[0])
T_START = time.time()

# %% [markdown]
# ## Background
#
# In a chemostat at steady state the specific growth rate $R$ equals the dilution
# rate $D$, so every steady culture is one point $(R, S_e)$ of the growth law.
# Monod's law, eq. (4), says $R = R_m S/(A + S)$ with $R_m$ and $A$ properties of
# the organism and the medium. Contois saw that his cultures with more nutrient in
# the feed needed more nutrient to grow at the same rate. His summary (p. 40):
# *"specific growth rate (R) is a function of population density (P) as well as
# the concentration of the limiting nutrient (S)"*.
#
# **Why one culture cannot decide.** In a chemostat the yield ties density to
# nutrient, $cS + P = cS_0$, eq. (2). Along that line eq. (12) is Monod exactly,
# with $R_m' = R_m$ and $A' = bS_0$ (shown symbolically in the Validation
# section). Every steady state of one culture lies on its own line, so a Monod fit
# to one culture and a Contois fit to it are the same curve. For such steady states the laws differ only
# in what happens to $A$ when $S_0$ changes: constant under Monod, proportional
# under Contois. Contois says this himself for batch cultures followed over a whole growth cycle (p. 48):
# *"with initial concentration of limiting nutrient constant in each instance,
# equation (11) also reduces to equation (4)"*; J4.1 shows it for one batch run.
#
# **What $P$ stands for.** Contois writes that his data *"provide no insight into the
# origin of or reason for this relationship"* (p. 49) and offers inhibition by
# end-products: the appearance of $P$ in eq. (12) *"may be due to what is primarily an
# effect of concentration of end-products"*. Crowding is not the mechanism it
# proposes; p. 40 cites "cell space" (Bail, 1929) only as earlier evidence that growth rates depend on density.
#
# **The experiment that decides it** is two cultures that differ, by design, in $S_0$. The page treats
# equal conditions apart from the feed as a premise (the yields $c = cS_0/S_0$ of the
# two cultures of a pair differ; the size is printed in the cell of the Tables below).
# Contois ran it twice: cultures 2A and 2B (succinate limited, Table 2) and 3A and
# 3B (ammonium limited, Table 3), each pair with the feed doubled. Monod predicts
# an $A$ ratio $r = A_2/A_1$ of 1; eq. (8) predicts $r = \rho = S_{0,2}/S_{0,1}$,
# which is 2. The paper prints the four regression slopes of Fig. 4 and concludes
# (p. 47): *"These results show that the values of A are correlated with S₀ in each
# instance and can be considered to be proportional to S₀"*. It adds (p. 48): *"Plots
# of 1/R versus Pₑ/Sₑ for the data of Tables 1-3 are given in Fig. 5, and confirm the
# relationship given by equation (10)"*.
#
# **What this page does.** It transcribes Tables 1 to 3, reproduces the four printed
# slopes, measures $r$ for both pairs on five routes, tests $r = 1$ and $r = \rho$,
# evaluates the paper's two supporting arguments (equal washout rates, p. 46, and
# Novick's alternative $A = a + b'S_0$, p. 47), reproduces the batch example of
# p. 49 and marches eq. (12) in a chemostat with pymrm. Moser (1958) and Tessier,
# named on the catalogue line, are not on disk; nothing here is about their laws.

# %% [markdown]
# ## The published model
#
# Contois (1959), *J. Gen. Microbiol.* 21, 40-50. Journal page $N$ is PDF page
# $N - 39$. Every equation below was read from 400 ppi renders of the page that
# prints it.
#
# | eq. | page | as printed | code |
# |---|---|---|---|
# | (1) | 42 | $c(S_0 - S) = (P - P_0)$ | batch closure, `batch_event` |
# | (2) | 42 | $cS = (cS_0 - P)$ | `numeric_tables` (`Se_eq2`), chemostat closure |
# | (3) | 42 | $dP/dt = RP - DP$ | `march` |
# | (4), (5) | 45 | $R = R_m S/(A + S)$; at equilibrium $D = R$ | `rspace_pair` |
# | (6) | 46 | $R_c = R_m S_0/(A + S_0)$ | `separate_line` (`Rc`) |
# | (7) | 47 | $1/R = 1/R_m + (A/R_m)(1/S_e)$ | `ols`, `separate_line`, `pair_test` |
# | (8) | 47 | $A = bS_0$ | `pair_test` (model `contois9`) |
# | Novick | 47 | $A = a + b'S_0$ | `novick_a_over_bS0low` |
# | (9) | 47 | $1/R = 1/R_m + (bS_0/R_m)(1/S_e)$ | `pair_test` (`contois9`) |
# | (10) | 47 | $1/R = 1/u_m + (B/u_m)(P_e/S_e)$, with $(1+b)/R_m = 1/u_m$, $b/cR_m = B/u_m$ | `pair_test` (`contois10`) |
# | (11) | 48 | $R = R_m S/(bS_0 + S)$ | `rate_eq11` |
# | (12) | 48 | $R = u_m S/(BP + S)$ | `rate_eq12` |
#
# Symbols: $R$ specific growth rate (1/h), $D$ dilution rate (1/h), $P$ population
# density (optical-density units in the tables, organisms/ml on p. 49), $S$
# limiting nutrient (mM), $c$ yield, $R_m$, $A$ Monod's constants, $b$, $B$, $u_m$
# Contois's. The code works with $s = S/S_0$, $p = P/cS_0$ and $\beta = cB =
# b/(1+b)$, so eq. (12) reads $R = u_m s/(\beta p + s)$.
#
# **The test.** For a pair with feeds $S_{0,1} < S_{0,2} = \rho S_{0,1}$ the page
# fits eq. (7) with $1/R_m$ common to the pair and one slope $A_i/R_m$ per culture,
# so $r = A_2/A_1$ is the ratio of the two slopes. Two nested submodels are tested
# against it by an F test: Monod ($A$ common) and eq. (9) ($A_i = bS_{0,i}$). The
# common $R_m$ is a premise of the step from eq. (6) to eq. (8) that the paper does not name there; on p. 49 it
# says of the growth parameters that *"under comparable conditions they were reproducible from culture to culture
# independently of the concentration of the limiting nutrient in the inflowing medium"*. The step,
# *"the ratio of the values of A for each of two such cultures is equal to the
# ratio of their values of S₀"* (p. 46), holds only if $R_m$ is the same in both
# (p. 46). In each panel of Fig. 4 the two dashed lines
# meet the y-axis at one point, which is what a common $R_m$ draws.
#
# **Novick's form** (p. 47) with two feeds gives $a/(b'S_{0,1}) = (\rho - r)/(r - 1)$:
# proportionality is $r = \rho$, Monod is $r = 1$. The paper's verdict on it:
# *"a, even if real, would be quite small compared to the values of bS₀ in these
# experiments"*, after *"However, the precision of the data is not good enough to
# determine whether or not a is real."* (p. 47).
#
# **Printed misreadings, reported and not repaired.** The paper writes *"regressions
# of 1/Sₑ upon 1/R"* (p. 47); in the usual reading that makes $1/S_e$ the dependent
# variable, but the printed slopes are reproduced better the other way round
# (R2 prints both), so the page regresses $1/R$ on $1/S_e$, as eq. (7) is written. The
# axis labels "0.2" and "2.0" of Fig. 4a are swapped and Fig. 3's axis label prints
# "cS₀ − Pc" for $(cS_0 - P_e)$; neither enters a number.

# %% [markdown]
# ## Parameters and assumptions
#
# No parameter is fitted by hand. The printed numbers (the four slopes of p. 47,
# the constants of the batch example of p. 49, the 2 % replicate error of p. 42)
# are rows of `contois1959-printed-numbers.csv`; the cell below reads them.
#
# Assumptions and choices of the fits:
#
# 1. **Rows are table averages.** The footnotes say *"Values of R and Pₑ are
#    averages of several determinations"*; the number of determinations is not
#    printed. The page fits the printed averages as independent points with equal
#    weight. The printed slopes were probably fitted to the individual
#    determinations, which would explain why no route tried here reproduces them exactly.
# 2. **Errors are in R only.** The paper states one error, *"Replicate estimates
#    were found to have a standard error of c. 2 % of the mean of the estimates"*
#    (p. 42), for $R$. Errors in $S_e$ are not modelled. The F tests and standard
#    errors are conditional on that and on rows being independent. The fits are
#    ordinary least squares of 1/R, so the Fieller intervals and F tests assume
#    independent, equal-variance Gaussian errors in 1/R; given that the stated error is in R
#    and the scatter is several times larger, they are approximate. A constant relative error
#    in R makes the error in 1/R grow as 1/R; the unweighted interval is then too narrow, so
#    R4 gives beside it the fit with every squared residual multiplied by $R^2$. The residual scatter
#    of R about the fit is several times the stated 2 % (R4), so the F tests, which use
#    the residual variance, weigh mostly something other than replicate error in R.
# 3. **Rows used.** Rows with $R = 0$ (the $cS_0$ rows) are not growth points and are
#    left out of every fit, as is 3A row 1, whose $S_e$ is printed as a dash.
# 4. **Table 3's $S_e$ is the measured column** (*"Estimates of this term were made
#    by direct chemical analysis"*); Tables 1 and 2 compute $S_e$ by eq. (2). The
#    eq. (2) alternative for Table 3 is reported beside it.
# 5. **The chemostat march is an illustration.** It uses the batch example's
#    constants and dilution rates chosen by this page; it is not compared point by point
#    with the one transient the paper prints, Fig. 1 (see R8).

# %%
PN = load_data("contois1959-printed-numbers.csv", page=PAGE)
PV = {r.name: float(r.value) for r in PN.itertuples()}
SLOPES = {c: PV[f"slope_{c}"] for c in M.FIT_CULTURES}           # p. 47
_PS = load_data("contois1959-printed-numbers.csv", page=PAGE, dtype=str).set_index("name").value
SLOPE_HALF = 0.5 * 10.0 ** -max(len(_PS[f"slope_{c}"].split(".")[-1]) for c in M.FIT_CULTURES)  # half unit of the last printed digit


def slope_halfunits(out, slopes):
    """Distance of each common-R_m slope from its printed value, in half units of the last printed digit."""
    return [abs(out[f"m3_slope_{c}"] - slopes[c]) / SLOPE_HALF for c in M.FIT_CULTURES]
D0, D1 = 0.25, 0.40          # 1/h, page choice: a step of the dilution rate
TARGET = 1.01                # event: p reaches 1.01 p*(D1)
T_END_BATCH, T_END_CHEM = 14.0, 40.0                 # h, windows of the two marches
LADDER_BATCH = (70, 140, 280, 560, 1120)             # dt 0.2 h to 0.0125 h
LADDER_CHEM = (100, 200, 400, 800, 1600)             # dt 0.4 h to 0.025 h
NEWTON_TOL = 1e-14
print(f"printed slopes (p. 47): {SLOPES}")
print(f"batch example (p. 49): R_m = {PV['batch_Rm']} 1/h, b = {PV['batch_b']},"
      f" cS0 = {PV['batch_cS0']:.0e}, P0 = {PV['batch_P0']:.0e}, P1 = {PV['batch_P1']:.0e} organisms/ml")
print(f"replicate standard error of R (p. 42): {100 * PV['replicate_se_R_rel']:.0f} % of the mean")

# %% [markdown]
# ## The data
#
# Two transcriptions, each with a provenance sidecar. No curve is digitised. Points
# of the figures are read by eye in three places, and none enters a fit of the tables as printed:
#
# - Fig. 1 (p. 43), for R8: a density of 1.76 before the step at 3 h, 1.15 at 3.5 h and
#   0.54 at 4.3 h, from two independent readings that agree to 0.01 in $P$ and 0.02 h.
# - Figs. 2c and 4b (pp. 46-47), for R4: they plot 3B row 4 at $R$ = 0.35 and 0.36, to about
#   0.005, where Table 3 prints 0.37 and Fig. 5c plots 0.37. The paper disagrees with itself
#   there; the fits use the table.
# - Fig. 2b (p. 46), for R4: it plots 2A row 2 at $R$ = 0.21, to about 0.005 (two independent
#   readings; the dot is merged with that of row 3), where Table 2 prints 0.22 and Figs. 4a and 5b
#   agree with the table.
#
# The files:
#
# - `contois1959-tables1-3.csv`: Tables 1 to 3 (pp. 44-45), six cultures, every
#   cell as printed (read with `dtype=str`, so the printed digits are kept). Each
#   cell was read on a 400 ppi crop at digit scale; the $P_e$ and $cS_0 - P_e$ columns are
#   checked against the column identity $P_e + (cS_0 - P_e) = cS_0$, which also separates
#   the look-alike digits 3 and 8 of this typeface.
# - `contois1959-printed-numbers.csv`: the four slopes (p. 47), the batch example
#   (p. 49) and the replicate error (p. 42).
# - `check_values.csv`: independent values of the page's functions at the stated
#   test conditions, computed by a second route (plain numpy and scipy, not this
#   page's code); the page asserts them before its first claim.
#
# No dataset of another page is loaded.
#
# **R1, the tables check themselves.** The cell below counts the rows, tests the
# column identity in hundredths, and tests every Table 1-2 $S_e$ against eq. (2)
# within the rounding allowance of the four printed entries it combines ($S_0$,
# $cS_0$, $cS_0 - P_e$ and $S_e$, half a unit each, propagated to first order).

# %%
RAW = load_data("contois1959-tables1-3.csv", page=PAGE, dtype=str)
for _n in ("contois1959-tables1-3.csv", "contois1959-printed-numbers.csv", "check_values.csv"):
    print(cite_data(load_meta(_n, page=PAGE)))
TAB = M.numeric_tables(RAW)
print()
for c, g in TAB.groupby("culture"):
    print(f"culture {c}: Table {g.table.iloc[0]}, {g.limiting_nutrient.iloc[0]} limiting,"
          f" S0 = {g.S0_mM.iloc[0]} mM, cS0 = {g.cS0.iloc[0]:.2f}, {len(g)} rows"
          f" ({int((g.R > 0).sum())} growing), Se from {g.Se_route.iloc[0]}")

# %%
# Readings by eye from the figures (see the text above); R in 1/h, t in h, P in density units
R_3B4_FIG = {"Fig. 2c": 0.35, "Fig. 4b": 0.36}
R_2A2_FIG2B = 0.21
FIG1 = {"P_start": 1.76, "t_step": 3.0, "t": (3.5, 4.3), "P": (1.15, 0.54), "P_end": 0.20,
        "err_P": 0.01, "err_t": 0.02, "D_before": 0.50, "D_after": 1.05}   # the rates are printed

T0 = time.time()
DATA = M.analyse_tables(RAW, SLOPES)
for _pr in M.PAIRS:                      # a bounded Fieller interval is required for the page's own data
    if not np.isfinite([DATA[f"A_ratio_fieller_lo_{_pr}"], DATA[f"A_ratio_fieller_hi_{_pr}"]]).all():
        raise ValueError(f"Fieller interval of {_pr} is unbounded")


def halfunit_p(raw):
    """One printed R read otherwise. Half a unit: pair 2's eq. (9) p with 2A row 2's 0.22 read as 0.215, its
    eq. (10) p with that cell read as 0.225, and pair 3's eq. (10) p with 3A row 5's 0.27 read as 0.265.
    And pair 3's interval, eq. (9) p and one-R_m-per-culture Monod p with 3B row 4 as Fig. 2c plots it;
    pair 2's intervals and eq. (9) p with 2A row 2 as Fig. 2b plots it; and pair 3's ratio and Monod p
    with the S_e that 3B's analysis reads at R = 0 subtracted from the whole 3B column."""
    def read(culture, row, value):
        r = raw.copy()
        r.loc[(r.culture == culture) & (r.row == row), "R_per_h"] = value
        return M.numeric_tables(r)
    fig = read("3B", "4", str(R_3B4_FIG["Fig. 2c"]))
    t_fig = M.pair_test(fig, "3A", "3B")
    fig2b = read("2A", "2", str(R_2A2_FIG2B))
    t_2b = M.pair_test(fig2b, "2A", "2B")
    blank = raw.copy()
    in_3b = blank.culture == "3B"
    zero = float(blank.loc[in_3b & (blank.R_per_h.astype(float) == 0), "Se_mM"].iloc[0])
    blank.loc[in_3b, "Se_mM"] = [f"{float(v) - zero:.6g}" for v in blank.loc[in_3b, "Se_mM"]]
    t_bl = M.pair_test(M.numeric_tables(blank), "3A", "3B")
    return {"fieller_hi_pair2_fig2b": t_2b["A_ratio_fieller_hi"],
            "p_contois9_pair2_fig2b": t_2b["p_contois9_vs_m3"],
            "w_fieller_hi_pair2_fig2b": M.pair_test(fig2b, "2A", "2B", weighted=True)["A_ratio_fieller_hi"],
            "A_ratio_pair3_blank": t_bl["A_ratio"], "p_monod_pair3_blank": t_bl["p_monod_vs_m3"],
            "fieller_hi_pair3_fig2c": t_fig["A_ratio_fieller_hi"],
            "p_contois9_pair3_fig2c": t_fig["p_contois9_vs_m3"],
            "p_monod_free_Rm_pair3_fig2c": M.monod_free_Rm_p(fig, "3A", "3B"),
            "p_contois9_pair2_halfunit":
            M.pair_test(read("2A", "2", "0.215"), "2A", "2B")["p_contois9_vs_m3"],
            "p_contois10_pair2_halfunit":
            M.pair_test(read("2A", "2", "0.225"), "2A", "2B")["p_contois10_pooled"],
            "p_contois10_pair3_halfunit":
            M.pair_test(read("3A", "5", "0.265"), "3A", "3B")["p_contois10_pooled"]}


_dd = M.numeric_tables(RAW)
R_MAX = {c: float(_dd[_dd.culture == c].R.max()) for c in M.FIT_CULTURES}
print(f"table study done (here {time.time() - T0:.2f} s)")
_gap = TAB[np.rint(TAB.Pe * 100 + TAB.dP * 100).astype(int) != np.rint(TAB.cS0 * 100).astype(int)]
_ratio = np.array(DATA["se_eq2_ratio_list"])
_t3 = TAB[(TAB.table == "3") & TAB.Se.notna()]
_w = (_t3.Se - _t3.Se_eq2).abs().idxmax()
_yc = {c: float(g.cS0.iloc[0] / g.S0.iloc[0]) for c, g in TAB.groupby("culture")}
display(Markdown(
    f"**{DATA['n_rows_total']} rows**, {DATA['n_rows_growing']} with $R > 0$. The column "
    f"identity holds exactly in {DATA['n_rows_total'] - DATA['sumgap_rows_nonzero']} of "
    f"{DATA['n_rows_total']} rows; the other {DATA['sumgap_rows_nonzero']} are off by 0.01 "
    f"(" + "; ".join(f"{r.culture} row {r.row}: {r.Pe_OD} + {r.cS0_minus_Pe_OD} against "
                     f"{r.cS0:.2f}" for r in _gap.itertuples()) +
    f"), {DATA['sumgap_max_over_allowance']:.3f} of the 0.015 allowance of three rounded "
    f"entries, so they are rounding, not misprints.\n\n"
    f"Eq. (2) reproduces **{int(np.sum(_ratio <= 1))} of {DATA['se_eq2_rows_checked']}** "
    f"printed $S_e$ of Tables 1 and 2 within rounding, the worst at "
    f"{DATA['se_eq2_max_over_allowance']:.3f} of its allowance: those columns were computed, "
    f"as the footnote says. Table 3's measured $S_e$ is not eq. (2): the largest gap is "
    f"{DATA['t3_max_abs_Se_measured_minus_eq2']:.3f} mM ({_t3.loc[_w, 'culture']} row "
    f"{_t3.loc[_w, 'row']}: {_t3.loc[_w, 'Se_mM']} measured, {_t3.loc[_w, 'Se_eq2']:.2f} by "
    f"eq. (2)). 3B rows 5 and 6 share $P_e$ = 3.59 but have measured $S_e$ 0.38 and 0.18, and "
    f"3B's $R = 0$ row prints $S_e$ = 0.10, not 0.\n\n"
    f"The yields $c = cS_0/S_0$ of a pair's two cultures differ by "
    f"{100 * (_yc['2B'] / _yc['2A'] - 1):+.1f} % (pair 2) and "
    f"{100 * (_yc['3B'] / _yc['3A'] - 1):+.1f} % (pair 3)."))

# %% [markdown]
# ## PyMRM implementation
#
# The data analysis is linear least squares (`numpy.linalg.lstsq`) and
# `scipy.optimize.least_squares`; pymrm is not involved in it. pymrm carries the
# dynamic claim of pp. 49-50 and the batch example of p. 49:
#
# - **State and source.** One stirred volume, two fields $(s, p)$ in the shape
#   `(1, 2)`: $dp/dt = p(R - D)$ (eq. 3) and $ds/dt = D(1 - s) - Y R p$, the
#   substrate balance implied by the yield of eq. (1), with $Y = 1$ as printed.
#   $R$ is eq. (12) in the chemostat and eq. (11) in batch ($D = 0$).
# - **Time stepping.** Backward Euler, each step solved by `newton` (absolute step
#   tolerance 1e-14, `stagnation=True`, `success` checked) with the Jacobian from
#   `NumJac((1, 2))`, whose default stencil couples the two fields of the one point
#   in full; the step matrix $I/\Delta t - J$ stays CSC.
# - **Events as roots.** The time at which the march reaches a target is the root
#   of a cubic interpolant through the step values, found by
#   `pymrm.checks.find_roots` over the whole window and accepted only if it is the
#   only root; then extrapolated in $\Delta t$ after its order is checked on five
#   levels by `pymrm.checks.observed_orders`.
# - **Thresholds as roots.** The steady densities are roots by
#   `find_roots` on their whole physical range ($p \in [0, 1]$ at each given $D$),
#   each required to be unique; the washout rate is the closed form $u_m$.
#
# There is no spatial operator: this is a well-mixed vessel.

# %%
CF = M.closed_forms(PV)
CF["chemostat_t_step_closed_h"] = M.chemostat_time_closed(
    M.chemostat_pstar(D0, CF["chemostat_um_washout_D"], CF["chemostat_beta_cB"]),
    TARGET * M.chemostat_pstar(D1, CF["chemostat_um_washout_D"], CF["chemostat_beta_cB"]),
    D1, CF["chemostat_um_washout_D"], CF["chemostat_beta_cB"])
PSTAR = M.chemostat_roots(CF["Rm"], CF["b"], (D0, D1))
ROOTS = {"pstar_D025_root": PSTAR[D0], "pstar_D040_root": PSTAR[D1]}


def batch_ladder(**kw):
    """The batch event time on the dt ladder (keyword arguments go to batch_event)."""
    return M.ladder_study(lambda n: M.batch_event(n, CF, T_END_BATCH, **kw), LADDER_BATCH,
                          CF["batch_t_1e6_to_1e8_h"], kw.get("tol", NEWTON_TOL))


def chem_ladder(**kw):
    """The chemostat step event time on the dt ladder (keyword arguments go to chemostat_event)."""
    return M.ladder_study(lambda n: M.chemostat_event(n, CF, D0, D1, TARGET, T_END_CHEM, **kw),
                          LADDER_CHEM, CF["chemostat_t_step_closed_h"], kw.get("tol", NEWTON_TOL))


T0 = time.time()
LB, LC = batch_ladder(), chem_ladder()
print(f"two ladders done (here {time.time() - T0:.1f} s)")
for name, L, ref in (("batch, 1e6 -> 1e8 organisms/ml", LB, CF["batch_t_1e6_to_1e8_h"]),
                     (f"chemostat, D {D0} -> {D1} 1/h", LC, CF["chemostat_t_step_closed_h"])):
    print(f"{name}: closed form {ref:.6f} h")
    for n, v in L["values"].items():
        print(f"   n = {n:5d}   event {v:.6f} h   rel err {abs(v / ref - 1):.3e}")
    print(f"   observed orders {np.round(L['orders'], 4)}; first-order Richardson"
          f" {abs(2 * L['values'][max(L['values'])] - L['values'][sorted(L['values'])[-2]]):.6f} h,"
          f" {L['rich_gap']:.2e} from the closed form; round-off margin {L['margin']:.1e}")
INVARIANT = LC["runs"][LADDER_CHEM[-1]][2]
print(f"chemostat invariant s + p = 1: worst |s + p - 1| over the finest march below 1e-13"
      f" (here {INVARIANT:.1e})")

# %%
# Check values: every row of data/check_values.csv against the page's functions,
# before any claim is registered.
CV = {**DATA, **{k: v for k, v in CF.items()}}
CV["chemostat_pstar_D025"], CV["chemostat_pstar_D040"] = PSTAR[D0], PSTAR[D1]
CV["chemostat_t_step_D025_to_D040_h"] = CF["chemostat_t_step_closed_h"]
CV["se_eq2_rows_within_rounding"] = int(np.sum(np.array(DATA["se_eq2_ratio_list"]) <= 1.0))
_names = list(load_data("check_values.csv", page=PAGE).name)
DEV = assert_check_values({k: CV[k] for k in _names if k in CV}, page=PAGE)   # a missing row raises
print(f"check values: {len(DEV)} of {len(_names)} rows reproduced within their rtol"
      f" (here worst relative deviation {max(abs(v) for v in DEV.values()):.1e})")

# %% [markdown]
# ## Results
#
# ### R2: the four printed slopes
#
# The paper prints the slopes of Fig. 4's regression lines (p. 47): *"3·66 and 5·90
# for cultures 2A and 2B; and 0·47 and 0·72 for cultures 3A and 3B"*.

# %%
display(Markdown(
    "| culture | printed | common $R_m$ (pair fit) | deviation | separate line | deviation | 1/Se on 1/R | deviation |\n"
    "|---|---|---|---|---|---|---|---|\n" + "\n".join(
        f"| {c} | {SLOPES[c]:.2f} | {DATA[f'm3_slope_{c}']:.4f} | {100 * DATA[f'm3_slope_{c}_dev']:+.2f} % "
        f"| {DATA[f'sep_slope_{c}']:.4f} | {100 * DATA[f'sep_slope_{c}_dev']:+.2f} % "
        f"| {DATA[f'sep_slope_rev_{c}']:.4f} | {100 * DATA[f'sep_rev_dev_{c}']:+.2f} % |"
        for c in M.FIT_CULTURES) +
    f"\n\nThe pair fit with $R_m$ common, which is what Fig. 4 draws, gives all four within "
    f"{100 * DATA['m3_dev_maxabs']:.2f} %; four separate lines within "
    f"{100 * DATA['sep_dev_maxabs']:.2f} %; the same lines regressed the other way, 1/Se on 1/R "
    f"(the printed wording), within {100 * DATA['sep_rev_dev_maxabs']:.2f} %, better only for 2B. Neither is exact, and no route tried from the printed "
    f"averages is: the regressions were presumably run on the individual determinations, "
    f"which are not printed. Half a unit of the printed 0.47 alone is "
    f"{100 * 0.005 / SLOPES['3A']:.1f} % of it. The match also identifies the $S_e$ column "
    f"behind Fig. 4b: with eq. (2)'s $S_e$ for 3B the separate-line slope is "
    f"{DATA['sep_slope_3B_eq2_Se']:.3f}, not 0.72, so the paper fitted the measured column."))

# %% [markdown]
# ### R3: the headline, how far A moves when the feed doubles

# %%
def pair_md(pr, c1, c2):
    """One pair's headline numbers as a Markdown paragraph."""
    g = lambda k: DATA[f"{k}_{pr}"]  # noqa: E731
    return (
        f"**Pair {c1}/{c2}**: $\\rho$ = {g('S0_ratio'):.4f}. Printed slope ratio "
        f"{g('printed_slope_ratio'):.3f}; common-$R_m$ fit **r = {g('A_ratio'):.3f} ± "
        f"{g('A_ratio_se'):.3f}** (standard error by the delta method); 95 % interval of r "
        f"(Fieller; exact for equal, independent Gaussian errors in 1/R) {g('A_ratio_fieller_lo'):.3f} to "
        f"{g('A_ratio_fieller_hi'):.3f}. F test of Monod (A common) against the "
        f"common-$R_m$ fit: F = {g('F_monod_vs_m3'):.2f}, p = {g('p_monod_vs_m3'):.2g}; of "
        f"eq. (9) (A = b S₀): F = {g('F_contois9_vs_m3'):.2f}, p = {g('p_contois9_vs_m3'):.3g}.")


display(Markdown(pair_md("pair2", "2A", "2B") + "\n\n" + pair_md("pair3", "3A", "3B")))

# %% [markdown]
# ### R4: robustness of the ratio
#
# Five routes to $r$ for each pair: the printed slopes, two separate lines
# ($A$ = slope/intercept each), the common-$R_m$ fit, and eq. (5) fitted directly in
# $R$ with $R_m$ common, once with relative residuals (the 2 % error of p. 42) and
# once with absolute ones. Then every row of the pair left out in turn.

# %%
ROUTES = ("printed slopes", "common R_m (1/R)", "separate lines", "R-space, relative",
          "R-space, absolute")
_rr = np.array(DATA["r_over_rho_list"])
_tab = []
for i, (pr, (c1, c2)) in enumerate(M.PAIRS.items()):
    rho = DATA[f"S0_ratio_{pr}"]
    vals = [DATA[f"printed_slope_ratio_{pr}"], DATA[f"A_ratio_{pr}"],
            DATA[f"A_ratio_separate_lines_{pr}"], DATA[f"A_ratio_nls_rel_{pr}"],
            DATA[f"A_ratio_nls_abs_{pr}"]]
    _tab.append((f"{c1}/{c2}", vals, rho))
N_ROUTES_BELOW = int(np.sum(_rr < 1))
N_MONOD_REJ = int(np.sum(np.array(DATA["p_monod_list"]) < 0.05))
N_C9_REJ = int(np.sum(np.array(DATA["p_contois9_list"]) < 0.05))
N_C10_REJ = int(np.sum(np.array(DATA["p_contois10_list"]) < 0.05))
HALF = halfunit_p(RAW)
P_HALF = HALF["p_contois9_pair2_halfunit"]
P_FREE = DATA["p_monod_free_Rm_list"]
N_FREE_REJ = int(np.sum(np.array(P_FREE) < 0.05))
P_FREE8 = DATA["p_contois8_free_Rm_list"]
N_FREE8_REJ = int(np.sum(np.array(P_FREE8) < 0.05))


def loo_label(pr, i):
    """Culture and row of the i-th leave-one-out refit of a pair, in the order ``loo_pvalues`` runs."""
    c1, c2 = M.PAIRS[pr]
    labels = [(c, r) for c in (c1, c2) for r in M.culture_rows(TAB, c, "measured").row]
    return f"{labels[i][0]} row {labels[i][1]}"


_t36 = RAW.copy()
_t36.loc[(_t36.culture == "3B") & (_t36.row == "4"), "R_per_h"] = str(R_3B4_FIG["Fig. 4b"])
_t36 = M.pair_test(M.numeric_tables(_t36), "3A", "3B")
_lm2, _l93 = np.array(DATA["loo_p_monod_list_pair2"]), np.array(DATA["loo_p_contois9_list_pair3"])
N_LOO_M2, N_LOO_C93 = int(np.sum(_lm2 < 0.05)), int(np.sum(_l93 < 0.05))
display(Markdown(
    "| pair | " + " | ".join(ROUTES) + " | ρ |\n|---|" + "---|" * (len(ROUTES) + 1) + "\n" +
    "\n".join(f"| {p} | " + " | ".join(f"{v:.3f}" for v in vals) + f" | {rho:.3f} |"
              for p, vals, rho in _tab) +
    f"\n\n$r$ lies below $\\rho$ on **{N_ROUTES_BELOW} of {len(_rr)}** route and pair "
    f"combinations, and in every leave-one-out refit: pair 2 between "
    f"{DATA['loo_A_ratio_min_pair2']:.3f} and {DATA['loo_A_ratio_max_pair2']:.3f} "
    f"({DATA['loo_A_ratio_count_below_S0_ratio_pair2']} of "
    f"{len(DATA['loo_over_rho_pair2_list'])} below $\\rho$), pair 3 between "
    f"{DATA['loo_A_ratio_min_pair3']:.3f} and {DATA['loo_A_ratio_max_pair3']:.3f} "
    f"({DATA['loo_A_ratio_count_below_S0_ratio_pair3']} of "
    f"{len(DATA['loo_over_rho_pair3_list'])}). The verdicts are less stable: pair 2's Monod p stays "
    f"below 0.05 in {N_LOO_M2} of {len(_lm2)} refits and reaches {_lm2.max():.2f} without "
    f"{loo_label('pair2', int(_lm2.argmax()))}, and pair 3's eq. (9) p stays below 0.05 in "
    f"{N_LOO_C93} of {len(_l93)} refits and reaches {_l93.max():.2f} without "
    f"{loo_label('pair3', int(_l93.argmax()))}.\n\n"
    f"The three fitted routes give six F tests per hypothesis (two pairs, three error "
    f"treatments: 1/R least squares, R-space relative, R-space absolute). **Monod is "
    f"rejected at 5 % in {N_MONOD_REJ} of 6**, the largest p "
    f"{max(DATA['p_monod_list']):.3g}, with $R_m$ common to the pair in every test. With one $R_m$ per "
    f"culture (two separate lines against one common $A$, F(1, n - 4)) Monod is rejected in "
    f"**{N_FREE_REJ} of 2** pairs: p = {P_FREE[0]:.2f} (pair 2) and {P_FREE[1]:.3f} (pair 3). "
    f"Eq. (8) tested in the same way is rejected in **{N_FREE8_REJ} of 2**: p = {P_FREE8[0]:.2f} and "
    f"{P_FREE8[1]:.3f}. **Eq. (9) is rejected in {N_C9_REJ} of 6**: only "
    f"pair 3 by 1/R least squares (p = {DATA['p_contois9_vs_m3_pair3']:.3g}); the p values "
    f"range from {min(DATA['p_contois9_list']):.3g} to {max(DATA['p_contois9_list']):.3g}, "
    f"and pair 2's {DATA['p_contois9_vs_m3_pair2']:.4f} is undecided by the printed "
    f"precision: reading one cell, 2A row 2's R of 0.22, as 0.215 gives p = {P_HALF:.3f}.\n\n"
    f"**Fig. 5's form.** One line of 1/R on $P_e/S_e$ per pair, as Fig. 5 draws, against one "
    f"slope per culture (a common intercept): F = {DATA['F_contois10_pooled_pair2']:.2f}, "
    f"p = {DATA['p_contois10_pooled_pair2']:.3g} (pair 2) and F = "
    f"{DATA['F_contois10_pooled_pair3']:.2f}, p = {DATA['p_contois10_pooled_pair3']:.3g} (pair 3), "
    f"rejected in {N_C10_REJ} of 2. The pair that rejects depends on the form: eqs. (9) and (10), "
    f"each with one set of constants for the pair, are the same law only when the two cultures "
    f"share the yield $c$. Half a unit of one printed R reverses both verdicts: "
    f"reading 2A row 2's R of 0.22 as 0.225 gives p = {HALF['p_contois10_pair2_halfunit']:.3f} "
    f"(pair 2) and reading 3A row 5's R of 0.27 as 0.265 gives p = "
    f"{HALF['p_contois10_pair3_halfunit']:.3f} (pair 3).\n\n"
    f"**Scatter against the stated 2 %.** The residual scatter of R about the relative R-space "
    f"fit is {DATA['resid_sd_rel_pair2']:.1%} (pair 2) and {DATA['resid_sd_rel_pair3']:.1%} "
    f"(pair 3), {DATA['resid_sd_rel_pair2'] / 0.02:.1f} and {DATA['resid_sd_rel_pair3'] / 0.02:.1f} "
    f"times that error; the F tests use the residual variance, so most of what they weigh is "
    f"not replicate error in R.\n\n"
    f"**Three sensitivities that can change a verdict.** (i) Table 3's $S_e$ column: with "
    f"eq. (2)'s values in place of the chemical analysis, pair 3 gives "
    f"r = {DATA['A_ratio_pair3_eq2_Se']:.2f}, above $\\rho$. (ii) Tables 1-2 compute $S_e$ by "
    f"eq. (2), so an error in 2B's feed concentration scales 2B's whole $S_e$ column: pair 2's "
    f"Monod p reaches 0.05 when that column is multiplied by "
    f"{DATA['monod_p05_Se_scale_2B']:.3f} (a root of p(f) - 0.05 on f in [0.7, 1.5], unique), "
    f"that is, {100 * (1 - DATA['monod_p05_Se_scale_2B']):.1f} % low. These two belong together: "
    f"pair 2 rests wholly on the eq. (2) route that turns pair 3's r from {DATA['A_ratio_pair3']:.2f} "
    f"into {DATA['A_ratio_pair3_eq2_Se']:.2f}. (iii) 3B's analysis reads 0.10 mM at R = 0. If that is a "
    f"background and is subtracted from 3B's column, pair 3 gives r = {HALF['A_ratio_pair3_blank']:.2f} and "
    f"constant A is not rejected (p = {HALF['p_monod_pair3_blank']:.2f}). 3A reads 0.00 at R = 0, so a "
    f"background is not established.\n\n"
    f"**Two R values plotted differently.** 3B row 4 is 0.37 in Table 3 and Fig. 5c, but Fig. 2c plots it at 0.35 "
    f"and Fig. 4b at 0.36 (read by eye, about 0.005). With 0.35 pair 3's unweighted interval for r "
    f"reaches {HALF['fieller_hi_pair3_fig2c']:.2f}, its eq. (9) p is {HALF['p_contois9_pair3_fig2c']:.3f} "
    f"and Monod with one $R_m$ per culture is no longer rejected (p = "
    f"{HALF['p_monod_free_Rm_pair3_fig2c']:.2f}). With 0.36 the interval stops at "
    f"{_t36['A_ratio_fieller_hi']:.2f} and eq. (9) stays rejected (p = {_t36['p_contois9_vs_m3']:.3f}). "
    f"2A row 2 pulls the other way: it is 0.22 in Table 2 and Figs. 4a and 5b, but Fig. 2b plots it at "
    f"{R_2A2_FIG2B:.2f}. With that value pair 2's unweighted interval stops at {HALF['fieller_hi_pair2_fig2b']:.2f} and "
    f"eq. (9) is rejected (p = {HALF['p_contois9_pair2_fig2b']:.3f}); its weighted interval ends at "
    f"{HALF['w_fieller_hi_pair2_fig2b']:.2f}."))

# %% [markdown]
# **The same fit, weighted.** If the error in $R$ is a constant fraction of $R$, the only
# kind of error the paper states, the error in $1/R$ grows as $1/R$. Multiplying each
# squared residual of $1/R$ by $R^2$ makes the errors equal again. The cell repeats the
# common-$R_m$ fit with these weights, and then asks how often each interval holds the
# true ratio in synthetic pairs: six steady states per culture between 0.95 and 0.2 of
# washout, 2 % relative error in $R$, 3000 pairs per case with a fixed seed. The third
# line also computes $S_e$ by eq. (2) from densities with 0.5 % error, as Tables 1 and 2 do.

# %%
COVER_CASES = ((2.0, 2.0), (2.0, 1.0), (3.0, 1.0))        # feed ratio, true A ratio


def coverage_study(weights=True, sd_P=0.005, **kw):
    """Lowest and highest coverage over the cases: unweighted, weighted, weighted with eq. (2) S_e."""
    runs = {"unweighted": dict(weighted=False), "weighted": dict(weighted=weights),
            "weighted_eq2_Se": dict(weighted=weights, sd_P=sd_P)}
    out = {}
    for name, args in runs.items():
        v = [M.interval_coverage(rho, r_, **args, **kw) for rho, r_ in COVER_CASES]
        out[f"cover_{name}_min"], out[f"cover_{name}_max"] = min(v), max(v)
    return out


COVER = coverage_study()
display(Markdown(
    "| fit of 1/R, common $R_m$ | pair 2: r (95 % interval) | p Monod | p eq. (9) | pair 3: r (95 % interval) "
    "| p Monod | p eq. (9) |\n|---|---|---|---|---|---|---|\n" + "\n".join(
        f"| {lab} | " + " | ".join(
            f"{DATA[f'{kr}_{pr}']:.2f} ({DATA[f'{kf}_lo_{pr}']:.2f} to {DATA[f'{kf}_hi_{pr}']:.2f}) | "
            f"{DATA[f'{km}_{pr}']:.2g} | {DATA[f'{k9}_{pr}']:.2g}" for pr in M.PAIRS) + " |"
        for lab, kr, kf, km, k9 in (
            ("unweighted", "A_ratio", "A_ratio_fieller", "p_monod_vs_m3", "p_contois9_vs_m3"),
            ("weighted, $R^2$", "w_A_ratio", "w_fieller", "w_p_monod", "w_p_contois9"))) +
    f"\n\nWith the weights both intervals contain 2 and neither contains 1.\n\n"
    f"| synthetic pairs, 2 % error in R | share of 95 % intervals that hold the true ratio |\n|---|---|\n"
    f"| unweighted | {COVER['cover_unweighted_min']:.2f} to {COVER['cover_unweighted_max']:.2f} |\n"
    f"| weighted | {COVER['cover_weighted_min']:.2f} to {COVER['cover_weighted_max']:.2f} |\n"
    f"| weighted, $S_e$ by eq. (2) with 0.5 % error in density | {COVER['cover_weighted_eq2_Se_min']:.2f} to "
    f"{COVER['cover_weighted_eq2_Se_max']:.2f} |\n\n"
    f"For a constant relative error in R the weighted interval is the one to trust. No interval here "
    f"includes an error in $S_e$."))

# %% [markdown]
# ### R5: Novick's intercept, and R6: the washout argument

# %%
display(Markdown(
    f"**Novick's a** (p. 47). From the common-$R_m$ point estimates, $a/(b'S_{{0,1}}) = "
    f"(\\rho - r)/(r - 1)$ = **{DATA['novick_a_over_bS0low_pair2']:.3f}** for pair 2 and "
    f"**{DATA['novick_a_over_bS0low_pair3']:.3f}** for pair 3: at the point estimate the "
    f"intercept $a$ is of the size of $b'S_0$ of the low-feed culture. Over the 95 % interval of r "
    f"the ratio runs from {DATA['novick_lo_pair2']:.2f} to {DATA['novick_hi_pair2']:.2f} (pair 2) "
    f"and {DATA['novick_lo_pair3']:.2f} to {DATA['novick_hi_pair3']:.2f} (pair 3): not shown to be "
    f"small (the paper, p. 47, says $a$, if real, would be small). With the weights for a relative error "
    f"in R the ranges are {DATA['w_novick_lo_pair2']:.2f} to {DATA['w_novick_hi_pair2']:.2f} and "
    f"{DATA['w_novick_lo_pair3']:.2f} to {DATA['w_novick_hi_pair3']:.2f}: $a$ is not shown to be real in "
    f"either pair, as the paper says (its precision cannot decide whether $a$ is real).\n\n"
    f"**Equal washout rates** (p. 46). The paper argues from *\"the estimates of R_c are the "
    f"same for each culture with the same nitrogen and carbon sources\"*. Each culture's own "
    f"line, eq. (6) at $S_e = S_0$, gives $R_c$ = " +
    ", ".join(f"{DATA[f'Rc_{c}']:.3f} ({c})" for c in M.CULTURES) +
    f" 1/h. The four succinate cultures lie between "
    f"{min(DATA[f'Rc_{c}'] for c in M.FIT_CULTURES):.3f} and "
    f"{max(DATA[f'Rc_{c}'] for c in M.FIT_CULTURES):.3f}, the two glucose cultures between "
    f"{min(DATA['Rc_1A'], DATA['Rc_1B']):.3f} and {max(DATA['Rc_1A'], DATA['Rc_1B']):.3f}: the "
    f"observation reproduces. These are eq. (6) evaluated on each culture's eq. (7) line, "
    f"not the paper's graphical Fig. 2 intercepts; for " +
    ", ".join(f"{c} (largest steady R {R_MAX[c]:.2f})" for c in M.FIT_CULTURES
              if DATA[f'Rc_{c}'] < R_MAX[c]) +
    f" they fall below the culture's own largest steady R, which a washout rate cannot, so for "
    f"those cultures the eq. (6) line values are not washout rates and only their equality is "
    f"reproduced. But it cannot decide eq. (8). Within each pair the observed "
    f"ratio $R_{{c,2}}/R_{{c,1}}$ is {DATA['Rc_ratio_obs_pair2']:.3f} (relative standard error "
    f"{DATA['Rc_ratio_obs_relse_pair2']:.3f}) and {DATA['Rc_ratio_obs_pair3']:.3f} "
    f"({DATA['Rc_ratio_obs_relse_pair3']:.4f}); a Monod fit with constant $A$ predicts "
    f"{DATA['Rc_ratio_monod_pair2']:.3f} and {DATA['Rc_ratio_monod_pair3']:.3f}, which is "
    f"{DATA['Rc_z_monod_pair2']:.2f} and {DATA['Rc_z_monod_pair3']:.2f} standard errors away "
    f"(in the logarithm), while eq. (8) predicts 1, {DATA['Rc_z_eq8_pair2']:.2f} and "
    f"{DATA['Rc_z_eq8_pair3']:.2f} away. Monod moves $R_c$ by only "
    f"{100 * (DATA['Rc_ratio_monod_pair3'] - 1):.1f} to {100 * (DATA['Rc_ratio_monod_pair2'] - 1):.1f} % "
    f"when $S_0$ doubles, because $A$ is small against $S_0$; equal $R_c$ is what both laws "
    f"predict within these errors."))

# %% [markdown]
# ### R7: the batch example (p. 49)
#
# The paper: *"an organism growing in batch culture with an initial population
# density of 1 × 10⁶ organisms/ml., cS₀ equal to 2 × 10⁹ organisms/ml., Rₘ equal to
# 0·5 hr.⁻¹, and b equal to 0·1 would have an initial specific growth rate (by
# equation (11)) of 0·454. After c. 10 hr. of growth and at a population density of
# 1 × 10⁸ organisms/ml. the specific growth rate would still be 0·452."*

# %%
N_HALF = int(CF["batch_R0_halfunits_from_printed"] < 1) + int(CF["batch_R_at_1e8_halfunits_from_printed"] < 1)
display(Markdown(
    f"Eq. (11) with eq. (1) gives $R(P_0) = R_m/(1 + b)$ = {CF['batch_R0']:.6f} 1/h, "
    f"{CF['batch_R0_halfunits_from_printed']:.2f} half units of the last printed digit from "
    f"0.454 (with eq. (2)'s closure instead, {CF['batch_R0_eq2_closure']:.6f}, "
    f"{CF['batch_R0_eq2_closure_halfunits_from_printed']:.2f} half units), and "
    f"$R$ = {CF['batch_R_at_1e8']:.6f} 1/h at 10⁸ organisms/ml, "
    f"{CF['batch_R_at_1e8_halfunits_from_printed']:.2f} half units from 0.452. **{N_HALF} of 2** "
    f"printed rates are within rounding; **{CF['batch_truncation_matches']} of 2** equal the "
    f"value truncated to three decimals, which fits truncation, not rounding. "
    f"The closed-form time from 10⁶ to 10⁸ organisms/ml is "
    f"**{CF['batch_t_1e6_to_1e8_h']:.3f} h** (\"c. 10 hr.\"), against "
    f"{CF['batch_t_pure_exponential_h']:.3f} h for pure exponential growth at $R(P_0)$: "
    f"{100 * CF['batch_t_excess_rel']:.3f} % slower, which is the paper's \"logarithmic for all "
    f"practical purposes\". The pymrm march of the same example reaches 10⁸ organisms/ml at "
    f"first order (Validation)."))

# %% [markdown]
# ### R8: eq. (12) in a chemostat
#
# The paper's dynamic claim (pp. 49-50): substituting eq. (12) into eq. (3) and
# integrating at constant dilution rate gives *"a relationship ... which shows that
# population density and concentration of limiting nutrient approach constant values
# in time which are unique for each dilution rate less than the maximum specific
# growth rate."* On the invariant line $s + p = 1$ the positive steady state ($p > 0$) is unique below washout; washout itself, $p = 0$, also solves the
# balances. Washout is at $D_c = u_m = R_m/(1 + b)$, the maximum of eq. (12), not $R_m$.

# %%
display(Markdown(
    f"At the p. 49 constants, washout is at $D_c = u_m$ = "
    f"{CF['chemostat_um_washout_D']:.6f} 1/h (eq. 12 at $s = 1$, $p = 0$, in closed form), and "
    f"`find_roots` gives one steady density with $p > 0$, on $p \\in [0, 1]$, at each "
    f"dilution rate: $p^*$ = {ROOTS['pstar_D025_root']:.6f} at D = {D0} 1/h and "
    f"{ROOTS['pstar_D040_root']:.6f} at D = {D1} 1/h. After a step from D = {D0} to {D1} 1/h "
    f"the population reaches {TARGET} $p^*$ after {CF['chemostat_t_step_closed_h']:.3f} h by "
    f"the closed form; the pymrm march, extrapolated, differs from it by "
    f"{LC['rich_gap']:.1e} (relative). This illustrates the claim."))

# %% [markdown]
# **The transient the paper prints.** Fig. 1 (p. 43) follows a glucose-limited culture,
# whose feed is not printed, after a step from $D$ = 0.50 to 1.05 1/h. Its constants are
# unknown, but eq. (12) sets a limit without them. On $cS + P = cS_0$, eq. (2), $R$ rises
# when $P$ falls, so after the step $R$ stays at or above its old value of 0.50 1/h, and by
# eq. (3) the density cannot fall faster than $\exp(-(1.05 - 0.50)\,t)$.

# %%
def fig1_study(D_after=FIG1["D_after"]):
    """Lowest densities eq. (12) allows at the two readings, and reading over limit at twice the errors."""
    t = np.array(FIG1["t"]) - FIG1["t_step"]
    low = M.slowest_fall(FIG1["P_start"], FIG1["D_before"], D_after, t)
    worst = M.slowest_fall(FIG1["P_start"] - 2 * FIG1["err_P"], FIG1["D_before"], D_after,
                           t + 2 * FIG1["err_t"])
    return {"fig1_lowest_P_first": float(low[0]), "fig1_lowest_P_second": float(low[1]),
            "ratios": (np.array(FIG1["P"]) + 2 * FIG1["err_P"]) / worst}


F1 = fig1_study()
N_FIG1 = int(np.sum(F1["ratios"] < 1))
display(Markdown(
    f"The density falls from {FIG1['P_start']:.2f} to about {FIG1['P_end']:.2f} and stays there, as "
    f"the claim says. But it falls faster than eq. (12) allows: at {FIG1['t'][0]} and {FIG1['t'][1]} h "
    f"the points read {FIG1['P'][0]:.2f} and {FIG1['P'][1]:.2f}, and the lowest densities allowed are "
    f"{F1['fig1_lowest_P_first']:.2f} and {F1['fig1_lowest_P_second']:.2f}. {N_FIG1} of 2 points stay below "
    f"the limit with every reading shifted against it by twice its error. The cause is not established. "
    f"Monod's law on the same line obeys the same limit, so this does not separate the two laws."))

# %%
fig, ax = plt.subplots(1, 3, figsize=(12.6, 3.9))
for a_, (pr, (c1, c2)) in zip(ax[:2], M.PAIRS.items()):
    se = "measured"
    xg = np.linspace(0, 1.15 * max(1 / M.culture_rows(TAB, c, se).Se.min() for c in (c1, c2)), 50)
    for c, col, mk, slope in ((c1, C_BLUE, "o", "m3_slope_1"), (c2, C_ORANGE, "s", "m3_slope_2")):
        g = M.culture_rows(TAB, c, se)
        a_.plot(1 / g.Se, 1 / g.R, mk, color=col, ms=5, label=f"{c}, S0 = {g.S0_mM.iloc[0]} mM")
        a_.plot(xg, DATA[f"m3_int_{pr}"] + DATA[f"m3_slope_{c}"] * xg, "-", color=col, lw=1.6)
    t_ = M.pair_test(TAB, c1, c2)
    a_.plot(xg, t_["int_monod"] + t_["slope_monod"] * xg, ":", color=C_GREY, lw=1.5,
            label="Monod, A common")
    a_.set_xlabel("1/Se, 1/mM")
    a_.set_ylabel("1/R, h")
    a_.set_title(f"({'ab'[pr == 'pair3']}) eq. (7), common $R_m$: {c1}, {c2}", fontsize=9.5)
    a_.legend(fontsize=7.5, loc="upper left")
    a_.set_xlim(0, None)
for i, (p, vals, rho) in enumerate(_tab):
    xs = np.arange(len(ROUTES)) + (i - 0.5) * 0.25
    ax[2].plot(xs, vals, "os"[i], color=(C_BLUE, C_GREEN)[i], ms=6, label=f"pair {p}")
    pr = list(M.PAIRS)[i]
    _lo, _hi = DATA[f"A_ratio_fieller_lo_{pr}"], DATA[f"A_ratio_fieller_hi_{pr}"]
    ax[2].errorbar(xs[1], vals[1], yerr=[[vals[1] - _lo], [_hi - vals[1]]],
                   color=(C_BLUE, C_GREEN)[i], capsize=3, lw=1)
    _r, _lo, _hi = (DATA[f"w_{k}_{pr}"] for k in ("A_ratio", "fieller_lo", "fieller_hi"))
    ax[2].errorbar(xs[1] + 0.1, _r, yerr=[[_r - _lo], [_hi - _r]], fmt="os"[i], mfc="white", ms=5,
                   color=(C_BLUE, C_GREEN)[i], capsize=3, lw=1, ls="none")
ax[2].axhline(2.0, color=C_ORANGE, ls="--", lw=1.2, label="eq. (8): r = ρ")
ax[2].axhline(1.0, color=C_GREY, ls=":", lw=1.2, label="Monod: r = 1")
ax[2].set_xticks(range(len(ROUTES)), ["printed\nslopes", "common\n$R_m$", "separate\nlines",
                                       "R-space\nrelative", "R-space\nabsolute"], fontsize=7.5)
ax[2].set_ylabel("A ratio r = A₂/A₁")
ax[2].set_ylim(0.8, 2.3)
ax[2].set_title("(c) r by route; bars: 95 % interval, open: weighted", fontsize=9.5)
ax[2].legend(fontsize=7.5, loc="lower right")
fig.tight_layout()
plt.show()

# %%
fig, ax = plt.subplots(1, 2, figsize=(11.0, 3.8))
_um, _bt = CF["chemostat_um_washout_D"], CF["chemostat_beta_cB"]
_ps0, _ps1 = PSTAR[D0], PSTAR[D1]
pg = np.linspace(_ps0, _ps1 * 1.0005, 400)[1:]
ax[0].plot([M.chemostat_time_closed(_ps0, p, D1, _um, _bt) for p in pg], pg, "-", color=C_GREY,
           lw=3, alpha=0.6, label="closed form")
for n, col in ((LADDER_CHEM[0], C_ORANGE), (LADDER_CHEM[-1], C_BLUE)):
    t_, y_ = M.march(n, T_END_CHEM, [1 - _ps0, _ps0], lambda s, p: M.rate_eq12(s, p, _um, _bt), D=D1)
    ax[0].plot(t_, y_[:, 1], "--", color=col, lw=1.3, label=f"pymrm, dt = {T_END_CHEM / n:g} h")
ax[0].axhline(TARGET * _ps1, color=C_GREEN, lw=1, ls=":", label=f"{TARGET} p*")
ax[0].set_xlim(0, T_END_CHEM)
ax[0].set_xlabel("time after the step, h")
ax[0].set_ylabel("p = P/cS0")
ax[0].set_title(f"(a) D: {D0} to {D1} 1/h, eq. (12)", fontsize=9.5)
ax[0].legend(fontsize=7.5)
for L, ref, lad, tend, col, lab in ((LB, CF["batch_t_1e6_to_1e8_h"], LADDER_BATCH, T_END_BATCH,
                                     C_PURPLE, "batch, eq. (11)"),
                                    (LC, CF["chemostat_t_step_closed_h"], LADDER_CHEM, T_END_CHEM,
                                     C_BLUE, "chemostat, eq. (12)")):
    dts = np.array([tend / n for n in lad])
    err = np.array([abs(L["values"][n] / ref - 1) for n in lad])
    ax[1].loglog(dts, err, "o-", color=col, label=lab)
ax[1].loglog(dts, err[-1] * dts / dts[-1], ":", color=C_GREY, label="slope 1")
ax[1].xaxis.set_minor_formatter(plt.NullFormatter())
ax[1].yaxis.set_minor_formatter(plt.NullFormatter())
ax[1].set_xlabel("dt, h")
ax[1].set_ylabel("relative error of the event time")
ax[1].set_title("(b) backward Euler against the closed forms", fontsize=9.5)
ax[1].legend(fontsize=7.5)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### The finding
#
# The cell below states it with its own error.

# %%
display(Markdown(
    f"**Doubling the feed raised A by a factor of {DATA['A_ratio_pair3']:.2f} to "
    f"{DATA['A_ratio_pair2']:.2f} in Contois's two pairs, between 1 and {DATA['S0_ratio_pair3']:.0f}**: "
    f"r = {DATA['A_ratio_pair2']:.2f} ± {DATA['A_ratio_se_pair2']:.2f} (pair 2, 95 % interval "
    f"{DATA['A_ratio_fieller_lo_pair2']:.2f} to {DATA['A_ratio_fieller_hi_pair2']:.2f}) and "
    f"{DATA['A_ratio_pair3']:.2f} ± {DATA['A_ratio_se_pair3']:.2f} (pair 3, "
    f"{DATA['A_ratio_fieller_lo_pair3']:.2f} to {DATA['A_ratio_fieller_hi_pair3']:.2f}); pair 2's "
    f"interval contains $\\rho$; pair 3's does not, but with the residuals weighted for a relative error in R, "
    f"the error the paper states, it does ({DATA['w_fieller_lo_pair3']:.2f} to "
    f"{DATA['w_fieller_hi_pair3']:.2f}). Constant A (Monod) is rejected at 5 % in {N_MONOD_REJ} "
    f"of 6 tests with $R_m$ common to the pair, and in {N_FREE_REJ} of 2 pairs with one $R_m$ per culture and without weights (eq. 8 in the same form in {N_FREE8_REJ} of 2). Proportional A (eq. 8) is rejected in only {N_C9_REJ} of 6 with $R_m$ common: the tables do "
    f"not consistently reject it, but they do not establish it either, and Novick's $a$ is "
    f"{DATA['novick_a_over_bS0low_pair2']:.2f} and {DATA['novick_a_over_bS0low_pair3']:.2f} of "
    f"$b'S_0$ of the low-feed culture at the point estimate, not shown to be small and, with those weights, "
    f"not shown to be real in either pair. The errors behind these statements: the residual scatter of R is "
    f"{DATA['resid_sd_rel_pair2']:.1%} and {DATA['resid_sd_rel_pair3']:.1%}, against the stated "
    f"2 %; one printed cell moves pair 2's eq. (9) p to {P_HALF:.3f}; Fig. 5's form rejects pair 2 "
    f"instead of pair 3 at the printed digits only; the standard errors assume R errors only, independent rows and the printed "
    f"averages; the slope reproduction leaves up to {100 * DATA['m3_dev_maxabs']:.1f} % unexplained "
    f"(probably the individual determinations); Table 3's $S_e$ column alone moves pair 3's r to "
    f"{DATA['A_ratio_pair3_eq2_Se']:.2f}."))

# %% [markdown]
# ## Validation
#
# 1. **Check values.** Every row of `check_values.csv`, computed by a second route
#    (explicit normal equations, Cramer's rule, the incomplete beta function,
#    variable projection, closed forms checked against `solve_ivp`), is reproduced
#    by the page's functions within its tolerance (cell above).
# 2. **Identities, symbolic.** Eq. (9) with eq. (2) is eq. (10) under the printed
#    definitions of $u_m$ and $B$; within one culture eq. (12) is eq. (11), Monod
#    with $A = bS_0$; under eq. (8) with common $R_m$ the washout rate $R_c$ does not
#    depend on $S_0$; Novick's algebra. Each is a sympy simplification to zero,
#    registered as a structural claim: no defect of this page's inputs moves it.
# 3. **Marches against closed forms.** Batch and chemostat event times on five
#    levels each, observed orders from successive differences, a round-off margin,
#    and the first-order Richardson value against the closed form.
# 4. **Invariant.** Backward Euler keeps $s + p = 1$ in the chemostat to round-off.
# 5. **Roots.** The steady density with $p > 0$ is a unique root on its whole
#    physical range.
#
# Every claim that is not structural fails at least one row of the break table further down; each defect
# enters through an argument of the study that computes the claim.

# %%
Rm_, b_, c_, S0_, S_, Pe_, Se_ = sy.symbols("R_m b c S_0 S P_e S_e", positive=True)
a_, bp_, rho_ = sy.symbols("a bprime rho", positive=True)
um_ = Rm_ / (1 + b_)                     # (1 + b)/R_m = 1/u_m
B_ = b_ * um_ / (c_ * Rm_)               # b/(c R_m) = B/u_m
IDENT = {
    "identity_eq9_to_eq10": (1 / Rm_ + b_ * S0_ / (Rm_ * Se_)
                             - (1 / um_ + B_ / um_ * Pe_ / Se_)).subs(S0_, Se_ + Pe_ / c_),
    "identity_eq12_is_eq11_in_one_culture": (Rm_ * S_ / (b_ * S0_ + S_)
                                             - um_ * S_ / (B_ * c_ * (S0_ - S_) + S_)),
    "identity_washout_independent_of_S0": Rm_ * S0_ / (b_ * S0_ + S0_) - um_,
    "identity_novick_ratio": a_ / (bp_ * S0_) - (rho_ - (a_ + bp_ * rho_ * S0_) / (a_ + bp_ * S0_))
    / ((a_ + bp_ * rho_ * S0_) / (a_ + bp_ * S0_) - 1),
}
IDENT = {k: sy.simplify(v) for k, v in IDENT.items()}
for k, v in IDENT.items():
    print(f"{k}: simplifies to {v}")

# %%
# ---- claims: what the page states, registered once (docs/claims-design.md)
DATA_VALUES = (
    ["sumgap_max_over_allowance", "se_eq2_max_over_allowance", "t3_max_abs_Se_measured_minus_eq2",
     "sep_dev_maxabs", "m3_dev_maxabs", "sep_slope_3B_eq2_Se", "A_ratio_pair3_eq2_Se",
     "monod_p05_Se_scale_2B", "sep_rev_dev_maxabs", *HALF]
    + [f"{k}_{pr}" for pr in M.PAIRS for k in (
        "w_A_ratio", "w_fieller_lo", "w_fieller_hi", "w_p_monod", "w_p_contois9", "w_novick_lo",
        "w_novick_hi", "p_contois8_free_Rm")]
    + [f"sep_slope_rev_{c}" for c in M.FIT_CULTURES]
    + [f"{k}_{c}" for c in M.FIT_CULTURES for k in ("sep_slope", "m3_slope")]
    + [f"{k}_dev" for k in (f"{p}_slope_{c}" for c in M.FIT_CULTURES for p in ("sep", "m3"))]
    + [f"Rc_{c}" for c in M.CULTURES]
    + [f"{k}_{pr}" for pr in M.PAIRS for k in (
        "S0_ratio", "printed_slope_ratio", "m3_int", "A_ratio", "A_ratio_se",
        "A_ratio_z_from_S0_ratio", "A_ratio_z_from_one", "F_monod_vs_m3",
        "A_ratio_fieller_lo", "A_ratio_fieller_hi", "F_contois10_pooled", "p_contois10_pooled",
        "novick_lo", "novick_hi", "resid_sd_rel", "p_monod_vs_m3",
        "F_contois9_vs_m3", "p_contois9_vs_m3", "A_ratio_separate_lines", "loo_A_ratio_min",
        "loo_A_ratio_max", "novick_a_over_bS0low", "Rc_ratio_obs", "Rc_ratio_obs_relse",
        "Rc_ratio_monod", "Rc_z_monod", "Rc_z_eq8", "p_monod_free_Rm")])
NLS_VALUES = [f"{k}_{pr}" for pr in M.PAIRS for k in (
    "A_ratio_nls_rel", "A_ratio_nls_abs", "nls_rel_p_monod_vs_m3", "nls_rel_p_contois9_vs_m3",
    "nls_abs_p_monod_vs_m3", "nls_abs_p_contois9_vs_m3")]
DATA_EXACT = ["n_rows_total", "n_rows_growing", "sumgap_rows_nonzero", "se_eq2_rows_checked"]
# counts: name -> (list key, threshold, min_margin); each counts values below the threshold
DATA_COUNTS = {
    "se_eq2_rows_within_rounding": ("se_eq2_ratio_list", 1.0, 0.1),
    "monod_rejected_count": ("p_monod_list", 0.05, 0.5),
    "contois9_rejected_count": ("p_contois9_list", 0.05, 0.1),
    "contois10_rejected_count": ("p_contois10_list", 0.05, 0.1),
    "monod_free_Rm_rejected_count": ("p_monod_free_Rm_list", 0.05, 0.1),
    "contois8_free_Rm_rejected_count": ("p_contois8_free_Rm_list", 0.05, 0.1),
    "loo_monod_rejected_count_pair2": ("loo_p_monod_list_pair2", 0.05, 0.1),
    "loo_contois9_rejected_count_pair3": ("loo_p_contois9_list_pair3", 0.05, 0.05),
    "routes_below_rho_count": ("r_over_rho_list", 1.0, 0.05),
    "loo_below_rho_count_pair2": ("loo_over_rho_pair2_list", 1.0, 0.05),
    "loo_below_rho_count_pair3": ("loo_over_rho_pair3_list", 1.0, 0.05),
}
CLOSED_VALUES = ["batch_R0", "batch_R_at_1e8", "batch_R0_eq2_closure",
                 "batch_R0_halfunits_from_printed", "batch_R0_eq2_closure_halfunits_from_printed",
                 "batch_R_at_1e8_halfunits_from_printed", "batch_t_1e6_to_1e8_h",
                 "batch_t_pure_exponential_h", "batch_t_excess_rel", "chemostat_um_washout_D",
                 "chemostat_beta_cB", "chemostat_t_step_closed_h"]


def data_claims(out):
    """The table claims from an analyse_tables result: values, exact and counts."""
    r = {k: out[k] for k in DATA_VALUES + NLS_VALUES + DATA_EXACT if k not in HALF}
    for name, (key, thr, _) in DATA_COUNTS.items():
        r[name] = int(np.sum(np.asarray(out[key]) < thr))
    return r


def closed_claims(cf, roots):
    """The closed-form and root claims."""
    r = {k: cf[k] for k in CLOSED_VALUES}
    r["batch_printed_within_half_unit"] = int(cf["batch_R0_halfunits_from_printed"] < 1) + int(
        cf["batch_R_at_1e8_halfunits_from_printed"] < 1)
    r["batch_truncation_matches"] = cf["batch_truncation_matches"]
    r.update(roots)
    return r


def march_claims(lb, lc):
    """The march claims from the two ladder studies."""
    worst = lambda o: max(o, key=lambda q: abs(q - 1.0))  # noqa: E731
    return {"batch_march_order": worst(lb["orders"]), "chem_march_order": worst(lc["orders"]),
            "batch_march_roundoff_margin": lb["margin"], "chem_march_roundoff_margin": lc["margin"],
            "batch_march_richardson_gap": lb["rich_gap"], "chem_march_richardson_gap": lc["rich_gap"],
            "chem_invariant_max": lc["runs"][LADDER_CHEM[-1]][2]}


DC = data_claims(DATA)
DC.update(HALF)
claims.count("m3_slopes_rounding_to_printed_count", slope_halfunits(DATA, SLOPES), 1.0, above=False,
             min_margin=0.2, note="common-R_m slopes within half a unit of the last printed digit of p. 47")
for k in DATA_VALUES:
    claims.value(k, DC[k], rtol=1e-6, note="least squares on the printed tables")
for k in NLS_VALUES:
    claims.value(k, DC[k], rtol=1e-4, note="R-space fit by least_squares, tolerances 1e-15")
for k in DATA_EXACT:
    claims.exact(k, DC[k])
for name, (key, thr, mm) in DATA_COUNTS.items():
    claims.count(name, DATA[key], thr, above=False, min_margin=mm,
                 note=f"values of {key} below {thr}")
CC = closed_claims(CF, ROOTS)
for k in CLOSED_VALUES + list(ROOTS):
    claims.value(k, CC[k], rtol=1e-9, note="closed form or find_roots (brentq xtol 1e-12)")
claims.count("batch_printed_within_half_unit",
             [CF["batch_R0_halfunits_from_printed"], CF["batch_R_at_1e8_halfunits_from_printed"]],
             1.0, above=False, min_margin=0.05, note="printed 0.454 and 0.452 within half a unit")
claims.exact("batch_truncation_matches", CC["batch_truncation_matches"])
MC = march_claims(LB, LC)
for k in ("batch_march_order", "chem_march_order"):
    claims.bound(k, MC[k], min=0.9, max=1.1, basis="theory",
                 note="backward Euler is first order; worst order of the five-level ladder")
for k in ("batch_march_roundoff_margin", "chem_march_roundoff_margin"):
    claims.bound(k, MC[k], min=1e3, basis="theory",
                 note="finest successive difference over n max(tol, eps)/|slope| at the event")
claims.bound("batch_march_richardson_gap", MC["batch_march_richardson_gap"], max=2e-5,
             basis="chosen", note="first-order Richardson leaves O(dt^2); measured on the ladder")
claims.bound("chem_march_richardson_gap", MC["chem_march_richardson_gap"], max=5e-5,
             basis="chosen", note="first-order Richardson leaves O(dt^2); measured on the ladder")
claims.bound("chem_invariant_max", MC["chem_invariant_max"], max=1e-13, basis="identity",
             note="d(s + p)/dt = D(1 - s - p) is linear, kept by backward Euler to round-off")
for k, v in COVER.items():
    claims.value(k, v, rtol=0.01, note="3000 synthetic pairs per case, fixed seed; standard error up to 0.01")
for k in ("fig1_lowest_P_first", "fig1_lowest_P_second"):
    claims.value(k, F1[k], rtol=1e-6, note="1.76 exp(-(1.05 - 0.50) t); 1.76 and t are read from Fig. 1")
claims.count("fig1_points_below_limit", F1["ratios"], 1.0, above=False, min_margin=0.05,
             note="reading over limit, every reading shifted by twice its error against the statement")
for k, v in IDENT.items():
    claims.bound(k, 0.0 if v == 0 else 1.0, max=0.0, basis="identity", structural=True,
                 note="sympy simplifies the difference to 0; an identity of the printed equations")
print(f"{len(claims.metrics)} claims registered")

# %%
# ---- the break rows: each injects one defect through an argument of its study
def corrupt(culture, col, fn, row=None):
    """A copy of the raw table with one cell (or one culture's column) changed by ``fn``."""
    r = RAW.copy()
    m = (r.culture == culture) if row is None else (r.culture == culture) & (r.row == str(row))
    r.loc[m, col] = [f"{fn(float(v)):.6g}" for v in r.loc[m, col]]
    return r


def drop_row(culture, row):
    """A copy of the raw table without one row."""
    return RAW[~((RAW.culture == culture) & (RAW.row == str(row)))].reset_index(drop=True)


def tables(raw=None, slopes=None, **kw):
    """analyse_tables on a (corrupted) table, as table claims."""
    raw = RAW if raw is None else raw
    slopes = SLOPES if slopes is None else slopes
    out = M.analyse_tables(raw, slopes, **kw)
    r = data_claims(out)
    r.update(halfunit_p(raw))
    r["m3_slopes_rounding_to_printed_count"] = int(np.sum(np.array(slope_halfunits(out, slopes)) < 1))
    return r


def closed(b=None, beta=None):
    """Closed forms and roots at a changed b, or with cB replaced in the roots."""
    cf = M.closed_forms(PV, b=b)
    cf["chemostat_t_step_closed_h"] = M.chemostat_time_closed(
        M.chemostat_pstar(D0, cf["chemostat_um_washout_D"], cf["chemostat_beta_cB"]),
        TARGET * M.chemostat_pstar(D1, cf["chemostat_um_washout_D"], cf["chemostat_beta_cB"]),
        D1, cf["chemostat_um_washout_D"], cf["chemostat_beta_cB"])
    ps = M.chemostat_roots(cf["Rm"], cf["b"], (D0, D1), beta=beta)
    return closed_claims(cf, {"pstar_D025_root": ps[D0],
                              "pstar_D040_root": ps[D1]})


def marches(**kw):
    """Both ladders with a march defect (keyword arguments go to both event functions)."""
    kb = {k: v for k, v in kw.items() if k != "beta"}
    return march_claims(batch_ladder(**kb), chem_ladder(**kw))


def fig1_claims(**kw):
    """The Fig. 1 claims at a changed input."""
    q = fig1_study(**kw)
    return {"fig1_points_below_limit": int(np.sum(q.pop("ratios") < 1)), **q}


ROWS = [
    ("Table 2: every Se of 2B 20 % low (a 20 % low feed S0 through eq. 2)",
     lambda: tables(corrupt("2B", "Se_mM", lambda v: 0.8 * v))),
    ("Table 2: S0 of 2B mislabelled 8.47 mM (2A's feed)",
     lambda: tables(corrupt("2B", "S0_mM", lambda v: 8.47))),
    ("Table 3: R of 3B row 6 read 10 % high",
     lambda: tables(corrupt("3B", "R_per_h", lambda v: 1.1 * v, row=6))),
    ("Table 3: Se from eq. (2) instead of the chemical analysis",
     lambda: tables(se3="eq2")),
    ("Table 3: Se of 3B row 2 read 4.74 instead of 4.24",
     lambda: tables(corrupt("3B", "Se_mM", lambda v: 4.74, row=2))),
    ("Table 1: Pe of 1A row 2 read 1.85 instead of 1.83",
     lambda: tables(corrupt("1A", "Pe_OD", lambda v: 1.85, row=2))),
    ("Table 2: S0 of 2A read 2 % high",
     lambda: tables(corrupt("2A", "S0_mM", lambda v: 1.02 * v))),
    ("Table 2: 2A row 4 left out of the transcription",
     lambda: tables(drop_row("2A", 4))),
    ("Table 1: Se of 1A row 1 read 4.18 instead of 4.48",
     lambda: tables(corrupt("1A", "Se_mM", lambda v: 4.18, row=1))),
    ("Table 1: R of 1B row 1 read 1.07 instead of 1.01",
     lambda: tables(corrupt("1B", "R_per_h", lambda v: 1.07, row=1))),
    ("Table 3: S0 of 3A read 3.95 instead of 3.75",
     lambda: tables(corrupt("3A", "S0_mM", lambda v: 3.95))),
    ("Table 3: S0 of 3B read 9.50 instead of 7.50",
     lambda: tables(corrupt("3B", "S0_mM", lambda v: 9.50))),
    ("p. 47: printed slope of 2B read 5.30 instead of 5.90",
     lambda: tables(slopes={**SLOPES, "2B": 5.30})),
    ("p. 47: printed slope of 3A read 0.42 instead of 0.47",
     lambda: tables(slopes={**SLOPES, "3A": 0.42})),
    ("separate lines regressed as 1/Se on 1/R",
     lambda: tables(direction="x_on_y")),
    ("each culture its own intercept in the pair fits",
     lambda: tables(common_intercept=False)),
    ("weighted route without its weights, tables and synthetic pairs",
     lambda: {**tables(weighted=False), **coverage_study(weights=False)}),
    ("synthetic pairs with a constant error in 1/R instead of a relative one in R",
     lambda: coverage_study(constant_in_inverse=True)),
    ("Fig. 1: dilution rate after the step read 1.50 instead of 1.05 1/h",
     lambda: fig1_claims(D_after=1.50)),
    ("p. 49: b = 0.11 instead of 0.1",
     lambda: closed(b=0.11)),
    ("chemostat roots and march with cB taken as b",
     lambda: {**closed(beta=PV["batch_b"]), **marches(beta=PV["batch_b"])}),
    ("trapezoidal steps (theta = 1/2) instead of backward Euler",
     lambda: marches(theta=0.5)),
    ("substrate balance with yield factor 1.1",
     lambda: marches(yield_factor=1.1)),
    ("newton tolerance loosened to 1e-2 in both marches",
     lambda: marches(tol=1e-2)),
]
claims.define_rows([r[0] for r in ROWS])
BREAK = []
T0 = time.time()
for _row, _study in ROWS:
    try:
        _out = _study()
    except Exception as exc:                 # noqa: BLE001 - a failed study is a result
        print(f"  {_row}: raised {type(exc).__name__}: {str(exc)[:80]}")
        _out = {}
    _caught = [k for k in _out if k in claims.metrics and claims.breaks(_row, k, _out[k])]
    BREAK.append((_row, len(_out), _caught))
print(f"break table done (here {time.time() - T0:.1f} s)")
for _row, _n, _caught in BREAK:
    print(f"{_row}\n    fails {len(_caught)} of {_n} claims it recomputes")
_idle = [r for r, _, c in BREAK if not c]
print(f"\n{len(ROWS)} rows defined, {len(BREAK)} in the table; rows that fail no claim: {_idle or 'none'}")
_struct = [k for k, v in claims.metrics.items() if v.get("structural")]
_missing = [k for k in claims.metrics if k not in _struct and not any(k in c for _, _, c in BREAK)]
print(f"claims no row fails: {_missing or 'none'}; structural (no row can move): {len(_struct)}")

# %% [markdown]
# ## What pymrm adds
#
# **Nothing to the headline.** The A ratios, F tests and leave-one-out refits are
# `numpy.linalg.lstsq` and `scipy.optimize.least_squares` on the printed tables;
# pymrm is not involved in them. What pymrm contributes:
#
# 1. **Eq. (12) as a source term in a time march.** One stirred volume with two
#    fields, backward Euler, `newton` with `NumJac((1, 2))`; the same `march`
#    carries eq. (11) in batch and eq. (12) in a chemostat. Both are checked against
#    closed forms with observed orders from `pymrm.checks.observed_orders`.
# 2. **Events and thresholds as checked roots.** `pymrm.checks.find_roots` scans
#    the whole window and the page raises unless each root is unique: the event
#    times, the steady densities, and the $S_e$ scale at which the
#    Monod verdict of pair 2 flips.
#
# The chemostat march illustrates the paper's dynamic claim. The one transient the
# paper prints (Fig. 1) ends at a constant density, as claimed, but falls faster
# than eq. (12) with eq. (2) allows (R8).

# %% [markdown]
# ## Reuse
#
# - **To test Contois against Monod in a chemostat, change the feed.** The steady states
#   of one culture fit both laws equally; the information is in how $A$ moves between
#   feeds. Fit the pair with a common $R_m$ and report $r = A_2/A_1$ with its Fieller
#   interval against 1 and against $\rho$. This rests on two premises. The cultures share
#   $R_m$: fit one $R_m$ per culture as well and report both, because the interval misses the
#   true ratio more often the more the two rates differ. They share the yield $c$: with constant $B$ and
#   $u_m$, eq. (12) gives $A = bS_0$ with $b = Bc/(1 - Bc)$, so $r$ is $\rho$ only for equal yields.
# - **Weight that fit for your error.** For a constant relative error in $R$ multiply each
#   squared residual of $1/R$ by $R^2$ (`pair_test(..., weighted=True)`). In the synthetic
#   pairs of R4 the weighted 95 % interval held the true ratio in about 95 % of the sets,
#   the unweighted one in about 66 %. The shares depend on where the points lie.
# - **Measure $S_e$ directly, and check its zero.** With $S_e$ computed by eq. (2), an error of
#   0.5 % in density cut the coverage of the weighted interval to about half in the same test. A
#   direct analysis helps only if its own error is small at low $S_e$: in Table 3 it reads
#   0.10 mM in culture 3B at $R = 0$, beside 0.18 mM in the slowest growing row.
# - **Report the error model with the verdict.** The verdict on proportional A here changes with
#   the error treatment, and pair 3's ratio moves from below 2 to above 2 when $S_e$ comes from
#   eq. (2); both are printed above.
# - **Check a table against its own columns before fitting.** The column identity
#   and eq. (2) caught no misprint in the columns they cover, and would have caught a 3/8
#   confusion there. R has no companion column; its second print is the figures, and they
#   differ from the tables in one row of each pair (R4).
# - **To reuse the march**, pass another growth law as `rate(s, p)` in the scaled variables
#   $s$, $p$ (for example Andrews' inhibition, J4.2; not run on this page). A model with a
#   third field, such as the product of J4.4, needs a larger state. Related: J4.1 (Monod, and
#   Contois as a batch reparameterisation), J4.2, J4.4, J4.6.

# %%
# Prose literals: every number the README, meta.yaml and models.yaml print, checked
# against its claim at the precision written.
SAYS = {
    "A_ratio_pair2": ["1.587", "1.6"], "A_ratio_pair3": ["1.563", "1.6"],
    "A_ratio_se_pair2": ["0.156"], "A_ratio_se_pair3": ["0.106"],
    "monod_rejected_count": ["6"], "contois9_rejected_count": ["1"],
    "novick_a_over_bS0low_pair2": ["0.705"], "novick_a_over_bS0low_pair3": ["0.776"],
    "m3_dev_maxabs": ["1.8 %"], "A_ratio_pair3_eq2_Se": ["3.76"],
    "batch_t_1e6_to_1e8_h": ["10.141"], "p_contois9_vs_m3_pair2": ["0.057"],
    "A_ratio_fieller_lo_pair2": ["1.198"], "A_ratio_fieller_hi_pair2": ["2.020"],
    "A_ratio_fieller_lo_pair3": ["1.344"], "A_ratio_fieller_hi_pair3": ["1.860", "1.86"],
    "p_contois10_pooled_pair2": ["0.041"], "p_contois9_pair2_halfunit": ["0.033"],
    "monod_free_Rm_rejected_count": ["1"], "p_monod_free_Rm_pair2": ["0.56"],
    "p_monod_free_Rm_pair3": ["0.034"], "p_contois10_pair2_halfunit": ["0.065"],
    "p_contois10_pair3_halfunit": ["0.039"],
    "m3_slopes_rounding_to_printed_count": ["1"],
    "resid_sd_rel_pair2": ["7.1 %"], "resid_sd_rel_pair3": ["4.9 %"],
    "contois10_rejected_count": ["1"],
    "novick_lo_pair2": ["-0.02"], "novick_hi_pair2": ["4.06"],
    "novick_lo_pair3": ["0.16"], "novick_hi_pair3": ["1.90"],
    "w_fieller_hi_pair2": ["2.15"], "w_fieller_hi_pair3": ["2.07"], "w_fieller_lo_pair3": ["1.25"],
    "w_p_monod_pair2": ["0.013"], "w_p_monod_pair3": ["0.0019"],
    "contois8_free_Rm_rejected_count": ["0"], "fieller_hi_pair3_fig2c": ["2.03"],
    "p_monod_free_Rm_pair3_fig2c": ["0.11"], "fieller_hi_pair2_fig2b": ["1.87"],
    "A_ratio_pair3_blank": ["0.80"], "p_monod_pair3_blank": ["0.40"],
    "cover_unweighted_min": ["66 %"], "cover_unweighted_max": ["66 %"],
    "cover_weighted_min": ["95 %"], "cover_weighted_max": ["96 %"],
    "cover_weighted_eq2_Se_min": ["48 %"], "cover_weighted_eq2_Se_max": ["52 %"],
    "fig1_lowest_P_first": ["1.34"], "fig1_lowest_P_second": ["0.86"],
    "fig1_points_below_limit": ["2"],
    "chem_march_order": ["between 0.9 and 1.1"], "batch_march_order": ["between 0.9 and 1.1"],
}
for _k, _lits in SAYS.items():
    for _lit in _lits:
        claims.says(_lit, _k)
print(f"prose literals: {sum(len(v) for v in SAYS.values())} checked against their claims with claims.says")
print(f"page done (here {time.time() - T_START:.0f} s)")
claims.report();   # the semicolon keeps the notebook from echoing the payload
